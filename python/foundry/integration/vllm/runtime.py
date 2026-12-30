# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Process-local state and Foundry memory operations of the vLLM integration.

Foundry's driver hook (``libcuda_hook.so``) must be on ``LD_PRELOAD`` of every
process that runs a worker; ``api.activate`` prepares that for the engine
processes vLLM spawns.
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import os
import shutil
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

import foundry as foundry_pkg
from foundry import ops as fops
from foundry.allocation_region import parse_size
from foundry.integration.vllm import config as fconfig
from foundry.integration.vllm.api import Unsupported
from foundry.integration.vllm.config import (
    ARCHIVE,
    CUDAGraphExtensionMode,
    compute_rank,
    get_config,
)

log = logging.getLogger("vllm.foundry.runtime")

# ---------------------------------------------------------------------------
# Worker-scope state (per process, set by setup_graph_extension)
# ---------------------------------------------------------------------------


@dataclass
class CUDAGraphExtensionState:
    capture_index: int = 0
    # LOAD: strong references to the restored graphs and their outputs, keyed
    # by graph identifier. vLLM keeps only weak references to graph outputs,
    # so without these the VMM-backed output tensors returned by
    # ``finish_one_graph_load`` are freed between captures and the next replay
    # writes to freed memory.
    loaded_graphs: dict = field(default_factory=dict)


_state: CUDAGraphExtensionState | None = None
_capture_active = False


@contextlib.contextmanager
def capture_active() -> Iterator[None]:
    """Around one capture on SAVE. torch's capture state is not visible for
    Foundry's driver-level capture, so mark it for the code that asks
    (:func:`is_capture_active`).

    torch.compile refuses to compile inside a capture, and SAVE runs no warm-up
    that would have compiled before it. vLLM compiles a few functions whatever
    its compilation mode, such as DeepSeek's grouped top-k router: inside a
    capture, one that has no compiled code yet runs its Python ops instead. It
    is compiled at its first call outside a capture."""
    global _capture_active
    _capture_active = True
    try:
        with torch.compiler.set_stance("eager_on_recompile"):
            yield
    finally:
        _capture_active = False


def is_capture_active() -> bool:
    return _capture_active


def get_state() -> CUDAGraphExtensionState | None:
    return _state


# ---------------------------------------------------------------------------
# VMM region around distributed init
# ---------------------------------------------------------------------------


def setup_graph_extension(parallel_config: Any) -> None:
    """VMM region + (LOAD only) CUDA modules. Called BEFORE NCCL."""
    global _state
    cfg = get_config()
    if cfg is None or cfg.mode == CUDAGraphExtensionMode.NONE:
        return

    t_total = time.perf_counter()
    rank = compute_rank(parallel_config)
    workspace_dir = Path(cfg.workspace_root) / f"rank_{rank}"
    cfg.workspace_dir = str(workspace_dir)
    log.info("[foundry] rank=%d workspace_dir=%s", rank, workspace_dir)

    if cfg.mode == CUDAGraphExtensionMode.SAVE:
        # SAVE starts over: whatever an earlier SAVE left here is no archive
        # until this one writes ``archive.json`` last. Nothing is set up yet: a
        # filesystem error is a native start, not a failed engine.
        try:
            # Only explicit SAVE may replace files. AUTO must never delete
            # another start's archive or the contents of an unrelated directory.
            if not cfg.auto_mode and workspace_dir.exists():
                shutil.rmtree(workspace_dir)
            workspace_dir.mkdir(parents=True)
        except FileExistsError as e:
            # AUTO only: an earlier SAVE did not finish, or another engine is saving now.
            from foundry.integration.vllm.hooks import AUTO_REPLACE_HINT

            hint = AUTO_REPLACE_HINT.format(root=cfg.workspace_root)
            raise Unsupported(
                "archive", f"{workspace_dir} exists without an archive; {hint}"
            ) from e
        except OSError as e:
            raise Unsupported("archive", f"SAVE cannot write {workspace_dir}: {e}") from e
    elif cfg.mode == CUDAGraphExtensionMode.LOAD:
        # identity.archive_unusable_reason checked the archive before this.
        fops.set_skip_fatbin_processing(True)
        t = time.perf_counter()
        fops.load_cuda_modules_and_libraries(cfg.workspace_dir)
        log.info(
            "[foundry TIMING] load_cuda_modules_and_libraries: %.3f s", time.perf_counter() - t
        )

    # set_allocation_region must come after load_cuda_modules (which creates
    # the context).
    log.info("[foundry] VMM region at %s, size %s", hex(cfg.base_addr), cfg.region_size)
    if not fops.set_allocation_region(cfg.base_addr, parse_size(cfg.region_size)):
        raise Unsupported(
            "region",
            f"the allocation region at base_addr={hex(cfg.base_addr)} with region_size="
            f"{cfg.region_size} could not be reserved (another mapping overlaps it, or the "
            "GPU's address space is smaller); set another base_addr or a smaller region_size",
        )

    _state = CUDAGraphExtensionState()
    log.info("[foundry TIMING] setup_graph_extension total: %.3f s", time.perf_counter() - t_total)


def leave_graph_extension() -> None:
    """After a fallback: no region (later allocations go to the driver) and no
    kernel-binary dump, in a process whose hook was preloaded for SAVE/LOAD."""
    if _state is not None:
        fops.stop_allocation_region()
    fops.set_skip_fatbin_processing(True)
    fops.set_pack_fatbins_on_exit(False)


def skip_to_scratch_boundary() -> None:
    """Advance the allocator past the scratch space. Called AFTER NCCL."""
    cfg = get_config()
    if cfg is None or cfg.mode == CUDAGraphExtensionMode.NONE:
        return
    scratch = parse_size(cfg.scratch_space_size)
    current = fops.get_current_alloc_offset()
    if current > scratch:
        log.warning(
            "[foundry] current offset %d > scratch_space_size %d: increase scratch_space_size",
            current,
            scratch,
        )
        return
    log.info("[foundry] skip to scratch boundary: %d bytes (was %d)", scratch, current)
    fops.set_current_alloc_offset(scratch)


# SAVE: the cursor at each ``LAYOUT_POINTS`` entry and the KV cache budget.
# LOAD: SAVE's ``archive.json``, read once.
_points: dict[str, int] = {}
_kv_budget: dict[str, Any] | None = None
_archive: dict[str, Any] | None = None


def alloc_offset() -> int:
    return fops.get_current_alloc_offset()


def record_layout_point(point: str) -> None:
    """SAVE: the cursor at ``point`` (written by ``write_archive``)."""
    _points[point] = alloc_offset()


def _workspace_manager() -> Any:
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    return current_workspace_manager() if is_workspace_manager_initialized() else None


def workspace_sizes() -> list[int]:
    """Bytes of each slot of vLLM's shared workspace (``WorkspaceManager``),
    which the profile run grows to the largest batch's need."""
    manager = _workspace_manager()
    if manager is None:
        return []
    return [manager._workspace_size_bytes(w) for w in manager._current_workspaces]


def grow_workspaces(sizes: list[int]) -> None:
    """Grow vLLM's shared workspace slots to ``sizes`` (``workspace_sizes`` of
    a profiled start), as the profile run would have: vLLM locks the workspace
    after capture, and captured graphs read it. Resizes like
    ``WorkspaceManager._ensure_workspace_size``: drop the slot, empty the
    allocator cache, allocate."""
    manager = _workspace_manager()
    if manager is None:
        return
    slots = manager._current_workspaces
    for i, size in enumerate(sizes[: len(slots)]):
        if manager._workspace_size_bytes(slots[i]) >= size:
            continue
        slots[i] = None
        manager._retained[i] = None
        torch.accelerator.empty_cache()
        with manager._alloc_context():
            slots[i] = torch.empty((int(size),), dtype=torch.uint8, device=manager._device)


def release_cached_memory() -> None:
    """``gc.collect()`` and ``empty_cache()``: what vLLM's throwaway passes do
    to the allocator before and after they run."""
    gc.collect()
    torch.accelerator.empty_cache()


def record_kv_budget(budget: dict[str, Any]) -> None:
    """SAVE: the KV cache budget (written by ``write_archive``)."""
    global _kv_budget
    _kv_budget = dict(budget)


def write_archive(workspace_dir: str, identity: dict[str, Any], seconds: float) -> int:
    """SAVE's last step: this rank's archive metadata in one file, written
    atomically (tmp + replace). Only what LOAD needs (the SAVE's duration goes
    to the log), so that two SAVEs of one engine write the same content: the
    engine identity, the KV cache budget, and
    the layout (the watermark, the allocations still live and the cursor at
    each layout point; LOAD maps only the live ones). Reservations other
    libraries carved from the region (torch symmetric memory, FlashInfer
    workspaces) are not allocations, so they stay unmapped and their owners map
    them again on LOAD at the same addresses. Returns the watermark."""
    offset = alloc_offset()
    ranges = fops.get_live_region_ranges()
    data = {
        "identity": identity,
        "kv_budget": _kv_budget,
        "layout": {"final_alloc_offset": offset, "live_ranges": ranges, "points": _points},
    }
    path = Path(workspace_dir) / ARCHIVE
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)
    log.info(
        "[foundry] SAVE wrote %s: final_alloc_offset %.2f GiB, %d live ranges, %.1f s",
        ARCHIVE,
        offset / 2**30,
        len(ranges),
        seconds,
    )
    return offset


def archived() -> dict[str, Any]:
    """LOAD: this rank's archive metadata (``write_archive``)."""
    global _archive
    if _archive is None:
        cfg = get_config()
        if cfg is None or cfg.workspace_dir is None:
            raise RuntimeError("[foundry] LOAD has no rank workspace directory")
        _archive = json.loads((Path(cfg.workspace_dir) / ARCHIVE).read_text())
    return _archive


def archived_layout() -> dict[str, Any]:
    """LOAD: SAVE's layout of this rank."""
    return archived()["layout"]


def layout_mismatch(point: str) -> str | None:
    """LOAD: why the cursor at ``point`` is not SAVE's, or None."""
    return fconfig.layout_mismatch(archived_layout(), point, alloc_offset())


def weights_refusal(model: torch.nn.Module) -> str | None:
    """SAVE and LOAD, after the weight load: why the model's weights rule out
    persisting its graphs (some lie outside the region), or None."""
    cfg = get_config()
    start = cfg.base_addr
    storages = [
        (t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        for t in (*model.parameters(), *model.buffers())
        if t.is_cuda
    ]
    return fconfig.weights_outside_region_refusal(
        storages, start, start + parse_size(cfg.region_size)
    )


def premap_plan(step: str) -> tuple[list[tuple[int, int]], int, int]:
    """LOAD: ``(ranges, end_offset, bytes)`` to map at ``step``."""
    return fconfig.premap_ranges(archived_layout(), step, alloc_offset())


def premap(step: str, ranges: list[tuple[int, int]], end: int, nbytes: int) -> None:
    """LOAD: map ``ranges`` (from ``premap_plan``) so that allocations replayed
    into them are pointer bumps. Memory SAVE allocated and freed before its end
    is not mapped up front; if LOAD allocates it again, Foundry maps it on
    demand and releases it when it is freed, as SAVE did."""
    current = alloc_offset()
    if end <= current:
        log.info("[foundry] LOAD %s: nothing to map", step)
        return
    log.info(
        "[foundry] LOAD %s: mapping %d live ranges (%.2f GiB) of the %.2f GiB span",
        step,
        len(ranges),
        nbytes / 2**30,
        (end - current) / 2**30,
    )
    t = time.perf_counter()
    if not fops.extend_preallocation(ranges, end):
        raise RuntimeError(
            f"[foundry] LOAD could not map the {step} span ({nbytes / 2**30:.2f} GiB): this GPU "
            "has less free memory than the SAVE used"
        )
    log.info("[foundry TIMING] premap %s: %.3f s", step, time.perf_counter() - t)


def free_device_memory() -> int:
    free, _total = torch.cuda.mem_get_info()
    return int(free)


# ---------------------------------------------------------------------------
# Workspaces created at a fixed point before capture (SAVE + LOAD)
# ---------------------------------------------------------------------------


def _preallocate_attention_workspaces(metadata_builders: list | None) -> None:
    """FlashInfer's attention workspaces, for the attention groups that use
    FlashInfer (also as one half of a composite backend). Another attention
    backend reads neither buffer (394 MiB each by default): it gets none."""
    try:
        from vllm.v1.attention.backends.flashinfer import (
            FlashInferMetadataBuilder,
            _get_trtllm_workspace_buffer,
        )
    except ImportError:
        return

    def uses_flashinfer(builder: Any) -> bool:
        return isinstance(builder, FlashInferMetadataBuilder) or any(
            uses_flashinfer(b) for b in getattr(builder, "_builders", ())
        )

    builders = [b for b in metadata_builders or () if uses_flashinfer(b)]
    if not builders:
        return
    _get_trtllm_workspace_buffer()
    for b in builders:
        b._get_workspace_buffer()


def _preallocate_flashinfer_allreduce_workspace(vllm_config: Any) -> None:
    """Create FlashInfer's fused all-reduce workspace before graph capture.

    Models such as DeepSeek V3.2 / GLM-5 call the fused all-reduce + RMSNorm,
    which creates its workspace on first use. SAVE runs no warm-up forward, so
    the first use would be inside the capture, and LOAD runs no forward at
    all. Calling the same function here, at the same point on SAVE
    and LOAD, creates the identical (cached) workspace in the same allocation
    sequence. Its kernels read peer buffers through a device table this process
    fills, so a restored graph uses this process's peer mappings.
    """
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    if tp_size <= 1:
        return
    import vllm.model_executor.layers.fused_allreduce_gemma_rms_norm as fused_ar_norm

    probe = torch.empty(
        (1, vllm_config.model_config.get_hidden_size()),
        dtype=vllm_config.model_config.dtype,
        device=torch.accelerator.current_accelerator(),
    )
    fused_ar_norm._can_use_flashinfer(probe, tp_size)


def _preallocate_mqa_logits_unit_scales(vllm_config: Any) -> None:
    """Create vLLM's unit MX scales for the DSA indexer's MQA logits
    (``deep_gemm._unit_mx_scales``, SM100) before the first capture, sized for
    the largest batch.

    vLLM creates the buffer on first use and keeps it for later calls; graphs
    captured after that read it. Without a warm-up before the captures, SAVE
    creates it inside the first breakable capture's indexer eager step, which
    a LOAD never runs: the FULL graphs would read memory LOAD never filled,
    and the small segment it pins on SAVE moves LOAD's region layout. A no-op
    off SM100, without DeepGEMM, or for a model without the indexer."""
    try:
        from vllm.utils import deep_gemm as dg
    except Exception:  # noqa: BLE001 - optional component
        return
    bufs_by_device = getattr(dg, "_unit_mx_scales", None)
    use_mx = getattr(dg, "mqa_logits_use_mx_scales", None)
    unit = getattr(dg, "_UNIT_UE8M0_X4", None)
    if bufs_by_device is None or use_mx is None or unit is None or not use_mx():
        return
    hf_config = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
    heads = getattr(hf_config, "index_n_heads", None)
    if not heads:
        return
    tokens = max(
        int(getattr(vllm_config.scheduler_config, "max_num_batched_tokens", 0) or 0),
        int(getattr(vllm_config.compilation_config, "max_cudagraph_capture_size", 0) or 0),
    )
    numel = tokens * int(heads)
    device = torch.device("cuda", torch.cuda.current_device())
    bufs = bufs_by_device.setdefault(device, [])
    if numel and (not bufs or bufs[-1].numel() < numel):
        bufs.append(torch.full((numel,), unit, dtype=torch.int32, device=device))


def _eager_deep_gemm_init() -> None:
    """Run vLLM's DeepGEMM ``_lazy_init`` before the first capture.

    Its first call imports DeepGEMM and enables PDL, which calls
    ``cudaFree(nullptr)``: inside a capture that is
    cudaErrorStreamCaptureUnsupported and invalidates the capture. SAVE and
    LOAD run no capture warm-up, so the first DeepGEMM call would be inside the
    first capture (block-FP8 MoE, e.g.
    Qwen3-30B-A3B-FP8 with DeepEP low latency). A no-op where DeepGEMM is
    off, absent or already initialized."""
    try:
        from vllm.utils import deep_gemm as dg

        if dg.is_deep_gemm_supported():
            dg._lazy_init()
    except Exception as e:  # noqa: BLE001 - optional component
        log.debug("[foundry] DeepGEMM eager init skipped: %s", e)


def attention_backend_names(vllm_config: Any) -> set[str]:
    """The attention backends the model's layers selected; a composite backend
    counts as itself and both of its halves."""
    names = set()
    pending = [
        getattr(layer, "attn_backend", None)
        for layer in vllm_config.compilation_config.static_forward_context.values()
    ]
    while pending:
        backend = pending.pop()
        if backend is None:
            continue
        names.add(backend.get_name())
        pending += [
            getattr(backend, half, None) for half in ("general_backend_cls", "causal_backend_cls")
        ]
    return names


def _uses_flashinfer_gdn_prefill(vllm_config: Any) -> bool:
    """Whether a Gated DeltaNet layer runs FlashInfer's prefill kernel (vLLM
    keeps the choice on the layer or on its ``chunk_gated_delta_rule``)."""
    return any(
        getattr(owner, "gdn_prefill_backend", None) == "flashinfer"
        for layer in vllm_config.compilation_config.static_forward_context.values()
        for owner in (layer, getattr(layer, "chunk_gated_delta_rule", None))
    )


def _preallocate_gdn_prefill_tensormaps(vllm_config: Any) -> None:
    """FlashInfer's process-wide tensor-map buffer of its GDN prefill kernel
    (``gdn_prefill_tensormaps``: 128 bytes per SM), as the kernel's first call
    makes it. Without a warm-up that call is an eager step of SAVE's first
    breakable capture, which LOAD never runs.

    SM90 and SM120 only: the SM100 kernel allocates per call. The
    context-parallel kernels (few sequences) keep buffers sized by the batch;
    they are not made here, and a SAVE that creates one inside a capture writes
    no archive (``breakable_ops.leftover_reason``)."""
    if not _uses_flashinfer_gdn_prefill(vllm_config):
        return
    from flashinfer.utils import _get_cache_buf, get_compute_capability, get_device_sm_count

    device = torch.device("cuda", torch.cuda.current_device())
    if get_compute_capability(device)[0] in (9, 12):
        _get_cache_buf("gdn_prefill_tensormaps", get_device_sm_count(device) * 128, device)


# FlashInfer sparse-MLA backends: they share one workspace that the first
# forward of each layer creates (``_prepare_mqa_kernel``) unless decode context
# parallelism sized it when the metadata builder was made.
_FLASHINFER_MLA_SPARSE = frozenset(
    {"FLASHINFER_MLA_SPARSE", "FLASHINFER_MLA_SPARSE_SM90", "FLASHINFER_MLA_SPARSE_SM120"}
)


def _preallocate_flashinfer_standalone_allreduce_workspace(vllm_config: Any) -> None:
    """vLLM's FlashInfer all-reduce workspace for standalone all-reduces, as
    its first eligible all-reduce would create it (``_ensure_workspace``, the
    same sizes): vLLM creates it lazily, inside its graph-memory estimate."""
    if vllm_config.parallel_config.tensor_parallel_size <= 1:
        return
    from vllm.distributed.parallel_state import get_tp_group

    communicator = get_tp_group().device_communicator
    fi_ar = getattr(communicator, "fi_ar_comm", None)
    if fi_ar is None or fi_ar.disabled:
        return
    fi_ar._ensure_workspace(
        vllm_config.model_config.get_hidden_size(), vllm_config.model_config.dtype
    )


def _moe_permute_scratches(vllm_config: Any) -> Iterator[tuple[Any, Any]]:
    """(MoE config, ``MoEPermuteScratch``) of every MoE layer whose experts use
    vLLM's shared MoE permute scratch (the CUTLASS FP8 and W4A8 experts and the
    Humming experts, also behind a fallback wrapper such as
    ``TritonOrCutlassExperts``). A layer without a modular kernel has none."""
    compilation = vllm_config.compilation_config
    for name in compilation.static_all_moe_layers:
        layer = compilation.static_forward_context[name]
        kernel = layer.routed_experts.quant_method.moe_kernel
        if kernel is None:
            continue
        pending = [kernel.fused_experts]
        while pending:
            experts = pending.pop()
            pending += [
                getattr(experts, attr)
                for attr in ("experts", "fallback_experts")
                if getattr(experts, attr, None) is not None
            ]
            get_scratch = getattr(experts, "_get_permute_scratch", None)
            scratch = get_scratch() if get_scratch is not None else None
            if scratch is not None:
                yield layer.moe_config, scratch


def _reserve_moe_permute_scratch(vllm_config: Any) -> None:
    """vLLM's MoE permute scratch (``MoEPermuteScratch``) at its full size, as
    the profile run's largest batch would grow it: the most tokens one MoE
    call sees (the scheduler's ``max_num_batched_tokens``, times the MoE
    data-parallel size, whose ranks' tokens an all-gather can join) times the
    layer's top-k. vLLM grows it on first use and keeps one per expert count
    and device in its workspace manager; without the profile run, a later
    larger batch would reallocate it (LOAD: under the restored graphs) or hit
    the locked workspace (SAVE)."""
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    for moe_config, scratch in _moe_permute_scratches(vllm_config):
        dp = max(1, moe_config.moe_parallel_config.dp_size)
        scratch.reserve(max_tokens * dp * moe_config.experts_per_token)


def prepare_profiling_state(vllm_config: Any) -> None:
    """At the start of vLLM's profile run, SAVE and LOAD alike: create the
    state vLLM otherwise creates lazily inside its graph-memory estimate
    (FlashInfer's TRT-LLM attention workspace when a layer uses FlashInfer,
    vLLM's FlashInfer all-reduce workspace) or grows in the profile run (the
    MoE permute scratch), so the estimate leaves nothing behind; with a memory
    plan, where the profile run would start (vllm#74842 builds the attention
    workspaces at this point in vLLM itself). Memory made here counts in the
    profile run's peak instead of the estimate, so the KV budget is unchanged.
    ``prepare_graph_capture`` later finds them made. FlashInfer's sparse-MLA
    workspace, which the first forward of a layer would create (a warm-up
    natively; inside the first capture on SAVE, and never on LOAD), and its GDN
    prefill kernel's tensor maps are made here too. Each only when a layer of
    this model selected that backend."""
    backends = attention_backend_names(vllm_config)
    if "FLASHINFER" in backends:
        from vllm.v1.attention.backends.flashinfer import _get_trtllm_workspace_buffer

        _get_trtllm_workspace_buffer()
    if backends & _FLASHINFER_MLA_SPARSE:
        from vllm.v1.attention.backends.mla import flashinfer_mla_sparse

        device = torch.device("cuda", torch.cuda.current_device())
        flashinfer_mla_sparse._get_workspace_buffer(device)
    _preallocate_gdn_prefill_tensormaps(vllm_config)
    _preallocate_flashinfer_standalone_allreduce_workspace(vllm_config)
    _reserve_moe_permute_scratch(vllm_config)


def prepare_graph_outputs(manager: Any, vllm_config: Any) -> None:
    """Before the first capture or restore, SAVE and LOAD alike: the persistent
    buffer the FULL graphs of vLLM's ``ModelCudaGraphManager`` write their
    output to, at the size its first warm-up gives it (the widest captured
    batch, by the model's hidden size, in the model's dtype). vLLM 0.34 makes it
    in the first warm-up (``store_capture_output``), which SAVE and LOAD skip; a
    LOAD runs no forward before its graphs at all. Speculative decoding (the
    auxiliary hidden states) and pipeline parallelism (intermediate tensors)
    are refused (``support.config_unsupported_reason``), so the last rank's
    hidden states are the only output. A model whose output has another width
    fails SAVE's first capture when vLLM copies into the buffer."""
    if manager is None or not manager.is_last_pp_rank or manager.hidden_states is not None:
        return
    max_tokens = max(
        (d.num_tokens for descs in manager._capture_descs.values() for d in descs), default=0
    )
    if max_tokens == 0:
        return
    model_config = vllm_config.model_config
    manager.hidden_states = torch.empty(
        (max_tokens, model_config.get_hidden_size()),
        dtype=model_config.dtype,
        device=manager.device,
    )


_capture_streams: set[int] = set()


def prepare_capture_stream() -> None:
    """Before the first capture on vLLM's graph-capture stream (the current
    stream), SAVE and LOAD alike: the cuBLAS workspace of that stream, which
    the first GEMM on it would otherwise create (and keep) inside a capture."""
    stream = torch.cuda.current_stream().cuda_stream
    if stream in _capture_streams:
        return
    _capture_streams.add(stream)
    fops.preallocate_cublas_workspaces()


def _eager_inductor_lazy_init(device: torch.device) -> None:
    """Run ``torch._inductor.fx_passes.joint_graph.lazy_init`` outside any capture.

    Its first call copies CPU constants to the device, which is illegal inside
    a capture window. Only ``joint_graph.lazy_init`` is pre-fired: the other
    ``lazy_init`` functions are cached on their argument, and inductor calls
    them with none, so pre-firing them with a device would register their
    patterns twice.
    """
    from torch._inductor.fx_passes.joint_graph import lazy_init

    lazy_init(device)


def prepare_graph_capture(
    metadata_builders: list | None = None,
    device: torch.device | None = None,
    vllm_config: Any = None,
) -> None:
    """Create the cuBLAS, attention and FlashInfer all-reduce workspaces at
    deterministic offsets, on the current stream and on Foundry's capture
    stream, before the first capture or restore; initialize DeepGEMM and the
    DSA indexer's unit MX scales."""
    if device is not None:
        _eager_inductor_lazy_init(device)
    _eager_deep_gemm_init()
    fops.preallocate_cublas_workspaces()
    if vllm_config is not None:
        _preallocate_flashinfer_allreduce_workspace(vllm_config)
        _preallocate_mqa_logits_unit_scales(vllm_config)
    _preallocate_attention_workspaces(metadata_builders)
    if foundry_pkg.graph.default_capture_stream is None:
        foundry_pkg.graph.default_capture_stream = torch.cuda.Stream()
    with torch.cuda.stream(foundry_pkg.graph.default_capture_stream):
        fops.preallocate_cublas_workspaces()
        _preallocate_attention_workspaces(metadata_builders)
