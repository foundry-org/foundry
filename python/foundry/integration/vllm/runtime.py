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
    SAVE_COMPLETE,
    SAVE_STARTED,
    CUDAGraphExtensionMode,
    compute_rank,
    get_config,
)

log = logging.getLogger("vllm.foundry.runtime")

FINAL_ALLOC_OFFSET = "final_alloc_offset.json"
# SAVE: the declared external weights and the model storages inside them
# (``foundry.integration.external_weights.record``); LOAD compares its own.
EXTERNAL_WEIGHTS = "external_weights.json"


def mark_save_complete(workspace_dir: str, seconds: float) -> None:
    """Record that this rank's SAVE wrote every file (atomic: tmp + replace)."""
    path = Path(workspace_dir) / SAVE_COMPLETE
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"seconds": round(seconds, 3)}))
    os.replace(tmp, path)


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
# Whether Foundry's allocation region serves this process's allocations: from
# setup_graph_extension until the end of capture or a fallback.
_region_live = False


def set_capture_active(active: bool) -> None:
    global _capture_active
    _capture_active = active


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
        # vLLM captures on one thread with nothing else allocating meanwhile: no
        # capture needs the all-pools snapshot that looks for another thread's RNG
        # state (O(captures so far) per capture). FOUNDRY_RNG_SCAN_DEFAULT_POOL=1
        # turns it back on.
        from foundry.graph import scan_default_pool

        scan_default_pool(os.environ.get("FOUNDRY_RNG_SCAN_DEFAULT_POOL", "0") != "0")
        # config.save_target_refusal checked that a directory here is empty or
        # a Foundry archive. Nothing is set up yet: a filesystem error is a
        # native start, not a failed engine.
        try:
            if workspace_dir.exists():
                shutil.rmtree(workspace_dir)
            workspace_dir.mkdir(parents=True, exist_ok=True)
            (workspace_dir / SAVE_STARTED).write_text(json.dumps({"pid": os.getpid()}))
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

    global _region_live
    _region_live = True
    _state = CUDAGraphExtensionState()
    log.info("[foundry TIMING] setup_graph_extension total: %.3f s", time.perf_counter() - t_total)


def stop_region() -> None:
    """Later allocations go to the driver, for good (end of capture, fallback)."""
    global _region_live
    fops.stop_allocation_region()
    _region_live = False


def region_live() -> bool:
    return _region_live


@contextlib.contextmanager
def uncaptured_allocations() -> Iterator[None]:
    """Allocations inside go to the driver, outside the region; the region
    resumes after, at the same cursor (see ``api.uncaptured_allocations``). A
    no-op while the region is not live."""
    if not _region_live:
        yield
        return
    fops.stop_allocation_region()
    try:
        yield
    finally:
        fops.resume_allocation_region()


def leave_graph_extension() -> None:
    """After a fallback: no region (later allocations go to the driver) and no
    kernel-binary dump, in a process whose hook was preloaded for SAVE/LOAD."""
    if _state is not None:
        stop_region()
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


# SAVE: the cursor at each ``LAYOUT_POINTS`` entry. LOAD: SAVE's layout
# (``final_alloc_offset.json``), read once.
_points: dict[str, int] = {}
_layout: dict[str, Any] | None = None
# SAVE: what the passes a lean LOAD may skip left behind (``[lean_load]``),
# written under "lean_load" with the layout.
_lean: dict[str, Any] = {}
_warmup_windows: list[tuple[int, int]] = []


def alloc_offset() -> int:
    return fops.get_current_alloc_offset()


def record_layout_point(point: str) -> None:
    """SAVE: the cursor at ``point`` (written by ``capture_final_alloc_offset``)."""
    _points[point] = alloc_offset()


def held_ranges() -> list[tuple[int, int]]:
    """What the region holds now: live allocations and the address reservations
    other libraries carved from it (their owners map those, so a LOAD that
    skipped the pass that created one would find it at another address)."""
    return list(fops.get_live_region_ranges()) + list(fops.get_carved_region_ranges())


def torch_allocated() -> int:
    """Bytes of live tensors in torch's caching allocator on this device."""
    return int(torch.cuda.memory_allocated())


def record_warmup_window(start: int, end: int, torch_left: int = 0, replayed: bool = False) -> None:
    """SAVE: the region span one eager warm-up before a capture allocated, and
    the bytes of live tensors it left in torch's caching allocator. A
    ``replayed`` warm-up (the first of its capture mode) also runs on a lean
    LOAD, so what it leaves is not counted."""
    record = _lean.setdefault(
        "capture_warmups", {"count": 0, "replayed": 0, "torch_leftover_bytes": 0}
    )
    record["count"] += 1
    if replayed:
        record["replayed"] += 1
        return
    if end > start:
        _warmup_windows.append((start, end))
    record["torch_leftover_bytes"] += int(torch_left)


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


def capture_final_alloc_offset(workspace_dir: str) -> int:
    """SAVE, after the captures: record the watermark, the allocations still
    live and the cursor at each layout point. LOAD maps only the live ones.
    Reservations other libraries carved from the region (torch symmetric
    memory, FlashInfer workspaces) are not allocations, so they stay unmapped
    and their owners map them again on LOAD at the same addresses.

    Also records, for ``[lean_load]``, how much of what the capture warm-ups
    allocated is still live (a LOAD that skips them must not need any of it)."""
    offset = alloc_offset()
    ranges = fops.get_live_region_ranges()
    if "capture_warmups" in _lean:
        _lean["capture_warmups"]["bytes"] = sum(e - s for s, e in _warmup_windows)
        _lean["capture_warmups"]["leftover_bytes"] = fconfig.overlap_bytes(
            held_ranges(), _warmup_windows
        )
    with open(os.path.join(workspace_dir, FINAL_ALLOC_OFFSET), "w") as f:
        json.dump(
            {
                "final_alloc_offset": offset,
                "live_ranges": ranges,
                "points": _points,
                "lean_load": _lean,
            },
            f,
        )
    log.info("[foundry] final_alloc_offset %.2f GiB, %d live ranges", offset / 2**30, len(ranges))
    if _lean:
        log.info("[foundry] SAVE: lean LOAD record %s", json.dumps(_lean))
    return offset


def archived_layout() -> dict[str, Any]:
    """LOAD: SAVE's layout of this rank."""
    global _layout
    if _layout is None:
        cfg = get_config()
        if cfg is None or cfg.workspace_dir is None:
            raise RuntimeError("[foundry] LOAD has no rank workspace directory")
        with open(os.path.join(cfg.workspace_dir, FINAL_ALLOC_OFFSET)) as f:
            _layout = json.load(f)
    return _layout


def layout_mismatch(point: str) -> str | None:
    """LOAD: why the cursor at ``point`` is not SAVE's, or None."""
    return fconfig.layout_mismatch(archived_layout(), point, alloc_offset())


def model_storages(model: torch.nn.Module) -> list[tuple[str, int, int]]:
    """``(tensor name, storage address, storage bytes)`` of every CUDA parameter
    and buffer of ``model`` (every name of a shared tensor)."""
    return [
        (name, t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        for name, t in (
            *model.named_parameters(remove_duplicate=False),
            *model.named_buffers(remove_duplicate=False),
        )
        if t is not None and t.is_cuda
    ]


def weights_refusal(model: torch.nn.Module, declared: list | tuple = ()) -> str | None:
    """SAVE and LOAD, after the weight load: why the model's weights rule out
    persisting its graphs, or None (``check_weights``; ``declared``: the
    process's external weights, ``external_weights.declared()``)."""
    return check_weights(model_storages(model), declared)


def check_weights(storages: list[tuple[str, int, int]], declared: list | tuple = ()) -> str | None:
    """Every storage must lie in the region or in a declared external window.
    With declarations, SAVE records them and the storages inside them
    (``EXTERNAL_WEIGHTS``); LOAD refuses unless its own record equals SAVE's
    (same windows and tokens, every such storage at SAVE's address)."""
    from foundry.integration import external_weights as ext

    cfg = get_config()
    region = (cfg.base_addr, cfg.base_addr + parse_size(cfg.region_size))
    declared = list(declared)
    reason = ext.declaration_refusal(declared, region)
    if reason is None:
        reason = fconfig.weights_outside_region_refusal(
            [(ptr, nbytes) for _, ptr, nbytes in storages], *region, ext.windows(declared)
        )
    if reason is not None:
        return reason
    current = ext.record(storages, declared)
    path = Path(cfg.workspace_dir) / EXTERNAL_WEIGHTS
    if cfg.mode == CUDAGraphExtensionMode.SAVE:
        if declared:
            path.write_text(json.dumps(current))
            log.info(
                "[foundry] SAVE: %d model tensors in external weights %s",
                len(current["storages"]),
                [d.name for d in declared],
            )
        return None
    try:
        saved = json.loads(path.read_text()) if path.is_file() else None
    except (OSError, ValueError) as e:
        return f"the archive's {EXTERNAL_WEIGHTS} cannot be read: {e}"
    reason = ext.mismatch(saved, current)
    if reason is None and declared:
        log.info(
            "[foundry] LOAD: external weights %s as on SAVE (%d model tensors at SAVE's addresses)",
            [d.name for d in declared],
            len(current["storages"]),
        )
    return reason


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
    try:
        from vllm.v1.attention.backends.flashinfer import (
            FlashInferMetadataBuilder,
            _get_trtllm_workspace_buffer,
        )
    except ImportError:
        return
    _get_trtllm_workspace_buffer()
    for b in metadata_builders or ():
        if isinstance(b, FlashInferMetadataBuilder):
            b._get_workspace_buffer()


def _preallocate_flashinfer_allreduce_workspace(vllm_config: Any) -> None:
    """Create FlashInfer's fused all-reduce workspace before graph capture.

    Models such as DeepSeek V3.2 / GLM-5 call the fused all-reduce + RMSNorm,
    which creates its workspace on first use. A lean SAVE skips the warmup
    forward, so the first use would be inside the capture, and LOAD runs no
    forward at all. Calling the same function here, at the same point on SAVE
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


def _uses_flashinfer_attention(vllm_config: Any) -> bool:
    for layer in vllm_config.compilation_config.static_forward_context.values():
        backend = getattr(layer, "attn_backend", None)
        if backend is not None and backend.get_name() == "FLASHINFER":
            return True
    return False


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


def prepare_profiling_state(vllm_config: Any) -> None:
    """At the start of vLLM's profile run, SAVE and LOAD alike: create the
    state vLLM otherwise creates lazily inside its graph-memory estimate
    (FlashInfer's TRT-LLM attention workspace when a layer uses FlashInfer,
    vLLM's FlashInfer all-reduce workspace), so the estimate leaves nothing
    behind; with a memory plan, where the profile run would start
    (vllm#74842 builds the attention workspaces at this point in vLLM
    itself). Memory made here counts in the profile run's peak instead of the
    estimate, so the KV budget is unchanged.
    ``prepare_graph_capture`` later finds them made."""
    if _uses_flashinfer_attention(vllm_config):
        from vllm.v1.attention.backends.flashinfer import _get_trtllm_workspace_buffer

        _get_trtllm_workspace_buffer()
    _preallocate_flashinfer_standalone_allreduce_workspace(vllm_config)


_capture_streams: set[int] = set()


def prepare_capture_stream() -> None:
    """Before the first warm-up or capture on vLLM's graph-capture stream (the
    current stream), SAVE and LOAD alike: the cuBLAS workspace of that stream,
    which the first warm-up GEMM would otherwise create (and keep) inside the
    warm-ups."""
    stream = torch.cuda.current_stream().cuda_stream
    if stream in _capture_streams:
        return
    _capture_streams.add(stream)
    fops.preallocate_cublas_workspaces()


def _eager_deep_gemm_init() -> None:
    """Run vLLM's DeepGEMM ``_lazy_init`` before the first capture.

    Its first call imports DeepGEMM and enables PDL, which calls
    ``cudaFree(nullptr)``: inside a capture that is
    cudaErrorStreamCaptureUnsupported and invalidates the capture. A SAVE
    without the capture warm-up (experimental ``skip_capture_warmup``) makes
    its first DeepGEMM call inside the first capture (block-FP8 MoE, e.g.
    Qwen3-30B-A3B-FP8 with DeepEP low latency). A no-op where DeepGEMM is
    off, absent or already initialized."""
    try:
        from vllm.utils import deep_gemm as dg

        if dg.is_deep_gemm_supported():
            dg._lazy_init()
    except Exception as e:  # noqa: BLE001 - optional component
        log.debug("[foundry] DeepGEMM eager init skipped: %s", e)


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
