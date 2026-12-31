# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""The prepare step: every buffer vLLM would create on first use, made before
the captures (``ENTRIES``).

Many backends make a buffer in their first call and keep it. Natively a warm-up
makes that call. SAVE and LOAD run no warm-up: on SAVE the first call would be
inside a capture, and a LOAD never makes it, so a restored graph would read
memory nobody filled. Each such buffer therefore has an entry here: a name,
whether this model needs it, and vLLM's own function that makes it at full size.

- **Whether** an entry applies depends only on what vLLM selected for the
  loaded model (``selection.Selection``), never on which libraries can be
  imported. An entry that always applies initializes a library whose first call
  is illegal inside a capture; it makes no buffer a graph reads.
- **When**: entries run in the order of ``ENTRIES``, at two points that a
  recording start, SAVE and LOAD reach alike. ``SIZING`` is the start of vLLM's
  profile run, or with a memory plan the place where it would start: before the
  KV cache, so its size leaves room for them. ``CAPTURE`` is right before the
  first capture or restore, for what needs an object that exists only then.
- **Sizes** are measured as each entry runs, logged with its name, and kept in
  the memory plan.

To support a backend that keeps state from its first call, add one entry. State
without an entry is found on SAVE, which then writes no archive and names it
(:func:`missed`, ``breakable_ops.leftover_reason``).
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

import foundry as foundry_pkg
from foundry import ops as fops
from foundry.integration.vllm.selection import Selection

log = logging.getLogger("vllm.foundry.prepare")

SIZING = "sizing"
CAPTURE = "capture"


@dataclass(frozen=True)
class Context:
    """What the entries read: the model's selection, the configuration (for
    sizes) and, at ``CAPTURE``, the objects that exist only then."""

    selection: Selection
    vllm_config: Any
    device: Any = None
    metadata_builders: tuple[Any, ...] = ()
    graph_manager: Any = None


@dataclass(frozen=True)
class Entry:
    name: str
    point: str
    applies: Callable[[Selection], bool]
    make: Callable[[Context], None]
    # Whether the process holds the buffer, for the check at the end of SAVE.
    # None: a library's initialization, or a buffer this check cannot see.
    exists: Callable[[], bool] | None = None


def _device() -> torch.device:
    return torch.device("cuda", torch.cuda.current_device())


def _module_global(module: str, name: str) -> Callable[[], bool]:
    """Whether ``module`` is loaded and its global ``name`` is set. Does not
    import it: a module nobody imported made nothing."""
    return lambda: bool(getattr(sys.modules.get(module), name, None) is not None)


def _always(_selection: Selection) -> bool:
    return True


# ---------------------------------------------------------------------------
# Library initialization
# ---------------------------------------------------------------------------


def _init_deep_gemm(_ctx: Context) -> None:
    """vLLM's DeepGEMM ``_lazy_init``. Its first call imports DeepGEMM and
    enables PDL, which calls ``cudaFree(nullptr)``: inside a capture that is
    cudaErrorStreamCaptureUnsupported and invalidates the capture. A no-op where
    DeepGEMM is off, absent or already initialized."""
    try:
        from vllm.utils import deep_gemm as dg

        if dg.is_deep_gemm_supported():
            dg._lazy_init()
    except Exception as e:  # noqa: BLE001 - optional component
        log.debug("[foundry] DeepGEMM eager init skipped: %s", e)


def _init_inductor(ctx: Context) -> None:
    """``torch._inductor.fx_passes.joint_graph.lazy_init``. Its first call
    copies CPU constants to the device, which is illegal inside a capture. Only
    this one is run early: the other ``lazy_init`` functions are cached on their
    argument, and inductor calls them with none, so running them with a device
    would register their patterns twice."""
    if ctx.device is None:
        return
    from torch._inductor.fx_passes.joint_graph import lazy_init

    lazy_init(ctx.device)


def _probe_norm_cluster_size(_ctx: Context) -> None:
    """The driver probe of FlashInfer's CuTe norm kernels (FlashInfer 0.7.6:
    ``_probe_max_cluster_n``, cached per device). The first norm of a process
    loads a small CUDA module to ask for the largest cluster a kernel may launch
    with; inside a capture that invalidates the capture. A no-op with an older
    FlashInfer."""
    try:
        from flashinfer.norm.utils import _probe_max_cluster_n
    except ImportError:
        return
    _probe_max_cluster_n(torch.cuda.current_device())


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

_FLASHINFER = "vllm.v1.attention.backends.flashinfer"
_FLASHINFER_MLA = "vllm.v1.attention.backends.mla.flashinfer_mla"
_FLASHINFER_MLA_SPARSE = "vllm.v1.attention.backends.mla.flashinfer_mla_sparse"

# These share one workspace, which the first forward of each layer makes
# (``_prepare_mqa_kernel``) unless decode context parallelism sized it when the
# metadata builder was made.
_SPARSE_MLA_BACKENDS = frozenset(
    {"FLASHINFER_MLA_SPARSE", "FLASHINFER_MLA_SPARSE_SM90", "FLASHINFER_MLA_SPARSE_SM120"}
)


def _make_trtllm_attention_workspace(_ctx: Context) -> None:
    from vllm.v1.attention.backends.flashinfer import _get_trtllm_workspace_buffer

    _get_trtllm_workspace_buffer()


def _make_mla_workspace(ctx: Context) -> None:
    """The dense MLA decode workspace and TRT-LLM's multi-CTA KV counters, as
    the first forward of ``FlashInferMLAImpl`` makes them (``forward_mqa``).
    Both start as zeros: the kernel resets the counters after each launch, but
    never clears them before the first. Without decode context parallelism
    (refused) the kernel returns no LSE and sees the layer's own head count."""
    from flashinfer.utils import get_device_sm_count, get_trtllm_gen_multi_ctas_kv_counter_bytes
    from vllm.v1.attention.backends.mla import flashinfer_mla as mla

    mla._get_workspace_buffer(return_lse=False)
    device = _device()
    for impl in ctx.selection.attention_impls:
        max_batch = getattr(impl, "_mla_counter_max_batch", None)
        if max_batch is None or mla._select_mla_decode_backend(impl.num_heads) is not None:
            continue
        nbytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
            max_batch, impl.num_heads, get_device_sm_count(device)
        )
        mla._get_multi_ctas_kv_counter_buffer(nbytes, device)


def _make_sparse_mla_workspace(_ctx: Context) -> None:
    from vllm.v1.attention.backends.mla import flashinfer_mla_sparse

    flashinfer_mla_sparse._get_workspace_buffer(_device())


def _make_metadata_workspaces(ctx: Context) -> None:
    """The workspace of each attention group's metadata builder that uses
    FlashInfer (a composite shares one between its halves: ask the composite)."""
    from vllm.v1.attention.backends.flashinfer import FlashInferMetadataBuilder

    def uses_flashinfer(builder: Any) -> bool:
        return isinstance(builder, FlashInferMetadataBuilder) or any(
            uses_flashinfer(b) for b in getattr(builder, "_builders", ())
        )

    for builder in ctx.metadata_builders:
        if uses_flashinfer(builder):
            builder._get_workspace_buffer()


def _make_mqa_logits_unit_scales(ctx: Context) -> None:
    """vLLM's unit MX scales for the DSA indexer's MQA logits
    (``deep_gemm._unit_mx_scales``), filled, and sized for the largest batch.
    vLLM uses them on SM100 only."""
    from vllm.utils import deep_gemm as dg

    if not dg.mqa_logits_use_mx_scales():
        return
    config = ctx.vllm_config
    heads = getattr(config.model_config.hf_text_config, "index_n_heads", None)
    if not heads:
        return
    tokens = max(
        int(config.scheduler_config.max_num_batched_tokens or 0),
        int(config.compilation_config.max_cudagraph_capture_size or 0),
    )
    numel = tokens * int(heads)
    device = _device()
    bufs = dg._unit_mx_scales.setdefault(device, [])
    if numel and (not bufs or bufs[-1].numel() < numel):
        bufs.append(torch.full((numel,), dg._UNIT_UE8M0_X4, dtype=torch.int32, device=device))


def _unit_scales_exist() -> bool:
    return any(getattr(sys.modules.get("vllm.utils.deep_gemm"), "_unit_mx_scales", {}).values())


# ---------------------------------------------------------------------------
# Gated DeltaNet
# ---------------------------------------------------------------------------

_GDN_TENSORMAPS = "gdn_prefill_tensormaps"


def _make_gdn_prefill_tensormaps(_ctx: Context) -> None:
    """FlashInfer's process-wide tensor maps of its GDN prefill kernel: 128
    bytes per SM. SM90 and SM120 only: the SM100 kernel allocates per call. The
    context-parallel kernels (few sequences) keep buffers sized by the batch;
    they are not made here, and a SAVE that creates one inside a capture writes
    no archive (``breakable_ops.leftover_reason``)."""
    from flashinfer.utils import _get_cache_buf, get_compute_capability, get_device_sm_count

    device = _device()
    if get_compute_capability(device)[0] in (9, 12):
        _get_cache_buf(_GDN_TENSORMAPS, get_device_sm_count(device) * 128, device)


def _gdn_prefill_tensormaps_exist() -> bool:
    cache = getattr(sys.modules.get("flashinfer.utils"), "_cache_buf", {})
    return any(name == _GDN_TENSORMAPS for name, _device in cache)


# ---------------------------------------------------------------------------
# Tensor-parallel all-reduce
# ---------------------------------------------------------------------------

_FUSED_NORMS = frozenset(
    {
        "fused_allreduce_gemma_rms_norm",
        "fused_allreduce_gemma_rms_norm_quant",
        "fused_allreduce_rms_norm",
        "flashinfer_trtllm_fused_allreduce_norm",
    }
)


def _uses_all_reduce_workspace(selection: Selection) -> bool:
    return selection.tp_size > 1 and (
        selection.flashinfer_all_reduce is not None or bool(selection.functions & _FUSED_NORMS)
    )


def _make_all_reduce_workspace(ctx: Context) -> None:
    """vLLM's FlashInfer all-reduce workspace. The process has one: standalone
    all-reduces and the fused all-reduce + RMSNorm (DeepSeek V3.2, GLM-5,
    Qwen3.5) share it, whichever comes first makes it. Its kernels read peer
    buffers through a device table this process fills, so a restored graph uses
    this process's peer mappings."""
    model = ctx.vllm_config.model_config
    fi_ar = ctx.selection.flashinfer_all_reduce
    if fi_ar is not None:
        fi_ar._ensure_workspace(model.get_hidden_size(), model.dtype)
        return
    from vllm.model_executor.layers import fused_allreduce_gemma_rms_norm as fused

    probe = torch.empty((1, model.get_hidden_size()), dtype=model.dtype, device=_device())
    fused._can_use_flashinfer(probe, ctx.selection.tp_size)


_FUSED_NORM = "vllm.models.common.ops.fused_allreduce_rms_norm"


def _make_zero_residual(ctx: Context) -> None:
    """The zeros vLLM 0.36 passes to the fused all-reduce + RMSNorm for a layer
    without a residual (Hunyuan V4 Flash), one all-reduce limit large (at most
    64 MiB). vLLM refuses to make them inside a capture. vLLM 0.34 has none."""
    from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import _can_use_flashinfer
    from vllm.models.common.ops import fused_allreduce_rms_norm as fused

    if not hasattr(fused, "_zero_residual"):
        return
    model = ctx.vllm_config.model_config
    probe = torch.empty((1, model.get_hidden_size()), dtype=model.dtype, device=_device())
    ok, max_tokens = _can_use_flashinfer(probe, ctx.selection.tp_size)
    if ok:
        fused._zero_residual(probe, max_tokens)


# ---------------------------------------------------------------------------
# MoE, graph outputs, cuBLAS
# ---------------------------------------------------------------------------


def _reserve_moe_permute_scratch(ctx: Context) -> None:
    """vLLM's MoE permute scratch (``MoEPermuteScratch``), as the profile run's
    largest batch would grow it: the most tokens one MoE call sees (the
    scheduler's ``max_num_batched_tokens``, times the MoE data-parallel size,
    whose ranks' tokens an all-gather can join) times the layer's top-k. vLLM
    keeps one per expert count in its workspace manager; a later larger batch
    would reallocate it (LOAD: under the restored graphs) or hit the locked
    workspace (SAVE)."""
    max_tokens = ctx.vllm_config.scheduler_config.max_num_batched_tokens
    for moe_config, get_scratch in ctx.selection.moe_permute:
        scratch = get_scratch()
        if scratch is not None:
            dp = max(1, moe_config.moe_parallel_config.dp_size)
            scratch.reserve(max_tokens * dp * moe_config.experts_per_token)


def _make_graph_outputs(ctx: Context) -> None:
    """The persistent buffer the FULL graphs of vLLM's ``ModelCudaGraphManager``
    write their output to, at the size its first warm-up gives it
    (``store_capture_output``): the widest captured batch, by the model's hidden
    size, in the model's dtype. Speculative decoding (the auxiliary hidden
    states) and pipeline parallelism (intermediate tensors) are refused
    (``support.config_unsupported_reason``), so the last rank's hidden states
    are the only output. A model whose output has another width fails SAVE's
    first capture when vLLM copies into the buffer."""
    manager = ctx.graph_manager
    if manager is None or not manager.is_last_pp_rank or manager.hidden_states is not None:
        return
    max_tokens = max(
        (d.num_tokens for descs in manager._capture_descs.values() for d in descs), default=0
    )
    if max_tokens == 0:
        return
    model = ctx.vllm_config.model_config
    manager.hidden_states = torch.empty(
        (max_tokens, model.get_hidden_size()), dtype=model.dtype, device=manager.device
    )


def _make_cublas_workspaces(_ctx: Context) -> None:
    """The cuBLAS workspaces of the current stream and of Foundry's capture
    stream. cuBLAS keeps one per stream; vLLM's own capture stream gets its in
    :func:`prepare_capture_stream`."""
    fops.preallocate_cublas_workspaces()
    if foundry_pkg.graph.default_capture_stream is None:
        foundry_pkg.graph.default_capture_stream = torch.cuda.Stream()
    with torch.cuda.stream(foundry_pkg.graph.default_capture_stream):
        fops.preallocate_cublas_workspaces()


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------

# In the order they run. The order is part of the memory layout.
ENTRIES: tuple[Entry, ...] = (
    Entry("DeepGEMM", SIZING, _always, _init_deep_gemm),
    Entry("FlashInfer norm probe", SIZING, _always, _probe_norm_cluster_size),
    Entry(
        "FlashInfer attention workspace",
        SIZING,
        lambda s: "FLASHINFER" in s.attention_backends,
        _make_trtllm_attention_workspace,
        _module_global(_FLASHINFER, "trtllm_workspace_buffer"),
    ),
    Entry(
        "FlashInfer MLA workspace and KV counters",
        SIZING,
        lambda s: "FLASHINFER_MLA" in s.attention_backends,
        _make_mla_workspace,
        _module_global(_FLASHINFER_MLA, "_fi_workspace"),
    ),
    Entry(
        "FlashInfer sparse MLA workspace",
        SIZING,
        lambda s: bool(s.attention_backends & _SPARSE_MLA_BACKENDS),
        _make_sparse_mla_workspace,
        _module_global(_FLASHINFER_MLA_SPARSE, "_fi_sparse_workspace"),
    ),
    Entry(
        "FlashInfer GDN prefill tensor maps",
        SIZING,
        lambda s: "flashinfer" in s.gdn_prefill_backends,
        _make_gdn_prefill_tensormaps,
        _gdn_prefill_tensormaps_exist,
    ),
    Entry(
        "FlashInfer all-reduce workspace",
        SIZING,
        _uses_all_reduce_workspace,
        _make_all_reduce_workspace,
        _module_global(
            "vllm.distributed.device_communicators.flashinfer_all_reduce", "_fi_ar_workspace"
        ),
    ),
    Entry(
        "zero residual of the fused norm",
        SIZING,
        lambda s: s.tp_size > 1 and "fused_allreduce_rms_norm" in s.functions,
        _make_zero_residual,
        lambda: bool(getattr(sys.modules.get(_FUSED_NORM), "_zero_residuals", None)),
    ),
    Entry(
        "DSA indexer unit scales",
        SIZING,
        lambda s: "mqa_logits_mx_inputs" in s.functions,
        _make_mqa_logits_unit_scales,
        _unit_scales_exist,
    ),
    Entry(
        "MoE permute scratch",
        SIZING,
        lambda s: bool(s.moe_permute),
        _reserve_moe_permute_scratch,
    ),
    Entry("torch.compile constants", CAPTURE, _always, _init_inductor),
    Entry("cuBLAS workspaces", CAPTURE, _always, _make_cublas_workspaces),
    Entry(
        "FlashInfer attention metadata workspaces",
        CAPTURE,
        lambda s: "FLASHINFER" in s.attention_backends,
        _make_metadata_workspaces,
    ),
    Entry("graph outputs", CAPTURE, _always, _make_graph_outputs),
)

# Entry name -> bytes, of the entries made in this process.
_made: dict[str, int] = {}
# Entries that did not run, whose buffer another part of vLLM had already
# made when the captures started.
_made_by_vllm: set[str] = set()
_capture_streams: set[int] = set()


def _memory() -> tuple[int, int, int]:
    free, total = torch.cuda.mem_get_info()
    return torch.cuda.memory_allocated(), torch.cuda.memory_reserved(), total - free


def _measured(before: tuple[int, int, int], after: tuple[int, int, int]) -> int:
    """Bytes allocated between two ``_memory`` calls: through torch, plus the
    device memory a library took itself (torch's own segments count once). Not
    from the region's cursor: a library may reserve far more addresses than it
    maps (FlashInfer's all-reduce workspace)."""
    allocated, reserved, used = (a - b for a, b in zip(after, before))
    return max(0, allocated) + max(0, used - max(0, reserved))


def prepare(point: str, ctx: Context) -> dict[str, int]:
    """Run the entries of ``point`` that apply, in order; each once per process.
    Returns the bytes of each. A caller without the ``SIZING`` point (vLLM's own
    interface) runs vLLM's warm-ups, which make the buffers of those entries."""
    made = {}
    for entry in ENTRIES:
        if entry.name in _made:
            continue
        if point == CAPTURE and entry.exists is not None and entry.exists():
            _made_by_vllm.add(entry.name)
        if entry.point != point or not entry.applies(ctx.selection):
            continue
        before = _memory()
        entry.make(ctx)
        made[entry.name] = _made[entry.name] = _measured(before, _memory())
    log.info(
        "[foundry] prepared at %s: %s",
        point,
        ", ".join(f"{name} ({size / 2**20:.1f} MiB)" for name, size in made.items()) or "nothing",
    )
    return made


def prepared() -> dict[str, int]:
    """Entry name -> bytes, of every entry made so far (the memory plan)."""
    return dict(_made)


def prepare_capture_stream() -> None:
    """Before the first capture on vLLM's graph-capture stream (the current
    stream), SAVE and LOAD alike: the cuBLAS workspace of that stream, which
    the first GEMM on it would otherwise create (and keep) inside a capture."""
    stream = torch.cuda.current_stream().cuda_stream
    if stream in _capture_streams:
        return
    _capture_streams.add(stream)
    fops.preallocate_cublas_workspaces()


def missed() -> str | None:
    """End of SAVE: the entries that did not apply although the captures created
    their buffer, or None. The walk then missed a backend the model runs, and a
    LOAD would not have the buffer."""
    names = [
        entry.name
        for entry in ENTRIES
        if entry.exists is not None
        and entry.name not in _made
        and entry.name not in _made_by_vllm
        and entry.exists()
    ]
    if not names:
        return None
    return f"a capture created a buffer the prepare step did not make: {', '.join(names)}"
