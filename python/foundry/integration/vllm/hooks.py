# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Call-site functions of the Foundry vLLM integration, reached through ``api``.

Each function runs in a vLLM process at the point named in ``api``'s call-site
table. Today ``patches`` calls them from wrapped vLLM functions; vLLM's own
hooks will call ``api`` directly.
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import os
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

from foundry.integration.vllm import config as fconfig
from foundry.integration.vllm import identity, support
from foundry.integration.vllm.api import INTEGRATION_API_VERSION, Unsupported
from foundry.integration.vllm.config import (
    KV_CACHE_BUDGET,
    LAYOUT_POINTS,
    CUDAGraphExtensionMode,
    get_config,
    get_graph_extension_mode,
    require_workspace_dir,
)

log = logging.getLogger("vllm.foundry.hooks")

# This engine's identity, computed before distributed init; SAVE writes it.
_identity: dict[str, Any] | None = None
# Lean LOAD ([lean_load]): SAVE's cursor where vLLM's graph-memory estimate
# began; whether this LOAD skips the warm-ups before restored graphs; which
# passes it skipped (for the init summary).
_estimate_start: int | None = None
# SAVE: bytes allocated in torch's caching allocator when the estimate began.
_estimate_torch_start: int | None = None
_skip_restore_warmups = False
_lean_skipped: list[str] = []
# Capture modes whose first warm-up ran in this capture_model (lean LOAD runs
# the first warm-up of each mode, as SAVE did, and skips the others).
_warmed_modes: set[Any] = set()
# Archive key -> capture descriptor of the FULL graphs captured so far.
_full_graph_keys: dict[Any, Any] = {}
# The step of this process's fallback, if any (``deactivate``).
_fallback_step: str | None = None
# The engine's all-to-all allocates through NVSHMEM (``support.NVSHMEM_ALL2ALL``).
_uses_nvshmem = False
# The worker's VllmConfig, from before_distributed_init (the lean LOAD's stand-in
# for the profile run it skips needs it: ``replay_kv_budget``).
_vllm_config: Any = None
# An all-to-all buffer not where the archived graphs expect it, found while the
# model was built (``refuse_ep_buffer``); refused at ``weights_loaded``.
_ep_buffer_refusal: str | None = None
_weights_checked = False

# Steps whose refusal follows only from the engine configuration, which every
# rank of an engine shares: they refuse on every rank alike, so the ranks need
# not agree over a collective after them (``after_distributed_init``).
SHARED_REFUSAL_STEPS = ("config",)


def active() -> bool:
    return get_graph_extension_mode() != CUDAGraphExtensionMode.NONE


def deactivate(step: str, reason: str, quiet: bool = False) -> None:
    global _fallback_step
    cfg = get_config()
    if cfg is None or cfg.mode == CUDAGraphExtensionMode.NONE:
        return
    _fallback_step = step
    if quiet:
        log.info("[foundry] CUDA graph persistence off (%s: %s)", step, reason)
    else:
        log.warning(
            "[foundry] CUDA graph persistence not used (unsupported at %s: %s); "
            "capturing CUDA graphs natively",
            step,
            reason,
        )
    if support.hook_preloaded():
        from foundry.integration.vllm import runtime as rt

        rt.leave_graph_extension()
    cfg.mode = CUDAGraphExtensionMode.NONE


def child_environment(environ: Mapping[str, str]) -> dict[str, str]:
    return fconfig.child_environment(get_config(), environ)


# ---------------------------------------------------------------------------
# Distributed init
# ---------------------------------------------------------------------------


def before_distributed_init(vllm_config: Any) -> None:
    """Refuse what cannot be persisted (raise ``Unsupported``), disable custom
    all-reduce, then set up the region (and, on LOAD, the CUDA modules) before
    any communicator exists.

    The configuration refusals come first: every rank sees the same
    configuration, so they refuse alike and leave custom all-reduce on. After
    them, custom all-reduce is disabled on every rank before the checks that
    can differ per rank (the hook, the archive), so that the communicators vLLM
    creates next are built alike; ``after_distributed_init`` then makes every
    rank fall back if any did."""
    global _identity, _uses_nvshmem, _vllm_config
    if not active():
        return
    _vllm_config = vllm_config
    cfg = get_config()
    refused = support.config_unsupported_reason(vllm_config)
    if refused is not None:
        reason, quiet = refused
        raise Unsupported("config", reason, quiet=quiet)
    parallel = vllm_config.parallel_config
    _uses_nvshmem = getattr(parallel, "enable_expert_parallel", True) and (
        getattr(parallel, "all2all_backend", None) in support.NVSHMEM_ALL2ALL
    )
    excluded = cfg.identity
    try:
        if excluded.excluded_fields:
            config_digest = identity.vllm_config_digest(vllm_config, excluded.fields())
        else:
            config_digest = identity.vllm_config_digest(vllm_config)
    except (TypeError, ValueError) as e:
        raise Unsupported("config", f"the vLLM config cannot be fingerprinted: {e}") from e

    # vLLM's custom all-reduce registers each captured input's IPC handle with
    # its peers after capture, and LOAD captures nothing: off while Foundry is
    # active. Decode all-reduces run in FlashInfer (its workspace is created at
    # a fixed point, runtime.prepare_graph_capture); larger ones fall through
    # to torch symmetric memory or NCCL (an eager step in breakable graphs).
    # A later fallback keeps it off: the communicators exist by then.
    if not parallel.disable_custom_all_reduce:
        parallel.disable_custom_all_reduce = True
        log.info("[foundry] custom all-reduce disabled while CUDA graphs are persisted")

    if not support.hook_preloaded():
        raise Unsupported(
            "process",
            "Foundry's libcuda_hook.so is not preloaded in this process (an in-process "
            "engine core, or the plugin did not run before the engine processes started)",
        )
    # Every rank of the engine: all DP ranks of an expert-parallel world.
    ranks = fconfig.engine_ranks(parallel)
    _identity = identity.compute_identity(
        config_digest=config_digest,
        env_digest=(
            identity.vllm_env_digest(os.environ, tuple(excluded.excluded_env))
            if excluded.excluded_env
            else identity.vllm_env_digest(os.environ)
        ),
        hardware=identity.describe_device(),
        software=identity.software_versions(),
        experimental=cfg.experimental.enabled(),
        world_size=len(ranks),
        api_version=INTEGRATION_API_VERSION,
        region=fconfig.region_identity(cfg),
        identity_excluded=excluded.recorded(),
        external_weights=cfg.accept_external_weights,
    )
    if cfg.workspace_root is None:
        cfg.workspace_root = fconfig.default_workspace_root(_vllm_cache_root(), _identity)
        log.info("[foundry] archive %s (default under VLLM_CACHE_ROOT)", cfg.workspace_root)
    if cfg.mode == CUDAGraphExtensionMode.LOAD:
        reason = identity.archive_unusable_reason(cfg.workspace_root, ranks, _identity)
        if reason is not None:
            raise Unsupported("archive", reason)
    else:
        reason = fconfig.save_target_refusal(
            Path(cfg.workspace_root) / f"rank_{fconfig.compute_rank(parallel)}"
        )
        if reason is not None:
            raise Unsupported("archive", reason)

    from foundry.integration.vllm import runtime as rt

    rt.setup_graph_extension(parallel)


def _vllm_cache_root() -> str:
    import vllm.envs as envs

    return envs.VLLM_CACHE_ROOT


def after_distributed_init() -> None:
    """Every rank, active or not, right after vLLM's distributed init: the
    ranks agree (one CPU-group all-reduce) whether every one of them is still
    active, before any other Foundry collective. When one fell back, all do.
    After a refusal of the configuration (``SHARED_REFUSAL_STEPS``) there is
    nothing to agree on, and no collective runs."""
    if get_config() is None:
        return
    ok = active()
    if not ok and _fallback_step in SHARED_REFUSAL_STEPS:
        # Every rank refused at the same step; no collective. A rank of a
        # multi-node engine on another node never loads Foundry's patches, so
        # it could never join one.
        return
    if not _all_ranks_agree(ok):
        if ok:
            deactivate(
                "distributed init", "another rank of this engine cannot persist its CUDA graphs"
            )
        return
    _runtime().skip_to_scratch_boundary()


# ---------------------------------------------------------------------------
# Memory layout. SAVE records the region cursor at each layout point
# (``config.LAYOUT_POINTS``); LOAD checks it reaches each at the same offset
# and maps SAVE's live ranges in two steps (``config.PREMAP_STEPS``): the
# weights before the weight load, the KV cache and graph memory after vLLM's
# profiling. Until the KV step, a LOAD that cannot keep SAVE's layout falls
# back to a native start; every rank takes the same branch.
# ---------------------------------------------------------------------------


def _runtime():
    from foundry.integration.vllm import runtime as rt

    return rt


def _all_ranks_agree(ok: bool) -> bool:
    """True when ``ok`` holds on every rank of the engine (over vLLM's world
    CPU group; vLLM's own init steps run on every rank in the same order)."""
    from torch.distributed import ReduceOp
    from vllm.distributed.parallel_state import get_world_group
    from vllm.distributed.utils import all_reduce_int

    return bool(all_reduce_int(get_world_group().cpu_group, int(ok), ReduceOp.MIN))


def _continue_on_every_rank(step: str, reason: str | None, other: str) -> bool:
    """Continue when no rank has a ``reason`` to stop; otherwise every rank
    falls back to a native start at ``step`` (``other``: the reason a rank
    without its own logs)."""
    if _all_ranks_agree(reason is None):
        return True
    deactivate(step, reason or other)
    return False


def _keeps_layout(step: str, reason: str | None) -> bool:
    """Continue when no rank has a ``reason`` to stop (on LOAD: every rank keeps
    SAVE's layout); else fall back to a native start on all of them (nothing
    was restored yet)."""
    return _continue_on_every_rank(
        step, reason, "another rank of this engine cannot persist its CUDA graphs"
    )


def before_load_model() -> None:
    mode = get_graph_extension_mode()
    if mode == CUDAGraphExtensionMode.SAVE:
        _runtime().record_layout_point("load_model")
    elif mode == CUDAGraphExtensionMode.LOAD:
        rt = _runtime()
        if not _keeps_layout("load_model", rt.layout_mismatch("load_model")):
            return
        # Weight tensors get the addresses the archived graphs reference.
        rt.premap("weights", *rt.premap_plan("weights"))


def declare_external_weights(name: str, ranges: Any, token: str) -> None:
    """Record a declaration (``external_weights.declare``); the weight check
    at ``after_load_model`` uses it. Process state, kept also while inactive:
    it never starts a collective and never falls back by itself."""
    from foundry.integration import external_weights

    decl = external_weights.declare(name, ranges, token)
    log.info(
        "[foundry] external weights %r: %d ranges (%.2f GiB), token %s",
        decl.name,
        len(decl.ranges),
        sum(size for _, size in decl.ranges) / 2**30,
        decl.token[:48],
    )


def refuse_ep_buffer(reason: str) -> None:
    """An interim all-to-all patch found its buffer outside the fixed window
    the archived graphs use. Before the weights are checked (the buffers are
    built with the model) every rank falls back there, together; after, the
    graphs may already be restored, so it is an error."""
    global _ep_buffer_refusal
    if not active():
        return
    if _weights_checked:
        raise RuntimeError(f"[foundry] {reason}")
    log.warning("[foundry] %s", reason)
    _ep_buffer_refusal = _ep_buffer_refusal or reason


def after_load_model(model: Any = None) -> None:
    global _weights_checked
    mode = get_graph_extension_mode()
    if mode == CUDAGraphExtensionMode.NONE:
        return
    _weights_checked = True
    rt = _runtime()
    if mode == CUDAGraphExtensionMode.SAVE:
        rt.record_layout_point("weights_loaded")
    # SAVE and LOAD: the graphs reference the weights by address, so the
    # weights must sit inside the region (``config.weights_outside_region_refusal``)
    # or in declared external weights at SAVE's addresses (``runtime.check_weights``).
    if model is None:
        reason = "after_load_model got no model, so the weights' addresses cannot be checked"
    else:
        from foundry.integration import external_weights

        declared = external_weights.declared()
        if declared and not get_config().accept_external_weights:
            reason = (
                f"external weights {[d.name for d in declared]} were declared, but the TOML "
                "does not set accept_external_weights = true"
            )
        else:
            reason = rt.weights_refusal(model, declared)
    if reason is None:
        reason = _ep_buffer_refusal
    if reason is None and mode == CUDAGraphExtensionMode.LOAD:
        reason = rt.layout_mismatch("weights_loaded")
    if _keeps_layout("weights_loaded", reason) and mode == CUDAGraphExtensionMode.LOAD:
        _bind_nvshmem()


def _bind_nvshmem() -> None:
    """LOAD: the restored CUDA modules were loaded before NVSHMEM existed (at
    ``before_distributed_init``), so the NVSHMEM device state they hold is not
    initialized. The model's construction built the all-to-all buffer, which
    brought NVSHMEM up: bind it into those modules before any restored graph
    runs. Nothing to do for an all-to-all without NVSHMEM."""
    if not _uses_nvshmem:
        return
    from foundry import ops as fops

    t = time.perf_counter()
    n = fops.init_nvshmem_for_loaded_modules()
    log.info(
        "[foundry] LOAD bound NVSHMEM into %d restored CUDA modules (%.3f s)",
        n,
        time.perf_counter() - t,
    )


# ---------------------------------------------------------------------------
# KV budget: SAVE records it, LOAD reuses it at SAVE's addresses.
# ---------------------------------------------------------------------------


def _archived_kv_budget(workspace_dir: str) -> int:
    data = json.loads((Path(workspace_dir) / KV_CACHE_BUDGET).read_text())
    return int(data["available_bytes"])


def _place_kv_cache(archived: int, measured: int | None) -> bool:
    """LOAD, right before vLLM allocates the KV cache: map SAVE's KV cache and
    the graph memory after it, or fall back natively when this GPU cannot
    hold them (False). After this point a failure is an error."""
    rt = _runtime()
    reason = rt.layout_mismatch("kv_cache")
    if reason is None:
        ranges, end, nbytes = rt.premap_plan("kv_cache")
        reason = fconfig.kv_placement_refusal(
            archived_budget=archived,
            measured_budget=measured,
            premap_bytes=nbytes,
            free_bytes=rt.free_device_memory(),
        )
    if not _keeps_layout("kv_cache", reason):
        return False
    rt.premap("kv_cache", ranges, end, nbytes)
    log.info(
        "[foundry] LOAD: KV cache budget %d bytes from SAVE (this start measured %s)",
        archived,
        "nothing (profiling skipped)" if measured is None else f"{measured} bytes",
    )
    from foundry.integration.vllm import graph_ops

    # Build the graph templates in the background while the KV cache is set
    # up. Not earlier: their driver memory would count in vLLM's profiling,
    # which SAVE ran before it had any graph.
    graph_ops.start_graph_builds()
    return True


def replay_kv_budget() -> int | None:
    if get_graph_extension_mode() != CUDAGraphExtensionMode.LOAD:
        return None
    exp = get_config().experimental
    if not (exp.skip_profile_run and exp.skip_cudagraph_memory_profile):
        return None
    import torch

    # EXPERIMENTAL lean LOAD: profiling measures nothing it keeps. Keep only
    # what it does to the allocator (gc + empty_cache around an empty
    # profile), so the allocation sequence matches the lean SAVE's. The lean
    # SAVE's skipped profile run still began with prepare_profile_run, which
    # creates the attention and all-reduce workspaces inside the region (394
    # MiB of FlashInfer workspace on Qwen3-30B-A3B-FP8) before SAVE recorded the
    # kv_cache point: create them here too, or every LOAD falls behind SAVE's
    # cursor there and starts natively.
    gc.collect()
    torch.accelerator.empty_cache()
    if _vllm_config is not None:
        prepare_profile_run(_vllm_config)
        gc.collect()
        torch.accelerator.empty_cache()
    archived = _archived_kv_budget(require_workspace_dir())
    if not _place_kv_cache(archived, None):
        return None  # native: vLLM profiles
    log.info("[foundry] lean LOAD: no profiling")
    return archived


def record_kv_budget(measured: int) -> int:
    mode = get_graph_extension_mode()
    if mode == CUDAGraphExtensionMode.NONE:
        return measured
    workspace_dir = require_workspace_dir()
    if mode == CUDAGraphExtensionMode.SAVE:
        _runtime().record_layout_point("kv_cache")
        (Path(workspace_dir) / KV_CACHE_BUDGET).write_text(
            json.dumps({"available_bytes": measured})
        )
        return measured
    archived = _archived_kv_budget(workspace_dir)
    return archived if _place_kv_cache(archived, measured) else measured


# ---------------------------------------------------------------------------
# Warmups and profiling passes
# ---------------------------------------------------------------------------

# kernel_autotune: vLLM's whole kernel_warmup, always skipped while active (it
# allocates process-dependent workspaces; Foundry archives the CUDA modules the
# graphs use). The others are the EXPERIMENTAL lean switches.
_SKIPS = {
    "kernel_autotune": None,
    "jit": "skip_jit_warmup",
    "profile_run": "skip_profile_run",
    "capture": "skip_capture_warmup",
}


def skip_warmup(kind: str) -> bool:
    if kind not in _SKIPS:
        raise ValueError(f"[foundry] unknown warmup kind {kind!r}")
    if not active():
        return False
    if kind == "capture" and _skip_restore_warmups:
        return get_graph_extension_mode() == CUDAGraphExtensionMode.LOAD
    switch = _SKIPS[kind]
    return switch is None or getattr(get_config().experimental, switch)


def prepare_profile_run(vllm_config: Any) -> None:
    """Start of vLLM's profile run (every rank, SAVE and LOAD): create what
    vLLM's throwaway graph-memory estimate would create lazily
    (``runtime.prepare_profiling_state``)."""
    if not active():
        return
    _runtime().prepare_profiling_state(vllm_config)


def capture_warmup(warmup: Callable[[], Any], mode: Any = None) -> None:
    """The eager warm-up forward before one capture of capture mode ``mode``:
    SAVE runs it and records what it left; LOAD runs it, or, when lean LOAD
    skips the warm-ups, runs only the first of each mode (it creates vLLM's
    persistent output buffers and other state made on first use, which later
    graphs read) and skips the others. The experimental switch skips them all,
    on SAVE and LOAD. Either way the capture stream's cuBLAS workspace is made
    first, outside the warm-up."""
    first = mode not in _warmed_modes
    _warmed_modes.add(mode)
    if active():
        _runtime().prepare_capture_stream()
        if first:
            # SAVE and LOAD alike: the first warm-up of a mode starts from an
            # emptied allocator cache, so it allocates the same whether or not
            # the warm-ups before it ran (a lean LOAD skips them; on SAVE their
            # freed blocks would otherwise serve it).
            _runtime().release_cached_memory()
    if _skip_restore_warmups and get_graph_extension_mode() == CUDAGraphExtensionMode.LOAD:
        if first:
            warmup()
        return
    if skip_warmup("capture"):
        return
    if get_graph_extension_mode() != CUDAGraphExtensionMode.SAVE:
        warmup()
        return
    rt = _runtime()
    start, torch_start = rt.alloc_offset(), rt.torch_allocated()
    warmup()
    rt.record_warmup_window(
        start,
        rt.alloc_offset(),
        torch_left=max(0, rt.torch_allocated() - torch_start),
        replayed=first,
    )


# ---------------------------------------------------------------------------
# Lean LOAD ([lean_load], off by default): LOAD skips a pass SAVE ran when
# SAVE's record shows no allocation from the pass still live in the region, and every rank agrees
# (the passes run collectives). Otherwise LOAD runs it as SAVE did.
# ---------------------------------------------------------------------------


def _lean_record(name: str) -> dict[str, Any] | None:
    return _runtime().archived_layout().get("lean_load", {}).get(name)


def replay_graph_memory_estimate() -> int | None:
    """Top of vLLM's graph-memory estimate (every rank): SAVE's estimate to use
    without running the pass, or None to run it (SAVE records where it
    starts)."""
    global _estimate_start, _estimate_torch_start
    mode = get_graph_extension_mode()
    if mode == CUDAGraphExtensionMode.NONE:
        return None
    rt = _runtime()
    if mode == CUDAGraphExtensionMode.SAVE:
        _estimate_start = rt.alloc_offset()
        _estimate_torch_start = rt.torch_allocated()
        return None
    if not get_config().lean_load.skip_graph_memory_estimate:
        return None
    record = _lean_record("graph_memory_estimate")
    reason = fconfig.estimate_skip_refusal(record, rt.alloc_offset())
    if not _all_ranks_agree(reason is None):
        log.info(
            "[foundry] lean LOAD: running vLLM's graph-memory estimate (%s)",
            reason or "another rank runs it",
        )
        return None
    # The estimate's net effect on SAVE: the allocator cache emptied, the
    # cursor moved past the memory it allocated and released.
    rt.release_cached_memory()
    rt.advance_cursor_to(int(record["end"]))
    _lean_skipped.append("graph_memory_estimate")
    log.info(
        "[foundry] lean LOAD: skipped vLLM's graph-memory estimate; using SAVE's (%d bytes)",
        int(record["bytes"]),
    )
    return int(record["bytes"])


def record_graph_memory_estimate(estimate: int) -> int:
    """After vLLM's graph-memory estimate ran (every rank): SAVE records it,
    where it ended and what it left allocated. Returns ``estimate``."""
    if get_graph_extension_mode() == CUDAGraphExtensionMode.SAVE and _estimate_start is not None:
        rt = _runtime()
        end = rt.alloc_offset()
        rt.record_lean(
            "graph_memory_estimate",
            {
                "start": _estimate_start,
                "end": end,
                "bytes": int(estimate),
                "leftover_bytes": rt.live_bytes_between(_estimate_start, end),
                # Live tensors the pass left anywhere in torch's caching
                # allocator, also inside segments made before it: a LOAD that
                # skipped the pass would serve later allocations from that space
                # and fall behind SAVE's layout.
                "torch_leftover_bytes": max(0, rt.torch_allocated() - _estimate_torch_start),
            },
        )
    return estimate


def release_profiling_state(runner: Any) -> None:
    """After vLLM's graph-memory estimate ran (SAVE, and a LOAD that runs it):
    drop the profiling block tables vLLM's teardown keeps on the runner (it
    replaces them when it sets up the real KV cache), so the estimate leaves
    no live tensor behind, as a LOAD that skips it has none."""
    if not active():
        return
    if hasattr(runner, "block_tables"):
        del runner.block_tables
    _runtime().release_cached_memory()


def _decide_restore_warmups() -> None:
    """LOAD, before the first restore: skip the warm-up before each restored
    graph when SAVE's warm-ups left nothing live (every rank agrees)."""
    global _skip_restore_warmups
    _skip_restore_warmups = False
    cfg = get_config()
    if not cfg.lean_load.skip_restore_warmup or cfg.experimental.skip_capture_warmup:
        return
    reason = fconfig.warmup_skip_refusal(_lean_record("capture_warmups"))
    if _all_ranks_agree(reason is None):
        _skip_restore_warmups = True
        _lean_skipped.append("restore_warmups")
        log.info("[foundry] lean LOAD: no eager warm-up before the restored graphs")
    else:
        log.info(
            "[foundry] lean LOAD: warming up before each restored graph (%s)",
            reason or "another rank does",
        )


@contextlib.contextmanager
def profiling_capture() -> Iterator[None]:
    """vLLM's throwaway graph-memory profile captures natively: the mode is
    none inside, so neither capture backend archives its graphs."""
    cfg = get_config()
    if cfg is None or cfg.mode == CUDAGraphExtensionMode.NONE:
        yield
        return
    if cfg.experimental.skip_cudagraph_memory_profile:
        # config_unsupported_reason requires VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0
        # with this switch, so vLLM never profiles.
        raise RuntimeError(
            "[foundry] lean SAVE/LOAD needs VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0"
        )
    mode = cfg.mode
    cfg.mode = CUDAGraphExtensionMode.NONE
    try:
        yield
    finally:
        cfg.mode = mode


# ---------------------------------------------------------------------------
# capture_model
#   before: workspaces at fixed offsets; LOAD starts the graph builds
#   during: vLLM captures (SAVE) or restores (LOAD) every graph through
#           capture_one / capture_one_breakable
#   after:  SAVE writes the manifest, kernel images, live ranges and identity,
#           then marks the rank complete; LOAD empties the allocator cache;
#           both stop the region
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def capture_scope(
    kind: str,
    *,
    vllm_config: Any,
    device: Any,
    metadata_builders: list,
    profile_only: bool = False,
    model_state: Any = None,
) -> Iterator[None]:
    mode = get_graph_extension_mode()
    if mode == CUDAGraphExtensionMode.NONE:
        yield
        return
    if kind != "decoder":
        raise ValueError(f"[foundry] capture scope {kind!r} is not persisted (API 1.0: decoder)")
    _warmed_modes.clear()
    # SAVE only: a LOAD's archive comes from a SAVE that passed this check,
    # and its graph builds already run.
    if (
        mode == CUDAGraphExtensionMode.SAVE
        and model_state is not None
        and not _continue_on_every_rank(
            "model state",
            support.model_state_unsupported_reason(model_state),
            "another rank of this engine cannot persist its CUDA graphs",
        )
    ):
        # Nothing captured yet: vLLM captures natively, outside the region.
        yield
        return
    rt = _runtime()
    if mode == CUDAGraphExtensionMode.SAVE:
        rt.record_layout_point("capture")
    else:
        reason = rt.layout_mismatch("capture")
        if reason is not None:
            # The KV cache is already at SAVE's addresses; the graphs would
            # read the wrong memory. Not recoverable in this process.
            raise RuntimeError(f"[foundry] LOAD cannot restore the CUDA graphs: {reason}")
        _decide_restore_warmups()
    import torch

    from foundry.integration.vllm import graph_ops

    rt.prepare_graph_capture(
        metadata_builders=metadata_builders, device=device, vllm_config=vllm_config
    )
    if mode == CUDAGraphExtensionMode.LOAD:
        graph_ops.start_graph_builds()
    started = time.perf_counter()
    try:
        yield
    except BaseException:
        # Leave no region active behind an error (the process is failing).
        rt.stop_region()
        raise
    workspace_dir = require_workspace_dir()
    if mode == CUDAGraphExtensionMode.SAVE and not profile_only:
        graph_ops.save_graph_manifest(workspace_dir)
        graph_ops.pack_fatbins(workspace_dir)
    elif mode == CUDAGraphExtensionMode.LOAD:
        # Restored graphs were rebuilt at the driver level; the caching
        # allocator does not know which of its free segments they still
        # reference. Return those segments before inference.
        torch.accelerator.empty_cache()
    # Only memory referenced by captured graphs needs Foundry's region.
    rt.stop_region()
    if mode == CUDAGraphExtensionMode.SAVE and not profile_only:
        # After stopping the region, so the watermark covers only the graphs.
        rt.capture_final_alloc_offset(workspace_dir)
        identity.write_identity(workspace_dir, _identity)
        rt.mark_save_complete(workspace_dir, time.perf_counter() - started)
    elif mode == CUDAGraphExtensionMode.LOAD:
        final = int(rt.archived_layout()["final_alloc_offset"])
        if rt.alloc_offset() == final:
            log.info(
                "[foundry] LOAD layout matches SAVE at %s and the end", ", ".join(LAYOUT_POINTS)
            )
        else:
            log.warning(
                "[foundry] LOAD ended its graph restore at region offset %#x, SAVE at %#x",
                rt.alloc_offset(),
                final,
            )
    log.info(
        "[foundry TIMING] capture_model (%s): %.3f s", mode.value, time.perf_counter() - started
    )


def lock_workspace_after_capture() -> bool:
    # Native capture sizes vLLM's workspace with the profile run and the
    # captures, then locks it. A LOAD runs no capture forward (and a lean one
    # no profile), so the first eager forward above the largest graph size
    # would assert. Restored graphs never use the workspace (their scratch
    # addresses are in the restored region), so growing it is safe.
    return get_graph_extension_mode() != CUDAGraphExtensionMode.LOAD


# ---------------------------------------------------------------------------
# Capture backends
# ---------------------------------------------------------------------------


def capture_one(desc: Any, forward: Callable[[], Any], *, pool: Any):
    if not active():
        return None
    from foundry.integration.vllm import graph_ops

    if desc.num_ubatches > 1:
        raise RuntimeError(f"[foundry] microbatched (DBO) graphs are not archived: {desc}")
    key = graph_ops.graph_identifier_of(desc)
    if key in _full_graph_keys and _full_graph_keys[key] != desc:
        raise RuntimeError(
            f"[foundry] two capture descriptors map to one archived graph: "
            f"{_full_graph_keys[key]} and {desc}"
        )
    _full_graph_keys[key] = desc
    # LOAD returns the output buffer restored from the archive; SAVE the one
    # the captured forward filled.
    return graph_ops.capture_or_load_graph(key, forward, desc.cg_mode, pool)


def capture_one_breakable(
    key: Any, capture_fn: Callable[[Any], Any], *, pool: Any, model: Any, input_addresses: Any
):
    if not active():
        return None
    from foundry.integration.vllm import breakable_ops

    return breakable_ops.capture_one_breakable(
        key, capture_fn, pool=pool, model=model, input_addresses=input_addresses
    )


def eager_all_reduce(
    communicator: Any, in_tensor: Any, out_tensor: Any, *, eager_ok: bool = True
) -> Any:
    """Interim d4: the NCCL all-reduce as an eager step inside a breakable
    capture (returns its output); None outside a capture (vLLM's call).
    ``eager_ok``: the call passed only the default ``op`` and ``stream``, so
    the eager step (a sum on the current stream) is the same call. Any other
    NCCL all-reduce Foundry captures raises: a restored graph cannot replay a
    captured NCCL kernel."""
    if not active():
        return None
    import torch

    if not torch.cuda.is_current_stream_capturing():
        # Not captured (warmups, and the eager step itself): vLLM's call.
        return None
    from foundry.integration.vllm import breakable_ops
    from foundry.integration.vllm import runtime as rt

    out = None
    if eager_ok:
        out = breakable_ops.eager_nccl_all_reduce(communicator, in_tensor, out_tensor)
    if out is None and rt.is_capture_active():
        nbytes = in_tensor.numel() * in_tensor.element_size()
        if not eager_ok:
            raise RuntimeError(
                f"[foundry] an NCCL all-reduce of {nbytes} bytes with a non-default op or "
                "stream is inside a captured CUDA graph, which Foundry cannot restore; "
                "start this model without Foundry"
            )
        raise RuntimeError(
            f"[foundry] an all-reduce of {nbytes} bytes fell through to NCCL inside a FULL "
            "CUDA graph, which cannot be restored; lower the largest CUDA graph size so "
            "FlashInfer all-reduce covers it, or start this model without Foundry"
        )
    return out


def log_init_summary() -> None:
    mode = get_graph_extension_mode()
    if mode == CUDAGraphExtensionMode.NONE:
        return
    from foundry.integration.vllm import breakable_ops
    from foundry.integration.vllm import runtime as rt

    state = rt.get_state()
    if state is None:
        return
    if mode == CUDAGraphExtensionMode.SAVE:
        done = f"{state.capture_index} graphs saved"
    else:
        done = f"{len(state.loaded_graphs)} graphs restored"
    if mode == CUDAGraphExtensionMode.LOAD:
        done += f", lean LOAD skipped {_lean_skipped or 'nothing'}"
    log.info(
        "[foundry] init summary: %s, %s, breakable %s (%s)",
        mode.value,
        done,
        breakable_ops.stats(),
        get_config().workspace_dir,
    )
