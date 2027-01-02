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
    LAYOUT_POINTS,
    MEMORY_PLAN,
    CUDAGraphExtensionMode,
    get_config,
    get_graph_extension_mode,
    require_workspace_dir,
)
from foundry.integration.vllm.selection import Selection, select

log = logging.getLogger("vllm.foundry.hooks")

# This engine's identity, computed before distributed init; SAVE writes it.
_identity: dict[str, Any] | None = None
# Memory plan (config.MEMORY_PLAN). SAVE reads it before it replaces the rank
# directory and writes it back; ``_memory_sizing``: "plan" (sized from it),
# "recording" (this start measures it), "profiled" (vLLM's profiling sized the
# KV cache: a caller without the replay_kv_budget call site), or None.
_memory_plan: dict[str, Any] | None = None
_memory_sizing: str | None = None
# vLLM's graph-memory estimate of this start (recorded into the memory plan).
_graph_estimate = 0
# Capture modes whose first capture ran in this capture_model.
_captured_modes: set[Any] = set()
# The warm-ups SAVE and LOAD run before the captures (archive identity): none.
# vLLM's profiling passes, its JIT and kernel warm-ups and the eager forward
# before each capture are skipped; what they would create on first use is
# created at a fixed point instead (``prepare.ENTRIES``). Only a recording
# start (native) runs them.
WARMUPS = "none"
# On vLLM's own interface (--cuda-graph-persistence) vLLM runs its warm-ups on
# SAVE and LOAD alike: it has no call site for Foundry to skip them yet.
VLLM_WARMUPS = "vllm"
# Archive key -> capture descriptor of the FULL graphs captured so far.
_full_graph_keys: dict[Any, Any] = {}
# The step of this process's fallback, if any (``deactivate``).
_fallback_step: str | None = None
# The engine's all-to-all allocates through NVSHMEM (``support.NVSHMEM_ALL2ALL``).
_uses_nvshmem = False
# The worker's VllmConfig, from before_distributed_init (``replay_kv_budget``
# creates the profile run's workspaces with it).
_vllm_config: Any = None
# What vLLM selected for the loaded model, from after_load_model.
_selection: Selection | None = None
# An all-to-all buffer not where the archived graphs expect it, found while the
# model was built (``refuse_ep_buffer``); refused at ``weights_loaded``.
_ep_buffer_refusal: str | None = None
_weights_checked = False

# Steps whose refusal follows only from the engine configuration, which every
# rank of an engine shares: they refuse on every rank alike, so the ranks need
# not agree over a collective after them (``after_distributed_init``).
SHARED_REFUSAL_STEPS = ("config",)

# Inside capture_scope: the only place capture_one persists a graph.
_in_capture_scope = False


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


# Automatic mode never replaces an archive; the log says how to.
AUTO_REPLACE_HINT = "remove {root} or start once with --cuda-graph-persistence save to replace it"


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
    if cfg.auto_mode and not getattr(
        vllm_config.compilation_config, "cuda_graph_persistence", None
    ):
        raise Unsupported("config", "automatic mode requires vLLM's native persistence interface")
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
    # a fixed point, prepare.ENTRIES); larger ones fall through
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
        warmups=_warmups(),
        world_size=len(ranks),
        api_version=INTEGRATION_API_VERSION,
        region=fconfig.region_identity(cfg),
        identity_excluded=excluded.recorded(),
        external_weights=cfg.accept_external_weights,
    )
    if cfg.workspace_root is None:
        cfg.workspace_root = fconfig.default_workspace_root(_vllm_cache_root(), _identity)
        log.info("[foundry] archive %s (default under VLLM_CACHE_ROOT)", cfg.workspace_root)
    if cfg.auto_mode:
        # A rank publishes archive.json only after all ranks have joined
        # distributed init. A partial archive must pass the same checks as LOAD.
        root = Path(cfg.workspace_root)
        try:
            if any(
                (root / f"rank_{r}" / fconfig.ARCHIVE).exists() for r in range(parallel.world_size)
            ):
                cfg.mode = CUDAGraphExtensionMode.LOAD
        except OSError as e:
            raise Unsupported("archive", f"cannot inspect {root}: {e}") from e
    if cfg.mode == CUDAGraphExtensionMode.LOAD:
        reason = identity.archive_unusable_reason(cfg.workspace_root, ranks, _identity)
        if reason is not None:
            if cfg.auto_mode:
                reason += f"; {AUTO_REPLACE_HINT.format(root=cfg.workspace_root)}"
            raise Unsupported("archive", reason)

    from foundry.integration.vllm import runtime as rt

    global _memory_plan
    _memory_plan = None
    if cfg.mode == CUDAGraphExtensionMode.SAVE:
        # setup_graph_extension replaces the rank directory: keep its plan.
        _memory_plan = _read_memory_plan(
            Path(cfg.workspace_root) / f"rank_{fconfig.compute_rank(parallel)}"
        )
    rt.setup_graph_extension(parallel)
    if (
        _memory_plan is not None
        and fconfig.memory_plan_refusal(_memory_plan, _identity, free_bytes=1 << 62) is None
    ):
        # Keep a plan of this engine; another engine's is stale.
        _write_memory_plan(_memory_plan)
    else:
        _memory_plan = None


def _vllm_cache_root() -> str:
    import vllm.envs as envs

    return envs.VLLM_CACHE_ROOT


def after_distributed_init() -> None:
    """Every rank, active or not, right after vLLM's distributed init: the
    ranks agree (one CPU-group all-reduce) whether every one of them is still
    active. Automatic mode also checks that all ranks selected the same mode.
    When one fell back, all do.
    After a refusal of the configuration (``SHARED_REFUSAL_STEPS``) there is
    nothing to agree on, and no collective runs."""
    cfg = get_config()
    if cfg is None:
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
    if cfg.auto_mode:
        # Different GPUs or cache mounts can lead ranks to different archives.
        # Agree before SAVE and LOAD enter different sequences of collectives.
        loading = cfg.mode == CUDAGraphExtensionMode.LOAD
        if not _all_ranks_agree(loading) and not _all_ranks_agree(not loading):
            deactivate("distributed init", "ranks selected different persistence modes")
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


def _prepare():
    from foundry.integration.vllm import prepare

    return prepare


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
    global _selection, _weights_checked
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
        # What vLLM selects only when it builds the model.
        _selection = select(model, _vllm_config)
        log.info("[foundry] vLLM selected: %s", _selection.summary())
        reason = support.model_unsupported_reason(_selection)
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


def _archived_kv_budget() -> int:
    return int(_runtime().archived()["kv_budget"]["available_bytes"])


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


def _read_memory_plan(rank_dir: Path) -> dict[str, Any] | None:
    try:
        return json.loads((rank_dir / MEMORY_PLAN).read_text())
    except (OSError, ValueError):
        return None


def _write_memory_plan(plan: dict[str, Any]) -> None:
    (Path(require_workspace_dir()) / MEMORY_PLAN).write_text(json.dumps(plan))


def _planned_archive() -> bool:
    return bool(_runtime().archived()["kv_budget"].get("planned", False))


def replay_kv_budget() -> int | None:
    """Top of ``Worker.determine_available_memory`` (every rank, SAVE and
    LOAD): the KV cache budget, sized from the memory plan without vLLM's
    profiling, or None to let vLLM profile.

    With a plan valid on every rank, SAVE and LOAD take the same path: no
    profile run and no graph-memory estimate, the profile run's workspaces
    (``prepare_profile_run``) at the same point, and the plan's budget. A SAVE
    without one is a recording start: vLLM profiles, ``record_kv_budget``
    writes the plan and the start captures its graphs natively. A LOAD sizes
    memory as its SAVE did: from the plan, or by profiling (an archive saved
    without a plan)."""
    global _memory_plan, _memory_sizing
    mode = get_graph_extension_mode()
    if mode == CUDAGraphExtensionMode.NONE:
        return None
    rt = _runtime()
    workspace_dir = require_workspace_dir()
    if mode == CUDAGraphExtensionMode.LOAD:
        if not _planned_archive():
            _memory_sizing = "profiled"
            return None
        _memory_plan = _read_memory_plan(Path(workspace_dir))
    reason = fconfig.memory_plan_refusal(_memory_plan, _identity, rt.free_device_memory())
    if not _all_ranks_agree(reason is None):
        if mode == CUDAGraphExtensionMode.LOAD:
            # SAVE's KV cache needs the plan's sizes: every rank starts natively.
            deactivate("kv_cache", reason or "another rank cannot use the memory plan")
            return None
        _memory_sizing = "recording"
        log.warning(
            "[foundry] SAVE: %s; this start profiles to record the memory plan and captures "
            "its CUDA graphs natively. The next SAVE saves them.",
            reason or "another rank has no usable memory plan",
        )
        return None
    import torch

    # What vLLM's profiling would leave: the profile run's workspaces, made at
    # its start (prepare_profile_run), vLLM's shared workspace at its size
    # after profiling, and an emptied allocator cache.
    gc.collect()
    torch.accelerator.empty_cache()
    prepare_profile_run(_vllm_config)
    # The shared workspace the profile run would have grown (vLLM locks it
    # after capture, and the captured graphs read it).
    rt.grow_workspaces(_memory_plan.get("workspace_bytes", []))
    gc.collect()
    torch.accelerator.empty_cache()
    budget = int(_memory_plan["kv_budget"])
    if mode == CUDAGraphExtensionMode.SAVE:
        rt.record_layout_point("kv_cache")
        rt.record_kv_budget({"available_bytes": budget, "planned": True})
    elif not _place_kv_cache(_archived_kv_budget(), None):
        return None  # native: vLLM profiles
    _memory_sizing = "plan"
    log.info(
        "[foundry] %s: KV cache budget %d bytes from the memory plan, no profiling",
        mode.value.upper(),
        budget,
    )
    return budget


def record_kv_budget(
    measured: int, *, peak_activation: int | None = None, kv_cache_bytes: int | None = None
) -> int:
    """End of ``Worker.determine_available_memory`` after vLLM's profiling.

    SAVE records the budget (and, in a recording start, the memory plan, then
    starts natively). LOAD uses SAVE's budget at SAVE's addresses.
    ``peak_activation``: vLLM's transient peak above the memory allocated so
    far (``Worker.peak_activation_memory``; None when vLLM measured none),
    recorded in the plan; ``kv_cache_bytes``: what vLLM will allocate for the
    KV cache when less than the budget (``--num-gpu-blocks-override``)."""
    global _memory_sizing
    mode = get_graph_extension_mode()
    if mode == CUDAGraphExtensionMode.NONE:
        return measured
    if mode == CUDAGraphExtensionMode.SAVE:
        if _memory_sizing == "recording":
            # vLLM measures no peak with an explicit --kv-cache-memory-bytes
            # (the operator sized memory): the plan then checks the KV cache.
            _write_memory_plan(
                fconfig.memory_plan(
                    identity=_identity,
                    kv_budget=measured,
                    peak_activation=peak_activation or 0,
                    graph_estimate=_graph_estimate,
                    workspace_bytes=_runtime().workspace_sizes(),
                    kv_cache_bytes=kv_cache_bytes,
                    buffers=_prepare().prepared(),
                )
            )
            log.warning(
                "[foundry] SAVE recorded the memory plan (KV cache budget %d bytes); "
                "capturing CUDA graphs natively in this start",
                measured,
            )
            deactivate("memory plan", "recording start", quiet=True)
            return measured
        _memory_sizing = "profiled"
        rt = _runtime()
        rt.record_layout_point("kv_cache")
        rt.record_kv_budget({"available_bytes": measured, "planned": False})
        return measured
    archived = _archived_kv_budget()
    return archived if _place_kv_cache(archived, measured) else measured


# ---------------------------------------------------------------------------
# Warmups and profiling passes
# ---------------------------------------------------------------------------

# The warm-up passes SAVE and LOAD skip (``WARMUPS``): vLLM's kernel_warmup
# (autotune, JIT registry), the runner's warmup_kernels forwards, and the eager
# forward before each capture.
_WARMUP_KINDS = ("kernel_autotune", "jit", "capture")


def _warmups() -> str:
    """The warm-ups this route runs before the captures (archive identity)."""
    from foundry.integration.vllm import plugin

    return VLLM_WARMUPS if plugin.vllm_has_persistence_interface() else WARMUPS


def skip_warmup(kind: str) -> bool:
    """Whether the warm-up pass ``kind`` is skipped: always on SAVE and LOAD."""
    if kind not in _WARMUP_KINDS:
        raise ValueError(f"[foundry] unknown warmup kind {kind!r}")
    return active()


def prepare_profile_run(vllm_config: Any) -> None:
    """Start of vLLM's profile run, or with a memory plan where it would start
    (every rank; a recording start, SAVE and LOAD alike): make the buffers this
    model's backends would create on first use (``prepare.ENTRIES``). Made here,
    they count in the profile run's peak, and vLLM's graph-memory estimate
    leaves nothing behind."""
    if not active():
        return
    prep = _prepare()
    prep.prepare(prep.SIZING, prep.Context(_selection, vllm_config))


def capture_warmup(warmup: Callable[[], Any], mode: Any = None) -> None:
    """In place of the eager warm-up forward before one capture of capture
    mode ``mode``: SAVE and LOAD skip it (``WARMUPS``). The capture stream's
    cuBLAS workspace is made first, and the first capture of each mode starts
    from an emptied allocator cache, SAVE and LOAD alike. A native start runs
    ``warmup()``."""
    if not active():
        warmup()
        return
    _prepare().prepare_capture_stream()
    if mode not in _captured_modes:
        _captured_modes.add(mode)
        _runtime().release_cached_memory()


def replay_graph_memory_estimate() -> int | None:
    """Top of vLLM's graph-memory estimate. vLLM runs it only while profiling
    (a recording start, or an engine without the memory plan's call site), on
    SAVE and LOAD alike: None, run it."""
    return None


def record_graph_memory_estimate(estimate: int) -> int:
    """After vLLM's graph-memory estimate: kept for the memory plan. Returns
    ``estimate``."""
    global _graph_estimate
    if active():
        _graph_estimate = int(estimate)
    return estimate


def release_profiling_state(runner: Any) -> None:
    """After vLLM's graph-memory estimate ran (whenever vLLM profiles, SAVE
    and LOAD alike): drop the profiling block tables vLLM's teardown keeps on
    the runner (it replaces them when it sets up the real KV cache), so the
    estimate leaves no live tensor behind."""
    if not active():
        return
    if hasattr(runner, "block_tables"):
        del runner.block_tables
    _runtime().release_cached_memory()


@contextlib.contextmanager
def profiling_capture() -> Iterator[None]:
    """vLLM's throwaway graph-memory profile captures natively: the mode is
    none inside, so neither capture backend archives its graphs."""
    cfg = get_config()
    if cfg is None or cfg.mode == CUDAGraphExtensionMode.NONE:
        yield
        return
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
    graph_manager: Any = None,
) -> Iterator[None]:
    mode = get_graph_extension_mode()
    if mode == CUDAGraphExtensionMode.NONE:
        yield
        return
    if kind != "decoder":
        raise ValueError(f"[foundry] capture scope {kind!r} is not persisted (API 1.0: decoder)")
    _captured_modes.clear()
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
    import torch

    from foundry.integration.vllm import graph_ops

    prep = _prepare()
    prep.prepare(
        prep.CAPTURE,
        prep.Context(
            _selection,
            vllm_config,
            device=device,
            metadata_builders=tuple(metadata_builders or ()),
            graph_manager=graph_manager,
        ),
    )
    if mode == CUDAGraphExtensionMode.LOAD:
        graph_ops.start_graph_builds()
    global _in_capture_scope
    started = time.perf_counter()
    _in_capture_scope = True
    try:
        yield
    except BaseException:
        # Leave no region active behind an error (the process is failing).
        rt.stop_region()
        raise
    finally:
        _in_capture_scope = False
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
        from foundry.integration.vllm import breakable_ops

        reason = breakable_ops.leftover_reason()
        if reason is None and _warmups() == WARMUPS:
            reason = prep.missed()
        reason = reason or graph_ops.captured_nccl_reason(workspace_dir)
        if _all_ranks_agree(reason is None):
            # After stopping the region, so the watermark covers only the graphs.
            rt.write_archive(workspace_dir, _identity, time.perf_counter() - started)
        else:
            # The captured graphs are valid in this process; only a LOAD would
            # miss the memory. No rank writes archive.json: no LOAD uses it.
            log.warning(
                "[foundry] SAVE wrote no archive: %s. This engine serves with the graphs it "
                "captured; a LOAD would start natively",
                reason or "another rank of this engine cannot persist its CUDA graphs",
            )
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
    if mode == CUDAGraphExtensionMode.SAVE:
        from foundry.graph import capture_stats

        log.info("[foundry TIMING] capture RNG bookkeeping: %s", capture_stats())


def lock_workspace_after_capture() -> bool:
    # Native capture sizes vLLM's workspace with the profile run and the
    # captures, then locks it. SAVE and LOAD size it alike: from the memory
    # plan (runtime.grow_workspaces, the MoE permute scratch in
    # prepare_profile_run) or by vLLM's profiling. LOAD keeps it locked too:
    # restored graphs read the workspace and the scratch at their SAVE
    # addresses, so a later growth would move them under the graphs; locked,
    # a gap in the sizing fails loudly instead.
    if get_graph_extension_mode() != CUDAGraphExtensionMode.LOAD:
        return True
    return _memory_sizing is not None


# ---------------------------------------------------------------------------
# Capture backends
# ---------------------------------------------------------------------------


def capture_one(desc: Any, forward: Callable[[], Any], *, pool: Any):
    if not active() or not _in_capture_scope:
        # Graph sets outside capture_scope (a vLLM-side caller may offer every
        # FULL graph it captures) are not persisted: vLLM captures them.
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
    key: Any, capture_fn: Callable[..., Any], *, pool: Any, model: Any, input_addresses: Any
):
    if not active() or not _in_capture_scope:
        # Outside capture_scope (vLLM's throwaway graph-memory profile, whose
        # graphs it clears) vLLM captures natively, as for capture_one.
        return None
    from foundry.integration.vllm import breakable_ops

    return breakable_ops.capture_one_breakable(
        key, capture_fn, pool=pool, model=model, input_addresses=input_addresses
    )


def _capturing_stream() -> bool:
    # The Foundry capture scope also covers eager steps between segments.
    if not active():
        return False
    import torch

    return torch.cuda.is_current_stream_capturing()


def reject_captured_nccl(collective: str) -> None:
    if not _capturing_stream():
        return
    from foundry.integration.vllm import runtime as rt

    if rt.is_capture_active():
        raise RuntimeError(
            f"[foundry] NCCL {collective} is inside a captured CUDA graph, which Foundry "
            "cannot restore; start this model without Foundry"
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
    if not _capturing_stream():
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
        # Breakable entries also keep their restored output there.
        graphs = [k for k in state.loaded_graphs if k[0] != "breakable-output"]
        done = f"{len(graphs)} graphs restored"
    if _memory_sizing is not None:
        done += f", memory {_memory_sizing}"
    log.info(
        "[foundry] init summary: %s, %s, breakable %s (%s)",
        mode.value,
        done,
        breakable_ops.stats(),
        get_config().workspace_dir,
    )
