# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Versioned API of the Foundry vLLM integration (V2 model runner, MRV2).

These functions are the surface vLLM calls when CUDA graph persistence is on:
the Foundry logic (what to capture, archive and restore, where memory must
sit) stays here, and vLLM keeps small, generic call sites that pass values.

Two routes reach them:

- **vLLM's own interface** (``--cuda-graph-persistence {save,load}`` and
  ``--cuda-graph-persistence-config <toml>``, a vLLM with
  ``vllm.v1.worker.gpu.cudagraph_persistence``): vLLM's thin Foundry adapter
  imports this module, checks :data:`INTEGRATION_API_VERSION` and calls the
  functions below from its ``CudaGraphPersistenceBackend`` call sites. Nothing
  is patched.
- **The interim plugin** (vLLM 0.34): :mod:`.patches` installs a guarded
  stand-in for each missing call site that calls the same function; each
  patch names the vLLM hook meant to replace it. :mod:`.plugin` activates the
  integration on a plain ``vllm serve`` (a ``vllm.general_plugins`` entry
  point, inert unless ``FOUNDRY_VLLM_CONFIG`` names a TOML) and stands aside
  when vLLM has its own interface.

Compatibility: a caller checks :data:`INTEGRATION_API_VERSION`. The major
number changes when a function below is removed or changes its signature or
call-site contract; the minor number when one is added (as in the SGLang
integration). Version history:

- 1.0: the functions below (FULL graphs of the decoder).
- 1.1: :func:`capture_one_breakable` and :data:`EAGER_OPS` (breakable
  PIECEWISE graphs).
- 1.2: :func:`prepare_profile_run`, :func:`capture_warmup`,
  :func:`replay_graph_memory_estimate` and :func:`record_graph_memory_estimate`
  (lean LOAD, ``[lean_load]``); the memory plan: :func:`replay_kv_budget`
  returns a budget on SAVE and LOAD, :func:`record_kv_budget` takes
  ``peak_activation``.
- 1.3: :func:`activate` runs without a TOML (``config_path=None``: the
  defaults), :func:`capture_one` returns None outside a
  :func:`capture_scope` (graph sets Foundry does not persist capture
  natively). The None return is a contract change for 1.0-1.2 callers that
  treat None as an error while active (the interim ``capture_hook.ApiBackend``
  raises on it); vLLM's adapter, the only caller of 1.3, handles it.
- 1.4: :func:`capture_one_breakable` serves vLLM's interface (a breakable
  capture with a segment ``graph_factory``, eager steps as ``EagerStep``
  values, NCCL all-reduce as an eager step when asked); vLLM's adapter calls
  it only from 1.4 on. Outside a :func:`capture_scope` it returns None, as
  :func:`capture_one` does.

Call sites (vLLM side, in process order). Each entry gives the vLLM site, the
function(s), the seam ID of the vLLM hook spec, and today's interim stand-in:

- config resolution / plugin load: :func:`activate` (a3; ``plugin.register``)
- engine-core spawn (API server): :func:`configure_subprocess` (a4;
  ``patches.patch_engine_core_spawn``)
- ``init_worker_distributed_environment``: :func:`before_distributed_init`,
  :func:`after_distributed_init` (c1; ``patches.patch_distributed_init``)
- model loader, around the weight load: :func:`before_load_model`,
  :func:`after_load_model` (c2; ``patches.patch_load_model``)
- a model loader that maps weights outside the region at fixed addresses,
  before :func:`after_load_model`: :func:`declare_external_weights` (no seam
  yet; the loader calls it, feature-detected)
- an allocation no captured graph reads, made at a process-dependent point
  (an EPLB communicator, an all-to-all backend's agents):
  :func:`uncaptured_allocations` (c5; ``patches.patch_eplb_communicator``)
- ``Worker.determine_available_memory``: :func:`replay_kv_budget`,
  :func:`record_kv_budget` (c4; ``patches.patch_determine_available_memory``)
- start of ``GPUModelRunner.profile_run``: :func:`prepare_profile_run` (e0, as
  vllm#74842's ``prepare_capture_state``; ``patches.patch_profile_run``)
- ``GPUModelRunner.profile_cudagraph_memory``: :func:`replay_graph_memory_estimate`,
  :func:`record_graph_memory_estimate` (b4; ``patches.patch_profile_cudagraph_memory``)
- ``GPUModelRunner.capture_model``: :func:`capture_scope`,
  :func:`lock_workspace_after_capture`, :func:`log_init_summary` (c3, e4, a5;
  ``patches.patch_capture_model``)
- ``CudaGraphManager.capture``: :func:`capture_warmup` (every graph) and
  :func:`capture_one` (FULL graphs) (b1-b3; ``capture_hook``, an interim
  ``set_graph_capture_backend``)
- ``BreakableCUDAGraphWrapper._capture``: :func:`capture_one_breakable`
  (d1-d3; ``patches.patch_breakable_capture``)
- pynccl all-reduce inside a breakable capture: :data:`EAGER_OPS` (d4;
  ``patches.patch_breakable_nccl_all_reduce``)

Fallback. Outside the configurations Foundry persists, a detection point raises
:class:`Unsupported` before anything is set up; the caller catches exactly that
type, calls :func:`deactivate` and continues natively (vLLM captures its graphs
as without Foundry). The detection points are the source guards of the interim
patches (``step="vllm source"``, before any patch is installed), the process
(``"process"``: Foundry's hook is not preloaded), the engine configuration
(``"config"``), the archive (``"archive"``: on LOAD a rank did not finish
its SAVE, its identity differs from this engine's, or it cannot be read; on
SAVE the target is not a Foundry archive or cannot be written) and the
allocation region (``"region"``: it cannot be reserved). All of them run in
:func:`before_distributed_init` or earlier, per rank and without a
communicator. :func:`after_distributed_init` then runs on every rank, active or
fallen back, and is the first Foundry collective: the ranks agree there, and
when any rank fell back every rank does (step ``"distributed init"``), so no
rank waits in a later collective the others skip. A ``"config"`` refusal needs
no agreement (every rank refuses alike) and joins no collective, so the workers
of a multi-node engine's other nodes, which never load the patches, cannot
leave a rank waiting. Later checks agree the same way: LOAD's layout points
and, on SAVE, the model state at :func:`capture_scope` (``"model state"``: a
state that captures graphs of its own).

LOAD then checks SAVE's memory layout at :func:`before_load_model`,
:func:`after_load_model` and :func:`record_kv_budget` (steps ``"load_model"``,
``"weights_loaded"``, ``"kv_cache"``: the region cursor must be where SAVE's
was, and the GPU must hold SAVE's KV cache and graph memory). At
``"weights_loaded"`` SAVE and LOAD also check that every weight lies inside
Foundry's region or in declared external weights at SAVE's addresses
(:func:`declare_external_weights`). There the ranks
agree over vLLM's world CPU group and fall back natively together; the
function deactivates itself instead of raising. LOAD has no fallback once it
mapped the KV cache: a failure after that is an error.

Memory plan. vLLM's profiling (the profile run and the graph-memory estimate)
allocates on first use what depends on the process, so SAVE and LOAD do not
run it: a recording start (a SAVE with no plan for this engine) profiles,
writes the KV budget and peak memory to the rank directory and captures its
graphs natively; later SAVEs and their LOADs take those sizes
(:func:`replay_kv_budget`) and allocate alike.

Lean LOAD (the TOML's ``[lean_load]``, off by default) is not a fallback: LOAD
skips the warm-ups before restored graphs (:func:`capture_warmup`) only when
SAVE's record shows they left nothing LOAD needs and every rank agrees, and
runs them as SAVE did otherwise.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable, Iterator, Mapping
from typing import Any

logger = logging.getLogger("vllm.foundry.api")

INTEGRATION_API_VERSION = (1, 4)
MODES = ("save", "load")
# Path of the Foundry TOML of the engine; unset means the integration is off.
CONFIG_ENV = "FOUNDRY_VLLM_CONFIG"
# Optional: replaces the TOML's mode, so one TOML serves SAVE and LOAD.
MODE_ENV = "FOUNDRY_VLLM_MODE"
# Ops a breakable capture runs as eager steps, never captured (seam d4): a
# captured NCCL kernel reads work descriptors that only its capture fills.
EAGER_OPS = frozenset({"nccl_all_reduce"})


class Unsupported(Exception):
    """This configuration is outside what Foundry persists, detected at
    ``step`` before anything was set up. The caller catches exactly this type,
    calls :func:`deactivate` and continues natively."""

    def __init__(self, step: str, reason: str, *, quiet: bool = False):
        super().__init__(f"unsupported at {step}: {reason}")
        self.step = step
        self.reason = reason
        # quiet: there is nothing to persist (no CUDA graphs); logged at INFO.
        self.quiet = quiet


# ---------------------------------------------------------------------------
# Activation (every process)
# ---------------------------------------------------------------------------


def activate(*, mode: str | None, config_path: str | None) -> bool:
    """Load the Foundry TOML at ``config_path`` (None: the defaults) into this
    process; ``mode``, when given, replaces the TOML's. Returns whether
    persistence is on (mode ``save`` or ``load``). Idempotent for the same
    arguments."""
    from foundry.integration.vllm.config import (
        CUDAGraphExtensionMode,
        load_graph_extension_config,
    )

    if mode is not None and mode not in MODES:
        raise ValueError(f"[foundry] mode must be one of {MODES}, got {mode!r}")
    if config_path is not None and not os.path.isfile(config_path):
        raise FileNotFoundError(f"[foundry] Foundry config {config_path!r} does not exist")
    cfg = load_graph_extension_config(config_path, mode=mode)
    if cfg.mode == CUDAGraphExtensionMode.NONE:
        return False
    if cfg.mode == CUDAGraphExtensionMode.LOAD and cfg.lean_load.enabled():
        logger.info("[foundry] lean LOAD where the archive allows: %s", cfg.lean_load.enabled())
    if cfg.identity.recorded():
        logger.warning(
            "[foundry] left out of the archive identity (TOML [identity]): %s",
            cfg.identity.recorded(),
        )
    if cfg.accept_external_weights:
        logger.warning(
            "[foundry] accept_external_weights: weights declared outside the region at "
            "fixed addresses are persisted (api.declare_external_weights)"
        )
    if cfg.experimental.enabled():
        logger.warning(
            "[foundry] EXPERIMENTAL lean switches on: %s", ", ".join(cfg.experimental.enabled())
        )
    return True


def is_active() -> bool:
    """Whether this process saves or restores CUDA graphs (activated, not
    fallen back)."""
    from foundry.integration.vllm.config import (
        CUDAGraphExtensionMode,
        get_graph_extension_mode,
    )

    return get_graph_extension_mode() != CUDAGraphExtensionMode.NONE


def deactivate(*, step: str, reason: str, quiet: bool = False) -> None:
    """After :class:`Unsupported`: every later function is a no-op (the mode
    becomes none); the region and the kernel-binary dump stop. Idempotent."""
    from foundry.integration.vllm import hooks

    hooks.deactivate(step, reason, quiet)


def child_environment(environ: Mapping[str, str] = os.environ) -> dict[str, str]:
    """The variables an engine process needs to start with Foundry's hook:
    ``LD_PRELOAD`` (the hook first), ``FOUNDRY_MODE`` and the early region
    reservation read by the hook, and the ``spawn`` start method (a forked
    child would not load the preload). Empty when inactive."""
    from foundry.integration.vllm import hooks

    return hooks.child_environment(environ)


@contextlib.contextmanager
def configure_subprocess() -> Iterator[None]:
    """Around ``Process.start()`` of an engine core: the child gets
    :func:`child_environment`; the parent's environment is restored on exit,
    so the hook is preloaded only in the engine processes (workers inherit
    it from the engine core)."""
    updates = child_environment(os.environ)
    saved = {k: os.environ.get(k) for k in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------
# Worker lifecycle
# ---------------------------------------------------------------------------


def before_distributed_init(vllm_config: Any) -> None:
    """Head of ``init_worker_distributed_environment`` (the CUDA device is set,
    no communicator exists). Raises :class:`Unsupported` for what Foundry does
    not persist; otherwise disables vLLM's custom all-reduce for this engine,
    binds the rank's VMM region and, on LOAD, restores the CUDA modules."""
    from foundry.integration.vllm import hooks

    hooks.before_distributed_init(vllm_config)


def after_distributed_init() -> None:
    """Tail of ``init_worker_distributed_environment``, on EVERY rank of a
    process where :func:`activate` returned True, also after a fallback: the
    ranks agree over vLLM's world CPU group whether all of them are still
    active, and every rank falls back if one did. Then allocations start past
    the scratch space NCCL's process-dependent buffers use."""
    from foundry.integration.vllm import hooks

    hooks.after_distributed_init()


def before_load_model() -> None:
    """Right before the model loader loads weights (every rank). SAVE records
    the allocation cursor; LOAD checks it and maps the weight ranges that were
    live at the end of SAVE, so weights land where the graphs expect. Nothing
    else of SAVE's span is mapped yet. May fall back natively (see above)."""
    from foundry.integration.vllm import hooks

    hooks.before_load_model()


def after_load_model(model: Any = None) -> None:
    """Right after the weight load (every rank), with the loaded model: SAVE
    records the cursor; LOAD checks it. SAVE and LOAD both check that every
    weight lies inside Foundry's region (weights attached from outside, such
    as vLLM's weight-cache daemon over CUDA IPC, may move between starts) or
    in declared external weights (:func:`declare_external_weights`) at SAVE's
    addresses; without ``model`` that cannot be checked. May fall back
    natively."""
    from foundry.integration.vllm import hooks

    hooks.after_load_model(model)


def declare_external_weights(name: str, ranges: Any, token: str) -> None:
    """Declare weights that lie outside Foundry's region at addresses their
    owner keeps fixed: ``ranges`` are ``(start, size)`` windows, ``token``
    names what they hold (for a weight service with fixed-VA windows: the
    windows and a digest of the allocation layout that fixes every address in
    them). Call on each rank before :func:`after_load_model` (a model loader,
    after it mapped the weights); a later call with the same ``name`` replaces
    it. Never falls back by itself and joins no collective: the weight check
    at :func:`after_load_model` decides, where the ranks agree. There SAVE
    records the declarations and the model tensors inside them; LOAD restores
    only when the same windows are declared with the same tokens and each of
    those tensors lies at SAVE's address (nothing is relocated). Not for memory
    whose address the driver picks per process (CUDA IPC handles)."""
    from foundry.integration.vllm import hooks

    hooks.declare_external_weights(name, ranges, token)


def replay_kv_budget() -> int | None:
    """Top of ``Worker.determine_available_memory`` (every rank): the KV budget
    to return without vLLM's profiling, or None to profile.

    The budget comes from the memory plan (``memory_plan.json`` in the rank
    directory, measured by a recording start of the same engine), on SAVE and
    LOAD alike when the plan is valid on every rank, so neither runs the
    profile run or the graph-memory estimate and both allocate alike. SAVE
    records the budget and the ``kv_cache`` layout point; LOAD places SAVE's
    KV cache as :func:`record_kv_budget` does. None: a SAVE without a usable
    plan (a recording start: vLLM profiles and :func:`record_kv_budget`
    writes the plan), a LOAD of an archive saved without one, or a LOAD that
    falls back natively."""
    from foundry.integration.vllm import hooks

    return hooks.replay_kv_budget()


def record_kv_budget(
    measured: int, *, peak_activation: int | None = None, kv_cache_bytes: int | None = None
) -> int:
    """End of ``Worker.determine_available_memory`` (every rank, after vLLM's
    profiling and before the KV cache is allocated) with the profiled budget;
    returns the budget to use. A recording start (see :func:`replay_kv_budget`)
    writes the memory plan from ``measured``, ``peak_activation`` (vLLM's
    ``Worker.peak_activation_memory``) and ``kv_cache_bytes`` (what vLLM will
    allocate for the KV cache, when less than ``measured``:
    ``--num-gpu-blocks-override``) and continues natively. Otherwise SAVE
    records ``measured`` and the cursor and returns ``measured``, and LOAD must
    allocate SAVE's KV cache at SAVE's
    addresses (the graphs read it and the memory after it): when the cursor is
    SAVE's, SAVE's budget is within what ``measured`` allows, and the GPU has
    the free memory for the KV cache and graph memory, it maps them, starts
    building the graph templates in the background and returns SAVE's budget;
    otherwise every rank falls back natively and gets ``measured``."""
    from foundry.integration.vllm import hooks

    return hooks.record_kv_budget(
        measured, peak_activation=peak_activation, kv_cache_bytes=kv_cache_bytes
    )


def prepare_profile_run(vllm_config: Any) -> None:
    """Start of ``GPUModelRunner.profile_run`` (every rank, SAVE and LOAD alike):
    creates what vLLM creates lazily inside its graph-memory estimate
    (FlashInfer's TRT-LLM attention workspace, vLLM's FlashInfer all-reduce
    workspace), so that the estimate leaves nothing behind. The memory counts
    in the profile run's peak instead of the estimate, so the KV budget is
    unchanged. :func:`replay_kv_budget` calls it at the same point when vLLM
    does not profile."""
    from foundry.integration.vllm import hooks

    hooks.prepare_profile_run(vllm_config)


def replay_graph_memory_estimate() -> int | None:
    """Top of vLLM's graph-memory estimate (``profile_cudagraph_memory``, every
    rank): the estimate to use without running the throwaway capture pass, or
    None to run it. Always None: vLLM runs the estimate only when it profiles
    memory, and then on SAVE and LOAD alike (with a memory plan it never runs,
    :func:`replay_kv_budget`)."""
    from foundry.integration.vllm import hooks

    return hooks.replay_graph_memory_estimate()


def record_graph_memory_estimate(estimate: int) -> int:
    """End of vLLM's graph-memory estimate when it ran (every rank), with its
    result; returns the estimate to use (``estimate``). A recording start
    keeps it in the memory plan."""
    from foundry.integration.vllm import hooks

    return hooks.record_graph_memory_estimate(estimate)


def capture_scope(
    kind: str = "decoder",
    *,
    vllm_config: Any,
    device: Any,
    metadata_builders: list | None = None,
    profile_only: bool = False,
    model_state: Any = None,
):
    """Context manager around a capture set of ``GPUModelRunner.capture_model``;
    1.0 persists ``kind="decoder"`` (vLLM 0.34 captures every graph in one set).
    ``model_state``: the runner's; one that captures graphs of its own
    (``ModelState.capture_inner_cudagraphs``) makes every rank start natively.
    Before: the cuBLAS, attention and FlashInfer all-reduce workspaces at fixed
    offsets (LOAD also starts the graph builds). After: SAVE writes the
    manifest, kernel images, live ranges and identity and marks the rank
    complete; LOAD releases the allocator cache; both stop the region."""
    from foundry.integration.vllm import hooks

    return hooks.capture_scope(
        kind,
        vllm_config=vllm_config,
        device=device,
        metadata_builders=metadata_builders or [],
        profile_only=profile_only,
        model_state=model_state,
    )


def lock_workspace_after_capture() -> bool:
    """Whether vLLM locks its workspace after capture. False on LOAD: restored
    graphs never use the workspace, and a LOAD without warmups has not sized it."""
    from foundry.integration.vllm import hooks

    return hooks.lock_workspace_after_capture()


def skip_capture_warmup() -> bool:
    """Whether the eager warmup forwards before the captures are skipped: on a
    lean LOAD (``[lean_load] skip_restore_warmup``, decided at
    :func:`capture_scope`; :func:`capture_warmup` still runs the first of each
    capture mode), or with the EXPERIMENTAL ``skip_capture_warmup`` (SAVE and
    LOAD both, all of them)."""
    from foundry.integration.vllm import hooks

    return hooks.skip_warmup("capture")


def capture_warmup(warmup: Callable[[], Any], mode: Any = None) -> None:
    """In place of the eager warm-up forward before each capture (FULL and
    PIECEWISE; ``mode`` is the capture's ``CUDAGraphMode``): ``warmup()`` runs
    it. SAVE runs it and records what it left; LOAD runs it, or, when
    :func:`skip_capture_warmup`, runs only the first of each mode (it creates
    vLLM's persistent output buffers) and skips the others: a restored graph
    runs no forward, so it needs no warm-up. The first call on a capture stream
    first creates that stream's cuBLAS workspace, outside the warm-up."""
    from foundry.integration.vllm import hooks

    hooks.capture_warmup(warmup, mode)


def capture_one(desc: Any, forward: Callable[[], Any], *, pool: Any, stream: Any = None):
    """In place of ``torch.cuda.graph`` for one FULL graph of MRV2's
    ``CudaGraphManager``: ``forward`` runs the model once and returns its
    output buffers. SAVE captures and archives the graph; LOAD restores it and
    runs no forward. Returns ``(graph, output)`` (``graph`` has ``replay()``),
    or None to capture natively: Foundry inactive, or outside a
    :func:`capture_scope` (a graph set Foundry does not persist). ``stream`` is
    accepted for the seam's signature; Foundry captures on its own fixed
    stream."""
    from foundry.integration.vllm import hooks

    return hooks.capture_one(desc, forward, pool=pool)


@contextlib.contextmanager
def uncaptured_allocations() -> Iterator[None]:
    """Around a third-party allocation that no captured graph reads and that
    happens at a process-dependent point (seam c5: an EPLB communicator's
    buffers, a UCX / NIXL agent): its memory comes from the driver, outside
    Foundry's region, so SAVE and LOAD keep the same allocation sequence and
    the region's cursor does not move. A no-op while Foundry is inactive or
    its region is not live (before distributed init, after capture)."""
    if not is_active():
        yield
        return
    from foundry.integration.vllm import runtime as rt

    with rt.uncaptured_allocations():
        yield


def capture_one_breakable(
    key: Any,
    capture_fn: Callable[..., Any],
    *,
    pool: Any,
    model: Any,
    input_addresses: Any,
):
    """In place of the capture of one breakable (PIECEWISE) entry keyed by the
    ``BatchDescriptor`` ``key``. SAVE runs vLLM's capture body with Foundry
    graphs as the segments and archives the segments and the eager steps
    between them; LOAD does not run it, restores the segments and rebuilds the
    eager steps (modules looked up in ``model``). Returns ``(capture,
    output)``, or None to capture natively (Foundry inactive, or outside a
    :func:`capture_scope`).

    ``capture_fn`` is, from vLLM's interface (1.4),
    ``capture_fn(graph_factory=..., eager_collectives=...) -> (capture,
    output)``; from the interim plugin (vLLM 0.34), ``capture_fn(capture) ->
    output`` with ``capture`` a ``BreakableCUDAGraphCapture``."""
    from foundry.integration.vllm import hooks

    return hooks.capture_one_breakable(
        key, capture_fn, pool=pool, model=model, input_addresses=input_addresses
    )


def log_init_summary() -> None:
    """End of the worker's warmup: one line with what this rank saved or restored."""
    from foundry.integration.vllm import hooks

    hooks.log_init_summary()
