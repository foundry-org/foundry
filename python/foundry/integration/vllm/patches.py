# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Interim monkeypatches: stand-ins for vLLM hooks that do not exist yet.

Each ``patch_*`` function below wraps one vLLM 0.34.0 function so that it calls
the matching :mod:`.api` function, and names the vLLM hook meant to replace it
("Replaced by"). A patch whose wrapped function sees Foundry inactive (mode
none, e.g. after a fallback) calls the original unchanged.

:func:`install` runs only after ``support.source_unsupported_reason`` found
every patched or relied-on function unchanged from vLLM 0.34.0
(``support.PATCHED_SOURCES``); see :mod:`.plugin`.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import time

log = logging.getLogger("vllm.foundry.patches")

# Survives fork: a forked child inherits the patched functions.
_INSTALLED = False


def install() -> None:
    """Install every interim patch. Idempotent."""
    global _INSTALLED
    if _INSTALLED:
        return
    patch_distributed_init()
    patch_kernel_warmup()
    patch_jit_warmup()
    patch_profile_run()
    patch_load_model()
    patch_determine_available_memory()
    patch_profile_cudagraph_memory()
    patch_capture_model()
    patch_breakable_capture()
    patch_breakable_nccl_all_reduce()
    patch_full_capture()
    _INSTALLED = True
    log.info("[foundry] interim vLLM patches installed")


def patch_engine_core_spawn() -> None:
    """Replaced by: seam a4, ``api.configure_subprocess`` around vLLM's
    ``Process.start()`` of each engine core.

    API server only. vLLM 0.34 starts the engine core inside
    ``numa_utils.configure_subprocess(..., process_kind="EngineCore")``
    (``CoreEngineProcManager.__init__``, called through the module attribute);
    the wrapper adds :func:`api.configure_subprocess` inside it, so the engine
    core starts with the hook's environment and this process keeps its own.
    Idempotent."""
    from vllm.utils import numa_utils

    from foundry.integration.vllm import api

    orig = numa_utils.configure_subprocess
    if getattr(orig, "_foundry_wrapped", False):
        return

    @contextlib.contextmanager
    def patched(vllm_config, local_rank, dp_local_rank=None, process_kind="worker"):
        with orig(vllm_config, local_rank, dp_local_rank, process_kind):
            if process_kind == "EngineCore" and api.is_active():
                with api.configure_subprocess():
                    yield
            else:
                yield

    patched._foundry_wrapped = True
    numa_utils.configure_subprocess = patched
    log.info("[foundry] the engine core starts with Foundry's hook (API server unchanged)")


def patch_distributed_init() -> None:
    """Replaced by: seam c1, ``before_distributed_init`` /
    ``after_distributed_init`` around vLLM's call in ``Worker.init_device``.

    Wraps ``gpu_worker.init_worker_distributed_environment`` (called by name
    from ``Worker.init_device``). An :class:`api.Unsupported` falls back to a
    native start here. ``after_distributed_init`` runs on every rank, active or
    not: it is where the ranks agree (one collective, before any other Foundry
    collective), so a rank that fell back takes the others with it."""
    import vllm.v1.worker.gpu_worker as gpu_worker

    from foundry.integration.vllm import api

    orig = gpu_worker.init_worker_distributed_environment

    @functools.wraps(orig)
    def patched(vllm_config, rank, distributed_init_method=None, local_rank=-1, backend="nccl"):
        if api.is_active():
            try:
                api.before_distributed_init(vllm_config)
            except api.Unsupported as e:
                api.deactivate(step=e.step, reason=e.reason, quiet=e.quiet)
        t0 = time.perf_counter()
        result = orig(vllm_config, rank, distributed_init_method, local_rank, backend)
        api.after_distributed_init()
        if api.is_active():
            log.info(
                "[foundry TIMING] init_worker_distributed_environment: %.3f s",
                time.perf_counter() - t0,
            )
        return result

    gpu_worker.init_worker_distributed_environment = patched


def patch_kernel_warmup() -> None:
    """Replaced by: config pins at activation (seam a2 / L1: vLLM's warmup
    knobs, ``kernel_config.enable_flashinfer_autotune`` and friends).

    Skips all of vLLM's ``kernel_warmup`` (the JIT warm-up registry, DeepGEMM,
    FlashInfer autotune and attention, Triton and CuTe DSL warm-ups): it
    allocates process-dependent workspaces, which would move every later
    allocation away from the archived addresses. Foundry archives the CUDA
    modules the graphs use; kernels outside the graphs compile at first use
    when their JIT caches are cold (docs/vllm/overview.md, "Kernel warm-up")."""
    import vllm.v1.worker.gpu_worker as gpu_worker

    from foundry.integration.vllm import hooks

    orig = gpu_worker.kernel_warmup

    @functools.wraps(orig)
    def patched(worker):
        if hooks.skip_warmup("kernel_autotune"):
            return None
        return orig(worker)

    gpu_worker.kernel_warmup = patched


def patch_jit_warmup() -> None:
    """Replaced by: config pin ``kernel_config.enable_jit_warmup=False`` (seam L1).

    EXPERIMENTAL (lean): skips the runner's ``warmup_kernels`` pass, about six
    eager forwards before capture."""
    import vllm.v1.worker.gpu_worker as gpu_worker

    from foundry.integration.vllm import hooks

    orig = gpu_worker.warmup_kernels

    @functools.wraps(orig)
    def patched(*args, **kwargs):
        if hooks.skip_warmup("jit"):
            log.info("[foundry] lean: skipped warmup_kernels")
            return None
        return orig(*args, **kwargs)

    gpu_worker.warmup_kernels = patched


def patch_profile_run() -> None:
    """Replaced by: seam e0 (``prepare_profile_run`` at the start of the
    profile run, as vllm#74842's ``prepare_capture_state``) and a "skip the
    profile run when the KV size is fixed" knob (seam L1), pinned at
    activation.

    Calls ``api.prepare_profile_run`` first. EXPERIMENTAL (lean): skips the
    memory-profiling forward; needs a fixed KV size (LOAD reuses SAVE's
    archived budget anyway)."""
    from vllm.v1.worker.gpu import model_runner

    from foundry.integration.vllm import hooks

    cls = model_runner.GPUModelRunner
    orig = cls.profile_run

    from foundry.integration.vllm import api

    @functools.wraps(orig)
    def patched(self, *args, **kwargs):
        api.prepare_profile_run(self.vllm_config)
        if hooks.skip_warmup("profile_run"):
            log.info("[foundry] lean: skipped profile_run")
            return None
        return orig(self, *args, **kwargs)

    cls.profile_run = patched


def patch_load_model() -> None:
    """Replaced by: seam c2, ``before_load_model`` / ``after_load_model``
    around the loader's weight load.

    Wraps ``GPUModelRunner.load_model`` and, inside it, the loader's
    ``load_model`` (``model_runner.get_model_loader`` is swapped for the call)."""
    from vllm.v1.worker.gpu import model_runner

    from foundry.integration.vllm import api

    cls = model_runner.GPUModelRunner
    orig = cls.load_model

    @functools.wraps(orig)
    def patched(self, *args, **kwargs):
        if not api.is_active():
            return orig(self, *args, **kwargs)
        t0 = time.perf_counter()
        runner = self
        orig_get_loader = model_runner.get_model_loader

        def patched_get_loader(load_config):
            loader = orig_get_loader(load_config)
            orig_loader_load = loader.load_model

            def load_with_callbacks(*_a, **_k):
                api.before_load_model()
                model = orig_loader_load(
                    vllm_config=runner.vllm_config, model_config=runner.model_config
                )
                api.after_load_model(model)
                return model

            loader.load_model = load_with_callbacks
            return loader

        model_runner.get_model_loader = patched_get_loader
        try:
            result = orig(self, *args, **kwargs)
        finally:
            model_runner.get_model_loader = orig_get_loader
        log.info("[foundry TIMING] GPUModelRunner.load_model: %.3f s", time.perf_counter() - t0)
        return result

    cls.load_model = patched


def patch_determine_available_memory() -> None:
    """Replaced by: seam c4, ``replay_kv_budget`` at the top and
    ``record_kv_budget`` at the return of ``Worker.determine_available_memory``."""
    import vllm.v1.worker.gpu_worker as gpu_worker

    from foundry.integration.vllm import api

    cls = gpu_worker.Worker
    orig = cls.determine_available_memory

    @functools.wraps(orig)
    def patched(self) -> int:
        if not api.is_active():
            return orig(self)
        budget = api.replay_kv_budget()
        if budget is not None:
            return budget
        return api.record_kv_budget(orig(self))

    cls.determine_available_memory = patched


def patch_profile_cudagraph_memory() -> None:
    """Replaced by: seam b4, ``replay_graph_memory_estimate`` at the top and
    ``record_graph_memory_estimate`` at the return of
    ``GPUModelRunner.profile_cudagraph_memory``; vLLM does not consult the
    capture backends while it profiles graph memory (``_capture_mem_samples``
    set).

    A lean LOAD returns SAVE's estimate without the pass; otherwise vLLM's
    throwaway graph-memory profile runs with Foundry's mode set to none
    (``hooks.profiling_capture``), so its graphs are captured natively, and
    then drops the profiling block tables vLLM's teardown keeps on the runner
    (``hooks.release_profiling_state``)."""
    from vllm.v1.worker.gpu import model_runner

    from foundry.integration.vllm import api, hooks

    cls = model_runner.GPUModelRunner
    orig = cls.profile_cudagraph_memory

    @functools.wraps(orig)
    def patched(self, *args, **kwargs):
        if not api.is_active():
            return orig(self, *args, **kwargs)
        estimate = api.replay_graph_memory_estimate()
        if estimate is not None:
            return estimate
        t0 = time.perf_counter()
        with hooks.profiling_capture():
            estimate = orig(self, *args, **kwargs)
        log.info("[foundry TIMING] profile_cudagraph_memory: %.3f s", time.perf_counter() - t0)
        hooks.release_profiling_state(self)
        return api.record_graph_memory_estimate(estimate)

    cls.profile_cudagraph_memory = patched


def patch_capture_model() -> None:
    """Replaced by: seam c3 (``capture_scope`` around each capture set of
    ``GPUModelRunner.capture_model``), e1-e3 (vLLM's own prebuild of lazily
    created workspaces; Foundry prebuilds them inside ``capture_scope`` until
    then), e4 (``lock_workspace_after_capture``) and a5 (``log_init_summary``)."""
    from vllm.v1.worker.gpu import model_runner
    from vllm.v1.worker.workspace import unlock_workspace

    from foundry.integration.vllm import api

    cls = model_runner.GPUModelRunner
    orig = cls.capture_model

    @functools.wraps(orig)
    def patched(self, *, profile_only: bool = False):
        if not api.is_active():
            return orig(self, profile_only=profile_only)
        builders = [
            b for ag_list in self.attn_groups for ag in ag_list for b in ag.metadata_builders
        ]
        with api.capture_scope(
            "decoder",
            vllm_config=self.vllm_config,
            device=self.device,
            metadata_builders=builders,
            profile_only=profile_only,
            model_state=self.model_state,
        ):
            result = orig(self, profile_only=profile_only)
            # vLLM 0.34 locks its workspace at the end of capture_model.
            if not api.lock_workspace_after_capture():
                unlock_workspace()
        if not profile_only:
            api.log_init_summary()
        return result

    cls.capture_model = patched


def patch_full_capture() -> None:
    """Replaced by: seams b1-b3, ``capture_warmup`` / ``capture_one``
    called from ``CudaGraphManager.capture`` (``capture_hook`` installs an
    interim copy of vLLM 0.34.0's loop with that call when vLLM has none)."""
    from vllm.v1.worker.gpu import cudagraph_utils

    from foundry.integration.vllm import capture_hook

    capture_hook.install()
    cudagraph_utils.set_graph_capture_backend(capture_hook.ApiBackend())


def patch_breakable_capture() -> None:
    """Replaced by: seams d1-d3, a breakable capture backend in
    ``BreakableCUDAGraphWrapper._capture`` (a per-segment graph factory, eager
    steps recorded as values) calling ``capture_one_breakable``.

    The capture body below is vLLM 0.34.0's, with NCCL's graph allocator bound
    explicitly (Foundry captures at the driver layer). The archive keys
    segments by ``BatchDescriptor`` in the global pool, so ``key_fn``-keyed
    entries (multi-module MTP) and the cuMem pool (sleep mode) cannot be
    persisted; the config step refuses both before anything is set up."""
    import gc

    import torch
    from vllm.compilation import breakable_cudagraph as bcg
    from vllm.distributed.device_communicators.pynccl_allocator import set_graph_pool_id
    from vllm.model_executor.offloader.base import get_offloader
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import weak_ref_tensors

    from foundry.integration.vllm import api, breakable_ops

    cls = bcg.BreakableCUDAGraphWrapper
    orig = cls._capture

    @functools.wraps(orig)
    def patched(self, entry, args, kwargs):
        if not api.is_active():
            return orig(self, entry, args, kwargs)
        if self.key_fn is not None or self.vllm_config.use_cumem_cudagraph_pool:
            # Unreachable: config_unsupported_reason refuses what sets them
            # (speculative decoding's multi-module MTP; sleep mode's cuMem pool).
            raise RuntimeError(
                "[foundry] breakable SAVE/LOAD reached a key_fn graph or the cuMem pool, "
                "which the config step refuses"
            )
        entry.input_addresses = self._collect_tensor_addresses(args, kwargs)
        set_graph_pool_id(
            self.graph_pool if self.graph_pool is not None else current_platform.graph_pool_handle()
        )

        def capture_fn(capture):
            if gc.isenabled():
                gc.collect()
                torch.accelerator.empty_cache()
            get_offloader().sync_prev_onload()
            with capture:
                output = self.runnable(*args, **kwargs)
                get_offloader().join_after_forward()
                output = weak_ref_tensors(output)
            return output

        result = api.capture_one_breakable(
            entry.batch_descriptor,
            capture_fn,
            pool=self.graph_pool,
            model=breakable_ops.model_root(self),
            input_addresses=entry.input_addresses,
        )
        if result is None:
            return orig(self, entry, args, kwargs)
        entry.capture, entry.output = result
        return entry.output

    cls._capture = patched


def patch_breakable_nccl_all_reduce() -> None:
    """Replaced by: seam d4, the breakable capture's ``eager_ops`` marker
    (``api.EAGER_OPS``): vLLM's pynccl all-reduce runs as an eager step, never
    captured.

    Wraps ``PyNcclCommunicator.all_reduce``; outside a capture, or with
    Foundry inactive, it is vLLM's call. Inside a capture the check always
    runs (``hooks.eager_all_reduce``): only a call with the default ``op`` and
    ``stream`` becomes an eager step, which re-issues it as a plain sum on the
    current stream; any other call inside a FULL graph SAVE or a breakable
    capture raises."""
    import inspect

    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    from foundry.integration.vllm import api, hooks

    orig = PyNcclCommunicator.all_reduce
    signature = inspect.signature(orig)

    @functools.wraps(orig)
    def patched(self, in_tensor, out_tensor=None, *args, **kwargs):
        if api.is_active():
            out = hooks.eager_all_reduce(
                self,
                in_tensor,
                out_tensor,
                eager_ok=defaults_only(signature, (self, in_tensor, out_tensor, *args), kwargs),
            )
            if out is not None:
                return out
        return orig(self, in_tensor, out_tensor, *args, **kwargs)

    PyNcclCommunicator.all_reduce = patched


def defaults_only(signature, args, kwargs, names=("op", "stream")) -> bool:
    """Whether a call passes nothing but the defaults for ``names``."""
    bound = signature.bind(*args, **kwargs)
    for name in names:
        if name in bound.arguments and bound.arguments[name] != signature.parameters[name].default:
            return False
    return True
