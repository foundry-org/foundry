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
import os
import time
from typing import Any

log = logging.getLogger("vllm.foundry.patches")

# Survives fork: a forked child inherits the patched functions.
_INSTALLED = False
# Expert-parallel features whose patch is installed (``support.EP_SOURCES``
# names them); ``support.config_unsupported_reason`` refuses a feature that
# is used without its patch (vLLM's own interface has no such seam yet).
_EP_PATCHED: set[str] = set()


def ep_patched(feature: str) -> bool:
    return feature in _EP_PATCHED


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
    patch_nccl_gather_scatter()
    patch_full_capture()
    patch_eplb_communicator()
    patch_deepep_low_latency()
    patch_nixl_ep()
    patch_fi_one_sided()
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

    Skips the runner's ``warmup_kernels`` pass (about six eager forwards before
    capture) on SAVE and LOAD alike (``hooks.WARMUPS``)."""
    import vllm.v1.worker.gpu_worker as gpu_worker

    from foundry.integration.vllm import hooks

    orig = gpu_worker.warmup_kernels

    @functools.wraps(orig)
    def patched(*args, **kwargs):
        if hooks.skip_warmup("jit"):
            return None
        return orig(*args, **kwargs)

    gpu_worker.warmup_kernels = patched


def patch_profile_run() -> None:
    """Replaced by: seam e0 (``prepare_profile_run`` at the start of the
    profile run, as vllm#74842's ``prepare_capture_state``).

    Calls ``api.prepare_profile_run`` first. vLLM runs the profile run only
    when it profiles memory (a recording start, or an archive without a
    memory plan); with a plan ``replay_kv_budget`` skips it on SAVE and LOAD."""
    from vllm.v1.worker.gpu import model_runner

    from foundry.integration.vllm import api

    cls = model_runner.GPUModelRunner
    orig = cls.profile_run

    @functools.wraps(orig)
    def patched(self, *args, **kwargs):
        api.prepare_profile_run(self.vllm_config)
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


def _kv_cache_bytes(worker: Any, budget: int) -> int | None:
    """What vLLM will allocate for the KV cache with ``budget``: the budget, or
    fewer bytes with ``--num-gpu-blocks-override`` (vLLM then allocates that
    many blocks; a block costs at most the sum of every layer's page). None
    when it cannot tell (the budget then counts)."""
    override = getattr(worker.cache_config, "num_gpu_blocks_override", None)
    if override is None:
        return None
    try:
        specs = worker.model_runner.get_kv_cache_spec()
        per_block = sum(int(spec.page_size_bytes) for spec in specs.values())
    except Exception:  # noqa: BLE001 - a sizing hint only
        return None
    return min(int(budget), int(override) * per_block) if per_block else None


def patch_determine_available_memory() -> None:
    """Replaced by: seam c4, ``replay_kv_budget`` at the top (a budget from the
    memory plan: vLLM's profiling does not run) and ``record_kv_budget`` at
    the return of ``Worker.determine_available_memory`` (with vLLM's peak
    activation memory, for the plan)."""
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
        measured = orig(self)
        return api.record_kv_budget(
            measured,
            peak_activation=getattr(self, "peak_activation_memory", None),
            kv_cache_bytes=_kv_cache_bytes(self, measured),
        )

    cls.determine_available_memory = patched


def patch_profile_cudagraph_memory() -> None:
    """Replaced by: seam b4, ``replay_graph_memory_estimate`` at the top and
    ``record_graph_memory_estimate`` at the return of
    ``GPUModelRunner.profile_cudagraph_memory``; vLLM does not consult the
    capture backends while it profiles graph memory (``_capture_mem_samples``
    set).

    vLLM's throwaway graph-memory profile runs (only when vLLM profiles
    memory: with a memory plan it never does) with Foundry's mode set to none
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
            graph_manager=self.cudagraph_manager,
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


def patch_nccl_gather_scatter() -> None:
    """Guard FULL graphs and breakable segments until Foundry can restore NCCL.

    Unlike all-reduce, neither collective has an eager step in EAGER_OPS.
    """
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    from foundry.integration.vllm import hooks

    def guard(orig):
        @functools.wraps(orig)
        def patched(self, *args, **kwargs):
            if not self.disabled:
                hooks.reject_captured_nccl(orig.__name__)
            return orig(self, *args, **kwargs)

        return patched

    PyNcclCommunicator.all_gather = guard(PyNcclCommunicator.all_gather)
    PyNcclCommunicator.reduce_scatter = guard(PyNcclCommunicator.reduce_scatter)


def defaults_only(signature, args, kwargs, names=("op", "stream")) -> bool:
    """Whether a call passes nothing but the defaults for ``names``."""
    bound = signature.bind(*args, **kwargs)
    for name in names:
        if name in bound.arguments and bound.arguments[name] != signature.parameters[name].default:
            return False
    return True


def patch_eplb_communicator() -> None:
    """Replaced by: seam c5, ``with api.uncaptured_allocations():`` around
    vLLM's EPLB communicator creation (``EplbState``).

    The communicator moves expert weights between ranks when EPLB rebalances;
    no captured graph reads its buffers. Its construction allocates at
    process-dependent points (NCCL / NIXL / UCX buffers and agents, e.g.
    UCX's protocol probe maps a 2 MiB VA while NIXL initializes), so it is
    built outside the region on SAVE and LOAD alike: the archived allocation
    sequence never sees it. ``EplbState`` calls ``create_eplb_communicator``
    by its name in ``eplb_state``; the patch rebinds that name, only when it
    is still ``eplb_communicator``'s function."""
    from vllm.distributed.eplb import eplb_communicator, eplb_state

    from foundry.integration.vllm import api

    orig = getattr(eplb_state, "create_eplb_communicator", None)
    if orig is None or orig is not getattr(eplb_communicator, "create_eplb_communicator", None):
        log.warning(
            "[foundry] eplb_state.create_eplb_communicator is not eplb_communicator's: "
            "EPLB stays unsupported"
        )
        return

    @functools.wraps(orig)
    def patched(*args, **kwargs):
        with api.uncaptured_allocations():
            return orig(*args, **kwargs)

    eplb_state.create_eplb_communicator = patched
    _EP_PATCHED.add("eplb")


def patch_deepep_low_latency() -> None:
    """Replaced by: seam L4, a DeepEP buffer option in vLLM's all-to-all
    manager under graph persistence (fabric memory, no NVLink buffer).

    DeepEP low-latency moves tokens through its NVSHMEM (RDMA) buffer, which
    lives in NVSHMEM's symmetric heap. Under Foundry's hook that heap is a
    large reserve placed at a deterministic hint above the region (the same
    VA on SAVE and LOAD while the reserve sequence is the same), backed by
    VMM fabric memory the hook tracks (``use_fabric`` where DeepEP has it).
    The NVLink buffer is not used by the low-latency kernels; it is
    allocated with cudaMalloc and opened on the peers through CUDA IPC at
    driver-chosen addresses, so it is dropped (``num_nvl_bytes = 0``).
    Unchanged while Foundry is inactive."""
    from vllm.distributed.device_communicators.all2all import DeepEPLLAll2AllManager

    from foundry.integration.vllm import api

    orig = DeepEPLLAll2AllManager._make_all2all_kwargs

    @functools.wraps(orig)
    def patched(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        if not isinstance(out, dict) or not api.is_active():
            return out
        import inspect

        import deep_ep  # type: ignore[import-not-found]

        if "use_fabric" in inspect.signature(deep_ep.Buffer.__init__).parameters:
            out["use_fabric"] = True
        out["num_nvl_bytes"] = 0
        return out

    DeepEPLLAll2AllManager._make_all2all_kwargs = patched
    _EP_PATCHED.add("deepep_low_latency")


def patch_nixl_ep() -> None:
    """Replaced by: seam c5 around NIXL EP's buffer init, plus NIXL EP's own
    fixed-VA window (``NIXL_EP_VA_BASE``, a NIXL EP built with it).

    vLLM builds one NIXL EP buffer while it constructs the MoE layers: NIXL /
    UCX agents, registrations and peer mappings at process-dependent points,
    so it is built outside the region. The buffers the captured kernels use
    come from NIXL EP's window, at the same addresses on SAVE and LOAD:
    checked here (its regions start on 2 GiB boundaries, the RDMA buffer
    second). A NIXL EP that did not use the window is a refusal at
    ``weights_loaded`` (every rank starts natively), not an error."""
    from vllm.distributed.device_communicators.all2all import NixlEPAll2AllManager

    from foundry.integration.vllm import api, hooks

    cls = NixlEPAll2AllManager
    orig = cls._init_buffer

    @functools.wraps(orig)
    def patched(self, *args, **kwargs):
        if not api.is_active():
            return orig(self, *args, **kwargs)
        import torch

        base = int(os.environ["NIXL_EP_VA_BASE"], 0)  # support.fixed_va_window_refusal
        t = time.perf_counter()
        with api.uncaptured_allocations():
            out = orig(self, *args, **kwargs)
        state = cls._buffer
        rdma = state.buffer.get_local_buffer_tensor(
            dtype=torch.int8, use_rdma_buffer=True
        ).data_ptr()
        want = base + (2 << 30)
        if rdma != want:
            hooks.refuse_ep_buffer(
                f"NIXL EP's RDMA buffer is at {rdma:#x}, not {want:#x} in its fixed-VA window "
                "(a NIXL EP without the window, or not first on the path)"
            )
        else:
            log.info(
                "[foundry] NIXL EP buffer (RDMA at %#x) built outside the region in %.3f s",
                rdma,
                time.perf_counter() - t,
            )
        return out

    cls._init_buffer = patched
    _EP_PATCHED.add("nixl_ep")


def _fixed_va_reserve(mnnvl, base: int):
    """FlashInfer's ``MnnvlMemory.new_mnnvl_memory_address``, reserving at
    ``base`` exactly (FlashInfer 0.7.3 passes no address hint)."""
    M = mnnvl.MnnvlMemory
    cuda, check = mnnvl.cuda, mnnvl.checkCudaErrors

    def new_mnnvl_memory_address(mapping, size):
        page = M.fabric_page_size
        stride = (size + page - 1) // page * page
        total = stride * M.get_comm(mapping).Get_size()
        ptr = int(check(cuda.cuMemAddressReserve(total, page, base, 0)))
        if ptr != base:
            check(cuda.cuMemAddressFree(cuda.CUdeviceptr(ptr), total))
            raise RuntimeError(
                f"[foundry] FlashInfer MNNVL workspace: the reserve of {total} B at {base:#x} "
                f"returned {ptr:#x} (the window is taken)"
            )
        M.current_start_address, M.current_rank_stride, M.current_mem_offset = ptr, stride, 0

    return new_mnnvl_memory_address


def patch_fi_one_sided() -> None:
    """Replaced by: seam c5 around the manager's ``initialize`` plus a
    fixed-VA option in FlashInfer's MNNVL memory (``FI_MNNVL_VA_BASE``).

    FlashInfer's NVLink one-sided all-to-all reserves its workspace (world
    size x stride, fabric memory mapped on every peer) without an address
    hint, and the captured dispatch / combine kernels hold workspace
    pointers. Under Foundry the reserve is pinned at ``FI_MNNVL_VA_BASE`` and
    built outside the region on SAVE and LOAD. A workspace elsewhere is a
    refusal (before the weights are checked) or an error (after)."""
    from vllm.distributed.device_communicators.all2all import FlashInferNVLinkOneSidedManager

    from foundry.integration.vllm import api, hooks

    cls = FlashInferNVLinkOneSidedManager
    orig = cls.initialize

    @functools.wraps(orig)
    def patched(self, *args, **kwargs):
        if not api.is_active():
            return orig(self, *args, **kwargs)
        from flashinfer.comm import mnnvl

        base = int(os.environ["FI_MNNVL_VA_BASE"], 0)  # support.fixed_va_window_refusal
        mnnvl.MnnvlMemory.new_mnnvl_memory_address = staticmethod(_fixed_va_reserve(mnnvl, base))
        t = time.perf_counter()
        with api.uncaptured_allocations():
            out = orig(self, *args, **kwargs)
        ws = self.get_communication().workspace
        if ws.data_ptr() != base:
            hooks.refuse_ep_buffer(
                f"FlashInfer's one-sided workspace is at {ws.data_ptr():#x}, not {base:#x}"
            )
        else:
            log.info(
                "[foundry] FlashInfer one-sided workspace (%d ranks, at %#x) built outside the "
                "region in %.3f s",
                ws.shape[0],
                base,
                time.perf_counter() - t,
            )
        return out

    cls.initialize = patched
    _EP_PATCHED.add("flashinfer_nvlink_one_sided")
