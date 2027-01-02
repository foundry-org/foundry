# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""What the Foundry vLLM integration refuses, before anything is set up.

Two kinds of refusal, both ending in a native start (vLLM captures its graphs
as without Foundry; see ``api.Unsupported``):

- **Source guards.** Until vLLM has the hooks of ``api``, ``patches`` wraps or
  replaces vLLM internals, written against one vLLM release. A vLLM that
  changed one of them could make SAVE record, or LOAD restore, the wrong thing
  without an error, so the patches are installed only when the source of every
  patched or relied-on function matches that release (``source_unsupported_reason``).
- **Configuration.** Engine features whose memory Foundry does not yet keep at
  fixed addresses, or that change what is captured (``config_unsupported_reason``).

Nothing here imports vLLM at module import.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import os
from collections.abc import Callable, Mapping
from typing import Any

from foundry.integration.vllm.selection import Selection

# The release series the interim patches are written for. Any release of the
# series (0.34.0, 0.34.1, ...) is accepted when the source of every pinned
# function still matches 0.34.0's; a patch release that changed one falls back
# natively with the list of changed functions.
SUPPORTED_VLLM_SERIES = (0, 34)
PINNED_VLLM_VERSION = "0.34.0"

# "module:qualname" -> sha256 of inspect.getsource() in vLLM 0.34.0. Each entry
# is a function a patch in ``patches`` replaces, wraps, or calls by name, or a
# private vLLM function the integration calls directly.
PATCHED_SOURCES: dict[str, str] = {
    # patch_breakable_capture: replaces BreakableCUDAGraphWrapper._capture,
    # subclasses BreakableCUDAGraphCapture and sets its private fields.
    "vllm.compilation.breakable_cudagraph:BreakableCUDAGraphCapture": (
        "4fa0470dc42baf1e02b7a4a60f3105c9fd81a4a000f01e71eeccfef20196fd39"
    ),
    "vllm.compilation.breakable_cudagraph:_BreakableEntry": (
        "373c8b8a5fbcbb7d8a0f351b90569a8b3bf337f071a380f880448f8d07b62ce3"
    ),
    "vllm.compilation.breakable_cudagraph:BreakableCUDAGraphWrapper._capture": (
        "9ae74b52779b60d7fff5f43826cc30a538f8183bfd561b239c1b07d411c5345f"
    ),
    "vllm.compilation.breakable_cudagraph:BreakableCUDAGraphWrapper._collect_tensor_addresses": (
        "484cd1e6663603efa13b299e0d4ea76f0459a5201ed95b6622c837d6cf3bd7b6"
    ),
    # patch_distributed_init / patch_kernel_warmup / patch_jit_warmup rebind
    # module-level names of gpu_worker; these Worker methods call them by name.
    "vllm.v1.worker.gpu_worker:init_worker_distributed_environment": (
        "b8ecedb6d9f6c47b8223af1ca64a69dbc69d7542182494cc7316904db159cfc5"
    ),
    "vllm.v1.worker.gpu_worker:Worker.init_device": (
        "607ff8be3f8b26a33bd85c13762b799057852690863c6fb83207c6771101b3b1"
    ),
    "vllm.v1.worker.gpu_worker:Worker._compile_or_warm_up_model": (
        "280c1fd4d64c6746c30feabf959171f38ff1cfd03ae62f185be31c1adb21a015"
    ),
    "vllm.v1.worker.gpu_worker:Worker.determine_available_memory": (
        "e3736e62ffb8dfc6cc911a16bae057d620a87a9c244415a2fd90bc57c4a023d1"
    ),
    # runtime.workspace_sizes / grow_workspaces read and resize its slots as
    # _ensure_workspace_size does (the memory plan's stand-in for the profile run).
    "vllm.v1.worker.workspace:WorkspaceManager": (
        "15db682f856ca248f445b4e9314380efc9fa6e82b27d70edda7d5c96614f6d95"
    ),
    "vllm.model_executor.warmup.kernel_warmup:kernel_warmup": (
        "6644db3f2999f8cfb58f52f9e71a3cc137f25e94cea0ff43ec3f8d14835ddc24"
    ),
    "vllm.v1.worker.gpu.warmup:warmup_kernels": (
        "552f592ccacc5b15f98f7ac286bdb5d2d9c0bc8dd378006d950961238378eb0e"
    ),
    # patch_breakable_nccl_all_reduce / patch_nccl_gather_scatter.
    "vllm.distributed.device_communicators.pynccl:PyNcclCommunicator.all_reduce": (
        "21fde373a6946e0071725df65a11d8e5089e59153eba5a4aaa27405d018504f7"
    ),
    "vllm.distributed.device_communicators.pynccl:PyNcclCommunicator.all_gather": (
        "acbe35089650c44001761d4cecabed0ef75a804fa5f0707da71f4c99afc9452d"
    ),
    "vllm.distributed.device_communicators.pynccl:PyNcclCommunicator.reduce_scatter": (
        "da7be2e0ee6ac0f00d03e5e3a5b64a46870d4af6b6882d4b8c556d9764d62414"
    ),
    # patch_profile_run / patch_load_model / patch_profile_cudagraph_memory /
    # patch_capture_model.
    "vllm.v1.worker.gpu.model_runner:GPUModelRunner.profile_run": (
        "56884f5f9d0f36d51e83a8ab4459cfd20abcef728b57e9d351096254567a2a5b"
    ),
    "vllm.v1.worker.gpu.model_runner:GPUModelRunner.load_model": (
        "6834ac2c05a49e037661fc88787ab1062e7ed240254755a2396fe3875be1ec1d"
    ),
    "vllm.v1.worker.gpu.model_runner:GPUModelRunner.profile_cudagraph_memory": (
        "76767eff3e3d0b40658d071247d076907329e6d130d2509a9252a319c55f86b9"
    ),
    "vllm.v1.worker.gpu.model_runner:GPUModelRunner.capture_model": (
        "4f688b40581956a94c4596ea8fd9219ada558dbb1028a6747d8f44159f0238d6"
    ),
    # hooks._all_ranks_agree: LOAD's ranks agree on a native fallback.
    "vllm.distributed.utils:all_reduce_int": (
        "54e55f52d6a615c038a6f48ff7dd351f3e2dc1018b71fa58491eee89705d6a98"
    ),
    # prepare.ENTRIES: vLLM functions that make a buffer on first use, called
    # directly at a fixed point before the captures.
    "vllm.model_executor.layers.fused_allreduce_gemma_rms_norm:_can_use_flashinfer": (
        "6d67e761593e357bacd684f03f957667dbc94a754b74a4e3dd7f04ae363cc8fc"
    ),
    "vllm.v1.attention.backends.flashinfer:_get_trtllm_workspace_buffer": (
        "7d350bacbf65e42ad03c4aa70fdbbad6a1f3aa448a71ed800f3e3c09e1d0b794"
    ),
    "vllm.v1.attention.backends.flashinfer:FlashInferMetadataBuilder._get_workspace_buffer": (
        "5b664c14514556a77cc2eb41d018378e59e62780c33a15bfe71a4f68cb9aed7e"
    ),
    "vllm.v1.attention.backends.mla.flashinfer_mla:_get_workspace_buffer": (
        "8a1d3c9a3268893ca278ed8262c7e85b395aa7aa7e7d04774b807c9714e2cb9b"
    ),
    "vllm.v1.attention.backends.mla.flashinfer_mla:_get_multi_ctas_kv_counter_buffer": (
        "165594abf5a6f20e92cbed3070ec59df538b350101c7297677342a8d6d9b3c78"
    ),
    "vllm.v1.attention.backends.mla.flashinfer_mla:_select_mla_decode_backend": (
        "26c2d838af1c282695cc2941e7e06f0673c2894a292753cbd44686be53bd6f45"
    ),
    "vllm.v1.attention.backends.mla.flashinfer_mla_sparse:_get_workspace_buffer": (
        "c17379650877b03909f1af4a27ced609c51d7c182da9b4314b86eb38435b7eda"
    ),
    (
        "vllm.distributed.device_communicators.flashinfer_all_reduce:"
        "FlashInferAllReduce._ensure_workspace"
    ): "6f6fc04b276808e3dbf2bb7c79c1161105087a428bd2221a4c547b8673454042",
    # prepare: vLLM's MoE permute scratch, sized through the experts' own
    # getter, as their first call would.
    "vllm.model_executor.layers.fused_moe.moe_permute_unpermute:MoEPermuteScratch.reserve": (
        "75c0901e4b2573d9de1753c4c5de5bfea6858f52f2e3a519fc6af507a6a1045e"
    ),
    "vllm.model_executor.layers.fused_moe.moe_permute_unpermute:get_moe_permute_scratch": (
        "db0968f53ac31385f4a07f2f18323edd915509809a57eff131de663c4755a9ac"
    ),
    (
        "vllm.model_executor.layers.fused_moe.experts.cutlass_moe:"
        "CutlassExpertsFp8Base._get_permute_scratch"
    ): "b068a5c3377f14aa10b1ad794b6d6dcf1d78022103e9a9860f752bda9a552c08",
    (
        "vllm.model_executor.layers.fused_moe.experts.cutlass_moe:"
        "CutlassExpertsW4A8Fp8._get_permute_scratch"
    ): "b068a5c3377f14aa10b1ad794b6d6dcf1d78022103e9a9860f752bda9a552c08",
    (
        "vllm.model_executor.layers.fused_moe.experts.fused_humming_moe:"
        "HummingExpertsBase._get_permute_scratch"
    ): "c745424de1fe700a84c00df906367238d351726d6df8fac01ba40628d813cc2e",
    # patch_capture_model unlocks the workspace on a LOAD that did not size it.
    "vllm.v1.worker.workspace:unlock_workspace": (
        "647e3e5388c8ae1daa2f88563cff0dc00b415331752cf70ea5349e67b4db45b4"
    ),
    # graph_ops: the graph pool of pynccl's allocator during capture.
    "vllm.distributed.device_communicators.pynccl_allocator:set_graph_pool_id": (
        "14217e322d32916a79d293afd40a4ecd573d2312cc7bdf98b4f0aa665547d880"
    ),
    # The base method captures nothing. A model state that overrides it
    # captures graphs of its own, which Foundry does not archive
    # (``model_state_unsupported_reason``); a vLLM whose base method starts
    # capturing changes this source.
    "vllm.v1.worker.gpu.model_states.interface:ModelState.capture_inner_cudagraphs": (
        "c990635851eb1eccbb3903febaa5a2682b04891f7ad5d9a3761b6a19642f19c1"
    ),
}

# The API server's patch (``patches.patch_engine_core_spawn``): the engine core
# is started inside ``numa_utils.configure_subprocess``, which Foundry wraps to
# give that one process its environment (``api.configure_subprocess``).
SPAWN_SOURCES: dict[str, str] = {
    "vllm.v1.engine.utils:CoreEngineProcManager.__init__": (
        "84c32cfb5272a79a914d6b08ad3104ab33e6d630ad2c6c1e67202c6bea64e256"
    ),
    "vllm.utils.numa_utils:configure_subprocess": (
        "52b6834d02b35dcb7e67a71a100e8426893e8cbcbe0319434527ea605dd8b3d1"
    ),
}

# capture_hook: the FULL-graph capture backend hook. Checked only while vLLM
# has no ``cudagraph_utils.set_graph_capture_backend`` of its own.
CAPTURE_HOOK_SOURCES: dict[str, str] = {
    "vllm.v1.worker.gpu.cudagraph_utils:CudaGraphManager.capture": (
        "7412b0706451aba867a5adf38eff2709b9d0c78ac5b7324fc22f4285fb5d2b0e"
    ),
    "vllm.v1.worker.gpu.cudagraph_utils:CudaGraphManager.run_fullgraph": (
        "af0da51c4ca27ed318af8d50baaaec3074de33820b2f1be4a6b75de1510a9bb3"
    ),
    "vllm.v1.worker.gpu.cudagraph_utils:ModelCudaGraphManager.capture": (
        "08d17cac2603a8dbe2d4e13a35cd33a9e0c821b76c048e5f2b4803cf5a65b3ea"
    ),
    "vllm.v1.worker.gpu.cudagraph_utils:ModelCudaGraphManager.run_fullgraph": (
        "9601425569906383209d353ff82e2fa49bafdd3778f9ee9cf094dec29f1a33ed"
    ),
}

_ALL2ALL = "vllm.distributed.device_communicators.all2all"

# Expert-parallel features that Foundry supports only through an interim
# patch (``patches``, ``patches.ep_patched``), with the sources each patch
# wraps or relies on. Checked at ``config`` and only for an engine that uses
# the feature, so a vLLM patch release that changed one of them refuses that
# feature alone. vLLM's own interface has no seam for them yet (c5, L4): there
# they stay refused.
EP_SOURCES: dict[str, dict[str, str]] = {
    # patches.patch_eplb_communicator (seam c5).
    "eplb": {
        "vllm.distributed.eplb.eplb_communicator:create_eplb_communicator": (
            "1cdb9db5c8206319c4242431a01bb402f21c6ece99d776683b8bf11cb15f1ec6"
        ),
    },
    # patches.patch_nixl_ep (seams c5 and L4).
    "nixl_ep": {
        f"{_ALL2ALL}:NixlEPAll2AllManager._init_buffer": (
            "407ee927d08216d1251a4ab9945d9a1d53bed768382a5b990eb86a46751d33c7"
        ),
    },
    # patches.patch_fi_one_sided (seams c5 and L4).
    "flashinfer_nvlink_one_sided": {
        f"{_ALL2ALL}:FlashInferNVLinkOneSidedManager.initialize": (
            "6eb004e4c5f9f281140db52104e11b2dd99f6f6a8b0ffbf0905412d2a8818ee3"
        ),
    },
    # patches.patch_deepep_low_latency (seam L4).
    "deepep_low_latency": {
        f"{_ALL2ALL}:DeepEPLLAll2AllManager._make_all2all_kwargs": (
            "9f83c40762c6348719a08070d829598e69d8d929c73aa8448431b354ea3a7030"
        ),
    },
}

# all2all backends whose buffers an interim patch keeps where the archived
# graphs expect them (``EP_SOURCES``): accepted with the patch, refused
# without it (vLLM's own interface, a changed source).
PATCHED_ALL2ALL = frozenset({"deepep_low_latency", "nixl_ep", "flashinfer_nvlink_one_sided"})
# all2all backends whose captured kernels hold addresses in a window the
# backend reserves at a fixed address given by an environment variable
# (``patches.patch_nixl_ep``, ``patch_fi_one_sided``): refused without it, or
# when it lies inside Foundry's region.
FIXED_VA_ALL2ALL = {
    "nixl_ep": "NIXL_EP_VA_BASE",
    "flashinfer_nvlink_one_sided": "FI_MNNVL_VA_BASE",
}
# all2all backends that allocate through NVSHMEM: a LOAD binds NVSHMEM's
# device state into the restored CUDA modules once the backend brought
# NVSHMEM up (``hooks.after_load_model``).
NVSHMEM_ALL2ALL = frozenset({"deepep_low_latency"})

# all2all backends of an expert-parallel engine whose buffers Foundry keeps
# where the captured dispatch / combine kernels expect them: allocated by
# torch's caching allocator inside the region, at the same offsets on SAVE and
# LOAD. Any other backend is refused: the others allocate through NVSHMEM,
# NIXL / UCX, CUDA IPC or a driver reserve without an address hint
# (DeepEP, NIXL EP, FlashInfer NVLink one-sided / two-sided, pplx, mori,
# ...), at addresses that need a mechanism of their own.
VALIDATED_ALL2ALL = frozenset({"allgather_reducescatter"})

# Attention backends that need vLLM's warm-up forward: KIMI_K3_KV_BALANCED_MLA
# raises when a decode shape first runs inside a capture.
WARMUP_ATTENTION_BACKENDS = frozenset({"KIMI_K3_KV_BALANCED_MLA"})

HOOK_LIBRARY = "libcuda_hook.so"


def source_digest(target: str) -> str:
    """sha256 of the source of ``module:qualname`` as this process sees it."""
    module_name, qualname = target.split(":")
    obj: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()


def changed_sources(
    sources: Mapping[str, str], digest: Callable[[str], str] = source_digest
) -> list[str]:
    """The entries of ``sources`` whose current source differs (or is gone)."""
    changed = []
    for target, expected in sources.items():
        try:
            if digest(target) != expected:
                changed.append(target)
        except (AttributeError, ImportError, OSError, TypeError):
            changed.append(target)
    return changed


def version_unsupported_reason(version: str) -> str | None:
    """Why the interim patches cannot apply to vLLM ``version``, or None.

    Accepts every release of ``SUPPORTED_VLLM_SERIES`` (patch releases and
    their pre-releases); the source pins then decide."""
    from packaging.version import InvalidVersion, Version

    try:
        release = Version(version).release
    except InvalidVersion:
        return f"vLLM {version!r}: not a release version; the Foundry patches need vLLM 0.34.x"
    series = ".".join(map(str, SUPPORTED_VLLM_SERIES))
    if tuple(release[:2]) != SUPPORTED_VLLM_SERIES:
        return (
            f"vLLM {version}: the Foundry patches are written for vLLM {series}.x "
            "(other versions need vLLM's own hooks)"
        )
    return None


def _vllm_version() -> str:
    import vllm

    return vllm.__version__


def _changed_reason(version: str, changed: list[str]) -> str:
    return (
        f"vLLM {version} differs from the vLLM {PINNED_VLLM_VERSION} source the Foundry "
        f"patches cover: {changed}"
    )


def spawn_unsupported_reason(
    version: str | None = None, *, digest: Callable[[str], str] = source_digest
) -> str | None:
    """API server: why the engine-core spawn cannot be wrapped, or None."""
    version = _vllm_version() if version is None else version
    reason = version_unsupported_reason(version)
    if reason is not None:
        return reason
    changed = changed_sources(SPAWN_SOURCES, digest)
    return _changed_reason(version, changed) if changed else None


def model_state_unsupported_reason(model_state: Any, base: type | None = None) -> str | None:
    """Why the runner's model state cannot be persisted, or None.

    A model state whose class overrides ``ModelState.capture_inner_cudagraphs``
    captures CUDA graphs of its own after the decoder's (vLLM 0.34:
    ``DeepseekV41ModelState``'s decoder-replay graphs). Foundry archives only
    the decoder's, so such a model starts natively. The model state exists
    only once the model is loaded, so this is checked at capture."""
    if base is None:
        from vllm.v1.worker.gpu.model_states.interface import ModelState

        base = ModelState
    cls = type(model_state)
    if getattr(cls, "capture_inner_cudagraphs", None) is not base.capture_inner_cudagraphs:
        return (
            f"the model state {cls.__module__}.{cls.__qualname__} captures CUDA graphs of its "
            "own (capture_inner_cudagraphs), which are not persisted yet"
        )
    return None


def model_unsupported_reason(selection: Selection) -> str | None:
    """After the model load: why Foundry cannot persist the model with what
    vLLM selected for it, or None.

    Marlin's lock buffer is created by the first call on each stream, which only
    a warm-up makes before vLLM locks its workspace. vLLM's Transformers backend
    gives its tensors a batch dimension; vLLM's FlashInfer all-reduce takes 2-D
    tensors only, so its all-reduces run on NCCL, inside the FULL graphs."""
    unsupported = WARMUP_ATTENTION_BACKENDS & selection.attention_backends
    if unsupported:
        return (
            f"attention backend {min(unsupported)} needs vLLM's warm-up forward, which "
            "SAVE and LOAD skip"
        )
    for kernel in selection.kernels:
        if any("Marlin" in base for base in kernel.bases):
            return (
                f"{kernel.layer} runs a Marlin kernel ({kernel.name}), whose lock buffer only "
                "a warm-up creates"
            )
    if selection.transformers_backend and selection.tp_size > 1:
        return (
            "the model runs in vLLM's Transformers backend with tensor parallelism, whose "
            "all-reduces run on NCCL inside the FULL CUDA graphs, which cannot be restored"
        )
    return None


def source_unsupported_reason(
    version: str | None = None,
    *,
    has_capture_hook: bool | None = None,
    digest: Callable[[str], str] = source_digest,
) -> str | None:
    """Why the interim patches cannot be installed in this vLLM, or None.

    Call before the patches are installed: afterwards some names resolve to
    the patched functions.
    """
    version = _vllm_version() if version is None else version
    reason = version_unsupported_reason(version)
    if reason is not None:
        return reason
    sources = dict(PATCHED_SOURCES)
    if has_capture_hook is None:
        from vllm.v1.worker.gpu import cudagraph_utils

        has_capture_hook = hasattr(cudagraph_utils, "set_graph_capture_backend")
    if not has_capture_hook:
        sources.update(CAPTURE_HOOK_SOURCES)
    changed = changed_sources(sources, digest)
    if changed:
        return _changed_reason(version, changed)
    return None


def hook_preloaded(environ_path: str = "/proc/self/environ") -> bool:
    """Whether this process started with Foundry's driver hook on ``LD_PRELOAD``.

    The hook interposes the CUDA driver only when it is preloaded; importing
    ``foundry`` also maps it (``foundry.ops`` links it), so the mapping proves
    nothing. ``/proc/self/environ`` holds the environment the process started
    with, unchanged by later ``os.environ`` edits. A process that started
    without the hook (vLLM's API server) only prepares its children.
    """
    try:
        with open(environ_path, "rb") as f:
            entries = f.read().split(b"\0")
    except OSError:
        return False
    for entry in entries:
        if entry.startswith(b"LD_PRELOAD="):
            libs = entry[len(b"LD_PRELOAD=") :].replace(b" ", b":").split(b":")
            return any(lib.endswith(HOOK_LIBRARY.encode()) for lib in libs)
    return False


# torch reads its allocator settings from either variable (PYTORCH_ALLOC_CONF
# is the newer name).
ALLOC_CONF_ENV = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")


def allocator_unsupported_reason(environ: Mapping[str, str]) -> str | None:
    """Why torch's allocator settings rule out a Foundry capture, or None.

    Foundry's capture refuses expandable segments and any backend other than
    torch's native caching allocator (``foundry.graph``); refusing them here
    starts the engine natively instead of failing at the first capture."""
    for var in ALLOC_CONF_ENV:
        for item in environ.get(var, "").split(","):
            key, _, value = item.partition(":")
            key, value = key.strip(), value.strip()
            if key == "expandable_segments" and value.lower() == "true":
                return f"{var} sets expandable_segments:True; Foundry's capture needs it off"
            if key == "backend" and value and value != "native":
                return f"{var} sets backend:{value}; Foundry's capture needs backend:native"
    return None


def ep_feature_unsupported_reason(
    feature: str, digest: Callable[[str], str] = source_digest
) -> str | None:
    """Why the expert-parallel ``feature`` (a key of ``EP_SOURCES``) cannot be
    persisted in this process, or None: its interim patch must be installed
    and the sources it covers unchanged."""
    from foundry.integration.vllm import patches

    if not patches.ep_patched(feature):
        return (
            f"Foundry's interim patch for {feature} is not installed (vLLM's own "
            "--cuda-graph-persistence interface has no hook for it yet)"
        )
    changed = changed_sources(EP_SOURCES[feature], digest)
    if changed:
        return f"vLLM differs from the source Foundry's {feature} patch covers: {changed}"
    return None


def fixed_va_window_refusal(backend: str, environ: Mapping[str, str]) -> str | None:
    """Why ``backend``'s fixed-VA window (``FIXED_VA_ALL2ALL``) is unusable, or
    None (also for a backend without one)."""
    var = FIXED_VA_ALL2ALL.get(backend)
    if var is None:
        return None
    value = environ.get(var, "")
    if not value:
        return (
            f"its buffers need a fixed-VA window outside Foundry's region: set {var} "
            "(the same on SAVE and LOAD)"
        )
    try:
        base = int(value, 0)
    except ValueError:
        return f"{var}={value!r} is not an address"
    from foundry.integration.vllm.config import get_config

    cfg = get_config()
    if cfg is not None:
        from foundry.allocation_region import parse_size

        start, end = cfg.base_addr, cfg.base_addr + parse_size(cfg.region_size)
        if start <= base < end:
            return f"{var}={value} lies inside Foundry's region [{start:#x}, {end:#x})"
    return None


def config_unsupported_reason(
    vllm_config: Any,
    environ: Mapping[str, str] = os.environ,
    *,
    digest: Callable[[str], str] = source_digest,
) -> tuple[str, bool] | None:
    """``(reason, quiet)`` when this engine configuration cannot be persisted,
    else None. ``quiet``: there is nothing to persist (no CUDA graphs).
    ``digest``: source digests of ``EP_SOURCES`` (tests).

    The checks read the configuration fields by name, without defaults: a
    vLLM that renamed or dropped one is refused (a check that silently passed
    could persist what cannot be replayed)."""
    try:
        return _config_unsupported_reason(vllm_config, environ, digest)
    except AttributeError as e:
        return (
            f"this vLLM's configuration lacks a field Foundry's checks read ({e}); "
            "a vLLM version Foundry was not checked against"
        ), False


def _config_unsupported_reason(
    vllm_config: Any, environ: Mapping[str, str], digest: Callable[[str], str]
) -> tuple[str, bool] | None:
    model = vllm_config.model_config
    parallel = vllm_config.parallel_config
    cache = vllm_config.cache_config
    compilation = vllm_config.compilation_config

    if model.enforce_eager:
        return "enforce_eager captures no CUDA graphs", True
    mode = compilation.mode
    if int(mode) != 0:
        return (
            f"torch.compile is on (compilation mode {mode!r}); SAVE and LOAD need the "
            "uncompiled path: pass --compilation-config '{\"mode\": 0}'"
        ), False
    if cache.enable_extensible_kv_cache:
        return (
            "the extensible KV cache remaps memory after capture: pass "
            "--no-enable-extensible-kv-cache"
        ), False
    if model.enable_sleep_mode:
        return "sleep mode uses its own graph memory pool", False
    if vllm_config.use_cumem_cudagraph_pool:
        return "the cuMem CUDA graph pool is not supported", False
    backend = parallel.distributed_executor_backend
    if backend not in (None, "mp", "uni"):
        return f"executor {backend!r} is not supported", False
    # Data parallelism needs no rule of its own. vLLM resets a dense model's DP
    # replicas to data_parallel_size 1 (each is an engine of its own), so
    # data_parallel_size > 1 is an expert-parallel (MoE) world: one engine
    # across every DP rank (``config.engine_ranks``), whose ranks agree over
    # vLLM's world group, which spans all DP ranks of the world
    # (``init_distributed_environment``: world size = world_size_across_dp,
    # except under elastic EP, refused below).
    if parallel.nnodes > 1:
        return "multi-node engines are not supported yet", False
    if parallel.pipeline_parallel_size > 1:
        return (
            "pipeline parallelism is not supported yet (a non-last stage's graphs output "
            "intermediate tensors)"
        ), False
    for name in ("prefill_context_parallel_size", "decode_context_parallel_size"):
        if getattr(parallel, name) > 1:
            return f"context parallelism ({name} > 1) is not supported yet", False
    # Elastic EP rebuilds the EP world and its all-to-all buffers while the
    # engine runs (captured graphs would point at the old ones), and vLLM's
    # world group then no longer spans the DP ranks the agreement needs.
    if parallel.enable_elastic_ep:
        return "elastic expert parallelism is not supported yet", False
    a2a = parallel.all2all_backend
    if parallel.enable_expert_parallel and a2a is not None and a2a not in VALIDATED_ALL2ALL:
        if a2a not in PATCHED_ALL2ALL:
            return (
                f"all2all backend {a2a!r} is not supported yet (supported: "
                f"{', '.join(sorted(VALIDATED_ALL2ALL | PATCHED_ALL2ALL))})"
            ), False
        reason = ep_feature_unsupported_reason(a2a, digest) or fixed_va_window_refusal(a2a, environ)
        if reason is not None:
            return f"all2all backend {a2a!r}: {reason}", False
    if parallel.enable_eplb:
        # EPLB's expert maps and load counters are tensors the model allocates
        # in the region; a rebalance rewrites expert weights and maps in place
        # (same addresses). Only its communicator allocates at process-dependent
        # points: built outside the region (patches.patch_eplb_communicator).
        reason = ep_feature_unsupported_reason("eplb", digest)
        if reason is not None:
            return f"EPLB: {reason}", False
    if parallel.enable_dbo or parallel.ubatch_size > 1:
        return (
            "microbatched (DBO / ubatch) CUDA graphs are not persisted yet: drop "
            "--enable-dbo and --ubatch-size"
        ), False
    offload = vllm_config.offload_config
    if offload is not None and (
        offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0
    ):
        return (
            "weight offloading to CPU (--cpu-offload-gb, prefetch offload) is not "
            "supported: the captured graphs would read weights it moves"
        ), False
    if cache.kv_offloading_size is not None:
        return "KV cache offloading is not supported yet", False
    allocator = allocator_unsupported_reason(environ)
    if allocator is not None:
        return allocator, False
    if compilation.cudagraph_mm_encoder:
        return (
            "multimodal encoder CUDA graphs (cudagraph_mm_encoder) are not persisted yet: "
            "they would be captured natively inside Foundry's region"
        ), False
    if vllm_config.speculative_config is not None:
        # Also covers key_fn-keyed breakable graphs (multi-module MTP).
        return "speculative decoding is not supported yet", False
    if vllm_config.lora_config is not None:
        return "LoRA is not supported yet", False
    transfer = vllm_config.kv_transfer_config
    # In vLLM's native runner, pull NIXL registers the live KV cache at
    # startup and transfers outside graph replay. Layerwise connectors may
    # require Python synchronization that FULL replay would skip.
    if transfer is not None and (
        # Only vLLM's own interface has this field (not 0.34.0's plugin route).
        not getattr(compilation, "cuda_graph_persistence", None)
        or transfer.kv_connector != "NixlConnector"
        or transfer.kv_connector_module_path is not None
        or transfer.kv_role not in ("kv_producer", "kv_consumer")
        or transfer.kv_buffer_device != "cuda"
        or transfer.kv_connector_extra_config.get("transfer_mode", "pull") != "pull"
        or transfer.kv_connector_extra_config.get("bidirectional_kv_xfer", False)
    ):
        return (
            "KV transfer requires native persistence and the built-in NixlConnector "
            "with CUDA buffers and one-way pull for kv_producer or kv_consumer"
        ), False
    return None
