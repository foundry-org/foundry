# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Expert-parallel engines on the Foundry vLLM integration (GPU-free).

EPLB's communicator and the all-to-all backends' buffers: what each needs to
be persisted, and that each stays refused without its mechanism.
"""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
from foundry.integration.vllm import api, config, hooks, patches, support


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(config, "_config", None)
    monkeypatch.setattr(hooks, "_identity", None)
    monkeypatch.setattr(hooks, "_fallback_step", None)
    monkeypatch.setattr(patches, "_EP_PATCHED", set())
    monkeypatch.setattr(hooks, "_uses_nvshmem", False)
    monkeypatch.setattr(hooks, "_ep_buffer_refusal", None)
    monkeypatch.setattr(hooks, "_weights_checked", False)


def _ep_config(**parallel):
    p = dict(
        distributed_executor_backend="mp",
        data_parallel_size=8,
        data_parallel_index=0,
        nnodes=1,
        world_size=1,
        rank=0,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        enable_eplb=False,
        disable_custom_all_reduce=False,
    )
    p.update(parallel)
    ns = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False, enable_sleep_mode=False),
        parallel_config=SimpleNamespace(**p),
        cache_config=SimpleNamespace(
            enable_extensible_kv_cache=False,
            num_gpu_blocks_override=None,
            kv_cache_memory_bytes=None,
        ),
        compilation_config=SimpleNamespace(mode=0),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0), prefetch=SimpleNamespace(offload_group_size=0)
        ),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )
    ns.compile_factors = lambda: {"model": "m", "parallel": {"dp": p["data_parallel_size"]}}
    return ns


def _pinned(target: str) -> str:
    for sources in support.EP_SOURCES.values():
        if target in sources:
            return sources[target]
    raise KeyError(target)


def _refusal(vllm_config, environ=None, digest=_pinned):
    return support.config_unsupported_reason(vllm_config, environ or {}, digest=digest)


# ---------------------------------------------------------------------------
# EPLB
# ---------------------------------------------------------------------------


def test_eplb_is_refused_without_its_communicator_patch():
    # vLLM's own interface installs no interim patch: EPLB stays refused there.
    reason, quiet = _refusal(_ep_config(enable_eplb=True))
    assert "EPLB" in reason and "not installed" in reason and quiet is False


def test_eplb_is_accepted_with_its_patch_and_unchanged_source(monkeypatch):
    monkeypatch.setattr(patches, "_EP_PATCHED", {"eplb"})
    assert _refusal(_ep_config(enable_eplb=True)) is None
    changed = _refusal(_ep_config(enable_eplb=True), digest=lambda t: "0" * 64)
    assert changed is not None and "create_eplb_communicator" in changed[0]


def _fake_eplb_modules(monkeypatch, same=True):
    calls = []

    def create_eplb_communicator(*args, **kwargs):
        calls.append(("create", args, kwargs))
        return "communicator"

    comm = types.ModuleType("vllm.distributed.eplb.eplb_communicator")
    comm.create_eplb_communicator = create_eplb_communicator
    state = types.ModuleType("vllm.distributed.eplb.eplb_state")
    state.create_eplb_communicator = create_eplb_communicator if same else (lambda: None)
    pkg = types.ModuleType("vllm.distributed.eplb")
    pkg.eplb_communicator, pkg.eplb_state = comm, state
    for name, mod in {
        "vllm": types.ModuleType("vllm"),
        "vllm.distributed": types.ModuleType("vllm.distributed"),
        "vllm.distributed.eplb": pkg,
        "vllm.distributed.eplb.eplb_communicator": comm,
        "vllm.distributed.eplb.eplb_state": state,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)
    sys.modules["vllm.distributed"].eplb = pkg
    return state, calls


def test_eplb_communicator_is_built_outside_the_region(monkeypatch):
    state, calls = _fake_eplb_modules(monkeypatch)
    paused = []

    class _Pause:
        def __enter__(self):
            paused.append("stop")

        def __exit__(self, *exc):
            paused.append("resume")

    monkeypatch.setattr(api, "uncaptured_allocations", lambda: _Pause())
    patches.patch_eplb_communicator()
    assert patches.ep_patched("eplb")
    assert state.create_eplb_communicator(1, k=2) == "communicator"
    assert calls == [("create", (1,), {"k": 2})] and paused == ["stop", "resume"]


def test_eplb_patch_stands_aside_when_eplb_state_calls_another_function(monkeypatch):
    _fake_eplb_modules(monkeypatch, same=False)
    patches.patch_eplb_communicator()
    assert not patches.ep_patched("eplb")


# ---------------------------------------------------------------------------
# Region pause (api.uncaptured_allocations, seam c5)
# ---------------------------------------------------------------------------


def test_uncaptured_allocations_pause_the_live_region_and_resume_it(monkeypatch):
    from foundry.integration.vllm import runtime as rt

    ops = []
    monkeypatch.setattr(rt.fops, "stop_allocation_region", lambda: ops.append("stop"))
    monkeypatch.setattr(rt.fops, "resume_allocation_region", lambda: ops.append("resume"))
    monkeypatch.setattr(rt, "_region_live", False)
    with rt.uncaptured_allocations():
        ops.append("alloc")
    assert ops == ["alloc"]  # no region: nothing to pause
    monkeypatch.setattr(rt, "_region_live", True)
    with pytest.raises(RuntimeError), rt.uncaptured_allocations():
        ops.append("alloc")
        raise RuntimeError("third-party init failed")
    assert ops == ["alloc", "stop", "alloc", "resume"]  # resumed after an error too
    rt.stop_region()
    assert not rt.region_live() and ops[-1] == "stop"


def test_api_uncaptured_allocations_is_free_while_inactive(monkeypatch):
    from foundry.integration.vllm import runtime as rt

    monkeypatch.setattr(rt, "_region_live", True)
    monkeypatch.setattr(rt.fops, "stop_allocation_region", lambda: pytest.fail("paused"))
    assert not api.is_active()
    with api.uncaptured_allocations():
        pass
    assert api.INTEGRATION_API_VERSION >= (1, 0)


# ---------------------------------------------------------------------------
# All-to-all: DeepEP low latency
# ---------------------------------------------------------------------------


def _activate(tmp_path, mode):
    path = tmp_path / "foundry.toml"
    path.write_text(f'mode = "{mode}"\nhook_library_path = "/opt/foundry/libcuda_hook.so"\n')
    assert api.activate(mode=None, config_path=str(path))


WINDOWS = {"NIXL_EP_VA_BASE": "0x500000000000", "FI_MNNVL_VA_BASE": "0x510000000000"}


@pytest.mark.parametrize(
    "backend", ["deepep_low_latency", "nixl_ep", "flashinfer_nvlink_one_sided"]
)
def test_patched_all2all_is_accepted_only_with_its_patch(monkeypatch, backend):
    reason, _ = _refusal(_ep_config(all2all_backend=backend), WINDOWS)
    assert backend in reason and "not installed" in reason
    monkeypatch.setattr(patches, "_EP_PATCHED", {backend})
    assert _refusal(_ep_config(all2all_backend=backend), WINDOWS) is None
    reason, _ = _refusal(_ep_config(all2all_backend=backend), WINDOWS, digest=lambda t: "0" * 64)
    assert "differs" in reason


@pytest.mark.parametrize(
    "backend, var",
    [("nixl_ep", "NIXL_EP_VA_BASE"), ("flashinfer_nvlink_one_sided", "FI_MNNVL_VA_BASE")],
)
def test_fixed_va_all2all_needs_a_window_outside_the_region(tmp_path, monkeypatch, backend, var):
    monkeypatch.setattr(patches, "_EP_PATCHED", {backend})
    cfg = _ep_config(all2all_backend=backend)
    reason, _ = _refusal(cfg, {"PATH": "/bin"})
    assert var in reason and "fixed-VA window" in reason
    reason, _ = _refusal(cfg, {var: "somewhere"})
    assert "not an address" in reason
    _activate(tmp_path, "save")  # region at the default 0x600000000000
    reason, _ = _refusal(cfg, {var: "0x600000100000"})
    assert "inside Foundry's region" in reason
    assert _refusal(cfg, {var: "0x500000000000"}) is None


def test_deepep_high_throughput_stays_refused(monkeypatch):
    # Its NVLink buffer is opened on the peers through CUDA IPC (driver-chosen
    # addresses) and no patch moves it: refused even with every patch in.
    monkeypatch.setattr(patches, "_EP_PATCHED", set(support.EP_SOURCES))
    reason, _ = _refusal(_ep_config(all2all_backend="deepep_high_throughput"))
    assert "not supported yet" in reason


def _fake_deepep(monkeypatch, has_fabric=True):
    class Manager:
        def _make_all2all_kwargs(self, *a, **k):
            return {"num_nvl_bytes": 1 << 30, "num_rdma_bytes": 1 << 31}

    a2a = types.ModuleType("vllm.distributed.device_communicators.all2all")
    a2a.DeepEPLLAll2AllManager = Manager

    class Buffer:
        if has_fabric:

            def __init__(self, group, num_nvl_bytes=0, num_rdma_bytes=0, use_fabric=False):
                pass

        else:

            def __init__(self, group, num_nvl_bytes=0, num_rdma_bytes=0):
                pass

    deep_ep = types.ModuleType("deep_ep")
    deep_ep.Buffer = Buffer
    for name in ("vllm", "vllm.distributed", "vllm.distributed.device_communicators"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.distributed.device_communicators.all2all", a2a)
    monkeypatch.setitem(sys.modules, "deep_ep", deep_ep)
    return Manager


@pytest.mark.parametrize("has_fabric", [True, False])
def test_deepep_ll_buffer_is_fabric_memory_without_nvlink_buffer(tmp_path, monkeypatch, has_fabric):
    manager = _fake_deepep(monkeypatch, has_fabric)
    patches.patch_deepep_low_latency()
    assert patches.ep_patched("deepep_low_latency")
    native = manager()._make_all2all_kwargs()
    assert native == {"num_nvl_bytes": 1 << 30, "num_rdma_bytes": 1 << 31}  # inactive
    _activate(tmp_path, "save")
    kw = manager()._make_all2all_kwargs()
    assert kw["num_nvl_bytes"] == 0 and kw["num_rdma_bytes"] == 1 << 31
    assert kw.get("use_fabric") is (True if has_fabric else None)


class _Rt:
    def __init__(self, refusal=None):
        self.refusal = refusal

    def weights_refusal(self, model, declared):
        return self.refusal

    def layout_mismatch(self, step):
        return None

    def record_layout_point(self, step):
        pass

    def leave_graph_extension(self):
        pass


@pytest.mark.parametrize(
    "mode, uses_nvshmem, refusal, binds",
    [
        ("load", True, None, 1),
        ("load", True, "a weight moved", 0),  # every rank falls back: native, nothing to bind
        ("load", False, None, 0),  # no NVSHMEM all-to-all
        ("save", True, None, 0),  # SAVE captures with NVSHMEM as DeepEP set it up
    ],
)
def test_load_binds_nvshmem_after_the_weights(
    tmp_path, monkeypatch, mode, uses_nvshmem, refusal, binds
):
    from foundry import ops as fops

    _activate(tmp_path, mode)
    monkeypatch.setattr(hooks, "_runtime", lambda: _Rt(refusal))
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: ok)
    monkeypatch.setattr(support, "hook_preloaded", lambda: False)
    monkeypatch.setattr(hooks, "_uses_nvshmem", uses_nvshmem)
    bound = []
    monkeypatch.setattr(
        fops, "init_nvshmem_for_loaded_modules", lambda: bound.append(1) or 7, raising=False
    )
    hooks.after_load_model(object())
    assert len(bound) == binds


def test_before_distributed_init_notes_an_nvshmem_all2all(monkeypatch):
    monkeypatch.setattr(patches, "_EP_PATCHED", {"deepep_low_latency"})
    monkeypatch.setattr(support, "source_digest", _pinned)
    cfg = _ep_config(all2all_backend="deepep_low_latency")
    assert _refusal(cfg) is None
    # The flag is set right after the config refusals; the per-rank checks
    # that follow need a GPU, so stop there.
    monkeypatch.setattr(support, "hook_preloaded", lambda: False)
    config._config = config.CUDAGraphExtensionConfig.from_mapping(
        {"mode": "load", "hook_library_path": "/opt/foundry/libcuda_hook.so"}
    )
    monkeypatch.setattr(support, "config_unsupported_reason", lambda c: None)
    with pytest.raises(api.Unsupported) as exc:
        hooks.before_distributed_init(cfg)
    assert exc.value.step == "process" and hooks._uses_nvshmem is True


# ---------------------------------------------------------------------------
# All-to-all: NIXL EP and FlashInfer one-sided (fixed-VA windows)
# ---------------------------------------------------------------------------


def _fake_all2all_module(monkeypatch, **classes):
    for name in ("vllm", "vllm.distributed", "vllm.distributed.device_communicators"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    a2a = types.ModuleType("vllm.distributed.device_communicators.all2all")
    for k, v in classes.items():
        setattr(a2a, k, v)
    monkeypatch.setitem(sys.modules, "vllm.distributed.device_communicators.all2all", a2a)


def _fake_nixl(monkeypatch, rdma_addr):
    class _T:
        def data_ptr(self):
            return rdma_addr

    class Manager:
        _buffer = None

        def _init_buffer(self):
            Manager._buffer = SimpleNamespace(
                buffer=SimpleNamespace(get_local_buffer_tensor=lambda **k: _T())
            )
            return "buffer"

    _fake_all2all_module(monkeypatch, NixlEPAll2AllManager=Manager)
    return Manager


@pytest.mark.parametrize("good", [True, False])
def test_nixl_ep_buffer_outside_its_window_is_a_refusal_at_weights_loaded(
    tmp_path, monkeypatch, good
):
    from foundry.integration.vllm import runtime as rt

    base = 0x500000000000
    monkeypatch.setenv("NIXL_EP_VA_BASE", hex(base))
    manager = _fake_nixl(monkeypatch, base + (2 << 30) if good else 0x7F0000000000)
    paused = []
    monkeypatch.setattr(rt, "_region_live", True)
    monkeypatch.setattr(rt.fops, "stop_allocation_region", lambda: paused.append("stop"))
    monkeypatch.setattr(rt.fops, "resume_allocation_region", lambda: paused.append("resume"))
    patches.patch_nixl_ep()
    _activate(tmp_path, "load")
    assert manager()._init_buffer() == "buffer"
    assert paused == ["stop", "resume"]  # built outside the region
    assert (hooks._ep_buffer_refusal is None) is good
    # The refusal joins the weights_loaded agreement: every rank falls back.
    votes = []
    monkeypatch.setattr(hooks, "_runtime", lambda: _Rt())
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: votes.append(ok) or ok)
    monkeypatch.setattr(support, "hook_preloaded", lambda: False)
    hooks.after_load_model(object())
    assert votes == [good] and api.is_active() is good


def test_an_all2all_buffer_moved_after_the_weight_check_is_an_error(tmp_path, monkeypatch):
    _activate(tmp_path, "load")
    monkeypatch.setattr(hooks, "_weights_checked", True)
    with pytest.raises(RuntimeError, match="workspace"):
        hooks.refuse_ep_buffer("FlashInfer's one-sided workspace is at 0x1, not 0x2")


def _fake_fi(monkeypatch, returned):
    reserves = []

    class MnnvlMemory:
        fabric_page_size = 1 << 29

        @staticmethod
        def get_comm(mapping):
            return SimpleNamespace(Get_size=lambda: 4)

    cuda = SimpleNamespace(
        cuMemAddressReserve=lambda total, page, base, flags: (
            reserves.append((total, page, base)) or returned
        ),
        cuMemAddressFree=lambda ptr, total: reserves.append(("free", total)),
        CUdeviceptr=int,
    )
    mnnvl = types.ModuleType("flashinfer.comm.mnnvl")
    mnnvl.MnnvlMemory, mnnvl.cuda, mnnvl.checkCudaErrors = MnnvlMemory, cuda, lambda r: r
    comm = types.ModuleType("flashinfer.comm")
    comm.mnnvl = mnnvl
    monkeypatch.setitem(sys.modules, "flashinfer", types.ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.comm", comm)
    monkeypatch.setitem(sys.modules, "flashinfer.comm.mnnvl", mnnvl)

    class Manager:
        def initialize(self):
            MnnvlMemory.new_mnnvl_memory_address(None, 3 << 28)
            self.ws = SimpleNamespace(
                data_ptr=lambda: MnnvlMemory.current_start_address, shape=(4,)
            )
            return "ok"

        def get_communication(self):
            return SimpleNamespace(workspace=self.ws)

    _fake_all2all_module(monkeypatch, FlashInferNVLinkOneSidedManager=Manager)
    return Manager, MnnvlMemory, reserves


def test_flashinfer_one_sided_workspace_is_reserved_at_its_window(tmp_path, monkeypatch):
    base = 0x510000000000
    monkeypatch.setenv("FI_MNNVL_VA_BASE", hex(base))
    manager, mem, reserves = _fake_fi(monkeypatch, base)
    patches.patch_fi_one_sided()
    _activate(tmp_path, "save")
    assert manager().initialize() == "ok"
    # 4 ranks x (768 MiB rounded up to 512 MiB fabric pages), at the window exactly.
    assert reserves == [(4 * (1 << 29) * 2, 1 << 29, base)]
    assert mem.current_start_address == base and hooks._ep_buffer_refusal is None


def test_flashinfer_one_sided_reserve_elsewhere_raises_and_frees(tmp_path, monkeypatch):
    base = 0x510000000000
    monkeypatch.setenv("FI_MNNVL_VA_BASE", hex(base))
    manager, _mem, reserves = _fake_fi(monkeypatch, 0x7F0000000000)
    patches.patch_fi_one_sided()
    _activate(tmp_path, "save")
    with pytest.raises(RuntimeError, match="window is taken"):
        manager().initialize()
    assert reserves[-1][0] == "free"


# ---------------------------------------------------------------------------
# Identity: launch details an expert-parallel deployment varies per start
# ---------------------------------------------------------------------------


def _placement_config(path):
    eplb = SimpleNamespace(num_redundant_experts=19, initial_placement=path)
    ns = _ep_config(enable_eplb=True)
    ns.parallel_config.eplb_config = eplb
    ns.compile_factors = lambda: {"eplb": dict(vars(ns.parallel_config.eplb_config))}
    return ns


def test_identity_table_leaves_an_eplb_placement_file_out_of_the_config_digest():
    from foundry.integration.vllm import identity

    ident = config.CUDAGraphExtensionConfig.from_mapping(
        {"identity": {"excluded_fields": ["parallel_config.eplb_config.initial_placement"]}}
    ).identity
    a, b = _placement_config("/run/a/placement.json"), _placement_config("/run/b/placement.json")
    assert identity.vllm_config_digest(a) != identity.vllm_config_digest(b)
    assert identity.vllm_config_digest(a, ident.fields()) == identity.vllm_config_digest(
        b, ident.fields()
    )
    # The field is back afterwards, and other EPLB settings still count.
    assert a.parallel_config.eplb_config.initial_placement == "/run/a/placement.json"
    b.parallel_config.eplb_config.num_redundant_experts = 37
    assert identity.vllm_config_digest(a, ident.fields()) != identity.vllm_config_digest(
        b, ident.fields()
    )


def test_identity_records_its_exclusions_and_compares_them():
    from foundry.integration.vllm import identity

    base = dict(
        config_digest="c" * 64,
        env_digest="e" * 64,
        hardware={},
        software={},
        experimental=[],
        world_size=8,
        api_version=api.INTEGRATION_API_VERSION,
        region={"base_addr": "0x600000000000"},
    )
    plain = identity.compute_identity(**base)
    assert "identity_excluded" not in plain and "external_weights" not in plain
    excl = {"fields": ["parallel_config.eplb_config.initial_placement"]}
    wide = identity.compute_identity(**base, identity_excluded=excl, external_weights=True)
    assert wide["identity_excluded"] == excl and wide["external_weights"] is True
    assert identity.mismatch(plain, plain) is None and identity.mismatch(wide, wide) is None
    assert "identity_excluded differs" in identity.mismatch(plain, wide)
    only_ext = identity.compute_identity(**base, external_weights=True)
    assert "external_weights differs" in identity.mismatch(plain, only_ext)


def test_server_dev_mode_and_declared_env_names_are_left_out_of_the_env_digest():
    from foundry.integration.vllm import identity

    base = {"VLLM_USE_DEEP_GEMM": "1"}
    dev = {**base, "VLLM_SERVER_DEV_MODE": "1"}
    assert identity.vllm_env_digest(base) == identity.vllm_env_digest(dev)
    mine = {**base, "VLLM_MY_LAUNCH_SWITCH": "on"}
    assert identity.vllm_env_digest(base) != identity.vllm_env_digest(mine)
    assert identity.vllm_env_digest(base, ("VLLM_MY_LAUNCH",)) == identity.vllm_env_digest(
        mine, ("VLLM_MY_LAUNCH",)
    )


@pytest.mark.parametrize(
    "data, fragment",
    [
        ({"identity": {"excluded_fields": "x.y"}}, "list of names"),
        ({"identity": {"excluded_fields": ["placement"]}}, "'<config object>.<field>'"),
        ({"identity": {"excluded_env": ["PATH"]}}, "not VLLM_*"),
        ({"identity": {"exclude": []}}, "unknown keys in [identity]"),
        ({"accept_external_weights": "yes"}, "true or false"),
    ],
)
def test_identity_and_external_weights_keys_are_checked(data, fragment):
    with pytest.raises(ValueError) as exc:
        config.CUDAGraphExtensionConfig.from_mapping(data)
    assert fragment in str(exc.value)


def test_identity_exclusions_reach_the_engine_identity(monkeypatch, tmp_path):
    from foundry.integration.vllm import identity

    path = tmp_path / "foundry.toml"
    path.write_text(
        'mode = "save"\nhook_library_path = "/opt/foundry/libcuda_hook.so"\n'
        "accept_external_weights = true\n"
        '[identity]\nexcluded_fields = ["parallel_config.eplb_config.initial_placement"]\n'
        'excluded_env = ["VLLM_MY_LAUNCH_SWITCH"]\n'
    )
    assert api.activate(mode=None, config_path=str(path))
    monkeypatch.setattr(patches, "_EP_PATCHED", {"eplb"})
    monkeypatch.setattr(support, "source_digest", _pinned)
    monkeypatch.setattr(support, "config_unsupported_reason", lambda c: None)
    monkeypatch.setattr(support, "hook_preloaded", lambda: True)
    monkeypatch.setattr(identity, "describe_device", lambda: {})
    monkeypatch.setattr(identity, "software_versions", lambda: {})
    monkeypatch.setattr(config, "save_target_refusal", lambda d: None)
    from foundry.integration.vllm import runtime as rt

    monkeypatch.setattr(rt, "setup_graph_extension", lambda p: None)
    digests = []
    for placement in ("/a.json", "/b.json"):
        monkeypatch.setenv("VLLM_MY_LAUNCH_SWITCH", placement)
        config.get_config().workspace_root = str(tmp_path / "archive")
        hooks.before_distributed_init(_placement_config(placement))
        digests.append(dict(hooks._identity))
    assert digests[0] == digests[1]
    assert digests[0]["identity_excluded"]["env"] == ["VLLM_MY_LAUNCH_SWITCH"]
    assert digests[0]["external_weights"] is True


# ---------------------------------------------------------------------------
# DeepGEMM before the first capture
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("supported", [True, False])
def test_deep_gemm_is_initialized_before_the_first_capture(monkeypatch, supported):
    from foundry.integration.vllm import runtime as rt

    calls = []
    dg = types.ModuleType("vllm.utils.deep_gemm")
    dg.is_deep_gemm_supported = lambda: supported
    dg._lazy_init = lambda: calls.append("init")
    utils = types.ModuleType("vllm.utils")
    utils.deep_gemm = dg
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.utils", utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.deep_gemm", dg)
    rt._eager_deep_gemm_init()
    assert calls == (["init"] if supported else [])
    monkeypatch.delitem(sys.modules, "vllm.utils.deep_gemm")
    monkeypatch.setattr(utils, "deep_gemm", None)
    rt._eager_deep_gemm_init()  # absent: no error


def _fake_unit_scales(monkeypatch, use_mx=True):
    from foundry.integration.vllm import runtime as rt

    dg = types.ModuleType("vllm.utils.deep_gemm")
    dg._unit_mx_scales = {}
    dg._UNIT_UE8M0_X4 = 0x7F7F7F7F
    dg.mqa_logits_use_mx_scales = lambda: use_mx
    utils = types.ModuleType("vllm.utils")
    utils.deep_gemm = dg
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.utils", utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.deep_gemm", dg)
    monkeypatch.setattr(rt.torch.cuda, "current_device", lambda: 0)
    real_full = rt.torch.full
    monkeypatch.setattr(
        rt.torch, "full", lambda size, v, dtype, device: real_full(size, v, dtype=dtype)
    )
    return rt, dg


def _cfg(heads=64, tokens=8192, capture=512):
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_text_config=types.SimpleNamespace(index_n_heads=heads)
            if heads
            else types.SimpleNamespace()
        ),
        scheduler_config=types.SimpleNamespace(max_num_batched_tokens=tokens),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=capture),
    )


def test_dsa_indexer_unit_scales_exist_before_the_first_capture(monkeypatch):
    """SAVE and LOAD create vLLM's unit MX scales before the captures, filled and
    sized for the largest batch, so no capture or eager step creates or grows them."""
    rt, dg = _fake_unit_scales(monkeypatch)
    rt._preallocate_mqa_logits_unit_scales(_cfg())
    (bufs,) = dg._unit_mx_scales.values()
    assert len(bufs) == 1 and bufs[0].numel() == 8192 * 64
    assert bool((bufs[0] == 0x7F7F7F7F).all())
    rt._preallocate_mqa_logits_unit_scales(_cfg())  # already large enough: kept
    assert len(bufs) == 1


@pytest.mark.parametrize("case", ["no_indexer", "not_sm100"])
def test_dsa_indexer_unit_scales_skipped(monkeypatch, case):
    rt, dg = _fake_unit_scales(monkeypatch, use_mx=case != "not_sm100")
    rt._preallocate_mqa_logits_unit_scales(_cfg(heads=None if case == "no_indexer" else 64))
    assert dg._unit_mx_scales == {}


# ---------------------------------------------------------------------------
# Lean LOAD (experimental): what the skipped profile run creates before the KV point
# ---------------------------------------------------------------------------


def test_planned_load_creates_the_profile_run_workspaces_before_the_kv_point(tmp_path, monkeypatch):
    # GPU (W204, Qwen3-30B-A3B-FP8 DP8/EP8): a SAVE that skipped the profile run still made
    # its workspaces (FlashInfer's 394 MiB in the region) before the kv_cache point; a LOAD
    # that skipped them fell 0x18a00000 behind there and started natively. With a memory plan
    # SAVE and LOAD both make them at the same point.
    import json

    path = tmp_path / "foundry.toml"
    path.write_text('mode = "load"\nhook_library_path = "/opt/foundry/libcuda_hook.so"\n')
    assert api.activate(mode=None, config_path=str(path))
    config.get_config().workspace_dir = str(tmp_path)
    (tmp_path / config.KV_CACHE_BUDGET).write_text(
        json.dumps({"available_bytes": 123, "planned": True})
    )
    plan = config.memory_plan(identity=None, kv_budget=123, peak_activation=0, graph_estimate=0)
    (tmp_path / config.MEMORY_PLAN).write_text(json.dumps(plan))
    order = []
    rt = SimpleNamespace(
        prepare_profiling_state=lambda c: order.append(("prepare", c)),
        free_device_memory=lambda: 1 << 40,
        grow_workspaces=lambda sizes: order.append(("workspaces", tuple(sizes))),
        leave_graph_extension=lambda: None,
    )
    monkeypatch.setattr(hooks, "_runtime", lambda: rt)
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: ok)
    monkeypatch.setattr(
        hooks, "_place_kv_cache", lambda archived, measured: order.append(("kv", archived)) or True
    )
    monkeypatch.setattr(hooks, "_identity", None)
    cfg = object()
    monkeypatch.setattr(hooks, "_vllm_config", cfg)
    assert api.replay_kv_budget() == 123
    assert order == [("prepare", cfg), ("workspaces", ()), ("kv", 123)]
