# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""vLLM V2 integration without a GPU: config and activation, the API version,
the source guards, configuration refusals and the archive identity check.
Plain namespaces stand in for vLLM's config; the cases that need vLLM 0.34
itself skip without it.

    pytest tests/unit/test_vllm_integration.py -v
"""

import contextlib
import importlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
from foundry.integration import external_weights
from foundry.integration.vllm import api, config, hooks, identity, support

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

REPO = Path(__file__).resolve().parents[2]
HOOK = "/opt/foundry/libcuda_hook.so"


@pytest.fixture(autouse=True)
def _fresh_config(monkeypatch):
    """Every case starts inactive, with nothing from a previous case."""
    monkeypatch.setattr(config, "_config", None)
    monkeypatch.setattr(hooks, "_identity", None)
    monkeypatch.setattr(hooks, "_fallback_step", None)
    from foundry.integration.vllm import runtime

    monkeypatch.setattr(runtime, "_archive", None)
    monkeypatch.setattr(runtime, "_external_weights", None)
    monkeypatch.setattr(hooks, "_memory_plan", None)
    monkeypatch.setattr(hooks, "_memory_sizing", None)
    monkeypatch.setattr(hooks, "_graph_estimate", 0)
    monkeypatch.setattr(hooks, "_selection", None)
    monkeypatch.setattr(hooks, "_captured_modes", set())
    monkeypatch.setattr(hooks, "_in_capture_scope", False)
    external_weights.clear()
    yield
    external_weights.clear()


def _toml(tmp_path, text: str) -> str:
    path = tmp_path / "foundry.toml"
    path.write_text(text)
    return str(path)


# ---------------------------------------------------------------------------
# Config and activation
# ---------------------------------------------------------------------------


def test_config_defaults_and_overrides():
    cfg = config.CUDAGraphExtensionConfig.from_mapping({"hook_library_path": HOOK})
    assert cfg.mode == config.CUDAGraphExtensionMode.NONE
    cfg = config.CUDAGraphExtensionConfig.from_mapping(
        {"mode": "save", "base_addr": "0x400000000000"}, mode="load"
    )
    assert cfg.mode == config.CUDAGraphExtensionMode.LOAD
    assert cfg.base_addr == 0x400000000000


def test_retired_switches_are_ignored_with_a_warning(tmp_path, caplog):
    """A TOML of an earlier revision keeps working: the profiling and warm-up
    switches are retired (SAVE and LOAD always skip those passes)."""
    text = (
        "[experimental]\nskip_profile_run = true\nskip_cudagraph_memory_profile = true\n"
        "skip_capture_warmup = true\nskip_jit_warmup = false\n"
    )
    with caplog.at_level("WARNING", logger="vllm.foundry.config"):
        cfg = config.CUDAGraphExtensionConfig.from_toml(_toml(tmp_path, text))
    assert not hasattr(cfg, "experimental")
    retired = sorted(r.args[1] for r in caplog.records if "no longer used" in r.getMessage())
    assert retired == [
        "skip_capture_warmup",
        "skip_cudagraph_memory_profile",
        "skip_jit_warmup",
        "skip_profile_run",
    ]


@pytest.mark.parametrize(
    "data",
    [
        {"skip_jit_warmup": True},
        {"experimental": {"skip_everything": True}},
    ],
    ids=["retired-switch-outside-its-table", "unknown-experimental"],
)
def test_unknown_keys_are_an_error(data):
    with pytest.raises(ValueError, match="unknown keys"):
        config.CUDAGraphExtensionConfig.from_mapping(data)


def test_activate_modes(tmp_path):
    path = _toml(tmp_path, f'mode = "none"\nhook_library_path = "{HOOK}"\n')
    assert api.activate(mode=None, config_path=path) is False
    assert not api.is_active()
    assert api.activate(mode="save", config_path=path) is True
    assert api.is_active()
    with pytest.raises(ValueError):
        api.activate(mode="restore", config_path=path)
    with pytest.raises(FileNotFoundError):
        api.activate(mode="load", config_path=str(tmp_path / "missing.toml"))


def test_activate_without_a_toml_uses_the_defaults():
    # vLLM's --cuda-graph-persistence without --cuda-graph-persistence-config.
    assert api.activate(mode="save", config_path=None) is True
    cfg = config.get_config()
    assert cfg.mode == config.CUDAGraphExtensionMode.SAVE
    assert cfg.workspace_root is None  # keyed under VLLM_CACHE_ROOT at distributed init
    assert api.activate(mode=None, config_path=None) is False


def test_child_environment(tmp_path):
    path = _toml(tmp_path, f'mode = "load"\nhook_library_path = "{HOOK}"\nregion_size = "1GB"\n')
    api.activate(mode=None, config_path=path)
    env = api.child_environment({"LD_PRELOAD": f"/other.so:{HOOK}"})
    assert env["LD_PRELOAD"] == f"{HOOK}:/other.so"
    assert env["FOUNDRY_MODE"] == "load"
    assert env["FOUNDRY_EARLY_RESERVE_BASE"] == hex(0x600000000000)
    assert env["FOUNDRY_EARLY_RESERVE_SIZE"] == str(1 << 30)
    assert env["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS" not in env
    # Foundry's memory plan replaces vLLM's startup plan.
    assert env["VLLM_ENABLE_STARTUP_PLAN"] == "0"


def test_configure_subprocess_restores_the_parent(tmp_path, monkeypatch):
    path = _toml(tmp_path, f'mode = "save"\nhook_library_path = "{HOOK}"\n')
    api.activate(mode=None, config_path=path)
    monkeypatch.delenv("FOUNDRY_MODE", raising=False)
    monkeypatch.setenv("LD_PRELOAD", "/other.so")
    with api.configure_subprocess():
        assert os.environ["FOUNDRY_MODE"] == "save"
        assert os.environ["LD_PRELOAD"] == f"{HOOK}:/other.so"
    assert "FOUNDRY_MODE" not in os.environ
    assert os.environ["LD_PRELOAD"] == "/other.so"


def _run(code: str, **env) -> str:
    full_env = {k: v for k, v in os.environ.items() if not k.startswith(("FOUNDRY_", "VLLM_"))}
    full_env.update(env)
    result = subprocess.run(
        [sys.executable, "-c", code], env=full_env, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def test_entry_point_is_inert_without_config():
    # Nothing of foundry (or torch) is imported, nothing in the environment changes.
    out = _run(
        "import os, sys, foundry_vllm_plugin as p\n"
        "before = dict(os.environ)\n"
        "p.register()\n"
        "print(any(m == 'foundry' or m.startswith('foundry.') for m in sys.modules),"
        " 'torch' in sys.modules, dict(os.environ) == before)"
    )
    assert out == "False False True"


def test_plugin_leaves_the_api_server_environment_alone(tmp_path, monkeypatch):
    # A process without the hook (vLLM's API server): the spawn start method,
    # and the engine-core spawn is wrapped; no LD_PRELOAD in its own environment.
    from foundry.integration.vllm import patches, plugin

    monkeypatch.setattr(plugin, "vllm_has_persistence_interface", lambda: False)
    path = _toml(tmp_path, f'mode = "load"\nhook_library_path = "{HOOK}"\n')
    for name in ("LD_PRELOAD", "FOUNDRY_MODE", "VLLM_WORKER_MULTIPROC_METHOD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FOUNDRY_VLLM_CONFIG", path)
    monkeypatch.setenv("FOUNDRY_VLLM_MODE", "save")
    monkeypatch.setattr(support, "hook_preloaded", lambda: False)
    monkeypatch.setattr(support, "spawn_unsupported_reason", lambda: None)
    wrapped = []
    monkeypatch.setattr(patches, "patch_engine_core_spawn", lambda: wrapped.append(1))
    monkeypatch.setattr(patches, "install", lambda: pytest.fail("patches in the API server"))
    plugin.register()
    assert wrapped == [1]
    assert "LD_PRELOAD" not in os.environ and "FOUNDRY_MODE" not in os.environ
    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"
    assert api.is_active()


def test_plugin_falls_back_when_the_spawn_cannot_be_wrapped(tmp_path, monkeypatch):
    from foundry.integration.vllm import patches, plugin

    monkeypatch.setattr(plugin, "vllm_has_persistence_interface", lambda: False)
    path = _toml(tmp_path, f'mode = "save"\nhook_library_path = "{HOOK}"\n')
    monkeypatch.setenv("FOUNDRY_VLLM_CONFIG", path)
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    monkeypatch.setattr(support, "hook_preloaded", lambda: False)
    monkeypatch.setattr(support, "spawn_unsupported_reason", lambda: "vLLM 0.35.0: no")
    monkeypatch.setattr(patches, "patch_engine_core_spawn", lambda: pytest.fail("wrapped"))
    plugin.register()
    assert not api.is_active() and "LD_PRELOAD" not in os.environ


def test_engine_core_spawn_gets_the_hook_environment_only_inside(tmp_path, monkeypatch):
    # A stand-in for vllm.utils.numa_utils: the wrapped context manager gives
    # the engine core (and only it) Foundry's environment around start().
    import contextlib
    import types

    from foundry.integration.vllm import patches

    calls = []

    @contextlib.contextmanager
    def configure_subprocess(vllm_config, local_rank, dp_local_rank=None, process_kind="worker"):
        calls.append(process_kind)
        yield

    numa = types.ModuleType("vllm.utils.numa_utils")
    numa.configure_subprocess = configure_subprocess
    utils = types.ModuleType("vllm.utils")
    utils.numa_utils = numa
    vllm_mod = types.ModuleType("vllm")
    vllm_mod.utils = utils
    for name, mod in (("vllm", vllm_mod), ("vllm.utils", utils), ("vllm.utils.numa_utils", numa)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    api.activate(mode="save", config_path=_toml(tmp_path, f'hook_library_path = "{HOOK}"\n'))
    patches.patch_engine_core_spawn()
    patches.patch_engine_core_spawn()  # idempotent
    with numa.configure_subprocess(None, 0, 0, process_kind="EngineCore"):
        assert os.environ["LD_PRELOAD"] == HOOK and os.environ["FOUNDRY_MODE"] == "save"
    assert "LD_PRELOAD" not in os.environ and "FOUNDRY_MODE" not in os.environ
    with numa.configure_subprocess(None, 0, None, process_kind="worker"):
        assert "LD_PRELOAD" not in os.environ
    assert calls == ["EngineCore", "worker"]


def test_plugin_stands_aside_when_vllm_has_its_own_interface(tmp_path, monkeypatch):
    from foundry.integration.vllm import plugin

    monkeypatch.setattr(plugin, "vllm_has_persistence_interface", lambda: True)
    monkeypatch.setenv("FOUNDRY_VLLM_CONFIG", _toml(tmp_path, 'mode = "save"\n'))
    before = dict(os.environ)
    plugin.register()
    # The flag drives Foundry: the plugin activates nothing and patches nothing.
    assert not api.is_active()
    assert dict(os.environ) == before


def test_the_identity_records_who_runs_the_warmups(monkeypatch):
    from foundry.integration.vllm import plugin

    monkeypatch.setattr(plugin, "vllm_has_persistence_interface", lambda: False)
    assert hooks._warmups() == hooks.WARMUPS == "none"
    # vLLM's own interface has no call site to skip its warm-ups yet.
    monkeypatch.setattr(plugin, "vllm_has_persistence_interface", lambda: True)
    assert hooks._warmups() == hooks.VLLM_WARMUPS == "vllm"


def test_hook_preloaded_reads_the_start_environment(tmp_path):
    environ = tmp_path / "environ"
    environ.write_bytes(b"PATH=/bin\0LD_PRELOAD=/x/libother.so:/opt/foundry/libcuda_hook.so\0")
    assert support.hook_preloaded(str(environ))
    environ.write_bytes(b"PATH=/bin\0LD_PRELOAD=/x/libother.so\0")
    assert not support.hook_preloaded(str(environ))
    environ.write_bytes(b"PATH=/bin\0")
    assert not support.hook_preloaded(str(environ))
    assert not support.hook_preloaded(str(tmp_path / "missing"))


def test_entry_point_is_declared():
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text())
    plugins = pyproject["project"]["entry-points"]["vllm.general_plugins"]
    assert plugins == {"foundry": "foundry_vllm_plugin:register"}
    assert "foundry_vllm_plugin" in pyproject["tool"]["setuptools"]["py-modules"]


# ---------------------------------------------------------------------------
# API version
# ---------------------------------------------------------------------------

API_FUNCTIONS = (
    "activate",
    "is_active",
    "deactivate",
    "child_environment",
    "configure_subprocess",
    "before_distributed_init",
    "after_distributed_init",
    "before_load_model",
    "after_load_model",
    "declare_external_weights",
    "uncaptured_allocations",
    "replay_kv_budget",
    "record_kv_budget",
    "prepare_profile_run",
    "capture_scope",
    "lock_workspace_after_capture",
    "skip_capture_warmup",
    "capture_warmup",
    "replay_graph_memory_estimate",
    "record_graph_memory_estimate",
    "capture_one",
    "capture_one_breakable",
    "log_init_summary",
)


def test_api_version_and_surface():
    major, minor = api.INTEGRATION_API_VERSION
    assert (major, minor) == (1, 4)
    missing = [name for name in API_FUNCTIONS if not callable(getattr(api, name, None))]
    assert not missing
    assert "nccl_all_reduce" in api.EAGER_OPS
    err = api.Unsupported("config", "why", quiet=True)
    assert (err.step, err.reason, err.quiet) == ("config", "why", True)
    assert "unsupported at config: why" in str(err)


def test_inactive_calls_are_no_ops():
    assert api.capture_one(None, lambda: None, pool=None) is None
    assert (
        api.capture_one_breakable(None, None, pool=None, model=None, input_addresses=None) is None
    )
    assert api.replay_kv_budget() is None
    assert api.record_kv_budget(123) == 123
    assert api.lock_workspace_after_capture() is True
    assert api.skip_capture_warmup() is False
    assert api.replay_graph_memory_estimate() is None
    assert api.record_graph_memory_estimate(123) == 123
    ran = []
    api.capture_warmup(lambda: ran.append(1))
    assert ran == [1]
    with api.capture_scope(vllm_config=None, device=None):
        pass


def test_capture_one_persists_only_inside_a_capture_scope(tmp_path):
    # vLLM offers every FULL graph it captures; graph sets outside
    # capture_scope (encoder, drafter, the memory profile) capture natively.
    api.activate(mode="save", config_path=_toml(tmp_path, f'hook_library_path = "{HOOK}"\n'))
    ran = []
    assert api.capture_one(None, lambda: ran.append(1), pool=None) is None
    assert ran == []


# ---------------------------------------------------------------------------
# Source guards
# ---------------------------------------------------------------------------


def _all_pinned():
    return {**support.PATCHED_SOURCES, **support.CAPTURE_HOOK_SOURCES}


def test_guard_accepts_the_pinned_source():
    pinned = _all_pinned()
    assert (
        support.source_unsupported_reason("0.34.0", has_capture_hook=False, digest=pinned.get)
        is None
    )


@pytest.mark.parametrize("version", ["0.35.0", "0.33.2", "1.34.0", "not-a-version"])
def test_guard_refuses_another_series(version):
    reason = support.source_unsupported_reason(
        version, has_capture_hook=False, digest=_all_pinned().get
    )
    assert reason is not None and version in reason


@pytest.mark.parametrize("version", ["0.34.0", "0.34.1", "0.34.2rc1", "0.34.1.dev3+gabc"])
def test_guard_accepts_patch_releases_with_matching_source(version):
    reason = support.source_unsupported_reason(
        version, has_capture_hook=False, digest=_all_pinned().get
    )
    assert reason is None


def test_guard_refuses_a_patch_release_that_changed_a_pinned_source():
    pinned = _all_pinned()
    target = "vllm.v1.worker.workspace:unlock_workspace"

    def digest(name):
        return "1" * 64 if name == target else pinned[name]

    reason = support.source_unsupported_reason("0.34.1", has_capture_hook=False, digest=digest)
    assert reason is not None and "0.34.1" in reason and target in reason


class _BaseState:
    def capture_inner_cudagraphs(self, *args):
        pass


class _PlainState(_BaseState):
    pass


class _InnerGraphState(_BaseState):
    def capture_inner_cudagraphs(self, *args):
        pass


def test_model_states_with_their_own_graphs_are_refused():
    assert support.model_state_unsupported_reason(_PlainState(), base=_BaseState) is None
    reason = support.model_state_unsupported_reason(_InnerGraphState(), base=_BaseState)
    assert reason is not None and "_InnerGraphState" in reason


def test_private_functions_called_directly_are_pinned():
    for target in (
        "vllm.model_executor.layers.fused_allreduce_gemma_rms_norm:_can_use_flashinfer",
        "vllm.v1.attention.backends.flashinfer:_get_trtllm_workspace_buffer",
        "vllm.v1.attention.backends.flashinfer:FlashInferMetadataBuilder._get_workspace_buffer",
        "vllm.v1.worker.workspace:unlock_workspace",
        "vllm.distributed.device_communicators.pynccl_allocator:set_graph_pool_id",
    ):
        assert target in support.PATCHED_SOURCES


def test_spawn_guard():
    pinned = dict(support.SPAWN_SOURCES)
    assert support.spawn_unsupported_reason("0.34.1", digest=pinned.get) is None
    assert "0.35.0" in support.spawn_unsupported_reason("0.35.0", digest=pinned.get)
    target = "vllm.utils.numa_utils:configure_subprocess"
    reason = support.spawn_unsupported_reason(
        "0.34.0", digest=lambda n: "0" * 64 if n == target else pinned[n]
    )
    assert target in reason


def test_guard_refuses_changed_source():
    pinned = _all_pinned()
    target = "vllm.v1.worker.gpu.model_runner:GPUModelRunner.capture_model"

    def digest(name):
        return "0" * 64 if name == target else pinned[name]

    reason = support.source_unsupported_reason("0.34.0", has_capture_hook=False, digest=digest)
    assert reason is not None and target in reason


def test_guard_refuses_removed_source():
    pinned = _all_pinned()
    target = "vllm.compilation.breakable_cudagraph:BreakableCUDAGraphWrapper._capture"

    def digest(name):
        if name == target:
            raise AttributeError(name)
        return pinned[name]

    reason = support.source_unsupported_reason("0.34.0", has_capture_hook=False, digest=digest)
    assert reason is not None and target in reason


def test_guard_skips_the_capture_hook_pins_when_vllm_has_the_hook():
    pinned = dict(support.PATCHED_SOURCES)

    def digest(name):
        return pinned[name]  # KeyError (not caught) if a capture-hook pin is checked

    assert support.source_unsupported_reason("0.34.0", has_capture_hook=True, digest=digest) is None


def test_guard_matches_installed_vllm():
    vllm = pytest.importorskip("vllm")
    if support.version_unsupported_reason(vllm.__version__) is not None:
        pytest.skip(f"vLLM {vllm.__version__} installed")
    assert support.source_unsupported_reason() is None
    assert support.spawn_unsupported_reason() is None


# ---------------------------------------------------------------------------
# Configuration refusals
# ---------------------------------------------------------------------------


def _vllm_config(**changes):
    sections = {
        "model_config": dict(enforce_eager=False, enable_sleep_mode=False, quantization=None),
        "parallel_config": dict(
            distributed_executor_backend="mp",
            data_parallel_size=1,
            nnodes=1,
            all2all_backend="allgather_reducescatter",
            enable_expert_parallel=True,
            enable_eplb=False,
            world_size=2,
            rank=0,
            data_parallel_index=0,
            disable_custom_all_reduce=False,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_elastic_ep=False,
            enable_dbo=False,
            ubatch_size=0,
        ),
        "cache_config": dict(
            enable_extensible_kv_cache=False,
            num_gpu_blocks_override=None,
            kv_cache_memory_bytes=None,
            kv_offloading_size=None,
        ),
        "compilation_config": dict(
            mode=0, cudagraph_mm_encoder=False, use_breakable_cudagraph=False, cudagraph_mode=None
        ),
        "offload_config": dict(
            uva=SimpleNamespace(cpu_offload_gb=0), prefetch=SimpleNamespace(offload_group_size=0)
        ),
    }
    for key, value in changes.items():
        section, field = key.split("__")
        sections[section][field] = value
    ns = SimpleNamespace(**{k: SimpleNamespace(**v) for k, v in sections.items()})
    ns.speculative_config = ns.lora_config = ns.kv_transfer_config = None
    ns.use_cumem_cudagraph_pool = False
    ns.compile_factors = lambda: {"model": "m", "parallel": {"tp": 2}}
    return ns


def test_supported_config_is_accepted():
    assert support.config_unsupported_reason(_vllm_config(), environ={}) is None


@dataclass
class Transfer:
    engine_id: str
    kv_role: str = "kv_consumer"
    kv_connector: str = "NixlConnector"
    kv_buffer_device: str = "cuda"
    kv_connector_module_path: str | None = None
    kv_connector_extra_config: dict = field(default_factory=dict)


def test_native_nixl_digest_keeps_transfer_settings_except_endpoint_id():
    cfg = _vllm_config(compilation_config__cuda_graph_persistence="save")
    ordinary = identity.vllm_config_digest(cfg)
    cfg.kv_transfer_config = Transfer("capture")
    assert support.config_unsupported_reason(cfg, environ={}) is None
    consumer = identity.vllm_config_digest(cfg)
    assert consumer != ordinary
    cfg.compilation_config.cuda_graph_persistence = "load"
    cfg.kv_transfer_config = Transfer("serve")
    assert identity.vllm_config_digest(cfg) == consumer
    assert cfg.kv_transfer_config.engine_id == "serve"
    cfg.kv_transfer_config.kv_role = "kv_producer"
    assert support.config_unsupported_reason(cfg, environ={}) is None
    assert identity.vllm_config_digest(cfg) != consumer
    cfg.kv_transfer_config = Transfer("serve", kv_connector_extra_config={"backends": ["UCX"]})
    assert identity.vllm_config_digest(cfg) != consumer


@pytest.mark.parametrize(
    "mode, options",
    [
        (None, {}),
        ("save", {"kv_connector": "MultiConnector"}),
        ("load", {"kv_connector_module_path": "custom"}),
        ("save", {"kv_buffer_device": "cpu"}),
        ("load", {"kv_role": "kv_both"}),
        ("load", {"kv_connector_extra_config": {"transfer_mode": "push"}}),
        ("save", {"kv_connector_extra_config": {"bidirectional_kv_xfer": True}}),
    ],
)
def test_refuse_unsupported_transfer(mode, options):
    cfg = _vllm_config(compilation_config__cuda_graph_persistence=mode)
    cfg.kv_transfer_config = Transfer("engine", **options)
    reason, quiet = support.config_unsupported_reason(cfg, environ={})
    assert "NixlConnector" in reason and not quiet


@pytest.mark.parametrize(
    "section, field",
    [("parallel_config", "enable_dbo"), ("cache_config", "kv_offloading_size")],
)
def test_a_config_field_this_vllm_lacks_is_a_refusal(section, field):
    """A renamed or dropped field refuses instead of letting the check pass."""
    vllm_config = _vllm_config()
    delattr(getattr(vllm_config, section), field)
    reason, quiet = support.config_unsupported_reason(vllm_config, environ={})
    assert field in reason and quiet is False


def test_a_kv_transfer_on_vllm_0_34_gets_its_own_reason():
    """vLLM 0.34.0 has no compilation_config.cuda_graph_persistence (only vLLM's own
    interface does): a KV transfer there is refused for what it is, not for a missing field."""
    transfer = SimpleNamespace(
        kv_connector="NixlConnector",
        kv_connector_module_path=None,
        kv_role="kv_producer",
        kv_buffer_device="cuda",
        kv_connector_extra_config={},
    )
    vllm_config = _vllm_config()
    vllm_config.kv_transfer_config = transfer
    reason, quiet = support.config_unsupported_reason(vllm_config, environ={})
    assert "KV transfer requires native persistence" in reason and quiet is False


@pytest.mark.parametrize(
    "change, fragment, quiet",
    [
        ({"model_config__enforce_eager": True}, "enforce_eager", True),
        ({"compilation_config__mode": 3}, "torch.compile", False),
        ({"cache_config__enable_extensible_kv_cache": True}, "extensible KV", False),
        ({"parallel_config__all2all_backend": "deepep_low_latency"}, "all2all", False),
        ({"parallel_config__all2all_backend": "deepep_high_throughput"}, "all2all", False),
        ({"parallel_config__all2all_backend": "flashinfer_nvlink_one_sided"}, "all2all", False),
        ({"parallel_config__all2all_backend": "deepep_v2"}, "all2all", False),
        ({"parallel_config__all2all_backend": "mori"}, "all2all", False),
        ({"parallel_config__enable_eplb": True}, "EPLB", False),
        ({"parallel_config__distributed_executor_backend": "ray"}, "executor", False),
        ({"parallel_config__enable_dbo": True}, "DBO", False),
        ({"parallel_config__ubatch_size": 2}, "DBO", False),
        ({"offload_config__uva": SimpleNamespace(cpu_offload_gb=4)}, "offloading", False),
        (
            {"offload_config__prefetch": SimpleNamespace(offload_group_size=2)},
            "offloading",
            False,
        ),
        ({"cache_config__kv_offloading_size": 8.0}, "KV cache offloading", False),
        ({"compilation_config__cudagraph_mm_encoder": True}, "multimodal encoder", False),
        ({"parallel_config__pipeline_parallel_size": 2}, "pipeline parallelism", False),
        ({"parallel_config__prefill_context_parallel_size": 2}, "context parallelism", False),
        ({"parallel_config__decode_context_parallel_size": 2}, "context parallelism", False),
        ({"parallel_config__enable_elastic_ep": True}, "elastic expert parallelism", False),
    ],
)
def test_unsupported_config_is_refused(change, fragment, quiet):
    reason, is_quiet = support.config_unsupported_reason(_vllm_config(**change), environ={})
    assert fragment in reason
    assert is_quiet is quiet


@pytest.mark.parametrize(
    "environ, fragment",
    [
        ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, "expandable_segments"),
        ({"PYTORCH_ALLOC_CONF": "max_split_size_mb:64,expandable_segments:true"}, "expandable"),
        ({"PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"}, "backend:cudaMallocAsync"),
    ],
)
def test_allocator_settings_foundry_cannot_capture_with_are_refused(environ, fragment):
    reason, quiet = support.config_unsupported_reason(_vllm_config(), environ=environ)
    assert fragment in reason and quiet is False
    fine = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False,backend:native"}
    assert support.config_unsupported_reason(_vllm_config(), environ=fine) is None


def test_data_parallel_expert_parallel_world_is_accepted():
    dp = _vllm_config(parallel_config__data_parallel_size=8, parallel_config__world_size=1)
    assert support.config_unsupported_reason(dp, environ={}) is None


def test_all2all_backend_is_irrelevant_without_expert_parallelism():
    dense = _vllm_config(
        parallel_config__all2all_backend="flashinfer_nvlink_one_sided",
        parallel_config__enable_expert_parallel=False,
    )
    assert support.config_unsupported_reason(dense, environ={}) is None


def test_multi_node_engine_is_still_refused():
    reason, quiet = support.config_unsupported_reason(
        _vllm_config(parallel_config__nnodes=2), environ={}
    )
    assert "multi-node" in reason and quiet is False


@pytest.mark.parametrize(
    "dp, dp_index, ws, expected",
    [
        (1, 0, 2, range(0, 2)),  # one engine of TP 2
        (8, 5, 1, range(0, 8)),  # MoE DP 8 (external LB): one engine of 8 ranks
        (4, 1, 2, range(0, 8)),  # MoE DP 4 x TP 2
        (1, 3, 2, range(6, 8)),  # dense DP replica 3 of TP 2: an engine of its own
    ],
)
def test_engine_ranks_span_every_dp_rank_of_an_expert_parallel_world(dp, dp_index, ws, expected):
    parallel = SimpleNamespace(data_parallel_size=dp, data_parallel_index=dp_index, world_size=ws)
    assert config.engine_ranks(parallel) == expected


# ---------------------------------------------------------------------------
# Archive identity: a mismatch means a native start
# ---------------------------------------------------------------------------


def _identity(**changes):
    fields = dict(
        config_digest="c" * 64,
        env_digest="e" * 64,
        hardware={"name": "GPU", "compute_capability": "10.0"},
        software={"vllm": "0.34.0", "foundry-core": "0.1.0"},
        warmups=hooks.WARMUPS,
        world_size=2,
        api_version=api.INTEGRATION_API_VERSION,
        region=config.region_identity(config.CUDAGraphExtensionConfig.from_mapping({})),
    )
    fields.update(changes)
    return identity.compute_identity(**fields)


def _write_archive(root: Path, ranks, ident):
    for rank in ranks:
        rank_dir = root / f"rank_{rank}"
        rank_dir.mkdir(parents=True)
        (rank_dir / config.ARCHIVE).write_text(json.dumps({"identity": ident}))


def test_complete_archive_of_the_same_engine_is_used(tmp_path):
    _write_archive(tmp_path, range(2), _identity())
    assert identity.archive_unusable_reason(tmp_path, range(2), _identity()) is None


@pytest.mark.parametrize(
    "change, fragment",
    [
        ({"software": {"vllm": "0.35.0", "foundry-core": "0.1.0"}}, "software"),
        ({"config_digest": "d" * 64}, "vllm_config_sha256"),
        ({"warmups": "vllm"}, "warmups"),
        ({"api_version": (2, 0)}, "integration_api"),
        (
            {
                "region": config.region_identity(
                    config.CUDAGraphExtensionConfig.from_mapping({"base_addr": 0x500000000000})
                )
            },
            "region",
        ),
    ],
)
def test_identity_mismatch_is_refused(tmp_path, change, fragment):
    _write_archive(tmp_path, range(2), _identity())
    reason = identity.archive_unusable_reason(tmp_path, range(2), _identity(**change))
    assert reason is not None and fragment in reason


def test_unfinished_rank_is_refused(tmp_path):
    _write_archive(tmp_path, [0], _identity())
    reason = identity.archive_unusable_reason(tmp_path, range(2), _identity())
    assert reason is not None and "rank 1" in reason


def test_vllm_env_digest_ignores_runtime_only_variables():
    base = {"VLLM_USE_BREAKABLE_CUDAGRAPH": "1", "PATH": "/bin"}
    noisy = {**base, "VLLM_PORT": "1234", "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "HOME": "/x"}
    assert identity.vllm_env_digest(base) == identity.vllm_env_digest(noisy)
    # Addresses and ports, and the service links Kubernetes adds for a "vllm-router" Service.
    links = {
        **base,
        "VLLM_DP_MASTER_PORT": "29500",
        "VLLM_NIXL_SIDE_CHANNEL_HOST": "10.0.0.1",
        "VLLM_ROUTER_SERVICE_HOST": "10.0.0.2",
        "VLLM_ROUTER_SERVICE_PORT": "8000",
        "VLLM_ROUTER_PORT": "tcp://10.0.0.2:8000",
        "VLLM_ROUTER_PORT_8000_TCP_ADDR": "10.0.0.2",
    }
    assert identity.vllm_env_digest(base) == identity.vllm_env_digest(links)
    changed = {**base, "VLLM_USE_BREAKABLE_CUDAGRAPH": "0"}
    assert identity.vllm_env_digest(base) != identity.vllm_env_digest(changed)


def test_vllm_env_digest_is_the_same_on_every_dp_rank_but_not_every_dp_size():
    base = {"VLLM_DP_SIZE": "8", "VLLM_USE_BREAKABLE_CUDAGRAPH": "1"}
    ranks = [
        {**base, "VLLM_DP_RANK": str(r), "VLLM_DP_RANK_LOCAL": "0", "VLLM_DP_MASTER_IP": "10.0.0.1"}
        for r in range(8)
    ]
    assert len({identity.vllm_env_digest(env) for env in ranks}) == 1
    assert identity.vllm_env_digest(ranks[0]) == identity.vllm_env_digest(base)
    assert identity.vllm_env_digest({**base, "VLLM_DP_SIZE": "7"}) != identity.vllm_env_digest(base)


def _activate_load(tmp_path, monkeypatch, archive_identity):
    root = tmp_path / "archive"
    _write_archive(root, range(2), archive_identity)
    path = _toml(tmp_path, f'mode = "load"\nworkspace_root = "{root}"\n')
    api.activate(mode=None, config_path=path)
    monkeypatch.setattr(support, "hook_preloaded", lambda: True)
    monkeypatch.setattr(identity, "describe_device", lambda: _identity()["hardware"])
    monkeypatch.setattr(identity, "software_versions", lambda: _identity()["software"])
    monkeypatch.setattr(identity, "vllm_config_digest", lambda _cfg: "c" * 64)
    monkeypatch.setattr(identity, "vllm_env_digest", lambda _env: "e" * 64)


def test_auto_saves_then_loads_the_same_default_archive(tmp_path, monkeypatch):
    from foundry.integration.vllm import runtime

    _activate_load(tmp_path, monkeypatch, _identity())
    monkeypatch.setattr(hooks, "_vllm_cache_root", lambda: str(tmp_path / "cache"))
    monkeypatch.setattr(runtime, "_state", None)
    loaded = []
    monkeypatch.setattr(
        runtime,
        "fops",
        SimpleNamespace(
            set_allocation_region=lambda *args: True,
            set_skip_fatbin_processing=lambda enabled: None,
            load_cuda_modules_and_libraries=loaded.append,
        ),
    )
    for rank in range(2):
        api.activate(mode="auto", config_path=None)
        api.before_distributed_init(
            _vllm_config(
                parallel_config__rank=rank, compilation_config__cuda_graph_persistence="auto"
            )
        )
        assert config.get_graph_extension_mode() == config.CUDAGraphExtensionMode.SAVE
    assert not loaded

    root = Path(config.get_workspace_root())
    for rank in range(2):
        path = root / f"rank_{rank}" / config.ARCHIVE
        path.write_text(json.dumps({"identity": hooks._identity}))
    api.activate(mode="auto", config_path=None)
    api.before_distributed_init(_vllm_config(compilation_config__cuda_graph_persistence="auto"))
    assert config.get_graph_extension_mode() == config.CUDAGraphExtensionMode.LOAD
    assert loaded == [str(root / "rank_0")]


@pytest.mark.parametrize("archive", ["partial", "mismatched", "unrelated"])
def test_auto_never_replaces_an_existing_archive(tmp_path, monkeypatch, archive):
    _activate_load(tmp_path, monkeypatch, _identity(world_size=8))
    root = tmp_path / "archive"
    if archive != "mismatched":
        (root / "rank_0" / config.ARCHIVE).unlink()
    if archive == "unrelated":
        (root / "rank_1" / config.ARCHIVE).unlink()
    keep = root / "rank_0" / "keep"
    keep.write_text("untouched")
    api.activate(mode="auto", config_path=str(tmp_path / "foundry.toml"))
    with pytest.raises(api.Unsupported) as exc:
        api.before_distributed_init(_vllm_config(compilation_config__cuda_graph_persistence="auto"))
    assert exc.value.step == "archive"
    # The refusal says how to replace the archive.
    assert f"remove {root} or start once with --cuda-graph-persistence save" in exc.value.reason
    assert keep.read_text() == "untouched"


def test_identity_mismatch_falls_back_natively(tmp_path, monkeypatch):
    archived = _identity(software={"vllm": "0.33.0", "foundry-core": "0.1.0"})
    _activate_load(tmp_path, monkeypatch, archived)
    vllm_config = _vllm_config()
    with pytest.raises(api.Unsupported) as exc:
        api.before_distributed_init(vllm_config)
    assert exc.value.step == "archive" and "software" in exc.value.reason
    # Custom all-reduce is off before the per-rank checks, on every rank alike
    # (after_distributed_init then takes the others to a native start too).
    assert vllm_config.parallel_config.disable_custom_all_reduce is True
    monkeypatch.setattr(support, "hook_preloaded", lambda: False)
    api.deactivate(step=exc.value.step, reason=exc.value.reason)
    assert not api.is_active()
    # Every later call is a no-op: vLLM captures natively.
    api.before_distributed_init(vllm_config)
    assert api.capture_one(None, lambda: None, pool=None) is None


def test_dp_load_needs_every_dp_rank_of_the_world(tmp_path, monkeypatch):
    # External-LB DP 4: each rank is its own process with world_size 1; LOAD
    # checks the SAVE of all four, not only rank_0.
    root = tmp_path / "archive"
    _activate_load(tmp_path, monkeypatch, _identity(world_size=4))
    for r in (2, 3):
        (root / f"rank_{r}").mkdir()
    for r in (2,):
        archive = {"identity": _identity(world_size=4)}
        (root / f"rank_{r}" / config.ARCHIVE).write_text(json.dumps(archive))
    dp = dict(
        parallel_config__data_parallel_size=4,
        parallel_config__world_size=1,
        parallel_config__data_parallel_index=1,
    )
    with pytest.raises(api.Unsupported) as exc:
        api.before_distributed_init(_vllm_config(**dp))
    assert exc.value.step == "archive" and "rank 3" in exc.value.reason
    assert hooks._identity["world_size"] == 4
    archive = {"identity": _identity(world_size=4)}
    (root / "rank_3" / config.ARCHIVE).write_text(json.dumps(archive))
    regions = []
    from foundry.integration.vllm import runtime

    monkeypatch.setattr(runtime, "setup_graph_extension", lambda p: regions.append(p))
    api.before_distributed_init(_vllm_config(**dp))
    assert len(regions) == 1 and api.is_active()


def test_process_without_the_hook_falls_back(tmp_path, monkeypatch):
    _activate_load(tmp_path, monkeypatch, _identity())
    monkeypatch.setattr(support, "hook_preloaded", lambda: False)
    with pytest.raises(api.Unsupported) as exc:
        api.before_distributed_init(_vllm_config())
    assert exc.value.step == "process"


def test_default_archive_is_keyed_by_identity_under_the_vllm_cache(tmp_path, monkeypatch):
    _activate_load(tmp_path, monkeypatch, _identity())
    config.get_config().workspace_root = None
    monkeypatch.setattr(hooks, "_vllm_cache_root", lambda: str(tmp_path / "cache"))
    with pytest.raises(api.Unsupported) as exc:
        api.before_distributed_init(_vllm_config())
    # No archive of this identity yet: native, and nothing under the CWD.
    assert exc.value.step == "archive" and "no finished SAVE" in exc.value.reason
    root = config.get_config().workspace_root
    assert root.startswith(str(tmp_path / "cache" / "foundry" / "archive"))
    assert root == config.default_workspace_root(str(tmp_path / "cache"), hooks._identity)
    other = config.default_workspace_root(
        str(tmp_path / "cache"), {**hooks._identity, "world_size": 8}
    )
    assert other != root


def test_relative_workspace_root_is_relative_to_the_toml(tmp_path, monkeypatch):
    sub = tmp_path / "conf"
    sub.mkdir()
    monkeypatch.chdir(tmp_path)
    path = sub / "foundry.toml"
    path.write_text('mode = "save"\nworkspace_root = "arch"\n')
    cfg = config.CUDAGraphExtensionConfig.from_toml(path)
    assert cfg.workspace_root == str(sub / "arch")
    assert config.CUDAGraphExtensionConfig.from_mapping({}).workspace_root is None


def test_a_rank_directory_without_archive_json_holds_no_archive(tmp_path):
    """An interrupted SAVE leaves graphs but no archive.json: LOAD finds no archive (SAVE
    recreates the directory next time without a check)."""
    rank_dir = tmp_path / "rank_0"
    rank_dir.mkdir()
    (rank_dir / "graph_0_FULL_t8_r8_U_l0_pcN_q1.cugraph").write_bytes(b"")
    reason = identity.archive_unusable_reason(tmp_path, range(1), _identity())
    assert "no finished SAVE" in reason
    (rank_dir / config.ARCHIVE).write_text("{not json")
    assert "cannot be read" in identity.archive_unusable_reason(tmp_path, range(1), _identity())
    (rank_dir / config.ARCHIVE).unlink()
    (rank_dir / "save_complete.json").write_text("{}")  # an earlier integration's SAVE
    assert "older Foundry format" in identity.archive_unusable_reason(
        tmp_path, range(1), _identity()
    )


def test_save_writes_one_archive_file_last_and_load_reads_it(tmp_path, monkeypatch):
    from foundry.integration.vllm import runtime

    monkeypatch.setattr(runtime, "alloc_offset", lambda: 150 * GIB)
    monkeypatch.setattr(
        runtime.fops, "get_live_region_ranges", lambda: [[GIB, 2 * GIB]], raising=False
    )
    monkeypatch.setattr(runtime, "_points", {"kv_cache": 110 * GIB})
    monkeypatch.setattr(runtime, "_archive", None)
    runtime.record_kv_budget({"available_bytes": 40 * GIB})
    assert runtime.write_archive(str(tmp_path), {"engine": "e1"}, 12.3456) == 150 * GIB
    assert sorted(p.name for p in tmp_path.iterdir()) == [config.ARCHIVE]  # no temporary left
    _activate_mode(tmp_path, "load")
    assert runtime.archived()["identity"] == {"engine": "e1"}
    assert runtime.archived()["kv_budget"] == {"available_bytes": 40 * GIB}
    assert runtime.archived_layout() == {
        "final_alloc_offset": 150 * GIB,
        "live_ranges": [[GIB, 2 * GIB]],
        "points": {"kv_cache": 110 * GIB},
    }
    assert "save_seconds" not in runtime.archived()  # two SAVEs write the same content


def test_unreadable_archive_locations_are_refusals_not_errors(tmp_path, monkeypatch):
    ident = _identity()

    def denied(*_a, **_k):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "read_text", denied)
    assert "cannot be read" in identity.archive_unusable_reason(tmp_path, range(1), ident)


def _activate_ranks(tmp_path, monkeypatch, n):
    """n simulated ranks of one engine: per-rank config singletons, and an
    agreement that takes the MIN over all of them."""
    path = _toml(tmp_path, f'mode = "load"\nhook_library_path = "{HOOK}"\n')
    cfgs = []
    for _ in range(n):
        api.activate(mode=None, config_path=path)
        cfgs.append(config.get_config())
    return cfgs


def test_one_rank_refusing_takes_every_rank_to_a_native_start(tmp_path, monkeypatch):
    # The hang case: rank 1 refused before distributed init, ranks 0 and 2 did
    # not. Every rank calls after_distributed_init (the one collective), so all
    # three fall back there and none reaches a later Foundry collective alone.
    cfgs = _activate_ranks(tmp_path, monkeypatch, 3)
    monkeypatch.setattr(support, "hook_preloaded", lambda: False)
    cfgs[1].mode = config.CUDAGraphExtensionMode.NONE  # rank 1 fell back
    votes = [c.mode != config.CUDAGraphExtensionMode.NONE for c in cfgs]
    calls = []

    def agree(ok):
        calls.append(ok)
        return all(votes)

    monkeypatch.setattr(hooks, "_all_ranks_agree", agree)
    skipped = []
    monkeypatch.setattr(
        hooks,
        "_runtime",
        lambda: SimpleNamespace(skip_to_scratch_boundary=lambda: skipped.append(1)),
    )
    for cfg in cfgs:
        monkeypatch.setattr(config, "_config", cfg)
        api.after_distributed_init()
    assert calls == [True, False, True]  # every rank joined the agreement
    assert all(c.mode == config.CUDAGraphExtensionMode.NONE for c in cfgs)
    assert skipped == []


def test_all_ranks_active_continue_after_the_agreement(tmp_path, monkeypatch):
    cfgs = _activate_ranks(tmp_path, monkeypatch, 2)
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: ok)
    skipped = []
    monkeypatch.setattr(
        hooks,
        "_runtime",
        lambda: SimpleNamespace(skip_to_scratch_boundary=lambda: skipped.append(1)),
    )
    for cfg in cfgs:
        monkeypatch.setattr(config, "_config", cfg)
        api.after_distributed_init()
    assert skipped == [1, 1] and all(c.mode == config.CUDAGraphExtensionMode.LOAD for c in cfgs)


@pytest.mark.parametrize("mode", ["save", "load"])
def test_auto_falls_back_if_ranks_select_different_modes(monkeypatch, mode):
    api.activate(mode="auto", config_path=None)
    config.get_config().mode = config.CUDAGraphExtensionMode(mode)
    monkeypatch.setattr(support, "hook_preloaded", lambda: False)
    # Both active, but neither all loading nor all saving.
    votes = iter([True, False, False])
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: next(votes))
    api.after_distributed_init()
    assert not api.is_active()
    assert hooks._fallback_step == "distributed init"


def test_a_configuration_refusal_joins_no_collective(tmp_path, monkeypatch):
    # A multi-node engine: the head node's ranks refuse at config; the other
    # node's workers never load Foundry's patches and so never join a
    # collective. The head's ranks must not wait in one.
    cfgs = _activate_ranks(tmp_path, monkeypatch, 2)
    monkeypatch.setattr(support, "hook_preloaded", lambda: False)
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: pytest.fail("collective"))
    multi_node = _vllm_config(parallel_config__nnodes=2)
    for cfg in cfgs:
        monkeypatch.setattr(config, "_config", cfg)
        monkeypatch.setattr(hooks, "_fallback_step", None)
        with pytest.raises(api.Unsupported) as exc:
            api.before_distributed_init(multi_node)
        api.deactivate(step=exc.value.step, reason=exc.value.reason)
        api.after_distributed_init()
        assert cfg.mode == config.CUDAGraphExtensionMode.NONE


def test_agreement_is_skipped_without_foundry(monkeypatch):
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: pytest.fail("collective"))
    api.after_distributed_init()


# ---------------------------------------------------------------------------
# Memory layout: premap steps, KV placement, native fallback
# ---------------------------------------------------------------------------

GIB = 1 << 30
# Stands in for the loaded model; _FakeRuntime.weights gives its storages.
MODEL = SimpleNamespace(named_modules=lambda: [])
# SAVE's layout of one rank: weights in [1, 101) GiB, a buffer vLLM's
# profiling kept in [102, 103), the KV cache in [110, 150), graph memory in
# [150, 152). Profiling activations in [103, 110) were freed before the end.
LAYOUT = {
    "final_alloc_offset": 152 * GIB,
    "live_ranges": [
        [1 * GIB, 60 * GIB],
        [61 * GIB, 40 * GIB],
        [102 * GIB, 1 * GIB],
        [110 * GIB, 40 * GIB],
        [150 * GIB, 2 * GIB],
    ],
    "points": {
        "load_model": 1 * GIB,
        "weights_loaded": 101 * GIB,
        "kv_cache": 110 * GIB,
        "capture": 150 * GIB,
    },
}


def test_premap_steps_split_weights_from_kv_and_graph_memory():
    ranges, end, nbytes = config.premap_ranges(LAYOUT, "weights", 1 * GIB)
    assert ranges == [(1 * GIB, 60 * GIB), (61 * GIB, 40 * GIB)]
    assert (end, nbytes) == (101 * GIB, 100 * GIB)
    ranges, end, nbytes = config.premap_ranges(LAYOUT, "kv_cache", 110 * GIB)
    assert ranges == [(110 * GIB, 40 * GIB), (150 * GIB, 2 * GIB)]
    assert (end, nbytes) == (152 * GIB, 42 * GIB)
    # What profiling keeps or frees is mapped by neither step: LOAD allocates
    # it as SAVE did.
    mapped = config.premap_ranges(LAYOUT, "weights", 1 * GIB)[0]
    mapped += config.premap_ranges(LAYOUT, "kv_cache", 110 * GIB)[0]
    assert (102 * GIB, 1 * GIB) not in mapped


def test_layout_mismatch():
    assert config.layout_mismatch(LAYOUT, "kv_cache", 110 * GIB) is None
    assert "differ from SAVE" in config.layout_mismatch(LAYOUT, "kv_cache", 111 * GIB)
    assert "older integration" in config.layout_mismatch({"points": {}}, "kv_cache", 0)


@pytest.mark.parametrize(
    "archived, measured, premap, free, fragment",
    [
        (40 * GIB, 40 * GIB, 42 * GIB, 60 * GIB, None),
        (40 * GIB, 40 * GIB - GIB // 4, 42 * GIB, 60 * GIB, None),  # within 1 %
        (150 * GIB, 149 * GIB + GIB // 2, 152 * GIB, 160 * GIB, None),  # within 1 GiB
        (150 * GIB, 148 * GIB + GIB // 2, 152 * GIB, 160 * GIB, "exceeds what this start"),
        (40 * GIB, 39 * GIB, 42 * GIB, 60 * GIB, "exceeds what this start"),
        (40 * GIB, 40 * GIB, 42 * GIB, 41 * GIB, "exceed the free device memory"),
        (40 * GIB, None, 42 * GIB, 60 * GIB, None),  # memory plan: no profiling, no measurement
        (40 * GIB, None, 42 * GIB, 41 * GIB, "exceed the free device memory"),
    ],
)
def test_kv_placement_refusal(archived, measured, premap, free, fragment):
    reason = config.kv_placement_refusal(
        archived_budget=archived, measured_budget=measured, premap_bytes=premap, free_bytes=free
    )
    if fragment is None:
        assert reason is None
    else:
        assert fragment in reason


def _engine_config(**layers):
    """What ``selection.select`` reads of vLLM's configuration."""
    return SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        compilation_config=SimpleNamespace(static_forward_context=layers, static_all_moe_layers=[]),
    )


class _FakeRuntime:
    """``runtime``'s layout functions over a settable cursor, without a GPU."""

    def __init__(self, layout=None, cursor=0, free=1 << 50):
        self.layout, self.cursor, self.free = layout, cursor, free
        self.points: dict[str, int] = {}
        self.mapped: list[tuple[str, int, int]] = []
        # Storages of MODEL as (address, bytes); inside the default region.
        self.weights = [(0x600000000000 + 2 * GIB, GIB)]
        self.weights_seen: list[object] = []
        self.released = 0
        self.prepared: list[tuple[str, int]] = []

    def alloc_offset(self):
        return self.cursor

    def record_layout_point(self, point):
        self.points[point] = self.cursor

    def archived_layout(self):
        return self.layout

    def record_kv_budget(self, budget):
        self.kv_budget = budget

    def archived(self):
        return {"layout": self.layout, "kv_budget": self.kv_budget}

    def layout_mismatch(self, point):
        return config.layout_mismatch(self.layout, point, self.cursor)

    def premap_plan(self, step):
        return config.premap_ranges(self.layout, step, self.cursor)

    def weights_refusal(self, model, declared=()):
        # The real check over this rank's storages (named t0, t1, ...).
        from foundry.integration.vllm import runtime

        self.weights_seen.append(model)
        self.declared_seen = list(declared)
        named = [(f"t{i}", ptr, nbytes) for i, (ptr, nbytes) in enumerate(self.weights)]
        return runtime.check_weights(named, declared)

    def premap(self, step, ranges, end, nbytes):
        self.mapped.append((step, end, nbytes))

    def free_device_memory(self):
        return self.free

    def prepare_capture_stream(self):
        # The capture stream's cuBLAS workspace: before any warm-up's window.
        self.prepared.append(("capture stream", self.cursor))
        self.cursor += 32 << 20

    # The prepare step (``prepare``'s functions the hooks call).
    SIZING, CAPTURE = "sizing", "capture"

    @staticmethod
    def Context(selection, vllm_config, **objects):
        return SimpleNamespace(selection=selection, vllm_config=vllm_config, **objects)

    def prepare(self, point, ctx):
        self.prepared.append(("profile run" if point == "sizing" else point, self.cursor))

    def prepared_buffers(self):
        return {"FlashInfer attention workspace": 394 << 20}

    def release_cached_memory(self):
        self.released += 1

    def workspace_sizes(self):
        return [32 << 20]

    def grow_workspaces(self, sizes):
        self.prepared.append(("workspaces", tuple(sizes)))


@pytest.fixture
def fake_rt(monkeypatch):
    """A fake runtime, one rank agreeing with itself, and no graph builds."""
    import foundry.integration.vllm as vllm_pkg

    rt = _FakeRuntime()
    builds = []
    monkeypatch.setattr(hooks, "_runtime", lambda: rt)
    prep = SimpleNamespace(
        SIZING=rt.SIZING,
        CAPTURE=rt.CAPTURE,
        Context=rt.Context,
        prepare=rt.prepare,
        prepared=rt.prepared_buffers,
        prepare_capture_stream=rt.prepare_capture_stream,
    )
    monkeypatch.setattr(hooks, "_prepare", lambda: prep)
    monkeypatch.setattr(hooks, "_vllm_config", _engine_config())
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: ok)
    # deactivate() leaves the region only in a process with the hook.
    monkeypatch.setattr(support, "hook_preloaded", lambda: False)
    graph_ops = SimpleNamespace(start_graph_builds=lambda: builds.append(1))
    monkeypatch.setattr(vllm_pkg, "graph_ops", graph_ops, raising=False)
    monkeypatch.setitem(sys.modules, "foundry.integration.vllm.graph_ops", graph_ops)
    rt.builds = builds
    return rt


def _activate_mode(tmp_path, mode, toml=""):
    api.activate(mode=mode, config_path=_toml(tmp_path, toml))
    config.get_config().workspace_dir = str(tmp_path)


def _load_at(tmp_path, rt, budget=40 * GIB, toml=""):
    from foundry.integration.vllm import runtime

    rt.kv_budget = {"available_bytes": budget}
    if runtime._archive is None:  # SAVE's archive.json: no external weights
        runtime._archive = {"external_weights": None}
    _activate_mode(tmp_path, "load", toml)
    rt.layout = LAYOUT


def test_save_records_the_layout_points_and_the_kv_budget(tmp_path, fake_rt):
    _activate_mode(tmp_path, "save")
    for point, cursor in (("load_model", 1), ("weights_loaded", 101)):
        fake_rt.cursor = cursor * GIB
        if point == "load_model":
            api.before_load_model()
        else:
            api.after_load_model(MODEL)
    # A caller without the replay_kv_budget call site (vLLM's own interface):
    # vLLM profiles and SAVE records the budget it measured.
    fake_rt.cursor = 110 * GIB
    assert api.record_kv_budget(40 * GIB) == 40 * GIB
    assert fake_rt.points == {k: v for k, v in LAYOUT["points"].items() if k != "capture"}
    assert fake_rt.kv_budget == {"available_bytes": 40 * GIB, "planned": False}
    assert fake_rt.mapped == [] and fake_rt.builds == [] and hooks._memory_sizing == "profiled"


# ---------------------------------------------------------------------------
# Memory plan: SAVE and LOAD size memory alike, without vLLM's profiling
# ---------------------------------------------------------------------------

IDENT = {"engine": "e1", "api_version": (1, 2)}
PLAN = config.memory_plan(
    identity=IDENT,
    kv_budget=40 * GIB,
    peak_activation=6 * GIB,
    graph_estimate=2 * GIB,
    workspace_bytes=[32 << 20],
)


@pytest.fixture
def planned(monkeypatch):
    """The engine identity, and a VllmConfig for the profile run's workspaces."""
    monkeypatch.setattr(hooks, "_identity", IDENT)
    vllm_cfg = SimpleNamespace(name="vllm config")
    monkeypatch.setattr(hooks, "_vllm_config", vllm_cfg)
    return vllm_cfg


def test_save_without_a_plan_records_one_and_starts_natively(tmp_path, fake_rt, planned):
    _activate_mode(tmp_path, "save")
    fake_rt.cursor = 110 * GIB
    # No plan: vLLM profiles (the profile run, then the graph-memory estimate).
    assert api.replay_kv_budget() is None
    assert api.replay_graph_memory_estimate() is None
    assert api.record_graph_memory_estimate(2 * GIB) == 2 * GIB
    assert api.record_kv_budget(40 * GIB, peak_activation=6 * GIB) == 40 * GIB
    plan = json.loads((tmp_path / hooks.MEMORY_PLAN).read_text())
    assert plan.pop("buffers") == fake_rt.prepared_buffers()  # for the reader
    assert plan == {k: v for k, v in json.loads(json.dumps(PLAN)).items() if k != "buffers"}
    # The recording start captures natively: no budget, no kv_cache point.
    assert not api.is_active() and hooks._fallback_step == "memory plan"
    assert getattr(fake_rt, "kv_budget", None) is None and fake_rt.points == {}


def test_save_and_load_with_a_plan_take_the_same_path(tmp_path, fake_rt, planned):
    """No profile run and no estimate on either side: the profile run's
    workspaces and vLLM's shared workspace at the profiled size, at the same
    cursor, the plan's budget, the KV cache at SAVE's layout point."""
    _activate_mode(tmp_path, "save")
    # As before_distributed_init read it back from the rank directory.
    hooks._memory_plan = json.loads(json.dumps(PLAN))
    fake_rt.cursor = 110 * GIB
    assert api.replay_kv_budget() == 40 * GIB
    assert fake_rt.prepared == [("profile run", 110 * GIB), ("workspaces", (32 << 20,))]
    assert fake_rt.points == {"kv_cache": 110 * GIB}
    assert fake_rt.kv_budget == {"available_bytes": 40 * GIB, "planned": True}
    assert api.is_active() and hooks._memory_sizing == "plan"

    (tmp_path / hooks.MEMORY_PLAN).write_text(json.dumps(PLAN))
    hooks._memory_plan = None
    fake_rt.prepared.clear()
    _activate_mode(tmp_path, "load")
    fake_rt.layout = LAYOUT
    assert api.replay_kv_budget() == 40 * GIB
    assert fake_rt.prepared == [("profile run", 110 * GIB), ("workspaces", (32 << 20,))]
    assert fake_rt.mapped == [("kv_cache", 152 * GIB, 42 * GIB)] and fake_rt.builds == [1]
    assert api.is_active() and hooks._memory_sizing == "plan"


def test_load_of_an_archive_saved_without_a_plan_profiles_as_its_save(tmp_path, fake_rt, planned):
    _load_at(tmp_path, fake_rt)
    (tmp_path / hooks.MEMORY_PLAN).write_text(json.dumps(PLAN))  # ignored: SAVE profiled
    fake_rt.cursor = 110 * GIB
    assert api.replay_kv_budget() is None and hooks._memory_sizing == "profiled"
    assert fake_rt.prepared == [] and fake_rt.mapped == []


@pytest.mark.parametrize(
    "mode, sizing, locked",
    [
        ("save", None, True),
        ("load", "plan", True),
        ("load", "profiled", True),
        ("load", None, False),
    ],
)
def test_load_keeps_the_workspace_locked_once_it_sized_memory(
    tmp_path, fake_rt, mode, sizing, locked
):
    """Restored graphs read vLLM's workspace and MoE scratch at SAVE's addresses:
    a LOAD that sized memory as its SAVE did keeps them locked, so a size the
    plan missed fails loudly instead of moving them under the graphs."""
    _activate_mode(tmp_path, mode)
    hooks._memory_sizing = sizing
    assert api.lock_workspace_after_capture() is locked


def test_grow_workspaces_resizes_vllm_slots_like_vllm(monkeypatch):
    """runtime.grow_workspaces: each slot smaller than the plan's is dropped and
    reallocated at the plan's size; larger or equal slots are kept."""
    import torch
    from foundry.integration.vllm import runtime

    class Manager:  # vLLM 0.34's WorkspaceManager fields grow_workspaces uses
        _device = torch.device("cpu")
        _alloc_context = staticmethod(contextlib.nullcontext)

        def __init__(self):
            self._current_workspaces = [torch.empty(8, dtype=torch.uint8), None]
            self._retained = [("k", 0), None]

        @staticmethod
        def _workspace_size_bytes(w):
            return 0 if w is None else w.numel() * w.element_size()

    manager = Manager()
    monkeypatch.setattr(runtime, "_workspace_manager", lambda: manager)
    monkeypatch.setattr(runtime.torch.accelerator, "empty_cache", lambda: None)
    assert runtime.workspace_sizes() == [8, 0]
    keep = manager._current_workspaces[0]
    runtime.grow_workspaces([4, 32])
    assert manager._current_workspaces[0] is keep and runtime.workspace_sizes() == [8, 32]
    runtime.grow_workspaces([16])
    assert runtime.workspace_sizes() == [16, 32] and manager._retained[0] is None
    monkeypatch.setattr(runtime, "_workspace_manager", lambda: None)
    assert runtime.workspace_sizes() == []
    runtime.grow_workspaces([64])  # no manager: nothing to do


def test_plan_checks_the_kv_cache_vllm_allocates_not_its_budget():
    """GPU (W209, GLM-5.2 DP8/EP8, GMS read-only weights, --num-gpu-blocks-override 2048):
    vLLM's budget (103.62 GiB, which leaves out the mapped weights) exceeded the free
    memory (85.46 GiB), but the KV cache it allocated was 5.8 GiB. Checked against the
    budget, every SAVE re-recorded and none archived."""
    gib = lambda x: int(x * GIB)  # noqa: E731
    plan = config.memory_plan(
        identity=IDENT,
        kv_budget=gib(103.62),
        peak_activation=gib(3),
        graph_estimate=gib(1),
        workspace_bytes=[gib(0.4)],
        kv_cache_bytes=gib(5.8),
    )
    assert config.memory_plan_refusal(plan, IDENT, gib(85.46)) is None
    assert "exceed" in config.memory_plan_refusal(plan, IDENT, gib(9))
    # A plan without the field (no override): the budget counts.
    old = {k: v for k, v in plan.items() if k != "kv_cache_bytes"}
    assert "exceed" in config.memory_plan_refusal(old, IDENT, gib(85.46))


def test_kv_cache_bytes_with_a_block_override():
    from foundry.integration.vllm import patches

    def worker(override, pages=(1000, 3000), fail=False):
        def spec():
            if fail:
                raise RuntimeError("no spec")
            return {f"l{i}": SimpleNamespace(page_size_bytes=p) for i, p in enumerate(pages)}

        return SimpleNamespace(
            cache_config=SimpleNamespace(num_gpu_blocks_override=override),
            model_runner=SimpleNamespace(get_kv_cache_spec=spec),
        )

    assert patches._kv_cache_bytes(worker(None), 10**9) is None  # the budget counts
    assert patches._kv_cache_bytes(worker(2048), 10**9) == 2048 * 4000
    assert patches._kv_cache_bytes(worker(10**6), 10**9) == 10**9  # never above the budget
    assert patches._kv_cache_bytes(worker(2048, fail=True), 10**9) is None
    assert patches._kv_cache_bytes(worker(2048, pages=()), 10**9) is None


@pytest.mark.parametrize(
    "plan, free, fragment",
    [
        (None, 100 * GIB, "no memory plan"),
        (dict(PLAN, schema=0), 100 * GIB, "schema"),
        (dict(PLAN, identity={"engine": "e2"}), 100 * GIB, "another engine"),
        (PLAN, 46 * GIB, "exceed the free device memory"),  # + the 32 MiB workspace
        (json.loads(json.dumps(PLAN)), 46 * GIB + (32 << 20), None),  # read back: lists
    ],
    ids=["none", "schema", "identity", "free-memory", "usable"],
)
def test_memory_plan_refusal(plan, free, fragment):
    reason = config.memory_plan_refusal(plan, IDENT, free)
    assert reason is None if fragment is None else fragment in reason


def test_a_rank_without_a_usable_plan_takes_every_rank_along(
    tmp_path, fake_rt, planned, monkeypatch
):
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: False)
    _activate_mode(tmp_path, "save")
    hooks._memory_plan = PLAN
    # SAVE: every rank records (and none sizes from its own plan).
    assert api.replay_kv_budget() is None and hooks._memory_sizing == "recording"
    assert fake_rt.prepared == [] and fake_rt.points == {}
    # LOAD: SAVE's KV cache needs the plan's sizes on every rank: native start.
    fake_rt.kv_budget = {"available_bytes": 40 * GIB, "planned": True}
    (tmp_path / hooks.MEMORY_PLAN).write_text(json.dumps(PLAN))
    _activate_mode(tmp_path, "load")
    assert api.replay_kv_budget() is None
    assert not api.is_active() and hooks._fallback_step == "kv_cache"
    assert fake_rt.mapped == []


@pytest.mark.parametrize("same_engine", [True, False])
def test_save_keeps_the_plan_of_its_engine_when_it_replaces_the_rank_directory(
    tmp_path, monkeypatch, same_engine
):
    _activate_load(tmp_path, monkeypatch, _identity())  # an earlier SAVE's rank directories
    rank_dir = tmp_path / "archive" / "rank_0"
    config.get_config().mode = config.CUDAGraphExtensionMode.SAVE
    from foundry.integration.vllm import runtime

    def setup(parallel):  # what setup_graph_extension does to the directory
        import shutil

        shutil.rmtree(rank_dir)
        rank_dir.mkdir()
        config.get_config().workspace_dir = str(rank_dir)

    monkeypatch.setattr(runtime, "setup_graph_extension", setup)
    ident = _identity() if same_engine else _identity(world_size=8)
    plan = config.memory_plan(
        identity=ident, kv_budget=40 * GIB, peak_activation=0, graph_estimate=0
    )
    (rank_dir / config.MEMORY_PLAN).write_text(json.dumps(plan))
    api.before_distributed_init(_vllm_config())
    assert (rank_dir / config.MEMORY_PLAN).exists() == same_engine
    assert (hooks._memory_plan is not None) == same_engine


def test_save_falls_back_when_the_model_state_captures_its_own_graphs(
    tmp_path, fake_rt, monkeypatch
):
    _activate_mode(tmp_path, "save")
    monkeypatch.setattr(
        support,
        "model_state_unsupported_reason",
        lambda state: "captures CUDA graphs of its own" if state == "inner" else None,
    )
    with api.capture_scope(vllm_config=None, device=None, model_state="inner"):
        pass
    assert config.get_config().mode == config.CUDAGraphExtensionMode.NONE
    assert fake_rt.points == {}


@pytest.mark.parametrize(
    "kernel", [None, "ncclDevKernel_AllGather_RING_LL", "ncclDevKernel_ReduceScatter_Sum_bf16"]
)
def test_save_writes_no_archive_when_a_graph_captured_an_nccl_kernel(
    tmp_path, fake_rt, monkeypatch, caplog, kernel
):
    pytest.importorskip("vllm")
    # fake_rt replaced graph_ops; this test scans with the real one.
    monkeypatch.delitem(sys.modules, "foundry.integration.vllm.graph_ops")
    import foundry.integration.vllm as vllm_pkg
    from foundry import ops as fops
    from foundry.integration.vllm import breakable_ops

    graph_ops = importlib.import_module("foundry.integration.vllm.graph_ops")
    _activate_mode(tmp_path, "save")
    written, votes = [], []
    hooks._prepare().missed = lambda: None
    fake_rt.write_archive = lambda *args: written.append(args)
    fake_rt.stop_region = lambda: None
    monkeypatch.setattr(hooks, "_runtime", lambda: fake_rt)
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: votes.append(ok) or ok)
    monkeypatch.setattr(vllm_pkg, "graph_ops", graph_ops, raising=False)
    monkeypatch.setattr(graph_ops, "save_graph_manifest", lambda workspace: None)
    monkeypatch.setattr(graph_ops, "pack_fatbins", lambda workspace: None)
    monkeypatch.setattr(breakable_ops, "_leftovers", [])
    monkeypatch.setattr(fops, "stop_allocation_region", lambda: None)

    def graph(name):
        return json.dumps({"nodes": [{"params": {"function_name": name}}]})

    with caplog.at_level("WARNING"), api.capture_scope(vllm_config=None, device=None):
        (tmp_path / "graph_0_FULL_t8.json").write_text(graph("_Z6kernelPf"))
        (tmp_path / "graph_1_PIECEWISE_t8.json").write_text(graph(kernel or "_Z6kernelPf"))
    assert votes == [kernel is None] and len(written) == (kernel is None)
    if kernel is not None:
        assert "1 CUDA graphs captured an NCCL kernel" in caplog.text
        assert kernel in caplog.text
        assert "graph_1_PIECEWISE_t8.json" in caplog.text


def test_load_maps_weights_first_and_kv_after_profiling(tmp_path, fake_rt):
    _load_at(tmp_path, fake_rt)
    fake_rt.cursor = 1 * GIB
    api.before_load_model()
    # Only the weights before the weight load: SAVE's KV cache is not mapped
    # while vLLM profiles.
    assert fake_rt.mapped == [("weights", 101 * GIB, 100 * GIB)]
    fake_rt.cursor = 101 * GIB
    api.after_load_model(MODEL)
    # No graph builds while vLLM profiles: their memory would count there.
    assert fake_rt.builds == []
    # vLLM's profiling ran, allocated and freed as on SAVE.
    fake_rt.cursor = 110 * GIB
    assert api.replay_kv_budget() is None
    assert api.record_kv_budget(40 * GIB + GIB // 8) == 40 * GIB
    assert fake_rt.mapped[1] == ("kv_cache", 152 * GIB, 42 * GIB)
    assert fake_rt.builds == [1]
    assert api.is_active()


def test_load_falls_back_when_the_gpu_cannot_hold_save_kv_cache(tmp_path, fake_rt):
    _load_at(tmp_path, fake_rt)
    fake_rt.cursor = 1 * GIB
    api.before_load_model()
    fake_rt.cursor = 110 * GIB
    fake_rt.free = 30 * GIB
    # Native start: vLLM keeps its own budget; nothing more is mapped.
    assert api.record_kv_budget(39 * GIB) == 39 * GIB
    assert not api.is_active()
    assert [m[0] for m in fake_rt.mapped] == ["weights"] and fake_rt.builds == []
    # Every later call is a no-op.
    assert api.capture_one(None, lambda: None, pool=None) is None
    with api.capture_scope(vllm_config=None, device=None):
        pass


def test_load_falls_back_when_measured_budget_is_smaller(tmp_path, fake_rt):
    _load_at(tmp_path, fake_rt)
    fake_rt.cursor = 110 * GIB
    assert api.record_kv_budget(30 * GIB) == 30 * GIB
    assert not api.is_active() and fake_rt.mapped == []


def test_load_falls_back_when_the_layout_diverges(tmp_path, fake_rt):
    _load_at(tmp_path, fake_rt)
    fake_rt.cursor = 1 * GIB + (2 << 20)
    api.before_load_model()
    assert not api.is_active() and fake_rt.mapped == []


REGION = 0x600000000000


def test_weights_outside_region_refusal():
    end = REGION + 512 * GIB
    assert config.weights_outside_region_refusal([], REGION, end) is None
    inside = [(REGION, GIB), (end - GIB, GIB), (REGION + 3 * GIB, 0)]
    assert config.weights_outside_region_refusal(inside, REGION, end) is None
    # Two views of one storage count once (the larger extent); a storage that
    # starts inside and runs past the end is outside too; empty ones never are.
    outside = [(1 << 40, GIB), (1 << 40, 2 * GIB), (end - GIB, 2 * GIB), (1 << 41, 0)]
    reason = config.weights_outside_region_refusal(inside + outside, REGION, end)
    assert reason.startswith("2 model weight storages (4.00 GiB) lie outside")
    assert "ipc_cache" in reason and "vmm_ipc" in reason


@pytest.mark.parametrize("mode", ["save", "load"])
def test_weights_outside_the_region_fall_back(tmp_path, fake_rt, mode):
    if mode == "load":
        _load_at(tmp_path, fake_rt)
        fake_rt.cursor = 1 * GIB
        api.before_load_model()
        fake_rt.cursor = 101 * GIB
    else:
        _activate_mode(tmp_path, "save")
    # As when vLLM's weight-cache daemon attaches the weights over CUDA IPC.
    fake_rt.weights = [(REGION - 8 * GIB, GIB)]
    api.after_load_model(MODEL)
    assert fake_rt.weights_seen == [MODEL]
    assert not api.is_active() and fake_rt.builds == []
    assert api.capture_one(None, lambda: None, pool=None) is None


def test_weights_check_falls_back_with_the_other_ranks(tmp_path, fake_rt, monkeypatch):
    _activate_mode(tmp_path, "save")
    # This rank's weights are inside the region; another rank's are not.
    agreed = []
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: agreed.append(ok) or False)
    api.after_load_model(MODEL)
    assert agreed == [True] and not api.is_active()


def test_after_load_model_without_the_model_falls_back(tmp_path, fake_rt):
    _activate_mode(tmp_path, "save")
    api.after_load_model()
    assert fake_rt.weights_seen == [] and not api.is_active()


def test_after_load_model_is_a_no_op_when_inactive(tmp_path, fake_rt, monkeypatch):
    _activate_mode(tmp_path, "save")
    api.deactivate(step="test", reason="off")
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: pytest.fail("collective"))
    api.after_load_model(MODEL)
    assert fake_rt.weights_seen == [] and fake_rt.points == {}


def _vllm_object(name, **attrs):
    obj = type(name, (), {"__module__": "vllm.model_executor.kernels.linear"})()
    vars(obj).update(attrs)
    return obj


@pytest.mark.parametrize("mode", ["save", "load"])
def test_marlin_found_after_the_load_starts_every_rank_natively(
    tmp_path, fake_rt, monkeypatch, mode
):
    if mode == "load":
        _load_at(tmp_path, fake_rt)
        fake_rt.cursor = 101 * GIB
    else:
        _activate_mode(tmp_path, "save")
    agreed = []
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: agreed.append(ok) or ok)
    kernel = _vllm_object("MarlinLinearKernel")
    layer = SimpleNamespace(quant_method=_vllm_object("QuantMethod", kernel=kernel))
    api.after_load_model(SimpleNamespace(named_modules=lambda: [("layers.0.mlp", layer)]))
    assert agreed == [False] and not api.is_active()


# Declared external weights: a window below the region, as a weight
# service with fixed-VA windows maps them (every allocation at the window base
# plus the offset of its slot in the committed layout).
EXT = 0x420000000000
EXT_RANGES = [(EXT, 512 * GIB)]
# The engine's TOML opts in to declared external weights.
ACCEPT = "accept_external_weights = true\n"


def _external_storages(fake_rt, shift=0):
    fake_rt.weights = [
        (EXT + shift, 4 * GIB),
        (EXT + 2 * GIB + shift, GIB),
        (REGION + 2 * GIB, GIB),
    ]


def _archive_external(tmp_path, token="layout-a"):
    decl = external_weights.Declaration("gms:weights", tuple(EXT_RANGES), token)
    named = [("t0", EXT, 4 * GIB), ("t1", EXT + 2 * GIB, GIB)]
    from foundry.integration.vllm import runtime

    # As archive.json holds it (read back: lists, not tuples).
    record = json.loads(json.dumps(external_weights.record(named, [decl])))
    runtime._archive = {"external_weights": record}


def _load_external(tmp_path, fake_rt, token="layout-a", shift=0, declare=True, toml=ACCEPT):
    _load_at(tmp_path, fake_rt, toml=toml)
    fake_rt.cursor = 1 * GIB
    api.before_load_model()
    fake_rt.cursor = 101 * GIB
    _external_storages(fake_rt, shift)
    if declare:
        api.declare_external_weights("gms:weights", EXT_RANGES, token)
    api.after_load_model(MODEL)


def test_save_records_declared_external_weights(tmp_path, fake_rt):
    _activate_mode(tmp_path, "save", ACCEPT)
    _external_storages(fake_rt)
    api.declare_external_weights("gms:weights", EXT_RANGES, "layout-a")
    fake_rt.cursor = 101 * GIB
    api.after_load_model(MODEL)
    assert api.is_active()
    assert [d.name for d in fake_rt.declared_seen] == ["gms:weights"]
    from foundry.integration.vllm import runtime

    rec = runtime._external_weights
    assert rec["declared"] == [
        {"name": "gms:weights", "ranges": [[EXT, 512 * GIB]], "token": "layout-a"}
    ]
    # Only the tensors inside the window; the one in the region is Foundry's.
    assert rec["storages"] == {"t0": [EXT, 4 * GIB], "t1": [EXT + 2 * GIB, GIB]}


def test_declared_external_weights_need_the_toml_opt_in(tmp_path, fake_rt, monkeypatch):
    reasons = []
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: reasons.append(ok) or ok)
    _activate_mode(tmp_path, "save")
    _external_storages(fake_rt)
    api.declare_external_weights("gms:weights", EXT_RANGES, "layout-a")
    fake_rt.cursor = 101 * GIB
    api.after_load_model(MODEL)
    # The one weights_loaded agreement, with this rank's refusal in it.
    assert reasons == [False] and not api.is_active()
    assert hooks._fallback_step == "weights_loaded"


def test_save_without_declarations_writes_no_record(tmp_path, fake_rt):
    _activate_mode(tmp_path, "save")
    fake_rt.cursor = 101 * GIB
    api.after_load_model(MODEL)
    from foundry.integration.vllm import runtime

    assert api.is_active() and runtime._external_weights is None


def test_load_restores_when_external_weights_are_where_save_had_them(tmp_path, fake_rt):
    _archive_external(tmp_path)
    _load_external(tmp_path, fake_rt)
    assert api.is_active()
    assert fake_rt.mapped == [("weights", 101 * GIB, 100 * GIB)]
    fake_rt.cursor = 110 * GIB
    assert api.record_kv_budget(40 * GIB) == 40 * GIB and fake_rt.builds == [1]


def test_save_then_load_round_trip(tmp_path, fake_rt):
    _activate_mode(tmp_path, "save", ACCEPT)
    _external_storages(fake_rt)
    api.declare_external_weights("gms:weights", EXT_RANGES, "layout-a")
    fake_rt.cursor = 101 * GIB
    api.after_load_model(MODEL)
    from foundry.integration.vllm import runtime

    # SAVE's archive.json carries the record (write_archive), read back as JSON.
    runtime._archive = {"external_weights": json.loads(json.dumps(runtime._external_weights))}
    # A new process: nothing declared until its loader maps the weights.
    external_weights.clear()
    _load_external(tmp_path, fake_rt)
    assert api.is_active()


@pytest.mark.parametrize(
    "archived, load, fragment",
    [
        # The service holds another allocation layout: its token says so.
        (True, {"token": "layout-b"}, "token differs (archive 'layout-a', this engine 'layout-b')"),
        # Same declaration, but the weights moved: refused, never relocated.
        (True, {"shift": 2 << 20}, "lies at 0x420000200000"),
        # The loader did not declare (an older loader): weights are outside.
        (True, {"declare": False}, "lie outside Foundry's address region"),
        # The archive was saved without external weights (or by an older integration).
        (False, {}, "no record of SAVE's"),
    ],
)
def test_load_falls_back_when_external_weights_differ(
    tmp_path, fake_rt, monkeypatch, archived, load, fragment
):
    if archived:
        _archive_external(tmp_path)
    reasons = []
    real = hooks.deactivate

    def deactivate(step, reason, quiet=False):
        reasons.append((step, reason))
        real(step, reason, quiet)

    monkeypatch.setattr(hooks, "deactivate", deactivate)
    _load_external(tmp_path, fake_rt, **load)
    assert not api.is_active() and fake_rt.builds == []
    assert reasons[0][0] == "weights_loaded" and fragment in reasons[0][1]
    assert api.capture_one(None, lambda: None, pool=None) is None


def test_external_weights_overlapping_the_region_fall_back(tmp_path, fake_rt):
    _activate_mode(tmp_path, "save")
    api.declare_external_weights("bad", [(REGION - GIB, 2 * GIB)], "t")
    fake_rt.cursor = 101 * GIB
    api.after_load_model(MODEL)
    assert not api.is_active()


def test_external_weights_refusal_on_one_rank_joins_the_one_agreement(
    tmp_path, fake_rt, monkeypatch
):
    """A rank whose external weights differ refuses at weights_loaded, after
    distributed init: it enters the same single collective as every other rank
    (which pass ``ok``), so no rank waits in a collective the others skip."""
    _archive_external(tmp_path)
    agreed = []
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: agreed.append(ok) or ok)
    _load_external(tmp_path, fake_rt, token="layout-b")
    # load_model (layout point) then weights_loaded: one collective each, this rank says no at the second.
    assert agreed == [True, False] and not api.is_active()


def test_declaration_is_process_state_and_joins_no_collective(monkeypatch):
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: pytest.fail("collective"))
    assert not api.is_active()
    api.declare_external_weights("gms:weights", EXT_RANGES, "layout-a")
    assert [d.token for d in external_weights.declared()] == ["layout-a"]
    with pytest.raises(ValueError, match="non-empty token"):
        api.declare_external_weights("gms:weights", EXT_RANGES, "")


def test_load_falls_back_with_the_other_ranks(tmp_path, fake_rt, monkeypatch):
    _load_at(tmp_path, fake_rt)
    # This rank could place its KV cache; another rank of the engine cannot.
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: False)
    fake_rt.cursor = 110 * GIB
    assert api.record_kv_budget(40 * GIB) == 40 * GIB
    assert not api.is_active() and fake_rt.mapped == []


def test_load_refuses_to_restore_after_a_divergence_past_the_kv_cache(tmp_path, fake_rt):
    _load_at(tmp_path, fake_rt)
    fake_rt.cursor = 151 * GIB
    with (
        pytest.raises(RuntimeError, match="cannot restore"),
        api.capture_scope(vllm_config=None, device=None),
    ):
        pass


# ---------------------------------------------------------------------------
# Warm-ups before the captures and the profile run's state
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["save", "load"])
def test_save_and_load_run_no_warmup(tmp_path, fake_rt, mode):
    _activate_mode(tmp_path, mode)
    ran = []
    for m in ("PIECEWISE", "FULL", "FULL"):
        api.capture_warmup(lambda m=m: ran.append(m), m)
    assert ran == []
    # The capture stream's workspace is asked for before each capture (the runtime makes
    # it once per stream); the first capture of each mode starts from an emptied cache.
    assert [p[0] for p in fake_rt.prepared] == ["capture stream"] * 3
    assert fake_rt.released == 2
    assert api.skip_capture_warmup() is True
    assert all(hooks.skip_warmup(kind) for kind in ("kernel_autotune", "jit", "capture"))
    with pytest.raises(ValueError, match="unknown warmup kind"):
        hooks.skip_warmup("lean")


def test_a_native_start_runs_its_warmups(fake_rt):
    ran = []
    api.capture_warmup(lambda: ran.append(1), "FULL")
    assert ran == [1] and fake_rt.prepared == [] and fake_rt.released == 0
    assert api.skip_capture_warmup() is False
    assert not any(hooks.skip_warmup(kind) for kind in ("kernel_autotune", "jit", "capture"))


def test_profile_run_prepares_the_estimates_state_on_save_and_load(tmp_path, fake_rt):
    api.prepare_profile_run(None)  # inactive: nothing
    assert fake_rt.prepared == []
    for mode in ("save", "load"):
        _activate_mode(tmp_path, mode)
        api.prepare_profile_run(SimpleNamespace())
    assert [p[0] for p in fake_rt.prepared] == ["profile run"] * 2


# ---------------------------------------------------------------------------
# Archive naming (needs vLLM for BatchDescriptor / CUDAGraphMode)
# ---------------------------------------------------------------------------


def test_graph_filename_round_trip():
    pytest.importorskip("vllm")
    from foundry.integration.vllm import graph_ops
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import BatchDescriptor

    bd = BatchDescriptor(num_tokens=8, num_reqs=None, uniform=True, num_active_loras=0)
    name = graph_ops.build_graph_filename(3, CUDAGraphMode.PIECEWISE, bd, 5)
    assert graph_ops.parse_graph_filename(name) == (3, CUDAGraphMode.PIECEWISE, bd, 5)
    assert graph_ops.parse_graph_filename("bcg_t8_rN_U_l0.json") is None
    # FULL graphs are keyed by max_query_len too: descriptors that differ only there get
    # their own archive names instead of stopping SAVE in the middle of the capture.
    descs = [
        SimpleNamespace(
            num_tokens=64,
            num_reqs=16,
            uniform_token_count=4,
            num_active_loras=0,
            max_query_len=mql,
        )
        for mql in (4, None)
    ]
    keys = [graph_ops.graph_identifier_of(d) for d in descs]
    assert keys[0] != keys[1]
    names = [graph_ops.build_graph_filename(7, CUDAGraphMode.FULL, k, None) for k in keys]
    assert names[0] != names[1] and names[0].endswith("_q4.json") and names[1].endswith("_qN.json")
    for k, name in zip(keys, names):
        assert graph_ops.parse_graph_filename(name) == (7, CUDAGraphMode.FULL, k, None)


# ---------------------------------------------------------------------------
# Memory plan: what the skipped profile run creates before the KV point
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
    plan = config.memory_plan(identity=None, kv_budget=123, peak_activation=0, graph_estimate=0)
    (tmp_path / config.MEMORY_PLAN).write_text(json.dumps(plan))
    order = []
    rt = SimpleNamespace(
        free_device_memory=lambda: 1 << 40,
        archived=lambda: {"kv_budget": {"available_bytes": 123, "planned": True}},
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
    prep = SimpleNamespace(
        SIZING="sizing",
        Context=lambda selection, vllm_config: vllm_config,
        prepare=lambda point, ctx: order.append((point, ctx)),
    )
    monkeypatch.setattr(hooks, "_prepare", lambda: prep)
    assert api.replay_kv_budget() == 123
    assert order == [("sizing", cfg), ("workspaces", ()), ("kv", 123)]


# ---------------------------------------------------------------------------
# torch.compile inside a capture
# ---------------------------------------------------------------------------


def test_a_compiled_function_runs_its_python_ops_inside_a_capture():
    # torch.compile raises inside a CUDA capture, and SAVE runs no warm-up that
    # would have compiled first (DeepSeek's grouped top-k router).
    torch = pytest.importorskip("torch")
    from foundry.integration.vllm import runtime

    compiled = []

    def backend(gm, example_inputs):
        compiled.append(gm)
        return gm.forward

    @torch.compile(dynamic=True, backend=backend)
    def double(x):
        return x * 2

    x = torch.arange(4)
    with runtime.capture_active():
        assert runtime.is_capture_active()
        assert torch.equal(double(x), x * 2)
    assert not runtime.is_capture_active()
    assert not compiled

    # Outside a capture it compiles as usual, and a capture then uses that code.
    assert torch.equal(double(x), x * 2)
    assert len(compiled) == 1
    with runtime.capture_active():
        assert torch.equal(double(x), x * 2)
    assert len(compiled) == 1

    with pytest.raises(ValueError), runtime.capture_active():
        raise ValueError
    assert not runtime.is_capture_active()
