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
from types import ModuleType, SimpleNamespace

import pytest
from foundry.allocation_region import parse_size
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
    monkeypatch.setattr(hooks, "_memory_plan", None)
    monkeypatch.setattr(hooks, "_memory_sizing", None)
    monkeypatch.setattr(hooks, "_graph_estimate", 0)
    monkeypatch.setattr(hooks, "_captured_modes", set())
    monkeypatch.setattr(hooks, "_in_capture_scope", False)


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
    assert (major, minor) == (1, 3)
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
            enable_eplb=False,
            world_size=2,
            tensor_parallel_size=2,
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


@pytest.mark.parametrize(
    "change, fragment, quiet",
    [
        ({"model_config__enforce_eager": True}, "enforce_eager", True),
        ({"compilation_config__mode": 3}, "torch.compile", False),
        ({"cache_config__enable_extensible_kv_cache": True}, "extensible KV", False),
        ({"parallel_config__data_parallel_size": 2}, "data parallelism", False),
        ({"parallel_config__all2all_backend": "deepep_low_latency"}, "all2all", False),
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

    def weights_refusal(self, model):
        self.weights_seen.append(model)
        cfg = config.get_config()
        start = cfg.base_addr
        return config.weights_outside_region_refusal(
            self.weights, start, start + parse_size(cfg.region_size)
        )

    def attention_backend_names(self, vllm_config):
        return set()

    def premap(self, step, ranges, end, nbytes):
        self.mapped.append((step, end, nbytes))

    def free_device_memory(self):
        return self.free

    def prepare_capture_stream(self):
        # The capture stream's cuBLAS workspace: before any warm-up's window.
        self.prepared.append(("capture stream", self.cursor))
        self.cursor += 32 << 20

    def prepare_profiling_state(self, vllm_config):
        self.prepared.append(("profile run", self.cursor))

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
    monkeypatch.setattr(hooks, "_all_ranks_agree", lambda ok: ok)
    # deactivate() leaves the region only in a process with the hook.
    monkeypatch.setattr(support, "hook_preloaded", lambda: False)
    graph_ops = SimpleNamespace(start_graph_builds=lambda: builds.append(1))
    monkeypatch.setattr(vllm_pkg, "graph_ops", graph_ops, raising=False)
    monkeypatch.setitem(sys.modules, "foundry.integration.vllm.graph_ops", graph_ops)
    rt.builds = builds
    return rt


def _activate_mode(tmp_path, mode):
    api.activate(mode=mode, config_path=_toml(tmp_path, ""))
    config.get_config().workspace_dir = str(tmp_path)


def _load_at(tmp_path, rt, budget=40 * GIB):
    rt.kv_budget = {"available_bytes": budget}
    _activate_mode(tmp_path, "load")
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
    assert json.loads((tmp_path / hooks.MEMORY_PLAN).read_text()) == json.loads(json.dumps(PLAN))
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


class _Scratch:
    def __init__(self):
        self.reserved: list[int] = []

    def reserve(self, rows):
        self.reserved.append(rows)


def _moe_runner(kernel, *, top_k=8, dp=1):
    moe_config = SimpleNamespace(
        experts_per_token=top_k, moe_parallel_config=SimpleNamespace(dp_size=dp)
    )
    quant_method = SimpleNamespace(moe_kernel=kernel)
    return SimpleNamespace(
        routed_experts=SimpleNamespace(quant_method=quant_method), moe_config=moe_config
    )


def test_moe_permute_scratch_is_reserved_at_the_largest_batch():
    """The profile run grows vLLM's MoE permute scratch to its largest batch; the
    memory plan skips it, so prepare_profile_run reserves that size up front."""
    from foundry.integration.vllm import runtime

    shared, dp_scratch = _Scratch(), _Scratch()
    cutlass = SimpleNamespace(_get_permute_scratch=lambda: shared)
    # TritonOrCutlassExperts: CUTLASS experts behind a fallback wrapper.
    wrapper = SimpleNamespace(experts=cutlass, fallback_experts=SimpleNamespace())
    layers = {
        "l0": _moe_runner(SimpleNamespace(fused_experts=wrapper)),
        "l1": _moe_runner(SimpleNamespace(fused_experts=cutlass)),
        "l2": _moe_runner(None),  # no modular kernel
        "l3": _moe_runner(
            SimpleNamespace(fused_experts=SimpleNamespace(_get_permute_scratch=lambda: None))
        ),  # permute kernels unsupported on this build
        "l4": _moe_runner(
            SimpleNamespace(fused_experts=SimpleNamespace(_get_permute_scratch=lambda: dp_scratch)),
            top_k=4,
            dp=2,
        ),
    }
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
        compilation_config=SimpleNamespace(
            static_all_moe_layers=list(layers), static_forward_context=layers
        ),
    )
    runtime._reserve_moe_permute_scratch(vllm_config)
    assert shared.reserved == [8192 * 8, 8192 * 8]  # reserve() keeps the largest
    assert dp_scratch.reserved == [8192 * 2 * 4]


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
    fake_rt.prepare_graph_capture = lambda **kwargs: None
    fake_rt.write_archive = lambda *args: written.append(args)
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


def _vllm_object(name, module="vllm.model_executor.kernels.linear", bases=(), **attrs):
    """An instance of a class named like one of vLLM's."""
    obj = type(name, bases, {"__module__": module})()
    obj.__dict__.update(attrs)
    return obj


class _KernelModel:
    """A model whose one layer holds ``attrs`` (its quantization method, ...)."""

    def __init__(self, **attrs):
        self.layer = SimpleNamespace(**attrs)

    def named_modules(self):
        return [("", self), ("layers.0.mlp", self.layer)]


@pytest.mark.parametrize("shape", ["linear", "scheme", "experts", "fallback", "subclass"])
def test_marlin_selected_while_building_the_model_is_found(shape):
    marlin = _vllm_object("MarlinLinearKernel")
    method = lambda **attrs: _vllm_object("QuantMethod", **attrs)  # noqa: E731
    attrs = {
        "linear": dict(quant_method=method(kernel=marlin)),
        "scheme": dict(quant_method=method(), scheme=_vllm_object("WNA16Scheme", kernel=marlin)),
        "experts": dict(
            quant_method=method(
                moe_kernel=_vllm_object(
                    "FusedMoEKernel", fused_experts=_vllm_object("MarlinExperts")
                )
            )
        ),
        "fallback": dict(
            quant_method=method(
                moe_kernel=_vllm_object(
                    "FusedMoEKernel",
                    fused_experts=_vllm_object(
                        "FallbackExperts", experts=_vllm_object("CutlassExperts"), fallback=marlin
                    ),
                )
            )
        ),
        "subclass": dict(
            quant_method=method(kernel=_vllm_object("VendorKernel", bases=(type(marlin),)))
        ),
    }[shape]
    reason = support.model_unsupported_reason(_KernelModel(**attrs))
    assert "layers.0.mlp" in reason and "Marlin" in reason


@pytest.mark.parametrize("quantization", ["auto_gptq", "auto_awq"])
def test_gptq_and_awq_are_judged_by_the_kernel_vllm_selected(quantization):
    vllm_config = _vllm_config(model_config__quantization=quantization)
    assert support.config_unsupported_reason(vllm_config, environ={}) is None
    # vLLM's AWQ method is named after Marlin whichever kernel it runs.
    method = lambda name: _vllm_object(  # noqa: E731
        "AutoAWQMarlinLinearMethod", kernel=_vllm_object(name)
    )
    machete = _KernelModel(quant_method=method("MacheteLinearKernel"))
    assert support.model_unsupported_reason(machete) is None
    marlin = _KernelModel(quant_method=method("MarlinLinearKernel"))
    assert "Marlin" in support.model_unsupported_reason(marlin)


def test_other_kernels_are_accepted_and_cycles_end():
    kernel = _vllm_object("CutlassFP8Kernel")
    kernel.owner = _vllm_object("QuantMethod", kernel=kernel)
    # A class of another package, or a mention in plain data, selects nothing.
    kernel.other = _vllm_object("MarlinThing", module="elsewhere")
    kernel.note = "marlin"
    assert support.model_unsupported_reason(_KernelModel(quant_method=kernel.owner)) is None


def test_an_attention_backend_that_needs_a_warmup_is_refused():
    model = _KernelModel()
    assert support.model_unsupported_reason(model, {"FLASH_ATTN", "FLASHINFER"}) is None
    reason = support.model_unsupported_reason(model, {"KIMI_K3_KV_BALANCED_MLA"})
    assert "KIMI_K3_KV_BALANCED_MLA" in reason and "warm-up" in reason


@pytest.mark.parametrize("tp, refused", [(1, False), (2, True)])
def test_the_transformers_backend_is_refused_with_tensor_parallelism(tp, refused):
    """Its tensors are 3-D, which vLLM's FlashInfer all-reduce does not take
    (GPU: H100, vLLM 0.36, Qwen2.5-7B-Instruct-AWQ, TP2)."""
    base = type("Base", (), {"__module__": support.TRANSFORMERS_BACKEND})
    model = SimpleNamespace(
        named_modules=lambda: [("", type("TransformersForCausalLM", (base,), {})())]
    )
    reason = support.model_unsupported_reason(model, tp_size=tp)
    assert ("NCCL" in reason) if refused else reason is None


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
    api.after_load_model(_KernelModel(quant_method=_vllm_object("QuantMethod", kernel=kernel)))
    assert agreed == [False] and not api.is_active()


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


def _graph_manager(widths, *, last_rank=True, hidden_states=None):
    import torch

    descs = {
        "PIECEWISE": [SimpleNamespace(num_tokens=w) for w in widths[:1]],
        "FULL": [SimpleNamespace(num_tokens=w) for w in widths[1:]],
    }
    return SimpleNamespace(
        is_last_pp_rank=last_rank,
        hidden_states=hidden_states,
        _capture_descs=descs,
        device=torch.device("cpu"),
    )


def test_graph_outputs_are_made_before_the_first_capture():
    """vLLM makes the graphs' persistent output buffer in its first warm-up, which SAVE
    and LOAD skip: the prepare step makes it at the widest captured batch."""
    import torch
    from foundry.integration.vllm import runtime

    model_config = SimpleNamespace(get_hidden_size=lambda: 64, dtype=torch.bfloat16)
    vllm_config = SimpleNamespace(model_config=model_config)
    manager = _graph_manager([256, 8, 512, 1])
    runtime.prepare_graph_outputs(manager, vllm_config)
    assert manager.hidden_states.shape == (512, 64)
    assert manager.hidden_states.dtype == torch.bfloat16
    kept = manager.hidden_states
    runtime.prepare_graph_outputs(manager, vllm_config)  # made already: kept
    assert manager.hidden_states is kept
    other_rank = _graph_manager([256], last_rank=False)  # refused anyway (PP)
    runtime.prepare_graph_outputs(other_rank, vllm_config)
    assert other_rank.hidden_states is None
    no_graphs = _graph_manager([])
    runtime.prepare_graph_outputs(no_graphs, vllm_config)
    assert no_graphs.hidden_states is None
    runtime.prepare_graph_outputs(None, vllm_config)  # no manager: nothing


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
# DeepGEMM before the first capture
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("supported", [True, False])
def test_deep_gemm_is_initialized_before_the_first_capture(monkeypatch, supported):
    from foundry.integration.vllm import runtime as rt

    calls = []
    dg = ModuleType("vllm.utils.deep_gemm")
    dg.is_deep_gemm_supported = lambda: supported
    dg._lazy_init = lambda: calls.append("init")
    utils = ModuleType("vllm.utils")
    utils.deep_gemm = dg
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.utils", utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.deep_gemm", dg)
    rt._eager_deep_gemm_init()
    assert calls == (["init"] if supported else [])
    monkeypatch.delitem(sys.modules, "vllm.utils.deep_gemm")
    monkeypatch.setattr(utils, "deep_gemm", None)
    rt._eager_deep_gemm_init()  # absent: no error


def _fake_unit_scales(monkeypatch, use_mx=True):
    from foundry.integration.vllm import runtime as rt

    dg = ModuleType("vllm.utils.deep_gemm")
    dg._unit_mx_scales = {}
    dg._UNIT_UE8M0_X4 = 0x7F7F7F7F
    dg.mqa_logits_use_mx_scales = lambda: use_mx
    utils = ModuleType("vllm.utils")
    utils.deep_gemm = dg
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.utils", utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.deep_gemm", dg)
    monkeypatch.setattr(rt.torch.cuda, "current_device", lambda: 0)
    real_full = rt.torch.full
    monkeypatch.setattr(
        rt.torch, "full", lambda size, v, dtype, device: real_full(size, v, dtype=dtype)
    )
    return rt, dg


def _cfg(heads=64, tokens=8192, capture=512):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_n_heads=heads) if heads else SimpleNamespace()
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=tokens),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=capture),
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
        prepare_profiling_state=lambda c: order.append(("prepare", c)),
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
    assert api.replay_kv_budget() == 123
    assert order == [("prepare", cfg), ("workspaces", ()), ("kv", 123)]


# ---------------------------------------------------------------------------
# The prepare step makes a buffer only for a backend the model selected
# ---------------------------------------------------------------------------


def _backend(name, **halves):
    return SimpleNamespace(get_name=lambda: name, **halves)


def _layers(**layers):
    return SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context=layers))


def test_attention_backend_names_look_inside_composites():
    from foundry.integration.vllm import runtime

    composite = _backend(
        "TRITON_FLASHINFER",
        general_backend_cls=_backend("TRITON_ATTN"),
        causal_backend_cls=_backend("FLASHINFER"),
    )
    names = runtime.attention_backend_names(
        _layers(a=SimpleNamespace(attn_backend=composite), b=SimpleNamespace())
    )
    assert names == {"TRITON_FLASHINFER", "TRITON_ATTN", "FLASHINFER"}


@pytest.fixture
def flashinfer_attention(monkeypatch):
    """vLLM's FlashInfer attention module, counting the workspaces it makes."""
    made = []

    class FlashInferMetadataBuilder:
        def _get_workspace_buffer(self):
            made.append("builder")

    name = "vllm.v1.attention.backends.flashinfer"
    for i, _ in enumerate(parts := name.split(".")):
        package = ".".join(parts[: i + 1])
        monkeypatch.setitem(sys.modules, package, ModuleType(package))
    module = sys.modules[name]
    module.FlashInferMetadataBuilder = FlashInferMetadataBuilder
    module._get_trtllm_workspace_buffer = lambda: made.append("trtllm")
    return SimpleNamespace(made=made, builder=FlashInferMetadataBuilder)


def test_flashinfer_attention_workspaces_follow_the_backend(flashinfer_attention):
    from foundry.integration.vllm import runtime

    made, builder = flashinfer_attention.made, flashinfer_attention.builder
    # FlashInfer is importable, but no attention group uses it.
    for builders in (None, [], [SimpleNamespace()], [SimpleNamespace(_builders=(object(),))]):
        runtime._preallocate_attention_workspaces(builders)
    assert made == []
    runtime._preallocate_attention_workspaces([SimpleNamespace(), builder()])
    assert made == ["trtllm", "builder"]
    made.clear()
    # A composite shares one workspace between its halves: ask the composite.
    composite = SimpleNamespace(
        _builders=(object(), builder()), _get_workspace_buffer=lambda: made.append("composite")
    )
    runtime._preallocate_attention_workspaces([composite])
    assert made == ["trtllm", "composite"]


@pytest.mark.parametrize(
    "layer, arch, expected",
    [
        (SimpleNamespace(gdn_prefill_backend="flashinfer"), (9, 0), 132 * 128),
        (SimpleNamespace(gdn_prefill_backend="flashinfer"), (12, 0), 132 * 128),
        (SimpleNamespace(gdn_prefill_backend="flashinfer"), (10, 0), None),  # per-call buffers
        (SimpleNamespace(gdn_prefill_backend="triton"), (9, 0), None),
        (SimpleNamespace(attn_backend=None), (9, 0), None),  # no GDN layer
        (
            SimpleNamespace(
                chunk_gated_delta_rule=SimpleNamespace(gdn_prefill_backend="flashinfer")
            ),
            (9, 0),
            132 * 128,
        ),
    ],
)
def test_gdn_prefill_tensormaps_exist_before_the_first_capture(monkeypatch, layer, arch, expected):
    from foundry.integration.vllm import runtime

    made = {}
    utils = ModuleType("flashinfer.utils")
    utils._get_cache_buf = lambda name, nbytes, device: made.update({name: (nbytes, device)})
    utils.get_compute_capability = lambda device: arch
    utils.get_device_sm_count = lambda device: 132
    monkeypatch.setitem(sys.modules, "flashinfer", ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.utils", utils)
    monkeypatch.setattr(runtime.torch.cuda, "current_device", lambda: 1)
    runtime._preallocate_gdn_prefill_tensormaps(_layers(l0=layer))
    if expected is None:
        assert made == {}
    else:
        assert made == {"gdn_prefill_tensormaps": (expected, runtime.torch.device("cuda", 1))}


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
