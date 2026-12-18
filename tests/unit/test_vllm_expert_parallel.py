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
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_elastic_ep=False,
        enable_dbo=False,
        ubatch_size=0,
    )
    p.update(parallel)
    ns = SimpleNamespace(
        model_config=SimpleNamespace(
            enforce_eager=False, enable_sleep_mode=False, quantization=None
        ),
        parallel_config=SimpleNamespace(**p),
        cache_config=SimpleNamespace(
            enable_extensible_kv_cache=False,
            num_gpu_blocks_override=None,
            kv_cache_memory_bytes=None,
            kv_offloading_size=None,
        ),
        compilation_config=SimpleNamespace(
            mode=0, cudagraph_mm_encoder=False, use_breakable_cudagraph=False, cudagraph_mode=None
        ),
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0), prefetch=SimpleNamespace(offload_group_size=0)
        ),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
        use_cumem_cudagraph_pool=False,
    )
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
