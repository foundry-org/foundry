# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""The capture loop ``capture_hook`` puts in place of vLLM's: what it runs, in
which order, for the loop of vLLM 0.34 and for that of 0.36, with and without
an active backend. CPU only; stand-ins replace the vLLM names it imports.

    pytest tests/unit/test_vllm_capture_hook.py -v
"""

import contextlib
import enum
import importlib
import sys
import types
from collections import namedtuple
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

MODULE = "foundry.integration.vllm.capture_hook"
Desc = namedtuple("Desc", "cg_mode num_tokens")


class Mode(enum.Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2


@pytest.fixture(params=["0.34", "0.36"])
def loop(request, monkeypatch):
    """``capture_hook`` imported against the vLLM names of one release, and a
    manager that logs what the loop does."""
    log = []

    class CudaGraphManager:
        _max_full_descs_to_capture = None
        _capture_mem_samples = None
        ubatch_runner = None
        device = compilation_config = vllm_config = max_num_reqs = None
        pool = "pool"

        def _capture_stream(self, desc):
            return None

    class ModelCudaGraphManager(CudaGraphManager):
        is_last_pp_rank = True
        use_aux_hidden_state_outputs = False
        hidden_states = "hidden"

        def run_fullgraph(self, desc):
            return None

    class Graph:
        pass

    @contextlib.contextmanager
    def graph_context(graph, pool, stream=None):
        log.append("begin")
        yield
        log.append("end")

    vllm_names = types.ModuleType("vllm.v1.worker.gpu.cudagraph_utils")
    vars(vllm_names).update(
        BatchExecutionDescriptor=Desc,
        CreateForwardFn=object,
        CudaGraphManager=CudaGraphManager,
        CUDAGraphMode=Mode,
        IntermediateTensors=type("IntermediateTensors", (), {}),
        ModelCudaGraphManager=ModelCudaGraphManager,
        capture_pool=lambda pool, config: contextlib.nullcontext(pool),
        compilation_counter=SimpleNamespace(num_cudagraph_captured=0),
        get_offloader=lambda: SimpleNamespace(
            sync_prev_onload=lambda: None, join_after_forward=lambda: None
        ),
        graph_capture=lambda device, stream: contextlib.nullcontext(SimpleNamespace(stream=stream)),
        is_global_first_rank=lambda: False,
        tqdm=None,
    )
    if request.param == "0.36":
        # One warm-up per regime: here, the widest graph of each mode.
        vllm_names.descs_to_warm = lambda descs, config, max_num_reqs: {descs[0]}
    gpu = types.ModuleType("vllm.v1.worker.gpu")
    gpu.cudagraph_utils = vllm_names
    for name, module in {
        "vllm": types.ModuleType("vllm"),
        "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.worker": types.ModuleType("vllm.v1.worker"),
        "vllm.v1.worker.gpu": gpu,
        "vllm.v1.worker.gpu.cudagraph_utils": vllm_names,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    monkeypatch.setattr(torch.cuda, "graph", graph_context)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    hook = importlib.import_module(MODULE)

    def create_forward_fn(desc, **kwargs):
        # 0.34's factory requires ``warmup``; 0.36's does not take it.
        assert set(kwargs) == ({"warmup"} if request.param == "0.34" else set())
        log.append(f"prepare {desc.num_tokens}")
        return lambda mode: log.append(f"{mode.name} {desc.num_tokens}")

    def run(breakable=True, backend=None):
        manager = ModelCudaGraphManager()
        manager.use_breakable_cg = breakable
        manager.graphs = {}
        manager._capture_descs = {
            mode: [Desc(mode, 8), Desc(mode, 4)] for mode in (Mode.PIECEWISE, Mode.FULL)
        }
        hook.set_graph_capture_backend(backend)
        hook._capture(manager, create_forward_fn)
        assert manager._graphs_captured
        return manager

    yield SimpleNamespace(version=request.param, run=run, log=log, hook=hook)
    # The module holds this test's stand-ins: the next import starts over.
    sys.modules.pop(MODULE, None)
    package = sys.modules.get("foundry.integration.vllm")
    if hasattr(package, "capture_hook"):
        del package.capture_hook


def _native(tokens, mode, *, warm, again, captured):
    steps = [f"prepare {tokens}"]
    if warm:
        steps.append(f"NONE {tokens}")
        if again:
            steps.append(f"prepare {tokens}")
    forward = f"{captured} {tokens}"
    return steps + (["begin", forward, "end"] if mode == "FULL" else [forward])


@pytest.mark.parametrize("breakable", [True, False])
def test_without_a_backend_the_loop_is_vllms(loop, breakable):
    manager = loop.run(breakable=breakable)
    old = loop.version == "0.34"
    full = "NONE" if old else "FULL"
    assert loop.log == [
        *_native(8, "PIECEWISE", warm=True, again=breakable, captured="PIECEWISE"),
        *_native(4, "PIECEWISE", warm=old, again=breakable, captured="PIECEWISE"),
        *_native(8, "FULL", warm=True, again=True, captured=full),
        *_native(4, "FULL", warm=old, again=True, captured=full),
    ]
    assert [d.num_tokens for d in manager.graphs] == [8, 4]


def test_a_backend_is_asked_before_every_graph(loop):
    """Also before the graphs vLLM 0.36 does not warm up: the backend prepares
    the first capture of each mode there."""
    warmups, captured = [], []

    class Backend:
        def is_active(self):
            return True

        def warmup(self, run, mode=None):
            warmups.append(mode)  # skipped, as SAVE and LOAD do

        def capture(self, manager, desc, forward, pool):
            captured.append((desc.num_tokens, forward(), pool))
            return f"graph {desc.num_tokens}", "output"

    manager = loop.run(backend=Backend())
    assert warmups == [Mode.PIECEWISE] * 2 + [Mode.FULL] * 2
    assert captured == [(8, "hidden", "pool"), (4, "hidden", "pool")]
    assert list(manager.graphs.values()) == ["graph 8", "graph 4"]
    # No eager forward ran: every forward is one capture.
    full = "NONE" if loop.version == "0.34" else "FULL"
    forwards = [step for step in loop.log if not step.startswith("prepare")]
    assert forwards == ["PIECEWISE 8", "PIECEWISE 4", f"{full} 8", f"{full} 4"]


def test_a_backend_that_runs_the_warmup_gets_vllms(loop):
    class Backend:
        def is_active(self):
            return True

        def warmup(self, run, mode=None):
            run()

        def capture(self, manager, desc, forward, pool):
            return "graph", forward()

    loop.run(backend=Backend())
    # The eager forwards of each mode run before the forward they warm up.
    old = loop.version == "0.34"
    assert loop.log.count("NONE 8") == (3 if old else 2)
    assert loop.log.count("NONE 4") == (3 if old else 0)


def test_a_graph_is_not_captured_twice(loop):
    manager = loop.run()
    with pytest.raises(RuntimeError, match="already captured"):
        loop.hook._capture(manager, lambda desc, **kwargs: lambda mode: None)
