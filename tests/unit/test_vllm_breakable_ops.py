# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Breakable (PIECEWISE) graphs of the vLLM integration: the eager-step
encoding of breakable_ops and the pynccl collective routing.

CPU only (needs torch, not a GPU). Without vLLM installed, minimal stand-ins
for the few vLLM names breakable_ops imports are used; with vLLM the real
ones. GPU parity is covered by the SAVE/LOAD runs in docs/vllm/overview.md.

    pytest tests/unit/test_vllm_breakable_ops.py -v
"""

import enum
import inspect
import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


def _stub_vllm(monkeypatch):
    """The vLLM and foundry names breakable_ops imports, when vLLM is absent."""

    class LayerName:
        def __init__(self, value):
            self.value = value

        def __eq__(self, other):
            return isinstance(other, LayerName) and other.value == self.value

    class BreakableCUDAGraphCapture:
        def __init__(self, pool=None):
            self.pool = pool
            self.segments = []
            self._num_graphs = 0
            self._num_eager_breaks = 0
            self._capturing = False

        @staticmethod
        def current():
            return None

    def eager_break_during_capture(fn):
        return fn

    modules = {
        "vllm": types.ModuleType("vllm"),
        "vllm.compilation": types.ModuleType("vllm.compilation"),
        "vllm.compilation.breakable_cudagraph": types.ModuleType("bcg"),
        "vllm.config": types.ModuleType("vllm.config"),
        "vllm.distributed": types.ModuleType("vllm.distributed"),
        "vllm.distributed.parallel_state": types.ModuleType("ps"),
        "vllm.utils": types.ModuleType("vllm.utils"),
        "vllm.utils.torch_utils": types.ModuleType("tu"),
        "foundry.graph": types.ModuleType("foundry.graph"),
        "foundry.integration.vllm.graph_ops": types.ModuleType("graph_ops"),
        "foundry.integration.vllm.runtime": types.ModuleType("runtime"),
    }
    bcg = modules["vllm.compilation.breakable_cudagraph"]
    bcg.BreakableCUDAGraphCapture = BreakableCUDAGraphCapture
    bcg.eager_break_during_capture = eager_break_during_capture
    modules["vllm.compilation"].breakable_cudagraph = bcg
    modules["vllm.config"].CUDAGraphMode = enum.Enum("CUDAGraphMode", "NONE PIECEWISE FULL")
    modules["vllm.distributed"].parallel_state = modules["vllm.distributed.parallel_state"]
    modules["vllm.distributed.parallel_state"]._groups = {}
    modules["vllm.utils.torch_utils"].LayerName = LayerName
    modules["foundry.graph"].CUDAGraph = object
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)


def _real_vllm() -> bool:
    try:
        import vllm.compilation.breakable_cudagraph  # noqa: F401
        import vllm.distributed.parallel_state  # noqa: F401
    except Exception:  # absent, or a vLLM that needs a CUDA runtime
        return False
    return True


_REAL_VLLM = _real_vllm()


@pytest.fixture
def bops(monkeypatch):
    if not _REAL_VLLM:
        _stub_vllm(monkeypatch)
    monkeypatch.delitem(sys.modules, "foundry.integration.vllm.breakable_ops", raising=False)
    from foundry.integration.vllm import breakable_ops

    return breakable_ops


class _Layer(torch.nn.Module):
    pass


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer(), _Layer()])


def _step_body(layer, x, out, *, scale=1.0, name=None):
    return None


def _recorded_step(fn, *args, **kwargs):
    """The closure vLLM's eager_break_during_capture records."""
    weak_args = tuple(args)
    weak_kwargs = dict(kwargs)
    return lambda: fn(*weak_args, **weak_kwargs)


def test_closure_parts_reads_the_recorded_lambda(bops):
    x = torch.zeros(4)
    fn, args, kwargs = bops._closure_parts(_recorded_step(_step_body, 1, x, scale=2.0))
    assert fn is _step_body and args[0] == 1 and args[1] is x and kwargs == {"scale": 2.0}


def test_closure_parts_refuses_another_shape(bops):
    def other():
        return None

    with pytest.raises(TypeError, match="unexpected eager step shape"):
        bops._closure_parts(other)


def test_callee_ref_needs_an_importable_name(bops):
    assert bops._callee_ref(_step_body) == {"module": __name__, "qualname": "_step_body"}
    assert bops._resolve_callee(bops._callee_ref(_step_body)) is _step_body
    with pytest.raises(TypeError, match="not importable"):
        bops._callee_ref(lambda: None)

    def local():
        return None

    with pytest.raises(TypeError, match="not importable"):
        bops._callee_ref(local)


def test_spec_walk_and_build_round_trip(bops):
    model = _Model()
    names = {id(m): n for n, m in model.named_modules()}
    a, b = torch.zeros(2, 3), torch.ones(5)
    layer_name = bops.LayerName("model.layers.0.attn")
    args = (model.layers[1], a, [b, None], {"k": 3, "s": "x", "d": torch.float16}, layer_name)
    spec = bops._Spec(names)
    encoded = spec.walk(args)
    assert [t["shape"] for t in spec.tensors] == [[2, 3], [5]]
    assert spec.tensors[0]["ptr"] == a.data_ptr() and spec.tensors[0]["dtype"] == "float32"
    rebuilt = bops._build(encoded, [a, b], model)
    assert rebuilt[0] is model.layers[1]
    assert rebuilt[1] is a and rebuilt[2][0] is b and rebuilt[2][1] is None
    assert rebuilt[3] == {"k": 3, "s": "x", "d": torch.float16}
    assert rebuilt[4] == layer_name
    assert bops._build({"module": ""}, [], model) is model


def test_spec_refuses_foreign_modules_and_objects(bops):
    spec = bops._Spec({})
    with pytest.raises(TypeError, match="not part of the model"):
        spec.walk(_Layer())
    with pytest.raises(TypeError, match="unsupported object"):
        spec.walk(object())


def test_spec_refuses_tensors_outside_the_region(bops):
    # The region check is what lets LOAD read eager-step tensors at SAVE's
    # addresses: a CPU tensor, or one outside [start, end), fails the SAVE.
    t = torch.zeros(4)
    with pytest.raises(RuntimeError, match="outside Foundry's region"):
        bops._Spec({}, region=(0, 1 << 62)).walk(t)
    empty = torch.zeros(0)
    assert bops._Spec({}, region=(0, 1)).walk(empty) == {"t": 0}
    # Without a region (unit use) no check runs.
    assert bops._Spec({}).walk(t) == {"t": 0}


def test_region_check_covers_the_whole_view(bops, monkeypatch):
    spec = bops._Spec({}, region=(1000, 2000))
    fake = SimpleNamespace(is_cuda=True)

    def check(ptr, shape, stride, itemsize):
        t = SimpleNamespace(
            numel=lambda: 1,
            data_ptr=lambda: ptr,
            shape=shape,
            stride=lambda: stride,
            element_size=lambda: itemsize,
            is_cuda=fake.is_cuda,
            device="cuda:0",
        )
        spec._check_address(t)

    check(1000, (10,), (1,), 4)  # [1000, 1040)
    check(1960, (10,), (1,), 4)  # ends exactly at 2000
    with pytest.raises(RuntimeError):
        check(1964, (10,), (1,), 4)  # ends at 2004
    with pytest.raises(RuntimeError):
        check(1000, (2, 10), (300, 1), 4)  # strided past the end
    with pytest.raises(RuntimeError):
        check(996, (1,), (1,), 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_tensor_from_ptr_round_trip(bops):
    for dtype in (torch.float32, torch.bfloat16, torch.float8_e4m3fn):
        src = torch.arange(24, device="cuda").to(dtype).reshape(4, 6)[:, 1:4]
        view = bops.tensor_from_ptr(src.data_ptr(), src.shape, src.stride(), dtype, 0)
        assert view.data_ptr() == src.data_ptr()
        assert torch.equal(view.float(), src.float())


# ---------------------------------------------------------------------------
# pynccl collective routing
# ---------------------------------------------------------------------------


class _ReduceOp(enum.Enum):
    SUM = 0
    MAX = 1


def _all_reduce(self, in_tensor, out_tensor=None, op=_ReduceOp.SUM, stream=None):
    return out_tensor


def test_only_default_op_and_stream_become_an_eager_step():
    from foundry.integration.vllm import patches

    sig = inspect.signature(_all_reduce)
    x = object()
    assert patches.defaults_only(sig, (None, x, None), {})
    assert patches.defaults_only(sig, (None, x, None, _ReduceOp.SUM), {})
    assert patches.defaults_only(sig, (None, x, None), {"stream": None})
    assert not patches.defaults_only(sig, (None, x, None), {"op": _ReduceOp.MAX})
    assert not patches.defaults_only(sig, (None, x, None), {"stream": "s"})
    assert not patches.defaults_only(sig, (None, x, None, _ReduceOp.SUM, "s"), {})


@pytest.mark.parametrize("eager_ok", [True, False])
def test_nccl_inside_a_foundry_capture_is_checked_for_every_call(monkeypatch, eager_ok, bops):
    # Inside a FULL graph SAVE (no breakable capture): every NCCL all-reduce
    # raises, with or without op= / stream=.
    from foundry.integration.vllm import hooks

    monkeypatch.setattr(hooks, "active", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(bops, "eager_nccl_all_reduce", lambda *a: None)
    rt = SimpleNamespace(is_capture_active=lambda: True)
    monkeypatch.setitem(sys.modules, "foundry.integration.vllm.runtime", rt)
    monkeypatch.setattr(sys.modules["foundry.integration.vllm"], "runtime", rt, raising=False)
    with pytest.raises(RuntimeError, match="NCCL"):
        hooks.eager_all_reduce(None, torch.zeros(4), None, eager_ok=eager_ok)


def test_nccl_with_defaults_inside_a_breakable_capture_is_an_eager_step(monkeypatch, bops):
    from foundry.integration.vllm import hooks

    out = torch.ones(4)
    monkeypatch.setattr(hooks, "active", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(bops, "eager_nccl_all_reduce", lambda *a: out)
    rt = SimpleNamespace(is_capture_active=lambda: True)
    monkeypatch.setitem(sys.modules, "foundry.integration.vllm.runtime", rt)
    monkeypatch.setattr(sys.modules["foundry.integration.vllm"], "runtime", rt, raising=False)
    assert hooks.eager_all_reduce(None, torch.zeros(4), None, eager_ok=True) is out
    with pytest.raises(RuntimeError, match="non-default op or stream"):
        hooks.eager_all_reduce(None, torch.zeros(4), None, eager_ok=False)


def test_nccl_outside_a_capture_is_vllms_call(monkeypatch):
    from foundry.integration.vllm import hooks

    monkeypatch.setattr(hooks, "active", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert hooks.eager_all_reduce(None, torch.zeros(4), None, eager_ok=False) is None


@pytest.mark.parametrize("collective", ["all_gather", "reduce_scatter"])
def test_nccl_gather_scatter_routing(monkeypatch, collective, bops):
    from foundry.integration.vllm import hooks, patches, support

    calls = []

    class Communicator:
        disabled = False

        def all_gather(self, output_tensor, input_tensor, stream=None):
            calls.append(("all_gather", output_tensor, input_tensor, stream))

        def reduce_scatter(self, output_tensor, input_tensor, op=_ReduceOp.SUM, stream=None):
            calls.append(("reduce_scatter", output_tensor, input_tensor, stream))

    module = "vllm.distributed.device_communicators.pynccl"
    assert f"{module}:PyNcclCommunicator.{collective}" in support.PATCHED_SOURCES
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(PyNcclCommunicator=Communicator))
    patches.patch_nccl_gather_scatter()
    comm = Communicator()
    call = getattr(comm, collective)

    monkeypatch.setattr(hooks, "active", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    rt = SimpleNamespace(is_capture_active=lambda: True)
    monkeypatch.setattr(sys.modules["foundry.integration.vllm"], "runtime", rt, raising=False)

    # Inside a FULL graph (no breakable capture) it raises.
    with pytest.raises(RuntimeError, match=f"NCCL {collective}"):
        call("out", "in")
    assert not calls

    # Inside a breakable segment it runs as an eager step on (input, output,
    # group), unless op= or stream= is not the default.
    steps = []
    comm.group = SimpleNamespace(group_name="tp")
    with monkeypatch.context() as m:
        m.setattr(bops.bcg.BreakableCUDAGraphCapture, "current", staticmethod(lambda: object()))
        m.setitem(bops._EAGER_GATHER_SCATTER, collective, lambda *a: steps.append(a))
        call("out", "in")
        with pytest.raises(RuntimeError, match=f"NCCL {collective}"):
            call("out", "in", stream="s")
    assert steps == [("in", "out", "tp")]
    assert not calls

    # A disabled communicator returns immediately in vLLM.
    comm.disabled = True
    call("out", "in")
    comm.disabled = False

    # Between segments the Foundry scope is still active, but the stream is eager.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    call("out", "in", stream="eager")

    # A native capture outside Foundry must also reach the original method.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    rt.is_capture_active = lambda: False
    call("out", "in", stream="native")
    assert calls == [
        (collective, "out", "in", None),
        (collective, "out", "in", "eager"),
        (collective, "out", "in", "native"),
    ]


def test_gather_scatter_steps_call_the_groups_communicator(monkeypatch, bops):
    # LOAD calls these by name with (input, output, group); pynccl takes the
    # output first.
    calls = []
    comm = SimpleNamespace(
        all_gather=lambda out, inp: calls.append(("all_gather", out, inp)),
        reduce_scatter=lambda out, inp: calls.append(("reduce_scatter", out, inp)),
    )
    monkeypatch.setattr(bops, "_pynccl_communicator", {"tp": comm}.__getitem__)
    bops.nccl_all_gather_into("in", "out", "tp")
    bops.nccl_reduce_scatter_into("in", "out", "tp")
    assert calls == [("all_gather", "out", "in"), ("reduce_scatter", "out", "in")]


# ---------------------------------------------------------------------------
# SAVE reports what a capture leaves in the default pool
# ---------------------------------------------------------------------------


def _segment(*blocks, pool=(0, 0)):
    return dict(
        segment_pool_id=pool, blocks=[dict(address=a, size=n, state=s) for a, n, s in blocks]
    )


def test_a_buffer_left_by_a_breakable_capture_is_reported(bops, monkeypatch, caplog):
    live, free = "active_allocated", "inactive"
    inputs = _segment((0x1000, 512, live), (0x2000, 512, free))
    snapshots = [
        [inputs],
        # The capture's own graph pool, freed scratch and the inputs are no leftovers.
        [inputs, _segment((0x9000, 4096, live), pool=(0, 7)), _segment((0x5000, 64, free))],
        [inputs],
        [_segment((0x1000, 512, live), (0x2000, 16896, live))],
    ]
    monkeypatch.setattr(bops.torch.cuda, "memory_snapshot", lambda: snapshots.pop(0))
    monkeypatch.setattr(bops, "_buffer_owner", lambda address: "FlashInfer gdn_prefill_tensormaps")
    monkeypatch.setattr(bops, "_leftovers", [])

    bops._record_leftovers("t64", bops._default_pool_blocks())
    assert bops.leftover_reason() is None

    bops._record_leftovers("t32", bops._default_pool_blocks())
    reason = bops.leftover_reason()
    assert "gdn_prefill_tensormaps (16896 bytes, t32)" in reason
    assert "16896 bytes at 0x2000" in caplog.text


def test_leftover_reason_lists_the_first_few(bops, monkeypatch):
    left = [(f"t{i}", i, 64, "unknown owner") for i in range(6)]
    monkeypatch.setattr(bops, "_leftovers", left)
    reason = bops.leftover_reason()
    assert "t3" in reason and "t4" not in reason and reason.endswith("and 2 more")


def test_buffer_owner_names_flashinfers_cache(bops, monkeypatch):
    buf = torch.empty(64, dtype=torch.uint8)
    utils = types.ModuleType("flashinfer.utils")
    utils._cache_buf = {("gdn_cp_sm90_t", "cuda:0"): buf}
    per_stream = torch.empty(64, dtype=torch.uint8)
    utils._stream_cache_buf = {("topk", "cuda:0", 7): per_stream}
    package = types.ModuleType("flashinfer")
    package.utils = utils
    monkeypatch.setitem(sys.modules, "flashinfer", package)
    monkeypatch.setitem(sys.modules, "flashinfer.utils", utils)
    assert bops._buffer_owner(buf.data_ptr()) == "FlashInfer gdn_cp_sm90_t"
    assert bops._buffer_owner(per_stream.data_ptr()) == "FlashInfer topk"
    assert bops._buffer_owner(1) == "unknown owner"
