# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Breakable (BCG) prefill graphs: the break encoding (breakable_ops) and its
contract with SGLang's eager_on_graph.

CPU only. GPU parity is covered by the e2e case.

    pytest tests/sgl/test_breakable_ops.py -v
"""

import enum
import functools
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("sglang")
import torch  # noqa: E402
from foundry.integration.sglang import breakable_ops  # noqa: E402


class _Color(enum.Enum):
    RED = 1


class _Layer(torch.nn.Module):
    pass


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer(), _Layer()])


def _break_body(layer, x, out, *, flag=True, mode=_Color.RED):
    return None


def _as_eager_on_graph_builds_it(inner, *args, **kwargs):
    """The closure eager_on_graph records without output_factory."""

    def run(*a, **k) -> None:
        out = inner(*a, **k)
        assert out is None

    return functools.partial(run, *args, **kwargs)


def test_break_parts_reads_the_eager_on_graph_partial():
    fn = _as_eager_on_graph_builds_it(_break_body, 1, 2, flag=False)
    inner, args, kwargs = breakable_ops._break_parts(fn)
    assert inner is _break_body
    assert args == (1, 2)
    assert kwargs == {"flag": False}


def test_break_without_partial_is_refused():
    def replay_fn():
        pass

    with pytest.raises(breakable_ops.UnsupportedBreak, match="not a functools.partial"):
        breakable_ops._break_parts(replay_fn)


def test_encode_decode_round_trip_keeps_modules_scalars_enums():
    model = _Model()
    # A meta tensor stands in for a restored device tensor (no GPU here).
    t = torch.empty(4, device="meta")
    spec = {
        "layer": {"module": "layers.1"},
        "x": {"t": 0},
        "flag": {"v": False},
        "mode": {
            "enum": {"module": __name__, "qualname": "_Color", "name": "RED"},
        },
        "pair": {"tuple": [{"v": 3}, {"v": None}]},
    }
    decoded = breakable_ops._decode(
        {"dict": spec}, [t], dict(model.named_modules(remove_duplicate=False)), "cpu"
    )
    assert decoded["layer"] is model.layers[1]
    assert decoded["x"] is t
    assert decoded["flag"] is False
    assert decoded["mode"] is _Color.RED
    assert decoded["pair"] == (3, None)


def test_encoder_refuses_unknown_objects_and_foreign_modules():
    model = _Model()
    names = {id(m): n for n, m in model.named_modules(remove_duplicate=False)}
    enc = breakable_ops._Encoder(names, [])
    assert enc((1, "a", None, _Color.RED, model.layers[0]), "args") == {
        "tuple": [
            {"v": 1},
            {"v": "a"},
            {"v": None},
            {"enum": {"module": __name__, "qualname": "_Color", "name": "RED"}},
            {"module": "layers.0"},
        ]
    }
    with pytest.raises(breakable_ops.UnsupportedBreak, match="not a submodule"):
        enc(_Layer(), "args[0]")
    with pytest.raises(breakable_ops.UnsupportedBreak, match="archives tensors"):
        enc(object(), "args[0]")
    with pytest.raises(breakable_ops.UnsupportedBreak, match="cpu tensor"):
        enc(torch.zeros(2), "args[0]")


def test_empty_tensor_is_rebuilt_from_its_layout():
    enc = breakable_ops._Encoder({}, [])
    t = torch.empty_strided((0, 4), (4, 1), dtype=torch.float16, device="meta")
    with pytest.raises(breakable_ops.UnsupportedBreak):
        enc(t, "args[0]")  # meta is not cuda; the layout path is checked below
    spec = {"empty": {"shape": [0, 4], "stride": [4, 1], "dtype": "float16"}}
    out = breakable_ops._decode(spec, [], {}, "cpu")
    assert out.shape == (0, 4) and out.stride() == (4, 1) and out.dtype == torch.float16


@pytest.mark.parametrize(
    "module, qualname",
    [
        ("sglang.srt.layers.radix_attention", "RadixAttention._eager_attention"),
        (
            "sglang.srt.layers.radix_linear_attention",
            "RadixLinearAttention._eager_linear_attention",
        ),
    ],
)
def test_sglang_attention_breaks_resolve_by_name(module, qualname):
    """The contract with eager_on_graph: the decorated method resolves by
    module + qualname to the very function the capture's partial closes over
    (the decorator's eager entry)."""
    obj = breakable_ops._resolve_inner(module, qualname)
    assert callable(obj)
    assert breakable_ops._inner_ref(obj) == {"module": module, "qualname": qualname}


def test_bcg_segment_files_have_their_own_manifest_partition():
    from foundry.integration.sglang.graph_ops import graph_partition

    assert graph_partition("graph_7_BCG0_t512_s3_UX_pc0.json") == "breakable:0"
    assert graph_partition("graph_9_BCG1_t512_s3_UX_pc0.json") == "breakable:1"
    assert graph_partition("graph_7_PREFILL_t512_r4_UX_pc0.json") == "prefill"
    assert graph_partition("graph_7_FULL_t8_r8_UX_pcN.json") == "decode"


# ---------------------------------------------------------------------------
# Archive (SAVE) and restore (LOAD) of whole shapes, on fakes
# ---------------------------------------------------------------------------

_BREAK_CALLS = []


def _recording_break(layer, n, *, flag):
    _BREAK_CALLS.append((layer, n, flag))


class _CapturedSegment:
    """A captured foundry graph segment: knows whether it has kernels, writes a file."""

    def __init__(self, has_nodes=True):
        self.has_nodes = has_nodes
        self.saved_as = None
        self.saved_tensors = None

    def save(self, path, output_tensors=None):
        assert self.has_nodes, "a segment without kernels must not be saved"
        self.saved_as = os.path.basename(path)
        self.saved_tensors = output_tensors
        with open(path, "w") as f:
            f.write("{}")


class _CapturedGraph:
    def __init__(self, segments, break_fns=()):
        self._segments = list(segments)
        self._break_fns = list(break_fns)


class _RestoredGraph:
    """SGLang's BreakableCUDAGraph as restore_shape fills it."""

    def __init__(self, dedup=None):
        self._segments = []
        self._break_fns = []


class _Loader:
    """The two loader calls restore uses; one output list per archived file index."""

    def __init__(self, outputs):
        self.outputs = outputs
        self.started = None
        self.finished = []

    def start_graph_builds(self, paths, num_threads=4):
        self.started = [os.path.basename(p) for p in paths]
        return self

    def finish_one_graph_load(self, pending, index):
        assert pending is self
        self.finished.append(index)
        return f"segment-file-{index}", self.outputs.get(index)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """One rank's archive directory and fresh module state, in SAVE mode."""
    from foundry import ops
    from foundry.integration.sglang.config import CUDAGraphExtensionMode
    from sglang.srt.model_executor.runner_backend_utils import breakable_cuda_graph

    cfg = SimpleNamespace(workspace_dir=str(tmp_path), mode=CUDAGraphExtensionMode.SAVE)
    state = SimpleNamespace(capture_index=0, loaded_graphs={}, prefill_graphs_restored=False)
    monkeypatch.setattr(breakable_ops, "get_config", lambda: cfg)
    monkeypatch.setattr(breakable_ops, "get_state", lambda: state)
    # Shape keys are (tokens, prefix chunks) pairs here.
    monkeypatch.setattr(breakable_ops, "_shape", lambda key: key)
    for name, value in (
        ("_scope", -1),
        ("_model", None),
        ("_module_names", {}),
        ("_saved_shapes", []),
        ("_restore", None),
        ("_restored_segments", 0),
    ):
        monkeypatch.setattr(breakable_ops, name, value)
    monkeypatch.setattr(breakable_cuda_graph, "BreakableCUDAGraph", _RestoredGraph)
    monkeypatch.setattr(ops, "init_nvshmem_for_loaded_modules", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    _BREAK_CALLS.clear()

    def load_process(outputs):
        """The same directory seen by a LOAD process; returns its loader."""
        cfg.mode = CUDAGraphExtensionMode.LOAD
        state.capture_index = 0
        monkeypatch.setattr(breakable_ops, "_scope", -1)
        loader = _Loader(outputs)
        monkeypatch.setattr(breakable_ops, "FoundryCUDAGraph", loader)
        return loader

    return SimpleNamespace(dir=tmp_path, cfg=cfg, state=state, load_process=load_process)


def _save_scope(model, shapes):
    """One prefill capture scope on SAVE: archive each (key, graph, output), write the record."""
    breakable_ops.begin_scope(model)
    entries = [breakable_ops.archive_shape(key, graph, stored) for key, graph, stored in shapes]
    breakable_ops._saved_shapes.extend(entries)
    breakable_ops.save_state(req_slots=4, has_dp_gather=False)
    return entries


def test_tensors_ride_on_the_first_segment_that_has_kernels(workspace):
    """A shape that opens with a break has an empty first segment: it is not saved,
    takes no file index, and the next segment carries the shape's tensors."""
    empty, second, third = _CapturedSegment(False), _CapturedSegment(), _CapturedSegment()
    stored = torch.zeros(2)
    (entry,) = _save_scope(_Model(), [((64, 0), _CapturedGraph([empty, second, third]), stored)])

    assert entry["segments"] == [None, second.saved_as, third.saved_as]
    assert second.saved_as == "graph_0_BCG0_t64_s1_UX_pc0.json"
    assert third.saved_as == "graph_1_BCG0_t64_s2_UX_pc0.json"
    assert entry["carrier"] == 1 and entry["num_tensors"] == 1
    assert len(second.saved_tensors) == 1 and second.saved_tensors[0] is stored
    assert third.saved_tensors is None
    assert workspace.state.capture_index == 2


def test_shape_without_any_kernel_is_refused(workspace):
    graph = _CapturedGraph([_CapturedSegment(False), _CapturedSegment(False)])
    breakable_ops.begin_scope(_Model())
    with pytest.raises(breakable_ops.UnsupportedBreak, match="captured no kernels"):
        breakable_ops.archive_shape((64, 0), graph, torch.zeros(1))


def test_restore_rebuilds_segments_breaks_and_output(workspace):
    """LOAD stands in for the capture: segments in file order with a no-op where
    SAVE had an empty one, breaks bound to this process's model and the archived
    scalars, the output taken from the carrier's restored tensors."""
    model = _Model()
    brk = _as_eager_on_graph_builds_it(_recording_break, model.layers[1], 7, flag=False)
    graph = _CapturedGraph([_CapturedSegment(False), _CapturedSegment(), _CapturedSegment()], [brk])
    _save_scope(model, [((64, 0), graph, torch.zeros(2))])

    restored_output = torch.ones(2)
    loader = workspace.load_process({0: restored_output})
    load_model = _Model()
    breakable_ops.begin_scope(load_model)
    record = breakable_ops.start_restore()
    assert loader.started == [f for f in record["shapes"][0]["segments"] if f is not None]
    restored, stored = breakable_ops.restore_shape((64, 0))
    breakable_ops.finish_restore(loop_s=0.0)

    assert isinstance(restored._segments[0], breakable_ops._EmptySegment)
    assert restored._segments[1:] == ["segment-file-0", "segment-file-1"]
    assert stored is restored_output
    (replay_break,) = restored._break_fns
    replay_break()
    assert [(load_model.layers[1], 7, False)] == _BREAK_CALLS
    assert workspace.state.loaded_graphs[("breakable", 0)] == [(restored, stored)]
    assert workspace.state.prefill_graphs_restored is True
    assert breakable_ops.restored_segment_count() == 2


def test_each_scope_keeps_its_own_record_and_files(workspace):
    """Two prefill runners in one process (target, then an EAGLE draft): the second
    scope has its own record and file names and is restored from them alone."""
    target = _CapturedGraph([_CapturedSegment()])
    draft = _CapturedGraph([_CapturedSegment(), _CapturedSegment()])
    _save_scope(_Model(), [((64, 0), target, torch.zeros(1))])
    (draft_entry,) = _save_scope(_Model(), [((64, 0), draft, torch.zeros(1))])

    assert draft_entry["segments"] == [
        "graph_1_BCG1_t64_s0_UX_pc0.json",
        "graph_2_BCG1_t64_s1_UX_pc0.json",
    ]
    assert sorted(p.name for p in workspace.dir.glob("breakable_graphs*.json")) == [
        "breakable_graphs.json",
        "breakable_graphs_1.json",
    ]

    loader = workspace.load_process({0: torch.zeros(1)})
    for scope_files in (["graph_0_BCG0_t64_s0_UX_pc0.json"], draft_entry["segments"]):
        loader.started, loader.finished = None, []
        breakable_ops.begin_scope(_Model())
        breakable_ops.start_restore()
        assert loader.started == scope_files
        breakable_ops.restore_shape((64, 0))
        breakable_ops.finish_restore(loop_s=0.0)
        assert loader.finished == list(range(len(scope_files)))


def _saved_one_shape(workspace, outputs=None):
    """An archive of one single-segment shape, opened by a LOAD process."""
    _save_scope(_Model(), [((64, 0), _CapturedGraph([_CapturedSegment()]), torch.zeros(1))])
    loader = workspace.load_process({0: torch.zeros(1)} if outputs is None else outputs)
    breakable_ops.begin_scope(_Model())
    return loader


def test_restore_refuses_an_archive_saved_without_breakable_graphs(workspace):
    workspace.load_process({})
    breakable_ops.begin_scope(_Model())
    with pytest.raises(RuntimeError, match="has no breakable prefill graphs for scope 0"):
        breakable_ops.start_restore()


@pytest.mark.parametrize("change", ["extra", "missing"])
def test_restore_refuses_segment_files_that_differ_from_the_record(workspace, change):
    _saved_one_shape(workspace)
    if change == "extra":
        (workspace.dir / "graph_5_BCG0_t128_s0_UX_pc0.json").write_text("{}")
    else:
        (workspace.dir / "graph_0_BCG0_t64_s0_UX_pc0.json").unlink()
    with pytest.raises(RuntimeError, match="record and segment files disagree"):
        breakable_ops.start_restore()


def test_restore_refuses_another_shape_than_saved_next(workspace):
    _saved_one_shape(workspace)
    breakable_ops.start_restore()
    with pytest.raises(RuntimeError, match="order mismatch"):
        breakable_ops.restore_shape((128, 0))


def test_restore_refuses_more_shapes_than_saved(workspace):
    _saved_one_shape(workspace)
    breakable_ops.start_restore()
    breakable_ops.restore_shape((64, 0))
    with pytest.raises(RuntimeError, match="asks for more"):
        breakable_ops.restore_shape((128, 0))


def test_restore_refuses_a_carrier_without_the_saved_tensors(workspace):
    _saved_one_shape(workspace, outputs={})
    breakable_ops.start_restore()
    with pytest.raises(RuntimeError, match="restored 0 tensors, archive has 1"):
        breakable_ops.restore_shape((64, 0))


def test_restore_must_cover_every_saved_shape(workspace):
    _saved_one_shape(workspace)
    breakable_ops.start_restore()
    with pytest.raises(RuntimeError, match="the capture loop restored 0"):
        breakable_ops.finish_restore(loop_s=0.0)


def test_restore_shape_needs_a_started_restore(workspace):
    workspace.load_process({})
    breakable_ops.begin_scope(_Model())
    with pytest.raises(RuntimeError, match="was not started"):
        breakable_ops.restore_shape((64, 0))
