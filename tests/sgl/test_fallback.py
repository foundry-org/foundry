# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Fallback contract (API 2.4): outside the supported configurations a
detection point raises ``api.Unsupported``, SGLang's adapter calls
``api.deactivate`` and the engine continues natively; a SAVE that falls back
marks its archive invalid and a LOAD of it falls back too.

The scheduler process is simulated on the CPU: the config, the per-process
state and the workspace live in ``tmp_path``; the region / hook side effects
of the deactivation and the graph capture itself are recorded instead of run.

    pytest tests/sgl/test_fallback.py -v
"""

import json
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("sglang")
adapter_module = pytest.importorskip("sglang.srt.utils.foundry_adapter")

import torch  # noqa: E402
from foundry.integration.sglang import api, config, graph_ops, hooks  # noqa: E402
from foundry.integration.sglang import runtime as rt  # noqa: E402
from sglang.srt.layers.moe.token_dispatcher.base import BaseDispatcher  # noqa: E402


class _Dispatcher(BaseDispatcher):
    def dispatch(self, hidden_states, topk_output):
        raise NotImplementedError

    def combine(self, combine_input):
        raise NotImplementedError


class _NoPrebuildDispatcher(_Dispatcher):
    """A new backend that builds its buffer at the first dispatch."""


class _PendingDispatcher(_Dispatcher):
    @property
    def prebuild_pending(self):
        return True

    def prebuild(self):
        pass


class _PrebuiltDispatcher(_Dispatcher):
    def __init__(self):
        super().__init__()
        self.cache = None

    def prebuild(self):
        pass


def _model(dispatcher):
    model = torch.nn.Module()
    model.layer = torch.nn.Module()
    model.layer.dispatcher = dispatcher
    return model


class _Graph:
    resets = 0

    def reset(self):
        self.resets += 1


@pytest.fixture
def scheduler(tmp_path, monkeypatch):
    """``scheduler(mode, past_setup=True)``: this process as a Foundry
    scheduler; returns (adapter, config, calls of leave_graph_extension)."""
    monkeypatch.delenv(api.UNSUPPORTED_ENV, raising=False)
    monkeypatch.setattr(api, "_unsupported", None)
    monkeypatch.setattr(hooks, "_scope", None)
    left = []
    monkeypatch.setattr(rt, "leave_graph_extension", lambda: left.append(True))

    def make(mode, past_setup=True):
        cfg = config.CUDAGraphExtensionConfig(
            mode=config.CUDAGraphExtensionMode(mode), workspace_root=str(tmp_path / "archive")
        )
        cfg.workspace_dir = str(tmp_path / "archive" / "rank_0")
        os.makedirs(cfg.workspace_dir, exist_ok=True)
        monkeypatch.setattr(config, "_config", cfg)
        state = rt.CUDAGraphExtensionState(layout_started=True) if past_setup else None
        monkeypatch.setattr(rt, "_state", state)
        monkeypatch.setattr(api, "_active", (mode, None))
        return adapter_module._FoundryAdapterReal(api, mode, None), cfg, left

    return make


def _marker(cfg):
    path = os.path.join(cfg.workspace_root, rt._INVALID_FILE)
    assert os.path.exists(path)
    assert os.path.exists(os.path.join(cfg.workspace_dir, rt._INVALID_FILE))
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# First capture scope: the prebuild protocol
# ---------------------------------------------------------------------------


def test_dispatcher_without_prebuild_falls_back_at_the_first_scope(scheduler, monkeypatch):
    """No prebuild: Unsupported before any bootstrap, the capture loop runs
    natively once and the SAVE archive is marked invalid."""
    adapter, cfg, left = scheduler("save")
    rt.get_state().layout_started = False

    def bootstrap():
        raise AssertionError("a bootstrap ran after an unsupported capture state")

    monkeypatch.setattr(graph_ops, "bootstrap_flashinfer_tactics", lambda path: bootstrap())
    model = _model(_NoPrebuildDispatcher())
    loops = []
    with adapter.capture_scope(phase="decode", model=model):
        loops.append(adapter.capture_one(shape_key=None, forward_fn=None, pool=None, stream=None))
    assert loops == [None]
    assert not adapter.enabled
    marker = _marker(cfg)
    assert (marker["step"], marker["reason"]) == (
        "capture state",
        "_NoPrebuildDispatcher has no prebuild",
    )
    assert left == [True]
    assert config.get_graph_extension_mode() == config.CUDAGraphExtensionMode.NONE


def test_capture_state_reasons():
    assert graph_ops.capture_state_unsupported(_model(_PrebuiltDispatcher())) is None
    assert (
        graph_ops.capture_state_unsupported(_model(_PendingDispatcher()))
        == "_PendingDispatcher prebuild left state pending"
    )
    wrapper = _PrebuiltDispatcher()
    wrapper.inners = [_NoPrebuildDispatcher()]
    assert (
        graph_ops.capture_state_unsupported(_model(wrapper))
        == "_NoPrebuildDispatcher has no prebuild"
    )


# ---------------------------------------------------------------------------
# First capture scope: SAVE's FlashInfer tactics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("store", [False, True])
def test_missing_tactics_fall_back_at_the_first_scope(scheduler, monkeypatch, tmp_path, store):
    """No tuned tactics where a plain start stores them (the per-rank file, or
    a managed store without entries): Unsupported before any bootstrap, the
    capture loop runs natively and the reason says to SAVE again."""
    adapter, cfg, left = scheduler("save")
    rt.get_state().layout_started = False
    tactics = str(tmp_path / "managed" / "0123") if store else str(tmp_path / "rank_tp0.json")

    def bootstrap():
        raise AssertionError("a bootstrap ran after missing tactics")

    monkeypatch.setattr(graph_ops, "bootstrap_flashinfer_tactics", lambda path: bootstrap())
    loops = []
    with adapter.capture_scope(
        phase="decode", model=_model(_PrebuiltDispatcher()), flashinfer_tactics=tactics
    ):
        loops.append(adapter.capture_one(shape_key=None, forward_fn=None, pool=None, stream=None))
    assert loops == [None]
    assert not adapter.enabled
    marker = _marker(cfg)
    assert marker["step"] == "flashinfer tactics"
    assert tactics in marker["reason"] and "SAVE again" in marker["reason"]
    assert left == [True]


def test_a_stored_entry_passes_the_first_scope_check(scheduler, tmp_path):
    scheduler("save")
    root = tmp_path / "managed" / "0123"
    (root / "v2" / "env" / "entries").mkdir(parents=True)
    assert graph_ops.flashinfer_tactics_unsupported(str(root)) is not None
    (root / "v2" / "env" / "entries" / "a.json").write_text("{}")
    assert graph_ops.flashinfer_tactics_unsupported(str(root)) is None
    assert graph_ops.flashinfer_tactics_unsupported(None) is None


def test_load_needs_no_tactics(scheduler, tmp_path):
    scheduler("load")
    assert graph_ops.flashinfer_tactics_unsupported(str(tmp_path / "missing.json")) is None
    assert graph_ops.flashinfer_tactics_unsupported(str(tmp_path / "managed")) is None


def _report(misses):
    records = [{"status": "miss", "op": "mm_bf16", "input_shapes": ((8, 2048),)}] * misses
    return SimpleNamespace(hits=3, misses=misses, skipped=0, records=records)


def _tactics(monkeypatch, kind, where):
    monkeypatch.setattr(graph_ops, "_capture_tactics", (kind, where))
    monkeypatch.setattr(graph_ops, "_capture_lookups", {"hit": 0, "miss": 0, "skipped": 0})
    monkeypatch.setattr(graph_ops, "_scope_defaults", {"lookups": 0, "shapes": 0, "ops": []})


def test_a_decode_store_miss_refuses_the_capture(monkeypatch):
    # Catches: decode-type misses on the managed store no longer refusing
    # (archived graphs would run a default tactic where native runs a tuned one).
    _tactics(monkeypatch, "store", "/store")
    assert graph_ops.flashinfer_lookup_misses("bs8", _report(0), "target_decode") is None
    reason = graph_ops.flashinfer_lookup_misses("bs4", _report(1), "target_decode")
    assert "bs4" in reason and "mm_bf16" in reason and "SAVE again" in reason
    assert "tunes the missing decode shapes" in reason
    assert graph_ops._capture_lookups == {"hit": 6, "miss": 1, "skipped": 0}
    # Draft / verify scopes refuse too, without claiming this start tunes them.
    reason = graph_ops.flashinfer_lookup_misses("bs4", _report(1), "draft_decode")
    assert "draft_decode" in reason and "tunes the missing" not in reason
    assert "without --cuda-graph-persistence" in reason
    assert graph_ops._scope_defaults["lookups"] == 0


@pytest.mark.parametrize("kind", ["store", "file"])
def test_a_prefill_miss_keeps_the_default_tactic(monkeypatch, caplog, kind):
    # Catches: prefill misses refusing SAVE on either route (native never
    # tunes prefill-sized shapes, so no SAVE could ever archive), and a
    # per-shape warning instead of one line per scope.
    _tactics(monkeypatch, kind, "/where")
    assert graph_ops.flashinfer_lookup_misses("size=1024", _report(2), "prefill") is None
    assert graph_ops.flashinfer_lookup_misses("size=2048", _report(1), "prefill") is None
    assert "found no" not in caplog.text and "lookups not in" not in caplog.text
    graph_ops.log_flashinfer_default_lookups("prefill")
    lines = [r for r in caplog.records if "default tactic" in r.getMessage()]
    assert len(lines) == 1
    text = lines[0].getMessage()
    assert "3 lookups in 2 captured shapes" in text and "mm_bf16" in text
    assert "SGLANG_FLASHINFER_AUTOTUNE_EXTEND=1" in text
    # Reset for the next scope: nothing more to report.
    graph_ops.log_flashinfer_default_lookups("prefill")
    assert len([r for r in caplog.records if "default tactic" in r.getMessage()]) == 1


def test_a_file_decode_miss_only_warns(monkeypatch, caplog):
    # Catches: a change of the v1 (per-rank file) decode rule; a native
    # multi-rank start serves the same file-loaded tactics.
    _tactics(monkeypatch, "file", "/rank_tp0.json")
    assert graph_ops.flashinfer_lookup_misses("bs4", _report(2), "target_decode") is None
    assert "2 lookups not in /rank_tp0.json" in caplog.text


def test_captures_without_tactics_look_nothing_up(monkeypatch):
    monkeypatch.setattr(graph_ops, "_capture_tactics", None)
    with graph_ops.flashinfer_capture_lookups() as report:
        assert report is None
    assert graph_ops.flashinfer_lookup_misses("bs1", None, "prefill") is None


def _lookups_reporting(monkeypatch, misses):
    import contextlib

    @contextlib.contextmanager
    def lookups():
        yield _report(misses)

    monkeypatch.setattr(graph_ops, "flashinfer_capture_lookups", lookups)


def test_decode_scope_store_miss_falls_back(scheduler, monkeypatch):
    # Catches: the scope kind not reaching the rule (a decode capture taken
    # for prefill would be archived with a default tactic).
    adapter, cfg, _ = scheduler("save")
    _tactics(monkeypatch, "store", "/store")
    _lookups_reporting(monkeypatch, 1)
    graph = _Graph()
    monkeypatch.setattr(graph_ops, "capture_graph", lambda pool, stream, fn: (graph, fn()))
    monkeypatch.setattr(graph_ops, "save_graph", lambda *a, **kw: pytest.fail("saved"))
    with adapter.capture_scope(phase="decode", model=_model(_PrebuiltDispatcher())):
        captured = adapter.capture_one(
            shape_key=SimpleNamespace(attention_variant=None),
            forward_fn=lambda: torch.zeros(1),
            pool=None,
            stream=None,
        )
    assert captured is None and graph in hooks._discarded_graphs
    marker = _marker(cfg)
    assert marker["step"] == "capture"
    assert "target_decode" in marker["reason"] and "SAVE again" in marker["reason"]


def test_full_prefill_store_miss_warns_and_archives(scheduler, monkeypatch, caplog):
    # Catches: the Qwen3-30B-A3B-FP8 TP1 regression (a single-rank prefill
    # miss disabling every SAVE).
    import sglang.srt.runtime_context as runtime_context

    adapter, cfg, _ = scheduler("save")
    _tactics(monkeypatch, "store", "/store")
    _lookups_reporting(monkeypatch, 2)
    dp = SimpleNamespace(prefill_graph_has_dp_gather=False)
    monkeypatch.setattr(runtime_context, "get_flags", lambda: SimpleNamespace(dp=dp))
    monkeypatch.setattr(hooks, "_prefill_backend_is_breakable", lambda: False)
    monkeypatch.setattr(rt, "log_alloc_offset", lambda label: None)
    monkeypatch.setattr(graph_ops, "capture_graph", lambda pool, stream, fn: (_Graph(), fn()))
    saved, recorded = [], []
    monkeypatch.setattr(graph_ops, "save_graph", lambda *a, **kw: saved.append(a))
    monkeypatch.setattr(graph_ops, "save_prefill_graph_state", lambda **kw: recorded.append(kw))
    with adapter.capture_scope(
        phase="prefill", model=_model(_PrebuiltDispatcher()), req_slots=1
    ):
        captured = adapter.capture_one(
            shape_key=SimpleNamespace(attention_variant=None),
            forward_fn=lambda: torch.zeros(1),
            pool=None,
            stream=None,
        )
    assert captured is not None and len(saved) == 1 and len(recorded) == 1
    assert adapter.enabled
    assert not os.path.exists(os.path.join(cfg.workspace_root, rt._INVALID_FILE))
    lines = [r for r in caplog.records if "default tactic" in r.getMessage()]
    assert len(lines) == 1 and "prefill scope: 2 lookups" in lines[0].getMessage()


# ---------------------------------------------------------------------------
# SAVE captures: attributes created inside the capture
# ---------------------------------------------------------------------------


def test_attribute_created_during_capture_discards_the_graph(scheduler, monkeypatch):
    """The capture that creates dispatcher state falls back: its graph is kept
    aside and not saved, the attributes are back to absent / None (the native
    warmup rebuilds them), and the archive is marked invalid."""
    adapter, cfg, _ = scheduler("save")
    graph = _Graph()
    monkeypatch.setattr(graph_ops, "capture_graph", lambda pool, stream, fn: (graph, fn()))

    def not_saved(*args, **kwargs):
        raise AssertionError("a graph that created state was saved")

    monkeypatch.setattr(graph_ops, "save_graph", not_saved)
    dispatcher = _PrebuiltDispatcher()

    def forward():
        dispatcher.cache = torch.zeros(1)
        dispatcher.lazy_buffer = torch.zeros(1)
        return torch.zeros(1)

    with adapter.capture_scope(phase="decode", model=_model(dispatcher)):
        captured = adapter.capture_one(
            shape_key=SimpleNamespace(attention_variant=None),
            forward_fn=forward,
            pool=None,
            stream=None,
        )
    assert captured is None
    # Kept alive, not reset: the pool's only graph would drop its use count to 0.
    assert graph.resets == 0 and graph in hooks._discarded_graphs
    assert dispatcher.cache is None and "lazy_buffer" not in vars(dispatcher)
    marker = _marker(cfg)
    assert marker["step"] == "capture"
    assert "_PrebuiltDispatcher.cache" in marker["reason"]
    assert "_PrebuiltDispatcher.lazy_buffer" in marker["reason"]


def test_capture_that_creates_nothing_is_saved(scheduler, monkeypatch):
    adapter, cfg, _ = scheduler("save")
    monkeypatch.setattr(graph_ops, "capture_graph", lambda pool, stream, fn: (_Graph(), fn()))
    saved = []
    monkeypatch.setattr(graph_ops, "save_graph", lambda *args, **kwargs: saved.append(args))
    monkeypatch.setattr(graph_ops, "save_decode_graph_state", lambda kind: None)
    monkeypatch.setattr(graph_ops, "save_graph_manifest", lambda: None)
    monkeypatch.setattr(graph_ops, "pack_fatbins", lambda: None)
    monkeypatch.setattr(rt, "record_region_layout", lambda: 0)
    monkeypatch.setattr(rt, "log_alloc_offset", lambda label: None)
    with adapter.capture_scope(phase="decode", model=_model(_PrebuiltDispatcher())):
        captured = adapter.capture_one(
            shape_key=SimpleNamespace(attention_variant=None),
            forward_fn=lambda: torch.zeros(1),
            pool=None,
            stream=None,
        )
    assert captured is not None and len(saved) == 1
    assert adapter.enabled
    assert not os.path.exists(os.path.join(cfg.workspace_root, rt._INVALID_FILE))


def _breakable_scope(monkeypatch):
    """The prefill scope with the breakable backend, without SGLang's runtime
    context or a device."""
    import sglang.srt.runtime_context as runtime_context

    dp = SimpleNamespace(prefill_graph_has_dp_gather=False)
    monkeypatch.setattr(runtime_context, "get_flags", lambda: SimpleNamespace(dp=dp))
    monkeypatch.setattr(hooks, "_prefill_backend_is_breakable", lambda: True)
    monkeypatch.setattr(rt, "log_alloc_offset", lambda label: None)


def test_breakable_capture_that_creates_state_falls_back(scheduler, monkeypatch):
    """As for full graphs: the breakable shape whose capture created
    dispatcher state is not archived, its graph is kept aside, the attributes
    are reset, the scope writes no record and the backend captures natively."""
    from foundry.integration.sglang import breakable_ops

    adapter, cfg, _ = scheduler("save")
    _breakable_scope(monkeypatch)
    recorded = []
    monkeypatch.setattr(breakable_ops, "save_state", lambda **kw: recorded.append(kw))
    graph = _Graph()
    dispatcher = _PrebuiltDispatcher()

    def capture(**kwargs):
        dispatcher.cache = torch.zeros(1)
        return graph, torch.zeros(1)

    key = SimpleNamespace(size=8, variant_label=None, attention_variant=None)
    with adapter.capture_scope(phase="prefill", model=_model(dispatcher), req_slots=1):
        captured = adapter.capture_one_breakable(shape_key=key, capture=capture)
    assert captured is None
    assert graph.resets == 0 and graph in hooks._discarded_graphs
    assert dispatcher.cache is None
    assert recorded == []
    marker = _marker(cfg)
    assert marker["step"] == "capture"
    assert "_PrebuiltDispatcher.cache" in marker["reason"]


def test_breakable_break_foundry_cannot_archive_falls_back(scheduler, monkeypatch):
    """A break Foundry cannot archive (here a closure that is not a
    functools.partial) goes through the capture vote like created state: the
    shape is not archived, its graph is kept aside and the backend captures
    natively, instead of an UnsupportedBreak error at SAVE."""
    from foundry.integration.sglang import breakable_ops

    adapter, cfg, _ = scheduler("save")
    _breakable_scope(monkeypatch)
    recorded = []
    monkeypatch.setattr(breakable_ops, "save_state", lambda **kw: recorded.append(kw))
    graph = _Graph()
    graph._break_fns = [lambda: None]

    def capture(**kwargs):
        return graph, torch.zeros(1)

    key = SimpleNamespace(size=8, variant_label=None, attention_variant=None)
    with adapter.capture_scope(phase="prefill", model=_model(_PrebuiltDispatcher()), req_slots=1):
        captured = adapter.capture_one_breakable(shape_key=key, capture=capture)
    assert captured is None
    assert graph.resets == 0 and graph in hooks._discarded_graphs
    assert recorded == []
    marker = _marker(cfg)
    assert marker["step"] == "capture"
    assert "not a functools.partial" in marker["reason"]


def test_breakable_attention_variant_falls_back_before_capture(scheduler, monkeypatch):
    adapter, cfg, _ = scheduler("save")
    _breakable_scope(monkeypatch)

    def capture(**kwargs):
        raise AssertionError("an attention graph variant was captured")

    key = SimpleNamespace(size=8, variant_label=None, attention_variant="dual")
    with adapter.capture_scope(phase="prefill", model=_model(_PrebuiltDispatcher()), req_slots=1):
        captured = adapter.capture_one_breakable(shape_key=key, capture=capture)
    assert captured is None
    assert "graph variant" in _marker(cfg)["reason"]


def test_breakable_segment_capture_refusal_falls_back(scheduler, monkeypatch):
    """A segment capture Foundry refuses (CaptureUnsupported from its capture_end)
    takes the capture vote, also when SGLang's capture __exit__ replaced the refusal
    with its own error (the refusal is that error's context); the exception, and with
    it the partial capture, is kept aside."""
    from foundry.graph import CaptureUnsupported
    from foundry.integration.sglang import breakable_ops

    adapter, cfg, _ = scheduler("save")
    _breakable_scope(monkeypatch)
    recorded = []
    monkeypatch.setattr(breakable_ops, "save_state", lambda **kw: recorded.append(kw))

    def capture(**kwargs):
        try:
            raise CaptureUnsupported("foundry capture: unsupported: test refusal")
        except CaptureUnsupported:
            raise AttributeError("second capture_end of the same segment")  # noqa: B904

    key = SimpleNamespace(size=8, variant_label=None, attention_variant=None)
    with adapter.capture_scope(phase="prefill", model=_model(_PrebuiltDispatcher()), req_slots=1):
        captured = adapter.capture_one_breakable(shape_key=key, capture=capture)
    assert captured is None
    assert isinstance(hooks._discarded_graphs[-1], AttributeError)
    assert recorded == []
    marker = _marker(cfg)
    assert marker["step"] == "capture"
    assert "foundry capture: unsupported: test refusal" in marker["reason"]


def test_breakable_other_capture_error_is_not_a_fallback(scheduler, monkeypatch):
    adapter, cfg, _ = scheduler("save")
    _breakable_scope(monkeypatch)

    def capture(**kwargs):
        raise ValueError("a bug in the capture body")

    key = SimpleNamespace(size=8, variant_label=None, attention_variant=None)
    with pytest.raises(ValueError, match="a bug in the capture body"):
        with adapter.capture_scope(
            phase="prefill", model=_model(_PrebuiltDispatcher()), req_slots=1
        ):
            adapter.capture_one_breakable(shape_key=key, capture=capture)


class _Segment:
    def __init__(self, error=None):
        self.error = error
        self.saved = []

    def save(self, path, output_tensors=None):
        if self.error is not None:
            raise self.error
        self.saved.append(os.path.basename(path))


def test_breakable_segment_save_refusal_falls_back(scheduler, monkeypatch):
    """A segment save Foundry refuses (e.g. an RNG pair outside the recorded
    allocations) runs before the vote: the shape falls back on every rank instead
    of crashing SAVE (peers would wait in the vote's collective)."""
    from foundry.graph import CaptureUnsupported
    from foundry.integration.sglang import breakable_ops

    adapter, cfg, _ = scheduler("save")
    _breakable_scope(monkeypatch)
    recorded = []
    monkeypatch.setattr(breakable_ops, "save_state", lambda **kw: recorded.append(kw))
    graph = _Graph()
    graph._break_fns = []
    first = _Segment()
    refusal = CaptureUnsupported(
        "foundry save: unsupported: the default generator's capture RNG buffer 0x7f0000000000 "
        "is not inside a driver allocation recorded in the window of this graph"
    )
    graph._segments = [first, _Segment(refusal), _Segment()]

    def capture(**kwargs):
        return graph, torch.zeros(1)

    key = SimpleNamespace(size=8, variant_label=None, attention_variant=None)
    with adapter.capture_scope(phase="prefill", model=_model(_PrebuiltDispatcher()), req_slots=1):
        captured = adapter.capture_one_breakable(shape_key=key, capture=capture)
    assert captured is None
    assert first.saved and graph._segments[2].saved == []  # capture order, stops at the refusal
    assert graph in hooks._discarded_graphs
    assert recorded == []
    marker = _marker(cfg)
    assert marker["step"] == "capture"
    assert "capture RNG buffer" in marker["reason"]


def test_breakable_empty_segment_without_allocation_is_kept_empty(scheduler, monkeypatch):
    """The common path: a segment without kernels whose window allocated nothing is
    not archived (None in the record) and replays as a no-op."""
    from foundry.integration.sglang import breakable_ops

    adapter, cfg, _ = scheduler("save")
    _breakable_scope(monkeypatch)
    monkeypatch.setattr(breakable_ops, "save_state", lambda **kw: None)
    monkeypatch.setattr(breakable_ops, "_saved_shapes", [])
    graph = _Graph()
    graph._break_fns = []
    empty = RuntimeError("Graph hasn't been captured yet or has no nodes")
    graph._segments = [_Segment(), _Segment(empty), _Segment()]

    def capture(**kwargs):
        return graph, torch.zeros(1)

    key = SimpleNamespace(size=8, variant_label=None, attention_variant=None)
    with adapter.capture_scope(phase="prefill", model=_model(_PrebuiltDispatcher()), req_slots=1):
        captured = adapter.capture_one_breakable(shape_key=key, capture=capture)
    assert captured is not None
    entry = breakable_ops._saved_shapes[-1]
    assert entry["segments"][1] is None and entry["carrier"] == 0
    assert entry["segments"][0] and entry["segments"][2]
    assert isinstance(graph._segments[1], breakable_ops._EmptySegment)
    assert not os.path.exists(os.path.join(cfg.workspace_root, rt._INVALID_FILE))


def test_breakable_store_miss_warns_and_archives(scheduler, monkeypatch, caplog):
    """The segments capture inside the FlashInfer replay-lookup context, as
    full graphs do. A native start does not tune prefill-sized shapes, so a
    lookup the managed store cannot serve keeps FlashInfer's default tactic:
    the shape is archived and the scope logs one warning.
    Catches: the Qwen3-30B-A3B-FP8 TP1 + breakable regression (a prefill
    miss voting a capture fallback, so no SAVE could ever archive)."""
    import contextlib

    from foundry.integration.sglang import breakable_ops

    adapter, cfg, _ = scheduler("save")
    _breakable_scope(monkeypatch)
    monkeypatch.setattr(graph_ops, "_capture_tactics", ("store", "/store"))
    monkeypatch.setattr(graph_ops, "_capture_lookups", {"hit": 0, "miss": 0, "skipped": 0})
    monkeypatch.setattr(graph_ops, "_scope_defaults", {"lookups": 0, "shapes": 0, "ops": []})
    inside = []

    @contextlib.contextmanager
    def lookups():
        inside.append(True)
        yield _report(1)
        inside.append(False)

    monkeypatch.setattr(graph_ops, "flashinfer_capture_lookups", lookups)
    archived = []
    entry = {"segments": [], "tokens": 8, "chunks": 1, "breaks": [], "num_tensors": 0}

    def archive(*a):
        archived.append(a)
        return entry

    monkeypatch.setattr(breakable_ops, "archive_shape", archive)
    recorded = []
    monkeypatch.setattr(breakable_ops, "save_state", lambda **kw: recorded.append(kw))
    graph = _Graph()
    graph._segments = []

    def capture(**kwargs):
        assert inside == [True]
        return graph, torch.zeros(1)

    key = SimpleNamespace(size=8, variant_label=None, attention_variant=None)
    with adapter.capture_scope(phase="prefill", model=_model(_PrebuiltDispatcher()), req_slots=1):
        captured = adapter.capture_one_breakable(shape_key=key, capture=capture)
    assert captured is not None and len(archived) == 1 and len(recorded) == 1
    assert adapter.enabled
    assert not os.path.exists(os.path.join(cfg.workspace_root, rt._INVALID_FILE))
    lines = [r for r in caplog.records if "default tactic" in r.getMessage()]
    assert len(lines) == 1
    assert "prefill scope: 1 lookups in 1 captured shapes" in lines[0].getMessage()


# ---------------------------------------------------------------------------
# LOAD of an invalid archive
# ---------------------------------------------------------------------------


def test_load_of_an_invalid_archive_falls_back_before_setup(scheduler, monkeypatch):
    adapter, cfg, _ = scheduler("save")
    rt.mark_archive_invalid("capture state", "_NoPrebuildDispatcher has no prebuild")
    adapter, cfg, left = scheduler("load", past_setup=False)
    from sglang.srt import runtime_context

    parallel = SimpleNamespace(
        tp_rank=0, pp_rank=0, dp_rank=None, tp_size=1, pp_size=1, attn_dp_enabled=False
    )
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: parallel)

    def setup(*args, **kwargs):
        raise AssertionError("LOAD set up an invalid archive")

    monkeypatch.setattr(hooks, "_disable_dynamo", setup)
    monkeypatch.setattr(hooks, "_before_distributed_init", setup)
    adapter.before_parallel_init("cuda")
    assert not adapter.enabled
    assert adapter.replay_saved_memory_pool_config() is None
    assert left == []  # nothing was set up


# ---------------------------------------------------------------------------
# After the fallback
# ---------------------------------------------------------------------------


def test_every_call_is_a_no_op_after_deactivate(scheduler, monkeypatch, tmp_path):
    _, cfg, _ = scheduler("save")
    api.deactivate(step="capture state", reason="test")
    assert api.replay_saved_memory_pool_config() is None
    api.record_memory_pool_config(SimpleNamespace())
    assert not os.path.exists(os.path.join(cfg.workspace_dir, "warmup_state.json"))
    loops = []
    with api.capture_scope("decode", model=_model(_NoPrebuildDispatcher())):
        loops.append(1)
    assert loops == [1]
    preload = os.environ.get("LD_PRELOAD")
    with api.configure_subprocess(None):
        assert json.loads(os.environ[api.UNSUPPORTED_ENV]) == ["capture state", "test", False]
        assert os.environ.get("LD_PRELOAD") == preload
    assert api.UNSUPPORTED_ENV not in os.environ


def test_a_child_of_a_fallen_back_launcher_falls_back_at_activation(monkeypatch):
    monkeypatch.setenv(api.UNSUPPORTED_ENV, json.dumps(["server args", "LoRA", False]))
    with pytest.raises(api.Unsupported) as info:
        api.activate(mode="save")
    assert (info.value.step, info.value.reason, info.value.inherited) == (
        "server args",
        "LoRA",
        True,
    )


# ---------------------------------------------------------------------------
# Rank agreement
# ---------------------------------------------------------------------------


def test_every_rank_falls_back_when_one_is_unsupported(monkeypatch):
    """A rank without a reason of its own still raises, naming the other
    rank's reason; with no reason anywhere nothing is gathered."""
    import torch.distributed as dist
    from sglang.srt.distributed import parallel_state as ps

    gathered = []
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *args, **kwargs: 2)
    monkeypatch.setattr(
        ps, "get_world_group", lambda: SimpleNamespace(cpu_group=None, world_size=2)
    )

    def all_gather_object(out, obj, group=None):
        gathered.append(obj)
        out[:] = [None, "_NoPrebuildDispatcher has no prebuild"]

    monkeypatch.setattr(dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: t.fill_(1))
    with pytest.raises(api.Unsupported, match=r"has no prebuild \(found on rank 1\)"):
        graph_ops.agree_unsupported("capture state", None)
    assert gathered == [None]

    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: t.fill_(0))
    gathered.clear()
    graph_ops.agree_unsupported("capture state", None)
    assert gathered == []
