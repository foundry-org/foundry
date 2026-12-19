# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Single-graph SAVE / LOAD round trip (1 GPU, no vLLM/SGLang).

    pytest tests/core/test_save_load.py -q -s
    pytest tests/core/test_save_load.py -k compat -q -s     # torch-compat check of a wheel

One SAVE process per workload captures a graph, replays it twice and saves it;
each LOAD process (fresh, same archive) recreates the inputs at the SAVE
addresses, restores the graph and must replay it bit for bit like SAVE.

Workloads:
  add          elementwise add; the graph is captured in (and restored into) a
               second allocation region, separate from the inputs' region
  sgemm        fp32 128x64x32 matmul into a preallocated output, cuBLAS handle on
               the capture stream; saved without output tensors (LOAD returns a bare graph)
  hgemm_nvjet  as sgemm, fp16 192x4096x192 (the shape selects an nvjet kernel on Hopper)
  compat       what foundry.ops takes from libtorch: Philox capture state (rand,
               dropout advance per replay), cuBLAS / cuBLASLt handle and workspace
               (preallocate_cublas_workspaces), linear with bias (cuBLASLt epilogue)
  events       elementwise steps separated by external event record/wait pairs,
               timing and non-timing events alternating: LOAD rebuilds the
               EventRecord/EventWait nodes with events of its own, created with the
               flags SAVE recorded (test_event_flags_archived)
  events_dropped  events, with the events destroyed after the replays and before
               save (a graph is saved after its capture's events are gone)
Load APIs: ``load`` (CUDAGraph.load) and ``builds`` (start_graph_builds +
finish_graph_loads). compat also runs LOAD with FOUNDRY_MMAP_ARCHIVE=0.
The builds path maps SAVE's layout span first (``map_saved_layout`` in
_helpers: what the sglang route's preallocate_for_load_mode does).
add, sgemm and hgemm_nvjet then change an input in place and replay once
more: the graph reads its inputs, it does not bake them.
"""

import gc
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch
from _helpers import (
    assert_bit_exact,
    load_reference,
    map_saved_layout,
    prefix_region,
    run_phase,
    save_layout,
    save_reference,
)

BASE_ADDR = 0x3F0000000000
GRAPH_BASE_ADDR = 0x3F8000000000  # add: the graph's own region
REGION_SIZE_STR = "1GB"
SEED = 1234
GRAPH_JSON = "graph.json"


@dataclass(frozen=True)
class Workload:
    names: tuple  # one per observed output
    make_inputs: Callable  # (cpu generator) -> tuple of cuda tensors
    body: Callable  # (*inputs) -> list of observed outputs
    reference: Callable  # (*inputs) -> eager value per output (None: not checked)
    save_outputs: bool = True  # False: graph.save without outputs, LOAD observes the inputs
    cublas: str | None = None  # "handle" | "workspaces"
    graph_region: bool = False
    rng: tuple = ()  # names of outputs that advance on every replay
    mutate: bool = False  # LOAD: change the first input and replay once more
    drop_events: bool = False  # SAVE: destroy the captured events before graph.save


def _add_inputs(g):
    return torch.full((100, 100), 2.0, device="cuda"), torch.full((100, 100), 3.0, device="cuda")


def _add(a, b):
    return [a + b]


def _gemm_inputs(m, k, n, dtype):
    def make(g):
        a = torch.full((m, k), 2.0, device="cuda", dtype=dtype)
        b = torch.full((k, n), 3.0, device="cuda", dtype=dtype)
        return a, b, torch.zeros(m, n, device="cuda", dtype=dtype)

    return make


def _gemm(a, b, out):
    out.copy_(a @ b)
    return [out]


def _gemm_ref(a, b, out):
    return [a @ b]


def _compat_inputs(g):
    x = torch.randn(64, 128, generator=g).cuda()
    w1 = torch.randn(128, 256, generator=g).cuda()
    x16 = x.to(torch.bfloat16)
    w2 = torch.randn(256, 128, generator=g).to(torch.bfloat16).cuda()
    b2 = torch.randn(256, generator=g).to(torch.bfloat16).cuda()
    return x, w1, x16, w2, b2


def _compat(x, w1, x16, w2, b2):
    h = torch.relu(x @ w1) * 2.0 + 1.0  # cuBLAS gemm + elementwise
    y = torch.nn.functional.linear(x16, w2, b2)  # addmm with 1-D bias: cuBLASLt epilogue
    r = torch.rand_like(x)  # Philox, offset taken from the capture state
    d = torch.nn.functional.dropout(y, p=0.5, training=True)  # fused Philox dropout
    return [h, y, r, d]


def _compat_ref(x, w1, *_):
    return [torch.relu(x @ w1) * 2.0 + 1.0, None, None, None]


EVENT_CHAIN = 8
_EVENTS = []  # captured record/wait nodes reference these: keep them alive while replaying


def _events_inputs(g):
    return (torch.full((256, 256), 1.0, device="cuda"),)


def _events_timing(i):
    return i % 2 == 0


def _events(x):
    """Elementwise steps separated by external event record/wait pairs, so the
    graph carries EventRecord/EventWait nodes that LOAD rebuilds with events of
    its own. Even steps use a timing event, odd steps a non-timing one."""
    s = torch.cuda.current_stream()
    for i in range(EVENT_CHAIN):
        x = x * 1.5 + 1.0
        ev = torch.cuda.Event(enable_timing=_events_timing(i), external=True)
        _EVENTS.append(ev)
        ev.record(s)
        s.wait_event(ev)
    return [x]


def _events_ref(x):
    for _ in range(EVENT_CHAIN):
        x = x * 1.5 + 1.0
    return [x]


WORKLOADS = {
    "add": Workload(("sum",), _add_inputs, _add, _add, graph_region=True, mutate=True),
    "sgemm": Workload(
        ("out",),
        _gemm_inputs(128, 64, 32, torch.float32),
        _gemm,
        _gemm_ref,
        save_outputs=False,
        cublas="handle",
        mutate=True,
    ),
    "hgemm_nvjet": Workload(
        ("out",),
        _gemm_inputs(192, 4096, 192, torch.float16),
        _gemm,
        _gemm_ref,
        save_outputs=False,
        cublas="handle",
        mutate=True,
    ),
    "compat": Workload(
        ("gemm_relu", "lt_linear", "rand", "dropout"),
        _compat_inputs,
        _compat,
        _compat_ref,
        cublas="workspaces",
        rng=("rand", "dropout"),
    ),
    "events": Workload(("out",), _events_inputs, _events, _events_ref),
    "events_dropped": Workload(("out",), _events_inputs, _events, _events_ref, drop_events=True),
}


def _prefix(w: Workload):
    """Identical in SAVE and LOAD: the VMM cursor and the caching allocator's
    small pool (where the per-capture seed/offset tensors land) must match."""
    import foundry as fdry

    g, stream = prefix_region(BASE_ADDR, REGION_SIZE_STR)
    inputs = w.make_inputs(g)
    with torch.cuda.stream(stream):
        if w.cublas == "handle":
            torch._C._cuda_getCurrentBlasHandle()
        elif w.cublas == "workspaces":
            fdry.preallocate_cublas_workspaces()  # cuBLAS + cuBLASLt handle and workspace
        w.body(*inputs)  # warm-up: lazy module loads, cuBLASLt heuristics
    torch.cuda.synchronize()
    if w.graph_region:
        fdry.set_allocation_region(GRAPH_BASE_ADDR, fdry.parse_size(REGION_SIZE_STR))
    return inputs


def _replay_twice(graph, outs):
    replays = []
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        replays.append([t.cpu().clone() for t in outs])
    return replays


def _check_eager(w: Workload, outs, inputs):
    for name, got, want in zip(w.names, outs, w.reference(*inputs)):
        if want is not None:
            torch.testing.assert_close(got.cpu(), want.cpu(), msg=f"{name}: replay != eager")


def _run_save(archive, workload):
    import foundry as fdry

    w = WORKLOADS[workload]
    inputs = _prefix(w)
    torch.cuda.manual_seed(SEED)  # seed + philox offset 0, as LOAD sets before its replays
    graph = fdry.CUDAGraph()
    with fdry.graph(graph):
        outs = w.body(*inputs)
    replays = _replay_twice(graph, outs)
    if w.drop_events:
        # torch.cuda.Event's destructor destroys the event; the graph is not
        # replayed after this (its record/wait nodes reference the events)
        _EVENTS.clear()
        gc.collect()
    graph.save(os.path.join(archive, GRAPH_JSON), output_tensors=outs if w.save_outputs else None)

    for name, a, b in zip(w.names, *replays):
        if name in w.rng:
            assert not torch.equal(a, b), f"{name}: RNG did not advance between replays"
        else:
            assert torch.equal(a, b), f"{name}: deterministic output changed between replays"
    _check_eager(w, replays[0], inputs)
    save_reference(archive, replays, inputs)
    save_layout(archive)
    fdry.stop_allocation_region()


def _run_load(archive, workload, load_api):
    import foundry as fdry

    w = WORKLOADS[workload]
    fdry.load_cuda_modules_and_libraries("hook_archive")
    inputs = _prefix(w)
    want = load_reference(archive, inputs)
    path = os.path.join(archive, GRAPH_JSON)
    if load_api == "load":
        result = fdry.CUDAGraph.load(path)
        if w.save_outputs:
            graph, outs = result
        else:
            assert isinstance(result, fdry.ops.CUDAGraph), f"expected a bare graph: {result!r}"
            graph, outs = result, None
    else:
        map_saved_layout(archive)
        pending = fdry.CUDAGraph.start_graph_builds([path])
        ((graph, outs),) = fdry.CUDAGraph.finish_graph_loads(pending)
    if w.save_outputs:
        outs = [outs] if isinstance(outs, torch.Tensor) else list(outs)
    else:
        assert not outs, f"saved without outputs, LOAD reconstructed {outs!r}"
        outs = [inputs[-1]]  # the preallocated output buffer
    # Only a graph that draws RNG takes (seed, offset) per replay; the others replay with no
    # extra call (foundry.ops.CUDAGraph.replay).
    assert (graph._loaded_rng is not None) == bool(w.rng), (workload, graph._loaded_rng)
    # Loaded graphs draw from torch's default generator like torch's replays: same seed and
    # offset 0 as SAVE's replays.
    torch.cuda.manual_seed(SEED)
    assert_bit_exact(_replay_twice(graph, outs), want, f"{workload} replays")

    if w.mutate:
        inputs[0].fill_(1.0)
        graph.replay()
        torch.cuda.synchronize()
        _check_eager(w, outs, inputs)
    fdry.stop_allocation_region()


CASES = [
    pytest.param(w, api, mmap, id=f"{w}-{api}" + ("" if mmap else "-no_mmap"))
    for w in WORKLOADS
    for api in ("load", "builds")
    for mmap in ((True, False) if w == "compat" else (True,))
]


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    """One SAVE per workload, shared by its LOAD cases."""
    archives = {}

    def get(workload):
        if workload not in archives:
            work = tmp_path_factory.mktemp(f"save_load_{workload}")
            run_phase(__file__, "save", work, workload)
            assert (work / "hook_archive").is_dir(), "SAVE did not pack hook_archive"
            archives[workload] = work
        return archives[workload]

    return get


@pytest.mark.parametrize("workload, load_api, mmap", CASES)
def test_load_matches_save(saved, workload, load_api, mmap):
    env = {} if mmap else {"FOUNDRY_MMAP_ARCHIVE": "0"}
    run_phase(__file__, "load", saved(workload), workload, load_api, env=env)


CU_EVENT_DEFAULT = 0x0
CU_EVENT_DISABLE_TIMING = 0x2


def _cugraph_event_flags(path):
    """{event_id: flags} from the NODE_TABLE of a .cugraph (BinaryGraphFormat.h)."""
    import struct

    data = path.read_bytes()
    assert data[:8] == b"CUGRAPH\0", f"{path}: not a .cugraph"
    num_nodes, _, _, num_sections = struct.unpack_from("<4I", data, 16)
    for i in range(num_sections):
        section_type, _, offset, _ = struct.unpack_from("<IIQQ", data, 64 + 24 * i)
        if section_type == 1:  # SECTION_NODE_TABLE
            break
    else:
        raise AssertionError(f"{path}: no node table")
    flags = {}
    for n in range(num_nodes):
        entry = offset + 168 * n
        if data[entry + 4] in (3, 4):  # NODE_EVENT_RECORD, NODE_EVENT_WAIT
            event_id, event_flags = struct.unpack_from("<iI", data, entry + 8)
            flags.setdefault(event_id, set()).add(event_flags)
    return flags


@pytest.mark.parametrize("workload", ["events", "events_dropped"])
def test_event_flags_archived(saved, workload):
    """SAVE records each event's creation flags in the JSON and the .cugraph
    that LOAD rebuilds the event nodes from."""
    import json

    archive = saved(workload) / "archive"  # run_phase: <workdir>/archive
    want = {
        i: CU_EVENT_DEFAULT if _events_timing(i) else CU_EVENT_DISABLE_TIMING
        for i in range(EVENT_CHAIN)
    }
    nodes = json.loads((archive / GRAPH_JSON).read_text())["nodes"]
    got = {}
    for node in nodes:
        if node["type"] in ("EventRecordNode", "EventWaitNode"):
            params = node["params"]
            assert "event_flags" in params, f"no event_flags recorded: {node}"
            got.setdefault(params["event_id"], set()).add(params["event_flags"])
    assert got == {i: {f} for i, f in want.items()}, f"JSON event flags {got} != {want}"
    binary = _cugraph_event_flags(archive / GRAPH_JSON.replace(".json", ".cugraph"))
    assert binary == got, f".cugraph event flags {binary} != JSON {got}"


def _edge_digest(dependencies):
    """include/EdgeDigest.h: CRC-64 (include/Crc64.h; polynomial 0x42F0E1EBA9EA3693
    reflected, initial value and final xor all ones) over the sorted edge rows."""
    import struct

    keys = ("from", "to", "from_port", "to_port", "edge_type")
    crc = 2**64 - 1
    for row in sorted(tuple(e.get(k, 0) for k in keys) for e in dependencies):
        for byte in struct.pack("<5I", *row):
            crc ^= byte
            for _ in range(8):
                crc = (crc >> 1) ^ (0xC96C5795D7870F42 if crc & 1 else 0)
    return f"{crc ^ (2**64 - 1):016x}"


@pytest.mark.parametrize("workload", ["compat", "events"])
def test_topology_key_ends_in_the_edge_digest(saved, workload):
    """SAVE appends the digest of the graph's dependency edges to topology_key,
    in the JSON and in the .cugraph."""
    import json

    archive = saved(workload) / "archive"
    root = json.loads((archive / GRAPH_JSON).read_text())
    assert root["dependencies"], "the workload has no edges"
    key = root["topology_key"]
    assert key.endswith("|E" + _edge_digest(root["dependencies"])), key
    assert key.encode() in (archive / GRAPH_JSON.replace(".json", ".cugraph")).read_bytes()


if __name__ == "__main__":
    mode, archive, *rest = sys.argv[1:]
    {"--save": _run_save, "--load": _run_load}[mode](archive, *rest)
