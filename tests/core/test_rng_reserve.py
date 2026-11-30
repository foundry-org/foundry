# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""foundry.reserve_rng_pool() and the capture-context edge cases around it (1 GPU).

pytest tests/core/test_rng_reserve.py -q -s
"""

import sys

import pytest
import torch
from _helpers import assert_bit_exact, prefix_region, run_phase

BASE_ADDR = 0x3F0000000000


def _region():
    import foundry as fdry

    torch.cuda.init()
    torch.cuda.set_device(0)
    fdry.set_allocation_region(BASE_ADDR, fdry.parse_size("1GB"))
    return fdry


def _generator_unchanged(archive):
    """The generator-contract check in reserve_rng_pool leaves the draws unchanged."""
    fdry = _region()
    torch.cuda.manual_seed(7)
    torch.rand(3, device="cuda")
    want = torch.rand(16, device="cuda").cpu()
    torch.cuda.manual_seed(7)
    torch.rand(3, device="cuda")
    fdry.reserve_rng_pool()
    got = torch.rand(16, device="cuda").cpu()
    assert torch.equal(got, want), "reserve_rng_pool changed the default generator's draws"
    fdry.reserve_rng_pool()  # second call: no-op
    print("OUTCOME ok", flush=True)


def _reserve_after_capture(archive):
    fdry = _region()
    x = torch.zeros(8, device="cuda")
    g = fdry.CUDAGraph()
    with fdry.graph(g):
        x.add_(1.0)
    try:
        fdry.reserve_rng_pool()
    except fdry.CaptureUnsupported as e:
        print(f"OUTCOME refused: {e}", flush=True)
        return
    print("OUTCOME reserved", flush=True)


def _stream_after_refused_begin(archive):
    """A capture_begin refused by Foundry leaves the caller's current stream in place."""
    fdry = _region()
    fdry.reserve_rng_pool()
    before = torch.cuda.current_stream()
    torch.cuda.get_allocator_backend = lambda: "cudaMallocAsync"
    g = fdry.CUDAGraph()
    try:
        with fdry.graph(g):
            pass
    except fdry.CaptureUnsupported as e:
        print(f"refused: {e}", flush=True)
    after = torch.cuda.current_stream()
    assert after == before, f"current stream {after} after the refusal, was {before}"
    print("OUTCOME ok", flush=True)


def _save_out_of_order(archive):
    """Two captures whose windows allocate nothing, saved in reverse capture order."""
    import os

    fdry = _region()
    fdry.reserve_rng_pool()
    x = torch.zeros(8, device="cuda")
    g0 = fdry.CUDAGraph()
    with fdry.graph(g0):
        y = x + 1.0
    g0.save(os.path.join(archive, "g0.json"), output_tensors=y)
    ga, gb = fdry.CUDAGraph(), fdry.CUDAGraph()
    with fdry.graph(ga, pool=g0.pool()):
        x.add_(1.0)
    with fdry.graph(gb, pool=g0.pool()):
        x.mul_(1.0)
    gb.save(os.path.join(archive, "gb.json"))
    try:
        ga.save(os.path.join(archive, "ga.json"))
    except fdry.CaptureUnsupported as e:
        print(f"OUTCOME refused: {e}", flush=True)
        return
    print("OUTCOME saved", flush=True)


def _save_empty(archive, reserve):
    """A capture without kernels (a breakable prefill segment between back-to-back breaks).
    Its window allocated driver memory (no reserve: it creates the RNG pool's first segment):
    refused at capture end, and every later capture is refused (LOAD cannot reproduce the
    allocation). Allocated nothing (reserve, after a first capture): adopted, not archivable."""
    import os

    fdry = _region()
    if reserve:
        fdry.reserve_rng_pool()
        x = torch.zeros(8, device="cuda")
        g0 = fdry.CUDAGraph()  # the first capture runs the RNG self-test
        with fdry.graph(g0):
            x.add_(1.0)
        g0.save(os.path.join(archive, "g0.json"))
    g = fdry.CUDAGraph()
    try:
        with fdry.graph(g):
            pass
    except fdry.CaptureUnsupported as e:
        try:
            with fdry.graph(fdry.CUDAGraph()):
                pass
        except fdry.CaptureUnsupported as later:
            print(f"OUTCOME refused: {e}\nNEXT refused: {later}", flush=True)
            return
        print(f"OUTCOME refused: {e}\nNEXT captured", flush=True)
        return
    try:
        g.save(os.path.join(archive, "empty.json"))
    except fdry.CaptureUnsupported as e:
        print(f"OUTCOME save refused: {e}", flush=True)
        return
    except RuntimeError as e:
        print(f"OUTCOME not archived: {e}", flush=True)
        return
    print("OUTCOME saved", flush=True)


CASES = {
    "generator_unchanged": _generator_unchanged,
    "reserve_after_capture": _reserve_after_capture,
    "stream_after_refused_begin": _stream_after_refused_begin,
    "save_out_of_order": _save_out_of_order,
    "save_empty_allocating": lambda archive: _save_empty(archive, reserve=False),
    "save_empty_reserved": lambda archive: _save_empty(archive, reserve=True),
}


@pytest.mark.parametrize(
    "case, want",
    [
        ("generator_unchanged", ["OUTCOME ok"]),
        (
            "reserve_after_capture",
            ["OUTCOME refused: foundry capture: unsupported: reserve_rng_pool()"],
        ),
        ("stream_after_refused_begin", ["OUTCOME ok"]),
        (
            "save_out_of_order",
            ["OUTCOME refused: foundry save: unsupported: capture #1 saved after capture #2"],
        ),
        (
            "save_empty_allocating",
            [
                "OUTCOME refused: foundry capture: unsupported: the capture has no kernels, but "
                "its record window allocated",
                "NEXT refused: foundry capture: unsupported: an earlier capture of this process "
                "ended without being saved",
            ],
        ),
        (
            "save_empty_reserved",
            ["OUTCOME not archived: Graph hasn't been captured yet or has no nodes"],
        ),
    ],
)
def test_reserve_and_edges(tmp_path, case, want):
    out = run_phase(__file__, "run", tmp_path, case)
    for w in want:
        assert w in out, out[-2000:]


# An empty capture whose window allocated nothing, between two graphs (as a breakable
# prefill segment between back-to-back breaks): it leaves no trace, so the RNG graph after
# it saves and LOAD (which never sees the empty capture) reproduces SAVE's replays.
SEED = 4321


def _rng_body(x):
    y = x * 2.0 + 1.0
    return [torch.nn.functional.dropout(y, p=0.5, training=True), torch.rand_like(x)]


def _empty_between_prefix():
    g, stream = prefix_region(BASE_ADDR, "1GB")
    x = torch.randn(64, 128, generator=g).cuda()
    with torch.cuda.stream(stream):
        _rng_body(x)  # warm-up on the capture stream
    torch.cuda.synchronize()
    return x


def _empty_between_replays(graphs, outs):
    torch.cuda.manual_seed(SEED)
    got = []
    for _ in range(2):
        for g in graphs:
            g.replay()
        torch.cuda.synchronize()
        got.append([t.cpu().clone() for o in outs for t in o])
    return got


def _empty_between_save(archive):
    import os

    import foundry as fdry

    x = _empty_between_prefix()
    g0 = fdry.CUDAGraph()
    with fdry.graph(g0):
        o0 = [x * 3.0]
    empty = fdry.CUDAGraph()
    with fdry.graph(empty):
        pass
    g1 = fdry.CUDAGraph()
    with fdry.graph(g1):
        o1 = _rng_body(x)
    replays = _empty_between_replays([g0, g1], [o0, o1])
    g0.save(os.path.join(archive, "g0.json"), output_tensors=o0)
    try:  # in capture order, as the breakable path saves its segments
        empty.save(os.path.join(archive, "empty.json"))
    except fdry.CaptureUnsupported:
        raise
    except RuntimeError as e:
        assert "has no nodes" in str(e), e
    else:
        raise AssertionError("a graph without kernels was saved")
    g1.save(os.path.join(archive, "g1.json"), output_tensors=o1)
    torch.save({"replays": replays}, os.path.join(archive, "ref.pt"))
    fdry.stop_allocation_region()
    print("OUTCOME saved", flush=True)


def _empty_between_load(archive):
    import os

    import foundry as fdry

    fdry.load_cuda_modules_and_libraries("hook_archive")
    _empty_between_prefix()
    ref = torch.load(os.path.join(archive, "ref.pt"))
    outs = []
    graphs = []
    for name in ("g0.json", "g1.json"):
        g, o = fdry.CUDAGraph.load(os.path.join(archive, name))
        graphs.append(g)
        outs.append([o] if isinstance(o, torch.Tensor) else list(o))
    assert_bit_exact(_empty_between_replays(graphs, outs), ref["replays"], "replays")
    fdry.stop_allocation_region()
    print("OUTCOME loaded", flush=True)


def test_empty_capture_between_graphs_loads(tmp_path):
    assert "OUTCOME saved" in run_phase(__file__, "save", tmp_path, "empty_between")
    assert "OUTCOME loaded" in run_phase(__file__, "load", tmp_path, "empty_between")


if __name__ == "__main__":
    mode, archive, case = sys.argv[1:]
    if mode == "--save":
        _empty_between_save(archive)
    elif mode == "--load":
        _empty_between_load(archive)
    else:
        CASES[case](archive)
