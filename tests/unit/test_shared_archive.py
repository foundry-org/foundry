# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Shared rank-bound archives (foundry.shared_archive) on synthetic SAVE workspaces, CPU only.

The end-to-end cases also apply the planned patches with include/ParamPatch.h (compiled into
tests/unit/csrc/param_patch_driver.cpp; skipped without a C++ compiler) and compare the bytes
with the rank's own archive.

    pytest tests/unit/test_shared_archive.py -q
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import struct
from pathlib import Path

import pytest
from _cugraph_helpers import (
    build_param_patch_driver,
    cugraph,
    empty,
    kernel,
    run_param_patch_driver,
    section,
    u32,
)
from foundry import shared_archive as sa
from foundry.shared_archive import Refused

DISPATCH = "_ZN7deep_ep6legacy12internode_ll8dispatchILb0EEEvPv"
COMBINE = "_ZN7deep_ep6legacy12internode_ll7combineILb0EEEvPv"
INDEXING = "_ZN2at6native44_GLOBAL__N__b23ef953_11_Indexing_cu_index_kernel"
NVJET = "nvjet_sm100_tst_64x8_64x16_2x1_v_bz_TNN"
WORLD = 4


def dispatch_params(rank, layout="upstream"):
    """DeepEP LL dispatch: upstream DeepEP has (..., rank, num_ranks, ...) at 21, 22; sgl-deep-ep
    has an extra x_global_scale pointer at 8, so the rank is at 22."""
    ps = [u32(100 + j) for j in range(21)] + [u32(rank), u32(WORLD)]
    if layout == "sgl":
        ps.insert(8, struct.pack("<Q", 0x7F0000001000))
    return ps


def graph(rank, layout="upstream", noise=0, extra_rank_word=False, grid_rank=False):
    combine = [u32(200 + j) for j in range(19)] + [u32(rank), u32(WORLD)]
    if extra_rank_word:
        combine[3] = u32(rank)
    idx = kernel(INDEXING, [u32(7), u32(noise), u32(9)])
    nodes = [
        kernel(DISPATCH, dispatch_params(rank, layout)),
        kernel(NVJET, [struct.pack("<Q", 0xAAAA), struct.pack("<Q", 0x1111)], arg_buffer=True),
        empty(),
        idx,
        kernel(COMBINE, combine),
        kernel(DISPATCH, dispatch_params(rank, layout)),
    ]
    data = cugraph(nodes)
    if grid_rank:  # a launch dimension that depends on the rank: outside every parameter
        b = bytearray(data)
        struct.pack_into("<I", b, section(data, 1)[0] + 168 * 1 + 8 + 12, 7 + rank)
        data = bytes(b)
    return data


def save(ws: Path, noise_seed=0, config=None, **kw) -> Path:
    """A SAVE workspace: rank_<r>/ with two graphs, their JSON twins and a shared file."""
    for r in range(WORLD):
        d = ws / f"rank_{r}"
        (d / "sub").mkdir(parents=True, exist_ok=True)
        for i in range(2):
            (d / f"graph_{i}.cugraph").write_bytes(graph(r, noise=noise_seed * 10 + r, **kw))
            (d / f"graph_{i}.json").write_text(json.dumps({"rank": r}))
        (d / "sub" / "warmup_state.json").write_text("{}")
        if config is not None:
            (d / "rank_config.json").write_text(json.dumps({"rank": r, **config}))
    return ws


def noise_file(tmp_path: Path) -> str:
    """The Indexing node (node 3) of both graphs: a word that differs between SAVEs."""
    p = tmp_path / "noise.json"
    sa.write_noise(str(p), [(f"graph_{i}.cugraph", 3, 1, 0) for i in range(2)], source="test")
    return str(p)


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    drv = build_param_patch_driver(tmp_path_factory.mktemp("drv"))
    if drv is None:
        pytest.skip("no C++ compiler")
    return drv


# --- derive ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("metadata", [False, True])
def test_no_graphs_refused(tmp_path, metadata):
    for rank in range(2):
        d = tmp_path / f"rank_{rank}"
        d.mkdir()
        if metadata:
            (d / "layout.json").write_text("{}")
    with pytest.raises(Refused, match="no .cugraph"):
        sa.derive(str(tmp_path))
    with pytest.raises(Refused, match="no .cugraph"):
        sa.bind_declared(str(tmp_path / "rank_0"), [], range(2))


@pytest.mark.parametrize(
    "data, reason",
    [
        (cugraph([], version=2), "unsupported .cugraph version 2"),
        (cugraph([], version=4), "unsupported .cugraph version 4"),
        (b"truncated", "truncated .cugraph"),
        (bytes(64), "not a .cugraph"),
    ],
)
def test_bad_graph_raises_refused(tmp_path, data, reason):
    for rank in range(2):
        d = tmp_path / f"rank_{rank}"
        d.mkdir()
        (d / "bad.cugraph").write_bytes(data)
    with pytest.raises(Refused, match=reason):
        sa.derive(str(tmp_path))
    with pytest.raises(Refused, match=reason):
        sa.bind_declared(str(tmp_path / "rank_0"), [], range(2))


def test_param_data_must_contain_the_full_value(tmp_path):
    data = bytearray(cugraph([kernel("ordinary", [u32(0)])]))
    struct.pack_into("<I", data, section(data, 3)[0] + 4, 4096)
    (tmp_path / "bad.cugraph").write_bytes(data)
    with pytest.raises(Refused, match="param 0: out of range"):
        sa.bind_declared(str(tmp_path), [], range(2))


@pytest.mark.parametrize("stored", [288, 416])
def test_partial_nccl_argument_buffer(tmp_path, driver, stored):
    # The last stored word is patchable. The next word belongs to a different node.
    for rank in range(2):
        d = tmp_path / f"rank_{rank}"
        d.mkdir()
        data = bytearray(
            cugraph(
                [
                    kernel("ncclKernel", [bytes(stored - 4) + u32(rank)], arg_buffer=True),
                    kernel("next", [u32(0)], arg_buffer=True),
                ]
            )
        )
        struct.pack_into("<I", data, section(data, 3)[0] + 4, 4096)
        (d / "graph.cugraph").write_bytes(data)

    canonical = tmp_path / "rank_0"
    decl = sa.RankArgument("rank", ("ncclKernel",), param=0, offset=stored - 4)
    binding = sa.derive(str(tmp_path), [decl])
    assert binding["sites"] == sa.bind_declared(str(canonical), [decl], range(2))["sites"]
    path = tmp_path / sa.BINDING_FILE
    pin = sa.write_binding(str(path), binding)
    patches = sa.plan(str(path), str(canonical), 1, pin=pin)
    src = canonical / "graph.cugraph"
    assert run_param_patch_driver(driver, src, tmp_path / "out", patches) == (
        "OK 1",
        (tmp_path / "rank_1" / src.name).read_bytes(),
    )

    with pytest.raises(Refused, match="no param"):
        sa.bind_declared(str(canonical), [dataclasses.replace(decl, offset=stored)], range(2))
    outside = (src.name, "ncclKernel", 0, stored, 4, 1, 0, 0)
    line, output = run_param_patch_driver(driver, src, tmp_path / "out", [outside])
    assert line.startswith("THROW") and "out of range" in line and output is None


def test_derive_finds_the_rank_argument_per_build(tmp_path):
    for layout, at in (("upstream", 21), ("sgl", 22)):
        ws = save(tmp_path / layout, layout=layout)
        b = sa.derive(str(ws), noise=sa.read_noise(noise_file(tmp_path)))
        params = {r["name"]: (r["param"], r["offset"]) for r in b["rules"]}
        assert params == {
            "deep_ep.low_latency_dispatch.rank": (at, 0),
            "deep_ep.low_latency_combine.rank": (19, 0),
        }
        assert len(b["sites"]) == 2 * 3  # two graphs x (two dispatch + one combine)
        assert {s["expect"] for s in b["sites"]} == {0}
        assert b["method"] == "derived" and b["world_size"] == WORLD
        assert b["evidence"]["noise_words"] == 2 and b["evidence"]["unexplained"] == 0
        assert sorted(b["files"]) == [
            "graph_0.cugraph",
            "graph_1.cugraph",
            "sub/warmup_state.json",
        ]


def test_undeclared_difference_is_refused_unless_it_is_noise(tmp_path):
    ws = save(tmp_path / "a")
    with pytest.raises(Refused, match=r"2 unexplained word\(s\).*Indexing.*param 1 \+0"):
        sa.derive(str(ws))
    control = save(tmp_path / "b", noise_seed=1)
    b = sa.derive(str(ws), controls=[str(control)])
    assert b["evidence"]["noise_words"] == 2
    assert b["evidence"]["noise_positions"] == 2  # one site per graph


def test_noise_at_another_node_of_the_kernel_explains_nothing(tmp_path):
    """Noise is a site, not a kernel: a weight pointer that is stable per rank but shifted
    on odd ranks stays unexplained when another node of the same kernel is noisy."""

    def ws_at(root, seed):
        for rank in range(WORLD):
            d = root / f"rank_{rank}"
            d.mkdir(parents=True)
            weight = 0x420000001000 + (rank % 2) * 512
            scratch = 0x7F0000000000 + 0x1000 * (seed * 16 + rank + 1)  # differs every SAVE
            nodes = [
                kernel(DISPATCH, dispatch_params(rank)),
                kernel("elementwise", [struct.pack("<Q", weight)]),
                kernel("elementwise", [struct.pack("<Q", scratch)]),
            ]
            (d / "graph.cugraph").write_bytes(cugraph(nodes))
        return root

    ws = ws_at(tmp_path / "a", 0)
    controls = [str(ws_at(tmp_path / f"c{i}", i + 1)) for i in range(2)]
    with pytest.raises(Refused, match=r"1 unexplained word\(s\).*node 1 \(elementwise\)"):
        sa.derive(str(ws), controls=controls)
    sites = sa.noise_positions(str(ws / "rank_1"), controls[0] + "/rank_1")
    assert sites == {("graph.cugraph", 2, 0, 0)}


def test_noise_files_of_the_kernel_format_are_refused(tmp_path):
    p = tmp_path / "old.json"
    p.write_text(json.dumps({"format": "foundry-noise/1", "positions": [[INDEXING, 1, 0]]}))
    with pytest.raises(Refused, match="collect it again"):
        sa.read_noise(str(p))


def test_graphs_in_subdirectories_are_refused(tmp_path):
    ws = save(tmp_path / "a")
    for rank in range(WORLD):
        d = ws / f"rank_{rank}"
        (d / "graph_0.cugraph").rename(d / "sub" / "graph_0.cugraph")
    with pytest.raises(Refused, match="subdirectories"):
        sa.derive(str(ws), noise=sa.read_noise(noise_file(tmp_path)))


def test_wrong_declared_index_is_refused(tmp_path):
    ws = save(tmp_path / "a")
    known = {r.name: r for r in sa.KNOWN_RANK_ARGUMENTS}
    decl = [dataclasses.replace(known["deep_ep.low_latency_dispatch.rank"], param=22)]
    with pytest.raises(Refused, match="at param 22 \\+0 does not hold the rank"):
        sa.derive(str(ws), decl, noise=sa.read_noise(noise_file(tmp_path)))


def test_two_words_holding_the_rank_are_refused(tmp_path):
    ws = save(tmp_path / "a", extra_rank_word=True)
    with pytest.raises(Refused, match=r"combine.rank: the rank is held at \[\(3, 0\), \(19, 0\)\]"):
        sa.derive(str(ws), noise=sa.read_noise(noise_file(tmp_path)))


def test_difference_outside_kernel_parameters_is_refused(tmp_path):
    ws = save(tmp_path / "a", grid_rank=True)
    with pytest.raises(Refused, match="differs outside kernel parameters"):
        sa.derive(str(ws), noise=sa.read_noise(noise_file(tmp_path)))


def test_other_file_differing_is_refused_unless_ignored(tmp_path):
    ws = save(tmp_path / "a", config={"tp": 1})
    noise = sa.read_noise(noise_file(tmp_path))
    with pytest.raises(Refused, match="rank_config.json: differs between ranks"):
        sa.derive(str(ws), noise=noise)
    b = sa.derive(str(ws), noise=noise, ignore_files=["rank_config.json"])
    assert "rank_config.json" in b["files"]


def test_missing_rank_file_is_refused(tmp_path):
    ws = save(tmp_path / "a")
    (ws / "rank_2" / "graph_1.cugraph").unlink()
    with pytest.raises(Refused, match="rank 2: other files"):
        sa.derive(str(ws))


# --- bind_declared (one rank's archive) ------------------------------------------------------------


def declared(dispatch=21, combine=19):
    known = {r.name: r for r in sa.KNOWN_RANK_ARGUMENTS}
    return [
        dataclasses.replace(known["deep_ep.low_latency_dispatch.rank"], param=dispatch),
        dataclasses.replace(known["deep_ep.low_latency_combine.rank"], param=combine),
    ]


def test_weight_pointer_shift_on_odd_ranks(tmp_path):
    """Equal allocation totals can hide a different live weight address."""
    ws = tmp_path / "save"
    for rank in range(WORLD):
        d = ws / f"rank_{rank}"
        d.mkdir(parents=True)
        ptr = 0x420000001000 + (rank % 2) * 512
        nodes = [
            kernel(DISPATCH, dispatch_params(rank)),
            kernel("read_weight", [struct.pack("<Q", ptr)]),
        ]
        (d / "graph.cugraph").write_bytes(cugraph(nodes))
        (d / "layout.json").write_text(json.dumps({"final_alloc_offset": 8192}))

    with pytest.raises(Refused, match=r"1 unexplained word\(s\).*read_weight.*param 0 \+0"):
        sa.derive(str(ws))

    # A single-rank SAVE can validate the dispatch argument but cannot see this shift.
    dispatch, _ = declared()
    b = sa.bind_declared(str(ws / "rank_0"), [dispatch], range(WORLD))
    assert b["method"] == "declared"
    assert [site["node"] for site in b["sites"]] == [0]
    path = ws / sa.BINDING_FILE
    pin = sa.write_binding(str(path), b)
    with pytest.raises(Refused, match="allow_declared=True"):
        sa.plan(str(path), str(ws / "rank_0"), 1, pin=pin)


def test_declared_binding_from_one_rank_matches_the_derived_sites(tmp_path):
    ws = save(tmp_path / "a")
    b = sa.bind_declared(str(ws / "rank_0"), declared(), range(WORLD))
    d = sa.derive(str(ws), noise=sa.read_noise(noise_file(tmp_path)))
    assert b["method"] == "declared" and b["ranks"] == list(range(WORLD))
    assert sorted(map(json.dumps, b["sites"])) == sorted(map(json.dumps, d["sites"]))
    assert b["files"] == d["files"]
    path = ws / sa.BINDING_FILE
    pin = sa.write_binding(str(path), b)
    patches = sa.plan(str(path), str(ws / "rank_0"), 1, pin=pin, allow_declared=True)
    assert len(patches) == len(d["sites"])


def test_declared_binding_with_a_wrong_index_or_no_index_is_refused(tmp_path):
    ws = save(tmp_path / "a")
    with pytest.raises(Refused, match="holds 4, not rank 0"):  # 22 = num_ranks upstream
        sa.bind_declared(str(ws / "rank_0"), declared(dispatch=22), range(WORLD))
    with pytest.raises(Refused, match="no parameter index"):
        sa.bind_declared(str(ws / "rank_0"), sa.KNOWN_RANK_ARGUMENTS, range(WORLD))


# --- plan (LOAD) -----------------------------------------------------------------------------------


@pytest.fixture
def shared(tmp_path):
    """(workspace, binding path, pin)."""
    ws = save(tmp_path / "ws")
    b = sa.derive(str(ws), noise=sa.read_noise(noise_file(tmp_path)), builds={"deep_ep": "1.2.1"})
    path = ws / sa.BINDING_FILE
    return ws, path, sa.write_binding(str(path), b)


def test_plan_gives_this_ranks_values(shared):
    ws, path, pin = shared
    assert pin == sa.binding_digest(str(path)) == hashlib.sha256(path.read_bytes()).hexdigest()
    patches = sa.plan(str(path), str(ws / "rank_0"), 3, pin=pin, builds={"deep_ep": "1.2.1"})
    assert len(patches) == 6
    assert {(p[2], p[5], p[6]) for p in patches} == {(21, 3, 0), (19, 3, 0)}
    assert {p[7] for p in patches} == {0, 4, 5}  # exact nodes


@pytest.mark.parametrize(
    "change, match",
    [
        ("rank", "rank 4 is not one of"),
        ("pin", "sha256 is not the pinned"),
        ("builds", "library builds"),
        ("world", "world size 8"),
        ("file", "sha256 differs"),
        ("extra", "files differ from the binding's: extra"),
        ("malformed", "malformed binding"),
        ("missing-binding", "cannot read the binding"),
        ("binding-is-dir", "cannot read the binding"),
        ("files-list", "malformed binding"),
        ("infinite-rule", "malformed binding"),
        ("deep-json", "not JSON"),
        ("unbound-site", "sites in files it does not bind"),
        ("unreadable-graph", "cannot read the archive"),
    ],
)
def test_plan_refuses(shared, change, match):
    ws, path, pin = shared
    kw = {"pin": pin, "builds": {"deep_ep": "1.2.1"}}
    rank = 1
    if change == "rank":
        rank = 4
    elif change == "pin":
        doc = json.loads(path.read_text())
        doc["sites"][0]["param"] = 22  # a corrupted binding
        path.write_text(json.dumps(doc))
    elif change == "builds":
        kw["builds"] = {"deep_ep": "1.2.2"}
    elif change == "world":
        kw["world_size"] = 8
    elif change == "file":
        p = ws / "rank_0" / "sub" / "warmup_state.json"
        p.write_text("[]")
    elif change == "extra":
        (ws / "rank_0" / "stray.bin").write_bytes(b"x")
    elif change == "malformed":
        doc = json.loads(path.read_text())
        del doc["sites"][0]["node"]
        path.write_text(json.dumps(doc))
        kw.pop("pin")
    elif change == "missing-binding":
        path = path.with_name("missing.json")
    elif change == "binding-is-dir":
        path = ws
    elif change in ("files-list", "infinite-rule", "unbound-site"):
        doc = json.loads(path.read_text())
        if change == "files-list":
            doc["files"] = sorted(doc["files"])
        elif change == "infinite-rule":
            doc["rules"][0]["a"] = float("inf")
        else:
            doc["sites"][0]["file"] = "elsewhere.cugraph"
        path.write_text(json.dumps(doc))
        kw.pop("pin")
    elif change == "deep-json":
        path.write_text("[" * 100000 + "]" * 100000)
        kw.pop("pin")
    elif change == "unreadable-graph":
        # Listed under its name, unreadable (a dangling link; chmod does not stop root).
        os.remove(ws / "rank_0" / "graph_0.cugraph")
        os.symlink(ws / "nowhere", ws / "rank_0" / "graph_0.cugraph")
    with pytest.raises(Refused, match=match):
        sa.plan(str(path), str(ws / "rank_0"), rank, **kw)


def test_plan_refuses_unknown_method_even_with_opt_in(shared):
    ws, path, _ = shared
    doc = json.loads(path.read_text())
    doc["method"] = "unknown"
    path.write_text(json.dumps(doc))
    with pytest.raises(Refused, match="unknown binding method"):
        sa.plan(str(path), str(ws / "rank_0"), 1, allow_declared=True)


def test_identical_graphs_need_no_patches_but_still_require_supported_version(tmp_path):
    for rank in range(2):
        d = tmp_path / f"rank_{rank}"
        d.mkdir()
        (d / "same.cugraph").write_bytes(cugraph([kernel("same", [u32(7)])]))
    path = str(tmp_path / sa.BINDING_FILE)
    pin = sa.write_binding(path, sa.derive(str(tmp_path)))
    canonical = tmp_path / "rank_0"
    assert sa.plan(path, str(canonical), 1, pin=pin) == []
    (canonical / "same.cugraph").write_bytes(cugraph([kernel("same", [u32(7)])], version=4))
    with pytest.raises(Refused, match="unsupported .cugraph version 4"):
        sa.plan(path, str(canonical), 1, pin=pin, verify="size")


def test_plan_refuses_unsupported_version_without_hashes(shared):
    ws, path, pin = shared
    graph_path = ws / "rank_0" / "graph_0.cugraph"
    data = bytearray(graph_path.read_bytes())
    struct.pack_into("<I", data, 8, 4)
    graph_path.write_bytes(data)
    with pytest.raises(Refused, match="unsupported .cugraph version 4"):
        sa.plan(str(path), str(ws / "rank_0"), 1, pin=pin, verify="size")


def test_plan_checks_sites_without_hashes(shared):
    ws, path, _pin = shared
    doc = json.loads(path.read_text())
    doc["sites"][0]["expect"] = 1  # what a binding of another canonical rank would say
    path.write_text(json.dumps(doc))
    with pytest.raises(Refused, match="holds 0, expected 1"):
        sa.plan(str(path), str(ws / "rank_0"), 2, verify="size")


# --- end to end: plan + ParamPatch.h ---------------------------------------------------------------


def test_shared_load_bytes_equal_the_ranks_own_archive(tmp_path, driver):
    ws = save(tmp_path / "ws")
    noise = sa.read_noise(noise_file(tmp_path))
    path = ws / sa.BINDING_FILE
    pin = sa.write_binding(str(path), sa.derive(str(ws), noise=noise))
    canonical = ws / "rank_0" / "graph_1.cugraph"
    for r in range(WORLD):
        patches = sa.plan(str(path), str(ws / "rank_0"), r, pin=pin)
        mine = [p for p in patches if p[0] == "graph_1.cugraph"]
        line, data = run_param_patch_driver(driver, canonical, tmp_path / "out", mine)
        assert line == "OK 3"
        own = (ws / f"rank_{r}" / "graph_1.cugraph").read_bytes()
        # identical except the noise word, which keeps the canonical rank's value
        diff = [i for i, (a, b) in enumerate(zip(data, own)) if a != b]
        assert len(data) == len(own) and len(diff) <= 1, (r, diff)


def test_corrupted_binding_is_refused_by_the_loader_check(tmp_path, driver):
    """A binding whose site points at another word (here num_ranks): plan refuses it by pin
    and by value; even the patches built from it without plan are refused at read."""
    ws = save(tmp_path / "ws")
    b = sa.derive(str(ws), noise=sa.read_noise(noise_file(tmp_path)))
    path = ws / sa.BINDING_FILE
    pin = sa.write_binding(str(path), b)
    b["sites"][0]["param"] = 22
    sa.write_binding(str(path), b)
    with pytest.raises(Refused, match="not the pinned"):
        sa.plan(str(path), str(ws / "rank_0"), 1, pin=pin)
    with pytest.raises(Refused, match="holds 4, expected 0"):
        sa.plan(str(path), str(ws / "rank_0"), 1)
    s = b["sites"][0]
    patch = (s["file"], s["kernel"], 22, 0, 4, 1, 0, s["node"])
    line, _ = run_param_patch_driver(driver, ws / "rank_0" / s["file"], tmp_path / "out", [patch])
    assert line.startswith("THROW") and "holds 4, expected 0" in line


# --- CLI -------------------------------------------------------------------------------------------


def test_cli(tmp_path, capsys):
    ws = save(tmp_path / "ws")
    control = save(tmp_path / "ctl", noise_seed=1)
    nf = tmp_path / "noise.json"
    assert sa.main(["noise", str(ws), str(control), "--out", str(nf)]) == 0
    assert sa.main(["derive", str(ws)]) == 1
    assert "refused" in capsys.readouterr().err
    assert sa.main(["derive", str(ws), "--noise", str(nf), "--build", "deep_ep=1.2.1"]) == 0
    binding = ws / sa.BINDING_FILE
    assert sa.main(["check", str(binding), str(ws / "rank_0"), "--rank", "3"]) == 0
    assert "rank 3: 6 patches" in capsys.readouterr().out
    out = tmp_path / "declared.json"
    argv = ["declare", str(ws / "rank_0"), "--ranks", "0-3", "--out", str(out)]
    argv += ["--arg", "deep_ep.low_latency_dispatch.rank=21"]
    argv += ["--arg", "deep_ep.low_latency_combine.rank=19"]
    assert sa.main(argv) == 0
    assert json.loads(out.read_text())["method"] == "declared"
    check = ["check", str(out), str(ws / "rank_0"), "--rank", "3"]
    assert sa.main(check) == 1
    assert "allow_declared=True" in capsys.readouterr().err
    assert sa.main(check + ["--allow-declared"]) == 0
    assert "rank 3: 6 patches" in capsys.readouterr().out
