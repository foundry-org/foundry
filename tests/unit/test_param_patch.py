# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Kernel-parameter patches (include/ParamPatch.h) on synthetic ``.cugraph`` files, CPU only.

The header is compiled with g++ into a small driver (tests/unit/csrc/param_patch_driver.cpp)
that applies patches to a file's bytes as ``read_binary_graph_file`` does. Skipped without a
C++ compiler.

    pytest tests/unit/test_param_patch.py -q
"""

from __future__ import annotations

import struct

import pytest
from _cugraph_helpers import (
    COMPLETE_ATTRS,
    FLAGS,
    build_param_patch_driver,
    cugraph,
    empty,
    kernel,
    run_param_patch_driver,
    section,
    u32,
)

DISPATCH = "_ZN7deep_ep6legacy12internode_ll8dispatchILb0EEEvPv"
COMBINE = "_ZN7deep_ep6legacy12internode_ll7combineILb0EEEvPv"
NVJET = "nvjet_sm100_tst_64x8_64x16_2x1_v_bz_TNN"
# Dispatch: 23 int params, rank 0 at 21, num_ranks 3 at 22 (upstream DeepEP's order).
DISPATCH_PARAMS = [u32(100 + j) for j in range(21)] + [u32(0), u32(3)]
COMBINE_PARAMS = [u32(200 + j) for j in range(19)] + [u32(0), u32(3)]
# nvjet: an argument buffer of three 8-byte params; read as param-data offsets, its index
# entries (0, 8, 16) would land in node 0's parameters.
NVJET_PARAMS = [struct.pack("<Q", 0xAAAA), struct.pack("<Q", 0x1111), struct.pack("<Q", 0xBBBB)]
NODES = [
    kernel(DISPATCH, DISPATCH_PARAMS),
    kernel(NVJET, NVJET_PARAMS, arg_buffer=True),
    empty(),
    kernel(COMBINE, COMBINE_PARAMS),
    kernel(DISPATCH, DISPATCH_PARAMS),
]
D0_RANK, D0_NRANKS = 21 * 4, 22 * 4  # node 0's words in the param-data section
D4_RANK = (23 + 21) * 4 + 21 * 4  # node 4 follows node 0 (23 words) and node 3 (21 words)
C3_RANK = 23 * 4 + 19 * 4


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    drv = build_param_patch_driver(tmp_path_factory.mktemp("drv"))
    if drv is None:
        pytest.skip("no C++ compiler")
    return drv


class Graph:
    def __init__(self, driver, tmp_path, nodes=NODES, flags=FLAGS, name="graph_0.cugraph"):
        self.driver, self.tmp = driver, tmp_path
        self.raw = cugraph(nodes, flags=flags)
        self.path = tmp_path / name
        self.path.write_bytes(self.raw)
        self.pd = section(self.raw, 4)[0]
        self.ab = section(self.raw, 5)[0]

    def run(self, *patches):
        """patches: (file, kernel, param, offset, width, value, expect, node); file "" = every file."""
        return run_param_patch_driver(self.driver, self.path, self.tmp / "out.bin", patches)

    def changed(self, data):
        return [i for i, (a, b) in enumerate(zip(self.raw, data)) if a != b]

    def word(self, data, at, fmt="<I"):
        return struct.unpack_from(fmt, data, at)[0]


@pytest.fixture
def g(driver, tmp_path):
    return Graph(driver, tmp_path)


def test_no_patches_leave_the_bytes_unchanged(g):
    assert g.run() == ("OK 0", g.raw)


def test_exact_site_is_written_and_nothing_else(g):
    line, data = g.run(("graph_0.cugraph", DISPATCH, 21, 0, 4, 2, 0, 4))
    assert line == "OK 1"
    assert g.word(data, g.pd + D4_RANK) == 2
    assert g.changed(data) == [g.pd + D4_RANK]


def test_name_matched_site_is_written_in_every_matching_node(g):
    line, data = g.run(("", "internode_ll8dispatch", 21, 0, 4, 3, 0, -1))
    assert line == "OK 2"
    assert {g.word(data, g.pd + at) for at in (D0_RANK, D4_RANK)} == {3}
    assert g.changed(data) == [g.pd + D0_RANK, g.pd + D4_RANK]


def test_patch_for_another_file_is_not_applied(g):
    assert g.run(("graph_1.cugraph", DISPATCH, 21, 0, 4, 2, 0, 0)) == ("OK 0", g.raw)


def test_site_holding_another_value_is_refused(g):
    # 22 is num_ranks (3) in upstream DeepEP's dispatch: a wrong index for this build.
    line, _ = g.run(("", "internode_ll8dispatch", 22, 0, 4, 2, 0, -1))
    assert line.startswith("THROW") and "holds 3, expected 0" in line, line


def test_one_refused_site_refuses_the_file(g):
    line, data = g.run(
        ("graph_0.cugraph", DISPATCH, 21, 0, 4, 2, 0, 0),
        ("graph_0.cugraph", COMBINE, 19, 0, 4, 2, 1, 3),
    )
    assert line.startswith("THROW") and "holds 0, expected 1" in line, line
    assert data is None


def test_parameter_out_of_range_is_refused(g):
    line, _ = g.run(("", "internode_ll8dispatch", 40, 0, 4, 2, 0, -1))
    assert line.startswith("THROW") and "no such parameter" in line, line
    line, _ = g.run(("", "internode_ll8dispatch", 21, 2, 4, 2, 0, -1))
    assert line.startswith("THROW") and "out of range" in line, line


def test_argument_buffer_kernel_is_patched_in_its_buffer(g):
    line, data = g.run(("graph_0.cugraph", NVJET, 1, 0, 8, 0x2222, 0x1111, 1))
    assert line == "OK 1"
    assert g.word(data, g.ab + 8, "<Q") == 0x2222
    assert all(g.ab + 8 <= i < g.ab + 16 for i in g.changed(data))


def test_exact_site_in_another_kernel_is_refused(g):
    line, _ = g.run(("graph_0.cugraph", DISPATCH, 19, 0, 4, 2, 0, 3))  # node 3 is combine
    assert line.startswith("THROW") and "not " + DISPATCH in line, line
    line, _ = g.run(("graph_0.cugraph", DISPATCH, 0, 0, 4, 2, 0, 2))  # node 2 is empty
    assert line.startswith("THROW") and "not a kernel node" in line, line
    line, _ = g.run(("graph_0.cugraph", DISPATCH, 21, 0, 4, 2, 0, 9))
    assert line.startswith("THROW") and "has 5 nodes" in line, line


def test_overlapping_writes_are_refused(g):
    line, _ = g.run(
        ("graph_0.cugraph", DISPATCH, 21, 0, 4, 2, 0, 0),
        ("", "internode_ll8dispatch", 21, 0, 4, 2, 0, -1),
    )
    assert line.startswith("THROW") and "two patches write" in line, line


def test_value_that_does_not_fit_is_refused(g):
    line, _ = g.run(("", "internode_ll8dispatch", 21, 0, 1, 256, 0, -1))
    assert line.startswith("THROW") and "does not fit" in line, line
    line, _ = g.run(("", "internode_ll8dispatch", 21, 0, 3, 1, 0, -1))
    assert line.startswith("THROW") and "width 3" in line, line


def test_incomplete_kernel_attributes_refuse_a_patched_file(driver, tmp_path):
    g = Graph(driver, tmp_path, flags=FLAGS & ~COMPLETE_ATTRS)
    line, _ = g.run(("", "internode_ll8dispatch", 21, 0, 4, 2, 0, -1))
    assert line.startswith("THROW") and "JSON copy" in line, line
    # No site in the file: its JSON twin is as good as its binary.
    assert g.run(("", "no_such_kernel", 21, 0, 4, 2, 0, -1)) == ("OK 0", g.raw)


def test_truncated_section_table_is_refused(driver, tmp_path):
    g = Graph(driver, tmp_path)
    g.path.write_bytes(g.raw[:64] + g.raw[64 : 64 + 24 * 3])
    line, _ = g.run(("", "internode_ll8dispatch", 21, 0, 4, 2, 0, -1))
    assert line.startswith("THROW") and "section table is truncated" in line, line
