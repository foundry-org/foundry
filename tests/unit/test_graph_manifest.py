# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""save_graph_manifest: which saved graphs share a template.

The topology key ends in a digest of the dependency edges (include/EdgeDigest.h,
appended by CUDAGraph::save). The header is compiled with g++ and the Boost
headers into a small driver (tests/unit/csrc/edge_digest_driver.cpp) and the keys
of the graph files below carry the digest it prints. No GPU or CUDA library is
involved.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import foundry
import pytest

NODES = "KernelNode:0,KernelNode:0,KernelNode:0"
CHAIN = [
    {"from": 0, "to": 1, "from_port": 1, "edge_type": 1},
    {"from": 1, "to": 2, "from_port": 1, "edge_type": 1},
]
FORK = [
    {"from": 0, "to": 1, "from_port": 1, "edge_type": 1},
    {"from": 0, "to": 2, "from_port": 1, "edge_type": 1},
]


@pytest.fixture(scope="module")
def digest(tmp_path_factory):
    """The digest of a list of saved dependencies, from the C++ header."""
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    repo = Path(__file__).resolve().parents[2]
    exe = tmp_path_factory.mktemp("drv") / "edge_digest_driver"
    src = repo / "tests" / "unit" / "csrc" / "edge_digest_driver.cpp"
    # Boost.CRC (include/Crc64.h): the vendored headers, else the compiler's own search path.
    boost = repo / "third_party" / "boost"
    includes = [f"-I{repo / 'include'}"]
    if (boost / "boost" / "version.hpp").is_file():
        includes.append(f"-I{boost}")
    subprocess.run(
        [cxx, "-std=c++17", "-O1", "-Wall", "-Werror", *includes, str(src), "-o", str(exe)],
        check=True,
    )

    def run(dependencies):
        rows = [
            ",".join(str(e.get(k, 0)) for k in ("from", "to", "from_port", "to_port", "edge_type"))
            for e in dependencies
        ]
        out = subprocess.run([str(exe)] + rows, capture_output=True, text=True, check=True)
        return out.stdout.strip()

    return run


def _write(archive, index, dependencies, digest):
    name = f"graph_{index}_seg.json"
    key = f"{NODES}|E{digest(dependencies)}"
    with open(os.path.join(archive, name), "w") as f:
        json.dump({"topology_key": key, "nodes": [], "dependencies": dependencies}, f)
    return name


def _groups(archive):
    with open(os.path.join(archive, "graph_manifest.json")) as f:
        return [g["members"] for g in json.load(f)["topology_groups"]]


def _read(archive, name):
    with open(os.path.join(archive, name)) as f:
        return json.load(f)


def test_digest_values(digest):
    """CRC-64 (include/Crc64.h) over the sorted rows: fixed values, so every
    process and every build writes the same key for the same edges."""
    assert digest([]) == "0000000000000000"
    assert digest(FORK) == "bcddf9bc09423939"
    assert digest(CHAIN) == "5457f4b05c63e704"
    # Ports and edge type are part of the edge.
    plain = [{"from": e["from"], "to": e["to"]} for e in FORK]
    assert len({digest(FORK), digest(CHAIN), digest(plain), digest(FORK[:1])}) == 4


def test_same_nodes_different_edges_do_not_share_a_template(tmp_path, digest):
    """A member is built with its template's edges. Two graphs with the same
    node list and different edges (a fork and a chain) need a template each."""
    archive = str(tmp_path)
    fork_a = _write(archive, 0, FORK, digest)
    chain_a = _write(archive, 1, CHAIN, digest)
    fork_b = _write(archive, 2, FORK, digest)
    chain_b = _write(archive, 3, CHAIN, digest)

    foundry.save_graph_manifest(archive)

    assert _groups(archive) == [[fork_a, fork_b], [chain_a, chain_b]]
    # Templates keep their edges; members are stripped.
    assert _read(archive, fork_a)["dependencies"] == FORK
    assert _read(archive, chain_a)["dependencies"] == CHAIN
    assert "dependencies" not in _read(archive, fork_b)
    assert "dependencies" not in _read(archive, chain_b)


def test_repeated_call_keeps_the_groups(tmp_path, digest):
    """A second call (one per capture scope) reads members that were already
    stripped of their edges; their key still carries the digest."""
    archive = str(tmp_path)
    deps = [FORK, CHAIN, FORK, CHAIN]
    names = [_write(archive, i, d, digest) for i, d in enumerate(deps)]
    foundry.save_graph_manifest(archive)
    first = _groups(archive)

    names.append(_write(archive, 4, CHAIN, digest))
    foundry.save_graph_manifest(archive)

    assert _groups(archive) == [first[0], first[1] + [names[4]]]


def test_edge_order_does_not_split_a_group(tmp_path, digest):
    """The same edges saved in another order are the same graph."""
    archive = str(tmp_path)
    a = _write(archive, 0, FORK, digest)
    b = _write(archive, 1, list(reversed(FORK)), digest)
    c = _write(archive, 2, CHAIN, digest)

    foundry.save_graph_manifest(archive)

    assert _groups(archive) == [[a, b], [c]]
