# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""save_graph_manifest: which saved graphs share a template."""

import json
import os

import foundry
import pytest

KEY = "KernelNode:0,KernelNode:0,KernelNode:0"
CHAIN = [
    {"from": 0, "to": 1, "from_port": 1, "edge_type": 1},
    {"from": 1, "to": 2, "from_port": 1, "edge_type": 1},
]
FORK = [
    {"from": 0, "to": 1, "from_port": 1, "edge_type": 1},
    {"from": 0, "to": 2, "from_port": 1, "edge_type": 1},
]


def _write(archive, index, dependencies):
    name = f"graph_{index}_seg.json"
    with open(os.path.join(archive, name), "w") as f:
        json.dump({"topology_key": KEY, "nodes": [], "dependencies": dependencies}, f)
    return name


def _groups(archive):
    with open(os.path.join(archive, "graph_manifest.json")) as f:
        return [g["members"] for g in json.load(f)["topology_groups"]]


def _read(archive, name):
    with open(os.path.join(archive, name)) as f:
        return json.load(f)


def test_same_nodes_different_edges_do_not_share_a_template(tmp_path):
    """A member is built with its template's edges. Two graphs with the same
    node list and different edges (a fork and a chain) need a template each."""
    archive = str(tmp_path)
    fork_a = _write(archive, 0, FORK)
    chain_a = _write(archive, 1, CHAIN)
    fork_b = _write(archive, 2, FORK)
    chain_b = _write(archive, 3, CHAIN)

    foundry.save_graph_manifest(archive)

    assert _groups(archive) == [[fork_a, fork_b], [chain_a, chain_b]]
    # Templates keep their edges; members are stripped.
    assert _read(archive, fork_a)["dependencies"] == FORK
    assert _read(archive, chain_a)["dependencies"] == CHAIN
    assert "dependencies" not in _read(archive, fork_b)
    assert "dependencies" not in _read(archive, chain_b)


def test_repeated_call_keeps_the_groups(tmp_path):
    """A second call (one per capture scope) reads members that were already
    stripped of their edges and must group them as before."""
    archive = str(tmp_path)
    names = [_write(archive, i, deps) for i, deps in enumerate([FORK, CHAIN, FORK, CHAIN])]
    foundry.save_graph_manifest(archive)
    first = _groups(archive)

    names.append(_write(archive, 4, CHAIN))
    foundry.save_graph_manifest(archive)

    assert _groups(archive) == [first[0], first[1] + [names[4]]]


def test_edge_order_does_not_split_a_group(tmp_path):
    """The same edges saved in another order are the same graph."""
    archive = str(tmp_path)
    a = _write(archive, 0, FORK)
    b = _write(archive, 1, list(reversed(FORK)))
    c = _write(archive, 2, CHAIN)

    foundry.save_graph_manifest(archive)

    assert _groups(archive) == [[a, b], [c]]


def test_member_stripped_without_digest_is_refused(tmp_path):
    """A member stripped by a version that grouped by topology_key alone has
    no edges and no digest. It must not be regrouped as an edgeless graph (and
    become a template); the call refuses and leaves the manifest alone."""
    archive = str(tmp_path)
    _write(archive, 0, FORK)
    for index in (1, 2):
        with open(os.path.join(archive, f"graph_{index}_seg.json"), "w") as f:
            json.dump({"topology_key": KEY, "nodes": []}, f)
    old_manifest = {
        "topology_groups": [
            {
                "topology_key": KEY,
                "template": "graph_0_seg.json",
                "members": [f"graph_{i}_seg.json" for i in range(3)],
            }
        ]
    }
    with open(os.path.join(archive, "graph_manifest.json"), "w") as f:
        json.dump(old_manifest, f)
    _write(archive, 3, CHAIN)

    with pytest.raises(RuntimeError, match="neither dependencies nor dependencies_digest"):
        foundry.save_graph_manifest(archive)

    with open(os.path.join(archive, "graph_manifest.json")) as f:
        assert json.load(f) == old_manifest
