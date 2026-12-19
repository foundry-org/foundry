# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Declared external weights (``foundry.integration.external_weights``): the
engine-neutral declarations, record and LOAD comparison. CPU only."""

from __future__ import annotations

import json

import pytest
from foundry.integration import external_weights as ext

GIB = 1 << 30
REGION = (0x600000000000, 0x600000000000 + 512 * GIB)
WIN = 0x420000000000  # a fixed-VA weights window below the region


@pytest.fixture(autouse=True)
def _clear():
    ext.clear()
    yield
    ext.clear()


def test_declare_normalizes_and_replaces_by_name():
    ext.declare("svc", [(WIN + GIB, GIB), (WIN, GIB)], "t1")
    (d,) = ext.declared()
    assert d.ranges == ((WIN, GIB), (WIN + GIB, GIB)) and d.token == "t1"
    assert d.windows() == [(WIN, WIN + GIB), (WIN + GIB, WIN + 2 * GIB)]
    ext.declare("svc", [(WIN, 4 * GIB)], "t2")
    assert [(x.name, x.ranges, x.token) for x in ext.declared()] == [
        ("svc", ((WIN, 4 * GIB),), "t2")
    ]
    ext.declare("other", [(WIN + 8 * GIB, GIB)], "t3")
    assert [x.name for x in ext.declared()] == ["other", "svc"]
    assert ext.windows(ext.declared()) == [(WIN, WIN + 4 * GIB), (WIN + 8 * GIB, WIN + 9 * GIB)]


@pytest.mark.parametrize(
    "name, ranges, token, fragment",
    [
        ("", [(WIN, GIB)], "t", "non-empty name"),
        ("svc", [(WIN, GIB)], "", "non-empty token"),
        ("svc", [], "t", "at least one range"),
        ("svc", [(WIN, 0)], "t", "bad range"),
        ("svc", [(-1, GIB)], "t", "bad range"),
    ],
)
def test_malformed_declarations_raise(name, ranges, token, fragment):
    with pytest.raises(ValueError, match=fragment):
        ext.declare(name, ranges, token)
    assert ext.declared() == []


def test_declaration_refusal():
    ok = ext.declare("svc", [(WIN, 512 * GIB)], "t")
    assert ext.declaration_refusal([ok], REGION) is None
    # A window reaching into the region would be handed out by Foundry's allocator too.
    into = ext.Declaration("into", ((REGION[0] - GIB, 2 * GIB),), "t")
    assert "overlaps Foundry's region" in ext.declaration_refusal([into], REGION)
    clash = ext.Declaration("clash", ((WIN + GIB, GIB),), "t")
    assert "overlapping ranges" in ext.declaration_refusal([ok, clash], REGION)
    # Adjacent windows do not overlap.
    after = ext.Declaration("after", ((WIN + 512 * GIB, GIB),), "t")
    assert ext.declaration_refusal([ok, after], REGION) is None


def test_inside():
    wins = [(WIN, WIN + GIB)]
    assert ext.inside(WIN, GIB, wins) and ext.inside(WIN + 16, 16, wins)
    assert not ext.inside(WIN + GIB - 8, 16, wins)  # runs past the end
    assert not ext.inside(WIN - 8, 16, wins)


def _storages(shift=0):
    # Two overlapping views of one mapping (as GLM's MLA W_UK_T / W_UV over
    # kv_b_proj), a plain weight, and one tensor in the region.
    return [
        ("layers.0.kv_b_proj.weight", WIN + shift, 0x3000),
        ("layers.0.attn.W_UK_T", WIN + 0x2000 + shift, 0x2000),
        ("layers.0.mlp.w13", WIN + 0x10000 + shift, 0x100),
        ("layers.0.norm.weight", REGION[0] + 0x1000, 0x100),
        ("empty", WIN + 0x20000, 0),
    ]


def test_record_keeps_every_tensor_inside_a_declared_window():
    d = ext.declare("svc", [(WIN, GIB)], "tok")
    rec = ext.record(_storages(), [d])
    assert rec["format"] == ext.RECORD_FORMAT
    assert rec["declared"] == [{"name": "svc", "ranges": [[WIN, GIB]], "token": "tok"}]
    assert rec["storages"] == {
        "layers.0.attn.W_UK_T": [WIN + 0x2000, 0x2000],
        "layers.0.kv_b_proj.weight": [WIN, 0x3000],
        "layers.0.mlp.w13": [WIN + 0x10000, 0x100],
    }
    # The record survives the archive's JSON.
    assert json.loads(json.dumps(rec)) == rec


def test_mismatch_accepts_the_same_layout():
    d = ext.declare("svc", [(WIN, GIB)], "tok")
    saved = json.loads(json.dumps(ext.record(_storages(), [d])))
    assert ext.mismatch(saved, ext.record(_storages(), [d])) is None
    # Neither side declares anything: nothing to compare (archives without the file).
    assert ext.mismatch(None, ext.record(_storages(), [])) is None


def test_mismatch_refuses():
    d = ext.declare("svc", [(WIN, GIB)], "tok")
    saved = ext.record(_storages(), [d])
    # The archive has no record, but this engine declares external weights.
    assert "no record of SAVE's" in ext.mismatch(None, saved)
    assert "format" in ext.mismatch({**saved, "format": 0}, saved)
    # Another layout of the service: the token names it.
    other_tok = ext.record(_storages(), [ext.Declaration("svc", d.ranges, "tok2")])
    assert "token differs (archive 'tok', this engine 'tok2')" in ext.mismatch(saved, other_tok)
    other_win = ext.record(_storages(), [ext.Declaration("svc", ((WIN, 2 * GIB),), "tok")])
    assert "ranges differ" in ext.mismatch(saved, other_win)
    renamed = ext.record(_storages(), [ext.Declaration("svc2", d.ranges, "tok")])
    assert "the archive declares ['svc'], this engine ['svc2']" in ext.mismatch(saved, renamed)
    assert "the archive declares ['svc'], this engine []" in ext.mismatch(
        saved, ext.record(_storages(), [])
    )
    # Same windows and token, but a tensor moved (the owner broke its promise):
    # refused, never relocated.
    moved = ext.record(_storages(shift=0x40000), [d])
    assert "W_UK_T in external weights lies at 0x420000042000" in ext.mismatch(saved, moved)
    fewer = ext.record(_storages()[1:], [d])
    assert "1 model tensors in external weights differ" in ext.mismatch(saved, fewer)


def test_long_tokens_are_shortened_in_reasons():
    d = ext.Declaration("svc", ((WIN, GIB),), "a" * 100)
    e = ext.Declaration("svc", ((WIN, GIB),), "b" * 100)
    reason = ext.mismatch(ext.record([], [d]), ext.record([], [e]))
    assert "a" * 48 + "..." in reason and "a" * 49 not in reason
