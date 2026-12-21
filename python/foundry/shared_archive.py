# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Shared rank-bound archives: one archive directory for every rank of a world.

Ranks can share graphs of one world width when they differ only in a few
kernel-parameter words (an all-to-all kernel's rank argument) and in words that
differ between any two SAVEs (capture noise). A *binding* lets every rank of
the same world width LOAD one rank's directory (the canonical rank's): it lists
the exact sites of the rank-dependent words, and at LOAD each one is written
with this rank's value as the ``.cugraph`` is read, after checking that it holds
the canonical rank's value (``ops.set_param_patches``, include/ParamPatch.h).

Scope: one world width, any rank (and any survivor set of that width). An
archive does not serve another width.

Producing a binding (both write the same format, :data:`FORMAT`):

- :func:`derive` diffs every rank's directory of one SAVE. Everything outside
  kernel-parameter words must be identical. Each differing word is a declared
  rank argument (a kernel the integration names in its :class:`RankArgument`
  list, holding the rank on every rank; with ``param=None`` the parameter is
  found on these captures, so the index of a library build need not be known),
  capture noise (the same site, file, node, parameter and offset, also differs
  between two SAVEs of one rank: ``controls`` or a noise file, reused as
  captured), or unexplained: any unexplained word refuses (:class:`Refused`),
  and nothing is written.
- :func:`bind_declared` reads one rank's directory only (no second rank, e.g.
  a single-rank SAVE): every node a declaration names gets a site at the
  declared parameter, which must hold the canonical rank's value. It cannot see
  undeclared differences; the binding says so (``method: "declared"``).
  :func:`plan` refuses these bindings unless passed ``allow_declared=True``.

LOAD: :func:`plan` checks a binding against this rank and the canonical
directory (format, rank, the integration's pin of the binding bytes, library
builds, every file's size and sha256, every site's value) and returns the
patches, or raises :class:`Refused` (the integration then starts natively);
:func:`apply` installs them before the graph loads start.

    python -m foundry.shared_archive derive <workspace> [--control <ws>] [--noise <file>] ...
    python -m foundry.shared_archive declare <rank_dir> --ranks 0-3 --arg <name>=<param> ...
    python -m foundry.shared_archive check <binding> <rank_dir> --rank <r> [--pin <sha256>]
    python -m foundry.shared_archive noise <workspace> <control> --out <file>

Stdlib only (``apply`` imports ``foundry.ops``).
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import hashlib
import json
import os
import struct
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

FORMAT = "foundry-rank-binding/1"
NOISE_FORMAT = "foundry-noise/2"
BINDING_FILE = "rank_binding.json"


class Refused(Exception):
    """No binding (derive, bind_declared), or this rank must not LOAD the shared
    directory (plan); the message says why."""


@dataclasses.dataclass(frozen=True)
class RankArgument:
    """A kernel argument that holds the rank: in every kernel node whose name
    contains all of ``kernel``, the ``width``-byte word at ``offset`` of
    parameter ``param`` is ``rank``. ``param=None``: :func:`derive` finds the
    parameter on the SAVE's own captures (it differs with the library build)."""

    name: str
    kernel: tuple[str, ...]
    param: int | None = None
    offset: int = 0
    width: int = 4

    def matches(self, kernel_name: str) -> bool:
        return all(s in kernel_name for s in self.kernel)


# Rank arguments of all-to-all libraries. The parameter index depends on the build: DeepEP
# low-latency dispatch has the rank at 21 in upstream DeepEP and at 22 in sgl-deep-ep (an
# extra x_global_scale argument at 8), so it is found per SAVE (param=None).
KNOWN_RANK_ARGUMENTS = (
    RankArgument("deep_ep.low_latency_dispatch.rank", ("deep_ep", "internode_ll", "8dispatch")),
    RankArgument("deep_ep.low_latency_combine.rank", ("deep_ep", "internode_ll", "7combine")),
    RankArgument("nixl_ep.dispatch.rank", ("nixl_ep", "ep_kernels", "8dispatch")),
    RankArgument("nixl_ep.combine.rank", ("nixl_ep", "ep_kernels", "7combine")),
)


# ---------------------------------------------------------------------------
# .cugraph kernel parameters (include/BinaryGraphFormat.h)
# ---------------------------------------------------------------------------

_HDR = struct.Struct("<8sIIIIIIII24x")
_SEC = struct.Struct("<IIQQ")
# Mirror validate_header, SectionType and BinNodeEntry in BinaryGraphFormat.h.
_FORMAT_VERSION = 3
_SECTION_STRING_TABLE = 0
_SECTION_NODE_TABLE = 1
_SECTION_KERNEL_PARAM_INDEX = 3
_SECTION_KERNEL_PARAM_DATA = 4
_SECTION_ARG_BUFFER_DATA = 5
_NODE_SIZE = 168
# The BinKernelNode payload starts 8 bytes into BinNodeEntry.
_FUNCTION_NAME = 8 + 36  # function_name_offset, function_name_length
_PARAM_REFS = 8 + 120  # param_index_offset, num_params, arg_buffer_offset, arg_buffer_size
_NO_ARGS = 0xFFFFFFFF


class _CugraphParams:
    """Where a ``.cugraph`` keeps its kernel parameters, as byte ranges of the
    file: ``names[node]``; ``params[node]`` = [(file offset, size)] per
    parameter (in the param-data section or in the node's argument buffer)."""

    def __init__(self, data: bytes, name: str = ""):
        try:
            self._parse(data, name)
        except struct.error as e:
            raise Refused(f"{name}: truncated .cugraph ({e})") from None

    @staticmethod
    def header(data: bytes, name: str) -> tuple[int, int]:
        if len(data) < _HDR.size:
            raise Refused(f"{name}: truncated .cugraph header")
        magic, version, _flags, n_nodes, _nd, _ng, n_sec, _ns, _kwo = _HDR.unpack_from(data, 0)
        if magic != b"CUGRAPH\0":
            raise Refused(f"{name}: not a .cugraph file")
        if version != _FORMAT_VERSION:
            raise Refused(f"{name}: unsupported .cugraph version {version}")
        return n_nodes, n_sec

    def _parse(self, data: bytes, name: str) -> None:
        n_nodes, n_sec = self.header(data, name)
        sec: dict[int, tuple[int, int]] = {}
        for i in range(n_sec):
            t, _p, off, size = _SEC.unpack_from(data, _HDR.size + _SEC.size * i)
            if off + size > len(data):
                raise Refused(f"{name}: section {t} ends past the file")
            sec[t] = (off, size)
        s_off, s_size = sec.get(_SECTION_STRING_TABLE, (0, 0))
        n_off, n_size = sec.get(_SECTION_NODE_TABLE, (0, 0))
        i_off, i_size = sec.get(_SECTION_KERNEL_PARAM_INDEX, (0, 0))
        d_off, d_size = sec.get(_SECTION_KERNEL_PARAM_DATA, (0, 0))
        a_off, a_size = sec.get(_SECTION_ARG_BUFFER_DATA, (0, 0))
        if n_nodes * _NODE_SIZE > n_size:
            raise Refused(f"{name}: {n_nodes} nodes do not fit the node table")
        self.size = len(data)
        self.names: dict[int, str] = {}
        self.params: dict[int, list[tuple[int, int]]] = {}
        for n in range(n_nodes):
            e = n_off + _NODE_SIZE * n
            if data[e + 4] != 0:  # not a kernel node
                continue
            fn_off, fn_len = struct.unpack_from("<II", data, e + _FUNCTION_NAME)
            pio, npar, abo, abs_ = struct.unpack_from("<IIII", data, e + _PARAM_REFS)
            if fn_off + fn_len > s_size:
                raise Refused(f"{name}: node {n}: function name out of range")
            self.names[n] = data[s_off + fn_off : s_off + fn_off + fn_len].decode(errors="replace")
            if abo == _NO_ARGS:
                block, block_size = d_off, d_size
            else:
                if abo + abs_ > a_size:
                    raise Refused(f"{name}: node {n}: argument buffer out of range")
                block, block_size = a_off + abo, abs_
            spans = []
            for j in range(npar):
                if pio + 8 * j + 8 > i_size:
                    raise Refused(f"{name}: node {n}: parameter index out of range")
                doff, size = struct.unpack_from("<II", data, i_off + pio + 8 * j)
                # An extra-style launch can pass just a prefix of the final
                # parameter (e.g. NCCL declares 4096 bytes but passes 288).
                # Ordinary param data must always contain the full value.
                if abo != _NO_ARGS and j == npar - 1 and doff < block_size:
                    size = min(size, block_size - doff)
                if doff + size > block_size:
                    raise Refused(f"{name}: node {n} param {j}: out of range")
                spans.append((block + doff, size))
            self.params[n] = spans
        # every parameter byte range, sorted, for mapping a file offset to its word
        self._spans = sorted(
            (start, start + size, n, j)
            for n, ps in self.params.items()
            for j, (start, size) in enumerate(ps)
            if size
        )
        self._starts = [s[0] for s in self._spans]

    def word_at(self, at: int) -> tuple[int, int, int, int] | None:
        """(node, param, byte offset in it, width) of the parameter word holding
        file byte ``at``: 4-byte words from the parameter start, single bytes in
        its tail; None outside every parameter."""
        i = bisect.bisect_right(self._starts, at) - 1
        if i < 0:
            return None
        start, end, n, j = self._spans[i]
        if at >= end:
            return None
        o = at - start
        if (o // 4) * 4 + 4 <= end - start:
            return n, j, (o // 4) * 4, 4
        return n, j, o, 1

    def site(self, node: int, param: int, offset: int, width: int) -> int:
        """File offset of a site; ValueError when it does not exist."""
        if node not in self.params:
            raise ValueError(f"node {node} is not a kernel node")
        ps = self.params[node]
        if not 0 <= param < len(ps) or offset < 0 or width <= 0 or offset + width > ps[param][1]:
            raise ValueError(f"node {node} ({self.names[node][:80]}): no param {param} +{offset}")
        return ps[param][0] + offset


def _diff_offsets(a: bytes, b: bytes, lo: int = 0, hi: int | None = None) -> Iterable[int]:
    """Offsets where a and b (same length) differ."""
    hi = len(a) if hi is None else hi
    if a[lo:hi] == b[lo:hi]:
        return
    if hi - lo <= 64:
        yield from (i for i in range(lo, hi) if a[i] != b[i])
        return
    mid = (lo + hi) // 2
    yield from _diff_offsets(a, b, lo, mid)
    yield from _diff_offsets(a, b, mid, hi)


def _value(data: bytes, at: int, width: int) -> int:
    return int.from_bytes(data[at : at + width], "little")


# ---------------------------------------------------------------------------
# Archive directories
# ---------------------------------------------------------------------------


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def archive_files(rank_dir: str) -> list[str]:
    """Every file of a rank directory (relative paths, sorted) except the JSON
    twins of ``.cugraph`` files: with patches set, LOAD never builds from them."""
    out = []
    for root, _dirs, files in os.walk(rank_dir):
        for f in files:
            out.append(os.path.relpath(os.path.join(root, f), rank_dir))
    names = set(out)
    if not any(f.endswith(".cugraph") for f in names):
        raise Refused(f"{rank_dir}: no .cugraph files")
    nested = sorted(f for f in names if f.endswith(".cugraph") and os.sep in f)
    if nested:
        # The patches are matched to a .cugraph by file name when it is read.
        raise Refused(f"{rank_dir}: .cugraph files in subdirectories: {nested[:3]}")
    return sorted(f for f in out if not (f.endswith(".json") and f[:-5] + ".cugraph" in names))


def rank_dirs(workspace: str) -> dict[int, str]:
    """``rank_<r>`` directories of a SAVE workspace."""
    out = {}
    for d in os.listdir(workspace):
        p = os.path.join(workspace, d)
        if d.startswith("rank_") and d[5:].isdigit() and os.path.isdir(p):
            out[int(d[5:])] = p
    return dict(sorted(out.items()))


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


# ---------------------------------------------------------------------------
# Noise: positions that differ between two SAVEs of one rank
# ---------------------------------------------------------------------------


def noise_positions(rank_dir: str, control_dir: str) -> set[tuple[str, int, int, int]]:
    """The site (file, node, param, byte offset) of every parameter word that differs
    between two SAVEs of the same rank; Refused when they differ outside kernel
    parameters. A site, not a kernel: another node of the same kernel can hold a
    pointer that is stable per rank and differs between ranks."""
    files = archive_files(rank_dir)
    if archive_files(control_dir) != files:
        raise Refused(f"{control_dir}: other files than {rank_dir}")
    out: set[tuple[str, int, int, int]] = set()
    for f in (f for f in files if f.endswith(".cugraph")):  # other files: compared across ranks
        a, b = _read(os.path.join(rank_dir, f)), _read(os.path.join(control_dir, f))
        if len(a) != len(b):
            raise Refused(f"{control_dir}/{f}: {len(b)} bytes, {len(a)} in {rank_dir}")
        g = _CugraphParams(a, f)
        for at in _diff_offsets(a, b):
            w = g.word_at(at)
            if w is None:
                raise Refused(f"{control_dir}/{f}: differs outside kernel parameters at {at}")
            out.add((f, w[0], w[1], w[2]))
    return out


def read_noise(path: str) -> set[tuple[str, int, int, int]]:
    with open(path) as f:
        doc = json.load(f)
    if doc.get("format") != NOISE_FORMAT:
        raise Refused(
            f"{path}: not a {NOISE_FORMAT} file (noise files of earlier formats name kernels, "
            "not sites; collect it again)"
        )
    return {(str(f), int(n), int(p), int(o)) for f, n, p, o in doc["positions"]}


def write_noise(
    path: str, positions: Iterable[tuple[str, int, int, int]], source: str = ""
) -> None:
    _write_json(
        path,
        {"format": NOISE_FORMAT, "source": source, "positions": sorted(map(list, positions))},
    )


# ---------------------------------------------------------------------------
# Producing a binding
# ---------------------------------------------------------------------------


def _files_doc(rank_dir: str, files: Sequence[str]) -> dict[str, dict[str, Any]]:
    return {
        f: {
            "size": os.path.getsize(os.path.join(rank_dir, f)),
            "sha256": _sha256(os.path.join(rank_dir, f)),
        }
        for f in files
    }


def _binding(method, canonical, ranks, builds, files, rules, sites, evidence) -> dict[str, Any]:
    return {
        "format": FORMAT,
        "method": method,
        "canonical": canonical,
        "ranks": sorted(ranks),
        "world_size": len(ranks),
        "builds": dict(sorted((builds or {}).items())),
        "files": files,
        "rules": rules,
        "sites": sites,
        "evidence": evidence,
    }


def _rules(declarations: Sequence[RankArgument], found: Mapping[str, tuple[int, int]]):
    """Rule per declaration that has sites: value = a + k * rank (a rank argument: 0 + 1 * rank)."""
    out, ids = [], {}
    for d in declarations:
        if d.name in found:
            ids[d.name] = len(out)
            p, o = found[d.name]
            out.append({"name": d.name, "a": 0, "k": 1, "width": d.width, "param": p, "offset": o})
    return out, ids


def derive(
    workspace: str,
    declarations: Sequence[RankArgument] = KNOWN_RANK_ARGUMENTS,
    canonical: int = 0,
    controls: Sequence[str] = (),
    noise: Iterable[tuple[str, int, int, int]] = (),
    builds: Mapping[str, str] | None = None,
    ignore_files: Sequence[str] = (),
) -> dict[str, Any]:
    """The binding of a SAVE workspace (every ``rank_<r>``), or Refused.

    ``controls``: other SAVE workspaces of the same world (their ``rank_<r>``
    give noise sites); ``noise``: sites from a noise file;
    ``builds``: library builds of this SAVE (recorded, checked at LOAD);
    ``ignore_files``: files the integration checks itself (e.g. a per-rank config)."""
    dirs = rank_dirs(workspace)
    if canonical not in dirs or len(dirs) < 2:
        raise Refused(f"{workspace}: needs rank_{canonical} and at least one other rank_<r>")
    problems: list[str] = []
    files = archive_files(dirs[canonical])
    for r, d in dirs.items():
        if archive_files(d) != files:
            raise Refused(f"rank {r}: other files than rank {canonical}")
    noise = set(noise)
    sources = [f"{len(noise)} positions given"] if noise else []
    for ctl in controls:
        cdirs = rank_dirs(ctl)
        n0 = len(noise)
        for r, d in dirs.items():
            if r in cdirs:
                noise |= noise_positions(d, cdirs[r])
        sources.append(f"{ctl}: {len(noise) - n0} new positions")
    for f in files:
        if f.endswith(".cugraph") or os.path.basename(f) in ignore_files:
            continue
        digests = {r: _sha256(os.path.join(d, f)) for r, d in dirs.items()}
        if len(set(digests.values())) != 1:
            problems.append(f"{f}: differs between ranks")

    noise_words = 0
    unexplained: list[str] = []

    def classify(f: str, n: int, name: str, j: int, o: int, vals: Mapping[int, int]) -> None:
        nonlocal noise_words
        if (f, n, j, o) in noise:
            noise_words += 1
        else:
            unexplained.append(f"{f} node {n} ({name[:80]}) param {j} +{o}: {dict(vals)}")

    # Pass over the graphs: the words that differ between ranks, with every rank's value.
    # Words of undeclared kernels are classified at once; declared kernels wait for the
    # parameter index of their declaration.
    declared_nodes = []  # (file, node, name, declaration, {(param, offset, width): {rank: value}})
    for f in (f for f in files if f.endswith(".cugraph")):
        cb = _read(os.path.join(dirs[canonical], f))
        g = _CugraphParams(cb, f)
        bufs = {canonical: cb}
        for r, d in dirs.items():
            b = cb if r == canonical else _read(os.path.join(d, f))
            if len(b) != len(cb):
                problems.append(f"{f}: rank {r} has {len(b)} bytes, rank {canonical} {len(cb)}")
            else:
                bufs[r] = b
        words: dict[int, dict[tuple[int, int, int], dict[int, int]]] = {}
        for r, b in bufs.items():
            for at in _diff_offsets(cb, b) if r != canonical else ():
                w = g.word_at(at)
                if w is None:
                    problems.append(f"{f}: rank {r} differs outside kernel parameters (byte {at})")
                    break
                n, j, o, width = w
                if (j, o, width) not in words.setdefault(n, {}):
                    start = g.params[n][j][0] + o
                    words[n][(j, o, width)] = {q: _value(x, start, width) for q, x in bufs.items()}
        for n, name in g.names.items():
            d = next((d for d in declarations if d.matches(name)), None)
            if d is not None:
                declared_nodes.append((f, n, name, d, words.get(n, {})))
            else:
                for (j, o, _w), vals in words.get(n, {}).items():
                    classify(f, n, name, j, o, vals)

    # The parameter of each declaration: given, or the one word that holds the rank on every
    # rank in its kernels (found per build).
    found: dict[str, tuple[int, int]] = {}
    for d in declarations:
        nodes = [x for x in declared_nodes if x[3] is d]
        if not nodes:
            continue
        if d.param is not None:
            found[d.name] = (d.param, d.offset)
            continue
        cand = {
            (j, o)
            for _f, _n, _name, _d, ws in nodes
            for (j, o, w), vals in ws.items()
            if w == d.width and all(v == r for r, v in vals.items())
        }
        if len(cand) == 1:
            found[d.name] = cand.pop()
        else:
            problems.append(f"{d.name}: the rank is held at {sorted(cand) or 'no'} parameter(s)")
    raw_sites: list[tuple[str, int, str, str]] = []
    for f, n, name, d, ws in declared_nodes:
        if d.name not in found:
            continue
        j0, o0 = found[d.name]
        vals = ws.get((j0, o0, d.width))
        if vals is None or any(v != r for r, v in vals.items()):
            problems.append(
                f"{f} node {n}: {d.name} at param {j0} +{o0} does not hold the rank: {vals}"
            )
            continue
        raw_sites.append((f, n, name, d.name))
        for (j, o, _w), v in ws.items():
            if (j, o) != (j0, o0):
                classify(f, n, name, j, o, v)
    if problems or unexplained:
        msg = problems[:10] + [f"unexplained: {u}" for u in unexplained[:10]]
        raise Refused(
            f"{len(problems)} problem(s), {len(unexplained)} unexplained word(s): " + "; ".join(msg)
        )
    rules, ids = _rules(declarations, found)
    sites = [
        {
            "file": f,
            "node": n,
            "kernel": name,
            "param": found[dn][0],
            "offset": found[dn][1],
            "rule": ids[dn],
            "expect": canonical,
        }
        for f, n, name, dn in sorted(raw_sites)
    ]
    evidence = {
        "ranks_compared": sorted(dirs),
        "sites_by_rule": {
            r["name"]: sum(s["rule"] == i for s in sites) for i, r in enumerate(rules)
        },
        "noise_words": noise_words,
        "noise_positions": len(noise),
        "noise_sources": sources,
        "ignored_files": sorted(ignore_files),
        "unexplained": 0,
    }
    return _binding(
        "derived",
        canonical,
        dirs,
        builds,
        _files_doc(dirs[canonical], files),
        rules,
        sites,
        evidence,
    )


def bind_declared(
    rank_dir: str,
    declarations: Sequence[RankArgument],
    ranks: Iterable[int],
    canonical: int = 0,
    builds: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """The binding of one rank's archive from declarations alone (no second rank's capture):
    every kernel node a declaration names gets a site at its parameter, which must hold
    ``canonical``. Every declaration needs ``param``. Refused otherwise.

    Prefer :func:`derive` with all ranks. A single capture cannot reveal different
    weight addresses on other ranks. The caller must independently establish that
    all undeclared arguments are safe to reuse before sharing this archive.
    """
    ranks = sorted(set(ranks))
    if canonical not in ranks:
        raise Refused(f"canonical rank {canonical} is not one of {ranks}")
    for d in declarations:
        if d.param is None:
            raise Refused(f"{d.name}: no parameter index (only derive finds it)")
    files = archive_files(rank_dir)
    raw_sites, problems = [], []
    for f in (f for f in files if f.endswith(".cugraph")):
        data = _read(os.path.join(rank_dir, f))
        g = _CugraphParams(data, f)
        for n, name in sorted(g.names.items()):
            d = next((d for d in declarations if d.matches(name)), None)
            if d is not None:
                try:
                    at = g.site(n, d.param, d.offset, d.width)
                except ValueError as e:
                    problems.append(f"{f}: {d.name}: {e}")
                    continue
                v = _value(data, at, d.width)
                if v != canonical:
                    problems.append(f"{f} node {n}: {d.name} holds {v}, not rank {canonical}")
                else:
                    raw_sites.append((f, n, name, d.name))
    if problems:
        raise Refused(f"{len(problems)} problem(s): " + "; ".join(problems[:10]))
    found = {
        d.name: (d.param, d.offset) for d in declarations if any(s[3] == d.name for s in raw_sites)
    }
    rules, ids = _rules(declarations, found)
    sites = [
        {
            "file": f,
            "node": n,
            "kernel": name,
            "param": found[dn][0],
            "offset": found[dn][1],
            "rule": ids[dn],
            "expect": canonical,
        }
        for f, n, name, dn in raw_sites
    ]
    evidence = {
        "ranks_compared": [canonical],
        "sites_by_rule": {
            r["name"]: sum(s["rule"] == i for s in sites) for i, r in enumerate(rules)
        },
        "declarations": [dataclasses.asdict(d) for d in declarations],
    }
    return _binding(
        "declared", canonical, ranks, builds, _files_doc(rank_dir, files), rules, sites, evidence
    )


def _write_json(path: str, obj: Any) -> bytes:
    data = (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode()
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return data


def write_binding(path: str, binding: Mapping[str, Any]) -> str:
    """Write a binding; returns its pin (sha256 of the bytes written), which the
    integration records in its own archive manifest and passes to :func:`plan`."""
    return hashlib.sha256(_write_json(path, binding)).hexdigest()


def binding_digest(path: str) -> str:
    return _sha256(path)


# ---------------------------------------------------------------------------
# LOAD
# ---------------------------------------------------------------------------


def plan(
    binding_path: str,
    rank_dir: str,
    rank: int,
    *,
    pin: str | None = None,
    builds: Mapping[str, str] | None = None,
    world_size: int | None = None,
    verify: str = "sha256",
    allow_declared: bool = False,
) -> list[tuple]:
    """Patches for ``rank`` to LOAD ``rank_dir`` (the canonical rank's directory) with
    the binding at ``binding_path``, as :func:`apply` / ``ops.set_param_patches`` take
    them; Refused with the reason otherwise. ``pin``: the binding's sha256 as the
    integration's manifest records it; ``builds``: this process's library builds;
    ``verify``: ``"sha256"`` (every file's hash) or ``"size"`` (sizes; the sites are
    checked either way). Only set ``allow_declared=True`` if the integration has
    verified that the single capture is safe to reuse on every rank."""
    try:
        raw = _read(binding_path)
    except OSError as e:
        raise Refused(f"{binding_path}: cannot read the binding ({e})") from None
    if pin is not None and hashlib.sha256(raw).hexdigest() != pin:
        raise Refused(f"{binding_path}: sha256 is not the pinned {pin}")
    try:
        b = json.loads(raw)
    except (ValueError, RecursionError) as e:
        raise Refused(f"{binding_path}: not JSON ({e})") from None
    if not isinstance(b, dict) or b.get("format") != FORMAT:
        raise Refused(f"{binding_path}: not a {FORMAT} binding")
    if b.get("method") == "declared":
        if allow_declared is not True:
            raise Refused(f"{binding_path}: declared binding requires allow_declared=True")
    elif b.get("method") != "derived":
        raise Refused(f"{binding_path}: unknown binding method {b.get('method')!r}")
    try:
        return _plan(b, rank_dir, rank, builds, world_size, verify)
    except OSError as e:
        raise Refused(f"{rank_dir}: cannot read the archive ({e})") from None
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError) as e:
        raise Refused(f"{binding_path}: malformed binding ({type(e).__name__}: {e})") from None


def _plan(b, rank_dir, rank, builds, world_size, verify) -> list[tuple]:
    if rank not in b["ranks"]:
        raise Refused(f"rank {rank} is not one of the binding's ranks {b['ranks']}")
    if world_size is not None and world_size != b["world_size"]:
        raise Refused(f"world size {world_size}, the binding's is {b['world_size']}")
    if builds is not None and dict(builds) != b["builds"]:
        raise Refused(f"library builds {dict(builds)}, the binding's are {b['builds']}")
    if verify not in ("sha256", "size"):
        raise ValueError(f"verify={verify!r}")
    files = archive_files(rank_dir)
    if files != sorted(b["files"]):
        extra, missing = set(files) - set(b["files"]), set(b["files"]) - set(files)
        raise Refused(
            f"{rank_dir}: files differ from the binding's: extra {sorted(extra)[:5]}, "
            f"missing {sorted(missing)[:5]}"
        )
    by_file: dict[str, list[dict]] = {}
    for s in b["sites"]:
        by_file.setdefault(s["file"], []).append(s)
    unbound = sorted(set(by_file) - set(b["files"]))
    if unbound:
        raise Refused(f"the binding has sites in files it does not bind: {unbound[:3]}")
    rules = b["rules"]
    patches = []
    for f, meta in b["files"].items():
        path = os.path.join(rank_dir, f)
        if os.path.getsize(path) != meta["size"]:
            raise Refused(f"{path}: {os.path.getsize(path)} bytes, the binding's {meta['size']}")
        sites = by_file.get(f, [])
        if verify == "size" and not sites:
            if f.endswith(".cugraph"):
                with open(path, "rb") as stream:
                    _CugraphParams.header(stream.read(_HDR.size), f)
            continue
        data = _read(path)
        if verify == "sha256" and hashlib.sha256(data).hexdigest() != meta["sha256"]:
            raise Refused(f"{path}: sha256 differs from the binding's")
        if not sites:
            if f.endswith(".cugraph"):
                _CugraphParams.header(data, f)
            continue
        g = _CugraphParams(data, f)
        for s in sites:
            rule = rules[s["rule"]]
            width = int(rule["width"])
            try:
                at = g.site(int(s["node"]), int(s["param"]), int(s["offset"]), width)
            except ValueError as e:
                raise Refused(f"{path}: {e}") from None
            if g.names[s["node"]] != s["kernel"]:
                raise Refused(
                    f"{path} node {s['node']}: {g.names[s['node']][:80]}, not {s['kernel'][:80]}"
                )
            have = _value(data, at, width)
            if have != s["expect"]:
                where = f"{path} node {s['node']} param {s['param']}"
                raise Refused(f"{where}: holds {have}, expected {s['expect']}")
            value = int(rule["a"]) + int(rule["k"]) * rank
            if not 0 <= value < 1 << (8 * width):
                raise Refused(
                    f"{rule['name']}: value {value} for rank {rank} does not fit {width} bytes"
                )
            patches.append(
                (f, s["kernel"], s["param"], s["offset"], width, value, s["expect"], s["node"])
            )
    return patches


def apply(patches: Sequence[tuple]) -> None:
    """Install ``patches`` (from :func:`plan`) for every ``.cugraph`` read from now on;
    call before the graph loads and the exec-pool prewarm start."""
    from foundry import ops

    ops.set_param_patches(patches)


def clear() -> None:
    from foundry import ops

    ops.set_param_patches([])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _ranks(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, z = part.partition("-")
        out += range(int(a), int(z or a) + 1)
    return out


def _kv(items: Sequence[str] | None) -> dict[str, str]:
    return dict(i.split("=", 1) for i in items or ())


def _summary(b: Mapping[str, Any]) -> str:
    rules = (
        ", ".join(f"{r['name']} param {r['param']} +{r['offset']}" for r in b["rules"]) or "none"
    )
    return (
        f"{b['method']} binding, canonical rank {b['canonical']} for ranks {b['ranks']}: "
        f"{len(b['sites'])} sites ({rules}), {len(b['files'])} files, evidence {b['evidence']}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m foundry.shared_archive")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("derive", help="binding of a SAVE workspace (every rank_<r>)")
    d.add_argument("workspace")
    d.add_argument("--canonical", type=int, default=0)
    d.add_argument("--control", action="append", default=[], help="another SAVE of the same world")
    d.add_argument("--noise", action="append", default=[], help=f"a {NOISE_FORMAT} file")
    d.add_argument("--ignore", action="append", default=[], help="file name not compared")
    d.add_argument("--build", action="append", help="library=build, recorded and checked at LOAD")
    d.add_argument("--out", help=f"default <workspace>/{BINDING_FILE}")
    c = sub.add_parser("declare", help="binding of one rank's directory from declarations")
    c.add_argument("rank_dir")
    c.add_argument("--ranks", required=True, help="e.g. 0-3")
    c.add_argument("--canonical", type=int, default=0)
    c.add_argument(
        "--arg",
        action="append",
        required=True,
        help="<known rank argument>=<param index>, e.g. deep_ep.low_latency_dispatch.rank=21",
    )
    c.add_argument("--build", action="append")
    c.add_argument("--out", required=True)
    k = sub.add_parser("check", help="what plan() decides for one rank")
    k.add_argument("binding")
    k.add_argument("rank_dir")
    k.add_argument("--rank", type=int, required=True)
    k.add_argument("--pin")
    k.add_argument("--allow-declared", action="store_true", help="accept a single-rank binding")
    k.add_argument("--world-size", type=int, help="this world's width (checked)")
    n = sub.add_parser("noise", help="noise positions of two SAVEs of one world")
    n.add_argument("workspace")
    n.add_argument("control")
    n.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "derive":
            noise: set = set()
            for p in a.noise:
                noise |= read_noise(p)
            b = derive(
                a.workspace,
                KNOWN_RANK_ARGUMENTS,
                a.canonical,
                a.control,
                noise,
                _kv(a.build),
                a.ignore,
            )
            out = a.out or os.path.join(a.workspace, BINDING_FILE)
            print(f"[foundry] {_summary(b)}\n[foundry] wrote {out}, sha256 {write_binding(out, b)}")
        elif a.cmd == "declare":
            known = {r.name: r for r in KNOWN_RANK_ARGUMENTS}
            decls = []
            for spec in a.arg:
                name, _, param = spec.partition("=")
                decls.append(dataclasses.replace(known[name], param=int(param)))
            b = bind_declared(a.rank_dir, decls, _ranks(a.ranks), a.canonical, _kv(a.build))
            pin = write_binding(a.out, b)
            print(f"[foundry] {_summary(b)}\n[foundry] wrote {a.out}, sha256 {pin}")
        elif a.cmd == "check":
            patches = plan(
                a.binding,
                a.rank_dir,
                a.rank,
                pin=a.pin,
                world_size=a.world_size,
                allow_declared=a.allow_declared,
            )
            print(f"[foundry] rank {a.rank}: {len(patches)} patches")
        else:
            pos: set = set()
            for r, d in rank_dirs(a.workspace).items():
                cd = os.path.join(a.control, f"rank_{r}")
                if os.path.isdir(cd):
                    pos |= noise_positions(d, cd)
            write_noise(a.out, pos, source=f"{a.workspace} vs {a.control}")
            print(f"[foundry] {len(pos)} noise positions -> {a.out}")
    except Refused as e:
        print(f"[foundry] refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
