# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Weights outside Foundry's region, at addresses their owner keeps fixed.

Restored CUDA graphs hold absolute device addresses. Foundry keeps them valid
for memory in its allocation region (the same allocations at the same offsets
on SAVE and LOAD). Of memory outside the region it knows nothing, so an
integration refuses a model whose weights lie outside it (vLLM: step
``weights_loaded``).

Some owners map weights outside the region at addresses that are fixed by
construction: a weight service whose readers map every allocation at a window
base plus the offset of its slot in a committed layout (Dynamo's GPU Memory
Service with fixed-VA windows), or a loader that maps a file at a fixed
address. Such an owner declares its windows (:func:`declare`) with a *token*
that names what the windows hold: for a fixed-VA service, the window and a
digest of the allocation layout that fixes every address in it. The owner
promises that a process declaring the same windows with the same token maps
the same allocations at the same addresses. Foundry then:

- accepts model storages inside a declared window, not only inside its region;
- on SAVE records the declarations and every model storage inside them
  (tensor name, address, bytes; :func:`record`);
- on LOAD refuses, before anything is restored, unless the same windows are
  declared with the same tokens and every such storage lies at SAVE's address
  with SAVE's size (:func:`mismatch`). Nothing is relocated.

The token carries the owner's promise; the per-storage comparison checks it
where Foundry can see. Memory whose address the driver picks per process
(CUDA IPC handles) has no fixed address and must not be declared.

Engine-neutral: no torch, no vLLM. Declarations are process state (one entry
per name; a later declaration of a name replaces it).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

# Version of the archived record (``record``); a LOAD refuses another.
RECORD_FORMAT = 1


@dataclass(frozen=True)
class Declaration:
    """``ranges``: ``(start, size)`` windows, sorted. ``token``: what they hold."""

    name: str
    ranges: tuple[tuple[int, int], ...]
    token: str

    def windows(self) -> list[tuple[int, int]]:
        return [(start, start + size) for start, size in self.ranges]

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ranges": [[start, size] for start, size in self.ranges],
            "token": self.token,
        }


_declared: dict[str, Declaration] = {}


def declare(name: str, ranges: Iterable[tuple[int, int]], token: str) -> Declaration:
    """Declare ``ranges`` (``(start, size)`` in bytes) as memory ``name``'s owner
    maps at fixed addresses, holding what ``token`` names. Malformed arguments
    raise ``ValueError`` (a caller bug, the same on every rank); whether the
    windows can be used (e.g. they overlap Foundry's region) is decided at the
    weight check, where the ranks agree."""
    if not isinstance(name, str) or not name:
        raise ValueError("[foundry] external weights need a non-empty name")
    if not isinstance(token, str) or not token:
        raise ValueError(f"[foundry] external weights {name!r} need a non-empty token")
    norm = []
    for r in ranges:
        start, size = (int(x) for x in r)
        if start < 0 or size <= 0:
            raise ValueError(
                f"[foundry] external weights {name!r}: bad range (start {start:#x}, size {size})"
            )
        norm.append((start, size))
    if not norm:
        raise ValueError(f"[foundry] external weights {name!r} need at least one range")
    decl = Declaration(name, tuple(sorted(norm)), token)
    _declared[name] = decl
    return decl


def declared() -> list[Declaration]:
    """This process's declarations, by name."""
    return [_declared[n] for n in sorted(_declared)]


def clear() -> None:
    _declared.clear()


def windows(decls: Iterable[Declaration]) -> list[tuple[int, int]]:
    """``[start, end)`` of every declared range."""
    return sorted(w for d in decls for w in d.windows())


def _overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def declaration_refusal(decls: Iterable[Declaration], region: tuple[int, int]) -> str | None:
    """Why the declared windows cannot be used with Foundry's ``region``
    (``[start, end)``), or None: a window inside the region would be handed out
    by Foundry's allocator too, and two declarations must not claim one range."""
    owned = []
    for d in decls:
        for w in d.windows():
            if _overlap(w, region):
                return (
                    f"external weights {d.name!r} declare [{w[0]:#x}, {w[1]:#x}), which overlaps "
                    f"Foundry's region [{region[0]:#x}, {region[1]:#x})"
                )
            for other, ow in owned:
                if _overlap(w, ow):
                    return (
                        f"external weights {d.name!r} and {other!r} declare overlapping ranges "
                        f"at {max(w[0], ow[0]):#x}"
                    )
            owned.append((d.name, w))
    return None


def inside(ptr: int, nbytes: int, wins: Iterable[tuple[int, int]]) -> bool:
    """Whether ``[ptr, ptr + nbytes)`` lies inside one of ``wins``."""
    return any(start <= ptr and ptr + nbytes <= end for start, end in wins)


def record(
    storages: Iterable[tuple[str, int, int]], decls: Iterable[Declaration]
) -> dict[str, Any]:
    """What SAVE archives and LOAD compares: the declarations and every model
    storage inside a declared window, as ``{tensor name: [address, bytes]}``
    (``storages``: ``(tensor name, storage address, storage bytes)``; every name
    of a shared storage is kept)."""
    decls = list(decls)
    wins = windows(decls)
    inner = {
        name: [int(ptr), int(nbytes)]
        for name, ptr, nbytes in storages
        if nbytes > 0 and inside(ptr, nbytes, wins)
    }
    return {
        "format": RECORD_FORMAT,
        "declared": [d.to_json() for d in sorted(decls, key=lambda d: d.name)],
        "storages": dict(sorted(inner.items())),
    }


def _short(token: str, n: int = 48) -> str:
    return token if len(token) <= n else token[:n] + "..."


def mismatch(saved: Mapping[str, Any] | None, current: Mapping[str, Any]) -> str | None:
    """LOAD: why this engine's external weights (``current``, a :func:`record`)
    are not where SAVE's (``saved``; None: the archive has no record) were, or
    None when the graphs may be restored."""
    cur_decl = {d["name"]: d for d in current.get("declared", [])}
    if saved is None:
        if not cur_decl:
            return None
        return (
            f"this engine declares external weights {sorted(cur_decl)} and the archive has no "
            "record of SAVE's (saved without them, or by an older integration)"
        )
    if saved.get("format") != RECORD_FORMAT:
        return f"the archive's external-weights record has format {saved.get('format')!r}"
    old_decl = {d["name"]: d for d in saved.get("declared", [])}
    if old_decl.keys() != cur_decl.keys():
        return (
            f"external weights differ: the archive declares {sorted(old_decl)}, this engine "
            f"{sorted(cur_decl)}"
        )
    for name in sorted(cur_decl):
        old, cur = old_decl[name], cur_decl[name]
        if [list(r) for r in old["ranges"]] != [list(r) for r in cur["ranges"]]:
            return f"external weights {name!r}: their ranges differ from SAVE's"
        if old["token"] != cur["token"]:
            return (
                f"external weights {name!r}: token differs (archive {_short(old['token'])!r}, "
                f"this engine {_short(cur['token'])!r})"
            )
    old_st, cur_st = saved.get("storages", {}), current.get("storages", {})
    if old_st.keys() != cur_st.keys():
        diff = sorted(old_st.keys() ^ cur_st.keys())
        return (
            f"{len(diff)} model tensors in external weights differ from SAVE's (e.g. {diff[:2]}; "
            f"SAVE {len(old_st)}, this engine {len(cur_st)})"
        )
    for name in sorted(cur_st):
        if list(old_st[name]) != list(cur_st[name]):
            (p0, n0), (p1, n1) = old_st[name], cur_st[name]
            return (
                f"tensor {name} in external weights lies at {p1:#x} ({n1} bytes), SAVE's at "
                f"{p0:#x} ({n0} bytes); restored graphs would read the wrong memory"
            )
    return None
