# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Configuration of the Foundry vLLM integration: one TOML file per engine.

The TOML selects the mode (``none`` / ``save`` / ``load``), Foundry's
virtual-address region and the archive directory. Every key is optional::

    mode = "save"  # or "load"; FOUNDRY_VLLM_MODE overrides it
    base_addr = 0x600000000000  # must match between SAVE and LOAD
    region_size = "512GB"
    # workspace_root = "/abs/archive"  # default: keyed under VLLM_CACHE_ROOT;
    #                                  # a relative path is relative to this TOML
    scratch_space_size = "2GB"
    # hook_library_path = "/abs/path/libcuda_hook.so"   # default: next to foundry.ops

    [lean_load]  # LOAD-only shortcuts, off by default (SAVE is unchanged)
    skip_restore_warmup = true

    [experimental]  # off by default
    skip_jit_warmup = false

    # accept_external_weights = true  # weights its loader declares at fixed
    #                                 # addresses (api.declare_external_weights)

    [identity]  # launch details the graphs do not depend on (recorded)
    excluded_fields = ["parallel_config.eplb_config.initial_placement"]
    excluded_env = ["VLLM_MY_LAUNCH_SWITCH"]

The configuration is loaded once per process into a module-level singleton.
Nothing here imports vLLM or touches the GPU.
"""

from __future__ import annotations

import enum
import hashlib
import importlib.util
import json
import logging
import os
from collections.abc import Iterable
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

logger = logging.getLogger("vllm.foundry.config")

# Written first into a rank's archive directory, right after SAVE creates it,
# so that a SAVE that stops early leaves a directory the next SAVE may replace.
SAVE_STARTED = "save_started.json"
# Written last into a rank's archive directory by a SAVE that finished.
SAVE_COMPLETE = "save_complete.json"
# SAVE's KV cache budget, written at the "kv_cache" layout point.
KV_CACHE_BUDGET = "kv_cache_budget.json"
# The memory plan: the sizes vLLM's profiling measured in a recording start
# (a SAVE that found no plan for this engine). SAVE and LOAD size the KV cache
# from it and run no profiling pass (hooks.replay_kv_budget). SAVE keeps it
# when it replaces the rank directory.
MEMORY_PLAN = "memory_plan.json"
# Files only a Foundry SAVE writes into a rank directory. SAVE replaces an
# existing rank directory only when it holds one of them (or nothing).
ARCHIVE_MARKERS = (
    SAVE_STARTED,
    SAVE_COMPLETE,
    KV_CACHE_BUDGET,
    MEMORY_PLAN,
    "identity.json",
    "final_alloc_offset.json",
    "graph_manifest.json",
)


class CUDAGraphExtensionMode(str, enum.Enum):
    NONE = "none"
    SAVE = "save"
    LOAD = "load"


# Switches of earlier revisions that the memory plan replaced: accepted with a
# warning and ignored, so an existing TOML keeps working.
RETIRED_SWITCHES = {
    "lean_load": frozenset({"skip_graph_memory_estimate"}),
    "experimental": frozenset({"skip_profile_run", "skip_cudagraph_memory_profile"}),
}


@dataclass
class ExperimentalConfig:
    """Lean SAVE/LOAD switches. EXPERIMENTAL: off by default and kept for a
    follow-up; see docs/vllm/overview.md for what was validated.

    Each switch changes the allocation sequence, so it must have the same value
    on SAVE and LOAD (the archive identity records them):

    - ``skip_capture_warmup``: skip the eager warmup forward before each capture;
    - ``skip_jit_warmup``: skip the runner's ``warmup_kernels`` pass.

    vLLM's memory profiling (the profile run and the graph-memory estimate)
    needs no switch: with a memory plan SAVE and LOAD skip it alike
    (``MEMORY_PLAN``).
    """

    skip_capture_warmup: bool = False
    skip_jit_warmup: bool = False

    def enabled(self) -> list[str]:
        return [f.name for f in fields(self) if getattr(self, f.name)]


@dataclass
class LeanLoadConfig:
    """LOAD-only shortcuts: off by default (opt-in: SAVE's record cannot see a
    pass that writes into memory allocated before it; docs/vllm/overview.md).

    SAVE runs vLLM's passes as usual and records what each one left: what it
    holds in Foundry's region (allocations, carved reservations) and live
    tensors in torch's caching allocator. LOAD skips a pass only when the
    archive shows it left nothing, and every rank agrees. Otherwise LOAD runs
    the pass as SAVE did (no native fallback: the archive stays usable). SAVE
    does the same whatever these say, so they are not in the archive identity
    and need no new SAVE:

    - ``skip_restore_warmup``: run only the first eager warm-up of each
      capture mode before the restored graphs (it creates vLLM's persistent
      output buffers) and skip the others. A restored graph runs no forward,
      so it needs no warm-up. Needs: the warm-ups LOAD skips left nothing on
      SAVE (a graph could read it).
    """

    skip_restore_warmup: bool = False

    def enabled(self) -> list[str]:
        return [f.name for f in fields(self) if getattr(self, f.name)]


@dataclass
class IdentityConfig:
    """Launch details left out of the archive identity (``identity``): a LOAD
    may then restore an archive saved with another value. For settings that
    only feed tensors the graphs read by address, never a captured shape or
    kernel choice, e.g. an expert-placement file EPLB loads into its maps at
    start. Off by default; the exclusions themselves are recorded in the
    identity (an archive restores only under the same exclusions) and logged.

    - ``excluded_fields``: ``"<object path>.<field>"`` of the ``VllmConfig``
      (e.g. ``"parallel_config.eplb_config.initial_placement"``), left out of
      the configuration digest;
    - ``excluded_env``: ``VLLM_*`` names (prefixes) left out of the
      environment digest."""

    excluded_fields: list[str] = field(default_factory=list)
    excluded_env: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        for name in ("excluded_fields", "excluded_env"):
            value = getattr(self, name)
            if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
                raise ValueError(f"[foundry] [identity] {name} must be a list of names: {value!r}")
        for path in self.excluded_fields:
            if "." not in path:
                raise ValueError(
                    f"[foundry] [identity] excluded_fields entry {path!r} is not "
                    "'<config object>.<field>'"
                )
        for name in self.excluded_env:
            if not name.startswith("VLLM_"):
                raise ValueError(f"[foundry] [identity] excluded_env entry {name!r} is not VLLM_*")

    def fields(self) -> tuple[tuple[str, str], ...]:
        """``(object path, field)`` pairs."""
        return tuple(tuple(p.rsplit(".", 1)) for p in self.excluded_fields)  # type: ignore[misc]

    def recorded(self) -> dict[str, list[str]]:
        """What the identity records ({} when nothing is excluded)."""
        out = {}
        if self.excluded_fields:
            out["fields"] = sorted(self.excluded_fields)
        if self.excluded_env:
            out["env"] = sorted(self.excluded_env)
        return out


@dataclass
class CUDAGraphExtensionConfig:
    mode: CUDAGraphExtensionMode = CUDAGraphExtensionMode.NONE
    hook_library_path: str | None = None
    base_addr: int = 0x600000000000
    region_size: str = "512GB"
    # None: default_workspace_root, keyed by the engine's identity, resolved
    # before distributed init (hooks.before_distributed_init).
    workspace_root: str | None = None
    # Set per rank by runtime.setup_graph_extension: <workspace_root>/rank_<N>.
    workspace_dir: str | None = None
    # Space reserved for NCCL's process-dependent allocations. After
    # skip_to_scratch_boundary(), allocations start at base_addr + this size.
    scratch_space_size: str = "2GB"
    lean_load: LeanLoadConfig = field(default_factory=LeanLoadConfig)
    experimental: ExperimentalConfig = field(default_factory=ExperimentalConfig)
    # Weights outside the region that their loader declares at fixed addresses
    # (api.declare_external_weights) are accepted only when this is on.
    accept_external_weights: bool = False
    identity: IdentityConfig = field(default_factory=IdentityConfig)

    @classmethod
    def from_toml(cls, path: str | Path, mode: str | None = None) -> CUDAGraphExtensionConfig:
        with open(path, "rb") as f:
            data = tomllib.load(f)
        return cls.from_mapping(data, source=str(path), mode=mode)

    @classmethod
    def from_mapping(
        cls, data: dict[str, Any], source: str = "<defaults>", mode: str | None = None
    ) -> CUDAGraphExtensionConfig:
        """Build from parsed TOML keys; ``mode``, when given, replaces the
        TOML's. Unknown keys are an error: a misspelt switch must not silently
        change what SAVE and LOAD do."""
        known = {f.name for f in fields(cls)} - {"workspace_dir"}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"[foundry] unknown keys in {source}: {sorted(unknown)}")
        tables = {}
        for name, table_cls in (
            ("lean_load", LeanLoadConfig),
            ("experimental", ExperimentalConfig),
        ):
            table = dict(data.get(name, {}))
            for key in sorted(RETIRED_SWITCHES.get(name, ()) & set(table)):
                del table[key]
                logger.warning(
                    "[foundry] [%s] %s in %s is no longer used: SAVE and LOAD size "
                    "memory from the memory plan and run no profiling pass",
                    name,
                    key,
                    source,
                )
            unknown = set(table) - {f.name for f in fields(table_cls)}
            if unknown:
                raise ValueError(
                    f"[foundry] unknown keys in [{name}] of {source}: {sorted(unknown)}"
                )
            tables[name] = table_cls(**{k: bool(v) for k, v in table.items()})
        ident = dict(data.get("identity", {}))
        unknown = set(ident) - {f.name for f in fields(IdentityConfig)}
        if unknown:
            raise ValueError(f"[foundry] unknown keys in [identity] of {source}: {sorted(unknown)}")
        accept = data.get("accept_external_weights", False)
        if not isinstance(accept, bool):
            raise ValueError(
                f"[foundry] accept_external_weights in {source} must be true or false: {accept!r}"
            )
        base_addr = data.get("base_addr", cls.base_addr)
        workspace_root = data.get("workspace_root")
        if workspace_root is not None and source != "<defaults>":
            # Relative to the TOML, never to the engine's working directory.
            workspace_root = os.path.join(
                os.path.dirname(os.path.abspath(source)), os.path.expanduser(workspace_root)
            )
        hook = data.get("hook_library_path") or detect_hook_library_path()
        return cls(
            mode=CUDAGraphExtensionMode(mode or data.get("mode", cls.mode.value)),
            hook_library_path=hook,
            base_addr=int(base_addr, 0) if isinstance(base_addr, str) else int(base_addr),
            region_size=data.get("region_size", cls.region_size),
            workspace_root=workspace_root,
            scratch_space_size=data.get("scratch_space_size", cls.scratch_space_size),
            accept_external_weights=accept,
            identity=IdentityConfig(**ident),
            **tables,
        )


def detect_hook_library_path() -> str | None:
    """Foundry's driver hook (``libcuda_hook.so``) next to ``foundry.ops``."""
    spec = importlib.util.find_spec("foundry")
    if spec is None or not spec.submodule_search_locations:
        return None
    for location in spec.submodule_search_locations:
        hook = Path(location) / "libcuda_hook.so"
        if hook.exists():
            return str(hook.resolve())
    return None


# Process-local singleton, set by load_graph_extension_config.
_config: CUDAGraphExtensionConfig | None = None


def load_graph_extension_config(
    path: str | None, mode: str | None = None
) -> CUDAGraphExtensionConfig:
    """Load the TOML at ``path`` (None: the defaults) into this process's
    configuration."""
    global _config
    if path is None:
        _config = CUDAGraphExtensionConfig.from_mapping({}, mode=mode)
    else:
        _config = CUDAGraphExtensionConfig.from_toml(path, mode=mode)
    return _config


def get_config() -> CUDAGraphExtensionConfig | None:
    return _config


def get_graph_extension_mode() -> CUDAGraphExtensionMode:
    if _config is None:
        return CUDAGraphExtensionMode.NONE
    return _config.mode


def get_workspace_root() -> str | None:
    return None if _config is None else _config.workspace_root


def require_workspace_dir() -> str:
    """This rank's archive directory; set by ``runtime.setup_graph_extension``."""
    if _config is None or _config.workspace_dir is None:
        raise RuntimeError("[foundry] graph extension is not initialized")
    return _config.workspace_dir


def child_environment(
    cfg: CUDAGraphExtensionConfig | None, environ: dict[str, str] | Any
) -> dict[str, str]:
    """The environment updates an engine process needs to start with Foundry's
    hook under ``cfg`` (see ``api.child_environment``)."""
    from foundry.allocation_region import parse_size

    if cfg is None or cfg.mode == CUDAGraphExtensionMode.NONE:
        return {}
    if not cfg.hook_library_path:
        raise RuntimeError(
            "[foundry] libcuda_hook.so not found next to foundry.ops; set hook_library_path"
        )
    preload = [p for p in environ.get("LD_PRELOAD", "").split(":") if p]
    updates = {
        "LD_PRELOAD": ":".join(
            [cfg.hook_library_path, *(p for p in preload if p != cfg.hook_library_path)]
        ),
        "FOUNDRY_MODE": cfg.mode.value,
        "FOUNDRY_EARLY_RESERVE_BASE": hex(cfg.base_addr),
        "FOUNDRY_EARLY_RESERVE_SIZE": str(parse_size(cfg.region_size)),
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        # vLLM's own startup plan would set the KV size after the archive's
        # identity is computed; Foundry's memory plan replaces it.
        "VLLM_ENABLE_STARTUP_PLAN": "0",
    }
    return updates


def region_identity(cfg: CUDAGraphExtensionConfig) -> dict[str, Any]:
    """The allocation region as the archive identity records it."""
    from foundry.allocation_region import parse_size

    return {
        "base_addr": hex(cfg.base_addr),
        "region_size": parse_size(cfg.region_size),
        "scratch_space_size": parse_size(cfg.scratch_space_size),
    }


def default_workspace_root(cache_root: str, identity: dict[str, Any]) -> str:
    """``<cache_root>/foundry/archive/<16 hex of the sha256 of the identity>``.

    Without ``workspace_root`` in the TOML, the archive goes under vLLM's cache
    (``VLLM_CACHE_ROOT``), keyed by the engine's identity (``identity.py``: the
    vLLM configuration and environment digests, software, GPU, world size), as
    the SGLang integration keys it by its launch arguments: engines that differ
    never share an archive, and a LOAD finds the SAVE of the same deployment."""
    blob = json.dumps(identity, sort_keys=True, default=str).encode()
    key = hashlib.sha256(blob).hexdigest()[:16]
    return os.path.join(os.path.expanduser(cache_root), "foundry", "archive", key)


def save_target_refusal(rank_dir: str | Path) -> str | None:
    """Why SAVE may not replace ``rank_dir``, or None: SAVE deletes an existing
    rank directory, so it must be empty or a Foundry archive."""
    path = Path(rank_dir)
    try:
        if not path.exists():
            return None
        if not path.is_dir():
            return f"{path} exists and is not a directory"
        entries = {p.name for p in path.iterdir()}
    except OSError as e:
        return f"{path} cannot be read: {e}"
    if entries and not entries & set(ARCHIVE_MARKERS):
        return (
            f"{path} is not empty and holds no Foundry archive; SAVE replaces its rank "
            "directory, so it will not delete it (set workspace_root to a Foundry-only directory)"
        )
    return None


def ranges_within(start: int, end: int, ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The (offset, size) ranges that overlap [start, end), in offset order.

    Foundry's ``preallocate_ranges`` / ``extend_preallocation`` clip them to the
    span and round them out to the mapping granularity.
    """
    return sorted((o, n) for o, n in ranges if o + n > start and o < end)


# ---------------------------------------------------------------------------
# Memory layout: what LOAD maps, and when
# ---------------------------------------------------------------------------

# Points of a worker's start, in order, where SAVE records the allocation
# cursor of the region (``final_alloc_offset.json``, "points"). LOAD must reach
# each at the same offset: every address a graph references follows from it.
LAYOUT_POINTS = ("load_model", "weights_loaded", "kv_cache", "capture")

# LOAD maps the ranges live at the end of SAVE in two steps, each right before
# the allocations that land in it, so that LOAD never holds more memory than
# SAVE did at the same point:
#   "weights":  [load_model, weights_loaded), before the weight load;
#   "kv_cache": [kv_cache, end of SAVE), right before the KV cache is
#               allocated (the KV cache, then the graphs' memory).
# Between them LOAD does what SAVE did: nothing with a memory plan, vLLM's
# profiling (allocated and freed as on SAVE) without one.
PREMAP_STEPS = {"weights": "weights_loaded", "kv_cache": None}

# How far SAVE's KV budget may exceed what LOAD's own profiling measured before
# LOAD refuses it: 1 % of the budget, at most 1 GiB (run-to-run noise).
KV_BUDGET_SLACK_MAX = 1 << 30


def layout_mismatch(layout: dict[str, Any], point: str, cursor: int) -> str | None:
    """Why LOAD's allocation cursor at ``point`` breaks SAVE's layout, or None."""
    expected = layout.get("points", {}).get(point)
    if expected is None:
        return f"the archive has no {point!r} layout point (saved by an older integration)"
    if int(expected) != cursor:
        return (
            f"the allocations before {point} differ from SAVE's "
            f"(region offset {cursor:#x}, SAVE {int(expected):#x})"
        )
    return None


def premap_ranges(
    layout: dict[str, Any], step: str, cursor: int
) -> tuple[list[tuple[int, int]], int, int]:
    """``(ranges, end_offset, bytes)`` LOAD maps at ``step`` (``PREMAP_STEPS``):
    the ranges live at the end of SAVE that overlap [cursor, end_offset), and
    how many bytes of them fall inside it."""
    last = PREMAP_STEPS[step]
    end = int(layout["final_alloc_offset"]) if last is None else int(layout["points"][last])
    live = [(int(o), int(n)) for o, n in layout["live_ranges"]]
    ranges = ranges_within(cursor, end, live)
    nbytes = sum(min(o + n, end) - max(o, cursor) for o, n in ranges)
    return ranges, end, nbytes


def _gib(n: int) -> str:
    return f"{n / 2**30:.2f} GiB"


def weights_outside_region_refusal(
    storages: Iterable[tuple[int, int]],
    region_start: int,
    region_end: int,
    windows: Iterable[tuple[int, int]] = (),
) -> str | None:
    """Why the model's weights rule out persisting its CUDA graphs, or None.

    ``storages`` are the model's CUDA tensor storages as ``(address, bytes)``.
    The graphs reference weights by address, and only allocations inside
    Foundry's region get the same address on every start. A storage outside it
    was allocated by something else, such as vLLM's weight-cache daemon
    (``vllm preload``, ``--load-format ipc_cache``) attaching weights over CUDA
    IPC at an address the driver picks per process: restored graphs would read
    stale memory. ``windows`` (``[start, end)``) are declared external weights
    (``api.declare_external_weights``), which their owner keeps at fixed
    addresses: storages inside one are not outside.
    """
    from foundry.integration import external_weights as ext

    wins = [(region_start, region_end), *windows]
    outside: dict[int, int] = {}
    for ptr, nbytes in storages:
        if nbytes > 0 and not ext.inside(ptr, nbytes, wins):
            outside[ptr] = max(outside.get(ptr, 0), int(nbytes))
    if not outside:
        return None
    return (
        f"{len(outside)} model weight storages ({_gib(sum(outside.values()))}) lie outside "
        "Foundry's address region, so their addresses can change between starts (for "
        "example weights attached over CUDA IPC by vLLM's weight-cache daemon, "
        "--load-format ipc_cache). With that daemon, CUDA graphs can be persisted only "
        "when it shares weights through VMM (--weight-cache-backend vmm_ipc, which vLLM "
        "0.34 lacks), so that they are mapped inside the region. An owner that maps "
        "weights outside the region at fixed addresses declares them "
        "(api.declare_external_weights)"
    )


def kv_placement_refusal(
    *,
    archived_budget: int,
    measured_budget: int | None,
    premap_bytes: int,
    free_bytes: int,
) -> str | None:
    """Why LOAD cannot put SAVE's KV cache (and the graphs' memory after it) at
    SAVE's addresses on this GPU, or None.

    LOAD must use SAVE's KV budget: the graphs reference the KV cache and the
    memory allocated after it at SAVE's addresses. ``measured_budget`` is what
    vLLM's profiling on this start allows under its memory settings (None when
    the profiling was skipped), ``premap_bytes`` what the "kv_cache" step maps,
    ``free_bytes`` the device's free memory now.
    """
    slack = min(KV_BUDGET_SLACK_MAX, archived_budget // 100)
    if measured_budget is not None and archived_budget > measured_budget + slack:
        return (
            f"SAVE's KV cache budget ({_gib(archived_budget)}) exceeds what this start can "
            f"use ({_gib(measured_budget)} measured under its memory settings); re-run SAVE "
            "with the memory LOAD will have"
        )
    if premap_bytes > free_bytes:
        return (
            f"the KV cache and graph memory SAVE allocated ({_gib(premap_bytes)}) exceed the "
            f"free device memory ({_gib(free_bytes)})"
        )
    return None


# ---------------------------------------------------------------------------
# Lean LOAD ([lean_load]): when LOAD may skip a pass SAVE ran
# ---------------------------------------------------------------------------


def overlap_bytes(ranges: list[tuple[int, int]], windows: list[tuple[int, int]]) -> int:
    """Bytes of the (offset, size) ``ranges`` inside the [start, end)
    ``windows`` (windows do not overlap each other)."""
    total = 0
    for start, end in windows:
        for o, n in ranges:
            total += max(0, min(o + n, end) - max(o, start))
    return total


# ---------------------------------------------------------------------------
# Memory plan: the sizes SAVE and LOAD use instead of vLLM's profiling
# ---------------------------------------------------------------------------

MEMORY_PLAN_SCHEMA = 1


def _canonical(value: Any) -> str:
    """JSON form, so an identity read back from a file (lists) equals the
    computed one (tuples)."""
    return json.dumps(value, sort_keys=True)


def memory_plan(
    *,
    identity: dict[str, Any],
    kv_budget: int,
    peak_activation: int,
    graph_estimate: int,
    workspace_bytes: list[int] | tuple[int, ...] = (),
    kv_cache_bytes: int | None = None,
) -> dict[str, Any]:
    """What a recording start keeps of vLLM's profiling: the KV cache budget
    it measured, the transient peak above the memory allocated before the KV
    cache (the profile run's activations and workspaces plus the graph-memory
    estimate), the size of each slot of vLLM's shared workspace after it (the
    profile run grows them; vLLM locks them after capture), and the engine
    identity it was measured for. ``kv_cache_bytes``: what vLLM allocates for
    the KV cache when it is less than the budget (``--num-gpu-blocks-override``
    caps the block count; vLLM 0.34's budget on the GMS read-only path also
    leaves out the mapped weights)."""
    return {
        "schema": MEMORY_PLAN_SCHEMA,
        "identity": identity,
        "kv_budget": int(kv_budget),
        "peak_activation": int(peak_activation),
        "graph_estimate": int(graph_estimate),
        "workspace_bytes": [int(b) for b in workspace_bytes],
        "kv_cache_bytes": int(kv_budget if kv_cache_bytes is None else kv_cache_bytes),
    }


def memory_plan_refusal(
    plan: dict[str, Any] | None, identity: dict[str, Any], free_bytes: int
) -> str | None:
    """Why this start cannot size its memory from ``plan`` (None: it can).

    ``free_bytes``: the device's free memory where vLLM would start profiling;
    the KV cache and the peak above it must fit there, as they did when the
    plan was measured."""
    if plan is None:
        return "no memory plan for this engine"
    if plan.get("schema") != MEMORY_PLAN_SCHEMA:
        return f"the memory plan has schema {plan.get('schema')!r}, not {MEMORY_PLAN_SCHEMA}"
    if _canonical(plan.get("identity")) != _canonical(identity):
        return "the memory plan was measured for another engine configuration"
    need = (
        int(plan.get("kv_cache_bytes", plan["kv_budget"]))
        + int(plan["peak_activation"])
        + sum(int(b) for b in plan.get("workspace_bytes", ()))
    )
    if need > free_bytes:
        return (
            f"the KV cache, workspace and peak memory of the plan ({_gib(need)}) exceed "
            f"the free device memory ({_gib(free_bytes)})"
        )
    return None


def warmup_skip_refusal(record: dict[str, Any] | None) -> str | None:
    """Why LOAD must run the eager warm-up before each restored graph, or
    None. ``record``: SAVE's warm-ups (count, bytes, and how many of those
    bytes were still live at the end of SAVE)."""
    if record is None or "leftover_bytes" not in record:
        return "the archive has no record of SAVE's warm-ups (saved by an older integration)"
    if int(record["leftover_bytes"]):
        return (
            f"{int(record['leftover_bytes'])} bytes SAVE's warm-ups allocated or reserved were "
            "still held at the end of SAVE (a restored graph may read them)"
        )
    if "torch_leftover_bytes" not in record:
        return "the archive has no record of what SAVE's warm-ups left live (an older integration)"
    if int(record["torch_leftover_bytes"]):
        return (
            f"SAVE's warm-ups left {int(record['torch_leftover_bytes'])} bytes of live tensors in "
            "torch's caching allocator"
        )
    return None


def compute_rank(parallel_config: Any) -> int:
    """Unique global rank, used to name the rank's archive directory.

    vLLM resets ``data_parallel_rank`` to 0 and ``data_parallel_size`` to 1 in
    each non-MoE DP replica ("treat like DP=1"); ``data_parallel_index``
    survives that reset. ``parallel_config.rank`` is the TP/PP rank inside the
    shard; ``world_size`` is TP*PP*DCP per shard.
    """
    dp_index = getattr(parallel_config, "data_parallel_index", 0) or 0
    return dp_index * parallel_config.world_size + parallel_config.rank


def engine_ranks(parallel_config: Any) -> range:
    """The archive ranks (``compute_rank``) of the engine this rank belongs to:
    those whose finished SAVE a LOAD needs, and the identity's world size.

    One engine spans every data-parallel rank of an expert-parallel (MoE)
    world, which keeps ``data_parallel_size`` (each DP rank may run in its own
    process, external load balancing); a dense DP replica, reset to
    ``data_parallel_size`` 1, is an engine of its own: the shard
    ``data_parallel_index`` of the root."""
    ws = parallel_config.world_size
    dp = getattr(parallel_config, "data_parallel_size", 1) or 1
    if dp > 1:
        return range(dp * ws)
    dp_index = getattr(parallel_config, "data_parallel_index", 0) or 0
    return range(dp_index * ws, (dp_index + 1) * ws)
