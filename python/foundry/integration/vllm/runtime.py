# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Process-local state and Foundry memory operations of the vLLM integration.

Foundry's driver hook (``libcuda_hook.so``) must be on ``LD_PRELOAD`` of every
process that runs a worker; ``api.activate`` prepares that for the engine
processes vLLM spawns.
"""

from __future__ import annotations

import contextlib
import gc
import json
import logging
import os
import shutil
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from foundry import ops as fops
from foundry.allocation_region import parse_size
from foundry.integration.vllm import config as fconfig
from foundry.integration.vllm.api import Unsupported
from foundry.integration.vllm.config import (
    ARCHIVE,
    CUDAGraphExtensionMode,
    compute_rank,
    get_config,
)

log = logging.getLogger("vllm.foundry.runtime")

# ---------------------------------------------------------------------------
# Worker-scope state (per process, set by setup_graph_extension)
# ---------------------------------------------------------------------------


@dataclass
class CUDAGraphExtensionState:
    capture_index: int = 0
    # LOAD: strong references to the restored graphs and their outputs, keyed
    # by graph identifier. vLLM keeps only weak references to graph outputs,
    # so without these the VMM-backed output tensors returned by
    # ``finish_one_graph_load`` are freed between captures and the next replay
    # writes to freed memory.
    loaded_graphs: dict = field(default_factory=dict)


_state: CUDAGraphExtensionState | None = None
_capture_active = False
# Whether Foundry's allocation region serves this process's allocations: from
# setup_graph_extension until the end of capture or a fallback.
_region_live = False


@contextlib.contextmanager
def capture_active() -> Iterator[None]:
    """Around one capture on SAVE. torch's capture state is not visible for
    Foundry's driver-level capture, so mark it for the code that asks
    (:func:`is_capture_active`).

    torch.compile refuses to compile inside a capture, and SAVE runs no warm-up
    that would have compiled before it. vLLM compiles a few functions whatever
    its compilation mode, such as DeepSeek's grouped top-k router: inside a
    capture, one that has no compiled code yet runs its Python ops instead. It
    is compiled at its first call outside a capture."""
    global _capture_active
    _capture_active = True
    try:
        with torch.compiler.set_stance("eager_on_recompile"):
            yield
    finally:
        _capture_active = False


def is_capture_active() -> bool:
    return _capture_active


def get_state() -> CUDAGraphExtensionState | None:
    return _state


# ---------------------------------------------------------------------------
# VMM region around distributed init
# ---------------------------------------------------------------------------


def setup_graph_extension(parallel_config: Any) -> None:
    """VMM region + (LOAD only) CUDA modules. Called BEFORE NCCL."""
    global _state
    cfg = get_config()
    if cfg is None or cfg.mode == CUDAGraphExtensionMode.NONE:
        return

    t_total = time.perf_counter()
    rank = compute_rank(parallel_config)
    workspace_dir = Path(cfg.workspace_root) / f"rank_{rank}"
    cfg.workspace_dir = str(workspace_dir)
    log.info("[foundry] rank=%d workspace_dir=%s", rank, workspace_dir)

    if cfg.mode == CUDAGraphExtensionMode.SAVE:
        # vLLM captures on one thread with nothing else allocating meanwhile: no
        # capture needs the all-pools snapshot that looks for another thread's RNG
        # state (O(captures so far) per capture). FOUNDRY_RNG_SCAN_DEFAULT_POOL=1
        # turns it back on.
        from foundry.graph import scan_default_pool

        scan_default_pool(os.environ.get("FOUNDRY_RNG_SCAN_DEFAULT_POOL", "0") != "0")
        # SAVE starts over: whatever an earlier SAVE left here is no archive
        # until this one writes ``archive.json`` last. Nothing is set up yet: a
        # filesystem error is a native start, not a failed engine.
        try:
            # Only explicit SAVE may replace files. AUTO must never delete
            # another start's archive or the contents of an unrelated directory.
            if not cfg.auto_mode and workspace_dir.exists():
                shutil.rmtree(workspace_dir)
            workspace_dir.mkdir(parents=True)
        except FileExistsError as e:
            # AUTO only: an earlier SAVE did not finish, or another engine is saving now.
            from foundry.integration.vllm.hooks import AUTO_REPLACE_HINT

            hint = AUTO_REPLACE_HINT.format(root=cfg.workspace_root)
            raise Unsupported(
                "archive", f"{workspace_dir} exists without an archive; {hint}"
            ) from e
        except OSError as e:
            raise Unsupported("archive", f"SAVE cannot write {workspace_dir}: {e}") from e
    elif cfg.mode == CUDAGraphExtensionMode.LOAD:
        # identity.archive_unusable_reason checked the archive before this.
        fops.set_skip_fatbin_processing(True)
        t = time.perf_counter()
        fops.load_cuda_modules_and_libraries(cfg.workspace_dir)
        log.info(
            "[foundry TIMING] load_cuda_modules_and_libraries: %.3f s", time.perf_counter() - t
        )

    # set_allocation_region must come after load_cuda_modules (which creates
    # the context).
    log.info("[foundry] VMM region at %s, size %s", hex(cfg.base_addr), cfg.region_size)
    if not fops.set_allocation_region(cfg.base_addr, parse_size(cfg.region_size)):
        raise Unsupported(
            "region",
            f"the allocation region at base_addr={hex(cfg.base_addr)} with region_size="
            f"{cfg.region_size} could not be reserved (another mapping overlaps it, or the "
            "GPU's address space is smaller); set another base_addr or a smaller region_size",
        )

    global _region_live
    _region_live = True
    _state = CUDAGraphExtensionState()
    log.info("[foundry TIMING] setup_graph_extension total: %.3f s", time.perf_counter() - t_total)


def stop_region() -> None:
    """Later allocations go to the driver, for good (end of capture, fallback)."""
    global _region_live
    fops.stop_allocation_region()
    _region_live = False


def region_live() -> bool:
    return _region_live


@contextlib.contextmanager
def uncaptured_allocations() -> Iterator[None]:
    """Allocations inside go to the driver, outside the region; the region
    resumes after, at the same cursor (see ``api.uncaptured_allocations``). A
    no-op while the region is not live."""
    if not _region_live:
        yield
        return
    fops.stop_allocation_region()
    try:
        yield
    finally:
        fops.resume_allocation_region()


def leave_graph_extension() -> None:
    """After a fallback: no region (later allocations go to the driver) and no
    kernel-binary dump, in a process whose hook was preloaded for SAVE/LOAD."""
    if _state is not None:
        stop_region()
    fops.set_skip_fatbin_processing(True)
    fops.set_pack_fatbins_on_exit(False)


def skip_to_scratch_boundary() -> None:
    """Advance the allocator past the scratch space. Called AFTER NCCL."""
    cfg = get_config()
    if cfg is None or cfg.mode == CUDAGraphExtensionMode.NONE:
        return
    scratch = parse_size(cfg.scratch_space_size)
    current = fops.get_current_alloc_offset()
    if current > scratch:
        log.warning(
            "[foundry] current offset %d > scratch_space_size %d: increase scratch_space_size",
            current,
            scratch,
        )
        return
    log.info("[foundry] skip to scratch boundary: %d bytes (was %d)", scratch, current)
    fops.set_current_alloc_offset(scratch)


# SAVE: the cursor at each ``LAYOUT_POINTS`` entry and the KV cache budget.
# LOAD: SAVE's ``archive.json``, read once.
_points: dict[str, int] = {}
_kv_budget: dict[str, Any] | None = None
# SAVE: the declared external weights and the model storages inside them
# (``foundry.integration.external_weights.record``), None without declarations.
_external_weights: dict[str, Any] | None = None
_archive: dict[str, Any] | None = None


def alloc_offset() -> int:
    return fops.get_current_alloc_offset()


def record_layout_point(point: str) -> None:
    """SAVE: the cursor at ``point`` (written by ``write_archive``)."""
    _points[point] = alloc_offset()


def _workspace_manager() -> Any:
    from vllm.v1.worker.workspace import (
        current_workspace_manager,
        is_workspace_manager_initialized,
    )

    return current_workspace_manager() if is_workspace_manager_initialized() else None


def workspace_sizes() -> list[int]:
    """Bytes of each slot of vLLM's shared workspace (``WorkspaceManager``),
    which the profile run grows to the largest batch's need."""
    manager = _workspace_manager()
    if manager is None:
        return []
    return [manager._workspace_size_bytes(w) for w in manager._current_workspaces]


def grow_workspaces(sizes: list[int]) -> None:
    """Grow vLLM's shared workspace slots to ``sizes`` (``workspace_sizes`` of
    a profiled start), as the profile run would have: vLLM locks the workspace
    after capture, and captured graphs read it. Resizes like
    ``WorkspaceManager._ensure_workspace_size``: drop the slot, empty the
    allocator cache, allocate."""
    manager = _workspace_manager()
    if manager is None:
        return
    slots = manager._current_workspaces
    for i, size in enumerate(sizes[: len(slots)]):
        if manager._workspace_size_bytes(slots[i]) >= size:
            continue
        slots[i] = None
        manager._retained[i] = None
        torch.accelerator.empty_cache()
        with manager._alloc_context():
            slots[i] = torch.empty((int(size),), dtype=torch.uint8, device=manager._device)


def release_cached_memory() -> None:
    """``gc.collect()`` and ``empty_cache()``: what vLLM's throwaway passes do
    to the allocator before and after they run."""
    gc.collect()
    torch.accelerator.empty_cache()


def record_kv_budget(budget: dict[str, Any]) -> None:
    """SAVE: the KV cache budget (written by ``write_archive``)."""
    global _kv_budget
    _kv_budget = dict(budget)


def write_archive(workspace_dir: str, identity: dict[str, Any], seconds: float) -> int:
    """SAVE's last step: this rank's archive metadata in one file, written
    atomically (tmp + replace). Only what LOAD needs (the SAVE's duration goes
    to the log), so that two SAVEs of one engine write the same content: the
    engine identity, the KV cache budget, and
    the layout (the watermark, the allocations still live and the cursor at
    each layout point; LOAD maps only the live ones). Reservations other
    libraries carved from the region (torch symmetric memory, FlashInfer
    workspaces) are not allocations, so they stay unmapped and their owners map
    them again on LOAD at the same addresses. Returns the watermark."""
    offset = alloc_offset()
    ranges = fops.get_live_region_ranges()
    data = {
        "identity": identity,
        "kv_budget": _kv_budget,
        "external_weights": _external_weights,
        "layout": {"final_alloc_offset": offset, "live_ranges": ranges, "points": _points},
    }
    path = Path(workspace_dir) / ARCHIVE
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)
    log.info(
        "[foundry] SAVE wrote %s: final_alloc_offset %.2f GiB, %d live ranges, %.1f s",
        ARCHIVE,
        offset / 2**30,
        len(ranges),
        seconds,
    )
    return offset


def archived() -> dict[str, Any]:
    """LOAD: this rank's archive metadata (``write_archive``)."""
    global _archive
    if _archive is None:
        cfg = get_config()
        if cfg is None or cfg.workspace_dir is None:
            raise RuntimeError("[foundry] LOAD has no rank workspace directory")
        _archive = json.loads((Path(cfg.workspace_dir) / ARCHIVE).read_text())
    return _archive


def archived_layout() -> dict[str, Any]:
    """LOAD: SAVE's layout of this rank."""
    return archived()["layout"]


def layout_mismatch(point: str) -> str | None:
    """LOAD: why the cursor at ``point`` is not SAVE's, or None."""
    return fconfig.layout_mismatch(archived_layout(), point, alloc_offset())


def model_storages(model: torch.nn.Module) -> list[tuple[str, int, int]]:
    """``(tensor name, storage address, storage bytes)`` of every CUDA parameter
    and buffer of ``model`` (every name of a shared tensor)."""
    return [
        (name, t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
        for name, t in (
            *model.named_parameters(remove_duplicate=False),
            *model.named_buffers(remove_duplicate=False),
        )
        if t is not None and t.is_cuda
    ]


def weights_refusal(model: torch.nn.Module, declared: list | tuple = ()) -> str | None:
    """SAVE and LOAD, after the weight load: why the model's weights rule out
    persisting its graphs, or None (``check_weights``; ``declared``: the
    process's external weights, ``external_weights.declared()``)."""
    return check_weights(model_storages(model), declared)


def check_weights(storages: list[tuple[str, int, int]], declared: list | tuple = ()) -> str | None:
    """Every storage must lie in the region or in a declared external window.
    With declarations, SAVE records them and the storages inside them (in
    ``archive.json``, ``write_archive``); LOAD refuses unless its own record equals SAVE's
    (same windows and tokens, every such storage at SAVE's address)."""
    from foundry.integration import external_weights as ext

    cfg = get_config()
    region = (cfg.base_addr, cfg.base_addr + parse_size(cfg.region_size))
    declared = list(declared)
    reason = ext.declaration_refusal(declared, region)
    if reason is None:
        reason = fconfig.weights_outside_region_refusal(
            [(ptr, nbytes) for _, ptr, nbytes in storages], *region, ext.windows(declared)
        )
    if reason is not None:
        return reason
    global _external_weights
    current = ext.record(storages, declared)
    if cfg.mode == CUDAGraphExtensionMode.SAVE:
        if declared:
            _external_weights = current
            log.info(
                "[foundry] SAVE: %d model tensors in external weights %s",
                len(current["storages"]),
                [d.name for d in declared],
            )
        return None
    reason = ext.mismatch(archived().get("external_weights"), current)
    if reason is None and declared:
        log.info(
            "[foundry] LOAD: external weights %s as on SAVE (%d model tensors at SAVE's addresses)",
            [d.name for d in declared],
            len(current["storages"]),
        )
    return reason


def premap_plan(step: str) -> tuple[list[tuple[int, int]], int, int]:
    """LOAD: ``(ranges, end_offset, bytes)`` to map at ``step``."""
    return fconfig.premap_ranges(archived_layout(), step, alloc_offset())


def premap(step: str, ranges: list[tuple[int, int]], end: int, nbytes: int) -> None:
    """LOAD: map ``ranges`` (from ``premap_plan``) so that allocations replayed
    into them are pointer bumps. Memory SAVE allocated and freed before its end
    is not mapped up front; if LOAD allocates it again, Foundry maps it on
    demand and releases it when it is freed, as SAVE did."""
    current = alloc_offset()
    if end <= current:
        log.info("[foundry] LOAD %s: nothing to map", step)
        return
    log.info(
        "[foundry] LOAD %s: mapping %d live ranges (%.2f GiB) of the %.2f GiB span",
        step,
        len(ranges),
        nbytes / 2**30,
        (end - current) / 2**30,
    )
    t = time.perf_counter()
    if not fops.extend_preallocation(ranges, end):
        raise RuntimeError(
            f"[foundry] LOAD could not map the {step} span ({nbytes / 2**30:.2f} GiB): this GPU "
            "has less free memory than the SAVE used"
        )
    log.info("[foundry TIMING] premap %s: %.3f s", step, time.perf_counter() - t)


def free_device_memory() -> int:
    free, _total = torch.cuda.mem_get_info()
    return int(free)
