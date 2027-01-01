# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Graph capture, save and restore through Foundry.

LOAD finishes one graph at a time: ``capture_or_load_graph`` calls
``FoundryCUDAGraph.finish_one_graph_load(pending, index)`` for the current
batch, so the allocation replay interleaves with the capture loop's own work
between graphs, as it did on SAVE. ``start_graph_builds`` runs in the worker
after the weight load and builds the graph templates in the background.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vllm.config import CUDAGraphMode
from vllm.distributed.device_communicators.pynccl_allocator import set_graph_pool_id
from vllm.forward_context import BatchDescriptor
from vllm.model_executor.offloader.base import get_offloader
from vllm.platforms import current_platform

import foundry as foundry_pkg
from foundry import ops as fops
from foundry.graph import CUDAGraph as FoundryCUDAGraph
from foundry.graph import graph as foundry_graph_ctx
from foundry.integration.vllm import runtime as rt
from foundry.integration.vllm.config import (
    CUDAGraphExtensionMode,
    get_config,
    get_graph_extension_mode,
    require_workspace_dir,
)

log = logging.getLogger("vllm.foundry.graph_ops")


# (runtime_mode, batch_descriptor, piecewise or breakable segment index)
@dataclass(frozen=True)
class FullGraphKey:
    """The archive key of a FULL graph: vLLM 0.34's ``BatchDescriptor`` fields
    plus ``max_query_len``, which the V2 runner also keys FULL graphs by
    (``BatchExecutionDescriptor``). Breakable entries keep vLLM's
    ``BatchDescriptor`` (their key has no ``max_query_len``)."""

    num_tokens: int
    num_reqs: int | None
    uniform: bool
    num_active_loras: int
    max_query_len: int | None = None


GraphIdentifier = tuple[CUDAGraphMode, "FullGraphKey | BatchDescriptor", "int | None"]


# ---------------------------------------------------------------------------
# Identifier / filename
# ---------------------------------------------------------------------------


def graph_identifier_of(desc: Any) -> FullGraphKey:
    """The archive key of a V2 runner capture descriptor
    (``cudagraph_utils.BatchExecutionDescriptor``): every field vLLM 0.34 keys
    FULL graphs by except ``num_ubatches`` (DBO, refused before capture), so
    two captured graphs never share an archive name."""
    return FullGraphKey(
        num_tokens=desc.num_tokens,
        num_reqs=desc.num_reqs,
        uniform=desc.uniform_token_count is not None,
        num_active_loras=desc.num_active_loras,
        max_query_len=desc.max_query_len,
    )


def build_graph_filename(
    index: int,
    runtime_mode: CUDAGraphMode,
    batch_descriptor: FullGraphKey | BatchDescriptor,
    piecewise_index: int | None,
) -> str:
    mode = runtime_mode.name
    tokens = batch_descriptor.num_tokens
    reqs = batch_descriptor.num_reqs if batch_descriptor.num_reqs is not None else "N"
    uniform = "U" if batch_descriptor.uniform else "X"
    lora = batch_descriptor.num_active_loras
    pc = piecewise_index if piecewise_index is not None else "N"
    name = f"graph_{index}_{mode}_t{tokens}_r{reqs}_{uniform}_l{lora}_pc{pc}"
    if isinstance(batch_descriptor, FullGraphKey):
        mql = batch_descriptor.max_query_len
        name += f"_q{mql if mql is not None else 'N'}"
    return name + ".json"


_GRAPH_FILENAME_RE = re.compile(
    r"graph_(\d+)_([A-Z_]+)_t(\d+)_r(\d+|N)_([UX])_l(\d+)_pc(\d+|N)(?:_q(\d+|N))?\.json$"
)


def parse_graph_filename(
    filename: str,
) -> tuple[int, CUDAGraphMode, FullGraphKey | BatchDescriptor, int | None] | None:
    m = _GRAPH_FILENAME_RE.match(filename)
    if not m:
        return None
    fields = dict(
        num_tokens=int(m.group(3)),
        num_reqs=int(m.group(4)) if m.group(4) != "N" else None,
        uniform=m.group(5) == "U",
        num_active_loras=int(m.group(6)),
    )
    if m.group(8) is not None:  # a FULL graph's key
        mql = m.group(8)
        bd: FullGraphKey | BatchDescriptor = FullGraphKey(
            **fields, max_query_len=int(mql) if mql != "N" else None
        )
    else:
        bd = BatchDescriptor(**fields)
    pc = int(m.group(7)) if m.group(7) != "N" else None
    return int(m.group(1)), CUDAGraphMode[m.group(2)], bd, pc


# ---------------------------------------------------------------------------
# FULL graphs: capture (SAVE) or restore (LOAD) one graph
# ---------------------------------------------------------------------------


def capture_or_load_graph(
    batch_descriptor: FullGraphKey,
    runnable: Callable[[], Any],
    runtime_mode: CUDAGraphMode,
    graph_pool: Any,
) -> tuple[Any, Any]:
    """SAVE: capture ``runnable`` into a Foundry graph and archive it. LOAD:
    finish the restore of the archived graph. Returns ``(graph, output)``."""
    # vLLM's native capture enters ``capture_pool``, which also points NCCL's
    # graph allocator at the pool. Foundry captures at the driver layer, so
    # bind it explicitly on both modes.
    set_graph_pool_id(graph_pool or current_platform.graph_pool_handle())

    mode = get_graph_extension_mode()
    state = rt.get_state()
    if state is None:
        raise RuntimeError("[foundry] graph extension is not initialized")

    if mode == CUDAGraphExtensionMode.SAVE:
        graph = FoundryCUDAGraph()
        # Foundry's fixed capture stream: LOAD rebuilds the templates on the
        # same process-local stream.
        with rt.capture_active(), foundry_graph_ctx(graph, pool=graph_pool):
            output = runnable()
            # Join the offloader's copy stream inside the capture (a no-op
            # without CPU offloading).
            get_offloader().join_after_forward()
        # The filename encodes everything LOAD needs; the JSON body is for
        # debugging only.
        filename = build_graph_filename(state.capture_index, runtime_mode, batch_descriptor, None)
        graph.save(os.path.join(require_workspace_dir(), filename), output)
        state.capture_index += 1
        return graph, output

    if mode == CUDAGraphExtensionMode.LOAD:
        identifier: GraphIdentifier = (runtime_mode, batch_descriptor, None)
        graph, output = finish_graph_load(identifier)
        # Keep VMM-backed outputs alive across captures and later replays.
        state.loaded_graphs[identifier] = (graph, output)
        return graph, output

    raise RuntimeError(f"[foundry] capture_or_load_graph called with mode {mode}")


# ---------------------------------------------------------------------------
# LOAD pipeline: start_graph_builds (background), then one finish per graph
# ---------------------------------------------------------------------------


@dataclass
class _PendingGraphBuilds:
    pending: object  # opaque PendingGraphLoads handle
    identifier_to_index: dict[GraphIdentifier, int]


_pending_graph_builds: _PendingGraphBuilds | None = None
# Background template-build threads. The count changes no address; other
# counts measured no faster.
_GRAPH_BUILD_THREADS = 4


def _scan_graph_files(workspace_dir: str) -> list[tuple[int, str, GraphIdentifier]]:
    """(index, filename, identifier) per archived graph, in capture order."""
    graph_files = []
    for filename in os.listdir(workspace_dir):
        parsed = parse_graph_filename(filename)
        if parsed is None:
            continue
        index, mode, batch_desc, pc = parsed
        graph_files.append((index, filename, (mode, batch_desc, pc)))
    graph_files.sort(key=lambda x: x[0])
    return graph_files


def start_graph_builds() -> None:
    """LOAD, after the weight load: build the graph templates in the background
    while KV cache init runs. Idempotent."""
    global _pending_graph_builds
    if _pending_graph_builds is not None:
        return
    cfg = get_config()
    if cfg is None or cfg.mode != CUDAGraphExtensionMode.LOAD or cfg.workspace_dir is None:
        return
    graph_files = _scan_graph_files(cfg.workspace_dir)
    if not graph_files:
        return
    json_paths = [os.path.join(cfg.workspace_dir, name) for _, name, _ in graph_files]
    t = time.perf_counter()
    pending = FoundryCUDAGraph.start_graph_builds(json_paths, num_threads=_GRAPH_BUILD_THREADS)
    log.info(
        "[foundry] building %d graph templates in the background (%.3f s to start)",
        len(json_paths),
        time.perf_counter() - t,
    )
    _pending_graph_builds = _PendingGraphBuilds(
        pending=pending,
        identifier_to_index={ident: i for i, (_, _, ident) in enumerate(graph_files)},
    )


def finish_graph_load(identifier: GraphIdentifier) -> tuple[Any, Any]:
    """LOAD: the restored graph of ``identifier`` and its output."""
    if _pending_graph_builds is None:
        raise RuntimeError("[foundry] LOAD restore before start_graph_builds()")
    index = _pending_graph_builds.identifier_to_index.get(identifier)
    if index is None:
        raise RuntimeError(f"[foundry] graph not in the archive: {identifier}")
    try:
        return FoundryCUDAGraph.finish_one_graph_load(_pending_graph_builds.pending, index)
    except RuntimeError as e:
        # The region layout diverged from SAVE's: restored graphs and the KV
        # cache already sit at SAVE's addresses, so this process cannot start
        # natively.
        raise RuntimeError(
            f"[foundry] LOAD cannot restore graph {identifier}: {e}. Start without "
            "the archive (native) or SAVE again."
        ) from e


# ---------------------------------------------------------------------------
# SAVE post-capture: manifest + fatbin packing
# ---------------------------------------------------------------------------


def save_graph_manifest(workspace_dir: str) -> None:
    foundry_pkg.save_graph_manifest(workspace_dir)


def captured_nccl_reason(workspace_dir: str) -> str | None:
    """Why this SAVE's archive could not be loaded: its graphs hold NCCL
    kernels, or None.

    A captured NCCL kernel reads work descriptors that only its capture fills,
    so a restored graph would read unmapped memory. The guards on vLLM's
    collectives cover the plugin route only; the saved graphs show a captured
    kernel whichever code launched it.
    """
    count, first = 0, ""
    for path in sorted(Path(workspace_dir).glob("graph_[0-9]*.json")):
        found = re.search(rb"ncclDevKernel\w+", path.read_bytes())
        if found:
            count += 1
            first = first or f"{found[0].decode()} in {path.name}"
    if not count:
        return None
    return f"{count} CUDA graphs captured an NCCL kernel, which cannot be restored ({first})"


def pack_fatbins(workspace_dir: str) -> None:
    fops.pack_fatbins_to_folder(workspace_dir)
    fops.set_pack_fatbins_on_exit(False)
