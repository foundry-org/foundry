# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Interim graph-capture backend hook for vLLM 0.34 and 0.36, until vLLM has one.

Persisting FULL CUDA graphs means replacing ``torch.cuda.graph`` inside the
MRV2 capture loop, and vLLM has no extension point there yet. This module
installs one with the shape the vLLM hook is meant to have
(``cudagraph_utils.set_graph_capture_backend``):

* ``CudaGraphManager.capture`` is replaced by a copy of vLLM's loop (0.36.0's;
  on 0.34 ``_prepare_forward`` and the mode of the capture forward are 0.34.0's)
  that hands each FULL graph of a ``ModelCudaGraphManager`` to the registered
  backend while it is active. Without an active backend it captures exactly
  like vLLM. The backend also runs (or skips) the eager warmup before each
  capture.
* ``ModelCudaGraphManager.run_fullgraph`` serves the output buffers the
  backend returned for a graph; other graphs replay as before.

The copy is only correct for the code it was taken from:
``support.source_unsupported_reason`` checks the source of every method it
replaces or depends on (``support.CAPTURE_HOOK_SOURCES``) before
``patches.install`` calls :func:`install`. When vLLM itself provides
``set_graph_capture_backend``, nothing here is patched.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from contextlib import ExitStack
from typing import Any, Protocol, TypeAlias

import torch
from vllm.v1.worker.gpu import cudagraph_utils
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CreateForwardFn,
    CudaGraphManager,
    CUDAGraphMode,
    IntermediateTensors,
    ModelCudaGraphManager,
    capture_pool,
    compilation_counter,
    get_offloader,
    graph_capture,
    is_global_first_rank,
    tqdm,
)

CaptureOutput: TypeAlias = (
    torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]] | IntermediateTensors | None
)


class GraphCaptureBackend(Protocol):
    """Takes over the capture of FULL CUDA graphs from ``torch.cuda.graph``."""

    def is_active(self) -> bool: ...

    def warmup(self, run: Callable[[], Any], mode: CUDAGraphMode | None = None) -> None:
        """The eager warmup forward before one capture of capture mode
        ``mode``: call ``run()`` to run it, or skip it."""
        ...

    def capture(
        self,
        manager: CudaGraphManager,
        desc: BatchExecutionDescriptor,
        forward: Callable[[], CaptureOutput],
        pool: Any,
    ) -> tuple[Any, CaptureOutput]:
        """Capture (or restore) the graph of ``desc``. ``forward`` runs the
        model once and returns its output buffers. Returns the graph (any
        object with ``replay()``) and the buffers its replay writes."""
        ...


_backend: GraphCaptureBackend | None = None
# Output buffers of the graphs the backend returned, per manager.
_graph_outputs: weakref.WeakKeyDictionary[
    CudaGraphManager, dict[BatchExecutionDescriptor, CaptureOutput]
] = weakref.WeakKeyDictionary()
_original_run_fullgraph = ModelCudaGraphManager.run_fullgraph

# vLLM 0.36 warms up one graph per kernel regime (``descs_to_warm``) and passes
# FULL to the forward it captures; 0.34 warms up before every graph, takes
# ``warmup`` in the forward factory and passes NONE.
_descs_to_warm = getattr(cudagraph_utils, "descs_to_warm", None)
_FULL_CAPTURE_MODE = CUDAGraphMode.NONE if _descs_to_warm is None else CUDAGraphMode.FULL


def set_graph_capture_backend(backend: GraphCaptureBackend | None) -> None:
    """Register (or, with None, remove) this process's graph-capture backend."""
    global _backend
    _backend = backend


def get_graph_capture_backend() -> GraphCaptureBackend | None:
    """The registered backend while it is active, else None."""
    backend = _backend
    return backend if backend is not None and backend.is_active() else None


def _model_outputs(manager: ModelCudaGraphManager) -> CaptureOutput:
    """The persistent buffers a FULL graph of ``manager`` writes its output to."""
    if not manager.is_last_pp_rank:
        return manager.intermediate_tensors
    if manager.use_aux_hidden_state_outputs:
        return manager.hidden_states, manager.aux_hidden_states
    return manager.hidden_states


def _prepare_forward(
    self: CudaGraphManager, create_forward_fn: CreateForwardFn, desc: Any, warm: bool
) -> Callable[[CUDAGraphMode], None]:
    """The prepared forward to capture ``desc`` with, after vLLM's eager
    warm-up when ``warm``. An active backend decides about the warm-up, and is
    called for every graph (it prepares the capture there)."""
    legacy = _descs_to_warm is None
    forward_fn = create_forward_fn(desc, warmup=True) if legacy else create_forward_fn(desc)

    def warmup() -> None:
        if warm:
            forward_fn(CUDAGraphMode.NONE)

    backend = get_graph_capture_backend()
    if backend is None:
        warmup()
    else:
        backend.warmup(warmup, desc.cg_mode)
    if warm and (desc.cg_mode == CUDAGraphMode.FULL or self.use_breakable_cg):
        # The eager forward consumed the prepared attention state.
        return create_forward_fn(desc, warmup=False) if legacy else create_forward_fn(desc)
    return forward_fn


@torch.inference_mode()
def _capture(
    self: CudaGraphManager,
    create_forward_fn: CreateForwardFn,
    progress_bar_desc: str = "Capturing CUDA graphs",
    stream: torch.cuda.Stream | None = None,
) -> None:
    """vLLM's ``CudaGraphManager.capture`` with a capture backend.

    Changes from vLLM: the backend runs (or skips) the warmup forward, and
    captures the FULL graphs of a ``ModelCudaGraphManager`` instead of
    ``torch.cuda.graph``.
    """
    with graph_capture(self.device, stream) as context, ExitStack() as stack:
        self.capture_stream = context.stream
        if self.ubatch_runner is not None:
            # Join parked threads on failure to avoid blocking later captures.
            stack.callback(self.ubatch_runner.abort_pending_run)
        # Capture in order: PIECEWISE first, then FULL. FULL graphs no wider
        # than the widest PIECEWISE graph fit in its already allocated
        # buffers in the graph pool.
        for mode in [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL]:
            if mode not in self._capture_descs:
                continue

            descs = self._capture_descs[mode]
            if mode == CUDAGraphMode.FULL and self._max_full_descs_to_capture is not None:
                # Profiling only: capture a sample of the largest FULL
                # graphs; the total cost is extrapolated from their
                # per-graph memory deltas.
                descs = descs[: self._max_full_descs_to_capture]
            to_warm = (
                set(descs)
                if _descs_to_warm is None
                else _descs_to_warm(descs, self.compilation_config, self.max_num_reqs)
            )
            if is_global_first_rank():
                descs = tqdm(descs, desc=f"{progress_bar_desc} ({mode.name})")
            for desc in descs:
                forward_fn = _prepare_forward(self, create_forward_fn, desc, desc in to_warm)
                if desc.cg_mode == CUDAGraphMode.PIECEWISE:
                    forward_fn(CUDAGraphMode.PIECEWISE)
                    continue
                if desc in self.graphs:
                    raise RuntimeError(f"Graph already captured for {desc}")
                backend = get_graph_capture_backend()
                if backend is not None and isinstance(self, ModelCudaGraphManager):
                    if self._capture_mem_samples is not None:
                        torch.accelerator.synchronize()
                        free_before = torch.accelerator.get_memory_info()[0]

                    def forward(forward_fn=forward_fn, manager=self) -> CaptureOutput:
                        forward_fn(_FULL_CAPTURE_MODE)
                        return _model_outputs(manager)

                    graph, output = backend.capture(self, desc, forward, self.pool)
                    _graph_outputs.setdefault(self, {})[desc] = output
                else:
                    graph = torch.cuda.CUDAGraph()
                    # Sync offloader's copy stream before capture.
                    get_offloader().sync_prev_onload()
                    if self._capture_mem_samples is not None:
                        torch.accelerator.synchronize()
                        free_before = torch.accelerator.get_memory_info()[0]
                    with (
                        capture_pool(self.pool, self.vllm_config) as pool,
                        torch.cuda.graph(graph, pool, stream=self._capture_stream(desc)),
                    ):
                        forward_fn(_FULL_CAPTURE_MODE)
                        # Join offloader's copy stream after forward to avoid
                        # unjoined stream error.
                        get_offloader().join_after_forward()
                if self._capture_mem_samples is not None:
                    torch.accelerator.synchronize()
                    free_after = torch.accelerator.get_memory_info()[0]
                    self._capture_mem_samples.append(free_before - free_after)
                self.graphs[desc] = graph
                compilation_counter.num_cudagraph_captured += 1

    self._graphs_captured = True


def _run_fullgraph(self: ModelCudaGraphManager, desc: BatchExecutionDescriptor):
    """Replay a FULL graph; a backend's graph returns the buffers it named."""
    output = _graph_outputs.get(self, {}).get(desc)
    if output is None:
        return _original_run_fullgraph(self, desc)
    CudaGraphManager.run_fullgraph(self, desc)
    n = desc.num_tokens
    if isinstance(output, IntermediateTensors):
        return output[:n]
    if isinstance(output, tuple):
        hidden_states, aux_hidden_states = output
        return hidden_states[:n], [x[:n] for x in aux_hidden_states]
    return output[:n]


class ApiBackend:
    """The capture backend that forwards to Foundry's versioned API
    (``api.capture_one``, ``api.capture_warmup``)."""

    def is_active(self) -> bool:
        from foundry.integration.vllm import api

        return api.is_active()

    def warmup(self, run, mode=None):
        from foundry.integration.vllm import api

        api.capture_warmup(run, mode)

    def capture(self, manager, desc, forward, pool):
        from foundry.integration.vllm import api

        result = api.capture_one(desc, forward, pool=pool)
        if result is None:  # cannot happen while active; kept for the contract
            raise RuntimeError("[foundry] capture backend active but capture_one declined")
        return result


def vllm_has_hook() -> bool:
    return hasattr(cudagraph_utils, "set_graph_capture_backend")


def install() -> None:
    """Give vLLM a graph-capture backend hook (a no-op when it has its own).

    The caller checked ``support.source_unsupported_reason`` first."""
    if vllm_has_hook():
        return
    CudaGraphManager.capture = _capture  # type: ignore[method-assign]
    ModelCudaGraphManager.run_fullgraph = _run_fullgraph  # type: ignore[method-assign]
    cudagraph_utils.set_graph_capture_backend = set_graph_capture_backend
    cudagraph_utils.get_graph_capture_backend = get_graph_capture_backend
