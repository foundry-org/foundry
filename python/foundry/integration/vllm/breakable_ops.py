# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""Foundry SAVE/LOAD of vLLM breakable (PIECEWISE) CUDA graphs.

A breakable capture (``vllm/compilation/breakable_cudagraph.py``) is an
ordered chain of plain CUDA graph segments with eager steps between them:
every ``@eager_break_during_capture`` op (attention, the DSA indexer, the NCCL
all-reduce below, ...) ends the current segment, runs once on the capture
stream, is recorded as ``lambda: fn(*weak_args, **weak_kwargs)`` for replay,
and a new segment begins.

SAVE  each segment is captured into a Foundry graph (same pool, current
      stream) and archived as a PIECEWISE graph with the segment index in the
      piecewise slot, so LOAD's ``start_graph_builds`` picks it up in capture
      order. Every eager step is described in ``bcg_<descriptor>.json``: the
      callee (module + qualname), the argument structure with tensors as
      (ptr, shape, stride, dtype), modules by their qualified name in the
      model, layer names and scalars by value; the entry's output likewise.
LOAD  no capture and no forward: the segment graphs are restored in archived
      order and each eager step is rebuilt from the archive (tensor views at
      the archived addresses, modules looked up by name in the LOAD model,
      the callee re-imported).

Under Foundry's VMM region the activation addresses are identical on SAVE and
LOAD, so a tensor is archived by address. SAVE therefore checks that every
tensor of an eager step (and of the entry's output) lies in the region or in
declared external weights (``api.declare_external_weights``, kept at SAVE's
addresses by their owner and checked at ``weights_loaded``); one outside both
(memory not at a fixed address, such as weights attached over CUDA IPC) fails
the SAVE with its address, since LOAD would read it at SAVE's address. An
eager step with an argument that is not a tensor, module, scalar, string, None
or container of those fails the SAVE too.
"""

from __future__ import annotations

import functools
import importlib
import json
import logging
import os
import time
from typing import Any

import torch
from vllm.compilation import breakable_cudagraph as bcg
from vllm.config import CUDAGraphMode
from vllm.distributed import parallel_state
from vllm.utils.torch_utils import LayerName

from foundry.graph import CUDAGraph as FoundryCUDAGraph
from foundry.integration.vllm import graph_ops
from foundry.integration.vllm import runtime as rt
from foundry.integration.vllm.config import (
    CUDAGraphExtensionMode,
    get_graph_extension_mode,
    require_workspace_dir,
)

log = logging.getLogger("vllm.foundry.breakable_ops")

_STATS = {"saved": 0, "restored": 0, "segments": 0, "breaks": 0, "empty": 0}


def stats() -> dict[str, Any]:
    return dict(_STATS)


# ---------------------------------------------------------------------------
# NCCL all-reduce as an eager step
# ---------------------------------------------------------------------------


def _pynccl_communicator(group_name: str):
    """The PyNccl communicator of the process group named ``group_name``."""
    for ref in parallel_state._groups.values():
        coordinator = ref()
        communicator = None if coordinator is None else coordinator.device_communicator
        pynccl = None if communicator is None else communicator.pynccl_comm
        if pynccl is not None and pynccl.group.group_name == group_name:
            return pynccl
    raise LookupError(f"[foundry] no PyNccl communicator for group {group_name!r}")


def nccl_all_reduce_into(inp: torch.Tensor, out: torch.Tensor, group_name: str) -> None:
    """NCCL all-reduce of ``inp`` into ``out``: an eager step of breakable graphs.

    Module-level so the archive can name it and LOAD can call it again.
    """
    _pynccl_communicator(group_name).all_reduce(inp, out_tensor=out)


_eager_nccl_all_reduce_into = bcg.eager_break_during_capture(nccl_all_reduce_into)


def eager_nccl_all_reduce(communicator: Any, in_tensor: torch.Tensor, out_tensor: Any) -> Any:
    """Inside a breakable capture: run the all-reduce as an eager step.

    A captured NCCL kernel reads work descriptors from device buffers NCCL
    allocates and fills during the capture. LOAD restores the graph but never
    runs that capture, so the buffers do not exist there. As an eager step the
    all-reduce runs with this process's NCCL state; its output is allocated
    during the capture, so its address is fixed for the segments that read it.
    Returns None outside a breakable capture (the caller runs NCCL as usual).
    """
    if bcg.BreakableCUDAGraphCapture.current() is None:
        return None
    if not torch.cuda.is_current_stream_capturing():
        return None
    if out_tensor is None:
        out_tensor = torch.empty_like(in_tensor)
    _eager_nccl_all_reduce_into(in_tensor, out_tensor, communicator.group.group_name)
    return out_tensor


# ---------------------------------------------------------------------------
# Archive description of eager steps
# ---------------------------------------------------------------------------


def _desc_key(bd) -> str:
    reqs = bd.num_reqs if bd.num_reqs is not None else "N"
    return f"t{bd.num_tokens}_r{reqs}_{'U' if bd.uniform else 'X'}_l{bd.num_active_loras}"


def _meta_path(workspace_dir: str, bd) -> str:
    return os.path.join(workspace_dir, "bcg_{}.json".format(_desc_key(bd)))


def _tensor_meta(t: torch.Tensor) -> dict[str, Any]:
    return dict(
        ptr=t.data_ptr(),
        shape=list(t.shape),
        stride=list(t.stride()),
        dtype=str(t.dtype).removeprefix("torch."),
        device=t.device.index or 0,
        numel=t.numel(),
    )


_ITEMSIZE: dict[torch.dtype, int] = {}
# LOAD: (ptr, shape, stride, dtype, device) -> view. The eager steps of every batch size
# take mostly the same archived tensors (GLM-5.2: 83 sizes x 78 steps, ~94 % repeats), so
# each distinct one is built once per process.
_REBUILT: dict[tuple, torch.Tensor] = {}


class _CudaArray:
    """Holder of a ``__cuda_array_interface__`` (an instance attribute: no class per tensor)."""

    __slots__ = ("__cuda_array_interface__",)

    def __init__(self, cai: dict):
        self.__cuda_array_interface__ = cai


def _itemsize(dtype: torch.dtype) -> int:
    n = _ITEMSIZE.get(dtype)
    if n is None:
        n = _ITEMSIZE[dtype] = torch.empty((), dtype=dtype).element_size()
    return n


def tensor_from_ptr(ptr: int, shape, stride, dtype: torch.dtype, device: int) -> torch.Tensor:
    """Non-owning view of device memory at ``ptr`` (owned by the graph pool /
    VMM region). Built as a uint8 view through ``__cuda_array_interface__``
    (which cannot describe bf16/fp8), then reinterpreted with the archived
    dtype, shape and stride."""
    if any(s == 0 for s in shape):
        return torch.empty(shape, dtype=dtype, device=f"cuda:{device}")
    span = 1 + sum((s - 1) * st for s, st in zip(shape, stride))
    cai = dict(
        shape=(span * _itemsize(dtype),),
        typestr="|u1",
        data=(int(ptr), False),
        version=3,
        strides=None,
    )
    if device == torch.cuda.current_device():
        base = torch.as_tensor(_CudaArray(cai), device=f"cuda:{device}")
    else:
        with torch.cuda.device(device):
            base = torch.as_tensor(_CudaArray(cai), device=f"cuda:{device}")
    return base.view(dtype).as_strided(list(shape), list(stride))


def region_bounds() -> tuple[int, int]:
    """[start, end) of Foundry's VMM region in this process."""
    from foundry.allocation_region import parse_size
    from foundry.integration.vllm.config import get_config

    cfg = get_config()
    return cfg.base_addr, cfg.base_addr + parse_size(cfg.region_size)


def persistent_windows() -> list[tuple[int, int]] | None:
    """[start, end) of the memory whose addresses LOAD keeps: Foundry's region
    and the declared external weights (None without a region: no check)."""
    from foundry.integration import external_weights

    region = region_bounds()
    if region is None:
        return None
    return [region, *external_weights.windows(external_weights.declared())]


class _Spec:
    """Archive the argument structure of an eager step. With ``region``
    (``[start, end)``, or a list of them: ``persistent_windows``), every tensor
    must be a CUDA tensor inside one."""

    def __init__(
        self,
        module_names: dict[int, str],
        region: tuple[int, int] | list[tuple[int, int]] | None = None,
    ):
        self.module_names = module_names
        self.region = [region] if isinstance(region, tuple) else region
        self.tensors: list[dict[str, Any]] = []

    def _check_address(self, t: torch.Tensor) -> None:
        if self.region is None or t.numel() == 0:
            return
        first = t.data_ptr()
        last = first + (1 + sum((s - 1) * st for s, st in zip(t.shape, t.stride()))) * (
            t.element_size()
        )
        if not t.is_cuda or not any(start <= first and last <= end for start, end in self.region):
            start, end = self.region[0]
            raise RuntimeError(
                f"breakable SAVE: an eager step reads a {t.device} tensor at {first:#x} outside "
                f"Foundry's region [{start:#x}, {end:#x}) and outside declared external weights; "
                "LOAD would read it at SAVE's address. Start this model without Foundry, or keep "
                "that memory in the region"
            )

    def walk(self, o: Any) -> Any:
        if isinstance(o, torch.Tensor):
            self._check_address(o)
            self.tensors.append(_tensor_meta(o))
            return {"t": len(self.tensors) - 1}
        if o is None or isinstance(o, (bool, int, float, str)):
            return {"v": o}
        if isinstance(o, torch.dtype):
            return {"dtype": str(o).removeprefix("torch.")}
        if isinstance(o, tuple):
            return {"tuple": [self.walk(e) for e in o]}
        if isinstance(o, list):
            return {"list": [self.walk(e) for e in o]}
        if isinstance(o, dict):
            return {"dict": {k: self.walk(v) for k, v in o.items()}}
        if isinstance(o, LayerName):  # attention ops pass the layer name wrapped
            return {"layer_name": o.value}
        if isinstance(o, torch.nn.Module):
            name = self.module_names.get(id(o))
            if name is None:
                raise TypeError(
                    "breakable SAVE: eager step holds a module that is not part of the "
                    "model: {}".format(type(o).__qualname__)
                )
            return {"module": name}
        raise TypeError(
            f"breakable SAVE: eager step holds an unsupported object "
            f"{type(o).__qualname__} ({repr(o)[:80]})"
        )


def _build(spec: Any, tensors: list[torch.Tensor], root: torch.nn.Module) -> Any:
    if "t" in spec:
        return tensors[spec["t"]]
    if "v" in spec:
        return spec["v"]
    if "dtype" in spec:
        return getattr(torch, spec["dtype"])
    if "tuple" in spec:
        return tuple(_build(e, tensors, root) for e in spec["tuple"])
    if "list" in spec:
        return [_build(e, tensors, root) for e in spec["list"]]
    if "dict" in spec:
        return {k: _build(v, tensors, root) for k, v in spec["dict"].items()}
    if "module" in spec:
        return root if spec["module"] == "" else root.get_submodule(spec["module"])
    if "layer_name" in spec:
        return LayerName(spec["layer_name"])
    raise ValueError("bad spec node {!r}".format(spec))


def _rebuild_tensors(metas: list[dict[str, Any]]) -> list[torch.Tensor]:
    """Views at the archived addresses (SAVE checked they are in the region). A
    description seen before in this process (same pointer, shape, stride, dtype,
    device) returns the same view object: nothing writes through a view's
    metadata, so sharing them is safe."""
    out = []
    for m in metas:
        key = (m["ptr"], tuple(m["shape"]), tuple(m["stride"]), m["dtype"], m["device"])
        t = _REBUILT.get(key)
        if t is None:
            t = tensor_from_ptr(
                m["ptr"], m["shape"], m["stride"], getattr(torch, m["dtype"]), m["device"]
            )
            _REBUILT[key] = t
            _STATS["tensors_built"] = _STATS.get("tensors_built", 0) + 1
        else:
            _STATS["tensors_shared"] = _STATS.get("tensors_shared", 0) + 1
        out.append(t)
    return out


def _callee_ref(fn) -> dict[str, str]:
    mod = getattr(fn, "__module__", None)
    qual = getattr(fn, "__qualname__", None)
    if not mod or not qual or "<locals>" in qual or "<lambda>" in qual:
        raise TypeError("breakable SAVE: eager callee {!r} is not importable by name".format(fn))
    return {"module": mod, "qualname": qual}


def _resolve_callee(ref: dict[str, str]):
    """The importable attribute is the decorated wrapper; outside a capture it
    calls the op directly."""
    obj: Any = importlib.import_module(ref["module"])
    for part in ref["qualname"].split("."):
        obj = getattr(obj, part)
    return obj


def _closure_parts(fn) -> tuple[Any, tuple, dict]:
    """``lambda: fn(*weak_args, **weak_kwargs)`` from eager_break_during_capture."""
    names = fn.__code__.co_freevars
    cells = dict(zip(names, (c.cell_contents for c in (fn.__closure__ or ()))))
    if not {"fn", "weak_args", "weak_kwargs"} <= set(cells):
        raise TypeError("breakable SAVE: unexpected eager step shape, free vars {!r}".format(names))
    return cells["fn"], cells["weak_args"], cells["weak_kwargs"]


# ---------------------------------------------------------------------------
# SAVE: memory a capture leaves behind
# ---------------------------------------------------------------------------

# (descriptor, block address, bytes, owner) of every block a SAVE's breakable
# captures left in torch's default pool.
_leftovers: list[tuple[str, int, int, str]] = []


def _default_pool_blocks() -> dict[int, int]:
    """address -> bytes of the live blocks in torch's default pool."""
    return {
        block["address"]: block["size"]
        for segment in torch.cuda.memory_snapshot()
        if tuple(segment.get("segment_pool_id", (0, 0))) == (0, 0)
        for block in segment["blocks"]
        if block["state"] == "active_allocated"
    }


def _buffer_owner(address: int) -> str:
    """Which cache of FlashInfer or vLLM's workspace manager holds the block at
    ``address`` (for the log only)."""
    held: list[tuple[str, Any]] = []
    try:
        from flashinfer import utils

        for cache in (utils._cache_buf, getattr(utils, "_stream_cache_buf", {})):
            held += [(f"FlashInfer {key[0]}", buf) for key, buf in cache.items()]
    except (ImportError, AttributeError):
        pass
    try:
        from vllm.v1.worker.workspace import current_workspace_manager

        for slot in current_workspace_manager()._persistent_resources:
            held += [(f"workspace {key!r}", value) for key, value in slot.items()]
    except (ImportError, AttributeError, AssertionError):
        pass
    for name, value in held:
        if isinstance(value, torch.Tensor) and value.untyped_storage().data_ptr() == address:
            return name
    return "unknown owner"


def _record_leftovers(descriptor: str, before: dict[int, int]) -> None:
    """After one breakable capture on SAVE: what its body left allocated in the
    default pool. LOAD restores the entry without running that body, so it
    never makes these blocks: its memory layout would leave SAVE's, or a graph
    would read memory nothing filled. What the caller allocated (the entry's
    inputs) is in ``before``."""
    for address, size in _default_pool_blocks().items():
        if before.get(address) != size:
            owner = _buffer_owner(address)
            _leftovers.append((descriptor, address, size, owner))
            log.warning(
                "[foundry] breakable SAVE %s left %d bytes at %#x in torch's default pool (%s); "
                "LOAD would not create them",
                descriptor,
                size,
                address,
                owner,
            )


def leftover_reason() -> str | None:
    """Why this SAVE's archive could not be loaded: the first buffers its
    breakable captures left behind, or None."""
    if not _leftovers:
        return None
    shown = ", ".join(f"{owner} ({size} bytes, {desc})" for desc, _, size, owner in _leftovers[:4])
    more = f" and {len(_leftovers) - 4} more" if len(_leftovers) > 4 else ""
    return f"a buffer was created on first use inside a breakable capture: {shown}{more}"


def model_root(wrapper) -> torch.nn.Module:
    root = wrapper.unwrap() if hasattr(wrapper, "unwrap") else wrapper.runnable
    while not isinstance(root, torch.nn.Module) and hasattr(root, "__self__"):
        root = root.__self__  # bound forward
    if not isinstance(root, torch.nn.Module):
        raise TypeError("breakable: cannot find the model module behind {!r}".format(wrapper))
    return root


# ---------------------------------------------------------------------------
# SAVE: Foundry-backed segments + eager-step archive
# ---------------------------------------------------------------------------


class _SaveCapture(bcg.BreakableCUDAGraphCapture):
    """A breakable capture whose segments are Foundry graphs, archived as they
    end, and whose eager steps are described for LOAD."""

    def __init__(self, pool, bd, workspace_dir: str, module_names: dict[int, str], state):
        super().__init__(pool=pool)
        self._bd = bd
        self._workspace_dir = workspace_dir
        self._module_names = module_names
        self._state = state
        # ["g", seg_index] | ["empty"] | ["e", break_index]
        self.items: list[list[Any]] = []
        self.breaks: list[dict[str, Any]] = []
        self._seg = 0
        self._region = persistent_windows()

    def _begin_segment(self) -> None:
        g = FoundryCUDAGraph()
        if self.pool is not None:
            g.capture_begin(pool=self.pool)
        else:
            g.capture_begin()
        self._current_graph = g
        self._capturing = True

    def _end_segment(self) -> None:
        if not self._capturing:
            return
        g = self._current_graph
        g.capture_end()
        name = graph_ops.build_graph_filename(
            self._state.capture_index, CUDAGraphMode.PIECEWISE, self._bd, self._seg
        )
        try:
            g.save(os.path.join(self._workspace_dir, name), None)
        except RuntimeError as e:
            if "no nodes" not in str(e):
                raise
            self.items.append(["empty"])  # nothing captured between two breaks
            _STATS["empty"] += 1
        else:
            self.items.append(["g", self._seg])
            self._state.capture_index += 1
            self._seg += 1
        self.segments.append(g.replay)
        self._num_graphs += 1
        self._current_graph = None
        self._capturing = False

    def add_eager(self, fn):
        callee, weak_args, weak_kwargs = _closure_parts(fn)
        spec = _Spec(self._module_names, self._region)
        rec = dict(
            callee=_callee_ref(callee),
            args=spec.walk(tuple(weak_args)),
            kwargs=spec.walk(dict(weak_kwargs)),
        )
        rec["tensors"] = spec.tensors
        self._end_segment()
        self.items.append(["e", len(self.breaks)])
        self.breaks.append(rec)
        result = fn()
        self.segments.append(fn)
        self._num_eager_breaks += 1
        self._begin_segment()
        return result


def _write_meta(ws, key, items, breaks, output, region, input_addresses) -> None:
    spec = _Spec({}, region)
    out_spec = spec.walk(output)
    meta = dict(
        schema=1,
        descriptor=_desc_key(key),
        items=items,
        breaks=breaks,
        output=dict(spec=out_spec, tensors=spec.tensors),
        input_addresses=input_addresses,
    )
    with open(_meta_path(ws, key), "w") as f:
        json.dump(meta, f)
    segments = sum(1 for i in items if i[0] == "g")
    _STATS["saved"] += 1
    _STATS["segments"] += segments
    _STATS["breaks"] += len(breaks)
    log.info(
        "[foundry] breakable SAVE %s: %d segments, %d breaks",
        _desc_key(key),
        segments,
        len(breaks),
    )


def _save(key, capture_fn, pool, model, input_addresses):
    """vLLM 0.34 (plugin): ``capture_fn(capture)`` runs vLLM's capture body
    under a :class:`_SaveCapture`."""
    ws = require_workspace_dir()
    module_names = {id(m): n for n, m in model.named_modules()}
    capture = _SaveCapture(pool, key, ws, module_names, rt.get_state())
    before = _default_pool_blocks()
    with rt.capture_active():
        output = capture_fn(capture)
    _record_leftovers(_desc_key(key), before)
    _write_meta(ws, key, capture.items, capture.breaks, output, capture._region, input_addresses)
    return capture, output


def _describe_step(step, module_names, region) -> dict[str, Any]:
    spec = _Spec(module_names, region)
    rec = dict(
        callee=_callee_ref(step.fn),
        args=spec.walk(tuple(step.args)),
        kwargs=spec.walk(dict(step.kwargs)),
    )
    rec["tensors"] = spec.tensors
    return rec


def _save_interface(key, capture_fn, model, input_addresses):
    """A vLLM with its own interface: ``capture_fn(graph_factory=...,
    eager_collectives=True)`` runs vLLM's capture with Foundry graphs as the
    segments and NCCL all-reduces as eager steps, and returns ``(capture,
    output)``. The capture's segments (graph replays and ``EagerStep`` values,
    in replay order) are then archived like the plugin route's."""
    ws = require_workspace_dir()
    state = rt.get_state()
    graphs: list[Any] = []

    def graph_factory():
        graphs.append(FoundryCUDAGraph())
        return graphs[-1]

    before = _default_pool_blocks()
    with rt.capture_active():
        capture, output = capture_fn(graph_factory=graph_factory, eager_collectives=True)
    _record_leftovers(_desc_key(key), before)
    module_names = {id(m): n for n, m in model.named_modules()}
    region = persistent_windows()
    items: list[list[Any]] = []
    breaks: list[dict[str, Any]] = []
    seg = 0
    remaining = iter(graphs)
    for step in capture.segments:
        if isinstance(step, bcg.EagerStep):
            items.append(["e", len(breaks)])
            breaks.append(_describe_step(step, module_names, region))
            continue
        g = next(remaining)
        if getattr(step, "__self__", None) is not g:
            raise RuntimeError(
                f"breakable SAVE {_desc_key(key)}: a segment is neither an EagerStep "
                "nor the replay of the next Foundry graph"
            )
        name = graph_ops.build_graph_filename(
            state.capture_index, CUDAGraphMode.PIECEWISE, key, seg
        )
        try:
            g.save(os.path.join(ws, name), None)
        except RuntimeError as e:
            if "no nodes" not in str(e):
                raise
            items.append(["empty"])  # nothing captured between two breaks
            _STATS["empty"] += 1
        else:
            items.append(["g", seg])
            state.capture_index += 1
            seg += 1
    _write_meta(ws, key, items, breaks, output, region, input_addresses)
    return capture, output


def _restore(key, pool, model, input_addresses):
    t0 = time.perf_counter()
    ws = require_workspace_dir()
    state = rt.get_state()
    with open(_meta_path(ws, key)) as f:
        meta = json.load(f)
    if meta.get("input_addresses") and meta["input_addresses"] != input_addresses:
        raise RuntimeError(f"breakable LOAD {_desc_key(key)}: input addresses differ from SAVE")
    interface = _has_interface()
    segments: list[Any] = []
    num_graphs = 0
    for item in meta["items"]:
        if item[0] == "empty":
            continue
        if item[0] == "g":
            ident = (CUDAGraphMode.PIECEWISE, key, item[1])
            graph, out = graph_ops.finish_graph_load(ident)
            state.loaded_graphs[ident] = (graph, out)
            segments.append(graph.replay)
            num_graphs += 1
        else:
            b = meta["breaks"][item[1]]
            tensors = _rebuild_tensors(b["tensors"])
            callee = _resolve_callee(b["callee"])
            a = _build(b["args"], tensors, model)
            kw = _build(b["kwargs"], tensors, model)
            if interface:
                segments.append(bcg.EagerStep(callee, tuple(a), dict(kw)))
            else:
                segments.append(functools.partial(callee, *a, **kw))
    if interface:
        capture = bcg.BreakableCUDAGraphCapture.from_segments(segments)
    else:
        capture = bcg.BreakableCUDAGraphCapture(pool=pool)
        capture.segments = segments
        capture._num_graphs = num_graphs
        capture._num_eager_breaks = len(segments) - num_graphs
    outs = _rebuild_tensors(meta["output"]["tensors"])
    output = _build(meta["output"]["spec"], outs, model)
    state.loaded_graphs[("breakable-output", key)] = (None, output)
    _STATS["restored"] += 1
    log.info(
        "[foundry] breakable LOAD %s: %r in %.3f s",
        _desc_key(key),
        capture,
        time.perf_counter() - t0,
    )
    return capture, output


def _has_interface() -> bool:
    """vLLM's breakable capture takes a graph factory and records eager steps
    as ``EagerStep`` values (vLLM's CUDA graph persistence interface)."""
    return hasattr(bcg, "EagerStep")


def capture_one_breakable(key, capture_fn, *, pool, model, input_addresses):
    """``api.capture_one_breakable``: SAVE runs ``capture_fn`` with Foundry
    graphs as the segments and archives the segments and the eager steps; LOAD
    restores them without calling it. Returns ``(capture, output)``."""
    mode = get_graph_extension_mode()
    if mode == CUDAGraphExtensionMode.SAVE:
        if _has_interface():
            return _save_interface(key, capture_fn, model, input_addresses)
        return _save(key, capture_fn, pool, model, input_addresses)
    if mode == CUDAGraphExtensionMode.LOAD:
        return _restore(key, pool, model, input_addresses)
    raise RuntimeError(f"[foundry] capture_one_breakable called with mode {mode}")
