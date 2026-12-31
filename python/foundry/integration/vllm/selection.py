# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""What vLLM selected for a model, read once after the model load.

vLLM chooses attention backends, kernels and communicators while it builds the
model, from the checkpoint, the GPU and the installed libraries. The
configuration alone does not tell: a GPTQ model runs Machete on SM90 when
Machete serves its group size, and Marlin otherwise. :func:`select` walks the
loaded model once. The buffers Foundry makes before the captures
(``prepare.ENTRIES``) and the refusals after the load
(``support.model_unsupported_reason``) read only its result.

Nothing here imports vLLM at module import.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from types import CodeType, FunctionType
from typing import Any

# vLLM functions that keep state from their first call on. A module of the model
# whose code refers to one of them may call it.
STATEFUL_FUNCTIONS = frozenset(
    {
        # All-reduce + RMSNorm in one FlashInfer kernel, on vLLM's FlashInfer
        # all-reduce workspace.
        "fused_allreduce_gemma_rms_norm",
        "fused_allreduce_gemma_rms_norm_quant",
        "fused_allreduce_rms_norm",
        "flashinfer_trtllm_fused_allreduce_norm",
        # The DSA indexer's MQA logits on SM100 (unit MX scales).
        "mqa_logits_mx_inputs",
    }
)

# Defines ``Base``, the base class of every model of vLLM's Transformers backend.
TRANSFORMERS_BACKEND = "vllm.model_executor.models.transformers.base"


@dataclass(frozen=True)
class Kernel:
    """A kernel (or MoE experts class) vLLM selected."""

    name: str
    bases: tuple[str, ...]  # class names, its own first
    layer: str  # the first layer that runs it


@dataclass(frozen=True)
class Selection:
    """What vLLM selected for the loaded model on this rank."""

    # Attention backend names; a composite counts as itself and both halves.
    attention_backends: frozenset[str] = frozenset()
    # The attention layers' implementation objects.
    attention_impls: tuple[Any, ...] = ()
    # Prefill backends of the Gated DeltaNet layers.
    gdn_prefill_backends: frozenset[str] = frozenset()
    # Linear and MoE kernels and MoE experts, one per class.
    kernels: tuple[Kernel, ...] = ()
    # (MoE config, getter of vLLM's MoE permute scratch) of the MoE layers
    # whose experts permute their tokens.
    moe_permute: tuple[tuple[Any, Callable[[], Any]], ...] = ()
    # The STATEFUL_FUNCTIONS the model's code refers to.
    functions: frozenset[str] = frozenset()
    # Tensor-parallel size, and vLLM's FlashInfer all-reduce when it is on.
    tp_size: int = 1
    flashinfer_all_reduce: Any = None
    # The model runs in vLLM's Transformers backend.
    transformers_backend: bool = False
    # vLLM 0.36 shards batches of this many tokens or more across the
    # tensor-parallel ranks (GLM-5.x, DeepSeek V3.2); None: never.
    residual_sp_min_tokens: int | None = None

    def summary(self) -> str:
        parts = {
            "attention": sorted(self.attention_backends),
            "GDN prefill": sorted(self.gdn_prefill_backends),
            "kernels": [k.name for k in self.kernels],
            "functions": sorted(self.functions),
            "model": ["Transformers backend"] if self.transformers_backend else [],
            "all-reduce": ["FlashInfer"] if self.flashinfer_all_reduce is not None else [],
        }
        return "; ".join(f"{k}: {', '.join(v)}" for k, v in parts.items() if v) or "nothing special"


def select(model: Any, vllm_config: Any) -> Selection:
    """Walk the loaded ``model`` (every rank, SAVE and LOAD alike)."""
    compilation = vllm_config.compilation_config
    layers = list(compilation.static_forward_context.values())
    kernels: dict[type, Kernel] = {}
    functions: set[str] = set()
    seen_classes: set[type] = set()
    transformers_backend = False
    sharded_from: list[int] = []
    for name, module in model.named_modules():
        cls = type(module)
        if cls not in seen_classes:
            seen_classes.add(cls)
            functions |= _stateful_functions(cls)
            transformers_backend |= any(
                base.__module__ == TRANSFORMERS_BACKEND and base.__name__ == "Base"
                for base in cls.__mro__
            )
        if getattr(module, "use_residual_sequence_parallel", False):
            sharded_from.append(module.residual_sp_min_tokens)
        for kernel in _selected_kernels(module):
            kcls = type(kernel)
            bases = tuple(base.__name__ for base in kcls.__mro__)
            if kcls not in kernels and any("Kernel" in b or "Experts" in b for b in bases):
                kernels[kcls] = Kernel(kcls.__qualname__, bases, name)
    tp_size = vllm_config.parallel_config.tensor_parallel_size
    return Selection(
        attention_backends=frozenset(_attention_backends(layers)),
        attention_impls=tuple(
            impl for layer in layers if (impl := getattr(layer, "impl", None)) is not None
        ),
        gdn_prefill_backends=frozenset(_gdn_prefill_backends(layers)),
        kernels=tuple(kernels.values()),
        moe_permute=tuple(_moe_permute(compilation)),
        functions=frozenset(functions),
        tp_size=tp_size,
        flashinfer_all_reduce=_flashinfer_all_reduce() if tp_size > 1 else None,
        transformers_backend=transformers_backend,
        residual_sp_min_tokens=min(sharded_from, default=None),
    )


def _attention_backends(layers: list[Any]) -> Iterator[str]:
    pending = [getattr(layer, "attn_backend", None) for layer in layers]
    while pending:
        backend = pending.pop()
        if backend is None:
            continue
        yield backend.get_name()
        pending += [
            getattr(backend, half, None) for half in ("general_backend_cls", "causal_backend_cls")
        ]


def _gdn_prefill_backends(layers: list[Any]) -> Iterator[str]:
    """vLLM keeps the choice on the layer or on its ``chunk_gated_delta_rule``."""
    for layer in layers:
        for owner in (layer, getattr(layer, "chunk_gated_delta_rule", None)):
            backend = getattr(owner, "gdn_prefill_backend", None)
            if backend is not None:
                yield backend


def _selected_kernels(module: Any) -> Iterator[Any]:
    """What ``module`` runs, kernels among it. vLLM keeps them on the layer's quantization
    method (or scheme), MoE experts below a modular kernel; a fallback wrapper
    counts with both its halves. An object that holds a ``kernel`` is judged by
    that kernel and not by its own name: vLLM's ``AutoAWQMarlinLinearMethod``
    runs whichever kernel vLLM selected, Machete included."""
    seen: set[int] = set()
    pending = [
        value
        for name in ("quant_method", "scheme", "kernel", "moe_kernel")
        if (value := getattr(module, name, None)) is not None
    ]
    while pending:
        obj = pending.pop()
        if id(obj) in seen or not _is_model_code(type(obj)):
            continue
        seen.add(id(obj))
        attrs = getattr(obj, "__dict__", {})
        if attrs.get("kernel") is None:
            yield obj
        pending += list(attrs.values())


def _is_model_code(cls: type) -> bool:
    # vllm.model_executor and vllm.models.
    return cls.__module__.startswith("vllm.model")


def _stateful_functions(cls: type) -> set[str]:
    """The ``STATEFUL_FUNCTIONS`` a module class refers to: in the namespace of
    the module that defines it (or a base), or imported inside a method."""
    names: set[str] = set()
    for base in cls.__mro__:
        if not _is_model_code(base):
            continue
        names |= STATEFUL_FUNCTIONS & vars(sys.modules.get(base.__module__, object)).keys()
        for value in vars(base).values():
            function = getattr(value, "__func__", value)
            if isinstance(function, FunctionType):
                names |= STATEFUL_FUNCTIONS & _code_names(function.__code__)
    return names


def _code_names(code: CodeType) -> set[str]:
    names = set(code.co_names)
    for const in code.co_consts:
        if isinstance(const, CodeType):
            names |= _code_names(const)
    return names


def _moe_permute(compilation: Any) -> Iterator[tuple[Any, Callable[[], Any]]]:
    """The MoE layers whose experts use vLLM's shared MoE permute scratch (the
    CUTLASS FP8 and W4A8 experts and the Humming experts, also behind a
    fallback wrapper such as ``TritonOrCutlassExperts``). A layer without a
    modular kernel has none."""
    for name in getattr(compilation, "static_all_moe_layers", ()):
        layer = compilation.static_forward_context[name]
        kernel = layer.routed_experts.quant_method.moe_kernel
        pending = [] if kernel is None else [kernel.fused_experts]
        while pending:
            experts = pending.pop()
            pending += [
                half
                for attr in ("experts", "fallback_experts")
                if (half := getattr(experts, attr, None)) is not None
            ]
            get_scratch = getattr(experts, "_get_permute_scratch", None)
            if get_scratch is not None:
                yield layer.moe_config, get_scratch


def _flashinfer_all_reduce() -> Any:
    """vLLM's FlashInfer all-reduce of the tensor-parallel group, or None when
    vLLM did not create it or it is disabled for this group."""
    from vllm.distributed.parallel_state import get_tp_group

    communicator = get_tp_group().device_communicator
    fi_ar = getattr(communicator, "fi_ar_comm", None)
    return None if fi_ar is None or fi_ar.disabled else fi_ar
