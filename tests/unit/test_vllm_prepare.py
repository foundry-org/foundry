# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the Foundry project
"""The walk over the loaded model (``selection``), the refusals that read it, and
the buffers made before the captures (``prepare``), without a GPU or vLLM.

    pytest tests/unit/test_vllm_prepare.py -v
"""

import sys
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from foundry.integration.vllm import prepare, selection, support  # noqa: E402

CTX = prepare.Context(selection.Selection(), SimpleNamespace())


def _config(layers=None, *, moe=(), tp=1):
    """What ``selection.select`` and the entries read of vLLM's configuration."""
    return SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8192),
        compilation_config=SimpleNamespace(
            static_forward_context=layers or {}, static_all_moe_layers=list(moe)
        ),
        model_config=SimpleNamespace(get_hidden_size=lambda: 64, dtype=torch.bfloat16),
    )


def _entry(name):
    (entry,) = [e for e in prepare.ENTRIES if e.name == name]
    return entry


def _applies(name, selected):
    return _entry(name).applies(selected)


def _modules(monkeypatch, **attrs_by_module):
    """Fake modules (``a__b`` is ``a.b``), with their parent packages."""
    for name, attrs in attrs_by_module.items():
        parts = name.replace("__", ".").split(".")
        parent = None
        for i in range(len(parts)):
            package = ".".join(parts[: i + 1])
            if package not in sys.modules or not getattr(sys.modules[package], "_fake", False):
                module = ModuleType(package)
                module._fake = True
                module.__path__ = []
                monkeypatch.setitem(sys.modules, package, module)
            if parent is not None:
                setattr(parent, parts[i], sys.modules[package])
            parent = sys.modules[package]
        vars(parent).update(attrs)
    return parent


# ---------------------------------------------------------------------------
# The walk: kernels, and the refusals that read them
# ---------------------------------------------------------------------------


def _vllm_object(name, module="vllm.model_executor.kernels.linear", bases=(), **attrs):
    """An instance of a class named like one of vLLM's."""
    obj = type(name, bases, {"__module__": module})()
    obj.__dict__.update(attrs)
    return obj


class _KernelModel:
    """A model whose one layer holds ``attrs`` (its quantization method, ...)."""

    def __init__(self, **attrs):
        self.layer = SimpleNamespace(**attrs)

    def named_modules(self):
        return [("", self), ("layers.0.mlp", self.layer)]


def _refusal(model):
    return support.model_unsupported_reason(selection.select(model, _config()))


@pytest.mark.parametrize("shape", ["linear", "scheme", "experts", "fallback", "subclass"])
def test_marlin_selected_while_building_the_model_is_found(shape):
    marlin = _vllm_object("MarlinLinearKernel")
    method = lambda **attrs: _vllm_object("QuantMethod", **attrs)  # noqa: E731
    attrs = {
        "linear": dict(quant_method=method(kernel=marlin)),
        "scheme": dict(quant_method=method(), scheme=_vllm_object("WNA16Scheme", kernel=marlin)),
        "experts": dict(
            quant_method=method(
                moe_kernel=_vllm_object(
                    "FusedMoEKernel", fused_experts=_vllm_object("MarlinExperts")
                )
            )
        ),
        "fallback": dict(
            quant_method=method(
                moe_kernel=_vllm_object(
                    "FusedMoEKernel",
                    fused_experts=_vllm_object(
                        "FallbackExperts", experts=_vllm_object("CutlassExperts"), fallback=marlin
                    ),
                )
            )
        ),
        "subclass": dict(
            quant_method=method(kernel=_vllm_object("VendorKernel", bases=(type(marlin),)))
        ),
    }[shape]
    reason = _refusal(_KernelModel(**attrs))
    assert "layers.0.mlp" in reason and "Marlin" in reason


def test_a_method_named_after_marlin_is_judged_by_the_kernel_it_runs():
    """vLLM's AWQ method is ``AutoAWQMarlinLinearMethod`` whichever kernel it runs
    (GPU: H100, Qwen2.5-7B-Instruct-AWQ, Machete)."""
    method = lambda name: _vllm_object(  # noqa: E731
        "AutoAWQMarlinLinearMethod", kernel=_vllm_object(name)
    )
    assert _refusal(_KernelModel(quant_method=method("MacheteLinearKernel"))) is None
    assert "MarlinLinearKernel" in _refusal(_KernelModel(quant_method=method("MarlinLinearKernel")))


def test_other_kernels_are_accepted_and_cycles_end():
    kernel = _vllm_object("CutlassFP8Kernel")
    kernel.owner = _vllm_object("QuantMethod", kernel=kernel)
    # A class of another package, or a mention in plain data, selects nothing.
    kernel.other = _vllm_object("MarlinThing", module="elsewhere")
    kernel.note = "marlin"
    kernel.config = _vllm_object("MPLinearLayerConfig")
    names = [k.name for k in selection.select(_KernelModel(quant_method=kernel), _config()).kernels]
    assert names == ["CutlassFP8Kernel"]
    assert _refusal(_KernelModel(quant_method=kernel.owner)) is None


def test_an_attention_backend_that_needs_a_warmup_is_refused():
    accepted = selection.Selection(attention_backends=frozenset({"FLASH_ATTN", "FLASHINFER"}))
    assert support.model_unsupported_reason(accepted) is None
    refused = selection.Selection(attention_backends=frozenset({"KIMI_K3_KV_BALANCED_MLA"}))
    reason = support.model_unsupported_reason(refused)
    assert "KIMI_K3_KV_BALANCED_MLA" in reason and "warm-up" in reason


@pytest.mark.parametrize("tp, refused", [(1, False), (2, True)])
def test_the_transformers_backend_is_refused_with_tensor_parallelism(monkeypatch, tp, refused):
    """Its tensors are 3-D, which vLLM's FlashInfer all-reduce does not take
    (GPU: H100, vLLM 0.36, Qwen2.5-7B-Instruct-AWQ, TP2)."""
    monkeypatch.setattr(selection, "_flashinfer_all_reduce", lambda: None)
    base = type("Base", (), {"__module__": selection.TRANSFORMERS_BACKEND})
    model = SimpleNamespace(
        named_modules=lambda: [("", type("TransformersForCausalLM", (base,), {})())]
    )
    selected = selection.select(model, _config(tp=tp))
    assert selected.transformers_backend and "Transformers backend" in selected.summary()
    reason = support.model_unsupported_reason(selected)
    assert ("NCCL" in reason) if refused else reason is None


@pytest.mark.parametrize(
    "mode, largest_decode, threshold, refused",
    [
        ("FULL_AND_PIECEWISE", 1024, 1024, True),
        ("FULL_AND_PIECEWISE", 512, 1024, False),  # only the prefill graphs shard
        ("FULL_DECODE_ONLY", 1024, 1024, True),
        ("FULL", 512, 1024, True),  # prefill graphs are FULL too
        ("PIECEWISE", 1024, 1024, False),
        ("FULL_AND_PIECEWISE", 512, 16, True),
    ],
)
def test_a_full_graph_that_shards_across_the_ranks_is_refused(
    mode, largest_decode, threshold, refused
):
    cfg = SimpleNamespace(
        compilation_config=SimpleNamespace(
            cudagraph_mode=SimpleNamespace(
                separate_routine=lambda: "_" in mode, has_full_cudagraphs=lambda: "FULL" in mode
            ),
            prefill_cudagraph_capture_token_sizes=[1, 16, 1024, 8192],
            decode_cudagraph_capture_request_sizes=[1, 16, largest_decode],
        )
    )

    def refusal(model):
        return support.sharded_graph_unsupported_reason(selection.select(model, _config()), cfg)

    model = _KernelModel(use_residual_sequence_parallel=True, residual_sp_min_tokens=threshold)
    reason = refusal(model)
    assert (reason is not None) == refused
    assert not refused or "max_decode_cudagraph_capture_requests" in reason
    model.layer.use_residual_sequence_parallel = False
    assert refusal(model) is None
    assert refusal(_KernelModel()) is None


# ---------------------------------------------------------------------------
# MoE permute scratch, graph outputs
# ---------------------------------------------------------------------------


class _Scratch:
    def __init__(self):
        self.reserved: list[int] = []

    def reserve(self, rows):
        self.reserved.append(rows)


def _moe_runner(kernel, *, top_k=8, dp=1):
    moe_config = SimpleNamespace(
        experts_per_token=top_k, moe_parallel_config=SimpleNamespace(dp_size=dp)
    )
    quant_method = SimpleNamespace(moe_kernel=kernel)
    return SimpleNamespace(
        routed_experts=SimpleNamespace(quant_method=quant_method), moe_config=moe_config
    )


def test_moe_permute_scratch_is_reserved_at_the_largest_batch():
    """The profile run grows vLLM's MoE permute scratch to its largest batch; the
    memory plan skips it, so the prepare step reserves that size up front."""
    shared, dp_scratch = _Scratch(), _Scratch()
    cutlass = SimpleNamespace(_get_permute_scratch=lambda: shared)
    # TritonOrCutlassExperts: CUTLASS experts behind a fallback wrapper.
    wrapper = SimpleNamespace(experts=cutlass, fallback_experts=SimpleNamespace())
    layers = {
        "l0": _moe_runner(SimpleNamespace(fused_experts=wrapper)),
        "l1": _moe_runner(SimpleNamespace(fused_experts=cutlass)),
        "l2": _moe_runner(None),  # no modular kernel
        "l3": _moe_runner(
            SimpleNamespace(fused_experts=SimpleNamespace(_get_permute_scratch=lambda: None))
        ),  # permute kernels unsupported on this build
        "l4": _moe_runner(
            SimpleNamespace(fused_experts=SimpleNamespace(_get_permute_scratch=lambda: dp_scratch)),
            top_k=4,
            dp=2,
        ),
    }
    cfg = _config(layers, moe=list(layers))
    selected = selection.select(_KernelModel(), cfg)
    assert _applies("MoE permute scratch", selected)
    prepare._reserve_moe_permute_scratch(prepare.Context(selected, cfg))
    assert shared.reserved == [8192 * 8, 8192 * 8]  # reserve() keeps the largest
    assert dp_scratch.reserved == [8192 * 2 * 4]


def _graph_manager(widths, *, last_rank=True, hidden_states=None):
    descs = {
        "PIECEWISE": [SimpleNamespace(num_tokens=w) for w in widths[:1]],
        "FULL": [SimpleNamespace(num_tokens=w) for w in widths[1:]],
    }
    return SimpleNamespace(
        is_last_pp_rank=last_rank,
        hidden_states=hidden_states,
        _capture_descs=descs,
        device=torch.device("cpu"),
    )


def _make_graph_outputs(manager, vllm_config):
    ctx = prepare.Context(selection.Selection(), vllm_config, graph_manager=manager)
    prepare._make_graph_outputs(ctx)


def test_graph_outputs_are_made_before_the_first_capture():
    """vLLM makes the graphs' persistent output buffer in its first warm-up, which SAVE
    and LOAD skip: the prepare step makes it at the widest captured batch."""
    model_config = SimpleNamespace(get_hidden_size=lambda: 64, dtype=torch.bfloat16)
    vllm_config = SimpleNamespace(model_config=model_config)
    manager = _graph_manager([256, 8, 512, 1])
    _make_graph_outputs(manager, vllm_config)
    assert manager.hidden_states.shape == (512, 64)
    assert manager.hidden_states.dtype == torch.bfloat16
    kept = manager.hidden_states
    _make_graph_outputs(manager, vllm_config)  # made already: kept
    assert manager.hidden_states is kept
    other_rank = _graph_manager([256], last_rank=False)  # refused anyway (PP)
    _make_graph_outputs(other_rank, vllm_config)
    assert other_rank.hidden_states is None
    no_graphs = _graph_manager([])
    _make_graph_outputs(no_graphs, vllm_config)
    assert no_graphs.hidden_states is None
    _make_graph_outputs(None, vllm_config)  # no manager: nothing


# ---------------------------------------------------------------------------
# DeepGEMM and the DSA indexer's unit scales
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("supported", [True, False])
def test_deep_gemm_is_initialized_before_the_first_capture(monkeypatch, supported):
    calls = []
    dg = ModuleType("vllm.utils.deep_gemm")
    dg.is_deep_gemm_supported = lambda: supported
    dg._lazy_init = lambda: calls.append("init")
    utils = ModuleType("vllm.utils")
    utils.deep_gemm = dg
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.utils", utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.deep_gemm", dg)
    prepare._init_deep_gemm(CTX)
    assert calls == (["init"] if supported else [])
    monkeypatch.delitem(sys.modules, "vllm.utils.deep_gemm")
    monkeypatch.setattr(utils, "deep_gemm", None)
    prepare._init_deep_gemm(CTX)  # absent: no error


def test_the_norm_cluster_probe_runs_before_the_first_capture(monkeypatch):
    """FlashInfer 0.7.6 loads a CUDA module at a process's first norm, which
    invalidates a capture; an older FlashInfer has no probe."""
    calls = []
    norm_utils = _modules(
        monkeypatch,
        flashinfer__norm__utils=dict(_probe_max_cluster_n=lambda device: calls.append(device)),
    )
    monkeypatch.setattr(prepare.torch.cuda, "current_device", lambda: 3)
    prepare._probe_norm_cluster_size(CTX)
    assert calls == [3]
    del norm_utils._probe_max_cluster_n
    prepare._probe_norm_cluster_size(CTX)  # FlashInfer 0.7.3: no error
    assert calls == [3]


@pytest.mark.parametrize("release, ok", [("0.36", True), ("0.36", False), ("0.34", True)])
def test_the_zero_residual_is_as_large_as_the_largest_fused_all_reduce(monkeypatch, release, ok):
    monkeypatch.setattr(prepare, "_device", lambda: "cpu")
    made = []
    _modules(
        monkeypatch,
        vllm__model_executor__layers__fused_allreduce_gemma_rms_norm=dict(
            _can_use_flashinfer=lambda probe, tp: (ok, 4096 if ok else 0)
        ),
        vllm__models__common__ops__fused_allreduce_rms_norm=(
            dict(_zero_residual=lambda probe, n: made.append((tuple(probe.shape), n)))
            if release == "0.36"
            else {}
        ),
    )
    selected = selection.Selection(tp_size=2, functions=frozenset({"fused_allreduce_rms_norm"}))
    assert _applies("zero residual of the fused norm", selected)
    prepare._make_zero_residual(prepare.Context(selected, _config(tp=2)))
    assert made == ([((1, 64), 4096)] if ok and release == "0.36" else [])


def _fake_unit_scales(monkeypatch, use_mx=True):
    dg = ModuleType("vllm.utils.deep_gemm")
    dg._unit_mx_scales = {}
    dg._UNIT_UE8M0_X4 = 0x7F7F7F7F
    dg.mqa_logits_use_mx_scales = lambda: use_mx
    utils = ModuleType("vllm.utils")
    utils.deep_gemm = dg
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.utils", utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.deep_gemm", dg)
    monkeypatch.setattr(prepare.torch.cuda, "current_device", lambda: 0)
    real_full = prepare.torch.full
    monkeypatch.setattr(
        prepare.torch, "full", lambda size, v, dtype, device: real_full(size, v, dtype=dtype)
    )
    return dg


def _cfg(heads=64, tokens=8192, capture=512):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_n_heads=heads) if heads else SimpleNamespace()
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=tokens),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=capture),
    )


def test_dsa_indexer_unit_scales_exist_before_the_first_capture(monkeypatch):
    """SAVE and LOAD create vLLM's unit MX scales before the captures, filled and
    sized for the largest batch, so no capture or eager step creates or grows them."""
    dg = _fake_unit_scales(monkeypatch)
    prepare._make_mqa_logits_unit_scales(prepare.Context(selection.Selection(), _cfg()))
    (bufs,) = dg._unit_mx_scales.values()
    assert len(bufs) == 1 and bufs[0].numel() == 8192 * 64
    assert bool((bufs[0] == 0x7F7F7F7F).all())
    prepare._make_mqa_logits_unit_scales(
        prepare.Context(selection.Selection(), _cfg())
    )  # already large enough: kept
    assert len(bufs) == 1


@pytest.mark.parametrize("case", ["no_indexer", "not_sm100"])
def test_dsa_indexer_unit_scales_skipped(monkeypatch, case):
    dg = _fake_unit_scales(monkeypatch, use_mx=case != "not_sm100")
    prepare._make_mqa_logits_unit_scales(
        prepare.Context(selection.Selection(), _cfg(heads=None if case == "no_indexer" else 64))
    )
    assert dg._unit_mx_scales == {}


# ---------------------------------------------------------------------------
# Attention, Gated DeltaNet and all-reduce buffers follow the selection
# ---------------------------------------------------------------------------


def _backend(name, **halves):
    return SimpleNamespace(get_name=lambda: name, **halves)


def test_attention_backends_look_inside_composites():
    composite = _backend(
        "TRITON_FLASHINFER",
        general_backend_cls=_backend("TRITON_ATTN"),
        causal_backend_cls=_backend("FLASHINFER"),
    )
    layers = dict(a=SimpleNamespace(attn_backend=composite, impl="impl"), b=SimpleNamespace())
    selected = selection.select(_KernelModel(), _config(layers))
    assert selected.attention_backends == {"TRITON_FLASHINFER", "TRITON_ATTN", "FLASHINFER"}
    assert selected.attention_impls == ("impl",)
    assert "FLASHINFER" in selected.summary()


@pytest.mark.parametrize(
    "backend, name",
    [
        ("FLASHINFER", "FlashInfer attention workspace"),
        ("FLASHINFER", "FlashInfer attention metadata workspaces"),
        ("FLASHINFER_MLA", "FlashInfer MLA workspace and KV counters"),
        ("FLASHINFER_MLA_SPARSE", "FlashInfer sparse MLA workspace"),
        ("FLASHINFER_MLA_SPARSE_SM90", "FlashInfer sparse MLA workspace"),
        ("FLASHINFER_MLA_SPARSE_SM120", "FlashInfer sparse MLA workspace"),
    ],
)
def test_each_attention_workspace_follows_its_backend_only(backend, name):
    selected = selection.Selection(attention_backends=frozenset({backend}))
    applying = {e.name for e in prepare.ENTRIES if e.applies(selected)}
    assert name in applying
    others = {e.name for e in prepare.ENTRIES if e.applies(selection.Selection())}
    assert name not in others
    assert len(applying - others) == (2 if backend == "FLASHINFER" else 1)


def test_metadata_workspaces_are_made_for_the_groups_that_use_flashinfer(monkeypatch):
    made = []

    class FlashInferMetadataBuilder:
        def _get_workspace_buffer(self):
            made.append("builder")

    _modules(
        monkeypatch,
        vllm__v1__attention__backends__flashinfer=dict(
            FlashInferMetadataBuilder=FlashInferMetadataBuilder
        ),
    )
    # A composite shares one workspace between its halves: ask the composite.
    composite = SimpleNamespace(
        _builders=(object(), FlashInferMetadataBuilder()),
        _get_workspace_buffer=lambda: made.append("composite"),
    )
    builders = (SimpleNamespace(), FlashInferMetadataBuilder(), composite)
    prepare._make_metadata_workspaces(
        prepare.Context(selection.Selection(), None, metadata_builders=builders)
    )
    assert made == ["builder", "composite"]


def test_dense_mla_workspace_and_counters_are_made_as_the_first_forward_would(monkeypatch):
    """FlashInfer's MLA decode (vLLM's default for DeepSeek V3 on SM100) makes both in
    its first forward; the kernel never clears the counters before its first launch."""
    made = []
    monkeypatch.setattr(prepare, "_device", lambda: "cuda:0")
    _modules(
        monkeypatch,
        vllm__v1__attention__backends__mla__flashinfer_mla=dict(
            _get_workspace_buffer=lambda return_lse: made.append(("workspace", return_lse)),
            _get_multi_ctas_kv_counter_buffer=lambda n, device: made.append(("counters", n)),
            # cute-dsl serves the head counts TRT-LLM cannot tile; it has no counters.
            _select_mla_decode_backend=lambda heads: "cute-dsl" if heads == 96 else None,
        ),
        flashinfer__utils=dict(
            get_device_sm_count=lambda device: 132,
            get_trtllm_gen_multi_ctas_kv_counter_bytes=lambda batch, heads, sms: batch * heads * 4,
        ),
    )
    impls = (
        SimpleNamespace(_mla_counter_max_batch=8192, num_heads=16),
        SimpleNamespace(_mla_counter_max_batch=8192, num_heads=96),
        SimpleNamespace(num_heads=16),  # another backend's layer
    )
    prepare._make_mla_workspace(
        prepare.Context(selection.Selection(attention_impls=impls), SimpleNamespace())
    )
    assert made == [("workspace", False), ("counters", 8192 * 16 * 4)]


@pytest.mark.parametrize(
    "layer, applies",
    [
        (SimpleNamespace(gdn_prefill_backend="flashinfer"), True),
        (SimpleNamespace(gdn_prefill_backend="triton"), False),
        (SimpleNamespace(attn_backend=None), False),  # no GDN layer
        (
            SimpleNamespace(
                chunk_gated_delta_rule=SimpleNamespace(gdn_prefill_backend="flashinfer")
            ),
            True,
        ),
    ],
)
def test_gdn_tensormaps_follow_the_prefill_backend(layer, applies):
    selected = selection.select(_KernelModel(), _config({"l0": layer}))
    assert _applies("FlashInfer GDN prefill tensor maps", selected) is applies


@pytest.mark.parametrize("arch, made", [((9, 0), True), ((12, 0), True), ((10, 0), False)])
def test_gdn_tensormaps_are_made_where_the_kernel_keeps_them(monkeypatch, arch, made):
    cache = {}
    utils = _modules(
        monkeypatch,
        flashinfer__utils=dict(
            _cache_buf=cache,
            _get_cache_buf=lambda name, nbytes, device: cache.update({(name, device): nbytes}),
            get_compute_capability=lambda device: arch,
            get_device_sm_count=lambda device: 132,
        ),
    )
    assert utils._cache_buf is cache
    monkeypatch.setattr(prepare, "_device", lambda: "cuda:1")
    prepare._make_gdn_prefill_tensormaps(CTX)
    assert cache == ({("gdn_prefill_tensormaps", "cuda:1"): 132 * 128} if made else {})
    assert prepare._gdn_prefill_tensormaps_exist() is made


def _model_class(monkeypatch, module, body, **namespace):
    """A model class defined in a fake vLLM module ``module`` by ``body``."""
    mod = ModuleType(module)
    vars(mod).update(namespace)
    monkeypatch.setitem(sys.modules, module, mod)
    exec(body, vars(mod))  # noqa: S102
    return mod.Layer


def test_functions_are_found_at_module_level_and_inside_methods(monkeypatch):
    # DeepSeek V3.2: ``from ... import fused_allreduce_rms_norm`` at the top.
    top = _model_class(
        monkeypatch,
        "vllm.models.a.model",
        "class Layer:\n    def forward(self): pass",
        fused_allreduce_rms_norm=len,
    )
    # Kimi K3's latent MoE runner imports the kernel inside the method.
    inside = _model_class(
        monkeypatch,
        "vllm.models.b.runner",
        "class Layer:\n    def f(self):\n        def g():\n"
        "            from x import flashinfer_trtllm_fused_allreduce_norm\n        return g",
    )
    neither = _model_class(
        monkeypatch, "vllm.models.c.model", "class Layer:\n    def forward(self): pass"
    )
    elsewhere = _model_class(
        monkeypatch, "other.model", "class Layer: pass", mqa_logits_mx_inputs=len
    )

    def functions(*classes):
        model = SimpleNamespace(named_modules=lambda: [("m", cls()) for cls in classes])
        return selection.select(model, _config()).functions

    assert functions(top) == {"fused_allreduce_rms_norm"}
    assert functions(inside) == {"flashinfer_trtllm_fused_allreduce_norm"}
    assert functions(neither, elsewhere) == set()
    assert functions(type("Sub", (top,), {"__module__": "other.model"})) == functions(top)


@pytest.mark.parametrize(
    "tp, all_reduce, functions, applies",
    [
        (1, None, {"fused_allreduce_rms_norm"}, False),  # nothing to reduce
        (2, None, set(), False),
        (2, None, {"fused_allreduce_rms_norm"}, True),
        (2, None, {"mqa_logits_mx_inputs"}, False),
        (2, object(), set(), True),
    ],
)
def test_the_all_reduce_workspace_follows_its_users(tp, all_reduce, functions, applies):
    selected = selection.Selection(
        tp_size=tp, flashinfer_all_reduce=all_reduce, functions=frozenset(functions)
    )
    assert _applies("FlashInfer all-reduce workspace", selected) is applies


@pytest.mark.parametrize("comm", ["on", "disabled", "absent"])
def test_the_all_reduce_communicator_is_read_from_the_tp_group(monkeypatch, comm):
    fi_ar = {"on": SimpleNamespace(disabled=False), "disabled": SimpleNamespace(disabled=True)}
    group = SimpleNamespace(device_communicator=SimpleNamespace(fi_ar_comm=fi_ar.get(comm)))
    _modules(monkeypatch, vllm__distributed__parallel_state=dict(get_tp_group=lambda: group))
    selected = selection.select(_KernelModel(), _config(tp=2))
    assert selected.flashinfer_all_reduce is (fi_ar["on"] if comm == "on" else None)


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------


@pytest.fixture
def registry(monkeypatch):
    """Three entries on a fake device: each ``make`` moves the memory counters."""
    memory = SimpleNamespace(now=(0, 0, 0), order=[], held=set())

    def make(name, allocated, reserved, used):
        def run(ctx):
            memory.order.append(name)
            memory.now = tuple(a + b for a, b in zip(memory.now, (allocated, reserved, used)))

        return run

    entries = (
        prepare.Entry("late", prepare.CAPTURE, lambda s: True, make("late", 8, 0, 0)),
        prepare.Entry("torch", prepare.SIZING, lambda s: True, make("torch", 100, 256, 256)),
        prepare.Entry("library", prepare.SIZING, lambda s: True, make("library", 0, 0, 64)),
        prepare.Entry(
            "unused",
            prepare.SIZING,
            lambda s: bool(s.functions),
            make("unused", 1, 1, 1),
            lambda: "unused" in memory.held,
        ),
    )
    monkeypatch.setattr(prepare, "ENTRIES", entries)
    monkeypatch.setattr(prepare, "_made", {})
    monkeypatch.setattr(prepare, "_made_by_vllm", set())
    monkeypatch.setattr(prepare, "_memory", lambda: memory.now)
    return memory


def test_entries_run_in_order_once_and_their_sizes_are_kept(registry):
    # torch's segment is device memory too: it counts once.
    assert prepare.prepare(prepare.SIZING, CTX) == {"torch": 100, "library": 64}
    assert prepare.prepare(prepare.SIZING, CTX) == {}
    assert prepare.prepare(prepare.CAPTURE, CTX) == {"late": 8}
    assert registry.order == ["torch", "library", "late"]
    assert prepare.prepared() == {"torch": 100, "library": 64, "late": 8}


def test_without_the_sizing_point_vllm_makes_those_buffers(registry):
    """vLLM's own interface runs vLLM's warm-ups, on a vLLM whose sources
    Foundry does not pin (GPU: H100, vLLM #75101)."""
    prepare.prepare(prepare.CAPTURE, CTX)
    assert registry.order == ["late"]


def test_a_buffer_the_walk_missed_is_named_at_the_end_of_save(registry):
    prepare.prepare(prepare.SIZING, CTX)
    prepare.prepare(prepare.CAPTURE, CTX)
    assert prepare.missed() is None
    registry.held.add("unused")
    assert "unused" in prepare.missed()


def test_a_buffer_vllm_made_before_the_captures_is_not_missed(registry):
    registry.held.add("unused")
    prepare.prepare(prepare.CAPTURE, CTX)
    assert prepare.missed() is None


def test_entry_names_are_unique_and_sizing_comes_first():
    names = [e.name for e in prepare.ENTRIES]
    assert len(set(names)) == len(names)
    points = [e.point for e in prepare.ENTRIES]
    assert points == sorted(points, key=[prepare.SIZING, prepare.CAPTURE].index)


def test_checking_what_exists_imports_nothing():
    before = set(sys.modules)
    for entry in prepare.ENTRIES:
        if entry.exists is not None:
            assert entry.exists() is False
    assert set(sys.modules) == before
