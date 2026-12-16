# Foundry Inference-Engine Integrations

Foundry ships two inference-engine integrations that wrap an unmodified serving stack with cold-start graph persistence:

| Engine | Integration code | Documentation |
|---|---|---|
| vLLM | `foundry/python/foundry/integration/vllm/` | [`vllm/overview.md`](vllm/overview.md) |
| SGLang | `foundry/python/foundry/integration/sglang/` | [`sglang/overview.md`](sglang/overview.md) |

vLLM (V2 model runner, stock vLLM 0.34.x, experimental): a `vllm.general_plugins` entry point activates the integration when `FOUNDRY_VLLM_CONFIG` names a Foundry TOML; until vLLM has call sites for `foundry.integration.vllm.api`, source-pinned monkey-patches stand in for them, one per hook. SGLang: SGLang declares Foundry as an optional dependency and calls `foundry.integration.sglang.api` from its own call sites through `sglang.srt.utils.foundry_adapter` (`--cuda-graph-persistence {save,load}`); no shim, no monkey-patches. Everything substantive — VMM region setup, graph save/load, warmup skipping — lives in the foundry package.

## Mental model

```mermaid
flowchart BT
    subgraph engine["Host engine (unmodified except shim + minimal guards)"]
        VLLM["vLLM 0.34 (stock)<br/>no edits"]
        SGL["SGLang core<br/>call sites in 10 files"]
    end

    subgraph shim["Engine-side shims (re-export + activation)"]
        VLLM_SHIM["foundry_vllm_plugin (entry point)<br/>+ source-pinned interim patches"]
        SGL_SHIM["sglang/srt/utils/foundry_adapter.py<br/>version check + call-site wrappers"]
    end

    subgraph foundry["foundry/python/foundry/integration/<engine>"]
        CFG["config.py — CUDAGraphExtensionConfig"]
        RT["runtime.py — WarmupState, VMM region,<br/>final_alloc_offset"]
        GOPS["graph_ops.py — save/load, manifest, fatbins"]
        HOOKS["api.py -> hooks.py — call-site functions"]
    end

    VLLM -- "vllm.general_plugins" --> VLLM_SHIM
    SGL  -- "call sites"                      --> SGL_SHIM
    VLLM_SHIM -- "patches.py -> api.py" --> HOOKS
    SGL_SHIM  -- "api.py -> hooks.py"               --> HOOKS

    HOOKS --> CFG
    HOOKS --> RT
    HOOKS --> GOPS
```

## What both integrations share

- **SAVE→LOAD cycle.** SAVE runs the full cold-start path once, captures CUDA graphs + kernel fatbins + a warmup-state JSON, and writes them to a per-rank workspace. LOAD restores from the workspace, skipping graph capture and kernel warmup.
- **Deterministic VMM region.** Both integrations call `foundry::set_allocation_region(base_addr, region_size)` before NCCL / distributed init. Every allocation inside the region (model weights, KV pool, attention workspaces, captured-graph alloc events) lands at a byte-deterministic offset, so SAVE and LOAD address the same VMM offsets. Only memory *referenced by captured CUDA graphs* needs the region; the vLLM integration now calls `foundry::stop_allocation_region()` at the end of `capture_model` so subsequent runtime allocations (sampler warmup, scheduler buffers, inference workspaces) fall back to the standard CUDA caching allocator instead of paying VMM overhead.
- **`final_alloc_offset` watermark.** SAVE records the final cursor position; LOAD preallocates the same range via a single `cuMemCreate+cuMemMap`, then bump-allocates within it. Because `stop_allocation_region` fires before sampler warmup, the watermark reflects only the VMM-tracked working set, not transient post-capture allocations.
- **Manifest-driven graph load.** Captured graphs are grouped into topology equivalence classes; one graph per group is built as a *template* and the rest become *on-demand* graphs that share the template's executor via per-graph node updates.
- **Spawn-time `LD_PRELOAD`.** `libcuda_hook.so` must be in `LD_PRELOAD` before any CUDA call so its `cuMemAlloc_v2` / `cuModuleLoad*` interposers run in every process. The integrations set the env var before child spawn (SGLang: `api.configure_subprocess` around each scheduler spawn; the SGLang scripts export nothing); vLLM: the API server wraps the engine-core spawn (`patches.patch_engine_core_spawn`), and the workers inherit it from the engine core.

## What differs between the two

| Aspect | vLLM | SGLang |
|---|---|---|
| Graph capture seam | MRV2 `CudaGraphManager.capture` (FULL); breakable PIECEWISE graphs refused (native fallback) for now | `FullCudaGraphBackend.capture_one` (inside the decode / prefill runner `capture`) |
| Pre-graph warmup | `kernel_warmup` skipped; vLLM's other warmups run on SAVE and LOAD alike (experimental lean switches skip them) | sglang's own `BaseRunner.warmup()` (no model forward), unchanged on SAVE and LOAD |
| Profile forward | yes on SAVE and LOAD (LOAD uses SAVE's KV budget); single-pass SAVE | no startup profile forward (LOAD replays the saved `MemoryPoolConfig` instead of running `_resolve_memory_pool_config`) → single-pass SAVE |
| Compile interaction | `torch.compile` must be off (`--compilation-config '{"mode": 0}'`), else native fallback | `TORCHDYNAMO_DISABLE=1` is pinned (`pins.ENV_PINS`), so sglang's compiled helpers run eagerly |
| Per-bs metadata | allocated **inside** captured graph (recorded as alloc events) | allocated **outside** captured graph (FlashInfer wrappers) → both modes run the upstream capture loop and substitute only `capture_one`, so it allocates at the same points on SAVE and LOAD |
| MoE / EP | EP with vLLM's default all-to-all; DeepEP / NIXL EP and EPLB refused (native fallback) for now | DeepEP low-latency (NVSHMEM) and DeepEP v2 (NCCL windows); sglang's warmup builds the dispatcher buffers and Foundry checks them (`graph_ops.capture_state_unsupported`), see [`sglang/hooks.md`](sglang/hooks.md) |
| DP | refused (native fallback) for now | n/a |
| Async graph builds | kicked off **after** weight load (driver contention with `load_weights` was net-negative); overlaps with KV-cache + scheduler bring-up instead | timing-independent: launched inside the capture context |
| Process model | `uni` / `mp` executors, `spawn` start method (the API server sets it, and gives the engine core alone `LD_PRELOAD`) | `spawn`-based `mp.Process`; `api.activate` runs at the top of every scheduler / DP-controller process |
| Direct edits in host repo | none (interim patches; vLLM hooks proposed) | call sites in 10 files (via `foundry_adapter`) |

The per-engine `overview.md` pages explain those differences in detail and how to use each integration.

## Reading order

- New to the integrations: read `vllm/overview.md` or `sglang/overview.md` end-to-end.
- Debugging a SAVE↔LOAD bug: read `sglang/memory-consistency.md`; the same invariants hold for vLLM.
- Porting to a new engine: this file + `sglang/hooks.md` + `python/foundry/integration/vllm/api.py` show the minimal contract.
