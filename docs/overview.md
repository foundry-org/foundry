# Foundry Inference-Engine Integrations

Foundry ships an inference-engine integration that wraps an unmodified serving stack with cold-start graph persistence:

| Engine | Integration code | Documentation |
|---|---|---|
| SGLang | `foundry/python/foundry/integration/sglang/` | [`sglang/overview.md`](sglang/overview.md) |

SGLang declares Foundry as an optional dependency and calls `foundry.integration.sglang.api` from its own call sites through `sglang.srt.utils.foundry_adapter` (`--cuda-graph-persistence {save,load}`); no shim, no monkey-patches. Everything substantive — VMM region setup, graph save/load, warmup skipping — lives in the foundry package.

The vLLM integration for vLLM's V1 model runner (a shim in the foundry-org/vllm fork plus monkey-patches) was removed after upstream vLLM deleted the V1 runner; foundry-core 0.1.x keeps it.

For the checks an integration needs before reusing one rank's capture across a world, see [Shared rank-bound archives](shared-archive.md).

## Mental model

```mermaid
flowchart BT
    subgraph engine["Host engine (call sites only)"]
        SGL["SGLang core<br/>call sites in 10 files"]
    end

    subgraph shim["Engine-side adapter (version check + activation)"]
        SGL_SHIM["sglang/srt/utils/foundry_adapter.py<br/>version check + call-site wrappers"]
    end

    subgraph foundry["foundry/python/foundry/integration/sglang"]
        CFG["config.py — CUDAGraphExtensionConfig"]
        RT["runtime.py — WarmupState, VMM region,<br/>final_alloc_offset"]
        GOPS["graph_ops.py — save/load, manifest, fatbins"]
        HOOKS["api.py -> hooks.py — call-site functions"]
    end

    SGL  -- "call sites"                      --> SGL_SHIM
    SGL_SHIM  -- "api.py -> hooks.py"               --> HOOKS

    HOOKS --> CFG
    HOOKS --> RT
    HOOKS --> GOPS
```

## How it works

- **SAVE→LOAD cycle.** SAVE runs the full cold-start path once, captures CUDA graphs + kernel fatbins + a warmup-state JSON, and writes them to a per-rank workspace. LOAD restores from the workspace, skipping graph capture and kernel warmup.
- **Deterministic VMM region.** The integration calls `foundry::set_allocation_region(base_addr, region_size)` before NCCL / distributed init. Every allocation inside the region (model weights, KV pool, attention workspaces, captured-graph alloc events) lands at a byte-deterministic offset, so SAVE and LOAD address the same VMM offsets. Only memory *referenced by captured CUDA graphs* needs the region.
- **`final_alloc_offset` watermark.** SAVE records the final cursor position; LOAD maps the ranges live at SAVE's end ahead of time, then bump-allocates within the span.
- **Manifest-driven graph load.** Captured graphs are grouped into topology equivalence classes; one graph per group is built as a *template* and the rest become *on-demand* graphs that share the template's executor via per-graph node updates.
- **Spawn-time `LD_PRELOAD`.** `libcuda_hook.so` must be in `LD_PRELOAD` before any CUDA call so its `cuMemAlloc_v2` / `cuModuleLoad*` interposers run in every process. The integration sets the env var around each child spawn (`api.configure_subprocess` around each scheduler spawn; the SGLang scripts export nothing).

## Engine specifics (SGLang)

| Aspect | SGLang |
|---|---|
| Graph capture seam | `FullCudaGraphBackend.capture_one` (inside the decode / prefill runner `capture`) |
| Pre-graph warmup | sglang's own `BaseRunner.warmup()` (no model forward), unchanged on SAVE and LOAD |
| Profile forward | no startup profile forward (LOAD replays the saved `MemoryPoolConfig` instead of running `_resolve_memory_pool_config`) → single-pass SAVE |
| Compile interaction | `TORCHDYNAMO_DISABLE=1` is pinned (`pins.ENV_PINS`), so sglang's compiled helpers run eagerly |
| Per-bs metadata | allocated **outside** captured graph (FlashInfer wrappers) → both modes run the upstream capture loop and substitute only `capture_one`, so it allocates at the same points on SAVE and LOAD |
| MoE / EP | DeepEP low-latency (NVSHMEM) and DeepEP v2 (NCCL windows); sglang's warmup builds the dispatcher buffers and Foundry checks them (`graph_ops.capture_state_unsupported`), see [`sglang/hooks.md`](sglang/hooks.md) |
| Async graph builds | timing-independent: launched inside the capture context |
| Process model | `spawn`-based `mp.Process`; `api.activate` runs at the top of every scheduler / DP-controller process |
| Direct edits in host repo | call sites in 10 files (via `foundry_adapter`) |

[`sglang/overview.md`](sglang/overview.md) explains each in detail and how to use the integration.

## Reading order

- New to the integration: read `sglang/overview.md` end-to-end.
- Debugging a SAVE↔LOAD bug: read `sglang/memory-consistency.md`.
- Porting to a new engine: this file + `sglang/hooks.md` show the minimal contract.
