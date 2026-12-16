# vLLM Integration Overview

Foundry persists the CUDA graphs of vLLM's V2 model runner (MRV2) on SAVE and restores them on LOAD, without a
capture forward. It runs on **stock vLLM 0.34.x** (`vllm serve`, no fork) as a vLLM general plugin: 0.34.0 and any
0.34 patch release whose pinned sources still match 0.34.0's.

The V1-runner integration, which needed the foundry-org/vllm fork, was removed before this one (vLLM main deleted
the V1 runner, vllm#63373); foundry-core 0.1.x keeps it.

The design follows the SGLang integration: Foundry owns the logic behind a versioned API
(`foundry.integration.vllm.api`, `INTEGRATION_API_VERSION = (1, 0)`), and vLLM is meant to carry only small, generic
call sites that pass values. Until vLLM has a call site, Foundry installs a guarded stand-in for it (a monkeypatch,
`patches.py`), one per hook.

**Status: experimental.** Validated on stock vLLM 0.34.0 on one GB200 tray (4 GPUs), plain `vllm serve`, 12 greedy
prompts compared with a native start of the same flags; LOAD outputs were token-identical (12/12, logprob difference 0)
and decode latency unchanged:

| Model | Graphs | SAVE ready | LOAD ready (native, warm) | ITL c1, LOAD (native) |
|---|---|---|---|---|
| Qwen3-30B-A3B-FP8, TP4 | 21 FULL decode | 83-85 s | 74 s (77 s) | 3.93 ms (3.94) |

The ready times include the weight load. LOAD still runs vLLM's warmup and profiling passes; the experimental lean
switches skip them but were not validated here.

## Use it

```bash
export FOUNDRY_VLLM_CONFIG=$PWD/recipe/vllm/foundry.toml
FOUNDRY_VLLM_MODE=save vllm serve Qwen/Qwen3-30B-A3B-FP8 -tp 4 \
    --compilation-config '{"mode": 0}' --no-enable-extensible-kv-cache
# stop it once it serves; then, with the same flags:
FOUNDRY_VLLM_MODE=load vllm serve Qwen/Qwen3-30B-A3B-FP8 -tp 4 \
    --compilation-config '{"mode": 0}' --no-enable-extensible-kv-cache
```

`recipe/vllm/` has a serve script. Without `FOUNDRY_VLLM_CONFIG` the plugin does nothing (it does not even import
`foundry`). The TOML keys are documented in `python/foundry/integration/vllm/config.py`; `FOUNDRY_VLLM_MODE` replaces
the TOML's `mode`.

SAVE writes `<workspace_root>/rank_<N>/` per rank and then serves normally. LOAD restores from it; when it cannot
(see "Fallback"), it logs why and starts natively.

**Archive location.** Without `workspace_root` in the TOML, the archive goes to
`$VLLM_CACHE_ROOT/foundry/archive/<key>`, where `<key>` is 16 hex digits of the sha256 of the engine's identity (see
"Identity"), as the SGLang integration keys its default by the launch arguments (#57). Engines that differ never share
an archive, and a LOAD with the same flags finds its SAVE. A relative `workspace_root` is relative to the TOML, never
to the engine's working directory. SAVE replaces its `rank_<N>/` directory only when that is empty or a Foundry
archive; otherwise it falls back natively instead of deleting it.

Archives are trusted input: they hold kernel images (and, with breakable graphs, the names of the Python functions
LOAD calls between segments). Load only archives you wrote.

## How it works

- **Activation.** vLLM calls the `vllm.general_plugins` entry point (`foundry_vllm_plugin:register`) in every process.
  The API server has no Foundry hook loaded. It sets `VLLM_WORKER_MULTIPROC_METHOD=spawn` and wraps the start of the
  engine-core process (`patches.patch_engine_core_spawn`, around vLLM's `numa_utils.configure_subprocess`), so that
  only the engine core gets `LD_PRELOAD` of `libcuda_hook.so`, `FOUNDRY_MODE` and the early region reservation; its
  workers inherit them. The API server's own environment, and every other process it starts (JIT compilers, the
  multiprocessing resource tracker), stay without the hook, as with SGLang's `configure_subprocess`. The engine core
  and the workers check the vLLM source the patches cover (`support.PATCHED_SOURCES`, sha256 of each patched or
  directly called private function in vLLM 0.34.0), and install the patches.
- **Region.** Before distributed init, each worker binds Foundry's VMM region (LOAD first restores the archived CUDA
  modules). Right after it, every rank (also one that fell back) joins one agreement over vLLM's world CPU group;
  if any rank fell back, all do. Then allocations skip past a scratch area that NCCL's process-dependent buffers use.
- **Layout.** SAVE records the allocations live at its end (`get_live_region_ranges`) and the region cursor at four
  points: before and after the weight load, before the KV cache, before capture. LOAD checks that its cursor is at the
  same offset at each point, and maps SAVE's live ranges in two steps, each right before the allocations that land in
  them, so LOAD never holds more memory than SAVE did at the same point:
    - **Weights**, before the weight load (`preallocate_ranges`).
    - **KV cache and graph memory**, after vLLM's profiling and right before the KV cache is allocated
      (`extend_preallocation`); then the graph templates build in the background (not earlier: their driver memory
      would count in vLLM's profiling, which SAVE ran before it had graphs).

  vLLM's profiling in between allocates and frees as on SAVE: memory SAVE freed is mapped on demand when LOAD
  allocates it and released when LOAD frees it. Reservations other libraries carve from the region (torch symmetric
  memory, FlashInfer workspaces) are not mapped: their owners map them again at the same address.
- **KV budget.** SAVE records vLLM's profiled budget. LOAD profiles too (so both allocate alike) and uses SAVE's
  budget, because the graphs reference the KV cache and the memory after it at SAVE's addresses. Before mapping it,
  LOAD checks that SAVE's budget is within what its own profiling allows (1 % slack, at most 1 GiB) and that the GPU
  has the free memory for the KV cache and graph memory; otherwise it starts natively (see "Fallback").
- **FULL graphs.** A graph-capture backend in MRV2's `CudaGraphManager.capture` captures each FULL graph through
  Foundry (SAVE) or restores it (LOAD); vLLM serves the output buffers the backend returns.
- **All-reduce.** FlashInfer all-reduce stays on: its workspace (and the fused all-reduce + RMSNorm one) is created at
  a fixed point before capture, and its kernels read peers through a table this process fills. vLLM's custom
  all-reduce is **disabled** while Foundry is active (it registers each captured buffer with its peers after capture,
  which LOAD does not run). It is disabled on every rank before the per-rank checks, so the communicators are built
  alike; a fallback after the `config` step therefore runs natively with custom all-reduce off. An all-reduce that falls through to NCCL inside a FULL graph fails SAVE with an error: a
  captured NCCL kernel reads work descriptors that only its capture fills.
- **FlashInfer tactics.** vLLM's kernel autotune warmup is skipped while Foundry is active (it allocates
  process-dependent workspaces), so SAVE captures FlashInfer's default tactics. The SGLang integration instead captures
  with the tactics a plain start tuned (API 2.5); the vLLM route does not replay vLLM's autotune cache yet. Measured
  cost on GLM-5.3: about 1 % ITL.
- **Logging.** Loggers are named `vllm.foundry.*` (not `__name__`) so that vLLM's logging configuration covers them.
- **Identity.** SAVE writes `identity.json` per rank: GPU and driver, software versions (vLLM, torch, FlashInfer,
  NCCL, cuBLAS, CUTLASS DSL, Triton, DeepGEMM, Foundry), a digest of vLLM's `compile_factors()` plus the KV and capture sizes, a digest of the `VLLM_*`
  environment, the experimental switches and the world size.

## Fallback

`api.Unsupported` is raised before distributed init, per rank; the worker logs it and vLLM captures natively. Right
after distributed init every rank joins one agreement over vLLM's world CPU group (`after_distributed_init`, the
first Foundry collective), and if any rank fell back, every rank does (step `distributed init`), so no rank waits in a
collective the others skip. The checks in the last four rows run later; there too the ranks agree and all start
natively together.

| Step | Refused when |
|---|---|
| `vllm source` | vLLM is not a 0.34.x release, a pinned function's source differs from 0.34.0's, or a model state captures graphs inside the model's forward |
| `process` | the worker started without Foundry's hook (for example `VLLM_ENABLE_V1_MULTIPROCESSING=0`) |
| `config` | torch.compile on (pass `--compilation-config '{"mode": 0}'`), breakable PIECEWISE graphs (pass `"cudagraph_mode": "FULL_DECODE_ONLY"`), extensible KV cache, sleep mode, DP > 1, multi-node, DeepEP / NIXL EP all-to-all, EPLB, DBO / microbatching, weight offloading to CPU, KV cache offloading, multimodal encoder CUDA graphs, speculative decoding, LoRA, KV transfer, a non-`mp`/`uni` executor; `enforce_eager` is a quiet no-op |
| `archive` | LOAD: a rank has no finished SAVE, or its `identity.json` differs from this engine's. SAVE: the rank directory is neither empty nor a Foundry archive |
| `distributed init` | another rank of the engine fell back at one of the steps above |
| `weights_loaded` | SAVE and LOAD: a model weight lies outside Foundry's region, so its address can change between starts. This rules out vLLM's weight-cache daemon (`vllm preload`, `--load-format ipc_cache`) on vLLM 0.34, whose weights are attached over CUDA IPC at an address the driver picks per process |
| `load_model`, `weights_loaded` | LOAD only: the region cursor is not where SAVE's was |
| `kv_cache` | LOAD only: the cursor differs, SAVE's KV budget exceeds what this start measured, or the free memory cannot hold SAVE's KV cache and graph memory |

Once LOAD has mapped the KV cache, a failure is an error.

## Interim patches and the hooks that replace them

Seam IDs refer to the vLLM hook spec (draft). Each patch wraps one vLLM 0.34.0 function and calls the API.

| Patch (`patches.py`) | vLLM 0.34.0 function | API called | Replaced by |
|---|---|---|---|
| `patch_distributed_init` | `gpu_worker.init_worker_distributed_environment` | `before_distributed_init`, `after_distributed_init` | c1 |
| `patch_load_model` | `GPUModelRunner.load_model` (+ loader's `load_model`) | `before_load_model`, `after_load_model` | c2 |
| `patch_determine_available_memory` | `Worker.determine_available_memory` | `replay_kv_budget`, `record_kv_budget` | c4 |
| `patch_capture_model` | `GPUModelRunner.capture_model` | `capture_scope`, `lock_workspace_after_capture`, `log_init_summary` | c3, e1-e4, a5 |
| `patch_full_capture` (`capture_hook.py`) | `CudaGraphManager.capture`, `ModelCudaGraphManager.run_fullgraph` | `capture_one`, `skip_capture_warmup` | b1-b3 |
| `patch_profile_cudagraph_memory` | `GPUModelRunner.profile_cudagraph_memory` | (mode none inside) | b4 |
| `patch_nccl_all_reduce` | `PyNcclCommunicator.all_reduce` | (an error inside a FULL graph SAVE) | d4 |
| `patch_kernel_warmup` | `gpu_worker.kernel_warmup` | (skipped while active) | a2 / L1 config pins |
| `patch_jit_warmup` (experimental) | `gpu_worker.warmup_kernels` | | L1 config pin |
| `patch_profile_run` (experimental) | `GPUModelRunner.profile_run` | | L1 knob |
| `patch_engine_core_spawn` (API server) | `numa_utils.configure_subprocess` (engine core) | `configure_subprocess` | a4 |

## Experimental

The interim patches (`patches.py`, `capture_hook.py`, `support.py`'s source pins) are a time-boxed layer: each is
deleted when vLLM has the hook named in its "Replaced by" (the RFC's vLLM hooks PR, vllm#74759 tracks it), and the
0.34 series is the only one they cover.

The lean switches in the TOML's `[experimental]` table (`skip_cudagraph_memory_profile`, `skip_capture_warmup`,
`skip_jit_warmup`, `skip_profile_run`) skip vLLM's throwaway profiling and warmup passes. They are off by default, must
match between SAVE and LOAD (the identity records them), and are kept for a follow-up.

## Not supported yet

Breakable PIECEWISE graphs (the default for frontier models such as GLM-5 and DeepSeek V3.2 on vLLM 0.34), custom
all-reduce restore (not planned: FlashInfer all-reduce is vLLM 0.34's default), EP with DeepEP / NIXL EP, EPLB,
DP, multi-node, DBO, CPU offloading, multimodal encoder graphs, speculative decoding, LoRA, torch.compile archives,
the extensible KV cache, weights from vLLM's weight-cache daemon (`--load-format ipc_cache`; on newer vLLM the
daemon's `--weight-cache-backend vmm_ipc` maps them inside Foundry's region, with the vLLM hooks), and vLLM releases
outside the 0.34 series until vLLM has the hooks. Untested: the single-GPU and `uni` executor paths, H100 and x86
(every GPU run was on GB200, aarch64).
