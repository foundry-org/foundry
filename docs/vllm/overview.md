# vLLM Integration Overview

Foundry persists the CUDA graphs of vLLM's V2 model runner (MRV2) on SAVE and restores them on LOAD, without a
capture forward. It runs on **stock vLLM 0.34.x** (`vllm serve`, no fork) as a vLLM general plugin: 0.34.0 and any
0.34 patch release whose pinned sources still match 0.34.0's.

The V1-runner integration, which needed the foundry-org/vllm fork, was removed before this one (vLLM main deleted
the V1 runner, vllm#63373); foundry-core 0.1.x keeps it.

The design follows the SGLang integration: Foundry owns the logic behind a versioned API
(`foundry.integration.vllm.api`, `INTEGRATION_API_VERSION = (1, 3)`), and vLLM is meant to carry only small, generic
call sites that pass values. Until vLLM has a call site, Foundry installs a guarded stand-in for it (a monkeypatch,
`patches.py`), one per hook. A vLLM with its own interface (`--cuda-graph-persistence`, below) needs no patches.

**Status: experimental.** Validated on stock vLLM 0.34.0 on GB200, plain `vllm serve`, 12 greedy prompts compared
with a native start of the same flags; SAVE and LOAD outputs were token-identical (12/12, logprob difference 0) and
decode latency unchanged:

| Model, parallelism | Graphs | Native ready | SAVE ready | LOAD ready | ITL c1, LOAD (native) |
|---|---|---|---|---|---|
| Qwen3-30B-A3B-FP8, 1 GPU (`uni`) | 21 FULL decode | 64.9 s | 63.8 s | 59.8 s | 3.344 ms (3.389) |
| Qwen3-30B-A3B-FP8, TP2 | 21 FULL decode | 171.2 s (cold JIT caches) | 79.0 s | 74.0 s | 3.384 ms (3.381) |
| Qwen3-30B-A3B-FP8, TP4 | 21 FULL decode | 79.1 s | 83.1 s | 76.0 s | 4.095 ms (4.089) |
| GLM-5.3-NVFP4, TP4 + EP, breakable | 21 FULL + 54 breakable entries (7,638 graphs) | 576.8 s (cold JIT caches) | 744.1 s | 485.6 s | 6.954 ms (6.933) |

Native ready times are with warm JIT caches unless marked; the first native start on a host compiles kernels in
vLLM's warm-up (1 GPU: 182.3 s). LOAD's gain over a warm native start is small for Qwen (2-5 s): its capture takes
seconds. The GLM arms read the weights from the shared model cache each time (321.9 s, 447.1 s and 377.8 s): outside
the weight load, native took 254.9 s, SAVE 297.0 s and LOAD 107.8 s, and `capture_model` took 193.4 s on SAVE and
18.5 s on LOAD.

The ready times include the weight load (from the page cache). LOAD skips vLLM's kernel warm-up (see "Kernel
warm-up") and the graph captures. These measurements predate the memory plan (below): SAVE and LOAD both ran vLLM's
memory profiling, and LOAD ran a warm-up forward before each restored graph unless lean LOAD (below, opt-in) showed
it could be skipped.

## Use it

```bash
export FOUNDRY_VLLM_CONFIG=$PWD/recipe/vllm/foundry.toml
# The first SAVE of an engine records the memory plan and starts natively; stop it once it
# serves and run SAVE again, which saves the graphs:
FOUNDRY_VLLM_MODE=save vllm serve Qwen/Qwen3-30B-A3B-FP8 -tp 4 \
    --compilation-config '{"mode": 0}' --no-enable-extensible-kv-cache
# stop it once it serves; then, with the same flags:
FOUNDRY_VLLM_MODE=load vllm serve Qwen/Qwen3-30B-A3B-FP8 -tp 4 \
    --compilation-config '{"mode": 0}' --no-enable-extensible-kv-cache
```

`recipe/vllm/` has a serve script. Without `FOUNDRY_VLLM_CONFIG` the plugin does nothing (it does not even import
`foundry`). The TOML keys are documented in `python/foundry/integration/vllm/config.py`; `FOUNDRY_VLLM_MODE` replaces
the TOML's `mode`.

SAVE writes `<workspace_root>/rank_<N>/` per rank and then serves normally (the first one, a recording start, writes
only the memory plan there; see "Memory plan"). LOAD restores from it; when it cannot
(see "Fallback"), it logs why and starts natively.

**Archive location.** Without `workspace_root` in the TOML, the archive goes to
`$VLLM_CACHE_ROOT/foundry/archive/<key>`, where `<key>` is 16 hex digits of the sha256 of the engine's identity (see
"Identity"), as the SGLang integration keys its default by the launch arguments (#57). Engines that differ never share
an archive, and a LOAD with the same flags finds its SAVE. A relative `workspace_root` is relative to the TOML, never
to the engine's working directory. SAVE replaces its `rank_<N>/` directory only when that is empty or a Foundry
archive; otherwise it falls back natively instead of deleting it.

Archives are trusted input: they hold kernel images (and, with breakable graphs, the names of the Python functions
LOAD calls between segments). Load only archives you wrote.

### With vLLM's own interface

A vLLM that has `vllm.v1.worker.gpu.cudagraph_persistence` (the `CudaGraphPersistenceBackend` call sites proposed in
vllm-project/vllm#74759) drives Foundry itself, and the plugin stands aside (`FOUNDRY_VLLM_CONFIG` is ignored with a
warning). The mode comes from the flag, the TOML from `--cuda-graph-persistence-config` (optional: without it, the
defaults of `config.py`, including the keyed archive under `VLLM_CACHE_ROOT`):

```bash
vllm serve Qwen/Qwen3-30B-A3B-FP8 -tp 4 --cuda-graph-persistence save \
    --cuda-graph-persistence-config $PWD/recipe/vllm/foundry.toml
# stop it once it serves; then, with the same flags:
vllm serve Qwen/Qwen3-30B-A3B-FP8 -tp 4 --cuda-graph-persistence load \
    --cuda-graph-persistence-config $PWD/recipe/vllm/foundry.toml
```

vLLM pins what a persisted graph cannot replay (torch.compile, the extensible KV cache, custom all-reduce) and logs each
pin. FlashInfer is not tuned under persistence: SAVE and LOAD serve the tactics an earlier start without the flag tuned
and stored in vLLM's FlashInfer autotune cache, so the captured, restored and eager kernels are the ones that start
picked (a tuning pass would allocate differently on SAVE and LOAD). Nothing of FlashInfer's is kept in the archive. The
engine processes start with `spawn`: the hook is loaded through `LD_PRELOAD`, which only a newly executed process
reads. vLLM's adapter needs API 1.3 for FULL decode graphs and calls `capture_one_breakable` from 1.4 on. For breakable
graphs vLLM's capture takes a segment `graph_factory` (Foundry passes its graph class), records eager steps as
`EagerStep(fn, args, kwargs)` values (archived as on the plugin route, without reading a closure) and, asked with
`eager_collectives`, runs pynccl all-reduces as eager steps. The lean LOAD skips still need their vLLM call sites, so
lean LOAD works only through the plugin on vLLM 0.34 for now.

With vLLM's weight-cache daemon (`vllm preload`, engines on `--load-format ipc_cache`), start the daemon with
`--weight-cache-backend vmm_ipc`. The engine then maps each daemon allocation at an address it reserves, and Foundry's
hook hands out that address from its region, so the weights keep their address from SAVE to LOAD (Qwen3-30B-A3B-FP8
TP4 on GB200: two LOADs restored, outputs identical to native). With the default `torch_ipc` backend the driver picks
the address per process, and SAVE and LOAD start natively (step `weights_loaded`).

Weights that another component maps outside Foundry's region at addresses it keeps fixed (for example a weight
service whose readers map every allocation at a window base plus the offset of its slot in a committed layout) are
declared by that component before the weight check: `api.declare_external_weights(name, ranges, token)`,
with `ranges` the `(start, size)` windows and `token` what they hold (for such a service: the windows and a digest of
the allocation layout that fixes every address in them). SAVE records the declarations and every model tensor inside
them (`external_weights.json`); LOAD restores only when the same windows are declared with the same tokens and each of
those tensors lies at SAVE's address. Nothing is relocated, and breakable eager steps may read such tensors. The token
is the owner's promise; do not declare memory whose address the driver picks (CUDA IPC handles). The engine's TOML
must opt in (`accept_external_weights = true`, logged and recorded in the identity); without it a declaration is a
refusal at `weights_loaded`.

### Expert-parallel engines

An expert-parallel (MoE) engine whose data-parallel ranks run as separate processes (external load balancing) is one
engine across every DP rank: a LOAD needs every DP rank's finished SAVE with the same identity (`config.engine_ranks`),
`VLLM_DP_RANK*` is left out of the identity, and the ranks agree over vLLM's world group, which spans every DP rank
(vLLM 0.34 builds it from `world_size_across_dp`). What else each feature needs, through the interim patches on vLLM
0.34 (vLLM's own interface has no hook for them yet, so there they stay refused):

| Feature | Where its memory is | What Foundry does |
|---|---|---|
| EPLB | expert maps and load counters: model tensors in the region; rebalancing rewrites them and the expert weights in place | builds the EPLB communicator (NCCL / NIXL / UCX buffers at process-dependent points) outside the region (`api.uncaptured_allocations`, seam c5) |
| DeepEP low latency | RDMA buffer in NVSHMEM's symmetric heap: a large reserve at the hook's deterministic hint above the region | fabric memory, no NVLink buffer (cudaMalloc + CUDA IPC, unused by the low-latency kernels); LOAD binds NVSHMEM into the restored CUDA modules after the weights |
| NIXL EP | NIXL EP's fixed-VA window (`NIXL_EP_VA_BASE`, a NIXL EP built with it) | builds its agents and registrations outside the region; checks the RDMA buffer is in the window |
| FlashInfer NVLink one-sided | MNNVL workspace reserved at `FI_MNNVL_VA_BASE` | pins the reserve at the window, builds it outside the region; checks the workspace address |

A window variable must name a free range outside Foundry's region, the same on SAVE and LOAD; a buffer found elsewhere
while the model is built is a refusal at `weights_loaded` on every rank. DeepEP high-throughput (its kernels use the
NVLink buffer), the other all-to-all backends, elastic EP and multi-node engines stay refused.

Launch details that differ between starts of one deployment but only feed tensors the graphs read by address, for
example EPLB's expert-placement file per survivor set, can be left out of the identity in the TOML:

```toml
[identity]
excluded_fields = ["parallel_config.eplb_config.initial_placement"]
excluded_env = []   # VLLM_* names (prefixes)
```

The exclusions are logged and recorded in the identity, so an archive restores only under the same exclusions.

## How it works

- **Activation.** vLLM calls the `vllm.general_plugins` entry point (`foundry_vllm_plugin:register`) in every process.
  The API server has no Foundry hook loaded. It sets `VLLM_WORKER_MULTIPROC_METHOD=spawn` and wraps the start of the
  engine-core process (`patches.patch_engine_core_spawn`, around vLLM's `numa_utils.configure_subprocess`), so that
  only the engine core gets `LD_PRELOAD` of `libcuda_hook.so`, `FOUNDRY_MODE` and the early region reservation; its
  workers inherit them. The API server's own environment, and the processes it starts later (JIT compilers), stay
  without the hook, as with SGLang's `configure_subprocess`. The multiprocessing resource tracker, which the first
  `spawn` start launches, starts inside that window too and inherits the hook; it makes no CUDA calls. The engine core
  and the workers check the vLLM source the patches cover (`support.PATCHED_SOURCES`, sha256 of each patched or
  directly called private function in vLLM 0.34.0), and install the patches.
- **Region.** Before distributed init, each worker binds Foundry's VMM region (LOAD first restores the archived CUDA
  modules). Right after it, every rank (also one that fell back) joins one agreement over vLLM's world CPU group;
  if any rank fell back, all do. A refusal of the configuration needs no agreement: every rank refuses alike, and no
  collective runs (the workers of a multi-node engine's other nodes never load the patches, so they could never
  join one). Then allocations skip past a scratch area that NCCL's process-dependent buffers use.
- **Layout.** SAVE records the allocations live at its end (`get_live_region_ranges`) and the region cursor at four
  points: before and after the weight load, before the KV cache, before capture. LOAD checks that its cursor is at the
  same offset at each point, and maps SAVE's live ranges in two steps, each right before the allocations that land in
  them, so LOAD never holds more memory than SAVE did at the same point:
    - **Weights**, before the weight load (`extend_preallocation`, which starts the span).
    - **KV cache and graph memory**, right before the KV cache is allocated (`extend_preallocation`); then the graph
      templates build in the background (not earlier: their driver memory would count in vLLM's profiling when it
      runs).

  In between LOAD does what SAVE did: nothing with a memory plan, vLLM's profiling (allocating and freeing as on
  SAVE) without one. Memory SAVE freed is mapped on demand when LOAD allocates it and released when LOAD frees it. Reservations other libraries carve from the region (torch symmetric
  memory, FlashInfer workspaces) are not mapped: their owners map them again at the same address.
- **KV budget.** SAVE and LOAD take it from the memory plan (next section) and run no profiling. LOAD uses SAVE's
  budget, because the graphs reference the KV cache and the memory after it at SAVE's addresses, after checking that
  the GPU has the free memory for the KV cache and graph memory; otherwise it starts natively (see "Fallback"). An
  archive saved without a plan (vLLM's own interface, which has no call site before profiling yet) was sized by
  vLLM's profiling: its LOAD profiles too and checks that SAVE's budget is within what that allows (1 % slack, at
  most 1 GiB).
- **FULL graphs.** A graph-capture backend in MRV2's `CudaGraphManager.capture` captures each FULL graph through
  Foundry (SAVE) or restores it (LOAD); vLLM serves the output buffers the backend returns.
- **Breakable (PIECEWISE) graphs**, the default for frontier models: each segment is a Foundry graph; each eager step
  between segments (attention, the DSA indexer, ...) is archived by callee name and arguments (tensors by address,
  modules by name) and rebuilt on LOAD. NCCL all-reduces inside a breakable capture run as eager steps, never
  captured: a captured NCCL kernel reads work descriptors that only its capture fills. An eager step whose arguments
  Foundry cannot describe (anything but tensors, model modules, layer names, scalars, dtypes and containers of them)
  fails the SAVE with an error naming the object, after the weights and the KV cache are set up. In vLLM 0.34 this is
  the case for DeepSeek V4, whose attention step can receive a `QuantizedActivation`; start such a model without
  Foundry, or with `--compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'`. Only GLM-5.3 was run
  with breakable graphs.
- **All-reduce.** FlashInfer all-reduce stays on: its workspace (and the fused all-reduce + RMSNorm one) is created at
  a fixed point before capture, and its kernels read peers through a table this process fills. vLLM's custom
  all-reduce is **disabled** while Foundry is active (it registers each captured buffer with its peers after capture,
  which LOAD does not run). It is disabled on every rank before the per-rank checks, so the communicators are built
  alike; a fallback after the `config` step therefore runs natively with custom all-reduce off. An all-reduce that
  falls through to NCCL inside a FULL graph fails SAVE with an error.
- **Kernel warm-up.** vLLM's `kernel_warmup` is skipped while Foundry is active, on SAVE and LOAD alike: its JIT
  warm-up registry, DeepGEMM's warm-up, FlashInfer's autotune and attention warm-up, and the Triton and CuTe DSL
  warm-ups. They allocate process-dependent workspaces, which would move every later allocation away from the archived
  addresses. Two consequences:
    - SAVE captures FlashInfer's default tactics. The SGLang integration instead captures with the tactics a plain
      start tuned (API 2.5); the vLLM route does not replay vLLM's autotune cache yet. Measured cost on GLM-5.3: about
      1 % ITL.
    - Kernels the warm-up would have compiled at start-up compile at their first use while serving when the JIT caches
      are cold (a new host or pod): DeepGEMM's under `$VLLM_CACHE_ROOT/deep_gemm`, Triton's, FlashInfer's.
      Measured on Qwen3-30B-A3B-FP8 (one GB200): with those caches moved away, 5 of the first 42 requests of new
      prompt lengths took 2.0-4.0 s instead of under 0.1 s, and the TTFT p99 of a 24-request benchmark was 3.1 s.
      Keep those caches on persistent storage, next to the archive (the default archive is under `VLLM_CACHE_ROOT`
      too). With warm caches the warm-up is short, and most of LOAD's gain over a native start whose
      caches are cold is this warm-up (see the table above).
- **Logging.** Loggers are named `vllm.foundry.*` (not `__name__`) so that vLLM's logging configuration covers them.
- **Identity.** SAVE writes `identity.json` per rank: GPU and driver, software versions (vLLM, torch, FlashInfer,
  NCCL, cuBLAS, CUTLASS DSL, Triton, DeepGEMM, Foundry), a digest of vLLM's `compile_factors()` plus the KV and
  capture sizes, a digest of the `VLLM_*` environment (without addresses, ports and Kubernetes service links), the
  experimental switches, the world size and Foundry's allocation region (`base_addr`, `region_size`,
  `scratch_space_size`: the graphs hold absolute addresses inside it).

## Disaggregated prefill and decode

With vLLM's native persistence interface, use the built-in `NixlConnector` with CUDA buffers and
one-way pull transfers. Set `--kv-transfer-config` to
`'{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'` on prefill and
`'{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'` on decode.

Use a separate archive directory for each role. SAVE and LOAD must agree on the transfer
configuration except for `engine_id`. Let vLLM generate a fresh ID on each start. NIXL registers
the live KV cache and exchanges connection information at runtime. The archive contains no
transfer handles or request KV data.

## Fallback

`api.Unsupported` is raised before distributed init, per rank; the worker logs it and vLLM captures natively. Right
after distributed init every rank joins one agreement over vLLM's world CPU group (`after_distributed_init`, the
first Foundry collective), and if any rank fell back, every rank does (step `distributed init`), so no rank waits in a
collective the others skip. A refusal at `config` follows from the configuration alone, so every rank refuses alike
and no agreement runs. The `weights_loaded` check, the `model state` check and LOAD's layout checks run later; there
too the ranks agree and all start natively together.

| Step | Refused when |
|---|---|
| `vllm source` | vLLM is not a 0.34.x release, or a pinned function's source differs from 0.34.0's |
| `process` | the worker started without Foundry's hook (for example `VLLM_ENABLE_V1_MULTIPROCESSING=0`) |
| `config` | torch.compile on (pass `--compilation-config '{"mode": 0}'`), extensible KV cache, sleep mode, multi-node, pipeline parallelism, prefill or decode context parallelism, an all-to-all backend other than `allgather_reducescatter` without its mechanism (above: its patch, an unchanged pinned source, its window), EPLB without its communicator patch, elastic EP, DBO / microbatching, weight offloading to CPU, KV cache offloading, multimodal encoder CUDA graphs, speculative decoding, LoRA, KV transfer outside [native NIXL pull](#disaggregated-prefill-and-decode), a non-`mp`/`uni` executor, `PYTORCH_CUDA_ALLOC_CONF` (or `PYTORCH_ALLOC_CONF`) with `expandable_segments:True` or a backend other than `native`; `enforce_eager` is a quiet no-op |
| `archive` | LOAD: a rank has no finished SAVE, its `identity.json` differs from this engine's, or the archive cannot be read. SAVE: the rank directory is neither empty nor a Foundry archive, or cannot be read or written |
| `region` | Foundry's allocation region cannot be reserved at `base_addr` (another mapping overlaps it) |
| `distributed init` | another rank of the engine fell back at one of the steps above |
| `weights_loaded` | SAVE and LOAD: an all-to-all buffer is not in its fixed-VA window; a model weight lies outside Foundry's region and outside declared external weights (or they were declared without `accept_external_weights`), so its address can change between starts. This rules out vLLM's weight-cache daemon (`vllm preload`, `--load-format ipc_cache`) on vLLM 0.34, whose weights are attached over CUDA IPC at an address the driver picks per process. Declared external weights: a window overlaps the region or another declaration; LOAD only: the archive declares other windows or tokens, or a model tensor in them lies elsewhere than on SAVE |
| `load_model`, `weights_loaded` | LOAD only: the region cursor is not where SAVE's was |
| `kv_cache` | LOAD only: the cursor differs, SAVE's KV budget exceeds what this start measured, or the free memory cannot hold SAVE's KV cache and graph memory |
| `model state` | SAVE only, at capture: the runner's model state captures CUDA graphs of its own (`capture_inner_cudagraphs`; vLLM 0.34: DeepSeek V4.1) |

Once LOAD has mapped the KV cache, a failure is an error.

## Interim patches and the hooks that replace them

Seam IDs refer to the vLLM hook spec (draft). Each patch wraps one vLLM 0.34.0 function and calls the API.

| Patch (`patches.py`) | vLLM 0.34.0 function | API called | Replaced by |
|---|---|---|---|
| `patch_distributed_init` | `gpu_worker.init_worker_distributed_environment` | `before_distributed_init`, `after_distributed_init` | c1 |
| `patch_load_model` | `GPUModelRunner.load_model` (+ loader's `load_model`) | `before_load_model`, `after_load_model` | c2 |
| `patch_determine_available_memory` | `Worker.determine_available_memory` | `replay_kv_budget`, `record_kv_budget` | c4 |
| `patch_capture_model` | `GPUModelRunner.capture_model` | `capture_scope`, `lock_workspace_after_capture`, `log_init_summary` | c3, e1-e4, a5 |
| `patch_full_capture` (`capture_hook.py`) | `CudaGraphManager.capture`, `ModelCudaGraphManager.run_fullgraph` | `capture_warmup`, `capture_one` | b1-b3 |
| `patch_profile_cudagraph_memory` | `GPUModelRunner.profile_cudagraph_memory` | `replay_graph_memory_estimate`, `record_graph_memory_estimate` (mode none inside) | b4 |
| `patch_breakable_capture` | `BreakableCUDAGraphWrapper._capture` | `capture_one_breakable` | d1-d3 |
| `patch_breakable_nccl_all_reduce` | `PyNcclCommunicator.all_reduce` | (`EAGER_OPS`) | d4 |
| `patch_kernel_warmup` | `gpu_worker.kernel_warmup` | (skipped while active) | a2 / L1 config pins |
| `patch_jit_warmup` (experimental) | `gpu_worker.warmup_kernels` | | L1 config pin |
| `patch_profile_run` | `GPUModelRunner.profile_run` | `prepare_profile_run` | e0 |
| `patch_engine_core_spawn` (API server) | `numa_utils.configure_subprocess` (engine core) | `configure_subprocess` | a4 |

## Memory plan

vLLM sizes the KV cache by profiling: a forward at the largest batch (`profile_run`) and a throwaway capture of the
largest graphs (`profile_cudagraph_memory`), then a measurement. Both passes create state on first use that depends
on the process (workspaces, buffers grown in steps), and a LOAD must allocate exactly as its SAVE did. So neither runs
them: they take the sizes from a memory plan (`memory_plan.json` in each rank directory).

1. **Recording start.** A SAVE that finds no plan for this engine (or any rank of it without one) runs vLLM's
   profiling as usual, which also warms the JIT caches. It records the KV budget, vLLM's peak memory above what is
   allocated before the KV cache, the graph-memory estimate and the engine identity, then starts natively on every
   rank: its graphs are captured natively and nothing is archived. This start replaces the warm native start a SAVE
   needed before (FlashInfer's autotune cache).
2. **SAVE.** With a plan valid on every rank (same identity, and the free memory holds the KV cache and the peak),
   SAVE skips the profile run and the estimate, creates the profile run's workspaces where the profile run would
   start (`api.prepare_profile_run`: FlashInfer's TRT-LLM attention workspace when a layer uses FlashInfer, vLLM's
   FlashInfer all-reduce workspace), and returns the plan's budget. It keeps the plan when it replaces the rank
   directory, so the archive carries it.
3. **LOAD** does the same, then maps SAVE's KV cache and graph memory. A rank whose plan does not fit takes every
   rank to a native start.

The plan replaces vLLM's own startup plan, which Foundry turns off (`VLLM_ENABLE_STARTUP_PLAN=0`) while it is
active: vLLM's would set the KV size after the archive identity is computed. With an explicit
`--kv-cache-memory-bytes` vLLM measures no peak, and the plan then checks the KV cache alone. With `--num-gpu-blocks-override` the plan checks the KV cache vLLM allocates (that many blocks), not the budget it
measured, which can be larger than the free memory (vLLM 0.34's budget leaves out weights mapped read-only from GMS).

Without the profiling passes, state they used to create on first use is created later, at the first warm-up or
capture, on SAVE and LOAD alike (the first warm-up of each capture mode runs on both).

## Lean LOAD

A pass vLLM runs before serving produces nothing a LOAD keeps: the eager warm-up forward before each graph. The
TOML's `[lean_load]` table lets LOAD skip it; the switch is **off by default** (opt-in, see "Limits" below).

On SAVE and LOAD alike, before the first warm-up on vLLM's capture stream, Foundry creates that stream's cuBLAS
workspace.

SAVE runs the warm-ups as usual and records what they left: allocations and address reservations held in Foundry's
region, and live tensors anywhere in torch's caching allocator, also inside segments made before them.

- `skip_restore_warmup`: LOAD runs the first eager warm-up of each capture mode (FULL, PIECEWISE), which creates vLLM's
  persistent output buffers and other state made on first use, and skips the others (FULL graphs and breakable
  PIECEWISE entries). A restored graph runs no forward, so it needs no warm-up; restoring it moves the cursor forward
  to SAVE's offset for that graph. Taken only when the warm-ups LOAD skips left nothing held in the region at the end
  of SAVE and no live tensor (a restored graph could otherwise read memory that only a warm-up initialized).

A skip happens only when every rank agrees (the warm-ups run collectives); otherwise LOAD runs them as SAVE did and
logs why. This is not a fallback: the archive is still used. The init summary names what LOAD skipped. The switch
is LOAD-only and not part of the archive identity: an archive written by this version can be loaded with it on or
off without a new SAVE (archives of an earlier integration API version are refused by the identity, so they start
natively).

Measured on GB200 (vLLM 0.34.0) before the memory plan, when lean LOAD could also skip the graph-memory estimate
(SAVE ran it): each against a LOAD of the same archive with the switches off; every LOAD matched SAVE's layout on
every rank, and outputs were 12/12 identical to a native start:

| Model, parallelism | Skipped | Engine init, lean (off) | `capture_model`, lean (off) | ITL c1, lean (off) |
|---|---|---|---|---|
| Qwen3-30B-A3B-FP8, 1 GPU | estimate, 20 of 21 warm-ups | 4.31 s (7.12 s) | 0.76 s (1.99 s) | 3.339 ms (3.355) |
| Qwen3-30B-A3B-FP8, TP4 | estimate, 20 of 21 warm-ups | 4.57 s (8.06 s) | 0.88 s (2.55 s) | 4.071 ms (4.067) |
| GLM-5.3-NVFP4, TP4 + EP | 73 of 75 warm-ups | 39.7 s (56.8 s) | 3.2 s (19.4 s) | 6.95 ms (6.96) |

On GLM-5.3 the estimate ran on that LOAD: it left about 430 MiB of live tensors that later code uses (FlashInfer's
sparse-MLA workspace is most of it). With the memory plan neither SAVE nor LOAD runs it, so that workspace is created
at the first warm-up on both.

**Limits.** The criterion is SAVE's record of what the warm-ups left. It does not see a warm-up that writes into
memory allocated before it (constants, scales or tables filled on the first forward), which is why the switch is opt-in;
a content check (SAVE hashing the live ranges written inside the pass) would close it. Kernels the warm-ups would have
compiled or tuned (for eager prefill above the largest graph) are built on the first request.

## Experimental

The interim patches (`patches.py`, `capture_hook.py`, `support.py`'s source pins) are a time-boxed layer: each is
deleted when vLLM has the hook named in its "Replaced by" (the RFC's vLLM hooks PR, vllm#74759 tracks it), and the
0.34 series is the only one they cover.

The switches in the TOML's `[experimental]` table (`skip_capture_warmup`, `skip_jit_warmup`) skip vLLM's warm-up
passes on SAVE and LOAD alike. They are off by default and must match between SAVE and LOAD (the identity records
them). The profiling switches of earlier revisions (`[experimental] skip_profile_run`,
`skip_cudagraph_memory_profile`, `[lean_load] skip_graph_memory_estimate`) are replaced by the memory plan: a TOML
that sets them still loads, with a warning, and they do nothing.

## Not supported yet

Custom all-reduce restore (not planned: FlashInfer all-reduce is vLLM 0.34's default), DeepEP high-throughput and the
other all-to-all backends, expert-parallel features on vLLM's own interface (no hooks yet), multi-node, pipeline and
context parallelism, elastic EP, DBO, CPU offloading, multimodal encoder graphs, model
states with graphs of their own, speculative decoding, LoRA, torch.compile archives, the extensible KV cache, weights
from vLLM's weight-cache daemon (`--load-format ipc_cache`; on newer vLLM the daemon's `--weight-cache-backend
vmm_ipc` maps them inside Foundry's region, with the vLLM hooks), and vLLM releases outside the 0.34 series until vLLM
has the hooks. Untested: H100 and x86 (every GPU run was on GB200, aarch64).
