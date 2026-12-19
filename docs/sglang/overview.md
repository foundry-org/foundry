# SGLang Integration Overview

Foundry persists SGLang's CUDA graphs (decode, speculative-decoding verify / draft, and optionally prefill) on SAVE and restores them on LOAD. LOAD skips graph capture and the per-batch-size attention-metadata setup, and runs no forward.

## Activation and interface

SGLang declares Foundry as an optional dependency (`pip install "sglang[foundry]"`) and carries the adapter itself (`sglang/srt/utils/foundry_adapter.py`). Nothing patches SGLang and no fork is needed.

- `--cuda-graph-persistence {save,load}` switches it on. Without it every Foundry call site is a no-op and Foundry is not imported.
- `--cuda-graph-persistence-config <toml>` names the Foundry TOML (optional). The flag's mode replaces a `mode` key in the TOML.
- The adapter imports `foundry.integration.sglang.api` and checks `INTEGRATION_API_VERSION` (currently `(2, 6)`): same major, at least the minor the adapter asks for (`FOUNDRY_INTEGRATION_API_MIN_MINOR`). A missing Foundry or a mismatch stops SGLang at startup with an install hint.
- Every call passes plain values (model, flags, pool config, shape key), never a runner or backend object.

### Call sites, in process order

| SGLang site | Foundry call (`api.py`) | Process |
|---|---|---|
| `handle_cuda_graph_persistence` (`arg_groups/cuda_graph_hook.py`) | `activate`, `pin_server_args` | launcher |
| `validate_cuda_graph_persistence` (same file, after `handle_other_validations`) | `validate_resolved_server_args` | launcher |
| `Engine` launch (`entrypoints/engine.py`), before the spawns | `activate` | launcher |
| scheduler and DP-controller spawn (`entrypoints/engine.py`) | `configure_subprocess` (context manager around `Process.start()`) | launcher |
| `run_scheduler_process` (`managers/scheduler.py`) | `activate` | scheduler |
| `bootstrap.init_parallel_runtime` (`distributed/bootstrap.py`), head | `before_parallel_init` | scheduler |
| `KVCacheConfigurator._resolve_memory_pool_config` (`mem_cache/kv_cache_configurator.py`) | `replay_saved_memory_pool_config` (head), `record_memory_pool_config` (end) | scheduler |
| `BaseRunner._prepare_capture_state` (`model_executor/model_runner_components/capture_state.py`) | none: SGLang prebuilds the MoE dispatchers and logits gatherers; Foundry checks them at the first `capture_scope` | scheduler |
| `DecodeCudaGraphRunner.capture`, `PrefillCudaGraphRunner.capture` | `capture_scope` (context manager around the capture loop) | scheduler |
| `FullCudaGraphBackend.capture_one` | `capture_one` (replaces the body) | scheduler |
| `BreakableCudaGraphBackend.capture_one` | `capture_one_breakable` (API 2.6; replaces warm-up and capture) | scheduler |
| `run_scheduler_process`, after `Scheduler` is built | `log_init_summary` | scheduler |

`activate` loads the TOML, applies the environment pins that do not depend on the resolved args, and is idempotent. `configure_subprocess` gives the child `LD_PRELOAD` (Foundry's CUDA hook, DeepEP's NVSHMEM host library, the optional udev-wait shim) and `FOUNDRY_MODE`; the launcher's own environment is restored on exit. `capture_scope` takes `phase` (`"decode"` or `"prefill"`), `model`, `req_slots` (prefill), `kind` (decode-type scope: `target_decode`, or `<role>_<mode>` such as `target_verify`, `draft_decode`, `draft_extend`) and `flashinfer_tactics` (where SGLang keeps its tuned FlashInfer tactics). A process runs at most one decode-type scope per kind, and LOAD must run the kinds SAVE ran, in the same order.

SAVE and LOAD both run SGLang's own capture loop; Foundry substitutes only the capture of each shape (`capture_one`). SAVE runs no eager warm-up forward of its own. LOAD restores each shape's archived graph and runs no forward.

## Process flow

SAVE:

1. `before_parallel_init` binds the rank's CUDA device, then `setup_graph_extension` reserves the VMM region at `base_addr` and creates the rank workspace.
2. Weights and the KV pool allocate inside the region. `record_memory_pool_config` writes the resolved `MemoryPoolConfig` and the context overrides the resolver issued into `warmup_state.json`.
3. At the first capture scope the pre-capture bootstraps run (FlashInfer tactics lookup, NCCL communicator connections, DeepGEMM runtime init with the region suspended) and the deterministic layout starts.
4. `capture_one` captures each shape into a foundry graph and archives it. At the end of each decode-type scope Foundry writes the graph manifest, packs the kernel binaries and writes `region_layout.json` with `final_alloc_offset` and `capture_loop_version`.

LOAD:

1. `before_parallel_init` restores the recorded kernel binaries, reserves the region, refuses an archive whose `capture_loop_version` differs from the code's, and starts the graph-exec memory prewarm thread.
2. `replay_saved_memory_pool_config` returns the saved `MemoryPoolConfig` (and replays the context overrides), so SGLang skips memory profiling and allocates the same pools at the same offsets.
3. At the first capture scope the same bootstraps and layout start run; `preallocate_for_load_mode` maps the recorded live ranges. Graph builds start in the background, and `capture_one` hands SGLang the next archived graph for each shape.

Per-rank device binding: SGLang sets the CUDA device inside the distributed bring-up, after Foundry's call. `before_parallel_init` therefore calls `set_device(gpu_id)` before reserving the region; otherwise rank > 0 reserves on `cuda:0`. Pick GPUs with `CUDA_VISIBLE_DEVICES`.

## Parallelism and models

The recipe has serve scripts for single GPU, data parallel (`serve_qwen3-1.7b_dp.sh`), tensor parallel (`serve_qwen3-1.7b_tp.sh`, torch symmetric-memory all-reduce), expert parallel with DP attention + DeepEP low-latency (`serve_qwen3-30ba3b_ep.sh`), EP with TP attention (`serve_qwen3-30ba3b_ep_tpattn.sh`), DeepEP v2, EAGLE3, and the Qwen3.5 / Qwen3-235B / DeepSeek-V4-Flash / GLM-5.3 topologies. See [`recipe/sglang/README.md`](../../recipe/sglang/README.md) for the commands and [`validated-configs.md`](validated-configs.md) for what was validated.

Expert parallel: the EP script sets `--attn-dp-size <ep_size> --moe-a2a-backend deepep --deepep-mode low_latency --moe-runner-backend deep_gemm --attention-backend fa3` and `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256`; keep the cap identical on SAVE and LOAD. The DeepEP buffers, expert mappings and the logits all-gather state are built by SGLang's warm-up before capture; Foundry only checks that they exist (`graph_ops.capture_state_unsupported`). The one SAVE-side bootstrap is DeepGEMM's one-time runtime init, which capture rejects (`bootstrap_lazy_runtimes`).

## What Foundry pins and why

A restored graph replays only what was recorded inside the capture region. A buffer registration, IPC handle exchange or pool carve-out made outside it (when `graph_capture()` exits, at first use inside the forward, by a second graph or allocator) does not exist in the LOAD process, so the restored kernels read addresses nobody set up. Every such feature that a flag or environment variable can switch off is pinned by Foundry (`pins.py`):

- each pin prints one `[Foundry] pin: <name>=<value> (<state>): <reason>` line, where the state is `sglang default`, `as given`, `overrides sglang default X`, `was unset` or `already set`;
- an explicit contrary value (a flag on the command line, a variable in the launcher's environment) is unsupported, with that pin's reason: the engine falls back natively, so a pin never overrides a user's choice silently;
- a later SGLang resolution step that turns a strict pin back is unsupported too, naming the step.

Flags are pinned in `pin_server_args` and re-checked in `validate_resolved_server_args`. Environment variables are set in `activate` (before any process is spawned) and re-asserted in `validate_resolved_server_args`, at the top of every scheduler and at each spawn. `NCCL_CUMEM_ENABLE` is pinned once `--moe-a2a-backend` is resolved.

| Pinned | Value | Why | Unsupported when |
|---|---|---|---|
| `--disable-custom-all-reduce` | on | custom all-reduce (v1 and v2) registers the graphs' buffers over CUDA IPC when `graph_capture()` exits | never (the contrary value is SGLang's default) |
| `--enable-torch-symm-mem` | on | the in-graph all-reduce uses torch symmetric memory, a cuMem buffer Foundry places at the same address on SAVE and LOAD; if SGLang turns it off the all-reduce is NCCL, which replays | never |
| `--enable-symm-mem` | off | NCCL symmetric-memory windows are registered at first use inside the forward | set on the command line |
| `--enable-nccl-nvls` | off | NVLS multicast buffers are registered at first use inside the forward | set on the command line |
| `--enable-mscclpp` | off | MSCCL++ registers its buffers at first use inside the forward | set on the command line |
| `--enable-two-batch-overlap` | off | not validated with Foundry | set on the command line |
| `--enable-memory-saver` | off | torch_memory_saver owns the pools outside Foundry's region | set on the command line |
| `--dsv4-attn-backend` | `auto` or `flashmla` | the `trtllm` variant asserts at its first call, inside the capture | `trtllm` |
| `NCCL_GRAPH_REGISTER`, `NCCL_LOCAL_REGISTER` | `0` | NCCL registers the buffers of graph-captured collectives on the host at capture time; a restored graph replays without the registration | anything but 0 |
| `NCCL_CUMEM_ENABLE` | `0`, left to SGLang with `--moe-a2a-backend deepep_v2` (its NCCL windows need cuMem) | NCCL's cuMem buffers are mapped with driver flags Foundry's VMM region does not carry | anything but 0 (not with `deepep_v2`) |
| `NCCL_NVLS_ENABLE` | `0` | NVLS multicast buffers: same mapping and registration problem | anything but 0 |
| `NVSHMEM_DISABLE_NCCL` | `1` | NVSHMEM's per-team NCCL communicators cost ~2.4 s in the DeepEP bootstrap and are unused by the low-latency kernels | set to 0 |
| `SGLANG_JIT_DEEPGEMM_PRECOMPILE` | `0` | the precompile sweep runs inside the first capture (device synchronization, scratch only SAVE allocates) | set to true |
| `SGLANG_MEMORY_SAVER_CUDA_GRAPH` | `0` | the memory-saver graph context owns the graph memory outside the region | set to true |
| `SGLANG_ENABLE_METADATA_GLUE_GRAPH` | `0` | the attention-metadata prep is captured into a second graph Foundry does not save | set to true |
| `SGLANG_ENABLE_GRAPH_POOL_PRECARVE` | `0` | only upstream `capture_one` runs the precarve; Foundry's replaces it, so the pool would not match a native run's layout | set to true |
| `SGLANG_ENABLE_GRAPH_POOL_BORROW` | `0` | eager allocations would borrow graph-pool extents the restored graphs reference | set to true |
| `SGLANG_ENABLE_DCP_PUSH_COMBINE` | `0` | the DCP push-combine path registers a CustomAllReduceV2 workspace over CUDA IPC outside the region | set to true |
| `TORCHDYNAMO_DISABLE` | `1` | SAVE runs each shape's first forward inside the capture, and torch >= 2.14 dynamo refuses to compile while a stream is capturing | anything but 1 |

The same step declares the graph config: decode backend `full`; prefill backend `full`, `breakable` or `disabled` (default `disabled`; `breakable` only when SGLang's breakable backend calls Foundry, `capture_one_breakable`); profiling off. On an SGLang that requires API < 2.5 it also pins `disable_flashinfer_autotune=True`; an SGLang that requires 2.5 runs no tuning pass under persistence and keeps autotune on.

FlashInfer tactics are not stored in the archive. SAVE captures with the tactics a plain start of the same configuration stored in SGLang's cache (its per-rank autotune file or FlashInfer's managed store) and falls back natively when they are missing; LOAD installs the per-rank file for its eager kernels. A restored graph carries the tactic it was captured with (`graph_ops.bootstrap_flashinfer_tactics`).

## Supported and unsupported

Supported: decode graphs (`full` backend); speculative decoding with EAGLE, EAGLE3 and NEXTN (target-verify, draft-decode and draft-extend graph sets) and the verify-only DFLASH, NGRAM and DSPARK; full and breakable prefill graphs; unified memory (`--enable-unified-memory`); TP, DP, EP (DeepEP low-latency, DeepEP v2), DP attention; hybrid Mamba / GDN models. Pipeline parallelism is allowed in the code but has not been run on a GPU (`pins.reject_unsupported_features`).

Unsupported (`pins.reject_unsupported_features`, `pins._graph_field_conflicts`): speculative algorithms other than the ones above, adaptive speculative decoding, multi-layer EAGLE, LoRA, PD multiplexing, elastic-EP recapture, non-`full` decode backends, CUDA-graph profiling, `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING`, graph variants (attention variants, sharded-verify logits variants). `--disable-cuda-graph` / `--disable-decode-cuda-graph` leave nothing to persist: Foundry stays inactive and logs it at INFO. DSPARK needs `SGLANG_DSPARK_USE_GREEDY_DRAFT=1` or `SGLANG_DSPARK_FOLDED_PROPOSAL=0` (its sampling draft allocates inside the first capture).

Stored FlashInfer tactics (integration API 2.5, [sgl-project/sglang#54255](https://github.com/sgl-project/sglang/pull/54255)) and breakable prefill graphs (API 2.6, [sgl-project/sglang#54256](https://github.com/sgl-project/sglang/pull/54256)) are in SGLang `main` and in no release yet; with an SGLang without them, FlashInfer autotune is pinned off and a breakable prefill request falls back natively. Unified memory needs an SGLang that carries [sgl-project/sglang#54257](https://github.com/sgl-project/sglang/pull/54257); other versions reject `--enable-unified-memory` under persistence.

Requirements a flag cannot express (see [`recipe/sglang/README.md`](../../recipe/sglang/README.md)): dense no-padding decode capture with an explicit batch-size list, DeepEP low-latency on EP rows, warm JIT caches before SAVE, and identical flags and environment on SAVE and LOAD.

## Unsupported configurations: native fallback

Outside what Foundry supports the engine still runs. Foundry raises `api.Unsupported(step, reason)`; the adapter logs

```
[Foundry] unsupported at <step>: <reason>; cuda-graph persistence disabled, continuing natively
```

calls `api.deactivate`, and from then on every call is a no-op (normal graph capture). Detection points, all before LOAD restores a graph:

- `server args`, `environment`: the resolution steps above (pins already declared by then stay);
- `archive`: LOAD of an archive whose SAVE fell back (`before_parallel_init`);
- `capture state`: the first capture scope, for a dispatcher without `prebuild()` or with state still pending;
- `flashinfer tactics`: SAVE, no stored tactics for the runner;
- `capture`: each SAVE capture, when it created an attribute of a dispatcher or logits processor, is a graph variant, is a breakable-prefill break Foundry cannot archive, or Foundry refuses with `foundry.CaptureUnsupported` (RNG it cannot persist, see [`../rng.md`](../rng.md)). The shape's graph is discarded and the rest are captured natively.

Scope and capture decisions are voted over the world group's CPU group, so all ranks fall back together. A SAVE that falls back writes `invalid.json` into its rank workspace and the workspace root; a LOAD of it falls back at `archive`. After LOAD starts restoring graphs, every Foundry failure is an error.

## Integration package

`python/foundry/integration/sglang/`:

| File | Content |
|---|---|
| `api.py` | the versioned interface SGLang's adapter calls (`INTEGRATION_API_VERSION`, `Unsupported`, the functions in the table above) |
| `hooks.py` | the call-site functions behind `api.py`: process order, memory-pool config record / replay, capture scopes, fallback |
| `pins.py` | server-args and environment pins and rejects (`FIELD_PINS`, `ENV_PINS`, `reject_unsupported_features`) |
| `graph_ops.py` | decode / prefill graph save and restore, archive file names, pre-capture bootstraps, FlashInfer tactics |
| `breakable_ops.py` | save / restore of breakable prefill graphs (segments plus eager breaks) |
| `runtime.py` | VMM region setup, warmup state, region layout, `capture_loop_version`, archive-invalid marker |
| `config.py` | TOML config, default archive location and key |
| `preflight.py` | pre-launch check: `python -P -m foundry.integration.sglang.preflight --toml <toml> --save\|--load` |
| `archive_check.py` | opt-in (`FOUNDRY_SGLANG_CHECK_ARCHIVE=1`) report of graph pointers LOAD will not have |
| `nvtx.py` | NVTX ranges |

## Doc set

- [`hooks.md`](hooks.md): every SGLang call site and what Foundry does there on SAVE / LOAD
- [`memory-lifecycle.md`](memory-lifecycle.md): VMM region setup and the SAVE / LOAD allocation sequence
- [`memory-consistency.md`](memory-consistency.md): what is made identical between SAVE and LOAD, and how to check a run
- [`graph-state-checklist.md`](graph-state-checklist.md): what a restored graph depends on and who covers it
- [`known-issues.md`](known-issues.md): constraints that still apply
- [`save-load-workflow.md`](save-load-workflow.md): commands, archive layout, expected logs
- [`validated-configs.md`](validated-configs.md): models and configurations validated, with timings
- [`../exec-update-penalty.md`](../exec-update-penalty.md): restored-graph replay performance
