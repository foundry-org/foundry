# SGLang Call Sites

What Foundry does at each of SGLang's call sites. SGLang calls `sglang.srt.utils.foundry_adapter`, which calls
`foundry.integration.sglang.api` (`INTEGRATION_API_VERSION`, currently (2, 6)); the functions in `api.py` forward to
`hooks.py`. Nothing in SGLang is patched. The server-args pins (decode `full`; prefill `full`, `breakable` or
`disabled`; profiling off; FlashInfer autotune off unless the adapter asks for API 2.5) run in SGLang's resolution steps
`handle_cuda_graph_persistence` and `validate_cuda_graph_persistence` (`api.pin_server_args`,
`api.validate_resolved_server_args`; see `pins.py` and [`overview.md`](overview.md#what-foundry-pins-and-why)).
`breakable` is accepted only when the SGLang adapter has `capture_one_breakable`
(`pins.sglang_calls_breakable_capture`).

An unsupported configuration is raised as `api.Unsupported` at a detection point, the adapter calls
`api.deactivate`, and SGLang continues natively; see [`overview.md`](overview.md#unsupported-configurations-native-fallback).
The detection points are the resolution steps, a LOAD of an archive SAVE marked invalid (`archive`), the first
capture scope (`capture state`, `flashinfer tactics`) and every SAVE capture (`capture`). A LOAD that already
started restoring graphs has no fallback; a failure there is an error.

## Call sites, in process order

| # | SGLang call site | SAVE | LOAD |
|---|---|---|---|
| 1 | `sglang.srt.distributed.bootstrap.init_parallel_runtime`, head (`api.before_parallel_init`) | resolve the default archive directory; pin dynamo off in-process, wait on barrier works, hold the cyclic GC (until the layout start); `set_device(gpu_id)`, start the Triton cache-key prewarm thread; `setup_graph_extension` reserves the rank's VMM region and the first segment of Foundry's RNG pool (`reserve_rng_pool`) before any process group exists | first, an archive with an `invalid.json` falls back; then the same, plus the binary restore (`load_cuda_modules_and_libraries`, inside `setup_graph_extension`), the capture-loop-version check (before the weights load) and the graph-exec memory prewarm thread (`start_exec_pool_prewarm`) |
| 2 | `KVCacheConfigurator._resolve_memory_pool_config`: head `api.replay_saved_memory_pool_config`, end `api.record_memory_pool_config` | head remembers the context-override log position and returns None, so upstream profiles; the end call writes `warmup_state.json` (pool config plus the context overrides the resolver issued, e.g. the Mamba/GDN state-pool size) | head skips profiling: `gc.collect()` + `empty_cache()` (mirrors SAVE's allocator side effects), returns the saved `MemoryPoolConfig`, replays the overrides |
| 3 | `FullCudaGraphBackend.capture_one` (`api.capture_one`) | capture into a `foundry.CUDAGraph` on SGLang's stream and pool, no warm-up forward, then `save_graph`. A capture that created a dispatcher or logits-processor attribute, an attention or logits graph variant, a capture or save Foundry refuses (`foundry.CaptureUnsupported`) or a FlashInfer tactic missing at a decode-type shape: the graph is discarded, the attributes reset, `Unsupported("capture")` is raised on every rank and SGLang captures natively from this shape on | hand back the next archived graph of this scope (`restore_next_decode_graph` / `restore_next_prefill_graph`; the order is checked against the archive); its allocator events replay here (`finish_one_graph_load`); `forward_fn` is not run. Returns `(graph, output)`, which SGLang's backend stores |
| 3a | `BreakableCudaGraphBackend.capture_one` (`api.capture_one_breakable`, 2.6) | run SGLang's capture body once, no warm-up forward, each segment captured into a `foundry.CUDAGraph`; the non-empty segments are archived in capture order (`graph_<i>_BCG<scope>_t<tokens>_s<segment>_UX_pc<chunks>.json`) and each break as data in `breakable_graphs.json` (`breakable_graphs_<scope>.json` for a later scope): the function by module and qualified name, its arguments as tensors, model submodules by name, enums and scalars. A break Foundry cannot archive falls back like created state (step `capture`) | per shape: the next archived shape of this scope (order checked), its segments restored (`finish_one_graph_load`), the breaks rebuilt as `functools.partial` over views at the archived addresses; the capture body is not run |
| 3b | `DecodeCudaGraphRunner.capture` and its subclasses (EAGLE / EAGLE3 target-verify, draft-decode and draft-extend runners), as `api.capture_scope("decode", kind=...)` | first scope of the process: pre-capture bootstraps and layout start; SGLang's own capture loop with 3 per shape; after every scope: decode record, manifest, `pack_fatbins`, `record_region_layout` (with `capture_loop_version`) | first scope: the same bootstraps; `preallocate_for_load_mode` (once); `init_nvshmem_for_loaded_modules`; `start_decode_graph_restore(kind)` (one `start_graph_builds` per scope); SGLang's capture loop with 3 swapping each capture for the archived graph; `finish_decode_graph_restore` (count check). The scope kinds must match SAVE's, in order (`target_decode`; with EAGLE: `target_verify`, `draft_decode`, `draft_extend`) |
| 3c | `PrefillCudaGraphRunner.capture`, as `api.capture_scope("prefill", req_slots=...)` | full or breakable backend (3 / 3a); the first scope's bootstraps if it runs first; writes the prefill record after the loop | the same for the prefill graphs: `start_prefill_graph_restore` (or the breakable restore), SGLang's loop with 3 / 3a swapping each capture (order and shape checked), `finish_prefill_graph_restore` |
| 4 | `Engine._launch_scheduler_processes`, around each scheduler and DP-controller `Process.start()` (`api.configure_subprocess`) | check the resolved graph config, re-assert the environment pins, set the child's preload environment (hook library, DeepEP's NVSHMEM host library, optional udev shim) for the spawn only; after a fallback in resolution it only passes `FOUNDRY_SGLANG_UNSUPPORTED`, so the children fall back at activation | same |
| 5 | `run_scheduler_process`, after `Scheduler(...)` (`api.log_init_summary`) | one line: graphs saved | one line: graphs restored |

`BaseRunner._prepare_capture_state` (SGLang's warm-up, before the first capture scope) is not a Foundry call site;
see below. No call site replaces an upstream loop on either mode.

**Single substitution point.** SAVE and LOAD both run SGLang's own `capture()` loop. Only
`FullCudaGraphBackend.capture_one` (and its breakable counterpart) differs: SAVE captures and saves, LOAD restores.
Each shape's eager work (`capture_prepare`, attention metadata such as FlashInfer's per-batch-size wrappers,
`deepep_adapter.capture()`) therefore allocates at the same point and in the same order in both modes, and every
graph's allocator events replay right where SAVE captured it. Neither mode runs an eager warm-up forward of its own.

**Device binding (DP/TP/EP).** `set_allocation_region` binds the region to the device current at call time. Call
site 1 runs before SGLang's bring-up sets the device, so it calls `set_device(gpu_id)` first; otherwise rank > 0
would reserve on `cuda:0` and fault later with an asynchronous illegal memory access.

**LOAD starts every graph build of a scope in one call.** `start_decode_graph_restore` calls
`start_graph_builds(all_paths)` once per scope before the loop: the manifest's template / on-demand linking needs all
graphs of a partition in one build. The builds are finished one per shape inside the loop (`finish_one_graph_load`,
from call site 3). `finish_decode_graph_restore` checks the count and logs, from a real 2xH100 LOAD
(Qwen3.5-35B-A3B, TP2):

```
[Foundry] Loaded 256 SGLang graphs in 1.190s (builds 1.182s, handover 0.008s)
[Foundry] SGLang decode capture loop on LOAD: 1.606s (256 shapes, restore 1.190s, per-shape prep 0.860s)
[Foundry] init summary: cuda-graph persistence load, 256 graphs restored (foundry_archive/rank_0)
```

The first line is Foundry's restore work only; the second is the capture-loop wall (the prefill runner logs the same
pair). See [`save-load-workflow.md`](save-load-workflow.md).

**Capture-loop version.** SAVE writes `capture_loop_version = 2` (`runtime.CAPTURE_LOOP_VERSION`) into each rank's
`region_layout.json`. LOAD checks it at setup (`check_capture_loop_version`, right after `setup_graph_extension`,
before the weights load) and refuses an archive that lacks it or has another value.

**Allocation-offset log lines.** `[Foundry] SGLang alloc_offset[<point>]=...` marks each step on both modes; the
offsets must agree between SAVE and LOAD:

| point | mode |
|---|---|
| `after_setup_graph_ext`, `before_memory_pool_config`, `before_collective_bootstrap`, `after_collective_bootstrap` | both |
| `after_lazy_runtimes` | SAVE |
| `before_preallocate`, `after_preallocate` | LOAD |
| `save_before_prefill_capture`, `save_after_prefill_capture` | SAVE, prefill graphs on |
| `before_prefill_restore`, `after_prefill_restore` | LOAD, prefill graphs on |
| `save_after_<kind>_capture` | SAVE, after each decode-type scope |
| `before_<kind>_restore`, `after_load_<kind>_graphs` | LOAD, per scope |
| `after_load_all_graphs` | LOAD, after the last decode scope; equals SAVE's `final_alloc_offset` |

`<kind>` is `target_decode` without speculative decoding.

## Before the first capture

Everything below runs once per process at the first runner capture scope (`_begin_graph_layout`), the prefill
runner's when prefill graphs are on, the decode runner's otherwise, at the same sequence point on SAVE and LOAD.
No model forward runs. Both attention layouts work with EP: DP attention, and TP attention (or attention-TP inside
DP groups) with its all-reduce through torch symmetric memory.

1. **SGLang's pre-capture state** (built by SGLang, checked by Foundry). In `BaseRunner._prepare_capture_state`,
   before the first scope and on both modes, SGLang builds the state its first forward would otherwise create
   lazily: every MoE dispatcher's buffer (DeepEP, DeepEP v2, Mooncake; `prebuild_dispatchers`), the standard
   dispatcher's expert mapping (EP > 1, `--moe-a2a-backend none`) and the logits all-gather's symmetric-memory state
   (`prebuild_logits_gatherers`). It logs `Prebuilt capture state: 1 MoE dispatchers, 0 logits gatherers.`. At the
   first scope `capture_state_unsupported` checks that every dispatcher implements `prebuild`
   (`BaseDispatcher.implements_prebuild`) and none is still pending; otherwise `Unsupported` at `capture state`
   (agreed over the world group), before any other bootstrap.
2. **FlashInfer tactics** (`flashinfer_tactics_unsupported`, `bootstrap_flashinfer_tactics`; host-only). SAVE captures
   from the tactics in SGLang's cache (per-rank file or managed store) and never tunes; missing tactics are
   `Unsupported` at `flashinfer tactics`. LOAD's restored graphs carry SAVE's kernels; its eager kernels read the same
   cache (a per-rank file is installed for them). No tactics are stored in the archive.
3. **NCCL communicator bootstrap** (`bootstrap_collective_connections`, both modes). NCCL connects a communicator on
   its first collective, which a capturing stream rejects. Foundry issues a small and a large all-reduce,
   all-gather and reduce-scatter on each initialized group (TP, attention-TP, MoE EP / TP / DP, plus WORLD) through
   SGLang's coordinators. Log: `[Foundry] SGLang collective connections bootstrapped in 0.132s: tp:0(ws=2) + WORLD(ws=2)`.
4. **DeepGEMM runtime init** (`bootstrap_lazy_runtimes`, SAVE only, allocation region suspended around it).
   DeepGEMM's one-time init calls `cudaFree(nullptr)`, which stream capture rejects, so SAVE runs it directly.
   Everything else the model does lazily (per-shape DeepGEMM JIT, `cuLibraryLoadFromFile`) happens inside the captured
   forward and is recorded like any other capture-time event. `torch.compile` is pinned off (`TORCHDYNAMO_DISABLE=1`).
5. **Layout start** (`rt.mark_layout_start`): the cyclic GC hold ends and SAVE logs
   `[Foundry] SGLang layout start offset=<n>`; LOAD's `preallocate_for_load_mode` maps and replays from this point.

On LOAD, `start_decode_graph_restore` calls `init_nvshmem_for_loaded_modules` before the graph builds: SGLang's
warm-up has created the DeepEP buffer by then, and the graphs may reference NVSHMEM symbols (a no-op without
NVSHMEM modules).

**Shared-read marker.** Restored graphs never run `run_once`, so `runner.in_graph_metadata_prep_done` stays `None` and
SGLang's `_resolve_shared_read_ends` falls back to `POST_REPLAY`; see
[`known-issues.md`](known-issues.md#event-record-nodes).

See [`../../recipe/sglang/README.md`](../../recipe/sglang/README.md) for the EP serve config and kernel-stack notes.
