# SGLang Memory & Pool Lifecycle

How device memory is laid out and handled from process start through SAVE and LOAD. Why the two sides must agree, and what is made identical, is in [`memory-consistency.md`](memory-consistency.md).

## The invariant

SAVE and LOAD walk the same allocation sequence inside Foundry's VMM allocation region, from `setup_graph_extension` to the end of the last capture scope. Captured kernels carry device addresses fixed at SAVE; LOAD must have a buffer at each of them.

## Foundry TOML (memory-related keys)

```toml
base_addr          = 0x600000000000          # start of the VMM region (default)
region_size        = "512GB"                 # address reservation (default)
workspace_root     = "foundry_archive"       # default: $SGLANG_CACHE_DIR/foundry/archive/<key>
graph_templates    = true                    # SAVE: group same-topology graphs under one template (default)
```

Every key is optional; `mode` comes from `--cuda-graph-persistence` (it replaces a `mode` key in the TOML) and `scratch_space_size` is ignored with an INFO line (`config.py`).

- `base_addr` must not collide with model weights or PyTorch's heap; `0x600000000000` is a safe pick on x86_64.
- `region_size` must exceed `final_alloc_offset`. It reserves address space only (physical memory is mapped per allocation).
- Per-rank artifacts live in `workspace_root/rank_{N}/`; SAVE deletes and recreates the rank directory.

## Sequence

| Step | Where (SGLang call site -> integration) | SAVE | LOAD |
|---|---|---|---|
| 1 | head of `bootstrap.init_parallel_runtime` -> `before_parallel_init` | pins, `setup_graph_extension` | the same, restoring the recorded binaries first; checks `capture_loop_version`; starts the exec-pool prewarm |
| 2 | `KVCacheConfigurator._resolve_memory_pool_config` -> `replay_saved_memory_pool_config` / `record_memory_pool_config` | upstream resolver runs; the resolved `MemoryPoolConfig` and context overrides are written to `warmup_state.json` | `gc.collect()` + `torch.cuda.empty_cache()`; the saved config is returned, no profiling |
| 3 | first runner `capture()` (prefill runner when prefill graphs are on, else decode) -> `capture_scope` | pre-capture bootstraps, `mark_layout_start` | the same bootstraps, `mark_layout_start`, then `preallocate_for_load_mode` |
| 4 | per scope, SGLang's own capture loop | `capture_one` captures and saves each graph | `capture_one` restores each graph where SAVE captured it |
| 5 | end of each decode-type scope | `save_graph_manifest`, `pack_fatbins`, `record_region_layout` | `finish_decode_graph_restore` |

Prefill graphs (full or breakable) use the same step 3-4 with the prefill scope first; speculative decoding adds one decode-type scope per kind (`target_verify`, `draft_decode`, `draft_extend`) in a fixed order.

## VMM region setup

`setup_graph_extension` (`runtime.py`):

- computes the rank workspace `{workspace_root}/rank_{N}`; on SAVE removes and recreates it
- LOAD only: `cge.set_skip_fatbin_processing(True)` and `cge.load_cuda_modules_and_libraries(workspace_dir)` (the binary restore)
- `cge.set_allocation_region(base_addr, region_size)` reserves the VMM range; the cursor starts at `base_addr`
- `foundry.reserve_rng_pool()` allocates the first RNG-pool segment at the same point on both modes ([`../rng.md`](../rng.md))
- `torch._C._cuda_getCurrentBlasHandle()` creates the cuBLAS handle eagerly
- creates the `CUDAGraphExtensionState` singleton

Before it, `before_parallel_init` holds Python's cyclic GC off, sets `torch._dynamo.config.disable`, and makes `ProcessGroup.barrier()` wait on its work.

## Memory-pool config

SAVE runs SGLang's resolver unchanged and writes the resulting `MemoryPoolConfig` (via `dataclasses.asdict`) as `WarmupState.memory_pool_config`, together with the runtime-context overrides the resolver issued (`WarmupState.context_overrides`, e.g. the Mamba/GDN state-pool size). LOAD returns the saved config without profiling and replays the overrides, so pool construction runs the same upstream code with the same sizes. Persisting raw free-memory numbers would re-run the configurator on LOAD with different inputs. `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING` is not supported (it re-sizes the pool from post-capture free memory; `pins.py` rejects it).

The warmup state is written per rank (`rank_{N}/warmup_state.json`) and once at the workspace root; the per-rank file wins on LOAD. `final_alloc_offset` is added after the capture.

## Pre-capture bootstraps and region layout

At the first capture scope (`_begin_graph_layout`), identically placed on both modes:

1. unsupported-state checks (capture state, FlashInfer tactics): a failure is `unsupported at <step>` and a native fallback
2. FlashInfer tactics (host only): SAVE's captures look them up, LOAD installs the archived per-rank file
3. `bootstrap_collective_connections`: one small and one large all-reduce, all-gather and reduce-scatter on every initialized group plus WORLD, so NCCL buffers exist before capture
4. SAVE only: `bootstrap_lazy_runtimes` (DeepGEMM one-time init) inside `allocation_region_suspended()`, which passes allocations through to the driver and empties torch's cache on exit
5. `mark_layout_start`: `gc.collect()`, `torch.cuda.empty_cache()`, re-enable the cyclic GC; SAVE records the cursor as `start_offset`

No model forward runs on either mode before the capture loop.

`record_region_layout` runs after every decode-type scope on SAVE (after `save_graph_manifest` and `pack_fatbins`; the last write is the one LOAD reads). It writes `rank_{N}/region_layout.json` with `start_offset`, the `final_alloc_offset` watermark, `live_ranges` (the `(offset, size)` ranges mapped at that point) and `capture_loop_version`, and mirrors `final_alloc_offset` into `warmup_state.json`.

`preallocate_for_load_mode` (once, at the first scope that restores graphs) calls `cge.preallocate_ranges(live_ranges, final_alloc_offset)`: it maps only the live ranges, so memory SAVE allocated and freed inside the span costs LOAD nothing. The cursor is not advanced; allocations in the span are pointer bumps. A range that was not live at the end of SAVE but that LOAD's replay of the same sequence allocates (e.g. segments `empty_cache` releases between speculative scopes) is mapped on demand and logged as `[HOOK] INFO: mapped N MB on demand ...`. If LOAD cannot back the span, it raises with the advice to lower `--mem-fraction-static` for SAVE and LOAD alike. LOAD's cursor is checked against `start_offset`; a difference is a warning.

## What a run prints

SAVE (`tp2`, Qwen3.5-35B-A3B, 2x H100; rank 0, `[Foundry]` lines only, graph lines elided):

```
[Foundry] SGLang rank=0 (tp_rank=0 pp_rank=0 dp_rank=None replica=0 attention_dp=False) workspace_dir=foundry_archive/rank_0
[Foundry] SGLang graph extension setup completed in 0.005 s (binary restore 0.000 s, region reserve 0.001 s, cuBLAS handle 0.003 s)
[Foundry] SGLang alloc_offset[after_setup_graph_ext]=106954752 (102.00 MB) free=80447 MB
[Foundry] SGLang alloc_offset[before_memory_pool_config]=36846960640 (35140.00 MB) free=45429 MB
[Foundry] Saved SGLang warmup state to foundry_archive/rank_0/warmup_state.json
[Foundry] Saved SGLang warmup state to foundry_archive/warmup_state.json
[Foundry] SGLang alloc_offset[before_collective_bootstrap]=69224890368 (66018.00 MB) free=14829 MB
[Foundry] SGLang collective connections bootstrapped in 0.208s: tp:0(ws=2) + WORLD(ws=2)
[Foundry] SGLang alloc_offset[after_collective_bootstrap]=69677875200 (66450.00 MB) free=13307 MB
[Foundry] SGLang lazy runtimes bootstrapped in 0.000s
[Foundry] SGLang alloc_offset[after_lazy_runtimes]=69677875200 (66450.00 MB) free=13347 MB
[Foundry] SGLang layout start offset=69677875200
[Foundry] Saved SGLang CUDA graph graph_0_FULL_t256_r256_UX_pcN.json key=ShapeKey(size=256, variant_label=None, attention_variant=None, logits_variant=None)
...
[Foundry] SGLang alloc_offset[save_after_target_decode_capture]=70120374272 (66872.00 MB) free=12921 MB
[Foundry] SAVE packed the recorded binaries in 98.3 ms
[Foundry] SGLang region layout: 548 live ranges (65522 MB) in the region, 422 MB of them above the layout start; span to the watermark 422 MB
[Foundry] SGLang final_alloc_offset=70120374272
[Foundry] init summary: cuda-graph persistence save, 256 graphs saved (foundry_archive/rank_0)
```

LOAD of the same archive:

```
[Foundry] SGLang graph extension setup completed in 0.217 s (binary restore 0.212 s, region reserve 0.001 s, cuBLAS handle 0.003 s)
[Foundry] SGLang alloc_offset[after_setup_graph_ext]=106954752 (102.00 MB) free=80447 MB
[Foundry] SGLang alloc_offset[before_memory_pool_config]=36846960640 (35140.00 MB) free=44489 MB
[Foundry] SGLang reused saved memory pool config (1 context overrides replayed)
[Foundry] SGLang alloc_offset[before_collective_bootstrap]=69224890368 (66018.00 MB) free=13889 MB
[Foundry] SGLang collective connections bootstrapped in 0.132s: tp:0(ws=2) + WORLD(ws=2)
[Foundry] SGLang alloc_offset[after_collective_bootstrap]=69677875200 (66450.00 MB) free=12369 MB
[Foundry] SGLang alloc_offset[before_preallocate]=69677875200 (66450.00 MB) free=12409 MB
[Foundry] LOAD memory restore: 13 live ranges (422 MB) mapped in 0.6 ms
[Foundry] SGLang alloc_offset[after_preallocate]=69677875200 (66450.00 MB) free=11987 MB
[Foundry] SGLang alloc_offset[before_target_decode_restore]=69677875200 (66450.00 MB) free=11987 MB
[Foundry] Loaded 256 SGLang graphs in 1.190s (builds 1.182s, handover 0.008s)
[Foundry] SGLang decode capture loop on LOAD: 1.606s (256 shapes, restore 1.190s, per-shape prep 0.860s)
[Foundry] SGLang alloc_offset[after_load_target_decode_graphs]=70120374272 (66872.00 MB) free=11765 MB
[Foundry] SGLang alloc_offset[after_load_all_graphs]=70120374272 (66872.00 MB) free=11765 MB
[Foundry] init summary: cuda-graph persistence load, 256 graphs restored (foundry_archive/rank_0)
```

LOAD ends at the offset SAVE ended at (`after_load_all_graphs` = `final_alloc_offset`). `free=` is device memory in MB; LOAD ends with less free memory than SAVE at identical offsets (resident kernel images, reserved ranges).

With breakable prefill graphs and MTP speculative decoding, the prefill scope runs first and each decode-type kind adds its own pair of checkpoints. SAVE:

```
[Foundry] SGLang alloc_offset[save_before_prefill_capture]=71559020544 (68244.00 MB) free=12565 MB
[Foundry] Saved SGLang breakable prefill graph t=1024 pc=0: 41 segments (0 empty), 40 breaks, 161 tensors
...
[Foundry] SGLang alloc_offset[save_after_prefill_capture]=71926022144 (68594.00 MB) free=12213 MB
[Foundry] SGLang alloc_offset[save_after_target_verify_capture]=72393687040 (69040.00 MB) free=11765 MB
[Foundry] SGLang final_alloc_offset=72393687040
[Foundry] SGLang alloc_offset[save_before_prefill_capture]=72481767424 (69124.00 MB) free=11767 MB
[Foundry] SGLang alloc_offset[save_after_prefill_capture]=72485961728 (69128.00 MB) free=11763 MB
[Foundry] SGLang alloc_offset[save_after_draft_decode_capture]=72926363648 (69548.00 MB) free=11343 MB
[Foundry] SGLang alloc_offset[save_after_draft_extend_capture]=73140273152 (69752.00 MB) free=11139 MB
[Foundry] SGLang final_alloc_offset=73140273152
```

LOAD (checkpoints after `after_preallocate`):

```
[Foundry] LOAD memory restore: 44 live ranges (1422 MB) mapped in 1.1 ms
[Foundry] SGLang alloc_offset[before_prefill_restore]=71559020544 (68244.00 MB) free=10871 MB
[Foundry] SGLang alloc_offset[after_prefill_restore]=71926022144 (68594.00 MB) free=10807 MB
[Foundry] SGLang alloc_offset[before_target_verify_restore]=72135737344 (68794.00 MB) free=10807 MB
[Foundry] SGLang alloc_offset[after_load_target_verify_graphs]=72393687040 (69040.00 MB) free=10759 MB
[Foundry] SGLang alloc_offset[before_prefill_restore]=72481767424 (69124.00 MB) free=10675 MB
[Foundry] SGLang alloc_offset[after_prefill_restore]=72485961728 (69128.00 MB) free=10673 MB
[Foundry] SGLang alloc_offset[before_draft_decode_restore]=72926363648 (69548.00 MB) free=10673 MB
[Foundry] SGLang alloc_offset[after_load_draft_decode_graphs]=72926363648 (69548.00 MB) free=10651 MB
[Foundry] SGLang alloc_offset[before_draft_extend_restore]=73138176000 (69750.00 MB) free=10651 MB
[Foundry] SGLang alloc_offset[after_load_draft_extend_graphs]=73140273152 (69752.00 MB) free=10629 MB
[Foundry] SGLang alloc_offset[after_load_all_graphs]=73140273152 (69752.00 MB) free=10629 MB
```

Checkpoints at the end of each SAVE scope (`save_after_prefill_capture`, `save_after_<kind>_capture`) equal LOAD's `after_prefill_restore` and `after_load_<kind>_graphs`. `before_<kind>_restore` can be ahead of the previous `after_*` by the scope's eager allocations, which SAVE also made. With `--enable-unified-memory` (the unified-memory run) the same checkpoint names appear.
