# SGLang Memory Consistency

LOAD must produce the same output as SAVE. The captured graphs read device addresses fixed at SAVE; the VMM cursor can match at every checkpoint and a buffer at a recorded address can still be a different one, in which case the model emits garbage with no Foundry-side error. This page lists what the integration makes identical between the two modes and how to check it. The sequence itself is in [`memory-lifecycle.md`](memory-lifecycle.md).

## What is and is not validated

- Each saved graph records the cursor (`start_base_addr`) at which its allocator events begin. On LOAD, replaying a graph's events moves the cursor forward to that value; if LOAD's cursor is already past it, the restore raises a `RuntimeError` ("LOAD's region cursor ... is past SAVE's start ... for this graph", with both offsets and the difference in MB) before mapping anything of that graph. This catches LOAD having allocated more than SAVE before that graph, up to the first divergence.
- Kernel argument addresses (for example a FlashInfer wrapper's `_int_workspace_buffer.data_ptr()`) are not validated. They point at whatever offset SAVE recorded: if a different buffer lands there on LOAD the kernel reads it, and if nothing lands there it reads the preallocated zero-filled memory.

## What is made identical

Each item below is a place where an allocation, or the state of torch's caching allocator, would otherwise differ between SAVE and LOAD.

1. **One capture loop, one substituted call.** SAVE and LOAD both run SGLang's own capture loop for every scope (kernel warmup, dummy batch, attention metadata including FlashInfer's per-batch-size wrappers and workspaces, the capture session's pool). Only the capture is replaced (`hooks.capture_one`): SAVE captures and saves, LOAD restores the archived graph and replays its allocator events at the point SAVE captured it, between the same per-shape eager work. No forward runs on LOAD and SAVE runs no warm-up forward of its own. `capture_loop_version` (currently 2) in `region_layout.json` records this allocation sequence; LOAD refuses an archive whose version differs.
2. **Single graph-build pass.** `start_decode_graph_restore` calls `start_graph_builds` once per scope with all of the scope's graph files, because the manifest's template / on-demand linking needs the whole partition in one call. The graphs are finished one at a time (`finish_one_graph_load`) from inside the capture loop.
3. **Memory-pool config.** LOAD returns SAVE's resolved `MemoryPoolConfig` and replays its context overrides, so pools are built with identical sizes. SAVE's resolver ends with `empty_cache()` (inside `get_available_gpu_memory`); LOAD's `replay_saved_memory_pool_config` runs `gc.collect()` and `torch.cuda.empty_cache()` before returning, so the caching allocator holds no segments SAVE had released.
4. **Cached segments at the layout start.** `mark_layout_start` runs `gc.collect()` and `torch.cuda.empty_cache()` on both modes at the first capture scope, so the allocator is empty when the layout begins.
5. **Cyclic GC.** Python's cyclic collector is held off from `before_parallel_init` until `mark_layout_start`: it would otherwise free reference cycles left by model loading at run-dependent moments, and a later allocation would take the freed block on some runs only. Cycles are freed by the explicit collections both modes run at the same points.
6. **Barrier work.** `ProcessGroup.barrier()` / `Backend.barrier()` wait on their work at the call (`[Foundry] barrier works are waited on at the call (ProcessGroup, Backend)`), so a dropped Work cannot release its tensor at a watchdog-dependent moment.
7. **No dynamo compilation in a capture.** `TORCHDYNAMO_DISABLE=1` is pinned and `torch._dynamo.config.disable` is set; no inductor compile allocates only on one side.
8. **Pre-capture bootstraps at one sequence point.** NCCL communicators are connected (`bootstrap_collective_connections`) and FlashInfer tactics are bound (`bootstrap_flashinfer_tactics`, host only) on both modes before `mark_layout_start`. SAVE additionally initializes DeepGEMM's runtime inside `allocation_region_suspended()` (allocation-free; the region is suspended and torch's cache emptied on exit). LOAD's first eager request performs that init outside capture as native SGLang does.
9. **Recorded layout, not a recomputed one.** SAVE writes `live_ranges` and `final_alloc_offset`; LOAD maps exactly the live ranges (`preallocate_for_load_mode`) before the first restore, so allocations inside the span are pointer bumps at SAVE's offsets. Ranges SAVE allocated and freed again inside the span are mapped on demand when LOAD's replay allocates them (`[HOOK] INFO: mapped N MB on demand ...`; the same ranges on every LOAD).
10. **Same environment and arguments.** Env pins (`pins.py`: NCCL graph / local registration, NVLS, cuMem, NVSHMEM NCCL, graph-pool precarve and borrow, memory saver, DeepGEMM precompile, metadata glue graph, DCP push-combine) and field pins apply on both sides. LOAD also requires the same prefill backend, the same decode-type scopes in the same order, and the same capture sizes as SAVE; a mismatch raises (`SAVE and LOAD must use the same speculative decoding settings`, `the capture sizes (--cuda-graph-bs) or speculative settings differ from SAVE`).

## Checking a run

Compare the `alloc_offset[...]` checkpoints (format: `[Foundry] SGLang alloc_offset[<name>]=<bytes> (<MB>) free=<MB>`; first-rank examples in [`memory-lifecycle.md`](memory-lifecycle.md)). In a matching pair:

| SAVE | LOAD |
|---|---|
| `after_setup_graph_ext` | `after_setup_graph_ext` (same value) |
| `before_memory_pool_config` | `before_memory_pool_config` (same value) |
| `before_collective_bootstrap`, `after_collective_bootstrap` | the same names, same values |
| `after_lazy_runtimes` (SAVE only), `layout start offset` | `before_preallocate`, `after_preallocate`, `before_<kind>_restore` equal `layout start offset` for the first scope |
| `save_before_prefill_capture`, `save_after_prefill_capture` | `before_prefill_restore`, `after_prefill_restore` |
| `save_after_<kind>_capture` | `after_load_<kind>_graphs` (same value) |
| `final_alloc_offset` (last scope) | `after_load_all_graphs` (same value) |

`<kind>` is `target_decode` (plain decode), or `target_verify`, `draft_decode`, `draft_extend` with speculative decoding. The first checkpoint that differs between the two logs marks the divergence; the allocation sequence before it differs. If every checkpoint matches and the output is still wrong, the addresses inside the span hold different buffers (item 9, or an allocation that moved between two checkpoints without changing the total).

A LOAD-side `[Foundry] SGLang LOAD cursor ... != SAVE's layout start ...` warning means the sequences differ before the graph restore (the cursor is moved up to the start when LOAD is behind and left when ahead). `Foundry LOAD could not back the ... MB layout span` means the device lacks the headroom SAVE had; lower `--mem-fraction-static` for SAVE and LOAD alike.
