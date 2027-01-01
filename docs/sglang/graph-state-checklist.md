# Graph state checklist: what a restored SGLang CUDA graph depends on

A graph restored on LOAD replays the kernels, addresses and launch attributes recorded at SAVE. Anything the
captured forward relied on that is not part of that record is a way for a restored graph to differ from the
captured one. This page lists them and says who covers each: Foundry core, the Foundry integration
(`python/foundry/integration/sglang/`), SGLang's own pre-capture build, or nobody. Details and code references:

- [graph-state-checklist-driver.md](graph-state-checklist-driver.md): from the CUDA driver API (function and
  node attributes, node types, modules, memory).
- [graph-state-checklist-sglang.md](graph-state-checklist-sglang.md): from SGLang's flags, backends and kernels.

A configuration Foundry cannot cover is either pinned (the flag or environment variable is set to a replayable
value, one `[Foundry] pin:` line each) or reported as `[Foundry] unsupported at <step>`, after which SGLang
continues natively; see [overview.md](overview.md).

## 1. Four mechanisms

Every item in the two checklists is one of these.

- **M1, separate module copies.** LOAD loads its own copy of every archived binary and the graph nodes resolve to
  that copy. State the process or a library sets on its own handles (`cudaFuncSetAttribute`, `__device__` /
  `__constant__` initialisers written from the host, cache config, library device state) never reaches the
  kernels a restored graph launches. Foundry re-applies four things: max dynamic shared memory (recorded),
  shared-memory carveout (recorded), the non-portable cluster opt-in (derived from recorded cluster
  dims above 8 blocks, `include/ClusterOptIn.h`) and NVSHMEM device state (`init_nvshmem_for_loaded_modules`,
  called at the start of each decode and prefill restore).
- **M2, SAVE runs no warm-up forward.** The first call of every lazy initialiser would happen inside the first
  capture. What SGLang builds lazily on its first eager forward is built before the first capture instead, at the
  same point on SAVE and LOAD: SGLang's own `BaseRunner._warmup` (`_prepare_capture_state` builds the MoE
  dispatchers' buffers and expert maps and the logits all-gather state; the FlashInfer all-reduce / all-to-all,
  DCP push-combine and PCIe-IPC workspaces, the model's `prepare_before_cuda_graph_capture`, the symmetric
  workspaces, GDN prefill kernels) and Foundry's `_begin_graph_layout` (FlashInfer tactics, NCCL
  communicator connections, SAVE only: DeepGEMM runtime init). State a capture creates anyway on a dispatcher or
  logits processor is detected at SAVE and ends in the native fallback (`unsupported at capture`); lazy state
  elsewhere is not detected.
- **M3, LOAD substitutes only the capture.** SAVE and LOAD both run SGLang's own capture loop, and
  `capture_one` / `capture_one_breakable` replace only the capture of one shape: SAVE captures and archives,
  LOAD restores the archived graph. Every per-shape host step (dummy batch, attention metadata, FlashInfer
  per-batch-size wrappers, chunked-prefix buffers, the DeepEP adapter mode) therefore runs in SAVE's order and
  allocates at the recorded addresses. LOAD does not run `forward_fn` and anything done when `graph_capture()`
  exits (custom all-reduce registration; pinned off).
- **M4, host-side latches set by capture and read by replay.** Covered: `prefill_graph_has_dp_gather`
  (archived with the prefill graphs and set on LOAD before the capture loop), the shared-read event (below), the
  DeepEP adapter mode (set by the capture loop on both modes). Any other latch of this kind is a candidate gap.

## 2. Checklist

Rec = recorded at SAVE, App = applied at LOAD, Det = detected when missing or wrong.

### 2.1 Function-level state (M1)

| item | Rec | App | Det |
|---|---|---|---|
| `MAX_DYNAMIC_SHARED_SIZE_BYTES` | yes | yes, every load path, on the CUkernel and its per-context function | a failed set is logged; the node add then fails |
| `SHARED_MEMORY_MODE` (function) | yes, when non-default | every load path, on both handles | fatal on error |
| `PREFERRED_SHARED_MEMORY_CARVEOUT` (function) | yes | on the handle the node uses, not on a CUkernel's per-context function | fatal on error |
| `NON_PORTABLE_CLUSTER_SIZE_ALLOWED` | no (derived from cluster dims) | yes, every load path including members | log, and the add retries from the driver's compiled dims on 912; a graph-wide common cluster is set without the opt-in |
| `CLUSTER_SCHEDULING_POLICY_PREFERENCE` (function) | yes | no, on purpose (hint; the node attribute is applied) | n/a |
| `REQUIRED_CLUSTER_*` | yes | merged into the node's cluster dims | 912 retry |
| cache config, shared-memory bank config | no | no | no (performance only on sm70+) |
| any other attribute the process set on its own handles (trtllm-gen, FA4 CuTe, DeepGEMM, cutlass) | no | no | only when the driver refuses the node |

### 2.2 Launch attributes, edges, graph-level

| item | status |
|---|---|
| cluster dims (an explicit 1x1x1 included), preferred cluster dims, scheduling policy, cooperative, priority, memory-sync domain and map, carveout | recorded and applied on every load path |
| shared memory mode (launch) | recorded per node and restored before setting the requested shared memory size |
| PDL | captured as programmatic edge data and replayed by the dependency rebuild; the node attribute is launch-only and is not queried |
| access-policy window, device-updatable node | recorded (JSON); applied per node, not for graph-wide common attributes or template members |
| graph-wide common attributes | extracted only when all kernel nodes agree; the JSON and binary template builders apply them, minus access-policy window and device-updatable |
| newer node attributes (not queried) | rebuilt without them, silently |
| topology key (template grouping) | node types, cluster dims and cluster counts; edges, ports, function identity, access-policy window and device-updatable are not in it, and member dependencies are dropped without comparison |
| RNG | the default generator's seed/offset buffers are archived; each replay takes (seed, offset) from torch's default generator, see [../rng.md](../rng.md); any other RNG state is refused at SAVE (`CaptureUnsupported`) |
| output tensors, node order | recorded and checked |

### 2.3 Node types

| type | status |
|---|---|
| kernel, memcpy (device to device), memset, empty | supported |
| event record / wait | rebuilt with an event of its own per `event_id`, created with the recorded flags. `loaded_events()` lists them and `bind_events()` rebinds them to host events ([../graph-templates.md](../graph-templates.md)). The integration does not bind any: SGLang's shared-read event is created only inside the capture, which LOAD does not run, so on LOAD SGLang falls back to the post-replay fence |
| host function, child graph, memory alloc / free, conditional, external semaphore, batch mem-op | rejected at SAVE (`Graph contains unsupported node type!`, no type or neighbour named) |
| memcpy from pinned host memory | rejected at save when the copy reports a host pointer; a UVA-reported host address is not detected |

### 2.4 Modules, binaries, GPU and driver identity

| item | status |
|---|---|
| code images (fatbin / cubin / PTX by hash and mangled name), device-linked fatbins | recorded and loaded; JIT-produced images (Triton, DeepGEMM, nvrtc, FlashInfer) arrive through the hooked module / library loads |
| PTX inputs | re-JITted at LOAD by the possibly different driver; not checked |
| `__device__` / `__constant__` globals written by the host before capture | not recorded, not applied (NVSHMEM's device state is the exception) |
| addresses of module globals, texture / surface handles passed as kernel params | raw bytes replayed; not detected |
| GPU architecture, SM count, driver / compat version, `CUDA_MODULE_LOADING`, kernel-selecting `SGLANG_*` envs | `warmup_state.json` stores `gpu_name` and `cuda_version`; nothing compares them at LOAD. SGLang bakes the SM count into some grids (EP MoE, marlin, tiny_gemm, mega_moe) and builds topk_v2 with occupancy macros measured on the device |
| device limits, green contexts, MPS | not handled |

### 2.5 Memory and pointers

| item | status |
|---|---|
| `cuMemAlloc_v2` / pitch allocations inside the region, `cuMemAddressReserve` (NVSHMEM, symmetric memory) | event log replayed in order; an offset or address mismatch aborts |
| an allocation outside the region | `[HOOK] ERROR ... outside allocation region` is printed, not fatal |
| pointers never in the region (async pools, managed, pinned or zero-copy host, fabric memory) | no scan of kernel params at SAVE; `FOUNDRY_SGLANG_CHECK_ARCHIVE=1` runs a post-SAVE scan that reports in-region pointers outside the recorded layout |
| device memory contents the graph reads but does not write (workspaces, tables, semaphores) | correct only if SAVE and LOAD take identical init paths; not checked |
| SGLang's unified memory (`--enable-unified-memory`) | supported on an SGLang that carries it (sgl-project/sglang#54257); the arena budget is recorded at SAVE and replayed at LOAD ([../../recipe/sglang/README.md](../../recipe/sglang/README.md)) |

### 2.6 SGLang runtime state

| feature | native does it in warm-up / capture | here |
|---|---|---|
| NCCL communicators | first collective connects and allocates | `bootstrap_collective_connections` on both modes; `NCCL_GRAPH_REGISTER=0`, `NCCL_LOCAL_REGISTER=0` pinned |
| torch symmetric-memory all-reduce, logits `MultimemAllGatherer` | buffer and rendezvous on first eager forward | SGLang's prebuild (`prebuild_logits_gatherers`, symmetric workspaces) before the first capture |
| DeepEP / DeepEP v2 / Mooncake / FlashInfer all-to-all buffers, standard dispatcher expert map | created at the first dispatch | `BaseDispatcher.prebuild()` in `prepare_capture_state`; a dispatcher without it (NIXL today), or one left pending, is `unsupported at capture state` |
| DeepGEMM runtime init | first JIT call | SAVE: `bootstrap_lazy_runtimes`; LOAD compiles nothing |
| inductor, FlashInfer autotune | first call | `TORCHDYNAMO_DISABLE=1` pinned; FlashInfer tactics are not tuned under persistence: SAVE looks them up in SGLang's cache and LOAD installs the per-rank file for eager kernels |
| FlashInfer per-batch-size wrappers and workspaces | created by the capture loop between shapes | run by the capture loop on LOAD too |
| custom all-reduce v1 / v2 | IPC registration when `graph_capture()` exits | pinned off (`--disable-custom-all-reduce`) |
| `--enable-symm-mem`, `--enable-nccl-nvls`, `--enable-mscclpp` | registration at first use inside the forward | pinned off |
| two-batch overlap, memory saver, metadata glue graph, graph-pool borrow / precarve, DCP push-combine | various | pinned off |
| `SGLANG_JIT_DEEPGEMM_PRECOMPILE` | sweep with a device sync inside the first capture | pinned to `0` |
| `flashinfer_megamoe` layers, DeepGEMM mega-MoE symmetric buffer, K3 AR-fusion buffers, `flashinfer_cutedsl` MoE wrapper, cutedsl GDN caches, qsa workspace, tokenspeed / cute-dsl MLA workspaces | built on the first forward, inside the first capture on SAVE | not prebuilt, not exercised (the megamoe warm-up is commented out in SGLang's `model_runner.py`) |
| `--dsv4-attn-backend trtllm` | its counter getter asserts outside warm-up | pinned to `auto` / `flashmla`; `trtllm` falls back |

### 2.7 What is supported

Decode graphs `full`; prefill `full`, `breakable` (SGLang calls `capture_one_breakable`, integration API 2.6) or
`disabled`; speculative decoding EAGLE / EAGLE3 / NEXTN (target-verify, draft-decode and draft-extend graph
sets) and DFLASH / NGRAM / DSPARK (verify graphs); DeepEP v1 / v2 / Mooncake / FlashInfer dispatchers through the
prebuild protocol; FlashInfer tactics as above. Rejected with `unsupported at <step>`: other speculative
algorithms, adaptive and multi-layer EAGLE, LoRA, `--enable-pdmux`, elastic-EP recapture, graph variants
(attention, sharded-verify logits), `--cuda-graph-backend-decode` other than `full`, profiling, post-capture KV
sizing (`SGLANG_ENABLE_POST_CAPTURE_KV_SIZING`).

## 3. Not covered

1. Function attributes other than the four re-applied ones: a kernel library that sets one on its own handle
   fails like the cluster opt-in did (912), or silently.
2. Host-written `__device__` / `__constant__` globals, module-global addresses, texture handles.
3. Template grouping ignores edges and some attributes; member dependencies are dropped uncompared; the
   access-policy window and device-updatable attributes are not applied for common attributes and members.
4. Pointers outside the region and device memory contents that depend on identical init paths: no check at
   SAVE or LOAD (apart from the opt-in archive scan).
5. GPU / driver identity is not compared at LOAD.
6. The lazy per-layer resources listed in 2.6 that SGLang does not prebuild.
7. A graph-wide non-portable common cluster gets no opt-in.

## 4. Coverage

Rows that passed SAVE and LOAD are in [validated-configs.md](validated-configs.md) (Hopper). The sm100 / sm120
kernel paths (FA4, trtllm-gen, cutedsl, qsa, K3 fusion, flashinfer megamoe) are not among them, so item 1 above
is known safe only for the kernels those rows launch.
