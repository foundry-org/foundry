# SGLang graph-state checklist: which flags and features change a captured graph

The SGLang side of [graph-state-checklist.md](graph-state-checklist.md): which server flag, environment variable,
backend or kernel puts state into a graph that LOAD cannot recreate, and what Foundry does about it. The driver
side is [graph-state-checklist-driver.md](graph-state-checklist-driver.md). Paths are relative to
`python/sglang/` of SGLang or `python/foundry/integration/sglang/` of Foundry. Claims about code outside both
trees (FlashInfer, FA3, FlashMLA, DeepGEMM, NCCL, torch, cutlass-dsl, Mooncake) are marked **[unverified]**.

Terms (see the index for M1 to M4): SAVE runs no warm-up forward; SAVE and LOAD both run SGLang's capture loop
and replace only the capture of each shape; LOAD runs no forward.

Status words: **pinned** (`pins.py` sets the value, `[Foundry] pin:` line; a contrary explicit value is
`unsupported at server args` / `environment`), **rejected** (`unsupported at <step>`, native fallback),
**handled**, **not covered**.

## 1. Capture machinery and graph flags

| flag / feature | status |
|---|---|
| two warm-up forwards and `post_warmup_hook` of `full_cuda_graph_backend.py` | skipped when Foundry is active (`capture_one` replaces the method); replaced by SGLang's `BaseRunner._warmup` pre-capture build and Foundry's `_begin_graph_layout` bootstraps (FlashInfer tactics, NCCL connections, SAVE: DeepGEMM runtime init) |
| `--cuda-graph-backend-decode` / `-prefill`, `--cuda-graph-config`, disaggregation roles | decode `full`; prefill `full`, `breakable` (needs an SGLang that calls `capture_one_breakable`, API 2.6) or `disabled`; the default is pinned to `disabled`; the resolved graph config is checked again after the later cascades; `--disable-cuda-graph` leaves nothing to persist and Foundry steps aside quietly |
| `--cuda-graph-bs-*`, `--cuda-graph-max-bs-*`, `--disable-cuda-graph-padding`, prefill token buckets | the archive holds one graph per shape in capture order; LOAD errors when the capture loop asks for a different shape or count |
| graph variants (`ShapeKey.attention_variant`, `ShapeKey.logits_variant`) | rejected per shape (`hooks._graph_variant`) |
| `--enable-profile-cuda-graph` | pinned off (a contrary value is rejected) |
| `SGLANG_ENABLE_GRAPH_POOL_BORROW`, `SGLANG_ENABLE_GRAPH_POOL_PRECARVE` | pinned to `0` (borrow reuses graph-pool extents the restored graphs reference; the precarve runs only in upstream's `capture_one`) |
| `--enable-memory-saver`, `SGLANG_MEMORY_SAVER_CUDA_GRAPH` | pinned off |
| `SGLANG_ENABLE_METADATA_GLUE_GRAPH` | pinned to `0` (a second graph Foundry does not save) |
| shared-read event in decode graphs (`runner_utils/shared_read_event.py`) | the external event is created and recorded only inside a capture. SAVE's graph holds the event nodes; LOAD rebuilds them with a private event and, as no capture runs, SGLang resolves the shared-read end to the post-replay fence |
| `--enable-two-batch-overlap` | pinned off |
| speculative decoding | EAGLE / EAGLE3 / NEXTN (target-verify, draft-decode, draft-extend scopes, saved and restored in SAVE's order; SAVE and LOAD must use the same settings) and DFLASH / NGRAM / DSPARK (verify graphs; DSPARK needs `SGLANG_DSPARK_USE_GREEDY_DRAFT=1`) are supported; other algorithms, `--speculative-adaptive` and `--enable-multi-layer-eagle` are rejected |
| LoRA, `--enable-pdmux`, elastic-EP recapture (`--max-ep-size` above the tp size), `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING` | rejected |
| `--enable-unified-memory` | supported on an SGLang that carries it; LOAD replays the recorded arena budget |
| PP (`--pp-size`) | allowed, persisted (non-last-rank outputs as proxy tensors), not exercised on a GPU |
| `--enable-torch-compile`, `compile_in_capture_mode` helpers | `TORCHDYNAMO_DISABLE=1` is pinned: compiled helpers run eagerly, no inductor compile inside an engine |

## 2. Attention backends

The backend's metadata buffers come from `init_cuda_graph_state` and the per-shape steps of the capture loop,
which LOAD re-runs in SAVE's order, so the addresses baked into a graph match.

| backend | status |
|---|---|
| fa3 | handled (scheduler metadata is computed outside the graph by the capture loop's per-shape step) |
| flashinfer / flashinfer_mla | handled: the capture loop creates the per-batch-size wrappers and workspaces on LOAD as on SAVE |
| triton, flashmla | handled by the same metadata re-run |
| fa4 (CuTe DSL, sm100), trtllm_mha, trtllm_mla / cutedsl_mla / tokenspeed_mla, qsa | not exercised. M1 risk: attributes the library sets on its own cubin handles other than the four re-applied ones **[unverified]**. qsa allocates a workspace on its first decode call and tokenspeed / cute-dsl workspaces grow lazily, inside the first capture |
| dsv4 `--dsv4-attn-backend auto` / `flashmla` | handled; the topk_v2 cluster-16 kernel needs the non-portable cluster opt-in, which Foundry derives |
| dsv4 `--dsv4-attn-backend trtllm` | pinned to `auto` / `flashmla`: its semaphore getter asserts outside warm-up |
| dsa / nsa | handled for the tested path; the top-k counter buffer grows in `init_cuda_graph_state` |
| hybrid linear (GDN / KDA / Mamba2) | Triton (FLA) path handled. cutedsl GDN / KDA fill `_cu_seqlens_cache` in the first capture and later graphs read it; not covered |

## 3. MoE runner and all-to-all

| feature | status |
|---|---|
| deepep (+ `--deepep-mode`) | buffer created by `DeepEPDispatcher.prebuild()` in SGLang's warm-up on both modes; NVSHMEM module init at the start of each restore; adapter mode set by the capture loop |
| deepep_v2, mooncake | `prebuild()` on both modes; deepep_v2 leaves `NCCL_CUMEM_ENABLE` to SGLang (its NCCL windows need cuMem) |
| flashinfer all-to-all | has `prebuild()`; its fabric-mapped workspace is **[unverified]** against the region |
| nixl | no `prebuild()`: `unsupported at capture state`, native capture |
| `megamoe` (DeepGEMM), `flashinfer_megamoe`, `flashinfer_cutedsl` MoE wrapper | built on the layer's first forward with a collective inside the first capture; the eager build is commented out in `model_runner.py`; not covered |
| `deep_gemm` | runtime init by `bootstrap_lazy_runtimes` on SAVE; `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0` pinned (the sweep syncs the device inside the first capture) |
| `flashinfer_trtllm`, marlin / awq / gptq, triton MoE | scratch allocated inside the capture is part of the recorded layout; trtllm-gen cubin attributes **[unverified]** |
| FlashInfer MoE / GEMM tactics | not tuned under persistence and not stored in the archive: SAVE looks them up in SGLang's autotune cache (`unsupported at flashinfer tactics` when the cache is missing, empty or from another FlashInfer / CUDA / GPU; a decode-type capture with a lookup miss on the managed store also falls back; prefill captures keep FlashInfer's default tactic, as native), LOAD installs the per-rank file for eager kernels |
| EPLB, expert distribution recorder | in-place updates at fixed addresses; "dynamic" dispatch draws Philox from the default generator (replay-time seed/offset) |
| `--elastic-ep-backend` with recapture | rejected |

## 4. Communication

| feature | status |
|---|---|
| custom all-reduce v2 (default on) and v1 | pinned off (`--disable-custom-all-reduce`); registration at `graph_capture()` exit is not replayed |
| `--enable-torch-symm-mem` | pinned on (non-strict: SGLang may turn it off and the collective falls back to NCCL); buffer and rendezvous before the first capture |
| logits `MultimemAllGatherer` | `prebuild_logits_gatherers` (target model only) before the first capture |
| NCCL (pynccl) | `bootstrap_collective_connections` on both modes; `NCCL_GRAPH_REGISTER=0`, `NCCL_LOCAL_REGISTER=0`, `NCCL_NVLS_ENABLE=0`, `NCCL_CUMEM_ENABLE=0` (not for deepep_v2) pinned; `NVSHMEM_DISABLE_NCCL=1` pinned |
| `--enable-symm-mem`, `--enable-nccl-nvls`, `--enable-mscclpp` | pinned off |
| K3 AR fusion named symmetric buffers | created lazily in the forward; not covered |
| FlashInfer AR + RMSNorm fusion, PCIe IPC all-reduce, flashinfer a2a workspace | built in `BaseRunner._warmup` on both modes; the PCIe-IPC all-reduce is not covered; DCP push-combine pinned off (`SGLANG_ENABLE_DCP_PUSH_COMBINE=0`) |
| `--attn-dp-size` | handled: `prefill_graph_has_dp_gather` is archived with the prefill graphs and set before LOAD's capture loop |
| `SGLANG_OPT_USE_MULTI_STREAM_OVERLAP` | fork / join edges are rebuilt as graph dependencies |

## 5. GEMM, quantization, JIT, GPU generation

| feature | status |
|---|---|
| sgl JIT kernels (`kernels/jit`) | compiled at first call, inside the capture on SAVE; their max-dynamic-smem, carveout and non-portable cluster attributes are covered by the four re-applied attributes |
| topk_v2 occupancy macros, SM-count grids (EP MoE, marlin, tiny_gemm, mega_moe) | baked at SAVE; LOAD does not compare GPU identity, so a different SKU replays SAVE's grid |
| fp8 / fp4 / bf16 GEMM runner selectors | kernel choice only; SAVE and LOAD must pass the same flags |
| cuBLAS / cuBLASLt | handles and workspaces allocated before capture by Foundry's `preallocate_cublas_workspaces`; a separate Lt workspace (`TORCH_CUBLASLT_UNIFIED_WORKSPACE=0` with workspace caching) is unsupported |
| PDL, cooperative launch | recorded as edge data and node attributes |

## 6. Open items

1. Function attributes other than the four re-applied ones on trtllm-gen, FA4, DeepGEMM and cutlass handles.
2. Lazy per-layer resources not prebuilt: megamoe, flashinfer_megamoe, cutedsl MoE, K3 AR fusion, cutedsl GDN / KDA
   caches, qsa and tokenspeed workspaces.
3. GPU / SKU identity (SM count, topk_v2 occupancy macros, DeepGEMM masked-layout budget) is not compared at LOAD.
4. Pinned-host H2D memcpy nodes through a UVA address.

Everything else on this page is pinned, rejected with a fallback, or run by SGLang's own capture loop and
pre-capture build on both modes.
