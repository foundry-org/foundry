# Driver-API checklist: what a CUDA graph needs to be rebuilt in another process

The driver side of [graph-state-checklist.md](graph-state-checklist.md): every piece of state a CUDA graph node
or its function depends on at the driver level, and whether Foundry records, applies and detects it. The SGLang
side is [graph-state-checklist-sglang.md](graph-state-checklist-sglang.md). Code references are to the Foundry
repository (`csrc/`, `include/`, `python/foundry/`). Statements about driver behaviour that the code does not
show are marked **[doc]** (from the CUDA driver API documentation) or **[unverified]**.

Columns: **Rec** = SAVE writes it to the archive; **App** = LOAD applies it before or while it adds the node;
**Det** = a missing or mismatched item fails loudly instead of silently.

Load paths: **SER** is the serial JSON path (`CUDAGraph::load`); **JT** the JSON template builder
(`build_graph_from_parsed`); **BT** the binary template builder (`build_template_graph_binary`); **MEM** the
member rewrite (`prepare_on_demand_graph[_binary]`, applied by `apply_on_demand_updates` before the member's
own instantiate, or at each switch in exec-share mode); **PW** the exec-pool prewarm graph, which restores only the
launch mode needed for the shared memory size. See [../graph-templates.md](../graph-templates.md).

## 0. Root cause of the function-level class

On LOAD the hook passes every module and library load through and then loads a second, separate copy of every
archived binary (`load_cuda_modules_and_libraries`, `hook.cpp`). Graph nodes resolve to that copy
(`query_function_handle`). State the process or a library sets on its own handles never reaches that copy, even
when LOAD runs exactly the same init code: `cudaFuncSetAttribute`, `cudaMemcpyToSymbol` and `__device__` /
`__constant__` initialisation, `cuFuncSetCacheConfig`, NVSHMEM's device state. Foundry therefore re-applies
the shared-memory cap or mode, the carveout, the non-portable cluster opt-in (derived, not
recorded) and NVSHMEM device state (`init_nvshmem_for_loaded_modules`, called by the SGLang integration at the
start of each decode, prefill and breakable restore, after SGLang's pre-capture build created the DeepEP
buffer).

## 1. Function-level state (CUfunction / CUkernel)

| item | Rec | App | Det |
|---|---|---|---|
| `MAX_DYNAMIC_SHARED_SIZE_BYTES` | `func_attrs.max_dynamic_shared_size_bytes`, floored at `sharedMemBytes` for ordinary launches | high-water mark on the CUkernel and its per-context CUfunction, before each node add or params update | a failed set is logged |
| `SHARED_MEMORY_MODE` (function) | `func_attrs.shared_memory_mode` when nonzero | set on both handles before the node add or params update | fatal on error |
| `PREFERRED_SHARED_MEMORY_CARVEOUT` (function) | yes | on the handle the node uses (a CUkernel's per-context function does not get it); `FOUNDRY_CU_CHECK`, fatal | fatal |
| `CLUSTER_SCHEDULING_POLICY_PREFERENCE` (function) | yes | no, on purpose: a hint that fails with an invalid cluster size when it differs from the compiled one; the node attribute is applied | n/a |
| `REQUIRED_CLUSTER_WIDTH/HEIGHT/DEPTH` | yes | not set on the function; merged with the node's cluster-dimension attribute on every path | `add_kernel_node_cluster_optin` retries from the compiled dims on 912 (`tests/core/test_cluster_optin.py`) |
| `NON_PORTABLE_CLUSTER_SIZE_ALLOWED` | no, derived | every load path including MEM: `ensure_cluster_size_optin` (`include/ClusterOptIn.h`) when the merged cluster exceeds 8 blocks, on the CUkernel, its per-context function and the CUfunction. The graph-wide common cluster dimension is set with `cuGraphKernelNodeSetAttribute` and gets no opt-in | 912 retry and log |
| cache config, shared-memory bank config | no | no | no; performance only on sm70+ **[doc]** |
| read-only attributes (`NUM_REGS`, `MAX_THREADS_PER_BLOCK`, ...) | no | n/a | not compared; they follow from the binary, identical by hash |
| any other attribute the capturing process set on its own handles | no | no | only when the driver refuses the node |

## 2. Launch attributes on kernel nodes

SAVE queries them in `analyze_captured_graph`. A failure of the first query (`CLUSTER_DIMENSION`) raises unless
`FOUNDRY_ALLOW_ATTR_QUERY_FAILURE=1`, which saves the node with `attr_query_available=false`; tolerated failures
are counted in one `[foundry] <json>:` line per graph.

| attribute | Rec | applied SER / JT / BT / MEM |
|---|---|---|
| `CLUSTER_DIMENSION` (an explicit 1x1x1 included) | yes | yes on all four; MEM first resets to 1x1x1. In the topology key with the cluster count per axis (`FOUNDRY_TOPOLOGY_KEY_CLUSTER_VALUES=0` keys only whether a cluster is used) |
| `SHARED_MEMORY_MODE` (launch) | `kernel_node_attrs.sharedMemoryMode` in JSON and a separate byte in binary | set the mode before restoring the byte count and other attributes. If the driver rejects an oversized mode with `INVALID_VALUE`, copy it from a single captured node per context and mode. Members share the template's mode through the topology key |
| `PREFERRED_CLUSTER_DIMENSION`, `CLUSTER_SCHEDULING_POLICY_PREFERENCE`, `COOPERATIVE`, `PRIORITY`, `MEM_SYNC_DOMAIN`, `MEM_SYNC_DOMAIN_MAP`, `PREFERRED_SHARED_MEMORY_CARVEOUT` (node) | yes (JSON and binary) | yes on all four; MEM only for values the member has (sentinel -1 keeps the template's). `PRIORITY` takes effect only with an instantiate flag no path uses **[doc]** |
| `ACCESS_POLICY_WINDOW` | JSON, per node with the raw base pointer; the binary form cannot carry it (clears the complete-attributes flag, so the graph goes through JT) | per node: SER, JT; not common, not MEM |
| `DEVICE_UPDATABLE_KERNEL_NODE` | flag in JSON and binary extension | per node: SER, JT, BT; not common, not MEM; the `CUgraphDeviceNode` handle of the capturing process is not restored |
| `PROGRAMMATIC_STREAM_SERIALIZATION` | not queried: a launch-only attribute; PDL is captured as edge data (below) | the readers remain for archives that carry it |
| `PROGRAMMATIC_EVENT`, `LAUNCH_COMPLETION_EVENT` | captured as edge data (programmatic and launch-order ports) | SER, JT, BT through `add_graph_dependencies`; MEM: member files carry no dependencies, the template's edges are used. The expected and actual programmatic edge counts are compared (`include/GraphDependencies.h`) |
| newer attributes (for example NVLink-utilisation scheduling) **[unverified names]** | not queried | rebuilt without them, silently |
| node params: grid, block, `sharedMemBytes`, `kernelParams` bytes, `extra` buffer | yes | yes on all paths; `kernelParams` sizes come from `cuFuncGetParamInfo` **[unverified]**: a node that reports only `kern` would be saved without params |
| `CUDA_KERNEL_NODE_PARAMS.ctx` | read, not written | LOAD uses the current context |

## 3. Node types

| type | handling |
|---|---|
| kernel, memset, empty | supported |
| memcpy (1D/2D/3D, pitch, offsets) | supported, device to device. Array endpoints and host pointers are rejected when the graph is saved (`dstHost` / `srcHost` must be null). A copy whose host memory is reported as a UVA device pointer is not detected |
| event record / wait | supported. SER, JT and BT create an event per `event_id` per graph with the recorded flags (`event_flags`); MEM sets the member's event at each switch. The event is private to the loaded graph: `graph.loaded_events()` exposes it and `graph.bind_events()` rebinds a node's events to host events. An external link (record/wait against host code or another stream) is lost unless bound, and a wait on a never-recorded event completes at once |
| host function, child graph, memory alloc / free, conditional, external semaphore, batch mem-op, unknown | rejected at SAVE: `Graph contains unsupported node type!` in `analyze_captured_graph`, naming neither the type nor a neighbour |

A refusal Foundry raises as `foundry capture: unsupported:` / `foundry save: unsupported:` is a
`foundry.CaptureUnsupported`; the SGLang integration turns it into the native fallback.

## 4. Graph level

| item | Rec | App | Det |
|---|---|---|---|
| instantiate flags | no | template exec: `AutoFreeOnLaunch`; member exec: 0 | n/a; device launch, node priority and upload are never used |
| common kernel attributes | only when all kernel nodes carry identical attributes | JT and BT apply them, SER merges them under the node's own; JT's common block has no access-policy window or device-updatable | no |
| edges (ports, type; `cuGraphAddDependencies_v2`) | yes, binary v2 | SER, JT, BT, PW | `add_graph_dependencies` fails loudly (`tests/core/test_graph_dependencies.py`) |
| topology key (member grouping) | node-type sequence, plus per kernel node the cluster dims and the cluster count per axis | n/a | no: it excludes edges and ports, function identity, access-policy window, device-updatable, and whether priority / cooperative / carveout are set; member dependencies are dropped without comparison |
| node order and ids | yes | `ordered_nodes`, `updates.size() == num_nodes` | checked |
| RNG | the default generator's seed/offset buffer addresses and offset increment, in Foundry's RNG pool (`reserve_rng_pool`) | each replay takes (seed, offset) from torch's default generator ([../rng.md](../rng.md)) | SAVE refuses RNG it cannot persist (`CaptureUnsupported`) |
| output tensors | metadata and raw `data_ptr` | `from_blob` at the recorded address | through the address checks |

## 5. Modules, binaries and per-process state

| item | Rec | App | Det |
|---|---|---|---|
| code images (fatbin / cubin / PTX by CRC64 and mangled name) | hooks on `cuModuleLoadData(Ex)`, `cuModuleLoadFatBinary`, `cuModuleLoad`, `cuLibraryLoadData`, `cuLibraryLoadFromFile`, with JIT and library options | loaded by `load_cuda_modules_and_libraries` with the same options | SAVE: a node whose module came through an unhooked entry point aborts (`query_binary_hash`); LOAD: a missing hash or name aborts (`query_function_handle`) |
| device-linked multi-segment fatbins (rdc, NVSHMEM) | segments | `cuLink*` at pack time (`prelink_fatbin_segments`) or at LOAD | a link failure is a warning with fallback |
| PTX inputs | stored as PTX | re-JITted at LOAD | no |
| GPU architecture, SM count, driver / compat version, `CUDA_MODULE_LOADING` | the integration's `warmup_state.json` stores `gpu_name` and `cuda_version` | never compared | only indirectly (no SASS: module load fails; occupancy-dependent grids: 912) |
| `__device__` / `__constant__` globals written by the host before capture | no | no | no; NVSHMEM's `nvshmemi_device_state_d` is detected at SAVE by a symbol probe and initialised at LOAD |
| module-global addresses, texture / surface handles in params | raw bytes | replayed raw | no |
| device limits (malloc heap, stack, L2 set-aside), green contexts, MPS | no | no | no |
| peer access, NVSHMEM / DeepEP buffers | reserve events replayed as a pointer advance; `cuIpcOpenMemHandle` maps a peer chunk at the exporter's VA | NVSHMEM maps its own buffers; module init as above | a reserve-address mismatch aborts (`tests/multigpu/test_deepep.py`) |
| torch symmetric memory / multicast | integration | the integration re-rendezvouses | validated before replay (`tests/multigpu/test_symm_mem.py`) |
| NCCL communicators | outside Foundry; the SGLang integration connects them before capture | | graph kernels embed communicator device pointers and are right only if NCCL's allocations replay at the same addresses |

## 6. Memory

| item | Rec | App | Det |
|---|---|---|---|
| `cuMemAlloc_v2` / `cuMemAllocPitch_v2` inside the region (caching-allocator segments and the graph pool) | alloc/free event log per graph, `start_base_addr` | replayed in order | `Memory offset mismatch` and `Allocation address mismatch` abort (`tests/core/test_allocation_region.py`, `tests/core/test_save_load.py`) |
| `cuMemAddressReserve` (expandable segments, symmetric memory, NVSHMEM) | reserve events | pointer advance | mismatch aborts |
| an allocation outside the region | n/a | n/a | `[HOOK] ERROR: Allocated address ... is outside allocation region`; printed, not fatal |
| pointers never in the region (pre-region memory, async pools, managed memory, pinned or zero-copy host memory, driver-internal allocations) | raw bytes | replayed raw | no scan of kernel params at SAVE; none of these entry points is hooked. `FOUNDRY_SGLANG_CHECK_ARCHIVE=1` (or `python -m foundry.integration.sglang.archive_check`) scans a saved archive for in-region pointers that lie outside the recorded layout |
| device memory contents the graph reads but does not write | no | no | correct only if SAVE and LOAD run identical init; not checked |
| unified memory (CUDA managed memory) | no | no | no; this is distinct from SGLang's `--enable-unified-memory` KV arena, which lives in the region and is supported |

## 7. Not covered

1. Function attributes other than the four re-applied ones. Detection idea: query every settable attribute of
   each used function at SAVE (CUkernel and per-context function) and diff after LOAD.
2. Host-written module globals and `__constant__` data.
3. Template grouping by topology only; the access-policy window and device-updatable attributes for common
   attributes and members; a graph-wide non-portable cluster opt-in.
4. Pointers outside the region and device memory contents that depend on identical init paths.
5. External event nodes: the link to host code is lost unless the integration binds the events.
6. GPU, driver and PTX-JIT identity is not compared at LOAD.
7. Unsupported-node errors name neither the node type nor a neighbouring kernel.
8. Rare per-process state: green contexts, device limits, texture objects, `CUgraphDeviceNode` handles,
   device-launch / node-priority instantiate flags.
