# Known issues — SGLang integration

Constraints that still apply to the current code.

## SAVE and LOAD need the same environment

DeepEP v2 kernels take NCCL's window by address. NCCL allocates the window descriptor from a CUDA memory pool
(`ncclCommWindowRegister`), which the driver places itself: the pool API takes no address, so this is the one device
address in the graphs that Foundry's region does not control. The driver's choice is deterministic: SAVE and LOAD get
the same address when they run with the same environment and the same steps before the first capture scope. Foundry
relies on that and does not interpose the pool API. SAVE and LOAD must therefore use identical environment variables
(for example `CUDA_MODULE_LOADING`); a difference can move the pool by 512 MiB, and the restored dispatch then fails
at the first replay with an illegal memory access while the region offsets still match.

## State SGLang creates lazily must exist before the first capture

A buffer or tensor that SGLang creates on its first forward and that a graph then references must be created at the
same sequence point on SAVE and LOAD. Created inside a capture it is recorded in graph-pool memory with its fill
never executed (the standard dispatcher's `local_expert_mapping`), or at an address LOAD does not reproduce (the DeepEP
buffer), or through allocations the hook never records (torch symmetric memory behind the logits all-gather's
multicast buffer). SGLang builds this state in its warm-up (`BaseRunner._prepare_capture_state`: MoE dispatchers,
the logits gatherer). Foundry enforces the rule at run time: the first capture scope checks that every dispatcher
implements `prebuild` and none is pending (`Unsupported` at `capture state`), and every SAVE capture checks that it
created no dispatcher or logits-processor attribute (`Unsupported` at `capture`); both fall back to native capture.

`FOUNDRY_SGLANG_CHECK_ARCHIVE=1` (or `python -m foundry.integration.sglang.archive_check <rank_dir> [region_base]`)
runs at the end of SAVE and reports any graph pointer into the region that no recorded range covers, which names the
next buffer of this kind.

## Event-record nodes

SGLang's overlap scheduler writes the next batch's shared buffers (`req_to_token`, `seq_lens`, `positions`, ...) on
`schedule_stream` while the current forward still reads them on `forward_stream`. `Scheduler._apply_war_barrier`
makes `schedule_stream` wait on the event the runner publishes (`runner.shared_read_done_event`); with no event it
falls back to a coarse `wait_stream(forward_stream)`. For decode and target-verify graphs the attention backend
declares `SharedReadEnds.IN_REPLAY`: the reads end at a marker inside the graph. The marker is an event-record node
that `DecodeCudaGraphRunner._record_in_graph_metadata_prep_done` records during capture into an external event
(`make_external_event`) kept in `runner.in_graph_metadata_prep_done`.

A restored graph never runs `run_once`, so `runner.in_graph_metadata_prep_done` stays `None` and
`_resolve_shared_read_ends` falls back to `POST_REPLAY`: the scheduler's writes for the next batch wait for the whole
forward. The archive stores each event node with an `event_id` numbered per graph (`event_to_id` in `CUDAGraph.cpp`),
and LOAD creates a private `CUevent` per id (`graph.loaded_events()`, [`../graph-templates.md`](../graph-templates.md#events-of-a-loaded-graph));
the link from the node to SGLang's host event object is not stored, and the integration does not call
`graph.bind_events` for it. The scheduler/forward overlap that the marker buys is therefore absent on LOAD.

## Bare-host DeepEP engines start about 40 s late

On a host where `/dev/infiniband/uverbs*` exist but cannot be opened, DeepEP low-latency's forced IBGDA transport
makes rdma-core wait up to 5 s per HCA for udev while the first DeepEP buffer is created: the first captured shape
natively, the pre-capture bootstrap on SAVE and LOAD. Restore time is unaffected. Cause and the `LD_PRELOAD` shim that
removes it (`tools/host/no_cdev_wait.c`, enabled with `verbs_udev_wait_shim_path` in the Foundry TOML):
[`../bare-host-verbs-udev-wait.md`](../bare-host-verbs-udev-wait.md).
