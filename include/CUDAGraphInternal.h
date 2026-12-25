#pragma once

// Internal header shared between CUDAGraph.cpp and CUDAGraphParallel.cpp.
// Not part of the public API.

#include "CUDAGraph.h"
#include "BinaryGraphFormat.h"
#include "ClusterOptIn.h"
#include <cuda.h>
#include <future>
#include <variant>

namespace foundry {

// A launch mode overrides the function mode for that node only. Earlier
// archives have neither and use MAX_DYNAMIC_SHARED_SIZE_BYTES as before.
inline SharedMemoryModes saved_smem_modes(const boost::json::object& params) {
  SharedMemoryModes modes;
  if (auto* fa = params.if_contains("func_attrs")) {
    if (auto* mode = fa->as_object().if_contains("shared_memory_mode"))
      modes.function = mode->to_number<int>();
  }
  if (auto* kna = params.if_contains("kernel_node_attrs")) {
    if (auto* mode = kna->as_object().if_contains("sharedMemoryMode"))
      modes.launch = mode->to_number<int>();
  }
  return modes;
}

inline SharedMemoryModes saved_smem_modes(const binary_format::BinKernelNode& k) {
  if (k.ext_flags & binary_format::KNX_SHARED_MEMORY_MODES)
    return {k.shared_memory_mode, k.kna_sharedMemoryMode};
  return {};
}

// Kernel function attributes across SAVE and LOAD.
//
// SAVE records, per kernel node, the function's MAX_DYNAMIC_SHARED_SIZE_BYTES
// and PREFERRED_SHARED_MEMORY_CARVEOUT attributes as they stand at capture
// (CUDAGraph::save). LOAD reapplies them with apply_saved_function_attributes
// before the node is added. An explicit shared memory mode supersedes the
// byte cap. ensure_dynamic_smem_optin restores the function mode and
// add_restored_kernel_node supplies a launch override on the node itself.
// Two driver details shape the LOAD side:
//   * cuGraphAddKernelNode / cuGraphKernelNodeSetParams validate the node's
//     sharedMemBytes against the attribute of the per-context CUfunction at
//     every size, and that function does not inherit a CUkernel attribute, so
//     a CUkernel handle gets the attribute on both.
//   * The attribute is process-wide state shared by every graph (template
//     builds and on-demand workers run concurrently) and is a cap, so it is
//     only ever raised, under a lock, from a per-handle high-water mark.
// ensure_dynamic_smem_optin runs right before a node add / params update and
// raises the cap to the node's own sharedMemBytes; it matters when a node is
// re-targeted to a member kernel whose recorded attribute was never applied.
void apply_saved_function_attributes(const std::variant<CUfunction, CUkernel>& handle, CUdevice dev,
                                     int max_dynamic_shared_size_bytes,
                                     int preferred_shared_memory_carveout, const char* where);
void ensure_dynamic_smem_optin(const CUDA_KERNEL_NODE_PARAMS& params, CUdevice dev,
                               SharedMemoryModes modes, const char* where);

// ensure_dynamic_smem_optin + add_kernel_node_cluster_optin (ClusterOptIn.h): cuGraphAddKernelNode
// for a restored kernel node with both function-level opt-ins the LOAD process lacks.
// (cx, cy, cz): the node's cluster dims merged with the function's compiled ones; 0 = none.
CUresult add_restored_kernel_node(CUgraphNode* node, CUgraph graph,
                                  const CUDA_KERNEL_NODE_PARAMS& params, CUdevice dev,
                                  SharedMemoryModes modes, unsigned cx, unsigned cy, unsigned cz,
                                  const char* where);

// LOAD: number of kernel nodes saved with attrQueryAvailable=false (SAVE could not query
// their launch attributes), from the graph JSON or the binary node table, and the
// one-line warning for a non-zero count.
// "kernel_nodes_without_attrs" written by save() (JSON root / .cugraph header); 0 when absent.
size_t saved_attr_query_unavailable(const boost::json::object& root);
void warn_attr_query_unavailable(const std::string& graph_path, size_t count);

// Holds deferred metadata for the split start/finish graph loading flow.
// Returned by start_graph_builds_impl, consumed by finish_graph_loads_impl.
struct PendingGraphLoads {
  struct Entry {
    std::shared_ptr<CUDAGraph> graph;
    boost::json::value allocator_events;     // json::object extracted from root
    boost::json::value output_tensors_meta;  // json::object or null (default)
    boost::json::value generators_meta;      // json::array extracted from root (deferred)
  };
  std::vector<Entry> entries;
  MempoolId_t pool;
  DeviceIndex dev;

  // Signaled when background graph building (Phase 2) completes.
  // finish_graph_loads_impl waits on this before allocator replay.
  std::shared_future<void> build_complete_;

  // Seconds from start_graph_builds' entry (Phase 1 start) to the end of
  // Phase 2 (the last build / instantiate). Written by the build thread
  // before build_complete_ is signaled; read it only after that wait.
  std::shared_ptr<double> build_seconds_ = std::make_shared<double>(0.0);
};

// Event nodes: SAVE records the flags the application created each event with
// ("event_flags", from the hook) and LOAD creates the rebuilt event with them.
// Archives written before SAVE recorded them, and events the hook never saw
// created, rebuild with CU_EVENT_DEFAULT.
inline unsigned int saved_event_flags(const boost::json::object& params) {
  const boost::json::value* flags = params.if_contains("event_flags");
  return flags ? flags->to_number<unsigned int>() : CU_EVENT_DEFAULT;
}

// Split load: JSON parse + template build + on-demand prep (synchronous).
// Called by CUDAGraph::start_graph_builds.
std::shared_ptr<PendingGraphLoads> start_graph_builds_impl(
    const std::vector<std::string>& json_paths, MempoolId_t pool, int num_threads);

// Split load: finish with allocator replay + output tensor reconstruction.
// Called by CUDAGraph::finish_graph_loads.
std::vector<GraphLoadResult> finish_graph_loads_impl(std::shared_ptr<PendingGraphLoads> pending,
                                                     ReconstructTensorFn reconstruct_fn);

// Per-entry variant: finish a single graph by index. Idempotent on the
// shared_future wait. Caller is responsible for visiting indices in the
// SAVE-time capture order so VMM cursor advances stay monotonic.
GraphLoadResult finish_one_graph_load_impl(std::shared_ptr<PendingGraphLoads> pending, size_t index,
                                           ReconstructTensorFn reconstruct_fn);

}  // namespace foundry
