#pragma once

#include <boost/unordered/concurrent_flat_map_fwd.hpp>
#include <boost/unordered/concurrent_flat_map.hpp>
#include <boost/json.hpp>
#include "StableTorch.h"
#include "metadata.h"

#include <cuda.h>
#include <map>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>
#include <map>
#include <utility>
#include <memory>
#include <atomic>
#include <variant>
#include <mutex>

namespace foundry {

struct BinaryGraphFile;  // forward declaration, defined in BinaryGraphFormat.h
struct BuildTiming;      // LOAD template-build breakdown, defined in CUDAGraphParallel.cpp

enum class OutputTensorType { None, Single, List, Tuple };

using OutputTensors = std::variant<std::monostate, Tensor, std::vector<Tensor>>;

struct CUDAGraph;
struct PendingGraphLoads;

using ReconstructTensorFn = Tensor (*)(const boost::json::object&);

struct GraphLoadResult {
  std::shared_ptr<CUDAGraph> graph;
  OutputTensors outputs;
  OutputTensorType output_type;
};

struct SharedMemoryModes {
  int function = 0;
  int launch = 0;
};

struct ParsedGraphData {
  std::shared_ptr<CUDAGraph> graph;
  boost::json::value root_val;  // owns the parsed JSON
  MempoolId_t pool;
};

// cuBLAS handle and workspace of the current stream (stable shim); the cuBLASLt
// handle is that handle. Raises when torch would cache a separate cuBLASLt
// workspace, which no stable shim allocates. torch_has_workspace_cache_flag:
// torch >= 2.15 (TORCH_CUBLAS_WORKSPACE_CACHE exists, default off).
void preallocate_cublas_workspaces(bool torch_has_workspace_cache_flag);

// SAVE captures with torch's own torch.cuda.CUDAGraph; foundry only opens/closes
// its hook record around it (foundry/graph.py).
void native_record_begin();
// SAVE: the candidates that occur as a word of a raw graph's kernel parameters or as a
// copy/memset node address (child graphs included).
std::unordered_set<uint64_t> scan_raw_graph_words(CUgraph graph,
                                                  const std::unordered_set<uint64_t>& cand);
void native_record_abort();

// Where SAVE found the default generator's capture seed/offset buffers (archive
// "placement"). The only placement: inside a driver allocation Foundry recorded in a
// record window (torch created them in Foundry's RNG pool, foundry/graph.py _rng_pool);
// the archive carries the addresses, LOAD allocates nothing and writes there.
enum class RngPlacement : uint64_t {
  Recorded = 1,
};
// (id, seed, wholegraph_increment, placement, seed_ptr, offset_ptr) as SAVE passes them. seed
// is diagnostic (the default generator's seed at SAVE): LOAD takes seed and offset from
// torch's generator per replay.
using NativeGenerator = std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t>;

// Per (loaded graph, generator id) seed/offset buffer addresses the archived kernels read
// (torch's CUDAGeneratorCaptureState::rng_state_{seed,offset}_extragraph_ at SAVE), and
// the (seed, offset) the next replay writes there: taken from torch's default generator of
// the graph's device right before each replay (foundry/ops.py), which advances it by the
// increment, as torch's own replay does.
struct LoadedRngBuffers {
  uint64_t id = 0;
  uint64_t wholegraph_increment = 0;
  uint64_t seed_ptr = 0;  // device addresses the replay prologue writes
  uint64_t offset_ptr = 0;
  uint64_t seed = 0;
  uint64_t offset = 0;
  bool philox_set = false;  // seed/offset set for the next replay
};

struct CUDAGraph {
  // LOAD instrumentation: totals over all member materializations (microseconds / calls),
  // printed with the "[foundry] Phase 2" line.
  static std::atomic<uint64_t> g_member_update_us;
  static std::atomic<uint64_t> g_member_inst_us;
  static std::atomic<uint64_t> g_member_attr_calls;
  CUDAGraph(bool keep_graph = false);
  ~CUDAGraph();

  // LOAD: register one archived generator entry (its archived seed/offset buffer
  // addresses; no allocation).
  void register_native_rng(const boost::json::object& gen);
  // LOAD, after this graph's allocator events were replayed: every archived RNG address
  // must lie in a live allocation Foundry replayed; raises otherwise.
  void verify_native_rng() const;
  // LOAD: the archived generator entries whose (seed, offset) each replay takes from torch's
  // default generator of native_rng_device() (philox_state(increment)), and the setter the
  // replay wrapper (foundry/ops.py) calls before replay() for each entry with a nonzero
  // increment.
  size_t native_rng_count() const { return native_rng_.size(); }
  uint64_t native_rng_increment(size_t i) const { return native_rng_.at(i).wholegraph_increment; }
  int native_rng_device() const { return capture_dev_; }
  // Nodes of the captured (or loaded) graph; 0 for a capture that launched no kernel.
  size_t num_nodes() const { return graph_nodes.size(); }
  void set_native_rng_philox(size_t i, uint64_t seed, uint64_t offset);
  void instantiate();
  void replay();
  std::string exec_share_stats() const;

  // LOAD rebuilds each EventRecord/EventWait node's event privately (with the
  // flags SAVE recorded). One entry per archived event_id, in order of first
  // appearance; node indices are positions in the archive's node list.
  struct LoadedEvent {
    int event_id = -1;
    CUevent event = nullptr;  // the event LOAD created (kept alive with the graph)
    unsigned int flags = 0;
    std::vector<size_t> record_nodes;
    std::vector<size_t> wait_nodes;
  };
  // Empty for a captured (not loaded) graph.
  const std::vector<LoadedEvent>& loaded_events() const;
  // Point every record/wait node of each given event_id at the caller's event
  // in this graph's own exec (cuGraphExec{EventRecord,EventWait}NodeSetEvent);
  // remembered and re-applied if the exec is re-instantiated. On a shared exec
  // (FOUNDRY_ENABLE_EXEC_SHARE=1) the events go into this graph's on-demand
  // updates, which every switch to it applies, and into the exec at once when
  // this graph is the one on it. The caller keeps the events alive while the
  // graph replays.
  void bind_events(const std::vector<std::pair<int, CUevent>>& events);

  void reset();
  MempoolId_t pool();
  void enable_debug_mode();
  void debug_dump(const std::string& debug_path);
  cudaGraph_t raw_cuda_graph();
  cudaGraphExec_t raw_cuda_graph_exec();

  void analyze_captured_graph();
  // Adopt the cudaGraph_t of a torch.cuda.CUDAGraph(keep_graph=True) whose
  // capture ran inside native_record_begin(): closes the hook record, analyzes the graph.
  // torch keeps owning the cudaGraph_t and the pool (never destroyed or released here);
  // the caller keeps the torch graph alive. generators: NativeGenerator entries.
  // Returns whether a generator entry is archived (the graph reads the default pair).
  bool adopt_native_capture(uintptr_t raw_graph, MempoolId_t pool,
                            const std::vector<NativeGenerator>& generators,
                            const std::vector<uint64_t>& rng_candidates = {});
  void save(const std::string& json_path, const OutputTensors& output_tensors = std::monostate{},
            OutputTensorType output_type = OutputTensorType::None);
  void save_binary(const std::string& bin_path, const boost::json::object& json_root);
  static GraphLoadResult load(const std::string& json_path, MempoolId_t pool = {0, 0});

  // Create graph shell and register generators, but do NOT replay allocator events.
  // Used by start_graph_builds to create shells early before weight loading.
  static ParsedGraphData prepare_graph_shell(boost::json::value&& root_val, MempoolId_t pool);
  // Template for topology-grouped graph building
  struct GraphTemplate {
    CUgraph cuGraph;                         // the template CUgraph
    std::vector<CUgraphNode> ordered_nodes;  // nodes in creation order
    std::vector<std::string> node_types;     // type of each node
  };

  // Pre-decoded node params of one graph of a topology group, written onto the
  // group's builder CUgraph with cuGraph*NodeSetParams: at LOAD before the
  // member's own instantiate (eager), or at replay before cuGraphExecUpdate of
  // the template's exec (FOUNDRY_ENABLE_EXEC_SHARE=1).
  struct OnDemandNodeUpdate {
    enum NodeType { Kernel, Memset, Memcpy, EventRecord, EventWait, Empty };
    NodeType type = Empty;

    // KernelNode
    CUDA_KERNEL_NODE_PARAMS kernel_params{};
    SharedMemoryModes smem_modes;
    std::vector<std::vector<uint8_t>> kernel_param_data;
    std::vector<void*> kernel_param_ptrs;
    std::vector<void*> extra_config;
    std::vector<uint8_t> arg_buffer;
    size_t arg_buffer_size = 0;

    // Kernel node attributes (set via cuGraphKernelNodeSetAttribute).
    // Needed because cuGraphExecKernelNodeSetParams cannot update these.
    struct KernelNodeAttrs {
      unsigned int clusterDimX = 0, clusterDimY = 0, clusterDimZ = 0;
      bool has_cluster_dim = false;
      unsigned int preferredClusterDimX = 0, preferredClusterDimY = 0, preferredClusterDimZ = 0;
      bool has_preferred_cluster_dim = false;
      int clusterSchedulingPolicy = -1;
      int cooperative = -1;
      int priority = -1;
      int memSyncDomain = -1;
      unsigned char memSyncDomainMapDefault = 0, memSyncDomainMapRemote = 0;
      bool has_mem_sync_domain_map = false;
      unsigned int sharedMemCarveout = 0;
      bool has_shared_mem_carveout = false;
    };
    KernelNodeAttrs kernel_attrs;

    // MemsetNode
    CUDA_MEMSET_NODE_PARAMS memset_params{};

    // MemcpyNode
    CUDA_MEMCPY3D memcpy_params{};

    // EventRecord/EventWait
    CUevent event = nullptr;

    // Rebuild internal pointers after struct is in its final location.
    void fixup_pointers();
  };

  // Shared exec state for a topology group. Owned jointly by all graphs
  // in the group; the template's CUgraph/CUgraphExec are transferred here.
  struct SharedGraphExec {
    CUgraphExec exec = nullptr;
    CUgraph graph = nullptr;
    std::vector<CUgraphNode> ordered_nodes;
    CUcontext ctx = nullptr;
    int current_params_id = -1;
    // Share mode (FOUNDRY_ENABLE_EXEC_SHARE=1): every member launches this exec,
    // switched to it at replay. valid turns false after a failed switch; the exec
    // must not launch again. replay_mutex serializes a switch through its launch.
    bool share = false;
    bool valid = true;
    std::mutex replay_mutex;
    uint64_t updates = 0;
    uint64_t rewrite_ns = 0, update_ns = 0, upload_ns = 0;

    ~SharedGraphExec();
  };

  struct OnDemandData {
    std::shared_ptr<SharedGraphExec> shared_exec;
    int graph_id = -1;
    std::string graph_name;  // e.g. filename for debug messages
    std::vector<OnDemandNodeUpdate> updates;
    // Exec this graph launches. The template aliases the shared exec (bound at
    // load). Eager: each member owns an exec instantiated in Phase 2. Share: every
    // member aliases the shared exec and replay switches it to the member.
    CUgraphExec own_exec = nullptr;
    bool owns_exec = false;

    ~OnDemandData();
  };

  // Apply this graph's node params/attrs onto the shared template CUgraph.
  void apply_on_demand_updates();

  // Make this graph launch the shared exec: the template (call at load, before
  // any member rewrites the shared graph) and, in share mode, every member.
  void bind_shared_exec();

  // An eager member's exec, in two halves for the LOAD pipeline: the builder
  // thread rewrites the shared graph to this member (apply_on_demand_updates,
  // timed into g_member_update_us), the instantiate thread then instantiates
  // the member's dedicated exec from it.
  void rewrite_shared_graph_for_member();
  void instantiate_member_exec();

  // Instantiate with the flags instantiate() uses for a captured graph.
  static cudaGraphExec_t instantiate_graph_exec(cudaGraph_t graph);
  // Share mode: instantiate the template's exec (registered with cudagraph-patch
  // when its weak cgp_* symbols resolved) and upload it before any update.
  static void instantiate_shared_template(SharedGraphExec& shared);

  // LOAD Phase 2, binary archives: build the template's CUgraph from its
  // .cugraph node table, dependency table and prepared on-demand data
  // (prepare_on_demand_graph_binary with no shared exec must have run). Adds
  // the nodes, their attributes (same precedence as build_graph_from_parsed)
  // and the dependencies; does not instantiate. Fills out_template.
  static void build_template_graph_binary(const struct BinaryGraphFile& bin_file, CUDAGraph& graph,
                                          CUcontext ctx, GraphTemplate* out_template,
                                          BuildTiming* timing);

  static GraphLoadResult build_graph_from_parsed(ParsedGraphData&& parsed, CUcontext ctx,
                                                 ReconstructTensorFn reconstruct_fn,
                                                 GraphTemplate* out_template = nullptr);

  // Prepare on-demand replay data: parse node params from JSON without
  // building a CUgraph; Phase 2 writes them onto the builder graph (see
  // OnDemandNodeUpdate).
  // shared_exec can be nullptr — call link_on_demand_shared_exec() later.
  static void prepare_on_demand_graph(ParsedGraphData& parsed, CUcontext ctx,
                                      std::shared_ptr<SharedGraphExec> shared_exec, int graph_id);

  // Binary-native overload: reads directly from BinaryGraphFile structs.
  // No JSON parsing, no hex decoding. ~10x faster than JSON path.
  static void prepare_on_demand_graph_binary(const struct BinaryGraphFile& bin_file,
                                             std::shared_ptr<CUDAGraph> graph, CUcontext ctx,
                                             std::shared_ptr<SharedGraphExec> shared_exec,
                                             int graph_id);

  // Link a SharedGraphExec to an already-prepared on-demand graph.
  // Called after template builds complete to associate on-demand data
  // with the template's shared exec.
  static void link_on_demand_shared_exec(CUDAGraph& graph,
                                         std::shared_ptr<SharedGraphExec> shared_exec);

  // Transfer graph/exec ownership to a SharedGraphExec.
  // After this call, the CUDAGraph no longer owns graph_ or graph_exec_.
  void transfer_to_shared_exec(std::shared_ptr<SharedGraphExec> shared, GraphTemplate&& tmpl);

  // LOAD: grow the driver's graph-exec memory ahead of Phase 2. A graph exec
  // holds device memory (~3 KB per node on H200); while earlier execs stay
  // alive, each cuGraphInstantiate has to grow the driver's pool for it, which
  // is ~3/4 of its cost (restore_bench/graph_api_bench2 section G; ~7 vs ~2 ms
  // for a 1600-node graph). This instantiates a kernel-only copy of every
  // archive graph (the non-kernel nodes become empty nodes, same
  // dependencies; nothing is launched), keeps the execs until all exist, then
  // destroys them, so the pool holds what Phase 2's execs need and their
  // instantiates reuse it. Runs on a detached thread. Phase 2 never waits for it:
  // if it has not finished when Phase 2's instantiate thread starts, it is told to
  // stop after its current graph and Phase 2 goes on without it. Call after the recorded
  // binaries are loaded (function handles) and before start_graph_builds.
  static void start_exec_pool_prewarm(const std::vector<std::string>& json_paths);

  // Split load API: start builds early to overlap with weight loading.
  static std::shared_ptr<PendingGraphLoads> start_graph_builds(
      const std::vector<std::string>& json_paths, MempoolId_t pool = {0, 0}, int num_threads = 4);
  // Split load API: finish with allocator replay + output tensor reconstruction.
  static std::vector<GraphLoadResult> finish_graph_loads(
      std::shared_ptr<PendingGraphLoads> pending);
  // Per-graph variant: finish one entry by index. Waits on background build
  // on first call (idempotent for shared_future). Caller must walk indices in
  // the same order SAVE captured them so VMM cursor advances stay monotonic.
  static GraphLoadResult finish_one_graph_load(std::shared_ptr<PendingGraphLoads> pending,
                                               size_t index);

 protected:
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t graph_exec_ = nullptr;

  bool has_graph_ = false;
  bool capture_ended_ = false;
  bool has_graph_exec_ = false;

  MempoolId_t mempool_id_{0, 0};

  static constexpr DeviceIndex UNDEFINED_DEVICE = -1;
  DeviceIndex capture_dev_{UNDEFINED_DEVICE};

  bool keep_graph_ = false;

  // graph_ belongs to a torch CUDAGraph (adopt_native_capture).
  bool adopted_native_ = false;
  std::vector<NativeGenerator> native_generators_;
  // Loaded graph's Foundry-owned RNG buffers.
  std::vector<LoadedRngBuffers> native_rng_;
  void native_rng_replay_prologue(cudaStream_t stream);
  void release_native_rng();

  std::vector<GraphNode> graph_nodes;
  std::vector<GraphDependency> graph_dependencies;

  // SAVE: kernel-node attribute query outcome of analyze_captured_graph, reported by save().
  struct AttrQueryStats {
    size_t kernel_nodes = 0;
    size_t unavailable_nodes = 0;  // CLUSTER_DIMENSION query failed: attrQueryAvailable=false
    std::map<int, std::pair<size_t, CUresult>> failures;  // attr id -> (count, first result)
  };
  AttrQueryStats attr_query_stats_;

  boost::json::object allocator_events_;
  bool saved_events_noted_ = false;  // SAVE: allocator_events_ noted as recorded (first save)

  struct LoadedGraphResources {
    std::vector<CUevent> created_events;
    std::vector<LoadedEvent> events;
    // CUDAGraph::load: event node handles by node index (on-demand graphs use
    // shared_exec->ordered_nodes).
    std::map<size_t, CUgraphNode> event_nodes;
    std::map<int, CUevent> bound_events;  // bind_events, re-applied on re-instantiate
    // Record a rebuilt event's node; the first sighting of event_id adds its entry.
    void note_event(int event_id, CUevent event, unsigned int flags, size_t node_idx, bool record);
  };
  // Apply bound_events to exec (no-op when nothing is bound).
  void apply_event_bindings(CUgraphExec exec);
  // bind_events on a shared exec in share mode (events already validated).
  void bind_shared_exec_events(const std::vector<std::pair<int, CUevent>>& events);
  std::unique_ptr<LoadedGraphResources> loaded_graph_resources_;

 public:
  // On-demand replay: this graph shares a template exec and updates
  // node params before each launch instead of owning its own exec.
  std::unique_ptr<OnDemandData> on_demand_data_;
};

}  // namespace foundry
