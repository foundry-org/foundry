#ifndef HOOK_H
#define HOOK_H

#include <cuda.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <boost/json.hpp>
#undef cuGetProcAddress
#undef cuCtxCreate
#undef cuMemAlloc
#undef cuMemAllocPitch
#undef cuMemFree

#ifdef __cplusplus
extern "C" {
#endif

CUresult cuGetProcAddress(const char* symbol, void** pfn, int cudaVersion, cuuint64_t flags);

#ifdef __cplusplus
}

namespace foundry {

bool set_allocation_region(void* base, size_t size);
void stop_allocation_region();
void resume_allocation_region();
bool allocation_region_enabled();

// RAII: temporarily route allocations to the ordinary CUDA allocator
// instead of the tracked VMM region (no cursor movement). Restores the
// prior enabled state, so it nests safely and is a no-op when no region
// is active on the calling thread.
class SuspendAllocationRegion {
 public:
  SuspendAllocationRegion() : was_enabled_(allocation_region_enabled()) {
    if (was_enabled_) {
      stop_allocation_region();
    }
  }
  ~SuspendAllocationRegion() {
    if (was_enabled_) {
      resume_allocation_region();
    }
  }
  SuspendAllocationRegion(const SuspendAllocationRegion&) = delete;
  SuspendAllocationRegion& operator=(const SuspendAllocationRegion&) = delete;

 private:
  bool was_enabled_;
};
// LOAD-side preallocation of the span the cursor replays through: contiguous
// (preallocate_region) or only the ranges that were still live at the end of
// SAVE (preallocate_ranges, from get_live_region_ranges). Allocations that land
// in an unbacked hole of the span are backed on demand.
bool preallocate_region(size_t size);
std::vector<std::pair<size_t, size_t>> get_live_region_ranges();
// (offset, size) of every address reservation carved from this thread's
// region and not yet freed (cuMemAddressReserve under 2 GiB: torch symmetric
// memory, FlashInfer all-reduce workspaces). Their owners map them, so they
// are not allocations and not in get_live_region_ranges.
std::vector<std::pair<size_t, size_t>> get_carved_region_ranges();
bool preallocate_ranges(const std::vector<std::pair<size_t, size_t>>& ranges, size_t end_offset);
// Like preallocate_ranges, but keeps the span already mapped (and the memory
// carved from it) and grows it to end_offset; the new ranges start at the
// cursor. A LOAD maps in steps, each right before the allocations that need it.
bool extend_preallocation(const std::vector<std::pair<size_t, size_t>>& ranges, size_t end_offset);
void free_preallocated_region();
size_t get_current_alloc_offset();
void set_current_alloc_offset(size_t offset);
void set_pack_fatbins_on_exit(bool enabled);
void pack_fatbins_to_folder(const std::string& folder_path);
void set_skip_fatbin_processing(bool enabled);
void set_nvshmem_auto_init(bool enabled);
int init_nvshmem_for_loaded_modules();

void start_hook_record();
void end_hook_record();
void clear_hook_events();
boost::json::object save_hook_events_to_json();
// SAVE, when a graph is saved: its window's alloc/free events update the set that
// recorded_allocation_contains() answers from (saved graphs only, in save order = LOAD order).
void note_saved_hook_events(const boost::json::object& events_obj);
// SAVE and LOAD alike: a driver allocation made outside any record window at a program point
// both execute (foundry.graph.reserve_rng_pool) counts as recorded.
void note_reserved_allocation(uint64_t ptr, size_t size);
// LOAD: map a graph's recorded allocations at SAVE's addresses. Returns why it
// cannot (the region cursor is already past the graph's start), else empty.
std::string replay_hook_events_from_json(const boost::json::object& events_obj);
// [addr, addr+len) lies inside one driver allocation that a closed record window
// recorded in saved graphs' windows (SAVE) or replay_hook_events_from_json made (LOAD), not freed
// since.
bool recorded_allocation_contains(uint64_t addr, size_t len);

std::variant<CUfunction, CUkernel> query_function_handle(uint64_t binary_hash,
                                                         const std::string& function_name);
uint64_t query_binary_hash(std::variant<CUmodule, CUlibrary> handle);
void mark_binary_used(uint64_t binary_hash);
// Flags the application created `event` with; false for an event the hook did
// not see created (or that was destroyed since).
bool query_event_flags(CUevent event, unsigned int* flags);
void load_cuda_modules_and_libraries(const std::string& archive_dir);

}  // namespace foundry
#endif

#endif
