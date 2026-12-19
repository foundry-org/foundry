#pragma once

// Digest of a graph's dependency edges, the last part of the topology key
// (CUDAGraph::save).
//
// Header-only, no CUDA or torch: tests/unit compiles it with g++ alone.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace foundry {

// One edge: from, to (node indices), from_port, to_port, edge_type.
using EdgeRow = std::array<uint32_t, 5>;

// 64-bit FNV-1a over the sorted rows, every field as four little-endian bytes, in 16 hex
// digits: the same for every saved order of the edges and in every process.
inline std::string edge_digest(std::vector<EdgeRow> rows) {
  std::sort(rows.begin(), rows.end());
  uint64_t hash = 0xcbf29ce484222325ULL;
  for (const EdgeRow& row : rows) {
    for (uint32_t field : row) {
      for (int shift = 0; shift < 32; shift += 8) {
        hash ^= (field >> shift) & 0xff;
        hash *= 0x100000001b3ULL;
      }
    }
  }
  char hex[17];
  std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(hash));
  return hex;
}

}  // namespace foundry
