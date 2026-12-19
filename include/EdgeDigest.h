#pragma once

// Digest of a graph's dependency edges, the last part of the topology key
// (CUDAGraph::save).
//
// Header-only, no CUDA or torch: tests/unit compiles it with g++ and the Boost headers.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "Crc64.h"

namespace foundry {

// One edge: from, to (node indices), from_port, to_port, edge_type.
using EdgeRow = std::array<uint32_t, 5>;

// CRC-64 (Crc64.h, the one the hook uses for module binaries) over the sorted rows, every
// field as four little-endian bytes, in 16 hex digits: the same for every saved order of
// the edges and in every process.
inline std::string edge_digest(std::vector<EdgeRow> rows) {
  std::sort(rows.begin(), rows.end());
  std::vector<uint8_t> bytes;
  bytes.reserve(rows.size() * 5 * 4);
  for (const EdgeRow& row : rows) {
    for (uint32_t field : row) {
      for (int shift = 0; shift < 32; shift += 8) {
        bytes.push_back(static_cast<uint8_t>(field >> shift));
      }
    }
  }
  char hex[17];
  std::snprintf(hex, sizeof(hex), "%016llx",
                static_cast<unsigned long long>(crc64(bytes.data(), bytes.size())));
  return hex;
}

}  // namespace foundry
