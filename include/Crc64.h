#pragma once

// The CRC-64 Foundry uses for content hashes: the hash of a module binary in the hook
// (csrc/hook.cpp compute_hash) and the digest of a graph's dependency edges in the
// topology key (EdgeDigest.h).
//
// CRC-64/XZ: polynomial 0x42F0E1EBA9EA3693, initial value and final xor all ones, input
// and output reflected. crc64("123456789", 9) == 0x995DC9BBDF1939FA.
//
// Header-only, Boost.CRC only (no CUDA or torch).

#include <boost/crc.hpp>

#include <cstddef>
#include <cstdint>

namespace foundry {

inline uint64_t crc64(const void* data, size_t size) {
  boost::crc_optimal<64, 0x42F0E1EBA9EA3693ULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL, true,
                     true>
      crc;
  crc.process_bytes(data, size);
  return crc.checksum();
}

}  // namespace foundry
