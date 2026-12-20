// CPU driver for include/EdgeDigest.h (tests/unit/test_graph_manifest.py).
// Build: g++ -std=c++17 -I include -I third_party/boost (Crc64.h uses Boost.CRC).
//   edge_digest_driver [from,to,from_port,to_port,edge_type]...
// Prints the digest CUDAGraph::save appends to the topology key for these edges.
#include "EdgeDigest.h"

#include <cstdio>
#include <vector>

int main(int argc, char** argv) {
  std::vector<foundry::EdgeRow> rows;
  for (int i = 1; i < argc; ++i) {
    foundry::EdgeRow row;
    if (std::sscanf(argv[i], "%u,%u,%u,%u,%u", &row[0], &row[1], &row[2], &row[3], &row[4]) != 5) {
      std::fprintf(stderr, "usage: %s [from,to,from_port,to_port,edge_type]...\n", argv[0]);
      return 2;
    }
    rows.push_back(row);
  }
  std::printf("%s\n", foundry::edge_digest(std::move(rows)).c_str());
  return 0;
}
