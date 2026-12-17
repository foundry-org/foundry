// CPU driver for include/ParamPatch.h (tests/unit/test_param_patch.py).
//   param_patch_driver <in.cugraph> <out> [file kernel param offset width value expect node]...
// file "-" = every file. Applies the patches to the file's bytes as read_binary_graph_file
// does and prints "OK <words written>" (writing the bytes to <out>) or "THROW <message>".
#include "ParamPatch.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 3 || (argc - 3) % 8 != 0) {
    std::fprintf(stderr, "usage: %s in out [file kernel param offset width value expect node]...\n",
                 argv[0]);
    return 2;
  }
  try {
    std::vector<foundry::ParamPatch> patches;
    for (int i = 3; i < argc; i += 8) {
      foundry::ParamPatch p;
      p.graph_file = std::string(argv[i]) == "-" ? "" : argv[i];
      p.kernel = argv[i + 1];
      p.param = static_cast<uint32_t>(std::stoul(argv[i + 2]));
      p.offset = static_cast<uint32_t>(std::stoul(argv[i + 3]));
      p.width = static_cast<uint32_t>(std::stoul(argv[i + 4]));
      p.value = std::stoull(argv[i + 5]);
      p.expect = std::stoull(argv[i + 6]);
      p.node = std::stoll(argv[i + 7]);
      patches.push_back(p);
    }
    const foundry::param_patch::PatchSet set(std::move(patches));
    std::ifstream in(argv[1], std::ios::binary);
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
    const size_t words = set.apply(argv[1], data);
    std::ofstream(argv[2], std::ios::binary)
        .write(reinterpret_cast<const char*>(data.data()),
               static_cast<std::streamsize>(data.size()));
    std::printf("OK %zu\n", words);
  } catch (const std::exception& e) {
    std::printf("THROW %s\n", e.what());
  }
  return 0;
}
