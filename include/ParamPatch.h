#pragma once

// Kernel-parameter patches applied when LOAD reads a .cugraph.
//
// One archive directory can serve several ranks of a world when their graphs
// differ only in a few kernel-parameter words (an all-to-all kernel's rank
// argument). The process installs patches (set_param_patches) before its graph
// loads start; read_binary_graph_file then writes each rank's words into the
// bytes it read, before any node (template, member, on-demand, prewarm) is
// built from them. No file is written.
//
// Every write is checked first: the site must exist, be in a kernel whose name
// contains the patch's `kernel`, and hold `expect` (the value the archive's rank
// has there). Any failed check throws std::runtime_error: the LOAD fails rather
// than replay another rank's word or overwrite another argument. All checks of a
// file run before its first write.
//
// Header-only, no CUDA or torch: tests/unit compiles it with g++ alone.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "BinaryGraphFormat.h"

namespace foundry {

struct ParamPatch {
  std::string graph_file;  // basename of the .cugraph it applies to; "" = every file
  std::string kernel;      // the node's function name must contain this
  uint32_t param = 0;      // parameter index
  uint32_t offset = 0;     // byte offset in the parameter
  uint32_t width = 0;      // 1, 2, 4 or 8 bytes, little endian
  uint64_t value = 0;      // written at the site
  uint64_t expect = 0;     // what the site must hold before the write
  int64_t node = -1;       // node index in the file; -1 = every kernel node whose name matches
};

// Install `patches` for every .cugraph read from now on (an empty list removes
// them). Call before the graph loads (and the exec-pool prewarm) start.
void set_param_patches(std::vector<ParamPatch> patches);
bool param_patches_active();
// (files patched, words written) since the last set_param_patches.
std::pair<uint64_t, uint64_t> param_patch_counts();

namespace param_patch {

[[noreturn]] inline void refuse(const std::string& path, const std::string& why) {
  throw std::runtime_error("[foundry] param patch refused for " + path + ": " + why);
}

inline std::string basename_of(const std::string& path) {
  const size_t slash = path.find_last_of('/');
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

class PatchSet {
 public:
  explicit PatchSet(std::vector<ParamPatch> patches) {
    for (auto& p : patches) {
      if (p.width != 1 && p.width != 2 && p.width != 4 && p.width != 8)
        throw std::runtime_error("[foundry] param patch: width " + std::to_string(p.width) +
                                 " is not 1, 2, 4 or 8");
      if (p.width < 8 && ((p.value >> (8 * p.width)) != 0 || (p.expect >> (8 * p.width)) != 0))
        throw std::runtime_error("[foundry] param patch: value or expect does not fit " +
                                 std::to_string(p.width) + " bytes");
      if (p.node < -1)
        throw std::runtime_error("[foundry] param patch: node " + std::to_string(p.node));
      by_file_[p.graph_file].push_back(std::move(p));
      ++size_;
    }
  }
  size_t size() const { return size_; }

  // Patch the bytes of one .cugraph (its whole file, header validated). The
  // patches of its basename and those for every file apply. Returns the number
  // of words written; throws (data unchanged) when a check fails.
  size_t apply(const std::string& path, std::vector<uint8_t>& data) const {
    namespace bf = binary_format;
    const auto own = by_file_.find(basename_of(path));
    const auto every = by_file_.find("");
    if (own == by_file_.end() && every == by_file_.end())
      return 0;

    // The sections the patches read; the writer stores each at index == type.
    if (data.size() < sizeof(bf::FileHeader))
      refuse(path, "is shorter than a header");
    bf::FileHeader h;
    std::memcpy(&h, data.data(), sizeof(h));
    const size_t dir_end =
        sizeof(bf::FileHeader) + size_t{h.num_sections} * sizeof(bf::SectionEntry);
    if (h.num_sections <= bf::SECTION_ARG_BUFFER_DATA || dir_end > data.size())
      refuse(path, "the section table is truncated");
    auto section = [&](bf::SectionType t) {
      bf::SectionEntry s;
      std::memcpy(&s, data.data() + sizeof(bf::FileHeader) + t * sizeof(bf::SectionEntry),
                  sizeof(s));
      if (s.section_type != t || s.offset > data.size() || s.size > data.size() - s.offset)
        refuse(path, "section " + std::to_string(t) + " is out of range");
      return s;
    };
    const bf::SectionEntry strings = section(bf::SECTION_STRING_TABLE);
    const bf::SectionEntry nodes = section(bf::SECTION_NODE_TABLE);
    const bf::SectionEntry index = section(bf::SECTION_KERNEL_PARAM_INDEX);
    const bf::SectionEntry params = section(bf::SECTION_KERNEL_PARAM_DATA);
    const bf::SectionEntry args = section(bf::SECTION_ARG_BUFFER_DATA);
    const size_t n = h.num_nodes;
    if (nodes.size / sizeof(bf::BinNodeEntry) < n)
      refuse(path, "the node table is truncated");

    struct Write {
      size_t at;
      uint32_t width;
      uint64_t value;
    };
    std::vector<Write> writes;
    auto node_entry = [&](size_t i) {
      bf::BinNodeEntry e;
      std::memcpy(&e, data.data() + nodes.offset + i * sizeof(bf::BinNodeEntry), sizeof(e));
      return e;
    };
    auto name_of = [&](size_t i, const bf::BinKernelNode& k) {
      if (k.function_name_offset > strings.size ||
          k.function_name_length > strings.size - k.function_name_offset)
        refuse(path, "node " + std::to_string(i) + ": function name out of range");
      return std::string_view(
          reinterpret_cast<const char*>(data.data()) + strings.offset + k.function_name_offset,
          k.function_name_length);
    };
    // Check one site of kernel node i and queue its write.
    auto site = [&](size_t i, const bf::BinKernelNode& k, const ParamPatch& p) {
      const std::string where = "node " + std::to_string(i) + " (" + p.kernel + ") param " +
                                std::to_string(p.param) + " +" + std::to_string(p.offset);
      const size_t at_index =
          size_t{k.param_index_offset} + size_t{p.param} * sizeof(bf::BinParamEntry);
      if (p.param >= k.num_params || at_index + sizeof(bf::BinParamEntry) > index.size)
        refuse(path, where + ": no such parameter (" + std::to_string(k.num_params) + " params)");
      bf::BinParamEntry pe;
      std::memcpy(&pe, data.data() + index.offset + at_index, sizeof(pe));
      // A kernel launched with an argument buffer keeps its parameters in that buffer, and its
      // index entries are offsets into the buffer, not into the param-data section.
      size_t block = params.offset, block_size = params.size;
      if (k.arg_buffer_offset != 0xFFFFFFFFu) {
        if (k.arg_buffer_offset > args.size || k.arg_buffer_size > args.size - k.arg_buffer_offset)
          refuse(path, where + ": argument buffer out of range");
        block = args.offset + k.arg_buffer_offset;
        block_size = k.arg_buffer_size;
        // An extra-style launch (e.g. NCCL) can store only a prefix of its final
        // parameter. A patch must fit both the declaration and the stored bytes.
        if (p.param == k.num_params - 1 && pe.data_offset < block_size)
          pe.size = std::min<size_t>(pe.size, block_size - pe.data_offset);
      }
      if (size_t{p.offset} + p.width > pe.size || pe.data_offset > block_size ||
          pe.size > block_size - pe.data_offset)
        refuse(path, where + ": out of range (param is " + std::to_string(pe.size) + " bytes)");
      const size_t at = block + pe.data_offset + p.offset;
      uint64_t have = 0;
      std::memcpy(&have, data.data() + at, p.width);  // little endian
      if (have != p.expect)
        refuse(path, where + ": holds " + std::to_string(have) + ", expected " +
                         std::to_string(p.expect));
      writes.push_back({at, p.width, p.value});
    };
    auto run = [&](const std::vector<ParamPatch>& list) {
      for (const auto& p : list) {
        if (p.node >= 0) {
          const size_t i = static_cast<size_t>(p.node);
          if (i >= n)
            refuse(path, "node " + std::to_string(i) + " (" + p.kernel + "): the file has " +
                             std::to_string(n) + " nodes");
          const bf::BinNodeEntry e = node_entry(i);
          if (e.type != bf::NODE_KERNEL)
            refuse(path, "node " + std::to_string(i) + " (" + p.kernel + ") is not a kernel node");
          if (name_of(i, e.kernel).find(p.kernel) == std::string_view::npos)
            refuse(path, "node " + std::to_string(i) + " is " + std::string(name_of(i, e.kernel)) +
                             ", not " + p.kernel);
          site(i, e.kernel, p);
          continue;
        }
        for (size_t i = 0; i < n; ++i) {
          const bf::BinNodeEntry e = node_entry(i);
          if (e.type == bf::NODE_KERNEL &&
              name_of(i, e.kernel).find(p.kernel) != std::string_view::npos)
            site(i, e.kernel, p);
        }
      }
    };
    if (own != by_file_.end())
      run(own->second);
    if (every != by_file_.end())
      run(every->second);
    if (writes.empty())
      return 0;
    // LOAD builds the template of a file without every kernel attribute from its JSON twin,
    // which these writes do not reach.
    if (!(h.flags & bf::FLAG_COMPLETE_KERNEL_ATTRS))
      refuse(path, "its template would be built from the JSON copy (incomplete kernel attributes)");
    std::sort(writes.begin(), writes.end(),
              [](const Write& a, const Write& b) { return a.at < b.at; });
    for (size_t i = 1; i < writes.size(); ++i)
      if (writes[i - 1].at + writes[i - 1].width > writes[i].at)
        refuse(path, "two patches write byte " + std::to_string(writes[i].at));
    for (const auto& w : writes)
      std::memcpy(data.data() + w.at, &w.value, w.width);  // little endian
    return writes.size();
  }

 private:
  std::unordered_map<std::string, std::vector<ParamPatch>> by_file_;
  size_t size_ = 0;
};

}  // namespace param_patch
}  // namespace foundry
