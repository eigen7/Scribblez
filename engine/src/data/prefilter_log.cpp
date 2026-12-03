#include "data/prefilter_log.h"

#include "data/sidecar_io.h"
#include "util/exception.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace scribblez {

std::string prefilter_path_of(const std::string& slog_path) {
  return std::filesystem::path(slog_path).replace_extension(kPrefilterExtension).string();
}

void write_prefilter_sidecar(const std::string& path, uint32_t num_games,
                             const std::string& slog_binding,
                             std::span<const PrefilterEntry> entries) {
  PrefilterFileHeader h{};
  h.magic = kPrefilterMagic;
  h.version = kPrefilterVersion;
  h.num_games = num_games;
  h.num_turns = uint32_t(entries.size());
  std::memcpy(h.slog_binding, slog_binding.data(),
              std::min(slog_binding.size(), kPrefilterBindingSize));
  for (size_t k = 0; k < kPrefilterKs.size(); ++k) h.ks[k] = uint16_t(kPrefilterKs[k]);
  std::vector<char> buf;
  append_bytes(&buf, &h, sizeof(h));
  append_bytes(&buf, entries.data(), entries.size_bytes());
  write_atomically(path, buf);
}

PrefilterSidecar::PrefilterSidecar(const std::string& path) {
  const std::string context = "PrefilterSidecar: " + path;
  std::ifstream in(path, std::ios::binary);
  if (!in) throw util::Exception("{}: cannot open", context);
  const std::vector<char> buf{std::istreambuf_iterator<char>(in), {}};
  size_t off = 0;
  std::memcpy(&header, take_bytes(buf, &off, sizeof(header), context), sizeof(header));
  if (header.magic != kPrefilterMagic) throw util::Exception("{}: bad magic", context);
  if (header.version != kPrefilterVersion)
    throw util::Exception("{}: version {}, expected {}", context, header.version,
                          kPrefilterVersion);
  for (size_t k = 0; k < kPrefilterKs.size(); ++k)
    if (header.ks[k] != kPrefilterKs[k]) throw util::Exception("{}: other cutoffs", context);
  if (buf.size() != sizeof(header) + size_t(header.num_turns) * sizeof(PrefilterEntry))
    throw util::Exception("{}: body does not match its header", context);
  entries.resize(header.num_turns);
  std::memcpy(entries.data(), buf.data() + off, entries.size() * sizeof(PrefilterEntry));
}

}  // namespace scribblez
