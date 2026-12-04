#include "data/luck_log.h"

#include "data/binary_log.h"
#include "data/forgone_play_log.h"
#include "data/sidecar_io.h"
#include "util/exception.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace scribblez {

std::string luck_path_of(const std::string& slog_path) {
  return std::filesystem::path(slog_path).replace_extension(kLuckExtension).string();
}

void write_luck_sidecar(const std::string& path, uint32_t num_games,
                        const std::string& slog_binding, std::span<const LuckEntry> entries) {
  LuckFileHeader h{};
  h.magic = kLuckMagic;
  h.version = kLuckVersion;
  h.num_games = num_games;
  h.num_refills = uint32_t(entries.size());
  std::memcpy(h.slog_binding, slog_binding.data(), std::min(slog_binding.size(), kLuckBindingSize));
  std::vector<char> buf;
  append_bytes(&buf, &h, sizeof(h));
  append_bytes(&buf, entries.data(), entries.size_bytes());
  write_atomically(path, buf);
}

LuckSidecar::LuckSidecar(const std::string& path, const char* slog) {
  const std::string context = "LuckSidecar: " + path;
  std::ifstream in(path, std::ios::binary);
  if (!in) throw util::Exception("{}: cannot open", context);
  const std::vector<char> buf{std::istreambuf_iterator<char>(in), {}};
  size_t off = 0;
  std::memcpy(&header_, take_bytes(buf, &off, sizeof(header_), context), sizeof(header_));
  if (header_.magic != kLuckMagic) throw util::Exception("{}: bad magic", context);
  if (header_.version != kLuckVersion)
    throw util::Exception("{}: version {}, expected {}", context, header_.version, kLuckVersion);
  const auto* slog_header = reinterpret_cast<const binlog::FileHeader*>(slog);
  const std::string binding = forgone_slog_binding(slog);
  if (header_.num_games != slog_header->num_games ||
      std::memcmp(header_.slog_binding, binding.data(), std::min(binding.size(), kLuckBindingSize)))
    throw util::Exception("{}: not the sidecar of its .slog", context);
  if (buf.size() != sizeof(header_) + size_t(header_.num_refills) * sizeof(LuckEntry))
    throw util::Exception("{}: body does not match its header", context);
  entries_.resize(header_.num_refills);
  std::memcpy(entries_.data(), buf.data() + off, entries_.size() * sizeof(LuckEntry));
  first_.assign(size_t(header_.num_games) + 1, 0);
  for (size_t i = 0; i < entries_.size(); ++i) {
    const uint32_t g = entries_[i].game;
    if (g >= header_.num_games || (i > 0 && g < entries_[i - 1].game))
      throw util::Exception("{}: entries out of game order", context);
    ++first_[size_t(g) + 1];
  }
  for (size_t g = 0; g < header_.num_games; ++g) first_[g + 1] += first_[g];
}

std::span<const LuckEntry> LuckSidecar::game(uint32_t g) const {
  return {entries_.data() + first_[g], entries_.data() + first_[size_t(g) + 1]};
}

float luck_of_row(std::span<const LuckEntry> refills, int turn, int mover) {
  float out = 0.0f;
  for (const LuckEntry& e : refills) {
    const bool own = int(e.drawer) == mover;
    // The mover's own refills before `turn` built the rack its row shows.
    if (e.turn < turn - 1 || (e.turn == turn - 1 && own)) continue;
    out += own ? e.baseline : -e.baseline;
  }
  return out;
}

}  // namespace scribblez
