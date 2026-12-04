#pragma once

// The .prefilter sidecar: the prefilter records (agent/prefilter_turn.h) of
// the companion .slog's turns, for the prefilter research (docs/plans/
// deep_bot.md, "The prefilter as research"), which runs over them apart from
// training. The .slog writer writes it beside the .slog, before it, from the
// records its games' agents made (GameLogStorage::prefilter); a .slog whose
// games made none has none.
//
// File layout (little-endian, packed):
//   [PrefilterFileHeader                                   44 B]
//   [PrefilterEntry x num_turns, in game and turn order    48 B each]

#include "agent/prefilter_turn.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace scribblez {

// "PFLT" in little-endian.
inline constexpr uint32_t kPrefilterMagic = 0x544C4650u;
inline constexpr uint16_t kPrefilterVersion = 2;
inline constexpr const char* kPrefilterExtension = ".prefilter";
inline constexpr size_t kPrefilterBindingSize = 16;

#pragma pack(push, 1)

struct PrefilterFileHeader {
  uint32_t magic;    // kPrefilterMagic
  uint16_t version;  // kPrefilterVersion
  uint16_t reserved;
  uint32_t num_games;  // of the companion .slog
  uint32_t num_turns;
  // forgone_slog_binding of the companion .slog (data/forgone_play_log.h).
  char slog_binding[kPrefilterBindingSize];
  std::array<uint16_t, kPrefilterKs.size()> ks;  // kPrefilterKs, which the shortfalls are at
  uint16_t reserved2;
};
static_assert(sizeof(PrefilterFileHeader) == 44, "PrefilterFileHeader must be 44 bytes");

struct PrefilterEntry {
  uint32_t game;  // within the companion .slog
  uint32_t turn;  // the record index
  uint32_t bag;   // tiles in the bag before the turn
  uint32_t legal;
  uint32_t valued;
  uint32_t best_rank;
  std::array<float, kPrefilterKs.size()> shortfall;
  uint32_t exploring;  // 1 for an exploratory move
};
static_assert(sizeof(PrefilterEntry) == 48, "PrefilterEntry must be 48 bytes");

#pragma pack(pop)

// The sidecar path of a .slog path.
std::string prefilter_path_of(const std::string& slog_path);

// Writes `entries`, in game and turn order, to `path` atomically, as the
// sidecar of a .slog of `num_games` games whose forgone_slog_binding is
// `slog_binding`.
void write_prefilter_sidecar(const std::string& path, uint32_t num_games,
                             const std::string& slog_binding,
                             std::span<const PrefilterEntry> entries);

// A whole .prefilter file. Throws util::Exception naming `path` on a missing
// or truncated file, bad magic or version, other cutoffs than kPrefilterKs,
// or a body that does not match its header.
struct PrefilterSidecar {
  explicit PrefilterSidecar(const std::string& path);

  PrefilterFileHeader header{};
  std::vector<PrefilterEntry> entries;
};

}  // namespace scribblez
