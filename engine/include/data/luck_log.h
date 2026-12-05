#pragma once

// The .luck sidecar: the luck of the companion .slog's refills
// (game/draw_luck.h; docs/plans/deep_bot_luck_correction.md), which a value
// network row subtracts from the game's result: every refill its input cannot
// show (luck_of_row). The .slog writer writes it beside the .slog, before it,
// from the luck its games rated (GameLogStorage::luck); a .slog whose games
// rated none has none.
//
// File layout (little-endian, packed):
//   [LuckFileHeader                                         32 B]
//   [LuckEntry x num_refills, in game and draw order        24 B each]
//
// A version 1 file, from before the draw network, holds LuckEntryV1s, which
// read as entries the network did not rate.

#include "game/draw_luck.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace scribblez {

// "LUCK" in little-endian.
inline constexpr uint32_t kLuckMagic = 0x4B43554Cu;
inline constexpr uint16_t kLuckVersion = 2;
inline constexpr const char* kLuckExtension = ".luck";
inline constexpr size_t kLuckBindingSize = 16;

#pragma pack(push, 1)

struct LuckFileHeader {
  uint32_t magic;    // kLuckMagic
  uint16_t version;  // kLuckVersion
  uint16_t reserved;
  uint32_t num_games;  // of the companion .slog
  uint32_t num_refills;
  // forgone_slog_binding of the companion .slog (data/forgone_play_log.h).
  char slog_binding[kLuckBindingSize];
};
static_assert(sizeof(LuckFileHeader) == 32, "LuckFileHeader must be 32 bytes");

struct LuckEntry {
  uint32_t game;  // within the companion .slog
  int32_t turn;   // the record the refill followed; -1 for an opening rack
  uint32_t drawer;
  uint32_t drawn;
  float baseline;  // WinTableDrawLuck's, from the drawer's side
  float network;   // the draw network's, from the drawer's side; NaN if it did not rate
};
static_assert(sizeof(LuckEntry) == 24, "LuckEntry must be 24 bytes");

struct LuckEntryV1 {
  uint32_t game;
  int32_t turn;
  uint32_t drawer;
  uint32_t drawn;
  float baseline;
};
static_assert(sizeof(LuckEntryV1) == 20, "LuckEntryV1 must be 20 bytes");

#pragma pack(pop)

// The sidecar path of a .slog path.
std::string luck_path_of(const std::string& slog_path);

// Writes `entries`, in game and draw order, to `path` atomically, as the
// sidecar of a .slog of `num_games` games whose forgone_slog_binding is
// `slog_binding`.
void write_luck_sidecar(const std::string& path, uint32_t num_games,
                        const std::string& slog_binding, std::span<const LuckEntry> entries);

// A .luck file, of either version. Throws util::Exception naming `path` on a
// missing or truncated file, bad magic or version, a binding that is not
// `slog`'s (a loaded .slog), or entries out of game order.
class LuckSidecar {
 public:
  LuckSidecar(const std::string& path, const char* slog);

  const LuckFileHeader& header() const { return header_; }
  // Game `g`'s refills, in draw order.
  std::span<const LuckEntry> game(uint32_t g) const;

 private:
  LuckFileHeader header_{};
  std::vector<LuckEntry> entries_;
  std::vector<uint32_t> first_;  // first_[g]: game g's first entry; one past the last
};

// The luck a value network row at record `turn`, moved by `mover`, subtracts
// from the game's result, from the mover's side: the refills its input cannot
// show, which are the mover's after `turn`, the opponent's before it (after
// turn - 1, or their opening rack), and every later one; the opponent's
// count against the mover. Each refill's baseline luck, or with `network` its
// network luck where the network rated it.
float luck_of_row(std::span<const LuckEntry> refills, int turn, int mover, bool network = false);

}  // namespace scribblez
