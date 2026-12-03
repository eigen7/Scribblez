#pragma once

// The .labels sidecar: the labeled turns of the companion .slog's games, each
// the search its agent made there (sim/labeled_turn_search.h,
// docs/plans/deep_bot.md, "A labeled turn's search"). The leaf trains on them:
// a belief-mode row per candidate, its target the mean over its deals, and a
// known-mode row per deal, with the deal's opponent leave. The rows' inputs
// are rebuilt by replaying the game to the turn and applying the candidate.
//
// The .slog writer writes it beside the .slog it belongs to, before it, from
// the searches its games' agents recorded (GameLogStorage::labels); a .slog
// whose games labeled no turn has none.
//
// File layout (little-endian, packed):
//   [LabelFileHeader                                      32 B]
//   per labeled turn, in game and turn order:
//     [LabelTurnHeader                                    32 B]
//     [LabelLeave x num_deals                         8 B each]  deal i's opponent leave
//     [LabelCandidate x num_candidates               24 B each]
//     [LabelWld x the sum of the candidates' deals   12 B each]  each candidate's in turn

#include "game/move.h"
#include "game/rack.h"
#include "sim/labeled_turn_search.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace scribblez {

// "LABL" in little-endian.
inline constexpr uint32_t kLabelMagic = 0x4C42414Cu;
inline constexpr uint16_t kLabelVersion = 1;
inline constexpr const char* kLabelExtension = ".labels";
inline constexpr size_t kLabelBindingSize = 16;

#pragma pack(push, 1)

struct LabelFileHeader {
  uint32_t magic;    // kLabelMagic
  uint16_t version;  // kLabelVersion
  uint16_t reserved;
  uint32_t num_games;  // of the companion .slog
  uint32_t num_turns;  // labeled
  // forgone_slog_binding of the companion .slog (data/forgone_play_log.h).
  char slog_binding[kLabelBindingSize];
};
static_assert(sizeof(LabelFileHeader) == 32, "LabelFileHeader must be 32 bytes");

struct LabelTurnHeader {
  uint32_t game;  // within the companion .slog
  uint32_t turn;  // the labeled turn's record index
  uint16_t num_candidates;
  uint16_t num_deals;  // the deals drawn; a candidate gets a prefix of them
  uint16_t best;       // LabeledSearch::best
  uint16_t first_deals;
  uint16_t plies;
  uint16_t ply_moves;
  float race_sigmas;
  uint32_t legal;       // LabeledSearch::legal
  uint32_t leaf_evals;  // LabeledSearch::leaf_evals
};
static_assert(sizeof(LabelTurnHeader) == 32, "LabelTurnHeader must be 32 bytes");

struct LabelLeave {
  uint8_t size;
  uint8_t tiles[RACK_SIZE];  // Tile codes; the first `size` are read
};
static_assert(sizeof(LabelLeave) == 8, "LabelLeave must be 8 bytes");

struct LabelCandidate {
  Move move;
  float greedy;  // SearchedCandidate::greedy
  uint16_t deals;
  uint16_t reserved;
};
static_assert(sizeof(LabelCandidate) == 24, "LabelCandidate must be 24 bytes");

struct LabelWld {
  float win;
  float draw;
  float loss;
};
static_assert(sizeof(LabelWld) == 12, "LabelWld must be 12 bytes");

#pragma pack(pop)

// The sidecar path of a .slog path.
std::string labels_path_of(const std::string& slog_path);

// A labeled turn, addressed in its .slog.
struct LabelEntry {
  uint32_t game = 0;
  uint32_t turn = 0;
  LabeledSearch search;
};

// Writes `entries`, in game and turn order, to `path` atomically, as the
// sidecar of a .slog of `num_games` games whose forgone_slog_binding is
// `slog_binding`.
void write_label_sidecar(const std::string& path, uint32_t num_games,
                         const std::string& slog_binding, std::span<const LabelEntry> entries);

// A whole .labels file, read and checked against its .slog.
class LabelSidecar {
 public:
  // Throws util::Exception naming `path` on a missing or truncated file, bad
  // magic or version, a game count or binding that differs from the .slog's
  // (`num_games` and its forgone_slog_binding, `slog_binding`), an entry
  // outside its games, or trailing bytes.
  LabelSidecar(const std::string& path, uint32_t num_games, const std::string& slog_binding);
  // The same, checked against the loaded .slog `slog`.
  LabelSidecar(const std::string& path, const char* slog);

  const std::vector<LabelEntry>& entries() const { return entries_; }

 private:
  std::vector<LabelEntry> entries_;
};

}  // namespace scribblez
