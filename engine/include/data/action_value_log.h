#pragma once

// The .actionvalues sidecar: at a few turns of each game of the companion
// .slog, every legal move the mover had, each with the value network's value
// of its afterstate in belief mode, the action-value network's labels
// (docs/plans/deep_bot_action_values.md, "Labels"). The belief is the one the
// .slog's .belief sidecar holds for the turn, which the training row's input
// reads too, so label and input share it.
//
// File layout (little-endian; every field falls at its natural alignment, so
// the structs need no packing and the loaded file is read in place):
//   [ActionValueFileHeader                                      96 B]
//   [ActionValueTurn x num_turns, in game and turn order          16 B each]
//   [ActionValueMove x num_moves, each turn's run at its first_move 20 B each]
//
// A turn's moves are in move generation order, in the board's natural frame.

#include "game/move.h"
#include "nn/onnx_metadata.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace scribblez {

// "AVAL" in little-endian.
inline constexpr uint32_t kActionValueMagic = 0x4C415641u;
inline constexpr uint16_t kActionValueVersion = 1;
inline constexpr const char* kActionValueExtension = ".actionvalues";
inline constexpr size_t kActionValueHashSize = 16;
inline constexpr size_t kActionValueTagSize = 32;

struct ActionValueFileHeader {
  uint32_t magic;    // kActionValueMagic
  uint16_t version;  // kActionValueVersion
  uint16_t reserved;
  uint32_t num_games;  // of the companion .slog
  uint32_t num_turns;
  uint64_t num_moves;
  // The value network's identity (nn::ModelIdentity).
  char model_hash[kActionValueHashSize];
  char model_tag[kActionValueTagSize];
  int32_t model_generation;
  int32_t model_format_version;
  // forgone_slog_binding of the companion .slog.
  char slog_binding[kActionValueHashSize];
};
static_assert(sizeof(ActionValueFileHeader) == 96, "ActionValueFileHeader must be 96 bytes");

struct ActionValueTurn {
  uint32_t game;  // within the companion .slog
  uint16_t turn;  // the record index
  uint16_t num_moves;
  uint64_t first_move;  // index into the move table
};
static_assert(sizeof(ActionValueTurn) == 16, "ActionValueTurn must be 16 bytes");

struct ActionValueMove {
  Move move;
  float value;  // P(win) + P(draw) / 2 from the mover's side
};
static_assert(sizeof(ActionValueMove) == 20, "ActionValueMove must be 20 bytes");

// The sidecar path of a .slog path.
std::string action_value_path_of(const std::string& slog_path);

// One labeled turn as the writer takes it.
struct LabeledTurn {
  uint32_t game = 0;
  int turn = 0;
  std::vector<ActionValueMove> moves;
};

// Writes `turns`, in game and turn order, to `path` atomically, as the
// sidecar of a .slog of `num_games` games whose forgone_slog_binding is
// `slog_binding`, labeled by the value network `model`. Throws
// util::Exception for a turn of more than UINT16_MAX moves.
void write_action_value_sidecar(const std::string& path, uint32_t num_games,
                                const std::string& slog_binding, const nn::ModelIdentity& model,
                                std::span<const LabeledTurn> turns);

// The header and turn table of the .actionvalues file at `path`, checked
// against its .slog's game count and binding, without the move table: what a
// data loader indexes its rows by before it loads any body. Throws
// util::Exception naming `path` on a missing or truncated file, bad magic or
// version, or a game count or binding that differs.
std::vector<ActionValueTurn> read_action_value_turns(const std::string& path, uint32_t num_games,
                                                     const std::string& slog_binding);

// A whole .actionvalues file in memory, checked against its .slog.
class ActionValueSidecar {
 public:
  // Throws as read_action_value_turns does, and for a move table that does
  // not match the header.
  ActionValueSidecar(const std::string& path, const char* slog);

  nn::ModelIdentity identity() const;
  std::span<const ActionValueTurn> turns() const;
  // The moves of the `i`-th turn of turns().
  std::span<const ActionValueMove> moves(size_t i) const;
  // The index in turns() of game `game`'s turn `turn`; throws util::Exception
  // if the sidecar does not label it.
  size_t find(uint32_t game, int turn) const;

  size_t bytes() const { return bytes_.size(); }

 private:
  const ActionValueFileHeader& header() const;

  std::string path_;
  std::vector<char> bytes_;
};

}  // namespace scribblez
