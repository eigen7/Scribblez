#pragma once

// The cross-checks a move changes (docs/plans/deep_bot_action_values.md, "The
// cross-check gap"): the squares, empty after the move, whose
// CrossCheckMasks entry on either axis differs between the position before
// the move and after it. Their masks, with the position's own, are what the
// value network's cross-check planes of the move's afterstate hold beyond what
// the move itself says. A play of K tiles changes at most 2K + 2 squares,
// each on one axis: the squares just past each placed tile's perpendicular
// run, and the two just past the main word.

#include "game/board.h"
#include "game/move.h"
#include "game/tile.h"

#include <array>
#include <bitset>
#include <cstdint>

namespace scribblez {

struct CrossCheckChange {
  int cell = 0;  // row * BOARD_SIZE + column, in the board's frame
  int axis = 0;  // 0: CrossCheckMasks::horizontal, 1: CrossCheckMasks::vertical
  uint32_t before = 0;
  uint32_t after = 0;

  bool operator==(const CrossCheckChange&) const = default;
};

struct CrossCheckChanges {
  static constexpr int kMax = 2 * RACK_SIZE + 2;

  std::array<CrossCheckChange, kMax> changes{};
  int size = 0;  // in (axis, cell) order
};

// Finds a position's moves' changes on its own copy of the board, by placing
// each move with Board::apply's incremental cache update and taking it back.
class CrossCheckChangeFinder {
 public:
  // `board` must carry its move-generation caches.
  explicit CrossCheckChangeFinder(const Board& board);

  // `move`'s changes, in the board's frame; none for an exchange or a pass.
  CrossCheckChanges find(const Move& move);

 private:
  // Records the change at the cache entry `idx` of view `view`, whose mask
  // before the move was `before`, if it is one.
  void record(int view, int idx, uint32_t before, CrossCheckChanges& out) const;

  Board board_;
  BoardUndo undo_;
  std::bitset<2 * BOARD_SIZE * BOARD_SIZE> seen_;
};

}  // namespace scribblez
