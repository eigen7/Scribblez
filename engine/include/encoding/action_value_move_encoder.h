#pragma once

// A legal move as the action-value network's head reads it
// (docs/plans/deep_bot_action_values.md, "The network"): kFloats floats.
//
//   each of RACK_SIZE tile slots, in the move's glyph order:
//     its board cell, row * 15 + column, in the frame of the board it is
//       encoded against; -1 for an exchanged tile or an empty slot
//     its Glyph code: 1-26 a natural letter, 27-52 a blank as a letter, an
//       exchange's tiles as Glyph::exchanging gives them; 0 for an empty slot
//   the move's score / kScoreScale
//   its leave's static value / ValueNetInputEncoder::kLeaveValueScale
//   1 for an exchange, else 0
//
// The tiles a move uses from the rack follow from its glyphs
// (Glyph::rack_tile), so the network computes the leave as the rack, which
// its input holds, less them.

#include "game/move.h"
#include "game/rack.h"

namespace scribblez {

class LeaveValues;

struct ActionValueMoveEncoder {
  static constexpr int kSquare0 = 0;
  static constexpr int kGlyph0 = kSquare0 + RACK_SIZE;
  static constexpr int kScore = kGlyph0 + RACK_SIZE;
  static constexpr int kLeaveValue = kScore + 1;
  static constexpr int kExchange = kLeaveValue + 1;
  static constexpr int kFloats = kExchange + 1;  // 17

  static constexpr float kScoreScale = 100.0f;

  // Writes kFloats into `out` for `move`, a play or an exchange from `rack`,
  // in the frame of the board it was generated against (Move::transposed).
  static void encode(const Move& move, const Rack& rack, const LeaveValues& leave_values,
                     float* out);
};

}  // namespace scribblez
