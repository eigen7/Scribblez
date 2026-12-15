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
//   each of kCrossCheckSlots slots, the move's cross-check changes
//   (encoding/cross_check_changes.h) in their order, then empty slots:
//     the square's board cell, as a tile slot's; -1 for an empty slot
//     the axis: 0 horizontal, 1 vertical
//     the square's mask before the move, then after it, each as kMaskChunks
//       chunks of kMaskChunkBits bits from bit 0, each chunk's value as a
//       float; 0s for an empty slot
//
// A mask is chunked so that every chunk is an integer FP16 holds exactly
// (up to 2048): the network unpacks the bits with floor arithmetic, under
// TensorRT's FP16 as under PyTorch, and a row is 6 floats a square rather
// than 52.
//
// The tiles a move uses from the rack follow from its glyphs
// (Glyph::rack_tile), so the network computes the leave as the rack, which
// its input holds, less them.

#include "encoding/cross_check_changes.h"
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
  static constexpr int kCrossCheck0 = kExchange + 1;

  // Within a cross-check slot.
  static constexpr int kMaskChunkBits = 9;
  static constexpr int kMaskChunks = 3;  // 26 letters
  static constexpr int kSlotCell = 0;
  static constexpr int kSlotAxis = kSlotCell + 1;
  static constexpr int kSlotBefore0 = kSlotAxis + 1;
  static constexpr int kSlotAfter0 = kSlotBefore0 + kMaskChunks;
  static constexpr int kCrossCheckSlotFloats = kSlotAfter0 + kMaskChunks;  // 8
  static constexpr int kCrossCheckSlots = CrossCheckChanges::kMax;         // 16

  static constexpr int kFloats = kCrossCheck0 + kCrossCheckSlots * kCrossCheckSlotFloats;  // 145

  static constexpr float kScoreScale = 100.0f;

  // Writes kFloats into `out` for `move`, a play or an exchange from `rack`,
  // in the frame of the board it was generated against (Move::transposed),
  // and `changes`, its cross-check changes on that board.
  static void encode(const Move& move, const Rack& rack, const LeaveValues& leave_values,
                     const CrossCheckChanges& changes, float* out);

 private:
  static void encode_mask(uint32_t mask, float* out);
};

}  // namespace scribblez
