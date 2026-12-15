#include "encoding/action_value_move_encoder.h"

#include "encoding/input_encoder.h"
#include "encoding/value_net_input_encoder.h"
#include "lexicon/leave_values.h"

#include <algorithm>

namespace scribblez {

static_assert(ActionValueMoveEncoder::kMaskChunks * ActionValueMoveEncoder::kMaskChunkBits >= 26);
static_assert((1 << ActionValueMoveEncoder::kMaskChunkBits) <= 2048, "chunks exact in FP16");

void ActionValueMoveEncoder::encode_mask(uint32_t mask, float* out) {
  constexpr uint32_t kChunkMask = (1u << kMaskChunkBits) - 1;
  for (int k = 0; k < kMaskChunks; ++k) out[k] = float((mask >> (k * kMaskChunkBits)) & kChunkMask);
}

void ActionValueMoveEncoder::encode(const Move& move, const Rack& rack,
                                    const LeaveValues& leave_values,
                                    const CrossCheckChanges& changes, float* out) {
  std::fill(out + kSquare0, out + kSquare0 + RACK_SIZE, -1.0f);
  std::fill(out + kGlyph0, out + kGlyph0 + RACK_SIZE, 0.0f);
  int slot = 0;
  visit_placed_squares(move,
                       [&](int r, int c) { out[kSquare0 + slot++] = float(r * kBoardSide + c); });
  Rack leave = rack;
  for (int i = 0; i < move.num_glyphs(); ++i) {
    out[kGlyph0 + i] = float(move.glyph(i).code());
    leave.remove(move.glyph(i).rack_tile());
  }
  out[kScore] = float(move.score()) / kScoreScale;
  out[kLeaveValue] = leave_values.lookup(leave) / ValueNetInputEncoder::kLeaveValueScale;
  out[kExchange] = move.type() == MoveType::EXCHANGE ? 1.0f : 0.0f;
  std::fill(out + kCrossCheck0, out + kFloats, 0.0f);
  for (int s = 0; s < kCrossCheckSlots; ++s) {
    float* slot = out + kCrossCheck0 + s * kCrossCheckSlotFloats;
    if (s >= changes.size) {
      slot[kSlotCell] = -1.0f;
      continue;
    }
    const CrossCheckChange& c = changes.changes[size_t(s)];
    slot[kSlotCell] = float(c.cell);
    slot[kSlotAxis] = float(c.axis);
    encode_mask(c.before, slot + kSlotBefore0);
    encode_mask(c.after, slot + kSlotAfter0);
  }
}

}  // namespace scribblez
