#include "encoding/action_value_move_encoder.h"

#include "encoding/input_encoder.h"
#include "encoding/value_net_input_encoder.h"
#include "lexicon/leave_values.h"

#include <algorithm>

namespace scribblez {

void ActionValueMoveEncoder::encode(const Move& move, const Rack& rack,
                                    const LeaveValues& leave_values, float* out) {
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
}

}  // namespace scribblez
