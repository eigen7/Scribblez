#pragma once

// The action-value network's training task (docs/plans/deep_bot_action_values.md,
// "Labels"): at a turn the .actionvalues sidecar labels, the position before
// the move from the mover's side, as ValueNetInputEncoder encodes it with the
// mover's whole rack in place of a leave and the mover's belief about the
// opponent's leave from the .belief sidecar, then up to kMoveSlots of the
// turn's labeled moves (ActionValueMoveEncoder): every legal move the
// prefilter test valued. Its labels are, per slot, the value network's value
// of the move and whether the slot holds one, then the turn's count of
// labeled moves.
//
// A turn with more labeled moves than slots keeps the best half of the slots'
// worth by value and draws the rest from the others, so its row holds every
// move near the top and a sample of the rest.
//
// Two slot counts: training rows hold most turns whole, and evaluation rows
// hold all but the rarest, so a network's best is judged against every
// labeled move.

#include "data/action_value_log.h"
#include "encoding/action_value_move_encoder.h"
#include "encoding/encode_context.h"
#include "encoding/value_net_input_encoder.h"

#include <cstdint>
#include <span>

namespace scribblez {

template <int Slots>
struct ActionValueTask {
  static constexpr int kMoveSlots = Slots;
  static constexpr int kPositionFloats = ValueNetInputEncoder::kInputFloats;
  static constexpr int kInputFloats =
    kPositionFloats + kMoveSlots * ActionValueMoveEncoder::kFloats;
  static constexpr int kValueOffset = 0;                          // per slot; 0 where empty
  static constexpr int kValidOffset = kValueOffset + kMoveSlots;  // per slot; 1 where it holds one
  static constexpr int kCountOffset = kValidOffset + kMoveSlots;  // the labeled moves
  static constexpr int kLabelFloats = kCountOffset + 1;
  static constexpr int kRowFloats = kInputFloats + kLabelFloats;

  // Writes the position's floats and empties the move slots and labels;
  // encode_moves fills them. Reads HastyEquity's leave values, which must be
  // initialized.
  static void encode_row(const EncodeContext& ctx, float* out_row);

  // Writes `moves`, the turn's labeled moves in the board's natural
  // frame, into `out_row`'s slots and labels, each transposed with a
  // transposed row, the sample beyond kMoveSlots drawn by `seed`. `rack` is
  // the mover's; `board`, the position's in the row's frame, with its
  // move-generation caches, gives each move's cross-check changes.
  static void encode_moves(std::span<const ActionValueMove> moves, const Rack& rack,
                           const Board& board, bool transpose, uint64_t seed, float* out_row);
};

using ActionValueTrainTask = ActionValueTask<1024>;
using ActionValueEvalTask = ActionValueTask<16384>;

}  // namespace scribblez
