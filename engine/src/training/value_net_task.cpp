#include "training/value_net_task.h"

#include "encoding/game_state_encoder.h"
#include "lexicon/hasty_equity.h"

namespace scribblez {

void ValueNetTask::encode_row(const EncodeContext& ctx, float* out_row) {
  const GameStateEncoder& enc = *ctx.enc;
  const int me = ctx.active_player;
  const ValueNetInput in{&enc.board(), *ctx.pov_rack, ctx.opp_known_leave,
                         enc.score(me) - enc.score(1 - me), ctx.opp_belief};
  ValueNetInputEncoder::encode(in, *ctx.spec.dict, HastyEquity::instance().leave_values(), out_row);
  float* labels = out_row + kInputFloats;
  WldTarget::encode(ctx, labels + kWldOffset);
  ScoreDiffTarget::encode(ctx, labels + kScoreDiffOffset);
  OwnershipTarget::encode(ctx, labels + kOwnershipOffset);
  SquarePointsTarget::encode(ctx, labels + kSquarePointsOffset);
  GoingOutTarget::encode(ctx, labels + kGoingOutOffset);
  EndPointsTarget::encode(ctx, labels + kEndPointsOffset);
  // The DataLoader fills in the row's luck from its .slog's .luck.
  labels[kLuckOffset] = 0.0f;
  labels[kLuckNetworkOffset] = 0.0f;
}

}  // namespace scribblez
