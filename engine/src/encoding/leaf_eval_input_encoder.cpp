#include "encoding/leaf_eval_input_encoder.h"

#include "game/tile_counts.h"
#include "lexicon/leave_values.h"
#include "util/assert.h"

#include <algorithm>
#include <cstring>

namespace scribblez {

namespace {

using Encoder = LeafEvalInputEncoder;

void encode_counts(const TileCounts& counts, float* out) {
  for (Tile t = Tile::of(0); t < TILE_KINDS; ++t) out[t] = float(counts.count(t));
}

void check_opp_leave_unseen(const TileCounts& unseen, const Rack& opp_leave) {
  const TileCounts opp = opp_leave.counts();
  for (Tile t = Tile::of(0); t < TILE_KINDS; ++t)
    RELEASE_ASSERT(opp.count(t) <= unseen.count(t), "the opponent's leave is not all unseen");
}

// The opponent's side in known mode: the leave's counts and value, the
// belief's tilt, a, b and the value's SD staying 0, and so does the mode flag.
void encode_opp_known(const Rack& leave, const TileCounts& unseen, const LeaveValues& leave_values,
                      float* out) {
  check_opp_leave_unseen(unseen, leave);
  encode_rack_counts(leave, out + Encoder::kOppLeave0);
  out[Encoder::kOppLeaveValueMean] = leave_values.lookup(leave) / Encoder::kLeaveValueScale;
}

// The opponent's side in belief mode: the belief's expected counts, tilt and
// value moments.
void encode_opp_belief(const belief::LeaveSummary& b, float* out) {
  for (int t = 0; t < TILE_KINDS; ++t) {
    out[Encoder::kOppLeave0 + t] = float(b.expected[size_t(t)]);
    out[Encoder::kOppTilt0 + t] = b.params.theta[size_t(t)];
  }
  out[Encoder::kOppLeaveValueMean] = float(b.value_mean) / Encoder::kLeaveValueScale;
  out[Encoder::kOppLeaveValueSd] = float(b.value_sd) / Encoder::kLeaveValueScale;
  out[Encoder::kOppTiltA] = b.params.a;
  out[Encoder::kOppTiltB] = b.params.b;
  out[Encoder::kBeliefMode] = 1.0f;
}

void encode_scalars(const LeafEvalInput& in, const LeaveValues& leave_values, float* out) {
  const TileCounts unseen = in.board->unseen_tiles(in.my_leave);
  const int opp_length = in.opp_belief ? in.opp_belief->length : in.opp_leave.size();
  if (in.opp_belief) {
    encode_opp_belief(*in.opp_belief, out);
  } else {
    encode_opp_known(in.opp_leave, unseen, leave_values, out);
  }
  encode_rack_counts(in.my_leave, out + Encoder::kMyLeave0);
  encode_counts(unseen, out + Encoder::kUnseen0);
  encode_score_diff_scalar(in.score_diff, out + Encoder::kScoreDiff);
  out[Encoder::kMyLeaveValue] = leave_values.lookup(in.my_leave) / Encoder::kLeaveValueScale;
  out[Encoder::kOppLeaveLength] = float(opp_length) / float(RACK_SIZE);
  const int pool = unseen.size() - opp_length;
  RELEASE_ASSERT(pool >= 0, "the opponent's leave is longer than the unseen tiles");
  out[Encoder::kPoolSize] = float(pool) / Encoder::kCountScale;
  const int off_board = unseen.size() + in.my_leave.size();
  out[Encoder::kBagAfterRefills0 + Encoder::bag_bucket(off_board)] = 1.0f;
}

}  // namespace

int LeafEvalInputEncoder::bag_bucket(int off_board) {
  return std::clamp(off_board - 2 * RACK_SIZE, 0, kBagBuckets - 1);
}

void LeafEvalInputEncoder::encode(const LeafEvalInput& in, const Dictionary& dict,
                                  const LeaveValues& leave_values, float* out) {
  std::memset(out, 0, sizeof(float) * size_t(kInputFloats));
  in.board->ensure_movegen_caches(dict);
  BoardPlanes::encode(*in.board, out);
  encode_cross_check_planes(CrossCheckMasks::of(*in.board),
                            out + BoardPlanes::kPlanes * kBoardCells);
  encode_scalars(in, leave_values, out + kSpatialFloats);
}

}  // namespace scribblez
