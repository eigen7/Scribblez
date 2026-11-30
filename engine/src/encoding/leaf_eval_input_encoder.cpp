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

// The per-tile blocks and the globals, in known mode: the belief's tilt, a, b
// and the value's SD stay 0, and so does the mode flag.
void encode_scalars(const LeafEvalInput& in, const LeaveValues& leave_values, float* out) {
  const TileCounts unseen = in.board->unseen_tiles(in.my_leave);
  check_opp_leave_unseen(unseen, in.opp_leave);
  const int pool = unseen.size() - in.opp_leave.size();
  encode_rack_counts(in.my_leave, out + Encoder::kMyLeave0);
  encode_rack_counts(in.opp_leave, out + Encoder::kOppLeave0);
  encode_counts(unseen, out + Encoder::kUnseen0);
  encode_score_diff_scalar(in.score_diff, out + Encoder::kScoreDiff);
  out[Encoder::kMyLeaveValue] = leave_values.lookup(in.my_leave) / Encoder::kLeaveValueScale;
  out[Encoder::kOppLeaveValueMean] = leave_values.lookup(in.opp_leave) / Encoder::kLeaveValueScale;
  out[Encoder::kOppLeaveLength] = float(in.opp_leave.size()) / float(RACK_SIZE);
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
