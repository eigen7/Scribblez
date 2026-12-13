#include "training/action_value_task.h"

#include "encoding/game_state_encoder.h"
#include "lexicon/hasty_equity.h"

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

namespace scribblez {

namespace {

// The indices of `moves` a row of `slots` slots holds: all of them if they
// fit, else the best slots / 2 by value and a draw by `seed` from the rest.
std::vector<size_t> slot_moves(std::span<const ActionValueMove> moves, int slots, uint64_t seed) {
  std::vector<size_t> order(moves.size());
  std::iota(order.begin(), order.end(), size_t{0});
  if (moves.size() <= size_t(slots)) return order;
  const size_t best = size_t(slots) / 2;
  std::ranges::nth_element(order, order.begin() + ptrdiff_t(best), std::greater{},
                           [&](size_t i) { return moves[i].value; });
  std::mt19937_64 rng(seed);
  std::shuffle(order.begin() + ptrdiff_t(best), order.end(), rng);
  order.resize(size_t(slots));
  return order;
}

}  // namespace

template <int Slots>
void ActionValueTask<Slots>::encode_row(const EncodeContext& ctx, float* out_row) {
  const GameStateEncoder& enc = *ctx.enc;
  const int me = ctx.active_player;
  const ValueNetInput in{&enc.board(), *ctx.pov_rack, ctx.opp_known_leave,
                         enc.score(me) - enc.score(1 - me), ctx.opp_belief};
  ValueNetInputEncoder::encode(in, *ctx.spec.dict, HastyEquity::instance().leave_values(), out_row);
  std::fill(out_row + kPositionFloats, out_row + kRowFloats, 0.0f);
  float* squares = out_row + kPositionFloats;
  for (int s = 0; s < kMoveSlots; ++s)
    std::fill_n(squares + s * ActionValueMoveEncoder::kFloats + ActionValueMoveEncoder::kSquare0,
                RACK_SIZE, -1.0f);
}

template <int Slots>
void ActionValueTask<Slots>::encode_moves(std::span<const ActionValueMove> moves, const Rack& rack,
                                          bool transpose, uint64_t seed, float* out_row) {
  const LeaveValues& leave_values = HastyEquity::instance().leave_values();
  float* labels = out_row + kInputFloats;
  const std::vector<size_t> kept = slot_moves(moves, kMoveSlots, seed);
  for (size_t s = 0; s < kept.size(); ++s) {
    const ActionValueMove& m = moves[kept[s]];
    const Move move = transpose ? m.move.transpose() : m.move;
    ActionValueMoveEncoder::encode(move, rack, leave_values,
                                   out_row + kPositionFloats + s * ActionValueMoveEncoder::kFloats);
    labels[kValueOffset + s] = m.value;
    labels[kValidOffset + s] = 1.0f;
  }
  labels[kLegalOffset] = float(moves.size());
}

template struct ActionValueTask<1024>;
template struct ActionValueTask<16384>;

}  // namespace scribblez
