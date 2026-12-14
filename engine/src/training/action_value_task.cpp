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
  // Every slot empty, as ActionValueMoveEncoder writes an empty slot.
  using Enc = ActionValueMoveEncoder;
  for (int s = 0; s < kMoveSlots; ++s) {
    float* slot = out_row + kPositionFloats + s * Enc::kFloats;
    std::fill_n(slot + Enc::kSquare0, RACK_SIZE, -1.0f);
    for (int c = 0; c < Enc::kCrossCheckSlots; ++c)
      slot[Enc::kCrossCheck0 + c * Enc::kCrossCheckSlotFloats + Enc::kSlotCell] = -1.0f;
  }
}

template <int Slots>
void ActionValueTask<Slots>::encode_moves(std::span<const ActionValueMove> moves, const Rack& rack,
                                          const Board& board, bool transpose, uint64_t seed,
                                          float* out_row) {
  const LeaveValues& leave_values = HastyEquity::instance().leave_values();
  float* labels = out_row + kInputFloats;
  const std::vector<size_t> kept = slot_moves(moves, kMoveSlots, seed);
  CrossCheckChangeFinder finder(board);
  for (size_t s = 0; s < kept.size(); ++s) {
    const ActionValueMove& m = moves[kept[s]];
    const Move move = transpose ? m.move.transpose() : m.move;
    ActionValueMoveEncoder::encode(move, rack, leave_values, finder.find(move),
                                   out_row + kPositionFloats + s * ActionValueMoveEncoder::kFloats);
    labels[kValueOffset + s] = m.value;
    labels[kValidOffset + s] = 1.0f;
  }
  labels[kCountOffset] = float(moves.size());
}

template struct ActionValueTask<1024>;
template struct ActionValueTask<16384>;

}  // namespace scribblez
