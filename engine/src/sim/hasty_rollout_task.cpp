#include "sim/hasty_rollout_task.h"

#include "agent/agent.h"
#include "agent/hasty_bot.h"
#include "encoding/square_fates.h"
#include "game/glyph.h"
#include "game/tile.h"
#include "util/work_pool.h"

#include <algorithm>
#include <array>
#include <format>
#include <unordered_map>
#include <utility>

namespace scribblez {

using rollout_abi::PackedMove;
using rollout_abi::PositionAbi;
using rollout_abi::RolloutFates;
using rollout_abi::RolloutResult;

// The fates' classes are square_fates.h's.
static_assert(rollout_abi::placer_fate(0, true) == int(SquareFate::kEvaluatorBingo));
static_assert(rollout_abi::placer_fate(0, false) == int(SquareFate::kEvaluatorOther));
static_assert(rollout_abi::placer_fate(1, true) == int(SquareFate::kOpponentBingo));
static_assert(rollout_abi::placer_fate(1, false) == int(SquareFate::kOpponentOther));
static_assert(rollout_abi::kFateStaysEmpty == int(SquareFate::kStaysEmpty));
static_assert(rollout_abi::kFateFilledAtStart == int(SquareFate::kFilled));
static_assert(rollout_abi::kFateClasses == kSquareFateClasses);

void RolloutBatch::add_rollouts(uint32_t start, uint32_t first, uint32_t count) {
  for (uint32_t i = first; i < first + count; ++i) tasks.push_back({start, i});
}

RolloutGroup make_rollout_group(const Board& board, const Rack& rack, uint64_t seed) {
  return RolloutGroup{.pool = board.unseen_tiles(rack), .seed = seed, .opp_leaves = {}};
}

RolloutStart make_rollout_start(const Board& board, const Rack& rack, int my_score, int opp_score,
                                const Move& move, uint32_t group) {
  RolloutStart s{.board = board,
                 .leave = rack,
                 .returned = {},
                 .opp_returned = {},
                 .my_score = my_score + move.score(),
                 .opp_score = opp_score,
                 .group = group};
  for (int i = 0; i < move.num_glyphs(); ++i) s.leave.remove(move.glyph(i).rack_tile());
  if (move.type() == MoveType::PLAY) {
    s.board.apply(move);
  } else if (move.type() == MoveType::EXCHANGE) {
    for (int i = 0; i < move.num_glyphs(); ++i) s.returned.add(move.glyph(i).rack_tile());
  }
  return s;
}

namespace {

// The pool as the bag's initial contents: its tiles ascending by tile.
void fill_bag(const TileCounts& pool, rollout_abi::Bag& bag) {
  bag.front = 0;
  bag.back = 0;
  bag.put_backs = 0;
  for (int k = 0; k < TILE_KINDS; ++k) {
    for (int c = 0; c < pool.count(Tile::of(k)); ++c) bag.tiles[bag.back++] = uint8_t(k);
  }
}

// `n` tiles from player `p`'s end of the bag into its rack.
void draw_into(Rack& rack, rollout_abi::Bag& bag, int n, int p) {
  for (int i = 0; i < n; ++i) rack.add(Tile::of(bag.draw(p)));
}

void put_back_all(const Rack& tiles, rollout_abi::Bag& bag, int p, uint64_t seed,
                  uint32_t rollout) {
  for (int i = 0; i < tiles.size(); ++i)
    bag.put_back(uint8_t(tiles.tiles()[size_t(i)].index()), p, seed, rollout);
}

}  // namespace

void board_abi(const Board& board, const Dictionary& dict, uint8_t* squares,
               uint32_t (*cross_mask)[rollout_abi::kSquares]) {
  board.ensure_movegen_caches(dict);
  for (int i = 0; i < rollout_abi::kSquares; ++i)
    squares[i] = board.at(i / BOARD_SIZE, i % BOARD_SIZE).code();
  for (int t = 0; t < 2; ++t) {
    const auto& cross = board.cross_checks(t == 1);
    for (int i = 0; i < rollout_abi::kSquares; ++i) cross_mask[t][i] = cross[i].mask;
  }
}

rollout_abi::LeafState leaf_state(const CpuLeaf& leaf, const Dictionary& dict) {
  rollout_abi::LeafState s{};
  board_abi(leaf.board, dict, s.squares, s.cross_mask);
  for (int p = 0; p < 2; ++p) {
    for (int k = 0; k < TILE_KINDS; ++k)
      s.leaves[p][k] = uint8_t(leaf.leaves[p].count(Tile::of(k)));
    s.scores[p] = leaf.scores[p];
  }
  return s;
}

rollout_abi::OppBelief opp_belief_abi(const belief::LeaveSummary& b) {
  rollout_abi::OppBelief out{};
  for (int t = 0; t < TILE_KINDS; ++t) {
    out.expected[t] = float(b.expected[size_t(t)]);
    out.theta[t] = b.params.theta[size_t(t)];
  }
  out.value_mean = float(b.value_mean);
  out.value_sd = float(b.value_sd);
  out.a = b.params.a;
  out.b = b.params.b;
  out.length = b.length;
  return out;
}

LeafStates leaf_states(std::span<const CpuLeaf* const> leaves, const Dictionary& dict) {
  LeafStates out;
  out.states.resize(leaves.size());
  util::parallel_for(leaves.size(),
                     [&](size_t i) { out.states[i] = leaf_state(*leaves[i], dict); });
  std::unordered_map<const belief::LeaveSummary*, int32_t> index;
  for (size_t i = 0; i < leaves.size(); ++i) {
    const belief::LeaveSummary* b = leaves[i]->opp_belief;
    if (!b) continue;
    if (out.row_belief.empty()) out.row_belief.assign(leaves.size(), -1);
    const auto [it, added] = index.try_emplace(b, int32_t(out.beliefs.size()));
    if (added) out.beliefs.push_back(opp_belief_abi(*b));
    out.row_belief[i] = it->second;
  }
  return out;
}

PositionAbi to_abi(const RolloutStart& start, const Dictionary& dict) {
  PositionAbi abi;
  board_abi(start.board, dict, abi.squares, abi.cross_mask);
  for (int t = 0; t < 2; ++t) {
    const auto& cross = start.board.cross_checks(t == 1);
    for (int i = 0; i < rollout_abi::kSquares; ++i) {
      abi.cross_score[t][i] = int16_t(cross[i].score);
      abi.cross_has_neighbor[t][i] = cross[i].has_neighbor ? 1 : 0;
    }
  }
  for (int k = 0; k < TILE_KINDS; ++k) abi.leave[k] = uint8_t(start.leave.count(Tile::of(k)));
  for (int i = 0; i < start.returned.size(); ++i)
    abi.returned[i] = uint8_t(start.returned.tiles()[size_t(i)].index());
  abi.num_returned = uint8_t(start.returned.size());
  for (int i = 0; i < start.opp_returned.size(); ++i)
    abi.opp_returned[i] = uint8_t(start.opp_returned.tiles()[size_t(i)].index());
  abi.num_opp_returned = uint8_t(start.opp_returned.size());
  abi.num_tiles = start.board.num_tiles();
  abi.scores[0] = start.my_score;
  abi.scores[1] = start.opp_score;
  abi.group = start.group;
  return abi;
}

rollout_abi::GroupAbi to_abi(const RolloutGroup& group, uint32_t leave_base) {
  rollout_abi::GroupAbi abi;
  rollout_abi::Bag bag{};
  fill_bag(group.pool, bag);
  for (int i = 0; i < bag.back; ++i) abi.pool[i] = bag.tiles[i];
  abi.pool_size = bag.back;
  abi.seed = group.seed;
  abi.leave_base = leave_base;
  abi.num_leaves = uint32_t(group.opp_leaves.size());
  return abi;
}

rollout_abi::OppLeaveAbi to_abi(const Rack& leave) {
  rollout_abi::OppLeaveAbi abi;
  for (int i = 0; i < leave.size(); ++i) abi.tiles[i] = uint8_t(leave.tiles()[size_t(i)].index());
  abi.n = uint8_t(leave.size());
  return abi;
}

PackedMove pack_move(const Move& m) {
  PackedMove p;
  p.type = uint8_t(m.type());
  p.horizontal = m.horizontal() ? 1 : 0;
  p.start = uint8_t(m.start());
  p.num_glyphs = uint8_t(m.num_glyphs());
  for (int i = 0; i < m.num_glyphs(); ++i) p.glyphs[i] = m.glyph(i).code();
  p.square_mask = m.square_mask();
  p.score = m.score();
  return p;
}

Move unpack_move(const PackedMove& p) {
  if (p.type == uint8_t(MoveType::PASS)) return Move::pass();
  if (p.type == uint8_t(MoveType::EXCHANGE)) {
    TileCounts tiles;
    for (int i = 0; i < p.num_glyphs; ++i) {
      tiles.add(p.glyphs[i] == Glyph::blank().code() ? BLANK : Tile::of(p.glyphs[i] - 1));
    }
    return Move::exchange(tiles);
  }
  std::array<Glyph, RACK_SIZE> played{};
  for (int i = 0; i < p.num_glyphs; ++i) {
    played[i] = Glyph::played(Tile::of(rollout_abi::glyph_letter(p.glyphs[i])),
                              rollout_abi::glyph_is_blank(p.glyphs[i]));
  }
  return Move::play(p.horizontal != 0, p.start, p.square_mask, p.score, played.data(),
                    p.num_glyphs);
}

std::string describe_move(const Move& m, const Board& board) {
  if (m.type() == MoveType::PASS) return "pass";
  if (m.type() == MoveType::EXCHANGE) {
    std::string s = "exch ";
    for (int i = 0; i < m.num_glyphs(); ++i) s.push_back(m.glyph(i).to_char());
    return s;
  }
  const auto [r, c] = m.word_origin(board);
  return std::format("{}{} {} {} {}", r + 1, char('A' + c), m.horizontal() ? "across" : "down",
                     m.main_word(board), m.score());
}

namespace {

// One rollout's mutable state, mirroring what the device keeps per block.
struct RolloutState {
  Board board;
  std::array<Rack, 2> racks;     // 0 us, 1 the opponent
  std::array<Rack, 2> leaves{};  // each player's rack after its last move, before its draw
  std::array<int, 2> scores;
  rollout_abi::Bag bag;
  bool game_over = false;
  RolloutFates fates;
};

// The fates before any ply: the start's tiles carry no label, every other
// square is open, and the game has not ended.
RolloutFates open_fates(const Board& board) {
  RolloutFates f;
  for (int sq = 0; sq < rollout_abi::kSquares; ++sq) {
    const bool empty = board.at(sq / BOARD_SIZE, sq % BOARD_SIZE).is_empty();
    f.fate[sq] = empty ? rollout_abi::kFateOpen : rollout_abi::kFateFilledAtStart;
    f.points[sq] = 0;
  }
  f.went_out = rollout_abi::kWentOutOpen;
  f.end_points = 0;
  return f;
}

// `mover` went out: the play-out bonus, and the end of the game.
void go_out(RolloutState& st, int mover) {
  const int bonus = 2 * st.racks[1 - mover].point_value();
  st.scores[mover] += bonus;
  st.game_over = true;
  st.fates.went_out = int8_t(mover);
  st.fates.end_points = int16_t(mover == 0 ? bonus : -bonus);
}

// Labels the squares `m` (by `mover`) fills.
void record_placed(RolloutState& st, int mover, const Move& m) {
  const int8_t fate = rollout_abi::placer_fate(mover, m.num_glyphs() == RACK_SIZE);
  const int16_t points = int16_t(mover == 0 ? m.score() : -m.score());
  visit_placed_squares(m, [&](int r, int c) {
    st.fates.fate[r * BOARD_SIZE + c] = fate;
    st.fates.points[r * BOARD_SIZE + c] = points;
  });
}

// With the game over, a square still open stays empty for certain.
void settle_open_squares(RolloutFates& f) {
  for (int8_t& fate : f.fate)
    if (fate == rollout_abi::kFateOpen) fate = rollout_abi::kFateStaysEmpty;
}

// The racks and the bag, in rollout_abi.h's order.
RolloutState start_rollout(const RolloutBatch& batch, const rollout_abi::RolloutTask& task) {
  const RolloutStart& start = batch.starts[task.position];
  const RolloutGroup& group = batch.groups[start.group];
  const Rack opp_leave =
    task.rollout < group.opp_leaves.size() ? group.opp_leaves[task.rollout] : Rack{};
  RolloutState st{.board = start.board,
                  .racks = {start.leave, opp_leave},
                  .scores = {start.my_score, start.opp_score},
                  .bag = {},
                  .fates = open_fates(start.board)};
  fill_bag(group.pool, st.bag);
  for (int i = 0; i < opp_leave.size(); ++i)
    rollout_abi::remove_from_bag(st.bag, uint8_t(opp_leave.tiles()[size_t(i)].index()));
  st.bag.shuffle(group.seed, task.rollout);
  for (int p : {1, 0}) {
    draw_into(st.racks[p], st.bag, rollout_abi::refill_draw(st.bag.remaining(), st.racks[p].size()),
              p);
    put_back_all(p == 0 ? start.returned : start.opp_returned, st.bag, p, group.seed, task.rollout);
  }
  st.leaves = st.racks;  // a player who never moves keeps its full rack as its leave
  // Our move went out with the bag empty: the game ended with it.
  if (st.racks[0].empty()) go_out(st, 0);
  return st;
}

// HastyBot's move for `mover`, or a pass from an empty rack.
Move hasty_move(const RolloutState& st, int mover, const Dictionary& dict) {
  const Rack& rack = st.racks[mover];
  if (rack.empty()) return Move::pass();
  const int bag_size = st.bag.remaining();
  const Rack hidden;
  const MoveRequest req{st.board,
                        dict,
                        rack,
                        bag_size == 0 ? st.racks[1 - mover] : hidden,
                        st.scores[mover],
                        st.scores[1 - mover],
                        bag_size};
  return hasty_best_move_wmp(req);
}

// One ply by `mover`: HastyBot's move, applied with the draw and the play-out
// bonus. Returns the move.
Move play_ply(RolloutState& st, int mover, const Dictionary& dict, uint64_t seed,
              uint32_t rollout) {
  Rack& rack = st.racks[mover];
  const Move m = hasty_move(st, mover, dict);
  for (int i = 0; i < m.num_glyphs(); ++i) rack.remove(m.glyph(i).rack_tile());
  st.leaves[mover] = rack;
  if (m.type() == MoveType::PLAY) {
    st.board.apply(m);
    record_placed(st, mover, m);
    st.scores[mover] += m.score();
    draw_into(rack, st.bag, std::min(m.num_glyphs(), st.bag.remaining()), mover);
    if (rack.empty()) go_out(st, mover);
  } else if (m.type() == MoveType::EXCHANGE) {
    draw_into(rack, st.bag, m.num_glyphs(), mover);
    for (int i = 0; i < m.num_glyphs(); ++i)
      st.bag.put_back(uint8_t(m.glyph(i).rack_tile()), mover, seed, rollout);
  }
  return m;
}

RolloutResult run_one(const RolloutBatch& batch, const rollout_abi::RolloutTask& task,
                      const Dictionary& dict, CpuLeaf* leaf, RolloutFates* fates) {
  RolloutState st = start_rollout(batch, task);
  const uint64_t seed = batch.groups[batch.starts[task.position].group].seed;
  RolloutResult out;
  for (int ply = 0; ply < rollout_abi::kRolloutPlies && !st.game_over; ++ply) {
    const int mover = ply % 2 == 0 ? 1 : 0;
    out.moves[ply] = pack_move(play_ply(st, mover, dict, seed, task.rollout));
  }
  out.game_over = st.game_over ? 1 : 0;
  out.diff = int16_t(st.scores[0] - st.scores[1]);
  if (st.game_over) settle_open_squares(st.fates);
  if (leaf) *leaf = CpuLeaf{.board = st.board, .leaves = st.leaves, .scores = st.scores};
  *fates = st.fates;
  return out;
}

}  // namespace

RolloutRacks rollout_racks(const RolloutBatch& batch, const rollout_abi::RolloutTask& task) {
  const RolloutState st = start_rollout(batch, task);
  return RolloutRacks{.opp = st.racks[1], .mine = st.racks[0], .bag = st.bag.remaining()};
}

void for_each_hasty_rollout_cpu(const RolloutBatch& batch, const Dictionary& dict,
                                const RolloutVisitor& each) {
  for (const RolloutStart& s : batch.starts) s.board.ensure_movegen_caches(dict);
  util::parallel_lanes(batch.tasks.size(), [&](util::LaneCursor& cursor) {
    CpuLeaf leaf;
    RolloutFates fates;
    for (size_t i; cursor.next(i);) {
      each(i, run_one(batch, batch.tasks[i], dict, &leaf, &fates), leaf, fates);
    }
  });
}

std::vector<RolloutResult> run_hasty_rollouts_cpu(const RolloutBatch& batch, const Dictionary& dict,
                                                  std::vector<CpuLeaf>* leaves_out,
                                                  std::vector<RolloutFates>* fates_out) {
  std::vector<RolloutResult> results(batch.tasks.size());
  const size_t leaves = leaves_out ? leaves_out->size() : 0;
  if (fates_out) fates_out->resize(batch.tasks.size());
  for_each_hasty_rollout_cpu(
    batch, dict,
    [&](size_t k, const RolloutResult& result, const CpuLeaf& leaf, const RolloutFates& fates) {
      results[k] = result;
      if (k < leaves) (*leaves_out)[k] = leaf;
      if (fates_out) (*fates_out)[k] = fates;
    });
  return results;
}

}  // namespace scribblez
