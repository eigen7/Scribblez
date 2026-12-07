#include "sim/monte_carlo_sim.h"

#include "agent/agent.h"
#include "agent/endgame_agent.h"
#include "agent/hasty_bot.h"
#include "game/game.h"
#include "game/glyph.h"
#include "game/move.h"
#include "game/tile.h"
#include "game/tile_counts.h"
#include "sim/sim_runner.h"
#include "training/footprint.h"
#include "util/assert.h"
#include "util/work_pool.h"

#include <algorithm>
#include <array>
#include <functional>
#include <random>
#include <utility>
#include <vector>

namespace scribblez {

namespace {

// A missing first move stays a default Move (PASS), which places nothing.
struct Rollout {
  int delta = 0;  // start_player's final score minus the opponent's
  Move opp_first{};
  Move self_first{};
};

// The leave a rollout seats the opponent with. Under kHidden with an
// uninformative last move, the leave is empty and the whole rack is drawn from
// the pool. That is also what an empty face-up leave does, so the two
// conditions coincide on positions where the opponent kept nothing.
class OppLeaveSampler {
 public:
  OppLeaveSampler(const ParsedGcgPostMove& pos, const Dictionary& dict, LeaveCondition condition,
                  const belief::MacondoRackInferrer::Params& infer);

  Rack leave(uint64_t seed) const;

 private:
  // Offsets the leave's RNG from the pool shuffle's, which shares the seed.
  static constexpr uint64_t kLeaveStream = 0x9E3779B97F4A7C15ULL;
  Rack fixed_;
  belief::MacondoRackPosterior posterior_;
};

OppLeaveSampler::OppLeaveSampler(const ParsedGcgPostMove& pos, const Dictionary& dict,
                                 LeaveCondition condition,
                                 const belief::MacondoRackInferrer::Params& infer) {
  if (condition == LeaveCondition::kFaceUp) {
    fixed_ = pos.opp_leave;
  } else if (pos.opp_observation) {
    posterior_ = belief::MacondoRackInferrer(dict, infer).infer(*pos.opp_observation, /*seed=*/0);
  }
}

Rack OppLeaveSampler::leave(uint64_t seed) const {
  if (posterior_.empty()) return fixed_;
  std::mt19937_64 rng(seed ^ kLeaveStream);
  return posterior_.sample(std::uniform_real_distribution<double>(0.0, 1.0)(rng));
}

// The opponent moved just before start_player's decision point, so in the
// rollout it moves first. If that move was an exchange, the tiles face-up
// leaves show it put back join the bag only after its refill. Hidden leaves
// show none of them: the leave posterior covers the tiles kept, not those put
// back.
Rollout rollout(const ParsedGcgPostMove& pos, const Dictionary& dict, Agent& a0, Agent& a1,
                const OppLeaveSampler& sampler, bool face_up, uint64_t seed) {
  const int opponent = 1 - pos.start_player;
  std::array<Rack, 2> known;
  known[pos.start_player] = pos.leave;
  known[opponent] = sampler.leave(seed);
  std::array<Rack, 2> returned;
  if (face_up) returned[opponent] = pos.opp_face_up_returned;
  TileCounts pool = pos.board.unseen_tiles(pos.leave);
  const bool seated = pool.remove(known[opponent].counts());
  DEBUG_ASSERT(seated, "the sampled leave is not in the unseen pool");
  const bool held_back = pool.remove(returned[opponent].counts());
  DEBUG_ASSERT(held_back, "the opponent's exchanged tiles are not in the unseen pool");
  Game game(a0, a1, dict, seed);
  game.set_face_up_leaves(face_up);
  game.play_from(pos.board, pos.scores, known, pool, /*to_move=*/opponent, returned);
  const GameLog log = game.log();

  Rollout r;
  r.delta = log.final_scores[pos.start_player] - log.final_scores[opponent];
  if (log.num_records >= 1 && log.records[0].player == opponent) r.opp_first = log.records[0].move;
  if (log.num_records >= 2 && log.records[1].player == pos.start_player)
    r.self_first = log.records[1].move;
  return r;
}

void credit_cell(int r, int c, bool won, std::array<int, PlacementCounts::kCells>& next,
                 std::array<int, PlacementCounts::kCells>& win) {
  const int cell = r * BOARD_SIZE + c;
  ++next[cell];
  if (won) ++win[cell];
}

void accumulate_opp_placement(const Move& move, bool won, PlacementCounts& out) {
  visit_placed_squares(move,
                       [&](int r, int c) { credit_cell(r, c, won, out.opp_next, out.opp_win); });
}

// See accumulate_rollout_placement in the header.
void accumulate_self_placement(const Move& move, const Board& board, bool won,
                               PlacementCounts& out) {
  std::array<std::pair<int, int>, kFootprintMaxK> cells;
  const int n = footprint_cells(footprint_class(move), board, cells);
  for (int i = 0; i < n; ++i)
    credit_cell(cells[i].first, cells[i].second, won, out.self_next, out.self_win);
}

void accumulate_rollout(const Board& board, const Rollout& r, MonteCarloResult* out) {
  ++out->n;
  if (r.delta > 0)
    ++out->wins;
  else if (r.delta < 0)
    ++out->losses;
  else
    ++out->draws;
  ++out->delta_hist[r.delta];
  accumulate_rollout_placement(board, r.opp_first, r.delta < 0, r.self_first, r.delta > 0,
                               out->placement);
}

// Plays games t+1, t+1+threads, ...
// A lane plays the rollouts it claims; rollout item i is seeded by i + 1.
void monte_carlo_lane(const ParsedGcgPostMove& pos, const Dictionary& dict,
                      util::LaneCursor& cursor, const OppLeaveSampler& sampler, bool face_up,
                      MonteCarloResult* out) {
  const int t = int(cursor.lane());
  // Default solver params, as in self-play generation (py/scribblez/selfplay.py):
  // the ground truth must come from the policy the training targets come from.
  EndgameAgent<HastyBot>::Params p0;
  p0.base.thread_id = t;
  p0.base.name = "H0";
  EndgameAgent<HastyBot>::Params p1 = p0;
  p1.base.name = "H1";
  EndgameAgent<HastyBot> a0(p0), a1(p1);  // temperature 0 -> deterministic greedy argmax
  for (size_t i; cursor.next(i);)
    accumulate_rollout(pos.board, rollout(pos, dict, a0, a1, sampler, face_up, uint64_t(i + 1)),
                       out);
}

// A row-major count plane as a nested [row][col] JSON array, in board frame.
boost::json::array plane_to_json(const std::array<int, PlacementCounts::kCells>& plane) {
  boost::json::array rows;
  for (int r = 0; r < BOARD_SIZE; ++r) {
    boost::json::array row;
    for (int c = 0; c < BOARD_SIZE; ++c) row.push_back(plane[r * BOARD_SIZE + c]);
    rows.push_back(std::move(row));
  }
  return rows;
}

}  // namespace

void accumulate_rollout_placement(const Board& board, const Move& opp_first, bool opp_won,
                                  const Move& self_first, bool self_won, PlacementCounts& out) {
  accumulate_opp_placement(opp_first, opp_won, out);
  accumulate_self_placement(self_first, board, self_won, out);
}

boost::json::object MonteCarloResult::to_json() const {
  boost::json::object hist;
  for (const auto& [delta, count] : delta_hist) hist[std::to_string(delta)] = count;
  boost::json::object o;
  o["start_player"] = start_player;
  o["n"] = n;
  o["wld"] = boost::json::object{{"win", wins}, {"loss", losses}, {"draw", draws}};
  o["score_delta_hist"] = std::move(hist);
  // Keyed by the position-evaluation model's placement-head names, so the
  // dashboard pairs each plane with the head it is ground truth for.
  o["placement"] = boost::json::object{{"opp_next_placement", plane_to_json(placement.opp_next)},
                                       {"self_next_placement", plane_to_json(placement.self_next)},
                                       {"opp_win_placement", plane_to_json(placement.opp_win)},
                                       {"self_win_placement", plane_to_json(placement.self_win)}};
  return o;
}

const char* leave_condition_name(LeaveCondition condition) {
  return condition == LeaveCondition::kFaceUp ? "face-up-leaves" : "hidden-leaves";
}

MonteCarloResult run_monte_carlo(const ParsedGcgPostMove& pos, const Dictionary& dict, int n,
                                 LeaveCondition condition,
                                 const belief::MacondoRackInferrer::Params& infer) {
  const OppLeaveSampler sampler(pos, dict, condition, infer);
  const bool face_up = condition == LeaveCondition::kFaceUp;
  const size_t rollouts = size_t(std::max(n, 0));
  std::vector<MonteCarloResult> partials(util::lane_count(rollouts));
  util::parallel_lanes(rollouts, [&](util::LaneCursor& cursor) {
    monte_carlo_lane(pos, dict, cursor, sampler, face_up, &partials[cursor.lane()]);
  });

  MonteCarloResult total;
  total.start_player = pos.start_player;
  for (const MonteCarloResult& r : partials) {
    total.n += r.n;
    total.wins += r.wins;
    total.losses += r.losses;
    total.draws += r.draws;
    for (const auto& [delta, count] : r.delta_hist) total.delta_hist[delta] += count;
    for (int i = 0; i < PlacementCounts::kCells; ++i) {
      total.placement.opp_next[i] += r.placement.opp_next[i];
      total.placement.self_next[i] += r.placement.self_next[i];
      total.placement.opp_win[i] += r.placement.opp_win[i];
      total.placement.self_win[i] += r.placement.self_win[i];
    }
  }
  return total;
}

}  // namespace scribblez
