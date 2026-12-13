#include "agent/deep_bot.h"

#include "agent/hasty_bot.h"
#include "belief/leave_draws.h"
#include "sim/hasty_rollout_task.h"
#include "sim/sim_runner.h"
#include "util/exception.h"
#include "util/math.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <span>
#include <utility>

// The production constructor and the option parsing live in
// deep_bot_factory.cpp.

namespace scribblez {

namespace {

// Decorrelates a turn's test draw from the other draws its seed makes.
constexpr uint64_t kPrefilterDrawSalt = 0x3C6EF372FE94F82BULL;
// Decorrelates a searched turn's deals from the other draws its seed makes.
constexpr uint64_t kSearchSalt = 0x5A17C3E9B04D2F61ULL;

bool places_blank(const Move& m) {
  if (m.type() != MoveType::PLAY) return false;
  for (int i = 0; i < m.num_glyphs(); ++i)
    if (m.glyph(i).is_blank()) return true;
  return false;
}

}  // namespace

std::vector<WeightedLeave> weighted_leaves(const std::vector<Rack>& draws) {
  std::vector<WeightedLeave> out;
  const double share = 1.0 / double(draws.size());
  for (const Rack& d : draws) {
    auto same =
      std::find_if(out.begin(), out.end(), [&](const WeightedLeave& w) { return w.leave == d; });
    if (same == out.end())
      out.push_back({d, share});
    else
      same->weight += share;
  }
  return out;
}

std::vector<WeightedLeave> equal_weights(const std::vector<Rack>& draws) {
  std::vector<WeightedLeave> out;
  out.reserve(draws.size());
  for (const Rack& d : draws) out.push_back({d, 1.0 / double(draws.size())});
  return out;
}

size_t best_value(const std::vector<CandidateValue>& values) {
  size_t best = 0;
  for (size_t i = 1; i < values.size(); ++i)
    if (values[i].value > values[best].value) best = i;
  return best;
}

size_t explore_pick(const std::vector<CandidateValue>& values, int moves, double temperature,
                    std::mt19937_64& rng) {
  // (-value, index) sorts best first, the earlier index on ties.
  std::vector<std::pair<double, size_t>> ranked;
  ranked.reserve(values.size());
  for (size_t i = 0; i < values.size(); ++i) ranked.emplace_back(-values[i].value, i);
  const size_t n = std::min(ranked.size(), size_t(moves));
  std::partial_sort(ranked.begin(), ranked.begin() + ptrdiff_t(n), ranked.end());
  std::vector<double> weights(n);
  // Relative to the best, so no weight overflows at a low temperature.
  for (size_t i = 0; i < n; ++i)
    weights[i] = std::exp((ranked[0].first - ranked[i].first) / temperature);
  std::discrete_distribution<size_t> pick(weights.begin(), weights.end());
  return ranked[pick(rng)].second;
}

std::vector<size_t> blank_rule_kept(const std::vector<Move>& moves) {
  int top = 0;
  for (const Move& m : moves) top = std::max(top, int(m.score()));
  std::vector<size_t> out;
  for (size_t i = 0; i < moves.size(); ++i)
    if (!places_blank(moves[i]) || int(moves[i].score()) > top - kBlankRuleMargin) out.push_back(i);
  return out;
}

PrefilterTurn prefilter_turn(const std::vector<CandidateValue>& values) {
  PrefilterTurn out{.legal = int(values.size()),
                    .valued = int(values.size()),
                    .best_rank = int(best_value(values)) + 1};
  double best = -1;
  size_t next = 0;
  for (size_t i = 0; i < values.size(); ++i) {
    best = std::max(best, values[i].value);
    // The best within the top K is the running best at its K-th move.
    while (next < kPrefilterKs.size() && i + 1 == size_t(kPrefilterKs[next]))
      out.shortfall[next++] = float(best);
  }
  for (size_t k = 0; k < kPrefilterKs.size(); ++k)
    out.shortfall[k] = k < next ? float(best) - out.shortfall[k] : 0.0f;
  return out;
}

DeepBot::DeepBot(const Params& params, Backend backend)
    : Agent(params.thread_id, params.name), params_(params), backend_(std::move(backend)) {
  if (!backend_.values || !backend_.table)
    throw util::Exception("deepbot: the backend needs a leaf and a leave table");
  if (params_.belief_mode && backend_.values->noisy())
    throw util::Exception("deepbot: belief mode needs a value network, not playouts of leaves");
  if (params_.search && !params_.belief_mode)
    throw util::Exception("deepbot: the search needs belief mode");
  params_.search_params.validate();
}

void DeepBot::begin_game(const BeginGameRequest&) {
  recorder_.begin_game();
  ply_ = 0;
  ++games_;
}

void DeepBot::observe_turn(const MoveRequest& req) {
  // The rack make_move() would have recorded, which later queries' masks read.
  if (req.bag_size > 0) recorder_.own_query(req);
}

void DeepBot::observe_move(const Move& move) {
  recorder_.observe(move);
  ++ply_;
}

Move DeepBot::searched_move(const MoveRequest& req, const belief::LeaveQuery& q,
                            const std::vector<CandidateValue>& values) const {
  const SearchBackend backend{*backend_.values, backend_.predict, *backend_.table};
  const SearchRoot root{req, recorder_, q, ply_ > 0};
  const LabeledSearch s =
    search_labeled_turn(root, values, params_.search_params, backend, turn_seed() ^ kSearchSalt);
  return s.candidates[s.best].move;
}

uint64_t DeepBot::turn_seed() const {
  return util::splitmix64(params_.seed ^ util::splitmix64((games_ << 16) | uint64_t(ply_)));
}

MoveDecision DeepBot::make_move(const MoveRequest& req) {
  // EndgameAgent solves the turns with the bag empty, so this is its fallback,
  // and every later turn is one too: no query will read the racks not
  // recorded since.
  if (req.bag_size == 0) return hasty_best_move_wmp(req);
  if (!req.opp_rack.empty())
    throw util::Exception("deepbot: hidden leaves only, but the opponent's rack is face up");
  // Every other turn records the rack, which later queries' masks read.
  const belief::LeaveQuery q = recorder_.own_query(req);
  const std::vector<Move> moves =
    equity_top_k(req, params_.candidates > 0 ? params_.candidates : INT_MAX);
  MoveDecision decision(moves.front());
  if (moves.size() > 1) {
    decision.values = valued(req, moves, q);
    decision.move = params_.search ? searched_move(req, q, decision.values)
                                   : decision.values[best_value(decision.values)].move;
  }
  record_test(req, q, decision);
  return decision;
}

void DeepBot::record_test(const MoveRequest& req, const belief::LeaveQuery& q,
                          MoveDecision& decision) const {
  PrefilterTurn& r = decision.prefilter;
  if (params_.candidates == 0) {
    r = decision.values.empty() ? PrefilterTurn{.legal = 1, .valued = 1, .best_rank = 1}
                                : prefilter_turn(decision.values);
  } else if (tests_this_turn(req)) {
    const PrefilterRanking ranking = prefilter_ranking(req, q);
    r = ranking.record();
    decision.action_values = ranking.valued();
  } else {
    return;
  }
  r.keep = r.best_rank > params_.prefilter_keep_k;
}

bool DeepBot::tests_this_turn(const MoveRequest& req) const {
  if (params_.prefilter_probability <= 0 || req.my_rack.blanks() >= 2) return false;
  // A uniform draw in [0, 1) from the seed's top 53 bits.
  const uint64_t draw = util::splitmix64(turn_seed() ^ kPrefilterDrawSalt) >> 11;
  return double(draw) * 0x1p-53 < params_.prefilter_probability;
}

PrefilterTurn DeepBot::PrefilterRanking::record() const {
  if (moves.size() == 1) return {.legal = 1, .valued = 1, .best_rank = 1};
  PrefilterTurn r = prefilter_turn(moves);
  r.valued = int(std::ranges::count(kept, true));
  return r;
}

std::vector<CandidateValue> DeepBot::PrefilterRanking::valued() const {
  std::vector<CandidateValue> out;
  for (size_t i = 0; i < moves.size(); ++i)
    if (kept[i]) out.push_back(moves[i]);
  return out;
}

DeepBot::PrefilterRanking DeepBot::prefilter_ranking(const MoveRequest& req,
                                                     const belief::LeaveQuery& q) const {
  const std::vector<Move> all = equity_top_k(req, INT_MAX);
  PrefilterRanking out;
  out.moves.reserve(all.size());
  for (const Move& m : all) out.moves.push_back({m, 0.0});
  out.kept.assign(all.size(), false);
  // A lone legal move is played without valuing.
  if (all.size() == 1) return out;
  const std::vector<size_t> kept = blank_rule_kept(all);
  std::vector<Move> moves;
  moves.reserve(kept.size());
  for (size_t i : kept) moves.push_back(all[i]);
  const std::vector<CandidateValue> v = valued(req, moves, q);
  for (size_t j = 0; j < kept.size(); ++j) {
    out.moves[kept[j]].value = v[j].value;
    out.kept[kept[j]] = true;
  }
  return out;
}

MoveDecision DeepBot::exploratory_move(const MoveRequest& req, std::mt19937_64& rng) {
  MoveDecision decision = make_move(req);
  decision.prefilter.exploring = decision.prefilter.legal > 0;
  if (decision.values.size() > 1) {
    const size_t i =
      explore_pick(decision.values, params_.explore_moves, params_.explore_temperature, rng);
    decision.move = decision.values[i].move;
  }
  return decision;
}

std::vector<CandidateValue> DeepBot::valued(const MoveRequest& req, const std::vector<Move>& moves,
                                            const belief::LeaveQuery& q) const {
  const std::vector<double> v = values(req, moves, opp_leaves(q));
  std::vector<CandidateValue> out;
  out.reserve(moves.size());
  for (size_t i = 0; i < moves.size(); ++i) out.push_back({moves[i], v[i]});
  return out;
}

std::vector<WeightedLeave> DeepBot::opp_leaves(const belief::LeaveQuery& q) const {
  if (params_.belief_mode) {
    const belief::ChooserBelief b = belief::chooser_belief(q, backend_.predict, *backend_.table);
    return {{.belief = std::make_shared<const belief::LeaveSummary>(
               belief::summarize(q, b.params, b.sampler.get()))}};
  }
  const std::vector<Rack> draws = opp_draws(q);
  return backend_.values->noisy() ? equal_weights(draws) : weighted_leaves(draws);
}

std::vector<Rack> DeepBot::opp_draws(const belief::LeaveQuery& q) const {
  // Before the opponent's first move the leave is empty, as the value network's
  // training rows have it. It is still drawn opp_leaves times: a noisy leaf
  // plays each draw out apart.
  if (ply_ == 0) return std::vector<Rack>(size_t(params_.opp_leaves));
  const belief::ChooserBelief b = belief::chooser_belief(q, backend_.predict, *backend_.table);
  return belief::opp_leave_draws(q, b.sampler.get(), params_.opp_leaves, turn_seed());
}

std::vector<double> DeepBot::values(const MoveRequest& req, const std::vector<Move>& moves,
                                    const std::vector<WeightedLeave>& opp) const {
  req.board.ensure_movegen_caches(req.dict);
  std::vector<double> out(moves.size(), 0.0);
  const size_t per_call = std::max<size_t>(1, kLeavesPerCall / opp.size());
  for (size_t first = 0; first < moves.size(); first += per_call) {
    const size_t n = std::min(per_call, moves.size() - first);
    value_chunk(req, std::span(moves).subspan(first, n), opp, std::span(out).subspan(first, n));
  }
  return out;
}

void DeepBot::value_chunk(const MoveRequest& req, std::span<const Move> moves,
                          const std::vector<WeightedLeave>& opp, std::span<double> out) const {
  // Each candidate's post-move board is built once (incrementally from the
  // live board's caches) and paired with every opponent leave.
  std::vector<CpuLeaf> leaves;
  leaves.reserve(moves.size() * opp.size());
  for (const Move& m : moves) {
    const RolloutStart s =
      make_rollout_start(req.board, req.my_rack, req.my_score, req.opp_score, m, 0);
    for (const WeightedLeave& o : opp)
      leaves.push_back({s.board, {s.leave, o.leave}, {s.my_score, s.opp_score}, o.belief.get()});
  }
  std::vector<const CpuLeaf*> ptrs;
  ptrs.reserve(leaves.size());
  for (const CpuLeaf& leaf : leaves) ptrs.push_back(&leaf);
  const std::vector<Wld> wld = backend_.values->predict_wld(ptrs);
  for (size_t i = 0; i < wld.size(); ++i)
    out[i / opp.size()] += opp[i % opp.size()].weight * win_value(wld[i]);
}

}  // namespace scribblez
