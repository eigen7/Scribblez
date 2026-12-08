// The labeled-turn search (sim/labeled_turn_search.h) on the CPU, with a
// leaf that reads the scores and both leaves and the unseen tiles' prior for
// beliefs: at zero plies a deal's value is the leaf right after the candidate
// with the deal's opponent leave; deals seat leaves of the length the
// opponent kept, from the unseen tiles; the race stops the clearly beaten
// after their first deals; the plies value each mover's candidates in belief
// mode and the cutoff in known mode; a candidate that empties the bag is
// valued right after it; a seed gives one result; and the posterior keeps
// greedy's ranking until the deals outweigh the prior. Skips without the
// NWL23 lexicon and HastyBot's leave values, except the posterior's own
// cases.

#include "agent/agent.h"
#include "agent/hasty_bot.h"
#include "belief/leave_history_recorder.h"
#include "game/game.h"
#include "lexicon/dictionary.h"
#include "lexicon/hasty_equity.h"
#include "lexicon/leave_value_arrays.h"
#include "lexicon/leave_values.h"
#include "nwl23_equity.h"
#include "sim/hasty_rollout_task.h"
#include "sim/labeled_turn_search.h"
#include "sim/rollout_values.h"
#include "sim/sim_runner.h"

#include <gtest/gtest.h>

#include <climits>
#include <cmath>
#include <fstream>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

using namespace scribblez;

namespace {

bool have_data() {
  if (!std::ifstream(SCRIBBLEZ_DEFAULT_KWG).good()) return false;
  return scribblez::testing::install_nwl23_hasty_equity();
}

const Dictionary& nwl23() {
  static const Dictionary dict = Dictionary::load_kwg(SCRIBBLEZ_DEFAULT_KWG);
  return dict;
}

const LeaveValueArrays& leave_table() {
  static const LeaveValueArrays table(LeaveValues::load(HastyEquity::default_leaves_path("NWL23")));
  return table;
}

// A leaf in the score differential and both leaves' points, from the side of
// the player who moved last, recording each call's rows.
class ProbeLeaf : public LeafValues {
 public:
  std::vector<Wld> predict_wld(std::span<const CpuLeaf* const> leaves) override;

  static Wld value(const CpuLeaf& leaf);

  int64_t rows = 0;
  int64_t known_rows = 0;
  bool calls_unmixed = true;  // every call in one mode
  bool belief_rows_hide_the_leave = true;

 private:
  std::mutex mutex_;
};

Wld ProbeLeaf::value(const CpuLeaf& leaf) {
  const double z = (leaf.scores[0] - leaf.scores[1]) / 30.0 +
                   (leaf.leaves[0].point_value() - leaf.leaves[1].point_value()) / 10.0;
  const float win = float(1.0 / (1.0 + std::exp(-z)));
  return {win, 0.0f, 1.0f - win};
}

std::vector<Wld> ProbeLeaf::predict_wld(std::span<const CpuLeaf* const> leaves) {
  std::lock_guard<std::mutex> lock(mutex_);
  int64_t known = 0;
  std::vector<Wld> out;
  for (const CpuLeaf* leaf : leaves) {
    known += leaf->opp_belief ? 0 : 1;
    if (leaf->opp_belief && leaf->leaves[1].size() > 0) belief_rows_hide_the_leave = false;
    out.push_back(value(*leaf));
  }
  if (known != 0 && known != int64_t(leaves.size())) calls_unmixed = false;
  rows += int64_t(leaves.size());
  known_rows += known;
  return out;
}

// The searched turn as the mover saw it.
struct Searched {
  Board board;
  Rack rack;
  int my_score = 0;
  int opp_score = 0;
  int bag = 0;
  int query_length = 0;
  std::vector<LabeledSearch> results;  // one per params searched
};

// HastyBot, keeping DeepBot's leave history, that searches its first turn
// from ply `from` on with at most `max_bag` tiles in the bag (but some), once
// per params, the greedy values static equity's order.
class SearchProbe : public Agent {
 public:
  SearchProbe(int from, int max_bag, LeafValues& leaf, std::vector<LabeledSearchParams> params)
      : Agent(0, "probe"),
        from_(from),
        max_bag_(max_bag),
        leaf_(leaf),
        params_(std::move(params)) {}

  MoveDecision make_move(const MoveRequest& req) override;
  void begin_game(const BeginGameRequest&) override { recorder_.begin_game(); }
  void observe_move(const Move& move) override;

  bool searched() const { return !out.results.empty(); }

  Searched out;

 private:
  void search(const MoveRequest& req, const belief::LeaveQuery& q);

  int from_;
  int max_bag_;
  LeafValues& leaf_;
  std::vector<LabeledSearchParams> params_;
  belief::LeaveHistoryRecorder recorder_;
  belief::LeaveParamsFn predict_;  // empty: the prior
  int ply_ = 0;
};

void SearchProbe::observe_move(const Move& move) {
  recorder_.observe(move);
  ++ply_;
}

MoveDecision SearchProbe::make_move(const MoveRequest& req) {
  if (req.bag_size == 0) return hasty_best_move_wmp(req);
  const belief::LeaveQuery q = recorder_.own_query(req);
  if (!searched() && ply_ >= from_ && req.bag_size <= max_bag_) search(req, q);
  return hasty_best_move_wmp(req);
}

void SearchProbe::search(const MoveRequest& req, const belief::LeaveQuery& q) {
  out.board = req.board;
  out.rack = req.my_rack;
  out.my_score = req.my_score;
  out.opp_score = req.opp_score;
  out.bag = req.bag_size;
  out.query_length = q.length;
  std::vector<CandidateValue> greedy;
  for (const Move& m : equity_top_k(req, INT_MAX))
    greedy.push_back({m, -double(greedy.size())});  // static equity's order
  const SearchBackend backend{leaf_, predict_, leave_table()};
  const SearchRoot root{req, recorder_, q, ply_ > 0};
  for (const LabeledSearchParams& p : params_)
    out.results.push_back(search_labeled_turn(root, greedy, p, backend, /*seed=*/11));
}

// The searches of the probe's turn, playing player 0 of a game with
// HastyBot.
Searched search_game(int from, int max_bag, LeafValues& leaf,
                     std::vector<LabeledSearchParams> params) {
  SearchProbe probe(from, max_bag, leaf, std::move(params));
  HastyBot hasty({.name = "hasty"});
  Game game(probe, hasty, nwl23(), /*seed=*/7);
  game.play();
  EXPECT_TRUE(probe.searched());
  return probe.out;
}

// The cases that read the deals' raw means turn the prior off.
LabeledSearchParams small(int plies) {
  return {.candidates = 6,
          .deals = 8,
          .first_deals = 2,
          .plies = plies,
          .ply_moves = 5,
          .prior_tau = {0.0}};
}

// Two candidates, greedy's best ahead by 0.01, whose deals put the second
// ahead by 0.02 on average with each deal's own noise alternating +-`noise`.
std::vector<SearchedCandidate> trailing_but_ahead(size_t deals, double noise) {
  std::vector<SearchedCandidate> out{{.move = Move::pass(), .greedy = 0.50, .deals = {}},
                                     {.move = Move::pass(), .greedy = 0.49, .deals = {}}};
  for (size_t j = 0; j < deals; ++j) {
    const float common = 0.4f + 0.02f * float(j % 5);  // the deal's luck, shared
    const float own = float(j % 2 == 0 ? noise : -noise);
    out[0].deals.push_back({common, 0.0f, 1.0f - common});
    out[1].deals.push_back({common + 0.02f + own, 0.0f, 1.0f - common - 0.02f - own});
  }
  return out;
}

TEST(LabeledTurnSearch, ZeroPliesIsTheLeafRightAfterTheCandidateOverEachDealsLeave) {
  if (!have_data()) GTEST_SKIP() << "NWL23 data missing";
  ProbeLeaf leaf;
  LabeledSearchParams p = small(0);
  p.race_sigmas = 1e9;  // no stops
  const Searched s = search_game(6, INT_MAX, leaf, {p});
  const LabeledSearch& r = s.results[0];
  ASSERT_EQ(r.candidates.size(), 6u);
  ASSERT_EQ(r.group.opp_leaves.size(), 8u);
  s.board.ensure_movegen_caches(nwl23());
  for (const SearchedCandidate& c : r.candidates) {
    ASSERT_EQ(c.deals.size(), 8u);
    const RolloutStart st = make_rollout_start(s.board, s.rack, s.my_score, s.opp_score, c.move, 0);
    for (size_t i = 0; i < c.deals.size(); ++i) {
      const CpuLeaf want{st.board, {st.leave, r.group.opp_leaves[i]}, {st.my_score, st.opp_score}};
      EXPECT_FLOAT_EQ(c.deals[i][0], ProbeLeaf::value(want)[0]);
    }
  }
  EXPECT_EQ(leaf.rows, 6 * 8);
  EXPECT_EQ(r.leaf_evals, 6 * 8);
}

TEST(LabeledTurnSearch, DealsSeatLeavesOfTheLengthTheOpponentKeptFromTheUnseenTiles) {
  if (!have_data()) GTEST_SKIP() << "NWL23 data missing";
  ProbeLeaf leaf;
  const Searched s = search_game(6, INT_MAX, leaf, {small(0)});
  const TileCounts unseen = s.board.unseen_tiles(s.rack);
  for (const Rack& leave : s.results[0].group.opp_leaves) {
    EXPECT_EQ(leave.size(), s.query_length);
    TileCounts pool = unseen;
    EXPECT_TRUE(pool.remove(leave.counts()));
  }
}

TEST(LabeledTurnSearch, TheRaceStopsTheClearlyBeatenAfterTheirFirstDeals) {
  if (!have_data()) GTEST_SKIP() << "NWL23 data missing";
  ProbeLeaf leaf;
  const Searched s = search_game(6, INT_MAX, leaf, {small(0)});
  const LabeledSearch& r = s.results[0];
  int stopped_first = 0;
  for (size_t c = 0; c < r.candidates.size(); ++c) {
    const size_t n = r.candidates[c].deals.size();
    EXPECT_TRUE(n == 2 || n == 4 || n == 8) << n;
    stopped_first += n == 2 ? 1 : 0;
    if (n == 8) {
      EXPECT_GE(r.candidates[r.best].value(), r.candidates[c].value());
    }
  }
  EXPECT_EQ(r.candidates[r.best].deals.size(), 8u);
  EXPECT_GT(stopped_first, 0);
}

TEST(LabeledTurnSearch, PliesValueTheMoversMovesInBeliefModeAndTheCutoffInKnownMode) {
  if (!have_data()) GTEST_SKIP() << "NWL23 data missing";
  ProbeLeaf leaf;
  LabeledSearchParams p = small(2);
  p.race_sigmas = 1e9;
  const Searched s = search_game(6, INT_MAX, leaf, {p});
  const LabeledSearch& r = s.results[0];
  EXPECT_TRUE(leaf.calls_unmixed);
  EXPECT_TRUE(leaf.belief_rows_hide_the_leave);
  // A cutoff per deal (the bag is far from empty), and up to ply_moves
  // belief-mode rows per ply.
  EXPECT_EQ(leaf.known_rows, 6 * 8);
  EXPECT_GT(leaf.rows - leaf.known_rows, 6 * 8 * 2);
  EXPECT_LE(leaf.rows - leaf.known_rows, 6 * 8 * 2 * 5);
  EXPECT_EQ(r.leaf_evals, leaf.rows);
}

TEST(LabeledTurnSearch, ACandidateThatEmptiesTheBagIsValuedRightAfterIt) {
  if (!have_data()) GTEST_SKIP() << "NWL23 data missing";
  ProbeLeaf leaf;
  LabeledSearchParams p0 = small(0);
  LabeledSearchParams p2 = small(2);
  p0.race_sigmas = p2.race_sigmas = 1e9;
  p0.candidates = p2.candidates = 40;
  const Searched s = search_game(0, 4, leaf, {p0, p2});
  int emptying = 0;
  for (size_t c = 0; c < s.results[0].candidates.size(); ++c) {
    const Move& m = s.results[0].candidates[c].move;
    if (m.type() != MoveType::PLAY || m.num_glyphs() < s.bag) continue;
    ++emptying;
    const std::vector<Wld>& at0 = s.results[0].candidates[c].deals;
    const std::vector<Wld>& at2 = s.results[1].candidates[c].deals;
    ASSERT_EQ(at0.size(), at2.size());
    for (size_t i = 0; i < at0.size(); ++i) EXPECT_EQ(at0[i], at2[i]);
  }
  EXPECT_GT(emptying, 0);
}

TEST(LabeledTurnSearch, ThePosteriorKeepsGreedysBestUntilTheDealsOutweighThePrior) {
  const std::vector<size_t> both = {0, 1};
  // Four noisy deals: the prior holds, and greedy's best stays ahead.
  const DealPosterior few = deal_posterior(trailing_but_ahead(4, 0.1), both, 4, 0.01);
  EXPECT_GT(few.mean[0], few.mean[1]);
  // Four hundred: the deals win.
  const DealPosterior many = deal_posterior(trailing_but_ahead(400, 0.1), both, 400, 0.01);
  EXPECT_LT(many.mean[0], many.mean[1]);
  EXPECT_LT(many.sd, few.sd);
  // Deals that agree exactly about each candidate decide alone.
  const DealPosterior exact = deal_posterior(trailing_but_ahead(4, 0.0), both, 4, 0.01);
  EXPECT_NEAR(exact.mean[1] - exact.mean[0], 0.02, 1e-6);
  EXPECT_NEAR(exact.sd, 0.0, 1e-6);
}

TEST(LabeledTurnSearch, ATightPriorPlaysGreedysBestAndRacesTheRestOut) {
  if (!have_data()) GTEST_SKIP() << "NWL23 data missing";
  ProbeLeaf leaf;
  LabeledSearchParams p = small(2);
  p.prior_tau = {1e-6};
  const Searched s = search_game(6, INT_MAX, leaf, {p});
  const LabeledSearch& r = s.results[0];
  // The greedy values are static equity's order, a unit apart, so the prior
  // ranks the candidates alone.
  EXPECT_EQ(r.best, 0u);
  EXPECT_EQ(r.candidates[0].deals.size(), 8u);
  for (size_t c = 1; c < r.candidates.size(); ++c) EXPECT_EQ(r.candidates[c].deals.size(), 2u);
}

TEST(LabeledTurnSearch, ASeedGivesOneResult) {
  if (!have_data()) GTEST_SKIP() << "NWL23 data missing";
  ProbeLeaf leaf;
  const Searched s = search_game(6, INT_MAX, leaf, {small(2), small(2)});
  const LabeledSearch& a = s.results[0];
  const LabeledSearch& b = s.results[1];
  EXPECT_EQ(a.best, b.best);
  ASSERT_EQ(a.candidates.size(), b.candidates.size());
  for (size_t c = 0; c < a.candidates.size(); ++c)
    EXPECT_EQ(a.candidates[c].deals, b.candidates[c].deals);
}

}  // namespace
