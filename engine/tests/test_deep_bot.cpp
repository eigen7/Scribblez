// DeepBot on the CPU reference with the synthetic leaf (the suites hide the
// GPU): it plays whole games, deterministically for a seed; plays the
// candidate the value network values best, whatever its static equity; values each at
// the position after it, over opponent leaves of the length the opponent
// kept, empty before the opponent's first move and a whole rack after a
// pass; asks the rack inference model at each modelled turn; values a
// candidate that empties the bag like any other; and in belief mode values
// each candidate once under the turn's belief, every legal move with no cap.
// Skips without the NWL23 lexicon and HastyBot's leave values.

#include "agent/deep_bot.h"
#include "agent/hasty_bot.h"
#include "game/game.h"
#include "lexicon/dictionary.h"
#include "lexicon/hasty_equity.h"
#include "lexicon/leave_value_arrays.h"
#include "lexicon/leave_values.h"
#include "nwl23_equity.h"
#include "sim/monte_carlo_leaf_values.h"
#include "sim/rollout_values.h"
#include "sim/sim_runner.h"
#include "util/exception.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <span>
#include <utility>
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

std::shared_ptr<const LeaveValueArrays> leave_table() {
  static const auto table = std::make_shared<const LeaveValueArrays>(
    LeaveValues::load(HastyEquity::default_leaves_path("NWL23")));
  return table;
}

DeepBot::Params small_params(uint64_t seed) {
  return {.thread_id = 0,
          .name = "DeepBot",
          .value_model = "synthetic",
          .candidates = 4,
          .opp_leaves = 3,
          .seed = seed};
}

// The CPU reference's synthetic leaf, recording every leaf it is asked about.
class RecordingValues : public RolloutValues {
 public:
  RecordingValues() : inner_(nwl23(), synthetic_leaf()) {}

  BatchValues run(const RolloutBatch& batch) override { return inner_.run(batch); }
  std::vector<LeafPrediction> predict_leaves(std::span<const CpuLeaf* const> leaves) override;

  std::vector<CpuLeaf> seen;

 private:
  CpuRolloutValues inner_;
  std::mutex mutex_;
};

std::vector<LeafPrediction> RecordingValues::predict_leaves(
  std::span<const CpuLeaf* const> leaves) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const CpuLeaf* leaf : leaves) seen.push_back(*leaf);
  }
  return inner_.predict_leaves(leaves);
}

// A leaf that wins every position whose board is `favoured` and loses the
// rest.
class FavouringValues : public RolloutValues {
 public:
  explicit FavouringValues(Board favoured) : favoured_(std::move(favoured)) {}

  BatchValues run(const RolloutBatch&) override { return {}; }
  std::vector<LeafPrediction> predict_leaves(std::span<const CpuLeaf* const> leaves) override;

 private:
  Board favoured_;
};

bool same_tiles(const Board& a, const Board& b) {
  for (int r = 0; r < BOARD_SIZE; ++r)
    for (int c = 0; c < BOARD_SIZE; ++c)
      if (!(a.at(r, c) == b.at(r, c))) return false;
  return true;
}

std::vector<LeafPrediction> FavouringValues::predict_leaves(
  std::span<const CpuLeaf* const> leaves) {
  std::vector<LeafPrediction> out(leaves.size());
  for (size_t i = 0; i < leaves.size(); ++i)
    out[i].wld = same_tiles(leaves[i]->board, favoured_) ? Wld{1, 0, 0} : Wld{0, 0, 1};
  return out;
}

// A leaf that loses every position whose opponent holds the Q and wins the
// rest, from the side of the player who moved.
class QHolderLoses : public RolloutValues {
 public:
  BatchValues run(const RolloutBatch&) override { return {}; }
  std::vector<LeafPrediction> predict_leaves(std::span<const CpuLeaf* const> leaves) override;
};

std::vector<LeafPrediction> QHolderLoses::predict_leaves(std::span<const CpuLeaf* const> leaves) {
  std::vector<LeafPrediction> out(leaves.size());
  for (size_t i = 0; i < leaves.size(); ++i) {
    const bool q = leaves[i]->leaves[1].count(Tile::from_char('Q')) > 0;
    out[i].wld = q ? Wld{0, 0, 1} : Wld{1, 0, 0};
  }
  return out;
}

// A noisy leaf that loses everywhere, recording each call's size.
class NoisyRecorder : public LeafValues {
 public:
  std::vector<Wld> predict_wld(std::span<const CpuLeaf* const> leaves) override;
  bool noisy() const override { return true; }

  std::vector<size_t> sizes;
};

std::vector<Wld> NoisyRecorder::predict_wld(std::span<const CpuLeaf* const> leaves) {
  sizes.push_back(leaves.size());
  return std::vector<Wld>(leaves.size(), Wld{0, 0, 1});
}

// A leaf that loses where the opponent holds the Q and wins elsewhere, as
// QHolderLoses, recording each call's size.
class CallRecorder : public LeafValues {
 public:
  std::vector<Wld> predict_wld(std::span<const CpuLeaf* const> leaves) override;

  std::vector<size_t> sizes;
};

std::vector<Wld> CallRecorder::predict_wld(std::span<const CpuLeaf* const> leaves) {
  sizes.push_back(leaves.size());
  std::vector<Wld> out;
  out.reserve(leaves.size());
  for (const CpuLeaf* leaf : leaves)
    out.push_back(leaf->leaves[1].count(Tile::from_char('Q')) > 0 ? Wld{0, 0, 1} : Wld{1, 0, 0});
  return out;
}

// A leaf that loses everywhere, recording each call's size and each leaf's
// belief (copied, since a leaf holds it only for the call) and whether its
// opponent's leave was empty.
class BeliefRecorder : public LeafValues {
 public:
  std::vector<Wld> predict_wld(std::span<const CpuLeaf* const> leaves) override;

  std::vector<size_t> sizes;
  std::vector<belief::LeaveSummary> beliefs;
  bool all_in_belief_mode = true;
};

std::vector<Wld> BeliefRecorder::predict_wld(std::span<const CpuLeaf* const> leaves) {
  sizes.push_back(leaves.size());
  for (const CpuLeaf* leaf : leaves) {
    if (!leaf->opp_belief || leaf->leaves[1].size() > 0) all_in_belief_mode = false;
    if (leaf->opp_belief) beliefs.push_back(*leaf->opp_belief);
  }
  return std::vector<Wld>(leaves.size(), Wld{0, 0, 1});
}

DeepBot::Params belief_params(int candidates) {
  DeepBot::Params p = small_params(1);
  p.candidates = candidates;
  p.belief_mode = true;
  return p;
}

// An opponent that passes every turn, keeping its whole rack.
class PassingBot : public Agent {
 public:
  PassingBot() : Agent(0, "PassingBot") {}
  MoveDecision make_move(const MoveRequest&) override { return MoveDecision{Move::pass()}; }
};

DeepBot::Backend backend(std::shared_ptr<LeafValues> values, belief::LeaveParamsFn predict = {}) {
  return {.values = std::move(values), .predict = std::move(predict), .table = leave_table()};
}

// A game of `bot` against HastyBot from a fixed deal, `bot` moving first iff
// `first`; returns its moves.
std::vector<Move> play(Agent& bot, bool first = true) {
  HastyBot hasty({.thread_id = 0, .name = "HastyBot"});
  const std::unique_ptr<Game> g = first ? std::make_unique<Game>(bot, hasty, nwl23(), /*seed=*/1)
                                        : std::make_unique<Game>(hasty, bot, nwl23(), /*seed=*/1);
  g->play();
  const GameLogStorage log = g->extract_log();
  std::vector<Move> moves;
  for (const TurnRecord& t : log.turns) moves.push_back(t.move);
  return moves;
}

}  // namespace

TEST(DeepBot, PlaysWholeGamesTheSameForASeed) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  DeepBot a(small_params(3),
            backend(std::make_shared<CpuRolloutValues>(nwl23(), synthetic_leaf())));
  DeepBot b(small_params(3),
            backend(std::make_shared<CpuRolloutValues>(nwl23(), synthetic_leaf())));
  const std::vector<Move> first = play(a);
  EXPECT_GT(first.size(), 10u);
  EXPECT_EQ(play(b), first);
}

// Static equity only chooses the candidates; the value network chooses among them.
TEST(DeepBot, PlaysTheCandidateTheValueNetworkFavours) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  const Board board;
  const Rack rack = Rack::from_string("AEINRST");
  const Rack hidden;
  const MoveRequest req{board, nwl23(), rack, hidden, 0, 0, 86};
  const std::vector<Move> ranked = equity_top_k(req, 4);
  ASSERT_EQ(ranked.size(), 4u);
  Board favoured = board;
  favoured.apply(ranked[3]);
  DeepBot bot(small_params(1), backend(std::make_shared<FavouringValues>(favoured)));
  EXPECT_EQ(bot.make_move(req).move, ranked[3]);
}

TEST(DeepBot, ValuesEachCandidateAtThePositionAfterIt) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  const Board board;
  const Rack rack = Rack::from_string("AEINRST");
  const Rack hidden;
  const MoveRequest req{board, nwl23(), rack, hidden, 30, 12, 86};
  const std::vector<Move> moves = equity_top_k(req, 2);
  const std::vector<WeightedLeave> opp = {{Rack::from_string("QU"), 0.25},
                                          {Rack::from_string("EE"), 0.75}};
  auto values = std::make_shared<RecordingValues>();
  DeepBot bot(small_params(1), backend(values));
  EXPECT_EQ(bot.values(req, moves, opp).size(), moves.size());
  ASSERT_EQ(values->seen.size(), 4u);
  for (size_t i = 0; i < 4; ++i) {
    const Move& m = moves[i / 2];
    const CpuLeaf& leaf = values->seen[i];
    Rack leave = rack;
    for (int g = 0; g < m.num_glyphs(); ++g) leave.remove(m.glyph(g).rack_tile());
    EXPECT_EQ(leaf.leaves[0], leave);
    EXPECT_EQ(leaf.leaves[1], opp[i % 2].leave);
    EXPECT_EQ(leaf.scores[0], 30 + m.score());
    EXPECT_EQ(leaf.scores[1], 12);
    EXPECT_EQ(leaf.board.num_tiles(), m.num_glyphs());
  }
}

// Moving first, the opponent has kept nothing yet, as the value network's
// training rows have it; after its first move, the leaves are its rack less
// what it played.
TEST(DeepBot, DrawsTheOpponentsLeavesAtTheLengthItKept) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  auto first = std::make_shared<RecordingValues>();
  DeepBot a(small_params(1), backend(first));
  const std::vector<Move> moves = play(a, /*first=*/true);
  ASSERT_FALSE(first->seen.empty());
  EXPECT_EQ(first->seen.front().leaves[1].size(), 0);

  auto second = std::make_shared<RecordingValues>();
  DeepBot b(small_params(1), backend(second));
  const std::vector<Move> replies = play(b, /*first=*/false);
  ASSERT_FALSE(second->seen.empty());
  // HastyBot's opening move kept RACK_SIZE minus the tiles it played.
  EXPECT_EQ(second->seen.front().leaves[1].size(), RACK_SIZE - replies.front().num_glyphs());
}

// A pass keeps the whole rack, a leave longer than the leave table holds:
// the opponent's leaves are then racks of the tiles DeepBot cannot see.
TEST(DeepBot, DrawsAWholeRackAfterTheOpponentPasses) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  auto values = std::make_shared<RecordingValues>();
  DeepBot bot(small_params(1), backend(values));
  PassingBot passer;
  Game g(bot, passer, nwl23(), /*seed=*/1);
  g.play();
  const auto after_pass = std::ranges::find_if(
    values->seen, [](const CpuLeaf& leaf) { return leaf.leaves[1].size() > 0; });
  ASSERT_NE(after_pass, values->seen.end());
  EXPECT_EQ(after_pass->leaves[1].size(), RACK_SIZE);
}

TEST(DeepBot, AsksTheModelForTheOpponentsLeaveAtEachModelledTurn) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  int calls = 0;
  belief::LeaveParamsFn predict = [&](const float*, int count, belief::LeaveParams* out) {
    ++calls;
    ASSERT_EQ(count, 1);
    out[0] = belief::LeaveParams{};
  };
  DeepBot bot(small_params(4),
              backend(std::make_shared<CpuRolloutValues>(nwl23(), synthetic_leaf()), predict));
  play(bot);
  EXPECT_GE(calls, 5);  // every turn but the first, a bingo's or a pass's, and the late ones
}

TEST(DeepBot, ItsDecisionReportsEachCandidatesValue) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  const Board board;
  const Rack rack = Rack::from_string("AEINRST");
  const Rack hidden;
  const MoveRequest req{board, nwl23(), rack, hidden, 0, 0, 86};
  const std::vector<Move> ranked = equity_top_k(req, 4);
  Board favoured = board;
  favoured.apply(ranked[2]);
  DeepBot bot(small_params(1), backend(std::make_shared<FavouringValues>(favoured)));
  const MoveDecision d = bot.make_move(req);
  ASSERT_EQ(d.values.size(), ranked.size());
  for (size_t i = 0; i < ranked.size(); ++i) {
    EXPECT_EQ(d.values[i].move, ranked[i]);
    EXPECT_DOUBLE_EQ(d.values[i].value, i == 2 ? 1.0 : 0.0);
  }
  EXPECT_EQ(d.move, ranked[2]);
}

// A candidate that empties the bag is valued like any other.
TEST(DeepBot, ValuesTheCandidatesThatEmptyTheBag) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  const Board board;
  const Rack rack = Rack::from_string("AEINRST");
  const Rack hidden;
  const MoveRequest req{board, nwl23(), rack, hidden, 0, 0, 3};
  const std::vector<Move> ranked = equity_top_k(req, 4);
  ASSERT_TRUE(std::ranges::any_of(ranked, [](const Move& m) { return m.num_glyphs() >= 3; }));
  Board favoured = board;
  favoured.apply(ranked[1]);
  DeepBot bot(small_params(1), backend(std::make_shared<FavouringValues>(favoured)));
  const MoveDecision d = bot.make_move(req);
  ASSERT_EQ(d.values.size(), ranked.size());
  EXPECT_EQ(d.move, ranked[1]);
}

// A value is the value network's weighted mean over the leaves: with a leaf
// that wins only where the opponent holds the Q, the leave weights are the
// value.
TEST(DeepBot, AValueIsTheValueNetworksMeanOverTheLeavesWeighted) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  const Board board;
  const Rack rack = Rack::from_string("AEINRST");
  const Rack hidden;
  const MoveRequest req{board, nwl23(), rack, hidden, 0, 0, 86};
  const std::vector<Move> moves = equity_top_k(req, 1);
  DeepBot bot(small_params(1), backend(std::make_shared<QHolderLoses>()));
  const std::vector<double> v =
    bot.values(req, moves, {{Rack::from_string("QU"), 0.25}, {Rack::from_string("EE"), 0.75}});
  ASSERT_EQ(v.size(), 1u);
  EXPECT_DOUBLE_EQ(v[0], 0.75);
}

// The value network is asked whole candidates at a time, no more than
// kLeavesPerCall leaves a call, and each candidate's value is as one call would
// have it.
TEST(DeepBot, AsksTheValueNetworkAFewCandidatesAtATime) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  const Board board;
  const Rack rack = Rack::from_string("AEINRST");
  const Rack hidden;
  const MoveRequest req{board, nwl23(), rack, hidden, 0, 0, 86};
  const std::vector<Move> moves = equity_top_k(req, 5);
  ASSERT_EQ(moves.size(), 5u);
  // Two candidates' leaves fit in a call, a quarter of them holding the Q.
  const size_t n = DeepBot::kLeavesPerCall / 2 - 1;
  std::vector<WeightedLeave> opp;
  for (size_t i = 0; i < n; ++i)
    opp.push_back({Rack::from_string(i % 4 == 0 ? "QU" : "EE"), 1.0 / double(n)});
  auto recorder = std::make_shared<CallRecorder>();
  DeepBot bot(small_params(1), backend(recorder));
  const std::vector<double> v = bot.values(req, moves, opp);
  EXPECT_EQ(recorder->sizes, (std::vector<size_t>{2 * n, 2 * n, n}));
  const double expected = double(n - (n + 3) / 4) / double(n);
  for (double x : v) EXPECT_NEAR(x, expected, 1e-12);
}

TEST(DeepBot, RepeatedDrawsAreValuedOnceWeightedByTheirCount) {
  const std::vector<WeightedLeave> w =
    weighted_leaves({Rack::from_string("AB"), Rack::from_string("CD"), Rack::from_string("BA"),
                     Rack::from_string("AB")});
  ASSERT_EQ(w.size(), 2u);
  EXPECT_EQ(w[0].leave, Rack::from_string("AB"));
  EXPECT_DOUBLE_EQ(w[0].weight, 0.75);
  EXPECT_DOUBLE_EQ(w[1].weight, 0.25);
}

TEST(DeepBot, EqualWeightsKeepEveryDraw) {
  const std::vector<WeightedLeave> w =
    equal_weights({Rack::from_string("AB"), Rack::from_string("CD"), Rack::from_string("AB")});
  ASSERT_EQ(w.size(), 3u);
  EXPECT_EQ(w[2].leave, Rack::from_string("AB"));
  for (const WeightedLeave& x : w) EXPECT_DOUBLE_EQ(x.weight, 1.0 / 3.0);
}

// Under a noisy leaf, every draw is valued, repeats included: each call holds
// the candidates times the draws, even where the opponent's leave is known to
// be empty (DeepBot's first turn here), which is played out once per draw.
TEST(DeepBot, ANoisyLeafValuesEveryDraw) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  auto noisy = std::make_shared<NoisyRecorder>();
  DeepBot::Params p = small_params(1);
  p.opp_leaves = 64;  // far more draws than one-tile leaves the pool can hold
  DeepBot bot(p, backend(noisy));
  play(bot);
  ASSERT_FALSE(noisy->sizes.empty());
  EXPECT_TRUE(std::ranges::any_of(noisy->sizes, [](size_t n) { return n >= 64; }));
  EXPECT_EQ(noisy->sizes.front(), size_t(p.candidates) * 64);  // before the opponent's first move
  for (size_t n : noisy->sizes) EXPECT_EQ(n % 64, 0u) << n;
}

TEST(DeepBot, TheBestValueIsTheEarliestOnTies) {
  const Move m = Move::pass();
  EXPECT_EQ(best_value({{m, 0.2}, {m, 0.5}, {m, 0.5}, {m, 0.1}}), 1u);
  EXPECT_EQ(best_value({{m, 0.7}}), 0u);
}

// An exploratory draw stays among the `moves` best, the best alone at one
// move or a temperature near 0.
TEST(DeepBot, AnExploratoryDrawIsAmongTheBestFew) {
  const Move m = Move::pass();
  const std::vector<CandidateValue> values = {{m, 0.1}, {m, 0.5}, {m, 0.49}, {m, 0.2}, {m, 0.48}};
  std::mt19937_64 rng(3);
  std::array<int, 5> counts{};
  for (int i = 0; i < 3000; ++i) ++counts[explore_pick(values, 3, 1e6, rng)];
  EXPECT_EQ(counts[0] + counts[3], 0);
  for (size_t i : {1u, 2u, 4u}) EXPECT_NEAR(counts[i], 1000, 150) << i;
  for (int i = 0; i < 20; ++i) {
    EXPECT_EQ(explore_pick(values, 1, 1e6, rng), 1u);
    EXPECT_EQ(explore_pick(values, 5, 1e-6, rng), 1u);
  }
}

// Each move's probability is proportional to exp(value / temperature): two
// moves 0.02 apart at temperature 0.02 are drawn e to 1.
TEST(DeepBot, AnExploratoryDrawWeighsByTemperature) {
  const Move m = Move::pass();
  const std::vector<CandidateValue> values = {{m, 0.40}, {m, 0.42}};
  std::mt19937_64 rng(5);
  int best = 0;
  constexpr int kDraws = 20000;
  for (int i = 0; i < kDraws; ++i) best += explore_pick(values, 2, 0.02, rng) == 1 ? 1 : 0;
  EXPECT_NEAR(double(best) / kDraws, std::exp(1.0) / (1 + std::exp(1.0)), 0.015);
}

namespace {

// DeepBot's moves in a game against itself opening with `plies` exploratory
// plies, and the plies the game recorded as its random opening.
std::pair<std::vector<Move>, int> self_play(const DeepBot::Params& params, int plies) {
  DeepBot a(params, backend(std::make_shared<CpuRolloutValues>(nwl23(), synthetic_leaf())));
  DeepBot b(params, backend(std::make_shared<CpuRolloutValues>(nwl23(), synthetic_leaf())));
  Game g(a, b, nwl23(), /*seed=*/1);
  g.set_random_opening(plies);
  g.play();
  const GameLogStorage log = g.extract_log();
  std::vector<Move> moves;
  for (const TurnRecord& t : log.turns) moves.push_back(t.move);
  return {moves, log.num_random_opening_plies};
}

}  // namespace

// The game's random opening asks DeepBot for its exploratory moves: drawn
// among one move, they are its own play; among a few at a high temperature,
// the opening strays from it.
TEST(DeepBot, ARandomOpeningPlaysItsExploratoryMoves) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  DeepBot::Params greedy = belief_params(8);
  greedy.explore_moves = 1;
  const auto [own, none] = self_play(greedy, 0);
  const auto [opened, plies] = self_play(greedy, 4);
  EXPECT_EQ(none, 0);
  EXPECT_EQ(plies, 4);
  EXPECT_EQ(opened, own);
  DeepBot::Params wide = greedy;
  wide.explore_moves = 8;
  wide.explore_temperature = 1.0;
  const auto [explored, explored_plies] = self_play(wide, 4);
  EXPECT_EQ(explored_plies, 4);
  EXPECT_NE(std::vector<Move>(explored.begin(), explored.begin() + 4),
            std::vector<Move>(own.begin(), own.begin() + 4));
}

// In belief mode a candidate is one leaf, under the turn's belief: before the
// opponent's first move an empty leave, then the model's parameters with the
// moments of the belief they make.
TEST(DeepBot, InBeliefModeEachCandidateIsOneLeafUnderTheBelief) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  belief::LeaveParamsFn predict = [](const float*, int count, belief::LeaveParams* out) {
    for (int i = 0; i < count; ++i) out[i] = {.theta = {}, .a = 0.02f, .b = 0.001f};
  };
  auto recorder = std::make_shared<BeliefRecorder>();
  const DeepBot::Params p = belief_params(4);
  DeepBot bot(p, backend(recorder, predict));
  play(bot);
  EXPECT_TRUE(recorder->all_in_belief_mode);
  for (size_t n : recorder->sizes) EXPECT_LE(n, size_t(p.candidates));
  ASSERT_FALSE(recorder->beliefs.empty());
  EXPECT_EQ(recorder->beliefs.front().length, 0);  // before the opponent's first move
  const auto modelled = std::ranges::find_if(recorder->beliefs, [](const belief::LeaveSummary& b) {
    return b.length > 0 && b.length < RACK_SIZE;
  });
  ASSERT_NE(modelled, recorder->beliefs.end());
  EXPECT_EQ(modelled->params.a, 0.02f);
  EXPECT_GT(modelled->value_sd, 0.0);
  double tiles = 0;
  for (double e : modelled->expected) tiles += e;
  EXPECT_NEAR(tiles, modelled->length, 1e-9);
}

// With no cap on the candidates, the greedy player values every legal move,
// one leaf each.
TEST(DeepBot, ValuesEveryLegalMoveWithNoCap) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  const Board board;
  const Rack rack = Rack::from_string("AEINRST");
  const Rack hidden;
  const MoveRequest req{board, nwl23(), rack, hidden, 0, 0, 86};
  const size_t legal = equity_top_k(req, INT_MAX).size();
  auto recorder = std::make_shared<BeliefRecorder>();
  DeepBot bot(belief_params(0), backend(recorder));
  const MoveDecision d = bot.make_move(req);
  EXPECT_EQ(d.values.size(), legal);
  EXPECT_EQ(recorder->sizes, std::vector<size_t>{legal});
}

TEST(DeepBot, BeliefModeRefusesANoisyLeaf) {
  EXPECT_THROW(DeepBot(belief_params(4), backend(std::make_shared<NoisyRecorder>())),
               util::Exception);
}

namespace {

// A game of `bot`, in seat 0, against HastyBot from a fixed deal.
GameLogStorage play_log(Agent& bot) {
  HastyBot hasty({.thread_id = 0, .name = "HastyBot"});
  Game g(bot, hasty, nwl23(), /*seed=*/1);
  g.play();
  return g.extract_log();
}

// Seat 0's turns with tiles in the bag: the turns DeepBot values.
int valued_turns(const GameLogStorage& log) {
  int n = 0;
  for (const TurnRecord& t : log.turns) n += t.player == 0 && t.bag_size_before > 0 ? 1 : 0;
  return n;
}

}  // namespace

// The values in static equity's order: the best at rank 30, the best of the
// top 5 at rank 2, of the top 20 at rank 12.
TEST(DeepBot, APrefilterRecordIsTheBestsRankAndEachCutoffsShortfall) {
  std::vector<CandidateValue> values(40, {Move::pass(), 0.1});
  values[1].value = 0.4;
  values[11].value = 0.6;
  values[29].value = 0.9;
  const PrefilterTurn r = prefilter_turn(values);
  EXPECT_EQ(r.legal, 40);
  EXPECT_EQ(r.valued, 40);
  EXPECT_EQ(r.best_rank, 30);
  // K = 5, 10, 20, 50, 100: the last two hold every move.
  const std::array<float, 5> want = {0.5f, 0.5f, 0.3f, 0.0f, 0.0f};
  for (size_t k = 0; k < want.size(); ++k) EXPECT_FLOAT_EQ(r.shortfall[k], want[k]) << k;
}

TEST(DeepBot, AGreedyPlayerRecordsEveryTurnsPrefilterAndACappedOneNone) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  DeepBot greedy(belief_params(0),
                 backend(std::make_shared<CpuRolloutValues>(nwl23(), synthetic_leaf())));
  const GameLogStorage log = play_log(greedy);
  ASSERT_EQ(int(log.prefilter.size()), valued_turns(log));
  for (const PrefilteredTurn& t : log.prefilter) {
    EXPECT_EQ(log.turns[size_t(t.turn)].player, 0);
    EXPECT_GE(t.record.best_rank, 1);
    EXPECT_LE(t.record.best_rank, t.record.legal);
    EXPECT_EQ(t.record.valued, t.record.legal);
  }
  DeepBot capped(belief_params(4),
                 backend(std::make_shared<CpuRolloutValues>(nwl23(), synthetic_leaf())));
  EXPECT_TRUE(play_log(capped).prefilter.empty());
  // Its records are its own turns' values, not a test's: no labels.
  EXPECT_TRUE(log.action_values.empty());
}

namespace {

DeepBot::Params searching_params() {
  DeepBot::Params p = belief_params(4);
  p.search = true;
  p.search_params = {.candidates = 3, .deals = 2, .first_deals = 2, .plies = 2, .ply_moves = 3};
  return p;
}

std::vector<Move> moves_of(const GameLogStorage& log) {
  std::vector<Move> out;
  for (const TurnRecord& t : log.turns) out.push_back(t.move);
  return out;
}

}  // namespace

// The search, not the greedy values, picks the move: the same deal played
// greedily goes another way, and a seed replays the searched game exactly.
TEST(DeepBot, ASearchingBotPlaysTheSearchsBestTheSameForASeed) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  const auto make = [](const DeepBot::Params& p) {
    return DeepBot(p, backend(std::make_shared<CpuRolloutValues>(nwl23(), synthetic_leaf())));
  };
  DeepBot greedy = make(belief_params(4));
  DeepBot searching = make(searching_params());
  DeepBot again = make(searching_params());
  const std::vector<Move> searched = moves_of(play_log(searching));
  EXPECT_GT(searched.size(), 10u);
  EXPECT_NE(searched, moves_of(play_log(greedy)));
  EXPECT_EQ(moves_of(play_log(again)), searched);
}

TEST(DeepBot, TheSearchNeedsBeliefMode) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  DeepBot::Params p = searching_params();
  p.belief_mode = false;
  EXPECT_THROW(DeepBot(p, backend(std::make_shared<CpuRolloutValues>(nwl23(), synthetic_leaf()))),
               util::Exception);
}

namespace {

// A play of `n` tiles at row 7 from column 0 scoring `score`, the first a
// blank if `blank`.
Move row_play(int score, bool blank, int n = 2) {
  std::array<Glyph, 2> glyphs = {
    blank ? Glyph::of_blank(Tile::from_char('A')) : Glyph::of(Tile::from_char('A')),
    Glyph::of(Tile::from_char('T'))};
  return Move::play(true, 7, uint16_t((1u << n) - 1), uint16_t(score), glyphs.data(), n);
}

}  // namespace

// The blank rule leaves unvalued only the plays of a blank 40 or more points
// below the turn's top score.
TEST(DeepBot, TheBlankRuleSkipsOnlyFarWorsePlaysOfABlank) {
  const std::vector<Move> moves = {row_play(60, false), row_play(25, true), row_play(20, true),
                                   row_play(10, false), Move::pass()};
  EXPECT_EQ(blank_rule_kept(moves), (std::vector<size_t>{0, 1, 3, 4}));
}

// Testing every turn makes a record at each of them, with the moves it valued
// as the turn's action-value labels, and the player still plays its own
// top-candidate moves; a record beyond the keep cutoff marks its game.
TEST(DeepBot, ATestTurnRecordsAndLabelsWithoutChangingTheMove) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  DeepBot plain(belief_params(4),
                backend(std::make_shared<CpuRolloutValues>(nwl23(), synthetic_leaf())));
  DeepBot::Params p = belief_params(4);
  p.prefilter_probability = 1.0;
  p.prefilter_keep_k = 2;
  DeepBot tested(p, backend(std::make_shared<CpuRolloutValues>(nwl23(), synthetic_leaf())));
  const GameLogStorage want = play_log(plain);
  const GameLogStorage log = play_log(tested);
  ASSERT_EQ(log.turns.size(), want.turns.size());
  for (size_t t = 0; t < log.turns.size(); ++t) EXPECT_EQ(log.turns[t].move, want.turns[t].move);
  ASSERT_GT(log.prefilter.size(), 5u);
  EXPECT_LE(int(log.prefilter.size()), valued_turns(log));
  bool kept = false;
  for (const PrefilteredTurn& t : log.prefilter) {
    EXPECT_EQ(log.turns[size_t(t.turn)].player, 0);
    EXPECT_GE(t.record.legal, t.record.valued);
    EXPECT_GE(t.record.valued, 1);
    EXPECT_LE(t.record.best_rank, t.record.legal);
    EXPECT_EQ(t.record.keep, t.record.best_rank > 2);
    EXPECT_FALSE(t.record.exploring);
    kept |= t.record.keep;
  }
  EXPECT_TRUE(kept);
  // A record of more than one legal move has its valued moves as labels.
  size_t labeled = 0;
  for (const PrefilteredTurn& t : log.prefilter) {
    if (t.record.legal == 1) continue;
    ASSERT_LT(labeled, log.action_values.size());
    const ActionValuedTurn& l = log.action_values[labeled++];
    EXPECT_EQ(l.turn, t.turn);
    EXPECT_EQ(int(l.moves.size()), t.record.valued);
    for (const CandidateValue& m : l.moves) {
      EXPECT_GE(m.value, 0.0);
      EXPECT_LE(m.value, 1.0);
    }
  }
  EXPECT_EQ(labeled, log.action_values.size());
}

// A test at an exploratory move says so.
TEST(DeepBot, ATestAtAnExploratoryMoveIsMarked) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  DeepBot::Params p = belief_params(4);
  p.prefilter_probability = 1.0;
  DeepBot a(p, backend(std::make_shared<CpuRolloutValues>(nwl23(), synthetic_leaf())));
  DeepBot b(p, backend(std::make_shared<CpuRolloutValues>(nwl23(), synthetic_leaf())));
  Game g(a, b, nwl23(), /*seed=*/1);
  g.set_random_opening(3);
  g.play();
  const GameLogStorage log = g.extract_log();
  ASSERT_GT(log.prefilter.size(), 3u);
  for (const PrefilteredTurn& t : log.prefilter)
    EXPECT_EQ(t.record.exploring, t.turn < 3) << t.turn;
}

// The monte-carlo leaf (sim/monte_carlo_leaf_values.h) plays each leaf out
// once: its values are the same on every call and follow a lead no game can
// overturn.
TEST(MonteCarloLeafValues, PlaysEachLeafOutToItsOutcome) {
  if (!have_data()) GTEST_SKIP() << "no NWL23 lexicon or leave values";
  const Board board;
  const Rack rack = Rack::from_string("AEINRST");
  const Rack hidden;
  const MoveRequest req{board, nwl23(), rack, hidden, 0, 0, 86};
  const Move opening = equity_top_k(req, 1).front();
  const RolloutStart s = make_rollout_start(board, rack, 0, 0, opening, 0);
  const CpuLeaf ahead{s.board, {s.leave, Rack{}}, {1000, 0}};
  const CpuLeaf behind{s.board, {s.leave, Rack{}}, {0, 1000}};
  const std::vector<const CpuLeaf*> leaves{&ahead, &behind};
  MonteCarloLeafValues values(nwl23());
  EXPECT_TRUE(values.noisy());
  const std::vector<Wld> first = values.predict_wld(leaves);
  EXPECT_EQ(values.predict_wld(leaves), first);
  EXPECT_EQ(first[0], (Wld{1.0f, 0.0f, 0.0f}));
  EXPECT_EQ(first[1], (Wld{0.0f, 0.0f, 1.0f}));
}
