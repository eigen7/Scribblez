#pragma once

// DeepBot (--type=deepbot): the value network (py/scribblez/value_net)
// as a player (docs/plans/deep_bot.md); the harness that measures how good an
// evaluator the value network is, and the self-play player whose games it trains on.
// Each turn it values each of HastyBot's top `candidates` moves by static equity, or every
// legal move, at the position right after it, from its own side with the
// opponent to move (encoding/value_net_input_encoder.h), which is the row the
// value network trained on at every post-move turn of its games. The opponent's leave,
// which the game hides, enters the row in one of the value network's two modes:
//   - known mode: `opp_leaves` values drawn from the rack inference model's
//     belief at stratified quantiles (every draw empty where the leave is
//     known to be empty, and a random rack of the unseen tiles after a pass,
//     which kept the whole rack), and a candidate's value is the mean of the
//     value network's win value over them; draws that land on the same leave are valued
//     once, weighted by their count, except under a noisy leaf (the
//     monte-carlo leaf), where each draw gets a playout of its own;
//   - belief mode: the belief itself, summarized as the .belief sidecar
//     summarizes it for the value network's training rows (belief::summarize), so a
//     candidate is one evaluation. With every legal move as a candidate, this
//     is the greedy player of docs/plans/deep_bot.md's self-play.
// It plays the best value, the earlier candidate (the better static equity)
// on ties, and its decision reports the candidates' values
// (MoveDecision::values). With `search` (belief mode only), it instead plays
// the best of the labeled-turn search (sim/labeled_turn_search.h) over the
// best of those values: each searched candidate is played a few greedy plies
// on over deals drawn from its belief, and valued by the value network at the
// cutoff. At a random opening's turn its exploratory move
// draws among its `explore_moves` best values instead, each with probability
// proportional to exp(value / `explore_temperature`)
// (docs/plans/deep_bot_cheap_self_play.md, "Exploration").
//
// The prefilter research's test (docs/plans/deep_bot_cheap_self_play.md,
// "The prefilter dataset") reports a turn's prefilter record
// (MoveDecision::prefilter, agent/prefilter_turn.h) for the .prefilter
// sidecar: at every turn with every legal move as a candidate, and otherwise
// at a `prefilter_probability` share of turns, drawn by the turn's seed. A
// test turn values every legal move separately from its normal candidates, so
// it plays the move a turn without the test would. It skips a rack with
// both blanks, whose legal moves run to the tens of thousands, and leaves
// unvalued a play of a blank that scores kBlankRuleMargin or more below the
// turn's highest-scoring move (blank_rule_kept). The moves it valued, with
// their values, are also the turn's action-value labels
// (MoveDecision::action_values; docs/plans/deep_bot_action_values.md). A record whose best ranks
// beyond `prefilter_keep_k` marks its game to keep in the prefilter_misses
// .slog (binlog::BinaryLogWriter). A candidate that empties
// the bag is valued like any other, since the value network trains on every turn the
// game did not end at. Hidden leaves only, before the endgame:
// EndgameAgent<DeepBot> solves the turns with the bag empty.

#include "agent/agent.h"
#include "belief/leave_history_recorder.h"
#include "belief/leave_params.h"
#include "belief/leave_query.h"
#include "belief/leave_sampler.h"
#include "belief/leave_summary.h"
#include "lexicon/leave_value_arrays.h"
#include "sim/labeled_turn_search.h"
#include "sim/rollout_values.h"

#include <boost/program_options/options_description.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace scribblez {

// One of the opponent's leaves a candidate is valued over, and its share of
// the value. In belief mode, `belief` stands for the leave, which is empty.
struct WeightedLeave {
  Rack leave{};
  double weight = 1.0;
  std::shared_ptr<const belief::LeaveSummary> belief{};
};

// The distinct leaves of `draws`, in order of first appearance, each weighted
// by its share of them.
std::vector<WeightedLeave> weighted_leaves(const std::vector<Rack>& draws);

// Every draw of `draws`, repeats included, each weighted equally.
std::vector<WeightedLeave> equal_weights(const std::vector<Rack>& draws);

class DeepBot : public Agent {
 public:
  static constexpr const char* kType = "deepbot";
  // The --value-model that values leaves by playouts instead of a network:
  // what a perfect network would predict (sim/monte_carlo_leaf_values.h).
  static constexpr const char* kMonteCarloLeaf = "monte-carlo";
  static constexpr bool kPreEndgameByDefault = false;

  struct Params {
    int thread_id = 0;
    std::string name;
    // The value network (a value_net ONNX export), "synthetic" for
    // the CPU reference's logistic leaf (tests), or kMonteCarloLeaf for the
    // value network's target computed by playouts, one per opponent leave
    // drawn. Read by the factory.
    std::string value_model{};
    std::string value_precision = "fp16";
    // Rows per value network call, as games' leaves are gathered: calls of a
    // few hundred rows are the fastest per row
    // (docs/deep_bot_phase0_results.md#value-network-throughput).
    int value_rows = 256;
    // The rack inference model (ONNX) the opponent's leaves are drawn from.
    // Read by the factory, which requires it.
    std::string rack_inference{};
    int candidates = 10;  // HastyBot's best by static equity; 0 for every legal move
    // Value each candidate once in belief mode, rather than over opp_leaves
    // draws in known mode. Needs a value network, not a noisy leaf.
    bool belief_mode = false;
    int opp_leaves = 16;  // the opponent's leaves each candidate is valued over
    // An exploratory move's draw: among the best `explore_moves` values, at
    // this temperature in win probability.
    int explore_moves = 5;
    double explore_temperature = 0.02;
    // The share of turns the prefilter research tests; moot with every legal
    // move as a candidate, where every turn has a record.
    double prefilter_probability = 0.0;
    int prefilter_keep_k = 50;  // a record whose best ranks beyond this keeps its game
    // Play the search's best rather than the best value; needs belief mode.
    bool search = false;
    LabeledSearchParams search_params{};
    uint64_t seed = 0;
  };

  // What DeepBot values candidates with: the value network (shared by every
  // game of the process, which gathers concurrent games' leaves into one
  // call), and the rack inference model's forward pass with the leave table
  // its beliefs are over. An empty `predict` draws the opponent's leaves from
  // the unseen tiles uniformly (tests).
  struct Backend {
    std::shared_ptr<LeafValues> values;
    belief::LeaveParamsFn predict;
    std::shared_ptr<const LeaveValueArrays> table;
  };

  // Builds the backend Params names (deep_bot_factory.cpp, which reaches CUDA
  // and TensorRT).
  explicit DeepBot(const Params& params);
  DeepBot(const Params& params, Backend backend);

  MoveDecision make_move(const MoveRequest& req) override;
  MoveDecision exploratory_move(const MoveRequest& req, std::mt19937_64& rng) override;
  void begin_game(const BeginGameRequest& req) override;
  void observe_turn(const MoveRequest& req) override;
  void observe_move(const Move& move) override;

  // Build from `--player "--type=deepbot [options]"` tokens, with --type and
  // --name already stripped. Throws on bad input.
  static std::unique_ptr<DeepBot> from_spec(const std::vector<std::string>& tokens, int thread_id,
                                            const std::string& name);
  static std::string options_help();
  // Parse DeepBot's options, plus any a derived agent registered in `extra`.
  static Params parse_params(const std::vector<std::string>& tokens, int thread_id,
                             const std::string& name,
                             boost::program_options::options_description& extra,
                             const char* type_label);

  // Each candidate's value: the mean of the value network's win value over the
  // opponent's leaves `opp`, weighted, from the side of the player who moves
  // `moves`. The value network is asked a few candidates at a time (kLeavesPerCall), so memory
  // stays bounded however many candidates and leaves there are. Public for the
  // tests.
  std::vector<double> values(const MoveRequest& req, const std::vector<Move>& moves,
                             const std::vector<WeightedLeave>& opp) const;

  // The most leaves one call of the value network is asked about, but never fewer
  // than one candidate's: each is a post-move board (~6 KB), and an analysis
  // over every legal move (THAN's ~20,000) at a hundred leaves would
  // otherwise hold tens of GB.
  static constexpr size_t kLeavesPerCall = 16384;

  // A test turn's moves: every legal move in static equity's order, with its
  // value where the blank rule kept it (`kept[i]`) and 0 where it did not. A
  // test turn's record and labels are made from it; public for the prefilter
  // viewer (search_budget_tool --measure prefilter), which shows the moves.
  struct PrefilterRanking {
    std::vector<CandidateValue> moves;
    std::vector<bool> kept;

    // The turn's prefilter record.
    PrefilterTurn record() const;
    // The moves valued, with their values: the turn's action-value labels;
    // none at a lone legal move.
    std::vector<CandidateValue> valued() const;
  };
  PrefilterRanking prefilter_ranking(const MoveRequest& req, const belief::LeaveQuery& q) const;

 private:
  // values() of the candidates `moves`, written to `out`.
  void value_chunk(const MoveRequest& req, std::span<const Move> moves,
                   const std::vector<WeightedLeave>& opp, std::span<double> out) const;
  // `moves` and their values over this turn's opponent leaves (values()).
  std::vector<CandidateValue> valued(const MoveRequest& req, const std::vector<Move>& moves,
                                     const belief::LeaveQuery& q) const;
  // The opponent's leaves this turn's candidates are valued over: the belief
  // in belief mode, every draw under a noisy leaf (equal_weights), else the
  // distinct draws (weighted_leaves).
  std::vector<WeightedLeave> opp_leaves(const belief::LeaveQuery& q) const;
  // This turn's params_.opp_leaves draws of the opponent's leave.
  std::vector<Rack> opp_draws(const belief::LeaveQuery& q) const;
  // Add to `decision`, decided at `req` with the belief query `q`, the turn's
  // prefilter record and, at a test turn, its action-value labels; nothing at
  // a turn that has neither.
  void record_test(const MoveRequest& req, const belief::LeaveQuery& q,
                   MoveDecision& decision) const;
  // Whether this turn is a test turn: drawn by its seed, never with both
  // blanks on the rack.
  bool tests_this_turn(const MoveRequest& req) const;
  // The search's best move over `values`, the turn's candidates valued at
  // `req`, whose belief query was `q`.
  Move searched_move(const MoveRequest& req, const belief::LeaveQuery& q,
                     const std::vector<CandidateValue>& values) const;
  uint64_t turn_seed() const;

  Params params_;
  Backend backend_;
  belief::LeaveHistoryRecorder recorder_;
  int ply_ = 0;         // moves observed this game
  uint64_t games_ = 0;  // games begun
};

// The index of the best of `values`, the earliest on ties.
size_t best_value(const std::vector<CandidateValue>& values);

// The prefilter record of a turn whose every legal move `values` holds, in
// static equity's order, every one valued. A move left unvalued may stand at
// value 0, a certain loss, which is never the best.
PrefilterTurn prefilter_turn(const std::vector<CandidateValue>& values);

// The points below the turn's highest-scoring move at which a test turn
// leaves a play of a blank unvalued: it gives up those points and the
// blank's leave value together, so it is not the value network's best.
inline constexpr int kBlankRuleMargin = 40;

// The indices of `moves` a test turn values: all but the plays that place a
// blank and score kBlankRuleMargin or more below the highest-scoring move.
std::vector<size_t> blank_rule_kept(const std::vector<Move>& moves);

// An exploratory draw's index into `values`: one of the `moves` best (the
// earlier on ties), with probability proportional to
// exp(value / `temperature`).
size_t explore_pick(const std::vector<CandidateValue>& values, int moves, double temperature,
                    std::mt19937_64& rng);

}  // namespace scribblez
