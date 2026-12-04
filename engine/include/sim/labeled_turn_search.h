#pragma once

// A labeled turn's search (docs/plans/deep_bot.md, "A labeled turn's search"):
// searched values of the mover's best candidates, the targets the value
// network trains on at labeled turns, each from the mover's side.
//
// The candidates are the value network's best `candidates` moves by the greedy turn's
// single belief-mode evaluation of every legal move, which the caller makes
// (agent/deep_bot.h). Each is played out over deals paired across the
// candidates: deal i seats the opponent's leave drawn i-th from the mover's
// belief and orders the rest of the unseen tiles as the hasty rollouts' deal
// i does (sim/hasty_rollout_task.h's start_rollout), so the opponent's racks
// are the same for every candidate. In each deal the two players play
// `plies` greedy plies: each values static equity's top `ply_moves` with the
// value network in belief mode, under its own belief about the other's leave, and
// plays the best. The opponent's belief is the one belief::ReplyView gives it,
// which hides the mover's private history; the mover's is its own, from its
// LeaveHistoryRecorder, as in play. After the plies, or right after a move
// that empties the bag, the value network values the position in known mode, since the
// search knows both leaves; a game that ended is valued exactly.
//
// The candidates race (sim/candidate_race.h): every one gets `first_deals`
// deals, and while more remain, those clearly below the leader stop and the
// rest get twice as many, up to `deals`. A stopped candidate keeps the deals
// it got, so its value leans low: it stopped for looking bad.

#include "agent/agent.h"
#include "belief/leave_history_recorder.h"
#include "belief/leave_params.h"
#include "belief/leave_query.h"
#include "game/move.h"
#include "game/rack.h"
#include "lexicon/leave_value_arrays.h"
#include "sim/rollout_values.h"

#include <boost/program_options/options_description.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace scribblez {

class Dictionary;

struct LabeledSearchParams {
  int candidates = 50;  // the value network's best by the greedy turn's values
  int deals = 16;       // the most deals a candidate gets
  int first_deals = 4;  // every candidate's, before the race's first look
  int plies = 2;        // greedy plies before the cutoff
  int ply_moves = 50;   // static equity's best moves a ply's mover values
  double race_sigmas = 3.0;

  // Throws util::CleanException for an inconsistent combination.
  void validate() const;
};

// Options for `p`'s fields, bound to them: --search-candidates,
// --search-deals, --first-deals, --search-plies, --ply-moves and
// --race-sigmas.
boost::program_options::options_description labeled_search_options(LabeledSearchParams& p);

// The turn searched, as the mover sees it.
struct SearchRoot {
  const MoveRequest& req;  // the bag not empty
  // The mover's, after its own_query(req), which is `query`.
  const belief::LeaveHistoryRecorder& recorder;
  const belief::LeaveQuery& query;
  // Whether the opponent has moved this game: before, its leave is empty, as
  // the value network's training rows have it.
  bool opp_has_moved = true;
};

// What the search values with: the value network, and the rack inference model's
// forward pass with the leave table its beliefs are over (an empty `predict`
// takes the unseen tiles' prior; tests).
struct SearchBackend {
  LeafValues& leaf;
  const belief::LeaveParamsFn& predict;
  const LeaveValueArrays& table;
};

struct SearchedCandidate {
  Move move;
  double greedy = 0;  // its belief-mode value at the root
  // Deal i's value at its cutoff for the deals it got, from the mover's side.
  std::vector<Wld> deals;

  // The win value's mean over its deals.
  double value() const;
};

struct LabeledSearch {
  LabeledSearchParams params{};
  int legal = 0;  // the moves the greedy turn valued, of which the candidates are the best
  // The candidates searched, in the order of their greedy values.
  std::vector<SearchedCandidate> candidates{};
  std::vector<Rack> opp_leaves{};  // deal i's opponent leave
  size_t best = 0;                 // the best value among those that got every deal
  int64_t leaf_evals = 0;          // the value network's evaluations, the cost of the search
};

// Searches `root` over the best of `greedy` (every legal move with its greedy
// value), its deals drawn by `seed`.
LabeledSearch search_labeled_turn(const SearchRoot& root, const std::vector<CandidateValue>& greedy,
                                  const LabeledSearchParams& params, const SearchBackend& backend,
                                  uint64_t seed);

}  // namespace scribblez
