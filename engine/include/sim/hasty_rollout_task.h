#pragma once

// The hasty-rollout task (gpu/rollout_abi.h) on the CPU, through HastyBot:
// the reference every device implementation is checked against, rollout by
// rollout, and the CPU throughput it is measured against.
//
// A batch holds groups, starts and tasks. A group is what a chooser's
// candidates at one position share (the unseen pool, the seed, the
// opponent's leave per rollout index); a start is one candidate applied to
// the board; a task is one rollout of one start. Rollout i of every start in
// a group is the same deal, so their outcomes are paired, and a task's
// outcome depends only on its start and rollout index, never on the batch
// around it.

#include "belief/leave_summary.h"
#include "game/board.h"
#include "game/move.h"
#include "game/rack.h"
#include "game/tile_counts.h"
#include "gpu/rollout_abi.h"
#include "lexicon/dictionary.h"

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace scribblez {

// See rollout_abi::GroupAbi.
struct RolloutGroup {
  // Everything the chooser could not see before moving, less its starts'
  // opp_returned.
  TileCounts pool;
  uint64_t seed = 0;
  // Rollout i's opponent leave for i < size(); empty means the opponent's
  // whole rack is drawn.
  std::vector<Rack> opp_leaves;
};

// See rollout_abi::PositionAbi: we (the chooser) have just moved.
struct RolloutStart {
  Board board;    // natural frame, after the move
  Rack leave;     // ours
  Rack returned;  // the tiles an exchange put back in the bag
  // The opponent's, when its move just before ours was an exchange: out of
  // the group's pool, they join the bag after its refill, so the opponent
  // cannot redraw them. The same for every start of a group.
  Rack opp_returned;
  int my_score = 0;
  int opp_score = 0;
  uint32_t group = 0;
};

struct RolloutBatch {
  std::vector<RolloutGroup> groups;
  std::vector<RolloutStart> starts;
  std::vector<rollout_abi::RolloutTask> tasks;
  // Whether a run sums each start's rollouts into its maps
  // (rollout_abi::SimMaps); without it the maps come back empty.
  bool sum_maps = false;

  // Tasks for rollouts [first, first + count) of start `start`.
  void add_rollouts(uint32_t start, uint32_t first, uint32_t count);
};

// The group of a chooser holding `rack` at `board`, before moving.
RolloutGroup make_rollout_group(const Board& board, const Rack& rack, uint64_t seed);

// The start after the chooser, holding `rack` at `board` with scores
// (`my_score`, `opp_score`), makes `move`. `board` should carry its movegen
// caches, which the start's copy then updates incrementally.
RolloutStart make_rollout_start(const Board& board, const Rack& rack, int my_score, int opp_score,
                                const Move& move, uint32_t group);

// The device's layouts. A start's cross-checks are built here if its board
// lacks them. A group's opponent leaves go to the leave array from
// `leave_base` on.
rollout_abi::PositionAbi to_abi(const RolloutStart& start, const Dictionary& dict);
rollout_abi::GroupAbi to_abi(const RolloutGroup& group, uint32_t leave_base);
rollout_abi::OppLeaveAbi to_abi(const Rack& leave);
// A board as the kernels read it, its cross-checks built here if it lacks
// them: its glyph codes in its own frame, and its cross-check masks per view
// (view 1 transposed, in view coordinates), as Board keeps them.
void board_abi(const Board& board, const Dictionary& dict, uint8_t* squares,
               uint32_t (*cross_mask)[rollout_abi::kSquares]);

rollout_abi::PackedMove pack_move(const Move& m);
Move unpack_move(const rollout_abi::PackedMove& p);

// "8H ACROSS word 32", "exch ABC", or "pass"; `board` as before the move.
std::string describe_move(const Move& m, const Board& board);

// The racks a task draws, in the ABI's order: the opponent's, then ours, and
// the tiles left in the bag after both.
struct RolloutRacks {
  Rack opp;
  Rack mine;
  int bag = 0;
};
RolloutRacks rollout_racks(const RolloutBatch& batch, const rollout_abi::RolloutTask& task);

// A rollout's end state as the value network reads it (rollout_abi's
// LeafState on the host): the board, each player's rack after its last move
// before its draw, and the scores. Player 0 is us. Where `opp_belief` is set
// the row is in belief mode (encoding/value_net_input_encoder.h): my belief
// about the opponent's leave stands for it, and leaves[1] is unread.
struct CpuLeaf {
  Board board;
  std::array<Rack, 2> leaves;
  std::array<int, 2> scores;
  const belief::LeaveSummary* opp_belief = nullptr;
};

// `leaf` as the device's leaf encoder reads it: the board's glyphs and
// cross-check masks (board_abi), both leaves and the scores. The fields the
// encoder does not read (racks, bag, game over) are zero.
rollout_abi::LeafState leaf_state(const CpuLeaf& leaf, const Dictionary& dict);

// `b` as the device's leaf encoder reads it.
rollout_abi::OppBelief opp_belief_abi(const belief::LeaveSummary& b);

// Leaves as the device's leaf encoder reads them: each one's leaf_state, and
// the beliefs of those in belief mode, each distinct belief once.
struct LeafStates {
  std::vector<rollout_abi::LeafState> states;
  std::vector<rollout_abi::OppBelief> beliefs;
  std::vector<int32_t> row_belief;  // per leaf, -1 in known mode; empty if every leaf is

  // The beliefs of the rows from `first` on.
  rollout_abi::HostBeliefs host_beliefs(size_t first) const {
    return {beliefs.data(), int(beliefs.size()), row_belief.empty() ? nullptr : &row_belief[first]};
  }
};
LeafStates leaf_states(std::span<const CpuLeaf* const> leaves, const Dictionary& dict);

// One rollout's mutable state, mirroring what the device keeps per block.
struct RolloutState {
  Board board;
  std::array<Rack, 2> racks;     // 0 us, 1 the opponent
  std::array<Rack, 2> leaves{};  // each player's rack after its last move, before its draw
  std::array<int, 2> scores;
  rollout_abi::Bag bag;
  bool game_over = false;
  rollout_abi::RolloutFates fates;
};

// Rollout `rollout` of `start`, whose group is `group`, before its first ply:
// the racks drawn and the bag left in rollout_abi.h's order, so rollout i is
// the same deal for every start of the group. Each player's leave is its full
// rack, as for a player who never moves.
RolloutState start_rollout(const RolloutGroup& group, const RolloutStart& start, uint32_t rollout);

// `mover` plays `m` in rollout `rollout` of the group seeded `seed`: the move
// applied with its draw, an exchange's tiles put back, and the play-out bonus
// where it went out.
void apply_ply(RolloutState& st, int mover, const Move& m, uint64_t seed, uint32_t rollout);

// Runs every task of the batch in parallel, calling `each(k, result, leaf,
// fates)` for task k from the thread that ran it, `fates` being what the
// rollout settled of its maps (rollout_abi::RolloutFates).
using RolloutVisitor = std::function<void(size_t, const rollout_abi::RolloutResult&, const CpuLeaf&,
                                          const rollout_abi::RolloutFates&)>;
void for_each_hasty_rollout_cpu(const RolloutBatch& batch, const Dictionary& dict,
                                const RolloutVisitor& each);

// The batch's tasks in parallel, results[k] for tasks[k]. A non-null
// `leaves_out` receives the leaves of the first leaves_out->size() tasks; a
// non-null `fates_out` every task's fates.
std::vector<rollout_abi::RolloutResult> run_hasty_rollouts_cpu(
  const RolloutBatch& batch, const Dictionary& dict, std::vector<CpuLeaf>* leaves_out = nullptr,
  std::vector<rollout_abi::RolloutFates>* fates_out = nullptr);

}  // namespace scribblez
