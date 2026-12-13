#pragma once

// Replays a game to a chosen turn and encodes a training row (input and
// labels) for the position there. The game is a GameLog, either from live
// self-play or viewed from a .slog buffer.
//
// A row from a live game is byte-identical to the same row decoded from a
// .slog. It reuses its buffers between calls, so each worker thread owns one.

#include "belief/leave_summary.h"
#include "encoding/encode_context.h"
#include "encoding/game_state_encoder.h"
#include "encoding/rack_inference_input_encoder.h"
#include "encoding/square_fates.h"
#include "game/game_log.h"
#include "game/rack.h"

#include <array>
#include <span>
#include <vector>

namespace scribblez {

class Dictionary;

namespace binlog {

// The leave kept at the move of turn `move_turn`: `rack_now`, the mover's
// rack at any point before their next move, minus what they drew after it.
// The one definition of a player's leave, for either side of a position.
Rack leave_from_replay(const GameLog& g, int move_turn, const Rack& rack_now);

// The leave the opponent of turn `sampled_turn`'s mover kept at their last
// move. This is the part of their rack that open leaves makes public. Empty
// if they have not moved yet. The same for the turn's pre- and post-move
// positions.
Rack opp_leave_from_replay(const GameLog& g, int sampled_turn, const Rack& opp_rack_now);

// How a training row is augmented.
// RowAugment::opp_leave's values below 0; one of 0 or more is a .belief
// sidecar's stored draw of that index.
inline constexpr int kOppLeaveTrue = -1;    // the opponent's true leave (known mode)
inline constexpr int kOppLeaveBelief = -2;  // the .belief sidecar's belief (belief mode)

struct RowAugment {
  bool transpose = false;  // encode the transposed position (Board::transpose)
  // Rack inference: hide the observer's private history
  // (LeaveHistory::hide_private). Only tasks that record the history read it.
  bool hide_private = false;
  // Value network: which opponent's leave the row reads, kOppLeaveTrue,
  // kOppLeaveBelief or a stored draw's index. The decoder resolves it into an
  // OppLeaveOverride.
  int opp_leave = kOppLeaveTrue;
  // Seeds a row's own draws: an action-value row's sample of the moves beyond
  // its slots.
  uint64_t seed = 0;
};

// What a value network row reads in place of the opponent's true leave: a belief
// (belief mode), or another leave (known mode). Both null reads the true one.
struct OppLeaveOverride {
  const belief::LeaveSummary* belief = nullptr;
  const Rack* leave = nullptr;
};

class PositionEncoder {
 public:
  explicit PositionEncoder(const InputEncodingSpec& spec) : spec_(spec), enc_(spec) {}

  // Replays `g` up to turn `sampled_turn`'s move, or through it (but not its
  // draw) when post_move. Returns the POV player, who makes that move. With a
  // `history`, a pre-move replay also records the moves before the position
  // into it.
  int replay_to_sampled(const GameLog& g, int sampled_turn, bool post_move,
                        LeaveHistory* history = nullptr);

  // Replays, then writes one training row for `Task`, augmented by `augment`.
  // A transposed row's replayed state (board, last moves, next moves) is
  // transposed before encoding, so no encoder or target needs to know about
  // that augmentation.
  // A task that records the move history also reads `forgone`, the game's
  // forgone plays by turn (the .forgone sidecar's entries), which must cover
  // every move the history holds. `opp` replaces the opponent's leave.
  template <typename Task>
  void encode_row(const GameLog& g, int sampled_turn, bool post_move, RowAugment augment,
                  float* out_row, std::span<const belief::ForgonePlays> forgone = {},
                  const OppLeaveOverride& opp = {});

  // Valid after replay_to_sampled / encode_row.
  const GameStateEncoder& enc() const { return enc_; }
  const Rack& rack(int p) const { return racks_[p]; }

  // Tiles in the bag at the replayed position.
  int bag_size() const;

 private:
  // `post_move` must match the replay's, since it decides which later turn is
  // the mover's own next move.
  EncodeContext make_context(const GameLog& g, int sampled_turn, int mover, bool post_move) const;

  // Fills history slot `slot` with turn `k`'s move (the opponent's), before it
  // is applied.
  void record_history_slot(const GameLog& g, int k, LeaveHistorySlot& slot) const;

  // LeaveHistorySlot::leave_kinds for `move`, about to be applied, which the
  // observer's `observer_exchange` just preceded.
  uint32_t leave_kinds_after(const Move& move, const Rack& observer_exchange) const;

  // Copies each present history slot's entry of `forgone` in. Throws if a slot
  // reads past its end.
  void attach_forgone(int sampled_turn, std::span<const belief::ForgonePlays> forgone);

  InputEncodingSpec spec_;
  GameStateEncoder enc_;
  std::array<Rack, 2> racks_{};
  LeaveHistory history_{};
  SquareFates fates_{};
};

// Writes one post-move input row per candidate, input_floats(spec) floats
// each, for the position `encoder` was replayed to: before turn `turn` of `g`,
// with `mover` (replay_to_sampled's result) to play. `g` is needed for its
// draw records, from which an open-leaves spec gets the opponent's leave.
void encode_candidate_rows(const PositionEncoder& encoder, const GameLog& g, int turn, int mover,
                           const std::vector<Move>& candidates, float* out);

}  // namespace binlog
}  // namespace scribblez

#include "inlines/encoding/position_encoder.inl"
