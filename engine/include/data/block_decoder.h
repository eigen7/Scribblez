#pragma once

// Decodes positions from an in-memory .slog body into encoded rows, by building
// a GameLog view of the game and handing it to PositionEncoder.
//
// A decoder keeps its encoder and scratch turn buffer across calls to avoid
// reallocating them, so each DataLoader worker thread owns one.

#include "data/belief_log.h"
#include "data/binary_log.h"
#include "encoding/input_encoder.h"
#include "encoding/position_encoder.h"
#include "game/game_log.h"

#include <cstdint>
#include <string>
#include <vector>

namespace scribblez {

class ActionValueSidecar;
class Dictionary;
class ForgoneSidecar;
class LuckSidecar;

namespace binlog {

// The loaded sidecars of a .slog a row may read, null where not loaded.
struct Sidecars {
  const ForgoneSidecar* forgone = nullptr;
  const BeliefSidecar* belief = nullptr;
  const LuckSidecar* luck = nullptr;  // a value network row's, where its .slog has one
  const ActionValueSidecar* action_values = nullptr;  // an action-value row's
};

// Which training task a decoder emits. This fixes the row layout and, in the
// DataLoader, which of a game's turns become rows:
//   kPositionEval   -- PositionEvalTask rows; one per eligible turn (see
//                      binlog::GameMetadata), pre- or post-move per the
//                      caller's post_move flag.
//   kRackInference -- RackInferenceTask rows; one per eligible turn, always
//                      pre-move. Its labels are the opponent's leave.
//   kPublicRackInference -- PublicRackInferenceTask rows: kRackInference's
//                      rows and labels, the input in its public view.
//   kValueNet       -- ValueNetTask rows; one per turn from the eligible
//                      region's start that the game did not end at, always
//                      post-move. Its labels are the game's outcome.
//   kDrawValue      -- DrawValueTask rows; one per eligible turn, for the
//                      refill after its move. Its labels are the game's
//                      outcome from the drawer's side.
//   kActionValue    -- ActionValueTrainTask rows; one per turn the
//                      .actionvalues sidecar labels, always pre-move and in
//                      belief mode. Its labels are the moves' values.
//   kActionValueEval -- kActionValue's rows as ActionValueEvalTask's, with
//                      room for every legal move of all but the rarest turns.
enum class DecodeTask {
  kPositionEval,
  kRackInference,
  kPublicRackInference,
  kValueNet,
  kDrawValue,
  kActionValue,
  kActionValueEval
};

// The position before a turn of a .slog's game, from its mover's side, as an
// action-value row reads it.
struct ReplayedTurn {
  const Board* board = nullptr;  // with its move-generation caches built
  const Rack* rack = nullptr;    // the mover's
  int my_score = 0;
  int opp_score = 0;
  int bag = 0;
  // The mover's belief about the opponent's leave, from the .belief sidecar;
  // null where the sidecar has none (BlockDecoder::opp_leave_override).
  const belief::LeaveSummary* opp_belief = nullptr;
};

class BlockDecoder {
 public:
  explicit BlockDecoder(const InputEncodingSpec& spec, DecodeTask task = DecodeTask::kPositionEval)
      : task_(task), row_floats_(row_floats_for(task, spec)), pos_(spec) {}

  // A `task` row's float counts: its input, its labels, and both.
  static int input_floats_for(DecodeTask task, const InputEncodingSpec& spec);
  static int label_floats_for(DecodeTask task);
  static int row_floats_for(DecodeTask task, const InputEncodingSpec& spec) {
    return input_floats_for(task, spec) + label_floats_for(task);
  }

  // Encodes the sampled_turn of games [local_start, local_start + n_rows) as
  // PositionEvalTask rows, for tests and other one-position-per-game callers.
  // `transposes[i] != 0` transposes output row (output_row_start + i). `path`
  // is used only in error messages.
  void decode(const char* buf, const std::string& path, int64_t local_start, int64_t n_rows,
              const uint8_t* transposes, bool post_move, int64_t output_row_start, float* output);

  // The turns of a game that become `task` rows, [begin, end): for kValueNet,
  // every turn from the eligible region's start but the last, since a rollout
  // stops at a leaf whatever its bag holds, and only the game's end is exact;
  // the eligible region (GameMetadata) otherwise.
  static EligibleSpan row_turns(DecodeTask task, const GameMetadata& meta);

  // Whether `task` rows read the .slog's .forgone sidecar.
  static bool reads_forgone(DecodeTask task);
  // Whether `task` rows are the turns the .slog's .actionvalues sidecar
  // labels, which they read, with its .belief.
  static bool reads_action_values(DecodeTask task);
  // Whether `task` rows can read the .slog's .belief sidecar: those whose
  // RowAugment::opp_leave is not kOppLeaveTrue must.
  static bool has_belief_mode(DecodeTask task);

  // Encodes one row for an explicit turn; the DataLoader's entry point.
  // `sidecars.forgone` is required iff reads_forgone(task), and
  // `sidecars.belief` by a row that reads a belief or a stored draw. Throws
  // util::Exception for a rack inference turn outside the game's eligible
  // region, whose history the sidecar does not cover, and for a stored draw
  // the sidecar does not hold.
  void decode_one(const char* buf, const std::string& path, uint32_t game_idx, uint32_t turn_idx,
                  RowAugment augment, bool post_move, int64_t output_row, float* output,
                  const Sidecars& sidecars = {});

  // The board decode_one last encoded, after its transpose, with its
  // move-generation caches built: for consumers that derive per-candidate
  // features from the same replay (e.g. move-set cross-checks). Valid until
  // this decoder is next used.
  const Board& board() const { return pos_.enc().board(); }

  // The replay decode_one last ran, for consumers that read its racks or bag
  // as well (e.g. static equities at the decision point). Valid until this
  // decoder is next used.
  const PositionEncoder& position() const { return pos_; }

  // The board just before turn `turn_idx`'s move, replayed without encoding a
  // row, for consumers that need only the board (e.g. reply blocking). Valid
  // until this decoder is next used.
  const Board& replay_board(const char* buf, uint32_t game_idx, uint32_t turn_idx);

  // The position before turn `turn_idx`'s move with the mover's belief from
  // `belief`, as an action-value row encodes it: what the sidecar's labels
  // value the moves under (action_value_sidecar_tool). Valid until this
  // decoder is next used.
  ReplayedTurn replay_turn(const char* buf, const std::string& path, uint32_t game_idx,
                           uint32_t turn_idx, const BeliefSidecar& belief, const Dictionary& dict);

  // The view of game `game_idx` of `buf`, for consumers that read the game's
  // record beside a replayed position (e.g. the move it played there). Valid
  // until this decoder is next used.
  GameLog game(const char* buf, uint32_t game_idx) { return game_view(buf, game_idx, nullptr); }

 private:
  GameLog game_view(const char* buf, uint32_t game_idx, uint32_t* sampled_turn);

  // decode_one for a rack inference `Task`.
  template <typename Task>
  void decode_leave_row(const char* buf, const std::string& path, const GameLog& g,
                        uint32_t game_idx, uint32_t turn_idx, RowAugment augment, float* out,
                        const ForgoneSidecar& forgone);

  // What a value network row reads in place of the opponent's true leave, per
  // `opp_leave` (RowAugment's), from `belief`. Past the game's eligible region
  // the bag is empty and the opponent holds every unseen tile, so the belief
  // is certain and the sidecar has no entry: the row reads the true leave.
  OppLeaveOverride opp_leave_override(const char* buf, const std::string& path, uint32_t game_idx,
                                      uint32_t turn_idx, int opp_leave,
                                      const BeliefSidecar* belief);
  // An action-value `Task`'s row of `g`'s turn `turn_idx`, written to `out`.
  template <typename Task>
  void decode_action_value_row(const char* buf, const std::string& path, const GameLog& g,
                               uint32_t game_idx, uint32_t turn_idx, RowAugment augment, float* out,
                               const Sidecars& sidecars);
  // The draw network's row of the refill after `g`'s turn `turn_idx`
  // (training/draw_value_task.h), written to `out`.
  void decode_draw_row(const GameLog& g, uint32_t game_idx, uint32_t turn_idx, bool transpose,
                       float* out);

  DecodeTask task_;
  int row_floats_;
  PositionEncoder pos_;
  std::vector<TurnRecord> scratch_;
  // What the last opp_leave_override pointed into.
  LeaveBelief opp_belief_;
  Rack opp_draw_;
  std::vector<float> context_;  // a draw row's context, as a value network row
};

}  // namespace binlog
}  // namespace scribblez
