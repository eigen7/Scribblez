#pragma once

// Decodes positions from an in-memory .slog body into encoded rows, by building
// a GameLog view of the game and handing it to PositionEncoder.
//
// A decoder keeps its encoder and scratch turn buffer across calls to avoid
// reallocating them, so each DataLoader worker thread owns one.

#include "data/belief_log.h"
#include "data/binary_log.h"
#include "data/label_log.h"
#include "encoding/input_encoder.h"
#include "encoding/position_encoder.h"
#include "game/game_log.h"

#include <cstdint>
#include <string>
#include <vector>

namespace scribblez {

class ForgoneSidecar;

namespace binlog {

// The loaded sidecars of a .slog a row may read, null where not loaded.
struct Sidecars {
  const ForgoneSidecar* forgone = nullptr;
  const BeliefSidecar* belief = nullptr;
};

// Which training task a decoder emits. This fixes the row layout and, in the
// DataLoader, which of a game's turns become rows:
//   kPositionEval   -- PositionEvalTask rows; one per eligible turn (see
//                      binlog::GameMetadata), pre- or post-move per the
//                      caller's post_move flag.
//   kLeaveInference -- LeaveInferenceTask rows; one per eligible turn, always
//                      pre-move. Its labels are the opponent's leave.
//   kPublicLeaveInference -- PublicLeaveInferenceTask rows: kLeaveInference's
//                      rows and labels, the input in its public view.
//   kLeafEval       -- LeafEvalTask rows; one per turn from the eligible
//                      region's start that the game did not end at, always
//                      post-move. Its labels are the game's outcome.
enum class DecodeTask { kPositionEval, kLeaveInference, kPublicLeaveInference, kLeafEval };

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

  // The turns of a game that become `task` rows, [begin, end): for kLeafEval,
  // every turn from the eligible region's start but the last, since a rollout
  // stops at a leaf whatever its bag holds, and only the game's end is exact;
  // the eligible region (GameMetadata) otherwise.
  static EligibleSpan row_turns(DecodeTask task, const GameMetadata& meta);

  // Whether `task` rows read the .slog's .forgone sidecar.
  static bool reads_forgone(DecodeTask task);
  // Whether `task` rows can read the .slog's .belief sidecar: those whose
  // RowAugment::opp_leave is not kOppLeaveTrue must.
  static bool has_belief_mode(DecodeTask task);

  // Encodes one row for an explicit turn; the DataLoader's entry point.
  // `sidecars.forgone` is required iff reads_forgone(task), and
  // `sidecars.belief` by a row that reads a belief or a stored draw. Throws
  // util::Exception for a leave inference turn outside the game's eligible
  // region, whose history the sidecar does not cover, and for a stored draw
  // the sidecar does not hold.
  void decode_one(const char* buf, const std::string& path, uint32_t game_idx, uint32_t turn_idx,
                  RowAugment augment, bool post_move, int64_t output_row, float* output,
                  const Sidecars& sidecars = {});

  // A searched row (data/label_log.h) of the labeled turn `entry`: its
  // candidate `candidate` applied in place of the move the game played there,
  // and the opponent's leave either believed (`deal` < 0: the .belief
  // sidecar's belief at the turn, which `sidecars.belief` must hold) or known
  // (deal `deal`'s leave). Its value target is the search's: the candidate's
  // mean over its deals in belief mode, mixed with the game's result by
  // `result_mix` for the move the game played, and the deal's value in known
  // mode; its SearchedTarget is 1, and its other targets, read from a game
  // that may not have played the candidate, do not hold. kLeafEval only.
  void decode_searched(const char* buf, const std::string& path, const LabelEntry& entry,
                       int candidate, int deal, RowAugment augment, double result_mix,
                       int64_t output_row, float* output, const Sidecars& sidecars);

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

  // The view of game `game_idx` of `buf`, for consumers that read the game's
  // record beside a replayed position (e.g. the move it played there). Valid
  // until this decoder is next used.
  GameLog game(const char* buf, uint32_t game_idx) { return game_view(buf, game_idx, nullptr); }

 private:
  GameLog game_view(const char* buf, uint32_t game_idx, uint32_t* sampled_turn);

  // decode_one for a leave inference `Task`.
  template <typename Task>
  void decode_leave_row(const char* buf, const std::string& path, const GameLog& g,
                        uint32_t game_idx, uint32_t turn_idx, RowAugment augment, float* out,
                        const ForgoneSidecar& forgone);

  // What a leaf eval row reads in place of the opponent's true leave, per
  // `opp_leave` (RowAugment's), from `belief`. Past the game's eligible region
  // the bag is empty and the opponent holds every unseen tile, so the belief
  // is certain and the sidecar has no entry: the row reads the true leave.
  OppLeaveOverride opp_leave_override(const char* buf, const std::string& path, uint32_t game_idx,
                                      uint32_t turn_idx, int opp_leave,
                                      const BeliefSidecar* belief);

  DecodeTask task_;
  int row_floats_;
  PositionEncoder pos_;
  std::vector<TurnRecord> scratch_;
  // What the last opp_leave_override pointed into.
  LeaveBelief opp_belief_;
  Rack opp_draw_;
};

}  // namespace binlog
}  // namespace scribblez
