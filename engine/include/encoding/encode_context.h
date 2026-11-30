#pragma once

#include "belief/leave_summary.h"
#include "encoding/input_encoder.h"
#include "game/game_end.h"
#include "game/move.h"
#include "game/rack.h"

namespace scribblez {

class GameStateEncoder;
struct LeaveHistory;
struct SquareFates;

// Everything a TrainingTask may read to encode one row for a replayed
// position: its inputs and its targets. A task uses only the fields it needs.
struct EncodeContext {
  // `enc` holds the replayed public state. `pov_rack` is the POV player's rack,
  // which `enc` does not hold. `opp_known_leave` is what the opponent kept from
  // their last move; only open-leaves specs read it. `active_player` is the
  // POV: the player who moves at the sampled turn.
  const GameStateEncoder* enc = nullptr;
  const Rack* pov_rack = nullptr;
  Rack opp_known_leave{};
  // A belief-mode row's: the POV player's belief about that leave, read in
  // its place by a task that has a belief mode (LeafEvalTask). Null in known
  // mode.
  const belief::LeaveSummary* opp_belief = nullptr;
  int active_player = 0;

  InputEncodingSpec spec{nullptr};

  // Tiles in the bag at the position.
  int bag_size = 0;

  // The moves before the position, in `enc`'s board frame. Recorded only for a
  // task that reads it (one declaring kRecordsLeaveHistory); null otherwise.
  const LeaveHistory* leave_history = nullptr;

  // What becomes of each square for the rest of the game, in `enc`'s board
  // frame. Recorded only for a post-move row of a task that reads it (one
  // declaring kRecordsSquareFates); null otherwise.
  const SquareFates* square_fates = nullptr;

  // Target data: each player's next move after the sampled position, in
  // `enc`'s board frame (see Board::transpose), and the final scores. A next
  // move past the end of the game leaves its has_* flag false.
  Move opp_next_move{};
  bool has_opp_next_move = false;
  Move self_next_move{};
  bool has_self_next_move = false;
  int final_score_p0 = 0;
  int final_score_p1 = 0;
  // How the game ended and each player's end-of-game adjustment.
  GameEnd game_end{};

  int final_active() const { return active_player == 0 ? final_score_p0 : final_score_p1; }
  int final_opp() const { return active_player == 0 ? final_score_p1 : final_score_p0; }
};

}  // namespace scribblez
