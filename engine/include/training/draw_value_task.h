#pragma once

// The draw network's training task (docs/plans/deep_bot_luck_correction.md,
// "The draw network"): one row per turn of a game's eligible region, for the
// refill after that turn's move. Its input is the draw's context, which is a
// value network row (ValueNetTask) from the drawer's side in known mode with
// the opponent's leave replaced by their whole rack at the draw, then the
// drawn tiles' counts. Its labels are the game's outcome from the drawer's
// side, the bag the draw came from (so other draws can be sampled from it),
// whether the turn drew at all (a pass, or the game's last record, does
// not), the drawer's lead, and the row's game and turn.
//
// The opponent's whole rack is what they held before their next turn: their
// leave and the refill after their last move. The bag is every tile not on the
// board, the drawer's leave or that rack, and not an exchange's tiles, which
// rejoin it only after the draw.

#include "game/tile.h"
#include "training/value_net_task.h"

namespace scribblez {

struct DrawInput {
  static constexpr const char* kName = "input_draw";
  static constexpr int kDims[] = {TILE_KINDS};
};

struct BagTarget {
  static constexpr const char* kName = "bag";
  static constexpr int kDims[] = {TILE_KINDS};
};

// 1 for a turn that drew, 0 for one that did not, whose row trains nothing.
struct DrewTarget {
  static constexpr const char* kName = "drew";
  static constexpr int kDims[] = {1};
};

// The drawer's score less the opponent's after its move, for the luck
// correction's baseline rating of each draw (sim/win_table_draw_luck.h).
struct SpreadTarget {
  static constexpr const char* kName = "spread";
  static constexpr int kDims[] = {1};
};

// The row's game index within its .slog and the turn the refill followed.
struct EventTarget {
  static constexpr const char* kName = "event";
  static constexpr int kDims[] = {2};
};

struct DrawValueTask {
  static constexpr int kContextFloats = ValueNetTask::kInputFloats;
  static constexpr int kInputFloats = kContextFloats + DrawInput::kDims[0];
  // WldTarget, BagTarget, DrewTarget, SpreadTarget, then EventTarget.
  static constexpr int kWldOffset = 0;
  static constexpr int kBagOffset = kWldOffset + WldTarget::kDims[0];
  static constexpr int kDrewOffset = kBagOffset + BagTarget::kDims[0];
  static constexpr int kSpreadOffset = kDrewOffset + DrewTarget::kDims[0];
  static constexpr int kEventOffset = kSpreadOffset + SpreadTarget::kDims[0];
  static constexpr int kLabelFloats = kEventOffset + EventTarget::kDims[0];
  static constexpr int kRowFloats = kInputFloats + kLabelFloats;
};

}  // namespace scribblez
