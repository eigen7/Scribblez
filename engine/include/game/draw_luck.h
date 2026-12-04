#pragma once

// The luck of a game's draws (docs/plans/deep_bot_luck_correction.md): at each
// refill a rater rates the actual draw and draws sampled from the true bag,
// and the draw's luck is the actual rating less the samples' mean. A game
// whose Game::set_draw_luck names a rater records one RefillLuck per refill
// that drew a tile (GameLogStorage::luck), which the .slog writer files in the
// .luck sidecar (data/luck_log.h).
//
// The luck has mean zero for any rater that sees only what was fixed before
// the draw plus the draw, and rates the actual draw and every sample with one
// function: the samples come from the bag the draw came from, which no agent
// sees.

#include "game/rack.h"
#include "game/tile.h"

#include <limits>
#include <random>
#include <span>

namespace scribblez {

class Board;

// One refill, as a rater sees it.
struct RefillDraw {
  // The turn the refill followed; -1 for an opening rack.
  int turn = 0;
  int drawer = 0;
  Rack leave{};  // the drawer's tiles before the refill
  Rack drawn{};
  std::span<const Tile> bag{};   // the bag before the refill, `drawn` among it
  int spread = 0;                // the drawer's score less the opponent's
  int opp_rack_size = 0;         // the opponent's tiles at the refill
  const Board* board = nullptr;  // after the drawer's move
  Rack opp_rack{};               // the opponent's whole rack at the refill
};

// One refill's luck, from the drawer's side.
struct RefillLuck {
  int turn = 0;  // as RefillDraw::turn
  int drawer = 0;
  int drawn = 0;  // the tiles drawn
  float baseline = 0.0f;
  // The draw network's, where the rater has one; NaN otherwise.
  float network = std::numeric_limits<float>::quiet_NaN();
};

class DrawLuckRater {
 public:
  virtual ~DrawLuckRater() = default;
  // The luck of `draw`, its samples drawn with `rng`. Thread-safe.
  virtual RefillLuck rate(const RefillDraw& draw, std::mt19937_64& rng) const = 0;
};

}  // namespace scribblez
