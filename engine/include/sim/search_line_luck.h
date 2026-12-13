#pragma once

// Phase B1 of docs/plans/deep_bot_search_selection.md: the luck of a
// labeled-turn search line's draws (sim/labeled_turn_search.h) by each rater
// the plan compares, which search_budget_tool writes for the readings.
//
// A line's cutoff reads two of its draws:
//   - the opponent's rack: the leave its deal seats, drawn from the mover's
//     belief, filled from the bag. The fill is the same for every candidate of
//     the deal, and only it is rated: the leave is held fixed, as the deals
//     already stratify the belief's leaves.
//   - the mover's refill after its candidate, from the bag less the
//     opponent's rack. It feeds the mover's next move, so only lines of two
//     plies or more read it.
// Each draw is rated with one function, as are draws sampled from the bag it
// came from, on its candidate's board. A deal's samples are the same for
// every candidate, so the lucks of one deal's candidates differ only by their
// boards. Each luck has mean zero (game/draw_luck.h).
//
// The raters:
//   - table: the win table over the rack's leave value (WinTableDrawLuck);
//   - network: the draw network over the same draws, where there is one;
//   - best score, best equity: the win table at the drawer's lead plus the
//     score, or the static equity, of the best play the rack makes on the
//     candidate's board.
// Each luck is read against the first kLineLuckFewSamples samples and against
// all kLineLuckSamples; the network rates all of them at once, so it has no
// reading with fewer.

#include "game/draw_luck.h"
#include "game/tile.h"
#include "nn/model_specs.h"
#include "sim/hasty_rollout_task.h"
#include "sim/win_table_draw_luck.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace scribblez {

class Dictionary;

// The samples each draw is rated against, as many as the draw network rates
// besides the actual draw, and the fewer each luck is also read with.
inline constexpr int kLineLuckSamples = nn::kDrawRatings - 1;
inline constexpr int kLineLuckFewSamples = 16;

// One rater's luck of a draw, from the drawer's side, against the first
// kLineLuckFewSamples samples and against all of them; NaN where not rated.
struct RaterLuck {
  float few = std::numeric_limits<float>::quiet_NaN();
  float all = std::numeric_limits<float>::quiet_NaN();
};

// A draw's luck by each rater.
struct DrawLucks {
  RaterLuck table;
  RaterLuck network;
  RaterLuck best_score;
  RaterLuck best_equity;
};

// A line's two draws' lucks.
struct LineLuck {
  DrawLucks opp;     // the opponent's fill, from its side
  DrawLucks refill;  // the mover's refill, from the mover's side
};

// A line's two draws as a rater reads them. Each draw's bag points into this
// object's own bags, so it moves but does not copy.
struct LineDraws {
  LineDraws() = default;
  LineDraws(const LineDraws&) = delete;
  LineDraws& operator=(const LineDraws&) = delete;
  LineDraws(LineDraws&&) = default;
  LineDraws& operator=(LineDraws&&) = default;

  std::vector<Tile> opp_bag;     // the opponent's fill came from it
  std::vector<Tile> refill_bag;  // the mover's refill came from it
  RefillDraw opp;
  RefillDraw refill;
};

// The draws of deal `deal` of `start`, whose group is `group`, as
// start_rollout makes them. The draws' boards point at `start`'s.
LineDraws line_draws(const RolloutGroup& group, const RolloutStart& start, uint32_t deal);

// Rates search lines' draws. Thread-safe.
class SearchLineLuck {
 public:
  // Rates by the draw network too where `network` is set, and by the best
  // plays where `best_play`. `dict` is the boards' lexicon; HastyEquity must
  // be initialized.
  SearchLineLuck(const Dictionary& dict, std::shared_ptr<DrawNetwork> network, bool best_play);

  // Deal `deal` of `start`, whose group is `group`; the samples are drawn by
  // the group's seed and the deal. `start`'s board must carry its movegen
  // caches.
  LineLuck rate(const RolloutGroup& group, const RolloutStart& start, uint32_t deal) const;

 private:
  DrawLucks rate_draw(const RefillDraw& draw, std::mt19937_64& rng) const;

  const Dictionary& dict_;
  WinTableDrawLuck table_;
  bool network_;
  bool best_play_;
};

}  // namespace scribblez
