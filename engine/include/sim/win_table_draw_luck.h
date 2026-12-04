#pragma once

// The luck correction's baseline rater (docs/plans/deep_bot_luck_correction.md,
// "The baseline"): a draw's rating is the win table's probability that the
// drawer wins, read at the drawer's lead plus the static value of the rack the
// draw makes, and at the tiles the drawer cannot see after it (the bag and the
// opponent's rack). The table's cell is for the side to move, and after a
// refill the opponent moves, so the rating ignores the tempo; that costs some
// of the variance it removes and no bias. It sees neither the board nor the
// opponent's tiles.

#include "game/draw_luck.h"
#include "game/rack.h"
#include "sim/win_pct_table.h"

namespace scribblez {

// The static value of `rack` by HastyBot's leave values (HastyEquity, which
// must be initialized): its own value up to 6 tiles, the table's longest, and
// for 7 the mean over its seven 6-tile sub-leaves.
float rack_value(const Rack& rack);

class WinTableDrawLuck : public DrawLuckRater {
 public:
  // Rates each refill against `samples` draws; Macondo's win table.
  explicit WinTableDrawLuck(int samples);

  RefillLuck rate(const RefillDraw& draw, std::mt19937_64& rng) const override;

  // The rating of `drawn` as the refill `draw`'s draw.
  float rating(const RefillDraw& draw, const Rack& drawn) const;

 private:
  int samples_;
  const WinPctTable& table_;
};

}  // namespace scribblez
