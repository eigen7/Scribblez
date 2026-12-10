// The luck of a search line's draws (sim/search_line_luck.h): a line's draws
// are its deal's racks, drawn from the bags they are rated against, the
// opponent's the same for every candidate; each rater's luck averages near
// zero over deals; and the raters asked for are the ones rated. Skips without
// the NWL23 lexicon and HastyBot's leave values.

#include "agent/agent.h"
#include "game/board.h"
#include "game/rack.h"
#include "game/tile_counts.h"
#include "lexicon/dictionary.h"
#include "nwl23_equity.h"
#include "sim/hasty_rollout_task.h"
#include "sim/search_line_luck.h"
#include "sim/sim_runner.h"

#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <vector>

using namespace scribblez;

namespace {

bool have_data() {
  if (!std::ifstream(SCRIBBLEZ_DEFAULT_KWG).good()) return false;
  return scribblez::testing::install_nwl23_hasty_equity();
}

const Dictionary& nwl23() {
  static const Dictionary dict = Dictionary::load_kwg(SCRIBBLEZ_DEFAULT_KWG);
  return dict;
}

// The opening rack's group, the opponent keeping QU in its odd deals, and
// the starts of static equity's best three openings.
struct Opening {
  Board board;
  Rack rack = Rack::from_string("AEINRST");
  RolloutGroup group;
  std::vector<RolloutStart> starts;

  Opening() {
    board.ensure_movegen_caches(nwl23());
    group = make_rollout_group(board, rack, 7);
    for (int i = 0; i < 64; ++i)
      group.opp_leaves.push_back(i % 2 ? Rack::from_string("QU") : Rack{});
    const Rack hidden;
    const MoveRequest req{board, nwl23(), rack, hidden, 0, 0, 86};
    for (const Move& m : equity_top_k(req, 3))
      starts.push_back(make_rollout_start(board, rack, 0, 0, m, 0));
    for (const RolloutStart& s : starts) s.board.ensure_movegen_caches(nwl23());
  }
};

bool holds(std::span<const Tile> bag, const Rack& drawn) {
  TileCounts counts;
  for (const Tile t : bag) counts.add(t);
  return counts.remove(drawn.counts());
}

Rack with(Rack rack, const Rack& more) {
  for (int i = 0; i < more.size(); ++i) rack.add(more.tiles()[size_t(i)]);
  return rack;
}

double mean(const std::vector<double>& xs) {
  double sum = 0;
  for (double x : xs) sum += x;
  return sum / double(xs.size());
}

double standard_error(const std::vector<double>& xs) {
  const double m = mean(xs);
  double ss = 0;
  for (double x : xs) ss += (x - m) * (x - m);
  return std::sqrt(ss / double(xs.size() - 1) / double(xs.size()));
}

}  // namespace

TEST(SearchLineLuck, ALinesDrawsAreItsDealsRacksFromTheBagsTheyAreRatedAgainst) {
  if (!have_data()) GTEST_SKIP() << "NWL23 data missing";
  const Opening o;
  ASSERT_EQ(o.starts.size(), 3u);
  for (uint32_t deal = 0; deal < 8; ++deal) {
    const LineDraws first = line_draws(o.group, o.starts[0], deal);
    for (const RolloutStart& start : o.starts) {
      const RolloutState st = start_rollout(o.group, start, deal);
      const LineDraws d = line_draws(o.group, start, deal);
      EXPECT_EQ(with(d.opp.leave, d.opp.drawn), st.racks[1]);
      EXPECT_EQ(with(d.refill.leave, d.refill.drawn), st.racks[0]);
      EXPECT_EQ(d.opp.leave, o.group.opp_leaves[deal]);
      EXPECT_EQ(d.refill.leave, start.leave);
      EXPECT_TRUE(holds(d.opp.bag, d.opp.drawn));
      EXPECT_TRUE(holds(d.refill.bag, d.refill.drawn));
      // The opponent's fill and the mover's bag are the deal's, not the candidate's.
      EXPECT_EQ(d.opp.drawn, first.opp.drawn);
      EXPECT_EQ(d.refill_bag, first.refill_bag);
    }
  }
}

TEST(SearchLineLuck, EachLuckAveragesNearZeroOverDeals) {
  if (!have_data()) GTEST_SKIP() << "NWL23 data missing";
  const Opening o;
  const SearchLineLuck rater(nwl23(), nullptr, false);
  std::vector<double> opp;
  std::vector<double> refill;
  for (uint32_t deal = 0; deal < 400; ++deal) {
    const LineLuck l = rater.rate(o.group, o.starts[0], deal);
    opp.push_back(l.opp.table.all);
    refill.push_back(l.refill.table.all);
  }
  EXPECT_LT(std::abs(mean(opp)), 4 * standard_error(opp));
  EXPECT_LT(std::abs(mean(refill)), 4 * standard_error(refill));
  EXPECT_GT(standard_error(refill), 0.0);
}

TEST(SearchLineLuck, RatesByTheRatersAskedFor) {
  if (!have_data()) GTEST_SKIP() << "NWL23 data missing";
  const Opening o;
  const LineLuck table_only = SearchLineLuck(nwl23(), nullptr, false).rate(o.group, o.starts[0], 1);
  EXPECT_TRUE(std::isfinite(table_only.opp.table.few));
  EXPECT_TRUE(std::isfinite(table_only.refill.table.all));
  EXPECT_TRUE(std::isnan(table_only.refill.best_equity.all));
  EXPECT_TRUE(std::isnan(table_only.refill.network.all));

  const LineLuck best = SearchLineLuck(nwl23(), nullptr, true).rate(o.group, o.starts[0], 1);
  EXPECT_EQ(best.opp.table.all, table_only.opp.table.all);
  for (const DrawLucks& d : {best.opp, best.refill}) {
    EXPECT_TRUE(std::isfinite(d.best_score.few));
    EXPECT_TRUE(std::isfinite(d.best_score.all));
    EXPECT_TRUE(std::isfinite(d.best_equity.all));
    EXPECT_TRUE(std::isnan(d.network.all));
  }
}
