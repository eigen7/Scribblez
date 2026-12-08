#include "sim/search_line_luck.h"

#include "game/movegen.h"
#include "game/tile_counts.h"
#include "lexicon/hasty_equity.h"
#include "sim/win_pct_table.h"
#include "util/exception.h"
#include "util/math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <utility>

namespace scribblez {

namespace {

// `counts`' tiles in tile order.
std::vector<Tile> tiles_of(const TileCounts& counts) {
  std::vector<Tile> out;
  for (int t = 0; t < TILE_KINDS; ++t)
    for (int n = 0; n < counts.count(Tile::of(t)); ++n) out.push_back(Tile::of(t));
  return out;
}

// `rack` less `part`, which it holds.
Rack less(Rack rack, const Rack& part) {
  for (int i = 0; i < part.size(); ++i)
    if (!rack.remove(part.tiles()[size_t(i)]))
      throw util::Exception("line luck: {} does not hold {}", rack.to_string(), part.to_string());
  return rack;
}

Rack with(Rack rack, const Rack& more) {
  for (int i = 0; i < more.size(); ++i) rack.add(more.tiles()[size_t(i)]);
  return rack;
}

// `draw`'s actual draw, then kLineLuckSamples draws of as many tiles from its
// bag. Each is the first k of a shuffle of the bag's first RACK_SIZE places,
// which spends the generator alike whatever k, so the candidates of a deal,
// whose refills differ in size, draw nested samples.
std::vector<Rack> samples_of(const RefillDraw& draw, std::mt19937_64& rng) {
  const size_t k = size_t(draw.drawn.size());
  const size_t depth = std::min(draw.bag.size(), size_t(RACK_SIZE));
  std::vector<Tile> pool(draw.bag.begin(), draw.bag.end());
  std::vector<Rack> out(size_t(kLineLuckSamples) + 1);
  out[0] = draw.drawn;
  for (size_t s = 1; s < out.size(); ++s)
    for (size_t i = 0; i < depth; ++i) {
      std::swap(pool[i], pool[std::uniform_int_distribution<size_t>(i, pool.size() - 1)(rng)]);
      if (i < k) out[s].add(pool[i]);
    }
  return out;
}

// The actual draw's rating, the first, less the mean of the next `samples`.
float luck_of(std::span<const float> ratings, int samples) {
  double sum = 0.0;
  for (size_t s = 1; s <= size_t(samples); ++s) sum += ratings[s];
  return ratings[0] - float(sum / samples);
}

RaterLuck luck_of(std::span<const float> ratings) {
  return {.few = luck_of(ratings, kLineLuckFewSamples), .all = luck_of(ratings, kLineLuckSamples)};
}

// The best play `rack` makes on `board`, with `bag` tiles in the bag after
// the draw: its score, and the best static equity; 0 for both without a play.
struct BestPlay {
  int score = 0;
  double equity = 0.0;
};

BestPlay best_play(const Board& board, const Rack& rack, int bag, const Dictionary& dict) {
  const std::vector<Move> plays = MoveGenerator(board, dict).generate(rack);
  if (plays.empty()) return {};
  const std::vector<double> equities =
    HastyEquity::instance().equities(plays, board, bag, Rack{}, rack);
  BestPlay out{.score = int(plays[0].score()), .equity = equities[0]};
  for (size_t i = 1; i < plays.size(); ++i) {
    out.score = std::max(out.score, int(plays[i].score()));
    out.equity = std::max(out.equity, equities[i]);
  }
  return out;
}

void zero(RaterLuck& luck) { luck = {.few = 0.0f, .all = 0.0f}; }

}  // namespace

LineDraws line_draws(const RolloutGroup& group, const RolloutStart& start, uint32_t deal) {
  const RolloutState st = start_rollout(group, start, deal);
  const Rack opp_leave = deal < group.opp_leaves.size() ? group.opp_leaves[deal] : Rack{};
  const Rack opp_fill = less(st.racks[1], opp_leave);
  // The opponent drew from the pool less its leave; its returned tiles joined
  // the bag after that, before the mover drew.
  TileCounts bag = group.pool;
  if (!bag.remove(opp_leave.counts()))
    throw util::Exception("line luck: the pool lacks the leave {}", opp_leave.to_string());
  LineDraws out;
  out.opp_bag = tiles_of(bag);
  if (!bag.remove(opp_fill.counts()))
    throw util::Exception("line luck: the bag lacks the fill {}", opp_fill.to_string());
  for (int i = 0; i < start.opp_returned.size(); ++i)
    bag.add(start.opp_returned.tiles()[size_t(i)]);
  out.refill_bag = tiles_of(bag);
  out.opp = {.turn = 0,
             .drawer = 1,
             .leave = opp_leave,
             .drawn = opp_fill,
             .bag = out.opp_bag,
             .spread = start.opp_score - start.my_score,
             .opp_rack_size = start.leave.size(),
             .board = &start.board,
             .opp_rack = start.leave};
  out.refill = {.turn = 0,
                .drawer = 0,
                .leave = start.leave,
                .drawn = less(st.racks[0], start.leave),
                .bag = out.refill_bag,
                .spread = start.my_score - start.opp_score,
                .opp_rack_size = st.racks[1].size(),
                .board = &start.board,
                .opp_rack = st.racks[1]};
  return out;
}

SearchLineLuck::SearchLineLuck(const Dictionary& dict, std::shared_ptr<DrawNetwork> network,
                               bool best_play)
    : dict_(dict),
      table_(kLineLuckSamples, network, &dict),
      network_(network != nullptr),
      best_play_(best_play) {}

LineLuck SearchLineLuck::rate(const RolloutGroup& group, const RolloutStart& start,
                              uint32_t deal) const {
  const LineDraws draws = line_draws(group, start, deal);
  LineLuck out;
  // Seeded by the deal alone, so that its candidates share their samples.
  std::mt19937_64 opp_rng(util::splitmix64(group.seed ^ util::splitmix64(2 * uint64_t(deal) + 1)));
  std::mt19937_64 refill_rng(
    util::splitmix64(group.seed ^ util::splitmix64(2 * uint64_t(deal) + 2)));
  out.opp = rate_draw(draws.opp, opp_rng);
  out.refill = rate_draw(draws.refill, refill_rng);
  return out;
}

DrawLucks SearchLineLuck::rate_draw(const RefillDraw& draw, std::mt19937_64& rng) const {
  DrawLucks out;
  // No draw, or one of the whole bag: a single outcome, no luck.
  if (draw.drawn.empty() || size_t(draw.drawn.size()) == draw.bag.size()) {
    zero(out.table);
    if (network_) zero(out.network);
    if (best_play_) {
      zero(out.best_score);
      zero(out.best_equity);
    }
    return out;
  }
  const std::vector<Rack> draws = samples_of(draw, rng);
  std::array<float, nn::kDrawRatings> table{};
  for (size_t s = 0; s < draws.size(); ++s) table[s] = table_.rating(draw, draws[s]);
  out.table = luck_of(table);
  if (network_)
    out.network.all = luck_of(table_.network_ratings(draw, draws, table), kLineLuckSamples);
  if (!best_play_) return out;
  const WinPctTable& win = WinPctTable::macondo_default();
  const int bag = int(draw.bag.size()) - draw.drawn.size();
  const int unseen = bag + draw.opp_rack_size;
  std::array<float, nn::kDrawRatings> by_score{};
  std::array<float, nn::kDrawRatings> by_equity{};
  for (size_t s = 0; s < draws.size(); ++s) {
    const BestPlay best = best_play(*draw.board, with(draw.leave, draws[s]), bag, dict_);
    by_score[s] = win.win_prob(draw.spread + best.score, unseen);
    by_equity[s] = win.win_prob(draw.spread + int(std::lround(best.equity)), unseen);
  }
  out.best_score = luck_of(by_score);
  out.best_equity = luck_of(by_equity);
  return out;
}

}  // namespace scribblez
