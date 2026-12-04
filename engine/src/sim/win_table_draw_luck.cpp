#include "sim/win_table_draw_luck.h"

#include "lexicon/hasty_equity.h"
#include "lexicon/leave_value_arrays.h"
#include "util/exception.h"

#include <cmath>
#include <utility>
#include <vector>

namespace scribblez {

float rack_value(const Rack& rack) {
  const LeaveValues& values = HastyEquity::instance().leave_values();
  if (rack.size() <= kLeaveArraysMaxLength) return values.lookup(rack);
  double sum = 0.0;
  for (int i = 0; i < rack.size(); ++i) {
    Rack sub = rack;
    sub.remove(rack.tiles()[size_t(i)]);
    sum += values.lookup(sub);
  }
  return float(sum / rack.size());
}

WinTableDrawLuck::WinTableDrawLuck(int samples)
    : samples_(samples), table_(WinPctTable::macondo_default()) {
  if (samples_ < 1) throw util::Exception("draw luck: samples must be positive, got {}", samples_);
}

float WinTableDrawLuck::rating(const RefillDraw& draw, const Rack& drawn) const {
  Rack rack = draw.leave;
  for (int i = 0; i < drawn.size(); ++i) rack.add(drawn.tiles()[size_t(i)]);
  const int unseen = int(draw.bag.size()) - drawn.size() + draw.opp_rack_size;
  return table_.win_prob(draw.spread + int(std::lround(rack_value(rack))), unseen);
}

RefillLuck WinTableDrawLuck::rate(const RefillDraw& draw, std::mt19937_64& rng) const {
  RefillLuck out{.turn = draw.turn, .drawer = draw.drawer, .drawn = draw.drawn.size()};
  const size_t k = size_t(draw.drawn.size());
  // A draw that takes the whole bag has one outcome.
  if (k == draw.bag.size()) return out;
  std::vector<Tile> pool(draw.bag.begin(), draw.bag.end());
  double sum = 0.0;
  for (int s = 0; s < samples_; ++s) {
    // The first k of a partial Fisher-Yates shuffle: a uniform k-subset.
    Rack sample;
    for (size_t i = 0; i < k; ++i) {
      std::swap(pool[i], pool[std::uniform_int_distribution<size_t>(i, pool.size() - 1)(rng)]);
      sample.add(pool[i]);
    }
    sum += rating(draw, sample);
  }
  out.baseline = rating(draw, draw.drawn) - float(sum / samples_);
  return out;
}

}  // namespace scribblez
