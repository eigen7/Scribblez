#include "sim/win_table_draw_luck.h"

#include "encoding/value_net_input_encoder.h"
#include "lexicon/hasty_equity.h"
#include "lexicon/leave_value_arrays.h"
#include "util/exception.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace scribblez {

namespace {

// Keeps a baseline logit finite at a certain rating.
constexpr float kRatingClamp = 1e-4f;

float logit(float p) {
  p = std::clamp(p, kRatingClamp, 1.0f - kRatingClamp);
  return std::log(p / (1.0f - p));
}

double sigmoid(float x) { return 1.0 / (1.0 + std::exp(-double(x))); }

// The actual draw's rating, the first, less the samples' mean.
float luck_of(std::span<const float> ratings) {
  double sum = 0.0;
  for (size_t s = 1; s < ratings.size(); ++s) sum += ratings[s];
  return ratings[0] - float(sum / double(ratings.size() - 1));
}

}  // namespace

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

WinTableDrawLuck::WinTableDrawLuck(int samples, std::shared_ptr<DrawNetwork> network,
                                   const Dictionary* dict)
    : samples_(samples),
      table_(WinPctTable::macondo_default()),
      network_(std::move(network)),
      dict_(dict) {
  if (samples_ < 1) throw util::Exception("draw luck: samples must be positive, got {}", samples_);
  if (network_ && (samples_ != nn::kDrawRatings - 1 || !dict_))
    throw util::Exception("draw luck: a draw network needs {} samples and a dictionary",
                          nn::kDrawRatings - 1);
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
  if (k == draw.bag.size()) {
    if (network_) out.network = 0.0f;
    return out;
  }
  // The actual draw, then the samples.
  std::vector<Rack> draws(size_t(samples_) + 1);
  draws[0] = draw.drawn;
  std::vector<Tile> pool(draw.bag.begin(), draw.bag.end());
  for (size_t s = 1; s < draws.size(); ++s) {
    // The first k of a partial Fisher-Yates shuffle: a uniform k-subset.
    for (size_t i = 0; i < k; ++i) {
      std::swap(pool[i], pool[std::uniform_int_distribution<size_t>(i, pool.size() - 1)(rng)]);
      draws[s].add(pool[i]);
    }
  }
  std::vector<float> ratings(draws.size());
  for (size_t s = 0; s < draws.size(); ++s) ratings[s] = rating(draw, draws[s]);
  out.baseline = luck_of(ratings);
  if (network_) out.network = luck_of(network_ratings(draw, draws, ratings));
  return out;
}

std::array<float, nn::kDrawRatings> WinTableDrawLuck::network_ratings(
  const RefillDraw& draw, std::span<const Rack> draws, std::span<const float> ratings) const {
  if (!network_) throw util::Exception("draw luck: no draw network to rate with");
  if (draws.size() != size_t(nn::kDrawRatings) || ratings.size() != draws.size())
    throw util::Exception("draw luck: the network rates {} draws, got {}", nn::kDrawRatings,
                          draws.size());
  std::vector<float> context(ValueNetInputEncoder::kInputFloats);
  ValueNetInputEncoder::encode({.board = draw.board,
                                .my_leave = draw.leave,
                                .opp_leave = draw.opp_rack,
                                .score_diff = draw.spread},
                               *dict_, HastyEquity::instance().leave_values(), context.data());
  std::vector<float> counts(size_t(nn::DrawsInput::kRowElems), 0.0f);
  std::array<float, nn::kDrawRatings> base{};
  std::array<float, nn::kDrawRatings> logits{};
  for (int s = 0; s < nn::kDrawRatings; ++s) {
    for (int i = 0; i < draws[s].size(); ++i)
      counts[size_t(s) * TILE_KINDS + draws[s].tiles()[size_t(i)]] += 1.0f;
    base[size_t(s)] = logit(ratings[s]);
  }
  network_->rate(context.data(), counts.data(), base.data(), logits.data());
  std::array<float, nn::kDrawRatings> out{};
  for (size_t s = 0; s < out.size(); ++s) out[s] = float(sigmoid(logits[s]));
  return out;
}

}  // namespace scribblez
