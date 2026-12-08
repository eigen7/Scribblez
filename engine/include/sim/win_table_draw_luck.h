#pragma once

// The luck correction's raters (docs/plans/deep_bot_luck_correction.md).
//
// The baseline ("The baseline"): a draw's rating is the win table's
// probability that the drawer wins, read at the drawer's lead plus the static
// value of the rack the draw makes, and at the tiles the drawer cannot see
// after it (the bag and the opponent's rack). The table's cell is for the side
// to move, and after a refill the opponent moves, so the rating ignores the
// tempo; that costs some of the variance it removes and no bias. It sees
// neither the board nor the opponent's tiles.
//
// The draw network ("The draw network"), where the rater has one: a refill's
// context, the value network's row from the drawer's side with the opponent's
// whole rack for their leave, rated with each draw by a network that learns a
// correction to the baseline's logit. It rates the same draws as the baseline,
// the actual one and nn::kDrawRatings - 1 samples, so a refill's two lucks
// differ only by the rating.

#include "game/draw_luck.h"
#include "game/rack.h"
#include "nn/model_specs.h"
#include "sim/win_pct_table.h"

#include <array>
#include <memory>
#include <span>
#include <string>

namespace scribblez {

class Dictionary;

// The static value of `rack` by HastyBot's leave values (HastyEquity, which
// must be initialized): its own value up to 6 tiles, the table's longest, and
// for 7 the mean over its seven 6-tile sub-leaves.
float rack_value(const Rack& rack);

// A served draw network (nn::DrawValueSpec): one context row's logit of each of
// its nn::kDrawRatings draws. Thread-safe.
class DrawNetwork {
 public:
  virtual ~DrawNetwork() = default;
  // `context` is a ValueNetInputEncoder row; `draws` kDrawRatings x TILE_KINDS
  // counts; `base` and `logits` kDrawRatings floats.
  virtual void rate(const float* context, const float* draws, const float* base, float* logits) = 0;
};

class WinTableDrawLuck : public DrawLuckRater {
 public:
  // Rates each refill against `samples` draws; Macondo's win table. With a
  // `network`, also by it, which needs samples == nn::kDrawRatings - 1 and the
  // `dict` its context rows are encoded over.
  explicit WinTableDrawLuck(int samples, std::shared_ptr<DrawNetwork> network = nullptr,
                            const Dictionary* dict = nullptr);

  RefillLuck rate(const RefillDraw& draw, std::mt19937_64& rng) const override;

  // The baseline's rating of `drawn` as the refill `draw`'s draw.
  float rating(const RefillDraw& draw, const Rack& drawn) const;

  // The network's ratings, as win probabilities, of `draws` (kDrawRatings of
  // them, the actual draw first) as `draw`'s draw, which the baseline rated
  // `ratings`. Needs the network.
  std::array<float, nn::kDrawRatings> network_ratings(const RefillDraw& draw,
                                                      std::span<const Rack> draws,
                                                      std::span<const float> ratings) const;

 private:
  int samples_;
  const WinPctTable& table_;
  std::shared_ptr<DrawNetwork> network_;
  const Dictionary* dict_;
};

// A rater with `samples` draws, rating by the draw network at `model` (an ONNX
// export, served through TensorRT) as well when `model` is not empty.
// Defined in scribblez_neural_agents (sim/draw_luck_factory.cpp), the library
// that may reach TensorRT.
std::unique_ptr<DrawLuckRater> make_draw_luck(int samples, const std::string& model);

}  // namespace scribblez
