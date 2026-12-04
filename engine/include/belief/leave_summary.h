#pragma once

// A belief about a leave as the value network reads it in belief mode
// (encoding/value_net_input_encoder.h): the model's parameters and the
// summaries one LeaveSampler pass gives (belief/leave_sampler.h). The .belief
// sidecar stores one per turn (data/belief_log.h), and DeepBot builds one per
// turn in belief mode (agent/deep_bot.h), both with summarize().

#include "belief/leave_params.h"
#include "game/tile.h"

#include <array>

namespace scribblez::belief {

struct LeaveQuery;
class LeaveSampler;

struct LeaveSummary {
  int length = 0;  // of the leave, which a player knows
  LeaveParams params{};
  double value_mean = 0;  // of the leave's value, in points
  double value_sd = 0;
  std::array<double, TILE_KINDS> expected{};  // the expected count of each kind in the leave
};

// The summary of `q`'s leave: `belief`'s moments under `params` where there
// is a belief, a leave of a length the leave table holds. Otherwise the leave
// is empty, or a pass's whole rack, which the table does not hold: its
// expected counts are its length times each kind's share of the pool, and the
// parameters and value moments stay zero.
LeaveSummary summarize(const LeaveQuery& q, const LeaveParams& params, const LeaveSampler* belief);

}  // namespace scribblez::belief
