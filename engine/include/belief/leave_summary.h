#pragma once

// A belief about a leave as the leaf network reads it in belief mode
// (encoding/leaf_eval_input_encoder.h): the model's parameters and the
// summaries one LeaveSampler pass gives (belief/leave_sampler.h). The .belief
// sidecar stores one per turn (data/belief_log.h).

#include "belief/leave_params.h"
#include "game/tile.h"

#include <array>

namespace scribblez::belief {

struct LeaveSummary {
  int length = 0;  // of the leave, which a player knows
  LeaveParams params{};
  double value_mean = 0;  // of the leave's value, in points
  double value_sd = 0;
  std::array<double, TILE_KINDS> expected{};  // the expected count of each kind in the leave
};

}  // namespace scribblez::belief
