#pragma once

#include "game/move.h"

namespace scribblez {

// A move the agent weighed and its value to the agent, in the agent's own
// scale (DeepBot's: the value network's win value).
struct CandidateValue {
  Move move;
  double value = 0;
};

}  // namespace scribblez
