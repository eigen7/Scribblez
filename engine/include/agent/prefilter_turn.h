#pragma once

// The prefilter research's record of a turn whose agent valued every legal
// move (docs/plans/deep_bot.md, "The prefilter as research"): how far down
// static equity's ranking the agent's best was, and what keeping only static
// equity's top K would have cost it, at each of a few K. DeepBot's greedy
// turns make one (agent/deep_bot.h), and the .prefilter sidecar files them
// (data/prefilter_log.h).

#include <array>

namespace scribblez {

// The cutoffs a record's shortfalls are at.
inline constexpr std::array<int, 5> kPrefilterKs = {5, 10, 20, 50, 100};

struct PrefilterTurn {
  int legal = 0;      // the moves valued; 0 for a turn that has no record
  int best_rank = 0;  // the best value's rank in static equity's order, 1 the top
  // The best value minus the best within static equity's top kPrefilterKs[i]:
  // what that cutoff would have given up.
  std::array<float, kPrefilterKs.size()> shortfall{};
};

}  // namespace scribblez
