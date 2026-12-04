#pragma once

// The prefilter research's record of a turn whose agent valued every legal
// move, or every one a rule did not rule out (docs/plans/deep_bot.md, "The
// prefilter as research"; docs/plans/deep_bot_cheap_self_play.md, "The
// prefilter dataset"): how far down static equity's ranking the agent's best
// was, and what keeping only static equity's top K would have cost it, at
// each of a few K. DeepBot's test turns make one (agent/deep_bot.h), and the
// .prefilter sidecar files them (data/prefilter_log.h).

#include <array>

namespace scribblez {

// The cutoffs a record's shortfalls are at.
inline constexpr std::array<int, 5> kPrefilterKs = {5, 10, 20, 50, 100};

struct PrefilterTurn {
  int legal = 0;      // the legal moves; 0 for a turn that has no record
  int valued = 0;     // the moves the agent valued, the rest ruled out
  int best_rank = 0;  // the best value's rank in static equity's order, 1 the top
  // The best value minus the best within static equity's top kPrefilterKs[i]:
  // what that cutoff would have given up.
  std::array<float, kPrefilterKs.size()> shortfall{};
  // Whether the turn was an exploratory move (Agent::exploratory_move), off
  // the agent's own play.
  bool exploring = false;
  // Whether the best is outside the agent's cutoff for keeping its game in
  // the prefilter_misses .slog (binlog::BinaryLogWriter). Not filed.
  bool keep = false;
};

}  // namespace scribblez
