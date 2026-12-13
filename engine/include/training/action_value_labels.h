#pragma once

// The action-value network's labels (docs/plans/deep_bot_action_values.md,
// "Labels"), the .actionvalues sidecar's content (data/action_value_log.h):
// at a few turns of each game of a .slog, every legal play and exchange the
// mover had, valued as DeepBot's greedy turn values a candidate in belief
// mode, the value network's win value of its afterstate from the mover's
// side, under the belief the .slog's .belief sidecar holds for the turn.

#include "data/belief_log.h"
#include "nn/onnx_metadata.h"
#include "sim/rollout_values.h"

#include <cstdint>
#include <string>
#include <vector>

namespace scribblez {

class Dictionary;

struct ActionValueLabelParams {
  // Each game's labeled turns, drawn from those its .belief covers; fewer in
  // a game with fewer.
  int turns_per_game = 4;
  uint64_t seed = 0;
};

// Labels the loaded .slog `slog` at `slog_path`, whose .belief sidecar is
// `belief`, valuing every move with `values`, and writes the sidecar
// atomically to `path` under the value network `model`'s identity. A turn with
// fewer than two legal moves, which has nothing to rank, is not labeled.
void write_action_value_labels(const std::vector<char>& slog, const std::string& slog_path,
                               const BeliefSidecar& belief, const Dictionary& dict,
                               LeafValues& values, const nn::ModelIdentity& model,
                               const ActionValueLabelParams& params, const std::string& path);

}  // namespace scribblez
