#include "training/action_value_labels.h"

#include "agent/agent.h"
#include "data/action_value_log.h"
#include "data/block_decoder.h"
#include "data/forgone_play_log.h"
#include "sim/hasty_rollout_task.h"
#include "util/math.h"
#include "util/work_pool.h"

#include <algorithm>
#include <functional>
#include <numeric>
#include <random>

namespace scribblez {

namespace {

// The turns a sidecar labels at a time: their leaves, a post-move board each,
// are held together for one call of the value network.
constexpr size_t kTurnsPerCall = 16;

struct TurnRef {
  uint32_t game;
  int turn;
};

// A turn being labeled: its moves, the belief they are valued under, and a
// leaf per move.
struct TurnLeaves {
  LabeledTurn labels;
  belief::LeaveSummary belief;
  std::vector<CpuLeaf> leaves;
};

const binlog::GameMetadata& game_metadata(const std::vector<char>& slog, uint32_t game) {
  return reinterpret_cast<const binlog::GameMetadata*>(slog.data() +
                                                       sizeof(binlog::FileHeader))[game];
}

// Up to params.turns_per_game turns of each game that `belief` covers, in game
// and turn order, drawn by the seed, the file and the game.
std::vector<TurnRef> pick_turns(const std::vector<char>& slog, const BeliefSidecar& belief,
                                const ActionValueLabelParams& params) {
  const uint32_t num_games = reinterpret_cast<const binlog::FileHeader*>(slog.data())->num_games;
  const uint64_t file_key = std::hash<std::string>{}(forgone_slog_binding(slog.data()));
  std::vector<TurnRef> out;
  for (uint32_t g = 0; g < num_games; ++g) {
    std::vector<int> turns(belief.game(g).size());
    std::iota(turns.begin(), turns.end(), int(game_metadata(slog, g).eligible_begin));
    std::mt19937_64 rng(util::splitmix64(params.seed ^ util::splitmix64(file_key ^ g)));
    std::shuffle(turns.begin(), turns.end(), rng);
    turns.resize(std::min(turns.size(), size_t(std::max(params.turns_per_game, 0))));
    std::ranges::sort(turns);
    for (int t : turns) out.push_back({g, t});
  }
  return out;
}

// `out`'s moves and leaves at `ref`, replayed by `decoder`; no moves where the
// turn has nothing to rank or no belief.
void build_turn(binlog::BlockDecoder& decoder, const std::vector<char>& slog,
                const std::string& slog_path, const BeliefSidecar& belief, const Dictionary& dict,
                TurnRef ref, TurnLeaves& out) {
  out.labels = {.game = ref.game, .turn = ref.turn, .moves = {}};
  out.leaves.clear();
  const binlog::ReplayedTurn t =
    decoder.replay_turn(slog.data(), slog_path, ref.game, uint32_t(ref.turn), belief, dict);
  if (!t.opp_belief) return;
  out.belief = *t.opp_belief;
  static const Rack kHidden;
  const MoveRequest req{*t.board, dict, *t.rack, kHidden, t.my_score, t.opp_score, t.bag};
  std::vector<Move> moves = generate_legal_plays(req);
  const std::vector<Move> exchanges = generate_legal_exchanges(req);
  moves.insert(moves.end(), exchanges.begin(), exchanges.end());
  if (moves.size() < 2) return;
  out.labels.moves.reserve(moves.size());
  out.leaves.reserve(moves.size());
  for (const Move& m : moves) {
    const RolloutStart s = make_rollout_start(*t.board, *t.rack, t.my_score, t.opp_score, m, 0);
    out.leaves.push_back({s.board, {s.leave, Rack{}}, {s.my_score, s.opp_score}, &out.belief});
    out.labels.moves.push_back({m, 0.0f});
  }
}

// Values every leaf of `turns` in one call, into their labels.
void value_turns(std::vector<TurnLeaves>& turns, LeafValues& values) {
  std::vector<const CpuLeaf*> ptrs;
  for (const TurnLeaves& t : turns)
    for (const CpuLeaf& leaf : t.leaves) ptrs.push_back(&leaf);
  const std::vector<Wld> wld = values.predict_wld(ptrs);
  size_t i = 0;
  for (TurnLeaves& t : turns)
    for (ActionValueMove& m : t.labels.moves) m.value = float(win_value(wld[i++]));
}

}  // namespace

void write_action_value_labels(const std::vector<char>& slog, const std::string& slog_path,
                               const BeliefSidecar& belief, const Dictionary& dict,
                               LeafValues& values, const nn::ModelIdentity& model,
                               const ActionValueLabelParams& params, const std::string& path) {
  const std::vector<TurnRef> refs = pick_turns(slog, belief, params);
  std::vector<LabeledTurn> labeled;
  std::vector<TurnLeaves> chunk;
  for (size_t first = 0; first < refs.size(); first += kTurnsPerCall) {
    chunk.resize(std::min(kTurnsPerCall, refs.size() - first));
    util::parallel_lanes(chunk.size(), [&](util::LaneCursor& cursor) {
      binlog::BlockDecoder decoder(InputEncodingSpec{&dict}, binlog::DecodeTask::kActionValue);
      size_t i;
      while (cursor.next(i))
        build_turn(decoder, slog, slog_path, belief, dict, refs[first + i], chunk[i]);
    });
    value_turns(chunk, values);
    for (TurnLeaves& t : chunk)
      if (!t.labels.moves.empty()) labeled.push_back(std::move(t.labels));
  }
  const uint32_t num_games = reinterpret_cast<const binlog::FileHeader*>(slog.data())->num_games;
  write_action_value_sidecar(path, num_games, forgone_slog_binding(slog.data()), model, labeled);
}

}  // namespace scribblez
