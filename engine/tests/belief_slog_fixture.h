#pragma once

// One real game as a .slog with its .forgone and .belief sidecars, for the
// tests of what reads a .belief: a small lexicon whose games are quick, an
// agent that needs no equity, and a stub rack inference model.

#include "agent/agent.h"
#include "belief/leave_params.h"
#include "data/belief_log.h"
#include "data/binary_log.h"
#include "data/forgone_play_log.h"
#include "game/game.h"
#include "lexicon/dictionary.h"
#include "lexicon/leave_value_arrays.h"
#include "util/io.h"

#include <filesystem>
#include <string>
#include <vector>

namespace scribblez::testing {

inline Dictionary small_dict() {
  return Dictionary::build_from_words(
    {"AT",    "AS",    "AN",   "AR",   "AE",    "AX",    "EX",    "OX",    "IT",    "IS",
     "IN",    "ON",    "NO",   "TO",   "OR",    "RE",    "ARE",   "ART",   "ARTS",  "CAT",
     "CATS",  "EAT",   "EATS", "ERA",  "ETA",   "OAT",   "OATS",  "RAT",   "RATS",  "RATE",
     "SET",   "SIT",   "SIN",  "TAN",  "TEA",   "TEN",   "TIN",   "TOE",   "TON",   "NET",
     "NOT",   "ROT",   "SAT",  "SEA",  "TAR",   "TIE",   "TIES",  "STAR",  "STARE", "TEAR",
     "RATES", "STONE", "NOTE", "TONE", "TONES", "IRATE", "RAISE", "ARISE", "SATIRE"});
}

// Plays the top-scoring move, or passes at its `pass_at`-th move, so the
// games are real but need no equity.
class TopScoreAgent : public Agent {
 public:
  TopScoreAgent(int tid, std::string name, int pass_at = -1)
      : Agent(tid, std::move(name)), pass_at_(pass_at) {}
  MoveDecision make_move(const MoveRequest& req) override;

 private:
  int pass_at_;
  int moves_ = 0;
};

inline MoveDecision TopScoreAgent::make_move(const MoveRequest& req) {
  if (moves_++ == pass_at_) return Move::pass();
  const std::vector<Move> plays = generate_legal_plays(req);
  if (plays.empty()) return Move::pass();
  const Move* best = &plays[0];
  for (const Move& m : plays)
    if (m.score() > best->score()) best = &m;
  return *best;
}

// The stub model: a tilt toward A and against E, the same for every row.
inline belief::LeaveParams stub_params() {
  belief::LeaveParams p{};
  p.theta[0] = 1.5f;
  p.theta[4] = -0.75f;
  p.a = 0.01f;
  return p;
}

inline const belief::LeaveParamsFn kStubRackModel = [](const float*, int count,
                                                       belief::LeaveParams* out) {
  for (int i = 0; i < count; ++i) out[i] = stub_params();
};

// One game of `dict` played from `seed` as a .slog with its .forgone sidecar
// in `dir`, which it creates; returns the .slog's path. The second player
// passes at its `pass_at`-th move.
inline std::string write_one_game(const std::filesystem::path& dir, const Dictionary& dict,
                                  uint64_t seed, int pass_at = -1) {
  std::filesystem::create_directories(dir);
  {
    TopScoreAgent a0(0, "A0"), a1(1, "A1", pass_at);
    binlog::BinaryLogWriter writer(dir.string(), /*games_per_file=*/1);
    Game g(a0, a1, dict, seed);
    g.play();
    writer.append(g.extract_log());
  }
  std::string path;
  for (const auto& e : std::filesystem::directory_iterator(dir))
    if (e.path().extension() == ".slog") path = e.path().string();
  write_forgone_sidecar(util::read_file_bytes(path), dict, forgone_path_of(path));
  return path;
}

// The .belief sidecar of the .slog at `path` under the stub model, with
// `draws` stored leaves.
inline void write_stub_beliefs(const std::string& path, const Dictionary& dict,
                               const LeaveValueArrays& table, int draws = 0) {
  const BeliefModel model{kStubRackModel, {"0123456789abcdef", "stub", 7, 2}};
  write_belief_sidecar(util::read_file_bytes(path), path, dict, table, model, draws,
                       belief_path_of(path));
}

}  // namespace scribblez::testing
