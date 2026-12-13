// test_slog_writer: writes small, deterministic .slog files for the Python
// data-pipeline tests (py/tests/test_dataloader.py and friends), which need
// real engine output without the lexicon mount.
//
//   test_slog_writer <output_dir> <num_games> <games_per_file> [--face-up-leaves]
//                    [--beliefs=<draws>] [--luck=<samples>] [--labels]
//
// Games are played between two max-score agents over a ~70-word built-in
// dictionary, with fixed per-game seeds. --face-up-leaves plays the variant and
// stamps the file headers the way GameRunner does. --beliefs also writes each
// .slog's .forgone and .belief sidecars (data/belief_log.h), the latter under
// a stub rack inference model with <draws> stored draws per turn; it reads
// HastyBot's leave values, as the value network rows do. --luck rates each
// refill's luck against <samples> draws (sim/win_table_draw_luck.h), for the
// .luck sidecar, by the same leave values. --labels has the players label
// every turn's legal plays and exchanges, each a play valued by its score
// (`label_value`) and an exchange at 0.5, for the .actionvalues sidecar
// (data/action_value_log.h).

#include "agent/agent.h"
#include "belief/leave_params.h"
#include "data/belief_log.h"
#include "data/binary_log.h"
#include "data/forgone_play_log.h"
#include "game/game.h"
#include "lexicon/dictionary.h"
#include "lexicon/hasty_equity.h"
#include "lexicon/leave_value_arrays.h"
#include "sim/win_table_draw_luck.h"
#include "util/io.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <string>

using namespace scribblez;

// A labeled play's value: its score's, so plays differ.
static double label_value(const Move& m) { return 1.0 / (1.0 + std::exp(-m.score() / 50.0)); }

// Every legal play of `plays` and exchange at `req`, valued.
static std::vector<CandidateValue> labels(const MoveRequest& req, const std::vector<Move>& plays) {
  std::vector<CandidateValue> out;
  for (const Move& m : plays) out.push_back({m, label_value(m)});
  for (const Move& m : generate_legal_exchanges(req)) out.push_back({m, 0.5});
  return out;
}

// Plays the highest-scoring legal move, breaking ties randomly; with `label`,
// labels each turn (labels()).
class HastyAgent : public Agent {
 public:
  HastyAgent(int tid, std::string name, uint64_t seed, bool label)
      : Agent(tid, std::move(name)), rng_(seed), label_(label) {}

  MoveDecision make_move(const MoveRequest& req) override {
    const std::vector<Move> plays = generate_legal_plays(req);
    if (!plays.empty()) {
      int best = -1;
      for (const auto& m : plays) best = std::max(best, int(m.score()));
      std::vector<const Move*> top;
      for (const auto& m : plays)
        if (int(m.score()) == best) top.push_back(&m);
      std::uniform_int_distribution<size_t> d(0, top.size() - 1);
      MoveDecision decision(*top[d(rng_)]);
      if (label_) decision.action_values = labels(req, plays);
      return decision;
    }
    return Move::pass();
  }

 private:
  std::mt19937_64 rng_;
  bool label_;
};

static Dictionary medium_dict() {
  return Dictionary::build_from_words({
    "CAT",  "CATS", "AT",   "AS",     "BAT",     "BATS", "HE",   "TO",   "ON",   "NO",
    "IT",   "IS",   "OAT",  "OATS",   "HAT",     "HATS", "RAT",  "RATS", "DOG",  "GOD",
    "GO",   "OD",   "DO",   "AERIES", "PARTIED", "THE",  "THEN", "THIN", "TIN",  "IN",
    "SIN",  "BIN",  "PIN",  "PAN",    "TAN",     "RAN",  "MAN",  "CAN",  "DAN",  "FAN",
    "VAN",  "AN",   "RE",   "ARE",    "CARE",    "DARE", "FARE", "HARE", "MARE", "PARE",
    "RARE", "TARE", "WARE", "OR",     "FOR",     "NOR",  "TOR",  "COR",  "AH",   "OH",
    "OX",   "AX",   "EX",   "ADD",    "ODD",     "ILL",  "ALL",  "EEL",  "ERA",  "ERR",
  });
}

// The stub rack inference model: a tilt toward A and against E, toward
// higher-valued leaves, the same for every row.
static void stub_model(const float*, int count, belief::LeaveParams* out) {
  for (int i = 0; i < count; ++i) {
    out[i] = {};
    out[i].theta[0] = 1.5f;
    out[i].theta[4] = -0.75f;
    out[i].a = 0.01f;
  }
}

// Writes the .forgone, then the .belief, beside every .slog in `out_dir`.
static void write_sidecars(const std::string& out_dir, const Dictionary& dict, int draws) {
  HastyEquity::init(HastyEquity::default_leaves_path("NWL23"),
                    HastyEquity::default_peg_table("NWL23"));
  const LeaveValueArrays table(HastyEquity::instance().leave_values());
  const BeliefModel model{stub_model, {"0123456789abcdef", "stub", 0, 0}};
  for (const auto& e : std::filesystem::directory_iterator(out_dir)) {
    if (e.path().extension() != ".slog") continue;
    const std::string path = e.path().string();
    const std::vector<char> slog = util::read_file_bytes(path);
    write_forgone_sidecar(slog, dict, forgone_path_of(path));
    write_belief_sidecar(slog, path, dict, table, model, draws, belief_path_of(path));
  }
}

static const char* const kUsage =
  "Usage: test_slog_writer <output_dir> <num_games> <games_per_file> [--face-up-leaves] "
  "[--beliefs=<draws>] [--luck=<samples>] [--labels]\n";

int main(int argc, char* argv[]) {
  if (argc < 4) {
    std::cerr << kUsage;
    return 1;
  }
  bool face_up = false;
  int belief_draws = -1;  // no sidecars
  int luck_samples = 0;   // no .luck
  bool label = false;
  for (int i = 4; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--face-up-leaves") {
      face_up = true;
    } else if (arg.starts_with("--beliefs=")) {
      belief_draws = std::atoi(arg.c_str() + std::strlen("--beliefs="));
    } else if (arg == "--labels") {
      label = true;
    } else if (arg.starts_with("--luck=")) {
      luck_samples = std::atoi(arg.c_str() + std::strlen("--luck="));
    } else {
      std::cerr << kUsage;
      return 1;
    }
  }
  const std::string out_dir = argv[1];
  const int num_games = std::atoi(argv[2]);
  const int games_per_file = std::atoi(argv[3]);

  if (num_games <= 0 || games_per_file <= 0) {
    std::cerr << "num_games and games_per_file must be > 0\n";
    return 1;
  }

  Dictionary dict = medium_dict();
  std::unique_ptr<WinTableDrawLuck> luck;
  if (luck_samples > 0) {
    HastyEquity::init(HastyEquity::default_leaves_path("NWL23"),
                      HastyEquity::default_peg_table("NWL23"));
    luck = std::make_unique<WinTableDrawLuck>(luck_samples);
  }
  binlog::BinaryLogWriter writer(out_dir, games_per_file,
                                 face_up ? binlog::kFlagFaceUpLeaves : uint16_t{0});

  for (int i = 0; i < num_games; ++i) {
    uint64_t seed = 3000 + i;
    HastyAgent a0(0, "A0", seed ^ 0x1111111111111111ULL, label);
    HastyAgent a1(1, "A1", seed ^ 0x2222222222222222ULL, label);
    Game g(a0, a1, dict, seed);
    g.set_face_up_leaves(face_up);
    if (luck) g.set_draw_luck(luck.get());
    g.play();
    writer.append(g.extract_log());
  }
  writer.flush();
  if (belief_draws >= 0) write_sidecars(out_dir, dict, belief_draws);

  std::cout << "Wrote " << num_games << " games to " << out_dir << "\n";
  return 0;
}
