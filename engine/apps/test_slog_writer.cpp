// test_slog_writer: writes small, deterministic .slog files for the Python
// data-pipeline tests (py/tests/test_dataloader.py and friends), which need
// real engine output without the lexicon mount.
//
//   test_slog_writer <output_dir> <num_games> <games_per_file> [--face-up-leaves]
//                    [--beliefs=<draws>] [--labels]
//
// Games are played between two max-score agents over a ~70-word built-in
// dictionary, with fixed per-game seeds. --face-up-leaves plays the variant and
// stamps the file headers the way GameRunner does. --beliefs also writes each
// .slog's .forgone and .belief sidecars (data/belief_log.h), the latter under
// a stub leave inference model with <draws> stored draws per turn; it reads
// HastyBot's leave values, as the leaf eval rows do. --labels has the first
// player label every fourth of its turns with a made-up search
// (kFakeDeals), whose .labels sidecar the .slog writer files beside it: its
// best is the move played, over two deals, and the next legal play, if any,
// over one, the opponent's leave empty in every deal.

#include "agent/agent.h"
#include "belief/leave_params.h"
#include "data/belief_log.h"
#include "data/binary_log.h"
#include "data/forgone_play_log.h"
#include "game/game.h"
#include "lexicon/dictionary.h"
#include "lexicon/hasty_equity.h"
#include "lexicon/leave_value_arrays.h"
#include "sim/labeled_turn_search.h"
#include "util/io.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <string>

using namespace scribblez;

// The made-up search's deal values: the best's two, then the other's one.
constexpr std::array<Wld, 3> kFakeDeals = {Wld{0.6f, 0.0f, 0.4f}, Wld{0.8f, 0.0f, 0.2f},
                                           Wld{0.1f, 0.1f, 0.8f}};

// A made-up search whose best is `played`, at a turn whose legal plays are
// `plays`.
LabeledSearch fake_search(const Move& played, const std::vector<Move>& plays) {
  LabeledSearch s{.legal = int(plays.size())};
  s.candidates.push_back({.move = played, .greedy = 0.6, .deals = {kFakeDeals[0], kFakeDeals[1]}});
  for (const Move& m : plays) {
    if (m == played) continue;
    s.candidates.push_back({.move = m, .greedy = 0.4, .deals = {kFakeDeals[2]}});
    break;
  }
  s.opp_leaves = {Rack{}, Rack{}};
  return s;
}

// Plays the highest-scoring legal move, breaking ties randomly; with `labels`,
// reports a made-up search at every fourth of its turns.
class HastyAgent : public Agent {
 public:
  HastyAgent(int tid, std::string name, uint64_t seed, bool labels = false)
      : Agent(tid, std::move(name)), rng_(seed), labels_(labels) {}

  MoveDecision make_move(const MoveRequest& req) override;

 private:
  std::mt19937_64 rng_;
  bool labels_;
  int moves_ = 0;
};

MoveDecision HastyAgent::make_move(const MoveRequest& req) {
  const std::vector<Move> plays = generate_legal_plays(req);
  if (plays.empty()) return Move::pass();
  int best = -1;
  for (const auto& m : plays) best = std::max(best, int(m.score()));
  std::vector<const Move*> top;
  for (const auto& m : plays)
    if (int(m.score()) == best) top.push_back(&m);
  std::uniform_int_distribution<size_t> d(0, top.size() - 1);
  MoveDecision decision(*top[d(rng_)]);
  if (labels_ && req.bag_size > 0 && moves_++ % 4 == 0)
    decision.search = std::make_shared<const LabeledSearch>(fake_search(decision.move, plays));
  return decision;
}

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

// The stub leave inference model: a tilt toward A and against E, toward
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
  HastyEquity::init(HastyEquity::default_leaves_path("NWL23"), HastyEquity::default_peg_path());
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
  "[--beliefs=<draws>] [--labels]\n";

int main(int argc, char* argv[]) {
  if (argc < 4) {
    std::cerr << kUsage;
    return 1;
  }
  bool face_up = false;
  int belief_draws = -1;  // no sidecars
  bool labels = false;
  for (int i = 4; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--face-up-leaves") {
      face_up = true;
    } else if (arg.starts_with("--beliefs=")) {
      belief_draws = std::atoi(arg.c_str() + std::strlen("--beliefs="));
    } else if (arg == "--labels") {
      labels = true;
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
  binlog::BinaryLogWriter writer(out_dir, games_per_file,
                                 face_up ? binlog::kFlagFaceUpLeaves : uint16_t{0});

  for (int i = 0; i < num_games; ++i) {
    uint64_t seed = 3000 + i;
    HastyAgent a0(0, "A0", seed ^ 0x1111111111111111ULL, labels);
    HastyAgent a1(1, "A1", seed ^ 0x2222222222222222ULL);
    Game g(a0, a1, dict, seed);
    g.set_face_up_leaves(face_up);
    g.play();
    writer.append(g.extract_log());
  }
  writer.flush();
  if (belief_draws >= 0) write_sidecars(out_dir, dict, belief_draws);

  std::cout << "Wrote " << num_games << " games to " << out_dir << "\n";
  return 0;
}
