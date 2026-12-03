// The .labels sidecar (data/label_log.h): the .slog writer files each game's
// labeled turns beside its .slog, addressed by the game's index in the file
// and the turn's record, and every field reads back as written; a .slog whose
// games labeled nothing gets no sidecar; and a sidecar that does not belong to
// its .slog, or is cut short, is refused.

#include "agent/agent.h"
#include "data/binary_log.h"
#include "data/label_log.h"
#include "data/prefilter_log.h"
#include "data/slog_sampling.h"
#include "game/game.h"
#include "lexicon/dictionary.h"
#include "sim/labeled_turn_search.h"
#include "temp_dir.h"
#include "util/exception.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace scribblez;

namespace {

Dictionary small_dict() {
  return Dictionary::build_from_words(
    {"AT",  "AS",   "AN",   "AR",   "AE",   "IT",   "IS",    "IN",    "ON",    "NO",
     "TO",  "OR",   "RE",   "ARE",  "ART",  "ARTS", "EAT",   "EATS",  "ERA",   "ETA",
     "OAT", "OATS", "RAT",  "RATS", "RATE", "SET",  "SIT",   "SIN",   "TAN",   "TEA",
     "TEN", "TIN",  "TOE",  "TON",  "NET",  "NOT",  "ROT",   "SAT",   "SEA",   "TAR",
     "TIE", "TIES", "STAR", "TEAR", "NOTE", "TONE", "TONES", "STARE", "RATES", "STONE"});
}

// A made-up search whose fields all differ, its best `best`, numbered `n`.
LabeledSearch fake_search(const Move& best, const Rack& rack, int n) {
  LabeledSearch s{.params = {.candidates = 2,
                             .deals = 3,
                             .first_deals = 1,
                             .plies = 2,
                             .ply_moves = 7,
                             .race_sigmas = 2.5},
                  .legal = 40 + n};
  s.candidates.push_back({.move = Move::pass(), .greedy = 0.25, .deals = {Wld{0.1f, 0.2f, 0.7f}}});
  s.candidates.push_back({.move = best,
                          .greedy = 0.5 + 0.01 * n,
                          .deals = {Wld{0.6f, 0.0f, 0.4f}, Wld{0.5f, 0.1f, 0.4f},
                                    Wld{float(n) / 100, 0.0f, 1 - float(n) / 100}}});
  s.opp_leaves = {Rack{}, rack, Rack::from_string("AE")};
  s.best = 1;
  s.leaf_evals = 1000 + n;
  return s;
}

// Plays the top-scoring move; at every third of its moves, reports a made-up
// search whose best is that move, keeping a copy of each.
class LabelingAgent : public Agent {
 public:
  explicit LabelingAgent(bool labels) : Agent(0, "labeler"), labels_(labels) {}
  MoveDecision make_move(const MoveRequest& req) override;

  std::vector<LabeledSearch> searches;

 private:
  bool labels_;
  int moves_ = 0;
};

MoveDecision LabelingAgent::make_move(const MoveRequest& req) {
  const std::vector<Move> plays = generate_legal_plays(req);
  Move best = Move::pass();
  for (const Move& m : plays)
    if (best.type() == MoveType::PASS || m.score() > best.score()) best = m;
  MoveDecision d(best);
  // A made-up prefilter record at every turn, numbered by its move.
  d.prefilter = {.legal = int(plays.size()) + 1, .best_rank = 1 + moves_ % 7, .shortfall = {}};
  d.prefilter.shortfall[2] = 0.01f * float(moves_);
  if (labels_ && moves_++ % 3 == 0) {
    searches.push_back(fake_search(best, req.my_rack, int(searches.size())));
    d.search = std::make_shared<const LabeledSearch>(searches.back());
  }
  return d;
}

void expect_same(const LabeledSearch& a, const LabeledSearch& b) {
  EXPECT_EQ(a.params.candidates, b.params.candidates);
  EXPECT_EQ(a.params.deals, b.params.deals);
  EXPECT_EQ(a.params.first_deals, b.params.first_deals);
  EXPECT_EQ(a.params.plies, b.params.plies);
  EXPECT_EQ(a.params.ply_moves, b.params.ply_moves);
  EXPECT_DOUBLE_EQ(a.params.race_sigmas, b.params.race_sigmas);
  EXPECT_EQ(a.legal, b.legal);
  EXPECT_EQ(a.best, b.best);
  EXPECT_EQ(a.leaf_evals, b.leaf_evals);
  EXPECT_EQ(a.opp_leaves, b.opp_leaves);
  ASSERT_EQ(a.candidates.size(), b.candidates.size());
  for (size_t c = 0; c < a.candidates.size(); ++c) {
    EXPECT_EQ(a.candidates[c].move, b.candidates[c].move);
    EXPECT_FLOAT_EQ(float(a.candidates[c].greedy), float(b.candidates[c].greedy));
    EXPECT_EQ(a.candidates[c].deals, b.candidates[c].deals);
  }
}

class LabelLogTest : public ::testing::Test {
 protected:
  void SetUp() override { tmp_ = scribblez::testing::make_temp_dir("scribblez_label_log"); }
  void TearDown() override { std::filesystem::remove_all(tmp_); }

  // `games` games as one .slog under `dir`, the labeler in seat 0 (labeling
  // if `labels`); returns the .slog's path.
  std::string write_games(const std::string& dir, int games, bool labels);

  Dictionary dict_ = small_dict();
  std::filesystem::path tmp_;
  std::vector<std::vector<LabeledSearch>> searches_;  // by game
};

std::string LabelLogTest::write_games(const std::string& dir, int games, bool labels) {
  const std::filesystem::path out = tmp_ / dir;
  std::filesystem::create_directories(out);
  {
    binlog::BinaryLogWriter writer(out.string(), games);
    for (int g = 0; g < games; ++g) {
      LabelingAgent a0(labels);
      LabelingAgent a1(false);
      Game game(a0, a1, dict_, uint64_t(g + 1));
      game.play();
      writer.append(game.extract_log());
      searches_.push_back(a0.searches);
    }
  }
  for (const auto& e : std::filesystem::directory_iterator(out))
    if (e.path().extension() == ".slog") return e.path().string();
  throw util::Exception("no .slog under {}", out.string());
}

TEST_F(LabelLogTest, TheSlogWriterFilesEachLabeledTurnBesideItsGame) {
  const std::string path = write_games("a", 2, true);
  const std::vector<char> slog = binlog::load_slog_input(path);
  const LabelSidecar sidecar(labels_path_of(path), slog.data());
  std::vector<TurnRecord> scratch;
  size_t k = 0;
  for (uint32_t g = 0; g < 2; ++g) {
    const GameLog log = binlog::make_game_view(slog.data(), g, scratch, nullptr);
    ASSERT_FALSE(searches_[g].empty());
    for (const LabeledSearch& want : searches_[g]) {
      ASSERT_LT(k, sidecar.entries().size());
      const LabelEntry& e = sidecar.entries()[k++];
      EXPECT_EQ(e.game, g);
      // The turn is the labeler's, and it played the search's best.
      ASSERT_LT(int(e.turn), log.num_records);
      EXPECT_EQ(log.records[e.turn].player, 0);
      EXPECT_EQ(log.records[e.turn].move, want.candidates[want.best].move);
      expect_same(e.search, want);
    }
  }
  EXPECT_EQ(k, sidecar.entries().size());
}

TEST_F(LabelLogTest, TheSlogWriterFilesEveryPrefilterRecordWithItsBag) {
  const std::string path = write_games("p", 2, true);
  const std::vector<char> slog = binlog::load_slog_input(path);
  const PrefilterSidecar sidecar(prefilter_path_of(path));
  EXPECT_EQ(sidecar.header.num_games, 2u);
  std::vector<TurnRecord> scratch;
  size_t k = 0;
  for (uint32_t g = 0; g < 2; ++g) {
    const GameLog log = binlog::make_game_view(slog.data(), g, scratch, nullptr);
    binlog::complete_turn_records(log, log.num_records, scratch);
    // Every turn of both players made a record.
    for (int turn = 0; turn < log.num_records; ++turn, ++k) {
      ASSERT_LT(k, sidecar.entries.size());
      const PrefilterEntry& e = sidecar.entries[k];
      EXPECT_EQ(e.game, g);
      EXPECT_EQ(int(e.turn), turn);
      EXPECT_EQ(int(e.bag), log.records[turn].bag_size_before);
      EXPECT_GE(e.best_rank, 1u);
    }
  }
  EXPECT_EQ(k, sidecar.entries.size());
}

TEST_F(LabelLogTest, GamesThatLabelNothingGetNoSidecar) {
  const std::string path = write_games("a", 2, false);
  EXPECT_FALSE(std::filesystem::exists(labels_path_of(path)));
}

TEST_F(LabelLogTest, ASidecarOfAnotherSlogIsRefused) {
  const std::string a = write_games("a", 2, true);
  const std::string b = write_games("b", 3, true);
  const std::vector<char> slog_b = binlog::load_slog_input(b);
  EXPECT_THROW(LabelSidecar(labels_path_of(a), slog_b.data()), util::Exception);
}

TEST_F(LabelLogTest, ATruncatedSidecarIsRefused) {
  const std::string path = write_games("a", 1, true);
  const std::string labels = labels_path_of(path);
  std::filesystem::resize_file(labels, std::filesystem::file_size(labels) - 5);
  const std::vector<char> slog = binlog::load_slog_input(path);
  EXPECT_THROW(LabelSidecar(labels, slog.data()), util::Exception);
}

}  // namespace
