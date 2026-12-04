// The .prefilter sidecar (data/prefilter_log.h): the .slog writer files every
// prefilter record beside its .slog, addressed by the game's index in the
// file and the turn's record, with the turn's bag.

#include "agent/agent.h"
#include "data/binary_log.h"
#include "data/prefilter_log.h"
#include "data/slog_sampling.h"
#include "game/game.h"
#include "lexicon/dictionary.h"
#include "temp_dir.h"
#include "util/exception.h"

#include <gtest/gtest.h>

#include <filesystem>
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

// Plays the top-scoring move, reporting a made-up prefilter record at every
// turn.
class RecordingAgent : public Agent {
 public:
  RecordingAgent() : Agent(0, "recorder") {}
  MoveDecision make_move(const MoveRequest& req) override;

 private:
  int moves_ = 0;
};

MoveDecision RecordingAgent::make_move(const MoveRequest& req) {
  const std::vector<Move> plays = generate_legal_plays(req);
  Move best = Move::pass();
  for (const Move& m : plays)
    if (best.type() == MoveType::PASS || m.score() > best.score()) best = m;
  MoveDecision d(best);
  d.prefilter = {.legal = int(plays.size()) + 1, .best_rank = 1 + moves_ % 7, .shortfall = {}};
  d.prefilter.shortfall[2] = 0.01f * float(moves_++);
  return d;
}

class PrefilterLogTest : public ::testing::Test {
 protected:
  void SetUp() override { tmp_ = scribblez::testing::make_temp_dir("scribblez_prefilter_log"); }
  void TearDown() override { std::filesystem::remove_all(tmp_); }

  // `games` games as one .slog under tmp_; returns the .slog's path.
  std::string write_games(int games);

  Dictionary dict_ = small_dict();
  std::filesystem::path tmp_;
};

std::string PrefilterLogTest::write_games(int games) {
  {
    binlog::BinaryLogWriter writer(tmp_.string(), games);
    for (int g = 0; g < games; ++g) {
      RecordingAgent a0;
      RecordingAgent a1;
      Game game(a0, a1, dict_, uint64_t(g + 1));
      game.play();
      writer.append(game.extract_log());
    }
  }
  for (const auto& e : std::filesystem::directory_iterator(tmp_))
    if (e.path().extension() == ".slog") return e.path().string();
  throw util::Exception("no .slog under {}", tmp_.string());
}

TEST_F(PrefilterLogTest, TheSlogWriterFilesEveryPrefilterRecordWithItsBag) {
  const std::string path = write_games(2);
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

}  // namespace
