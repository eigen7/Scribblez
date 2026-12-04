// The .prefilter sidecar (data/prefilter_log.h): the .slog writer files every
// prefilter record beside its .slog, addressed by the game's index in the
// file and the turn's record, with the turn's bag; and it writes the games
// with a record marked to keep again, as a .slog of the same name under
// prefilter_misses/ with their own records.

#include "agent/agent.h"
#include "data/binary_log.h"
#include "data/prefilter_log.h"
#include "data/slog_sampling.h"
#include "game/game.h"
#include "lexicon/dictionary.h"
#include "temp_dir.h"
#include "util/exception.h"

#include <gtest/gtest.h>

#include <algorithm>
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
// turn, each marked to keep if `keep`.
class RecordingAgent : public Agent {
 public:
  explicit RecordingAgent(bool keep = false) : Agent(0, "recorder"), keep_(keep) {}
  MoveDecision make_move(const MoveRequest& req) override;

 private:
  bool keep_;
  int moves_ = 0;
};

MoveDecision RecordingAgent::make_move(const MoveRequest& req) {
  const std::vector<Move> plays = generate_legal_plays(req);
  Move best = Move::pass();
  for (const Move& m : plays)
    if (best.type() == MoveType::PASS || m.score() > best.score()) best = m;
  MoveDecision d(best);
  d.prefilter = {.legal = int(plays.size()) + 1,
                 .valued = int(plays.size()),
                 .best_rank = 1 + moves_ % 7,
                 .shortfall = {},
                 .exploring = moves_ % 2 == 0,
                 .keep = keep_};
  d.prefilter.shortfall[2] = 0.01f * float(moves_++);
  return d;
}

class PrefilterLogTest : public ::testing::Test {
 protected:
  void SetUp() override { tmp_ = scribblez::testing::make_temp_dir("scribblez_prefilter_log"); }
  void TearDown() override { std::filesystem::remove_all(tmp_); }

  // `games` games as one .slog under tmp_, those in `kept` reporting records
  // marked to keep; returns the .slog's path.
  std::string write_games(int games, const std::vector<int>& kept = {});

  Dictionary dict_ = small_dict();
  std::filesystem::path tmp_;
};

std::string PrefilterLogTest::write_games(int games, const std::vector<int>& kept) {
  {
    binlog::BinaryLogWriter writer(tmp_.string(), games);
    for (int g = 0; g < games; ++g) {
      const bool keep = std::ranges::find(kept, g) != kept.end();
      RecordingAgent a0(keep);
      RecordingAgent a1(keep);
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
      EXPECT_EQ(e.valued + 1, e.legal);
      // Each agent's own moves alternate exploring, starting with its first.
      EXPECT_EQ(e.exploring, turn % 4 < 2 ? 1u : 0u);
    }
  }
  EXPECT_EQ(k, sidecar.entries.size());
  EXPECT_FALSE(std::filesystem::exists(tmp_ / binlog::kPrefilterMissesDir));
}

TEST_F(PrefilterLogTest, TheKeptGamesAreWrittenAgainUnderPrefilterMisses) {
  const std::string path = write_games(3, {1});
  const std::filesystem::path misses =
    tmp_ / binlog::kPrefilterMissesDir / std::filesystem::path(path).filename();
  ASSERT_TRUE(std::filesystem::exists(misses));
  const std::vector<char> all = binlog::load_slog_input(path);
  const std::vector<char> kept = binlog::load_slog_input(misses.string());
  const PrefilterSidecar sidecar(prefilter_path_of(misses.string()));
  EXPECT_EQ(sidecar.header.num_games, 1u);
  std::vector<TurnRecord> scratch_all, scratch_kept;
  const GameLog want = binlog::make_game_view(all.data(), 1, scratch_all, nullptr);
  const GameLog got = binlog::make_game_view(kept.data(), 0, scratch_kept, nullptr);
  ASSERT_EQ(got.num_records, want.num_records);
  for (int t = 0; t < got.num_records; ++t) EXPECT_EQ(got.records[t].move, want.records[t].move);
  EXPECT_EQ(int(sidecar.entries.size()), got.num_records);
  for (const PrefilterEntry& e : sidecar.entries) EXPECT_EQ(e.game, 0u);
}

}  // namespace
