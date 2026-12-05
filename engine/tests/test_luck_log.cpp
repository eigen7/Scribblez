// The luck of a game's draws (game/draw_luck.h): the win table's baseline
// rater (sim/win_table_draw_luck.h) rates a rack by its static value, gives a
// draw that takes the whole bag no luck, and its luck averages to zero over
// the draws the bag allows; a game records one luck per refill; the .slog
// writer files them in the .luck sidecar (data/luck_log.h), which reads back
// as written; a value network row's luck target is the signed sum of the
// refills its input cannot show; and the draw network's row of a refill reads
// the draw and the bag it came from as the game made them.

#include "agent/agent.h"
#include "data/binary_log.h"
#include "data/block_decoder.h"
#include "data/luck_log.h"
#include "game/game.h"
#include "lexicon/dictionary.h"
#include "lexicon/hasty_equity.h"
#include "nwl23_equity.h"
#include "sim/win_table_draw_luck.h"
#include "temp_dir.h"
#include "training/draw_value_task.h"
#include "training/value_net_task.h"
#include "util/exception.h"
#include "util/io.h"

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <random>
#include <string>
#include <utility>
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

// Plays the top-scoring move.
class TopScoreAgent : public Agent {
 public:
  TopScoreAgent() : Agent(0, "top") {}
  MoveDecision make_move(const MoveRequest& req) override;
};

MoveDecision TopScoreAgent::make_move(const MoveRequest& req) {
  Move best = Move::pass();
  for (const Move& m : generate_legal_plays(req))
    if (best.type() == MoveType::PASS || m.score() > best.score()) best = m;
  return best;
}

std::vector<Tile> tiles_of(const std::string& letters) {
  std::vector<Tile> out;
  for (char c : letters) out.push_back(Tile::from_char(c));
  return out;
}

class LuckTest : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!scribblez::testing::install_nwl23_hasty_equity())
      GTEST_SKIP() << "no HastyBot leave values";
    tmp_ = scribblez::testing::make_temp_dir("scribblez_luck_log");
  }
  void TearDown() override {
    if (!tmp_.empty()) std::filesystem::remove_all(tmp_);
  }

  // One game, rating its refills with `rater` if non-null.
  GameLogStorage play(const DrawLuckRater* rater, uint64_t seed = 1) const;

  Dictionary dict_ = small_dict();
  std::filesystem::path tmp_;
};

GameLogStorage LuckTest::play(const DrawLuckRater* rater, uint64_t seed) const {
  TopScoreAgent a0, a1;
  Game g(a0, a1, dict_, seed);
  if (rater) g.set_draw_luck(rater);
  g.play();
  return g.extract_log();
}

TEST_F(LuckTest, ASevenTileRackIsWorthItsSubLeavesMean) {
  const LeaveValues& values = HastyEquity::instance().leave_values();
  const Rack rack = Rack::from_string("AEINRST");
  double sum = 0;
  for (char c : std::string("AEINRST")) {
    Rack sub = rack;
    sub.remove(Tile::from_char(c));
    sum += values.lookup(sub);
  }
  EXPECT_FLOAT_EQ(rack_value(rack), float(sum / 7));
  EXPECT_FLOAT_EQ(rack_value(Rack::from_string("QU")), values.lookup(Rack::from_string("QU")));
}

TEST_F(LuckTest, ADrawThatTakesTheWholeBagHasNoLuck) {
  const WinTableDrawLuck rater(8);
  const std::vector<Tile> bag = tiles_of("QZ");
  const RefillDraw draw{.turn = 30,
                        .leave = Rack::from_string("AEIOU"),
                        .drawn = Rack::from_string("QZ"),
                        .bag = bag,
                        .spread = 10,
                        .opp_rack_size = 7};
  std::mt19937_64 rng(1);
  EXPECT_EQ(rater.rate(draw, rng).baseline, 0.0f);
}

TEST_F(LuckTest, ABlankRatesAboveABadDraw) {
  const WinTableDrawLuck rater(8);
  const std::vector<Tile> bag = tiles_of("?SVWUUIQ");
  const RefillDraw draw{.leave = Rack::from_string("AERT"), .bag = bag, .opp_rack_size = 7};
  EXPECT_GT(rater.rating(draw, Rack::from_string("?SI")),
            rater.rating(draw, Rack::from_string("VWU")));
}

// The draws the bag allows, drawn uniformly: their luck's mean is zero within
// four of its standard errors.
TEST_F(LuckTest, LuckAveragesToZeroOverTheDraws) {
  const WinTableDrawLuck rater(16);
  const std::vector<Tile> bag = tiles_of("??SSEEEAAIIOUNRTLDGVWQZXKJ");
  std::mt19937_64 rng(5);
  double sum = 0, sum_sq = 0;
  constexpr int kTrials = 3000;
  for (int t = 0; t < kTrials; ++t) {
    std::vector<Tile> pool = bag;
    std::shuffle(pool.begin(), pool.end(), rng);
    Rack drawn;
    for (int i = 0; i < 4; ++i) drawn.add(pool[size_t(i)]);
    const RefillDraw draw{.leave = Rack::from_string("AET"),
                          .drawn = drawn,
                          .bag = bag,
                          .spread = 5,
                          .opp_rack_size = 7};
    const double luck = rater.rate(draw, rng).baseline;
    sum += luck;
    sum_sq += luck * luck;
  }
  const double mean = sum / kTrials;
  const double se = std::sqrt((sum_sq / kTrials - mean * mean) / kTrials);
  EXPECT_GT(se, 0.0);
  EXPECT_LT(std::abs(mean), 4 * se);
}

TEST_F(LuckTest, AGameRecordsEachRefillsLuck) {
  const WinTableDrawLuck rater(8);
  const GameLogStorage log = play(&rater);
  ASSERT_GE(log.luck.size(), 4u);
  // The opening racks, then one per turn that drew.
  for (int p = 0; p < 2; ++p) {
    EXPECT_EQ(log.luck[size_t(p)].turn, -1);
    EXPECT_EQ(log.luck[size_t(p)].drawer, p);
    EXPECT_EQ(log.luck[size_t(p)].drawn, RACK_SIZE);
  }
  size_t k = 2;
  for (size_t t = 0; t < log.turns.size(); ++t) {
    if (log.turns[t].drawn.empty()) continue;
    ASSERT_LT(k, log.luck.size());
    EXPECT_EQ(log.luck[k].turn, int(t));
    EXPECT_EQ(log.luck[k].drawer, log.turns[t].player);
    EXPECT_EQ(log.luck[k].drawn, log.turns[t].drawn.size());
    ++k;
  }
  EXPECT_EQ(k, log.luck.size());
  EXPECT_TRUE(play(nullptr).luck.empty());
}

// A row sees the mover's opening rack and its own earlier refills; the
// opponent's luck counts against the mover.
TEST(LuckOfRow, SumsTheRefillsTheRowCannotSeeFromTheMoversSide) {
  // (game, turn, drawer, drawn, baseline)
  const std::vector<LuckEntry> refills = {{0, -1, 0, 7, 0.5f},
                                          {0, -1, 1, 7, 0.25f},
                                          {0, 0, 0, 3, 0.125f},
                                          {0, 1, 1, 2, 1.0f},
                                          {0, 2, 0, 4, 2.0f}};
  EXPECT_FLOAT_EQ(luck_of_row(refills, 0, 0), -0.25f + 0.125f - 1.0f + 2.0f);
  EXPECT_FLOAT_EQ(luck_of_row(refills, 1, 1), -0.125f + 1.0f - 2.0f);
  EXPECT_FLOAT_EQ(luck_of_row(refills, 2, 0), -1.0f + 2.0f);
}

TEST_F(LuckTest, TheSlogWriterFilesTheLuckAndAValueNetworkRowReadsItsShare) {
  const WinTableDrawLuck rater(8);
  {
    binlog::BinaryLogWriter writer(tmp_.string(), 2);
    for (uint64_t seed : {3, 4}) {
      TopScoreAgent a0, a1;
      Game g(a0, a1, dict_, seed);
      g.set_draw_luck(&rater);
      g.play();
      writer.append(g.extract_log());
    }
  }
  std::string path;
  for (const auto& e : std::filesystem::directory_iterator(tmp_))
    if (e.path().extension() == ".slog") path = e.path().string();
  const std::vector<char> slog = util::read_file_bytes(path);
  const LuckSidecar sidecar(luck_path_of(path), slog.data());
  EXPECT_EQ(sidecar.header().num_games, 2u);
  for (uint32_t g = 0; g < 2; ++g) {
    const GameLogStorage want = play(&rater, g + 3);
    const std::span<const LuckEntry> got = sidecar.game(g);
    ASSERT_EQ(got.size(), want.luck.size());
    for (size_t i = 0; i < got.size(); ++i) {
      EXPECT_EQ(got[i].turn, want.luck[i].turn);
      EXPECT_EQ(int(got[i].drawer), want.luck[i].drawer);
      EXPECT_FLOAT_EQ(got[i].baseline, want.luck[i].baseline);
    }
  }
  const GameLogStorage game0 = play(&rater, 3);
  binlog::BlockDecoder decoder(InputEncodingSpec{&dict_}, binlog::DecodeTask::kValueNet);
  std::vector<float> row(ValueNetTask::kRowFloats);
  for (int turn : {0, 1, 2}) {
    decoder.decode_one(slog.data(), path, 0, uint32_t(turn), {}, /*post_move=*/true, 0, row.data(),
                       {.luck = &sidecar});
    EXPECT_FLOAT_EQ(row[ValueNetTask::kInputFloats + ValueNetTask::kLuckOffset],
                    luck_of_row(sidecar.game(0), turn, game0.turns[size_t(turn)].player))
      << turn;
  }
}

TEST_F(LuckTest, ASidecarOfAnotherSlogIsRefused) {
  const WinTableDrawLuck rater(4);
  for (const char* dir : {"a", "b"}) {
    std::filesystem::create_directories(tmp_ / dir);
    binlog::BinaryLogWriter writer((tmp_ / dir).string(), 1);
    writer.append(play(&rater, dir[0] == 'a' ? 1 : 2));
  }
  std::string a, b;
  for (const auto& e : std::filesystem::recursive_directory_iterator(tmp_)) {
    if (e.path().extension() != ".slog") continue;
    (e.path().parent_path().filename() == "a" ? a : b) = e.path().string();
  }
  const std::vector<char> slog_b = util::read_file_bytes(b);
  EXPECT_THROW(LuckSidecar(luck_path_of(a), slog_b.data()), util::Exception);
}

// A rater that keeps every refill it is shown, rating each 0.
class RecordingRater : public DrawLuckRater {
 public:
  RefillLuck rate(const RefillDraw& draw, std::mt19937_64&) const override;
  mutable std::vector<std::pair<RefillDraw, TileCounts>> draws;  // and each one's bag
};

RefillLuck RecordingRater::rate(const RefillDraw& draw, std::mt19937_64&) const {
  TileCounts bag;
  for (Tile t : draw.bag) bag.add(t);
  draws.emplace_back(draw, bag);
  return {.turn = draw.turn, .drawer = draw.drawer, .drawn = draw.drawn.size()};
}

// The draw network's rows (training/draw_value_task.h) read each refill after
// a turn as the game made it: the tiles drawn and the bag they came from.
TEST_F(LuckTest, ADrawRowReadsTheRefillsDrawAndBag) {
  const RecordingRater rater;
  {
    binlog::BinaryLogWriter writer(tmp_.string(), 1);
    TopScoreAgent a0, a1;
    Game g(a0, a1, dict_, 5);
    g.set_draw_luck(&rater);
    g.play();
    writer.append(g.extract_log());
  }
  std::string path;
  for (const auto& e : std::filesystem::directory_iterator(tmp_))
    if (e.path().extension() == ".slog") path = e.path().string();
  const std::vector<char> slog = util::read_file_bytes(path);
  binlog::BlockDecoder decoder(InputEncodingSpec{&dict_}, binlog::DecodeTask::kDrawValue);
  std::vector<float> row(DrawValueTask::kRowFloats);
  int checked = 0;
  for (const auto& [draw, bag] : rater.draws) {
    if (draw.turn < 0) continue;
    decoder.decode_one(slog.data(), path, 0, uint32_t(draw.turn), {}, /*post_move=*/true, 0,
                       row.data(), {});
    const float* labels = row.data() + DrawValueTask::kInputFloats;
    if (labels[DrawValueTask::kDrewOffset] == 0) continue;  // the game's last record
    EXPECT_EQ(labels[DrawValueTask::kEventOffset + 1], float(draw.turn));
    for (int k = 0; k < TILE_KINDS; ++k) {
      const Tile t = Tile::of(k);
      EXPECT_EQ(row[size_t(DrawValueTask::kContextFloats + k)], float(draw.drawn.count(t)))
        << draw.turn << " " << k;
      EXPECT_EQ(labels[DrawValueTask::kBagOffset + k], float(bag.count(t)))
        << draw.turn << " " << k;
    }
    ++checked;
  }
  EXPECT_GT(checked, 5);
}

}  // namespace
