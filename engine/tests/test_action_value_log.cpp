// The action-value network's labels and rows: the .slog writer files a game's
// labeled turns (GameLogStorage::action_values) as the .actionvalues sidecar
// (data/action_value_log.h), those of the rack inference rows' region only,
// which refuses another .slog's; and an action-value row
// (training/action_value_task.h), decoded one at a time or through the
// DataLoader, is the turn's pre-move position in belief mode with its labeled
// moves, each with its cross-check changes (chunked masks), transposed with
// the row, and keeps the best half of its slots when the moves overflow them,
// while a .slog without labels has no rows. The
// labels are a stub agent's (belief_slog_fixture.h). Reads HastyBot's NWL23
// leave values and skips without the Macondo checkout.

#include "belief_slog_fixture.h"
#include "data/action_value_log.h"
#include "data/belief_log.h"
#include "data/binary_log.h"
#include "data/block_decoder.h"
#include "data/data_loader.h"
#include "encoding/action_value_move_encoder.h"
#include "encoding/value_net_input_encoder.h"
#include "lexicon/hasty_equity.h"
#include "lexicon/leave_value_arrays.h"
#include "lexicon/leave_values.h"
#include "temp_dir.h"
#include "training/action_value_task.h"
#include "util/exception.h"
#include "util/io.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace scribblez;
using Task = ActionValueTrainTask;
using MoveEncoder = ActionValueMoveEncoder;
using scribblez::testing::score_value;

namespace {

const std::string kLeaves = HastyEquity::default_leaves_path("NWL23");

const binlog::GameMetadata& game_0(const std::vector<char>& slog) {
  return *reinterpret_cast<const binlog::GameMetadata*>(slog.data() + sizeof(binlog::FileHeader));
}

// Game 0's records of `slog` through turn `turn`, filled in by replay.
std::vector<TurnRecord> records_through(const std::vector<char>& slog, int turn) {
  std::vector<TurnRecord> scratch;
  const GameLog g = binlog::make_game_view(slog.data(), 0, scratch, nullptr);
  binlog::complete_turn_records(g, turn + 1, scratch);
  return scratch;
}

class ActionValueLogTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!std::filesystem::exists(kLeaves)) return;
    table_ = std::make_unique<LeaveValueArrays>(LeaveValues::load(kLeaves));
  }
  void SetUp() override {
    if (!table_) GTEST_SKIP() << "no HastyBot leave values at " << kLeaves;
    HastyEquity::init(kLeaves, HastyEquity::default_peg_table("NWL23"));
    tmp_ = scribblez::testing::make_temp_dir("scribblez_action_value_log");
  }
  void TearDown() override {
    if (!tmp_.empty()) std::filesystem::remove_all(tmp_);
  }

  // One game of `dict` in `dir` whose players label every turn, with its
  // .forgone, .belief and .actionvalues; returns the .slog's path. The small
  // lexicon's games are quick but never empty the bag.
  std::string write_labeled_game(const std::string& dir, uint64_t seed) const {
    return write_labeled_game(dir, seed, dict_);
  }
  std::string write_labeled_game(const std::string& dir, uint64_t seed,
                                 const Dictionary& dict) const;

  // The action-value row of game 0's turn `turn` of the .slog at `path`.
  std::vector<float> row(const std::string& path, int turn, bool transpose) const;

  static std::unique_ptr<LeaveValueArrays> table_;
  Dictionary dict_ = scribblez::testing::small_dict();
  std::filesystem::path tmp_;
};

std::unique_ptr<LeaveValueArrays> ActionValueLogTest::table_;

std::string ActionValueLogTest::write_labeled_game(const std::string& dir, uint64_t seed,
                                                   const Dictionary& dict) const {
  const std::string path =
    scribblez::testing::write_one_game(tmp_ / dir, dict, seed, -1, /*label=*/true);
  scribblez::testing::write_stub_beliefs(path, dict, *table_);
  return path;
}

std::vector<float> ActionValueLogTest::row(const std::string& path, int turn,
                                           bool transpose) const {
  const std::vector<char> slog = util::read_file_bytes(path);
  const BeliefSidecar belief(belief_path_of(path), slog.data(), table_->content_hash());
  const ActionValueSidecar labels(action_value_path_of(path), slog.data());
  binlog::BlockDecoder decoder(InputEncodingSpec{&dict_}, binlog::DecodeTask::kActionValue);
  std::vector<float> out(Task::kRowFloats);
  decoder.decode_one(slog.data(), path, 0, uint32_t(turn), {.transpose = transpose},
                     /*post_move=*/false, /*output_row=*/0, out.data(),
                     {.belief = &belief, .action_values = &labels});
  return out;
}

// The move floats of slot `s` of `row`.
std::vector<float> slot(const std::vector<float>& row, int s) {
  const auto* first = row.data() + Task::kPositionFloats + s * MoveEncoder::kFloats;
  return {first, first + MoveEncoder::kFloats};
}

float label(const std::vector<float>& row, int offset) {
  return row[size_t(Task::kInputFloats + offset)];
}

TEST_F(ActionValueLogTest, TheWriterFilesTheLabeledTurnsOfTheBeliefRegion) {
  // Every turn is labeled, but only the region's turns are filed: an NWL23
  // game goes on past the bag's emptying, where no .belief entry is.
  if (!std::filesystem::exists(SCRIBBLEZ_DEFAULT_KWG)) GTEST_SKIP() << "no NWL23 lexicon";
  const Dictionary nwl23 = Dictionary::load_kwg(SCRIBBLEZ_DEFAULT_KWG);
  const std::string path = write_labeled_game("labels", 11, nwl23);
  const std::vector<char> slog = util::read_file_bytes(path);
  const binlog::GameMetadata& meta = game_0(slog);
  ASSERT_LT(int(meta.eligible_end), int(meta.num_turns));
  const ActionValueSidecar labels(action_value_path_of(path), slog.data());
  ASSERT_EQ(labels.turns().size(), size_t(meta.eligible_end - meta.eligible_begin));
  const std::vector<TurnRecord> records = records_through(slog, meta.eligible_end - 1);
  for (size_t i = 0; i < labels.turns().size(); ++i) {
    const ActionValueTurn& t = labels.turns()[i];
    EXPECT_EQ(t.game, 0u);
    EXPECT_EQ(int(t.turn), meta.eligible_begin + int(i));
    EXPECT_EQ(labels.find(0, t.turn), i);
    const std::span<const ActionValueMove> moves = labels.moves(i);
    bool played = false;
    for (const ActionValueMove& m : moves) {
      const float want = m.move.type() == MoveType::PLAY ? float(score_value(m.move)) : 0.5f;
      EXPECT_EQ(m.value, want);
      played = played || m.move == records[t.turn].move;
    }
    EXPECT_TRUE(played) << "turn " << t.turn << "'s labels hold the move it played";
  }
  EXPECT_THROW(labels.find(0, meta.eligible_end), util::Exception);
}

TEST_F(ActionValueLogTest, RefusesASidecarThatIsNotItsSlogs) {
  const std::string path = write_labeled_game("a", 11);
  const std::string other = write_labeled_game("b", 12);
  const std::vector<char> other_slog = util::read_file_bytes(other);
  EXPECT_THROW(ActionValueSidecar(action_value_path_of(path), other_slog.data()), util::Exception);
  const std::filesystem::path sidecar = action_value_path_of(path);
  std::filesystem::resize_file(sidecar, std::filesystem::file_size(sidecar) - 1);
  EXPECT_THROW(ActionValueSidecar(sidecar.string(), util::read_file_bytes(path).data()),
               util::Exception);
}

using Encoder = ValueNetInputEncoder;

TEST_F(ActionValueLogTest, ARowIsThePreMovePositionInBeliefModeWithItsMoves) {
  const std::string path = write_labeled_game("row", 11);
  const std::vector<char> slog = util::read_file_bytes(path);
  const ActionValueSidecar labels(action_value_path_of(path), slog.data());
  const size_t i = labels.turns().size() / 2;  // a turn with tiles on the board
  const int turn = labels.turns()[i].turn;
  const std::vector<ActionValueMove> moves(labels.moves(i).begin(), labels.moves(i).end());
  const std::vector<TurnRecord> records = records_through(slog, turn);
  const TurnRecord rec = records[size_t(turn)];
  Board board;
  for (int k = 0; k < turn; ++k) board.apply(records[size_t(k)].move);
  board.ensure_movegen_caches(dict_);
  CrossCheckChangeFinder natural_changes(board);
  const Board flipped = board.transpose();
  CrossCheckChangeFinder transposed_changes(flipped);
  const int my_score = rec.cumulative_scores[size_t(rec.player)] - rec.score_delta;
  const int opp_score = rec.cumulative_scores[size_t(1 - rec.player)];

  const std::vector<float> natural = row(path, turn, /*transpose=*/false);
  const float* scalars = natural.data() + Encoder::kSpatialFloats;
  EXPECT_EQ(scalars[Encoder::kBeliefMode], 1.0f);
  for (int k = 0; k < TILE_KINDS; ++k)
    EXPECT_EQ(scalars[Encoder::kMyLeave0 + k], float(rec.rack_before.counts().count(Tile::of(k))))
      << k;
  EXPECT_EQ(scalars[Encoder::kScoreDiff], float(my_score - opp_score) / kScoreDiffInputScale);

  ASSERT_LE(moves.size(), size_t(Task::kMoveSlots));
  EXPECT_EQ(label(natural, Task::kCountOffset), float(moves.size()));
  const std::vector<float> transposed = row(path, turn, /*transpose=*/true);
  const LeaveValues& leave_values = HastyEquity::instance().leave_values();
  std::vector<float> want(MoveEncoder::kFloats);
  int changed = 0;
  for (int s = 0; s < Task::kMoveSlots; ++s) {
    if (s >= int(moves.size())) {
      EXPECT_EQ(label(natural, Task::kValidOffset + s), 0.0f) << s;
      continue;
    }
    EXPECT_EQ(label(natural, Task::kValidOffset + s), 1.0f) << s;
    EXPECT_EQ(label(natural, Task::kValueOffset + s), moves[size_t(s)].value) << s;
    const Move& m = moves[size_t(s)].move;
    const CrossCheckChanges changes = natural_changes.find(m);
    changed += changes.size;
    MoveEncoder::encode(m, rec.rack_before, leave_values, changes, want.data());
    EXPECT_EQ(slot(natural, s), want) << s;
    // Transposed, the move and its changes are the transposed board's.
    const Move t = m.transpose();
    MoveEncoder::encode(t, rec.rack_before, leave_values, transposed_changes.find(t), want.data());
    EXPECT_EQ(slot(transposed, s), want) << s;
  }
  EXPECT_GT(changed, 0) << "the moves change cross-checks";
}

TEST_F(ActionValueLogTest, ACrossCheckSlotIsItsSquareAxisAndChunkedMasks) {
  CrossCheckChanges changes;
  changes.changes[0] = {.cell = 37, .axis = 1, .before = kAllLettersMask, .after = 0x2000101u};
  changes.size = 1;
  const Glyph played = Glyph::of(Tile::of(0));
  const Move m = Move::play(true, 7, 1u << 7, 2, &played, 1);
  std::vector<float> out(MoveEncoder::kFloats);
  MoveEncoder::encode(m, Rack::from_string("A"), HastyEquity::instance().leave_values(), changes,
                      out.data());
  const float* first = out.data() + MoveEncoder::kCrossCheck0;
  EXPECT_EQ(first[MoveEncoder::kSlotCell], 37.0f);
  EXPECT_EQ(first[MoveEncoder::kSlotAxis], 1.0f);
  for (int k = 0; k < MoveEncoder::kMaskChunks; ++k)
    EXPECT_EQ(first[MoveEncoder::kSlotBefore0 + k], k < 2 ? 511.0f : 255.0f) << k;
  // Bits 0, 8 and 25: chunk 0 holds bits 0 and 8, chunk 2 bit 25 as its bit 7.
  EXPECT_EQ(first[MoveEncoder::kSlotAfter0 + 0], 257.0f);
  EXPECT_EQ(first[MoveEncoder::kSlotAfter0 + 1], 0.0f);
  EXPECT_EQ(first[MoveEncoder::kSlotAfter0 + 2], 128.0f);
  for (int s = 1; s < MoveEncoder::kCrossCheckSlots; ++s) {
    const float* slot = first + s * MoveEncoder::kCrossCheckSlotFloats;
    EXPECT_EQ(slot[MoveEncoder::kSlotCell], -1.0f) << s;
    for (int k = 1; k < MoveEncoder::kCrossCheckSlotFloats; ++k) EXPECT_EQ(slot[k], 0.0f) << s;
  }
}

// A turn's moves beyond the slots: every move among the best half of the
// slots' worth by value is kept, and the rest are a sample of the others.
TEST_F(ActionValueLogTest, AnOverflowingTurnKeepsTheBestHalfOfItsSlots) {
  constexpr int kMoves = 3 * Task::kMoveSlots;
  std::vector<ActionValueMove> moves;
  std::mt19937 rng(3);
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  for (int i = 0; i < kMoves; ++i) {
    const Glyph played = Glyph::of(Tile::of(i % 26));
    moves.push_back(
      {Move::play(true, 7, uint16_t(1u << (i % 15)), uint16_t(i % 50), &played, 1), u(rng)});
  }
  std::vector<float> values;
  for (const ActionValueMove& m : moves) values.push_back(m.value);
  std::ranges::sort(values, std::greater{});
  const float cut = values[Task::kMoveSlots / 2 - 1];

  const Rack rack = Rack::from_string("AEIRST?");
  Board board;
  board.ensure_movegen_caches(dict_);
  std::vector<float> out(Task::kRowFloats);
  Task::encode_moves(moves, rack, board, /*transpose=*/false, /*seed=*/9, out.data());
  EXPECT_EQ(label(out, Task::kCountOffset), float(kMoves));
  int top = 0;
  for (int s = 0; s < Task::kMoveSlots; ++s) {
    ASSERT_EQ(label(out, Task::kValidOffset + s), 1.0f);
    top += label(out, Task::kValueOffset + s) >= cut ? 1 : 0;
  }
  EXPECT_EQ(top, Task::kMoveSlots / 2);
  std::vector<float> other(Task::kRowFloats);
  Task::encode_moves(moves, rack, board, false, /*seed=*/10, other.data());
  EXPECT_NE(out, other) << "the sample beyond the best half is the seed's";
}

TEST_F(ActionValueLogTest, TheDataLoaderServesTheLabeledTurnsOnly) {
  const std::string a = write_labeled_game("loader/a", 11);
  const std::string b = write_labeled_game("loader/b", 12);
  // A .slog without labels, or a .belief: none of its turns is a row.
  const std::string plain = scribblez::testing::write_one_game(tmp_ / "loader/plain", dict_, 13);
  binlog::DataLoader::Params params;
  params.spec = InputEncodingSpec{&dict_};
  params.task = binlog::DecodeTask::kActionValue;
  params.read_beliefs = true;
  params.num_worker_threads = 2;
  params.num_prefetch_threads = 1;
  binlog::DataLoader loader(params);
  std::multiset<std::vector<float>> want;
  for (const std::string& path : {a, b}) {
    loader.add_file(path, 1, int64_t(std::filesystem::file_size(path)));
    const std::vector<char> slog = util::read_file_bytes(path);
    const ActionValueSidecar labels(action_value_path_of(path), slog.data());
    for (const ActionValueTurn& t : labels.turns()) want.insert(row(path, t.turn, false));
  }
  loader.add_file(plain, 1, int64_t(std::filesystem::file_size(plain)));
  const int rows = int(want.size());
  ASSERT_EQ(loader.num_positions(), rows);
  ASSERT_EQ(loader.row_size_floats(), Task::kRowFloats);

  ASSERT_EQ(loader.epoch_start({.batch_size = rows, .apply_symmetry = false}), 1);
  std::vector<float> batch(size_t(rows) * Task::kRowFloats);
  ASSERT_EQ(loader.load_batch(batch.data()), rows);
  std::multiset<std::vector<float>> got;
  for (int i = 0; i < rows; ++i)
    got.insert({batch.begin() + i * Task::kRowFloats, batch.begin() + (i + 1) * Task::kRowFloats});
  EXPECT_EQ(got, want);

  binlog::DataLoader::Params unbelieving = params;
  unbelieving.read_beliefs = false;
  EXPECT_THROW(binlog::DataLoader{unbelieving}, util::Exception);
}

}  // namespace
