// The action-value network's labels and rows: the .actionvalues sidecar
// (data/action_value_log.h) round-trips and refuses another .slog's; the
// labels (training/action_value_labels.h) value every legal move of a few
// turns a game under the turn's .belief, by a stub value network; and an
// action-value row (training/action_value_task.h), decoded one at a time or
// through the DataLoader, is the turn's pre-move position in belief mode with
// its labeled moves, transposed with the row, and keeps the best half of its
// slots when the moves overflow them. Reads HastyBot's NWL23 leave values and
// skips without the Macondo checkout.

#include "agent/agent.h"
#include "belief_slog_fixture.h"
#include "data/action_value_log.h"
#include "data/belief_log.h"
#include "data/binary_log.h"
#include "data/block_decoder.h"
#include "data/data_loader.h"
#include "data/forgone_play_log.h"
#include "encoding/action_value_move_encoder.h"
#include "encoding/value_net_input_encoder.h"
#include "lexicon/hasty_equity.h"
#include "lexicon/leave_value_arrays.h"
#include "lexicon/leave_values.h"
#include "temp_dir.h"
#include "training/action_value_labels.h"
#include "training/action_value_task.h"
#include "util/exception.h"
#include "util/io.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace scribblez;
using Task = ActionValueTrainTask;
using MoveEncoder = ActionValueMoveEncoder;

namespace {

const std::string kLeaves = HastyEquity::default_leaves_path("NWL23");
const nn::ModelIdentity kModel{"fedcba9876543210", "stub-value", 3, 3};

// A stand-in value network: the win probability of the mover's lead after the
// move, so better-scoring moves value higher.
class LeadValues : public LeafValues {
 public:
  std::vector<Wld> predict_wld(std::span<const CpuLeaf* const> leaves) override;
};

std::vector<Wld> LeadValues::predict_wld(std::span<const CpuLeaf* const> leaves) {
  std::vector<Wld> out;
  for (const CpuLeaf* leaf : leaves) {
    const float p = 1.0f / (1.0f + std::exp(-float(leaf->scores[0] - leaf->scores[1]) / 50.0f));
    out.push_back({p, 0.0f, 1.0f - p});
  }
  return out;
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

  // One game in `dir` with its .forgone, .belief and .actionvalues; returns
  // the .slog's path.
  std::string write_labeled_game(const std::string& dir, uint64_t seed, int turns_per_game) const;

  // The action-value row of game 0's turn `turn` of the .slog at `path`.
  std::vector<float> row(const std::string& path, int turn, bool transpose) const;

  static std::unique_ptr<LeaveValueArrays> table_;
  Dictionary dict_ = scribblez::testing::small_dict();
  std::filesystem::path tmp_;
};

std::unique_ptr<LeaveValueArrays> ActionValueLogTest::table_;

std::string ActionValueLogTest::write_labeled_game(const std::string& dir, uint64_t seed,
                                                   int turns_per_game) const {
  const std::string path = scribblez::testing::write_one_game(tmp_ / dir, dict_, seed);
  scribblez::testing::write_stub_beliefs(path, dict_, *table_);
  const std::vector<char> slog = util::read_file_bytes(path);
  const BeliefSidecar belief(belief_path_of(path), slog.data(), table_->content_hash());
  LeadValues values;
  write_action_value_labels(slog, path, belief, dict_, values, kModel,
                            {.turns_per_game = turns_per_game, .seed = 5},
                            action_value_path_of(path));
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

TEST_F(ActionValueLogTest, TheLabelsValueEveryLegalMoveOfTheDrawnTurns) {
  const std::string path = write_labeled_game("labels", 11, /*turns_per_game=*/3);
  const std::vector<char> slog = util::read_file_bytes(path);
  const ActionValueSidecar labels(action_value_path_of(path), slog.data());
  EXPECT_EQ(labels.identity().tag, "stub-value");
  EXPECT_EQ(labels.identity().generation, 3);
  ASSERT_EQ(labels.turns().size(), 3u);

  const BeliefSidecar belief(belief_path_of(path), slog.data(), table_->content_hash());
  binlog::BlockDecoder decoder(InputEncodingSpec{&dict_}, binlog::DecodeTask::kActionValue);
  int previous = -1;
  for (size_t i = 0; i < labels.turns().size(); ++i) {
    const ActionValueTurn& t = labels.turns()[i];
    EXPECT_GT(int(t.turn), previous);
    previous = t.turn;
    EXPECT_EQ(labels.find(t.game, t.turn), i);
    const binlog::ReplayedTurn r =
      decoder.replay_turn(slog.data(), path, t.game, t.turn, belief, dict_);
    static const Rack kHidden;
    const MoveRequest req{*r.board, dict_, *r.rack, kHidden, r.my_score, r.opp_score, r.bag};
    const size_t legal = generate_legal_plays(req).size() + generate_legal_exchanges(req).size();
    ASSERT_EQ(labels.moves(i).size(), legal);
    // The stub's value rises with the move's score.
    for (const ActionValueMove& m : labels.moves(i)) {
      const float lead = float(r.my_score + int(m.move.score()) - r.opp_score);
      EXPECT_NEAR(m.value, 1.0f / (1.0f + std::exp(-lead / 50.0f)), 1e-6f);
    }
  }
  EXPECT_THROW(labels.find(5, 0), util::Exception);
}

TEST_F(ActionValueLogTest, RefusesASidecarThatIsNotItsSlogs) {
  const std::string path = write_labeled_game("a", 11, 2);
  const std::string other = write_labeled_game("b", 12, 2);
  const std::vector<char> other_slog = util::read_file_bytes(other);
  EXPECT_THROW(ActionValueSidecar(action_value_path_of(path), other_slog.data()), util::Exception);
  const std::filesystem::path sidecar = action_value_path_of(path);
  std::filesystem::resize_file(sidecar, std::filesystem::file_size(sidecar) - 1);
  EXPECT_THROW(ActionValueSidecar(sidecar.string(), util::read_file_bytes(path).data()),
               util::Exception);
}

using Encoder = ValueNetInputEncoder;

TEST_F(ActionValueLogTest, ARowIsThePreMovePositionInBeliefModeWithItsMoves) {
  const std::string path = write_labeled_game("row", 11, 2);
  const std::vector<char> slog = util::read_file_bytes(path);
  const ActionValueSidecar labels(action_value_path_of(path), slog.data());
  const BeliefSidecar belief(belief_path_of(path), slog.data(), table_->content_hash());
  binlog::BlockDecoder decoder(InputEncodingSpec{&dict_}, binlog::DecodeTask::kActionValue);
  const ActionValueTurn t = labels.turns()[0];
  const std::vector<ActionValueMove> moves(labels.moves(0).begin(), labels.moves(0).end());
  const binlog::ReplayedTurn r = decoder.replay_turn(slog.data(), path, 0, t.turn, belief, dict_);
  const Rack rack = *r.rack;

  const std::vector<float> natural = row(path, t.turn, /*transpose=*/false);
  const float* scalars = natural.data() + Encoder::kSpatialFloats;
  EXPECT_EQ(scalars[Encoder::kBeliefMode], 1.0f);
  for (int k = 0; k < TILE_KINDS; ++k)
    EXPECT_EQ(scalars[Encoder::kMyLeave0 + k], float(rack.counts().count(Tile::of(k)))) << k;
  EXPECT_EQ(scalars[Encoder::kScoreDiff], float(r.my_score - r.opp_score) / kScoreDiffInputScale);

  ASSERT_LE(moves.size(), size_t(Task::kMoveSlots));
  EXPECT_EQ(label(natural, Task::kLegalOffset), float(moves.size()));
  const std::vector<float> transposed = row(path, t.turn, /*transpose=*/true);
  std::vector<float> want(MoveEncoder::kFloats);
  for (int s = 0; s < Task::kMoveSlots; ++s) {
    if (s >= int(moves.size())) {
      EXPECT_EQ(label(natural, Task::kValidOffset + s), 0.0f) << s;
      continue;
    }
    EXPECT_EQ(label(natural, Task::kValidOffset + s), 1.0f) << s;
    EXPECT_EQ(label(natural, Task::kValueOffset + s), moves[size_t(s)].value) << s;
    MoveEncoder::encode(moves[size_t(s)].move, rack, HastyEquity::instance().leave_values(),
                        want.data());
    EXPECT_EQ(slot(natural, s), want) << s;
    // Transposed, each square (r, c) is (c, r); the rest is the same.
    const std::vector<float> flipped = slot(transposed, s);
    for (int k = 0; k < MoveEncoder::kFloats; ++k) {
      const float w = want[size_t(k)];
      if (k >= MoveEncoder::kSquare0 && k < MoveEncoder::kSquare0 + RACK_SIZE && w >= 0) {
        const int cell = int(w);
        EXPECT_EQ(flipped[size_t(k)], float((cell % kBoardSide) * kBoardSide + cell / kBoardSide));
      } else {
        EXPECT_EQ(flipped[size_t(k)], w) << s << " " << k;
      }
    }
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
  std::vector<float> out(Task::kRowFloats);
  Task::encode_moves(moves, rack, /*transpose=*/false, /*seed=*/9, out.data());
  EXPECT_EQ(label(out, Task::kLegalOffset), float(kMoves));
  int top = 0;
  for (int s = 0; s < Task::kMoveSlots; ++s) {
    ASSERT_EQ(label(out, Task::kValidOffset + s), 1.0f);
    top += label(out, Task::kValueOffset + s) >= cut ? 1 : 0;
  }
  EXPECT_EQ(top, Task::kMoveSlots / 2);
  std::vector<float> other(Task::kRowFloats);
  Task::encode_moves(moves, rack, false, /*seed=*/10, other.data());
  EXPECT_NE(out, other) << "the sample beyond the best half is the seed's";
}

TEST_F(ActionValueLogTest, TheDataLoaderServesTheLabeledTurns) {
  const std::string a = write_labeled_game("loader/a", 11, 2);
  const std::string b = write_labeled_game("loader/b", 12, 3);
  binlog::DataLoader::Params params;
  params.spec = InputEncodingSpec{&dict_};
  params.task = binlog::DecodeTask::kActionValue;
  params.read_beliefs = true;
  params.num_worker_threads = 2;
  params.num_prefetch_threads = 1;
  binlog::DataLoader loader(params);
  for (const std::string& path : {a, b})
    loader.add_file(path, 1, int64_t(std::filesystem::file_size(path)));
  ASSERT_EQ(loader.num_positions(), 5);
  ASSERT_EQ(loader.row_size_floats(), Task::kRowFloats);

  std::multiset<std::vector<float>> want;
  for (const std::string& path : {a, b}) {
    const std::vector<char> slog = util::read_file_bytes(path);
    const ActionValueSidecar labels(action_value_path_of(path), slog.data());
    for (const ActionValueTurn& t : labels.turns()) want.insert(row(path, t.turn, false));
  }
  ASSERT_EQ(loader.epoch_start({.batch_size = 8, .apply_symmetry = false}), 0);
  std::vector<float> batch(size_t(8) * Task::kRowFloats);
  ASSERT_EQ(loader.load_batch(batch.data()), 5);
  std::multiset<std::vector<float>> got;
  for (int i = 0; i < 5; ++i)
    got.insert({batch.begin() + i * Task::kRowFloats, batch.begin() + (i + 1) * Task::kRowFloats});
  EXPECT_EQ(got, want);

  binlog::DataLoader::Params unbelieving = params;
  unbelieving.read_beliefs = false;
  EXPECT_THROW(binlog::DataLoader{unbelieving}, util::Exception);
}

}  // namespace
