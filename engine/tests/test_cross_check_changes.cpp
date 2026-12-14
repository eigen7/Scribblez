// CrossCheckChangeFinder (encoding/cross_check_changes.h), at every position
// of a recorded NWL23 game (tests/data/egotize-lane.gcg) for a sample of the
// mover's legal plays: a play's changes are exactly the squares, empty after
// it, whose cross-check masks differ between the boards before and after it,
// each built from scratch; there are at most 2K + 2 of them for K tiles; on
// the transposed board they are the same squares mirrored with their axes
// swapped; and an exchange changes nothing. Skips without the NWL23 lexicon.

#include "agent/agent.h"
#include "data/gcg_reader.h"
#include "encoding/board_planes.h"
#include "encoding/cross_check_changes.h"
#include "game/board.h"
#include "game/tile_counts.h"
#include "lexicon/dictionary.h"
#include "util/io.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

using namespace scribblez;

namespace {

constexpr int kCells = BOARD_SIZE * BOARD_SIZE;
constexpr int kPlayStride = 4;  // checks every 4th legal play

// `board`'s tiles on a fresh board, its caches built from scratch.
Board rebuilt(const Board& board, const Dictionary& dict) {
  Board out;
  for (int r = 0; r < BOARD_SIZE; ++r)
    for (int c = 0; c < BOARD_SIZE; ++c)
      if (!board.at(r, c).is_empty()) out.set(r, c, board.at(r, c));
  out.ensure_movegen_caches(dict);
  return out;
}

// The changes `m` makes at `before`, by comparing whole boards' masks.
std::vector<CrossCheckChange> reference(const Board& before, const Move& m,
                                        const Dictionary& dict) {
  Board placed = before;
  placed.apply(m);
  const Board after = rebuilt(placed, dict);
  const CrossCheckMasks a = CrossCheckMasks::of(rebuilt(before, dict));
  const CrossCheckMasks b = CrossCheckMasks::of(after);
  std::vector<CrossCheckChange> out;
  for (int axis = 0; axis < 2; ++axis) {
    for (int cell = 0; cell < kCells; ++cell) {
      if (!after.at(cell / BOARD_SIZE, cell % BOARD_SIZE).is_empty()) continue;
      const uint32_t x = axis == 0 ? a.horizontal[size_t(cell)] : a.vertical[size_t(cell)];
      const uint32_t y = axis == 0 ? b.horizontal[size_t(cell)] : b.vertical[size_t(cell)];
      if (x != y) out.push_back({cell, axis, x, y});
    }
  }
  return out;
}

std::vector<CrossCheckChange> as_vector(const CrossCheckChanges& c) {
  return {c.changes.begin(), c.changes.begin() + c.size};
}

// `changes` on the transposed board: each square mirrored, its axis swapped.
std::vector<CrossCheckChange> mirrored(std::vector<CrossCheckChange> changes) {
  for (CrossCheckChange& c : changes) {
    c.cell = (c.cell % BOARD_SIZE) * BOARD_SIZE + c.cell / BOARD_SIZE;
    c.axis = 1 - c.axis;
  }
  std::ranges::sort(changes, {},
                    [](const CrossCheckChange& c) { return std::pair(c.axis, c.cell); });
  return changes;
}

TEST(CrossCheckChanges, AreTheMasksThatDifferAfterAPlay) {
  if (!std::filesystem::exists(SCRIBBLEZ_DEFAULT_KWG)) GTEST_SKIP() << "no NWL23 lexicon";
  const Dictionary dict = Dictionary::load_kwg(SCRIBBLEZ_DEFAULT_KWG);
  ParsedGcgGame game;
  std::string error;
  ASSERT_TRUE(read_gcg_text(
    util::read_file(std::string(SCRIBBLEZ_TEST_DATA_DIR) + "/egotize-lane.gcg"), &game, &error))
    << error;
  int checked = 0;
  for (size_t t = 0; t < game.turns.size(); ++t) {
    const Board& board = game.snapshots[t].board;
    board.ensure_movegen_caches(dict);
    const Rack& rack = game.turns[t].record.rack_before;
    const Rack none;
    const std::vector<Move> plays =
      generate_legal_plays({board, dict, rack, none, 0, 0, game.turns[t].record.bag_size_before});
    CrossCheckChangeFinder natural(board);
    const Board flipped = board.transpose();
    CrossCheckChangeFinder transposed(flipped);
    for (size_t i = 0; i < plays.size(); i += kPlayStride) {
      const Move& m = plays[i];
      const std::vector<CrossCheckChange> got = as_vector(natural.find(m));
      ASSERT_EQ(got, reference(board, m, dict)) << "turn " << t << " play " << i;
      EXPECT_LE(int(got.size()), 2 * m.num_glyphs() + 2);
      EXPECT_EQ(as_vector(transposed.find(m.transpose())), mirrored(got));
      ++checked;
    }
    EXPECT_EQ(natural.find(Move::exchange(rack.counts())).size, 0);
  }
  EXPECT_GT(checked, 1000);
}

}  // namespace
