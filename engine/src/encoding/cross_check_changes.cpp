#include "encoding/cross_check_changes.h"

#include "util/exception.h"

#include <algorithm>
#include <utility>

namespace scribblez {

CrossCheckChangeFinder::CrossCheckChangeFinder(const Board& board) : board_(board) {}

CrossCheckChanges CrossCheckChangeFinder::find(const Move& move) {
  CrossCheckChanges out;
  if (move.type() != MoveType::PLAY) return out;
  board_.apply(move, &undo_);
  if (!undo_.prev_caches_valid)
    throw util::Exception("CrossCheckChangeFinder: no cached cross-checks");
  // An entry written twice keeps its first record's mask: the one before the
  // move.
  seen_.reset();
  for (const BoardUndo::CrossRec& rec : undo_.crosses) {
    const size_t key = size_t(rec.transposed) * BOARD_SIZE * BOARD_SIZE + rec.idx;
    if (seen_.test(key)) continue;
    seen_.set(key);
    record(rec.transposed, rec.idx, rec.old.mask, out);
  }
  board_.unapply(undo_);
  std::sort(out.changes.begin(), out.changes.begin() + out.size,
            [](const CrossCheckChange& a, const CrossCheckChange& b) {
              return std::pair(a.axis, a.cell) < std::pair(b.axis, b.cell);
            });
  return out;
}

void CrossCheckChangeFinder::record(int view, int idx, uint32_t before,
                                    CrossCheckChanges& out) const {
  // View 1 indexes its entries by (column, row), as CrossCheckMasks::of reads
  // them.
  const int cell = view == 0 ? idx : (idx % BOARD_SIZE) * BOARD_SIZE + idx / BOARD_SIZE;
  if (!board_.at(cell / BOARD_SIZE, cell % BOARD_SIZE).is_empty()) return;
  const uint32_t after = board_.cross_checks(view == 1)[size_t(idx)].mask;
  if (after == before) return;
  if (out.size == CrossCheckChanges::kMax)
    throw util::Exception("a move changed more than {} cross-checks", CrossCheckChanges::kMax);
  out.changes[size_t(out.size++)] = {cell, view, before, after};
}

}  // namespace scribblez
