#include "lexicon/hasty_equity.h"

#include "game/glyph.h"
#include "util/exception.h"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace scribblez {

namespace {

constexpr char kStrategyRoot[] = "/workspace/mount/macondo/data/strategy";

// Squares on the center line whose perpendicular neighbors are DLS (rows and
// columns 6 and 8 have DLS at 2, 6, 8, 12), so a vowel there sets up the
// opponent's parallel play across a DLS. The same for either direction.
bool is_penalised_position(int pos) { return pos == 2 || pos == 6 || pos == 8 || pos == 12; }

// Maven's and Macondo's opening heuristic: kVowelPenalty per vowel an opening
// play puts on one of those squares.
double opening_adjustment(const Move& move, const Board& board) {
  if (!board.empty_board()) return 0.0;
  if (move.type() != MoveType::PLAY) return 0.0;

  static constexpr double kVowelPenalty = -0.7;
  double penalty = 0.0;
  uint16_t mask = move.square_mask();
  int gi = 0;
  for (int pos = 0; mask; ++pos, mask >>= 1) {
    if ((mask & 1u) == 0) continue;
    Glyph g = move.glyph(gi++);
    if (is_penalised_position(pos) && g.is_vowel()) penalty += kVowelPenalty;
  }
  return penalty;
}

// The tiles a move takes from the rack onto the board. An exchange's glyphs go
// back to the bag, which it leaves as it was, so it places none.
int tiles_placed(const Move& move) { return move.type() == MoveType::PLAY ? move.num_glyphs() : 0; }

// With the bag empty: going out collects twice the opponent's rack's face
// value; otherwise the mover pays twice its own leave's, plus 10.
double endgame_adjustment(int leave_point_value, bool leave_empty, const Rack& opp_rack,
                          int bag_size) {
  if (bag_size > 0) return 0.0;
  if (!leave_empty) return -2.0 * leave_point_value - 10.0;
  return 2.0 * opp_rack.point_value();
}

// MAGPIE's fitted pre-endgame tables (MAGPIE-DATA data-20260925,
// strategy/<lexicon>_pegadjust.csv), laid out as peg_table_ is: index 0 is
// never reached. MAGPIE fit each to the outcomes of static self-play with
// endgames solved 2 plies deep (its pegfit command, PR #930); on CSW24 its
// table gained 1.29 win% over none, and 0.34 over Quackle's.
const std::map<std::string, std::vector<double>>& fitted_peg_tables() {
  static const std::map<std::string, std::vector<double>> tables = {
    {"NWL23", {0, 11.54, 7.26, 2.11, -1.43, -3.86, -5.46, -3.67, 12.69, 12.12, 8.52, 3.88, 0.48}},
    {"NWL20", {0, 8.50, 5.40, 0.03, -3.49, -5.32, -6.66, -4.68, 11.61, 11.28, 8.11, 3.47, 0.17}},
    {"CSW24", {0, 9.35, 5.69, 0.23, -3.42, -5.83, -7.77, -6.08, 13.52, 13.21, 10.23, 4.82, 0.91}},
  };
  return tables;
}

}  // namespace

HastyEquity& HastyEquity::instance() {
  static HastyEquity inst;
  return inst;
}

void HastyEquity::init(const std::string& klv2_path, std::vector<double> peg_table) {
  // Load before assigning, so a throw leaves the singleton as it was.
  LeaveValues leave_values = LeaveValues::load(klv2_path);
  auto& inst = instance();
  inst.leave_values_ = std::move(leave_values);
  inst.peg_table_ = std::move(peg_table);
  inst.ready_ = true;
}

void HastyEquity::ensure_initialized(const std::string& lexicon) {
  if (instance().ready_) return;
  init(default_leaves_path(lexicon), default_peg_table(lexicon));
}

std::string HastyEquity::default_leaves_path(const std::string& lexicon) {
  return std::string(kStrategyRoot) + "/" + lexicon + "/leaves.klv2";
}

std::vector<double> HastyEquity::default_peg_table(const std::string& lexicon) {
  const auto& tables = fitted_peg_tables();
  const auto it = tables.find(lexicon);
  return it == tables.end() ? std::vector<double>{} : it->second;
}

const LeaveValues& HastyEquity::leave_values() const {
  if (!ready_) throw util::Exception("HastyEquity::init() was not called");
  return leave_values_;
}

double HastyEquity::equity(const Move& move, const Board& board, int bag_size, const Rack& opp_rack,
                           const Rack& my_rack) const {
  if (!ready_) throw util::Exception("HastyEquity::init() was not called");

  // One move at a time isn't hot, so skip building a TurnLeaves.
  Rack leave = my_rack;
  for (int i = 0; i < move.num_glyphs(); ++i) leave.remove(move.glyph(i).rack_tile());

  double lv = (bag_size > 0) ? double(leave_values_.lookup(leave)) : 0.0;
  double eg = endgame_adjustment(leave.point_value(), leave.empty(), opp_rack, bag_size);
  return double(move.score()) + lv + opening_adjustment(move, board) +
         peg_for_tiles(tiles_placed(move), bag_size) + eg;
}

TurnLeaves HastyEquity::turn_leaves(const Rack& my_rack) const {
  // Guarded like equity(): an unloaded table would silently value every leave
  // at 0, which is a different bot.
  if (!ready_) throw util::Exception("HastyEquity::init() was not called");
  return TurnLeaves(my_rack, leave_values_);
}

double HastyEquity::equity(const Move& move, const Board& board, int bag_size, const Rack& opp_rack,
                           TurnLeaves& leaves) const {
  const uint8_t mask = leaves.mask_for(move);
  const double lv = (bag_size > 0) ? leaves.value(mask) : 0.0;
  const double eg = endgame_adjustment(leaves.point_value(mask), mask == 0, opp_rack, bag_size);
  return double(move.score()) + lv + opening_adjustment(move, board) +
         peg_for_tiles(tiles_placed(move), bag_size) + eg;
}

namespace {

// Enumerates sub-leaves by choosing how many of each distinct tile to keep,
// recording the best value per leave size in `best`.
void enum_sub_leaves(const std::vector<std::pair<Tile, int>>& types, size_t i, Rack& leave,
                     int kept, const LeaveValues& lv, std::array<double, RACK_SIZE + 1>& best) {
  if (i == types.size()) {
    best[kept] = std::max(best[kept], double(lv.lookup(leave)));
    return;
  }
  const Tile t = types[i].first;
  const int cnt = types[i].second;
  for (int k = 0; k <= cnt; ++k) {
    enum_sub_leaves(types, i + 1, leave, kept + k, lv, best);
    if (k < cnt) leave.add(t);
  }
  for (int k = 0; k < cnt; ++k) leave.remove(t);
}

}  // namespace

void HastyEquity::best_leaves_by_size(const Rack& my_rack,
                                      std::array<double, RACK_SIZE + 1>& out) const {
  if (!ready_) throw util::Exception("HastyEquity::init() was not called");
  out.fill(-1e18);
  std::vector<std::pair<Tile, int>> types;
  for (Tile L = Tile::of(0); L < 26; ++L) {
    const int c = my_rack.count(L);
    if (c > 0) types.emplace_back(L, c);
  }
  const int b = my_rack.blanks();
  if (b > 0) types.emplace_back(BLANK, b);
  Rack leave;
  enum_sub_leaves(types, 0, leave, 0, leave_values_, out);
}

double HastyEquity::peg_for_tiles(int tiles_played, int bag_size) const {
  if (bag_size <= 0 || tiles_played <= 0) return 0.0;
  const int bag_after = bag_size - tiles_played + 7;
  if (bag_after < 0 || size_t(bag_after) >= peg_table_.size()) return 0.0;
  return peg_table_[size_t(bag_after)];
}

std::vector<double> HastyEquity::equities(const std::vector<Move>& moves, const Board& board,
                                          int bag_size, const Rack& opp_rack,
                                          const Rack& my_rack) const {
  if (!ready_) throw util::Exception("HastyEquity::init() was not called");

  std::vector<double> out(moves.size(), 0.0);
  if (moves.empty()) return out;

  TurnLeaves leaves = turn_leaves(my_rack);
  for (int i = 0; i < int(moves.size()); ++i) {
    out[i] = equity(moves[i], board, bag_size, opp_rack, leaves);
  }
  return out;
}

}  // namespace scribblez
