// crosscheck_gap_tool: the inputs of the cross-check gap check
// (docs/plans/deep_bot_action_values.md, "The cross-check gap"). At sampled
// turns of the rack inference rows' region, it writes the value network's
// row, in belief mode, of the position after each move a prefilter test
// values (every legal move but the plays blank_rule_kept leaves out), and the
// cross-check planes of the position before the moves. The check
// (py/scripts/action_value/crosscheck_gap.py) values each row as written and
// with the pre-move planes in place of its own, which is all the action-value
// network knows of them.
//
//   crosscheck_gap_tool --slog-file a.slog --slog-file b.slog --turns 200 --out dir/
//
// Each .slog's .belief sidecar must be in place. One turn is sampled per game,
// in file order, until --turns are found. A sampled turn begins with tiles in
// the bag, a rack with at most one blank and a belief the rack inference model
// has. Writes to --out:
//
//   rows_spatial.u8   uint8 (rows, 83, 225): every spatial plane is 0 or 1
//   rows_scalar.f32   float32 (rows, 126)
//   rows_meta.i32     int32 (rows, 5): the turn's index among the sampled
//                     turns, the move's rank by static equity among all legal
//                     moves (0 is the best), its score, its tiles placed (0 for an
//                     exchange), and 1000 × its static equity, rounded
//   premove.u8        uint8 (turns, 52, 225): each turn's cross-check planes
//                     before its moves
//   meta.json         the counts and the inputs

#include "agent/agent.h"
#include "agent/deep_bot.h"
#include "data/belief_log.h"
#include "data/binary_log.h"
#include "data/slog_sampling.h"
#include "encoding/board_planes.h"
#include "encoding/value_net_input_encoder.h"
#include "game/board.h"
#include "lexicon/dictionary.h"
#include "lexicon/hasty_equity.h"
#include "lexicon/leave_value_arrays.h"
#include "lexicon/lexicon.h"
#include "sim/hasty_rollout_task.h"
#include "sim/sim_runner.h"
#include "util/exception.h"
#include "util/misc.h"

#include <boost/json.hpp>
#include <boost/program_options.hpp>

#include <array>
#include <climits>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace scribblez;
namespace fs = std::filesystem;

constexpr int kMetaInts = 5;
constexpr int kCrossCheckPlane0 = BoardPlanes::kPlanes;
constexpr int kCrossCheckFloats = kCrossCheckPlanes * kBoardCells;

struct Options {
  std::vector<std::string> slog_files;
  std::string out;
  int turns = 200;
  uint64_t seed = 1;
};

// A turn to write: its position before the move, and the mover's belief.
struct SampledTurn {
  Board board;
  Rack rack;
  std::array<int, 2> scores;  // the mover's, then the opponent's
  int bag_size = 0;
  LeaveBelief belief;
};

// The output files, appended turn by turn.
struct Outputs {
  explicit Outputs(const fs::path& dir);

  std::ofstream spatial, scalar, meta, premove;
  int64_t rows = 0;
  int turns = 0;
};

Outputs::Outputs(const fs::path& dir)
    : spatial(dir / "rows_spatial.u8", std::ios::binary),
      scalar(dir / "rows_scalar.f32", std::ios::binary),
      meta(dir / "rows_meta.i32", std::ios::binary),
      premove(dir / "premove.u8", std::ios::binary) {}

// Whether the turn of record `r` and belief entry `entry` can be sampled.
bool samplable(const TurnRecord& r, const BeliefEntry& entry) {
  return r.bag_size_before > 0 && r.rack_before.blanks() < 2 &&
         LeaveRowCause(entry.cause) == LeaveRowCause::kValid;
}

// The position before game `g`'s turn `turn`, its records `records` filled
// in through that turn.
SampledTurn position_before(const GameLog& g, const std::vector<TurnRecord>& records, int turn,
                            const BeliefEntry& entry) {
  SampledTurn t;
  for (int i = 0; i < turn; ++i) t.board.apply(records[size_t(i)].move);
  const TurnRecord& r = records[size_t(turn)];
  const std::array<int, 2> scores =
    turn == 0 ? g.initial_scores : records[size_t(turn) - 1].cumulative_scores;
  t.rack = r.rack_before;
  t.scores = {scores[size_t(r.player)], scores[size_t(1 - r.player)]};
  t.bag_size = r.bag_size_before;
  t.belief = LeaveBelief::unpack(entry);
  return t;
}

// Game `g` of `slog`: one turn drawn from its samplable ones by `rng`, if any.
std::optional<SampledTurn> sample_game(const char* slog, uint32_t g, const BeliefSidecar& beliefs,
                                       std::mt19937_64& rng) {
  std::vector<TurnRecord> scratch;
  const GameLog game = binlog::make_game_view(slog, g, scratch, nullptr);
  const std::span<const BeliefEntry> entries = beliefs.game(g);
  const auto* meta =
    reinterpret_cast<const binlog::GameMetadata*>(slog + sizeof(binlog::FileHeader));
  const int begin = meta[g].eligible_begin;
  binlog::complete_turn_records(game, begin + int(entries.size()), scratch);
  std::vector<int> turns;
  for (size_t k = 0; k < entries.size(); ++k)
    if (samplable(scratch[size_t(begin) + k], entries[k])) turns.push_back(begin + int(k));
  if (turns.empty()) return std::nullopt;
  const int turn = turns[std::uniform_int_distribution<size_t>(0, turns.size() - 1)(rng)];
  return position_before(game, scratch, turn, entries[size_t(turn - begin)]);
}

int tiles_placed(const Move& m) { return m.type() == MoveType::PLAY ? m.num_glyphs() : 0; }

template <typename T>
void write_all(std::ofstream& out, const std::vector<T>& v) {
  out.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(T)));
}

// The value network's row of `in`, its spatial planes as bytes.
void encode(const ValueNetInput& in, const Dictionary& dict, std::vector<uint8_t>& spatial,
            std::vector<float>& scalar) {
  std::vector<float> row(ValueNetInputEncoder::kInputFloats);
  ValueNetInputEncoder::encode(in, dict, HastyEquity::instance().leave_values(), row.data());
  spatial.resize(ValueNetInputEncoder::kSpatialFloats);
  for (size_t i = 0; i < spatial.size(); ++i) {
    if (row[i] != 0.0f && row[i] != 1.0f) throw util::Exception("a spatial float is not 0 or 1");
    spatial[i] = uint8_t(row[i]);
  }
  scalar.assign(row.begin() + ValueNetInputEncoder::kSpatialFloats, row.end());
}

// Writes turn `t`'s pre-move planes and a row per valued move.
void write_turn(const SampledTurn& t, const Dictionary& dict, Outputs& out) {
  t.board.ensure_movegen_caches(dict);
  const Rack none;
  const MoveRequest req{t.board, dict, t.rack, none, t.scores[0], t.scores[1], t.bag_size};
  const std::vector<Move> all = equity_top_k(req, INT_MAX);
  const std::vector<double> equity =
    HastyEquity::instance().equities(all, t.board, t.bag_size, none, t.rack);
  std::vector<uint8_t> spatial;
  std::vector<float> scalar;
  encode({&t.board, t.rack, {}, t.scores[0] - t.scores[1], &t.belief}, dict, spatial, scalar);
  out.premove.write(reinterpret_cast<const char*>(spatial.data() + kCrossCheckPlane0 * kBoardCells),
                    kCrossCheckFloats);
  for (const size_t i : blank_rule_kept(all)) {
    const Move& m = all[i];
    const RolloutStart s = make_rollout_start(t.board, t.rack, t.scores[0], t.scores[1], m, 0);
    encode({&s.board, s.leave, {}, s.my_score - s.opp_score, &t.belief}, dict, spatial, scalar);
    write_all(out.spatial, spatial);
    write_all(out.scalar, scalar);
    const std::vector<int32_t> meta{out.turns, int32_t(i), m.score(), tiles_placed(m),
                                    int32_t(std::lround(1000 * equity[i]))};
    write_all(out.meta, meta);
    ++out.rows;
  }
  ++out.turns;
}

void write_meta(const Options& opt, const Outputs& out, const fs::path& path) {
  boost::json::array inputs;
  for (const std::string& f : opt.slog_files) inputs.emplace_back(f);
  const boost::json::object meta{{"rows", out.rows},
                                 {"turns", out.turns},
                                 {"spatial_planes", ValueNetInputEncoder::kSpatialPlanes},
                                 {"scalar_floats", ValueNetInputEncoder::kScalarFloats},
                                 {"cross_check_plane0", kCrossCheckPlane0},
                                 {"meta_ints", kMetaInts},
                                 {"value_net_format_version", kValueNetFormatVersion},
                                 {"seed", opt.seed},
                                 {"slog_files", inputs}};
  std::ofstream(path) << boost::json::serialize(meta) << "\n";
}

void run(const Options& opt) {
  const Dictionary& dict = load_dictionary_or_throw();
  HastyEquity::ensure_initialized(Lexicon::instance().name());
  const LeaveValueArrays table(HastyEquity::instance().leave_values());
  fs::create_directories(opt.out);
  Outputs out(opt.out);
  std::mt19937_64 rng(opt.seed);
  for (const std::string& path : opt.slog_files) {
    const std::vector<char> slog = binlog::load_slog_input(path);
    const BeliefSidecar beliefs(belief_path_of(path), slog.data(), table.content_hash());
    const uint32_t games = reinterpret_cast<const binlog::FileHeader*>(slog.data())->num_games;
    for (uint32_t g = 0; g < games && out.turns < opt.turns; ++g) {
      if (const std::optional<SampledTurn> t = sample_game(slog.data(), g, beliefs, rng))
        write_turn(*t, dict, out);
    }
    if (out.turns == opt.turns) break;
  }
  write_meta(opt, out, fs::path(opt.out) / "meta.json");
  std::cerr << "crosscheck_gap: " << out.turns << " turns, " << out.rows << " rows\n";
}

}  // namespace

int main(int argc, char** argv) {
  namespace po = boost::program_options;
  try {
    Options opt;
    po::options_description desc("crosscheck_gap_tool options");
    desc.add_options()("help,h", "show this help and exit")(
      "slog-file", po::value<std::vector<std::string>>(&opt.slog_files)->required(),
      ".slog file with its .belief sidecar (repeatable)")(
      "out", po::value<std::string>(&opt.out)->required(), "output directory")(
      "turns", po::value<int>(&opt.turns)->default_value(opt.turns), "turns to sample")(
      "seed", po::value<uint64_t>(&opt.seed)->default_value(opt.seed), "sampling seed");
    Lexicon::instance().add_options(desc);
    util::parse_command_line(argc, argv, desc);
    if (opt.turns < 1) throw util::CleanException("--turns must be >= 1");
    run(opt);
    return 0;
  } catch (...) {
    return util::main_exit_code();
  }
}
