// search_budget_tool: measurements for DeepBot's labeled-turn search
// (docs/plans/deep_bot.md, "Phases"), taken at turns of recorded games, such
// as a value_net tag's HastyBot self-play: phase 0's (moves, spread,
// throughput), which py/scripts/deep_bot/search_budget_report.py summarizes,
// the search itself (search), and the CPU's cost of an action-value decision
// (decision; docs/plans/deep_bot_action_values.md, "Phases"). Each writes
// JSON lines.
//
//   search_budget_tool --measure moves --slog-dir holdout/ --out moves.jsonl
//   search_budget_tool --measure spread --slog-dir holdout/ --games 400
//     --value-model value.onnx --rack-inference rack.onnx --out spread.jsonl
//   search_budget_tool --measure throughput --slog-dir holdout/ --games 50
//     --value-model value.onnx --out throughput.jsonl
//   search_budget_tool --measure search --slog-dir holdout/ --games 50
//     --value-model value.onnx --rack-inference rack.onnx --out search.jsonl
//   search_budget_tool --measure search --positions list.txt
//     --value-model value.onnx --rack-inference rack.onnx --out search.jsonl
//   search_budget_tool --measure prefilter --positions list.txt
//     --value-model value.onnx --rack-inference rack.onnx --out prefilter.jsonl
//   search_budget_tool --measure decision --slog-dir holdout/ --games 200
//     --out decision.jsonl
//
// --positions names a file of lines "<.slog path> <game> <turn>", as
// position_pick_tool reads it, and the turns measured are those, in its order,
// in place of one drawn per game; a line's "file" is then its index there.
// --measure moves: every turn of a game's training-eligible region (tiles in
// the bag), its legal plays and exchanges: what a greedy turn, which values
// every legal move, costs in leaf evaluations. A line per turn: its "file"
// (the input's index) and "game", "bag", the mover's "blanks", "plays" and
// "exchanges".
//
// --measure spread: at one turn per game, drawn from the same region, the
// value of each of static equity's top --candidates moves over --draws deals,
// at each of --plies. Deal i seats the opponent's leave DeepBot would draw
// i-th from the mover's belief (belief/leave_draws.h) and shuffles the rest of
// the unseen tiles by its own seed; it is the same for every candidate and
// every ply count, so the values are paired. HastyBot then plays the plies on
// both sides, and the value network values the cutoff in known mode, or the
// exact result stands where the game ended first (a bag emptied within the
// plies plays out). Ply count 0 is the leaf right after the candidate, as
// DeepBot values candidates today. HastyBot stands in for the plan's greedy
// plies under the value network in belief mode, which phase 3 builds. A line
// per turn: its "file", "game", "turn" and "bag", and per candidate its
// "move", "equity_rank", and per ply count the deals' "values" and how many
// "ended" before the cutoff.
//
// --measure search: at one turn per game, drawn as for spread, the greedy
// turn's single belief-mode evaluation of every legal move, then the labeled
// turn's search (sim/labeled_turn_search.h) of its best --search-candidates,
// with its race, its --search-plies greedy plies over static equity's top
// --ply-moves and its known-mode cutoff. A line per turn: its "file",
// "game", "turn", "bag" and "legal" moves, the greedy pass's and the search's
// leaf evaluations and seconds, the search's "best" (its posterior's pick)
// and that move's "rank" among the greedy values, the best raw mean
// ("raw_best"), and per candidate its "move", "greedy" value and each deal's
// win value ("deals"). With --line-luck, each candidate's "luck" too: per
// deal, the luck of the line's draws by each rater (sim/search_line_luck.h),
// the draw network's by the --draw-model where given, under keys
// "<draw>_<rater>_<samples>": draw "opp" (the opponent's fill, from its
// side) or "refill" (the mover's refill, from the mover's), rater "table",
// "network", "best_score" or "best_equity", samples 16 or 64; and the
// line's "luck_seconds".
//
// --measure prefilter: at each --positions turn, DeepBot's prefilter test
// (agent/deep_bot.h) as a deep_bot generator's DeepBot makes it, in belief
// mode on the release's models, for the prefilter viewer
// (py/scripts/deep_bot/prefilter_viewer.py). A line per turn: its "file",
// "game", "turn" and "bag", the "gcg" of its game through the move played
// there, and every legal move in static equity's order, each with its
// "move", "score", "equity" and "value" (null where the blank rule left it
// unvalued).
//
// --measure throughput: the value network's evaluations a second through DeepBot's
// route (sim/rollout_values.h's predict_wld: host leaves, encoded on the
// device) at each of --batch-sizes, over the post-move leaves of every legal
// move at one turn per game, the opponent's leave empty (its content does not
// change the cost). A line per batch size, each with the host's rate of
// building those leaves on one thread.
//
// --measure decision: at one turn per game, the CPU's stages of an
// action-value decision, each the least of three timings on one thread: move
// generation (every legal play and exchange, the board's movegen caches
// already built, as play keeps them), the position's row (the value
// network's input, in known mode: belief mode adds a few per-tile floats),
// and every move's row (its cross-check changes and its
// ActionValueMoveEncoder floats), of which finding the changes alone is
// timed too; and beside them, today's greedy turn's host work, a host leaf
// (make_rollout_start) per move. A line per turn: its "file", "game",
// "turn", "bag", "blanks", "moves" and the seconds of "movegen", "position",
// "move_rows", "cross_checks" and "host_leaves", and the moves'
// "cross_check_changes". Then a line per
// thread count, 1 and --threads: "threads", and the "decisions_per_s" and
// "moves_per_s" of the three stages together, every turn decided over and
// over in one parallel loop about --seconds long.

#include "agent/agent.h"
#include "agent/deep_bot.h"
#include "agent/hasty_bot.h"
#include "arena/recorded_turn.h"
#include "belief/leave_draws.h"
#include "belief/leave_history_recorder.h"
#include "belief/served_rack_model.h"
#include "data/binary_log.h"
#include "data/gcg_writer.h"
#include "data/slog_position_gcg.h"
#include "data/slog_sampling.h"
#include "encoding/action_value_move_encoder.h"
#include "encoding/cross_check_changes.h"
#include "encoding/value_net_input_encoder.h"
#include "game/game.h"
#include "gpu/rollout_backend.h"
#include "lexicon/hasty_equity.h"
#include "lexicon/lexicon.h"
#include "sim/hasty_rollout_task.h"
#include "sim/labeled_turn_search.h"
#include "sim/rollout_values.h"
#include "sim/search_line_luck.h"
#include "sim/served_draw_net.h"
#include "sim/sim_runner.h"
#include "util/assert.h"
#include "util/exception.h"
#include "util/math.h"
#include "util/misc.h"
#include "util/work_pool.h"

#include <boost/json.hpp>
#include <boost/program_options.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace scribblez {
namespace {

namespace json = boost::json;
using Clock = std::chrono::steady_clock;

struct Options {
  std::string measure;
  std::string slog_dir;
  std::vector<std::string> slog_files;
  std::string positions;
  int games = 0;  // 0: every game
  std::string value_model;
  std::string value_precision = "fp16";
  std::string rack_inference;
  int candidates = 10;
  int draws = 32;
  std::vector<int> plies{0, 2, 4};
  std::vector<int> batch_sizes{256, 512, 1024, 2048, 4096, 8192};
  LabeledSearchParams search;
  bool line_luck = false;
  std::string draw_model;
  double seconds = 3.0;
  uint64_t seed = 1;
  std::string out;
  int threads = util::default_thread_count();
};

void add_options(boost::program_options::options_description& desc, Options& opt) {
  namespace po = boost::program_options;
  desc.add_options()("help,h", "show this help message and exit")(
    "measure", po::value<std::string>(&opt.measure),
    "moves, spread, search, prefilter, throughput or decision")(
    "slog-dir", po::value<std::string>(&opt.slog_dir), "directory of .slog files")(
    "slog-file", po::value<std::vector<std::string>>(&opt.slog_files),
    "explicit .slog file (repeatable; overrides --slog-dir)")(
    "positions", po::value<std::string>(&opt.positions),
    "the turns measured, as lines \"<.slog> <game> <turn>\" (overrides the slogs' drawn "
    "turns); not with moves")("games", po::value<int>(&opt.games)->default_value(opt.games),
                              "games read, in file order (0: every game)")(
    "value-model", po::value<std::string>(&opt.value_model),
    "the value network (a value_net ONNX export); spread, search and throughput")(
    "value-precision",
    po::value<std::string>(&opt.value_precision)->default_value(opt.value_precision),
    "TensorRT precision for the value network")(
    "rack-inference", po::value<std::string>(&opt.rack_inference),
    "the rack inference model (ONNX) the opponent's leaves are drawn from; spread and search")(
    "candidates", po::value<int>(&opt.candidates)->default_value(opt.candidates),
    "static equity's best moves valued per turn; spread")(
    "draws", po::value<int>(&opt.draws)->default_value(opt.draws), "deals per candidate; spread")(
    "plies", po::value<std::vector<int>>(&opt.plies)->multitoken(),
    "ply counts before the cutoff, each even (default: 0 2 4); spread")(
    "batch-sizes", po::value<std::vector<int>>(&opt.batch_sizes)->multitoken(),
    "leaf rows per network call (default: 256 ... 8192); throughput")(
    "seconds", po::value<double>(&opt.seconds)->default_value(opt.seconds),
    "time per batch size; throughput, and per thread count; decision")(
    "seed", po::value<uint64_t>(&opt.seed)->default_value(opt.seed), "the turns and deals drawn")(
    "out", po::value<std::string>(&opt.out), "the JSON-lines file to write (default: stdout)")(
    "threads", po::value<int>(&opt.threads)->default_value(opt.threads), "CPU threads")(
    "line-luck", po::bool_switch(&opt.line_luck),
    "rate the luck of every line's draws; search (sim/search_line_luck.h)")(
    "draw-model", po::value<std::string>(&opt.draw_model),
    "the draw network (ONNX) that rates the lines' draws too; with --line-luck");
  desc.add(labeled_search_options(opt.search));
}

void validate(const Options& opt) {
  if (opt.measure != "moves" && opt.measure != "spread" && opt.measure != "search" &&
      opt.measure != "prefilter" && opt.measure != "throughput" && opt.measure != "decision")
    throw util::CleanException(
      "--measure must be moves, spread, search, prefilter, throughput or decision");
  if (opt.measure == "prefilter" && opt.positions.empty())
    throw util::CleanException("--measure prefilter values the --positions turns");
  if (opt.measure == "moves" && !opt.positions.empty())
    throw util::CleanException("--measure moves counts whole games, not --positions");
  if (opt.measure != "moves" && opt.measure != "decision" && opt.value_model.empty())
    throw util::CleanException("--measure {} needs --value-model", opt.measure);
  if ((opt.measure == "spread" || opt.measure == "search" || opt.measure == "prefilter") &&
      opt.rack_inference.empty())
    throw util::CleanException("--measure {} needs --rack-inference", opt.measure);
  opt.search.validate();
  if (opt.candidates < 1 || opt.draws < 1)
    throw util::CleanException("--candidates and --draws must be positive");
  for (int k : opt.plies)
    if (k < 0 || k % 2 != 0)
      throw util::CleanException(
        "--plies must be even and >= 0: the cutoff is valued from the "
        "mover's side, just after its own move");
  for (int b : opt.batch_sizes)
    if (b < 1) throw util::CleanException("--batch-sizes must be positive");
  if (opt.threads < 1) throw util::CleanException("--threads must be >= 1");
  if (opt.line_luck && opt.measure != "search")
    throw util::CleanException("--line-luck rates the lines of --measure search");
  if (!opt.draw_model.empty() && !opt.line_luck)
    throw util::CleanException("--draw-model rates lines' draws: it needs --line-luck");
}

// A game of a loaded .slog.
struct GameRef {
  const std::vector<char>* slog = nullptr;
  int file = 0;  // the .slog's index among the inputs
  uint32_t game = 0;
};

// The games of `slogs`, in file order, at most `cap` of them (0: all).
std::vector<GameRef> games_of(const std::vector<std::vector<char>>& slogs, int cap) {
  std::vector<GameRef> out;
  for (size_t f = 0; f < slogs.size(); ++f) {
    const auto* hdr = reinterpret_cast<const binlog::FileHeader*>(slogs[f].data());
    for (uint32_t g = 0; g < hdr->num_games; ++g) {
      if (cap > 0 && out.size() >= size_t(cap)) return out;
      out.push_back({&slogs[f], int(f), g});
    }
  }
  return out;
}

// Game `ref` with its records complete, as eligible_span reads them. Valid
// until `scratch` is next reused.
GameLog complete_game(const GameRef& ref, std::vector<TurnRecord>& scratch) {
  const GameLog g = binlog::make_game_view(ref.slog->data(), ref.game, scratch, nullptr);
  binlog::complete_turn_records(g, g.num_records, scratch);
  return g;
}

// The position before `turn` as the mover's request sees it.
MoveRequest request_at(const RecordedPosition& p, const Dictionary& dict) {
  static const Rack kHidden;
  return {p.board,
          dict,
          p.racks[size_t(p.mover)],
          kHidden,
          p.scores[size_t(p.mover)],
          p.scores[size_t(1 - p.mover)],
          p.bag};
}

// --- moves -----------------------------------------------------------------

std::vector<std::string> game_move_counts(const GameRef& ref, const Dictionary& dict) {
  std::vector<TurnRecord> scratch;
  const GameLog g = complete_game(ref, scratch);
  const binlog::EligibleSpan span = binlog::eligible_span(g);
  std::vector<std::string> lines;
  for (int t = span.begin; t < span.end; ++t) {
    const RecordedPosition p = recorded_position(g, t);
    const MoveRequest req = request_at(p, dict);
    lines.push_back(
      json::serialize(json::object{{"file", ref.file},
                                   {"game", ref.game},
                                   {"bag", p.bag},
                                   {"blanks", req.my_rack.blanks()},
                                   {"plays", generate_legal_plays(req).size()},
                                   {"exchanges", generate_legal_exchanges(req).size()}}));
  }
  return lines;
}

void measure_moves(const std::vector<GameRef>& games, const Dictionary& dict, std::ostream& out) {
  std::vector<std::vector<std::string>> lines(games.size());
  util::parallel_for(games.size(), [&](size_t i) { lines[i] = game_move_counts(games[i], dict); });
  for (const std::vector<std::string>& game : lines)
    for (const std::string& line : game) out << line << "\n";
}

// --- the sampled turns -------------------------------------------------------

// A sampled turn: the position before it, and the mover's leave belief there
// with the history it was read from.
struct SampledTurn {
  GameRef ref;
  int turn = 0;
  RecordedPosition pos;
  belief::LeaveQuery query;
  belief::LeaveHistoryRecorder recorder;
};

// The rack inference query the mover would make in play at a recorded turn:
// pick_at_recorded_turn replays the game into it, every move and the mover's
// own racks, as it would DeepBot (agent/deep_bot.h), whose make_move() makes
// the same query.
class QueryProbe : public Agent {
 public:
  QueryProbe() : Agent(0, "query-probe") {}

  MoveDecision make_move(const MoveRequest& req) override;
  void begin_game(const BeginGameRequest&) override { recorder_.begin_game(); }
  void observe_turn(const MoveRequest& req) override;
  void observe_move(const Move& move) override { recorder_.observe(move); }

  const belief::LeaveQuery& query() const { return query_; }
  const belief::LeaveHistoryRecorder& recorder() const { return recorder_; }

 private:
  belief::LeaveHistoryRecorder recorder_;
  belief::LeaveQuery query_;
};

MoveDecision QueryProbe::make_move(const MoveRequest& req) {
  query_ = recorder_.own_query(req);
  return Move::pass();
}

void QueryProbe::observe_turn(const MoveRequest& req) {
  if (req.bag_size > 0) recorder_.own_query(req);
}

// One turn per game of `games`, uniform over its eligible region.
std::vector<SampledTurn> sample_turns(const std::vector<GameRef>& games, const Dictionary& dict,
                                      uint64_t seed) {
  std::vector<SampledTurn> out;
  std::mt19937_64 rng(seed);
  std::vector<TurnRecord> scratch;
  for (const GameRef& ref : games) {
    const GameLog g = complete_game(ref, scratch);
    const int turn = binlog::pick_sampled_turn(g, rng);
    if (turn < 0) continue;
    QueryProbe probe;
    pick_at_recorded_turn(probe, g, turn, dict);
    out.push_back({ref, turn, recorded_position(g, turn), probe.query(), probe.recorder()});
  }
  return out;
}

// The turns a --positions file names, in its order, each's GameRef's file its
// index there. `slogs` holds the files they name (load_recorded_slogs).
std::vector<SampledTurn> named_turns(const std::vector<RecordedTurnRef>& refs,
                                     const std::map<std::string, std::vector<char>>& slogs,
                                     const Dictionary& dict) {
  std::vector<SampledTurn> out;
  std::vector<TurnRecord> scratch;
  for (size_t i = 0; i < refs.size(); ++i) {
    const GameRef ref{&slogs.at(refs[i].slog), int(i), refs[i].game};
    const GameLog g = complete_game(ref, scratch);
    QueryProbe probe;
    pick_at_recorded_turn(probe, g, refs[i].turn, dict);
    out.push_back(
      {ref, refs[i].turn, recorded_position(g, refs[i].turn), probe.query(), probe.recorder()});
  }
  return out;
}

// --- spread ----------------------------------------------------------------

// The rollout agents of the calling thread, one per seat.
std::array<HastyBot, 2>& rollout_bots() {
  thread_local std::array<HastyBot, 2> bots{HastyBot({.name = "H0"}), HastyBot({.name = "H1"})};
  return bots;
}

// One deal's value of one candidate after `plies` plies.
struct Cutoff {
  bool ended = false;  // before the cutoff: `value` is exact
  double value = 0.0;
  CpuLeaf leaf;  // the cutoff, where the game did not end
};

// HastyBot's `plies` plies from candidate start `s` (player 0 the mover,
// player 1 the opponent, to move): the opponent holds `opp_leave` and draws
// the rest of its rack from `unseen` shuffled by `seed`.
Cutoff play_plies(const RolloutStart& s, const TileCounts& unseen, const Rack& opp_leave,
                  uint64_t seed, int plies, const Dictionary& dict) {
  TileCounts pool = unseen;
  const bool seated = pool.remove(opp_leave.counts());
  RELEASE_ASSERT(seated, "the opponent's leave is not in the unseen pool");
  std::array<HastyBot, 2>& bots = rollout_bots();
  Game game(bots[0], bots[1], dict, seed);
  game.set_max_plies(plies);
  game.play_from(s.board, {s.my_score, s.opp_score}, {s.leave, opp_leave}, pool, /*to_move=*/1,
                 {s.returned, Rack{}});
  if (!game.truncated()) return {true, win_value(terminal_wld(game.score(0) - game.score(1))), {}};
  return {
    false, 0.0, {game.board(), {game.leave(0), game.leave(1)}, {game.score(0), game.score(1)}}};
}

// Each deal's value of each start, values[start][deal], after `plies` plies
// (0: the leaf at the start itself), and how many ended before the cutoff.
struct PlyValues {
  std::vector<std::vector<double>> values;
  std::vector<int> ended;
};

PlyValues ply_values(const std::vector<RolloutStart>& starts, const TileCounts& unseen,
                     const std::vector<Rack>& opp_leaves, const std::vector<uint64_t>& seeds,
                     int plies, LeafValues& leaf, const Dictionary& dict) {
  const size_t deals = opp_leaves.size();
  std::vector<Cutoff> cut(starts.size() * deals);
  util::parallel_for(cut.size(), [&](size_t k) {
    const RolloutStart& s = starts[k / deals];
    const Rack& opp = opp_leaves[k % deals];
    if (plies == 0)
      cut[k].leaf = {s.board, {s.leave, opp}, {s.my_score, s.opp_score}};
    else
      cut[k] = play_plies(s, unseen, opp, seeds[k % deals], plies, dict);
  });
  std::vector<const CpuLeaf*> open;
  for (const Cutoff& c : cut)
    if (!c.ended) open.push_back(&c.leaf);
  const std::vector<Wld> wld = leaf.predict_wld(open);
  PlyValues out{std::vector<std::vector<double>>(starts.size(), std::vector<double>(deals)),
                std::vector<int>(starts.size(), 0)};
  size_t next = 0;
  for (size_t k = 0; k < cut.size(); ++k) {
    const bool ended = cut[k].ended;
    out.values[k / deals][k % deals] = ended ? cut[k].value : win_value(wld[next++]);
    out.ended[k / deals] += ended ? 1 : 0;
  }
  return out;
}

// The opponent's leaves DeepBot would value the turn's candidates over
// (DeepBot::opp_draws), `count` of them.
std::vector<Rack> deal_leaves(const SampledTurn& t, const belief::AgentRackModel& model, int count,
                              uint64_t seed) {
  if (t.turn == 0) return std::vector<Rack>(size_t(count));
  const belief::ChooserBelief b = belief::chooser_belief(t.query, model.predict, *model.table);
  return belief::opp_leave_draws(t.query, b.sampler.get(), count, seed);
}

json::object spread_line(const SampledTurn& t, const Options& opt, LeafValues& leaf,
                         const belief::AgentRackModel& model, uint64_t seed,
                         const Dictionary& dict) {
  const MoveRequest req = request_at(t.pos, dict);
  req.board.ensure_movegen_caches(dict);
  const std::vector<Move> moves = equity_top_k(req, opt.candidates);
  std::vector<RolloutStart> starts;
  for (const Move& m : moves)
    starts.push_back(make_rollout_start(req.board, req.my_rack, req.my_score, req.opp_score, m, 0));
  const std::vector<Rack> opp = deal_leaves(t, model, opt.draws, seed);
  std::vector<uint64_t> seeds;
  for (int i = 0; i < opt.draws; ++i) seeds.push_back(util::splitmix64(seed + uint64_t(i) + 1));
  const TileCounts unseen = req.board.unseen_tiles(req.my_rack);
  json::array cands(moves.size(), json::object{});
  for (size_t c = 0; c < moves.size(); ++c)
    cands[c] = json::object{{"move", move_notation(req.board, moves[c])},
                            {"equity_rank", c + 1},
                            {"values", json::object{}},
                            {"ended", json::object{}}};
  for (int k : opt.plies) {
    const PlyValues v = ply_values(starts, unseen, opp, seeds, k, leaf, dict);
    for (size_t c = 0; c < moves.size(); ++c) {
      json::object& o = cands[c].as_object();
      o["values"].as_object()[std::to_string(k)] = json::value_from(v.values[c]);
      o["ended"].as_object()[std::to_string(k)] = v.ended[c];
    }
  }
  return {{"file", t.ref.file},
          {"game", t.ref.game},
          {"turn", t.turn},
          {"bag", t.pos.bag},
          {"candidates", cands}};
}

void measure_spread(const std::vector<SampledTurn>& turns, const Options& opt,
                    const Dictionary& dict, std::ostream& out) {
  const belief::AgentRackModel model =
    belief::agent_rack_model(opt.rack_inference, HastyEquity::instance().leave_values());
  RolloutBackend backend{.value_model = opt.value_model, .value_precision = opt.value_precision};
  backend.validate();
  const std::unique_ptr<RolloutValues> leaf = backend.make(dict);
  for (size_t i = 0; i < turns.size(); ++i) {
    const uint64_t seed = util::splitmix64(opt.seed ^ util::splitmix64(i + 1));
    out << json::serialize(spread_line(turns[i], opt, *leaf, model, seed, dict)) << "\n"
        << std::flush;
    if ((i + 1) % 50 == 0 || i + 1 == turns.size())
      std::cerr << std::format("spread: {} / {} turns\n", i + 1, turns.size());
  }
}

// --- search ----------------------------------------------------------------

using Seconds = std::chrono::duration<double>;

// The greedy turn: every legal move's single belief-mode evaluation under
// the mover's belief `q`, as DeepBot's greedy player values them.
std::vector<CandidateValue> greedy_values(const MoveRequest& req, const belief::LeaveQuery& q,
                                          const belief::AgentRackModel& model, LeafValues& leaf) {
  std::vector<Move> moves = generate_legal_plays(req);
  const std::vector<Move> exchanges = generate_legal_exchanges(req);
  moves.insert(moves.end(), exchanges.begin(), exchanges.end());
  const belief::ChooserBelief b = belief::chooser_belief(q, model.predict, *model.table);
  const belief::LeaveSummary belief = belief::summarize(q, b.params, b.sampler.get());
  std::vector<CpuLeaf> leaves;
  for (const Move& m : moves) {
    const RolloutStart s =
      make_rollout_start(req.board, req.my_rack, req.my_score, req.opp_score, m, 0);
    leaves.push_back({s.board, {s.leave, Rack{}}, {s.my_score, s.opp_score}, &belief});
  }
  std::vector<const CpuLeaf*> ptrs;
  for (const CpuLeaf& l : leaves) ptrs.push_back(&l);
  const std::vector<Wld> wld = leaf.predict_wld(ptrs);
  std::vector<CandidateValue> out;
  for (size_t i = 0; i < moves.size(); ++i) out.push_back({moves[i], win_value(wld[i])});
  return out;
}

// The rank of `move` among `greedy` by value, 1 the best.
int greedy_rank(const std::vector<CandidateValue>& greedy, const Move& move) {
  double value = 0;
  for (const CandidateValue& c : greedy)
    if (c.move == move) value = c.value;
  int rank = 1;
  for (const CandidateValue& c : greedy) rank += c.value > value ? 1 : 0;
  return rank;
}

// A line luck's JSON key, and where in a LineLuck its value is.
struct LuckKey {
  const char* name;
  DrawLucks LineLuck::* draw;
  RaterLuck DrawLucks::* rater;
  float RaterLuck::* reading;
};

constexpr std::array kLuckKeys = {
  LuckKey{"opp_table_16", &LineLuck::opp, &DrawLucks::table, &RaterLuck::few},
  LuckKey{"opp_table_64", &LineLuck::opp, &DrawLucks::table, &RaterLuck::all},
  LuckKey{"opp_network_64", &LineLuck::opp, &DrawLucks::network, &RaterLuck::all},
  LuckKey{"opp_best_score_16", &LineLuck::opp, &DrawLucks::best_score, &RaterLuck::few},
  LuckKey{"opp_best_score_64", &LineLuck::opp, &DrawLucks::best_score, &RaterLuck::all},
  LuckKey{"opp_best_equity_16", &LineLuck::opp, &DrawLucks::best_equity, &RaterLuck::few},
  LuckKey{"opp_best_equity_64", &LineLuck::opp, &DrawLucks::best_equity, &RaterLuck::all},
  LuckKey{"refill_table_16", &LineLuck::refill, &DrawLucks::table, &RaterLuck::few},
  LuckKey{"refill_table_64", &LineLuck::refill, &DrawLucks::table, &RaterLuck::all},
  LuckKey{"refill_network_64", &LineLuck::refill, &DrawLucks::network, &RaterLuck::all},
  LuckKey{"refill_best_score_16", &LineLuck::refill, &DrawLucks::best_score, &RaterLuck::few},
  LuckKey{"refill_best_score_64", &LineLuck::refill, &DrawLucks::best_score, &RaterLuck::all},
  LuckKey{"refill_best_equity_16", &LineLuck::refill, &DrawLucks::best_equity, &RaterLuck::few},
  LuckKey{"refill_best_equity_64", &LineLuck::refill, &DrawLucks::best_equity, &RaterLuck::all},
};

// A candidate's lines' lucks, deal by deal, under kLuckKeys' names; the
// network's only where `network` rated.
json::object luck_json(std::span<const LineLuck> lucks, bool network) {
  json::object out;
  for (const LuckKey& k : kLuckKeys) {
    if (k.rater == &DrawLucks::network && !network) continue;
    json::array values;
    for (const LineLuck& l : lucks) values.push_back(((l.*k.draw).*k.rater).*k.reading);
    out[k.name] = std::move(values);
  }
  return out;
}

// The luck of every line `r` searched: per candidate, deal by deal.
std::vector<std::vector<LineLuck>> line_lucks(const LabeledSearch& r, const SearchLineLuck& rater,
                                              const Dictionary& dict) {
  for (const RolloutStart& s : r.starts) s.board.ensure_movegen_caches(dict);
  std::vector<std::pair<size_t, uint32_t>> lines;
  std::vector<std::vector<LineLuck>> out(r.candidates.size());
  for (size_t c = 0; c < r.candidates.size(); ++c) {
    out[c].resize(r.candidates[c].deals.size());
    for (uint32_t j = 0; j < out[c].size(); ++j) lines.emplace_back(c, j);
  }
  util::parallel_for(lines.size(), [&](size_t k) {
    const auto [c, j] = lines[k];
    out[c][j] = rater.rate(r.group, r.starts[c], j);
  });
  return out;
}

// The candidates, each with its lines' lucks where `lucks` has them.
json::array candidates_json(const LabeledSearch& r, const Board& board,
                            const std::vector<std::vector<LineLuck>>& lucks, bool network) {
  json::array out;
  for (size_t i = 0; i < r.candidates.size(); ++i) {
    const SearchedCandidate& c = r.candidates[i];
    json::array deals;
    for (const Wld& w : c.deals) deals.push_back(win_value(w));
    json::object o{{"move", move_notation(board, c.move)}, {"greedy", c.greedy}, {"deals", deals}};
    if (!lucks.empty()) o["luck"] = luck_json(lucks[i], network);
    out.push_back(std::move(o));
  }
  return out;
}

// `luck`, where set, rates the lines' draws, with a draw network if
// `network`.
json::object search_line(const SampledTurn& t, const Options& opt, LeafValues& leaf,
                         const belief::AgentRackModel& model, const SearchLineLuck* luck,
                         uint64_t seed, const Dictionary& dict) {
  const MoveRequest req = request_at(t.pos, dict);
  req.board.ensure_movegen_caches(dict);
  const auto t0 = Clock::now();
  const std::vector<CandidateValue> greedy = greedy_values(req, t.query, model, leaf);
  const auto t1 = Clock::now();
  const SearchBackend backend{leaf, model.predict, *model.table};
  const SearchRoot root{req, t.recorder, t.query, t.turn > 0};
  const LabeledSearch r = search_labeled_turn(root, greedy, opt.search, backend, seed);
  const auto t2 = Clock::now();
  const std::vector<std::vector<LineLuck>> lucks =
    luck ? line_lucks(r, *luck, dict) : std::vector<std::vector<LineLuck>>{};
  const auto t3 = Clock::now();
  const Move& best = r.candidates[r.best].move;
  json::object out{{"file", t.ref.file},
                   {"game", t.ref.game},
                   {"turn", t.turn},
                   {"bag", t.pos.bag},
                   {"legal", greedy.size()},
                   {"greedy_evals", greedy.size()},
                   {"greedy_seconds", Seconds(t1 - t0).count()},
                   {"search_evals", r.leaf_evals},
                   {"search_seconds", Seconds(t2 - t1).count()},
                   {"best", move_notation(req.board, best)},
                   {"rank", greedy_rank(greedy, best)},
                   {"raw_best", move_notation(req.board, r.candidates[r.raw_best].move)},
                   {"candidates", candidates_json(r, req.board, lucks, !opt.draw_model.empty())}};
  if (luck) out["luck_seconds"] = Seconds(t3 - t2).count();
  return out;
}

void measure_search(const std::vector<SampledTurn>& turns, const Options& opt,
                    const Dictionary& dict, std::ostream& out) {
  const belief::AgentRackModel model =
    belief::agent_rack_model(opt.rack_inference, HastyEquity::instance().leave_values());
  // Calls of a few hundred rows are the value network's fastest per row
  // (docs/deep_bot_phase0_results.md#value-network-throughput).
  RolloutBackend backend{
    .value_model = opt.value_model, .value_precision = opt.value_precision, .value_rows = 256};
  backend.validate();
  const std::unique_ptr<RolloutValues> leaf = backend.make(dict);
  std::unique_ptr<SearchLineLuck> luck;
  if (opt.line_luck) {
    std::shared_ptr<DrawNetwork> network;
    if (!opt.draw_model.empty())
      network = ServedDrawNet::shared(opt.draw_model,
                                      HastyEquity::instance().leave_values().content_hash());
    luck = std::make_unique<SearchLineLuck>(dict, network, true);
  }
  for (size_t i = 0; i < turns.size(); ++i) {
    const uint64_t seed = util::splitmix64(opt.seed ^ util::splitmix64(i + 1));
    out << json::serialize(search_line(turns[i], opt, *leaf, model, luck.get(), seed, dict)) << "\n"
        << std::flush;
    if ((i + 1) % 10 == 0 || i + 1 == turns.size())
      std::cerr << std::format("search: {} / {} turns\n", i + 1, turns.size());
  }
}

// --- prefilter ---------------------------------------------------------------

// DeepBot on the --value-model and --rack-inference, in belief mode, as the
// deep_bot workload's generators play it (deepbot_spec).
std::unique_ptr<DeepBot> prefilter_bot(const Options& opt) {
  return DeepBot::from_spec(
    {"--value-model=" + opt.value_model, "--value-precision=" + opt.value_precision,
     "--rack-inference=" + opt.rack_inference, "--belief-mode"},
    0, "prefilter");
}

// Game `t` through the move played at its turn, as GCG.
std::string turn_gcg(const SampledTurn& t) {
  std::ostringstream gcg;
  write_slog_position_gcg(*t.ref.slog, {t.ref.game, uint32_t(t.turn)}, {}, gcg);
  return gcg.str();
}

json::object prefilter_line(const SampledTurn& t, const DeepBot& bot, const Dictionary& dict) {
  const MoveRequest req = request_at(t.pos, dict);
  req.board.ensure_movegen_caches(dict);
  const DeepBot::PrefilterRanking r = bot.prefilter_ranking(req, t.query);
  std::vector<Move> moves;
  for (const CandidateValue& c : r.moves) moves.push_back(c.move);
  const std::vector<double> equity =
    HastyEquity::instance().equities(moves, req.board, req.bag_size, req.opp_rack, req.my_rack);
  json::array out;
  for (size_t i = 0; i < moves.size(); ++i) {
    json::value value = nullptr;
    if (r.kept[i]) value = r.moves[i].value;
    out.push_back(json::object{{"move", move_notation(req.board, moves[i])},
                               {"score", moves[i].score()},
                               {"equity", equity[i]},
                               {"value", value}});
  }
  return {{"file", t.ref.file}, {"game", t.ref.game}, {"turn", t.turn},
          {"bag", t.pos.bag},   {"gcg", turn_gcg(t)}, {"moves", std::move(out)}};
}

void measure_prefilter(const std::vector<SampledTurn>& turns, const Options& opt,
                       const Dictionary& dict, std::ostream& out) {
  const std::unique_ptr<DeepBot> bot = prefilter_bot(opt);
  for (size_t i = 0; i < turns.size(); ++i) {
    out << json::serialize(prefilter_line(turns[i], *bot, dict)) << "\n" << std::flush;
    if ((i + 1) % 10 == 0 || i + 1 == turns.size())
      std::cerr << std::format("prefilter: {} / {} turns\n", i + 1, turns.size());
  }
}

// --- throughput --------------------------------------------------------------

// The post-move leaf of every legal move at each turn, the opponent's leave
// empty, and the seconds building them took on one thread.
std::vector<CpuLeaf> legal_move_leaves(const std::vector<SampledTurn>& turns,
                                       const Dictionary& dict, double* build_seconds) {
  std::vector<CpuLeaf> out;
  *build_seconds = 0.0;
  for (const SampledTurn& t : turns) {
    const MoveRequest req = request_at(t.pos, dict);
    req.board.ensure_movegen_caches(dict);
    std::vector<Move> moves = generate_legal_plays(req);
    const std::vector<Move> exchanges = generate_legal_exchanges(req);
    moves.insert(moves.end(), exchanges.begin(), exchanges.end());
    const auto t0 = Clock::now();
    for (const Move& m : moves) {
      const RolloutStart s =
        make_rollout_start(req.board, req.my_rack, req.my_score, req.opp_score, m, 0);
      out.push_back({s.board, {s.leave, Rack{}}, {s.my_score, s.opp_score}});
    }
    *build_seconds += std::chrono::duration<double>(Clock::now() - t0).count();
  }
  return out;
}

// The value network's evaluations a second at `batch` rows a call, over `leaves` in
// turn, for about `seconds`.
json::object batch_throughput(const std::vector<const CpuLeaf*>& leaves, int batch,
                              const Options& opt, const Dictionary& dict) {
  RolloutBackend backend{
    .value_model = opt.value_model, .value_precision = opt.value_precision, .value_rows = batch};
  backend.validate();
  const std::unique_ptr<RolloutValues> leaf = backend.make(dict);
  const size_t n = std::min(leaves.size(), size_t(batch));
  leaf->predict_wld(std::span(leaves).first(n));  // warm-up
  size_t first = 0;
  int64_t evals = 0;
  const auto t0 = Clock::now();
  double secs = 0.0;
  while (secs < opt.seconds) {
    if (first + n > leaves.size()) first = 0;
    leaf->predict_wld(std::span(leaves).subspan(first, n));
    first += n;
    evals += int64_t(n);
    secs = std::chrono::duration<double>(Clock::now() - t0).count();
  }
  return {{"batch", batch}, {"evals", evals}, {"seconds", secs}, {"evals_per_s", evals / secs}};
}

void measure_throughput(const std::vector<SampledTurn>& turns, const Options& opt,
                        const Dictionary& dict, std::ostream& out) {
  double build_seconds = 0.0;
  const std::vector<CpuLeaf> leaves = legal_move_leaves(turns, dict, &build_seconds);
  if (leaves.empty()) throw util::CleanException("no legal moves at the sampled turns");
  std::vector<const CpuLeaf*> ptrs;
  for (const CpuLeaf& l : leaves) ptrs.push_back(&l);
  for (int batch : opt.batch_sizes) {
    json::object line = batch_throughput(ptrs, batch, opt, dict);
    line["leaves"] = leaves.size();
    line["host_leaf_builds_per_s"] = double(leaves.size()) / build_seconds;
    out << json::serialize(line) << "\n" << std::flush;
    std::cerr << std::format("throughput: batch {} done\n", batch);
  }
}

// --- decision ----------------------------------------------------------------

// Scratch an action-value decision's stages write into, reused across turns.
struct DecisionScratch {
  std::vector<Move> moves;
  std::vector<float> position = std::vector<float>(ValueNetInputEncoder::kInputFloats);
  std::vector<float> move_rows;
  std::vector<RolloutStart> leaves;
};

void generate_moves(const MoveRequest& req, DecisionScratch& s) {
  s.moves = generate_legal_plays(req);
  const std::vector<Move> exchanges = generate_legal_exchanges(req);
  s.moves.insert(s.moves.end(), exchanges.begin(), exchanges.end());
}

void encode_position(const MoveRequest& req, const Dictionary& dict, DecisionScratch& s) {
  const ValueNetInput in{&req.board, req.my_rack, Rack{}, req.my_score - req.opp_score};
  ValueNetInputEncoder::encode(in, dict, HastyEquity::instance().leave_values(), s.position.data());
}

void encode_move_rows(const MoveRequest& req, DecisionScratch& s) {
  using Enc = ActionValueMoveEncoder;
  s.move_rows.resize(s.moves.size() * Enc::kFloats);
  CrossCheckChangeFinder finder(req.board);
  const LeaveValues& leave_values = HastyEquity::instance().leave_values();
  for (size_t i = 0; i < s.moves.size(); ++i)
    Enc::encode(s.moves[i], req.my_rack, leave_values, finder.find(s.moves[i]),
                s.move_rows.data() + i * Enc::kFloats);
}

// The moves' cross-check changes, counted.
int find_cross_checks(const MoveRequest& req, const DecisionScratch& s) {
  CrossCheckChangeFinder finder(req.board);
  int changes = 0;
  for (const Move& m : s.moves) changes += finder.find(m).size;
  return changes;
}

void build_host_leaves(const MoveRequest& req, DecisionScratch& s) {
  s.leaves.clear();
  for (const Move& m : s.moves)
    s.leaves.push_back(
      make_rollout_start(req.board, req.my_rack, req.my_score, req.opp_score, m, 0));
}

// The least of three timings of `stage`, in seconds.
double least_seconds(const std::function<void()>& stage) {
  double best = std::numeric_limits<double>::infinity();
  for (int rep = 0; rep < 3; ++rep) {
    const auto t0 = Clock::now();
    stage();
    best = std::min(best, std::chrono::duration<double>(Clock::now() - t0).count());
  }
  return best;
}

json::object decision_line(const SampledTurn& t, const Dictionary& dict, DecisionScratch& s) {
  const MoveRequest req = request_at(t.pos, dict);
  req.board.ensure_movegen_caches(dict);
  const double movegen = least_seconds([&] { generate_moves(req, s); });
  int changes = 0;
  return {{"file", t.ref.file},
          {"game", t.ref.game},
          {"turn", t.turn},
          {"bag", t.pos.bag},
          {"blanks", req.my_rack.blanks()},
          {"moves", s.moves.size()},
          {"movegen", movegen},
          {"position", least_seconds([&] { encode_position(req, dict, s); })},
          {"move_rows", least_seconds([&] { encode_move_rows(req, s); })},
          {"cross_checks", least_seconds([&] { changes = find_cross_checks(req, s); })},
          {"cross_check_changes", changes},
          {"host_leaves", least_seconds([&] { build_host_leaves(req, s); })}};
}

// An action-value decision's CPU stages at turn `t`; its move count.
size_t decide(const SampledTurn& t, const Dictionary& dict) {
  thread_local DecisionScratch s;
  const MoveRequest req = request_at(t.pos, dict);
  generate_moves(req, s);
  encode_position(req, dict, s);
  encode_move_rows(req, s);
  return s.moves.size();
}

// Seconds to decide every turn of `turns` `rounds` times over, in one parallel
// loop, so only its last few turns wait on stragglers; and the moves decided.
std::pair<double, int64_t> decide_rounds(const std::vector<SampledTurn>& turns,
                                         const Dictionary& dict, size_t rounds) {
  std::atomic<int64_t> moves = 0;
  const auto t0 = Clock::now();
  util::parallel_for(turns.size() * rounds,
                     [&](size_t i) { moves += int64_t(decide(turns[i % turns.size()], dict)); });
  return {std::chrono::duration<double>(Clock::now() - t0).count(), moves.load()};
}

// Decisions a second over `turns` on `threads` threads, for about `seconds`.
json::object decision_rate(const std::vector<SampledTurn>& turns, const Dictionary& dict,
                           int threads, double seconds) {
  util::set_worker_count(threads);
  const double round = decide_rounds(turns, dict, 1).first;
  const size_t rounds = size_t(std::max(1.0, std::ceil(seconds / round)));
  const auto [secs, moves] = decide_rounds(turns, dict, rounds);
  return {{"threads", threads},
          {"decisions_per_s", double(turns.size() * rounds) / secs},
          {"moves_per_s", double(moves) / secs}};
}

void measure_decision(const std::vector<SampledTurn>& turns, const Options& opt,
                      const Dictionary& dict, std::ostream& out) {
  DecisionScratch scratch;
  for (const SampledTurn& t : turns) {
    t.pos.board.ensure_movegen_caches(dict);
    out << json::serialize(decision_line(t, dict, scratch)) << "\n";
  }
  for (int threads : {1, opt.threads})
    out << json::serialize(decision_rate(turns, dict, threads, opt.seconds)) << "\n" << std::flush;
}

// The turns measured: those --positions names, or one drawn per game of the
// slogs, which `named` and `slogs` hold.
std::vector<SampledTurn> measured_turns(const Options& opt, const std::vector<GameRef>& games,
                                        std::map<std::string, std::vector<char>>* named,
                                        const Dictionary& dict) {
  if (opt.positions.empty()) return sample_turns(games, dict, opt.seed);
  const std::vector<RecordedTurnRef> refs = read_recorded_turn_refs(opt.positions);
  *named = load_recorded_slogs(refs);
  return named_turns(refs, *named, dict);
}

void run(const Options& opt) {
  std::vector<std::vector<char>> slogs;
  if (opt.positions.empty()) {
    for (const std::filesystem::path& path :
         binlog::resolve_slog_inputs(opt.slog_dir, opt.slog_files))
      slogs.push_back(binlog::load_slog_input(path));
  }
  const std::vector<GameRef> games = games_of(slogs, opt.games);
  const Dictionary& dict = load_dictionary_or_throw();
  HastyEquity::ensure_initialized(Lexicon::instance().name());
  std::ofstream file;
  if (!opt.out.empty()) {
    file.open(opt.out);
    if (!file) throw util::CleanException("cannot write {}", opt.out);
  }
  std::ostream& out = opt.out.empty() ? std::cout : file;
  if (opt.measure == "moves") return measure_moves(games, dict, out);
  std::map<std::string, std::vector<char>> named;
  const std::vector<SampledTurn> turns = measured_turns(opt, games, &named, dict);
  if (opt.measure == "spread") return measure_spread(turns, opt, dict, out);
  if (opt.measure == "search") return measure_search(turns, opt, dict, out);
  if (opt.measure == "prefilter") return measure_prefilter(turns, opt, dict, out);
  if (opt.measure == "decision") return measure_decision(turns, opt, dict, out);
  measure_throughput(turns, opt, dict, out);
}

}  // namespace
}  // namespace scribblez

int main(int argc, char** argv) {
  using namespace scribblez;
  try {
    Options opt;
    boost::program_options::options_description desc("search_budget_tool options");
    add_options(desc, opt);
    Lexicon::instance().add_options(desc);
    util::parse_command_line(argc, argv, desc);
    validate(opt);
    util::set_worker_count(opt.threads);
    run(opt);
    return 0;
  } catch (...) {
    return util::main_exit_code();
  }
}
