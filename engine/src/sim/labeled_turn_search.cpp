#include "sim/labeled_turn_search.h"

#include "belief/leave_draws.h"
#include "belief/leave_summary.h"
#include "belief/reply_query.h"
#include "sim/candidate_race.h"
#include "sim/hasty_rollout_task.h"
#include "sim/sim_runner.h"
#include "util/exception.h"
#include "util/math.h"
#include "util/work_pool.h"

#include <boost/program_options.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <utility>

namespace scribblez {

namespace {

// The most leaves one call of the value network is asked about: each holds a board
// (~6 KB), as for DeepBot (DeepBot::kLeavesPerCall).
constexpr size_t kLeavesPerCall = 16384;

// One deal of one candidate, ply by ply. Player 0 is the mover at the root.
struct Line {
  size_t candidate = 0;
  uint32_t deal = 0;
  RolloutState st{};
  // The mover's, through the line's moves; kept only when it moves again.
  belief::LeaveHistoryRecorder recorder{};
  // The opponent's view of the mover's last move, for its next ply.
  std::shared_ptr<const belief::ReplyView> view{};
  bool stopped = false;  // at its cutoff
  int cutoff_side = 0;   // the player who moved last at the cutoff
  Wld value{};           // from player 0's side, once valued

  // The ply under way: the mover's belief, its candidates and their leaves.
  belief::LeaveSummary belief{};
  std::vector<Move> moves{};
  std::vector<CpuLeaf> leaves{};
};

// What every line of the search reads.
struct Context {
  const SearchRoot& root;
  const LabeledSearchParams& params;
  const SearchBackend& backend;
  const Dictionary& dict;
  RolloutGroup group{};
  std::vector<Move> moves{};           // the candidates
  std::vector<RolloutStart> starts{};  // per candidate
  // The opponent's view of each candidate, for the first ply.
  std::vector<std::shared_ptr<const belief::ReplyView>> views{};
  int64_t leaf_evals = 0;
};

const Rack kHidden;

belief::LeaveSummary belief_of(const belief::LeaveQuery& q, const SearchBackend& backend) {
  const belief::ChooserBelief b = belief::chooser_belief(q, backend.predict, backend.table);
  return belief::summarize(q, b.params, b.sampler.get());
}

// `player`'s request in `st`, the bag not empty.
MoveRequest request_of(const RolloutState& st, int player, const Dictionary& dict) {
  return {st.board,
          dict,
          st.racks[size_t(player)],
          kHidden,
          st.scores[size_t(player)],
          st.scores[size_t(1 - player)],
          st.bag.remaining()};
}

// The opponent's view of `move`, which the mover, to move with `req`, is
// about to play after its moves `earlier` (LeaveHistoryRecorder::own_moves).
std::shared_ptr<const belief::ReplyView> reply_view(const MoveRequest& req, const Move& move,
                                                    std::span<const belief::ChooserMove> earlier) {
  const belief::ReplyPosition pos{.board = req.board,
                                  .chooser_rack = req.my_rack,
                                  .chooser_score = req.my_score,
                                  .opp_score = req.opp_score,
                                  .bag = req.bag_size,
                                  .earlier = earlier};
  return std::make_shared<const belief::ReplyView>(pos, move, req.dict);
}

// The opponent's leave in each deal, in a random order of the belief's
// stratified draws, so that a race's first deals are a sample of all of them.
std::vector<Rack> deal_leaves(const SearchRoot& root, const LabeledSearchParams& params,
                              const SearchBackend& backend, uint64_t seed) {
  if (!root.opp_has_moved) return std::vector<Rack>(size_t(params.deals));
  const belief::ChooserBelief b =
    belief::chooser_belief(root.query, backend.predict, backend.table);
  std::vector<Rack> out =
    belief::opp_leave_draws(root.query, b.sampler.get(), params.deals, util::splitmix64(seed));
  std::mt19937_64 rng(util::splitmix64(seed + 1));
  std::shuffle(out.begin(), out.end(), rng);
  return out;
}

// Stops `line` right after a move by `side`, if it ended the game or emptied
// the bag.
void stop_if_over(Line& line, int side) {
  if (line.st.game_over) {
    line.stopped = true;
    line.cutoff_side = side;
    line.value = terminal_wld(line.st.scores[0] - line.st.scores[1]);
    return;
  }
  if (line.st.bag.remaining() > 0) return;
  line.stopped = true;
  line.cutoff_side = side;
}

Line start_line(const Context& ctx, size_t candidate, uint32_t deal) {
  Line line{.candidate = candidate, .deal = deal};
  const RolloutStart& start = ctx.starts[candidate];
  line.st = start_rollout(ctx.group, start, deal);
  // The leaves the cutoff reads: the mover's after its candidate, and the
  // opponent's that the deal seated.
  line.st.leaves = {start.leave, ctx.group.opp_leaves[deal]};
  line.view = ctx.views.empty() ? nullptr : ctx.views[candidate];
  if (ctx.params.plies >= 2) {
    line.recorder = ctx.root.recorder;
    line.recorder.observe(ctx.moves[candidate]);
  }
  stop_if_over(line, 0);
  return line;
}

// The mover's belief, candidates and their leaves at `line`'s ply by `mover`.
void prepare_ply(Line& line, int mover, const Context& ctx) {
  RolloutState& st = line.st;
  st.board.ensure_movegen_caches(ctx.dict);
  const MoveRequest req = request_of(st, mover, ctx.dict);
  const belief::LeaveQuery q =
    mover == 0 ? line.recorder.own_query(req) : line.view->query(st.racks[1]);
  line.belief = belief_of(q, ctx.backend);
  line.moves = equity_top_k(req, ctx.params.ply_moves);
  if (line.moves.empty()) line.moves.push_back(Move::pass());
  line.leaves.clear();
  // A lone candidate needs no value.
  if (line.moves.size() == 1) return;
  line.leaves.reserve(line.moves.size());
  for (const Move& m : line.moves) {
    const RolloutStart s =
      make_rollout_start(st.board, req.my_rack, req.my_score, req.opp_score, m, 0);
    line.leaves.push_back({s.board, {s.leave, Rack{}}, {s.my_score, s.opp_score}, &line.belief});
  }
}

// `line`'s ply by `mover`: the move its leaves' values `wld` rank best, the
// earliest on ties (the lone move where `wld` is empty), applied with what
// the next plies read, which `more` says there are.
void finish_ply(Line& line, int mover, std::span<const Wld> wld, bool more, const Context& ctx) {
  size_t best = 0;
  for (size_t i = 1; i < wld.size(); ++i)
    if (win_value(wld[i]) > win_value(wld[best])) best = i;
  const Move m = line.moves[best];
  line.moves.clear();
  line.leaves.clear();
  if (more && mover == 0)
    line.view = reply_view(request_of(line.st, 0, ctx.dict), m, line.recorder.own_moves(ctx.dict));
  if (more) line.recorder.observe(m);
  apply_ply(line.st, mover, m, ctx.group.seed, line.deal);
  stop_if_over(line, mover);
}

// One ply by `mover` for every line not stopped. Lines are taken a chunk at a
// time, so the leaves held stay bounded.
void play_ply(std::vector<Line>& lines, int mover, bool more, Context& ctx) {
  std::vector<Line*> open;
  for (Line& l : lines)
    if (!l.stopped) open.push_back(&l);
  const size_t per_chunk = std::max<size_t>(1, kLeavesPerCall / size_t(ctx.params.ply_moves));
  for (size_t first = 0; first < open.size(); first += per_chunk) {
    const std::span<Line* const> chunk =
      std::span(open).subspan(first, std::min(per_chunk, open.size() - first));
    util::parallel_for(chunk.size(), [&](size_t i) { prepare_ply(*chunk[i], mover, ctx); });
    std::vector<const CpuLeaf*> ptrs;
    for (const Line* l : chunk)
      for (const CpuLeaf& leaf : l->leaves) ptrs.push_back(&leaf);
    const std::vector<Wld> wld = ctx.backend.leaf.predict_wld(ptrs);
    ctx.leaf_evals += int64_t(ptrs.size());
    std::vector<size_t> offset(chunk.size() + 1, 0);
    for (size_t i = 0; i < chunk.size(); ++i) offset[i + 1] = offset[i] + chunk[i]->leaves.size();
    util::parallel_for(chunk.size(), [&](size_t i) {
      finish_ply(*chunk[i], mover, std::span(wld).subspan(offset[i], offset[i + 1] - offset[i]),
                 more, ctx);
    });
  }
}

// The known-mode leaf at `line`'s cutoff, from the side of the player who
// moved last.
CpuLeaf cutoff_leaf(const Line& line) {
  const int p = line.cutoff_side;
  const RolloutState& st = line.st;
  return {st.board,
          {st.leaves[size_t(p)], st.leaves[size_t(1 - p)]},
          {st.scores[size_t(p)], st.scores[size_t(1 - p)]}};
}

// Values every line at its cutoff, from player 0's side: the value network's, but
// where the game ended, the exact result stop_if_over set.
void value_cutoffs(std::vector<Line>& lines, Context& ctx) {
  std::vector<Line*> open;
  for (Line& l : lines)
    if (!l.st.game_over) open.push_back(&l);
  for (size_t first = 0; first < open.size(); first += kLeavesPerCall) {
    const size_t n = std::min(kLeavesPerCall, open.size() - first);
    std::vector<CpuLeaf> leaves(n);
    util::parallel_for(n, [&](size_t i) { leaves[i] = cutoff_leaf(*open[first + i]); });
    std::vector<const CpuLeaf*> ptrs;
    for (const CpuLeaf& leaf : leaves) ptrs.push_back(&leaf);
    const std::vector<Wld> wld = ctx.backend.leaf.predict_wld(ptrs);
    ctx.leaf_evals += int64_t(n);
    for (size_t i = 0; i < n; ++i) {
      Line& l = *open[first + i];
      l.value = l.cutoff_side == 0 ? wld[i] : Wld{wld[i][2], wld[i][1], wld[i][0]};
    }
  }
}

// Plays deals [first, last) of each candidate of `alive` to their cutoffs and
// returns their lines, valued.
std::vector<Line> play_deals(const std::vector<size_t>& alive, uint32_t first, uint32_t last,
                             Context& ctx) {
  std::vector<Line> lines(alive.size() * (last - first));
  util::parallel_for(lines.size(), [&](size_t k) {
    lines[k] = start_line(ctx, alive[k / (last - first)], first + uint32_t(k % (last - first)));
  });
  for (int ply = 0; ply < ctx.params.plies; ++ply)
    play_ply(lines, ply % 2 == 0 ? 1 : 0, ply + 1 < ctx.params.plies, ctx);
  // The rest stop after the last ply.
  for (Line& l : lines) {
    if (l.stopped) continue;
    l.stopped = true;
    l.cutoff_side = ctx.params.plies % 2 == 0 ? 0 : 1;
  }
  value_cutoffs(lines, ctx);
  return lines;
}

// The candidates: the best `params.candidates` of `greedy` by value, the
// earlier on ties, in that order.
std::vector<CandidateValue> best_of(const std::vector<CandidateValue>& greedy, int count) {
  std::vector<size_t> order(greedy.size());
  std::iota(order.begin(), order.end(), size_t(0));
  std::stable_sort(order.begin(), order.end(),
                   [&](size_t a, size_t b) { return greedy[a].value > greedy[b].value; });
  order.resize(std::min(order.size(), size_t(count)));
  std::vector<CandidateValue> out;
  for (size_t i : order) out.push_back(greedy[i]);
  return out;
}

Context make_context(const SearchRoot& root, const std::vector<CandidateValue>& cands,
                     const LabeledSearchParams& params, const SearchBackend& backend,
                     uint64_t seed) {
  const MoveRequest& req = root.req;
  Context ctx{.root = root, .params = params, .backend = backend, .dict = req.dict};
  req.board.ensure_movegen_caches(req.dict);
  ctx.group = make_rollout_group(req.board, req.my_rack, seed);
  ctx.group.opp_leaves = deal_leaves(root, params, backend, seed);
  for (const CandidateValue& c : cands) {
    ctx.moves.push_back(c.move);
    ctx.starts.push_back(
      make_rollout_start(req.board, req.my_rack, req.my_score, req.opp_score, c.move, 0));
  }
  if (params.plies >= 1) {
    belief::LeaveHistoryRecorder recorder = root.recorder;
    const std::vector<belief::ChooserMove> earlier = recorder.own_moves(req.dict);
    ctx.views.resize(cands.size());
    util::parallel_for(cands.size(),
                       [&](size_t c) { ctx.views[c] = reply_view(req, cands[c].move, earlier); });
  }
  return ctx;
}

// The race's looks: `first_deals`, doubling, below `deals`.
std::vector<uint32_t> looks(const LabeledSearchParams& params) {
  std::vector<uint32_t> out;
  for (int d = params.first_deals; d < params.deals; d *= 2) out.push_back(uint32_t(d));
  return out;
}

Rollout as_rollout(const Wld& w) { return {.p_win = w[0], .p_draw = w[1], .p_loss = w[2]}; }

// The mean win value of each of `alive` over its first `deals` deals.
std::vector<double> raw_means(std::span<const SearchedCandidate> candidates,
                              std::span<const size_t> alive, size_t deals) {
  std::vector<double> out;
  for (const size_t c : alive) {
    double sum = 0;
    for (size_t j = 0; j < deals; ++j) sum += win_value(candidates[c].deals[j]);
    out.push_back(sum / double(deals));
  }
  return out;
}

// sigma^2, a deal's own noise in a candidate's value: the spread of `alive`'s
// win values about each deal's mean over them, which removes the deal's luck
// common to every candidate, scaled by C / (C - 1) for that mean's share.
double deal_noise(std::span<const SearchedCandidate> candidates, std::span<const size_t> alive,
                  size_t deals) {
  const size_t n = alive.size();
  if (n < 2 || deals < 2) return 0;
  std::vector<double> deal_mean(deals, 0.0);
  for (const size_t c : alive)
    for (size_t j = 0; j < deals; ++j)
      deal_mean[j] += win_value(candidates[c].deals[j]) / double(n);
  double sum = 0;
  for (const size_t c : alive) {
    double mean = 0;
    for (size_t j = 0; j < deals; ++j) mean += win_value(candidates[c].deals[j]) - deal_mean[j];
    mean /= double(deals);
    for (size_t j = 0; j < deals; ++j) {
      const double r = win_value(candidates[c].deals[j]) - deal_mean[j] - mean;
      sum += r * r;
    }
  }
  return sum / double(n * (deals - 1)) * double(n) / double(n - 1);
}

// The index in `alive` of the greatest of `values`, the earlier on ties.
size_t argmax(const std::vector<double>& values) {
  return size_t(std::max_element(values.begin(), values.end()) - values.begin());
}

// Stops the `alive` candidates, all with `deals` deals, whose posterior mean
// is more than `sigmas` standard deviations of a difference below the
// leader's.
void stop_the_beaten_posterior(std::span<const SearchedCandidate> candidates, size_t deals,
                               double tau, double sigmas, std::vector<size_t>* alive) {
  const DealPosterior post = deal_posterior(candidates, *alive, deals, tau);
  const double lead = post.mean[argmax(post.mean)];
  const double margin = sigmas * std::sqrt(2.0) * post.sd;
  std::vector<size_t> kept;
  for (size_t i = 0; i < alive->size(); ++i)
    if (post.mean[i] + margin >= lead) kept.push_back((*alive)[i]);
  *alive = std::move(kept);
}

}  // namespace

DealPosterior deal_posterior(std::span<const SearchedCandidate> candidates,
                             std::span<const size_t> alive, size_t deals, double tau) {
  const std::vector<double> raw = raw_means(candidates, alive, deals);
  const double noise = deal_noise(candidates, alive, deals) / double(deals);
  const double prior = tau * tau;
  // The share of a candidate's value its deals decide: all of it where they
  // show no noise of their own, as when every line ended alike or there is a
  // single deal.
  const double w = noise > 0 ? prior / (prior + noise) : 1.0;
  DealPosterior out{.mean = {}, .sd = std::sqrt(w * noise)};
  for (size_t i = 0; i < alive.size(); ++i) {
    const double greedy = candidates[alive[i]].greedy;
    out.mean.push_back(greedy + w * (raw[i] - greedy));
  }
  return out;
}

void LabeledSearchParams::validate() const {
  if (candidates < 1) throw util::CleanException("search: candidates must be positive");
  if (deals < 1 || first_deals < 1 || first_deals > deals)
    throw util::CleanException("search: need 1 <= first_deals <= deals");
  if (plies < 0) throw util::CleanException("search: plies must be 0 or more");
  if (ply_moves < 1) throw util::CleanException("search: ply_moves must be positive");
  if (prior_tau.size() != 1 && prior_tau.size() != 3)
    throw util::CleanException("search: prior_tau takes one value or three");
  for (const double tau : prior_tau)
    if (!(tau >= 0)) throw util::CleanException("search: prior_tau must be 0 or more");
}

double LabeledSearchParams::tau_at(int bag) const {
  if (prior_tau.size() == 1) return prior_tau[0];
  return prior_tau[bag >= 50 ? 0 : bag >= 20 ? 1 : 2];
}

boost::program_options::options_description labeled_search_options(LabeledSearchParams& p) {
  namespace po = boost::program_options;
  po::options_description desc("labeled-turn search");
  desc.add_options()  //
    ("search-candidates", po::value<int>(&p.candidates)->default_value(p.candidates),
     "the greedy turn's best moves the search values")  //
    ("search-deals", po::value<int>(&p.deals)->default_value(p.deals),
     "the most deals a candidate gets")  //
    ("first-deals", po::value<int>(&p.first_deals)->default_value(p.first_deals),
     "every candidate's deals before the race's first look")  //
    ("search-plies", po::value<int>(&p.plies)->default_value(p.plies),
     "greedy plies before the known-mode cutoff")  //
    ("ply-moves", po::value<int>(&p.ply_moves)->default_value(p.ply_moves),
     "static equity's best moves a ply's mover values")  //
    ("race-sigmas", po::value<double>(&p.race_sigmas)->default_value(p.race_sigmas),
     "standard errors of a difference below the leader that stop a candidate")  //
    ("prior-tau",
     po::value<std::vector<double>>(&p.prior_tau)
       ->multitoken()
       ->default_value(p.prior_tau, std::format("{} {} {}", LabeledSearchParams::kPriorTau[0],
                                                LabeledSearchParams::kPriorTau[1],
                                                LabeledSearchParams::kPriorTau[2])),
     "the spread of a candidate's searched value about its greedy value, the prior's: one "
     "value, or three for a bag of 50 or more tiles, 20 to 49 and fewer; 0 picks by the "
     "deals' raw means");
  return desc;
}

double SearchedCandidate::value() const {
  double sum = 0;
  for (const Wld& w : deals) sum += win_value(w);
  return deals.empty() ? 0.0 : sum / double(deals.size());
}

LabeledSearch search_labeled_turn(const SearchRoot& root, const std::vector<CandidateValue>& greedy,
                                  const LabeledSearchParams& params, const SearchBackend& backend,
                                  uint64_t seed) {
  params.validate();
  if (root.req.bag_size == 0) throw util::Exception("search: the bag is empty");
  if (greedy.empty()) throw util::Exception("search: no candidates");
  const std::vector<CandidateValue> cands = best_of(greedy, params.candidates);
  Context ctx = make_context(root, cands, params, backend, seed);
  LabeledSearch out{.params = params, .legal = int(greedy.size())};
  for (const CandidateValue& c : cands)
    out.candidates.push_back({.move = c.move, .greedy = c.value, .deals = {}});
  out.group = ctx.group;
  out.starts = ctx.starts;

  const double tau = params.tau_at(root.req.bag_size);
  CandidateRollouts rollouts(cands.size());
  std::vector<size_t> alive(cands.size());
  std::iota(alive.begin(), alive.end(), size_t(0));
  const std::vector<char> keep(cands.size(), 0);
  uint32_t done = 0;
  std::vector<uint32_t> stops = looks(params);
  stops.push_back(uint32_t(params.deals));
  for (const uint32_t next : stops) {
    if (done > 0 && tau > 0)
      stop_the_beaten_posterior(out.candidates, done, tau, params.race_sigmas, &alive);
    else if (done > 0)
      stop_the_beaten(rollouts, params.race_sigmas, keep, &alive);
    for (const Line& l : play_deals(alive, done, next, ctx)) {
      out.candidates[l.candidate].deals.push_back(l.value);
      rollouts[l.candidate].push_back(as_rollout(l.value));
    }
    done = next;
  }
  out.raw_best = alive[argmax(raw_means(out.candidates, alive, done))];
  out.best =
    tau > 0 ? alive[argmax(deal_posterior(out.candidates, alive, done, tau).mean)] : out.raw_best;
  out.leaf_evals = ctx.leaf_evals;
  return out;
}

}  // namespace scribblez
