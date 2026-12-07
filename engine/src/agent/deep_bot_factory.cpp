// DeepBot's command-line construction and backend: the only part that reaches
// CUDA and TensorRT (the value network and the rack inference model), so
// deep_bot.cpp's unit tests can inject the CPU reference instead.

#include "agent/agent_options.h"
#include "agent/deep_bot.h"
#include "belief/served_rack_model.h"
#include "gpu/rollout_backend.h"
#include "lexicon/hasty_equity.h"
#include "lexicon/lexicon.h"
#include "sim/monte_carlo_leaf_values.h"
#include "util/exception.h"
#include "util/seed_producer.h"

#include <boost/program_options.hpp>

#include <memory>
#include <string>
#include <utility>

namespace scribblez {

namespace {

namespace po = boost::program_options;

po::options_description deepbot_options(DeepBot::Params& p) {
  po::options_description desc("deepbot options");
  desc.add_options()  //
    ("value-model", po::value<std::string>(&p.value_model),
     "the value network (a value_net ONNX export); 'synthetic' for the CPU reference's "
     "logistic leaf (tests); 'monte-carlo' for the network's target computed by playouts, what "
     "a perfect network would predict, one playout per opponent leave drawn")  //
    ("value-precision",
     po::value<std::string>(&p.value_precision)->default_value(p.value_precision),
     "TensorRT precision for the value network: fp32, fp16 or bf16")  //
    ("value-rows", po::value<int>(&p.value_rows)->default_value(p.value_rows),
     "rows per value network call; the games' leaves are gathered into calls this large")  //
    ("rack-inference", po::value<std::string>(&p.rack_inference),
     "the rack inference model (ONNX) the opponent's leaves are drawn from")  //
    ("candidates", po::value<int>(&p.candidates)->default_value(p.candidates),
     "HastyBot's best moves by static equity that the value network values; 0 for every "
     "legal move")  //
    ("belief-mode", po::bool_switch(&p.belief_mode),
     "value each candidate once, the value network reading the rack inference model's belief "
     "about the opponent's leave, rather than over --opp-leaves drawn leaves")  //
    ("opp-leaves", po::value<int>(&p.opp_leaves)->default_value(p.opp_leaves),
     "the opponent's leaves each candidate is valued over, outside belief mode")  //
    ("explore-moves", po::value<int>(&p.explore_moves)->default_value(p.explore_moves),
     "a random opening's exploratory move: among this many of the best values")  //
    ("explore-temperature",
     po::value<double>(&p.explore_temperature)->default_value(p.explore_temperature),
     "a random opening's exploratory move: the temperature, in win probability")  //
    ("prefilter-probability",
     po::value<double>(&p.prefilter_probability)->default_value(p.prefilter_probability),
     "the share of turns the prefilter research tests, valuing every legal move "
     "(the .prefilter sidecar)")  //
    ("prefilter-keep-k", po::value<int>(&p.prefilter_keep_k)->default_value(p.prefilter_keep_k),
     "a test whose best ranks beyond this in static equity keeps its game in the "
     "prefilter_misses .slog")  //
    ("search", po::bool_switch(&p.search),
     "play the best of the labeled-turn search over the best values, rather than the best "
     "value; needs --belief-mode")  //
    ("seed", po::value<uint64_t>(&p.seed),
     "the leaves' quantile jitter and the search's deals (default: SeedProducer)");
  desc.add(labeled_search_options(p.search_params));
  return desc;
}

void validate(const DeepBot::Params& p) {
  if (p.value_model.empty()) throw util::CleanException("deepbot: --value-model is required");
  if (p.rack_inference.empty()) throw util::CleanException("deepbot: --rack-inference is required");
  if (p.candidates < 0) throw util::CleanException("deepbot: --candidates must be 0 or more");
  if (p.opp_leaves < 1) throw util::CleanException("deepbot: --opp-leaves must be positive");
  if (p.explore_moves < 1) throw util::CleanException("deepbot: --explore-moves must be positive");
  if (!(p.explore_temperature > 0))
    throw util::CleanException("deepbot: --explore-temperature must be positive");
  if (p.prefilter_probability < 0 || p.prefilter_probability > 1)
    throw util::CleanException("deepbot: --prefilter-probability must be in [0, 1]");
  if (p.prefilter_keep_k < 1)
    throw util::CleanException("deepbot: --prefilter-keep-k must be positive");
  if (p.search && !p.belief_mode)
    throw util::CleanException("deepbot: --search needs --belief-mode");
  p.search_params.validate();
}

// The value network the factory serves, or the playouts that stand in for it.
std::shared_ptr<LeafValues> leaf_values(const DeepBot::Params& p) {
  if (p.value_model == DeepBot::kMonteCarloLeaf)
    return std::make_shared<MonteCarloLeafValues>(load_dictionary_or_throw());
  RolloutBackend rollouts;
  rollouts.backend = p.value_model == RolloutBackend::kSyntheticLeaf ? "cpu" : "gpu";
  rollouts.value_model = p.value_model;
  rollouts.value_precision = p.value_precision;
  rollouts.value_rows = p.value_rows;
  rollouts.validate();
  return rollouts.shared(load_dictionary_or_throw());
}

DeepBot::Backend make_backend(const DeepBot::Params& p) {
  belief::AgentRackModel leave =
    belief::agent_rack_model(p.rack_inference, HastyEquity::instance().leave_values());
  return {
    .values = leaf_values(p), .predict = std::move(leave.predict), .table = std::move(leave.table)};
}

}  // namespace

DeepBot::DeepBot(const Params& params) : DeepBot(params, make_backend(params)) {}

DeepBot::Params DeepBot::parse_params(const std::vector<std::string>& tokens, int thread_id,
                                      const std::string& name,
                                      boost::program_options::options_description& extra,
                                      const char* type_label) {
  Params p{.thread_id = thread_id, .name = name};
  po::options_description desc = deepbot_options(p);
  desc.add(extra);
  bool have_seed = false;
  try {
    po::variables_map vm;
    po::store(po::command_line_parser(tokens).options(desc).run(), vm);
    po::notify(vm);
    have_seed = vm.count("seed") > 0;
  } catch (const std::exception& e) {
    throw util::CleanException("bad --type={} options: {}", type_label, e.what());
  }
  if (!have_seed) p.seed = SeedProducer::instance().next();
  validate(p);
  // The equity tables must not load concurrently with queries (hasty_equity.h).
  HastyEquity::ensure_initialized(Lexicon::instance().name());
  return p;
}

std::unique_ptr<DeepBot> DeepBot::from_spec(const std::vector<std::string>& tokens, int thread_id,
                                            const std::string& name) {
  po::options_description no_extra;
  return std::make_unique<DeepBot>(parse_params(tokens, thread_id, name, no_extra, kType));
}

std::string DeepBot::options_help() {
  Params defaults;  // binding targets; only the defaults are read
  return agent_options_help(
    "  DeepBot: the value network as a player. Values HastyBot's best moves by\n"
    "  static equity (or every legal move) at the position after each, over the opponent's\n"
    "  leaves drawn from the rack inference model's belief or under that belief itself\n"
    "  (--belief-mode), and plays the best; with --search, the best of a search that plays\n"
    "  the best values' candidates a few greedy plies on over deals drawn from the belief.\n"
    "  Hidden leaves only; deepbot-endgame solves the endgame.\n",
    deepbot_options(defaults));
}

}  // namespace scribblez
