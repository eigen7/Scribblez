// action_value_sidecar_tool: writes the .actionvalues sidecar
// (data/action_value_log.h) beside each .slog, the action-value network's
// labels (training/action_value_labels.h): at --turns-per-game turns of each
// game, every legal move valued by --value-model in belief mode, under the
// belief the .slog's .belief sidecar holds. Each .slog's .belief sidecar must be
// in place (belief_sidecar_tool, or a deep_bot generator's).
//
//   action_value_sidecar_tool --slog-dir gen/ --value-model value.onnx --turns-per-game 4
//
// Every input gets a fresh sidecar, replacing any already there. The value
// network runs through TensorRT, so the tool needs a GPU; --backend cpu with
// --value-model synthetic values the moves by a stand-in, for tests.

#include "data/action_value_log.h"
#include "data/belief_log.h"
#include "data/binary_log.h"
#include "data/slog_sampling.h"
#include "gpu/rollout_backend.h"
#include "lexicon/dictionary.h"
#include "lexicon/hasty_equity.h"
#include "lexicon/lexicon.h"
#include "nn/onnx_metadata.h"
#include "training/action_value_labels.h"
#include "util/exception.h"
#include "util/io.h"
#include "util/misc.h"
#include "util/work_pool.h"

#include <boost/program_options.hpp>

#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace scribblez;

struct Options {
  std::string slog_dir;
  std::vector<std::string> slog_files;
  RolloutBackend backend;
  ActionValueLabelParams labels;
  int threads = util::default_thread_count();
};

// The labels' value network, as the sidecar names it.
nn::ModelIdentity value_identity(const RolloutBackend& backend) {
  if (backend.value_model == RolloutBackend::kSyntheticLeaf) return {"", "synthetic", -1, 0};
  return nn::read_model_identity(backend.value_model, "value_net_format_version");
}

}  // namespace

int main(int argc, char** argv) {
  namespace po = boost::program_options;
  try {
    Options opt;
    po::options_description desc("action_value_sidecar_tool options");
    desc.add_options()("help,h", "show this help and exit")(
      "slog-dir", po::value<std::string>(&opt.slog_dir),
      "directory of .slog files; each gets a .actionvalues sidecar")(
      "slog-file", po::value<std::vector<std::string>>(&opt.slog_files),
      "explicit .slog file to process (repeatable; overrides --slog-dir)")(
      "value-model", po::value<std::string>(&opt.backend.value_model)->required(),
      "the value network (ONNX) the moves are valued by")(
      "value-precision",
      po::value<std::string>(&opt.backend.value_precision)->default_value("fp16"),
      "the value network's TensorRT precision")(
      "backend", po::value<std::string>(&opt.backend.backend)->default_value("gpu"),
      "gpu, or cpu with --value-model synthetic (tests)")(
      "turns-per-game", po::value<int>(&opt.labels.turns_per_game)->default_value(4),
      "turns labeled per game, drawn from those its .belief covers")(
      "seed", po::value<uint64_t>(&opt.labels.seed)->default_value(0), "draws the turns")(
      "threads", po::value<int>(&opt.threads)->default_value(opt.threads), "parallel workers");
    Lexicon::instance().add_options(desc);
    util::parse_command_line(argc, argv, desc);
    if (opt.labels.turns_per_game < 1) throw util::CleanException("--turns-per-game must be >= 1");
    opt.backend.validate();
    util::set_worker_count(opt.threads);

    const Dictionary& dict = load_dictionary_or_throw();
    HastyEquity::ensure_initialized(Lexicon::instance().name());
    const std::string& leave_hash = HastyEquity::instance().leave_values().content_hash();
    const std::unique_ptr<RolloutValues> values = opt.backend.make(dict);
    const nn::ModelIdentity model = value_identity(opt.backend);
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t games = 0;
    for (const std::filesystem::path& path :
         binlog::resolve_slog_inputs(opt.slog_dir, opt.slog_files)) {
      const std::vector<char> slog = binlog::load_slog_input(path);
      const BeliefSidecar belief(belief_path_of(path.string()), slog.data(), leave_hash);
      write_action_value_labels(slog, path.string(), belief, dict, *values, model, opt.labels,
                                action_value_path_of(path.string()));
      games += reinterpret_cast<const binlog::FileHeader*>(slog.data())->num_games;
      std::cerr << "actionvalues: " << path.filename().string() << "\n";
    }
    const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "actionvalues: " << games << " games in " << secs << " s, " << opt.threads
              << " threads\n";
    return 0;
  } catch (...) {
    return util::main_exit_code();
  }
}
