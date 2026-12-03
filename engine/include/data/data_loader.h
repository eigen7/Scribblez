#pragma once

// Multithreaded loader that streams training rows decoded from .slog files into
// a caller-provided float buffer.
//
// Register files with add_file(), then alternate epoch_start() with
// load_batch() until load_batch() returns 0. Files may be added between epochs
// as self-play produces them.
//
// epoch_start() picks the epoch's rows and shuffles them once, globally and
// deterministically, so each batch draws from the whole epoch rather than from
// one file's games. File bodies load on demand: for each batch, a background
// prefetch loop loads the files it needs, keeping resident bytes within the
// memory budget where it can, and files the batch does not need are evicted.
//
// A kPositionEval row is input_floats(spec) input floats followed by the label
// block defined in training/training_targets.h; the other tasks' rows use
// their own layouts (BlockDecoder::row_floats_for).
//
// The inner classes follow AlphaZeroArcade's DataLoader design:
//
//   DataFile        one registered .slog file and its in-memory body
//   WorkUnit        the rows of one batch that come from one file
//   ThreadTable     pool of free thread IDs with blocking allocation
//   PrefetchThread  loads one DataFile at a time on request
//   FileManager     owns the DataFiles; drives prefetching and eviction
//   WorkerThread    decodes WorkUnits with its own BlockDecoder
//   WorkManager     hands WorkUnits to the WorkerThreads
//   SamplingManager builds the shuffled epoch plan and slices it into batches

#include "data/belief_log.h"
#include "data/block_decoder.h"
#include "data/forgone_play_log.h"
#include "data/label_log.h"
#include "encoding/input_encoder.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace scribblez {
namespace binlog {

// The (game, turn) within one .slog file that a flat row index stands for.
struct GameTurn {
  uint32_t game_idx;
  uint16_t turn_idx;
};

class DataLoader {
 public:
  struct Params {
    // spec.dict is required and must outlive the loader. `task` fixes both the
    // row layout and which of a game's turns become rows (see DecodeTask).
    InputEncodingSpec spec{nullptr};
    DecodeTask task = DecodeTask::kPositionEval;
    int64_t memory_budget = 256LL * 1024 * 1024;  // bytes of resident file bodies
    int num_worker_threads = 4;
    int num_prefetch_threads = 2;
    // A task with a belief mode (BlockDecoder::has_belief_mode): register each
    // file's .belief sidecar, which an epoch's belief_fraction needs. Its leave
    // values are HastyEquity's, which must be initialized.
    bool read_beliefs = false;
    // kLeafEval: register each file's .labels sidecar, where it has one, and
    // its searched rows (BlockDecoder::decode_searched), whose belief-mode
    // rows read the .belief sidecar, so read_beliefs is required too.
    bool read_labels = false;
  };

  explicit DataLoader(const Params& params);
  ~DataLoader();

  DataLoader(const DataLoader&) = delete;
  DataLoader& operator=(const DataLoader&) = delete;

  // `file_size` must be the file's size on disk. The row count is read from the file's own header;
  // `num_games` serves only as a fallback game count (one row per game) if
  // that header cannot be read. Throws util::Exception if a sidecar the rows
  // read (the .forgone, BlockDecoder::reads_forgone; the .belief,
  // Params::read_beliefs) is missing or does not match the file.
  void add_file(const std::string& path, int64_t num_games, int64_t file_size);

  // Totals across all registered files.
  int64_t num_positions() const;
  int num_files() const;

  int64_t resident_bytes() const;

  struct EpochConfig {
    int batch_size = 256;
    bool post_move = true;       // kPositionEval: encode the position after the move
    bool apply_symmetry = true;  // transpose each row with probability 1/2
    uint64_t seed = 42;

    // Per-game turn subsampling. 0 trains on every eligible turn of every game.
    // k > 0 takes k turns per game (at most its eligible-turn count), so at
    // k == 1 no two rows of an epoch share a game. Each game has a fixed
    // pseudo-random ordering of its turns, seeded by file path and game index
    // and independent of `seed`; epoch `epoch_index` takes the k-long window at
    // epoch_index * k. Successive epochs therefore see distinct turns until the
    // ordering wraps.
    int turns_per_game = 0;
    int epoch_index = 0;
    // Leave inference: hide the observer's private history
    // (LeaveHistory::hide_private) in each row with this probability, so the
    // model also learns to read a row whose observer's past is unknown.
    double hide_private_fraction = 0.0;
    // A task with a belief mode: put each row in belief mode
    // (RowAugment::opp_leave) with this probability. Needs
    // Params::read_beliefs.
    double belief_fraction = 0.0;
    // Params::read_labels: the searched rows of each labeled turn this epoch
    // takes, when it takes turns_per_game turns per game (every searched row
    // otherwise), each in belief mode at belief_fraction: a candidate's
    // belief-mode row, else one of its deals' known-mode rows. Each labeled
    // turn has a fixed pseudo-random ordering of each kind, which epochs walk
    // as they walk a game's turns.
    int rows_per_labeled_turn = 0;
    // The game's result's share of the value target of the belief-mode row of
    // the move the game played (BlockDecoder::decode_searched).
    double result_mix = 0.0;
  };

  // Returns the number of full batches in the epoch. A final partial batch, if
  // any, comes on top of those. Throws util::Exception for a belief_fraction
  // without Params::read_beliefs, rows_per_labeled_turn without
  // Params::read_labels, or a result_mix outside [0, 1].
  int epoch_start(const EpochConfig& config);

  // Returns the number of rows written: batch_size, fewer on the final batch,
  // 0 once the epoch is exhausted. `output` needs room for
  // batch_size * row_size_floats() floats. Throws if a file body cannot be read.
  int load_batch(float* output);

  int row_size_floats() const { return BlockDecoder::row_floats_for(params_.task, params_.spec); }
  int input_size_floats() const {
    return BlockDecoder::input_floats_for(params_.task, params_.spec);
  }
  int label_size_floats() const { return BlockDecoder::label_floats_for(params_.task); }

  // One registered .slog file and, while loaded, its in-memory body.
  //
  // A file's "positions" are its training rows: first one per included turn of
  // each game (BlockDecoder::row_turns says which turns `task` includes), then
  // its labeled turns' searched rows, each turn's candidates' belief-mode rows
  // and then their deals' known-mode rows, candidate by candidate. The row
  // index is built at construction from the header, metadata table and
  // .labels sidecar, so an epoch can be planned before any body is loaded.
  // What each sidecar the rows read is checked against; null for a sidecar
  // they do not read.
  struct SidecarKeys {
    const std::string* forgone_lexicon = nullptr;      // a Dictionary::content_hash
    const std::string* belief_leave_values = nullptr;  // a LeaveValues::content_hash
    bool labels = false;  // the .labels sidecar, where the file has one
  };

  class DataFile {
   public:
    // Each sidecar `keys` names has its header checked here, so a missing or
    // mismatched one throws util::Exception on the registering thread, and it
    // loads and unloads with the body.
    DataFile(const std::string& path, int64_t num_games, int64_t file_size, DecodeTask task,
             const SidecarKeys& keys);
    ~DataFile();

    const std::string& path() const { return path_; }
    int64_t num_positions() const { return num_positions_; }
    // The rows of the games' turns, which come first.
    int64_t num_game_positions() const { return num_game_positions_; }
    // Bytes resident while loaded: the body and its sidecars.
    int64_t resident_size() const { return file_size_ + forgone_size_ + belief_size_; }
    bool is_loaded() const;

    // Blocking.
    void load();

    // Frees the buffer and returns the bytes freed, or 0 if it was not loaded.
    int64_t unload();

    // Blocks until a load attempt resolves, then returns the body, or nullptr
    // if the file (or a sidecar) could not be read.
    const char* buffer() const;

    // The loaded sidecars, null where rows do not read one. Valid while
    // buffer() is non-null.
    Sidecars sidecars() const { return {forgone_.get(), belief_.get()}; }

    GameTurn sample_to_game_turn(int64_t sample_index) const;

    int64_t num_games() const { return num_games_; }
    // The number of rows game `game` contributes.
    int turns_in_game(int64_t game) const {
      return cumulative_turns_[game + 1] - cumulative_turns_[game];
    }
    int64_t game_base(int64_t game) const { return cumulative_turns_[game]; }

    // A searched row: its labeled turn, candidate and deal (-1 in belief mode).
    struct SearchedRow {
      const LabelEntry* entry;
      int candidate;
      int deal;
    };
    // Row `local_pos`, at or past num_game_positions().
    SearchedRow searched_row(int64_t local_pos) const;
    // The labeled turns, kept resident from construction on.
    int64_t num_labeled_turns() const { return labels_ ? int64_t(labels_->entries().size()) : 0; }
    // Labeled turn `e`'s first row, its candidates' count (its belief-mode
    // rows, which come first) and its row count.
    int64_t labeled_turn_base(int64_t e) const { return num_game_positions_ + searched_cum_[e]; }
    int labeled_turn_candidates(int64_t e) const;
    int labeled_turn_rows(int64_t e) const { return int(searched_cum_[e + 1] - searched_cum_[e]); }

   private:
    // Checks each sidecar's header against the file's game table, and reads
    // the .labels sidecar.
    void check_sidecars(const std::vector<GameMetadata>& metas);
    // Indexes the labeled turns' searched rows.
    void index_searched_rows();
    // Loads the sidecars beside the body just read; false (logged) on failure.
    bool load_sidecars();

    std::string path_;
    int64_t num_positions_;
    int64_t file_size_;
    int64_t num_games_ = 0;
    SidecarKeys keys_;
    int64_t forgone_size_ = 0;
    int64_t belief_size_ = 0;
    std::unique_ptr<ForgoneSidecar> forgone_;
    std::unique_ptr<BeliefSidecar> belief_;
    std::unique_ptr<LabelSidecar> labels_;

    // cumulative_turns_[g] is game g's first row index; the extra last entry is
    // num_positions_.
    std::vector<int64_t> cumulative_turns_;

    // The turn that game g's first row stands for: its row_turns begin.
    std::vector<uint8_t> first_turns_;

    int64_t num_game_positions_ = 0;
    // searched_cum_[e] is labeled turn e's first searched row, counted from
    // num_game_positions_; the extra last entry is the searched row count.
    std::vector<int64_t> searched_cum_{0};

    mutable std::mutex mutex_;
    mutable std::condition_variable cv_;
    char* buffer_ = nullptr;
    // Set when the latest load() attempt failed, so buffer() can tell "failed"
    // from "not loaded yet" and return instead of waiting forever.
    bool load_failed_ = false;
  };

  // Records the first file whose body failed to load during a batch. The worker
  // that hits the failure records it and skips its rows; load_batch then throws
  // on the caller's thread.
  class LoadFailureLatch {
   public:
    void reset();
    void record(const std::string& path);
    bool failed() const;
    std::string path() const;

   private:
    mutable std::mutex mutex_;
    bool failed_ = false;
    std::string path_;
  };

  // The rows of one batch that come from one file. The three vectors are
  // parallel, one entry per row.
  struct WorkUnit {
    DataFile* file;
    std::vector<int64_t> local_positions;  // row index within the file
    std::vector<RowAugment> augments;
    std::vector<int> output_indices;  // row index within the batch
  };

  class ThreadTable {
   public:
    explicit ThreadTable(int n_threads);

    void mark_as_available(int id);

    // Blocks until a thread is available. Returns -1 if quitting.
    int allocate_thread();

    // Blocks until all threads are available, or quitting.
    void wait_until_all_available();

    void quit();

   private:
    mutable std::mutex mutex_;
    mutable std::condition_variable cv_;
    std::vector<int> available_ids_;
    int n_threads_;
    bool quitting_ = false;
  };

  class PrefetchThread {
   public:
    PrefetchThread(ThreadTable* table, int id);
    ~PrefetchThread();

    void quit();
    void schedule_prefetch(DataFile* file);

   private:
    void loop();

    ThreadTable* table_;
    int id_;

    mutable std::mutex mutex_;
    mutable std::condition_variable cv_;
    std::thread thread_;
    DataFile* file_ = nullptr;
    bool quitting_ = false;
  };

  class FileManager {
   public:
    // `keys` as for DataFile.
    FileManager(int64_t memory_budget, int num_prefetch_threads, DecodeTask task,
                const SidecarKeys& keys);
    ~FileManager();

    void append(const std::string& path, int64_t num_games, int64_t file_size);

    int64_t num_positions() const;
    int num_files() const;
    int64_t memory_usage() const;

    // Thread-safe.
    std::vector<DataFile*> snapshot_files() const;

    void add_to_unload_queue(DataFile* file);

    // Called once per batch before its WorkUnits are dispatched: evicts queued
    // files this batch does not need, queues the ones it needs that are not
    // loaded, and orders already-loaded files first so workers start at once.
    void prepare_work_units(std::deque<WorkUnit>& work_units);

    void reset_prefetch_loop();

   private:
    enum Instruction : int8_t { kUnload, kLoad, kWait, kQuit };

    Instruction get_next_instruction() const;
    void prefetch_loop();
    void exit_prefetch_loop();

    int64_t memory_budget_;
    DecodeTask task_;
    SidecarKeys keys_;

    mutable std::mutex mutex_;
    mutable std::condition_variable cv_;
    std::thread prefetch_loop_thread_;
    bool quitting_ = false;

    std::vector<PrefetchThread*> prefetch_threads_;
    ThreadTable thread_table_;

    std::deque<DataFile*> load_queue_;
    std::deque<DataFile*> unload_queue_;
    int active_file_count_ = 0;

    int64_t num_positions_ = 0;
    std::deque<DataFile*> all_files_;
    int64_t memory_usage_ = 0;
  };

  class WorkerThread {
   public:
    WorkerThread(FileManager* file_manager, ThreadTable* table, LoadFailureLatch* load_failure,
                 int id, const InputEncodingSpec& spec, DecodeTask task);
    ~WorkerThread();

    void quit();
    void schedule_work(WorkUnit unit, const EpochConfig& config, float* output);

   private:
    void loop();
    void do_work();

    FileManager* file_manager_;
    ThreadTable* table_;
    LoadFailureLatch* load_failure_;
    int id_;

    mutable std::mutex mutex_;
    mutable std::condition_variable cv_;
    std::thread thread_;
    WorkUnit unit_;
    EpochConfig config_;
    float* output_ = nullptr;
    bool quitting_ = false;
    bool has_work_ = false;

    BlockDecoder decoder_;
  };

  class WorkManager {
   public:
    WorkManager(FileManager* file_manager, LoadFailureLatch* load_failure, int num_threads,
                const InputEncodingSpec& spec, DecodeTask task);
    ~WorkManager();

    // Blocks until every unit is complete.
    void process(std::deque<WorkUnit>& work_units, const EpochConfig& config, float* output);

   private:
    std::vector<WorkerThread*> workers_;
    ThreadTable thread_table_;
  };

  class SamplingManager {
   public:
    void build_epoch(const std::vector<DataFile*>& files, const EpochConfig& config);

    // The rows in this batch, 0 once the epoch is exhausted.
    int next_batch(std::deque<WorkUnit>& work_units, const std::vector<DataFile*>& files);

    int64_t total_positions() const { return total_positions_; }

   private:
    struct EpochPosition {
      int file_idx;
      int64_t local_pos;
    };

    // Fill order_, grouped by file, with every row of every file or with
    // config.turns_per_game turns per game. build_epoch then shuffles it.
    void collect_full_order(const std::vector<DataFile*>& files);
    void collect_sampled_order(const std::vector<DataFile*>& files, const EpochConfig& config);

    // `n` is the game's row count and `base` its first row index.
    void append_game_turns(int file_idx, int64_t game, int n, int64_t base, uint64_t file_key,
                           int turns_per_game, int epoch_index);
    // Labeled turn `e` of file `f` (index `file_idx`)'s rows_per_labeled_turn
    // searched rows; see EpochConfig::rows_per_labeled_turn.
    void append_searched_rows(int file_idx, const DataFile& f, int64_t e, uint64_t file_key,
                              const EpochConfig& config);

    // Each row's augmentation: a transpose with probability 1/2 under
    // apply_symmetry, a hidden private history at hide_private_fraction, and
    // belief mode at belief_fraction.
    void build_augments(const EpochConfig& config);

    std::vector<EpochPosition> order_;
    std::vector<RowAugment> augments_;
    int64_t cursor_ = 0;
    int batch_size_ = 0;
    int64_t total_positions_ = 0;
  };

 private:
  Params params_;
  FileManager file_manager_;
  // Declared before work_manager_ so it outlives the worker threads that write
  // to it.
  LoadFailureLatch load_failure_;
  WorkManager work_manager_;
  SamplingManager sampling_manager_;

  std::mutex epoch_mu_;
  bool epoch_active_ = false;
  EpochConfig epoch_config_;
  std::vector<DataFile*> epoch_files_;  // snapshot taken by epoch_start
};

}  // namespace binlog
}  // namespace scribblez
