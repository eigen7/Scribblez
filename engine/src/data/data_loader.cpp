#include "data/data_loader.h"

#include "data/binary_log.h"
#include "data/block_decoder.h"
#include "lexicon/dictionary.h"
#include "lexicon/hasty_equity.h"
#include "lexicon/leave_values.h"
#include "util/assert.h"
#include "util/exception.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace scribblez {
namespace binlog {

namespace {

char* read_whole_file(const std::string& path, int64_t expected_size) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::cerr << "DataLoader: failed to open " << path << "\n";
    return nullptr;
  }
  char* buf = new char[expected_size];
  f.read(buf, expected_size);
  if (!f) {
    std::cerr << "DataLoader: short read on " << path << "\n";
    delete[] buf;
    return nullptr;
  }
  return buf;
}

// One row of a batch, tagged with its file so the batch can be grouped into
// per-file WorkUnits.
struct TaggedRow {
  int file_idx;
  int64_t local_pos;
  RowAugment augment;
  int output_idx;
};

bool by_file_idx(const TaggedRow& a, const TaggedRow& b) { return a.file_idx < b.file_idx; }

// The row index of one .slog file; see DataFile::cumulative_turns_ and
// first_turns_.
struct TurnIndex {
  std::vector<int64_t> cum;
  std::vector<uint8_t> first_turn;
  std::vector<GameMetadata> metas;  // empty if the table was unreadable
};

// Reads only the header and metadata table, counting each game's `task` rows
// (BlockDecoder::row_turns). If the header is unreadable,
// falls back to `num_games_fallback` games of one row each; if only the
// metadata table is unreadable, to one row per game.
TurnIndex read_turn_index(const std::string& path, int64_t& num_games, int64_t num_games_fallback,
                          DecodeTask task) {
  std::ifstream f(path, std::ios::binary);
  FileHeader hdr{};
  if (f && f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) && hdr.magic == kMagic) {
    num_games = hdr.num_games;
    std::vector<GameMetadata> metas(num_games);
    if (num_games == 0 || f.read(reinterpret_cast<char*>(metas.data()),
                                 std::streamsize(num_games) * sizeof(GameMetadata))) {
      TurnIndex idx;
      idx.cum.resize(size_t(num_games) + 1);
      idx.first_turn.resize(size_t(num_games));
      idx.cum[0] = 0;
      for (int64_t g = 0; g < num_games; ++g) {
        const EligibleSpan rows = BlockDecoder::row_turns(task, metas[g]);
        idx.cum[g + 1] = idx.cum[g] + int64_t(std::max(rows.end - rows.begin, 0));
        idx.first_turn[g] = uint8_t(rows.begin);
      }
      idx.metas = std::move(metas);
      return idx;
    }
    std::cerr << "DataLoader: could not read metadata table of " << path << "\n";
  } else {
    std::cerr << "DataLoader: could not read header of " << path << "; using caller count\n";
    num_games = num_games_fallback;
  }
  TurnIndex idx;
  idx.cum.resize(size_t(num_games) + 1);
  std::iota(idx.cum.begin(), idx.cum.end(), int64_t{0});
  idx.first_turn.assign(size_t(num_games), 0);
  return idx;
}

// What `params`' rows check their sidecars against.
DataLoader::SidecarKeys sidecar_keys(const DataLoader::Params& params) {
  DataLoader::SidecarKeys keys;
  if (BlockDecoder::reads_forgone(params.task))
    keys.forgone_lexicon = &params.spec.dict->content_hash();
  if (params.read_beliefs) {
    RELEASE_ASSERT(BlockDecoder::has_belief_mode(params.task),
                   "read_beliefs for a task without one");
    keys.belief_leave_values = &HastyEquity::instance().leave_values().content_hash();
  }
  if (params.read_labels) {
    RELEASE_ASSERT(params.task == DecodeTask::kLeafEval && params.read_beliefs,
                   "read_labels needs the leaf eval task and read_beliefs");
    keys.labels = true;
  }
  return keys;
}

}  // namespace

// ===========================================================================
// DataFile
// ===========================================================================

DataLoader::DataFile::DataFile(const std::string& path, int64_t num_games, int64_t file_size,
                               DecodeTask task, const SidecarKeys& keys)
    : path_(path), file_size_(file_size), keys_(keys) {
  TurnIndex idx = read_turn_index(path_, num_games_, num_games, task);
  cumulative_turns_ = std::move(idx.cum);
  first_turns_ = std::move(idx.first_turn);
  num_game_positions_ = cumulative_turns_.back();
  check_sidecars(idx.metas);
  index_searched_rows();
  num_positions_ = num_game_positions_ + searched_cum_.back();
}

void DataLoader::DataFile::check_sidecars(const std::vector<GameMetadata>& metas) {
  if (!keys_.forgone_lexicon && !keys_.belief_leave_values && !keys_.labels) return;
  if (metas.size() != size_t(num_games_)) {
    throw util::Exception("DataLoader: cannot read the game table of {}", path_);
  }
  const std::string binding = forgone_slog_binding(metas.data(), uint32_t(num_games_));
  if (keys_.forgone_lexicon) {
    const std::string sidecar = forgone_path_of(path_);
    validate_forgone_file(sidecar, uint32_t(num_games_), *keys_.forgone_lexicon, binding);
    forgone_size_ = int64_t(std::filesystem::file_size(sidecar));
  }
  if (keys_.belief_leave_values) {
    const std::string sidecar = belief_path_of(path_);
    validate_belief_file(sidecar, uint32_t(num_games_), *keys_.belief_leave_values, binding);
    belief_size_ = int64_t(std::filesystem::file_size(sidecar));
  }
  const std::string labels = labels_path_of(path_);
  if (keys_.labels && std::filesystem::exists(labels))
    labels_ = std::make_unique<LabelSidecar>(labels, uint32_t(num_games_), binding);
}

void DataLoader::DataFile::index_searched_rows() {
  if (!labels_) return;
  for (const LabelEntry& e : labels_->entries()) {
    int64_t rows = int64_t(e.search.candidates.size());
    for (const SearchedCandidate& c : e.search.candidates) rows += int64_t(c.deals.size());
    searched_cum_.push_back(searched_cum_.back() + rows);
  }
}

int DataLoader::DataFile::labeled_turn_candidates(int64_t e) const {
  return int(labels_->entries()[size_t(e)].search.candidates.size());
}

DataLoader::DataFile::SearchedRow DataLoader::DataFile::searched_row(int64_t local_pos) const {
  const int64_t r = local_pos - num_game_positions_;
  RELEASE_ASSERT(labels_ && r >= 0 && r < searched_cum_.back());
  // The labeled turn is the last e with searched_cum_[e] <= r.
  const auto it = std::upper_bound(searched_cum_.begin(), searched_cum_.end(), r);
  const size_t e = size_t(it - searched_cum_.begin()) - 1;
  const LabelEntry& entry = labels_->entries()[e];
  int64_t k = r - searched_cum_[e];
  const int64_t candidates = int64_t(entry.search.candidates.size());
  if (k < candidates) return {&entry, int(k), -1};
  k -= candidates;
  for (int c = 0;; ++c) {
    const int64_t deals = int64_t(entry.search.candidates[size_t(c)].deals.size());
    if (k < deals) return {&entry, c, int(k)};
    k -= deals;
  }
}

DataLoader::DataFile::~DataFile() { unload(); }

GameTurn DataLoader::DataFile::sample_to_game_turn(int64_t sample_index) const {
  // The game is the last g with cumulative_turns_[g] <= sample_index.
  auto it = std::upper_bound(cumulative_turns_.begin(), cumulative_turns_.end(), sample_index);
  int64_t g = (it - cumulative_turns_.begin()) - 1;
  int64_t turn = first_turns_[g] + (sample_index - cumulative_turns_[g]);
  return GameTurn{uint32_t(g), uint16_t(turn)};
}

bool DataLoader::DataFile::is_loaded() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return buffer_ != nullptr;
}

void DataLoader::DataFile::load() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (!buffer_) {
    buffer_ = read_whole_file(path_, file_size_);
    if (buffer_ && !load_sidecars()) {
      delete[] buffer_;
      buffer_ = nullptr;
    }
    // A later retry that succeeds clears the flag.
    load_failed_ = buffer_ == nullptr;
  }
  lock.unlock();
  cv_.notify_all();
}

bool DataLoader::DataFile::load_sidecars() {
  try {
    if (keys_.forgone_lexicon) {
      forgone_ =
        std::make_unique<ForgoneSidecar>(forgone_path_of(path_), buffer_, *keys_.forgone_lexicon);
    }
    if (keys_.belief_leave_values) {
      belief_ =
        std::make_unique<BeliefSidecar>(belief_path_of(path_), buffer_, *keys_.belief_leave_values);
    }
    return true;
  } catch (const std::exception& e) {
    std::cerr << "DataLoader: " << e.what() << "\n";
    return false;
  }
}

int64_t DataLoader::DataFile::unload() {
  std::unique_lock<std::mutex> lock(mutex_);
  if (!buffer_) return 0;
  delete[] buffer_;
  buffer_ = nullptr;
  forgone_.reset();
  belief_.reset();
  lock.unlock();
  cv_.notify_all();
  return resident_size();
}

const char* DataLoader::DataFile::buffer() const {
  std::unique_lock<std::mutex> lock(mutex_);
  // See load_failed_'s declaration for why this predicate cannot block forever.
  cv_.wait(lock, [this] { return buffer_ != nullptr || load_failed_; });
  return buffer_;
}

// ===========================================================================
// LoadFailureLatch
// ===========================================================================

void DataLoader::LoadFailureLatch::reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  failed_ = false;
  path_.clear();
}

void DataLoader::LoadFailureLatch::record(const std::string& path) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!failed_) {  // first failing file of the batch wins the message
    failed_ = true;
    path_ = path;
  }
}

bool DataLoader::LoadFailureLatch::failed() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return failed_;
}

std::string DataLoader::LoadFailureLatch::path() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return path_;
}

// ===========================================================================
// ThreadTable
// ===========================================================================

DataLoader::ThreadTable::ThreadTable(int n_threads) : n_threads_(n_threads) {
  for (int i = 0; i < n_threads; ++i) {
    available_ids_.push_back(i);
  }
}

void DataLoader::ThreadTable::mark_as_available(int id) {
  std::unique_lock<std::mutex> lock(mutex_);
  available_ids_.push_back(id);
  lock.unlock();
  cv_.notify_one();
}

int DataLoader::ThreadTable::allocate_thread() {
  std::unique_lock<std::mutex> lock(mutex_);
  cv_.wait(lock, [this] { return quitting_ || !available_ids_.empty(); });
  if (quitting_) return -1;
  int id = available_ids_.back();
  available_ids_.pop_back();
  return id;
}

void DataLoader::ThreadTable::wait_until_all_available() {
  std::unique_lock<std::mutex> lock(mutex_);
  cv_.wait(lock, [this] { return quitting_ || int(available_ids_.size()) == n_threads_; });
}

void DataLoader::ThreadTable::quit() {
  std::unique_lock<std::mutex> lock(mutex_);
  quitting_ = true;
  lock.unlock();
  cv_.notify_all();
}

// ===========================================================================
// PrefetchThread
// ===========================================================================

DataLoader::PrefetchThread::PrefetchThread(ThreadTable* table, int id) : table_(table), id_(id) {
  thread_ = std::thread(&PrefetchThread::loop, this);
}

DataLoader::PrefetchThread::~PrefetchThread() { quit(); }

void DataLoader::PrefetchThread::quit() {
  {
    std::unique_lock<std::mutex> lock(mutex_);
    quitting_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void DataLoader::PrefetchThread::schedule_prefetch(DataFile* data_file) {
  {
    std::unique_lock<std::mutex> lock(mutex_);
    file_ = data_file;
  }
  cv_.notify_all();
}

void DataLoader::PrefetchThread::loop() {
  while (true) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [this] { return quitting_ || file_ != nullptr; });
    if (quitting_) return;
    DataFile* f = file_;
    file_ = nullptr;
    lock.unlock();

    f->load();
    table_->mark_as_available(id_);
  }
}

// ===========================================================================
// FileManager
// ===========================================================================

DataLoader::FileManager::FileManager(int64_t memory_budget, int num_prefetch_threads,
                                     DecodeTask task, const SidecarKeys& keys)
    : memory_budget_(memory_budget), task_(task), keys_(keys), thread_table_(num_prefetch_threads) {
  for (int i = 0; i < num_prefetch_threads; ++i) {
    prefetch_threads_.push_back(new PrefetchThread(&thread_table_, i));
  }
  prefetch_loop_thread_ = std::thread(&FileManager::prefetch_loop, this);
}

DataLoader::FileManager::~FileManager() {
  thread_table_.quit();
  exit_prefetch_loop();

  for (PrefetchThread* t : prefetch_threads_) delete t;
  if (prefetch_loop_thread_.joinable()) prefetch_loop_thread_.join();
  for (DataFile* f : all_files_) delete f;
}

void DataLoader::FileManager::append(const std::string& path, int64_t num_games,
                                     int64_t file_size) {
  // Tally the DataFile's row count, read from the file, not the caller's hint.
  auto* f = new DataFile(path, num_games, file_size, task_, keys_);
  std::lock_guard<std::mutex> lock(mutex_);
  num_positions_ += f->num_positions();
  all_files_.push_back(f);
}

int64_t DataLoader::FileManager::num_positions() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return num_positions_;
}

int DataLoader::FileManager::num_files() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return all_files_.size();
}

int64_t DataLoader::FileManager::memory_usage() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return memory_usage_;
}

std::vector<DataLoader::DataFile*> DataLoader::FileManager::snapshot_files() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return {all_files_.begin(), all_files_.end()};
}

void DataLoader::FileManager::add_to_unload_queue(DataFile* file) {
  std::unique_lock<std::mutex> lock(mutex_);
  unload_queue_.push_back(file);
  RELEASE_ASSERT(active_file_count_ > 0);
  active_file_count_--;
  lock.unlock();
  cv_.notify_all();
}

void DataLoader::FileManager::prepare_work_units(std::deque<WorkUnit>& work_units) {
  std::unique_lock<std::mutex> lock(mutex_);

  std::unordered_set<DataFile*> needed;
  for (const WorkUnit& unit : work_units) needed.insert(unit.file);

  // Evict files earlier batches finished with, unless this batch needs them.
  while (!unload_queue_.empty()) {
    DataFile* f = unload_queue_.front();
    unload_queue_.pop_front();
    if (!needed.count(f)) {
      memory_usage_ -= f->unload();
    }
  }

  load_queue_.clear();
  active_file_count_ = 0;

  // Loaded files first, so workers can start immediately.
  std::sort(work_units.begin(), work_units.end(), [](const WorkUnit& a, const WorkUnit& b) {
    return a.file->is_loaded() > b.file->is_loaded();
  });

  for (const WorkUnit& unit : work_units) {
    if (unit.file->is_loaded()) {
      active_file_count_++;
    } else {
      load_queue_.push_back(unit.file);
    }
  }

  lock.unlock();
  cv_.notify_all();
}

void DataLoader::FileManager::reset_prefetch_loop() {
  {
    std::unique_lock<std::mutex> lock(mutex_);
    quitting_ = true;
  }
  cv_.notify_all();
  if (prefetch_loop_thread_.joinable()) prefetch_loop_thread_.join();

  {
    std::lock_guard<std::mutex> lock(mutex_);
    quitting_ = false;
  }
  prefetch_loop_thread_ = std::thread(&FileManager::prefetch_loop, this);
}

DataLoader::FileManager::Instruction DataLoader::FileManager::get_next_instruction() const {
  if (quitting_) return kQuit;
  if (load_queue_.empty()) return kWait;

  DataFile* file = load_queue_.front();
  RELEASE_ASSERT(!file->is_loaded());

  if (memory_usage_ + file->resident_size() <= memory_budget_) return kLoad;
  if (!unload_queue_.empty()) return kUnload;
  if (active_file_count_ > 0) return kWait;

  // Nothing is left to evict or wait for, so the budget cannot be met: load
  // anyway rather than stall.
  return kLoad;
}

void DataLoader::FileManager::prefetch_loop() {
  while (true) {
    std::unique_lock<std::mutex> lock(mutex_);
    Instruction instr = kWait;
    cv_.wait(lock, [&] {
      instr = get_next_instruction();
      return instr != kWait;
    });

    if (instr == kQuit) return;

    if (instr == kLoad) {
      DataFile* file = load_queue_.front();
      int id = thread_table_.allocate_thread();
      if (id < 0) return;  // quitting
      prefetch_threads_[id]->schedule_prefetch(file);
      memory_usage_ += file->resident_size();
      load_queue_.pop_front();
      active_file_count_++;
    } else if (instr == kUnload) {
      DataFile* file = unload_queue_.front();
      memory_usage_ -= file->unload();
      unload_queue_.pop_front();
    }
  }
}

void DataLoader::FileManager::exit_prefetch_loop() {
  {
    std::unique_lock<std::mutex> lock(mutex_);
    quitting_ = true;
  }
  cv_.notify_all();
}

// ===========================================================================
// WorkerThread
// ===========================================================================

DataLoader::WorkerThread::WorkerThread(FileManager* file_manager, ThreadTable* table,
                                       LoadFailureLatch* load_failure, int id,
                                       const InputEncodingSpec& spec, DecodeTask task)
    : file_manager_(file_manager),
      table_(table),
      load_failure_(load_failure),
      id_(id),
      decoder_(spec, task) {
  thread_ = std::thread(&WorkerThread::loop, this);
}

DataLoader::WorkerThread::~WorkerThread() { quit(); }

void DataLoader::WorkerThread::quit() {
  {
    std::unique_lock<std::mutex> lock(mutex_);
    quitting_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void DataLoader::WorkerThread::schedule_work(WorkUnit unit, const EpochConfig& config,
                                             float* output) {
  {
    std::unique_lock<std::mutex> lock(mutex_);
    unit_ = std::move(unit);
    config_ = config;
    output_ = output;
    has_work_ = true;
  }
  cv_.notify_all();
}

void DataLoader::WorkerThread::loop() {
  while (true) {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [this] { return quitting_ || has_work_; });
    if (quitting_) return;

    do_work();
    has_work_ = false;
    DataFile* file = unit_.file;
    lock.unlock();

    // Hand back the file before the thread. WorkManager::process() returns
    // once every thread is available, and the next batch's
    // prepare_work_units() then resets the FileManager's per-batch state. A
    // handback arriving after that reset would underflow active_file_count_
    // and could queue a file the new batch is reading for eviction.
    file_manager_->add_to_unload_queue(file);
    table_->mark_as_available(id_);
  }
}

void DataLoader::WorkerThread::do_work() {
  if (unit_.local_positions.empty()) return;

  DataFile* file = unit_.file;
  const char* buf = file->buffer();  // blocks until the load resolves
  if (!buf) {
    // The body could not be read, e.g. the file was deleted or truncated. Leave
    // this unit's rows unwritten; load_batch throws on the caller's thread.
    load_failure_->record(file->path());
    return;
  }

  for (size_t i = 0; i < unit_.local_positions.size(); ++i) {
    const int64_t pos = unit_.local_positions[i];
    if (pos >= file->num_game_positions()) {
      const DataFile::SearchedRow r = file->searched_row(pos);
      decoder_.decode_searched(buf, file->path(), *r.entry, r.candidate, r.deal, unit_.augments[i],
                               config_.result_mix, /*output_row=*/unit_.output_indices[i], output_,
                               file->sidecars());
      continue;
    }
    GameTurn game_turn = file->sample_to_game_turn(pos);
    decoder_.decode_one(buf, file->path(), game_turn.game_idx, game_turn.turn_idx,
                        unit_.augments[i], config_.post_move,
                        /*output_row=*/unit_.output_indices[i], output_, file->sidecars());
  }
}

// ===========================================================================
// WorkManager
// ===========================================================================

DataLoader::WorkManager::WorkManager(FileManager* file_manager, LoadFailureLatch* load_failure,
                                     int num_threads, const InputEncodingSpec& spec,
                                     DecodeTask task)
    : thread_table_(num_threads) {
  for (int i = 0; i < num_threads; ++i) {
    workers_.push_back(new WorkerThread(file_manager, &thread_table_, load_failure, i, spec, task));
  }
}

DataLoader::WorkManager::~WorkManager() {
  thread_table_.quit();
  for (WorkerThread* t : workers_) delete t;
}

void DataLoader::WorkManager::process(std::deque<WorkUnit>& work_units, const EpochConfig& config,
                                      float* output) {
  while (!work_units.empty()) {
    int id = thread_table_.allocate_thread();
    if (id < 0) return;  // quitting
    workers_[id]->schedule_work(std::move(work_units.front()), config, output);
    work_units.pop_front();
  }
  thread_table_.wait_until_all_available();
}

// ===========================================================================
// SamplingManager
// ===========================================================================

void DataLoader::SamplingManager::build_epoch(const std::vector<DataFile*>& files,
                                              const EpochConfig& config) {
  cursor_ = 0;
  batch_size_ = config.batch_size;
  order_.clear();

  if (config.turns_per_game <= 0) {
    collect_full_order(files);
  } else {
    collect_sampled_order(files, config);
  }

  // order_ is grouped by file and next_batch() slices contiguous windows of it,
  // so this global shuffle is what keeps a batch from drawing mostly from one
  // file's games.
  std::mt19937_64 rng(config.seed);
  std::shuffle(order_.begin(), order_.end(), rng);

  total_positions_ = order_.size();
  build_augments(config);
}

void DataLoader::SamplingManager::collect_full_order(const std::vector<DataFile*>& files) {
  int64_t total = 0;
  for (auto* f : files) total += f->num_positions();
  order_.reserve(size_t(total));

  for (int fi = 0; fi < int(files.size()); ++fi) {
    const int64_t n = files[fi]->num_positions();
    for (int64_t p = 0; p < n; ++p) {
      order_.push_back(EpochPosition{fi, p});
    }
  }
}

void DataLoader::SamplingManager::collect_sampled_order(const std::vector<DataFile*>& files,
                                                        const EpochConfig& config) {
  for (int fi = 0; fi < int(files.size()); ++fi) {
    DataFile* f = files[fi];
    const uint64_t file_key = std::hash<std::string>{}(f->path());
    for (int64_t g = 0; g < f->num_games(); ++g) {
      append_game_turns(fi, g, f->turns_in_game(g), f->game_base(g), file_key,
                        config.turns_per_game, config.epoch_index);
    }
    if (config.rows_per_labeled_turn <= 0) continue;
    for (int64_t e = 0; e < f->num_labeled_turns(); ++e)
      append_searched_rows(fi, *f, e, file_key, config);
  }
}

void DataLoader::SamplingManager::append_searched_rows(int file_idx, const DataFile& f, int64_t e,
                                                       uint64_t file_key,
                                                       const EpochConfig& config) {
  // Each kind's ordering is fixed, as a game's turns' is; the kind each row
  // takes is drawn per epoch.
  const int64_t base = f.labeled_turn_base(e);
  const int64_t belief = f.labeled_turn_candidates(e);
  const int64_t known = f.labeled_turn_rows(e) - belief;
  const uint64_t turn_key = file_key ^ (uint64_t(e + 1) * 0xC2B2AE3D27D4EB4FULL);
  std::vector<int64_t> belief_order(static_cast<size_t>(belief));
  std::vector<int64_t> known_order(static_cast<size_t>(known));
  std::iota(belief_order.begin(), belief_order.end(), base);
  std::iota(known_order.begin(), known_order.end(), base + belief);
  std::mt19937_64 order_rng(turn_key);
  std::shuffle(belief_order.begin(), belief_order.end(), order_rng);
  std::shuffle(known_order.begin(), known_order.end(), order_rng);
  std::mt19937_64 kind_rng(turn_key ^ (uint64_t(config.epoch_index) * 0x9E3779B97F4A7C15ULL));
  std::bernoulli_distribution in_belief(config.belief_fraction);
  const int64_t k = config.rows_per_labeled_turn;
  int64_t next[2] = {int64_t(config.epoch_index) * k, int64_t(config.epoch_index) * k};
  for (int64_t j = 0; j < k; ++j) {
    const bool b = in_belief(kind_rng);
    const std::vector<int64_t>& order = b ? belief_order : known_order;
    order_.push_back(EpochPosition{file_idx, order[size_t(next[b]++ % int64_t(order.size()))]});
  }
}

void DataLoader::SamplingManager::append_game_turns(int file_idx, int64_t game, int n, int64_t base,
                                                    uint64_t file_key, int turns_per_game,
                                                    int epoch_index) {
  if (n <= 0) return;

  // The game's turn ordering must not depend on the epoch, so that successive
  // epochs' windows [e*k, e*k + k) cover disjoint turns until they wrap.
  std::vector<int64_t> turn_order(n);
  std::iota(turn_order.begin(), turn_order.end(), int64_t{0});
  std::mt19937_64 turn_rng(file_key ^ (uint64_t(game) * 0x9E3779B97F4A7C15ULL));
  std::shuffle(turn_order.begin(), turn_order.end(), turn_rng);

  const int m = std::min(turns_per_game, n);
  for (int j = 0; j < m; ++j) {
    const int64_t idx = (int64_t(epoch_index) * turns_per_game + j) % int64_t(n);
    order_.push_back(EpochPosition{file_idx, base + turn_order[size_t(idx)]});
  }
}

void DataLoader::SamplingManager::build_augments(const EpochConfig& config) {
  augments_.assign(size_t(total_positions_), RowAugment{});
  // Separate streams, so a fraction does not move the transposes.
  if (config.apply_symmetry) {
    std::mt19937_64 flip_rng(config.seed ^ 0xDEADBEEFCAFEF00DULL);
    std::bernoulli_distribution coin(0.5);
    for (RowAugment& a : augments_) a.transpose = coin(flip_rng);
  }
  if (config.hide_private_fraction > 0) {
    std::mt19937_64 hide_rng(config.seed ^ 0x51DE5EC2E7ULL);
    std::bernoulli_distribution coin(config.hide_private_fraction);
    for (RowAugment& a : augments_) a.hide_private = coin(hide_rng);
  }
  if (config.belief_fraction > 0) {
    std::mt19937_64 belief_rng(config.seed ^ 0xBE11EF5EEDULL);
    std::bernoulli_distribution coin(config.belief_fraction);
    for (RowAugment& a : augments_)
      a.opp_leave = coin(belief_rng) ? kOppLeaveBelief : kOppLeaveTrue;
  }
}

int DataLoader::SamplingManager::next_batch(std::deque<WorkUnit>& work_units,
                                            const std::vector<DataFile*>& files) {
  work_units.clear();
  if (cursor_ >= int64_t(order_.size())) return 0;

  const int64_t batch_start = cursor_;
  const int64_t batch_end = std::min(batch_start + batch_size_, int64_t(order_.size()));
  const int n_rows = batch_end - batch_start;
  cursor_ = batch_end;

  std::vector<TaggedRow> rows(n_rows);
  for (int i = 0; i < n_rows; ++i) {
    const auto& ep = order_[batch_start + i];
    rows[i] = {ep.file_idx, ep.local_pos, augments_[batch_start + i], i};
  }
  std::sort(rows.begin(), rows.end(), by_file_idx);

  int i = 0;
  while (i < n_rows) {
    int fi = rows[i].file_idx;
    WorkUnit unit;
    unit.file = files[fi];
    while (i < n_rows && rows[i].file_idx == fi) {
      unit.local_positions.push_back(rows[i].local_pos);
      unit.augments.push_back(rows[i].augment);
      unit.output_indices.push_back(rows[i].output_idx);
      ++i;
    }
    work_units.push_back(std::move(unit));
  }

  return n_rows;
}

// ===========================================================================
// DataLoader: top-level
// ===========================================================================

DataLoader::DataLoader(const Params& params)
    : params_(params),
      file_manager_(params.memory_budget, std::max(params.num_prefetch_threads, 1), params.task,
                    sidecar_keys(params)),
      work_manager_(&file_manager_, &load_failure_, std::max(params.num_worker_threads, 1),
                    params.spec, params.task) {}

DataLoader::~DataLoader() = default;

void DataLoader::add_file(const std::string& path, int64_t num_games, int64_t file_size) {
  file_manager_.append(path, num_games, file_size);
}

int64_t DataLoader::num_positions() const { return file_manager_.num_positions(); }

int DataLoader::num_files() const { return file_manager_.num_files(); }

int64_t DataLoader::resident_bytes() const { return file_manager_.memory_usage(); }

int DataLoader::epoch_start(const EpochConfig& config) {
  if (config.belief_fraction > 0 && !params_.read_beliefs) {
    throw util::Exception("DataLoader: belief_fraction {} without read_beliefs",
                          config.belief_fraction);
  }
  if (config.rows_per_labeled_turn > 0 && !params_.read_labels) {
    throw util::Exception("DataLoader: rows_per_labeled_turn {} without read_labels",
                          config.rows_per_labeled_turn);
  }
  if (config.result_mix < 0 || config.result_mix > 1)
    throw util::Exception("DataLoader: result_mix {} is outside [0, 1]", config.result_mix);
  file_manager_.reset_prefetch_loop();

  std::lock_guard<std::mutex> lock(epoch_mu_);
  epoch_config_ = config;

  epoch_files_ = file_manager_.snapshot_files();

  if (epoch_files_.empty() || config.batch_size <= 0) {
    epoch_active_ = false;
    return 0;
  }

  sampling_manager_.build_epoch(epoch_files_, config);
  epoch_active_ = true;

  int64_t total = sampling_manager_.total_positions();
  return total / config.batch_size;
}

int DataLoader::load_batch(float* output) {
  if (!output) throw util::Exception("DataLoader::load_batch: output is null");

  std::lock_guard<std::mutex> lock(epoch_mu_);
  if (!epoch_active_) return 0;

  std::deque<WorkUnit> work_units;
  int n_rows = sampling_manager_.next_batch(work_units, epoch_files_);
  if (n_rows == 0) {
    epoch_active_ = false;
    return 0;
  }

  load_failure_.reset();
  file_manager_.prepare_work_units(work_units);
  work_manager_.process(work_units, epoch_config_, output);
  file_manager_.reset_prefetch_loop();

  // Some rows were left unwritten; never return such a batch.
  if (load_failure_.failed()) {
    epoch_active_ = false;
    throw util::CleanException(
      "DataLoader: could not read .slog body '{}' (deleted or truncated under the reader?); "
      "aborting the epoch instead of blocking",
      load_failure_.path());
  }

  if (n_rows < epoch_config_.batch_size) {
    epoch_active_ = false;
  }

  return n_rows;
}

}  // namespace binlog
}  // namespace scribblez
