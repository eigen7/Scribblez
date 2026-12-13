#include "data/binary_log.h"

#include "data/action_value_log.h"
#include "data/forgone_play_log.h"
#include "data/luck_log.h"
#include "data/prefilter_log.h"
#include "game/bag.h"
#include "game/game_log.h"
#include "util/exception.h"
#include "util/math.h"
#include "util/misc.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <utility>
#include <vector>

namespace scribblez {
namespace binlog {

namespace {

TurnBlob to_blob(const TurnRecord& t) {
  TurnBlob b{};
  b.move = t.move;
  b.drawn = t.drawn;
  return b;
}

InitialRacks initial_racks_of(const GameLog& log) {
  InitialRacks ir{};
  ir.p0 = log.initial_racks[0];
  ir.p1 = log.initial_racks[1];
  return ir;
}

// `h` with `bytes` of `data` mixed in, a 64-bit word at a time.
uint64_t mix_bytes(uint64_t h, const void* data, size_t bytes) {
  const char* p = static_cast<const char*>(data);
  for (size_t i = 0; i < bytes; i += sizeof(uint64_t)) {
    uint64_t word = 0;
    std::memcpy(&word, p + i, std::min(sizeof(word), bytes - i));
    h = util::splitmix64(h ^ word);
  }
  return h;
}

// A seed for the game's sampled turn, from its on-disk record: the same game
// always samples the same turn, so a seeded run's files reproduce.
uint64_t game_seed(const InitialRacks& initial, const std::vector<TurnBlob>& turns) {
  return mix_bytes(mix_bytes(0, &initial, sizeof(initial)), turns.data(),
                   turns.size() * sizeof(TurnBlob));
}

}  // namespace

GameLog make_game_view(const char* buf, uint32_t game_idx, std::vector<TurnRecord>& scratch,
                       uint32_t* sampled_turn) {
  const GameMetadata* metas = reinterpret_cast<const GameMetadata*>(buf + sizeof(FileHeader));
  const GameMetadata& gm = metas[game_idx];
  const InitialRacks* ir = reinterpret_cast<const InitialRacks*>(buf + gm.start_offset);
  const TurnBlob* turns =
    reinterpret_cast<const TurnBlob*>(buf + gm.start_offset + sizeof(InitialRacks));

  scratch.resize(gm.num_turns);
  for (uint32_t k = 0; k < gm.num_turns; ++k) {
    scratch[k].player = int(k % 2);  // seat 0 moves first (ReplayStart::first_player)
    scratch[k].move = turns[k].move;
    scratch[k].drawn = turns[k].drawn;
  }

  GameLog g;
  g.initial_racks[0] = ir->p0;
  g.initial_racks[1] = ir->p1;
  g.seed = gm.seed;
  g.seat_players = {gm.seat0_player, gm.seat1_player};
  g.initial_scores = {gm.initial_score_p0, gm.initial_score_p1};
  g.final_scores = {gm.final_score_p0, gm.final_score_p1};
  g.records = scratch.data();
  g.num_records = gm.num_turns;
  if (sampled_turn) *sampled_turn = gm.sampled_turn;
  return g;
}

ReplayStart replay_turn_records(const ReplayStart& start, TurnRecord* records, int num_turns) {
  ReplayStart s = start;
  for (int k = 0; k < num_turns; ++k) {
    TurnRecord& rec = records[k];
    rec.player = (start.first_player + k) % 2;
    rec.rack_before = s.racks[rec.player];
    rec.bag_size_before = s.bag_size;
    rec.score_delta = rec.move.type() == MoveType::PLAY ? rec.move.score() : 0;
    s.scores[rec.player] += rec.score_delta;
    rec.cumulative_scores = s.scores;
    for (int i = 0; i < rec.move.num_glyphs(); ++i)
      s.racks[rec.player].remove(rec.move.glyph(i).rack_tile());
    // An exchange returns as many tiles as it draws, so only a play drains the bag.
    for (const Tile t : rec.drawn.tiles()) {
      if (t.is_empty()) break;
      s.racks[rec.player].add(t);
      if (rec.move.type() == MoveType::PLAY) --s.bag_size;
    }
  }
  s.first_player = (start.first_player + num_turns) % 2;
  return s;
}

void complete_turn_records(const GameLog& g, int num_turns, std::vector<TurnRecord>& scratch) {
  ReplayStart start;
  start.racks = g.initial_racks;
  start.scores = g.initial_scores;
  start.bag_size = Bag::kTotalTiles - g.initial_racks[0].size() - g.initial_racks[1].size();
  replay_turn_records(start, scratch.data(), num_turns);
}

EligibleSpan eligible_span(const GameLog& log) {
  int end = 0;
  for (int k = 0; k < log.num_records; ++k) {
    if (log.records[k].bag_size_before <= 0) break;
    ++end;
  }
  end = std::min(end, 255);  // GameMetadata's uint8_t field width
  return {std::max(0, log.num_random_opening_plies - 1), end};
}

int pick_sampled_turn(const GameLog& log, std::mt19937_64& rng) {
  const EligibleSpan span = eligible_span(log);
  if (span.begin >= span.end) return -1;
  std::uniform_int_distribution<int> dist(span.begin, span.end - 1);
  return dist(rng);
}

int pick_any_turn(const GameLog& log, std::mt19937_64& rng) {
  if (log.num_records <= 0) return -1;
  std::uniform_int_distribution<int> dist(0, log.num_records - 1);
  return dist(rng);
}

// ---------------------------------------------------------------------------
// BinaryLogWriter
// ---------------------------------------------------------------------------

BinaryLogWriter::BinaryLogWriter(const std::string& dir, int games_per_file, uint16_t flags)
    : dir_(dir), games_per_file_(games_per_file), flags_(flags) {
  if (games_per_file_ < 1) games_per_file_ = 1;
}

BinaryLogWriter::~BinaryLogWriter() {
  try {
    flush();
  } catch (const std::exception& e) {
    std::cerr << "BinaryLogWriter: error during final flush: " << e.what() << "\n";
  }
}

void BinaryLogWriter::append(GameLogStorage&& log) {
  std::vector<GameLogStorage> batch;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.push_back(std::move(log));
    if (int(pending_.size()) >= games_per_file_) {
      batch.swap(pending_);
    }
  }
  if (!batch.empty()) write_batch(std::move(batch));
}

void BinaryLogWriter::flush() {
  std::vector<GameLogStorage> batch;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    batch.swap(pending_);
  }
  if (!batch.empty()) write_batch(std::move(batch));
}

namespace {

// A batch of games converted to their on-disk pieces, before file offsets are
// assigned. `games` are views into the source GameLogStorage vector, which must
// outlive the PreparedBatch.
struct PreparedBatch {
  std::vector<InitialRacks> initial;
  std::vector<std::vector<TurnBlob>> turns;
  std::vector<int> sampled_turn;
  std::vector<EligibleSpan> eligible;
  std::vector<GameLog> games;
  // Each written game's prefilter records, refills' luck and action-value
  // labels, parallel to `games`.
  std::vector<const std::vector<PrefilteredTurn>*> prefilter;
  std::vector<const std::vector<RefillLuck>*> luck;
  std::vector<const std::vector<ActionValuedTurn>*> action_values;
};

// Drops any game whose eligible region is empty: one that ended during its
// random opening, or whose bag was empty from the first turn.
PreparedBatch prepare_batch(const std::vector<GameLogStorage>& games) {
  PreparedBatch p;
  p.initial.reserve(games.size());
  p.turns.reserve(games.size());
  p.sampled_turn.reserve(games.size());
  p.eligible.reserve(games.size());
  p.games.reserve(games.size());
  for (const GameLogStorage& gs : games) {
    const GameLog g = gs.view();
    const EligibleSpan span = eligible_span(g);
    if (span.begin >= span.end) {
      std::cerr << "BinaryLogWriter: skipping game with no eligible sampling turn\n";
      continue;
    }
    p.initial.push_back(initial_racks_of(g));
    std::vector<TurnBlob> turns;
    turns.reserve(size_t(g.num_records));
    for (int k = 0; k < g.num_records; ++k) turns.push_back(to_blob(g.records[k]));
    std::mt19937_64 rng(game_seed(p.initial.back(), turns));
    p.sampled_turn.push_back(pick_sampled_turn(g, rng));
    p.turns.push_back(std::move(turns));
    p.eligible.push_back(span);
    p.games.push_back(g);
    p.prefilter.push_back(&gs.prefilter);
    p.luck.push_back(&gs.luck);
    p.action_values.push_back(&gs.action_values);
  }
  return p;
}

std::vector<GameMetadata> build_metadata_table(const PreparedBatch& p) {
  std::vector<GameMetadata> meta;
  meta.reserve(p.games.size());
  uint64_t cursor = sizeof(FileHeader) + p.games.size() * sizeof(GameMetadata);
  for (size_t i = 0; i < p.games.size(); ++i) {
    GameMetadata gm{};
    gm.start_offset = cursor;
    gm.num_turns = p.turns[i].size();
    gm.sampled_turn = p.sampled_turn[i];
    gm.final_score_p0 = p.games[i].final_scores[0];
    gm.final_score_p1 = p.games[i].final_scores[1];
    gm.initial_score_p0 = p.games[i].initial_scores[0];
    gm.initial_score_p1 = p.games[i].initial_scores[1];
    gm.eligible_begin = p.eligible[i].begin;
    gm.eligible_end = p.eligible[i].end;
    gm.seed = p.games[i].seed;
    gm.seat0_player = int8_t(p.games[i].seat_players[0]);
    gm.seat1_player = int8_t(p.games[i].seat_players[1]);
    cursor += sizeof(InitialRacks) + uint64_t(gm.num_turns) * sizeof(TurnBlob);
    meta.push_back(gm);
  }
  return meta;
}

void write_slog_file(const std::filesystem::path& path, const PreparedBatch& p,
                     const std::vector<GameMetadata>& meta, uint16_t flags) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) {
    std::cerr << "Warning: failed to open binary log file: " << path << "\n";
    return;
  }

  FileHeader hdr{};
  hdr.magic = kMagic;
  hdr.version = kVersion;
  hdr.flags = flags;
  hdr.num_games = p.games.size();
  uint32_t num_sample_positions = 0;
  for (const EligibleSpan& s : p.eligible) num_sample_positions += uint32_t(s.end - s.begin);
  hdr.num_sample_positions = num_sample_positions;
  f.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
  f.write(reinterpret_cast<const char*>(meta.data()),
          std::streamsize(meta.size() * sizeof(GameMetadata)));
  for (size_t i = 0; i < p.games.size(); ++i) {
    f.write(reinterpret_cast<const char*>(&p.initial[i]), sizeof(InitialRacks));
    const auto& turns = p.turns[i];
    if (!turns.empty()) {
      f.write(reinterpret_cast<const char*>(turns.data()),
              std::streamsize(turns.size() * sizeof(TurnBlob)));
    }
  }
  if (!f) {
    std::cerr << "Warning: I/O error writing binary log: " << path << "\n";
  }
}

// The .prefilter sidecar of the .slog at `path`, if any of its games made a
// prefilter record.
void write_prefilter(const std::filesystem::path& path, const PreparedBatch& p,
                     const std::vector<GameMetadata>& meta) {
  std::vector<PrefilterEntry> entries;
  for (size_t g = 0; g < p.prefilter.size(); ++g) {
    for (const PrefilteredTurn& t : *p.prefilter[g]) {
      const PrefilterTurn& r = t.record;
      entries.push_back({.game = uint32_t(g),
                         .turn = uint32_t(t.turn),
                         .bag = uint32_t(p.games[g].records[t.turn].bag_size_before),
                         .legal = uint32_t(r.legal),
                         .valued = uint32_t(r.valued),
                         .best_rank = uint32_t(r.best_rank),
                         .shortfall = r.shortfall,
                         .exploring = r.exploring ? 1u : 0u});
    }
  }
  if (entries.empty()) return;
  write_prefilter_sidecar(prefilter_path_of(path.string()), uint32_t(meta.size()),
                          forgone_slog_binding(meta.data(), uint32_t(meta.size())), entries);
}

// The .luck sidecar of the .slog at `path`, if any of its games rated a
// refill.
void write_luck(const std::filesystem::path& path, const PreparedBatch& p,
                const std::vector<GameMetadata>& meta) {
  std::vector<LuckEntry> entries;
  for (size_t g = 0; g < p.luck.size(); ++g) {
    for (const RefillLuck& r : *p.luck[g]) {
      entries.push_back({.game = uint32_t(g),
                         .turn = int32_t(r.turn),
                         .drawer = uint32_t(r.drawer),
                         .drawn = uint32_t(r.drawn),
                         .baseline = r.baseline,
                         .network = r.network});
    }
  }
  if (entries.empty()) return;
  write_luck_sidecar(luck_path_of(path.string()), uint32_t(meta.size()),
                     forgone_slog_binding(meta.data(), uint32_t(meta.size())), entries);
}

// The .actionvalues sidecar of the .slog at `path`, if any of its games
// labeled a turn in its rack inference rows' region, the turns its .belief
// covers, which an action-value row's input reads.
void write_action_values(const std::filesystem::path& path, const PreparedBatch& p,
                         const std::vector<GameMetadata>& meta) {
  std::vector<LabeledTurn> turns;
  for (size_t g = 0; g < p.action_values.size(); ++g) {
    for (const ActionValuedTurn& t : *p.action_values[g]) {
      if (t.turn < p.eligible[g].begin || t.turn >= p.eligible[g].end) continue;
      std::vector<ActionValueMove> moves;
      moves.reserve(t.moves.size());
      for (const CandidateValue& m : t.moves) moves.push_back({m.move, float(m.value)});
      turns.push_back({.game = uint32_t(g), .turn = t.turn, .moves = std::move(moves)});
    }
  }
  if (turns.empty()) return;
  write_action_value_sidecar(action_value_path_of(path.string()), uint32_t(meta.size()),
                             forgone_slog_binding(meta.data(), uint32_t(meta.size())), turns);
}

// `games`, those prepare_batch keeps, as the .slog `path`, its sidecars
// first.
void write_games(const std::filesystem::path& path, const std::vector<GameLogStorage>& games,
                 uint16_t flags) {
  const PreparedBatch prepared = prepare_batch(games);
  if (prepared.games.empty()) return;
  const std::vector<GameMetadata> meta = build_metadata_table(prepared);
  write_prefilter(path, prepared, meta);
  write_luck(path, prepared, meta);
  write_action_values(path, prepared, meta);
  write_slog_file(path, prepared, meta, flags);
}

bool has_kept_record(const GameLogStorage& game) {
  for (const PrefilteredTurn& t : game.prefilter)
    if (t.record.keep) return true;
  return false;
}

}  // namespace

void BinaryLogWriter::write_batch(std::vector<GameLogStorage>&& games) {
  // A strictly increasing timestamp, so no two writes in this process collide.
  const std::string name = std::format("{}.slog", util::get_unique_id());
  write_games(std::filesystem::path(dir_) / name, games, flags_);
  std::vector<GameLogStorage> kept;
  for (const GameLogStorage& g : games)
    if (has_kept_record(g)) kept.push_back(g);
  if (kept.empty()) return;
  const std::filesystem::path misses = std::filesystem::path(dir_) / kPrefilterMissesDir;
  std::filesystem::create_directories(misses);
  write_games(misses / name, kept, flags_);
}

}  // namespace binlog
}  // namespace scribblez
