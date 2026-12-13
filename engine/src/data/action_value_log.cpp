#include "data/action_value_log.h"

#include "data/forgone_play_log.h"
#include "data/sidecar_io.h"
#include "util/exception.h"

#include <algorithm>
#include <climits>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace scribblez {

namespace {

uint32_t slog_num_games(const char* slog) {
  return reinterpret_cast<const binlog::FileHeader*>(slog)->num_games;
}

void check_header(const std::string& path, const ActionValueFileHeader& h, uint32_t num_games,
                  const std::string& slog_binding) {
  if (h.magic != kActionValueMagic) throw util::Exception("{}: bad magic", path);
  if (h.version != kActionValueVersion)
    throw util::Exception("{}: version {}, expected {}", path, h.version, kActionValueVersion);
  if (h.num_games != num_games)
    throw util::Exception("{}: {} games, its .slog {}", path, h.num_games, num_games);
  if (!text_equals(h.slog_binding, slog_binding))
    throw util::Exception("{}: written for another .slog", path);
}

std::ifstream open_sidecar(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw util::Exception("{}: missing (every .slog needs its .actionvalues)", path);
  return in;
}

size_t moves_offset(uint32_t num_turns) {
  return sizeof(ActionValueFileHeader) + size_t(num_turns) * sizeof(ActionValueTurn);
}

}  // namespace

std::string action_value_path_of(const std::string& slog_path) {
  return std::filesystem::path(slog_path).replace_extension(kActionValueExtension).string();
}

void write_action_value_sidecar(const std::string& path, uint32_t num_games,
                                const std::string& slog_binding, const nn::ModelIdentity& model,
                                std::span<const LabeledTurn> turns) {
  ActionValueFileHeader h{};
  h.magic = kActionValueMagic;
  h.version = kActionValueVersion;
  h.num_games = num_games;
  h.num_turns = uint32_t(turns.size());
  copy_text(h.model_hash, model.hash);
  copy_text(h.model_tag, model.tag);
  h.model_generation = model.generation;
  h.model_format_version = model.format_version;
  copy_text(h.slog_binding, slog_binding);
  std::vector<ActionValueTurn> table;
  table.reserve(turns.size());
  for (const LabeledTurn& t : turns) {
    if (t.moves.size() > UINT16_MAX)
      throw util::Exception("{}: game {} turn {} has {} moves", path, t.game, t.turn,
                            t.moves.size());
    table.push_back({t.game, uint16_t(t.turn), uint16_t(t.moves.size()), h.num_moves});
    h.num_moves += t.moves.size();
  }
  std::vector<char> buf;
  append_bytes(&buf, &h, sizeof(h));
  append_bytes(&buf, table.data(), table.size() * sizeof(ActionValueTurn));
  for (const LabeledTurn& t : turns)
    append_bytes(&buf, t.moves.data(), t.moves.size() * sizeof(ActionValueMove));
  write_atomically(path, buf);
}

std::vector<ActionValueTurn> read_action_value_turns(const std::string& path, uint32_t num_games,
                                                     const std::string& slog_binding) {
  std::ifstream in = open_sidecar(path);
  ActionValueFileHeader h;
  if (!in.read(reinterpret_cast<char*>(&h), sizeof(h)))
    throw util::Exception("{}: truncated header", path);
  check_header(path, h, num_games, slog_binding);
  std::vector<ActionValueTurn> turns(h.num_turns);
  if (!in.read(reinterpret_cast<char*>(turns.data()),
               std::streamsize(turns.size() * sizeof(ActionValueTurn))))
    throw util::Exception("{}: truncated turn table", path);
  return turns;
}

ActionValueSidecar::ActionValueSidecar(const std::string& path, const char* slog) : path_(path) {
  std::ifstream in = open_sidecar(path);
  bytes_.assign(std::istreambuf_iterator<char>(in), {});
  if (bytes_.size() < sizeof(ActionValueFileHeader))
    throw util::Exception("{}: truncated header", path);
  check_header(path, header(), slog_num_games(slog), forgone_slog_binding(slog));
  const size_t expected =
    moves_offset(header().num_turns) + header().num_moves * sizeof(ActionValueMove);
  if (bytes_.size() != expected) throw util::Exception("{}: body does not match its header", path);
}

const ActionValueFileHeader& ActionValueSidecar::header() const {
  return *reinterpret_cast<const ActionValueFileHeader*>(bytes_.data());
}

nn::ModelIdentity ActionValueSidecar::identity() const {
  const ActionValueFileHeader& h = header();
  return {read_text(h.model_hash), read_text(h.model_tag), h.model_generation,
          h.model_format_version};
}

std::span<const ActionValueTurn> ActionValueSidecar::turns() const {
  const auto* first =
    reinterpret_cast<const ActionValueTurn*>(bytes_.data() + sizeof(ActionValueFileHeader));
  return {first, header().num_turns};
}

std::span<const ActionValueMove> ActionValueSidecar::moves(size_t i) const {
  const ActionValueTurn& t = turns()[i];
  const auto* table =
    reinterpret_cast<const ActionValueMove*>(bytes_.data() + moves_offset(header().num_turns));
  return {table + t.first_move, t.num_moves};
}

size_t ActionValueSidecar::find(uint32_t game, int turn) const {
  const std::span<const ActionValueTurn> all = turns();
  const auto it = std::ranges::lower_bound(
    all, std::pair{game, turn}, {}, [](const auto& t) { return std::pair{t.game, int(t.turn)}; });
  if (it == all.end() || it->game != game || it->turn != turn)
    throw util::Exception("{}: no labels for game {} turn {}", path_, game, turn);
  return size_t(it - all.begin());
}

}  // namespace scribblez
