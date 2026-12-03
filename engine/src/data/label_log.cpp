#include "data/label_log.h"

#include "data/binary_log.h"
#include "data/forgone_play_log.h"
#include "data/sidecar_io.h"
#include "util/exception.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace scribblez {

namespace {

LabelLeave pack_leave(const Rack& r) {
  LabelLeave out{};
  out.size = uint8_t(r.size());
  for (int i = 0; i < r.size(); ++i) out.tiles[i] = uint8_t(r.tiles()[size_t(i)].index());
  return out;
}

Rack unpack_leave(const LabelLeave& l) {
  Rack out;
  for (int i = 0; i < l.size; ++i) out.add(Tile::of(l.tiles[i]));
  return out;
}

LabelTurnHeader turn_header(const LabelEntry& e) {
  const LabeledSearch& s = e.search;
  return {.game = e.game,
          .turn = e.turn,
          .num_candidates = uint16_t(s.candidates.size()),
          .num_deals = uint16_t(s.opp_leaves.size()),
          .best = uint16_t(s.best),
          .first_deals = uint16_t(s.params.first_deals),
          .plies = uint16_t(s.params.plies),
          .ply_moves = uint16_t(s.params.ply_moves),
          .race_sigmas = float(s.params.race_sigmas),
          .legal = uint32_t(s.legal),
          .leaf_evals = uint32_t(s.leaf_evals)};
}

void append_entry(std::vector<char>* buf, const LabelEntry& e) {
  const LabelTurnHeader h = turn_header(e);
  append_bytes(buf, &h, sizeof(h));
  for (const Rack& r : e.search.opp_leaves) {
    const LabelLeave l = pack_leave(r);
    append_bytes(buf, &l, sizeof(l));
  }
  for (const SearchedCandidate& c : e.search.candidates) {
    const LabelCandidate lc{
      .move = c.move, .greedy = float(c.greedy), .deals = uint16_t(c.deals.size()), .reserved = 0};
    append_bytes(buf, &lc, sizeof(lc));
  }
  for (const SearchedCandidate& c : e.search.candidates)
    for (const Wld& w : c.deals) {
      const LabelWld lw{w[0], w[1], w[2]};
      append_bytes(buf, &lw, sizeof(lw));
    }
}

template <class T>
T take(const std::vector<char>& buf, size_t* off, const std::string& context) {
  T out;
  std::memcpy(&out, take_bytes(buf, off, sizeof(T), context), sizeof(T));
  return out;
}

// The entry at `*off`, advancing it past.
LabelEntry take_entry(const std::vector<char>& buf, size_t* off, const std::string& context) {
  const auto h = take<LabelTurnHeader>(buf, off, context);
  LabelEntry e{.game = h.game, .turn = h.turn, .search = {}};
  LabeledSearch& s = e.search;
  s.params.candidates = h.num_candidates;
  s.params.deals = h.num_deals;
  s.params.first_deals = h.first_deals;
  s.params.plies = h.plies;
  s.params.ply_moves = h.ply_moves;
  s.params.race_sigmas = h.race_sigmas;
  s.legal = int(h.legal);
  s.best = h.best;
  s.leaf_evals = h.leaf_evals;
  for (int i = 0; i < h.num_deals; ++i)
    s.opp_leaves.push_back(unpack_leave(take<LabelLeave>(buf, off, context)));
  for (int c = 0; c < h.num_candidates; ++c) {
    const auto lc = take<LabelCandidate>(buf, off, context);
    if (lc.deals > h.num_deals)
      throw util::Exception("{}: a candidate has too many deals", context);
    s.candidates.push_back(
      {.move = lc.move, .greedy = lc.greedy, .deals = std::vector<Wld>(lc.deals)});
  }
  for (SearchedCandidate& c : s.candidates)
    for (Wld& w : c.deals) {
      const auto lw = take<LabelWld>(buf, off, context);
      w = {lw.win, lw.draw, lw.loss};
    }
  if (h.best >= h.num_candidates) throw util::Exception("{}: best is not a candidate", context);
  return e;
}

void check_header(const LabelFileHeader& h, uint32_t num_games, const std::string& binding,
                  const std::string& context) {
  if (h.magic != kLabelMagic) throw util::Exception("{}: bad magic", context);
  if (h.version != kLabelVersion)
    throw util::Exception("{}: version {}, expected {}", context, h.version, kLabelVersion);
  if (h.num_games != num_games)
    throw util::Exception("{}: {} games, but its .slog has {}", context, h.num_games, num_games);
  if (std::string(h.slog_binding, strnlen(h.slog_binding, kLabelBindingSize)) != binding)
    throw util::Exception("{}: written for another .slog", context);
}

}  // namespace

std::string labels_path_of(const std::string& slog_path) {
  return std::filesystem::path(slog_path).replace_extension(kLabelExtension).string();
}

void write_label_sidecar(const std::string& path, uint32_t num_games,
                         const std::string& slog_binding, std::span<const LabelEntry> entries) {
  LabelFileHeader h{};
  h.magic = kLabelMagic;
  h.version = kLabelVersion;
  h.num_games = num_games;
  h.num_turns = uint32_t(entries.size());
  std::memcpy(h.slog_binding, slog_binding.data(),
              std::min(slog_binding.size(), kLabelBindingSize));
  std::vector<char> buf;
  append_bytes(&buf, &h, sizeof(h));
  for (const LabelEntry& e : entries) append_entry(&buf, e);
  write_atomically(path, buf);
}

LabelSidecar::LabelSidecar(const std::string& path, const char* slog)
    : LabelSidecar(path, reinterpret_cast<const binlog::FileHeader*>(slog)->num_games,
                   forgone_slog_binding(slog)) {}

LabelSidecar::LabelSidecar(const std::string& path, uint32_t num_games,
                           const std::string& slog_binding) {
  const std::string context = "LabelSidecar: " + path;
  std::ifstream in(path, std::ios::binary);
  if (!in) throw util::Exception("{}: cannot open", context);
  const std::vector<char> buf{std::istreambuf_iterator<char>(in), {}};
  size_t off = 0;
  const auto h = take<LabelFileHeader>(buf, &off, context);
  check_header(h, num_games, slog_binding, context);
  for (uint32_t i = 0; i < h.num_turns; ++i) {
    entries_.push_back(take_entry(buf, &off, context));
    if (entries_.back().game >= h.num_games)
      throw util::Exception("{}: an entry's game is not in its .slog", context);
  }
  if (off != buf.size()) throw util::Exception("{}: trailing bytes", context);
}

}  // namespace scribblez
