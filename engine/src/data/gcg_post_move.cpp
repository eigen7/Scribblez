#include "data/gcg_post_move.h"

#include "game/glyph.h"
#include "game/move.h"
#include "game/tile.h"
#include "util/assert.h"

namespace scribblez {

namespace {

// `rack` minus the tiles `move` placed or exchanged (a PASS removes nothing).
Rack leave_after(const Rack& rack, const Move& move) {
  Rack leave = rack;
  for (int i = 0; i < move.num_glyphs(); ++i) {
    const bool ok = leave.remove(move.glyph(i).rack_tile());
    RELEASE_ASSERT(ok, "a move plays tiles its rack does not hold");
  }
  return leave;
}

// Turns alternate, so the opponent's last turn, if any, is the penultimate
// one. The rack start_player held while it was played is the final turn's
// rack_before, since start_player's draws happen right after its own moves.
std::optional<belief::OppMoveObservation> observe_opp_move(const ParsedGcgGame& game,
                                                           int start_player) {
  const int n = int(game.turns.size());
  if (n < 2 || game.turns[n - 2].record.player == start_player) return std::nullopt;
  RELEASE_ASSERT(game.snapshots.size() == game.turns.size() + 1);
  const ParsedGcgTurn& opp_turn = game.turns[n - 2];
  return belief::OppMoveObservation{
    game.snapshots[n - 2].board, opp_turn.record.move,
    game.snapshots[n - 2].board.unseen_tiles(game.turns[n - 1].record.rack_before)};
}

// See ParsedGcgPostMove::opp_face_up_returned. The opponent's previous leave
// is what its turn before the exchange kept.
Rack opp_face_up_returned(const ParsedGcgGame& game, int start_player, const Rack& opp_leave) {
  const int n = int(game.turns.size());
  if (n < 2 || game.turns[n - 2].record.player == start_player ||
      game.turns[n - 2].record.move.type() != MoveType::EXCHANGE)
    return Rack{};
  Rack out;
  for (int i = n - 3; i >= 0; --i) {
    const TurnRecord& prev = game.turns[i].record;
    if (prev.player == start_player) continue;
    Rack kept = opp_leave;
    const Rack shown = leave_after(prev.rack_before, prev.move);
    for (int j = 0; j < shown.size(); ++j)
      if (!kept.remove(shown.tiles()[size_t(j)])) out.add(shown.tiles()[size_t(j)]);
    break;
  }
  return out;
}

}  // namespace

bool read_gcg_post_move(const std::string& gcg_text, ParsedGcgPostMove* out, std::string* error) {
  if (!read_gcg_text(gcg_text, &out->game, error)) return false;
  const ParsedGcgGame& game = out->game;
  if (game.turns.empty() || game.snapshots.empty()) {
    if (error) *error = "GCG has no turns";
    return false;
  }
  const TurnRecord& last = game.turns.back().record;
  if (last.move.type() != MoveType::PLAY) {
    if (error) *error = "final move is not a tile placement";
    return false;
  }
  const ParsedGcgSnapshot& final_pos = game.snapshots.back();
  out->board = final_pos.board;
  out->scores = final_pos.scores;
  // turn_player is the seat to act next; the POV is the one that just moved.
  out->start_player = 1 - final_pos.turn_player;
  out->leave = leave_after(last.rack_before, last.move);
  out->opp_leave = retained_leave(game, 1 - out->start_player);
  out->opp_face_up_returned = opp_face_up_returned(game, out->start_player, out->opp_leave);
  out->opp_observation = observe_opp_move(game, out->start_player);
  return true;
}

}  // namespace scribblez
