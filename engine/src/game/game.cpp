#include "game/game.h"

#include "util/assert.h"

#include <utility>
#include <vector>

namespace scribblez {

Game::Game(Agent& p0, Agent& p1, const Dictionary& dict, uint64_t seed)
    : dict_(dict),
      seed_(seed),
      bag_(seed),
      // A distinct stream from the bag's so the random opening never correlates
      // with the tile draws.
      opening_rng_(seed ^ 0xA02F1C5D8F4E7B63ULL) {
  players_[0] = &p0;
  players_[1] = &p1;
  log_.seed = seed;
  log_.player_names = {players_[0]->name(), players_[1]->name()};
}

void Game::set_respect_projections(bool on) {
  RELEASE_ASSERT(log_.turns.empty(), "must be set before play() begins");
  respect_projections_ = on;
}

void Game::set_initial_scores(std::array<int, 2> initial_scores) {
  RELEASE_ASSERT(log_.turns.empty(), "must be set before play() begins");
  scores_ = initial_scores;
  log_.initial_scores = initial_scores;
}

void Game::set_random_opening(int plies) {
  RELEASE_ASSERT(log_.turns.empty(), "must be set before play() begins");
  random_opening_plies_ = plies;
}

void Game::set_face_up_leaves(bool on) {
  RELEASE_ASSERT(log_.turns.empty(), "must be set before play() begins");
  face_up_leaves_ = on;
}

void Game::set_draw_luck(const DrawLuckRater* rater) {
  RELEASE_ASSERT(log_.turns.empty(), "must be set before play() begins");
  draw_luck_ = rater;
  luck_rng_.seed(seed_ ^ 0x2545F4914F6CDD1DULL);
}

void Game::set_max_plies(int plies) {
  RELEASE_ASSERT(log_.turns.empty(), "must be set before play() begins");
  RELEASE_ASSERT(plies >= 1);
  max_plies_ = plies;
}

const Rack& Game::visible_opp_rack(int mover) const {
  static const Rack kHidden;
  const int opp = 1 - mover;
  // An empty bag puts the opponent's whole rack on show whatever the variant:
  // every tile not on the board or in our own hand is provably theirs.
  if (bag_.size() == 0) return racks_[opp];
  if (face_up_leaves_) return leaves_[opp];
  return kHidden;
}

void Game::refill_rack(int p, Rack* drawn_out, int turn) {
  RefillDraw draw{.turn = turn,
                  .drawer = p,
                  .leave = racks_[p],
                  .spread = scores_[p] - scores_[1 - p],
                  .opp_rack_size = racks_[1 - p].size(),
                  .board = &board_,
                  .opp_rack = racks_[1 - p]};
  // The bag before the draw, which the rater samples from.
  std::vector<Tile> bag;
  if (draw_luck_) bag.assign(bag_.tiles().begin(), bag_.tiles().end());
  while (racks_[p].size() < RACK_SIZE && bag_.size() > 0) {
    const Tile t = bag_.draw(p);
    racks_[p].add(t);
    draw.drawn.add(t);
    if (drawn_out) drawn_out->add(t);
  }
  if (draw_luck_ && !draw.drawn.empty()) {
    draw.bag = bag;
    log_.luck.push_back(draw_luck_->rate(draw, luck_rng_));
  }
}

void Game::play() {
  for (int p = 0; p < 2; ++p) {
    refill_rack(p, /*drawn_out=*/nullptr, /*turn=*/-1);
  }
  log_.initial_racks[0] = racks_[0];
  log_.initial_racks[1] = racks_[1];

  // Agents are reused across a series of games, so let them reset.
  const BeginGameRequest start{scores_};
  players_[0]->begin_game(start);
  players_[1]->begin_game(start);

  play_loop(0);
}

void Game::play_from(const Board& board, std::array<int, 2> scores,
                     const std::array<Rack, 2>& known_racks, const TileCounts& pool, int to_move,
                     const std::array<Rack, 2>& returned) {
  board_ = board;
  scores_ = scores;
  racks_[0] = known_racks[0];
  racks_[1] = known_racks[1];
  // A rollout's known racks are exactly the leaves the simulating player can
  // see, so they seed the face-up-leaves view.
  leaves_ = known_racks;
  bag_ = TwoEndedBag(seed_, pool);
  for (const int p : {to_move, 1 - to_move}) {
    refill_rack(p, /*drawn_out=*/nullptr, /*turn=*/-1);
    for (int i = 0; i < returned[p].size(); ++i) bag_.put_back(returned[p].tiles()[i]);
  }
  log_.initial_racks[0] = racks_[0];
  log_.initial_racks[1] = racks_[1];

  const BeginGameRequest start{scores_};
  players_[0]->begin_game(start);
  players_[1]->begin_game(start);

  play_loop(to_move);
}

MoveDecision Game::choose_move(int player, const MoveRequest& req) {
  if (int(log_.turns.size()) < random_opening_plies_) {
    ++log_.num_random_opening_plies;
    return players_[player]->exploratory_move(req, opening_rng_);
  }
  return players_[player]->make_move(req);
}

void Game::play_loop(int start_player) {
  int cur = start_player;
  int consecutive_zero_turns = 0;
  constexpr int kMaxConsecutiveZero = 6;  // 3 per player
  constexpr int kMaxTurns = 400;          // guards against agents that never end the game

  // The rest of the game as projected by an earlier decision (see
  // set_respect_projections); played in place of prompting the agents.
  std::vector<Move> projected;
  size_t projected_next = 0;

  while ((int)log_.turns.size() < kMaxTurns) {
    Move m;
    if (projected_next < projected.size()) {
      m = projected[projected_next++];
    } else {
      MoveRequest ctx{
        board_,           dict_,      racks_[cur], visible_opp_rack(cur), scores_[cur],
        scores_[1 - cur], bag_.size()};
      MoveDecision decision = choose_move(cur, ctx);
      m = decision.move;
      if (decision.prefilter.legal > 0)
        log_.prefilter.push_back({int(log_.turns.size()), decision.prefilter});
      if (!decision.action_values.empty())
        log_.action_values.push_back({int(log_.turns.size()), std::move(decision.action_values)});
      if (respect_projections_ && !decision.projected_remaining_moves.empty()) {
        projected = std::move(decision.projected_remaining_moves);
        projected_next = 0;
      }
    }

    TurnRecord rec;
    rec.player = cur;
    rec.rack_before = racks_[cur];
    rec.bag_size_before = bag_.size();
    rec.score_delta = 0;

    bool rack_emptied = false;
    const int n_glyphs = m.num_glyphs();
    // What remains after removing the move's tiles (none for a PASS) is the
    // leave; capture it before the refill.
    for (int i = 0; i < n_glyphs; ++i) racks_[cur].remove(m.glyph(i).rack_tile());
    leaves_[cur] = racks_[cur];

    if (m.type() == MoveType::PLAY) {
      board_.apply(m);
      scores_[cur] += m.score();
      rec.score_delta = m.score();
      consecutive_zero_turns = 0;
      refill_rack(cur, &rec.drawn, int(log_.turns.size()));
      if (racks_[cur].empty() && bag_.size() == 0) {
        rack_emptied = true;
      }
    } else if (m.type() == MoveType::EXCHANGE) {
      // Draw the replacements before the surrendered tiles rejoin the bag, so
      // this exchange cannot draw back what it just gave up.
      refill_rack(cur, &rec.drawn, int(log_.turns.size()));
      for (int i = 0; i < n_glyphs; ++i) bag_.put_back(m.glyph(i).rack_tile());
      ++consecutive_zero_turns;
    } else {
      ++consecutive_zero_turns;
    }

    rec.move = std::move(m);

    // Both seats observe every move, so stateful agents can mirror the game.
    players_[0]->observe_move(rec.move);
    players_[1]->observe_move(rec.move);

    rec.cumulative_scores = scores_;
    log_.turns.push_back(std::move(rec));

    if (rack_emptied) {
      // Going out earns twice the opponent's remaining tile values and the
      // opponent loses nothing: the tournament convention, not the +N/-N rule
      // of some rulebooks.
      int opp = 1 - cur;
      int opp_remain = racks_[opp].point_value();
      // game_end() reads how a game ended from the score adjustments, so a
      // leftover rack of blanks alone, worth nothing, would hide the end. Two
      // blanks left in one rack when the other empties is rare enough to
      // assume away rather than record (debug-only: a release game would
      // rather label its end as unfinished than stop).
      DEBUG_ASSERT(opp_remain > 0, "the leftover rack is worth nothing: all blanks");
      scores_[cur] += 2 * opp_remain;
      log_.end_reason = "out";
      break;
    }
    if (consecutive_zero_turns >= kMaxConsecutiveZero) {
      // Stalemate: each player subtracts their remaining tile values.
      DEBUG_ASSERT(racks_[0].point_value() + racks_[1].point_value() > 0,
                   "both leftover racks are worth nothing: all blanks");
      for (int p = 0; p < 2; ++p) scores_[p] -= racks_[p].point_value();
      log_.end_reason = "stalemate";
      break;
    }
    // Checked after the natural ends, so a game that ends exactly at the cap
    // counts as finished. See set_max_plies for the bag condition.
    if (max_plies_ > 0 && (int)log_.turns.size() >= max_plies_ &&
        log_.turns.back().bag_size_before > 0) {
      log_.end_reason = "truncated";
      break;
    }
    cur = 1 - cur;
  }
  if (log_.end_reason.empty()) log_.end_reason = "max_turns";
  log_.final_scores = scores_;
  log_.final_racks = {racks_[0], racks_[1]};
}

}  // namespace scribblez
