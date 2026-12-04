#pragma once

// The hasty-rollout task as both the CPU reference and the CUDA kernel see
// it: plain structs with no engine dependencies, so one header compiles under
// g++ (C++26) and nvcc alike. A rollout from a start (a candidate applied to
// the board): seat the opponent's known leave if the group has one, shuffle
// the rest of the unseen pool, draw the rest of the opponent's rack and then
// our refill, each player's exchanged tiles going back after its own refill
// (if our move went out with the bag empty, the game is over here), the
// opponent plays its top-equity move, we play ours, and the rollout stops at
// a leaf for the value network to value, whatever the bag holds. The outcome
// is exact, the score differential with the play-out bonus, only when a
// player went out within those plies.
// Both sides draw with the same counter-based generator, so rollout i holds
// the same racks on either, and the outcomes compare exactly.
// docs/plans/gpu_hasty_rollouts.md is the design.

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SCRIBBLEZ_HD __host__ __device__
#else
#define SCRIBBLEZ_HD
#endif

namespace scribblez::rollout_abi {

constexpr int kBoardSize = 15;
constexpr int kSquares = kBoardSize * kBoardSize;
constexpr int kRackSize = 7;
constexpr int kTileKinds = 27;  // A..Z, then the blank (26)
constexpr int kBlankTile = 26;
// The unseen pool (at most 100 - 1 tiles). An exchange's tiles go back into
// the slots its draw freed, so the bag never outgrows it.
constexpr int kBagCap = 100;
// A rollout's plies: the opponent's reply, then ours.
constexpr int kRolloutPlies = 2;

// Glyph codes as Board stores them: 0 empty, 1..26 a natural letter,
// 27..52 a blank designated A..Z.
SCRIBBLEZ_HD inline int glyph_letter(uint8_t code) { return code <= 26 ? code - 1 : code - 27; }
SCRIBBLEZ_HD inline bool glyph_is_blank(uint8_t code) { return code >= 27; }

// A move in Move's own field layout (type, direction, lane, placed glyphs,
// placed-square mask, score), so a device move and a host Move compare
// field by field. An exchange lists its glyphs ascending by tile (A..Z, then
// the blank as code 53), as Move::exchange does.
struct PackedMove {
  uint8_t type = 2;  // 0 PLAY, 1 EXCHANGE, 2 PASS
  uint8_t horizontal = 1;
  uint8_t start = 0;
  uint8_t num_glyphs = 0;
  uint8_t glyphs[kRackSize] = {};
  uint8_t pad = 0;
  uint16_t square_mask = 0;
  uint16_t score = 0;
};

// One rollout's result. Player 0 is us (the leave holder), player 1 the
// opponent, who moves first. `moves[0]` is the opponent's, `moves[1]` ours;
// when the opponent plays out, ours is a PASS and `game_over` is set after
// the first ply.
struct RolloutResult {
  int16_t diff = 0;  // our score minus the opponent's, after the rollout
  uint8_t game_over = 0;
  uint8_t pad = 0;
  PackedMove moves[kRolloutPlies];
};

// A rollout's end state, left in device memory for the leaf encoder kernel,
// which builds the value network model's input rows from it there; nothing comes
// back to the host. Player 0 is us, 1 the opponent.
struct LeafState {
  uint8_t squares[kSquares];
  uint8_t racks[2][kTileKinds];   // after the refills
  uint8_t leaves[2][kTileKinds];  // after each player's last move, before its draw
  int scores[2];
  uint8_t bag_size;
  uint8_t game_over;
  uint8_t pad[2];
  uint32_t cross_mask[2][kSquares];  // per view, as the rollout left them
};

// My belief about the opponent's leave, for a leaf row in belief mode
// (encoding/value_net_input_encoder.h): belief::LeaveSummary in floats.
struct OppBelief {
  float expected[kTileKinds];  // the expected count of each kind in the leave
  float theta[kTileKinds];     // the belief's per-tile tilt
  float value_mean;            // of the leave's value, in points
  float value_sd;
  float a;
  float b;
  int32_t length;  // of the leave
};

// The beliefs of host-built leaves' belief-mode rows: row i reads
// beliefs[row_belief[i]], and is known mode where row_belief is null or
// row_belief[i] < 0.
struct HostBeliefs {
  const OppBelief* beliefs = nullptr;
  int count = 0;
  const int32_t* row_belief = nullptr;
};

// What a rollout settled exactly, for the maps of docs/plans/subtree_bot.md
// ("Sims"), from player 0's side. Per square: who filled it during the
// rollout's plies and whether in a bingo (encoding/square_fates.h's classes,
// which hasty_rollout_task.cpp asserts these match), with the signed points
// of that move; a square still empty at the end stays empty for certain when
// the game ended there, and is otherwise open, for the value network to
// complete. Likewise who went out and the net end-of-game rack adjustment
// (game/game_end.h's net from player 0's side), open when the game did not
// end. Squares filled at the start carry no label.
constexpr int8_t kFateFilledAtStart = -1;
constexpr int8_t kFateStaysEmpty = 4;
constexpr int8_t kFateOpen = 5;
constexpr int kFateClasses = 5;     // the settled classes, 0 to kFateStaysEmpty
constexpr int kWentOutClasses = 3;  // 0 us, 1 the opponent, 2 nobody
constexpr int8_t kWentOutOpen = -1;

// The class of a square `player` fills, in a bingo or not.
SCRIBBLEZ_HD constexpr int8_t placer_fate(int player, bool bingo) {
  return int8_t((player == 0 ? 0 : 2) + (bingo ? 0 : 1));
}

struct RolloutFates {
  int8_t fate[kSquares];
  int16_t points[kSquares];  // 0 unless the rollout's plies filled the square
  int8_t went_out;
  int16_t end_points;  // 0 when open
};

// A start's rollouts summed into its maps. Each rollout contributes what it
// settled and, where it stopped at a leaf, the value network's prediction of
// the rest (add_square_completion, add_end_completion): per square, each
// class's probability (1 or 0 when settled) and its square, and the expected
// points (the move's when settled) and their square; who went out and the
// end-of-game points likewise; and the rollouts counted. A sum of squares is
// of each rollout's expected value, so sq_sum / n - mean^2 is the rollouts'
// spread, the sampling noise of the mean; the network's own variance of what
// it predicted is summed apart (*_leaf_var), for its calibration and for
// the variance a rollout played to the end would show. The sums are float
// for the completion's sake. The device's sums match the CPU reference's
// (sim/sim_maps.h says how closely).
struct SimMaps {
  float class_sum[kFateClasses][kSquares];
  float class_sq_sum[kFateClasses][kSquares];
  float points_sum[kSquares];
  float points_sq_sum[kSquares];
  float points_leaf_var[kSquares];
  float went_out_sum[kWentOutClasses];
  float went_out_sq_sum[kWentOutClasses];
  float end_points_sum;
  float end_points_sq_sum;
  float end_points_leaf_var;
  float sims;
};

// Adds square `sq` of one rollout's fates to `m`. An open or unlabelled
// square adds nothing. The square of the points is taken in integers, so no
// compiler fuses it with the add: both sides round the same way.
SCRIBBLEZ_HD inline void add_square_fate(SimMaps& m, int sq, const RolloutFates& f) {
  const int fate = f.fate[sq];
  if (fate < 0 || fate >= kFateClasses) return;
  m.class_sum[fate][sq] += 1.0f;
  m.class_sq_sum[fate][sq] += 1.0f;
  const int p = f.points[sq];
  m.points_sum[sq] += float(p);
  m.points_sq_sum[sq] += float(p * p);
}

// Adds one rollout's end of game and its count to `m`.
SCRIBBLEZ_HD inline void add_end_fate(SimMaps& m, const RolloutFates& f) {
  m.sims += 1.0f;
  if (f.went_out < 0) return;
  m.went_out_sum[f.went_out] += 1.0f;
  m.went_out_sq_sum[f.went_out] += 1.0f;
  const int p = f.end_points;
  m.end_points_sum += float(p);
  m.end_points_sq_sum += float(p * p);
}

// One chunk's value network continuation heads, each output's rows in its
// export layout (nn/model_specs.h's OwnershipOutput, SquarePointsOutput,
// GoingOutOutput and EndPointsOutput; gpu_rollout_values.cpp asserts the
// widths). They are from the side of the player who moved last, which at a
// rollout's leaf is player 0, so their classes are the maps' own.
struct LeafHeadRows {
  const float* ownership;      // kOwnershipFloats a row: per class, a plane of logits
  const float* square_points;  // kSquarePointsFloats a row: a mean plane, a variance plane
  const float* going_out;      // kWentOutClasses logits a row
  const float* end_points;     // 2 a row: mean, variance
};
constexpr int kOwnershipFloats = kFateClasses * kSquares;
constexpr int kSquarePointsFloats = 2 * kSquares;
constexpr int kEndPointsFloats = 2;
// The heads' points unit (encoding/input_encoder.h's kScoreDiffInputScale).
constexpr float kLeafPointsScale = 100.0f;

// Adds to sum[c * stride] the softmax of logits[c * stride], c < classes,
// and its square to sq_sum[c * stride].
SCRIBBLEZ_HD inline void add_softmax(float* sum, float* sq_sum, const float* logits, int classes,
                                     int stride) {
  constexpr int kMaxClasses = kFateClasses > kWentOutClasses ? kFateClasses : kWentOutClasses;
  float e[kMaxClasses];
  float top = logits[0];
  for (int c = 1; c < classes; ++c) top = fmaxf(top, logits[c * stride]);
  float total = 0.0f;
  for (int c = 0; c < classes; ++c) {
    e[c] = expf(logits[c * stride] - top);
    total += e[c];
  }
  for (int c = 0; c < classes; ++c) {
    const float p = e[c] / total;
    sum[c * stride] += p;
    sq_sum[c * stride] += p * p;
  }
}

// Adds a predicted mean and variance, in the heads' unit, to the sums of
// points, of their squares and of the network's variance, in points.
SCRIBBLEZ_HD inline void add_moments(float& sum, float& sq_sum, float& var_sum, float mean,
                                     float var) {
  const float p = mean * kLeafPointsScale;
  sum += p;
  sq_sum += p * p;
  var_sum += var * (kLeafPointsScale * kLeafPointsScale);
}

// Adds square `sq` of a rollout that stopped at a leaf, if the rollout left
// it open: the leaf's row `row` of the heads.
SCRIBBLEZ_HD inline void add_square_completion(SimMaps& m, int sq, const RolloutFates& f,
                                               const LeafHeadRows& h, int row) {
  if (f.fate[sq] != kFateOpen) return;
  add_softmax(&m.class_sum[0][sq], &m.class_sq_sum[0][sq],
              h.ownership + row * kOwnershipFloats + sq, kFateClasses, kSquares);
  const float* points = h.square_points + row * kSquarePointsFloats;
  add_moments(m.points_sum[sq], m.points_sq_sum[sq], m.points_leaf_var[sq], points[sq],
              points[kSquares + sq]);
}

// Adds the end of the game of a rollout that stopped at a leaf, if open.
SCRIBBLEZ_HD inline void add_end_completion(SimMaps& m, const RolloutFates& f,
                                            const LeafHeadRows& h, int row) {
  if (f.went_out != kWentOutOpen) return;
  add_softmax(m.went_out_sum, m.went_out_sq_sum, h.going_out + row * kWentOutClasses,
              kWentOutClasses, 1);
  const float* end = h.end_points + row * kEndPointsFloats;
  add_moments(m.end_points_sum, m.end_points_sq_sum, m.end_points_leaf_var, end[0], end[1]);
}

// A rollout's start, flattened: a candidate applied to the board, so we
// (player 0, the chooser) have just moved and hold `leave`; the opponent
// moves next. Cross-check arrays are per view (0 = the natural frame's rows,
// 1 = its columns), in view coordinates, as Board keeps them.
struct PositionAbi {
  uint8_t squares[kSquares] = {};
  uint32_t cross_mask[2][kSquares] = {};
  int16_t cross_score[2][kSquares] = {};
  uint8_t cross_has_neighbor[2][kSquares] = {};
  uint8_t leave[kTileKinds] = {};    // our leave, as counts
  uint8_t returned[kRackSize] = {};  // an exchange's tiles, back in the bag after our refill
  uint8_t num_returned = 0;
  // The opponent's exchanged tiles when its last move was an exchange, back in
  // the bag after its refill (its known leave seated, the rest drawn).
  uint8_t opp_returned[kRackSize] = {};
  uint8_t num_opp_returned = 0;
  int num_tiles = 0;  // tiles on the board
  int scores[2] = {0, 0};
  uint32_t group = 0;
};

// What a group of starts shares: the unseen pool as the chooser saw it before
// moving, the seed, and the opponents' known leaves, one per rollout index.
// Rollout i of every start in the group draws the same opponent rack and the
// same bag order, so the starts' outcomes are paired.
struct GroupAbi {
  uint8_t pool[kBagCap] = {};  // ascending by tile
  int pool_size = 0;
  uint64_t seed = 0;
  // Rollout i's opponent leave is leaves[leave_base + i] for i < num_leaves;
  // without one, the opponent's whole rack is drawn.
  uint32_t leave_base = 0;
  uint32_t num_leaves = 0;
};

// An opponent's known leave, up to a full rack (a pass keeps all seven):
// `n` tile codes, ascending.
struct OppLeaveAbi {
  uint8_t tiles[kRackSize] = {};
  uint8_t n = 0;
};

// One rollout of a batch: start `position`, rollout index `rollout` (which
// keys its draws).
struct RolloutTask {
  uint32_t position = 0;
  uint32_t rollout = 0;
};

// ---- The draw ----
// Philox4x32-10 (Salmon et al.), keyed by the batch seed and counted by
// (rollout, block, stream): random number k of a rollout's stream is output
// k % 4 of block k / 4. The deal's shuffle and exchanges' put-backs read
// separate streams, so an exchange shifts no shuffle's numbers.

SCRIBBLEZ_HD inline uint32_t philox_mulhi(uint32_t a, uint32_t b) {
  return uint32_t((uint64_t(a) * uint64_t(b)) >> 32);
}

SCRIBBLEZ_HD inline void philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                                       uint32_t k0, uint32_t k1, uint32_t out[4]) {
  for (int r = 0; r < 10; ++r) {
    const uint32_t hi0 = philox_mulhi(0xD2511F53u, c0), lo0 = 0xD2511F53u * c0;
    const uint32_t hi1 = philox_mulhi(0xCD9E8D57u, c2), lo1 = 0xCD9E8D57u * c2;
    const uint32_t n0 = hi1 ^ c1 ^ k0, n1 = lo1, n2 = hi0 ^ c3 ^ k1, n3 = lo0;
    c0 = n0;
    c1 = n1;
    c2 = n2;
    c3 = n3;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  out[0] = c0;
  out[1] = c1;
  out[2] = c2;
  out[3] = c3;
}

constexpr uint32_t kShuffleStream = 0;
constexpr uint32_t kPutBackStream = 1;

SCRIBBLEZ_HD inline uint32_t rollout_rand(uint64_t seed, uint32_t rollout, uint32_t stream,
                                          uint32_t k) {
  uint32_t out[4];
  philox4x32_10(rollout, k >> 2, stream, 0u, uint32_t(seed), uint32_t(seed >> 32), out);
  return out[k & 3u];
}

// The bag as a rollout sees it: the pool's tiles, shuffled once the deal has
// seated the opponent's known leave, then drawn from both ends, ours (player
// 0) from the front and the opponent's from the back. A player's k-th tile so
// sits at a fixed position however many tiles the other player draws, and
// rollout i of every start in a group shuffles the same pool the same way:
// the starts' draws stay paired after their moves draw different counts.
struct Bag {
  uint8_t tiles[kBagCap];
  int front = 0;  // tiles[front, back) are in the bag
  int back = 0;
  int put_backs = 0;  // the put-back stream's numbers used

  SCRIBBLEZ_HD int remaining() const { return back - front; }

  // Fisher-Yates over the bag.
  SCRIBBLEZ_HD void shuffle(uint64_t seed, uint32_t rollout) {
    for (int i = back - 1; i > front; --i) {
      const uint32_t span = uint32_t(i - front + 1);
      const int j = front + int(rollout_rand(seed, rollout, kShuffleStream, uint32_t(i)) % span);
      const uint8_t t = tiles[i];
      tiles[i] = tiles[j];
      tiles[j] = t;
    }
  }

  SCRIBBLEZ_HD uint8_t draw(int player) { return player == 0 ? tiles[front++] : tiles[--back]; }

  // Returns `t` for `player`, who drew at least as many tiles as it returns
  // since its last put-back: into the slot at its end that a draw freed, then
  // swapped with a uniformly random tile of the bag. Every order stays equally
  // likely, and the other player's tiles keep their positions, one of them
  // replaced by `t`.
  SCRIBBLEZ_HD void put_back(uint8_t t, int player, uint64_t seed, uint32_t rollout) {
    const int end = player == 0 ? --front : back++;
    const uint32_t k = uint32_t(put_backs++);
    const int r =
      front + int(rollout_rand(seed, rollout, kPutBackStream, k) % uint32_t(remaining()));
    tiles[end] = tiles[r];
    tiles[r] = t;
  }
};

// Removes one `tile` from the bag before its shuffle, keeping the rest in
// order: how the opponent's known leave leaves the pool.
SCRIBBLEZ_HD inline void remove_from_bag(Bag& bag, uint8_t tile) {
  for (int i = bag.front; i < bag.back; ++i) {
    if (bag.tiles[i] != tile) continue;
    for (int j = i + 1; j < bag.back; ++j) bag.tiles[j - 1] = bag.tiles[j];
    --bag.back;
    return;
  }
}

// How many tiles a rack of `held` tiles draws from a bag of `remaining`.
SCRIBBLEZ_HD inline int refill_draw(int remaining, int held) {
  const int want = kRackSize - held;
  return remaining < want ? remaining : want;
}

}  // namespace scribblez::rollout_abi
