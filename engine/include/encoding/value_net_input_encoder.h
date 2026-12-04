#pragma once

// The DeepBot leaf evaluation model's input (py/scribblez/value_net/
// model.py): a rollout's leaf, after one player moved from a full rack and the
// other replied, neither drawing. The row is from the side of the player who
// just moved. The opponent's leave is either known (known mode) or a belief
// about it (belief mode, docs/plans/deep_bot_belief_value_net.md). The unseen tiles
// are every tile on neither the board nor my leave: the opponent's leave and
// the pool both refills come from.
//
// A row is kSpatialPlanes 15x15 planes, channel-major, then kScalarFloats
// scalars.
//
//   Spatial
//     board         BoardPlanes (31)
//     cross-checks  horizontal then vertical (52)
//   Scalars: four per-tile blocks of TILE_KINDS each, by Tile code, so that a
//   model reads a tile's four together
//     my leave's counts, unscaled
//     the opponent's counts: the leave's in known mode, the expected counts
//       under the belief in belief mode, unscaled
//     the unseen tiles' counts, unscaled
//     the belief's per-tile tilt (belief::LeaveParams::theta); 0 in known mode
//   then the globals
//     the score differential / kScoreDiffInputScale
//     my static leave value / kLeaveValueScale
//     the opponent's: its mean and standard deviation / kLeaveValueScale; the
//       leave's own value and 0 in known mode
//     the belief's a and b; 0 in known mode
//     the opponent's leave length / RACK_SIZE
//     the mode flag: 1 in belief mode
//     the pool size (the unseen tiles less the opponent's leave) / kCountScale
//     the bag after both refills, one-hot (kBagBuckets)
//
// The tilt has slots of its own rather than sharing the counts': it is
// relative to the pool's prior, so its 0 means "as likely as a uniform draw",
// where a count's 0 means "absent". An expected count is its own concrete
// count when the leave is known, so the opponent's block means the same in
// both modes.
//
// The bag after both refills holds the tiles on neither the board nor two
// full racks: the pool less what refills both leaves, and the bag the opponent
// moves with, since their own draw is in the pool. Its buckets are 0 (the
// refills exhaust it) through 7, each exact, then 8 or more: a play of up to 7
// tiles empties a bag of 7 or fewer, and whether the opponent's next move can
// empty it, so that a bingo ends the game, turns on this count. The row's
// counts imply it, but a trained trunk placed that step a tile late when the
// opponent threatened a bingo, valuing a play that leaves one tile in the bag
// like one that empties it, so the row states it outright.

#include "belief/leave_summary.h"
#include "encoding/board_planes.h"
#include "encoding/input_encoder.h"
#include "game/board.h"
#include "game/rack.h"

namespace scribblez {

class Dictionary;
class LeaveValues;

// The format version of the value network model's input. Bump it whenever a row's
// layout or meaning changes; checkpoints and models stamp it.
inline constexpr int kValueNetFormatVersion = 3;

// Everything the encoder reads, from the side of the player who just moved.
struct ValueNetInput {
  const Board* board;
  Rack my_leave;
  Rack opp_leave;  // known mode's; unread in belief mode
  int score_diff;  // my score minus the opponent's
  // Belief mode when set: my belief about the opponent's leave, over the same
  // leave values the encoder is given.
  const belief::LeaveSummary* opp_belief = nullptr;
};

struct ValueNetInputEncoder {
  static constexpr int kSpatialPlanes = BoardPlanes::kPlanes + kCrossCheckPlanes;  // 83

  static constexpr int kMyLeave0 = 0;
  static constexpr int kOppLeave0 = kMyLeave0 + TILE_KINDS;
  static constexpr int kUnseen0 = kOppLeave0 + TILE_KINDS;
  static constexpr int kOppTilt0 = kUnseen0 + TILE_KINDS;
  static constexpr int kPerTileBlocks = 4;
  static constexpr int kScoreDiff = kOppTilt0 + TILE_KINDS;  // the first global
  static constexpr int kMyLeaveValue = kScoreDiff + 1;
  static constexpr int kOppLeaveValueMean = kMyLeaveValue + 1;
  static constexpr int kOppLeaveValueSd = kOppLeaveValueMean + 1;
  static constexpr int kOppTiltA = kOppLeaveValueSd + 1;
  static constexpr int kOppTiltB = kOppTiltA + 1;
  static constexpr int kOppLeaveLength = kOppTiltB + 1;
  static constexpr int kBeliefMode = kOppLeaveLength + 1;
  static constexpr int kPoolSize = kBeliefMode + 1;
  static constexpr int kBagAfterRefills0 = kPoolSize + 1;
  static constexpr int kBagBuckets = 9;  // 0 through 7, then 8 or more
  static constexpr int kScalarFloats = kBagAfterRefills0 + kBagBuckets;  // 126

  static constexpr int kSpatialFloats = kSpatialPlanes * kBoardCells;
  static constexpr int kInputFloats = kSpatialFloats + kScalarFloats;

  static constexpr float kLeaveValueScale = 25.0f;
  static constexpr float kCountScale = 100.0f;

  // The bag bucket of a board with `off_board` tiles not on it.
  static int bag_bucket(int off_board);

  // Writes kInputFloats into `out`, in belief mode if `in.opp_belief` is set
  // and known mode otherwise. Builds the board's move-generation caches from
  // `dict` if needed.
  static void encode(const ValueNetInput& in, const Dictionary& dict,
                     const LeaveValues& leave_values, float* out);
};

}  // namespace scribblez
