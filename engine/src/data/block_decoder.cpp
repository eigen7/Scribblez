#include "data/block_decoder.h"

#include "data/action_value_log.h"
#include "data/binary_log.h"
#include "data/data_loader.h"
#include "data/forgone_play_log.h"
#include "data/luck_log.h"
#include "training/action_value_task.h"
#include "training/draw_value_task.h"
#include "training/rack_inference_task.h"
#include "training/training_task.h"
#include "training/value_net_task.h"
#include "util/assert.h"
#include "util/exception.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>

namespace scribblez {
namespace binlog {

namespace {

const GameMetadata& metadata(const char* buf, uint32_t game_idx) {
  return reinterpret_cast<const GameMetadata*>(buf + sizeof(FileHeader))[game_idx];
}

int eligible_end(const char* buf, uint32_t game_idx) {
  return metadata(buf, game_idx).eligible_end;
}

}  // namespace

int BlockDecoder::input_floats_for(DecodeTask task, const InputEncodingSpec& spec) {
  switch (task) {
    case DecodeTask::kPositionEval:
      return input_floats(spec);
    case DecodeTask::kRackInference:
    case DecodeTask::kPublicRackInference:
      return RackInferenceTask::kInputFloats;
    case DecodeTask::kValueNet:
      return ValueNetTask::kInputFloats;
    case DecodeTask::kDrawValue:
      return DrawValueTask::kInputFloats;
    case DecodeTask::kActionValue:
      return ActionValueTrainTask::kInputFloats;
    case DecodeTask::kActionValueEval:
      return ActionValueEvalTask::kInputFloats;
  }
  std::abort();  // unreachable: the switch covers every DecodeTask
}

int BlockDecoder::label_floats_for(DecodeTask task) {
  switch (task) {
    case DecodeTask::kPositionEval:
      return kLabelFloats;
    case DecodeTask::kRackInference:
    case DecodeTask::kPublicRackInference:
      return RackInferenceTask::kLabelFloats;
    case DecodeTask::kValueNet:
      return ValueNetTask::kLabelFloats;
    case DecodeTask::kDrawValue:
      return DrawValueTask::kLabelFloats;
    case DecodeTask::kActionValue:
      return ActionValueTrainTask::kLabelFloats;
    case DecodeTask::kActionValueEval:
      return ActionValueEvalTask::kLabelFloats;
  }
  std::abort();  // unreachable: the switch covers every DecodeTask
}

EligibleSpan BlockDecoder::row_turns(DecodeTask task, const GameMetadata& meta) {
  switch (task) {
    case DecodeTask::kValueNet:
      // The game's last turn ended it.
      return {meta.eligible_begin, std::max(int(meta.eligible_begin), int(meta.num_turns) - 1)};
    case DecodeTask::kPositionEval:
    case DecodeTask::kRackInference:
    case DecodeTask::kPublicRackInference:
    case DecodeTask::kDrawValue:
    // The region the labeled turns are drawn from; the DataLoader's rows are
    // the labeled turns themselves.
    case DecodeTask::kActionValue:
    case DecodeTask::kActionValueEval:
      return {meta.eligible_begin, meta.eligible_end};
  }
  std::abort();  // unreachable: the switch covers every DecodeTask
}

bool BlockDecoder::reads_forgone(DecodeTask task) {
  return task == DecodeTask::kRackInference || task == DecodeTask::kPublicRackInference;
}

bool BlockDecoder::reads_action_values(DecodeTask task) {
  return task == DecodeTask::kActionValue || task == DecodeTask::kActionValueEval;
}

bool BlockDecoder::has_belief_mode(DecodeTask task) {
  return task == DecodeTask::kValueNet || reads_action_values(task);
}

GameLog BlockDecoder::game_view(const char* buf, uint32_t game_idx, uint32_t* sampled_turn) {
  return make_game_view(buf, game_idx, scratch_, sampled_turn);
}

void BlockDecoder::decode(const char* buf, const std::string& path, int64_t local_start,
                          int64_t n_rows, const uint8_t* transposes, bool post_move,
                          int64_t output_row_start, float* output) {
  const FileHeader* hdr = reinterpret_cast<const FileHeader*>(buf);
  if (hdr->magic != kMagic) {
    std::cerr << "BlockDecoder: bad magic in " << path << "\n";
    return;
  }
  if (hdr->version != kVersion) {
    std::cerr << "BlockDecoder: version mismatch in " << path << " (file=" << hdr->version
              << " code=" << kVersion << ")\n";
    return;
  }

  for (int64_t i = 0; i < n_rows; ++i) {
    const uint32_t game_idx = local_start + i;
    uint32_t sampled = 0;
    const GameLog g = game_view(buf, game_idx, &sampled);
    pos_.encode_row<PositionEvalTask>(g, int(sampled), post_move, {.transpose = transposes[i] != 0},
                                      output + (output_row_start + i) * row_floats_);
  }
}

void BlockDecoder::decode_one(const char* buf, const std::string& path, uint32_t game_idx,
                              uint32_t turn_idx, RowAugment augment, bool post_move,
                              int64_t output_row, float* output, const Sidecars& sidecars) {
  RELEASE_ASSERT((sidecars.forgone != nullptr) == reads_forgone(task_));
  RELEASE_ASSERT(augment.opp_leave == kOppLeaveTrue || has_belief_mode(task_));
  const FileHeader* hdr = reinterpret_cast<const FileHeader*>(buf);
  if (hdr->magic != kMagic) {
    std::cerr << "BlockDecoder: bad magic in " << path << "\n";
    return;
  }
  if (hdr->version != kVersion) {
    std::cerr << "BlockDecoder: version mismatch in " << path << " (file=" << hdr->version
              << " code=" << kVersion << ")\n";
    return;
  }
  const GameLog g = game_view(buf, game_idx, nullptr);
  float* out = output + output_row * row_floats_;
  // The rack inference tasks encode the pre-move position (the leave is
  // inferred before the observer moves), and the value network task the post-move
  // one (a rollout leaf follows a move), so they ignore the caller's post_move
  // flag.
  switch (task_) {
    case DecodeTask::kPositionEval:
      pos_.encode_row<PositionEvalTask>(g, int(turn_idx), post_move, augment, out);
      return;
    case DecodeTask::kRackInference:
      decode_leave_row<RackInferenceTask>(buf, path, g, game_idx, turn_idx, augment, out,
                                          *sidecars.forgone);
      return;
    case DecodeTask::kPublicRackInference:
      // A public row already withholds the private history; hiding it would
      // only widen the target's leave pool, with no input to say so.
      decode_leave_row<PublicRackInferenceTask>(
        buf, path, g, game_idx, turn_idx, {.transpose = augment.transpose}, out, *sidecars.forgone);
      return;
    case DecodeTask::kValueNet:
      pos_.encode_row<ValueNetTask>(
        g, int(turn_idx), /*post_move=*/true, augment, out, /*forgone=*/{},
        opp_leave_override(buf, path, game_idx, turn_idx, augment.opp_leave, sidecars.belief));
      if (sidecars.luck) {
        const std::span<const LuckEntry> refills = sidecars.luck->game(game_idx);
        const int mover = g.records[turn_idx].player;
        float* labels = out + ValueNetTask::kInputFloats;
        labels[ValueNetTask::kLuckOffset] = luck_of_row(refills, int(turn_idx), mover);
        labels[ValueNetTask::kLuckNetworkOffset] =
          luck_of_row(refills, int(turn_idx), mover, /*network=*/true);
      }
      return;
    case DecodeTask::kDrawValue:
      decode_draw_row(g, game_idx, turn_idx, augment.transpose, out);
      return;
    case DecodeTask::kActionValue:
      decode_action_value_row<ActionValueTrainTask>(buf, path, g, game_idx, turn_idx, augment, out,
                                                    sidecars);
      return;
    case DecodeTask::kActionValueEval:
      decode_action_value_row<ActionValueEvalTask>(buf, path, g, game_idx, turn_idx, augment, out,
                                                   sidecars);
      return;
  }
}

template <typename Task>
void BlockDecoder::decode_action_value_row(const char* buf, const std::string& path,
                                           const GameLog& g, uint32_t game_idx, uint32_t turn_idx,
                                           RowAugment augment, float* out,
                                           const Sidecars& sidecars) {
  RELEASE_ASSERT(sidecars.action_values && sidecars.belief);
  // Always in belief mode: the labels were valued under the turn's belief.
  pos_.encode_row<Task>(
    g, int(turn_idx), /*post_move=*/false, augment, out, /*forgone=*/{},
    opp_leave_override(buf, path, game_idx, turn_idx, kOppLeaveBelief, sidecars.belief));
  const ActionValueSidecar& labels = *sidecars.action_values;
  Task::encode_moves(labels.moves(labels.find(game_idx, int(turn_idx))),
                     pos_.rack(g.records[turn_idx].player), augment.transpose, augment.seed, out);
}

void BlockDecoder::decode_draw_row(const GameLog& g, uint32_t game_idx, uint32_t turn_idx,
                                   bool transpose, float* out) {
  std::fill(out, out + DrawValueTask::kRowFloats, 0.0f);
  float* labels = out + DrawValueTask::kInputFloats;
  labels[DrawValueTask::kEventOffset] = float(game_idx);
  labels[DrawValueTask::kEventOffset + 1] = float(turn_idx);
  const int t = int(turn_idx);
  if (t + 1 >= g.num_records || g.records[t].drawn.empty()) return;
  // The view fills in only the records' moves and draws; the racks need a
  // replay, through the opponent's next turn.
  complete_turn_records(g, t + 2, scratch_);
  const TurnRecord& rec = g.records[t];
  const Rack& opp_rack = g.records[t + 1].rack_before;
  context_.resize(ValueNetTask::kRowFloats);
  pos_.encode_row<ValueNetTask>(g, t, /*post_move=*/true, {.transpose = transpose}, context_.data(),
                                /*forgone=*/{}, {.leave = &opp_rack});
  std::copy_n(context_.data(), DrawValueTask::kContextFloats, out);
  std::copy_n(context_.data() + ValueNetTask::kInputFloats + ValueNetTask::kWldOffset,
              WldTarget::kDims[0], labels + DrawValueTask::kWldOffset);
  for (int i = 0; i < rec.drawn.size(); ++i)
    out[DrawValueTask::kContextFloats + rec.drawn.tiles()[size_t(i)]] += 1.0f;
  // The bag: what the drawer cannot see less the opponent's rack, and less an
  // exchange's tiles, which rejoin it only after the draw.
  Rack leave = rec.rack_before;
  for (int i = 0; i < rec.move.num_glyphs(); ++i) leave.remove(rec.move.glyph(i).rack_tile());
  TileCounts bag = pos_.enc().board().unseen_tiles(leave);
  bag.remove(opp_rack.counts());
  if (rec.move.type() == MoveType::EXCHANGE)
    for (int i = 0; i < rec.move.num_glyphs(); ++i) bag.remove(rec.move.glyph(i).rack_tile());
  for (int k = 0; k < TILE_KINDS; ++k)
    labels[DrawValueTask::kBagOffset + k] = float(bag.count(Tile::of(k)));
  labels[DrawValueTask::kDrewOffset] = 1.0f;
  labels[DrawValueTask::kSpreadOffset] =
    float(rec.cumulative_scores[rec.player] - rec.cumulative_scores[1 - rec.player]);
}

template <typename Task>
void BlockDecoder::decode_leave_row(const char* buf, const std::string& path, const GameLog& g,
                                    uint32_t game_idx, uint32_t turn_idx, RowAugment augment,
                                    float* out, const ForgoneSidecar& forgone) {
  if (int(turn_idx) >= eligible_end(buf, game_idx)) {
    throw util::Exception("{}: game {} turn {} is past the eligible region", path, game_idx,
                          turn_idx);
  }
  pos_.encode_row<Task>(g, int(turn_idx), /*post_move=*/false, augment, out,
                        forgone.game(game_idx));
}

OppLeaveOverride BlockDecoder::opp_leave_override(const char* buf, const std::string& path,
                                                  uint32_t game_idx, uint32_t turn_idx,
                                                  int opp_leave, const BeliefSidecar* belief) {
  if (opp_leave == kOppLeaveTrue) return {};
  if (!belief) throw util::Exception("{}: a belief-mode or drawn row needs its .belief", path);
  const std::span<const BeliefEntry> entries = belief->game(game_idx);
  const int k = int(turn_idx) - int(metadata(buf, game_idx).eligible_begin);
  if (k < 0 || k >= int(entries.size())) return {};
  if (opp_leave == kOppLeaveBelief) {
    opp_belief_ = LeaveBelief::unpack(entries[size_t(k)]);
    return {.belief = &opp_belief_};
  }
  if (opp_leave >= belief->draws()) {
    throw util::Exception("{}: draw {} asked of a .belief holding {}", path, opp_leave,
                          belief->draws());
  }
  opp_draw_ = belief->draw(game_idx, size_t(k), opp_leave);
  return {.leave = &opp_draw_};
}

const Board& BlockDecoder::replay_board(const char* buf, uint32_t game_idx, uint32_t turn_idx) {
  const GameLog g = game_view(buf, game_idx, nullptr);
  pos_.replay_to_sampled(g, int(turn_idx), /*post_move=*/false);
  return pos_.enc().board();
}

ReplayedTurn BlockDecoder::replay_turn(const char* buf, const std::string& path, uint32_t game_idx,
                                       uint32_t turn_idx, const BeliefSidecar& belief,
                                       const Dictionary& dict) {
  const GameLog g = game_view(buf, game_idx, nullptr);
  const int mover = pos_.replay_to_sampled(g, int(turn_idx), /*post_move=*/false);
  const OppLeaveOverride opp =
    opp_leave_override(buf, path, game_idx, turn_idx, kOppLeaveBelief, &belief);
  const Board& board = pos_.enc().board();
  board.ensure_movegen_caches(dict);
  return {.board = &board,
          .rack = &pos_.rack(mover),
          .my_score = pos_.enc().score(mover),
          .opp_score = pos_.enc().score(1 - mover),
          .bag = pos_.bag_size(),
          .opp_belief = opp.belief};
}

}  // namespace binlog
}  // namespace scribblez
