#include "data/block_decoder.h"

#include "data/binary_log.h"
#include "data/data_loader.h"
#include "data/forgone_play_log.h"
#include "training/leaf_eval_task.h"
#include "training/leave_inference_task.h"
#include "training/training_task.h"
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

Wld mean_wld(const std::vector<Wld>& deals) {
  Wld out{};
  for (const Wld& w : deals)
    for (size_t k = 0; k < out.size(); ++k) out[k] += w[k] / float(deals.size());
  return out;
}

}  // namespace

int BlockDecoder::input_floats_for(DecodeTask task, const InputEncodingSpec& spec) {
  switch (task) {
    case DecodeTask::kPositionEval:
      return input_floats(spec);
    case DecodeTask::kLeaveInference:
    case DecodeTask::kPublicLeaveInference:
      return LeaveInferenceTask::kInputFloats;
    case DecodeTask::kLeafEval:
      return LeafEvalTask::kInputFloats;
  }
  std::abort();  // unreachable: the switch covers every DecodeTask
}

int BlockDecoder::label_floats_for(DecodeTask task) {
  switch (task) {
    case DecodeTask::kPositionEval:
      return kLabelFloats;
    case DecodeTask::kLeaveInference:
    case DecodeTask::kPublicLeaveInference:
      return LeaveInferenceTask::kLabelFloats;
    case DecodeTask::kLeafEval:
      return LeafEvalTask::kLabelFloats;
  }
  std::abort();  // unreachable: the switch covers every DecodeTask
}

EligibleSpan BlockDecoder::row_turns(DecodeTask task, const GameMetadata& meta) {
  switch (task) {
    case DecodeTask::kLeafEval:
      // The game's last turn ended it.
      return {meta.eligible_begin, std::max(int(meta.eligible_begin), int(meta.num_turns) - 1)};
    case DecodeTask::kPositionEval:
    case DecodeTask::kLeaveInference:
    case DecodeTask::kPublicLeaveInference:
      return {meta.eligible_begin, meta.eligible_end};
  }
  std::abort();  // unreachable: the switch covers every DecodeTask
}

bool BlockDecoder::reads_forgone(DecodeTask task) {
  return task == DecodeTask::kLeaveInference || task == DecodeTask::kPublicLeaveInference;
}

bool BlockDecoder::has_belief_mode(DecodeTask task) { return task == DecodeTask::kLeafEval; }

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
  // The leave inference tasks encode the pre-move position (the leave is
  // inferred before the observer moves), and the leaf eval task the post-move
  // one (a rollout leaf follows a move), so they ignore the caller's post_move
  // flag.
  switch (task_) {
    case DecodeTask::kPositionEval:
      pos_.encode_row<PositionEvalTask>(g, int(turn_idx), post_move, augment, out);
      return;
    case DecodeTask::kLeaveInference:
      decode_leave_row<LeaveInferenceTask>(buf, path, g, game_idx, turn_idx, augment, out,
                                           *sidecars.forgone);
      return;
    case DecodeTask::kPublicLeaveInference:
      // A public row already withholds the private history; hiding it would
      // only widen the target's leave pool, with no input to say so.
      decode_leave_row<PublicLeaveInferenceTask>(
        buf, path, g, game_idx, turn_idx, {.transpose = augment.transpose}, out, *sidecars.forgone);
      return;
    case DecodeTask::kLeafEval:
      pos_.encode_row<LeafEvalTask>(
        g, int(turn_idx), /*post_move=*/true, augment, out, /*forgone=*/{},
        opp_leave_override(buf, path, game_idx, turn_idx, augment.opp_leave, sidecars.belief));
      return;
  }
}

void BlockDecoder::decode_searched(const char* buf, const std::string& path,
                                   const LabelEntry& entry, int candidate, int deal,
                                   RowAugment augment, double result_mix, int64_t output_row,
                                   float* output, const Sidecars& sidecars) {
  RELEASE_ASSERT(task_ == DecodeTask::kLeafEval);
  const LabeledSearch& search = entry.search;
  const SearchedCandidate& c = search.candidates.at(size_t(candidate));
  const GameLog g = game_view(buf, entry.game, nullptr);
  if (int(entry.turn) >= g.num_records)
    throw util::Exception("{}: labeled turn {} of game {} is past its end", path, entry.turn,
                          entry.game);
  // The view reads its records from scratch_.
  scratch_[entry.turn].move = c.move;
  OppLeaveOverride opp;
  if (deal < 0) {
    opp = opp_leave_override(buf, path, entry.game, entry.turn, kOppLeaveBelief, sidecars.belief);
  } else {
    opp_draw_ = search.opp_leaves.at(size_t(deal));
    opp = {.leave = &opp_draw_};
  }
  float* out = output + output_row * row_floats_;
  pos_.encode_row<LeafEvalTask>(g, int(entry.turn), /*post_move=*/true, augment, out,
                                /*forgone=*/{}, opp);
  float* labels = out + LeafEvalTask::kInputFloats;
  float* wld = labels + LeafEvalTask::kWldOffset;
  const Wld target = deal < 0 ? mean_wld(c.deals) : c.deals.at(size_t(deal));
  const double mix = deal < 0 && size_t(candidate) == search.best ? result_mix : 0.0;
  for (size_t k = 0; k < target.size(); ++k)
    wld[k] = float((1 - mix) * double(target[k]) + mix * double(wld[k]));
  labels[LeafEvalTask::kSearchedOffset] = 1.0f;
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

}  // namespace binlog
}  // namespace scribblez
