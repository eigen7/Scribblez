#include "data/format_layout.h"

#include "data/action_value_log.h"
#include "data/belief_log.h"
#include "data/binary_log.h"
#include "data/luck_log.h"
#include "data/prefilter_log.h"
#include "encoding/action_value_move_encoder.h"
#include "encoding/input_encoder.h"
#include "encoding/value_net_input_encoder.h"
#include "game/glyph.h"
#include "game/move.h"
#include "game/rack.h"
#include "lexicon/leave_value_arrays.h"
#include "nn/model_specs.h"
#include "sim/sim_runner.h"
#include "sim/win_pct_table.h"
#include "sim/win_table_feature.h"
#include "training/action_value_task.h"
#include "training/rack_inference_task.h"
#include "training/training_targets.h"
#include "util/metaprogramming.h"

#include <boost/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <meta>
#include <string>

namespace scribblez {

namespace {

namespace json = boost::json;

// Field lists are enumerated with P2996 reflection. The hand-written parts are
// the policy: the type -> dtype-code table below, and which structs are served
// (build_structs).

struct FieldInfo {
  const char* name;  // reader-facing (trailing '_' stripped)
  std::size_t offset;
  const char* dtype;       // numpy code, or null when struct_ref is set
  const char* struct_ref;  // referenced struct's document key, or null
  std::size_t count;       // subarray element count; 0 = scalar
};

// Little-endian, to match the on-disk structs. One-byte enums and wrappers
// serialize as their underlying byte.
consteval const char* scalar_code(std::meta::info t) {
  if (util::type_is<uint8_t>(t) || util::type_is<Glyph>(t) || util::type_is<MoveType>(t) ||
      util::type_is<bool>(t))
    return "u1";
  if (util::type_is<int8_t>(t)) return "i1";
  if (util::type_is<uint16_t>(t)) return "<u2";
  if (util::type_is<int16_t>(t)) return "<i2";
  if (util::type_is<uint32_t>(t)) return "<u4";
  if (util::type_is<int32_t>(t)) return "<i4";
  if (util::type_is<uint64_t>(t)) return "<u8";
  if (util::type_is<int64_t>(t)) return "<i8";
  if (util::type_is<float>(t)) return "<f4";
  if (util::type_is<double>(t)) return "<f8";
  return nullptr;
}

// Member types that are themselves served structs become nested references,
// keyed by the type's own identifier (build_structs serves them under it).
consteval bool is_served_struct(std::meta::info t) {
  return util::type_is<Move>(t) || util::type_is<RolloutStats>(t) ||
         util::type_is<WinTableFeature>(t);
}

// Fills in the dtype of one field: a nested struct reference, a char array
// (numpy fixed bytes), a Rack (opaque numpy void, which readers skip), a
// std::array subarray, or a scalar. Any other member type is a compile error.
consteval void describe_type(FieldInfo* f, std::meta::info type, std::size_t member_size) {
  std::meta::info t = std::meta::dealias(type);
  if (is_served_struct(t)) {
    f->struct_ref = util::static_string(std::meta::identifier_of(t));
    return;
  }
  if (std::meta::is_array_type(t)) {
    if (std::meta::remove_all_extents(t) != ^^char) throw "non-char array member in format layout";
    f->dtype = util::static_string("S" + util::dec_string(member_size));
    return;
  }
  if (util::type_is<Rack>(t)) {
    f->dtype = util::static_string("V" + util::dec_string(member_size));
    return;
  }
  if (util::is_specialization_of(t, ^^std::array)) {
    f->count = util::std_array_extent(t);
    t = util::std_array_element(t);
  }
  f->dtype = scalar_code(t);
  if (!f->dtype) throw "unmapped member type in format layout";
}

template <typename T>
consteval auto reflect_fields() {
  std::array<FieldInfo, util::num_members<T>()> out{};
  const auto members = util::nonstatic_data_members<T>();
  for (std::size_t i = 0; i < members.size(); ++i) {
    const auto m = members[i];
    out[i].name = util::member_name(m);
    out[i].offset = std::meta::offset_of(m).bytes;
    describe_type(&out[i], std::meta::type_of(m), std::meta::size_of(m));
  }
  return out;
}

template <typename T>
json::object struct_json() {
  static constexpr auto fields = reflect_fields<T>();
  json::array out;
  for (const FieldInfo& fi : fields) {
    json::object f;
    f["name"] = fi.name;
    f["offset"] = fi.offset;
    if (fi.struct_ref) {
      f["dtype"] = json::object{{"struct", fi.struct_ref}};
    } else {
      f["dtype"] = fi.dtype;
    }
    if (fi.count > 0) f["shape"] = json::array{fi.count};
    out.push_back(std::move(f));
  }
  return {{"itemsize", sizeof(T)}, {"fields", std::move(out)}};
}

json::object build_structs() {
  json::object s;
  s["Move"] = struct_json<Move>();
  s["RolloutStats"] = struct_json<RolloutStats>();
  s["SlogFileHeader"] = struct_json<binlog::FileHeader>();
  s["WinTableFeature"] = struct_json<WinTableFeature>();
  s["WinTableSample"] = struct_json<WinTableSample>();
  s["SlogGameMetadata"] = struct_json<binlog::GameMetadata>();
  s["SlogInitialRacks"] = struct_json<binlog::InitialRacks>();
  s["SlogTurnBlob"] = struct_json<binlog::TurnBlob>();
  s["PrefilterFileHeader"] = struct_json<PrefilterFileHeader>();
  s["PrefilterEntry"] = struct_json<PrefilterEntry>();
  s["LuckFileHeader"] = struct_json<LuckFileHeader>();
  s["LuckEntry"] = struct_json<LuckEntry>();
  s["BeliefFileHeader"] = struct_json<BeliefFileHeader>();
  s["ActionValueFileHeader"] = struct_json<ActionValueFileHeader>();
  s["ActionValueTurn"] = struct_json<ActionValueTurn>();
  return s;
}

json::object build_constants() {
  json::object c;
  c["board_size"] = BOARD_SIZE;
  c["slog"] = {{"magic", binlog::kMagic},
               {"version", binlog::kVersion},
               {"flag_face_up_leaves", binlog::kFlagFaceUpLeaves}};
  // The .prefilter sidecar (data/prefilter_log.h).
  c["prefilter"] = {{"magic", kPrefilterMagic},
                    {"version", kPrefilterVersion},
                    {"extension", kPrefilterExtension},
                    {"ks", json::value_from(kPrefilterKs)}};
  // The .luck sidecar (data/luck_log.h).
  c["luck"] = {{"magic", kLuckMagic}, {"version", kLuckVersion}, {"extension", kLuckExtension}};
  // The rack inference row (training/rack_inference_task.h): the version
  // models stamp, and the codes of a row's LeaveRowCause target.
  c["rack_inference"] = {{"format_version", kRackInferenceFormatVersion},
                         {"max_leave_length", RackInferenceInputEncoder::kMaxLeaveLength},
                         {"history_slots", LeaveHistory::kSlots},
                         {"cause",
                          {{"valid", int(LeaveRowCause::kValid)},
                           {"no_opponent_move", int(LeaveRowCause::kNoOpponentMove)},
                           {"empty_leave", int(LeaveRowCause::kEmptyLeave)},
                           {"pass", int(LeaveRowCause::kPass)}}}};
  // The value network row (encoding/value_net_input_encoder.h): its version, and
  // where the model finds each block.
  using ValueNet = ValueNetInputEncoder;
  // The draw network's served rows (nn::DrawValueSpec): draws rated a refill.
  c["draw_value"] = {{"ratings", nn::kDrawRatings}};
  c["value_net"] = {{"format_version", kValueNetFormatVersion},
                    {"spatial_planes", ValueNet::kSpatialPlanes},
                    {"my_leave0", ValueNet::kMyLeave0},
                    {"opp_leave0", ValueNet::kOppLeave0},
                    {"unseen0", ValueNet::kUnseen0},
                    {"opp_tilt0", ValueNet::kOppTilt0},
                    {"per_tile_blocks", ValueNet::kPerTileBlocks},
                    {"score_diff", ValueNet::kScoreDiff},
                    {"my_leave_value", ValueNet::kMyLeaveValue},
                    {"opp_leave_value_mean", ValueNet::kOppLeaveValueMean},
                    {"opp_leave_value_sd", ValueNet::kOppLeaveValueSd},
                    {"opp_tilt_a", ValueNet::kOppTiltA},
                    {"opp_tilt_b", ValueNet::kOppTiltB},
                    {"opp_leave_length", ValueNet::kOppLeaveLength},
                    {"belief_mode", ValueNet::kBeliefMode},
                    {"pool_size", ValueNet::kPoolSize},
                    {"bag_after_refills0", ValueNet::kBagAfterRefills0},
                    {"bag_buckets", ValueNet::kBagBuckets},
                    {"scalar_floats", ValueNet::kScalarFloats},
                    {"leave_value_scale", ValueNet::kLeaveValueScale},
                    {"count_scale", ValueNet::kCountScale}};
  // The action-value rows (training/action_value_task.h): each move's floats
  // (encoding/action_value_move_encoder.h), and the slots of the training and
  // evaluation tasks; and the .actionvalues sidecar (data/action_value_log.h).
  using MoveEncoder = ActionValueMoveEncoder;
  c["action_value"] = {{"magic", kActionValueMagic},
                       {"version", kActionValueVersion},
                       {"extension", kActionValueExtension},
                       {"square0", MoveEncoder::kSquare0},
                       {"glyph0", MoveEncoder::kGlyph0},
                       {"score", MoveEncoder::kScore},
                       {"leave_value", MoveEncoder::kLeaveValue},
                       {"exchange", MoveEncoder::kExchange},
                       {"cross_check0", MoveEncoder::kCrossCheck0},
                       {"cross_check_slots", MoveEncoder::kCrossCheckSlots},
                       {"cross_check_slot_floats", MoveEncoder::kCrossCheckSlotFloats},
                       {"slot_cell", MoveEncoder::kSlotCell},
                       {"slot_axis", MoveEncoder::kSlotAxis},
                       {"slot_before0", MoveEncoder::kSlotBefore0},
                       {"slot_after0", MoveEncoder::kSlotAfter0},
                       {"mask_chunks", MoveEncoder::kMaskChunks},
                       {"mask_chunk_bits", MoveEncoder::kMaskChunkBits},
                       {"move_floats", MoveEncoder::kFloats},
                       {"score_scale", MoveEncoder::kScoreScale},
                       {"train_slots", ActionValueTrainTask::kMoveSlots},
                       {"eval_slots", ActionValueEvalTask::kMoveSlots}};
  // LeaveValueArrays' tile codes (lexicon/leave_value_arrays.h).
  c["leave_value_arrays"] = {{"max_length", kLeaveArraysMaxLength},
                             {"copies_per_tile", LeaveValueArrays::kCopiesPerTile},
                             {"codes", LeaveValueArrays::kCodes}};
  // The grid a fitter hands to scribblez_win_table_write.
  c["win_table"] = {{"max_spread", WinPctTable::kMaxSpread},
                    {"max_unseen", WinPctTable::kMaxUnseen}};
  // The version ONNX exporters stamp into model metadata (input_encoder.h).
  c["input_encoding_version"] = kInputEncodingVersion;
  c["move_type"] = {{"play", int(MoveType::PLAY)},
                    {"exchange", int(MoveType::EXCHANGE)},
                    {"pass", int(MoveType::PASS)}};
  // The four placement heads in declaration order (training_targets.h). This is
  // also the RolloutStats count-plane order.
  c["placement_head_names"] = {OppNextPlacementTarget::kName, SelfNextPlacementTarget::kName,
                               OppWinPlacementTarget::kName, SelfWinPlacementTarget::kName};
  // The per-side legality-mask targets (opp, self), in row order. There is one
  // mask per side rather than per head; the loss opens kExtraClass for a
  // side's win head.
  c["placement_mask_names"] = {OppPlacementMaskTarget::kName, SelfPlacementMaskTarget::kName};
  // The footprint class space each placement head is a distribution over
  // (training/footprint.h), so Python reads the same class count and special
  // class indices as the C++ targets.
  c["footprint"] = {{"num_classes", kFootprintClasses}, {"slots_per_cell", kSlotsPerCell},
                    {"side", kFootprintSide},           {"max_k", kFootprintMaxK},
                    {"anchored", kAnchoredFootprints},  {"pass_class", kPassClass},
                    {"extra_class", kExtraClass}};
  return c;
}

}  // namespace

const std::string& format_layout_json() {
  static const std::string doc =
    json::serialize(json::value{{"structs", build_structs()}, {"constants", build_constants()}});
  return doc;
}

}  // namespace scribblez
