#include "belief/rack_inference_net.h"

#include "encoding/rack_inference_input_encoder.h"
#include "nn/onnx_metadata.h"
#include "util/exception.h"
#include "util/io.h"

#include <algorithm>
#include <cstring>

namespace scribblez::belief {

namespace {

using Encoder = RackInferenceInputEncoder;

nn::NeuralNetParams<nn::RackInferenceSpec> net_params(const RackInferenceNet::Params& p) {
  nn::NeuralNetParams<nn::RackInferenceSpec> np;
  np.onnx_path = p.onnx_path;
  np.cuda_device_id = p.cuda_device_id;
  np.max_rows = p.max_rows;
  np.precision = p.precision;
  np.fast_build = p.fast_build;
  np.mount_root = p.mount_root;
  return np;
}

// The loader serves only observer-view rows, which a public model was not
// trained on.
void check_observer_view(const nn::OnnxMetadata& meta, const std::string& onnx_path) {
  if (meta.int_entry("rack_inference_public", 0) != 0) {
    throw util::CleanException(
      "{} is a public rack inference model, which the engine does not serve; use a model "
      "trained with public off",
      onnx_path);
  }
}

}  // namespace

RackInferenceNet::RackInferenceNet(const Params& params, const std::string& leave_values_hash)
    : net_(net_params(params)) {
  const nn::OnnxMetadata meta = nn::parse_onnx_metadata(util::read_file_bytes(params.onnx_path));
  nn::check_leave_values(meta, params.onnx_path, leave_values_hash);
  check_observer_view(meta, params.onnx_path);
  net_.load();
  // The format version gate makes these hold for any model it admits; a
  // mismatch would otherwise misread every row.
  if (net_.spatial_planes() != Encoder::kSpatialPlanes ||
      net_.scalar_floats() != Encoder::kScalarFloats) {
    throw util::CleanException(
      "{} takes {} planes and {} scalars, but the encoder writes {} and {}", params.onnx_path,
      net_.spatial_planes(), net_.scalar_floats(), Encoder::kSpatialPlanes, Encoder::kScalarFloats);
  }
}

void RackInferenceNet::predict(const float* rows, int count, LeaveParams* out) {
  for (int start = 0; start < count; start += max_rows()) {
    const int chunk = std::min(max_rows(), count - start);
    for (int r = 0; r < chunk; ++r) {
      nn::stage_board_row(net_, rows + size_t(start + r) * Encoder::kInputFloats, r);
    }
    net_.predict(chunk);
    std::memcpy(out + start, net_.host<nn::LeaveParamsOutput>(), sizeof(LeaveParams) * chunk);
  }
}

}  // namespace scribblez::belief
