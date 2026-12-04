#include "sim/served_draw_net.h"

#include "nn/onnx_metadata.h"
#include "nn/shared_registry.h"
#include "util/io.h"

#include <algorithm>
#include <utility>

namespace scribblez {

namespace {

nn::NeuralNetParams<nn::DrawValueSpec> net_params(const std::string& onnx_path) {
  nn::NeuralNetParams<nn::DrawValueSpec> p;
  p.onnx_path = onnx_path;
  return p;
}

}  // namespace

std::shared_ptr<ServedDrawNet> ServedDrawNet::shared(const std::string& onnx_path,
                                                     const std::string& leave_values_hash) {
  using Key = std::pair<std::string, std::string>;
  static nn::SharedRegistry<Key, ServedDrawNet> registry;
  return registry.get_or_create(Key{onnx_path, leave_values_hash}, [&] {
    return std::make_shared<ServedDrawNet>(onnx_path, leave_values_hash);
  });
}

ServedDrawNet::ServedDrawNet(const std::string& onnx_path, const std::string& leave_values_hash)
    : net_(net_params(onnx_path)), batcher_([this](Pack pack) { serve(pack); }) {
  const nn::OnnxMetadata meta = nn::parse_onnx_metadata(util::read_file_bytes(onnx_path));
  nn::check_leave_values(meta, onnx_path, leave_values_hash);
  net_.load();
}

void ServedDrawNet::rate(const float* context, const float* draws, const float* base,
                         float* logits) {
  Request req{context, draws, base, logits};
  batcher_.submit(req);
  if (req.error) std::rethrow_exception(req.error);
}

void ServedDrawNet::serve(Pack pack) {
  try {
    for (size_t first = 0; first < pack.size(); first += size_t(net_.max_rows())) {
      const int count = int(std::min(pack.size() - first, size_t(net_.max_rows())));
      for (int i = 0; i < count; ++i) {
        const Request& r = *pack[first + size_t(i)];
        nn::stage_board_row(net_, r.context, i);
        std::copy_n(r.draws, nn::DrawsInput::kRowElems,
                    net_.host<nn::DrawsInput>() + size_t(i) * nn::DrawsInput::kRowElems);
        std::copy_n(r.base, nn::kDrawRatings,
                    net_.host<nn::DrawBaseInput>() + size_t(i) * nn::kDrawRatings);
      }
      net_.predict(count);
      for (int i = 0; i < count; ++i)
        std::copy_n(net_.host<nn::DrawLogitsOutput>() + size_t(i) * nn::kDrawRatings,
                    nn::kDrawRatings, pack[first + size_t(i)]->logits);
    }
  } catch (...) {
    const std::exception_ptr error = std::current_exception();
    for (Request* r : pack) r->error = error;
  }
}

}  // namespace scribblez
