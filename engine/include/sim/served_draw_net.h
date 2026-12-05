#pragma once

// The luck correction's draw network served through TensorRT
// (nn::DrawValueSpec), for every game thread of a process: concurrent
// refills' rows are gathered into one engine call (util::CallerLedBatcher),
// as a game rates a refill a turn and an engine call per refill would leave
// the GPU running launches, not rows. A process holds one per model file
// (shared()).

#include "nn/model_specs.h"
#include "nn/neural_net.h"
#include "sim/win_table_draw_luck.h"
#include "util/caller_led_batcher.h"

#include <exception>
#include <memory>
#include <span>
#include <string>

namespace scribblez {

class ServedDrawNet : public DrawNetwork {
 public:
  // The process's network for `onnx_path`, refusing one whose context rows
  // were priced with other leave values than `leave_values_hash`.
  static std::shared_ptr<ServedDrawNet> shared(const std::string& onnx_path,
                                               const std::string& leave_values_hash);

  // Factory-internal, and for a tool that serves one network per process.
  ServedDrawNet(const std::string& onnx_path, const std::string& leave_values_hash);

  ServedDrawNet(const ServedDrawNet&) = delete;
  ServedDrawNet& operator=(const ServedDrawNet&) = delete;

  void rate(const float* context, const float* draws, const float* base, float* logits) override;

 private:
  // One refill's row and where its logits go, and the exception if the engine
  // call failed.
  struct Request {
    const float* context;
    const float* draws;
    const float* base;
    float* logits;
    std::exception_ptr error = nullptr;
  };
  using Pack = std::span<Request* const>;

  // Rate every request of the pack, max_rows at a time. Never throws: a
  // failure is recorded on every request of the pack.
  void serve(Pack pack);

  nn::NeuralNet<nn::DrawValueSpec> net_;
  util::CallerLedBatcher<Request> batcher_;
};

}  // namespace scribblez
