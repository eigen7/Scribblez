#pragma once

// A rack inference model loaded to serve beliefs from several threads: its
// TensorRT engine (RackInferenceNet), and the identity a consumer records as
// provenance. Concurrent callers' rows are gathered into one engine call
// (util::CallerLedBatcher): a game asks for one belief a turn, and an engine
// call per query would leave the GPU running launches, not rows.

#include "belief/leave_params.h"
#include "belief/rack_inference_net.h"
#include "lexicon/leave_value_arrays.h"
#include "lexicon/leave_values.h"
#include "nn/onnx_metadata.h"
#include "util/caller_led_batcher.h"

#include <exception>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace scribblez::belief {

class ServedRackModel {
 public:
  // The model's provenance, from its file and its ONNX metadata
  // (rack_inference/onnx_export.py).
  using Identity = nn::ModelIdentity;

  // Loads `onnx_path`, refusing a model trained against other leave values
  // than `leave_values_hash` (RackInferenceNet).
  ServedRackModel(const std::string& onnx_path, const std::string& leave_values_hash);

  ServedRackModel(const ServedRackModel&) = delete;
  ServedRackModel& operator=(const ServedRackModel&) = delete;

  const Identity& identity() const { return identity_; }

  // A thread-safe LeaveParamsFn over the engine, valid while this object
  // lives.
  LeaveParamsFn predict_fn();

 private:
  // One caller's rows and where their parameters go, and the exception if the
  // engine call failed.
  struct Request {
    const float* rows;
    int count;
    LeaveParams* out;
    std::exception_ptr error = nullptr;
  };
  using Pack = std::span<Request* const>;

  // Predict every request's rows in one engine call. Never throws: a failure
  // is recorded on every request of the pack.
  void serve(Pack pack);

  RackInferenceNet net_;
  Identity identity_;
  util::CallerLedBatcher<Request> batcher_;
  // Dispatcher-only staging for a pack's rows and parameters, reused.
  std::vector<float> rows_;
  std::vector<LeaveParams> out_;
};

// A served model and the leave table its beliefs are over: what a tool that
// serves beliefs at .slog positions (belief/slog_leave_beliefs.h) loads.
struct ServedRackTable {
  LeaveValueArrays table;
  ServedRackModel served;

  // The process-wide table for this model file and these leave values, shared
  // by every caller that asks while one holds it (nn::SharedRegistry): it owns
  // a TensorRT engine and the table's arrays. Agents use this, not the
  // constructor, so that game threads share one copy.
  static std::shared_ptr<ServedRackTable> shared(const std::string& onnx_path,
                                                 const LeaveValues& values);

  // Factory-internal, and for a tool that serves one table per process.
  ServedRackTable(const std::string& onnx_path, const LeaveValues& values)
      : table(values), served(onnx_path, values.content_hash()) {}
};

// A rack inference model as an agent draws beliefs from it: the thread-safe
// forward pass over the process's shared table (ServedRackTable::shared) and
// the leave table its beliefs are over, each keeping the shared table alive,
// and the model's identity. What DeepBot loads.
struct AgentRackModel {
  LeaveParamsFn predict;
  std::shared_ptr<const LeaveValueArrays> table;
  ServedRackModel::Identity identity;
};

AgentRackModel agent_rack_model(const std::string& onnx_path, const LeaveValues& values);

}  // namespace scribblez::belief
