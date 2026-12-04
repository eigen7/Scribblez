// The luck correction's draw network served through TensorRT
// (nn::DrawValueSpec), checked against the PyTorch reference on the same
// contexts, draws and baseline logits, for each trunk.
//
// The fixture comes from py/scripts/draw_net/gen_parity_fixture.py.
// Run with no arguments, the binary generates it through the Python generator
// at SCRIBBLEZ_PY_DIR and skips if that fails (no torch/onnx). Pass a fixture
// directory as the first non-gtest argument to reuse one instead:
//   test_draw_value_parity [<fixture_dir>]

#include "encoding/value_net_input_encoder.h"
#include "nn/model_specs.h"
#include "nn/neural_net.h"
#include "parity_fixture.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

using scribblez::ValueNetInputEncoder;
using scribblez::testing::generate_fixture;
using scribblez::testing::make_scratch_dir;
using scribblez::testing::read_binary;
namespace nn = scribblez::nn;

namespace {

using DrawNetwork = nn::NeuralNet<nn::DrawValueSpec>;

// TensorRT's FP32 runs convolutions in TF32 (errors near 1e-4, as the other
// families measure); a mis-bound tensor moves outputs by order-one amounts.
constexpr float kFp32Tol = 2e-3f;
// Smaller than the fixture's row count, so the rows take several calls.
constexpr int kMaxRows = 4;

constexpr const char* kTrunks[] = {"conv", "transformer"};

std::string g_fixture_dir;

class DrawValueParityTest : public ::testing::TestWithParam<const char*> {
 protected:
  void SetUp() override;
  void TearDown() override {
    if (!generated_.empty()) std::filesystem::remove_all(generated_);
    std::filesystem::remove_all(cache_root_);
  }

  std::string dir_;
  std::filesystem::path generated_;  // non-empty iff this test generated the fixture
  std::filesystem::path cache_root_;
};

void DrawValueParityTest::SetUp() {
  cache_root_ = make_scratch_dir("scribblez_drawcache_");
  if (!g_fixture_dir.empty()) {
    dir_ = g_fixture_dir + "/" + GetParam();
  } else {
    generated_ = make_scratch_dir("scribblez_drawparity_");
    if (!generate_fixture("scripts.draw_net.gen_parity_fixture", generated_.string())) {
      GTEST_SKIP() << "could not generate fixture; is torch/onnx installed?";
    }
    dir_ = (generated_ / GetParam()).string();
  }
}

TEST_P(DrawValueParityTest, Fp32MatchesPyTorch) {
  const std::vector<float> rows = read_binary<float>(dir_ + "/inputs.bin");
  const std::vector<float> draws = read_binary<float>(dir_ + "/draws.bin");
  const std::vector<float> base = read_binary<float>(dir_ + "/base.bin");
  const std::vector<float> expected = read_binary<float>(dir_ + "/expected.bin");
  const int n = int(rows.size() / ValueNetInputEncoder::kInputFloats);
  ASSERT_GT(n, kMaxRows);
  ASSERT_EQ(draws.size(), size_t(n) * nn::DrawsInput::kRowElems);
  ASSERT_EQ(expected.size(), size_t(n) * nn::kDrawRatings);

  nn::NeuralNetParams<nn::DrawValueSpec> params;
  params.onnx_path = dir_ + "/model.onnx";
  params.max_rows = kMaxRows;
  params.precision = nn::Precision::kFP32;
  params.fast_build = true;
  params.mount_root = cache_root_.string();
  DrawNetwork net(params);
  net.load();
  float worst = 0;
  for (int first = 0; first < n; first += kMaxRows) {
    const int count = std::min(kMaxRows, n - first);
    for (int i = 0; i < count; ++i) {
      const size_t r = size_t(first + i);
      nn::stage_board_row(net, &rows[r * ValueNetInputEncoder::kInputFloats], i);
      std::copy_n(&draws[r * nn::DrawsInput::kRowElems], nn::DrawsInput::kRowElems,
                  net.host<nn::DrawsInput>() + size_t(i) * nn::DrawsInput::kRowElems);
      std::copy_n(&base[r * nn::kDrawRatings], nn::kDrawRatings,
                  net.host<nn::DrawBaseInput>() + size_t(i) * nn::kDrawRatings);
    }
    net.predict(count);
    const float* got = net.host<nn::DrawLogitsOutput>();
    for (int i = 0; i < count; ++i)
      for (int k = 0; k < nn::kDrawRatings; ++k)
        worst =
          std::max(worst, std::abs(got[size_t(i) * nn::kDrawRatings + size_t(k)] -
                                   expected[size_t(first + i) * nn::kDrawRatings + size_t(k)]));
  }
  std::cout << "  [fp32] worst abs err " << worst << "\n";
  EXPECT_LE(worst, kFp32Tol);
}

INSTANTIATE_TEST_SUITE_P(Trunks, DrawValueParityTest, ::testing::ValuesIn(kTrunks),
                         [](const auto& info) { return std::string(info.param); });

}  // namespace

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  if (argc > 1) g_fixture_dir = argv[1];
  return RUN_ALL_TESTS();
}
