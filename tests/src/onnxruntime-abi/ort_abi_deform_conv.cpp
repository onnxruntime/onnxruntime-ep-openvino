// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include "ortAbiTestFixture.h"
#include "ov_test_version.h"

using namespace ovep_tests;
using namespace ovep_tests::onnxruntime_abi;

using session_options_t = ortAbiTestFixture::session_options_wrapper_t;

namespace {

constexpr int64_t kChannels = 4;
constexpr int64_t kSize = 16;
constexpr int64_t kKernel = 3;

struct deform_conv_params {
  std::string name;
  int64_t group = 1;
  int64_t offset_group = 1;
  std::vector<int64_t> pads{1, 1, 1, 1};
  bool bias_and_mask = false;
  bool dynamic_shapes = false;
};

}  // namespace

///////////////////////////////////////////////////////////////////////
struct ort_abi_deform_conv : public ortAbiSingleDeviceTestFixture {
  void SetUp() override {
    ortAbiSingleDeviceTestFixture::SetUp();
    OVEP_SKIP_IF_OV_BELOW(2026, 5);
  }

  static std::vector<float> random_values(int64_t count) {
    std::vector<float> values(static_cast<size_t>(count));
    std::ranges::generate(values, [] { return data_utils::randf(-1.f, 1.f); });
    return values;
  }

  static int64_t element_count(const std::vector<int64_t>& shape) {
    return std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<>{});
  }

  // Runs one DeformConv node on the device and on the CPU EP, and compares the outputs.
  void run_and_validate(const deform_conv_params& params, const session_options_t& options) {
    SCOPED_TRACE(params.name);
    data_utils::seed_rand(0);

    const int64_t out_h = kSize + params.pads[0] + params.pads[2] - kKernel + 1;
    const int64_t out_w = kSize + params.pads[1] + params.pads[3] - kKernel + 1;
    const int64_t points = params.offset_group * kKernel * kKernel;

    std::vector<const char*> input_names{"X", "offset"};
    std::vector<std::vector<int64_t>> input_shapes{{1, kChannels, kSize, kSize}, {1, 2 * points, out_h, out_w}};
    std::vector<std::string> node_inputs{"X", "W", "offset"};
    if (params.bias_and_mask) {
      input_names.push_back("mask");
      input_shapes.push_back({1, points, out_h, out_w});
      node_inputs.insert(node_inputs.end(), {"B", "mask"});
    }

    auto value_info = [&](const char* name, std::vector<int64_t> shape) {
      if (params.dynamic_shapes) {
        shape[2] = shape[3] = -1;
      }
      Ort::TensorTypeAndShapeInfo info(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, shape);
      auto type = Ort::TypeInfo::CreateTensorInfo(info.GetConst());
      return Ort::ValueInfo(name, type.GetConst());
    };
    Ort::Graph graph;
    std::vector<Ort::ValueInfo> graph_inputs;
    for (size_t i = 0; i < input_names.size(); ++i) {
      graph_inputs.push_back(value_info(input_names[i], input_shapes[i]));
    }
    graph.SetInputs(graph_inputs);
    std::vector<Ort::ValueInfo> graph_outputs;
    graph_outputs.push_back(value_info("Y", {1, kChannels, out_h, out_w}));
    graph.SetOutputs(graph_outputs);

    Ort::AllocatorWithDefaultOptions allocator;
    auto add_initializer = [&](const char* name, const std::vector<int64_t>& shape) {
      auto tensor = Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());
      std::ranges::copy(random_values(element_count(shape)), tensor.GetTensorMutableData<float>());
      graph.AddInitializer(name, tensor, false);
    };
    add_initializer("W", {kChannels, kChannels / params.group, kKernel, kKernel});
    if (params.bias_and_mask) {
      add_initializer("B", {kChannels});
    }

    std::vector<Ort::OpAttr> attributes;
    attributes.emplace_back("group", &params.group, 1, ORT_OP_ATTR_INT);
    attributes.emplace_back("offset_group", &params.offset_group, 1, ORT_OP_ATTR_INT);
    attributes.emplace_back("pads", params.pads.data(), static_cast<int>(params.pads.size()), ORT_OP_ATTR_INTS);
    Ort::Node node("DeformConv", "", "deform_conv", node_inputs, {"Y"}, attributes);
    graph.AddNode(node);
    Ort::Model model({{"", 19}});
    model.AddGraph(graph);

    std::vector<std::vector<float>> input_data;
    for (const auto& shape : input_shapes) {
      input_data.push_back(random_values(element_count(shape)));
    }
    auto run = [&](const Ort::SessionOptions& session_options) {
      Ort::Session session(env_, model, session_options);
      auto memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
      std::vector<Ort::Value> inputs;
      for (size_t i = 0; i < input_data.size(); ++i) {
        inputs.push_back(Ort::Value::CreateTensor<float>(memory, input_data[i].data(), input_data[i].size(),
                                                         input_shapes[i].data(), input_shapes[i].size()));
      }
      const char* output_name = "Y";
      auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(), inputs.data(), inputs.size(),
                                 &output_name, 1);
      const auto count = outputs.at(0).GetTensorTypeAndShapeInfo().GetElementCount();
      const auto* values = outputs.at(0).GetTensorData<float>();
      return std::vector<float>(values, values + count);
    };

    const auto expected = run(Ort::SessionOptions{});
    const auto actual = run(options);
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_GT(data_utils::cosine_similarity(actual, expected), 0.999);
  }
};

///////////////////////////////////////////////////////////////////////////
// CPU EP fallback is disabled by default in session_options_t, so these fail unless OpenVINO runs the node.
TEST_P(ort_abi_deform_conv, runs_on_device) {
  const session_options_t options{GetParam()};
  run_and_validate({.name = "plain"}, options);
  run_and_validate({.name = "bias and mask", .bias_and_mask = true}, options);
  run_and_validate({.name = "group", .group = 2}, options);
  run_and_validate({.name = "offset_group", .offset_group = 2}, options);
}

///////////////////////////////////////////////////////////////////////////
// Variants the GPU plugin cannot run correctly must fall back to the CPU EP instead of failing or
// returning wrong results.
TEST_P(ort_abi_deform_conv, limited_variants_match_cpu_ep) {
  const session_options_t options{GetParam(), {{kOrtSessionOptionsDisableCPUEPFallback, "0"}}};
  run_and_validate({.name = "group and offset_group", .group = 2, .offset_group = 2}, options);
  run_and_validate({.name = "asymmetric pads", .pads = {1, 0, 2, 1}}, options);
  run_and_validate({.name = "dynamic shapes", .dynamic_shapes = true}, options);
}

INSTANTIATE_TEST_SUITE_P(
    ort_abi_deform_conv,
    ort_abi_deform_conv,
    testing::Values("CPU", "iGPU", "dGPU"),
    [](const testing::TestParamInfo<ort_abi_deform_conv::ParamType>& info) { return info.param; });
