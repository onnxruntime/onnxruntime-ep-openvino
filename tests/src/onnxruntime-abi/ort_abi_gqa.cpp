// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include "ortAbiTestFixture.h"
#include "ov_test_version.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

using namespace ovep_tests;
using namespace ovep_tests::onnxruntime_abi;

using device_t = ortAbiTestFixture::device_wrapper_t;
using session_options_t = ortAbiTestFixture::session_options_wrapper_t;

namespace {

Ort::TypeInfo make_tensor_type(ONNXTensorElementDataType elem_type, const std::vector<int64_t>& shape) {
  Ort::TensorTypeAndShapeInfo tensor_info(elem_type, shape);
  return Ort::TypeInfo::CreateTensorInfo(tensor_info.GetConst());
}

template <typename T>
Ort::Value make_cpu_tensor(std::vector<T>& data, const std::vector<int64_t>& shape) {
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  return Ort::Value::CreateTensor<T>(mem, data.data(), data.size(), shape.data(), shape.size());
}

std::vector<float> extract_floats(const Ort::Value& value) {
  const auto count = value.GetTensorTypeAndShapeInfo().GetElementCount();
  const auto* ptr = value.GetTensorData<float>();
  return std::vector<float>(ptr, ptr + count);
}

std::vector<float> deterministic_pattern(size_t count, float scale, float phase = 0.0f) {
  std::vector<float> out(count);
  for (size_t i = 0; i < count; ++i) {
    out[i] = scale * std::sin(static_cast<float>(i) * 0.37f + phase);
  }
  return out;
}

Ort::SessionOptions make_cpu_ref_options() {
  Ort::SessionOptions opts;
  opts.AddConfigEntry(kOrtSessionOptionsConfigAllowIntraOpSpinning, "0");
  opts.AddConfigEntry(kOrtSessionOptionsConfigAllowInterOpSpinning, "0");
  opts.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
  return opts;
}

bool is_gqa_placed_on_ovep(const Ort::Session& session, size_t* ov_subgraphs_out = nullptr,
                           size_t* cpu_subgraphs_out = nullptr) {
  const auto assignments = session.GetEpGraphAssignmentInfo();
  size_t ov_subgraphs = 0;
  size_t cpu_subgraphs = 0;
  bool found_gqa_in_ov = false;

  for (const auto& assignment : assignments) {
    const std::string ep_name = assignment.GetEpName();
    if (ep_name == "CPUExecutionProvider") {
      ++cpu_subgraphs;
    } else if (ep_name.find("OpenVINOExecutionProvider") != std::string::npos) {
      ++ov_subgraphs;
      for (const auto& node : assignment.GetNodes()) {
        if (node.GetOperatorType() == "GroupQueryAttention" && node.GetDomain() == "com.microsoft") {
          found_gqa_in_ov = true;
        }
      }
    }
  }

  if (ov_subgraphs_out != nullptr) {
    *ov_subgraphs_out = ov_subgraphs;
  }
  if (cpu_subgraphs_out != nullptr) {
    *cpu_subgraphs_out = cpu_subgraphs;
  }
  return ov_subgraphs == 1 && cpu_subgraphs == 0 && found_gqa_in_ov;
}

void expect_tensors_match(const Ort::Value& actual_val,
                          const Ort::Value& expected_val,
                          float abs_tol,
                          double min_cosine_sim,
                          const std::string& label) {
  const auto actual_shape = actual_val.GetTensorTypeAndShapeInfo().GetShape();
  const auto expected_shape = expected_val.GetTensorTypeAndShapeInfo().GetShape();
  ASSERT_EQ(actual_shape, expected_shape) << "Shape mismatch for " << label;

  const auto actual = extract_floats(actual_val);
  const auto expected = extract_floats(expected_val);
  ASSERT_EQ(actual.size(), expected.size()) << "Size mismatch for " << label;

  for (size_t i = 0; i < actual.size(); ++i) {
    ASSERT_TRUE(std::isfinite(actual[i])) << label << " non-finite at " << i;
    EXPECT_NEAR(actual[i], expected[i], abs_tol) << label << " mismatch at index " << i;
  }
  if (!actual.empty()) {
    EXPECT_GE(data_utils::cosine_similarity(actual, expected), min_cosine_sim) << label;
  }
}

Ort::Model build_gqa_model(int64_t num_heads,
                           int64_t kv_num_heads,
                           int64_t head_size,
                           bool packed_qkv,
                           bool do_rotary,
                           bool rotary_interleaved = false,
                           int64_t rotary_dim = 0,
                           float scale = 0.0f,
                           int64_t local_window_size = -1) {
  const int64_t q_dim = packed_qkv ? (num_heads + 2 * kv_num_heads) * head_size : num_heads * head_size;
  const int64_t kv_dim = kv_num_heads * head_size;
  const int64_t effective_rotary_dim = rotary_dim > 0 ? rotary_dim : head_size;

  auto q_ti = make_tensor_type(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, -1, q_dim});
  auto kv_in_ti = make_tensor_type(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, -1, kv_dim});
  auto past_ti = make_tensor_type(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, kv_num_heads, -1, head_size});
  auto seqlens_ti = make_tensor_type(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1});
  auto total_seq_ti = make_tensor_type(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1});
  auto out_ti = make_tensor_type(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, -1, num_heads * head_size});

  std::vector<Ort::ValueInfo> inputs;
  std::vector<std::string> node_inputs;
  inputs.emplace_back("query", q_ti.GetConst());
  node_inputs.emplace_back("query");
  if (!packed_qkv) {
    inputs.emplace_back("key", kv_in_ti.GetConst());
    inputs.emplace_back("value", kv_in_ti.GetConst());
    node_inputs.emplace_back("key");
    node_inputs.emplace_back("value");
  } else {
    node_inputs.emplace_back("");
    node_inputs.emplace_back("");
  }
  inputs.emplace_back("past_key", past_ti.GetConst());
  inputs.emplace_back("past_value", past_ti.GetConst());
  node_inputs.emplace_back("past_key");
  node_inputs.emplace_back("past_value");
  inputs.emplace_back("seqlens_k", seqlens_ti.GetConst());
  inputs.emplace_back("total_sequence_length", total_seq_ti.GetConst());
  node_inputs.emplace_back("seqlens_k");
  node_inputs.emplace_back("total_sequence_length");

  if (do_rotary) {
    auto rotary_ti = make_tensor_type(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, effective_rotary_dim / 2});
    inputs.emplace_back("cos_cache", rotary_ti.GetConst());
    inputs.emplace_back("sin_cache", rotary_ti.GetConst());
    node_inputs.emplace_back("cos_cache");
    node_inputs.emplace_back("sin_cache");
  }

  std::vector<Ort::ValueInfo> outputs;
  outputs.emplace_back("output", out_ti.GetConst());
  outputs.emplace_back("present_key", past_ti.GetConst());
  outputs.emplace_back("present_value", past_ti.GetConst());

  int64_t do_rotary_attr = do_rotary ? 1 : 0;
  int64_t rotary_interleaved_attr = rotary_interleaved ? 1 : 0;
  std::vector<Ort::OpAttr> attrs;
  attrs.emplace_back("num_heads", &num_heads, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("kv_num_heads", &kv_num_heads, 1, ORT_OP_ATTR_INT);
  if (scale > 0.0f) {
    attrs.emplace_back("scale", &scale, 1, ORT_OP_ATTR_FLOAT);
  }
  attrs.emplace_back("do_rotary", &do_rotary_attr, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("rotary_interleaved", &rotary_interleaved_attr, 1, ORT_OP_ATTR_INT);
  if (local_window_size > 0) {
    attrs.emplace_back("local_window_size", &local_window_size, 1, ORT_OP_ATTR_INT);
  }

  Ort::Graph graph;
  graph.SetInputs(inputs);
  graph.SetOutputs(outputs);
  Ort::Node gqa("GroupQueryAttention", "com.microsoft", "gqa_0",
                node_inputs, {"output", "present_key", "present_value"}, attrs);
  graph.AddNode(gqa);

  std::vector<Ort::Model::DomainOpsetPair> opsets{{"", 17}, {"com.microsoft", 1}};
  Ort::Model model(opsets);
  model.AddGraph(graph);
  return model;
}

struct GqaParityConfig {
  int64_t num_heads = 4;
  int64_t kv_num_heads = 2;
  int64_t head_size = 16;
  bool packed_qkv = false;
  bool do_rotary = false;
  bool rotary_interleaved = false;
  int64_t rotary_dim = 0;
  float scale = 0.0f;
  int64_t local_window_size = -1;
};

void run_gqa_parity_case(const std::string& device, const GqaParityConfig& cfg) {
  constexpr int64_t kMaxSeq = 16;
  const int64_t effective_rotary_dim = cfg.rotary_dim > 0 ? cfg.rotary_dim : cfg.head_size;

  auto model = build_gqa_model(cfg.num_heads, cfg.kv_num_heads, cfg.head_size, cfg.packed_qkv,
                               cfg.do_rotary, cfg.rotary_interleaved, cfg.rotary_dim, cfg.scale,
                               cfg.local_window_size);

  auto cpu_opts = make_cpu_ref_options();
  Ort::Session cpu_session(env_, model, cpu_opts);

  std::map<std::string, std::string> load_cfg;
  if (device == "CPU") {
    load_cfg["INFERENCE_PRECISION_HINT"] = "f32";
  }
  session_options_t ov_opts(
      device_t(device),
      {{kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1"}},
      {{"hint_enable_gqa", "true"}},
      load_cfg);
  Ort::Session ov_session(env_, model, ov_opts);
  ASSERT_TRUE(is_gqa_placed_on_ovep(ov_session)) << "Expected GQA model to be placed on OpenVINOExecutionProvider";

  const float abs_tol = (device == "CPU") ? 1e-4f : 2e-2f;

  std::vector<float> cos_cache, sin_cache;
  std::vector<int64_t> rotary_shape{kMaxSeq, effective_rotary_dim / 2};
  if (cfg.do_rotary) {
    const size_t rotary_elems = static_cast<size_t>(kMaxSeq * (effective_rotary_dim / 2));
    auto angles = deterministic_pattern(rotary_elems, 1.0f, 0.4f);
    cos_cache.resize(rotary_elems);
    sin_cache.resize(rotary_elems);
    for (size_t i = 0; i < rotary_elems; ++i) {
      cos_cache[i] = std::cos(angles[i]);
      sin_cache[i] = std::sin(angles[i]);
    }
  }

  std::vector<const char*> in_names{"query"};
  if (!cfg.packed_qkv) {
    in_names.push_back("key");
    in_names.push_back("value");
  }
  in_names.insert(in_names.end(), {"past_key", "past_value", "seqlens_k", "total_sequence_length"});
  if (cfg.do_rotary) {
    in_names.push_back("cos_cache");
    in_names.push_back("sin_cache");
  }
  const char* out_names[] = {"output", "present_key", "present_value"};

  // Initialize empty KV caches for both ORT CPU and OVEP, then feed each session's own
  // present_key / present_value back as past_key / past_value across prefill + decode steps.
  std::vector<float> cpu_pk, cpu_pv, ov_pk, ov_pv;
  std::vector<int64_t> cpu_kv_shape{1, cfg.kv_num_heads, 0, cfg.head_size};
  std::vector<int64_t> ov_kv_shape{1, cfg.kv_num_heads, 0, cfg.head_size};

  const std::vector<int64_t> step_lens = {4, 1, 1};
  int64_t past_seq = 0;
  for (size_t step = 0; step < step_lens.size(); ++step) {
    const int64_t seq = step_lens[step];
    const int64_t total_seq = past_seq + seq;
    const int64_t q_dim = cfg.packed_qkv ? (cfg.num_heads + 2 * cfg.kv_num_heads) * cfg.head_size
                                         : cfg.num_heads * cfg.head_size;
    const float step_phase = static_cast<float>(step);
    auto q_data = deterministic_pattern(static_cast<size_t>(seq * q_dim), 0.45f, 0.1f * step_phase);
    auto k_data = deterministic_pattern(static_cast<size_t>(seq * cfg.kv_num_heads * cfg.head_size), 0.45f,
                                        0.2f * step_phase + 1.0f);
    auto v_data = deterministic_pattern(static_cast<size_t>(seq * cfg.kv_num_heads * cfg.head_size), 0.45f,
                                        0.3f * step_phase + 2.0f);
    std::vector<int32_t> sk_data{static_cast<int32_t>(total_seq - 1)};
    std::vector<int32_t> tsl_data{static_cast<int32_t>(total_seq)};

    std::vector<int64_t> q_shape{1, seq, q_dim};
    std::vector<int64_t> kv_in_shape{1, seq, cfg.kv_num_heads * cfg.head_size};
    std::vector<int64_t> sk_shape{1};
    std::vector<int64_t> tsl_shape{1};

    auto build_inputs = [&](std::vector<float>& pk, std::vector<float>& pv, const std::vector<int64_t>& kv_shape) {
      std::vector<Ort::Value> vals;
      vals.push_back(make_cpu_tensor(q_data, q_shape));
      if (!cfg.packed_qkv) {
        vals.push_back(make_cpu_tensor(k_data, kv_in_shape));
        vals.push_back(make_cpu_tensor(v_data, kv_in_shape));
      }
      vals.push_back(make_cpu_tensor(pk, kv_shape));
      vals.push_back(make_cpu_tensor(pv, kv_shape));
      vals.push_back(make_cpu_tensor(sk_data, sk_shape));
      vals.push_back(make_cpu_tensor(tsl_data, tsl_shape));
      if (cfg.do_rotary) {
        vals.push_back(make_cpu_tensor(cos_cache, rotary_shape));
        vals.push_back(make_cpu_tensor(sin_cache, rotary_shape));
      }
      return vals;
    };

    auto cpu_in = build_inputs(cpu_pk, cpu_pv, cpu_kv_shape);
    auto cpu_out = cpu_session.Run(Ort::RunOptions{}, in_names.data(), cpu_in.data(), in_names.size(), out_names, 3);

    auto ov_in = build_inputs(ov_pk, ov_pv, ov_kv_shape);
    auto ov_out = ov_session.Run(Ort::RunOptions{}, in_names.data(), ov_in.data(), in_names.size(), out_names, 3);

    ASSERT_NO_FATAL_FAILURE(expect_tensors_match(ov_out[0], cpu_out[0], abs_tol, 0.999,
                                                 "step " + std::to_string(step) + " output"));
    ASSERT_NO_FATAL_FAILURE(expect_tensors_match(ov_out[1], cpu_out[1], abs_tol, 0.999,
                                                 "step " + std::to_string(step) + " present_key"));
    ASSERT_NO_FATAL_FAILURE(expect_tensors_match(ov_out[2], cpu_out[2], abs_tol, 0.999,
                                                 "step " + std::to_string(step) + " present_value"));

    cpu_kv_shape = cpu_out[1].GetTensorTypeAndShapeInfo().GetShape();
    ov_kv_shape = ov_out[1].GetTensorTypeAndShapeInfo().GetShape();
    cpu_pk = extract_floats(cpu_out[1]);
    cpu_pv = extract_floats(cpu_out[2]);
    ov_pk = extract_floats(ov_out[1]);
    ov_pv = extract_floats(ov_out[2]);
    past_seq = total_seq;
  }
}

int check_reject_override_placement(Ort::Env& env) {
  auto model = build_gqa_model(/*num_heads=*/4, /*kv_num_heads=*/2, /*head_size=*/16,
                               /*packed_qkv=*/false, /*do_rotary=*/false);
#ifndef OVEP_PRODUCTION_BUILD
  bool threw_with_fallback_disabled = false;
  try {
    session_options_t strict_opts(device_t("CPU"), {}, {{"hint_enable_gqa", "true"}});
    Ort::Session sess(env, model, strict_opts);
  } catch (const Ort::Exception&) {
    threw_with_fallback_disabled = true;
  }

  session_options_t fallback_opts(
      device_t("CPU"),
      {{kOrtSessionOptionsDisableCPUEPFallback, "0"},
       {kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1"}},
      {{"hint_enable_gqa", "true"}});
  Ort::Session fallback_sess(env, model, fallback_opts);
  size_t ov_subgraphs = 0;
  size_t cpu_subgraphs = 0;
  is_gqa_placed_on_ovep(fallback_sess, &ov_subgraphs, &cpu_subgraphs);
  return threw_with_fallback_disabled && ov_subgraphs == 0 && cpu_subgraphs == 1 ? 0 : 1;
#else
  // Production builds ignore NotProduction accept/reject env vars and honor hint_enable_gqa.
  session_options_t ov_opts(
      device_t("CPU"),
      {{kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1"}},
      {{"hint_enable_gqa", "true"}});
  Ort::Session sess(env, model, ov_opts);
  return is_gqa_placed_on_ovep(sess) ? 0 : 1;
#endif
}

Ort::Model build_heterogeneous_stateful_kv_model(int64_t batch_dim) {
  auto ids_ti = make_tensor_type(ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {batch_dim, -1});
  auto kv0_ti = make_tensor_type(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {batch_dim, 2, -1, 4});
  auto kv1_ti = make_tensor_type(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {batch_dim, 4, -1, 4});
  auto logits_ti = make_tensor_type(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {batch_dim, -1});

  std::vector<Ort::ValueInfo> inputs;
  inputs.emplace_back("input_ids", ids_ti.GetConst());
  inputs.emplace_back("new_kv0", kv0_ti.GetConst());
  inputs.emplace_back("new_kv1", kv1_ti.GetConst());
  inputs.emplace_back("past_key_values.0.key", kv0_ti.GetConst());
  inputs.emplace_back("past_key_values.0.value", kv0_ti.GetConst());
  inputs.emplace_back("past_key_values.1.key", kv1_ti.GetConst());
  inputs.emplace_back("past_key_values.1.value", kv1_ti.GetConst());

  std::vector<Ort::ValueInfo> outputs;
  outputs.emplace_back("logits", logits_ti.GetConst());
  outputs.emplace_back("present.0.key", kv0_ti.GetConst());
  outputs.emplace_back("present.0.value", kv0_ti.GetConst());
  outputs.emplace_back("present.1.key", kv1_ti.GetConst());
  outputs.emplace_back("present.1.value", kv1_ti.GetConst());

  Ort::Graph graph;
  graph.SetInputs(inputs);
  graph.SetOutputs(outputs);

  const int64_t concat_axis = 2;
  auto add_kv_concat = [&](const char* name, const char* past_name, const char* new_name, const char* present_name) {
    std::vector<Ort::OpAttr> attrs;
    attrs.emplace_back("axis", &concat_axis, 1, ORT_OP_ATTR_INT);
    Ort::Node node("Concat", "", name, {past_name, new_name}, {present_name}, attrs);
    graph.AddNode(node);
  };

  add_kv_concat("concat_0_k", "past_key_values.0.key", "new_kv0", "present.0.key");
  add_kv_concat("concat_0_v", "past_key_values.0.value", "new_kv0", "present.0.value");
  add_kv_concat("concat_1_k", "past_key_values.1.key", "new_kv1", "present.1.key");
  add_kv_concat("concat_1_v", "past_key_values.1.value", "new_kv1", "present.1.value");

  const int64_t float_type = static_cast<int64_t>(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
  std::vector<Ort::OpAttr> cast_attrs;
  cast_attrs.emplace_back("to", &float_type, 1, ORT_OP_ATTR_INT);
  Ort::Node cast_ids("Cast", "", "cast_ids", {"input_ids"}, {"ids_f32"}, cast_attrs);
  graph.AddNode(cast_ids);

  // Combine batch-indexed KV state with cast_ids via ReduceSum(axes=[1,2,3], keepdims=1) -> Squeeze -> Add.
  std::vector<Ort::OpAttr> red1_attrs;
  const int64_t axes1[3] = {1, 2, 3};
  const int64_t kd1 = 1;
  red1_attrs.emplace_back("axes", axes1, 3, ORT_OP_ATTR_INTS);
  red1_attrs.emplace_back("keepdims", &kd1, 1, ORT_OP_ATTR_INT);
  Ort::Node red_k0("ReduceSum", "", "reduce_k0", {"present.0.key"}, {"k0_sum_4d"}, red1_attrs);
  graph.AddNode(red_k0);

  std::vector<Ort::OpAttr> sq_attrs;
  const int64_t sq_axes[2] = {2, 3};
  sq_attrs.emplace_back("axes", sq_axes, 2, ORT_OP_ATTR_INTS);
  Ort::Node sq_k0("Squeeze", "", "squeeze_k0", {"k0_sum_4d"}, {"k0_sum_2d"}, sq_attrs);
  graph.AddNode(sq_k0);

  std::vector<Ort::OpAttr> no_attrs;
  Ort::Node add_logits("Add", "", "add_logits", {"ids_f32", "k0_sum_2d"}, {"logits"}, no_attrs);
  graph.AddNode(add_logits);

  std::vector<Ort::Model::DomainOpsetPair> opsets{{"", 12}};
  Ort::Model model(opsets);
  model.AddGraph(graph);
  return model;
}

}  // namespace

struct ort_abi_gqa_placement : public ortAbiTestFixture {};

TEST_F(ort_abi_gqa_placement, requires_hint_unless_accepted) {
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
  scoped_environment_var accept_var("ORT_OPENVINO_ACCEPT_OPS", "");
  scoped_environment_var reject_var("ORT_OPENVINO_REJECT_OPS", "");

  EXPECT_EXIT(
      {
        auto model = build_gqa_model(/*num_heads=*/4, /*kv_num_heads=*/2, /*head_size=*/16,
                                     /*packed_qkv=*/false, /*do_rotary=*/false);
        for (const auto* hint : {"", "false"}) {
          bool threw = false;
          try {
            if (*hint != '\0') {
              session_options_t ov_opts(device_t("CPU"), {}, {{"hint_enable_gqa", hint}});
              Ort::Session sess(env_, model, ov_opts);
            } else {
              session_options_t ov_opts(device_t("CPU"), {}, {});
              Ort::Session sess(env_, model, ov_opts);
            }
          } catch (const Ort::Exception&) {
            threw = true;
          }
          if (!threw) {
            std::exit(1);
          }
        }
        std::exit(0);
      },
      ::testing::ExitedWithCode(0), "");
}

TEST_F(ort_abi_gqa_placement, reject_ops_overrides_hint_and_accept_ops) {
  OVEP_SKIP_IF_OV_BELOW(2026, 3);
  ::testing::GTEST_FLAG(death_test_style) = "threadsafe";

  // Same GQA model in fresh CPU processes: claimed with hint + allow,
  // and with accept+reject+hint: rejected in non-production builds, still claimed in production.
  {
    scoped_environment_var accept_var("ORT_OPENVINO_ACCEPT_OPS", "");
    scoped_environment_var reject_var("ORT_OPENVINO_REJECT_OPS", "");
    EXPECT_EXIT(
        {
          auto model = build_gqa_model(/*num_heads=*/4, /*kv_num_heads=*/2, /*head_size=*/16,
                                       /*packed_qkv=*/false, /*do_rotary=*/false);
          session_options_t ov_opts(
              device_t("CPU"),
              {{kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1"}},
              {{"hint_enable_gqa", "true"}});
          Ort::Session sess(env_, model, ov_opts);
          std::exit(is_gqa_placed_on_ovep(sess) ? 0 : 1);
        },
        ::testing::ExitedWithCode(0), "");
  }

  {
    scoped_environment_var accept_var("ORT_OPENVINO_ACCEPT_OPS", "com.microsoft:GroupQueryAttention");
    scoped_environment_var reject_var("ORT_OPENVINO_REJECT_OPS", "com.microsoft:GroupQueryAttention");
    EXPECT_EXIT(
        { std::exit(check_reject_override_placement(env_)); },
        ::testing::ExitedWithCode(0), "");
  }
}

TEST_F(ort_abi_gqa_placement, stateful_heterogeneous_multibatch_beam_idx_fallback) {
  for (int64_t batch_dim : {int64_t{2}, int64_t{-1}}) {
    SCOPED_TRACE(batch_dim == 2 ? "static_batch_2" : "dynamic_batch_2");
    auto model = build_heterogeneous_stateful_kv_model(batch_dim);
    session_options_t ov_opts(device_t("CPU"), {}, {{"enable_causallm", "1"}});
    Ort::Session sess(env_, model, ov_opts);

    const char* in_names[] = {"input_ids", "new_kv0", "new_kv1"};
    const char* out_names[] = {"logits"};

    // Prefill: B=2, seq=3. Batch 0 gets kv0=1.0, batch 1 gets kv0=10.0.
    // sum(present.0.key[b]) = 2 * 3 * 4 * val = 24 * val.
    {
      std::vector<int64_t> ids{1, 2, 3, 4, 5, 6};
      std::vector<float> kv0(2 * 2 * 3 * 4);
      std::fill_n(kv0.begin(), 2 * 3 * 4, 1.0f);
      std::fill_n(kv0.begin() + 2 * 3 * 4, 2 * 3 * 4, 10.0f);
      std::vector<float> kv1(2 * 4 * 3 * 4, 0.5f);

      std::vector<Ort::Value> in_vals;
      in_vals.push_back(make_cpu_tensor(ids, {2, 3}));
      in_vals.push_back(make_cpu_tensor(kv0, {2, 2, 3, 4}));
      in_vals.push_back(make_cpu_tensor(kv1, {2, 4, 3, 4}));

      auto outs = sess.Run(Ort::RunOptions{}, in_names, in_vals.data(), 3, out_names, 1);
      ASSERT_EQ(outs[0].GetTensorTypeAndShapeInfo().GetShape(), (std::vector<int64_t>{2, 3}));
      const auto logits = extract_floats(outs[0]);
      EXPECT_NEAR(logits[0], 1.0f + 24.0f, 1e-4f);
      EXPECT_NEAR(logits[3], 4.0f + 240.0f, 1e-4f);
    }

    // Decode: B=2, seq=1. Batch 0 appends kv0=2.0 (+16), batch 1 appends kv0=20.0 (+160).
    // Identity beam_idx=[0, 1] must keep batch 1's state distinct from batch 0's state.
    {
      std::vector<int64_t> ids{7, 8};
      std::vector<float> kv0(2 * 2 * 1 * 4);
      std::fill_n(kv0.begin(), 2 * 1 * 4, 2.0f);
      std::fill_n(kv0.begin() + 2 * 1 * 4, 2 * 1 * 4, 20.0f);
      std::vector<float> kv1(2 * 4 * 1 * 4, 0.5f);

      std::vector<Ort::Value> in_vals;
      in_vals.push_back(make_cpu_tensor(ids, {2, 1}));
      in_vals.push_back(make_cpu_tensor(kv0, {2, 2, 1, 4}));
      in_vals.push_back(make_cpu_tensor(kv1, {2, 4, 1, 4}));

      auto outs = sess.Run(Ort::RunOptions{}, in_names, in_vals.data(), 3, out_names, 1);
      ASSERT_EQ(outs[0].GetTensorTypeAndShapeInfo().GetShape(), (std::vector<int64_t>{2, 1}));
      const auto logits = extract_floats(outs[0]);
      EXPECT_NEAR(logits[0], 7.0f + 24.0f + 8.0f * 2.0f, 1e-4f);
      EXPECT_NEAR(logits[1], 8.0f + 240.0f + 8.0f * 20.0f, 1e-4f);
    }
  }
}

struct ort_abi_gqa_parity : public ortAbiTestFixture,
                            public testing::WithParamInterface<std::string> {
  std::vector<std::string> additional_required_devices() const override { return {GetParam()}; }
};

TEST_P(ort_abi_gqa_parity, prefill_and_decode_kv_cache_parity) {
  OVEP_SKIP_IF_OV_BELOW(2026, 3);
  run_gqa_parity_case(GetParam(), GqaParityConfig{});
}

TEST_P(ort_abi_gqa_parity, packed_qkv_rotary_and_local_window_parity) {
  OVEP_SKIP_IF_OV_BELOW(2026, 3);
  run_gqa_parity_case(GetParam(), GqaParityConfig{
                                      .packed_qkv = true,
                                      .do_rotary = true,
                                      .local_window_size = 4,
                                  });
}

TEST_P(ort_abi_gqa_parity, explicit_scale_and_local_window_parity) {
  OVEP_SKIP_IF_OV_BELOW(2026, 3);
  // Use a scale distinct from default 1/sqrt(head_size) = 0.25 so dropping explicit scale cannot pass.
  run_gqa_parity_case(GetParam(), GqaParityConfig{
                                      .scale = 0.5f,
                                      .local_window_size = 3,
                                  });
}

TEST_P(ort_abi_gqa_parity, partial_rotary_parity) {
  OVEP_SKIP_IF_OV_BELOW(2027, 0);
  for (bool interleaved : {false, true}) {
    SCOPED_TRACE(interleaved ? "interleaved" : "half_split");
    run_gqa_parity_case(GetParam(), GqaParityConfig{
                                        .head_size = 32,
                                        .do_rotary = true,
                                        .rotary_interleaved = interleaved,
                                        .rotary_dim = 16,
                                    });
  }
}

TEST_P(ort_abi_gqa_parity, default_scale_parity) {
  OVEP_SKIP_IF_OV_BELOW(2026, 3);
  // Omit scale (0.0f) to exercise the default 1/sqrt(head_size) path.
  run_gqa_parity_case(GetParam(), GqaParityConfig{
                                      .head_size = 32,
                                      .scale = 0.0f,
                                  });
}

INSTANTIATE_TEST_SUITE_P(ort_abi_gqa,
                         ort_abi_gqa_parity,
                         testing::Values(std::string{"CPU"}, std::string{"GPU"}),
                         [](const testing::TestParamInfo<ort_abi_gqa_parity::ParamType>& info) {
                           return info.param;
                         });
