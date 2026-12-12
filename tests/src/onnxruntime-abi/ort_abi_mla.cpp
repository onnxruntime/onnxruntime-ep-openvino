// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include "ortAbiTestFixture.h"
#include "ov_test_version.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

using namespace ovep_tests;
using namespace ovep_tests::onnxruntime_abi;

using device_t = ortAbiTestFixture::device_wrapper_t;
using session_options_t = ortAbiTestFixture::session_options_wrapper_t;

namespace {

bool runtime_ort_supports_mla_schema() {
  const std::string ver = Ort::GetVersionString();
  int major = 0;
  int minor = 0;
  const auto dot1 = ver.find('.');
  if (dot1 == std::string::npos) {
    return false;
  }
  const auto dot2 = ver.find('.', dot1 + 1);
  try {
    major = std::stoi(ver.substr(0, dot1));
    minor = std::stoi(ver.substr(dot1 + 1, dot2 == std::string::npos ? std::string::npos : dot2 - dot1 - 1));
  } catch (const std::exception&) {
    return false;
  }
  return major > 1 || (major == 1 && minor >= 33);
}

#define OVEP_SKIP_IF_MLA_UNAVAILABLE()                                                                  \
  do {                                                                                                  \
    OVEP_SKIP_IF_OV_BELOW(2027, 0);                                                                     \
    if (!runtime_ort_supports_mla_schema()) {                                                           \
      GTEST_SKIP() << "Requires ONNX Runtime 1.33+ for com.microsoft::MultiHeadLatentAttention schema " \
                   << "(runtime is " << Ort::GetVersionString() << ")";                                 \
    }                                                                                                   \
  } while (false)

Ort::ValueInfo make_tensor_vi(const std::string& name,
                              ONNXTensorElementDataType elem_type,
                              const std::vector<int64_t>& dims,
                              const std::vector<std::string>& symbolic_dims = {}) {
  Ort::TensorTypeAndShapeInfo shape_info(elem_type, dims, symbolic_dims.empty() ? nullptr : &symbolic_dims);
  auto type_info = Ort::TypeInfo::CreateTensorInfo(shape_info.GetConst());
  return Ort::ValueInfo(name, type_info.GetConst());
}

struct MlaSpec {
  ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  int64_t num_heads = 4;
  int64_t head_size = 12;
  int64_t v_head_size = 8;
  int64_t v_offset = 0;
  float scale = 0.25f;
  bool has_past = true;
  bool has_present = true;
  std::optional<int64_t> fixed_batch;
  std::optional<int64_t> fixed_seq_len;
  std::string past_name = "past_kv";
  std::string present_name = "present_kv";
};

Ort::Model build_mla_model(const MlaSpec& s) {
  const int64_t b = s.fixed_batch.value_or(-1);
  const int64_t seq = s.fixed_seq_len.value_or(-1);
  const std::string b_sym = s.fixed_batch ? "" : "batch";
  const std::string seq_sym = s.fixed_seq_len ? "" : "seq";

  Ort::Graph graph;
  std::vector<Ort::ValueInfo> inputs;
  inputs.push_back(make_tensor_vi("query", s.elem_type, {b, seq, s.num_heads * s.head_size}, {b_sym, seq_sym, ""}));
  inputs.push_back(make_tensor_vi("key", s.elem_type, {b, seq, s.head_size}, {b_sym, seq_sym, ""}));
  if (s.has_past) {
    inputs.push_back(make_tensor_vi(s.past_name, s.elem_type, {b, 1, -1, s.head_size}, {b_sym, "", "past_seq", ""}));
  }
  inputs.push_back(make_tensor_vi("seqlens_k", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {b}, {b_sym}));
  inputs.push_back(make_tensor_vi("total_sequence_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
  graph.SetInputs(inputs);

  std::vector<Ort::ValueInfo> outputs;
  outputs.push_back(make_tensor_vi("output", s.elem_type, {b, seq, s.num_heads * s.v_head_size}, {b_sym, seq_sym, ""}));
  if (s.has_present) {
    outputs.push_back(make_tensor_vi(s.present_name, s.elem_type, {b, 1, -1, s.head_size}, {b_sym, "", "total_seq", ""}));
  }
  graph.SetOutputs(outputs);

  std::vector<Ort::OpAttr> attrs;
  attrs.emplace_back("num_heads", &s.num_heads, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("v_head_size", &s.v_head_size, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("v_offset", &s.v_offset, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("scale", &s.scale, 1, ORT_OP_ATTR_FLOAT);

  std::vector<std::string> node_inputs{"query", "key", s.has_past ? s.past_name : "", "seqlens_k", "total_sequence_length"};
  std::vector<std::string> node_outputs{"output"};
  if (s.has_present) {
    node_outputs.push_back(s.present_name);
  }
  Ort::Node node("MultiHeadLatentAttention", "com.microsoft", "mla_0", node_inputs, node_outputs, attrs);
  graph.AddNode(node);

  std::vector<Ort::Model::DomainOpsetPair> opsets{{"", 19}, {"com.microsoft", 1}};
  Ort::Model model(opsets);
  model.AddGraph(graph);
  return model;
}

// Hybrid model: layer 0 GQA (2 KV heads x 8 dim, key/value pair) + layer 1 MLA (1 latent head x 12 dim).
Ort::Model build_hybrid_gqa_mla_model() {
  constexpr int64_t kGqaHeads = 4;
  constexpr int64_t kGqaKvHeads = 2;
  constexpr int64_t kGqaHeadSize = 8;
  constexpr int64_t kMlaHeads = 4;
  constexpr int64_t kMlaHeadSize = 12;
  constexpr int64_t kMlaVHeadSize = 8;
  constexpr int64_t kZero = 0;
  constexpr float kScale = 0.25f;

  Ort::Graph graph;
  std::vector<Ort::ValueInfo> inputs;
  inputs.push_back(make_tensor_vi("gqa_query", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kGqaHeads * kGqaHeadSize}, {"", "seq", ""}));
  inputs.push_back(make_tensor_vi("gqa_key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kGqaKvHeads * kGqaHeadSize}, {"", "seq", ""}));
  inputs.push_back(make_tensor_vi("gqa_value", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kGqaKvHeads * kGqaHeadSize}, {"", "seq", ""}));
  inputs.push_back(make_tensor_vi("past_key_values.0.key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, kGqaKvHeads, -1, kGqaHeadSize}, {"", "", "past_seq", ""}));
  inputs.push_back(make_tensor_vi("past_key_values.0.value", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, kGqaKvHeads, -1, kGqaHeadSize}, {"", "", "past_seq", ""}));
  inputs.push_back(make_tensor_vi("mla_query", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kMlaHeads * kMlaHeadSize}, {"", "seq", ""}));
  inputs.push_back(make_tensor_vi("mla_key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kMlaHeadSize}, {"", "seq", ""}));
  inputs.push_back(make_tensor_vi("past_key_values.1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, -1, kMlaHeadSize}, {"", "", "past_seq", ""}));
  inputs.push_back(make_tensor_vi("seqlens_k", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
  inputs.push_back(make_tensor_vi("total_sequence_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
  graph.SetInputs(inputs);

  std::vector<Ort::ValueInfo> outputs;
  outputs.push_back(make_tensor_vi("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kGqaHeads * kGqaHeadSize}, {"", "seq", ""}));
  outputs.push_back(make_tensor_vi("present.0.key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, kGqaKvHeads, -1, kGqaHeadSize}, {"", "", "total_seq", ""}));
  outputs.push_back(make_tensor_vi("present.0.value", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, kGqaKvHeads, -1, kGqaHeadSize}, {"", "", "total_seq", ""}));
  outputs.push_back(make_tensor_vi("present.1", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, -1, kMlaHeadSize}, {"", "", "total_seq", ""}));
  graph.SetOutputs(outputs);

  std::vector<Ort::OpAttr> gqa_attrs;
  gqa_attrs.emplace_back("num_heads", &kGqaHeads, 1, ORT_OP_ATTR_INT);
  gqa_attrs.emplace_back("kv_num_heads", &kGqaKvHeads, 1, ORT_OP_ATTR_INT);
  gqa_attrs.emplace_back("scale", &kScale, 1, ORT_OP_ATTR_FLOAT);
  Ort::Node gqa("GroupQueryAttention", "com.microsoft", "gqa_0",
                {"gqa_query", "gqa_key", "gqa_value", "past_key_values.0.key", "past_key_values.0.value",
                 "seqlens_k", "total_sequence_length"},
                {"gqa_output", "present.0.key", "present.0.value"}, gqa_attrs);
  graph.AddNode(gqa);

  std::vector<Ort::OpAttr> mla_attrs;
  mla_attrs.emplace_back("num_heads", &kMlaHeads, 1, ORT_OP_ATTR_INT);
  mla_attrs.emplace_back("v_head_size", &kMlaVHeadSize, 1, ORT_OP_ATTR_INT);
  mla_attrs.emplace_back("v_offset", &kZero, 1, ORT_OP_ATTR_INT);
  mla_attrs.emplace_back("scale", &kScale, 1, ORT_OP_ATTR_FLOAT);
  Ort::Node mla("MultiHeadLatentAttention", "com.microsoft", "mla_1",
                {"mla_query", "mla_key", "past_key_values.1", "seqlens_k", "total_sequence_length"},
                {"mla_output", "present.1"}, mla_attrs);
  graph.AddNode(mla);

  Ort::Node add("Add", "", "combine", {"gqa_output", "mla_output"}, {"output"});
  graph.AddNode(add);

  std::vector<Ort::Model::DomainOpsetPair> opsets{{"", 19}, {"com.microsoft", 1}};
  Ort::Model model(opsets);
  model.AddGraph(graph);
  return model;
}

std::vector<float> random_floats(size_t count, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
  std::vector<float> v(count);
  for (float& x : v) x = dist(rng);
  return v;
}

void expect_near_vec(const std::vector<float>& actual,
                     const std::vector<float>& expected,
                     float tol,
                     std::string_view label) {
  ASSERT_EQ(actual.size(), expected.size()) << label;
  for (size_t i = 0; i < actual.size(); ++i) {
    ASSERT_TRUE(std::isfinite(actual[i])) << label << "[" << i << "]";
    EXPECT_NEAR(actual[i], expected[i], tol) << label << "[" << i << "]";
  }
}

void set_dynamic_option(Ort::Session& session, const char* key, const char* value) {
  session.SetEpDynamicOptions(&key, &value, 1);
}

// Reorders rows along axis 2 of a 4D [1, heads, seq_len, head_size] cache:
// dst_row = src_row for every pair in (src_indices, dst_indices).
std::vector<float> apply_cache_reorder(const std::vector<float>& cache,
                                       int64_t heads,
                                       int64_t seq_len,
                                       int64_t head_size,
                                       const std::vector<int64_t>& src_rows,
                                       const std::vector<int64_t>& dst_rows) {
  std::vector<float> out = cache;
  for (int64_t h = 0; h < heads; ++h) {
    for (size_t i = 0; i < src_rows.size(); ++i) {
      const size_t src_off = static_cast<size_t>((h * seq_len + src_rows[i]) * head_size);
      const size_t dst_off = static_cast<size_t>((h * seq_len + dst_rows[i]) * head_size);
      std::copy_n(cache.data() + src_off, static_cast<size_t>(head_size), out.data() + dst_off);
    }
  }
  return out;
}

session_options_t make_ov_options(const std::string& device,
                                  std::map<std::string, std::string> provider_opts = {},
                                  std::map<std::string, std::string> load_cfg = {},
                                  bool record_assignment = false,
                                  bool force_cpu_f32 = true) {
  std::map<std::string, std::string> sess_cfg;
  if (record_assignment) {
    sess_cfg[kOrtSessionOptionsRecordEpGraphAssignmentInfo] = "1";
  }
  if (device == "CPU" && force_cpu_f32 && !load_cfg.contains("INFERENCE_PRECISION_HINT")) {
    load_cfg["INFERENCE_PRECISION_HINT"] = "f32";
  }
  if (device == "NPU") {
    provider_opts.try_emplace("hint_enable_npu_mla", "1");
    if (!load_cfg.contains("NPU_USE_NPUW")) {
      load_cfg["NPU_USE_NPUW"] = "YES";
      load_cfg["NPUW_LLM_MAX_CONTEXT_LEN"] = "16";
    }
  }
  return session_options_t(device_t(device), std::move(sess_cfg), std::move(provider_opts), std::move(load_cfg));
}

void assert_op_assigned_to_ovep(const Ort::Session& session, std::string_view op_type) {
  const auto assignments = session.GetEpGraphAssignmentInfo();
  bool found_on_ovep = false;
  for (const auto& subgraph : assignments) {
    const std::string ep_name = subgraph.GetEpName();
    for (const auto& node : subgraph.GetNodes()) {
      if (node.GetDomain() == std::string("com.microsoft") && node.GetOperatorType() == op_type) {
        EXPECT_EQ(ep_name, "OpenVINOExecutionProvider");
        found_on_ovep = (ep_name == "OpenVINOExecutionProvider");
      }
    }
  }
  ASSERT_TRUE(found_on_ovep) << op_type << " was not assigned to OpenVINOExecutionProvider";
}

void assert_mla_assigned_to_ovep(const Ort::Session& session) {
  assert_op_assigned_to_ovep(session, "MultiHeadLatentAttention");
}

struct MlaStepOut {
  std::vector<float> output;
  std::vector<int64_t> output_shape;
  std::vector<float> present;
  std::vector<int64_t> present_shape;
};

MlaStepOut run_mla_f32(Ort::Session& session,
                       const MlaSpec& spec,
                       int64_t batch,
                       int64_t seq,
                       const std::vector<float>& q,
                       const std::vector<float>& k,
                       const std::vector<int32_t>& seqlens,
                       int32_t total,
                       const std::optional<std::vector<float>>& past = std::nullopt,
                       int64_t past_len = 0,
                       bool fetch_present = true) {
  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  const std::array<int64_t, 3> q_shape{batch, seq, spec.num_heads * spec.head_size};
  const std::array<int64_t, 3> k_shape{batch, seq, spec.head_size};
  const std::array<int64_t, 4> past_shape{batch, 1, past_len, spec.head_size};
  const std::array<int64_t, 1> seqlens_shape{batch};
  const std::array<int64_t, 1> total_shape{1};
  std::array<int32_t, 1> total_arr{total};

  std::vector<const char*> in_names{"query", "key"};
  std::vector<Ort::Value> in_vals;
  in_vals.push_back(Ort::Value::CreateTensor<float>(mem, const_cast<float*>(q.data()), q.size(), q_shape.data(), 3));
  in_vals.push_back(Ort::Value::CreateTensor<float>(mem, const_cast<float*>(k.data()), k.size(), k_shape.data(), 3));

  std::vector<float> past_copy;
  if (past.has_value()) {
    past_copy = *past;
    in_names.push_back(spec.past_name.c_str());
    in_vals.push_back(Ort::Value::CreateTensor<float>(mem, past_copy.data(), past_copy.size(), past_shape.data(), 4));
  }
  in_names.push_back("seqlens_k");
  in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, const_cast<int32_t*>(seqlens.data()), seqlens.size(), seqlens_shape.data(), 1));
  in_names.push_back("total_sequence_length");
  in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, total_arr.data(), 1, total_shape.data(), 1));

  std::vector<const char*> out_names{"output"};
  if (fetch_present && spec.has_present) {
    out_names.push_back(spec.present_name.c_str());
  }

  auto outs = session.Run(Ort::RunOptions{nullptr},
                          in_names.data(), in_vals.data(), in_vals.size(),
                          out_names.data(), out_names.size());

  MlaStepOut res;
  res.output_shape = outs[0].GetTensorTypeAndShapeInfo().GetShape();
  const size_t n0 = outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
  res.output.assign(outs[0].GetTensorData<float>(), outs[0].GetTensorData<float>() + n0);
  if (outs.size() > 1) {
    res.present_shape = outs[1].GetTensorTypeAndShapeInfo().GetShape();
    const size_t n1 = outs[1].GetTensorTypeAndShapeInfo().GetElementCount();
    res.present.assign(outs[1].GetTensorData<float>(), outs[1].GetTensorData<float>() + n1);
  }
  return res;
}

}  // namespace

struct ort_abi_mla : public ortAbiSingleDeviceTestFixture {};

// Verifies positive OVEP placement (GetEpGraphAssignmentInfo + DisableCPUEPFallback=1)
// and numerical parity against ORT CPU for first-prompt prefill without past_kv.
TEST_P(ort_abi_mla, prefill_no_past_placement_and_parity) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  const std::string& device = GetParam();
  MlaSpec spec;
  spec.has_past = false;
  spec.has_present = true;
  if (device == "NPU") {
    spec.fixed_batch = 1;
    spec.fixed_seq_len = 4;
  }

  auto model = build_mla_model(spec);
  session_options_t ref_opts(device_t("MLAS"));
  Ort::Session ref_sess(env_, model, ref_opts);

  session_options_t ov_opts = make_ov_options(device, {}, {}, /*record_assignment=*/true);
  Ort::Session ov_sess(env_, model, ov_opts);
  assert_mla_assigned_to_ovep(ov_sess);

  const auto q = random_floats(static_cast<size_t>(4 * spec.num_heads * spec.head_size), 101);
  const auto k = random_floats(static_cast<size_t>(4 * spec.head_size), 102);
  const auto ref = run_mla_f32(ref_sess, spec, 1, 4, q, k, {3}, 4);
  const auto ov = run_mla_f32(ov_sess, spec, 1, 4, q, k, {3}, 4);

  const float tol = (device == "CPU") ? 1e-4f : 5e-3f;
  EXPECT_EQ(ov.output_shape, ref.output_shape);
  EXPECT_EQ(ov.present_shape, ref.present_shape);
  expect_near_vec(ov.output, ref.output, tol, "output");
  expect_near_vec(ov.present, ref.present, tol, "present_kv");
}

// Covers growing KV cache: prefill, chunked prefill, multi-step decode, non-zero v_offset,
// batched right-padded prompt + decode, optional present_kv omitted, and FP16.
TEST_P(ort_abi_mla, numeric_parity_matrix_matches_ort_cpu) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  const std::string& device = GetParam();
  if (device == "NPU") {
    GTEST_SKIP() << "Dynamic-shape parity matrix runs on CPU/GPU";
  }
  const float tol = (device == "CPU") ? 1e-4f : 5e-3f;

  // 1. Prefill (S=3) -> chunked prefill (S=2) -> decode (S=1) -> decode (S=1) with v_offset > 0.
  {
    MlaSpec spec;
    spec.head_size = 16;
    spec.v_head_size = 10;
    spec.v_offset = 4;
    spec.scale = 0.2f;
    auto model = build_mla_model(spec);
    session_options_t ref_opts(device_t("MLAS"));
    session_options_t ov_opts = make_ov_options(device, {}, {}, /*record_assignment=*/true);
    Ort::Session ref_sess(env_, model, ref_opts);
    Ort::Session ov_sess(env_, model, ov_opts);
    assert_mla_assigned_to_ovep(ov_sess);

    std::vector<float> ref_cache;
    std::vector<float> ov_cache;
    int64_t past_len = 0;
    uint32_t seed = 200;
    for (int64_t seq : {3, 2, 1, 1}) {
      const int32_t total = static_cast<int32_t>(past_len + seq);
      const auto q = random_floats(static_cast<size_t>(seq * spec.num_heads * spec.head_size), ++seed);
      const auto k = random_floats(static_cast<size_t>(seq * spec.head_size), ++seed);
      const auto ref = run_mla_f32(ref_sess, spec, 1, seq, q, k, {total - 1}, total, ref_cache, past_len);
      const auto ov = run_mla_f32(ov_sess, spec, 1, seq, q, k, {total - 1}, total, ov_cache, past_len);
      expect_near_vec(ov.output, ref.output, tol, "multistep output");
      expect_near_vec(ov.present, ref.present, tol, "multistep present");
      ref_cache = ref.present;
      ov_cache = ov.present;
      past_len = total;
    }
  }

  // 2. Batched (B=2) right-padded prompt (seqlens_k={1, 3}, S=4) + batched decode (S=1).
  {
    MlaSpec spec;
    spec.num_heads = 3;
    spec.head_size = 14;
    spec.v_head_size = 8;
    spec.v_offset = 6;
    spec.scale = 0.3f;
    auto model = build_mla_model(spec);
    session_options_t ref_opts(device_t("MLAS"));
    session_options_t ov_opts = make_ov_options(device, {}, {}, /*record_assignment=*/true);
    Ort::Session ref_sess(env_, model, ref_opts);
    Ort::Session ov_sess(env_, model, ov_opts);
    assert_mla_assigned_to_ovep(ov_sess);

    const auto q0 = random_floats(static_cast<size_t>(2 * 4 * spec.num_heads * spec.head_size), 301);
    const auto k0 = random_floats(static_cast<size_t>(2 * 4 * spec.head_size), 302);
    const std::vector<int32_t> sl0{1, 3};
    const auto ref0 = run_mla_f32(ref_sess, spec, 2, 4, q0, k0, sl0, 4, std::vector<float>{}, 0);
    const auto ov0 = run_mla_f32(ov_sess, spec, 2, 4, q0, k0, sl0, 4, std::vector<float>{}, 0);
    expect_near_vec(ov0.output, ref0.output, tol, "batched prompt output");

    ASSERT_EQ(ov0.present_shape, ref0.present_shape);
    ASSERT_EQ(ov0.present.size(), ref0.present.size());
    const int64_t len0 = ref0.present_shape[2];
    for (int64_t b = 0; b < 2; ++b) {
      for (int64_t r = 0; r <= sl0[static_cast<size_t>(b)]; ++r) {
        for (int64_t d = 0; d < spec.head_size; ++d) {
          const size_t idx = static_cast<size_t>((b * len0 + r) * spec.head_size + d);
          EXPECT_NEAR(ov0.present[idx], ref0.present[idx], tol);
        }
      }
    }

    const auto q1 = random_floats(static_cast<size_t>(2 * 1 * spec.num_heads * spec.head_size), 303);
    const auto k1 = random_floats(static_cast<size_t>(2 * 1 * spec.head_size), 304);
    const auto ref1 = run_mla_f32(ref_sess, spec, 2, 1, q1, k1, {2, 4}, 5, ref0.present, len0);
    const auto ov1 = run_mla_f32(ov_sess, spec, 2, 1, q1, k1, {2, 4}, 5, ov0.present, len0);
    expect_near_vec(ov1.output, ref1.output, tol, "batched decode output");
  }

  // 3. Optional present_kv omitted & FP16 parity.
  {
    MlaSpec spec;
    spec.elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    spec.has_past = false;
    spec.has_present = false;
    spec.num_heads = 2;
    spec.head_size = 12;
    spec.v_head_size = 8;
    spec.v_offset = 2;
    auto model = build_mla_model(spec);
    session_options_t ref_opts(device_t("MLAS"));
    session_options_t ov_opts = make_ov_options(device, {}, {}, /*record_assignment=*/true, /*force_cpu_f32=*/false);
    Ort::Session ref_sess(env_, model, ref_opts);
    Ort::Session ov_sess(env_, model, ov_opts);
    assert_mla_assigned_to_ovep(ov_sess);

    const auto q_f32 = random_floats(static_cast<size_t>(3 * spec.num_heads * spec.head_size), 401);
    const auto k_f32 = random_floats(static_cast<size_t>(3 * spec.head_size), 402);
    std::vector<Ort::Float16_t> q_f16(q_f32.size());
    std::vector<Ort::Float16_t> k_f16(k_f32.size());
    for (size_t i = 0; i < q_f32.size(); ++i) q_f16[i] = Ort::Float16_t(q_f32[i]);
    for (size_t i = 0; i < k_f32.size(); ++i) k_f16[i] = Ort::Float16_t(k_f32[i]);

    auto run_fp16 = [&](Ort::Session& sess) {
      Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      const std::array<int64_t, 3> q_shape{1, 3, spec.num_heads * spec.head_size};
      const std::array<int64_t, 3> k_shape{1, 3, spec.head_size};
      const std::array<int64_t, 1> s1{1};
      std::array<int32_t, 1> sl{2};
      std::array<int32_t, 1> tot{3};
      std::array<const char*, 4> names{"query", "key", "seqlens_k", "total_sequence_length"};
      std::vector<Ort::Value> vals;
      vals.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(mem, q_f16.data(), q_f16.size(), q_shape.data(), 3));
      vals.push_back(Ort::Value::CreateTensor<Ort::Float16_t>(mem, k_f16.data(), k_f16.size(), k_shape.data(), 3));
      vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, sl.data(), 1, s1.data(), 1));
      vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, tot.data(), 1, s1.data(), 1));
      const char* out_name = "output";
      auto outs = sess.Run(Ort::RunOptions{nullptr}, names.data(), vals.data(), vals.size(), &out_name, 1);
      const auto* ptr = outs[0].GetTensorData<Ort::Float16_t>();
      const size_t n = outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
      std::vector<float> res(n);
      for (size_t i = 0; i < n; ++i) res[i] = ptr[i].ToFloat();
      return res;
    };

    expect_near_vec(run_fp16(ov_sess), run_fp16(ref_sess), 2e-2f, "fp16 no-present output");
  }
}

// Verifies no-past prefill -> static B=1, S=1 multi-step decode (t=1->2->3) with v_offset > 0
// and independent KV-cache feedback per backend against ORT CPU.
TEST_P(ort_abi_mla, multistep_decode_with_v_offset_parity) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  const std::string& device = GetParam();
  const float tol = (device == "CPU") ? 1e-4f : 5e-3f;

  constexpr int64_t kPrefillSeq = 3;
  MlaSpec prefill_spec;
  prefill_spec.num_heads = 4;
  prefill_spec.head_size = 24;
  prefill_spec.v_head_size = 14;
  prefill_spec.v_offset = 6;
  prefill_spec.scale = 0.25f;
  prefill_spec.has_past = false;
  if (device == "NPU") {
    prefill_spec.fixed_batch = 1;
    prefill_spec.fixed_seq_len = kPrefillSeq;
  }

  MlaSpec decode_spec = prefill_spec;
  decode_spec.has_past = true;
  decode_spec.fixed_batch = 1;
  decode_spec.fixed_seq_len = 1;

  auto prefill_model = build_mla_model(prefill_spec);
  auto decode_model = build_mla_model(decode_spec);

  session_options_t ref_opts_p(device_t("MLAS"));
  session_options_t ov_opts_p = make_ov_options(device, {}, {}, /*record_assignment=*/true);
  Ort::Session ref_prefill(env_, prefill_model, ref_opts_p);
  Ort::Session ov_prefill(env_, prefill_model, ov_opts_p);
  assert_mla_assigned_to_ovep(ov_prefill);

  session_options_t ref_opts_d(device_t("MLAS"));
  session_options_t ov_opts_d = make_ov_options(device, {}, {}, /*record_assignment=*/true);
  Ort::Session ref_decode(env_, decode_model, ref_opts_d);
  Ort::Session ov_decode(env_, decode_model, ov_opts_d);
  assert_mla_assigned_to_ovep(ov_decode);

  const auto q0 =
      random_floats(static_cast<size_t>(kPrefillSeq * prefill_spec.num_heads * prefill_spec.head_size), 701);
  const auto k0 = random_floats(static_cast<size_t>(kPrefillSeq * prefill_spec.head_size), 702);
  const auto ref0 = run_mla_f32(ref_prefill, prefill_spec, 1, kPrefillSeq, q0, k0, {kPrefillSeq - 1}, kPrefillSeq);
  const auto ov0 = run_mla_f32(ov_prefill, prefill_spec, 1, kPrefillSeq, q0, k0, {kPrefillSeq - 1}, kPrefillSeq);
  EXPECT_EQ(ov0.output_shape, ref0.output_shape);
  EXPECT_EQ(ov0.present_shape, ref0.present_shape);
  expect_near_vec(ov0.output, ref0.output, tol, "multistep prefill output");
  expect_near_vec(ov0.present, ref0.present, tol, "multistep prefill present_kv");

  std::vector<float> ref_past = ref0.present;
  std::vector<float> ov_past = ov0.present;
  int64_t past_len = kPrefillSeq;

  for (int step = 1; step <= 3; ++step) {
    const auto qd = random_floats(static_cast<size_t>(decode_spec.num_heads * decode_spec.head_size),
                                  710 + static_cast<uint32_t>(step * 10));
    const auto kd = random_floats(static_cast<size_t>(decode_spec.head_size),
                                  711 + static_cast<uint32_t>(step * 10));
    const int32_t total = static_cast<int32_t>(past_len + 1);
    auto ref_step = run_mla_f32(ref_decode, decode_spec, 1, 1, qd, kd, {static_cast<int32_t>(past_len)}, total,
                                ref_past, past_len);
    auto ov_step = run_mla_f32(ov_decode, decode_spec, 1, 1, qd, kd, {static_cast<int32_t>(past_len)}, total,
                               ov_past, past_len);
    EXPECT_EQ(ov_step.output_shape, ref_step.output_shape);
    EXPECT_EQ(ov_step.present_shape, ref_step.present_shape);
    expect_near_vec(ov_step.output, ref_step.output, tol, "decode t=" + std::to_string(step) + " output");
    expect_near_vec(ov_step.present, ref_step.present, tol, "decode t=" + std::to_string(step) + " present_kv");
    ref_past = std::move(ref_step.present);
    ov_past = std::move(ov_step.present);
    ++past_len;
  }

  // S == total starts a new prompt at row zero, even when the last index refers to the previous allocation.
  const auto q = random_floats(static_cast<size_t>(decode_spec.num_heads * decode_spec.head_size), 751);
  const auto key = random_floats(static_cast<size_t>(decode_spec.head_size), 752);
  const std::vector<int32_t> last{static_cast<int32_t>(past_len - 1)};
  const auto ref = run_mla_f32(ref_decode, decode_spec, 1, 1, q, key, last, 1, ref_past, past_len);
  const auto ov = run_mla_f32(ov_decode, decode_spec, 1, 1, q, key, last, 1, ov_past, past_len);
  EXPECT_EQ(ov.present_shape, ref.present_shape);
  expect_near_vec(ov.output, ref.output, tol, "new prompt output");
  for (size_t d = 0; d < key.size(); ++d) {
    EXPECT_NEAR(ov.present.at(d), ref.present.at(d), tol);
  }
}

// Verifies batched (B=2, S>1) first prompt without past_kv and with NaN-poisoned right-padded
// key rows so padded rows cannot leak into outputs or valid present_kv slices.
TEST_P(ort_abi_mla, batched_prompt_no_past_with_nan_padding_parity) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  const std::string& device = GetParam();
  const float tol = (device == "CPU") ? 1e-4f : 5e-3f;

  constexpr int64_t kBatch = 2;
  constexpr int64_t kSeq = 4;
  MlaSpec spec;
  spec.num_heads = 4;
  spec.head_size = 24;
  spec.v_head_size = 14;
  spec.v_offset = 4;
  spec.scale = 0.2f;
  spec.has_past = false;
  if (device == "NPU") {
    spec.fixed_batch = kBatch;
    spec.fixed_seq_len = kSeq;
  }

  auto model = build_mla_model(spec);
  session_options_t ref_opts(device_t("MLAS"));
  session_options_t ov_opts = make_ov_options(device, {}, {}, /*record_assignment=*/true);
  Ort::Session ref_sess(env_, model, ref_opts);
  Ort::Session ov_sess(env_, model, ov_opts);
  assert_mla_assigned_to_ovep(ov_sess);

  const auto q = random_floats(static_cast<size_t>(kBatch * kSeq * spec.num_heads * spec.head_size), 801);
  auto k = random_floats(static_cast<size_t>(kBatch * kSeq * spec.head_size), 802);
  const std::vector<int32_t> seqlens{3, 1};
  for (int64_t b = 0; b < kBatch; ++b) {
    for (int64_t r = static_cast<int64_t>(seqlens[static_cast<size_t>(b)]) + 1; r < kSeq; ++r) {
      std::fill_n(k.data() + (b * kSeq + r) * spec.head_size, spec.head_size,
                  std::numeric_limits<float>::quiet_NaN());
    }
  }

  const auto ref = run_mla_f32(ref_sess, spec, kBatch, kSeq, q, k, seqlens, static_cast<int32_t>(kSeq));
  const auto ov = run_mla_f32(ov_sess, spec, kBatch, kSeq, q, k, seqlens, static_cast<int32_t>(kSeq));

  ASSERT_EQ(ov.output_shape, ref.output_shape);
  ASSERT_EQ(ov.present_shape, ref.present_shape);
  ASSERT_EQ(ov.present.size(), ref.present.size());
  expect_near_vec(ov.output, ref.output, tol, "batched no-past prompt output");

  const int64_t present_len = ref.present_shape[2];
  for (int64_t b = 0; b < kBatch; ++b) {
    for (int64_t r = 0; r <= seqlens[static_cast<size_t>(b)]; ++r) {
      for (int64_t d = 0; d < spec.head_size; ++d) {
        const size_t idx = static_cast<size_t>((b * present_len + r) * spec.head_size + d);
        ASSERT_TRUE(std::isfinite(ov.present[idx])) << "present_kv[" << b << "," << r << "," << d << "]";
        EXPECT_NEAR(ov.present[idx], ref.present[idx], tol) << "present_kv[" << b << "," << r << "," << d << "]";
      }
    }
  }
}

// Verifies stateful single latent-cache naming styles, multi-step parity, rewind, and
// non-identity reorder permutation on GPU (error on CPU).
TEST_P(ort_abi_mla, stateful_single_latent_cache_and_reorder) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  const std::string& device = GetParam();
  if (device == "NPU") {
    GTEST_SKIP() << "NPUW_LLM stateful compilation requires full LLM IO (input_ids/logits)";
  }
  const float tol = (device == "CPU") ? 1e-4f : 5e-3f;

  const std::array<std::pair<std::string, std::string>, 4> naming_styles{{
      {"past_key_values.0", "present.0"},
      {"past_kv_0", "present_kv_0"},
      {"past_key_values.0.kv", "present.0.kv"},
      {"past_kv", "present_kv"},
  }};

  for (const auto& [past_name, present_name] : naming_styles) {
    SCOPED_TRACE(past_name + " -> " + present_name);

    MlaSpec spec;
    spec.fixed_batch = 1;
    spec.past_name = past_name;
    spec.present_name = present_name;
    auto model = build_mla_model(spec);

    session_options_t ref_opts(device_t("MLAS"));
    session_options_t ov_opts = make_ov_options(device, {{"enable_causallm", "1"}}, {}, /*record_assignment=*/true);
    Ort::Session ref_sess(env_, model, ref_opts);
    Ort::Session ov_sess(env_, model, ov_opts);
    assert_mla_assigned_to_ovep(ov_sess);

    std::vector<float> ref_cache;
    int64_t past_len = 0;
    uint32_t seed = 600;
    for (int64_t seq : {3, 1, 1}) {
      const int32_t total = static_cast<int32_t>(past_len + seq);
      const auto q = random_floats(static_cast<size_t>(seq * spec.num_heads * spec.head_size), ++seed);
      const auto k = random_floats(static_cast<size_t>(seq * spec.head_size), ++seed);
      const auto ref = run_mla_f32(ref_sess, spec, 1, seq, q, k, {total - 1}, total, ref_cache, past_len);
      const auto ov = run_mla_f32(ov_sess, spec, 1, seq, q, k, {total - 1}, total, std::nullopt, 0, false);
      expect_near_vec(ov.output, ref.output, tol, "stateful step");
      ref_cache = ref.present;
      past_len = total;
    }

    set_dynamic_option(ov_sess, "kvcache_rewind", "0");
    const auto q_p = random_floats(static_cast<size_t>(3 * spec.num_heads * spec.head_size), 650);
    const auto k_p = random_floats(static_cast<size_t>(3 * spec.head_size), 651);
    const auto ref_p = run_mla_f32(ref_sess, spec, 1, 3, q_p, k_p, {2}, 3, std::vector<float>{}, 0);
    const auto ov_p = run_mla_f32(ov_sess, spec, 1, 3, q_p, k_p, {2}, 3, std::nullopt, 0, false);
    expect_near_vec(ov_p.output, ref_p.output, tol, "post-reset prefill");

    if (device == "CPU") {
      set_dynamic_option(ov_sess, "kvcache_rewind", "1");
      const auto q_d = random_floats(static_cast<size_t>(spec.num_heads * spec.head_size), 652);
      const auto k_d = random_floats(static_cast<size_t>(spec.head_size), 653);
      std::vector<float> trimmed(ref_p.present.begin(), ref_p.present.begin() + spec.head_size);
      const auto ref_d = run_mla_f32(ref_sess, spec, 1, 1, q_d, k_d, {1}, 2, trimmed, 1);
      const auto ov_d = run_mla_f32(ov_sess, spec, 1, 1, q_d, k_d, {1}, 2, std::nullopt, 0, false);
      expect_near_vec(ov_d.output, ref_d.output, tol, "post-trim decode");
      EXPECT_THROW(set_dynamic_option(ov_sess, "kvcache_reorder", "0;0"), Ort::Exception);
    } else if (is_gpu_device_target(device)) {
      // One-way overwrite (rows 1,2 <- row 0): unlike a row swap, attention is NOT invariant to
      // duplicating row 0 over rows 1 and 2, so a no-op reorder is caught by the negative control.
      set_dynamic_option(ov_sess, "kvcache_reorder", "0,0;1,2");
      const auto q_d = random_floats(static_cast<size_t>(spec.num_heads * spec.head_size), 654);
      const auto k_d = random_floats(static_cast<size_t>(spec.head_size), 655);
      const auto overwritten = apply_cache_reorder(ref_p.present, 1, 3, spec.head_size, {0, 0}, {1, 2});
      const auto ref_d = run_mla_f32(ref_sess, spec, 1, 1, q_d, k_d, {3}, 4, overwritten, 3);
      const auto ref_noop = run_mla_f32(ref_sess, spec, 1, 1, q_d, k_d, {3}, 4, ref_p.present, 3);
      float control_diff = 0.0f;
      for (size_t i = 0; i < ref_d.output.size(); ++i) {
        control_diff = std::max(control_diff, std::abs(ref_d.output[i] - ref_noop.output[i]));
      }
      ASSERT_GT(control_diff, 1e-2f) << "Negative control: overwrite must visibly change decode output";
      const auto ov_d = run_mla_f32(ov_sess, spec, 1, 1, q_d, k_d, {3}, 4, std::nullopt, 0, false);
      expect_near_vec(ov_d.output, ref_d.output, tol, "post-overwrite decode");

      // Non-zero kvcache_rewind must work cleanly on GPU MLA even when kvcache_reorder is enabled (#11).
      set_dynamic_option(ov_sess, "kvcache_rewind", "1");
      const auto q_rw = random_floats(static_cast<size_t>(spec.num_heads * spec.head_size), 656);
      const auto k_rw = random_floats(static_cast<size_t>(spec.head_size), 657);
      std::vector<float> trimmed(ref_d.present.begin(), ref_d.present.begin() + spec.head_size);
      const auto ref_rw = run_mla_f32(ref_sess, spec, 1, 1, q_rw, k_rw, {1}, 2, trimmed, 1);
      const auto ov_rw = run_mla_f32(ov_sess, spec, 1, 1, q_rw, k_rw, {1}, 2, std::nullopt, 0, false);
      expect_near_vec(ov_rw.output, ref_rw.output, tol, "GPU post-rewind(1) decode");
    }
  }
}

// Verifies hybrid GQA (key/value pair, 2x8) + MLA (single latent cache, 1x12) coexistence
// in stateful mode, including a one-way overwrite reorder ("0,0;1,2") across both layers
// with a negative control proving a no-op reorder would fail.
TEST_P(ort_abi_mla, stateful_hybrid_gqa_and_mla_reorder) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  const std::string& device = GetParam();
  if (device == "NPU") {
    GTEST_SKIP() << "NPUW_LLM stateful compilation requires full LLM IO (input_ids/logits)";
  }
  const float tol = (device == "CPU") ? 1e-4f : 5e-3f;

  auto model = build_hybrid_gqa_mla_model();
  session_options_t ref_opts(device_t("MLAS"));
  session_options_t ov_opts = make_ov_options(device, {{"enable_causallm", "1"}, {"hint_enable_gqa", "1"}}, {},
                                              /*record_assignment=*/true);
  Ort::Session ref_sess(env_, model, ref_opts);
  Ort::Session ov_sess(env_, model, ov_opts);
  assert_op_assigned_to_ovep(ov_sess, "GroupQueryAttention");
  assert_mla_assigned_to_ovep(ov_sess);

  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<float> ref_k0;
  std::vector<float> ref_v0;
  std::vector<float> ref_kv1;
  int64_t past_len = 0;
  uint32_t seed = 700;

  auto run_hybrid_step = [&](int64_t seq, bool reorder_first) {
    const int32_t total = static_cast<int32_t>(past_len + seq);
    auto gqa_q = random_floats(static_cast<size_t>(seq * 32), ++seed);
    auto gqa_k = random_floats(static_cast<size_t>(seq * 16), ++seed);
    auto gqa_v = random_floats(static_cast<size_t>(seq * 16), ++seed);
    auto mla_q = random_floats(static_cast<size_t>(seq * 48), ++seed);
    auto mla_k = random_floats(static_cast<size_t>(seq * 12), ++seed);
    std::array<int32_t, 1> sl{total - 1};
    std::array<int32_t, 1> tot{total};

    const std::array<int64_t, 3> gq_s{1, seq, 32};
    const std::array<int64_t, 3> gkv_s{1, seq, 16};
    const std::array<int64_t, 4> p0_s{1, 2, past_len, 8};
    const std::array<int64_t, 3> mq_s{1, seq, 48};
    const std::array<int64_t, 3> mk_s{1, seq, 12};
    const std::array<int64_t, 4> p1_s{1, 1, past_len, 12};
    const std::array<int64_t, 1> s1{1};

    auto run_ref = [&](const std::vector<float>& k0, const std::vector<float>& v0, const std::vector<float>& kv1) {
      std::array<const char*, 10> ref_in_names{
          "gqa_query", "gqa_key", "gqa_value", "past_key_values.0.key", "past_key_values.0.value",
          "mla_query", "mla_key", "past_key_values.1", "seqlens_k", "total_sequence_length"};
      std::vector<Ort::Value> ref_in;
      ref_in.push_back(Ort::Value::CreateTensor<float>(mem, gqa_q.data(), gqa_q.size(), gq_s.data(), 3));
      ref_in.push_back(Ort::Value::CreateTensor<float>(mem, gqa_k.data(), gqa_k.size(), gkv_s.data(), 3));
      ref_in.push_back(Ort::Value::CreateTensor<float>(mem, gqa_v.data(), gqa_v.size(), gkv_s.data(), 3));
      ref_in.push_back(Ort::Value::CreateTensor<float>(mem, const_cast<float*>(k0.data()), k0.size(), p0_s.data(), 4));
      ref_in.push_back(Ort::Value::CreateTensor<float>(mem, const_cast<float*>(v0.data()), v0.size(), p0_s.data(), 4));
      ref_in.push_back(Ort::Value::CreateTensor<float>(mem, mla_q.data(), mla_q.size(), mq_s.data(), 3));
      ref_in.push_back(Ort::Value::CreateTensor<float>(mem, mla_k.data(), mla_k.size(), mk_s.data(), 3));
      ref_in.push_back(Ort::Value::CreateTensor<float>(mem, const_cast<float*>(kv1.data()), kv1.size(), p1_s.data(), 4));
      ref_in.push_back(Ort::Value::CreateTensor<int32_t>(mem, sl.data(), 1, s1.data(), 1));
      ref_in.push_back(Ort::Value::CreateTensor<int32_t>(mem, tot.data(), 1, s1.data(), 1));
      std::array<const char*, 4> ref_out_names{"output", "present.0.key", "present.0.value", "present.1"};
      return ref_sess.Run(Ort::RunOptions{nullptr}, ref_in_names.data(), ref_in.data(), ref_in.size(),
                          ref_out_names.data(), ref_out_names.size());
    };

    std::vector<float> ref_noop_y;
    if (reorder_first) {
      auto noop_outs = run_ref(ref_k0, ref_v0, ref_kv1);
      const size_t n_noop = noop_outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
      ref_noop_y.assign(noop_outs[0].GetTensorData<float>(), noop_outs[0].GetTensorData<float>() + n_noop);

      set_dynamic_option(ov_sess, "kvcache_reorder", "0,0;1,2");
      ref_k0 = apply_cache_reorder(ref_k0, 2, past_len, 8, {0, 0}, {1, 2});
      ref_v0 = apply_cache_reorder(ref_v0, 2, past_len, 8, {0, 0}, {1, 2});
      ref_kv1 = apply_cache_reorder(ref_kv1, 1, past_len, 12, {0, 0}, {1, 2});
    }

    auto ref_outs = run_ref(ref_k0, ref_v0, ref_kv1);

    std::array<const char*, 7> ov_in_names{
        "gqa_query", "gqa_key", "gqa_value", "mla_query", "mla_key", "seqlens_k", "total_sequence_length"};
    std::vector<Ort::Value> ov_in;
    ov_in.push_back(Ort::Value::CreateTensor<float>(mem, gqa_q.data(), gqa_q.size(), gq_s.data(), 3));
    ov_in.push_back(Ort::Value::CreateTensor<float>(mem, gqa_k.data(), gqa_k.size(), gkv_s.data(), 3));
    ov_in.push_back(Ort::Value::CreateTensor<float>(mem, gqa_v.data(), gqa_v.size(), gkv_s.data(), 3));
    ov_in.push_back(Ort::Value::CreateTensor<float>(mem, mla_q.data(), mla_q.size(), mq_s.data(), 3));
    ov_in.push_back(Ort::Value::CreateTensor<float>(mem, mla_k.data(), mla_k.size(), mk_s.data(), 3));
    ov_in.push_back(Ort::Value::CreateTensor<int32_t>(mem, sl.data(), 1, s1.data(), 1));
    ov_in.push_back(Ort::Value::CreateTensor<int32_t>(mem, tot.data(), 1, s1.data(), 1));
    const char* ov_out_name = "output";
    auto ov_outs = ov_sess.Run(Ort::RunOptions{nullptr}, ov_in_names.data(), ov_in.data(), ov_in.size(), &ov_out_name, 1);

    const auto ref_shape = ref_outs[0].GetTensorTypeAndShapeInfo().GetShape();
    const auto ov_shape = ov_outs[0].GetTensorTypeAndShapeInfo().GetShape();
    ASSERT_EQ(ov_shape, ref_shape);
    const size_t n = ref_outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    const size_t ov_n = ov_outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    ASSERT_EQ(ov_n, n);
    std::vector<float> ref_y(ref_outs[0].GetTensorData<float>(), ref_outs[0].GetTensorData<float>() + n);
    std::vector<float> ov_y(ov_outs[0].GetTensorData<float>(), ov_outs[0].GetTensorData<float>() + ov_n);
    if (reorder_first) {
      float control_diff = 0.0f;
      for (size_t i = 0; i < n; ++i) {
        control_diff = std::max(control_diff, std::abs(ref_y[i] - ref_noop_y[i]));
      }
      ASSERT_GT(control_diff, 1e-2f) << "Negative control: hybrid overwrite must visibly change decode output";
    }
    expect_near_vec(ov_y, ref_y, tol, reorder_first ? "hybrid post-overwrite decode" : "hybrid step");

    auto copy_vec = [](const Ort::Value& val) {
      const size_t cnt = val.GetTensorTypeAndShapeInfo().GetElementCount();
      return std::vector<float>(val.GetTensorData<float>(), val.GetTensorData<float>() + cnt);
    };
    ref_k0 = copy_vec(ref_outs[1]);
    ref_v0 = copy_vec(ref_outs[2]);
    ref_kv1 = copy_vec(ref_outs[3]);
    past_len = total;
  };

  run_hybrid_step(3, /*reorder_first=*/false);
  run_hybrid_step(1, /*reorder_first=*/is_gpu_device_target(device));
}

// Regression #9 + #10 + #11: Symbolic-batch stateful MLA model taking input_ids [B, S]
// runs B=2 first prefill, decode, subsequent multi-turn prefill, and kvcache_rewind(1) + decode.
TEST_P(ort_abi_mla, stateful_batched_input_ids_prefill_and_rewind) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  const std::string& device = GetParam();
  if (device == "NPU") {
    GTEST_SKIP() << "NPUW_LLM stateful compilation requires full LLM IO (logits)";
  }
  const float tol = (device == "CPU") ? 1e-4f : 5e-3f;

  constexpr int64_t kVocab = 16;
  constexpr int64_t kHeads = 2;
  constexpr int64_t kHeadSize = 12;
  constexpr int64_t kVHeadSize = 8;
  constexpr int64_t kZero = 0;
  constexpr float kScale = 0.25f;

  auto q_table = random_floats(static_cast<size_t>(kVocab * kHeads * kHeadSize), 901);
  auto k_table = random_floats(static_cast<size_t>(kVocab * kHeadSize), 902);
  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  Ort::Graph graph;
  std::vector<Ort::ValueInfo> inputs;
  inputs.push_back(make_tensor_vi("input_ids", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, {-1, -1}, {"batch", "seq"}));
  inputs.push_back(make_tensor_vi("past_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 1, -1, kHeadSize}, {"batch", "", "past_seq", ""}));
  inputs.push_back(make_tensor_vi("seqlens_k", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1}, {"batch"}));
  inputs.push_back(make_tensor_vi("total_sequence_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
  graph.SetInputs(inputs);

  std::vector<Ort::ValueInfo> outputs;
  outputs.push_back(make_tensor_vi("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, -1, kHeads * kVHeadSize}, {"batch", "seq", ""}));
  outputs.push_back(make_tensor_vi("present_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 1, -1, kHeadSize}, {"batch", "", "total_seq", ""}));
  graph.SetOutputs(outputs);

  const std::array<int64_t, 2> qt_shape{kVocab, kHeads * kHeadSize};
  const std::array<int64_t, 2> kt_shape{kVocab, kHeadSize};
  auto qt_val = Ort::Value::CreateTensor<float>(mem, q_table.data(), q_table.size(), qt_shape.data(), 2);
  auto kt_val = Ort::Value::CreateTensor<float>(mem, k_table.data(), k_table.size(), kt_shape.data(), 2);
  graph.AddInitializer("q_embed_table", qt_val, false);
  graph.AddInitializer("k_embed_table", kt_val, false);

  Ort::Node gather_q("Gather", "", "gather_q", {"q_embed_table", "input_ids"}, {"query"});
  Ort::Node gather_k("Gather", "", "gather_k", {"k_embed_table", "input_ids"}, {"key"});
  graph.AddNode(gather_q);
  graph.AddNode(gather_k);

  std::vector<Ort::OpAttr> attrs;
  attrs.emplace_back("num_heads", &kHeads, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("v_head_size", &kVHeadSize, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("v_offset", &kZero, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("scale", &kScale, 1, ORT_OP_ATTR_FLOAT);
  Ort::Node mla("MultiHeadLatentAttention", "com.microsoft", "mla_0",
                {"query", "key", "past_kv", "seqlens_k", "total_sequence_length"},
                {"output", "present_kv"}, attrs);
  graph.AddNode(mla);

  std::vector<Ort::Model::DomainOpsetPair> opsets{{"", 19}, {"com.microsoft", 1}};
  Ort::Model model(opsets);
  model.AddGraph(graph);

  session_options_t ref_opts(device_t("MLAS"));
  session_options_t ov_opts = make_ov_options(device, {{"enable_causallm", "1"}}, {}, /*record_assignment=*/true);
  Ort::Session ref_sess(env_, model, ref_opts);
  Ort::Session ov_sess(env_, model, ov_opts);
  assert_mla_assigned_to_ovep(ov_sess);

  auto run_ids_step = [&](Ort::Session& sess, int64_t batch, int64_t seq,
                          std::vector<int64_t>& ids, std::vector<int32_t>& sl, int32_t tot,
                          std::optional<std::vector<float>> past, int64_t past_len, bool fetch_present) {
    const std::array<int64_t, 2> ids_s{batch, seq};
    const std::array<int64_t, 4> past_s{batch, 1, past_len, kHeadSize};
    const std::array<int64_t, 1> sl_s{batch};
    const std::array<int64_t, 1> tot_s{1};
    std::vector<const char*> in_names{"input_ids", "seqlens_k", "total_sequence_length"};
    std::vector<Ort::Value> in_vals;
    in_vals.push_back(Ort::Value::CreateTensor<int64_t>(mem, ids.data(), ids.size(), ids_s.data(), 2));
    in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, sl.data(), sl.size(), sl_s.data(), 1));
    in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, &tot, 1, tot_s.data(), 1));
    if (past.has_value()) {
      in_names.push_back("past_kv");
      in_vals.push_back(Ort::Value::CreateTensor<float>(mem, past->data(), past->size(), past_s.data(), 4));
    }
    std::vector<const char*> out_names{"output"};
    if (fetch_present) out_names.push_back("present_kv");
    auto outs = sess.Run(Ort::RunOptions{nullptr}, in_names.data(), in_vals.data(), in_vals.size(),
                         out_names.data(), out_names.size());
    MlaStepOut res;
    res.output_shape = outs[0].GetTensorTypeAndShapeInfo().GetShape();
    const size_t n0 = outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    res.output.assign(outs[0].GetTensorData<float>(), outs[0].GetTensorData<float>() + n0);
    if (fetch_present) {
      res.present_shape = outs[1].GetTensorTypeAndShapeInfo().GetShape();
      const size_t n1 = outs[1].GetTensorTypeAndShapeInfo().GetElementCount();
      res.present.assign(outs[1].GetTensorData<float>(), outs[1].GetTensorData<float>() + n1);
    }
    return res;
  };

  // Step 0: B=2, S=3 first prefill (must not throw in full-chat-history caching on GPU!).
  std::vector<int64_t> ids0{1, 2, 3, 4, 5, 6};
  std::vector<int32_t> sl0{2, 2};
  const auto ref0 = run_ids_step(ref_sess, 2, 3, ids0, sl0, 3, std::vector<float>{}, 0, true);
  const auto ov0 = run_ids_step(ov_sess, 2, 3, ids0, sl0, 3, std::nullopt, 0, false);
  expect_near_vec(ov0.output, ref0.output, tol, "B=2 input_ids first prefill");

  // Step 1: B=2, S=1 decode
  std::vector<int64_t> ids1{7, 8};
  std::vector<int32_t> sl1{3, 3};
  const auto ref1 = run_ids_step(ref_sess, 2, 1, ids1, sl1, 4, ref0.present, 3, true);
  const auto ov1 = run_ids_step(ov_sess, 2, 1, ids1, sl1, 4, std::nullopt, 0, false);
  expect_near_vec(ov1.output, ref1.output, tol, "B=2 input_ids decode");

  // Step 2: kvcache_rewind(1) + B=2, S=1 decode
  set_dynamic_option(ov_sess, "kvcache_rewind", "1");
  std::vector<int64_t> ids_rw{9, 10};
  std::vector<int32_t> sl_rw{1, 1};
  if (device == "CPU") {
    std::vector<float> trimmed(2 * kHeadSize);
    std::copy_n(ref1.present.data(), kHeadSize, trimmed.data());
    std::copy_n(ref1.present.data() + 4 * kHeadSize, kHeadSize, trimmed.data() + kHeadSize);
    const auto ref_rw = run_ids_step(ref_sess, 2, 1, ids_rw, sl_rw, 2, trimmed, 1, true);
    const auto ov_rw = run_ids_step(ov_sess, 2, 1, ids_rw, sl_rw, 2, std::nullopt, 0, false);
    expect_near_vec(ov_rw.output, ref_rw.output, tol, "B=2 input_ids post-rewind(1) decode");
  }
}

INSTANTIATE_TEST_SUITE_P(
    ort_abi_mla,
    ort_abi_mla,
    ortAbiSingleDeviceTestFixture::all_devices(),
    [](const testing::TestParamInfo<ort_abi_mla::ParamType>& info) { return info.param; });

struct ort_abi_mla_validation : public ortAbiTestFixture {};

TEST_F(ort_abi_mla_validation, stateful_rejects_mismatched_key_value_roles) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  MlaSpec spec;
  spec.fixed_batch = 1;
  spec.past_name = "past_key_0";
  spec.present_name = "present_value_0";
  auto model = build_mla_model(spec);
  session_options_t ov_opts = make_ov_options("CPU", {{"enable_causallm", "1"}});
  EXPECT_THROW({ Ort::Session sess(env_, model, ov_opts); }, Ort::Exception);
}

// Ensures an unrelated rank-4 past_* tensor (e.g. past_attention_mask) is NOT misclassified
// as an MLA latent cache, while the real MLA input2/output1 cache still becomes stateful.
TEST_F(ort_abi_mla_validation, stateful_ignores_unrelated_rank4_past_input_and_supports_batch2) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  // 1) MLA with an extra rank-4 past_attention_mask input added to output (after reshape/reduce).
  {
    constexpr int64_t kHeads = 2;
    constexpr int64_t kHeadSize = 12;
    constexpr int64_t kVHeadSize = 8;
    constexpr int64_t kZero = 0;
    constexpr float kScale = 0.25f;

    Ort::Graph graph;
    std::vector<Ort::ValueInfo> inputs;
    inputs.push_back(make_tensor_vi("query", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kHeads * kHeadSize}, {"", "seq", ""}));
    inputs.push_back(make_tensor_vi("key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kHeadSize}, {"", "seq", ""}));
    inputs.push_back(make_tensor_vi("past_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, -1, kHeadSize}, {"", "", "past_seq", ""}));
    inputs.push_back(make_tensor_vi("past_attention_mask", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, 1, 1}));
    inputs.push_back(make_tensor_vi("seqlens_k", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
    inputs.push_back(make_tensor_vi("total_sequence_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
    graph.SetInputs(inputs);

    std::vector<Ort::ValueInfo> outputs;
    outputs.push_back(make_tensor_vi("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kHeads * kVHeadSize}, {"", "seq", ""}));
    outputs.push_back(make_tensor_vi("present_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, -1, kHeadSize}, {"", "", "total_seq", ""}));
    graph.SetOutputs(outputs);

    std::vector<Ort::OpAttr> attrs;
    attrs.emplace_back("num_heads", &kHeads, 1, ORT_OP_ATTR_INT);
    attrs.emplace_back("v_head_size", &kVHeadSize, 1, ORT_OP_ATTR_INT);
    attrs.emplace_back("v_offset", &kZero, 1, ORT_OP_ATTR_INT);
    attrs.emplace_back("scale", &kScale, 1, ORT_OP_ATTR_FLOAT);
    Ort::Node mla("MultiHeadLatentAttention", "com.microsoft", "mla_0",
                  {"query", "key", "past_kv", "seqlens_k", "total_sequence_length"},
                  {"mla_out", "present_kv"}, attrs);
    graph.AddNode(mla);

    Ort::Node sq("Squeeze", "", "sq_mask", {"past_attention_mask"}, {"mask_scalar"});
    graph.AddNode(sq);
    Ort::Node add("Add", "", "add_mask", {"mla_out", "mask_scalar"}, {"output"});
    graph.AddNode(add);

    std::vector<Ort::Model::DomainOpsetPair> opsets{{"", 19}, {"com.microsoft", 1}};
    Ort::Model model(opsets);
    model.AddGraph(graph);

    session_options_t ov_opts = make_ov_options("CPU", {{"enable_causallm", "1"}});
    Ort::Session ov_sess(env_, model, ov_opts);

    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto q = random_floats(static_cast<size_t>(2 * kHeads * kHeadSize), 801);
    auto k = random_floats(static_cast<size_t>(2 * kHeadSize), 802);
    std::array<float, 1> mask_val{0.5f};
    std::array<int32_t, 1> sl{1};
    std::array<int32_t, 1> tot{2};
    const std::array<int64_t, 3> qs{1, 2, kHeads * kHeadSize};
    const std::array<int64_t, 3> ks{1, 2, kHeadSize};
    const std::array<int64_t, 4> ms{1, 1, 1, 1};
    const std::array<int64_t, 1> s1{1};
    std::array<const char*, 5> in_names{"query", "key", "past_attention_mask", "seqlens_k", "total_sequence_length"};
    std::vector<Ort::Value> in_vals;
    in_vals.push_back(Ort::Value::CreateTensor<float>(mem, q.data(), q.size(), qs.data(), 3));
    in_vals.push_back(Ort::Value::CreateTensor<float>(mem, k.data(), k.size(), ks.data(), 3));
    in_vals.push_back(Ort::Value::CreateTensor<float>(mem, mask_val.data(), 1, ms.data(), 4));
    in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, sl.data(), 1, s1.data(), 1));
    in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, tot.data(), 1, s1.data(), 1));
    const char* out_name = "output";
    auto outs = ov_sess.Run(Ort::RunOptions{nullptr}, in_names.data(), in_vals.data(), in_vals.size(), &out_name, 1);
    ASSERT_EQ(outs[0].GetTensorTypeAndShapeInfo().GetElementCount(), static_cast<size_t>(2 * kHeads * kVHeadSize));
  }

  // 2) Batched (B=2) stateful MLA prefill + decode matches ORT CPU reference.
  {
    MlaSpec spec;
    spec.past_name = "past_key_values.0";
    spec.present_name = "present.0";
    auto model = build_mla_model(spec);

    session_options_t ref_opts(device_t("MLAS"));
    session_options_t ov_opts = make_ov_options("CPU", {{"enable_causallm", "1"}});
    Ort::Session ref_sess(env_, model, ref_opts);
    Ort::Session ov_sess(env_, model, ov_opts);

    const auto q0 = random_floats(static_cast<size_t>(2 * 3 * spec.num_heads * spec.head_size), 810);
    const auto k0 = random_floats(static_cast<size_t>(2 * 3 * spec.head_size), 811);
    const auto ref0 = run_mla_f32(ref_sess, spec, 2, 3, q0, k0, {1, 2}, 3, std::vector<float>{}, 0);
    const auto ov0 = run_mla_f32(ov_sess, spec, 2, 3, q0, k0, {1, 2}, 3, std::nullopt, 0, false);
    expect_near_vec(ov0.output, ref0.output, 1e-4f, "B=2 stateful prefill");

    const auto q1 = random_floats(static_cast<size_t>(2 * 1 * spec.num_heads * spec.head_size), 812);
    const auto k1 = random_floats(static_cast<size_t>(2 * 1 * spec.head_size), 813);
    const auto ref1 = run_mla_f32(ref_sess, spec, 2, 1, q1, k1, {2, 3}, 4, ref0.present, 3);
    const auto ov1 = run_mla_f32(ov_sess, spec, 2, 1, q1, k1, {2, 3}, 4, std::nullopt, 0, false);
    expect_near_vec(ov1.output, ref1.output, 1e-4f, "B=2 stateful decode");
  }

  // 3) Batched (B=2) stateful MLA where seqlens_k has leading unit axis [1, B] and appears FIRST
  //    in graph inputs before query: batch size must derive from query (B=2), not seqlens_k axis 0 (1).
  {
    constexpr int64_t kHeads = 4;
    constexpr int64_t kHeadSize = 12;
    constexpr int64_t kVHeadSize = 8;
    constexpr int64_t kZero = 0;
    constexpr float kScale = 0.25f;

    Ort::Graph graph;
    std::vector<Ort::ValueInfo> inputs;
    // Deliberately put seqlens_k [1, batch] before query [batch, seq, H*D].
    inputs.push_back(make_tensor_vi("seqlens_k", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1, -1}, {"", "batch"}));
    inputs.push_back(make_tensor_vi("total_sequence_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
    inputs.push_back(make_tensor_vi("query", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, -1, kHeads * kHeadSize}, {"batch", "seq", ""}));
    inputs.push_back(make_tensor_vi("key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, -1, kHeadSize}, {"batch", "seq", ""}));
    inputs.push_back(make_tensor_vi("past_key_values.0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 1, -1, kHeadSize}, {"batch", "", "past_seq", ""}));
    graph.SetInputs(inputs);

    std::vector<Ort::ValueInfo> outputs;
    outputs.push_back(make_tensor_vi("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, -1, kHeads * kVHeadSize}, {"batch", "seq", ""}));
    outputs.push_back(make_tensor_vi("present.0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 1, -1, kHeadSize}, {"batch", "", "total_seq", ""}));
    graph.SetOutputs(outputs);

    std::vector<Ort::OpAttr> attrs;
    attrs.emplace_back("num_heads", &kHeads, 1, ORT_OP_ATTR_INT);
    attrs.emplace_back("v_head_size", &kVHeadSize, 1, ORT_OP_ATTR_INT);
    attrs.emplace_back("v_offset", &kZero, 1, ORT_OP_ATTR_INT);
    attrs.emplace_back("scale", &kScale, 1, ORT_OP_ATTR_FLOAT);
    Ort::Node mla("MultiHeadLatentAttention", "com.microsoft", "mla_0",
                  {"query", "key", "past_key_values.0", "seqlens_k", "total_sequence_length"},
                  {"output", "present.0"}, attrs);
    graph.AddNode(mla);

    std::vector<Ort::Model::DomainOpsetPair> opsets{{"", 19}, {"com.microsoft", 1}};
    Ort::Model model(opsets);
    model.AddGraph(graph);

    session_options_t ref_opts(device_t("MLAS"));
    session_options_t ov_opts = make_ov_options("CPU", {{"enable_causallm", "1"}});
    Ort::Session ref_sess(env_, model, ref_opts);
    Ort::Session ov_sess(env_, model, ov_opts);

    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto run_unit_sl_step = [&](Ort::Session& sess, int64_t seq, std::vector<float>& q, std::vector<float>& k,
                                std::array<int32_t, 2>& sl, int32_t tot,
                                std::optional<std::vector<float>> past, int64_t past_len, bool fetch_present) {
      const std::array<int64_t, 2> sl_shape{1, 2};
      const std::array<int64_t, 1> tot_shape{1};
      const std::array<int64_t, 3> q_shape{2, seq, kHeads * kHeadSize};
      const std::array<int64_t, 3> k_shape{2, seq, kHeadSize};
      const std::array<int64_t, 4> p_shape{2, 1, past_len, kHeadSize};
      std::vector<const char*> in_names{"seqlens_k", "total_sequence_length", "query", "key"};
      std::vector<Ort::Value> in_vals;
      in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, sl.data(), sl.size(), sl_shape.data(), 2));
      in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, &tot, 1, tot_shape.data(), 1));
      in_vals.push_back(Ort::Value::CreateTensor<float>(mem, q.data(), q.size(), q_shape.data(), 3));
      in_vals.push_back(Ort::Value::CreateTensor<float>(mem, k.data(), k.size(), k_shape.data(), 3));
      if (past.has_value()) {
        in_names.push_back("past_key_values.0");
        in_vals.push_back(Ort::Value::CreateTensor<float>(mem, past->data(), past->size(), p_shape.data(), 4));
      }
      std::vector<const char*> out_names{"output"};
      if (fetch_present) out_names.push_back("present.0");
      auto outs = sess.Run(Ort::RunOptions{nullptr}, in_names.data(), in_vals.data(), in_vals.size(),
                           out_names.data(), out_names.size());
      MlaStepOut res;
      const size_t n0 = outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
      res.output.assign(outs[0].GetTensorData<float>(), outs[0].GetTensorData<float>() + n0);
      if (fetch_present) {
        const size_t n1 = outs[1].GetTensorTypeAndShapeInfo().GetElementCount();
        res.present.assign(outs[1].GetTensorData<float>(), outs[1].GetTensorData<float>() + n1);
      }
      return res;
    };

    auto q0 = random_floats(static_cast<size_t>(2 * 3 * kHeads * kHeadSize), 820);
    auto k0 = random_floats(static_cast<size_t>(2 * 3 * kHeadSize), 821);
    std::array<int32_t, 2> sl0{1, 2};
    const auto ref0 = run_unit_sl_step(ref_sess, 3, q0, k0, sl0, 3, std::vector<float>{}, 0, true);
    const auto ov0 = run_unit_sl_step(ov_sess, 3, q0, k0, sl0, 3, std::nullopt, 0, false);
    expect_near_vec(ov0.output, ref0.output, 1e-4f, "B=2 [1,B] seqlens_k first prefill");

    auto q1 = random_floats(static_cast<size_t>(2 * 1 * kHeads * kHeadSize), 822);
    auto k1 = random_floats(static_cast<size_t>(2 * 1 * kHeadSize), 823);
    std::array<int32_t, 2> sl1{2, 3};
    const auto ref1 = run_unit_sl_step(ref_sess, 1, q1, k1, sl1, 4, ref0.present, 3, true);
    const auto ov1 = run_unit_sl_step(ov_sess, 1, q1, k1, sl1, 4, std::nullopt, 0, false);
    expect_near_vec(ov1.output, ref1.output, 1e-4f, "B=2 [1,B] seqlens_k first decode");
  }
}

// Regression #2 + #8: Legal asymmetric MLA names (past_key_0 -> present_0) succeed, and an
// FP32 diagnostic Result tap on MLA output 1 does not shadow the FP16 present_kv feedback Result.
TEST_F(ort_abi_mla_validation, stateful_asymmetric_names_and_fp16_debug_tap) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  // 1) Asymmetric legal names: past_key_0 (kKey) -> present_0 (kShared).
  {
    MlaSpec spec;
    spec.fixed_batch = 1;
    spec.past_name = "past_key_0";
    spec.present_name = "present_0";
    auto model = build_mla_model(spec);
    session_options_t ref_opts(device_t("MLAS"));
    session_options_t ov_opts = make_ov_options("CPU", {{"enable_causallm", "1"}});
    Ort::Session ref_sess(env_, model, ref_opts);
    Ort::Session ov_sess(env_, model, ov_opts);

    const auto q = random_floats(static_cast<size_t>(2 * spec.num_heads * spec.head_size), 830);
    const auto k = random_floats(static_cast<size_t>(2 * spec.head_size), 831);
    const auto ref = run_mla_f32(ref_sess, spec, 1, 2, q, k, {1}, 2, std::vector<float>{}, 0);
    const auto ov = run_mla_f32(ov_sess, spec, 1, 2, q, k, {1}, 2, std::nullopt, 0, false);
    expect_near_vec(ov.output, ref.output, 1e-4f, "asymmetric past_key_0 -> present_0");
  }

  // 2) FP16 past_kv/present_kv + FP32 debug_rows diagnostic Result on MLA output 1 (#8).
  {
    constexpr int64_t kHeads = 2;
    constexpr int64_t kHeadSize = 12;
    constexpr int64_t kVHeadSize = 8;
    constexpr int64_t kZero = 0;
    constexpr float kScale = 0.25f;
    constexpr int64_t kFloatType = static_cast<int64_t>(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    constexpr int64_t kFloat16Type = static_cast<int64_t>(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);

    Ort::Graph graph;
    std::vector<Ort::ValueInfo> inputs;
    inputs.push_back(make_tensor_vi("query", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kHeads * kHeadSize}, {"", "seq", ""}));
    inputs.push_back(make_tensor_vi("key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kHeadSize}, {"", "seq", ""}));
    inputs.push_back(make_tensor_vi("past_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {1, 1, -1, kHeadSize}, {"", "", "past_seq", ""}));
    inputs.push_back(make_tensor_vi("seqlens_k", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
    inputs.push_back(make_tensor_vi("total_sequence_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
    graph.SetInputs(inputs);

    std::vector<Ort::ValueInfo> outputs;
    outputs.push_back(make_tensor_vi("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kHeads * kVHeadSize}, {"", "seq", ""}));
    outputs.push_back(make_tensor_vi("debug_rows", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, -1, kHeadSize}, {"", "", "total_seq", ""}));
    outputs.push_back(make_tensor_vi("present_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, {1, 1, -1, kHeadSize}, {"", "", "total_seq", ""}));
    graph.SetOutputs(outputs);

    std::vector<Ort::OpAttr> cast_to_f32;
    cast_to_f32.emplace_back("to", &kFloatType, 1, ORT_OP_ATTR_INT);
    Ort::Node c_in("Cast", "", "cast_past", {"past_kv"}, {"past_kv_f32"}, cast_to_f32);
    graph.AddNode(c_in);

    std::vector<Ort::OpAttr> attrs;
    attrs.emplace_back("num_heads", &kHeads, 1, ORT_OP_ATTR_INT);
    attrs.emplace_back("v_head_size", &kVHeadSize, 1, ORT_OP_ATTR_INT);
    attrs.emplace_back("v_offset", &kZero, 1, ORT_OP_ATTR_INT);
    attrs.emplace_back("scale", &kScale, 1, ORT_OP_ATTR_FLOAT);
    Ort::Node mla("MultiHeadLatentAttention", "com.microsoft", "mla_0",
                  {"query", "key", "past_kv_f32", "seqlens_k", "total_sequence_length"},
                  {"output", "debug_rows"}, attrs);
    graph.AddNode(mla);

    std::vector<Ort::OpAttr> cast_to_f16;
    cast_to_f16.emplace_back("to", &kFloat16Type, 1, ORT_OP_ATTR_INT);
    Ort::Node c_out("Cast", "", "cast_present", {"debug_rows"}, {"present_kv"}, cast_to_f16);
    graph.AddNode(c_out);

    std::vector<Ort::Model::DomainOpsetPair> opsets{{"", 19}, {"com.microsoft", 1}};
    Ort::Model model(opsets);
    model.AddGraph(graph);

    session_options_t ov_opts = make_ov_options("CPU", {{"enable_causallm", "1"}});
    Ort::Session ov_sess(env_, model, ov_opts);

    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto q = random_floats(static_cast<size_t>(2 * kHeads * kHeadSize), 832);
    auto k = random_floats(static_cast<size_t>(2 * kHeadSize), 833);
    std::array<int32_t, 1> sl{1};
    std::array<int32_t, 1> tot{2};
    const std::array<int64_t, 3> qs{1, 2, kHeads * kHeadSize};
    const std::array<int64_t, 3> ks{1, 2, kHeadSize};
    const std::array<int64_t, 1> s1{1};
    std::array<const char*, 4> in_names{"query", "key", "seqlens_k", "total_sequence_length"};
    std::vector<Ort::Value> in_vals;
    in_vals.push_back(Ort::Value::CreateTensor<float>(mem, q.data(), q.size(), qs.data(), 3));
    in_vals.push_back(Ort::Value::CreateTensor<float>(mem, k.data(), k.size(), ks.data(), 3));
    in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, sl.data(), 1, s1.data(), 1));
    in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, tot.data(), 1, s1.data(), 1));
    std::array<const char*, 2> out_names{"output", "debug_rows"};
    auto outs = ov_sess.Run(Ort::RunOptions{nullptr}, in_names.data(), in_vals.data(), in_vals.size(),
                            out_names.data(), out_names.size());
    ASSERT_EQ(outs[0].GetTensorTypeAndShapeInfo().GetElementCount(), static_cast<size_t>(2 * kHeads * kVHeadSize));
    ASSERT_EQ(outs[1].GetTensorTypeAndShapeInfo().GetShape(), (std::vector<int64_t>{1, 1, 2, kHeadSize}));
  }
}

// Regression #4: Non-cache numbered MLA input 'key.0' and unrelated 'past_attention_mask.0'
// must not be misclassified as KV cache inputs.
TEST_F(ort_abi_mla_validation, stateful_excludes_numbered_non_cache_mla_inputs) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  constexpr int64_t kHeads = 2;
  constexpr int64_t kHeadSize = 12;
  constexpr int64_t kVHeadSize = 8;
  constexpr int64_t kZero = 0;
  constexpr float kScale = 0.25f;

  Ort::Graph graph;
  std::vector<Ort::ValueInfo> inputs;
  inputs.push_back(make_tensor_vi("query", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kHeads * kHeadSize}, {"", "seq", ""}));
  inputs.push_back(make_tensor_vi("key.0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kHeadSize}, {"", "seq", ""}));
  inputs.push_back(make_tensor_vi("past_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, -1, kHeadSize}, {"", "", "past_seq", ""}));
  inputs.push_back(make_tensor_vi("past_attention_mask.0", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, 1, 1}));
  inputs.push_back(make_tensor_vi("seqlens_k", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
  inputs.push_back(make_tensor_vi("total_sequence_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
  graph.SetInputs(inputs);

  std::vector<Ort::ValueInfo> outputs;
  outputs.push_back(make_tensor_vi("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, -1, kHeads * kVHeadSize}, {"", "seq", ""}));
  outputs.push_back(make_tensor_vi("present_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, -1, kHeadSize}, {"", "", "total_seq", ""}));
  graph.SetOutputs(outputs);

  std::vector<Ort::OpAttr> attrs;
  attrs.emplace_back("num_heads", &kHeads, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("v_head_size", &kVHeadSize, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("v_offset", &kZero, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("scale", &kScale, 1, ORT_OP_ATTR_FLOAT);
  Ort::Node mla("MultiHeadLatentAttention", "com.microsoft", "mla_0",
                {"query", "key.0", "past_kv", "seqlens_k", "total_sequence_length"},
                {"mla_out", "present_kv"}, attrs);
  graph.AddNode(mla);
  Ort::Node sq("Squeeze", "", "sq_mask", {"past_attention_mask.0"}, {"mask_scalar"});
  graph.AddNode(sq);
  Ort::Node add("Add", "", "add_mask", {"mla_out", "mask_scalar"}, {"output"});
  graph.AddNode(add);

  std::vector<Ort::Model::DomainOpsetPair> opsets{{"", 19}, {"com.microsoft", 1}};
  Ort::Model model(opsets);
  model.AddGraph(graph);

  session_options_t ov_opts = make_ov_options("CPU", {{"enable_causallm", "1"}});
  Ort::Session ov_sess(env_, model, ov_opts);

  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto q = random_floats(static_cast<size_t>(2 * kHeads * kHeadSize), 840);
  auto k = random_floats(static_cast<size_t>(2 * kHeadSize), 841);
  std::array<float, 1> mask_val{0.25f};
  std::array<int32_t, 1> sl{1};
  std::array<int32_t, 1> tot{2};
  const std::array<int64_t, 3> qs{1, 2, kHeads * kHeadSize};
  const std::array<int64_t, 3> ks{1, 2, kHeadSize};
  const std::array<int64_t, 4> ms{1, 1, 1, 1};
  const std::array<int64_t, 1> s1{1};
  std::array<const char*, 5> in_names{"query", "key.0", "past_attention_mask.0", "seqlens_k", "total_sequence_length"};
  std::vector<Ort::Value> in_vals;
  in_vals.push_back(Ort::Value::CreateTensor<float>(mem, q.data(), q.size(), qs.data(), 3));
  in_vals.push_back(Ort::Value::CreateTensor<float>(mem, k.data(), k.size(), ks.data(), 3));
  in_vals.push_back(Ort::Value::CreateTensor<float>(mem, mask_val.data(), 1, ms.data(), 4));
  in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, sl.data(), 1, s1.data(), 1));
  in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, tot.data(), 1, s1.data(), 1));
  const char* out_name = "output";
  auto outs = ov_sess.Run(Ort::RunOptions{nullptr}, in_names.data(), in_vals.data(), in_vals.size(), &out_name, 1);
  ASSERT_EQ(outs[0].GetTensorTypeAndShapeInfo().GetElementCount(), static_cast<size_t>(2 * kHeads * kVHeadSize));
}

// Regression #3 + #6: Broadened FindBatchInput (Relu(q_proj) -> query, Abs(lengths) -> seqlens_k,
// direct k_in -> key) and Native EPContext round-trip preserving batch_input_name_ across import.
TEST_F(ort_abi_mla_validation, stateful_broadened_batch_discovery_and_epctx_roundtrip) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  constexpr int64_t kHeads = 2;
  constexpr int64_t kHeadSize = 12;
  constexpr int64_t kVHeadSize = 8;
  constexpr int64_t kZero = 0;
  constexpr float kScale = 0.25f;

  Ort::Graph graph;
  std::vector<Ort::ValueInfo> inputs;
  inputs.push_back(make_tensor_vi("q_proj", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, -1, kHeads * kHeadSize}, {"batch", "seq", ""}));
  inputs.push_back(make_tensor_vi("k_in", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, -1, kHeadSize}, {"batch", "seq", ""}));
  inputs.push_back(make_tensor_vi("past_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 1, -1, kHeadSize}, {"batch", "", "past_seq", ""}));
  inputs.push_back(make_tensor_vi("lengths", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1}, {"batch"}));
  inputs.push_back(make_tensor_vi("total_sequence_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
  graph.SetInputs(inputs);

  std::vector<Ort::ValueInfo> outputs;
  outputs.push_back(make_tensor_vi("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, -1, kHeads * kVHeadSize}, {"batch", "seq", ""}));
  outputs.push_back(make_tensor_vi("present_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 1, -1, kHeadSize}, {"batch", "", "total_seq", ""}));
  graph.SetOutputs(outputs);

  Ort::Node q_relu("Relu", "", "q_relu", {"q_proj"}, {"query_act"});
  Ort::Node len_abs("Abs", "", "len_abs", {"lengths"}, {"seqlens_act"});
  graph.AddNode(q_relu);
  graph.AddNode(len_abs);

  std::vector<Ort::OpAttr> attrs;
  attrs.emplace_back("num_heads", &kHeads, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("v_head_size", &kVHeadSize, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("v_offset", &kZero, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("scale", &kScale, 1, ORT_OP_ATTR_FLOAT);
  Ort::Node mla("MultiHeadLatentAttention", "com.microsoft", "mla_0",
                {"query_act", "k_in", "past_kv", "seqlens_act", "total_sequence_length"},
                {"output", "present_kv"}, attrs);
  graph.AddNode(mla);

  std::vector<Ort::Model::DomainOpsetPair> opsets{{"", 19}, {"com.microsoft", 1}};
  Ort::Model model(opsets);
  model.AddGraph(graph);

  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  auto run_renamed = [&](Ort::Session& sess, int64_t batch, int64_t seq,
                         std::vector<float>& q, std::vector<float>& k,
                         std::vector<int32_t>& len, int32_t tot,
                         std::optional<std::vector<float>> past, int64_t past_len, bool fetch_present) {
    const std::array<int64_t, 3> qs{batch, seq, kHeads * kHeadSize};
    const std::array<int64_t, 3> ks{batch, seq, kHeadSize};
    const std::array<int64_t, 4> ps{batch, 1, past_len, kHeadSize};
    const std::array<int64_t, 1> ls{batch};
    const std::array<int64_t, 1> ts{1};
    std::vector<const char*> in_names{"q_proj", "k_in", "lengths", "total_sequence_length"};
    std::vector<Ort::Value> in_vals;
    in_vals.push_back(Ort::Value::CreateTensor<float>(mem, q.data(), q.size(), qs.data(), 3));
    in_vals.push_back(Ort::Value::CreateTensor<float>(mem, k.data(), k.size(), ks.data(), 3));
    in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, len.data(), len.size(), ls.data(), 1));
    in_vals.push_back(Ort::Value::CreateTensor<int32_t>(mem, &tot, 1, ts.data(), 1));
    if (past.has_value()) {
      in_names.push_back("past_kv");
      in_vals.push_back(Ort::Value::CreateTensor<float>(mem, past->data(), past->size(), ps.data(), 4));
    }
    std::vector<const char*> out_names{"output"};
    if (fetch_present) out_names.push_back("present_kv");
    auto outs = sess.Run(Ort::RunOptions{nullptr}, in_names.data(), in_vals.data(), in_vals.size(),
                         out_names.data(), out_names.size());
    MlaStepOut res;
    const size_t n0 = outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    res.output.assign(outs[0].GetTensorData<float>(), outs[0].GetTensorData<float>() + n0);
    if (fetch_present) {
      const size_t n1 = outs[1].GetTensorTypeAndShapeInfo().GetElementCount();
      res.present.assign(outs[1].GetTensorData<float>(), outs[1].GetTensorData<float>() + n1);
    }
    return res;
  };

  session_options_t ref_opts(device_t("MLAS"));
  Ort::Session ref_sess(env_, model, ref_opts);

  auto q0 = random_floats(static_cast<size_t>(2 * 3 * kHeads * kHeadSize), 850);
  auto k0 = random_floats(static_cast<size_t>(2 * 3 * kHeadSize), 851);
  std::vector<int32_t> sl0{1, 2};
  const auto ref0 = run_renamed(ref_sess, 2, 3, q0, k0, sl0, 3, std::vector<float>{}, 0, true);

  auto q1 = random_floats(static_cast<size_t>(2 * 1 * kHeads * kHeadSize), 852);
  auto k1 = random_floats(static_cast<size_t>(2 * 1 * kHeadSize), 853);
  std::vector<int32_t> sl1{2, 3};
  const auto ref1 = run_renamed(ref_sess, 2, 1, q1, k1, sl1, 4, ref0.present, 3, true);

  // 1) Export Native EPContext (embed_mode=1) and verify fresh session + imported session both match.
  const fs::path epctx_path = temp_dir_ / "mla_renamed_batch_ctx.onnx";
  {
    session_options_t gen_opts(
        device_t("CPU"),
        {{kOrtSessionOptionEpContextEnable, "1"},
         {kOrtSessionOptionEpContextFilePath, path_to_utf8(epctx_path)},
         {kOrtSessionOptionEpContextEmbedMode, "1"}},
        {{"enable_causallm", "1"}},
        {{"INFERENCE_PRECISION_HINT", "f32"}});
    Ort::Session gen_sess(env_, model, gen_opts);
    ASSERT_TRUE(fs::exists(epctx_path));

    const auto ov0 = run_renamed(gen_sess, 2, 3, q0, k0, sl0, 3, std::nullopt, 0, false);
    expect_near_vec(ov0.output, ref0.output, 1e-4f, "fresh renamed-inputs B=2 prefill");
    const auto ov1 = run_renamed(gen_sess, 2, 1, q1, k1, sl1, 4, std::nullopt, 0, false);
    expect_near_vec(ov1.output, ref1.output, 1e-4f, "fresh renamed-inputs B=2 decode");
  }

  // 2) Reload Native EPContext in a brand-new session — batch_input_name_ must survive import!
  {
    session_options_t reload_opts = make_ov_options("CPU", {{"enable_causallm", "1"}});
    Ort::Session reload_sess(env_, epctx_path.c_str(), reload_opts);

    const auto imp0 = run_renamed(reload_sess, 2, 3, q0, k0, sl0, 3, std::nullopt, 0, false);
    expect_near_vec(imp0.output, ref0.output, 1e-4f, "imported EPContext renamed-inputs B=2 prefill");
    const auto imp1 = run_renamed(reload_sess, 2, 1, q1, k1, sl1, 4, std::nullopt, 0, false);
    expect_near_vec(imp1.output, ref1.output, 1e-4f, "imported EPContext renamed-inputs B=2 decode");
  }
}

// Regression #6: When dynamic beam_idx has no identifiable batch-bearing input, session creation
// must fail fast (ORT_INVALID_GRAPH) rather than succeeding and crashing on the first Run().
TEST_F(ort_abi_mla_validation, stateful_fails_fast_when_dynamic_batch_unresolvable) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  constexpr int64_t kHeads = 2;
  constexpr int64_t kHeadSize = 12;
  constexpr int64_t kVHeadSize = 8;
  constexpr int64_t kZero = 0;
  constexpr float kScale = 0.25f;

  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<int64_t> q_shape_val{-1, 2, kHeads * kHeadSize};
  std::vector<int64_t> k_shape_val{-1, 2, kHeadSize};
  const std::array<int64_t, 1> s3{3};

  Ort::Graph graph;
  std::vector<Ort::ValueInfo> inputs;
  // Flat 1D inputs reshaped into 3D/1D — none of them has rank >= 2 or direct seqlens_k link
  // (using a 1D non-length input fed through Reshape into query/key and a non-constant Add for seqlens).
  inputs.push_back(make_tensor_vi("flat_q", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1}, {"nq"}));
  inputs.push_back(make_tensor_vi("flat_k", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1}, {"nk"}));
  inputs.push_back(make_tensor_vi("past_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 1, -1, kHeadSize}, {"batch", "", "past_seq", ""}));
  inputs.push_back(make_tensor_vi("sl_a", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1}, {"batch"}));
  inputs.push_back(make_tensor_vi("sl_b", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {-1}, {"batch"}));
  inputs.push_back(make_tensor_vi("total_sequence_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
  graph.SetInputs(inputs);

  std::vector<Ort::ValueInfo> outputs;
  outputs.push_back(make_tensor_vi("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 2, kHeads * kVHeadSize}, {"batch", "", ""}));
  outputs.push_back(make_tensor_vi("present_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {-1, 1, -1, kHeadSize}, {"batch", "", "total_seq", ""}));
  graph.SetOutputs(outputs);

  auto qs_init = Ort::Value::CreateTensor<int64_t>(mem, q_shape_val.data(), q_shape_val.size(), s3.data(), 1);
  auto ks_init = Ort::Value::CreateTensor<int64_t>(mem, k_shape_val.data(), k_shape_val.size(), s3.data(), 1);
  graph.AddInitializer("q_shape_const", qs_init, false);
  graph.AddInitializer("k_shape_const", ks_init, false);

  Ort::Node rq("Reshape", "", "rq", {"flat_q", "q_shape_const"}, {"q_3d"});
  Ort::Node rk("Reshape", "", "rk", {"flat_k", "k_shape_const"}, {"k_3d"});
  Ort::Node add_sl("Add", "", "add_sl", {"sl_a", "sl_b"}, {"sl_sum"});
  graph.AddNode(rq);
  graph.AddNode(rk);
  graph.AddNode(add_sl);

  std::vector<Ort::OpAttr> attrs;
  attrs.emplace_back("num_heads", &kHeads, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("v_head_size", &kVHeadSize, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("v_offset", &kZero, 1, ORT_OP_ATTR_INT);
  attrs.emplace_back("scale", &kScale, 1, ORT_OP_ATTR_FLOAT);
  Ort::Node mla("MultiHeadLatentAttention", "com.microsoft", "mla_0",
                {"q_3d", "k_3d", "past_kv", "sl_sum", "total_sequence_length"},
                {"output", "present_kv"}, attrs);
  graph.AddNode(mla);

  std::vector<Ort::Model::DomainOpsetPair> opsets{{"", 19}, {"com.microsoft", 1}};
  Ort::Model model(opsets);
  model.AddGraph(graph);

  session_options_t ov_opts = make_ov_options("CPU", {{"enable_causallm", "1"}});
  try {
    Ort::Session sess(env_, model, ov_opts);
    ADD_FAILURE() << "Expected session creation to fail fast when dynamic batch source cannot be identified";
  } catch (const Ort::Exception& ex) {
    EXPECT_NE(std::string(ex.what()).find("batch"), std::string::npos) << ex.what();
  }
}

// Not ortAbiTestFixture::SetUp(): allow_virtual_devices=1 enumerates virtual NPU devices
// without CPU, and SetUp() reruns inside the threadsafe death-test child process.
struct ort_abi_mla_npu_gate : public ortAbiTestFixture {
  void SetUp() override {
    ::testing::GTEST_FLAG(death_test_style) = "threadsafe";
    RegisterPluginProvider(GetPluginProviderPath());
  }

  void TearDown() override { DeregisterPluginProvider(); }
};

// Exercises the NPU gate through a real virtual NPU OrtEpDevice without requiring physical NPU hardware.
TEST_F(ort_abi_mla_npu_gate, virtual_npu_gate_requires_actual_npuw) {
  OVEP_SKIP_IF_MLA_UNAVAILABLE();

  scoped_environment_var allow_virtual("OVEP_TESTS_ALLOW_VIRTUAL_DEVICES", "1");

  EXPECT_EXIT(
      {
        std::vector<Ort::ConstEpDevice> virtual_npus;
        for (const auto& device : env_.GetEpDevices()) {
          if (std::strcmp(device.EpName(), "OpenVINOExecutionProvider") != 0) {
            continue;
          }
          const auto meta = device.Device().Metadata().GetKeyValuePairs();
          if (meta.contains(kOrtHardwareDevice_MetadataKey_IsVirtual) &&
              meta.at(kOrtHardwareDevice_MetadataKey_IsVirtual) == "1" &&
              device.Device().Type() == OrtHardwareDeviceType_NPU) {
            virtual_npus.push_back(device);
            break;
          }
        }
        if (virtual_npus.empty()) {
          std::cerr << "No virtual NPU device enumerated" << std::endl;
          std::exit(2);
        }

        MlaSpec static_spec;
        static_spec.has_past = false;
        static_spec.fixed_batch = 1;
        static_spec.fixed_seq_len = 2;
        auto static_model = build_mla_model(static_spec);

        MlaSpec sym_spec;
        sym_spec.has_past = false;
        auto sym_model = build_mla_model(sym_spec);

        // Mixed-node model: Relu(query) -> MLA (for #1 full-graph causal-LM CPU fallback).
        Ort::Model mixed_model([&]() {
          constexpr int64_t kHeads = 4;
          constexpr int64_t kHeadSize = 12;
          constexpr int64_t kVHeadSize = 8;
          constexpr int64_t kZero = 0;
          constexpr float kScale = 0.25f;
          Ort::Graph g;
          std::vector<Ort::ValueInfo> ins;
          ins.push_back(make_tensor_vi("query", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 2, kHeads * kHeadSize}));
          ins.push_back(make_tensor_vi("key", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 2, kHeadSize}));
          ins.push_back(make_tensor_vi("past_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, -1, kHeadSize}, {"", "", "past_seq", ""}));
          ins.push_back(make_tensor_vi("seqlens_k", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
          ins.push_back(make_tensor_vi("total_sequence_length", ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32, {1}));
          g.SetInputs(ins);
          std::vector<Ort::ValueInfo> outs;
          outs.push_back(make_tensor_vi("output", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 2, kHeads * kVHeadSize}));
          outs.push_back(make_tensor_vi("present_kv", ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 1, -1, kHeadSize}, {"", "", "total_seq", ""}));
          g.SetOutputs(outs);
          Ort::Node relu("Relu", "", "pre_relu", {"query"}, {"q_act"});
          g.AddNode(relu);
          std::vector<Ort::OpAttr> attrs;
          attrs.emplace_back("num_heads", &kHeads, 1, ORT_OP_ATTR_INT);
          attrs.emplace_back("v_head_size", &kVHeadSize, 1, ORT_OP_ATTR_INT);
          attrs.emplace_back("v_offset", &kZero, 1, ORT_OP_ATTR_INT);
          attrs.emplace_back("scale", &kScale, 1, ORT_OP_ATTR_FLOAT);
          Ort::Node mla("MultiHeadLatentAttention", "com.microsoft", "mla_0",
                        {"q_act", "key", "past_kv", "seqlens_k", "total_sequence_length"},
                        {"output", "present_kv"}, attrs);
          g.AddNode(mla);
          std::vector<Ort::Model::DomainOpsetPair> opsets{{"", 19}, {"com.microsoft", 1}};
          Ort::Model m(opsets);
          m.AddGraph(g);
          return m;
        }());

        auto try_create_on = [&](const Ort::Model& m,
                                 const std::unordered_map<std::string, std::string>& ep_opts,
                                 std::string& err_out,
                                 bool check_placement = false,
                                 bool disable_cpu_fallback = true) -> bool {
          try {
            Ort::SessionOptions so;
            if (disable_cpu_fallback) {
              so.AddConfigEntry(kOrtSessionOptionsDisableCPUEPFallback, "1");
            }
            so.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
            so.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
            so.AppendExecutionProvider_V2(env_, virtual_npus, ep_opts);
            Ort::Session sess(env_, m, so);
            if (check_placement) {
              // Virtual OrtEpDevices support offline compilation, not inference.
              assert_mla_assigned_to_ovep(sess);
              if (::testing::Test::HasFailure()) {
                return false;
              }
            }
            return true;
          } catch (const Ort::Exception& ex) {
            err_out = ex.what();
            return false;
          }
        };

        auto is_unplaced = [](const std::string& err) {
          return err.find("fallback") != std::string::npos ||
                 err.find("not assigned") != std::string::npos;
        };

        std::string err;
        // 1. Plain NPU without NPU_USE_NPUW -> unclaimed by GetCapability.
        if (try_create_on(static_model, {}, err) || !is_unplaced(err)) {
          std::cerr << "Case 1 failed: " << err << std::endl;
          std::exit(11);
        }
        // 2. NPUW_DEVICES without NPU_USE_NPUW -> NPUW inactive, unclaimed.
        err.clear();
        if (try_create_on(static_model, {{"hint_enable_npu_mla", "1"}, {"load_config", R"({"NPU": {"NPUW_DEVICES": "CPU"}})"}}, err) ||
            !is_unplaced(err)) {
          std::cerr << "Case 2 failed: " << err << std::endl;
          std::exit(12);
        }
        // 3. (#7) NPU_USE_NPUW=YES WITHOUT explicit hint_enable_npu_mla=1 -> unclaimed (safe on public OV 2027.0).
        err.clear();
        if (try_create_on(static_model, {{"load_config", R"({"NPU": {"NPU_USE_NPUW": "YES", "NPUW_DEVICES": "CPU"}})"}}, err) ||
            !is_unplaced(err)) {
          std::cerr << "Case 3 failed: " << err << std::endl;
          std::exit(13);
        }
        // 4. enable_causallm=1 (even with hint_enable_npu_mla=1 + NPU_USE_NPUW=YES) routes to LLMCompiledModel -> unclaimed.
        err.clear();
        if (try_create_on(static_model, {{"enable_causallm", "1"}, {"hint_enable_npu_mla", "1"}, {"load_config", R"({"NPU": {"NPU_USE_NPUW": "YES"}})"}}, err) ||
            !is_unplaced(err)) {
          std::cerr << "Case 4 failed: " << err << std::endl;
          std::exit(14);
        }
        // 5. Explicit NPUW_LLM=YES -> routes to LLMCompiledModel, unclaimed.
        err.clear();
        if (try_create_on(static_model, {{"hint_enable_npu_mla", "1"}, {"load_config", R"({"NPU": {"NPU_USE_NPUW": "YES", "NPUW_LLM": "YES"}})"}}, err) ||
            !is_unplaced(err)) {
          std::cerr << "Case 5 failed: " << err << std::endl;
          std::exit(15);
        }
        // 6. Explicit NPUW_GQA=NO -> disables GQACompiledModel, unclaimed.
        err.clear();
        if (try_create_on(static_model, {{"hint_enable_npu_mla", "1"}, {"load_config", R"({"NPU": {"NPU_USE_NPUW": "YES", "NPUW_GQA": "NO"}})"}}, err) ||
            !is_unplaced(err)) {
          std::cerr << "Case 6 failed: " << err << std::endl;
          std::exit(16);
        }
        // 7. Incompatible specialized NPUW frontend (e.g. NPUW_PA=YES) -> unclaimed.
        err.clear();
        if (try_create_on(static_model, {{"hint_enable_npu_mla", "1"}, {"load_config", R"({"NPU": {"NPU_USE_NPUW": "YES", "NPUW_PA": "YES"}})"}}, err) ||
            !is_unplaced(err)) {
          std::cerr << "Case 7 failed: " << err << std::endl;
          std::exit(17);
        }
        // 8. Malformed NPU_USE_NPUW -> surfaced as invalid argument at CreateEp, not swallowed.
        err.clear();
        if (try_create_on(static_model, {{"load_config", R"({"NPU": {"NPU_USE_NPUW": "BOGUS"}})"}}, err) ||
            err.find("NPU_USE_NPUW") == std::string::npos) {
          std::cerr << "Case 8 failed: " << err << std::endl;
          std::exit(18);
        }
        // 9. (#7) Malformed hint_enable_npu_mla -> surfaced as invalid argument at CreateEp.
        err.clear();
        if (try_create_on(static_model, {{"hint_enable_npu_mla", "BOGUS"}}, err) ||
            err.find("hint_enable_npu_mla") == std::string::npos) {
          std::cerr << "Case 9 failed: " << err << std::endl;
          std::exit(19);
        }
        // 10. (#5) Symbolic [B, S, D] query on direct NPU (even with hint_enable_npu_mla=1 + NPU_USE_NPUW=YES) -> unclaimed.
        err.clear();
        if (try_create_on(sym_model, {{"hint_enable_npu_mla", "1"}, {"load_config", R"({"NPU": {"NPU_USE_NPUW": "YES", "NPUW_DEVICES": "NPU"}})"}}, err) ||
            !is_unplaced(err)) {
          std::cerr << "Case 10 failed: " << err << std::endl;
          std::exit(20);
        }
        // 11. (#1) Mixed Relu(query) -> MLA with enable_causallm=1 on virtual NPU and CPU fallback enabled:
        // GetCapability must decline the entire graph so ORT runs it cleanly on CPU EP (not fail in Compile).
        {
          Ort::SessionOptions so;
          so.AddConfigEntry(kOrtSessionOptionsRecordEpGraphAssignmentInfo, "1");
          so.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
          so.AppendExecutionProvider_V2(env_, virtual_npus,
                                        {{"enable_causallm", "1"}, {"hint_enable_npu_mla", "1"},
                                         {"load_config", R"({"NPU": {"NPU_USE_NPUW": "YES"}})"}});
          Ort::Session fallback_sess(env_, mixed_model, so);
          for (const auto& sg : fallback_sess.GetEpGraphAssignmentInfo()) {
            if (sg.GetEpName() == std::string("OpenVINOExecutionProvider")) {
              std::cerr << "Case 11 failed: OVEP unexpectedly claimed a partial causal-LM subgraph" << std::endl;
              std::exit(21);
            }
          }
          // Verify actual inference executes cleanly on CPU fallback!
          auto q = random_floats(static_cast<size_t>(2 * 4 * 12), 860);
          auto k = random_floats(static_cast<size_t>(2 * 12), 861);
          MlaSpec s;
          s.fixed_batch = 1;
          s.fixed_seq_len = 2;
          auto out = run_mla_f32(fallback_sess, s, 1, 2, q, k, {1}, 2, std::vector<float>{}, 0, true);
          if (out.output.size() != static_cast<size_t>(2 * 4 * 8)) {
            std::cerr << "Case 11 failed: unexpected fallback output size " << out.output.size() << std::endl;
            std::exit(22);
          }
        }
        // 12. (#5 + #7) Compatible static B=1, S=2 stateless NPUW dispatch -> claimed & compiled through NPUW.
        err.clear();
        if (!try_create_on(
                static_model,
                {{"hint_enable_npu_mla", "1"},
                 {"load_config",
                  R"({"NPU": {"NPU_USE_NPUW": "YES", "NPUW_DEVICES": "CPU", "NPUW_LLM_MAX_CONTEXT_LEN": "8"}})"}},
                err, true)) {
          std::cerr << "Case 12 failed: " << err << std::endl;
          std::exit(23);
        }
        // 13. (#5) Symbolic [B, S, D] query pinned via reshape_input -> claimed & compiled through NPUW.
        err.clear();
        if (!try_create_on(
                sym_model,
                {{"hint_enable_npu_mla", "1"},
                 {"reshape_input", "query[1,2,48],key[1,2,12],seqlens_k[1]"},
                 {"load_config",
                  R"({"NPU": {"NPU_USE_NPUW": "YES", "NPUW_DEVICES": "CPU", "NPUW_LLM_MAX_CONTEXT_LEN": "8"}})"}},
                err, true)) {
          std::cerr << "Case 13 failed: " << err << std::endl;
          std::exit(24);
        }

        std::cerr << "NPU_GATE_VERIFIED" << std::endl;
        std::exit(0);
      },
      ::testing::ExitedWithCode(0), "NPU_GATE_VERIFIED");
}
