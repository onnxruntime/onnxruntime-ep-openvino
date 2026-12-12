// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "openvino/core/version.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/core.hpp"

#include "ov_stateful_patch_utils.h"

#define OVEP_HAS_OV_2027_0 \
  ((OPENVINO_VERSION_MAJOR > 2027) || (OPENVINO_VERSION_MAJOR == 2027 && OPENVINO_VERSION_MINOR >= 0))

namespace {

using namespace onnxruntime::openvino_ep;

// ---------------------------------------------------------------------------
// Minimal ONNX protobuf wire encoder so unit tests construct real OpenVINO
// GroupQueryAttention / MultiHeadLatentAttention graphs via ov::Core::read_model
// using only public OpenVINO runtime headers.
// ---------------------------------------------------------------------------
namespace pb {

void write_varint(std::string& out, uint64_t v) {
  while (v >= 0x80) {
    out.push_back(static_cast<char>((v & 0x7Fu) | 0x80u));
    v >>= 7;
  }
  out.push_back(static_cast<char>(v));
}

void write_tag(std::string& out, uint32_t field, uint32_t wire_type) {
  write_varint(out, (static_cast<uint64_t>(field) << 3) | wire_type);
}

void write_int64(std::string& out, uint32_t field, int64_t v) {
  write_tag(out, field, 0);
  write_varint(out, static_cast<uint64_t>(v));
}

void write_float(std::string& out, uint32_t field, float v) {
  write_tag(out, field, 5);
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (int i = 0; i < 4; ++i) {
    out.push_back(static_cast<char>((bits >> (i * 8)) & 0xFFu));
  }
}

void write_bytes(std::string& out, uint32_t field, const std::string& data) {
  write_tag(out, field, 2);
  write_varint(out, data.size());
  out.append(data);
}

constexpr int64_t kFloat = 1;
constexpr int64_t kInt32 = 6;
constexpr int64_t kInt64 = 7;
constexpr int64_t kFloat16 = 10;

std::string make_value_info(const std::string& name, int64_t elem_type, const std::vector<int64_t>& dims) {
  std::string shape;
  for (size_t i = 0; i < dims.size(); ++i) {
    std::string dim;
    if (dims[i] >= 0) {
      write_int64(dim, 1, dims[i]);  // dim_value
    } else {
      write_bytes(dim, 2, "d_" + std::to_string(i));  // dim_param
    }
    write_bytes(shape, 1, dim);
  }
  std::string tensor_type;
  write_int64(tensor_type, 1, elem_type);
  write_bytes(tensor_type, 2, shape);

  std::string type_proto;
  write_bytes(type_proto, 1, tensor_type);

  std::string vi;
  write_bytes(vi, 1, name);
  write_bytes(vi, 2, type_proto);
  return vi;
}

std::string make_attr_int(const std::string& name, int64_t val) {
  std::string a;
  write_bytes(a, 1, name);
  write_int64(a, 3, val);  // i
  write_int64(a, 20, 2);   // AttributeType::INT
  return a;
}

std::string make_attr_float(const std::string& name, float val) {
  std::string a;
  write_bytes(a, 1, name);
  write_float(a, 2, val);  // f
  write_int64(a, 20, 1);   // AttributeType::FLOAT
  return a;
}

std::string make_attr_ints(const std::string& name, const std::vector<int64_t>& vals) {
  std::string a;
  write_bytes(a, 1, name);
  for (int64_t v : vals) {
    write_int64(a, 8, v);  // ints
  }
  write_int64(a, 20, 7);  // AttributeType::INTS
  return a;
}

std::string make_initializer_i64(const std::string& name,
                                 const std::vector<int64_t>& dims,
                                 const std::vector<int64_t>& vals) {
  std::string t;
  for (int64_t d : dims) {
    write_int64(t, 1, d);
  }
  write_int64(t, 2, kInt64);
  for (int64_t v : vals) {
    write_int64(t, 7, v);  // int64_data
  }
  write_bytes(t, 8, name);
  return t;
}

std::string make_initializer_i32(const std::string& name,
                                 const std::vector<int64_t>& dims,
                                 const std::vector<int32_t>& vals) {
  std::string t;
  for (int64_t d : dims) {
    write_int64(t, 1, d);
  }
  write_int64(t, 2, kInt32);
  for (int32_t v : vals) {
    write_int64(t, 4, v);  // int32_data
  }
  write_bytes(t, 8, name);
  return t;
}

std::string make_initializer_f32(const std::string& name,
                                 const std::vector<int64_t>& dims,
                                 const std::vector<float>& vals) {
  std::string t;
  for (int64_t d : dims) {
    write_int64(t, 1, d);
  }
  write_int64(t, 2, kFloat);
  std::string raw(vals.size() * sizeof(float), '\0');
  if (!vals.empty()) {
    std::memcpy(raw.data(), vals.data(), raw.size());
  }
  write_bytes(t, 8, name);
  write_bytes(t, 9, raw);  // raw_data
  return t;
}

std::string make_node(const std::string& op_type,
                      const std::string& domain,
                      const std::string& name,
                      const std::vector<std::string>& inputs,
                      const std::vector<std::string>& outputs,
                      const std::vector<std::string>& attrs = {}) {
  std::string n;
  for (const auto& i : inputs) {
    write_bytes(n, 1, i);
  }
  for (const auto& o : outputs) {
    write_bytes(n, 2, o);
  }
  write_bytes(n, 3, name);
  write_bytes(n, 4, op_type);
  for (const auto& a : attrs) {
    write_bytes(n, 5, a);
  }
  if (!domain.empty()) {
    write_bytes(n, 7, domain);
  }
  return n;
}

std::string make_model(const std::vector<std::string>& inputs,
                       const std::vector<std::string>& outputs,
                       const std::vector<std::string>& nodes,
                       const std::vector<std::string>& initializers = {}) {
  std::string g;
  for (const auto& n : nodes) {
    write_bytes(g, 1, n);
  }
  write_bytes(g, 2, "test_graph");
  for (const auto& init : initializers) {
    write_bytes(g, 5, init);
  }
  for (const auto& i : inputs) {
    write_bytes(g, 11, i);
  }
  for (const auto& o : outputs) {
    write_bytes(g, 12, o);
  }

  std::string m;
  write_int64(m, 1, 9);  // ir_version
  write_bytes(m, 7, g);

  std::string opset_default;
  write_bytes(opset_default, 1, "");
  write_int64(opset_default, 2, 19);
  write_bytes(m, 8, opset_default);

  std::string opset_ms;
  write_bytes(opset_ms, 1, "com.microsoft");
  write_int64(opset_ms, 2, 1);
  write_bytes(m, 8, opset_ms);

  return m;
}

}  // namespace pb

std::vector<float> random_floats(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
  std::vector<float> v(n);
  for (float& x : v) {
    x = dist(rng);
  }
  return v;
}

// Reorders rows along axis 2 of [B, H, L, D].
std::vector<float> reorder_axis2(const std::vector<float>& c,
                                 size_t B,
                                 size_t H,
                                 size_t L,
                                 size_t D,
                                 const std::vector<size_t>& src,
                                 const std::vector<size_t>& dst) {
  std::vector<float> out = c;
  for (size_t b = 0; b < B; ++b) {
    for (size_t h = 0; h < H; ++h) {
      for (size_t i = 0; i < src.size(); ++i) {
        const size_t s_off = (((b * H + h) * L) + src[i]) * D;
        const size_t d_off = (((b * H + h) * L) + dst[i]) * D;
        std::copy_n(c.data() + s_off, D, out.data() + d_off);
      }
    }
  }
  return out;
}

// Reorders columns along axis 3 of transposed [B, H, D, L].
std::vector<float> reorder_axis3(const std::vector<float>& c,
                                 size_t B,
                                 size_t H,
                                 size_t D,
                                 size_t L,
                                 const std::vector<size_t>& src,
                                 const std::vector<size_t>& dst) {
  std::vector<float> out = c;
  for (size_t b = 0; b < B; ++b) {
    for (size_t h = 0; h < H; ++h) {
      for (size_t d = 0; d < D; ++d) {
        for (size_t i = 0; i < src.size(); ++i) {
          const size_t base = ((b * H + h) * D + d) * L;
          out[base + dst[i]] = c[base + src[i]];
        }
      }
    }
  }
  return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  EXPECT_EQ(a.size(), b.size());
  float diff = 0.0f;
  const size_t n = std::min(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    diff = std::max(diff, std::abs(a[i] - b[i]));
  }
  return diff;
}

std::vector<float> tensor_to_vec(const ov::Tensor& t) {
  const auto* p = t.data<const float>();
  return std::vector<float>(p, p + t.get_size());
}

std::shared_ptr<ov::Model> read_onnx(ov::Core& core, const std::string& onnx_bytes) {
  return core.read_model(onnx_bytes, ov::Tensor());
}

std::string build_transposed_v_gqa_onnx(int64_t batch_dim) {
  constexpr int64_t kNumHeads = 4;
  constexpr int64_t kKvHeads = 2;
  constexpr int64_t kHeadSize = 8;

  std::vector<std::string> inputs{
      pb::make_value_info("query", pb::kFloat, {batch_dim, -1, kNumHeads * kHeadSize}),
      pb::make_value_info("key", pb::kFloat, {batch_dim, -1, kKvHeads * kHeadSize}),
      pb::make_value_info("value", pb::kFloat, {batch_dim, -1, kKvHeads * kHeadSize}),
      pb::make_value_info("past_key_values.0.key", pb::kFloat, {batch_dim, kKvHeads, -1, kHeadSize}),
      // Transposed V layout: [B, H, D, L] (seq_axis = 3).
      pb::make_value_info("past_key_values.0.value", pb::kFloat, {batch_dim, kKvHeads, kHeadSize, -1}),
      pb::make_value_info("seqlens_k", pb::kInt32, {batch_dim}),
      pb::make_value_info("total_sequence_length", pb::kInt32, {1}),
  };
  std::vector<std::string> outputs{
      pb::make_value_info("output", pb::kFloat, {batch_dim, -1, kNumHeads * kHeadSize}),
      pb::make_value_info("present.0.key", pb::kFloat, {batch_dim, kKvHeads, -1, kHeadSize}),
      pb::make_value_info("present.0.value", pb::kFloat, {batch_dim, kKvHeads, kHeadSize, -1}),
  };
  std::vector<std::string> nodes{
      pb::make_node("Transpose", "", "tr_in", {"past_key_values.0.value"}, {"past_v_std"},
                    {pb::make_attr_ints("perm", {0, 1, 3, 2})}),
      pb::make_node("GroupQueryAttention", "com.microsoft", "gqa_0",
                    {"query", "key", "value", "past_key_values.0.key", "past_v_std",
                     "seqlens_k", "total_sequence_length"},
                    {"output", "present.0.key", "present_v_std"},
                    {pb::make_attr_int("num_heads", kNumHeads),
                     pb::make_attr_int("kv_num_heads", kKvHeads),
                     pb::make_attr_float("scale", 0.25f)}),
      pb::make_node("Transpose", "", "tr_out", {"present_v_std"}, {"present.0.value"},
                    {pb::make_attr_ints("perm", {0, 1, 3, 2})}),
  };
  return pb::make_model(inputs, outputs, nodes);
}

#if OVEP_HAS_OV_2027_0
std::string build_hybrid_transposed_v_onnx(int64_t batch_dim) {
  constexpr int64_t kGqaHeads = 4;
  constexpr int64_t kGqaKvHeads = 2;
  constexpr int64_t kGqaHeadSize = 8;
  constexpr int64_t kMlaHeads = 4;
  constexpr int64_t kMlaHeadSize = 12;
  constexpr int64_t kMlaVHeadSize = 8;

  std::vector<std::string> inputs{
      pb::make_value_info("gqa_query", pb::kFloat, {batch_dim, -1, kGqaHeads * kGqaHeadSize}),
      pb::make_value_info("gqa_key", pb::kFloat, {batch_dim, -1, kGqaKvHeads * kGqaHeadSize}),
      pb::make_value_info("gqa_value", pb::kFloat, {batch_dim, -1, kGqaKvHeads * kGqaHeadSize}),
      pb::make_value_info("past_key_values.0.key", pb::kFloat, {batch_dim, kGqaKvHeads, -1, kGqaHeadSize}),
      pb::make_value_info("past_key_values.0.value", pb::kFloat, {batch_dim, kGqaKvHeads, kGqaHeadSize, -1}),
      pb::make_value_info("mla_query", pb::kFloat, {batch_dim, -1, kMlaHeads * kMlaHeadSize}),
      pb::make_value_info("mla_key", pb::kFloat, {batch_dim, -1, kMlaHeadSize}),
      pb::make_value_info("past_key_values.1", pb::kFloat, {batch_dim, 1, -1, kMlaHeadSize}),
      pb::make_value_info("seqlens_k", pb::kInt32, {batch_dim}),
      pb::make_value_info("total_sequence_length", pb::kInt32, {1}),
  };
  std::vector<std::string> outputs{
      pb::make_value_info("output", pb::kFloat, {batch_dim, -1, kGqaHeads * kGqaHeadSize}),
      pb::make_value_info("present.0.key", pb::kFloat, {batch_dim, kGqaKvHeads, -1, kGqaHeadSize}),
      pb::make_value_info("present.0.value", pb::kFloat, {batch_dim, kGqaKvHeads, kGqaHeadSize, -1}),
      pb::make_value_info("present.1", pb::kFloat, {batch_dim, 1, -1, kMlaHeadSize}),
  };
  std::vector<std::string> nodes{
      pb::make_node("Transpose", "", "tr_in", {"past_key_values.0.value"}, {"past_v_std"},
                    {pb::make_attr_ints("perm", {0, 1, 3, 2})}),
      pb::make_node("GroupQueryAttention", "com.microsoft", "gqa_0",
                    {"gqa_query", "gqa_key", "gqa_value", "past_key_values.0.key", "past_v_std",
                     "seqlens_k", "total_sequence_length"},
                    {"gqa_out", "present.0.key", "present_v_std"},
                    {pb::make_attr_int("num_heads", kGqaHeads),
                     pb::make_attr_int("kv_num_heads", kGqaKvHeads),
                     pb::make_attr_float("scale", 0.25f)}),
      pb::make_node("Transpose", "", "tr_out", {"present_v_std"}, {"present.0.value"},
                    {pb::make_attr_ints("perm", {0, 1, 3, 2})}),
      pb::make_node("MultiHeadLatentAttention", "com.microsoft", "mla_1",
                    {"mla_query", "mla_key", "past_key_values.1", "seqlens_k", "total_sequence_length"},
                    {"mla_out", "present.1"},
                    {pb::make_attr_int("num_heads", kMlaHeads),
                     pb::make_attr_int("v_head_size", kMlaVHeadSize),
                     pb::make_attr_int("v_offset", 0),
                     pb::make_attr_float("scale", 0.25f)}),
      pb::make_node("Add", "", "combine", {"gqa_out", "mla_out"}, {"output"}),
  };
  return pb::make_model(inputs, outputs, nodes);
}
#endif

}  // namespace

// Regression #12: Pure GQA with transposed past_value [B, H, D, L] must reorder V along axis 3
// (not axis 2, which silently corrupts head channels).
TEST(OvStatefulPatchUtilsTest, TransposedGqaValueCacheReorderPureGqa) {
  ov::Core core;
  auto ref_model = read_onnx(core, build_transposed_v_gqa_onnx(1));
  auto stateful_model = ref_model->clone();

  std::unordered_map<std::string, int64_t> var_seq_axes;
  PatchStatefulDecoder(stateful_model, /*should_add_kvcache_reorder=*/true, &var_seq_axes);

  ASSERT_TRUE(ModelHasInputOutputNames(stateful_model, "src_idx"));
  ASSERT_TRUE(ModelHasInputOutputNames(stateful_model, "dst_idx"));
  EXPECT_EQ(stateful_model->input("dst_idx").get_partial_shape().rank().get_length(), 1);
  EXPECT_EQ(var_seq_axes.at("past_key_values.0.keypresent.0.key"), 2);
  EXPECT_EQ(var_seq_axes.at("past_key_values.0.valuepresent.0.value"), 3);

  auto ref_compiled = core.compile_model(ref_model, "CPU", {{"INFERENCE_PRECISION_HINT", "f32"}});
  auto st_compiled = core.compile_model(stateful_model, "CPU", {{"INFERENCE_PRECISION_HINT", "f32"}});
  auto ref_req = ref_compiled.create_infer_request();
  auto st_req = st_compiled.create_infer_request();

  // Prefill S=3
  auto q0 = random_floats(3 * 32, 101);
  auto k0 = random_floats(3 * 16, 102);
  auto v0 = random_floats(3 * 16, 103);
  int32_t sl0 = 2, tot0 = 3;

  ref_req.set_tensor("query", ov::Tensor(ov::element::f32, {1, 3, 32}, q0.data()));
  ref_req.set_tensor("key", ov::Tensor(ov::element::f32, {1, 3, 16}, k0.data()));
  ref_req.set_tensor("value", ov::Tensor(ov::element::f32, {1, 3, 16}, v0.data()));
  ref_req.set_tensor("past_key_values.0.key", ov::Tensor(ov::element::f32, {1, 2, 0, 8}));
  ref_req.set_tensor("past_key_values.0.value", ov::Tensor(ov::element::f32, {1, 2, 8, 0}));
  ref_req.set_tensor("seqlens_k", ov::Tensor(ov::element::i32, {1}, &sl0));
  ref_req.set_tensor("total_sequence_length", ov::Tensor(ov::element::i32, {1}, &tot0));
  ref_req.infer();
  auto ref_out0 = tensor_to_vec(ref_req.get_tensor("output"));
  auto ref_k = tensor_to_vec(ref_req.get_tensor("present.0.key"));
  auto ref_v = tensor_to_vec(ref_req.get_tensor("present.0.value"));

  st_req.set_tensor("query", ov::Tensor(ov::element::f32, {1, 3, 32}, q0.data()));
  st_req.set_tensor("key", ov::Tensor(ov::element::f32, {1, 3, 16}, k0.data()));
  st_req.set_tensor("value", ov::Tensor(ov::element::f32, {1, 3, 16}, v0.data()));
  st_req.set_tensor("seqlens_k", ov::Tensor(ov::element::i32, {1}, &sl0));
  st_req.set_tensor("total_sequence_length", ov::Tensor(ov::element::i32, {1}, &tot0));
  st_req.set_tensor("src_idx", ov::Tensor(ov::element::i32, {0}));
  st_req.set_tensor("dst_idx", ov::Tensor(ov::element::i32, {0}));
  st_req.infer();
  auto st_out0 = tensor_to_vec(st_req.get_tensor("output"));
  EXPECT_LT(max_abs_diff(st_out0, ref_out0), 1e-4f);

  // One-way overwrite reorder: rows 1,2 <- row 0, then decode S=1
  auto q1 = random_floats(32, 104);
  auto k1 = random_floats(16, 105);
  auto v1 = random_floats(16, 106);
  int32_t sl1 = 3, tot1 = 4;
  std::vector<int32_t> src_idx{0, 0};
  std::vector<int32_t> dst_idx{1, 2};

  auto reordered_k = reorder_axis2(ref_k, 1, 2, 3, 8, {0, 0}, {1, 2});
  auto reordered_v = reorder_axis3(ref_v, 1, 2, 8, 3, {0, 0}, {1, 2});
  auto wrong_v_axis2 = reorder_axis2(ref_v, 1, 2, 8, 3, {0, 0}, {1, 2});

  auto run_ref_decode = [&](std::vector<float>& pk, std::vector<float>& pv) {
    ref_req.set_tensor("query", ov::Tensor(ov::element::f32, {1, 1, 32}, q1.data()));
    ref_req.set_tensor("key", ov::Tensor(ov::element::f32, {1, 1, 16}, k1.data()));
    ref_req.set_tensor("value", ov::Tensor(ov::element::f32, {1, 1, 16}, v1.data()));
    ref_req.set_tensor("past_key_values.0.key", ov::Tensor(ov::element::f32, {1, 2, 3, 8}, pk.data()));
    ref_req.set_tensor("past_key_values.0.value", ov::Tensor(ov::element::f32, {1, 2, 8, 3}, pv.data()));
    ref_req.set_tensor("seqlens_k", ov::Tensor(ov::element::i32, {1}, &sl1));
    ref_req.set_tensor("total_sequence_length", ov::Tensor(ov::element::i32, {1}, &tot1));
    ref_req.infer();
    return tensor_to_vec(ref_req.get_tensor("output"));
  };

  auto ref_expected = run_ref_decode(reordered_k, reordered_v);
  auto ref_noop = run_ref_decode(ref_k, ref_v);
  auto ref_corrupted = run_ref_decode(reordered_k, wrong_v_axis2);
  ASSERT_GT(max_abs_diff(ref_expected, ref_noop), 1e-2f);
  ASSERT_GT(max_abs_diff(ref_expected, ref_corrupted), 1e-2f);

  st_req.set_tensor("query", ov::Tensor(ov::element::f32, {1, 1, 32}, q1.data()));
  st_req.set_tensor("key", ov::Tensor(ov::element::f32, {1, 1, 16}, k1.data()));
  st_req.set_tensor("value", ov::Tensor(ov::element::f32, {1, 1, 16}, v1.data()));
  st_req.set_tensor("seqlens_k", ov::Tensor(ov::element::i32, {1}, &sl1));
  st_req.set_tensor("total_sequence_length", ov::Tensor(ov::element::i32, {1}, &tot1));
  st_req.set_tensor("src_idx", ov::Tensor(ov::element::i32, {2}, src_idx.data()));
  st_req.set_tensor("dst_idx", ov::Tensor(ov::element::i32, {2}, dst_idx.data()));
  st_req.infer();
  auto st_out1 = tensor_to_vec(st_req.get_tensor("output"));
  EXPECT_LT(max_abs_diff(st_out1, ref_expected), 1e-4f);
}

TEST(OvStatefulPatchUtilsTest, UnprovableCacheConsumerDisablesReorder) {
  ov::Core core;
  auto model = read_onnx(core, build_transposed_v_gqa_onnx(1));
  // Add an unknown data consumer (Add with 0) on past_key_values.0.value so seq_axis cannot be proven safe.
  auto zero = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0f});
  auto tap = std::make_shared<ov::op::v1::Add>(model->input("past_key_values.0.value"), zero);
  auto tap_res = std::make_shared<ov::op::v0::Result>(tap);
  tap_res->set_friendly_name("debug_tap");
  tap_res->output(0).set_names({"debug_tap"});
  model->add_results({tap_res});

  PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
  EXPECT_TRUE(ModelHasInputOutputNames(model, "beam_idx"));
  EXPECT_FALSE(ModelHasInputOutputNames(model, "src_idx"));
  EXPECT_FALSE(ModelHasInputOutputNames(model, "dst_idx"));
}

// Regression #12 + #10: Hybrid GQA (transposed V) + MLA with symbolic batch (-1):
// runs first prefill (B=1), reorder + decode, reset_state(), then B=2 prefill, reorder + decode.
#if OVEP_HAS_OV_2027_0
TEST(OvStatefulPatchUtilsTest, SymbolicBatchHybridTransposedVCompactReorderAndReset) {
  ov::Core core;
  auto ref_model = read_onnx(core, build_hybrid_transposed_v_onnx(-1));
  auto stateful_model = ref_model->clone();

  std::unordered_map<std::string, int64_t> var_seq_axes;
  PatchStatefulDecoder(stateful_model, /*should_add_kvcache_reorder=*/true, &var_seq_axes);

  ASSERT_TRUE(ModelHasInputOutputNames(stateful_model, "src_idx"));
  ASSERT_TRUE(ModelHasInputOutputNames(stateful_model, "dst_idx"));
  EXPECT_EQ(var_seq_axes.at("past_key_values.0.keypresent.0.key"), 2);
  EXPECT_EQ(var_seq_axes.at("past_key_values.0.valuepresent.0.value"), 3);
  EXPECT_EQ(var_seq_axes.at("past_key_values.1present.1"), 2);

  // Every ReadValue with dynamic batch must carry a 1-input initializer subgraph.
  size_t rv_count = 0;
  for (const auto& op : stateful_model->get_ops()) {
    if (auto rv = ov::as_type_ptr<ov::op::v6::ReadValue>(op)) {
      ++rv_count;
      EXPECT_EQ(rv->get_input_size(), 1u) << rv->get_friendly_name();
    }
  }
  ASSERT_EQ(rv_count, 3u);

  auto ref_compiled = core.compile_model(ref_model, "CPU", {{"INFERENCE_PRECISION_HINT", "f32"}});
  auto st_compiled = core.compile_model(stateful_model, "CPU", {{"INFERENCE_PRECISION_HINT", "f32"}});
  auto ref_req = ref_compiled.create_infer_request();
  auto st_req = st_compiled.create_infer_request();

  auto run_episode = [&](size_t B, uint32_t seed_base) {
    // Prefill S=3
    auto gq0 = random_floats(B * 3 * 32, seed_base + 1);
    auto gk0 = random_floats(B * 3 * 16, seed_base + 2);
    auto gv0 = random_floats(B * 3 * 16, seed_base + 3);
    auto mq0 = random_floats(B * 3 * 48, seed_base + 4);
    auto mk0 = random_floats(B * 3 * 12, seed_base + 5);
    std::vector<int32_t> sl0(B, 2);
    int32_t tot0 = 3;

    ref_req.set_tensor("gqa_query", ov::Tensor(ov::element::f32, {B, 3, 32}, gq0.data()));
    ref_req.set_tensor("gqa_key", ov::Tensor(ov::element::f32, {B, 3, 16}, gk0.data()));
    ref_req.set_tensor("gqa_value", ov::Tensor(ov::element::f32, {B, 3, 16}, gv0.data()));
    ref_req.set_tensor("past_key_values.0.key", ov::Tensor(ov::element::f32, {B, 2, 0, 8}));
    ref_req.set_tensor("past_key_values.0.value", ov::Tensor(ov::element::f32, {B, 2, 8, 0}));
    ref_req.set_tensor("mla_query", ov::Tensor(ov::element::f32, {B, 3, 48}, mq0.data()));
    ref_req.set_tensor("mla_key", ov::Tensor(ov::element::f32, {B, 3, 12}, mk0.data()));
    ref_req.set_tensor("past_key_values.1", ov::Tensor(ov::element::f32, {B, 1, 0, 12}));
    ref_req.set_tensor("seqlens_k", ov::Tensor(ov::element::i32, {B}, sl0.data()));
    ref_req.set_tensor("total_sequence_length", ov::Tensor(ov::element::i32, {1}, &tot0));
    ref_req.infer();
    auto ref_out0 = tensor_to_vec(ref_req.get_tensor("output"));
    auto rk0 = tensor_to_vec(ref_req.get_tensor("present.0.key"));
    auto rv0 = tensor_to_vec(ref_req.get_tensor("present.0.value"));
    auto rkv1 = tensor_to_vec(ref_req.get_tensor("present.1"));

    st_req.set_tensor("gqa_query", ov::Tensor(ov::element::f32, {B, 3, 32}, gq0.data()));
    st_req.set_tensor("gqa_key", ov::Tensor(ov::element::f32, {B, 3, 16}, gk0.data()));
    st_req.set_tensor("gqa_value", ov::Tensor(ov::element::f32, {B, 3, 16}, gv0.data()));
    st_req.set_tensor("mla_query", ov::Tensor(ov::element::f32, {B, 3, 48}, mq0.data()));
    st_req.set_tensor("mla_key", ov::Tensor(ov::element::f32, {B, 3, 12}, mk0.data()));
    st_req.set_tensor("seqlens_k", ov::Tensor(ov::element::i32, {B}, sl0.data()));
    st_req.set_tensor("total_sequence_length", ov::Tensor(ov::element::i32, {1}, &tot0));
    st_req.set_tensor("src_idx", ov::Tensor(ov::element::i32, {0}));
    st_req.set_tensor("dst_idx", ov::Tensor(ov::element::i32, {0}));
    st_req.infer();
    auto st_out0 = tensor_to_vec(st_req.get_tensor("output"));
    EXPECT_LT(max_abs_diff(st_out0, ref_out0), 1e-4f) << "B=" << B << " prefill";

    // Overwrite reorder (rows 1,2 <- row 0) + decode S=1
    auto gq1 = random_floats(B * 32, seed_base + 11);
    auto gk1 = random_floats(B * 16, seed_base + 12);
    auto gv1 = random_floats(B * 16, seed_base + 13);
    auto mq1 = random_floats(B * 48, seed_base + 14);
    auto mk1 = random_floats(B * 12, seed_base + 15);
    std::vector<int32_t> sl1(B, 3);
    int32_t tot1 = 4;
    std::vector<int32_t> src_idx{0, 0};
    std::vector<int32_t> dst_idx{1, 2};

    auto rk0_r = reorder_axis2(rk0, B, 2, 3, 8, {0, 0}, {1, 2});
    auto rv0_r = reorder_axis3(rv0, B, 2, 8, 3, {0, 0}, {1, 2});
    auto rkv1_r = reorder_axis2(rkv1, B, 1, 3, 12, {0, 0}, {1, 2});

    ref_req.set_tensor("gqa_query", ov::Tensor(ov::element::f32, {B, 1, 32}, gq1.data()));
    ref_req.set_tensor("gqa_key", ov::Tensor(ov::element::f32, {B, 1, 16}, gk1.data()));
    ref_req.set_tensor("gqa_value", ov::Tensor(ov::element::f32, {B, 1, 16}, gv1.data()));
    ref_req.set_tensor("past_key_values.0.key", ov::Tensor(ov::element::f32, {B, 2, 3, 8}, rk0_r.data()));
    ref_req.set_tensor("past_key_values.0.value", ov::Tensor(ov::element::f32, {B, 2, 8, 3}, rv0_r.data()));
    ref_req.set_tensor("mla_query", ov::Tensor(ov::element::f32, {B, 1, 48}, mq1.data()));
    ref_req.set_tensor("mla_key", ov::Tensor(ov::element::f32, {B, 1, 12}, mk1.data()));
    ref_req.set_tensor("past_key_values.1", ov::Tensor(ov::element::f32, {B, 1, 3, 12}, rkv1_r.data()));
    ref_req.set_tensor("seqlens_k", ov::Tensor(ov::element::i32, {B}, sl1.data()));
    ref_req.set_tensor("total_sequence_length", ov::Tensor(ov::element::i32, {1}, &tot1));
    ref_req.infer();
    auto ref_out1 = tensor_to_vec(ref_req.get_tensor("output"));

    st_req.set_tensor("gqa_query", ov::Tensor(ov::element::f32, {B, 1, 32}, gq1.data()));
    st_req.set_tensor("gqa_key", ov::Tensor(ov::element::f32, {B, 1, 16}, gk1.data()));
    st_req.set_tensor("gqa_value", ov::Tensor(ov::element::f32, {B, 1, 16}, gv1.data()));
    st_req.set_tensor("mla_query", ov::Tensor(ov::element::f32, {B, 1, 48}, mq1.data()));
    st_req.set_tensor("mla_key", ov::Tensor(ov::element::f32, {B, 1, 12}, mk1.data()));
    st_req.set_tensor("seqlens_k", ov::Tensor(ov::element::i32, {B}, sl1.data()));
    st_req.set_tensor("total_sequence_length", ov::Tensor(ov::element::i32, {1}, &tot1));
    st_req.set_tensor("src_idx", ov::Tensor(ov::element::i32, {2}, src_idx.data()));
    st_req.set_tensor("dst_idx", ov::Tensor(ov::element::i32, {2}, dst_idx.data()));
    st_req.infer();
    auto st_out1 = tensor_to_vec(st_req.get_tensor("output"));
    EXPECT_LT(max_abs_diff(st_out1, ref_out1), 1e-4f) << "B=" << B << " post-reorder decode";
  };

  run_episode(1, 200);
  st_req.reset_state();
  run_episode(2, 300);
}

// Regression #2, #4, #6, #8: Asymmetric legal names, FP16+FP32 debug tap, non-cache numbered
// inputs (key.0 / past_attention_mask.0), and broadened FindBatchInput.
TEST(OvStatefulPatchUtilsTest, MlaCachePairingAndBatchDiscoveryEdgeCases) {
  ov::Core core;

  // 1. Asymmetric legal names: past_key_0 (kKey) -> present_0 (kShared) with extra aliases.
  {
    const auto onnx = pb::make_model(
        {pb::make_value_info("query", pb::kFloat, {-1, -1, 48}),
         pb::make_value_info("key", pb::kFloat, {-1, -1, 12}),
         pb::make_value_info("past_key_0", pb::kFloat, {-1, 1, -1, 12}),
         pb::make_value_info("seqlens_k", pb::kInt32, {-1}),
         pb::make_value_info("total_sequence_length", pb::kInt32, {1})},
        {pb::make_value_info("output", pb::kFloat, {-1, -1, 32}),
         pb::make_value_info("present_0", pb::kFloat, {-1, 1, -1, 12})},
        {pb::make_node("MultiHeadLatentAttention", "com.microsoft", "mla_0",
                       {"query", "key", "past_key_0", "seqlens_k", "total_sequence_length"},
                       {"output", "present_0"},
                       {pb::make_attr_int("num_heads", 4),
                        pb::make_attr_int("v_head_size", 8),
                        pb::make_attr_int("v_offset", 0),
                        pb::make_attr_float("scale", 0.25f)})});
    auto model = read_onnx(core, onnx);
    model->input("past_key_0").get_tensor().add_names({"z_alias_past", "past_key_0"});
    model->output("present_0").get_tensor().add_names({"z_alias_present", "present_0"});
    EXPECT_NO_THROW(PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/false));
    EXPECT_TRUE(IsStateful(model));
  }

  // 2. FP16 past_kv/present_kv + FP32 diagnostic debug_rows Result on MLA output 1.
  {
    const auto onnx = pb::make_model(
        {pb::make_value_info("query", pb::kFloat, {-1, -1, 48}),
         pb::make_value_info("key", pb::kFloat, {-1, -1, 12}),
         pb::make_value_info("past_kv", pb::kFloat16, {-1, 1, -1, 12}),
         pb::make_value_info("seqlens_k", pb::kInt32, {-1}),
         pb::make_value_info("total_sequence_length", pb::kInt32, {1})},
        {pb::make_value_info("output", pb::kFloat, {-1, -1, 32}),
         pb::make_value_info("debug_rows", pb::kFloat, {-1, 1, -1, 12}),
         pb::make_value_info("present_kv", pb::kFloat16, {-1, 1, -1, 12})},
        {pb::make_node("Cast", "", "cast_past", {"past_kv"}, {"past_kv_f32"}, {pb::make_attr_int("to", pb::kFloat)}),
         pb::make_node("MultiHeadLatentAttention", "com.microsoft", "mla_0",
                       {"query", "key", "past_kv_f32", "seqlens_k", "total_sequence_length"},
                       {"output", "debug_rows"},
                       {pb::make_attr_int("num_heads", 4),
                        pb::make_attr_int("v_head_size", 8),
                        pb::make_attr_int("v_offset", 0),
                        pb::make_attr_float("scale", 0.25f)}),
         pb::make_node("Cast", "", "cast_present", {"debug_rows"}, {"present_kv"},
                       {pb::make_attr_int("to", pb::kFloat16)})});
    auto model = read_onnx(core, onnx);
    EXPECT_NO_THROW(PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/false));
    EXPECT_TRUE(IsStateful(model));
    EXPECT_TRUE(ModelHasInputOutputNames(model, "debug_rows"));
    EXPECT_FALSE(ModelHasInputOutputNames(model, "present_kv"));
  }

  // 3. Non-cache numbered inputs: key.0 (MLA port 1) and past_attention_mask.0.
  {
    const auto onnx = pb::make_model(
        {pb::make_value_info("query", pb::kFloat, {1, -1, 48}),
         pb::make_value_info("key.0", pb::kFloat, {1, -1, 12}),
         pb::make_value_info("past_kv", pb::kFloat, {1, 1, -1, 12}),
         pb::make_value_info("past_attention_mask.0", pb::kFloat, {1, 1, 1}),
         pb::make_value_info("seqlens_k", pb::kInt32, {1}),
         pb::make_value_info("total_sequence_length", pb::kInt32, {1})},
        {pb::make_value_info("output", pb::kFloat, {1, -1, 32}),
         pb::make_value_info("present_kv", pb::kFloat, {1, 1, -1, 12})},
        {pb::make_node("MultiHeadLatentAttention", "com.microsoft", "mla_0",
                       {"query", "key.0", "past_kv", "seqlens_k", "total_sequence_length"},
                       {"mla_out", "present_kv"},
                       {pb::make_attr_int("num_heads", 4),
                        pb::make_attr_int("v_head_size", 8),
                        pb::make_attr_int("v_offset", 0),
                        pb::make_attr_float("scale", 0.25f)}),
         pb::make_node("Add", "", "add_mask", {"mla_out", "past_attention_mask.0"}, {"output"})});
    auto model = read_onnx(core, onnx);
    EXPECT_NO_THROW(PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/false));
    EXPECT_TRUE(IsStateful(model));
    EXPECT_TRUE(ModelHasInputOutputNames(model, "key.0"));
    EXPECT_TRUE(ModelHasInputOutputNames(model, "past_attention_mask.0"));
  }

  // 4. Broadened FindBatchInput: Relu(q_proj) -> query, Abs(lengths) -> seqlens_k.
  {
    const auto onnx = pb::make_model(
        {pb::make_value_info("q_proj", pb::kFloat, {-1, -1, 48}),
         pb::make_value_info("k_in", pb::kFloat, {-1, -1, 12}),
         pb::make_value_info("past_kv", pb::kFloat, {-1, 1, -1, 12}),
         pb::make_value_info("lengths", pb::kInt32, {-1}),
         pb::make_value_info("total_sequence_length", pb::kInt32, {1})},
        {pb::make_value_info("output", pb::kFloat, {-1, -1, 32}),
         pb::make_value_info("present_kv", pb::kFloat, {-1, 1, -1, 12})},
        {pb::make_node("Relu", "", "q_relu", {"q_proj"}, {"q_act"}),
         pb::make_node("Abs", "", "len_abs", {"lengths"}, {"seqlens_k"}),
         pb::make_node("MultiHeadLatentAttention", "com.microsoft", "mla_0",
                       {"q_act", "k_in", "past_kv", "seqlens_k", "total_sequence_length"},
                       {"output", "present_kv"},
                       {pb::make_attr_int("num_heads", 4),
                        pb::make_attr_int("v_head_size", 8),
                        pb::make_attr_int("v_offset", 0),
                        pb::make_attr_float("scale", 0.25f)})});
    auto model = read_onnx(core, onnx);
    auto [name, from_len] = FindBatchInput(model);
    EXPECT_EQ(name, "lengths");
    EXPECT_TRUE(from_len);
  }

  // 5. Broadened FindBatchInput: ReduceSum(mask_2d) - 1 -> seqlens_k, MatMul(h_in, W) -> query.
  {
    const auto onnx = pb::make_model(
        {pb::make_value_info("mask_2d", pb::kInt32, {-1, -1}),
         pb::make_value_info("h_in", pb::kFloat, {-1, -1, 16}),
         pb::make_value_info("k_in", pb::kFloat, {-1, -1, 12}),
         pb::make_value_info("past_kv", pb::kFloat, {-1, 1, -1, 12}),
         pb::make_value_info("total_sequence_length", pb::kInt32, {1})},
        {pb::make_value_info("output", pb::kFloat, {-1, -1, 32}),
         pb::make_value_info("present_kv", pb::kFloat, {-1, 1, -1, 12})},
        {pb::make_node("ReduceSum", "", "rsum", {"mask_2d", "axes_1"}, {"mask_sum"},
                       {pb::make_attr_int("keepdims", 0)}),
         pb::make_node("Sub", "", "sub_one", {"mask_sum", "one_i32"}, {"seqlens_k"}),
         pb::make_node("MatMul", "", "q_mm", {"h_in", "w_q"}, {"q_act"}),
         pb::make_node("MultiHeadLatentAttention", "com.microsoft", "mla_0",
                       {"q_act", "k_in", "past_kv", "seqlens_k", "total_sequence_length"},
                       {"output", "present_kv"},
                       {pb::make_attr_int("num_heads", 4),
                        pb::make_attr_int("v_head_size", 8),
                        pb::make_attr_int("v_offset", 0),
                        pb::make_attr_float("scale", 0.25f)})},
        {pb::make_initializer_i64("axes_1", {1}, {1}),
         pb::make_initializer_i32("one_i32", {}, {1}),
         pb::make_initializer_f32("w_q", {16, 48}, std::vector<float>(16 * 48, 0.01f))});
    auto model = read_onnx(core, onnx);
    auto [name, from_len] = FindBatchInput(model);
    EXPECT_EQ(name, "mask_2d");
    EXPECT_FALSE(from_len);
  }
}
#endif

// Regression #9 + #11: Batch-aware ChatHistoryCache for B=2 input_ids & inputs_embeds,
// multi-turn replay, and Rewind(index > 0) + next-step replay.
TEST(OvStatefulPatchUtilsTest, ChatHistoryCacheBatchedInputIdsAndRewind) {
  ChatHistoryCache cache;

  // First prefill: B=2, S=3
  const std::vector<int64_t> ids0{10, 11, 12, 20, 21, 22};
  const std::vector<int64_t> pos0{0, 1, 2, 0, 1, 2};
  cache.AppendStepInputIds(ids0.data(), 2, 3, pos0.data());
  EXPECT_EQ(cache.BatchSize(), 2u);
  EXPECT_EQ(cache.TokenCount(), 3u);
  EXPECT_FALSE(cache.NeedsReplay(3));  // First prefill must NOT falsely trigger replay!

  // Decode step: B=2, S=1
  const std::vector<int64_t> ids1{13, 23};
  const std::vector<int64_t> pos1{3, 3};
  cache.AppendStepInputIds(ids1.data(), 2, 1, pos1.data());
  EXPECT_EQ(cache.TokenCount(), 4u);
  EXPECT_FALSE(cache.NeedsReplay(1));
  EXPECT_EQ(cache.InputIds(), (std::vector<int64_t>{10, 11, 12, 13, 20, 21, 22, 23}));
  EXPECT_EQ(cache.PositionIds(), (std::vector<int64_t>{0, 1, 2, 3, 0, 1, 2, 3}));

  // Subsequent multi-turn prefill: B=2, S=2 -> triggers replay of full [2, 6]
  const std::vector<int64_t> ids2{14, 15, 24, 25};
  const std::vector<int64_t> pos2{4, 5, 4, 5};
  cache.AppendStepInputIds(ids2.data(), 2, 2, pos2.data());
  EXPECT_EQ(cache.TokenCount(), 6u);
  EXPECT_TRUE(cache.NeedsReplay(2));
  cache.ClearReplayRequired();
  EXPECT_EQ(cache.InputIds(), (std::vector<int64_t>{10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25}));

  // Rewind to index 2 -> keeps first 2 tokens per batch row and forces next step (even S=1) to replay!
  cache.Rewind(2, /*is_embeds=*/false, 0);
  EXPECT_EQ(cache.TokenCount(), 2u);
  EXPECT_EQ(cache.InputIds(), (std::vector<int64_t>{10, 11, 20, 21}));
  EXPECT_EQ(cache.PositionIds(), (std::vector<int64_t>{0, 1, 0, 1}));

  const std::vector<int64_t> ids3{99, 88};
  const std::vector<int64_t> pos3{2, 2};
  cache.AppendStepInputIds(ids3.data(), 2, 1, pos3.data());
  EXPECT_TRUE(cache.NeedsReplay(1));
  cache.ClearReplayRequired();
  EXPECT_EQ(cache.InputIds(), (std::vector<int64_t>{10, 11, 99, 20, 21, 88}));
  EXPECT_EQ(cache.PositionIds(), (std::vector<int64_t>{0, 1, 2, 0, 1, 2}));

  // Rewind to 0 resets completely and permits changing batch size.
  cache.Rewind(0, /*is_embeds=*/false, 0);
  EXPECT_EQ(cache.BatchSize(), 0u);
  EXPECT_EQ(cache.TokenCount(), 0u);
  const std::vector<int64_t> ids_b1{1, 2};
  cache.AppendStepInputIds(ids_b1.data(), 1, 2);
  EXPECT_EQ(cache.BatchSize(), 1u);
  EXPECT_EQ(cache.TokenCount(), 2u);
  EXPECT_FALSE(cache.NeedsReplay(2));
}

TEST(OvStatefulPatchUtilsTest, ChatHistoryCacheBatchedInputsEmbedsAndRewind) {
  ChatHistoryCache cache;
  constexpr size_t kHidden = 2;

  // B=2, S=2, H=2
  const std::vector<float> e0{1, 2, 3, 4, 10, 20, 30, 40};
  cache.AppendStepInputsEmbeds(e0.data(), 2, 2, kHidden);
  EXPECT_EQ(cache.BatchSize(), 2u);
  EXPECT_EQ(cache.TokenCount(), 2u);
  EXPECT_FALSE(cache.NeedsReplay(2));

  // Append S=1 decode
  const std::vector<float> e1{5, 6, 50, 60};
  cache.AppendStepInputsEmbeds(e1.data(), 2, 1, kHidden);
  EXPECT_EQ(cache.TokenCount(), 3u);
  EXPECT_EQ(cache.InputsEmbeds(), (std::vector<float>{1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60}));

  // Rewind to index 1
  cache.Rewind(1, /*is_embeds=*/true, kHidden);
  EXPECT_EQ(cache.TokenCount(), 1u);
  EXPECT_EQ(cache.InputsEmbeds(), (std::vector<float>{1, 2, 10, 20}));

  // Next decode triggers replay of [2, 2, 2]
  const std::vector<float> e2{7, 8, 70, 80};
  cache.AppendStepInputsEmbeds(e2.data(), 2, 1, kHidden);
  EXPECT_TRUE(cache.NeedsReplay(1));
  EXPECT_EQ(cache.InputsEmbeds(), (std::vector<float>{1, 2, 7, 8, 10, 20, 70, 80}));
}
