// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/opsets/opset13.hpp"
#include "openvino/runtime/core.hpp"
#include "ov_stateful_patch_utils.h"

namespace {

using namespace onnxruntime::openvino_ep;

std::shared_ptr<ov::Model> build_two_layer_kv_model(
    const ov::PartialShape& kv0_shape,
    const ov::PartialShape& kv1_shape,
    std::optional<int64_t> cap_layer1_seq = std::nullopt,
    bool static_passthrough = false) {
  const ov::Dimension batch_dim =
      (kv0_shape.rank().is_static() && kv0_shape.rank().get_length() > 0) ? kv0_shape[0] : ov::Dimension(1);
  auto input_ids = std::make_shared<ov::opset13::Parameter>(ov::element::i64, ov::PartialShape{batch_dim, -1});
  input_ids->set_friendly_name("input_ids");
  input_ids->output(0).get_tensor().add_names({"input_ids"});

  auto p0k = std::make_shared<ov::opset13::Parameter>(ov::element::f32, kv0_shape);
  p0k->set_friendly_name("past_key_values.0.key");
  p0k->output(0).get_tensor().add_names({"past_key_values.0.key"});

  auto p0v = std::make_shared<ov::opset13::Parameter>(ov::element::f32, kv0_shape);
  p0v->set_friendly_name("past_key_values.0.value");
  p0v->output(0).get_tensor().add_names({"past_key_values.0.value"});

  auto p1k = std::make_shared<ov::opset13::Parameter>(ov::element::f32, kv1_shape);
  p1k->set_friendly_name("past_key_values.1.key");
  p1k->output(0).get_tensor().add_names({"past_key_values.1.key"});

  auto p1v = std::make_shared<ov::opset13::Parameter>(ov::element::f32, kv1_shape);
  p1v->set_friendly_name("past_key_values.1.value");
  p1v->output(0).get_tensor().add_names({"past_key_values.1.value"});

  ov::ParameterVector params{input_ids, p0k, p0v, p1k, p1v};

  std::shared_ptr<ov::opset13::Parameter> new_kv;
  if (!static_passthrough && kv0_shape == kv1_shape && kv0_shape.rank().is_static() &&
      kv0_shape.rank().get_length() == 4 && kv0_shape[1].is_static() && kv0_shape[3].is_static() &&
      kv0_shape[2].is_dynamic()) {
    new_kv = std::make_shared<ov::opset13::Parameter>(
        ov::element::f32, ov::PartialShape{kv0_shape[0], kv0_shape[1], ov::Dimension::dynamic(), kv0_shape[3]});
    new_kv->set_friendly_name("new_kv");
    new_kv->output(0).get_tensor().add_names({"new_kv"});
    params.push_back(new_kv);
  }

  auto make_present = [&](const std::shared_ptr<ov::opset13::Parameter>& past,
                          const std::string& name,
                          std::optional<int64_t> cap_seq) {
    ov::Output<ov::Node> out = past->output(0);
    if (new_kv) {
      out = std::make_shared<ov::opset13::Concat>(ov::OutputVector{past->output(0), new_kv->output(0)}, 2)->output(0);
      if (cap_seq.has_value()) {
        auto start = ov::opset13::Constant::create(ov::element::i64, {1}, {0});
        auto stop = ov::opset13::Constant::create(ov::element::i64, {1}, {*cap_seq});
        auto step = ov::opset13::Constant::create(ov::element::i64, {1}, {1});
        auto axes = ov::opset13::Constant::create(ov::element::i64, {1}, {2});
        out = std::make_shared<ov::opset13::Slice>(out, start, stop, step, axes)->output(0);
      }
    } else {
      auto zero = ov::opset13::Constant::create(ov::element::f32, {}, {0.0f});
      out = std::make_shared<ov::opset13::Add>(out, zero)->output(0);
    }
    auto res = std::make_shared<ov::opset13::Result>(out);
    res->output(0).get_tensor().add_names({name});
    return res;
  };

  auto ids_f32 = std::make_shared<ov::opset13::Convert>(input_ids, ov::element::f32);
  auto ids_sum = std::make_shared<ov::opset13::ReduceSum>(
      ids_f32, ov::opset13::Constant::create(ov::element::i64, {1}, {1}), true);
  auto logits = std::make_shared<ov::opset13::Result>(ids_sum);
  logits->output(0).get_tensor().add_names({"logits"});

  return std::make_shared<ov::Model>(
      ov::ResultVector{logits,
                       make_present(p0k, "present.0.key", std::nullopt),
                       make_present(p0v, "present.0.value", std::nullopt),
                       make_present(p1k, "present.1.key", cap_layer1_seq),
                       make_present(p1v, "present.1.value", cap_layer1_seq)},
      params,
      "kv_reorder_test");
}

void set_reorder_tensors(ov::InferRequest& req,
                         size_t batch,
                         size_t heads,
                         size_t head_dim,
                         const std::vector<int32_t>& src,
                         const std::vector<int32_t>& dst) {
  if (src.empty()) {
    req.set_tensor("src_idx", ov::Tensor(ov::element::i32, {0}));
    req.set_tensor("dst_idx", ov::Tensor(ov::element::i32, {batch, heads, 0, head_dim}));
    return;
  }
  size_t runtime_batch = 1;
  ASSERT_EQ(ValidateKVCacheReorderStates(req, heads, head_dim, src, dst, runtime_batch), std::nullopt);
  ov::Tensor src_t(ov::element::i32, {src.size()});
  std::copy(src.begin(), src.end(), src_t.data<int32_t>());
  req.set_tensor("src_idx", src_t);
  ov::Tensor dst_t(ov::element::i32, {batch, heads, dst.size(), head_dim});
  auto* p = dst_t.data<int32_t>();
  for (size_t b = 0; b < batch; ++b) {
    for (size_t h = 0; h < heads; ++h) {
      for (size_t i = 0; i < dst.size(); ++i) {
        std::fill_n(p + ((b * heads + h) * dst.size() + i) * head_dim, head_dim, dst[i]);
      }
    }
  }
  req.set_tensor("dst_idx", dst_t);
}

ov::Tensor make_i64_ids(size_t batch, size_t seq) {
  ov::Tensor t(ov::element::i64, {batch, seq});
  std::fill_n(t.data<int64_t>(), t.get_size(), int64_t{1});
  return t;
}

ov::Tensor make_sequential_kv(size_t batch, size_t heads, size_t seq, size_t head_dim, float base_val) {
  ov::Tensor t(ov::element::f32, {batch, heads, seq, head_dim});
  auto* ptr = t.data<float>();
  for (size_t b = 0; b < batch; ++b) {
    for (size_t h = 0; h < heads; ++h) {
      for (size_t s = 0; s < seq; ++s) {
        std::fill_n(ptr + ((b * heads + h) * seq + s) * head_dim,
                    head_dim,
                    base_val + static_cast<float>(b * 100 + h * 10 + s));
      }
    }
  }
  return t;
}

}  // namespace

TEST(StatefulKVReorder, CompileTimeGuardsAcceptHomogeneousAndRejectHeterogeneous) {
  auto sym_dim = []() {
    ov::Dimension d = ov::Dimension::dynamic();
    d.set_symbol(std::make_shared<ov::Symbol>());
    return d;
  };
  const ov::Dimension dyn = ov::Dimension::dynamic();

  // Accepted homogeneous cases: all-absent seq symbols, dynamic batch+seq, shared seq symbol, static capacity.
  for (const auto& shape : std::vector<ov::PartialShape>{
           {1, 2, dyn, 8},
           {dyn, 2, dyn, 8},
           {1, 2, sym_dim(), 8},
           {1, 2, 4, 8},
       }) {
    auto model = build_two_layer_kv_model(shape, shape, std::nullopt, shape[2].is_static());
    PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
    EXPECT_TRUE(ModelHasInputOutputNames(model, "src_idx")) << shape;
    EXPECT_TRUE(ModelHasInputOutputNames(model, "dst_idx")) << shape;
    EXPECT_FALSE(ModelHasInputOutputNames(model, "beam_idx")) << shape;
  }

  // Rejected heterogeneous or invalid cases.
  for (const auto& [s0, s1] : std::vector<std::pair<ov::PartialShape, ov::PartialShape>>{
           {{1, 2, sym_dim(), 8}, {1, 2, sym_dim(), 8}},
           {{1, 2, sym_dim(), 8}, {1, 2, dyn, 8}},
           {{sym_dim(), 2, dyn, 8}, {sym_dim(), 2, dyn, 8}},
           {{sym_dim(), 2, dyn, 8}, {dyn, 2, dyn, 8}},
           {{1, dyn, 8}, {1, dyn, 8}},
           {{1, dyn, dyn, 8}, {1, dyn, dyn, 8}},
           {{1, 2, dyn, dyn}, {1, 2, dyn, dyn}},
           {{1, 2, dyn, 8}, {1, 4, dyn, 8}},
           {{1, 2, dyn, 8}, {1, 2, dyn, 16}},
           {{1, 2, 4, 8}, {1, 2, 8, 8}},
           {{1, 2, 4, 8}, {1, 2, dyn, 8}},
       }) {
    auto model = build_two_layer_kv_model(s0, s1, std::nullopt, s0[2].is_static());
    PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
    EXPECT_FALSE(ModelHasInputOutputNames(model, "src_idx")) << s0 << " vs " << s1;
    EXPECT_FALSE(ModelHasInputOutputNames(model, "dst_idx")) << s0 << " vs " << s1;
    EXPECT_TRUE(ModelHasInputOutputNames(model, "beam_idx")) << s0 << " vs " << s1;
  }
}

TEST(StatefulKVReorder, AllAbsentDynamicAndMultiBatchCpuReorder) {
  {
    const ov::PartialShape kv_shape{1, 2, ov::Dimension::dynamic(), 8};
    auto model = build_two_layer_kv_model(kv_shape, kv_shape);
    PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
    ASSERT_TRUE(ModelHasInputOutputNames(model, "src_idx"));
    ASSERT_TRUE(ModelHasInputOutputNames(model, "dst_idx"));

    ov::Core core;
    auto req = core.compile_model(model, "CPU").create_infer_request();

    set_reorder_tensors(req, 1, 2, 8, {}, {});
    req.set_tensor("input_ids", make_i64_ids(1, 3));
    req.set_tensor("new_kv", make_sequential_kv(1, 2, 3, 8, 1.0f));
    req.infer();

    set_reorder_tensors(req, 1, 2, 8, {}, {});
    req.set_tensor("input_ids", make_i64_ids(1, 1));
    req.set_tensor("new_kv", make_sequential_kv(1, 2, 1, 8, 4.0f));
    req.infer();

    set_reorder_tensors(req, 1, 2, 8, {3, 1}, {0, 1});
    req.set_tensor("input_ids", make_i64_ids(1, 1));
    req.set_tensor("new_kv", make_sequential_kv(1, 2, 1, 8, 5.0f));
    req.infer();

    auto states = req.query_state();
    ASSERT_EQ(states.size(), 4u);
    auto state_t = states[0].get_state();
    ASSERT_EQ(state_t.get_shape(), (ov::Shape{1, 2, 5, 8}));
    const float* data = state_t.data<float>();
    EXPECT_FLOAT_EQ(data[0 * 8], 4.0f);
    EXPECT_FLOAT_EQ(data[1 * 8], 2.0f);
    EXPECT_FLOAT_EQ(data[4 * 8], 5.0f);
  }

  // Dynamic batch + dynamic seq (all symbols absent) with multi-batch B=2 reorder.
  {
    const ov::PartialShape kv_shape{ov::Dimension::dynamic(), 2, ov::Dimension::dynamic(), 8};
    auto model = build_two_layer_kv_model(kv_shape, kv_shape);
    PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
    ASSERT_TRUE(ModelHasInputOutputNames(model, "src_idx"));
    ASSERT_TRUE(ModelHasInputOutputNames(model, "dst_idx"));

    ov::Core core;
    auto req = core.compile_model(model, "CPU").create_infer_request();
    for (auto& state : req.query_state()) {
      state.set_state(ov::Tensor(ov::element::f32, {2, 2, 0, 8}));
    }

    set_reorder_tensors(req, 1, 2, 8, {}, {});
    req.set_tensor("input_ids", make_i64_ids(2, 3));
    req.set_tensor("new_kv", make_sequential_kv(2, 2, 3, 8, 1.0f));
    req.infer();

    set_reorder_tensors(req, 1, 2, 8, {2, 0}, {0, 1});
    req.set_tensor("input_ids", make_i64_ids(2, 1));
    req.set_tensor("new_kv", make_sequential_kv(2, 2, 1, 8, 5.0f));
    req.infer();

    auto states = req.query_state();
    ASSERT_EQ(states.size(), 4u);
    auto state_t = states[0].get_state();
    ASSERT_EQ(state_t.get_shape(), (ov::Shape{2, 2, 4, 8}));
    const float* data = state_t.data<float>();
    const size_t b1_offset = 1 * 2 * 4 * 8;
    EXPECT_FLOAT_EQ(data[b1_offset + 0 * 8], 103.0f);
    EXPECT_FLOAT_EQ(data[b1_offset + 1 * 8], 101.0f);
  }
}

TEST(StatefulKVReorder, HomogeneousStaticCapacityEmptyAndPartialReorder) {
  const ov::PartialShape kv_shape{1, 2, 4, 8};
  auto model = build_two_layer_kv_model(kv_shape, kv_shape, std::nullopt, /*static_passthrough=*/true);
  PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
  ASSERT_TRUE(ModelHasInputOutputNames(model, "src_idx"));
  ASSERT_TRUE(ModelHasInputOutputNames(model, "dst_idx"));

  ov::Core core;
  auto req = core.compile_model(model, "CPU").create_infer_request();
  for (auto& state : req.query_state()) {
    state.set_state(make_sequential_kv(1, 2, 4, 8, 10.0f));
  }

  // Empty reorder (0 indices) and partial reorder (2 of 4 slots) must both succeed on static capacity.
  set_reorder_tensors(req, 1, 2, 8, {}, {});
  req.set_tensor("input_ids", make_i64_ids(1, 1));
  req.infer();

  set_reorder_tensors(req, 1, 2, 8, {3, 1}, {0, 1});
  req.set_tensor("input_ids", make_i64_ids(1, 1));
  req.infer();

  auto states = req.query_state();
  auto state_t = states[0].get_state();
  const float* data = state_t.data<float>();
  EXPECT_FLOAT_EQ(data[0 * 8], 13.0f);
  EXPECT_FLOAT_EQ(data[1 * 8], 11.0f);
}

TEST(StatefulKVReorder, RuntimeHeterogeneousSeqLenAndBoundsRejected) {
  const ov::PartialShape kv_shape{1, 2, ov::Dimension::dynamic(), 8};
  auto model = build_two_layer_kv_model(kv_shape, kv_shape, /*cap_layer1_seq=*/2);
  PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
  ASSERT_TRUE(ModelHasInputOutputNames(model, "src_idx"));

  ov::Core core;
  auto req = core.compile_model(model, "CPU").create_infer_request();
  size_t batch = 0;

  // Empty cache (seq_len = 0) before any inference rejects reorder.
  EXPECT_TRUE(ValidateKVCacheReorderStates(req, 2, 8, {0}, {0}, batch).has_value());

  // Normal prefill + decode succeed without runtime state inspection; layer 0 reaches seq=4 while layer 1 caps at 2.
  set_reorder_tensors(req, 1, 2, 8, {}, {});
  req.set_tensor("input_ids", make_i64_ids(1, 3));
  req.set_tensor("new_kv", make_sequential_kv(1, 2, 3, 8, 1.0f));
  req.infer();

  set_reorder_tensors(req, 1, 2, 8, {}, {});
  req.set_tensor("input_ids", make_i64_ids(1, 1));
  req.set_tensor("new_kv", make_sequential_kv(1, 2, 1, 8, 4.0f));
  req.infer();

  auto err = ValidateKVCacheReorderStates(req, 2, 8, {0, 1}, {0, 1}, batch);
  ASSERT_TRUE(err.has_value());
  EXPECT_NE(err->find("matching runtime sequence length"), std::string::npos) << *err;

  // Negative, mismatched-count, and out-of-bounds indices are rejected.
  EXPECT_TRUE(ValidateKVCacheReorderStates(req, 2, 8, {-1}, {0}, batch).has_value());
  EXPECT_TRUE(ValidateKVCacheReorderStates(req, 2, 8, {0, 1}, {0}, batch).has_value());
  EXPECT_TRUE(ValidateKVCacheReorderStates(req, 2, 8, {2}, {0}, batch).has_value());
}
