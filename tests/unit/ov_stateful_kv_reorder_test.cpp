// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/core/symbol.hpp"
#include "openvino/op/util/scatter_elements_update_base.hpp"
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

void expect_direct_dst_idx_scatter(const std::shared_ptr<ov::Model>& model) {
  size_t scatter_count = 0;
  for (const auto& op : model->get_ops()) {
    if (ov::is_type<ov::op::util::ScatterElementsUpdateBase>(op)) {
      ++scatter_count;
      auto dst_node = op->input_value(1).get_node_shared_ptr();
      ASSERT_NE(dst_node, nullptr);
      EXPECT_TRUE(ov::is_type<ov::op::v0::Parameter>(dst_node))
          << "Expected dst_idx Parameter directly on ScatterElementsUpdate input 1, got "
          << dst_node->get_type_name();
      EXPECT_EQ(dst_node->get_friendly_name(), "dst_idx");
    }
  }
  EXPECT_EQ(scatter_count, 4u);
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
    expect_direct_dst_idx_scatter(model);
  }

  // Unified distinct ov::Symbol instances (ov::symbol::set_equal) on batch or seq dims must be accepted.
  {
    auto b0 = std::make_shared<ov::Symbol>();
    auto b1 = std::make_shared<ov::Symbol>();
    ov::symbol::set_equal(b0, b1);
    ov::Dimension d_b0 = ov::Dimension::dynamic();
    ov::Dimension d_b1 = ov::Dimension::dynamic();
    d_b0.set_symbol(b0);
    d_b1.set_symbol(b1);

    auto s0 = std::make_shared<ov::Symbol>();
    auto s1 = std::make_shared<ov::Symbol>();
    ov::symbol::set_equal(s0, s1);
    ov::Dimension d_s0 = ov::Dimension::dynamic();
    ov::Dimension d_s1 = ov::Dimension::dynamic();
    d_s0.set_symbol(s0);
    d_s1.set_symbol(s1);

    auto model = build_two_layer_kv_model({d_b0, 2, d_s0, 8}, {d_b1, 2, d_s1, 8}, std::nullopt, /*static_passthrough=*/true);
    PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
    EXPECT_TRUE(ModelHasInputOutputNames(model, "src_idx"));
    EXPECT_TRUE(ModelHasInputOutputNames(model, "dst_idx"));
    EXPECT_FALSE(ModelHasInputOutputNames(model, "beam_idx"));
    expect_direct_dst_idx_scatter(model);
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
    auto model = build_two_layer_kv_model(s0, s1, std::nullopt, /*static_passthrough=*/true);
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

    set_reorder_tensors(req, 2, 2, 8, {}, {});
    req.set_tensor("input_ids", make_i64_ids(2, 3));
    req.set_tensor("new_kv", make_sequential_kv(2, 2, 3, 8, 1.0f));
    req.infer();

    set_reorder_tensors(req, 2, 2, 8, {2, 0}, {0, 1});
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

TEST(StatefulKVReorder, NonBnsdConsumersDeclineReorderWhileConvertConcatAccepts) {
  auto build_custom_v_consumer = [](const ov::PartialShape& kv_shape,
                                    const std::function<ov::Output<ov::Node>(const ov::Output<ov::Node>&)>& make_v_out) {
    auto input_ids = std::make_shared<ov::opset13::Parameter>(ov::element::i64, ov::PartialShape{1, -1});
    input_ids->set_friendly_name("input_ids");
    input_ids->output(0).get_tensor().add_names({"input_ids"});

    auto pk = std::make_shared<ov::opset13::Parameter>(ov::element::f32, kv_shape);
    pk->set_friendly_name("past_key_values.0.key");
    pk->output(0).get_tensor().add_names({"past_key_values.0.key"});

    auto pv = std::make_shared<ov::opset13::Parameter>(ov::element::f32, kv_shape);
    pv->set_friendly_name("past_key_values.0.value");
    pv->output(0).get_tensor().add_names({"past_key_values.0.value"});

    auto zero = ov::opset13::Constant::create(ov::element::f32, {}, {0.0f});
    auto pk_res = std::make_shared<ov::opset13::Result>(std::make_shared<ov::opset13::Add>(pk, zero));
    pk_res->output(0).get_tensor().add_names({"present.0.key"});

    auto pv_res = std::make_shared<ov::opset13::Result>(make_v_out(pv->output(0)));
    pv_res->output(0).get_tensor().add_names({"present.0.value"});

    auto ids_f32 = std::make_shared<ov::opset13::Convert>(input_ids, ov::element::f32);
    auto logits = std::make_shared<ov::opset13::Result>(ids_f32);
    logits->output(0).get_tensor().add_names({"logits"});

    return std::make_shared<ov::Model>(ov::ResultVector{logits, pk_res, pv_res},
                                       ov::ParameterVector{input_ids, pk, pv},
                                       "layout_consumer_test");
  };

  // Square transposed V ([1, 2, 4, 4] with S==D and Transpose(0, 1, 3, 2)) must decline reorder.
  {
    auto model = build_custom_v_consumer({1, 2, 4, 4}, [](const ov::Output<ov::Node>& v) {
      auto order = ov::opset13::Constant::create(ov::element::i64, {4}, {0, 1, 3, 2});
      auto t = std::make_shared<ov::opset13::Transpose>(v, order);
      return std::make_shared<ov::opset13::Transpose>(t, order)->output(0);
    });
    PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
    EXPECT_FALSE(ModelHasInputOutputNames(model, "src_idx"));
    EXPECT_TRUE(ModelHasInputOutputNames(model, "beam_idx"));
  }

  // Non-square transposed V via Convert -> Transpose(0, 1, 3, 2) must decline reorder.
  {
    auto model = build_custom_v_consumer({1, 2, 8, 4}, [](const ov::Output<ov::Node>& v) {
      auto conv = std::make_shared<ov::opset13::Convert>(v, ov::element::f16);
      auto order = ov::opset13::Constant::create(ov::element::i64, {4}, {0, 1, 3, 2});
      auto t = std::make_shared<ov::opset13::Transpose>(conv, order);
      auto back = std::make_shared<ov::opset13::Transpose>(t, order);
      return std::make_shared<ov::opset13::Convert>(back, ov::element::f32)->output(0);
    });
    PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
    EXPECT_FALSE(ModelHasInputOutputNames(model, "src_idx"));
    EXPECT_TRUE(ModelHasInputOutputNames(model, "beam_idx"));
  }

  // BSND cache ([1, 4, 2, 8] with Transpose(0, 2, 1, 3)) must decline reorder.
  {
    auto model = build_custom_v_consumer({1, 4, 2, 8}, [](const ov::Output<ov::Node>& v) {
      auto to_bnsd = ov::opset13::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});
      auto t = std::make_shared<ov::opset13::Transpose>(v, to_bnsd);
      return std::make_shared<ov::opset13::Transpose>(t, to_bnsd)->output(0);
    });
    PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
    EXPECT_FALSE(ModelHasInputOutputNames(model, "src_idx"));
    EXPECT_TRUE(ModelHasInputOutputNames(model, "beam_idx"));
  }

  // Non-axis-2 Concat(axis=3) must decline reorder.
  {
    auto model = build_custom_v_consumer({1, 2, 8, 4}, [](const ov::Output<ov::Node>& v) {
      auto zeros = ov::opset13::Constant::create(ov::element::f32, {1, 2, 8, 0}, {});
      return std::make_shared<ov::opset13::Concat>(ov::OutputVector{v, zeros}, 3)->output(0);
    });
    PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
    EXPECT_FALSE(ModelHasInputOutputNames(model, "src_idx"));
    EXPECT_TRUE(ModelHasInputOutputNames(model, "beam_idx"));
  }

  // Reshape on KV parameter must decline reorder.
  {
    auto model = build_custom_v_consumer({1, 2, 4, 8}, [](const ov::Output<ov::Node>& v) {
      auto flat_shape = ov::opset13::Constant::create(ov::element::i64, {3}, {2, 4, 8});
      auto orig_shape = ov::opset13::Constant::create(ov::element::i64, {4}, {1, 2, 4, 8});
      auto r1 = std::make_shared<ov::opset13::Reshape>(v, flat_shape, false);
      return std::make_shared<ov::opset13::Reshape>(r1, orig_shape, false)->output(0);
    });
    PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
    EXPECT_FALSE(ModelHasInputOutputNames(model, "src_idx"));
    EXPECT_TRUE(ModelHasInputOutputNames(model, "beam_idx"));
  }

  // Convert -> Concat(axis=2) preserves BNSD layout and must accept reorder.
  {
    auto model = build_custom_v_consumer({1, 2, ov::Dimension::dynamic(), 8}, [](const ov::Output<ov::Node>& v) {
      auto conv = std::make_shared<ov::opset13::Convert>(v, ov::element::f16);
      auto zeros = ov::opset13::Constant::create(ov::element::f16, {1, 2, 0, 8}, {});
      auto cat = std::make_shared<ov::opset13::Concat>(ov::OutputVector{conv, zeros}, 2);
      return std::make_shared<ov::opset13::Convert>(cat, ov::element::f32)->output(0);
    });
    PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
    EXPECT_TRUE(ModelHasInputOutputNames(model, "src_idx"));
    EXPECT_TRUE(ModelHasInputOutputNames(model, "dst_idx"));
    EXPECT_FALSE(ModelHasInputOutputNames(model, "beam_idx"));
  }
}

TEST(StatefulKVReorder, DuplicateDstRejectedWhileDuplicateSrcAllowed) {
  const ov::PartialShape kv_shape{1, 2, ov::Dimension::dynamic(), 8};
  auto model = build_two_layer_kv_model(kv_shape, kv_shape);
  PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
  ASSERT_TRUE(ModelHasInputOutputNames(model, "src_idx"));

  ov::Core core;
  auto req = core.compile_model(model, "CPU").create_infer_request();

  set_reorder_tensors(req, 1, 2, 8, {}, {});
  req.set_tensor("input_ids", make_i64_ids(1, 3));
  req.set_tensor("new_kv", make_sequential_kv(1, 2, 3, 8, 1.0f));
  req.infer();

  size_t batch = 0;
  auto dup_dst_err = ValidateKVCacheReorderStates(req, 2, 8, {0, 1}, {0, 0}, batch);
  ASSERT_TRUE(dup_dst_err.has_value());
  EXPECT_NE(dup_dst_err->find("unique"), std::string::npos) << *dup_dst_err;

  // Duplicate src with distinct dst is well-defined and must execute cleanly.
  EXPECT_EQ(ValidateKVCacheReorderStates(req, 2, 8, {0, 0}, {1, 2}, batch), std::nullopt);
  EXPECT_EQ(batch, 1u);

  set_reorder_tensors(req, 1, 2, 8, {0, 0}, {1, 2});
  req.set_tensor("input_ids", make_i64_ids(1, 1));
  req.set_tensor("new_kv", make_sequential_kv(1, 2, 1, 8, 9.0f));
  req.infer();

  auto states = req.query_state();
  auto state_t = states[0].get_state();
  ASSERT_EQ(state_t.get_shape(), (ov::Shape{1, 2, 4, 8}));
  const float* data = state_t.data<float>();
  EXPECT_FLOAT_EQ(data[0 * 8], 1.0f);
  EXPECT_FLOAT_EQ(data[1 * 8], 1.0f);
  EXPECT_FLOAT_EQ(data[2 * 8], 1.0f);
  EXPECT_FLOAT_EQ(data[3 * 8], 9.0f);
}

TEST(StatefulKVReorder, AuxiliaryNonKVStateIgnoredWhenScopedToReorderKVStates) {
  const ov::PartialShape kv_shape{1, 2, ov::Dimension::dynamic(), 8};
  auto model = build_two_layer_kv_model(kv_shape, kv_shape);
  PatchStatefulDecoder(model, /*should_add_kvcache_reorder=*/true);
  ASSERT_TRUE(ModelHasInputOutputNames(model, "src_idx"));

  // Add an auxiliary rank-1 integer state ("position_counter") unrelated to KV reorder.
  auto pos_var = std::make_shared<ov::op::util::Variable>(
      ov::op::util::VariableInfo{ov::PartialShape{1}, ov::element::i32, "position_counter"});
  auto pos_init = ov::opset13::Constant::create(ov::element::i32, {1}, {0});
  auto pos_read = std::make_shared<ov::opset13::ReadValue>(pos_init, pos_var);
  auto pos_one = ov::opset13::Constant::create(ov::element::i32, {1}, {1});
  auto pos_next = std::make_shared<ov::opset13::Add>(pos_read, pos_one);
  auto pos_assign = std::make_shared<ov::opset13::Assign>(pos_next, pos_var);
  model->add_variables({pos_var});
  model->add_sinks({pos_assign});
  model->validate_nodes_and_infer_types();

  bool all_have_init = true;
  const auto kv_var_ids = CollectReorderKVVariableIds(model, &all_have_init);
  EXPECT_EQ(kv_var_ids.size(), 4u);
  EXPECT_EQ(kv_var_ids.count("position_counter"), 0u);
  EXPECT_FALSE(all_have_init);

  ov::Core core;
  auto req = core.compile_model(model, "CPU").create_infer_request();
  set_reorder_tensors(req, 1, 2, 8, {}, {});
  req.set_tensor("input_ids", make_i64_ids(1, 3));
  req.set_tensor("new_kv", make_sequential_kv(1, 2, 3, 8, 1.0f));
  req.infer();

  size_t batch = 0;
  // Unscoped validate-all fallback rejects the rank-1 auxiliary state.
  EXPECT_TRUE(ValidateKVCacheReorderStates(req, 2, 8, {2, 0}, {0, 1}, batch, nullptr).has_value());
  // Scoped validation ignores the auxiliary state and accepts the 4 participating KV states.
  EXPECT_EQ(ValidateKVCacheReorderStates(req, 2, 8, {2, 0}, {0, 1}, batch, &kv_var_ids), std::nullopt);
  EXPECT_EQ(batch, 1u);

  // An incompatible participating KV state must still be rejected even when scoped.
  for (auto& state : req.query_state()) {
    if (kv_var_ids.count(state.get_name()) > 0) {
      state.set_state(make_sequential_kv(1, 2, 2, 8, 1.0f));
      break;
    }
  }
  auto mismatch_err = ValidateKVCacheReorderStates(req, 2, 8, {1, 0}, {0, 1}, batch, &kv_var_ids);
  ASSERT_TRUE(mismatch_err.has_value());
  EXPECT_NE(mismatch_err->find("matching runtime sequence length"), std::string::npos) << *mismatch_err;
}

TEST(StatefulKVReorder, ChatHistoryCacheMultiBatchAndReplayPrecheck) {
  // Multi-batch input_ids + position_ids: B=2 prefill [2, 3], decode [2, 1], second prefill [2, 2].
  {
    StatefulChatHistoryCache cache;
    cache.Configure(/*is_embeds=*/false, /*embeds_hidden_size=*/0, /*has_position_ids=*/true);

    auto make_ids = [](size_t b, size_t s, const std::vector<int64_t>& vals) {
      ov::Tensor t(ov::element::i64, {b, s});
      std::copy(vals.begin(), vals.end(), t.data<int64_t>());
      return t;
    };

    // Initial B=2 prefill must NOT falsely trigger replay (regression for B*S vs S bug).
    bool will_replay = true;
    auto ids1 = make_ids(2, 3, {1, 2, 3, 10, 20, 30});
    auto pos1 = make_ids(2, 3, {0, 1, 2, 0, 1, 2});
    ASSERT_EQ(cache.InspectStep(ids1, &pos1, will_replay), std::nullopt);
    EXPECT_FALSE(will_replay);
    cache.AppendStep(ids1, &pos1);
    EXPECT_EQ(cache.CachedBatchSize(), 2u);
    EXPECT_EQ(cache.CachedSeqLen(), 3u);

    // Decode B=2, S=1 must NOT trigger replay.
    auto ids2 = make_ids(2, 1, {4, 40});
    auto pos2 = make_ids(2, 1, {3, 3});
    ASSERT_EQ(cache.InspectStep(ids2, &pos2, will_replay), std::nullopt);
    EXPECT_FALSE(will_replay);
    cache.AppendStep(ids2, &pos2);
    EXPECT_EQ(cache.CachedSeqLen(), 4u);

    // Subsequent multi-token call B=2, S=2 detects replay BEFORE mutating cache (allows clean reorder rejection).
    auto ids3 = make_ids(2, 2, {5, 6, 50, 60});
    auto pos3 = make_ids(2, 2, {4, 5, 4, 5});
    ASSERT_EQ(cache.InspectStep(ids3, &pos3, will_replay), std::nullopt);
    EXPECT_TRUE(will_replay);
    EXPECT_EQ(cache.CachedSeqLen(), 4u);  // Unmutated by InspectStep.

    // Batch mismatch must fail without mutating cache.
    auto bad_ids = make_ids(1, 1, {9});
    auto bad_pos = make_ids(1, 1, {4});
    EXPECT_TRUE(cache.InspectStep(bad_ids, &bad_pos, will_replay).has_value());
    EXPECT_EQ(cache.CachedSeqLen(), 4u);

    // Normal replay (no pending reorder) appends per row and builds [2, 6] tensors.
    cache.AppendStep(ids3, &pos3);
    auto replay_ids = cache.BuildPrimaryReplayTensor(ov::element::i64);
    ASSERT_EQ(replay_ids.get_shape(), (ov::Shape{2, 6}));
    const std::vector<int64_t> expected_ids{1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60};
    EXPECT_EQ(std::vector<int64_t>(replay_ids.data<int64_t>(), replay_ids.data<int64_t>() + 12), expected_ids);

    auto replay_pos = cache.BuildPositionIdsReplayTensor(ov::element::i64);
    ASSERT_EQ(replay_pos.get_shape(), (ov::Shape{2, 6}));
    const std::vector<int64_t> expected_pos{0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5};
    EXPECT_EQ(std::vector<int64_t>(replay_pos.data<int64_t>(), replay_pos.data<int64_t>() + 12), expected_pos);

    // Rewind(2) trims each row to 2 tokens; Rewind(0) clears batch tracking.
    ASSERT_EQ(cache.Rewind(2), std::nullopt);
    EXPECT_EQ(cache.CachedBatchSize(), 2u);
    EXPECT_EQ(cache.CachedSeqLen(), 2u);
    ASSERT_EQ(cache.Rewind(0), std::nullopt);
    EXPECT_EQ(cache.CachedBatchSize(), 0u);
    EXPECT_EQ(cache.CachedSeqLen(), 0u);
  }

  // Multi-batch inputs_embeds [2, S, 4] prefill + decode + replay.
  {
    StatefulChatHistoryCache cache;
    cache.Configure(/*is_embeds=*/true, /*embeds_hidden_size=*/4, /*has_position_ids=*/false);

    auto make_embeds = [](size_t b, size_t s, float base) {
      ov::Tensor t(ov::element::f32, {b, s, 4});
      auto* p = t.data<float>();
      for (size_t bi = 0; bi < b; ++bi) {
        for (size_t si = 0; si < s; ++si) {
          std::fill_n(p + (bi * s + si) * 4, 4, base + static_cast<float>(bi * 100 + si));
        }
      }
      return t;
    };

    bool will_replay = true;
    auto e1 = make_embeds(2, 3, 1.0f);
    ASSERT_EQ(cache.InspectStep(e1, nullptr, will_replay), std::nullopt);
    EXPECT_FALSE(will_replay);
    cache.AppendStep(e1, nullptr);

    auto e2 = make_embeds(2, 2, 10.0f);
    ASSERT_EQ(cache.InspectStep(e2, nullptr, will_replay), std::nullopt);
    EXPECT_TRUE(will_replay);
    cache.AppendStep(e2, nullptr);

    auto replay = cache.BuildPrimaryReplayTensor(ov::element::f32);
    ASSERT_EQ(replay.get_shape(), (ov::Shape{2, 5, 4}));
    const float* p = replay.data<float>();
    EXPECT_FLOAT_EQ(p[(0 * 5 + 0) * 4], 1.0f);
    EXPECT_FLOAT_EQ(p[(0 * 5 + 3) * 4], 10.0f);
    EXPECT_FLOAT_EQ(p[(1 * 5 + 0) * 4], 101.0f);
    EXPECT_FLOAT_EQ(p[(1 * 5 + 4) * 4], 111.0f);
  }
}
