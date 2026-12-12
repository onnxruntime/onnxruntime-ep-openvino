// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "ov_utils.h"
#include "ov_stateful_patch_utils.h"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/op/util/binary_elementwise_arithmetic.hpp"
#include "openvino/op/util/unary_elementwise_arithmetic.hpp"
#include "openvino/runtime/compiled_model.hpp"

namespace onnxruntime {
namespace openvino_ep {

static std::string PickDeterministicTensorName(const ov::Output<const ov::Node>& port) {
  const auto& names = port.get_names();
  if (names.empty()) {
    return {};
  }
  const std::string friendly = port.get_node()->get_friendly_name();
  if (names.contains(friendly)) {
    return friendly;
  }
  return *std::min_element(names.begin(), names.end());
}

static std::vector<std::string> SortedTensorNames(const ov::Output<const ov::Node>& port) {
  const auto& names = port.get_names();
  std::vector<std::string> sorted(names.begin(), names.end());
  std::sort(sorted.begin(), sorted.end());
  return sorted;
}

void LogBasicModelInfo(const std::shared_ptr<const ov::Model>& model) {
  std::cout << "Model Name: " << model->get_friendly_name() << std::endl;

  // Log detailed information about model inputs and outputs
  auto inputs = model->inputs();
  auto outputs = model->outputs();

  std::cout << "\tInputs: " << std::endl;
  for (const ov::Output<const ov::Node>& input : inputs) {
    const std::string name = PickDeterministicTensorName(input);
    const ov::element::Type type = input.get_element_type();
    const ov::PartialShape shape = input.get_partial_shape();
    const ov::Layout layout = ov::layout::get_layout(input);

    std::cout << "\t\t" << name << ", " << type << ", " << shape << ", " << layout.to_string() << std::endl;
  }

  std::cout << "\tOutputs: " << std::endl;
  for (const ov::Output<const ov::Node>& output : outputs) {
    const std::string name = PickDeterministicTensorName(output);
    const ov::element::Type type = output.get_element_type();
    const ov::PartialShape shape = output.get_partial_shape();
    const ov::Layout layout = ov::layout::get_layout(output);

    std::cout << "\t\t" << name << ", " << type << ", " << shape << ", " << layout.to_string() << std::endl;
  }

  return;
}

bool ModelHasInputOutputNames(std::shared_ptr<ov::Model> model, const std::string& name_to_match) {
  for (const ov::Output<ov::Node>& input : model->inputs()) {
    auto& names = input.get_names();

    for (auto& name : names) {
      if (name == name_to_match) {
        return true;
      }
    }
  }

  for (const ov::Output<ov::Node>& output : model->outputs()) {
    auto& names = output.get_names();
    for (auto& name : names) {
      if (name == name_to_match) {
        return true;
      }
    }
  }

  return false;
}

static bool IsBatchAxis0PreservingUnary(const std::shared_ptr<const ov::Node>& node) {
  return ov::is_type<ov::op::v0::Convert>(node) ||
         ov::is_type<ov::op::util::UnaryElementwiseArithmetic>(node) ||
         ov::is_type<ov::op::v0::Relu>(node) ||
         ov::is_type<ov::op::v0::Gelu>(node) ||
         ov::is_type<ov::op::v7::Gelu>(node) ||
         ov::is_type<ov::op::v4::Swish>(node) ||
         ov::is_type<ov::op::v0::Clamp>(node) ||
         ov::is_type<ov::op::v0::Elu>(node) ||
         ov::is_type<ov::op::v0::PRelu>(node) ||
         ov::is_type<ov::op::v0::MVN>(node) ||
         ov::is_type<ov::op::v6::MVN>(node) ||
         std::string_view(node->get_type_name()) == "RMS";
}

static std::string TraceBatchAxis0Param(const std::shared_ptr<const ov::Node>& start) {
  std::unordered_set<const ov::Node*> visited;
  std::vector<std::pair<std::shared_ptr<const ov::Node>, size_t>> stack;
  if (start) {
    stack.emplace_back(start, 0);
  }

  while (!stack.empty()) {
    auto [cur, depth] = std::move(stack.back());
    stack.pop_back();
    if (!cur || depth > 64 || !visited.insert(cur.get()).second) {
      continue;
    }

    if (auto param = ov::as_type_ptr<const ov::op::v0::Parameter>(cur)) {
      const auto& pshape = param->output(0).get_partial_shape();
      if (pshape.rank().is_static() && pshape.rank().get_length() >= 2) {
        const std::string name = PickDeterministicTensorName(param->output(0));
        if (!name.empty()) {
          return name;
        }
      }
      continue;
    }

    if (cur->get_input_size() == 0) {
      continue;
    }

    if (IsBatchAxis0PreservingUnary(cur)) {
      stack.emplace_back(cur->input_value(0).get_node_shared_ptr(), depth + 1);
      continue;
    }

    if (auto matmul = ov::as_type_ptr<const ov::op::v0::MatMul>(cur)) {
      const auto& in0_ps = matmul->get_input_partial_shape(0);
      if (!matmul->get_transpose_a() && in0_ps.rank().is_static() && in0_ps.rank().get_length() >= 2) {
        stack.emplace_back(matmul->input_value(0).get_node_shared_ptr(), depth + 1);
      }
      continue;
    }

    if (ov::is_type<ov::op::util::BinaryElementwiseArithmetic>(cur)) {
      const auto& out_rank = cur->get_output_partial_shape(0).rank();
      if (out_rank.is_static() && out_rank.get_length() >= 2) {
        // Push in reverse so input 0 is explored first.
        for (size_t i = cur->get_input_size(); i > 0; --i) {
          const auto in_val = cur->input_value(i - 1);
          const auto& in_rank = in_val.get_partial_shape().rank();
          if (in_rank.is_static() && in_rank.get_length() == out_rank.get_length()) {
            stack.emplace_back(in_val.get_node_shared_ptr(), depth + 1);
          }
        }
      }
    }
  }

  return {};
}

static std::pair<std::string, bool> TraceLengthBatchParam(const std::shared_ptr<const ov::Node>& start) {
  std::unordered_set<const ov::Node*> visited;
  auto cur = start;
  size_t depth = 0;

  while (cur && depth <= 64 && visited.insert(cur.get()).second) {
    if (auto param = ov::as_type_ptr<const ov::op::v0::Parameter>(cur)) {
      const std::string name = PickDeterministicTensorName(param->output(0));
      if (!name.empty()) {
        return {name, true};
      }
      return {};
    }

    if (cur->get_input_size() == 0) {
      return {};
    }

    if (ov::is_type<ov::op::v0::Convert>(cur) || ov::is_type<ov::op::v1::Reshape>(cur) ||
        ov::is_type<ov::op::v0::Squeeze>(cur) || ov::is_type<ov::op::v0::Unsqueeze>(cur) ||
        ov::is_type<ov::op::v1::Transpose>(cur) || ov::is_type<ov::op::util::UnaryElementwiseArithmetic>(cur) ||
        ov::is_type<ov::op::v0::Relu>(cur) || ov::is_type<ov::op::v0::Clamp>(cur)) {
      cur = cur->input_value(0).get_node_shared_ptr();
      ++depth;
      continue;
    }

    if (ov::is_type<ov::op::v1::ReduceSum>(cur)) {
      const std::string axis0_name = TraceBatchAxis0Param(cur->input_value(0).get_node_shared_ptr());
      if (!axis0_name.empty()) {
        return {axis0_name, false};
      }
      return {};
    }

    if (ov::is_type<ov::op::util::BinaryElementwiseArithmetic>(cur) && cur->get_input_size() == 2) {
      const auto lhs = cur->input_value(0).get_node_shared_ptr();
      const auto rhs = cur->input_value(1).get_node_shared_ptr();
      const bool lhs_const = ov::is_type<ov::op::v0::Constant>(lhs);
      const bool rhs_const = ov::is_type<ov::op::v0::Constant>(rhs);
      if (lhs_const != rhs_const) {
        cur = lhs_const ? rhs : lhs;
        ++depth;
        continue;
      }
    }

    return {};
  }

  return {};
}

std::pair<std::string, bool> FindBatchInput(const std::shared_ptr<const ov::Model>& model) {
  static constexpr std::array<const char*, 4> kPrimaryInputCandidates = {
      "inputs_embeds", "input_ids", "input_hidden_states", "/model/embed_tokens/Gather_output_0"};
  for (const char* candidate : kPrimaryInputCandidates) {
    for (const auto& input : model->inputs()) {
      if (input.get_names().contains(candidate)) {
        return {candidate, false};
      }
    }
  }

  for (const auto& op : model->get_ops()) {
    const std::string_view type_name = op->get_type_name();
    const bool is_mla = (type_name == "MultiHeadLatentAttention");
    const bool is_gqa = (type_name.find("GroupQueryAttention") != std::string_view::npos);
    if ((!is_mla && !is_gqa) || op->get_input_size() == 0) {
      continue;
    }

    // seqlens_k has B elements even if the exporter surrounds its batch axis with singleton axes,
    // or derives it via ReduceSum(attention_mask) - 1.
    const size_t lengths_port = is_mla ? 3 : 5;
    if (op->get_input_size() > lengths_port) {
      auto length_match = TraceLengthBatchParam(op->input_value(lengths_port).get_node_shared_ptr());
      if (!length_match.first.empty()) {
        return length_match;
      }
    }

    // Check query (port 0), key (port 1), and for GQA value (port 2) for a batch-axis-0 Parameter.
    const size_t activation_ports = is_mla ? 2 : 3;
    for (size_t port = 0; port < activation_ports && port < op->get_input_size(); ++port) {
      const std::string name = TraceBatchAxis0Param(op->input_value(port).get_node_shared_ptr());
      if (!name.empty()) {
        return {name, false};
      }
    }
  }

  for (const auto& input : model->inputs()) {
    if (input.get_names().contains("attention_mask")) {
      const auto& pshape = input.get_partial_shape();
      if (pshape.rank().is_static() && pshape.rank().get_length() >= 2) {
        return {"attention_mask", false};
      }
    }
  }

  return {};
}

// Infers the sequence axis (2 or 3) of a 4D cache Parameter by tracing its consumers through
// transparent Convert ops and constant-order 4D Transpose ops to MultiHeadLatentAttention
// (port 2 = PAST_KV) or GroupQueryAttention (ports 3/4 = PAST_KEY/PAST_VALUE).
// Returns std::nullopt if no attention consumer is reached, if consumers disagree on the
// sequence axis, or if an unrecognized data consumer makes reordering unsafe.
static std::optional<int64_t> InferCacheSeqAxis(const ov::Output<ov::Node>& cache_port) {
  const auto pshape = cache_port.get_partial_shape();
  if (!pshape.rank().is_static() || pshape.rank().get_length() != 4) {
    return std::nullopt;
  }

  using Perm4 = std::array<int64_t, 4>;
  struct WorkItem {
    ov::Output<ov::Node> port;
    Perm4 perm;  // perm[cur_axis] = original input axis
  };

  std::vector<WorkItem> stack;
  stack.push_back({cache_port, {0, 1, 2, 3}});
  std::unordered_map<const ov::Node*, Perm4> visited_perms;
  std::optional<int64_t> inferred_axis;

  while (!stack.empty()) {
    auto [cur_port, cur_perm] = std::move(stack.back());
    stack.pop_back();

    for (const auto& target : cur_port.get_target_inputs()) {
      auto* target_node = target.get_node();
      const size_t port_idx = target.get_index();
      const std::string_view type_name = target_node->get_type_name();

      if ((type_name == "MultiHeadLatentAttention" && port_idx == 2) ||
          (type_name.find("GroupQueryAttention") != std::string_view::npos && (port_idx == 3 || port_idx == 4))) {
        const int64_t orig_seq_axis = cur_perm[2];
        if (orig_seq_axis != 2 && orig_seq_axis != 3) {
          return std::nullopt;
        }
        if (inferred_axis.has_value() && *inferred_axis != orig_seq_axis) {
          return std::nullopt;
        }
        inferred_axis = orig_seq_axis;
        continue;
      }

      if (ov::is_type<ov::op::v0::ShapeOf>(target_node) ||
          ov::is_type<ov::op::v3::ShapeOf>(target_node) ||
          ov::is_type<ov::op::v0::Result>(target_node)) {
        continue;
      }

      if (ov::is_type<ov::op::v0::Convert>(target_node)) {
        auto [it, inserted] = visited_perms.emplace(target_node, cur_perm);
        if (!inserted) {
          if (it->second != cur_perm) {
            return std::nullopt;
          }
          continue;
        }
        stack.push_back({target_node->output(0), cur_perm});
        continue;
      }

      if (ov::is_type<ov::op::v1::Transpose>(target_node) && port_idx == 0) {
        auto order_const = ov::as_type_ptr<ov::op::v0::Constant>(target_node->input_value(1).get_node_shared_ptr());
        if (!order_const) {
          return std::nullopt;
        }
        const auto order = order_const->cast_vector<int64_t>();
        if (order.size() != 4) {
          return std::nullopt;
        }
        std::array<bool, 4> seen{false, false, false, false};
        Perm4 next_perm{};
        for (size_t i = 0; i < 4; ++i) {
          if (order[i] < 0 || order[i] >= 4 || seen[static_cast<size_t>(order[i])]) {
            return std::nullopt;
          }
          seen[static_cast<size_t>(order[i])] = true;
          next_perm[i] = cur_perm[static_cast<size_t>(order[i])];
        }
        auto [it, inserted] = visited_perms.emplace(target_node, next_perm);
        if (!inserted) {
          if (it->second != next_perm) {
            return std::nullopt;
          }
          continue;
        }
        stack.push_back({target_node->output(0), next_perm});
        continue;
      }

      // Any other data consumer prevents proving a single safe sequence axis for reorder.
      return std::nullopt;
    }
  }

  return inferred_axis;
}

static std::unordered_map<std::string, int64_t> InferAllCacheSeqAxes(
    const std::shared_ptr<ov::Model>& ov_model,
    const std::vector<std::string>& key_value_input_names,
    bool& all_proven) {
  std::unordered_map<std::string, int64_t> axes;
  all_proven = !key_value_input_names.empty();
  for (const auto& input_name : key_value_input_names) {
    const auto inferred = InferCacheSeqAxis(ov_model->input(input_name));
    if (inferred.has_value()) {
      axes[input_name] = *inferred;
    } else {
      all_proven = false;
    }
  }
  return axes;
}

void FuseCacheReorder(std::shared_ptr<ov::Model> ov_model,
                      std::vector<std::string>& not_kv_inputs,
                      const std::vector<std::string>& key_value_input_names,
                      int gather_dim,
                      const bool should_add_kvcache_reorder,
                      const std::unordered_map<std::string, int64_t>& cache_seq_axes) {
  OVEP_ENFORCE(!ModelHasInputOutputNames(ov_model, "beam_idx"), "Model already has fused cache");

  OVEP_ENFORCE(!ModelHasInputOutputNames(ov_model, "src_idx") && !ModelHasInputOutputNames(ov_model, "dst_idx"),
               "Model already has reorder feature for KV cache");

  // Define input name candidates in priority order
  const std::vector<std::string> input_name_candidates = {
      "inputs_embeds",                       // Default fallback
      "input_ids",                           // Most common
      "input_hidden_states",                 // Alternative
      "/model/embed_tokens/Gather_output_0"  // Specific model type
  };

  auto update_shape = ov_model->input(key_value_input_names[0]).get_partial_shape();
  ov::Dimension input_batch = update_shape[static_cast<size_t>(gather_dim)];
  for (const auto& candidate : input_name_candidates) {
    bool found_input = false;
    for (const auto& input : ov_model->inputs()) {
      if (input.get_names().contains(candidate)) {
        input_batch = input.get_partial_shape()[0];
        found_input = true;
        break;
      }
    }
    if (found_input) {
      break;
    }
  }

  std::unordered_map<std::string, int64_t> resolved_seq_axes = cache_seq_axes;
  bool effective_should_add_kvcache_reorder = should_add_kvcache_reorder;
  if (effective_should_add_kvcache_reorder) {
    if (resolved_seq_axes.empty()) {
      bool all_proven = false;
      resolved_seq_axes = InferAllCacheSeqAxes(ov_model, key_value_input_names, all_proven);
      if (!all_proven) {
        effective_should_add_kvcache_reorder = false;
      }
    } else {
      for (const auto& input_name : key_value_input_names) {
        const auto it = resolved_seq_axes.find(input_name);
        if (it == resolved_seq_axes.end() || (it->second != 2 && it->second != 3)) {
          effective_should_add_kvcache_reorder = false;
          break;
        }
      }
    }
  }

  std::shared_ptr<ov::opset13::Parameter> beam_idx;
  std::shared_ptr<ov::opset13::Parameter> src_idx;
  std::shared_ptr<ov::opset13::Parameter> dst_idx;
  bool use_compact_dst_idx = false;

  if (effective_should_add_kvcache_reorder) {
    bool all_uniform_4d_layout = true;
    bool all_seq_axis_2 = true;
    for (const auto& input_name : key_value_input_names) {
      const auto shape = ov_model->input(input_name).get_partial_shape();
      OVEP_ENFORCE(shape.rank().is_static() && shape.rank().get_length() == 4,
                   "KV cache reorder requires 4D cache inputs, got ", shape.to_string(),
                   " for '", input_name, "'");
      if (resolved_seq_axes.at(input_name) != 2) {
        all_seq_axis_2 = false;
      }
      if (shape[1] != update_shape[1] || shape[3] != update_shape[3]) {
        all_uniform_4d_layout = false;
      }
    }

    // Keep the legacy direct 4D Parameter dst_idx for uniform pure-GQA models whose caches all
    // have sequence axis 2 and whose batch can be 1 (matching GPU KVCacheFusionMatcher). For MLA,
    // hybrid GQA+MLA, transposed GQA value caches (seq_axis == 3), non-unit batch (e.g. B=2), or
    // dynamic head dims, use compact 1D row indices broadcast inside the graph to each cache's exact
    // layout along its proven sequence axis.
    const bool has_mla = HasOpWithType(ov_model, "MultiHeadLatentAttention");
    const bool can_use_direct_4d_dst =
        !has_mla && all_seq_axis_2 && all_uniform_4d_layout &&
        update_shape[0].compatible(1) &&
        update_shape[1].is_static() && update_shape[3].is_static();
    use_compact_dst_idx = !can_use_direct_4d_dst;

    // Keep the reorder count dimension dynamic even when the cache input has a fixed capacity,
    // since runtime reorder passes 0 (no-op) or K indices per step.
    src_idx = std::make_shared<ov::opset13::Parameter>(ov::element::i32, ov::PartialShape({ov::Dimension::dynamic()}));
    src_idx->set_friendly_name("src_idx");
    src_idx->output(0).get_tensor().add_names({"src_idx"});
    ov_model->add_parameters({src_idx});
    not_kv_inputs.push_back(src_idx->get_friendly_name());

    ov::PartialShape dst_shape =
        use_compact_dst_idx
            ? ov::PartialShape({ov::Dimension::dynamic()})
            : ov::PartialShape{update_shape[0], update_shape[1], ov::Dimension::dynamic(), update_shape[3]};
    dst_idx = std::make_shared<ov::opset13::Parameter>(ov::element::i32, std::move(dst_shape));
    dst_idx->set_friendly_name("dst_idx");
    dst_idx->output(0).get_tensor().add_names({"dst_idx"});
    ov_model->add_parameters({dst_idx});
    not_kv_inputs.push_back(dst_idx->get_friendly_name());
  } else {
    beam_idx = std::make_shared<ov::opset13::Parameter>(ov::element::i32, ov::PartialShape({std::move(input_batch)}));
    beam_idx->set_friendly_name("beam_idx");
    beam_idx->output(0).get_tensor().add_names({"beam_idx"});
    ov_model->add_parameters({beam_idx});
    not_kv_inputs.push_back(beam_idx->get_friendly_name());
  }

  std::shared_ptr<ov::Node> compact_dst_4d_axis2;
  std::shared_ptr<ov::Node> compact_dst_4d_axis3;
  auto get_compact_dst_4d = [&](int64_t seq_axis) -> std::shared_ptr<ov::Node> {
    if (seq_axis == 2) {
      if (!compact_dst_4d_axis2) {
        compact_dst_4d_axis2 = std::make_shared<ov::opset13::Unsqueeze>(
            dst_idx, ov::opset13::Constant::create(ov::element::i64, ov::Shape{3}, {0, 1, 3}));
      }
      return compact_dst_4d_axis2;
    }
    if (!compact_dst_4d_axis3) {
      compact_dst_4d_axis3 = std::make_shared<ov::opset13::Unsqueeze>(
          dst_idx, ov::opset13::Constant::create(ov::element::i64, ov::Shape{3}, {0, 1, 2}));
    }
    return compact_dst_4d_axis3;
  };

  // Go over all cache parameters and fuse _reorder_cache with indices provided by the new parameter beam_idx
  for (const auto& input_name : key_value_input_names) {
    auto parameter_output_port = ov_model->input(input_name);
    auto consumers = parameter_output_port.get_target_inputs();

    std::shared_ptr<ov::Node> output_node;
    if (effective_should_add_kvcache_reorder) {
      const int64_t seq_axis = resolved_seq_axes.at(input_name);
      auto axis_const = ov::opset13::Constant::create(ov::element::i64, {}, {seq_axis});
      auto updatekv_gather_op =
          std::make_shared<ov::opset13::Gather>(parameter_output_port,
                                                src_idx,
                                                axis_const);

      ov::Output<ov::Node> layer_dst_idx = dst_idx;
      if (use_compact_dst_idx) {
        auto target_shape = std::make_shared<ov::opset13::ShapeOf>(updatekv_gather_op);
        layer_dst_idx = std::make_shared<ov::opset13::Broadcast>(get_compact_dst_4d(seq_axis), target_shape);
      }

      auto updatekv_op = std::make_shared<ov::opset12::ScatterElementsUpdate>(
          parameter_output_port,
          layer_dst_idx,
          updatekv_gather_op,
          ov::opset13::Constant::create(ov::element::i64, {}, {seq_axis}));
      output_node = updatekv_op;
    } else {
      output_node = std::make_shared<ov::opset13::Gather>(parameter_output_port,
                                                          beam_idx,
                                                          ov::opset13::Constant::create(ov::element::i64, {}, {gather_dim}));
    }

    // Replace the source output for all consumers of the input tensor
    for (auto& consumer : consumers) {
      consumer.replace_source_output(output_node->output(0));
    }
  }

  // Validate the modified model
  ov_model->validate_nodes_and_infer_types();
}

// Parse tensor names into components for pattern matching
std::vector<std::string> ParseInputOutput(const std::string& name) {
  std::vector<std::string> parsed_tensor;
  std::string word;

  for (char c : name) {
    if (c == '_' || c == '.') {
      if (!word.empty()) {
        parsed_tensor.push_back(word);
        word.clear();
      }
    } else {
      word += c;
    }
  }
  if (!word.empty()) parsed_tensor.push_back(word);

  return parsed_tensor;
}

static bool IsAllDigits(const std::string& token) {
  return !token.empty() &&
         std::all_of(token.begin(), token.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; });
}

static std::string ExtractFirstLayerToken(const std::vector<std::string>& parsed) {
  for (const auto& t : parsed) {
    if (IsAllDigits(t)) {
      return t;
    }
  }
  return {};
}

enum class CacheRole {
  kShared,  // Single combined/latent cache (e.g. past_key_values.0, past_kv_0, present.0)
  kKey,     // Explicit key-only cache tensor
  kValue,   // Explicit value-only cache tensor
};

static CacheRole GetCacheRole(const std::vector<std::string>& parsed_tensor) {
  bool has_key = false;
  bool has_value = false;
  for (const auto& token : parsed_tensor) {
    if (token == "key" || token == "keys") {
      has_key = true;
    } else if (token == "value" || token == "values") {
      has_value = true;
    }
  }
  if (has_key && !has_value) {
    return CacheRole::kKey;
  }
  if (has_value && !has_key) {
    return CacheRole::kValue;
  }
  return CacheRole::kShared;
}

static CacheRole GetPortCacheRole(const ov::Output<const ov::Node>& port) {
  bool has_key = false;
  bool has_value = false;
  for (const auto& name : SortedTensorNames(port)) {
    const CacheRole role = GetCacheRole(ParseInputOutput(name));
    if (role == CacheRole::kKey) {
      has_key = true;
    } else if (role == CacheRole::kValue) {
      has_value = true;
    }
  }
  if (has_key && !has_value) {
    return CacheRole::kKey;
  }
  if (has_value && !has_key) {
    return CacheRole::kValue;
  }
  return CacheRole::kShared;
}

// Match KV Input tensors to the correct KV output tensors
std::map<std::string, std::string> MatchKVTensors(const std::vector<std::string>& key_value_input_names,
                                                  const std::vector<std::vector<std::string>>& parsed_key_value_input,
                                                  const std::vector<std::string>& key_value_output_names,
                                                  const std::vector<std::vector<std::string>>& parsed_key_value_output) {
  // Returns {layer_number, inner (between first word and layer), suffix (after layer)}
  auto ExtractLayerParts = [](const std::vector<std::string>& parsed_tensor)
      -> std::tuple<std::string, std::vector<std::string>, std::vector<std::string>> {
    for (size_t i = 0; i < parsed_tensor.size(); ++i) {
      const auto& t = parsed_tensor[i];
      if (IsAllDigits(t)) {
        // inner = everything between first word (index 0) and layer (index i)
        std::vector<std::string> inner =
            i > 1 ? std::vector<std::string>(parsed_tensor.begin() + 1, parsed_tensor.begin() + i)
                  : std::vector<std::string>{};
        std::vector<std::string> suffix(parsed_tensor.begin() + i + 1, parsed_tensor.end());
        return {t, inner, suffix};
      }
    }
    return {"", {}, {}};
  };

  std::map<std::string, std::string> input_output_map;

  for (size_t i = 0; i < parsed_key_value_input.size(); ++i) {
    auto [input_layer, input_inner, input_suffix] = ExtractLayerParts(parsed_key_value_input[i]);

    bool matched = false;
    for (size_t j = 0; j < parsed_key_value_output.size(); ++j) {
      auto [output_layer, output_inner, output_suffix] = ExtractLayerParts(parsed_key_value_output[j]);

      if (input_layer != output_layer) continue;

      // If suffix exists on both sides, match on suffix (key/value distinction)
      // If no suffix on either side, fall back to inner (between first word and layer)
      bool match = (input_suffix.empty() && output_suffix.empty())
                       ? input_inner == output_inner
                       : input_suffix == output_suffix;

      if (match) {
        input_output_map[key_value_input_names[i]] = key_value_output_names[j];
        matched = true;
        break;
      }
    }

    OVEP_ENFORCE(matched, "No output match found for input ", key_value_input_names[i]);
  }
  return input_output_map;
}

void MakeStateful(std::shared_ptr<ov::Model>& ov_model,
                  const std::map<std::string, std::string>& input_output_map) {
  // Apply the transformation to make the model stateful
  ov::pass::Manager manager;
  manager.register_pass<ov::pass::MakeStateful>(input_output_map);
  manager.run_passes(ov_model);
}

// Discovers single latent-cache (past_kv -> present_kv) pairs directly from
// MultiHeadLatentAttention graph connectivity (input 2 = PAST_KV, output 1 = PRESENT_KV),
// and collects non-cache MLA Parameters (ports 0, 1, 3, 4) so legacy name heuristics never
// misclassify them as KV caches.
struct MlaCachePairs {
  std::map<std::string, std::string> input_output_map;
  std::vector<std::string> input_names;
  std::unordered_set<const ov::Node*> matched_params;
  std::unordered_set<const ov::Node*> matched_results;
  std::unordered_set<const ov::Node*> excluded_non_cache_params;
};

static MlaCachePairs ExtractMlaCachePairs(const std::shared_ptr<ov::Model>& model) {
  MlaCachePairs result;
  constexpr size_t kMlaPastKvInputIdx = 2;
  constexpr size_t kMlaPresentKvOutputIdx = 1;

  auto trace_non_cache_param = [](std::shared_ptr<ov::Node> node) -> const ov::Node* {
    std::unordered_set<const ov::Node*> visited;
    while (node && visited.insert(node.get()).second) {
      if (ov::is_type<ov::op::v0::Parameter>(node)) {
        return node.get();
      }
      if (node->get_input_size() > 0 &&
          (ov::is_type<ov::op::v0::Convert>(node) || ov::is_type<ov::op::v1::Reshape>(node) ||
           ov::is_type<ov::op::v0::Squeeze>(node) || ov::is_type<ov::op::v0::Unsqueeze>(node) ||
           ov::is_type<ov::op::v1::Transpose>(node))) {
        node = node->input_value(0).get_node_shared_ptr();
        continue;
      }
      break;
    }
    return nullptr;
  };

  for (const auto& op : model->get_ops()) {
    if (std::string_view(op->get_type_name()) != "MultiHeadLatentAttention") {
      continue;
    }

    // Record non-cache MLA input Parameters (ports 0=QUERY, 1=KEY, 3=SEQLENS_K, 4=TOTAL_SEQUENCE_LENGTH).
    for (size_t port : {size_t{0}, size_t{1}, size_t{3}, size_t{4}}) {
      if (port < op->get_input_size()) {
        if (const ov::Node* p = trace_non_cache_param(op->input_value(port).get_node_shared_ptr())) {
          result.excluded_non_cache_params.insert(p);
        }
      }
    }

    if (op->get_input_size() <= kMlaPastKvInputIdx ||
        op->get_output_size() <= kMlaPresentKvOutputIdx) {
      continue;
    }

    // Trace input 2 backward through transparent Convert ops to the graph Parameter.
    auto past_node = op->input_value(kMlaPastKvInputIdx).get_node_shared_ptr();
    while (past_node && ov::is_type<ov::op::v0::Convert>(past_node)) {
      past_node = past_node->input_value(0).get_node_shared_ptr();
    }
    auto past_param = ov::as_type_ptr<ov::op::v0::Parameter>(past_node);
    if (!past_param || result.matched_params.contains(past_param.get())) {
      continue;
    }

    const auto& past_ps = past_param->output(0).get_partial_shape();
    if (!past_ps.rank().is_static() || past_ps.rank().get_length() != 4) {
      continue;
    }
    const std::string past_name = PickDeterministicTensorName(past_param->output(0));
    if (past_name.empty()) {
      continue;
    }

    // Exhaustively trace output 1 forward through transparent Convert ops, collecting all
    // reachable dtype- and rank-compatible Result nodes so an unrelated diagnostic tap (e.g.
    // FP32 debug_rows) never shadows the actual FP16 feedback Result.
    std::vector<std::shared_ptr<ov::op::v0::Result>> compatible_results;
    std::unordered_set<const ov::Node*> visited;
    std::vector<ov::Output<ov::Node>> frontier{op->output(kMlaPresentKvOutputIdx)};
    while (!frontier.empty()) {
      auto cur = frontier.back();
      frontier.pop_back();
      for (const auto& target : cur.get_target_inputs()) {
        auto* target_node = target.get_node();
        if (!visited.insert(target_node).second) {
          continue;
        }
        if (auto res = ov::as_type_ptr<ov::op::v0::Result>(target_node->shared_from_this())) {
          if (result.matched_results.contains(res.get())) {
            continue;
          }
          if (res->get_input_element_type(0) != past_param->get_element_type()) {
            continue;
          }
          const auto& res_ps = res->get_input_partial_shape(0);
          if (!res_ps.rank().is_static() || res_ps.rank().get_length() != 4 ||
              !res_ps[0].compatible(past_ps[0]) ||
              !res_ps[1].compatible(past_ps[1]) ||
              !res_ps[3].compatible(past_ps[3])) {
            continue;
          }
          if (!PickDeterministicTensorName(res->output(0)).empty()) {
            compatible_results.push_back(std::move(res));
          }
        } else if (ov::is_type<ov::op::v0::Convert>(target_node)) {
          frontier.push_back(target_node->output(0));
        }
      }
    }

    if (compatible_results.empty()) {
      continue;
    }

    std::shared_ptr<ov::op::v0::Result> present_result;
    if (compatible_results.size() == 1) {
      present_result = compatible_results.front();
    } else {
      // Disambiguate multiple compatible Results by "present" prefix, then matching layer index.
      std::vector<std::shared_ptr<ov::op::v0::Result>> present_named;
      for (const auto& res : compatible_results) {
        const auto names = SortedTensorNames(res->output(0));
        const bool is_present = std::any_of(names.begin(), names.end(), [](const std::string& n) {
          const auto parsed = ParseInputOutput(n);
          return !parsed.empty() && parsed[0] == "present";
        });
        if (is_present) {
          present_named.push_back(res);
        }
      }

      if (present_named.size() == 1) {
        present_result = present_named.front();
      } else {
        const auto& pool = present_named.empty() ? compatible_results : present_named;
        const std::string past_layer = ExtractFirstLayerToken(ParseInputOutput(past_name));
        std::vector<std::shared_ptr<ov::op::v0::Result>> layer_matched;
        if (!past_layer.empty()) {
          for (const auto& res : pool) {
            const auto names = SortedTensorNames(res->output(0));
            const bool matches_layer = std::any_of(names.begin(), names.end(), [&](const std::string& n) {
              return ExtractFirstLayerToken(ParseInputOutput(n)) == past_layer;
            });
            if (matches_layer) {
              layer_matched.push_back(res);
            }
          }
        }
        OVEP_ENFORCE(layer_matched.size() == 1,
                     "Ambiguous compatible present_kv Result nodes for MLA input '", past_name, "'");
        present_result = layer_matched.front();
      }
    }

    const std::string present_name = PickDeterministicTensorName(present_result->output(0));
    OVEP_ENFORCE(!present_name.empty(), "Empty tensor name for MLA present_kv Result");

    // Trust graph connectivity for single latent caches; only veto explicit key-vs-value
    // cross-role conflicts (never veto kShared paired with kKey or kValue).
    const CacheRole past_role = GetPortCacheRole(past_param->output(0));
    const CacheRole present_role = GetPortCacheRole(present_result->output(0));
    const bool conflicting_roles =
        (past_role == CacheRole::kKey && present_role == CacheRole::kValue) ||
        (past_role == CacheRole::kValue && present_role == CacheRole::kKey);
    OVEP_ENFORCE(!conflicting_roles,
                 "Conflicting cache roles between MLA input '", past_name,
                 "' and output '", present_name, "'");

    result.input_output_map[past_name] = present_name;
    result.input_names.push_back(past_name);
    result.matched_params.insert(past_param.get());
    result.matched_results.insert(present_result.get());
  }

  // Never exclude a proven cache parameter from cache matching.
  for (const ov::Node* p : result.matched_params) {
    result.excluded_non_cache_params.erase(p);
  }

  return result;
}

// Helper function to parse output names
//
// Example: Given output names ["present_key_cross_0", "present_key_cross_1", "present_value_cross_0", "present_value_cross_1", "logits"]
//   key_value_output_names = ["present_key_cross_0", "present_key_cross_1", "present_value_cross_0", "present_value_cross_1"]
//   parsed_key_value_output = [["present", "key", "cross", "0"], ["present", "key", "cross", "1"], ["present", "value", "cross", "0"], ["present", "value", "cross", "1"]]
std::pair<std::vector<std::vector<std::string>>, std::vector<std::string>> ExtractOutputKVTensors(
    const std::shared_ptr<ov::Model>& model,
    const std::unordered_set<const ov::Node*>& excluded_results = {}) {
  std::vector<std::vector<std::string>> parsed_key_value_output;
  std::vector<std::string> key_value_output_names;

  for (const ov::Output<ov::Node>& output : model->outputs()) {
    if (excluded_results.contains(output.get_node())) {
      continue;
    }

    for (const auto& name : SortedTensorNames(output)) {
      std::vector<std::string> parsed_name = ParseInputOutput(name);
      if (!parsed_name.empty() && parsed_name[0] == "present") {
        parsed_key_value_output.push_back(std::move(parsed_name));
        key_value_output_names.push_back(name);
        break;
      }
    }
  }

  return std::make_pair(parsed_key_value_output, key_value_output_names);
}

// Main function to extract KV tensors using dynamic pattern matching
//
// Example: Given input names ["input_ids", "attention_mask", "past_key_cross_0", "past_key_cross_1", "past_value_cross_0", "past_value_cross_1"]
//
//   parsed_key_value_input = [["past", "key", "cross", "0"], ["past", "key", "cross", "1"], ["past", "value", "cross", "0"], ["past", "value", "cross", "1"]]
//   key_value_input_names = ["past_key_cross_0", "past_key_cross_1", "past_value_cross_0", "past_value_cross_1"]
//   not_kv_inputs = ["input_ids", "attention_mask"]
std::tuple<std::vector<std::vector<std::string>>, std::vector<std::string>, std::vector<std::string>> ExtractInputKVTensors(
    const std::shared_ptr<ov::Model>& model,
    const std::unordered_set<const ov::Node*>& matched_kv_params = {},
    const std::unordered_set<const ov::Node*>& excluded_non_cache_params = {}) {
  std::vector<std::vector<std::string>> parsed_key_value_input;
  std::vector<std::string> not_kv_inputs;
  std::vector<std::string> kv_inputs;

  for (const ov::Output<ov::Node>& input : model->inputs()) {
    if (matched_kv_params.contains(input.get_node())) {
      continue;
    }
    const std::string input_name = PickDeterministicTensorName(input);
    if (excluded_non_cache_params.contains(input.get_node())) {
      not_kv_inputs.push_back(input_name);
      continue;
    }

    bool found = false;
    for (const auto& name : SortedTensorNames(input)) {
      std::vector<std::string> parsed_name = ParseInputOutput(name);
      if (parsed_name.empty() || parsed_name[0] != "past") {
        continue;
      }

      const bool has_layer = std::any_of(parsed_name.begin(), parsed_name.end(), IsAllDigits);
      const bool has_kv_token = std::any_of(parsed_name.begin(), parsed_name.end(), [](const std::string& t) {
        return t == "key" || t == "keys" || t == "value" || t == "values" || t == "kv";
      });
      const bool is_bare_past_layer = (parsed_name.size() == 2 && has_layer);

      if (has_layer && (has_kv_token || is_bare_past_layer)) {
        parsed_key_value_input.push_back(std::move(parsed_name));
        kv_inputs.push_back(name);
        found = true;
        break;  // one name confirmed KV — no need to check the rest
      }
    }

    if (!found) {
      not_kv_inputs.push_back(input_name);
    }
  }

  return std::make_tuple(parsed_key_value_input, not_kv_inputs, kv_inputs);  // outside the loop
}

static bool CanAttachDynamicBatchInitializers(
    const std::shared_ptr<ov::Model>& model,
    const std::vector<std::string>& all_kv_input_names,
    const std::unordered_map<std::string, int64_t>& cache_seq_axes,
    int batch_dim,
    const std::string& batch_input_name) {
  bool has_dynamic_batch_cache = false;
  for (const auto& input_name : all_kv_input_names) {
    const auto pshape = model->input(input_name).get_partial_shape();
    if (!pshape.rank().is_static() || pshape.rank().get_length() != 4) {
      return false;
    }
    if (!pshape[static_cast<size_t>(batch_dim)].is_static()) {
      has_dynamic_batch_cache = true;
      const auto it = cache_seq_axes.find(input_name);
      if (it == cache_seq_axes.end() || (it->second != 2 && it->second != 3)) {
        return false;
      }
      const size_t non_seq_dim = (it->second == 2) ? 3 : 2;
      if (!pshape[1].is_static() || pshape[1].get_length() <= 0 ||
          !pshape[non_seq_dim].is_static() || pshape[non_seq_dim].get_length() <= 0) {
        return false;
      }
    }
  }
  if (!has_dynamic_batch_cache) {
    return true;
  }
  if (batch_input_name.empty()) {
    return false;
  }
  for (const auto& input : model->inputs()) {
    if (input.get_names().contains(batch_input_name)) {
      return true;
    }
  }
  return false;
}

static void AttachDynamicBatchReadValueInitializers(
    const std::shared_ptr<ov::Model>& model,
    const std::unordered_map<std::string, int64_t>& var_seq_axes,
    int batch_dim,
    const std::string& batch_input_name,
    bool batch_from_length_count) {
  std::shared_ptr<ov::op::v0::Parameter> batch_param;
  for (const auto& param : model->get_parameters()) {
    if (param->output(0).get_names().contains(batch_input_name)) {
      batch_param = param;
      break;
    }
  }
  if (!batch_param) {
    return;
  }

  std::shared_ptr<ov::Node> batch_dim_1d;
  bool modified = false;

  // Snapshot ReadValue ops before mutating the graph.
  std::vector<std::shared_ptr<ov::op::v6::ReadValue>> read_values;
  for (const auto& op : model->get_ops()) {
    if (auto rv = ov::as_type_ptr<ov::op::v6::ReadValue>(op)) {
      if (rv->get_input_size() == 0) {
        read_values.push_back(std::move(rv));
      }
    }
  }

  for (const auto& rv : read_values) {
    auto variable = rv->get_variable();
    if (!variable) {
      continue;
    }
    const auto& info = variable->get_info();
    const auto& pshape = info.data_shape;
    if (!pshape.rank().is_static() || pshape.rank().get_length() != 4 ||
        pshape[static_cast<size_t>(batch_dim)].is_static()) {
      continue;
    }

    const auto it = var_seq_axes.find(info.variable_id);
    const int64_t seq_axis = (it != var_seq_axes.end() && (it->second == 2 || it->second == 3)) ? it->second : 2;
    const size_t non_seq_dim = (seq_axis == 2) ? 3 : 2;
    if (!pshape[1].is_static() || !pshape[non_seq_dim].is_static()) {
      continue;
    }

    if (!batch_dim_1d) {
      auto shape_node = std::make_shared<ov::opset13::ShapeOf>(batch_param, ov::element::i64);
      if (batch_from_length_count) {
        auto axis0 = ov::opset13::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        batch_dim_1d = std::make_shared<ov::opset13::ReduceProd>(shape_node, axis0, /*keep_dims=*/true);
      } else {
        auto idx0 = ov::opset13::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        auto axis0 = ov::opset13::Constant::create(ov::element::i64, {}, {0});
        batch_dim_1d = std::make_shared<ov::opset13::Gather>(shape_node, idx0, axis0);
      }
    }

    const int64_t init_seq_len = pshape[static_cast<size_t>(seq_axis)].is_static()
                                     ? pshape[static_cast<size_t>(seq_axis)].get_length()
                                     : 0;
    const std::vector<int64_t> tail_dims =
        (seq_axis == 2)
            ? std::vector<int64_t>{pshape[1].get_length(), init_seq_len, pshape[3].get_length()}
            : std::vector<int64_t>{pshape[1].get_length(), pshape[2].get_length(), init_seq_len};

    auto tail_const = ov::opset13::Constant::create(ov::element::i64, ov::Shape{3}, tail_dims);
    auto init_shape = std::make_shared<ov::opset13::Concat>(ov::OutputVector{batch_dim_1d, tail_const}, 0);
    auto zero_scalar = ov::opset13::Constant::create(info.data_type, ov::Shape{}, {0});
    auto init_value = std::make_shared<ov::opset13::Broadcast>(zero_scalar, init_shape);

    auto new_rv = std::make_shared<ov::op::v6::ReadValue>(init_value, variable);
    new_rv->set_friendly_name(rv->get_friendly_name());
    ov::copy_runtime_info(rv, new_rv);
    ov::replace_node(rv, new_rv);
    modified = true;
  }

  if (modified) {
    model->validate_nodes_and_infer_types();
  }
}

// Updated PatchStatefulDecoder function
void PatchStatefulDecoder(std::shared_ptr<ov::Model> model,
                          const bool should_add_kvcache_reorder,
                          std::unordered_map<std::string, int64_t>* out_var_seq_axes) {
  auto mla_caches = ExtractMlaCachePairs(model);

  // Use the dynamic pattern-based extraction logic for all non-MLA KV caches
  auto [parsed_key_value_output, key_value_output_names] =
      ExtractOutputKVTensors(model, mla_caches.matched_results);
  auto [parsed_key_value_input, not_kv_inputs, key_value_input_names] =
      ExtractInputKVTensors(model, mla_caches.matched_params, mla_caches.excluded_non_cache_params);

  if (key_value_input_names.size() != key_value_output_names.size()) {
    const auto input_count = key_value_input_names.size();
    const auto output_count = key_value_output_names.size();
    OVEP_THROW("Found different sizes between key_value_input_names (",
               input_count,
               ") and key_value_output_names (",
               output_count,
               "). They couldn't be paired.");
  }

  std::map<std::string, std::string> input_output_map = std::move(mla_caches.input_output_map);
  if (!key_value_input_names.empty()) {
    auto other_map = MatchKVTensors(key_value_input_names, parsed_key_value_input,
                                    key_value_output_names, parsed_key_value_output);
    input_output_map.merge(other_map);
  }

  std::vector<std::string> all_kv_input_names = std::move(key_value_input_names);
  all_kv_input_names.insert(all_kv_input_names.end(),
                            mla_caches.input_names.begin(),
                            mla_caches.input_names.end());

  OVEP_ENFORCE(!all_kv_input_names.empty() && !input_output_map.empty(),
               "No key_value_input_names or key_value_output_names found");

  // By default, batch is the 0 - th but chatglm uses 1 - st dimension as batch
  // TODO(ryan): Deduce from a model via ordinal reshape(? ) and topology
  // batch_dim = 1 if config.model_type == "chatglm" and not hasattr(config, "rope_ratio") else 0
  auto batch_dim = 0;

  // Infer per-cache sequence axis from graph connectivity before graph mutation so transposed
  // GQA value caches ([B, H, D, L]) reorder on axis 3 and unprovable layouts disable reorder.
  bool all_seq_axes_proven = false;
  const auto cache_seq_axes = InferAllCacheSeqAxes(model, all_kv_input_names, all_seq_axes_proven);

  std::unordered_map<std::string, int64_t> var_seq_axes;
  for (const auto& [past_name, present_name] : input_output_map) {
    if (const auto it = cache_seq_axes.find(past_name); it != cache_seq_axes.end()) {
      var_seq_axes[past_name + present_name] = it->second;
    }
  }
  if (out_var_seq_axes != nullptr) {
    *out_var_seq_axes = var_seq_axes;
  }

  const auto [batch_input_name, batch_from_length_count] = FindBatchInput(model);
  bool effective_should_add_kvcache_reorder = should_add_kvcache_reorder && all_seq_axes_proven;
  if (effective_should_add_kvcache_reorder &&
      !CanAttachDynamicBatchInitializers(model, all_kv_input_names, cache_seq_axes, batch_dim, batch_input_name)) {
    effective_should_add_kvcache_reorder = false;
  }

  FuseCacheReorder(model, not_kv_inputs, all_kv_input_names, batch_dim,
                   effective_should_add_kvcache_reorder, cache_seq_axes);
  MakeStateful(model, input_output_map);

  if (effective_should_add_kvcache_reorder) {
    AttachDynamicBatchReadValueInitializers(model, var_seq_axes, batch_dim,
                                            batch_input_name, batch_from_length_count);
  }
}

// Some other utility functions copied from OpenVINO GenAI
bool HasOpWithType(const std::shared_ptr<const ov::Model>& function, const std::string& type_name) {
  for (const auto& op : function->get_ops()) {
    if (op->get_type_name() == type_name) {
      return true;
    }
  }
  return false;
}

std::tuple<std::shared_ptr<ov::Node>, int64_t> FindLLMMatmul(const std::shared_ptr<ov::Model>& model) {
  auto last_node = model->output(0).get_node()->input_value(0).get_node_shared_ptr();
  std::shared_ptr<ov::Node> matmul = ov::as_type_ptr<ov::op::v0::MatMul>(last_node);

  // In the case of PagedAttention, all tokens are moved to the batch dimension,
  // and slicing/gathering must be performed accordingly.
  const bool pa_based_model = HasOpWithType(model, "PagedAttentionExtension");
  int64_t slice_gather_dim = pa_based_model ? 0 : 1;

  // There are several patterns for MatMul we are looking for:
  // MatMul -> Result
  // MatMul -> Add -> Result
  // MatMul -> Transpose -> Result
  // MatMul -> Divide -> Tanh -> Multiply -> Result
  // MatMul -> Convert -> Result
  if (!matmul) {
    if (auto add = ov::as_type_ptr<ov::op::v1::Add>(last_node)) {
      matmul = ov::as_type_ptr<ov::op::v0::MatMul>(add->input_value(0).get_node_shared_ptr());
    } else if (auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(last_node)) {
      matmul = ov::as_type_ptr<ov::op::v0::MatMul>(transpose->input_value(0).get_node_shared_ptr());
      auto order_constant = ov::as_type_ptr<ov::op::v0::Constant>(transpose->input_value(1).get_node_shared_ptr());
      if (!order_constant) {
        return std::make_tuple(nullptr, slice_gather_dim);
      }
      auto order = order_constant->get_axis_vector_val();
      if (slice_gather_dim < 0 || static_cast<size_t>(slice_gather_dim) >= order.size()) {
        return std::make_tuple(nullptr, slice_gather_dim);
      }
      slice_gather_dim = order[static_cast<size_t>(slice_gather_dim)];
    } else if (auto multiply = ov::as_type_ptr<ov::op::v1::Multiply>(last_node)) {
      if (auto tanh = ov::as_type_ptr<ov::op::v0::Tanh>(multiply->input_value(0).get_node_shared_ptr())) {
        if (auto divide = ov::as_type_ptr<ov::op::v1::Divide>(tanh->input_value(0).get_node_shared_ptr())) {
          matmul = ov::as_type_ptr<ov::op::v0::MatMul>(divide->input_value(0).get_node_shared_ptr());
        }
      }
    } else if (auto convert = ov::as_type_ptr<ov::op::v0::Convert>(last_node)) {
      matmul = ov::as_type_ptr<ov::op::v0::MatMul>(convert->input_value(0).get_node_shared_ptr());
    }
  }
  return std::make_tuple(matmul, slice_gather_dim);
}

void ApplySliceBeforeMatmulTransformation(std::shared_ptr<ov::Model> model) {
  std::shared_ptr<ov::Node> matmul = nullptr;
  int64_t slice_gather_dim = -1;
  std::tie(matmul, slice_gather_dim) = FindLLMMatmul(model);

  if (matmul && matmul->input(0).get_partial_shape().rank().get_length() == 3) {
    auto start = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1});
    auto stop = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-2});
    auto step = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{-1});
    auto axis = std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{slice_gather_dim});
    auto slice = std::make_shared<ov::op::v8::Slice>(matmul->input_value(0), start, stop, step, axis);
    matmul->input(0).replace_source_output(slice);
  }
}

void UpdateConfig(ov::AnyMap& config, const std::pair<std::string, ov::Any>& pair) {
  if (config.count(pair.first) == 0) {
    config.insert(pair);
  }
}

std::optional<ov::Any> PopOption(ov::AnyMap& config, const std::string& option_name) {
  if (auto it = config.find(option_name); it != config.end()) {
    std::optional<ov::Any> found = std::make_optional(it->second);
    config.erase(it);
    return found;
  }
  return std::nullopt;
}

void RenameKey(ov::AnyMap& config, const std::string& old_key, const std::string& new_key) {
  if (config.count(old_key) != 0) {
    auto opt_value = PopOption(config, old_key);
    config[new_key] = opt_value.value();
  }
}

KVAxesPosition GetKVAxesPos(std::shared_ptr<const ov::Model> model) {
  // Sequence length axis in key/values tensors. For most cases, the tensor shape is
  // [batch_size, num_kv_heads, seq_len, head_size]. Therefore, the sequence length axis
  // is usually at index 2, and the batch axis is at index 0.
  KVAxesPosition kv_pos{0u, 2u};

  // "ReadValue" node is KV cache representation in stateful model
  std::string kv_node_type_name = std::string(ov::op::v6::ReadValue::get_type_info_static().name);

  for (const auto& op : model->get_ops()) {
    // Check input size, as in LoRA adapters case it could be 0
    if (op->get_type_name() != kv_node_type_name || op->get_input_size() < 1) {
      continue;
    }

    // Shape example: [-1,4,0,64]
    auto shape = op->get_input_partial_shape(0);

    for (int64_t i = 0; i < shape.rank().get_length(); i++) {
      // Find axis = 0. This would be sequence length axis.
      if (shape[i] == 0) {
        kv_pos.seq_len = i;
      } else if (shape[i].is_dynamic()) {
        // Dynamic axis is a batch
        kv_pos.batch = i;
      }
    }
    break;
  }

  return kv_pos;
}

void UpdateNPUConfig(ov::AnyMap& config, const KVAxesPosition& kv_pos, const KVDesc& kv_desc) {
  UpdateConfig(config, {"NPU_USE_NPUW", "YES"});
  UpdateConfig(config, {"NPUW_LLM", "YES"});

  UpdateConfig(config, {"NPUW_LLM_BATCH_DIM", kv_pos.batch});
  UpdateConfig(config, {"NPUW_LLM_SEQ_LEN_DIM", kv_pos.seq_len});

  UpdateConfig(config, {"NPUW_LLM_MAX_PROMPT_LEN", kv_desc.max_prompt_len});
  UpdateConfig(config, {"NPUW_LLM_MIN_RESPONSE_LEN", kv_desc.min_response_len});

  UpdateConfig(config, {"CACHE_MODE", "OPTIMIZE_SPEED"});

  RenameKey(config, "++PREFILL_CONFIG", "++NPUW_LLM_PREFILL_CONFIG");
  RenameKey(config, "++GENERATE_CONFIG", "++NPUW_LLM_GENERATE_CONFIG");
  RenameKey(config, "PREFILL_CONFIG", "NPUW_LLM_PREFILL_CONFIG");
  RenameKey(config, "PREFILL_HINT", "NPUW_LLM_PREFILL_HINT");
  RenameKey(config, "GENERATE_CONFIG", "NPUW_LLM_GENERATE_CONFIG");
  RenameKey(config, "GENERATE_HINT", "NPUW_LLM_GENERATE_HINT");
}

std::optional<uint32_t> PopIntAndCast(ov::AnyMap& config, const std::string& key) {
  auto anyopt = PopOption(config, key);
  if (anyopt.has_value()) {
    const auto any = anyopt.value();
    int64_t value;
    // NB: Integer value coming from python has int64_t datatype
    if (any.is<int64_t>()) {
      value = any.as<int64_t>();
    } else if (any.is<int>()) {
      value = any.as<int>();
    } else if (any.is<std::string>()) {
      value = std::stoll(any.as<std::string>());
    } else {
      OVEP_THROW("Failed to extract ", key, ". Type mismatch: expected types: int, int64_t, or string");
    }
    OVEP_ENFORCE(value >= 0, key, " cannot be negative!");
    constexpr uint32_t max_uint32 = std::numeric_limits<uint32_t>::max();
    OVEP_ENFORCE(value <= static_cast<int64_t>(max_uint32),
                 key,
                 " exceeds the maximum supported value of ",
                 max_uint32);
    return std::make_optional(static_cast<uint32_t>(value));
  }
  return std::nullopt;
}

bool IsStateful(const std::shared_ptr<ov::Model>& model) {
  for (auto&& ptr : model->get_ordered_ops()) {
    if (ov::is_type<ov::op::v3::ReadValue>(ptr) ||
        ov::is_type<ov::op::v6::ReadValue>(ptr) ||
        ov::is_type<ov::op::v3::Assign>(ptr) ||
        ov::is_type<ov::op::v6::Assign>(ptr)) {
      return true;
    }
  }
  return false;
}

bool HasTensor(const ov::CompiledModel& compiled_model, const std::string& tensor_name) {
  for (const auto& input : compiled_model.inputs()) {
    const auto& names = input.get_names();
    if (names.find(tensor_name) != names.end()) {
      return true;
    }
  }
  return false;
}

template <typename T>
static void AppendAxis1Buffer(std::vector<T>& dst,
                              const T* src,
                              size_t batch_size,
                              size_t old_seq_len,
                              size_t append_seq_len,
                              size_t token_stride) {
  if (append_seq_len == 0 || batch_size == 0) {
    return;
  }
  const size_t new_seq_len = old_seq_len + append_seq_len;
  if (old_seq_len == 0) {
    dst.resize(batch_size * new_seq_len * token_stride);
    std::memcpy(dst.data(), src, dst.size() * sizeof(T));
    return;
  }
  if (batch_size == 1) {
    const size_t old_elems = old_seq_len * token_stride;
    const size_t add_elems = append_seq_len * token_stride;
    dst.resize(old_elems + add_elems);
    std::memcpy(dst.data() + old_elems, src, add_elems * sizeof(T));
    return;
  }
  std::vector<T> merged(batch_size * new_seq_len * token_stride);
  const size_t old_row = old_seq_len * token_stride;
  const size_t add_row = append_seq_len * token_stride;
  const size_t new_row = new_seq_len * token_stride;
  for (size_t b = 0; b < batch_size; ++b) {
    std::memcpy(merged.data() + b * new_row, dst.data() + b * old_row, old_row * sizeof(T));
    std::memcpy(merged.data() + b * new_row + old_row, src + b * add_row, add_row * sizeof(T));
  }
  dst = std::move(merged);
}

template <typename T>
static void TruncateAxis1Buffer(std::vector<T>& buf,
                                size_t batch_size,
                                size_t old_seq_len,
                                size_t new_seq_len,
                                size_t token_stride) {
  if (buf.empty()) {
    return;
  }
  if (new_seq_len == 0 || batch_size == 0) {
    buf.clear();
    return;
  }
  if (new_seq_len >= old_seq_len) {
    return;
  }
  const size_t old_row = old_seq_len * token_stride;
  const size_t new_row = new_seq_len * token_stride;
  for (size_t b = 0; b < batch_size; ++b) {
    std::memmove(buf.data() + b * new_row, buf.data() + b * old_row, new_row * sizeof(T));
  }
  buf.resize(batch_size * new_row);
}

void ChatHistoryCache::Reset() {
  batch_size_ = 0;
  token_count_ = 0;
  replay_next_ = false;
  input_ids_.clear();
  inputs_embeds_.clear();
  position_ids_.clear();
}

void ChatHistoryCache::AppendStepInputIds(const int64_t* ids_data,
                                          size_t batch_size,
                                          size_t seq_len,
                                          const int64_t* pos_data) {
  OVEP_ENFORCE(batch_size > 0, "ChatHistoryCache: batch_size must be positive");
  if (token_count_ > 0) {
    OVEP_ENFORCE(batch_size == batch_size_,
                 "ChatHistoryCache: batch size changed from ", batch_size_, " to ", batch_size,
                 " without kvcache_rewind(0)");
  } else {
    batch_size_ = batch_size;
  }
  const size_t old_seq = token_count_;
  AppendAxis1Buffer(input_ids_, ids_data, batch_size_, old_seq, seq_len, 1);
  if (pos_data != nullptr) {
    AppendAxis1Buffer(position_ids_, pos_data, batch_size_, old_seq, seq_len, 1);
  }
  token_count_ = old_seq + seq_len;
}

void ChatHistoryCache::AppendStepInputsEmbeds(const float* embeds_data,
                                              size_t batch_size,
                                              size_t seq_len,
                                              size_t hidden_size,
                                              const int64_t* pos_data) {
  OVEP_ENFORCE(batch_size > 0 && hidden_size > 0,
               "ChatHistoryCache: batch_size and hidden_size must be positive");
  if (token_count_ > 0) {
    OVEP_ENFORCE(batch_size == batch_size_,
                 "ChatHistoryCache: batch size changed from ", batch_size_, " to ", batch_size,
                 " without kvcache_rewind(0)");
  } else {
    batch_size_ = batch_size;
  }
  const size_t old_seq = token_count_;
  AppendAxis1Buffer(inputs_embeds_, embeds_data, batch_size_, old_seq, seq_len, hidden_size);
  if (pos_data != nullptr) {
    AppendAxis1Buffer(position_ids_, pos_data, batch_size_, old_seq, seq_len, 1);
  }
  token_count_ = old_seq + seq_len;
}

void ChatHistoryCache::Rewind(size_t token_index, bool is_embeds, size_t hidden_size) {
  if (token_index == 0) {
    Reset();
    return;
  }
  if (token_index < token_count_) {
    if (is_embeds) {
      TruncateAxis1Buffer(inputs_embeds_, batch_size_, token_count_, token_index, hidden_size);
    } else {
      TruncateAxis1Buffer(input_ids_, batch_size_, token_count_, token_index, 1);
    }
    TruncateAxis1Buffer(position_ids_, batch_size_, token_count_, token_index, 1);
    token_count_ = token_index;
  }
  replay_next_ = (token_count_ > 0);
}

bool ChatHistoryCache::NeedsReplay(size_t current_seq_len) const {
  return (current_seq_len > 1 && current_seq_len != token_count_) ||
         (replay_next_ && token_count_ > current_seq_len);
}

}  // namespace openvino_ep
}  // namespace onnxruntime
