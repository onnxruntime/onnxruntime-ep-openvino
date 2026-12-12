// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstring>
#include <format>
#include <limits>
#include <queue>
#include <string_view>
#include <unordered_set>

#include "ov_utils.h"
#include "ov_stateful_patch_utils.h"
#include "openvino/core/symbol.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/binary_elementwise_arithmetic.hpp"
#include "openvino/op/util/gather_base.hpp"
#include "openvino/op/util/read_value_base.hpp"
#include "openvino/op/util/scatter_elements_update_base.hpp"
#include "openvino/op/util/unary_elementwise_arithmetic.hpp"
#include "openvino/runtime/compiled_model.hpp"
#include "openvino/runtime/remote_tensor.hpp"

namespace onnxruntime {
namespace openvino_ep {

void LogBasicModelInfo(const std::shared_ptr<const ov::Model>& model) {
  std::cout << "Model Name: " << model->get_friendly_name() << std::endl;

  // Log detailed information about model inputs and outputs
  auto inputs = model->inputs();
  auto outputs = model->outputs();

  std::cout << "\tInputs: " << std::endl;
  for (const ov::Output<const ov::Node>& input : inputs) {
    const std::string name = input.get_any_name();
    const ov::element::Type type = input.get_element_type();
    const ov::PartialShape shape = input.get_partial_shape();
    const ov::Layout layout = ov::layout::get_layout(input);

    std::cout << "\t\t" << name << ", " << type << ", " << shape << ", " << layout.to_string() << std::endl;
  }

  std::cout << "\tOutputs: " << std::endl;
  for (const ov::Output<const ov::Node>& output : outputs) {
    const std::string name = output.get_any_name();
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

std::string GetInputOutputName(std::shared_ptr<ov::Model> ov_model,
                               const std::vector<std::string>& candidate_names) {
  for (const auto& name : candidate_names) {
    if (ModelHasInputOutputNames(ov_model, name)) {
      return name;
    }
  }
  // Return the first candidate as default if none are found
  return candidate_names.empty() ? "" : candidate_names[0];
}

void FuseCacheReorder(std::shared_ptr<ov::Model> ov_model,
                      std::vector<std::string>& not_kv_inputs,
                      const std::vector<std::string>& key_value_input_names,
                      int gather_dim,
                      const bool should_add_kvcache_reorder) {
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

  std::string main_input_name = GetInputOutputName(ov_model, input_name_candidates);
  auto input_batch = ov_model->input(main_input_name).get_partial_shape()[0];
  auto update_shape = ov_model->input(key_value_input_names[0]).get_partial_shape();

  std::shared_ptr<ov::opset13::Parameter> beam_idx;
  std::shared_ptr<ov::opset13::Parameter> src_idx;
  std::shared_ptr<ov::opset13::Parameter> dst_idx;

  if (should_add_kvcache_reorder) {
    // Reorder index length is independent of cache capacity (0 on normal decode, N on reorder).
    src_idx = std::make_shared<ov::opset13::Parameter>(ov::element::i32, ov::PartialShape({ov::Dimension::dynamic()}));
    src_idx->set_friendly_name("src_idx");
    src_idx->output(0).get_tensor().add_names({"src_idx"});
    ov_model->add_parameters({src_idx});
    not_kv_inputs.push_back(src_idx->get_friendly_name());

    // Keep dst_idx directly connected with update_shape's batch dimension so backend
    // KVCacheFusion matchers see a Parameter feeding ScatterElementsUpdate directly.
    const ov::PartialShape dst_param_shape{
        update_shape[0],
        update_shape[1],
        ov::Dimension::dynamic(),
        update_shape[3]};
    dst_idx = std::make_shared<ov::opset13::Parameter>(ov::element::i32, dst_param_shape);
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

  // Go over all cache parameters and fuse _reorder_cache with indices provided by the new parameter beam_idx
  for (const auto& input_name : key_value_input_names) {
    auto parameter_output_port = ov_model->input(input_name);
    auto consumers = parameter_output_port.get_target_inputs();

    std::shared_ptr<ov::Node> output_node;
    if (should_add_kvcache_reorder) {
      auto updatekv_gather_op =
          std::make_shared<ov::opset13::Gather>(parameter_output_port,
                                                src_idx,
                                                ov::opset13::Constant::create(ov::element::i64, {}, {2}));

      auto updatekv_op = std::make_shared<ov::opset12::ScatterElementsUpdate>(parameter_output_port,
                                                                              dst_idx,
                                                                              updatekv_gather_op,
                                                                              ov::opset13::Constant::create(ov::element::i64, {}, {2}));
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

namespace {

std::shared_ptr<ov::op::util::ReadValueBase> FindSourceReadValue(ov::Output<ov::Node> output) {
  std::unordered_set<const ov::Node*> visited;
  while (auto* node = output.get_node()) {
    if (!visited.insert(node).second) {
      return nullptr;
    }
    if (auto rv = ov::as_type_ptr<ov::op::util::ReadValueBase>(output.get_node_shared_ptr())) {
      return rv;
    }
    if (ov::is_type<ov::op::v0::Convert>(node) && node->get_input_size() == 1) {
      output = node->input_value(0);
      continue;
    }
    return nullptr;
  }
  return nullptr;
}

bool HasCompatibleSequenceAxis2Consumers(const ov::Output<ov::Node>& kv_param) {
  std::queue<ov::Output<ov::Node>> worklist;
  std::unordered_set<const ov::Node*> visited;
  worklist.push(kv_param);
  visited.insert(kv_param.get_node());

  while (!worklist.empty()) {
    auto current = worklist.front();
    worklist.pop();

    for (const auto& consumer_input : current.get_target_inputs()) {
      auto* node = consumer_input.get_node();
      if (node == nullptr) {
        continue;
      }

      // Metadata-only shape queries do not change KV cache layout.
      if (ov::is_type<ov::op::v0::ShapeOf>(node) || ov::is_type<ov::op::v3::ShapeOf>(node)) {
        continue;
      }

      if (ov::is_type<ov::op::v1::Transpose>(node)) {
        if (node->get_input_size() < 2) {
          return false;
        }
        auto order_const = ov::as_type_ptr<ov::op::v0::Constant>(node->input_value(1).get_node_shared_ptr());
        if (!order_const) {
          return false;
        }
        const auto perm = order_const->cast_vector<int64_t>();
        if (perm != std::vector<int64_t>{0, 1, 2, 3}) {
          return false;
        }
        if (visited.insert(node).second) {
          worklist.push(node->output(0));
        }
        continue;
      }

      if (ov::is_type<ov::op::v1::Reshape>(node) ||
          ov::is_type<ov::op::v0::Squeeze>(node) ||
          ov::is_type<ov::op::v0::Unsqueeze>(node)) {
        return false;
      }

      if (auto* concat = ov::as_type<ov::op::v0::Concat>(node)) {
        int64_t axis = concat->get_axis();
        if (axis < 0) {
          axis += 4;
        }
        if (axis != 2) {
          return false;
        }
        continue;
      }

      if (std::string_view(node->get_type_name()).find("GroupQueryAttention") != std::string_view::npos) {
        const size_t port = consumer_input.get_index();
        if (port != 3 && port != 4) {
          return false;
        }
        continue;
      }

      if (ov::is_type<ov::op::v8::Slice>(node)) {
        if (node->get_input_size() >= 5) {
          auto axes_const = ov::as_type_ptr<ov::op::v0::Constant>(node->input_value(4).get_node_shared_ptr());
          if (!axes_const) {
            return false;
          }
          const auto axes = axes_const->cast_vector<int64_t>();
          bool slices_axis_2 = false;
          for (int64_t axis : axes) {
            if (axis < 0) {
              axis += 4;
            }
            if (axis == 2) {
              slices_axis_2 = true;
            }
          }
          if (!slices_axis_2) {
            return false;
          }
        }
        continue;
      }

      // Walk through rank-preserving transparent ops (Convert, simple elementwise ops)
      // so delayed layout changes such as Convert -> Transpose are also caught.
      if (ov::is_type<ov::op::v0::Convert>(node) ||
          ov::is_type<ov::op::util::UnaryElementwiseArithmetic>(node) ||
          ov::is_type<ov::op::util::BinaryElementwiseArithmetic>(node)) {
        const auto& out_pshape = node->get_output_partial_shape(0);
        if (!out_pshape.rank().is_static() || out_pshape.rank().get_length() != 4) {
          return false;
        }
        if (visited.insert(node).second) {
          worklist.push(node->output(0));
        }
        continue;
      }
    }
  }

  return true;
}

}  // namespace

std::unordered_set<std::string> CollectReorderKVVariableIds(const std::shared_ptr<const ov::Model>& model,
                                                            bool* all_have_init_value) {
  std::unordered_set<std::string> variable_ids;
  if (all_have_init_value != nullptr) {
    *all_have_init_value = false;
  }
  if (!model) {
    return variable_ids;
  }

  std::shared_ptr<ov::op::v0::Parameter> src_param;
  std::shared_ptr<ov::op::v0::Parameter> dst_param;
  for (const auto& param : model->get_parameters()) {
    const auto& names = param->output(0).get_names();
    if (names.count("src_idx") > 0 || param->get_friendly_name() == "src_idx") {
      src_param = param;
    }
    if (names.count("dst_idx") > 0 || param->get_friendly_name() == "dst_idx") {
      dst_param = param;
    }
  }

  bool any_collected = false;
  bool all_init = true;
  auto record_read_value = [&](const ov::Output<ov::Node>& data_input) {
    if (auto rv = FindSourceReadValue(data_input)) {
      variable_ids.insert(rv->get_variable_id());
      any_collected = true;
      if (rv->get_input_size() == 0) {
        all_init = false;
      }
    }
  };

  if (src_param) {
    for (const auto& target_input : src_param->output(0).get_target_inputs()) {
      auto* node = target_input.get_node();
      if (node != nullptr && target_input.get_index() == 1 &&
          ov::is_type<ov::op::util::GatherBase>(node) && node->get_input_size() >= 2) {
        record_read_value(node->input_value(0));
      }
    }
  }

  if (dst_param) {
    for (const auto& target_input : dst_param->output(0).get_target_inputs()) {
      auto* node = target_input.get_node();
      if (node != nullptr && target_input.get_index() == 1 &&
          ov::is_type<ov::op::util::ScatterElementsUpdateBase>(node) && node->get_input_size() >= 3) {
        record_read_value(node->input_value(0));
      }
    }
  }

  if (all_have_init_value != nullptr) {
    *all_have_init_value = any_collected && all_init;
  }
  return variable_ids;
}

std::optional<std::string> ValidateKVCacheReorderStates(
    ov::InferRequest& infer_request,
    size_t kv_num_heads,
    size_t kv_head_size,
    const std::vector<int32_t>& src_indices,
    const std::vector<int32_t>& dst_indices,
    size_t& out_batch_size,
    const std::unordered_set<std::string>* target_state_names) {
  if (src_indices.size() != dst_indices.size()) {
    return std::format("KV cache reorder source and destination index counts must match ({} vs {})",
                       src_indices.size(), dst_indices.size());
  }

  std::unordered_set<int32_t> seen_dst;
  seen_dst.reserve(dst_indices.size());
  for (size_t i = 0; i < src_indices.size(); ++i) {
    if (src_indices[i] < 0 || dst_indices[i] < 0) {
      return std::format("KV cache reorder indices must be non-negative (src={}, dst={})",
                         src_indices[i], dst_indices[i]);
    }
    if (!seen_dst.insert(dst_indices[i]).second) {
      return std::format("KV cache reorder destination indices must be unique (duplicate dst={})",
                         dst_indices[i]);
    }
  }

  // Only inspect runtime KV states on a real reorder (non-empty indices) so normal decode stays zero-copy.
  auto states = infer_request.query_state();
  const bool filter_states = (target_state_names != nullptr && !target_state_names->empty());

  std::optional<size_t> expected_batch;
  std::optional<size_t> expected_seq_len;
  std::unordered_set<std::string> matched_targets;
  size_t validated_count = 0;

  for (auto& state : states) {
    const std::string state_name = state.get_name();
    if (filter_states && target_state_names->find(state_name) == target_state_names->end()) {
      continue;
    }

    const auto state_shape = state.get_state().get_shape();
    if (state_shape.size() != 4) {
      return std::format("KV cache reorder expected rank-4 KV state '{}', got rank {}",
                         state_name, state_shape.size());
    }
    if (state_shape[1] != kv_num_heads || state_shape[3] != kv_head_size) {
      return std::format("KV cache reorder state '{}' shape [{}, {}, {}, {}] mismatches expected [*, {}, *, {}]",
                         state_name, state_shape[0], state_shape[1], state_shape[2], state_shape[3],
                         kv_num_heads, kv_head_size);
    }
    if (state_shape[0] == 0) {
      return std::format("KV cache reorder state '{}' has empty batch dimension", state_name);
    }

    if (!expected_batch.has_value()) {
      expected_batch = state_shape[0];
      expected_seq_len = state_shape[2];
    } else {
      if (state_shape[0] != *expected_batch) {
        return std::format("KV cache reorder requires matching batch size across KV states ({} vs {} for '{}')",
                           *expected_batch, state_shape[0], state_name);
      }
      if (state_shape[2] != *expected_seq_len) {
        return std::format(
            "KV cache reorder requires matching runtime sequence length across KV states ({} vs {} for '{}')",
            *expected_seq_len, state_shape[2], state_name);
      }
    }

    ++validated_count;
    if (filter_states) {
      matched_targets.insert(state_name);
    }
  }

  if (validated_count == 0) {
    return "KV cache reorder requires at least one initialized KV state";
  }
  if (filter_states && matched_targets.size() != target_state_names->size()) {
    return std::format("KV cache reorder expected {} participating KV states, found {}",
                       target_state_names->size(), matched_targets.size());
  }

  const size_t seq_len = *expected_seq_len;
  for (size_t i = 0; i < src_indices.size(); ++i) {
    if (static_cast<size_t>(src_indices[i]) >= seq_len || static_cast<size_t>(dst_indices[i]) >= seq_len) {
      return std::format("KV cache reorder index out of bounds for runtime sequence length {} (src={}, dst={})",
                         seq_len, src_indices[i], dst_indices[i]);
    }
  }

  out_batch_size = *expected_batch;
  return std::nullopt;
}

void StatefulChatHistoryCache::Configure(bool is_embeds, size_t embeds_hidden_size, bool has_position_ids) {
  is_embeds_ = is_embeds;
  embeds_hidden_size_ = embeds_hidden_size;
  has_position_ids_ = has_position_ids;
  cached_input_ids_.clear();
  cached_inputs_embeds_.clear();
  cached_position_ids_.clear();
}

size_t StatefulChatHistoryCache::CachedBatchSize() const {
  return is_embeds_ ? cached_inputs_embeds_.size() : cached_input_ids_.size();
}

size_t StatefulChatHistoryCache::CachedSeqLen() const {
  if (is_embeds_) {
    if (cached_inputs_embeds_.empty() || embeds_hidden_size_ == 0) {
      return 0;
    }
    return cached_inputs_embeds_[0].size() / embeds_hidden_size_;
  }
  return cached_input_ids_.empty() ? 0 : cached_input_ids_[0].size();
}

std::optional<std::string> StatefulChatHistoryCache::InspectStep(
    const ov::Tensor& primary_tensor,
    const ov::Tensor* position_ids_tensor,
    bool& out_will_replay_and_reset) const {
  out_will_replay_and_reset = false;

  const auto expected_type = is_embeds_ ? ov::element::f32 : ov::element::i64;
  if (primary_tensor.get_element_type() != expected_type) {
    return std::format("Full chat history caching expected element type {}, got {}",
                       expected_type.to_string(), primary_tensor.get_element_type().to_string());
  }

  const auto primary_shape = primary_tensor.get_shape();
  const size_t expected_rank = is_embeds_ ? 3 : 2;
  if (primary_shape.size() != expected_rank) {
    return std::format("Primary sequence tensor must have rank {}, got rank {}",
                       expected_rank, primary_shape.size());
  }
  if (primary_shape[0] == 0) {
    return "Primary sequence tensor batch dimension must be positive";
  }
  if (is_embeds_ && (embeds_hidden_size_ == 0 || primary_shape[2] != embeds_hidden_size_)) {
    return std::format("'inputs_embeds' hidden-size dimension ({}) mismatches expected {}",
                       primary_shape[2], embeds_hidden_size_);
  }

  const size_t cached_batch = CachedBatchSize();
  if (cached_batch != 0 && primary_shape[0] != cached_batch) {
    return std::format(
        "Full chat history caching requires a constant batch size across steps (cached {}, got {})",
        cached_batch, primary_shape[0]);
  }

  if (has_position_ids_ && position_ids_tensor != nullptr) {
    if (position_ids_tensor->get_element_type() != ov::element::i64) {
      return std::format("'position_ids' tensor must have element type i64, got {}",
                         position_ids_tensor->get_element_type().to_string());
    }
    const auto pos_shape = position_ids_tensor->get_shape();
    if (pos_shape.size() != 2) {
      return std::format("'position_ids' tensor must have rank 2, got rank {}", pos_shape.size());
    }
    if (pos_shape[0] == 0) {
      return "'position_ids' batch dimension must be positive";
    }
    if (pos_shape[1] != primary_shape[1]) {
      return std::format("'position_ids' sequence length ({}) mismatches primary sequence length ({})",
                         pos_shape[1], primary_shape[1]);
    }
    if (!cached_position_ids_.empty() && pos_shape[0] != cached_position_ids_.size()) {
      return std::format("'position_ids' batch size changed across steps (cached {}, got {})",
                         cached_position_ids_.size(), pos_shape[0]);
    }
  }

  const size_t current_token_count = primary_shape[1];
  const size_t existing_seq_len = CachedSeqLen();
  out_will_replay_and_reset = (current_token_count > 1) && (existing_seq_len > 0);
  return std::nullopt;
}

namespace {

template <typename T>
void AppendRowsFromTensor(const ov::Tensor& tensor,
                          size_t batch,
                          size_t row_elems,
                          std::vector<std::vector<T>>& cache) {
  if (cache.empty()) {
    cache.resize(batch);
  }
  if (row_elems == 0) {
    return;
  }
  if (batch == 1) {
    auto& row = cache[0];
    const size_t old_size = row.size();
    OVEP_ENFORCE(row_elems <= row.max_size() - old_size, "StatefulChatHistoryCache: cache size overflow");
    row.resize(old_size + row_elems);
    // Remote inputs require a device-to-host copy before chat history can read them.
    ov::Tensor host_view(tensor.get_element_type(), tensor.get_shape(), row.data() + old_size);
    tensor.copy_to(host_view);
    return;
  }

  ov::Tensor host_copy;
  const T* src = nullptr;
  if (tensor.is<ov::RemoteTensor>()) {
    host_copy = ov::Tensor(tensor.get_element_type(), tensor.get_shape());
    tensor.copy_to(host_copy);
    src = host_copy.data<T>();
  } else {
    src = tensor.data<T>();
  }
  for (size_t b = 0; b < batch; ++b) {
    auto& row = cache[b];
    const size_t old_size = row.size();
    OVEP_ENFORCE(row_elems <= row.max_size() - old_size, "StatefulChatHistoryCache: cache size overflow");
    row.resize(old_size + row_elems);
    std::memcpy(row.data() + old_size, src + b * row_elems, row_elems * sizeof(T));
  }
}

}  // namespace

void StatefulChatHistoryCache::AppendStep(const ov::Tensor& primary_tensor,
                                          const ov::Tensor* position_ids_tensor) {
  const auto primary_shape = primary_tensor.get_shape();
  const size_t batch = primary_shape[0];
  const size_t seq = primary_shape[1];

  if (is_embeds_) {
    AppendRowsFromTensor(primary_tensor, batch, seq * embeds_hidden_size_, cached_inputs_embeds_);
  } else {
    AppendRowsFromTensor(primary_tensor, batch, seq, cached_input_ids_);
  }

  if (has_position_ids_ && position_ids_tensor != nullptr) {
    const auto pos_shape = position_ids_tensor->get_shape();
    AppendRowsFromTensor(*position_ids_tensor, pos_shape[0], pos_shape[1], cached_position_ids_);
  }
}

ov::Tensor StatefulChatHistoryCache::BuildPrimaryReplayTensor(const ov::element::Type& element_type) const {
  const size_t batch = CachedBatchSize();
  const size_t seq = CachedSeqLen();
  if (is_embeds_) {
    ov::Tensor out(element_type, {batch, seq, embeds_hidden_size_});
    auto* dst = out.data<float>();
    const size_t row_elems = seq * embeds_hidden_size_;
    for (size_t b = 0; b < batch; ++b) {
      if (row_elems > 0) {
        std::memcpy(dst + b * row_elems, cached_inputs_embeds_[b].data(), row_elems * sizeof(float));
      }
    }
    return out;
  }

  ov::Tensor out(element_type, {batch, seq});
  auto* dst = out.data<int64_t>();
  for (size_t b = 0; b < batch; ++b) {
    if (seq > 0) {
      std::memcpy(dst + b * seq, cached_input_ids_[b].data(), seq * sizeof(int64_t));
    }
  }
  return out;
}

ov::Tensor StatefulChatHistoryCache::BuildPositionIdsReplayTensor(const ov::element::Type& element_type) const {
  const size_t batch = cached_position_ids_.size();
  const size_t seq = batch > 0 ? cached_position_ids_[0].size() : 0;
  ov::Tensor out(element_type, {batch, seq});
  auto* dst = out.data<int64_t>();
  for (size_t b = 0; b < batch; ++b) {
    if (seq > 0) {
      std::memcpy(dst + b * seq, cached_position_ids_[b].data(), seq * sizeof(int64_t));
    }
  }
  return out;
}

std::optional<std::string> StatefulChatHistoryCache::Rewind(size_t index) {
  if (index == 0) {
    cached_input_ids_.clear();
    cached_inputs_embeds_.clear();
    cached_position_ids_.clear();
    return std::nullopt;
  }

  if (is_embeds_) {
    if (embeds_hidden_size_ != 0 && index > std::numeric_limits<size_t>::max() / embeds_hidden_size_) {
      return "KVCacheRewind: 'index * embeds_hidden_size_' would overflow";
    }
    const size_t target_elems = index * embeds_hidden_size_;
    for (auto& row : cached_inputs_embeds_) {
      if (row.size() > target_elems) {
        row.resize(target_elems);
      }
    }
  } else {
    for (auto& row : cached_input_ids_) {
      if (row.size() > index) {
        row.resize(index);
      }
    }
  }

  for (auto& row : cached_position_ids_) {
    if (row.size() > index) {
      row.resize(index);
    }
  }

  return std::nullopt;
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
      if (!t.empty() && std::all_of(t.begin(), t.end(), ::isdigit)) {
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

// Helper function to parse output names
//
// Example: Given output names ["present_key_cross_0", "present_key_cross_1", "present_value_cross_0", "present_value_cross_1", "logits"]
//   key_value_output_names = ["present_key_cross_0", "present_key_cross_1", "present_value_cross_0", "present_value_cross_1"]
//   parsed_key_value_output = [["present", "key", "cross", "0"], ["present", "key", "cross", "1"], ["present", "value", "cross", "0"], ["present", "value", "cross", "1"]]
std::pair<std::vector<std::vector<std::string>>, std::vector<std::string>> ExtractOutputKVTensors(const std::shared_ptr<ov::Model>& model) {
  std::vector<std::vector<std::string>> parsed_key_value_output;
  std::vector<std::string> key_value_output_names;

  for (const ov::Output<ov::Node>& output : model->outputs()) {
    const auto& names = output.get_names();

    for (const auto& name : names) {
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
    const std::shared_ptr<ov::Model>& model) {
  std::vector<std::vector<std::string>> parsed_key_value_input;
  std::vector<std::string> not_kv_inputs;
  std::vector<std::string> kv_inputs;

  for (const ov::Output<ov::Node>& input : model->inputs()) {
    const auto& names = input.get_names();
    const std::string input_name = input.get_any_name();
    bool found = false;

    for (const auto& name : names) {
      std::vector<std::string> parsed_name = ParseInputOutput(name);

      bool has_layer = std::any_of(parsed_name.begin(), parsed_name.end(), [](const std::string& t) {
        return !t.empty() && std::all_of(t.begin(), t.end(), ::isdigit);
      });
      bool has_past_key_value = std::any_of(parsed_name.begin(), parsed_name.end(), [](const std::string& t) {
        return t == "past" || t == "key" || t == "value";
      });

      if (has_layer && has_past_key_value) {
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

// Updated PatchStatefulDecoder function
void PatchStatefulDecoder(std::shared_ptr<ov::Model> model, const bool should_add_kvcache_reorder) {
  // Use the dynamic pattern-based extraction logic
  auto [parsed_key_value_output, key_value_output_names] = ExtractOutputKVTensors(model);
  auto [parsed_key_value_input, not_kv_inputs, key_value_input_names] = ExtractInputKVTensors(model);

  OVEP_ENFORCE(!key_value_input_names.empty() && !key_value_output_names.empty(),
               "No key_value_input_names or key_value_output_names found");
  if (key_value_input_names.size() != key_value_output_names.size()) {
    const auto input_count = key_value_input_names.size();
    const auto output_count = key_value_output_names.size();
    OVEP_THROW("Found different sizes between key_value_input_names (",
               input_count,
               ") and key_value_output_names (",
               output_count,
               "). They couldn't be paired.");
  }

  std::map<std::string, std::string> input_output_map = MatchKVTensors(key_value_input_names, parsed_key_value_input, key_value_output_names, parsed_key_value_output);

  // FuseCacheReorder builds a single rank-4 dst_idx from key_value_input_names[0] and applies it to every
  // cache input; disable it for non-rank-4, dynamic head/head_dim, or mismatched shapes/symbols.
  // When both seq-dim symbols are absent (e.g., stripped by ONNX FE / OVEP delegate), allow reorder
  // and validate runtime state shapes and indices only when an actual reorder is requested.
  bool can_add_kvcache_reorder = should_add_kvcache_reorder;
  if (can_add_kvcache_reorder) {
    const auto& first_input = model->input(key_value_input_names[0]);
    const auto& first_shape = first_input.get_partial_shape();
    if (!first_shape.rank().is_static() || first_shape.rank().get_length() != 4 ||
        !first_shape[1].is_static() || !first_shape[3].is_static() ||
        !HasCompatibleSequenceAxis2Consumers(first_input)) {
      can_add_kvcache_reorder = false;
    } else {
      for (size_t i = 1; i < key_value_input_names.size(); ++i) {
        const auto& kv_input = model->input(key_value_input_names[i]);
        const auto& shape = kv_input.get_partial_shape();
        if (shape != first_shape) {
          can_add_kvcache_reorder = false;
          break;
        }
        if (first_shape[0].is_dynamic() &&
            (first_shape[0].has_symbol() != shape[0].has_symbol() ||
             (first_shape[0].has_symbol() &&
              !ov::symbol::are_equal(first_shape[0].get_symbol(), shape[0].get_symbol())))) {
          can_add_kvcache_reorder = false;
          break;
        }
        if (first_shape[2].is_dynamic() &&
            (first_shape[2].has_symbol() != shape[2].has_symbol() ||
             (first_shape[2].has_symbol() &&
              !ov::symbol::are_equal(first_shape[2].get_symbol(), shape[2].get_symbol())))) {
          can_add_kvcache_reorder = false;
          break;
        }
        if (!HasCompatibleSequenceAxis2Consumers(kv_input)) {
          can_add_kvcache_reorder = false;
          break;
        }
      }
    }
  }

  // By default, batch is the 0 - th but chatglm uses 1 - st dimension as batch
  // TODO(ryan): Deduce from a model via ordinal reshape(? ) and topology
  // batch_dim = 1 if config.model_type == "chatglm" and not hasattr(config, "rope_ratio") else 0
  auto batch_dim = 0;
  FuseCacheReorder(model, not_kv_inputs, key_value_input_names, batch_dim, can_add_kvcache_reorder);
  MakeStateful(model, input_output_map);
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

}  // namespace openvino_ep
}  // namespace onnxruntime
