// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "openvino/pass/manager.hpp"
#include "openvino/pass/make_stateful.hpp"
#include "openvino/opsets/opset12.hpp"
#include "openvino/opsets/opset13.hpp"
#include "openvino/runtime/infer_request.hpp"

namespace onnxruntime {
namespace openvino_ep {

void LogBasicModelInfo(const std::shared_ptr<const ov::Model>& model);

bool ModelHasInputOutputNames(std::shared_ptr<ov::Model> model, const std::string& name_to_match);

void FuseCacheReorder(std::shared_ptr<ov::Model> ov_model,
                      std::vector<std::string>& not_kv_inputs,
                      const std::vector<std::string>& key_value_input_names,
                      int gather_dim,
                      const bool should_add_kvcache_reorder = false);

std::unordered_set<std::string> CollectReorderKVVariableIds(const std::shared_ptr<const ov::Model>& model,
                                                            bool* all_have_init_value = nullptr);

std::optional<std::string> ValidateKVCacheReorderStates(
    ov::InferRequest& infer_request,
    size_t kv_num_heads,
    size_t kv_head_size,
    const std::vector<int32_t>& src_indices,
    const std::vector<int32_t>& dst_indices,
    size_t& out_batch_size,
    const std::unordered_set<std::string>* target_state_names = nullptr);

class StatefulChatHistoryCache {
 public:
  void Configure(bool is_embeds, size_t embeds_hidden_size, bool has_position_ids);

  bool IsEmbeds() const { return is_embeds_; }
  size_t CachedBatchSize() const;
  size_t CachedSeqLen() const;
  bool HasCachedPositionIds() const { return !cached_position_ids_.empty(); }

  std::optional<std::string> InspectStep(const ov::Tensor& primary_tensor,
                                         const ov::Tensor* position_ids_tensor,
                                         bool& out_will_replay_and_reset) const;

  void AppendStep(const ov::Tensor& primary_tensor, const ov::Tensor* position_ids_tensor);

  ov::Tensor BuildPrimaryReplayTensor(const ov::element::Type& element_type) const;
  ov::Tensor BuildPositionIdsReplayTensor(const ov::element::Type& element_type) const;

  std::optional<std::string> Rewind(size_t index);

 private:
  bool is_embeds_ = false;
  size_t embeds_hidden_size_ = 0;
  bool has_position_ids_ = false;
  std::vector<std::vector<int64_t>> cached_input_ids_;
  std::vector<std::vector<float>> cached_inputs_embeds_;
  std::vector<std::vector<int64_t>> cached_position_ids_;
};

void MakeStateful(std::shared_ptr<ov::Model>& ov_model,
                  const std::map<std::string, std::string>& input_output_map);

void PatchStatefulDecoder(std::shared_ptr<ov::Model> model, const bool should_add_kvcache_reorder = false);

bool HasOpWithType(const std::shared_ptr<const ov::Model>& function, const std::string& type_name);

std::tuple<std::shared_ptr<ov::Node>, int64_t> FindLLMMatmul(const std::shared_ptr<ov::Model>& model);

void ApplySliceBeforeMatmulTransformation(std::shared_ptr<ov::Model> model);

void UpdateConfig(ov::AnyMap& config, const std::pair<std::string, ov::Any>& pair);

std::optional<ov::Any> PopOption(ov::AnyMap& config, const std::string& option_name);

void RenameKey(ov::AnyMap& config, const std::string& old_key, const std::string& new_key);

struct KVAxesPosition {
  size_t batch;
  size_t seq_len;
};

KVAxesPosition GetKVAxesPos(std::shared_ptr<const ov::Model> model);

struct KVDesc {
  uint32_t max_prompt_len;
  uint32_t min_response_len;
};

void UpdateNPUConfig(ov::AnyMap& config, const KVAxesPosition& kv_pos, const KVDesc& kv_desc);

std::optional<uint32_t> PopIntAndCast(ov::AnyMap& config, const std::string& key);

bool IsStateful(const std::shared_ptr<ov::Model>& model);

bool HasTensor(const ov::CompiledModel& compiled_model, const std::string& tensor_name);
;

}  // namespace openvino_ep
}  // namespace onnxruntime
