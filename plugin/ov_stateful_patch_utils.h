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
#include <unordered_map>
#include <utility>
#include <vector>

#include "openvino/pass/manager.hpp"
#include "openvino/pass/make_stateful.hpp"
#include "openvino/opsets/opset12.hpp"
#include "openvino/opsets/opset13.hpp"

namespace onnxruntime {
namespace openvino_ep {

void LogBasicModelInfo(const std::shared_ptr<const ov::Model>& model);

bool ModelHasInputOutputNames(std::shared_ptr<ov::Model> model, const std::string& name_to_match);

// Finds a batch-bearing graph Parameter for dynamic runtime batch resolution.
// Returns {input_name, from_length_count} where from_length_count == true means batch size
// equals the total element count (e.g. seqlens_k), and false means batch size is axis 0.
std::pair<std::string, bool> FindBatchInput(const std::shared_ptr<const ov::Model>& model);

void FuseCacheReorder(std::shared_ptr<ov::Model> ov_model,
                      std::vector<std::string>& not_kv_inputs,
                      const std::vector<std::string>& key_value_input_names,
                      int gather_dim,
                      const bool should_add_kvcache_reorder = false,
                      const std::unordered_map<std::string, int64_t>& cache_seq_axes = {});

void MakeStateful(std::shared_ptr<ov::Model>& ov_model,
                  const std::map<std::string, std::string>& input_output_map);

void PatchStatefulDecoder(std::shared_ptr<ov::Model> model,
                          const bool should_add_kvcache_reorder = false,
                          std::unordered_map<std::string, int64_t>* out_var_seq_axes = nullptr);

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

// Batch-aware axis-1 history cache used when prefill replays full chat history (GPU/NPU).
class ChatHistoryCache {
 public:
  void Reset();
  void AppendStepInputIds(const int64_t* ids_data, size_t batch_size, size_t seq_len,
                          const int64_t* pos_data = nullptr);
  void AppendStepInputsEmbeds(const float* embeds_data, size_t batch_size, size_t seq_len, size_t hidden_size,
                              const int64_t* pos_data = nullptr);
  void Rewind(size_t token_index, bool is_embeds, size_t hidden_size);

  size_t BatchSize() const { return batch_size_; }
  size_t TokenCount() const { return token_count_; }
  bool NeedsReplay(size_t current_seq_len) const;
  void ClearReplayRequired() { replay_next_ = false; }

  const std::vector<int64_t>& InputIds() const { return input_ids_; }
  const std::vector<float>& InputsEmbeds() const { return inputs_embeds_; }
  const std::vector<int64_t>& PositionIds() const { return position_ids_; }

 private:
  size_t batch_size_ = 0;
  size_t token_count_ = 0;
  bool replay_next_ = false;
  std::vector<int64_t> input_ids_;
  std::vector<float> inputs_embeds_;
  std::vector<int64_t> position_ids_;
};

}  // namespace openvino_ep
}  // namespace onnxruntime
