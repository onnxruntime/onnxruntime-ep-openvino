// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>

#include "ov_compute.h"
#include "ov_stateful_patch_utils.h"

namespace onnxruntime {
namespace openvino_ep_plugin {

enum class StatefulOutputMode {
  kDynamicAllocation,
  kUserBound,
};

struct OvComputeInfoStateful : OvComputeInfo {
  OvComputeInfoStateful(ov::Core& ov_core, const Ort::Logger& logger);

  OrtStatus* Init(OvComputeInitParams&& params, EpContextNode&& ep_context_node) override;
  OrtStatus* Init(OvComputeInitParams&& params, std::string&& model) override;
  OrtStatus* Init(OvComputeInitParams&& params, const OrtGraph* graph) override;

  OrtStatus* Compute(void* compute_state,
                     OrtKernelContext* kernel_context) override;

  OrtStatus* KVCacheRewind(const size_t& index) override;
  OrtStatus* SetReorderKVCacheStatus(const std::vector<int32_t>& src_indices,
                                     const std::vector<int32_t>& dst_indices) override;
  std::string GetEpContextNotes() const override;

 protected:
  template <typename T>
  OrtStatus* InitCommon(OvComputeInitParams&& params, T&& model);

 private:
  OrtStatus* StatefulCompile(std::shared_ptr<ov::Model> model, const OvDevice& ov_device, const ov::AnyMap& device_config);
  OrtStatus* PreInfer();
  OrtStatus* PostInfer();
  OrtStatus* StatefulPostCompileInit(const OvDevice& ov_device,
                                     const OnnxIOMapping& io_mapping,
                                     TransformationPipeline transformations,
                                     const std::shared_ptr<SharedContext>& shared_context);
  OrtStatus* PrepareKVCacheReorderInputs(ov::InferRequest& infer_request);
  OrtStatus* CleanReorderKVCacheStatus();
  size_t ResolveRuntimeBatchSize(ov::InferRequest& infer_request,
                                 const ov::Dimension& target_batch_dim) const;

  std::unique_ptr<WrappedInferRequest> _infer_request;

  // A length input has B elements; a primary sequence input has B on axis zero.
  std::string batch_input_name_;
  bool batch_from_length_count_{false};
  std::unordered_map<std::string, int64_t> state_seq_axes_;

  // If prefill_use_full_chat_history_ is true, cache either "input_ids" or "inputs_embeds"
  // & "position_ids" tensors, and ensure that full chat history is passed for each prefill call.
  bool prefill_use_full_chat_history_ = false;
  bool primary_seq_tensor_is_embeds_ = false;
  std::string primary_seq_tensor_name_;
  size_t embeds_hidden_size_ = 0;
  openvino_ep::ChatHistoryCache chat_history_cache_;
  bool has_position_ids_ = false;
  bool kvcache_reorder_enabled_ = false;
  std::vector<int32_t> kv_src_indices_;
  std::vector<int32_t> kv_dst_indices_;

  OrtStatus* SliceLogits(ov::Tensor& ov_tensor);
  bool _npu_logits_slice_required = false;
  bool preallocated_outputs_supported_ = true;
  StatefulOutputMode stateful_output_mode_ = StatefulOutputMode::kDynamicAllocation;
};

}  // namespace openvino_ep_plugin
}  // namespace onnxruntime
