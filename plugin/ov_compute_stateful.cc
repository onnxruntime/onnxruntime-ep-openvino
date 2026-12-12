// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include <filesystem>
#include <fstream>
#include <sstream>
#include <iostream>
#include <format>
#include <algorithm>
#include <array>
#include <limits>
#include <regex>

#include <nlohmann/json.hpp>

#include "ov_compute_stateful.h"
#include "ov_ep_context.h"
#include "ov_ep_profiler.h"
#include "ov_stateful_patch_utils.h"
#include "ov_version.h"
#include "ov_plugin_utils.h"
#include "ov_utils.h"

using namespace onnxruntime::openvino_ep;

#define STATEFUL_LOG_LEVEL ORT_LOGGING_LEVEL_INFO

namespace onnxruntime {
namespace openvino_ep_plugin {

OvComputeInfoStateful::OvComputeInfoStateful(ov::Core& ov_core, const Ort::Logger& logger) : OvComputeInfo(ov_core, logger) {}

std::string OvComputeInfoStateful::GetEpContextNotes() const {
  nlohmann::json meta = nlohmann::json::object();
  if (!batch_input_name_.empty()) {
    meta["batch_input_name"] = batch_input_name_;
    meta["batch_from_length_count"] = batch_from_length_count_;
  }
  nlohmann::json non_default_axes = nlohmann::json::object();
  for (const auto& [var_id, seq_axis] : state_seq_axes_) {
    if (seq_axis != 2) {
      non_default_axes[var_id] = seq_axis;
    }
  }
  if (!non_default_axes.empty()) {
    meta["state_seq_axes"] = std::move(non_default_axes);
  }
  return meta.empty() ? std::string{} : meta.dump();
}

OrtStatus* OvComputeInfoStateful::Init(OvComputeInitParams&& params, EpContextNode&& ep_context_node) {
  OVEP_TRACE(logger_, "ep_context");

  switch (ep_context_node.private_fields_.type) {
    case EpContextNode::EpContextType::Native:
      if (!ep_context_node.notes.empty()) {
        try {
          const auto meta = nlohmann::json::parse(ep_context_node.notes);
          if (meta.is_object()) {
            if (meta.contains("batch_input_name") && meta["batch_input_name"].is_string()) {
              batch_input_name_ = meta["batch_input_name"].get<std::string>();
            }
            if (meta.contains("batch_from_length_count") && meta["batch_from_length_count"].is_boolean()) {
              batch_from_length_count_ = meta["batch_from_length_count"].get<bool>();
            }
            if (meta.contains("state_seq_axes") && meta["state_seq_axes"].is_object()) {
              for (const auto& [var_id, axis_val] : meta["state_seq_axes"].items()) {
                if (axis_val.is_number_integer()) {
                  const int64_t axis = axis_val.get<int64_t>();
                  if (axis == 2 || axis == 3) {
                    state_seq_axes_[var_id] = axis;
                  }
                }
              }
            }
          }
        } catch (const std::exception&) {
          // Ignore non-JSON or unrecognized user notes.
        }
      }
      OVEP_RETURN_IF_ERROR(ImportNativeEpContext(params, std::move(ep_context_node)));
      break;
    case EpContextNode::EpContextType::OV_IR:
      if (ep_context_node.embed_mode != 0) {
        // To support this we would need to save the weights location somewhere, or have a schema for embedding the weights along with the IR.
        return Ort::Status("Epctx with OVIR must use embed_mode == 0", ORT_INVALID_ARGUMENT).release();
      } else {
        std::shared_ptr<ov::Model> model;
        {
          OVEP_TRACE(logger_, "ov::Core::read_model(path=%s)", ToUtf8String(ep_context_node.GetEpContextPath()).c_str());
          model = ov_core_.read_model(ep_context_node.GetEpContextPath());
        }
        if (!params.transformations.empty()) {
          OVEP_RETURN_IF_ERROR(params.transformations.ApplyTransformations(model));
        }
        OVEP_RETURN_IF_ERROR(StatefulCompile(std::move(model), params.ov_device, params.configs));
      }
      break;
    default:
      return Ort::Status("Unsupported EpContextType", ORT_INVALID_ARGUMENT).release();
  }

  InitializeDeviceMemory(params);
  return StatefulPostCompileInit(params.ov_device,
                                 params.model_info.io_mapping,
                                 std::move(params.transformations),
                                 params.shared_context);
}

OrtStatus* OvComputeInfoStateful::Init(OvComputeInitParams&& params, std::string&& model) {
  return InitCommon(std::move(params), std::move(model));
}

OrtStatus* OvComputeInfoStateful::Init(OvComputeInitParams&& params, const OrtGraph* graph) {
  return InitCommon(std::move(params), graph);
}

template <typename T>
OrtStatus* OvComputeInfoStateful::InitCommon(OvComputeInitParams&& params, T&& model) {
  OVEP_TRACE(logger_);

  const OnnxIOMapping& io_mapping = params.model_info.io_mapping;
  std::shared_ptr<ov::Model> ov_model;
  {
    OVEP_TRACE(logger_, "ReadModelWithExternalWeightSupport(path=%s)", ToUtf8String(params.model_info.model_path).c_str());
    OVEP_RETURN_IF_ERROR(ReadModelWithExternalWeightSupport(std::move(model), params, params.model_info.model_path, ov_model));
  }

  if (!params.transformations.empty()) {
    OVEP_RETURN_IF_ERROR(params.transformations.ApplyTransformations(ov_model));
  }

  OVEP_RETURN_IF_ERROR(StatefulCompile(std::move(ov_model), params.ov_device, params.configs));
  InitializeDeviceMemory(params);
  return StatefulPostCompileInit(params.ov_device,
                                 io_mapping,
                                 std::move(params.transformations),
                                 params.shared_context);
}

static inline bool IsNPUWSliceOutEnabled(const ov::CompiledModel& compiled_model) {
  auto slice_out_val = compiled_model.get_property("NPUW_SLICE_OUT");
  if (!slice_out_val.empty()) {
    if (slice_out_val.is<std::string>()) {
      return (slice_out_val.as<std::string>() == "YES");
    } else if (slice_out_val.is<bool>()) {
      return slice_out_val.as<bool>();
    }
  }

  return false;
}

// Matches "123_", "0_", "42_", etc. at start of string.
const std::regex kPrefixRegex{R"(^(\d+)_)"};

static inline bool starts_with_numeric_prefix(const std::string& name) {
  return std::regex_search(name, kPrefixRegex);
}

static inline bool all_names_have_numeric_prefix(const ov::OutputVector& outputs) {
  for (const auto& output : outputs) {
    const auto& names = output.get_tensor().get_names();

    if (names.empty()) {
      return false;
    }

    for (const auto& name : names) {
      if (!starts_with_numeric_prefix(name)) {
        return false;
      }
    }
  }

  return true;
}

static inline bool all_model_io_tensor_names_have_numeric_prefix(
    const std::shared_ptr<ov::Model>& model) {
  return all_names_have_numeric_prefix(model->inputs()) &&
         all_names_have_numeric_prefix(model->outputs());
}

static inline std::string strip_numeric_prefix(const std::string& name) {
  return std::regex_replace(name, kPrefixRegex, "");
}

static inline void strip_prefix_from_names(
    const ov::OutputVector& outputs) {
  for (const auto& output : outputs) {
    auto& tensor = output.get_tensor();

    const auto& old_names = tensor.get_names();
    std::unordered_set<std::string> new_names;

    for (const auto& name : old_names) {
      new_names.insert(strip_numeric_prefix(name));
    }

    tensor.set_names(new_names);
  }
}

static inline void strip_numeric_prefix_from_kv_io_tensor_names(
    const std::shared_ptr<ov::Model>& model) {
  strip_prefix_from_names(model->inputs());
  strip_prefix_from_names(model->outputs());
}

static inline bool all_onnx_io_names_have_numeric_prefix(const OnnxIOMapping& io_mapping) {
  for (const auto& name : io_mapping.input_names) {
    if (!starts_with_numeric_prefix(name)) {
      return false;
    }
  }
  for (const auto& name : io_mapping.output_names) {
    if (!starts_with_numeric_prefix(name)) {
      return false;
    }
  }
  return true;
}

OrtStatus* OvComputeInfoStateful::StatefulPostCompileInit(const OvDevice& ov_device,
                                                          const OnnxIOMapping& io_mapping,
                                                          TransformationPipeline transformations,
                                                          const std::shared_ptr<SharedContext>& shared_context) {
  auto tensor_has_type = [&](const std::string& tensor_name, const ov::element::Type& type) -> bool {
    const auto& input = compiled_model_.input(tensor_name);
    return input.get_element_type() == type;
  };

  if (HasTensor(compiled_model_, "beam_idx") && !tensor_has_type("beam_idx", ov::element::i32)) {
    return ort_api.CreateStatus(ORT_RUNTIME_EXCEPTION, "Compiled Model must have 'beam_idx' tensor of element type i32");
  }

  has_position_ids_ = HasTensor(compiled_model_, "position_ids");
  if (has_position_ids_ && !tensor_has_type("position_ids", ov::element::i64)) {
    return ort_api.CreateStatus(ORT_RUNTIME_EXCEPTION, "'position_ids' tensor must be of type i64");
  }

  kvcache_reorder_enabled_ = false;
  const bool has_src_idx = HasTensor(compiled_model_, "src_idx");
  const bool has_dst_idx = HasTensor(compiled_model_, "dst_idx");
  if (has_src_idx != has_dst_idx) {
    return ort_api.CreateStatus(ORT_RUNTIME_EXCEPTION,
                                "Both 'src_idx' and 'dst_idx' tensors must be present to enable KV cache reorder support");
  }
  if (has_src_idx && has_dst_idx) {
    if (!tensor_has_type("src_idx", ov::element::i32) || !tensor_has_type("dst_idx", ov::element::i32)) {
      return ort_api.CreateStatus(ORT_RUNTIME_EXCEPTION,
                                  "'src_idx' and 'dst_idx' tensors must be of type i32 when KV cache reorder is enabled");
    }

    kvcache_reorder_enabled_ = true;
  }

  _infer_request = std::make_unique<WrappedInferRequest>(compiled_model_.create_infer_request());
  if (!transformations.empty()) {
    transformations.InitializeInferRequest(_infer_request->ov());
  }

  // Check WebNN use case, in which all ONNX input / output names have numeric prefixes.
  if (all_onnx_io_names_have_numeric_prefix(io_mapping)) {
    ORT_CXX_LOGF(logger_, STATEFUL_LOG_LEVEL, "All ONNX IO names have numeric prefix");
    // In this case, we will strip the numeric prefixes from the ONNX IO names when creating the bindings,
    // since the underlying OV model has also stripped these.
    auto stripped_io_mapping = io_mapping;
    for (auto& name : stripped_io_mapping.input_names) {
      name = strip_numeric_prefix(name);
    }
    for (auto& name : stripped_io_mapping.output_names) {
      name = strip_numeric_prefix(name);
    }
    onnx_to_ov_bindings_ = std::make_unique<OnnxToOvNetworkBindings>(
        compiled_model_, stripped_io_mapping, SessionContext{true}, shared_context);
  } else {
    onnx_to_ov_bindings_ = std::make_unique<OnnxToOvNetworkBindings>(
        compiled_model_, io_mapping, SessionContext{true}, shared_context);
  }

  // Validate or resolve the designated batch-bearing input (handles EPContext imports where
  // StatefulCompile() did not run) without relying on graph input order.
  if (!batch_input_name_.empty() && !HasTensor(compiled_model_, batch_input_name_)) {
    batch_input_name_.clear();
    batch_from_length_count_ = false;
  }
  if (batch_input_name_.empty()) {
    static constexpr std::array<const char*, 4> kPrimaryInputCandidates = {
        "inputs_embeds", "input_ids", "input_hidden_states", "/model/embed_tokens/Gather_output_0"};
    for (const char* candidate : kPrimaryInputCandidates) {
      if (HasTensor(compiled_model_, candidate)) {
        batch_input_name_ = candidate;
        batch_from_length_count_ = false;
        break;
      }
    }
  }
  if (batch_input_name_.empty() && HasTensor(compiled_model_, "seqlens_k")) {
    batch_input_name_ = "seqlens_k";
    batch_from_length_count_ = true;
  }
  if (batch_input_name_.empty()) {
    static constexpr std::array<const char*, 3> kRank2BatchCandidates = {"query", "key", "attention_mask"};
    for (const char* candidate : kRank2BatchCandidates) {
      if (HasTensor(compiled_model_, candidate)) {
        const auto& ps = compiled_model_.input(candidate).get_partial_shape();
        if (ps.rank().is_static() && ps.rank().get_length() >= 2) {
          batch_input_name_ = candidate;
          batch_from_length_count_ = false;
          break;
        }
      }
    }
  }

  // Fail fast at session creation if runtime batch resolution is needed for dynamic beam_idx
  // or 4D dst_idx, rather than deferring the error to the first Run().
  bool needs_runtime_batch = false;
  if (HasTensor(compiled_model_, "beam_idx")) {
    const auto& beam_pshape = compiled_model_.input("beam_idx").get_partial_shape();
    if (!beam_pshape.rank().is_static() || beam_pshape.rank().get_length() < 1 || !beam_pshape[0].is_static()) {
      needs_runtime_batch = true;
    }
  }
  if (kvcache_reorder_enabled_) {
    const auto& dst_pshape = compiled_model_.input("dst_idx").get_partial_shape();
    if (dst_pshape.rank().is_static() && dst_pshape.rank().get_length() == 4 && !dst_pshape[0].is_static()) {
      needs_runtime_batch = true;
    }
  }
  if (needs_runtime_batch && batch_input_name_.empty()) {
    return ort_api.CreateStatus(
        ORT_INVALID_GRAPH,
        "Stateful causal-LM model requires a runtime batch size source for dynamic 'beam_idx'/'dst_idx', "
        "but no batch-bearing input could be identified.");
  }

  bool gpu_or_npu = (ov_device.Contains("NPU") || ov_device.Contains("GPU"));

  // If GPU or NPU are being used, and if this model takes in either "input_ids" or "inputs_embeds",
  // enable use of chat history caching. It's enabled for GPU right now as get_state API is supported only
  // when KV-cache compression is disabled, and it's enabled by default.
  prefill_use_full_chat_history_ = false;
  if (gpu_or_npu) {
    const bool has_input_ids = HasTensor(compiled_model_, "input_ids");
    const bool has_inputs_embeds = HasTensor(compiled_model_, "inputs_embeds");

    OVEP_RETURN_IF(has_input_ids && has_inputs_embeds, ort_api,
                   "Compiled Model must not expose both 'input_ids' and 'inputs_embeds'; full chat "
                   "history caching supports only one primary sequence tensor per compiled model.");

    if (has_input_ids || has_inputs_embeds) {
      prefill_use_full_chat_history_ = true;
      primary_seq_tensor_is_embeds_ = has_inputs_embeds;
      primary_seq_tensor_name_ = has_inputs_embeds ? "inputs_embeds" : "input_ids";

      if (primary_seq_tensor_is_embeds_) {
        if (!tensor_has_type(primary_seq_tensor_name_, ov::element::f32)) {
          return ort_api.CreateStatus(ORT_RUNTIME_EXCEPTION,
                                      "Compiled Model must have 'inputs_embeds' tensor of element type f32 when prefill uses full chat history.");
        }
        const auto& embeds_shape = compiled_model_.input(primary_seq_tensor_name_).get_partial_shape();
        OVEP_RETURN_IF(!(embeds_shape.rank().is_static() && embeds_shape.rank().get_length() == 3),
                       ort_api,
                       "'inputs_embeds' tensor must have static rank 3 ([batch, seq_len, hidden_size]).");
        OVEP_RETURN_IF(!embeds_shape[2].is_static(),
                       ort_api,
                       "'inputs_embeds' tensor's hidden-size dimension (axis 2) must be static.");
        embeds_hidden_size_ = gsl::narrow<size_t>(embeds_shape[2].get_length());
        OVEP_RETURN_IF(embeds_hidden_size_ == 0,
                       ort_api,
                       "'inputs_embeds' tensor's hidden-size dimension (axis 2) must be positive.");
      } else {
        if (!tensor_has_type(primary_seq_tensor_name_, ov::element::i64)) {
          return ort_api.CreateStatus(ORT_RUNTIME_EXCEPTION,
                                      "Compiled Model must have 'input_ids' tensor of element type i64 when prefill uses full chat history.");
        }
      }
    }
  }

  // NPUW returns logits from its internal requests rather than writing to the externally bound output,
  // even when NPUW_SLICE_OUT is enabled. Keep copying those logits into the ORT output.
  preallocated_outputs_supported_ = !ov_device.Contains("NPU");
  if (ov_device.Contains("NPU")) {
    // If NPUW_SLICE_OUT is enabled, it means that it's not required to slice within OVEP.
    // Otherwise, if NPUW_SLICE_OUT is NOT enabled, then we need to perform some explicit logit
    // slicing in OVEP.
    _npu_logits_slice_required = !IsNPUWSliceOutEnabled(compiled_model_);
  }

  return nullptr;
}

OrtStatus* OvComputeInfoStateful::PostInfer() {
  OVEP_RETURN_IF_ERROR(CleanReorderKVCacheStatus());
  return nullptr;
}

static void LogBasicModelInfo(const std::shared_ptr<const ov::Model>& model, const Ort::Logger& logger) {
  if (STATEFUL_LOG_LEVEL < logger.GetLoggingSeverityLevel()) {
    return;
  }
  ORT_CXX_LOGF(logger, STATEFUL_LOG_LEVEL, "Model Name: %s", model->get_friendly_name().c_str());
  // Log detailed information about model inputs and outputs
  auto inputs = model->inputs();
  auto outputs = model->outputs();
  ORT_CXX_LOGF(logger, STATEFUL_LOG_LEVEL, "\tInputs: ");
  for (const ov::Output<const ov::Node>& input : inputs) {
    const std::string name = input.get_any_name();
    const ov::element::Type type = input.get_element_type();
    const ov::PartialShape shape = input.get_partial_shape();
    const ov::Layout layout = ov::layout::get_layout(input);
    ORT_CXX_LOGF(logger, STATEFUL_LOG_LEVEL, "\t\t%s, %s, %s, %s", name.c_str(), type.to_string().c_str(), shape.to_string().c_str(), layout.to_string().c_str());
  }
  ORT_CXX_LOGF(logger, STATEFUL_LOG_LEVEL, "\tOutputs: ");
  for (const ov::Output<const ov::Node>& output : outputs) {
    const std::string name = output.get_any_name();
    const ov::element::Type type = output.get_element_type();
    const ov::PartialShape shape = output.get_partial_shape();
    const ov::Layout layout = ov::layout::get_layout(output);
    ORT_CXX_LOGF(logger, STATEFUL_LOG_LEVEL, "\t\t%s, %s, %s, %s", name.c_str(), type.to_string().c_str(), shape.to_string().c_str(), layout.to_string().c_str());
  }
}

static inline bool HasGQA(const std::shared_ptr<ov::Model>& model) {
  for (const auto& op : model->get_ops()) {
    const std::string type_name = op->get_type_name();

    // ONNX's GroupQueryAttention op is mapped to ov::op::internal::GroupQueryAttention by the frontend
    if (type_name.find("GroupQueryAttention") != std::string::npos) {
      return true;
    }
  }
  return false;
}

OrtStatus* OvComputeInfoStateful::StatefulCompile(std::shared_ptr<ov::Model> model, const OvDevice& ov_device, const ov::AnyMap& device_config) {
  ov::AnyMap config = device_config;

  ORT_CXX_LOGF(logger_, STATEFUL_LOG_LEVEL, "Model input to Stateful Compile:");
  LogBasicModelInfo(model, logger_);

  // Check WebNN use case, in which all ONNX input / output names have numeric prefixes.
  if (all_model_io_tensor_names_have_numeric_prefix(model)) {
    ORT_CXX_LOGF(logger_, STATEFUL_LOG_LEVEL, "All model IO tensor names have numeric prefix");
    // If it's the case, then we strip the numeric prefix from all input / output tensors.
    strip_numeric_prefix_from_kv_io_tensor_names(model);
    ORT_CXX_LOGF(logger_, STATEFUL_LOG_LEVEL, "Model after stripping numeric prefix:");
    LogBasicModelInfo(model, logger_);
  }

  std::tie(batch_input_name_, batch_from_length_count_) = FindBatchInput(model);

  bool is_stateful = IsStateful(model);
  ORT_CXX_LOGF(logger_, STATEFUL_LOG_LEVEL, "Model IsStateful(): %s", is_stateful ? "True" : "False");
  const bool should_add_kvcache_reorder =
      (!is_stateful && ov_device.Contains("GPU") && (HasGQA(model) || HasOpWithType(model, "MultiHeadLatentAttention")));

  if (!is_stateful) {
    PatchStatefulDecoder(model, should_add_kvcache_reorder, &state_seq_axes_);
    ORT_CXX_LOGF(logger_, STATEFUL_LOG_LEVEL, "Model after stateful transformation:");
    LogBasicModelInfo(model, logger_);
  }

  auto kv_pos = GetKVAxesPos(model);
  if (ov_device.Contains("NPU")) {
    KVDesc kv_desc;
    kv_desc.max_prompt_len = PopIntAndCast(config, "MAX_PROMPT_LEN").value_or(1024u);
    kv_desc.min_response_len = PopIntAndCast(config, "MIN_RESPONSE_LEN").value_or(128u);

    // For compilation, MAX_PROMPT_LEN & MIN_RESPONSE_LEN should not be 0
    OVEP_ENFORCE(kv_desc.max_prompt_len != 0 && kv_desc.min_response_len != 0, "MAX_PROMPT_LEN or MIN_RESPONSE_LEN cannot be 0");

    ORT_CXX_LOGF(logger_, STATEFUL_LOG_LEVEL, "kv_pos.batch = %zu", kv_pos.batch);
    ORT_CXX_LOGF(logger_, STATEFUL_LOG_LEVEL, "kv_pos.seq_len = %zu", kv_pos.seq_len);
    ORT_CXX_LOGF(logger_, STATEFUL_LOG_LEVEL, "kv_pos.max_prompt_len = %u", kv_desc.max_prompt_len);
    ORT_CXX_LOGF(logger_, STATEFUL_LOG_LEVEL, "kv_pos.min_response_len = %u", kv_desc.min_response_len);
    UpdateNPUConfig(config, kv_pos, kv_desc);
  } else {
    // This patches the OV IR model so that it only produces the logits required for sampling.
    // It's not needed for NPU, as it is already internally applied inside NPUW compilation.
    ApplySliceBeforeMatmulTransformation(model);
  }

  {
    OVEP_TRACE(logger_, "ov::Core::compile_model(model, device=%s)", ov_device.c_str());
    compiled_model_ = ov_core_.compile_model(model, ov_device, config);
  }

  return nullptr;
}

static inline void FillTensor(ov::InferRequest infer_request, const std::string& tensor_name, const ov::element::Type& type,
                              const std::vector<size_t>& shape, int32_t fill_value) {
  ov::Tensor tensor = ov::Tensor(type, shape);
  std::fill_n(tensor.data<int32_t>(), tensor.get_size(), fill_value);
  infer_request.set_tensor(tensor_name, tensor);
}

template <typename T>
static inline std::vector<T> CopyTensorToHostVector(const ov::Tensor& tensor, const std::string& tensor_name) {
  OVEP_ENFORCE(tensor.get_element_type() == ov::element::from<T>(),
               "Unexpected element type for '", tensor_name, "'");
  const size_t elem_count = tensor.get_size();
  std::vector<T> host(elem_count);
  if (elem_count != 0) {
    // Remote inputs require a device-to-host copy before chat history can read them.
    ov::Tensor host_view(tensor.get_element_type(), tensor.get_shape(), host.data());
    tensor.copy_to(host_view);
  }
  return host;
}

static inline void SetTensorFromCache(ov::InferRequest infer_request, const std::string& tensor_name,
                                      const std::vector<int64_t>& cache_data,
                                      size_t batch_size, size_t seq_len) {
  auto tensor = infer_request.get_tensor(tensor_name);
  OVEP_ENFORCE(tensor.get_element_type() == ov::element::i64,
               "SetTensorFromCache: expected i64 tensor for '", tensor_name, "'");
  auto new_shape = tensor.get_shape();
  OVEP_ENFORCE(new_shape.size() == 2,
               "SetTensorFromCache: expected rank 2 tensor for '", tensor_name, "', got rank ", new_shape.size());
  new_shape[0] = batch_size;
  new_shape[1] = seq_len;

  auto new_tensor = ov::Tensor(tensor.get_element_type(), new_shape);
  OVEP_ENFORCE(new_tensor.get_size() == cache_data.size(),
               "SetTensorFromCache: tensor element count does not match cached data size for '", tensor_name, "'");
  auto* pNewData = new_tensor.data<int64_t>();
  std::memcpy(pNewData, cache_data.data(), cache_data.size() * sizeof(int64_t));

  infer_request.set_tensor(tensor_name, new_tensor);
}

// Embeddings-specific counterpart for "inputs_embeds" (fp32, rank 3, [batch, seq_len, hidden_size])
// used instead of SetTensorFromCache when this compiled model's input is
// "inputs_embeds" rather than "input_ids"
static inline void SetEmbeddingsTensorFromCache(ov::InferRequest infer_request, const std::string& tensor_name,
                                                const std::vector<float>& cache_data,
                                                size_t batch_size, size_t seq_len, size_t hidden_size) {
  auto tensor = infer_request.get_tensor(tensor_name);
  OVEP_ENFORCE(tensor.get_element_type() == ov::element::f32,
               "SetEmbeddingsTensorFromCache: expected f32 tensor for '", tensor_name, "'");
  auto new_shape = tensor.get_shape();
  OVEP_ENFORCE(new_shape.size() == 3,
               "SetEmbeddingsTensorFromCache: expected rank 3 tensor for '", tensor_name, "', got rank ", new_shape.size());
  new_shape[0] = batch_size;
  new_shape[1] = seq_len;
  new_shape[2] = hidden_size;

  auto new_tensor = ov::Tensor(tensor.get_element_type(), new_shape);
  OVEP_ENFORCE(new_tensor.get_size() == cache_data.size(),
               "SetEmbeddingsTensorFromCache: tensor element count does not match cached data size for '", tensor_name, "'");
  auto* pNewData = new_tensor.data<float>();
  std::memcpy(pNewData, cache_data.data(), cache_data.size() * sizeof(float));

  infer_request.set_tensor(tensor_name, new_tensor);
}

size_t OvComputeInfoStateful::ResolveRuntimeBatchSize(ov::InferRequest& infer_request,
                                                      const ov::Dimension& target_batch_dim) const {
  if (target_batch_dim.is_static()) {
    return gsl::narrow<size_t>(target_batch_dim.get_length());
  }
  OVEP_ENFORCE(!batch_input_name_.empty(), "Cannot determine the runtime batch size for stateful KV-cache reorder");
  const auto input = infer_request.get_tensor(batch_input_name_);
  if (batch_from_length_count_) {
    return input.get_size();
  }
  const auto shape = input.get_shape();
  OVEP_ENFORCE(!shape.empty(), "Expected a batch axis on input '", batch_input_name_, "'");
  return shape.front();
}

OrtStatus* OvComputeInfoStateful::PrepareKVCacheReorderInputs(ov::InferRequest& infer_request) {
  if (!kvcache_reorder_enabled_) {
    return nullptr;
  }

  const auto& dst_pshape = compiled_model_.input("dst_idx").get_partial_shape();
  OVEP_RETURN_IF(!dst_pshape.rank().is_static(),
                 ort_api,
                 "'dst_idx' tensor must have static rank when KV cache reorder is enabled");
  const int64_t dst_rank = dst_pshape.rank().get_length();

  if (dst_rank == 1) {
    if (!kv_src_indices_.empty()) {
      OVEP_ENFORCE(kv_src_indices_.size() == kv_dst_indices_.size(),
                   "KV cache reorder source and destination index counts must match");

      ov::Tensor src_idx_tensor(ov::element::i32, {kv_src_indices_.size()});
      std::copy(kv_src_indices_.begin(), kv_src_indices_.end(), src_idx_tensor.data<int32_t>());
      infer_request.set_tensor("src_idx", src_idx_tensor);

      ov::Tensor dst_idx_tensor(ov::element::i32, {kv_dst_indices_.size()});
      std::copy(kv_dst_indices_.begin(), kv_dst_indices_.end(), dst_idx_tensor.data<int32_t>());
      infer_request.set_tensor("dst_idx", dst_idx_tensor);
    } else {
      FillTensor(infer_request, "src_idx", ov::element::i32, {0}, 0);
      FillTensor(infer_request, "dst_idx", ov::element::i32, {0}, 0);
    }
    return nullptr;
  }

  OVEP_RETURN_IF(dst_rank != 4,
                 ort_api,
                 "'dst_idx' tensor must be rank 1 or rank 4 when KV cache reorder is enabled");
  OVEP_RETURN_IF(!dst_pshape[1].is_static() || !dst_pshape[3].is_static(),
                 ort_api,
                 "'dst_idx' tensor must have static head count and head size when KV cache reorder is enabled");
  const size_t kv_num_heads = gsl::narrow<size_t>(dst_pshape[1].get_length());
  const size_t kv_head_size = gsl::narrow<size_t>(dst_pshape[3].get_length());

  const size_t batch_size = ResolveRuntimeBatchSize(infer_request, dst_pshape[0]);
  OVEP_RETURN_IF(!dst_pshape[0].compatible(gsl::narrow<int64_t>(batch_size)),
                 ort_api,
                 std::format("'dst_idx' batch dimension {} is incompatible with runtime batch size {}",
                             dst_pshape[0].to_string(), batch_size)
                     .c_str());

  if (!kv_src_indices_.empty()) {
    OVEP_ENFORCE(kv_src_indices_.size() == kv_dst_indices_.size(),
                 "KV cache reorder source and destination index counts must match");

    ov::Tensor src_idx_tensor(ov::element::i32, {kv_src_indices_.size()});
    auto* src_ptr = src_idx_tensor.data<int32_t>();
    std::copy(kv_src_indices_.begin(), kv_src_indices_.end(), src_ptr);
    infer_request.set_tensor("src_idx", src_idx_tensor);

    ov::Shape dst_idx_shape{batch_size, kv_num_heads, kv_dst_indices_.size(), kv_head_size};
    ov::Tensor dst_idx_tensor(ov::element::i32, dst_idx_shape);
    auto* dst_ptr = dst_idx_tensor.data<int32_t>();
    const size_t stride = kv_head_size;
    for (size_t b = 0; b < batch_size; ++b) {
      for (size_t head = 0; head < kv_num_heads; ++head) {
        for (size_t i = 0; i < kv_dst_indices_.size(); ++i) {
          std::fill_n(dst_ptr + ((b * kv_num_heads + head) * kv_dst_indices_.size() + i) * stride,
                      stride, kv_dst_indices_[i]);
        }
      }
    }
    infer_request.set_tensor("dst_idx", dst_idx_tensor);
  } else {
    FillTensor(infer_request, "src_idx", ov::element::i32, {0}, 0);
    FillTensor(infer_request, "dst_idx", ov::element::i32, {batch_size, kv_num_heads, 0, kv_head_size}, 0);
  }

  return nullptr;
}

OrtStatus* OvComputeInfoStateful::PreInfer() {
  auto& infer_request = _infer_request->ov();

  OVEP_RETURN_IF_ERROR(PrepareKVCacheReorderInputs(infer_request));

  if (HasTensor(compiled_model_, "beam_idx")) {
    // Workaround: Setting the value here as it cannot be set at the ORT GenAI layer currently.
    // TODO(ankit): Address this issue and implement the fix at the appropriate layer.
    const auto& beam_pshape = compiled_model_.input("beam_idx").get_partial_shape();
    const ov::Dimension beam_dim =
        (beam_pshape.rank().is_static() && beam_pshape.rank().get_length() >= 1)
            ? beam_pshape[0]
            : ov::Dimension::dynamic();
    const size_t batch_size = ResolveRuntimeBatchSize(infer_request, beam_dim);
    ov::Tensor beam_tensor(ov::element::i32, {batch_size});
    auto* beam_ptr = beam_tensor.data<int32_t>();
    for (size_t b = 0; b < batch_size; ++b) {
      beam_ptr[b] = gsl::narrow<int32_t>(b);
    }
    infer_request.set_tensor("beam_idx", beam_tensor);
  }

  // If 'prefill use full chat history' mode is enabled, we need to cache either "input_ids" or "inputs_embeds" and position_ids.
  if (prefill_use_full_chat_history_) {
    auto primary_tensor = infer_request.get_tensor(primary_seq_tensor_name_);
    const auto primary_shape = primary_tensor.get_shape();
    const size_t expected_rank = primary_seq_tensor_is_embeds_ ? 3 : 2;
    OVEP_RETURN_IF(primary_shape.size() != expected_rank,
                   ort_api,
                   std::format("'{}' tensor must have rank {}, got rank {}",
                               primary_seq_tensor_name_, expected_rank, primary_shape.size())
                       .c_str());

    const size_t batch_size = primary_shape[0];
    const size_t current_token_count = primary_shape[1];

    std::vector<int64_t> pos_host;
    const int64_t* pos_data = nullptr;
    if (has_position_ids_) {
      auto pos_tensor = infer_request.get_tensor("position_ids");
      const auto pos_shape = pos_tensor.get_shape();
      OVEP_RETURN_IF(pos_shape.size() != 2 || pos_shape[0] != batch_size || pos_shape[1] != current_token_count,
                     ort_api,
                     std::format("'position_ids' shape must match [batch={}, seq={}]",
                                 batch_size, current_token_count)
                         .c_str());
      pos_host = CopyTensorToHostVector<int64_t>(pos_tensor, "position_ids");
      pos_data = pos_host.data();
    }

    if (primary_seq_tensor_is_embeds_) {
      OVEP_RETURN_IF(primary_shape[2] != embeds_hidden_size_,
                     ort_api,
                     std::format("'{}' hidden dimension {} does not match expected {}",
                                 primary_seq_tensor_name_, primary_shape[2], embeds_hidden_size_)
                         .c_str());
      auto embeds_host = CopyTensorToHostVector<float>(primary_tensor, primary_seq_tensor_name_);
      chat_history_cache_.AppendStepInputsEmbeds(embeds_host.data(), batch_size,
                                                 current_token_count, embeds_hidden_size_, pos_data);
    } else {
      auto ids_host = CopyTensorToHostVector<int64_t>(primary_tensor, primary_seq_tensor_name_);
      chat_history_cache_.AppendStepInputIds(ids_host.data(), batch_size,
                                             current_token_count, pos_data);
    }

    const bool need_replay = chat_history_cache_.NeedsReplay(current_token_count);
    chat_history_cache_.ClearReplayRequired();
    if (need_replay) {
      // Clear the internal KVCache state. For NPU device, this operation is a no-op.
      infer_request.reset_state();

      const size_t full_seq_len = chat_history_cache_.TokenCount();
      // Set tensors using cached values
      if (primary_seq_tensor_is_embeds_) {
        SetEmbeddingsTensorFromCache(infer_request, primary_seq_tensor_name_,
                                     chat_history_cache_.InputsEmbeds(),
                                     chat_history_cache_.BatchSize(), full_seq_len, embeds_hidden_size_);
      } else {
        SetTensorFromCache(infer_request, primary_seq_tensor_name_,
                           chat_history_cache_.InputIds(),
                           chat_history_cache_.BatchSize(), full_seq_len);
      }

      // Only override position_ids if it exists and we have cached values
      if (has_position_ids_ && !chat_history_cache_.PositionIds().empty()) {
        SetTensorFromCache(infer_request, "position_ids",
                           chat_history_cache_.PositionIds(),
                           chat_history_cache_.BatchSize(), full_seq_len);
      }
    }
  }

  return nullptr;
}

// slice out the last set of logits (:, -1, :), which are required for sampling.
OrtStatus* OvComputeInfoStateful::SliceLogits(ov::Tensor& logits) {
  OVEP_RETURN_IF(logits.get_shape().size() != 3,
                 ort_api,
                 std::format("Expected logits to have shape of rank 3, but it is {}", logits.get_shape().size()).c_str());

  // Only perform slicing when the second dimension (sequence length) is greater than 1.
  // If sequence length == 1, the last set of logits is already present and no slicing is needed.
  if (logits.get_shape()[1] > 1) {
    const ov::Coordinate begin = {0, logits.get_shape()[1] - 1, 0};
    const ov::Coordinate end = {logits.get_shape()[0], logits.get_shape()[1], logits.get_shape()[2]};
    auto sliced_logits = ov::Tensor(logits, begin, end);
    if (sliced_logits.is_continuous()) {
      logits = sliced_logits;
    } else {
      auto continuous_sliced_logits = ov::Tensor(sliced_logits.get_element_type(), sliced_logits.get_shape());
      sliced_logits.copy_to(continuous_sliced_logits);
      logits = continuous_sliced_logits;
    }
  }

  return nullptr;
}

OrtStatus* OvComputeInfoStateful::Compute(void* /*compute_state*/,
                                          OrtKernelContext* kernel_context) {
  Ort::KernelContext context(kernel_context);

  if (!onnx_to_ov_bindings_->has_dynamic_io_) {
    return Ort::Status("Stateful Compute requires dynamic IO", ORT_RUNTIME_EXCEPTION).release();
  }

  std::vector<UserOutputBinding> user_output_bindings;
  bool user_outputs_ready = false;
  if (preallocated_outputs_supported_) {
    OVEP_RETURN_IF_ERROR(TryInitPreallocatedOutputBindings(kernel_context, user_output_bindings, user_outputs_ready));
  }

  // NPU logits slicing produces a new view (and may require a copy), so it cannot be
  // satisfied by binding the caller's final output tensor directly.
  const bool use_user_outputs = user_outputs_ready && !_npu_logits_slice_required;
  if (stateful_output_mode_ == StatefulOutputMode::kUserBound && !use_user_outputs) {
    return OVEP_MAKE_STATUS(
        "Stateful causal-LLM execution cannot switch from user-provided output buffers to dynamically "
        "allocated outputs. Provide all required output buffers for every subsequent inference.",
        ORT_EP_FAIL);
  }

  // Dynamic shape inference

  // We don't know the output shapes so we need to get the outputs from the infer request and copy them into the ort
  // tensors instead of binding them to the infer request directly.

  // Bind inputs
  for (const auto& input_info : onnx_to_ov_bindings_->network_inputs_) {
    // Set the input shape based on the input tensor from ort
    auto tensor = context.GetInput(input_info.onnx_index);
    auto ort_shape = tensor.GetTensorTypeAndShapeInfo().GetShape();
    auto input_shape = ParameterShape(ort_shape);

    _infer_request->SetTensor(input_info.name,
                              input_info.type,
                              input_shape,
                              const_cast<void*>(tensor.GetTensorRawData()),
                              GetTensorRemoteContext(tensor));
  }

  // pre-inference
  OVEP_RETURN_IF_ERROR(PreInfer());

  if (use_user_outputs) {
    // This is the first point at which an externally owned output is actually bound. The
    // transition is intentionally sticky because replacing the request would lose its KV state.
    stateful_output_mode_ = StatefulOutputMode::kUserBound;
    for (const auto& binding : user_output_bindings) {
      Ort::UnownedValue output{binding.ort_value};
      _infer_request->SetTensor(binding.output_info->name,
                                binding.output_info->type,
                                ParameterShape(binding.ort_shape),
                                output.GetTensorMutableRawData(),
                                GetTensorRemoteContext(output));
    }
  }

  // Run Inference
  {
    OVEP_TRACE(logger_, "ov::InferRequest::infer() [stateful]");
    _infer_request->Infer();
  }
  OVEpProfilerImpl::CaptureInferRequestProfiling(_infer_request->ov());
  OVEP_RETURN_IF_ERROR(PostInfer());

  if (use_user_outputs) {
    for (const auto& binding : user_output_bindings) {
      const auto actual_shape =
          ParameterShape::ToOrtShape(_infer_request->ov().get_tensor(binding.output_info->name).get_shape());
      OVEP_RETURN_STATUS_IF(actual_shape != binding.ort_shape,
                            ORT_EP_FAIL,
                            std::format("Output tensor shape mismatch for {}", binding.output_info->name).c_str());
    }
    return nullptr;
  }

  // Copy outputs
  for (const auto& output_info : onnx_to_ov_bindings_->network_outputs_) {
    auto ov_tensor = _infer_request->ov().get_tensor(output_info.name);

    if (_npu_logits_slice_required && output_info.name == "logits") {
      OVEP_RETURN_IF_ERROR(SliceLogits(ov_tensor));
    }

    auto output_shape = ParameterShape::ToOrtShape(ov_tensor.get_shape());
    auto ort_tensor = context.GetOutput(output_info.onnx_index, output_shape);
    OVEP_RETURN_IF_ERROR(CopyTensorToOrt(output_info.name, ov_tensor, ort_tensor));
  }

  return nullptr;
}

OrtStatus* OvComputeInfoStateful::KVCacheRewind(const size_t& index) {
  OVEP_TRACE(logger_, "KVCacheRewind(index=%zu)", index);

  auto& infer_request = _infer_request->ov();

  if (kvcache_reorder_enabled_) {
    OVEP_RETURN_IF_ERROR(CleanReorderKVCacheStatus());
  }

  if (prefill_use_full_chat_history_) {
    // Clear the internal KVCache state. For NPU device, this operation is a no-op.
    {
      OVEP_TRACE(logger_, "ov::InferRequest::reset_state()");
      infer_request.reset_state();
    }

    if (primary_seq_tensor_is_embeds_) {
      OVEP_RETURN_IF(embeds_hidden_size_ != 0 && index > std::numeric_limits<size_t>::max() / embeds_hidden_size_,
                     ort_api,
                     "KVCacheRewind: 'index * embeds_hidden_size_' would overflow");
    }
    chat_history_cache_.Rewind(index, primary_seq_tensor_is_embeds_, embeds_hidden_size_);
  } else {
    // If index == 0, we are clearing the entire KVCache, so simply reset the state.
    if (index == 0) {
      {
        OVEP_TRACE(logger_, "ov::InferRequest::reset_state()");
        infer_request.reset_state();
      }
      return nullptr;
    }
    // Retrieve KVCache states and trim them to the specified index.
    // The following logic is adapted from:
    // https://github.com/openvinotoolkit/openvino.genai/blob/releases/2025/1/src/cpp/src/utils.cpp#L329
    try {
      std::vector<ov::VariableState> states;
      {
        OVEP_TRACE(logger_, "ov::InferRequest::query_state()");
        states = infer_request.query_state();
      }
      for (auto& state : states) {
        ov::Tensor old_tensor = state.get_state();
        // Tensor shape: [batch_size, num_kv_heads, seq_len, head_size] (or [B, H, D, L] for transposed V)
        auto shape = old_tensor.get_shape();

        OVEP_ENFORCE(shape.size() == 4, "KVCacheRewind: expected 4D KV-cache state, got rank ", shape.size());

        size_t seq_axis = 2;
        if (const auto it = state_seq_axes_.find(state.get_name()); it != state_seq_axes_.end() && it->second == 3) {
          seq_axis = 3;
        }

        if (shape[seq_axis] > index) {
          // Update the sequence length dimension to the specified index.
          shape[seq_axis] = index;

          ov::Coordinate new_shape_begin{0, 0, 0, 0};
          ov::Coordinate new_shape_end{shape};

          // Create a trimmed tensor with the updated shape.
          auto trimmed_tensor = ov::Tensor(old_tensor, new_shape_begin, new_shape_end);

          // Copy the trimmed tensor into a new tensor and update the state.
          ov::Tensor new_tensor(old_tensor.get_element_type(), shape);
          trimmed_tensor.copy_to(new_tensor);

          state.set_state(new_tensor);
        }
      }
    } catch (const ov::Exception& e) {
      return ort_api.CreateStatus(
          ORT_NOT_IMPLEMENTED,
          std::format("KVCacheRewind(index={}) is not supported by the active backend state: {}", index, e.what())
              .c_str());
    }
  }
  return nullptr;
}

OrtStatus* OvComputeInfoStateful::CleanReorderKVCacheStatus() {
  if (!kvcache_reorder_enabled_) {
    return nullptr;
  }

  kv_src_indices_.clear();
  kv_dst_indices_.clear();
  return nullptr;
}

OrtStatus* OvComputeInfoStateful::SetReorderKVCacheStatus(const std::vector<int32_t>& src_indices,
                                                          const std::vector<int32_t>& dst_indices) {
  if (!kvcache_reorder_enabled_) {
    return ort_api.CreateStatus(ORT_INVALID_ARGUMENT,
                                "KV cache reorder is not enabled for this model/device");
  }

  if (src_indices.size() != dst_indices.size()) {
    auto msg = std::format("KV cache reorder requires matching src/dst counts but received {} and {}",
                           src_indices.size(), dst_indices.size());
    return ort_api.CreateStatus(ORT_INVALID_ARGUMENT, msg.c_str());
  }

  kv_src_indices_ = src_indices;
  kv_dst_indices_ = dst_indices;
  return nullptr;
}

}  // namespace openvino_ep_plugin
}  // namespace onnxruntime
