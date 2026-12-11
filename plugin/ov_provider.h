// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#pragma once

#include <mutex>
#include <vector>
#include <string>
#include <string_view>
#include <span>
#include <functional>
#include <set>
#include <unordered_set>
#include <filesystem>

#define ORT_API_MANUAL_INIT
#include "onnxruntime/onnxruntime_cxx_api.h"
#undef ORT_API_MANUAL_INIT

#include "ov_plugin_utils.h"
#include "ov_plugin_ver.h"

#include "openvino/runtime/core.hpp"
#include "openvino/frontend/manager.hpp"
#include "ov_custom_allocator.h"
#include "ov_shared_context.h"
#include "ov_ep_context_session.h"
#include "ov_device.h"
#include "ov_plugin_options.h"

struct OrtEpProfilerImpl;

namespace onnxruntime {
namespace openvino_ep_plugin {

struct ModelTransformation {
  using InferRequestInitializer = typename std::function<void(ov::InferRequest&)>;
  using TransformFunc = typename std::function<OrtStatus*(std::shared_ptr<ov::Model>&)>;

  std::string name_;
  TransformFunc transform_func_;
  InferRequestInitializer infer_request_initializer_;  // optional will be checked before use

  ModelTransformation(std::string_view name, TransformFunc func, InferRequestInitializer initializer = nullptr) : name_(name), transform_func_(std::move(func)), infer_request_initializer_(std::move(initializer)) {}
};

struct TransformationPipelineOptions {
  bool dump_before_transformations{false};
  bool dump_after_transformations{false};
  std::string dump_prefix;
  std::filesystem::path dump_dir;
};

class TransformationPipeline
    : public std::vector<ModelTransformation> {
 public:
  using Base = std::vector<ModelTransformation>;
  using Base::Base;

  TransformationPipeline(const TransformationPipelineOptions& options = {}) : options_(options) {}

  OrtStatus* ApplyTransformations(std::shared_ptr<ov::Model>& model) const;
  void InitializeInferRequest(ov::InferRequest& infer_request) const;
  TransformationPipelineOptions options_;
};

struct OvComputeInfo;
struct OnnxIOMapping;
struct EpContextNode;
class OpenVINOEpPlugin : public OrtEp {
 public:
  struct MemoryInfos {
    Ort::ConstMemoryInfo default_{nullptr};
    Ort::ConstMemoryInfo cpu_input_{nullptr};
    Ort::ConstMemoryInfo cpu_output_{nullptr};
  };

  OpenVINOEpPlugin(const std::string& name,
                   const OpenVINOEpPluginOptions& options,
                   const OrtLogger& logger,
                   OvDevice ov_device,
                   std::shared_ptr<ov::Core> ov_core,
                   std::shared_ptr<ov::frontend::FrontEndManager> onnx_fe_manager,
                   MemoryInfos memory_infos);
  ~OpenVINOEpPlugin();

  // Wraps the raw ORT v31+ callback pointers/state into EpContextWriteFunc / EpContextReadFunc.
  // Templated so this header never has to name OrtWriteNamedBufferFunc / OrtReadNamedBufferFunc.
  // The read wrapper also fetches/creates the EP's EPContext allocator; both wrappers throw on
  // host callback failure instead of returning a status.
  template <typename WriteFn, typename ReadFn>
  void SetRawEpContextDataCallbacks(WriteFn write_fn, void* write_state, ReadFn read_fn, void* read_state,
                                    std::shared_ptr<void> config) {
    EpContextWriteFunc wrapped_write;
    if (write_fn != nullptr) {
      wrapped_write = [write_fn, write_state](std::string_view name, std::span<const uint8_t> data) {
        const std::string name_str(name);
        Ort::ThrowOnError(write_fn(write_state, name_str.c_str(), data.data(), data.size()));
      };
    }

    EpContextReadFunc wrapped_read;
    if (read_fn != nullptr) {
      wrapped_read = [this, read_fn, read_state](std::string_view name) -> OwnedBuffer {
        const std::string name_str(name);
        auto allocator = GetOrCreateEpCtxAllocator();
        void* raw_buf = nullptr;
        size_t buf_size = 0;
        Ort::Status status{read_fn(read_state, name_str.c_str(), allocator.get(), &raw_buf, &buf_size)};
        // The allocator is captured so it outlives this buffer even if
        // the provider is torn down before the SharedContext releases it.
        auto owner = std::shared_ptr<void>(raw_buf, [allocator = std::move(allocator)](void* p) {
          if (p != nullptr) {
            allocator->Free(allocator.get(), p);
          }
        });
        Ort::ThrowOnError(status.release());
        OVEP_ENFORCE(raw_buf != nullptr || buf_size == 0, "EPContext read callback returned a null buffer with nonzero size.");
        OVEP_ENFORCE(buf_size != 0, "EPContext read callback returned an empty native blob.");
        return OwnedBuffer{
            .data = std::span<const uint8_t>(static_cast<const uint8_t*>(raw_buf), buf_size),
            .owner = std::move(owner),
        };
      };
    }

    ep_ctx_config_ = std::move(config);
    ep_context_session_.SetDataCallbacks(std::move(wrapped_write), std::move(wrapped_read));
  }

  OVEP_DISABLE_COPY_AND_MOVE(OpenVINOEpPlugin)

  struct ModelInitializerInfo;

  const char* GetName() const noexcept {
    return name_.c_str();
  }

  Ort::Logger GetLogger() const noexcept {
    return logger_;
  }

  OrtStatus* GetCapability(const OrtGraph* graph, OrtEpGraphSupportInfo* graph_support_info);
  OrtStatus* GetDefaultMemoryDevice(const OrtMemoryDevice** device) const;
  OrtStatus* GetEpContextDataCallbackSupport(uint32_t* supported_flags) const;
  OrtStatus* CreateAllocator(const OrtMemoryInfo* memory_info, OrtAllocator** allocator);
  OrtStatus* CreateProfiler(OrtEpProfilerImpl** profiler);
  OrtStatus* GetWeightlessSupport(OrtWeightlessSupport* support) const;
  OrtStatus* Compile(const OrtGraph** graphs, const OrtNode** fused_nodes, size_t count, OrtNodeComputeInfo** node_compute_infos, OrtNode** ep_context_nodes);
  OrtStatus* CompileEpContextNode(const OrtGraph& graph, const OrtNode& fused_node, OrtNodeComputeInfo*& node_compute_info, OrtNode*& ep_context_node);
  void ReleaseNodeComputeInfos(OrtNodeComputeInfo** node_compute_infos, size_t num_node_compute_infos);

  const char* GetCompiledModelCompatibilityInfo(const OrtGraph* graph);

  TransformationPipeline BuildTransformationPipeline(const ModelFilePaths& paths, const std::string& output_node_name,
                                                     Ort::ConstGraph graph);
  OrtStatus* SetDynamicOptions(const char* const* option_keys, const char* const* option_values, size_t num_options);

  OrtStatus* GetFilePaths(const OrtGraph* graph, ModelFilePaths& paths) const;

  static constexpr const char* provider_name_ = kOpenVINOExecutionProvider;

 private:
  // Lazily creates and returns the OVRTAllocator for EPContext reads.
  // Returns null when memory_infos_.cpu_input_ is null (meta-device / virtual factory).
  std::shared_ptr<OrtAllocator> GetOrCreateEpCtxAllocator() const;

 private:
  std::string name_;
  const OrtApi& ort_api{Ort::GetApi()};
  const OrtEpApi& ep_api{Ort::GetEpApi()};
  Ort::Logger logger_;
  const OvDevice ov_device_;
  std::shared_ptr<ov::Core> ov_core_;

  mutable std::mutex ep_ctx_allocator_mutex_;
  mutable std::shared_ptr<OrtAllocator> ep_ctx_allocator_;

  EpContextSession ep_context_session_;
  std::shared_ptr<ov::frontend::FrontEndManager> onnx_fe_manager_;

  const OpenVINOEpPluginOptions options_;
  std::atomic<bool> ov_profiling_enabled_{false};
  std::set<OvComputeInfo*> computes_;
  std::string cached_compatibility_info_;
  MemoryInfos memory_infos_;

  std::shared_ptr<void> ep_ctx_config_;
};

}  // namespace openvino_ep_plugin
}  // namespace onnxruntime
