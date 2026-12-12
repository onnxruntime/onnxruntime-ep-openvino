// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <vector>

#include "ov_ep_context.h"
#include "ov_plugin_options.h"

namespace onnxruntime::openvino_ep_plugin {

using EpContextWriteFunc = std::function<void(std::string_view, std::span<const uint8_t>)>;
using EpContextReadFunc = std::function<OwnedBuffer(std::string_view)>;

struct ModelFilePaths {
  std::filesystem::path model_path;
  std::filesystem::path output_model_path;
};

class EpContextSession {
 public:
  struct PartitionMetadata {
    std::string partition_name;
    std::string fused_node_name;
    ModelFilePaths paths;
    std::string notes{};
  };

  EpContextSession(EpContextSessionConfig config, Ort::Logger logger,
                   std::shared_ptr<SharedContextManager> manager);
  ~EpContextSession();
  OVEP_DISABLE_COPY_AND_MOVE(EpContextSession)

  OrtStatus* InitializeGraph(const OrtGraph* graph, const ModelFilePaths& paths);
  EpContextNode ResolveNode(const OrtNode* node, const ModelFilePaths& paths) const;
  void BeginCompile();
  void RegisterPartition(size_t index, const PartitionMetadata& metadata, std::vector<std::string> inputs,
                         std::vector<std::string> outputs,
                         const ov::CompiledModel& model, bool newly_compiled);
  OrtStatus* FinishCompile(OrtNode** output_nodes);

  const std::shared_ptr<SharedContext>& GetSharedContext() const { return shared_context_; }
  void SetWeightsFile(const std::filesystem::path& path) { shared_context_->SetWeightsFile(path); }
  void SetDataCallbacks(EpContextWriteFunc write, EpContextReadFunc read) {
    ep_ctx_write_fn_ = std::move(write);
    ep_ctx_read_fn_ = std::move(read);
  }

 private:
  struct Partition {
    size_t index;
    EpContextNode node;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
  };
  const EpContextSessionConfig config_;
  Ort::Logger logger_;
  const OrtApi& ort_api{Ort::GetApi()};
  std::shared_ptr<SharedContextManager> shared_context_manager_;
  std::shared_ptr<SharedContext> shared_context_;
  EpContextWriteFunc ep_ctx_write_fn_;
  EpContextReadFunc ep_ctx_read_fn_;
  std::vector<Partition> partitions_;
  bool compiled_{false};
};

}  // namespace onnxruntime::openvino_ep_plugin
