// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include "ov_ep_context_session.h"
#include "ov_plugin_ver.h"
#include "ov_version.h"
#include "onnxruntime/onnxruntime_session_options_config_keys.h"

namespace onnxruntime::openvino_ep_plugin {

EpContextSession::EpContextSession(EpContextSessionConfig config, Ort::Logger logger,
                                   std::shared_ptr<SharedContextManager> manager)
    : config_(std::move(config)), logger_(logger), shared_context_manager_(std::move(manager)) {}

EpContextSession::~EpContextSession() = default;

void EpContextSession::BeginCompile() {
  partitions_.clear();
  compiled_ = false;
}

EpContextNode EpContextSession::ResolveNode(const OrtNode* node, const ModelFilePaths& paths) const {
  EpContextNode result(node, paths.output_model_path, paths.model_path);
  result.private_fields_.shared_context = shared_context_;
  return result;
}

void EpContextSession::RegisterPartition(size_t index, const PartitionMetadata& metadata,
                                         std::vector<std::string> inputs, std::vector<std::string> outputs,
                                         const ov::CompiledModel& model,
                                         bool newly_compiled) {
  compiled_ |= newly_compiled;
  if (!config_.enable_) {
    return;
  }
  EpContextNode node;
  node.embed_mode = config_.embed_ ? 1u : 0u;
  node.partition_name = metadata.partition_name;
  node.private_fields_.epctx_dir = metadata.paths.output_model_path.parent_path();
  node.private_fields_.node_name = metadata.fused_node_name;
  node.ep_sdk_version = to_string(OpenVINOVersion::GetBuiltVersion());
  node.source = kOpenVINOExecutionProvider;
  node.onnx_model_filename = ToUtf8String(metadata.paths.model_path.filename());
  node.notes = metadata.notes;
  shared_context_->AddNativeBlob(node.partition_name, model);
  if (config_.embed_) {
    node.main_context = partitions_.empty() ? 1 : 0;
  } else {
    node.main_context = 1;
    node.ep_cache_context = ToUtf8String(shared_context_->GetBinPath().filename());
  }
  partitions_.push_back({index, std::move(node), std::move(inputs), std::move(outputs)});
}

OrtStatus* EpContextSession::FinishCompile(OrtNode** output_nodes) {
  for (size_t i = 0; i < partitions_.size(); ++i) {
    if (config_.embed_ && i == 0) {
      continue;
    }
    auto& partition = partitions_[i];
    output_nodes[partition.index] = partition.node.CreateNode(partition.inputs, partition.outputs).release();
  }
  if (config_.enable_ && compiled_) {
    if (!partitions_.empty() && config_.embed_) {
      auto& first = partitions_.front();
      first.node.main_context = 1;
      first.node.ep_cache_context = shared_context_->SerializeToString();
      output_nodes[first.index] = first.node.CreateNode(first.inputs, first.outputs).release();
    } else {
      const bool finalize = config_.stop_ || !config_.share_;
      if (ep_ctx_write_fn_) {
        if (finalize) {
          std::string blob = shared_context_->SerializeToString();
          const std::string file_name = ToUtf8String(shared_context_->GetBinPath().filename());
          // Throws on host callback failure.
          ep_ctx_write_fn_(file_name, std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(blob.data()), blob.size()));
        } else {
          // share=true, stop=false: blob is still accumulating; write is deferred to the stop
          // session. If the stop session runs without ep_ctx_write_fn_ set, the blob will be
          // written to disk instead via Serialize() — or silently lost if the path is unset.
          ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_VERBOSE,
                      "EPContext write callback deferred: sharing session, waiting for stop session to write blob");
        }
      } else {
        if (config_.stop_ && !shared_context_->GetBinPath().empty()) {
          ORT_CXX_LOGF(logger_, ORT_LOGGING_LEVEL_VERBOSE,
                       "EPContext stop session: writing blob to disk (no write callback registered): %s",
                       ToUtf8String(shared_context_->GetBinPath()).c_str());
        }
        shared_context_->Serialize();
      }
    }
    if (config_.stop_) {
      shared_context_manager_->ClearActiveSharedContext();
    }
  }

  partitions_.clear();
  return nullptr;
}

OrtStatus* EpContextSession::InitializeGraph(const OrtGraph* ort_graph, const ModelFilePaths& paths) {
  OVEP_TRACE(logger_);

  bool expected_to_be_initalized = false;

  // Create any shared contexts from native ep context nodes.
  Ort::ConstGraph graph{ort_graph};
  for (const auto& node : graph.GetNodes()) {
    bool is_ep_context = EpContextNode::IsEpContextNode(node);
    if (!is_ep_context) {
      continue;
    }

    EpContextNode ep_context(node, paths.output_model_path, paths.model_path);
    if (ep_context.source == kOpenVINOExecutionProvider &&
        ep_context.private_fields_.type == EpContextNode::EpContextType::Native) {
      expected_to_be_initalized = true;
      if (ep_context.embed_mode) {
        if (ep_context.main_context) {
          OVEP_RETURN_STATUS_IF(shared_context_ != nullptr, ORT_INVALID_GRAPH,
                                "Multiple embedded native EPContext main contexts are not supported.");
          {
            // Each EP instance needs its own SharedContext in embed mode.
            // The blob data is stored inline in BinManager::embedded_string_;
            // sharing one context across sessions causes an access violation
            // when a later Deserialize() overwrites the buffer that earlier
            // sessions' compiled models still reference.
            // Since we don't allow embed_mode with ep context sharing, it's safe
            // to create unique shared context for each ep context node.
            OVEP_TRACE(logger_, "Creating new SharedContext for embed mode");
            shared_context_ = std::make_shared<SharedContext>();
          }
          {
            OVEP_TRACE(logger_, "SharedContext::Deserialize(embed_data)");
            // Move the embed-mode bytes into a shared_ptr<string> owner; the OwnedBuffer
            // view points into that owner so no extra copy lands in BinManager.
            auto owner = std::make_shared<std::string>(std::move(ep_context.ep_cache_context));
            OwnedBuffer buffer{
                .data = std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(owner->data()), owner->size()),
                .owner = std::shared_ptr<void>(owner, owner.get()),
            };
            shared_context_->Deserialize(std::move(buffer));
            break;  // Embed-mode contexts should not have additional blobs, so we can stop after the first one.
          }
        }
      } else {
        const auto bin_path = ep_context.GetEpContextPath();
        if (ep_ctx_read_fn_) {
          // `bin_path` is a host-chosen key, not a file on disk, and distinct models can collide
          // on it. Use a private SharedContext so the path-keyed cache can't hand this session a
          // different model's already-deserialized context; the read callback self-delivers our
          // full blob anyway.
          OVEP_TRACE(logger_, "SharedContext::Deserialize(via EPContext read callback)");
          shared_context_ = std::make_shared<SharedContext>(bin_path);
          const std::string file_name = ToUtf8String(bin_path.filename());
          // Throws on host callback failure; hand the allocator-owned memory directly to
          // SharedContext so the bin manager can build a non-owning ov::Tensor view over these
          // bytes without an extra copy.
          OwnedBuffer buffer = ep_ctx_read_fn_(file_name);
          OVEP_RETURN_IF(buffer.data.empty(), ort_api,
                         std::format("EPContext read callback returned an empty buffer for '{}'", file_name).c_str());
          shared_context_->Deserialize(std::move(buffer));
        } else {
          // Without ep.context_file_path, ORT reports the external initializers folder as the model path,
          // so ep_cache_context is resolved there instead of next to the EPContext model
          const bool resolved_from_initializers_dir =
              config_.path_.empty() && !config_.external_initializers_dir_.empty();
          if (resolved_from_initializers_dir) {
            // A same-named bin in that folder may belong to another model; the EP cannot tell
            ORT_CXX_LOG(logger_, ORT_LOGGING_LEVEL_WARNING,
                        std::format("Resolving external EP context file {} from {} because {} is not set. "
                                    "Set {} to the EPContext model path to make sure the intended file is used.",
                                    ToUtf8String(bin_path), kOrtSessionOptionsModelExternalInitializersFileFolderPath,
                                    kOrtSessionOptionEpContextFilePath, kOrtSessionOptionEpContextFilePath)
                            .c_str());
          }
          if (!std::filesystem::exists(bin_path)) {
            std::string message = std::format("External EP context file not found: {}", ToUtf8String(bin_path));
            // Keep the hint in the returned error too; callers may not see the log
            if (resolved_from_initializers_dir) {
              message += std::format(". It was resolved from {}; set {} to the EPContext model path.",
                                     kOrtSessionOptionsModelExternalInitializersFileFolderPath,
                                     kOrtSessionOptionEpContextFilePath);
            }
            return Ort::Status(message.c_str(), ORT_NO_SUCHFILE).release();
          }
          OVEP_TRACE(logger_, "SharedContextManager::GetOrCreateSharedContext(path=%s)", ToUtf8String(bin_path).c_str());
          shared_context_ = shared_context_manager_->GetOrCreateSharedContext(bin_path);
          OVEP_TRACE(logger_, "SharedContext::Deserialize()");
          shared_context_->Deserialize();
        }
        break;  // Stop after the first native EP context node since they should all point to the same shared context.
      }
    }
  }

  OVEP_ENFORCE(!expected_to_be_initalized || shared_context_, "Did not find binary information in ep context nodes.");

  // No ep context nodes found - create a shared context that can hold native blobs or shared weights.
  if (!shared_context_) {
    auto bin_path = BinManager::GetBinPathForModel(paths.output_model_path);
    if (config_.enable_ && config_.share_) {
      // We're creating a shared ep context model set: get or create the active context.
      OVEP_TRACE(logger_, "SharedContextManager::GetOrCreateActiveSharedContext(bin_path=%s)", ToUtf8String(bin_path).c_str());
      shared_context_ = shared_context_manager_->GetOrCreateActiveSharedContext(bin_path);
    } else if (config_.share_) {
      OVEP_TRACE(logger_, "SharedContextManager::GetOrCreateSharedContext(bin_path=%s)", ToUtf8String(bin_path).c_str());
      shared_context_ = shared_context_manager_->GetOrCreateSharedContext(bin_path);
    } else {
      // Keep generated blobs out of the path cache used to deserialize EPContext models.
      OVEP_TRACE(logger_, "Creating new SharedContext(bin_path=%s)", ToUtf8String(bin_path).c_str());
      shared_context_ = std::make_shared<SharedContext>(bin_path);
    }
  }

  return nullptr;
}

}  // namespace onnxruntime::openvino_ep_plugin
