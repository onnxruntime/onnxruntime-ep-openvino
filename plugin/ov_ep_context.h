// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <cstdint>
#include <format>
#include <gsl/narrow>
#include <optional>

#include "ov_shared_context.h"
#include "ov_utils.h"

namespace onnxruntime {
namespace openvino_ep_plugin {

struct OnnxIOMapping;

struct EpContextNode {
  int64_t main_context{1};
  int64_t embed_mode{1};
  std::optional<int64_t> max_size{0};
  std::string ep_cache_context;
  std::string ep_sdk_version;
  std::string onnx_model_filename;
  std::string hardware_architecture;
  std::string partition_name;
  std::string source;
  std::string notes;

  enum class EpContextType {
    Native,
    OV_IR,
  };

  struct private_fields {
    EpContextType type{EpContextType::Native};
    std::string node_name{"OpenVINO_EP_Node"};
    std::filesystem::path epctx_dir{};
    std::shared_ptr<SharedContext> shared_context{nullptr};
  } private_fields_;

  static constexpr const char* ep_context_op_type = "EPContext";
  static constexpr const char* ep_context_domain = "com.microsoft";

  // Default constructor for manual initialization
  explicit EpContextNode() = default;

  // Constructs an EpContextNode that initializes its fields from an OrtNode
  EpContextNode(const OrtNode* node, const std::filesystem::path& ep_context_path,
                const std::filesystem::path& model_path) {
    Ort::ConstNode ort_node{node};

    // Helper lambda to extract int64 attribute values
    auto get_attr_int64 = [&](const char* name, int64_t default_val) -> int64_t {
      Ort::ConstOpAttr attr{nullptr};
      auto status = ort_node.GetAttributeByName(name, attr);
      if (!status.IsOK() || attr == nullptr || attr.GetType() != ORT_OP_ATTR_INT) {
        return default_val;
      }
      int64_t val = 0;
      Ort::ThrowOnError(attr.GetValue(val));
      return val;
    };

    // Helper lambda to extract string attribute values
    auto get_attr_string = [&](const char* name) -> std::string {
      Ort::ConstOpAttr attr{nullptr};
      auto status = ort_node.GetAttributeByName(name, attr);
      if (!status.IsOK() || attr == nullptr || attr.GetType() != ORT_OP_ATTR_STRING) {
        return std::string{};
      }
      std::string val;
      Ort::ThrowOnError(attr.GetValue(val));
      return val;
    };

    main_context = get_attr_int64("main_context", 1);
    ep_cache_context = get_attr_string("ep_cache_context");
    embed_mode = get_attr_int64("embed_mode", 1);
    ep_sdk_version = get_attr_string("ep_sdk_version");
    onnx_model_filename = get_attr_string("onnx_model_filename");
    hardware_architecture = get_attr_string("hardware_architecture");
    partition_name = get_attr_string("partition_name");
    source = get_attr_string("source");
    notes = get_attr_string("notes");
    max_size = get_attr_int64("max_size", 0);

    private_fields_.epctx_dir = ep_context_path.parent_path();
    if (embed_mode == 0 && ep_cache_context.ends_with(".xml")) {
      private_fields_.type = EpContextType::OV_IR;
      private_fields_.epctx_dir = model_path.parent_path();
    }
  }

  static bool IsEpContextNode(const Ort::ConstNode& node) {
    return node.GetOperatorType() == ep_context_op_type &&
           node.GetDomain() == ep_context_domain;
  }

  std::filesystem::path GetEpContextPath() const {
    if (embed_mode == 1) {
      return std::filesystem::path{};
    }
    const auto relative_location = PathFromUtf8(ep_cache_context);
    OVEP_ENFORCE(IsSafeRelativeSubpath(relative_location),
                 "Error: ep_cache_context must be a relative path within the model directory: ", ep_cache_context);
    return private_fields_.epctx_dir / relative_location;
  }

  // Create an Ort::Node representing this EpContextNode with inputs/outputs from io_map
  Ort::Node CreateNode(const OnnxIOMapping& io_map) const;
  Ort::Node CreateNode(const std::vector<std::string>& inputs, const std::vector<std::string>& outputs) const;
};

}  // namespace openvino_ep_plugin
}  // namespace onnxruntime
