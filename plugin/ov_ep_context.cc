// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include "ov_ep_context.h"
#include "ov_compute.h"

namespace onnxruntime::openvino_ep_plugin {
Ort::Node EpContextNode::CreateNode(const OnnxIOMapping& io_map) const {
  return CreateNode(io_map.input_names, io_map.output_names);
}

Ort::Node EpContextNode::CreateNode(const std::vector<std::string>& inputs,
                                    const std::vector<std::string>& outputs) const {
  // Create attributes using C++ API
  std::vector<Ort::OpAttr> attributes;
  auto add_attr_string = [&](const char* name, auto& value) {
    if (!value.empty()) {
      attributes.emplace_back(name, value.c_str(), gsl::narrow<int>(value.size()), ORT_OP_ATTR_STRING);
    }
  };
  auto add_attr_int64 = [&](const char* name, int64_t value) {
    attributes.emplace_back(name, &value, 1, ORT_OP_ATTR_INT);
  };

  add_attr_int64("main_context", main_context);
  add_attr_int64("embed_mode", embed_mode);
  if (max_size.has_value()) {
    add_attr_int64("max_size", max_size.value());
  }
  add_attr_string("ep_cache_context", ep_cache_context);
  add_attr_string("ep_sdk_version", ep_sdk_version);
  add_attr_string("onnx_model_filename", onnx_model_filename);
  add_attr_string("hardware_architecture", hardware_architecture);
  add_attr_string("partition_name", partition_name);
  add_attr_string("source", source);
  add_attr_string("notes", notes);

  return Ort::Node(
      ep_context_op_type,
      ep_context_domain,
      private_fields_.node_name,
      inputs,
      outputs,
      attributes);
}
}  // namespace onnxruntime::openvino_ep_plugin
