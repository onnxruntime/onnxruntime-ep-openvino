// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include "ov_onnx_dump.h"

// ort_graph_to_proto.h uses assert and std::unordered_map without including their headers.
#include <cassert>
#include <cstdint>
#include <fstream>
#include <string>
#include <unordered_map>

#define ORT_EP_UTILS_ORT_GRAPH_TO_PROTO_IMPL
#include <ort_graph_to_proto.h>
#undef ORT_EP_UTILS_ORT_GRAPH_TO_PROTO_IMPL

namespace onnxruntime {
namespace openvino_ep_plugin {

// Shutdown our protobuf instance prior to library unload to avoid potential memory leaks.
struct ProtoShutdown {
  ~ProtoShutdown() {
    google::protobuf::ShutdownProtobufLibrary();
  }
} proto_shutdown_instance;

namespace {

// OrtGraphToProto calls TensorTypeAndShape_HasShape, added in ORT API 24; older OrtApi tables lack that entry.
constexpr uint32_t kMinOrtApiVersion = 24;

}  // namespace

void DumpGraphAsOnnx(Ort::ConstGraph graph, const std::filesystem::path& onnx_path) {
  OVEP_ENFORCE(ort_runtime_api_version >= kMinOrtApiVersion, "ONNX subgraph dump requires ORT API version ",
               kMinOrtApiVersion, " or newer; runtime provides ", ort_runtime_api_version);
  const OrtGraph* ort_graph = graph;
  OVEP_ENFORCE(ort_graph != nullptr, "Cannot dump a null graph to ONNX");

  onnx::ModelProto model;
  const Ort::Status status = OrtEpUtils::OrtGraphToProto(*ort_graph, model);
  OVEP_ENFORCE(status.IsOK(), "Failed to convert subgraph to ONNX: ", status.GetErrorMessage());
  model.set_producer_name(kOpenVINOExecutionProvider);

  std::ofstream out(onnx_path, std::ios::binary | std::ios::trunc);
  OVEP_ENFORCE(out.is_open(), "Failed to create ONNX dump file: ", ToUtf8String(onnx_path));
  OVEP_ENFORCE(model.SerializeToOstream(&out), "Failed to serialize ONNX dump: ", ToUtf8String(onnx_path));
}

}  // namespace openvino_ep_plugin
}  // namespace onnxruntime
