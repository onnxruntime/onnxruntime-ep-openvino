// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>

#include "ov_utils.h"

namespace onnxruntime {
namespace openvino_ep_plugin {

// True only in builds that compile ov_onnx_dump.cc and link protobuf (CMake sets OVEP_ONNX_DUMP_ENABLED).
inline constexpr bool kOnnxDumpEnabled = OVEP_ONNX_DUMP_ENABLED != 0;

// Writes `graph` as a standalone ONNX model via ORT's OrtGraphToProto, with all initializers inline. Throws on failure.
void DumpGraphAsOnnx(Ort::ConstGraph graph, const std::filesystem::path& onnx_path);

}  // namespace openvino_ep_plugin
}  // namespace onnxruntime
