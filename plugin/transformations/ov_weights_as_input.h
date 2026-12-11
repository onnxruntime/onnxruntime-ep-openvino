// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#pragma once

#include "ov_shared_context.h"

namespace onnxruntime {
namespace openvino_ep_plugin {

namespace weights_as_inputs {
// A null graph is reserved for OVIR loading, where original ONNX operator identities are unavailable.
OrtStatus* TransformSharedWeightsToInputs(std::shared_ptr<ov::Model>& model, SharedContext& shared_context,
                                          Ort::ConstGraph graph);
}  // namespace weights_as_inputs

}  // namespace openvino_ep_plugin
}  // namespace onnxruntime
