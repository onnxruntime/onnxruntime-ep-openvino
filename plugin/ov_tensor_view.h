// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>

#include "ov_utils.h"

#include "openvino/runtime/remote_context.hpp"
#include "openvino/runtime/tensor.hpp"

namespace onnxruntime {
namespace openvino_ep_plugin {

// Match tensor memory to its GPU context by value; borrowed ORT descriptors can have
// different addresses even when they describe the same device.
struct MemoryDeviceIdentity {
  OrtMemoryInfoDeviceType device_type{OrtMemoryInfoDeviceType_CPU};
  uint32_t vendor_id{0};
  uint32_t device_id{0};

  bool operator==(const MemoryDeviceIdentity&) const = default;
};

MemoryDeviceIdentity GetMemoryDeviceIdentity(const OrtMemoryDevice* memory_device);
MemoryDeviceIdentity GetMemoryDeviceIdentity(Ort::ConstMemoryInfo memory_info);
bool IsDeviceMemory(const OrtValue* value);

ov::Tensor CreateTensorView(const ov::element::Type& type,
                            const ov::Shape& shape,
                            void* data,
                            std::optional<ov::RemoteContext> remote_context = std::nullopt);

}  // namespace openvino_ep_plugin
}  // namespace onnxruntime
