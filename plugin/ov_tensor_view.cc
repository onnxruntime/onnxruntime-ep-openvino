// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include "ov_tensor_view.h"

#include "openvino/runtime/intel_gpu/remote_properties.hpp"

namespace onnxruntime {
namespace openvino_ep_plugin {

MemoryDeviceIdentity GetMemoryDeviceIdentity(const OrtMemoryDevice* memory_device) {
  OVEP_ENFORCE(memory_device != nullptr, "Cannot query identity for a null memory device");

  const auto& ep_api = Ort::GetEpApi();
  return {ep_api.MemoryDevice_GetDeviceType(memory_device),
          ep_api.MemoryDevice_GetVendorId(memory_device),
          ep_api.MemoryDevice_GetDeviceId(memory_device)};
}

MemoryDeviceIdentity GetMemoryDeviceIdentity(Ort::ConstMemoryInfo memory_info) {
  OVEP_ENFORCE(memory_info != nullptr, "Cannot query identity for a null memory info");
  return GetMemoryDeviceIdentity(Ort::GetEpApi().MemoryInfo_GetMemoryDevice(memory_info));
}

bool IsDeviceMemory(const OrtValue* value) {
  OVEP_ENFORCE(value != nullptr, "Cannot query memory binding for a null OrtValue");

  const auto& ep_api = Ort::GetEpApi();
  const OrtMemoryDevice* memory_device = ep_api.Value_GetMemoryDevice(value);
  if (memory_device == nullptr) {
    return false;
  }

  return ep_api.MemoryDevice_GetMemoryType(memory_device) == OrtDeviceMemoryType_DEFAULT &&
         ep_api.MemoryDevice_GetDeviceType(memory_device) != OrtMemoryInfoDeviceType_CPU;
}

ov::Tensor CreateTensorView(const ov::element::Type& type,
                            const ov::Shape& shape,
                            void* data,
                            std::optional<ov::RemoteContext> remote_context) {
  if (remote_context) {
    OVEP_ENFORCE(type != ov::element::string, "String tensors must use host-accessible memory");
    return remote_context->create_tensor(
        type, shape,
        {ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::USM_USER_BUFFER),
         ov::intel_gpu::mem_handle(data)});
  }

  return ov::Tensor(type, shape, data);
}

}  // namespace openvino_ep_plugin
}  // namespace onnxruntime
