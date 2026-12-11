// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include "ov_data_transfer.h"

#include <algorithm>

#include "ort_api_version.h"

namespace onnxruntime {
namespace openvino_ep_plugin {

static bool IsHostAccessibleMemory(const OrtMemoryDevice* memory_device) {
  if (memory_device == nullptr) {
    return false;
  }

  const auto& ep_api = Ort::GetEpApi();
  return ep_api.MemoryDevice_GetDeviceType(memory_device) == OrtMemoryInfoDeviceType_CPU ||
         ep_api.MemoryDevice_GetMemoryType(memory_device) == OrtDeviceMemoryType_HOST_ACCESSIBLE;
}

OvDataTransfer::OvDataTransfer(Ort::Logger logger, std::vector<DeviceMemoryContext> device_memory_contexts)
    : OrtDataTransferImpl{}, logger_(logger), device_memory_contexts_(std::move(device_memory_contexts)) {
  ort_version_supported = ort_runtime_api_version;
  OrtDataTransferImpl::Release = OVEP_API_ENTRY(OvDataTransfer, Release);
  OrtDataTransferImpl::CanCopy = OVEP_API_ENTRY(OvDataTransfer, CanCopy);
  OrtDataTransferImpl::CopyTensors = OVEP_API_ENTRY(OvDataTransfer, CopyTensors);
}

const OvDataTransfer::DeviceMemoryContext* OvDataTransfer::FindContextForOrtDevice(const OrtMemoryDevice* memory_device) const {
  if (memory_device == nullptr ||
      Ort::GetEpApi().MemoryDevice_GetMemoryType(memory_device) != OrtDeviceMemoryType_DEFAULT) {
    return nullptr;
  }

  const auto identity = GetMemoryDeviceIdentity(memory_device);
  const auto it = std::find_if(device_memory_contexts_.begin(), device_memory_contexts_.end(), [identity](const auto& entry) {
    return entry.ort_device == identity;
  });
  return it == device_memory_contexts_.end() ? nullptr : &*it;
}

bool OvDataTransfer::CanCopy(const OrtMemoryDevice* src_device,
                             const OrtMemoryDevice* dst_device) const {
  const auto* src_context = FindContextForOrtDevice(src_device);
  const auto* dst_context = FindContextForOrtDevice(dst_device);
  if (src_context != nullptr && dst_context != nullptr) {
    return src_context == dst_context;
  }

  return (src_context != nullptr || IsHostAccessibleMemory(src_device)) &&
         (dst_context != nullptr || IsHostAccessibleMemory(dst_device));
}

OrtStatus* OvDataTransfer::CopyTensors(const OrtValue** src_tensors,
                                       OrtValue** dst_tensors,
                                       OrtSyncStream** /*streams*/,
                                       size_t count) {
  OVEP_ENFORCE(count == 0 || (src_tensors != nullptr && dst_tensors != nullptr),
               "Tensor arrays must be non-null when copying tensors");

  for (size_t i = 0; i < count; ++i) {
    OVEP_ENFORCE(src_tensors[i] != nullptr && dst_tensors[i] != nullptr,
                 "Source and destination tensors must be non-null");

    Ort::ConstValue src{src_tensors[i]};
    Ort::UnownedValue dst{dst_tensors[i]};

    const bool src_is_string = src.GetTensorTypeAndShapeInfo().GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING;
    const bool dst_is_string = dst.GetTensorTypeAndShapeInfo().GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING;
    OVEP_ENFORCE(src_is_string == dst_is_string, "Cannot copy between string and non-string tensors");

    const OrtMemoryDevice* src_device = Ort::GetEpApi().Value_GetMemoryDevice(src);
    const OrtMemoryDevice* dst_device = Ort::GetEpApi().Value_GetMemoryDevice(dst);

    if (src_is_string) {
      OVEP_ENFORCE(IsHostAccessibleMemory(src_device) && IsHostAccessibleMemory(dst_device),
                   "String tensors must use host-accessible memory");

      const size_t count_elements = src.GetTensorTypeAndShapeInfo().GetElementCount();
      if (count_elements == 0) continue;

      OVEP_ENFORCE(dst.GetTensorTypeAndShapeInfo().GetElementCount() >= count_elements,
                   "Destination tensor buffer is too small", count_elements, " elements required but only ",
                   dst.GetTensorTypeAndShapeInfo().GetElementCount(), " elements available");

      if (dst.GetTensorMutableRawData() != src.GetTensorRawData()) {
        for (size_t elem_idx = 0; elem_idx < count_elements; ++elem_idx) {
          dst.FillStringTensorElement(src.GetStringTensorElement(elem_idx).c_str(), elem_idx);
        }
      }
      continue;
    }

    const auto* src_context = FindContextForOrtDevice(src_device);
    const auto* dst_context = FindContextForOrtDevice(dst_device);
    OVEP_ENFORCE((src_context != nullptr || IsHostAccessibleMemory(src_device)) &&
                     (dst_context != nullptr || IsHostAccessibleMemory(dst_device)),
                 "Unsupported tensor memory device for OpenVINO copy");
    OVEP_ENFORCE(src_context == nullptr || dst_context == nullptr || src_context == dst_context,
                 "OpenVINO copy between different GPU devices is unsupported");

    const size_t bytes = src.GetTensorSizeInBytes();
    if (bytes == 0) continue;

    OVEP_ENFORCE(dst.GetTensorSizeInBytes() >= bytes,
                 "Destination tensor buffer is too small",
                 bytes,
                 " bytes required but only ",
                 dst.GetTensorSizeInBytes(),
                 " bytes available");

    const void* src_data = src.GetTensorRawData();
    void* dst_data = dst.GetTensorMutableRawData();

    OVEP_ENFORCE(src_data != nullptr && dst_data != nullptr,
                 "Non-empty tensor copy requires non-null source and destination pointers");

    if (dst_data == src_data) continue;

    auto src_view = CreateTensorView(ov::element::u8, {bytes}, const_cast<void*>(src_data),
                                     src_context != nullptr ? std::optional{src_context->ov_context} : std::nullopt);
    auto dst_view = CreateTensorView(ov::element::u8, {bytes}, dst_data,
                                     dst_context != nullptr ? std::optional{dst_context->ov_context} : std::nullopt);
    src_view.copy_to(dst_view);
  }

  return nullptr;
}

}  // namespace openvino_ep_plugin
}  // namespace onnxruntime
