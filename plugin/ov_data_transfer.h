// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#pragma once

#include <vector>

#include "ov_utils.h"
#include "ov_tensor_view.h"
#include "openvino/runtime/remote_context.hpp"

namespace onnxruntime {
namespace openvino_ep_plugin {

class OvDataTransfer : public OrtDataTransferImpl {
 public:
  struct DeviceMemoryContext {
    MemoryDeviceIdentity ort_device;
    ov::RemoteContext ov_context;
  };

  OvDataTransfer(Ort::Logger logger, std::vector<DeviceMemoryContext> device_memory_contexts);
  ~OvDataTransfer() = default;

  OVEP_DISABLE_COPY_AND_MOVE(OvDataTransfer)

  Ort::Logger GetLogger() const { return logger_; }

  void Release() noexcept { delete this; }

  bool CanCopy(const OrtMemoryDevice* src_device,
               const OrtMemoryDevice* dst_device) const;

  OrtStatus* CopyTensors(const OrtValue** src_tensors,
                         OrtValue** dst_tensors,
                         OrtSyncStream** streams,
                         size_t count);

 private:
  const DeviceMemoryContext* FindContextForOrtDevice(const OrtMemoryDevice* memory_device) const;

  Ort::Logger logger_;
  // ORT memory device IDs are assigned during enumeration; they are not OpenVINO GPU indices.
  const std::vector<DeviceMemoryContext> device_memory_contexts_;
};

}  // namespace openvino_ep_plugin
}  // namespace onnxruntime
