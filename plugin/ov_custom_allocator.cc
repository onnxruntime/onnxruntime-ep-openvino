// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#ifdef _WIN32
#include <malloc.h>  // For _aligned_malloc and _aligned_free
#else
#include <cstdlib>  // For posix_memalign and free
#endif

#include "ov_custom_allocator.h"
#include "openvino/runtime/remote_context.hpp"
#include "openvino/runtime/intel_gpu/remote_properties.hpp"
#include "openvino/runtime/intel_npu/level_zero/level_zero.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"

namespace onnxruntime {
namespace openvino_ep_plugin {

static void* AlignedAlloc(size_t size, size_t alignment) {
  if (size == 0) return nullptr;

  void* ptr;
#if _MSC_VER
  ptr = _aligned_malloc(size, alignment);
  if (ptr == nullptr)
    throw std::bad_alloc();
#else
  int ret = posix_memalign(&ptr, alignment, size);
  if (ret != 0)
    throw std::bad_alloc();
#endif
  return ptr;
}

static void AlignedFree(void* ptr) {
  if (ptr == nullptr) return;

#ifdef _WIN32
  _aligned_free(ptr);
#else
  ::free(ptr);
#endif
}

OVRTAllocator::OVRTAllocator(ov::Core& core, const OrtMemoryInfo& mem_info, const OvDevice& ov_device, Ort::Logger logger)
    : OvBaseAllocator{logger}, memory_info_(&mem_info) {
  const Ort::ConstMemoryInfo info{&mem_info};
  device_memory_ = info.GetDeviceType() == OrtMemoryInfoDeviceType_GPU &&
                   info.GetDeviceMemoryType() == OrtDeviceMemoryType_DEFAULT;

  if (device_memory_) {
    remote_ctx_ = core.get_default_context(ov_device);
  } else {
    try {
      remote_ctx_ = core.get_default_context(ov_device);
    } catch (...) {
      // CPU and runtimes without a host remote context use aligned host memory.
    }
  }

  OrtAllocator::Alloc = OVEP_API_ENTRY(OVRTAllocator, Alloc);
  OrtAllocator::Free = OVEP_API_ENTRY(OVRTAllocator, Free);
  OrtAllocator::Info = OVEP_API_ENTRY(OVRTAllocator, Info);
}

void* OVRTAllocator::Alloc(size_t size) {
  if (size == 0) {
    return nullptr;
  }

  if (!remote_ctx_) {
    return AlignedAlloc(size, alignment_);
  }

  ov::Tensor tensor;
  void* ptr;
  if (device_memory_) {
    auto remote_tensor = remote_ctx_->create_tensor(
        ov::element::Type_t::u8, {size},
        {ov::intel_gpu::shared_mem_type(ov::intel_gpu::SharedMemType::USM_DEVICE_BUFFER)});
    ptr = remote_tensor.get_params().at(ov::intel_gpu::mem_handle.name()).as<void*>();
    tensor = std::move(remote_tensor);
  } else {
    tensor = remote_ctx_->create_host_tensor(ov::element::Type_t::u8, {size});
    ptr = tensor.data();
  }
  OVEP_ENFORCE(ptr != nullptr, "OpenVINO returned a null pointer for a non-empty allocation");

  std::lock_guard<std::mutex> lock(mutex_);
  allocated_.emplace(ptr, std::move(tensor));
  return ptr;
}

void OVRTAllocator::Free(void* p) {
  if (p == nullptr) {
    return;
  }

  if (!remote_ctx_) {
    AlignedFree(p);
    return;
  }

  std::lock_guard<std::mutex> lock(mutex_);
  allocated_.erase(p);
}

const OrtMemoryInfo* OVRTAllocator::Info() const {
  return memory_info_;
}

}  // namespace openvino_ep_plugin
}  // namespace onnxruntime
