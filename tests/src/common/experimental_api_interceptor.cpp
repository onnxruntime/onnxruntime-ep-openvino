// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include "experimental_api_interceptor.h"
#include "ep_registration.h"
#include "path_utils.h"

#include <atomic>
#include <memory>
#include <stdexcept>
#include <vector>

#ifndef _WIN32
#include <dlfcn.h>
#endif

namespace ovep_tests {
namespace {

const OrtApi* real_api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
std::atomic<bool> reject_queries{false};
std::atomic<size_t> status_calls{0};
std::atomic<size_t> rejected_queries{0};
std::atomic<const OrtApi*> ep_api{nullptr};

OrtExperimentalFnPtr ORT_API_CALL get_experimental_function(const char* name) noexcept {
  if (reject_queries.load()) {
    rejected_queries.fetch_add(1);
    return nullptr;
  }
  return real_api->GetExperimentalFunction(name);
}

OrtStatus* ORT_API_CALL create_status(OrtErrorCode code, const char* message) noexcept {
  status_calls.fetch_add(1);
  return real_api->CreateStatus(code, message);
}

OrtStatus* ORT_API_CALL get_logger_severity(const OrtLogger* logger, OrtLoggingLevel* level) noexcept {
  // The priming call has no ORT-owned logger and creates no factories.
  if (logger == nullptr) {
    *level = ORT_LOGGING_LEVEL_FATAL;
    return nullptr;
  }
  return real_api->Logger_GetLoggingSeverityLevel(logger, level);
}

const OrtApi& intercepted_api() {
  static const OrtApi table = [] {
    if (real_api == nullptr) {
      throw std::runtime_error("ORT cannot provide the API version used to build ovep_tests");
    }
    auto copy = *real_api;
    copy.GetExperimentalFunction = get_experimental_function;
    copy.CreateStatus = create_status;
    // Priming passes no logger, but the EP queries its severity before rejecting zero factory capacity.
    copy.Logger_GetLoggingSeverityLevel = get_logger_severity;
    return copy;
  }();
  return table;
}

const OrtApi* ORT_API_CALL get_api(uint32_t version) noexcept {
  return version > ORT_API_VERSION || OrtGetApiBase()->GetApi(version) == nullptr ? nullptr : ep_api.load();
}

const char* ORT_API_CALL get_version() noexcept { return OrtGetApiBase()->GetVersionString(); }

const OrtApiBase intercepted_base{get_api, get_version};

fs::path executable_directory() {
#ifdef _WIN32
  std::vector<wchar_t> buffer(256);
  for (;;) {
    const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (length == 0) {
      throw std::runtime_error("Cannot determine the test executable path");
    }
    if (length < buffer.size()) {
      return fs::path(std::wstring(buffer.data(), length)).parent_path();
    }
    buffer.resize(buffer.size() * 2);
  }
#else
  return fs::read_symlink("/proc/self/exe").parent_path();
#endif
}

class retained_library {
 public:
  explicit retained_library(const fs::path& path) {
#ifdef _WIN32
    handle_ = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (handle_ == nullptr) {
      throw std::runtime_error("Cannot load EP for API interception: " + path_to_utf8(path));
    }
    auto entry = reinterpret_cast<create_factories_t>(GetProcAddress(handle_, "CreateEpFactories"));
#else
    handle_ = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle_ == nullptr) {
      throw std::runtime_error(std::string("Cannot load EP for API interception: ") + dlerror());
    }
    auto entry = reinterpret_cast<create_factories_t>(dlsym(handle_, "CreateEpFactories"));
#endif
    if (entry == nullptr) {
      close();
      throw std::runtime_error("EP has no CreateEpFactories export");
    }
    // Insufficient capacity initializes the EP's API without retaining factories.
    // The CreateStatus counter proves the EP used our shimmed API to report the error.
    const auto previous_calls = status_calls.load();
    size_t count = 0;
    Ort::Status status(entry("OpenVINOExecutionProvider", &intercepted_base, nullptr, nullptr, 0, &count));
    if (status.IsOK() || status.GetErrorCode() != ORT_INVALID_ARGUMENT || status_calls.load() == previous_calls) {
      close();
      throw std::runtime_error("EP did not initialize with the intercepted ORT API table");
    }
  }

  ~retained_library() { close(); }
  OVEP_TESTS_DISABLE_COPY_AND_ASSIGN(retained_library)

 private:
  using create_factories_t = OrtStatus* (*)(const char*, const OrtApiBase*, const OrtLogger*, OrtEpFactory**,
                                            size_t, size_t*);
  void close() noexcept {
    if (handle_ != nullptr) {
#ifdef _WIN32
      FreeLibrary(handle_);
#else
      dlclose(handle_);
#endif
      handle_ = nullptr;
    }
  }
#ifdef _WIN32
  HMODULE handle_ = nullptr;
#else
  void* handle_ = nullptr;
#endif
};

}  // namespace

void register_ep_library(Ort::Env& env, const char* name, const fs::path& library_path) {
  const auto filename = library_path.filename();
  if (filename == "onnxruntime_providers_openvino.dll" || filename == "libonnxruntime_providers_openvino.so") {
    env.RegisterExecutionProviderLibrary(name, library_path.c_str());
    return;
  }
  // Resolve once so priming and ORT cannot select different copies through loader search paths.
  const auto resolved_path = fs::canonical(library_path.has_parent_path()
                                               ? library_path
                                               : executable_directory() / library_path);
  ep_api.store(&intercepted_api());
  // Keep the module alive until ORT takes ownership; a resident module keeps the same shim.
  retained_library library(resolved_path);
  env.RegisterExecutionProviderLibrary(name, resolved_path.c_str());
}

void reject_experimental_apis(bool reject) { reject_queries.store(reject); }
bool experimental_apis_rejected() { return reject_queries.load(); }
size_t rejected_experimental_query_count() { return rejected_queries.load(); }
OrtExperimentalFnPtr resolve_ep_experimental_function(const char* name) {
  return intercepted_api().GetExperimentalFunction(name);
}

}  // namespace ovep_tests
