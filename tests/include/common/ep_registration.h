// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <onnxruntime/onnxruntime_cxx_api.h>

namespace ovep_tests {

void register_ep_library(Ort::Env& env, const char* name, const std::filesystem::path& library_path);

}  // namespace ovep_tests
