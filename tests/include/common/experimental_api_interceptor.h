// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#pragma once

#include <onnxruntime/onnxruntime_c_api.h>

namespace ovep_tests {

void reject_experimental_apis(bool reject);
bool experimental_apis_rejected();
size_t rejected_experimental_query_count();
OrtExperimentalFnPtr resolve_ep_experimental_function(const char* name);

}  // namespace ovep_tests
