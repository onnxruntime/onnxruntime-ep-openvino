// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#pragma once

#include <string>
#include <utility>

namespace onnxruntime {
namespace openvino_ep {
namespace utils {

// Common parsing utilities
std::string TrimWhitespace(const std::string& str);
std::string TrimQuotes(const std::string& str);
std::pair<int64_t, int64_t> ParseDimensionRange(const std::string& range_str, const std::string& tensor_name);

}  // namespace utils
}  // namespace openvino_ep
}  // namespace onnxruntime
