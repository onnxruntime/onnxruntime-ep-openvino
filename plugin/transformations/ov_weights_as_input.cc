// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include "transformations/ov_weights_as_input.h"

#include <algorithm>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "ov_utils.h"
#include "openvino/pass/pattern/matcher.hpp"
#include "openvino/op/ops.hpp"
#include "openvino/pass/pattern/op/label.hpp"
#include "openvino/pass/pattern/op/optional.hpp"
#include "openvino/pass/pattern/op/wrap_type.hpp"

namespace onnxruntime {
namespace openvino_ep_plugin {

static bool IsMatMulNBits(Ort::ConstNode node) {
  return node.GetDomain() == "com.microsoft" && node.GetOperatorType() == "MatMulNBits";
}

static std::optional<int64_t> GetInt64Attr(Ort::ConstNode node, const char* name) {
  Ort::ConstOpAttr attr{nullptr};
  auto status = node.GetAttributeByName(name, attr);
  if (!status.IsOK() || attr == nullptr || attr.GetType() != ORT_OP_ATTR_INT) {
    return std::nullopt;
  }
  int64_t val = 0;
  Ort::ThrowOnError(attr.GetValue(val));
  return val;
}

// Mirrors the FE's b_is_reordered (src/frontends/onnx/frontend/src/op/com.microsoft/matmulnbits.cpp).
// Scale/zero-point promotion is gated on this: oneDNN wants them group-major ([num_group][N]), but
// the standard ONNX layout is [N][num_group], forcing a reorder every iteration if promoted. This is
// an ONNX-attribute-only policy decision - deliberately independent of how the frontend actually
// decomposes the model, since the Constant->Parameter swap below always takes its shape from the
// real converted node, not from this inference.
static bool IsReorderedBLayout(Ort::ConstNode node, const std::vector<Ort::ConstValueInfo>& inputs) {
  const auto k = GetInt64Attr(node, "K");
  const auto n = GetInt64Attr(node, "N");
  const auto block_size = GetInt64Attr(node, "block_size");
  if (!k || !n || !block_size || *k <= 0 || *n <= 0 || *block_size <= 0) {
    return false;
  }

  constexpr size_t kBInput = 1;
  if (inputs.size() <= kBInput || inputs[kBInput] == nullptr) {
    return false;
  }
  const auto b_shape = inputs[kBInput].TypeInfo().GetTensorTypeAndShapeInfo().GetShape();
  const int64_t n_blocks_per_col = (*k + *block_size - 1) / *block_size;
  return b_shape.size() == 3 && b_shape[0] == n_blocks_per_col && b_shape[1] == *n && n_blocks_per_col != *n;
}

static std::unordered_map<std::string, bool> FindMatMulNBitsQuantizationInputs(Ort::ConstGraph graph) {
  constexpr size_t kScalesInput = 2;
  constexpr size_t kZeroPointsInput = 3;
  std::unordered_map<std::string, bool> inputs_to_promote;
  const auto nodes = graph.GetNodes();
  for (const auto& node : nodes) {
    if (!IsMatMulNBits(node)) continue;
    const auto inputs = node.GetInputs();
    if (!IsReorderedBLayout(node, inputs)) continue;
    for (size_t i = kScalesInput; i < std::min(inputs.size(), kZeroPointsInput + 1); ++i) {
      if (inputs[i] != nullptr && inputs[i].IsConstantInitializer()) {
        inputs_to_promote.try_emplace(inputs[i].GetName(), true);
      }
    }
  }
  if (inputs_to_promote.empty()) {
    return inputs_to_promote;
  }

  // Replacement affects every consumer. Keep an initializer constant if any consumer uses it outside
  // the MatMulNBits scale/zero-point positions, including a standard-layout MatMulNBits node.
  for (const auto& node : nodes) {
    const auto inputs = node.GetInputs();
    const bool is_reordered_matmulnbits = IsMatMulNBits(node) && IsReorderedBLayout(node, inputs);
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (inputs[i] == nullptr) continue;
      const auto it = inputs_to_promote.find(inputs[i].GetName());
      if (it != inputs_to_promote.end() && it->second &&
          !((i == kScalesInput || i == kZeroPointsInput) && is_reordered_matmulnbits)) {
        it->second = false;
      }
    }
    // Subgraphs can capture outer-scope initializers; conservatively retain constants
    // when the consumer's role is not visible in this graph.
    for (const auto& input : node.GetImplicitInputs()) {
      if (input == nullptr) continue;
      if (const auto it = inputs_to_promote.find(input.GetName()); it != inputs_to_promote.end()) {
        it->second = false;
      }
    }
  }
  for (const auto& output : graph.GetOutputs()) {
    if (output == nullptr) continue;
    if (const auto it = inputs_to_promote.find(output.GetName()); it != inputs_to_promote.end()) {
      it->second = false;
    }
  }
  return inputs_to_promote;
}

static std::unordered_set<std::shared_ptr<ov::op::v0::Constant>> FindDequantScaleZPConstants(std::shared_ptr<ov::Model>& model) {
  // Match a dequantize subgraph and capture the scale/zero-point source Constants directly. The
  // scale and zero-point reach the Multiply/Subtract through optional Convert/Reshape (and, for the
  // unaligned MatMulNBits zero-point, a Slice) inserted by the frontend; modelling those as optional
  // pattern nodes binds the backing Constant without a manual graph walk.
  using namespace ov::pass::pattern;

  // Zero point: Constant -> Convert -> (optional Slice) -> (optional Reshape) -> Subtract.
  auto zero_point = wrap_type<ov::op::v0::Constant>();
  auto zp_convert = wrap_type<ov::op::v0::Convert>({zero_point});
  auto zp_slice = optional<ov::op::v8::Slice>({zp_convert, any_input(), any_input(), any_input(), any_input()});
  auto zp_reshape = optional<ov::op::v1::Reshape>({zp_slice, any_input()});
  auto subtract = wrap_type<ov::op::v1::Subtract>({any_input(), zp_reshape});

  // Scale: Constant -> (optional Convert) -> (optional Reshape) -> Multiply.
  // NOTE: only a single Convert is modelled. A future op emitting two Converts here (e.g. mixed
  // scale/zp float widths) would miss the scale Constant; add another optional Convert if that arises.
  auto scale = wrap_type<ov::op::v0::Constant>();
  auto scale_convert = optional<ov::op::v0::Convert>({scale});
  auto scale_reshape = optional<ov::op::v1::Reshape>({scale_convert, any_input()});
  auto multiply = wrap_type<ov::op::v1::Multiply>({subtract, scale_reshape});

  auto matcher = std::make_shared<ov::pass::pattern::Matcher>(multiply, "dequantize_pattern");

  std::unordered_set<std::shared_ptr<ov::op::v0::Constant>> dequant_scale_zp_consts;
  for (auto&& node : model->get_ordered_ops()) {
    // Only need to run the pattern on Multiply nodes
    if (!std::dynamic_pointer_cast<ov::op::v1::Multiply>(node)) continue;
    if (!matcher->match(node->output(0))) continue;

    auto& pattern_map = matcher->get_pattern_value_map();

    // The pattern binds scale/zero_point to their source Constants, so exclude them directly.
    if (auto it = pattern_map.find(scale); it != pattern_map.end()) {
      dequant_scale_zp_consts.emplace(ov::as_type_ptr<ov::op::v0::Constant>(it->second.get_node_shared_ptr()));
    }
    if (auto it = pattern_map.find(zero_point); it != pattern_map.end()) {
      dequant_scale_zp_consts.emplace(ov::as_type_ptr<ov::op::v0::Constant>(it->second.get_node_shared_ptr()));
    }
  }
  return dequant_scale_zp_consts;
}

std::shared_ptr<ov::Model> ConvertConstantsToInputs(std::shared_ptr<ov::Model> model, SharedContext& shared_context,
                                                    Ort::ConstGraph graph) {
  // The frontend decomposes MatMulNBits, so identify its quantization inputs in ONNX,
  // not by the generic dequantization pattern shared with other operators.
  std::unordered_map<std::string, bool> matmulnbits_inputs;
  if (graph != nullptr) {
    matmulnbits_inputs = FindMatMulNBitsQuantizationInputs(graph);
  }
  auto dequant_scale_zp_consts = FindDequantScaleZPConstants(model);

  // Convert each constant to a parameter that are NOT dequantization parameters
  std::vector<std::shared_ptr<ov::op::v0::Parameter>> new_parameters;
  for (auto&& node : model->get_ordered_ops()) {
    auto constant = std::dynamic_pointer_cast<ov::op::v0::Constant>(node);
    // Sharing groups identify weights by name, regardless of this model's storage mode.
    if (!constant || !shared_context.IsSharedWeight(constant->get_friendly_name())) continue;
    const auto quant_input = matmulnbits_inputs.find(constant->get_friendly_name());
    if (quant_input != matmulnbits_inputs.end()) {
      if (!quant_input->second) continue;
    } else if (dequant_scale_zp_consts.contains(constant)) {
      continue;
    }

    // Create parameter with same shape and type as constant
    auto parameter = std::make_shared<ov::op::v0::Parameter>(
        constant->get_element_type(),
        constant->get_shape());
    parameter->set_friendly_name(constant->get_friendly_name());

    // Replace all uses of constant with the new parameter
    constant->output(0).replace(parameter->output(0));

    new_parameters.push_back(std::move(parameter));
  }

  // Get existing parameters and add new ones
  auto original_params = model->get_parameters();
  original_params.insert(original_params.end(), new_parameters.begin(), new_parameters.end());

  // Create new model with additional parameters
  auto new_model = std::make_shared<ov::Model>(
      model->get_results(),
      original_params,
      model->get_friendly_name() + "_weights_as_inputs");

  return new_model;
}

OrtStatus* weights_as_inputs::TransformSharedWeightsToInputs(std::shared_ptr<ov::Model>& model, SharedContext& shared_context,
                                                             Ort::ConstGraph graph) {
  try {
    model = ConvertConstantsToInputs(model, shared_context, graph);
    return nullptr;  // Success
  } catch (const std::exception& e) {
    return Ort::Status(OVEP_ERROR_STR("Failed to transform model weights: ", e.what()).c_str(),
                       ORT_RUNTIME_EXCEPTION);
  } catch (...) {
    return Ort::Status(OVEP_ERROR_STR("Failed to transform model weights: unknown error").c_str(), ORT_RUNTIME_EXCEPTION);
  }
}

}  // namespace openvino_ep_plugin
}  // namespace onnxruntime
