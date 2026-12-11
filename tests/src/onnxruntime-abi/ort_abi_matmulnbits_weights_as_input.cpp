// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

// Build MatMulNBits graphs at runtime to check selective promotion of external scales/zero points.
// Validate inference against ORT CPU and inspect dumped OV IR without an OpenVINO test dependency.
// The reordered-layout and mixed-layout cases load prebuilt matmulnbits_reordered/matmulnbits_mixed
// fixtures instead: ORT's CPU kernel rejects that B layout, so no session can produce it at runtime.

#include "ortAbiTestFixture.h"
#include "ov_test_version.h"
#include "path_utils.h"

#include <limits>

using namespace ovep_tests;
using namespace ovep_tests::onnxruntime_abi;

using device_t = ortAbiTestFixture::device_wrapper_t;
using session_options_t = ortAbiTestFixture::session_options_wrapper_t;

namespace {

// Count <layer type="Parameter"> entries in a dumped OV IR .xml. A "dumb" textual scan keeps the
// test free of any OpenVINO dependency.
size_t count_ir_parameters(const fs::path& xml_path) {
  std::ifstream file(xml_path);
  if (!file) {
    throw std::runtime_error("Cannot open IR dump: " + path_to_utf8(xml_path));
  }
  std::string line;
  size_t count = 0;
  while (std::getline(file, line)) {
    if (line.find("type=\"Parameter\"") != std::string::npos) {
      ++count;
    }
  }
  return count;
}

bool has_ir_parameter(const fs::path& xml_path, const std::string& name) {
  std::ifstream file(xml_path);
  if (!file) {
    throw std::runtime_error("Cannot open IR dump: " + path_to_utf8(xml_path));
  }
  std::string line;
  while (std::getline(file, line)) {
    if (line.find("type=\"Parameter\"") != std::string::npos &&
        line.find("name=\"" + name + "\"") != std::string::npos) {
      return true;
    }
  }
  return false;
}

// Find the post-weights-as-input IR dump emitted by the dump_subgraphs provider option.
fs::path find_shared_weights_dump(const fs::path& dir,
                                  std::string_view suffix = "_after_transformation_shared_weights.xml") {
  for (const auto& entry : fs::directory_iterator(dir)) {
    const auto name = path_to_utf8(entry.path().filename());
    if (name.ends_with(suffix)) {
      return entry.path();
    }
  }
  return {};
}

}  // namespace

///////////////////////////////////////////////////////////////////////
struct ort_abi_matmulnbits_weights_as_input : public ortAbiSingleDeviceTestFixture {
  int64_t k_ = 512;
  std::vector<float> expected_;

  std::vector<float> run(Ort::Session& session) const {
    std::vector<float> data(static_cast<size_t>(k_));
    for (size_t i = 0; i < data.size(); ++i) {
      data[i] = static_cast<float>(i % 7) / 7.0f;
    }
    const std::array<int64_t, 2> shape{1, k_};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto input = Ort::Value::CreateTensor<float>(memory, data.data(), data.size(), shape.data(), shape.size());
    const char* input_name = "input";
    const char* output_name = "output";
    auto outputs = session.Run(Ort::RunOptions{nullptr}, &input_name, &input, 1, &output_name, 1);
    const auto count = outputs.at(0).GetTensorTypeAndShapeInfo().GetElementCount();
    const auto* values = outputs.at(0).GetTensorData<float>();
    return {values, values + count};
  }

  void run_and_validate(Ort::Session& session) const {
    const auto actual = run(session);
    ASSERT_EQ(actual.size(), expected_.size());
    EXPECT_GT(data_utils::cosine_similarity(actual, expected_), 0.99);
  }

  Ort::Session create_session(const session_options_t& options, int64_t k = 512) {
    k_ = k;
    constexpr int64_t n = 16;
    constexpr int64_t block_size = 64;
    const int64_t blocks = (k + block_size - 1) / block_size;
    Ort::Graph graph;
    auto value_info = [](const char* name, const std::vector<int64_t>& shape) {
      Ort::TensorTypeAndShapeInfo info(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, shape);
      auto type = Ort::TypeInfo::CreateTensorInfo(info.GetConst());
      return Ort::ValueInfo(name, type.GetConst());
    };
    std::vector<Ort::ValueInfo> inputs;
    inputs.push_back(value_info("input", {1, k}));
    graph.SetInputs(inputs);
    std::vector<Ort::ValueInfo> outputs;
    outputs.push_back(value_info("output", {1, n}));
    graph.SetOutputs(outputs);

    Ort::AllocatorWithDefaultOptions allocator;
    auto add_initializer = [&](const char* name, const std::vector<int64_t>& shape,
                               ONNXTensorElementDataType type) {
      auto tensor = Ort::Value::CreateTensor(allocator, shape.data(), shape.size(), type);
      const auto count = tensor.GetTensorTypeAndShapeInfo().GetElementCount();
      if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        auto* values = tensor.GetTensorMutableData<float>();
        for (size_t i = 0; i < count; ++i) {
          values[i] = static_cast<float>(1 + i % 8) / 128.0f;
        }
      } else {
        auto* values = tensor.GetTensorMutableData<uint8_t>();
        for (size_t i = 0; i < count; ++i) {
          values[i] = static_cast<uint8_t>((i * 13 + 37) % 256);
        }
      }
      graph.AddInitializer(name, tensor, false);
    };
    add_initializer("weight_matmulnbits_B", {n, blocks, block_size / 2}, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
    add_initializer("weight_matmulnbits_scales", {n * blocks}, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
    add_initializer("weight_matmulnbits_zero_points", {n, (blocks + 1) / 2}, ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);

    const int64_t bits = 4;
    std::vector<Ort::OpAttr> attributes;
    attributes.emplace_back("K", &k, 1, ORT_OP_ATTR_INT);
    attributes.emplace_back("N", &n, 1, ORT_OP_ATTR_INT);
    attributes.emplace_back("bits", &bits, 1, ORT_OP_ATTR_INT);
    attributes.emplace_back("block_size", &block_size, 1, ORT_OP_ATTR_INT);
    Ort::Node node("MatMulNBits", "com.microsoft", "matmulnbits",
                   {"input", "weight_matmulnbits_B", "weight_matmulnbits_scales", "weight_matmulnbits_zero_points"},
                   {"output"}, attributes);
    graph.AddNode(node);
    std::vector<Ort::Model::DomainOpsetPair> opsets{{"", 21}, {"com.microsoft", 1}};
    Ort::Model model(opsets);
    model.AddGraph(graph);

    // Seed shared storage using file-backed initializers, not Model Editor's external-memory tensors.
    // Serialize the runtime-built graph only into the fixture's temporary directory.
    const auto model_path = temp_dir_ / "matmulnbits.onnx";
    Ort::SessionOptions reference_options;
    reference_options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
    reference_options.SetOptimizedModelFilePath(model_path.c_str());
    reference_options.AddConfigEntry(kOrtSessionOptionsOptimizedModelExternalInitializersFileName, "weights.data");
    reference_options.AddConfigEntry(kOrtSessionOptionsOptimizedModelExternalInitializersMinSizeInBytes, "0");
    Ort::Session reference(env_, model, reference_options);
    expected_ = run(reference);
    return Ort::Session(env_, model_path.c_str(), options);
  }

  void validate_generic_ovir_sharing() {
    k_ = 16;
    auto make_value = [](const char* name) {
      Ort::TensorTypeAndShapeInfo info(ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, {1, 16});
      auto type = Ort::TypeInfo::CreateTensorInfo(info.GetConst());
      return Ort::ValueInfo(name, type.GetConst());
    };
    Ort::Graph graph;
    std::vector<Ort::ValueInfo> inputs;
    inputs.push_back(make_value("input"));
    graph.SetInputs(inputs);
    std::vector<Ort::ValueInfo> outputs;
    outputs.push_back(make_value("output"));
    graph.SetOutputs(outputs);
    Ort::AllocatorWithDefaultOptions allocator;
    const std::array<int64_t, 2> shape{1, 16};
    auto weight = Ort::Value::CreateTensor<float>(allocator, shape.data(), shape.size());
    for (size_t i = 0; i < 16; ++i) {
      weight.GetTensorMutableData<float>()[i] = static_cast<float>(i + 1);
    }
    graph.AddInitializer("generic_weight", weight, false);
    std::vector<Ort::OpAttr> mul_attributes;
    Ort::Node mul("Mul", "", "generic_mul", {"input", "generic_weight"}, {"output"}, mul_attributes);
    graph.AddNode(mul);
    Ort::Model model({{"", 21}});
    model.AddGraph(graph);
    const auto source_path = temp_dir_ / "generic_source.onnx";
    Ort::SessionOptions reference_options;
    reference_options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
    reference_options.SetOptimizedModelFilePath(source_path.c_str());
    reference_options.AddConfigEntry(kOrtSessionOptionsOptimizedModelExternalInitializersFileName, "generic_weights.data");
    reference_options.AddConfigEntry(kOrtSessionOptionsOptimizedModelExternalInitializersMinSizeInBytes, "0");
    Ort::Session reference(env_, model, reference_options);
    expected_ = run(reference);

    const auto seed_dump_dir = temp_dir_ / "seed_dump";
    session_options_t seed_options{
        GetParam(),
        {{kOrtSessionOptionShareEpContexts, "1"},
         {kOrtSessionOptionEpContextEnable, "1"},
         {kOrtSessionOptionEpContextFilePath, path_to_utf8(temp_dir_ / "seed_ctx.onnx")}},
        {{"dump_subgraphs", path_to_utf8(seed_dump_dir)}}};
    Ort::Session seed(env_, source_path.c_str(), seed_options);
    run_and_validate(seed);
    const auto seed_dump = find_shared_weights_dump(seed_dump_dir);
    ASSERT_FALSE(seed_dump.empty());
    ASSERT_TRUE(has_ir_parameter(seed_dump, "generic_weight"));
    const auto original_ir = find_shared_weights_dump(seed_dump_dir, "_after_transformation_input_model.xml");
    ASSERT_FALSE(original_ir.empty());
    ASSERT_EQ(count_ir_parameters(original_ir), 1u);

    Ort::Graph wrapper;
    inputs.clear();
    inputs.push_back(make_value("input"));
    wrapper.SetInputs(inputs);
    outputs.clear();
    outputs.push_back(make_value("output"));
    wrapper.SetOutputs(outputs);
    const int64_t zero = 0;
    const int64_t one = 1;
    // Model Editor sessions have no model directory, so an absolute path is required here.
    const auto ir_location = path_to_utf8(original_ir);
    const std::string source = "OpenVINOExecutionProvider";
    std::vector<Ort::OpAttr> attributes;
    attributes.emplace_back("embed_mode", &zero, 1, ORT_OP_ATTR_INT);
    attributes.emplace_back("main_context", &one, 1, ORT_OP_ATTR_INT);
    ASSERT_LE(ir_location.size(), static_cast<size_t>(std::numeric_limits<int>::max()));
    ASSERT_LE(source.size(), static_cast<size_t>(std::numeric_limits<int>::max()));
    attributes.emplace_back("ep_cache_context", ir_location.data(), static_cast<int>(ir_location.size()),
                            ORT_OP_ATTR_STRING);
    attributes.emplace_back("source", source.data(), static_cast<int>(source.size()), ORT_OP_ATTR_STRING);
    Ort::Node epctx("EPContext", "com.microsoft", "generic_ovir", {"input"}, {"output"}, attributes);
    wrapper.AddNode(epctx);
    Ort::Model wrapper_model({{"", 21}, {"com.microsoft", 1}});
    wrapper_model.AddGraph(wrapper);

    const auto standalone_dump_dir = temp_dir_ / "standalone_dump";
    session_options_t standalone_options{
        GetParam(), {{kOrtSessionOptionShareEpContexts, "1"}}, {{"dump_subgraphs", path_to_utf8(standalone_dump_dir)}}};
    Ort::Session standalone(env_, wrapper_model, standalone_options);
    run_and_validate(standalone);
    const auto standalone_dump = find_shared_weights_dump(standalone_dump_dir);
    ASSERT_FALSE(standalone_dump.empty());
    EXPECT_EQ(count_ir_parameters(standalone_dump), 1u);
    EXPECT_FALSE(has_ir_parameter(standalone_dump, "generic_weight"));

    const auto load_dump_dir = temp_dir_ / "load_dump";
    session_options_t load_options{
        GetParam(),
        {{kOrtSessionOptionShareEpContexts, "1"},
         {kOrtSessionOptionEpContextEnable, "1"},
         {kOrtSessionOptionStopShareEpContexts, "1"},
         {kOrtSessionOptionEpContextFilePath, path_to_utf8(temp_dir_ / "loaded_ctx.onnx")}},
        {{"dump_subgraphs", path_to_utf8(load_dump_dir)}}};
    Ort::Session loaded(env_, wrapper_model, load_options);
    run_and_validate(loaded);
    const auto loaded_dump = find_shared_weights_dump(load_dump_dir);
    ASSERT_FALSE(loaded_dump.empty());
    EXPECT_EQ(count_ir_parameters(loaded_dump), 2u);
    EXPECT_TRUE(has_ir_parameter(loaded_dump, "generic_weight"));
  }
};

///////////////////////////////////////////////////////////////////////////
// Run with weight sharing enabled and validate the outputs are unchanged, with the expected number of
// promoted parameters pinned.
TEST_P(ort_abi_matmulnbits_weights_as_input, run_with_weight_sharing) {
  const auto dump_dir = temp_dir_ / "wai_dump";
  session_options_t session_options{
      GetParam(), {{kOrtSessionOptionShareEpContexts, "1"}}, {{"dump_subgraphs", path_to_utf8(dump_dir)}}};
  auto session = create_session(session_options);
  run_and_validate(session);

  const auto dump = find_shared_weights_dump(dump_dir);
  ASSERT_FALSE(dump.empty());
  EXPECT_EQ(count_ir_parameters(dump), 2u);
}

TEST_P(ort_abi_matmulnbits_weights_as_input, sharing_disabled_keeps_constants) {
  const auto dump_dir = temp_dir_ / "wai_dump";
  session_options_t options{GetParam(), {{kOrtSessionOptionShareEpContexts, "0"}}, {{"dump_subgraphs", path_to_utf8(dump_dir)}}};
  auto session = create_session(options);
  run_and_validate(session);
  const auto dump = find_shared_weights_dump(dump_dir, "_after_transformation_input_model.xml");
  ASSERT_FALSE(dump.empty());
  EXPECT_EQ(count_ir_parameters(dump), 1u);
  EXPECT_TRUE(find_shared_weights_dump(dump_dir).empty());
}

///////////////////////////////////////////////////////////////////////////
// Unaligned n_blocks_per_col introduces a Slice on the zero-point path. B is the documented
// [N][n_blocks_per_col][blob_size] (standard) layout, so scales/zero-points stay constants; only B
// is promoted.
TEST_P(ort_abi_matmulnbits_weights_as_input, run_with_weight_sharing_unaligned_zp) {
  const auto dump_dir = temp_dir_ / "wai_dump";
  session_options_t session_options{GetParam(), {{kOrtSessionOptionShareEpContexts, "1"}}, {{"dump_subgraphs", path_to_utf8(dump_dir)}}};
  auto session = create_session(session_options, 544);
  run_and_validate(session);
  const auto dump = find_shared_weights_dump(dump_dir);
  ASSERT_FALSE(dump.empty());
  EXPECT_EQ(count_ir_parameters(dump), 2u);
  EXPECT_TRUE(has_ir_parameter(dump, "weight_matmulnbits_B"));
  EXPECT_FALSE(has_ir_parameter(dump, "weight_matmulnbits_scales"));
  EXPECT_FALSE(has_ir_parameter(dump, "weight_matmulnbits_zero_points"));
}

///////////////////////////////////////////////////////////////////////////
// Dump the post-transformation IR and assert the weight-as-input transform actually ran: the single
// activation input gains B. For the standard (non-reordered) B layout used here, scales and
// zero-points must stay constants; only the reordered B layout gets scale/zero-point promotion.
TEST_P(ort_abi_matmulnbits_weights_as_input, weight_promoted_to_input) {
  const auto dump_dir = temp_dir_ / "wai_dump";

  session_options_t session_options{
      GetParam(),
      {{kOrtSessionOptionShareEpContexts, "1"}},
      {{"dump_subgraphs", path_to_utf8(dump_dir)}}};
  auto session = create_session(session_options);
  run_and_validate(session);

  const auto dump = find_shared_weights_dump(dump_dir);
  ASSERT_FALSE(dump.empty()) << "No post-transformation IR dump found in " << dump_dir;

  EXPECT_EQ(count_ir_parameters(dump), 2u) << "Expected only B promoted (standard layout) in " << dump;
  EXPECT_TRUE(has_ir_parameter(dump, "weight_matmulnbits_B"));
  EXPECT_FALSE(has_ir_parameter(dump, "weight_matmulnbits_scales"));
  EXPECT_FALSE(has_ir_parameter(dump, "weight_matmulnbits_zero_points"));
}

TEST_P(ort_abi_matmulnbits_weights_as_input, ep_context_round_trip) {
  const auto context_path = temp_dir_ / "matmulnbits_ctx.onnx";
  const auto dump_dir = temp_dir_ / "wai_dump";
  {
    session_options_t options{GetParam(),
                              {{kOrtSessionOptionShareEpContexts, "1"},
                               {kOrtSessionOptionStopShareEpContexts, "1"},
                               {kOrtSessionOptionEpContextEnable, "1"},
                               {kOrtSessionOptionEpContextFilePath, path_to_utf8(context_path)}},
                              {{"dump_subgraphs", path_to_utf8(dump_dir)}}};
    auto session = create_session(options);
    run_and_validate(session);
  }
  ASSERT_TRUE(fs::exists(context_path));

  // Compiling session ran the transform; assert the promotion count before the plain reload below.
  const auto dump = find_shared_weights_dump(dump_dir);
  ASSERT_FALSE(dump.empty());
  EXPECT_EQ(count_ir_parameters(dump), 2u);

  session_options_t options{GetParam(), {{kOrtSessionOptionShareEpContexts, "1"}}};
  Ort::Session session(env_, context_path.c_str(), options);
  run_and_validate(session);
}

TEST_P(ort_abi_matmulnbits_weights_as_input, generic_ovir_preserves_weight_sharing) {
  validate_generic_ovir_sharing();
}

///////////////////////////////////////////////////////////////////////////
// Reordered B layout promotes scale and zero-point too. Fixture is pre-built offline - neither CPU
// nor OpenVINO can serialize a reordered-layout model through an ORT session, unlike the runtime-built
// models above.
TEST_P(ort_abi_matmulnbits_weights_as_input, reordered_layout_promotes_scale_and_zero_point) {
  const auto dump_dir = temp_dir_ / "wai_dump";
  session_options_t session_options{
      GetParam(), {{kOrtSessionOptionShareEpContexts, "1"}}, {{"dump_subgraphs", path_to_utf8(dump_dir)}}};
  auto session = model_library_t::GetModel("matmulnbits_reordered").create_session(std::move(session_options));
  session->run_and_validate();

  const auto dump = find_shared_weights_dump(dump_dir);
  ASSERT_FALSE(dump.empty()) << "No post-transformation IR dump found in " << dump_dir;
  EXPECT_EQ(count_ir_parameters(dump), 4u) << "Expected B, scales and zero-point promoted in " << dump;
  EXPECT_TRUE(has_ir_parameter(dump, "reordered_B"));
  EXPECT_TRUE(has_ir_parameter(dump, "reordered_scales"));
  EXPECT_TRUE(has_ir_parameter(dump, "reordered_zero_points"));
}

///////////////////////////////////////////////////////////////////////////
// Synthetic weights (N=16, 9 blocks, bits=2), K=544 < 9*64=576 so the FE's trailing Slice fires,
// zero-points are packed uint8 (bits=2) data. Exercises reordered-layout promotion with an unaligned
// K and packed zero-points.
TEST_P(ort_abi_matmulnbits_weights_as_input, reordered_layout_unaligned_k_packed_zero_point) {
  if (GetParam() == "GPU") {
    // u2 weights promoted to inputs need GPU dynamic u2 FullyConnected support (openvino#37212).
    OVEP_SKIP_IF_OV_BELOW(2026, 5);
  }
  const auto dump_dir = temp_dir_ / "wai_dump";
  session_options_t session_options{
      GetParam(), {{kOrtSessionOptionShareEpContexts, "1"}}, {{"dump_subgraphs", path_to_utf8(dump_dir)}}};
  auto session = model_library_t::GetModel("matmulnbits_reordered_unaligned_k_packed_zp")
                     .create_session(std::move(session_options));
  session->run_and_validate();

  const auto dump = find_shared_weights_dump(dump_dir);
  ASSERT_FALSE(dump.empty()) << "No post-transformation IR dump found in " << dump_dir;
  EXPECT_EQ(count_ir_parameters(dump), 4u) << "Expected B, scales and zero-point promoted in " << dump;
  EXPECT_TRUE(has_ir_parameter(dump, "matmulnbits_reordered_unaligned_k_packed_zp_B"));
  EXPECT_TRUE(has_ir_parameter(dump, "matmulnbits_reordered_unaligned_k_packed_zp_scales"));
  EXPECT_TRUE(has_ir_parameter(dump, "matmulnbits_reordered_unaligned_k_packed_zp_zero_points"));
}

///////////////////////////////////////////////////////////////////////////
// Synthetic weights (N=16, 8 blocks, bits=2), zero_points input omitted entirely (optional per spec).
// Exercises reordered-layout promotion of B and scale with no zero-point input to promote.
TEST_P(ort_abi_matmulnbits_weights_as_input, reordered_layout_no_zero_point) {
  if (GetParam() == "GPU") {
    // u2 weights promoted to inputs need GPU dynamic u2 FullyConnected support (openvino#37212).
    OVEP_SKIP_IF_OV_BELOW(2026, 5);
  }
  const auto dump_dir = temp_dir_ / "wai_dump";
  session_options_t session_options{
      GetParam(), {{kOrtSessionOptionShareEpContexts, "1"}}, {{"dump_subgraphs", path_to_utf8(dump_dir)}}};
  auto session =
      model_library_t::GetModel("matmulnbits_reordered_no_zp").create_session(std::move(session_options));
  session->run_and_validate();

  const auto dump = find_shared_weights_dump(dump_dir);
  ASSERT_FALSE(dump.empty()) << "No post-transformation IR dump found in " << dump_dir;
  EXPECT_EQ(count_ir_parameters(dump), 3u) << "Expected B and scales promoted, no zero-point in " << dump;
  EXPECT_TRUE(has_ir_parameter(dump, "matmulnbits_reordered_no_zp_B"));
  EXPECT_TRUE(has_ir_parameter(dump, "matmulnbits_reordered_no_zp_scales"));
}

///////////////////////////////////////////////////////////////////////////
// N == n_blocks_per_col makes the reordered and standard B shapes identical (ambiguous). The gate
// must stay conservative and not promote scale/zero-point in that case.
TEST_P(ort_abi_matmulnbits_weights_as_input, ambiguous_shape_not_promoted) {
  const auto dump_dir = temp_dir_ / "wai_dump";
  session_options_t session_options{
      GetParam(), {{kOrtSessionOptionShareEpContexts, "1"}}, {{"dump_subgraphs", path_to_utf8(dump_dir)}}};
  // create_session() fixes N=16, block_size=64; K=1024 makes n_blocks_per_col=16=N.
  auto session = create_session(session_options, 1024);
  run_and_validate(session);

  const auto dump = find_shared_weights_dump(dump_dir);
  ASSERT_FALSE(dump.empty());
  EXPECT_EQ(count_ir_parameters(dump), 2u) << "Expected only B promoted (ambiguous shape) in " << dump;
  EXPECT_TRUE(has_ir_parameter(dump, "weight_matmulnbits_B"));
  EXPECT_FALSE(has_ir_parameter(dump, "weight_matmulnbits_scales"));
  EXPECT_FALSE(has_ir_parameter(dump, "weight_matmulnbits_zero_points"));
}

///////////////////////////////////////////////////////////////////////////
// Sharing disabled must keep the reordered-layout node's scale/zero-point constants too, same as the
// standard-layout case.
TEST_P(ort_abi_matmulnbits_weights_as_input, reordered_layout_sharing_disabled) {
  const auto dump_dir = temp_dir_ / "wai_dump";
  session_options_t session_options{GetParam(), {{kOrtSessionOptionShareEpContexts, "0"}}, {{"dump_subgraphs", path_to_utf8(dump_dir)}}};
  auto session = model_library_t::GetModel("matmulnbits_reordered").create_session(std::move(session_options));
  session->run_and_validate();

  const auto dump = find_shared_weights_dump(dump_dir, "_after_transformation_input_model.xml");
  ASSERT_FALSE(dump.empty());
  EXPECT_EQ(count_ir_parameters(dump), 1u);
  EXPECT_TRUE(find_shared_weights_dump(dump_dir).empty());
}

///////////////////////////////////////////////////////////////////////////
// Compile the reordered-layout fixture with EP context and sharing enabled, confirm the dump
// promotes all 4 parameters (activation + B/scale/zero-point), then reload the context with sharing
// and confirm the output still matches the golden output.
TEST_P(ort_abi_matmulnbits_weights_as_input, reordered_layout_ep_context_round_trip) {
  const auto& model_info = model_library_t::GetModel("matmulnbits_reordered");
  // EP-context weight sharing resolves external data relative to the EP-context artifact's own
  // directory (the model is expected to ship alongside its weights), not the fixture's testdata/
  // location - co-locate a copy here, same as ep_context_round_trip's runtime-built model above.
  const auto local_model_path = temp_dir_ / "matmulnbits_reordered.onnx";
  fs::copy_file(model_info.model_path_, local_model_path, fs::copy_options::overwrite_existing);
  fs::copy_file(model_info.external_data_path_, temp_dir_ / model_info.external_data_path_.filename(),
                fs::copy_options::overwrite_existing);

  const auto context_path = temp_dir_ / "matmulnbits_reordered_ctx.onnx";
  const auto dump_dir = temp_dir_ / "wai_dump";

  const auto input_data = model_info.load_input_data<float>();
  const auto& input = input_data.at("input");
  const std::array<int64_t, 2> input_shape{1, static_cast<int64_t>(input.size())};
  auto run_and_validate_against_golden = [&](Ort::Session& session) {
    auto memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
    auto input_tensor = Ort::Value::CreateTensor<float>(memory, const_cast<float*>(input.data()), input.size(),
                                                        input_shape.data(), input_shape.size());
    const char* input_name = "input";
    const char* output_name = "output";
    auto outputs = session.Run(Ort::RunOptions{nullptr}, &input_name, &input_tensor, 1, &output_name, 1);
    const auto count = outputs.at(0).GetTensorTypeAndShapeInfo().GetElementCount();
    const auto* values = reinterpret_cast<const std::byte*>(outputs.at(0).GetTensorData<float>());
    io_byte_data_t actual_outputs;
    actual_outputs["output"] = std::vector<std::byte>(values, values + count * sizeof(float));
    model_info.validate_outputs(actual_outputs);
  };

  {
    session_options_t options{GetParam(),
                              {{kOrtSessionOptionShareEpContexts, "1"},
                               {kOrtSessionOptionStopShareEpContexts, "1"},
                               {kOrtSessionOptionEpContextEnable, "1"},
                               {kOrtSessionOptionEpContextFilePath, path_to_utf8(context_path)}},
                              {{"dump_subgraphs", path_to_utf8(dump_dir)}}};
    Ort::Session session(env_, local_model_path.c_str(), options);
    run_and_validate_against_golden(session);

    const auto dump = find_shared_weights_dump(dump_dir);
    ASSERT_FALSE(dump.empty()) << "No post-transformation IR dump found in " << dump_dir;
    EXPECT_EQ(count_ir_parameters(dump), 4u) << "Expected B, scales and zero-point promoted in " << dump;
    EXPECT_TRUE(has_ir_parameter(dump, "reordered_B"));
    EXPECT_TRUE(has_ir_parameter(dump, "reordered_scales"));
    EXPECT_TRUE(has_ir_parameter(dump, "reordered_zero_points"));
  }
  ASSERT_TRUE(fs::exists(context_path));

  session_options_t reload_options{GetParam(), {{kOrtSessionOptionShareEpContexts, "1"}}};
  Ort::Session session(env_, context_path.c_str(), reload_options);
  run_and_validate_against_golden(session);
}

///////////////////////////////////////////////////////////////////////////
// A scale shared by a reordered and standard-layout node must stay constant. Structural check only -
// promotion is decided at session init, no inference needed.
TEST_P(ort_abi_matmulnbits_weights_as_input, shared_scale_with_standard_node_not_promoted) {
  const auto dump_dir = temp_dir_ / "wai_dump";
  session_options_t session_options{
      GetParam(), {{kOrtSessionOptionShareEpContexts, "1"}}, {{"dump_subgraphs", path_to_utf8(dump_dir)}}};
  auto session = model_library_t::GetModel("matmulnbits_mixed").create_session(std::move(session_options));

  const auto dump = find_shared_weights_dump(dump_dir);
  ASSERT_FALSE(dump.empty());
  EXPECT_EQ(count_ir_parameters(dump), 3u) << "Expected input + both B tensors promoted, scale not, in " << dump;
  EXPECT_TRUE(has_ir_parameter(dump, "mixed_B_standard"));
  EXPECT_TRUE(has_ir_parameter(dump, "mixed_B_reordered"));
  EXPECT_FALSE(has_ir_parameter(dump, "mixed_shared_scales"));

  // Also confirm the graph still executes post-promotion, both outputs produced.
  std::vector<float> data(static_cast<size_t>(512));
  for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<float>(i % 7) / 7.0f;
  const std::array<int64_t, 2> shape{1, 512};
  auto memory = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeDefault);
  auto input = Ort::Value::CreateTensor<float>(memory, data.data(), data.size(), shape.data(), shape.size());
  const char* input_name = "input";
  const std::array<const char*, 2> output_names{"output_standard", "output_reordered"};
  auto outputs = session->ort_session().Run(Ort::RunOptions{nullptr}, &input_name, &input, 1, output_names.data(),
                                            output_names.size());
  EXPECT_EQ(outputs.at(0).GetTensorTypeAndShapeInfo().GetElementCount(), 16u);
  EXPECT_EQ(outputs.at(1).GetTensorTypeAndShapeInfo().GetElementCount(), 16u);
}

INSTANTIATE_TEST_SUITE_P(
    ort_abi_matmulnbits_weights_as_input,
    ort_abi_matmulnbits_weights_as_input,
    testing::Values("CPU", "GPU", "NPU"),
    [](const testing::TestParamInfo<ort_abi_matmulnbits_weights_as_input::ParamType>& info) {
      return info.param;
    });
