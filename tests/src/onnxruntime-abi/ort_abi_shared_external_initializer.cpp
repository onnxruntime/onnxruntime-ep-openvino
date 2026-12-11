// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

// This file is Windows-only due to platform-specific GPU memory counter functionality
#ifdef _WIN32

#include "ortAbiTestFixture.h"
#include "memory.h"

///////////////////////////////////////////////////////////////////////
using namespace ovep_tests;
using namespace ovep_tests::onnxruntime_abi;

///////////////////////////////////////////////////////////////////////
using device_t = ortAbiTestFixture::device_wrapper_t;
using session_options_t = ortAbiTestFixture::session_options_wrapper_t;

struct ort_abi_shared_external_initializer_fixture : public ortAbiSingleDeviceTestFixture {
  std::optional<gpu_mem_counter_t> try_get_device_counter(device_t& device) {
    std::optional<gpu_mem_counter_t> counter;
    if (device.name_ == "NPU" || is_gpu_device_target(device.name_)) {
      counter.emplace(device_t::get_device_luid(device.ep_device_.at(0)));
    } else {
      OVEP_TESTS_LOG_INFO << "Skipping device memory usage checks for " << device.name_;
    }
    return counter;
  }

  const auto& get_model_info() { return model_library_t::GetModel("gemm_external"); }

  fs::path get_external_data_file() { return get_model_info().external_data_path_; }
  auto get_external_weights_size() { return fs::file_size(get_external_data_file()); }

  using model_info_t = model_library_t::model_info_t;

  std::vector<model_info_t> create_control_models(const std::vector<model_info_t>& shared_models) {
    // Each control copy needs distinct context and external-weight paths.
    std::vector<model_library_t::model_info_t> control_models;
    control_models.reserve(shared_models.size());
    for (size_t idx = 0; idx < shared_models.size(); ++idx) {
      const auto& shared_model = shared_models[idx];
      const auto control_dir = temp_dir_ / std::format("control_{}", idx);
      fs::create_directories(control_dir);
      fs::copy(shared_model.model_path_.parent_path(), control_dir,
               fs::copy_options::recursive | fs::copy_options::overwrite_existing);
      auto control_model = shared_model;
      control_model.model_path_ = control_dir / shared_model.model_path_.filename();
      control_model.external_data_path_ = control_dir / shared_model.external_data_path_.filename();
      control_models.emplace_back(std::move(control_model));
    }

    return control_models;
  }

  void expect_shared_weight_savings(const std::vector<model_info_t>& shared_models,
                                    const std::vector<model_info_t>& control_models,
                                    double minimum_saving, bool check_cpu_memory = false,
                                    bool check_device_memory = true) {
    ASSERT_EQ(shared_models.size(), control_models.size());
    constexpr size_t warmup_iterations = 1;
    const auto iterations = shared_models.size();
    ASSERT_GT(iterations, warmup_iterations);
    const auto& ov_device_name = GetParam();
    auto device = device_t(ov_device_name);
    // Keep both cohorts alive: teardown or driver buffer reuse between cohorts
    // would contaminate the comparison.
    std::vector<std::unique_ptr<builtin_session_t>> shared_sessions;
    std::vector<std::unique_ptr<builtin_session_t>> control_sessions;
    shared_sessions.reserve(iterations);
    control_sessions.reserve(iterations);
    auto gpu_mem_counter = check_device_memory ? try_get_device_counter(device) : std::nullopt;
    cpu_mem_counter_t cpu_mem_counter;
    gpu_mem_snapshot_t shared_device_growth;
    gpu_mem_snapshot_t control_device_growth;
    double shared_cpu_growth = 0.0;
    double control_cpu_growth = 0.0;

    auto load_session = [&](size_t idx, bool use_shared_model) {
      auto& model = use_shared_model ? shared_models[idx] : control_models[idx];
      auto& sessions = use_shared_model ? shared_sessions : control_sessions;
      auto& device_growth = use_shared_model ? shared_device_growth : control_device_growth;
      auto& cpu_growth = use_shared_model ? shared_cpu_growth : control_cpu_growth;
      const auto cpu_before = cpu_mem_counter.snapshot();
      ASSERT_GT(cpu_before.resident_shared_memory_, 0.0) << "Failed to measure shared CPU working set";
      const auto device_before = gpu_mem_counter ? gpu_mem_counter->snapshot() : gpu_mem_snapshot_t{};
      // Both cohorts enable sharing; distinct control paths isolate their backing.
      session_options_t session_options{ov_device_name, {{kOrtSessionOptionShareEpContexts, "1"}}};
      sessions.emplace_back(model.create_session(std::move(session_options)));
      sessions.back()->run_and_validate();
      const auto cpu_after = cpu_mem_counter.snapshot();
      ASSERT_GT(cpu_after.resident_shared_memory_, 0.0) << "Failed to measure shared CPU working set";
      const auto cpu_delta = cpu_after - cpu_before;
      const auto device_delta = gpu_mem_counter ? gpu_mem_counter->snapshot() - device_before : gpu_mem_snapshot_t{};

      // Exclude the first session in each cohort, including its initial weight and lazy allocations.
      if (idx >= warmup_iterations) {
        cpu_growth += cpu_delta.resident_shared_memory_;
        device_growth.shared_mem_usage_ += device_delta.shared_mem_usage_;
        device_growth.dedicated_mem_usage_ += device_delta.dedicated_mem_usage_;
      }
    };

    for (size_t idx = 0; idx < iterations; ++idx) {
      load_session(idx, true);
      load_session(idx, false);
    }

    // Equal per-session execution overhead cancels even when it exceeds this model's weight size.
    if (gpu_mem_counter) {
      const auto control_total = control_device_growth.total_mem_usage();
      const auto shared_total = shared_device_growth.total_mem_usage();
      EXPECT_GT(control_total - shared_total, minimum_saving)
          << "Control: " << control_device_growth << "Shared: " << shared_device_growth;
    }
    if (!gpu_mem_counter || check_cpu_memory) {
      if (device.is_device("dGPU")) {
        // dGPU releases host mappings after copying weights, including for distinct control paths.
        EXPECT_LT(shared_cpu_growth, minimum_saving)
            << "Shared CPU mapped-memory growth: " << shared_cpu_growth << " MB";
        EXPECT_LT(control_cpu_growth, minimum_saving)
            << "Control CPU mapped-memory growth: " << control_cpu_growth << " MB";
      } else {
        EXPECT_GT(control_cpu_growth - shared_cpu_growth, minimum_saving)
            << "Control CPU shared growth: " << control_cpu_growth << " MB; shared: " << shared_cpu_growth << " MB";
      }
    }
  }
};

struct device_parameterized : public ort_abi_shared_external_initializer_fixture {};

///////////////////////////////////////////////////////////////////////////
TEST_P(device_parameterized, run_without_ep_context) {
  constexpr size_t iterations = 1;

  std::vector<std::unique_ptr<builtin_session_t>> sessions(iterations);
  const auto& ov_device_name = GetParam();

  // Checks removed because memory savings aren't realized in this path.
  // This test effectively just makes sure that we are functional if weight sharing is set.
  // auto gpu_mem_counter = try_get_device_counter( device );
  // if( gpu_mem_counter )
  // {
  //     gpu_mem_counter->start();
  // }

  for (auto& session : sessions) {
    session_options_t session_options{
        ov_device_name, {{kOrtSessionOptionShareEpContexts, "1"}}};

    session = get_model_info().create_session(std::move(session_options));
    session->run_and_validate();
  }

  // if( gpu_mem_counter )
  // {
  //     gpu_mem_counter->stop();
  //     EXPECT_LT(
  //         gpu_mem_counter->gpu_shared_mem_delta_,
  //         BYTE_TO_MB( fs::file_size( "testdata/gemm_external.bin" ) ) * ( iterations / 2 ) );
  // }
}

///////////////////////////////////////////////////////////////////////////
// Measure memory growth for one reused EPContext and equivalent control copies.
TEST_P(device_parameterized, ep_ctx_multi_load) {
  constexpr size_t iterations = 8;
  constexpr size_t warmup_iterations = 1;

  const auto& ov_device_name = GetParam();

  const auto shared_dir = temp_dir_ / "shared";
  const auto& source_model = get_model_info();
  auto shared_model = source_model;
  fs::create_directories(shared_dir);
  shared_model.model_path_ = shared_dir / source_model.model_path_.filename();
  shared_model.external_data_path_ = shared_dir / source_model.external_data_path_.filename();
  fs::copy_file(source_model.model_path_, shared_model.model_path_);
  fs::copy_file(source_model.external_data_path_, shared_model.external_data_path_);

  auto context_filename = source_model.model_path_.stem();
  context_filename += "_ctx.onnx";
  const auto shared_context_path = shared_dir / context_filename;
  session_options_t compile_options{
      ov_device_name,
      {{kOrtSessionOptionEpContextEnable, "1"},
       {kOrtSessionOptionEpContextFilePath, path_to_utf8(shared_context_path)},
       {kOrtSessionOptionShareEpContexts, "1"},
       {kOrtSessionOptionStopShareEpContexts, "1"}}};
  shared_model.create_session(std::move(compile_options));
  ASSERT_TRUE(fs::is_regular_file(shared_context_path));
  shared_model.model_path_ = shared_context_path;

  std::vector<model_info_t> shared_models(iterations, shared_model);
  auto control_models = create_control_models(shared_models);
  const auto expected_saving = memory_utils::byte_to_mb(get_external_weights_size()) * (iterations - warmup_iterations);
  // Allow small differences in allocation overhead and device memory accounting.
  constexpr double minimum_saving_fraction = 0.95;
  const auto minimum_saving = expected_saving * minimum_saving_fraction;
  expect_shared_weight_savings(shared_models, control_models, minimum_saving);
}

// This test validates the weights-as-input conversion pass when weight sharing is enabled.
// Scales and zero-point QDQ constants must not be converted to inputs; otherwise, compilation will fail.
// Accuracy is checked only on CPU; for other devices, the test ensures successful compilation and execution. This is
// because at the time of test writing it was difficult to assert accuracy across devices. NPU is skipped below.
TEST_P(device_parameterized, ep_ctx_load_qdq_external_scale_and_zp) {
  if (GetParam() == "NPU") {
    // vpux-compiler bug: NCE output-channel alignment pads the per-axis quant scale array but not
    // the weights-as-input buffer shape, since this model's 1000 output channels aren't 16-aligned.
    GTEST_SKIP() << "Skipping NPU: known vpux-compiler bug with non-16-aligned per-channel "
                    "quantized weights-as-input (scale count vs weight buffer shape mismatch)";
  }

  const auto& model_info = model_library_t::GetModel("gemm_qdq_scale_zp_external");

  session_options_t session_options{
      GetParam(),
      {{kOrtSessionOptionShareEpContexts, "1"}}};

  auto session = model_info.create_session(std::move(session_options));
  session->run_and_validate();
}

TEST_P(device_parameterized, multi_set_shared_external_weights) {
  constexpr size_t set_size = 8;
  const auto shared_dir = temp_dir_ / "shared";
  fs::create_directories(shared_dir);
  fs::copy_file(get_external_data_file(), shared_dir / get_external_data_file().filename());

  const auto& ov_device_name = GetParam();

  auto get_ep_context_path = [&shared_dir](size_t set_index) -> fs::path {
    return shared_dir / std::format("ep_ctx_{}.onnx", set_index + 1);
  };

  {
    // Generate shared ep context sets
    for (size_t set_index = 0; set_index < set_size; ++set_index) {
      auto ep_context_path = get_ep_context_path(set_index);

      session_options_t session_options{
          device_t(ov_device_name),
          {{kOrtSessionOptionShareEpContexts, "1"},
           {kOrtSessionOptionEpContextEnable, "1"},
           {kOrtSessionOptionStopShareEpContexts, "1"},
           {kOrtSessionOptionEpContextFilePath, path_to_utf8(ep_context_path)}}};

      get_model_info().create_session(std::move(session_options));
      ASSERT_TRUE(fs::exists(ep_context_path));
    }
  }

  std::vector<model_info_t> shared_models(set_size, get_model_info());
  for (size_t set_index = 0; set_index < set_size; ++set_index) {
    shared_models[set_index].model_path_ = get_ep_context_path(set_index);
    shared_models[set_index].external_data_path_ = shared_dir / get_external_data_file().filename();
  }

  auto control_models = create_control_models(shared_models);
  constexpr size_t warmup_iterations = 1;
  const auto minimum_saving =
      memory_utils::byte_to_mb(get_external_weights_size()) * (set_size - warmup_iterations) / 2;
  const auto device = device_t(ov_device_name);
  // dGPU releases host backing, and its device copies belong to each distinct EPContext.
  const bool check_device_memory = !device.is_device("dGPU");
  expect_shared_weight_savings(shared_models, control_models, minimum_saving, true, check_device_memory);
}

INSTANTIATE_TEST_SUITE_P(
    ort_abi_shared_external_initializer,
    device_parameterized,
    ortAbiSingleDeviceTestFixture::all_devices(),
    [](const testing::TestParamInfo<device_parameterized::ParamType>& info) { return info.param; });

#endif  // _WIN32
