// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#ifdef _WIN32

#include "ortAbiTestFixture.h"
#include "memory.h"

///////////////////////////////////////////////////////////////////////
using namespace ovep_tests;
using namespace ovep_tests::onnxruntime_abi;

///////////////////////////////////////////////////////////////////////
struct ep_ctx_scenarios : public ortAbiSingleDeviceTestFixture {
  void SetUp() override {
    EmptyWorkingSet(GetCurrentProcess());
    ortAbiTestFixture::SetUp();
  }

  void RunTest(bool share_ep_contexts) {
    const auto& ov_device_name = GetParam();
    const auto& model_info = model_library_t::GetModel("gemm_external");

    fs::create_directories(temp_dir_);
    fs::path ep_context = temp_dir_ / "ep_context.onnx";

    auto find_bin_file = [](const fs::path& model_path) {
      // iterate through files in directory to find file that ends with .bin
      for (const auto& entry : fs::directory_iterator(model_path.parent_path())) {
        if (entry.path().extension() == ".bin" &&
            path_to_utf8(entry.path().stem()).contains(path_to_utf8(model_path.stem()))) {
          return entry.path();
        }
      }
      return fs::path{};
    };

    // generate ep context
    {
      session_options_wrapper_t options{device_wrapper_t(ov_device_name)};
      // Isolate file-mapping commit from ORT's per-session worker pools.
      options.SetIntraOpNumThreads(1);
      options.AddConfigEntry(kOrtSessionOptionEpContextEnable, "1");
      options.AddConfigEntry(kOrtSessionOptionEpContextEmbedMode, "0");
      options.AddConfigEntry(kOrtSessionOptionEpContextFilePath, path_to_utf8(ep_context).c_str());
      if (share_ep_contexts) {
        options.AddConfigEntry(kOrtSessionOptionShareEpContexts, "1");
      }

      auto session = model_info.create_session(std::move(options));
      fs::copy_file(
          model_info.external_data_path_,
          temp_dir_ / model_info.external_data_path_.filename(),
          fs::copy_options::overwrite_existing);
    }

    ASSERT_TRUE(fs::exists(ep_context));
    const auto input_data = model_info.load_input_data();
    const auto expected_output = model_info.load_expected_output_data();
    io_byte_data_t output_data;
    for (const auto& [name, expected] : expected_output) {
      output_data.try_emplace(name, std::vector<std::byte>(expected.size()));
    }

    auto cached_model_info = model_info;
    cached_model_info.model_path_ = ep_context;
    session_options_wrapper_t options{device_wrapper_t(ov_device_name)};
    options.SetIntraOpNumThreads(1);
    if (share_ep_contexts) {
      options.AddConfigEntry(kOrtSessionOptionShareEpContexts, "1");
    }

    cpu_mem_counter_t mem_counter;
    mem_counter.start();

    auto session = cached_model_info.create_session(std::move(options));
    session->run(input_data, output_data);

    auto load_mem_usage = mem_counter.delta_from_start();
    OVEP_TESTS_LOG_INFO << "Delta " << load_mem_usage;
    model_info.validate_outputs(output_data, expected_output);

    const bool verify_virtual_memory = ov_device_name == "NPU";
    if (share_ep_contexts) {
      auto weights_size = memory_utils::byte_to_mb(fs::file_size(model_info.external_data_path_));

      // for GPU the weight file is unmapped, so the resident mem share will be lower...
      if (!is_gpu_device_target(ov_device_name)) {
        EXPECT_GE(load_mem_usage.resident_shared_memory_, weights_size);
      }
      if (verify_virtual_memory) {
        EXPECT_LT(load_mem_usage.virtual_memory_, weights_size);
      }
    } else {
      const auto bin_path = find_bin_file(ep_context);
      ASSERT_FALSE(bin_path.empty());
      auto bin_size = memory_utils::byte_to_mb(fs::file_size(bin_path));
      EXPECT_GE(load_mem_usage.resident_shared_memory_, bin_size);
      if (verify_virtual_memory) {
        EXPECT_LT(load_mem_usage.virtual_memory_, bin_size);
      }
    }
  }
};

///////////////////////////////////////////////////////////////////////////
TEST_P(ep_ctx_scenarios, native_blob_mapped) {
  RunTest(false);
}

///////////////////////////////////////////////////////////////////////////
TEST_P(ep_ctx_scenarios, shared_weights_mapped) {
  RunTest(true);
}

///////////////////////////////////////////////////////////////////////////
INSTANTIATE_TEST_SUITE_P(
    ort_abi_file_mapping,
    ep_ctx_scenarios,
    ortAbiSingleDeviceTestFixture::all_devices(),
    [](const auto& info) { return info.param; });

#endif  // _WIN32
