// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include "test_availability.h"

using ovep_tests::scoped_environment_var;

///////////////////////////////////////////////////////////////////////
TEST(TestAvailability, gpu_device_targets_match_by_device_type) {
  using ovep_tests::matches_openvino_device_target;

  EXPECT_TRUE(matches_openvino_device_target("GPU", "GPU", "integrated"));
  EXPECT_TRUE(matches_openvino_device_target("GPU", "GPU.0", "discrete"));
  EXPECT_TRUE(matches_openvino_device_target("iGPU", "GPU.0", "integrated"));
  EXPECT_TRUE(matches_openvino_device_target("dGPU", "GPU.1", "discrete"));
  EXPECT_FALSE(matches_openvino_device_target("iGPU", "GPU.1", "discrete"));
  EXPECT_FALSE(matches_openvino_device_target("dGPU", "GPU", "integrated"));
  EXPECT_FALSE(matches_openvino_device_target("GPU", "CPU", "integrated"));
  EXPECT_TRUE(matches_openvino_device_target("NPU", "NPU"));
}

///////////////////////////////////////////////////////////////////////
TEST(TestAvailability, skip_unavailable_requires_exact_one) {
  for (const auto& value : {std::string(""), std::string("0"), std::string("true"), std::string("01")}) {
    scoped_environment_var environment_var(ovep_tests::kSkipUnavailableTestsEnvironmentVariable, value);
    EXPECT_FALSE(ovep_tests::skip_unavailable_tests_enabled()) << "Unexpectedly enabled for value: " << value;
  }

  {
    scoped_environment_var environment_var(ovep_tests::kSkipUnavailableTestsEnvironmentVariable, "1");
    ovep_tests::unset_environment_variable(ovep_tests::kSkipUnavailableTestsEnvironmentVariable);
    EXPECT_FALSE(ovep_tests::skip_unavailable_tests_enabled());
  }

  {
    scoped_environment_var environment_var(ovep_tests::kSkipUnavailableTestsEnvironmentVariable, "1");
    EXPECT_TRUE(ovep_tests::skip_unavailable_tests_enabled());
  }
}
