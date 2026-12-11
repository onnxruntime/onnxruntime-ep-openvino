// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#include "ortAbiWithoutExperimentalApisTestFixture.h"

struct ort_abi_without_experimental_apis : public ortAbiWithoutExperimentalApisTestFixture {};

TEST_P(ort_abi_without_experimental_apis, ordinary_inference) {
  ASSERT_TRUE(ovep_tests::experimental_apis_rejected());
  const auto queries = ovep_tests::rejected_experimental_query_count();
  EXPECT_EQ(ovep_tests::resolve_ep_experimental_function("ovep_tests_interception_probe"), nullptr);
  EXPECT_EQ(ovep_tests::rejected_experimental_query_count(), queries + 1);
  const auto& model = model_library_t::GetModel("mul_1");
  auto session = model.create_session(session_options_wrapper_t{device_wrapper_t{GetParam()}});
  session->run_and_validate();
  // Don't expect any additional experimental API queries during inference. If you're seeing this failure perhaps you
  // need to add a new test to this suite to cover it. ;)
  EXPECT_EQ(ovep_tests::rejected_experimental_query_count(), queries + 1);
}

INSTANTIATE_TEST_SUITE_P(
    ort_abi_without_experimental_apis, ort_abi_without_experimental_apis,
    ortAbiSingleDeviceTestFixture::all_devices(),
    [](const testing::TestParamInfo<ort_abi_without_experimental_apis::ParamType>& info) { return info.param; });
