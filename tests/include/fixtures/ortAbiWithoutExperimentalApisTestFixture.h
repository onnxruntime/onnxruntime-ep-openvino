// Copyright (C) 2026 Intel Corporation
//
// SPDX-License-Identifier: MIT

#pragma once

#include "ortAbiTestFixture.h"
#include "experimental_api_interceptor.h"

struct ortAbiWithoutExperimentalApisTestFixture : public ortAbiSingleDeviceTestFixture {
  void SetUp() override {
    ovep_tests::reject_experimental_apis(true);
    ortAbiSingleDeviceTestFixture::SetUp();
  }

  void TearDown() override {
    try {
      ortAbiSingleDeviceTestFixture::TearDown();
    } catch (...) {
      ovep_tests::reject_experimental_apis(false);
      throw;
    }
    ovep_tests::reject_experimental_apis(false);
  }
};
