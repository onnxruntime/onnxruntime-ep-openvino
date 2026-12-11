# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: MIT

# Locate ONNX Runtime under ONNXRUNTIME_ROOT_DIR. Two layouts are supported:
#   * an install tree from `cmake --install` of an ORT source build:
#     lib/cmake/onnxruntime/, headers in include/onnxruntime/, Windows DLLs in bin/
#   * an official release archive (onnxruntime-<os>-<arch>-<version>.zip/.tgz):
#     flat include/, all binaries in lib/, VERSION_NUMBER at the root
#
# Sets:
#   onnxruntime_VERSION       ONNX Runtime version
#   ONNXRUNTIME_INCLUDE_DIR   directory containing onnxruntime/onnxruntime_c_api.h
#   ONNXRUNTIME_LIB_DIR       directory containing the import library / shared library to link
#   ONNXRUNTIME_RUNTIME_DIR   directory containing the runtime binaries to install

set(OVEP_MIN_ONNXRUNTIME_VERSION 1.30.0)

if(NOT DEFINED ENV{ONNXRUNTIME_ROOT_DIR})
  message(FATAL_ERROR "Please set ONNXRUNTIME_ROOT_DIR environment variable to the root directory of an ONNX Runtime "
                      "release archive or install tree")
endif()

file(TO_CMAKE_PATH "$ENV{ONNXRUNTIME_ROOT_DIR}" ONNXRUNTIME_ROOT_DIR)
message(STATUS "ONNXRUNTIME_ROOT_DIR: ${ONNXRUNTIME_ROOT_DIR}")

if(EXISTS "${ONNXRUNTIME_ROOT_DIR}/lib/cmake/onnxruntime")
  list(APPEND CMAKE_PREFIX_PATH "${ONNXRUNTIME_ROOT_DIR}/lib/cmake/onnxruntime")
  find_package(onnxruntime ${OVEP_MIN_ONNXRUNTIME_VERSION} REQUIRED)
elseif(EXISTS "${ONNXRUNTIME_ROOT_DIR}/VERSION_NUMBER")
  file(STRINGS "${ONNXRUNTIME_ROOT_DIR}/VERSION_NUMBER" onnxruntime_VERSION LIMIT_COUNT 1)
  string(STRIP "${onnxruntime_VERSION}" onnxruntime_VERSION)
  if(onnxruntime_VERSION VERSION_LESS OVEP_MIN_ONNXRUNTIME_VERSION)
    message(FATAL_ERROR "ONNX Runtime ${onnxruntime_VERSION} found at ${ONNXRUNTIME_ROOT_DIR}, "
                        "${OVEP_MIN_ONNXRUNTIME_VERSION} or newer is required")
  endif()
else()
  message(FATAL_ERROR "${ONNXRUNTIME_ROOT_DIR} is neither an ONNX Runtime install tree (lib/cmake/onnxruntime) "
                      "nor a release archive (VERSION_NUMBER)")
endif()
message(STATUS "Found ONNXRuntime: ${onnxruntime_VERSION}")

if(EXISTS "${ONNXRUNTIME_ROOT_DIR}/include/onnxruntime/onnxruntime_c_api.h")
  set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT_DIR}/include")
elseif(EXISTS "${ONNXRUNTIME_ROOT_DIR}/include/onnxruntime_c_api.h")
  # Release archives ship flat headers; sources include "onnxruntime/onnxruntime_c_api.h",
  # so stage the headers under an onnxruntime/ prefix in the build tree.
  set(ONNXRUNTIME_INCLUDE_DIR "${CMAKE_BINARY_DIR}/onnxruntime_include")
  file(GLOB _ORT_HEADERS "${ONNXRUNTIME_ROOT_DIR}/include/*.h" "${ONNXRUNTIME_ROOT_DIR}/include/*.inc")
  file(REMOVE_RECURSE "${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime")  # drop headers staged from a previous ORT version
  file(COPY ${_ORT_HEADERS} DESTINATION "${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime")
else()
  message(FATAL_ERROR "onnxruntime_c_api.h not found under ${ONNXRUNTIME_ROOT_DIR}/include")
endif()

set(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_ROOT_DIR}/lib")
if(WIN32 AND EXISTS "${ONNXRUNTIME_ROOT_DIR}/bin/onnxruntime.dll")
  set(ONNXRUNTIME_RUNTIME_DIR "${ONNXRUNTIME_ROOT_DIR}/bin")
else()
  set(ONNXRUNTIME_RUNTIME_DIR "${ONNXRUNTIME_ROOT_DIR}/lib")
endif()
