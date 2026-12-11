# Copyright (C) 2026 Intel Corporation
#
# SPDX-License-Identifier: MIT

# ONNX protobuf bindings for the ONNX subgraph dump. Not used when OVEP_PLUGIN_PRODUCTION_BUILD is ON.
include(FetchContent)

set(protobuf_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(protobuf_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(protobuf_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(protobuf_WITH_ZLIB OFF CACHE BOOL "" FORCE)
set(protobuf_INSTALL OFF CACHE BOOL "" FORCE)
set(protobuf_MSVC_STATIC_RUNTIME ${OVEP_PLUGIN_USE_MSVC_STATIC_RUNTIME} CACHE BOOL "" FORCE)

# v21.12 is the last protobuf release without an Abseil dependency.
FetchContent_Declare(
  protobuf
  GIT_REPOSITORY  https://github.com/protocolbuffers/protobuf.git
  GIT_TAG         v21.12
  GIT_SHALLOW     ON
  GIT_SUBMODULES  ""
  EXCLUDE_FROM_ALL
  SYSTEM
)
FetchContent_MakeAvailable(protobuf)

# Only onnx/onnx.proto is needed; SOURCE_SUBDIR has no CMakeLists.txt so ONNX's own project is not configured.
FetchContent_Declare(
  onnx_schema
  GIT_REPOSITORY  https://github.com/onnx/onnx.git
  GIT_TAG         v1.19.0
  GIT_SHALLOW     ON
  GIT_SUBMODULES  ""
  SOURCE_SUBDIR   do-not-configure
)
FetchContent_MakeAvailable(onnx_schema)

set(_ovep_onnx_proto_file "${onnx_schema_SOURCE_DIR}/onnx/onnx.proto")
# Per-config output so multi-config generators do not overwrite one config's generated files with another's.
set(_ovep_onnx_proto_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/onnx_proto/$<CONFIG>")

add_custom_command(
  OUTPUT "${_ovep_onnx_proto_gen_dir}/onnx/onnx.pb.cc" "${_ovep_onnx_proto_gen_dir}/onnx/onnx.pb.h"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_ovep_onnx_proto_gen_dir}"
  COMMAND protoc "--cpp_out=${_ovep_onnx_proto_gen_dir}" "-I${onnx_schema_SOURCE_DIR}" "${_ovep_onnx_proto_file}"
  DEPENDS protoc "${_ovep_onnx_proto_file}"
  COMMENT "Generating ONNX protobuf bindings"
  VERBATIM)

add_library(ovep_onnx_proto STATIC EXCLUDE_FROM_ALL "${_ovep_onnx_proto_gen_dir}/onnx/onnx.pb.cc")
target_include_directories(ovep_onnx_proto SYSTEM PUBLIC "${_ovep_onnx_proto_gen_dir}")
target_link_libraries(ovep_onnx_proto PUBLIC libprotobuf-lite)
set_target_properties(ovep_onnx_proto PROPERTIES CXX_STANDARD 17)
