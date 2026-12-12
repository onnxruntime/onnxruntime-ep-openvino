# Intel® OpenVINO™ Execution Provider Plugin

OpenVINO™ Execution Provider plugin for ONNX Runtime - enables hardware-accelerated inference on Intel® CPUs, GPUs, and NPUs.

It implements ONNX Runtime's plugin EP API (`OrtEp` / `OrtEpFactory`) as a single shared library, and can be loaded by any ONNX Runtime 1.23.0+ application.

See the [User Guide](docs/UserGuide.md) for installation, usage from C++ and Python, provider options, device support, EP context models, performance testing, profiling and troubleshooting.

## Table of contents

- [Building from source](#building-from-source)
  - [Build requirements](#build-requirements)
  - [Build instructions](#build-instructions)
  - [Output](#output)
  - [Running tests with CTest](#running-tests-with-ctest)
- [Provider options](#provider-options)
- [License](#license)

## Building from source

### Build requirements
* OpenVINO 2026.4+: archive/installer package **or** `pip install openvino`
* ONNX Runtime 1.30.0+: set `ONNXRUNTIME_ROOT_DIR` to an extracted [release archive](https://github.com/microsoft/onnxruntime/releases) (`onnxruntime-win-x64-<version>.zip` / `onnxruntime-linux-x64-<version>.tgz`) or to the install tree of an ONNX Runtime source build (`cmake --install`). Release-tagged versions are recommended.
* Microsoft Visual Studio 2022 (Windows) or GCC/Clang (Linux)
* CMake 3.28+
* git-lfs
* Python 3.10+ (required when using the OpenVINO wheel or building a Python wheel output)

### Build instructions

Windows (Command Prompt):

```bat
:: Option 1 — OpenVINO archive/installer
C:\path\to\openvino\setupvars.bat

:: Option 2 — OpenVINO Python wheel (no setupvars required). CMake looks for the wheel in the
:: active virtual environment first, so activate the venv you installed it into.
python -m venv .venv
.venv\Scripts\activate
pip install openvino

set ONNXRUNTIME_ROOT_DIR=C:\path\to\onnxruntime-win-x64-1.30.0
cmake --preset windows-x64
cmake --build --preset windows-x64 --config RelWithDebInfo --parallel
```

Linux:

```bash
# Option 1 — OpenVINO archive/installer
source /path/to/openvino/setupvars.sh

# Option 2 — OpenVINO Python wheel (no setupvars required); activate the venv first
python3 -m venv .venv
source .venv/bin/activate
pip install openvino

export ONNXRUNTIME_ROOT_DIR=/path/to/onnxruntime-linux-x64-1.30.0
cmake --preset linux-x64-release
cmake --build --preset linux-x64-release --parallel
```

If the wheel is installed into a Python that is not the active virtual environment, point CMake at
that interpreter with `-DPython3_EXECUTABLE=<path to python>`; otherwise configuration stops
with "OpenVINO not found".

Optional CMake flags:
- `-DOVEP_PLUGIN_BUILD_PYTHON_WHEEL=ON` — build the Python wheel
- `-DOVEP_PLUGIN_USE_MSVC_STATIC_RUNTIME=OFF` — link against the dynamic CRT
- `-DOVEP_PLUGIN_PRODUCTION_BUILD=ON` — disables the `-dev` version suffix and omits the ONNX subgraph dump (protobuf/ONNX schema are not fetched or linked)

### Output

Built artifacts land in `bin/windows/<config>/bin/` (Windows) or `bin/linux/<config>/lib/` (Linux), including OpenVINO/TBB runtime libraries and the plugin DLLs/SOs.
The test binary `ovep_tests` is installed to `bin/windows/<config>/bin/` (alongside the plugin DLLs) or `bin/linux/<config>/bin/`.

When `OVEP_PLUGIN_BUILD_PYTHON_WHEEL=ON`, the Python wheel is produced at:
```
bin/<platform>/<config>/python/dist/onnxruntime_ep_openvino-*.whl
```

### Running tests with CTest

The `ovep_tests` GoogleTest cases are registered individually with CTest. Build and
install the project first, then run CTest for the selected configuration.
CTest metadata remains in the build tree, while each test runs the installed
`ovep_tests` executable from the installed runtime directory:

```bash
# Windows
ctest --test-dir build/windows -C RelWithDebInfo --parallel 4 --output-on-failure

# Linux
ctest --test-dir build/linux-x64-release --parallel 4 --output-on-failure
```

CTest launches each discovered GoogleTest case in its own process, allowing the
cases to run in parallel. Each process writes under a unique `temp/process_<pid>`
directory.

By default, a test FAILS when a resource it needs is unavailable (a GPU or NPU device,
a virtual target, a compatibility capability, or the legacy OpenVINO EP), so most machines
report many failures that are not product bugs. Set `OVEP_TESTS_SKIP_UNAVAILABLE=1` to skip
those tests instead:

```bat
:: Windows (Command Prompt)
set OVEP_TESTS_SKIP_UNAVAILABLE=1
ctest --test-dir build/windows -C RelWithDebInfo --parallel 4 --output-on-failure
```

```bash
# Linux
OVEP_TESTS_SKIP_UNAVAILABLE=1 ctest --test-dir build/linux-x64-release --parallel 4 --output-on-failure
```

The cross-EP tests also need the legacy OpenVINO EP library (`onnxruntime_providers_openvino.dll`
/ `libonnxruntime_providers_openvino.so`), which the official ONNX Runtime release packages do
not include. Use an ONNX Runtime built from source with `--use_openvino` as `ONNXRUNTIME_ROOT_DIR`,
or place a legacy provider built for the same ONNX Runtime version in the installed runtime directory.

## Provider options

`hint_enable_gqa` accepts `true`, `false`, `1`, or `0` (case-insensitive),
defaulting to `false`. Set it to `true` or `1` to opt in to
`com.microsoft::GroupQueryAttention` support, including
inside control-flow subgraphs.

GQA is currently unsupported by default. This option only enables support;
`false`, `0`, or omission cannot disable support provided by the operator list or
`ORT_OPENVINO_ACCEPT_OPS`.

`hint_enable_npu_mla` accepts `true`, `false`, `1`, or `0` (case-insensitive),
defaulting to `false`. Set it to `true` or `1` alongside `NPU_USE_NPUW=YES` to
opt in to stateless NPUW `com.microsoft::MultiHeadLatentAttention` support on
direct `NPU` devices when using an OpenVINO build with NPUW MLA support.

## License

This project is licensed under the [MIT License](LICENSE).

Copyright (C) Intel Corporation

Third-party software distributed with this project is listed, with its required notices and license terms, in [third-party-programs.txt](third-party-programs.txt).
