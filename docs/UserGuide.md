<!--
 Copyright (C) 2026 Intel Corporation
 SPDX-License-Identifier: MIT
-->

# OpenVINO™ Plugin EP User Guide

The Intel® OpenVINO™ Execution Provider (EP) plugin is a single shared library that implements
ONNX Runtime's plugin EP API (`OrtEp` / `OrtEpFactory`). Any ONNX Runtime **1.23.0+** application can
load it at runtime — no custom ONNX Runtime build required — to run inference on Intel CPUs, GPUs
and NPUs.

This guide covers installing, building and using the plugin. For deeper detail see the
[OpenVINO documentation](https://docs.openvino.ai/) and the
[ONNX Runtime EP docs](https://onnxruntime.ai/docs/execution-providers/).

- [Install](#install)
- [Build from source](#build-from-source)
- [Running](#running)
  - [C++ API](#c-api)
  - [Python API](#python-api)
- [Provider options](#provider-options)
- [Device support](#device-support)
- [Device memory allocator](#device-memory-allocator)
- [Importing external memory](#importing-external-memory)
- [Operator support](#operator-support)
- [EP context model and EP context bin](#ep-context-model-and-ep-context-bin)
- [Performance test](#performance-test)
- [Profiling](#profiling)
- [Troubleshooting](#troubleshooting)

---

## Install

The fastest path — prebuilt wheels bundle the plugin plus the OpenVINO and TBB runtime libraries:

```bash
pip install onnxruntime
pip install onnxruntime-ep-openvino
```

Prebuilt wheels are available for Windows x64 and Linux x86_64 (manylinux_2_28: glibc 2.28+).
Skip to [Running](#running) if you install this way; build from source only if you need a
development build.

NuGet packages are available in [Intel.ML.OnnxRuntime.EP.OpenVINO](https://www.nuget.org/packages/Intel.ML.OnnxRuntime.EP.OpenVINO).

---

## Build from source

To build the plugin yourself, follow [Building from source](../README.md#building-from-source) in the README:
requirements, build commands, output layout and running the tests.

---

## Running

The plugin registers the EP name **`OpenVINOExecutionProvider`** (and
`OpenVINOExecutionProvider.AUTO` for the AUTO meta-device — see [Device support](#device-support)).
Usage is always the same three steps: register the library, pick an `OrtEpDevice`, add it to the
session options.

### C++ API

```cpp
#include "onnxruntime_cxx_api.h"

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ovep-quickstart");

// 1. Register the plugin library with the environment.
env.RegisterExecutionProviderLibrary(
    "OpenVINOExecutionProvider",
    ORT_TSTR("onnxruntime_providers_openvino_plugin.dll"));  // .so on Linux

// 2. Pick an OpenVINO device. Each OrtEpDevice carries an "ov_device" metadata
//    entry with the OpenVINO device name: "CPU", "NPU", and "GPU" on a single-GPU
//    system or "GPU.0", "GPU.1", ... when there are several (see Device support).
std::vector<Ort::ConstEpDevice> selected;
for (const auto& device : env.GetEpDevices()) {
  if (std::string_view(device.EpName()) == "OpenVINOExecutionProvider") {
    const char* ov_device = device.EpMetadata().GetValue("ov_device");
    const std::string_view name = ov_device ? ov_device : "";
    if (name == "GPU" || name.substr(0, 4) == "GPU.") {  // first GPU found
      selected.push_back(device);
      break;
    }
  }
}

// 3. Add the device to the session options, with optional provider options.
Ort::SessionOptions session_options;
std::unordered_map<std::string, std::string> ep_options{
    {"load_config", R"({"GPU": {"INFERENCE_PRECISION_HINT": "f16"}})"}};
session_options.AppendExecutionProvider_V2(env, selected, ep_options);

Ort::Session session(env, ORT_TSTR("model.onnx"), session_options);
```

Unregister the library with `env.UnregisterExecutionProviderLibrary("OpenVINOExecutionProvider")`
after all sessions using it are destroyed.

### Python API

```python
import onnxruntime as ort
import onnxruntime_ep_openvino as openvino_ep

# 1. Register the plugin library.
ort.register_execution_provider_library("openvino_ep", openvino_ep.get_library_path())

# 2. Pick an OpenVINO device ("CPU", "NPU", "GPU" or "GPU.0", "GPU.1", ... — see Device support).
ep_name = openvino_ep.get_ep_name()          # "OpenVINOExecutionProvider"
devices = [d for d in ort.get_ep_devices()
           if d.ep_name == ep_name and d.ep_metadata.get("ov_device") == "NPU"]
if not devices:
    raise RuntimeError("No OpenVINO NPU device found")

# 3. Add the device to the session options, with optional provider options.
sess_options = ort.SessionOptions()
sess_options.add_provider_for_devices(devices, {"dump_subgraphs": "./ovep_subgraphs"})

session = ort.InferenceSession("model.onnx", sess_options=sess_options)
outputs = session.run(None, {"input": input_array})

del session
```

If you built the plugin yourself, replace `openvino_ep.get_library_path()` with the path to
`onnxruntime_providers_openvino_plugin.dll` / `libonnxruntime_providers_openvino_plugin.so` in your
build output.

---

## Provider options

Provider options are the key/value pairs passed to `AppendExecutionProvider_V2` (C++) or
`add_provider_for_devices` (Python). All values are strings.

| Option | Value | Default | Description |
|--------|-------|---------|-------------|
| `load_config` | JSON string, or path to a `.json` file | `{}` |  Enables fine-grained control over OpenVINO inference behavior by loading properties from a JSON String. This is the preferred method for configuring advanced OpenVINO features, offering: Direct access to OpenVINO runtime properties, Device-specific configuration. |
| `enable_causallm` | `true` / `false` / `1` / `0` | `false` | Use the stateful (KV-cache) execution path for causal LM models — required for ORT GenAI LLM pipelines. |
| `reshape_input` | `name[dim,dim,...]`, comma-separated | unset | Reshape graph inputs at load time. Ranges are allowed: `input_1[1..5,2,3..4],data[1,2,3]`. Useful to provide ranged dynamic dimensions on NPU. |
| `dump_subgraphs` | directory path | unset | Dump each subgraph handed to OpenVINO as an IR `.xml`/`.bin` pair (post-transformation) into this directory, which is created if missing. Debug aid; a non-empty value enables it. |

See [Query Device Properties — Configuration](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/query-device-properties.html)
for the full property list.

> **Migrating from the legacy (non-plugin) OpenVINO EP:** `device_type`, `device_id` and
> `device_luid` are ignored — select the device by passing the matching `OrtEpDevice` instead.
> `cache_dir`, `precision`, `num_of_threads`, `num_streams`, `model_priority`,
> `enable_opencl_throttling` and `enable_qdq_optimizer` are ignored — set the equivalent OpenVINO
> property through `load_config`. The plugin logs a warning naming the replacement for each.

---

## Device support

The plugin enumerates one `OrtEpDevice` per detected Intel device; the `ov_device` EP metadata
entry holds the OpenVINO device name you match on.

| `ov_device` | Hardware | Notes | OpenVINO docs |
|-------------|----------|-------|---------------|
| `CPU` | Intel® Core/Xeon CPUs | Always available | [CPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.html) |
| `GPU`, or `GPU.0`, `GPU.1`, … | Intel integrated and discrete GPUs (Arc™, Iris® Xe) | Requires the Intel graphics driver. With one GPU the name is `GPU`; with several, each GPU is numbered (`GPU.0`, `GPU.1`, …) and there is no plain `GPU` entry, so match on the `GPU` prefix or on a specific index | [GPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html) |
| `NPU` | Intel® AI Boost NPU (Core™ Ultra) | Requires the NPU driver; static shapes preferred — see `reshape_input` | [NPU device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html) |

**AUTO** — OpenVINO's automatic device selection is exposed as a separate EP name,
`OpenVINOExecutionProvider.AUTO`. Select one or more devices reported by that EP name and pass
them together; OpenVINO picks and switches between them (for example `AUTO:GPU,CPU`):

```python
auto_devices = [d for d in ort.get_ep_devices()
                if d.ep_name == "OpenVINOExecutionProvider.AUTO"
                and d.ep_metadata.get("ov_device", "").split(".")[0] in ("GPU", "CPU")]
sess_options.add_provider_for_devices(auto_devices, {})
```

See [Automatic Device Selection](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/auto-device-selection.html)
and [Inference Devices and Modes](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes.html).

> AUTO is not supported together with EP context models — compile for a specific device instead.

---

## Device memory allocator

> Requires ONNX Runtime 1.27+. On earlier releases the shared allocator returns CPU memory, not
> device memory, so the allocators below don't behave as described.

`OrtDeviceMemoryType` ranks `DEFAULT` > `HOST_ACCESSIBLE` > CPU on performance. `DEFAULT` is not
host/CPU accessible — use `HOST_ACCESSIBLE` when the application touches the data.

Each `OrtEpDevice` exposes the allocators below. Get the memory info with
`ep_device.GetMemoryInfo(type)`; it returns null for a type the device doesn't expose.

| `ov_device` | `HOST_ACCESSIBLE` | `DEFAULT` (device-only) |
|-------------|-------------------|-------------------------|
| `CPU` | Yes | — |
| `GPU` (integrated) | Yes | — |
| `GPU` (discrete) | Yes | Yes |
| `NPU` | Yes | — |

- **`HOST_ACCESSIBLE`**: the CPU can read and write it, so you fill inputs in place. It avoids a
  staging copy per inference. Use it on CPU, integrated GPU and NPU.
- **`DEFAULT`**: discrete GPU memory. It pays off when data stays on the GPU across runs.

The gain is largest for big inputs (image/video tensors, long sequences) and negligible for small
ones. The application only sees `OrtMemoryInfo` and `Ort::Value`, so the code doesn't change with
the GPU runtime OpenVINO uses underneath.

**Host-accessible memory** works the same on every device:

```cpp
// ep_device is the OrtEpDevice picked in Running.
Ort::ConstMemoryInfo mem_info = ep_device.GetMemoryInfo(OrtDeviceMemoryType_HOST_ACCESSIBLE);
Ort::UnownedAllocator alloc = env.GetSharedAllocator(mem_info);

std::vector<int64_t> shape{1, 3, 1024, 1024};
Ort::Value input = Ort::Value::CreateTensor(alloc, shape.data(), shape.size(),
                                            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
std::memcpy(input.GetTensorMutableData<float>(), src, byte_size);  // fill in place

Ort::IoBinding binding(session);
binding.BindInput("input", input);
binding.BindOutput("output", mem_info);
session.Run(Ort::RunOptions{}, binding);
```

**Device memory** (discrete GPU): IoBinding copies a host input to the GPU during `Run()`; binding the
output to `DEFAULT` memory keeps it on the GPU, for example to feed the next run. See ONNX Runtime's
[I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html) for the copy rules.

```cpp
Ort::ConstMemoryInfo dev_info = ep_device.GetMemoryInfo(OrtDeviceMemoryType_DEFAULT);
if (dev_info == nullptr) return;  // not a discrete GPU: use the host-accessible path above

Ort::IoBinding binding(session);
binding.BindInput("input", host_input);  // CPU tensor: ORT copies it to the GPU during Run()
binding.BindOutput("output", dev_info);  // output stays in GPU memory
session.Run(Ort::RunOptions{}, binding);
```

To manage device tensors yourself with `Ort::Env::CopyTensor` (host->device copy, bind, run,
device->host copy), see the `shared_allocator_copy_tensors` test in
[`tests/src/onnxruntime-abi/ort_abi_device_allocator.cpp`](../tests/src/onnxruntime-abi/ort_abi_device_allocator.cpp).
`onnxruntime_perf_test` also allocates its inputs and outputs from the device allocator; see
[Performance test](#performance-test).

---

## Importing external memory

On Windows, the NPU can run inference directly on memory the application already owns, with no
copy: a D3D12 heap shared with another component, or a page-aligned CPU buffer. Use ONNX Runtime's
interop API (`Ort::GetInteropApi()`, ONNX Runtime 1.24+). On Windows, other devices return a null
importer; on Linux, creating an importer fails with `ORT_NOT_IMPLEMENTED`.

| Handle type | `native_handle` | Notes |
|-------------|-----------------|-------|
| `ORT_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_HEAP` | NT shared handle of the heap | NPU drivers older than 1004720 have known issues with NT handles |
| `ORT_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION` | CPU address | Must be 4096-byte aligned |

```cpp
const OrtInteropApi& interop = Ort::GetInteropApi();
OrtExternalResourceImporter* raw_importer = nullptr;
Ort::ThrowOnError(interop.CreateExternalResourceImporterForDevice(ep_device, &raw_importer));
if (raw_importer == nullptr) return;  // not an NPU: import isn't supported
// unique_ptr releases the importer and memory handle on every path, including exceptions.
std::unique_ptr<OrtExternalResourceImporter, decltype(interop.ReleaseExternalResourceImporter)> importer{
    raw_importer, interop.ReleaseExternalResourceImporter};

OrtExternalMemoryDescriptor mem_desc{};
mem_desc.version = ORT_API_VERSION;
mem_desc.handle_type = ORT_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION;
mem_desc.native_handle = buffer;  // 4096-byte aligned, e.g. _aligned_malloc(data_size, 4096)
mem_desc.size_bytes = data_size;
OrtExternalMemoryHandle* raw_mem = nullptr;
Ort::ThrowOnError(interop.ImportMemory(importer.get(), &mem_desc, &raw_mem));
std::unique_ptr<OrtExternalMemoryHandle, decltype(interop.ReleaseExternalMemoryHandle)> mem{
    raw_mem, interop.ReleaseExternalMemoryHandle};

OrtExternalTensorDescriptor tensor_desc{};
tensor_desc.version = ORT_API_VERSION;
tensor_desc.element_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
tensor_desc.shape = shape.data();
tensor_desc.rank = shape.size();
OrtValue* value = nullptr;
Ort::ThrowOnError(interop.CreateTensorFromMemory(importer.get(), mem.get(), &tensor_desc, &value));
Ort::Value input{value};  // a view over buffer: data written there is used by the next Run

// ... bind input (and an imported output tensor) and run the session ...
// Destruction runs in reverse order: the tensor, then the memory handle, then the importer.
```

For complete examples, see
[`tests/src/onnxruntime-abi/ort_abi_external_memory_import.cpp`](../tests/src/onnxruntime-abi/ort_abi_external_memory_import.cpp)
(D3D12 heap) and
[`tests/src/onnxruntime-abi/ort_abi_import_cpu_va.cpp`](../tests/src/onnxruntime-abi/ort_abi_import_cpu_va.cpp)
(CPU buffer).

---

## Operator support

The plugin claims the ONNX ops it can map to OpenVINO (plus selected `com.microsoft` and
`org.openvinotoolkit` ops); anything else stays on the CPU EP, so unsupported ops cost performance,
not correctness.

- `com.microsoft::MultiHeadLatentAttention` is supported on CPU and GPU when built against
  OpenVINO 2027.0+. On direct `NPU` targets, NPUW MLA compilation additionally requires an OpenVINO
  build with NPUW MLA support (companion OpenVINO PR #41010) and explicit opt-in via
  `hint_enable_npu_mla=1` alongside compatible stateless NPUW dispatch (`NPU_USE_NPUW=YES` in
  `load_config`, `enable_causallm=false`, `NPUW_GQA` not set to `NO`, no incompatible NPUW frontend
  such as `NPUW_LLM=YES`, `NPUW_PA=YES`, `NPUW_FLUX2=YES`, `NPUW_VISION_MERGER=YES`, or
  `NPUW_KOKORO=YES`, and rank-3 `query` with static positive batch and sequence length, or pinned
  via `reshape_input`); `AUTO` meta-devices that include `NPU` leave it unclaimed. Executing models
  containing `MultiHeadLatentAttention` requires an ONNX Runtime 1.33+ runtime that registers the
  contrib op schema (while the plugin itself remains compatible with the ORT 1.30+ build / 1.23+
  runtime ABI).

Per-operator, per-opset results: [ONNX Backend Scoreboard — onnxruntime-openvino](https://onnx.ai/backend-scoreboard/onnxruntime-openvino_details_stable.html).

---

## EP context model and EP context bin

An **EP context model** is an ONNX model whose OpenVINO subgraphs have been replaced by
precompiled OpenVINO blobs (`EPContext` nodes, `com.microsoft` domain). Compile once, then every
later session skips graph conversion and device compilation — the big win is session creation time,
especially on NPU. Please look at [ORT EP Context Session Options Documentation](https://onnxruntime.ai/docs/execution-providers/EP-Context-Design.html#onnxruntime-session-options-related-to-ep-context-cache-generation-and-inference)

### Generate (AOT)

Python, with the compile API:

```python
import onnxruntime as ort
import onnxruntime_ep_openvino as openvino_ep

ort.register_execution_provider_library("openvino_ep", openvino_ep.get_library_path())
devices = [d for d in ort.get_ep_devices()
           if d.ep_name == openvino_ep.get_ep_name() and d.ep_metadata.get("ov_device") == "NPU"]

sess_options = ort.SessionOptions()
sess_options.add_provider_for_devices(devices, {})

compiler = ort.ModelCompiler(sess_options, "model.onnx",
                             embed_compiled_data_into_model=False)  # external .bin
compiler.compile_to_file("model_ctx.onnx")
```

C++:

```cpp
Ort::ModelCompilationOptions compile_options(env, session_options);
compile_options.SetInputModelPath(ORT_TSTR("model.onnx"));
compile_options.SetOutputModelPath(ORT_TSTR("model_ctx.onnx"));
compile_options.SetEpContextEmbedMode(false);   // external .bin
Ort::CompileModel(env, compile_options);
```

Equivalently, set `ep.context_enable=1` on the session options and just create a session — the
context model is written as a side effect.

### The EP context bin

With `ep.context_embed_mode=0` the compiled OpenVINO blobs are written to a single sidecar file
next to the generated model:

```
model_ctx.onnx                              # graph with EPContext nodes
model_ctx_OpenVINOExecutionProvider.bin      # the compiled OpenVINO model
```

The `.bin` name is derived from the context model name; each `EPContext` node references it by
**relative** file name, so keep the `.onnx` and the `.bin` in the same directory when you ship them.
The file is versioned — a major-version change in the on-disk format makes older `.bin` files unreadable, and loading the context model fails until you regenerate it from the original model. Blobs are device- and driver-specific: regenerate after changing hardware, driver, or OpenVINO version.

### Run (JIT)

Nothing special — load the context model exactly like the original:

```python
session = ort.InferenceSession("model_ctx.onnx", sess_options=sess_options)
```

```cpp
Ort::Session session(env, ORT_TSTR("model_ctx.onnx"), session_options);
```

---

## Performance test

`onnxruntime_perf_test` (shipped with ONNX Runtime) drives the plugin through the plugin-EP flags.

List what the plugin sees:

```
onnxruntime_perf_test.exe --plugin_ep_libs "OpenVINOExecutionProvider|C:\path\to\onnxruntime_providers_openvino_plugin.dll" --list_ep_devices
```

Benchmark on a chosen device (`-I` skip input generation from ONNX test data, `-t 5` run for 5
seconds, `-r N` run N iterations):

```
onnxruntime_perf_test.exe ^
  --plugin_ep_libs "OpenVINOExecutionProvider|C:\path\to\onnxruntime_providers_openvino_plugin.dll" ^
  --plugin_eps OpenVINOExecutionProvider ^
  --filter_ep_devices "ov_device|GPU" ^
  -I -t 5 model.onnx
```

With provider options (`key|value` pairs, space separated; point `load_config` at a `.json` file to
avoid quoting a JSON blob on the command line):

```
onnxruntime_perf_test.exe ... --plugin_ep_options "load_config|C:\path\to\ov_config.json"
```

Generate an EP context model through perf test, then benchmark it:

```
onnxruntime_perf_test.exe ^
  --plugin_ep_libs "OpenVINOExecutionProvider|C:\path\to\onnxruntime_providers_openvino_plugin.dll" ^
  --plugin_eps OpenVINOExecutionProvider --filter_ep_devices "ov_device|NPU" ^
  -I -r 1 --compile_ep_context --compile_model_path model_ctx.onnx model.onnx

onnxruntime_perf_test.exe ^
  --plugin_ep_libs "OpenVINOExecutionProvider|C:\path\to\onnxruntime_providers_openvino_plugin.dll" ^
  --plugin_eps OpenVINOExecutionProvider --filter_ep_devices "ov_device|NPU" ^
  -I -t 5 model_ctx.onnx
```

Use `--select_ep_devices "<index>;<index>"` with the indices printed by `--list_ep_devices` when
`--filter_ep_devices` is ambiguous (for example two GPUs).

With `--plugin_eps`, perf test allocates inputs and outputs with the selected device's allocator:
`DEFAULT` where the device exposes it, otherwise `HOST_ACCESSIBLE`. Latency then excludes per-run
host copies. Pass `--plugin_ep_force_cpu_allocator` to compare against CPU buffers. This needs
ONNX Runtime 1.30.0+ ([microsoft/onnxruntime#32244](https://github.com/microsoft/onnxruntime/pull/32244),
which is also a working reference for using device tensors).

---

## Profiling

The plugin implements ONNX Runtime's EP profiler, so OpenVINO per-node counters land in the normal
ORT profile (a Chrome trace JSON). Profiling must be enabled during compilation. 

```python
sess_options = ort.SessionOptions()
sess_options.enable_profiling = True          # must be set BEFORE the session is created
sess_options.add_provider_for_devices(devices, {})

session = ort.InferenceSession("model.onnx", sess_options=sess_options)
session.run(None, feeds)

profile_file = session.end_profiling()        # e.g. onnxruntime_profile__2026-09-25_....json
```

```cpp
Ort::SessionOptions session_options;
session_options.EnableProfiling(ORT_TSTR("ovep_profile"));
// ... run ...
Ort::AllocatorWithDefaultOptions allocator;
auto profile_file = session.EndProfilingAllocated(allocator);  // AllocatedStringPtr
```

Load the JSON in `chrome://tracing`, `edge://tracing` or [Perfetto](https://ui.perfetto.dev/).
OpenVINO kernels appear as `KERNEL` events named `OV::<node_name>`, nested under the ORT node
event they belong to, with these args:

| Arg | Meaning |
|-----|---------|
| `ep` | Always `OpenVINOExecutionProvider` |
| `ov_node_type` | OpenVINO node type |
| `ov_exec_type` | Executed kernel implementation (e.g. `jit_avx512_...`) |
| `ov_status` | `EXECUTED`, `NOT_RUN`, `OPTIMIZED_OUT` |
| `ort_correlation_id` | Links the OV event to its ORT node event |
| `parent_ort_event_name` | Name of the enclosing ORT event |

Enabling profiling turns on OpenVINO's `PERF_COUNT` for the compiled model, which adds overhead —
measure throughput with profiling off. 

### Profiling an EP context model

On NPU the per-layer counters are compiled into the model, so enable profiling on the session that
generates the EP context model as well as on the session that runs it. A model generated without
profiling fails with `Model was not compiled with profiling enabled` when it is run with profiling on.

```python
sess_options = ort.SessionOptions()
sess_options.enable_profiling = True
sess_options.add_session_config_entry("ep.context_enable", "1")
sess_options.add_session_config_entry("ep.context_file_path", "model_ctx.onnx")
sess_options.add_provider_for_devices(devices, {})
ort.InferenceSession("model.onnx", sess_options=sess_options)  # writes model_ctx.onnx
```

---

## Troubleshooting

| Symptom | Check |
|---------|-------|
| Library fails to load | Windows: the OpenVINO/TBB DLLs must sit next to the plugin DLL (they do in the wheel and in `bin/`). |
| `get_ep_devices()` returns no OpenVINO device | Register the library first; verify the GPU/NPU driver is installed and that OpenVINO itself sees the device. |
| Model runs but falls back to CPU EP | Unsupported ops are partitioned away; dump them with `dump_subgraphs` and check the ORT log for partition messages. |
| EP context model fails to load ("Could not deserialize binary data" / bin not found) | The `.bin` is missing, moved, or was produced by an incompatible format/driver/OpenVINO version — regenerate the context model. |
| NPU compilation fails on dynamic shapes | Bound the dynamic dimensions with `reshape_input`. |

---

Copyright (C) Intel Corporation — licensed under the [MIT License](../LICENSE).
