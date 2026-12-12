# Intel® OpenVINO™ Execution Provider Plugin for ONNX Runtime

> Run your **ONNX** models on **Intel CPUs, GPUs and NPUs** — by plugging one shared library into
> ONNX Runtime. No custom ONNX Runtime build required.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![ORT](https://img.shields.io/badge/ONNX%20Runtime-1.23%2B-green)
![Platforms](https://img.shields.io/badge/platform-Windows%20x64%20%7C%20Linux%20x86__64-lightgrey)

---

## Table of contents

1. [What is this, in plain words?](#1-what-is-this-in-plain-words)
2. [The big picture](#2-the-big-picture)
3. [The three building blocks: Factory → EP → Compute](#3-the-three-building-blocks-factory--ep--compute)
4. [Life of a model, step by step](#4-life-of-a-model-step-by-step)
   - [Step 1 — Register the plugin & discover devices](#step-1--register-the-plugin--discover-devices)
   - [Step 2 — Partitioning: `GetCapability`](#step-2--partitioning-getcapability)
   - [Step 3 — Compiling: `Compile`](#step-3--compiling-compile)
   - [Step 4 — Running: `Compute`](#step-4--running-compute)
5. [LLMs and the KV cache (stateful mode)](#5-llms-and-the-kv-cache-stateful-mode)
6. [EPContext: compile once, start fast forever](#6-epcontext-compile-once-start-fast-forever)
7. [Quick start](#7-quick-start)
8. [Provider options](#8-provider-options)
9. [Repository map](#9-repository-map)
10. [Building from source & testing](#10-building-from-source--testing)
11. [How errors are handled (for contributors)](#11-how-errors-are-handled-for-contributors)
12. [Troubleshooting](#12-troubleshooting)
13. [License](#13-license)

---

## 1. What is this, in plain words?

**ONNX Runtime (ORT)** is an engine that runs machine-learning models saved in the `.onnx` format.
ORT itself doesn't know how to squeeze the best speed out of every chip. Instead it lets
specialised helpers called **Execution Providers (EPs)** take over the parts of a model they are
good at.

**OpenVINO™** is Intel's toolkit for running neural networks fast on Intel hardware.

This repository is the glue between the two:

| Piece                     | Role                                                                      |
| ------------------------- | ------------------------------------------------------------------------- |
| **ONNX Runtime**          | Loads your `.onnx` model and drives the whole session                     |
| **This plugin**           | Tells ORT "I can run these parts of the model" and hands them to OpenVINO |
| **OpenVINO**              | Compiles those parts for your chip and executes them                      |
| **Intel CPU / GPU / NPU** | Where the math actually happens                                           |

It is shipped as **one shared library** (`.dll` on Windows, `.so` on Linux) that implements ORT's
_plugin EP API_ (`OrtEp` / `OrtEpFactory`). Any application using **ONNX Runtime 1.23.0+** can load it
at runtime.

**If an operator isn't supported, nothing breaks** — that part of the model simply stays on ORT's
default CPU EP. Unsupported ops cost speed, never correctness.

---

## 2. The big picture

```mermaid
flowchart LR
    APP["Application"] --> ORT["ONNX Runtime"]
    ORT --> EP["OpenVINO EP"]
    EP --> OV["OpenVINO"]
    OV --> HW["Intel CPU / GPU / NPU"]
    ORT -. "unsupported ops" .-> CPU["ORT CPU EP"]
```

What happens to a model, in one picture:

```mermaid
flowchart LR
    M["model.onnx"] --> P["ORT graph partitioning"]
    P --> S["Supported subgraphs"] --> OV["OpenVINO"]
    P --> U["Unsupported ops"] --> CPU["ORT CPU EP"]
```

---

## 3. The three building blocks: Factory → EP → Compute

All production code lives in the `onnxruntime::openvino_ep_plugin` namespace. Everything follows a
simple chain of three objects, each created by the one before it:

```mermaid
flowchart LR
    F["Factory"] -->|"CreateEp()"| EP["Execution Provider"]
    EP -->|"GetCapability() / Compile()"| C["Compute node"]
    EP -. "enable_causallm" .-> S["Stateful compute"]
    C -->|"Compute()"| R["Inference results"]
```

| Block                     | Think of it as…            | What it does                                                                                                           |
| ------------------------- | -------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| **Factory**               | The _receptionist_         | Detects Intel devices, tells ORT which ones it can serve, creates one EP per session, creates device memory allocators |
| **Provider (EP)**         | The _planner_              | Decides which nodes it can take (`GetCapability`) and converts them into OpenVINO models (`Compile`)                   |
| **Compute node**          | The _worker_               | Owns the compiled model and a pool of inference requests, and executes the model on every `session.run()`              |
| **Stateful compute node** | The _worker with a memory_ | Same as above, plus a persistent KV-cache for LLMs                                                                     |
| **SharedContextManager**  | The _shared pantry_        | Lets several sessions reuse compiled models / weights                                                                  |
| **BinManager**            | The _packer_               | Reads and writes compiled-model blobs for EPContext caching                                                            |

---

## 4. Life of a model, step by step

Here is the complete timeline from "import the plugin" to "get predictions back":

```mermaid
flowchart LR
    A["Register plugin"] --> D["Discover device"]
    D --> G["GetCapability"]
    G --> C["Compile subgraphs"]
    C --> X["Compute"]
    X --> R["Results"]
```

### Step 1 — Register the plugin & discover devices

Usage is always the same three moves: **register → pick a device → add it to the session options.**

When ORT loads the library it calls `CreateEpFactories`. The plugin creates factories for each
Intel device type it knows about — **`CPU`, `GPU`, `NPU`** — plus one for OpenVINO's **`AUTO`**
meta-device. Each detected device is handed to ORT as an `OrtEpDevice` carrying a metadata entry
called **`ov_device`**, which is the OpenVINO device name you match on.

| `ov_device`                                  | Hardware                         | Notes                                                                                                                   |
| -------------------------------------------- | -------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| `CPU`                                        | Intel Core / Xeon                | Always available                                                                                                        |
| `GPU` or `GPU.0`, `GPU.1`, …                 | Intel integrated / discrete GPUs | One GPU → `GPU`. Several GPUs → numbered, and there is **no** plain `GPU` entry                                         |
| `NPU`                                        | Intel AI Boost (Core Ultra)      | Needs the NPU driver; prefers static shapes                                                                             |
| _(EP name `OpenVINOExecutionProvider.AUTO`)_ | OpenVINO automatic selection     | Pick several devices; OpenVINO chooses and switches (e.g. `AUTO:GPU,CPU`). Not supported together with EPContext models |

The EP name registered is **`OpenVINOExecutionProvider`**.

### Step 2 — Partitioning: `GetCapability`

ORT shows the plugin the whole graph and asks: _"which nodes can you run?"_
(`OpenVINOEpPlugin::GetCapability` in `plugin/ov_provider.cc`).

```mermaid
flowchart LR
    A["GetCapability(graph)"] --> B{"Nested graph?"}
    B -- Yes --> N["Leave to parent graph"]
    B -- No --> C{"EPContext node?"}
    C -- Yes --> E["Claim EPContext nodes"]
    C -- No --> O{"Op supported?"}
    O -- Yes --> S["Add to subgraph"]
    O -- No --> U["End current subgraph"]
    S --> R["Return fused groups"]
    U --> R
```

Key points:

- The **supported-ops whitelist** lives in `plugin/ov_supported_ops.cc`. Each entry records the op
  type, its domain (default ONNX, `com.microsoft`, or `org.openvinotoolkit`) and the **minimum
  OpenVINO version** it needs.
- Consecutive supported nodes are **grouped together**, so the model is cut into as few big
  OpenVINO chunks as possible. A single unsupported op splits the graph in two.
- If a model already contains an **OpenVINO EPContext node**, the plugin claims only those nodes — they
  are already compiled.
- `GroupQueryAttention` (`com.microsoft`) is opt-in via the `hint_enable_gqa` option.

### Step 3 — Compiling: `Compile`

For every subgraph, the plugin turns ONNX nodes into an OpenVINO executable
(`OpenVINOEpPlugin::Compile` → `OvComputeInfo::Init`).

```mermaid
flowchart LR
    A["Compile(subgraph)"] --> B{"EPContext?"}
    B -- Native --> N["Import device blob"]
    B -- OV_IR --> I["Load XML / BIN"]
    B -- No --> O["Convert OrtGraph to ov::Model"]
    O --> T["Transform and compile"]
    N --> C["Create OvComputeInfo"]
    I --> C
    T --> C
```

The **transformation pipeline** (`plugin/transformations/`, built in `BuildTransformationPipeline`)
runs these optional steps on the `ov::Model` before compilation:

| Step               | When it runs                                                                      |
| ------------------ | --------------------------------------------------------------------------------- |
| `input_model` dump | `dump_subgraphs` is set (debug) — saves the model as IR `.xml`/`.bin`             |
| `reshape_input`    | You passed `reshape_input` — fixes or bounds input shapes (important on NPU)      |
| `shared_weights`   | Sessions share EPContext data — turns weights into _inputs_ so they can be shared |

Some details worth knowing:

- **Device configuration** comes from `load_config` (a JSON string or file of OpenVINO properties).
- If profiling is enabled, OpenVINO's `PERF_COUNT` is switched on for the compiled model.
- **Weightless mode** requires a model with _external_ weights (they are kept out of the blob).
- If `enable_causallm` is on, the whole model must compile as **one** subgraph — otherwise
  `Compile` fails with a clear error.

### Step 4 — Running: `Compute`

Every `session.run()` lands in `OvComputeInfo::Compute` (`plugin/ov_compute.cc`).

```mermaid
flowchart LR
    A["Compute"] --> B["Borrow InferRequest"]
    B --> C["Bind inputs"]
    C --> D{"Dynamic outputs?"}
    D -- No --> E["Bind output buffers"]
    D -- Yes --> F["Infer, then copy outputs"]
    E --> G["infer()"]
    F --> G
    G --> H["Return request to pool"]
```

Why it is fast and thread-safe:

- **`InferRequestPool`** holds reusable `ov::InferRequest` objects. A thread takes an idle one
  (a new one is created if none are idle) and the guard object puts it back when `Compute` finishes —
  so several threads can run the same session concurrently.
- Inputs are **bound by pointer** rather than copied whenever possible.
- The plugin can expose **host-accessible** or **device** allocators so your data can already live
  where the accelerator wants it (see the User Guide, _Device memory allocator_).
- Input tensors given by ORT are **borrowed** only for the duration of one call.

---

## 5. LLMs and the KV cache (stateful mode)

Large language models re-use a _key/value cache_ between generation steps. Turn on
`enable_causallm` and the plugin uses **`OvComputeInfoStateful`** instead of the regular compute
node. It keeps the model **stateful** inside OpenVINO so the KV cache stays on the device instead of
being passed through ORT on every token.

```mermaid
flowchart LR
    T["Token steps"] --> S["Stateful compute"]
    S <--> K["KV cache on device"]
    S --> O["Logits"]
    C["Runtime cache controls"] -.-> S
```

- Needed for **ORT GenAI** LLM pipelines.
- The model must compile as a **single** subgraph.
- Runtime controls arrive through ORT's dynamic options: `kvcache_rewind` (roll the cache back to an
  index) and `kvcache_reorder` (source/destination index lists, e.g. for beam search). A
  `workload_type` of `Efficient` / `Default` can also be set at runtime.

---

## 6. EPContext: compile once, start fast forever

Compiling a model for a GPU or especially an **NPU** can take a long time. **EPContext** lets you do
that work **once** and save the result.

```mermaid
flowchart LR
    M["model.onnx"] --> C["Compile once"]
    C --> X["EPContext ONNX + .bin"]
    X --> L["Load on later runs"]
    L --> R["Reuse compiled model"]
```

- An **EPContext node** lives in the `com.microsoft` domain and either **embeds** the blob in the
  ONNX file or **references** an external `.bin` (`embed_mode = 0`).
- References are **relative**, so ship `model_ctx.onnx` and the `.bin` **in the same folder**.
- Blobs are **specific to the device, driver and OpenVINO version** — regenerate after changing
  any of them. The `.bin` is versioned; a major format change makes old files unreadable.
- Two flavours exist: **Native** (a compiled device blob) and **OV_IR** (an OpenVINO `.xml`/`.bin` pair; requires `embed_mode = 0`).
- **AUTO** is not supported together with EPContext — compile for a specific device.

Layout of the `.bin` file (`common/ov_bin_format.h`, handled by `BinManager`):

```text
[ Header — magic "OVEP_BIN", version ]
[ BSON metadata: producer, blob table, external-weights table ]
[ padding to 64 KB ]
[ Blob 1 ]  [ padding to 64 KB ]
[ Blob 2 ]  [ padding to 64 KB ]
...
```

Related features:

- **Weightless EPContext** — blobs omit the weights and point to the model's external weights file.
- **Shared contexts** (`SharedContextManager`) — multiple sessions reuse the same compiled models and
  weights instead of duplicating them in memory.

---

## 7. Quick start

### Install (prebuilt)

```bash
pip install onnxruntime            # ORT 1.23.0 or newer, installed separately
pip install onnxruntime-ep-openvino
```

Prebuilt wheels exist for Windows x64 and Linux x86_64 (glibc 2.28+) and **bundle the OpenVINO and
TBB runtime libraries**.

### Python

```python
import onnxruntime as ort
import onnxruntime_ep_openvino as openvino_ep

# 1. Register the plugin library
ort.register_execution_provider_library("openvino_ep", openvino_ep.get_library_path())

# 2. Pick an OpenVINO device: "CPU", "GPU" (or "GPU.0"...), "NPU"
ep_name = openvino_ep.get_ep_name()          # "OpenVINOExecutionProvider"
devices = [d for d in ort.get_ep_devices()
           if d.ep_name == ep_name and d.ep_metadata.get("ov_device") == "CPU"]
if not devices:
    raise RuntimeError("No OpenVINO CPU device found")

# 3. Add it to the session options (optional provider options as a dict)
sess_options = ort.SessionOptions()
sess_options.add_provider_for_devices(devices, {})

session = ort.InferenceSession("model.onnx", sess_options=sess_options)
outputs = session.run(None, {"input": input_array})
```

### C++

```cpp
#include "onnxruntime_cxx_api.h"

Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ovep-quickstart");

// 1. Register
env.RegisterExecutionProviderLibrary(
    "OpenVINOExecutionProvider",
    ORT_TSTR("onnxruntime_providers_openvino_plugin.dll"));   // .so on Linux

// 2. Pick a device by its "ov_device" metadata
std::vector<Ort::ConstEpDevice> selected;
for (const auto& device : env.GetEpDevices()) {
  if (std::string_view(device.EpName()) == "OpenVINOExecutionProvider") {
    const char* ov_device = device.EpMetadata().GetValue("ov_device");
    if (ov_device && std::string_view(ov_device) == "CPU") { selected.push_back(device); break; }
  }
}

// 3. Add to the session options
Ort::SessionOptions session_options;
std::unordered_map<std::string, std::string> ep_options{};
session_options.AppendExecutionProvider_V2(env, selected, ep_options);

Ort::Session session(env, ORT_TSTR("model.onnx"), session_options);
```

C# users can use the NuGet package `Intel.ML.OnnxRuntime.EP.OpenVINO`.

### Generate a precompiled (EPContext) model

```python
sess_options = ort.SessionOptions()
sess_options.add_provider_for_devices(devices, {})
compiler = ort.ModelCompiler(sess_options, "model.onnx",
                             embed_compiled_data_into_model=False)   # external .bin
compiler.compile_to_file("model_ctx.onnx")
```

Then load `model_ctx.onnx` exactly like a normal model.

---

## 8. Provider options

Passed as string key/value pairs to `AppendExecutionProvider_V2` (C++) or `add_provider_for_devices` (Python).

| Option            | Value                                  | Default | What it does                                                                               |
| ----------------- | -------------------------------------- | ------- | ------------------------------------------------------------------------------------------ |
| `load_config`     | JSON string, or path to a `.json` file | `{}`    | Passes OpenVINO properties per device, e.g. `{"GPU": {"INFERENCE_PRECISION_HINT": "f16"}}` |
| `enable_causallm` | `true` / `false` / `1` / `0`           | `false` | Stateful KV-cache path for LLMs                                                            |
| `reshape_input`   | `name[dim,dim,...]`, comma-separated   | unset   | Reshape inputs at load time; ranges allowed: `input_1[1..5,2,3..4]`                        |
| `dump_subgraphs`  | directory path                         | unset   | Dump each subgraph given to OpenVINO as IR `.xml`/`.bin` (debug)                           |
| `hint_enable_gqa` | `true` / `false` / `1` / `0`           | `false` | Opt in to `com.microsoft::GroupQueryAttention` support                                     |

> **Coming from the legacy (non-plugin) OpenVINO EP?** `device_type`, `device_id` and `device_luid`
> are ignored — select the device by passing the matching `OrtEpDevice`. Options like `cache_dir`,
> `precision`, `num_of_threads`, `num_streams`, `model_priority` are also ignored — set the OpenVINO
> equivalent through `load_config`. The plugin logs a warning naming the replacement.

---

## 9. Repository map

```text
onnxruntime-ep-openvino/
├── plugin/                    Core EP implementation
│   ├── ov_factory.*             Factory: device discovery, EP + allocator creation
│   ├── ov_provider.*            EP: GetCapability, Compile, transformation pipeline
│   ├── ov_supported_ops.cc      Whitelist of ONNX ops claimed by the EP
│   ├── ov_compute.*             Compute node: InferRequestPool, binding, inference
│   ├── ov_compute_stateful.*    Compute node for LLMs with KV cache
│   ├── ov_onnx_delegate.h       Feeds ORT's OrtGraph straight into the OpenVINO ONNX frontend
│   ├── ov_ep_context*.{h,cc}    EPContext node parsing / session handling
│   ├── ov_bin_manager.*         Read/write compiled-model blobs (.bin)
│   ├── ov_shared_context.*      Share compiled models and weights across sessions
│   ├── ov_plugin_options.*      Provider-option and session-config parsing
│   ├── ov_custom_allocator.*    Device / host-accessible memory allocators
│   ├── ov_data_transfer.*       Host <-> device tensor copies
│   ├── ov_external_resource_importer.*  Import external memory (e.g. D3D12 heap, NPU)
│   ├── ov_ep_profiler.*         Per-node OpenVINO profiling into ORT's trace
│   ├── ov_onnx_dump.*           Debug dump of subgraphs
│   └── transformations/         Model transforms (e.g. weights as inputs)
├── common/                    Shared headers: error macros (ApiEntry), ORT version negotiation, .bin format
├── tests/                     GoogleTest end-to-end + ABI compatibility tests (+ testdata models)
├── packaging/                 Python wheel, C# NuGet, WinML packaging
├── tools/ovep_bin_utils/      Standalone tool for inspecting EPContext .bin files
├── cmake/                     CMake helper scripts (deps, OpenVINO, ONNX Runtime, install)
├── docs/UserGuide.md          Full user guide
├── AGENTS.md                  Architecture & coding conventions
├── CMakeLists.txt / CMakePresets.json
└── VERSION_NUMBER             Plugin version
```

---

## 10. Building from source & testing

**Requirements**

- OpenVINO **2026.4+** (archive/installer **or** `pip install openvino`)
- ONNX Runtime **1.30.0+** release archive (or a source-build install tree); set `ONNXRUNTIME_ROOT_DIR`
- Visual Studio 2022 (Windows) or GCC/Clang (Linux), CMake **3.28+**, `git-lfs`, Python 3.10+

**Linux**

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install openvino
export ONNXRUNTIME_ROOT_DIR=/path/to/onnxruntime-linux-x64-1.30.0
cmake --preset linux-x64-release
cmake --build --preset linux-x64-release --parallel
```

**Windows (Command Prompt)**

```bat
python -m venv .venv
.venv\Scripts\activate
pip install openvino
set ONNXRUNTIME_ROOT_DIR=C:\path\to\onnxruntime-win-x64-1.30.0
cmake --preset windows-x64
cmake --build --preset windows-x64 --config RelWithDebInfo --parallel
```

**Optional CMake flags**

| Flag                                        | Effect                                            |
| ------------------------------------------- | ------------------------------------------------- |
| `-DOVEP_PLUGIN_BUILD_PYTHON_WHEEL=ON`       | Also build the Python wheel                       |
| `-DOVEP_PLUGIN_USE_MSVC_STATIC_RUNTIME=OFF` | Link the dynamic CRT                              |
| `-DOVEP_PLUGIN_PRODUCTION_BUILD=ON`         | Drop the `-dev` suffix and the ONNX subgraph dump |

**Output:** `bin/windows/<config>/bin/` or `bin/linux/<config>/lib/` (plugin library plus OpenVINO/TBB runtime libraries).

**Run the tests**

```bash
# Linux
OVEP_TESTS_SKIP_UNAVAILABLE=1 ctest --test-dir build/linux-x64-release --parallel 4 --output-on-failure
```

```bat
:: Windows
set OVEP_TESTS_SKIP_UNAVAILABLE=1
ctest --test-dir build/windows -C RelWithDebInfo --parallel 4 --output-on-failure
```

By default a test **fails** when hardware it needs (GPU/NPU) is missing. Set
`OVEP_TESTS_SKIP_UNAVAILABLE=1` to **skip** those instead.

---

## 11. How errors are handled (for contributors)

ORT's plugin API is a C interface, so exceptions must never cross it. The plugin solves this in one
place — the `ApiEntry` thunk in `common/ov_utils.h`:

```mermaid
flowchart LR
    O["ORT C callback"] --> T["ApiEntry thunk"]
    T --> M["C++ method"]
    M -->|"exception"| H["Catch and log"]
    H --> S["Return OrtStatus*"]
    M -->|"status"| T
```

Rules of thumb:

- Bind callbacks with `OVEP_API_ENTRY(Class, Method)` — never hand-write a C callback or its `try/catch`.
- Don't mark bound members `noexcept` (a throw would become `std::terminate`).
- Never discard an `OrtStatus*`; propagate with `OVEP_RETURN_IF_ERROR(...)`.
- Use `OVEP_THROW` / `OVEP_ENFORCE` for invariant violations, return a status for expected failures.
- Use the OpenVINO **2.0 API** (`ov::`) only; use `PathFromUtf8` / `ToUtf8String` for file paths so
  non-ASCII paths work on Windows.

See [`AGENTS.md`](AGENTS.md) for the full conventions.

---

## 12. Troubleshooting

| Symptom                                                            | What to check                                                                                                                                            |
| ------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Library fails to load                                              | On Windows the OpenVINO/TBB DLLs must sit next to the plugin DLL (they do in the wheel and in `bin/`)                                                    |
| `get_ep_devices()` shows no OpenVINO device                        | Register the library **first**; confirm the GPU/NPU driver is installed and OpenVINO itself sees the device; restart the Python session after installing |
| Model runs but is slow / falls back to CPU                         | Unsupported ops are partitioned away — use `dump_subgraphs` and check the ORT log                                                                        |
| EPContext model fails to load (bin not found / cannot deserialize) | The `.bin` is missing, moved, or came from a different format / driver / OpenVINO version — regenerate                                                   |
| NPU compile fails on dynamic shapes                                | Bound the dimensions with `reshape_input`                                                                                                                |
| `enable_causallm` compile error                                    | The graph was split into several subgraphs; the whole model must be a single subgraph                                                                    |

For deeper debugging set `OVEP_TESTS_ORT_LOG_LEVEL=VERBOSE` (tests) or raise ORT's log level, and
check `plugin/ov_supported_ops.cc` for the failing op.

---

## 13. License

MIT License — see [LICENSE](LICENSE). Copyright (C) Intel Corporation.
Third-party software and its notices are listed in [third-party-programs.txt](third-party-programs.txt).

For the full reference (device memory allocators, importing external memory, profiling, perf testing)
see the [User Guide](docs/UserGuide.md).
