# Repository Layout

| Field | Value |
| --- | --- |
| Status | Verified |
| Scope | Directory taxonomy, dependency direction, navigation |

The tree mixes three axes on purpose; the cost is navigation, which this
document pays down. Do not flatten the axes into one.

## The three axes

- **By function**: what the code is. `contracts/`, `runtime/`, `compiler/`,
  `operators/`, `transports/` are functional layers with one directory per boundary.
- **By deployment image**: what process or package the code ships in.
  `services/` (daemon and workers), `linux-kernel-drivers/` (Linux Kbuild modules),
  and the halves of each transport (`client/` into the application closure,
  `worker/` into the daemon) follow the load image, not the function.
- **By artifact**: `tests/` (cross-component qualification), `cmake/` `nix/`
  `toolchains/` (build), `packaging/` (release), `docs/` `agent/` (records).

The plugin tree combines function and deployment: `plugins/compat/` presents
an application ecosystem (application-side, C17), `plugins/backend/` executes
(workers-side, C++20); they never link each other.

## Current execution paths and target layering

The current tree has two execution routes:

```text
CUDA/cuBLAS provider -> client queue/transport -> metafluxd
  -> PTX/Kernel IR -> CPU interpreter or target compilation
  -> optional Vulkan / native AMD execution adapters

llama.cpp -> ggml MetaFlux module -> in-process C KFD bridge -> GPU kernels
```

The compiler core does not depend on the operator registry. The ggml module
compiles the KFD bridge directly; the daemon's native AMD adapter uses backend
C++ classes. Selected AMD operator executors perform argument validation and
planning without submitting device work. The directory names and registered
interfaces therefore do not establish a mandatory compiler-to-operator chain
or a completed common execution ABI.

The user-selected target vocabulary and responsibility split are defined in
[`module-layout.md`](module-layout.md): `adapters`, `runtime`, `compiler`,
`compute`, `execution`, `transports`, `services`, and `contracts`. Its target
paths and component names become current only with their source migration.
This file continues to describe the existing checkout.

Dependency points from volatile to stable. Contracts have no implementation
dependencies. The component graph checks registered direct link edges against
role and language rules. Source copied into another target, unregistered
boundary targets and private C++ API calls require additional review; a passing
link graph alone does not prove all source boundaries are enforced.

## Where to put things

| Change | Home |
| --- | --- |
| Wire protocol, shared-memory layout, kernel UAPI, plugin ABI | `contracts/<zone>/...` |
| Neutral operator descriptors (GEMM, attention, dequant) | `contracts/operator/v1/` |
| Application-side fast path | `runtime/client/` (C17 enforced) |
| Neutral registry/runtime mechanisms | `runtime/core/` |
| Neutral compute-kernel IR, passes, cache keys | `compiler/` |
| Multi-device operator acceleration engine, HAL, and targets | `operators/` |
| Ecosystem ABI presentation (CUDA, NVML, PTX input) | `plugins/compat/<ecosystem>/...` |
| Execution target | `plugins/backend/<target>/...` |
| Transport implementation | `transports/<name>/client/` and `transports/<name>/worker/` |
| Long-lived process | `services/<name>/` |
| Linux kernel driver | `linux-kernel-drivers/<name>/` (Kbuild; companion userspace models/tests may use CMake) |
| Component-owned unit tests | `<component>/tests/` |
| Cross-component qualification | `tests/` |
| Performance and device probe executables | `tests/performance/` (one source per probe; SPIR-V and device fixtures stay component-owned under the backend's `tests/fixtures/`) |
| Performance micro-benchmarks (latency, throughput, overhead) | `benchmark/` (device-optional; correctness-gated; separate from milestone evidence harnesses in `tests/performance/`) |
| Physical device (ICD/driver) selection for the Nix toolchain | pinned Nix output ICDs, recipe in [`toolchains/README.md`](../../toolchains/README.md) |
| Research-only upstream source pointers | `references/` manifests, notes, and on-demand exact submodule gitlinks (decision-0047); never a build or release dependency |
| Workspace scratch (CMake trees, debug-kernel overlay, measurement dumps, retained work dirs) | `tmp/` under the repository root (decision-0042); gitignored except [`tmp/README.md`](../../tmp/README.md) |
| Agent project policy and owner cards | `agent/repo_project/`, with Goal, constraints, owners, risk profiles, roadmap views, and product facts |
| Agent operation contracts | `agent/repo_entry/repo_agentctl.py` defines the six public operations; `agent/repo_schemas/` defines data contracts |
| Shared Agent engine and adapters | `agent/repo_engine/`, `agent/repo_adapters/`, and `agent/repo_schemas/` |
| Current Agent operation, state, evidence, and diagnostics | Git-ignored `agent/agent_tmp/`; never product authority or tracked content |
| Installed compiler/AOT cache | `/var/cache/metaflux/compiler` and `/var/lib/metaflux/aot` (decision-0014); not workspace scratch |
| Planned-but-unimplemented component | a section in [`docs/roadmap.md`](../roadmap.md), no directory |

## Prior art

The layout mirrors `src/gallium/` in Mesa (frontends = compat plugins, drivers
= backends, winsys = transports, auxiliary = neutral core) and the
single-directory two-image split of Wine's `dlls/<name>/unix/` (transport
halves). rutabaga_gfx in crosvm is the closest deployed example of the neutral
protocol plus pluggable backends shape.
