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

## Layering Architecture and Dependency Direction

Execution and lowering flow vertically through four decoupled layers:

```text
[Layer 1: Application / Compatibility Layer]
  PyTorch / CUDA Driver ABI / cuBLAS / NVML (plugins/compat/cuda/)
  - Exposes standard ecosystem C ABI
  - Populates neutral operator descriptors (mf_gemm_descriptor_t, etc.)
                   │
                   ▼
[Layer 2: Universal Compiler / MLIR Transformation Layer]
  MLIR Passes / Dialect Lowering / Kernel IR (compiler/core/, plugins/backend/*/compiler/)
  - Generality, graph transformations, and dynamic epilogue fusion
  - Targets either generic JIT/AOT code generation or accelerated operator dispatch
                   │
                   ▼
[Layer 3: Unified Multi-Device Operator Acceleration Engine]
  Operator Engine (operators/core/, operators/hal/, operators/targets/)
  - Abstract multi-device registry (OperatorRegistry: CPU, AMD RDNA3, Vulkan)
  - Balanced Stripe tiling planner (e.g. [7,7,6,6,6] DDR5 conflict elimination)
  - Bare-metal micro-kernels (WMMA GEMM, DPP GQA PagedAttention, W4A16/W8A16 Dequant)
                   │
                   ▼
[Layer 4: Hardware Driver Substrate]
  Low-Level Execution Substrate (plugins/backend/amd/direct/rdna3/, plugins/backend/cpu/runtime/)
  - Pure low-level hardware communication: KFD direct IOCTL, AQL user queues, doorbells
  - CPU worker thread pools, NUMA placement, memory mapping
                   │
                   ▼
[Silicon Hardware]
  AMD Radeon 780M (gfx1103) APU / Host x86_64 CPU / Vulkan Compute
```

Dependency points from volatile to stable. Contracts have no dependencies.

Machine checks: every boundary target registers with the component graph
(`cmake/MetaFluxComponentGraph.cmake`), and `tools/check-component-graph.py`
fails the build on any edge outside the role whitelist, any C-to-CXX link, or
any client-side link into the daemon. Provider ELF gates and cross-component
qualification remain under `tests/`; Nix only provides their fixed tools.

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
