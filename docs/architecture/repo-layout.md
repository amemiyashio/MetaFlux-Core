# Repository Layout

| Field | Value |
| --- | --- |
| Status | Source layout; convergence acceptance is recorded in Goal |
| Scope | Directory taxonomy, dependency direction, navigation |

Source directories express responsibility. Process and package boundaries are
separate from source ownership: an application or worker may assemble several
modules while preserving the C17 application closure.

## The three axes

- **By function**: what the code is. `contracts/`, `platform/`, `execution/`,
  `runtime/`, `compiler/`, `compute/`, `adapters/`, `transports/` are functional layers.
- **By deployment image**: what process or package the code ships in.
  `services/` (daemon and workers), `linux-kernel-drivers/` (Linux Kbuild modules),
  and the halves of each transport (`client/` into the application closure,
  `worker/` into the daemon) follow the load image, not the function.
- **By artifact**: `tests/` (cross-component qualification), `cmake/` `nix/`
  `toolchains/` (build), `packaging/` (release), `docs/` `.agent/` (records).

`adapters/` presents application ecosystems. `platform/` owns hardware-specific
platform plugins and OS/hardware HALs (`cpu`, `gpu/amd-kfd`, `vulkan-uni`,
extensible to ARM/RISC-V/FPGA/NPU); its C17 KFD bridge can be linked into an
application, while its C++ platform wrappers export `mf_backend_api_v1`.
`execution/` owns execution-model engines (`native`, `cuda`, `vulkan`);
`execution/native` loads `platform/*.so` dynamically with zero compile-time
platform coupling, and `execution/vulkan` delegates its `mf_backend_api_v1`
plugin execution to `platform/vulkan-uni`. Target compilers live under
`compiler/targets/`.

## Product execution and direct-path validation

The product compatibility path and the temporary full-model validation harness
assemble functional owners for different purposes.

```text
Product compatibility path
CUDA/cuBLAS provider -> runtime client queue -> transport -> metafluxd
  -> compiler frontend / CPU artifact cache -> runtime/session
  -> compute math selection or generic CPU/Vulkan executable -> execution

Temporary AMD native execution validation
llama.cpp -> ggml adapter -> runtime/targets/amd context -> compute math
  -> runtime/execution submit/wait -> C17 KFD execution owner
```

RuntimeSession owns neutral provider selection, argument normalization and call lifetime.
RuntimeAssembly composes compiler/compute/execution implementations and independent native
owners. Services explicitly request that assembly and retain protocol, access and CPU
compilation/cache policy. RuntimePluginLoader owns explicit backend-library loading through
the existing C ABI; live instances retain the library. CPU artifacts supplied by the service
are retained by prepared calls. The direct C17 host remains separate and supplies the
mathematical code object as opaque bytes to KFD execution.
See [plugin-architecture.md](plugin-architecture.md) for extension and lifetime contracts.

`contracts/operator` identifies mathematical operations separately from native,
descriptor and prepared argument forms. Deployment tags and launch grids stay
out of this contract. Target-private preparation retains supported native
operator geometry. The compiler proves recognized AddU32 semantics from IR;
near-matches continue through generic interpreter/JIT/AOT or Vulkan artifacts.

The registered C++ GEMM and FlashAttention executors can execute the supported
W4/Affine GEMM and causal GQA128 FlashAttention descriptors through the same
C17 compute context. Other unimplemented modes return Unsupported;
planning APIs report plans separately from actual computation. CUDA resource
copies and execution use the worker path; ggml retains the in-process C17 path.

The C17 harness gives real-model context to native driver microbenchmarks. The
integration target is to make native AMD device resource, queue and completion
mechanisms available to the upper stack with near-zero added steady-state
software overhead. This comparison still needs a paired integrated workload.
See [AMD integration and evidence](module-layout.md#amd-直连与上层接入).

The user-selected vocabulary and full responsibility split are defined in
[`module-layout.md`](module-layout.md): `adapters`, `runtime`, `compiler`,
`compute`, `execution`, `transports`, `services`, and `contracts`. Its target
paths and component names describe this source layout. Actual supported shapes,
ownership rules and shared execution mechanisms are described there. Formal
acceptance and integrated progress remain owned by `.agent/repo-goal.json` and
the existing task lifecycle.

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
| Neutral session, provider matching and call/result lifetime | `runtime/session/` |
| Native host assembly and explicit backend plugin loading | `runtime/assembly/` |
| Direct C17 AMD context assembly and code artifact composition | `runtime/targets/amd/` |
| C17 execution binding, generation and submission/wait coordination | `runtime/execution/` |
| Neutral C17 compute calls and launch validation | `compute/core/dispatch/` |
| Neutral compute-kernel IR, passes, cache keys | `compiler/` |
| Multi-device operator acceleration engine, HAL, and targets | `compute/` |
| Ecosystem ABI presentation (CUDA, NVML, ggml) | `adapters/<ecosystem>/...` |
| PTX parsing | `compiler/frontends/ptx/` |
| Target code generation | `compiler/targets/<target>/` |
| Execution model engine (`native`, `cuda`, `vulkan`) | `execution/<model>/...` |
| Hardware platform plugin (CPU, GPU, FPGA, NPU) | `platform/<kind>/<target>/...` |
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
| Agent project policy and owner cards | `.agent/repo_project/`, with Goal, constraints, owners, risk profiles, roadmap views, and product facts |
| Agent operation contracts | `.agent/repo_entry/repo_agentctl.py` defines the six public operations; `.agent/repo_schemas/` defines data contracts |
| Shared Agent engine and adapters | `.agent/repo_engine/`, `.agent/repo_adapters/`, and `.agent/repo_schemas/` |
| Current Agent operation, state, evidence, and diagnostics | Git-ignored `.agent/agent_tmp/`; never product authority or tracked content |
| Installed compiler/AOT cache | `/var/cache/metaflux/compiler` and `/var/lib/metaflux/aot` (decision-0014); not workspace scratch |
| Planned-but-unimplemented component | a section in [`docs/roadmap.md`](../roadmap.md), no directory |

## Prior art

The layout mirrors `src/gallium/` in Mesa (frontends = compat plugins, drivers
= backends, winsys = transports, auxiliary = neutral core) and the
single-directory two-image split of Wine's `dlls/<name>/unix/` (transport
halves). rutabaga_gfx in crosvm is the closest deployed example of the neutral
protocol plus pluggable backends shape.
