# Repository Layout

| Field | Value |
| --- | --- |
| Status | Verified |
| Scope | Directory taxonomy, dependency direction, navigation |

Source directories express responsibility. Process and package boundaries are
separate from source ownership: an application or worker may assemble several
modules while preserving the C17 application closure.

## The three axes

- **By function**: what the code is. `contracts/`, `runtime/`, `compiler/`,
  `compute/`, `execution/`, `adapters/`, `transports/` are functional layers.
- **By deployment image**: what process or package the code ships in.
  `services/` (daemon and workers), `linux-kernel-drivers/` (Linux Kbuild modules),
  and the halves of each transport (`client/` into the application closure,
  `worker/` into the daemon) follow the load image, not the function.
- **By artifact**: `tests/` (cross-component qualification), `cmake/` `nix/`
  `toolchains/` (build), `packaging/` (release), `docs/` `agent/` (records).

`adapters/` presents application ecosystems. `execution/` owns hardware and OS
mechanisms; its C17 KFD bridge can be linked into an application, while its C++
wrappers remain worker-side. Target compilers live under `compiler/targets/`.

## Current execution paths and target layering

The current tree has two execution routes:

```text
CUDA/cuBLAS provider -> client queue/transport -> metafluxd
  -> validated PTX/Kernel IR -> CPU interpreter/JIT/AOT or Vulkan artifact
  -> validated recognized operation -> common compute entry -> AMD worker

llama.cpp -> ggml MetaFlux module -> common compute entry -> AMD math dispatch
  -> runtime execution binding -> in-process C KFD bridge -> GPU kernels
```

The compiler core depends on neutral operator records rather than the operator
registry. It proves recognized AddU32 semantics from validated IR; near-matches
continue through generic kernel execution. Both direct and worker math callers
use `compute/core/dispatch`, while `runtime/execution` coordinates borrowed
backend bindings, generation, submission and completion. `execution/` owns
device resources, code objects, queues, pinning, staging and completion-bound
reclamation. It does not depend on runtime coordination or mathematical algorithms.

The registered C++ GEMM executor can execute the supported W4 descriptor through
the same C17 compute context. Other unimplemented modes return Unsupported;
planning APIs report plans separately from actual computation. CUDA resource
copies and execution use the worker path; ggml retains the in-process C17 path.

The user-selected vocabulary and full responsibility split are defined in
[`module-layout.md`](module-layout.md): `adapters`, `runtime`, `compiler`,
`compute`, `execution`, `transports`, `services`, and `contracts`. Its target
paths and component names describe this source layout. Actual supported shapes,
ownership rules and shared execution mechanisms are described there. Formal
acceptance and integrated progress remain owned by `agent/repo-goal.json` and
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
| C17 execution binding, generation and submission/wait coordination | `runtime/execution/` |
| Neutral C17 compute calls and launch validation | `compute/core/dispatch/` |
| Neutral compute-kernel IR, passes, cache keys | `compiler/` |
| Multi-device operator acceleration engine, HAL, and targets | `compute/` |
| Ecosystem ABI presentation (CUDA, NVML, ggml) | `adapters/<ecosystem>/...` |
| PTX parsing | `compiler/frontends/ptx/` |
| Target code generation | `compiler/targets/<target>/` |
| Hardware execution and resources | `execution/<target>/...` |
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
