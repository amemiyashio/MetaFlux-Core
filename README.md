# MetaFlux Core

MetaFlux Core is a compatibility and execution substrate for accelerator
applications. It provides bounded CUDA Driver, NVML and cuBLAS interfaces,
PTX compilation and CPU execution, and Vulkan compute. The product architecture
aims to connect existing accelerator applications to native execution with
minimal steady-state overhead. On AMD, a pinned llama.cpp/ggml adapter currently
exercises the native KFD path as a temporary performance validation harness.
CUDA and model workloads are supported within the qualified API, input-format,
device and application profiles.

Start with the [capability scan](docs/architecture/module-capabilities.md),
[architecture index](docs/architecture/README.md),
[module layout](docs/architecture/module-layout.md) and
[plugin design](docs/architecture/plugin-architecture.md).

## Architecture

```mermaid
flowchart TD
    CUDA[L09: CUDA / NVML / cuBLAS / cuFFT / cuSOLVER adapters] --> Client[L07: runtime/client]
    Client --> Transport[L08: transport/shm, cdev, vfio-user]
    Transport --> Service[L10: services/metafluxd + L04: storage/tiering]
    Service --> Compiler[L05: compiler/frontends, ir, targets]
    Service --> Assembly[L07: runtime/assembly]
    Compiler --> Assembly
    Plugin[Explicit backend C ABI plugin] -. host adaptation .-> Assembly
    Assembly --> Session[L07: runtime/session · L00-only]
    Session --> Compute[L06: compute/core, kernels, engines]
    Compute -. dlopen via mf_backend_api_v1 .-> HAL[L03: hal/cpu, gpu/amd-kfd, gpu/vulkan, power, binding]
    GGML[L09: adapters/ggml] --> Direct[L07: runtime/client/amd-direct]
    Direct --> Compute
    Compute --> HAL
    HAL --> OS[L02: os/ · libc-only]
    HAL --> Device[Hardware devices, queues and completion]
```

The CUDA service route is part of the product architecture and has bounded CPU
PTX/JIT/AOT qualification. Physical Vulkan component execution has its own
qualification scope. The temporary ggml validation path uses the AMD C17 host
and KFD execution, bypassing the daemon and C++ Provider selection so a real
model can exercise the native driver path directly. The reusable pieces are
device resource handling, submission, completion and their performance baselines.

For the integrated AMD path, the zero-overhead target means that steady-state
software overhead added above native submission is near zero within measurement
uncertainty under equivalent execution and completion semantics. The existing
ggml results establish a direct-path reference for the tested workloads. The
paired comparison against the integrated upper stack remains open. See the
[AMD integration target and evidence boundaries](docs/architecture/module-layout.md#amd-直连与上层接入).

| Layer | Module | Responsibility |
| --- | --- | --- |
| **L00** | [contracts](contracts/README.md) | Cross-boundary C ABI (`hal`, `operator`, `storage`, `protocol`, `shared`, `driver/linux`), `Deps = ∅` |
| **L01** | [kernel](kernel/README.md) | Ring-0 host kernel modules & virtual PCI/vroot models (`kernel/linux/{cdev,vpci,vroot,tests}`) |
| **L02** | [os](os/README.md) | Pure-C17 `libc`-only host OS primitives (`metaflux/os/{async_io,privilege}.h`, `os/linux/{privilege,uring}`) |
| **L03** | [hal](hal/README.md) | Hardware platform plugins (`cpu`, `gpu/amd-kfd`, `gpu/vulkan`, `power/amd`) and C17 `hal/binding` |
| **L04** | [storage](storage/README.md) | Tiered memory & NVMe engine (`blockio`, `kvstore/{pager,sparse,moe}`, multi-ISA `tiering`) |
| **L05** | [compiler](compiler/README.md) | PTX frontend, Kernel IR (`ir`), artifact cache, and CPU/Vulkan target codegen |
| **L06** | [compute](compute/README.md) | Mathematical planners (`core`), kernel libraries (`kernels/*`), and execution engines (`engines/*`) |
| **L07** | [runtime](runtime/README.md) | Neutral `core`, vendor-free `session`, `assembly` (plugin loader, fast dispatch), and C17 `client/` |
| **L08** | [transport](transport/README.md) | Pure IPC & remote fabric (`shm`, `cdev`, `vfio-user` split client/worker halves) |
| **L09** | [adapters](adapters/README.md) | Pure-C17 ecosystem frontends (`cuda/{driver,cublas,cufft,cusolver,nvml,passthrough}`, `ggml`) |
| **L10** | [services](services/README.md) | Long-lived host daemons (`metafluxd`, `metaflux-kvd`, `metaflux-vfio-userd`) |

Plugins attach at their owning boundary using a 2-tier double-plugin model over
`mf_backend_api_v1` + self-describing `mf_backend_descriptor_ext_v1`
(`backend_class`, `device_kind`, `target_arch`, `artifact_formats`,
`argument_format`):
- **L06 execution engine plugins (`compute/engines/`)**:
  `libmetaflux_exec_native.so` (`exec-native`, zero compile-time HAL links;
  dynamically loads L03 HALs via `METAFLUX_NATIVE_PLATFORMS`),
  `libmetaflux_exec_cuda.so` (`nvidia-cuda`, `GPU / NVIDIA_CUDA`), and
  `libmetaflux_exec_vulkan.so` / `libmetaflux_vulkan_backend.so`
  (`vulkan-portable`, `GPU / VULKAN_SPIRV`).
- **L03 hardware HAL plugins (`hal/`)**:
  `libmetaflux_platform_amd_kfd.so` (`amd-kfd`, `GPU / AMD_RDNA3`),
  `libmetaflux_platform_vulkan_uni.so` (`vulkan-uni`, `GPU / VULKAN_SPIRV`,
  pure `dlopen("libvulkan.so.1")` with Async Compute, ReBAR slab pool, BDA +
  256B push constants, Wave32 CoopMat, and 16-slot command batching), and
  `libmetaflux_platform_cpu.so` (`cpu-reference`, `CPU / GENERIC`), loadable
  either directly into `runtime::Session`, via `compute/engines/vulkan`, or
  underneath `exec-native`.
Hosts assemble plugins via `make_registry_from_plugins()` or
`METAFLUX_BACKEND_PLUGINS`. Physical NVIDIA qualification, automatic discovery
and hot upgrades remain separate work.
See the [plugin design](docs/architecture/plugin-architecture.md) and
[remaining plugin work](docs/architecture/module-capabilities.md#插件化剩余工作).

## Direct-path full-model measurements

In the November 27–28 P0–P2 RDNA3/ggml direct-path optimization waves on Radeon
780M (`gfx1103`) — introducing O(1) LDS bitmap `top_k_f32` / `top_k_f32_batch`,
WMMA16/32 Affine I6B GEMM, graph-epoch scan caching and parallel 1 MiB host
transfers — aggregate throughput on `64way-bsamp1` reached **388.82 tokens/s**
and `16way-equal` sustained **248.5–249.1 tokens/s**, with 100% SHA-256
bit-exact outputs and zero kernel spills (`TOTAL_SPILLS_OR_PRIV=0`). The
single-stream `>50 token/s` goal and paired upper-stack AMD zero-overhead
comparison remain open.

On November 19, the native KFD path on Radeon 780M delivered **43.90 aggregate
output tokens/s** for eight Qwen2.5-7B-Instruct Q4_K_M requests generating
16 to 128 tokens each, up from 42.56. All six paired runs improved, with a
median gain of 3.25%. When all eight requests generated 128 tokens, throughput
rose from **56.63 to 59.61 tokens/s** across two pairs (5.26% paired gain). Both workloads used
40-token prompts and timed the whole request group, including prefill.
The 1.5B variable-length workload gained 0.44% by paired median, with mixed
results across its three pairs. [Split I8 decode measurements](docs/performance/2026-11-19-i8-decode-study.md#无插桩服务对照)

In the November 18 attention study on Radeon 780M, Qwen2.5-7B-Instruct Q4_K_M reached **53.50 output tokens/s
at eight concurrent requests and 55.26 at sixteen** with wave-lane attention
enabled. All six matched runs gained throughput. The median paired gains were
1.45% and 1.64%, respectively, for 40-token prompts and 128-token responses.
See the [adapter instructions](adapters/ggml/README.md#enable-wave-lane-attention-on-radeon-780m)
and the [paired measurements](docs/performance/2026-11-18-qwen-history-width.md#gfx1103-注意力的-wave-内归约).

In the earlier 2026-11-18 energy comparison on the same model, the Radeon 780M
delivered **53.01 output tokens/s at 0.905 tokens/J** across eight simultaneous
requests. At sixteen requests, throughput reached 53.66 tokens/s and median
time to first content rose from 2.65 to 4.93 seconds. Energy uses the SoC power
sensor over the request window. [Measurements and public comparisons](docs/performance/2026-11-18-qwen-history-width.md#并发能效复测)

The [2026-11-10 GPU report](docs/performance/2026-11-10-gpu-midsize.md)
records the delivered Radeon 780M / gfx1103 result for Qwen2.5-7B-Instruct
Q4_K_M, with pinned llama.cpp revision
`b29c606e28a01b1bc8c1351026a0fa6e616bf6c4`.
Both sides use the same attention stability repair; their W4 M16–31 dispatch
differs. Results below are three alternating baseline/candidate pairs per load.

| Concurrent requests | Repaired control, token/s | Candidate, token/s | Median paired speed ratio |
| ---: | ---: | ---: | ---: |
| 1 | 15.290 | 15.287 | 0.99933 |
| 4 | 44.425 | 44.385 | 0.99927 |
| 8 | 48.131 | 48.064 | 0.99939 |
| 16 | 21.158 | 50.334 | 2.37982 |

Single-request numbers measure decode; concurrent numbers measure total
throughput including prefill. Inputs contain 40 tokens and each request generates
128 tokens. Sixteen-request capacity is 256 tokens per slot, so these results
do not qualify long-context serving. The recipe uses one CPU thread, W4 GPU
compute, synchronous execution and disabled attention audit scans.

At sixteen requests, candidate GPU busy averages 92.80–93.20% and process CPU
usage is about 1.02 core equivalents. Busy time is not effective FLOP utilization
or proof of a hardware ceiling. Core model mathematics ran on GPU in the
recorded route; CPU work still includes GET_ROWS, client scheduling, sampling,
submission/waiting and output handling.

Validation includes 8,687 scored tokens with PPL/CPU-reference ratio 0.993184614,
complete logits comparisons, independent CPU operator references, 38,400
attention stability executions and 250 checked generation requests.
The report preserves the rejected v1 run and reproduced old-kernel NaNs.
The retained **single-stream >50 token/s goal remains open**; aggregate
sixteen-request throughput does not close it.

Historical operator and logical-bandwidth measurements are documented in the
[system baseline](docs/performance/2026-11-09-system-baseline.md).
Kernel TFLOP/s, cache-equivalent bandwidth and matrix-only prefill estimates
remain separate from full-model generation and physical DRAM traffic.

The [GPU draft experiment](docs/performance/2026-11-18-gpu-draft.md) separately
measures a Vulkan draft model paired with the native MetaFlux target. Its gains
apply to the tested inference configuration and measure a different effect from
the overhead of connecting the upper stack to native execution.

## Build and contribute

Start with the
[Agent entry guide](.agent/repo-readme.md) and
[project-specific guide](.agent/repo_project/repo-readme.md).
Use the repository hook and pinned Nix environment:

```sh
python3 -B .agent/repo_entry/repo_write_hook.py -- git config core.hooksPath .githooks
python3 -B .agent/repo_entry/repo_write_hook.py -- \
  nix develop . --ignore-environment --keep HOME --keep USER --command cmake --preset dev
python3 -B .agent/repo_entry/repo_write_hook.py -- \
  nix develop . --ignore-environment --keep HOME --keep USER --command cmake --build --preset dev
python3 -B .agent/repo_entry/repo_write_hook.py -- \
  nix develop . --ignore-environment --keep HOME --keep USER --command ctest --preset dev
```

For daily single-device workflows (diagnostics, builds, tests, layer graph,
SyncVal, daemon control, NVMe checks, benchmarks, and Nix hygiene), the
unified pure-stdlib CLI in [scripts/README.md](scripts/README.md) wraps these
commands:

```sh
./scripts/metaflux doctor --quick
./scripts/metaflux status
./scripts/metaflux --dry-run build all
./scripts/metaflux test cli
```

These are development build/test commands. Formal product acceptance runs
through Harness `run --repo-execute` and parent `settle` under the approved
environment and live task context.

Nix pins tools; CMake, Ninja and CTest own build and tests; Clang/LLD compile
userspace. Presets write below `tmp/build/<preset>`. Use the `vulkan` Nix profile
and CMake preset for Vulkan, or the `rocm` profile and
[ggml build recipe](adapters/ggml/README.md) for the measured AMD route.
[Generic Linux releases](tools/build-generic-release.sh) select a target SDK;
kernel drivers use the target kernel's Kbuild separately.

## Status and evidence

[Goal](.agent/repo-goal.json) owns product objectives and accepted progress.
The [plan](.agent/repo_project/repo-plan.json) orchestrates tasks;
ignored evidence and delivery receipts live under `.agent/agent_tmp/`.
Generated builds, models and raw measurements live under [tmp](tmp/README.md).
Git history retains previous source and documentation.

The [capability scan](docs/architecture/module-capabilities.md) distinguishes
working bounded routes from planning interfaces, experimental passthrough,
unfinished dynamic packages and pending VFIO/PCI/vroot deployment qualification.
The [PyTorch roadmap](.agent/repo_project/repo_roadmap/repo-readme.md) and
[product facts](.agent/repo_project/repo-product-facts.md) define that separate
application profile. [Research references](references/README.md) are pinned
on-demand source links, not ordinary build dependencies.
