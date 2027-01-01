# MetaFlux Core

**English** | [简体中文](docs/i18n/README.zh-CN.md) | [繁體中文](docs/i18n/README.zh-TW.md) | [日本語](docs/i18n/README.ja.md) | [한국어](docs/i18n/README.ko.md) | [Deutsch](docs/i18n/README.de.md) | [Français](docs/i18n/README.fr.md) | [Español](docs/i18n/README.es.md) | [Русский](docs/i18n/README.ru.md)

> **A general-purpose foundation for compute compatibility and execution**\
> A stable C ABI lets applications run across hardware platforms. The focus is high single-node throughput and storage oversubscription across three tiers (`L1 ↔ L2 ↔ NVMe`).

[v0.1.0](VERSION) · [Quickstart](#quickstart) · [Execution paths and compatibility](#execution-paths-and-compatibility) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [Milestones](#milestones-and-progress) · [Documentation](docs/README.md) · [MITNC-1.1](https://github.com/the-shop/mitnc/blob/main/LICENSE)

MetaFlux Core is designed for **heterogeneous computing across multiple devices, vendors and architectures**. It decouples application interfaces from hardware backends so PyTorch and `llama.cpp` can keep using CUDA and `ggml`, respectively. The goal is to run supported operations on CPUs, integrated GPUs and discrete GPUs with the same application code and minimal runtime overhead.

The native execution engine dynamically loads multiple hardware plugins through a stable C ABI and lists their devices together. The [multi-device integration test](tests/architecture/session_native_exec.cpp) submits work to both a CPU and an AMD RDNA 3 GPU in one session and checks the results on each device. Vulkan-Uni has also been tested on a Radeon 780M. The [plugin interface](docs/architecture/plugin-architecture.md) allows for future ARM64, RISC-V, FPGA and NPU backends.

When model weights and KV caches exceed available GPU memory, the storage engine migrates and prefetches data on demand across **GPU buffers, host memory and NVMe**. This tiered design aims to make full use of compute resources and bandwidth at each tier to maximize end-to-end throughput.

## Quickstart

The provider tests run on x86-64 Linux. Install Nix with `nix-command` and `flakes` enabled, then open the development shell from the repository root.

```sh
nix develop .
```

Build and test the provider inside the development shell.

```sh
cmake --preset provider -DMETAFLUX_NVIDIA_HEADER_DIR="$METAFLUX_NVIDIA_HEADER_DIR"
cmake --build --preset provider --parallel 4
ctest --preset provider -R 'provider[.]cuda' --no-tests=error
```

Build artifacts are in `tmp/build/provider/`. Check that CTest found tests and reports `100% tests passed`. These tests cover library loading, exported symbols and selected CUDA API behavior. Run the backend tests separately to verify GPU execution.

## Execution paths and compatibility

| Application | How it runs | Tested scope |
| --- | --- | --- |
| [PyTorch / CUDA](adapters/cuda/README.md) | The CUDA adapter sends requests over IPC to `metafluxd`. The runtime selects a backend. | Stock PyTorch `2.11.0+cu126` passed 19 end-to-end inference and training tests on Vulkan. |
| [llama.cpp / ggml](adapters/ggml/README.md) | `ggml` calls AMD or Vulkan in the application process, without `metafluxd`. | Qwen2.5 inference on Radeon 780M. GPU execution depends on the operator, tensor shape, data type and memory layout. |

The symbol manifests mark 161 of 200 [CUDA Driver](adapters/cuda/driver/symbols.def) entries and 50 of 131 [NVML](adapters/cuda/nvml/symbols.def) entries as implemented. The remaining entries are stubs. Support for cuDNN, Triton and `torch.compile` (Inductor) is incomplete. [Compatibility details](docs/architecture/module-capabilities.md)

## Architecture

![MetaFlux Core architecture showing the managed CUDA and direct ggml paths, compute engines, hardware plugins and tiered storage](docs/architecture/metaflux-core.png)

Arrows show runtime calls. `L00` through `L10` identify source layers. The storage tiers `L1`, `L2` and `L3` refer to the GPU buffer pool, host memory and NVMe, respectively.

The runtime loads hardware plugins through a versioned C ABI. The compiler lowers supported PTX to Kernel IR and generates code for CPU or Vulkan. Execution engines and hardware plugins can evolve independently.

| Layer | Directory | Responsibility |
| --- | --- | --- |
| **L00** | [contracts](contracts/README.md) | Versioned cross-boundary C ABI (`hal`, `operator`, `storage`, `protocol`, `shared`, `driver/linux`), `Deps = ∅` |
| **L01** | [kernel](kernel/README.md) | Ring-0 host kernel modules & virtual PCI/vroot models (`kernel/linux/{cdev,vpci,vroot,tests}`) |
| **L02** | [os](os/README.md) | Pure-C17 `libc`-only host OS primitives (`metaflux/os/{async_io,privilege}.h`, `os/linux/{privilege,uring}`) |
| **L03** | [hal](hal/README.md) | Hardware platform plugins (`cpu`, `gpu/amd-kfd`, `gpu/vulkan`, `power/amd`) and pure-C17 `hal/binding` |
| **L04** | [storage](storage/README.md) | Tiered memory & NVMe engine (`blockio`, `kvstore/{pager,sparse,moe}`, multi-ISA `tiering` codec & spiller) |
| **L05** | [compiler](compiler/README.md) | PTX frontend, Kernel IR (`ir`), persistent artifact cache, and CPU/Vulkan SPIR-V target codegen |
| **L06** | [compute](compute/README.md) | Math planners (`core`), kernel libraries (`kernels/*`), and execution engines (`engines/{native,vulkan,amd-rdna3,cuda}`) |
| **L07** | [runtime](runtime/README.md) | Neutral `core`, vendor-free `session`, `assembly` (plugin loader & fast dispatch), and pure-C17 `client/` |
| **L08** | [transport](transport/README.md) | Pure IPC & remote fabric (`shm`, `cdev`, `vfio-user`, split into `client/` and `worker/`) |
| **L09** | [adapters](adapters/README.md) | Pure-C17 ecosystem frontends (`cuda/{driver,cublas,cufft,cusolver,nvml,passthrough}`, `ggml`) |
| **L10** | [services](services/README.md) | Long-lived host daemons (`metafluxd`, `metaflux-kvd`, `metaflux-vfio-userd`; forbidden from linking `L06`/`L09`) |

## Benchmarks

**Test system** · AMD Ryzen 7 H 255 · Radeon 780M (`gfx1103`) · 30 GiB RAM · WD_BLACK SN7100 1 TB

| Workload | Configuration | Measured result |
| --- | --- | --- |
| Qwen2.5-7B | Single RAG request, speculative decoding with Qwen2.5-0.5B | `54.35 tok/s` |
| Qwen2.5-7B | Aggregate across 64 concurrent requests | `388.82 tok/s` |
| ResNet-50 | Total for four 3×3 FP16 convolutions | `2.843 ms` |
| 32 GiB · NVMe | Standalone run, third pass | `7.791 GB/s` |
| 80 GiB · NVMe | Cold load | `6.06 GB/s` |
| 80 GiB · NVMe | Third pass | `7.206 GB/s` |

Storage throughput counts the data processed by the workload. Compression changes how many bytes the drive reads. Single-stream and aggregate generation rates come from different configurations. See the [model results](docs/architecture/module-capabilities.md) and [kernel and storage measurements](docs/performance/2026-12-10-kv-nvme-e2e-serving.md).

## Milestones and progress

Current work focuses on **PyTorch compatibility (M4)** and **single-node throughput (M5)**. Batch 221 has passed verification. Batch 222 is next. The table summarizes [roadmap progress](docs/roadmap.md) and [target versions](docs/release-versioning.md).

| Milestone | Release Line | Core Scope & Deliverables | Status | Adaptation Progress |
| --- | --- | --- | --- | --- |
| **M1 — Foundation & Core ABI** | `v0.1.0` | Versioned `L00` C ABI, pure-C17 CUDA/cuBLAS/NVML providers, CPU Kernel IR `interpreter`/`jit`/`aot`, `metafluxd` memfd transport, packaging for `nixos`/`deb`/`rpm`/`tar` | **Completed** | `100%` — pure-C17 `libcuda.so.1` closure & `v0.1.0` foundation verified |
| **M2 — Transport, Kernel & Lifecycle** | `v0.1.1` – `v0.1.2` | Local `cdev` & guest `vfio-user` transports, generation/epoch lifecycle model, Ring-0 `cdev`/`vpci`/`vroot` kernel modules | **Mostly Completed** | `90%` — lifecycle model & local transports verified · production `vfio-userd` assembly open |
| **M3 — Vulkan Execution & 11-Layer Convergence** | `v0.1.3` | Strict 11-layer DAG `L00 → L10`, 2-tier self-describing plugin ABI `mf_backend_api_v1`, MLIR → SPIR-V 1.6 zero-spill compiler, `L02 os/` & `L03 hal/` split | **Completed** | `100%` — `check-component-graph` `3/3`, zero static Vulkan/HSA in `metafluxd`, `249` zero-spill SPIR-V kernels |
| **M4 — Stock PyTorch CUDA-on-Vulkan E2E** | `v0.1.4` | Unmodified Stock PyTorch `2.11.0+cu126` inference & training: eager, CUDA Graph, Transformer, GPT-2/Llama, AMP FP16/BF16, SDPA/GQA, direct CoopMat Conv2D | **In Progress** | `85%` — `19/19` E2E tests with `0` CPU fallback, SyncVal `3/3` incl. Conv2D, `161/200` CUDA & `50/131` NVML symbols · `cuDNN`/Inductor/remaining stubs open |
| **M5 — Single-Device Throughput Optimization & 3-Tier NVMe Engine** | `v0.1.5` | Throughput tuning for native AMD RDNA3 `gfx1103` and Vulkan-Uni, rate-first `L1 ↔ L2 ↔ NVMe` `io_uring` tiering, parallel codec/spiller, unified `./scripts/metaflux` CLI | **In Progress** | `85%` — `32 GiB` Pass 3 `7.791 GB/s`, `80 GiB` Pass 2–3 `7.19–7.21 GB/s`, `Qwen2.5-7B` `54.35 / 253.1 / 388.8 tok/s`, CLI `39/39` tests · Batch 222 `#244..#249` & `soak` next |
| **M6 — Stability, Packaging Matrix & Release Readiness** | `v0.1.6` / `v0.1.8` | Full 19-workload SyncVal, 4–24h mixed `soak` & pSLC-fold resilience, reproducible package/VM matrix, long-running 30B+ MoE serving | **Planned** | `20%` — `soak` CLI & packaging pipeline ready · `v0.1.8` deferred pending full readiness & explicit sign-off |
| **M7 — Multi-Vendor & Heterogeneous Expansion** | `v0.1.9+` / `v0.2` | Discrete AMD, Intel/NVIDIA physical Vulkan matrix, ARM/RISC-V/FPGA/NPU HAL plugins via stable C ABI, broader ecosystem frontends | **Planned** | `10%` — plugin ABI & neutral `L00–L07` boundaries frozen · multi-vendor physical matrix open |

## Development and contributions

If you find MetaFlux Core useful, consider giving it a star on GitHub. We welcome pull requests for bug fixes, new features and documentation improvements.

When submitting a change, include the affected execution path, reproduction steps and test results. For performance changes, report hardware, drivers, input sizes and a baseline measured on the same system.

[Source layout](docs/architecture/repo-layout.md) · [Plugin API](docs/architecture/plugin-architecture.md) · [Testing](tests/README.md) · [Developer tools](tools/README.md)

[Roadmap](docs/roadmap.md) · [Packaging and deployment](packaging/README.md) · [Versioning](docs/release-versioning.md) · [Research references](references/README.md)

## Open-Source Acknowledgments

The following projects provide development tools, compatibility targets and algorithm design references for MetaFlux Core.

| Project | Role / Reference |
| --- | --- |
| [DeepSeek FlashMLA](https://github.com/deepseek-ai/FlashMLA) | Design reference for efficient Multi-head Latent Attention (MLA) decoding and paged KV-cache kernels |
| [MiniMax MFlashKV](https://github.com/MiniMax-AI/MFlashKV) | Design reference for sparse attention (MSA2) and asynchronous 4 KiB NVMe-backed KV-cache tiering co-design |
| [FlashAttention](https://github.com/Dao-AILab/flash-attention) | Design reference for IO-aware tiled exact attention algorithms |
| [PyTorch](https://github.com/pytorch/pytorch) | Primary compute and CUDA compatibility target ecosystem (`2.11.0+cu126`) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) · [ggml](https://github.com/ggml-org/ggml) | Inference frontend, cross-platform tensor runtime, and quantization ecosystem |
| [LLVM / MLIR](https://github.com/llvm/llvm-project) | Compiler infrastructure, MLIR dialect stack, and CPU code generation toolchain |
| [Khronos Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) · [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) | Portable GPU compute headers, validation tooling, and SPIR-V ecosystem |
| [Mesa / RADV](https://gitlab.freedesktop.org/mesa/mesa) | Open-source Vulkan driver (`gfx1103` / PHOENIX) and layered driver architecture prior art |
| [Nix / Nixpkgs](https://github.com/NixOS/nixpkgs) | Reproducible build environment and pinned toolchain packaging |

## License

MetaFlux Core is distributed under the [MIT + No Capture License (MITNC-1.1)](https://github.com/the-shop/mitnc/blob/main/LICENSE). Materials with separate licenses retain their own terms.

The source code is publicly available. Section 2 defines exclusions based on conduct. Users outside those exclusions may use, modify, redistribute and sell the work under the license terms.

## Acknowledgments

Presented by **Funcity Mushroom Robot Team**.

Special thanks to my manager for giving me “20% time” to explore my own ideas and for setting aside an R&D budget for the MetaFlux Core project.

Thanks also to Google DeepMind, DeepSeek, MiniMax, and Z.ai for their technical support.

## Contact

For questions or feedback about MetaFlux Core, email <siliconwanderer@icloud.com>.
