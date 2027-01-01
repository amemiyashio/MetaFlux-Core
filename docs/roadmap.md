# Roadmap & Milestones

The current objective and plan are authoritative in the internal goal record.
That record separates the product release gate, product initiative, executable
work items, and epoch/batch/task execution state. Concise roadmap views and
owner cards identify source homes. No second progress ledger is maintained here.

## Milestone & Iteration Status

> Active focus: **M4 / M5** — Batch 221 verified, Batch 222 next. Product release rules live in [release-versioning.md](release-versioning.md).

| Milestone | Release Line | Core Scope & Deliverables | Status | Adaptation Progress |
| --- | --- | --- | --- | --- |
| **M1 — Foundation & Core ABI** | `v0.1.0` | Versioned `L00` C ABI, pure-C17 CUDA/cuBLAS/NVML providers, CPU Kernel IR `interpreter`/`jit`/`aot`, `metafluxd` memfd transport, packaging for `nixos`/`deb`/`rpm`/`tar` | **Completed** | `100%` — pure-C17 `libcuda.so.1` closure & `v0.1.0` foundation verified |
| **M2 — Transport, Kernel & Lifecycle** | `v0.1.1` – `v0.1.2` | Local `cdev` & guest `vfio-user` transports, generation/epoch lifecycle model, Ring-0 `cdev`/`vpci`/`vroot` kernel modules | **Mostly Completed** | `90%` — lifecycle model & local transports verified; production `vfio-userd` assembly open |
| **M3 — Vulkan Execution & 11-Layer Convergence** | `v0.1.3` | Strict 11-layer DAG `L00 → L10`, 2-tier self-describing plugin ABI `mf_backend_api_v1`, MLIR → SPIR-V 1.6 zero-spill compiler, `L02 os/` & `L03 hal/` split | **Completed** | `100%` — `check-component-graph` `3/3`, zero static Vulkan/HSA in `metafluxd`, `249` zero-spill SPIR-V kernels |
| **M4 — Stock PyTorch CUDA-on-Vulkan E2E** | `v0.1.4` | Unmodified Stock PyTorch `2.11.0+cu126` inference & training: eager, CUDA Graph, Transformer, GPT-2/Llama, AMP FP16/BF16, SDPA/GQA, direct CoopMat Conv2D | **In Progress** | `85%` — `19/19` E2E tests with `0` CPU fallback, SyncVal `3/3` incl. Conv2D, implementations for `161/200` CUDA Driver and `50/131` NVML symbol entries; `cuDNN`/Inductor/remaining stubs open |
| **M5 — Single-Device Peak Compute & 3-Tier NVMe Engine** | `v0.1.5` | Native AMD RDNA3 `gfx1103` & Vulkan-Uni peak throughput, rate-first `L1 ↔ L2 ↔ NVMe` `io_uring` tiering, parallel codec/spiller, unified `./scripts/metaflux` CLI | **In Progress** | `85%` — `32 GiB` Pass 3 `7.791 GB/s`, `80 GiB` Pass 2–3 `7.19–7.21 GB/s`, `Qwen2.5-7B` `54.35 / 253.1 / 388.8 tok/s`, CLI `39/39` tests; Batch 222 `#244..#249` & `soak` next |
| **M6 — Stability, Packaging Matrix & Release Readiness** | `v0.1.6` / `v0.1.8` | Full 19-workload SyncVal, 4–24h mixed `soak` & pSLC-fold resilience, reproducible package/VM matrix, long-running 30B+ MoE serving | **Planned** | `20%` — `soak` CLI & packaging pipeline ready; `v0.1.8` deferred pending full readiness & explicit sign-off |
| **M7 — Multi-Vendor & Heterogeneous Expansion** | `v0.1.9+` / `v0.2` | Discrete AMD, Intel/NVIDIA physical Vulkan matrix, ARM/RISC-V/FPGA/NPU HAL plugins via stable C ABI, broader ecosystem frontends | **Planned** | `10%` — plugin ABI & neutral `L00–L07` boundaries frozen; multi-vendor physical matrix open |

The retained `work-item-high-throughput-serving-0001` belongs to
`initiative-high-throughput-serving` and targets deferred release `v0.1.8`.
Release entry and current initiative status are recorded in Goal.

## AMD native execution integration

Native KFD/HSA execution is the AMD device foundation for the upper MetaFlux
stack. Driver probes establish resource and submission cost, and the temporary
ggml harness measures what that path delivers under real inference. The
integrated path aims to preserve that performance by keeping repeat submission
and completion close to the native baseline. See the
[integration design and evidence boundaries](architecture/module-layout.md#amd-直连与上层接入).

### Managed AMD submission wake-up

A hot memfd session waits briefly on its submission ring after handling a request.
On Radeon 780M this reduced synchronized CUDA AddU32 completion from about 2.12 ms
to 54–56 μs, with a paired 45 μs overhead over the native worker. A first request
after the session has returned to the idle control-socket poll can still encounter
the 2 ms timeout. Idle wake and attribution of the remaining hot-path overhead
are open. See the [paired measurements](performance/2026-11-18-amd-managed.md).

## Compatibility Route

milestone-0.2.0.0 reuses the established component boundaries while making the
stock client the observable goal. This diagram is the target qualification
path; the compatibility and backend owner cards own current implementation
and remaining qualification:

```text
references/catalog/pytorch/pytorch-v2.11.0.json
  -> exact on-demand PyTorch v2.11.0 gitlink readiness
  -> lane-stock-pytorch-cuda-baseline

stock PyTorch 2.11.0+cu126 normal torch.cuda path
  -> import -> driver enumeration -> runtime copy -> artifact intake -> eager add
  -> adapters/cuda provider and profile translation
  -> versioned ecosystem-neutral client request
  -> services/metafluxd private compiler-worker mode
  -> compiler/core canonical Kernel IR
       |-> compiler/targets/cpu MLIR -> LLVM -> PIC ELF
       `-> compiler/targets/vulkan MLIR -> SPIR-V
```

The first lane must correlate eager add with daemon submission and CPU-backend
completion; provider-local tensor arithmetic is not acceptance evidence. The
reference entry is an on-demand research prerequisite only and is not
a product, build, qualification, or release input. The
two target branches are independent after canonical Kernel IR, and Vulkan never
routes through LLVM IR. MLIR remains inside compiler-worker and backend compiler
components, and no MLIR, CUDA, PyTorch, LLVM, or Vulkan type crosses the neutral
protocol or backend C ABI. A general cubin/SASS compiler, framework-specific
backend, or separate compiler service is not implied by this route. New
component homes are added only after a milestone allocates work that cannot fit
an existing owner.

## Kernel Compatibility Shims

`linux-kernel-drivers/compat/` is a future source home, created when a supported target kernel
requires a real API shim. Until then, keep the requirement in the transport
owner card
without a placeholder directory or a claim of implemented shim coverage.
