---
status: Current
updated: 2026-09-23
---

# MetaFlux Project

MetaFlux is a low-overhead compatibility and execution substrate for unmodified
accelerator applications. It presents familiar ecosystem interfaces while
routing managed execution through an ecosystem-neutral runtime and selectable
execution backends.

The product direction is:

- Transparent, Wine-style compatibility rather than a new required application
  API.
- Minimum initialization and steady-state overhead; warm paths avoid compiler
  frameworks, allocation, global locks, and unnecessary RPC.
- One authoritative logical-device view within each managed domain across
  compatibility providers, management interfaces, transports, and later device
  presentation; cross-vendor coexistence uses explicit loader namespaces
  (work-item-0.1.0.6) rather than merged enumeration.
- Ecosystems such as CUDA and future ROCm-facing interfaces are compatibility
  plugins; CPU, Vulkan, and later targets are execution backends.
- vPCI is presentation and transport, not the identity of the product and not a
  claim to implement a vendor-private kernel ABI. Presentation may adopt a
  synthetic vendor identity as a compatibility disguise (decision-0008); the canonical
  device identity remains the persistent MetaFlux UUID.

Product releases use standard three-part SemVer from the repository-root
[`VERSION`](../../VERSION). Delivery planning uses the related four-part
`MAJOR.MINOR.PATCH.WORK` coordinate and derived M/W/S identifiers described in
the [release and delivery identity policy](../../docs/release-versioning.md).

The `v0.1.x` product line is complete through `v0.1.7`: the CPU-backed
CUDA/NVML core foundation (milestone-0.1.0.0), local cdev and guest transport
(milestone-0.1.1.0), lifecycle and experimental vPCI presentation
(milestone-0.1.2.0), Vulkan execution backend (milestone-0.1.3.0), PyTorch CUDA
transparent compatibility foundation (milestone-0.1.4.0), native AMD 780M
zero-overhead driver and operator performance (milestone-0.1.5.0), low-bit
quantized compute & memory-bandwidth acceleration (milestone-0.1.6.0), and
full-GPU transparent execution on the Radeon 780M (milestone-0.1.7.0) are
all delivered with evidence recorded beside their work items.

The current active mainline is milestone-0.1.8.0 / `v0.1.8`: High-Throughput Serving & Macro-Fusion
Execution Pipeline. It delivers vectorized RDNA3 bit-unpacking (`v_perm_b32`), on-chip SwiGLU
macro-fusion, chained AQL queue barrier submission, and end-to-end decode throughput scaling
towards physical DDR5 bus saturation (>50 tokens/s) on the AMD Radeon 780M APU.

The workstream of this milestone is:
1. work-item-0.1.8.1 (Active): Graph macro-fusion serving, vectorized GEMV, and chained barrier dispatch.

Only a dependency-ready lane is declared in the Goal: a lane whose dependency is still unmet stays in
this plan and re-enters the Goal once its dependency is integrated.

## Execution Architecture

Execution flows through decoupled layers, and the layer that actually launches a kernel is not
always the layer the naming suggests:
- Layer 1 (Compatibility): `plugins/compat/cuda/` presents standard `libcuda.so.1` and
  `libcublas.so` C ABIs. The managed provider routes launches either in-process through the KFD
  bridge or across the daemon boundary, and the neutral `mf_gemm_descriptor_t` contract is defined
  in `contracts/operator/` but is currently populated and discarded rather than carried.
- Layer 2 (Compiler): `compiler/core/` owns Kernel IR, the artifact cache and reference helpers.
  The Kernel IR is a scalar PTX-flavored ISA: it neither expresses nor compiles the shipped GPU
  kernels, and there is no graph-transform or epilogue-fusion pass. Treat it as a verification and
  caching facility, not as the code generator for RDNA3 kernels.
- Layer 3 (Operator contracts): `operators/core/` carries the registry, tiling and scheduling
  arithmetic, and `operators/targets/amd_rdna3/` holds executor stubs that validate arguments and
  return success without computing. These are specification and planning surfaces: nothing in the
  launch path consumes them yet.
- Layer 4 (Kernel library and substrate): the kernels that actually execute are OpenCL sources in
  `plugins/backend/amd/direct/rdna3/src/*.cl`, precompiled into a gfx1103 code object and launched
  by the direct execution route in `services/metafluxd/` over `/dev/kfd` AQL ring buffers with
  user-space doorbell writes. Prefill uses double-buffered WMMA ping-pong GEMM, decode uses Split-K
  GEMV, and quantized dequantization runs in-register with W4A16/W8A16 paths.
- Performance Baseline & Non-Negotiable Law: physical AMD Radeon 780M hardware evidence proves 1.14 TB/s
  L2 crossbar punch-through, 98.3 GB/s DRAM saturation (96% bus efficiency), 13 TFLOP/s compute, 943 tokens/s
  prefill, and 100% SwiGLU DRAM elimination (documented in root `README.md`). Agents must never mistake
  unoptimized high-level dispatch bottlenecks for hardware ceilings or prematurely freeze sub-optimal performance.

Work on a kernel therefore lands in the `.cl` sources and the direct execution route unless the
objective explicitly re-homes it.

## Transitional Hooks and the Diagnostic Harness

A client reaches the substrate through the compatibility layer
(`libcuda.so.1`/`libcublas.so` from `plugins/compat/cuda/`), or directly through the repository's
own backend: `plugins/compat/llama/` builds `libggml-metaflux.so`, a ggml backend module that an
unmodified `llama.cpp` loads from its backend path, with no `LD_PRELOAD` and no interposed symbol.
That direct route is the product path for llama.cpp and carries the Qwen token stream with every
operator family on the device.

`benchmark/llama.cpp/` held an interposition harness that was a **diagnostic test vehicle only**. It
has retired: the route it existed to prototype is now the product path, so it was removed rather than
left as a second implementation.

No CPU compute may remain inside a GPU execution route: a fallback that silently computes on the CPU
while reporting GPU success masks a dead device path and is treated as a correctness defect.
