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

The `v0.1.x` product line is complete through `v0.1.6`: the CPU-backed
CUDA/NVML core foundation (milestone-0.1.0.0), local cdev and guest transport
(milestone-0.1.1.0), lifecycle and experimental vPCI presentation
(milestone-0.1.2.0), Vulkan execution backend (milestone-0.1.3.0), PyTorch CUDA
transparent compatibility foundation (milestone-0.1.4.0), native AMD 780M
zero-overhead driver and operator performance (milestone-0.1.5.0), and low-bit
quantized compute & memory-bandwidth acceleration (milestone-0.1.6.0) are
all delivered with evidence recorded beside their work items.

The current active mainline is milestone-0.1.7.0 / `v0.1.7`: Full-GPU Transparent Execution on the
Radeon 780M. It requires unmodified accelerator applications to run their complete workload on the
physical AMD Radeon 780M APU (gfx1103) through `/dev/kfd` HSA queues, with prefill and decode both
dispatching to native quantized kernels and no CPU compute path, padded-tile shortcut or
interposition bypass remaining in the chain.

The workstreams of this milestone are:
1. work-item-0.1.7.1 (Active): Native KFD HSA queue submission on the driver hot-path. Its declared
   work and evidence are delivered; formal closure belongs to Batch acceptance.
2. work-item-0.1.7.2 (Complete): GPU decode GEMV route. Every linear projection of
   stock `llama.cpp` now dispatches to the native gfx1103 kernels through the tracked KFD bridge,
   with the M<16 CPU bypass removed and each CPU fallback counted. Measured: zero CPU fallbacks,
   whole-dispatch relative error 0.18% - 0.39%, and the first greedy token equal to the CPU baseline.
3. work-item-0.1.7.3 (Active): Full-GPU end-to-end qualification of unmodified clients. Delivered: token exactness under lossless weights and rates above the pure-CPU baseline under the quantized path. Remaining: the native compatibility-layer route and the CPU-side operators (RMSNorm, elementwise, RoPE, attention), which the graph still runs on the host. It owns the
   activation-precision gap measured by work-item-0.1.7.2 — the kernels consume f16 activations, so
   logits drift about 0.2 absolute across a 28-layer decode and greedy output diverges from the f32
   CPU baseline after a few tokens — and its Exit Gate requires parity with the CPU token stream.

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
