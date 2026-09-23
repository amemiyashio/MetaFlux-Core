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

The current active mainline is milestone-0.1.7.0 / `v0.1.7`: Native CUDA Driver &
Quantized Operator Full Integration. It achieves transparent, unmodified
accelerator execution by connecting the native CUDA compatibility layer
(`plugins/compat/cuda/` providing `libcuda.so.1` and `libcublas.so`) directly to
the physical AMD Radeon 780M APU (gfx1103) hardware-accelerated quantized
compute substrate over `/dev/kfd` HSA ring queues, automatically activating
on-chip W4A16/W8A16 dequantization without application-level modification or
ad-hoc `LD_PRELOAD`.

The active workstreams are:
1. work-item-0.1.7.1 (Active): Native KFD HSA queue submission on CUDA Driver
   API hot-path (`cuLaunchKernel` zero-syscall MMIO doorbell dispatch).
2. work-item-0.1.7.2 (Queued): cuBLAS/cuBLASLt descriptor translation to native
   quantized kernels (Prefill WMMA vs. Decode Split-K DPP GEMV routing).
3. work-item-0.1.7.3 (Queued): Unmodified PyTorch & llama.cpp (with standard CUDA
   backend) end-to-end execution on physical 780M hardware.

## Canonical Four-Layer Execution Architecture

All product execution flows through the four decoupled layers without host CPU
fallback:
- Layer 1 (Compatibility): `plugins/compat/cuda/` presents standard `libcuda.so.1`
  and `libcublas.so` C ABIs and populates neutral `mf_gemm_descriptor_t`.
- Layer 2 (Universal Compiler): `compiler/core/` manages Kernel IR, graph
  transformations, and in-register epilogue fusion (RMSNorm, SiLU, Bias).
- Layer 3 (Multi-Device Operator Engine): `operators/` (`operators/targets/amd_rdna3/`)
  executes bare-metal micro-kernels:
  * Prefill ($M \ge 16$): 12+ TFLOP/s double-buffered WMMA Ping-Pong GEMM.
  * Decode ($M \le 4$): Split-K 128-bit vectorized + DPP wave-shuffle GEMV
    (`decode_gemv.cpp`) with 5-cycle intra-wave reduction and in-register epilogues.
  * Quantization: On-chip in-register W4A16/W8A16 dequantization (`quantized_gemm.cpp`)
    using `v_bfe_u32` to cut memory bandwidth demand by 75%.
  * Tiling: Balanced Stripe Partitioning (`tiling.cpp`) to prevent dual-channel
    DDR5 bank conflicts across the 12 physical CUs.
- Layer 4 (Hardware Substrate): `plugins/backend/amd/direct/rdna3/` writes directly
  to `/dev/kfd` AQL ring buffers and user-space MMIO doorbells (0 syscalls).

## Elimination of Transitional Hooks

The temporary `LD_PRELOAD` interposition hook (`libmetaflux_accel.so` formerly under
`benchmark/llama.cpp`) was strictly an early diagnostic testbed and has been
completely eliminated and purged from the repository. All product qualification
and benchmark efforts target unmodified binaries linking standard `libcuda.so` /
`libcublas.so`.
