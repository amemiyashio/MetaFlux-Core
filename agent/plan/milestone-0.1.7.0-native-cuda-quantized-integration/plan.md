---
id: milestone-0.1.7.0
delivery: 0.1.7.0
release: v0.1.7
status: Active
budgets: provisional
depends_on: [milestone-0.1.0.0, milestone-0.1.1.0, milestone-0.1.2.0, milestone-0.1.3.0, milestone-0.1.4.0, milestone-0.1.5.0, milestone-0.1.6.0]
areas: [compat.cuda, backend.amdgpu_rdna3_kfd_direct, driver, operators, performance]
updated: 2026-09-23
---

# milestone-0.1.7.0: Native CUDA Driver & Quantized Operator Full Integration

## Outcome

Achieve transparent, unmodified accelerator execution by integrating the native CUDA compatibility
layer (`plugins/compat/cuda/` of `libcuda.so.1` and `libcublas.so`) directly with the AMD Radeon 780M APU
(gfx1103) hardware-accelerated quantized compute substrate over `/dev/kfd` HSA ring queues,
automatically activating on-chip W4A16/W8A16 dequantization without application-level modification or LD_PRELOAD.

## Scope

Included:
- **Direct CUDA Driver Hot-Path**: Route standard CUDA Driver API memory registrations and kernel launch requests into zero-syscall KFD HSA user-space queues.
- **cuBLAS / cuBLASLt Quantized GEMV Integration**: Map cuBLAS matrix multiplication descriptors directly to native AMD RDNA3 WMMA and Split-K quantized dequantization kernels.
- **Unmodified Application Verification**: Run official PyTorch and llama.cpp (compiled with standard CUDA support) on physical AMD 780M hardware with zero source changes or ad-hoc interposition.
- **Numerical Parity**: Verify bit-exact and within-tolerance numerical consistency across FP16 and INT4/INT8 formats against reference CPU/CUDA executions.

Excluded:
- Application-level model fine-tuning or quantization retraining.
- Temporary `LD_PRELOAD` interposition hacks (confined strictly to diagnostic benchmarks).

## Decisions to Close

- None (governed by decision-0074).

## Workstreams

| Workstream | Status | Deliverable |
| --- | --- | --- |
| [work-item-0.1.7.1](work/work-item-0.1.7.1-cuda-driver-quantized-pipeline.md) | Active | Native KFD HSA queue submission on CUDA Driver API hot-path |
| [work-item-0.1.7.2](work/work-item-0.1.7.2-cublas-quantized-gemv-dispatch.md) | Queued | cuBLAS/cuBLASLt descriptor translation to native quantized kernels |
| [work-item-0.1.7.3](work/work-item-0.1.7.3-unmodified-client-verification.md) | Queued | Unmodified PyTorch & llama.cpp end-to-end execution on physical 780M |

## Definition of Done

milestone-0.1.7.0 is complete when unmodified stock client binaries (PyTorch CUDA and llama.cpp with CUDA backend) execute natively through `libcuda.so` / `libcublas.so` on the AMD Radeon 780M APU, achieving hardware-accelerated token generation with on-chip quantization and passing 100% green test regression.
