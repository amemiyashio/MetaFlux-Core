---
id: milestone-0.3.0.0
delivery: 0.3.0.0
release: v0.3.0
status: Complete
budgets: provisional
depends_on: [milestone-0.1.0.0, milestone-0.1.1.0, milestone-0.1.2.0, milestone-0.1.3.0, milestone-0.2.0.0]
areas: [compat.cuda, backend.amdgpu_rdna3_kfd_direct, driver, performance]
updated: 2026-09-18
---

# milestone-0.3.0.0: Native AMD Driver Zero-Overhead & Compute Performance

## Outcome

Deliver zero driver-level overhead and maximize PyTorch CUDA compute throughput on
native AMD hardware (AMD Radeon 780M APU, gfx1103): direct Linux `/dev/kfd` HSA
user-space ring buffer submission, sub-microsecond MMIO doorbell dispatch,
in-register GEMM epilogue fusion (GEMM + Bias + SiLU / RMSNorm), split-K parallel
reduction for small-batch LLM decoding, and native RDNA3 WMMA matrix core optimization.

## Scope

Included:
- Driver-level zero overhead: user-space queue submission, 0-syscall kernel launch on the hot path, direct MMIO doorbell triggers.
- Kernel fusion: in-register epilogue activations (Bias, ReLU, SiLU, GELU, RMSNorm) merged into WMMA matrix multiply loops to minimize DRAM round-trip memory traffic.
- LLM generation optimization: split-K parallel reduction and narrow-tile GEMV kernels saturating all 12 Compute Units during single-token decoding.
- Numerical integrity: bit-exact results verified against CPU and PyTorch reference models across Float32, Float16, and BFloat16 precisions.

Excluded:
- Framework or application-level model quantization (which belongs to model authoring, not low-level driver acceleration).
- Intel x86_64 host qualification and physical NVIDIA dual-driver binding (milestone-2.0.0.0 scope).
- Public v1.0.0 stable release commitment (milestone-1.0.0.0 scope, deferred pending explicit user sign-off gate).

## Workstreams

| Workstream | Status | Deliverable |
| --- | --- | --- |
| [work-item-0.3.0.1](work/work-item-0.3.0.1-driver-zero-overhead-performance.md) | Complete | Native 780M zero-overhead driver execution and PyTorch LLM operator performance |

## Definition of Done

milestone-0.3.0.0 is complete when native driver execution achieves verified zero-syscall dispatch,
in-register operator fusion eliminates memory roundtrips for LLM blocks, decode GEMV throughput
saturates compute units on reference AMD hardware, and all verification suites pass without regressions.
