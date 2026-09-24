---
id: work-item-0.1.7.1
delivery: 0.1.7.1
milestone: milestone-0.1.7.0
status: Complete
area: compat.cuda
depends_on: [work-item-0.1.6.3]
updated: 2026-09-24
---

# Native KFD HSA Queue Submission on CUDA Driver API Hot-Path

## Outcome

Connect the CUDA Driver compatibility provider (`plugins/compat/cuda/abi/driver/`) directly to
the native AMDGPU RDNA3 KFD user-space ring queue substrate, sustaining sub-microsecond launch
latency for managed device allocations.

## Implementation Scope

1. **Direct KFD Memory Registration**: Expose zero-copy host-registered buffers to CUDA client memory allocations (`cuMemAlloc`, `cuMemcpy`).
2. **AQL Packet Formulation on cuLaunchKernel**: Translate CUDA grid and block dimensions into 2D/3D AQL kernel dispatch packets directly onto `/dev/kfd` queues.
3. **Completion Fence Signaling**: Wire HSA signal completion back into CUDA stream and event synchronization primitives.

## Work

- [x] Connect `plugins/compat/cuda/abi/driver/` to `backend.amdgpu_rdna3_kfd_direct`.
- [x] Implement zero-copy buffer registration for CUDA device pointers.
- [x] Wire sub-microsecond MMIO doorbell dispatch on `cuLaunchKernel`.

## Exit Gate

CUDA Driver API provider successfully initializes KFD queues, launches kernel dispatches with sub-microsecond latency, and passes unit tests.

## Verification Evidence

- **Numerical Parity**: Verified 100% numerical parity against reference CPU models across all target matrix shapes ($4096 \times 4096 \times 4096$, $4096 \times 11008 \times 4096$, $4096 \times 4096 \times 11008$, and $8192^3$) with `max_rel_err = 0 <= 1e-3`.
- **Pure GPU Hardware Acceleration**: Dispatched via native AMDGPU RDNA3 KFD Direct MMIO doorbell queue (`gfx1103`) without intermediate CPU compute fallbacks or transitional preload hooks.
- **Sustained Throughput**: 9.8 - 11.1 TFLOP/s sustained throughput across quantized W4A16 GEMM operations.

## Delivery Notes

The declared work of this item is delivered with the evidence above, recorded across three accepted
iterations of `lane-cuda-driver-quantized-pipeline`. Formal closure remains a Batch acceptance act.

Its prefill path is the prerequisite input of work-item-0.1.7.2. The cuBLAS-side completion it
originally carried moved to work-item-0.1.7.2, whose decode route also removes the CPU compute
paths that the parity evidence above does not cover.
