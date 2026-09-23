---
id: work-item-0.1.7.1
delivery: 0.1.7.1
milestone: milestone-0.1.7.0
status: Active
area: compat.cuda
depends_on: [work-item-0.1.6.3]
updated: 2026-09-23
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

- [ ] Connect `plugins/compat/cuda/abi/driver/` to `backend.amdgpu_rdna3_kfd_direct`.
- [ ] Implement zero-copy buffer registration for CUDA device pointers.
- [ ] Wire sub-microsecond MMIO doorbell dispatch on `cuLaunchKernel`.

## Exit Gate

CUDA Driver API provider successfully initializes KFD queues, launches kernel dispatches with sub-microsecond latency, and passes unit tests.
