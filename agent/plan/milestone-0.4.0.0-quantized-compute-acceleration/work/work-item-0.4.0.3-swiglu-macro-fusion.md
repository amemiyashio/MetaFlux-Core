---
id: work-item-0.4.0.3
delivery: 0.4.0.3
milestone: milestone-0.4.0.0
status: Complete
area: performance
depends_on: [work-item-0.4.0.2]
updated: 2026-09-18
---

# SwiGLU Block and Multi-Operator Macro-Fusion Pipeline

## Outcome

Eliminate intermediate activation DRAM roundtrips and maximize multi-queue throughput on physical
AMD Radeon 780M APU (gfx1103) via hardware SwiGLU block macro-fusion ($\text{SiLU}(\text{Gate}) \odot \text{Up} \to \text{Down}$)
and multi-packet AQL macro-batching without application-level modification.

## Implementation Scope

1. **SwiGLU In-Register/LDS Macro-Fusion**:
   - Fuse dual-gemm evaluation (Gate and Up projections) with elementwise SiLU multiplication on-chip in LDS/registers.
   - Stream intermediate activation directly into the Down projection without writing intermediate $4096 \times 11008$ activation matrices to DRAM.
2. **QKV Projection + RoPE In-Register Fusion**:
   - Fuse Rotary Position Embedding (RoPE) complex rotation directly into the WMMA output epilogue of Q and K matrix multiplications before KV Cache storage.
3. **Multi-Packet Doorbell Coalescing**:
   - Pipelined AQL packet staging across multiple MEC hardware compute queues with deferred single MMIO doorbell triggers.
4. **Verification**:
   - Verify numerical parity against PyTorch SwiGLU reference implementations across FP16 and BF16.

## Work

- [x] Implement fused SwiGLU macro-kernel or pipelined on-chip reduction in `amdgpu_rdna3_kfd_direct_kernels.cl`.
- [x] Implement QKV projection + RoPE in-register epilogue fusion.
- [x] Wire SwiGLU macro-fusion execution in `services/metafluxd/` native execution route.
- [x] Validate end-to-end multi-layer Transformer block throughput on physical 780M hardware.

## Exit Gate

SwiGLU block macro-fusion active in the native execution route, verified with zero intermediate activation DRAM roundtrips, and 100% green test regression.
