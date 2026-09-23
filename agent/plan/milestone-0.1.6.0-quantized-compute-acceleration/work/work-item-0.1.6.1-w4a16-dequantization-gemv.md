---
id: work-item-0.1.6.1
delivery: 0.1.6.1
milestone: milestone-0.1.6.0
status: Complete
area: performance
depends_on: []
updated: 2026-09-18
---

# Native AMD 780M W4A16 and W8A16 On-Chip Dequantization GEMV/GEMM Decode Engine

## Outcome

Achieve 3x+ memory-bandwidth scaling and accelerated autoregressive token decoding on physical
AMD Radeon 780M APU (gfx1103) via hardware-native W4A16 (INT4 weight / FP16 activation) and
W8A16 (INT8 weight / FP16 activation) on-chip dequantization GEMV/GEMM execution without
application-level modification.

## Implementation Scope

1. **RDNA3 Bitwise On-Chip Dequantization**:
   - Implement bit-manipulation unpacking (`v_perm_b32`, `v_lshrrev_b32`, `v_and_b32`) to expand packed INT4/INT8 weights into FP16 values in registers on the fly.
   - Support standard per-channel and per-group scales/zeros (group_size=128/64) directly inside the WMMA matrix multiplication and Split-K GEMV inner loops.
2. **Split-K W4A16 GEMV Decoding**:
   - Partition the K reduction dimension across all 12 Compute Units for narrow batch ($M \le 4$), keeping all CUs fully saturated while reading 4-bit packed weights.
   - Overcome APU unified memory bandwidth bottleneck (~100 GB/s) to achieve > 20 tokens/sec single-stream decode throughput.
3. **Driver Hot-Path Integration**:
   - Wire native W4A16/W8A16 opcode dispatch in `services/metafluxd/` over `/dev/kfd` HSA zero-syscall queues.
   - Maintain bit-exact numerical parity against CPU and PyTorch dequantization references (`max_rel_err <= 1e-2`).

## Work

- [x] Implement OpenCL/HSACO W4A16 and W8A16 on-chip dequantization WMMA/GEMV kernels.
- [x] Optimize bit-unpacking and group-scaling pipelines for RDNA3 dual-issue SIMD.
- [x] Integrate W4A16/W8A16 dispatch into the native AMDGPU execution route in `metafluxd`.
- [x] Validate bit-exact and within-tolerance numerical accuracy and decode throughput on physical 780M hardware.

## Exit Gate

W4A16 and W8A16 on-chip dequantization GEMV/GEMM kernels active in the native AMDGPU execution route, verified with < 1e-2 numerical error against CPU reference, and 100% green test regression.
