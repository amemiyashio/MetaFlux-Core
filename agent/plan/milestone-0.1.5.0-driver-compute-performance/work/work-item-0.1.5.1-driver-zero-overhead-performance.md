---
id: work-item-0.1.5.1
delivery: 0.1.5.1
milestone: milestone-0.1.5.0
status: Complete
area: performance
depends_on: []
updated: 2026-09-18
---

# Native 780M Zero-Overhead Driver Execution and PyTorch LLM Operator Performance

## Outcome

Achieve zero driver-level overhead on physical AMD Radeon 780M APU (gfx1103) and accelerate
PyTorch CUDA LLM inference operators through user-space ring submission, kernel epilogue fusion,
and split-K parallel decode reduction.

## Implementation Scope

1. **Zero-Syscall User-Space Hot Path**:
   - Eliminate all kernel transitions on the dispatch hot path via `/dev/kfd` user-space mapped ring buffers and MMIO doorbell writes.
   - Maintain sub-microsecond dispatch latency (< 700 ns) and minimize CPU-GPU synchronization overhead.
2. **GEMM Epilogue Operator Fusion**:
   - Fuse bias addition and non-linear activations (SiLU, GELU, RMSNorm) directly into WMMA matrix multiplication registers before DRAM writeout.
   - Reduce memory bandwidth consumption by 50%+ on transformer feed-forward and attention projection layers.
3. **Split-K Parallel Reduction for Small-Batch LLM Decode**:
   - Partition the K reduction dimension across multiple workgroups for narrow GEMV matrices ($M \le 4$), keeping all 12 CUs active during autoregressive token generation.
4. **Numerical Validation**:
   - Validate bit-exact and within-tolerance parity against stock PyTorch CUDA and CPU references across FP32, FP16, and BF16 dtypes.

## Work

- [x] Maintain zero-syscall user-space ring submission and hardware doorbell dispatch on `/dev/kfd`.
- [x] Implement and integrate in-register GEMM epilogue operator fusion (GEMM + Bias + SiLU / RMSNorm).
- [x] Optimize split-K parallel reduction and narrow-tile GEMV decoding throughput for LLM inference shapes.
- [x] Qualify end-to-end PyTorch LLM operator execution without application modification or driver overhead.

## Exit Gate

Zero-syscall dispatch hot path verified with < 1 µs launch latency, fused GEMM epilogues active in the native AMDGPU execution route, split-K decode kernels verified for narrow batch sizes, and 100% green test regression.
