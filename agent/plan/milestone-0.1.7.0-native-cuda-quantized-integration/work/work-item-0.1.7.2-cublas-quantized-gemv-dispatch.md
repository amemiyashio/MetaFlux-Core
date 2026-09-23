---
id: work-item-0.1.7.2
delivery: 0.1.7.2
milestone: milestone-0.1.7.0
status: Queued
area: compat.cuda
depends_on: [work-item-0.1.7.1]
updated: 2026-09-23
---

# cuBLAS/cuBLASLt Descriptor Translation to Native Quantized Kernels

## Outcome

Intercept cuBLAS and cuBLASLt GEMM and GEMV calls and route them directly to native AMD RDNA3
WMMA and Split-K on-chip quantized dequantization kernels.

## Implementation Scope

1. **cuBLAS Operator Routing**: Translate `cublasGemmEx` and `cublasLtMatmul` descriptors into native GemmArgs.
2. **Prefill vs. Decode Heuristic**: Dispatch double-buffered WMMA GEMM for $M \ge 16$, and Split-K on-chip dequantized GEMV for $M < 16$.
3. **Weight Layout Cache**: Zero-overhead on-chip weight retention and GTT address mapping.

## Work

- [ ] Implement cuBLAS matrix layout translation into row-major / packed formats.
- [ ] Route Prefill calls to 13 TFLOP/s WMMA double-buffered kernel.
- [ ] Route Decode calls to hardware-native Split-K GEMV kernel.

## Exit Gate

cuBLAS provider executes standard matrix multiplications on physical 780M with zero driver errors and verified numerical parity.
