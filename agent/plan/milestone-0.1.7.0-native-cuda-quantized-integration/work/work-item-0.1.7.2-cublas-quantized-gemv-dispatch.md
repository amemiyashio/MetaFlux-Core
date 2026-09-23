---
id: work-item-0.1.7.2
delivery: 0.1.7.2
milestone: milestone-0.1.7.0
status: Active
area: compat.cuda
depends_on: [work-item-0.1.7.1]
updated: 2026-09-24
---

# GPU Decode GEMV Route and cuBLAS Descriptor Translation

## Outcome

Single- and few-token decode projections execute on the Radeon 780M at a cost proportional to the
token count. The M<=4 case dispatches the native Split-K quantized GEMV kernels instead of being
padded to a 256-row WMMA tile, and no CPU compute path remains on either the prefill or the decode
route.

## Implementation Scope

1. **Decode GEMV Dispatch**: Route M<=4 quantized projections to the native `gemv_*_split_k`
   kernels with their split-K reduction, replacing the padded-WMMA shortcut that made a single
   token pay for a full tile.
2. **Descriptor Fidelity**: Carry the real M/N/K and quantization parameters from the cuBLAS layer
   into the kernel arguments, so dispatch no longer infers shapes heuristically.
3. **Fallback Removal**: Delete the small-GEMM CPU fallback inside the GPU execution route and the
   M<16 CPU bypass in the diagnostic harness.
4. **Weight Retention**: Keep dequantized or packed weights resident so decode does not repack them
   per token.

## Work

- [ ] Dispatch M<=4 quantized projections to the native Split-K GEMV kernels without M padding.
- [ ] Carry exact M/N/K and quantization parameters from the cuBLAS/cuBLASLt layer to the kernels.
- [ ] Remove every CPU compute fallback and M<16 bypass from the GPU execution routes.
- [ ] Record decode latency and throughput measured on gfx1103.

## Exit Gate

Decode projections for M<=4 execute on gfx1103 through the native Split-K quantized GEMV kernels
with numerical parity against the CPU reference, no CPU compute dispatch on the decode route, and
recorded per-token latency and throughput.
