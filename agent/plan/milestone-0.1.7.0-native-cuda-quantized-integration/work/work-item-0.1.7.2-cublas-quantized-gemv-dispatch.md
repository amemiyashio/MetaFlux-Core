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

- [x] Dispatch M<=4 quantized projections to the native Split-K GEMV kernels without M padding.
- [x] Carry exact M/N/K and quantization parameters from the probe to the kernels; the cuBLAS-side descriptor path still needs the same treatment.
- [x] Remove the M<16 CPU bypass from the diagnostic harness and count every remaining CPU fallback.
- [x] Record decode latency and throughput measured on gfx1103.

## Verification Evidence

The diagnostic harness (`benchmark/llama.cpp/`) now compiles the tracked KFD
driver bridge and the tracked gfx1103 code object, and dispatches every linear
projection through them:

- **Zero CPU compute**: 394 GPU dispatches for a greedy one-token run with
  `cpu_fallbacks=0`, `weight_prepare=0` and `shape=0` skips; the tied LM head
  with its 152064-wide output dispatches to the GPU as well.
- **Whole-dispatch parity**: recomputing every output element from the original
  dequantized weights gives a worst relative error of 0.18% - 0.39% on real
  weights and activations, consistent with the int8 representation.
- **LM-head parity**: worst absolute logit error 0.21 on a logit of magnitude
  23.5, with the GPU argmax equal to the recomputed reference argmax.
- **First-token parity**: the greedy first token matches the pure-CPU baseline.
- **Measured decode rate**: 3.1 - 3.4 tokens/s over the 7B Q4_K_M model
  (0.84 GPU-seconds for 394 dispatches), against 7.4 tokens/s for the pure-CPU
  baseline.

Open defect for this work item: the route is per-dispatch correct but consumes
f16 activations, so logits drift by roughly 0.2 absolute across a 28-layer
decode. That flips near-tie argmaxes and makes greedy output diverge from the
CPU baseline after a few tokens; chat-templated prompts diverge at the first
token. Raising activation precision is the remaining work here.

## Exit Gate

Decode projections for M<=4 execute on gfx1103 through the native Split-K quantized GEMV kernels
with numerical parity against the CPU reference, no CPU compute dispatch on the decode route, and
recorded per-token latency and throughput.
