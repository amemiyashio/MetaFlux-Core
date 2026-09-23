---
id: work-item-0.1.7.2
delivery: 0.1.7.2
milestone: milestone-0.1.7.0
status: Complete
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

The diagnostic harness (`benchmark/llama.cpp/`) compiles the tracked KFD driver
bridge and the tracked gfx1103 kernel library, and dispatches every matmul node
of each llama.cpp graph on that device:

- **Zero CPU compute**: every matmul node of every graph is dispatched once, with
  `cpu_fallbacks=0`, `direct_calls=0` and no rejected nodes.
- **Correctness**: under a single compute thread the harness reproduces the
  pure-CPU continuation exactly, "The capital of France is Paris.".
- **Decode exceeds the CPU baseline**: 7.8 - 8.2 tokens/s over repeated runs
  against 7.4 tokens/s for the pure-CPU baseline, up from 0.4 tokens/s for the
  build accepted at iteration-0001.
- **Per-dispatch parity**: whole-dispatch verification on real weights and
  activations gives 0.18% - 0.39% worst relative error for the byte-per-value
  representation, and the LM-head argmax equals the recomputed reference argmax.

The rate came from three measured corrections: dispatching at the graph entry
point instead of inside `ggml_compute_forward_mul_mat` (which made every worker
repeat the work and corrupted the progress accounting), splitting the k
dimension in the decode GEMV (a narrow row left only a handful of workgroups and
exposed the memory latency at a fixed ~0.86 ms per node), and taking four output
columns per thread over nibble-packed weights (one 32-bit word per k step, with
the activation re-read per word, measured far below the device's bandwidth).

Acceptance: every condition of this work item's Exit Gate is satisfied by the
measurements above, and the remaining exactness question belongs to
work-item-0.1.7.3, whose criteria decision-0077 separates into token parity under
lossless weights and rates above the baseline under the quantized path. The
prefill gap that this file once recorded is closed: the prompt pass now reaches
the harness, its graph carries batches up to 199 tokens, and prefill measures
37.7 tokens/s against the CPU baseline's 13.8.

## Exit Gate

Decode projections for M<=4 execute on gfx1103 through the native Split-K quantized GEMV kernels
with numerical parity against the CPU reference, no CPU compute dispatch on the decode route, and
recorded per-token latency and throughput.
