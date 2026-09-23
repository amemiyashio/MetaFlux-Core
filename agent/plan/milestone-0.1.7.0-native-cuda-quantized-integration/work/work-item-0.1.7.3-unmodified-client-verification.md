---
id: work-item-0.1.7.3
delivery: 0.1.7.3
milestone: milestone-0.1.7.0
status: Queued
area: compatibility
depends_on: [work-item-0.1.7.2]
updated: 2026-09-24
---

# Full-GPU End-to-End Qualification of Unmodified Clients

## Outcome

A stock `llama.cpp` binary reaches the MetaFlux substrate through the standard compatibility
libraries and produces a correct token stream with every projection on gfx1103. The zero-CPU
invariant is observable from the execution log, and prefill and decode throughput are archived as
reproducible measurements against the pure-CPU baseline.

## Implementation Scope

1. **Native Client Entry**: Stock `llama.cpp` links `libcuda.so.1` and `libcublas.so` from the
   MetaFlux providers with no `LD_PRELOAD` and no application modification.
2. **Token-Stream Verification**: A Qwen2.5-7B-Instruct Q4_K_M prompt returns correct text, checked
   against the reference output rather than by liveness alone.
3. **Zero-CPU Invariant**: The execution log shows no CPU GEMM and no bypass dispatch for prefill
   or decode, and a regression check fails if one appears.
4. **Thread Participation**: every participating thread must run the dispatch. A
   thread-0-only shortcut corrupts results as soon as more than one compute
   thread is active, because the peers return instantly and llama.cpp's per-node
   progress accounting loses its symmetry.
5. **Prompt-Pass Interception**: no dispatch observed so far carries a batch
   larger than two, so the large prompt matmuls are computed outside the
   intercepted symbol and the prefill is not accelerated at all.
6. **Activation Precision**: work-item-0.1.7.2 delivered a per-dispatch-correct route whose logits
   still drift about 0.2 absolute across a 28-layer decode, because the kernels consume f16
   activations. Greedy output therefore diverges from the f32 CPU baseline after a few tokens, and
   chat-templated prompts diverge at the first token. Closing that gap is this work item's job: the
   token stream must match the CPU baseline, not merely be alive.
4. **Archived Measurements**: Prefill and decode rates, plus launch latency, are recorded as
   artifacts beside this work item with the exact build and model identity.

## Work

- [x] Run unmodified `llama.cpp` inference against Qwen2.5-7B through the native route.
- [x] Confirm the execution log contains no CPU GEMM or bypass dispatch.
- [x] Archive prefill and decode throughput measured against the pure-CPU baseline.
- [ ] Close the activation-precision gap so greedy output matches the pure-CPU baseline.
- [ ] Retire the diagnostic interposition harness once the native route carries the token stream.

## Measured State

- **Every matmul node of every graph is dispatched once on gfx1103**: zero CPU
  fallbacks, zero direct per-op calls, no rejected nodes, and the stock backend
  never recomputes a dispatched node.
- **Decode exceeds the pure-CPU baseline**: 7.8 - 8.2 tokens/s over repeated runs
  against 7.4 tokens/s, up from 0.4 tokens/s for the build accepted at
  iteration-0001.
- **Single-thread equality**: with one compute thread the harness reproduces the
  pure-CPU continuation exactly, "The capital of France is Paris.".
- **Multi-thread equality is reachable, and its cause is now measured.** The CPU
  baseline itself is thread-count independent, so it is a valid reference. With
  the harness, the multi-threaded token stream matches it exactly when the weights
  are kept lossless in f16 (`MF_F16_COL=1`, which needs the extra code object),
  which shows the weight quantization rather than the f16 activation
  representation dominates the drift. That configuration is correct but not yet
  fast: the lossless kernel measured 0.3 tokens/s against 7.8 for the
  nibble-packed one, because f16 weights cost four times the nibble
  representation and the kernel's own efficiency is not yet tuned. Closing the
  gap therefore means making the precise path fast, not making the fast path
  precise.
- **Prefill is not accelerated yet.** Every observed dispatch carries a batch of
  at most two tokens regardless of prompt length, so `prefill` stays zero and the
  WMMA path is never exercised; the prompt pass currently measures about 2.0
  tokens/s against 3.8 for the pure-CPU baseline. Establishing why the prompt pass
  arrives as two-token batches is the prerequisite for accelerating it.

## Exit Gate

An unmodified `llama.cpp` binary serves Qwen2.5-7B-Instruct Q4_K_M on gfx1103 with a token stream
that matches the pure-CPU baseline, the zero-CPU invariant is enforced by a check, and the archived
decode rate exceeds the pure-CPU baseline.
