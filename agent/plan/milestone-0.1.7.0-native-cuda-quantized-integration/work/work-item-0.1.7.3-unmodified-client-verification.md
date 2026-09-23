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

- [ ] Run unmodified `llama.cpp` inference against Qwen2.5-7B through the native route.
- [ ] Confirm the execution log contains no CPU GEMM or bypass dispatch.
- [ ] Close the activation-precision gap so greedy output matches the pure-CPU baseline.
- [ ] Archive prefill and decode throughput measured against the pure-CPU baseline.
- [ ] Retire the diagnostic interposition harness once the native route carries the token stream.

## Exit Gate

An unmodified `llama.cpp` binary serves Qwen2.5-7B-Instruct Q4_K_M on gfx1103 with a token stream
that matches the pure-CPU baseline, the zero-CPU invariant is enforced by a check, and the archived
decode rate exceeds the pure-CPU baseline.
