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
4. **Archived Measurements**: Prefill and decode rates, plus launch latency, are recorded as
   artifacts beside this work item with the exact build and model identity.

## Work

- [ ] Run unmodified `llama.cpp` inference against Qwen2.5-7B through the native route.
- [ ] Confirm the execution log contains no CPU GEMM or bypass dispatch.
- [ ] Archive prefill and decode throughput measured against the pure-CPU baseline.
- [ ] Retire the diagnostic interposition harness once the native route carries the token stream.

## Exit Gate

An unmodified `llama.cpp` binary serves Qwen2.5-7B-Instruct Q4_K_M with correct output entirely on
gfx1103, the zero-CPU invariant is enforced by a check, and the archived decode rate exceeds the
pure-CPU baseline.
