---
id: work-item-0.1.8.1
delivery: 0.1.8.1
milestone: milestone-0.1.8.0
status: Active
area: execution.serving
depends_on: [milestone-0.1.1.0, milestone-0.1.2.0, milestone-0.1.3.0, milestone-0.1.4.0, milestone-0.1.7.0]
updated: 2026-09-24
---

# Graph Macro-Fusion Serving, Vectorized GEMV, and Chained Barrier Dispatch

## Outcome

Deliver RDNA3-native vectorized bit-unpacking (`v_perm_b32`), SwiGLU macro-fusion (`gate * silu(up)` in LDS/VGPRs), and chained AQL queue barrier submission in `ggml_metaflux_backend` and the direct kernel route, eliminating host launch stalls and driving decode throughput towards physical DDR5 bus saturation (>50 tokens/s).

## Work

- [ ] Replace scalar shift-loop in `gemv_w4a16_nibble_x4_split_k` with RDNA3 `v_perm_b32` vector permutation and deferred in-register scaling.
- [ ] Implement and integrate the SwiGLU fused macro-operator (`gate * silu(up)` in LDS/VGPRs) into `plugins/compat/llama/src/ggml_metaflux_backend.c`.
- [ ] Replace synchronous per-dispatch ring submission with chained AQL packet sequences and completion barriers to eliminate per-token dispatch overhead.
- [ ] Measure and qualify end-to-end decode performance, verifying that decode throughput scales above 50 tokens/s on AMD Radeon 780M without CPU compute fallback.

## Exit Gate

`gemv_w4a16` runs with vectorized byte unpacking, SwiGLU macro-fusion eliminates intermediate DRAM buffers, AQL chained barrier submission eliminates host launch stalls, and end-to-end decode throughput exceeds 50 tokens/s on gfx1103 with zero CPU compute bypass.
