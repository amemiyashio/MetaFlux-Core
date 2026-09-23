---
id: work-item-0.1.6.2
delivery: 0.1.6.2
milestone: milestone-0.1.6.0
status: Complete
area: performance
depends_on: [work-item-0.1.6.1]
updated: 2026-09-18
---

# PagedAttention Decoding Engine with Native GQA Head Broadcasting

## Outcome

Eliminate KV Cache fragmentation and accelerate multi-head and grouped-query attention decoding on
physical AMD Radeon 780M APU (gfx1103) via hardware-native PagedAttention block-table indexing
and Grouped-Query Attention (GQA) head broadcasting without application-level modification.

## Implementation Scope

1. **Paged Block-Table Indexing**:
   - Support non-contiguous KV Cache allocation via discrete physical block tables (page size 16/32 tokens).
   - Compute key-value pointer offsets directly on-chip, bypassing DRAM memory fragmentation for long context windows.
2. **Native GQA Head Broadcasting**:
   - Implement native grouped-query attention broadcasting in LDS (e.g., 32 Q heads mapped to 8 KV heads).
   - Share cached K and V tiles across query head groups within the workgroup to maximize LDS reuse and minimize memory loads.
3. **Driver Hot-Path Integration**:
   - Wire PagedAttention opcode in the daemon native execution route over `/dev/kfd` HSA queues.
   - Verify numerical parity against continuous FlashAttention-2 outputs (`max_rel_err <= 1e-3`).

## Work

- [x] Implement OpenCL/HSACO PagedAttention kernel with block-table address translation.
- [x] Implement GQA shared LDS tile broadcasting for asymmetric Q/KV head ratios.
- [x] Wire PagedAttention dispatch into `services/metafluxd/` native execution route.
- [x] Qualify numerical correctness and long-context decode throughput on physical hardware.

## Exit Gate

PagedAttention decoding kernel with GQA head broadcasting active in the native execution route, verified against non-contiguous block tables, and 100% green test regression.
