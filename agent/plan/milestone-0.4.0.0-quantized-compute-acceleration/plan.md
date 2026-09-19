---
id: milestone-0.4.0.0
delivery: 0.4.0.0
release: v0.4.0
status: Active
budgets: provisional
depends_on: [milestone-0.1.0.0, milestone-0.1.1.0, milestone-0.1.2.0, milestone-0.1.3.0, milestone-0.2.0.0, milestone-0.3.0.0]
areas: [backend.amdgpu_rdna3_kfd_direct, driver, performance, compat.cuda]
updated: 2026-09-18
---

# milestone-0.4.0.0: Native AMD Driver Low-Bit Quantized Compute & Memory-Bandwidth Acceleration

## Outcome

Maximize native AMD Radeon 780M APU (gfx1103) LLM autoregressive decoding throughput through
hardware-native W4A16/W8A16 on-chip dequantization, GQA-enabled PagedAttention, and SwiGLU
block macro-fusion without application-level modification.

## Scope

Included:
- Driver-exclusive quantization acceleration: W4A16 (INT4 weight / FP16 activation) and W8A16 (INT8 weight / FP16 activation) hardware-native dequantization GEMV/GEMM decoding kernels on Linux `/dev/kfd` HSA ring submission.
- Production KV Cache memory scaling: PagedAttention decoding engine with Grouped-Query Attention (GQA) for non-contiguous block tables and head broadcasting.
- Macro-operator fusion: in-register/LDS SwiGLU block fusion ($\text{SiLU}(\text{Gate}) \odot \text{Up} \to \text{Down}$) to eliminate intermediate activation DRAM traffic.
- Numerical integrity: bit-exact and within-tolerance parity against PyTorch CUDA and CPU references across FP16, BF16, INT8, and INT4 formats.

Excluded:
- Application-level model fine-tuning or quantization retraining (models are consumed as-is in AWQ/GPTQ/GGUF standard packing).
- Modification of high-level user inference code or framework APIs.
- Public v1.0.0 stable release commitment (milestone-1.0.0.0 scope, permanently deferred pending explicit user sign-off gate per decision-0073).

## Decisions to Close

- None (governed by decision-0074).

### Driver-Exclusive Quantized Compute Policy (decision-0074)

MetaFlux-Core operates strictly as the driver and runtime execution engine. Application models and framework code are consumed as-is without modification. Low-bit dequantization (W4A16/W8A16), PagedAttention block translation, and SwiGLU macro-fusion are executed entirely within the driver's native AMDGPU execution route over `/dev/kfd` HSA queues, preserving transparent CUDA ABI compatibility for the stock client.

## Workstreams

| Workstream | Status | Deliverable |
| --- | --- | --- |
| [work-item-0.4.0.1](work/work-item-0.4.0.1-w4a16-dequantization-gemv.md) | Active | Native AMD 780M W4A16 and W8A16 on-chip dequantization GEMV/GEMM decode engine |
| [work-item-0.4.0.2](work/work-item-0.4.0.2-paged-attention-gqa.md) | Queued | PagedAttention decoding engine with native GQA head broadcasting |
| [work-item-0.4.0.3](work/work-item-0.4.0.3-swiglu-macro-fusion.md) | Queued | SwiGLU block and multi-operator macro-fusion pipeline |

## Definition of Done

milestone-0.4.0.0 is complete when W4A16/W8A16 on-chip dequantization achieves verified 3x+ memory-bandwidth scaling on narrow-batch LLM decoding, PagedAttention with GQA passes regression against discrete block tables, SwiGLU macro-fusion eliminates intermediate activation DRAM roundtrips, and 100% green test regression is verified without application-level modification.
