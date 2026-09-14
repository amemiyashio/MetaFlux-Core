---
id: work-item-0.2.0.4
delivery: 0.2.0.4
milestone: milestone-0.2.0.0
status: Active
area: compatibility
depends_on: [work-item-0.2.0.3]
updated: 2026-09-15
---

# PyTorch CUDA LLM & Transformer Operator Intake

## Outcome

Extend the pinned stock PyTorch CUDA profile to support core LLM & Transformer operator families, including `bfloat16` / `float16` (FP16) half-precision data types, Scaled Dot-Product Attention (`scaled_dot_product_attention` / SDPA), Rotary Position Embedding (RoPE), and Fused RMSNorm / LayerNorm across parameter decoding, canonical Kernel IR, CPU execution engine, and Vulkan GPU execution route.

## Implementation Scope

1. **Half-Precision Data Type Infrastructure**:
   - Add `bfloat16` and `float16` scalar/buffer decoders in CUDA driver provider and protocol wire format.
   - Extend canonical Kernel IR with `bf16` and `f16` storage/arithmetic types.
   - Implement FP16/BF16 lowering in CPU JIT/AOT and Vulkan MLIR SPIR-V emitters.

2. **LLM Core Operators**:
   - `scaled_dot_product_attention` (SDPA): Multi-head attention computation with optional causal masking.
   - `rotary_position_embedding` (RoPE): Complex-rotation or interleaved sin/cos position embedding.
   - Fused `rmsnorm` & `layernorm` (FP16/BF16): Accelerated normalization with gain/bias scaling.

3. **Corpus & Qualification**:
   - Update `pytorch_cuda_cpu_frontier_corpus_v1.json` with half-precision and LLM operator test cases.
   - Verify bit-exact CPU vs Vulkan execution evidence for the extended LLM operator corpus.

## Work

- [ ] Extend CUDA driver provider parameter decoder for `bfloat16` and `float16` types.
- [ ] Add `bf16`/`f16` Kernel IR opcodes and MLIR lowering rules for CPU and Vulkan backends.
- [ ] Implement `scaled_dot_product_attention` (SDPA) intake and execution path.
- [ ] Implement Rotary Position Embedding (RoPE) kernel intake and lowering.
- [ ] Add FP16/BF16 LayerNorm and RMSNorm test cases to the frontier corpus.
- [ ] Qualify all new LLM operators across four execution modes on CPU and physical Vulkan GPU.

## Exit Gate

The pinned stock PyTorch CUDA profile supports `bfloat16` and `float16` data types, SDPA attention, RoPE position embeddings, and FP16/BF16 normalization operators without PyTorch source/wheel changes. All new LLM operator corpus cases execute with zero CPU fallback on physical AMD RADV Vulkan backend, producing bit-exact differential evidence against CPU reference runs and 100% green regression.
