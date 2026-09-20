# Operator Contracts

This directory defines ecosystem-neutral C17 descriptors for tensor algebra and deep learning operators:

- `types.h`: Primitive data types, layouts (Row/Col major), and tensor view structures.
- `gemm.h`: Matrix multiplication descriptor (`mf_gemm_descriptor_t`).
- `attention.h`: GQA and PagedAttention decoding descriptor (`mf_paged_attention_descriptor_t`).
- `dequant.h`: W4A16 / W8A16 on-the-fly dequantization descriptor (`mf_dequant_descriptor_t`).
- `epilogue.h`: Fused epilogue operations (Bias, GELU, SiLU, RMSNorm).

These contracts have zero external dependencies and conform to the `operator-contract` component role.
