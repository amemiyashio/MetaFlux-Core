#ifndef METAFLUX_CONTRACTS_OPERATOR_GEMM_H
#define METAFLUX_CONTRACTS_OPERATOR_GEMM_H

#include "metaflux/contracts/operator/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum mf_gemm_algorithm {
  MF_GEMM_ALGO_DEFAULT = 0,
  MF_GEMM_ALGO_BALANCED_STRIPE = 1,
  MF_GEMM_ALGO_TILED_PINGPONG = 2,
  MF_GEMM_ALGO_VECTORIZED = 3, /* Deprecated: obsolete scalar SIMD path superseded by hardware WMMA */
  MF_GEMM_ALGO_SNAKE_L2 = 4,
  MF_GEMM_ALGO_SPLIT_K_DECODE = 5,
  MF_GEMM_ALGO_PERSISTENT_WGP = 6,
  MF_GEMM_ALGO_W4A16_QUANTIZED = 7,
  MF_GEMM_ALGO_W8A8_INT8_WMMA = 8,
  MF_GEMM_ALGO_FP8_WMMA = 9,
  MF_GEMM_ALGO_DIRECT_LDS_DMA = 10,
  MF_GEMM_ALGO_CLUSTER_WGP = 11,
  MF_GEMM_ALGO_SLC_BYPASS_A = 12,
  MF_GEMM_ALGO_2_5D_REG_TILING = 13,
  MF_GEMM_ALGO_W2A16_QUANTIZED = 14,
  MF_GEMM_ALGO_W3A16_QUANTIZED = 15,
} mf_gemm_algorithm_t;

/* Compact F32 activation/output matrices with packed offset-binary W4 weights,
 * FP16 scales per 32 K values, and zero tensor strides (canonical compact
 * layout). This identifies the existing native dispatch representation. */
#define MF_GEMM_QUANT_W4_OFFSET_BINARY_GROUP32 UINT32_C(1)
/* Exact signed-byte codes, four K values per word in [K/4][N] order.
 * F32 scale and optional additive offset in [K/16][N] order.
 * quant_zero_address denotes the additive offset for this flag only.
 * Activations/output are compact F32. No weight or activation requantization. */
#define MF_GEMM_QUANT_I8_AFFINE_GROUP16 UINT32_C(2)
/* Compact unsigned 4-bit codes (0..15), eight K values per uint32 in [K/8][N]
 * order, with F32 scale and optional additive offset in [K/32][N] order. */
#define MF_GEMM_QUANT_U4_AFFINE_GROUP32 UINT32_C(3)
/* Compact biased 6-bit codes (code = q + 32 in 0..63), sixteen K values per
 * three uint32 words in [(K/16)*3][N] order, with F32 scale in [K/16][N] order. */
#define MF_GEMM_QUANT_I6_AFFINE_GROUP16 UINT32_C(4)
/* Exact block-factored 6-bit codes (code = q + 32 in 0..63), sixteen K values
 * per three uint32 words in [(K/16)*3][N] order, with int8 sub-scales in
 * [K/16][N] order (quant_scale_address) and IEEE FP16 super-scales in [K/256][N]
 * order (quant_zero_address). Effective scale = (float)super_d * (float)sub_s. */
#define MF_GEMM_QUANT_I6_BLOCK256_GROUP16 UINT32_C(5)
/* OCP FP8 E4M3 (FN) weights with group-32 FP32/FP16 scales (1 scale per 32 K values). */
#define MF_GEMM_QUANT_FP8_E4M3_GROUP32 UINT32_C(6)
/* IEEE FP8 E5M2 weights with group-32 scales (1 scale per 32 K values). */
#define MF_GEMM_QUANT_FP8_E5M2_GROUP32 UINT32_C(7)
/* OCP MXFP4 (packed E2M1 nibbles, 2 per byte) + UE8M0 power-of-two exponent scales per 32 K values. */
#define MF_GEMM_QUANT_MXFP4_UE8M0_GROUP32 UINT32_C(8)



typedef struct mf_gemm_descriptor {
  uint32_t schema_version;
  uint64_t m;
  uint64_t n;
  uint64_t k;

  mf_tensor_view_t a;
  mf_tensor_view_t b;
  mf_tensor_view_t c;
  mf_tensor_view_t d;

  float alpha;
  float beta;

  uint8_t trans_a;
  uint8_t trans_b;
  uint8_t algorithm_hint;
  uint8_t reserved;

  uint64_t epilogue_op_id;
  uint64_t epilogue_aux_address;

  uint64_t quant_scale_address;
  uint64_t quant_zero_address;
  uint32_t quant_group_size;
  uint32_t quant_flags;
} mf_gemm_descriptor_t;

/* MoE Grouped GEMM descriptor: executes `num_experts` variable-token GEMMs
 * Y[p, n] = w[p] * sum_k A[token_indices[p], k] * B[expert(p), n, k]
 * where expert e owns token range [expert_offsets[e], expert_offsets[e + 1]). */
typedef struct mf_grouped_gemm_descriptor {
  uint32_t schema_version;
  uint32_t num_experts;
  uint32_t total_tokens;
  uint32_t n;
  uint32_t k;
  mf_operator_dtype_t a_dtype;
  mf_operator_dtype_t b_dtype;
  mf_operator_dtype_t out_dtype;

  uint64_t a_ptr;
  uint64_t b_experts_ptr;
  uint64_t out_ptr;
  uint64_t expert_offsets_ptr;
  uint64_t token_indices_ptr;
  uint64_t token_weights_ptr;

  uint64_t quant_scales_ptr;
  uint32_t quant_group_size;
  uint32_t quant_flags;
  uint64_t reserved[2];
} mf_grouped_gemm_descriptor_t;

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_CONTRACTS_OPERATOR_GEMM_H */
