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

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_CONTRACTS_OPERATOR_GEMM_H */
