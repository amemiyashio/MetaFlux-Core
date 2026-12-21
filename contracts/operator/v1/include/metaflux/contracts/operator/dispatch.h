#ifndef METAFLUX_CONTRACTS_OPERATOR_DISPATCH_H
#define METAFLUX_CONTRACTS_OPERATOR_DISPATCH_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* In-process compute requests. Addresses refer to the caller's live execution
 * resources. Decoder and source bytes are borrowed only during packing. */
typedef void (*mf_compute_decode_row)(const void *, float *, int64_t);
typedef bool (*mf_compute_decode_affine_row)(const void *, int8_t *, float *, float *, uint32_t);
typedef bool (*mf_compute_decode_i6_block256_row)(const void *, int8_t *, int8_t *, uint16_t *, uint32_t);
typedef struct mf_compute_affine_weight {
  uint32_t k, n;
  uint64_t generation, packed_va, scales_va, offsets_va;
  void *packed_host, *scales_host, *offsets_host;
  size_t packed_bytes, group_bytes, offset_bytes;
} mf_compute_affine_weight;
typedef struct mf_compute_weight {
  uint32_t k, n;
  uint64_t generation;
  bool w4;
  uint64_t packed_va, scales_va;
  size_t packed_bytes, scales_bytes;
  void *packed_host, *scales_host;
} mf_compute_weight;
typedef struct mf_compute_matmul_request {
  const mf_compute_weight *weight;
  uint32_t m;
  uint64_t activation_va, output_va;
  void *output_cpu;
  size_t output_row_stride;
} mf_compute_matmul_request;
/* Optional native request extensions. On a dispatch thread a producer must
 * issue a fresh version after a graph boundary, an input change or a write
 * through an alias. Zero and original-sized requests request fresh data. */
typedef struct mf_compute_versioned_matmul {
  mf_compute_matmul_request request;
  uint64_t input_version;
} mf_compute_versioned_matmul;
typedef struct mf_compute_fused_matmul {
  mf_compute_matmul_request request;
  uint64_t input_version;
  uint64_t bias_va;
} mf_compute_fused_matmul;
typedef struct mf_compute_matmul_residual_norm_request {
  mf_compute_matmul_request request;
  uint64_t input_version;
  uint64_t residual_in;
  uint64_t residual_out;
  uint64_t gamma;
  uint64_t norm_out;
  uint64_t output_version;
  float eps;
  uint32_t output_f16;
} mf_compute_matmul_residual_norm_request;
typedef struct mf_compute_ffn_swiglu_request {
  const mf_compute_weight *gate_weight;
  const mf_compute_weight *up_weight;
  uint32_t m;
  uint32_t output_f16;
  uint64_t activation_va;
  uint64_t output_va;
  uint64_t input_version;
  uint64_t output_version;
} mf_compute_ffn_swiglu_request;
typedef struct mf_compute_ffn_affine_swiglu_request {
  const mf_compute_affine_weight *gate_weight;
  const mf_compute_affine_weight *up_weight;
  uint32_t m;
  uint32_t output_f16;
  uint32_t quant_flags;
  uint32_t quant_group_size;
  uint64_t activation_va;
  uint64_t output_va;
  uint64_t input_version;
  uint64_t output_version;
} mf_compute_ffn_affine_swiglu_request;
typedef struct mf_compute_matmul_qkv_request {
  const mf_compute_weight *weights[3];
  uint64_t output_va[3];
  uint64_t bias_va[3];
  uint64_t activation_va;
  uint64_t input_version;
  uint32_t m;
  uint32_t proj_count;
} mf_compute_matmul_qkv_request;
typedef struct mf_compute_matmul_result { bool batched; double gpu_seconds; } mf_compute_matmul_result;
typedef struct mf_compute_norm_request {
  uint64_t y, x, gamma;
  uint32_t rows, hidden;
  float eps;
  uint32_t pad;
} mf_compute_norm_request;
typedef struct mf_compute_norm_f16_request {
  mf_compute_norm_request norm;
  uint64_t y_f16;
} mf_compute_norm_f16_request;
typedef struct mf_compute_residual_norm_request {
  mf_compute_norm_request norm;
  uint64_t residual_in;
  uint64_t residual_out;
} mf_compute_residual_norm_request;
typedef struct mf_compute_residual_norm_f16_request {
  mf_compute_residual_norm_request res;
  uint64_t y_f16;
} mf_compute_residual_norm_f16_request;
typedef struct mf_compute_binary_request {
  uint64_t c, a, b;
  uint32_t n, pad;
  /* 0 or n means flat B; otherwise repeat this contiguous B row. */
  uint32_t b_elements;
} mf_compute_binary_request;
typedef struct mf_compute_glu_f16_request {
  mf_compute_binary_request binary;
  uint64_t c_f16;
} mf_compute_glu_f16_request;
typedef enum mf_compute_binary_kind {
  MF_COMPUTE_ADD_F32, MF_COMPUTE_MUL_F32, MF_COMPUTE_GLU_F32
} mf_compute_binary_kind;
typedef struct mf_compute_rope_request {
  uint64_t dst, src;
  uint32_t rows, n_head, head_dim, n_dims, n_tokens;
  const int32_t *positions;
  float freq_base, freq_scale, attn_factor;
  /* Optional execution address of I32 positions. Nonzero computes angles on
   * the target; zero retains the legacy host-table numerical route. */
  uint64_t positions_va;
} mf_compute_rope_request;
/* Uses the same input-version contract as mf_compute_versioned_matmul. */
typedef struct mf_compute_versioned_rope {
  mf_compute_rope_request request;
  uint64_t input_version;
} mf_compute_versioned_rope;
typedef struct mf_compute_rope_kv_request {
  mf_compute_rope_request rope;
  uint64_t input_version;
  uint64_t kv_dst;
  uint64_t kv_indices;
  uint32_t kv_dst_rows;
  uint32_t flags;
  uint64_t kv_dst_stride;
} mf_compute_rope_kv_request;
/* Additive YaRN RoPE scaling extensions (GGML_OP_ROPE ext_factor != 0):
 * attn_factor in base already folds YaRN mscale; corr_low/corr_high are the
 * exact ggml_rope_yarn_corr_dims bounds. */
typedef struct mf_compute_rope_yarn_request {
  mf_compute_rope_request base;
  uint64_t input_version;
  float ext_factor;
  float corr_low;
  float corr_high;
  float pad;
} mf_compute_rope_yarn_request;
typedef struct mf_compute_rope_kv_yarn_request {
  mf_compute_rope_kv_request base;
  float ext_factor;
  float corr_low;
  float corr_high;
  float pad;
} mf_compute_rope_kv_yarn_request;
/* Fused NeoX RoPE + small dense F32 Hadamard matmul (+ optional direct KV scatter-quantize).
 * flags: bit0=NO_BARRIER, bit1=Q8_0, bit2=Q4_0, bit3=DENSE_F32, bit4=I32_INDICES. */
typedef struct mf_compute_rope_gemm_f32_request {
  mf_compute_rope_request rope;
  uint64_t input_version;
  uint64_t b;
  uint64_t dst;
  uint64_t kv_indices;
  uint64_t kv_dst_stride;
  uint32_t n;
  uint32_t kv_columns;
  uint32_t kv_dst_rows;
  uint32_t flags;
  float ext_factor;
  float corr_low;
  float corr_high;
  uint32_t pad;
} mf_compute_rope_gemm_f32_request;
typedef struct mf_compute_attention_request {
  uint64_t out, q, k, v, mask;
  uint32_t dv, n_kv, n_head, n_head_kv, n_q;
  float scale;
  uint32_t q_st_t, q_st_h, kv_st_k, kv_st_g, mask_st_t, out_st_h, out_st_t, mask_pass;
} mf_compute_attention_request;
/* Additive attention request carrying optional per-head attention sinks
 * (GGML_OP_FLASH_ATTN_EXT src[4], F32[n_head]) folded in the epilogue. */
typedef struct mf_compute_attention_sinks_request {
  mf_compute_attention_request base;
  uint64_t sinks;
} mf_compute_attention_sinks_request;
/* Additive multi-stream batched attention request (ne[3] > 1) enabling
 * cross-stream parallel stage dispatch (score/topk/attn/combine) with 4x-16x
 * fewer barriers and full CU occupancy across all concurrent slots. */
typedef struct mf_compute_attention_batch_request {
  mf_compute_attention_request base;
  uint64_t sinks;
  uint64_t out_stride_s;
  uint64_t q_stride_s;
  uint64_t k_stride_s;
  uint64_t v_stride_s;
  uint64_t mask_stride_s;
  uint32_t n_streams;
  uint32_t disjoint_mask_bits;
} mf_compute_attention_batch_request;
/* Additive attention + fused output Hadamard rotation (64x64 or 128x128) request:
 * executes Hadamard directly in FlashDecoding Combine before writing F16/F32 output. */
typedef struct mf_compute_attention_hadamard_request {
  mf_compute_attention_batch_request batch;
  uint64_t had_addr;
  uint32_t had_dim;
  uint32_t pad;
} mf_compute_attention_hadamard_request;
/* Copy compact F32 rows into an F16 KV arena at I64 row indices. Strides are
 * bytes; the caller validates indices as part of input scheduling. */
typedef struct mf_compute_kv_rows_request {
  uint64_t dst,src,indices;
  uint32_t columns,rows,dst_rows,pad;
  uint64_t src_stride,dst_stride;
} mf_compute_kv_rows_request;
/* Gather F32 rows by I32 row indices. Strides are bytes. */
typedef struct mf_compute_get_rows_request {
  uint64_t dst,src,indices;
  uint32_t columns,rows,src_rows,flags;
  uint64_t src_stride,dst_stride;
  uint64_t reserved;
} mf_compute_get_rows_request;
/* Small dense F32 x F32 matmul C[m,n] = A[m,k] * B^T[n,k] (e.g. Hadamard rotation). */
typedef struct mf_compute_dense_f32_matmul_request {
  uint64_t c, a, b;
  uint32_t m, n, k, pad;
} mf_compute_dense_f32_matmul_request;
/* Fused small dense F32 matmul (e.g. KV Hadamard) + direct KV scatter-quantize (F16/Q8_0/Q4_0).
 * flags: bit0=NO_BARRIER, bit1=Q8_0, bit2=Q4_0, bit4=I32_INDICES (else I64). */
typedef struct mf_compute_dense_f32_matmul_kv_request {
  uint64_t dst_kv, a, b, indices, dst_stride;
  uint32_t m, n, k, columns, dst_rows, flags, pad;
} mf_compute_dense_f32_matmul_kv_request;
/* Row-wise F32 argmax: dst[row] = argmax_{0<=c<cols} src[row, c] (I32 output). */
typedef struct mf_compute_argmax_request {
  uint64_t dst, src;
  uint32_t cols, rows;
  uint64_t src_stride;
} mf_compute_argmax_request;
/* Flat F32 constant fill: dst[0..n-1] = value. */
typedef struct mf_compute_fill_request {
  uint64_t dst;
  uint32_t n;
  float value;
  uint32_t flags, pad;
} mf_compute_fill_request;
/* 2D non-circular F32 zero-padding: dst[y, x] = in_bounds ? src[y-lp1, x-lp0] : 0. */
typedef struct mf_compute_pad_request {
  uint64_t dst, src;
  uint32_t dst_ne0, dst_ne1, src_ne0, src_ne1;
  uint32_t lp0, lp1;
  uint64_t src_stride, dst_stride;
} mf_compute_pad_request;
/* Row-wise F32 top-k (1 <= k <= 256) with optional sparse logit bias & value gather.
 * If dst_vals != 0, also writes gathered (biased) F32 values at dst_vals[row, 0..k-1].
 * flags bit 0: NO_BARRIER. */
typedef struct mf_compute_top_k_request {
  uint64_t dst_idx, dst_vals, src, bias_vals, bias_idxs;
  uint32_t cols, rows, k, n_bias;
  uint32_t flags, pad;
  uint64_t src_stride, dst_idx_stride, dst_vals_stride;
} mf_compute_top_k_request;
/* Row-wise F32 argsort (1 <= cols <= 2048): dst_idx[row, 0..cols-1] = sorted I32 indices.
 * order: 0 = ASC, 1 = DESC (deterministic ascending-index tie-break).
 * flags bit 0: NO_BARRIER. */
typedef struct mf_compute_argsort_request {
  uint64_t dst_idx, src;
  uint64_t src_stride, dst_stride;
  uint32_t cols, rows, order, flags;
} mf_compute_argsort_request;
/* Indexed expert matrix-vector/matrix multiply (GGML_OP_MUL_MAT_ID):
 * dst[N, n_used, n_tokens] = sum_k b[K, slot % b_ne1, tok] * as[K, N, ids[slot, tok]].
 * flags bit 0: 0 = as is F16, 1 = as is F32. Strides are bytes. */
typedef struct mf_compute_mul_mat_id_request {
  uint64_t dst, as, b, ids;
  uint64_t as_nb1, as_nb2, b_nb1, b_nb2, ids_nb1, dst_nb1, dst_nb2;
  uint32_t k, n, n_experts, n_used, b_ne1, n_tokens, flags, pad;
} mf_compute_mul_mat_id_request;
/* Dual-slab (L1 hot slab + Zero-Copy GPU-Direct Host-DRAM L2 slab) MUL_MAT_ID:
 * expert IDs with bit 30 (0x40000000) index as_l2[id & 0x3FFFFFFF] (< n_l2_experts). */
typedef struct mf_compute_mul_mat_id_l2_request {
  mf_compute_mul_mat_id_request base;
  uint64_t as_l2;
  uint32_t n_l2_experts, l2_pad;
} mf_compute_mul_mat_id_l2_request;
#endif
