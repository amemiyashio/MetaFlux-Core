#ifndef METAFLUX_CONTRACTS_OPERATOR_DISPATCH_H
#define METAFLUX_CONTRACTS_OPERATOR_DISPATCH_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* In-process compute requests. Addresses refer to the caller's live execution
 * resources. Decoder and source bytes are borrowed only during packing. */
typedef void (*mf_compute_decode_row)(const void *, float *, int64_t);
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
typedef struct mf_compute_matmul_result { bool batched; double gpu_seconds; } mf_compute_matmul_result;
typedef struct mf_compute_norm_request {
  uint64_t y, x, gamma;
  uint32_t rows, hidden;
  float eps;
  uint32_t pad;
} mf_compute_norm_request;
typedef struct mf_compute_binary_request {
  uint64_t c, a, b;
  uint32_t n, pad;
} mf_compute_binary_request;
typedef enum mf_compute_binary_kind {
  MF_COMPUTE_ADD_F32, MF_COMPUTE_MUL_F32, MF_COMPUTE_GLU_F32
} mf_compute_binary_kind;
typedef struct mf_compute_rope_request {
  uint64_t dst, src;
  uint32_t rows, n_head, head_dim, n_dims, n_tokens;
  const int32_t *positions;
  float freq_base, freq_scale, attn_factor;
} mf_compute_rope_request;
typedef struct mf_compute_attention_request {
  uint64_t out, q, k, v, mask;
  uint32_t dv, n_kv, n_head, n_head_kv, n_q;
  float scale;
  uint32_t q_st_t, q_st_h, kv_st_k, kv_st_g, mask_st_t, out_st_h, out_st_t, mask_pass;
} mf_compute_attention_request;
typedef enum mf_compute_native_kind { MF_COMPUTE_NATIVE_NONE, MF_COMPUTE_NATIVE_GEMM,
  MF_COMPUTE_NATIVE_NORM, MF_COMPUTE_NATIVE_BINARY } mf_compute_native_kind;
typedef struct mf_compute_native_request {
  mf_compute_native_kind kind;
  const char *symbol;
  uint64_t c,a,b;
  uint32_t m,n,k,rows,hidden,elements;
  float eps;
} mf_compute_native_request;
typedef enum mf_compute_submission { MF_COMPUTE_SUBMIT_FAILED=-1,
  MF_COMPUTE_SUBMIT_UNSUPPORTED=0, MF_COMPUTE_SUBMITTED=1 } mf_compute_submission;
#endif
