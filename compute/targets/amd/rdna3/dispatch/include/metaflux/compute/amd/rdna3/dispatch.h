#ifndef METAFLUX_COMPUTE_AMD_RDNA3_DISPATCH_H
#define METAFLUX_COMPUTE_AMD_RDNA3_DISPATCH_H
#include "metaflux/contracts/operator/dispatch.h"
#include "metaflux/compute/dispatch.h"
#include "metaflux/contracts/operator/gemm.h"
#ifdef __cplusplus
extern "C" {
#endif
enum { MF_COMPUTE_WEIGHT_GROUP_SIZE=32, MF_COMPUTE_ROW_TILE=128,
       MF_COMPUTE_GEMV_THREADS=256, MF_COMPUTE_WMMA_MIN_M=16,
       MF_PACK_SRC_Q4_K=1, MF_PACK_SRC_Q6_K=2 };
mf_backend_status_v1 mf_compute_amd_execute(mf_compute_context*, const mf_compute_call*);
bool mf_compute_weights_are_w4(void);
bool mf_compute_pack_affine(const void *,size_t,uint32_t,uint32_t,bool,
                           mf_compute_decode_affine_row,mf_compute_affine_weight *);
bool mf_compute_pack_affine_u4(const void *,size_t,uint32_t,uint32_t,bool,
                               mf_compute_decode_affine_row,mf_compute_affine_weight *);
bool mf_compute_pack_affine_i6(const void *,size_t,uint32_t,uint32_t,
                               mf_compute_decode_affine_row,mf_compute_affine_weight *);
bool mf_compute_pack_affine_i6_block256(const void *,size_t,uint32_t,uint32_t,
                                        mf_compute_decode_i6_block256_row,mf_compute_affine_weight *);
bool mf_compute_pack_affine_u4_gpu(uint64_t src_va, size_t row_stride, uint32_t k, uint32_t n,
                                   mf_compute_affine_weight *);
bool mf_compute_pack_affine_i6_block256_gpu(uint64_t src_va, size_t row_stride, uint32_t k, uint32_t n,
                                            mf_compute_affine_weight *);
void mf_compute_release_affine(mf_compute_affine_weight *);
mf_backend_status_v1 mf_compute_affine_gemm(mf_compute_context *,const mf_gemm_descriptor_t *);
bool mf_compute_pack_weight(const void *, size_t row_stride, uint32_t k, uint32_t n,
                            mf_compute_decode_row, mf_compute_weight *);
bool mf_compute_pack_weight_gpu(uint32_t src_format, uint64_t src_va, size_t row_stride,
                                uint32_t k, uint32_t n, mf_compute_weight *);
void mf_compute_release_weight(mf_compute_weight *);
bool mf_compute_matmul(const mf_compute_matmul_request *, mf_compute_matmul_result *);
bool mf_compute_matmul_prepared(const mf_compute_matmul_request *, mf_compute_matmul_result *, uint64_t input_version);
bool mf_compute_matmul_fused(const mf_compute_matmul_request *, mf_compute_matmul_result *, uint64_t input_version, uint64_t bias_va);
bool mf_compute_matmul_residual_norm(const mf_compute_matmul_residual_norm_request *, mf_compute_matmul_result *);
bool mf_compute_ffn_swiglu(const mf_compute_ffn_swiglu_request *, mf_compute_matmul_result *);
const void *mf_compute_activation_scratch(size_t *capacity);
uint64_t mf_compute_activation_scratch_va(void);
bool mf_compute_reserve_activation_f16(uint32_t m, uint32_t k, uint64_t *out_f16_va);
void mf_compute_commit_activation_f16(uint64_t source_va, uint64_t version, uint32_t m, uint32_t k);
bool mf_compute_norm(const mf_compute_norm_request *);
bool mf_compute_norm_f16(const mf_compute_norm_f16_request *);
bool mf_compute_residual_norm(const mf_compute_residual_norm_request *);
bool mf_compute_residual_norm_f16(const mf_compute_residual_norm_f16_request *);
bool mf_compute_binary(mf_compute_binary_kind, const mf_compute_binary_request *);
bool mf_compute_glu_f16(const mf_compute_glu_f16_request *);
bool mf_compute_rope(const mf_compute_rope_request *);
bool mf_compute_rope_prepared(const mf_compute_rope_request *, uint64_t input_version);
bool mf_compute_rope_kv(const mf_compute_rope_kv_request *);
bool mf_compute_attention(const mf_compute_attention_request *);
bool mf_compute_kv_rows(const mf_compute_kv_rows_request *);
bool mf_compute_get_rows(const mf_compute_get_rows_request *);
bool mf_compute_dense_f32_matmul(const mf_compute_dense_f32_matmul_request *);
bool mf_compute_argmax(const mf_compute_argmax_request *);
bool mf_compute_fill(const mf_compute_fill_request *);
bool mf_compute_pad(const mf_compute_pad_request *);
bool mf_compute_top_k(const mf_compute_top_k_request *);
bool mf_compute_argsort(const mf_compute_argsort_request *);
bool mf_compute_sample_fixed_f32(uint64_t out_tokens, uint64_t out_logprobs, uint64_t probs,
                                 uint64_t seeds, uint64_t positions, uint64_t probs_stride,
                                 uint32_t vocab, uint32_t rows, uint32_t stream_kind);
bool mf_compute_rejection_sample_f32(uint64_t out_tokens, uint64_t out_accepted,
                                     uint64_t target_probs, uint64_t draft_probs,
                                     uint64_t draft_tokens, uint64_t seeds, uint64_t positions,
                                     uint64_t probs_stride, uint32_t vocab, uint32_t rows);
#ifdef __cplusplus
}
#endif
#endif
