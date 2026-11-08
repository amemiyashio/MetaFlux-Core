#ifndef METAFLUX_COMPUTE_AMD_RDNA3_DISPATCH_H
#define METAFLUX_COMPUTE_AMD_RDNA3_DISPATCH_H
#include "metaflux/contracts/operator/dispatch.h"
#include "metaflux/compute/dispatch.h"
#ifdef __cplusplus
extern "C" {
#endif
enum { MF_COMPUTE_WEIGHT_GROUP_SIZE=32, MF_COMPUTE_ROW_TILE=128,
       MF_COMPUTE_GEMV_THREADS=256, MF_COMPUTE_WMMA_MIN_M=16 };
mf_compute_context mf_compute_amd_context(void);
mf_compute_context mf_compute_amd_native_context(void);
bool mf_compute_weights_are_w4(void);
bool mf_compute_pack_weight(const void *, size_t row_stride, uint32_t k, uint32_t n,
                            mf_compute_decode_row, mf_compute_weight *);
void mf_compute_release_weight(mf_compute_weight *);
bool mf_compute_matmul(const mf_compute_matmul_request *, mf_compute_matmul_result *);
const void *mf_compute_activation_scratch(size_t *capacity);
uint64_t mf_compute_activation_scratch_va(void);
bool mf_compute_norm(const mf_compute_norm_request *);
bool mf_compute_binary(mf_compute_binary_kind, const mf_compute_binary_request *);
bool mf_compute_rope(const mf_compute_rope_request *);
bool mf_compute_attention(const mf_compute_attention_request *);
mf_compute_submission mf_compute_submit_native(const mf_compute_native_request *);
#ifdef __cplusplus
}
#endif
#endif
