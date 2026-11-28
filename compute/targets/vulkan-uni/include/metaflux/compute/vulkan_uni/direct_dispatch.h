#ifndef METAFLUX_COMPUTE_VULKAN_UNI_DIRECT_DISPATCH_H
#define METAFLUX_COMPUTE_VULKAN_UNI_DIRECT_DISPATCH_H

#include "metaflux/compute/dispatch.h"
#include "metaflux/contracts/operator/dispatch.h"
#include "metaflux/contracts/operator/gemm.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  MF_VK_WEIGHT_GROUP_SIZE = 32,
  MF_VK_ROW_TILE = 128,
  MF_VK_PACK_SRC_Q4_K = 1,
  MF_VK_PACK_SRC_Q6_K = 2
};

/* Direct Vulkan-Uni runtime lifecycle and memory management. */
int mf_vk_direct_init(void);
mf_compute_context mf_vk_direct_context(void);
uint64_t mf_vk_direct_generation(void);
bool mf_vk_direct_is_wedged(void);
size_t mf_vk_direct_max_buffer_size(void);
uint32_t mf_vk_direct_cu_count(void);

int mf_vk_direct_alloc(size_t bytes, void **out_host, uint64_t *out_va);
int mf_vk_direct_alloc_device(size_t bytes, void **out_host, uint64_t *out_va);
int mf_vk_direct_alloc_host_cached(size_t bytes, void **out_host, uint64_t *out_va);
int mf_vk_direct_free(void *host, size_t bytes);
int mf_vk_direct_register_host_range(const void *ptr, size_t bytes, uint64_t *out_va);
int mf_vk_direct_resolve_host(uint64_t generation, uint64_t va, size_t bytes, void **out_host);
bool mf_vk_direct_is_host_cached(const void *ptr);
bool mf_vk_direct_copy_d2h(void *dst_host, const void *src_mapped, size_t bytes);

/* Graph-level command queue coordination and telemetry. */
void mf_vk_queue_begin_graph(void);
uint64_t mf_vk_queue_graph_epoch(void);
void mf_vk_queue_set_graph_async(bool enabled);
void mf_vk_queue_set_graph_final(bool enabled);
bool mf_vk_queue_is_graph_async(void);
bool mf_vk_queue_flush(void);
uint64_t mf_vk_queue_queued(void);
uint64_t mf_vk_queue_flushes(void);
double mf_vk_queue_wait_seconds(void);
uint64_t mf_vk_measurement_start(void);
void mf_vk_measurement_transfer(uint64_t started);

/* Compute operator execution and weight packing. */
mf_backend_status_v1 mf_compute_vk_execute(mf_compute_context *context, const mf_compute_call *call);
mf_backend_status_v1 mf_compute_vk_invoke(mf_compute_context *context, uint32_t operation,
                                          const void *arguments, size_t argument_size,
                                          void *result, size_t result_size);
mf_backend_status_v1 mf_compute_vk_invoke_format(mf_compute_context *context, uint32_t operation,
                                                 uint32_t format, const void *arguments,
                                                 size_t argument_size, void *result,
                                                 size_t result_size);

bool mf_compute_vk_weights_are_w4(void);
bool mf_compute_vk_pack_weight(const void *source, size_t row_stride, uint32_t k, uint32_t n,
                               mf_compute_decode_row decode, mf_compute_weight *weight);
bool mf_compute_vk_pack_weight_gpu(uint32_t src_format, uint64_t src_va, size_t row_stride,
                                   uint32_t k, uint32_t n, mf_compute_weight *weight);
void mf_compute_vk_release_weight(mf_compute_weight *weight);

bool mf_compute_vk_pack_affine(const void *src, size_t stride, uint32_t k, uint32_t n, bool offsets,
                               mf_compute_decode_affine_row decode, mf_compute_affine_weight *w);
bool mf_compute_vk_pack_affine_u4(const void *src, size_t stride, uint32_t k, uint32_t n,
                                  bool offsets, mf_compute_decode_affine_row decode,
                                  mf_compute_affine_weight *w);
bool mf_compute_vk_pack_affine_i6(const void *src, size_t stride, uint32_t k, uint32_t n,
                                  mf_compute_decode_affine_row decode, mf_compute_affine_weight *w);
bool mf_compute_vk_pack_affine_i6_block256(const void *src, size_t stride, uint32_t k, uint32_t n,
                                           mf_compute_decode_i6_block256_row decode,
                                           mf_compute_affine_weight *w);
bool mf_compute_vk_pack_affine_u4_gpu(uint64_t src_va, size_t stride, uint32_t k, uint32_t n,
                                      mf_compute_affine_weight *w);
bool mf_compute_vk_pack_affine_i6_block256_gpu(uint64_t src_va, size_t stride, uint32_t k,
                                               uint32_t n, mf_compute_affine_weight *w);
void mf_compute_vk_release_affine(mf_compute_affine_weight *w);

const void *mf_compute_vk_activation_scratch(size_t *capacity);
uint64_t mf_compute_vk_activation_scratch_va(void);
bool mf_compute_vk_reserve_activation_f16(uint32_t m, uint32_t k, uint64_t *out_f16_va);
void mf_compute_vk_commit_activation_f16(uint64_t source_va, uint64_t version, uint32_t m,
                                         uint32_t k);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_COMPUTE_VULKAN_UNI_DIRECT_DISPATCH_H */
