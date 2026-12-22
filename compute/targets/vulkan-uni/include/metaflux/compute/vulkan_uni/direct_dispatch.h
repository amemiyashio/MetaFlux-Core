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

/* Model-scoped AMD power policy & telemetry facade (backed by MF_BACKEND_EXT_POWER_V1). */
mf_backend_status_v1 mf_vk_query_power_caps(mf_power_caps_v1 *out_caps);
mf_backend_status_v1 mf_vk_get_power_policy(mf_power_policy_v1 *out_policy);
mf_backend_status_v1 mf_vk_set_power_policy(const mf_power_policy_v1 *policy,
                                            mf_power_telemetry_v1 *out_telemetry);
mf_backend_status_v1 mf_vk_read_power_telemetry(mf_power_telemetry_v1 *out_telemetry);
mf_backend_status_v1 mf_vk_restore_power(void);

int mf_vk_direct_alloc(size_t bytes, void **out_host, uint64_t *out_va);
int mf_vk_direct_alloc_device(size_t bytes, void **out_host, uint64_t *out_va);
int mf_vk_direct_alloc_host_cached(size_t bytes, void **out_host, uint64_t *out_va);
int mf_vk_direct_free(void *host, size_t bytes);
int mf_vk_direct_register_host_range(const void *ptr, size_t bytes, uint64_t *out_va);
int mf_vk_direct_unregister_host_range(const void *ptr, size_t bytes);
int mf_vk_direct_resolve_host(uint64_t generation, uint64_t va, size_t bytes, void **out_host);
bool mf_vk_direct_is_host_cached(const void *ptr);
bool mf_vk_direct_copy_d2h(void *dst_host, const void *src_mapped, size_t bytes);
bool mf_vk_direct_copy_h2d_async(void *dst_mapped, const void *src_host, size_t bytes);

/* Hardware timeline event synchronization for GGML & ZOS async overlap. */
uint64_t mf_vk_event_create(void);
void mf_vk_event_destroy(uint64_t event_handle);
bool mf_vk_event_record(uint64_t event_handle);
bool mf_vk_event_wait_queue(uint64_t event_handle);
bool mf_vk_event_synchronize(uint64_t event_handle);

/* Graph-level command queue coordination and telemetry. */
void mf_vk_queue_begin_graph(void);
uint64_t mf_vk_queue_graph_epoch(void);
void mf_vk_queue_set_graph_async(bool enabled);
void mf_vk_queue_set_graph_final(bool enabled);
bool mf_vk_queue_is_graph_async(void);
bool mf_vk_queue_flush(void);
void mf_vk_queue_submit_async(void);
uint64_t mf_vk_queue_queued(void);
uint64_t mf_vk_queue_flushes(void);
double mf_vk_queue_wait_seconds(void);
uint64_t mf_vk_measurement_start(void);
void mf_vk_measurement_transfer(uint64_t started);

/* Command-graph capture/replay and indirect decode step parameters. */
uint64_t mf_vk_direct_map_epoch(void);
bool mf_vk_graph_capture_supported(void);
bool mf_vk_graph_is_capturing(void);
uint32_t mf_vk_graph_capture_slot(void);
uint32_t mf_vk_graph_capture_next_topk_subslot(void);
bool mf_vk_graph_begin_capture(uint32_t slot_index);
uint64_t mf_vk_graph_end_capture(bool commit);
bool mf_vk_graph_replay(uint64_t graph_handle, bool flush_now);
void mf_vk_graph_destroy(uint64_t graph_handle);
bool mf_vk_step_params_update(const uint32_t *n_kv_arr, const uint32_t *mask_st_t_arr,
                              uint32_t count);
uint64_t mf_vk_step_params_ring_copies(void);
void mf_vk_set_forbid_sync(bool forbid);

/* GPU-resident DeepSelect sparse attention telemetry. */
typedef struct mf_vk_sparse_attn_stats_s {
  uint32_t enabled;
  uint32_t top_k_cold;
  uint32_t min_ctx_tokens;
  uint32_t active_layers;
  uint64_t pages_allocated;
  uint64_t dispatches;
  uint64_t tokens_evaluated;
  uint64_t tokens_selected;
  uint64_t landmark_gpu_va;
} mf_vk_sparse_attn_stats_t;
void mf_vk_direct_sparse_attn_stats(mf_vk_sparse_attn_stats_t *out_stats);
void mf_vk_direct_mark_sparse_tracked(const void *host_base);
void mf_vk_direct_invalidate_sparse_host_range(const void *host_ptr, size_t bytes);

/* Launch indirect NVMe-paged Sparse FlashAttention (D=128, F16 KV, 64-tok pages)
 * directly on a mf_kv_pager_t ImportedHost GPU BDA hot slab. */
bool mf_vk_direct_nvme_paged_flash_attn(uint64_t out_va, uint64_t q_va,
                                        uint64_t pager_slab_va,
                                        uint64_t hot_slot_ids_va,
                                        uint32_t num_selected_slots,
                                        uint32_t total_hot_slots,
                                        uint32_t n_head, uint32_t n_head_kv,
                                        float scale);
bool mf_vk_direct_nvme_paged_flash_attn_ex(uint64_t out_va, uint64_t q_va,
                                           uint64_t pager_slab_va,
                                           uint64_t hot_slot_ids_va,
                                           uint64_t slab_mask_va,
                                           uint64_t sinks_va,
                                           uint32_t num_selected_slots,
                                           uint32_t total_hot_slots,
                                           uint32_t n_head, uint32_t n_head_kv,
                                           uint32_t q_st_t, uint32_t q_st_h,
                                           uint32_t out_st_h, uint32_t out_st_t,
                                           uint32_t out_is_f16, float scale);
bool mf_vk_direct_nvme_paged_flash_attn_quant(uint64_t out_va, uint64_t q_va,
                                              uint64_t pager_slab_va,
                                              uint64_t hot_slot_ids_va,
                                              uint64_t slab_mask_va,
                                              uint64_t sinks_va,
                                              uint32_t num_selected_slots,
                                              uint32_t total_hot_slots,
                                              uint32_t n_head, uint32_t n_head_kv,
                                              uint32_t q_st_t, uint32_t q_st_h,
                                              uint32_t out_st_h, uint32_t out_st_t,
                                              uint32_t out_is_f16, float scale,
                                              uint32_t kv_flags, uint32_t page_bytes);
bool mf_vk_direct_nvme_paged_flash_attn_quant_had(uint64_t out_va, uint64_t q_va,
                                                  uint64_t pager_slab_va,
                                                  uint64_t hot_slot_ids_va,
                                                  uint64_t slab_mask_va,
                                                  uint64_t sinks_va,
                                                  uint64_t had_va, uint32_t had_dim,
                                                  uint32_t num_selected_slots,
                                                  uint32_t total_hot_slots,
                                                  uint32_t n_head, uint32_t n_head_kv,
                                                  uint32_t q_st_t, uint32_t q_st_h,
                                                  uint32_t out_st_h, uint32_t out_st_t,
                                                  uint32_t out_is_f16, float scale,
                                                  uint32_t kv_flags, uint32_t page_bytes);
bool mf_vk_direct_nvme_paged_flash_attn_quant_had_nq(uint64_t out_va, uint64_t q_va,
                                                     uint64_t pager_slab_va,
                                                     uint64_t hot_slot_ids_va,
                                                     uint64_t slab_mask_va,
                                                     uint64_t sinks_va,
                                                     uint64_t had_va, uint32_t had_dim,
                                                     uint32_t num_selected_slots,
                                                     uint32_t total_hot_slots,
                                                     uint32_t n_head, uint32_t n_head_kv,
                                                     uint32_t n_q,
                                                     uint32_t q_st_t, uint32_t q_st_h,
                                                     uint32_t out_st_h, uint32_t out_st_t,
                                                     uint32_t out_is_f16, float scale,
                                                     uint32_t kv_flags, uint32_t page_bytes);
bool mf_vk_direct_nvme_paged_flash_attn_l2(uint64_t out_va, uint64_t q_va,
                                           uint64_t pager_slab_va,
                                           uint64_t l2_slab_va,
                                           uint64_t hot_slot_ids_va,
                                           uint64_t slab_mask_va,
                                           uint64_t sinks_va,
                                           uint64_t had_va, uint32_t had_dim,
                                           uint32_t num_selected_slots,
                                           uint32_t total_hot_slots,
                                           uint32_t n_head, uint32_t n_head_kv,
                                           uint32_t n_q,
                                           uint32_t q_st_t, uint32_t q_st_h,
                                           uint32_t out_st_h, uint32_t out_st_t,
                                           uint32_t out_is_f16, float scale,
                                           uint32_t kv_flags, uint32_t page_bytes);

/* General-purpose Wave32 CoopMat 64x128x32 FP16->FP32 GEMM over arbitrary GPU BDA
 * (Tier-1 HostCached L1 or Tier-2 ImportedHost Zero-Copy L2). Supports strided column-tile
 * output (ld_d, col_offset), strided K-slice input (ld_a), flags bit 0 = NO_BARRIER for
 * overlapping disjoint tiles, and flags bit 1 = ACCUMULATE_D (D += alpha * A * B) for 2D
 * K-split out-of-core GEMM. */
bool mf_vk_direct_gemm_f16_coopmat_ex(uint64_t a_va, uint64_t b_va, uint64_t d_va,
                                      uint32_t m, uint32_t n, uint32_t k,
                                      uint32_t ld_d, uint32_t col_offset,
                                      float alpha, uint32_t flags);
bool mf_vk_direct_gemm_f16_coopmat_strided(uint64_t a_va, uint64_t b_va, uint64_t d_va,
                                           uint32_t m, uint32_t n, uint32_t k,
                                           uint32_t ld_a, uint32_t ld_d, uint32_t col_offset,
                                           float alpha, uint32_t flags);

/* Batch-invariant uint32 fixed-point Philox4x32-10 sampling & exact int64 rejection sampling. */
bool mf_vk_sample_fixed_f32(uint64_t out_tokens_va, uint64_t out_logprobs_va, uint64_t probs_va,
                            uint64_t seeds_va, uint64_t positions_va, uint64_t probs_stride,
                            uint32_t vocab, uint32_t rows, uint32_t stream_kind);
bool mf_vk_rejection_sample_f32(uint64_t out_tokens_va, uint64_t out_accepted_va,
                                uint64_t target_probs_va, uint64_t draft_probs_va,
                                uint64_t draft_tokens_va, uint64_t seeds_va, uint64_t positions_va,
                                uint64_t probs_stride, uint32_t vocab, uint32_t rows);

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
bool mf_compute_vk_lookup_activation_f16(uint64_t source_va, uint64_t version, uint32_t m,
                                         uint32_t k, uint64_t *out_f16_va);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_COMPUTE_VULKAN_UNI_DIRECT_DISPATCH_H */
