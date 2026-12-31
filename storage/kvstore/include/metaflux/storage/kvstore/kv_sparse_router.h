#ifndef METAFLUX_TRANSPORTS_KV_SPARSE_ROUTER_H
#define METAFLUX_TRANSPORTS_KV_SPARSE_ROUTER_H

/*
 * MetaFlux Transport Layer (P3) — DeepSelect-Style Top-K Sparse KV Router &
 * Pipelined Layer-Overlap Controller over mf_kv_pager_t (pure C17).
 *
 * Maintains a compact per-page landmark vector index in RAM (~0.4% of KV size)
 * to select [attention_sinks + top_k_cold + recent_window] chunks from 64K-256K+
 * virtual contexts and drive double-buffered async NVMe->ImportedHost prefetch
 * overlapped with layer-L GPU attention compute.
 */

#include <stddef.h>
#include <stdint.h>

#include "metaflux/storage/kvstore/kv_pager.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MF_SPARSE_MAX_SELECTED MF_VKV_MAX_PREFETCH_BATCH

typedef struct mf_kv_sparse_router mf_kv_sparse_router_t;

typedef struct mf_kv_sparse_router_opts_s {
  uint32_t summary_dim;           /* landmark vector dimension (e.g. 64 or 128) */
  uint32_t tokens_per_page;       /* tokens represented per KV page (e.g. 64) */
  uint32_t sink_pages;            /* leading sink pages always retained (e.g. 1..2) */
  uint32_t recent_pages;          /* trailing local window pages always retained */
  uint32_t min_sparse_ctx_tokens; /* 0 => inherit from pager optimal_config */
  uint32_t max_indexed_pages;     /* 0 => default 65536 */
} mf_kv_sparse_router_opts_t;

typedef struct mf_kv_sparse_selection_s {
  mf_vkv_page_id_t pages[MF_SPARSE_MAX_SELECTED];
  float scores[MF_SPARSE_MAX_SELECTED];
  uint32_t count;
  uint32_t evaluated_pages;
  uint32_t total_ctx_tokens;
  uint8_t dense_bypass; /* 1 if context < min_sparse_ctx_tokens */
  uint8_t reserved[3];
} mf_kv_sparse_selection_t;

typedef struct mf_kv_sparse_router_stats_s {
  uint32_t indexed_pages;
  uint32_t summary_dim;
  uint32_t min_sparse_ctx_tokens;
  uint64_t select_calls;
  uint64_t sparse_calls;
  uint64_t dense_bypass_calls;
  uint64_t total_pages_evaluated;
  uint64_t total_pages_selected;
} mf_kv_sparse_router_stats_t;

/* Double-buffered pipelined overlap controller for layer-by-layer decode. */
typedef struct mf_kv_sparse_pipeline_s {
  mf_kv_pager_t* pager;
  mf_kv_sparse_router_t* router;
  mf_kv_prefetch_handle_t handles[2];
  mf_kv_sparse_selection_t selections[2];
  uint8_t slot_active[2];
  uint32_t cur_buf;
  uint64_t overlap_launches;
} mf_kv_sparse_pipeline_t;

/* Multi-depth (up to 8 concurrent io_uring waves) lookahead pipeline controller:
 * keeps L+1..L+depth concurrently in flight in the NVMe controller so the multi-channel
 * WD_BLACK SN7100 1TB never drains to QD=0 between layers (ideal with GPU-Direct L2!). */
#define MF_SPARSE_PIPELINE_MAX_DEPTH 8U

typedef struct mf_kv_sparse_pipeline_deep_s {
  mf_kv_pager_t* pager;
  mf_kv_sparse_router_t* router;
  mf_kv_prefetch_handle_t handles[MF_SPARSE_PIPELINE_MAX_DEPTH];
  mf_kv_sparse_selection_t selections[MF_SPARSE_PIPELINE_MAX_DEPTH];
  uint8_t slot_active[MF_SPARSE_PIPELINE_MAX_DEPTH];
  uint32_t depth;
  uint32_t head;
  uint32_t tail;
  uint32_t in_flight;
  uint64_t overlap_launches;
} mf_kv_sparse_pipeline_deep_t;

void mf_kv_sparse_router_opts_init_default(mf_kv_sparse_router_opts_t* out_opts,
                                           uint32_t summary_dim,
                                           uint32_t tokens_per_page);

int mf_kv_sparse_router_create(const mf_kv_sparse_router_opts_t* opts,
                               const mf_kv_pager_t* pager,
                               mf_kv_sparse_router_t** out_router);
void mf_kv_sparse_router_destroy(mf_kv_sparse_router_t* router);

/* When enabled on BF16-capable CPUs, keeps only compact 256 B/page BF16 landmarks
 * for fast layers (< 256) and skips FP32 score refinement on selected pages. */
void mf_kv_sparse_router_set_approx_scores(mf_kv_sparse_router_t* router,
                                           int enable);

/* Register or update a KV page's compact landmark vector (mean/summary key). */
int mf_kv_sparse_router_register_page(mf_kv_sparse_router_t* router,
                                      mf_vkv_page_id_t page_id,
                                      const float* landmark_vec,
                                      uint32_t token_count);

/* Remove all landmark entries belonging to a finished sequence. */
uint32_t mf_kv_sparse_router_free_sequence(mf_kv_sparse_router_t* router,
                                           uint64_t seq_id);

/* Remove landmark entries for (seq_id, layer_id) with chunk_idx >= keep_chunks
 * so shorter/branched turns never select stale trailing pages as recent_pages. */
uint32_t mf_kv_sparse_router_truncate_layer(mf_kv_sparse_router_t* router,
                                            uint64_t seq_id,
                                            uint32_t layer_id,
                                            uint32_t keep_chunks);

/* Select [sinks + top_k_cold + recent] pages for (seq_id, layer_id) using
 * dot-product similarity against query_vec[summary_dim]. */
int mf_kv_sparse_router_select(mf_kv_sparse_router_t* router, uint64_t seq_id,
                               uint32_t layer_id, const float* query_vec,
                               uint32_t top_k_cold,
                               mf_kv_sparse_selection_t* out_sel);

/* Extended selection that also emits up to spec_extra highest-scoring runner-up
 * middle pages (ranks top_k_cold .. top_k_cold+spec_extra-1) for cross-layer
 * speculative NVMe prefetch overlap. */
int mf_kv_sparse_router_select_ex(mf_kv_sparse_router_t* router, uint64_t seq_id,
                                  uint32_t layer_id, const float* query_vec,
                                  uint32_t top_k_cold, uint32_t spec_extra,
                                  mf_kv_sparse_selection_t* out_sel,
                                  mf_vkv_page_id_t* out_runner_ups,
                                  uint32_t* out_runner_up_count);

void mf_kv_sparse_router_get_stats(const mf_kv_sparse_router_t* router,
                                   mf_kv_sparse_router_stats_t* out_stats);

/* Prefetch (seq_id, layer_id)'s compact landmark slice into shared L3 cache
 * from an idle background worker thread during GPU compute overlap. */
void mf_kv_sparse_router_warm_layer(const mf_kv_sparse_router_t* router,
                                    uint64_t seq_id, uint32_t layer_id);

/* Two-stage layer-overlap decode pipeline helpers. */
void mf_kv_sparse_pipeline_init(mf_kv_sparse_pipeline_t* pipe,
                                mf_kv_pager_t* pager,
                                mf_kv_sparse_router_t* router);

/* Prime layer 0: select chunks and submit async NVMe->ImportedHost DMA. */
int mf_kv_sparse_pipeline_prime(mf_kv_sparse_pipeline_t* pipe, uint64_t seq_id,
                                uint32_t layer_id, const float* query_vec,
                                uint32_t top_k_cold, uint64_t deadline_ns);

/* Finish current layer's DMA (returning ready GPU-visible slot views) and
 * immediately launch next_layer's async prefetch when has_next != 0. */
int mf_kv_sparse_pipeline_step(mf_kv_sparse_pipeline_t* pipe, uint64_t seq_id,
                               int has_next, uint32_t next_layer_id,
                               const float* next_query_vec, uint32_t top_k_cold,
                               uint64_t deadline_ns,
                               mf_vkv_slot_view_t* out_cur_slots,
                               uint32_t* out_cur_count,
                               mf_kv_sparse_selection_t* out_cur_sel);

/* Unpin the finished current layer's pages after GPU attention completes. */
int mf_kv_sparse_pipeline_release(mf_kv_sparse_pipeline_t* pipe,
                                  const mf_kv_sparse_selection_t* finished_sel);

/* Multi-depth (1..MF_SPARSE_PIPELINE_MAX_DEPTH) concurrent lookahead pipeline helpers. */
void mf_kv_sparse_pipeline_deep_init(mf_kv_sparse_pipeline_deep_t* pipe,
                                     mf_kv_pager_t* pager,
                                     mf_kv_sparse_router_t* router,
                                     uint32_t depth);
int mf_kv_sparse_pipeline_deep_push(mf_kv_sparse_pipeline_deep_t* pipe,
                                    uint64_t seq_id, uint32_t layer_id,
                                    const float* query_vec, uint32_t top_k_cold,
                                    uint64_t deadline_ns);
int mf_kv_sparse_pipeline_deep_pop(mf_kv_sparse_pipeline_deep_t* pipe,
                                   mf_vkv_slot_view_t* out_cur_slots,
                                   uint32_t* out_cur_count,
                                   mf_kv_sparse_selection_t* out_cur_sel);
int mf_kv_sparse_pipeline_deep_release(mf_kv_sparse_pipeline_deep_t* pipe,
                                       const mf_kv_sparse_selection_t* finished_sel);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_TRANSPORTS_KV_SPARSE_ROUTER_H */
