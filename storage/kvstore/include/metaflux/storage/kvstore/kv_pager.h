#ifndef METAFLUX_TRANSPORTS_KV_PAGER_H
#define METAFLUX_TRANSPORTS_KV_PAGER_H

/*
 * MetaFlux Transport Layer (P2) — Virtual KV Tiered Pager & Sparse Top-K Async
 * Prefetch Engine (pure C17).
 *
 * Design:
 *   - Hot tier: one contiguous 4 KiB-aligned slab (optionally imported into GPU
 *     via VK_EXT_external_memory_host / KFD for zero-copy single-DMA NVMe->GPU).
 *   - Cold tier: fixed-page direct-I/O NVMe backing file via MetaFlux::TransportBlockIo.
 *   - Auto-configured directly from mf_nvme_optimal_config_v1 (chunk_bytes, read_qd,
 *     write_qd, hot_pool_bytes, fixed_buffer_budget_bytes, min_sparse_ctx_tokens).
 *   - Two-stage begin_prefetch / finish_prefetch overlaps layer L+1 Top-K NVMe DMA
 *     with layer L GPU attention compute.
 */

#include <stddef.h>
#include <stdint.h>

#include "metaflux/contracts/storage/storage.h"
#include "metaflux/storage/kvstore/kvstore.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MF_VKV_MAX_PREFETCH_BATCH 96U
/* Bit 29 of hot_slot_id marks a zero-copy GPU-Direct Host-DRAM L2 slot
 * (index = hot_slot_id & ~MF_VKV_SLOT_L2_BIT, base VA = stats.l2_gpu_va). */
#define MF_VKV_SLOT_L2_BIT UINT32_C(0x20000000)

typedef struct mf_kv_pager mf_kv_pager_t;

/* Optional GPU registration hook for the hot-pool slab (e.g.
 * mf_vk_direct_register_host_range / VK_EXT_external_memory_host).
 * Returns 0 on success with *out_base_gpu_va set. */
typedef int (*mf_kv_gpu_register_fn)(void* user_ctx, const void* host_ptr,
                                     size_t bytes, uint64_t* out_base_gpu_va);
/* Optional GPU unregistration hook called before freeing registered slabs
 * (prevents dangling VK_EXT_external_memory_host / HMM userptr BOs on close). */
typedef void (*mf_kv_gpu_unregister_fn)(void* user_ctx, const void* host_ptr,
                                        size_t bytes);

typedef struct mf_vkv_page_id_s {
  uint64_t seq_id;
  uint32_t layer_id;
  uint32_t chunk_idx;
} mf_vkv_page_id_t;

typedef struct mf_vkv_slot_view_s {
  void* host_ptr;
  uint64_t gpu_va; /* 0 if no GPU registration hook provided */
  uint32_t hot_slot_id;
  uint32_t byte_len;
  uint8_t was_hot_hit;
  uint8_t reserved[7];
} mf_vkv_slot_view_t;

typedef struct mf_kv_pager_opts_s {
  const char* pager_dir;
  const char* cache_dir; /* optional; NULL uses default */
  const mf_nvme_optimal_config_v1* explicit_config; /* NULL => auto resolve */
  mf_kv_gpu_register_fn gpu_register;
  void* gpu_register_ctx;
  uint32_t override_page_bytes;     /* 0 => optimal_config.chunk_bytes */
  uint64_t override_hot_pool_bytes; /* 0 => optimal_config.hot_pool_bytes */
  uint64_t override_cold_cap_bytes; /* 0 => derive from disk_quota_bytes */
  uint32_t max_virtual_pages;       /* 0 => default 65536 */
  /* Host-DRAM L2 page cache between NVMe and the (GPU-visible) hot slab. Keeps the
   * GPU-visible range small while serving repeated cold pages by memcpy instead of
   * NVMe reads. 0 => disabled. Contents are keyed by cold slot and invalidated on
   * every cold-slot rewrite/free. */
  uint64_t l2_cache_bytes;
  uint8_t quick_calibrate;
  uint8_t skip_calibration;
  /* When non-zero and gpu_register != NULL, register the host-DRAM L2 slab into
   * GPU BDA space (l2_gpu_va) so L2 hits and cold NVMe->L2 DMAs execute with
   * zero L2<->L1 CPU memcpy and zero L1 hot-slab evictions. */
  uint8_t l2_gpu_direct;
  mf_kv_gpu_unregister_fn gpu_unregister;
  /* Optional caller-owned Tier-1 GPU-native BO (e.g., HostCached / RebarUnified)
   * sized >= override_hot_pool_bytes. When set alongside l2_gpu_direct=1, kv_pager
   * binds Tier-1 directly to it (caller owns allocation lifetime) and auto-promotes
   * Zipfian-hot L2 pages (hits >= l1_promote_threshold) into Tier-1 L1 with 0 NVMe writeback. */
  void* l1_external_host_ptr;
  uint64_t l1_external_gpu_va;
  uint32_t l1_promote_threshold; /* 0 => disabled; >= 1 => promote on Nth L2 hit */
} mf_kv_pager_opts_t;

typedef struct mf_kv_pager_stats_s {
  uint32_t page_bytes;
  uint32_t hot_slot_count;
  uint32_t cold_slot_count;
  uint32_t resident_pages;
  uint32_t cold_pages;
  uint32_t pinned_pages;
  uint32_t total_virtual_pages;
  uint32_t min_sparse_ctx_tokens;
  uint64_t hot_pool_bytes;
  uint64_t cold_cap_bytes;
  uint64_t hot_hits;
  uint64_t cold_faults;
  uint64_t prefetch_batches;
  uint64_t prefetch_dma_pages;
  uint64_t evictions;
  uint64_t dirty_writebacks;
  uint64_t clean_evictions_skipped;
  uint64_t bytes_dma_read;
  uint64_t bytes_dma_written;
  uint64_t l2_hits;        /* cold pages served from the DRAM L2 cache */
  uint64_t l2_cache_bytes; /* configured L2 capacity */
  uint64_t base_gpu_va;
  uint8_t gpu_va_registered;
  uint8_t fixed_buffers_registered;
  uint8_t using_io_uring;
  uint8_t using_o_direct;
  uint64_t l2_gpu_va;             /* GPU BDA of l2_base when l2_gpu_direct active */
  uint64_t l2_zero_copy_hits;     /* L2 hits served directly via l2_gpu_va (0 B copy) */
  uint8_t l2_gpu_va_registered;
  uint64_t l1_promotions;         /* hot L2 pages promoted to Tier-1 GPU-native L1 */
  uint8_t l1_external_backing;    /* 1 if Tier-1 uses caller-owned GPU-native L1 BO */
} mf_kv_pager_stats_t;

/* Caller-allocated opaque-sized handle for a two-stage overlapped Top-K prefetch wave. */
typedef struct mf_kv_prefetch_handle_s {
  uint32_t req_count;
  uint32_t io_count;
  uint32_t io_count_indirect;
  uint32_t active;
  mf_vkv_page_id_t req_pages[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t req_entry_idx[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t req_slot_id[MF_VKV_MAX_PREFETCH_BATCH];
  uint8_t req_was_hit[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t io_entry_idx[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t io_l2_slot[MF_VKV_MAX_PREFETCH_BATCH]; /* UINT32_MAX => L1 slab, else direct L2 slot */
  mf_kv_chunk_req_v1 io_reqs[MF_VKV_MAX_PREFETCH_BATCH];
  mf_kv_status_v1 io_statuses[MF_VKV_MAX_PREFETCH_BATCH];
  mf_kv_batch_v1 batch;
} mf_kv_prefetch_handle_t;

void mf_kv_pager_opts_init_default(mf_kv_pager_opts_t* out_opts,
                                   const char* pager_dir);

int mf_kv_pager_open(const mf_kv_pager_opts_t* opts, mf_kv_pager_t** out_pager);
void mf_kv_pager_close(mf_kv_pager_t* pager);

/* Allocate/pin a hot slot for writing KV data (marks page dirty; evicts LRU
 * unpinned victim to NVMe automatically if hot pool is full). Caller MUST
 * unpin when write completes. */
int mf_kv_pager_acquire_write(mf_kv_pager_t* pager, mf_vkv_page_id_t page_id,
                              mf_vkv_slot_view_t* out_slot);

/* Bulk-write up to MF_VKV_MAX_PREFETCH_BATCH newly packed 4 KiB-aligned pages
 * directly to the NVMe cold tier in a single async io_uring write wave (wQD>=32)
 * without polluting or evicting the GPU hot slab. */
int mf_kv_pager_store_cold_batch(mf_kv_pager_t* pager,
                                 const mf_vkv_page_id_t* page_ids,
                                 void* const* aligned_page_bufs,
                                 uint32_t count);

/* Two-stage non-blocking bulk cold store for double-buffered CPU pack / NVMe DMA
 * overlap (uses the same caller-allocated mf_kv_prefetch_handle_t). */
int mf_kv_pager_begin_store_cold_batch(mf_kv_pager_t* pager,
                                       const mf_vkv_page_id_t* page_ids,
                                       void* const* aligned_page_bufs,
                                       uint32_t count,
                                       mf_kv_prefetch_handle_t* out_handle);

int mf_kv_pager_finish_store_cold_batch(mf_kv_pager_t* pager,
                                        mf_kv_prefetch_handle_t* handle);

/* Pre-seed already-stored cold pages into the host-DRAM L2 cache from
 * caller-owned page buffers (e.g., sink/recent pages still hot in cold-ingest
 * staging RAM) so Turn-1 Token-0 avoids immediate NVMe read-back faults.
 * Safe no-op when L2 is disabled; returns number of newly seeded pages. */
uint32_t mf_kv_pager_seed_l2_batch(mf_kv_pager_t* pager,
                                   const mf_vkv_page_id_t* page_ids,
                                   void* const* page_bufs,
                                   uint32_t count);

/* Stage 1 (Non-blocking): Submit async NVMe->ImportedHost DMA for all cold
 * pages in a layer's Top-K sparse attention set; hot pages are pinned immediately. */
int mf_kv_pager_begin_prefetch(mf_kv_pager_t* pager,
                               const mf_vkv_page_id_t* pages, uint32_t count,
                               uint64_t deadline_ns,
                               mf_kv_prefetch_handle_t* out_handle);

/* Deferred Slab->L2 copy batch produced by mf_kv_pager_finish_prefetch_deferred_l2
 * so cold-miss L2 population can run asynchronously on a background worker while
 * the GPU executes attention on the already-pinned hot-slab pages. */
typedef struct mf_kv_l2_copy_batch_s {
  uint32_t count;
  uint32_t victim_slot[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t cold_slot[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t hot_slot[MF_VKV_MAX_PREFETCH_BATCH];
  uint32_t entry_idx[MF_VKV_MAX_PREFETCH_BATCH];
} mf_kv_l2_copy_batch_t;

/* Stage 2: Complete all in-flight NVMe DMAs and return pinned slot views
 * (host_ptr + gpu_va) ready for immediate GPU attention dispatch. */
int mf_kv_pager_finish_prefetch(mf_kv_pager_t* pager,
                                mf_kv_prefetch_handle_t* handle,
                                mf_vkv_slot_view_t* out_slots);

/* Stage 2 (deferred L2): Same as mf_kv_pager_finish_prefetch, except any newly
 * DMA'd pages destined for the host-DRAM L2 cache are kept pinned and returned in
 * out_l2_batch so the caller can complete Slab->L2 copying off the critical path
 * via mf_kv_pager_complete_l2_insert(). */
int mf_kv_pager_finish_prefetch_deferred_l2(mf_kv_pager_t* pager,
                                            mf_kv_prefetch_handle_t* handle,
                                            mf_vkv_slot_view_t* out_slots,
                                            mf_kv_l2_copy_batch_t* out_l2_batch);

/* Execute deferred Slab->L2 copies, publish L2 entries, and release the extra
 * copy-out pins reserved by mf_kv_pager_finish_prefetch_deferred_l2(). */
void mf_kv_pager_complete_l2_insert(mf_kv_pager_t* pager,
                                    mf_kv_l2_copy_batch_t* batch);

/* Stage 2 (speculative): Complete in-flight NVMe DMAs (populating hot slab & L2)
 * and immediately release all pins acquired by handle in O(1) without hash lookups. */
int mf_kv_pager_finish_prefetch_unpin(mf_kv_pager_t* pager,
                                      mf_kv_prefetch_handle_t* handle);

/* Release pins acquired by acquire_write / finish_prefetch so slots become
 * eligible for LRU eviction to NVMe. */
int mf_kv_pager_unpin_batch(mf_kv_pager_t* pager,
                            const mf_vkv_page_id_t* pages, uint32_t count);

/* O(1) release of pins recorded in a completed prefetch handle plus optional
 * ephemeral page discard in a single mutex acquisition (0 hash lookups for pins). */
int mf_kv_pager_release_handle(mf_kv_pager_t* pager,
                               const mf_kv_prefetch_handle_t* handle,
                               int has_discard,
                               mf_vkv_page_id_t discard_page_id);

/* O(1) zero-tombstone ephemeral hot-slot acquire for an incomplete growing tail
 * page: pins one hot slab slot without inserting into pager->pages[] hash table. */
int mf_kv_pager_acquire_ephemeral_slot(mf_kv_pager_t* pager,
                                       mf_vkv_slot_view_t* out_slot);

/* O(1) release of handle pins plus an ephemeral hot slot (UINT32_MAX = none)
 * in a single mutex acquisition with zero hash lookups and zero tombstones. */
int mf_kv_pager_release_handle_ephemeral(mf_kv_pager_t* pager,
                                         const mf_kv_prefetch_handle_t* handle,
                                         uint32_t ephemeral_hot_slot);

/* Explicitly spill an unpinned resident page to NVMe cold tier (skips NVMe
 * write if clean and already backed on NVMe). */
int mf_kv_pager_evict_page(mf_kv_pager_t* pager, mf_vkv_page_id_t page_id);

/* Discard an unpinned ephemeral page (e.g. an incomplete growing tail page)
 * releasing its hot/cold slot immediately with zero NVMe writeback. */
int mf_kv_pager_discard_page(mf_kv_pager_t* pager, mf_vkv_page_id_t page_id);

/* Free all virtual pages (hot + cold) belonging to a finished sequence. */
uint32_t mf_kv_pager_free_sequence(mf_kv_pager_t* pager, uint64_t seq_id);

/* Filter speculative candidate pages: copies pages that are NOT already cached
 * in the host-DRAM L2 tier (i.e., pages that still require NVMe DMA) into
 * out_pages and returns the filtered count. When L2 is disabled, copies all. */
uint32_t mf_kv_pager_filter_l2_misses(const mf_kv_pager_t* pager,
                                      const mf_vkv_page_id_t* in_pages,
                                      uint32_t count,
                                      mf_vkv_page_id_t* out_pages);

/* Select score-ranked speculative runner-up pages under a strict NVMe cold-DMA
 * budget: promotes already-resident and host-DRAM L2-warm pages unconditionally
 * (zero extra NVMe I/O; L2->Slab copy hides behind GPU compute), while capping
 * cold NVMe-miss promotions to cold_budget. Returns count written (<= max_out). */
uint32_t mf_kv_pager_select_spec_runners(const mf_kv_pager_t* pager,
                                         const mf_vkv_page_id_t* in_pages,
                                         uint32_t count,
                                         uint32_t max_out,
                                         uint32_t cold_budget,
                                         mf_vkv_page_id_t* out_pages);

void mf_kv_pager_get_stats(const mf_kv_pager_t* pager,
                           mf_kv_pager_stats_t* out_stats);

const mf_nvme_optimal_config_v1* mf_kv_pager_get_config(
    const mf_kv_pager_t* pager);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_TRANSPORTS_KV_PAGER_H */
