#ifndef METAFLUX_TRANSPORTS_KVSTORE_H
#define METAFLUX_TRANSPORTS_KVSTORE_H

#include <stddef.h>
#include <stdint.h>

#include "metaflux/contracts/storage/storage.h"
#include "metaflux/storage/blockio/nvme_selfcheck.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mf_kvstore mf_kvstore_t;

typedef enum mf_kvstore_err_e {
  MF_KV_OK = 0,
  MF_KV_ERR_INVALID_ARG = -1,
  MF_KV_ERR_IO = -2,
  MF_KV_ERR_NOT_FOUND = -3,
  MF_KV_ERR_TOO_SMALL = -4,
  MF_KV_ERR_CORRUPT = -5,
  MF_KV_ERR_DISABLED = -6,
  MF_KV_ERR_READ_ONLY = -7,
  MF_KV_ERR_QUOTA = -8,
  MF_KV_ERR_NOMEM = -9
} mf_kvstore_err_t;

typedef struct mf_kvstore_opts_s {
  const char* store_dir;
  const char* cache_dir; /* optional; NULL uses default XDG/HOME cache dir */
  const mf_nvme_optimal_config_v1* explicit_config; /* NULL => auto resolve */
  const mf_nvme_policy_bounds_v1* policy_bounds;    /* NULL => defaults */
  mf_nvme_gpu_buf_alloc_fn gpu_buf_alloc;           /* optional S1 hook */
  mf_nvme_gpu_buf_free_fn gpu_buf_free;
  void* gpu_buf_ctx;
  uint64_t override_disk_quota_bytes;         /* 0 => use optimal_config */
  uint64_t override_daily_write_budget_bytes; /* 0 => use optimal_config */
  uint64_t segment_cap_bytes;                 /* 0 => derive from quota */
  uint32_t max_entries;                       /* 0 => default 65536 */
  uint8_t quick_calibrate;                    /* 1 => fast bounded calib */
  uint8_t skip_calibration;                   /* 1 => static probe only */
  uint8_t allow_read_only;                    /* 1 => allow READ_ONLY_ONLY */
  uint8_t auto_flush_index_on_close;          /* 1 => flush index on close */
  uint32_t ephemeral_no_crc;                  /* 1 => headerless/no-CRC ephemeral spill mode */
} mf_kvstore_opts_t;

typedef struct mf_kvstore_stats_s {
  uint64_t entry_count;
  uint64_t live_bytes;
  uint64_t segment_cap_bytes;
  uint64_t disk_quota_bytes;
  uint64_t daily_write_budget_bytes;
  uint64_t bytes_written_today;
  uint64_t bytes_read_total;
  uint64_t hit_count;
  uint64_t miss_count;
  uint64_t put_count;
  uint64_t eviction_count;
  uint64_t hotpool_budget_bytes;
  uint64_t hotpool_used_bytes;
  uint32_t hotpool_resident_count;
  uint8_t read_only_active;
  uint8_t tbw_budget_tripped;
  uint8_t reserved[2];
} mf_kvstore_stats_t;

void mf_kvstore_opts_init_default(mf_kvstore_opts_t* out_opts,
                                  const char* store_dir);

/* Deterministic 64-bit content hash for prefix / model keys (pure C17). */
uint64_t mf_kvstore_hash64(const void* data, size_t len);

mf_kv_key_v1 mf_kvstore_make_key(uint16_t namespace_id, uint64_t model_hash,
                                 const void* prefix_bytes, size_t prefix_len,
                                 uint32_t layer_id, uint32_t chunk_index,
                                 uint16_t kv_dtype);

/* Open/create persistent KV store; resolves optimal NVMe config automatically
 * when opts->explicit_config == NULL. */
int mf_kvstore_open(const mf_kvstore_opts_t* opts, mf_kvstore_t** out_store);

void mf_kvstore_close(mf_kvstore_t* store);

int mf_kvstore_put(mf_kvstore_t* store, const mf_kv_key_v1* key,
                   const void* data, uint32_t len);

int mf_kvstore_get(mf_kvstore_t* store, const mf_kv_key_v1* key, void* out_buf,
                   uint32_t out_cap, uint32_t* out_len);

/* Single-copy direct file<->NVMe kvstore transfers (no intermediate heap copy;
 * uses parallel multi-SQE io_uring stripes for multi-MiB blobs). */
int mf_kvstore_put_from_file(mf_kvstore_t* store, const mf_kv_key_v1* key,
                             const char* src_file_path);

int mf_kvstore_get_to_file(mf_kvstore_t* store, const mf_kv_key_v1* key,
                           const char* dst_file_path);

/* Zero-disk-bounce direct fd/memfd<->NVMe transfers (O_DIRECT io_uring DMA
 * directly into/from a caller-owned memfd or seekable rw fd with pipelined
 * hardware CRC32C verification). */
int mf_kvstore_put_from_fd(mf_kvstore_t* store, const mf_kv_key_v1* key,
                           int src_fd);

int mf_kvstore_get_to_fd(mf_kvstore_t* store, const mf_kv_key_v1* key,
                         int dst_fd, uint32_t* out_payload_len);

/* Persistent-mapping variant of mf_kvstore_get_to_fd: reuses a caller-held
 * MAP_SHARED mapping of dst_fd across restores to eliminate per-request
 * mmap/munmap TLB tear-downs and cold shmem page faults. */
int mf_kvstore_get_to_mapped_fd(mf_kvstore_t* store, const mf_kv_key_v1* key,
                                int dst_fd, void** io_map_ptr,
                                size_t* io_map_cap, uint32_t* out_payload_len);

/* Zero-bounce O_DIRECT aligned buffer<->NVMe transfers: eliminates intermediate
 * multi-MiB heap bounce buffers when the caller supplies a 4 KiB-aligned buffer,
 * using pipelined multi-SQE io_uring stripes overlapped with hardware CRC32C.
 * Unaligned pointers transparently delegate to mf_kvstore_put / mf_kvstore_get. */
typedef void (*mf_kvstore_reserved_fn)(void* ctx);

int mf_kvstore_put_aligned(mf_kvstore_t* store, const mf_kv_key_v1* key,
                           const void* aligned_data, uint32_t len);

/* Extended aligned put: in ephemeral_no_crc mode, invokes on_reserved(on_reserved_ctx)
 * immediately after Phase 1 offset reservation unlocks store->mu and BEFORE Phase 2
 * O_DIRECT DMA, allowing callers to serialize LBA reservation order without serializing DMA. */
int mf_kvstore_put_aligned_ex(mf_kvstore_t* store, const mf_kv_key_v1* key,
                              const void* aligned_buf, uint32_t len,
                              mf_kvstore_reserved_fn on_reserved,
                              void* on_reserved_ctx);

typedef struct mf_kv_put_item_v1 {
  const mf_kv_key_v1* key;
  const void*         aligned_data;
  uint32_t            len;
} mf_kv_put_item_v1;

/* Strictly-sequential single-ring batched aligned put: in ephemeral_no_crc mode,
 * reserves contiguous ascending offsets for items[0..count-1] on ONE write lane and
 * submits all stripes in a single ascending-LBA io_uring wave to avoid multi-writer
 * FTL interleaving while sustaining full NVMe write QD. Transparently falls back to
 * per-item mf_kvstore_put_aligned() for non-ephemeral stores or edge cases. */
int mf_kvstore_put_aligned_batch(mf_kvstore_t* store,
                                 const mf_kv_put_item_v1* items,
                                 uint32_t count);

int mf_kvstore_get_aligned(mf_kvstore_t* store, const mf_kv_key_v1* key,
                           void* aligned_out_buf, uint32_t out_cap,
                           uint32_t* out_len);

/* Return largest live entry payload_len (bytes) currently indexed, or 0. */
uint32_t mf_kvstore_max_entry_bytes(const mf_kvstore_t* store);

int mf_kvstore_contains(const mf_kvstore_t* store, const mf_kv_key_v1* key,
                        uint32_t* out_payload_len);

int mf_kvstore_erase(mf_kvstore_t* store, const mf_kv_key_v1* key);

/* Configure a warm LBA reuse floor (bytes) for ephemeral_no_crc stores: while active
 * sessions free and re-allocate tensors (e.g. multi-depth training), retain up to
 * floor_bytes of preallocated segment extents across erases so subsequent puts
 * overwrite the same physical NVMe LBAs in-place instead of triggering ftruncate +
 * fresh extent allocation (which defeats SSD FTL invalidation on non-discard XFS).
 * Pass 0 (the default) to truncate ephemeral segments all the way to 0 when empty. */
void mf_kvstore_set_ephemeral_reuse_floor(mf_kvstore_t* store, uint64_t floor_bytes);

/* Truncate an empty, idle ephemeral_no_crc segment file all the way to 0 bytes
 * (ignoring any configured reuse floor), e.g. on session close or idle reclaim. */
void mf_kvstore_trim_empty(mf_kvstore_t* store);

/* Atomically persist live index to <store_dir>/kvstore.idx. */
int mf_kvstore_flush_index(mf_kvstore_t* store);

/* Hot-pool residency metadata (tracks RAM/GPU hot tier sized by
 * optimal_config.hot_pool_bytes; ready for P2 virtual KV paging). */
int mf_kvstore_hotpool_pin(mf_kvstore_t* store, const mf_kv_key_v1* key,
                           uint32_t byte_len, uint32_t slot_id);
int mf_kvstore_hotpool_unpin(mf_kvstore_t* store, const mf_kv_key_v1* key);
int mf_kvstore_hotpool_lookup(const mf_kvstore_t* store,
                              const mf_kv_key_v1* key, uint32_t* out_slot_id);

void mf_kvstore_get_stats(const mf_kvstore_t* store,
                          mf_kvstore_stats_t* out_stats);

typedef struct mf_kvstore_extent_stats_s {
  uint64_t peak_seg_prealloc_bytes;
  uint64_t peak_write_head_bytes;
  uint64_t peak_max_extent_end_bytes;
  uint64_t peak_live_bytes;
  uint64_t bytes_written_total;
  uint64_t lba_recycled_bytes;
  uint64_t put_reuse_exact;
  uint64_t put_reuse_shrink;
  uint64_t put_reuse_grow;
  uint64_t put_reuse_free_extent;
  uint64_t put_append_new;
  uint64_t free_extent_splits;
  uint64_t prealloc_calls;
  uint64_t prealloc_bytes_total;
  uint64_t truncate_calls;
  uint64_t seq_writes;
  uint64_t rand_jumps;
  uint32_t peak_free_extent_count;
  uint32_t current_free_extent_count;
} mf_kvstore_extent_stats_t;

void mf_kvstore_get_extent_stats(const mf_kvstore_t* store,
                                 mf_kvstore_extent_stats_t* out_stats);

/* Returns 1 when store was opened with ephemeral_no_crc != 0, else 0. */
int mf_kvstore_is_ephemeral(const mf_kvstore_t* store);

const mf_nvme_optimal_config_v1* mf_kvstore_get_config(
    const mf_kvstore_t* store);

const mf_nvme_selfcheck_report_v1* mf_kvstore_get_selfcheck_report(
    const mf_kvstore_t* store);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_TRANSPORTS_KVSTORE_H */
