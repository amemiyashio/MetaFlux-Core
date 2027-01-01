#define _GNU_SOURCE

#include "metaflux/storage/kvstore/kvstore.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "metaflux/storage/blockio/blockio.h"

#define MF_KVSTORE_ALIGN 4096U
#define MF_KVSTORE_HDR_STRIDE 4096U
#define MF_KVSTORE_REC_MAGIC 0x4D464B56U /* 'MFKV' */
#define MF_KVSTORE_IDX_MAGIC 0x4D464958U /* 'MFIX' */
#define MF_KVSTORE_IDX_VERSION 1U
#define MF_KVSTORE_DEFAULT_MAX_ENTRIES 65536U
#define MF_KVSTORE_DEFAULT_SEG_CAP (64ULL * 1024ULL * 1024ULL)
#define MF_KVSTORE_IO_TIMEOUT_NS (15000ULL * 1000ULL * 1000ULL)
#define MF_KVSTORE_STRIPE_BYTES (1024U * 1024U) /* 1 MiB parallel io_uring stripe */
#define MF_KVSTORE_EPHEMERAL_READ_STRIPE_BYTES (2U * 1024U * 1024U) /* 2 MiB ephemeral read stripe (8 SQEs / 16 MiB, peak 6.37 GB/s) */
#define MF_KVSTORE_EPHEMERAL_WRITE_STRIPE_BYTES (4U * 1024U * 1024U) /* 4 MiB ephemeral write stripe (4 SQEs / 16 MiB, 16 SQEs / 4-tensor batch) */
#define MF_KVSTORE_WAVE_MAX_SQES 128U /* 128-SQE stack-fast sliding-window io_uring batch */
#define MF_KVSTORE_READ_LANES 8U
#define MF_KVSTORE_WRITE_LANES 6U
#define MF_KVSTORE_MAX_BATCH_PUT 8U
#define MF_KVSTORE_MAX_FREE_EXTENTS 16384U

static uint32_t crc32c_update(uint32_t acc, const void* data, size_t len);

static int bio_transfer_parallel_ex(mf_blockio_t* bio, mf_kv_io_op_t op,
                                    uint64_t file_offset, void* aligned_buf,
                                    uint64_t total_len, uint32_t stripe_bytes,
                                    int use_exec_sync) {
  if (total_len <= stripe_bytes) {
    return mf_blockio_rw_sync(bio, op, file_offset, aligned_buf,
                              (uint32_t)total_len,
                              use_exec_sync ? 0ULL : MF_KVSTORE_IO_TIMEOUT_NS);
  }
  uint8_t* base = (uint8_t*)aligned_buf;
  uint64_t done = 0ULL;
  mf_kv_chunk_req_v1 reqs[MF_KVSTORE_WAVE_MAX_SQES];
  mf_kv_status_v1 statuses[MF_KVSTORE_WAVE_MAX_SQES];

  while (done < total_len) {
    uint32_t n = 0U;
    while (done < total_len && n < MF_KVSTORE_WAVE_MAX_SQES) {
      uint64_t rem = total_len - done;
      uint32_t chunk = (rem > stripe_bytes) ? stripe_bytes : (uint32_t)rem;
      reqs[n].file_offset = file_offset + done;
      reqs[n].buffer = base + done;
      reqs[n].byte_len = chunk;
      reqs[n].flags = 0U;
      reqs[n].user_tag = n;
      done += chunk;
      n++;
    }
    mf_kv_batch_v1 batch;
    batch.items = reqs;
    batch.count_ptr = &n;
    batch.capacity = n;
    batch.op = (uint32_t)op;
    batch.results = statuses;
    batch.deadline_ns = 0ULL;

    if (use_exec_sync) {
      if (mf_blockio_exec_sync(bio, &batch) != 0) return -1;
    } else {
      if (mf_blockio_submit(bio, &batch) != 0) return -1;
      if (mf_blockio_finish(bio, &batch) != 0) return -1;
    }
    for (uint32_t i = 0U; i < n; ++i) {
      if (statuses[i].code != MF_KV_IO_SUCCESS ||
          statuses[i].bytes_transferred != reqs[i].byte_len) {
        return -1;
      }
    }
  }
  return 0;
}

static int bio_transfer_parallel(mf_blockio_t* bio, mf_kv_io_op_t op,
                                 uint64_t file_offset, void* aligned_buf,
                                 uint64_t total_len) {
  return bio_transfer_parallel_ex(bio, op, file_offset, aligned_buf, total_len,
                                  MF_KVSTORE_STRIPE_BYTES, 0);
}

static int bio_transfer_ephemeral(mf_blockio_t* bio, mf_kv_io_op_t op,
                                  uint64_t file_offset, void* aligned_buf,
                                  uint64_t total_len) {
  const uint32_t stripe = (op == MF_KV_IO_WRITE)
                              ? MF_KVSTORE_EPHEMERAL_WRITE_STRIPE_BYTES
                              : MF_KVSTORE_EPHEMERAL_READ_STRIPE_BYTES;
  /* Use single-syscall exec_sync whenever the transfer fits in one ring wave (<= 64 SQEs)
   * to avoid an extra io_uring_enter syscall per ephemeral read/write; larger transfers
   * stay on sliding-window submit/finish waves. */
  const int use_exec_sync =
      (op == MF_KV_IO_WRITE) || (total_len <= (uint64_t)stripe * UINT64_C(64));
  return bio_transfer_parallel_ex(bio, op, file_offset, aligned_buf, total_len,
                                  stripe, use_exec_sync);
}

typedef struct kv_stream_crc_ctx_s {
  const uint8_t* base;
  const mf_kv_chunk_req_v1* reqs;
  uint8_t* done;
  uint64_t payload_len;
  uint32_t hdr_offset_idx; /* 1 when item 0 is header, 0 otherwise */
  uint32_t n_pay;
  uint32_t crc_limit;
  uint32_t crc_next;
  uint32_t crc_acc;
} kv_stream_crc_ctx_t;

static void kv_read_crc_cb(uint32_t item_idx, uint32_t bytes_transferred, void* arg) {
  (void)bytes_transferred;
  kv_stream_crc_ctx_t* c = (kv_stream_crc_ctx_t*)arg;
  if (item_idx < c->hdr_offset_idx) return;
  const uint32_t p = item_idx - c->hdr_offset_idx;
  if (p >= c->n_pay) return;
  c->done[p] = 1U;
  while (c->crc_next < c->crc_limit && c->done[c->crc_next]) {
    const uint32_t ri = c->crc_next + c->hdr_offset_idx;
    const uint8_t* ptr = (const uint8_t*)c->reqs[ri].buffer;
    const uint64_t off = (uint64_t)(ptr - c->base);
    if (off < c->payload_len) {
      const uint64_t rem = c->payload_len - off;
      const size_t clen = (rem < (uint64_t)c->reqs[ri].byte_len)
                              ? (size_t)rem
                              : (size_t)c->reqs[ri].byte_len;
      c->crc_acc = crc32c_update(c->crc_acc, ptr, clen);
    }
    c->crc_next++;
  }
}

static void kv_write_crc_cb(uint32_t item_idx, uint32_t bytes_transferred, void* arg) {
  (void)item_idx;
  (void)bytes_transferred;
  kv_stream_crc_ctx_t* c = (kv_stream_crc_ctx_t*)arg;
  if (c->crc_next < c->crc_limit) {
    const mf_kv_chunk_req_v1* r = &c->reqs[c->crc_next];
    c->crc_acc = crc32c_update(c->crc_acc, (const uint8_t*)r->buffer, (size_t)r->byte_len);
    c->crc_next++;
  }
}

/* Continuous single-batch sliding-window io_uring write overlapped with hardware CRC32C:
 * eliminates per-32MiB NVMe queue drains and hides CRC32C inside NVMe DMA! */
static int bio_write_parallel_crc32c(mf_blockio_t* bio, uint64_t file_offset,
                                     const void* aligned_buf,
                                     uint64_t full_blocks,
                                     uint32_t* io_crc_acc) {
  if (full_blocks == 0U) return 0;
  uint8_t* base = (uint8_t*)aligned_buf;
  const uint32_t n_pay =
      (uint32_t)((full_blocks + MF_KVSTORE_STRIPE_BYTES - 1ULL) / MF_KVSTORE_STRIPE_BYTES);

  mf_kv_chunk_req_v1 stack_reqs[MF_KVSTORE_WAVE_MAX_SQES];
  mf_kv_status_v1 stack_statuses[MF_KVSTORE_WAVE_MAX_SQES];
  mf_kv_chunk_req_v1* reqs = stack_reqs;
  mf_kv_status_v1* statuses = stack_statuses;
  int heap_alloc = 0;
  if (n_pay > MF_KVSTORE_WAVE_MAX_SQES) {
    reqs = (mf_kv_chunk_req_v1*)malloc((size_t)n_pay * sizeof(*reqs));
    statuses = (mf_kv_status_v1*)malloc((size_t)n_pay * sizeof(*statuses));
    if (reqs == NULL || statuses == NULL) {
      free(reqs);
      free(statuses);
      return -1;
    }
    heap_alloc = 1;
  }

  uint64_t off = 0ULL;
  for (uint32_t i = 0U; i < n_pay; ++i) {
    const uint64_t rem = full_blocks - off;
    const uint32_t chunk = (rem > MF_KVSTORE_STRIPE_BYTES)
                               ? MF_KVSTORE_STRIPE_BYTES
                               : (uint32_t)rem;
    reqs[i].file_offset = file_offset + off;
    reqs[i].buffer = base + off;
    reqs[i].byte_len = chunk;
    reqs[i].flags = 0U;
    reqs[i].user_tag = i;
    off += chunk;
  }

  uint32_t count = n_pay;
  memset(statuses, 0, (size_t)n_pay * sizeof(*statuses));
  mf_kv_batch_v1 batch;
  batch.items = reqs;
  batch.count_ptr = &count;
  batch.capacity = n_pay;
  batch.op = (uint32_t)MF_KV_IO_WRITE;
  batch.results = statuses;
  batch.deadline_ns = 0ULL;

  kv_stream_crc_ctx_t cctx;
  memset(&cctx, 0, sizeof(cctx));
  cctx.base = base;
  cctx.reqs = reqs;
  cctx.payload_len = full_blocks;
  cctx.n_pay = n_pay;
  cctx.crc_limit = (io_crc_acc != NULL) ? n_pay : 0U;
  cctx.crc_acc = (io_crc_acc != NULL) ? *io_crc_acc : 0xFFFFFFFFU;

  int rc = 0;
  if (mf_blockio_submit(bio, &batch) != 0) {
    rc = -1;
  } else {
    /* Overlap initial stripes' CRC32C while the first write wave is in flight. */
    if (io_crc_acc != NULL) {
      const uint32_t pre = (n_pay < 2U) ? n_pay : 2U;
      while (cctx.crc_next < pre) {
        cctx.crc_acc = crc32c_update(cctx.crc_acc, (const uint8_t*)reqs[cctx.crc_next].buffer,
                                     (size_t)reqs[cctx.crc_next].byte_len);
        cctx.crc_next++;
      }
    }
    if (mf_blockio_finish_cb(bio, &batch, (io_crc_acc != NULL) ? kv_write_crc_cb : NULL,
                             &cctx) != 0) {
      rc = -1;
    } else {
      for (uint32_t i = 0U; i < n_pay; ++i) {
        if (statuses[i].code != MF_KV_IO_SUCCESS ||
            statuses[i].bytes_transferred != reqs[i].byte_len) {
          rc = -1;
          break;
        }
      }
    }
  }
  if (rc == 0 && io_crc_acc != NULL) {
    while (cctx.crc_next < n_pay) {
      cctx.crc_acc = crc32c_update(cctx.crc_acc, (const uint8_t*)reqs[cctx.crc_next].buffer,
                                   (size_t)reqs[cctx.crc_next].byte_len);
      cctx.crc_next++;
    }
    *io_crc_acc = cctx.crc_acc;
  }
  if (heap_alloc) {
    free(reqs);
    free(statuses);
  }
  return rc;
}

/* Continuous single-batch sliding-window io_uring read overlapped with in-order
 * hardware CRC32C on every completing stripe:
 *   - Eliminates per-wave NVMe queue drains (keeps QD pinned continuously!)
 *   - Piggybacks the 4 KiB v2 record header read as SQE #0 (zero extra round-trip)
 *   - Defers up to max_defer_stripes trailing stripes via out_tail_* after read_io_mu unlock. */
static int bio_read_parallel_crc32c_ex(mf_blockio_t* bio, uint64_t hdr_offset,
                                       void* hdr_blk, uint64_t file_offset,
                                       void* aligned_buf, uint64_t aligned_len,
                                       uint32_t payload_len,
                                       uint32_t max_defer_stripes,
                                       uint32_t* out_crc_acc,
                                       uint64_t* out_tail_off,
                                       size_t* out_tail_len) {
  uint8_t* base = (uint8_t*)aligned_buf;
  const uint32_t hdr_n = (hdr_blk != NULL) ? 1U : 0U;
  const uint32_t n_pay =
      (aligned_len > 0ULL)
          ? (uint32_t)((aligned_len + MF_KVSTORE_STRIPE_BYTES - 1ULL) / MF_KVSTORE_STRIPE_BYTES)
          : 0U;
  const uint32_t total_sqes = hdr_n + n_pay;
  if (total_sqes == 0U) {
    if (out_tail_off != NULL) *out_tail_off = 0ULL;
    if (out_tail_len != NULL) *out_tail_len = 0U;
    if (out_crc_acc != NULL) *out_crc_acc = (out_tail_off != NULL) ? 0xFFFFFFFFU : 0U;
    return 0;
  }

  mf_kv_chunk_req_v1 stack_reqs[MF_KVSTORE_WAVE_MAX_SQES + 1U];
  mf_kv_status_v1 stack_statuses[MF_KVSTORE_WAVE_MAX_SQES + 1U];
  uint8_t stack_done[MF_KVSTORE_WAVE_MAX_SQES + 1U];
  mf_kv_chunk_req_v1* reqs = stack_reqs;
  mf_kv_status_v1* statuses = stack_statuses;
  uint8_t* done_bmp = stack_done;
  int heap_alloc = 0;
  if (total_sqes > MF_KVSTORE_WAVE_MAX_SQES + 1U) {
    reqs = (mf_kv_chunk_req_v1*)malloc((size_t)total_sqes * sizeof(*reqs));
    statuses = (mf_kv_status_v1*)malloc((size_t)total_sqes * sizeof(*statuses));
    done_bmp = (uint8_t*)calloc((size_t)(n_pay > 0U ? n_pay : 1U), 1U);
    if (reqs == NULL || statuses == NULL || done_bmp == NULL) {
      free(reqs);
      free(statuses);
      free(done_bmp);
      return -1;
    }
    heap_alloc = 1;
  } else if (n_pay > 0U) {
    memset(done_bmp, 0, (size_t)n_pay);
  }

  uint32_t n = 0U;
  if (hdr_n) {
    reqs[n].file_offset = hdr_offset;
    reqs[n].buffer = hdr_blk;
    reqs[n].byte_len = MF_KVSTORE_HDR_STRIDE;
    reqs[n].flags = 0U;
    reqs[n].user_tag = n;
    n++;
  }
  uint64_t off = 0ULL;
  for (uint32_t i = 0U; i < n_pay; ++i) {
    const uint64_t rem = aligned_len - off;
    const uint32_t chunk = (rem > MF_KVSTORE_STRIPE_BYTES)
                               ? MF_KVSTORE_STRIPE_BYTES
                               : (uint32_t)rem;
    reqs[n].file_offset = file_offset + off;
    reqs[n].buffer = base + off;
    reqs[n].byte_len = chunk;
    reqs[n].flags = 0U;
    reqs[n].user_tag = n;
    off += chunk;
    n++;
  }

  const int defer_tail = (out_tail_off != NULL && out_tail_len != NULL);
  const uint32_t defer_stripes =
      (defer_tail && n_pay > 0U && max_defer_stripes > 0U)
          ? ((n_pay >= max_defer_stripes) ? max_defer_stripes : n_pay)
          : 0U;
  kv_stream_crc_ctx_t cctx;
  memset(&cctx, 0, sizeof(cctx));
  cctx.base = base;
  cctx.reqs = reqs;
  cctx.done = done_bmp;
  cctx.payload_len = (uint64_t)payload_len;
  cctx.hdr_offset_idx = hdr_n;
  cctx.n_pay = n_pay;
  cctx.crc_limit = n_pay - defer_stripes;
  cctx.crc_acc = 0xFFFFFFFFU;

  memset(statuses, 0, (size_t)total_sqes * sizeof(*statuses));
  uint32_t count = total_sqes;
  mf_kv_batch_v1 batch;
  batch.items = reqs;
  batch.count_ptr = &count;
  batch.capacity = total_sqes;
  batch.op = (uint32_t)MF_KV_IO_READ;
  batch.results = statuses;
  batch.deadline_ns = 0ULL;

  int rc = 0;
  if (mf_blockio_submit(bio, &batch) != 0 ||
      mf_blockio_finish_cb(bio, &batch, (cctx.crc_limit > 0U) ? kv_read_crc_cb : NULL, &cctx) != 0) {
    rc = -1;
  } else {
    for (uint32_t i = 0U; i < total_sqes; ++i) {
      if (statuses[i].code != MF_KV_IO_SUCCESS ||
          statuses[i].bytes_transferred != reqs[i].byte_len) {
        rc = -1;
        break;
      }
    }
  }

  if (rc == 0) {
    if (defer_tail) {
      if (defer_stripes > 0U) {
        const uint32_t first_tail_ri = hdr_n + (n_pay - defer_stripes);
        const uint64_t tail_off = (uint64_t)((const uint8_t*)reqs[first_tail_ri].buffer - base);
        size_t tail_len = 0U;
        if (tail_off < (uint64_t)payload_len) {
          tail_len = (size_t)((uint64_t)payload_len - tail_off);
        }
        *out_tail_off = tail_off;
        *out_tail_len = tail_len;
      } else {
        *out_tail_off = 0ULL;
        *out_tail_len = 0U;
      }
      if (out_crc_acc != NULL) *out_crc_acc = cctx.crc_acc;
    } else {
      if (out_crc_acc != NULL) {
        *out_crc_acc = (payload_len > 0U) ? ~cctx.crc_acc : 0U;
      }
    }
  }

  if (heap_alloc) {
    free(reqs);
    free(statuses);
    free(done_bmp);
  }
  return rc;
}

typedef struct mf_kv_record_hdr_s {
  uint32_t magic;
  uint32_t version;
  uint32_t payload_len;
  uint32_t payload_crc32;
  mf_kv_key_v1 key; /* 32B */
  uint64_t created_ns;
  uint64_t reserved;
} mf_kv_record_hdr_t;

_Static_assert(sizeof(mf_kv_record_hdr_t) == 64,
               "mf_kv_record_hdr_t must be 64 bytes");

typedef struct mf_kv_index_entry_s {
  mf_kv_key_v1 key;
  uint64_t offset;
  uint64_t last_access_ns;
  uint32_t payload_len;
  uint32_t aligned_len;
  uint32_t payload_crc32;
  uint8_t occupied;
  uint8_t hot_resident;
  uint8_t no_header; /* 1 => headerless/no-CRC ephemeral record */
  uint8_t reserved;
  uint32_t hot_slot_id;
  uint32_t hot_byte_len;
} mf_kv_index_entry_t;

typedef struct mf_kv_free_extent_s {
  uint64_t offset;
  uint64_t aligned_len;
} mf_kv_free_extent_t;

typedef struct mf_kv_index_file_hdr_s {
  uint32_t magic;
  uint32_t version;
  uint32_t entry_count;
  uint32_t data_crc32;
  uint64_t write_head;
  uint64_t segment_cap_bytes;
  uint64_t bytes_written_today;
  uint64_t day_epoch;
} mf_kv_index_file_hdr_t;

typedef struct kv_aligned_mutex_s {
  pthread_mutex_t mu;
} __attribute__((aligned(64))) kv_aligned_mutex_t;

typedef struct kv_read_guard_s {
  _Atomic uint64_t off;
  _Atomic uint64_t len;
  _Atomic uint8_t active;
} __attribute__((aligned(64))) kv_read_guard_t;

struct mf_kvstore {
  /* STRICT global lock order: write_io_mu[0..5] -> read_io_mu[0..7] -> prealloc_mu -> mu */
  kv_aligned_mutex_t write_io_mu[MF_KVSTORE_WRITE_LANES];
  kv_aligned_mutex_t read_io_mu[MF_KVSTORE_READ_LANES];
  pthread_mutex_t prealloc_mu __attribute__((aligned(64))); /* serializes fallocate across concurrent write lanes */
  pthread_mutex_t mu __attribute__((aligned(64)));          /* writer/condvar lock (readers use optimistic seqlock!) */
  pthread_cond_t read_drain_cv;
  pthread_cond_t write_drain_cv;

  /* Optimistic seqlock (even=quiescent, odd=writer mutating index or write_active)
   * and per-lane 64B-aligned read DMA guards for lock-free concurrent readers. */
  _Atomic uint64_t idx_seq __attribute__((aligned(64)));
  _Atomic uint32_t read_waiters_atomic;
  _Atomic uint32_t entry_count_atomic;
  _Atomic uint8_t tail_rewind_blocked_atomic;
  kv_read_guard_t read_guard[MF_KVSTORE_READ_LANES];

  char store_dir[PATH_MAX];
  char seg_path[PATH_MAX];
  char idx_path[PATH_MAX];

  mf_nvme_selfcheck_report_v1 report;
  mf_nvme_optimal_config_v1 config;
  mf_blockio_t* write_bio[MF_KVSTORE_WRITE_LANES];
  mf_blockio_t* read_bio[MF_KVSTORE_READ_LANES];
  uint32_t write_lane_count;
  uint32_t read_lane_count;

  _Atomic uint32_t write_rr __attribute__((aligned(64)));
  _Atomic uint32_t read_rr __attribute__((aligned(64)));
  _Atomic uint64_t lru_seq __attribute__((aligned(64)));

  /* Relaxed atomic telemetry counters updated outside store->mu to shrink lock hold time. */
  _Atomic uint64_t bytes_read_total __attribute__((aligned(64)));
  _Atomic uint64_t hit_count;
  _Atomic uint64_t miss_count;
  _Atomic uint64_t put_count __attribute__((aligned(64)));
  _Atomic uint64_t eviction_count;

  uint64_t segment_cap_bytes __attribute__((aligned(64)));
  uint64_t seg_preallocated_bytes;
  uint64_t ephemeral_reuse_floor_bytes;
  uint64_t disk_quota_bytes;
  uint64_t daily_write_budget_bytes;
  uint64_t write_head;
  uint64_t max_extent_end;
  uint64_t ring_cursor;
  uint64_t last_write_end;
  uint64_t live_bytes;
  uint64_t inflight_write_bytes;
  uint64_t inflight_new_live_bytes;
  uint64_t bytes_written_today;
  uint64_t day_epoch;

  uint64_t hotpool_used_bytes;
  uint32_t hotpool_resident_count;

  uint32_t max_entries;
  uint32_t entry_count;
  uint32_t high_water_idx;
  uint32_t free_slot_hint;
  mf_kv_index_entry_t* entries;
  int32_t* hash_slots;
  uint32_t hash_cap;

  void* read_hdr_blk[MF_KVSTORE_READ_LANES];
  void* write_hdr_blk[MF_KVSTORE_WRITE_LANES];
  void* write_tail_blk[MF_KVSTORE_WRITE_LANES];

  /* Extent-level concurrency guards (write_* protected under mu + idx_seq; read_* in read_guard[]) */
  uint64_t write_active_off[MF_KVSTORE_WRITE_LANES];
  uint64_t write_active_len[MF_KVSTORE_WRITE_LANES];
  uint64_t write_active_new_live[MF_KVSTORE_WRITE_LANES];
  mf_kv_key_v1 write_active_key[MF_KVSTORE_WRITE_LANES];
  int32_t write_active_slot[MF_KVSTORE_WRITE_LANES]; /* -1 when none */
  mf_kv_key_v1 write_active_extra_keys[MF_KVSTORE_WRITE_LANES][MF_KVSTORE_MAX_BATCH_PUT - 1U];
  int32_t write_active_extra_slots[MF_KVSTORE_WRITE_LANES][MF_KVSTORE_MAX_BATCH_PUT - 1U];
  uint8_t write_active_extra_count[MF_KVSTORE_WRITE_LANES];
  uint32_t read_waiters;
  uint32_t write_waiters;
  uint32_t active_write_count;
  uint8_t write_active[MF_KVSTORE_WRITE_LANES];

  uint8_t read_only_active;
  uint8_t tbw_budget_tripped;
  uint8_t auto_flush_on_close;
  uint8_t shared_bio_fallback; /* 1 if read_bio[0] aliases write_bio[0] */
  uint8_t ephemeral_no_crc;    /* 1 => headerless/no-CRC ephemeral spill store */
  uint8_t ephemeral_ring_mode; /* 1 => bounded sequential circular-ring next-fit allocator */
  uint8_t ephemeral_tail_truncate; /* 1 => truncate non-empty ephemeral tail on large shrink */
  uint8_t seg_was_tail_truncated;  /* 1 => non-empty tail truncate shrank segment below 256 MiB */

  /* Ephemeral free-extent reuse pool sorted ascending by offset (protected under mu) */
  mf_kv_free_extent_t free_extents[MF_KVSTORE_MAX_FREE_EXTENTS];
  uint32_t free_extent_count;
  uint64_t free_extent_max_len; /* conservative upper bound on any free extent length */
  uint8_t tail_rewind_blocked;

  /* Extent/LBA recycling telemetry (mu-protected except prealloc_* atomics) */
  _Atomic uint64_t stat_peak_seg_prealloc_bytes;
  _Atomic uint64_t stat_prealloc_calls;
  _Atomic uint64_t stat_prealloc_bytes_total;
  uint64_t stat_peak_write_head_bytes;
  uint64_t stat_peak_max_extent_end_bytes;
  uint64_t stat_peak_live_bytes;
  uint64_t stat_bytes_written_total;
  uint64_t stat_lba_recycled_bytes;
  uint64_t stat_put_reuse_exact;
  uint64_t stat_put_reuse_shrink;
  uint64_t stat_put_reuse_grow;
  uint64_t stat_put_reuse_free_extent;
  uint64_t stat_put_append_new;
  uint64_t stat_free_extent_splits;
  uint64_t stat_truncate_calls;
  uint64_t stat_seq_writes;
  uint64_t stat_rand_jumps;
  uint32_t stat_peak_free_extent_count;
};

static int kv_key_equal(const mf_kv_key_v1* a, const mf_kv_key_v1* b);

static inline void kv_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
  __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#endif
}

/* Must hold store->mu! Sets idx_seq odd + seq_cst fence for Dekker ordering vs read_guard[]. */
static inline void kv_seqlock_write_begin(mf_kvstore_t* s) {
  const uint64_t cur = atomic_load_explicit(&s->idx_seq, memory_order_relaxed);
  atomic_store_explicit(&s->idx_seq, cur + 1ULL, memory_order_release);
  atomic_thread_fence(memory_order_seq_cst);
}

/* Must hold store->mu! Lightweight seqlock begin when no read_guard[] Dekker scan follows
 * (uses release fence instead of seq_cst mfence). */
static inline void kv_seqlock_write_begin_nofence(mf_kvstore_t* s) {
  const uint64_t cur = atomic_load_explicit(&s->idx_seq, memory_order_relaxed);
  atomic_store_explicit(&s->idx_seq, cur + 1ULL, memory_order_release);
  atomic_thread_fence(memory_order_release);
}

/* Must hold store->mu! Publishes completed index/write_active update (idx_seq becomes even). */
static inline void kv_seqlock_write_end(mf_kvstore_t* s) {
  const uint64_t cur = atomic_load_explicit(&s->idx_seq, memory_order_relaxed);
  atomic_store_explicit(&s->idx_seq, cur + 1ULL, memory_order_release);
}

static inline uint64_t kv_seqlock_read_begin(const mf_kvstore_t* s) {
  return atomic_load_explicit(&s->idx_seq, memory_order_acquire);
}

static inline int kv_seqlock_read_retry(const mf_kvstore_t* s, uint64_t seq0) {
  atomic_thread_fence(memory_order_acquire);
  return atomic_load_explicit(&s->idx_seq, memory_order_relaxed) != seq0;
}

static inline void kv_key_load_relaxed(const mf_kv_key_v1* src, mf_kv_key_v1* dst) {
  dst->model_hash = __atomic_load_n(&src->model_hash, __ATOMIC_RELAXED);
  dst->prefix_hash = __atomic_load_n(&src->prefix_hash, __ATOMIC_RELAXED);
  dst->layer_id = __atomic_load_n(&src->layer_id, __ATOMIC_RELAXED);
  dst->chunk_index = __atomic_load_n(&src->chunk_index, __ATOMIC_RELAXED);
  dst->kv_dtype = __atomic_load_n(&src->kv_dtype, __ATOMIC_RELAXED);
  dst->namespace_id = __atomic_load_n(&src->namespace_id, __ATOMIC_RELAXED);
}

static inline void kv_key_store_relaxed(mf_kv_key_v1* dst, const mf_kv_key_v1* src) {
  __atomic_store_n(&dst->model_hash, src->model_hash, __ATOMIC_RELAXED);
  __atomic_store_n(&dst->prefix_hash, src->prefix_hash, __ATOMIC_RELAXED);
  __atomic_store_n(&dst->layer_id, src->layer_id, __ATOMIC_RELAXED);
  __atomic_store_n(&dst->chunk_index, src->chunk_index, __ATOMIC_RELAXED);
  __atomic_store_n(&dst->kv_dtype, src->kv_dtype, __ATOMIC_RELAXED);
  __atomic_store_n(&dst->namespace_id, src->namespace_id, __ATOMIC_RELAXED);
}

static inline void kv_entry_load_relaxed(const mf_kv_index_entry_t* src,
                                         mf_kv_index_entry_t* dst) {
  dst->occupied = __atomic_load_n(&src->occupied, __ATOMIC_RELAXED);
  if (!dst->occupied) {
    return;
  }
  kv_key_load_relaxed(&src->key, &dst->key);
  dst->offset = __atomic_load_n(&src->offset, __ATOMIC_RELAXED);
  dst->payload_len = __atomic_load_n(&src->payload_len, __ATOMIC_RELAXED);
  dst->aligned_len = __atomic_load_n(&src->aligned_len, __ATOMIC_RELAXED);
  dst->payload_crc32 = __atomic_load_n(&src->payload_crc32, __ATOMIC_RELAXED);
  dst->hot_resident = __atomic_load_n(&src->hot_resident, __ATOMIC_RELAXED);
  dst->no_header = __atomic_load_n(&src->no_header, __ATOMIC_RELAXED);
  dst->hot_slot_id = __atomic_load_n(&src->hot_slot_id, __ATOMIC_RELAXED);
  dst->hot_byte_len = __atomic_load_n(&src->hot_byte_len, __ATOMIC_RELAXED);
}

static inline void kv_entry_zero_relaxed(mf_kv_index_entry_t* e) {
  __atomic_store_n(&e->occupied, 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&e->key.model_hash, 0ULL, __ATOMIC_RELAXED);
  __atomic_store_n(&e->key.prefix_hash, 0ULL, __ATOMIC_RELAXED);
  __atomic_store_n(&e->key.layer_id, 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&e->key.chunk_index, 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&e->key.kv_dtype, 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&e->key.namespace_id, 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&e->offset, 0ULL, __ATOMIC_RELAXED);
  __atomic_store_n(&e->last_access_ns, 0ULL, __ATOMIC_RELAXED);
  __atomic_store_n(&e->payload_len, 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&e->aligned_len, 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&e->payload_crc32, 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&e->hot_resident, 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&e->no_header, 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&e->reserved, 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&e->hot_slot_id, 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&e->hot_byte_len, 0U, __ATOMIC_RELAXED);
}

static inline void kv_entry_publish_relaxed(mf_kv_index_entry_t* e,
                                            const mf_kv_key_v1* key,
                                            uint64_t offset, uint64_t lru_val,
                                            uint32_t payload_len,
                                            uint32_t aligned_len,
                                            uint32_t payload_crc32,
                                            uint8_t no_header,
                                            uint8_t hot_resident,
                                            uint32_t hot_slot_id,
                                            uint32_t hot_byte_len) {
  kv_key_store_relaxed(&e->key, key);
  __atomic_store_n(&e->offset, offset, __ATOMIC_RELAXED);
  __atomic_store_n(&e->last_access_ns, lru_val, __ATOMIC_RELAXED);
  __atomic_store_n(&e->payload_len, payload_len, __ATOMIC_RELAXED);
  __atomic_store_n(&e->aligned_len, aligned_len, __ATOMIC_RELAXED);
  __atomic_store_n(&e->payload_crc32, payload_crc32, __ATOMIC_RELAXED);
  __atomic_store_n(&e->hot_resident, hot_resident, __ATOMIC_RELAXED);
  __atomic_store_n(&e->no_header, no_header, __ATOMIC_RELAXED);
  __atomic_store_n(&e->reserved, 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&e->hot_slot_id, hot_slot_id, __ATOMIC_RELAXED);
  __atomic_store_n(&e->hot_byte_len, hot_byte_len, __ATOMIC_RELAXED);
  __atomic_store_n(&e->occupied, 1U, __ATOMIC_RELAXED);
}

static _Thread_local uint32_t g_tls_read_lane = UINT32_MAX;
static _Thread_local uint32_t g_tls_write_lane = UINT32_MAX;

static int ranges_overlap(uint64_t a, uint64_t alen, uint64_t b, uint64_t blen) {
  return (alen > 0ULL && blen > 0ULL && a < b + blen && b < a + alen) ? 1 : 0;
}

static uint32_t kv_acquire_read_lane(mf_kvstore_t* s) {
  const uint32_t n = s->read_lane_count;
  if (n <= 1U) {
    pthread_mutex_lock(&s->read_io_mu[0].mu);
    return 0U;
  }
  const uint32_t hint = g_tls_read_lane;
  if (hint < n && pthread_mutex_trylock(&s->read_io_mu[hint].mu) == 0) {
    return hint;
  }
  const uint32_t start =
      atomic_fetch_add_explicit(&s->read_rr, 1U, memory_order_relaxed) % n;
  for (uint32_t i = 0U; i < n; ++i) {
    const uint32_t lane = (start + i) % n;
    if (pthread_mutex_trylock(&s->read_io_mu[lane].mu) == 0) {
      g_tls_read_lane = lane;
      return lane;
    }
  }
  pthread_mutex_lock(&s->read_io_mu[start].mu);
  g_tls_read_lane = start;
  return start;
}

static void kv_release_read_lane(mf_kvstore_t* s, uint32_t rlane) {
  pthread_mutex_unlock(&s->read_io_mu[rlane].mu);
}

static uint32_t kv_acquire_write_lane(mf_kvstore_t* s) {
  const uint32_t n = s->write_lane_count;
  uint32_t lane = 0U;
  if (n <= 1U) {
    pthread_mutex_lock(&s->write_io_mu[0].mu);
    lane = 0U;
  } else {
    const uint32_t hint = g_tls_write_lane;
    if (hint < n && pthread_mutex_trylock(&s->write_io_mu[hint].mu) == 0) {
      lane = hint;
    } else {
      const uint32_t start =
          atomic_fetch_add_explicit(&s->write_rr, 1U, memory_order_relaxed) % n;
      int acquired = 0;
      for (uint32_t i = 0U; i < n; ++i) {
        const uint32_t cand = (start + i) % n;
        if (pthread_mutex_trylock(&s->write_io_mu[cand].mu) == 0) {
          lane = cand;
          acquired = 1;
          break;
        }
      }
      if (!acquired) {
        pthread_mutex_lock(&s->write_io_mu[start].mu);
        lane = start;
      }
      g_tls_write_lane = lane;
    }
  }
  if (s->shared_bio_fallback) {
    pthread_mutex_lock(&s->read_io_mu[0].mu);
  }
  return lane;
}

static void kv_release_write_lane(mf_kvstore_t* s, uint32_t wlane) {
  if (s->shared_bio_fallback) {
    pthread_mutex_unlock(&s->read_io_mu[0].mu);
  }
  pthread_mutex_unlock(&s->write_io_mu[wlane].mu);
}

static int kv_any_write_active_locked(const mf_kvstore_t* s) {
  return s->active_write_count > 0U ? 1 : 0;
}

static int kv_any_read_active_locked(const mf_kvstore_t* s) {
  const uint32_t n = s->read_lane_count;
  for (uint32_t r = 0U; r < n; ++r) {
    if (atomic_load_explicit(&s->read_guard[r].active, memory_order_acquire) != 0U) {
      return 1;
    }
  }
  return 0;
}

static int kv_is_slot_write_active_locked(const mf_kvstore_t* s, int slot) {
  if (s->active_write_count == 0U) return 0;
  for (uint32_t w = 0U; w < MF_KVSTORE_WRITE_LANES; ++w) {
    if (!s->write_active[w]) continue;
    if (s->write_active_slot[w] == slot) return 1;
    const uint8_t ec = s->write_active_extra_count[w];
    for (uint8_t k = 0U; k < ec; ++k) {
      if (s->write_active_extra_slots[w][k] == slot) return 1;
    }
  }
  return 0;
}

static int kv_read_overlaps_locked(const mf_kvstore_t* s, uint64_t off, uint64_t len) {
  const uint32_t n = s->read_lane_count;
  for (uint32_t r = 0U; r < n; ++r) {
    if (atomic_load_explicit(&s->read_guard[r].active, memory_order_acquire) != 0U) {
      const uint64_t roff = atomic_load_explicit(&s->read_guard[r].off, memory_order_relaxed);
      const uint64_t rlen = atomic_load_explicit(&s->read_guard[r].len, memory_order_relaxed);
      if (ranges_overlap(off, len, roff, rlen)) {
        return 1;
      }
    }
  }
  return 0;
}

static int kv_write_conflicts_key_relaxed(const mf_kvstore_t* s, const mf_kv_key_v1* key) {
  if (__atomic_load_n(&s->active_write_count, __ATOMIC_RELAXED) == 0U) return 0;
  for (uint32_t w = 0U; w < MF_KVSTORE_WRITE_LANES; ++w) {
    if (__atomic_load_n(&s->write_active[w], __ATOMIC_RELAXED) != 0U) {
      mf_kv_key_v1 wk;
      kv_key_load_relaxed(&s->write_active_key[w], &wk);
      if (kv_key_equal(&wk, key)) {
        return 1;
      }
      const uint8_t ec = __atomic_load_n(&s->write_active_extra_count[w], __ATOMIC_RELAXED);
      for (uint8_t k = 0U; k < ec && k < (MF_KVSTORE_MAX_BATCH_PUT - 1U); ++k) {
        kv_key_load_relaxed(&s->write_active_extra_keys[w][k], &wk);
        if (kv_key_equal(&wk, key)) {
          return 1;
        }
      }
    }
  }
  return 0;
}

static int kv_write_conflicts_entry_relaxed(const mf_kvstore_t* s, int idx,
                                            const mf_kv_index_entry_t* snap,
                                            const mf_kv_key_v1* key) {
  if (__atomic_load_n(&s->active_write_count, __ATOMIC_RELAXED) == 0U) return 0;
  for (uint32_t w = 0U; w < MF_KVSTORE_WRITE_LANES; ++w) {
    if (__atomic_load_n(&s->write_active[w], __ATOMIC_RELAXED) == 0U) continue;
    const int32_t wslot = __atomic_load_n(&s->write_active_slot[w], __ATOMIC_RELAXED);
    if (idx == wslot) return 1;
    mf_kv_key_v1 wk;
    kv_key_load_relaxed(&s->write_active_key[w], &wk);
    if (kv_key_equal(&wk, key)) return 1;
    const uint8_t ec = __atomic_load_n(&s->write_active_extra_count[w], __ATOMIC_RELAXED);
    for (uint8_t k = 0U; k < ec && k < (MF_KVSTORE_MAX_BATCH_PUT - 1U); ++k) {
      if (idx == __atomic_load_n(&s->write_active_extra_slots[w][k], __ATOMIC_RELAXED)) return 1;
      kv_key_load_relaxed(&s->write_active_extra_keys[w][k], &wk);
      if (kv_key_equal(&wk, key)) return 1;
    }
    const uint64_t woff = __atomic_load_n(&s->write_active_off[w], __ATOMIC_RELAXED);
    const uint64_t wlen = __atomic_load_n(&s->write_active_len[w], __ATOMIC_RELAXED);
    if (ranges_overlap(snap->offset, (uint64_t)snap->aligned_len, woff, wlen)) {
      return 1;
    }
  }
  return 0;
}

static int kv_write_overlaps_locked(const mf_kvstore_t* s, uint64_t off, uint64_t len) {
  if (s->active_write_count == 0U) return 0;
  for (uint32_t w = 0U; w < MF_KVSTORE_WRITE_LANES; ++w) {
    if (s->write_active[w] &&
        ranges_overlap(off, len, s->write_active_off[w], s->write_active_len[w])) {
      return 1;
    }
  }
  return 0;
}

static int kv_write_conflicts_key_locked(const mf_kvstore_t* s, const mf_kv_key_v1* key) {
  if (s->active_write_count == 0U) return 0;
  for (uint32_t w = 0U; w < MF_KVSTORE_WRITE_LANES; ++w) {
    if (!s->write_active[w]) continue;
    if (kv_key_equal(&s->write_active_key[w], key)) {
      return 1;
    }
    const uint8_t ec = s->write_active_extra_count[w];
    for (uint8_t k = 0U; k < ec; ++k) {
      if (kv_key_equal(&s->write_active_extra_keys[w][k], key)) {
        return 1;
      }
    }
  }
  return 0;
}

static int kv_write_conflicts_entry_locked(const mf_kvstore_t* s, int idx,
                                           const mf_kv_key_v1* key) {
  if (s->active_write_count == 0U) return 0;
  for (uint32_t w = 0U; w < MF_KVSTORE_WRITE_LANES; ++w) {
    if (!s->write_active[w]) continue;
    if (idx == s->write_active_slot[w] || kv_key_equal(&s->write_active_key[w], key) ||
        ranges_overlap(s->entries[idx].offset, s->entries[idx].aligned_len,
                       s->write_active_off[w], s->write_active_len[w])) {
      return 1;
    }
    const uint8_t ec = s->write_active_extra_count[w];
    for (uint8_t k = 0U; k < ec; ++k) {
      if (idx == s->write_active_extra_slots[w][k] ||
          kv_key_equal(&s->write_active_extra_keys[w][k], key)) {
        return 1;
      }
    }
  }
  return 0;
}

static int kv_range_overlaps_active_io_locked(const mf_kvstore_t* s,
                                              uint64_t off, uint64_t len) {
  return (kv_read_overlaps_locked(s, off, len) ||
          kv_write_overlaps_locked(s, off, len))
             ? 1
             : 0;
}

static int kv_entry_overlaps_locked(const mf_kvstore_t* s, uint64_t off,
                                    uint64_t len) {
  if (len == 0ULL || off >= s->max_extent_end) {
    return 0;
  }
  for (uint32_t i = 0U; i < s->high_water_idx; ++i) {
    if (s->entries[i].occupied &&
        ranges_overlap(off, len, s->entries[i].offset,
                       (uint64_t)s->entries[i].aligned_len)) {
      return 1;
    }
  }
  return 0;
}

static void kv_free_extents_clear_locked(mf_kvstore_t* s) {
  s->free_extent_count = 0U;
  s->free_extent_max_len = 0ULL;
  s->tail_rewind_blocked = 0U;
  atomic_store_explicit(&s->tail_rewind_blocked_atomic, 0U, memory_order_release);
}

static void kv_free_extents_invalidate_range_locked(mf_kvstore_t* s,
                                                    uint64_t start,
                                                    uint64_t len) {
  if (s->free_extent_count == 0U || len == 0ULL) return;
  const uint64_t end = (start > UINT64_MAX - len) ? UINT64_MAX : (start + len);
  /* Binary search for the first free extent whose end > start. */
  uint32_t lo = 0U;
  uint32_t hi = s->free_extent_count;
  while (lo < hi) {
    uint32_t mid = lo + ((hi - lo) >> 1U);
    if (s->free_extents[mid].offset + s->free_extents[mid].aligned_len <= start) {
      lo = mid + 1U;
    } else {
      hi = mid;
    }
  }
  uint32_t i = lo;
  while (i < s->free_extent_count) {
    const uint64_t es = s->free_extents[i].offset;
    const uint64_t ee = es + s->free_extents[i].aligned_len;
    if (es >= end) {
      break;
    }
    if (start <= es && end >= ee) {
      if (i + 1U < s->free_extent_count) {
        memmove(&s->free_extents[i], &s->free_extents[i + 1U],
                (size_t)(s->free_extent_count - 1U - i) *
                    sizeof(s->free_extents[0]));
      }
      s->free_extent_count--;
      continue;
    }
    if (start <= es) {
      /* Prefix consumed: shrink left boundary in-place. */
      s->free_extents[i].offset = end;
      s->free_extents[i].aligned_len = ee - end;
      break;
    }
    if (end >= ee) {
      /* Suffix consumed: shrink right boundary in-place. */
      s->free_extents[i].aligned_len = start - es;
      i++;
      continue;
    }
    /* Strict interior overlap: split [es, ee) into [es, start) and [end, ee). */
    const uint64_t left_len = start - es;
    const uint64_t right_len = ee - end;
    if (s->free_extent_count < MF_KVSTORE_MAX_FREE_EXTENTS) {
      if (i + 1U < s->free_extent_count) {
        memmove(&s->free_extents[i + 2U], &s->free_extents[i + 1U],
                (size_t)(s->free_extent_count - 1U - i) *
                    sizeof(s->free_extents[0]));
      }
      s->free_extents[i].aligned_len = left_len;
      s->free_extents[i + 1U].offset = end;
      s->free_extents[i + 1U].aligned_len = right_len;
      s->free_extent_count++;
    } else if (right_len > left_len) {
      s->free_extents[i].offset = end;
      s->free_extents[i].aligned_len = right_len;
    } else {
      s->free_extents[i].aligned_len = left_len;
    }
    break;
  }
}

static void kv_free_extents_rewind_tail_locked(mf_kvstore_t* s) {
  s->tail_rewind_blocked = 0U;
  atomic_store_explicit(&s->tail_rewind_blocked_atomic, 0U, memory_order_release);
  if (!s->ephemeral_no_crc) {
    return;
  }
  while (s->free_extent_count > 0U && s->write_head > 0ULL) {
    uint32_t lo = 0U;
    uint32_t hi = s->free_extent_count;
    while (lo < hi) {
      uint32_t mid = lo + ((hi - lo) >> 1U);
      if (s->free_extents[mid].offset < s->write_head) {
        lo = mid + 1U;
      } else {
        hi = mid;
      }
    }
    if (lo == 0U) {
      break;
    }
    const uint32_t idx = lo - 1U;
    const uint64_t ext_off = s->free_extents[idx].offset;
    const uint64_t ext_len = s->free_extents[idx].aligned_len;
    if (ext_off + ext_len != s->write_head) {
      break;
    }
    if (kv_range_overlaps_active_io_locked(s, ext_off, ext_len)) {
      s->tail_rewind_blocked = 1U;
      atomic_store_explicit(&s->tail_rewind_blocked_atomic, 1U, memory_order_release);
      atomic_thread_fence(memory_order_seq_cst);
      if (!kv_range_overlaps_active_io_locked(s, ext_off, ext_len)) {
        s->tail_rewind_blocked = 0U;
        atomic_store_explicit(&s->tail_rewind_blocked_atomic, 0U, memory_order_release);
      } else {
        break;
      }
    }
    const uint64_t old_head = s->write_head;
    s->write_head = ext_off;
    if (s->max_extent_end == old_head) {
      s->max_extent_end = ext_off;
    }
    if (s->ring_cursor > s->write_head) {
      s->ring_cursor = s->write_head;
    }
    if (idx + 1U < s->free_extent_count) {
      memmove(&s->free_extents[idx], &s->free_extents[idx + 1U],
              (size_t)(s->free_extent_count - 1U - idx) *
                  sizeof(s->free_extents[0]));
    }
    s->free_extent_count--;
  }
}

static void kv_free_extents_push_locked(mf_kvstore_t* s, uint64_t offset,
                                        uint32_t aligned_len) {
  if (!s->ephemeral_no_crc || aligned_len == 0U ||
      offset > s->segment_cap_bytes ||
      (uint64_t)aligned_len > s->segment_cap_bytes - offset) {
    return;
  }
  const uint64_t push_len = (uint64_t)aligned_len;
  kv_free_extents_invalidate_range_locked(s, offset, push_len);
  uint32_t lo = 0U;
  uint32_t hi = s->free_extent_count;
  while (lo < hi) {
    uint32_t mid = lo + ((hi - lo) >> 1U);
    if (s->free_extents[mid].offset < offset) {
      lo = mid + 1U;
    } else {
      hi = mid;
    }
  }
  const int merge_left =
      (lo > 0U && s->free_extents[lo - 1U].offset +
                          s->free_extents[lo - 1U].aligned_len ==
                      offset)
          ? 1
          : 0;
  const int merge_right =
      (lo < s->free_extent_count &&
       offset + push_len == s->free_extents[lo].offset)
          ? 1
          : 0;
  if (merge_left && merge_right) {
    s->free_extents[lo - 1U].aligned_len += push_len + s->free_extents[lo].aligned_len;
    if (s->free_extents[lo - 1U].aligned_len > s->free_extent_max_len) {
      s->free_extent_max_len = s->free_extents[lo - 1U].aligned_len;
    }
    if (lo + 1U < s->free_extent_count) {
      memmove(&s->free_extents[lo], &s->free_extents[lo + 1U],
              (size_t)(s->free_extent_count - 1U - lo) *
                  sizeof(s->free_extents[0]));
    }
    s->free_extent_count--;
  } else if (merge_left) {
    s->free_extents[lo - 1U].aligned_len += push_len;
    if (s->free_extents[lo - 1U].aligned_len > s->free_extent_max_len) {
      s->free_extent_max_len = s->free_extents[lo - 1U].aligned_len;
    }
  } else if (merge_right) {
    s->free_extents[lo].offset = offset;
    s->free_extents[lo].aligned_len += push_len;
    if (s->free_extents[lo].aligned_len > s->free_extent_max_len) {
      s->free_extent_max_len = s->free_extents[lo].aligned_len;
    }
  } else {
    if (s->free_extent_count == MF_KVSTORE_MAX_FREE_EXTENTS) {
      if (offset + push_len == s->write_head &&
          !kv_range_overlaps_active_io_locked(s, offset, push_len)) {
        const uint64_t old_head = s->write_head;
        s->write_head = offset;
        if (s->max_extent_end == old_head) {
          s->max_extent_end = offset;
        }
        if (s->ring_cursor > s->write_head) {
          s->ring_cursor = s->write_head;
        }
        kv_free_extents_rewind_tail_locked(s);
        return;
      }
      if (lo >= MF_KVSTORE_MAX_FREE_EXTENTS) {
        return;
      }
      memmove(&s->free_extents[lo + 1U], &s->free_extents[lo],
              (size_t)(MF_KVSTORE_MAX_FREE_EXTENTS - 1U - lo) *
                  sizeof(s->free_extents[0]));
    } else {
      if (lo < s->free_extent_count) {
        memmove(&s->free_extents[lo + 1U], &s->free_extents[lo],
                (size_t)(s->free_extent_count - lo) *
                    sizeof(s->free_extents[0]));
      }
      s->free_extent_count++;
    }
    s->free_extents[lo].offset = offset;
    s->free_extents[lo].aligned_len = push_len;
    if (push_len > s->free_extent_max_len) {
      s->free_extent_max_len = push_len;
    }
  }
  if (s->free_extent_count > s->stat_peak_free_extent_count) {
    s->stat_peak_free_extent_count = s->free_extent_count;
  }
  kv_free_extents_rewind_tail_locked(s);
}

static int kv_find_free_extent_locked(mf_kvstore_t* s,
                                      uint64_t aligned_len,
                                      uint64_t* out_offset) {
  if (!s->ephemeral_no_crc || aligned_len == 0ULL || aligned_len > UINT32_MAX ||
      s->free_extent_count == 0U || aligned_len > s->free_extent_max_len) {
    return 0;
  }
  const uint64_t kLargeExtentBytes = 4ULL * 1024ULL * 1024ULL;
  const int is_small_req = (aligned_len < kLargeExtentBytes) ? 1 : 0;
  int best_split_idx = -1;
  uint64_t best_split_len = UINT64_MAX;
  int best_large_split_idx = -1;
  uint64_t best_large_split_len = UINT64_MAX;
  int first_exact_overlap = -1;
  int first_larger_overlap = -1;
  uint64_t scan_max_len = 0ULL;
  for (uint32_t i = 0U; i < s->free_extent_count; ++i) {
    const mf_kv_free_extent_t* fe = &s->free_extents[i];
    if (fe->aligned_len > scan_max_len) {
      scan_max_len = fe->aligned_len;
    }
    if (fe->aligned_len < aligned_len) continue;
    if (fe->offset > s->segment_cap_bytes ||
        aligned_len > s->segment_cap_bytes - fe->offset) {
      continue;
    }
    if (!kv_range_overlaps_active_io_locked(s, fe->offset, aligned_len)) {
      if (fe->aligned_len == aligned_len) {
        *out_offset = fe->offset;
        return 1;
      }
      if (is_small_req && fe->aligned_len >= kLargeExtentBytes) {
        if (fe->aligned_len < best_large_split_len) {
          best_large_split_len = fe->aligned_len;
          best_large_split_idx = (int)i;
        }
      } else if (fe->aligned_len < best_split_len) {
        best_split_len = fe->aligned_len;
        best_split_idx = (int)i;
      }
    } else if (fe->aligned_len == aligned_len) {
      if (first_exact_overlap < 0) {
        first_exact_overlap = (int)i;
      }
    } else if (first_larger_overlap < 0) {
      first_larger_overlap = (int)i;
    }
  }
  s->free_extent_max_len = scan_max_len;
  if (best_split_idx >= 0) {
    *out_offset = s->free_extents[best_split_idx].offset;
    return 1;
  }
  if (best_large_split_idx >= 0) {
    /* Avoid shattering >= 4 MiB holes with < 4 MiB writes while write_head still
     * has >= 25% segment headroom; small writes pack together and reuse small holes. */
    const uint64_t split_guard_limit =
        (s->segment_cap_bytes >> 1U) + (s->segment_cap_bytes >> 2U);
    const int can_append_clean =
        (is_small_req && s->write_head < split_guard_limit &&
         s->write_head <= s->segment_cap_bytes &&
         aligned_len <= s->segment_cap_bytes - s->write_head &&
         !kv_range_overlaps_active_io_locked(s, s->write_head, aligned_len) &&
         !kv_entry_overlaps_locked(s, s->write_head, aligned_len));
    if (can_append_clean) {
      return 0;
    }
    *out_offset = s->free_extents[best_large_split_idx].offset;
    return 1;
  }
  /* Non-blocking overlap bypass: if every matching free extent overlaps active I/O,
   * append immediately at write_head whenever segment capacity permits without
   * clobbering a live entry or stalling on active I/O! */
  if (s->write_head <= s->segment_cap_bytes &&
      aligned_len <= s->segment_cap_bytes - s->write_head &&
      !kv_range_overlaps_active_io_locked(s, s->write_head, aligned_len) &&
      !kv_entry_overlaps_locked(s, s->write_head, aligned_len)) {
    return 0;
  }
  if (first_exact_overlap >= 0) {
    *out_offset = s->free_extents[first_exact_overlap].offset;
    return 1;
  }
  if (first_larger_overlap >= 0) {
    *out_offset = s->free_extents[first_larger_overlap].offset;
    return 1;
  }
  return 0;
}

/* Bounded sequential circular-ring next-fit allocator for ephemeral_no_crc stores:
 * keeps overwrites and new puts streaming monotonically forward inside [0, ring_limit)
 * so freed extents coalesce into large contiguous regions and SSD SLC erase blocks
 * invalidate cleanly in FIFO order (eliminating random-offset WAF / pSLC fold spikes). */
static int kv_alloc_ephemeral_ring_locked(mf_kvstore_t* s, uint64_t aligned_len,
                                          uint64_t* out_offset,
                                          int* out_reused_free) {
  if (!s->ephemeral_no_crc || !s->ephemeral_ring_mode || aligned_len == 0ULL ||
      aligned_len > UINT32_MAX) {
    return 0;
  }
  const uint64_t floor = s->ephemeral_reuse_floor_bytes;
  if (floor < (256ULL * 1024ULL * 1024ULL)) {
    return 0;
  }
  const uint64_t k64MiB = 64ULL * 1024ULL * 1024ULL;
  const uint64_t k2GiB = 2ULL * 1024ULL * 1024ULL * 1024ULL;
  const uint64_t k4GiB = 4ULL * 1024ULL * 1024ULL * 1024ULL;
  const uint64_t k8GiB = 8ULL * 1024ULL * 1024ULL * 1024ULL;
  const uint64_t align_unit = (floor >= k4GiB) ? k2GiB : k64MiB;
  const uint64_t min_headroom = (floor >= k4GiB) ? k2GiB : (floor / 4ULL);
  const uint64_t target_headroom = (floor >= k8GiB) ? k4GiB : (floor / 2ULL);
  const uint64_t live_est = s->live_bytes + s->inflight_write_bytes;
  uint64_t ring_limit = live_est + target_headroom;
  if (ring_limit < align_unit) {
    ring_limit = align_unit;
  }
  ring_limit = (ring_limit > UINT64_MAX - (align_unit - 1ULL))
                   ? s->segment_cap_bytes
                   : ((ring_limit + align_unit - 1ULL) & ~(align_unit - 1ULL));
  if (s->max_extent_end > ring_limit) {
    ring_limit = (s->max_extent_end > UINT64_MAX - (align_unit - 1ULL))
                     ? s->segment_cap_bytes
                     : ((s->max_extent_end + align_unit - 1ULL) & ~(align_unit - 1ULL));
  }
  if (live_est + min_headroom <= floor && ring_limit > floor) {
    ring_limit = floor;
  }
  if (ring_limit > s->segment_cap_bytes) {
    ring_limit = s->segment_cap_bytes;
  }
  if (aligned_len > ring_limit) {
    return 0;
  }
  uint64_t cursor = s->ring_cursor;
  if (cursor >= ring_limit) {
    cursor = 0ULL;
  }

  /* Phase A: scan free extents at or straddling cursor inside [cursor, ring_limit). */
  if (s->free_extent_count > 0U && aligned_len <= s->free_extent_max_len) {
    uint32_t lo = 0U;
    uint32_t hi = s->free_extent_count;
    while (lo < hi) {
      uint32_t mid = lo + ((hi - lo) >> 1U);
      if (s->free_extents[mid].offset + s->free_extents[mid].aligned_len <= cursor) {
        lo = mid + 1U;
      } else {
        hi = mid;
      }
    }
    const uint64_t kLeftSnapBytes = 64ULL * 1024ULL * 1024ULL;
    for (uint32_t i = lo; i < s->free_extent_count; ++i) {
      const mf_kv_free_extent_t* fe = &s->free_extents[i];
      if (fe->offset >= ring_limit) {
        break;
      }
      const uint64_t fe_end = fe->offset + fe->aligned_len;
      uint64_t cand = fe->offset;
      if (cand < cursor && (cursor - cand) > kLeftSnapBytes) {
        cand = cursor;
      }
      if (cand <= fe_end && aligned_len <= fe_end - cand &&
          cand <= ring_limit && aligned_len <= ring_limit - cand &&
          !kv_range_overlaps_active_io_locked(s, cand, aligned_len)) {
        *out_offset = cand;
        *out_reused_free = 1;
        return 1;
      }
    }
  }

  /* Phase B: contiguous tail append inside [cursor, ring_limit). */
  if (s->write_head >= cursor && s->write_head <= ring_limit &&
      aligned_len <= ring_limit - s->write_head &&
      !kv_range_overlaps_active_io_locked(s, s->write_head, aligned_len) &&
      !kv_entry_overlaps_locked(s, s->write_head, aligned_len)) {
    *out_offset = s->write_head;
    *out_reused_free = 0;
    return 1;
  }

  /* Phase C: wrap cursor -> 0 and take the first sequential free extent in [0, cursor). */
  if (cursor > 0ULL && s->free_extent_count > 0U &&
      aligned_len <= s->free_extent_max_len) {
    for (uint32_t i = 0U; i < s->free_extent_count; ++i) {
      const mf_kv_free_extent_t* fe = &s->free_extents[i];
      if (fe->offset >= cursor) {
        break;
      }
      if (fe->aligned_len >= aligned_len && fe->offset <= ring_limit &&
          aligned_len <= ring_limit - fe->offset &&
          !kv_range_overlaps_active_io_locked(s, fe->offset, aligned_len)) {
        *out_offset = fe->offset;
        *out_reused_free = 1;
        return 1;
      }
    }
  }

  return 0;
}

static void kv_begin_read_dma_locked(mf_kvstore_t* s, uint32_t rlane,
                                     uint64_t off, uint64_t len) {
  atomic_store_explicit(&s->read_guard[rlane].off, off, memory_order_relaxed);
  atomic_store_explicit(&s->read_guard[rlane].len, len, memory_order_relaxed);
  atomic_store_explicit(&s->read_guard[rlane].active, 1U, memory_order_release);
}

static void kv_wait_read_drain_locked(mf_kvstore_t* s, uint64_t off, uint64_t len) {
  s->read_waiters++;
  atomic_store_explicit(&s->read_waiters_atomic, s->read_waiters, memory_order_release);
  atomic_thread_fence(memory_order_seq_cst);
  if (kv_read_overlaps_locked(s, off, len)) {
    pthread_cond_wait(&s->read_drain_cv, &s->mu);
  }
  s->read_waiters--;
  atomic_store_explicit(&s->read_waiters_atomic, s->read_waiters, memory_order_release);
}

static void kv_end_read_dma(mf_kvstore_t* s, uint32_t rlane) {
  atomic_store_explicit(&s->read_guard[rlane].active, 0U, memory_order_release);
  atomic_thread_fence(memory_order_seq_cst);
  if (__builtin_expect(
          atomic_load_explicit(&s->read_waiters_atomic, memory_order_relaxed) == 0U &&
              atomic_load_explicit(&s->tail_rewind_blocked_atomic, memory_order_relaxed) == 0U &&
              atomic_load_explicit(&s->entry_count_atomic, memory_order_relaxed) > 0U,
          1)) {
    return;
  }
  pthread_mutex_lock(&s->mu);
  if (s->entry_count == 0U && !kv_any_write_active_locked(s)) {
    atomic_thread_fence(memory_order_seq_cst);
    if (!kv_any_read_active_locked(s)) {
      s->write_head = 0ULL;
      s->max_extent_end = 0ULL;
      s->ring_cursor = 0ULL;
      s->last_write_end = 0ULL;
      s->free_slot_hint = 0U;
      kv_free_extents_clear_locked(s);
    }
  } else if (s->tail_rewind_blocked) {
    atomic_thread_fence(memory_order_seq_cst);
    kv_free_extents_rewind_tail_locked(s);
  }
  const int wake = (s->read_waiters > 0U) ? 1 : 0;
  pthread_mutex_unlock(&s->mu);
  if (wake) {
    pthread_cond_broadcast(&s->read_drain_cv);
  }
}

static void kv_begin_write_dma_locked(mf_kvstore_t* s, uint32_t wlane,
                                      const mf_kv_key_v1* key, uint64_t write_off,
                                      uint64_t aligned_len, uint64_t new_live_bytes,
                                      int slot) {
  if (!s->write_active[wlane]) {
    __atomic_store_n(&s->active_write_count, s->active_write_count + 1U, __ATOMIC_RELAXED);
  }
  __atomic_store_n(&s->write_active_off[wlane], write_off, __ATOMIC_RELAXED);
  __atomic_store_n(&s->write_active_len[wlane], aligned_len, __ATOMIC_RELAXED);
  s->write_active_new_live[wlane] = new_live_bytes;
  kv_key_store_relaxed(&s->write_active_key[wlane], key);
  __atomic_store_n(&s->write_active_slot[wlane], slot, __ATOMIC_RELAXED);
  __atomic_store_n(&s->write_active[wlane], 1U, __ATOMIC_RELAXED);
  s->inflight_write_bytes += aligned_len;
  s->inflight_new_live_bytes += new_live_bytes;
  if (write_off + aligned_len > s->max_extent_end) {
    s->max_extent_end = write_off + aligned_len;
  }
  if (s->max_extent_end > s->stat_peak_max_extent_end_bytes) {
    s->stat_peak_max_extent_end_bytes = s->max_extent_end;
  }
  if ((uint32_t)slot + 1U > s->high_water_idx) {
    s->high_water_idx = (uint32_t)slot + 1U;
  }
  if ((uint32_t)slot == s->free_slot_hint && s->free_slot_hint < s->max_entries) {
    s->free_slot_hint = (uint32_t)slot + 1U;
  }
}

static int kv_end_write_dma_locked(mf_kvstore_t* s, uint32_t wlane) {
  const int done_slot = s->write_active_slot[wlane];
  int32_t done_extra_slots[MF_KVSTORE_MAX_BATCH_PUT - 1U];
  const uint8_t done_extra_count = s->write_active_extra_count[wlane];
  for (uint8_t k = 0U; k < done_extra_count; ++k) {
    done_extra_slots[k] = s->write_active_extra_slots[wlane][k];
  }
  if (s->write_active[wlane]) {
    if (s->active_write_count > 0U) {
      __atomic_store_n(&s->active_write_count, s->active_write_count - 1U, __ATOMIC_RELAXED);
    }
    const uint64_t wlen = s->write_active_len[wlane];
    const uint64_t nlive = s->write_active_new_live[wlane];
    s->inflight_write_bytes =
        (s->inflight_write_bytes >= wlen) ? (s->inflight_write_bytes - wlen) : 0ULL;
    s->inflight_new_live_bytes =
        (s->inflight_new_live_bytes >= nlive) ? (s->inflight_new_live_bytes - nlive) : 0ULL;
  }
  __atomic_store_n(&s->write_active[wlane], 0U, __ATOMIC_RELAXED);
  __atomic_store_n(&s->write_active_off[wlane], 0ULL, __ATOMIC_RELAXED);
  __atomic_store_n(&s->write_active_len[wlane], 0ULL, __ATOMIC_RELAXED);
  s->write_active_new_live[wlane] = 0ULL;
  mf_kv_key_v1 zero_key;
  memset(&zero_key, 0, sizeof(zero_key));
  kv_key_store_relaxed(&s->write_active_key[wlane], &zero_key);
  __atomic_store_n(&s->write_active_slot[wlane], -1, __ATOMIC_RELAXED);
  __atomic_store_n(&s->write_active_extra_count[wlane], 0U, __ATOMIC_RELAXED);
  for (uint8_t k = 0U; k < done_extra_count; ++k) {
    kv_key_store_relaxed(&s->write_active_extra_keys[wlane][k], &zero_key);
    __atomic_store_n(&s->write_active_extra_slots[wlane][k], -1, __ATOMIC_RELAXED);
  }
  while (s->high_water_idx > 0U && !s->entries[s->high_water_idx - 1U].occupied &&
         !kv_is_slot_write_active_locked(s, (int)(s->high_water_idx - 1U))) {
    s->high_water_idx--;
  }
  if (done_slot >= 0 && (uint32_t)done_slot < s->max_entries &&
      !s->entries[done_slot].occupied && (uint32_t)done_slot < s->free_slot_hint) {
    s->free_slot_hint = (uint32_t)done_slot;
  }
  for (uint8_t k = 0U; k < done_extra_count; ++k) {
    const int32_t es = done_extra_slots[k];
    if (es >= 0 && (uint32_t)es < s->max_entries &&
        !s->entries[es].occupied && (uint32_t)es < s->free_slot_hint) {
      s->free_slot_hint = (uint32_t)es;
    }
  }
  if (s->free_slot_hint > s->high_water_idx) {
    s->free_slot_hint = s->high_water_idx;
  }
  if (s->entry_count == 0U && !kv_any_write_active_locked(s)) {
    atomic_thread_fence(memory_order_seq_cst);
    if (!kv_any_read_active_locked(s)) {
      s->write_head = 0ULL;
      s->max_extent_end = 0ULL;
      s->ring_cursor = 0ULL;
      s->last_write_end = 0ULL;
      s->free_slot_hint = 0U;
      kv_free_extents_clear_locked(s);
    }
  } else if (s->tail_rewind_blocked) {
    atomic_thread_fence(memory_order_seq_cst);
    kv_free_extents_rewind_tail_locked(s);
  }
  return (s->write_waiters > 0U) ? 1 : 0;
}

static uint64_t now_monotonic_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint64_t next_lru_seq(mf_kvstore_t* s) {
  return atomic_fetch_add_explicit(&s->lru_seq, 1ULL, memory_order_relaxed) + 1ULL;
}

static uint64_t current_day_epoch(void) {
  time_t now = time(NULL);
  if (now < 0) return 0;
  return (uint64_t)(now / 86400);
}

static uint64_t align_up_u64(uint64_t v, uint64_t a) {
  return (v + a - 1ULL) & ~(a - 1ULL);
}

static uint64_t align_down_u64(uint64_t v, uint64_t a) {
  return v & ~(a - 1ULL);
}

static uint32_t g_crc32_ieee_tbl[8][256];
static pthread_once_t g_crc32_ieee_once = PTHREAD_ONCE_INIT;

static void crc32_ieee_init_tables(void) {
  for (uint32_t i = 0; i < 256U; ++i) {
    uint32_t c = i;
    for (int b = 0; b < 8; ++b) {
      c = (c >> 1) ^ (0xEDB88320U & -(c & 1U));
    }
    g_crc32_ieee_tbl[0][i] = c;
  }
  for (uint32_t t = 1; t < 8U; ++t) {
    for (uint32_t i = 0; i < 256U; ++i) {
      uint32_t c = g_crc32_ieee_tbl[t - 1U][i];
      g_crc32_ieee_tbl[t][i] = (c >> 8) ^ g_crc32_ieee_tbl[0][c & 0xFFU];
    }
  }
}

static uint32_t crc32_ieee(const void* data, size_t len) {
  pthread_once(&g_crc32_ieee_once, crc32_ieee_init_tables);

  const uint8_t* p = (const uint8_t*)data;
  uint32_t crc = 0xFFFFFFFFU;
  while (len >= 8U) {
    uint32_t lo, hi;
    memcpy(&lo, p, 4U);
    memcpy(&hi, p + 4U, 4U);
    lo ^= crc;
    crc = g_crc32_ieee_tbl[7][lo & 0xFFU] ^ g_crc32_ieee_tbl[6][(lo >> 8) & 0xFFU] ^
          g_crc32_ieee_tbl[5][(lo >> 16) & 0xFFU] ^ g_crc32_ieee_tbl[4][(lo >> 24) & 0xFFU] ^
          g_crc32_ieee_tbl[3][hi & 0xFFU] ^ g_crc32_ieee_tbl[2][(hi >> 8) & 0xFFU] ^
          g_crc32_ieee_tbl[1][(hi >> 16) & 0xFFU] ^ g_crc32_ieee_tbl[0][(hi >> 24) & 0xFFU];
    p += 8U;
    len -= 8U;
  }
  while (len-- > 0U) {
    crc = (crc >> 8) ^ g_crc32_ieee_tbl[0][(crc ^ *p++) & 0xFFU];
  }
  return ~crc;
}

static uint32_t g_crc32c_sw_tbl[8][256];
static pthread_once_t g_crc32c_sw_once = PTHREAD_ONCE_INIT;

static void crc32c_sw_init_tables(void) {
  for (uint32_t i = 0; i < 256U; ++i) {
    uint32_t c = i;
    for (int b = 0; b < 8; ++b) {
      c = (c >> 1) ^ (0x82F63B78U & -(c & 1U));
    }
    g_crc32c_sw_tbl[0][i] = c;
  }
  for (uint32_t t = 1; t < 8U; ++t) {
    for (uint32_t i = 0; i < 256U; ++i) {
      uint32_t c = g_crc32c_sw_tbl[t - 1U][i];
      g_crc32c_sw_tbl[t][i] = (c >> 8) ^ g_crc32c_sw_tbl[0][c & 0xFFU];
    }
  }
}

static uint32_t crc32c_sw_update(uint32_t init_acc, const uint8_t* p,
                                 size_t len) {
  pthread_once(&g_crc32c_sw_once, crc32c_sw_init_tables);
  uint32_t crc = init_acc;
  while (len >= 8U) {
    uint32_t lo, hi;
    memcpy(&lo, p, 4U);
    memcpy(&hi, p + 4U, 4U);
    lo ^= crc;
    crc = g_crc32c_sw_tbl[7][lo & 0xFFU] ^ g_crc32c_sw_tbl[6][(lo >> 8) & 0xFFU] ^
          g_crc32c_sw_tbl[5][(lo >> 16) & 0xFFU] ^ g_crc32c_sw_tbl[4][(lo >> 24) & 0xFFU] ^
          g_crc32c_sw_tbl[3][hi & 0xFFU] ^ g_crc32c_sw_tbl[2][(hi >> 8) & 0xFFU] ^
          g_crc32c_sw_tbl[1][(hi >> 16) & 0xFFU] ^ g_crc32c_sw_tbl[0][(hi >> 24) & 0xFFU];
    p += 8U;
    len -= 8U;
  }
  while (len-- > 0U) {
    crc = (crc >> 8) ^ g_crc32c_sw_tbl[0][(crc ^ *p++) & 0xFFU];
  }
  return crc;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static uint32_t gf2_matrix_times(const uint32_t* mat, uint32_t vec) {
  uint32_t sum = 0U;
  while (vec != 0U) {
    if (vec & 1U) sum ^= *mat;
    vec >>= 1U;
    mat++;
  }
  return sum;
}

static void gf2_matrix_square(uint32_t* square, const uint32_t* mat) {
  for (int n = 0; n < 32; ++n) {
    square[n] = gf2_matrix_times(mat, mat[n]);
  }
}

static uint32_t g_crc32c_s4096[32];
static uint32_t g_crc32c_s8192[32];
static pthread_once_t g_crc32c_mats_once = PTHREAD_ONCE_INIT;

static void crc32c_init_shift_mats_once(void) {
  uint32_t a[32], b[32];
  a[0] = 0x82F63B78U;
  uint32_t row = 1U;
  for (int n = 1; n < 32; ++n) {
    a[n] = row;
    row <<= 1U;
  }
  /* a = shift by 2^0 bits; square 15 times -> 2^15 bits = 4096 bytes. */
  for (int i = 0; i < 15; ++i) {
    gf2_matrix_square(b, a);
    memcpy(a, b, sizeof(a));
  }
  memcpy(g_crc32c_s4096, a, sizeof(g_crc32c_s4096));
  gf2_matrix_square(g_crc32c_s8192, g_crc32c_s4096); /* 2^16 bits = 8192 bytes. */
}

static void crc32c_init_shift_mats(uint32_t mat_4096[32], uint32_t mat_8192[32]) {
  pthread_once(&g_crc32c_mats_once, crc32c_init_shift_mats_once);
  memcpy(mat_4096, g_crc32c_s4096, sizeof(g_crc32c_s4096));
  memcpy(mat_8192, g_crc32c_s8192, sizeof(g_crc32c_s8192));
}

__attribute__((target("sse4.2"))) static uint32_t crc32c_sse42_update(
    uint32_t init_acc, const uint8_t* p, size_t len) {
  uint64_t acc = (uint64_t)init_acc;
  if (len >= 12288U) {
    uint32_t mat_4096[32];
    uint32_t mat_8192[32];
    crc32c_init_shift_mats(mat_4096, mat_8192);
    while (len >= 12288U) {
      uint64_t c0 = acc;
      uint64_t c1 = 0ULL;
      uint64_t c2 = 0ULL;
      const uint8_t* p0 = p;
      const uint8_t* p1 = p + 4096U;
      const uint8_t* p2 = p + 8192U;
      for (size_t i = 0; i < 4096U; i += 8U) {
        uint64_t v0, v1, v2;
        memcpy(&v0, p0 + i, 8U);
        memcpy(&v1, p1 + i, 8U);
        memcpy(&v2, p2 + i, 8U);
        __asm__("crc32q %1, %0" : "+r"(c0) : "r"(v0));
        __asm__("crc32q %1, %0" : "+r"(c1) : "r"(v1));
        __asm__("crc32q %1, %0" : "+r"(c2) : "r"(v2));
      }
      uint32_t merged = gf2_matrix_times(mat_8192, (uint32_t)c0) ^
                        gf2_matrix_times(mat_4096, (uint32_t)c1) ^ (uint32_t)c2;
      acc = (uint64_t)merged;
      p += 12288U;
      len -= 12288U;
    }
  }
  while (len >= 32U) {
    uint64_t v0, v1, v2, v3;
    memcpy(&v0, p, 8U);
    memcpy(&v1, p + 8U, 8U);
    memcpy(&v2, p + 16U, 8U);
    memcpy(&v3, p + 24U, 8U);
    __asm__("crc32q %1, %0" : "+r"(acc) : "r"(v0));
    __asm__("crc32q %1, %0" : "+r"(acc) : "r"(v1));
    __asm__("crc32q %1, %0" : "+r"(acc) : "r"(v2));
    __asm__("crc32q %1, %0" : "+r"(acc) : "r"(v3));
    p += 32U;
    len -= 32U;
  }
  while (len >= 8U) {
    uint64_t v;
    memcpy(&v, p, 8U);
    __asm__("crc32q %1, %0" : "+r"(acc) : "r"(v));
    p += 8U;
    len -= 8U;
  }
  uint32_t acc32 = (uint32_t)acc;
  while (len-- > 0U) {
    uint8_t b = *p++;
    __asm__("crc32b %1, %0" : "+r"(acc32) : "r"(b));
  }
  return acc32;
}
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static int g_crc32c_sse42_avail = 0;
static pthread_once_t g_crc32c_sse42_once = PTHREAD_ONCE_INIT;

static void crc32c_detect_sse42_once(void) {
  g_crc32c_sse42_avail = __builtin_cpu_supports("sse4.2") ? 1 : 0;
}
#endif

static uint32_t crc32c_update(uint32_t acc, const void* data, size_t len) {
  const uint8_t* p = (const uint8_t*)data;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  pthread_once(&g_crc32c_sse42_once, crc32c_detect_sse42_once);
  if (g_crc32c_sse42_avail) {
    return crc32c_sse42_update(acc, p, len);
  }
#endif
  return crc32c_sw_update(acc, p, len);
}

static uint32_t crc32c_compute(const void* data, size_t len) {
  return ~crc32c_update(0xFFFFFFFFU, data, len);
}

static uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

uint64_t mf_kvstore_hash64(const void* data, size_t len) {
  const uint8_t* p = (const uint8_t*)data;
  uint64_t h1 = 0xCBF29CE484222325ULL ^ (uint64_t)len;
  uint64_t h2 = 0x84222325CBF29CE4ULL ^ ((uint64_t)len * 0x9E3779B97F4A7C15ULL);
  for (size_t i = 0; i < len; ++i) {
    h1 ^= (uint64_t)p[i];
    h1 *= 0x100000001B3ULL;
    h2 ^= (uint64_t)p[len - 1U - i] + (uint64_t)i * 131ULL;
    h2 *= 0x100000001B3ULL;
  }
  return splitmix64(h1 ^ (h2 >> 17)) ^ splitmix64(h2 ^ (h1 >> 13));
}

mf_kv_key_v1 mf_kvstore_make_key(uint16_t namespace_id, uint64_t model_hash,
                                 const void* prefix_bytes, size_t prefix_len,
                                 uint32_t layer_id, uint32_t chunk_index,
                                 uint16_t kv_dtype) {
  mf_kv_key_v1 k;
  memset(&k, 0, sizeof(k));
  k.model_hash = model_hash;
  k.prefix_hash = mf_kvstore_hash64(prefix_bytes, prefix_len);
  k.layer_id = layer_id;
  k.chunk_index = chunk_index;
  k.kv_dtype = kv_dtype;
  k.namespace_id = namespace_id;
  return k;
}

static int kv_key_equal(const mf_kv_key_v1* a, const mf_kv_key_v1* b) {
  return a->model_hash == b->model_hash && a->prefix_hash == b->prefix_hash &&
         a->layer_id == b->layer_id && a->chunk_index == b->chunk_index &&
         a->kv_dtype == b->kv_dtype && a->namespace_id == b->namespace_id;
}

static void kv_maybe_preallocate_seg(mf_kvstore_t* s, uint32_t wlane,
                                     uint64_t end_off) {
  mf_blockio_t* bio = s->write_bio[wlane];
  if (bio == NULL) return;
  const uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
  uint64_t cur_prealloc =
      __atomic_load_n(&s->seg_preallocated_bytes, __ATOMIC_ACQUIRE);
  const uint64_t reuse_floor =
      __atomic_load_n(&s->ephemeral_reuse_floor_bytes, __ATOMIC_ACQUIRE);
  const uint64_t lookahead =
      (reuse_floor > 0ULL && cur_prealloc == reuse_floor)
          ? (1ULL * kGiB)
          : ((s->segment_cap_bytes >= 32ULL * kGiB) ? (4ULL * kGiB) : (1ULL * kGiB));
  int proactive = 0;
  if (end_off <= cur_prealloc) {
    /* Stay tightly inside reuse_floor without proactively allocating extra 8 GiB chunks
     * until live data actually requires growing past reuse_floor. */
    if (reuse_floor > 0ULL && cur_prealloc == reuse_floor) {
      return;
    }
    /* Fast path: well inside preallocated extent, zero mutex contention! */
    const uint64_t trigger =
        (cur_prealloc > lookahead) ? (cur_prealloc - lookahead) : 0ULL;
    if (cur_prealloc >= s->segment_cap_bytes || end_off <= trigger) {
      return;
    }
    /* Within lookahead of prealloc frontier: trylock so sibling lanes inside <= cur_prealloc
     * never stall waiting on another lane's incremental fallocate! */
    if (pthread_mutex_trylock(&s->prealloc_mu) != 0) {
      return;
    }
    proactive = 1;
  } else {
    pthread_mutex_lock(&s->prealloc_mu);
  }
  cur_prealloc =
      __atomic_load_n(&s->seg_preallocated_bytes, __ATOMIC_RELAXED);
  const uint64_t desired_end =
      proactive ? ((end_off > UINT64_MAX - lookahead) ? s->segment_cap_bytes
                                                      : (end_off + lookahead))
                : end_off;
  if (desired_end <= cur_prealloc || cur_prealloc >= s->segment_cap_bytes) {
    pthread_mutex_unlock(&s->prealloc_mu);
    return;
  }
  const uint64_t chunk =
      (s->segment_cap_bytes >= 32ULL * kGiB)
          ? (8ULL * kGiB)
          : ((s->segment_cap_bytes >= 8ULL * kGiB) ? (4ULL * kGiB) : (1ULL * kGiB));
  uint64_t target = (desired_end > UINT64_MAX - (chunk - 1ULL))
                        ? s->segment_cap_bytes
                        : align_up_u64(desired_end, chunk);
  if (target > s->segment_cap_bytes) target = s->segment_cap_bytes;
  if (target <= cur_prealloc) {
    pthread_mutex_unlock(&s->prealloc_mu);
    return;
  }

  int rc = mf_blockio_preallocate_range(bio, cur_prealloc, target - cur_prealloc);
  if (rc == 0) {
    __atomic_store_n(&s->seg_preallocated_bytes, target, __ATOMIC_RELEASE);
    atomic_fetch_add_explicit(&s->stat_prealloc_calls, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&s->stat_prealloc_bytes_total, target - cur_prealloc,
                              memory_order_relaxed);
    uint64_t prev_peak =
        atomic_load_explicit(&s->stat_peak_seg_prealloc_bytes, memory_order_relaxed);
    if (target > prev_peak) {
      atomic_store_explicit(&s->stat_peak_seg_prealloc_bytes, target, memory_order_relaxed);
    }
  } else {
    __atomic_store_n(&s->seg_preallocated_bytes, s->segment_cap_bytes,
                     __ATOMIC_RELEASE);
  }
  pthread_mutex_unlock(&s->prealloc_mu);
}

static int ensure_dir_exists(const char* path) {
  struct stat st;
  if (stat(path, &st) == 0) {
    return S_ISDIR(st.st_mode) ? 0 : -ENOTDIR;
  }
  if (mkdir(path, 0755) == 0) return 0;
  return -errno;
}

static uint32_t kv_key_hash32(const mf_kv_key_v1* k) {
  uint64_t h = splitmix64(k->model_hash ^ (k->prefix_hash * 0x9E3779B97F4A7C15ULL));
  uint64_t lo = ((uint64_t)k->layer_id << 32) | (uint64_t)k->chunk_index;
  uint64_t hi = ((uint64_t)k->kv_dtype << 16) | (uint64_t)k->namespace_id;
  h ^= splitmix64(lo ^ (hi * 0xBF58476D1CE4E5B9ULL));
  return (uint32_t)(h ^ (h >> 32));
}

static void kv_hash_clear_locked(mf_kvstore_t* s) {
  if (s->hash_slots == NULL || s->hash_cap == 0U) return;
  for (uint32_t i = 0U; i < s->hash_cap; ++i) {
    __atomic_store_n(&s->hash_slots[i], -1, __ATOMIC_RELAXED);
  }
}

static void kv_hash_insert_locked(mf_kvstore_t* s, uint32_t entry_idx) {
  if (s->hash_slots == NULL || s->hash_cap == 0U) return;
  const uint32_t mask = s->hash_cap - 1U;
  uint32_t b = kv_key_hash32(&s->entries[entry_idx].key) & mask;
  for (uint32_t probe = 0U; probe < s->hash_cap; ++probe) {
    const int32_t cur = s->hash_slots[b];
    if (cur < 0) {
      __atomic_store_n(&s->hash_slots[b], (int32_t)entry_idx, __ATOMIC_RELAXED);
      return;
    }
    if ((uint32_t)cur == entry_idx) {
      return;
    }
    b = (b + 1U) & mask;
  }
}

static void kv_hash_remove_locked(mf_kvstore_t* s, uint32_t entry_idx) {
  if (s->hash_slots == NULL || s->hash_cap == 0U) return;
  const uint32_t mask = s->hash_cap - 1U;
  uint32_t b = kv_key_hash32(&s->entries[entry_idx].key) & mask;
  uint32_t pos = s->hash_cap;
  for (uint32_t probe = 0U; probe < s->hash_cap; ++probe) {
    const int32_t cur = s->hash_slots[b];
    if (cur < 0) {
      return;
    }
    if ((uint32_t)cur == entry_idx) {
      pos = b;
      break;
    }
    b = (b + 1U) & mask;
  }
  if (pos >= s->hash_cap) return;

  /* Backward-shift deletion: zero tombstones, O(1) expected probe length preserved. */
  uint32_t hole = pos;
  uint32_t cur = (hole + 1U) & mask;
  for (;;) {
    const int32_t cur_slot = s->hash_slots[cur];
    if (cur_slot < 0) {
      __atomic_store_n(&s->hash_slots[hole], -1, __ATOMIC_RELAXED);
      return;
    }
    const uint32_t home = kv_key_hash32(&s->entries[cur_slot].key) & mask;
    if (((hole - home) & mask) < ((cur - home) & mask)) {
      __atomic_store_n(&s->hash_slots[hole], cur_slot, __ATOMIC_RELAXED);
      hole = cur;
    }
    cur = (cur + 1U) & mask;
  }
}

static void evict_entry_locked_ex(mf_kvstore_t* s, uint32_t idx,
                                  int count_eviction) {
  mf_kv_index_entry_t* e = &s->entries[idx];
  if (!e->occupied) return;
  kv_hash_remove_locked(s, idx);
  if (s->live_bytes >= e->aligned_len) {
    s->live_bytes -= e->aligned_len;
  } else {
    s->live_bytes = 0;
  }
  if (e->hot_resident) {
    if (s->hotpool_used_bytes >= e->hot_byte_len) {
      s->hotpool_used_bytes -= e->hot_byte_len;
    } else {
      s->hotpool_used_bytes = 0;
    }
    if (s->hotpool_resident_count > 0) {
      s->hotpool_resident_count--;
    }
  }
  kv_entry_zero_relaxed(e);
  if (s->entry_count > 0) s->entry_count--;
  atomic_store_explicit(&s->entry_count_atomic, s->entry_count, memory_order_release);
  while (s->high_water_idx > 0U && !s->entries[s->high_water_idx - 1U].occupied &&
         !kv_is_slot_write_active_locked(s, (int)(s->high_water_idx - 1U))) {
    s->high_water_idx--;
  }
  if (idx < s->free_slot_hint) {
    s->free_slot_hint = idx;
  }
  if (s->free_slot_hint > s->high_water_idx) {
    s->free_slot_hint = s->high_water_idx;
  }
  if (s->entry_count == 0U) {
    atomic_thread_fence(memory_order_seq_cst);
    if (!kv_any_write_active_locked(s) && !kv_any_read_active_locked(s)) {
      s->write_head = 0ULL;
      s->max_extent_end = 0ULL;
      s->ring_cursor = 0ULL;
      s->last_write_end = 0ULL;
      s->free_slot_hint = 0U;
      kv_free_extents_clear_locked(s);
    }
  }
  if (count_eviction) {
    atomic_fetch_add_explicit(&s->eviction_count, 1ULL, memory_order_relaxed);
  }
}

static void evict_entry_locked(mf_kvstore_t* s, uint32_t idx) {
  evict_entry_locked_ex(s, idx, 1);
}

static int find_entry_locked(const mf_kvstore_t* s, const mf_kv_key_v1* key) {
  if (s->entry_count == 0U || s->hash_slots == NULL || s->hash_cap == 0U) {
    return -1;
  }
  const uint32_t mask = s->hash_cap - 1U;
  uint32_t b = kv_key_hash32(key) & mask;
  for (uint32_t probe = 0U; probe < s->hash_cap; ++probe) {
    const int32_t slot = s->hash_slots[b];
    if (slot < 0) {
      return -1;
    }
    if (s->entries[slot].occupied && kv_key_equal(&s->entries[slot].key, key)) {
      return (int)slot;
    }
    b = (b + 1U) & mask;
  }
  return -1;
}

/* Lock-free optimistic seqlock probe + read_guard[rlane] handoff; falls back to
 * store->mu only when a concurrent writer actively conflicts on key/extent or mutates
 * the index continuously for > 8 optimistic attempts. */
static int kv_read_acquire_entry(mf_kvstore_t* store, uint32_t rlane,
                                 const mf_kv_key_v1* key, uint64_t lru_val,
                                 int check_cap, uint32_t out_cap,
                                 int out_buf_null,
                                 mf_kv_index_entry_t* out_snap) {
  const uint32_t hash_val = kv_key_hash32(key);
  const uint32_t mask = store->hash_cap - 1U;
  const uint32_t max_entries = store->max_entries;

  for (int attempt = 0; attempt < 8; ++attempt) {
    const uint64_t seq0 = kv_seqlock_read_begin(store);
    if (__builtin_expect((seq0 & 1ULL) != 0ULL, 0)) {
      kv_cpu_relax();
      continue;
    }
    if (__builtin_expect(
            atomic_load_explicit(&store->entry_count_atomic, memory_order_relaxed) == 0U,
            0)) {
      const int wconf = kv_write_conflicts_key_relaxed(store, key);
      if (kv_seqlock_read_retry(store, seq0)) {
        continue;
      }
      if (wconf) {
        break;
      }
      return MF_KV_ERR_NOT_FOUND;
    }

    int found_slot = -1;
    mf_kv_index_entry_t snap;
    memset(&snap, 0, sizeof(snap));
    uint32_t b = hash_val & mask;
    int seq_dirty = 0;
    for (uint32_t probe = 0U; probe < store->hash_cap; ++probe) {
      if (__builtin_expect(probe >= 16U &&
                               atomic_load_explicit(&store->idx_seq,
                                                    memory_order_relaxed) != seq0,
                           0)) {
        seq_dirty = 1;
        break;
      }
      const int32_t slot = __atomic_load_n(&store->hash_slots[b], __ATOMIC_RELAXED);
      if (slot < 0) {
        break;
      }
      if (__builtin_expect((uint32_t)slot >= max_entries, 0)) {
        seq_dirty = 1;
        break;
      }
      kv_entry_load_relaxed(&store->entries[slot], &snap);
      if (snap.occupied && kv_key_equal(&snap.key, key)) {
        found_slot = (int)slot;
        break;
      }
      b = (b + 1U) & mask;
    }
    if (seq_dirty) {
      continue;
    }

    if (found_slot < 0) {
      const int wconf = kv_write_conflicts_key_relaxed(store, key);
      if (kv_seqlock_read_retry(store, seq0)) {
        continue;
      }
      if (wconf) {
        break;
      }
      return MF_KV_ERR_NOT_FOUND;
    }

    const int wconf = kv_write_conflicts_entry_relaxed(store, found_slot, &snap, key);
    if (__builtin_expect(wconf != 0, 0)) {
      if (kv_seqlock_read_retry(store, seq0)) {
        continue;
      }
      break;
    }

    if (check_cap && (snap.payload_len > out_cap ||
                      (snap.payload_len > 0U && out_buf_null))) {
      if (kv_seqlock_read_retry(store, seq0)) {
        continue;
      }
      *out_snap = snap;
      return MF_KV_ERR_TOO_SMALL;
    }

    /* Publish read_guard[rlane] with Dekker seq_cst fence before verifying idx_seq == seq0. */
    atomic_store_explicit(&store->read_guard[rlane].off, snap.offset, memory_order_relaxed);
    atomic_store_explicit(&store->read_guard[rlane].len, (uint64_t)snap.aligned_len,
                          memory_order_relaxed);
    atomic_store_explicit(&store->read_guard[rlane].active, 1U, memory_order_release);
    atomic_thread_fence(memory_order_seq_cst);
    if (__builtin_expect(
            atomic_load_explicit(&store->idx_seq, memory_order_acquire) == seq0, 1)) {
      __atomic_store_n(&store->entries[found_slot].last_access_ns, lru_val,
                       __ATOMIC_RELAXED);
      *out_snap = snap;
      return MF_KV_OK;
    }
    /* Writer raced into index: cancel read_guard safely (waking any waiter) and retry. */
    kv_end_read_dma(store, rlane);
  }

  /* Slow fallback: wait for conflicting active write under store->mu. */
  pthread_mutex_lock(&store->mu);
  int idx = -1;
  for (;;) {
    if (kv_write_conflicts_key_locked(store, key)) {
      store->write_waiters++;
      pthread_cond_wait(&store->write_drain_cv, &store->mu);
      store->write_waiters--;
      continue;
    }
    idx = find_entry_locked(store, key);
    if (idx < 0) {
      pthread_mutex_unlock(&store->mu);
      return MF_KV_ERR_NOT_FOUND;
    }
    if (kv_write_conflicts_entry_locked(store, idx, key)) {
      store->write_waiters++;
      pthread_cond_wait(&store->write_drain_cv, &store->mu);
      store->write_waiters--;
      continue;
    }
    break;
  }
  mf_kv_index_entry_t e_snap = store->entries[idx];
  if (check_cap && (e_snap.payload_len > out_cap ||
                    (e_snap.payload_len > 0U && out_buf_null))) {
    pthread_mutex_unlock(&store->mu);
    *out_snap = e_snap;
    return MF_KV_ERR_TOO_SMALL;
  }
  __atomic_store_n(&store->entries[idx].last_access_ns, lru_val, __ATOMIC_RELAXED);
  kv_begin_read_dma_locked(store, rlane, e_snap.offset, e_snap.aligned_len);
  pthread_mutex_unlock(&store->mu);
  *out_snap = e_snap;
  return MF_KV_OK;
}

static int find_free_slot_locked(mf_kvstore_t* s) {
  uint32_t start = s->free_slot_hint;
  if (start > s->high_water_idx) {
    start = s->high_water_idx;
  }
  for (uint32_t i = start; i < s->high_water_idx; ++i) {
    if (!s->entries[i].occupied && !kv_is_slot_write_active_locked(s, (int)i)) {
      s->free_slot_hint = i;
      return (int)i;
    }
  }
  if (s->high_water_idx < s->max_entries) {
    s->free_slot_hint = s->high_water_idx;
    return (int)s->high_water_idx;
  }
  for (uint32_t i = 0U; i < start; ++i) {
    if (!s->entries[i].occupied && !kv_is_slot_write_active_locked(s, (int)i)) {
      s->free_slot_hint = i;
      return (int)i;
    }
  }
  return -1;
}

static int find_lru_entry_locked(const mf_kvstore_t* s) {
  int best = -1;
  uint64_t best_ts = UINT64_MAX;
  for (uint32_t i = 0; i < s->high_water_idx; ++i) {
    if (!s->entries[i].occupied || kv_is_slot_write_active_locked(s, (int)i)) {
      continue;
    }
    const uint64_t ts = __atomic_load_n(&s->entries[i].last_access_ns, __ATOMIC_RELAXED);
    if (ts < best_ts) {
      best_ts = ts;
      best = (int)i;
    }
  }
  return best;
}

static int kv_can_grow_right_locked(const mf_kvstore_t* s, uint64_t old_end,
                                    uint64_t need) {
  if (!s->ephemeral_no_crc || need == 0ULL ||
      old_end > s->segment_cap_bytes || need > s->segment_cap_bytes - old_end) {
    return 0;
  }
  if (kv_range_overlaps_active_io_locked(s, old_end, need)) {
    return 0;
  }
  if (old_end == s->write_head && !kv_entry_overlaps_locked(s, old_end, need)) {
    return 1;
  }
  if (s->free_extent_count == 0U) {
    return 0;
  }
  /* Binary search for the first free extent whose end > old_end. */
  uint32_t lo = 0U;
  uint32_t hi = s->free_extent_count;
  while (lo < hi) {
    uint32_t mid = lo + ((hi - lo) >> 1U);
    if (s->free_extents[mid].offset + s->free_extents[mid].aligned_len <= old_end) {
      lo = mid + 1U;
    } else {
      hi = mid;
    }
  }
  if (lo < s->free_extent_count) {
    const mf_kv_free_extent_t* fe = &s->free_extents[lo];
    if (fe->offset <= old_end && fe->offset + fe->aligned_len >= old_end + need) {
      return 2;
    }
  }
  return 0;
}

static void evict_overlapping_locked(mf_kvstore_t* s, uint64_t start,
                                     uint64_t len) {
  kv_free_extents_invalidate_range_locked(s, start, len);
  uint64_t end = start + len;
  for (uint32_t i = 0; i < s->high_water_idx; ++i) {
    mf_kv_index_entry_t* e = &s->entries[i];
    if (!e->occupied || kv_is_slot_write_active_locked(s, (int)i)) continue;
    uint64_t es = e->offset;
    uint64_t ee = e->offset + e->aligned_len;
    if (start < ee && es < end) {
      evict_entry_locked(s, i);
      if (s->ephemeral_no_crc &&
          !(s->entry_count == 0U && s->write_head == 0ULL &&
            s->max_extent_end == 0ULL)) {
        if (es < start) {
          kv_free_extents_push_locked(s, es, (uint32_t)(start - es));
        }
        if (ee > end) {
          kv_free_extents_push_locked(s, end, (uint32_t)(ee - end));
        }
      }
    }
  }
}

static int load_index_locked(mf_kvstore_t* s) {
  int fd = open(s->idx_path, O_RDONLY);
  if (fd < 0) {
    return (errno == ENOENT) ? 0 : -errno;
  }
  mf_kv_index_file_hdr_t hdr;
  ssize_t n = pread(fd, &hdr, sizeof(hdr), 0);
  if (n != (ssize_t)sizeof(hdr) || hdr.magic != MF_KVSTORE_IDX_MAGIC ||
      hdr.version != MF_KVSTORE_IDX_VERSION ||
      hdr.entry_count > s->max_entries) {
    close(fd);
    return MF_KV_ERR_CORRUPT;
  }

  size_t bytes = (size_t)hdr.entry_count * sizeof(mf_kv_index_entry_t);
  mf_kv_index_entry_t* tmp = NULL;
  if (bytes > 0) {
    tmp = (mf_kv_index_entry_t*)malloc(bytes);
    if (tmp == NULL) {
      close(fd);
      return MF_KV_ERR_NOMEM;
    }
    ssize_t rn = pread(fd, tmp, bytes, (off_t)sizeof(hdr));
    if (rn != (ssize_t)bytes) {
      free(tmp);
      close(fd);
      return MF_KV_ERR_CORRUPT;
    }
    if (crc32_ieee(tmp, bytes) != hdr.data_crc32) {
      free(tmp);
      close(fd);
      return MF_KV_ERR_CORRUPT;
    }
  }
  close(fd);

  memset(s->entries, 0, (size_t)s->max_entries * sizeof(mf_kv_index_entry_t));
  kv_hash_clear_locked(s);
  s->entry_count = 0;
  s->high_water_idx = 0U;
  s->free_slot_hint = 0U;
  s->max_extent_end = 0ULL;
  s->live_bytes = 0;
  s->hotpool_used_bytes = 0;
  s->hotpool_resident_count = 0;
  uint64_t max_lru = 0ULL;
  for (uint32_t i = 0; i < hdr.entry_count; ++i) {
    if (!tmp[i].occupied || tmp[i].no_header != 0U) continue;
    if (tmp[i].offset + tmp[i].aligned_len > s->segment_cap_bytes) continue;
    if (find_entry_locked(s, &tmp[i].key) >= 0) continue;
    const uint32_t dst_idx = s->entry_count;
    s->entries[dst_idx] = tmp[i];
    s->entries[dst_idx].hot_resident = 0;
    s->entries[dst_idx].hot_slot_id = 0;
    s->entries[dst_idx].hot_byte_len = 0;
    if (tmp[i].last_access_ns > max_lru && tmp[i].last_access_ns < UINT64_MAX) {
      max_lru = tmp[i].last_access_ns;
    }
    s->live_bytes += tmp[i].aligned_len;
    s->entry_count++;
    kv_hash_insert_locked(s, dst_idx);
    const uint64_t extent_end = tmp[i].offset + (uint64_t)tmp[i].aligned_len;
    if (extent_end > s->max_extent_end) {
      s->max_extent_end = extent_end;
    }
  }
  atomic_store_explicit(&s->entry_count_atomic, s->entry_count, memory_order_release);
  atomic_store_explicit(&s->lru_seq, max_lru, memory_order_relaxed);
  s->high_water_idx = s->entry_count;
  s->free_slot_hint = s->entry_count;
  free(tmp);

  if (hdr.write_head < s->segment_cap_bytes) {
    s->write_head = align_down_u64(hdr.write_head, MF_KVSTORE_ALIGN);
  }
  uint64_t today = current_day_epoch();
  if (hdr.day_epoch == today) {
    s->bytes_written_today = hdr.bytes_written_today;
    s->day_epoch = today;
    if (s->daily_write_budget_bytes > 0 &&
        s->bytes_written_today >= s->daily_write_budget_bytes) {
      s->tbw_budget_tripped = 1;
      s->read_only_active = 1;
    }
  } else {
    s->bytes_written_today = 0;
    s->day_epoch = today;
  }
  return 0;
}

static int flush_index_locked(mf_kvstore_t* s) {
  char tmp_path[PATH_MAX];
  int wn = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", s->idx_path,
                    (int)getpid());
  if (wn < 0 || (size_t)wn >= sizeof(tmp_path)) return MF_KV_ERR_INVALID_ARG;

  mf_kv_index_entry_t* packed = NULL;
  uint32_t count = 0;
  if (s->entry_count > 0) {
    packed = (mf_kv_index_entry_t*)calloc(s->entry_count,
                                          sizeof(mf_kv_index_entry_t));
    if (packed == NULL) return MF_KV_ERR_NOMEM;
    for (uint32_t i = 0; i < s->high_water_idx && count < s->entry_count; ++i) {
      if (s->entries[i].occupied) {
        packed[count++] = s->entries[i];
      }
    }
  }

  mf_kv_index_file_hdr_t hdr;
  memset(&hdr, 0, sizeof(hdr));
  hdr.magic = MF_KVSTORE_IDX_MAGIC;
  hdr.version = MF_KVSTORE_IDX_VERSION;
  hdr.entry_count = count;
  hdr.data_crc32 =
      (count > 0) ? crc32_ieee(packed, (size_t)count * sizeof(*packed)) : 0U;
  hdr.write_head = s->write_head;
  hdr.segment_cap_bytes = s->segment_cap_bytes;
  hdr.bytes_written_today = s->bytes_written_today;
  hdr.day_epoch = s->day_epoch;

  int fd = open(tmp_path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
  if (fd < 0) {
    free(packed);
    return MF_KV_ERR_IO;
  }
  ssize_t w1 = write(fd, &hdr, sizeof(hdr));
  size_t payload_bytes = (size_t)count * sizeof(*packed);
  ssize_t w2 =
      (payload_bytes > 0) ? write(fd, packed, payload_bytes) : (ssize_t)0;
  free(packed);

  if (w1 != (ssize_t)sizeof(hdr) || w2 != (ssize_t)payload_bytes ||
      fsync(fd) != 0) {
    close(fd);
    unlink(tmp_path);
    return MF_KV_ERR_IO;
  }
  close(fd);

  if (rename(tmp_path, s->idx_path) != 0) {
    unlink(tmp_path);
    return MF_KV_ERR_IO;
  }
  int dfd = open(s->store_dir, O_RDONLY | O_DIRECTORY);
  if (dfd >= 0) {
    (void)fsync(dfd);
    close(dfd);
  }
  return MF_KV_OK;
}

void mf_kvstore_opts_init_default(mf_kvstore_opts_t* out_opts,
                                  const char* store_dir) {
  if (out_opts == NULL) return;
  memset(out_opts, 0, sizeof(*out_opts));
  out_opts->store_dir = store_dir;
  out_opts->max_entries = MF_KVSTORE_DEFAULT_MAX_ENTRIES;
  out_opts->quick_calibrate = 1;
  out_opts->allow_read_only = 1;
  out_opts->auto_flush_index_on_close = 1;
}

static void kv_open_cleanup(mf_kvstore_t* s) {
  if (s == NULL) return;
  for (uint32_t i = 0U; i < MF_KVSTORE_READ_LANES; ++i) {
    if (s->read_bio[i] != NULL && s->read_bio[i] != s->write_bio[0]) {
      mf_blockio_close(s->read_bio[i]);
    }
    s->read_bio[i] = NULL;
    free(s->read_hdr_blk[i]);
    s->read_hdr_blk[i] = NULL;
  }
  for (uint32_t i = 0U; i < MF_KVSTORE_WRITE_LANES; ++i) {
    if (s->write_bio[i] != NULL) {
      mf_blockio_close(s->write_bio[i]);
    }
    s->write_bio[i] = NULL;
    free(s->write_hdr_blk[i]);
    s->write_hdr_blk[i] = NULL;
    free(s->write_tail_blk[i]);
    s->write_tail_blk[i] = NULL;
  }
  free(s->hash_slots);
  s->hash_slots = NULL;
  s->hash_cap = 0U;
  free(s->entries);
  pthread_cond_destroy(&s->write_drain_cv);
  pthread_cond_destroy(&s->read_drain_cv);
  pthread_mutex_destroy(&s->mu);
  pthread_mutex_destroy(&s->prealloc_mu);
  for (uint32_t i = 0U; i < MF_KVSTORE_READ_LANES; ++i) {
    pthread_mutex_destroy(&s->read_io_mu[i].mu);
  }
  for (uint32_t i = 0U; i < MF_KVSTORE_WRITE_LANES; ++i) {
    pthread_mutex_destroy(&s->write_io_mu[i].mu);
  }
  free(s);
}

int mf_kvstore_open(const mf_kvstore_opts_t* opts, mf_kvstore_t** out_store) {
  if (opts == NULL || opts->store_dir == NULL || opts->store_dir[0] == '\0' ||
      out_store == NULL) {
    return MF_KV_ERR_INVALID_ARG;
  }
  *out_store = NULL;

  if (ensure_dir_exists(opts->store_dir) != 0) {
    return MF_KV_ERR_IO;
  }

  mf_kvstore_t* s = (mf_kvstore_t*)calloc(1, sizeof(*s));
  if (s == NULL) return MF_KV_ERR_NOMEM;
  atomic_init(&s->idx_seq, 0ULL);
  atomic_init(&s->read_waiters_atomic, 0U);
  atomic_init(&s->entry_count_atomic, 0U);
  atomic_init(&s->tail_rewind_blocked_atomic, 0U);
  for (uint32_t i = 0U; i < MF_KVSTORE_READ_LANES; ++i) {
    atomic_init(&s->read_guard[i].off, 0ULL);
    atomic_init(&s->read_guard[i].len, 0ULL);
    atomic_init(&s->read_guard[i].active, 0U);
  }
  atomic_init(&s->write_rr, 0U);
  atomic_init(&s->read_rr, 0U);
  atomic_init(&s->lru_seq, 0ULL);
  atomic_init(&s->bytes_read_total, 0ULL);
  atomic_init(&s->hit_count, 0ULL);
  atomic_init(&s->miss_count, 0ULL);
  atomic_init(&s->put_count, 0ULL);
  atomic_init(&s->eviction_count, 0ULL);
  atomic_init(&s->stat_peak_seg_prealloc_bytes, 0ULL);
  atomic_init(&s->stat_prealloc_calls, 0ULL);
  atomic_init(&s->stat_prealloc_bytes_total, 0ULL);
  for (uint32_t i = 0U; i < MF_KVSTORE_WRITE_LANES; ++i) {
    pthread_mutex_init(&s->write_io_mu[i].mu, NULL);
    s->write_active_slot[i] = -1;
    s->write_active_extra_count[i] = 0U;
    for (uint32_t k = 0U; k < MF_KVSTORE_MAX_BATCH_PUT - 1U; ++k) {
      s->write_active_extra_slots[i][k] = -1;
    }
  }
  for (uint32_t i = 0U; i < MF_KVSTORE_READ_LANES; ++i) {
    pthread_mutex_init(&s->read_io_mu[i].mu, NULL);
  }
  pthread_mutex_init(&s->prealloc_mu, NULL);
  pthread_mutex_init(&s->mu, NULL);
  pthread_cond_init(&s->read_drain_cv, NULL);
  pthread_cond_init(&s->write_drain_cv, NULL);
  snprintf(s->store_dir, sizeof(s->store_dir), "%s", opts->store_dir);
  snprintf(s->seg_path, sizeof(s->seg_path), "%s/kvstore.seg", opts->store_dir);
  snprintf(s->idx_path, sizeof(s->idx_path), "%s/kvstore.idx", opts->store_dir);

  if (opts->explicit_config != NULL) {
    s->config = *opts->explicit_config;
    s->report.struct_size = (uint32_t)sizeof(s->report);
    s->report.schema_version = MF_KVTIER_SCHEMA_VERSION;
    s->report.config = s->config;
  } else {
    mf_nvme_resolve_opts_t ropts;
    memset(&ropts, 0, sizeof(ropts));
    ropts.probe.target_dir = opts->store_dir;
    ropts.probe.quick_mode = opts->quick_calibrate;
    ropts.probe.gpu_buf_alloc = opts->gpu_buf_alloc;
    ropts.probe.gpu_buf_free = opts->gpu_buf_free;
    ropts.probe.gpu_buf_ctx = opts->gpu_buf_ctx;
    if (opts->policy_bounds != NULL) {
      ropts.bounds = *opts->policy_bounds;
    } else {
      mf_nvme_policy_bounds_init_default(&ropts.bounds);
    }
    ropts.cache_dir = opts->cache_dir;
    ropts.allow_auto_calibrate = opts->skip_calibration ? 0U : 1U;
    ropts.save_cache = opts->skip_calibration ? 0U : 1U;
    ropts.apply_env_overrides = 1U;

    int rc = mf_nvme_resolve_runtime_config(&ropts, &s->config, &s->report);
    if (rc != 0) {
      kv_open_cleanup(s);
      return MF_KV_ERR_IO;
    }
  }

  if (s->config.effective_tier_mode == MF_NVME_TIER_DISABLED ||
      s->config.health_state == MF_NVME_HEALTH_UNAVAILABLE) {
    kv_open_cleanup(s);
    return MF_KV_ERR_DISABLED;
  }
  if (s->config.health_state == MF_NVME_HEALTH_READ_ONLY_ONLY) {
    if (!opts->allow_read_only) {
      kv_open_cleanup(s);
      return MF_KV_ERR_READ_ONLY;
    }
    s->read_only_active = 1;
  }

  s->disk_quota_bytes = (opts->override_disk_quota_bytes > 0)
                            ? opts->override_disk_quota_bytes
                            : s->config.disk_quota_bytes;
  if (s->disk_quota_bytes < 1024ULL * 1024ULL) {
    s->disk_quota_bytes = 1024ULL * 1024ULL;
  }

  s->daily_write_budget_bytes = (opts->override_daily_write_budget_bytes > 0)
                                    ? opts->override_daily_write_budget_bytes
                                    : s->config.daily_write_budget_bytes;

  uint64_t seg_cap = (opts->segment_cap_bytes > 0) ? opts->segment_cap_bytes
                                                   : s->disk_quota_bytes;
  if (seg_cap > s->disk_quota_bytes) seg_cap = s->disk_quota_bytes;
  if (opts->segment_cap_bytes == 0 && seg_cap > MF_KVSTORE_DEFAULT_SEG_CAP &&
      opts->override_disk_quota_bytes == 0) {
    uint64_t max_default = 256ULL * 1024ULL * 1024ULL * 1024ULL;
    if (seg_cap > max_default) seg_cap = max_default;
  }
  seg_cap = align_down_u64(seg_cap, MF_KVSTORE_ALIGN);
  if (seg_cap < 256ULL * 1024ULL) seg_cap = 256ULL * 1024ULL;
  s->segment_cap_bytes = seg_cap;

  s->max_entries = (opts->max_entries > 0) ? opts->max_entries
                                           : MF_KVSTORE_DEFAULT_MAX_ENTRIES;
  s->entries = (mf_kv_index_entry_t*)calloc(s->max_entries,
                                            sizeof(mf_kv_index_entry_t));
  if (s->entries == NULL) {
    kv_open_cleanup(s);
    return MF_KV_ERR_NOMEM;
  }
  {
    uint32_t hcap = 64U;
    uint64_t min_hcap = (uint64_t)s->max_entries * 2ULL;
    if (min_hcap < 64ULL) min_hcap = 64ULL;
    while ((uint64_t)hcap < min_hcap && hcap < (1U << 31)) {
      hcap <<= 1U;
    }
    if ((uint64_t)hcap < min_hcap) {
      kv_open_cleanup(s);
      return MF_KV_ERR_NOMEM;
    }
    s->hash_slots = (int32_t*)malloc((size_t)hcap * sizeof(int32_t));
    if (s->hash_slots == NULL) {
      kv_open_cleanup(s);
      return MF_KV_ERR_NOMEM;
    }
    s->hash_cap = hcap;
    kv_hash_clear_locked(s);
  }

  for (uint32_t i = 0U; i < MF_KVSTORE_READ_LANES; ++i) {
    if (posix_memalign(&s->read_hdr_blk[i], MF_KVSTORE_ALIGN, MF_KVSTORE_HDR_STRIDE) != 0 ||
        s->read_hdr_blk[i] == NULL) {
      kv_open_cleanup(s);
      return MF_KV_ERR_NOMEM;
    }
    memset(s->read_hdr_blk[i], 0, MF_KVSTORE_HDR_STRIDE);
  }
  for (uint32_t i = 0U; i < MF_KVSTORE_WRITE_LANES; ++i) {
    if (posix_memalign(&s->write_hdr_blk[i], MF_KVSTORE_ALIGN, MF_KVSTORE_HDR_STRIDE) != 0 ||
        s->write_hdr_blk[i] == NULL ||
        posix_memalign(&s->write_tail_blk[i], MF_KVSTORE_ALIGN, MF_KVSTORE_ALIGN) != 0 ||
        s->write_tail_blk[i] == NULL) {
      kv_open_cleanup(s);
      return MF_KV_ERR_NOMEM;
    }
    memset(s->write_hdr_blk[i], 0, MF_KVSTORE_HDR_STRIDE);
    memset(s->write_tail_blk[i], 0, MF_KVSTORE_ALIGN);
  }

  s->ephemeral_no_crc = (opts->ephemeral_no_crc != 0U) ? 1U : 0U;
  {
    const char* tt_env = getenv("METAFLUX_NVME_TRUNCATE_TAIL");
    s->ephemeral_tail_truncate =
        (s->ephemeral_no_crc && (tt_env == NULL || strcmp(tt_env, "0") != 0)) ? 1U : 0U;
    const char* ring_env = getenv("METAFLUX_NVME_SEQ_RING");
    s->ephemeral_ring_mode =
        (s->ephemeral_no_crc && (ring_env == NULL || strcmp(ring_env, "0") != 0)) ? 1U : 0U;
  }
  s->auto_flush_on_close =
      s->ephemeral_no_crc ? 0U : opts->auto_flush_index_on_close;
  s->day_epoch = current_day_epoch();

  mf_nvme_optimal_config_v1 write_cfg = s->config;
  write_cfg.read_qd = s->read_only_active ? 64U : 8U;
  write_cfg.write_qd = 64U;
  if (s->ephemeral_no_crc) {
    /* Ephemeral spill stores run heavy mixed R+W (e.g. AdamW): avoid low-ioprio
     * write starvation under Linux kyber I/O scheduler! */
    write_cfg.write_ioprio_low = 0U;
  }
  const char* sqp_env = getenv("METAFLUX_NVME_SQPOLL");
  if (sqp_env == NULL || strcmp(sqp_env, "1") != 0) {
    write_cfg.use_sqpoll = 0U;
  }
  int brc = mf_blockio_open(s->seg_path, 0ULL, &write_cfg, &s->write_bio[0]);
  if (brc != 0 || s->write_bio[0] == NULL) {
    kv_open_cleanup(s);
    return MF_KV_ERR_IO;
  }
  s->write_lane_count = 1U;
  if (!s->read_only_active) {
    for (uint32_t i = 1U; i < MF_KVSTORE_WRITE_LANES; ++i) {
      if (mf_blockio_open(s->seg_path, 0ULL, &write_cfg, &s->write_bio[i]) == 0 &&
          s->write_bio[i] != NULL) {
        s->write_lane_count++;
      } else {
        s->write_bio[i] = NULL;
        break;
      }
    }
    mf_nvme_optimal_config_v1 read_cfg = write_cfg;
    read_cfg.health_state = MF_NVME_HEALTH_READ_ONLY_ONLY;
    read_cfg.read_qd = 64U;
    read_cfg.write_qd = 8U;
    s->read_lane_count = 0U;
    for (uint32_t i = 0U; i < MF_KVSTORE_READ_LANES; ++i) {
      if (mf_blockio_open(s->seg_path, 0ULL, &read_cfg, &s->read_bio[i]) == 0 &&
          s->read_bio[i] != NULL) {
        s->read_lane_count++;
      } else {
        s->read_bio[i] = NULL;
        break;
      }
    }
    if (s->read_lane_count == 0U) {
      s->read_bio[0] = s->write_bio[0];
      s->read_lane_count = 1U;
      s->shared_bio_fallback = 1U;
      for (uint32_t i = 1U; i < MF_KVSTORE_WRITE_LANES; ++i) {
        if (s->write_bio[i] != NULL) {
          mf_blockio_close(s->write_bio[i]);
          s->write_bio[i] = NULL;
        }
      }
      s->write_lane_count = 1U;
    } else {
      s->shared_bio_fallback = 0U;
    }
  } else {
    s->read_bio[0] = s->write_bio[0];
    s->read_lane_count = 1U;
    s->shared_bio_fallback = 1U;
    mf_nvme_optimal_config_v1 read_cfg = write_cfg;
    read_cfg.health_state = MF_NVME_HEALTH_READ_ONLY_ONLY;
    read_cfg.read_qd = 64U;
    read_cfg.write_qd = 8U;
    for (uint32_t i = 1U; i < MF_KVSTORE_READ_LANES; ++i) {
      if (mf_blockio_open(s->seg_path, 0ULL, &read_cfg, &s->read_bio[i]) == 0 &&
          s->read_bio[i] != NULL) {
        s->read_lane_count++;
      } else {
        s->read_bio[i] = NULL;
        break;
      }
    }
  }

  {
    struct stat seg_st;
    if (stat(s->seg_path, &seg_st) == 0 && seg_st.st_size > 0) {
      s->seg_preallocated_bytes = (uint64_t)seg_st.st_size;
    }
  }

  if (s->ephemeral_no_crc) {
    /* Ephemeral spill stores start clean per incarnation (no persistent v2 recovery). */
    if (!s->read_only_active) {
      (void)unlink(s->idx_path);
    }
  } else {
    (void)load_index_locked(s);
  }

  *out_store = s;
  return MF_KV_OK;
}

void mf_kvstore_close(mf_kvstore_t* store) {
  if (store == NULL) return;
  for (uint32_t w = 0U; w < MF_KVSTORE_WRITE_LANES; ++w) {
    pthread_mutex_lock(&store->write_io_mu[w].mu);
  }
  for (uint32_t r = 0U; r < MF_KVSTORE_READ_LANES; ++r) {
    pthread_mutex_lock(&store->read_io_mu[r].mu);
  }
  pthread_mutex_lock(&store->prealloc_mu);
  pthread_mutex_lock(&store->mu);
  if (store->auto_flush_on_close && !store->read_only_active &&
      !store->ephemeral_no_crc) {
    (void)flush_index_locked(store);
  }
  if (store->ephemeral_no_crc && !store->read_only_active &&
      store->entry_count == 0U && store->write_bio[0] != NULL &&
      __atomic_load_n(&store->seg_preallocated_bytes, __ATOMIC_ACQUIRE) > 0ULL) {
    if (mf_blockio_truncate_to(store->write_bio[0], 0ULL) == 0) {
      __atomic_store_n(&store->seg_preallocated_bytes, 0ULL, __ATOMIC_RELEASE);
    }
  }
  for (uint32_t i = 0U; i < MF_KVSTORE_READ_LANES; ++i) {
    if (store->read_bio[i] != NULL && store->read_bio[i] != store->write_bio[0]) {
      mf_blockio_close(store->read_bio[i]);
    }
    store->read_bio[i] = NULL;
    free(store->read_hdr_blk[i]);
    store->read_hdr_blk[i] = NULL;
  }
  for (uint32_t i = 0U; i < MF_KVSTORE_WRITE_LANES; ++i) {
    if (store->write_bio[i] != NULL) {
      mf_blockio_close(store->write_bio[i]);
    }
    store->write_bio[i] = NULL;
    free(store->write_hdr_blk[i]);
    store->write_hdr_blk[i] = NULL;
    free(store->write_tail_blk[i]);
    store->write_tail_blk[i] = NULL;
  }
  free(store->hash_slots);
  store->hash_slots = NULL;
  store->hash_cap = 0U;
  free(store->entries);
  store->entries = NULL;
  pthread_mutex_unlock(&store->mu);
  pthread_mutex_unlock(&store->prealloc_mu);
  for (uint32_t r = MF_KVSTORE_READ_LANES; r > 0U; --r) {
    pthread_mutex_unlock(&store->read_io_mu[r - 1U].mu);
  }
  for (uint32_t w = MF_KVSTORE_WRITE_LANES; w > 0U; --w) {
    pthread_mutex_unlock(&store->write_io_mu[w - 1U].mu);
  }
  pthread_cond_destroy(&store->write_drain_cv);
  pthread_cond_destroy(&store->read_drain_cv);
  pthread_mutex_destroy(&store->mu);
  pthread_mutex_destroy(&store->prealloc_mu);
  for (uint32_t r = 0U; r < MF_KVSTORE_READ_LANES; ++r) {
    pthread_mutex_destroy(&store->read_io_mu[r].mu);
  }
  for (uint32_t w = 0U; w < MF_KVSTORE_WRITE_LANES; ++w) {
    pthread_mutex_destroy(&store->write_io_mu[w].mu);
  }
  free(store);
}

int mf_kvstore_put(mf_kvstore_t* store, const mf_kv_key_v1* key,
                   const void* data, uint32_t len) {
  if (store == NULL || key == NULL || (data == NULL && len > 0)) {
    return MF_KV_ERR_INVALID_ARG;
  }

  const uint8_t no_header = store->ephemeral_no_crc;
  uint64_t raw_total =
      no_header ? (uint64_t)len : ((uint64_t)sizeof(mf_kv_record_hdr_t) + (uint64_t)len);
  uint64_t aligned_len = align_up_u64(raw_total, MF_KVSTORE_ALIGN);
  if (aligned_len > UINT32_MAX) return MF_KV_ERR_INVALID_ARG;

  const uint64_t today = current_day_epoch();
  uint32_t wlane = kv_acquire_write_lane(store);
  pthread_mutex_lock(&store->mu);

  if (today != store->day_epoch) {
    store->day_epoch = today;
    store->bytes_written_today = 0;
    if (store->tbw_budget_tripped &&
        store->config.health_state != MF_NVME_HEALTH_READ_ONLY_ONLY) {
      store->tbw_budget_tripped = 0;
      store->read_only_active = 0;
    }
  }

  if (store->read_only_active) {
    int rc = store->tbw_budget_tripped ? MF_KV_ERR_QUOTA : MF_KV_ERR_READ_ONLY;
    pthread_mutex_unlock(&store->mu);
    kv_release_write_lane(store, wlane);
    return rc;
  }

  if (aligned_len > store->segment_cap_bytes ||
      aligned_len > store->disk_quota_bytes) {
    pthread_mutex_unlock(&store->mu);
    kv_release_write_lane(store, wlane);
    return MF_KV_ERR_QUOTA;
  }

  if (store->daily_write_budget_bytes > 0 &&
      store->bytes_written_today + store->inflight_write_bytes + aligned_len >
          store->daily_write_budget_bytes) {
    store->tbw_budget_tripped = 1;
    store->read_only_active = 1;
    pthread_mutex_unlock(&store->mu);
    kv_release_write_lane(store, wlane);
    return MF_KV_ERR_QUOTA;
  }
  pthread_mutex_unlock(&store->mu);

  void* aligned_buf = NULL;
  if (aligned_len > 0ULL) {
    if (posix_memalign(&aligned_buf, MF_KVSTORE_ALIGN, (size_t)aligned_len) != 0 ||
        aligned_buf == NULL) {
      kv_release_write_lane(store, wlane);
      return MF_KV_ERR_NOMEM;
    }
    if (aligned_len > raw_total) {
      memset((uint8_t*)aligned_buf + raw_total, 0,
             (size_t)(aligned_len - raw_total));
    }
  }

  uint64_t now_ns = no_header ? 0ULL : now_monotonic_ns();
  uint32_t payload_crc = 0U;
  if (no_header) {
    if (len > 0U) {
      memcpy(aligned_buf, data, len);
    }
  } else {
    mf_kv_record_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = MF_KVSTORE_REC_MAGIC;
    hdr.version = 1U;
    hdr.payload_len = len;
    payload_crc = (len > 0) ? crc32_ieee(data, len) : 0U;
    hdr.payload_crc32 = payload_crc;
    hdr.key = *key;
    hdr.created_ns = now_ns;
    memcpy(aligned_buf, &hdr, sizeof(hdr));
    if (len > 0) {
      memcpy((uint8_t*)aligned_buf + sizeof(hdr), data, len);
    }
  }

  pthread_mutex_lock(&store->mu);
  uint64_t write_off = 0ULL;
  int reused_free_extent = 0;
  for (;;) {
    if (store->read_only_active) {
      int rc = store->tbw_budget_tripped ? MF_KV_ERR_QUOTA : MF_KV_ERR_READ_ONLY;
      free(aligned_buf);
      pthread_mutex_unlock(&store->mu);
      kv_release_write_lane(store, wlane);
      return rc;
    }
    if (store->daily_write_budget_bytes > 0 &&
        store->bytes_written_today + store->inflight_write_bytes + aligned_len >
            store->daily_write_budget_bytes) {
      store->tbw_budget_tripped = 1;
      store->read_only_active = 1;
      free(aligned_buf);
      pthread_mutex_unlock(&store->mu);
      kv_release_write_lane(store, wlane);
      return MF_KV_ERR_QUOTA;
    }
    if (kv_write_conflicts_key_locked(store, key)) {
      store->write_waiters++;
      pthread_cond_wait(&store->write_drain_cv, &store->mu);
      store->write_waiters--;
      continue;
    }
    reused_free_extent = 0;
    if (kv_find_free_extent_locked(store, aligned_len, &write_off)) {
      reused_free_extent = 1;
    } else {
      uint64_t head = store->write_head;
      if (head + aligned_len > store->segment_cap_bytes) {
        head = 0ULL;
      }
      write_off = head;
    }
    if (kv_write_overlaps_locked(store, write_off, aligned_len) ||
        (store->inflight_new_live_bytes + aligned_len > store->disk_quota_bytes &&
         kv_any_write_active_locked(store))) {
      store->write_waiters++;
      pthread_cond_wait(&store->write_drain_cv, &store->mu);
      store->write_waiters--;
      continue;
    }
    if (find_entry_locked(store, key) < 0 && find_free_slot_locked(store) < 0 &&
        find_lru_entry_locked(store) < 0 && kv_any_write_active_locked(store)) {
      store->write_waiters++;
      pthread_cond_wait(&store->write_drain_cv, &store->mu);
      store->write_waiters--;
      continue;
    }
    kv_seqlock_write_begin(store);
    if (kv_read_overlaps_locked(store, write_off, aligned_len)) {
      kv_seqlock_write_end(store);
      kv_wait_read_drain_locked(store, write_off, aligned_len);
      continue;
    }
    break;
  }

  int existing = find_entry_locked(store, key);
  if (existing >= 0) {
    evict_entry_locked(store, (uint32_t)existing);
  }
  if (!reused_free_extent && write_off < store->max_extent_end) {
    evict_overlapping_locked(store, write_off, aligned_len);
  }

  while (store->live_bytes + store->inflight_new_live_bytes + aligned_len >
         store->disk_quota_bytes) {
    int lru = find_lru_entry_locked(store);
    if (lru < 0) break;
    evict_entry_locked(store, (uint32_t)lru);
  }

  int slot = find_free_slot_locked(store);
  if (slot < 0) {
    int lru = find_lru_entry_locked(store);
    if (lru < 0) {
      kv_seqlock_write_end(store);
      free(aligned_buf);
      pthread_mutex_unlock(&store->mu);
      kv_release_write_lane(store, wlane);
      return MF_KV_ERR_NOMEM;
    }
    evict_entry_locked(store, (uint32_t)lru);
    slot = lru;
  }
  if (reused_free_extent) {
    kv_free_extents_invalidate_range_locked(store, write_off, aligned_len);
    if (write_off <= store->write_head &&
        store->write_head < write_off + aligned_len) {
      store->write_head = write_off + aligned_len;
      if (store->write_head >= store->segment_cap_bytes) {
        store->write_head = 0ULL;
      }
    }
  } else {
    store->write_head = write_off + aligned_len;
    if (store->write_head >= store->segment_cap_bytes) {
      store->write_head = 0ULL;
    }
  }
  kv_begin_write_dma_locked(store, wlane, key, write_off, aligned_len, aligned_len,
                            slot);
  kv_seqlock_write_end(store);
  pthread_mutex_unlock(&store->mu);

  int io_rc = 0;
  if (aligned_len > 0ULL) {
    kv_maybe_preallocate_seg(store, wlane, write_off + aligned_len);
    io_rc = no_header
                ? bio_transfer_ephemeral(store->write_bio[wlane], MF_KV_IO_WRITE,
                                         write_off, aligned_buf, aligned_len)
                : bio_transfer_parallel(store->write_bio[wlane], MF_KV_IO_WRITE,
                                        write_off, aligned_buf, aligned_len);
  }
  free(aligned_buf);

  const uint64_t lru_val = (io_rc == 0) ? next_lru_seq(store) : 0ULL;
  pthread_mutex_lock(&store->mu);
  kv_seqlock_write_begin_nofence(store);
  if (io_rc != 0) {
    atomic_thread_fence(memory_order_seq_cst);
    const int wake = kv_end_write_dma_locked(store, wlane);
    kv_seqlock_write_end(store);
    pthread_mutex_unlock(&store->mu);
    if (wake) {
      pthread_cond_broadcast(&store->write_drain_cv);
    }
    kv_release_write_lane(store, wlane);
    return MF_KV_ERR_IO;
  }

  mf_kv_index_entry_t* e = &store->entries[slot];
  kv_entry_publish_relaxed(e, key, write_off, lru_val, len, (uint32_t)aligned_len,
                           payload_crc, no_header, 0U, 0U, 0U);
  if ((uint32_t)slot + 1U > store->high_water_idx) {
    store->high_water_idx = (uint32_t)slot + 1U;
  }

  store->entry_count++;
  atomic_store_explicit(&store->entry_count_atomic, store->entry_count, memory_order_release);
  kv_hash_insert_locked(store, (uint32_t)slot);
  store->live_bytes += aligned_len;
  store->bytes_written_today += aligned_len;
  store->stat_bytes_written_total += aligned_len;
  if (store->live_bytes > store->stat_peak_live_bytes) {
    store->stat_peak_live_bytes = store->live_bytes;
  }

  const int wake = kv_end_write_dma_locked(store, wlane);
  kv_seqlock_write_end(store);
  pthread_mutex_unlock(&store->mu);
  if (wake) {
    pthread_cond_broadcast(&store->write_drain_cv);
  }
  kv_release_write_lane(store, wlane);
  atomic_fetch_add_explicit(&store->put_count, 1ULL, memory_order_relaxed);
  return MF_KV_OK;
}

int mf_kvstore_get(mf_kvstore_t* store, const mf_kv_key_v1* key, void* out_buf,
                   uint32_t out_cap, uint32_t* out_len) {
  if (store == NULL || key == NULL) return MF_KV_ERR_INVALID_ARG;

  const uint64_t lru_val = next_lru_seq(store);
  uint32_t rlane = kv_acquire_read_lane(store);
  mf_kv_index_entry_t e_snap;
  const int acq_rc = kv_read_acquire_entry(store, rlane, key, lru_val, 1, out_cap,
                                           out_buf == NULL ? 1 : 0, &e_snap);
  if (acq_rc != MF_KV_OK) {
    kv_release_read_lane(store, rlane);
    if (acq_rc == MF_KV_ERR_NOT_FOUND) {
      atomic_fetch_add_explicit(&store->miss_count, 1ULL, memory_order_relaxed);
    } else if (acq_rc == MF_KV_ERR_TOO_SMALL && out_len != NULL) {
      *out_len = e_snap.payload_len;
    }
    return acq_rc;
  }
  if (out_len != NULL) *out_len = e_snap.payload_len;

  if (e_snap.no_header) {
    if (e_snap.payload_len == 0U) {
      kv_end_read_dma(store, rlane);
      kv_release_read_lane(store, rlane);
    } else {
      void* aligned_buf = NULL;
      if (posix_memalign(&aligned_buf, MF_KVSTORE_ALIGN, e_snap.aligned_len) != 0 ||
          aligned_buf == NULL) {
        kv_end_read_dma(store, rlane);
        kv_release_read_lane(store, rlane);
        return MF_KV_ERR_NOMEM;
      }
      int io_rc = bio_transfer_ephemeral(store->read_bio[rlane], MF_KV_IO_READ,
                                         e_snap.offset, aligned_buf, e_snap.aligned_len);
      kv_end_read_dma(store, rlane);
      kv_release_read_lane(store, rlane);
      if (io_rc != 0) {
        free(aligned_buf);
        return MF_KV_ERR_IO;
      }
      memcpy(out_buf, aligned_buf, e_snap.payload_len);
      free(aligned_buf);
    }
    atomic_fetch_add_explicit(&store->hit_count, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&store->bytes_read_total, (uint64_t)e_snap.aligned_len,
                              memory_order_relaxed);
    return MF_KV_OK;
  }

  void* aligned_buf = NULL;
  if (posix_memalign(&aligned_buf, MF_KVSTORE_ALIGN, e_snap.aligned_len) != 0 ||
      aligned_buf == NULL) {
    kv_end_read_dma(store, rlane);
    kv_release_read_lane(store, rlane);
    return MF_KV_ERR_NOMEM;
  }

  int io_rc = bio_transfer_parallel(store->read_bio[rlane], MF_KV_IO_READ,
                                    e_snap.offset, aligned_buf, e_snap.aligned_len);
  kv_end_read_dma(store, rlane);
  kv_release_read_lane(store, rlane);
  if (io_rc != 0) {
    free(aligned_buf);
    return MF_KV_ERR_IO;
  }

  mf_kv_record_hdr_t hdr;
  memcpy(&hdr, aligned_buf, sizeof(hdr));
  if (hdr.magic != MF_KVSTORE_REC_MAGIC ||
      (hdr.version != 1U && hdr.version != 2U) ||
      hdr.payload_len != e_snap.payload_len || !kv_key_equal(&hdr.key, key)) {
    free(aligned_buf);
    return MF_KV_ERR_CORRUPT;
  }
  if (hdr.payload_len > 0) {
    size_t pay_off = (hdr.version == 2U) ? MF_KVSTORE_HDR_STRIDE : sizeof(hdr);
    if (pay_off + (size_t)hdr.payload_len > (size_t)e_snap.aligned_len) {
      free(aligned_buf);
      return MF_KV_ERR_CORRUPT;
    }
    const uint8_t* payload = (const uint8_t*)aligned_buf + pay_off;
    uint32_t actual_crc = (hdr.version == 2U)
                              ? crc32c_compute(payload, hdr.payload_len)
                              : crc32_ieee(payload, hdr.payload_len);
    if (actual_crc != hdr.payload_crc32 || actual_crc != e_snap.payload_crc32) {
      free(aligned_buf);
      return MF_KV_ERR_CORRUPT;
    }
    memcpy(out_buf, payload, hdr.payload_len);
  }

  free(aligned_buf);
  atomic_fetch_add_explicit(&store->hit_count, 1ULL, memory_order_relaxed);
  atomic_fetch_add_explicit(&store->bytes_read_total, (uint64_t)e_snap.aligned_len,
                            memory_order_relaxed);
  return MF_KV_OK;
}

static int read_fd_all(int fd, uint8_t* dst, size_t len) {
  size_t off = 0U;
  while (off < len) {
    ssize_t n = read(fd, dst + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (n == 0) return -1;
    off += (size_t)n;
  }
  return 0;
}

static int write_fd_all(int fd, const uint8_t* src, size_t len) {
  size_t off = 0U;
  while (off < len) {
    ssize_t n = write(fd, src + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (n == 0) return -1;
    off += (size_t)n;
  }
  return 0;
}

int mf_kvstore_put_from_fd(mf_kvstore_t* store, const mf_kv_key_v1* key,
                           int src_fd) {
  if (store == NULL || key == NULL || src_fd < 0) {
    return MF_KV_ERR_INVALID_ARG;
  }
  struct stat st;
  if (fstat(src_fd, &st) != 0 || st.st_size < 0 ||
      (uint64_t)st.st_size >
          (uint64_t)(UINT32_MAX - MF_KVSTORE_HDR_STRIDE - MF_KVSTORE_ALIGN)) {
    return MF_KV_ERR_INVALID_ARG;
  }
  uint32_t len = (uint32_t)st.st_size;
  const uint8_t no_header = store->ephemeral_no_crc;
  const uint64_t hdr_stride = no_header ? 0ULL : (uint64_t)MF_KVSTORE_HDR_STRIDE;
  uint64_t payload_aligned = align_up_u64((uint64_t)len, MF_KVSTORE_ALIGN);
  uint64_t aligned_len = hdr_stride + payload_aligned;
  if (aligned_len > UINT32_MAX) return MF_KV_ERR_INVALID_ARG;

  void* map_ptr = NULL;
  void* fallback_buf = NULL;
  const uint8_t* src_bytes = NULL;
  if (len > 0U) {
    map_ptr = mmap(NULL, (size_t)len, PROT_READ, MAP_SHARED, src_fd, 0);
    if (map_ptr != MAP_FAILED) {
#if defined(MADV_SEQUENTIAL)
      (void)madvise(map_ptr, (size_t)len, MADV_SEQUENTIAL);
#endif
      src_bytes = (const uint8_t*)map_ptr;
    } else {
      map_ptr = NULL;
      if (posix_memalign(&fallback_buf, MF_KVSTORE_ALIGN,
                         (size_t)payload_aligned) != 0 ||
          fallback_buf == NULL) {
        return MF_KV_ERR_NOMEM;
      }
      if (payload_aligned > len) {
        memset((uint8_t*)fallback_buf + len, 0, (size_t)(payload_aligned - len));
      }
      if (lseek(src_fd, 0, SEEK_SET) < 0 ||
          read_fd_all(src_fd, (uint8_t*)fallback_buf, len) != 0) {
        free(fallback_buf);
        return MF_KV_ERR_IO;
      }
      src_bytes = (const uint8_t*)fallback_buf;
    }
  }

  const uint64_t today = current_day_epoch();
  const uint64_t now_ns = no_header ? 0ULL : now_monotonic_ns();
  uint32_t wlane = kv_acquire_write_lane(store);
  pthread_mutex_lock(&store->mu);
  if (today != store->day_epoch) {
    store->day_epoch = today;
    store->bytes_written_today = 0;
    if (store->tbw_budget_tripped &&
        store->config.health_state != MF_NVME_HEALTH_READ_ONLY_ONLY) {
      store->tbw_budget_tripped = 0;
      store->read_only_active = 0;
    }
  }
  if (aligned_len > store->segment_cap_bytes ||
      aligned_len > store->disk_quota_bytes) {
    pthread_mutex_unlock(&store->mu);
    kv_release_write_lane(store, wlane);
    if (map_ptr != NULL) munmap(map_ptr, (size_t)len);
    free(fallback_buf);
    return MF_KV_ERR_QUOTA;
  }

  uint64_t write_off = 0ULL;
  int reused_free_extent = 0;
  for (;;) {
    if (store->read_only_active) {
      int rc = store->tbw_budget_tripped ? MF_KV_ERR_QUOTA : MF_KV_ERR_READ_ONLY;
      pthread_mutex_unlock(&store->mu);
      kv_release_write_lane(store, wlane);
      if (map_ptr != NULL) munmap(map_ptr, (size_t)len);
      free(fallback_buf);
      return rc;
    }
    if (store->daily_write_budget_bytes > 0 &&
        store->bytes_written_today + store->inflight_write_bytes + aligned_len >
            store->daily_write_budget_bytes) {
      store->tbw_budget_tripped = 1;
      store->read_only_active = 1;
      pthread_mutex_unlock(&store->mu);
      kv_release_write_lane(store, wlane);
      if (map_ptr != NULL) munmap(map_ptr, (size_t)len);
      free(fallback_buf);
      return MF_KV_ERR_QUOTA;
    }
    if (kv_write_conflicts_key_locked(store, key)) {
      store->write_waiters++;
      pthread_cond_wait(&store->write_drain_cv, &store->mu);
      store->write_waiters--;
      continue;
    }
    reused_free_extent = 0;
    if (kv_find_free_extent_locked(store, aligned_len, &write_off)) {
      reused_free_extent = 1;
    } else {
      uint64_t head = store->write_head;
      if (head + aligned_len > store->segment_cap_bytes) {
        head = 0ULL;
      }
      write_off = head;
    }
    if (kv_write_overlaps_locked(store, write_off, aligned_len) ||
        (store->inflight_new_live_bytes + aligned_len > store->disk_quota_bytes &&
         kv_any_write_active_locked(store))) {
      store->write_waiters++;
      pthread_cond_wait(&store->write_drain_cv, &store->mu);
      store->write_waiters--;
      continue;
    }
    if (find_entry_locked(store, key) < 0 && find_free_slot_locked(store) < 0 &&
        find_lru_entry_locked(store) < 0 && kv_any_write_active_locked(store)) {
      store->write_waiters++;
      pthread_cond_wait(&store->write_drain_cv, &store->mu);
      store->write_waiters--;
      continue;
    }
    kv_seqlock_write_begin(store);
    if (kv_read_overlaps_locked(store, write_off, aligned_len)) {
      kv_seqlock_write_end(store);
      kv_wait_read_drain_locked(store, write_off, aligned_len);
      continue;
    }
    break;
  }

  int existing = find_entry_locked(store, key);
  if (existing >= 0) evict_entry_locked(store, (uint32_t)existing);
  if (!reused_free_extent && write_off < store->max_extent_end) {
    evict_overlapping_locked(store, write_off, aligned_len);
  }
  while (store->live_bytes + store->inflight_new_live_bytes + aligned_len >
         store->disk_quota_bytes) {
    int lru = find_lru_entry_locked(store);
    if (lru < 0) break;
    evict_entry_locked(store, (uint32_t)lru);
  }
  int slot = find_free_slot_locked(store);
  if (slot < 0) {
    int lru = find_lru_entry_locked(store);
    if (lru < 0) {
      kv_seqlock_write_end(store);
      pthread_mutex_unlock(&store->mu);
      kv_release_write_lane(store, wlane);
      if (map_ptr != NULL) munmap(map_ptr, (size_t)len);
      free(fallback_buf);
      return MF_KV_ERR_NOMEM;
    }
    evict_entry_locked(store, (uint32_t)lru);
    slot = lru;
  }
  if (reused_free_extent) {
    kv_free_extents_invalidate_range_locked(store, write_off, aligned_len);
    if (write_off <= store->write_head &&
        store->write_head < write_off + aligned_len) {
      store->write_head = write_off + aligned_len;
      if (store->write_head >= store->segment_cap_bytes) store->write_head = 0ULL;
    }
  } else {
    store->write_head = write_off + aligned_len;
    if (store->write_head >= store->segment_cap_bytes) store->write_head = 0ULL;
  }
  kv_begin_write_dma_locked(store, wlane, key, write_off, aligned_len, aligned_len,
                            slot);
  kv_seqlock_write_end(store);
  pthread_mutex_unlock(&store->mu);

  if (aligned_len > 0ULL) {
    kv_maybe_preallocate_seg(store, wlane, write_off + aligned_len);
  }
  mf_blockio_t* wbio = store->write_bio[wlane];
  void* whdr_blk = store->write_hdr_blk[wlane];
  void* wtail_blk = store->write_tail_blk[wlane];
  int io_rc = 0;
  uint32_t crc_acc = 0xFFFFFFFFU;
  uint32_t payload_crc = 0U;
  if (len > 0U) {
    if (fallback_buf != NULL) {
      io_rc = bio_write_parallel_crc32c(wbio,
                                        write_off + hdr_stride,
                                        fallback_buf, payload_aligned, NULL);
      if (!no_header) {
        payload_crc = crc32c_compute(src_bytes, len);
      }
    } else {
      uint64_t full_blocks = align_down_u64((uint64_t)len, MF_KVSTORE_ALIGN);
      uint32_t tail_bytes = (uint32_t)((uint64_t)len - full_blocks);
      if (full_blocks > 0U) {
        io_rc = bio_write_parallel_crc32c(wbio,
                                          write_off + hdr_stride,
                                          map_ptr, full_blocks,
                                          no_header ? NULL : &crc_acc);
      }
      if (io_rc == 0 && tail_bytes > 0U) {
        const uint8_t* tail_ptr = (const uint8_t*)map_ptr + full_blocks;
        memset(wtail_blk, 0, MF_KVSTORE_ALIGN);
        memcpy(wtail_blk, tail_ptr, tail_bytes);
        if (!no_header) {
          crc_acc = crc32c_update(crc_acc, tail_ptr, (size_t)tail_bytes);
        }
        io_rc = mf_blockio_rw_sync(
            wbio, MF_KV_IO_WRITE,
            write_off + hdr_stride + full_blocks, wtail_blk,
            MF_KVSTORE_ALIGN, MF_KVSTORE_IO_TIMEOUT_NS);
      }
      if (!no_header) {
        payload_crc = ~crc_acc;
      }
    }
  }
  if (io_rc == 0 && !no_header) {
    mf_kv_record_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = MF_KVSTORE_REC_MAGIC;
    hdr.version = 2U;
    hdr.payload_len = len;
    hdr.payload_crc32 = payload_crc;
    hdr.key = *key;
    hdr.created_ns = now_ns;
    memset(whdr_blk, 0, MF_KVSTORE_HDR_STRIDE);
    memcpy(whdr_blk, &hdr, sizeof(hdr));
    io_rc = mf_blockio_rw_sync(wbio, MF_KV_IO_WRITE, write_off,
                               whdr_blk, MF_KVSTORE_HDR_STRIDE,
                               MF_KVSTORE_IO_TIMEOUT_NS);
  }
  if (map_ptr != NULL) munmap(map_ptr, (size_t)len);
  free(fallback_buf);

  const uint64_t lru_val = (io_rc == 0) ? next_lru_seq(store) : 0ULL;
  pthread_mutex_lock(&store->mu);
  kv_seqlock_write_begin_nofence(store);
  if (io_rc != 0) {
    atomic_thread_fence(memory_order_seq_cst);
    const int wake = kv_end_write_dma_locked(store, wlane);
    kv_seqlock_write_end(store);
    pthread_mutex_unlock(&store->mu);
    if (wake) {
      pthread_cond_broadcast(&store->write_drain_cv);
    }
    kv_release_write_lane(store, wlane);
    return MF_KV_ERR_IO;
  }

  mf_kv_index_entry_t* e = &store->entries[slot];
  kv_entry_publish_relaxed(e, key, write_off, lru_val, len, (uint32_t)aligned_len,
                           payload_crc, no_header, 0U, 0U, 0U);
  if ((uint32_t)slot + 1U > store->high_water_idx) {
    store->high_water_idx = (uint32_t)slot + 1U;
  }

  store->entry_count++;
  atomic_store_explicit(&store->entry_count_atomic, store->entry_count, memory_order_release);
  kv_hash_insert_locked(store, (uint32_t)slot);
  store->live_bytes += aligned_len;
  store->bytes_written_today += aligned_len;
  store->stat_bytes_written_total += aligned_len;
  if (store->live_bytes > store->stat_peak_live_bytes) {
    store->stat_peak_live_bytes = store->live_bytes;
  }

  const int wake = kv_end_write_dma_locked(store, wlane);
  kv_seqlock_write_end(store);
  pthread_mutex_unlock(&store->mu);
  if (wake) {
    pthread_cond_broadcast(&store->write_drain_cv);
  }
  kv_release_write_lane(store, wlane);
  atomic_fetch_add_explicit(&store->put_count, 1ULL, memory_order_relaxed);
  return MF_KV_OK;
}

int mf_kvstore_put_from_file(mf_kvstore_t* store, const mf_kv_key_v1* key,
                             const char* src_file_path) {
  if (store == NULL || key == NULL || src_file_path == NULL) {
    return MF_KV_ERR_INVALID_ARG;
  }
  int fd = open(src_file_path, O_RDONLY);
  if (fd < 0) return MF_KV_ERR_IO;
  int rc = mf_kvstore_put_from_fd(store, key, fd);
  close(fd);
  return rc;
}

int mf_kvstore_get_to_mapped_fd(mf_kvstore_t* store, const mf_kv_key_v1* key,
                                int dst_fd, void** io_map_ptr,
                                size_t* io_map_cap, uint32_t* out_payload_len) {
  if (store == NULL || key == NULL || dst_fd < 0) {
    return MF_KV_ERR_INVALID_ARG;
  }

  const uint64_t lru_val = next_lru_seq(store);
  uint32_t rlane = kv_acquire_read_lane(store);
  mf_blockio_t* rbio = store->read_bio[rlane];
  void* hdr_blk = store->read_hdr_blk[rlane];
  mf_kv_index_entry_t e_snap;
  const int acq_rc = kv_read_acquire_entry(store, rlane, key, lru_val, 0, 0U, 0, &e_snap);
  if (acq_rc != MF_KV_OK) {
    kv_release_read_lane(store, rlane);
    if (acq_rc == MF_KV_ERR_NOT_FOUND) {
      atomic_fetch_add_explicit(&store->miss_count, 1ULL, memory_order_relaxed);
    }
    return acq_rc;
  }
  uint64_t offset = e_snap.offset;
  uint32_t aligned_len = e_snap.aligned_len;
  uint32_t expected_len = e_snap.payload_len;
  uint32_t expected_crc = e_snap.payload_crc32;
  uint8_t no_header = e_snap.no_header;

  uint64_t payload_aligned =
      align_up_u64((uint64_t)expected_len, MF_KVSTORE_ALIGN);

  if (no_header) {
    if (expected_len == 0U) {
      kv_end_read_dma(store, rlane);
      kv_release_read_lane(store, rlane);
      if (ftruncate(dst_fd, 0) != 0) {
        return MF_KV_ERR_IO;
      }
      (void)lseek(dst_fd, 0, SEEK_SET);
      atomic_fetch_add_explicit(&store->hit_count, 1ULL, memory_order_relaxed);
      atomic_fetch_add_explicit(&store->bytes_read_total, (uint64_t)aligned_len,
                                memory_order_relaxed);
      if (out_payload_len != NULL) *out_payload_len = 0U;
      return MF_KV_OK;
    }
    int persist_map = (io_map_ptr != NULL && io_map_cap != NULL);
    void* map_ptr = NULL;
    size_t map_len = 0U;
    struct stat dst_st;
    int have_st = (fstat(dst_fd, &dst_st) == 0);
    if (!have_st || (uint64_t)dst_st.st_size < payload_aligned) {
      if (ftruncate(dst_fd, (off_t)payload_aligned) != 0) {
        kv_end_read_dma(store, rlane);
        kv_release_read_lane(store, rlane);
        return MF_KV_ERR_IO;
      }
    }
    if (persist_map && *io_map_ptr != NULL &&
        *io_map_cap >= (size_t)payload_aligned) {
      map_ptr = *io_map_ptr;
      map_len = *io_map_cap;
    } else {
      if (persist_map && *io_map_ptr != NULL && *io_map_cap > 0U) {
        munmap(*io_map_ptr, *io_map_cap);
        *io_map_ptr = NULL;
        *io_map_cap = 0U;
      }
      map_ptr = mmap(NULL, (size_t)payload_aligned, PROT_READ | PROT_WRITE,
                     MAP_SHARED, dst_fd, 0);
      if (map_ptr != MAP_FAILED) {
#if defined(MADV_HUGEPAGE)
        (void)madvise(map_ptr, (size_t)payload_aligned, MADV_HUGEPAGE);
#endif
        map_len = (size_t)payload_aligned;
        if (persist_map) {
          *io_map_ptr = map_ptr;
          *io_map_cap = map_len;
        }
      } else {
        map_ptr = NULL;
      }
    }
    if (map_ptr != NULL) {
      int io_rc = bio_transfer_ephemeral(rbio, MF_KV_IO_READ, offset, map_ptr,
                                         payload_aligned);
      kv_end_read_dma(store, rlane);
      kv_release_read_lane(store, rlane);
      if (!persist_map) munmap(map_ptr, map_len);
      if (io_rc != 0 || ftruncate(dst_fd, (off_t)expected_len) != 0) {
        return MF_KV_ERR_IO;
      }
      (void)lseek(dst_fd, 0, SEEK_SET);
      atomic_fetch_add_explicit(&store->hit_count, 1ULL, memory_order_relaxed);
      atomic_fetch_add_explicit(&store->bytes_read_total, (uint64_t)aligned_len,
                                memory_order_relaxed);
      if (out_payload_len != NULL) *out_payload_len = expected_len;
      return MF_KV_OK;
    }
    void* aligned_buf = NULL;
    if (posix_memalign(&aligned_buf, MF_KVSTORE_ALIGN, (size_t)payload_aligned) != 0 ||
        aligned_buf == NULL) {
      kv_end_read_dma(store, rlane);
      kv_release_read_lane(store, rlane);
      return MF_KV_ERR_NOMEM;
    }
    int io_rc = bio_transfer_ephemeral(rbio, MF_KV_IO_READ, offset,
                                       aligned_buf, payload_aligned);
    kv_end_read_dma(store, rlane);
    kv_release_read_lane(store, rlane);
    if (io_rc != 0) {
      free(aligned_buf);
      return MF_KV_ERR_IO;
    }
    (void)lseek(dst_fd, 0, SEEK_SET);
    int wrc = write_fd_all(dst_fd, (const uint8_t*)aligned_buf, expected_len);
    free(aligned_buf);
    if (wrc != 0 || ftruncate(dst_fd, (off_t)expected_len) != 0) {
      return MF_KV_ERR_IO;
    }
    (void)lseek(dst_fd, 0, SEEK_SET);
    atomic_fetch_add_explicit(&store->hit_count, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&store->bytes_read_total, (uint64_t)aligned_len,
                              memory_order_relaxed);
    if (out_payload_len != NULL) *out_payload_len = expected_len;
    return MF_KV_OK;
  }

  /* Fast v2 zero-copy mmap path: piggyback the 4 KiB header read as SQE #0 of Wave 0
   * (eliminating 1 synchronous NVMe round-trip), keep fast index lock store->mu unlocked
   * during NVMe DMA so concurrent contains()/stats() never stall, and defer the final
   * stripes' CRC32C until after read_io_mu[rlane] is released so multi-slot restore banks overlap! */
  if (payload_aligned > 0U &&
      (uint64_t)MF_KVSTORE_HDR_STRIDE + payload_aligned <= (uint64_t)aligned_len) {
    int persist_map = (io_map_ptr != NULL && io_map_cap != NULL);
    void* map_ptr = NULL;
    size_t map_len = 0U;
    struct stat dst_st;
    int have_st = (fstat(dst_fd, &dst_st) == 0);
    if (!have_st || (uint64_t)dst_st.st_size < payload_aligned) {
      if (ftruncate(dst_fd, (off_t)payload_aligned) != 0) {
        kv_end_read_dma(store, rlane);
        kv_release_read_lane(store, rlane);
        return MF_KV_ERR_IO;
      }
    }
    if (persist_map && *io_map_ptr != NULL &&
        *io_map_cap >= (size_t)payload_aligned) {
      map_ptr = *io_map_ptr;
      map_len = *io_map_cap;
    } else {
      if (persist_map && *io_map_ptr != NULL && *io_map_cap > 0U) {
        munmap(*io_map_ptr, *io_map_cap);
        *io_map_ptr = NULL;
        *io_map_cap = 0U;
      }
      map_ptr = mmap(NULL, (size_t)payload_aligned, PROT_READ | PROT_WRITE,
                     MAP_SHARED, dst_fd, 0);
      if (map_ptr != MAP_FAILED) {
#if defined(MADV_HUGEPAGE)
        (void)madvise(map_ptr, (size_t)payload_aligned, MADV_HUGEPAGE);
#endif
        map_len = (size_t)payload_aligned;
        if (persist_map) {
          *io_map_ptr = map_ptr;
          *io_map_cap = map_len;
        }
      } else {
        map_ptr = NULL;
      }
    }
    if (map_ptr != NULL) {
      uint32_t crc_acc = 0xFFFFFFFFU;
      uint64_t tail_off = 0ULL;
      size_t tail_len = 0U;
      int io_rc = bio_read_parallel_crc32c_ex(
          rbio, offset, hdr_blk, offset + MF_KVSTORE_HDR_STRIDE, map_ptr,
          payload_aligned, expected_len, 8U, &crc_acc, &tail_off, &tail_len);
      if (io_rc != 0) {
        if (!persist_map) munmap(map_ptr, map_len);
        kv_end_read_dma(store, rlane);
        kv_release_read_lane(store, rlane);
        return MF_KV_ERR_IO;
      }
      mf_kv_record_hdr_t hdr;
      memcpy(&hdr, hdr_blk, sizeof(hdr));
      if (hdr.magic != MF_KVSTORE_REC_MAGIC ||
          (hdr.version != 1U && hdr.version != 2U) ||
          hdr.payload_len != expected_len || !kv_key_equal(&hdr.key, key)) {
        if (!persist_map) munmap(map_ptr, map_len);
        kv_end_read_dma(store, rlane);
        kv_release_read_lane(store, rlane);
        return MF_KV_ERR_CORRUPT;
      }
      if (hdr.version == 2U) {
        kv_end_read_dma(store, rlane);
        kv_release_read_lane(store, rlane);

        if (tail_len > 0U) {
          crc_acc = crc32c_update(crc_acc, (const uint8_t*)map_ptr + tail_off,
                                  tail_len);
        }
        uint32_t streamed_crc = ~crc_acc;
        if (streamed_crc != hdr.payload_crc32 || streamed_crc != expected_crc) {
          if (!persist_map) munmap(map_ptr, map_len);
          return MF_KV_ERR_CORRUPT;
        }
        if (!persist_map) {
          munmap(map_ptr, map_len);
        }
        if (ftruncate(dst_fd, (off_t)hdr.payload_len) != 0) {
          return MF_KV_ERR_IO;
        }
        (void)lseek(dst_fd, 0, SEEK_SET);
        atomic_fetch_add_explicit(&store->hit_count, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&store->bytes_read_total, (uint64_t)aligned_len,
                                  memory_order_relaxed);
        if (out_payload_len != NULL) *out_payload_len = hdr.payload_len;
        return MF_KV_OK;
      }
      if (!persist_map) munmap(map_ptr, map_len);
    }
  }

  int hrc = mf_blockio_rw_sync(rbio, MF_KV_IO_READ, offset, hdr_blk,
                               MF_KVSTORE_HDR_STRIDE, MF_KVSTORE_IO_TIMEOUT_NS);
  if (hrc != 0) {
    kv_end_read_dma(store, rlane);
    kv_release_read_lane(store, rlane);
    return MF_KV_ERR_IO;
  }

  mf_kv_record_hdr_t hdr;
  memcpy(&hdr, hdr_blk, sizeof(hdr));

  if (hdr.magic != MF_KVSTORE_REC_MAGIC ||
      (hdr.version != 1U && hdr.version != 2U) ||
      hdr.payload_len != expected_len || !kv_key_equal(&hdr.key, key)) {
    kv_end_read_dma(store, rlane);
    kv_release_read_lane(store, rlane);
    return MF_KV_ERR_CORRUPT;
  }

  if (hdr.version == 2U && hdr.payload_len == 0U) {
    kv_end_read_dma(store, rlane);
    kv_release_read_lane(store, rlane);
    if (ftruncate(dst_fd, 0) != 0) {
      return MF_KV_ERR_IO;
    }
    (void)lseek(dst_fd, 0, SEEK_SET);
    atomic_fetch_add_explicit(&store->hit_count, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&store->bytes_read_total, (uint64_t)aligned_len,
                              memory_order_relaxed);
    if (out_payload_len != NULL) *out_payload_len = 0U;
    return MF_KV_OK;
  }

  /* Fallback path for v1 records or non-mmapable destination fds. */
  void* aligned_buf = NULL;
  if (posix_memalign(&aligned_buf, MF_KVSTORE_ALIGN, aligned_len) != 0 ||
      aligned_buf == NULL) {
    kv_end_read_dma(store, rlane);
    kv_release_read_lane(store, rlane);
    return MF_KV_ERR_NOMEM;
  }
  int io_rc = bio_transfer_parallel(rbio, MF_KV_IO_READ, offset,
                                    aligned_buf, aligned_len);
  kv_end_read_dma(store, rlane);
  kv_release_read_lane(store, rlane);
  if (io_rc != 0) {
    free(aligned_buf);
    return MF_KV_ERR_IO;
  }

  size_t pay_off = (hdr.version == 2U) ? MF_KVSTORE_HDR_STRIDE
                                       : sizeof(mf_kv_record_hdr_t);
  const uint8_t* payload = (const uint8_t*)aligned_buf + pay_off;
  if (hdr.payload_len > 0U) {
    uint32_t actual_crc = (hdr.version == 2U)
                              ? crc32c_compute(payload, hdr.payload_len)
                              : crc32_ieee(payload, hdr.payload_len);
    if (actual_crc != hdr.payload_crc32 || actual_crc != expected_crc) {
      free(aligned_buf);
      return MF_KV_ERR_CORRUPT;
    }
  }
  (void)lseek(dst_fd, 0, SEEK_SET);
  int wrc = (hdr.payload_len > 0U) ? write_fd_all(dst_fd, payload, hdr.payload_len)
                                   : 0;
  free(aligned_buf);
  if (wrc != 0 || ftruncate(dst_fd, (off_t)hdr.payload_len) != 0) {
    return MF_KV_ERR_IO;
  }
  (void)lseek(dst_fd, 0, SEEK_SET);
  atomic_fetch_add_explicit(&store->hit_count, 1ULL, memory_order_relaxed);
  atomic_fetch_add_explicit(&store->bytes_read_total, (uint64_t)aligned_len,
                            memory_order_relaxed);
  if (out_payload_len != NULL) *out_payload_len = hdr.payload_len;
  return MF_KV_OK;
}

int mf_kvstore_get_to_fd(mf_kvstore_t* store, const mf_kv_key_v1* key,
                         int dst_fd, uint32_t* out_payload_len) {
  return mf_kvstore_get_to_mapped_fd(store, key, dst_fd, NULL, NULL,
                                     out_payload_len);
}

int mf_kvstore_put_aligned_ex(mf_kvstore_t* store, const mf_kv_key_v1* key,
                              const void* aligned_buf, uint32_t len,
                              mf_kvstore_reserved_fn on_reserved,
                              void* on_reserved_ctx) {
  const void* aligned_data = aligned_buf;
  if (store == NULL || key == NULL || (aligned_data == NULL && len > 0U)) {
    return MF_KV_ERR_INVALID_ARG;
  }
  if ((uint64_t)len >
      (uint64_t)(UINT32_MAX - MF_KVSTORE_HDR_STRIDE - MF_KVSTORE_ALIGN)) {
    return MF_KV_ERR_INVALID_ARG;
  }
  if (len > 0U &&
      (((uintptr_t)aligned_data & (uintptr_t)(MF_KVSTORE_ALIGN - 1U)) != 0U)) {
    return mf_kvstore_put(store, key, aligned_data, len);
  }

  const uint8_t no_header = store->ephemeral_no_crc;
  const uint64_t hdr_stride = no_header ? 0ULL : (uint64_t)MF_KVSTORE_HDR_STRIDE;
  uint64_t payload_aligned = align_up_u64((uint64_t)len, MF_KVSTORE_ALIGN);
  uint64_t aligned_len = hdr_stride + payload_aligned;
  if (aligned_len > UINT32_MAX) {
    return MF_KV_ERR_INVALID_ARG;
  }

  const uint64_t today = current_day_epoch();
  const uint64_t now_ns = no_header ? 0ULL : now_monotonic_ns();
  uint32_t wlane = kv_acquire_write_lane(store);
  pthread_mutex_lock(&store->mu);

  if (today != store->day_epoch) {
    store->day_epoch = today;
    store->bytes_written_today = 0;
    if (store->tbw_budget_tripped &&
        store->config.health_state != MF_NVME_HEALTH_READ_ONLY_ONLY) {
      store->tbw_budget_tripped = 0;
      store->read_only_active = 0;
    }
  }
  if (aligned_len > store->segment_cap_bytes ||
      aligned_len > store->disk_quota_bytes) {
    pthread_mutex_unlock(&store->mu);
    kv_release_write_lane(store, wlane);
    return MF_KV_ERR_QUOTA;
  }

  int existing = -1;
  int reuse_mode = 0; /* 0=alloc, 1=exact in-place, 2=ephemeral shrink-in-place, 3=ephemeral grow-in-place */
  int grow_kind = 0;
  int reused_free_extent = 0;
  uint64_t write_off = 0ULL;
  uint64_t old_len_snap = 0ULL;
  uint64_t guard_len = aligned_len;
  uint64_t grow_need = 0ULL;
  int slot = -1;

  for (;;) {
    if (store->read_only_active) {
      int rc = store->tbw_budget_tripped ? MF_KV_ERR_QUOTA : MF_KV_ERR_READ_ONLY;
      pthread_mutex_unlock(&store->mu);
      kv_release_write_lane(store, wlane);
      return rc;
    }
    if (store->daily_write_budget_bytes > 0 &&
        store->bytes_written_today + store->inflight_write_bytes + aligned_len >
            store->daily_write_budget_bytes) {
      store->tbw_budget_tripped = 1;
      store->read_only_active = 1;
      pthread_mutex_unlock(&store->mu);
      kv_release_write_lane(store, wlane);
      return MF_KV_ERR_QUOTA;
    }
    if (kv_write_conflicts_key_locked(store, key)) {
      store->write_waiters++;
      pthread_cond_wait(&store->write_drain_cv, &store->mu);
      store->write_waiters--;
      continue;
    }
    existing = find_entry_locked(store, key);
    reuse_mode = 0;
    grow_kind = 0;
    reused_free_extent = 0;
    old_len_snap = 0ULL;
    guard_len = aligned_len;
    grow_need = 0ULL;
    int ring_placed = 0;
    if (store->ephemeral_no_crc && store->ephemeral_ring_mode &&
        store->ephemeral_reuse_floor_bytes >= (256ULL * 1024ULL * 1024ULL)) {
      const uint64_t ex_len =
          (existing >= 0) ? (uint64_t)store->entries[existing].aligned_len : 0ULL;
      const uint64_t net_live =
          (store->live_bytes >= ex_len) ? (store->live_bytes - ex_len) : 0ULL;
      if (net_live + store->inflight_new_live_bytes + aligned_len <=
              store->disk_quota_bytes &&
          (existing >= 0 || find_free_slot_locked(store) >= 0) &&
          kv_alloc_ephemeral_ring_locked(store, aligned_len, &write_off,
                                         &reused_free_extent)) {
        ring_placed = 1;
      }
    }
    /* In-place overwrite reuse for identical-size re-spills (and shrink/grow-in-place
     * for ephemeral compressed AdamW re-spills when ring mode is off or full): preserves
     * LBA locality and never evicts cold live tensors on wraparound! */
    if (!ring_placed && existing >= 0 &&
        store->entries[existing].aligned_len == (uint32_t)aligned_len &&
        store->entries[existing].offset + aligned_len <= store->segment_cap_bytes) {
      reuse_mode = 1;
      write_off = store->entries[existing].offset;
      old_len_snap = aligned_len;
    } else if (!ring_placed && existing >= 0 && store->ephemeral_no_crc &&
               aligned_len < (uint64_t)store->entries[existing].aligned_len &&
               store->entries[existing].offset +
                       (uint64_t)store->entries[existing].aligned_len <=
                   store->segment_cap_bytes) {
      reuse_mode = 2;
      write_off = store->entries[existing].offset;
      old_len_snap = (uint64_t)store->entries[existing].aligned_len;
      guard_len = old_len_snap;
    } else if (!ring_placed && existing >= 0 && store->ephemeral_no_crc &&
               aligned_len > (uint64_t)store->entries[existing].aligned_len &&
               store->entries[existing].offset + aligned_len <=
                   store->segment_cap_bytes) {
      const uint64_t ex_off = store->entries[existing].offset;
      const uint64_t ex_len = (uint64_t)store->entries[existing].aligned_len;
      const uint64_t need = aligned_len - ex_len;
      const int gk = kv_can_grow_right_locked(store, ex_off + ex_len, need);
      if (gk != 0) {
        reuse_mode = 3;
        grow_kind = gk;
        write_off = ex_off;
        old_len_snap = ex_len;
        grow_need = need;
      }
    }
    if (!ring_placed && reuse_mode == 0) {
      if (kv_find_free_extent_locked(store, aligned_len, &write_off)) {
        reused_free_extent = 1;
      } else {
        uint64_t head = store->write_head;
        if (head + aligned_len > store->segment_cap_bytes) {
          head = 0ULL;
        }
        write_off = head;
      }
    }
    const uint64_t quota_need =
        (reuse_mode == 1 || reuse_mode == 2)
            ? 0ULL
            : ((reuse_mode == 3) ? grow_need : aligned_len);
    if (kv_write_overlaps_locked(store, write_off, guard_len) ||
        (quota_need > 0ULL &&
         store->inflight_new_live_bytes + quota_need > store->disk_quota_bytes &&
         kv_any_write_active_locked(store))) {
      store->write_waiters++;
      pthread_cond_wait(&store->write_drain_cv, &store->mu);
      store->write_waiters--;
      continue;
    }
    if (reuse_mode == 0 && existing < 0 && find_free_slot_locked(store) < 0 &&
        find_lru_entry_locked(store) < 0 && kv_any_write_active_locked(store)) {
      store->write_waiters++;
      pthread_cond_wait(&store->write_drain_cv, &store->mu);
      store->write_waiters--;
      continue;
    }
    kv_seqlock_write_begin(store);
    if (kv_read_overlaps_locked(store, write_off, guard_len)) {
      kv_seqlock_write_end(store);
      kv_wait_read_drain_locked(store, write_off, guard_len);
      continue;
    }
    break;
  }

  uint64_t new_live_bytes = 0ULL;
  uint64_t old_freed_off = 0ULL;
  uint32_t old_freed_len = 0U;
  const uint64_t prev_peak_extent_end = store->stat_peak_max_extent_end_bytes;
  if (reuse_mode != 0) {
    if (reuse_mode == 1) {
      store->stat_put_reuse_exact++;
    } else if (reuse_mode == 2) {
      store->stat_put_reuse_shrink++;
    } else if (reuse_mode == 3) {
      store->stat_put_reuse_grow++;
    }
    slot = existing;
    if (reuse_mode == 3) {
      const uint64_t old_end = write_off + old_len_snap;
      kv_free_extents_invalidate_range_locked(store, old_end, grow_need);
      if (grow_kind == 2) {
        if (write_off <= store->write_head &&
            store->write_head < write_off + aligned_len) {
          store->write_head = write_off + aligned_len;
          if (store->write_head >= store->segment_cap_bytes) {
            store->write_head = 0ULL;
          }
        }
      } else {
        store->write_head = write_off + aligned_len;
        if (store->write_head >= store->segment_cap_bytes) {
          store->write_head = 0ULL;
        }
      }
      new_live_bytes = grow_need;
    }
  } else {
    if (existing >= 0) {
      old_freed_off = store->entries[existing].offset;
      old_freed_len = store->entries[existing].aligned_len;
      evict_entry_locked_ex(store, (uint32_t)existing,
                            (store->ephemeral_no_crc && store->ephemeral_ring_mode) ? 0 : 1);
    }
    if (!reused_free_extent && write_off < store->max_extent_end) {
      evict_overlapping_locked(store, write_off, aligned_len);
    }
    while (store->live_bytes + store->inflight_new_live_bytes + aligned_len >
           store->disk_quota_bytes) {
      int lru = find_lru_entry_locked(store);
      if (lru < 0) break;
      evict_entry_locked(store, (uint32_t)lru);
    }
    slot = find_free_slot_locked(store);
    if (slot < 0) {
      int lru = find_lru_entry_locked(store);
      if (lru < 0) {
        kv_seqlock_write_end(store);
        pthread_mutex_unlock(&store->mu);
        kv_release_write_lane(store, wlane);
        return MF_KV_ERR_NOMEM;
      }
      evict_entry_locked(store, (uint32_t)lru);
      slot = lru;
    }
    if (reused_free_extent) {
      store->stat_put_reuse_free_extent++;
      const uint32_t fe_before = store->free_extent_count;
      kv_free_extents_invalidate_range_locked(store, write_off, aligned_len);
      if (store->free_extent_count > fe_before) {
        store->stat_free_extent_splits++;
      }
      if (write_off <= store->write_head &&
          store->write_head < write_off + aligned_len) {
        store->write_head = write_off + aligned_len;
        if (store->write_head >= store->segment_cap_bytes) {
          store->write_head = 0ULL;
        }
      }
    } else {
      store->stat_put_append_new++;
      store->write_head = write_off + aligned_len;
      if (store->write_head >= store->segment_cap_bytes) {
        store->write_head = 0ULL;
      }
    }
    new_live_bytes = aligned_len;
  }
  if (store->write_head > store->stat_peak_write_head_bytes) {
    store->stat_peak_write_head_bytes = store->write_head;
  }
  if (store->ephemeral_no_crc) {
    store->ring_cursor = write_off + aligned_len;
    if (store->ring_cursor >= store->segment_cap_bytes) {
      store->ring_cursor = 0ULL;
    }
  }
  if (store->last_write_end == 0ULL || write_off == 0ULL ||
      (write_off >= store->last_write_end &&
       write_off - store->last_write_end <= (64ULL * 1024ULL * 1024ULL))) {
    store->stat_seq_writes++;
  } else {
    store->stat_rand_jumps++;
  }
  store->last_write_end = write_off + aligned_len;
  if (reuse_mode != 0 || reused_free_extent ||
      (write_off + aligned_len <= prev_peak_extent_end)) {
    store->stat_lba_recycled_bytes += aligned_len;
  } else if (write_off < prev_peak_extent_end) {
    store->stat_lba_recycled_bytes += (prev_peak_extent_end - write_off);
  }
  kv_begin_write_dma_locked(store, wlane, key, write_off, guard_len,
                            new_live_bytes, slot);
  if (reuse_mode == 3) {
    while (store->live_bytes + store->inflight_new_live_bytes >
           store->disk_quota_bytes) {
      int lru = find_lru_entry_locked(store);
      if (lru < 0) break;
      evict_entry_locked(store, (uint32_t)lru);
    }
  }
  /* Reclaim overwritten different-size ephemeral extent into free_extents AFTER
   * write_active guards the new [write_off, write_off + guard_len) extent! */
  if (reuse_mode == 0 && store->ephemeral_no_crc && old_freed_len > 0U) {
    kv_free_extents_push_locked(store, old_freed_off, old_freed_len);
    kv_free_extents_invalidate_range_locked(store, write_off, guard_len);
  }
  kv_seqlock_write_end(store);
  pthread_mutex_unlock(&store->mu);
  if (no_header && on_reserved != NULL) {
    on_reserved(on_reserved_ctx);
  }

  if (aligned_len > 0ULL) {
    kv_maybe_preallocate_seg(store, wlane, write_off + aligned_len);
  }
  mf_blockio_t* wbio = store->write_bio[wlane];
  void* whdr_blk = store->write_hdr_blk[wlane];
  void* wtail_blk = store->write_tail_blk[wlane];
  int io_rc = 0;
  uint32_t payload_crc = 0U;
  if (no_header) {
    /* Ephemeral fast-spill mode: zero 4 KiB header write, zero CPU CRC32C, exact
     * 4 KiB-aligned payload offsets (e.g. 0, 16 MiB, 32 MiB, ...), 4 MiB write stripes,
     * single-syscall mf_blockio_exec_sync batch! */
    if (len > 0U) {
      const uint64_t full_blocks = align_down_u64((uint64_t)len, MF_KVSTORE_ALIGN);
      const uint32_t tail_bytes = (uint32_t)((uint64_t)len - full_blocks);
      const uint32_t n_full =
          (full_blocks > 0ULL)
              ? (uint32_t)((full_blocks + MF_KVSTORE_EPHEMERAL_WRITE_STRIPE_BYTES - 1ULL) /
                           MF_KVSTORE_EPHEMERAL_WRITE_STRIPE_BYTES)
              : 0U;
      const uint32_t n_tail = (tail_bytes > 0U) ? 1U : 0U;
      const uint32_t n_pay_sqes = n_full + n_tail;

      mf_kv_chunk_req_v1 stack_reqs[MF_KVSTORE_WAVE_MAX_SQES + 1U];
      mf_kv_status_v1 stack_statuses[MF_KVSTORE_WAVE_MAX_SQES + 1U];
      mf_kv_chunk_req_v1* reqs = stack_reqs;
      mf_kv_status_v1* statuses = stack_statuses;
      int heap_alloc = 0;
      if (n_pay_sqes > MF_KVSTORE_WAVE_MAX_SQES + 1U) {
        reqs = (mf_kv_chunk_req_v1*)malloc((size_t)n_pay_sqes * sizeof(*reqs));
        statuses = (mf_kv_status_v1*)malloc((size_t)n_pay_sqes * sizeof(*statuses));
        if (reqs == NULL || statuses == NULL) {
          free(reqs);
          free(statuses);
          pthread_mutex_lock(&store->mu);
          kv_seqlock_write_begin(store);
          const int wake = kv_end_write_dma_locked(store, wlane);
          kv_seqlock_write_end(store);
          pthread_mutex_unlock(&store->mu);
          if (wake) {
            pthread_cond_broadcast(&store->write_drain_cv);
          }
          kv_release_write_lane(store, wlane);
          return MF_KV_ERR_NOMEM;
        }
        heap_alloc = 1;
      }

      uint8_t* pay_base = (uint8_t*)(uintptr_t)aligned_data;
      uint64_t off = 0ULL;
      for (uint32_t i = 0U; i < n_full; ++i) {
        const uint64_t rem = full_blocks - off;
        const uint32_t chunk = (rem > MF_KVSTORE_EPHEMERAL_WRITE_STRIPE_BYTES)
                                   ? MF_KVSTORE_EPHEMERAL_WRITE_STRIPE_BYTES
                                   : (uint32_t)rem;
        reqs[i].file_offset = write_off + off;
        reqs[i].buffer = pay_base + off;
        reqs[i].byte_len = chunk;
        reqs[i].flags = 0U;
        reqs[i].user_tag = i;
        off += chunk;
      }
      if (tail_bytes > 0U) {
        memcpy(wtail_blk, pay_base + full_blocks, tail_bytes);
        memset((uint8_t*)wtail_blk + tail_bytes, 0,
               MF_KVSTORE_ALIGN - tail_bytes);
        reqs[n_full].file_offset = write_off + full_blocks;
        reqs[n_full].buffer = wtail_blk;
        reqs[n_full].byte_len = MF_KVSTORE_ALIGN;
        reqs[n_full].flags = 0U;
        reqs[n_full].user_tag = n_full;
      }

      uint32_t pay_count = n_pay_sqes;
      mf_kv_batch_v1 pay_batch;
      pay_batch.items = reqs;
      pay_batch.count_ptr = &pay_count;
      pay_batch.capacity = n_pay_sqes;
      pay_batch.op = (uint32_t)MF_KV_IO_WRITE;
      pay_batch.results = statuses;
      pay_batch.deadline_ns = 0ULL;

      if (mf_blockio_exec_sync(wbio, &pay_batch) != 0) {
        io_rc = -1;
      } else {
        for (uint32_t i = 0U; i < n_pay_sqes; ++i) {
          if (statuses[i].code != MF_KV_IO_SUCCESS ||
              statuses[i].bytes_transferred != reqs[i].byte_len) {
            io_rc = -1;
            break;
          }
        }
      }
      if (heap_alloc) {
        free(reqs);
        free(statuses);
      }
    }
  } else if (len == 0U) {
    mf_kv_record_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = MF_KVSTORE_REC_MAGIC;
    hdr.version = 2U;
    hdr.payload_len = 0U;
    hdr.payload_crc32 = 0U;
    hdr.key = *key;
    hdr.created_ns = now_ns;
    memset(whdr_blk, 0, MF_KVSTORE_HDR_STRIDE);
    memcpy(whdr_blk, &hdr, sizeof(hdr));
    io_rc = mf_blockio_rw_sync(wbio, MF_KV_IO_WRITE, write_off,
                               whdr_blk, MF_KVSTORE_HDR_STRIDE,
                               MF_KVSTORE_IO_TIMEOUT_NS);
  } else if (len <= 262144U) {
    /* Small aligned write (<= 256 KiB): compute CRC32C up front (~5 us) and submit
     * header + payload (+ optional 4 KiB tail) in ONE single io_uring batch! */
    const uint64_t full_blocks = align_down_u64((uint64_t)len, MF_KVSTORE_ALIGN);
    const uint32_t tail_bytes = (uint32_t)((uint64_t)len - full_blocks);
    uint8_t* pay_base = (uint8_t*)(uintptr_t)aligned_data;
    payload_crc = crc32c_compute(aligned_data, (size_t)len);

    mf_kv_record_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = MF_KVSTORE_REC_MAGIC;
    hdr.version = 2U;
    hdr.payload_len = len;
    hdr.payload_crc32 = payload_crc;
    hdr.key = *key;
    hdr.created_ns = now_ns;
    memset(whdr_blk, 0, MF_KVSTORE_HDR_STRIDE);
    memcpy(whdr_blk, &hdr, sizeof(hdr));

    mf_kv_chunk_req_v1 sreqs[3];
    mf_kv_status_v1 sstat[3];
    uint32_t sn = 0U;
    sreqs[sn].file_offset = write_off;
    sreqs[sn].buffer = whdr_blk;
    sreqs[sn].byte_len = MF_KVSTORE_HDR_STRIDE;
    sreqs[sn].flags = 0U;
    sreqs[sn].user_tag = sn;
    sn++;
    if (full_blocks > 0ULL) {
      sreqs[sn].file_offset = write_off + MF_KVSTORE_HDR_STRIDE;
      sreqs[sn].buffer = pay_base;
      sreqs[sn].byte_len = (uint32_t)full_blocks;
      sreqs[sn].flags = 0U;
      sreqs[sn].user_tag = sn;
      sn++;
    }
    if (tail_bytes > 0U) {
      memcpy(wtail_blk, pay_base + full_blocks, tail_bytes);
      memset((uint8_t*)wtail_blk + tail_bytes, 0, MF_KVSTORE_ALIGN - tail_bytes);
      sreqs[sn].file_offset = write_off + MF_KVSTORE_HDR_STRIDE + full_blocks;
      sreqs[sn].buffer = wtail_blk;
      sreqs[sn].byte_len = MF_KVSTORE_ALIGN;
      sreqs[sn].flags = 0U;
      sreqs[sn].user_tag = sn;
      sn++;
    }
    memset(sstat, 0, (size_t)sn * sizeof(sstat[0]));
    mf_kv_batch_v1 sbatch;
    sbatch.items = sreqs;
    sbatch.count_ptr = &sn;
    sbatch.capacity = sn;
    sbatch.op = (uint32_t)MF_KV_IO_WRITE;
    sbatch.results = sstat;
    sbatch.deadline_ns = 0ULL;
    if (mf_blockio_submit(wbio, &sbatch) != 0 || mf_blockio_finish(wbio, &sbatch) != 0) {
      io_rc = -1;
    } else {
      for (uint32_t i = 0U; i < sn; ++i) {
        if (sstat[i].code != MF_KV_IO_SUCCESS ||
            sstat[i].bytes_transferred != sreqs[i].byte_len) {
          io_rc = -1;
          break;
        }
      }
    }
  } else {
    const uint64_t full_blocks = align_down_u64((uint64_t)len, MF_KVSTORE_ALIGN);
    const uint32_t tail_bytes = (uint32_t)((uint64_t)len - full_blocks);
    const uint32_t n_full =
        (full_blocks > 0ULL)
            ? (uint32_t)((full_blocks + MF_KVSTORE_STRIPE_BYTES - 1ULL) /
                         MF_KVSTORE_STRIPE_BYTES)
            : 0U;
    const uint32_t n_tail = (tail_bytes > 0U) ? 1U : 0U;
    const uint32_t n_pay_sqes = n_full + n_tail;

    mf_kv_chunk_req_v1 stack_reqs[MF_KVSTORE_WAVE_MAX_SQES + 1U];
    mf_kv_status_v1 stack_statuses[MF_KVSTORE_WAVE_MAX_SQES + 1U];
    mf_kv_chunk_req_v1* reqs = stack_reqs;
    mf_kv_status_v1* statuses = stack_statuses;
    int heap_alloc = 0;
    if (n_pay_sqes > MF_KVSTORE_WAVE_MAX_SQES + 1U) {
      reqs = (mf_kv_chunk_req_v1*)malloc((size_t)n_pay_sqes * sizeof(*reqs));
      statuses = (mf_kv_status_v1*)malloc((size_t)n_pay_sqes * sizeof(*statuses));
      if (reqs == NULL || statuses == NULL) {
        free(reqs);
        free(statuses);
        pthread_mutex_lock(&store->mu);
        kv_seqlock_write_begin(store);
        const int wake = kv_end_write_dma_locked(store, wlane);
        kv_seqlock_write_end(store);
        pthread_mutex_unlock(&store->mu);
        if (wake) {
          pthread_cond_broadcast(&store->write_drain_cv);
        }
        kv_release_write_lane(store, wlane);
        return MF_KV_ERR_NOMEM;
      }
      heap_alloc = 1;
    }

    uint8_t* pay_base = (uint8_t*)(uintptr_t)aligned_data;
    uint64_t off = 0ULL;
    for (uint32_t i = 0U; i < n_full; ++i) {
      const uint64_t rem = full_blocks - off;
      const uint32_t chunk = (rem > MF_KVSTORE_STRIPE_BYTES)
                                 ? MF_KVSTORE_STRIPE_BYTES
                                 : (uint32_t)rem;
      reqs[i].file_offset = write_off + MF_KVSTORE_HDR_STRIDE + off;
      reqs[i].buffer = pay_base + off;
      reqs[i].byte_len = chunk;
      reqs[i].flags = 0U;
      reqs[i].user_tag = i;
      off += chunk;
    }
    if (tail_bytes > 0U) {
      memcpy(wtail_blk, pay_base + full_blocks, tail_bytes);
      memset((uint8_t*)wtail_blk + tail_bytes, 0,
             MF_KVSTORE_ALIGN - tail_bytes);
      reqs[n_full].file_offset = write_off + MF_KVSTORE_HDR_STRIDE + full_blocks;
      reqs[n_full].buffer = wtail_blk;
      reqs[n_full].byte_len = MF_KVSTORE_ALIGN;
      reqs[n_full].flags = 0U;
      reqs[n_full].user_tag = n_full;
    }

    uint32_t pay_count = n_pay_sqes;
    memset(statuses, 0, (size_t)n_pay_sqes * sizeof(*statuses));
    mf_kv_batch_v1 pay_batch;
    pay_batch.items = reqs;
    pay_batch.count_ptr = &pay_count;
    pay_batch.capacity = n_pay_sqes;
    pay_batch.op = (uint32_t)MF_KV_IO_WRITE;
    pay_batch.results = statuses;
    pay_batch.deadline_ns = 0ULL;

    mf_kv_chunk_req_v1 hdr_req;
    mf_kv_status_v1 hdr_status;
    uint32_t hdr_count = 1U;
    mf_kv_batch_v1 hdr_batch;
    int pay_submitted = 0;
    int hdr_submitted = 0;

    if (mf_blockio_submit(wbio, &pay_batch) != 0) {
      io_rc = -1;
    } else {
      pay_submitted = 1;
      /* Overlap full hardware SSE4.2 CRC32C while the payload+tail write wave is in flight. */
      payload_crc = crc32c_compute(aligned_data, (size_t)len);

      mf_kv_record_hdr_t hdr;
      memset(&hdr, 0, sizeof(hdr));
      hdr.magic = MF_KVSTORE_REC_MAGIC;
      hdr.version = 2U;
      hdr.payload_len = len;
      hdr.payload_crc32 = payload_crc;
      hdr.key = *key;
      hdr.created_ns = now_ns;
      memset(whdr_blk, 0, MF_KVSTORE_HDR_STRIDE);
      memcpy(whdr_blk, &hdr, sizeof(hdr));

      hdr_req.file_offset = write_off;
      hdr_req.buffer = whdr_blk;
      hdr_req.byte_len = MF_KVSTORE_HDR_STRIDE;
      hdr_req.flags = 0U;
      hdr_req.user_tag = 0U;
      memset(&hdr_status, 0, sizeof(hdr_status));
      hdr_batch.items = &hdr_req;
      hdr_batch.count_ptr = &hdr_count;
      hdr_batch.capacity = 1U;
      hdr_batch.op = (uint32_t)MF_KV_IO_WRITE;
      hdr_batch.results = &hdr_status;
      hdr_batch.deadline_ns = 0ULL;

      /* Submit header wave BEFORE finishing payload wave so QD=64 queues the
       * 4 KiB header in the same wave without an extra NVMe queue drain! */
      if (mf_blockio_submit(wbio, &hdr_batch) != 0) {
        io_rc = -1;
      } else {
        hdr_submitted = 1;
      }
    }

    if (pay_submitted) {
      if (mf_blockio_finish(wbio, &pay_batch) != 0) {
        io_rc = -1;
      } else if (io_rc == 0) {
        for (uint32_t i = 0U; i < n_pay_sqes; ++i) {
          if (statuses[i].code != MF_KV_IO_SUCCESS ||
              statuses[i].bytes_transferred != reqs[i].byte_len) {
            io_rc = -1;
            break;
          }
        }
      }
    }
    if (hdr_submitted) {
      if (mf_blockio_finish(wbio, &hdr_batch) != 0) {
        io_rc = -1;
      } else if (io_rc == 0) {
        if (hdr_status.code != MF_KV_IO_SUCCESS ||
            hdr_status.bytes_transferred != hdr_req.byte_len) {
          io_rc = -1;
        }
      }
    }
    if (heap_alloc) {
      free(reqs);
      free(statuses);
    }
  }

  const uint64_t lru_val = (io_rc == 0) ? next_lru_seq(store) : 0ULL;
  pthread_mutex_lock(&store->mu);
  kv_seqlock_write_begin_nofence(store);
  if (io_rc != 0) {
    atomic_thread_fence(memory_order_seq_cst);
    if (reuse_mode != 0 && store->entries[slot].occupied &&
        kv_key_equal(&store->entries[slot].key, key)) {
      evict_entry_locked(store, (uint32_t)slot);
    }
    const int wake = kv_end_write_dma_locked(store, wlane);
    if (reuse_mode != 0 && store->ephemeral_no_crc &&
        !(store->entry_count == 0U && store->write_head == 0ULL &&
          store->max_extent_end == 0ULL) &&
        !kv_entry_overlaps_locked(store, write_off, guard_len)) {
      kv_free_extents_push_locked(store, write_off, (uint32_t)guard_len);
    }
    kv_seqlock_write_end(store);
    pthread_mutex_unlock(&store->mu);
    if (wake) {
      pthread_cond_broadcast(&store->write_drain_cv);
    }
    kv_release_write_lane(store, wlane);
    return MF_KV_ERR_IO;
  }

  mf_kv_index_entry_t* e = &store->entries[slot];
  const int was_occupied = e->occupied ? 1 : 0;
  const uint8_t prev_hot = (reuse_mode == 1 && was_occupied) ? e->hot_resident : 0U;
  const uint32_t prev_hot_slot = (reuse_mode == 1 && was_occupied) ? e->hot_slot_id : 0U;
  const uint32_t prev_hot_bytes = (reuse_mode == 1 && was_occupied) ? e->hot_byte_len : 0U;
  if (reuse_mode != 1 && reuse_mode != 0 && was_occupied && e->hot_resident) {
    if (store->hotpool_used_bytes >= e->hot_byte_len) {
      store->hotpool_used_bytes -= e->hot_byte_len;
    } else {
      store->hotpool_used_bytes = 0;
    }
    if (store->hotpool_resident_count > 0) {
      store->hotpool_resident_count--;
    }
  }
  kv_entry_publish_relaxed(e, key, write_off, lru_val, len, (uint32_t)aligned_len,
                           payload_crc, no_header, prev_hot, prev_hot_slot,
                           prev_hot_bytes);
  if ((uint32_t)slot + 1U > store->high_water_idx) {
    store->high_water_idx = (uint32_t)slot + 1U;
  }

  if (reuse_mode == 0) {
    store->entry_count++;
    atomic_store_explicit(&store->entry_count_atomic, store->entry_count, memory_order_release);
    kv_hash_insert_locked(store, (uint32_t)slot);
    store->live_bytes += aligned_len;
  } else if (!was_occupied) {
    store->entry_count++;
    atomic_store_explicit(&store->entry_count_atomic, store->entry_count, memory_order_release);
    kv_hash_insert_locked(store, (uint32_t)slot);
    store->live_bytes += aligned_len;
  } else if (reuse_mode == 2) {
    store->live_bytes =
        (store->live_bytes >= old_len_snap)
            ? (store->live_bytes - old_len_snap + aligned_len)
            : aligned_len;
  } else if (reuse_mode == 3) {
    store->live_bytes += grow_need;
  }
  store->bytes_written_today += aligned_len;
  store->stat_bytes_written_total += aligned_len;
  if (store->live_bytes > store->stat_peak_live_bytes) {
    store->stat_peak_live_bytes = store->live_bytes;
  }

  const int wake = kv_end_write_dma_locked(store, wlane);
  if (reuse_mode == 2 && old_len_snap > aligned_len) {
    kv_free_extents_push_locked(store, write_off + aligned_len,
                                (uint32_t)(old_len_snap - aligned_len));
  }
  kv_seqlock_write_end(store);
  pthread_mutex_unlock(&store->mu);
  if (wake) {
    pthread_cond_broadcast(&store->write_drain_cv);
  }
  kv_release_write_lane(store, wlane);
  atomic_fetch_add_explicit(&store->put_count, 1ULL, memory_order_relaxed);
  return MF_KV_OK;
}

int mf_kvstore_put_aligned(mf_kvstore_t* store, const mf_kv_key_v1* key,
                           const void* aligned_data, uint32_t len) {
  return mf_kvstore_put_aligned_ex(store, key, aligned_data, len, NULL, NULL);
}

int mf_kvstore_put_aligned_batch(mf_kvstore_t* store,
                                 const mf_kv_put_item_v1* items,
                                 uint32_t count) {
  if (store == NULL || (items == NULL && count > 0U)) {
    return MF_KV_ERR_INVALID_ARG;
  }
  if (count == 0U) {
    return MF_KV_OK;
  }
  if (count == 1U) {
    return mf_kvstore_put_aligned(store, items[0].key, items[0].aligned_data,
                                  items[0].len);
  }

  /* Validate fast-path preconditions for single-wave contiguous ephemeral batch. */
  int can_batch = (store->ephemeral_no_crc != 0U && count <= MF_KVSTORE_MAX_BATCH_PUT) ? 1 : 0;
  uint64_t rel_off[MF_KVSTORE_MAX_BATCH_PUT];
  uint64_t total_aligned = 0ULL;
  uint32_t total_sqes = 0U;
  if (can_batch) {
    for (uint32_t i = 0U; i < count; ++i) {
      if (items[i].key == NULL || items[i].aligned_data == NULL || items[i].len == 0U ||
          items[i].len > (64U * 1024U * 1024U) ||
          (((uintptr_t)items[i].aligned_data & (uintptr_t)(MF_KVSTORE_ALIGN - 1U)) != 0U) ||
          ((items[i].len & (MF_KVSTORE_ALIGN - 1U)) != 0U)) {
        can_batch = 0;
        break;
      }
      for (uint32_t j = 0U; j < i; ++j) {
        if (kv_key_equal(items[i].key, items[j].key)) {
          can_batch = 0;
          break;
        }
      }
      if (!can_batch) break;
      rel_off[i] = total_aligned;
      total_aligned += (uint64_t)items[i].len;
      total_sqes += (uint32_t)(((uint64_t)items[i].len +
                                MF_KVSTORE_EPHEMERAL_WRITE_STRIPE_BYTES - 1ULL) /
                               MF_KVSTORE_EPHEMERAL_WRITE_STRIPE_BYTES);
    }
    if (total_aligned == 0ULL || total_aligned > (128ULL * 1024ULL * 1024ULL) ||
        total_sqes == 0U || total_sqes > 64U) {
      can_batch = 0;
    }
  }

  if (can_batch) {
    const uint64_t today = current_day_epoch();
    uint32_t wlane = kv_acquire_write_lane(store);
    pthread_mutex_lock(&store->mu);

    if (today != store->day_epoch) {
      store->day_epoch = today;
      store->bytes_written_today = 0;
      if (store->tbw_budget_tripped &&
          store->config.health_state != MF_NVME_HEALTH_READ_ONLY_ONLY) {
        store->tbw_budget_tripped = 0;
        store->read_only_active = 0;
      }
    }
    if (store->read_only_active) {
      int rc = store->tbw_budget_tripped ? MF_KV_ERR_QUOTA : MF_KV_ERR_READ_ONLY;
      pthread_mutex_unlock(&store->mu);
      kv_release_write_lane(store, wlane);
      return rc;
    }
    if (total_aligned > store->segment_cap_bytes ||
        total_aligned > store->disk_quota_bytes) {
      can_batch = 0;
    } else if (store->daily_write_budget_bytes > 0ULL &&
               store->bytes_written_today + store->inflight_write_bytes + total_aligned >
                   store->daily_write_budget_bytes) {
      can_batch = 0;
    } else if (store->live_bytes + store->inflight_new_live_bytes + total_aligned >
               store->disk_quota_bytes) {
      can_batch = 0;
    }

    int slots[MF_KVSTORE_MAX_BATCH_PUT];
    if (can_batch) {
      for (uint32_t i = 0U; i < count; ++i) {
        if (kv_write_conflicts_key_locked(store, items[i].key) ||
            find_entry_locked(store, items[i].key) >= 0) {
          can_batch = 0;
          break;
        }
      }
    }
    if (can_batch) {
      uint32_t found = 0U;
      uint32_t scan_start = store->free_slot_hint;
      if (scan_start > store->high_water_idx) scan_start = store->high_water_idx;
      for (uint32_t idx = scan_start; idx < store->max_entries && found < count; ++idx) {
        if (!store->entries[idx].occupied &&
            !kv_is_slot_write_active_locked(store, (int)idx)) {
          slots[found++] = (int)idx;
        }
      }
      for (uint32_t idx = 0U; idx < scan_start && found < count; ++idx) {
        if (!store->entries[idx].occupied &&
            !kv_is_slot_write_active_locked(store, (int)idx)) {
          slots[found++] = (int)idx;
        }
      }
      if (found < count) {
        can_batch = 0;
      }
    }

    uint64_t base_off = 0ULL;
    int reused_free_extent = 0;
    if (can_batch) {
      int placed = 0;
      if (store->ephemeral_ring_mode &&
          store->ephemeral_reuse_floor_bytes >= (256ULL * 1024ULL * 1024ULL) &&
          kv_alloc_ephemeral_ring_locked(store, total_aligned, &base_off,
                                         &reused_free_extent)) {
        placed = 1;
      } else if (kv_find_free_extent_locked(store, total_aligned, &base_off)) {
        reused_free_extent = 1;
        placed = 1;
      } else if (store->write_head <= store->segment_cap_bytes &&
                 total_aligned <= store->segment_cap_bytes - store->write_head) {
        base_off = store->write_head;
        reused_free_extent = 0;
        placed = 1;
      }
      if (!placed ||
          kv_write_overlaps_locked(store, base_off, total_aligned) ||
          (!reused_free_extent && kv_entry_overlaps_locked(store, base_off, total_aligned))) {
        can_batch = 0;
      }
    }

    if (can_batch) {
      kv_seqlock_write_begin(store);
      if (kv_read_overlaps_locked(store, base_off, total_aligned)) {
        kv_seqlock_write_end(store);
        can_batch = 0;
      }
    }

    if (!can_batch) {
      pthread_mutex_unlock(&store->mu);
      kv_release_write_lane(store, wlane);
    } else {
      const uint64_t prev_peak_extent_end = store->stat_peak_max_extent_end_bytes;
      if (reused_free_extent) {
        store->stat_put_reuse_free_extent += count;
        const uint32_t fe_before = store->free_extent_count;
        kv_free_extents_invalidate_range_locked(store, base_off, total_aligned);
        if (store->free_extent_count > fe_before) {
          store->stat_free_extent_splits++;
        }
        if (base_off <= store->write_head &&
            store->write_head < base_off + total_aligned) {
          store->write_head = base_off + total_aligned;
          if (store->write_head >= store->segment_cap_bytes) {
            store->write_head = 0ULL;
          }
        }
      } else {
        store->stat_put_append_new += count;
        store->write_head = base_off + total_aligned;
        if (store->write_head >= store->segment_cap_bytes) {
          store->write_head = 0ULL;
        }
      }
      if (store->write_head > store->stat_peak_write_head_bytes) {
        store->stat_peak_write_head_bytes = store->write_head;
      }
      store->ring_cursor = base_off + total_aligned;
      if (store->ring_cursor >= store->segment_cap_bytes) {
        store->ring_cursor = 0ULL;
      }
      if (store->last_write_end == 0ULL || base_off == 0ULL ||
          (base_off >= store->last_write_end &&
           base_off - store->last_write_end <= (64ULL * 1024ULL * 1024ULL))) {
        store->stat_seq_writes += count;
      } else {
        store->stat_rand_jumps++;
        if (count > 1U) {
          store->stat_seq_writes += (count - 1U);
        }
      }
      store->last_write_end = base_off + total_aligned;
      if (reused_free_extent || (base_off + total_aligned <= prev_peak_extent_end)) {
        store->stat_lba_recycled_bytes += total_aligned;
      } else if (base_off < prev_peak_extent_end) {
        store->stat_lba_recycled_bytes += (prev_peak_extent_end - base_off);
      }

      kv_begin_write_dma_locked(store, wlane, items[0].key, base_off, total_aligned,
                                total_aligned, slots[0]);
      for (uint32_t i = 1U; i < count; ++i) {
        kv_key_store_relaxed(&store->write_active_extra_keys[wlane][i - 1U], items[i].key);
        __atomic_store_n(&store->write_active_extra_slots[wlane][i - 1U],
                         (int32_t)slots[i], __ATOMIC_RELAXED);
        if ((uint32_t)slots[i] + 1U > store->high_water_idx) {
          store->high_water_idx = (uint32_t)slots[i] + 1U;
        }
        if ((uint32_t)slots[i] == store->free_slot_hint &&
            store->free_slot_hint < store->max_entries) {
          store->free_slot_hint = (uint32_t)slots[i] + 1U;
        }
      }
      __atomic_store_n(&store->write_active_extra_count[wlane],
                       (uint8_t)(count - 1U), __ATOMIC_RELAXED);
      kv_seqlock_write_end(store);
      pthread_mutex_unlock(&store->mu);

      kv_maybe_preallocate_seg(store, wlane, base_off + total_aligned);

      mf_kv_chunk_req_v1 reqs[64];
      mf_kv_status_v1 statuses[64];
      uint32_t sqe_n = 0U;
      for (uint32_t i = 0U; i < count; ++i) {
        uint8_t* base = (uint8_t*)(uintptr_t)items[i].aligned_data;
        uint64_t off = 0ULL;
        const uint64_t ilen = (uint64_t)items[i].len;
        while (off < ilen) {
          const uint64_t rem = ilen - off;
          const uint32_t chunk = (rem > MF_KVSTORE_EPHEMERAL_WRITE_STRIPE_BYTES)
                                     ? MF_KVSTORE_EPHEMERAL_WRITE_STRIPE_BYTES
                                     : (uint32_t)rem;
          reqs[sqe_n].file_offset = base_off + rel_off[i] + off;
          reqs[sqe_n].buffer = base + off;
          reqs[sqe_n].byte_len = chunk;
          reqs[sqe_n].flags = 0U;
          reqs[sqe_n].user_tag = sqe_n;
          off += chunk;
          sqe_n++;
        }
      }
      mf_kv_batch_v1 pay_batch;
      pay_batch.items = reqs;
      pay_batch.count_ptr = &sqe_n;
      pay_batch.capacity = sqe_n;
      pay_batch.op = (uint32_t)MF_KV_IO_WRITE;
      pay_batch.results = statuses;
      pay_batch.deadline_ns = 0ULL;

      int io_rc = mf_blockio_exec_sync(store->write_bio[wlane], &pay_batch);
      if (io_rc == 0) {
        for (uint32_t i = 0U; i < sqe_n; ++i) {
          if (statuses[i].code != MF_KV_IO_SUCCESS ||
              statuses[i].bytes_transferred != reqs[i].byte_len) {
            io_rc = -1;
            break;
          }
        }
      }

      const uint64_t lru_base =
          (io_rc == 0)
              ? (atomic_fetch_add_explicit(&store->lru_seq, (uint64_t)count,
                                           memory_order_relaxed) +
                 1ULL)
              : 0ULL;
      pthread_mutex_lock(&store->mu);
      kv_seqlock_write_begin_nofence(store);
      if (io_rc != 0) {
        atomic_thread_fence(memory_order_seq_cst);
        const int wake = kv_end_write_dma_locked(store, wlane);
        if (reused_free_extent &&
            !(store->entry_count == 0U && store->write_head == 0ULL &&
              store->max_extent_end == 0ULL)) {
          for (uint32_t i = 0U; i < count; ++i) {
            kv_free_extents_push_locked(store, base_off + rel_off[i], items[i].len);
          }
        }
        kv_seqlock_write_end(store);
        pthread_mutex_unlock(&store->mu);
        if (wake) {
          pthread_cond_broadcast(&store->write_drain_cv);
        }
        kv_release_write_lane(store, wlane);
        return MF_KV_ERR_IO;
      }

      for (uint32_t i = 0U; i < count; ++i) {
        mf_kv_index_entry_t* e = &store->entries[slots[i]];
        kv_entry_publish_relaxed(e, items[i].key, base_off + rel_off[i],
                                 lru_base + (uint64_t)i, items[i].len, items[i].len,
                                 0U, 1U, 0U, 0U, 0U);
        if ((uint32_t)slots[i] + 1U > store->high_water_idx) {
          store->high_water_idx = (uint32_t)slots[i] + 1U;
        }
        store->entry_count++;
        kv_hash_insert_locked(store, (uint32_t)slots[i]);
      }
      atomic_store_explicit(&store->entry_count_atomic, store->entry_count,
                            memory_order_release);
      store->live_bytes += total_aligned;
      store->bytes_written_today += total_aligned;
      store->stat_bytes_written_total += total_aligned;
      if (store->live_bytes > store->stat_peak_live_bytes) {
        store->stat_peak_live_bytes = store->live_bytes;
      }
      const int wake = kv_end_write_dma_locked(store, wlane);
      kv_seqlock_write_end(store);
      pthread_mutex_unlock(&store->mu);
      if (wake) {
        pthread_cond_broadcast(&store->write_drain_cv);
      }
      kv_release_write_lane(store, wlane);
      atomic_fetch_add_explicit(&store->put_count, (uint64_t)count,
                                memory_order_relaxed);
      return MF_KV_OK;
    }
  }

  /* Clean fallback: per-item sequential aligned put. */
  for (uint32_t i = 0U; i < count; ++i) {
    int rc = mf_kvstore_put_aligned(store, items[i].key, items[i].aligned_data,
                                    items[i].len);
    if (rc != MF_KV_OK) {
      return rc;
    }
  }
  return MF_KV_OK;
}

int mf_kvstore_get_aligned(mf_kvstore_t* store, const mf_kv_key_v1* key,
                           void* aligned_out_buf, uint32_t out_cap,
                           uint32_t* out_len) {
  if (store == NULL || key == NULL) {
    return MF_KV_ERR_INVALID_ARG;
  }
  if (aligned_out_buf != NULL &&
      (((uintptr_t)aligned_out_buf & (uintptr_t)(MF_KVSTORE_ALIGN - 1U)) !=
       0U)) {
    return mf_kvstore_get(store, key, aligned_out_buf, out_cap, out_len);
  }

  const uint64_t lru_val = next_lru_seq(store);
  uint32_t rlane = kv_acquire_read_lane(store);
  mf_kv_index_entry_t e_snap;
  const int acq_rc = kv_read_acquire_entry(store, rlane, key, lru_val, 1, out_cap,
                                           aligned_out_buf == NULL ? 1 : 0, &e_snap);
  if (acq_rc != MF_KV_OK) {
    kv_release_read_lane(store, rlane);
    if (acq_rc == MF_KV_ERR_NOT_FOUND) {
      atomic_fetch_add_explicit(&store->miss_count, 1ULL, memory_order_relaxed);
    } else if (acq_rc == MF_KV_ERR_TOO_SMALL && out_len != NULL) {
      *out_len = e_snap.payload_len;
    }
    return acq_rc;
  }
  if (out_len != NULL) *out_len = e_snap.payload_len;

  mf_blockio_t* rbio = store->read_bio[rlane];
  void* hdr_blk = store->read_hdr_blk[rlane];
  uint64_t payload_aligned =
      align_up_u64((uint64_t)e_snap.payload_len, MF_KVSTORE_ALIGN);

  /* Ephemeral headerless/no-CRC fast read path: zero header read, zero CRC,
   * single store->mu lock/unlock for DMA end + access/hit stats update! */
  if (e_snap.no_header) {
    int io_rc = 0;
    if (e_snap.payload_len == 0U) {
      io_rc = 0;
    } else if ((e_snap.payload_len & (MF_KVSTORE_ALIGN - 1U)) == 0U ||
               (uint64_t)out_cap >= payload_aligned) {
      io_rc = bio_transfer_ephemeral(rbio, MF_KV_IO_READ, e_snap.offset,
                                     aligned_out_buf, payload_aligned);
    } else {
      const uint64_t full_blocks =
          align_down_u64((uint64_t)e_snap.payload_len, MF_KVSTORE_ALIGN);
      const uint32_t tail_bytes =
          (uint32_t)((uint64_t)e_snap.payload_len - full_blocks);
      const uint32_t n_full =
          (full_blocks > 0ULL)
              ? (uint32_t)((full_blocks + MF_KVSTORE_EPHEMERAL_READ_STRIPE_BYTES - 1ULL) /
                           MF_KVSTORE_EPHEMERAL_READ_STRIPE_BYTES)
              : 0U;
      const uint32_t n_sqes = n_full + 1U;
      mf_kv_chunk_req_v1 stack_reqs[MF_KVSTORE_WAVE_MAX_SQES + 1U];
      mf_kv_status_v1 stack_statuses[MF_KVSTORE_WAVE_MAX_SQES + 1U];
      mf_kv_chunk_req_v1* reqs = stack_reqs;
      mf_kv_status_v1* statuses = stack_statuses;
      int heap_alloc = 0;
      if (n_sqes > MF_KVSTORE_WAVE_MAX_SQES + 1U) {
        reqs = (mf_kv_chunk_req_v1*)malloc((size_t)n_sqes * sizeof(*reqs));
        statuses = (mf_kv_status_v1*)malloc((size_t)n_sqes * sizeof(*statuses));
        if (reqs == NULL || statuses == NULL) {
          free(reqs);
          free(statuses);
          kv_end_read_dma(store, rlane);
          kv_release_read_lane(store, rlane);
          return MF_KV_ERR_NOMEM;
        }
        heap_alloc = 1;
      }
      uint8_t* dst_base = (uint8_t*)aligned_out_buf;
      uint64_t off = 0ULL;
      for (uint32_t i = 0U; i < n_full; ++i) {
        const uint64_t rem = full_blocks - off;
        const uint32_t chunk = (rem > MF_KVSTORE_EPHEMERAL_READ_STRIPE_BYTES)
                                   ? MF_KVSTORE_EPHEMERAL_READ_STRIPE_BYTES
                                   : (uint32_t)rem;
        reqs[i].file_offset = e_snap.offset + off;
        reqs[i].buffer = dst_base + off;
        reqs[i].byte_len = chunk;
        reqs[i].flags = 0U;
        reqs[i].user_tag = i;
        off += chunk;
      }
      reqs[n_full].file_offset = e_snap.offset + full_blocks;
      reqs[n_full].buffer = hdr_blk;
      reqs[n_full].byte_len = MF_KVSTORE_ALIGN;
      reqs[n_full].flags = 0U;
      reqs[n_full].user_tag = n_full;

      uint32_t rcount = n_sqes;
      mf_kv_batch_v1 rbatch;
      rbatch.items = reqs;
      rbatch.count_ptr = &rcount;
      rbatch.capacity = n_sqes;
      rbatch.op = (uint32_t)MF_KV_IO_READ;
      rbatch.results = statuses;
      rbatch.deadline_ns = 0ULL;

      if (((n_sqes <= 64U) ? mf_blockio_exec_sync(rbio, &rbatch)
                           : ((mf_blockio_submit(rbio, &rbatch) != 0 ||
                               mf_blockio_finish(rbio, &rbatch) != 0)
                                  ? -1
                                  : 0)) != 0) {
        io_rc = -1;
      } else {
        for (uint32_t i = 0U; i < n_sqes; ++i) {
          if (statuses[i].code != MF_KV_IO_SUCCESS ||
              statuses[i].bytes_transferred != reqs[i].byte_len) {
            io_rc = -1;
            break;
          }
        }
      }
      if (io_rc == 0) {
        memcpy(dst_base + full_blocks, hdr_blk, tail_bytes);
      }
      if (heap_alloc) {
        free(reqs);
        free(statuses);
      }
    }
    if (io_rc != 0) {
      kv_end_read_dma(store, rlane);
      kv_release_read_lane(store, rlane);
      return MF_KV_ERR_IO;
    }
    kv_end_read_dma(store, rlane);
    kv_release_read_lane(store, rlane);
    atomic_fetch_add_explicit(&store->hit_count, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&store->bytes_read_total, (uint64_t)e_snap.aligned_len,
                              memory_order_relaxed);
    return MF_KV_OK;
  }

  int have_hdr = 0;
  mf_kv_record_hdr_t hdr;
  memset(&hdr, 0, sizeof(hdr));

  /* v2 zero-bounce fast path: piggybacks 4 KiB header read as SQE #0, overlaps
   * hardware CRC32C inside io_uring DMA for leading stripes, and defers up to the
   * final 1 stripe (2 MiB) until AFTER read_io_mu[rlane] is unlocked so another
   * thread can immediately submit the next NVMe read I/O! */
  if (e_snap.payload_len > 0U &&
      (uint64_t)MF_KVSTORE_HDR_STRIDE + payload_aligned <=
          (uint64_t)e_snap.aligned_len) {
    if ((e_snap.payload_len & (MF_KVSTORE_ALIGN - 1U)) == 0U ||
        (uint64_t)out_cap >= payload_aligned) {
      /* Case A: 4 KiB-multiple payload or padded caller buffer >= payload_aligned. */
      uint32_t crc_acc = 0xFFFFFFFFU;
      uint64_t tail_off = 0ULL;
      size_t tail_len = 0U;
      int io_rc = bio_read_parallel_crc32c_ex(
          rbio, e_snap.offset, hdr_blk,
          e_snap.offset + MF_KVSTORE_HDR_STRIDE, aligned_out_buf,
          payload_aligned, e_snap.payload_len, 4U, &crc_acc, &tail_off,
          &tail_len);
      if (io_rc != 0) {
        kv_end_read_dma(store, rlane);
        kv_release_read_lane(store, rlane);
        return MF_KV_ERR_IO;
      }
      memcpy(&hdr, hdr_blk, sizeof(hdr));
      if (hdr.magic != MF_KVSTORE_REC_MAGIC ||
          (hdr.version != 1U && hdr.version != 2U) ||
          hdr.payload_len != e_snap.payload_len ||
          !kv_key_equal(&hdr.key, key)) {
        kv_end_read_dma(store, rlane);
        kv_release_read_lane(store, rlane);
        return MF_KV_ERR_CORRUPT;
      }
      have_hdr = 1;
      if (hdr.version == 2U) {
        /* Release read DMA guard & read_io_mu[rlane] BEFORE hashing the final deferred stripe! */
        kv_end_read_dma(store, rlane);
        kv_release_read_lane(store, rlane);
        if (tail_len > 0U) {
          crc_acc = crc32c_update(crc_acc,
                                  (const uint8_t*)aligned_out_buf + tail_off,
                                  tail_len);
        }
        uint32_t streamed_crc = ~crc_acc;
        if (streamed_crc != hdr.payload_crc32 ||
            streamed_crc != e_snap.payload_crc32) {
          return MF_KV_ERR_CORRUPT;
        }
        atomic_fetch_add_explicit(&store->hit_count, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&store->bytes_read_total, (uint64_t)e_snap.aligned_len,
                                  memory_order_relaxed);
        return MF_KV_OK;
      }
    } else {
      /* Case B: partial tail block and exact caller out_cap < payload_aligned. */
      uint64_t full_blocks =
          align_down_u64((uint64_t)e_snap.payload_len, MF_KVSTORE_ALIGN);
      uint32_t tail_bytes =
          (uint32_t)((uint64_t)e_snap.payload_len - full_blocks);
      uint32_t full_crc = 0U;
      int io_rc = bio_read_parallel_crc32c_ex(
          rbio, e_snap.offset, hdr_blk,
          e_snap.offset + MF_KVSTORE_HDR_STRIDE, aligned_out_buf, full_blocks,
          (uint32_t)full_blocks, 0U, &full_crc, NULL, NULL);
      if (io_rc != 0) {
        kv_end_read_dma(store, rlane);
        kv_release_read_lane(store, rlane);
        return MF_KV_ERR_IO;
      }
      memcpy(&hdr, hdr_blk, sizeof(hdr));
      if (hdr.magic != MF_KVSTORE_REC_MAGIC ||
          (hdr.version != 1U && hdr.version != 2U) ||
          hdr.payload_len != e_snap.payload_len ||
          !kv_key_equal(&hdr.key, key)) {
        kv_end_read_dma(store, rlane);
        kv_release_read_lane(store, rlane);
        return MF_KV_ERR_CORRUPT;
      }
      have_hdr = 1;
      if (hdr.version == 2U) {
        io_rc = mf_blockio_rw_sync(
            rbio, MF_KV_IO_READ,
            e_snap.offset + MF_KVSTORE_HDR_STRIDE + full_blocks, hdr_blk,
            MF_KVSTORE_ALIGN, MF_KVSTORE_IO_TIMEOUT_NS);
        if (io_rc != 0) {
          kv_end_read_dma(store, rlane);
          kv_release_read_lane(store, rlane);
          return MF_KV_ERR_IO;
        }
        memcpy((uint8_t*)aligned_out_buf + full_blocks, hdr_blk, tail_bytes);
        kv_end_read_dma(store, rlane);
        kv_release_read_lane(store, rlane);
        uint32_t crc_acc = (full_blocks > 0U) ? ~full_crc : 0xFFFFFFFFU;
        uint32_t actual_crc =
            ~crc32c_update(crc_acc, (const uint8_t*)aligned_out_buf + full_blocks,
                           (size_t)tail_bytes);
        if (actual_crc != hdr.payload_crc32 ||
            actual_crc != e_snap.payload_crc32) {
          return MF_KV_ERR_CORRUPT;
        }
        atomic_fetch_add_explicit(&store->hit_count, 1ULL, memory_order_relaxed);
        atomic_fetch_add_explicit(&store->bytes_read_total, (uint64_t)e_snap.aligned_len,
                                  memory_order_relaxed);
        return MF_KV_OK;
      }
    }
  }

  if (!have_hdr) {
    int hrc = mf_blockio_rw_sync(rbio, MF_KV_IO_READ, e_snap.offset,
                                 hdr_blk, MF_KVSTORE_HDR_STRIDE,
                                 MF_KVSTORE_IO_TIMEOUT_NS);
    if (hrc != 0) {
      kv_end_read_dma(store, rlane);
      kv_release_read_lane(store, rlane);
      return MF_KV_ERR_IO;
    }
    memcpy(&hdr, hdr_blk, sizeof(hdr));
    if (hdr.magic != MF_KVSTORE_REC_MAGIC ||
        (hdr.version != 1U && hdr.version != 2U) ||
        hdr.payload_len != e_snap.payload_len ||
        !kv_key_equal(&hdr.key, key)) {
      kv_end_read_dma(store, rlane);
      kv_release_read_lane(store, rlane);
      return MF_KV_ERR_CORRUPT;
    }
  }

  if (hdr.payload_len == 0U) {
    kv_end_read_dma(store, rlane);
    kv_release_read_lane(store, rlane);
    atomic_fetch_add_explicit(&store->hit_count, 1ULL, memory_order_relaxed);
    atomic_fetch_add_explicit(&store->bytes_read_total, (uint64_t)e_snap.aligned_len,
                              memory_order_relaxed);
    return MF_KV_OK;
  }

  /* Inline v1 bounce fallback while holding read_io_mu[rlane] (avoids re-lookup race). */
  size_t pay_off = (hdr.version == 2U) ? MF_KVSTORE_HDR_STRIDE : sizeof(hdr);
  if (pay_off + (size_t)hdr.payload_len > (size_t)e_snap.aligned_len) {
    kv_end_read_dma(store, rlane);
    kv_release_read_lane(store, rlane);
    return MF_KV_ERR_CORRUPT;
  }
  void* aligned_buf = NULL;
  if (posix_memalign(&aligned_buf, MF_KVSTORE_ALIGN, e_snap.aligned_len) != 0 ||
      aligned_buf == NULL) {
    kv_end_read_dma(store, rlane);
    kv_release_read_lane(store, rlane);
    return MF_KV_ERR_NOMEM;
  }
  int io_rc = bio_transfer_parallel(rbio, MF_KV_IO_READ, e_snap.offset,
                                    aligned_buf, e_snap.aligned_len);
  kv_end_read_dma(store, rlane);
  kv_release_read_lane(store, rlane);
  if (io_rc != 0) {
    free(aligned_buf);
    return MF_KV_ERR_IO;
  }
  const uint8_t* payload = (const uint8_t*)aligned_buf + pay_off;
  uint32_t actual_crc = (hdr.version == 2U)
                            ? crc32c_compute(payload, hdr.payload_len)
                            : crc32_ieee(payload, hdr.payload_len);
  if (actual_crc != hdr.payload_crc32 || actual_crc != e_snap.payload_crc32) {
    free(aligned_buf);
    return MF_KV_ERR_CORRUPT;
  }
  memcpy(aligned_out_buf, payload, hdr.payload_len);
  free(aligned_buf);

  atomic_fetch_add_explicit(&store->hit_count, 1ULL, memory_order_relaxed);
  atomic_fetch_add_explicit(&store->bytes_read_total, (uint64_t)e_snap.aligned_len,
                            memory_order_relaxed);
  return MF_KV_OK;
}

uint32_t mf_kvstore_max_entry_bytes(const mf_kvstore_t* store) {
  if (store == NULL) return 0U;
  mf_kvstore_t* mut = (mf_kvstore_t*)store;
  pthread_mutex_lock(&mut->mu);
  uint32_t max_len = 0U;
  for (uint32_t i = 0U; i < mut->high_water_idx; ++i) {
    if (mut->entries[i].occupied && mut->entries[i].payload_len > max_len) {
      max_len = mut->entries[i].payload_len;
    }
  }
  pthread_mutex_unlock(&mut->mu);
  return max_len;
}

int mf_kvstore_get_to_file(mf_kvstore_t* store, const mf_kv_key_v1* key,
                           const char* dst_file_path) {
  if (store == NULL || key == NULL || dst_file_path == NULL) {
    return MF_KV_ERR_INVALID_ARG;
  }
  int fd = open(dst_file_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
  if (fd < 0) return MF_KV_ERR_IO;
  int rc = mf_kvstore_get_to_fd(store, key, fd, NULL);
  close(fd);
  return rc;
}

int mf_kvstore_contains(const mf_kvstore_t* store, const mf_kv_key_v1* key,
                        uint32_t* out_payload_len) {
  if (store == NULL || key == NULL) return 0;
  mf_kvstore_t* mut = (mf_kvstore_t*)store;
  const uint32_t hash_val = kv_key_hash32(key);
  const uint32_t mask = mut->hash_cap - 1U;
  const uint32_t max_entries = mut->max_entries;

  for (int attempt = 0; attempt < 8; ++attempt) {
    const uint64_t seq0 = kv_seqlock_read_begin(mut);
    if ((seq0 & 1ULL) != 0ULL) {
      kv_cpu_relax();
      continue;
    }
    if (kv_write_conflicts_key_relaxed(mut, key)) {
      if (kv_seqlock_read_retry(mut, seq0)) continue;
      break;
    }
    if (atomic_load_explicit(&mut->entry_count_atomic, memory_order_relaxed) == 0U) {
      if (kv_seqlock_read_retry(mut, seq0)) continue;
      return 0;
    }
    int found_slot = -1;
    mf_kv_index_entry_t snap;
    memset(&snap, 0, sizeof(snap));
    uint32_t b = hash_val & mask;
    int dirty = 0;
    for (uint32_t probe = 0U; probe < mut->hash_cap; ++probe) {
      if (probe >= 16U &&
          atomic_load_explicit(&mut->idx_seq, memory_order_relaxed) != seq0) {
        dirty = 1;
        break;
      }
      const int32_t slot = __atomic_load_n(&mut->hash_slots[b], __ATOMIC_RELAXED);
      if (slot < 0) break;
      if ((uint32_t)slot >= max_entries) {
        dirty = 1;
        break;
      }
      kv_entry_load_relaxed(&mut->entries[slot], &snap);
      if (snap.occupied && kv_key_equal(&snap.key, key)) {
        found_slot = (int)slot;
        break;
      }
      b = (b + 1U) & mask;
    }
    if (dirty) continue;
    int slot_busy = 0;
    if (found_slot >= 0 && __atomic_load_n(&mut->active_write_count, __ATOMIC_RELAXED) > 0U) {
      for (uint32_t w = 0U; w < MF_KVSTORE_WRITE_LANES; ++w) {
        if (__atomic_load_n(&mut->write_active[w], __ATOMIC_RELAXED) != 0U &&
            __atomic_load_n(&mut->write_active_slot[w], __ATOMIC_RELAXED) == found_slot) {
          slot_busy = 1;
          break;
        }
      }
    }
    if (kv_seqlock_read_retry(mut, seq0)) continue;
    if (slot_busy) break;
    if (found_slot >= 0 && out_payload_len != NULL) {
      *out_payload_len = snap.payload_len;
    }
    return (found_slot >= 0) ? 1 : 0;
  }

  pthread_mutex_lock(&mut->mu);
  int idx = -1;
  for (;;) {
    if (kv_write_conflicts_key_locked(mut, key)) {
      mut->write_waiters++;
      pthread_cond_wait(&mut->write_drain_cv, &mut->mu);
      mut->write_waiters--;
      continue;
    }
    idx = find_entry_locked(mut, key);
    if (idx >= 0 && kv_is_slot_write_active_locked(mut, idx)) {
      mut->write_waiters++;
      pthread_cond_wait(&mut->write_drain_cv, &mut->mu);
      mut->write_waiters--;
      continue;
    }
    break;
  }
  if (idx >= 0 && out_payload_len != NULL) {
    *out_payload_len = mut->entries[idx].payload_len;
  }
  pthread_mutex_unlock(&mut->mu);
  return (idx >= 0) ? 1 : 0;
}

static uint64_t kv_compute_live_tail_locked(const mf_kvstore_t* s) {
  uint64_t tail = 0ULL;
  for (uint32_t i = 0U; i < s->high_water_idx; ++i) {
    if (s->entries[i].occupied) {
      const uint64_t end = s->entries[i].offset + (uint64_t)s->entries[i].aligned_len;
      if (end > tail) {
        tail = end;
      }
    }
  }
  return align_up_u64(tail, MF_KVSTORE_ALIGN);
}

int mf_kvstore_erase(mf_kvstore_t* store, const mf_kv_key_v1* key) {
  if (store == NULL || key == NULL) return MF_KV_ERR_INVALID_ARG;
  pthread_mutex_lock(&store->mu);
  int idx = -1;
  for (;;) {
    if (kv_write_conflicts_key_locked(store, key)) {
      store->write_waiters++;
      pthread_cond_wait(&store->write_drain_cv, &store->mu);
      store->write_waiters--;
      continue;
    }
    idx = find_entry_locked(store, key);
    if (idx < 0) {
      pthread_mutex_unlock(&store->mu);
      return MF_KV_ERR_NOT_FOUND;
    }
    if (kv_is_slot_write_active_locked(store, idx)) {
      store->write_waiters++;
      pthread_cond_wait(&store->write_drain_cv, &store->mu);
      store->write_waiters--;
      continue;
    }
    break;
  }
  kv_seqlock_write_begin(store);
  const uint64_t freed_off = store->entries[idx].offset;
  const uint32_t freed_len = store->entries[idx].aligned_len;
  evict_entry_locked(store, (uint32_t)idx);
  if (store->ephemeral_no_crc && freed_len > 0U &&
      !(store->entry_count == 0U && store->write_head == 0ULL &&
        store->max_extent_end == 0ULL)) {
    kv_free_extents_push_locked(store, freed_off, freed_len);
  }
  const uint64_t kEmptyTruncMin = 256ULL * 1024ULL * 1024ULL;
  const uint64_t kLiveTailMaxBytes = 128ULL * 1024ULL * 1024ULL;
  const uint64_t kLiveTailShrinkMin = 512ULL * 1024ULL * 1024ULL;
  int should_truncate = 0;
  uint64_t cached_target_tail = 0ULL;
  if (store->ephemeral_no_crc && !store->read_only_active &&
      !kv_any_write_active_locked(store) && !kv_any_read_active_locked(store) &&
      store->write_bio[0] != NULL) {
    const uint64_t cur_prealloc =
        __atomic_load_n(&store->seg_preallocated_bytes, __ATOMIC_ACQUIRE);
    const uint64_t reuse_floor = store->ephemeral_reuse_floor_bytes;
    if (store->entry_count == 0U) {
      const uint64_t empty_target = reuse_floor;
      if (cur_prealloc > empty_target &&
          ((empty_target == 0ULL &&
            (cur_prealloc >= kEmptyTruncMin || store->seg_was_tail_truncated)) ||
           (empty_target > 0ULL &&
            (cur_prealloc - empty_target) >= kLiveTailShrinkMin))) {
        should_truncate = 1;
        cached_target_tail = empty_target;
      }
    } else if (store->ephemeral_tail_truncate &&
               store->live_bytes <= kLiveTailMaxBytes &&
               (store->max_extent_end > kLiveTailMaxBytes ||
                freed_off + (uint64_t)freed_len >= store->max_extent_end ||
                (cur_prealloc > store->max_extent_end &&
                 (cur_prealloc - store->max_extent_end) >= kLiveTailShrinkMin))) {
      const uint64_t live_tail = kv_compute_live_tail_locked(store);
      if (live_tail < store->write_head) {
        store->write_head = live_tail;
      }
      if (live_tail < store->max_extent_end) {
        store->max_extent_end = live_tail;
      }
      if (live_tail < UINT64_MAX) {
        kv_free_extents_invalidate_range_locked(store, live_tail,
                                                UINT64_MAX - live_tail);
      }
      const uint64_t eff_target =
          (live_tail > reuse_floor) ? live_tail : reuse_floor;
      if (cur_prealloc > eff_target &&
          (cur_prealloc - eff_target) >= kLiveTailShrinkMin) {
        should_truncate = 1;
        cached_target_tail = eff_target;
      }
    }
  }
  kv_seqlock_write_end(store);
  if (should_truncate && pthread_mutex_trylock(&store->prealloc_mu) == 0) {
    /* Fast path: trylock avoided unlocking/relocking mu and a second O(N) live-tail scan. */
    if (mf_blockio_truncate_to(store->write_bio[0], cached_target_tail) == 0) {
      store->stat_truncate_calls++;
      __atomic_store_n(&store->seg_preallocated_bytes, cached_target_tail,
                       __ATOMIC_RELEASE);
      if (store->write_head > cached_target_tail) {
        store->write_head = cached_target_tail;
      }
      if (store->max_extent_end > cached_target_tail) {
        store->max_extent_end = cached_target_tail;
      }
      if (cached_target_tail == 0ULL) {
        store->seg_was_tail_truncated = 0U;
        store->free_slot_hint = 0U;
        store->ring_cursor = 0ULL;
        store->last_write_end = 0ULL;
        kv_free_extents_clear_locked(store);
      } else {
        if (store->ring_cursor > cached_target_tail) {
          store->ring_cursor = cached_target_tail;
        }
        store->seg_was_tail_truncated =
            (cached_target_tail < kEmptyTruncMin) ? 1U : 0U;
        kv_free_extents_invalidate_range_locked(store, cached_target_tail,
                                                UINT64_MAX - cached_target_tail);
      }
    }
    pthread_mutex_unlock(&store->mu);
    pthread_mutex_unlock(&store->prealloc_mu);
    return MF_KV_OK;
  }
  pthread_mutex_unlock(&store->mu);
  if (should_truncate) {
    /* Contended fallback preserving STRICT global lock order: prealloc_mu -> mu. */
    pthread_mutex_lock(&store->prealloc_mu);
    pthread_mutex_lock(&store->mu);
    kv_seqlock_write_begin(store);
    const int no_active_reads = !kv_any_read_active_locked(store);
    kv_seqlock_write_end(store);
    if (store->ephemeral_no_crc && !store->read_only_active &&
        !kv_any_write_active_locked(store) && no_active_reads &&
        store->write_bio[0] != NULL) {
      const uint64_t cur_prealloc =
          __atomic_load_n(&store->seg_preallocated_bytes, __ATOMIC_ACQUIRE);
      const uint64_t reuse_floor = store->ephemeral_reuse_floor_bytes;
      int do_trunc = 0;
      uint64_t target_tail = 0ULL;
      if (store->entry_count == 0U) {
        const uint64_t empty_target = reuse_floor;
        if (cur_prealloc > empty_target &&
            ((empty_target == 0ULL &&
              (cur_prealloc >= kEmptyTruncMin || store->seg_was_tail_truncated)) ||
             (empty_target > 0ULL &&
              (cur_prealloc - empty_target) >= kLiveTailShrinkMin))) {
          do_trunc = 1;
          target_tail = empty_target;
        }
      } else if (store->ephemeral_tail_truncate &&
                 store->live_bytes <= kLiveTailMaxBytes) {
        const uint64_t live_tail = kv_compute_live_tail_locked(store);
        const uint64_t eff_target =
            (live_tail > reuse_floor) ? live_tail : reuse_floor;
        if (cur_prealloc > eff_target &&
            (cur_prealloc - eff_target) >= kLiveTailShrinkMin) {
          do_trunc = 1;
          target_tail = eff_target;
        }
      }
      if (do_trunc &&
          mf_blockio_truncate_to(store->write_bio[0], target_tail) == 0) {
        store->stat_truncate_calls++;
        __atomic_store_n(&store->seg_preallocated_bytes, target_tail,
                         __ATOMIC_RELEASE);
        if (store->write_head > target_tail) {
          store->write_head = target_tail;
        }
        if (store->max_extent_end > target_tail) {
          store->max_extent_end = target_tail;
        }
        if (target_tail == 0ULL) {
          store->seg_was_tail_truncated = 0U;
          store->free_slot_hint = 0U;
          store->ring_cursor = 0ULL;
          store->last_write_end = 0ULL;
          kv_free_extents_clear_locked(store);
        } else {
          if (store->ring_cursor > target_tail) {
            store->ring_cursor = target_tail;
          }
          store->seg_was_tail_truncated =
              (target_tail < kEmptyTruncMin) ? 1U : 0U;
          kv_free_extents_invalidate_range_locked(store, target_tail,
                                                  UINT64_MAX - target_tail);
        }
      }
    }
    pthread_mutex_unlock(&store->mu);
    pthread_mutex_unlock(&store->prealloc_mu);
  }
  return MF_KV_OK;
}

void mf_kvstore_set_ephemeral_reuse_floor(mf_kvstore_t* store,
                                          uint64_t floor_bytes) {
  if (store == NULL || !store->ephemeral_no_crc) return;
  pthread_mutex_lock(&store->mu);
  uint64_t aligned = align_down_u64(floor_bytes, MF_KVSTORE_ALIGN);
  const uint64_t max_floor = align_down_u64(store->segment_cap_bytes / 2ULL,
                                            MF_KVSTORE_ALIGN);
  if (aligned > max_floor) aligned = max_floor;
  __atomic_store_n(&store->ephemeral_reuse_floor_bytes, aligned,
                   __ATOMIC_RELEASE);
  pthread_mutex_unlock(&store->mu);
}

void mf_kvstore_trim_empty(mf_kvstore_t* store) {
  if (store == NULL || !store->ephemeral_no_crc) return;
  pthread_mutex_lock(&store->prealloc_mu);
  pthread_mutex_lock(&store->mu);
  kv_seqlock_write_begin(store);
  const int no_active_reads = !kv_any_read_active_locked(store);
  kv_seqlock_write_end(store);
  if (!store->read_only_active && store->entry_count == 0U &&
      !kv_any_write_active_locked(store) && no_active_reads &&
      store->write_bio[0] != NULL) {
    const uint64_t cur_prealloc =
        __atomic_load_n(&store->seg_preallocated_bytes, __ATOMIC_ACQUIRE);
    if (cur_prealloc > 0ULL &&
        mf_blockio_truncate_to(store->write_bio[0], 0ULL) == 0) {
      __atomic_store_n(&store->seg_preallocated_bytes, 0ULL, __ATOMIC_RELEASE);
      store->write_head = 0ULL;
      store->max_extent_end = 0ULL;
      store->ring_cursor = 0ULL;
      store->last_write_end = 0ULL;
      store->seg_was_tail_truncated = 0U;
      store->free_slot_hint = 0U;
      kv_free_extents_clear_locked(store);
    }
  }
  pthread_mutex_unlock(&store->mu);
  pthread_mutex_unlock(&store->prealloc_mu);
}

int mf_kvstore_flush_index(mf_kvstore_t* store) {
  if (store == NULL) return MF_KV_ERR_INVALID_ARG;
  if (store->ephemeral_no_crc) return MF_KV_OK;
  for (uint32_t w = 0U; w < MF_KVSTORE_WRITE_LANES; ++w) {
    pthread_mutex_lock(&store->write_io_mu[w].mu);
  }
  pthread_mutex_lock(&store->mu);
  int rc = flush_index_locked(store);
  pthread_mutex_unlock(&store->mu);
  for (uint32_t w = MF_KVSTORE_WRITE_LANES; w > 0U; --w) {
    pthread_mutex_unlock(&store->write_io_mu[w - 1U].mu);
  }
  return rc;
}

int mf_kvstore_hotpool_pin(mf_kvstore_t* store, const mf_kv_key_v1* key,
                           uint32_t byte_len, uint32_t slot_id) {
  if (store == NULL || key == NULL) return MF_KV_ERR_INVALID_ARG;
  pthread_mutex_lock(&store->mu);
  int idx = find_entry_locked(store, key);
  if (idx < 0) {
    pthread_mutex_unlock(&store->mu);
    return MF_KV_ERR_NOT_FOUND;
  }
  mf_kv_index_entry_t* e = &store->entries[idx];
  uint64_t budget = store->config.hot_pool_bytes;
  if (!e->hot_resident) {
    if (budget > 0 && store->hotpool_used_bytes + byte_len > budget) {
      pthread_mutex_unlock(&store->mu);
      return MF_KV_ERR_QUOTA;
    }
    kv_seqlock_write_begin(store);
    __atomic_store_n(&e->hot_resident, 1U, __ATOMIC_RELAXED);
    __atomic_store_n(&e->hot_byte_len, byte_len, __ATOMIC_RELAXED);
    __atomic_store_n(&e->hot_slot_id, slot_id, __ATOMIC_RELAXED);
    store->hotpool_used_bytes += byte_len;
    store->hotpool_resident_count++;
  } else {
    kv_seqlock_write_begin(store);
    __atomic_store_n(&e->hot_slot_id, slot_id, __ATOMIC_RELAXED);
  }
  __atomic_store_n(&e->last_access_ns, next_lru_seq(store), __ATOMIC_RELAXED);
  kv_seqlock_write_end(store);
  pthread_mutex_unlock(&store->mu);
  return MF_KV_OK;
}

int mf_kvstore_hotpool_unpin(mf_kvstore_t* store, const mf_kv_key_v1* key) {
  if (store == NULL || key == NULL) return MF_KV_ERR_INVALID_ARG;
  pthread_mutex_lock(&store->mu);
  int idx = find_entry_locked(store, key);
  if (idx < 0) {
    pthread_mutex_unlock(&store->mu);
    return MF_KV_ERR_NOT_FOUND;
  }
  mf_kv_index_entry_t* e = &store->entries[idx];
  if (e->hot_resident) {
    kv_seqlock_write_begin(store);
    if (store->hotpool_used_bytes >= e->hot_byte_len) {
      store->hotpool_used_bytes -= e->hot_byte_len;
    } else {
      store->hotpool_used_bytes = 0;
    }
    if (store->hotpool_resident_count > 0) store->hotpool_resident_count--;
    __atomic_store_n(&e->hot_resident, 0U, __ATOMIC_RELAXED);
    __atomic_store_n(&e->hot_slot_id, 0U, __ATOMIC_RELAXED);
    __atomic_store_n(&e->hot_byte_len, 0U, __ATOMIC_RELAXED);
    kv_seqlock_write_end(store);
  }
  pthread_mutex_unlock(&store->mu);
  return MF_KV_OK;
}

int mf_kvstore_hotpool_lookup(const mf_kvstore_t* store,
                              const mf_kv_key_v1* key, uint32_t* out_slot_id) {
  if (store == NULL || key == NULL) return 0;
  mf_kvstore_t* mut = (mf_kvstore_t*)store;
  const uint32_t hash_val = kv_key_hash32(key);
  const uint32_t mask = mut->hash_cap - 1U;
  const uint32_t max_entries = mut->max_entries;

  for (int attempt = 0; attempt < 8; ++attempt) {
    const uint64_t seq0 = kv_seqlock_read_begin(mut);
    if ((seq0 & 1ULL) != 0ULL) {
      kv_cpu_relax();
      continue;
    }
    if (atomic_load_explicit(&mut->entry_count_atomic, memory_order_relaxed) == 0U) {
      if (kv_seqlock_read_retry(mut, seq0)) continue;
      return 0;
    }
    int found = 0;
    uint32_t hot_slot = 0U;
    mf_kv_index_entry_t snap;
    memset(&snap, 0, sizeof(snap));
    uint32_t b = hash_val & mask;
    int dirty = 0;
    for (uint32_t probe = 0U; probe < mut->hash_cap; ++probe) {
      if (probe >= 16U &&
          atomic_load_explicit(&mut->idx_seq, memory_order_relaxed) != seq0) {
        dirty = 1;
        break;
      }
      const int32_t slot = __atomic_load_n(&mut->hash_slots[b], __ATOMIC_RELAXED);
      if (slot < 0) break;
      if ((uint32_t)slot >= max_entries) {
        dirty = 1;
        break;
      }
      kv_entry_load_relaxed(&mut->entries[slot], &snap);
      if (snap.occupied && kv_key_equal(&snap.key, key)) {
        if (snap.hot_resident) {
          found = 1;
          hot_slot = snap.hot_slot_id;
        }
        break;
      }
      b = (b + 1U) & mask;
    }
    if (dirty || kv_seqlock_read_retry(mut, seq0)) continue;
    if (found && out_slot_id != NULL) {
      *out_slot_id = hot_slot;
    }
    return found;
  }

  pthread_mutex_lock(&mut->mu);
  int idx = find_entry_locked(mut, key);
  int found = 0;
  if (idx >= 0 && mut->entries[idx].hot_resident) {
    if (out_slot_id != NULL) *out_slot_id = mut->entries[idx].hot_slot_id;
    found = 1;
  }
  pthread_mutex_unlock(&mut->mu);
  return found;
}

void mf_kvstore_get_stats(const mf_kvstore_t* store,
                          mf_kvstore_stats_t* out_stats) {
  if (store == NULL || out_stats == NULL) return;
  mf_kvstore_t* mut = (mf_kvstore_t*)store;
  pthread_mutex_lock(&mut->mu);
  memset(out_stats, 0, sizeof(*out_stats));
  out_stats->entry_count = mut->entry_count;
  out_stats->live_bytes = mut->live_bytes;
  out_stats->segment_cap_bytes = mut->segment_cap_bytes;
  out_stats->disk_quota_bytes = mut->disk_quota_bytes;
  out_stats->daily_write_budget_bytes = mut->daily_write_budget_bytes;
  out_stats->bytes_written_today = mut->bytes_written_today;
  out_stats->bytes_read_total =
      atomic_load_explicit(&mut->bytes_read_total, memory_order_relaxed);
  out_stats->hit_count =
      atomic_load_explicit(&mut->hit_count, memory_order_relaxed);
  out_stats->miss_count =
      atomic_load_explicit(&mut->miss_count, memory_order_relaxed);
  out_stats->put_count =
      atomic_load_explicit(&mut->put_count, memory_order_relaxed);
  out_stats->eviction_count =
      atomic_load_explicit(&mut->eviction_count, memory_order_relaxed);
  out_stats->hotpool_budget_bytes = mut->config.hot_pool_bytes;
  out_stats->hotpool_used_bytes = mut->hotpool_used_bytes;
  out_stats->hotpool_resident_count = mut->hotpool_resident_count;
  out_stats->read_only_active = mut->read_only_active;
  out_stats->tbw_budget_tripped = mut->tbw_budget_tripped;
  pthread_mutex_unlock(&mut->mu);
}

void mf_kvstore_get_extent_stats(const mf_kvstore_t* store,
                                 mf_kvstore_extent_stats_t* out_stats) {
  if (store == NULL || out_stats == NULL) return;
  mf_kvstore_t* mut = (mf_kvstore_t*)store;
  pthread_mutex_lock(&mut->mu);
  memset(out_stats, 0, sizeof(*out_stats));
  out_stats->peak_seg_prealloc_bytes =
      atomic_load_explicit(&mut->stat_peak_seg_prealloc_bytes, memory_order_relaxed);
  out_stats->prealloc_calls =
      atomic_load_explicit(&mut->stat_prealloc_calls, memory_order_relaxed);
  out_stats->prealloc_bytes_total =
      atomic_load_explicit(&mut->stat_prealloc_bytes_total, memory_order_relaxed);
  out_stats->peak_write_head_bytes = mut->stat_peak_write_head_bytes;
  out_stats->peak_max_extent_end_bytes = mut->stat_peak_max_extent_end_bytes;
  out_stats->peak_live_bytes = mut->stat_peak_live_bytes;
  out_stats->bytes_written_total = mut->stat_bytes_written_total;
  out_stats->lba_recycled_bytes = mut->stat_lba_recycled_bytes;
  out_stats->put_reuse_exact = mut->stat_put_reuse_exact;
  out_stats->put_reuse_shrink = mut->stat_put_reuse_shrink;
  out_stats->put_reuse_grow = mut->stat_put_reuse_grow;
  out_stats->put_reuse_free_extent = mut->stat_put_reuse_free_extent;
  out_stats->put_append_new = mut->stat_put_append_new;
  out_stats->free_extent_splits = mut->stat_free_extent_splits;
  out_stats->truncate_calls = mut->stat_truncate_calls;
  out_stats->seq_writes = mut->stat_seq_writes;
  out_stats->rand_jumps = mut->stat_rand_jumps;
  out_stats->peak_free_extent_count = mut->stat_peak_free_extent_count;
  out_stats->current_free_extent_count = mut->free_extent_count;
  pthread_mutex_unlock(&mut->mu);
}

int mf_kvstore_is_ephemeral(const mf_kvstore_t* store) {
  return (store != NULL && store->ephemeral_no_crc != 0U) ? 1 : 0;
}

const mf_nvme_optimal_config_v1* mf_kvstore_get_config(
    const mf_kvstore_t* store) {
  return (store != NULL) ? &store->config : NULL;
}

const mf_nvme_selfcheck_report_v1* mf_kvstore_get_selfcheck_report(
    const mf_kvstore_t* store) {
  return (store != NULL) ? &store->report : NULL;
}
