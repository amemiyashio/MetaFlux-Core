#ifndef METAFLUX_TRANSPORTS_BLOCKIO_H
#define METAFLUX_TRANSPORTS_BLOCKIO_H

/*
 * MetaFlux Transport Layer — Dual-Ring Async Block I/O Engine (pure C17).
 *
 * Consumes an mf_nvme_optimal_config_v1 directly from the NVMe self-check
 * pipeline and executes two-stage submit/finish chunk batches with:
 *   - Dedicated read and low-ioprio write io_uring rings (or pread/pwrite fallback)
 *   - Fixed-buffer registration strictly capped to fixed_buffer_budget_bytes
 *   - Per-request 64-byte isolated mf_kv_status_v1 + wave deadline + sticky fault
 */

#include "metaflux/contracts/storage/storage.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mf_blockio_stats_v1 {
  uint64_t read_ops;
  uint64_t write_ops;
  uint64_t read_bytes;
  uint64_t write_bytes;
  uint64_t io_errors;
  uint64_t fault_count;
  uint32_t sticky_fault;
  uint32_t using_io_uring;
  uint32_t using_o_direct;
  uint32_t using_fixed_buffers;
} mf_blockio_stats_v1;

typedef struct mf_blockio_t mf_blockio_t;

/* Open a backing file (preallocating initial_bytes if > 0) configured by optimal_cfg. */
int  mf_blockio_open(const char* file_path, uint64_t initial_bytes,
                     const mf_nvme_optimal_config_v1* optimal_cfg,
                     mf_blockio_t** out_io);
void mf_blockio_close(mf_blockio_t* io);

/* Optional: register caller-owned aligned buffers (capped by optimal_cfg->fixed_buffer_budget_bytes). */
int mf_blockio_register_buffers(mf_blockio_t* io, void* const* bases,
                                const size_t* lengths, uint32_t count);

/* Grow backing file to at least total_bytes with contiguous extent preallocation. */
int mf_blockio_preallocate(mf_blockio_t* io, uint64_t total_bytes);

/* Incrementally preallocate extent range [offset, offset + len) without rescanning from 0. */
int mf_blockio_preallocate_range(mf_blockio_t* io, uint64_t offset, uint64_t len);

/* Truncate backing file to exact byte_len (caller must ensure zero active I/O >= byte_len). */
int mf_blockio_truncate_to(mf_blockio_t* io, uint64_t byte_len);

/* Truncate backing file to 0 bytes (caller must ensure zero active I/O on the store). */
int mf_blockio_truncate_zero(mf_blockio_t* io);

/* Deallocate backing blocks in [offset, offset + len) while keeping file size unchanged. */
int mf_blockio_punch_hole(mf_blockio_t* io, uint64_t offset, uint64_t len);

/* Optional per-item completion callback fired as each chunk succeeds inside mf_blockio_finish_cb. */
typedef void (*mf_blockio_complete_fn)(uint32_t item_idx, uint32_t bytes_transferred, void* ctx);

/* Two-stage IoBatch-style execution:
 *   1. mf_blockio_submit: validates batch, reads *batch->count_ptr, submits first wave.
 *   2. mf_blockio_finish: completes first wave and drains any remaining waves up to deadline. */
int mf_blockio_submit(mf_blockio_t* io, const mf_kv_batch_v1* batch);
int mf_blockio_finish(mf_blockio_t* io, const mf_kv_batch_v1* batch);
int mf_blockio_finish_cb(mf_blockio_t* io, const mf_kv_batch_v1* batch,
                         mf_blockio_complete_fn on_complete, void* cb_ctx);

/* Synchronous batch execution: when count <= ring queue depth and no overlapping wave
 * is active on the ring, preps all SQEs and submits+waits in 1 io_uring_enter syscall;
 * falls back to mf_blockio_submit + mf_blockio_finish otherwise. */
int mf_blockio_exec_sync(mf_blockio_t* io, const mf_kv_batch_v1* batch);

/* Convenience synchronous single-chunk read/write helper. */
int mf_blockio_rw_sync(mf_blockio_t* io, mf_kv_io_op_t op, uint64_t file_offset,
                       void* aligned_buf, uint32_t byte_len, uint64_t timeout_ns);

int  mf_blockio_fdatasync(mf_blockio_t* io);
bool mf_blockio_is_faulted(const mf_blockio_t* io);
void mf_blockio_get_stats(const mf_blockio_t* io, mf_blockio_stats_v1* out_stats);
const mf_nvme_optimal_config_v1* mf_blockio_config(const mf_blockio_t* io);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_TRANSPORTS_BLOCKIO_H */
