#define _GNU_SOURCE

#include "metaflux/storage/blockio/blockio.h"
#include "metaflux/os/async_io.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define MF_BLOCKIO_MAX_REG_BUFS 64U
#define MF_BLOCKIO_MAX_WAVES 8U
/* Coarse clock guard band: CLOCK_MONOTONIC_COARSE lags CLOCK_MONOTONIC by at most
 * one kernel tick (1-4 ms). Outside 20 ms of deadline_ns, coarse check proves the
 * deadline cannot have expired without incurring an HPET CLOCK_MONOTONIC stall. */
#define MF_BLOCKIO_COARSE_GUARD_NS (20ULL * 1000ULL * 1000ULL)
#define MF_BLOCKIO_COARSE_TIMEOUT_MIN_NS (100ULL * 1000ULL * 1000ULL)

static inline uint64_t blockio_coarse_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC_COARSE, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline int blockio_deadline_expired(uint64_t deadline_ns) {
  if (deadline_ns == 0ULL) {
    return 0;
  }
  const uint64_t cnow = blockio_coarse_ns();
  if (deadline_ns > cnow && (deadline_ns - cnow) > MF_BLOCKIO_COARSE_GUARD_NS) {
    return 0;
  }
  return (mf_os_monotonic_ns() > deadline_ns) ? 1 : 0;
}

typedef struct {
  const mf_kv_batch_v1* batch;
  uint32_t total;
  uint32_t next_submit;
  uint32_t inflight;
  uint32_t completed;
  uint32_t op;
  uint64_t deadline_ns;
  uint64_t* start_ns;
  uint8_t*  cb_done;
  uint32_t  start_cap;
  int       active;
  int       overall_rc;
} mf_wave_state_t;

struct mf_blockio_t {
  int fd;
  int used_direct;
  int using_uring;
  int read_fixed_file;
  int write_fixed_file;
  int fixed_buffers_active;
  uint32_t reg_buf_count;
  uintptr_t reg_buf_base[MF_BLOCKIO_MAX_REG_BUFS];
  size_t reg_buf_len[MF_BLOCKIO_MAX_REG_BUFS];
  uint32_t read_qd;
  uint32_t write_qd;
  uint32_t ring_inflight_read;
  uint32_t ring_inflight_write;
  int sticky_fault;
  int precise_latency;
  uint32_t active_wave_count;
  mf_nvme_optimal_config_v1 cfg;
  mf_os_uring_t* read_ring;
  mf_os_uring_t* write_ring;
  mf_wave_state_t waves[MF_BLOCKIO_MAX_WAVES];
  mf_blockio_stats_v1 stats;
};

static inline uint64_t blockio_latency_now_ns(const mf_blockio_t* io) {
  return io->precise_latency ? mf_os_monotonic_ns() : blockio_coarse_ns();
}

static inline uint32_t blockio_elapsed_us(uint64_t start_ns, uint64_t now_ns) {
  return (now_ns > start_ns) ? (uint32_t)((now_ns - start_ns) / 1000ULL) : 0U;
}

static void mark_remaining_status(mf_kv_status_v1* results, uint32_t from, uint32_t to,
                                  mf_kv_io_code_t code, int32_t err) {
  for (uint32_t i = from; i < to; ++i) {
    if (results[i].code == MF_KV_IO_PENDING || results[i].code == MF_KV_IO_NOT_COMPLETED) {
      results[i].code = (uint32_t)code;
      results[i].os_errno = err;
    }
  }
}

static int find_active_wave(const mf_blockio_t* io, const mf_kv_batch_v1* batch) {
  if (io->active_wave_count == 0U) {
    return -1;
  }
  for (uint32_t w = 0U; w < MF_BLOCKIO_MAX_WAVES; ++w) {
    if (io->waves[w].active && io->waves[w].batch == batch) {
      return (int)w;
    }
  }
  return -1;
}

static inline int wave_uses_write_ring(const mf_blockio_t* io, const mf_wave_state_t* w) {
  return (w->op == MF_KV_IO_WRITE && io->write_ring != NULL) ? 1 : 0;
}

int mf_blockio_open(const char* file_path, uint64_t initial_bytes,
                    const mf_nvme_optimal_config_v1* optimal_cfg,
                    mf_blockio_t** out_io) {
  if (!file_path || !optimal_cfg || !out_io) {
    return -EINVAL;
  }
  *out_io = NULL;

  mf_blockio_t* io = (mf_blockio_t*)calloc(1U, sizeof(*io));
  if (!io) {
    return -ENOMEM;
  }
  io->fd = -1;
  io->cfg = *optimal_cfg;
  io->read_qd = optimal_cfg->read_qd ? optimal_cfg->read_qd : 16U;
  io->write_qd = optimal_cfg->write_qd ? optimal_cfg->write_qd : 4U;
  {
    const char* precise_env = getenv("METAFLUX_BLOCKIO_PRECISE_LATENCY");
    io->precise_latency = (precise_env != NULL && precise_env[0] == '1') ? 1 : 0;
  }

  int create_rw = (optimal_cfg->health_state != MF_NVME_HEALTH_READ_ONLY_ONLY);
  int fd = -1, used_direct = 0;
  int rc;
  if (optimal_cfg->use_o_direct) {
    rc = mf_os_open_direct(file_path, create_rw, &fd, &used_direct);
  } else {
    int flags = (create_rw ? (O_RDWR | O_CREAT) : O_RDONLY) | O_CLOEXEC;
    fd = open(file_path, flags, 0600);
    rc = (fd < 0) ? -errno : 0;
  }
  if (rc != 0) {
    free(io);
    return rc;
  }
  io->fd = fd;
  io->used_direct = used_direct;

  if (create_rw && initial_bytes > 0ULL) {
    rc = mf_os_preallocate(fd, initial_bytes);
    if (rc != 0) {
      mf_blockio_close(io);
      return rc;
    }
  }

  if (optimal_cfg->io_engine == MF_NVME_ENGINE_IO_URING) {
    uint32_t rflags = (optimal_cfg->use_sqpoll ? MF_OS_URING_FLAG_SQPOLL
                                               : MF_OS_URING_FLAG_COOP_TASKRUN) |
                      (optimal_cfg->use_iopoll ? MF_OS_URING_FLAG_IOPOLL : 0U);
    if (mf_os_uring_create(io->read_qd < 8U ? 8U : io->read_qd, rflags, 500U, &io->read_ring) != 0) {
      /* Fallback cleanly to standard non-polled io_uring */
      (void)mf_os_uring_create(io->read_qd < 8U ? 8U : io->read_qd,
                               MF_OS_URING_FLAG_COOP_TASKRUN, 0U, &io->read_ring);
    }
    if (create_rw && io->read_ring) {
      (void)mf_os_uring_create(io->write_qd < 8U ? 8U : io->write_qd,
                               MF_OS_URING_FLAG_COOP_TASKRUN, 0U, &io->write_ring);
    }
    if (io->read_ring) {
      io->using_uring = 1;
      io->read_fixed_file = (mf_os_uring_register_files(io->read_ring, &io->fd, 1U) == 0);
      if (io->write_ring) {
        io->write_fixed_file = (mf_os_uring_register_files(io->write_ring, &io->fd, 1U) == 0);
      }
    }
  }

  io->stats.using_io_uring = io->using_uring ? 1U : 0U;
  io->stats.using_o_direct = io->used_direct ? 1U : 0U;
  *out_io = io;
  return 0;
}

void mf_blockio_close(mf_blockio_t* io) {
  if (!io) {
    return;
  }
  for (uint32_t w = 0U; w < MF_BLOCKIO_MAX_WAVES; ++w) {
    free(io->waves[w].start_ns);
    free(io->waves[w].cb_done);
  }
  mf_os_uring_destroy(io->write_ring);
  mf_os_uring_destroy(io->read_ring);
  if (io->fd >= 0) {
    close(io->fd);
  }
  free(io);
}

int mf_blockio_register_buffers(mf_blockio_t* io, void* const* bases,
                                const size_t* lengths, uint32_t count) {
  if (!io || !bases || !lengths || count == 0U) {
    return -EINVAL;
  }
  if (!io->using_uring || !io->cfg.use_fixed_buffers || io->cfg.fixed_buffer_budget_bytes == 0U) {
    return -EOPNOTSUPP;
  }
  uint64_t total = 0ULL;
  for (uint32_t i = 0U; i < count; ++i) {
    total += (uint64_t)lengths[i];
  }
  if (total > (uint64_t)io->cfg.fixed_buffer_budget_bytes) {
    return -ENOMEM; /* Respect calibrated RLIMIT_MEMLOCK ceiling before hitting kernel ENOMEM */
  }
  int rc = mf_os_uring_register_buffers(io->read_ring, bases, lengths, count);
  if (rc == 0 && io->write_ring) {
    (void)mf_os_uring_register_buffers(io->write_ring, bases, lengths, count);
  }
  if (rc == 0) {
    io->fixed_buffers_active = 1;
    io->stats.using_fixed_buffers = 1U;
    uint32_t save_n = (count <= MF_BLOCKIO_MAX_REG_BUFS) ? count : MF_BLOCKIO_MAX_REG_BUFS;
    io->reg_buf_count = save_n;
    for (uint32_t i = 0U; i < save_n; ++i) {
      io->reg_buf_base[i] = (uintptr_t)bases[i];
      io->reg_buf_len[i] = lengths[i];
    }
  }
  return rc;
}

int mf_blockio_preallocate(mf_blockio_t* io, uint64_t total_bytes) {
  if (!io || io->fd < 0 || total_bytes == 0ULL) {
    return -EINVAL;
  }
  return mf_os_preallocate(io->fd, total_bytes);
}

int mf_blockio_preallocate_range(mf_blockio_t* io, uint64_t offset, uint64_t len) {
  if (!io || io->fd < 0 || len == 0ULL) {
    return -EINVAL;
  }
  return mf_os_preallocate_range(io->fd, offset, len);
}

int mf_blockio_truncate_to(mf_blockio_t* io, uint64_t byte_len) {
  if (!io || io->fd < 0) {
    return -EINVAL;
  }
  if (io->cfg.health_state == MF_NVME_HEALTH_READ_ONLY_ONLY) {
    return -EROFS;
  }
  return mf_os_truncate(io->fd, byte_len);
}

int mf_blockio_truncate_zero(mf_blockio_t* io) {
  return mf_blockio_truncate_to(io, 0ULL);
}

int mf_blockio_punch_hole(mf_blockio_t* io, uint64_t offset, uint64_t len) {
  if (!io || io->fd < 0 || len == 0ULL) {
    return -EINVAL;
  }
  if (io->cfg.health_state == MF_NVME_HEALTH_READ_ONLY_ONLY) {
    return -EROFS;
  }
  return mf_os_punch_hole(io->fd, offset, len);
}

static int find_fixed_buf_index(const mf_blockio_t* io, const void* buf, uint32_t len,
                                uint16_t* out_idx) {
  if (!io->fixed_buffers_active || io->reg_buf_count == 0U) {
    return 0;
  }
  const uintptr_t addr = (uintptr_t)buf;
  for (uint32_t i = 0U; i < io->reg_buf_count; ++i) {
    const uintptr_t base = io->reg_buf_base[i];
    if (addr >= base && (size_t)(addr - base) + (size_t)len <= io->reg_buf_len[i]) {
      *out_idx = (uint16_t)i;
      return 1;
    }
  }
  return 0;
}

static int submit_uring_wave(mf_blockio_t* io, uint32_t wslot) {
  mf_wave_state_t* w = &io->waves[wslot];
  const mf_kv_batch_v1* batch = w->batch;
  const int is_write = (w->op == MF_KV_IO_WRITE);
  const int use_wring = wave_uses_write_ring(io, w);
  mf_os_uring_t* ring = use_wring ? io->write_ring : io->read_ring;
  uint32_t* ring_inf = use_wring ? &io->ring_inflight_write : &io->ring_inflight_read;
  int fixed_file = use_wring ? io->write_fixed_file : io->read_fixed_file;
  uint32_t qd = use_wring ? io->write_qd : io->read_qd;
  if (qd == 0U) qd = 1U;

  mf_os_uring_op_t uop_plain = is_write ? MF_OS_URING_OP_WRITE : MF_OS_URING_OP_READ;
  mf_os_uring_op_t uop_fixed = is_write ? MF_OS_URING_OP_WRITE_FIXED : MF_OS_URING_OP_READ_FIXED;
  uint32_t sqe_flags = (fixed_file ? MF_OS_URING_SQE_FIXED_FILE : 0U) |
                       ((is_write && io->cfg.write_ioprio_low) ? MF_OS_URING_SQE_LOW_IOPRIO : 0U);
  int fd_arg = fixed_file ? 0 : io->fd;
  const uint64_t wave_start_ns = blockio_latency_now_ns(io);

  uint32_t enqueued = 0U;
  while (w->next_submit < w->total && (*ring_inf) < qd) {
    uint32_t idx = w->next_submit;
    const mf_kv_chunk_req_v1* req = &batch->items[idx];
    if (!req->buffer || req->byte_len == 0U) {
      batch->results[idx].code = MF_KV_IO_DEVICE_ERROR;
      batch->results[idx].os_errno = EINVAL;
      w->next_submit++;
      w->completed++;
      io->stats.io_errors++;
      if (w->overall_rc == 0) w->overall_rc = -EINVAL;
      continue;
    }
    uint16_t buf_idx = 0U;
    mf_os_uring_op_t uop =
        find_fixed_buf_index(io, req->buffer, req->byte_len, &buf_idx)
            ? uop_fixed
            : uop_plain;
    const uint64_t udata = ((uint64_t)wslot << 32) | (uint64_t)idx;
    int rc = mf_os_uring_prep_rw(ring, uop, fd_arg, req->buffer, req->byte_len,
                                 req->file_offset, buf_idx, sqe_flags, udata);
    if (rc == -ENOSPC) {
      break;
    }
    if (rc != 0) {
      io->sticky_fault = 1;
      io->stats.sticky_fault = 1U;
      io->stats.fault_count++;
      return rc;
    }
    batch->results[idx].code = MF_KV_IO_PENDING;
    batch->results[idx].user_tag = req->user_tag;
    w->start_ns[idx] = wave_start_ns;
    w->next_submit++;
    w->inflight++;
    (*ring_inf)++;
    ++enqueued;
  }

  if (enqueued > 0U) {
    int rc = mf_os_uring_submit_and_wait(ring, 0U);
    if (rc < 0) {
      io->sticky_fault = 1;
      io->stats.sticky_fault = 1U;
      io->stats.fault_count++;
      return rc;
    }
  }
  return 0;
}

int mf_blockio_submit(mf_blockio_t* io, const mf_kv_batch_v1* batch) {
  if (!io || !batch || !batch->count_ptr || !batch->results) {
    return -EINVAL;
  }
  if (find_active_wave(io, batch) >= 0) {
    return -EBUSY;
  }
  uint32_t count = *batch->count_ptr;
  if (count == 0U) {
    return 0;
  }
  if (!batch->items) {
    return -EINVAL;
  }
  int free_slot = -1;
  for (uint32_t w = 0U; w < MF_BLOCKIO_MAX_WAVES; ++w) {
    if (!io->waves[w].active) {
      free_slot = (int)w;
      break;
    }
  }
  if (free_slot < 0) {
    return -EBUSY;
  }

  uint32_t init_n = (count < batch->capacity) ? count : batch->capacity;
  if (init_n > 0U) {
    memset(batch->results, 0, sizeof(batch->results[0]) * (size_t)init_n);
  }
  for (uint32_t i = 0U; i < init_n; ++i) {
    batch->results[i].code = MF_KV_IO_NOT_COMPLETED;
    batch->results[i].user_tag = batch->items[i].user_tag;
  }
  if (count > batch->capacity) {
    return -EINVAL;
  }
  if (io->sticky_fault) {
    mark_remaining_status(batch->results, 0U, count, MF_KV_IO_TRANSPORT_ERROR, EIO);
    return -EIO;
  }
  if (batch->op == MF_KV_IO_WRITE &&
      io->cfg.health_state == MF_NVME_HEALTH_READ_ONLY_ONLY) {
    mark_remaining_status(batch->results, 0U, count, MF_KV_IO_DEVICE_ERROR, EROFS);
    return -EROFS;
  }

  mf_wave_state_t* w = &io->waves[free_slot];
  if (count > w->start_cap) {
    uint64_t* p = (uint64_t*)realloc(w->start_ns, sizeof(uint64_t) * count);
    if (!p) {
      return -ENOMEM;
    }
    w->start_ns = p;
    uint8_t* cb = (uint8_t*)realloc(w->cb_done, sizeof(uint8_t) * count);
    if (!cb) {
      return -ENOMEM;
    }
    w->cb_done = cb;
    w->start_cap = count;
  }
  memset(w->cb_done, 0, sizeof(uint8_t) * count);
  w->batch = batch;
  w->total = count;
  w->next_submit = 0U;
  w->inflight = 0U;
  w->completed = 0U;
  w->op = batch->op;
  w->deadline_ns = batch->deadline_ns;
  w->overall_rc = 0;
  w->active = 1;
  io->active_wave_count++;

  if (io->using_uring) {
    int rc = submit_uring_wave(io, (uint32_t)free_slot);
    if (rc != 0) {
      mark_remaining_status(batch->results, 0U, count, MF_KV_IO_TRANSPORT_ERROR, -rc);
      w->active = 0;
      w->batch = NULL;
      if (io->active_wave_count > 0U) io->active_wave_count--;
      return rc;
    }
  }
  return 0;
}

int mf_blockio_finish_cb(mf_blockio_t* io, const mf_kv_batch_v1* batch,
                         mf_blockio_complete_fn on_complete, void* cb_ctx) {
  if (!io || !batch || !batch->results) {
    return -EINVAL;
  }
  const int target = find_active_wave(io, batch);
  if (target < 0) {
    return 0;
  }
  mf_wave_state_t* w = &io->waves[target];
  const int is_write = (w->op == MF_KV_IO_WRITE);

  if (!io->using_uring) {
    /* Synchronous pread/pwrite fallback honoring deadline_ns & per-request status. */
    int overall_rc = w->overall_rc;
    for (uint32_t i = 0U; i < w->total; ++i) {
      if (blockio_deadline_expired(w->deadline_ns)) {
        io->sticky_fault = 1;
        io->stats.sticky_fault = 1U;
        io->stats.fault_count++;
        mark_remaining_status(batch->results, i, w->total, MF_KV_IO_TRANSPORT_ERROR, ETIMEDOUT);
        overall_rc = -ETIMEDOUT;
        break;
      }
      const mf_kv_chunk_req_v1* req = &batch->items[i];
      uint64_t t0 = blockio_latency_now_ns(io);
      ssize_t n = is_write ? pwrite(io->fd, req->buffer, req->byte_len, (off_t)req->file_offset)
                           : pread(io->fd, req->buffer, req->byte_len, (off_t)req->file_offset);
      uint32_t dt_us = blockio_elapsed_us(t0, blockio_latency_now_ns(io));
      if (n == (ssize_t)req->byte_len) {
        batch->results[i].code = MF_KV_IO_SUCCESS;
        batch->results[i].bytes_transferred = (uint32_t)n;
        batch->results[i].latency_us = dt_us;
        if (is_write) { io->stats.write_ops++; io->stats.write_bytes += (uint64_t)n; }
        else          { io->stats.read_ops++;  io->stats.read_bytes += (uint64_t)n; }
        if (on_complete != NULL) {
          on_complete(i, (uint32_t)n, cb_ctx);
        }
      } else {
        int err = (n < 0) ? errno : EIO;
        batch->results[i].code = MF_KV_IO_DEVICE_ERROR;
        batch->results[i].os_errno = err;
        io->stats.io_errors++;
        overall_rc = -err;
      }
    }
    w->active = 0;
    w->batch = NULL;
    if (io->active_wave_count > 0U) io->active_wave_count--;
    return overall_rc;
  }

  /* Fire on_complete for any items of this wave that completed early while an
   * earlier overlapping wave was draining CQEs on the shared io_uring ring. */
  if (on_complete != NULL && w->completed > 0U) {
    for (uint32_t i = 0U; i < w->total; ++i) {
      if (!w->cb_done[i] && batch->results[i].code == MF_KV_IO_SUCCESS) {
        w->cb_done[i] = 1U;
        on_complete(i, batch->results[i].bytes_transferred, cb_ctx);
      }
    }
  }

  const int use_wring = wave_uses_write_ring(io, w);
  mf_os_uring_t* ring = use_wring ? io->write_ring : io->read_ring;
  uint32_t* ring_inf = use_wring ? &io->ring_inflight_write : &io->ring_inflight_read;
  mf_os_uring_cqe_t cqes[64];
  uint32_t ok_idx[64];
  uint32_t ok_len[64];
  const uint32_t ring_qd = use_wring ? io->write_qd : io->read_qd;
  const uint32_t low_water = (ring_qd > 2U) ? (ring_qd >> 1U) : 1U;

  while (w->completed < w->total) {
    if (blockio_deadline_expired(w->deadline_ns)) {
      io->sticky_fault = 1;
      io->stats.sticky_fault = 1U;
      io->stats.fault_count++;
      mark_remaining_status(batch->results, 0U, w->total, MF_KV_IO_TRANSPORT_ERROR, ETIMEDOUT);
      w->overall_rc = -ETIMEDOUT;
      break;
    }
    if (w->next_submit < w->total &&
        ((*ring_inf) == 0U || (*ring_inf) <= low_water || w->inflight == 0U)) {
      int rc = submit_uring_wave(io, (uint32_t)target);
      if (rc != 0) {
        mark_remaining_status(batch->results, 0U, w->total, MF_KV_IO_TRANSPORT_ERROR, -rc);
        w->overall_rc = rc;
        break;
      }
      if (w->inflight == 0U && (*ring_inf) == 0U) {
        break;
      }
    }
    uint32_t got = mf_os_uring_drain_cq(ring, cqes, 64U);
    if (got == 0U) {
      uint32_t min_wait = 1U;
      if (on_complete == NULL) {
        if (w->deadline_ns == 0ULL &&
            w->next_submit == w->total &&
            w->inflight > 1U) {
          min_wait = (w->inflight <= 64U) ? w->inflight : 64U;
        }
      } else if (w->deadline_ns == 0ULL) {
        min_wait = (w->inflight > 32U) ? 2U : 1U;
      }
      if ((*ring_inf) > 0U && min_wait > (*ring_inf)) {
        min_wait = *ring_inf;
      }
      int rc = mf_os_uring_submit_and_wait(ring, min_wait);
      if (rc < 0) {
        io->sticky_fault = 1;
        io->stats.sticky_fault = 1U;
        io->stats.fault_count++;
        mark_remaining_status(batch->results, 0U, w->total, MF_KV_IO_TRANSPORT_ERROR, -rc);
        w->overall_rc = rc;
        break;
      }
      got = mf_os_uring_drain_cq(ring, cqes, 64U);
    }
    uint64_t now = blockio_latency_now_ns(io);
    uint32_t ok_n = 0U;
    for (uint32_t i = 0U; i < got; ++i) {
      const uint32_t ws = (uint32_t)(cqes[i].user_data >> 32);
      const uint32_t idx = (uint32_t)(cqes[i].user_data & 0xFFFFFFFFULL);
      if (ws >= MF_BLOCKIO_MAX_WAVES || !io->waves[ws].active || idx >= io->waves[ws].total) {
        io->sticky_fault = 1;
        io->stats.sticky_fault = 1U;
        if (w->overall_rc == 0) w->overall_rc = -EPROTO;
        continue;
      }
      mf_wave_state_t* cw = &io->waves[ws];
      const mf_kv_batch_v1* cbatch = cw->batch;
      const int cw_is_write = (cw->op == MF_KV_IO_WRITE);
      const mf_kv_chunk_req_v1* req = &cbatch->items[idx];
      if (cqes[i].res == (int32_t)req->byte_len) {
        cbatch->results[idx].code = MF_KV_IO_SUCCESS;
        cbatch->results[idx].os_errno = 0;
        cbatch->results[idx].bytes_transferred = (uint32_t)cqes[i].res;
        cbatch->results[idx].latency_us = blockio_elapsed_us(cw->start_ns[idx], now);
        if (cw_is_write) { io->stats.write_ops++; io->stats.write_bytes += (uint64_t)cqes[i].res; }
        else             { io->stats.read_ops++;  io->stats.read_bytes += (uint64_t)cqes[i].res; }
        if (ws == (uint32_t)target && on_complete != NULL) {
          cw->cb_done[idx] = 1U;
          ok_idx[ok_n] = idx;
          ok_len[ok_n] = (uint32_t)cqes[i].res;
          ok_n++;
        }
      } else {
        int err = (cqes[i].res < 0) ? -cqes[i].res : EIO;
        cbatch->results[idx].code = MF_KV_IO_DEVICE_ERROR;
        cbatch->results[idx].os_errno = err;
        io->stats.io_errors++;
        if (cw->overall_rc == 0) cw->overall_rc = -err;
      }
      if (cw->inflight > 0U) cw->inflight--;
      if ((*ring_inf) > 0U) (*ring_inf)--;
      cw->completed++;
    }
    if (!io->sticky_fault) {
      if (w->next_submit < w->total) {
        int sub_rc = submit_uring_wave(io, (uint32_t)target);
        if (sub_rc != 0) {
          mark_remaining_status(batch->results, 0U, w->total, MF_KV_IO_TRANSPORT_ERROR, -sub_rc);
          w->overall_rc = sub_rc;
          break;
        }
      }
      /* Keep overlapping waves on the same ring topped up so the NVMe device never drains to QD=0. */
      if (io->active_wave_count > 1U) {
        for (uint32_t ow = 0U; ow < MF_BLOCKIO_MAX_WAVES && (*ring_inf) < ring_qd; ++ow) {
          if (ow == (uint32_t)target || !io->waves[ow].active) continue;
          if (wave_uses_write_ring(io, &io->waves[ow]) != use_wring) continue;
          if (io->waves[ow].next_submit < io->waves[ow].total) {
            (void)submit_uring_wave(io, ow);
          }
        }
      }
    }
    if (on_complete != NULL) {
      for (uint32_t k = 0U; k < ok_n; ++k) {
        on_complete(ok_idx[k], ok_len[k], cb_ctx);
      }
    }
  }

  const int final_rc = w->overall_rc;
  w->active = 0;
  w->batch = NULL;
  if (io->active_wave_count > 0U) io->active_wave_count--;
  return final_rc;
}

int mf_blockio_finish(mf_blockio_t* io, const mf_kv_batch_v1* batch) {
  return mf_blockio_finish_cb(io, batch, NULL, NULL);
}

int mf_blockio_exec_sync(mf_blockio_t* io, const mf_kv_batch_v1* batch) {
  if (!io || !batch || !batch->count_ptr || !batch->results) {
    return -EINVAL;
  }
  const uint32_t count = *batch->count_ptr;
  if (count == 0U) {
    return 0;
  }
  if (!batch->items) {
    return -EINVAL;
  }
  if (find_active_wave(io, batch) >= 0) {
    return -EBUSY;
  }

  const int is_write = (batch->op == MF_KV_IO_WRITE);
  const int use_wring = (is_write && io->write_ring != NULL) ? 1 : 0;
  mf_os_uring_t* ring = use_wring ? io->write_ring : io->read_ring;
  const uint32_t ring_inf = use_wring ? io->ring_inflight_write : io->ring_inflight_read;
  uint32_t qd = use_wring ? io->write_qd : io->read_qd;
  if (qd == 0U) qd = 1U;

  if (!io->using_uring || !ring || count > qd || ring_inf != 0U ||
      mf_os_uring_sq_space_left(ring) < count) {
    int rc = mf_blockio_submit(io, batch);
    if (rc != 0) return rc;
    return mf_blockio_finish(io, batch);
  }

  const uint32_t init_n = (count < batch->capacity) ? count : batch->capacity;
  if (init_n > 0U) {
    memset(batch->results, 0, sizeof(batch->results[0]) * (size_t)init_n);
  }
  for (uint32_t i = 0U; i < init_n; ++i) {
    batch->results[i].code = MF_KV_IO_NOT_COMPLETED;
    batch->results[i].user_tag = batch->items[i].user_tag;
  }
  if (count > batch->capacity) {
    return -EINVAL;
  }
  if (io->sticky_fault) {
    mark_remaining_status(batch->results, 0U, count, MF_KV_IO_TRANSPORT_ERROR, EIO);
    return -EIO;
  }
  if (is_write && io->cfg.health_state == MF_NVME_HEALTH_READ_ONLY_ONLY) {
    mark_remaining_status(batch->results, 0U, count, MF_KV_IO_DEVICE_ERROR, EROFS);
    return -EROFS;
  }
  if (blockio_deadline_expired(batch->deadline_ns)) {
    io->sticky_fault = 1;
    io->stats.sticky_fault = 1U;
    io->stats.fault_count++;
    mark_remaining_status(batch->results, 0U, count, MF_KV_IO_TRANSPORT_ERROR, ETIMEDOUT);
    return -ETIMEDOUT;
  }

  const int fixed_file = use_wring ? io->write_fixed_file : io->read_fixed_file;
  const mf_os_uring_op_t uop_plain = is_write ? MF_OS_URING_OP_WRITE : MF_OS_URING_OP_READ;
  const mf_os_uring_op_t uop_fixed =
      is_write ? MF_OS_URING_OP_WRITE_FIXED : MF_OS_URING_OP_READ_FIXED;
  const uint32_t sqe_flags =
      (fixed_file ? MF_OS_URING_SQE_FIXED_FILE : 0U) |
      ((is_write && io->cfg.write_ioprio_low) ? MF_OS_URING_SQE_LOW_IOPRIO : 0U);
  const int fd_arg = fixed_file ? 0 : io->fd;
  const uint64_t start_ns = blockio_latency_now_ns(io);

  int overall_rc = 0;
  uint32_t enqueued = 0U;
  for (uint32_t idx = 0U; idx < count; ++idx) {
    const mf_kv_chunk_req_v1* req = &batch->items[idx];
    if (!req->buffer || req->byte_len == 0U) {
      batch->results[idx].code = MF_KV_IO_DEVICE_ERROR;
      batch->results[idx].os_errno = EINVAL;
      io->stats.io_errors++;
      if (overall_rc == 0) overall_rc = -EINVAL;
      continue;
    }
    uint16_t buf_idx = 0U;
    const mf_os_uring_op_t uop =
        find_fixed_buf_index(io, req->buffer, req->byte_len, &buf_idx) ? uop_fixed : uop_plain;
    int rc = mf_os_uring_prep_rw(ring, uop, fd_arg, req->buffer, req->byte_len, req->file_offset,
                                 buf_idx, sqe_flags, (uint64_t)idx);
    if (rc != 0) {
      io->sticky_fault = 1;
      io->stats.sticky_fault = 1U;
      io->stats.fault_count++;
      mark_remaining_status(batch->results, 0U, count, MF_KV_IO_TRANSPORT_ERROR, -rc);
      return rc;
    }
    batch->results[idx].code = MF_KV_IO_PENDING;
    batch->results[idx].user_tag = req->user_tag;
    enqueued++;
  }
  if (enqueued == 0U) {
    return overall_rc;
  }

  uint32_t remaining = enqueued;
  int first_enter = 1;
  mf_os_uring_cqe_t cqes[64];
  while (remaining > 0U) {
    if (!first_enter && blockio_deadline_expired(batch->deadline_ns)) {
      io->sticky_fault = 1;
      io->stats.sticky_fault = 1U;
      io->stats.fault_count++;
      mark_remaining_status(batch->results, 0U, count, MF_KV_IO_TRANSPORT_ERROR, ETIMEDOUT);
      return -ETIMEDOUT;
    }
    first_enter = 0;
    int rc = mf_os_uring_submit_and_wait(ring, remaining);
    if (rc < 0) {
      io->sticky_fault = 1;
      io->stats.sticky_fault = 1U;
      io->stats.fault_count++;
      mark_remaining_status(batch->results, 0U, count, MF_KV_IO_TRANSPORT_ERROR, -rc);
      return rc;
    }
    for (;;) {
      const uint32_t got = mf_os_uring_drain_cq(ring, cqes, 64U);
      if (got == 0U) {
        break;
      }
      const uint64_t now = blockio_latency_now_ns(io);
      const uint32_t lat_us = blockio_elapsed_us(start_ns, now);
      for (uint32_t i = 0U; i < got; ++i) {
        const uint32_t idx = (uint32_t)(cqes[i].user_data & 0xFFFFFFFFULL);
        if (idx >= count) {
          io->sticky_fault = 1;
          io->stats.sticky_fault = 1U;
          io->stats.fault_count++;
          mark_remaining_status(batch->results, 0U, count, MF_KV_IO_TRANSPORT_ERROR, EPROTO);
          return -EPROTO;
        }
        const mf_kv_chunk_req_v1* req = &batch->items[idx];
        if (cqes[i].res == (int32_t)req->byte_len) {
          batch->results[idx].code = MF_KV_IO_SUCCESS;
          batch->results[idx].os_errno = 0;
          batch->results[idx].bytes_transferred = (uint32_t)cqes[i].res;
          batch->results[idx].latency_us = lat_us;
          if (is_write) {
            io->stats.write_ops++;
            io->stats.write_bytes += (uint64_t)cqes[i].res;
          } else {
            io->stats.read_ops++;
            io->stats.read_bytes += (uint64_t)cqes[i].res;
          }
        } else {
          const int err = (cqes[i].res < 0) ? -cqes[i].res : EIO;
          batch->results[idx].code = MF_KV_IO_DEVICE_ERROR;
          batch->results[idx].os_errno = err;
          io->stats.io_errors++;
          if (overall_rc == 0) overall_rc = -err;
        }
        if (remaining > 0U) {
          remaining--;
        }
      }
      if (remaining == 0U) {
        break;
      }
    }
  }
  return overall_rc;
}

int mf_blockio_rw_sync(mf_blockio_t* io, mf_kv_io_op_t op, uint64_t file_offset,
                       void* aligned_buf, uint32_t byte_len, uint64_t timeout_ns) {
  uint32_t count = 1U;
  mf_kv_chunk_req_v1 req = {file_offset, aligned_buf, byte_len, 0U, 1ULL};
  mf_kv_status_v1 st;
  uint64_t deadline = 0ULL;
  if (timeout_ns > 0ULL) {
    deadline = ((timeout_ns >= MF_BLOCKIO_COARSE_TIMEOUT_MIN_NS)
                    ? blockio_coarse_ns()
                    : mf_os_monotonic_ns()) +
               timeout_ns;
  }
  mf_kv_batch_v1 b = {
      &req,
      &count,
      1U,
      (uint32_t)op,
      &st,
      deadline,
  };
  int rc = mf_blockio_exec_sync(io, &b);
  if (rc != 0) return rc;
  return (st.code == MF_KV_IO_SUCCESS) ? 0 : (st.os_errno ? -st.os_errno : -EIO);
}

int mf_blockio_fdatasync(mf_blockio_t* io) {
  if (!io || io->fd < 0) return -EINVAL;
  return (fdatasync(io->fd) == 0) ? 0 : -errno;
}

bool mf_blockio_is_faulted(const mf_blockio_t* io) {
  return io ? (io->sticky_fault != 0) : true;
}

void mf_blockio_get_stats(const mf_blockio_t* io, mf_blockio_stats_v1* out_stats) {
  if (!io || !out_stats) return;
  *out_stats = io->stats;
}

const mf_nvme_optimal_config_v1* mf_blockio_config(const mf_blockio_t* io) {
  return io ? &io->cfg : NULL;
}
