#define _GNU_SOURCE

#include "metaflux/transports/blockio.h"
#include "metaflux/os/linux/uring.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct {
  uint32_t total;
  uint32_t next_submit;
  uint32_t inflight;
  uint32_t completed;
  uint32_t op;
  uint64_t deadline_ns;
  uint64_t* start_ns;
  uint32_t  start_cap;
  int       active;
} mf_wave_state_t;

#define MF_BLOCKIO_MAX_REG_BUFS 64U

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
  int sticky_fault;
  mf_nvme_optimal_config_v1 cfg;
  mf_os_uring_t* read_ring;
  mf_os_uring_t* write_ring;
  mf_wave_state_t wave;
  mf_blockio_stats_v1 stats;
};

static void mark_remaining_status(mf_kv_status_v1* results, uint32_t from, uint32_t to,
                                  mf_kv_io_code_t code, int32_t err) {
  for (uint32_t i = from; i < to; ++i) {
    if (results[i].code == MF_KV_IO_PENDING || results[i].code == MF_KV_IO_NOT_COMPLETED) {
      results[i].code = (uint32_t)code;
      results[i].os_errno = err;
    }
  }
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
  free(io->wave.start_ns);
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

static int submit_uring_wave(mf_blockio_t* io, const mf_kv_batch_v1* batch) {
  const int is_write = (io->wave.op == MF_KV_IO_WRITE);
  mf_os_uring_t* ring = (is_write && io->write_ring) ? io->write_ring : io->read_ring;
  int fixed_file = (is_write && io->write_ring) ? io->write_fixed_file : io->read_fixed_file;
  uint32_t qd = is_write ? io->write_qd : io->read_qd;
  if (qd == 0U) qd = 1U;

  mf_os_uring_op_t uop_plain = is_write ? MF_OS_URING_OP_WRITE : MF_OS_URING_OP_READ;
  mf_os_uring_op_t uop_fixed = is_write ? MF_OS_URING_OP_WRITE_FIXED : MF_OS_URING_OP_READ_FIXED;
  uint32_t sqe_flags = (fixed_file ? MF_OS_URING_SQE_FIXED_FILE : 0U) |
                       ((is_write && io->cfg.write_ioprio_low) ? MF_OS_URING_SQE_LOW_IOPRIO : 0U);
  int fd_arg = fixed_file ? 0 : io->fd;
  const uint64_t wave_start_ns = mf_os_monotonic_ns();

  uint32_t enqueued = 0U;
  while (io->wave.next_submit < io->wave.total && io->wave.inflight < qd) {
    uint32_t idx = io->wave.next_submit;
    const mf_kv_chunk_req_v1* req = &batch->items[idx];
    if (!req->buffer || req->byte_len == 0U) {
      batch->results[idx].code = MF_KV_IO_DEVICE_ERROR;
      batch->results[idx].os_errno = EINVAL;
      io->wave.next_submit++;
      io->wave.completed++;
      io->stats.io_errors++;
      continue;
    }
    uint16_t buf_idx = 0U;
    mf_os_uring_op_t uop =
        find_fixed_buf_index(io, req->buffer, req->byte_len, &buf_idx)
            ? uop_fixed
            : uop_plain;
    int rc = mf_os_uring_prep_rw(ring, uop, fd_arg, req->buffer, req->byte_len,
                                 req->file_offset, buf_idx, sqe_flags, (uint64_t)idx);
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
    io->wave.start_ns[idx] = wave_start_ns;
    io->wave.next_submit++;
    io->wave.inflight++;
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
  if (io->wave.active) {
    return -EBUSY;
  }
  uint32_t count = *batch->count_ptr;
  if (count == 0U) {
    return 0;
  }
  if (!batch->items) {
    return -EINVAL;
  }
  uint32_t init_n = (count < batch->capacity) ? count : batch->capacity;
  for (uint32_t i = 0U; i < init_n; ++i) {
    memset(&batch->results[i], 0, sizeof(batch->results[i]));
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

  if (count > io->wave.start_cap) {
    uint64_t* p = (uint64_t*)realloc(io->wave.start_ns, sizeof(uint64_t) * count);
    if (!p) {
      return -ENOMEM;
    }
    io->wave.start_ns = p;
    io->wave.start_cap = count;
  }
  io->wave.total = count;
  io->wave.next_submit = 0U;
  io->wave.inflight = 0U;
  io->wave.completed = 0U;
  io->wave.op = batch->op;
  io->wave.deadline_ns = batch->deadline_ns;
  io->wave.active = 1;

  if (io->using_uring) {
    int rc = submit_uring_wave(io, batch);
    if (rc != 0) {
      mark_remaining_status(batch->results, 0U, count, MF_KV_IO_TRANSPORT_ERROR, -rc);
      io->wave.active = 0;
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
  if (!io->wave.active) {
    return 0;
  }

  int overall_rc = 0;
  const int is_write = (io->wave.op == MF_KV_IO_WRITE);

  if (!io->using_uring) {
    /* Synchronous pread/pwrite fallback honoring deadline_ns & per-request status. */
    for (uint32_t i = 0U; i < io->wave.total; ++i) {
      if (io->wave.deadline_ns > 0ULL && mf_os_monotonic_ns() > io->wave.deadline_ns) {
        io->sticky_fault = 1;
        io->stats.sticky_fault = 1U;
        io->stats.fault_count++;
        mark_remaining_status(batch->results, i, io->wave.total, MF_KV_IO_TRANSPORT_ERROR, ETIMEDOUT);
        overall_rc = -ETIMEDOUT;
        break;
      }
      const mf_kv_chunk_req_v1* req = &batch->items[i];
      uint64_t t0 = mf_os_monotonic_ns();
      ssize_t n = is_write ? pwrite(io->fd, req->buffer, req->byte_len, (off_t)req->file_offset)
                           : pread(io->fd, req->buffer, req->byte_len, (off_t)req->file_offset);
      uint64_t dt_us = (mf_os_monotonic_ns() - t0) / 1000ULL;
      if (n == (ssize_t)req->byte_len) {
        batch->results[i].code = MF_KV_IO_SUCCESS;
        batch->results[i].bytes_transferred = (uint32_t)n;
        batch->results[i].latency_us = (uint32_t)dt_us;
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
    io->wave.active = 0;
    return overall_rc;
  }

  mf_os_uring_t* ring = (is_write && io->write_ring) ? io->write_ring : io->read_ring;
  mf_os_uring_cqe_t cqes[64];
  uint32_t ok_idx[64];
  uint32_t ok_len[64];
  const uint32_t ring_qd = is_write ? io->write_qd : io->read_qd;
  const uint32_t low_water = (ring_qd > 2U) ? (ring_qd >> 1U) : 1U;

  while (io->wave.completed < io->wave.total) {
    if (io->wave.deadline_ns > 0ULL && mf_os_monotonic_ns() > io->wave.deadline_ns) {
      io->sticky_fault = 1;
      io->stats.sticky_fault = 1U;
      io->stats.fault_count++;
      mark_remaining_status(batch->results, 0U, io->wave.total, MF_KV_IO_TRANSPORT_ERROR, ETIMEDOUT);
      overall_rc = -ETIMEDOUT;
      break;
    }
    if (io->wave.next_submit < io->wave.total &&
        (io->wave.inflight == 0U || io->wave.inflight <= low_water)) {
      int rc = submit_uring_wave(io, batch);
      if (rc != 0) {
        mark_remaining_status(batch->results, 0U, io->wave.total, MF_KV_IO_TRANSPORT_ERROR, -rc);
        overall_rc = rc;
        break;
      }
      if (io->wave.inflight == 0U) {
        break;
      }
    }
    uint32_t got = mf_os_uring_drain_cq(ring, cqes, 64U);
    if (got == 0U) {
      uint32_t min_wait = 1U;
      if (on_complete == NULL) {
        if (io->wave.deadline_ns == 0ULL &&
            io->wave.next_submit == io->wave.total &&
            io->wave.inflight > 1U) {
          min_wait = (io->wave.inflight <= 64U) ? io->wave.inflight : 64U;
        }
      } else if (io->wave.deadline_ns == 0ULL) {
        if (io->wave.inflight >= 16U) {
          min_wait = 8U;
        } else if (io->wave.inflight >= 4U) {
          min_wait = 2U;
        }
      }
      int rc = mf_os_uring_submit_and_wait(ring, min_wait);
      if (rc < 0) {
        io->sticky_fault = 1;
        io->stats.sticky_fault = 1U;
        io->stats.fault_count++;
        mark_remaining_status(batch->results, 0U, io->wave.total, MF_KV_IO_TRANSPORT_ERROR, -rc);
        overall_rc = rc;
        break;
      }
      got = mf_os_uring_drain_cq(ring, cqes, 64U);
    }
    uint64_t now = mf_os_monotonic_ns();
    uint32_t ok_n = 0U;
    for (uint32_t i = 0U; i < got; ++i) {
      uint32_t idx = (uint32_t)cqes[i].user_data;
      if (idx >= io->wave.total) {
        io->sticky_fault = 1;
        io->stats.sticky_fault = 1U;
        overall_rc = -EPROTO;
        continue;
      }
      const mf_kv_chunk_req_v1* req = &batch->items[idx];
      if (cqes[i].res == (int32_t)req->byte_len) {
        batch->results[idx].code = MF_KV_IO_SUCCESS;
        batch->results[idx].os_errno = 0;
        batch->results[idx].bytes_transferred = (uint32_t)cqes[i].res;
        batch->results[idx].latency_us = (uint32_t)((now - io->wave.start_ns[idx]) / 1000ULL);
        if (is_write) { io->stats.write_ops++; io->stats.write_bytes += (uint64_t)cqes[i].res; }
        else          { io->stats.read_ops++;  io->stats.read_bytes += (uint64_t)cqes[i].res; }
        if (on_complete != NULL) {
          ok_idx[ok_n] = idx;
          ok_len[ok_n] = (uint32_t)cqes[i].res;
          ok_n++;
        }
      } else {
        int err = (cqes[i].res < 0) ? -cqes[i].res : EIO;
        batch->results[idx].code = MF_KV_IO_DEVICE_ERROR;
        batch->results[idx].os_errno = err;
        io->stats.io_errors++;
        if (overall_rc == 0) overall_rc = -err;
      }
      if (io->wave.inflight > 0U) io->wave.inflight--;
      io->wave.completed++;
    }
    if (io->wave.next_submit < io->wave.total && !io->sticky_fault) {
      int sub_rc = submit_uring_wave(io, batch);
      if (sub_rc != 0) {
        mark_remaining_status(batch->results, 0U, io->wave.total, MF_KV_IO_TRANSPORT_ERROR, -sub_rc);
        overall_rc = sub_rc;
        break;
      }
    }
    if (on_complete != NULL) {
      for (uint32_t k = 0U; k < ok_n; ++k) {
        on_complete(ok_idx[k], ok_len[k], cb_ctx);
      }
    }
  }

  io->wave.active = 0;
  return overall_rc;
}

int mf_blockio_finish(mf_blockio_t* io, const mf_kv_batch_v1* batch) {
  return mf_blockio_finish_cb(io, batch, NULL, NULL);
}

int mf_blockio_rw_sync(mf_blockio_t* io, mf_kv_io_op_t op, uint64_t file_offset,
                       void* aligned_buf, uint32_t byte_len, uint64_t timeout_ns) {
  uint32_t count = 1U;
  mf_kv_chunk_req_v1 req = {file_offset, aligned_buf, byte_len, 0U, 1ULL};
  mf_kv_status_v1 st;
  memset(&st, 0, sizeof(st));
  mf_kv_batch_v1 b = {
      &req,
      &count,
      1U,
      (uint32_t)op,
      &st,
      timeout_ns ? (mf_os_monotonic_ns() + timeout_ns) : 0ULL,
  };
  int rc = mf_blockio_submit(io, &b);
  if (rc != 0) return rc;
  rc = mf_blockio_finish(io, &b);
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
