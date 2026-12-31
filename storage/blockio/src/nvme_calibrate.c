#define _GNU_SOURCE

#include "metaflux/storage/blockio/nvme_selfcheck.h"
#include "metaflux/os/async_io.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int cmp_u32(const void* a, const void* b) {
  uint32_t x = *(const uint32_t*)a;
  uint32_t y = *(const uint32_t*)b;
  return (x < y) ? -1 : (x > y ? 1 : 0);
}

static int run_point_uring(int fd, uint64_t file_bytes, uint32_t bs, uint32_t qd,
                           int is_write, int is_seq, int try_fixed, int try_sqpoll,
                           uint64_t max_duration_ns, uint32_t max_ops,
                           mf_nvme_calib_point_v1* out_pt) {
  if (qd == 0U || bs == 0U || file_bytes < (uint64_t)bs) {
    return -EINVAL;
  }
  uint64_t nblocks = file_bytes / (uint64_t)bs;
  if (is_seq && (uint64_t)max_ops > nblocks) {
    max_ops = (uint32_t)nblocks;
  }
  if (max_ops == 0U) {
    max_ops = 1U;
  }

  uint32_t rflags = try_sqpoll ? MF_OS_URING_FLAG_SQPOLL : 0U;
  mf_os_uring_t* ring = NULL;
  int rc = mf_os_uring_create(qd < 8U ? 8U : qd, rflags, 200U, &ring);
  if (rc != 0 && try_sqpoll) {
    try_sqpoll = 0;
    rc = mf_os_uring_create(qd < 8U ? 8U : qd, 0U, 0U, &ring);
  }
  if (rc != 0) {
    return rc;
  }
  int fixed_file = (mf_os_uring_register_files(ring, &fd, 1U) == 0);

  size_t buf_bytes = (size_t)bs * (size_t)qd;
  uint8_t* buf = (uint8_t*)mf_os_aligned_alloc(4096U, buf_bytes);
  uint32_t* lat_us = (uint32_t*)malloc(sizeof(uint32_t) * max_ops);
  uint64_t* start_ns = (uint64_t*)calloc(qd, sizeof(uint64_t));
  uint32_t* free_slots = (uint32_t*)malloc(sizeof(uint32_t) * qd);
  mf_os_uring_cqe_t* cqes = (mf_os_uring_cqe_t*)malloc(sizeof(*cqes) * qd);
  if (!buf || !lat_us || !start_ns || !free_slots || !cqes) {
    free(cqes); free(free_slots); free(start_ns); free(lat_us);
    mf_os_aligned_free(buf);
    mf_os_uring_destroy(ring);
    return -ENOMEM;
  }
  if (is_write) {
    memset(buf, 0x5A, buf_bytes);
  }

  int fixed_buf = 0;
  if (try_fixed) {
    void* base = buf;
    size_t len = buf_bytes;
    if (mf_os_uring_register_buffers(ring, &base, &len, 1U) == 0) {
      fixed_buf = 1;
    }
  }

  for (uint32_t i = 0U; i < qd; ++i) {
    free_slots[i] = i;
  }
  uint32_t nfree = qd;
  uint32_t submitted = 0U, completed = 0U;
  uint64_t rng = UINT64_C(0x9e3779b97f4a7c15) ^ ((uint64_t)bs << 16U) ^ qd;
  uint64_t seq = 0ULL;

  mf_os_uring_op_t op = fixed_buf
                            ? (is_write ? MF_OS_URING_OP_WRITE_FIXED : MF_OS_URING_OP_READ_FIXED)
                            : (is_write ? MF_OS_URING_OP_WRITE : MF_OS_URING_OP_READ);
  uint32_t sqe_flags = (fixed_file ? MF_OS_URING_SQE_FIXED_FILE : 0U) |
                       (is_write ? MF_OS_URING_SQE_LOW_IOPRIO : 0U);
  int fd_arg = fixed_file ? 0 : fd;

  const uint64_t t0 = mf_os_monotonic_ns();
  const uint64_t deadline = t0 + max_duration_ns;
  int stop_submitting = 0;
  int io_err = 0;

  while (completed < submitted || (!stop_submitting && submitted < max_ops)) {
    uint64_t now = mf_os_monotonic_ns();
    if (!stop_submitting && completed >= qd && now >= deadline) {
      stop_submitting = 1;
    }
    while (!stop_submitting && nfree > 0U && submitted < max_ops) {
      uint32_t slot = free_slots[--nfree];
      uint64_t blk;
      if (is_seq) {
        blk = (seq++) % nblocks;
      } else {
        rng ^= rng << 13U;
        rng ^= rng >> 7U;
        rng ^= rng << 17U;
        blk = rng % nblocks;
      }
      rc = mf_os_uring_prep_rw(ring, op, fd_arg, buf + (size_t)slot * bs, bs,
                               blk * (uint64_t)bs, 0U, sqe_flags, (uint64_t)slot);
      if (rc != 0) {
        free_slots[nfree++] = slot;
        break;
      }
      start_ns[slot] = mf_os_monotonic_ns();
      ++submitted;
    }
    if (completed == submitted) {
      break;
    }
    rc = mf_os_uring_submit_and_wait(ring, 1U);
    if (rc < 0) {
      io_err = rc;
      break;
    }
    uint32_t got = mf_os_uring_drain_cq(ring, cqes, qd);
    uint64_t done_ns = mf_os_monotonic_ns();
    for (uint32_t i = 0U; i < got; ++i) {
      if (cqes[i].res != (int32_t)bs) {
        io_err = (cqes[i].res < 0) ? cqes[i].res : -EIO;
        stop_submitting = 1;
      }
      uint32_t slot = (uint32_t)cqes[i].user_data;
      if (completed < max_ops) {
        uint64_t dt = (done_ns >= start_ns[slot]) ? (done_ns - start_ns[slot]) : 0ULL;
        lat_us[completed] = (uint32_t)(dt / 1000ULL);
      }
      ++completed;
      if (slot < qd) {
        free_slots[nfree++] = slot;
      }
    }
  }

  uint64_t elapsed_ns = mf_os_monotonic_ns() - t0;
  if (io_err == 0 && completed > 0U && elapsed_ns > 0ULL) {
    qsort(lat_us, completed, sizeof(uint32_t), cmp_u32);
    double secs = (double)elapsed_ns / 1e9;
    memset(out_pt, 0, sizeof(*out_pt));
    out_pt->block_bytes = bs;
    out_pt->queue_depth = qd;
    out_pt->is_write = is_write ? 1U : 0U;
    out_pt->flags = (fixed_buf ? MF_NVME_CALIB_FLAG_FIXED_BUF : 0U) |
                    (try_sqpoll ? MF_NVME_CALIB_FLAG_SQPOLL : 0U) |
                    (is_seq ? MF_NVME_CALIB_FLAG_SEQ : 0U);
    out_pt->iops = (uint32_t)((double)completed / secs);
    out_pt->bw_mbps = (uint32_t)(((double)completed * (double)bs) / secs / 1e6);
    out_pt->p50_us = lat_us[completed / 2U];
    out_pt->p99_us = lat_us[(completed * 99U) / 100U];
  }

  free(cqes);
  free(free_slots);
  free(start_ns);
  free(lat_us);
  mf_os_aligned_free(buf);
  mf_os_uring_destroy(ring);
  return io_err;
}

static void probe_gpu_odirect(const mf_nvme_probe_opts_t* opts, int fd,
                              mf_nvme_device_info_v1* inout_info) {
  if (!opts || !opts->gpu_buf_alloc || !opts->gpu_buf_free || fd < 0) {
    return;
  }
  const size_t bytes = 65536U;
  void* gpu_buf = NULL;
  if (opts->gpu_buf_alloc(opts->gpu_buf_ctx, bytes, &gpu_buf) != 0 || !gpu_buf) {
    return;
  }
  inout_info->direct_gpu_dma_probed = 1U;
  inout_info->direct_gpu_dma_ok = 0U;
  if ((((uintptr_t)gpu_buf) & 4095U) == 0U) {
    memset(gpu_buf, 0xA5, bytes);
    ssize_t w = pwrite(fd, gpu_buf, bytes, 0);
    memset(gpu_buf, 0x00, bytes);
    ssize_t r = pread(fd, gpu_buf, bytes, 0);
    if (w == (ssize_t)bytes && r == (ssize_t)bytes &&
        ((const uint8_t*)gpu_buf)[0] == 0xA5U &&
        ((const uint8_t*)gpu_buf)[bytes - 1U] == 0xA5U) {
      inout_info->direct_gpu_dma_ok = 1U;
    }
  }
  opts->gpu_buf_free(opts->gpu_buf_ctx, gpu_buf, bytes);
}

int mf_nvme_run_calibration(const mf_nvme_probe_opts_t* opts,
                            mf_nvme_device_info_v1* inout_info,
                            mf_nvme_calib_metrics_v1* out_metrics) {
  if (!opts || !opts->target_dir || !inout_info || !out_metrics) {
    return -EINVAL;
  }
  memset(out_metrics, 0, sizeof(*out_metrics));
  out_metrics->struct_size = (uint32_t)sizeof(*out_metrics);
  out_metrics->schema_version = MF_KVTIER_SCHEMA_VERSION;
  out_metrics->rw_interference_p99_x100 = 100U;

  const uint64_t t_start = mf_os_monotonic_ns();
  uint32_t file_mb = opts->calib_file_mb ? opts->calib_file_mb : (opts->quick_mode ? 32U : 64U);
  if (file_mb < 16U) file_mb = 16U;
  if (file_mb > 128U) file_mb = 128U; /* Hard cap: never burn >128 MiB per calibration */
  uint64_t file_bytes = (uint64_t)file_mb * 1024ULL * 1024ULL;

  char path[640];
  snprintf(path, sizeof(path), "%s/.mf_nvme_calib_%ld.dat", opts->target_dir, (long)getpid());
  int fd = -1, used_direct = 0;
  int rc = mf_os_open_direct(path, 1, &fd, &used_direct);
  if (rc != 0) {
    return rc;
  }
  inout_info->o_direct_supported = used_direct ? 1U : 0U;

  rc = mf_os_preallocate(fd, file_bytes);
  if (rc != 0) {
    close(fd);
    unlink(path);
    return rc;
  }

  /* 1. Seed the probe file sequentially (1 MiB QD8) to populate extents and measure seq write. */
  const uint64_t pt_ns = opts->quick_mode ? UINT64_C(80000000) : UINT64_C(150000000);
  mf_nvme_calib_point_v1 pt;
  if (inout_info->io_uring_enabled) {
    rc = run_point_uring(fd, file_bytes, 1048576U, 8U, 1, 1, 0, 0,
                         UINT64_C(2000000000), file_mb, &pt);
    if (rc == 0) {
      out_metrics->seq_write_mbps = pt.bw_mbps;
      out_metrics->calib_bytes_written += (uint32_t)file_bytes;
    }
  } else {
    /* Fallback pread/pwrite seed */
    uint8_t* z = (uint8_t*)mf_os_aligned_alloc(4096U, 1048576U);
    if (z) {
      memset(z, 0x5A, 1048576U);
      uint64_t t0 = mf_os_monotonic_ns();
      for (uint32_t i = 0U; i < file_mb; ++i) {
        if (pwrite(fd, z, 1048576U, (off_t)((uint64_t)i * 1048576ULL)) != 1048576) {
          rc = -EIO;
          break;
        }
      }
      uint64_t dt = mf_os_monotonic_ns() - t0;
      if (rc == 0 && dt > 0ULL) {
        out_metrics->seq_write_mbps = (uint32_t)((double)file_bytes / ((double)dt / 1e9) / 1e6);
        out_metrics->calib_bytes_written += (uint32_t)file_bytes;
      }
      mf_os_aligned_free(z);
    }
  }
  (void)fdatasync(fd);

  /* Optional live S1 GPU buffer O_DIRECT probe */
  probe_gpu_odirect(opts, fd, inout_info);

  if (rc == 0 && inout_info->io_uring_enabled) {
    /* 2. Sequential read (1 MiB QD8). */
    if (run_point_uring(fd, file_bytes, 1048576U, 8U, 0, 1, 0, 0,
                        UINT64_C(1000000000), file_mb, &pt) == 0) {
      out_metrics->seq_read_mbps = pt.bw_mbps;
      if (out_metrics->point_count < MF_NVME_MAX_CALIB_POINTS) {
        out_metrics->points[out_metrics->point_count++] = pt;
      }
    }

    /* 3. Random read knee-point sweep across {4K, 16K, 64K, 128K, 256K}. */
    const uint64_t mlock_safe = inout_info->rlimit_memlock_bytes / 2ULL;
    const struct { uint32_t bs; uint32_t qd; uint32_t ops; } sweep[] = {
        {4096U,   1U,  4000U},
        {4096U,   32U, 12000U},
        {16384U,  32U, 8000U},
        {65536U,  16U, 4000U},
        {65536U,  32U, 4000U},
        {131072U, 16U, 2000U},
        {131072U, 32U, 2000U},
        {262144U, 16U, 1000U},
    };
    uint32_t bw_64k_nofixed = 0U, bw_64k_fixed = 0U, bw_64k_sqpoll = 0U;
    uint32_t p99_64k_read = 0U, p99_64k_write = 0U;

    for (size_t i = 0U; i < sizeof(sweep) / sizeof(sweep[0]); ++i) {
      int use_fixed = ((uint64_t)sweep[i].bs * sweep[i].qd <= mlock_safe) ? 1 : 0;
      if (run_point_uring(fd, file_bytes, sweep[i].bs, sweep[i].qd, 0, 0,
                          use_fixed, 0, pt_ns, sweep[i].ops, &pt) == 0) {
        if (sweep[i].bs == 65536U && sweep[i].qd == 32U) {
          if (use_fixed) bw_64k_fixed = pt.bw_mbps;
          p99_64k_read = pt.p99_us;
        }
        if (out_metrics->point_count < MF_NVME_MAX_CALIB_POINTS) {
          out_metrics->points[out_metrics->point_count++] = pt;
        }
      }
    }

    /* 4. Fixed-buffer & SQPOLL A/B check at 64 KiB QD32 (only within memlock budget). */
    if ((uint64_t)65536U * 32U <= mlock_safe) {
      if (run_point_uring(fd, file_bytes, 65536U, 32U, 0, 0, 0, 0, pt_ns, 3000U, &pt) == 0) {
        bw_64k_nofixed = pt.bw_mbps;
        if (bw_64k_nofixed > 0U && bw_64k_fixed > bw_64k_nofixed) {
          out_metrics->fixed_buf_gain_pct =
              (uint32_t)(((uint64_t)(bw_64k_fixed - bw_64k_nofixed) * 100ULL) / bw_64k_nofixed);
        }
      }
      if (inout_info->sqpoll_supported &&
          run_point_uring(fd, file_bytes, 65536U, 32U, 0, 0, 1, 1, pt_ns, 3000U, &pt) == 0) {
        bw_64k_sqpoll = pt.bw_mbps;
        if (bw_64k_fixed > 0U && bw_64k_sqpoll > bw_64k_fixed) {
          out_metrics->sqpoll_gain_pct =
              (uint32_t)(((uint64_t)(bw_64k_sqpoll - bw_64k_fixed) * 100ULL) / bw_64k_fixed);
        }
      }
    }

    /* 5. Bounded 64 KiB random write probe (<= 16 MiB) to gauge write tail vs read tail. */
    uint32_t w_ops = opts->quick_mode ? 128U : 256U; /* 8–16 MiB total */
    int w_fixed = ((uint64_t)65536U * 16U <= mlock_safe) ? 1 : 0;
    if (run_point_uring(fd, file_bytes, 65536U, 16U, 1, 0, w_fixed, 0, pt_ns, w_ops, &pt) == 0) {
      p99_64k_write = pt.p99_us;
      out_metrics->calib_bytes_written += w_ops * 65536U;
      if (out_metrics->point_count < MF_NVME_MAX_CALIB_POINTS) {
        out_metrics->points[out_metrics->point_count++] = pt;
      }
      if (p99_64k_read > 0U && p99_64k_write > p99_64k_read) {
        out_metrics->rw_interference_p99_x100 =
            (uint32_t)(((uint64_t)p99_64k_write * 100ULL) / p99_64k_read);
      }
    }
    out_metrics->valid = (out_metrics->point_count > 0U) ? 1U : 0U;
  } else if (rc == 0) {
    /* Non-io_uring fallback sequential read measurement */
    uint8_t* z = (uint8_t*)mf_os_aligned_alloc(4096U, 1048576U);
    if (z) {
      uint64_t t0 = mf_os_monotonic_ns();
      for (uint32_t i = 0U; i < file_mb; ++i) {
        if (pread(fd, z, 1048576U, (off_t)((uint64_t)i * 1048576ULL)) != 1048576) {
          break;
        }
      }
      uint64_t dt = mf_os_monotonic_ns() - t0;
      if (dt > 0ULL) {
        out_metrics->seq_read_mbps = (uint32_t)((double)file_bytes / ((double)dt / 1e9) / 1e6);
        out_metrics->valid = 1U;
      }
      mf_os_aligned_free(z);
    }
  }

  close(fd);
  unlink(path);
  out_metrics->calib_duration_ms = (uint32_t)((mf_os_monotonic_ns() - t_start) / 1000000ULL);
  return rc;
}
