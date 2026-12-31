#define _GNU_SOURCE

#include "metaflux/storage/blockio/blockio.h"
#include "metaflux/os/async_io.h"

#undef NDEBUG
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
  uint32_t expected_bs;
  uint32_t fired_count;
  uint8_t seen[24];
} cb_check_ctx_t;

static void check_complete_cb(uint32_t item_idx, uint32_t bytes_transferred, void* arg) {
  cb_check_ctx_t* c = (cb_check_ctx_t*)arg;
  assert(item_idx < 24U);
  assert(bytes_transferred == c->expected_bs);
  assert(c->seen[item_idx] == 0U);
  c->seen[item_idx] = 1U;
  c->fired_count++;
}

static void run_batch_roundtrip(mf_nvme_io_engine_t engine) {
  char tmpl[] = "mf_blockio_XXXXXX";
  int tfd = mkstemp(tmpl);
  assert(tfd >= 0);
  close(tfd);

  mf_nvme_optimal_config_v1 cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size = (uint32_t)sizeof(cfg);
  cfg.schema_version = MF_KVTIER_SCHEMA_VERSION;
  cfg.health_state = MF_NVME_HEALTH_HEALTHY;
  cfg.effective_tier_mode = MF_NVME_TIER_FULL_TIERED;
  cfg.io_engine = (uint32_t)engine;
  cfg.chunk_bytes = 65536U;
  cfg.read_qd = 8U;
  cfg.write_qd = 4U;
  cfg.write_ioprio_low = 1U;
  cfg.use_o_direct = 1U;

  const uint32_t nchunks = 24U; /* Exceeds read_qd/write_qd to exercise 8-wave submit+finish */
  const uint32_t bs = cfg.chunk_bytes;
  mf_blockio_t* io = NULL;
  assert(mf_blockio_open(tmpl, (uint64_t)(nchunks / 2U) * bs, &cfg, &io) == 0);
  /* Verify incremental range preallocation grows from half to full without rescanning 0. */
  assert(mf_blockio_preallocate_range(io, (uint64_t)(nchunks / 2U) * bs,
                                      (uint64_t)(nchunks - (nchunks / 2U)) * bs) == 0);
  assert(mf_blockio_preallocate_range(io, 0ULL, 0ULL) == -EINVAL);
  {
    struct stat st_grow;
    assert(stat(tmpl, &st_grow) == 0 && (uint64_t)st_grow.st_size >= (uint64_t)nchunks * bs);
  }

  uint8_t* wbuf = (uint8_t*)mf_os_aligned_alloc(4096U, (size_t)nchunks * bs);
  uint8_t* rbuf = (uint8_t*)mf_os_aligned_alloc(4096U, (size_t)nchunks * bs);
  assert(wbuf && rbuf);
  for (uint32_t i = 0U; i < nchunks; ++i) {
    memset(wbuf + (size_t)i * bs, (int)(0x20U + i), bs);
    memset(rbuf + (size_t)i * bs, 0, bs);
  }

  mf_kv_chunk_req_v1 wreqs[24], rreqs[24];
  mf_kv_status_v1 statuses[24];
  for (uint32_t i = 0U; i < nchunks; ++i) {
    wreqs[i] = (mf_kv_chunk_req_v1){(uint64_t)i * bs, wbuf + (size_t)i * bs, bs, 0U, 1000ULL + i};
    rreqs[i] = (mf_kv_chunk_req_v1){(uint64_t)i * bs, rbuf + (size_t)i * bs, bs, 0U, 2000ULL + i};
  }

  uint32_t count = nchunks;
  mf_kv_batch_v1 wb = {wreqs, &count, nchunks, MF_KV_IO_WRITE, statuses,
                       mf_os_monotonic_ns() + UINT64_C(5000000000)};
  assert(mf_blockio_submit(io, &wb) == 0);
  assert(mf_blockio_finish(io, &wb) == 0);
  for (uint32_t i = 0U; i < nchunks; ++i) {
    assert(statuses[i].code == MF_KV_IO_SUCCESS);
    assert(statuses[i].bytes_transferred == bs);
    assert(statuses[i].user_tag == 1000ULL + i);
  }
  assert(mf_blockio_fdatasync(io) == 0);

  mf_kv_batch_v1 rb = {rreqs, &count, nchunks, MF_KV_IO_READ, statuses,
                       mf_os_monotonic_ns() + UINT64_C(5000000000)};
  cb_check_ctx_t cb_ctx;
  memset(&cb_ctx, 0, sizeof(cb_ctx));
  cb_ctx.expected_bs = bs;
  assert(mf_blockio_submit(io, &rb) == 0);
  assert(mf_blockio_finish_cb(io, &rb, check_complete_cb, &cb_ctx) == 0);
  assert(cb_ctx.fired_count == nchunks);
  for (uint32_t i = 0U; i < nchunks; ++i) {
    assert(cb_ctx.seen[i] == 1U);
    assert(statuses[i].code == MF_KV_IO_SUCCESS);
    assert(statuses[i].bytes_transferred == bs);
    assert(memcmp(wbuf + (size_t)i * bs, rbuf + (size_t)i * bs, bs) == 0);
  }

  /* Verify 8-wave concurrent multi-batch overlap (depth-8 QD saturation) + 9th wave -EBUSY! */
  {
    mf_kv_batch_v1 mw[8];
    mf_kv_status_v1 mstat[8][3];
    uint32_t mcnt[8] = {3U, 3U, 3U, 3U, 3U, 3U, 3U, 3U};
    cb_check_ctx_t mcb[8];
    memset(rbuf, 0, (size_t)nchunks * bs);
    for (uint32_t w = 0U; w < 8U; ++w) {
      memset(&mcb[w], 0, sizeof(mcb[w]));
      mcb[w].expected_bs = bs;
      mw[w] = (mf_kv_batch_v1){&rreqs[w * 3U], &mcnt[w], 3U, MF_KV_IO_READ, mstat[w],
                               mf_os_monotonic_ns() + UINT64_C(5000000000)};
      assert(mf_blockio_submit(io, &mw[w]) == 0);
    }
    /* 9th simultaneous wave must cleanly report -EBUSY. */
    uint32_t extra_cnt = 1U;
    mf_kv_status_v1 extra_st;
    mf_kv_batch_v1 extra_b = {rreqs, &extra_cnt, 1U, MF_KV_IO_READ, &extra_st, 0ULL};
    assert(mf_blockio_submit(io, &extra_b) == -EBUSY);
    for (uint32_t w = 0U; w < 8U; ++w) {
      assert(mf_blockio_finish_cb(io, &mw[w], check_complete_cb, &mcb[w]) == 0);
      assert(mcb[w].fired_count == 3U);
      for (uint32_t j = 0U; j < 3U; ++j) {
        const uint32_t idx = w * 3U + j;
        assert(mcb[w].seen[j] == 1U);
        assert(mstat[w][j].code == MF_KV_IO_SUCCESS);
        assert(memcmp(wbuf + (size_t)idx * bs, rbuf + (size_t)idx * bs, bs) == 0);
      }
    }
  }

  /* Verify expired deadline sets sticky fault and rejects subsequent submits. */
  uint32_t one = 1U;
  mf_kv_batch_v1 expired = {rreqs, &one, 1U, MF_KV_IO_READ, statuses, 1ULL /* already expired */};
  assert(mf_blockio_submit(io, &expired) == 0);
  assert(mf_blockio_finish(io, &expired) == -ETIMEDOUT);
  assert(mf_blockio_is_faulted(io));
  assert(statuses[0].code == MF_KV_IO_TRANSPORT_ERROR);
  assert(mf_blockio_submit(io, &rb) == -EIO);

  mf_blockio_stats_v1 st;
  mf_blockio_get_stats(io, &st);
  assert(st.write_ops == nchunks);
  assert(st.read_ops == nchunks * 2U);
  assert(st.sticky_fault == 1U);

  mf_blockio_close(io);
  mf_os_aligned_free(wbuf);
  mf_os_aligned_free(rbuf);
  unlink(tmpl);
}

static void run_exec_sync_tests(mf_nvme_io_engine_t engine) {
  char tmpl[] = "mf_blockio_sync_XXXXXX";
  int tfd = mkstemp(tmpl);
  assert(tfd >= 0);
  close(tfd);

  mf_nvme_optimal_config_v1 cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size = (uint32_t)sizeof(cfg);
  cfg.schema_version = MF_KVTIER_SCHEMA_VERSION;
  cfg.health_state = MF_NVME_HEALTH_HEALTHY;
  cfg.effective_tier_mode = MF_NVME_TIER_FULL_TIERED;
  cfg.io_engine = (uint32_t)engine;
  cfg.chunk_bytes = 65536U;
  cfg.read_qd = 8U;
  cfg.write_qd = 4U;
  cfg.write_ioprio_low = 0U;
  cfg.use_o_direct = 1U;

  const uint32_t nchunks = 16U;
  const uint32_t bs = cfg.chunk_bytes;
  mf_blockio_t* io = NULL;
  assert(mf_blockio_open(tmpl, (uint64_t)nchunks * bs, &cfg, &io) == 0);

  uint8_t* wbuf = (uint8_t*)mf_os_aligned_alloc(4096U, (size_t)nchunks * bs);
  uint8_t* rbuf = (uint8_t*)mf_os_aligned_alloc(4096U, (size_t)nchunks * bs);
  assert(wbuf && rbuf);
  for (uint32_t i = 0U; i < nchunks; ++i) {
    memset(wbuf + (size_t)i * bs, (int)(0x40U + i), bs);
    memset(rbuf + (size_t)i * bs, 0, bs);
  }

  mf_kv_chunk_req_v1 wreqs[16], rreqs[16];
  mf_kv_status_v1 statuses[16];
  for (uint32_t i = 0U; i < nchunks; ++i) {
    wreqs[i] = (mf_kv_chunk_req_v1){(uint64_t)i * bs, wbuf + (size_t)i * bs, bs, 0U, 3000ULL + i};
    rreqs[i] = (mf_kv_chunk_req_v1){(uint64_t)i * bs, rbuf + (size_t)i * bs, bs, 0U, 4000ULL + i};
  }

  /* 1. Zero-count batch succeeds immediately. */
  uint32_t zero = 0U;
  mf_kv_batch_v1 zb = {wreqs, &zero, nchunks, MF_KV_IO_WRITE, statuses, 0ULL};
  assert(mf_blockio_exec_sync(io, &zb) == 0);

  /* 2. Fast-path count <= write_qd (4) and count <= read_qd (8) in 1 io_uring_enter syscall. */
  uint32_t wcnt = 4U;
  mf_kv_batch_v1 wb_fast = {wreqs, &wcnt, 4U, MF_KV_IO_WRITE, statuses,
                            mf_os_monotonic_ns() + UINT64_C(5000000000)};
  assert(mf_blockio_exec_sync(io, &wb_fast) == 0);
  for (uint32_t i = 0U; i < wcnt; ++i) {
    assert(statuses[i].code == MF_KV_IO_SUCCESS);
    assert(statuses[i].bytes_transferred == bs);
    assert(statuses[i].user_tag == 3000ULL + i);
  }

  /* 3. Fallback path count > qd (16 > write_qd=4, 16 > read_qd=8) via submit + finish. */
  uint32_t all_cnt = nchunks;
  mf_kv_batch_v1 wb_full = {wreqs, &all_cnt, nchunks, MF_KV_IO_WRITE, statuses, 0ULL};
  assert(mf_blockio_exec_sync(io, &wb_full) == 0);
  for (uint32_t i = 0U; i < nchunks; ++i) {
    assert(statuses[i].code == MF_KV_IO_SUCCESS);
    assert(statuses[i].bytes_transferred == bs);
  }

  /* Read first 8 chunks via fast-path (8 <= read_qd=8), then all 16 via fallback (16 > 8). */
  uint32_t rcnt_fast = 8U;
  mf_kv_batch_v1 rb_fast = {rreqs, &rcnt_fast, 8U, MF_KV_IO_READ, statuses, 0ULL};
  assert(mf_blockio_exec_sync(io, &rb_fast) == 0);
  for (uint32_t i = 0U; i < rcnt_fast; ++i) {
    assert(statuses[i].code == MF_KV_IO_SUCCESS);
    assert(statuses[i].bytes_transferred == bs);
    assert(statuses[i].user_tag == 4000ULL + i);
    assert(memcmp(wbuf + (size_t)i * bs, rbuf + (size_t)i * bs, bs) == 0);
  }

  memset(rbuf, 0, (size_t)nchunks * bs);
  mf_kv_batch_v1 rb_full = {rreqs, &all_cnt, nchunks, MF_KV_IO_READ, statuses, 0ULL};
  assert(mf_blockio_exec_sync(io, &rb_full) == 0);
  for (uint32_t i = 0U; i < nchunks; ++i) {
    assert(statuses[i].code == MF_KV_IO_SUCCESS);
    assert(memcmp(wbuf + (size_t)i * bs, rbuf + (size_t)i * bs, bs) == 0);
  }

  /* 4. Single-chunk mf_blockio_rw_sync (delegates to mf_blockio_exec_sync). */
  memset(rbuf, 0, bs);
  assert(mf_blockio_rw_sync(io, MF_KV_IO_READ, 0ULL, rbuf, bs, UINT64_C(5000000000)) == 0);
  assert(memcmp(wbuf, rbuf, bs) == 0);

  /* 5. Expired deadline on fast-path faults device cleanly and rejects subsequent calls. */
  uint32_t two = 2U;
  mf_kv_batch_v1 expired = {rreqs, &two, 2U, MF_KV_IO_READ, statuses, 1ULL};
  assert(mf_blockio_exec_sync(io, &expired) == -ETIMEDOUT);
  assert(mf_blockio_is_faulted(io));
  assert(statuses[0].code == MF_KV_IO_TRANSPORT_ERROR);
  assert(statuses[1].code == MF_KV_IO_TRANSPORT_ERROR);
  assert(mf_blockio_exec_sync(io, &rb_fast) == -EIO);

  mf_blockio_stats_v1 st;
  mf_blockio_get_stats(io, &st);
  assert(st.write_ops == wcnt + nchunks);
  assert(st.read_ops == rcnt_fast + nchunks + 1U);
  assert(st.sticky_fault == 1U);

  mf_blockio_close(io);
  mf_os_aligned_free(wbuf);
  mf_os_aligned_free(rbuf);
  unlink(tmpl);
}

static void test_truncate_zero(void) {
  assert(mf_blockio_truncate_zero(NULL) == -EINVAL);
  assert(mf_blockio_truncate_to(NULL, 4096ULL) == -EINVAL);
  assert(mf_blockio_punch_hole(NULL, 0ULL, 4096ULL) == -EINVAL);

  char tmpl[] = "mf_blockio_trunc_XXXXXX";
  int tfd = mkstemp(tmpl);
  assert(tfd >= 0);
  close(tfd);

  mf_nvme_optimal_config_v1 cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size = (uint32_t)sizeof(cfg);
  cfg.schema_version = MF_KVTIER_SCHEMA_VERSION;
  cfg.health_state = MF_NVME_HEALTH_HEALTHY;
  cfg.effective_tier_mode = MF_NVME_TIER_FULL_TIERED;
  cfg.io_engine = MF_NVME_ENGINE_IO_URING;
  cfg.chunk_bytes = 4096U;
  cfg.read_qd = 8U;
  cfg.write_qd = 8U;
  cfg.use_o_direct = 1U;

  mf_blockio_t* io = NULL;
  assert(mf_blockio_open(tmpl, 1024ULL * 1024ULL, &cfg, &io) == 0);
  struct stat st;
  assert(stat(tmpl, &st) == 0 && st.st_size >= (off_t)(1024ULL * 1024ULL));
  assert(mf_blockio_punch_hole(io, 0ULL, 0ULL) == -EINVAL);

  /* Write 3 x 64 KiB blocks, punch middle hole, verify intact head/tail + zeroed middle,
   * then partial-truncate to 64 KiB via mf_blockio_truncate_to! */
  const uint32_t k64K = 65536U;
  uint8_t* w64 = (uint8_t*)mf_os_aligned_alloc(4096U, k64K);
  uint8_t* r64 = (uint8_t*)mf_os_aligned_alloc(4096U, k64K);
  assert(w64 != NULL && r64 != NULL);
  memset(w64, 0x11, k64K);
  assert(mf_blockio_rw_sync(io, MF_KV_IO_WRITE, 0ULL, w64, k64K, 0ULL) == 0);
  memset(w64, 0x22, k64K);
  assert(mf_blockio_rw_sync(io, MF_KV_IO_WRITE, k64K, w64, k64K, 0ULL) == 0);
  memset(w64, 0x33, k64K);
  assert(mf_blockio_rw_sync(io, MF_KV_IO_WRITE, (uint64_t)k64K * 2ULL, w64, k64K, 0ULL) == 0);

  int ph_rc = mf_blockio_punch_hole(io, k64K, k64K);
  assert(ph_rc == 0 || ph_rc == -EOPNOTSUPP);
  assert(stat(tmpl, &st) == 0 && st.st_size >= (off_t)(1024ULL * 1024ULL));
  if (ph_rc == 0) {
    memset(r64, 0xEE, k64K);
    assert(mf_blockio_rw_sync(io, MF_KV_IO_READ, k64K, r64, k64K, 0ULL) == 0);
    for (uint32_t i = 0U; i < k64K; ++i) {
      assert(r64[i] == 0x00U);
    }
    assert(mf_blockio_rw_sync(io, MF_KV_IO_READ, (uint64_t)k64K * 2ULL, r64, k64K, 0ULL) == 0);
    for (uint32_t i = 0U; i < k64K; ++i) {
      assert(r64[i] == 0x33U);
    }
  }

  assert(mf_blockio_truncate_to(io, k64K) == 0);
  assert(stat(tmpl, &st) == 0 && (uint64_t)st.st_size == k64K);
  memset(r64, 0, k64K);
  assert(mf_blockio_rw_sync(io, MF_KV_IO_READ, 0ULL, r64, k64K, 0ULL) == 0);
  for (uint32_t i = 0U; i < k64K; ++i) {
    assert(r64[i] == 0x11U);
  }
  mf_os_aligned_free(w64);
  mf_os_aligned_free(r64);

  assert(mf_blockio_truncate_zero(io) == 0);
  assert(stat(tmpl, &st) == 0 && st.st_size == 0);

  /* Subsequent preallocate + write + read works cleanly after truncate. */
  assert(mf_blockio_preallocate_range(io, 0ULL, 65536ULL) == 0);
  uint8_t* buf = (uint8_t*)mf_os_aligned_alloc(4096U, 4096U);
  uint8_t* rbuf = (uint8_t*)mf_os_aligned_alloc(4096U, 4096U);
  assert(buf != NULL && rbuf != NULL);
  memset(buf, 0xA5, 4096U);
  memset(rbuf, 0, 4096U);
  assert(mf_blockio_rw_sync(io, MF_KV_IO_WRITE, 0ULL, buf, 4096U, 0ULL) == 0);
  assert(mf_blockio_rw_sync(io, MF_KV_IO_READ, 0ULL, rbuf, 4096U, 0ULL) == 0);
  assert(memcmp(buf, rbuf, 4096U) == 0);
  mf_blockio_close(io);

  /* Read-only handle must reject truncate/punch_hole with -EROFS and preserve file size. */
  cfg.health_state = MF_NVME_HEALTH_READ_ONLY_ONLY;
  io = NULL;
  assert(mf_blockio_open(tmpl, 0ULL, &cfg, &io) == 0);
  assert(mf_blockio_truncate_zero(io) == -EROFS);
  assert(mf_blockio_truncate_to(io, 4096ULL) == -EROFS);
  assert(mf_blockio_punch_hole(io, 0ULL, 4096ULL) == -EROFS);
  assert(stat(tmpl, &st) == 0 && st.st_size >= 65536);
  mf_blockio_close(io);

  mf_os_aligned_free(buf);
  mf_os_aligned_free(rbuf);
  unlink(tmpl);
}

int main(void) {
  run_batch_roundtrip(MF_NVME_ENGINE_IO_URING);
  run_batch_roundtrip(MF_NVME_ENGINE_PREAD);
  run_exec_sync_tests(MF_NVME_ENGINE_IO_URING);
  run_exec_sync_tests(MF_NVME_ENGINE_PREAD);
  test_truncate_zero();
  printf("[PASS] metaflux.transport.blockio.unit\n");
  return 0;
}
