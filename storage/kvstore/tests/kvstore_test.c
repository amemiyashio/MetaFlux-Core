#define _GNU_SOURCE

#include "metaflux/storage/kvstore/kvstore.h"

#undef NDEBUG
#include <assert.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void cleanup_dir(const char* dir) {
  char path[512];
  snprintf(path, sizeof(path), "%s/kvstore.seg", dir);
  unlink(path);
  snprintf(path, sizeof(path), "%s/kvstore.idx", dir);
  unlink(path);
  rmdir(dir);
}

static char* make_temp_dir(char* buf, size_t cap, const char* tag) {
  const char* base = getenv("TMPDIR");
  if (base == NULL || base[0] == '\0') base = "/tmp";
  snprintf(buf, cap, "%s/mf_kvstore_%s_XXXXXX", base, tag);
  return mkdtemp(buf);
}

static mf_nvme_optimal_config_v1 make_test_cfg(uint32_t health,
                                               uint32_t tier_mode) {
  mf_nvme_optimal_config_v1 cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size = (uint32_t)sizeof(cfg);
  cfg.schema_version = MF_KVTIER_SCHEMA_VERSION;
  cfg.health_state = health;
  cfg.effective_tier_mode = tier_mode;
  cfg.io_engine = MF_NVME_ENGINE_IO_URING;
  cfg.dma_mode = MF_NVME_DMA_IMPORTED_HOST;
  cfg.chunk_bytes = 65536;
  cfg.read_qd = 16;
  cfg.write_qd = 8;
  cfg.use_o_direct = 1;
  cfg.hot_pool_bytes = 1024ULL * 1024ULL;
  cfg.disk_quota_bytes = 2ULL * 1024ULL * 1024ULL;
  cfg.daily_write_budget_bytes = 16ULL * 1024ULL * 1024ULL;
  return cfg;
}

static void test_roundtrip_and_restart_persistence(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "rt");
  assert(dir != NULL);

  mf_nvme_optimal_config_v1 cfg =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
  assert(store != NULL);

  const char* prompt = "system: you are MetaFlux Core KV persistence test";
  mf_kv_key_v1 k_session = mf_kvstore_make_key(
      MF_KV_NS_KV_PREFIX, 0x1122334455667788ULL, prompt, strlen(prompt), 0, 0,
      1U);
  mf_kv_key_v1 k_moe = mf_kvstore_make_key(
      MF_KV_NS_MOE_EXPERT, 0x1122334455667788ULL, prompt, strlen(prompt), 0, 0,
      1U);

  uint8_t payload[12345];
  for (size_t i = 0; i < sizeof(payload); ++i) {
    payload[i] = (uint8_t)((i * 37U + 13U) & 0xFFU);
  }
  uint8_t moe_blob[512];
  memset(moe_blob, 0xA5, sizeof(moe_blob));

  assert(mf_kvstore_put(store, &k_session, payload, (uint32_t)sizeof(payload)) ==
         MF_KV_OK);
  assert(mf_kvstore_put(store, &k_moe, moe_blob, (uint32_t)sizeof(moe_blob)) ==
         MF_KV_OK);

  /* Hot-pool pin/lookup */
  assert(mf_kvstore_hotpool_pin(store, &k_session, 65536U, 42U) == MF_KV_OK);
  uint32_t slot = 0;
  assert(mf_kvstore_hotpool_lookup(store, &k_session, &slot) == 1);
  assert(slot == 42U);

  mf_kvstore_close(store);
  store = NULL;

  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
  uint32_t got_len = 0;
  assert(mf_kvstore_contains(store, &k_session, &got_len) == 1);
  assert(got_len == sizeof(payload));

  uint8_t out[12345];
  memset(out, 0, sizeof(out));
  assert(mf_kvstore_get(store, &k_session, out, (uint32_t)sizeof(out),
                        &got_len) == MF_KV_OK);
  assert(got_len == sizeof(payload));
  assert(memcmp(out, payload, sizeof(payload)) == 0);

  uint8_t moe_out[512];
  assert(mf_kvstore_get(store, &k_moe, moe_out, (uint32_t)sizeof(moe_out),
                        &got_len) == MF_KV_OK);
  assert(got_len == sizeof(moe_blob));
  assert(memcmp(moe_out, moe_blob, sizeof(moe_blob)) == 0);

  mf_kvstore_close(store);
  cleanup_dir(dir);
}

static void test_quota_lru_and_tbw_budget_trip(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "lim");
  assert(dir != NULL);

  mf_nvme_optimal_config_v1 cfg =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.override_disk_quota_bytes = 1024ULL * 1024ULL;
  opts.segment_cap_bytes = 1024ULL * 1024ULL;
  opts.override_daily_write_budget_bytes = 1536ULL * 1024ULL;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

  const uint32_t plen = 256U * 1024U - 64U;
  uint8_t* buf = (uint8_t*)malloc(plen);
  assert(buf != NULL);

  mf_kv_key_v1 keys[7];
  for (uint32_t i = 0; i < 7; ++i) {
    char tag[32];
    snprintf(tag, sizeof(tag), "chunk-%u", i);
    keys[i] = mf_kvstore_make_key(MF_KV_NS_KV_VIRTUAL, 77ULL, tag, strlen(tag),
                                  0, i, 1U);
    memset(buf, (int)(0x30 + i), plen);
    int rc = mf_kvstore_put(store, &keys[i], buf, plen);
    if (i < 6) {
      assert(rc == MF_KV_OK);
    } else {
      assert(rc == MF_KV_ERR_QUOTA);
    }
  }

  mf_kvstore_stats_t st;
  mf_kvstore_get_stats(store, &st);
  assert(st.live_bytes <= st.disk_quota_bytes);
  assert(st.eviction_count >= 2);
  assert(st.tbw_budget_tripped == 1);
  assert(st.read_only_active == 1);

  assert(mf_kvstore_contains(store, &keys[0], NULL) == 0);
  uint32_t out_len = 0;
  assert(mf_kvstore_get(store, &keys[5], buf, plen, &out_len) == MF_KV_OK);
  assert(out_len == plen);
  assert(buf[0] == (uint8_t)(0x30 + 5));

  free(buf);
  mf_kvstore_close(store);
  cleanup_dir(dir);
}

static void test_disabled_and_readonly_modes(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "mode");
  assert(dir != NULL);

  mf_nvme_optimal_config_v1 dis =
      make_test_cfg(MF_NVME_HEALTH_UNAVAILABLE, MF_NVME_TIER_DISABLED);
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &dis;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_ERR_DISABLED);
  assert(store == NULL);

  /* First populate one key in HEALTHY mode, then reopen in READ_ONLY_ONLY. */
  mf_nvme_optimal_config_v1 rw =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  opts.explicit_config = &rw;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
  mf_kv_key_v1 k_exist =
      mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 1ULL, "exist", 5, 0, 0, 1U);
  const char existing_data[] = "persisted-before-ro";
  assert(mf_kvstore_put(store, &k_exist, existing_data,
                        (uint32_t)sizeof(existing_data)) == MF_KV_OK);
  mf_kvstore_close(store);
  store = NULL;

  mf_nvme_optimal_config_v1 ro =
      make_test_cfg(MF_NVME_HEALTH_READ_ONLY_ONLY, MF_NVME_TIER_PERSIST_ONLY);
  opts.explicit_config = &ro;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
  char read_back[64];
  uint32_t out_len = 0;
  assert(mf_kvstore_get(store, &k_exist, read_back, (uint32_t)sizeof(read_back),
                        &out_len) == MF_KV_OK);
  assert(out_len == sizeof(existing_data));
  assert(memcmp(read_back, existing_data, sizeof(existing_data)) == 0);

  mf_kv_key_v1 k =
      mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 1ULL, "ro", 2, 0, 0, 1U);
  const char data[] = "blocked";
  assert(mf_kvstore_put(store, &k, data, (uint32_t)sizeof(data)) ==
         MF_KV_ERR_READ_ONLY);
  mf_kvstore_close(store);
  cleanup_dir(dir);
}

static void test_auto_selfcheck_open(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "auto");
  assert(dir != NULL);

  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.cache_dir = dir;
  opts.skip_calibration = 1;

  mf_kvstore_t* store = NULL;
  int rc = mf_kvstore_open(&opts, &store);
  assert(rc == MF_KV_OK);
  const mf_nvme_optimal_config_v1* cfg = mf_kvstore_get_config(store);
  assert(cfg != NULL);
  assert(cfg->chunk_bytes >= 4096U);
  char cache_path[512];
  const mf_nvme_selfcheck_report_v1* rep =
      mf_kvstore_get_selfcheck_report(store);
  snprintf(cache_path, sizeof(cache_path), "%s",
           (rep != NULL) ? rep->cache_path : "");
  mf_kvstore_close(store);

  if (cache_path[0] != '\0') unlink(cache_path);
  cleanup_dir(dir);
}

static void test_memfd_zero_copy_roundtrip(void) {
  char dir[256];
  assert(make_temp_dir(dir, sizeof(dir), "memfd") != NULL);

  mf_nvme_optimal_config_v1 cfg =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.override_disk_quota_bytes = 8ULL * 1024ULL * 1024ULL;
  opts.segment_cap_bytes = 8ULL * 1024ULL * 1024ULL;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

  /* Non-4KiB-multiple payload (513,337 B) exercises full aligned DMA + tail block. */
  const size_t nbytes = 513337U;
  uint8_t* src = (uint8_t*)malloc(nbytes);
  uint8_t* dst = (uint8_t*)calloc(1, nbytes);
  assert(src != NULL && dst != NULL);
  for (size_t i = 0; i < nbytes; ++i) {
    src[i] = (uint8_t)((i * 73U + 19U) & 0xFFU);
  }

  int src_mfd = memfd_create("kv_src", 0U);
  int dst_mfd = memfd_create("kv_dst", 0U);
  assert(src_mfd >= 0 && dst_mfd >= 0);
  assert(write(src_mfd, src, nbytes) == (ssize_t)nbytes);
  assert(lseek(src_mfd, 0, SEEK_SET) == 0);

  mf_kv_key_v1 k =
      mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 0xCAFEU, "memfd-v2", 8, 0, 0, 1);
  assert(mf_kvstore_put_from_fd(store, &k, src_mfd) == MF_KV_OK);

  uint32_t out_len = 0;
  assert(mf_kvstore_get_to_fd(store, &k, dst_mfd, &out_len) == MF_KV_OK);
  assert(out_len == nbytes);
  struct stat st;
  assert(fstat(dst_mfd, &st) == 0 && (size_t)st.st_size == nbytes);
  assert(read(dst_mfd, dst, nbytes) == (ssize_t)nbytes);
  assert(memcmp(src, dst, nbytes) == 0);

  /* Also verify regular mf_kvstore_get reads v2 record with CRC32C bit-exact. */
  memset(dst, 0, nbytes);
  uint32_t get_len = 0;
  assert(mf_kvstore_get(store, &k, dst, (uint32_t)nbytes, &get_len) == MF_KV_OK);
  assert(get_len == nbytes && memcmp(src, dst, nbytes) == 0);

  close(src_mfd);
  close(dst_mfd);
  free(src);
  free(dst);
  mf_kvstore_close(store);
  cleanup_dir(dir);
}

static void test_multiwave_overlapped_crc32c_roundtrip(void) {
  char dir[256];
  assert(make_temp_dir(dir, sizeof(dir), "mw_crc") != NULL);

  mf_nvme_optimal_config_v1 cfg =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  cfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
  cfg.daily_write_budget_bytes = 128ULL * 1024ULL * 1024ULL;
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.override_disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
  opts.segment_cap_bytes = 64ULL * 1024ULL * 1024ULL;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

  /* 36 MiB + 137 B crosses the 32 MiB read-wave boundary, verifying
   * pipelined io_uring + streaming hardware CRC32C bit-exactness. */
  const size_t nbytes = (36U * 1024U * 1024U) + 137U;
  int src_mfd = memfd_create("kv_mw_src", 0U);
  int dst_mfd = memfd_create("kv_mw_dst", 0U);
  assert(src_mfd >= 0 && dst_mfd >= 0);
  assert(ftruncate(src_mfd, (off_t)nbytes) == 0);
  uint8_t* src_map = (uint8_t*)mmap(NULL, nbytes, PROT_READ | PROT_WRITE,
                                    MAP_SHARED, src_mfd, 0);
  assert(src_map != MAP_FAILED);
  for (size_t i = 0; i < nbytes; i += 64U) {
    src_map[i] = (uint8_t)((i * 131U + 29U) & 0xFFU);
  }
  src_map[nbytes - 1U] = 0x5AU;

  mf_kv_key_v1 k = mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 0xBEEFU,
                                       "multiwave-crc32c", 16, 0, 0, 1);
  assert(mf_kvstore_put_from_fd(store, &k, src_mfd) == MF_KV_OK);

  void* persist_map = NULL;
  size_t persist_cap = 0U;
  uint32_t out_len = 0U;
  assert(mf_kvstore_get_to_mapped_fd(store, &k, dst_mfd, &persist_map,
                                     &persist_cap, &out_len) == MF_KV_OK);
  assert(out_len == nbytes && persist_map != NULL);
  assert(memcmp(src_map, persist_map, nbytes) == 0);

  munmap(persist_map, persist_cap);
  munmap(src_map, nbytes);
  close(src_mfd);
  close(dst_mfd);
  mf_kvstore_close(store);
  cleanup_dir(dir);
}

static size_t align_up_4k(size_t v) { return (v + 4095U) & ~(size_t)4095U; }

static void test_aligned_zero_bounce_roundtrip(void) {
  char dir[256];
  assert(make_temp_dir(dir, sizeof(dir), "aligned") != NULL);

  mf_nvme_optimal_config_v1 cfg =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  cfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
  cfg.daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.override_disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
  opts.segment_cap_bytes = 64ULL * 1024ULL * 1024ULL;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

  /* 1. Zero-length payload */
  mf_kv_key_v1 k_zero = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x101ULL,
                                            "zero", 4, 0, 0, 0);
  assert(mf_kvstore_put_aligned(store, &k_zero, NULL, 0U) == MF_KV_OK);
  uint32_t got_len = 999U;
  assert(mf_kvstore_get_aligned(store, &k_zero, NULL, 0U, &got_len) ==
         MF_KV_OK);
  assert(got_len == 0U);

  /* 2. Small 4 KiB aligned payload + cross-check with mf_kvstore_get */
  void* small_src = NULL;
  void* small_dst = NULL;
  assert(posix_memalign(&small_src, 4096U, 4096U) == 0);
  assert(posix_memalign(&small_dst, 4096U, 4096U) == 0);
  for (size_t i = 0; i < 4096U; ++i) {
    ((uint8_t*)small_src)[i] = (uint8_t)((i * 29U + 7U) & 0xFFU);
  }
  mf_kv_key_v1 k_small = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x102ULL,
                                             "small4k", 7, 0, 0, 0);
  assert(mf_kvstore_put_aligned(store, &k_small, small_src, 4096U) == MF_KV_OK);
  memset(small_dst, 0, 4096U);
  got_len = 0U;
  assert(mf_kvstore_get_aligned(store, &k_small, small_dst, 4096U, &got_len) ==
         MF_KV_OK);
  assert(got_len == 4096U && memcmp(small_src, small_dst, 4096U) == 0);
  memset(small_dst, 0, 4096U);
  got_len = 0U;
  assert(mf_kvstore_get(store, &k_small, small_dst, 4096U, &got_len) ==
         MF_KV_OK);
  assert(got_len == 4096U && memcmp(small_src, small_dst, 4096U) == 0);

  /* 3. Multi-MiB aligned payload (10 MiB >= 8 MiB, triggers multi-SQE parallel stripes) */
  const uint32_t big_len = 10U * 1024U * 1024U;
  void* big_src = NULL;
  void* big_dst = NULL;
  assert(posix_memalign(&big_src, 4096U, big_len) == 0);
  assert(posix_memalign(&big_dst, 4096U, big_len) == 0);
  uint8_t* big_src_u8 = (uint8_t*)big_src;
  for (size_t i = 0; i < big_len; i += 64U) {
    big_src_u8[i] = (uint8_t)((i * 113U + 41U) & 0xFFU);
  }
  big_src_u8[big_len - 1U] = 0xE7U;
  mf_kv_key_v1 k_big = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x103ULL,
                                           "big10m", 6, 1, 0, 0);
  assert(mf_kvstore_put_aligned(store, &k_big, big_src, big_len) == MF_KV_OK);
  memset(big_dst, 0, big_len);
  got_len = 0U;
  assert(mf_kvstore_get_aligned(store, &k_big, big_dst, big_len, &got_len) ==
         MF_KV_OK);
  assert(got_len == big_len && memcmp(big_src, big_dst, big_len) == 0);
  free(big_src);
  free(big_dst);

  /* 4. Non-4K lengths (both >4K and <4K): Case A (padded out_cap) AND Case B (exact out_cap + canary) */
  const uint32_t non4k_sizes[2] = {(4U * 1024U * 1024U) + 1237U, 777U};
  for (size_t sidx = 0; sidx < 2U; ++sidx) {
    const uint32_t nlen = non4k_sizes[sidx];
    const size_t ncap = align_up_4k(nlen);
    void* nsrc = NULL;
    void* ndst = NULL;
    assert(posix_memalign(&nsrc, 4096U, ncap) == 0);
    assert(posix_memalign(&ndst, 4096U, ncap) == 0);
    memset(nsrc, 0x55, ncap);
    for (uint32_t i = 0; i < nlen; ++i) {
      ((uint8_t*)nsrc)[i] = (uint8_t)((i * 53U + (uint32_t)sidx * 17U + 3U) & 0xFFU);
    }
    mf_kv_key_v1 k_n4k = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x104ULL,
                                             "non4k", 5, (uint32_t)sidx, 0, 0);
    assert(mf_kvstore_put_aligned(store, &k_n4k, nsrc, nlen) == MF_KV_OK);

    /* Case A: padded out_cap == align_up(len, 4096) */
    memset(ndst, 0xAA, ncap);
    got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k_n4k, ndst, (uint32_t)ncap,
                                  &got_len) == MF_KV_OK);
    assert(got_len == nlen && memcmp(nsrc, ndst, nlen) == 0);

    /* Case B: exact out_cap == len; verify canary bytes past len are untouched! */
    memset(ndst, 0xCC, ncap);
    got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k_n4k, ndst, nlen, &got_len) ==
           MF_KV_OK);
    assert(got_len == nlen && memcmp(nsrc, ndst, nlen) == 0);
    const uint8_t* ndst_u8 = (const uint8_t*)ndst;
    for (size_t i = nlen; i < ncap; ++i) {
      assert(ndst_u8[i] == 0xCCU);
    }
    free(nsrc);
    free(ndst);
  }

  /* 5. Unaligned pointer fallback */
  uint8_t unaligned_src[5000];
  uint8_t unaligned_dst[5000];
  for (size_t i = 0; i < sizeof(unaligned_src); ++i) {
    unaligned_src[i] = (uint8_t)((i * 43U + 11U) & 0xFFU);
  }
  uint8_t* u_src = unaligned_src + 13U;
  uint8_t* u_dst = unaligned_dst + 7U;
  const uint32_t u_len = 4500U;
  mf_kv_key_v1 k_unalign = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x105ULL,
                                               "unalign", 7, 0, 0, 0);
  assert(mf_kvstore_put_aligned(store, &k_unalign, u_src, u_len) == MF_KV_OK);
  memset(unaligned_dst, 0, sizeof(unaligned_dst));
  got_len = 0U;
  assert(mf_kvstore_get_aligned(store, &k_unalign, u_dst, u_len, &got_len) ==
         MF_KV_OK);
  assert(got_len == u_len && memcmp(u_src, u_dst, u_len) == 0);

  /* 6. v1 put + aligned get fallback (both normal 5000 B and boundary 4080 B) */
  const uint32_t v1_sizes[2] = {5000U, 4080U};
  for (size_t vidx = 0; vidx < 2U; ++vidx) {
    const uint32_t vlen = v1_sizes[vidx];
    const size_t vcap = align_up_4k(vlen);
    void* vsrc = NULL;
    void* vdst = NULL;
    assert(posix_memalign(&vsrc, 4096U, vcap) == 0);
    assert(posix_memalign(&vdst, 4096U, vcap) == 0);
    for (uint32_t i = 0; i < vlen; ++i) {
      ((uint8_t*)vsrc)[i] = (uint8_t)((i * 61U + (uint32_t)vidx * 31U) & 0xFFU);
    }
    mf_kv_key_v1 k_v1 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x106ULL,
                                            "v1fb", 4, (uint32_t)vidx, 0, 0);
    assert(mf_kvstore_put(store, &k_v1, vsrc, vlen) == MF_KV_OK);

    /* Case A capacity */
    memset(vdst, 0, vcap);
    got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k_v1, vdst, (uint32_t)vcap,
                                  &got_len) == MF_KV_OK);
    assert(got_len == vlen && memcmp(vsrc, vdst, vlen) == 0);

    /* Case B exact capacity + canary guard */
    memset(vdst, 0xDD, vcap);
    got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k_v1, vdst, vlen, &got_len) ==
           MF_KV_OK);
    assert(got_len == vlen && memcmp(vsrc, vdst, vlen) == 0);
    for (size_t i = vlen; i < vcap; ++i) {
      assert(((const uint8_t*)vdst)[i] == 0xDDU);
    }
    free(vsrc);
    free(vdst);
  }

  /* 7. Error codes: MF_KV_ERR_NOT_FOUND & MF_KV_ERR_TOO_SMALL */
  mf_kv_key_v1 k_missing = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x999ULL,
                                               "missing", 7, 0, 0, 0);
  assert(mf_kvstore_get_aligned(store, &k_missing, small_dst, 4096U,
                                &got_len) == MF_KV_ERR_NOT_FOUND);
  got_len = 0U;
  assert(mf_kvstore_get_aligned(store, &k_small, small_dst, 1024U, &got_len) ==
         MF_KV_ERR_TOO_SMALL);
  assert(got_len == 4096U);
  got_len = 0U;
  assert(mf_kvstore_get_aligned(store, &k_small, NULL, 4096U, &got_len) ==
         MF_KV_ERR_TOO_SMALL);
  assert(got_len == 4096U);

  free(small_src);
  free(small_dst);
  mf_kvstore_close(store);
  cleanup_dir(dir);
}

static void test_aligned_corrupt_crc_detection(void) {
  char dir[256];
  assert(make_temp_dir(dir, sizeof(dir), "al_crc") != NULL);

  mf_nvme_optimal_config_v1 cfg =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.override_disk_quota_bytes = 4ULL * 1024ULL * 1024ULL;
  opts.segment_cap_bytes = 4ULL * 1024ULL * 1024ULL;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

  void* buf1 = NULL;
  void* buf2 = NULL;
  void* out = NULL;
  assert(posix_memalign(&buf1, 4096U, 8192U) == 0);
  assert(posix_memalign(&buf2, 4096U, 8192U) == 0);
  assert(posix_memalign(&out, 4096U, 8192U) == 0);
  for (size_t i = 0; i < 8192U; ++i) {
    ((uint8_t*)buf1)[i] = (uint8_t)((i * 19U + 5U) & 0xFFU);
    ((uint8_t*)buf2)[i] = (uint8_t)((i * 31U + 9U) & 0xFFU);
  }

  /* Record 1 at offset 0: 4K hdr + 8K payload = 12288 B */
  mf_kv_key_v1 k1 =
      mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x201ULL, "crc1", 4, 0, 0, 0);
  assert(mf_kvstore_put_aligned(store, &k1, buf1, 8192U) == MF_KV_OK);

  /* Record 2 at offset 12288: 4K hdr + 4K full + 4K tail (137 B) = 12288 B */
  const uint32_t len2 = 4096U + 137U;
  mf_kv_key_v1 k2 =
      mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x202ULL, "crc2", 4, 0, 0, 0);
  assert(mf_kvstore_put_aligned(store, &k2, buf2, len2) == MF_KV_OK);

  mf_kvstore_close(store);
  store = NULL;

  /* Flip 1 byte in Record 1 payload (4096 + 33) and Record 2 tail (12288 + 4096 + 4096 + 11). */
  char seg_path[512];
  snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
  int sfd = open(seg_path, O_RDWR);
  assert(sfd >= 0);
  uint8_t b = 0U;
  assert(pread(sfd, &b, 1, 4096 + 33) == 1);
  b ^= 0xFFU;
  assert(pwrite(sfd, &b, 1, 4096 + 33) == 1);
  assert(pread(sfd, &b, 1, 12288 + 4096 + 4096 + 11) == 1);
  b ^= 0xFFU;
  assert(pwrite(sfd, &b, 1, 12288 + 4096 + 4096 + 11) == 1);
  assert(fsync(sfd) == 0);
  close(sfd);

  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
  uint32_t got_len = 0U;
  assert(mf_kvstore_get_aligned(store, &k1, out, 8192U, &got_len) ==
         MF_KV_ERR_CORRUPT);
  assert(mf_kvstore_get_aligned(store, &k2, out, 8192U, &got_len) ==
         MF_KV_ERR_CORRUPT);
  assert(mf_kvstore_get_aligned(store, &k2, out, len2, &got_len) ==
         MF_KV_ERR_CORRUPT);

  free(buf1);
  free(buf2);
  free(out);
  mf_kvstore_close(store);
  cleanup_dir(dir);
}

static void test_aligned_inplace_overwrite_reuse(void) {
  char dir[256];
  assert(make_temp_dir(dir, sizeof(dir), "inplace") != NULL);

  /* Tight 2 MiB segment cap & disk quota: overwriting a 512 KiB key 50 times
   * writes ~25 MiB (> 12x segment_cap_bytes), which MUST reuse its offset
   * in-place and NEVER evict a cold live bystander key! */
  mf_nvme_optimal_config_v1 cfg =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  cfg.disk_quota_bytes = 2ULL * 1024ULL * 1024ULL;
  cfg.daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.override_disk_quota_bytes = 2ULL * 1024ULL * 1024ULL;
  opts.segment_cap_bytes = 2ULL * 1024ULL * 1024ULL;
  opts.override_daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

  const uint32_t blob_len = 512U * 1024U;
  void* cold_buf = NULL;
  void* hot_buf = NULL;
  void* read_buf = NULL;
  assert(posix_memalign(&cold_buf, 4096U, blob_len) == 0);
  assert(posix_memalign(&hot_buf, 4096U, blob_len) == 0);
  assert(posix_memalign(&read_buf, 4096U, blob_len) == 0);
  for (uint32_t i = 0U; i < blob_len; ++i) {
    ((uint8_t*)cold_buf)[i] = (uint8_t)((i * 17U + 5U) & 0xFFU);
  }

  mf_kv_key_v1 k_cold =
      mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x301ULL, "cold", 4, 0, 0, 0);
  mf_kv_key_v1 k_hot =
      mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x301ULL, "adamw_w", 7, 1, 0, 0);
  mf_kv_key_v1 k_non4k =
      mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x301ULL, "non4k_w", 7, 2, 0, 0);

  assert(mf_kvstore_put_aligned(store, &k_cold, cold_buf, blob_len) == MF_KV_OK);

  for (uint32_t step = 0U; step < 50U; ++step) {
    memset(hot_buf, (int)((step * 13U + 7U) & 0xFFU), blob_len);
    ((uint8_t*)hot_buf)[0] = (uint8_t)step;
    ((uint8_t*)hot_buf)[blob_len - 1U] = (uint8_t)(step ^ 0xA5U);
    assert(mf_kvstore_put_aligned(store, &k_hot, hot_buf, blob_len) == MF_KV_OK);
  }

  /* Also verify identical aligned_len with slightly varying non-4K payload_len
   * reuses in-place cleanly (508 KiB + 111 B -> 508 KiB + 3333 B, both 512 KiB aligned). */
  const uint32_t nlen_a = (508U * 1024U) + 111U;
  const uint32_t nlen_b = (508U * 1024U) + 3333U;
  memset(read_buf, 0x42, blob_len);
  assert(mf_kvstore_put_aligned(store, &k_non4k, read_buf, nlen_a) == MF_KV_OK);
  for (uint32_t step = 0U; step < 10U; ++step) {
    memset(read_buf, (int)(0x60U + step), blob_len);
    const uint32_t cur_len = (step & 1U) ? nlen_b : nlen_a;
    assert(mf_kvstore_put_aligned(store, &k_non4k, read_buf, cur_len) == MF_KV_OK);
  }

  mf_kvstore_stats_t st;
  mf_kvstore_get_stats(store, &st);
  assert(st.entry_count == 3U);
  assert(st.eviction_count == 0U);

  /* Bystander cold key MUST still be resident and bit-exact! */
  uint32_t got_len = 0U;
  memset(read_buf, 0, blob_len);
  assert(mf_kvstore_get_aligned(store, &k_cold, read_buf, blob_len, &got_len) ==
         MF_KV_OK);
  assert(got_len == blob_len && memcmp(cold_buf, read_buf, blob_len) == 0);

  /* Latest overwritten hot key MUST be bit-exact! */
  memset(read_buf, 0, blob_len);
  got_len = 0U;
  assert(mf_kvstore_get_aligned(store, &k_hot, read_buf, blob_len, &got_len) ==
         MF_KV_OK);
  assert(got_len == blob_len && memcmp(hot_buf, read_buf, blob_len) == 0);

  /* Latest non-4K key (step 9 => odd => nlen_b, filled with 0x69) MUST be bit-exact! */
  memset(read_buf, 0, blob_len);
  got_len = 0U;
  assert(mf_kvstore_get_aligned(store, &k_non4k, read_buf, blob_len, &got_len) ==
         MF_KV_OK);
  assert(got_len == nlen_b);
  for (uint32_t i = 0U; i < nlen_b; ++i) {
    assert(((const uint8_t*)read_buf)[i] == 0x69U);
  }

  /* Verify persistence across close/reopen with high_water_idx reload. */
  mf_kvstore_close(store);
  store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
  memset(read_buf, 0, blob_len);
  got_len = 0U;
  assert(mf_kvstore_get_aligned(store, &k_cold, read_buf, blob_len, &got_len) ==
         MF_KV_OK);
  assert(got_len == blob_len && memcmp(cold_buf, read_buf, blob_len) == 0);
  memset(read_buf, 0, blob_len);
  got_len = 0U;
  assert(mf_kvstore_get_aligned(store, &k_hot, read_buf, blob_len, &got_len) ==
         MF_KV_OK);
  assert(got_len == blob_len && memcmp(hot_buf, read_buf, blob_len) == 0);

  free(cold_buf);
  free(hot_buf);
  free(read_buf);
  mf_kvstore_close(store);
  cleanup_dir(dir);
}

static void test_aligned_16mib_512k_stripes_and_tail(void) {
  char dir[256];
  assert(make_temp_dir(dir, sizeof(dir), "s16m") != NULL);

  mf_nvme_optimal_config_v1 cfg =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  cfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
  cfg.daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.override_disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
  opts.segment_cap_bytes = 64ULL * 1024ULL * 1024ULL;
  opts.override_daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

  /* 1. Exact 16 MiB (32 x 512 KiB stripes -> full rQD=32 + post-io_mu final-stripe CRC32C). */
  const uint32_t len_exact = 16U * 1024U * 1024U;
  /* 2. 16 MiB + 1337 B (32 x 512 KiB stripes + 4 KiB padded tail block in 2-wave write). */
  const uint32_t len_tail = (16U * 1024U * 1024U) + 1337U;
  const size_t cap_tail = align_up_4k(len_tail);

  void* src = NULL;
  void* dst = NULL;
  assert(posix_memalign(&src, 4096U, cap_tail) == 0);
  assert(posix_memalign(&dst, 4096U, cap_tail) == 0);
  uint8_t* src_u8 = (uint8_t*)src;
  for (size_t i = 0U; i < cap_tail; i += 64U) {
    src_u8[i] = (uint8_t)((i * 97U + 23U) & 0xFFU);
  }
  src_u8[len_exact - 1U] = 0x3CU;
  for (size_t i = len_exact; i < len_tail; ++i) {
    src_u8[i] = (uint8_t)((i * 41U + 11U) & 0xFFU);
  }

  mf_kv_key_v1 k_exact =
      mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x401ULL, "exact16m", 8, 0, 0, 0);
  mf_kv_key_v1 k_tail =
      mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x401ULL, "tail16m", 7, 1, 0, 0);

  assert(mf_kvstore_put_aligned(store, &k_exact, src, len_exact) == MF_KV_OK);
  assert(mf_kvstore_put_aligned(store, &k_tail, src, len_tail) == MF_KV_OK);

  uint32_t got_len = 0U;
  memset(dst, 0, cap_tail);
  assert(mf_kvstore_get_aligned(store, &k_exact, dst, len_exact, &got_len) ==
         MF_KV_OK);
  assert(got_len == len_exact && memcmp(src, dst, len_exact) == 0);

  /* Case A (padded out_cap) on 16 MiB + 1337 B tail */
  memset(dst, 0xAA, cap_tail);
  got_len = 0U;
  assert(mf_kvstore_get_aligned(store, &k_tail, dst, (uint32_t)cap_tail,
                                &got_len) == MF_KV_OK);
  assert(got_len == len_tail && memcmp(src, dst, len_tail) == 0);

  /* Case B (exact out_cap + canary guard past len_tail) */
  memset(dst, 0xEE, cap_tail);
  got_len = 0U;
  assert(mf_kvstore_get_aligned(store, &k_tail, dst, len_tail, &got_len) ==
         MF_KV_OK);
  assert(got_len == len_tail && memcmp(src, dst, len_tail) == 0);
  for (size_t i = len_tail; i < cap_tail; ++i) {
    assert(((const uint8_t*)dst)[i] == 0xEEU);
  }

  /* Overwrite 16 MiB + 1337 B in-place and verify bit-exact readback. */
  src_u8[0] ^= 0xFFU;
  src_u8[len_tail - 1U] ^= 0xFFU;
  assert(mf_kvstore_put_aligned(store, &k_tail, src, len_tail) == MF_KV_OK);
  memset(dst, 0, cap_tail);
  got_len = 0U;
  assert(mf_kvstore_get_aligned(store, &k_tail, dst, (uint32_t)cap_tail,
                                &got_len) == MF_KV_OK);
  assert(got_len == len_tail && memcmp(src, dst, len_tail) == 0);

  mf_kvstore_stats_t st;
  mf_kvstore_get_stats(store, &st);
  assert(st.entry_count == 2U);
  assert(st.eviction_count == 0U);

  free(src);
  free(dst);
  mf_kvstore_close(store);
  cleanup_dir(dir);
}

static void fill_gen_pattern(uint8_t* buf, size_t len, uint8_t gen) {
  for (size_t i = 0U; i < len; ++i) {
    buf[i] = (uint8_t)(gen ^ ((i * 31U) & 0xFFU));
  }
}

static int verify_gen_pattern(const uint8_t* buf, size_t len) {
  if (len == 0U) return 1;
  const uint8_t gen = buf[0];
  for (size_t i = 0U; i < len; ++i) {
    if (buf[i] != (uint8_t)(gen ^ ((i * 31U) & 0xFFU))) {
      return 0;
    }
  }
  return 1;
}

typedef struct {
  mf_kvstore_t* store;
  const mf_kv_key_v1* keys;
  const uint32_t* lens;
  uint8_t* const* expected;
  uint32_t key_count;
  uint32_t rounds;
  int failed;
} disjoint_reader_ctx_t;

static void* disjoint_reader_thread(void* arg) {
  disjoint_reader_ctx_t* c = (disjoint_reader_ctx_t*)arg;
  uint32_t max_len = 0U;
  for (uint32_t i = 0U; i < c->key_count; ++i) {
    if (c->lens[i] > max_len) max_len = c->lens[i];
  }
  void* dst = NULL;
  if (posix_memalign(&dst, 4096U, align_up_4k(max_len)) != 0 || dst == NULL) {
    c->failed = 1;
    return NULL;
  }
  for (uint32_t r = 0U; r < c->rounds && !c->failed; ++r) {
    for (uint32_t i = 0U; i < c->key_count; ++i) {
      uint32_t got_len = 0U;
      int rc = mf_kvstore_get_aligned(c->store, &c->keys[i], dst,
                                      (uint32_t)align_up_4k(c->lens[i]), &got_len);
      if (rc != MF_KV_OK || got_len != c->lens[i] ||
          memcmp(dst, c->expected[i], c->lens[i]) != 0) {
        c->failed = 1;
        break;
      }
    }
  }
  free(dst);
  return NULL;
}

typedef struct {
  mf_kvstore_t* store;
  const mf_kv_key_v1* keys;
  const uint32_t* lens;
  uint8_t* const* bufs;
  uint32_t key_count;
  uint32_t rounds;
  int failed;
} disjoint_writer_ctx_t;

static void* disjoint_writer_thread(void* arg) {
  disjoint_writer_ctx_t* c = (disjoint_writer_ctx_t*)arg;
  for (uint32_t r = 0U; r < c->rounds && !c->failed; ++r) {
    for (uint32_t i = 0U; i < c->key_count; ++i) {
      const uint8_t gen = (uint8_t)(0x40U + r * 7U + i);
      fill_gen_pattern(c->bufs[i], c->lens[i], gen);
      int rc = mf_kvstore_put_aligned(c->store, &c->keys[i], c->bufs[i], c->lens[i]);
      if (rc != MF_KV_OK) {
        c->failed = 1;
        break;
      }
    }
  }
  return NULL;
}

typedef struct {
  mf_kvstore_t* store;
  mf_kv_key_v1 k_hot;
  mf_kv_key_v1 k_alt;
  uint32_t len_hot;
  uint32_t len_alt;
  uint32_t writer_steps;
  atomic_int stop;
  atomic_uint read_ok_count;
  atomic_uint erase_ok_count;
  atomic_int failed;
} same_key_stress_ctx_t;

static void* same_key_writer_thread(void* arg) {
  same_key_stress_ctx_t* c = (same_key_stress_ctx_t*)arg;
  void* buf_hot = NULL;
  void* buf_alt = NULL;
  if (posix_memalign(&buf_hot, 4096U, align_up_4k(c->len_hot)) != 0 ||
      posix_memalign(&buf_alt, 4096U, align_up_4k(c->len_alt)) != 0) {
    atomic_store(&c->failed, 1);
    atomic_store(&c->stop, 1);
    free(buf_hot);
    free(buf_alt);
    return NULL;
  }
  for (uint32_t step = 0U; step < c->writer_steps; ++step) {
    const uint8_t gen_h = (uint8_t)(1U + ((step * 3U) % 250U));
    const uint8_t gen_a = (uint8_t)(1U + ((step * 5U + 11U) % 250U));
    fill_gen_pattern((uint8_t*)buf_hot, c->len_hot, gen_h);
    fill_gen_pattern((uint8_t*)buf_alt, c->len_alt, gen_a);
    if (mf_kvstore_put_aligned(c->store, &c->k_hot, buf_hot, c->len_hot) != MF_KV_OK ||
        mf_kvstore_put_aligned(c->store, &c->k_alt, buf_alt, c->len_alt) != MF_KV_OK) {
      atomic_store(&c->failed, 1);
      break;
    }
  }
  atomic_store(&c->stop, 1);
  free(buf_hot);
  free(buf_alt);
  return NULL;
}

static void* same_key_reader_thread(void* arg) {
  same_key_stress_ctx_t* c = (same_key_stress_ctx_t*)arg;
  const size_t cap = align_up_4k(c->len_alt > c->len_hot ? c->len_alt : c->len_hot);
  void* dst = NULL;
  if (posix_memalign(&dst, 4096U, cap) != 0 || dst == NULL) {
    atomic_store(&c->failed, 1);
    return NULL;
  }
  while (!atomic_load(&c->stop) && !atomic_load(&c->failed)) {
    uint32_t got_len = 0U;
    int rc = mf_kvstore_get_aligned(c->store, &c->k_hot, dst, (uint32_t)cap, &got_len);
    if (rc == MF_KV_OK) {
      if (got_len != c->len_hot || !verify_gen_pattern((const uint8_t*)dst, got_len)) {
        atomic_store(&c->failed, 1);
        break;
      }
      atomic_fetch_add(&c->read_ok_count, 1U);
    } else if (rc != MF_KV_ERR_NOT_FOUND) {
      atomic_store(&c->failed, 1);
      break;
    }

    got_len = 0U;
    rc = mf_kvstore_get_aligned(c->store, &c->k_alt, dst, (uint32_t)cap, &got_len);
    if (rc == MF_KV_OK) {
      if (got_len != c->len_alt || !verify_gen_pattern((const uint8_t*)dst, got_len)) {
        atomic_store(&c->failed, 1);
        break;
      }
      atomic_fetch_add(&c->read_ok_count, 1U);
    } else if (rc != MF_KV_ERR_NOT_FOUND) {
      atomic_store(&c->failed, 1);
      break;
    }
  }
  free(dst);
  return NULL;
}

static void* same_key_eraser_thread(void* arg) {
  same_key_stress_ctx_t* c = (same_key_stress_ctx_t*)arg;
  uint32_t iter = 0U;
  while (!atomic_load(&c->stop) && !atomic_load(&c->failed)) {
    uint32_t clen = 0U;
    if (mf_kvstore_contains(c->store, &c->k_hot, &clen) == 1 && clen != c->len_hot) {
      atomic_store(&c->failed, 1);
      break;
    }
    if (mf_kvstore_contains(c->store, &c->k_alt, &clen) == 1 && clen != c->len_alt) {
      atomic_store(&c->failed, 1);
      break;
    }
    if ((iter % 3U) == 0U) {
      int rc = mf_kvstore_erase(c->store, &c->k_hot);
      if (rc == MF_KV_OK) {
        atomic_fetch_add(&c->erase_ok_count, 1U);
      } else if (rc != MF_KV_ERR_NOT_FOUND) {
        atomic_store(&c->failed, 1);
        break;
      }
    }
    ++iter;
    usleep(500);
  }
  return NULL;
}

static void test_concurrent_full_duplex_dual_ring_and_same_key_stress(void) {
  /* Phase 1: Simultaneous disjoint 16 MiB + 1 MiB put_aligned & get_aligned (full-duplex QD=64). */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "duplex") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 256ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 2048ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 256ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 256ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 2048ULL * 1024ULL * 1024ULL;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t lens[4] = {
        16U * 1024U * 1024U,
        1U * 1024U * 1024U,
        16U * 1024U * 1024U,
        1U * 1024U * 1024U,
    };
    mf_kv_key_v1 rkeys[4];
    mf_kv_key_v1 wkeys[4];
    uint8_t* rbufs[4] = {NULL, NULL, NULL, NULL};
    uint8_t* wbufs[4] = {NULL, NULL, NULL, NULL};
    for (uint32_t i = 0U; i < 4U; ++i) {
      rkeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x501ULL, "rkey", 4, i, 0, 0);
      wkeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x502ULL, "wkey", 4, i, 0, 0);
      void* rp = NULL;
      void* wp = NULL;
      assert(posix_memalign(&rp, 4096U, lens[i]) == 0 && rp != NULL);
      assert(posix_memalign(&wp, 4096U, lens[i]) == 0 && wp != NULL);
      rbufs[i] = (uint8_t*)rp;
      wbufs[i] = (uint8_t*)wp;
      fill_gen_pattern(rbufs[i], lens[i], (uint8_t)(0x10U + i));
      assert(mf_kvstore_put_aligned(store, &rkeys[i], rbufs[i], lens[i]) == MF_KV_OK);
    }

    disjoint_reader_ctx_t rctx = {store, rkeys, lens, rbufs, 4U, 6U, 0};
    disjoint_writer_ctx_t wctx = {store, wkeys, lens, wbufs, 4U, 6U, 0};
    pthread_t rt, wt;
    assert(pthread_create(&rt, NULL, disjoint_reader_thread, &rctx) == 0);
    assert(pthread_create(&wt, NULL, disjoint_writer_thread, &wctx) == 0);
    assert(pthread_join(rt, NULL) == 0);
    assert(pthread_join(wt, NULL) == 0);
    assert(rctx.failed == 0);
    assert(wctx.failed == 0);

    /* Verify every disjoint read-set & write-set key bit-exact after concurrent run. */
    void* verify_buf = NULL;
    assert(posix_memalign(&verify_buf, 4096U, 16U * 1024U * 1024U) == 0);
    for (uint32_t i = 0U; i < 4U; ++i) {
      uint32_t got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &rkeys[i], verify_buf, lens[i], &got_len) ==
             MF_KV_OK);
      assert(got_len == lens[i] && memcmp(verify_buf, rbufs[i], lens[i]) == 0);
      got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &wkeys[i], verify_buf, lens[i], &got_len) ==
             MF_KV_OK);
      assert(got_len == lens[i] && memcmp(verify_buf, wbufs[i], lens[i]) == 0);
    }

    free(verify_buf);
    for (uint32_t i = 0U; i < 4U; ++i) {
      free(rbufs[i]);
      free(wbufs[i]);
    }
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase 2: Concurrent same-key overwrite + read + erase + wraparound extent overlap. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "samekey") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 8ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 512ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 8ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 8ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 512ULL * 1024ULL * 1024ULL;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    same_key_stress_ctx_t sctx;
    memset(&sctx, 0, sizeof(sctx));
    sctx.store = store;
    sctx.k_hot = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x601ULL, "hot", 3, 0, 0, 0);
    sctx.k_alt = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x601ULL, "alt", 3, 1, 0, 0);
    sctx.len_hot = 1U * 1024U * 1024U;
    sctx.len_alt = (1U * 1024U * 1024U) + 777U;
    sctx.writer_steps = 40U;
    atomic_init(&sctx.stop, 0);
    atomic_init(&sctx.read_ok_count, 0U);
    atomic_init(&sctx.erase_ok_count, 0U);
    atomic_init(&sctx.failed, 0);

    pthread_t wt, rt, et;
    assert(pthread_create(&wt, NULL, same_key_writer_thread, &sctx) == 0);
    assert(pthread_create(&rt, NULL, same_key_reader_thread, &sctx) == 0);
    assert(pthread_create(&et, NULL, same_key_eraser_thread, &sctx) == 0);
    assert(pthread_join(wt, NULL) == 0);
    assert(pthread_join(rt, NULL) == 0);
    assert(pthread_join(et, NULL) == 0);
    assert(atomic_load(&sctx.failed) == 0);
    assert(atomic_load(&sctx.read_ok_count) > 0U);

    /* Final index flush + clean reopen + bit-exact verify on k_alt. */
    assert(mf_kvstore_flush_index(store) == MF_KV_OK);
    mf_kvstore_close(store);
    store = NULL;

    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    void* dst = NULL;
    assert(posix_memalign(&dst, 4096U, align_up_4k(sctx.len_alt)) == 0);
    uint32_t got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &sctx.k_alt, dst,
                                  (uint32_t)align_up_4k(sctx.len_alt), &got_len) ==
           MF_KV_OK);
    assert(got_len == sctx.len_alt && verify_gen_pattern((const uint8_t*)dst, got_len));
    free(dst);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
}

typedef struct {
  mf_kvstore_t* store;
  mf_kv_key_v1 k_shared;
  mf_kv_key_v1 k_priv;
  uint32_t len_shared;
  uint32_t len_priv;
  uint32_t steps;
  uint8_t base_gen;
  atomic_int* failed;
} dual_overlap_writer_ctx_t;

static void* dual_overlap_writer_thread(void* arg) {
  dual_overlap_writer_ctx_t* c = (dual_overlap_writer_ctx_t*)arg;
  const size_t cap = align_up_4k(c->len_shared > c->len_priv ? c->len_shared : c->len_priv);
  void* buf = NULL;
  if (posix_memalign(&buf, 4096U, cap) != 0 || buf == NULL) {
    atomic_store(c->failed, 1);
    return NULL;
  }
  for (uint32_t step = 0U; step < c->steps && !atomic_load(c->failed); ++step) {
    const uint8_t g1 = (uint8_t)(1U + ((c->base_gen + step * 3U) % 250U));
    fill_gen_pattern((uint8_t*)buf, c->len_shared, g1);
    if (mf_kvstore_put_aligned(c->store, &c->k_shared, buf, c->len_shared) != MF_KV_OK) {
      atomic_store(c->failed, 1);
      break;
    }
    const uint8_t g2 = (uint8_t)(1U + ((c->base_gen + step * 5U + 7U) % 250U));
    fill_gen_pattern((uint8_t*)buf, c->len_priv, g2);
    if (mf_kvstore_put_aligned(c->store, &c->k_priv, buf, c->len_priv) != MF_KV_OK) {
      atomic_store(c->failed, 1);
      break;
    }
  }
  free(buf);
  return NULL;
}

typedef struct {
  mf_kvstore_t* store;
  const mf_kv_key_v1* keys;
  const uint32_t* lens;
  uint32_t key_count;
  atomic_int* stop;
  atomic_uint* read_ok_count;
  atomic_int* failed;
} dual_overlap_reader_ctx_t;

static void* dual_overlap_reader_thread(void* arg) {
  dual_overlap_reader_ctx_t* c = (dual_overlap_reader_ctx_t*)arg;
  uint32_t max_len = 0U;
  for (uint32_t i = 0U; i < c->key_count; ++i) {
    if (c->lens[i] > max_len) max_len = c->lens[i];
  }
  const size_t cap = align_up_4k(max_len);
  void* dst = NULL;
  if (posix_memalign(&dst, 4096U, cap) != 0 || dst == NULL) {
    atomic_store(c->failed, 1);
    return NULL;
  }
  while (!atomic_load(c->stop) && !atomic_load(c->failed)) {
    for (uint32_t i = 0U; i < c->key_count; ++i) {
      uint32_t got_len = 0U;
      int rc = mf_kvstore_get_aligned(c->store, &c->keys[i], dst, (uint32_t)cap, &got_len);
      if (rc == MF_KV_OK) {
        if (got_len != c->lens[i] || !verify_gen_pattern((const uint8_t*)dst, got_len)) {
          atomic_store(c->failed, 1);
          break;
        }
        atomic_fetch_add(c->read_ok_count, 1U);
      } else if (rc != MF_KV_ERR_NOT_FOUND) {
        atomic_store(c->failed, 1);
        break;
      }
    }
  }
  free(dst);
  return NULL;
}

static void test_concurrent_dual_lane_2r_2w_16mib_stress(void) {
  /* Phase A: 2 concurrent readers + 2 concurrent writers on 16 MiB blobs (4 threads). */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "dl2r2w") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 512ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 512ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 512ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t lens[4] = {
        16U * 1024U * 1024U,
        (16U * 1024U * 1024U) + 1337U,
        16U * 1024U * 1024U,
        (16U * 1024U * 1024U) + 777U,
    };
    mf_kv_key_v1 rkeys[4];
    mf_kv_key_v1 wkeys[4];
    uint8_t* rbufs[4] = {NULL, NULL, NULL, NULL};
    uint8_t* wbufs[4] = {NULL, NULL, NULL, NULL};
    for (uint32_t i = 0U; i < 4U; ++i) {
      rkeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x701ULL, "dlr", 3, i, 0, 0);
      wkeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x702ULL, "dlw", 3, i, 0, 0);
      void* rp = NULL;
      void* wp = NULL;
      assert(posix_memalign(&rp, 4096U, align_up_4k(lens[i])) == 0 && rp != NULL);
      assert(posix_memalign(&wp, 4096U, align_up_4k(lens[i])) == 0 && wp != NULL);
      rbufs[i] = (uint8_t*)rp;
      wbufs[i] = (uint8_t*)wp;
      fill_gen_pattern(rbufs[i], lens[i], (uint8_t)(0x20U + i));
      assert(mf_kvstore_put_aligned(store, &rkeys[i], rbufs[i], lens[i]) == MF_KV_OK);
    }

    disjoint_reader_ctx_t rctx0 = {store, &rkeys[0], &lens[0], &rbufs[0], 2U, 4U, 0};
    disjoint_reader_ctx_t rctx1 = {store, &rkeys[2], &lens[2], &rbufs[2], 2U, 4U, 0};
    disjoint_reader_ctx_t rctx2 = {store, &rkeys[0], &lens[0], &rbufs[0], 4U, 2U, 0};
    disjoint_writer_ctx_t wctx0 = {store, &wkeys[0], &lens[0], &wbufs[0], 2U, 3U, 0};
    disjoint_writer_ctx_t wctx1 = {store, &wkeys[2], &lens[2], &wbufs[2], 2U, 3U, 0};

    pthread_t rt0, rt1, rt2, wt0, wt1;
    assert(pthread_create(&rt0, NULL, disjoint_reader_thread, &rctx0) == 0);
    assert(pthread_create(&rt1, NULL, disjoint_reader_thread, &rctx1) == 0);
    assert(pthread_create(&rt2, NULL, disjoint_reader_thread, &rctx2) == 0);
    assert(pthread_create(&wt0, NULL, disjoint_writer_thread, &wctx0) == 0);
    assert(pthread_create(&wt1, NULL, disjoint_writer_thread, &wctx1) == 0);
    assert(pthread_join(rt0, NULL) == 0);
    assert(pthread_join(rt1, NULL) == 0);
    assert(pthread_join(rt2, NULL) == 0);
    assert(pthread_join(wt0, NULL) == 0);
    assert(pthread_join(wt1, NULL) == 0);
    assert(rctx0.failed == 0 && rctx1.failed == 0 && rctx2.failed == 0);
    assert(wctx0.failed == 0 && wctx1.failed == 0);

    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == 8U);
    assert(st.eviction_count == 0U);
    assert(st.live_bytes <= st.disk_quota_bytes);

    void* vbuf = NULL;
    assert(posix_memalign(&vbuf, 4096U, align_up_4k(lens[1])) == 0 && vbuf != NULL);
    for (uint32_t i = 0U; i < 4U; ++i) {
      uint32_t got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &rkeys[i], vbuf, (uint32_t)align_up_4k(lens[i]),
                                    &got_len) == MF_KV_OK);
      assert(got_len == lens[i] && memcmp(vbuf, rbufs[i], lens[i]) == 0);
      got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &wkeys[i], vbuf, (uint32_t)align_up_4k(lens[i]),
                                    &got_len) == MF_KV_OK);
      assert(got_len == lens[i] && memcmp(vbuf, wbufs[i], lens[i]) == 0);
    }

    free(vbuf);
    for (uint32_t i = 0U; i < 4U; ++i) {
      free(rbufs[i]);
      free(wbufs[i]);
    }
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase B: Tight-cap 2-writer + 2-reader same-key & wraparound extent-overlap torture. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "dlovlp") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 36ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 36ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 36ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    mf_kv_key_v1 keys[3];
    keys[0] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x801ULL, "shr", 3, 0, 0, 0);
    keys[1] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x801ULL, "pr0", 3, 1, 0, 0);
    keys[2] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x801ULL, "pr1", 3, 2, 0, 0);
    const uint32_t lens[3] = {
        16U * 1024U * 1024U,
        (16U * 1024U * 1024U) + 513U,
        16U * 1024U * 1024U,
    };

    atomic_int stop = 0;
    atomic_int failed = 0;
    atomic_uint read_ok = 0U;

    dual_overlap_writer_ctx_t w0 = {store, keys[0], keys[1], lens[0], lens[1], 8U, 10U, &failed};
    dual_overlap_writer_ctx_t w1 = {store, keys[0], keys[2], lens[0], lens[2], 8U, 90U, &failed};
    dual_overlap_reader_ctx_t r0 = {store, keys, lens, 3U, &stop, &read_ok, &failed};
    dual_overlap_reader_ctx_t r1 = {store, keys, lens, 3U, &stop, &read_ok, &failed};

    pthread_t wt0, wt1, rt0, rt1;
    assert(pthread_create(&wt0, NULL, dual_overlap_writer_thread, &w0) == 0);
    assert(pthread_create(&wt1, NULL, dual_overlap_writer_thread, &w1) == 0);
    assert(pthread_create(&rt0, NULL, dual_overlap_reader_thread, &r0) == 0);
    assert(pthread_create(&rt1, NULL, dual_overlap_reader_thread, &r1) == 0);
    assert(pthread_join(wt0, NULL) == 0);
    assert(pthread_join(wt1, NULL) == 0);
    atomic_store(&stop, 1);
    assert(pthread_join(rt0, NULL) == 0);
    assert(pthread_join(rt1, NULL) == 0);
    assert(atomic_load(&failed) == 0);
    assert(atomic_load(&read_ok) > 0U);

    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.live_bytes <= st.disk_quota_bytes);
    assert(mf_kvstore_flush_index(store) == MF_KV_OK);
    mf_kvstore_close(store);
    store = NULL;

    /* Reopen and verify every resident key is bit-exact and consistent. */
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    void* dst = NULL;
    assert(posix_memalign(&dst, 4096U, align_up_4k(lens[1])) == 0 && dst != NULL);
    uint32_t live_found = 0U;
    for (uint32_t i = 0U; i < 3U; ++i) {
      uint32_t got_len = 0U;
      int rc = mf_kvstore_get_aligned(store, &keys[i], dst, (uint32_t)align_up_4k(lens[i]),
                                      &got_len);
      if (rc == MF_KV_OK) {
        assert(got_len == lens[i] && verify_gen_pattern((const uint8_t*)dst, got_len));
        live_found++;
      } else {
        assert(rc == MF_KV_ERR_NOT_FOUND);
      }
    }
    assert(live_found >= 1U);
    free(dst);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
}

static void test_concurrent_4r_3w_and_large_cap(void) {
  /* Phase 1: Default segment_cap_bytes unblocks >128 GiB up to 256 GiB, bounded by disk_quota. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "cap160g") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 160ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 512ULL * 1024ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.segment_cap_bytes == 160ULL * 1024ULL * 1024ULL * 1024ULL);
    assert(st.disk_quota_bytes == 160ULL * 1024ULL * 1024ULL * 1024ULL);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "cap256g") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 320ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 512ULL * 1024ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.segment_cap_bytes == 256ULL * 1024ULL * 1024ULL * 1024ULL);
    assert(st.disk_quota_bytes == 320ULL * 1024ULL * 1024ULL * 1024ULL);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "cap80g") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 80ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 512ULL * 1024ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.segment_cap_bytes == 80ULL * 1024ULL * 1024ULL * 1024ULL);
    assert(st.disk_quota_bytes == 80ULL * 1024ULL * 1024ULL * 1024ULL);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "cap32g") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 128ULL * 1024ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.segment_cap_bytes == 32ULL * 1024ULL * 1024ULL * 1024ULL);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase 2: 4 concurrent readers + 3 concurrent writers (4R+3W) on 16 MiB blobs,
   * stressing all 3 write lanes + serialized prealloc_mu on fresh segment creation. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "dl4r3w") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 512ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 512ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 512ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t rlens[4] = {
        16U * 1024U * 1024U,
        (16U * 1024U * 1024U) + 1337U,
        16U * 1024U * 1024U,
        (16U * 1024U * 1024U) + 777U,
    };
    const uint32_t wlens[6] = {
        16U * 1024U * 1024U,
        (16U * 1024U * 1024U) + 513U,
        16U * 1024U * 1024U,
        (16U * 1024U * 1024U) + 911U,
        16U * 1024U * 1024U,
        (16U * 1024U * 1024U) + 123U,
    };
    mf_kv_key_v1 rkeys[4];
    mf_kv_key_v1 wkeys[6];
    uint8_t* rbufs[4] = {NULL, NULL, NULL, NULL};
    uint8_t* wbufs[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    for (uint32_t i = 0U; i < 4U; ++i) {
      rkeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x901ULL, "4r3w_r", 6, i, 0, 0);
      void* rp = NULL;
      assert(posix_memalign(&rp, 4096U, align_up_4k(rlens[i])) == 0 && rp != NULL);
      rbufs[i] = (uint8_t*)rp;
      fill_gen_pattern(rbufs[i], rlens[i], (uint8_t)(0x30U + i));
      assert(mf_kvstore_put_aligned(store, &rkeys[i], rbufs[i], rlens[i]) == MF_KV_OK);
    }
    for (uint32_t i = 0U; i < 6U; ++i) {
      wkeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x902ULL, "4r3w_w", 6, i, 0, 0);
      void* wp = NULL;
      assert(posix_memalign(&wp, 4096U, align_up_4k(wlens[i])) == 0 && wp != NULL);
      wbufs[i] = (uint8_t*)wp;
    }

    disjoint_reader_ctx_t rctx[4] = {
        {store, &rkeys[0], &rlens[0], &rbufs[0], 2U, 3U, 0},
        {store, &rkeys[2], &rlens[2], &rbufs[2], 2U, 3U, 0},
        {store, &rkeys[0], &rlens[0], &rbufs[0], 4U, 2U, 0},
        {store, &rkeys[1], &rlens[1], &rbufs[1], 3U, 2U, 0},
    };
    disjoint_writer_ctx_t wctx[3] = {
        {store, &wkeys[0], &wlens[0], &wbufs[0], 2U, 3U, 0},
        {store, &wkeys[2], &wlens[2], &wbufs[2], 2U, 3U, 0},
        {store, &wkeys[4], &wlens[4], &wbufs[4], 2U, 3U, 0},
    };

    pthread_t rt[4], wt[3];
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert(pthread_create(&rt[i], NULL, disjoint_reader_thread, &rctx[i]) == 0);
    }
    for (uint32_t i = 0U; i < 3U; ++i) {
      assert(pthread_create(&wt[i], NULL, disjoint_writer_thread, &wctx[i]) == 0);
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert(pthread_join(rt[i], NULL) == 0);
      assert(rctx[i].failed == 0);
    }
    for (uint32_t i = 0U; i < 3U; ++i) {
      assert(pthread_join(wt[i], NULL) == 0);
      assert(wctx[i].failed == 0);
    }

    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == 10U);
    assert(st.eviction_count == 0U);
    assert(st.live_bytes <= st.disk_quota_bytes);

    void* vbuf = NULL;
    assert(posix_memalign(&vbuf, 4096U, align_up_4k(rlens[1])) == 0 && vbuf != NULL);
    for (uint32_t i = 0U; i < 4U; ++i) {
      uint32_t got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &rkeys[i], vbuf, (uint32_t)align_up_4k(rlens[i]),
                                    &got_len) == MF_KV_OK);
      assert(got_len == rlens[i] && memcmp(vbuf, rbufs[i], rlens[i]) == 0);
    }
    for (uint32_t i = 0U; i < 6U; ++i) {
      uint32_t got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &wkeys[i], vbuf, (uint32_t)align_up_4k(wlens[i]),
                                    &got_len) == MF_KV_OK);
      assert(got_len == wlens[i] && memcmp(vbuf, wbufs[i], wlens[i]) == 0);
    }

    free(vbuf);
    for (uint32_t i = 0U; i < 4U; ++i) free(rbufs[i]);
    for (uint32_t i = 0U; i < 6U; ++i) free(wbufs[i]);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase 3: Tight-cap 3-writer + 2-reader same-key & wraparound extent-overlap torture. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "ovlp3w") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 52ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 52ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 52ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    mf_kv_key_v1 keys[4];
    keys[0] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x951ULL, "shr", 3, 0, 0, 0);
    keys[1] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x951ULL, "pr0", 3, 1, 0, 0);
    keys[2] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x951ULL, "pr1", 3, 2, 0, 0);
    keys[3] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0x951ULL, "pr2", 3, 3, 0, 0);
    const uint32_t lens[4] = {
        16U * 1024U * 1024U,
        (16U * 1024U * 1024U) + 513U,
        16U * 1024U * 1024U,
        (16U * 1024U * 1024U) + 257U,
    };

    atomic_int stop = 0;
    atomic_int failed = 0;
    atomic_uint read_ok = 0U;

    dual_overlap_writer_ctx_t w0 = {store, keys[0], keys[1], lens[0], lens[1], 6U, 10U, &failed};
    dual_overlap_writer_ctx_t w1 = {store, keys[0], keys[2], lens[0], lens[2], 6U, 80U, &failed};
    dual_overlap_writer_ctx_t w2 = {store, keys[0], keys[3], lens[0], lens[3], 6U, 150U, &failed};
    dual_overlap_reader_ctx_t r0 = {store, keys, lens, 4U, &stop, &read_ok, &failed};
    dual_overlap_reader_ctx_t r1 = {store, keys, lens, 4U, &stop, &read_ok, &failed};

    pthread_t wt0, wt1, wt2, rt0, rt1;
    assert(pthread_create(&wt0, NULL, dual_overlap_writer_thread, &w0) == 0);
    assert(pthread_create(&wt1, NULL, dual_overlap_writer_thread, &w1) == 0);
    assert(pthread_create(&wt2, NULL, dual_overlap_writer_thread, &w2) == 0);
    assert(pthread_create(&rt0, NULL, dual_overlap_reader_thread, &r0) == 0);
    assert(pthread_create(&rt1, NULL, dual_overlap_reader_thread, &r1) == 0);
    assert(pthread_join(wt0, NULL) == 0);
    assert(pthread_join(wt1, NULL) == 0);
    assert(pthread_join(wt2, NULL) == 0);
    atomic_store(&stop, 1);
    assert(pthread_join(rt0, NULL) == 0);
    assert(pthread_join(rt1, NULL) == 0);
    assert(atomic_load(&failed) == 0);
    assert(atomic_load(&read_ok) > 0U);

    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.live_bytes <= st.disk_quota_bytes);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
}

static void test_hash_index_churn_and_scale(void) {
  /* Phase 1: 2,560+ key scale, mixed put/put_aligned/put_from_fd, backward-shift
   * deletion churn, in-place overwrite (no duplicate hash entries), reopen rebuild,
   * and full erase -> empty-store write_head reset. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "hash") != NULL);

    const uint32_t kTotal = 2560U;
    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 512ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.max_entries = 4096U;
    opts.override_disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 64ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 512ULL * 1024ULL * 1024ULL;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    mf_kv_key_v1* keys = (mf_kv_key_v1*)calloc(kTotal, sizeof(*keys));
    assert(keys != NULL);
    void* buf = NULL;
    void* out = NULL;
    assert(posix_memalign(&buf, 4096U, 4096U) == 0 && buf != NULL);
    assert(posix_memalign(&out, 4096U, 4096U) == 0 && out != NULL);

    /* 1. Insert 2,560 keys (mix of v1 put and v2 put_aligned). */
    for (uint32_t i = 0U; i < kTotal; ++i) {
      keys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xA100ULL + (uint64_t)(i / 64U),
                                    "scale", 5, i, i & 7U, 0U);
      const uint8_t tag = (uint8_t)((i * 37U + 11U) & 0xFFU);
      if ((i & 3U) == 0U) {
        fill_gen_pattern((uint8_t*)buf, 128U, tag);
        assert(mf_kvstore_put(store, &keys[i], buf, 128U) == MF_KV_OK);
      } else {
        fill_gen_pattern((uint8_t*)buf, 4096U, tag);
        assert(mf_kvstore_put_aligned(store, &keys[i], buf, 4096U) == MF_KV_OK);
      }
    }

    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == kTotal);
    assert(st.eviction_count == 0U);

    /* Lookup all 2,560 keys and verify lengths + sampled data. */
    for (uint32_t i = 0U; i < kTotal; ++i) {
      uint32_t clen = 0U;
      const uint32_t expect_len = ((i & 3U) == 0U) ? 128U : 4096U;
      assert(mf_kvstore_contains(store, &keys[i], &clen) == 1);
      assert(clen == expect_len);
      if ((i % 31U) == 0U || i == kTotal - 1U) {
        uint32_t got = 0U;
        assert(mf_kvstore_get_aligned(store, &keys[i], out, 4096U, &got) == MF_KV_OK);
        assert(got == expect_len);
        const uint8_t tag = (uint8_t)((i * 37U + 11U) & 0xFFU);
        fill_gen_pattern((uint8_t*)buf, expect_len, tag);
        assert(memcmp(out, buf, expect_len) == 0);
      }
    }

    /* 2. Erase all 1,280 odd keys (stresses backward-shift deletion across clusters). */
    for (uint32_t i = 1U; i < kTotal; i += 2U) {
      assert(mf_kvstore_erase(store, &keys[i]) == MF_KV_OK);
      assert(mf_kvstore_erase(store, &keys[i]) == MF_KV_ERR_NOT_FOUND);
    }
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == kTotal / 2U);
    for (uint32_t i = 0U; i < kTotal; ++i) {
      uint32_t clen = 0U;
      if ((i & 1U) != 0U) {
        assert(mf_kvstore_contains(store, &keys[i], NULL) == 0);
      } else {
        const uint32_t expect_len = ((i & 3U) == 0U) ? 128U : 4096U;
        assert(mf_kvstore_contains(store, &keys[i], &clen) == 1);
        assert(clen == expect_len);
      }
    }

    /* 3. Overwrite all even put_aligned keys (i % 4 == 2) in-place; verify zero double-insert! */
    const uint64_t evicts_before_inplace = st.eviction_count;
    for (uint32_t i = 2U; i < kTotal; i += 4U) {
      const uint8_t new_tag = (uint8_t)(((i * 37U + 11U) ^ 0x5AU) & 0xFFU);
      fill_gen_pattern((uint8_t*)buf, 4096U, new_tag);
      assert(mf_kvstore_put_aligned(store, &keys[i], buf, 4096U) == MF_KV_OK);
    }
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == kTotal / 2U);
    assert(st.eviction_count == evicts_before_inplace);

    /* Erase 100 in-place-overwritten keys: if double-inserted, contains() would still return 1! */
    for (uint32_t k = 0U; k < 100U; ++k) {
      const uint32_t idx = 2U + k * 4U;
      assert(mf_kvstore_erase(store, &keys[idx]) == MF_KV_OK);
      assert(mf_kvstore_contains(store, &keys[idx], NULL) == 0);
    }
    /* Re-insert those 100 keys + first 640 odd keys (stresses free_slot_hint reuse). */
    for (uint32_t k = 0U; k < 100U; ++k) {
      const uint32_t idx = 2U + k * 4U;
      const uint8_t new_tag = (uint8_t)(((idx * 37U + 11U) ^ 0x5AU) & 0xFFU);
      fill_gen_pattern((uint8_t*)buf, 4096U, new_tag);
      assert(mf_kvstore_put_aligned(store, &keys[idx], buf, 4096U) == MF_KV_OK);
    }
    for (uint32_t k = 0U; k < 640U; ++k) {
      const uint32_t idx = 1U + k * 2U;
      const uint8_t tag = (uint8_t)((idx * 53U + 7U) & 0xFFU);
      fill_gen_pattern((uint8_t*)buf, 4096U, tag);
      assert(mf_kvstore_put_aligned(store, &keys[idx], buf, 4096U) == MF_KV_OK);
    }
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == (kTotal / 2U) + 640U);

    /* 4. Close and reopen: verify hash table + max_extent_end rebuild from index file. */
    mf_kvstore_close(store);
    store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == (kTotal / 2U) + 640U);
    for (uint32_t i = 0U; i < kTotal; ++i) {
      const int should_exist = ((i & 1U) == 0U) || (i < 1280U);
      uint32_t clen = 0U;
      assert(mf_kvstore_contains(store, &keys[i], &clen) == should_exist);
      if (should_exist && ((i % 29U) == 0U || i == 2U || i == 1279U)) {
        const uint32_t expect_len = ((i & 3U) == 0U) ? 128U : 4096U;
        assert(clen == expect_len);
        uint32_t got = 0U;
        assert(mf_kvstore_get_aligned(store, &keys[i], out, 4096U, &got) == MF_KV_OK);
        assert(got == expect_len);
        uint8_t expect_tag = 0U;
        if ((i & 1U) != 0U) {
          expect_tag = (uint8_t)((i * 53U + 7U) & 0xFFU);
        } else if ((i & 3U) == 2U) {
          expect_tag = (uint8_t)(((i * 37U + 11U) ^ 0x5AU) & 0xFFU);
        } else {
          expect_tag = (uint8_t)((i * 37U + 11U) & 0xFFU);
        }
        fill_gen_pattern((uint8_t*)buf, expect_len, expect_tag);
        assert(memcmp(out, buf, expect_len) == 0);
      }
    }

    /* 5. Verify put_from_fd inserts cleanly into hash table and erases cleanly. */
    {
      int mfd = memfd_create("kv_hash_mfd", 0U);
      assert(mfd >= 0);
      fill_gen_pattern((uint8_t*)buf, 4096U, 0xC3U);
      assert(write(mfd, buf, 4096U) == 4096);
      assert(lseek(mfd, 0, SEEK_SET) == 0);
      mf_kv_key_v1 k_mfd =
          mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 0xFEEDULL, "mfdhash", 7, 0, 0, 1U);
      assert(mf_kvstore_put_from_fd(store, &k_mfd, mfd) == MF_KV_OK);
      uint32_t got = 0U;
      assert(mf_kvstore_get_aligned(store, &k_mfd, out, 4096U, &got) == MF_KV_OK);
      assert(got == 4096U && memcmp(out, buf, 4096U) == 0);
      assert(mf_kvstore_erase(store, &k_mfd) == MF_KV_OK);
      assert(mf_kvstore_contains(store, &k_mfd, NULL) == 0);
      close(mfd);
    }

    /* 6. Erase every remaining key and verify empty-store state. */
    for (uint32_t i = 0U; i < kTotal; ++i) {
      const int should_exist = ((i & 1U) == 0U) || (i < 1280U);
      int rc = mf_kvstore_erase(store, &keys[i]);
      assert(rc == (should_exist ? MF_KV_OK : MF_KV_ERR_NOT_FOUND));
    }
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == 0U);
    assert(st.live_bytes == 0ULL);

    free(out);
    free(buf);
    free(keys);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase 2: Tight-cap wraparound overlap eviction & empty-store write_head reset verification. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "wraprst") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 2ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 128ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.max_entries = 128U;
    opts.override_disk_quota_bytes = 2ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 2ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 128ULL * 1024ULL * 1024ULL;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t blob_len = 256U * 1024U; /* 260 KiB aligned with 4 KiB header */
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, blob_len) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, blob_len) == 0 && dst != NULL);

    mf_kv_key_v1 wkeys[8];
    for (uint32_t i = 0U; i < 8U; ++i) {
      wkeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB200ULL, "wrap", 4, i, 0, 0U);
      fill_gen_pattern((uint8_t*)src, blob_len, (uint8_t)(0x10U + i));
      assert(mf_kvstore_put_aligned(store, &wkeys[i], src, blob_len) == MF_KV_OK);
    }
    /* 7 * 260 KiB = 1820 KiB <= 2048 KiB; 8th key wraps to offset 0 and MUST evict key 0! */
    assert(mf_kvstore_contains(store, &wkeys[0], NULL) == 0);
    for (uint32_t i = 1U; i < 8U; ++i) {
      uint32_t got = 0U;
      assert(mf_kvstore_get_aligned(store, &wkeys[i], dst, blob_len, &got) == MF_KV_OK);
      assert(got == blob_len);
      fill_gen_pattern((uint8_t*)src, blob_len, (uint8_t)(0x10U + i));
      assert(memcmp(dst, src, blob_len) == 0);
    }

    /* Erase all live keys -> triggers empty-store write_head = 0 & max_extent_end = 0 reset! */
    for (uint32_t i = 1U; i < 8U; ++i) {
      assert(mf_kvstore_erase(store, &wkeys[i]) == MF_KV_OK);
    }
    mf_kvstore_stats_t st_empty;
    mf_kvstore_get_stats(store, &st_empty);
    assert(st_empty.entry_count == 0U);

    /* Now insert 7 fresh 256 KiB keys: because write_head reset to 0, ZERO wraparound
     * evictions occur across all 7 inserts! */
    const uint64_t evicts_at_empty = st_empty.eviction_count;
    for (uint32_t i = 0U; i < 7U; ++i) {
      fill_gen_pattern((uint8_t*)src, blob_len, (uint8_t)(0x80U + i));
      assert(mf_kvstore_put_aligned(store, &wkeys[i], src, blob_len) == MF_KV_OK);
    }
    mf_kvstore_stats_t st_after;
    mf_kvstore_get_stats(store, &st_after);
    assert(st_after.entry_count == 7U);
    assert(st_after.eviction_count == evicts_at_empty);
    for (uint32_t i = 0U; i < 7U; ++i) {
      uint32_t got = 0U;
      assert(mf_kvstore_get_aligned(store, &wkeys[i], dst, blob_len, &got) == MF_KV_OK);
      assert(got == blob_len);
      fill_gen_pattern((uint8_t*)src, blob_len, (uint8_t)(0x80U + i));
      assert(memcmp(dst, src, blob_len) == 0);
    }

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
}

static void test_concurrent_4r_4w_and_4stripe_defer(void) {
  /* Phase 1: 4 concurrent readers + 4 concurrent writers (4R+4W) exercising all 4 write
   * lanes, all 4 read lanes, and the 4-stripe (4 MiB) deferred CRC32C path across
   * n_pay <= 4, n_pay == 5 (non-4K tail), n_pay == 8, and n_pay == 16. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "dl4r4w") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 512ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 512ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 512ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t rlens[4] = {
        3U * 1024U * 1024U + 137U, /* n_pay = 4 (all 4 stripes deferred) */
        4U * 1024U * 1024U,        /* n_pay = 4 (exact 4 MiB deferred) */
        5U * 1024U * 1024U + 777U, /* n_pay = 6 (2 streamed + 4 deferred) */
        8U * 1024U * 1024U,        /* n_pay = 8 (4 streamed + 4 deferred) */
    };
    const uint32_t wlens[8] = {
        4U * 1024U * 1024U,
        (5U * 1024U * 1024U) + 333U,
        8U * 1024U * 1024U,
        (4U * 1024U * 1024U) + 123U,
        16U * 1024U * 1024U,
        (3U * 1024U * 1024U) + 911U,
        8U * 1024U * 1024U,
        (6U * 1024U * 1024U) + 513U,
    };
    mf_kv_key_v1 rkeys[4];
    mf_kv_key_v1 wkeys[8];
    uint8_t* rbufs[4] = {NULL, NULL, NULL, NULL};
    uint8_t* wbufs[8] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};
    for (uint32_t i = 0U; i < 4U; ++i) {
      rkeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xC101ULL, "4r4w_r", 6, i, 0, 0);
      void* rp = NULL;
      assert(posix_memalign(&rp, 4096U, align_up_4k(rlens[i])) == 0 && rp != NULL);
      rbufs[i] = (uint8_t*)rp;
      fill_gen_pattern(rbufs[i], rlens[i], (uint8_t)(0x40U + i));
      assert(mf_kvstore_put_aligned(store, &rkeys[i], rbufs[i], rlens[i]) == MF_KV_OK);
    }
    for (uint32_t i = 0U; i < 8U; ++i) {
      wkeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xC102ULL, "4r4w_w", 6, i, 0, 0);
      void* wp = NULL;
      assert(posix_memalign(&wp, 4096U, align_up_4k(wlens[i])) == 0 && wp != NULL);
      wbufs[i] = (uint8_t*)wp;
    }

    disjoint_reader_ctx_t rctx[4] = {
        {store, &rkeys[0], &rlens[0], &rbufs[0], 2U, 3U, 0},
        {store, &rkeys[2], &rlens[2], &rbufs[2], 2U, 3U, 0},
        {store, &rkeys[0], &rlens[0], &rbufs[0], 4U, 2U, 0},
        {store, &rkeys[1], &rlens[1], &rbufs[1], 3U, 2U, 0},
    };
    disjoint_writer_ctx_t wctx[4] = {
        {store, &wkeys[0], &wlens[0], &wbufs[0], 2U, 2U, 0},
        {store, &wkeys[2], &wlens[2], &wbufs[2], 2U, 2U, 0},
        {store, &wkeys[4], &wlens[4], &wbufs[4], 2U, 2U, 0},
        {store, &wkeys[6], &wlens[6], &wbufs[6], 2U, 2U, 0},
    };

    pthread_t rt[4], wt[4];
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert(pthread_create(&rt[i], NULL, disjoint_reader_thread, &rctx[i]) == 0);
      assert(pthread_create(&wt[i], NULL, disjoint_writer_thread, &wctx[i]) == 0);
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert(pthread_join(rt[i], NULL) == 0);
      assert(rctx[i].failed == 0);
      assert(pthread_join(wt[i], NULL) == 0);
      assert(wctx[i].failed == 0);
    }

    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == 12U);
    assert(st.eviction_count == 0U);
    assert(st.live_bytes <= st.disk_quota_bytes);

    void* vbuf = NULL;
    assert(posix_memalign(&vbuf, 4096U, 16U * 1024U * 1024U + 4096U) == 0 && vbuf != NULL);
    for (uint32_t i = 0U; i < 4U; ++i) {
      uint32_t got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &rkeys[i], vbuf, (uint32_t)align_up_4k(rlens[i]),
                                    &got_len) == MF_KV_OK);
      assert(got_len == rlens[i] && memcmp(vbuf, rbufs[i], rlens[i]) == 0);
    }
    for (uint32_t i = 0U; i < 8U; ++i) {
      uint32_t got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &wkeys[i], vbuf, (uint32_t)align_up_4k(wlens[i]),
                                    &got_len) == MF_KV_OK);
      assert(got_len == wlens[i] && memcmp(vbuf, wbufs[i], wlens[i]) == 0);
    }

    free(vbuf);
    for (uint32_t i = 0U; i < 4U; ++i) free(rbufs[i]);
    for (uint32_t i = 0U; i < 8U; ++i) free(wbufs[i]);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase 2: Corrupt-byte detection inside the 4-stripe (4 MiB) deferred CRC32C tail. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "def4crc") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 32ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t len6m = 6U * 1024U * 1024U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, len6m) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, len6m) == 0 && dst != NULL);
    fill_gen_pattern((uint8_t*)src, len6m, 0x5AU);

    mf_kv_key_v1 k6m =
        mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xC201ULL, "def6m", 5, 0, 0, 0);
    assert(mf_kvstore_put_aligned(store, &k6m, src, len6m) == MF_KV_OK);
    mf_kvstore_close(store);
    store = NULL;

    /* Flip 1 byte in stripe #3 (offset 4096 hdr + 3 MiB + 77), inside deferred tail [2..6 MiB). */
    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    int sfd = open(seg_path, O_RDWR);
    assert(sfd >= 0);
    const off_t flip_off = (off_t)(4096U + (3U * 1024U * 1024U) + 77U);
    uint8_t b = 0U;
    assert(pread(sfd, &b, 1, flip_off) == 1);
    b ^= 0xFFU;
    assert(pwrite(sfd, &b, 1, flip_off) == 1);
    assert(fsync(sfd) == 0);
    close(sfd);

    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    uint32_t got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k6m, dst, len6m, &got_len) == MF_KV_ERR_CORRUPT);

    free(src);
    free(dst);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
}

static void test_2mib_stripe_pipelined_write_and_recovery(void) {
  /* Phase 1: Multi-lane 2 MiB stripe + single-batch small (<= 256 KiB) + pipelined large
   * (> 256 KiB, up to 20 MiB) writes across io_uring AND pread/pwrite fallback, followed by
   * close/reopen persistence recovery & bit-exact verification. */
  const uint32_t engines[2] = {MF_NVME_ENGINE_IO_URING, MF_NVME_ENGINE_PREAD};
  for (uint32_t eidx = 0U; eidx < 2U; ++eidx) {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), eidx == 0U ? "s2m_ur" : "s2m_pr") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.io_engine = engines[eidx];
    cfg.disk_quota_bytes = 256ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 2048ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 256ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 256ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 2048ULL * 1024ULL * 1024ULL;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t lens[8] = {
        4096U,                          /* single-batch small exact 4K */
        (64U * 1024U) + 333U,           /* single-batch small with partial tail */
        256U * 1024U,                   /* single-batch exact 256 KiB boundary */
        2U * 1024U * 1024U,             /* exact 1x 2 MiB stripe */
        (2U * 1024U * 1024U) + 137U,    /* 1x 2 MiB stripe + partial tail */
        6U * 1024U * 1024U,             /* 3x 2 MiB stripes (2 streamed + 1 deferred) */
        (16U * 1024U * 1024U) + 911U,   /* 8x 2 MiB stripes + partial tail */
        20U * 1024U * 1024U,            /* 10x 2 MiB stripes (batch completion >= 8 inflight) */
    };
    mf_kv_key_v1 keys[8];
    uint8_t* bufs[8] = {NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};
    for (uint32_t i = 0U; i < 8U; ++i) {
      keys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xD100ULL + eidx, "s2mib", 5, i, 0, 0);
      void* p = NULL;
      assert(posix_memalign(&p, 4096U, align_up_4k(lens[i])) == 0 && p != NULL);
      bufs[i] = (uint8_t*)p;
    }

    /* Write concurrently across all 4 write lanes (2 keys per thread, 2 rounds -> in-place reuse). */
    disjoint_writer_ctx_t wctx[4] = {
        {store, &keys[0], &lens[0], &bufs[0], 2U, 2U, 0},
        {store, &keys[2], &lens[2], &bufs[2], 2U, 2U, 0},
        {store, &keys[4], &lens[4], &bufs[4], 2U, 2U, 0},
        {store, &keys[6], &lens[6], &bufs[6], 2U, 2U, 0},
    };
    pthread_t wt[4];
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert(pthread_create(&wt[i], NULL, disjoint_writer_thread, &wctx[i]) == 0);
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert(pthread_join(wt[i], NULL) == 0);
      assert(wctx[i].failed == 0);
    }

    /* Flush index, close store, and reopen to verify durable v2 persistence & CRC integrity! */
    assert(mf_kvstore_flush_index(store) == MF_KV_OK);
    mf_kvstore_close(store);
    store = NULL;

    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    disjoint_reader_ctx_t rctx[4] = {
        {store, &keys[0], &lens[0], &bufs[0], 2U, 2U, 0},
        {store, &keys[2], &lens[2], &bufs[2], 2U, 2U, 0},
        {store, &keys[4], &lens[4], &bufs[4], 2U, 2U, 0},
        {store, &keys[6], &lens[6], &bufs[6], 2U, 2U, 0},
    };
    pthread_t rt[4];
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert(pthread_create(&rt[i], NULL, disjoint_reader_thread, &rctx[i]) == 0);
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert(pthread_join(rt[i], NULL) == 0);
      assert(rctx[i].failed == 0);
    }

    for (uint32_t i = 0U; i < 8U; ++i) free(bufs[i]);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase 2: Corrupt-byte detection in BOTH leading streamed 2 MiB stripe AND trailing
   * 1-stripe (2 MiB) deferred CRC32C tail, plus single-batch <= 256 KiB write. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "s2mcrc") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 32ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t len_sm = (64U * 1024U) + 333U; /* offset 0, aligned = 4K hdr + 68K = 72K */
    const uint32_t len6m = 6U * 1024U * 1024U;    /* offset 72K, aligned = 4K hdr + 6 MiB */
    const uint64_t off_k2 = 4096ULL + align_up_4k(len_sm);
    const uint64_t off_k3 = off_k2 + 4096ULL + len6m;

    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, len6m) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, len6m) == 0 && dst != NULL);
    fill_gen_pattern((uint8_t*)src, len6m, 0x73U);

    mf_kv_key_v1 k_sm = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xD201ULL, "sm", 2, 0, 0, 0);
    mf_kv_key_v1 k_lead = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xD201ULL, "lead", 4, 1, 0, 0);
    mf_kv_key_v1 k_tail = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xD201ULL, "tail", 4, 2, 0, 0);
    assert(mf_kvstore_put_aligned(store, &k_sm, src, len_sm) == MF_KV_OK);
    assert(mf_kvstore_put_aligned(store, &k_lead, src, len6m) == MF_KV_OK);
    assert(mf_kvstore_put_aligned(store, &k_tail, src, len6m) == MF_KV_OK);
    mf_kvstore_close(store);
    store = NULL;

    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    int sfd = open(seg_path, O_RDWR);
    assert(sfd >= 0);
    const off_t flips[3] = {
        (off_t)(4096ULL + 64ULL * 1024ULL + 100ULL),             /* small tail byte */
        (off_t)(off_k2 + 4096ULL + (1U * 1024U * 1024U) + 19U),  /* leading 2 MiB stripe */
        (off_t)(off_k3 + 4096ULL + (5U * 1024U * 1024U) + 77U),  /* deferred final 2 MiB stripe */
    };
    for (int i = 0; i < 3; ++i) {
      uint8_t b = 0U;
      assert(pread(sfd, &b, 1, flips[i]) == 1);
      b ^= 0xFFU;
      assert(pwrite(sfd, &b, 1, flips[i]) == 1);
    }
    assert(fsync(sfd) == 0);
    close(sfd);

    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    uint32_t got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k_sm, dst, (uint32_t)align_up_4k(len_sm), &got_len) ==
           MF_KV_ERR_CORRUPT);
    assert(mf_kvstore_get_aligned(store, &k_lead, dst, len6m, &got_len) == MF_KV_ERR_CORRUPT);
    assert(mf_kvstore_get_aligned(store, &k_tail, dst, len6m, &got_len) == MF_KV_ERR_CORRUPT);

    free(src);
    free(dst);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
}

static void test_64gib_reserve_cap_unlocks_128gib_quota(void) {
  const uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
  mf_nvme_device_info_v1 info;
  memset(&info, 0, sizeof(info));
  info.struct_size = (uint32_t)sizeof(info);
  info.schema_version = MF_KVTIER_SCHEMA_VERSION;
  info.is_nvme = 1U;
  info.controller_live = 1U;
  info.io_uring_enabled = 1U;
  info.o_direct_supported = 1U;
  info.fs_total_bytes = 950ULL * kGiB;
  info.fs_avail_bytes = 254ULL * kGiB;
  info.host_mem_avail_bytes = 16ULL * kGiB;

  mf_nvme_policy_bounds_v1 bounds;
  mf_nvme_policy_bounds_init_default(&bounds);
  mf_nvme_optimal_config_v1 cfg;
  mf_nvme_analyze_optimal_config(&info, NULL, MF_NVME_HEALTH_HEALTHY, 0ULL, &bounds, &cfg);
  /* reserve = max(32 GiB, min(15% * 950 GiB, 64 GiB)) = 64 GiB;
   * usable = 254 - 64 = 190 GiB; 75% * 190 = 142.5 GiB (now unblocked past 128 GiB!). */
  assert(cfg.disk_quota_bytes == (190ULL * kGiB / 4ULL) * 3ULL);

  /* Very large free space (450 GiB free): usable = 386 GiB; 75% = 289.5 GiB -> capped at 256 GiB! */
  info.fs_avail_bytes = 450ULL * kGiB;
  mf_nvme_analyze_optimal_config(&info, NULL, MF_NVME_HEALTH_HEALTHY, 0ULL, &bounds, &cfg);
  assert(cfg.disk_quota_bytes == 256ULL * kGiB);
  info.fs_avail_bytes = 254ULL * kGiB;

  /* Smaller drive (200 GiB total, 100 GiB free): 15% = 30 GiB < 32 GiB floor -> reserve = 32 GiB,
   * usable = 68 GiB -> 75% * 68 = 51 GiB. */
  info.fs_total_bytes = 200ULL * kGiB;
  info.fs_avail_bytes = 100ULL * kGiB;
  mf_nvme_analyze_optimal_config(&info, NULL, MF_NVME_HEALTH_HEALTHY, 0ULL, &bounds, &cfg);
  assert(cfg.disk_quota_bytes == 51ULL * kGiB);

  /* Explicit min_free_disk_bytes > 64 GiB (e.g. 100 GiB) MUST still be honored! */
  info.fs_total_bytes = 950ULL * kGiB;
  info.fs_avail_bytes = 254ULL * kGiB;
  bounds.min_free_disk_bytes = 100ULL * kGiB;
  mf_nvme_analyze_optimal_config(&info, NULL, MF_NVME_HEALTH_HEALTHY, 0ULL, &bounds, &cfg);
  /* usable = 254 - 100 = 154 GiB; 75% * 154 = 115.5 GiB */
  assert(cfg.disk_quota_bytes == (154ULL * kGiB / 4ULL) * 3ULL);
}

static void test_ephemeral_no_crc_mode_and_6r4w_stress(void) {
  /* Phase 1: Exact 16 MiB offsets (zero +4 KiB header drift), non-4 KiB tails with
   * canary guard, zero-len, unaligned put/get, memfd roundtrip, in-place overwrite,
   * quota eviction, and clean restart (no persistent recovery). */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "eph_core") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 96ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 2048ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 96ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 96ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 2048ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    assert(mf_kvstore_is_ephemeral(store) == 1);

    /* 1. Put 3 x exact 16 MiB tensors: verify ZERO +4 KiB header overhead and exact
     *    on-disk offsets 0, 16 MiB, 32 MiB! */
    const uint32_t k16M = 16U * 1024U * 1024U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k16M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k16M) == 0 && dst != NULL);

    mf_kv_key_v1 k16[3];
    for (uint32_t i = 0U; i < 3U; ++i) {
      k16[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xE101ULL, "t16m", 4, i, 0, 0);
      fill_gen_pattern((uint8_t*)src, k16M, (uint8_t)(0x20U + i * 17U));
      assert(mf_kvstore_put_aligned(store, &k16[i], src, k16M) == MF_KV_OK);
    }

    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == 3U);
    assert(st.live_bytes == (uint64_t)k16M * 3ULL); /* Exact 48 MiB, 0 header bytes! */

    /* Directly inspect kvstore.seg at exact 0, 16 MiB, 32 MiB offsets (zero +4 KiB drift). */
    {
      char seg_path[512];
      snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
      int sfd = open(seg_path, O_RDONLY);
      assert(sfd >= 0);
      uint8_t sample[64];
      uint8_t expect[64];
      for (uint32_t i = 0U; i < 3U; ++i) {
        assert(pread(sfd, sample, sizeof(sample), (off_t)((uint64_t)i * k16M)) ==
               (ssize_t)sizeof(sample));
        fill_gen_pattern(expect, sizeof(expect), (uint8_t)(0x20U + i * 17U));
        assert(memcmp(sample, expect, sizeof(sample)) == 0);
      }
      close(sfd);
    }

    for (uint32_t i = 0U; i < 3U; ++i) {
      uint32_t got_len = 0U;
      memset(dst, 0, k16M);
      assert(mf_kvstore_get_aligned(store, &k16[i], dst, k16M, &got_len) == MF_KV_OK);
      assert(got_len == k16M);
      fill_gen_pattern((uint8_t*)src, k16M, (uint8_t)(0x20U + i * 17U));
      assert(memcmp(dst, src, k16M) == 0);
    }

    /* 2. In-place overwrite reuse on 16 MiB tensor: 0 evictions, exact readback. */
    fill_gen_pattern((uint8_t*)src, k16M, 0x99U);
    assert(mf_kvstore_put_aligned(store, &k16[1], src, k16M) == MF_KV_OK);
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == 3U && st.eviction_count == 0U);
    assert(st.live_bytes == (uint64_t)k16M * 3ULL);
    {
      uint32_t got_len = 0U;
      memset(dst, 0, k16M);
      assert(mf_kvstore_get_aligned(store, &k16[1], dst, k16M, &got_len) == MF_KV_OK);
      assert(got_len == k16M && memcmp(dst, src, k16M) == 0);
    }

    /* 3. Non-4 KiB tails (>4K and <4K): Case A padded + Case B exact out_cap canary guard. */
    const uint32_t tail_lens[2] = {(4U * 1024U * 1024U) + 1337U, 777U};
    for (uint32_t ti = 0U; ti < 2U; ++ti) {
      const uint32_t tlen = tail_lens[ti];
      const size_t tcap = align_up_4k(tlen);
      void* tsrc = NULL;
      void* tdst = NULL;
      assert(posix_memalign(&tsrc, 4096U, tcap) == 0 && tsrc != NULL);
      assert(posix_memalign(&tdst, 4096U, tcap) == 0 && tdst != NULL);
      memset(tsrc, 0x55, tcap);
      fill_gen_pattern((uint8_t*)tsrc, tlen, (uint8_t)(0x60U + ti * 13U));
      mf_kv_key_v1 kt = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xE102ULL, "tail", 4, ti, 0, 0);
      assert(mf_kvstore_put_aligned(store, &kt, tsrc, tlen) == MF_KV_OK);

      uint32_t got_len = 0U;
      memset(tdst, 0xAA, tcap);
      assert(mf_kvstore_get_aligned(store, &kt, tdst, (uint32_t)tcap, &got_len) == MF_KV_OK);
      assert(got_len == tlen && memcmp(tsrc, tdst, tlen) == 0);

      memset(tdst, 0xCC, tcap);
      got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &kt, tdst, tlen, &got_len) == MF_KV_OK);
      assert(got_len == tlen && memcmp(tsrc, tdst, tlen) == 0);
      for (size_t b = tlen; b < tcap; ++b) {
        assert(((const uint8_t*)tdst)[b] == 0xCCU);
      }

      /* Also verify regular mf_kvstore_get & get_to_mapped_fd on headerless entry. */
      memset(tdst, 0, tcap);
      got_len = 0U;
      assert(mf_kvstore_get(store, &kt, tdst, tlen, &got_len) == MF_KV_OK);
      assert(got_len == tlen && memcmp(tsrc, tdst, tlen) == 0);

      int mfd = memfd_create("eph_dst", 0U);
      assert(mfd >= 0);
      void* pmap = NULL;
      size_t pcap = 0U;
      got_len = 0U;
      assert(mf_kvstore_get_to_mapped_fd(store, &kt, mfd, &pmap, &pcap, &got_len) == MF_KV_OK);
      assert(got_len == tlen && pmap != NULL && memcmp(tsrc, pmap, tlen) == 0);
      munmap(pmap, pcap);
      close(mfd);

      free(tsrc);
      free(tdst);
    }

    /* 4. Zero-length and unaligned put/get in ephemeral mode. */
    mf_kv_key_v1 kzero = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xE103ULL, "z", 1, 0, 0, 0);
    assert(mf_kvstore_put_aligned(store, &kzero, NULL, 0U) == MF_KV_OK);
    uint32_t got_len = 77U;
    assert(mf_kvstore_get_aligned(store, &kzero, NULL, 0U, &got_len) == MF_KV_OK);
    assert(got_len == 0U);

    uint8_t unal_src[5000], unal_dst[5000];
    fill_gen_pattern(unal_src + 11U, 4500U, 0x7DU);
    mf_kv_key_v1 kunal = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xE104ULL, "un", 2, 0, 0, 0);
    assert(mf_kvstore_put(store, &kunal, unal_src + 11U, 4500U) == MF_KV_OK);
    memset(unal_dst, 0, sizeof(unal_dst));
    got_len = 0U;
    assert(mf_kvstore_get(store, &kunal, unal_dst + 7U, 4500U, &got_len) == MF_KV_OK);
    assert(got_len == 4500U && memcmp(unal_src + 11U, unal_dst + 7U, 4500U) == 0);

    /* 5. Quota eviction in ephemeral mode: push 6 more x 16 MiB (> 96 MiB quota). */
    for (uint32_t i = 0U; i < 6U; ++i) {
      mf_kv_key_v1 ke = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xE105ULL, "ev", 2, i, 0, 0);
      fill_gen_pattern((uint8_t*)src, k16M, (uint8_t)(0xB0U + i));
      assert(mf_kvstore_put_aligned(store, &ke, src, k16M) == MF_KV_OK);
    }
    mf_kvstore_get_stats(store, &st);
    assert(st.eviction_count > 0U);
    assert(st.live_bytes <= st.disk_quota_bytes);

    /* 6. Close and reopen ephemeral store -> starts clean (empty, no stale v2 recovery). */
    mf_kvstore_close(store);
    store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == 0U && st.live_bytes == 0ULL);
    assert(mf_kvstore_contains(store, &k16[0], NULL) == 0);

    free(src);
    free(dst);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase 2: Concurrent 6R+4W stress exercising all 6 read lanes + 4 write lanes in
   * ephemeral_no_crc mode with mixed 16 MiB / non-4K tail / small tensors! */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "eph_6r4w") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 512ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 512ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 512ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t rlens[6] = {
        16U * 1024U * 1024U,
        (8U * 1024U * 1024U) + 333U,
        4U * 1024U * 1024U,
        (64U * 1024U) + 77U,
        16U * 1024U * 1024U,
        (5U * 1024U * 1024U) + 911U,
    };
    const uint32_t wlens[8] = {
        16U * 1024U * 1024U,
        (4U * 1024U * 1024U) + 123U,
        8U * 1024U * 1024U,
        (16U * 1024U * 1024U) + 517U,
        4U * 1024U * 1024U,
        (3U * 1024U * 1024U) + 777U,
        16U * 1024U * 1024U,
        (64U * 1024U) + 19U,
    };
    mf_kv_key_v1 rkeys[6];
    mf_kv_key_v1 wkeys[8];
    uint8_t* rbufs[6] = {NULL};
    uint8_t* wbufs[8] = {NULL};
    for (uint32_t i = 0U; i < 6U; ++i) {
      rkeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xE201ULL, "6r4w_r", 6, i, 0, 0);
      void* p = NULL;
      assert(posix_memalign(&p, 4096U, align_up_4k(rlens[i])) == 0 && p != NULL);
      rbufs[i] = (uint8_t*)p;
      fill_gen_pattern(rbufs[i], rlens[i], (uint8_t)(0x10U + i * 19U));
      assert(mf_kvstore_put_aligned(store, &rkeys[i], rbufs[i], rlens[i]) == MF_KV_OK);
    }
    for (uint32_t i = 0U; i < 8U; ++i) {
      wkeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xE202ULL, "6r4w_w", 6, i, 0, 0);
      void* p = NULL;
      assert(posix_memalign(&p, 4096U, align_up_4k(wlens[i])) == 0 && p != NULL);
      wbufs[i] = (uint8_t*)p;
    }

    disjoint_reader_ctx_t rctx[6] = {
        {store, &rkeys[0], &rlens[0], &rbufs[0], 2U, 3U, 0},
        {store, &rkeys[2], &rlens[2], &rbufs[2], 2U, 3U, 0},
        {store, &rkeys[4], &rlens[4], &rbufs[4], 2U, 3U, 0},
        {store, &rkeys[0], &rlens[0], &rbufs[0], 3U, 2U, 0},
        {store, &rkeys[3], &rlens[3], &rbufs[3], 3U, 2U, 0},
        {store, &rkeys[1], &rlens[1], &rbufs[1], 4U, 2U, 0},
    };
    disjoint_writer_ctx_t wctx[4] = {
        {store, &wkeys[0], &wlens[0], &wbufs[0], 2U, 2U, 0},
        {store, &wkeys[2], &wlens[2], &wbufs[2], 2U, 2U, 0},
        {store, &wkeys[4], &wlens[4], &wbufs[4], 2U, 2U, 0},
        {store, &wkeys[6], &wlens[6], &wbufs[6], 2U, 2U, 0},
    };

    pthread_t rt[6], wt[4];
    for (uint32_t i = 0U; i < 6U; ++i) {
      assert(pthread_create(&rt[i], NULL, disjoint_reader_thread, &rctx[i]) == 0);
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert(pthread_create(&wt[i], NULL, disjoint_writer_thread, &wctx[i]) == 0);
    }
    for (uint32_t i = 0U; i < 6U; ++i) {
      assert(pthread_join(rt[i], NULL) == 0);
      assert(rctx[i].failed == 0);
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert(pthread_join(wt[i], NULL) == 0);
      assert(wctx[i].failed == 0);
    }

    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == 14U && st.eviction_count == 0U);

    void* vbuf = NULL;
    assert(posix_memalign(&vbuf, 4096U, 16U * 1024U * 1024U + 4096U) == 0 && vbuf != NULL);
    for (uint32_t i = 0U; i < 6U; ++i) {
      uint32_t got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &rkeys[i], vbuf, (uint32_t)align_up_4k(rlens[i]),
                                    &got_len) == MF_KV_OK);
      assert(got_len == rlens[i] && memcmp(vbuf, rbufs[i], rlens[i]) == 0);
    }
    for (uint32_t i = 0U; i < 8U; ++i) {
      uint32_t got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &wkeys[i], vbuf, (uint32_t)align_up_4k(wlens[i]),
                                    &got_len) == MF_KV_OK);
      assert(got_len == wlens[i] && memcmp(vbuf, wbufs[i], wlens[i]) == 0);
    }

    free(vbuf);
    for (uint32_t i = 0U; i < 6U; ++i) free(rbufs[i]);
    for (uint32_t i = 0U; i < 8U; ++i) free(wbufs[i]);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
}

typedef struct {
  mf_kvstore_t* store;
  const mf_kv_key_v1* keys;
  uint32_t key_count;
  uint32_t blob_len;
  uint32_t steps;
  uint32_t tid;
  atomic_int* stop;
  atomic_uint* ops_ok;
  atomic_int* failed;
} eph_free_reuse_ctx_t;

static void* eph_free_reuse_reader_thread(void* arg) {
  eph_free_reuse_ctx_t* c = (eph_free_reuse_ctx_t*)arg;
  void* dst = NULL;
  if (posix_memalign(&dst, 4096U, align_up_4k(c->blob_len)) != 0 || dst == NULL) {
    atomic_store(c->failed, 1);
    return NULL;
  }
  while (!atomic_load(c->stop) && !atomic_load(c->failed)) {
    for (uint32_t i = 0U; i < c->key_count; ++i) {
      uint32_t got_len = 0U;
      int rc = mf_kvstore_get_aligned(c->store, &c->keys[i], dst,
                                      (uint32_t)align_up_4k(c->blob_len), &got_len);
      if (rc == MF_KV_OK) {
        if (got_len != c->blob_len || !verify_gen_pattern((const uint8_t*)dst, got_len)) {
          atomic_store(c->failed, 1);
          break;
        }
        atomic_fetch_add(c->ops_ok, 1U);
      } else if (rc != MF_KV_ERR_NOT_FOUND) {
        atomic_store(c->failed, 1);
        break;
      }
    }
  }
  free(dst);
  return NULL;
}

static void* eph_free_reuse_churn_thread(void* arg) {
  eph_free_reuse_ctx_t* c = (eph_free_reuse_ctx_t*)arg;
  void* buf = NULL;
  if (posix_memalign(&buf, 4096U, align_up_4k(c->blob_len)) != 0 || buf == NULL) {
    atomic_store(c->failed, 1);
    return NULL;
  }
  for (uint32_t step = 0U; step < c->steps && !atomic_load(c->failed); ++step) {
    const uint32_t kidx = (step + c->tid) % c->key_count;
    int erc = mf_kvstore_erase(c->store, &c->keys[kidx]);
    if (erc != MF_KV_OK && erc != MF_KV_ERR_NOT_FOUND) {
      atomic_store(c->failed, 1);
      break;
    }
    const uint8_t gen = (uint8_t)(1U + ((step * 7U + c->tid * 37U + kidx * 13U) % 250U));
    fill_gen_pattern((uint8_t*)buf, c->blob_len, gen);
    if (mf_kvstore_put_aligned(c->store, &c->keys[kidx], buf, c->blob_len) != MF_KV_OK) {
      atomic_store(c->failed, 1);
      break;
    }
  }
  free(buf);
  return NULL;
}

static void test_ephemeral_4mib_stripes_and_free_extent_reuse(void) {
  /* Phase 1: 4 MiB ephemeral stripes + single-syscall exec_sync across 16 MiB & 20 MiB + 1337 B */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "eph4m") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 128ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 128ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 128ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t len_20m_tail = (20U * 1024U * 1024U) + 1337U;
    const size_t cap_20m = align_up_4k(len_20m_tail);
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, cap_20m) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, cap_20m) == 0 && dst != NULL);
    fill_gen_pattern((uint8_t*)src, len_20m_tail, 0x3DU);

    mf_kv_key_v1 k20 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xF101ULL, "s4m20", 5, 0, 0, 0);
    assert(mf_kvstore_put_aligned(store, &k20, src, len_20m_tail) == MF_KV_OK);

    /* Case A: padded out_cap */
    uint32_t got_len = 0U;
    memset(dst, 0xAA, cap_20m);
    assert(mf_kvstore_get_aligned(store, &k20, dst, (uint32_t)cap_20m, &got_len) == MF_KV_OK);
    assert(got_len == len_20m_tail && memcmp(src, dst, len_20m_tail) == 0);

    /* Case B: exact out_cap + canary guard past len_20m_tail */
    memset(dst, 0xEE, cap_20m);
    got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k20, dst, len_20m_tail, &got_len) == MF_KV_OK);
    assert(got_len == len_20m_tail && memcmp(src, dst, len_20m_tail) == 0);
    for (size_t b = len_20m_tail; b < cap_20m; ++b) {
      assert(((const uint8_t*)dst)[b] == 0xEEU);
    }

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase 2: Ephemeral free-extent lowest-offset reuse + overlap invalidation + empty reset */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "ephfree") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 96ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 96ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 96ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t k16M = 16U * 1024U * 1024U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k16M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k16M) == 0 && dst != NULL);

    mf_kv_key_v1 keys[6];
    for (uint32_t i = 0U; i < 6U; ++i) {
      keys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xF201ULL, "fr", 2, i, 0, 0);
    }
    /* Put k0..k3 at exact offsets 0, 16M, 32M, 48M. */
    for (uint32_t i = 0U; i < 4U; ++i) {
      fill_gen_pattern((uint8_t*)src, k16M, (uint8_t)(0x10U + i * 11U));
      assert(mf_kvstore_put_aligned(store, &keys[i], src, k16M) == MF_KV_OK);
    }
    /* Erase k2 (32M) FIRST, then k0 (0) SECOND -> lowest-offset reuse MUST pick 0 then 32M! */
    assert(mf_kvstore_erase(store, &keys[2]) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &keys[0]) == MF_KV_OK);

    fill_gen_pattern((uint8_t*)src, k16M, 0x91U);
    assert(mf_kvstore_put_aligned(store, &keys[4], src, k16M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k16M, 0xA2U);
    assert(mf_kvstore_put_aligned(store, &keys[5], src, k16M) == MF_KV_OK);

    /* Inspect kvstore.seg directly: k4 MUST be at offset 0, k5 MUST be at offset 32M! */
    {
      char seg_path[512];
      snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
      int sfd = open(seg_path, O_RDONLY);
      assert(sfd >= 0);
      uint8_t sample[64];
      uint8_t expect[64];
      assert(pread(sfd, sample, sizeof(sample), (off_t)0) == (ssize_t)sizeof(sample));
      fill_gen_pattern(expect, sizeof(expect), 0x91U);
      assert(memcmp(sample, expect, sizeof(sample)) == 0);

      assert(pread(sfd, sample, sizeof(sample), (off_t)(2ULL * k16M)) == (ssize_t)sizeof(sample));
      fill_gen_pattern(expect, sizeof(expect), 0xA2U);
      assert(memcmp(sample, expect, sizeof(sample)) == 0);
      close(sfd);
    }

    /* Verify all 4 live keys (k4, k1, k5, k3) are bit-exact with zero wraparound evictions. */
    const uint32_t live_ids[4] = {4U, 1U, 5U, 3U};
    const uint8_t live_gens[4] = {0x91U, 0x1BU, 0xA2U, 0x31U};
    for (uint32_t j = 0U; j < 4U; ++j) {
      uint32_t got_len = 0U;
      memset(dst, 0, k16M);
      assert(mf_kvstore_get_aligned(store, &keys[live_ids[j]], dst, k16M, &got_len) == MF_KV_OK);
      assert(got_len == k16M);
      fill_gen_pattern((uint8_t*)src, k16M, live_gens[j]);
      assert(memcmp(dst, src, k16M) == 0);
    }
    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == 4U);
    assert(st.live_bytes == 4ULL * k16M);

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase 2b: evict_overlapping_locked invalidates free extents & empty store clears pool */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "ephinv") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 32ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 1024ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 1024ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t k16M = 16U * 1024U * 1024U;
    const uint32_t k8M = 8U * 1024U * 1024U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k16M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k16M) == 0 && dst != NULL);

    mf_kv_key_v1 ka0 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xF301ULL, "a0", 2, 0, 0, 0);
    mf_kv_key_v1 ka1 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xF301ULL, "a1", 2, 1, 0, 0);
    mf_kv_key_v1 kb0 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xF301ULL, "b0", 2, 2, 0, 0);
    mf_kv_key_v1 kc0 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xF301ULL, "c0", 2, 3, 0, 0);
    mf_kv_key_v1 kd0 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xF301ULL, "d0", 2, 4, 0, 0);

    /* Fill 32 MiB exactly: a0 at 0, a1 at 16M -> write_head wraps to 0. */
    fill_gen_pattern((uint8_t*)src, k16M, 0x11U);
    assert(mf_kvstore_put_aligned(store, &ka0, src, k16M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k16M, 0x22U);
    assert(mf_kvstore_put_aligned(store, &ka1, src, k16M) == MF_KV_OK);

    /* Erase a0 -> pushes [0..16M) to free_extents. */
    assert(mf_kvstore_erase(store, &ka0) == MF_KV_OK);

    /* Put b0 (8M, different size) -> writes at write_head=0, MUST invalidate [0..16M)! */
    fill_gen_pattern((uint8_t*)src, k8M, 0x55U);
    assert(mf_kvstore_put_aligned(store, &kb0, src, k8M) == MF_KV_OK);

    /* Put c0 (16M) -> MUST NOT reuse invalidated [0..16M) or clobber b0! */
    fill_gen_pattern((uint8_t*)src, k16M, 0x66U);
    assert(mf_kvstore_put_aligned(store, &kc0, src, k16M) == MF_KV_OK);

    uint32_t got_len = 0U;
    memset(dst, 0, k8M);
    assert(mf_kvstore_get_aligned(store, &kb0, dst, k8M, &got_len) == MF_KV_OK);
    assert(got_len == k8M);
    fill_gen_pattern((uint8_t*)src, k8M, 0x55U);
    assert(memcmp(dst, src, k8M) == 0);

    got_len = 0U;
    memset(dst, 0, k16M);
    assert(mf_kvstore_get_aligned(store, &kc0, dst, k16M, &got_len) == MF_KV_OK);
    assert(got_len == k16M);
    fill_gen_pattern((uint8_t*)src, k16M, 0x66U);
    assert(memcmp(dst, src, k16M) == 0);

    /* Erase all live keys -> empty store resets write_head=0 & clears free_extents! */
    (void)mf_kvstore_erase(store, &ka1);
    assert(mf_kvstore_erase(store, &kb0) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &kc0) == MF_KV_OK);
    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == 0U);

    fill_gen_pattern((uint8_t*)src, k8M, 0x77U);
    assert(mf_kvstore_put_aligned(store, &kd0, src, k8M) == MF_KV_OK);
    {
      char seg_path[512];
      snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
      int sfd = open(seg_path, O_RDONLY);
      assert(sfd >= 0);
      uint8_t sample[64];
      uint8_t expect[64];
      assert(pread(sfd, sample, sizeof(sample), (off_t)0) == (ssize_t)sizeof(sample));
      fill_gen_pattern(expect, sizeof(expect), 0x77U);
      assert(memcmp(sample, expect, sizeof(sample)) == 0);
      close(sfd);
    }

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase 3: Concurrent ephemeral free-extent reuse + overlap safety torture */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "ephrace") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 32ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t k4M = 4U * 1024U * 1024U;
    mf_kv_key_v1 keys[4];
    void* init_buf = NULL;
    assert(posix_memalign(&init_buf, 4096U, k4M) == 0 && init_buf != NULL);
    for (uint32_t i = 0U; i < 4U; ++i) {
      keys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xF401ULL, "rc", 2, i, 0, 0);
      fill_gen_pattern((uint8_t*)init_buf, k4M, (uint8_t)(0x20U + i * 7U));
      assert(mf_kvstore_put_aligned(store, &keys[i], init_buf, k4M) == MF_KV_OK);
    }
    free(init_buf);

    atomic_int stop = 0;
    atomic_int failed = 0;
    atomic_uint read_ok = 0U;
    eph_free_reuse_ctx_t r0 = {store, keys, 4U, k4M, 0U, 0U, &stop, &read_ok, &failed};
    eph_free_reuse_ctx_t r1 = {store, keys, 4U, k4M, 0U, 1U, &stop, &read_ok, &failed};
    eph_free_reuse_ctx_t w0 = {store, keys, 4U, k4M, 24U, 0U, &stop, &read_ok, &failed};
    eph_free_reuse_ctx_t w1 = {store, keys, 4U, k4M, 24U, 2U, &stop, &read_ok, &failed};

    pthread_t rt0, rt1, wt0, wt1;
    assert(pthread_create(&rt0, NULL, eph_free_reuse_reader_thread, &r0) == 0);
    assert(pthread_create(&rt1, NULL, eph_free_reuse_reader_thread, &r1) == 0);
    assert(pthread_create(&wt0, NULL, eph_free_reuse_churn_thread, &w0) == 0);
    assert(pthread_create(&wt1, NULL, eph_free_reuse_churn_thread, &w1) == 0);
    assert(pthread_join(wt0, NULL) == 0);
    assert(pthread_join(wt1, NULL) == 0);
    atomic_store(&stop, 1);
    assert(pthread_join(rt0, NULL) == 0);
    assert(pthread_join(rt1, NULL) == 0);
    assert(atomic_load(&failed) == 0);
    assert(atomic_load(&read_ok) > 0U);

    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase 4: Persistent KV_PREFIX (ephemeral_no_crc == 0U) backward compatibility check */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "kvp_bc") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 32ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    assert(opts.ephemeral_no_crc == 0U);

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    assert(mf_kvstore_is_ephemeral(store) == 0);

    const uint32_t k4M = 4U * 1024U * 1024U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k4M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k4M) == 0 && dst != NULL);
    fill_gen_pattern((uint8_t*)src, k4M, 0x4DU);

    mf_kv_key_v1 kp =
        mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 0xF501ULL, "persist-pfx", 11, 0, 0, 1U);
    assert(mf_kvstore_put_aligned(store, &kp, src, k4M) == MF_KV_OK);

    /* Verify persistent mode still writes 4 KiB v2 header ('MFKV' magic at offset 0). */
    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.live_bytes == (uint64_t)k4M + 4096ULL);
    mf_kvstore_close(store);
    store = NULL;

    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    int sfd = open(seg_path, O_RDWR);
    assert(sfd >= 0);
    uint32_t magic = 0U;
    assert(pread(sfd, &magic, sizeof(magic), 0) == (ssize_t)sizeof(magic));
    assert(magic == 0x4D464B56U); /* 'MFKV' */

    /* Reopen and confirm persistent index recovery + bit-exact CRC32C readback. */
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    uint32_t got_len = 0U;
    memset(dst, 0, k4M);
    assert(mf_kvstore_get_aligned(store, &kp, dst, k4M, &got_len) == MF_KV_OK);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);

    /* Corrupt 1 payload byte -> persistent CRC32C MUST still detect corruption! */
    uint8_t b = 0U;
    assert(pread(sfd, &b, 1, 4096 + 12345) == 1);
    b ^= 0xFFU;
    assert(pwrite(sfd, &b, 1, 4096 + 12345) == 1);
    assert(fsync(sfd) == 0);
    close(sfd);

    assert(mf_kvstore_get_aligned(store, &kp, dst, k4M, &got_len) == MF_KV_ERR_CORRUPT);

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
}

typedef struct {
  mf_kvstore_t* store;
  uint32_t tid;
  uint32_t blob_len;
  uint32_t iters;
  atomic_int* failed;
} eph_asym_rw_ctx_t;

static void* eph_asym_writer_thread(void* arg) {
  eph_asym_rw_ctx_t* c = (eph_asym_rw_ctx_t*)arg;
  const size_t cap = align_up_4k(c->blob_len);
  void* buf = NULL;
  if (posix_memalign(&buf, 4096U, cap) != 0 || buf == NULL) {
    atomic_store(c->failed, 1);
    return NULL;
  }
  for (uint32_t i = 0U; i < c->iters && !atomic_load(c->failed); ++i) {
    mf_kv_key_v1 k = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xA501ULL, "asymw", 5,
                                         c->tid, i, 0);
    const uint8_t gen = (uint8_t)(1U + ((c->tid * 29U + i * 13U) % 240U));
    fill_gen_pattern((uint8_t*)buf, c->blob_len, gen);
    if (mf_kvstore_put_aligned(c->store, &k, buf, c->blob_len) != MF_KV_OK) {
      atomic_store(c->failed, 1);
      break;
    }
  }
  free(buf);
  return NULL;
}

static void* eph_asym_reader_thread(void* arg) {
  eph_asym_rw_ctx_t* c = (eph_asym_rw_ctx_t*)arg;
  const size_t cap = align_up_4k(c->blob_len);
  void* dst = NULL;
  if (posix_memalign(&dst, 4096U, cap) != 0 || dst == NULL) {
    atomic_store(c->failed, 1);
    return NULL;
  }
  for (uint32_t i = 0U; i < c->iters && !atomic_load(c->failed); ++i) {
    mf_kv_key_v1 k = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xA502ULL, "asymr", 5,
                                         (c->tid + i) % 6U, 0, 0);
    uint32_t got_len = 0U;
    if (mf_kvstore_get_aligned(c->store, &k, dst, (uint32_t)cap, &got_len) != MF_KV_OK ||
        got_len != c->blob_len || !verify_gen_pattern((const uint8_t*)dst, got_len)) {
      atomic_store(c->failed, 1);
      break;
    }
  }
  free(dst);
  return NULL;
}

static void test_ephemeral_asymmetric_stripes_6w6r_and_16k_free_extents(void) {
  /* Phase 1: Asymmetric 1 MiB read / 2 MiB write ephemeral stripes (16 MiB exact +
   * 16 MiB + 1337 B tail with padded & exact-cap canary) + 6-writer / 6-reader stress! */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "eph_asym") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 256ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 256ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 256ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t len_16m = 16U * 1024U * 1024U;
    const uint32_t len_16m_tail = len_16m + 1337U;
    const size_t cap_tail = align_up_4k(len_16m_tail);
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, cap_tail) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, cap_tail) == 0 && dst != NULL);

    fill_gen_pattern((uint8_t*)src, len_16m, 0x51U);
    mf_kv_key_v1 k16 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xA500ULL, "e16m", 4, 0, 0, 0);
    assert(mf_kvstore_put_aligned(store, &k16, src, len_16m) == MF_KV_OK);
    uint32_t got_len = 0U;
    memset(dst, 0xAA, len_16m);
    assert(mf_kvstore_get_aligned(store, &k16, dst, len_16m, &got_len) == MF_KV_OK);
    assert(got_len == len_16m && memcmp(src, dst, len_16m) == 0);

    fill_gen_pattern((uint8_t*)src, len_16m_tail, 0x62U);
    mf_kv_key_v1 k16t = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xA500ULL, "e16t", 4, 1, 0, 0);
    assert(mf_kvstore_put_aligned(store, &k16t, src, len_16m_tail) == MF_KV_OK);
    memset(dst, 0xCC, cap_tail);
    got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k16t, dst, (uint32_t)cap_tail, &got_len) == MF_KV_OK);
    assert(got_len == len_16m_tail && memcmp(src, dst, len_16m_tail) == 0);

    memset(dst, 0xDD, cap_tail);
    got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k16t, dst, len_16m_tail, &got_len) == MF_KV_OK);
    assert(got_len == len_16m_tail && memcmp(src, dst, len_16m_tail) == 0);
    for (size_t b = len_16m_tail; b < cap_tail; ++b) {
      assert(((const uint8_t*)dst)[b] == 0xDDU);
    }

    /* Seed 6 read keys (4 MiB each) then launch 6 concurrent writers + 6 concurrent readers! */
    const uint32_t k4M = 4U * 1024U * 1024U;
    for (uint32_t i = 0U; i < 6U; ++i) {
      mf_kv_key_v1 rk = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xA502ULL, "asymr", 5, i, 0, 0);
      fill_gen_pattern((uint8_t*)src, k4M, (uint8_t)(0x70U + i * 7U));
      assert(mf_kvstore_put_aligned(store, &rk, src, k4M) == MF_KV_OK);
    }

    atomic_int failed = 0;
    pthread_t wthreads[6];
    pthread_t rthreads[6];
    eph_asym_rw_ctx_t wctx[6];
    eph_asym_rw_ctx_t rctx[6];
    for (uint32_t i = 0U; i < 6U; ++i) {
      wctx[i] = (eph_asym_rw_ctx_t){store, i, k4M, 4U, &failed};
      rctx[i] = (eph_asym_rw_ctx_t){store, i, k4M, 12U, &failed};
      assert(pthread_create(&wthreads[i], NULL, eph_asym_writer_thread, &wctx[i]) == 0);
      assert(pthread_create(&rthreads[i], NULL, eph_asym_reader_thread, &rctx[i]) == 0);
    }
    for (uint32_t i = 0U; i < 6U; ++i) {
      assert(pthread_join(wthreads[i], NULL) == 0);
      assert(pthread_join(rthreads[i], NULL) == 0);
    }
    assert(atomic_load(&failed) == 0);

    /* Verify every key written by all 6 concurrent write lanes is intact. */
    for (uint32_t t = 0U; t < 6U; ++t) {
      for (uint32_t i = 0U; i < 4U; ++i) {
        mf_kv_key_v1 k = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xA501ULL, "asymw", 5, t, i, 0);
        got_len = 0U;
        assert(mf_kvstore_get_aligned(store, &k, dst, k4M, &got_len) == MF_KV_OK);
        assert(got_len == k4M && verify_gen_pattern((const uint8_t*)dst, got_len));
      }
    }

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase 2: Free-extent pool beyond 4096 entries (MF_KVSTORE_MAX_FREE_EXTENTS == 16384U).
   * Exact-fit 5000 x 4 KiB segment: erase 4500 entries (> 4096!) in reverse order, then insert
   * 4500 new keys; ALL 4500 MUST reuse freed extents with ZERO wraparound evictions! */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "eph16k") != NULL);

    const uint32_t kTotal = 5000U;
    const uint32_t kErase = 4500U;
    const uint32_t kBlob = 4096U;
    const uint64_t kExactCap = (uint64_t)kTotal * (uint64_t)kBlob;

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = kExactCap;
    cfg.daily_write_budget_bytes = 1024ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.max_entries = 16384U;
    opts.override_disk_quota_bytes = kExactCap;
    opts.segment_cap_bytes = kExactCap;
    opts.override_daily_write_budget_bytes = 1024ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, kBlob) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, kBlob) == 0 && dst != NULL);

    for (uint32_t i = 0U; i < kTotal; ++i) {
      mf_kv_key_v1 k = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xA601ULL, "k16", 3, i, 0, 0);
      fill_gen_pattern((uint8_t*)src, kBlob, (uint8_t)(1U + (i % 250U)));
      assert(mf_kvstore_put_aligned(store, &k, src, kBlob) == MF_KV_OK);
    }

    /* Reverse-order erase of 4500 keys (> 4096 old cap) keeps bystanders 4500..4999 live. */
    for (uint32_t r = kErase; r > 0U; --r) {
      mf_kv_key_v1 k = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xA601ULL, "k16", 3, r - 1U, 0, 0);
      assert(mf_kvstore_erase(store, &k) == MF_KV_OK);
    }

    mf_kvstore_stats_t st_mid;
    mf_kvstore_get_stats(store, &st_mid);
    assert(st_mid.entry_count == (kTotal - kErase));
    const uint64_t evictions_after_erase = st_mid.eviction_count;

    /* Insert 4500 replacement keys: ALL 4500 MUST reuse freed extents (0 wraparound evictions). */
    for (uint32_t i = 0U; i < kErase; ++i) {
      mf_kv_key_v1 k = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xA602ULL, "n16", 3, i, 0, 0);
      fill_gen_pattern((uint8_t*)src, kBlob, (uint8_t)(1U + ((i * 3U + 5U) % 250U)));
      assert(mf_kvstore_put_aligned(store, &k, src, kBlob) == MF_KV_OK);
    }

    mf_kvstore_stats_t st_end;
    mf_kvstore_get_stats(store, &st_end);
    assert(st_end.entry_count == kTotal);
    assert(st_end.live_bytes == kExactCap);
    assert(st_end.eviction_count == evictions_after_erase);

    /* Verify ALL 500 bystander keys + sampled replacement keys are bit-exact. */
    for (uint32_t i = kErase; i < kTotal; ++i) {
      mf_kv_key_v1 k = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xA601ULL, "k16", 3, i, 0, 0);
      uint32_t got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &k, dst, kBlob, &got_len) == MF_KV_OK);
      fill_gen_pattern((uint8_t*)src, kBlob, (uint8_t)(1U + (i % 250U)));
      assert(got_len == kBlob && memcmp(src, dst, kBlob) == 0);
    }
    for (uint32_t i = 0U; i < kErase; i += 97U) {
      mf_kv_key_v1 k = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xA602ULL, "n16", 3, i, 0, 0);
      uint32_t got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &k, dst, kBlob, &got_len) == MF_KV_OK);
      fill_gen_pattern((uint8_t*)src, kBlob, (uint8_t)(1U + ((i * 3U + 5U) % 250U)));
      assert(got_len == kBlob && memcmp(src, dst, kBlob) == 0);
    }

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
}

typedef struct {
  mf_kvstore_t* store;
  mf_kv_key_v1 key;
  uint32_t len;
  atomic_int* stop;
  atomic_uint* reads_done;
  atomic_int* failed;
} eph_overlap_reader_ctx_t;

static void* eph_overlap_reader_fn(void* arg) {
  eph_overlap_reader_ctx_t* c = (eph_overlap_reader_ctx_t*)arg;
  void* dst = NULL;
  if (posix_memalign(&dst, 4096U, align_up_4k(c->len)) != 0 || dst == NULL) {
    atomic_store(c->failed, 1);
    return NULL;
  }
  while (!atomic_load(c->stop) && !atomic_load(c->failed)) {
    uint32_t got_len = 0U;
    int rc = mf_kvstore_get_aligned(c->store, &c->key, dst,
                                    (uint32_t)align_up_4k(c->len), &got_len);
    if (rc == MF_KV_OK) {
      if (got_len != c->len || !verify_gen_pattern((const uint8_t*)dst, got_len)) {
        atomic_store(c->failed, 1);
        break;
      }
      atomic_fetch_add(c->reads_done, 1U);
    } else if (rc != MF_KV_ERR_NOT_FOUND) {
      atomic_store(c->failed, 1);
      break;
    }
  }
  free(dst);
  return NULL;
}

static void test_batch122_ephemeral_coalesce_rewind_split_overlap_bypass(void) {
  /* 1. Ephemeral free-extent coalescing & write_head tail rewind when entry_count > 0 */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "b122coal") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 96ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 96ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 96ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t k4M = 4U * 1024U * 1024U;
    const uint32_t k8M = 8U * 1024U * 1024U;
    const uint32_t k12M = 12U * 1024U * 1024U;
    const uint32_t k16M = 16U * 1024U * 1024U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k16M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k16M) == 0 && dst != NULL);

    mf_kv_key_v1 k_anchor = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB122ULL, "anc", 3, 0, 0, 0);
    mf_kv_key_v1 k1 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB122ULL, "k1", 2, 1, 0, 0);
    mf_kv_key_v1 k2 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB122ULL, "k2", 2, 2, 0, 0);
    mf_kv_key_v1 k3 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB122ULL, "k3", 2, 3, 0, 0);
    mf_kv_key_v1 k_big = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB122ULL, "big", 3, 4, 0, 0);

    /* Layout: anchor@[0..4M), k1@[4M..12M), k2@[12M..20M), k3@[20M..28M), write_head=28M */
    fill_gen_pattern((uint8_t*)src, k4M, 0x11U);
    assert(mf_kvstore_put_aligned(store, &k_anchor, src, k4M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k8M, 0x22U);
    assert(mf_kvstore_put_aligned(store, &k1, src, k8M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k8M, 0x33U);
    assert(mf_kvstore_put_aligned(store, &k2, src, k8M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k8M, 0x44U);
    assert(mf_kvstore_put_aligned(store, &k3, src, k8M) == MF_KV_OK);

    /* Erase k2, k1, k3 -> coalesces into [4M..28M) and rewinds write_head=4M while entry_count=1! */
    assert(mf_kvstore_erase(store, &k2) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &k1) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &k3) == MF_KV_OK);

    mf_kvstore_stats_t st;
    mf_kvstore_get_stats(store, &st);
    assert(st.entry_count == 1U);

    /* Put 16 MiB k_big: MUST land at exact offset 4 MiB (rewound write_head)! */
    fill_gen_pattern((uint8_t*)src, k16M, 0x7AU);
    assert(mf_kvstore_put_aligned(store, &k_big, src, k16M) == MF_KV_OK);

    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    int sfd = open(seg_path, O_RDONLY);
    assert(sfd >= 0);
    uint8_t sample[64];
    uint8_t expect[64];
    assert(pread(sfd, sample, sizeof(sample), (off_t)k4M) == (ssize_t)sizeof(sample));
    fill_gen_pattern(expect, sizeof(expect), 0x7AU);
    assert(memcmp(sample, expect, sizeof(sample)) == 0);

    /* Interior 3-way coalescing (left + middle + right) with live tail guard preventing rewind:
     * Erase k_big (rewinds write_head=4M), lay out m1..m4 (4x4M) + tail (4M at 20M). */
    assert(mf_kvstore_erase(store, &k_big) == MF_KV_OK);
    mf_kv_key_v1 m[4];
    for (uint32_t i = 0U; i < 4U; ++i) {
      m[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB123ULL, "m", 1, i, 0, 0);
      fill_gen_pattern((uint8_t*)src, k4M, (uint8_t)(0x50U + i));
      assert(mf_kvstore_put_aligned(store, &m[i], src, k4M) == MF_KV_OK);
    }
    mf_kv_key_v1 k_tail = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB123ULL, "tl", 2, 9, 0, 0);
    fill_gen_pattern((uint8_t*)src, k4M, 0x99U);
    assert(mf_kvstore_put_aligned(store, &k_tail, src, k4M) == MF_KV_OK);

    /* Erase m[0]@[4M..8M), m[2]@[12M..16M), then m[1]@[8M..12M) -> 3-way merge into [4M..16M) = 12M! */
    assert(mf_kvstore_erase(store, &m[0]) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &m[2]) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &m[1]) == MF_KV_OK);

    mf_kv_key_v1 k_12 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB123ULL, "m12", 3, 10, 0, 0);
    fill_gen_pattern((uint8_t*)src, k12M, 0xC3U);
    assert(mf_kvstore_put_aligned(store, &k_12, src, k12M) == MF_KV_OK);
    assert(pread(sfd, sample, sizeof(sample), (off_t)k4M) == (ssize_t)sizeof(sample));
    fill_gen_pattern(expect, sizeof(expect), 0xC3U);
    assert(memcmp(sample, expect, sizeof(sample)) == 0);
    close(sfd);

    /* Verify anchor, k_12, m[3], k_tail are all bit-exact! */
    uint32_t got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k_anchor, dst, k4M, &got_len) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x11U);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);
    assert(mf_kvstore_get_aligned(store, &k_12, dst, k12M, &got_len) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k12M, 0xC3U);
    assert(got_len == k12M && memcmp(src, dst, k12M) == 0);
    assert(mf_kvstore_get_aligned(store, &m[3], dst, k4M, &got_len) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x53U);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);
    assert(mf_kvstore_get_aligned(store, &k_tail, dst, k4M, &got_len) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x99U);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* 2. Extent splitting in-place: coalesced 32 MiB hole split into 8M + 12M + 12M! */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "b122split") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 64ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t k4M = 4U * 1024U * 1024U;
    const uint32_t k8M = 8U * 1024U * 1024U;
    const uint32_t k12M = 12U * 1024U * 1024U;
    const uint32_t k16M = 16U * 1024U * 1024U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k16M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k16M) == 0 && dst != NULL);

    mf_kv_key_v1 ka = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB124ULL, "a", 1, 0, 0, 0);
    mf_kv_key_v1 kb = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB124ULL, "b", 1, 1, 0, 0);
    mf_kv_key_v1 kg = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB124ULL, "g", 1, 2, 0, 0);
    mf_kv_key_v1 ks1 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB124ULL, "s1", 2, 3, 0, 0);
    mf_kv_key_v1 ks2 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB124ULL, "s2", 2, 4, 0, 0);
    mf_kv_key_v1 ks3 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB124ULL, "s3", 2, 5, 0, 0);

    fill_gen_pattern((uint8_t*)src, k16M, 0x11U);
    assert(mf_kvstore_put_aligned(store, &ka, src, k16M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k16M, 0x22U);
    assert(mf_kvstore_put_aligned(store, &kb, src, k16M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x33U);
    assert(mf_kvstore_put_aligned(store, &kg, src, k4M) == MF_KV_OK);

    /* Free [0..32M) while guard@[32M..36M) stays live. */
    assert(mf_kvstore_erase(store, &ka) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &kb) == MF_KV_OK);

    /* Split [0..32M) -> s1@[0..8M), s2@[8M..20M), s3@[20M..32M)! */
    fill_gen_pattern((uint8_t*)src, k8M, 0xA1U);
    assert(mf_kvstore_put_aligned(store, &ks1, src, k8M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k12M, 0xB2U);
    assert(mf_kvstore_put_aligned(store, &ks2, src, k12M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k12M, 0xC3U);
    assert(mf_kvstore_put_aligned(store, &ks3, src, k12M) == MF_KV_OK);

    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    int sfd = open(seg_path, O_RDONLY);
    assert(sfd >= 0);
    uint8_t sample[64];
    uint8_t expect[64];
    assert(pread(sfd, sample, sizeof(sample), (off_t)0) == (ssize_t)sizeof(sample));
    fill_gen_pattern(expect, sizeof(expect), 0xA1U);
    assert(memcmp(sample, expect, sizeof(sample)) == 0);
    assert(pread(sfd, sample, sizeof(sample), (off_t)k8M) == (ssize_t)sizeof(sample));
    fill_gen_pattern(expect, sizeof(expect), 0xB2U);
    assert(memcmp(sample, expect, sizeof(sample)) == 0);
    assert(pread(sfd, sample, sizeof(sample), (off_t)(k8M + k12M)) == (ssize_t)sizeof(sample));
    fill_gen_pattern(expect, sizeof(expect), 0xC3U);
    assert(memcmp(sample, expect, sizeof(sample)) == 0);
    assert(pread(sfd, sample, sizeof(sample), (off_t)(2ULL * k16M)) == (ssize_t)sizeof(sample));
    fill_gen_pattern(expect, sizeof(expect), 0x33U);
    assert(memcmp(sample, expect, sizeof(sample)) == 0);
    close(sfd);

    uint32_t got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &ks1, dst, k8M, &got_len) == MF_KV_OK && got_len == k8M);
    fill_gen_pattern((uint8_t*)src, k8M, 0xA1U);
    assert(memcmp(src, dst, k8M) == 0);
    assert(mf_kvstore_get_aligned(store, &ks2, dst, k12M, &got_len) == MF_KV_OK && got_len == k12M);
    fill_gen_pattern((uint8_t*)src, k12M, 0xB2U);
    assert(memcmp(src, dst, k12M) == 0);
    assert(mf_kvstore_get_aligned(store, &ks3, dst, k12M, &got_len) == MF_KV_OK && got_len == k12M);
    fill_gen_pattern((uint8_t*)src, k12M, 0xC3U);
    assert(memcmp(src, dst, k12M) == 0);
    assert(mf_kvstore_get_aligned(store, &kg, dst, k4M, &got_len) == MF_KV_OK && got_len == k4M);
    fill_gen_pattern((uint8_t*)src, k4M, 0x33U);
    assert(memcmp(src, dst, k4M) == 0);

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* 3. Active-IO overlap bypass under concurrent 16 MiB reads + 4 MiB ephemeral write stripes */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "b122ovb") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 256ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 256ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 256ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t k16M = 16U * 1024U * 1024U;
    const uint32_t k4M = 4U * 1024U * 1024U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k16M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k16M) == 0 && dst != NULL);

    mf_kv_key_v1 k_hot = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB125ULL, "hot", 3, 0, 0, 0);
    mf_kv_key_v1 k_guard = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB125ULL, "grd", 3, 1, 0, 0);
    fill_gen_pattern((uint8_t*)src, k16M, 0x41U);
    assert(mf_kvstore_put_aligned(store, &k_hot, src, k16M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x82U);
    assert(mf_kvstore_put_aligned(store, &k_guard, src, k4M) == MF_KV_OK);

    atomic_int stop = 0;
    atomic_int failed = 0;
    atomic_uint reads_done = 0U;
    eph_overlap_reader_ctx_t rctx[3];
    pthread_t rth[3];
    for (int r = 0; r < 3; ++r) {
      rctx[r] = (eph_overlap_reader_ctx_t){store, k_hot, k16M, &stop, &reads_done, &failed};
      assert(pthread_create(&rth[r], NULL, eph_overlap_reader_fn, &rctx[r]) == 0);
    }

    /* Wait until readers are actively hammering k_hot, then repeatedly erase k_hot and
     * immediately write a new 16 MiB key (bypassing active-IO overlap to write_head cleanly!). */
    for (int wait_it = 0; wait_it < 2000 && atomic_load(&reads_done) < 3U; ++wait_it) {
      usleep(500);
    }
    mf_kv_key_v1 k_written[6];
    for (uint32_t round = 0U; round < 6U; ++round) {
      assert(mf_kvstore_erase(store, &k_hot) == MF_KV_OK);
      k_written[round] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB126ULL, "ovw", 3, round, 0, 0);
      fill_gen_pattern((uint8_t*)src, k16M, (uint8_t)(0xA0U + round));
      assert(mf_kvstore_put_aligned(store, &k_written[round], src, k16M) == MF_KV_OK);
      fill_gen_pattern((uint8_t*)src, k16M, (uint8_t)(0x41U + round + 1U));
      assert(mf_kvstore_put_aligned(store, &k_hot, src, k16M) == MF_KV_OK);
      usleep(1000);
    }

    atomic_store(&stop, 1);
    for (int r = 0; r < 3; ++r) {
      assert(pthread_join(rth[r], NULL) == 0);
    }
    assert(atomic_load(&failed) == 0);
    assert(atomic_load(&reads_done) >= 3U);

    uint32_t got_len = 0U;
    for (uint32_t round = 0U; round < 6U; ++round) {
      assert(mf_kvstore_get_aligned(store, &k_written[round], dst, k16M, &got_len) == MF_KV_OK);
      fill_gen_pattern((uint8_t*)src, k16M, (uint8_t)(0xA0U + round));
      assert(got_len == k16M && memcmp(src, dst, k16M) == 0);
    }
    assert(mf_kvstore_get_aligned(store, &k_guard, dst, k4M, &got_len) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x82U);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* 4. Persistent mode (ephemeral_no_crc == 0U): NO free-extent rewind/split, header+CRC intact */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "b122per") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 32ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 32ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    assert(opts.ephemeral_no_crc == 0U);

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    assert(mf_kvstore_is_ephemeral(store) == 0);

    const uint32_t k4M = 4U * 1024U * 1024U;
    const uint64_t kRecStride = (uint64_t)k4M + 4096ULL;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k4M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k4M) == 0 && dst != NULL);

    mf_kv_key_v1 kp0 = mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 0xB127ULL, "p0", 2, 0, 0, 1U);
    mf_kv_key_v1 kp1 = mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 0xB127ULL, "p1", 2, 1, 0, 1U);
    mf_kv_key_v1 kp2 = mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 0xB127ULL, "p2", 2, 2, 0, 1U);

    fill_gen_pattern((uint8_t*)src, k4M, 0x21U);
    assert(mf_kvstore_put_aligned(store, &kp0, src, k4M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x32U);
    assert(mf_kvstore_put_aligned(store, &kp1, src, k4M) == MF_KV_OK);
    /* Erase tail kp1: in persistent mode write_head MUST NOT rewind! */
    assert(mf_kvstore_erase(store, &kp1) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x43U);
    assert(mf_kvstore_put_aligned(store, &kp2, src, k4M) == MF_KV_OK);
    mf_kvstore_close(store);
    store = NULL;

    /* kp2 MUST be at offset 2 * kRecStride (with 'MFKV' header), NOT 1 * kRecStride! */
    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    int sfd = open(seg_path, O_RDONLY);
    assert(sfd >= 0);
    uint32_t magic = 0U;
    uint8_t sample[64];
    uint8_t expect[64];
    assert(pread(sfd, &magic, sizeof(magic), (off_t)(2ULL * kRecStride)) == (ssize_t)sizeof(magic));
    assert(magic == 0x4D464B56U); /* 'MFKV' */
    assert(pread(sfd, sample, sizeof(sample), (off_t)(2ULL * kRecStride + 4096ULL)) ==
           (ssize_t)sizeof(sample));
    fill_gen_pattern(expect, sizeof(expect), 0x43U);
    assert(memcmp(sample, expect, sizeof(sample)) == 0);
    close(sfd);

    /* Reopen and verify persistent index recovery & CRC32C readback of kp0 and kp2. */
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    uint32_t got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &kp0, dst, k4M, &got_len) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x21U);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);
    assert(mf_kvstore_get_aligned(store, &kp2, dst, k4M, &got_len) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x43U);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);
    assert(mf_kvstore_contains(store, &kp1, NULL) == 0);

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
}

typedef struct {
  pthread_mutex_t mu;
  pthread_cond_t cv;
  uint32_t next_reserve_seq;
  atomic_uint reserved_cb_count;
} b123_reserve_gate_t;

typedef struct {
  b123_reserve_gate_t* gate;
  int released;
} b123_reserve_token_t;

static void b123_on_reserved_cb(void* ctx) {
  b123_reserve_token_t* tok = (b123_reserve_token_t*)ctx;
  if (!tok->released) {
    tok->released = 1;
    atomic_fetch_add(&tok->gate->reserved_cb_count, 1U);
    pthread_mutex_lock(&tok->gate->mu);
    tok->gate->next_reserve_seq++;
    pthread_mutex_unlock(&tok->gate->mu);
    pthread_cond_broadcast(&tok->gate->cv);
  }
}

typedef struct {
  mf_kvstore_t* store;
  b123_reserve_gate_t* gate;
  const mf_kv_key_v1* keys;
  uint32_t blob_len;
  uint32_t total_items;
  atomic_uint* next_dispatch;
  atomic_int* failed;
} b123_ordered_writer_ctx_t;

static void* b123_ordered_writer_fn(void* arg) {
  b123_ordered_writer_ctx_t* c = (b123_ordered_writer_ctx_t*)arg;
  void* buf = NULL;
  if (posix_memalign(&buf, 4096U, c->blob_len) != 0 || buf == NULL) {
    atomic_store(c->failed, 1);
    return NULL;
  }
  for (;;) {
    uint32_t seq = atomic_fetch_add(c->next_dispatch, 1U);
    if (seq >= c->total_items) {
      break;
    }
    fill_gen_pattern((uint8_t*)buf, c->blob_len, (uint8_t)(0x10U + seq));
    /* Deliberately stagger earlier seqs to force out-of-order arrival at reserve gate! */
    if ((seq & 1U) == 0U) {
      usleep(1500);
    }
    pthread_mutex_lock(&c->gate->mu);
    while (c->gate->next_reserve_seq != seq) {
      pthread_cond_wait(&c->gate->cv, &c->gate->mu);
    }
    pthread_mutex_unlock(&c->gate->mu);

    b123_reserve_token_t tok = {c->gate, 0};
    int rc = mf_kvstore_put_aligned_ex(c->store, &c->keys[seq], buf, c->blob_len,
                                       b123_on_reserved_cb, &tok);
    if (!tok.released) {
      b123_on_reserved_cb(&tok);
    }
    if (rc != MF_KV_OK) {
      atomic_store(c->failed, 1);
      break;
    }
  }
  free(buf);
  return NULL;
}

typedef struct {
  mf_kvstore_t* store;
  uint32_t tid;
  uint32_t blob_len;
  atomic_int* failed;
} b123_trunc_stress_ctx_t;

static void* b123_trunc_stress_fn(void* arg) {
  b123_trunc_stress_ctx_t* c = (b123_trunc_stress_ctx_t*)arg;
  void* src = NULL;
  void* dst = NULL;
  if (posix_memalign(&src, 4096U, c->blob_len) != 0 ||
      posix_memalign(&dst, 4096U, c->blob_len) != 0 || src == NULL || dst == NULL) {
    free(src);
    free(dst);
    atomic_store(c->failed, 1);
    return NULL;
  }
  for (uint32_t iter = 0U; iter < 8U && !atomic_load(c->failed); ++iter) {
    mf_kv_key_v1 k = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1239ULL, "ts", 2,
                                         c->tid, iter, 0U);
    fill_gen_pattern((uint8_t*)src, c->blob_len, (uint8_t)(0x30U + c->tid * 11U + iter));
    if (mf_kvstore_put_aligned(c->store, &k, src, c->blob_len) != MF_KV_OK) {
      atomic_store(c->failed, 1);
      break;
    }
    uint32_t got_len = 0U;
    if (mf_kvstore_get_aligned(c->store, &k, dst, c->blob_len, &got_len) != MF_KV_OK ||
        got_len != c->blob_len || memcmp(src, dst, c->blob_len) != 0) {
      atomic_store(c->failed, 1);
      break;
    }
    if (mf_kvstore_erase(c->store, &k) != MF_KV_OK) {
      atomic_store(c->failed, 1);
      break;
    }
  }
  free(dst);
  free(src);
  return NULL;
}

static void b123_should_not_fire_cb(void* ctx) {
  atomic_fetch_add((atomic_uint*)ctx, 1U);
}

static void test_batch123_ordered_reservation_and_empty_truncate(void) {
  /* 1. Strict monotonic LBA reservation across 6 concurrent ephemeral O_DIRECT writers */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "b123ord") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 96ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 96ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 96ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t kBlob = 4U * 1024U * 1024U;
    enum { kItems = 12, kThreads = 6 };
    mf_kv_key_v1 keys[kItems];
    for (uint32_t i = 0U; i < kItems; ++i) {
      keys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1230ULL, "ord", 3, i, 0, 0);
    }

    b123_reserve_gate_t gate;
    pthread_mutex_init(&gate.mu, NULL);
    pthread_cond_init(&gate.cv, NULL);
    gate.next_reserve_seq = 0U;
    atomic_init(&gate.reserved_cb_count, 0U);

    atomic_uint next_dispatch = 0U;
    atomic_int failed = 0;
    b123_ordered_writer_ctx_t wctx = {store, &gate, keys, kBlob, kItems, &next_dispatch, &failed};
    pthread_t th[kThreads];
    for (int t = 0; t < kThreads; ++t) {
      assert(pthread_create(&th[t], NULL, b123_ordered_writer_fn, &wctx) == 0);
    }
    for (int t = 0; t < kThreads; ++t) {
      assert(pthread_join(th[t], NULL) == 0);
    }
    assert(atomic_load(&failed) == 0);
    assert(atomic_load(&gate.reserved_cb_count) == kItems);
    assert(gate.next_reserve_seq == kItems);
    pthread_cond_destroy(&gate.cv);
    pthread_mutex_destroy(&gate.mu);

    /* Verify strict monotonic LBA layout: keys[i] MUST sit at exact offset i * 4 MiB! */
    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    int sfd = open(seg_path, O_RDONLY);
    assert(sfd >= 0);
    uint8_t sample[64];
    uint8_t expect[64];
    void* dst = NULL;
    void* ref = NULL;
    assert(posix_memalign(&dst, 4096U, kBlob) == 0 && dst != NULL);
    assert(posix_memalign(&ref, 4096U, kBlob) == 0 && ref != NULL);
    for (uint32_t i = 0U; i < kItems; ++i) {
      assert(pread(sfd, sample, sizeof(sample), (off_t)((uint64_t)i * (uint64_t)kBlob)) ==
             (ssize_t)sizeof(sample));
      fill_gen_pattern(expect, sizeof(expect), (uint8_t)(0x10U + i));
      assert(memcmp(sample, expect, sizeof(sample)) == 0);

      uint32_t got_len = 0U;
      assert(mf_kvstore_get_aligned(store, &keys[i], dst, kBlob, &got_len) == MF_KV_OK);
      fill_gen_pattern((uint8_t*)ref, kBlob, (uint8_t)(0x10U + i));
      assert(got_len == kBlob && memcmp(ref, dst, kBlob) == 0);
    }
    close(sfd);

    /* Error before reservation must NOT fire on_reserved callback. */
    atomic_uint bad_fires = 0U;
    mf_kv_key_v1 k_bad = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1230ULL, "bad", 3, 99, 0, 0);
    assert(mf_kvstore_put_aligned_ex(store, &k_bad, NULL, 4096U, b123_should_not_fire_cb,
                                     &bad_fires) == MF_KV_ERR_INVALID_ARG);
    assert(atomic_load(&bad_fires) == 0U);

    free(ref);
    free(dst);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* 2. Empty-store ephemeral truncate (>= 256 MiB truncates to 0; < 256 MiB does not) + stress */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "b123tr") != NULL);

    const uint64_t kCap320M = 320ULL * 1024ULL * 1024ULL;
    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = kCap320M;
    cfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = kCap320M;
    opts.segment_cap_bytes = kCap320M;
    opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t k4M = 4U * 1024U * 1024U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k4M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k4M) == 0 && dst != NULL);

    mf_kv_key_v1 k0 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1231ULL, "t0", 2, 0, 0, 0);
    mf_kv_key_v1 k1 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1231ULL, "t1", 2, 1, 0, 0);
    mf_kv_key_v1 k2 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1231ULL, "t2", 2, 2, 0, 0);

    fill_gen_pattern((uint8_t*)src, k4M, 0x51U);
    assert(mf_kvstore_put_aligned(store, &k0, src, k4M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x62U);
    assert(mf_kvstore_put_aligned(store, &k1, src, k4M) == MF_KV_OK);

    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    struct stat seg_st;
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size >= 256ULL * 1024ULL * 1024ULL);

    /* Erase k0 -> entry_count == 1 -> MUST NOT truncate yet! */
    assert(mf_kvstore_erase(store, &k0) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size >= 256ULL * 1024ULL * 1024ULL);

    /* Erase k1 -> entry_count == 0, no active IO, prealloc >= 256 MiB -> MUST truncate to 0! */
    assert(mf_kvstore_erase(store, &k1) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && seg_st.st_size == 0);

    /* Subsequent put MUST re-preallocate cleanly, land at offset 0, and read back bit-exact! */
    fill_gen_pattern((uint8_t*)src, k4M, 0x73U);
    assert(mf_kvstore_put_aligned(store, &k2, src, k4M) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size >= 256ULL * 1024ULL * 1024ULL);
    int sfd = open(seg_path, O_RDONLY);
    assert(sfd >= 0);
    uint8_t sample[64];
    uint8_t expect[64];
    assert(pread(sfd, sample, sizeof(sample), 0) == (ssize_t)sizeof(sample));
    fill_gen_pattern(expect, sizeof(expect), 0x73U);
    assert(memcmp(sample, expect, sizeof(sample)) == 0);
    close(sfd);
    uint32_t got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k2, dst, k4M, &got_len) == MF_KV_OK);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);
    assert(mf_kvstore_erase(store, &k2) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && seg_st.st_size == 0);

    /* Concurrent put/get/erase-to-empty stress: zero deadlock, zero UAF, zero corruption! */
    atomic_int stress_failed = 0;
    pthread_t sth[4];
    b123_trunc_stress_ctx_t sctx[4];
    for (uint32_t t = 0U; t < 4U; ++t) {
      sctx[t] = (b123_trunc_stress_ctx_t){store, t, 1U * 1024U * 1024U, &stress_failed};
      assert(pthread_create(&sth[t], NULL, b123_trunc_stress_fn, &sctx[t]) == 0);
    }
    for (uint32_t t = 0U; t < 4U; ++t) {
      assert(pthread_join(sth[t], NULL) == 0);
    }
    assert(atomic_load(&stress_failed) == 0);
    assert(stat(seg_path, &seg_st) == 0 && seg_st.st_size == 0);

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* 3. Small (< 256 MiB) ephemeral store does NOT truncate; persistent store (>= 256 MiB) untouched */
  {
    char dir_sm[256];
    char dir_per[256];
    assert(make_temp_dir(dir_sm, sizeof(dir_sm), "b123sm") != NULL);
    assert(make_temp_dir(dir_per, sizeof(dir_per), "b123per") != NULL);

    const uint32_t k1M = 1U * 1024U * 1024U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k1M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k1M) == 0 && dst != NULL);
    fill_gen_pattern((uint8_t*)src, k1M, 0x84U);

    /* 3a. Ephemeral 64 MiB (< 256 MiB): erase to empty leaves segment preallocated. */
    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 1024ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir_sm);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 64ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;
    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    mf_kv_key_v1 ks = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1232ULL, "sm", 2, 0, 0, 0);
    assert(mf_kvstore_put_aligned(store, &ks, src, k1M) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &ks) == MF_KV_OK);
    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir_sm);
    struct stat seg_st;
    assert(stat(seg_path, &seg_st) == 0 && seg_st.st_size > 0);
    mf_kvstore_close(store);
    cleanup_dir(dir_sm);

    /* 3b. Persistent 320 MiB (ephemeral_no_crc == 0): on_reserved NOT called, erase does NOT truncate! */
    const uint64_t kCap320M = 320ULL * 1024ULL * 1024ULL;
    cfg.disk_quota_bytes = kCap320M;
    mf_kvstore_opts_init_default(&opts, dir_per);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = kCap320M;
    opts.segment_cap_bytes = kCap320M;
    assert(opts.ephemeral_no_crc == 0U);
    store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    atomic_uint persistent_cb_fires = 0U;
    mf_kv_key_v1 kp = mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 0xB1233ULL, "pr", 2, 0, 0, 1U);
    assert(mf_kvstore_put_aligned_ex(store, &kp, src, k1M, b123_should_not_fire_cb,
                                     &persistent_cb_fires) == MF_KV_OK);
    assert(atomic_load(&persistent_cb_fires) == 0U);
    uint32_t got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &kp, dst, k1M, &got_len) == MF_KV_OK);
    assert(got_len == k1M && memcmp(src, dst, k1M) == 0);
    assert(mf_kvstore_erase(store, &kp) == MF_KV_OK);
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir_per);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size >= 256ULL * 1024ULL * 1024ULL);
    mf_kvstore_close(store);
    cleanup_dir(dir_per);

    free(dst);
    free(src);
  }
}

typedef struct {
  mf_kvstore_t* store;
  const mf_kv_key_v1* keys;
  uint32_t key_count;
  uint32_t blob_len;
  uint32_t tid;
  atomic_int* failed;
} b124_reader8_ctx_t;

static void* b124_reader8_fn(void* arg) {
  b124_reader8_ctx_t* c = (b124_reader8_ctx_t*)arg;
  void* dst = NULL;
  void* ref = NULL;
  if (posix_memalign(&dst, 4096U, c->blob_len) != 0 ||
      posix_memalign(&ref, 4096U, c->blob_len) != 0 || dst == NULL || ref == NULL) {
    free(dst);
    free(ref);
    atomic_store(c->failed, 1);
    return NULL;
  }
  for (uint32_t iter = 0U; iter < 6U && !atomic_load(c->failed); ++iter) {
    const uint32_t kidx = (c->tid + iter) % c->key_count;
    uint32_t got_len = 0U;
    fill_gen_pattern((uint8_t*)ref, c->blob_len, (uint8_t)(0x40U + kidx));
    if (mf_kvstore_get_aligned(c->store, &c->keys[kidx], dst, c->blob_len, &got_len) != MF_KV_OK ||
        got_len != c->blob_len || memcmp(ref, dst, c->blob_len) != 0) {
      atomic_store(c->failed, 1);
      break;
    }
  }
  free(ref);
  free(dst);
  return NULL;
}

static void test_batch124_8r_lanes_multi_tail_rewind_and_live_tail_shrink(void) {
  /* 1. 8 concurrent read lanes (MF_KVSTORE_READ_LANES = 8U) + multi-tail rewind loop */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "b124r8") != NULL);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
    opts.segment_cap_bytes = 64ULL * 1024ULL * 1024ULL;
    opts.override_daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t k4M = 4U * 1024U * 1024U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k4M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k4M) == 0 && dst != NULL);

    mf_kv_key_v1 keys[8];
    for (uint32_t i = 0U; i < 8U; ++i) {
      keys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1240ULL, "r8", 2, i, 0, 0);
      fill_gen_pattern((uint8_t*)src, k4M, (uint8_t)(0x40U + i));
      assert(mf_kvstore_put_aligned(store, &keys[i], src, k4M) == MF_KV_OK);
    }

    /* Exercise all 8 concurrent read lanes simultaneously (6 prefetch + 2 demand reads). */
    atomic_int failed = 0;
    pthread_t th[8];
    b124_reader8_ctx_t rctx[8];
    for (uint32_t t = 0U; t < 8U; ++t) {
      rctx[t] = (b124_reader8_ctx_t){store, keys, 8U, k4M, t, &failed};
      assert(pthread_create(&th[t], NULL, b124_reader8_fn, &rctx[t]) == 0);
    }
    for (uint32_t t = 0U; t < 8U; ++t) {
      assert(pthread_join(th[t], NULL) == 0);
    }
    assert(atomic_load(&failed) == 0);

    /* Multi-tail rewind: erase k4, k6, k5 (coalesced interior), then k7 (tail) -> write_head
     * MUST rewind all the way back to offset 4 * 4 MiB = 16 MiB! */
    assert(mf_kvstore_erase(store, &keys[4]) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &keys[6]) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &keys[5]) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &keys[7]) == MF_KV_OK);

    mf_kv_key_v1 k_rewound = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1240ULL, "rw", 2, 99, 0, 0);
    fill_gen_pattern((uint8_t*)src, k4M, 0xE7U);
    assert(mf_kvstore_put_aligned(store, &k_rewound, src, k4M) == MF_KV_OK);

    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    int sfd = open(seg_path, O_RDONLY);
    assert(sfd >= 0);
    uint8_t sample[64];
    uint8_t expect[64];
    assert(pread(sfd, sample, sizeof(sample), (off_t)(4ULL * (uint64_t)k4M)) ==
           (ssize_t)sizeof(sample));
    fill_gen_pattern(expect, sizeof(expect), 0xE7U);
    assert(memcmp(sample, expect, sizeof(sample)) == 0);
    close(sfd);

    uint32_t got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k_rewound, dst, k4M, &got_len) == MF_KV_OK);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert(mf_kvstore_get_aligned(store, &keys[i], dst, k4M, &got_len) == MF_KV_OK);
      fill_gen_pattern((uint8_t*)src, k4M, (uint8_t)(0x40U + i));
      assert(got_len == k4M && memcmp(src, dst, k4M) == 0);
    }

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* 2. Non-empty ephemeral live_tail shrink (entry_count > 0, live_bytes <= 128 MiB,
   *    seg_preallocated_bytes - live_tail >= 512 MiB) vs persistent KV_PREFIX untouched! */
  {
    char dir_eph[256];
    char dir_per[256];
    assert(make_temp_dir(dir_eph, sizeof(dir_eph), "b124lt") != NULL);
    assert(make_temp_dir(dir_per, sizeof(dir_per), "b124lp") != NULL);

    const uint64_t kCap1G = 1024ULL * 1024ULL * 1024ULL;
    const uint32_t k4M = 4U * 1024U * 1024U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k4M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k4M) == 0 && dst != NULL);

    /* 2a. Ephemeral 1 GiB store: keep k_anchor (4 MiB @ 0), write k_hi (4 MiB @ 4 MiB) ->
     *     preallocates 1 GiB. Erase k_hi -> entry_count == 1 (> 0!), live_tail == 4 MiB,
     *     1024 - 4 = 1020 MiB >= 512 MiB -> MUST shrink kvstore.seg to exact 4 MiB! */
    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = kCap1G;
    cfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir_eph);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = kCap1G;
    opts.segment_cap_bytes = kCap1G;
    opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    mf_kv_key_v1 k_anchor = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1241ULL, "an", 2, 0, 0, 0);
    mf_kv_key_v1 k_hi = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1241ULL, "hi", 2, 1, 0, 0);
    mf_kv_key_v1 k_next = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1241ULL, "nx", 2, 2, 0, 0);

    fill_gen_pattern((uint8_t*)src, k4M, 0x31U);
    assert(mf_kvstore_put_aligned(store, &k_anchor, src, k4M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x52U);
    assert(mf_kvstore_put_aligned(store, &k_hi, src, k4M) == MF_KV_OK);

    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir_eph);
    struct stat seg_st;
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == kCap1G);

    /* Erase k_hi while k_anchor remains live: MUST shrink to exact live_tail (4 MiB)! */
    assert(mf_kvstore_erase(store, &k_hi) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == (uint64_t)k4M);

    /* Anchor MUST remain 100% bit-exact after non-empty tail truncate! */
    uint32_t got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k_anchor, dst, k4M, &got_len) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x31U);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);

    /* Next put MUST land at exact offset 4 MiB, re-preallocate cleanly, and read back bit-exact! */
    fill_gen_pattern((uint8_t*)src, k4M, 0x73U);
    assert(mf_kvstore_put_aligned(store, &k_next, src, k4M) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == kCap1G);
    int sfd = open(seg_path, O_RDONLY);
    assert(sfd >= 0);
    uint8_t sample[64];
    uint8_t expect[64];
    assert(pread(sfd, sample, sizeof(sample), (off_t)k4M) == (ssize_t)sizeof(sample));
    fill_gen_pattern(expect, sizeof(expect), 0x73U);
    assert(memcmp(sample, expect, sizeof(sample)) == 0);
    close(sfd);
    assert(mf_kvstore_get_aligned(store, &k_next, dst, k4M, &got_len) == MF_KV_OK);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);

    /* Shrink again to k_anchor (4 MiB < 256 MiB), then erase final k_anchor -> MUST reach 0! */
    assert(mf_kvstore_erase(store, &k_next) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == (uint64_t)k4M);
    assert(mf_kvstore_erase(store, &k_anchor) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && seg_st.st_size == 0);

    mf_kvstore_close(store);
    cleanup_dir(dir_eph);

    /* 2b. Persistent KV_PREFIX (ephemeral_no_crc == 0): MUST NOT truncate on non-empty erase! */
    mf_kvstore_opts_init_default(&opts, dir_per);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = kCap1G;
    opts.segment_cap_bytes = kCap1G;
    opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    assert(opts.ephemeral_no_crc == 0U);
    store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    mf_kv_key_v1 kp0 = mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 0xB1242ULL, "p0", 2, 0, 0, 1U);
    mf_kv_key_v1 kp1 = mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 0xB1242ULL, "p1", 2, 1, 0, 1U);
    fill_gen_pattern((uint8_t*)src, k4M, 0x81U);
    assert(mf_kvstore_put_aligned(store, &kp0, src, k4M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x92U);
    assert(mf_kvstore_put_aligned(store, &kp1, src, k4M) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &kp1) == MF_KV_OK);
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir_per);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == kCap1G);
    assert(mf_kvstore_get_aligned(store, &kp0, dst, k4M, &got_len) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x81U);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);

    mf_kvstore_close(store);
    cleanup_dir(dir_per);
    free(dst);
    free(src);
  }
}

static void test_batch125_wave_read_erase_no_scan_and_ext_segregation(void) {
  /* 1. Ephemeral wave-batched submit/finish reads (32 MiB aligned + 20 MiB + 1337 B tail)
   *    plus METAFLUX_NVME_TRUNCATE_TAIL=0 skipping live-tail shrink cleanly. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "b125nt") != NULL);
    setenv("METAFLUX_NVME_TRUNCATE_TAIL", "0", 1);

    const uint64_t kCap1G = 1024ULL * 1024ULL * 1024ULL;
    const uint32_t k32M = 32U * 1024U * 1024U;
    const uint32_t k4M = 4U * 1024U * 1024U;
    const uint32_t k20M_tail = (20U * 1024U * 1024U) + 1337U;
    const size_t k20M_cap = align_up_4k(k20M_tail);

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = kCap1G;
    cfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = kCap1G;
    opts.segment_cap_bytes = kCap1G;
    opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k32M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k32M) == 0 && dst != NULL);

    mf_kv_key_v1 k_anc = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1250ULL, "an", 2, 0, 0, 0);
    mf_kv_key_v1 k_32 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1250ULL, "32", 2, 1, 0, 0);
    mf_kv_key_v1 k_tl = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1250ULL, "tl", 2, 2, 0, 0);

    fill_gen_pattern((uint8_t*)src, k4M, 0x21U);
    assert(mf_kvstore_put_aligned(store, &k_anc, src, k4M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k32M, 0x42U);
    assert(mf_kvstore_put_aligned(store, &k_32, src, k32M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k20M_tail, 0x63U);
    assert(mf_kvstore_put_aligned(store, &k_tl, src, k20M_tail) == MF_KV_OK);

    uint32_t got = 0U;
    memset(dst, 0, k32M);
    assert(mf_kvstore_get_aligned(store, &k_32, dst, k32M, &got) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k32M, 0x42U);
    assert(got == k32M && memcmp(src, dst, k32M) == 0);

    /* Exact-cap tail wave read via mf_blockio_submit + mf_blockio_finish */
    memset(dst, 0xCC, k20M_cap);
    assert(mf_kvstore_get_aligned(store, &k_tl, dst, k20M_tail, &got) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k20M_tail, 0x63U);
    assert(got == k20M_tail && memcmp(src, dst, k20M_tail) == 0);
    assert(((const uint8_t*)dst)[k20M_tail] == 0xCCU);

    /* With METAFLUX_NVME_TRUNCATE_TAIL=0, non-empty erase skips live-tail truncate scan. */
    assert(mf_kvstore_erase(store, &k_tl) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &k_32) == MF_KV_OK);
    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    struct stat seg_st;
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == kCap1G);

    /* Live anchor remains bit-exact; erasing final entry still truncates empty store to 0. */
    assert(mf_kvstore_get_aligned(store, &k_anc, dst, k4M, &got) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k4M, 0x21U);
    assert(got == k4M && memcmp(src, dst, k4M) == 0);
    assert(mf_kvstore_erase(store, &k_anc) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && seg_st.st_size == 0);

    unsetenv("METAFLUX_NVME_TRUNCATE_TAIL");
    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* 2. Extent segregation guard: a 2 MiB write MUST NOT shatter a 16 MiB free extent
   *    while write_head < 75% of segment_cap_bytes, so a subsequent 16 MiB write reuses offset 0! */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "b125seg") != NULL);

    const uint64_t kCap128M = 128ULL * 1024ULL * 1024ULL;
    const uint32_t k16M = 16U * 1024U * 1024U;
    const uint32_t k2M = 2U * 1024U * 1024U;

    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = kCap128M;
    cfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = kCap128M;
    opts.segment_cap_bytes = kCap128M;
    opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k16M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k16M) == 0 && dst != NULL);

    mf_kv_key_v1 k0 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1251ULL, "k0", 2, 0, 0, 0);
    mf_kv_key_v1 k1 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1251ULL, "k1", 2, 1, 0, 0);
    mf_kv_key_v1 ks = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1251ULL, "ks", 2, 2, 0, 0);
    mf_kv_key_v1 kb = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1251ULL, "kb", 2, 3, 0, 0);

    fill_gen_pattern((uint8_t*)src, k16M, 0x11U);
    assert(mf_kvstore_put_aligned(store, &k0, src, k16M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k16M, 0x22U);
    assert(mf_kvstore_put_aligned(store, &k1, src, k16M) == MF_KV_OK);
    /* Free [0..16M) while k1 pins write_head at 32M (< 75% of 128M). */
    assert(mf_kvstore_erase(store, &k0) == MF_KV_OK);

    /* Put 2 MiB ks: MUST append at 32M instead of shattering [0..16M)! */
    fill_gen_pattern((uint8_t*)src, k2M, 0x77U);
    assert(mf_kvstore_put_aligned(store, &ks, src, k2M) == MF_KV_OK);

    /* Put 16 MiB kb: MUST land at exact offset 0! */
    fill_gen_pattern((uint8_t*)src, k16M, 0x99U);
    assert(mf_kvstore_put_aligned(store, &kb, src, k16M) == MF_KV_OK);

    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    int sfd = open(seg_path, O_RDONLY);
    assert(sfd >= 0);
    uint8_t sample[64];
    uint8_t expect[64];
    assert(pread(sfd, sample, sizeof(sample), (off_t)0) == (ssize_t)sizeof(sample));
    fill_gen_pattern(expect, sizeof(expect), 0x99U);
    assert(memcmp(sample, expect, sizeof(sample)) == 0);
    assert(pread(sfd, sample, sizeof(sample), (off_t)(32ULL * 1024ULL * 1024ULL)) ==
           (ssize_t)sizeof(sample));
    fill_gen_pattern(expect, sizeof(expect), 0x77U);
    assert(memcmp(sample, expect, sizeof(sample)) == 0);
    close(sfd);

    uint32_t got = 0U;
    assert(mf_kvstore_get_aligned(store, &kb, dst, k16M, &got) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k16M, 0x99U);
    assert(got == k16M && memcmp(src, dst, k16M) == 0);

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
}

typedef struct b126_tail_reader_ctx_s {
  mf_kvstore_t* store;
  mf_kv_key_v1 key;
  void* dst;
  uint32_t expected_len;
  atomic_int failed;
} b126_tail_reader_ctx_t;

static void* b126_tail_reader_fn(void* arg) {
  b126_tail_reader_ctx_t* c = (b126_tail_reader_ctx_t*)arg;
  for (int i = 0; i < 6; ++i) {
    uint32_t got = 0U;
    int rc = mf_kvstore_get_aligned(c->store, &c->key, c->dst, c->expected_len, &got);
    if (rc == MF_KV_ERR_NOT_FOUND) {
      break;
    }
    if (rc != MF_KV_OK || got != c->expected_len) {
      atomic_store(&c->failed, 1);
      return NULL;
    }
  }
  return NULL;
}

static void test_batch126_tail_rewind_gate_and_partial_exec_sync(void) {
  char dir[256];
  assert(make_temp_dir(dir, sizeof(dir), "b126") != NULL);

  const uint64_t kCap128M = 128ULL * 1024ULL * 1024ULL;
  const uint32_t k4M = 4U * 1024U * 1024U;
  const uint32_t kPartial = (1U * 1024U * 1024U) + 1234U;
  const size_t kPartialCap = align_up_4k(kPartial);

  mf_nvme_optimal_config_v1 cfg =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  cfg.disk_quota_bytes = kCap128M;
  cfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.override_disk_quota_bytes = kCap128M;
  opts.segment_cap_bytes = kCap128M;
  opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
  opts.ephemeral_no_crc = 1U;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

  void* src = NULL;
  void* dst = NULL;
  void* rdst = NULL;
  assert(posix_memalign(&src, 4096U, k4M) == 0 && src != NULL);
  assert(posix_memalign(&dst, 4096U, k4M) == 0 && dst != NULL);
  assert(posix_memalign(&rdst, 4096U, k4M) == 0 && rdst != NULL);

  /* 1. Ephemeral partial-tail exact-cap read via exec_sync (n_sqes <= 64). */
  mf_kv_key_v1 k_anc = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1260ULL, "an", 2, 0, 0, 0);
  mf_kv_key_v1 k_pt = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1260ULL, "pt", 2, 1, 0, 0);
  mf_kv_key_v1 k_tail = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1260ULL, "tl", 2, 2, 0, 0);
  mf_kv_key_v1 k_chk = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB1260ULL, "ck", 2, 3, 0, 0);

  fill_gen_pattern((uint8_t*)src, k4M, 0x15U);
  assert(mf_kvstore_put_aligned(store, &k_anc, src, k4M) == MF_KV_OK);
  fill_gen_pattern((uint8_t*)src, kPartial, 0x5AU);
  assert(mf_kvstore_put_aligned(store, &k_pt, src, kPartial) == MF_KV_OK);

  memset(dst, 0xDD, kPartialCap);
  uint32_t got = 0U;
  assert(mf_kvstore_get_aligned(store, &k_pt, dst, kPartial, &got) == MF_KV_OK);
  assert(got == kPartial && memcmp(src, dst, kPartial) == 0);
  assert(((const uint8_t*)dst)[kPartial] == 0xDDU);

  /* 2. Concurrent tail-read + erase exercises tail_rewind_blocked gate cleanly;
   *    following k4M write must reuse rewound tail right after k_anc + k_pt. */
  const uint64_t expected_after_pt = (uint64_t)k4M + kPartialCap;
  for (uint32_t iter = 0U; iter < 8U; ++iter) {
    fill_gen_pattern((uint8_t*)src, k4M, (uint8_t)(0x70U + iter));
    assert(mf_kvstore_put_aligned(store, &k_tail, src, k4M) == MF_KV_OK);

    b126_tail_reader_ctx_t rctx;
    memset(&rctx, 0, sizeof(rctx));
    rctx.store = store;
    rctx.key = k_tail;
    rctx.dst = rdst;
    rctx.expected_len = k4M;
    atomic_init(&rctx.failed, 0);
    pthread_t rt;
    assert(pthread_create(&rt, NULL, b126_tail_reader_fn, &rctx) == 0);
    assert(mf_kvstore_erase(store, &k_tail) == MF_KV_OK);
    assert(pthread_join(rt, NULL) == 0);
    assert(atomic_load(&rctx.failed) == 0);

    fill_gen_pattern((uint8_t*)src, k4M, (uint8_t)(0x90U + iter));
    assert(mf_kvstore_put_aligned(store, &k_chk, src, k4M) == MF_KV_OK);
    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    int sfd = open(seg_path, O_RDONLY);
    assert(sfd >= 0);
    uint8_t sample[64];
    uint8_t expect[64];
    assert(pread(sfd, sample, sizeof(sample), (off_t)expected_after_pt) ==
           (ssize_t)sizeof(sample));
    close(sfd);
    fill_gen_pattern(expect, sizeof(expect), (uint8_t)(0x90U + iter));
    assert(memcmp(sample, expect, sizeof(sample)) == 0);
    assert(mf_kvstore_erase(store, &k_chk) == MF_KV_OK);
  }

  /* Anchor and partial-tail entries remain intact after rewind cycles. */
  assert(mf_kvstore_get_aligned(store, &k_anc, dst, k4M, &got) == MF_KV_OK);
  fill_gen_pattern((uint8_t*)src, k4M, 0x15U);
  assert(got == k4M && memcmp(src, dst, k4M) == 0);
  assert(mf_kvstore_get_aligned(store, &k_pt, dst, kPartial, &got) == MF_KV_OK);
  fill_gen_pattern((uint8_t*)src, kPartial, 0x5AU);
  assert(got == kPartial && memcmp(src, dst, kPartial) == 0);

  free(rdst);
  free(dst);
  free(src);
  mf_kvstore_close(store);
  cleanup_dir(dir);
}

static void test_batch127_2mib_ephemeral_read_stripe_and_persistent_compat(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "b127_r2m");
  assert(dir != NULL);

  /* 1. Ephemeral 2 MiB read stripe: exact 16 MiB, 32 MiB, and partial-tail 17 MiB + 123 B. */
  {
    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.read_qd = 64U;
    cfg.write_qd = 64U;
    cfg.disk_quota_bytes = 256ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 1024ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.segment_cap_bytes = cfg.disk_quota_bytes;
    opts.ephemeral_no_crc = 1U;
    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t k16M = 16U * 1024U * 1024U;
    const uint32_t k32M = 32U * 1024U * 1024U;
    const uint32_t kPart = 17U * 1024U * 1024U + 123U;
    const uint32_t kCap = k32M + 4096U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, kCap) == 0);
    assert(posix_memalign(&dst, 4096U, kCap) == 0);

    mf_kv_key_v1 k1 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB127ULL, "16m", 3, 0, 0, 0);
    mf_kv_key_v1 k2 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB127ULL, "32m", 3, 0, 0, 0);
    mf_kv_key_v1 k3 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB127ULL, "prt", 3, 0, 0, 0);

    fill_gen_pattern((uint8_t*)src, k16M, 0x11U);
    assert(mf_kvstore_put_aligned(store, &k1, src, k16M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, k32M, 0x22U);
    assert(mf_kvstore_put_aligned(store, &k2, src, k32M) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, kPart, 0x33U);
    assert(mf_kvstore_put_aligned(store, &k3, src, kPart) == MF_KV_OK);

    uint32_t got = 0U;
    memset(dst, 0xAA, k16M);
    assert(mf_kvstore_get_aligned(store, &k1, dst, k16M, &got) == MF_KV_OK && got == k16M);
    fill_gen_pattern((uint8_t*)src, k16M, 0x11U);
    assert(memcmp(src, dst, k16M) == 0);

    memset(dst, 0xBB, k32M);
    assert(mf_kvstore_get_aligned(store, &k2, dst, k32M, &got) == MF_KV_OK && got == k32M);
    fill_gen_pattern((uint8_t*)src, k32M, 0x22U);
    assert(memcmp(src, dst, k32M) == 0);

    memset(dst, 0xCC, kPart + 16U);
    assert(mf_kvstore_get_aligned(store, &k3, dst, kPart, &got) == MF_KV_OK && got == kPart);
    fill_gen_pattern((uint8_t*)src, kPart, 0x33U);
    assert(memcmp(src, dst, kPart) == 0);
    assert(((const uint8_t*)dst)[kPart] == 0xCCU);

    free(dst);
    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* 2. Persistent KV_PREFIX v2 header+CRC path stays 100% compatible across reopen. */
  {
    char* pdir = make_temp_dir(tmpl, sizeof(tmpl), "b127_pers");
    assert(pdir != NULL);
    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.daily_write_budget_bytes = 256ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, pdir);
    opts.explicit_config = &cfg;
    opts.segment_cap_bytes = cfg.disk_quota_bytes;
    opts.auto_flush_index_on_close = 1U;
    opts.ephemeral_no_crc = 0U;

    const uint32_t kBlob = 4U * 1024U * 1024U + 37U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, kBlob + 4096U) == 0);
    assert(posix_memalign(&dst, 4096U, kBlob + 4096U) == 0);
    fill_gen_pattern((uint8_t*)src, kBlob, 0x77U);
    mf_kv_key_v1 kp = mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 0xB127ULL, "pers", 4, 1, 2, 0);

    mf_kvstore_t* s1 = NULL;
    assert(mf_kvstore_open(&opts, &s1) == MF_KV_OK);
    assert(mf_kvstore_is_ephemeral(s1) == 0);
    assert(mf_kvstore_put_aligned(s1, &kp, src, kBlob) == MF_KV_OK);
    mf_kvstore_close(s1);

    mf_kvstore_t* s2 = NULL;
    assert(mf_kvstore_open(&opts, &s2) == MF_KV_OK);
    uint32_t got = 0U;
    assert(mf_kvstore_get_aligned(s2, &kp, dst, kBlob, &got) == MF_KV_OK && got == kBlob);
    assert(memcmp(src, dst, kBlob) == 0);
    mf_kvstore_close(s2);
    free(dst);
    free(src);
    cleanup_dir(pdir);
  }
}

static void test_batch134_ephemeral_overwrite_reclaims_extents(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "b134_ow");
  assert(dir != NULL);

  mf_nvme_optimal_config_v1 cfg =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  cfg.read_qd = 64U;
  cfg.write_qd = 64U;
  cfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
  cfg.daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.segment_cap_bytes = cfg.disk_quota_bytes;
  opts.ephemeral_no_crc = 1U;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

  const uint32_t kMax = 2U * 1024U * 1024U;
  void* src = NULL;
  void* dst = NULL;
  assert(posix_memalign(&src, 4096U, kMax) == 0);
  assert(posix_memalign(&dst, 4096U, kMax) == 0);

  /* Overwrite 4 keys 40 times with alternating different sizes (shrink & grow):
   * 80 MiB total written across 64 MiB segment. Without reclaiming overwritten
   * extents, write_head would wrap and evict the cold anchor key k_anc! */
  mf_kv_key_v1 k_anc = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB134ULL, "anc", 3, 0, 0, 0);
  fill_gen_pattern((uint8_t*)src, 1024U * 1024U, 0xA1U);
  assert(mf_kvstore_put_aligned(store, &k_anc, src, 1024U * 1024U) == MF_KV_OK);

  mf_kv_key_v1 keys[4];
  uint32_t last_sz[4] = {0U, 0U, 0U, 0U};
  uint8_t last_pat[4] = {0U, 0U, 0U, 0U};
  for (int i = 0; i < 4; ++i) {
    char name[16];
    snprintf(name, sizeof(name), "ow_%d", i);
    keys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB134ULL, name, strlen(name), 0, 0, 0);
  }
  for (int step = 0; step < 40; ++step) {
    for (int i = 0; i < 4; ++i) {
      const uint32_t sz =
          ((step + i) % 3 == 0) ? (1536U * 1024U)
          : (((step + i) % 3 == 1) ? (1408U * 1024U) : (1600U * 1024U));
      const uint8_t pat = (uint8_t)(0x10U + (uint32_t)step * 3U + (uint32_t)i);
      fill_gen_pattern((uint8_t*)src, sz, pat);
      assert(mf_kvstore_put_aligned(store, &keys[i], src, sz) == MF_KV_OK);
      last_sz[i] = sz;
      last_pat[i] = pat;
    }
  }
  uint32_t got = 0U;
  /* Cold anchor must still be present and bit-identical! */
  assert(mf_kvstore_get_aligned(store, &k_anc, dst, kMax, &got) == MF_KV_OK);
  fill_gen_pattern((uint8_t*)src, 1024U * 1024U, 0xA1U);
  assert(got == 1024U * 1024U && memcmp(src, dst, 1024U * 1024U) == 0);
  for (int i = 0; i < 4; ++i) {
    assert(mf_kvstore_get_aligned(store, &keys[i], dst, kMax, &got) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, last_sz[i], last_pat[i]);
    assert(got == last_sz[i] && memcmp(src, dst, last_sz[i]) == 0);
  }

  free(dst);
  free(src);
  mf_kvstore_close(store);
  cleanup_dir(dir);
}

static void test_batch135_ephemeral_shrink_grow_in_place_and_coalesce(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "b135_sg");
  assert(dir != NULL);

  mf_nvme_optimal_config_v1 cfg =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  cfg.read_qd = 64U;
  cfg.write_qd = 64U;
  cfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
  cfg.daily_write_budget_bytes = 4096ULL * 1024ULL * 1024ULL;
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.segment_cap_bytes = cfg.disk_quota_bytes;
  opts.ephemeral_no_crc = 1U;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

  const uint32_t kMax = 16U * 1024U * 1024U;
  void* src = NULL;
  void* dst = NULL;
  assert(posix_memalign(&src, 4096U, kMax) == 0);
  assert(posix_memalign(&dst, 4096U, kMax) == 0);

  /* Fill 48 MiB of 64 MiB segment: anchor + 3 oscillating keys, leaving 16 MiB headroom. */
  mf_kv_key_v1 k_anc = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB135ULL, "anc", 3, 0, 0, 0);
  fill_gen_pattern((uint8_t*)src, 12U * 1024U * 1024U, 0xB1U);
  assert(mf_kvstore_put_aligned(store, &k_anc, src, 12U * 1024U * 1024U) == MF_KV_OK);

  mf_kv_key_v1 keys[3];
  uint32_t last_sz[3] = {0U, 0U, 0U};
  uint8_t last_pat[3] = {0U, 0U, 0U};
  for (int i = 0; i < 3; ++i) {
    char name[16];
    snprintf(name, sizeof(name), "sg_%d", i);
    keys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB135ULL, name, strlen(name), 0, 0, 0);
    const uint32_t sz = 12U * 1024U * 1024U;
    const uint8_t pat = (uint8_t)(0x20U + (unsigned)i);
    fill_gen_pattern((uint8_t*)src, sz, pat);
    assert(mf_kvstore_put_aligned(store, &keys[i], src, sz) == MF_KV_OK);
    last_sz[i] = sz;
    last_pat[i] = pat;
  }

  /* Oscillate keys[0..2] shrink -> grow-back -> exact -> grow-at-tail (key 2) across 20 steps:
   * > 700 MiB total written inside a 64 MiB segment with 0 evictions & exact live_bytes! */
  for (int step = 0; step < 20; ++step) {
    for (int i = 0; i < 3; ++i) {
      uint32_t sz = 12U * 1024U * 1024U;
      if ((step + i) % 4 == 1) sz -= 64U * 1024U;       /* shrink-in-place (frees 64 KiB tail) */
      else if ((step + i) % 4 == 2) sz = 12U * 1024U * 1024U; /* grow-in-place into freed tail */
      else if ((step + i) % 4 == 3 && i == 2) sz += 128U * 1024U; /* grow-in-place at write_head */
      const uint8_t pat = (uint8_t)(0x30U + (unsigned)step * 5U + (unsigned)i);
      fill_gen_pattern((uint8_t*)src, sz, pat);
      assert(mf_kvstore_put_aligned(store, &keys[i], src, sz) == MF_KV_OK);
      last_sz[i] = sz;
      last_pat[i] = pat;

      mf_kvstore_stats_t st;
      mf_kvstore_get_stats(store, &st);
      const uint64_t expected_live = 12ULL * 1024ULL * 1024ULL +
                                     (uint64_t)last_sz[0] + last_sz[1] + last_sz[2];
      assert(st.entry_count == 4U);
      assert(st.live_bytes == expected_live);
      assert(st.eviction_count == 0U);
    }
  }

  uint32_t got = 0U;
  assert(mf_kvstore_get_aligned(store, &k_anc, dst, kMax, &got) == MF_KV_OK);
  fill_gen_pattern((uint8_t*)src, 12U * 1024U * 1024U, 0xB1U);
  assert(got == 12U * 1024U * 1024U && memcmp(src, dst, got) == 0);
  for (int i = 0; i < 3; ++i) {
    assert(mf_kvstore_get_aligned(store, &keys[i], dst, kMax, &got) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, last_sz[i], last_pat[i]);
    assert(got == last_sz[i] && memcmp(src, dst, got) == 0);
  }

  /* Verify tail rewind + live_bytes accuracy when deleting key[2] after grow-at-tail. */
  assert(mf_kvstore_erase(store, &keys[2]) == MF_KV_OK);
  mf_kvstore_stats_t st;
  mf_kvstore_get_stats(store, &st);
  assert(st.entry_count == 3U);
  assert(st.live_bytes == 12ULL * 1024ULL * 1024ULL + last_sz[0] + last_sz[1]);

  free(dst);
  free(src);
  mf_kvstore_close(store);
  cleanup_dir(dir);
}

typedef struct {
  mf_kvstore_t* store;
  const mf_kv_key_v1* keys;
  uint32_t num_keys;
  uint32_t tid;
  _Atomic int* stop_flag;
  uint64_t ok_ops;
  uint64_t contains_ops;
} b205_seqlock_ctx_t;

static void* b205_seqlock_reader_fn(void* arg) {
  b205_seqlock_ctx_t* c = (b205_seqlock_ctx_t*)arg;
  const uint32_t kMaxBytes = 16384U;
  uint8_t* buf = NULL;
  assert(posix_memalign((void**)&buf, 4096U, kMaxBytes) == 0 && buf != NULL);
  uint64_t rng = 0x123456789ABCDEF0ULL ^ ((uint64_t)(c->tid + 1U) * 0x9E3779B97F4A7C15ULL);
  while (!atomic_load_explicit(c->stop_flag, memory_order_acquire)) {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    const uint32_t kidx = (uint32_t)((rng * 0x2545F4914F6CDD1DULL) % c->num_keys);
    uint32_t clen = 0U;
    (void)mf_kvstore_contains(c->store, &c->keys[kidx], &clen);
    uint32_t hslot = 0U;
    (void)mf_kvstore_hotpool_lookup(c->store, &c->keys[kidx], &hslot);
    c->contains_ops++;

    uint32_t got = 0U;
    int rc = mf_kvstore_get_aligned(c->store, &c->keys[kidx], buf, kMaxBytes, &got);
    if (rc == MF_KV_OK) {
      /* Writers fill every byte with a single version tag byte (0x10..0xEF). */
      assert(got == 4096U || got == 8192U || got == 12288U);
      const uint8_t tag = buf[0];
      assert(tag >= 0x10U && tag <= 0xEFU);
      assert(buf[got / 2U] == tag && buf[got - 1U] == tag);
      c->ok_ops++;
    } else {
      assert(rc == MF_KV_ERR_NOT_FOUND);
    }
  }
  free(buf);
  return NULL;
}

static void* b205_seqlock_writer_fn(void* arg) {
  b205_seqlock_ctx_t* c = (b205_seqlock_ctx_t*)arg;
  const uint32_t kMaxBytes = 16384U;
  uint8_t* buf = NULL;
  assert(posix_memalign((void**)&buf, 4096U, kMaxBytes) == 0 && buf != NULL);
  uint64_t rng = 0xCAFEBABE13370001ULL ^ ((uint64_t)(c->tid + 17U) * 0xBF58476D1CE4E5B9ULL);
  uint32_t iter = 0U;
  while (!atomic_load_explicit(c->stop_flag, memory_order_acquire)) {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    const uint32_t kidx = (uint32_t)((rng * 0x2545F4914F6CDD1DULL) % c->num_keys);
    const uint32_t sz = (iter % 3U == 0U) ? 4096U : ((iter % 3U == 1U) ? 8192U : 12288U);
    const uint8_t tag = (uint8_t)(0x10U + ((c->tid * 13U + iter) % 200U));
    memset(buf, (int)tag, sz);
    assert(mf_kvstore_put_aligned(c->store, &c->keys[kidx], buf, sz) == MF_KV_OK);
    if ((iter & 7U) == 0U) {
      (void)mf_kvstore_hotpool_pin(c->store, &c->keys[kidx], sz, kidx);
    } else if ((iter & 7U) == 4U) {
      (void)mf_kvstore_hotpool_unpin(c->store, &c->keys[kidx]);
    }
    if ((iter & 15U) == 15U && kidx >= 16U) {
      int erc = mf_kvstore_erase(c->store, &c->keys[kidx]);
      assert(erc == MF_KV_OK || erc == MF_KV_ERR_NOT_FOUND);
    }
    c->ok_ops++;
    iter++;
  }
  free(buf);
  return NULL;
}

static void test_batch205_seqlock_8r6w_concurrent_integrity(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "b205seq");
  assert(dir != NULL);

  mf_nvme_optimal_config_v1 cfg =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  cfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
  cfg.hot_pool_bytes = 16ULL * 1024ULL * 1024ULL;
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.override_disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
  opts.segment_cap_bytes = 64ULL * 1024ULL * 1024ULL;
  opts.override_daily_write_budget_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
  opts.ephemeral_no_crc = 1U;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

  const uint32_t kNumKeys = 48U;
  mf_kv_key_v1 keys[48];
  uint8_t* init_buf = NULL;
  assert(posix_memalign((void**)&init_buf, 4096U, 4096U) == 0 && init_buf != NULL);
  memset(init_buf, 0x22, 4096U);
  for (uint32_t i = 0U; i < kNumKeys; ++i) {
    keys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 20500ULL, &i, sizeof(i), 0U, i, 0U);
    assert(mf_kvstore_put_aligned(store, &keys[i], init_buf, 4096U) == MF_KV_OK);
  }
  free(init_buf);

  _Atomic int stop_flag = 0;
  pthread_t rth[8];
  pthread_t wth[6];
  b205_seqlock_ctx_t rctx[8];
  b205_seqlock_ctx_t wctx[6];
  for (uint32_t i = 0U; i < 8U; ++i) {
    memset(&rctx[i], 0, sizeof(rctx[i]));
    rctx[i].store = store;
    rctx[i].keys = keys;
    rctx[i].num_keys = kNumKeys;
    rctx[i].tid = i;
    rctx[i].stop_flag = &stop_flag;
    assert(pthread_create(&rth[i], NULL, b205_seqlock_reader_fn, &rctx[i]) == 0);
  }
  for (uint32_t i = 0U; i < 6U; ++i) {
    memset(&wctx[i], 0, sizeof(wctx[i]));
    wctx[i].store = store;
    wctx[i].keys = keys;
    wctx[i].num_keys = kNumKeys;
    wctx[i].tid = i;
    wctx[i].stop_flag = &stop_flag;
    assert(pthread_create(&wth[i], NULL, b205_seqlock_writer_fn, &wctx[i]) == 0);
  }
  usleep(200000);
  atomic_store_explicit(&stop_flag, 1, memory_order_release);

  uint64_t total_r = 0ULL, total_w = 0ULL, total_c = 0ULL;
  for (uint32_t i = 0U; i < 8U; ++i) {
    pthread_join(rth[i], NULL);
    total_r += rctx[i].ok_ops;
    total_c += rctx[i].contains_ops;
  }
  for (uint32_t i = 0U; i < 6U; ++i) {
    pthread_join(wth[i], NULL);
    total_w += wctx[i].ok_ops;
  }
  assert(total_r > 0ULL && total_w > 0ULL && total_c > 0ULL);

  mf_kvstore_close(store);
  cleanup_dir(dir);
}

static void test_batch208_ephemeral_reuse_floor_and_trim_empty(void) {
  /* 1. Ephemeral store with 256 MiB warm reuse floor inside 1 GiB segment cap:
   *    - Erase-to-empty shrinks excess (> floor + 512 MiB) down to floor (not 0),
   *    - Subsequent put reuses offset 0 in-place without re-growing segment,
   *    - mf_kvstore_trim_empty() is a no-op while non-empty and truncates to 0 when empty,
   *    - mf_kvstore_close() truncates empty ephemeral segment to 0. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "b208fl") != NULL);

    const uint64_t kCap1G = 1024ULL * 1024ULL * 1024ULL;
    const uint64_t kFloor256M = 256ULL * 1024ULL * 1024ULL;
    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = kCap1G;
    cfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = kCap1G;
    opts.segment_cap_bytes = kCap1G;
    opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    mf_kvstore_set_ephemeral_reuse_floor(store, kFloor256M);

    const uint32_t k4M = 4U * 1024U * 1024U;
    void* src = NULL;
    void* dst = NULL;
    assert(posix_memalign(&src, 4096U, k4M) == 0 && src != NULL);
    assert(posix_memalign(&dst, 4096U, k4M) == 0 && dst != NULL);

    mf_kv_key_v1 k0 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB2081ULL, "f0", 2, 0, 0, 0);
    mf_kv_key_v1 k1 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB2081ULL, "f1", 2, 1, 0, 0);
    mf_kv_key_v1 k2 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB2081ULL, "f2", 2, 2, 0, 0);

    fill_gen_pattern((uint8_t*)src, k4M, 0xA1U);
    assert(mf_kvstore_put_aligned(store, &k0, src, k4M) == MF_KV_OK);

    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    struct stat seg_st;
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == kCap1G);

    /* Erase k0 -> entry_count == 0, prealloc (1 GiB) - floor (256 MiB) >= 512 MiB
     * -> shrinks to exactly kFloor256M (NOT 0). */
    assert(mf_kvstore_erase(store, &k0) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == kFloor256M);

    /* Next put reuses offset 0 inside the warm 256 MiB floor (proactive lookahead
     * may extend prealloc back up to kCap1G since lookahead=1 GiB > kFloor256M). */
    fill_gen_pattern((uint8_t*)src, k4M, 0xB2U);
    assert(mf_kvstore_put_aligned(store, &k1, src, k4M) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size >= kFloor256M);
    {
      int sfd = open(seg_path, O_RDONLY);
      assert(sfd >= 0);
      uint8_t sample[64];
      uint8_t expect[64];
      assert(pread(sfd, sample, sizeof(sample), 0) == (ssize_t)sizeof(sample));
      fill_gen_pattern(expect, sizeof(expect), 0xB2U);
      assert(memcmp(sample, expect, sizeof(sample)) == 0);
      close(sfd);
    }
    uint32_t got_len = 0U;
    assert(mf_kvstore_get_aligned(store, &k1, dst, k4M, &got_len) == MF_KV_OK);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);

    /* trim_empty() while non-empty MUST be a no-op! */
    const off_t live_sz = seg_st.st_size;
    mf_kvstore_trim_empty(store);
    assert(stat(seg_path, &seg_st) == 0 && seg_st.st_size == live_sz);
    assert(mf_kvstore_get_aligned(store, &k1, dst, k4M, &got_len) == MF_KV_OK);
    assert(got_len == k4M && memcmp(src, dst, k4M) == 0);

    /* Erase k1 -> shrinks back to kFloor256M (stays warm, NOT 0); trim_empty() -> 0. */
    assert(mf_kvstore_erase(store, &k1) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == kFloor256M);
    mf_kvstore_trim_empty(store);
    assert(stat(seg_path, &seg_st) == 0 && seg_st.st_size == 0);

    /* Re-populate, erase to warm floor, then close -> close trims empty segment to 0! */
    fill_gen_pattern((uint8_t*)src, k4M, 0xC3U);
    assert(mf_kvstore_put_aligned(store, &k2, src, k4M) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &k2) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == kFloor256M);

    free(dst);
    free(src);
    mf_kvstore_close(store);
    assert(stat(seg_path, &seg_st) == 0 && seg_st.st_size == 0);
    cleanup_dir(dir);
  }

  /* 1b. Reuse floor equal to segment_cap (320 MiB): zero re-growth on erase + rewrite. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "b208f2") != NULL);

    const uint64_t kCap320M = 320ULL * 1024ULL * 1024ULL;
    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = kCap320M;
    cfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = kCap320M;
    opts.segment_cap_bytes = kCap320M;
    opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    mf_kvstore_set_ephemeral_reuse_floor(store, kCap320M);

    const uint32_t k4M = 4U * 1024U * 1024U;
    void* src = NULL;
    assert(posix_memalign(&src, 4096U, k4M) == 0 && src != NULL);
    mf_kv_key_v1 k0 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB2083ULL, "w0", 2, 0, 0, 0);
    mf_kv_key_v1 k1 = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB2083ULL, "w1", 2, 1, 0, 0);

    fill_gen_pattern((uint8_t*)src, k4M, 0xD4U);
    assert(mf_kvstore_put_aligned(store, &k0, src, k4M) == MF_KV_OK);
    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    struct stat seg_st;
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == kCap320M);
    assert(mf_kvstore_erase(store, &k0) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == kCap320M);
    fill_gen_pattern((uint8_t*)src, k4M, 0xE5U);
    assert(mf_kvstore_put_aligned(store, &k1, src, k4M) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == kCap320M);
    assert(mf_kvstore_erase(store, &k1) == MF_KV_OK);
    assert(stat(seg_path, &seg_st) == 0 && (uint64_t)seg_st.st_size == kCap320M);
    mf_kvstore_trim_empty(store);
    assert(stat(seg_path, &seg_st) == 0 && seg_st.st_size == 0);

    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* 2. Persistent store (ephemeral_no_crc == 0): reuse floor & trim_empty are strict no-ops. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "b208per") != NULL);

    const uint64_t kCap320M = 320ULL * 1024ULL * 1024ULL;
    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = kCap320M;
    cfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = kCap320M;
    opts.segment_cap_bytes = kCap320M;
    opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 0U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
    mf_kvstore_set_ephemeral_reuse_floor(store, 64ULL * 1024ULL * 1024ULL);

    const uint32_t k1M = 1U * 1024U * 1024U;
    void* src = NULL;
    assert(posix_memalign(&src, 4096U, k1M) == 0 && src != NULL);
    memset(src, 0x5A, k1M);
    mf_kv_key_v1 kp = mf_kvstore_make_key(MF_KV_NS_KV_PREFIX, 0xB2082ULL, "p0", 2, 0, 0, 0);
    assert(mf_kvstore_put_aligned(store, &kp, src, k1M) == MF_KV_OK);
    assert(mf_kvstore_erase(store, &kp) == MF_KV_OK);

    char seg_path[512];
    snprintf(seg_path, sizeof(seg_path), "%s/kvstore.seg", dir);
    struct stat seg_st;
    assert(stat(seg_path, &seg_st) == 0 && seg_st.st_size > 0);
    const off_t before_sz = seg_st.st_size;
    mf_kvstore_trim_empty(store);
    assert(stat(seg_path, &seg_st) == 0 && seg_st.st_size == before_sz);

    free(src);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }
}

static void test_batch218_ephemeral_ring_recycling_and_extent_stats(void) {
  char dir[256];
  assert(make_temp_dir(dir, sizeof(dir), "b218rng") != NULL);

  const uint64_t kCap1G = 1024ULL * 1024ULL * 1024ULL;
  const uint64_t kFloor256M = 256ULL * 1024ULL * 1024ULL;
  mf_nvme_optimal_config_v1 cfg =
      make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
  cfg.disk_quota_bytes = kCap1G;
  cfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
  mf_kvstore_opts_t opts;
  mf_kvstore_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.override_disk_quota_bytes = kCap1G;
  opts.segment_cap_bytes = kCap1G;
  opts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
  opts.ephemeral_no_crc = 1U;

  mf_kvstore_t* store = NULL;
  assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);
  mf_kvstore_set_ephemeral_reuse_floor(store, kFloor256M);

  const uint32_t kNumKeys = 32U;
  const uint32_t kMaxSz = 5U * 1024U * 1024U;
  void* src = NULL;
  void* dst = NULL;
  assert(posix_memalign(&src, 4096U, kMaxSz) == 0 && src != NULL);
  assert(posix_memalign(&dst, 4096U, kMaxSz) == 0 && dst != NULL);

  mf_kv_key_v1 keys[32];
  uint32_t last_sz[32];
  uint8_t last_pat[32];
  for (uint32_t i = 0U; i < kNumKeys; ++i) {
    keys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 0xB2181ULL, "rng", 3, i, 0, 0);
    last_sz[i] = 0U;
    last_pat[i] = 0U;
  }

  /* 6 waves of 32 variable-size (3 MiB..5 MiB, ~128 MiB/wave -> ~768 MiB total) overwrites
   * inside a 256 MiB reuse floor (1 GiB segment cap): bounded sequential ring recycling
   * must keep max_extent_end bounded inside the 256 MiB floor, with 0 evictions, dominant
   * sequential writes, and 100% bit-exact readback integrity. */
  const uint32_t sz_table[4] = {
      3U * 1024U * 1024U,
      4U * 1024U * 1024U,
      4U * 1024U * 1024U + 512U * 1024U,
      3U * 1024U * 1024U + 512U * 1024U,
  };
  for (uint32_t wave = 0U; wave < 6U; ++wave) {
    for (uint32_t i = 0U; i < kNumKeys; ++i) {
      const uint32_t sz = sz_table[(wave + i) & 3U];
      const uint8_t pat = (uint8_t)(0x20U + wave * 19U + i);
      fill_gen_pattern((uint8_t*)src, sz, pat);
      assert(mf_kvstore_put_aligned(store, &keys[i], src, sz) == MF_KV_OK);
      last_sz[i] = sz;
      last_pat[i] = pat;
    }
    /* Verify mid-sweep live integrity on a stride of keys. */
    for (uint32_t i = 0U; i < kNumKeys; i += 5U) {
      uint32_t got = 0U;
      assert(mf_kvstore_get_aligned(store, &keys[i], dst, kMaxSz, &got) == MF_KV_OK);
      fill_gen_pattern((uint8_t*)src, last_sz[i], last_pat[i]);
      assert(got == last_sz[i] && memcmp(src, dst, got) == 0);
    }
  }

  for (uint32_t i = 0U; i < kNumKeys; ++i) {
    uint32_t got = 0U;
    assert(mf_kvstore_get_aligned(store, &keys[i], dst, kMaxSz, &got) == MF_KV_OK);
    fill_gen_pattern((uint8_t*)src, last_sz[i], last_pat[i]);
    assert(got == last_sz[i] && memcmp(src, dst, got) == 0);
  }

  mf_kvstore_stats_t st;
  mf_kvstore_get_stats(store, &st);
  assert(st.entry_count == kNumKeys);
  assert(st.eviction_count == 0U);

  mf_kvstore_extent_stats_t est;
  mf_kvstore_get_extent_stats(store, &est);
  assert(est.bytes_written_total >= 650ULL * 1024ULL * 1024ULL);
  assert(est.lba_recycled_bytes >= 400ULL * 1024ULL * 1024ULL);
  assert(est.peak_max_extent_end_bytes <= kFloor256M);
  assert(est.truncate_calls == 0U);
  assert(est.seq_writes > est.rand_jumps * 4ULL);
  assert(est.free_extent_splits == 0U);

  /* Erase all keys and confirm segment stays warm at reuse floor without extra truncates. */
  for (uint32_t i = 0U; i < kNumKeys; ++i) {
    assert(mf_kvstore_erase(store, &keys[i]) == MF_KV_OK);
  }
  mf_kvstore_get_stats(store, &st);
  assert(st.entry_count == 0U && st.live_bytes == 0U);

  free(dst);
  free(src);
  mf_kvstore_close(store);
  cleanup_dir(dir);

  /* Phase 2: 6R+4W concurrent variable-size overwrite stress under ephemeral_ring_mode=1. */
  {
    char cdir[256];
    assert(make_temp_dir(cdir, sizeof(cdir), "b218r64") != NULL);

    const uint64_t kCap512M = 512ULL * 1024ULL * 1024ULL;
    const uint64_t kFloor = 256ULL * 1024ULL * 1024ULL;
    mf_nvme_optimal_config_v1 ccfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    ccfg.disk_quota_bytes = kCap512M;
    ccfg.daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t copts;
    mf_kvstore_opts_init_default(&copts, cdir);
    copts.explicit_config = &ccfg;
    copts.override_disk_quota_bytes = kCap512M;
    copts.segment_cap_bytes = kCap512M;
    copts.override_daily_write_budget_bytes = 8192ULL * 1024ULL * 1024ULL;
    copts.ephemeral_no_crc = 1U;

    mf_kvstore_t* cstore = NULL;
    assert(mf_kvstore_open(&copts, &cstore) == MF_KV_OK);
    mf_kvstore_set_ephemeral_reuse_floor(cstore, kFloor);

    const uint32_t kCKeys = 32U;
    mf_kv_key_v1 ckeys[32];
    uint8_t* init_buf = NULL;
    assert(posix_memalign((void**)&init_buf, 4096U, 4096U) == 0 && init_buf != NULL);
    memset(init_buf, 0x33, 4096U);
    for (uint32_t i = 0U; i < kCKeys; ++i) {
      ckeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 21800ULL, &i, sizeof(i), 0U, i, 0U);
      assert(mf_kvstore_put_aligned(cstore, &ckeys[i], init_buf, 4096U) == MF_KV_OK);
    }
    free(init_buf);

    _Atomic int stop_flag = 0;
    pthread_t rth[6];
    pthread_t wth[4];
    b205_seqlock_ctx_t rctx[6];
    b205_seqlock_ctx_t wctx[4];
    for (uint32_t i = 0U; i < 6U; ++i) {
      memset(&rctx[i], 0, sizeof(rctx[i]));
      rctx[i].store = cstore;
      rctx[i].keys = ckeys;
      rctx[i].num_keys = kCKeys;
      rctx[i].tid = i;
      rctx[i].stop_flag = &stop_flag;
      assert(pthread_create(&rth[i], NULL, b205_seqlock_reader_fn, &rctx[i]) == 0);
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
      memset(&wctx[i], 0, sizeof(wctx[i]));
      wctx[i].store = cstore;
      wctx[i].keys = ckeys;
      wctx[i].num_keys = kCKeys;
      wctx[i].tid = i;
      wctx[i].stop_flag = &stop_flag;
      assert(pthread_create(&wth[i], NULL, b205_seqlock_writer_fn, &wctx[i]) == 0);
    }
    usleep(200000);
    atomic_store_explicit(&stop_flag, 1, memory_order_release);

    uint64_t total_r = 0ULL, total_w = 0ULL;
    for (uint32_t i = 0U; i < 6U; ++i) {
      pthread_join(rth[i], NULL);
      total_r += rctx[i].ok_ops;
    }
    for (uint32_t i = 0U; i < 4U; ++i) {
      pthread_join(wth[i], NULL);
      total_w += wctx[i].ok_ops;
    }
    assert(total_r > 0ULL && total_w > 0ULL);
    mf_kvstore_extent_stats_t cest;
    mf_kvstore_get_extent_stats(cstore, &cest);
    assert(cest.bytes_written_total > 0ULL);
    assert(cest.peak_max_extent_end_bytes <= kFloor);

    mf_kvstore_close(cstore);
    cleanup_dir(cdir);
  }
}

typedef struct {
  mf_kvstore_t* store;
  const mf_kv_key_v1* keys;
  uint32_t num_keys;
  uint32_t item_len;
  _Atomic int* stop_flag;
  _Atomic int* failed;
  uint64_t ok_reads;
} b219_batch_reader_ctx_t;

static void* b219_batch_reader_fn(void* arg) {
  b219_batch_reader_ctx_t* c = (b219_batch_reader_ctx_t*)arg;
  void* dst = NULL;
  if (posix_memalign(&dst, 4096U, c->item_len) != 0 || dst == NULL) {
    atomic_store(c->failed, 1);
    return NULL;
  }
  while (!atomic_load_explicit(c->stop_flag, memory_order_acquire) &&
         !atomic_load_explicit(c->failed, memory_order_acquire)) {
    for (uint32_t i = 0U; i < c->num_keys; ++i) {
      uint32_t got = 0U;
      int rc = mf_kvstore_get_aligned(c->store, &c->keys[i], dst, c->item_len, &got);
      if (rc == MF_KV_OK) {
        if (got != c->item_len || !verify_gen_pattern((const uint8_t*)dst, got)) {
          atomic_store(c->failed, 1);
          break;
        }
        c->ok_reads++;
      } else if (rc != MF_KV_ERR_NOT_FOUND) {
        atomic_store(c->failed, 1);
        break;
      }
    }
  }
  free(dst);
  return NULL;
}

static void test_batch219_put_aligned_batch_and_concurrent_readers(void) {
  /* Phase 1: Ephemeral contiguous 4-item single-wave batch + edge-case fallbacks. */
  {
    char dir[256];
    assert(make_temp_dir(dir, sizeof(dir), "b219bat") != NULL);

    const uint64_t kCap256M = 256ULL * 1024ULL * 1024ULL;
    mf_nvme_optimal_config_v1 cfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    cfg.disk_quota_bytes = kCap256M;
    cfg.daily_write_budget_bytes = 2048ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t opts;
    mf_kvstore_opts_init_default(&opts, dir);
    opts.explicit_config = &cfg;
    opts.override_disk_quota_bytes = kCap256M;
    opts.segment_cap_bytes = kCap256M;
    opts.override_daily_write_budget_bytes = 2048ULL * 1024ULL * 1024ULL;
    opts.ephemeral_no_crc = 1U;

    mf_kvstore_t* store = NULL;
    assert(mf_kvstore_open(&opts, &store) == MF_KV_OK);

    const uint32_t lens[4] = {
        4U * 1024U * 1024U,
        1U * 1024U * 1024U,
        4U * 1024U * 1024U,
        2U * 1024U * 1024U,
    };
    mf_kv_key_v1 keys[4];
    uint8_t* bufs[4] = {NULL, NULL, NULL, NULL};
    mf_kv_put_item_v1 items[4];
    for (uint32_t i = 0U; i < 4U; ++i) {
      keys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 21901ULL, &i, sizeof(i), 0U, i, 0U);
      void* p = NULL;
      assert(posix_memalign(&p, 4096U, lens[i]) == 0 && p != NULL);
      bufs[i] = (uint8_t*)p;
      fill_gen_pattern(bufs[i], lens[i], (uint8_t)(0x21U + i));
      items[i].key = &keys[i];
      items[i].aligned_data = bufs[i];
      items[i].len = lens[i];
    }

    assert(mf_kvstore_put_aligned_batch(store, items, 4U) == MF_KV_OK);
    mf_kvstore_extent_stats_t est;
    mf_kvstore_get_extent_stats(store, &est);
    assert(est.put_append_new == 4ULL);
    assert(est.seq_writes == 4ULL && est.rand_jumps == 0ULL);

    void* dst = NULL;
    assert(posix_memalign(&dst, 4096U, 4U * 1024U * 1024U) == 0 && dst != NULL);
    for (uint32_t i = 0U; i < 4U; ++i) {
      uint32_t got = 0U;
      assert(mf_kvstore_get_aligned(store, &keys[i], dst, lens[i], &got) == MF_KV_OK);
      assert(got == lens[i] && memcmp(bufs[i], dst, lens[i]) == 0);
    }

    /* Fallback 1: overwrite existing keys in a batch. */
    for (uint32_t i = 0U; i < 4U; ++i) {
      fill_gen_pattern(bufs[i], lens[i], (uint8_t)(0x61U + i));
    }
    assert(mf_kvstore_put_aligned_batch(store, items, 4U) == MF_KV_OK);
    for (uint32_t i = 0U; i < 4U; ++i) {
      uint32_t got = 0U;
      assert(mf_kvstore_get_aligned(store, &keys[i], dst, lens[i], &got) == MF_KV_OK);
      assert(got == lens[i] && memcmp(bufs[i], dst, lens[i]) == 0);
    }

    /* Fallback 2: duplicate key + unaligned length in a batch. */
    mf_kv_key_v1 k_unaligned =
        mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 21902ULL, "unal", 4, 0U, 0U, 0U);
    const uint32_t ulen = 65536U + 777U;
    fill_gen_pattern(bufs[1], ulen, 0x99U);
    mf_kv_put_item_v1 edge_items[2];
    edge_items[0].key = &k_unaligned;
    edge_items[0].aligned_data = bufs[1];
    edge_items[0].len = ulen;
    edge_items[1].key = &k_unaligned;
    edge_items[1].aligned_data = bufs[0];
    edge_items[1].len = 65536U;
    fill_gen_pattern(bufs[0], 65536U, 0xA5U);
    assert(mf_kvstore_put_aligned_batch(store, edge_items, 2U) == MF_KV_OK);
    uint32_t got_u = 0U;
    assert(mf_kvstore_get_aligned(store, &k_unaligned, dst, 4U * 1024U * 1024U, &got_u) ==
           MF_KV_OK);
    assert(got_u == 65536U && memcmp(bufs[0], dst, 65536U) == 0);

    /* Phase 2: Concurrent readers vs 4-item batch writer + erasers on fresh batches. */
    const uint32_t kBatchKeys = 16U;
    const uint32_t kItemSz = 512U * 1024U;
    mf_kv_key_v1 ckeys[16];
    for (uint32_t i = 0U; i < kBatchKeys; ++i) {
      ckeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 21903ULL, &i, sizeof(i), 0U, i, 0U);
    }
    _Atomic int stop_flag = 0;
    _Atomic int failed = 0;
    pthread_t rth[4];
    b219_batch_reader_ctx_t rctx[4];
    for (uint32_t t = 0U; t < 4U; ++t) {
      memset(&rctx[t], 0, sizeof(rctx[t]));
      rctx[t].store = store;
      rctx[t].keys = ckeys;
      rctx[t].num_keys = kBatchKeys;
      rctx[t].item_len = kItemSz;
      rctx[t].stop_flag = &stop_flag;
      rctx[t].failed = &failed;
      assert(pthread_create(&rth[t], NULL, b219_batch_reader_fn, &rctx[t]) == 0);
    }
    for (uint32_t round = 0U; round < 12U && !atomic_load(&failed); ++round) {
      for (uint32_t base = 0U; base < kBatchKeys; base += 4U) {
        mf_kv_put_item_v1 bi[4];
        for (uint32_t k = 0U; k < 4U; ++k) {
          fill_gen_pattern(bufs[k], kItemSz, (uint8_t)(1U + ((round * 17U + base + k) % 240U)));
          bi[k].key = &ckeys[base + k];
          bi[k].aligned_data = bufs[k];
          bi[k].len = kItemSz;
        }
        assert(mf_kvstore_put_aligned_batch(store, bi, 4U) == MF_KV_OK);
      }
      for (uint32_t i = 0U; i < kBatchKeys; ++i) {
        assert(mf_kvstore_erase(store, &ckeys[i]) == MF_KV_OK);
      }
    }
    atomic_store_explicit(&stop_flag, 1, memory_order_release);
    uint64_t total_reads = 0ULL;
    for (uint32_t t = 0U; t < 4U; ++t) {
      pthread_join(rth[t], NULL);
      total_reads += rctx[t].ok_reads;
    }
    assert(atomic_load(&failed) == 0);
    assert(total_reads > 0ULL);

    free(dst);
    for (uint32_t i = 0U; i < 4U; ++i) free(bufs[i]);
    mf_kvstore_close(store);
    cleanup_dir(dir);
  }

  /* Phase 3: Persistent (non-ephemeral) store transparently delegates to per-item CRC puts. */
  {
    char pdir[256];
    assert(make_temp_dir(pdir, sizeof(pdir), "b219per") != NULL);
    mf_nvme_optimal_config_v1 pcfg =
        make_test_cfg(MF_NVME_HEALTH_HEALTHY, MF_NVME_TIER_FULL_TIERED);
    pcfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
    pcfg.daily_write_budget_bytes = 512ULL * 1024ULL * 1024ULL;
    mf_kvstore_opts_t popts;
    mf_kvstore_opts_init_default(&popts, pdir);
    popts.explicit_config = &pcfg;
    popts.override_disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;
    popts.segment_cap_bytes = 64ULL * 1024ULL * 1024ULL;
    popts.override_daily_write_budget_bytes = 512ULL * 1024ULL * 1024ULL;
    popts.ephemeral_no_crc = 0U;

    mf_kvstore_t* pstore = NULL;
    assert(mf_kvstore_open(&popts, &pstore) == MF_KV_OK);
    mf_kv_key_v1 pkeys[2];
    void* pbuf[2] = {NULL, NULL};
    mf_kv_put_item_v1 pitems[2];
    for (uint32_t i = 0U; i < 2U; ++i) {
      pkeys[i] = mf_kvstore_make_key(MF_KV_NS_MOE_EXPERT, 21904ULL, &i, sizeof(i), 0U, i, 0U);
      assert(posix_memalign(&pbuf[i], 4096U, 262144U) == 0 && pbuf[i] != NULL);
      fill_gen_pattern((uint8_t*)pbuf[i], 262144U, (uint8_t)(0x40U + i));
      pitems[i].key = &pkeys[i];
      pitems[i].aligned_data = pbuf[i];
      pitems[i].len = 262144U;
    }
    assert(mf_kvstore_put_aligned_batch(pstore, pitems, 2U) == MF_KV_OK);
    void* pdst = NULL;
    assert(posix_memalign(&pdst, 4096U, 262144U) == 0 && pdst != NULL);
    for (uint32_t i = 0U; i < 2U; ++i) {
      uint32_t got = 0U;
      assert(mf_kvstore_get_aligned(pstore, &pkeys[i], pdst, 262144U, &got) == MF_KV_OK);
      assert(got == 262144U && memcmp(pbuf[i], pdst, 262144U) == 0);
      free(pbuf[i]);
    }
    free(pdst);
    mf_kvstore_close(pstore);
    cleanup_dir(pdir);
  }
}

int main(void) {
  test_roundtrip_and_restart_persistence();
  test_quota_lru_and_tbw_budget_trip();
  test_disabled_and_readonly_modes();
  test_auto_selfcheck_open();
  test_memfd_zero_copy_roundtrip();
  test_multiwave_overlapped_crc32c_roundtrip();
  test_aligned_zero_bounce_roundtrip();
  test_aligned_corrupt_crc_detection();
  test_aligned_inplace_overwrite_reuse();
  test_aligned_16mib_512k_stripes_and_tail();
  test_concurrent_full_duplex_dual_ring_and_same_key_stress();
  test_concurrent_dual_lane_2r_2w_16mib_stress();
  test_concurrent_4r_3w_and_large_cap();
  test_concurrent_4r_4w_and_4stripe_defer();
  test_hash_index_churn_and_scale();
  test_2mib_stripe_pipelined_write_and_recovery();
  test_64gib_reserve_cap_unlocks_128gib_quota();
  test_ephemeral_no_crc_mode_and_6r4w_stress();
  test_ephemeral_4mib_stripes_and_free_extent_reuse();
  test_ephemeral_asymmetric_stripes_6w6r_and_16k_free_extents();
  test_batch122_ephemeral_coalesce_rewind_split_overlap_bypass();
  test_batch123_ordered_reservation_and_empty_truncate();
  test_batch124_8r_lanes_multi_tail_rewind_and_live_tail_shrink();
  test_batch125_wave_read_erase_no_scan_and_ext_segregation();
  test_batch126_tail_rewind_gate_and_partial_exec_sync();
  test_batch127_2mib_ephemeral_read_stripe_and_persistent_compat();
  test_batch134_ephemeral_overwrite_reclaims_extents();
  test_batch135_ephemeral_shrink_grow_in_place_and_coalesce();
  test_batch205_seqlock_8r6w_concurrent_integrity();
  test_batch208_ephemeral_reuse_floor_and_trim_empty();
  test_batch218_ephemeral_ring_recycling_and_extent_stats();
  test_batch219_put_aligned_batch_and_concurrent_readers();
  printf("metaflux.transport.kvstore.unit: ALL PASSED\n");
  return 0;
}
