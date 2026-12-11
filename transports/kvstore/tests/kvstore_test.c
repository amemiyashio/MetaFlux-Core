#define _GNU_SOURCE

#include "metaflux/transports/kvstore.h"

#undef NDEBUG
#include <assert.h>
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

int main(void) {
  test_roundtrip_and_restart_persistence();
  test_quota_lru_and_tbw_budget_trip();
  test_disabled_and_readonly_modes();
  test_auto_selfcheck_open();
  test_memfd_zero_copy_roundtrip();
  test_multiwave_overlapped_crc32c_roundtrip();
  printf("metaflux.transport.kvstore.unit: ALL PASSED\n");
  return 0;
}
