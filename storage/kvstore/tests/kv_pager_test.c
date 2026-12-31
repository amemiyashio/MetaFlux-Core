#define _GNU_SOURCE

#include "metaflux/storage/kvstore/kv_pager.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static char* make_temp_dir(char* buf, size_t cap, const char* tag) {
  const char* base = getenv("TMPDIR");
  if (base == NULL || base[0] == '\0') base = "/tmp";
  snprintf(buf, cap, "%s/mf_kvpager_%s_XXXXXX", base, tag);
  return mkdtemp(buf);
}

static void cleanup_dir(const char* dir) {
  char path[512];
  snprintf(path, sizeof(path), "%s/vkv_cold.seg", dir);
  unlink(path);
  rmdir(dir);
}

static int mock_gpu_register(void* ctx, const void* host_ptr, size_t bytes,
                             uint64_t* out_va) {
  (void)ctx;
  assert(((uintptr_t)host_ptr & 4095U) == 0U);
  assert((bytes & 4095U) == 0U);
  *out_va = 0x700000000000ULL;
  return 0;
}

static uint64_t now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
}

static void fill_page_pattern(void* buf, uint32_t bytes, uint32_t layer,
                              uint32_t chunk) {
  uint32_t* words = (uint32_t*)buf;
  uint32_t n = bytes / 4U;
  uint32_t seed = (layer << 16) ^ (chunk * 2654435761U);
  for (uint32_t i = 0; i < n; ++i) {
    words[i] = seed ^ (i * 0x9E3779B9U);
  }
}

static void verify_page_pattern(const void* buf, uint32_t bytes, uint32_t layer,
                                uint32_t chunk) {
  const uint32_t* words = (const uint32_t*)buf;
  uint32_t n = bytes / 4U;
  uint32_t seed = (layer << 16) ^ (chunk * 2654435761U);
  for (uint32_t i = 0; i < n; ++i) {
    assert(words[i] == (seed ^ (i * 0x9E3779B9U)));
  }
}

static void test_virtual_kv_expansion_and_overlapped_topk_prefetch(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "exp");
  assert(dir != NULL);

  /* Simulate 16x virtual context expansion:
   *   - page_bytes = 64 KiB (matches WD_BLACK SN7100 optimal knee)
   *   - hot_pool = 16 slots (1 MiB)
   *   - virtual KV written = 256 pages across 8 layers x 32 chunks = 16 MiB! */
  mf_nvme_optimal_config_v1 cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size = (uint32_t)sizeof(cfg);
  cfg.schema_version = MF_KVTIER_SCHEMA_VERSION;
  cfg.health_state = MF_NVME_HEALTH_HEALTHY;
  cfg.effective_tier_mode = MF_NVME_TIER_FULL_TIERED;
  cfg.io_engine = MF_NVME_ENGINE_IO_URING;
  cfg.dma_mode = MF_NVME_DMA_IMPORTED_HOST;
  cfg.chunk_bytes = 65536U;
  cfg.read_qd = 32U;
  cfg.write_qd = 8U;
  cfg.use_o_direct = 1U;
  cfg.use_fixed_buffers = 1U;
  cfg.fixed_buffer_budget_bytes = 1024U * 1024U;
  cfg.min_sparse_ctx_tokens = 8192U;
  cfg.hot_pool_bytes = 1024ULL * 1024ULL;
  cfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;

  mf_kv_pager_opts_t opts;
  mf_kv_pager_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.gpu_register = mock_gpu_register;
  opts.override_hot_pool_bytes = 16ULL * 65536ULL; /* 16 hot slots = 1 MiB */
  opts.override_cold_cap_bytes = 32ULL * 1024ULL * 1024ULL;

  mf_kv_pager_t* pager = NULL;
  assert(mf_kv_pager_open(&opts, &pager) == MF_KV_OK);

  const uint64_t seq = 1001ULL;
  const uint32_t n_layers = 8U;
  const uint32_t n_chunks = 32U;

  /* 1. Prefill 256 virtual pages (16 MiB into 1 MiB hot pool -> 240 evictions
   * automatically spilled to NVMe cold tier). Pin chunk 0 of layer 0 as an
   * attention sink to prove pinned pages are NEVER evicted! */
  mf_vkv_page_id_t sink_id = {seq, 0U, 0U};
  for (uint32_t l = 0; l < n_layers; ++l) {
    for (uint32_t c = 0; c < n_chunks; ++c) {
      mf_vkv_page_id_t pid = {seq, l, c};
      mf_vkv_slot_view_t slot;
      assert(mf_kv_pager_acquire_write(pager, pid, &slot) == MF_KV_OK);
      assert(slot.byte_len == 65536U);
      assert(slot.gpu_va == 0x700000000000ULL + (uint64_t)slot.hot_slot_id * 65536ULL);
      fill_page_pattern(slot.host_ptr, slot.byte_len, l, c);
      /* Keep sink page pinned throughout; unpin all other pages. */
      if (!(l == 0U && c == 0U)) {
        assert(mf_kv_pager_unpin_batch(pager, &pid, 1U) == MF_KV_OK);
      }
    }
  }

  mf_kv_pager_stats_t st;
  mf_kv_pager_get_stats(pager, &st);
  assert(st.total_virtual_pages == n_layers * n_chunks);
  assert(st.resident_pages == 16U);
  assert(st.cold_pages == n_layers * n_chunks - 16U);
  assert(st.pinned_pages == 1U);
  assert(st.dirty_writebacks == 240U);
  assert(st.gpu_va_registered == 1U);

  /* 2. Overlapped layer-by-layer Top-K sparse decode simulation:
   *    For each layer L, fetch Top-6 cold chunks while overlapping L+1's
   *    async io_uring prefetch with L's compute verification! */
  const uint32_t topk = 6U;
  mf_vkv_page_id_t layer_topk[8][6];
  for (uint32_t l = 0; l < n_layers; ++l) {
    for (uint32_t k = 0; k < topk; ++k) {
      layer_topk[l][k].seq_id = seq;
      layer_topk[l][k].layer_id = l;
      layer_topk[l][k].chunk_idx = (k * 5U + l) % n_chunks;
    }
  }

  uint64_t t0 = now_us();
  mf_kv_prefetch_handle_t handles[2];
  mf_vkv_slot_view_t slots[6];
  assert(mf_kv_pager_begin_prefetch(pager, layer_topk[0], topk, 0ULL,
                                    &handles[0]) == MF_KV_OK);

  for (uint32_t l = 0; l < n_layers; ++l) {
    mf_kv_prefetch_handle_t* cur = &handles[l & 1U];
    mf_kv_prefetch_handle_t* next = &handles[(l + 1U) & 1U];
    assert(mf_kv_pager_finish_prefetch(pager, cur, slots) == MF_KV_OK);

    /* Launch layer L+1 async NVMe DMA BEFORE verifying/computing layer L! */
    if (l + 1U < n_layers) {
      assert(mf_kv_pager_begin_prefetch(pager, layer_topk[l + 1U], topk, 0ULL,
                                        next) == MF_KV_OK);
    }

    /* Verify 100% bit-exact KV data directly in the ImportedHost hot slots. */
    for (uint32_t k = 0; k < topk; ++k) {
      verify_page_pattern(slots[k].host_ptr, slots[k].byte_len,
                          layer_topk[l][k].layer_id,
                          layer_topk[l][k].chunk_idx);
    }
    assert(mf_kv_pager_unpin_batch(pager, layer_topk[l], topk) == MF_KV_OK);
  }
  uint64_t elapsed_us = now_us() - t0;

  /* Verify clean eviction skip worked (clean prefetched pages evicted without
   * writing back to NVMe!) and sink page stayed hot the entire time. */
  mf_kv_prefetch_handle_t h_sink;
  mf_vkv_slot_view_t sink_view;
  assert(mf_kv_pager_begin_prefetch(pager, &sink_id, 1U, 0ULL, &h_sink) ==
         MF_KV_OK);
  assert(mf_kv_pager_finish_prefetch(pager, &h_sink, &sink_view) == MF_KV_OK);
  assert(sink_view.was_hot_hit == 1U);
  verify_page_pattern(sink_view.host_ptr, sink_view.byte_len, 0U, 0U);
  assert(mf_kv_pager_unpin_batch(pager, &sink_id, 1U) == MF_KV_OK);
  assert(mf_kv_pager_unpin_batch(pager, &sink_id, 1U) == MF_KV_OK);

  mf_kv_pager_get_stats(pager, &st);
  assert(st.clean_evictions_skipped > 0U);
  assert(st.prefetch_dma_pages > 0U);
  printf("kv_pager: 16x virtual expansion (256x64KiB=16MiB in 1MiB hot pool), "
         "8-layer Top-6 overlapped prefetch=%llu us, dma_read=%llu KiB, "
         "clean_evict_skipped=%llu, io_uring=%u, o_direct=%u\n",
         (unsigned long long)elapsed_us,
         (unsigned long long)(st.bytes_dma_read / 1024ULL),
         (unsigned long long)st.clean_evictions_skipped, st.using_io_uring,
         st.using_o_direct);

  /* 3. Free entire sequence and verify zero leaked hot/cold slots. */
  uint32_t freed = mf_kv_pager_free_sequence(pager, seq);
  assert(freed == n_layers * n_chunks);
  mf_kv_pager_get_stats(pager, &st);
  assert(st.total_virtual_pages == 0U);
  assert(st.resident_pages == 0U);
  assert(st.cold_pages == 0U);

  /* 6. Ephemeral page discard: zero NVMe writeback & clean hot-slot reuse. */
  mf_kv_pager_stats_t st_pre_disc;
  mf_kv_pager_get_stats(pager, &st_pre_disc);
  mf_vkv_page_id_t eph = {999ULL, 0U, 777U};
  mf_vkv_slot_view_t eph_slot;
  assert(mf_kv_pager_acquire_write(pager, eph, &eph_slot) == MF_KV_OK);
  memset(eph_slot.host_ptr, 0xAB, 65536U);
  assert(mf_kv_pager_discard_page(pager, eph) == MF_KV_ERR_INVALID_ARG); /* still pinned */
  assert(mf_kv_pager_unpin_batch(pager, &eph, 1U) == MF_KV_OK);
  assert(mf_kv_pager_discard_page(pager, eph) == MF_KV_OK);
  mf_kv_pager_stats_t st_post_disc;
  mf_kv_pager_get_stats(pager, &st_post_disc);
  assert(st_post_disc.dirty_writebacks == st_pre_disc.dirty_writebacks);
  assert(st_post_disc.total_virtual_pages == st_pre_disc.total_virtual_pages);

  /* 7. Bulk async wQD>=16 cold-batch write (incl. multi-batch hash-collision stress) + read-back. */
  const uint32_t bulk_n = 16U;
  const uint32_t bulk_waves = 8U; /* 128 pages across 8 waves on small hash table forces collisions */
  void* bulk_slab = NULL;
  assert(posix_memalign(&bulk_slab, 4096U, (size_t)bulk_n * 65536U) == 0 && bulk_slab != NULL);
  mf_vkv_page_id_t bulk_pids[16];
  void* bulk_ptrs[16];
  for (uint32_t w = 0U; w < bulk_waves; ++w) {
    for (uint32_t i = 0U; i < bulk_n; ++i) {
      uint32_t chunk = w * bulk_n + i;
      bulk_pids[i].seq_id = 777ULL;
      bulk_pids[i].layer_id = 1U;
      bulk_pids[i].chunk_idx = chunk;
      bulk_ptrs[i] = (uint8_t*)bulk_slab + (size_t)i * 65536U;
      fill_page_pattern(bulk_ptrs[i], 65536U, 1U, chunk);
    }
    assert(mf_kv_pager_store_cold_batch(pager, bulk_pids, bulk_ptrs, bulk_n) == MF_KV_OK);
  }
  /* Verify EVERY single one of the 128 bulk-written pages exists and matches its exact pattern. */
  for (uint32_t c = 0U; c < bulk_n * bulk_waves; c += 4U) {
    mf_kv_prefetch_handle_t bulk_ph;
    mf_vkv_slot_view_t bulk_slots[4];
    mf_vkv_page_id_t bulk_check[4];
    for (uint32_t j = 0U; j < 4U; ++j) {
      bulk_check[j].seq_id = 777ULL;
      bulk_check[j].layer_id = 1U;
      bulk_check[j].chunk_idx = c + j;
    }
    assert(mf_kv_pager_begin_prefetch(pager, bulk_check, 4U, 0ULL, &bulk_ph) == MF_KV_OK);
    assert(mf_kv_pager_finish_prefetch(pager, &bulk_ph, bulk_slots) == MF_KV_OK);
    for (uint32_t j = 0U; j < 4U; ++j) {
      verify_page_pattern(bulk_slots[j].host_ptr, 65536U, 1U, c + j);
    }
    assert(mf_kv_pager_unpin_batch(pager, bulk_check, 4U) == MF_KV_OK);
  }
  assert(mf_kv_pager_free_sequence(pager, 777ULL) == bulk_n * bulk_waves);
  free(bulk_slab);

  /* Double-buffered async begin/finish store_cold_batch (2 x 32 = 64 pages
   * ping-pong overlapping CPU fill with wQD=32 NVMe io_uring writes). */
  const uint32_t ab_n = 32U;
  void* ab_slab[2] = {NULL, NULL};
  assert(posix_memalign(&ab_slab[0], 4096U, (size_t)ab_n * 65536U) == 0);
  assert(posix_memalign(&ab_slab[1], 4096U, (size_t)ab_n * 65536U) == 0);
  mf_kv_prefetch_handle_t sh;
  int sh_active = 0;
  for (uint32_t w = 0U; w < 2U; ++w) {
    mf_vkv_page_id_t pids[32];
    void* ptrs[32];
    for (uint32_t i = 0U; i < ab_n; ++i) {
      pids[i].seq_id = 888ULL;
      pids[i].layer_id = 2U;
      pids[i].chunk_idx = w * ab_n + i;
      ptrs[i] = (uint8_t*)ab_slab[w] + (size_t)i * 65536U;
      fill_page_pattern(ptrs[i], 65536U, 2U, w * ab_n + i);
    }
    if (sh_active) {
      assert(mf_kv_pager_finish_store_cold_batch(pager, &sh) == MF_KV_OK);
      sh_active = 0;
    }
    assert(mf_kv_pager_begin_store_cold_batch(pager, pids, ptrs, ab_n, &sh) == MF_KV_OK);
    sh_active = 1;
  }
  if (sh_active) {
    assert(mf_kv_pager_finish_store_cold_batch(pager, &sh) == MF_KV_OK);
  }
  for (uint32_t c = 0U; c < ab_n * 2U; c += 8U) {
    mf_kv_prefetch_handle_t rph;
    mf_vkv_slot_view_t rslots[8];
    mf_vkv_page_id_t rcheck[8];
    for (uint32_t j = 0U; j < 8U; ++j) {
      rcheck[j].seq_id = 888ULL;
      rcheck[j].layer_id = 2U;
      rcheck[j].chunk_idx = c + j;
    }
    assert(mf_kv_pager_begin_prefetch(pager, rcheck, 8U, 0ULL, &rph) == MF_KV_OK);
    assert(mf_kv_pager_finish_prefetch(pager, &rph, rslots) == MF_KV_OK);
    for (uint32_t j = 0U; j < 8U; ++j) {
      verify_page_pattern(rslots[j].host_ptr, 65536U, 2U, c + j);
    }
    assert(mf_kv_pager_unpin_batch(pager, rcheck, 8U) == MF_KV_OK);
  }
  assert(mf_kv_pager_free_sequence(pager, 888ULL) == ab_n * 2U);
  free(ab_slab[0]);
  free(ab_slab[1]);

  mf_kv_pager_close(pager);
  cleanup_dir(dir);
}

static void test_dram_l2_cache_hits_and_invalidation(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "l2");
  assert(dir != NULL);

  mf_nvme_optimal_config_v1 cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.struct_size = (uint32_t)sizeof(cfg);
  cfg.schema_version = MF_KVTIER_SCHEMA_VERSION;
  cfg.health_state = MF_NVME_HEALTH_HEALTHY;
  cfg.effective_tier_mode = MF_NVME_TIER_FULL_TIERED;
  cfg.io_engine = MF_NVME_ENGINE_IO_URING;
  cfg.dma_mode = MF_NVME_DMA_IMPORTED_HOST;
  cfg.chunk_bytes = 65536U;
  cfg.read_qd = 32U;
  cfg.write_qd = 8U;
  cfg.use_o_direct = 1U;
  cfg.min_sparse_ctx_tokens = 8192U;
  cfg.hot_pool_bytes = 1024ULL * 1024ULL;
  cfg.disk_quota_bytes = 64ULL * 1024ULL * 1024ULL;

  mf_kv_pager_opts_t opts;
  mf_kv_pager_opts_init_default(&opts, dir);
  opts.explicit_config = &cfg;
  opts.gpu_register = mock_gpu_register;
  opts.override_hot_pool_bytes = 8ULL * 65536ULL; /* 8 hot slots */
  opts.override_cold_cap_bytes = 32ULL * 1024ULL * 1024ULL;
  opts.l2_cache_bytes = 32ULL * 65536ULL; /* 32-page DRAM L2 */

  mf_kv_pager_t* pager = NULL;
  assert(mf_kv_pager_open(&opts, &pager) == MF_KV_OK);

  const uint64_t seq = 4242ULL;
  for (uint32_t c = 0U; c < 64U; ++c) {
    mf_vkv_page_id_t pid = {seq, 0U, c};
    mf_vkv_slot_view_t slot;
    assert(mf_kv_pager_acquire_write(pager, pid, &slot) == MF_KV_OK);
    fill_page_pattern(slot.host_ptr, slot.byte_len, 0U, c);
    assert(mf_kv_pager_unpin_batch(pager, &pid, 1U) == MF_KV_OK);
  }

  /* Pass 1: pages 0..23, 4 at a time. Hot slab (8 slots) cycles so repeats come back cold. */
  for (uint32_t pass = 0U; pass < 3U; ++pass) {
    mf_kv_pager_stats_t before;
    mf_kv_pager_get_stats(pager, &before);
    for (uint32_t base = 0U; base < 24U; base += 4U) {
      mf_vkv_page_id_t ids[4];
      mf_vkv_slot_view_t slots[4];
      for (uint32_t i = 0U; i < 4U; ++i) ids[i] = (mf_vkv_page_id_t){seq, 0U, base + i};
      mf_kv_prefetch_handle_t h;
      assert(mf_kv_pager_begin_prefetch(pager, ids, 4U, 0ULL, &h) == MF_KV_OK);
      assert(mf_kv_pager_finish_prefetch(pager, &h, slots) == MF_KV_OK);
      for (uint32_t i = 0U; i < 4U; ++i) {
        verify_page_pattern(slots[i].host_ptr, slots[i].byte_len, 0U, base + i);
      }
      assert(mf_kv_pager_unpin_batch(pager, ids, 4U) == MF_KV_OK);
    }
    mf_kv_pager_stats_t after;
    mf_kv_pager_get_stats(pager, &after);
    if (pass == 0U) {
      assert(after.l2_hits == before.l2_hits);
      assert(after.bytes_dma_read > before.bytes_dma_read);
    } else {
      /* Working set (24 pages) fits the 32-page L2: zero NVMe reads, all L2 hits. */
      assert(after.bytes_dma_read == before.bytes_dma_read);
      assert(after.l2_hits >= before.l2_hits + 16ULL);
    }
    assert(after.l2_cache_bytes == 32ULL * 65536ULL);
  }

  /* L2 miss filter: cached pages (0..3) are skipped, uncached cold pages (50..53) kept. */
  {
    mf_vkv_page_id_t cands[8];
    mf_vkv_page_id_t misses[8];
    for (uint32_t i = 0U; i < 4U; ++i) cands[i] = (mf_vkv_page_id_t){seq, 0U, i};
    for (uint32_t i = 0U; i < 4U; ++i) cands[4U + i] = (mf_vkv_page_id_t){seq, 0U, 50U + i};
    const uint32_t mn = mf_kv_pager_filter_l2_misses(pager, cands, 8U, misses);
    assert(mn == 4U);
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert(misses[i].chunk_idx == 50U + i);
    }
  }

  /* Invalidation: rewrite page 5 with new content; after eviction writeback the L2 copy
   * must not serve stale bytes. */
  {
    mf_vkv_page_id_t pid = {seq, 0U, 5U};
    mf_vkv_slot_view_t slot;
    assert(mf_kv_pager_acquire_write(pager, pid, &slot) == MF_KV_OK);
    fill_page_pattern(slot.host_ptr, slot.byte_len, 99U, 5U);
    assert(mf_kv_pager_unpin_batch(pager, &pid, 1U) == MF_KV_OK);
    for (uint32_t c = 32U; c < 48U; ++c) { /* push page 5 out of the 8-slot slab */
      mf_vkv_page_id_t o = {seq, 0U, c};
      mf_vkv_slot_view_t os;
      mf_kv_prefetch_handle_t h;
      assert(mf_kv_pager_begin_prefetch(pager, &o, 1U, 0ULL, &h) == MF_KV_OK);
      assert(mf_kv_pager_finish_prefetch(pager, &h, &os) == MF_KV_OK);
      assert(mf_kv_pager_unpin_batch(pager, &o, 1U) == MF_KV_OK);
    }
    mf_kv_prefetch_handle_t h;
    mf_vkv_slot_view_t rs;
    assert(mf_kv_pager_begin_prefetch(pager, &pid, 1U, 0ULL, &h) == MF_KV_OK);
    assert(mf_kv_pager_finish_prefetch(pager, &h, &rs) == MF_KV_OK);
    verify_page_pattern(rs.host_ptr, rs.byte_len, 99U, 5U);
    assert(mf_kv_pager_unpin_batch(pager, &pid, 1U) == MF_KV_OK);
  }

  /* Zero-tombstone ephemeral hot slot: acquires a pinned GPU-VA hot slot without
   * inserting into pager->pages[], resists eviction while pinned, and releases cleanly. */
  {
    mf_kv_pager_stats_t st0;
    mf_kv_pager_get_stats(pager, &st0);
    assert(st0.pinned_pages == 0U);

    mf_vkv_slot_view_t eph;
    assert(mf_kv_pager_acquire_ephemeral_slot(pager, &eph) == MF_KV_OK);
    assert(eph.host_ptr != NULL && eph.gpu_va != 0ULL && eph.hot_slot_id < 8U);
    fill_page_pattern(eph.host_ptr, eph.byte_len, 77U, 123U);

    mf_kv_pager_stats_t st1;
    mf_kv_pager_get_stats(pager, &st1);
    assert(st1.pinned_pages == 1U);
    assert(st1.total_virtual_pages == st0.total_virtual_pages);

    /* Prefetching 4 pages must never evict or corrupt the pinned ephemeral slot. */
    mf_vkv_page_id_t ids[4];
    mf_vkv_slot_view_t slots[4];
    for (uint32_t i = 0U; i < 4U; ++i) ids[i] = (mf_vkv_page_id_t){seq, 0U, i};
    mf_kv_prefetch_handle_t h;
    assert(mf_kv_pager_begin_prefetch(pager, ids, 4U, 0ULL, &h) == MF_KV_OK);
    assert(mf_kv_pager_finish_prefetch(pager, &h, slots) == MF_KV_OK);
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert(slots[i].hot_slot_id != eph.hot_slot_id);
    }
    verify_page_pattern(eph.host_ptr, eph.byte_len, 77U, 123U);
    assert(mf_kv_pager_release_handle_ephemeral(pager, &h, eph.hot_slot_id) == MF_KV_OK);

    mf_kv_pager_stats_t st2;
    mf_kv_pager_get_stats(pager, &st2);
    assert(st2.pinned_pages == 0U);
    assert(st2.total_virtual_pages == st0.total_virtual_pages);

    /* Repeated acquire/release cycles must reuse the freed slot with 0 evictions/writebacks. */
    for (uint32_t iter = 0U; iter < 64U; ++iter) {
      mf_vkv_slot_view_t es;
      mf_kv_prefetch_handle_t eh;
      eh.req_count = 0U;
      assert(mf_kv_pager_acquire_ephemeral_slot(pager, &es) == MF_KV_OK);
      assert(es.hot_slot_id == eph.hot_slot_id);
      assert(mf_kv_pager_release_handle_ephemeral(pager, &eh, es.hot_slot_id) == MF_KV_OK);
    }
    mf_kv_pager_stats_t st3;
    mf_kv_pager_get_stats(pager, &st3);
    assert(st3.pinned_pages == 0U);
    assert(st3.evictions == st2.evictions);
    assert(st3.dirty_writebacks == st2.dirty_writebacks);
  }

  /* Verify mf_kv_pager_select_spec_runners promotes all L2-warm/resident candidates
   * while strictly bounding cold NVMe-only promotions to cold_budget. */
  {
    /* Pages 0..3 are resident/L2-warm from the prefetch above; pages 40..47 are cold-only
     * (evicted when pages 0..63 overflowed the 32-slot L2). Force pages 40..47 cold-only
     * by checking via filter_l2_misses first, then test mixed candidate ordering. */
    mf_vkv_page_id_t probe[24];
    for (uint32_t i = 0U; i < 24U; ++i) probe[i] = (mf_vkv_page_id_t){seq, 0U, 32U + i};
    mf_vkv_page_id_t cold_only[24];
    const uint32_t n_cold = mf_kv_pager_filter_l2_misses(pager, probe, 24U, cold_only);
    assert(n_cold >= 4U);

    mf_vkv_page_id_t mixed[8];
    mixed[0] = cold_only[0];                      /* cold #1 -> keep (budget 2) */
    mixed[1] = (mf_vkv_page_id_t){seq, 0U, 0U};   /* warm/res -> keep (0 budget) */
    mixed[2] = cold_only[1];                      /* cold #2 -> keep (budget 2) */
    mixed[3] = cold_only[2];                      /* cold #3 -> skip (budget full) */
    mixed[4] = (mf_vkv_page_id_t){seq, 0U, 1U};   /* warm/res -> keep (0 budget) */
    mixed[5] = cold_only[3];                      /* cold #4 -> skip (budget full) */
    mixed[6] = (mf_vkv_page_id_t){seq, 0U, 2U};   /* warm/res -> keep (0 budget) */
    mixed[7] = (mf_vkv_page_id_t){seq, 0U, 3U};   /* warm/res -> keep (0 budget) */

    mf_vkv_page_id_t out[8];
    const uint32_t got = mf_kv_pager_select_spec_runners(pager, mixed, 8U, 8U, 2U, out);
    assert(got == 6U);
    assert(out[0].chunk_idx == cold_only[0].chunk_idx);
    assert(out[1].chunk_idx == 0U);
    assert(out[2].chunk_idx == cold_only[1].chunk_idx);
    assert(out[3].chunk_idx == 1U);
    assert(out[4].chunk_idx == 2U);
    assert(out[5].chunk_idx == 3U);

    /* max_out cap is also enforced cleanly. */
    const uint32_t got_cap = mf_kv_pager_select_spec_runners(pager, mixed, 8U, 3U, 2U, out);
    assert(got_cap == 3U);
  }

  /* Verify mf_kv_pager_seed_l2_batch pre-warms cold-stored pages into L2 with
   * zero NVMe read-back DMA on first prefetch and bit-exact data integrity. */
  {
    const uint64_t sseq = 7777ULL;
    uint8_t* stage = NULL;
    assert(posix_memalign((void**)&stage, 4096U, 8U * 65536U) == 0 && stage != NULL);
    mf_vkv_page_id_t bpids[8];
    void* bptrs[8];
    for (uint32_t i = 0U; i < 8U; ++i) {
      bpids[i] = (mf_vkv_page_id_t){sseq, 1U, i};
      bptrs[i] = stage + (size_t)i * 65536U;
      fill_page_pattern(bptrs[i], 65536U, 1U, i);
    }
    assert(mf_kv_pager_store_cold_batch(pager, bpids, bptrs, 8U) == MF_KV_OK);

    mf_vkv_page_id_t seed_ids[4] = {bpids[0], bpids[1], bpids[6], bpids[7]};
    void* seed_ptrs[4] = {bptrs[0], bptrs[1], bptrs[6], bptrs[7]};
    assert(mf_kv_pager_seed_l2_batch(pager, seed_ids, seed_ptrs, 4U) == 4U);
    assert(mf_kv_pager_seed_l2_batch(pager, seed_ids, seed_ptrs, 4U) == 0U);

    mf_kv_pager_stats_t b0;
    mf_kv_pager_get_stats(pager, &b0);
    mf_kv_prefetch_handle_t sh;
    mf_vkv_slot_view_t sslots[4];
    assert(mf_kv_pager_begin_prefetch(pager, seed_ids, 4U, 0ULL, &sh) == MF_KV_OK);
    assert(mf_kv_pager_finish_prefetch(pager, &sh, sslots) == MF_KV_OK);
    for (uint32_t i = 0U; i < 4U; ++i) {
      verify_page_pattern(sslots[i].host_ptr, sslots[i].byte_len, 1U, seed_ids[i].chunk_idx);
    }
    assert(mf_kv_pager_unpin_batch(pager, seed_ids, 4U) == MF_KV_OK);
    mf_kv_pager_stats_t b1;
    mf_kv_pager_get_stats(pager, &b1);
    assert(b1.bytes_dma_read == b0.bytes_dma_read);
    assert(b1.l2_hits == b0.l2_hits + 4ULL);

    /* Unseeded page still faults cleanly from NVMe cold storage. */
    mf_kv_prefetch_handle_t ch;
    mf_vkv_slot_view_t cslot;
    assert(mf_kv_pager_begin_prefetch(pager, &bpids[2], 1U, 0ULL, &ch) == MF_KV_OK);
    assert(mf_kv_pager_finish_prefetch(pager, &ch, &cslot) == MF_KV_OK);
    verify_page_pattern(cslot.host_ptr, cslot.byte_len, 1U, 2U);
    assert(mf_kv_pager_unpin_batch(pager, &bpids[2], 1U) == MF_KV_OK);
    mf_kv_pager_stats_t b2;
    mf_kv_pager_get_stats(pager, &b2);
    assert(b2.bytes_dma_read == b1.bytes_dma_read + 65536ULL);

    assert(mf_kv_pager_free_sequence(pager, sseq) == 8U);

    /* Verify in-flight overlapped L2 seeding: seed_l2_batch succeeds while
     * begin_store_cold_batch is still in flight (MF_VKV_PREFETCHING), hiding final-wave
     * L2 copies behind NVMe O_DIRECT writes with zero NVMe read-back DMA afterwards. */
    const uint64_t oseq = 8888ULL;
    for (uint32_t i = 0U; i < 8U; ++i) {
      bpids[i] = (mf_vkv_page_id_t){oseq, 2U, i};
      fill_page_pattern(bptrs[i], 65536U, 2U, i);
    }
    mf_kv_prefetch_handle_t wh;
    assert(mf_kv_pager_begin_store_cold_batch(pager, bpids, bptrs, 8U, &wh) == MF_KV_OK);
    mf_vkv_page_id_t oseed_ids[4] = {bpids[0], bpids[3], bpids[5], bpids[7]};
    void* oseed_ptrs[4] = {bptrs[0], bptrs[3], bptrs[5], bptrs[7]};
    assert(mf_kv_pager_seed_l2_batch(pager, oseed_ids, oseed_ptrs, 4U) == 4U);
    assert(mf_kv_pager_finish_store_cold_batch(pager, &wh) == MF_KV_OK);

    mf_kv_pager_stats_t o0;
    mf_kv_pager_get_stats(pager, &o0);
    mf_kv_prefetch_handle_t oh;
    mf_vkv_slot_view_t oslots[4];
    assert(mf_kv_pager_begin_prefetch(pager, oseed_ids, 4U, 0ULL, &oh) == MF_KV_OK);
    assert(mf_kv_pager_finish_prefetch(pager, &oh, oslots) == MF_KV_OK);
    for (uint32_t i = 0U; i < 4U; ++i) {
      verify_page_pattern(oslots[i].host_ptr, oslots[i].byte_len, 2U, oseed_ids[i].chunk_idx);
    }
    assert(mf_kv_pager_unpin_batch(pager, oseed_ids, 4U) == MF_KV_OK);
    mf_kv_pager_stats_t o1;
    mf_kv_pager_get_stats(pager, &o1);
    assert(o1.bytes_dma_read == o0.bytes_dma_read);
    assert(o1.l2_hits == o0.l2_hits + 4ULL);
    assert(mf_kv_pager_free_sequence(pager, oseq) == 8U);

    free(stage);
  }

  assert(mf_kv_pager_free_sequence(pager, seq) == 64U);
  mf_kv_pager_close(pager);
  cleanup_dir(dir);
  printf("kv_pager DRAM L2 cache: hits + invalidation PASS\n");
}

static int mock_gpu_register_seq(void* ctx, const void* host_ptr, size_t byte_len,
                                 uint64_t* out_gpu_va) {
  assert(((uintptr_t)host_ptr & 4095U) == 0U);
  assert((byte_len & 4095U) == 0U);
  uint64_t* next_va = (uint64_t*)ctx;
  *out_gpu_va = *next_va;
  *next_va += 0x10000000ULL;
  return 0;
}

static void test_gpu_direct_zero_copy_l2(void) {
  char dir[256];
  assert(make_temp_dir(dir, sizeof(dir), "l2zc") != NULL);

  uint64_t mock_va_cursor = 0x20000000ULL;
  mf_kv_pager_opts_t opts;
  mf_kv_pager_opts_init_default(&opts, dir);
  opts.override_page_bytes = 65536U;
  opts.override_hot_pool_bytes = 4U * 65536U; /* tiny 4-slot L1 slab */
  opts.override_cold_cap_bytes = 16ULL * 1024ULL * 1024ULL;
  opts.max_virtual_pages = 256U;
  opts.l2_cache_bytes = 8ULL * 65536ULL; /* 8-slot GPU-Direct L2 */
  opts.l2_gpu_direct = 1U;
  opts.gpu_register = mock_gpu_register_seq;
  opts.gpu_register_ctx = &mock_va_cursor;

  mf_kv_pager_t* pager = NULL;
  assert(mf_kv_pager_open(&opts, &pager) == MF_KV_OK && pager != NULL);

  mf_kv_pager_stats_t st0;
  mf_kv_pager_get_stats(pager, &st0);
  assert(st0.gpu_va_registered == 1U);
  assert(st0.l2_gpu_va_registered == 1U);
  assert(st0.base_gpu_va == 0x20000000ULL);
  assert(st0.l2_gpu_va == 0x30000000ULL);

  const uint64_t seq = 9090ULL;
  uint8_t* stage = NULL;
  assert(posix_memalign((void**)&stage, 4096U, 16U * 65536U) == 0 && stage != NULL);
  mf_vkv_page_id_t pids[16];
  void* ptrs[16];
  for (uint32_t i = 0U; i < 16U; ++i) {
    pids[i] = (mf_vkv_page_id_t){seq, 0U, i};
    ptrs[i] = stage + (size_t)i * 65536U;
    fill_page_pattern(ptrs[i], 65536U, 0U, i);
  }
  assert(mf_kv_pager_store_cold_batch(pager, pids, ptrs, 16U) == MF_KV_OK);

  /* Cold miss DMAs directly from NVMe into l2_base with 0 L1 evictions and 0 Slab->L2 copy. */
  mf_kv_prefetch_handle_t h1;
  mf_vkv_slot_view_t slots1[4];
  assert(mf_kv_pager_begin_prefetch(pager, &pids[0], 4U, 0ULL, &h1) == MF_KV_OK);
  assert(mf_kv_pager_finish_prefetch(pager, &h1, slots1) == MF_KV_OK);
  for (uint32_t i = 0U; i < 4U; ++i) {
    assert((slots1[i].hot_slot_id & MF_VKV_SLOT_L2_BIT) != 0U);
    const uint32_t l2s = slots1[i].hot_slot_id & ~MF_VKV_SLOT_L2_BIT;
    assert(slots1[i].gpu_va == st0.l2_gpu_va + (uint64_t)l2s * 65536ULL);
    verify_page_pattern(slots1[i].host_ptr, slots1[i].byte_len, 0U, i);
  }
  mf_kv_pager_stats_t st1;
  mf_kv_pager_get_stats(pager, &st1);
  assert(st1.resident_pages == 0U);
  assert(st1.evictions == 0ULL);
  assert(st1.bytes_dma_read == 4ULL * 65536ULL);
  assert(st1.pinned_pages == 4U);
  assert(mf_kv_pager_release_handle_ephemeral(pager, &h1, UINT32_MAX) == MF_KV_OK);

  /* Second prefetch hits GPU-Direct L2 with 0 B CPU memcpy and 0 NVMe DMA! */
  mf_kv_prefetch_handle_t h2;
  mf_vkv_slot_view_t slots2[4];
  assert(mf_kv_pager_begin_prefetch(pager, &pids[0], 4U, 0ULL, &h2) == MF_KV_OK);
  assert(mf_kv_pager_finish_prefetch(pager, &h2, slots2) == MF_KV_OK);
  for (uint32_t i = 0U; i < 4U; ++i) {
    assert(slots2[i].was_hot_hit == 1U);
    assert(slots2[i].hot_slot_id == slots1[i].hot_slot_id);
    assert(slots2[i].gpu_va == slots1[i].gpu_va);
    verify_page_pattern(slots2[i].host_ptr, slots2[i].byte_len, 0U, i);
  }
  assert(mf_kv_pager_unpin_batch(pager, &pids[0], 4U) == MF_KV_OK);
  mf_kv_pager_stats_t st2;
  mf_kv_pager_get_stats(pager, &st2);
  assert(st2.l2_zero_copy_hits == 4ULL);
  assert(st2.bytes_dma_read == st1.bytes_dma_read);
  assert(st2.pinned_pages == 0U);

  /* Overflow the 8-slot L2 across all 16 cold pages (CLOCK recycles cleanly with 0 pin leaks). */
  for (uint32_t b = 0U; b < 16U; b += 4U) {
    mf_kv_prefetch_handle_t hb;
    mf_vkv_slot_view_t sb[4];
    assert(mf_kv_pager_begin_prefetch(pager, &pids[b], 4U, 0ULL, &hb) == MF_KV_OK);
    assert(mf_kv_pager_finish_prefetch(pager, &hb, sb) == MF_KV_OK);
    for (uint32_t i = 0U; i < 4U; ++i) {
      assert((sb[i].hot_slot_id & MF_VKV_SLOT_L2_BIT) != 0U);
      verify_page_pattern(sb[i].host_ptr, sb[i].byte_len, 0U, b + i);
    }
    assert(mf_kv_pager_release_handle_ephemeral(pager, &hb, UINT32_MAX) == MF_KV_OK);
  }
  mf_kv_pager_stats_t st3;
  mf_kv_pager_get_stats(pager, &st3);
  assert(st3.pinned_pages == 0U);

  /* Acquire write on an L2-warm page promotes into L1 hot slot and invalidates stale L2 copy. */
  mf_vkv_slot_view_t wslot;
  assert(mf_kv_pager_acquire_write(pager, pids[15], &wslot) == MF_KV_OK);
  assert((wslot.hot_slot_id & MF_VKV_SLOT_L2_BIT) == 0U);
  verify_page_pattern(wslot.host_ptr, wslot.byte_len, 0U, 15U);
  fill_page_pattern(wslot.host_ptr, wslot.byte_len, 9U, 15U);
  assert(mf_kv_pager_unpin_batch(pager, &pids[15], 1U) == MF_KV_OK);
  assert(mf_kv_pager_evict_page(pager, pids[15]) == MF_KV_OK);

  mf_kv_prefetch_handle_t h4;
  mf_vkv_slot_view_t s4;
  assert(mf_kv_pager_begin_prefetch(pager, &pids[15], 1U, 0ULL, &h4) == MF_KV_OK);
  assert(mf_kv_pager_finish_prefetch(pager, &h4, &s4) == MF_KV_OK);
  verify_page_pattern(s4.host_ptr, s4.byte_len, 9U, 15U);
  assert(mf_kv_pager_release_handle_ephemeral(pager, &h4, UINT32_MAX) == MF_KV_OK);

  assert(mf_kv_pager_free_sequence(pager, seq) == 16U);
  free(stage);
  mf_kv_pager_close(pager);
  cleanup_dir(dir);
  printf("kv_pager GPU-Direct Zero-Copy L2: direct DMA + 0B hit + CLOCK + write-invalidate PASS\n");
}

static void test_contiguous_slot_mega_sqe_coalescing(void) {
  char dir[256];
  assert(make_temp_dir(dir, sizeof(dir), "megasqe") != NULL);

  /* Test L1 hot-slab scrambled cold pages coalescing into a single 512 KiB mega-SQE
   * even after the hot slab is completely full of fragmented clean pages! */
  mf_kv_pager_opts_t opts;
  mf_kv_pager_opts_init_default(&opts, dir);
  opts.override_page_bytes = 65536U;
  opts.override_hot_pool_bytes = 16U * 65536U; /* 16-slot hot slab */
  opts.override_cold_cap_bytes = 16ULL * 1024ULL * 1024ULL;
  opts.max_virtual_pages = 256U;
  opts.l2_cache_bytes = 0ULL;

  mf_kv_pager_t* pager = NULL;
  assert(mf_kv_pager_open(&opts, &pager) == MF_KV_OK && pager != NULL);

  const uint64_t seq = 5151ULL;
  uint8_t* stage = NULL;
  assert(posix_memalign((void**)&stage, 4096U, 32U * 65536U) == 0 && stage != NULL);
  mf_vkv_page_id_t pids[32];
  void* ptrs[32];
  for (uint32_t i = 0U; i < 32U; ++i) {
    pids[i] = (mf_vkv_page_id_t){seq, 0U, i};
    ptrs[i] = stage + (size_t)i * 65536U;
    fill_page_pattern(ptrs[i], 65536U, 3U, i);
  }
  assert(mf_kv_pager_store_cold_batch(pager, pids, ptrs, 32U) == MF_KV_OK);

  /* Fill all 16 hot slots with pages 0..15 so L1 is completely full (steady-state eviction). */
  mf_kv_prefetch_handle_t hfill;
  mf_vkv_slot_view_t sfill[16];
  assert(mf_kv_pager_begin_prefetch(pager, &pids[0], 16U, 0ULL, &hfill) == MF_KV_OK);
  assert(hfill.io_count == 1U); /* 16 x 64 KiB = 1 MiB single mega-SQE! */
  assert(mf_kv_pager_finish_prefetch(pager, &hfill, sfill) == MF_KV_OK);
  assert(mf_kv_pager_release_handle_ephemeral(pager, &hfill, UINT32_MAX) == MF_KV_OK);

  /* Request 8 contiguous cold pages (16..23) in completely SCRAMBLED order + 1 resident hit (0):
   * pager MUST sort cold misses, allocate an 8-slot contiguous L1 window, coalesce into
   * 1 single 512 KiB mega-SQE, and return out_slots[] in the exact caller order! */
  const uint32_t order[9] = {23U, 19U, 0U, 21U, 17U, 22U, 16U, 20U, 18U};
  mf_vkv_page_id_t req[9];
  for (uint32_t i = 0U; i < 9U; ++i) req[i] = pids[order[i]];
  mf_kv_prefetch_handle_t hmix;
  mf_vkv_slot_view_t smix[9];
  assert(mf_kv_pager_begin_prefetch(pager, req, 9U, 0ULL, &hmix) == MF_KV_OK);
  assert(hmix.io_count == 1U);
  assert(hmix.io_reqs[0].byte_len == 8U * 65536U);
  assert(mf_kv_pager_finish_prefetch(pager, &hmix, smix) == MF_KV_OK);
  assert(smix[2].was_hot_hit == 1U);
  for (uint32_t i = 0U; i < 9U; ++i) {
    verify_page_pattern(smix[i].host_ptr, smix[i].byte_len, 3U, order[i]);
  }
  assert(mf_kv_pager_release_handle_ephemeral(pager, &hmix, UINT32_MAX) == MF_KV_OK);
  assert(mf_kv_pager_free_sequence(pager, seq) == 32U);
  mf_kv_pager_close(pager);

  /* Also verify scrambled mega-SQE coalescing in GPU-Direct L2 mode (8 -> 1 SQE = 512 KiB). */
  uint64_t mock_va = 0x40000000ULL;
  opts.l2_cache_bytes = 16ULL * 65536ULL;
  opts.l2_gpu_direct = 1U;
  opts.gpu_register = mock_gpu_register_seq;
  opts.gpu_register_ctx = &mock_va;
  assert(mf_kv_pager_open(&opts, &pager) == MF_KV_OK && pager != NULL);
  assert(mf_kv_pager_store_cold_batch(pager, pids, ptrs, 16U) == MF_KV_OK);

  const uint32_t l2_ord[8] = {7U, 3U, 5U, 1U, 6U, 2U, 4U, 0U};
  mf_vkv_page_id_t l2_req[8];
  for (uint32_t i = 0U; i < 8U; ++i) l2_req[i] = pids[l2_ord[i]];
  mf_kv_prefetch_handle_t hl2;
  mf_vkv_slot_view_t sl2[8];
  assert(mf_kv_pager_begin_prefetch(pager, l2_req, 8U, 0ULL, &hl2) == MF_KV_OK);
  assert(hl2.io_count == 1U);
  assert(hl2.io_reqs[0].byte_len == 8U * 65536U);
  assert(mf_kv_pager_finish_prefetch(pager, &hl2, sl2) == MF_KV_OK);
  for (uint32_t i = 0U; i < 8U; ++i) {
    assert((sl2[i].hot_slot_id & MF_VKV_SLOT_L2_BIT) != 0U);
    verify_page_pattern(sl2[i].host_ptr, sl2[i].byte_len, 3U, l2_ord[i]);
  }
  assert(mf_kv_pager_release_handle_ephemeral(pager, &hl2, UINT32_MAX) == MF_KV_OK);
  assert(mf_kv_pager_free_sequence(pager, seq) == 16U);

  free(stage);
  mf_kv_pager_close(pager);
  cleanup_dir(dir);
  printf("kv_pager Contiguous-Slot Mega-SQE Coalescing (L1 + GPU-Direct L2: 8x -> 1x 512KiB SQE) PASS\n");
}

static void test_kv_pager_3tier_gpu_native_l1_promotion(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "l1promo");
  assert(dir != NULL);

  const uint32_t page_bytes = 65536U;
  const uint32_t l1_slots = 4U;
  void* ext_l1 = NULL;
  assert(posix_memalign(&ext_l1, 4096U, (size_t)l1_slots * page_bytes) == 0 && ext_l1 != NULL);
  const uint64_t ext_l1_va = 0x70000000ULL;
  uint64_t mock_l2_va = 0x50000000ULL;

  mf_kv_pager_opts_t opts;
  mf_kv_pager_opts_init_default(&opts, dir);
  opts.override_page_bytes = page_bytes;
  opts.override_hot_pool_bytes = (uint64_t)l1_slots * page_bytes;
  opts.override_cold_cap_bytes = 16ULL * 1024ULL * 1024ULL;
  opts.max_virtual_pages = 256U;
  opts.l2_cache_bytes = 16ULL * page_bytes;
  opts.l2_gpu_direct = 1U;
  opts.gpu_register = mock_gpu_register_seq;
  opts.gpu_register_ctx = &mock_l2_va;
  opts.l1_external_host_ptr = ext_l1;
  opts.l1_external_gpu_va = ext_l1_va;
  opts.l1_promote_threshold = 2U;

  mf_kv_pager_t* pager = NULL;
  assert(mf_kv_pager_open(&opts, &pager) == MF_KV_OK && pager != NULL);

  mf_kv_pager_stats_t st0;
  mf_kv_pager_get_stats(pager, &st0);
  assert(st0.l1_external_backing == 1U);
  assert(st0.base_gpu_va == ext_l1_va);
  assert(st0.l2_gpu_va_registered == 1U && st0.l2_gpu_va != 0ULL && st0.l2_gpu_va != ext_l1_va);

  /* Store 12 cold pages directly to NVMe. */
  const uint64_t seq = 9090ULL;
  uint8_t* stage = NULL;
  assert(posix_memalign((void**)&stage, 4096U, 12U * page_bytes) == 0 && stage != NULL);
  mf_vkv_page_id_t pids[12];
  void* ptrs[12];
  for (uint32_t i = 0U; i < 12U; ++i) {
    pids[i] = (mf_vkv_page_id_t){seq, 0U, i};
    ptrs[i] = stage + (size_t)i * page_bytes;
    fill_page_pattern(ptrs[i], page_bytes, 5U, i);
  }
  assert(mf_kv_pager_store_cold_batch(pager, pids, ptrs, 12U) == MF_KV_OK);

  /* Pass 0: Cold NVMe -> L2 direct DMA for pages 0..7 (freq becomes 1). */
  mf_kv_prefetch_handle_t h;
  mf_vkv_slot_view_t sv[8];
  assert(mf_kv_pager_begin_prefetch(pager, pids, 8U, 0ULL, &h) == MF_KV_OK);
  assert(mf_kv_pager_finish_prefetch(pager, &h, sv) == MF_KV_OK);
  for (uint32_t i = 0U; i < 8U; ++i) {
    assert((sv[i].hot_slot_id & MF_VKV_SLOT_L2_BIT) != 0U);
    verify_page_pattern(sv[i].host_ptr, sv[i].byte_len, 5U, i);
  }
  assert(mf_kv_pager_release_handle_ephemeral(pager, &h, UINT32_MAX) == MF_KV_OK);

  /* Pass 1: Re-access pages 0..7 -> first 4 fill Tier-1 external L1 BO (freq=2 >= 2),
   * remaining 4 stay zero-copy in Tier-2 L2 because L1 victims are equally hot (freq=2)! */
  assert(mf_kv_pager_begin_prefetch(pager, pids, 8U, 0ULL, &h) == MF_KV_OK);
  assert(mf_kv_pager_finish_prefetch(pager, &h, sv) == MF_KV_OK);
  for (uint32_t i = 0U; i < 4U; ++i) {
    assert((sv[i].hot_slot_id & MF_VKV_SLOT_L2_BIT) == 0U);
    assert(sv[i].gpu_va == ext_l1_va + (uint64_t)sv[i].hot_slot_id * page_bytes);
    verify_page_pattern(sv[i].host_ptr, sv[i].byte_len, 5U, i);
  }
  for (uint32_t i = 4U; i < 8U; ++i) {
    assert((sv[i].hot_slot_id & MF_VKV_SLOT_L2_BIT) != 0U);
    verify_page_pattern(sv[i].host_ptr, sv[i].byte_len, 5U, i);
  }
  assert(mf_kv_pager_release_handle_ephemeral(pager, &h, UINT32_MAX) == MF_KV_OK);

  /* Pass 2: Access pages 0..7 again -> 0..3 hit Tier-1 L1 (freq=3), 4..7 hit L2 (freq=3 > 2,
   * but 0..3 are pinned & already freq=3 so 4..7 stay L2); verify 0 NVMe reads & 0 writebacks! */
  mf_kv_pager_stats_t sb2;
  mf_kv_pager_get_stats(pager, &sb2);
  assert(sb2.l1_promotions == 4ULL);
  assert(sb2.resident_pages == 4U);
  assert(mf_kv_pager_begin_prefetch(pager, pids, 8U, 0ULL, &h) == MF_KV_OK);
  assert(mf_kv_pager_finish_prefetch(pager, &h, sv) == MF_KV_OK);
  for (uint32_t i = 0U; i < 4U; ++i) {
    assert((sv[i].hot_slot_id & MF_VKV_SLOT_L2_BIT) == 0U);
    verify_page_pattern(sv[i].host_ptr, sv[i].byte_len, 5U, i);
  }
  assert(mf_kv_pager_release_handle_ephemeral(pager, &h, UINT32_MAX) == MF_KV_OK);
  mf_kv_pager_stats_t sa2;
  mf_kv_pager_get_stats(pager, &sa2);
  assert(sa2.bytes_dma_read == sb2.bytes_dma_read);
  assert(sa2.dirty_writebacks == sb2.dirty_writebacks);
  assert(sa2.hot_hits == sb2.hot_hits + 4ULL);

  /* Now access page 4 repeatedly until its freq exceeds pages 0..3 (freq=3) -> page 4
   * cleanly evicts one colder L1 page (0 NVMe writeback!) and promotes into Tier-1 L1,
   * while the evicted L1 page STILL hits zero-copy in L2 with 0 NVMe DMA! */
  for (int r = 0; r < 2; ++r) {
    assert(mf_kv_pager_begin_prefetch(pager, &pids[4], 1U, 0ULL, &h) == MF_KV_OK);
    assert(mf_kv_pager_finish_prefetch(pager, &h, sv) == MF_KV_OK);
    verify_page_pattern(sv[0].host_ptr, sv[0].byte_len, 5U, 4U);
    assert(mf_kv_pager_release_handle_ephemeral(pager, &h, UINT32_MAX) == MF_KV_OK);
  }
  mf_kv_pager_stats_t sa3;
  mf_kv_pager_get_stats(pager, &sa3);
  assert(sa3.l1_promotions == 5ULL);
  assert(sa3.clean_evictions_skipped == 1ULL);
  assert(sa3.dirty_writebacks == sb2.dirty_writebacks);
  assert(sa3.bytes_dma_read == sb2.bytes_dma_read);

  /* Page 0 (oldest clean L1 victim) must STILL serve zero-copy from L2 with 0 NVMe DMA! */
  assert(mf_kv_pager_begin_prefetch(pager, &pids[0], 1U, 0ULL, &h) == MF_KV_OK);
  assert(mf_kv_pager_finish_prefetch(pager, &h, sv) == MF_KV_OK);
  verify_page_pattern(sv[0].host_ptr, sv[0].byte_len, 5U, 0U);
  assert(mf_kv_pager_release_handle_ephemeral(pager, &h, UINT32_MAX) == MF_KV_OK);
  mf_kv_pager_stats_t sa4;
  mf_kv_pager_get_stats(pager, &sa4);
  assert(sa4.bytes_dma_read == sb2.bytes_dma_read);

  /* Verify write invalidation of L1-promoted page drops stale L2 copy cleanly. */
  mf_vkv_slot_view_t wv;
  assert(mf_kv_pager_acquire_write(pager, pids[4], &wv) == MF_KV_OK);
  assert((wv.hot_slot_id & MF_VKV_SLOT_L2_BIT) == 0U);
  fill_page_pattern(wv.host_ptr, wv.byte_len, 88U, 4U);
  assert(mf_kv_pager_unpin_batch(pager, &pids[4], 1U) == MF_KV_OK);
  assert(mf_kv_pager_evict_page(pager, pids[4]) == MF_KV_OK);
  assert(mf_kv_pager_begin_prefetch(pager, &pids[4], 1U, 0ULL, &h) == MF_KV_OK);
  assert(mf_kv_pager_finish_prefetch(pager, &h, sv) == MF_KV_OK);
  verify_page_pattern(sv[0].host_ptr, sv[0].byte_len, 88U, 4U);
  assert(mf_kv_pager_release_handle_ephemeral(pager, &h, UINT32_MAX) == MF_KV_OK);

  assert(mf_kv_pager_free_sequence(pager, seq) == 12U);
  mf_kv_pager_close(pager);
  /* Caller still owns ext_l1; freeing it after close proves pager did not free external BO! */
  free(ext_l1);
  free(stage);
  cleanup_dir(dir);
  printf("kv_pager Active 3-Tier GPU-Native L1 Hot-Promotion (0 writeback + inclusive L2) PASS\n");
}

int main(void) {
  test_virtual_kv_expansion_and_overlapped_topk_prefetch();
  test_dram_l2_cache_hits_and_invalidation();
  test_gpu_direct_zero_copy_l2();
  test_contiguous_slot_mega_sqe_coalescing();
  test_kv_pager_3tier_gpu_native_l1_promotion();
  printf("metaflux.transport.kv-pager.unit: ALL PASSED\n");
  return 0;
}
