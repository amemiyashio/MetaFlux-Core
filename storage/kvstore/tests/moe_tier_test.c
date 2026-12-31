#define _GNU_SOURCE

#include "metaflux/storage/kvstore/moe_tier.h"

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char* make_temp_dir(char* buf, size_t cap, const char* tag) {
  const char* base = getenv("TMPDIR");
  if (base == NULL || base[0] == '\0') base = "/tmp";
  snprintf(buf, cap, "%s/mf_moe_%s_XXXXXX", base, tag);
  return mkdtemp(buf);
}

static void cleanup_dir(const char* dir) {
  char path[512];
  snprintf(path, sizeof(path), "%s/moe_experts.seg", dir);
  unlink(path);
  rmdir(dir);
}

static int mock_gpu_reg(void* ctx, const void* ptr, size_t bytes,
                        uint64_t* out_va) {
  (void)ctx;
  assert(((uintptr_t)ptr & 4095U) == 0U);
  assert((bytes & 4095U) == 0U);
  *out_va = 0x800000000000ULL;
  return 0;
}

static void test_moe_zipfian_tiering_and_overlap(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "zipf");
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

  /* 4 layers x 16 experts x 128 KiB = 8 MiB cold model weights, backed by
   * only 12 hot expert slots (1.5 MiB hot slab -> 5.3x over-subscription!). */
  const uint32_t n_layers = 4U;
  const uint32_t n_experts = 16U;
  const uint32_t expert_bytes = 128U * 1024U;

  mf_moe_tier_opts_t opts;
  mf_moe_tier_opts_init_default(&opts, dir, n_layers, n_experts, expert_bytes);
  opts.explicit_config = &cfg;
  opts.gpu_register = mock_gpu_reg;
  opts.hot_expert_slots = 12U;
  opts.verify_crc32_on_load = 1U;

  mf_moe_tier_t* tier = NULL;
  assert(mf_moe_tier_open(&opts, &tier) == MF_KV_OK);

  uint32_t* wbuf = (uint32_t*)malloc((size_t)n_experts * (size_t)expert_bytes);
  assert(wbuf != NULL);
  for (uint32_t l = 0U; l < n_layers; ++l) {
    for (uint32_t e = 0U; e < n_experts; ++e) {
      uint32_t* ew = wbuf + (size_t)e * (expert_bytes / 4U);
      uint32_t tag = 0x5A000000U | (l << 12) | e;
      for (uint32_t i = 0U; i < expert_bytes / 4U; ++i) {
        ew[i] = tag ^ (i * 1315423911U);
      }
      if (l < 2U) {
        assert(mf_moe_tier_store_expert(tier, l, e, ew, expert_bytes) ==
               MF_KV_OK);
      }
    }
    if (l >= 2U) {
      assert(mf_moe_tier_store_experts_batch(tier, l, 0U, n_experts, wbuf,
                                             expert_bytes, expert_bytes) ==
             MF_KV_OK);
    }
  }
  free(wbuf);

  /* Run 12 decode steps with Zipfian routing: experts 0 & 1 are heavily hot
   * ("shared/frequent"), while a 3rd expert cycles through cold tail 2..15. */
  for (uint32_t step = 0U; step < 12U; ++step) {
    mf_moe_prefetch_handle_t handles[2];
    uint32_t routed[4][3];
    for (uint32_t l = 0U; l < n_layers; ++l) {
      routed[l][0] = 0U;
      routed[l][1] = 1U;
      routed[l][2] = 2U + ((step + l * 3U) % (n_experts - 2U));
    }

    assert(mf_moe_tier_begin_prefetch(tier, 0U, routed[0], 3U, 0ULL,
                                      &handles[0]) == MF_KV_OK);
    for (uint32_t l = 0U; l < n_layers; ++l) {
      mf_moe_prefetch_handle_t* cur = &handles[l & 1U];
      mf_moe_prefetch_handle_t* next = &handles[(l + 1U) & 1U];
      mf_moe_expert_view_t views[3];
      assert(mf_moe_tier_finish_prefetch(tier, cur, views) == MF_KV_OK);
      if (l + 1U < n_layers) {
        assert(mf_moe_tier_begin_prefetch(tier, l + 1U, routed[l + 1U], 3U,
                                          0ULL, next) == MF_KV_OK);
      }

      for (uint32_t k = 0U; k < 3U; ++k) {
        assert(views[k].expert_id == routed[l][k]);
        assert(views[k].byte_len == expert_bytes);
        assert(views[k].gpu_va ==
               0x800000000000ULL +
                   (uint64_t)views[k].hot_slot_id * (uint64_t)expert_bytes);
        const uint32_t* got = (const uint32_t*)views[k].host_ptr;
        uint32_t tag = 0x5A000000U | (l << 12) | routed[l][k];
        assert(got[0] == tag);
        assert(got[1024] == (tag ^ (1024U * 1315423911U)));
      }
      assert(mf_moe_tier_unpin_experts(tier, l, routed[l], 3U) == MF_KV_OK);
    }
  }

  mf_moe_tier_stats_t st;
  mf_moe_tier_get_stats(tier, &st);
  assert(st.namespace_id == MF_KV_NS_MOE_EXPERT);
  assert(st.stored_experts == n_layers * n_experts);
  assert(st.hot_hits > st.cold_loads); /* Zipfian hot experts stayed cached! */
  assert(st.evictions > 0U);
  printf("moe_tier: 64x128KiB=8MiB experts in 12-slot (1.5MiB) cache, "
         "hot_hits=%llu, cold_loads=%llu, evictions=%llu, dma_read=%llu KiB, "
         "io_uring=%u, o_direct=%u\n",
         (unsigned long long)st.hot_hits, (unsigned long long)st.cold_loads,
         (unsigned long long)st.evictions,
         (unsigned long long)(st.bytes_dma_read / 1024ULL), st.using_io_uring,
         st.using_o_direct);

  mf_moe_tier_close(tier);
  cleanup_dir(dir);
}

static int mock_gpu_reg_seq(void* ctx, const void* ptr, size_t bytes,
                            uint64_t* out_va) {
  assert(((uintptr_t)ptr & 4095U) == 0U);
  assert((bytes & 4095U) == 0U);
  uint64_t* cursor = (uint64_t*)ctx;
  *out_va = *cursor;
  *cursor += 0x10000000ULL;
  return 0;
}

static void test_moe_gpu_direct_l2_and_mega_sqe(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "l2zc");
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

  const uint32_t n_layers = 2U;
  const uint32_t n_experts = 16U;
  const uint32_t expert_bytes = 128U * 1024U;
  uint64_t mock_va = 0x50000000ULL;

  mf_moe_tier_opts_t opts;
  mf_moe_tier_opts_init_default(&opts, dir, n_layers, n_experts, expert_bytes);
  opts.explicit_config = &cfg;
  opts.gpu_register = mock_gpu_reg_seq;
  opts.gpu_register_ctx = &mock_va;
  opts.hot_expert_slots = 4U; /* tiny L1 slab */
  opts.l2_cache_bytes = 12ULL * (uint64_t)expert_bytes; /* 12-slot GPU-Direct L2 */
  opts.l2_gpu_direct = 1U;
  opts.verify_crc32_on_load = 1U;

  mf_moe_tier_t* tier = NULL;
  assert(mf_moe_tier_open(&opts, &tier) == MF_KV_OK && tier != NULL);

  mf_moe_tier_stats_t st0;
  mf_moe_tier_get_stats(tier, &st0);
  assert(st0.gpu_va_registered == 1U && st0.base_gpu_va == 0x50000000ULL);
  assert(st0.l2_gpu_va_registered == 1U && st0.l2_gpu_va == 0x60000000ULL);
  assert(st0.l2_expert_slots == 12U);

  uint32_t* wbuf = (uint32_t*)malloc((size_t)n_experts * (size_t)expert_bytes);
  assert(wbuf != NULL);
  for (uint32_t l = 0U; l < n_layers; ++l) {
    for (uint32_t e = 0U; e < n_experts; ++e) {
      uint32_t* ew = wbuf + (size_t)e * (expert_bytes / 4U);
      uint32_t tag = 0x7C000000U | (l << 12) | e;
      for (uint32_t i = 0U; i < expert_bytes / 4U; ++i) {
        ew[i] = tag ^ (i * 2654435761U);
      }
    }
    assert(mf_moe_tier_store_experts_batch(tier, l, 0U, n_experts, wbuf,
                                           expert_bytes, expert_bytes) == MF_KV_OK);
  }

  /* Request 8 contiguous cold experts in SCRAMBLED order -> must sort & coalesce into
   * a SINGLE 1 MiB mega-SQE (io_count == 1) directly into GPU-Direct L2! */
  const uint32_t scrambled[8] = {7U, 3U, 5U, 1U, 6U, 2U, 4U, 0U};
  mf_moe_prefetch_handle_t h1;
  mf_moe_expert_view_t v1[8];
  assert(mf_moe_tier_begin_prefetch(tier, 0U, scrambled, 8U, 0ULL, &h1) == MF_KV_OK);
  assert(h1.io_count == 1U);
  assert(h1.io_reqs[0].byte_len == 8U * expert_bytes);
  assert(mf_moe_tier_finish_prefetch(tier, &h1, v1) == MF_KV_OK);
  for (uint32_t i = 0U; i < 8U; ++i) {
    assert(v1[i].expert_id == scrambled[i]);
    assert((v1[i].hot_slot_id & MF_MOE_SLOT_L2_BIT) != 0U);
    const uint32_t l2s = v1[i].hot_slot_id & ~MF_MOE_SLOT_L2_BIT;
    assert(v1[i].gpu_va == st0.l2_gpu_va + (uint64_t)l2s * (uint64_t)expert_bytes);
    const uint32_t* got = (const uint32_t*)v1[i].host_ptr;
    const uint32_t tag = 0x7C000000U | scrambled[i];
    assert(got[0] == tag && got[512] == (tag ^ (512U * 2654435761U)));
  }
  assert(mf_moe_tier_unpin_experts(tier, 0U, scrambled, 8U) == MF_KV_OK);

  mf_moe_tier_stats_t st1;
  mf_moe_tier_get_stats(tier, &st1);
  assert(st1.cold_loads == 8ULL);
  assert(st1.resident_experts == 0U);
  assert(st1.l2_resident_experts == 8U);
  assert(st1.pinned_experts == 0U);

  /* Second prefetch hits GPU-Direct L2 with 0 B CPU copy and 0 NVMe DMA! */
  mf_moe_prefetch_handle_t h2;
  mf_moe_expert_view_t v2[8];
  assert(mf_moe_tier_begin_prefetch(tier, 0U, scrambled, 8U, 0ULL, &h2) == MF_KV_OK);
  assert(h2.io_count == 0U);
  assert(mf_moe_tier_finish_prefetch(tier, &h2, v2) == MF_KV_OK);
  for (uint32_t i = 0U; i < 8U; ++i) {
    assert(v2[i].was_hot_hit == 1U);
    assert(v2[i].hot_slot_id == v1[i].hot_slot_id);
    assert(v2[i].gpu_va == v1[i].gpu_va);
  }
  assert(mf_moe_tier_unpin_experts(tier, 0U, scrambled, 8U) == MF_KV_OK);

  mf_moe_tier_stats_t st2;
  mf_moe_tier_get_stats(tier, &st2);
  assert(st2.l2_zero_copy_hits == 8ULL);
  assert(st2.bytes_dma_read == st1.bytes_dma_read);
  assert(st2.pinned_experts == 0U);

  /* Overflow the 12-slot L2 across Layer 1's 16 experts -> CLOCK recycles cleanly. */
  const uint32_t l1_a[8] = {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U};
  const uint32_t l1_b[8] = {8U, 9U, 10U, 11U, 12U, 13U, 14U, 15U};
  mf_moe_prefetch_handle_t ha, hb;
  mf_moe_expert_view_t va[8], vb[8];
  assert(mf_moe_tier_begin_prefetch(tier, 1U, l1_a, 8U, 0ULL, &ha) == MF_KV_OK);
  /* L2 has 12 slots with hand at 8: slots 8..11 + wrap 0..3 coalesce into 2x 512 KiB SQEs. */
  assert(ha.io_count == 2U);
  assert(ha.io_reqs[0].byte_len == 4U * expert_bytes);
  assert(ha.io_reqs[1].byte_len == 4U * expert_bytes);
  assert(mf_moe_tier_finish_prefetch(tier, &ha, va) == MF_KV_OK);
  assert(mf_moe_tier_unpin_experts(tier, 1U, l1_a, 8U) == MF_KV_OK);

  assert(mf_moe_tier_begin_prefetch(tier, 1U, l1_b, 8U, 0ULL, &hb) == MF_KV_OK);
  assert(mf_moe_tier_finish_prefetch(tier, &hb, vb) == MF_KV_OK);
  for (uint32_t i = 0U; i < 8U; ++i) {
    const uint32_t* got = (const uint32_t*)vb[i].host_ptr;
    const uint32_t tag = 0x7C000000U | (1U << 12) | l1_b[i];
    assert(got[0] == tag);
  }
  assert(mf_moe_tier_unpin_experts(tier, 1U, l1_b, 8U) == MF_KV_OK);

  /* Overwriting expert 15 invalidates stale L2 copy and reloads updated payload cleanly. */
  uint32_t* ew15 = wbuf;
  for (uint32_t i = 0U; i < expert_bytes / 4U; ++i) ew15[i] = 0xDEAD0000U ^ i;
  assert(mf_moe_tier_store_expert(tier, 1U, 15U, ew15, expert_bytes) == MF_KV_OK);
  uint32_t e15 = 15U;
  mf_moe_prefetch_handle_t h15;
  mf_moe_expert_view_t v15;
  assert(mf_moe_tier_begin_prefetch(tier, 1U, &e15, 1U, 0ULL, &h15) == MF_KV_OK);
  assert(h15.io_count == 1U);
  assert(mf_moe_tier_finish_prefetch(tier, &h15, &v15) == MF_KV_OK);
  assert(((const uint32_t*)v15.host_ptr)[0] == 0xDEAD0000U);
  assert(mf_moe_tier_unpin_experts(tier, 1U, &e15, 1U) == MF_KV_OK);

  mf_moe_tier_stats_t st3;
  mf_moe_tier_get_stats(tier, &st3);
  assert(st3.pinned_experts == 0U);
  assert(st3.evictions > 0ULL);

  free(wbuf);
  mf_moe_tier_close(tier);
  cleanup_dir(dir);
  printf("moe_tier 3-Tier GPU-Direct Zero-Copy L2 + 8x->1x 1MiB Mega-SQE Coalescing PASS\n");
}

static void test_moe_3tier_gpu_native_l1_promotion(void) {
  char tmpl[256];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "l1promo");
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

  const uint32_t expert_bytes = 64U * 1024U;
  const uint32_t l1_slots = 2U;
  void* ext_l1 = NULL;
  assert(posix_memalign(&ext_l1, 4096U, (size_t)l1_slots * expert_bytes) == 0 && ext_l1 != NULL);
  uint64_t mock_va = 0x70000000ULL;

  mf_moe_tier_opts_t opts;
  mf_moe_tier_opts_init_default(&opts, dir, 1U, 8U, expert_bytes);
  opts.explicit_config = &cfg;
  opts.gpu_register = mock_gpu_reg_seq;
  opts.gpu_register_ctx = &mock_va;
  opts.hot_expert_slots = l1_slots;
  opts.l2_cache_bytes = 8ULL * (uint64_t)expert_bytes;
  opts.l2_gpu_direct = 1U;
  opts.l1_external_host_ptr = ext_l1;
  opts.l1_external_gpu_va = 0x90000000ULL;
  opts.l1_promote_threshold = 2U;

  mf_moe_tier_t* tier = NULL;
  assert(mf_moe_tier_open(&opts, &tier) == MF_KV_OK && tier != NULL);

  uint32_t* wbuf = (uint32_t*)malloc(8U * (size_t)expert_bytes);
  assert(wbuf != NULL);
  for (uint32_t e = 0U; e < 8U; ++e) {
    uint32_t* ew = wbuf + (size_t)e * (expert_bytes / 4U);
    for (uint32_t i = 0U; i < expert_bytes / 4U; ++i) ew[i] = 0xA1000000U | (e << 16) | i;
  }
  assert(mf_moe_tier_store_experts_batch(tier, 0U, 0U, 8U, wbuf, expert_bytes, expert_bytes) == MF_KV_OK);

  /* Pass 1 (cold): loads experts {0, 1} into Tier-2 GPU-Direct L2. */
  const uint32_t pair01[2] = {0U, 1U};
  mf_moe_prefetch_handle_t h;
  mf_moe_expert_view_t v[2];
  assert(mf_moe_tier_begin_prefetch(tier, 0U, pair01, 2U, 0ULL, &h) == MF_KV_OK);
  assert(mf_moe_tier_finish_prefetch(tier, &h, v) == MF_KV_OK);
  assert((v[0].hot_slot_id & MF_MOE_SLOT_L2_BIT) != 0U);
  assert((v[1].hot_slot_id & MF_MOE_SLOT_L2_BIT) != 0U);
  assert(mf_moe_tier_unpin_experts(tier, 0U, pair01, 2U) == MF_KV_OK);

  /* Pass 2 (freq == 2): automatically promotes {0, 1} into Tier-1 GPU-native L1! */
  assert(mf_moe_tier_begin_prefetch(tier, 0U, pair01, 2U, 0ULL, &h) == MF_KV_OK);
  assert(h.io_count == 0U);
  assert(mf_moe_tier_finish_prefetch(tier, &h, v) == MF_KV_OK);
  assert((v[0].hot_slot_id & MF_MOE_SLOT_L2_BIT) == 0U);
  assert((v[1].hot_slot_id & MF_MOE_SLOT_L2_BIT) == 0U);
  assert(v[0].gpu_va == 0x90000000ULL + (uint64_t)v[0].hot_slot_id * expert_bytes);
  assert(((const uint32_t*)v[0].host_ptr)[0] == 0xA1000000U);
  assert(((const uint32_t*)v[1].host_ptr)[0] == 0xA1010000U);
  assert(mf_moe_tier_unpin_experts(tier, 0U, pair01, 2U) == MF_KV_OK);

  /* Pass 3 (freq == 3): serves directly from Tier-1 L1 with 0 B copy & 0 DMA! */
  mf_moe_tier_stats_t sb, sa;
  mf_moe_tier_get_stats(tier, &sb);
  assert(mf_moe_tier_begin_prefetch(tier, 0U, pair01, 2U, 0ULL, &h) == MF_KV_OK);
  assert(h.io_count == 0U);
  assert(mf_moe_tier_finish_prefetch(tier, &h, v) == MF_KV_OK);
  assert((v[0].hot_slot_id & MF_MOE_SLOT_L2_BIT) == 0U);
  assert(mf_moe_tier_unpin_experts(tier, 0U, pair01, 2U) == MF_KV_OK);
  mf_moe_tier_get_stats(tier, &sa);
  assert(sa.hot_hits == sb.hot_hits + 2ULL);
  assert(sa.bytes_dma_read == sb.bytes_dma_read);
  assert(sa.resident_experts == 2U && sa.pinned_experts == 0U);

  /* Expert 2 accessed 4x (> freq 3 of {0,1}) displaces one L1 slot, and the displaced
   * expert seamlessly falls back to Zero-Copy Tier-2 L2 with 0 NVMe re-reads! */
  const uint32_t e2 = 2U;
  for (int r = 0; r < 4; ++r) {
    assert(mf_moe_tier_begin_prefetch(tier, 0U, &e2, 1U, 0ULL, &h) == MF_KV_OK);
    assert(mf_moe_tier_finish_prefetch(tier, &h, &v[0]) == MF_KV_OK);
    assert(mf_moe_tier_unpin_experts(tier, 0U, &e2, 1U) == MF_KV_OK);
  }
  assert((v[0].hot_slot_id & MF_MOE_SLOT_L2_BIT) == 0U);
  assert(((const uint32_t*)v[0].host_ptr)[0] == 0xA1020000U);
  mf_moe_tier_get_stats(tier, &sb);
  assert(mf_moe_tier_begin_prefetch(tier, 0U, pair01, 2U, 0ULL, &h) == MF_KV_OK);
  assert(h.io_count == 0U); /* Displaced expert STILL lives in L2 -> 0 NVMe DMA! */
  assert(mf_moe_tier_finish_prefetch(tier, &h, v) == MF_KV_OK);
  assert(mf_moe_tier_unpin_experts(tier, 0U, pair01, 2U) == MF_KV_OK);
  mf_moe_tier_get_stats(tier, &sa);
  assert(sa.bytes_dma_read == sb.bytes_dma_read && sa.pinned_experts == 0U);

  free(wbuf);
  mf_moe_tier_close(tier);
  free(ext_l1);
  cleanup_dir(dir);
  printf("moe_tier 3-Tier Active Hierarchy (NVMe <-> GPU-Direct L2 <-> GPU-Native L1 Hot-Promotion) PASS\n");
}

int main(void) {
  test_moe_zipfian_tiering_and_overlap();
  test_moe_gpu_direct_l2_and_mega_sqe();
  test_moe_3tier_gpu_native_l1_promotion();
  printf("metaflux.transport.moe-tier.unit: ALL PASSED\n");
  return 0;
}
