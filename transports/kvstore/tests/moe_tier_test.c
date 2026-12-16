#define _GNU_SOURCE

#include "metaflux/transports/moe_tier.h"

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

int main(void) {
  test_moe_zipfian_tiering_and_overlap();
  printf("metaflux.transport.moe-tier.unit: ALL PASSED\n");
  return 0;
}
