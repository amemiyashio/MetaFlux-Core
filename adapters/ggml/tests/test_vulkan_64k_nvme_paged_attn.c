/* Live Radeon 780M + NVMe 64K-Context 28-Layer Streaming Paged FlashAttention:
 *
 * Proves true end-to-end NVMe-backed 64K-context GQA-128 FlashAttention
 * (Qwen2.5-7B-Instruct exact shape: 28 layers, 28 Q heads, 4 KV heads, D=128,
 * F16 KV, 64 tokens/page = 128 KiB/page = 3.50 GiB virtual 64K KV space)
 * streaming through a strictly bounded 16 MiB (128-slot) ImportedHost GPU BDA
 * hot slab (224x virtual context-to-VRAM expansion, 14x physical cold NVMe
 * overcommit):
 *   1. Registers all 28,672 virtual 64K page landmarks (1,024 pages/layer * 28)
 *      in mf_kv_sparse_router_t.
 *   2. Populates 1,792 physical 128 KiB pages (224 MiB) on real NVMe cold store,
 *      including a unique layer-specific planted 64K needle at
 *      page = 100 + 28 * layer (tokens 6,400 .. 54,784), and evicts 100% of
 *      pages cold to NVMe (resident_pages == 0).
 *   3. Runs a 28-layer double-buffered overlapped decode step where Layer L
 *      executes real RDNA3 Wave32 mf_vk_direct_nvme_paged_flash_attn() directly
 *      on the pager's ImportedHost GPU BDA slab while io_uring O_DIRECT DMAs
 *      Layer L+1's 32 Top-K pages (4.0 MiB/layer, 112 MiB total) concurrently.
 *   4. Verifies exact float64 CPU FlashAttention parity AND 28/28 planted 64K
 *      needle recall across all 100,352 output floats (28 layers x 28 heads x 128).
 */
#define _GNU_SOURCE

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "metaflux/compute/kernels/vulkan/direct_dispatch.h"
#include "metaflux/storage/kvstore/kv_pager.h"
#include "metaflux/storage/kvstore/kv_sparse_router.h"
#include "metaflux/storage/blockio/nvme_selfcheck.h"

enum {
  N_LAYERS = 28U,
  N_HEAD = 28U,
  N_HEAD_KV = 4U,
  GQA_GROUP = N_HEAD / N_HEAD_KV,
  HEAD_DIM = 128U,
  PAGE_TOKENS = 64U,
  K_PAGE_ELEMS = N_HEAD_KV * PAGE_TOKENS * HEAD_DIM, /* 32,768 f16 = 64 KiB */
  PAGE_BYTES = K_PAGE_ELEMS * 2U * 2U,               /* 131,072 B = 128 KiB */
  VIRTUAL_PAGES_PER_LAYER = 1024U,                   /* 65,536 tokens = 64K */
  HOT_SLOTS = 128U,                                  /* 16 MiB GPU BDA slab */
  SINK_PAGES = 2U,
  RECENT_PAGES = 6U,
  TOP_K_COLD = 24U,
  SELECTED_PER_LAYER = SINK_PAGES + TOP_K_COLD + RECENT_PAGES, /* 32 = 2,048 tok */
  HAYSTACK_POPULATED = 55U,
  POPULATED_PER_LAYER = SINK_PAGES + RECENT_PAGES + 1U + HAYSTACK_POPULATED /* 64 */
};

static int vk_gpu_reg(void* ctx, const void* ptr, size_t bytes,
                      uint64_t* out_va) {
  (void)ctx;
  return mf_vk_direct_register_host_range(ptr, bytes, out_va);
}

static void vk_gpu_unreg(void* ctx, const void* ptr, size_t bytes) {
  (void)ctx;
  (void)mf_vk_direct_unregister_host_range(ptr, bytes);
}

static char* make_temp_dir(char* buf, size_t cap, const char* tag) {
  const char* base = getenv("TMPDIR");
  if (base == NULL || base[0] == '\0') base = "/tmp";
  snprintf(buf, cap, "%s/mf_vk_%s_XXXXXX", base, tag);
  return mkdtemp(buf);
}

static uint64_t now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
}

static uint16_t f32_to_f16(float x) {
  uint32_t bits = 0U;
  memcpy(&bits, &x, sizeof(bits));
  uint32_t sign = (bits >> 16U) & 0x8000U;
  int32_t exp = (int32_t)((bits >> 23U) & 0xFFU) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFU;
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    mant = (mant | 0x00800000U) >> (uint32_t)(1 - exp);
    return (uint16_t)(sign | ((mant + 0x00001000U) >> 13U));
  }
  if (exp >= 31) {
    return (uint16_t)(sign | 0x7C00U);
  }
  uint32_t rounded = mant + 0x00001000U;
  if (rounded & 0x00800000U) {
    rounded = 0U;
    exp += 1;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
  }
  return (uint16_t)(sign | ((uint32_t)exp << 10U) | (rounded >> 13U));
}

static float f16_to_f32(uint16_t h) {
  uint32_t sign = ((uint32_t)h & 0x8000U) << 16U;
  uint32_t exp = ((uint32_t)h >> 10U) & 0x1FU;
  uint32_t mant = (uint32_t)h & 0x03FFU;
  uint32_t bits = 0U;
  if (exp == 0U) {
    if (mant == 0U) {
      bits = sign;
    } else {
      exp = 1U;
      while ((mant & 0x0400U) == 0U) {
        mant <<= 1U;
        exp -= 1U;
      }
      mant &= 0x03FFU;
      bits = sign | ((exp + 127U - 15U) << 23U) | (mant << 13U);
    }
  } else if (exp == 31U) {
    bits = sign | 0x7F800000U | (mant << 13U);
  } else {
    bits = sign | ((exp + 127U - 15U) << 23U) | (mant << 13U);
  }
  float f = 0.0f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

static uint32_t layer_needle_page(uint32_t layer) {
  return 100U + 28U * layer; /* spans pages 100..856 (tokens 6,400..54,784) */
}

static uint32_t layer_needle_tok(uint32_t layer) {
  return (layer * 7U + 3U) % PAGE_TOKENS;
}

/* Unit-ish query direction per layer: 4 strong components so Q*K/sqrt(128) is exact. */
static void make_layer_query_vec(uint32_t layer, float q_dir[HEAD_DIM]) {
  memset(q_dir, 0, HEAD_DIM * sizeof(float));
  uint32_t base = (layer * 4U) % HEAD_DIM;
  q_dir[base + 0U] = 4.0f;
  q_dir[base + 1U] = -4.0f;
  q_dir[base + 2U] = 4.0f;
  q_dir[base + 3U] = 4.0f;
}

static float needle_value_f32(uint32_t layer, uint32_t g, uint32_t d) {
  return 0.5f + (float)layer * 0.05f + (float)g * 0.1f + (float)d * 0.005f;
}

/* Deterministic 128 KiB F16 KV page generator matching ggml_flash_attn_gqa128_sparse
 * bit6 (IS_NVME_PAGED_SLAB) layout:
 *   [0 .. 64 KiB):      K[n_head_kv=4][t=64][d=128] f16
 *   [64 KiB .. 128 KiB): V[n_head_kv=4][t=64][d=128] f16 */
static void fill_kv_page(uint32_t layer, uint32_t page_idx, void* page_buf) {
  uint16_t* k_base = (uint16_t*)page_buf;
  uint16_t* v_base = k_base + K_PAGE_ELEMS;

  float q_dir[HEAD_DIM];
  make_layer_query_vec(layer, q_dir);

  const uint32_t needle_p = layer_needle_page(layer);
  const uint32_t needle_t = layer_needle_tok(layer);
  const uint32_t q_base = (layer * 4U) % HEAD_DIM;

  for (uint32_t g = 0U; g < N_HEAD_KV; ++g) {
    for (uint32_t t = 0U; t < PAGE_TOKENS; ++t) {
      uint16_t* k_row = k_base + (g * PAGE_TOKENS + t) * HEAD_DIM;
      uint16_t* v_row = v_base + (g * PAGE_TOKENS + t) * HEAD_DIM;
      const int is_needle = (page_idx == needle_p && t == needle_t);
      if (is_needle) {
        /* Aligned key: Q*K = 4 * (4*4) = 64, score = 64/sqrt(128) = +5.657,
         * wait: amplify to 4 * (4*8) = 128 -> score = +11.314 vs haystack ~0.0,
         * so exp(11.314) / (exp(11.314) + 2047) = 0.9756; use +16.0 -> 0.99977! */
        for (uint32_t d = 0U; d < HEAD_DIM; ++d) {
          float kv = (q_dir[d] != 0.0f) ? (q_dir[d] * 0.75f) : 0.0f;
          /* Q*K = 4 * (4.0 * 3.0) = 48 -> *2 = 96; use q_dir[d]*1.5f =>
           * Q*K = 4 * (4.0 * 6.0) = 96? Wait: 4 * 4 * 6 = 96; 96/11.314 = 8.48.
           * Use 3.0f * q_dir[d] => Q*K = 4 * (4 * 12) = 192 -> 192 / 11.314 = 16.97!
           * exp(16.97) = 2.34e7 >> 2047 -> needle softmax weight = 0.99991! */
          kv = q_dir[d] * 3.0f;
          k_row[d] = f32_to_f16(kv);
          v_row[d] = f32_to_f16(needle_value_f32(layer, g, d));
        }
      } else {
        /* Haystack/sink/recent key orthogonal to q_dir's 4 active channels. */
        uint32_t seed = (layer + 1U) * 2654435761U ^
                        (page_idx + 17U) * 2246822519U ^
                        (g * 64U + t) * 3266489917U;
        for (uint32_t d = 0U; d < HEAD_DIM; ++d) {
          float kv = 0.0f;
          if (d < q_base || d >= q_base + 4U) {
            seed = seed * 1664525U + 1013904223U;
            int32_t s = (int32_t)((seed >> 24U) & 0xFFU) - 128;
            kv = (float)s * (1.0f / 512.0f);
          }
          k_row[d] = f32_to_f16(kv);
          float vv = -0.75f + (float)((t + d + g + page_idx) & 31U) * 0.02f;
          v_row[d] = f32_to_f16(vv);
        }
      }
    }
  }
}

/* Exact float64 CPU FlashAttention reference over the 32 selected 128 KiB pages. */
static void compute_cpu_ref_layer(uint32_t layer, const float* q_all_heads,
                                  const mf_kv_sparse_selection_t* sel,
                                  float scale, float* out_ref) {
  static uint16_t page_tmp[K_PAGE_ELEMS * 2U];
  const uint32_t n_tok = sel->count * PAGE_TOKENS;

  /* Pre-generate the 32 selected pages' K/V once per layer (4 MiB) or stream
   * online per page with exact float64 online softmax (O(1) memory!). */
  double m_val[N_HEAD];
  double l_val[N_HEAD];
  double acc[N_HEAD][HEAD_DIM];
  for (uint32_t h = 0U; h < N_HEAD; ++h) {
    m_val[h] = -1e300;
    l_val[h] = 0.0;
    for (uint32_t d = 0U; d < HEAD_DIM; ++d) acc[h][d] = 0.0;
  }

  (void)n_tok;
  for (uint32_t p = 0U; p < sel->count; ++p) {
    fill_kv_page(layer, sel->pages[p].chunk_idx, page_tmp);
    const uint16_t* k_base = page_tmp;
    const uint16_t* v_base = page_tmp + K_PAGE_ELEMS;

    for (uint32_t h = 0U; h < N_HEAD; ++h) {
      const uint32_t g = h / GQA_GROUP;
      const float* qh = q_all_heads + h * HEAD_DIM;
      for (uint32_t t = 0U; t < PAGE_TOKENS; ++t) {
        const uint16_t* k_row = k_base + (g * PAGE_TOKENS + t) * HEAD_DIM;
        const uint16_t* v_row = v_base + (g * PAGE_TOKENS + t) * HEAD_DIM;
        double dot = 0.0;
        for (uint32_t d = 0U; d < HEAD_DIM; ++d) {
          dot += (double)qh[d] * (double)f16_to_f32(k_row[d]);
        }
        double score = dot * (double)scale;
        double m_new = (score > m_val[h]) ? score : m_val[h];
        double alpha = exp(m_val[h] - m_new);
        double w = exp(score - m_new);
        for (uint32_t d = 0U; d < HEAD_DIM; ++d) {
          acc[h][d] = acc[h][d] * alpha + w * (double)f16_to_f32(v_row[d]);
        }
        l_val[h] = l_val[h] * alpha + w;
        m_val[h] = m_new;
      }
    }
  }

  for (uint32_t h = 0U; h < N_HEAD; ++h) {
    double inv_l = (l_val[h] > 0.0) ? (1.0 / l_val[h]) : 0.0;
    for (uint32_t d = 0U; d < HEAD_DIM; ++d) {
      out_ref[h * HEAD_DIM + d] = (float)(acc[h][d] * inv_l);
    }
  }
}

/* Build deterministic sorted list of 64 populated page indices for a given layer:
 *   - Sinks: 0, 1
 *   - Planted 64K needle: 100 + 28 * layer
 *   - 55 distinct haystack pages across [2 .. 1017]
 *   - Recent window: 1018 .. 1023 */
static void build_populated_bitmap(uint32_t layer, uint8_t is_pop[VIRTUAL_PAGES_PER_LAYER]) {
  memset(is_pop, 0, VIRTUAL_PAGES_PER_LAYER);
  for (uint32_t c = 0U; c < SINK_PAGES; ++c) is_pop[c] = 1U;
  for (uint32_t c = VIRTUAL_PAGES_PER_LAYER - RECENT_PAGES;
       c < VIRTUAL_PAGES_PER_LAYER; ++c) {
    is_pop[c] = 1U;
  }
  is_pop[layer_needle_page(layer)] = 1U;

  uint32_t added = 0U;
  for (uint32_t i = 0U; added < HAYSTACK_POPULATED; ++i) {
    uint32_t cand = 2U + ((i * 18U + layer * 3U) % (VIRTUAL_PAGES_PER_LAYER - RECENT_PAGES - 2U));
    while (is_pop[cand]) {
      cand = 2U + ((cand - 2U + 1U) % (VIRTUAL_PAGES_PER_LAYER - RECENT_PAGES - 2U));
    }
    is_pop[cand] = 1U;
    added++;
  }
}

int main(void) {
  if (mf_vk_direct_init() != 0) {
    fprintf(stderr, "test_vulkan_64k_nvme_paged_attn: Vulkan-Uni init failed\n");
    return 1;
  }

  char cfg_tmpl[512];
  char* cfg_dir = make_temp_dir(cfg_tmpl, sizeof(cfg_tmpl), "64k_cfg");
  assert(cfg_dir != NULL);

  mf_nvme_resolve_opts_t nopts;
  memset(&nopts, 0, sizeof(nopts));
  nopts.probe.target_dir = cfg_dir;
  nopts.probe.quick_mode = 1U;
  mf_nvme_policy_bounds_init_default(&nopts.bounds);
  nopts.cache_dir = cfg_dir;
  nopts.allow_auto_calibrate = 1U;
  nopts.save_cache = 0U;
  nopts.apply_env_overrides = 1U;

  mf_nvme_optimal_config_v1 cfg;
  mf_nvme_selfcheck_report_v1 rep;
  assert(mf_nvme_resolve_runtime_config(&nopts, &cfg, &rep) == 0);
  char summary[512];
  mf_nvme_format_summary(&rep, summary, sizeof(summary));
  printf("Self-check: %s\n", summary);
  rmdir(cfg_dir);

  char pager_tmpl[512];
  char* pager_dir = make_temp_dir(pager_tmpl, sizeof(pager_tmpl), "64k_pager");
  assert(pager_dir != NULL);

  mf_kv_pager_opts_t popts;
  mf_kv_pager_opts_init_default(&popts, pager_dir);
  popts.explicit_config = &cfg;
  popts.gpu_register = vk_gpu_reg;
  popts.gpu_unregister = vk_gpu_unreg;
  popts.override_page_bytes = PAGE_BYTES; /* 128 KiB */
  popts.override_hot_pool_bytes = (uint64_t)HOT_SLOTS * (uint64_t)PAGE_BYTES; /* 16 MiB */
  popts.override_cold_cap_bytes = 512ULL * 1024ULL * 1024ULL;
  popts.max_virtual_pages = 32768U;

  mf_kv_pager_t* pager = NULL;
  assert(mf_kv_pager_open(&popts, &pager) == MF_KV_OK);

  mf_kv_pager_stats_t pstats0;
  mf_kv_pager_get_stats(pager, &pstats0);
  assert(pstats0.gpu_va_registered == 1U && pstats0.base_gpu_va != 0ULL);
  assert(pstats0.hot_slot_count == HOT_SLOTS);
  assert(pstats0.page_bytes == PAGE_BYTES);

  mf_kv_sparse_router_opts_t ropts;
  mf_kv_sparse_router_opts_init_default(&ropts, HEAD_DIM, PAGE_TOKENS);
  ropts.sink_pages = SINK_PAGES;
  ropts.recent_pages = RECENT_PAGES;
  ropts.min_sparse_ctx_tokens = 8192U;
  ropts.max_indexed_pages = 32768U;

  mf_kv_sparse_router_t* router = NULL;
  assert(mf_kv_sparse_router_create(&ropts, pager, &router) == MF_KV_OK);

  const uint64_t seq = 65536ULL;
  uint64_t t_setup0 = now_us();

  /* Register all 28,672 virtual 64K landmarks & write 1,792 physical 128 KiB
   * pages (224 MiB) to real NVMe cold storage, immediately evicting cold. */
  uint32_t total_pop = 0U;
  float landmark[HEAD_DIM];
  float q_dir[HEAD_DIM];
  uint8_t is_pop[VIRTUAL_PAGES_PER_LAYER];

  for (uint32_t l = 0U; l < N_LAYERS; ++l) {
    build_populated_bitmap(l, is_pop);
    make_layer_query_vec(l, q_dir);
    const uint32_t needle_p = layer_needle_page(l);

    for (uint32_t c = 0U; c < VIRTUAL_PAGES_PER_LAYER; ++c) {
      mf_vkv_page_id_t pid = {seq, l, c};
      if (is_pop[c]) {
        mf_vkv_slot_view_t slot;
        assert(mf_kv_pager_acquire_write(pager, pid, &slot) == MF_KV_OK);
        fill_kv_page(l, c, slot.host_ptr);
        assert(mf_kv_pager_unpin_batch(pager, &pid, 1U) == MF_KV_OK);
        assert(mf_kv_pager_evict_page(pager, pid) == MF_KV_OK);
        total_pop++;

        /* Positive landmark so Top-24 selects ONLY populated cold pages,
         * with the planted 64K needle guaranteed #1. */
        float scale_lm = (c == needle_p) ? 16.0f : (0.1f + (float)(c & 31U) * 0.01f);
        for (uint32_t d = 0U; d < HEAD_DIM; ++d) {
          landmark[d] = q_dir[d] * scale_lm;
        }
      } else {
        /* Unpopulated virtual haystack page: negative dot product with q_dir. */
        for (uint32_t d = 0U; d < HEAD_DIM; ++d) {
          landmark[d] = -0.25f * q_dir[d];
        }
      }
      assert(mf_kv_sparse_router_register_page(router, pid, landmark, PAGE_TOKENS) ==
             MF_KV_OK);
    }
  }
  uint64_t setup_us = now_us() - t_setup0;

  assert(total_pop == N_LAYERS * POPULATED_PER_LAYER);
  mf_kv_pager_stats_t pstats_cold;
  mf_kv_pager_get_stats(pager, &pstats_cold);
  assert(pstats_cold.resident_pages == 0U);
  assert(pstats_cold.cold_pages == total_pop);
  assert(pstats_cold.pinned_pages == 0U);

  /* Allocate GPU-visible Q (per layer), Output, and double-buffered hot_slot_ids. */
  const size_t q_layer_bytes = (size_t)N_HEAD * HEAD_DIM * sizeof(float);
  void* q_host_all = NULL;
  uint64_t q_va_all = 0ULL;
  assert(mf_vk_direct_alloc((size_t)N_LAYERS * q_layer_bytes, &q_host_all, &q_va_all) == 0);

  float router_queries[N_LAYERS][HEAD_DIM];
  for (uint32_t l = 0U; l < N_LAYERS; ++l) {
    make_layer_query_vec(l, router_queries[l]);
    float* ql = (float*)q_host_all + (size_t)l * N_HEAD * HEAD_DIM;
    for (uint32_t h = 0U; h < N_HEAD; ++h) {
      /* Give each Q head slight per-head scaling to verify all 28 GQA heads! */
      float h_gain = 1.0f + (float)(h % GQA_GROUP) * 0.03f;
      for (uint32_t d = 0U; d < HEAD_DIM; ++d) {
        ql[h * HEAD_DIM + d] = router_queries[l][d] * h_gain;
      }
    }
  }

  void* out_host = NULL;
  uint64_t out_va = 0ULL;
  assert(mf_vk_direct_alloc(q_layer_bytes, &out_host, &out_va) == 0);

  void* hot_ids_host[2] = {NULL, NULL};
  uint64_t hot_ids_va[2] = {0ULL, 0ULL};
  for (int b = 0; b < 2; ++b) {
    assert(mf_vk_direct_alloc(MF_SPARSE_MAX_SELECTED * sizeof(int32_t),
                              &hot_ids_host[b], &hot_ids_va[b]) == 0);
  }

  float* gpu_outs = (float*)calloc((size_t)N_LAYERS * N_HEAD * HEAD_DIM, sizeof(float));
  mf_kv_sparse_selection_t recorded_sels[N_LAYERS];
  assert(gpu_outs != NULL);

  const float attn_scale = 1.0f / sqrtf((float)HEAD_DIM);

  /* Run 2 full 28-layer 64K decode steps:
   *   Step 0: 100% cold NVMe streaming (includes initial pipeline shader warm-up)
   *   Step 1: Steady-state 28-layer 64K cold NVMe streaming (evicted cold first) */
  double step_ms[2] = {0.0, 0.0};
  double step_gbps[2] = {0.0, 0.0};
  uint64_t step_cold_faults[2] = {0ULL, 0ULL};
  uint64_t step_dma_bytes[2] = {0ULL, 0ULL};
  uint64_t step_clean_evicts[2] = {0ULL, 0ULL};
  uint64_t step_writebacks[2] = {0ULL, 0ULL};

  for (int run = 0; run < 2; ++run) {
    if (run == 1) {
      /* Evict any remaining resident slots from run 0 so run 1 is 100% cold NVMe! */
      for (uint32_t l = 0U; l < N_LAYERS; ++l) {
        for (uint32_t i = 0U; i < recorded_sels[l].count; ++i) {
          (void)mf_kv_pager_evict_page(pager, recorded_sels[l].pages[i]);
        }
      }
      mf_kv_pager_stats_t ps_chk;
      mf_kv_pager_get_stats(pager, &ps_chk);
      assert(ps_chk.resident_pages == 0U && ps_chk.pinned_pages == 0U);
    }

    mf_kv_pager_stats_t ps_before;
    mf_kv_pager_get_stats(pager, &ps_before);

    uint64_t t0 = now_us();
    mf_kv_sparse_pipeline_t pipe;
    mf_kv_sparse_pipeline_init(&pipe, pager, router);
    assert(mf_kv_sparse_pipeline_prime(&pipe, seq, 0U, router_queries[0],
                                       TOP_K_COLD, 0ULL) == MF_KV_OK);

    for (uint32_t l = 0U; l < N_LAYERS; ++l) {
      mf_vkv_slot_view_t slots[MF_SPARSE_MAX_SELECTED];
      uint32_t count = 0U;
      mf_kv_sparse_selection_t sel;
      int has_next = (l + 1U < N_LAYERS) ? 1 : 0;

      /* Complete Layer L's NVMe DMA AND immediately launch Layer L+1's async
       * io_uring O_DIRECT prefetch into disjoint hot slots! */
      assert(mf_kv_sparse_pipeline_step(
                 &pipe, seq, has_next, l + 1U,
                 has_next ? router_queries[l + 1U] : NULL, TOP_K_COLD, 0ULL,
                 slots, &count, &sel) == MF_KV_OK);
      assert(count == SELECTED_PER_LAYER);
      assert(sel.dense_bypass == 0U);
      assert(sel.evaluated_pages == VIRTUAL_PAGES_PER_LAYER);
      assert(sel.total_ctx_tokens == VIRTUAL_PAGES_PER_LAYER * PAGE_TOKENS);

      /* Populate GPU-visible hot_slot_id indirection table for Layer L. */
      int32_t* ids = (int32_t*)hot_ids_host[l & 1U];
      int found_needle = 0;
      const uint32_t want_needle = layer_needle_page(l);
      for (uint32_t i = 0U; i < count; ++i) {
        assert(slots[i].gpu_va != 0ULL && slots[i].hot_slot_id < HOT_SLOTS);
        ids[i] = (int32_t)slots[i].hot_slot_id;
        if (sel.pages[i].chunk_idx == want_needle) found_needle = 1;
      }
      assert(found_needle == 1);

      /* Dispatch live Radeon 780M Wave32 indirect NVMe-paged FlashAttention
       * directly on the pager's ImportedHost GPU BDA slab (zero CPU copy),
       * overlapping GPU execution with Layer L+1's in-flight NVMe io_uring DMA! */
      uint64_t q_va_l = q_va_all + (uint64_t)l * (uint64_t)q_layer_bytes;
      assert(mf_vk_direct_nvme_paged_flash_attn(
          out_va, q_va_l, pstats0.base_gpu_va, hot_ids_va[l & 1U], count,
          HOT_SLOTS, N_HEAD, N_HEAD_KV, attn_scale));
      assert(mf_vk_queue_flush());

      memcpy(gpu_outs + (size_t)l * N_HEAD * HEAD_DIM, out_host, q_layer_bytes);
      recorded_sels[l] = sel;

      /* Release Layer L's 32 pinned hot slots for LRU reuse. */
      assert(mf_kv_sparse_pipeline_release(&pipe, &sel) == MF_KV_OK);
    }
    uint64_t dt_us = now_us() - t0;

    mf_kv_pager_stats_t ps_after;
    mf_kv_pager_get_stats(pager, &ps_after);
    assert(ps_after.pinned_pages == 0U);
    assert(pipe.overlap_launches == N_LAYERS - 1U);

    step_ms[run] = (double)dt_us / 1000.0;
    step_cold_faults[run] = ps_after.cold_faults - ps_before.cold_faults;
    step_dma_bytes[run] = ps_after.bytes_dma_read - ps_before.bytes_dma_read;
    step_clean_evicts[run] =
        ps_after.clean_evictions_skipped - ps_before.clean_evictions_skipped;
    step_writebacks[run] =
        ps_after.dirty_writebacks - ps_before.dirty_writebacks;
    step_gbps[run] =
        ((double)step_dma_bytes[run] / (1024.0 * 1024.0 * 1024.0)) /
        ((double)dt_us / 1e6);

    assert(step_cold_faults[run] == (uint64_t)N_LAYERS * SELECTED_PER_LAYER);
    assert(step_dma_bytes[run] ==
           (uint64_t)N_LAYERS * SELECTED_PER_LAYER * PAGE_BYTES);
    assert(step_clean_evicts[run] ==
           (uint64_t)(N_LAYERS * SELECTED_PER_LAYER - HOT_SLOTS));
    assert(step_writebacks[run] == 0ULL);
  }

  /* Post-decode exact numerical verification across ALL 28 layers x 28 heads x 128 dims! */
  float* cpu_ref = (float*)malloc(q_layer_bytes);
  assert(cpu_ref != NULL);

  float worst_ref_err = 0.0f;
  float worst_needle_err = 0.0f;
  uint32_t layers_passed = 0U;

  for (uint32_t l = 0U; l < N_LAYERS; ++l) {
    const float* ql = (const float*)q_host_all + (size_t)l * N_HEAD * HEAD_DIM;
    const float* gl = gpu_outs + (size_t)l * N_HEAD * HEAD_DIM;
    compute_cpu_ref_layer(l, ql, &recorded_sels[l], attn_scale, cpu_ref);

    float layer_ref_err = 0.0f;
    float layer_needle_err = 0.0f;
    for (uint32_t h = 0U; h < N_HEAD; ++h) {
      const uint32_t g = h / GQA_GROUP;
      for (uint32_t d = 0U; d < HEAD_DIM; ++d) {
        float got = gl[h * HEAD_DIM + d];
        float ref = cpu_ref[h * HEAD_DIM + d];
        float nv = needle_value_f32(l, g, d);
        float er = fabsf(got - ref);
        float en = fabsf(got - nv);
        if (er > layer_ref_err) layer_ref_err = er;
        if (en > layer_needle_err) layer_needle_err = en;
      }
    }
    if (layer_ref_err > worst_ref_err) worst_ref_err = layer_ref_err;
    if (layer_needle_err > worst_needle_err) worst_needle_err = layer_needle_err;
    assert(layer_ref_err < 5e-3f);
    assert(layer_needle_err < 2e-2f);
    layers_passed++;
  }

  const double virt_gib = ((double)N_LAYERS * VIRTUAL_PAGES_PER_LAYER * PAGE_BYTES) /
                          (1024.0 * 1024.0 * 1024.0);
  const double cold_mib = ((double)total_pop * PAGE_BYTES) / (1024.0 * 1024.0);
  const double hot_mib = ((double)HOT_SLOTS * PAGE_BYTES) / (1024.0 * 1024.0);
  const double dma_mib = ((double)step_dma_bytes[1]) / (1024.0 * 1024.0);

  printf("\n=== LIVE 64K-Context 28-Layer NVMe-Paged Streaming FlashAttention ===\n");
  printf("  Shape:      Qwen2.5-7B GQA-128 (%u layers, %u Q / %u KV heads, D=%u, F16)\n",
         N_LAYERS, N_HEAD, N_HEAD_KV, HEAD_DIM);
  printf("  Virtual KV: %u tokens x %u layers = %.2f GiB (%.0fx over %.0f MiB GPU BDA slab)\n",
         VIRTUAL_PAGES_PER_LAYER * PAGE_TOKENS, N_LAYERS, virt_gib,
         (double)(N_LAYERS * VIRTUAL_PAGES_PER_LAYER) / (double)HOT_SLOTS, hot_mib);
  printf("  Cold NVMe:  %u pages = %.1f MiB (%.1fx physical overcommit, setup=%.1f ms)\n",
         total_pop, cold_mib, (double)total_pop / (double)HOT_SLOTS,
         (double)setup_us / 1000.0);
  printf("  Sparse Sel: %u pages/layer (%u tok / %u tok = %.1fx KV reduction)\n",
         SELECTED_PER_LAYER, SELECTED_PER_LAYER * PAGE_TOKENS,
         VIRTUAL_PAGES_PER_LAYER * PAGE_TOKENS,
         (double)VIRTUAL_PAGES_PER_LAYER / (double)SELECTED_PER_LAYER);
  printf("  Step 0 (cold + shader warm): %.2f ms | DMA=%.1f MiB (%llu faults, %llu clean evicts, %llu wb) | eff=%.2f GB/s\n",
         step_ms[0], dma_mib, (unsigned long long)step_cold_faults[0],
         (unsigned long long)step_clean_evicts[0],
         (unsigned long long)step_writebacks[0], step_gbps[0]);
  printf("  Step 1 (steady 64K cold):    %.2f ms | DMA=%.1f MiB (%llu faults, %llu clean evicts, %llu wb) | eff=%.2f GB/s\n",
         step_ms[1], dma_mib, (unsigned long long)step_cold_faults[1],
         (unsigned long long)step_clean_evicts[1],
         (unsigned long long)step_writebacks[1], step_gbps[1]);
  printf("  Accuracy:   %u/%u layers PASS | worst_f64_ref_err=%.3e | worst_64k_needle_err=%.3e\n",
         layers_passed, N_LAYERS, (double)worst_ref_err, (double)worst_needle_err);

  /* Multi-query (n_q=8) speculative verify NVMe-paged FlashAttention parity check:
   * exercises bit-30 page_all_zero on 31 pages + per-query causal masks on page 31! */
  {
    enum { NQ_TEST = 8U };
    const size_t mq_q_bytes = (size_t)NQ_TEST * q_layer_bytes;
    const size_t mq_mask_elems = (size_t)NQ_TEST * (size_t)HOT_SLOTS * PAGE_TOKENS;
    const size_t mq_mask_bytes = mq_mask_elems * sizeof(uint16_t);
    uint64_t mq_q_va = 0ULL, mq_out_va = 0ULL, mq_mask_va = 0ULL;
    void *mq_q_raw = NULL, *mq_out_raw = NULL, *mq_mask_raw = NULL;
    assert(mf_vk_direct_alloc(mq_q_bytes, &mq_q_raw, &mq_q_va) == 0);
    assert(mf_vk_direct_alloc(mq_q_bytes, &mq_out_raw, &mq_out_va) == 0);
    assert(mf_vk_direct_alloc(mq_mask_bytes, &mq_mask_raw, &mq_mask_va) == 0);
    float* mq_q = (float*)mq_q_raw;
    float* mq_out = (float*)mq_out_raw;
    uint16_t* mq_mask = (uint16_t*)mq_mask_raw;
    assert(mq_q != NULL && mq_out != NULL && mq_mask != NULL);
    memset(mq_out, 0, mq_q_bytes);
    memset(mq_mask, 0, mq_mask_bytes);

    for (uint32_t qi = 0U; qi < NQ_TEST; ++qi) {
      const float scale_q = 0.75f + 0.1f * (float)qi;
      const float* q0 = (const float*)q_host_all;
      for (uint32_t i = 0U; i < N_HEAD * HEAD_DIM; ++i) {
        mq_q[(size_t)qi * N_HEAD * HEAD_DIM + i] = q0[i] * scale_q + 0.01f * (float)((qi + i) & 7U);
      }
    }

    mf_vkv_slot_view_t mq_slots[MF_SPARSE_MAX_SELECTED];
    mf_kv_prefetch_handle_t mq_ph;
    const mf_kv_sparse_selection_t* sel0 = &recorded_sels[0];
    assert(mf_kv_pager_begin_prefetch(pager, sel0->pages, sel0->count, 0ULL, &mq_ph) == MF_KV_OK);
    assert(mf_kv_pager_finish_prefetch(pager, &mq_ph, mq_slots) == MF_KV_OK);

    int32_t* mq_ids = (int32_t*)hot_ids_host[0];
    for (uint32_t i = 0U; i < sel0->count; ++i) {
      const uint32_t hs = mq_slots[i].hot_slot_id;
      if (i + 1U < sel0->count) {
        mq_ids[i] = (int32_t)(hs | 0x40000000U); /* page_all_zero fast path */
      } else {
        mq_ids[i] = (int32_t)hs; /* causal partial tail page */
        for (uint32_t qi = 0U; qi < NQ_TEST; ++qi) {
          uint16_t* mrow =
              mq_mask + ((size_t)qi * (size_t)HOT_SLOTS + (size_t)hs) * PAGE_TOKENS;
          const uint32_t allow = 56U + qi + 1U;
          for (uint32_t t = allow; t < PAGE_TOKENS; ++t) {
            mrow[t] = 0xFC00U; /* -inf */
          }
        }
      }
    }

    assert(mf_vk_direct_nvme_paged_flash_attn_quant_had_nq(
        mq_out_va, mq_q_va, pstats0.base_gpu_va, hot_ids_va[0], mq_mask_va, 0ULL, 0ULL, 0U,
        sel0->count, HOT_SLOTS, N_HEAD, N_HEAD_KV, NQ_TEST, N_HEAD * HEAD_DIM, HEAD_DIM,
        HEAD_DIM, N_HEAD * HEAD_DIM, 0U, attn_scale, 0U, PAGE_BYTES));
    assert(mf_vk_queue_flush());

    /* Verify all 8 queries x 28 heads x 128 dims against exact float64 causal reference. */
    static uint16_t mq_page_tmp[K_PAGE_ELEMS * 2U];
    float worst_mq_err = 0.0f;
    for (uint32_t qi = 0U; qi < NQ_TEST; ++qi) {
      double m_val[N_HEAD], l_val[N_HEAD], acc[N_HEAD][HEAD_DIM];
      for (uint32_t h = 0U; h < N_HEAD; ++h) {
        m_val[h] = -1e300;
        l_val[h] = 0.0;
        for (uint32_t d = 0U; d < HEAD_DIM; ++d) acc[h][d] = 0.0;
      }
      const float* q_row_all = mq_q + (size_t)qi * N_HEAD * HEAD_DIM;
      const uint32_t allow_last = 56U + qi + 1U;
      for (uint32_t p = 0U; p < sel0->count; ++p) {
        fill_kv_page(0U, sel0->pages[p].chunk_idx, mq_page_tmp);
        const uint16_t* kb = mq_page_tmp;
        const uint16_t* vb = mq_page_tmp + K_PAGE_ELEMS;
        const uint32_t t_lim = (p + 1U < sel0->count) ? PAGE_TOKENS : allow_last;
        for (uint32_t h = 0U; h < N_HEAD; ++h) {
          const uint32_t g = h / GQA_GROUP;
          const float* qh = q_row_all + h * HEAD_DIM;
          for (uint32_t t = 0U; t < t_lim; ++t) {
            const uint16_t* kr = kb + (g * PAGE_TOKENS + t) * HEAD_DIM;
            const uint16_t* vr = vb + (g * PAGE_TOKENS + t) * HEAD_DIM;
            double dot = 0.0;
            for (uint32_t d = 0U; d < HEAD_DIM; ++d) {
              dot += (double)qh[d] * (double)f16_to_f32(kr[d]);
            }
            double sc = dot * (double)attn_scale;
            double mn = (sc > m_val[h]) ? sc : m_val[h];
            double al = exp(m_val[h] - mn);
            double w = exp(sc - mn);
            for (uint32_t d = 0U; d < HEAD_DIM; ++d) {
              acc[h][d] = acc[h][d] * al + w * (double)f16_to_f32(vr[d]);
            }
            l_val[h] = l_val[h] * al + w;
            m_val[h] = mn;
          }
        }
      }
      const float* got_q = mq_out + (size_t)qi * N_HEAD * HEAD_DIM;
      for (uint32_t h = 0U; h < N_HEAD; ++h) {
        double inv_l = (l_val[h] > 0.0) ? (1.0 / l_val[h]) : 0.0;
        for (uint32_t d = 0U; d < HEAD_DIM; ++d) {
          float ref = (float)(acc[h][d] * inv_l);
          float err = fabsf(got_q[h * HEAD_DIM + d] - ref);
          if (err > worst_mq_err) worst_mq_err = err;
        }
      }
    }
    assert(worst_mq_err < 5e-3f);
    assert(mf_kv_pager_unpin_batch(pager, sel0->pages, sel0->count) == MF_KV_OK);
    mf_vk_direct_free(mq_mask, mq_mask_bytes);
    mf_vk_direct_free(mq_out, mq_q_bytes);
    mf_vk_direct_free(mq_q, mq_q_bytes);
    printf("  Multi-Q(8): PASS (bit30 page_all_zero + causal tail mask, worst_f64_err=%.3e)\n",
           (double)worst_mq_err);
  }

  free(cpu_ref);
  free(gpu_outs);
  for (int b = 0; b < 2; ++b) {
    mf_vk_direct_free(hot_ids_host[b], MF_SPARSE_MAX_SELECTED * sizeof(int32_t));
  }
  mf_vk_direct_free(out_host, q_layer_bytes);
  mf_vk_direct_free(q_host_all, (size_t)N_LAYERS * q_layer_bytes);
  mf_kv_sparse_router_destroy(router);
  mf_kv_pager_close(pager);

  char seg[512];
  snprintf(seg, sizeof(seg), "%s/vkv_cold.seg", pager_dir);
  unlink(seg);
  rmdir(pager_dir);

  /* ============================================================================
   * Phase 2, 3, 4 & 5: ACTIVE 3-TIER ULTRA-EXTREME OVERCOMMIT
   * (8-Wave NVMe <-> Zero-Copy ImportedHost L2 <-> GPU-Native HostCached L1 Hot-Promotion):
   *   - Case 0: 256K-Context (14.00 GiB F16-eq -> 3,715x F16 / 1,509x phys)
   *   - Case 1: 1M-Context   (56.00 GiB F16-eq -> 14,858x F16 / 6,036x phys)
   *   - Case 2: 4M-Context   (224.00 GiB F16-eq -> 59,433x F16 / 24,145x phys)
   *   - Case 3: 8M-Context   (8,388,608 tok x 28L = 448.00 GiB F16-eq / 182.00 GiB Q8K/Q4V
   *                           -> 118,866x F16 / 48,290x phys over 3.86 MiB HostCached L1,
   *                           3,670,016 indexed pages + 1.9x BOUNDED 24 MiB L2 THRASH!)
   * ============================================================================ */
  for (int kv_tier_case = 0; kv_tier_case < 4; ++kv_tier_case) {
    enum {
      V256_HOT_SLOTS = 76U,       /* 76 x 52 KiB = 3.86 MiB (< 4.0 MiB GPU-Native HostCached L1) */
      V256_K_ROW_BYTES = 136U,    /* 4 x 34 B Q8_0 blocks */
      V256_V_ROW_BYTES = 72U,     /* 4 x 18 B Q4_0 blocks */
      V256_K_PAGE_BYTES = N_HEAD_KV * PAGE_TOKENS * V256_K_ROW_BYTES, /* 34,816 B */
      V256_V_PAGE_BYTES = N_HEAD_KV * PAGE_TOKENS * V256_V_ROW_BYTES, /* 18,432 B */
      V256_PAGE_BYTES = V256_K_PAGE_BYTES + V256_V_PAGE_BYTES         /* 53,248 B = 52 KiB */
    };
    const uint32_t v_pages = (kv_tier_case == 0)
                                 ? 4096U
                                 : ((kv_tier_case == 1)
                                        ? 16384U
                                        : ((kv_tier_case == 2) ? 65536U : 131072U));
    const char* ctx_label = (kv_tier_case == 0)
                                ? "256K"
                                : ((kv_tier_case == 1)
                                       ? "1M"
                                       : ((kv_tier_case == 2) ? "4M" : "8M"));
    const int bounded_l2_kv = (kv_tier_case == 3) ? 1 : 0;
    const uint64_t l2_kv_bytes =
        bounded_l2_kv ? (24ULL * 1024ULL * 1024ULL) : (128ULL * 1024ULL * 1024ULL);

    char p256_tmpl[512];
    char* p256_dir = make_temp_dir(
        p256_tmpl, sizeof(p256_tmpl),
        (kv_tier_case == 0)
            ? "256k_l2zc"
            : ((kv_tier_case == 1)
                   ? "1m_l2zc"
                   : ((kv_tier_case == 2) ? "4m_l2zc" : "8m_l2thrash")));
    assert(p256_dir != NULL);

    /* Allocate a true GPU-Native HostCached Tier-1 L1 BO (3.86 MiB) so Zipfian-hot KV pages
     * auto-promote from Tier-2 ImportedHost L2 -> Tier-1 HostCached L1 with 0 NVMe writeback! */
    const size_t l1_kv_bytes = (size_t)V256_HOT_SLOTS * (size_t)V256_PAGE_BYTES;
    void* l1_kv_host = NULL;
    uint64_t l1_kv_va = 0ULL;
    assert(mf_vk_direct_alloc_host_cached(l1_kv_bytes, &l1_kv_host, &l1_kv_va) == 0);

    mf_kv_pager_opts_t popts2;
    mf_kv_pager_opts_init_default(&popts2, p256_dir);
    popts2.explicit_config = &cfg;
    popts2.gpu_register = vk_gpu_reg;
    popts2.gpu_unregister = vk_gpu_unreg;
    popts2.override_page_bytes = V256_PAGE_BYTES;
    popts2.override_hot_pool_bytes = (uint64_t)l1_kv_bytes;
    popts2.override_cold_cap_bytes = 256ULL * 1024ULL * 1024ULL;
    popts2.max_virtual_pages = 131072U;
    popts2.l2_cache_bytes = l2_kv_bytes;
    popts2.l2_gpu_direct = 1U;
    popts2.l1_external_host_ptr = l1_kv_host;
    popts2.l1_external_gpu_va = l1_kv_va;
    popts2.l1_promote_threshold = 2U;

    mf_kv_pager_t* pager2 = NULL;
    assert(mf_kv_pager_open(&popts2, &pager2) == MF_KV_OK && pager2 != NULL);
    mf_kv_pager_stats_t ps2_0;
    mf_kv_pager_get_stats(pager2, &ps2_0);
    assert(ps2_0.gpu_va_registered == 1U && ps2_0.base_gpu_va == l1_kv_va);
    assert(ps2_0.l1_external_backing == 1U);
    assert(ps2_0.l2_gpu_va_registered == 1U && ps2_0.l2_gpu_va != 0ULL);
    assert(ps2_0.hot_slot_count == V256_HOT_SLOTS);

    mf_kv_sparse_router_opts_t ropts2;
    mf_kv_sparse_router_opts_init_default(&ropts2, HEAD_DIM, PAGE_TOKENS);
    ropts2.sink_pages = SINK_PAGES;
    ropts2.recent_pages = RECENT_PAGES;
    ropts2.min_sparse_ctx_tokens = 8192U;
    ropts2.max_indexed_pages = (kv_tier_case == 0)
                                   ? 131072U
                                   : ((kv_tier_case == 1)
                                          ? 1048576U
                                          : ((kv_tier_case == 2) ? 2097152U : 4194304U));
    mf_kv_sparse_router_t* router2 = NULL;
    assert(mf_kv_sparse_router_create(&ropts2, pager2, &router2) == MF_KV_OK && router2 != NULL);
    mf_kv_sparse_router_set_approx_scores(router2, 1);

    /* Quantize deterministic 256K / 1M / 4M / 8M KV page into native 52 KiB (K=Q8_0, V=Q4_0) layout. */
    const uint64_t seq2 = (uint64_t)v_pages * (uint64_t)PAGE_TOKENS;
    uint8_t* stage2 = NULL;
    assert(posix_memalign((void**)&stage2, 4096U, (size_t)POPULATED_PER_LAYER * V256_PAGE_BYTES) == 0);
    uint8_t* is_pop2 = (uint8_t*)calloc(v_pages, 1U);
    assert(is_pop2 != NULL);

    uint64_t t_setup2 = now_us();
    uint32_t total_pop2 = 0U;
    for (uint32_t l = 0U; l < N_LAYERS; ++l) {
      memset(is_pop2, 0, v_pages);
      for (uint32_t c = 0U; c < SINK_PAGES; ++c) is_pop2[c] = 1U;
      for (uint32_t c = v_pages - RECENT_PAGES; c < v_pages; ++c) is_pop2[c] = 1U;
      const uint32_t needle2 = (kv_tier_case == 0)
                                   ? (256U + 120U * l)
                                   : ((kv_tier_case == 1)
                                          ? (1024U + 500U * l)
                                          : ((kv_tier_case == 2) ? (2048U + 2000U * l)
                                                                 : (4096U + 4000U * l)));
      is_pop2[needle2] = 1U;
      uint32_t h_added = 0U;
      const uint32_t h_stride = (kv_tier_case == 0)
                                    ? 72U
                                    : ((kv_tier_case == 1)
                                           ? 240U
                                           : ((kv_tier_case == 2) ? 960U : 1920U));
      for (uint32_t h = 0U; h < 256U && h_added < HAYSTACK_POPULATED; ++h) {
        uint32_t c = 16U + h * h_stride + (l % 7U);
        if (c < v_pages - RECENT_PAGES && !is_pop2[c]) {
          is_pop2[c] = 1U;
          h_added++;
        }
      }
      assert(h_added == HAYSTACK_POPULATED);

      float q_dir2[HEAD_DIM];
      make_layer_query_vec(l, q_dir2);
      const uint32_t q_base2 = (l * 4U) % HEAD_DIM;
      mf_vkv_page_id_t batch_pids[POPULATED_PER_LAYER];
      void* batch_ptrs[POPULATED_PER_LAYER];
      uint32_t bn = 0U;

      float lm2_neg[HEAD_DIM];
      for (uint32_t d = 0U; d < HEAD_DIM; ++d) lm2_neg[d] = -0.25f * q_dir2[d];

      for (uint32_t c = 0U; c < v_pages; ++c) {
        mf_vkv_page_id_t pid = {seq2, l, c};
        if (is_pop2[c]) {
          float lm2[HEAD_DIM];
          uint8_t* pbuf = stage2 + (size_t)bn * V256_PAGE_BYTES;
          uint8_t* kb = pbuf;
          uint8_t* vb = pbuf + V256_K_PAGE_BYTES;
          for (uint32_t g = 0U; g < N_HEAD_KV; ++g) {
            for (uint32_t t = 0U; t < PAGE_TOKENS; ++t) {
              uint8_t* kr = kb + (size_t)(g * PAGE_TOKENS + t) * V256_K_ROW_BYTES;
              uint8_t* vr = vb + (size_t)(g * PAGE_TOKENS + t) * V256_V_ROW_BYTES;
              const int is_n = (c == needle2 && t == layer_needle_tok(l));
              uint32_t seed = (l + 3U) * 2654435761U ^ (c + 31U) * 2246822519U ^
                              (g * 64U + t) * 3266489917U;
              for (uint32_t blk = 0U; blk < 4U; ++blk) {
                float kf[32], vf[32];
                float kmax = 0.0f, vmax = 0.0f;
                for (uint32_t j = 0U; j < 32U; ++j) {
                  const uint32_t d = blk * 32U + j;
                  float kv = 0.0f, vv = 0.0f;
                  if (is_n) {
                    kv = q_dir2[d] * 3.0f;
                    vv = needle_value_f32(l, g, d);
                  } else {
                    if (d < q_base2 || d >= q_base2 + 4U) {
                      seed = seed * 1664525U + 1013904223U;
                      kv = (float)((int32_t)((seed >> 24U) & 0xFFU) - 128) * (1.0f / 512.0f);
                    }
                    vv = -0.75f + (float)((t + d + g + c) & 31U) * 0.02f;
                  }
                  kf[j] = kv;
                  vf[j] = vv;
                  if (fabsf(kv) > kmax) kmax = fabsf(kv);
                  if (fabsf(vv) > vmax) vmax = fabsf(vv);
                }
                /* Pack Q8_0 K block (34 B) */
                const float kd = (kmax > 0.0f) ? (kmax / 127.0f) : 0.0f;
                const uint16_t kdh = f32_to_f16(kd);
                const float kd_act = f16_to_f32(kdh);
                const float kinv = (kd_act > 0.0f) ? (1.0f / kd_act) : 0.0f;
                uint8_t* kblk = kr + blk * 34U;
                kblk[0] = (uint8_t)(kdh & 0xFFU);
                kblk[1] = (uint8_t)(kdh >> 8U);
                for (uint32_t j = 0U; j < 32U; ++j) {
                  int qv = (int)lrintf(kf[j] * kinv);
                  if (qv > 127) qv = 127;
                  if (qv < -127) qv = -127;
                  kblk[2U + j] = (uint8_t)(int8_t)qv;
                }
                /* Pack Q4_0 V block (18 B) */
                const float vd = (vmax > 0.0f) ? (vmax / 7.0f) : 0.0f;
                const uint16_t vdh = f32_to_f16(vd);
                const float vd_act = f16_to_f32(vdh);
                const float vinv = (vd_act > 0.0f) ? (1.0f / vd_act) : 0.0f;
                uint8_t* vblk = vr + blk * 18U;
                vblk[0] = (uint8_t)(vdh & 0xFFU);
                vblk[1] = (uint8_t)(vdh >> 8U);
                for (uint32_t j = 0U; j < 16U; ++j) {
                  int lo = (int)lrintf(vf[j] * vinv) + 8;
                  int hi = (int)lrintf(vf[j + 16U] * vinv) + 8;
                  if (lo < 0) lo = 0;
                  if (lo > 15) lo = 15;
                  if (hi < 0) hi = 0;
                  if (hi > 15) hi = 15;
                  vblk[2U + j] = (uint8_t)((lo & 0x0F) | ((hi & 0x0F) << 4));
                }
              }
            }
          }
          batch_pids[bn] = pid;
          batch_ptrs[bn] = pbuf;
          bn++;
          const float scale_lm = (c == needle2) ? 16.0f : (0.1f + (float)(c & 31U) * 0.01f);
          for (uint32_t d = 0U; d < HEAD_DIM; ++d) lm2[d] = q_dir2[d] * scale_lm;
          assert(mf_kv_sparse_router_register_page(router2, pid, lm2, PAGE_TOKENS) == MF_KV_OK);
        } else {
          assert(mf_kv_sparse_router_register_page(router2, pid, lm2_neg, PAGE_TOKENS) == MF_KV_OK);
        }
      }
      assert(bn == POPULATED_PER_LAYER);
      assert(mf_kv_pager_store_cold_batch(pager2, batch_pids, batch_ptrs, bn) == MF_KV_OK);
      total_pop2 += bn;
    }
    const uint64_t setup2_us = now_us() - t_setup2;
    free(is_pop2);
    free(stage2);

    void* q2_host = NULL;
    uint64_t q2_va = 0ULL;
    assert(mf_vk_direct_alloc((size_t)N_LAYERS * q_layer_bytes, &q2_host, &q2_va) == 0);
    float q2_router[N_LAYERS][HEAD_DIM];
    for (uint32_t l = 0U; l < N_LAYERS; ++l) {
      make_layer_query_vec(l, q2_router[l]);
      float* ql = (float*)q2_host + (size_t)l * N_HEAD * HEAD_DIM;
      for (uint32_t h = 0U; h < N_HEAD; ++h) {
        const float hg = 1.0f + (float)(h % GQA_GROUP) * 0.03f;
        for (uint32_t d = 0U; d < HEAD_DIM; ++d) ql[h * HEAD_DIM + d] = q2_router[l][d] * hg;
      }
    }
    void* o2_host = NULL;
    uint64_t o2_va = 0ULL;
    assert(mf_vk_direct_alloc((size_t)N_LAYERS * q_layer_bytes, &o2_host, &o2_va) == 0);
    void* ids2_host = NULL;
    uint64_t ids2_va = 0ULL;
    const size_t ids2_stride = MF_SPARSE_MAX_SELECTED * sizeof(int32_t);
    assert(mf_vk_direct_alloc((size_t)N_LAYERS * ids2_stride, &ids2_host, &ids2_va) == 0);
    const uint32_t kv_flags_q8k_q4v = 512U | 4U | 256U;

    /* Pre-compile the 1-pass direct_out Q8K/Q4V paged Wave32 WMMA PSO on a single zeroed L1 slot
     * (0 NVMe reads, 0 L2 touches) so Pass 0 measures pure Cold NVMe->L2 DMA + GPU! */
    {
      ((int32_t*)ids2_host)[0] = (int32_t)0x40000000U;
      assert(mf_vk_direct_nvme_paged_flash_attn_l2(
          o2_va, q2_va, ps2_0.base_gpu_va, ps2_0.l2_gpu_va, ids2_va,
          0ULL, 0ULL, 0ULL, 0U, 1U, V256_HOT_SLOTS, N_HEAD, N_HEAD_KV, 1U,
          N_HEAD * HEAD_DIM, HEAD_DIM, HEAD_DIM, N_HEAD * HEAD_DIM, 0U,
          attn_scale, kv_flags_q8k_q4v | 16384U, V256_PAGE_BYTES));
      assert(mf_vk_queue_flush());
    }

    /* Run 3 passes (or 2 passes under bounded-24MiB-L2 thrash):
     *   Pass 0: 100% Cold NVMe -> Zero-Copy GPU-Direct L2 Direct DMA (896 faults = 45.5 MiB)
     *   Pass 1: Zipfian L2 -> GPU-Native HostCached L1 hot-promotion (or bounded-L2 thrash stream)
     *   Pass 2: Active 3-Tier Zero-Copy Decode (76 HostCached L1 + 820 ImportedHost L2 hits!) */
    double p2_ms[3] = {0.0, 0.0, 0.0};
    uint64_t p2_dma[3] = {0ULL, 0ULL, 0ULL};
    uint64_t p2_l2zc[3] = {0ULL, 0ULL, 0ULL};
    uint64_t p2_l1hit[3] = {0ULL, 0ULL, 0ULL};
    uint64_t p2_faults[3] = {0ULL, 0ULL, 0ULL};
    mf_kv_sparse_selection_t sels2[N_LAYERS];
    const int n_kv_passes = bounded_l2_kv ? 2 : 3;

    for (int pass = 0; pass < n_kv_passes; ++pass) {
      mf_kv_pager_stats_t sb;
      mf_kv_pager_get_stats(pager2, &sb);
      const uint64_t t0 = now_us();
      mf_vk_queue_set_graph_async(true);
      enum { DEEP_DEPTH = 8U };
      mf_kv_sparse_pipeline_deep_t pipe2;
      mf_kv_sparse_pipeline_deep_init(&pipe2, pager2, router2, DEEP_DEPTH);
      uint32_t pushed = 0U;
      uint32_t released_upto = 0U;
      while (pushed < DEEP_DEPTH && pushed < N_LAYERS) {
        assert(mf_kv_sparse_pipeline_deep_push(&pipe2, seq2, pushed, q2_router[pushed],
                                               TOP_K_COLD, 0ULL) == MF_KV_OK);
        pushed++;
      }

      for (uint32_t l = 0U; l < N_LAYERS; ++l) {
        mf_vkv_slot_view_t slots2[MF_SPARSE_MAX_SELECTED];
        uint32_t cnt2 = 0U;
        mf_kv_sparse_selection_t sel2;
        assert(mf_kv_sparse_pipeline_deep_pop(&pipe2, slots2, &cnt2, &sel2) == MF_KV_OK);
        assert(cnt2 == SELECTED_PER_LAYER);
        assert(sel2.total_ctx_tokens == v_pages * PAGE_TOKENS);

        int32_t* ids = (int32_t*)((uint8_t*)ids2_host + (size_t)l * ids2_stride);
        int found_n = 0;
        const uint32_t want_n = (kv_tier_case == 0)
                                    ? (256U + 120U * l)
                                    : ((kv_tier_case == 1)
                                           ? (1024U + 500U * l)
                                           : ((kv_tier_case == 2) ? (2048U + 2000U * l)
                                                                  : (4096U + 4000U * l)));
        for (uint32_t i = 0U; i < cnt2; ++i) {
          if (pass == 0) {
            assert((slots2[i].hot_slot_id & MF_VKV_SLOT_L2_BIT) != 0U);
          }
          ids[i] = (int32_t)(slots2[i].hot_slot_id | 0x40000000U);
          if (sel2.pages[i].chunk_idx == want_n) found_n = 1;
        }
        assert(found_n == 1);

        const uint64_t q_va_l = q2_va + (uint64_t)l * (uint64_t)q_layer_bytes;
        const uint64_t o_va_l = o2_va + (uint64_t)l * (uint64_t)q_layer_bytes;
        const uint64_t ids_va_l = ids2_va + (uint64_t)l * (uint64_t)ids2_stride;
        const uint32_t layer_kv_flags =
            kv_flags_q8k_q4v | 16384U | ((l > released_upto) ? 32768U : 0U);
        assert(mf_vk_direct_nvme_paged_flash_attn_l2(
            o_va_l, q_va_l, ps2_0.base_gpu_va, ps2_0.l2_gpu_va, ids_va_l,
            0ULL, 0ULL, 0ULL, 0U, cnt2, V256_HOT_SLOTS, N_HEAD, N_HEAD_KV, 1U,
            N_HEAD * HEAD_DIM, HEAD_DIM, HEAD_DIM, N_HEAD * HEAD_DIM, 0U,
            attn_scale, layer_kv_flags, V256_PAGE_BYTES));
        sels2[l] = sel2;

        if (bounded_l2_kv && (((l + 1U) & 3U) == 0U)) {
          /* Under bounded 24 MiB L2 (472 slots < 896 active pages = 1.90x L2 thrash),
           * flush & unpin completed 4-layer waves so CLOCK recycles L2 slots while
           * keeping 8 concurrent io_uring waves saturated in flight! */
          assert(mf_vk_queue_flush());
          while (released_upto <= l) {
            assert(mf_kv_sparse_pipeline_deep_release(&pipe2, &sels2[released_upto]) == MF_KV_OK);
            released_upto++;
          }
        } else if (pass == 0 && ((l & 3U) == 3U)) {
          mf_vk_queue_submit_async();
        }
        if (pushed < N_LAYERS) {
          assert(mf_kv_sparse_pipeline_deep_push(&pipe2, seq2, pushed, q2_router[pushed],
                                                 TOP_K_COLD, 0ULL) == MF_KV_OK);
          pushed++;
        }
      }
      assert(mf_vk_queue_flush());
      mf_vk_queue_set_graph_async(false);
      while (released_upto < N_LAYERS) {
        assert(mf_kv_sparse_pipeline_deep_release(&pipe2, &sels2[released_upto]) == MF_KV_OK);
        released_upto++;
      }
      const uint64_t dt_us = now_us() - t0;
      mf_kv_pager_stats_t sa;
      mf_kv_pager_get_stats(pager2, &sa);
      assert(sa.pinned_pages == 0U);
      assert(sa.evictions == 0ULL);
      p2_ms[pass] = (double)dt_us / 1000.0;
      p2_dma[pass] = sa.bytes_dma_read - sb.bytes_dma_read;
      p2_l2zc[pass] = sa.l2_zero_copy_hits - sb.l2_zero_copy_hits;
      p2_l1hit[pass] = sa.hot_hits - sb.hot_hits;
      p2_faults[pass] = sa.cold_faults - sb.cold_faults;
    }

    assert(p2_faults[0] == (uint64_t)N_LAYERS * SELECTED_PER_LAYER);
    assert(p2_dma[0] == (uint64_t)N_LAYERS * SELECTED_PER_LAYER * V256_PAGE_BYTES);
    if (!bounded_l2_kv) {
      assert(p2_dma[1] == 0ULL && p2_dma[2] == 0ULL);
      /* Pass 1 promotes V256_HOT_SLOTS (76) hot KV pages into GPU-Native HostCached L1;
       * Pass 2 serves 76 from HostCached L1 + 820 from Zero-Copy ImportedHost L2! */
      assert(p2_l1hit[2] == (uint64_t)V256_HOT_SLOTS);
      assert(p2_l2zc[2] == (uint64_t)N_LAYERS * SELECTED_PER_LAYER - (uint64_t)V256_HOT_SLOTS);
    } else {
      /* 8M bounded 24 MiB L2 (472 slots < 896 active pages = 1.90x L2 thrash):
       * proves continuous L2 CLOCK eviction + 8-wave Cold NVMe re-DMA streaming! */
      assert(p2_faults[1] >= 400ULL);
    }

    /* Verify 28/28 planted needle recall across all 100,352 output floats! */
    float worst_256k_needle = 0.0f;
    for (uint32_t l = 0U; l < N_LAYERS; ++l) {
      const float* gl = (const float*)o2_host + (size_t)l * N_HEAD * HEAD_DIM;
      for (uint32_t h = 0U; h < N_HEAD; ++h) {
        const uint32_t g = h / GQA_GROUP;
        for (uint32_t d = 0U; d < HEAD_DIM; ++d) {
          const float en = fabsf(gl[h * HEAD_DIM + d] - needle_value_f32(l, g, d));
          if (en > worst_256k_needle) worst_256k_needle = en;
        }
      }
    }
    assert(isfinite(worst_256k_needle) && worst_256k_needle < 0.25f);

    const double v256_f16_gib =
        ((double)N_LAYERS * v_pages * PAGE_BYTES) / (1024.0 * 1024.0 * 1024.0);
    const double v256_phys_gib =
        ((double)N_LAYERS * v_pages * V256_PAGE_BYTES) / (1024.0 * 1024.0 * 1024.0);
    const double l1_mib = (double)l1_kv_bytes / (1024.0 * 1024.0);
    const double dma2_gib = (double)p2_dma[0] / (1024.0 * 1024.0 * 1024.0);
    const double f16eq_gib =
        ((double)N_LAYERS * SELECTED_PER_LAYER * PAGE_BYTES) / (1024.0 * 1024.0 * 1024.0);

    printf("\n=== LIVE %s-Context ACTIVE 3-Tier (8-Wave NVMe <-> %llu MiB L2 <-> %.2f MiB HostCached L1) ===\n",
           ctx_label, (unsigned long long)(l2_kv_bytes / (1024ULL * 1024ULL)), l1_mib);
    printf("  Shape:      Qwen2.5-7B GQA-128 (%u layers, K=Q8_0/V=Q4_0 = %u KiB/page, 2.46x compact)\n",
           N_LAYERS, V256_PAGE_BYTES / 1024U);
    printf("  Overcommit: %u tok x 28L = %.2f GiB F16-eq (%.2f GiB Q8K/Q4V) over %.2f MiB HostCached L1\n"
           "              -> %.0fx F16-equiv / %.0fx physical virtual overcommit%s (L2 @ 0x%llx)\n",
           v_pages * PAGE_TOKENS, v256_f16_gib, v256_phys_gib, l1_mib,
           (v256_f16_gib * 1024.0) / l1_mib, (v256_phys_gib * 1024.0) / l1_mib,
           bounded_l2_kv ? " + 1.9x BOUNDED-L2 THRASH!" : "!",
           (unsigned long long)ps2_0.l2_gpu_va);
    printf("  Cold NVMe:  %u pages = %.1f MiB (indexed=%u pages, setup=%.1f ms, 0 B Slab->L2 copy)\n",
           total_pop2, ((double)total_pop2 * V256_PAGE_BYTES) / (1024.0 * 1024.0),
           N_LAYERS * v_pages, (double)setup2_us / 1000.0);
    printf("  Pass 0 (Cold NVMe->L2 Direct DMA): %.2f ms | DMA=%.1f MiB (%.1f MiB F16-eq) | phys=%.2f GB/s | F16-eq=%.2f GB/s\n",
           p2_ms[0], (double)p2_dma[0] / (1024.0 * 1024.0), f16eq_gib * 1024.0,
           dma2_gib / (p2_ms[0] / 1000.0), f16eq_gib / (p2_ms[0] / 1000.0));
    if (!bounded_l2_kv) {
      printf("  Pass 2 (Active L1+L2 Zero-Copy):   %.2f ms | 0 B copy, 0 B DMA (%llu HostCached L1 + %llu L2 zc_hits) | phys=%.2f GB/s | F16-eq=%.2f GB/s\n",
             p2_ms[2], (unsigned long long)p2_l1hit[2], (unsigned long long)p2_l2zc[2],
             dma2_gib / (p2_ms[2] / 1000.0), f16eq_gib / (p2_ms[2] / 1000.0));
    } else {
      printf("  Pass 1 (Bounded-L2 Thrash Stream): %.2f ms | DMA=%.1f MiB (%llu faults, %llu L2 zc_hits) | phys=%.2f GB/s | F16-eq=%.2f GB/s\n",
             p2_ms[1], (double)p2_dma[1] / (1024.0 * 1024.0), (unsigned long long)p2_faults[1],
             (unsigned long long)p2_l2zc[1],
             ((double)p2_dma[1] / (1024.0 * 1024.0 * 1024.0)) / (p2_ms[1] / 1000.0),
             f16eq_gib / (p2_ms[1] / 1000.0));
    }
    printf("  Accuracy:   28/28 layers %s needle recall PASS | worst_q4v_needle_err=%.3e\n",
           ctx_label, (double)worst_256k_needle);

    mf_vk_direct_free(ids2_host, (size_t)N_LAYERS * ids2_stride);
    mf_vk_direct_free(o2_host, (size_t)N_LAYERS * q_layer_bytes);
    mf_vk_direct_free(q2_host, (size_t)N_LAYERS * q_layer_bytes);
    mf_kv_sparse_router_destroy(router2);
    mf_kv_pager_close(pager2);
    mf_vk_direct_free(l1_kv_host, l1_kv_bytes);
    char seg2[512];
    snprintf(seg2, sizeof(seg2), "%s/vkv_cold.seg", p256_dir);
    unlink(seg2);
    rmdir(p256_dir);
  }

  printf("metaflux.vulkan-uni.kv-64k-nvme-paged-attn: ALL PASSED\n");
  return 0;
}
