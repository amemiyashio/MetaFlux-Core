/* Live Radeon 780M + NVMe Real-Scale Q4_K MoE Expert Tiering Benchmark & Parity:
 *
 * Qwen3-30B-A3B-Q4_K_M exact expert shape:
 *   - K = 2048, N = 768, Q4_K (8 super-blocks/row x 144 B = 1,152 B/row ->
 *     884,736 B = 864 KiB per expert, vs 3.0 MiB in F16 = 3.55x less NVMe DMA!)
 *   - 4 MoE layers x 64 experts/layer = 256 cold Q4_K experts = 216.0 MiB on NVMe
 *   - Bounded 16-slot ImportedHost GPU BDA hot slab = 13.5 MiB (16.0x physical
 *     MoE expert overcommit!)
 *   - Double-buffered Top-8 expert routing per layer (32 cold Q4_K expert loads
 *     = 27.0 MiB io_uring O_DIRECT DMA directly into ImportedHost GPU BDA) +
 *     live RDNA3 Wave32 Q4_K GGML_OP_MUL_MAT_ID (zero CPU dequantization)
 *   - Exact float64 CPU Q4_K dequant reference verification across all 4 layers
 *     x 8 experts x 768 outputs (24,576 floats, worst_err < 1e-3). */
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

#include "metaflux/compute/vulkan_uni/direct_dispatch.h"
#include "metaflux/transports/moe_tier.h"
#include "metaflux/transports/nvme_selfcheck.h"

enum {
  MOE_LAYERS = 4U,
  MOE_EXPERTS = 64U,
  MOE_TOPK = 8U,
  MOE_HOT_SLOTS = 16U, /* 13.5 MiB GPU BDA slab -> 16.0x physical overcommit */
  MOE_K = 2048U,
  MOE_N = 768U,
  Q4K_BLOCK_ELEMS = 256U,
  Q4K_BLOCK_BYTES = 144U,
  Q4K_BLOCKS_PER_ROW = MOE_K / Q4K_BLOCK_ELEMS, /* 8 */
  Q4K_ROW_BYTES = Q4K_BLOCKS_PER_ROW * Q4K_BLOCK_BYTES, /* 1152 B */
  EXPERT_BYTES = MOE_N * Q4K_ROW_BYTES /* 884,736 B = 864 KiB */
};

static int vk_gpu_reg(void* ctx, const void* ptr, size_t bytes,
                      uint64_t* out_va) {
  (void)ctx;
  return mf_vk_direct_register_host_range(ptr, bytes, out_va);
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
  if (exp <= 0) return (uint16_t)sign;
  if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
  return (uint16_t)(sign | ((uint32_t)exp << 10U) | (mant >> 13U));
}

static float f16_to_f32(uint16_t h) {
  uint32_t sign = ((uint32_t)h & 0x8000U) << 16U;
  uint32_t exp = ((uint32_t)h >> 10U) & 0x1FU;
  uint32_t mant = (uint32_t)h & 0x03FFU;
  uint32_t bits = (exp == 0U) ? sign : (sign | ((exp + 112U) << 23U) | (mant << 13U));
  float f = 0.0f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

/* Deterministic valid Q4_K block generator (exact ggml block_q4_K 144 B layout). */
static void fill_q4k_expert(uint32_t layer, uint32_t expert, uint8_t* dst) {
  uint32_t seed = (layer + 1U) * 2654435761U ^ (expert + 17U) * 2246822519U;
  for (uint32_t r = 0U; r < MOE_N; ++r) {
    uint8_t* row = dst + (size_t)r * Q4K_ROW_BYTES;
    for (uint32_t blk = 0U; blk < Q4K_BLOCKS_PER_ROW; ++blk) {
      uint8_t* b = row + (size_t)blk * Q4K_BLOCK_BYTES;
      seed = seed * 1664525U + 1013904223U;
      float d_val = 0.002f + (float)((seed >> 24U) & 15U) * 0.0005f;
      float dm_val = 0.001f + (float)((seed >> 20U) & 15U) * 0.0004f;
      uint16_t dh = f32_to_f16(d_val);
      uint16_t dmh = f32_to_f16(dm_val);
      b[0] = (uint8_t)(dh & 0xFFU);
      b[1] = (uint8_t)(dh >> 8U);
      b[2] = (uint8_t)(dmh & 0xFFU);
      b[3] = (uint8_t)(dmh >> 8U);
      for (uint32_t i = 0U; i < 12U; ++i) {
        seed = seed * 1664525U + 1013904223U;
        b[4U + i] = (uint8_t)(seed >> 24U);
      }
      uint32_t* qs32 = (uint32_t*)(b + 16U);
      for (uint32_t w = 0U; w < 32U; ++w) {
        seed = seed * 1664525U + 1013904223U;
        qs32[w] = seed;
      }
    }
  }
}

/* Exact float64 CPU Q4_K row dot-product reference matching ggml_mul_mat_id_f16 fmt=4. */
static float cpu_q4k_row_dot_k(const uint8_t* row, const float* x,
                               uint32_t n_blocks) {
  double acc = 0.0;
  for (uint32_t blk = 0U; blk < n_blocks; ++blk) {
    const uint8_t* b = row + (size_t)blk * Q4K_BLOCK_BYTES;
    uint16_t dh = (uint16_t)b[0] | ((uint16_t)b[1] << 8U);
    uint16_t dmh = (uint16_t)b[2] | ((uint16_t)b[3] << 8U);
    double d = (double)f16_to_f32(dh);
    double dmin = (double)f16_to_f32(dmh);
    const uint8_t* p = b + 4U;
    const uint8_t* qs = b + 16U;
    for (uint32_t sub = 0U; sub < 8U; ++sub) {
      uint32_t sc = (sub < 4U)
                        ? (uint32_t)(p[sub] & 63U)
                        : ((uint32_t)(p[sub + 4U] & 15U) |
                           ((uint32_t)(p[sub - 4U] >> 6U) << 4U));
      uint32_t mn = (sub < 4U)
                        ? (uint32_t)(p[sub + 4U] & 63U)
                        : ((uint32_t)(p[sub + 4U] >> 4U) |
                           ((uint32_t)(p[sub] >> 6U) << 4U));
      double ds = d * (double)sc;
      double dm = dmin * (double)mn;
      const uint8_t* qsub = qs + (sub >> 1U) * 32U;
      for (uint32_t lane = 0U; lane < 32U; ++lane) {
        uint32_t q = ((sub & 1U) == 0U) ? (qsub[lane] & 15U) : (qsub[lane] >> 4U);
        double w = ds * (double)q - dm;
        acc += w * (double)x[blk * 256U + sub * 32U + lane];
      }
    }
  }
  return (float)acc;
}

static float cpu_q4k_row_dot(const uint8_t* row, const float* x) {
  return cpu_q4k_row_dot_k(row, x, Q4K_BLOCKS_PER_ROW);
}

int main(void) {
  if (mf_vk_direct_init() != 0) {
    fprintf(stderr, "test_vulkan_moe_q4k_nvme: Vulkan-Uni init failed\n");
    return 1;
  }

  char cfg_tmpl[512];
  char* cfg_dir = make_temp_dir(cfg_tmpl, sizeof(cfg_tmpl), "moeq4k_cfg");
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

  char tier_tmpl[512];
  char* tier_dir = make_temp_dir(tier_tmpl, sizeof(tier_tmpl), "moeq4k_tier");
  assert(tier_dir != NULL);

  mf_moe_tier_opts_t mopts;
  mf_moe_tier_opts_init_default(&mopts, tier_dir, MOE_LAYERS, MOE_EXPERTS, EXPERT_BYTES);
  mopts.explicit_config = &cfg;
  mopts.gpu_register = vk_gpu_reg;
  mopts.hot_expert_slots = MOE_HOT_SLOTS;

  mf_moe_tier_t* tier = NULL;
  assert(mf_moe_tier_open(&mopts, &tier) == MF_KV_OK);

  mf_moe_tier_stats_t mst0;
  mf_moe_tier_get_stats(tier, &mst0);
  assert(mst0.gpu_va_registered == 1U && mst0.base_gpu_va != 0ULL);
  assert(mst0.hot_expert_slots == MOE_HOT_SLOTS);

  uint8_t* layer_buf = (uint8_t*)malloc((size_t)MOE_EXPERTS * (size_t)EXPERT_BYTES);
  assert(layer_buf != NULL);

  uint64_t t_store0 = now_us();
  for (uint32_t l = 0U; l < MOE_LAYERS; ++l) {
    for (uint32_t e = 0U; e < MOE_EXPERTS; ++e) {
      fill_q4k_expert(l, e, layer_buf + (size_t)e * (size_t)EXPERT_BYTES);
    }
    assert(mf_moe_tier_store_experts_batch(tier, l, 0U, MOE_EXPERTS, layer_buf,
                                           EXPERT_BYTES, EXPERT_BYTES) == MF_KV_OK);
  }
  uint64_t store_us = now_us() - t_store0;
  uint8_t* exp_tmp = layer_buf;

  void* x_host = NULL;
  uint64_t x_va = 0ULL;
  assert(mf_vk_direct_alloc(MOE_K * sizeof(float), &x_host, &x_va) == 0);
  float* x = (float*)x_host;
  for (uint32_t k = 0U; k < MOE_K; ++k) {
    x[k] = (float)(((int)((k * 29U + 11U) % 97U)) - 48) * 0.02f;
  }

  void* out_host = NULL;
  uint64_t out_va = 0ULL;
  assert(mf_vk_direct_alloc((size_t)MOE_N * MOE_TOPK * sizeof(float), &out_host, &out_va) == 0);

  void* ids_host[2] = {NULL, NULL};
  uint64_t ids_va[2] = {0ULL, 0ULL};
  for (int b = 0; b < 2; ++b) {
    assert(mf_vk_direct_alloc(4096U, &ids_host[b], &ids_va[b]) == 0);
  }

  const uint32_t routed[MOE_LAYERS][MOE_TOPK] = {
      {3U, 11U, 19U, 27U, 35U, 43U, 51U, 59U},
      {1U, 9U, 17U, 25U, 33U, 41U, 49U, 57U},
      {5U, 13U, 21U, 29U, 37U, 45U, 53U, 61U},
      {7U, 15U, 23U, 31U, 39U, 47U, 55U, 63U},
  };

  float* all_outs = (float*)calloc((size_t)MOE_LAYERS * MOE_TOPK * MOE_N, sizeof(float));
  assert(all_outs != NULL);

  mf_compute_context ctx = mf_vk_direct_context();

  /* Run 2 passes: Pass 0 = 100% cold NVMe streaming (32 experts = 27.0 MiB DMA),
   * Pass 1 = steady-state overlapped cold streaming (32 experts = 27.0 MiB DMA). */
  double pass_ms[2] = {0.0, 0.0};
  double pass_gbps[2] = {0.0, 0.0};
  uint64_t pass_cold[2] = {0ULL, 0ULL};
  uint64_t pass_evicts[2] = {0ULL, 0ULL};
  uint64_t pass_dma[2] = {0ULL, 0ULL};

  for (int pass = 0; pass < 2; ++pass) {
    mf_moe_tier_stats_t sb;
    mf_moe_tier_get_stats(tier, &sb);

    uint64_t t0 = now_us();
    /* Double-buffered layer overlap: prime Layer 0 async NVMe prefetch. */
    mf_moe_prefetch_handle_t ph[2];
    assert(mf_moe_tier_begin_prefetch(tier, 0U, routed[0], MOE_TOPK, 0ULL, &ph[0]) == MF_KV_OK);

    for (uint32_t l = 0U; l < MOE_LAYERS; ++l) {
      mf_moe_expert_view_t views[MOE_TOPK];
      assert(mf_moe_tier_finish_prefetch(tier, &ph[l & 1U], views) == MF_KV_OK);

      /* Immediately submit Layer L+1's async io_uring O_DIRECT prefetch FIRST
       * into disjoint hot slots (8 pinned + 8 prefetching = 16 slots) so NVMe
       * DMA starts before vkQueueSubmit and overlaps Layer L's GPU Q4_K GEMV! */
      if (l + 1U < MOE_LAYERS) {
        assert(mf_moe_tier_begin_prefetch(tier, l + 1U, routed[l + 1U], MOE_TOPK,
                                          0ULL, &ph[(l + 1U) & 1U]) == MF_KV_OK);
      }

      int32_t* ids = (int32_t*)ids_host[l & 1U];
      for (uint32_t s = 0U; s < MOE_TOPK; ++s) {
        assert(views[s].gpu_va != 0ULL && views[s].hot_slot_id < MOE_HOT_SLOTS);
        ids[s] = (int32_t)views[s].hot_slot_id;
      }

      mf_compute_mul_mat_id_request req;
      memset(&req, 0, sizeof(req));
      req.dst = out_va;
      req.as = mst0.base_gpu_va;
      req.b = x_va;
      req.ids = ids_va[l & 1U];
      req.as_nb1 = Q4K_ROW_BYTES;
      req.as_nb2 = mst0.expert_bytes_aligned;
      req.b_nb1 = MOE_K * sizeof(float);
      req.b_nb2 = MOE_K * sizeof(float);
      req.ids_nb1 = MOE_TOPK * sizeof(int32_t);
      req.dst_nb1 = MOE_N * sizeof(float);
      req.dst_nb2 = (uint64_t)MOE_TOPK * MOE_N * sizeof(float);
      req.k = MOE_K;
      req.n = MOE_N;
      req.n_experts = MOE_HOT_SLOTS;
      req.n_used = MOE_TOPK;
      req.b_ne1 = 1U;
      req.n_tokens = 1U;
      req.flags = 4U; /* Q4_K */

      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &req, sizeof(req),
                                  NULL, 0U) == MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());

      memcpy(all_outs + (size_t)l * MOE_TOPK * MOE_N, out_host,
             (size_t)MOE_TOPK * MOE_N * sizeof(float));
      assert(mf_moe_tier_unpin_experts(tier, l, routed[l], MOE_TOPK) == MF_KV_OK);
    }
    uint64_t dt_us = now_us() - t0;

    mf_moe_tier_stats_t sa;
    mf_moe_tier_get_stats(tier, &sa);
    pass_ms[pass] = (double)dt_us / 1000.0;
    pass_cold[pass] = sa.cold_loads - sb.cold_loads;
    pass_evicts[pass] = sa.evictions - sb.evictions;
    pass_dma[pass] = sa.bytes_dma_read - sb.bytes_dma_read;
    pass_gbps[pass] = ((double)pass_dma[pass] / (1024.0 * 1024.0 * 1024.0)) /
                      ((double)dt_us / 1e6);
    assert(pass_cold[pass] == (uint64_t)MOE_LAYERS * MOE_TOPK);
  }

  /* Verify exact float64 Q4_K CPU parity across ALL 4 layers x 8 experts x 768 outputs! */
  float worst_err = 0.0f;
  for (uint32_t l = 0U; l < MOE_LAYERS; ++l) {
    for (uint32_t s = 0U; s < MOE_TOPK; ++s) {
      fill_q4k_expert(l, routed[l][s], exp_tmp);
      const float* got = all_outs + ((size_t)l * MOE_TOPK + s) * MOE_N;
      for (uint32_t r = 0U; r < MOE_N; ++r) {
        float ref = cpu_q4k_row_dot(exp_tmp + (size_t)r * Q4K_ROW_BYTES, x);
        float err = fabsf(got[r] - ref);
        if (err > worst_err) worst_err = err;
      }
    }
  }
  assert(isfinite(worst_err) && worst_err < 1e-3f);

  /* Edge-shape parity & out-of-bounds write guard for the 4-row/Wave32 2-block
   * Q4_K kernel: verifies all trailing row remainders N = 767, 766, 765
   * (N % 4 == 3, 2, 1) never overwrite sentinels at [N..767], AND odd n_blk
   * (K = 768 = 3 super-blocks) exercising the 2-block + 1-block tail path. */
  {
    const uint32_t l_last = MOE_LAYERS - 1U;
    mf_moe_prefetch_handle_t ph_odd;
    mf_moe_expert_view_t views_odd[MOE_TOPK];
    assert(mf_moe_tier_begin_prefetch(tier, l_last, routed[l_last], MOE_TOPK,
                                      0ULL, &ph_odd) == MF_KV_OK);
    assert(mf_moe_tier_finish_prefetch(tier, &ph_odd, views_odd) == MF_KV_OK);
    int32_t* ids_odd = (int32_t*)ids_host[0];
    for (uint32_t s = 0U; s < MOE_TOPK; ++s) {
      ids_odd[s] = (int32_t)views_odd[s].hot_slot_id;
    }
    float* out_f = (float*)out_host;
    for (uint32_t trim = 1U; trim <= 3U; ++trim) {
      const uint32_t odd_n = MOE_N - trim;
      for (uint32_t s = 0U; s < MOE_TOPK; ++s) {
        for (uint32_t r = odd_n; r < MOE_N; ++r) {
          out_f[(size_t)s * MOE_N + r] = 12345.0f;
        }
      }
      mf_compute_mul_mat_id_request oreq;
      memset(&oreq, 0, sizeof(oreq));
      oreq.dst = out_va;
      oreq.as = mst0.base_gpu_va;
      oreq.b = x_va;
      oreq.ids = ids_va[0];
      oreq.as_nb1 = Q4K_ROW_BYTES;
      oreq.as_nb2 = mst0.expert_bytes_aligned;
      oreq.b_nb1 = MOE_K * sizeof(float);
      oreq.b_nb2 = MOE_K * sizeof(float);
      oreq.ids_nb1 = MOE_TOPK * sizeof(int32_t);
      oreq.dst_nb1 = MOE_N * sizeof(float);
      oreq.dst_nb2 = (uint64_t)MOE_TOPK * MOE_N * sizeof(float);
      oreq.k = MOE_K;
      oreq.n = odd_n;
      oreq.n_experts = MOE_HOT_SLOTS;
      oreq.n_used = MOE_TOPK;
      oreq.b_ne1 = 1U;
      oreq.n_tokens = 1U;
      oreq.flags = 4U; /* Q4_K */
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &oreq, sizeof(oreq),
                                  NULL, 0U) == MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());
      for (uint32_t s = 0U; s < MOE_TOPK; ++s) {
        for (uint32_t r = odd_n; r < MOE_N; ++r) {
          assert(out_f[(size_t)s * MOE_N + r] == 12345.0f);
        }
        const float* ref_row =
            all_outs + ((size_t)l_last * MOE_TOPK + s) * MOE_N;
        for (uint32_t r = 0U; r < odd_n; ++r) {
          assert(fabsf(out_f[(size_t)s * MOE_N + r] - ref_row[r]) < 1e-5f);
        }
      }
    }

    /* Odd n_blk (K = 768 = 3 blocks, N = 765): exercises Q4_K 2-block + 1-block tail. */
    {
      const uint32_t odd_k = 768U;
      const uint32_t odd_n = MOE_N - 3U;
      mf_compute_mul_mat_id_request kreq;
      memset(&kreq, 0, sizeof(kreq));
      kreq.dst = out_va;
      kreq.as = mst0.base_gpu_va;
      kreq.b = x_va;
      kreq.ids = ids_va[0];
      kreq.as_nb1 = Q4K_ROW_BYTES;
      kreq.as_nb2 = mst0.expert_bytes_aligned;
      kreq.b_nb1 = MOE_K * sizeof(float);
      kreq.b_nb2 = MOE_K * sizeof(float);
      kreq.ids_nb1 = MOE_TOPK * sizeof(int32_t);
      kreq.dst_nb1 = MOE_N * sizeof(float);
      kreq.dst_nb2 = (uint64_t)MOE_TOPK * MOE_N * sizeof(float);
      kreq.k = odd_k;
      kreq.n = odd_n;
      kreq.n_experts = MOE_HOT_SLOTS;
      kreq.n_used = MOE_TOPK;
      kreq.b_ne1 = 1U;
      kreq.n_tokens = 1U;
      kreq.flags = 4U; /* Q4_K */
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &kreq, sizeof(kreq),
                                  NULL, 0U) == MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());
      for (uint32_t s = 0U; s < MOE_TOPK; ++s) {
        fill_q4k_expert(l_last, routed[l_last][s], exp_tmp);
        for (uint32_t r = 0U; r < odd_n; ++r) {
          float ref = cpu_q4k_row_dot_k(exp_tmp + (size_t)r * Q4K_ROW_BYTES, x,
                                        odd_k / Q4K_BLOCK_ELEMS);
          assert(fabsf(out_f[(size_t)s * MOE_N + r] - ref) < 1e-3f);
        }
      }
    }
    assert(mf_moe_tier_unpin_experts(tier, l_last, routed[l_last], MOE_TOPK) ==
           MF_KV_OK);
  }

  const double total_nvme_mib =
      ((double)MOE_LAYERS * MOE_EXPERTS * EXPERT_BYTES) / (1024.0 * 1024.0);
  const double hot_mib =
      ((double)MOE_HOT_SLOTS * mst0.expert_bytes_aligned) / (1024.0 * 1024.0);
  const double dma_mib = (double)pass_dma[1] / (1024.0 * 1024.0);

  printf("\n=== LIVE Qwen3-30B-A3B Scale Q4_K MoE NVMe Expert Tiering ===\n");
  printf("  Shape:      %u layers x %u Q4_K experts [%u x %u] = %u KiB/expert\n",
         MOE_LAYERS, MOE_EXPERTS, MOE_K, MOE_N, EXPERT_BYTES / 1024U);
  printf("  Cold NVMe:  %.1f MiB (%u experts, store=%.1f ms) -> %.1f MiB GPU BDA slab (%.1fx overcommit)\n",
         total_nvme_mib, MOE_LAYERS * MOE_EXPERTS, (double)store_us / 1000.0,
         hot_mib, total_nvme_mib / hot_mib);
  printf("  Pass 0 (cold + warm): %.2f ms | Top-%u/layer DMA=%.1f MiB (%llu loads, %llu evicts) | eff=%.2f GB/s\n",
         pass_ms[0], MOE_TOPK, dma_mib, (unsigned long long)pass_cold[0],
         (unsigned long long)pass_evicts[0], pass_gbps[0]);
  printf("  Pass 1 (steady cold): %.2f ms | Top-%u/layer DMA=%.1f MiB (%llu loads, %llu evicts) | eff=%.2f GB/s\n",
         pass_ms[1], MOE_TOPK, dma_mib, (unsigned long long)pass_cold[1],
         (unsigned long long)pass_evicts[1], pass_gbps[1]);
  printf("  Accuracy:   %u floats verified vs f64 Q4_K CPU ref | worst_err=%.3e (PASS)\n",
         MOE_LAYERS * MOE_TOPK * MOE_N, (double)worst_err);
  printf("metaflux.vulkan-uni.moe-q4k-nvme-tier: ALL PASSED\n");

  free(all_outs);
  for (int b = 0; b < 2; ++b) mf_vk_direct_free(ids_host[b], 4096U);
  mf_vk_direct_free(out_host, (size_t)MOE_N * MOE_TOPK * sizeof(float));
  mf_vk_direct_free(x_host, MOE_K * sizeof(float));
  free(exp_tmp);
  mf_moe_tier_close(tier);

  char seg[512];
  snprintf(seg, sizeof(seg), "%s/moe_experts.seg", tier_dir);
  unlink(seg);
  rmdir(tier_dir);
  return 0;
}
