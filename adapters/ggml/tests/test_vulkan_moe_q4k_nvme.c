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

#include "metaflux/compute/kernels/vulkan/direct_dispatch.h"
#include "metaflux/storage/kvstore/moe_tier.h"
#include "metaflux/storage/blockio/nvme_selfcheck.h"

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

/* Deterministic GGML Q6_K block (210 B / 256 elems: ql[128] + qh[64] + scales[16] + f16 d). */
#define Q6K_BLOCK_BYTES 210U
#define Q6K_ROW_BYTES (Q4K_BLOCKS_PER_ROW * Q6K_BLOCK_BYTES)
#define Q6K_EXPERT_BYTES (MOE_N * Q6K_ROW_BYTES) /* 768 * 1680 = 1,290,240 B = 1,260 KiB */

static void fill_q6k_expert(uint32_t layer_id, uint32_t expert_id, uint8_t* dst) {
  uint32_t s = 0x5A3C9611U ^ (layer_id * 2654435761U) ^ (expert_id * 2246822519U);
  for (uint32_t r = 0U; r < MOE_N; ++r) {
    uint8_t* row = dst + (size_t)r * Q6K_ROW_BYTES;
    for (uint32_t b = 0U; b < Q4K_BLOCKS_PER_ROW; ++b) {
      uint8_t* blk = row + (size_t)b * Q6K_BLOCK_BYTES;
      uint8_t* ql = blk;
      uint8_t* qh = blk + 128U;
      int8_t* sc = (int8_t*)(blk + 192U);
      for (uint32_t i = 0U; i < 128U; ++i) {
        s = s * 1664525U + 1013904223U;
        ql[i] = (uint8_t)(s >> 24U);
      }
      for (uint32_t i = 0U; i < 64U; ++i) {
        s = s * 1664525U + 1013904223U;
        qh[i] = (uint8_t)(s >> 24U);
      }
      for (uint32_t i = 0U; i < 16U; ++i) {
        s = s * 1664525U + 1013904223U;
        sc[i] = (int8_t)(((int)((s >> 24U) % 19U)) - 9);
      }
      const float d = 0.004f + (float)((layer_id + expert_id + r + b) % 7U) * 0.001f;
      const uint16_t dh = f32_to_f16(d);
      blk[208U] = (uint8_t)(dh & 0xFFU);
      blk[209U] = (uint8_t)(dh >> 8U);
    }
  }
}

static float cpu_q6k_row_dot(const uint8_t* row, const float* x) {
  double acc = 0.0;
  for (uint32_t b = 0U; b < Q4K_BLOCKS_PER_ROW; ++b) {
    const uint8_t* blk = row + (size_t)b * Q6K_BLOCK_BYTES;
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128U;
    const int8_t* sc = (const int8_t*)(blk + 192U);
    const uint16_t dh = (uint16_t)((uint16_t)blk[208U] | ((uint16_t)blk[209U] << 8U));
    const double d = (double)f16_to_f32(dh);
    for (uint32_t h = 0U; h < 2U; ++h) {
      const uint8_t* qlh = ql + h * 64U;
      const uint8_t* qhh = qh + h * 32U;
      const int8_t* sch = sc + h * 8U;
      const float* xb = x + b * 256U + h * 128U;
      for (uint32_t l = 0U; l < 32U; ++l) {
        const uint32_t is = l >> 4U;
        const int q1 = (int)((qlh[l] & 0x0FU) | (((qhh[l] >> 0U) & 3U) << 4U)) - 32;
        const int q2 = (int)((qlh[l + 32U] & 0x0FU) | (((qhh[l] >> 2U) & 3U) << 4U)) - 32;
        const int q3 = (int)((qlh[l] >> 4U) | (((qhh[l] >> 4U) & 3U) << 4U)) - 32;
        const int q4 = (int)((qlh[l + 32U] >> 4U) | (((qhh[l] >> 6U) & 3U) << 4U)) - 32;
        acc += d * (double)sch[is + 0U] * (double)q1 * (double)xb[l + 0U];
        acc += d * (double)sch[is + 2U] * (double)q2 * (double)xb[l + 32U];
        acc += d * (double)sch[is + 4U] * (double)q3 * (double)xb[l + 64U];
        acc += d * (double)sch[is + 6U] * (double)q4 * (double)xb[l + 96U];
      }
    }
  }
  return (float)acc;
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
  mopts.gpu_unregister = vk_gpu_unreg;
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

  /* ============================================================================
   * Phase 2 & 3: 3-TIER EXTREME OVERCOMMIT Q4_K MoE:
   *   - Case 0: 16 layers x 64 experts = 1,024 experts = 864.0 MiB NVMe (3.00 GiB F16-eq)
   *             -> 64.0x physical / 227.6x F16-equiv over 13.5 MiB GPU L1 slab!
   *   - Case 1: 32 layers x 64 experts = 2,048 experts = 1.69 GiB NVMe (6.00 GiB F16-eq)
   *             -> 128.0x physical / 455.1x F16-equiv over 13.5 MiB GPU L1 slab!
   *   - Tier-2 Zero-Copy GPU-Direct Host-DRAM L2: 256 MiB (303 slots, 0 B copy!)
   *   - Exact float64 CPU Q4_K parity across ALL routed outputs (98,304 + 196,608 floats)!
   * ============================================================================ */
  /* ============================================================================
   * Phase 2, 3 & 4: EXTREME OVERCOMMIT 3-Tier Active Hierarchy (NVMe 8-Wave <->
   * Zero-Copy ImportedHost L2 <-> GPU-Native HostCached On-Chip L1 Hot-Promotion):
   *   - Case 0: 16L x 64 experts (864 MiB / 3.00 GiB F16-eq -> 64x phys / 227.6x F16-eq)
   *   - Case 1: 32L x 64 experts (1.69 GiB / 6.00 GiB F16-eq -> 128x phys / 455.1x F16-eq)
   *   - Case 2: 64L x 64 experts (3.38 GiB / 12.00 GiB F16-eq -> 256x phys / 910.2x F16-eq)
   *             streaming 432 MiB active experts through BOTH a 13.5 MiB GPU-Native L1
   *             AND a strictly bounded 128 MiB Tier-2 L2 (3.38x L2 overcommit -> live
   *             CLOCK evictions + 6-wave NVMe re-DMAs)!
   * ============================================================================ */
  for (int moe_tier_case = 0; moe_tier_case < 3; ++moe_tier_case) {
    enum { MOE3_MAX_LAYERS = 64U };
    const uint32_t moe3_layers =
        (moe_tier_case == 0) ? 16U : ((moe_tier_case == 1) ? 32U : 64U);
    const int bounded_l2_thrash = (moe_tier_case == 2) ? 1 : 0;
    const uint64_t l2_cap_bytes =
        bounded_l2_thrash ? (128ULL * 1024ULL * 1024ULL) : (256ULL * 1024ULL * 1024ULL);
    char t3_tmpl[512];
    char* t3_dir = make_temp_dir(
        t3_tmpl, sizeof(t3_tmpl),
        (moe_tier_case == 0) ? "moe64x_l2zc"
                             : ((moe_tier_case == 1) ? "moe128x_l2zc" : "moe256x_l2thrash"));
    assert(t3_dir != NULL);

    /* Allocate a true GPU-Native HostCached Tier-1 L1 BO (69.5 GB/s Q4_K!) so Zipfian-hot
     * experts promote automatically from Tier-2 ImportedHost L2 -> Tier-1 HostCached L1! */
    const size_t l1_bo_bytes = (size_t)MOE_HOT_SLOTS * (size_t)EXPERT_BYTES;
    void* l1_bo_host = NULL;
    uint64_t l1_bo_va = 0ULL;
    assert(mf_vk_direct_alloc_host_cached(l1_bo_bytes, &l1_bo_host, &l1_bo_va) == 0);

    mf_moe_tier_opts_t m3opts;
    mf_moe_tier_opts_init_default(&m3opts, t3_dir, moe3_layers, MOE_EXPERTS, EXPERT_BYTES);
    m3opts.explicit_config = &cfg;
    m3opts.gpu_register = vk_gpu_reg;
    m3opts.gpu_unregister = vk_gpu_unreg;
    m3opts.hot_expert_slots = MOE_HOT_SLOTS; /* 13.5 MiB GPU-Native HostCached L1 slab */
    m3opts.l2_cache_bytes = l2_cap_bytes;
    m3opts.l2_gpu_direct = 1U;
    m3opts.l1_external_host_ptr = l1_bo_host;
    m3opts.l1_external_gpu_va = l1_bo_va;
    m3opts.l1_promote_threshold = 2U;

    mf_moe_tier_t* tier3 = NULL;
    assert(mf_moe_tier_open(&m3opts, &tier3) == MF_KV_OK && tier3 != NULL);
    mf_moe_tier_stats_t ms3_0;
    mf_moe_tier_get_stats(tier3, &ms3_0);
    assert(ms3_0.gpu_va_registered == 1U && ms3_0.base_gpu_va == l1_bo_va);
    assert(ms3_0.l2_gpu_va_registered == 1U && ms3_0.l2_gpu_va != 0ULL);
    if (!bounded_l2_thrash) {
      assert(ms3_0.l2_expert_slots >= moe3_layers * MOE_TOPK);
    } else {
      assert(ms3_0.l2_expert_slots < moe3_layers * MOE_TOPK);
    }

    uint8_t* lbuf3 = (uint8_t*)malloc((size_t)MOE_EXPERTS * (size_t)EXPERT_BYTES);
    assert(lbuf3 != NULL);
    const uint64_t t_st3 = now_us();
    for (uint32_t l = 0U; l < moe3_layers; ++l) {
      for (uint32_t e = 0U; e < MOE_EXPERTS; ++e) {
        fill_q4k_expert(l, e, lbuf3 + (size_t)e * (size_t)EXPERT_BYTES);
      }
      assert(mf_moe_tier_store_experts_batch(tier3, l, 0U, MOE_EXPERTS, lbuf3,
                                             EXPERT_BYTES, EXPERT_BYTES) == MF_KV_OK);
    }
    const uint64_t st3_us = now_us() - t_st3;

    void* x3_host = NULL;
    uint64_t x3_va = 0ULL;
    assert(mf_vk_direct_alloc(MOE_K * sizeof(float), &x3_host, &x3_va) == 0);
    float* x3 = (float*)x3_host;
    for (uint32_t k = 0U; k < MOE_K; ++k) {
      x3[k] = (float)(((int)((k * 29U + 11U) % 97U)) - 48) * 0.02f;
    }
    const size_t o3_layer_bytes = (size_t)MOE_N * MOE_TOPK * sizeof(float);
    const size_t id3_stride = 64U; /* >= MOE_TOPK * sizeof(int32_t) = 32 B, cache-line aligned */
    void* o3_host = NULL;
    uint64_t o3_va = 0ULL;
    assert(mf_vk_direct_alloc((size_t)moe3_layers * o3_layer_bytes, &o3_host, &o3_va) == 0);
    void* id3_host = NULL;
    uint64_t id3_va = 0ULL;
    assert(mf_vk_direct_alloc((size_t)moe3_layers * id3_stride, &id3_host, &id3_va) == 0);

    uint32_t routed3[MOE3_MAX_LAYERS][MOE_TOPK];
    for (uint32_t l = 0U; l < moe3_layers; ++l) {
      for (uint32_t s = 0U; s < MOE_TOPK; ++s) {
        routed3[l][s] = ((l * 5U + s * 7U + 3U) % MOE_EXPERTS);
      }
    }

    double m3_ms[3] = {0.0, 0.0, 0.0};
    uint64_t m3_dma[3] = {0ULL, 0ULL, 0ULL};
    uint64_t m3_l2zc[3] = {0ULL, 0ULL, 0ULL};
    uint64_t m3_l1hit[3] = {0ULL, 0ULL, 0ULL};
    uint64_t m3_cold[3] = {0ULL, 0ULL, 0ULL};
    uint64_t m3_evicts[3] = {0ULL, 0ULL, 0ULL};
    const int n_passes = bounded_l2_thrash ? 2 : 3;

    for (int pass = 0; pass < n_passes; ++pass) {
      mf_moe_tier_stats_t sb;
      mf_moe_tier_get_stats(tier3, &sb);
      const uint64_t t0 = now_us();

      /* Keep Vulkan-Uni in graph_async mode across all MoE layers AND keep
       * depth-6 (up to 48 experts = 40.5 MiB) concurrently in flight in io_uring
       * so WD_BLACK SN7100 stays at peak multi-channel saturation! */
      mf_vk_queue_set_graph_async(true);
      enum { MOE3_DEPTH = 6U };
      mf_moe_prefetch_handle_t ph3[8];
      uint32_t m_pushed = 0U;
      uint32_t unpinned_upto = 0U;
      while (m_pushed < MOE3_DEPTH && m_pushed < moe3_layers) {
        assert(mf_moe_tier_begin_prefetch(tier3, m_pushed, routed3[m_pushed], MOE_TOPK,
                                          0ULL, &ph3[m_pushed & 7U]) == MF_KV_OK);
        m_pushed++;
      }
      for (uint32_t l = 0U; l < moe3_layers; ++l) {
        mf_moe_expert_view_t views3[MOE_TOPK];
        assert(mf_moe_tier_finish_prefetch(tier3, &ph3[l & 7U], views3) == MF_KV_OK);

        int32_t* ids = (int32_t*)((uint8_t*)id3_host + (size_t)l * id3_stride);
        for (uint32_t s = 0U; s < MOE_TOPK; ++s) {
          assert(views3[s].gpu_va != 0ULL);
          if (pass == 0) {
            assert((views3[s].hot_slot_id & MF_MOE_SLOT_L2_BIT) != 0U);
          }
          ids[s] = (int32_t)views3[s].hot_slot_id;
        }

        mf_compute_mul_mat_id_l2_request req3;
        memset(&req3, 0, sizeof(req3));
        req3.base.dst = o3_va + (uint64_t)l * (uint64_t)o3_layer_bytes;
        req3.base.as = ms3_0.base_gpu_va;
        req3.base.b = x3_va;
        req3.base.ids = id3_va + (uint64_t)l * (uint64_t)id3_stride;
        req3.base.as_nb1 = Q4K_ROW_BYTES;
        req3.base.as_nb2 = ms3_0.expert_bytes_aligned;
        req3.base.b_nb1 = MOE_K * sizeof(float);
        req3.base.b_nb2 = MOE_K * sizeof(float);
        req3.base.ids_nb1 = MOE_TOPK * sizeof(int32_t);
        req3.base.dst_nb1 = MOE_N * sizeof(float);
        req3.base.dst_nb2 = (uint64_t)MOE_TOPK * MOE_N * sizeof(float);
        req3.base.k = MOE_K;
        req3.base.n = MOE_N;
        req3.base.n_experts = MOE_HOT_SLOTS;
        req3.base.n_used = MOE_TOPK;
        req3.base.b_ne1 = 1U;
        req3.base.n_tokens = 1U;
        const uint32_t nb_flag = (l > unpinned_upto) ? 32U : 0U;
        req3.base.flags = (pass == 0 || bounded_l2_thrash) ? (4U | 16U | nb_flag) : (4U | nb_flag);
        req3.as_l2 = ms3_0.l2_gpu_va;
        req3.n_l2_experts = ms3_0.l2_expert_slots;

        assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &req3, sizeof(req3),
                                    NULL, 0U) == MF_BACKEND_SUCCESS);

        /* Under bounded-L2 overcommit (128 MiB L2 = 151 slots < 512 active experts),
         * flush & recycle completed 8-layer waves before pushing the next lookahead wave
         * so CLOCK evicts finished layers while keeping 6 waves in flight in io_uring! */
        if (bounded_l2_thrash && (((l + 1U) & 7U) == 0U)) {
          assert(mf_vk_queue_flush());
          while (unpinned_upto <= l) {
            assert(mf_moe_tier_unpin_experts(tier3, unpinned_upto, routed3[unpinned_upto],
                                             MOE_TOPK) == MF_KV_OK);
            unpinned_upto++;
          }
        }
        if (m_pushed < moe3_layers) {
          assert(mf_moe_tier_begin_prefetch(tier3, m_pushed, routed3[m_pushed], MOE_TOPK,
                                            0ULL, &ph3[m_pushed & 7U]) == MF_KV_OK);
          m_pushed++;
        }
      }
      assert(mf_vk_queue_flush());
      mf_vk_queue_set_graph_async(false);
      while (unpinned_upto < moe3_layers) {
        assert(mf_moe_tier_unpin_experts(tier3, unpinned_upto, routed3[unpinned_upto],
                                         MOE_TOPK) == MF_KV_OK);
        unpinned_upto++;
      }
      const uint64_t dt_us = now_us() - t0;
      mf_moe_tier_stats_t sa;
      mf_moe_tier_get_stats(tier3, &sa);
      assert(sa.pinned_experts == 0U);
      m3_ms[pass] = (double)dt_us / 1000.0;
      m3_dma[pass] = sa.bytes_dma_read - sb.bytes_dma_read;
      m3_l2zc[pass] = sa.l2_zero_copy_hits - sb.l2_zero_copy_hits;
      m3_l1hit[pass] = sa.hot_hits - sb.hot_hits;
      m3_cold[pass] = sa.cold_loads - sb.cold_loads;
      m3_evicts[pass] = sa.evictions - sb.evictions;
    }

    const uint64_t total_routed3 = (uint64_t)moe3_layers * MOE_TOPK;
    assert(m3_cold[0] == total_routed3);
    assert(m3_dma[0] == total_routed3 * ms3_0.expert_bytes_aligned);
    if (!bounded_l2_thrash) {
      assert(m3_dma[1] == 0ULL && m3_dma[2] == 0ULL);
      /* Pass 1 promotes MOE_HOT_SLOTS (16) experts into GPU-Native HostCached L1;
       * Pass 2 serves those 16 from HostCached L1 + remaining from ImportedHost L2! */
      assert(m3_l1hit[2] == (uint64_t)MOE_HOT_SLOTS);
      assert(m3_l2zc[2] == total_routed3 - (uint64_t)MOE_HOT_SLOTS);
    } else {
      /* 64L bounded 128 MiB L2 (151 slots < 512 active experts = 3.38x L2 overcommit):
       * proves continuous L2 CLOCK eviction + NVMe re-DMA streaming with 0 errors! */
      assert(m3_evicts[0] > 300ULL);
      assert(m3_cold[1] > 300ULL);
    }

    float worst3_err = 0.0f;
    for (uint32_t l = 0U; l < moe3_layers; ++l) {
      for (uint32_t s = 0U; s < MOE_TOPK; ++s) {
        fill_q4k_expert(l, routed3[l][s], lbuf3);
        const float* got = (const float*)o3_host + ((size_t)l * MOE_TOPK + s) * MOE_N;
        for (uint32_t r = 0U; r < MOE_N; ++r) {
          const float ref = cpu_q4k_row_dot(lbuf3 + (size_t)r * Q4K_ROW_BYTES, x3);
          const float err = fabsf(got[r] - ref);
          if (err > worst3_err) worst3_err = err;
        }
      }
    }
    assert(isfinite(worst3_err) && worst3_err < 1e-3f);

    const double nvme3_mib =
        ((double)moe3_layers * MOE_EXPERTS * EXPERT_BYTES) / (1024.0 * 1024.0);
    const double f16_exp_bytes = (double)MOE_K * (double)MOE_N * 2.0; /* 3.0 MiB/expert */
    const double nvme3_f16_gib =
        ((double)moe3_layers * MOE_EXPERTS * f16_exp_bytes) / (1024.0 * 1024.0 * 1024.0);
    const double active_phys_gib = (double)m3_dma[0] / (1024.0 * 1024.0 * 1024.0);
    const double active_f16_gib =
        ((double)total_routed3 * f16_exp_bytes) / (1024.0 * 1024.0 * 1024.0);

    printf("\n=== LIVE 3-Tier EXTREME OVERCOMMIT Q4_K MoE (%uL: NVMe <-> %llu MiB L2 <-> 13.5 MiB HostCached L1) ===\n",
           moe3_layers, (unsigned long long)(l2_cap_bytes / (1024ULL * 1024ULL)));
    printf("  Overcommit: %uL x %u Q4_K experts = %.1f MiB NVMe (%.2f GiB F16-eq) over %.1f MiB HostCached L1\n"
           "              -> %.1fx physical / %.1fx F16-equiv L1 overcommit%s (L2 @ 0x%llx, store=%.1f ms)\n",
           moe3_layers, MOE_EXPERTS, nvme3_mib, nvme3_f16_gib, hot_mib,
           nvme3_mib / hot_mib, (nvme3_f16_gib * 1024.0) / hot_mib,
           bounded_l2_thrash ? " + 3.4x BOUNDED-L2 THRASH!" : "!",
           (unsigned long long)ms3_0.l2_gpu_va, (double)st3_us / 1000.0);
    printf("  Pass 0 (Cold NVMe->L2 Direct DMA): %.2f ms | DMA=%.1f MiB (%.1f MiB F16-eq, evicts=%llu) | phys=%.2f GB/s | F16-eq=%.2f GB/s\n",
           m3_ms[0], (double)m3_dma[0] / (1024.0 * 1024.0), active_f16_gib * 1024.0,
           (unsigned long long)m3_evicts[0],
           active_phys_gib / (m3_ms[0] / 1000.0), active_f16_gib / (m3_ms[0] / 1000.0));
    if (!bounded_l2_thrash) {
      printf("  Pass 2 (Active L1+L2 Zero-Copy):   %.2f ms | 0 B copy, 0 B DMA (%llu HostCached L1 + %llu L2 zc_hits) | phys=%.2f GB/s | F16-eq=%.2f GB/s\n",
             m3_ms[2], (unsigned long long)m3_l1hit[2], (unsigned long long)m3_l2zc[2],
             active_phys_gib / (m3_ms[2] / 1000.0), active_f16_gib / (m3_ms[2] / 1000.0));
    } else {
      printf("  Pass 1 (Bounded-L2 Thrash Stream): %.2f ms | DMA=%.1f MiB (%llu faults, %llu evicts, %llu L2 zc_hits) | phys=%.2f GB/s | F16-eq=%.2f GB/s\n",
             m3_ms[1], (double)m3_dma[1] / (1024.0 * 1024.0), (unsigned long long)m3_cold[1],
             (unsigned long long)m3_evicts[1], (unsigned long long)m3_l2zc[1],
             ((double)m3_dma[1] / (1024.0 * 1024.0 * 1024.0)) / (m3_ms[1] / 1000.0),
             active_f16_gib / (m3_ms[1] / 1000.0));
    }
    printf("  Accuracy:   %u floats verified vs f64 Q4_K CPU ref | worst_err=%.3e (PASS)\n",
           moe3_layers * MOE_TOPK * MOE_N, (double)worst3_err);

    mf_vk_direct_free(id3_host, (size_t)moe3_layers * id3_stride);
    mf_vk_direct_free(o3_host, (size_t)moe3_layers * o3_layer_bytes);
    mf_vk_direct_free(x3_host, MOE_K * sizeof(float));
    free(lbuf3);
    mf_moe_tier_close(tier3);
    mf_vk_direct_free(l1_bo_host, l1_bo_bytes);
    char seg3[512];
    snprintf(seg3, sizeof(seg3), "%s/moe_experts.seg", t3_dir);
    unlink(seg3);
    rmdir(t3_dir);
  }

  /* ============================================================================
   * Phase 5: LIVE 3-Tier Q6_K (ffn_down_exps, 1,260 KiB/expert) MoE Verification
   * (16L x 64 Q6_K experts = 1,260 MiB NVMe / 3.00 GiB F16-eq over 19.7 MiB
   * GPU-Native HostCached L1 = 64.0x phys / 156.0x F16-eq + 256 MiB Zero-Copy L2):
   * proves real Q4_K_M down_exps 2-block 64-bit Q6_K GPU + 8-wave NVMe bandwidth!
   * ============================================================================ */
  {
    enum { Q6K_LAYERS = 16U };
    char t6_tmpl[512];
    char* t6_dir = make_temp_dir(t6_tmpl, sizeof(t6_tmpl), "moeq6k_l2zc");
    assert(t6_dir != NULL);

    const size_t q6_exp_al = ((size_t)Q6K_EXPERT_BYTES + 4095U) & ~((size_t)4095U);
    const size_t q6_l1_bytes = (size_t)MOE_HOT_SLOTS * q6_exp_al;
    void* q6_l1_host = NULL;
    uint64_t q6_l1_va = 0ULL;
    assert(mf_vk_direct_alloc_host_cached(q6_l1_bytes, &q6_l1_host, &q6_l1_va) == 0);

    mf_moe_tier_opts_t m6opts;
    mf_moe_tier_opts_init_default(&m6opts, t6_dir, Q6K_LAYERS, MOE_EXPERTS, Q6K_EXPERT_BYTES);
    m6opts.explicit_config = &cfg;
    m6opts.gpu_register = vk_gpu_reg;
    m6opts.gpu_unregister = vk_gpu_unreg;
    m6opts.hot_expert_slots = MOE_HOT_SLOTS;
    m6opts.l2_cache_bytes = 256ULL * 1024ULL * 1024ULL;
    m6opts.l2_gpu_direct = 1U;
    m6opts.l1_external_host_ptr = q6_l1_host;
    m6opts.l1_external_gpu_va = q6_l1_va;
    m6opts.l1_promote_threshold = 2U;

    mf_moe_tier_t* tier6 = NULL;
    assert(mf_moe_tier_open(&m6opts, &tier6) == MF_KV_OK && tier6 != NULL);
    mf_moe_tier_stats_t ms6_0;
    mf_moe_tier_get_stats(tier6, &ms6_0);
    assert(ms6_0.gpu_va_registered == 1U && ms6_0.base_gpu_va == q6_l1_va);
    assert(ms6_0.l2_gpu_va_registered == 1U && ms6_0.l2_gpu_va != 0ULL);

    uint8_t* lbuf6 = (uint8_t*)malloc((size_t)MOE_EXPERTS * (size_t)Q6K_EXPERT_BYTES);
    assert(lbuf6 != NULL);
    const uint64_t t_st6 = now_us();
    for (uint32_t l = 0U; l < Q6K_LAYERS; ++l) {
      for (uint32_t e = 0U; e < MOE_EXPERTS; ++e) {
        fill_q6k_expert(l, e, lbuf6 + (size_t)e * (size_t)Q6K_EXPERT_BYTES);
      }
      assert(mf_moe_tier_store_experts_batch(tier6, l, 0U, MOE_EXPERTS, lbuf6,
                                             Q6K_EXPERT_BYTES, Q6K_EXPERT_BYTES) == MF_KV_OK);
    }
    const uint64_t st6_us = now_us() - t_st6;

    void* x6_host = NULL;
    uint64_t x6_va = 0ULL;
    assert(mf_vk_direct_alloc(MOE_K * sizeof(float), &x6_host, &x6_va) == 0);
    float* x6 = (float*)x6_host;
    for (uint32_t k = 0U; k < MOE_K; ++k) {
      x6[k] = (float)(((int)((k * 23U + 7U) % 89U)) - 44) * 0.02f;
    }
    const size_t o6_layer_bytes = (size_t)MOE_N * MOE_TOPK * sizeof(float);
    const size_t id6_stride = 64U;
    void* o6_host = NULL;
    uint64_t o6_va = 0ULL;
    assert(mf_vk_direct_alloc((size_t)Q6K_LAYERS * o6_layer_bytes, &o6_host, &o6_va) == 0);
    void* id6_host = NULL;
    uint64_t id6_va = 0ULL;
    assert(mf_vk_direct_alloc((size_t)Q6K_LAYERS * id6_stride, &id6_host, &id6_va) == 0);

    uint32_t routed6[Q6K_LAYERS][MOE_TOPK];
    for (uint32_t l = 0U; l < Q6K_LAYERS; ++l) {
      for (uint32_t s = 0U; s < MOE_TOPK; ++s) {
        routed6[l][s] = ((l * 5U + s * 7U + 1U) % MOE_EXPERTS);
      }
    }

    double m6_ms[3] = {0.0, 0.0, 0.0};
    uint64_t m6_dma[3] = {0ULL, 0ULL, 0ULL};
    uint64_t m6_l2zc[3] = {0ULL, 0ULL, 0ULL};
    uint64_t m6_l1hit[3] = {0ULL, 0ULL, 0ULL};
    for (int pass = 0; pass < 3; ++pass) {
      mf_moe_tier_stats_t sb;
      mf_moe_tier_get_stats(tier6, &sb);
      const uint64_t t0 = now_us();
      mf_vk_queue_set_graph_async(true);
      enum { Q6_DEPTH = 6U };
      mf_moe_prefetch_handle_t ph6[8];
      uint32_t m_pushed = 0U;
      while (m_pushed < Q6_DEPTH && m_pushed < Q6K_LAYERS) {
        assert(mf_moe_tier_begin_prefetch(tier6, m_pushed, routed6[m_pushed], MOE_TOPK,
                                          0ULL, &ph6[m_pushed & 7U]) == MF_KV_OK);
        m_pushed++;
      }
      for (uint32_t l = 0U; l < Q6K_LAYERS; ++l) {
        mf_moe_expert_view_t views6[MOE_TOPK];
        assert(mf_moe_tier_finish_prefetch(tier6, &ph6[l & 7U], views6) == MF_KV_OK);
        if (m_pushed < Q6K_LAYERS) {
          assert(mf_moe_tier_begin_prefetch(tier6, m_pushed, routed6[m_pushed], MOE_TOPK,
                                            0ULL, &ph6[m_pushed & 7U]) == MF_KV_OK);
          m_pushed++;
        }
        int32_t* ids = (int32_t*)((uint8_t*)id6_host + (size_t)l * id6_stride);
        for (uint32_t s = 0U; s < MOE_TOPK; ++s) {
          ids[s] = (int32_t)views6[s].hot_slot_id;
        }
        mf_compute_mul_mat_id_l2_request req6;
        memset(&req6, 0, sizeof(req6));
        req6.base.dst = o6_va + (uint64_t)l * (uint64_t)o6_layer_bytes;
        req6.base.as = ms6_0.base_gpu_va;
        req6.base.b = x6_va;
        req6.base.ids = id6_va + (uint64_t)l * (uint64_t)id6_stride;
        req6.base.as_nb1 = Q6K_ROW_BYTES;
        req6.base.as_nb2 = ms6_0.expert_bytes_aligned;
        req6.base.b_nb1 = MOE_K * sizeof(float);
        req6.base.b_nb2 = MOE_K * sizeof(float);
        req6.base.ids_nb1 = MOE_TOPK * sizeof(int32_t);
        req6.base.dst_nb1 = MOE_N * sizeof(float);
        req6.base.dst_nb2 = (uint64_t)MOE_TOPK * MOE_N * sizeof(float);
        req6.base.k = MOE_K;
        req6.base.n = MOE_N;
        req6.base.n_experts = MOE_HOT_SLOTS;
        req6.base.n_used = MOE_TOPK;
        req6.base.b_ne1 = 1U;
        req6.base.n_tokens = 1U;
        const uint32_t nb_flag = (l > 0U) ? 32U : 0U;
        req6.base.flags = (pass == 0) ? (5U | 16U | nb_flag) : (5U | nb_flag);
        req6.as_l2 = ms6_0.l2_gpu_va;
        req6.n_l2_experts = ms6_0.l2_expert_slots;
        assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &req6, sizeof(req6),
                                    NULL, 0U) == MF_BACKEND_SUCCESS);
      }
      assert(mf_vk_queue_flush());
      mf_vk_queue_set_graph_async(false);
      for (uint32_t l = 0U; l < Q6K_LAYERS; ++l) {
        assert(mf_moe_tier_unpin_experts(tier6, l, routed6[l], MOE_TOPK) == MF_KV_OK);
      }
      const uint64_t dt_us = now_us() - t0;
      mf_moe_tier_stats_t sa;
      mf_moe_tier_get_stats(tier6, &sa);
      assert(sa.pinned_experts == 0U);
      m6_ms[pass] = (double)dt_us / 1000.0;
      m6_dma[pass] = sa.bytes_dma_read - sb.bytes_dma_read;
      m6_l2zc[pass] = sa.l2_zero_copy_hits - sb.l2_zero_copy_hits;
      m6_l1hit[pass] = sa.hot_hits - sb.hot_hits;
    }

    assert(m6_dma[0] == (uint64_t)Q6K_LAYERS * MOE_TOPK * ms6_0.expert_bytes_aligned);
    assert(m6_dma[1] == 0ULL && m6_dma[2] == 0ULL);
    assert(m6_l1hit[2] == (uint64_t)MOE_HOT_SLOTS);
    assert(m6_l2zc[2] == (uint64_t)Q6K_LAYERS * MOE_TOPK - (uint64_t)MOE_HOT_SLOTS);

    float worst6_err = 0.0f;
    for (uint32_t l = 0U; l < Q6K_LAYERS; ++l) {
      for (uint32_t s = 0U; s < MOE_TOPK; ++s) {
        fill_q6k_expert(l, routed6[l][s], lbuf6);
        const float* got = (const float*)o6_host + ((size_t)l * MOE_TOPK + s) * MOE_N;
        for (uint32_t r = 0U; r < MOE_N; ++r) {
          const float ref = cpu_q6k_row_dot(lbuf6 + (size_t)r * Q6K_ROW_BYTES, x6);
          const float err = fabsf(got[r] - ref);
          if (err > worst6_err) worst6_err = err;
        }
      }
    }
    assert(isfinite(worst6_err) && worst6_err < 1e-3f);

    const double q6_nvme_mib = ((double)Q6K_LAYERS * MOE_EXPERTS * Q6K_EXPERT_BYTES) / (1024.0 * 1024.0);
    const double q6_l1_mib = (double)q6_l1_bytes / (1024.0 * 1024.0);
    const double q6_act_phys_gib = (double)m6_dma[0] / (1024.0 * 1024.0 * 1024.0);
    const double q6_act_f16_gib =
        ((double)Q6K_LAYERS * MOE_TOPK * (double)MOE_K * (double)MOE_N * 2.0) /
        (1024.0 * 1024.0 * 1024.0);
    printf("\n=== LIVE 3-Tier Q6_K MoE down_exps (16L: 8-Wave NVMe <-> 256 MiB L2 <-> %.1f MiB HostCached L1) ===\n",
           q6_l1_mib);
    printf("  Overcommit: 16L x 64 Q6_K experts = %.1f MiB NVMe (3.00 GiB F16-eq) over %.1f MiB HostCached L1\n"
           "              -> %.1fx physical / %.1fx F16-equiv L1 overcommit! (L2 @ 0x%llx, store=%.1f ms)\n",
           q6_nvme_mib, q6_l1_mib, q6_nvme_mib / q6_l1_mib, (3.0 * 1024.0) / q6_l1_mib,
           (unsigned long long)ms6_0.l2_gpu_va, (double)st6_us / 1000.0);
    printf("  Pass 0 (Cold NVMe->L2 Direct DMA): %.2f ms | DMA=%.1f MiB (%.1f MiB F16-eq) | phys=%.2f GB/s | F16-eq=%.2f GB/s\n",
           m6_ms[0], (double)m6_dma[0] / (1024.0 * 1024.0), q6_act_f16_gib * 1024.0,
           q6_act_phys_gib / (m6_ms[0] / 1000.0), q6_act_f16_gib / (m6_ms[0] / 1000.0));
    printf("  Pass 2 (Active L1+L2 Zero-Copy):   %.2f ms | 0 B copy, 0 B DMA (%llu HostCached L1 + %llu L2 zc_hits) | phys=%.2f GB/s | F16-eq=%.2f GB/s\n",
           m6_ms[2], (unsigned long long)m6_l1hit[2], (unsigned long long)m6_l2zc[2],
           q6_act_phys_gib / (m6_ms[2] / 1000.0), q6_act_f16_gib / (m6_ms[2] / 1000.0));
    printf("  Accuracy:   %u floats verified vs f64 Q6_K CPU ref | worst_err=%.3e (PASS)\n",
           Q6K_LAYERS * MOE_TOPK * MOE_N, (double)worst6_err);

    mf_vk_direct_free(id6_host, (size_t)Q6K_LAYERS * id6_stride);
    mf_vk_direct_free(o6_host, (size_t)Q6K_LAYERS * o6_layer_bytes);
    mf_vk_direct_free(x6_host, MOE_K * sizeof(float));
    free(lbuf6);
    mf_moe_tier_close(tier6);
    mf_vk_direct_free(q6_l1_host, q6_l1_bytes);
    char seg6[512];
    snprintf(seg6, sizeof(seg6), "%s/moe_experts.seg", t6_dir);
    unlink(seg6);
    rmdir(t6_dir);
  }

  printf("metaflux.vulkan-uni.moe-q4k-nvme-tier: ALL PASSED\n");
  return 0;
}
