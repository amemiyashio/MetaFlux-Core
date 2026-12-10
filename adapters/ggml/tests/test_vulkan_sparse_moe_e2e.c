/* Live Radeon 780M Vulkan-Uni P3+P4 End-to-End Verification:
 *   Part A (P3): 64K-token virtual KV sparse Top-K decode pipeline overlapped
 *                across 4 layers -> live Vulkan-Uni MF_COMPUTE_NORM directly on
 *                NVMe-DMA'd ImportedHost GPU BDAs (zero CPU copy).
 *   Part B (P4): MoE expert weight NVMe tiering (MF_KV_NS_MOE_EXPERT) -> async
 *                io_uring O_DIRECT into ImportedHost GPU BDA -> live Radeon 780M
 *                MF_COMPUTE_GEMM (dense F32 matmul C = A * B_expert^T). */
#define _GNU_SOURCE

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "metaflux/compute/vulkan_uni/direct_dispatch.h"
#include "metaflux/transports/kv_pager.h"
#include "metaflux/transports/kv_sparse_router.h"
#include "metaflux/transports/moe_tier.h"
#include "metaflux/transports/nvme_selfcheck.h"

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

static void run_p3_live_sparse_kv_gpu_test(
    const mf_nvme_optimal_config_v1* cfg) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "p3_sparse");
  assert(dir != NULL);

  /* 64K virtual tokens (256 pages/layer * 256 tok/page) x 4 layers = 64 MiB
   * virtual KV backed by 2 MiB (32-slot) ImportedHost GPU slab (32x expansion). */
  mf_kv_pager_opts_t popts;
  mf_kv_pager_opts_init_default(&popts, dir);
  popts.explicit_config = cfg;
  popts.gpu_register = vk_gpu_reg;
  popts.override_page_bytes = 65536U;
  popts.override_hot_pool_bytes = 32ULL * 65536ULL;
  popts.override_cold_cap_bytes = 96ULL * 1024ULL * 1024ULL;

  mf_kv_pager_t* pager = NULL;
  assert(mf_kv_pager_open(&popts, &pager) == MF_KV_OK);

  mf_kv_sparse_router_opts_t ropts;
  mf_kv_sparse_router_opts_init_default(&ropts, 64U, 256U);
  ropts.sink_pages = 2U;
  ropts.recent_pages = 2U;
  mf_kv_sparse_router_t* router = NULL;
  assert(mf_kv_sparse_router_create(&ropts, pager, &router) == MF_KV_OK);

  const uint64_t seq = 4096ULL;
  const uint32_t n_layers = 4U;
  const uint32_t n_pages = 256U;
  const uint32_t needles[4] = {37U, 128U, 211U, 64U};
  const uint32_t rows = 128U;
  const uint32_t hidden = 128U; /* 128 * 128 * 4B = 65536B = 1 KV page */

  float landmark[64];
  for (uint32_t l = 0U; l < n_layers; ++l) {
    for (uint32_t c = 0U; c < n_pages; ++c) {
      mf_vkv_page_id_t pid = {seq, l, c};
      mf_vkv_slot_view_t slot;
      assert(mf_kv_pager_acquire_write(pager, pid, &slot) == MF_KV_OK);
      float* fp = (float*)slot.host_ptr;
      /* Fill planted needle with known positive ramp for GPU RMSNorm verify. */
      float base_val = (float)(l + 1U) + (float)(c & 15U) * 0.1f;
      for (uint32_t i = 0U; i < rows * hidden; ++i) {
        fp[i] = base_val + (float)(i % hidden) * 0.01f;
      }
      assert(mf_kv_pager_unpin_batch(pager, &pid, 1U) == MF_KV_OK);

      for (uint32_t d = 0U; d < 64U; ++d) landmark[d] = 0.01f;
      if (c == needles[l]) {
        landmark[l * 8U] = 12.0f;
        landmark[l * 8U + 1U] = 12.0f;
      }
      assert(mf_kv_sparse_router_register_page(router, pid, landmark, 256U) ==
             MF_KV_OK);
    }
  }

  float queries[4][64];
  memset(queries, 0, sizeof(queries));
  for (uint32_t l = 0U; l < n_layers; ++l) {
    queries[l][l * 8U] = 1.0f;
    queries[l][l * 8U + 1U] = 1.0f;
  }

  void* out_host = NULL;
  uint64_t out_va = 0ULL;
  assert(mf_vk_direct_alloc(65536U, &out_host, &out_va) == 0);

  uint64_t t0 = now_us();
  mf_kv_sparse_pipeline_t pipe;
  mf_kv_sparse_pipeline_init(&pipe, pager, router);
  assert(mf_kv_sparse_pipeline_prime(&pipe, seq, 0U, queries[0], 4U, 0ULL) ==
         MF_KV_OK);

  mf_compute_context ctx = mf_vk_direct_context();
  float worst_err = 0.0f;
  for (uint32_t l = 0U; l < n_layers; ++l) {
    mf_vkv_slot_view_t slots[MF_SPARSE_MAX_SELECTED];
    uint32_t count = 0U;
    mf_kv_sparse_selection_t sel;
    int has_next = (l + 1U < n_layers) ? 1 : 0;
    assert(mf_kv_sparse_pipeline_step(
               &pipe, seq, has_next, l + 1U, has_next ? queries[l + 1U] : NULL,
               4U, 0ULL, slots, &count, &sel) == MF_KV_OK);
    assert(count == 8U && sel.dense_bypass == 0U);

    /* Locate planted needle slot and run LIVE Vulkan-Uni RMSNorm directly on
     * its ImportedHost GPU BDA (while next layer NVMe DMA is in flight!). */
    int needle_i = -1;
    for (uint32_t i = 0U; i < count; ++i) {
      if (sel.pages[i].chunk_idx == needles[l]) {
        needle_i = (int)i;
        break;
      }
    }
    assert(needle_i >= 0 && slots[needle_i].gpu_va != 0ULL);

    mf_compute_norm_request nreq;
    memset(&nreq, 0, sizeof(nreq));
    nreq.y = out_va;
    nreq.x = slots[needle_i].gpu_va;
    nreq.gamma = 0ULL;
    nreq.rows = rows;
    nreq.hidden = hidden;
    nreq.eps = 1e-5f;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_NORM, &nreq, sizeof(nreq),
                                NULL, 0U) == MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    /* Analytical check on row 0 of GPU RMSNorm output. */
    float base_val = (float)(l + 1U) + (float)(needles[l] & 15U) * 0.1f;
    double sq_sum = 0.0;
    for (uint32_t j = 0U; j < hidden; ++j) {
      double x = (double)base_val + (double)j * 0.01;
      sq_sum += x * x;
    }
    float inv_rms = (float)(1.0 / sqrt(sq_sum / (double)hidden + 1e-5));
    const float* got = (const float*)out_host;
    for (uint32_t j = 0U; j < hidden; ++j) {
      float want = (base_val + (float)j * 0.01f) * inv_rms;
      float err = fabsf(got[j] - want);
      if (err > worst_err) worst_err = err;
    }

    assert(mf_kv_sparse_pipeline_release(&pipe, &sel) == MF_KV_OK);
  }
  uint64_t dt_us = now_us() - t0;
  assert(worst_err < 1e-4f);
  printf("P3 LIVE 64K-ctx Sparse NVMe -> ImportedHost GPU BDA -> Vulkan-Uni "
         "RMSNorm: 4 layers overlapped=%llu us, worst_err=%.3e (PASS)\n",
         (unsigned long long)dt_us, (double)worst_err);

  mf_vk_direct_free(out_host, 65536U);
  mf_kv_sparse_router_destroy(router);
  mf_kv_pager_close(pager);
  char seg[512];
  snprintf(seg, sizeof(seg), "%s/vkv_cold.seg", dir);
  unlink(seg);
  rmdir(dir);
}

static void run_p4_live_moe_nvme_gemm_test(
    const mf_nvme_optimal_config_v1* cfg) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "p4_moe");
  assert(dir != NULL);

  /* 4 layers x 16 experts x (128x128 F32 = 64 KiB) cold weights on NVMe,
   * backed by 8 hot ImportedHost GPU slots (8x over-subscription). */
  const uint32_t M = 16U;
  const uint32_t N = 128U;
  const uint32_t K = 128U;
  const uint32_t expert_bytes = N * K * (uint32_t)sizeof(float); /* 65536 B */

  mf_moe_tier_opts_t mopts;
  mf_moe_tier_opts_init_default(&mopts, dir, 4U, 16U, expert_bytes);
  mopts.explicit_config = cfg;
  mopts.gpu_register = vk_gpu_reg;
  mopts.hot_expert_slots = 8U;
  mopts.verify_crc32_on_load = 1U;

  mf_moe_tier_t* tier = NULL;
  assert(mf_moe_tier_open(&mopts, &tier) == MF_KV_OK);

  float* w_tmp = (float*)malloc(expert_bytes);
  assert(w_tmp != NULL);
  for (uint32_t l = 0U; l < 4U; ++l) {
    for (uint32_t e = 0U; e < 16U; ++e) {
      for (uint32_t r = 0U; r < N; ++r) {
        for (uint32_t c = 0U; c < K; ++c) {
          /* Deterministic low-magnitude weights so F32 GEMM stays exact. */
          w_tmp[r * K + c] =
              ((float)((l * 17U + e * 7U + r + c) % 19U) - 9.0f) * 0.02f;
        }
      }
      assert(mf_moe_tier_store_expert(tier, l, e, w_tmp, expert_bytes) ==
             MF_KV_OK);
    }
  }
  free(w_tmp);

  void* a_host = NULL;
  void* c_host = NULL;
  uint64_t a_va = 0ULL;
  uint64_t c_va = 0ULL;
  assert(mf_vk_direct_alloc(M * K * sizeof(float), &a_host, &a_va) == 0);
  assert(mf_vk_direct_alloc(M * N * sizeof(float), &c_host, &c_va) == 0);
  float* A = (float*)a_host;
  for (uint32_t i = 0U; i < M * K; ++i) {
    A[i] = ((float)(i % 13U) - 6.0f) * 0.05f;
  }

  /* Stream Top-2 cold experts per layer asynchronously from NVMe into
   * ImportedHost GPU BDAs and run LIVE Vulkan-Uni MF_COMPUTE_GEMM! */
  mf_compute_context ctx = mf_vk_direct_context();
  mf_moe_prefetch_handle_t handles[2];
  uint32_t routed[4][2] = {{3U, 11U}, {0U, 15U}, {5U, 9U}, {2U, 14U}};

  uint64_t t0 = now_us();
  assert(mf_moe_tier_begin_prefetch(tier, 0U, routed[0], 2U, 0ULL,
                                    &handles[0]) == MF_KV_OK);

  float worst_gemm_err = 0.0f;
  for (uint32_t l = 0U; l < 4U; ++l) {
    mf_moe_prefetch_handle_t* cur = &handles[l & 1U];
    mf_moe_prefetch_handle_t* next = &handles[(l + 1U) & 1U];
    mf_moe_expert_view_t views[2];
    assert(mf_moe_tier_finish_prefetch(tier, cur, views) == MF_KV_OK);
    if (l + 1U < 4U) {
      assert(mf_moe_tier_begin_prefetch(tier, l + 1U, routed[l + 1U], 2U, 0ULL,
                                        next) == MF_KV_OK);
    }

    for (uint32_t k = 0U; k < 2U; ++k) {
      assert(views[k].gpu_va != 0ULL);
      memset(c_host, 0, M * N * sizeof(float));

      mf_compute_dense_f32_matmul_request greq;
      memset(&greq, 0, sizeof(greq));
      greq.c = c_va;
      greq.a = a_va;
      greq.b = views[k].gpu_va; /* DIRECT NVMe-streamed ImportedHost GPU BDA! */
      greq.m = M;
      greq.n = N;
      greq.k = K;
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &greq, sizeof(greq),
                                  NULL, 0U) == MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());

      const float* B = (const float*)views[k].host_ptr;
      const float* C = (const float*)c_host;
      for (uint32_t r = 0U; r < M; ++r) {
        for (uint32_t col = 0U; col < N; ++col) {
          float acc = 0.0f;
          for (uint32_t d = 0U; d < K; ++d) {
            acc += A[r * K + d] * B[col * K + d];
          }
          float err = fabsf(C[r * N + col] - acc);
          if (err > worst_gemm_err) worst_gemm_err = err;
        }
      }
    }
    assert(mf_moe_tier_unpin_experts(tier, l, routed[l], 2U) == MF_KV_OK);
  }
  uint64_t dt_us = now_us() - t0;
  assert(worst_gemm_err < 1e-4f);
  printf("P4 LIVE MoE Expert NVMe -> ImportedHost GPU BDA -> Vulkan-Uni GEMM "
         "(16x128x128 x 8 experts): elapsed=%llu us, worst_err=%.3e (PASS)\n",
         (unsigned long long)dt_us, (double)worst_gemm_err);

  mf_vk_direct_free(c_host, M * N * sizeof(float));
  mf_vk_direct_free(a_host, M * K * sizeof(float));
  mf_moe_tier_close(tier);
  char seg[512];
  snprintf(seg, sizeof(seg), "%s/moe_experts.seg", dir);
  unlink(seg);
  rmdir(dir);
}

static float yarn_corr_dim_ref(int n_dims, int n_ctx_orig, float n_rot, float base) {
  return (float)n_dims * logf((float)n_ctx_orig / (n_rot * 6.28318530717958647692f)) /
         (2.0f * logf(base));
}

static void run_gpu_yarn_rope_parity_test(void) {
  const uint32_t n_tokens = 6U;
  const uint32_t n_head = 4U;
  const uint32_t head_dim = 128U;
  const uint32_t pairs = head_dim / 2U;
  const uint32_t rows = n_tokens * n_head;
  const int n_ctx_orig = 32768;
  const float freq_base = 1000000.0f;
  const float freq_scale = 0.5f;
  const float ext_factor = 1.0f;
  const float beta_fast = 32.0f;
  const float beta_slow = 1.0f;
  const float mscale = 1.0f + 0.1f * logf(1.0f / freq_scale);
  float corr_low = floorf(yarn_corr_dim_ref((int)head_dim, n_ctx_orig, beta_fast, freq_base));
  float corr_high = ceilf(yarn_corr_dim_ref((int)head_dim, n_ctx_orig, beta_slow, freq_base));
  if (corr_low < 0.0f) corr_low = 0.0f;
  if (corr_high > (float)(head_dim - 1U)) corr_high = (float)(head_dim - 1U);

  void *src_host = NULL, *dst_host = NULL, *pos_host = NULL;
  uint64_t src_va = 0ULL, dst_va = 0ULL, pos_va = 0ULL;
  const size_t x_bytes = (size_t)rows * head_dim * sizeof(float);
  const size_t p_bytes = 4096U;
  assert(mf_vk_direct_alloc_host_cached(x_bytes, &src_host, &src_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(x_bytes, &dst_host, &dst_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(p_bytes, &pos_host, &pos_va) == 0);

  float* x = (float*)src_host;
  float* y = (float*)dst_host;
  int32_t* pos = (int32_t*)pos_host;
  const int32_t test_pos[6] = {0, 17, 1024, 32767, 49152, 65535};
  for (uint32_t t = 0U; t < n_tokens; ++t) pos[t] = test_pos[t];
  for (uint32_t i = 0U; i < rows * head_dim; ++i) {
    x[i] = sinf((float)i * 0.137f) * 0.8f + cosf((float)i * 0.053f) * 0.25f;
    y[i] = 0.0f;
  }

  mf_compute_rope_yarn_request yreq;
  memset(&yreq, 0, sizeof(yreq));
  yreq.base.dst = dst_va;
  yreq.base.src = src_va;
  yreq.base.rows = rows;
  yreq.base.n_head = n_head;
  yreq.base.head_dim = head_dim;
  yreq.base.n_dims = head_dim;
  yreq.base.n_tokens = n_tokens;
  yreq.base.positions = pos;
  yreq.base.freq_base = freq_base;
  yreq.base.freq_scale = freq_scale;
  yreq.base.attn_factor = mscale;
  yreq.base.positions_va = pos_va;
  yreq.ext_factor = ext_factor;
  yreq.corr_low = corr_low;
  yreq.corr_high = corr_high;

  mf_compute_context ctx = mf_vk_direct_context();
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &yreq, sizeof(yreq),
                              NULL, 0U) == MF_BACKEND_SUCCESS);
  assert(mf_vk_queue_flush());

  const float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
  float worst = 0.0f;
  for (uint32_t t = 0U; t < n_tokens; ++t) {
    float theta = (float)pos[t];
    for (uint32_t j = 0U; j < pairs; ++j) {
      const float theta_interp = freq_scale * theta;
      const float span = fmaxf(0.001f, corr_high - corr_low);
      const float ry = ((float)j - corr_low) / span;
      const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, ry))) * ext_factor;
      const float angle = theta_interp * (1.0f - ramp_mix) + theta * ramp_mix;
      const float c = cosf(angle) * mscale;
      const float s = sinf(angle) * mscale;
      for (uint32_t h = 0U; h < n_head; ++h) {
        const size_t base = ((size_t)t * n_head + h) * head_dim;
        const float ref0 = x[base + j] * c - x[base + j + pairs] * s;
        const float ref1 = x[base + j] * s + x[base + j + pairs] * c;
        const float e0 = fabsf(y[base + j] - ref0);
        const float e1 = fabsf(y[base + j + pairs] - ref1);
        if (e0 > worst) worst = e0;
        if (e1 > worst) worst = e1;
      }
      theta *= theta_scale;
    }
  }
  printf("GPU-Native YaRN RoPE Parity (pos=0..65535, 2x scale): worst_err=%.3e (PASS)\n",
         (double)worst);
  fflush(stdout);
  assert(worst < 1e-4f);

  (void)mf_vk_direct_free(pos_host, p_bytes);
  (void)mf_vk_direct_free(dst_host, x_bytes);
  (void)mf_vk_direct_free(src_host, x_bytes);
}

int main(void) {
  if (mf_vk_direct_init() != 0) {
    fprintf(stderr, "test_vulkan_sparse_moe_e2e: Vulkan-Uni init failed\n");
    return 1;
  }

  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "p34_cfg");
  assert(dir != NULL);

  mf_nvme_resolve_opts_t ropts;
  memset(&ropts, 0, sizeof(ropts));
  ropts.probe.target_dir = dir;
  ropts.probe.quick_mode = 1U;
  mf_nvme_policy_bounds_init_default(&ropts.bounds);
  ropts.cache_dir = dir;
  ropts.allow_auto_calibrate = 1U;
  ropts.save_cache = 0U;
  ropts.apply_env_overrides = 1U;

  mf_nvme_optimal_config_v1 cfg;
  mf_nvme_selfcheck_report_v1 rep;
  assert(mf_nvme_resolve_runtime_config(&ropts, &cfg, &rep) == 0);
  char summary[512];
  mf_nvme_format_summary(&rep, summary, sizeof(summary));
  printf("Self-check: %s\n", summary);
  rmdir(dir);

  run_gpu_yarn_rope_parity_test();
  run_p3_live_sparse_kv_gpu_test(&cfg);
  run_p4_live_moe_nvme_gemm_test(&cfg);
  printf("metaflux.vulkan-uni.kv-sparse-moe-e2e: ALL PASSED\n");
  return 0;
}
