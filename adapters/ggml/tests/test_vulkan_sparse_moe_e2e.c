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

#include "metaflux/compute/kernels/vulkan/direct_dispatch.h"
#include "metaflux/storage/kvstore/kv_pager.h"
#include "metaflux/storage/kvstore/kv_sparse_router.h"
#include "metaflux/storage/kvstore/moe_tier.h"
#include "metaflux/storage/blockio/nvme_selfcheck.h"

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

static uint16_t test_f32_to_f16(float x) {
  uint32_t u = 0U;
  memcpy(&u, &x, sizeof(u));
  uint32_t sign = (u >> 16) & 0x8000U;
  int32_t exp = (int32_t)((u >> 23) & 0xFFU) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFU;
  if (exp <= 0) return (uint16_t)sign;
  if (exp >= 31) return (uint16_t)(sign | 0x7C00U);
  return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000U) >> 13));
}

static float test_f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
  uint32_t exp = (uint32_t)(h >> 10) & 0x1FU;
  uint32_t mant = (uint32_t)(h & 0x3FFU);
  uint32_t u = 0U;
  if (exp == 0U) {
    u = sign;
  } else if (exp == 31U) {
    u = sign | 0x7F800000U | (mant << 13);
  } else {
    u = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float f = 0.0f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

static void fill_sylvester_hadamard(float* h, uint32_t dim);
static void cpu_fwht_f64(const float* in, double* out, uint32_t dim, double scale);

static void run_gpu_quant_coopmat_flash_attn_parity_test(void) {
  /* Full BR=64 (pack_heads=1), 17..32 (pack_heads=2), 16 (pack_heads=4), and BR=128/BC=64 (260 -> 2 full + 4-row tail at n_kv=2624). */
  const uint32_t n_q_cases[4] = {64U, 20U, 16U, 260U};
  const uint32_t n_kv_cases[4] = {192U, 192U, 192U, 2624U};
  const uint32_t n_kv_max = 2624U;
  const uint32_t n_head = 8U;
  const uint32_t n_head_kv = 2U;
  const uint32_t dv = 128U;
  const uint32_t group = n_head / n_head_kv;
  const float scale = 1.0f / sqrtf((float)dv);

  const size_t q_bytes = (size_t)260U * n_head * dv * sizeof(float);
  const size_t o_bytes = q_bytes;
  void *q_host = NULL, *o_host = NULL;
  uint64_t q_va = 0ULL, o_va = 0ULL;
  assert(mf_vk_direct_alloc_host_cached(q_bytes, &q_host, &q_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(o_bytes, &o_host, &o_va) == 0);

  float* q = (float*)q_host;
  for (uint32_t i = 0U; i < 260U * n_head * dv; ++i) {
    q[i] = sinf((float)i * 0.071f) * 0.45f + cosf((float)i * 0.029f) * 0.25f;
  }

  float* k_ref = (float*)malloc((size_t)n_kv_max * n_head_kv * dv * sizeof(float));
  float* v_ref = (float*)malloc((size_t)n_kv_max * n_head_kv * dv * sizeof(float));
  assert(k_ref != NULL && v_ref != NULL);

  for (uint32_t ci = 0U; ci < 4U; ++ci) {
    const uint32_t n_q = n_q_cases[ci];
    const uint32_t n_kv = n_kv_cases[ci];
    for (uint32_t fmt = 0U; fmt < 3U; ++fmt) {
      if (ci >= 1U && fmt != 2U) continue; /* test GQA-packed pack_heads=2/4 on mixed K=Q8_0/V=Q4_0 */
    const int k_is_q4 = (fmt == 1U);
    const int v_is_q4 = (fmt == 1U || fmt == 2U);
    const int split_kv = (fmt == 2U);
    const size_t k_blk_bytes = k_is_q4 ? 18U : 34U;
    const size_t v_blk_bytes = v_is_q4 ? 18U : 34U;
    const size_t k_row_bytes = 4U * k_blk_bytes;
    const size_t v_row_bytes = 4U * v_blk_bytes;
    const size_t k_st_g = k_row_bytes;
    const size_t k_st_k = (size_t)n_head_kv * k_row_bytes;
    const size_t v_st_g = v_row_bytes;
    const size_t v_st_k = (size_t)n_head_kv * v_row_bytes;
    const size_t k_bytes = (size_t)n_kv * k_st_k;
    const size_t v_bytes = (size_t)n_kv * v_st_k;

    void *k_host = NULL, *v_host = NULL;
    uint64_t k_va = 0ULL, v_va = 0ULL;
    assert(mf_vk_direct_alloc_host_cached(k_bytes, &k_host, &k_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(v_bytes, &v_host, &v_va) == 0);
    uint8_t* kb = (uint8_t*)k_host;
    uint8_t* vb = (uint8_t*)v_host;

    for (uint32_t t = 0U; t < n_kv; ++t) {
      for (uint32_t g = 0U; g < n_head_kv; ++g) {
        for (uint32_t b = 0U; b < 4U; ++b) {
          uint8_t* kp = kb + (size_t)t * k_st_k + (size_t)g * k_st_g + b * k_blk_bytes;
          uint8_t* vp = vb + (size_t)t * v_st_k + (size_t)g * v_st_g + b * v_blk_bytes;
          const float kd_raw = 0.012f + 0.004f * (float)((t + g + b) & 7U);
          const float vd_raw = 0.015f + 0.003f * (float)((t * 3U + g + b) & 7U);
          const uint16_t kd_h = test_f32_to_f16(kd_raw);
          const uint16_t vd_h = test_f32_to_f16(vd_raw);
          const float kd = test_f16_to_f32(kd_h);
          const float vd = test_f16_to_f32(vd_h);
          memcpy(kp, &kd_h, 2U);
          memcpy(vp, &vd_h, 2U);
          float* kr = k_ref + ((size_t)t * n_head_kv + g) * dv + b * 32U;
          float* vr = v_ref + ((size_t)t * n_head_kv + g) * dv + b * 32U;
          if (!k_is_q4) {
            int8_t* kq = (int8_t*)(kp + 2U);
            for (uint32_t e = 0U; e < 32U; ++e) {
              const int8_t kv_i = (int8_t)(((int)((t * 17U + g * 31U + b * 13U + e * 7U) % 121U)) - 60);
              kq[e] = kv_i;
              kr[e] = kd * (float)kv_i;
            }
          } else {
            uint8_t* kq = kp + 2U;
            for (uint32_t e = 0U; e < 16U; ++e) {
              const uint8_t klo = (uint8_t)((t * 7U + g * 5U + b * 3U + e) & 15U);
              const uint8_t khi = (uint8_t)((t * 11U + g * 3U + b * 7U + e + 5U) & 15U);
              kq[e] = (uint8_t)(klo | (khi << 4));
              kr[e] = kd * (float)((int)klo - 8);
              kr[16U + e] = kd * (float)((int)khi - 8);
            }
          }
          if (!v_is_q4) {
            int8_t* vq = (int8_t*)(vp + 2U);
            for (uint32_t e = 0U; e < 32U; ++e) {
              const int8_t vv_i = (int8_t)(((int)((t * 23U + g * 19U + b * 11U + e * 5U) % 121U)) - 60);
              vq[e] = vv_i;
              vr[e] = vd * (float)vv_i;
            }
          } else {
            uint8_t* vq = vp + 2U;
            for (uint32_t e = 0U; e < 16U; ++e) {
              const uint8_t vlo = (uint8_t)((t * 13U + g * 9U + b * 5U + e + 2U) & 15U);
              const uint8_t vhi = (uint8_t)((t * 5U + g * 11U + b * 9U + e + 7U) & 15U);
              vq[e] = (uint8_t)(vlo | (vhi << 4));
              vr[e] = vd * (float)((int)vlo - 8);
              vr[16U + e] = vd * (float)((int)vhi - 8);
            }
          }
        }
      }
    }

    memset(o_host, 0, o_bytes);
    mf_compute_attention_request areq;
    memset(&areq, 0, sizeof(areq));
    areq.out = o_va;
    areq.q = q_va;
    areq.k = k_va;
    areq.v = v_va;
    areq.mask = 0ULL;
    areq.dv = dv;
    areq.n_kv = n_kv;
    areq.n_head = n_head;
    areq.n_head_kv = n_head_kv;
    areq.n_q = n_q;
    areq.scale = scale;
    areq.q_st_t = n_head * dv;
    areq.q_st_h = dv;
    areq.kv_st_k = split_kv ? n_head_kv : (uint32_t)k_st_k;
    areq.kv_st_g = split_kv ? 1U : (uint32_t)k_st_g;
    areq.mask_st_t = 0U;
    areq.out_st_h = dv;
    areq.out_st_t = n_head * dv;
    areq.mask_pass = (k_is_q4 ? 8U : 4U) | 16U |
                     (split_kv ? (512U | (v_is_q4 ? 256U : 128U)) : 0U);

    mf_compute_context ctx = mf_vk_direct_context();
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &areq, sizeof(areq),
                                NULL, 0U) == MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    const float* out = (const float*)o_host;
    const uint32_t causal_base = n_kv - n_q;
    double worst = 0.0;
    const uint32_t q_step = (n_q > 64U) ? 17U : 1U;
    double* scores = (double*)malloc((size_t)n_kv * sizeof(double));
    assert(scores != NULL);
    for (uint32_t tq = 0U; tq < n_q; tq += q_step) {
      const uint32_t k_lim = causal_base + tq + 1U;
      for (uint32_t h = 0U; h < n_head; ++h) {
        const uint32_t g = h / group;
        const float* qr = q + ((size_t)tq * n_head + h) * dv;
        double smax = -1e30;
        for (uint32_t tk = 0U; tk < k_lim; ++tk) {
          const float* kr = k_ref + ((size_t)tk * n_head_kv + g) * dv;
          double dot = 0.0;
          for (uint32_t d = 0U; d < dv; ++d) dot += (double)qr[d] * (double)kr[d];
          scores[tk] = dot * (double)scale;
          if (scores[tk] > smax) smax = scores[tk];
        }
        double denom = 0.0;
        for (uint32_t tk = 0U; tk < k_lim; ++tk) {
          scores[tk] = exp(scores[tk] - smax);
          denom += scores[tk];
        }
        const float* orow = out + ((size_t)tq * n_head + h) * dv;
        for (uint32_t d = 0U; d < dv; ++d) {
          double acc = 0.0;
          for (uint32_t tk = 0U; tk < k_lim; ++tk) {
            const float* vr = v_ref + ((size_t)tk * n_head_kv + g) * dv;
            acc += (scores[tk] / denom) * (double)vr[d];
          }
          const double err = fabs((double)orow[d] - acc);
          if (err > worst) worst = err;
        }
      }
    }
    free(scores);
    const char* tag = (fmt == 0U) ? "Q8_0" : ((fmt == 1U) ? "Q4_0" : "K=Q8_0/V=Q4_0");
    printf("WMMA CoopMat FlashAttn-2 %s KV Parity (n_q=%u, n_kv=%u, causal): worst_err=%.3e (PASS)\n",
           tag, n_q, n_kv, worst);
    fflush(stdout);
    assert(worst < 2.5e-3);

    /* Directly exercise SPEC_FAST_Q8K_Q4V=1 (no-FWHT) & =2 (FWHT64) on BR=64 & BR=128! */
    if (fmt == 2U && (ci == 0U || ci == 3U)) {
      const size_t q16_bytes = (size_t)n_q * n_head * dv * sizeof(uint16_t);
      void *q16_host = NULL, *o16_host = NULL, *h64_host = NULL;
      uint64_t q16_va = 0ULL, o16_va = 0ULL, h64_va = 0ULL;
      assert(mf_vk_direct_alloc_host_cached(q16_bytes, &q16_host, &q16_va) == 0);
      assert(mf_vk_direct_alloc_host_cached(q16_bytes, &o16_host, &o16_va) == 0);
      assert(mf_vk_direct_alloc_host_cached(64U * 64U * sizeof(float), &h64_host, &h64_va) == 0);
      fill_sylvester_hadamard((float*)h64_host, 64U);
      uint16_t* q16 = (uint16_t*)q16_host;
      for (size_t i = 0U; i < (size_t)n_q * n_head * dv; ++i) {
        q16[i] = test_f32_to_f16(q[i]);
      }
      memset(o16_host, 0, q16_bytes);
      mf_compute_attention_request areq16 = areq;
      areq16.q = q16_va;
      areq16.out = o16_va;
      areq16.mask_pass |= (2U | 32768U);
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &areq16, sizeof(areq16),
                                  NULL, 0U) == MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());
      const uint16_t* o16 = (const uint16_t*)o16_host;
      double worst16 = 0.0;
      for (uint32_t tq = 0U; tq < n_q; tq += q_step) {
        for (uint32_t h = 0U; h < n_head; ++h) {
          for (uint32_t d = 0U; d < dv; ++d) {
            const size_t idx = ((size_t)tq * n_head + h) * dv + d;
            const double err = fabs((double)test_f16_to_f32(o16[idx]) - (double)out[idx]);
            if (err > worst16) worst16 = err;
          }
        }
      }
      printf("WMMA CoopMat FlashAttn-2 Q8K_Q4V SpecConst F16 Parity (n_q=%u, n_kv=%u): worst_f16=%.3e (PASS)\n",
             n_q, n_kv, worst16);
      fflush(stdout);
      assert(worst16 < 1.5e-3);

      memset(o16_host, 0, q16_bytes);
      mf_compute_attention_hadamard_request hreq16;
      memset(&hreq16, 0, sizeof(hreq16));
      hreq16.batch.base = areq16;
      hreq16.batch.n_streams = 1U;
      hreq16.had_addr = h64_va;
      hreq16.had_dim = 64U;
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq16, sizeof(hreq16),
                                  NULL, 0U) == MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());
      double worst_fwht = 0.0;
      double ref_blk[64];
      const double sc64 = 1.0 / sqrt(64.0);
      for (uint32_t tq = 0U; tq < n_q; tq += q_step) {
        for (uint32_t h = 0U; h < n_head; ++h) {
          for (uint32_t half = 0U; half < 2U; ++half) {
            const size_t base = ((size_t)tq * n_head + h) * dv + (size_t)half * 64U;
            cpu_fwht_f64(out + base, ref_blk, 64U, sc64);
            for (uint32_t c = 0U; c < 64U; ++c) {
              const double err = fabs((double)test_f16_to_f32(o16[base + c]) - ref_blk[c]);
              if (err > worst_fwht) worst_fwht = err;
            }
          }
        }
      }
      printf("WMMA CoopMat FlashAttn-2 Q8K_Q4V+FWHT64 SpecConst F16 Parity (n_q=%u, n_kv=%u): worst_f16=%.3e (PASS)\n",
             n_q, n_kv, worst_fwht);
      fflush(stdout);
      assert(worst_fwht < 2.0e-3);
      (void)mf_vk_direct_free(h64_host, 64U * 64U * sizeof(float));
      (void)mf_vk_direct_free(o16_host, q16_bytes);
      (void)mf_vk_direct_free(q16_host, q16_bytes);
    }

    (void)mf_vk_direct_free(v_host, v_bytes);
    (void)mf_vk_direct_free(k_host, k_bytes);
    }
  }

  free(v_ref);
  free(k_ref);
  (void)mf_vk_direct_free(o_host, o_bytes);
  (void)mf_vk_direct_free(q_host, q_bytes);
}

static void run_gpu_sparse_multiquery_parity_case(uint32_t n_q, uint32_t needle_q) {
  const uint32_t n_kv = 4096U;
  const uint32_t n_head = 28U;
  const uint32_t n_head_kv = 4U;
  const uint32_t dv = 128U;
  const uint32_t needle_page = 27U; /* cold middle page: tokens 1728..1791 */
  const float scale = 1.0f / sqrtf((float)dv);

  const size_t q_bytes = (size_t)n_q * n_head * dv * sizeof(float);
  const size_t o_bytes = q_bytes;
  const size_t k_bytes = (size_t)n_kv * n_head_kv * 136U; /* Q8_0: 4 * 34 B */
  const size_t v_bytes = (size_t)n_kv * n_head_kv * 72U;  /* Q4_0: 4 * 18 B */

  void* q_host = NULL;
  void* o_host = NULL;
  void* k_host = NULL;
  void* v_host = NULL;
  uint64_t q_va = 0ULL, o_va = 0ULL, k_va = 0ULL, v_va = 0ULL;
  assert(mf_vk_direct_alloc(q_bytes, &q_host, &q_va) == 0);
  assert(mf_vk_direct_alloc(o_bytes, &o_host, &o_va) == 0);
  assert(mf_vk_direct_alloc(k_bytes, &k_host, &k_va) == 0);
  assert(mf_vk_direct_alloc(v_bytes, &v_host, &v_va) == 0);

  float* q = (float*)q_host;
  for (uint32_t t = 0U; t < n_q; ++t) {
    for (uint32_t h = 0U; h < n_head; ++h) {
      float* qr = q + ((size_t)t * n_head + h) * dv;
      for (uint32_t d = 0U; d < dv; ++d) {
        if (t == needle_q) {
          qr[d] = 1.0f;
        } else {
          /* High-norm alternating filler queries to verify cosine normalization
           * prevents filler tokens from drowning out needle_q in multi-query max. */
          qr[d] = ((d & 1U) == 0U) ? 4.0f : -4.0f;
        }
      }
    }
  }

  memset(k_host, 0, k_bytes);
  /* Q4_0 zero value = nibble 8 (0x88 packed) with d=0.5 so background V == 0.0. */
  const uint16_t d_k_needle = test_f32_to_f16(0.25f);
  const uint16_t d_v_half = test_f32_to_f16(0.5f);
  for (uint32_t t = 0U; t < n_kv; ++t) {
    const int is_needle = ((t >> 6U) == needle_page);
    for (uint32_t g = 0U; g < n_head_kv; ++g) {
      uint8_t* kp = (uint8_t*)k_host + ((size_t)t * n_head_kv + g) * 136U;
      uint8_t* vp = (uint8_t*)v_host + ((size_t)t * n_head_kv + g) * 72U;
      for (uint32_t b = 0U; b < 4U; ++b) {
        uint8_t* kb = kp + b * 34U;
        uint8_t* vb = vp + b * 18U;
        if (is_needle) {
          memcpy(kb, &d_k_needle, 2U);
          memset(kb + 2U, 16, 32U); /* K = +4.0 across all dims */
          memcpy(vb, &d_v_half, 2U);
          /* low nibble = 15 -> (15-8)*0.5 = +3.5; high nibble = 4 -> (4-8)*0.5 = -2.0 */
          memset(vb + 2U, 0x4FU, 16U);
        } else {
          memcpy(vb, &d_v_half, 2U);
          memset(vb + 2U, 0x88U, 16U); /* V = 0.0 */
        }
      }
    }
  }

  mf_vk_sparse_attn_stats_t st_before, st_after;
  mf_vk_direct_sparse_attn_stats(&st_before);

  memset(o_host, 0, o_bytes);
  mf_compute_attention_request areq;
  memset(&areq, 0, sizeof(areq));
  areq.out = o_va;
  areq.q = q_va;
  areq.k = k_va;
  areq.v = v_va;
  areq.mask = 0ULL;
  areq.dv = dv;
  areq.n_kv = n_kv;
  areq.n_head = n_head;
  areq.n_head_kv = n_head_kv;
  areq.n_q = n_q;
  areq.scale = scale;
  areq.q_st_t = n_head * dv;
  areq.q_st_h = dv;
  areq.kv_st_k = n_head_kv;
  areq.kv_st_g = 1U;
  areq.mask_st_t = 0U;
  areq.out_st_h = dv;
  areq.out_st_t = n_head * dv;
  /* K=Q8_0 (bit2) | causal (bit4) | split_kv (bit9) | V=Q4_0 (bit8) */
  areq.mask_pass = 4U | 16U | 512U | 256U;

  mf_compute_context ctx = mf_vk_direct_context();
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &areq, sizeof(areq),
                              NULL, 0U) == MF_BACKEND_SUCCESS);
  assert(mf_vk_queue_flush());

  mf_vk_direct_sparse_attn_stats(&st_after);
  assert(st_after.enabled == 1U);
  assert(st_after.dispatches == st_before.dispatches + 1ULL);
  assert(st_after.tokens_evaluated == st_before.tokens_evaluated + (uint64_t)n_kv);
  assert(st_after.tokens_selected > st_before.tokens_selected &&
         (st_after.tokens_selected - st_before.tokens_selected) < (uint64_t)n_kv);

  const float* out = (const float*)o_host;
  double worst_needle = 0.0;
  for (uint32_t t = 0U; t < n_q; ++t) {
    for (uint32_t h = 0U; h < n_head; ++h) {
      const float* orow = out + ((size_t)t * n_head + h) * dv;
      for (uint32_t d = 0U; d < dv; ++d) {
        assert(isfinite(orow[d]));
        if (t == needle_q) {
          const double want = ((d & 31U) < 16U) ? 3.5 : -2.0;
          const double err = fabs((double)orow[d] - want);
          if (err > worst_needle) worst_needle = err;
        }
      }
    }
  }
  printf("GPU-Sparse Multi-Query Suffix K=Q8_0/V=Q4_0 Parity (n_q=%u, n_kv=%u->%llu, needle_p=%u): "
         "worst_err=%.3e (PASS)\n",
         n_q, n_kv, (unsigned long long)(st_after.tokens_selected - st_before.tokens_selected),
         needle_page, worst_needle);
  fflush(stdout);
  assert(worst_needle < 5e-3);

  /* Batch 59 regression: verify SPEC_FAST_Q8K_Q4V=4 (Sparse CoopMat Q8K/Q4V + FWHT64 + F16)
   * inside UniGraph capture & replay (step_params_va != 0), AND verify that an unsupported
   * had_dim=128 request declines cleanly instead of falling through to dense single-pass GQA128. */
  if (n_q == 28U) {
    const size_t h64_b = 64U * 64U * sizeof(float);
    const size_t h128_b = 128U * 128U * sizeof(float);
    const size_t of16_b = (size_t)n_q * n_head * dv * sizeof(uint16_t);
    void *h64_h = NULL, *h128_h = NULL, *ref_f16_h = NULL, *cap_f16_h = NULL;
    uint64_t h64_va = 0, h128_va = 0, ref_f16_va = 0, cap_f16_va = 0;
    assert(mf_vk_direct_alloc_host_cached(h64_b, &h64_h, &h64_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(h128_b, &h128_h, &h128_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(of16_b, &ref_f16_h, &ref_f16_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(of16_b, &cap_f16_h, &cap_f16_va) == 0);
    float* hm64 = (float*)h64_h;
    for (uint32_t r = 0U; r < 64U; ++r) {
      for (uint32_t c = 0U; c < 64U; ++c) {
        hm64[r * 64U + c] = (__builtin_popcount(r & c) & 1) ? -0.125f : 0.125f;
      }
    }
    float* hm128 = (float*)h128_h;
    const float sc128 = 1.0f / sqrtf(128.0f);
    for (uint32_t r = 0U; r < 128U; ++r) {
      for (uint32_t c = 0U; c < 128U; ++c) {
        hm128[r * 128U + c] = (__builtin_popcount(r & c) & 1) ? -sc128 : sc128;
      }
    }

    /* Reference: F32 sparse output from above -> matmul by H_64 -> F16. */
    mf_compute_dense_f32_matmul_request mreq;
    memset(&mreq, 0, sizeof(mreq));
    mreq.c = ref_f16_va;
    mreq.a = o_va;
    mreq.b = h64_va;
    mreq.m = (uint32_t)(((size_t)n_q * n_head * dv) / 64U);
    mreq.n = 64U;
    mreq.k = 64U;
    mreq.pad = 2U; /* out_f16 */
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &mreq, sizeof(mreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    mf_compute_attention_hadamard_request hreq;
    memset(&hreq, 0, sizeof(hreq));
    hreq.batch.base = areq;
    hreq.batch.base.out = cap_f16_va;
    hreq.batch.base.mask_pass = areq.mask_pass | 2U; /* out_f16 */
    hreq.batch.n_streams = 1U;
    hreq.had_addr = h64_va;
    hreq.had_dim = 64U;

    /* Warmup layer metadata outside capture so capture takes the steady-state path. */
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq, sizeof(hreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    /* Capture: first verify had_dim=128 declines cleanly (does not steal into scalar dense GQA128
     * and rolls back step_params slot), then capture SPEC_FAST_Q8K_Q4V=4 with step_params_va != 0! */
    const uint32_t cap_nkv[1] = {n_kv};
    const uint32_t cap_mst[1] = {0U};
    assert(mf_vk_step_params_update(cap_nkv, cap_mst, 1U));
    assert(mf_vk_graph_begin_capture(0U));
    mf_compute_attention_hadamard_request h128_req = hreq;
    h128_req.had_addr = h128_va;
    h128_req.had_dim = 128U;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &h128_req, sizeof(h128_req), NULL, 0U) !=
           MF_BACKEND_SUCCESS);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq, sizeof(hreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    const uint64_t cap_graph = mf_vk_graph_end_capture(true);
    assert(cap_graph != 0U);

    /* Replay captured UniGraph and verify both sparse counter increment and F16 parity. */
    mf_vk_sparse_attn_stats_t rep_before, rep_after;
    mf_vk_direct_sparse_attn_stats(&rep_before);
    memset(cap_f16_h, 0, of16_b);
    assert(mf_vk_step_params_update(cap_nkv, cap_mst, 1U));
    assert(mf_vk_graph_replay(cap_graph, true));
    assert(mf_vk_queue_flush());
    mf_vk_direct_sparse_attn_stats(&rep_after);
    assert(rep_after.dispatches == rep_before.dispatches + 1ULL);

    const uint16_t* r16 = (const uint16_t*)ref_f16_h;
    const uint16_t* c16 = (const uint16_t*)cap_f16_h;
    double worst_cap = 0.0;
    const size_t total_elems = (size_t)n_q * n_head * dv;
    for (size_t i = 0U; i < total_elems; ++i) {
      const double err = fabs((double)test_f16_to_f32(r16[i]) - (double)test_f16_to_f32(c16[i]));
      if (err > worst_cap) worst_cap = err;
    }
    printf("GPU-Sparse Multi-Query UniGraph Capture+Replay SpecConst4+FWHT64 Parity (n_q=%u, n_kv=%u): "
           "worst_err=%.3e (PASS)\n",
           n_q, n_kv, worst_cap);
    fflush(stdout);
    assert(worst_cap < 2e-3);

    mf_vk_graph_destroy(cap_graph);
    (void)mf_vk_direct_free(cap_f16_h, of16_b);
    (void)mf_vk_direct_free(ref_f16_h, of16_b);
    (void)mf_vk_direct_free(h128_h, h128_b);
    (void)mf_vk_direct_free(h64_h, h64_b);
  }

  (void)mf_vk_direct_free(v_host, v_bytes);
  (void)mf_vk_direct_free(k_host, k_bytes);
  (void)mf_vk_direct_free(o_host, o_bytes);
  (void)mf_vk_direct_free(q_host, q_bytes);
}

static void run_gpu_sparse_multiquery_parity_test(void) {
  run_gpu_sparse_multiquery_parity_case(28U, 13U); /* pack_heads=2, odd group=7 */
  run_gpu_sparse_multiquery_parity_case(12U, 5U);  /* pack_heads=4, odd group=7 */
  run_gpu_sparse_multiquery_parity_case(6U, 2U);   /* pack_heads=4, lowered n_q>=4 threshold */
}

/* Batch 71 regression: verify unified-KV multi-segment sparse suffix PAGE_ALL_ZERO_MASK
 * (bit 30) across BOTH Layer-0 (cache_pids_write) and Layer-1 (cache_pids_read).
 * Specifically places a massive future distractor on the last token of each segment's
 * final page so mask_last is 100% all-zero on that page while mask_first has -inf:
 * proves (m32 | m32_first) == 0u never falsely marks a causal tail page all-zero,
 * while historical prefix pages (both masks all-zero) take the fast bit-30 path! */
static void run_gpu_unified_suffix_page_az_parity_test(void) {
  const uint32_t n_head = 28U;
  const uint32_t n_head_kv = 4U;
  const uint32_t dv = 128U;
  const uint32_t n_kv = 4096U;
  const uint32_t seg0_len = 8U;
  const uint32_t seg1_len = 10U;
  const uint32_t n_q = seg0_len + seg1_len;
  const float scale = 1.0f / sqrtf((float)dv);

  const size_t q_bytes = (size_t)n_q * n_head * dv * sizeof(uint16_t);
  const size_t o_bytes = (size_t)n_q * n_head * dv * sizeof(float);
  const size_t k_row_b = 4U * 34U; /* Q8_0: 136 B */
  const size_t v_row_b = 4U * 18U; /* Q4_0: 72 B */
  const size_t k_bytes = (size_t)n_kv * n_head_kv * k_row_b;
  const size_t v_bytes = (size_t)n_kv * n_head_kv * v_row_b;
  const size_t mask_bytes = (size_t)n_q * n_kv * sizeof(uint16_t);

  void *q_h = NULL, *o0_h = NULL, *o1_h = NULL, *k0_h = NULL, *v0_h = NULL,
       *k1_h = NULL, *v1_h = NULL, *m_h = NULL;
  uint64_t q_va = 0, o0_va = 0, o1_va = 0, k0_va = 0, v0_va = 0,
           k1_va = 0, v1_va = 0, m_va = 0;
  assert(mf_vk_direct_alloc_host_cached(q_bytes, &q_h, &q_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(o_bytes, &o0_h, &o0_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(o_bytes, &o1_h, &o1_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(k_bytes, &k0_h, &k0_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(v_bytes, &v0_h, &v0_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(k_bytes, &k1_h, &k1_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(v_bytes, &v1_h, &v1_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(mask_bytes, &m_h, &m_va) == 0);

  uint16_t* q = (uint16_t*)q_h;
  const uint16_t one_h = test_f32_to_f16(1.0f);
  for (uint32_t t = 0U; t < n_q; ++t) {
    for (uint32_t h = 0U; h < n_head; ++h) {
      for (uint32_t d = 0U; d < dv; ++d) {
        q[((size_t)t * n_head + h) * dv + d] = one_h;
      }
    }
  }

  /* Unified-KV causal mask: seg0 covers [0, 2048) with suffix at [2040..2047];
   * seg1 covers [2048, 4096) with suffix at [4086..4095]. Note that on page 31
   * ([1984..2047]) and page 63 ([4032..4095]), mask_last is 100% 0.0 while
   * mask_first has -inf (0xFC00) on future suffix positions! */
  uint16_t* m = (uint16_t*)m_h;
  for (uint32_t r = 0U; r < n_q; ++r) {
    uint16_t* row = m + (size_t)r * n_kv;
    for (uint32_t c = 0U; c < n_kv; ++c) {
      row[c] = 0xFC00U;
    }
    if (r < seg0_len) {
      const uint32_t lim = 2048U - seg0_len + r + 1U;
      for (uint32_t c = 0U; c < lim; ++c) row[c] = 0U;
    } else {
      const uint32_t sr = r - seg0_len;
      const uint32_t lim = 4096U - seg1_len + sr + 1U;
      for (uint32_t c = 2048U; c < lim; ++c) row[c] = 0U;
    }
  }

  const uint16_t d_k_past = test_f32_to_f16(0.25f);
  const uint16_t d_k_fut = test_f32_to_f16(0.50f);
  const uint16_t d_v_half = test_f32_to_f16(0.50f);
  const uint16_t d_v_fut = test_f32_to_f16(1.00f);
  memset(k0_h, 0, k_bytes);
  memset(v0_h, 0, v_bytes);
  for (uint32_t t = 0U; t < n_kv; ++t) {
    const bool is_past_needle = (t == 10U * 64U + 5U) || (t == 42U * 64U + 7U);
    const bool is_fut_distractor = (t == 2047U) || (t == 4095U);
    for (uint32_t g = 0U; g < n_head_kv; ++g) {
      uint8_t* kp = (uint8_t*)k0_h + ((size_t)t * n_head_kv + g) * k_row_b;
      uint8_t* vp = (uint8_t*)v0_h + ((size_t)t * n_head_kv + g) * v_row_b;
      for (uint32_t b = 0U; b < 4U; ++b) {
        uint8_t* kb = kp + b * 34U;
        uint8_t* vb = vp + b * 18U;
        if (is_fut_distractor) {
          /* Massive K = +16.0, V = -8.0 at future-only suffix token (2047 / 4095). */
          memcpy(kb, &d_k_fut, 2U);
          memset(kb + 2U, 32, 32U);
          memcpy(vb, &d_v_fut, 2U);
          memset(vb + 2U, 0x00U, 16U); /* (0 - 8) * 1.0 = -8.0 */
        } else if (is_past_needle) {
          /* Strong past needle K = +4.0, V = (+3.5 / -2.0) in an all-zero prefix page. */
          memcpy(kb, &d_k_past, 2U);
          memset(kb + 2U, 16, 32U);
          memcpy(vb, &d_v_half, 2U);
          memset(vb + 2U, 0x4FU, 16U); /* lo=+3.5, hi=-2.0 */
        } else {
          memcpy(vb, &d_v_half, 2U);
          memset(vb + 2U, 0x88U, 16U); /* V = 0.0 */
        }
      }
    }
  }
  memcpy(k1_h, k0_h, k_bytes);
  memcpy(v1_h, v0_h, v_bytes);

  mf_vk_sparse_attn_stats_t st_before, st_after;
  mf_vk_direct_sparse_attn_stats(&st_before);

  mf_compute_attention_request areq;
  memset(&areq, 0, sizeof(areq));
  areq.q = q_va;
  areq.mask = m_va;
  areq.dv = dv;
  areq.n_kv = n_kv;
  areq.n_head = n_head;
  areq.n_head_kv = n_head_kv;
  areq.n_q = n_q;
  areq.scale = scale;
  areq.q_st_t = n_head * dv;
  areq.q_st_h = dv;
  areq.kv_st_k = n_head_kv;
  areq.kv_st_g = 1U;
  areq.mask_st_t = n_kv;
  areq.out_st_h = dv;
  areq.out_st_t = n_head * dv;
  /* has_mask (bit0) | K=Q8_0 (bit2) | V=Q4_0 (bit8) | split_kv (bit9) | q_is_f16 (bit15) */
  areq.mask_pass = 1U | 4U | 256U | 512U | 32768U;

  /* Dispatch Layer 0 (cache_pids_write) and Layer 1 (cache_pids_read) inside one async graph! */
  mf_compute_context ctx = mf_vk_direct_context();
  mf_vk_queue_begin_graph();
  mf_vk_queue_set_graph_async(true);
  areq.out = o0_va;
  areq.k = k0_va;
  areq.v = v0_va;
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &areq, sizeof(areq),
                              NULL, 0U) == MF_BACKEND_SUCCESS);
  areq.out = o1_va;
  areq.k = k1_va;
  areq.v = v1_va;
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &areq, sizeof(areq),
                              NULL, 0U) == MF_BACKEND_SUCCESS);
  mf_vk_queue_set_graph_async(false);
  assert(mf_vk_queue_flush());

  mf_vk_direct_sparse_attn_stats(&st_after);
  /* 2 layers x 2 segments = 4 sparse segment dispatches. */
  assert(st_after.dispatches == st_before.dispatches + 4ULL);

  for (int layer = 0; layer < 2; ++layer) {
    const float* out = (const float*)(layer == 0 ? o0_h : o1_h);
    double worst_first = 0.0;
    double worst_last = 0.0;
    const uint32_t first_rows[2] = {0U, seg0_len};
    const uint32_t last_rows[2] = {seg0_len - 1U, n_q - 1U};
    for (int s = 0; s < 2; ++s) {
      for (uint32_t h = 0U; h < n_head; ++h) {
        const float* r_first = out + ((size_t)first_rows[s] * n_head + h) * dv;
        const float* r_last = out + ((size_t)last_rows[s] * n_head + h) * dv;
        for (uint32_t d = 0U; d < dv; ++d) {
          assert(isfinite(r_first[d]) && isfinite(r_last[d]));
          const double want_first = ((d & 31U) < 16U) ? 3.5 : -2.0;
          const double err_f = fabs((double)r_first[d] - want_first);
          const double err_l = fabs((double)r_last[d] - (-8.0));
          if (err_f > worst_first) worst_first = err_f;
          if (err_l > worst_last) worst_last = err_l;
        }
      }
    }
    printf("GPU-Sparse Unified-Suffix PAGE_ALL_ZERO_MASK Parity (layer=%d, segs=2): "
           "q_first_err=%.3e q_last_err=%.3e (PASS)\n",
           layer, worst_first, worst_last);
    fflush(stdout);
    assert(worst_first < 5e-3);
    assert(worst_last < 5e-3);
  }

  (void)mf_vk_direct_free(m_h, mask_bytes);
  (void)mf_vk_direct_free(v1_h, v_bytes);
  (void)mf_vk_direct_free(k1_h, k_bytes);
  (void)mf_vk_direct_free(v0_h, v_bytes);
  (void)mf_vk_direct_free(k0_h, k_bytes);
  (void)mf_vk_direct_free(o1_h, o_bytes);
  (void)mf_vk_direct_free(o0_h, o_bytes);
  (void)mf_vk_direct_free(q_h, q_bytes);
}

/* Batch 72-73 regression: verify BR=128/BC=64 GQA head-packed (pack_heads in {8, 4, 2})
 * ggml_flash_attn_gqa128_coopmat128_sparse_q8k_q4v_fwht64 across 2 layers (cache_pids
 * write+read) with PAGE_ALL_ZERO_MASK, both F16 and F32 Q, cold-vs-warm single-slot suffix
 * landmark transition, and future causal distractors on tail pages! */
static void run_gpu_unified_suffix_cm128_sparse_case(uint32_t num_segs, uint32_t seg_len,
                                                     bool q_is_f16) {
  const uint32_t n_head = 28U;
  const uint32_t n_head_kv = 4U;
  const uint32_t dv = 128U;
  const uint32_t seg_kv = 2048U;
  const uint32_t n_kv = num_segs * seg_kv;
  const uint32_t n_q = num_segs * seg_len;
  const float scale = 1.0f / sqrtf((float)dv);

  const size_t q_bytes = (size_t)n_q * n_head * dv * (q_is_f16 ? sizeof(uint16_t) : sizeof(float));
  const size_t o_bytes = (size_t)n_q * n_head * dv * sizeof(uint16_t);
  const size_t k_row_b = 4U * 34U;
  const size_t v_row_b = 4U * 18U;
  const size_t k_bytes = (size_t)n_kv * n_head_kv * k_row_b;
  const size_t v_bytes = (size_t)n_kv * n_head_kv * v_row_b;
  const size_t mask_bytes = (size_t)n_q * n_kv * sizeof(uint16_t);
  const size_t h64_bytes = 64U * 64U * sizeof(float);

  void *q_h = NULL, *o0_h = NULL, *o1_h = NULL, *k0_h = NULL, *v0_h = NULL,
       *k1_h = NULL, *v1_h = NULL, *m_h = NULL, *h64_h = NULL;
  uint64_t q_va = 0, o0_va = 0, o1_va = 0, k0_va = 0, v0_va = 0,
           k1_va = 0, v1_va = 0, m_va = 0, h64_va = 0;
  assert(mf_vk_direct_alloc_host_cached(q_bytes, &q_h, &q_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(o_bytes, &o0_h, &o0_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(o_bytes, &o1_h, &o1_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(k_bytes, &k0_h, &k0_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(v_bytes, &v0_h, &v0_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(k_bytes, &k1_h, &k1_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(v_bytes, &v1_h, &v1_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(mask_bytes, &m_h, &m_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(h64_bytes, &h64_h, &h64_va) == 0);

  /* Exact Sylvester H_64 (normalized by 1/8) triggers FWHT64 fast path! */
  float* h64 = (float*)h64_h;
  for (uint32_t r = 0U; r < 64U; ++r) {
    for (uint32_t c = 0U; c < 64U; ++c) {
      h64[r * 64U + c] = (__builtin_popcount(r & c) & 1) ? -0.125f : 0.125f;
    }
  }

  if (q_is_f16) {
    uint16_t* q = (uint16_t*)q_h;
    const uint16_t one_h = test_f32_to_f16(1.0f);
    for (size_t i = 0U; i < (size_t)n_q * n_head * dv; ++i) q[i] = one_h;
  } else {
    float* q = (float*)q_h;
    for (size_t i = 0U; i < (size_t)n_q * n_head * dv; ++i) q[i] = 1.0f;
  }

  uint16_t* m = (uint16_t*)m_h;
  for (uint32_t s = 0U; s < num_segs; ++s) {
    const uint32_t kv_base = s * seg_kv;
    for (uint32_t sr = 0U; sr < seg_len; ++sr) {
      uint16_t* row = m + (size_t)(s * seg_len + sr) * n_kv;
      for (uint32_t c = 0U; c < n_kv; ++c) row[c] = 0xFC00U;
      const uint32_t lim = kv_base + seg_kv - seg_len + sr + 1U;
      for (uint32_t c = kv_base; c < lim; ++c) row[c] = 0U;
    }
  }

  const uint16_t d_k_past = test_f32_to_f16(0.25f);
  const uint16_t d_k_fut = test_f32_to_f16(0.50f);
  const uint16_t d_v_half = test_f32_to_f16(0.50f);
  const uint16_t d_v_fut = test_f32_to_f16(1.00f);
  memset(k0_h, 0, k_bytes);
  memset(v0_h, 0, v_bytes);
  for (uint32_t t = 0U; t < n_kv; ++t) {
    const uint32_t local_t = t % seg_kv;
    const bool is_past_needle = (local_t == 10U * 64U + 5U);
    const bool is_fut_distractor = (local_t == seg_kv - 1U);
    for (uint32_t g = 0U; g < n_head_kv; ++g) {
      uint8_t* kp = (uint8_t*)k0_h + ((size_t)t * n_head_kv + g) * k_row_b;
      uint8_t* vp = (uint8_t*)v0_h + ((size_t)t * n_head_kv + g) * v_row_b;
      for (uint32_t b = 0U; b < 4U; ++b) {
        uint8_t* kb = kp + b * 34U;
        uint8_t* vb = vp + b * 18U;
        if (is_fut_distractor) {
          memcpy(kb, &d_k_fut, 2U);
          memset(kb + 2U, 32, 32U);
          memcpy(vb, &d_v_fut, 2U);
          memset(vb + 2U, 0x00U, 16U); /* V = -8.0 */
        } else if (is_past_needle) {
          memcpy(kb, &d_k_past, 2U);
          memset(kb + 2U, 16, 32U);
          memcpy(vb, &d_v_half, 2U);
          memset(vb + 2U, 0xCCU, 16U); /* V = +2.0 constant across all 128 dims */
        } else {
          memcpy(vb, &d_v_half, 2U);
          memset(vb + 2U, 0x88U, 16U); /* V = 0.0 */
        }
      }
    }
  }
  memcpy(k1_h, k0_h, k_bytes);
  memcpy(v1_h, v0_h, v_bytes);

  mf_compute_attention_request areq;
  memset(&areq, 0, sizeof(areq));
  areq.q = q_va;
  areq.mask = m_va;
  areq.dv = dv;
  areq.n_kv = n_kv;
  areq.n_head = n_head;
  areq.n_head_kv = n_head_kv;
  areq.n_q = n_q;
  areq.scale = scale;
  areq.q_st_t = n_head * dv;
  areq.q_st_h = dv;
  areq.kv_st_k = n_head_kv;
  areq.kv_st_g = 1U;
  areq.mask_st_t = n_kv;
  areq.out_st_h = dv;
  areq.out_st_t = n_head * dv;
  /* has_mask (1) | out_f16 (2) | K=Q8_0 (4) | V=Q4_0 (256) | split_kv (512) | optional q_is_f16 (32768) */
  areq.mask_pass = 1U | 2U | 4U | 256U | 512U | (q_is_f16 ? 32768U : 0U);

  mf_compute_context ctx = mf_vk_direct_context();
  mf_compute_attention_hadamard_request hreq;
  memset(&hreq, 0, sizeof(hreq));
  hreq.batch.base = areq;
  hreq.batch.n_streams = 1U;
  hreq.had_addr = h64_va;
  hreq.had_dim = 64U;

  /* Run 2 passes for single-slot F32-Q so pass 0 verifies cold parallel landmark warmup +
   * ranges_va exact-zero mask and pass 1 verifies warm single-dispatch SH_KV_SPARSE_SCORE_TOPK +
   * pids_cache + Bit-30 PAGE_ALL_ZERO_MASK + CM128 F32-Q! */
  const int n_passes = (num_segs == 1U && !q_is_f16) ? 2 : 1;
  double worst_first = 0.0, worst_last = 0.0;
  for (int pass = 0; pass < n_passes; ++pass) {
    memset(o0_h, 0, o_bytes);
    memset(o1_h, 0, o_bytes);
    mf_vk_queue_begin_graph();
    mf_vk_queue_set_graph_async(true);
    hreq.batch.base.out = o0_va;
    hreq.batch.base.k = k0_va;
    hreq.batch.base.v = v0_va;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq, sizeof(hreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    hreq.batch.base.out = o1_va;
    hreq.batch.base.k = k1_va;
    hreq.batch.base.v = v1_va;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq, sizeof(hreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    mf_vk_queue_set_graph_async(false);
    assert(mf_vk_queue_flush());

    /* Under normalized 64-pt Sylvester FWHT: constant vector c maps to (8*c, 0, ..., 0)
     * on BOTH 64-element halves (d=0 and d=64), 0 elsewhere! */
    for (int layer = 0; layer < 2; ++layer) {
      const uint16_t* out = (const uint16_t*)(layer == 0 ? o0_h : o1_h);
      for (uint32_t s = 0U; s < num_segs; ++s) {
        const uint32_t r_first = s * seg_len;
        const uint32_t r_last = s * seg_len + seg_len - 1U;
        for (uint32_t h = 0U; h < n_head; ++h) {
          const uint16_t* pf = out + ((size_t)r_first * n_head + h) * dv;
          const uint16_t* pl = out + ((size_t)r_last * n_head + h) * dv;
          for (uint32_t d = 0U; d < dv; ++d) {
            const float vf = test_f16_to_f32(pf[d]);
            const float vl = test_f16_to_f32(pl[d]);
            assert(isfinite(vf) && isfinite(vl));
            const double wf = ((d & 63U) == 0U) ? 16.0 : 0.0;
            const double wl = ((d & 63U) == 0U) ? -64.0 : 0.0;
            const double ef = fabs((double)vf - wf);
            const double el = fabs((double)vl - wl);
            if (ef > worst_first) worst_first = ef;
            if (el > worst_last) worst_last = el;
          }
        }
      }
    }
  }
  printf("GPU-Sparse CoopMat128 Unified-Suffix FWHT64 Parity (segs=%u, seg_len=%u, q=%s): "
         "q_first_err=%.3e q_last_err=%.3e (PASS)\n",
         num_segs, seg_len, q_is_f16 ? "f16" : "f32", worst_first, worst_last);
  fflush(stdout);
  assert(worst_first < 5e-2);
  assert(worst_last < 5e-2);

  (void)mf_vk_direct_free(h64_h, h64_bytes);
  (void)mf_vk_direct_free(m_h, mask_bytes);
  (void)mf_vk_direct_free(v1_h, v_bytes);
  (void)mf_vk_direct_free(k1_h, k_bytes);
  (void)mf_vk_direct_free(v0_h, v_bytes);
  (void)mf_vk_direct_free(k0_h, k_bytes);
  (void)mf_vk_direct_free(o1_h, o_bytes);
  (void)mf_vk_direct_free(o0_h, o_bytes);
  (void)mf_vk_direct_free(q_h, q_bytes);
}

static void run_gpu_unified_suffix_cm128_sparse_parity_test(void) {
  run_gpu_unified_suffix_cm128_sparse_case(4U, 10U, true);  /* pack_heads=8 (all 7 GQA heads in 1 WG!) */
  run_gpu_unified_suffix_cm128_sparse_case(2U, 22U, true);  /* pack_heads=4 (Wave-1/Wave-2 production shape) */
  run_gpu_unified_suffix_cm128_sparse_case(2U, 36U, true);  /* pack_heads=2 (medium 33..64 follow-up) */
  run_gpu_unified_suffix_cm128_sparse_case(1U, 24U, false); /* single-slot F32-Q cold warmup + warm SCORE_TOPK + CM128 */
}

static void run_gpu_quant_nvme_paged_slab_parity_test(
    const mf_nvme_optimal_config_v1* cfg) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "q_slab");
  assert(dir != NULL);

  /* Native K=Q8_0 (136 B/row) + V=Q4_0 (72 B/row) 52 KiB (53,248 B) NVMe-paged
   * slab: 64 tok * 4 kv_heads * (136 + 72) = 53,248 B = 13 * 4096 B (2.46x
   * smaller than 128 KiB F16 pages, zero CPU dequantization!). */
  const uint32_t n_head = 28U;
  const uint32_t n_head_kv = 4U;
  const uint32_t group = n_head / n_head_kv;
  const uint32_t dv = 128U;
  const uint32_t page_toks = 64U;
  const uint32_t k_rb = 136U;
  const uint32_t v_rb = 72U;
  const uint32_t k_head_b = page_toks * k_rb;
  const uint32_t v_head_b = page_toks * v_rb;
  const uint32_t k_page_b = n_head_kv * k_head_b;
  const uint32_t page_bytes = k_page_b + n_head_kv * v_head_b; /* 53,248 B */
  assert((page_bytes % 4096U) == 0U && page_bytes == 53248U);

  const uint32_t hot_slots = 16U;
  const uint32_t total_pages = 32U; /* 2x overcommit -> forces real NVMe writeback & read! */
  const uint32_t n_sel = 4U;
  const uint32_t sel_chunks[4] = {0U, 7U, 19U, 31U};

  mf_kv_pager_opts_t popts;
  mf_kv_pager_opts_init_default(&popts, dir);
  popts.explicit_config = cfg;
  popts.gpu_register = vk_gpu_reg;
  popts.override_page_bytes = page_bytes;
  popts.override_hot_pool_bytes = (uint64_t)hot_slots * (uint64_t)page_bytes;
  popts.override_cold_cap_bytes = 8ULL * 1024ULL * 1024ULL;

  mf_kv_pager_t* pager = NULL;
  assert(mf_kv_pager_open(&popts, &pager) == MF_KV_OK);

  float* k_ref = (float*)calloc((size_t)n_sel * page_toks * n_head_kv * dv, sizeof(float));
  float* v_ref = (float*)calloc((size_t)n_sel * page_toks * n_head_kv * dv, sizeof(float));
  assert(k_ref != NULL && v_ref != NULL);

  for (uint32_t c = 0U; c < total_pages; ++c) {
    mf_vkv_page_id_t pid = {777ULL, 0U, c};
    mf_vkv_slot_view_t slot;
    assert(mf_kv_pager_acquire_write(pager, pid, &slot) == MF_KV_OK);
    assert(slot.byte_len == page_bytes);
    uint8_t* dst = (uint8_t*)slot.host_ptr;
    int sel_idx = -1;
    for (uint32_t s = 0U; s < n_sel; ++s) {
      if (sel_chunks[s] == c) sel_idx = (int)s;
    }
    for (uint32_t g = 0U; g < n_head_kv; ++g) {
      uint8_t* kd = dst + (size_t)g * k_head_b;
      uint8_t* vd = dst + k_page_b + (size_t)g * v_head_b;
      for (uint32_t t = 0U; t < page_toks; ++t) {
        const uint32_t gt = c * page_toks + t;
        for (uint32_t b = 0U; b < 4U; ++b) {
          uint8_t* kp = kd + (size_t)t * k_rb + (size_t)b * 34U;
          uint8_t* vp = vd + (size_t)t * v_rb + (size_t)b * 18U;
          const uint16_t kd_h = test_f32_to_f16(0.015f + 0.003f * (float)((gt + g + b) & 7U));
          const uint16_t vd_h = test_f32_to_f16(0.020f + 0.004f * (float)((gt * 3U + g + b) & 7U));
          const float kd_f = test_f16_to_f32(kd_h);
          const float vd_f = test_f16_to_f32(vd_h);
          memcpy(kp, &kd_h, 2U);
          memcpy(vp, &vd_h, 2U);
          int8_t* kq = (int8_t*)(kp + 2U);
          for (uint32_t e = 0U; e < 32U; ++e) {
            const int8_t qi = (int8_t)(((int)((gt * 13U + g * 29U + b * 7U + e * 5U) % 101U)) - 50);
            kq[e] = qi;
            if (sel_idx >= 0) {
              k_ref[(((size_t)sel_idx * page_toks + t) * n_head_kv + g) * dv + b * 32U + e] =
                  kd_f * (float)qi;
            }
          }
          uint8_t* vq = vp + 2U;
          for (uint32_t e = 0U; e < 16U; ++e) {
            const uint8_t lo = (uint8_t)((gt * 7U + g * 5U + b * 3U + e) & 15U);
            const uint8_t hi = (uint8_t)((gt * 11U + g * 3U + b * 7U + e + 3U) & 15U);
            vq[e] = (uint8_t)(lo | (hi << 4));
            if (sel_idx >= 0) {
              v_ref[(((size_t)sel_idx * page_toks + t) * n_head_kv + g) * dv + b * 32U + e] =
                  vd_f * (float)((int)lo - 8);
              v_ref[(((size_t)sel_idx * page_toks + t) * n_head_kv + g) * dv + b * 32U + 16U + e] =
                  vd_f * (float)((int)hi - 8);
            }
          }
        }
      }
    }
    assert(mf_kv_pager_unpin_batch(pager, &pid, 1U) == MF_KV_OK);
  }

  mf_vkv_page_id_t req_pids[4];
  for (uint32_t s = 0U; s < n_sel; ++s) {
    req_pids[s] = (mf_vkv_page_id_t){777ULL, 0U, sel_chunks[s]};
  }
  mf_kv_prefetch_handle_t ph;
  mf_vkv_slot_view_t slots[4];
  assert(mf_kv_pager_begin_prefetch(pager, req_pids, n_sel, 0ULL, &ph) == MF_KV_OK);
  assert(mf_kv_pager_finish_prefetch(pager, &ph, slots) == MF_KV_OK);

  mf_kv_pager_stats_t pst;
  mf_kv_pager_get_stats(pager, &pst);
  assert(pst.page_bytes == page_bytes && pst.dirty_writebacks >= 16ULL && pst.cold_faults >= 1ULL);

  void *q_host = NULL, *o_host = NULL, *ids_host = NULL;
  uint64_t q_va = 0ULL, o_va = 0ULL, ids_va = 0ULL;
  assert(mf_vk_direct_alloc(n_head * dv * sizeof(float), &q_host, &q_va) == 0);
  assert(mf_vk_direct_alloc(n_head * dv * sizeof(float), &o_host, &o_va) == 0);
  assert(mf_vk_direct_alloc(4096U, &ids_host, &ids_va) == 0);

  float* q = (float*)q_host;
  for (uint32_t h = 0U; h < n_head; ++h) {
    for (uint32_t d = 0U; d < dv; ++d) {
      q[h * dv + d] = sinf((float)(h * 17U + d + 1U) * 0.13f) * 0.6f;
    }
  }
  int32_t* ids = (int32_t*)ids_host;
  for (uint32_t s = 0U; s < n_sel; ++s) {
    ids[s] = (int32_t)slots[s].hot_slot_id;
  }

  const float scale = 1.0f / sqrtf((float)dv);
  const uint32_t kv_flags = 512U | 4U | 256U; /* split_kv | K=Q8_0 | V=Q4_0 */
  assert(mf_vk_direct_nvme_paged_flash_attn_quant(
      o_va, q_va, pst.base_gpu_va, ids_va, 0ULL, 0ULL, n_sel, pst.hot_slot_count,
      n_head, n_head_kv, n_head * dv, dv, dv, n_head * dv, 0U, scale, kv_flags, page_bytes));
  assert(mf_vk_queue_flush());

  const uint32_t total_toks = n_sel * page_toks;
  const float* out = (const float*)o_host;
  double worst = 0.0;
  for (uint32_t h = 0U; h < n_head; ++h) {
    const uint32_t g = h / group;
    const float* qr = q + (size_t)h * dv;
    double scores[256];
    double smax = -1e30;
    for (uint32_t t = 0U; t < total_toks; ++t) {
      const float* kr = k_ref + ((size_t)t * n_head_kv + g) * dv;
      double dot = 0.0;
      for (uint32_t d = 0U; d < dv; ++d) dot += (double)qr[d] * (double)kr[d];
      scores[t] = dot * (double)scale;
      if (scores[t] > smax) smax = scores[t];
    }
    double denom = 0.0;
    for (uint32_t t = 0U; t < total_toks; ++t) {
      scores[t] = exp(scores[t] - smax);
      denom += scores[t];
    }
    for (uint32_t d = 0U; d < dv; ++d) {
      double acc = 0.0;
      for (uint32_t t = 0U; t < total_toks; ++t) {
        const float* vr = v_ref + ((size_t)t * n_head_kv + g) * dv;
        acc += (scores[t] / denom) * (double)vr[d];
      }
      const double err = fabs((double)out[h * dv + d] - acc);
      if (err > worst) worst = err;
    }
  }
  printf("Native Quantized NVMe-Paged Slab K=Q8_0/V=Q4_0 (52 KiB pages, writebacks=%llu, faults=%llu): "
         "worst_err=%.3e (PASS)\n",
         (unsigned long long)pst.dirty_writebacks, (unsigned long long)pst.cold_faults, worst);
  fflush(stdout);
  assert(worst < 1e-3);

  assert(mf_kv_pager_unpin_batch(pager, req_pids, n_sel) == MF_KV_OK);
  (void)mf_vk_direct_free(ids_host, 4096U);
  (void)mf_vk_direct_free(o_host, n_head * dv * sizeof(float));
  (void)mf_vk_direct_free(q_host, n_head * dv * sizeof(float));
  free(v_ref);
  free(k_ref);
  mf_kv_pager_close(pager);
  char seg[512];
  snprintf(seg, sizeof(seg), "%s/vkv_cold.seg", dir);
  unlink(seg);
  rmdir(dir);
}

static void run_gpu_multistream_sparse_batch_parity_case(uint32_t n_streams, uint32_t n_q) {
  /* Verify single-dispatch multi-stream GPU-Sparse batching (Split-KV + Combine on n_q=1,
   * Direct-Out F32/F16 when total_base_wgs >= 48 on n_q > 1, K=Q8_0/V=Q4_0, n_kv=2048). */
  const uint32_t n_head = 28U;
  const uint32_t n_head_kv = 4U;
  const uint32_t dv = 128U;
  const uint32_t n_kv = 2048U;
  const uint32_t k_rb = 136U;
  const uint32_t v_rb = 72U;
  const float scale = 1.0f / sqrtf((float)dv);

  const size_t q_s_bytes = (size_t)n_q * n_head * dv * sizeof(float);
  const size_t o_s_bytes = (size_t)n_q * n_head * dv * sizeof(float);
  const size_t of16_s_bytes = (size_t)n_q * n_head * dv * sizeof(uint16_t);
  const size_t k_s_bytes = (size_t)n_head_kv * n_kv * k_rb;
  const size_t v_s_bytes = (size_t)n_head_kv * n_kv * v_rb;

  void *q_host = NULL, *k_host = NULL, *v_host = NULL;
  void *ob_host = NULL, *os_host = NULL, *of16_host = NULL;
  uint64_t q_va = 0, k_va = 0, v_va = 0, ob_va = 0, os_va = 0, of16_va = 0;
  assert(mf_vk_direct_alloc_host_cached(q_s_bytes * n_streams, &q_host, &q_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(k_s_bytes * n_streams, &k_host, &k_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(v_s_bytes * n_streams, &v_host, &v_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(o_s_bytes * n_streams, &ob_host, &ob_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(o_s_bytes * n_streams, &os_host, &os_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(of16_s_bytes * n_streams, &of16_host, &of16_va) == 0);

  for (uint32_t st = 0U; st < n_streams; ++st) {
    float* qs = (float*)((uint8_t*)q_host + (size_t)st * q_s_bytes);
    uint8_t* ks = (uint8_t*)k_host + (size_t)st * k_s_bytes;
    uint8_t* vs = (uint8_t*)v_host + (size_t)st * v_s_bytes;
    for (uint32_t tq = 0U; tq < n_q; ++tq) {
      for (uint32_t h = 0U; h < n_head; ++h) {
        for (uint32_t d = 0U; d < dv; ++d) {
          qs[(tq * n_head + h) * dv + d] =
              sinf(0.13f * (float)(st * 31U + tq * 11U + h * 7U + d + 1U)) * 0.4f;
        }
      }
    }
    const uint32_t needle_tok = (5U + (st % 6U) * 4U) * 64U + 17U;
    for (uint32_t g = 0U; g < n_head_kv; ++g) {
      for (uint32_t t = 0U; t < n_kv; ++t) {
        uint8_t* kr = ks + ((size_t)g * n_kv + t) * k_rb;
        uint8_t* vr = vs + ((size_t)g * n_kv + t) * v_rb;
        const bool is_needle = (t == needle_tok);
        for (uint32_t b = 0U; b < 4U; ++b) {
          uint8_t* kp = kr + b * 34U;
          uint8_t* vp = vr + b * 18U;
          const uint16_t ds_k = test_f32_to_f16(is_needle ? 0.08f : 0.01f);
          const uint16_t ds_v = test_f32_to_f16(is_needle ? 0.25f : 0.03f);
          memcpy(kp, &ds_k, 2U);
          memcpy(vp, &ds_v, 2U);
          for (uint32_t i = 0U; i < 32U; ++i) {
            const uint32_t dim = b * 32U + i;
            const int8_t qv = is_needle
                                  ? (int8_t)((qs[(g * 7U) * dv + dim] >= 0.0f) ? 64 : -64)
                                  : (int8_t)(((int)((st + g + t + dim) * 17U) % 15) - 7);
            kp[2U + i] = (uint8_t)qv;
          }
          for (uint32_t i = 0U; i < 16U; ++i) {
            const uint8_t lo = (uint8_t)(is_needle ? ((st + i) & 15U) : 8U);
            const uint8_t hi = (uint8_t)(is_needle ? ((st + i + 3U) & 15U) : 8U);
            vp[2U + i] = (uint8_t)(lo | (hi << 4U));
          }
        }
      }
    }
  }

  const uint32_t mask_pass_f32 = 4U | 512U | 256U; /* K=Q8_0, split_kv, V=Q4_0 */
  mf_compute_attention_batch_request breq;
  memset(&breq, 0, sizeof(breq));
  breq.base.out = ob_va;
  breq.base.q = q_va;
  breq.base.k = k_va;
  breq.base.v = v_va;
  breq.base.dv = dv;
  breq.base.n_kv = n_kv;
  breq.base.n_head = n_head;
  breq.base.n_head_kv = n_head_kv;
  breq.base.n_q = n_q;
  breq.base.scale = scale;
  breq.base.q_st_t = n_head * dv;
  breq.base.q_st_h = dv;
  breq.base.kv_st_k = 1U;
  breq.base.kv_st_g = n_kv;
  breq.base.out_st_h = dv;
  breq.base.out_st_t = n_head * dv;
  breq.base.mask_pass = mask_pass_f32;
  breq.out_stride_s = o_s_bytes;
  breq.q_stride_s = q_s_bytes;
  breq.k_stride_s = k_s_bytes;
  breq.v_stride_s = v_s_bytes;
  breq.n_streams = n_streams;

  mf_vk_sparse_attn_stats_t st0, st1;
  mf_vk_direct_sparse_attn_stats(&st0);
  mf_compute_context ctx = mf_vk_direct_context();
  mf_vk_queue_set_graph_async(true);
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &breq, sizeof(breq), NULL, 0U) ==
         MF_BACKEND_SUCCESS);
  assert(mf_vk_queue_flush());
  mf_vk_direct_sparse_attn_stats(&st1);
  assert(st1.dispatches - st0.dispatches == n_streams);

  /* Batched fused F16 output mode (mask_pass bit 1). */
  mf_compute_attention_batch_request breq_f16 = breq;
  breq_f16.base.out = of16_va;
  breq_f16.base.mask_pass = mask_pass_f32 | 2U;
  breq_f16.out_stride_s = of16_s_bytes;
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &breq_f16, sizeof(breq_f16), NULL, 0U) ==
         MF_BACKEND_SUCCESS);
  assert(mf_vk_queue_flush());

  /* Serial single-stream reference calls. */
  for (uint32_t st = 0U; st < n_streams; ++st) {
    mf_compute_attention_request sreq = breq.base;
    sreq.out = os_va + (uint64_t)st * o_s_bytes;
    sreq.q = q_va + (uint64_t)st * q_s_bytes;
    sreq.k = k_va + (uint64_t)st * k_s_bytes;
    sreq.v = v_va + (uint64_t)st * v_s_bytes;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &sreq, sizeof(sreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
  }
  assert(mf_vk_queue_flush());
  mf_vk_queue_set_graph_async(false);

  const float* ob = (const float*)ob_host;
  const float* os = (const float*)os_host;
  const uint16_t* of16 = (const uint16_t*)of16_host;
  const size_t total_elems = (size_t)n_streams * n_q * n_head * dv;
  double worst_f32 = 0.0, worst_f16 = 0.0;
  for (size_t i = 0; i < total_elems; ++i) {
    const double e32 = fabs((double)ob[i] - (double)os[i]);
    if (e32 > worst_f32) worst_f32 = e32;
    const double e16 = fabs((double)test_f16_to_f32(of16[i]) - (double)os[i]);
    if (e16 > worst_f16) worst_f16 = e16;
  }
  const char* mode_label = (n_q >= 4U) ? "sparse-coopmat"
                                       : (((n_q == 1U && n_streams * n_head_kv >= 48U) ||
                                           (n_q > 1U && n_streams * n_head_kv * n_q >= 48U))
                                              ? "direct-out"
                                              : "split-kv");
  printf("GPU-Sparse %u-Stream n_q=%u Parallel Batch K=Q8_0/V=Q4_0 Parity (%s): f32_err=%.3e f16_err=%.3e (PASS)\n",
         n_streams, n_q, mode_label, worst_f32, worst_f16);
  fflush(stdout);
  assert(worst_f32 < 1e-5);
  assert(worst_f16 < 2e-3);

  /* Also verify fused Combine + O_had (64x64 and 128x128) + F16 output on n_q=1. */
  if (n_q == 1U && n_streams == 4U) {
    const uint32_t hdims[2] = {64U, 128U};
    for (uint32_t hi = 0U; hi < 2U; ++hi) {
      const uint32_t hd = hdims[hi];
      const size_t h_bytes = (size_t)hd * hd * sizeof(float);
      void *had_host = NULL, *ref_f16_host = NULL, *fus_f16_host = NULL;
      uint64_t had_va = 0, ref_f16_va = 0, fus_f16_va = 0;
      assert(mf_vk_direct_alloc_host_cached(h_bytes, &had_host, &had_va) == 0);
      assert(mf_vk_direct_alloc_host_cached(of16_s_bytes * n_streams, &ref_f16_host, &ref_f16_va) == 0);
      assert(mf_vk_direct_alloc_host_cached(of16_s_bytes * n_streams, &fus_f16_host, &fus_f16_va) == 0);
      float* hm = (float*)had_host;
      for (uint32_t i = 0U; i < hd * hd; ++i) hm[i] = sinf(0.071f * (float)(i + 3U)) * (1.0f / sqrtf((float)hd));

      mf_compute_dense_f32_matmul_request mreq;
      memset(&mreq, 0, sizeof(mreq));
      mreq.c = ref_f16_va;
      mreq.a = ob_va;
      mreq.b = had_va;
      mreq.m = (uint32_t)(total_elems / hd);
      mreq.n = hd;
      mreq.k = hd;
      mreq.pad = 2U; /* out_f16 */
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &mreq, sizeof(mreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);

      mf_compute_attention_hadamard_request hreq;
      memset(&hreq, 0, sizeof(hreq));
      hreq.batch = breq_f16;
      hreq.batch.base.out = fus_f16_va;
      hreq.had_addr = had_va;
      hreq.had_dim = hd;
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq, sizeof(hreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());

      const uint16_t* r16 = (const uint16_t*)ref_f16_host;
      const uint16_t* f16 = (const uint16_t*)fus_f16_host;
      double worst_h = 0.0;
      for (size_t i = 0U; i < total_elems; ++i) {
        const double eh = fabs((double)test_f16_to_f32(r16[i]) - (double)test_f16_to_f32(f16[i]));
        if (eh > worst_h) worst_h = eh;
      }
      printf("GPU-Sparse %u-Stream Fused Combine+Hadamard(%ux%u)+F16 Parity: worst_err=%.3e (PASS)\n",
             n_streams, hd, hd, worst_h);
      fflush(stdout);
      assert(worst_h < 2e-3);
      (void)mf_vk_direct_free(fus_f16_host, of16_s_bytes * n_streams);
      (void)mf_vk_direct_free(ref_f16_host, of16_s_bytes * n_streams);
      (void)mf_vk_direct_free(had_host, h_bytes);
    }
  }

  /* Also verify SPEC_FAST_Q8K_Q4V=2 (16-stream n_q=1 Direct-Out Sparse WMMA + FWHT64 + F16). */
  if (n_q == 1U && n_streams == 16U) {
    const uint32_t hd = 64U;
    const size_t h_bytes = (size_t)hd * hd * sizeof(float);
    void *had_host = NULL, *ref_f16_host = NULL, *fus_f16_host = NULL;
    uint64_t had_va = 0, ref_f16_va = 0, fus_f16_va = 0;
    assert(mf_vk_direct_alloc_host_cached(h_bytes, &had_host, &had_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(of16_s_bytes * n_streams, &ref_f16_host, &ref_f16_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(of16_s_bytes * n_streams, &fus_f16_host, &fus_f16_va) == 0);
    float* hm = (float*)had_host;
    for (uint32_t r = 0U; r < hd; ++r) {
      for (uint32_t c = 0U; c < hd; ++c) {
        hm[r * hd + c] = (__builtin_popcount(r & c) & 1) ? -0.125f : 0.125f;
      }
    }
    mf_compute_dense_f32_matmul_request mreq;
    memset(&mreq, 0, sizeof(mreq));
    mreq.c = ref_f16_va;
    mreq.a = ob_va;
    mreq.b = had_va;
    mreq.m = (uint32_t)(total_elems / hd);
    mreq.n = hd;
    mreq.k = hd;
    mreq.pad = 2U; /* out_f16 */
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &mreq, sizeof(mreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);

    mf_compute_attention_hadamard_request hreq;
    memset(&hreq, 0, sizeof(hreq));
    hreq.batch = breq_f16;
    hreq.batch.base.out = fus_f16_va;
    hreq.had_addr = had_va;
    hreq.had_dim = hd;
    mf_vk_queue_set_graph_async(true);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq, sizeof(hreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());
    mf_vk_queue_set_graph_async(false);

    const uint16_t* r16 = (const uint16_t*)ref_f16_host;
    const uint16_t* f16 = (const uint16_t*)fus_f16_host;
    double worst_h = 0.0;
    for (size_t i = 0U; i < total_elems; ++i) {
      const double eh = fabs((double)test_f16_to_f32(r16[i]) - (double)test_f16_to_f32(f16[i]));
      if (eh > worst_h) worst_h = eh;
    }
    printf("GPU-Sparse %u-Stream n_q=1 Direct-Out SparseWMMA+FWHT64+F16 SpecConst2 Parity: worst_err=%.3e (PASS)\n",
           n_streams, worst_h);
    fflush(stdout);
    assert(worst_h < 2e-3);
    (void)mf_vk_direct_free(fus_f16_host, of16_s_bytes * n_streams);
    (void)mf_vk_direct_free(ref_f16_host, of16_s_bytes * n_streams);
    (void)mf_vk_direct_free(had_host, h_bytes);
  }

  /* Also verify SPEC_FAST_Q8K_Q4V=3 (multi-stream sparse CoopMat + FWHT64 + exact-zero mask) on n_q >= 4. */
  if (n_q >= 4U && n_streams == 8U) {
    const uint32_t hd = 64U;
    const size_t h_bytes = (size_t)hd * hd * sizeof(float);
    const size_t mask_s_bytes = (size_t)n_q * n_kv * sizeof(uint16_t);
    void *had_host = NULL, *mask_host = NULL, *ref_f32_host = NULL, *ref_f16_host = NULL, *fus_f16_host = NULL;
    uint64_t had_va = 0, mask_va = 0, ref_f32_va = 0, ref_f16_va = 0, fus_f16_va = 0;
    assert(mf_vk_direct_alloc_host_cached(h_bytes, &had_host, &had_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(mask_s_bytes * n_streams, &mask_host, &mask_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o_s_bytes * n_streams, &ref_f32_host, &ref_f32_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(of16_s_bytes * n_streams, &ref_f16_host, &ref_f16_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(of16_s_bytes * n_streams, &fus_f16_host, &fus_f16_va) == 0);
    float* hm = (float*)had_host;
    for (uint32_t r = 0U; r < hd; ++r) {
      for (uint32_t c = 0U; c < hd; ++c) {
        hm[r * hd + c] = (__builtin_popcount(r & c) & 1) ? -0.125f : 0.125f;
      }
    }
    uint16_t* mk = (uint16_t*)mask_host;
    for (uint32_t st = 0U; st < n_streams; ++st) {
      uint16_t* ms = mk + (size_t)st * n_q * n_kv;
      for (uint32_t qr = 0U; qr < n_q; ++qr) {
        const uint32_t causal_end = (n_kv - n_q) + qr + 1U;
        for (uint32_t k = 0U; k < n_kv; ++k) {
          ms[(size_t)qr * n_kv + k] = (k < causal_end) ? 0x0000U : 0xFC00U;
        }
      }
    }
    mf_vk_queue_set_graph_async(true);
    for (uint32_t st = 0U; st < n_streams; ++st) {
      mf_compute_attention_request sreq = breq.base;
      sreq.out = ref_f32_va + (uint64_t)st * o_s_bytes;
      sreq.q = q_va + (uint64_t)st * q_s_bytes;
      sreq.k = k_va + (uint64_t)st * k_s_bytes;
      sreq.v = v_va + (uint64_t)st * v_s_bytes;
      sreq.mask = mask_va + (uint64_t)st * mask_s_bytes;
      sreq.mask_st_t = n_kv;
      sreq.mask_pass = mask_pass_f32 | 1U;
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &sreq, sizeof(sreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);
    }
    mf_compute_dense_f32_matmul_request mreq;
    memset(&mreq, 0, sizeof(mreq));
    mreq.c = ref_f16_va;
    mreq.a = ref_f32_va;
    mreq.b = had_va;
    mreq.m = (uint32_t)(total_elems / hd);
    mreq.n = hd;
    mreq.k = hd;
    mreq.pad = 2U; /* out_f16 */
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &mreq, sizeof(mreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);

    mf_compute_attention_hadamard_request hreq;
    memset(&hreq, 0, sizeof(hreq));
    hreq.batch = breq_f16;
    hreq.batch.base.out = fus_f16_va;
    hreq.batch.base.mask = mask_va;
    hreq.batch.base.mask_st_t = n_kv;
    hreq.batch.base.mask_pass = mask_pass_f32 | 1U | 2U;
    hreq.batch.mask_stride_s = mask_s_bytes;
    hreq.had_addr = had_va;
    hreq.had_dim = hd;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq, sizeof(hreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());
    mf_vk_queue_set_graph_async(false);

    const uint16_t* r16 = (const uint16_t*)ref_f16_host;
    const uint16_t* f16 = (const uint16_t*)fus_f16_host;
    double worst_h = 0.0;
    for (size_t i = 0U; i < total_elems; ++i) {
      const double eh = fabs((double)test_f16_to_f32(r16[i]) - (double)test_f16_to_f32(f16[i]));
      if (eh > worst_h) worst_h = eh;
    }
    printf("GPU-Sparse %u-Stream n_q=%u SparseCoopMat+FWHT64+ExactMask SpecConst3 Parity: worst_err=%.3e (PASS)\n",
           n_streams, n_q, worst_h);
    fflush(stdout);
    assert(worst_h < 2e-3);
    (void)mf_vk_direct_free(fus_f16_host, of16_s_bytes * n_streams);
    (void)mf_vk_direct_free(ref_f16_host, of16_s_bytes * n_streams);
    (void)mf_vk_direct_free(ref_f32_host, o_s_bytes * n_streams);
    (void)mf_vk_direct_free(mask_host, mask_s_bytes * n_streams);
    (void)mf_vk_direct_free(had_host, h_bytes);
  }

  (void)mf_vk_direct_free(of16_host, of16_s_bytes * n_streams);
  (void)mf_vk_direct_free(os_host, o_s_bytes * n_streams);
  (void)mf_vk_direct_free(ob_host, o_s_bytes * n_streams);
  (void)mf_vk_direct_free(v_host, v_s_bytes * n_streams);
  (void)mf_vk_direct_free(k_host, k_s_bytes * n_streams);
  (void)mf_vk_direct_free(q_host, q_s_bytes * n_streams);
}

static void run_gpu_unified_kv_disjoint_parity_test(void) {
  /* Verify unified-KV (disjoint_batch bit 2048U) mask-aware page compaction + DeepSelect Top-K
   * + SparseWMMA across:
   *  1. Exact active-page compaction (active_pages <= total_k): M=2 (Split-KV+Combine F32/F16)
   *     and M=4 (Direct-Out F32/F16 + fused FWHT64 F32/F16) with disjoint contiguous blocks AND
   *     a shared interleaved partial tail page, verified against exact CPU FP64 attention.
   *  2. Sparse selection (active_pages > total_k, n_kv=8192): M=4 disjoint 30-page sequences +
   *     shared partial tail page + distinct planted needle per sequence -> verifies 0 cross-slot
   *     leakage and exact needle recovery. */
  const uint32_t n_head = 28U;
  const uint32_t n_head_kv = 4U;
  const uint32_t group = n_head / n_head_kv;
  const uint32_t dv = 128U;
  const uint32_t k_rb = 136U;
  const uint32_t v_rb = 72U;
  const float scale = 1.0f / sqrtf((float)dv);
  const uint32_t mask_pass_f32 = 1U | 4U | 256U | 512U | 2048U; /* has_mask|Q8K|Q4V|split_kv|disjoint */
  mf_compute_context ctx = mf_vk_direct_context();

  /* Build 64x64 Sylvester Hadamard matrix (1/8 scale) for fused FWHT64 verification. */
  const size_t h64_bytes = 64U * 64U * sizeof(float);
  void* h64_host = NULL;
  uint64_t h64_va = 0ULL;
  assert(mf_vk_direct_alloc_host_cached(h64_bytes, &h64_host, &h64_va) == 0);
  float* h64 = (float*)h64_host;
  for (uint32_t r = 0U; r < 64U; ++r) {
    for (uint32_t c = 0U; c < 64U; ++c) {
      h64[r * 64U + c] = (__builtin_parity(r & c) ? -0.125f : 0.125f);
    }
  }

  /* Part 1: Exact active-page compaction + shared partial tail page (M=2 Split-KV, M=4 Direct-Out) */
  const uint32_t exact_nqs[2] = {2U, 4U};
  for (uint32_t ci = 0U; ci < 2U; ++ci) {
    const uint32_t n_q = exact_nqs[ci];
    const uint32_t n_kv = 2048U; /* 32 pages */
    const uint32_t mask_st = n_kv;
    const size_t q_bytes = (size_t)n_q * n_head * dv * sizeof(float);
    const size_t o32_bytes = q_bytes;
    const size_t o16_bytes = (size_t)n_q * n_head * dv * sizeof(uint16_t);
    const size_t k_bytes = (size_t)n_head_kv * n_kv * k_rb;
    const size_t v_bytes = (size_t)n_head_kv * n_kv * v_rb;
    const size_t m_bytes = (size_t)n_q * mask_st * sizeof(uint16_t);

    void *q_h = NULL, *k_h = NULL, *v_h = NULL, *m_h = NULL;
    void *o32_h = NULL, *o16_h = NULL, *oh32_h = NULL, *oh16_h = NULL;
    uint64_t q_va = 0, k_va = 0, v_va = 0, m_va = 0;
    uint64_t o32_va = 0, o16_va = 0, oh32_va = 0, oh16_va = 0;
    assert(mf_vk_direct_alloc_host_cached(q_bytes, &q_h, &q_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(k_bytes, &k_h, &k_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(v_bytes, &v_h, &v_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(m_bytes, &m_h, &m_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o32_bytes, &o32_h, &o32_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o16_bytes, &o16_h, &o16_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o32_bytes, &oh32_h, &oh32_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o16_bytes, &oh16_h, &oh16_va) == 0);

    float* qf = (float*)q_h;
    uint8_t* kb = (uint8_t*)k_h;
    uint8_t* vb = (uint8_t*)v_h;
    uint16_t* mf = (uint16_t*)m_h;
    for (uint32_t tq = 0U; tq < n_q; ++tq) {
      for (uint32_t h = 0U; h < n_head; ++h) {
        for (uint32_t d = 0U; d < dv; ++d) {
          qf[(tq * n_head + h) * dv + d] =
              sinf(0.11f * (float)(tq * 37U + h * 7U + d + 1U)) * 0.45f;
        }
      }
      for (uint32_t t = 0U; t < n_kv; ++t) mf[(size_t)tq * mask_st + t] = 0xFC00U; /* -inf */
      /* Disjoint 5-page contiguous interior block per query (pages [1 + tq*6 .. 5 + tq*6]) */
      const uint32_t p_lo = 1U + tq * 6U;
      for (uint32_t t = p_lo * 64U; t < (p_lo + 5U) * 64U; ++t) {
        mf[(size_t)tq * mask_st + t] = 0x0000U;
      }
      /* Shared partial tail page 31: interleaved 1 token per query! */
      for (uint32_t t = 31U * 64U; t < 32U * 64U; ++t) {
        if ((t % n_q) == tq) {
          mf[(size_t)tq * mask_st + t] = 0x0000U;
        }
      }
    }

    /* Populate quantized K (Q8_0) & V (Q4_0) and keep exact dequantized host arrays for FP64 ref */
    float* k_deq = (float*)malloc((size_t)n_head_kv * n_kv * dv * sizeof(float));
    float* v_deq = (float*)malloc((size_t)n_head_kv * n_kv * dv * sizeof(float));
    assert(k_deq != NULL && v_deq != NULL);
    for (uint32_t g = 0U; g < n_head_kv; ++g) {
      for (uint32_t t = 0U; t < n_kv; ++t) {
        uint8_t* kr = kb + ((size_t)g * n_kv + t) * k_rb;
        uint8_t* vr = vb + ((size_t)g * n_kv + t) * v_rb;
        float* kd = k_deq + ((size_t)g * n_kv + t) * dv;
        float* vd = v_deq + ((size_t)g * n_kv + t) * dv;
        for (uint32_t b = 0U; b < 4U; ++b) {
          uint8_t* kp = kr + b * 34U;
          uint8_t* vp = vr + b * 18U;
          const uint16_t dk_h = test_f32_to_f16(0.02f + 0.005f * (float)((t + g + b) & 7U));
          const uint16_t dv_h = test_f32_to_f16(0.05f + 0.01f * (float)((t + g + b) & 7U));
          const float dk = test_f16_to_f32(dk_h);
          const float dvf = test_f16_to_f32(dv_h);
          memcpy(kp, &dk_h, 2U);
          memcpy(vp, &dv_h, 2U);
          for (uint32_t i = 0U; i < 32U; ++i) {
            const int8_t qv = (int8_t)(((int)((g * 19U + t * 13U + b * 7U + i * 5U) % 29U)) - 14);
            kp[2U + i] = (uint8_t)qv;
            kd[b * 32U + i] = dk * (float)qv;
          }
          for (uint32_t i = 0U; i < 16U; ++i) {
            const uint8_t lo = (uint8_t)((g + t + b + i * 3U) & 15U);
            const uint8_t hi = (uint8_t)((g + t * 5U + b + i * 7U) & 15U);
            vp[2U + i] = (uint8_t)(lo | (hi << 4U));
            vd[b * 32U + i] = dvf * (float)((int)lo - 8);
            vd[b * 32U + 16U + i] = dvf * (float)((int)hi - 8);
          }
        }
      }
    }

    mf_compute_attention_request req;
    memset(&req, 0, sizeof(req));
    req.out = o32_va;
    req.q = q_va;
    req.k = k_va;
    req.v = v_va;
    req.mask = m_va;
    req.dv = dv;
    req.n_kv = n_kv;
    req.n_head = n_head;
    req.n_head_kv = n_head_kv;
    req.n_q = n_q;
    req.scale = scale;
    req.q_st_t = n_head * dv;
    req.q_st_h = dv;
    req.kv_st_k = 1U;
    req.kv_st_g = n_kv;
    req.mask_st_t = mask_st;
    req.out_st_h = dv;
    req.out_st_t = n_head * dv;
    req.mask_pass = mask_pass_f32;

    mf_vk_sparse_attn_stats_t s0, s1;
    mf_vk_direct_sparse_attn_stats(&s0);
    mf_vk_queue_set_graph_async(true);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req, sizeof(req), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    mf_compute_attention_request req16 = req;
    req16.out = o16_va;
    req16.mask_pass = mask_pass_f32 | 2U;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req16, sizeof(req16), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    mf_compute_attention_hadamard_request hreq32;
    memset(&hreq32, 0, sizeof(hreq32));
    hreq32.batch.base = req;
    hreq32.batch.base.out = oh32_va;
    hreq32.batch.n_streams = 1U;
    hreq32.had_addr = h64_va;
    hreq32.had_dim = 64U;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq32, sizeof(hreq32), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    mf_compute_attention_hadamard_request hreq16 = hreq32;
    hreq16.batch.base.out = oh16_va;
    hreq16.batch.base.mask_pass = mask_pass_f32 | 2U;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq16, sizeof(hreq16), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());
    mf_vk_queue_set_graph_async(false);
    mf_vk_direct_sparse_attn_stats(&s1);
    assert(s1.dispatches - s0.dispatches == 4U * n_q);

    /* Exact CPU FP64 reference */
    const float* o32 = (const float*)o32_h;
    const uint16_t* o16 = (const uint16_t*)o16_h;
    const float* oh32 = (const float*)oh32_h;
    const uint16_t* oh16 = (const uint16_t*)oh16_h;
    double w32 = 0.0, w16 = 0.0, wh32 = 0.0, wh16 = 0.0;
    for (uint32_t tq = 0U; tq < n_q; ++tq) {
      const uint16_t* mrow = mf + (size_t)tq * mask_st;
      for (uint32_t h = 0U; h < n_head; ++h) {
        const uint32_t g = h / group;
        const float* qv = qf + (tq * n_head + h) * dv;
        double m_max = -1e30;
        for (uint32_t t = 0U; t < n_kv; ++t) {
          if (mrow[t] == 0xFC00U) continue;
          const float* kv = k_deq + ((size_t)g * n_kv + t) * dv;
          double dot = 0.0;
          for (uint32_t d = 0U; d < dv; ++d) dot += (double)qv[d] * (double)kv[d];
          dot *= (double)scale;
          if (dot > m_max) m_max = dot;
        }
        double acc[128] = {0.0};
        double l_sum = 0.0;
        for (uint32_t t = 0U; t < n_kv; ++t) {
          if (mrow[t] == 0xFC00U) continue;
          const float* kv = k_deq + ((size_t)g * n_kv + t) * dv;
          const float* vv = v_deq + ((size_t)g * n_kv + t) * dv;
          double dot = 0.0;
          for (uint32_t d = 0U; d < dv; ++d) dot += (double)qv[d] * (double)kv[d];
          const double w = exp(dot * (double)scale - m_max);
          l_sum += w;
          for (uint32_t d = 0U; d < dv; ++d) acc[d] += w * (double)vv[d];
        }
        double ref_o[128];
        for (uint32_t d = 0U; d < dv; ++d) ref_o[d] = acc[d] / l_sum;
        double ref_h[128];
        for (uint32_t blk = 0U; blk < 2U; ++blk) {
          for (uint32_t c = 0U; c < 64U; ++c) {
            double s = 0.0;
            for (uint32_t r = 0U; r < 64U; ++r) {
              s += ref_o[blk * 64U + r] * (double)h64[r * 64U + c];
            }
            ref_h[blk * 64U + c] = s;
          }
        }
        const size_t base = ((size_t)tq * n_head + h) * dv;
        for (uint32_t d = 0U; d < dv; ++d) {
          const double e32 = fabs((double)o32[base + d] - ref_o[d]);
          const double e16 = fabs((double)test_f16_to_f32(o16[base + d]) - ref_o[d]);
          const double eh32 = fabs((double)oh32[base + d] - ref_h[d]);
          const double eh16 = fabs((double)test_f16_to_f32(oh16[base + d]) - ref_h[d]);
          if (e32 > w32) w32 = e32;
          if (e16 > w16) w16 = e16;
          if (eh32 > wh32) wh32 = eh32;
          if (eh16 > wh16) wh16 = eh16;
        }
      }
    }
    printf("Unified-KV Disjoint Exact WMMA Parity (M=%u, %s, shared_tail=1): f32=%.3e f16=%.3e fwht64_f32=%.3e fwht64_f16=%.3e (PASS)\n",
           n_q, (n_q >= 3U) ? "direct-out" : "split-kv", w32, w16, wh32, wh16);
    fflush(stdout);
    assert(w32 < 2e-3);
    assert(w16 < 4e-3);
    assert(wh32 < 2e-3);
    assert(wh16 < 4e-3);

    free(v_deq);
    free(k_deq);
    (void)mf_vk_direct_free(oh16_h, o16_bytes);
    (void)mf_vk_direct_free(oh32_h, o32_bytes);
    (void)mf_vk_direct_free(o16_h, o16_bytes);
    (void)mf_vk_direct_free(o32_h, o32_bytes);
    (void)mf_vk_direct_free(m_h, m_bytes);
    (void)mf_vk_direct_free(v_h, v_bytes);
    (void)mf_vk_direct_free(k_h, k_bytes);
    (void)mf_vk_direct_free(q_h, q_bytes);
  }

  /* Part 2: Sparse unified-KV needle selection (M=4, n_kv=8192=128 pages, 30 active pages/query > total_k=24) */
  {
    const uint32_t n_q = 4U;
    const uint32_t n_kv = 8192U; /* 128 pages */
    const uint32_t mask_st = n_kv;
    const size_t q_bytes = (size_t)n_q * n_head * dv * sizeof(float);
    const size_t o_bytes = q_bytes;
    const size_t k_bytes = (size_t)n_head_kv * n_kv * k_rb;
    const size_t v_bytes = (size_t)n_head_kv * n_kv * v_rb;
    const size_t m_bytes = (size_t)n_q * mask_st * sizeof(uint16_t);
    void *q_h = NULL, *k_h = NULL, *v_h = NULL, *m_h = NULL, *o_h = NULL;
    uint64_t q_va = 0, k_va = 0, v_va = 0, m_va = 0, o_va = 0;
    assert(mf_vk_direct_alloc_host_cached(q_bytes, &q_h, &q_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(k_bytes, &k_h, &k_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(v_bytes, &v_h, &v_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(m_bytes, &m_h, &m_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o_bytes, &o_h, &o_va) == 0);

    float* qf = (float*)q_h;
    uint8_t* kb = (uint8_t*)k_h;
    uint8_t* vb = (uint8_t*)v_h;
    uint16_t* mf = (uint16_t*)m_h;
    uint32_t needle_toks[4];
    for (uint32_t tq = 0U; tq < n_q; ++tq) {
      for (uint32_t h = 0U; h < n_head; ++h) {
        for (uint32_t d = 0U; d < dv; ++d) {
          qf[(tq * n_head + h) * dv + d] =
              ((d & 3U) == tq) ? 0.8f : -0.1f;
        }
      }
      for (uint32_t t = 0U; t < n_kv; ++t) mf[(size_t)tq * mask_st + t] = 0xFC00U;
      const uint32_t p_lo = tq * 31U;
      for (uint32_t t = p_lo * 64U; t < (p_lo + 30U) * 64U; ++t) {
        mf[(size_t)tq * mask_st + t] = 0x0000U;
      }
      /* Shared partial tail page 127 */
      for (uint32_t t = 127U * 64U; t < 128U * 64U; ++t) {
        if ((t % n_q) == tq) mf[(size_t)tq * mask_st + t] = 0x0000U;
      }
      needle_toks[tq] = (p_lo + 14U) * 64U + 19U;
    }

    for (uint32_t g = 0U; g < n_head_kv; ++g) {
      for (uint32_t t = 0U; t < n_kv; ++t) {
        uint8_t* kr = kb + ((size_t)g * n_kv + t) * k_rb;
        uint8_t* vr = vb + ((size_t)g * n_kv + t) * v_rb;
        int needle_owner = -1;
        for (uint32_t tq = 0U; tq < n_q; ++tq) {
          if (t == needle_toks[tq]) needle_owner = (int)tq;
        }
        for (uint32_t b = 0U; b < 4U; ++b) {
          uint8_t* kp = kr + b * 34U;
          uint8_t* vp = vr + b * 18U;
          const uint16_t dk_h = test_f32_to_f16(needle_owner >= 0 ? 0.12f : 0.005f);
          const uint16_t dv_h = test_f32_to_f16(needle_owner >= 0 ? 0.5f : 0.02f);
          memcpy(kp, &dk_h, 2U);
          memcpy(vp, &dv_h, 2U);
          for (uint32_t i = 0U; i < 32U; ++i) {
            const uint32_t d = b * 32U + i;
            const int8_t qv = (needle_owner >= 0)
                                  ? (int8_t)(((d & 3U) == (uint32_t)needle_owner) ? 100 : -12)
                                  : (int8_t)(((int)((t + g + d) % 7U)) - 3);
            kp[2U + i] = (uint8_t)qv;
          }
          for (uint32_t i = 0U; i < 16U; ++i) {
            const uint8_t val = (needle_owner >= 0) ? (uint8_t)(10U + (uint32_t)needle_owner) : 8U;
            vp[2U + i] = (uint8_t)(val | (val << 4U));
          }
        }
      }
    }

    mf_compute_attention_request req;
    memset(&req, 0, sizeof(req));
    req.out = o_va;
    req.q = q_va;
    req.k = k_va;
    req.v = v_va;
    req.mask = m_va;
    req.dv = dv;
    req.n_kv = n_kv;
    req.n_head = n_head;
    req.n_head_kv = n_head_kv;
    req.n_q = n_q;
    req.scale = scale;
    req.q_st_t = n_head * dv;
    req.q_st_h = dv;
    req.kv_st_k = 1U;
    req.kv_st_g = n_kv;
    req.mask_st_t = mask_st;
    req.out_st_h = dv;
    req.out_st_t = n_head * dv;
    req.mask_pass = mask_pass_f32;

    mf_vk_queue_set_graph_async(true);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req, sizeof(req), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());
    mf_vk_queue_set_graph_async(false);

    const float* of = (const float*)o_h;
    double worst_needle = 0.0;
    for (uint32_t tq = 0U; tq < n_q; ++tq) {
      const double expected = 0.5 * (double)((int)(10U + tq) - 8);
      for (uint32_t h = 0U; h < n_head; ++h) {
        for (uint32_t d = 0U; d < dv; ++d) {
          const double e = fabs((double)of[(tq * n_head + h) * dv + d] - expected);
          if (e > worst_needle) worst_needle = e;
        }
      }
    }
    printf("Unified-KV Disjoint Sparse Needle Recovery (M=4, n_kv=8192, 30->24 pages/slot): worst_err=%.3e (PASS)\n",
           worst_needle);
    fflush(stdout);
    assert(worst_needle < 5e-2);

    (void)mf_vk_direct_free(o_h, o_bytes);
    (void)mf_vk_direct_free(m_h, m_bytes);
    (void)mf_vk_direct_free(v_h, v_bytes);
    (void)mf_vk_direct_free(k_h, k_bytes);
    (void)mf_vk_direct_free(q_h, q_bytes);
  }

  (void)mf_vk_direct_free(h64_host, h64_bytes);
}

static void run_gpu_unified_kv_segmented_suffix_parity_test(void) {
  /* Verify unified-KV segmented multi-slot suffix Sparse CoopMat across:
   *  1. Exact active-page compaction with heterogeneous segment lengths ([12, 16, 5, 11] = 44 tok,
   *     max_seg_len=16 -> pack_heads=4, F32 Q & F16 Q, F32/F16/FWHT64_F32/FWHT64_F16 outputs) AND
   *     n_q > 64 ([20, 20, 20, 20] = 80 tok, max_seg_len=20 -> pack_heads=2, F16 Q + FWHT64 F16),
   *     including per-segment causal tail growth + shared interleaved partial tail page, verified
   *     against exact CPU FP64 attention.
   *  2. Sparse needle recovery at n_kv=8192 (128 pages, 30 active pages/slot > total_k=24) with
   *     4 heterogeneous segments ([18, 22, 14, 20] = 74 tok > 64, F16 Q + F32 Q) and distinct
   *     planted needles per slot -> verifies 0 cross-slot leakage and exact needle recovery for
   *     both q_mid and q_last tokens. */
  const uint32_t n_head = 28U;
  const uint32_t n_head_kv = 4U;
  const uint32_t group = n_head / n_head_kv;
  const uint32_t dv = 128U;
  const uint32_t k_rb = 136U;
  const uint32_t v_rb = 72U;
  const float scale = 1.0f / sqrtf((float)dv);
  const uint32_t base_mp = 1U | 4U | 256U | 512U; /* has_mask|Q8K|Q4V|split_kv */
  mf_compute_context ctx = mf_vk_direct_context();

  const size_t h64_bytes = 64U * 64U * sizeof(float);
  void* h64_host = NULL;
  uint64_t h64_va = 0ULL;
  assert(mf_vk_direct_alloc_host_cached(h64_bytes, &h64_host, &h64_va) == 0);
  float* h64 = (float*)h64_host;
  for (uint32_t r = 0U; r < 64U; ++r) {
    for (uint32_t c = 0U; c < 64U; ++c) {
      h64[r * 64U + c] = (__builtin_parity(r & c) ? -0.125f : 0.125f);
    }
  }

  /* Part 1: Exact compaction — Case 0: heterogeneous [12,16,5,11]=44 (pack_heads=4);
   *         Case 1: n_q>64 [20,20,20,20]=80 (pack_heads=2, F16 Q + FWHT64 F16). */
  const uint32_t seg_lens_cases[2][4] = {{12U, 16U, 5U, 11U}, {20U, 20U, 20U, 20U}};
  for (uint32_t ci = 0U; ci < 2U; ++ci) {
    const uint32_t num_segs = 4U;
    uint32_t seg_starts[4];
    uint32_t n_q = 0U;
    for (uint32_t s = 0U; s < num_segs; ++s) {
      seg_starts[s] = n_q;
      n_q += seg_lens_cases[ci][s];
    }
    const uint32_t n_kv = 2048U; /* 32 pages */
    const uint32_t mask_st = n_kv;
    const size_t q32_bytes = (size_t)n_q * n_head * dv * sizeof(float);
    const size_t q16_bytes = (size_t)n_q * n_head * dv * sizeof(uint16_t);
    const size_t o32_bytes = q32_bytes;
    const size_t o16_bytes = q16_bytes;
    const size_t k_bytes = (size_t)n_head_kv * n_kv * k_rb;
    const size_t v_bytes = (size_t)n_head_kv * n_kv * v_rb;
    const size_t m_bytes = (size_t)n_q * mask_st * sizeof(uint16_t);

    void *q32_h = NULL, *q16_h = NULL, *k_h = NULL, *v_h = NULL, *m_h = NULL;
    void *o32_h = NULL, *o16_h = NULL, *oh16_f32q_h = NULL, *oh16_f16q_h = NULL;
    uint64_t q32_va = 0, q16_va = 0, k_va = 0, v_va = 0, m_va = 0;
    uint64_t o32_va = 0, o16_va = 0, oh16_f32q_va = 0, oh16_f16q_va = 0;
    assert(mf_vk_direct_alloc_host_cached(q32_bytes, &q32_h, &q32_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(q16_bytes, &q16_h, &q16_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(k_bytes, &k_h, &k_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(v_bytes, &v_h, &v_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(m_bytes, &m_h, &m_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o32_bytes, &o32_h, &o32_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o16_bytes, &o16_h, &o16_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o16_bytes, &oh16_f32q_h, &oh16_f32q_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o16_bytes, &oh16_f16q_h, &oh16_f16q_va) == 0);

    float* qf = (float*)q32_h;
    uint16_t* qh = (uint16_t*)q16_h;
    uint8_t* kb = (uint8_t*)k_h;
    uint8_t* vb = (uint8_t*)v_h;
    uint16_t* mf = (uint16_t*)m_h;

    for (uint32_t tq = 0U; tq < n_q; ++tq) {
      for (uint32_t h = 0U; h < n_head; ++h) {
        for (uint32_t d = 0U; d < dv; ++d) {
          const float v = sinf(0.09f * (float)(tq * 29U + h * 11U + d + 1U)) * 0.42f;
          const uint16_t vh = test_f32_to_f16(v);
          qf[(tq * n_head + h) * dv + d] = test_f16_to_f32(vh);
          qh[(tq * n_head + h) * dv + d] = vh;
        }
      }
      for (uint32_t t = 0U; t < n_kv; ++t) mf[(size_t)tq * mask_st + t] = 0xFC00U;
    }

    /* Build per-segment disjoint historical pages + causal suffix tokens + shared tail page 31 */
    for (uint32_t s = 0U; s < num_segs; ++s) {
      const uint32_t p_lo = 1U + s * 6U; /* 4 full historical pages [p_lo..p_lo+3] */
      const uint32_t suffix_base = (p_lo + 4U) * 64U;
      for (uint32_t off = 0U; off < seg_lens_cases[ci][s]; ++off) {
        const uint32_t tq = seg_starts[s] + off;
        uint16_t* mrow = mf + (size_t)tq * mask_st;
        for (uint32_t t = p_lo * 64U; t < (p_lo + 4U) * 64U; ++t) mrow[t] = 0x0000U;
        for (uint32_t t = 0U; t <= off; ++t) mrow[suffix_base + t] = 0x0000U;
        /* Interleaved shared partial tail page 31 owned per segment */
        for (uint32_t t = 31U * 64U; t < 32U * 64U; ++t) {
          if ((t % num_segs) == s) mrow[t] = 0x0000U;
        }
      }
    }

    float* k_deq = (float*)malloc((size_t)n_head_kv * n_kv * dv * sizeof(float));
    float* v_deq = (float*)malloc((size_t)n_head_kv * n_kv * dv * sizeof(float));
    assert(k_deq != NULL && v_deq != NULL);
    for (uint32_t g = 0U; g < n_head_kv; ++g) {
      for (uint32_t t = 0U; t < n_kv; ++t) {
        uint8_t* kr = kb + ((size_t)g * n_kv + t) * k_rb;
        uint8_t* vr = vb + ((size_t)g * n_kv + t) * v_rb;
        float* kd = k_deq + ((size_t)g * n_kv + t) * dv;
        float* vd = v_deq + ((size_t)g * n_kv + t) * dv;
        for (uint32_t b = 0U; b < 4U; ++b) {
          uint8_t* kp = kr + b * 34U;
          uint8_t* vp = vr + b * 18U;
          const uint16_t dk_h = test_f32_to_f16(0.02f + 0.004f * (float)((t + g + b) & 7U));
          const uint16_t dv_h = test_f32_to_f16(0.05f + 0.01f * (float)((t + g + b) & 7U));
          const float dk = test_f16_to_f32(dk_h);
          const float dvf = test_f16_to_f32(dv_h);
          memcpy(kp, &dk_h, 2U);
          memcpy(vp, &dv_h, 2U);
          for (uint32_t i = 0U; i < 32U; ++i) {
            const int8_t qv = (int8_t)(((int)((g * 17U + t * 11U + b * 7U + i * 5U) % 29U)) - 14);
            kp[2U + i] = (uint8_t)qv;
            kd[b * 32U + i] = dk * (float)qv;
          }
          for (uint32_t i = 0U; i < 16U; ++i) {
            const uint8_t lo = (uint8_t)((g + t + b + i * 3U) & 15U);
            const uint8_t hi = (uint8_t)((g + t * 5U + b + i * 7U) & 15U);
            vp[2U + i] = (uint8_t)(lo | (hi << 4U));
            vd[b * 32U + i] = dvf * (float)((int)lo - 8);
            vd[b * 32U + 16U + i] = dvf * (float)((int)hi - 8);
          }
        }
      }
    }

    mf_compute_attention_request req;
    memset(&req, 0, sizeof(req));
    req.out = o32_va;
    req.q = q32_va;
    req.k = k_va;
    req.v = v_va;
    req.mask = m_va;
    req.dv = dv;
    req.n_kv = n_kv;
    req.n_head = n_head;
    req.n_head_kv = n_head_kv;
    req.n_q = n_q;
    req.scale = scale;
    req.q_st_t = n_head * dv;
    req.q_st_h = dv;
    req.kv_st_k = 1U;
    req.kv_st_g = n_kv;
    req.mask_st_t = mask_st;
    req.out_st_h = dv;
    req.out_st_t = n_head * dv;
    req.mask_pass = base_mp | 2048U;

    mf_vk_sparse_attn_stats_t s0, s1;
    mf_vk_direct_sparse_attn_stats(&s0);
    mf_vk_queue_set_graph_async(true);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req, sizeof(req), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    mf_compute_attention_request req16 = req;
    req16.out = o16_va;
    req16.mask_pass = base_mp | 2U | 2048U;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req16, sizeof(req16), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    mf_compute_attention_hadamard_request hreq_f32q;
    memset(&hreq_f32q, 0, sizeof(hreq_f32q));
    hreq_f32q.batch.base = req16;
    hreq_f32q.batch.base.out = oh16_f32q_va;
    hreq_f32q.batch.n_streams = 1U;
    hreq_f32q.had_addr = h64_va;
    hreq_f32q.had_dim = 64U;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq_f32q, sizeof(hreq_f32q), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    mf_compute_attention_hadamard_request hreq_f16q = hreq_f32q;
    hreq_f16q.batch.base.q = q16_va;
    hreq_f16q.batch.base.out = oh16_f16q_va;
    hreq_f16q.batch.base.mask_pass = base_mp | 2U | 2048U | 32768U; /* q_is_f16 */
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq_f16q, sizeof(hreq_f16q), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());
    mf_vk_queue_set_graph_async(false);
    mf_vk_direct_sparse_attn_stats(&s1);
    assert(s1.dispatches - s0.dispatches == 4U * num_segs);

    const float* o32 = (const float*)o32_h;
    const uint16_t* o16 = (const uint16_t*)o16_h;
    const uint16_t* oh16_32 = (const uint16_t*)oh16_f32q_h;
    const uint16_t* oh16_16 = (const uint16_t*)oh16_f16q_h;
    double w32 = 0.0, w16 = 0.0, wh32 = 0.0, wh16 = 0.0;
    /* Verify first, middle, and last query of every segment against exact CPU FP64 */
    for (uint32_t s = 0U; s < num_segs; ++s) {
      const uint32_t slen = seg_lens_cases[ci][s];
      const uint32_t check_offs[3] = {0U, slen / 2U, slen - 1U};
      for (uint32_t co = 0U; co < 3U; ++co) {
        const uint32_t tq = seg_starts[s] + check_offs[co];
        const uint16_t* mrow = mf + (size_t)tq * mask_st;
        for (uint32_t h = 0U; h < n_head; ++h) {
          const uint32_t g = h / group;
          const float* qv = qf + (tq * n_head + h) * dv;
          double m_max = -1e30;
          for (uint32_t t = 0U; t < n_kv; ++t) {
            if (mrow[t] == 0xFC00U) continue;
            const float* kv = k_deq + ((size_t)g * n_kv + t) * dv;
            double dot = 0.0;
            for (uint32_t d = 0U; d < dv; ++d) dot += (double)qv[d] * (double)kv[d];
            dot *= (double)scale;
            if (dot > m_max) m_max = dot;
          }
          double acc[128] = {0.0};
          double l_sum = 0.0;
          for (uint32_t t = 0U; t < n_kv; ++t) {
            if (mrow[t] == 0xFC00U) continue;
            const float* kv = k_deq + ((size_t)g * n_kv + t) * dv;
            const float* vv = v_deq + ((size_t)g * n_kv + t) * dv;
            double dot = 0.0;
            for (uint32_t d = 0U; d < dv; ++d) dot += (double)qv[d] * (double)kv[d];
            const double w = exp(dot * (double)scale - m_max);
            l_sum += w;
            for (uint32_t d = 0U; d < dv; ++d) acc[d] += w * (double)vv[d];
          }
          double ref_o[128], ref_h[128];
          for (uint32_t d = 0U; d < dv; ++d) ref_o[d] = acc[d] / l_sum;
          for (uint32_t blk = 0U; blk < 2U; ++blk) {
            for (uint32_t c = 0U; c < 64U; ++c) {
              double sum = 0.0;
              for (uint32_t r = 0U; r < 64U; ++r) {
                sum += ref_o[blk * 64U + r] * (double)h64[r * 64U + c];
              }
              ref_h[blk * 64U + c] = sum;
            }
          }
          const size_t base = ((size_t)tq * n_head + h) * dv;
          for (uint32_t d = 0U; d < dv; ++d) {
            const double e32 = fabs((double)o32[base + d] - ref_o[d]);
            const double e16 = fabs((double)test_f16_to_f32(o16[base + d]) - ref_o[d]);
            const double eh32 = fabs((double)test_f16_to_f32(oh16_32[base + d]) - ref_h[d]);
            const double eh16 = fabs((double)test_f16_to_f32(oh16_16[base + d]) - ref_h[d]);
            if (e32 > w32) w32 = e32;
            if (e16 > w16) w16 = e16;
            if (eh32 > wh32) wh32 = eh32;
            if (eh16 > wh16) wh16 = eh16;
          }
        }
      }
    }
    printf("Unified-KV Segmented Suffix Exact CoopMat Parity (n_q=%u, segs=4, pack=%u): f32=%.3e f16=%.3e fwht64_f32q=%.3e fwht64_f16q=%.3e (PASS)\n",
           n_q, (ci == 0U) ? 4U : 2U, w32, w16, wh32, wh16);
    fflush(stdout);
    assert(w32 < 2e-3);
    assert(w16 < 4e-3);
    assert(wh32 < 4e-3);
    assert(wh16 < 4e-3);

    free(v_deq);
    free(k_deq);
    (void)mf_vk_direct_free(oh16_f16q_h, o16_bytes);
    (void)mf_vk_direct_free(oh16_f32q_h, o16_bytes);
    (void)mf_vk_direct_free(o16_h, o16_bytes);
    (void)mf_vk_direct_free(o32_h, o32_bytes);
    (void)mf_vk_direct_free(m_h, m_bytes);
    (void)mf_vk_direct_free(v_h, v_bytes);
    (void)mf_vk_direct_free(k_h, k_bytes);
    (void)mf_vk_direct_free(q16_h, q16_bytes);
    (void)mf_vk_direct_free(q32_h, q32_bytes);
  }

  /* Part 2: Sparse needle recovery across 4 heterogeneous segments (n_q=74 > 64, F16 Q, n_kv=8192) */
  {
    const uint32_t num_segs = 4U;
    const uint32_t slens[4] = {18U, 22U, 14U, 20U};
    uint32_t sstarts[4];
    uint32_t n_q = 0U;
    for (uint32_t s = 0U; s < num_segs; ++s) {
      sstarts[s] = n_q;
      n_q += slens[s];
    }
    const uint32_t n_kv = 8192U; /* 128 pages */
    const uint32_t mask_st = n_kv;
    const size_t q16_bytes = (size_t)n_q * n_head * dv * sizeof(uint16_t);
    const size_t o16_bytes = q16_bytes;
    const size_t k_bytes = (size_t)n_head_kv * n_kv * k_rb;
    const size_t v_bytes = (size_t)n_head_kv * n_kv * v_rb;
    const size_t m_bytes = (size_t)n_q * mask_st * sizeof(uint16_t);
    void *q16_h = NULL, *k_h = NULL, *v_h = NULL, *m_h = NULL, *o16_h = NULL;
    uint64_t q16_va = 0, k_va = 0, v_va = 0, m_va = 0, o16_va = 0;
    assert(mf_vk_direct_alloc_host_cached(q16_bytes, &q16_h, &q16_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(k_bytes, &k_h, &k_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(v_bytes, &v_h, &v_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(m_bytes, &m_h, &m_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o16_bytes, &o16_h, &o16_va) == 0);

    uint16_t* qh = (uint16_t*)q16_h;
    uint8_t* kb = (uint8_t*)k_h;
    uint8_t* vb = (uint8_t*)v_h;
    uint16_t* mf = (uint16_t*)m_h;
    uint32_t needle_toks[4];
    for (uint32_t tq = 0U; tq < n_q; ++tq) {
      for (uint32_t t = 0U; t < n_kv; ++t) mf[(size_t)tq * mask_st + t] = 0xFC00U;
    }
    for (uint32_t s = 0U; s < num_segs; ++s) {
      const uint32_t p_lo = s * 31U;
      needle_toks[s] = (p_lo + 14U) * 64U + 17U;
      for (uint32_t off = 0U; off < slens[s]; ++off) {
        const uint32_t tq = sstarts[s] + off;
        for (uint32_t h = 0U; h < n_head; ++h) {
          for (uint32_t d = 0U; d < dv; ++d) {
            const float val = ((d & 3U) == s) ? 0.8f : -0.1f;
            qh[(tq * n_head + h) * dv + d] = test_f32_to_f16(val);
          }
        }
        uint16_t* mrow = mf + (size_t)tq * mask_st;
        for (uint32_t t = p_lo * 64U; t < (p_lo + 29U) * 64U; ++t) mrow[t] = 0x0000U;
        for (uint32_t t = 0U; t <= off; ++t) mrow[(p_lo + 29U) * 64U + t] = 0x0000U;
        for (uint32_t t = 127U * 64U; t < 128U * 64U; ++t) {
          if ((t % num_segs) == s) mrow[t] = 0x0000U;
        }
      }
    }
    for (uint32_t g = 0U; g < n_head_kv; ++g) {
      for (uint32_t t = 0U; t < n_kv; ++t) {
        uint8_t* kr = kb + ((size_t)g * n_kv + t) * k_rb;
        uint8_t* vr = vb + ((size_t)g * n_kv + t) * v_rb;
        int owner = -1;
        for (uint32_t s = 0U; s < num_segs; ++s) {
          if (t == needle_toks[s]) owner = (int)s;
        }
        for (uint32_t b = 0U; b < 4U; ++b) {
          uint8_t* kp = kr + b * 34U;
          uint8_t* vp = vr + b * 18U;
          const uint16_t dk_h = test_f32_to_f16(owner >= 0 ? 0.12f : 0.005f);
          const uint16_t dv_h = test_f32_to_f16(owner >= 0 ? 0.5f : 0.02f);
          memcpy(kp, &dk_h, 2U);
          memcpy(vp, &dv_h, 2U);
          for (uint32_t i = 0U; i < 32U; ++i) {
            const uint32_t d = b * 32U + i;
            const int8_t qv = (owner >= 0)
                                  ? (int8_t)(((d & 3U) == (uint32_t)owner) ? 100 : -12)
                                  : (int8_t)(((int)((t + g + d) % 7U)) - 3);
            kp[2U + i] = (uint8_t)qv;
          }
          for (uint32_t i = 0U; i < 16U; ++i) {
            const uint8_t val = (owner >= 0) ? (uint8_t)(10U + (uint32_t)owner) : 8U;
            vp[2U + i] = (uint8_t)(val | (val << 4U));
          }
        }
      }
    }

    mf_compute_attention_request req;
    memset(&req, 0, sizeof(req));
    req.out = o16_va;
    req.q = q16_va;
    req.k = k_va;
    req.v = v_va;
    req.mask = m_va;
    req.dv = dv;
    req.n_kv = n_kv;
    req.n_head = n_head;
    req.n_head_kv = n_head_kv;
    req.n_q = n_q;
    req.scale = scale;
    req.q_st_t = n_head * dv;
    req.q_st_h = dv;
    req.kv_st_k = 1U;
    req.kv_st_g = n_kv;
    req.mask_st_t = mask_st;
    req.out_st_h = dv;
    req.out_st_t = n_head * dv;
    req.mask_pass = base_mp | 2U | 32768U; /* F16 Q + F16 Out, n_q=74 > 64 */

    mf_vk_sparse_attn_stats_t s0, s1;
    mf_vk_direct_sparse_attn_stats(&s0);
    mf_vk_queue_set_graph_async(true);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req, sizeof(req), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());
    mf_vk_queue_set_graph_async(false);
    mf_vk_direct_sparse_attn_stats(&s1);
    assert(s1.dispatches - s0.dispatches == num_segs);

    const uint16_t* o16 = (const uint16_t*)o16_h;
    double worst_needle = 0.0;
    for (uint32_t s = 0U; s < num_segs; ++s) {
      const double expected = 0.5 * (double)((int)(10U + s) - 8);
      const uint32_t check_qs[2] = {sstarts[s] + slens[s] / 2U, sstarts[s] + slens[s] - 1U};
      for (uint32_t cq = 0U; cq < 2U; ++cq) {
        const uint32_t tq = check_qs[cq];
        for (uint32_t h = 0U; h < n_head; ++h) {
          for (uint32_t d = 0U; d < dv; ++d) {
            const double e = fabs((double)test_f16_to_f32(o16[(tq * n_head + h) * dv + d]) - expected);
            if (e > worst_needle) worst_needle = e;
          }
        }
      }
    }
    printf("Unified-KV Segmented Suffix Sparse Needle Recovery (n_q=74, segs=4, F16Q, n_kv=8192): worst_err=%.3e (PASS)\n",
           worst_needle);
    fflush(stdout);
    assert(worst_needle < 5e-2);

    (void)mf_vk_direct_free(o16_h, o16_bytes);
    (void)mf_vk_direct_free(m_h, m_bytes);
    (void)mf_vk_direct_free(v_h, v_bytes);
    (void)mf_vk_direct_free(k_h, k_bytes);
    (void)mf_vk_direct_free(q16_h, q16_bytes);
  }

  (void)mf_vk_direct_free(h64_host, h64_bytes);
}

static void run_gpu_unified_kv_cached_pids_unigraph_test(void) {
  /* Verify cross-layer cached compacted unified-KV page table (cache_pids_write on Layer 0 ->
   * cache_pids_read on Layer 1) across UniGraph capture + in-place mutated-mask replay AND
   * Slot-0 interior-hole isolation (M=1, n_kv=8192 with 6,208-token -inf distractor hole). */
  const uint32_t n_head = 28U;
  const uint32_t n_head_kv = 4U;
  const uint32_t dv = 128U;
  const uint32_t k_rb = 136U;
  const uint32_t v_rb = 72U;
  const float scale = 1.0f / sqrtf((float)dv);
  const uint32_t mask_pass_f32 = 1U | 4U | 256U | 512U | 2048U; /* has_mask|Q8K|Q4V|split_kv|disjoint */
  mf_compute_context ctx = mf_vk_direct_context();

  /* Part 1: 2-Layer UniGraph Capture + Mutated-Mask Replay (M=4, n_kv=8192) */
  if (mf_vk_graph_capture_supported()) {
    const uint32_t n_q = 4U;
    const uint32_t n_kv = 8192U;
    const uint32_t mask_st = n_kv;
    const size_t q_bytes = (size_t)n_q * n_head * dv * sizeof(float);
    const size_t o_bytes = q_bytes;
    const size_t k_bytes = (size_t)n_head_kv * n_kv * k_rb;
    const size_t v_bytes = (size_t)n_head_kv * n_kv * v_rb;
    const size_t m_bytes = (size_t)n_q * mask_st * sizeof(uint16_t);

    void *q_h = NULL, *k0_h = NULL, *v0_h = NULL, *k1_h = NULL, *v1_h = NULL;
    void *m_h = NULL, *o0_h = NULL, *o1_h = NULL;
    uint64_t q_va = 0, k0_va = 0, v0_va = 0, k1_va = 0, v1_va = 0, m_va = 0, o0_va = 0, o1_va = 0;
    assert(mf_vk_direct_alloc_host_cached(q_bytes, &q_h, &q_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(k_bytes, &k0_h, &k0_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(v_bytes, &v0_h, &v0_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(k_bytes, &k1_h, &k1_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(v_bytes, &v1_h, &v1_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(m_bytes, &m_h, &m_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o_bytes, &o0_h, &o0_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o_bytes, &o1_h, &o1_va) == 0);

    float* qf = (float*)q_h;
    uint8_t* k0b = (uint8_t*)k0_h;
    uint8_t* v0b = (uint8_t*)v0_h;
    uint8_t* k1b = (uint8_t*)k1_h;
    uint8_t* v1b = (uint8_t*)v1_h;
    uint16_t* mf = (uint16_t*)m_h;

    for (uint32_t tq = 0U; tq < n_q; ++tq) {
      for (uint32_t h = 0U; h < n_head; ++h) {
        for (uint32_t d = 0U; d < dv; ++d) {
          qf[(tq * n_head + h) * dv + d] = (((d >> 2U) & 3U) == tq) ? 0.8f : 0.1f;
        }
      }
    }
    /* Plant needles in every 31-page slot block for Layer 0 (val=10+slot) and Layer 1 (val=11+slot) */
    uint32_t needle_toks[4];
    for (uint32_t slot = 0U; slot < 4U; ++slot) {
      needle_toks[slot] = (slot * 31U + 14U) * 64U + 19U;
    }
    for (uint32_t g = 0U; g < n_head_kv; ++g) {
      for (uint32_t t = 0U; t < n_kv; ++t) {
        int slot_owner = -1;
        for (uint32_t s = 0U; s < 4U; ++s) {
          if (t == needle_toks[s]) slot_owner = (int)s;
        }
        uint8_t* k0r = k0b + ((size_t)g * n_kv + t) * k_rb;
        uint8_t* v0r = v0b + ((size_t)g * n_kv + t) * v_rb;
        uint8_t* k1r = k1b + ((size_t)g * n_kv + t) * k_rb;
        uint8_t* v1r = v1b + ((size_t)g * n_kv + t) * v_rb;
        for (uint32_t b = 0U; b < 4U; ++b) {
          const uint16_t dk_h = test_f32_to_f16(slot_owner >= 0 ? 0.12f : 0.005f);
          const uint16_t dv_h = test_f32_to_f16(slot_owner >= 0 ? 0.5f : 0.02f);
          memcpy(k0r + b * 34U, &dk_h, 2U);
          memcpy(v0r + b * 18U, &dv_h, 2U);
          memcpy(k1r + b * 34U, &dk_h, 2U);
          memcpy(v1r + b * 18U, &dv_h, 2U);
          for (uint32_t i = 0U; i < 32U; ++i) {
            const uint32_t d = b * 32U + i;
            /* Key matches ALL 4 query signatures strongly so whichever query's mask points to slot s recovers slot s's needle! */
            const int8_t qv = (slot_owner >= 0) ? (int8_t)100
                                                : (int8_t)(((int)((t + g + d) % 7U)) - 3);
            k0r[b * 34U + 2U + i] = (uint8_t)qv;
            k1r[b * 34U + 2U + i] = (uint8_t)qv;
          }
          for (uint32_t i = 0U; i < 16U; ++i) {
            const uint8_t v0 = (slot_owner >= 0) ? (uint8_t)(10U + (uint32_t)slot_owner) : 8U;
            const uint8_t v1 = (slot_owner >= 0) ? (uint8_t)(11U + (uint32_t)slot_owner) : 8U;
            v0r[b * 18U + 2U + i] = (uint8_t)(v0 | (v0 << 4U));
            v1r[b * 18U + 2U + i] = (uint8_t)(v1 | (v1 << 4U));
          }
        }
      }
    }

    /* Helper lambda-equivalent via loop: phase 0 maps tq->slot=tq; phase 1 rotates tq->slot=(tq+2)&3 */
    for (uint32_t tq = 0U; tq < n_q; ++tq) {
      for (uint32_t t = 0U; t < n_kv; ++t) mf[(size_t)tq * mask_st + t] = 0xFC00U;
      const uint32_t p_lo = tq * 31U;
      for (uint32_t t = p_lo * 64U; t < (p_lo + 30U) * 64U; ++t) mf[(size_t)tq * mask_st + t] = 0x0000U;
    }

    mf_compute_attention_request req0;
    memset(&req0, 0, sizeof(req0));
    req0.out = o0_va;
    req0.q = q_va;
    req0.k = k0_va;
    req0.v = v0_va;
    req0.mask = m_va;
    req0.dv = dv;
    req0.n_kv = n_kv;
    req0.n_head = n_head;
    req0.n_head_kv = n_head_kv;
    req0.n_q = n_q;
    req0.scale = scale;
    req0.q_st_t = n_head * dv;
    req0.q_st_h = dv;
    req0.kv_st_k = 1U;
    req0.kv_st_g = n_kv;
    req0.mask_st_t = mask_st;
    req0.out_st_h = dv;
    req0.out_st_t = n_head * dv;
    req0.mask_pass = mask_pass_f32;

    mf_compute_attention_request req1 = req0;
    req1.out = o1_va;
    req1.k = k1_va;
    req1.v = v1_va;

    /* Warmup layer metadata outside capture */
    mf_vk_queue_begin_graph();
    mf_vk_queue_set_graph_async(true);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req0, sizeof(req0), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req1, sizeof(req1), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());
    mf_vk_queue_set_graph_async(false);

    /* Capture 2-layer unified-KV UniGraph (Layer 0 = cache_pids_write, Layer 1 = cache_pids_read) */
    mf_vk_sparse_attn_stats_t sp_before, sp_after;
    mf_vk_direct_sparse_attn_stats(&sp_before);
    const uint32_t cap_nkv[2] = {n_kv, n_kv};
    const uint32_t cap_mst[2] = {mask_st, mask_st};
    mf_vk_queue_begin_graph();
    assert(mf_vk_step_params_update(cap_nkv, cap_mst, 2U));
    assert(mf_vk_graph_begin_capture(1U));
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req0, sizeof(req0), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req1, sizeof(req1), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    const uint64_t graph = mf_vk_graph_end_capture(true);
    assert(graph != 0U);

    /* Replay 1 (identity slot map) and Replay 2 (mutated mask rotating slots by +2 in-place!) */
    double worst_r1 = 0.0, worst_r2 = 0.0;
    for (uint32_t phase = 0U; phase < 2U; ++phase) {
      if (phase == 1U) {
        for (uint32_t tq = 0U; tq < n_q; ++tq) {
          for (uint32_t t = 0U; t < n_kv; ++t) mf[(size_t)tq * mask_st + t] = 0xFC00U;
          const uint32_t slot = (tq + 2U) & 3U;
          const uint32_t p_lo = slot * 31U;
          for (uint32_t t = p_lo * 64U; t < (p_lo + 30U) * 64U; ++t) {
            mf[(size_t)tq * mask_st + t] = 0x0000U;
          }
        }
      }
      memset(o0_h, 0, o_bytes);
      memset(o1_h, 0, o_bytes);
      assert(mf_vk_step_params_update(cap_nkv, cap_mst, 2U));
      assert(mf_vk_graph_replay(graph, true));
      assert(mf_vk_queue_flush());
      const float* o0 = (const float*)o0_h;
      const float* o1 = (const float*)o1_h;
      double worst = 0.0;
      for (uint32_t tq = 0U; tq < n_q; ++tq) {
        const uint32_t slot = (phase == 0U) ? tq : ((tq + 2U) & 3U);
        const double exp0 = 0.5 * (double)((int)(10U + slot) - 8);
        const double exp1 = 0.5 * (double)((int)(11U + slot) - 8);
        for (uint32_t h = 0U; h < n_head; ++h) {
          for (uint32_t d = 0U; d < dv; ++d) {
            const size_t idx = ((size_t)tq * n_head + h) * dv + d;
            const double e0 = fabs((double)o0[idx] - exp0);
            const double e1 = fabs((double)o1[idx] - exp1);
            if (e0 > worst) worst = e0;
            if (e1 > worst) worst = e1;
          }
        }
      }
      if (phase == 0U) worst_r1 = worst; else worst_r2 = worst;
      assert(worst < 5e-2);
    }
    mf_vk_direct_sparse_attn_stats(&sp_after);
    assert(sp_after.dispatches - sp_before.dispatches == 24U); /* 2 layers * 4 queries * (1 cap + 2 replays) */
    mf_vk_graph_destroy(graph);
    printf("Unified-KV 2-Layer Cached-Pids UniGraph Capture+Mutated-Mask Replay (M=4, n_kv=8192): replay1=%.3e replay2=%.3e (PASS)\n",
           worst_r1, worst_r2);
    fflush(stdout);

    (void)mf_vk_direct_free(o1_h, o_bytes);
    (void)mf_vk_direct_free(o0_h, o_bytes);
    (void)mf_vk_direct_free(m_h, m_bytes);
    (void)mf_vk_direct_free(v1_h, v_bytes);
    (void)mf_vk_direct_free(k1_h, k_bytes);
    (void)mf_vk_direct_free(v0_h, v_bytes);
    (void)mf_vk_direct_free(k0_h, k_bytes);
    (void)mf_vk_direct_free(q_h, q_bytes);
  }

  /* Part 2: Slot-0 Interior-Hole Isolation (M=1, n_kv=8192, [0..1920) + [8128..8192) with distractor in hole) */
  {
    const uint32_t n_q = 1U;
    const uint32_t n_kv = 8192U;
    const uint32_t mask_st = n_kv;
    const size_t q_bytes = (size_t)n_head * dv * sizeof(float);
    const size_t o_bytes = q_bytes;
    const size_t k_bytes = (size_t)n_head_kv * n_kv * k_rb;
    const size_t v_bytes = (size_t)n_head_kv * n_kv * v_rb;
    const size_t m_bytes = (size_t)mask_st * sizeof(uint16_t);
    void *q_h = NULL, *k_h = NULL, *v_h = NULL, *m_h = NULL, *o_h = NULL;
    uint64_t q_va = 0, k_va = 0, v_va = 0, m_va = 0, o_va = 0;
    assert(mf_vk_direct_alloc_host_cached(q_bytes, &q_h, &q_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(k_bytes, &k_h, &k_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(v_bytes, &v_h, &v_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(m_bytes, &m_h, &m_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o_bytes, &o_h, &o_va) == 0);

    float* qf = (float*)q_h;
    for (uint32_t i = 0U; i < n_head * dv; ++i) qf[i] = 0.6f;
    uint16_t* mf = (uint16_t*)m_h;
    for (uint32_t t = 0U; t < n_kv; ++t) {
      mf[t] = (t < 1920U || t >= 8128U) ? 0x0000U : 0xFC00U;
    }
    const uint32_t true_needle = 14U * 64U + 13U;  /* inside [0..1920) */
    const uint32_t hole_distractor = 60U * 64U + 7U; /* inside masked-out [1920..8128) hole! */
    uint8_t* kb = (uint8_t*)k_h;
    uint8_t* vb = (uint8_t*)v_h;
    for (uint32_t g = 0U; g < n_head_kv; ++g) {
      for (uint32_t t = 0U; t < n_kv; ++t) {
        uint8_t* kr = kb + ((size_t)g * n_kv + t) * k_rb;
        uint8_t* vr = vb + ((size_t)g * n_kv + t) * v_rb;
        const bool is_true = (t == true_needle);
        const bool is_hole = (t == hole_distractor);
        for (uint32_t b = 0U; b < 4U; ++b) {
          const uint16_t dk_h = test_f32_to_f16(is_hole ? 0.5f : (is_true ? 0.12f : 0.005f));
          const uint16_t dv_h = test_f32_to_f16((is_true || is_hole) ? 0.5f : 0.02f);
          memcpy(kr + b * 34U, &dk_h, 2U);
          memcpy(vr + b * 18U, &dv_h, 2U);
          for (uint32_t i = 0U; i < 32U; ++i) {
            kr[b * 34U + 2U + i] = (uint8_t)((is_true || is_hole) ? 100 : 0);
          }
          for (uint32_t i = 0U; i < 16U; ++i) {
            const uint8_t vq = is_hole ? 15U : (is_true ? 12U : 8U);
            vr[b * 18U + 2U + i] = (uint8_t)(vq | (vq << 4U));
          }
        }
      }
    }

    mf_compute_attention_request req;
    memset(&req, 0, sizeof(req));
    req.out = o_va;
    req.q = q_va;
    req.k = k_va;
    req.v = v_va;
    req.mask = m_va;
    req.dv = dv;
    req.n_kv = n_kv;
    req.n_head = n_head;
    req.n_head_kv = n_head_kv;
    req.n_q = n_q;
    req.scale = scale;
    req.q_st_t = n_head * dv;
    req.q_st_h = dv;
    req.kv_st_k = 1U;
    req.kv_st_g = n_kv;
    req.mask_st_t = mask_st;
    req.out_st_h = dv;
    req.out_st_t = n_head * dv;
    req.mask_pass = mask_pass_f32;

    mf_vk_queue_begin_graph();
    mf_vk_queue_set_graph_async(true);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req, sizeof(req), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());
    mf_vk_queue_set_graph_async(false);

    const float* of = (const float*)o_h;
    const double expected = 0.5 * (12.0 - 8.0); /* 2.0, NOT hole distractor 3.5! */
    double worst_hole = 0.0;
    for (uint32_t i = 0U; i < n_head * dv; ++i) {
      const double e = fabs((double)of[i] - expected);
      if (e > worst_hole) worst_hole = e;
    }
    printf("Unified-KV Slot-0 Interior-Hole Isolation (M=1, n_kv=8192, hole=6208 tok): worst_err=%.3e (PASS)\n",
           worst_hole);
    fflush(stdout);
    assert(worst_hole < 5e-2);

    (void)mf_vk_direct_free(o_h, o_bytes);
    (void)mf_vk_direct_free(m_h, m_bytes);
    (void)mf_vk_direct_free(v_h, v_bytes);
    (void)mf_vk_direct_free(k_h, k_bytes);
    (void)mf_vk_direct_free(q_h, q_bytes);
  }
}

static void run_gpu_unified_kv_page_az_and_fast_fp_test(void) {
  /* Batch 69 hardware parity:
   * 1) PAGE_ALL_ZERO_MASK (Bit 30) skips mask loads on all-zero pages while NEVER skipping a page
   *    containing finite non-zero mask bias (+10.0f on t1 vs 0.0f on t0 with identical keys).
   * 2) FAST_FP (MF_METAFLUX_SPARSE_FAST_FP) on a sparse-tracked token-major K=Q8_0 buffer:
   *    - GPU in-place overwrite via SH_ROPE_FWHT128_KV automatically dirties fp_va[target >> 6]
   *      inside UniGraph capture+replay (planting a new needle & zeroing the old needle).
   *    - Host-side overwrite + mf_vk_direct_invalidate_sparse_host_range() invalidates fp_cpu. */
  const uint32_t n_head = 28U;
  const uint32_t n_head_kv = 4U;
  const uint32_t dv = 128U;
  const uint32_t k_rb = 136U;
  const uint32_t v_rb = 72U;
  const uint32_t n_q = 4U;
  const uint32_t n_kv = 8192U;
  const uint32_t mask_st = n_kv;
  const float scale = 1.0f / sqrtf((float)dv);
  const uint32_t mask_pass_f32 = 1U | 4U | 256U | 512U | 2048U; /* has_mask|Q8K|Q4V|split_kv|disjoint */
  mf_compute_context ctx = mf_vk_direct_context();

  const size_t q_bytes = (size_t)n_q * n_head * dv * sizeof(float);
  const size_t o_bytes = q_bytes;
  const size_t k_bytes = (size_t)n_kv * n_head_kv * k_rb;
  const size_t v_bytes = (size_t)n_kv * n_head_kv * v_rb;
  const size_t m_bytes = (size_t)n_q * mask_st * sizeof(uint16_t);
  const size_t h128_bytes = 128U * 128U * sizeof(float);
  const size_t rsrc_bytes = (size_t)2U * n_head_kv * dv * sizeof(float);
  const size_t rpos_bytes = 2U * sizeof(int32_t);
  const size_t ridx_bytes = 2U * sizeof(int32_t);

  void *q_h = NULL, *k_h = NULL, *v_h = NULL, *m_h = NULL, *o_h = NULL;
  void *h128_h = NULL, *rsrc_h = NULL, *rpos_h = NULL, *ridx_h = NULL;
  uint64_t q_va = 0, k_va = 0, v_va = 0, m_va = 0, o_va = 0;
  uint64_t h128_va = 0, rsrc_va = 0, rpos_va = 0, ridx_va = 0;
  assert(mf_vk_direct_alloc_host_cached(q_bytes, &q_h, &q_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(k_bytes, &k_h, &k_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(v_bytes, &v_h, &v_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(m_bytes, &m_h, &m_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(o_bytes, &o_h, &o_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(h128_bytes, &h128_h, &h128_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(rsrc_bytes, &rsrc_h, &rsrc_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(rpos_bytes, &rpos_h, &rpos_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(ridx_bytes, &ridx_h, &ridx_va) == 0);

  /* Mark K buffer as tracked (matching ggml_metaflux_buffer.c production contract -> enables FAST_FP). */
  mf_vk_direct_mark_sparse_tracked(k_h);

  float* hm128 = (float*)h128_h;
  const float sc128 = 1.0f / sqrtf(128.0f);
  for (uint32_t r = 0U; r < 128U; ++r) {
    for (uint32_t c = 0U; c < 128U; ++c) {
      hm128[r * 128U + c] = (__builtin_popcount(r & c) & 1) ? -sc128 : sc128;
    }
  }

  /* Query: positive constant on all dims so H_128(pos=0, [100,0,0,...]) -> uniform +100/sqrt(128) scores huge! */
  float* qf = (float*)q_h;
  for (uint32_t i = 0U; i < n_q * n_head * dv; ++i) qf[i] = 0.6f;

  /* Token-major layout matching GGML (kv_st_k = n_head_kv = 4, kv_st_g = 1):
   * - Slot 0 (tq=0): page 14 has TWO identical-key tokens t0 (v=1.0, mask=0.0) & t1 (v=3.0, mask=+10.0)
   *   -> finite non-zero bias MUST NOT be treated as PAGE_ALL_ZERO_MASK, so softmax selects t1 (out=3.0)!
   * - Slot 1 (tq=1): all-zero active pages [31..60], initial needle at p=45 (v=2.0),
   *   then GPU SH_ROPE_FWHT128_KV overwrites p=45 to 0 and plants new needle at p=38 (v=3.5),
   *   then host write + mf_vk_direct_invalidate_sparse_host_range() moves needle to p=52 (v=1.0). */
  const uint32_t s0_t0 = 14U * 64U + 10U;
  const uint32_t s0_t1 = 14U * 64U + 20U;
  const uint32_t s1_old = 45U * 64U + 7U;
  const uint32_t s1_gpu = 38U * 64U + 11U;
  const uint32_t s1_cpu = 52U * 64U + 3U;

  uint8_t* kb = (uint8_t*)k_h;
  uint8_t* vb = (uint8_t*)v_h;
  for (uint32_t t = 0U; t < n_kv; ++t) {
    const bool is_k_hot = (t == s0_t0 || t == s0_t1 || t == s1_old);
    uint8_t vq_val = 8U; /* 0.0 */
    if (t == s0_t0) vq_val = 10U;       /* 0.5 * (10 - 8) = 1.0 */
    else if (t == s0_t1) vq_val = 14U;  /* 0.5 * (14 - 8) = 3.0 */
    else if (t == s1_old) vq_val = 12U; /* 0.5 * (12 - 8) = 2.0 */
    else if (t == s1_gpu) vq_val = 15U; /* 0.5 * (15 - 8) = 3.5 */
    else if (t == s1_cpu) vq_val = 10U; /* 0.5 * (10 - 8) = 1.0 */
    for (uint32_t g = 0U; g < n_head_kv; ++g) {
      uint8_t* kr = kb + ((size_t)t * n_head_kv + g) * k_rb;
      uint8_t* vr = vb + ((size_t)t * n_head_kv + g) * v_rb;
      for (uint32_t b = 0U; b < 4U; ++b) {
        const uint16_t dk_h = test_f32_to_f16(is_k_hot ? 0.12f : 0.002f);
        const uint16_t dv_h = test_f32_to_f16(vq_val != 8U ? 0.5f : 0.02f);
        memcpy(kr + b * 34U, &dk_h, 2U);
        memcpy(vr + b * 18U, &dv_h, 2U);
        for (uint32_t i = 0U; i < 32U; ++i) {
          kr[b * 34U + 2U + i] = (uint8_t)(is_k_hot ? 100 : 0);
        }
        for (uint32_t i = 0U; i < 16U; ++i) {
          vr[b * 18U + 2U + i] = (uint8_t)(vq_val | (vq_val << 4U));
        }
      }
    }
  }

  uint16_t* mf = (uint16_t*)m_h;
  for (uint32_t tq = 0U; tq < n_q; ++tq) {
    for (uint32_t t = 0U; t < n_kv; ++t) mf[(size_t)tq * mask_st + t] = 0xFC00U;
    const uint32_t p_lo = tq * 31U;
    /* Make page p_lo+29 a partial page (48 active, 16 -inf) and [p_lo..p_lo+28] full all-zero pages */
    for (uint32_t t = p_lo * 64U; t < (p_lo + 29U) * 64U + 48U; ++t) {
      mf[(size_t)tq * mask_st + t] = 0x0000U;
    }
  }
  /* Finite non-zero mask bias (+10.0f = 0x4900) on s0_t1 in page 14 for tq=0! */
  mf[(size_t)0U * mask_st + s0_t1] = test_f32_to_f16(10.0f);

  mf_compute_attention_request req;
  memset(&req, 0, sizeof(req));
  req.out = o_va;
  req.q = q_va;
  req.k = k_va;
  req.v = v_va;
  req.mask = m_va;
  req.dv = dv;
  req.n_kv = n_kv;
  req.n_head = n_head;
  req.n_head_kv = n_head_kv;
  req.n_q = n_q;
  req.scale = scale;
  req.q_st_t = n_head * dv;
  req.q_st_h = dv;
  req.kv_st_k = n_head_kv;
  req.kv_st_g = 1U;
  req.mask_st_t = mask_st;
  req.out_st_h = dv;
  req.out_st_t = n_head * dv;
  req.mask_pass = mask_pass_f32;

  /* Step 1: Eager dispatch (populates fp_va + tests PAGE_ALL_ZERO_MASK non-zero finite bias safety). */
  mf_vk_queue_begin_graph();
  mf_vk_queue_set_graph_async(true);
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req, sizeof(req), NULL, 0U) ==
         MF_BACKEND_SUCCESS);
  assert(mf_vk_queue_flush());
  mf_vk_queue_set_graph_async(false);

  const float* of = (const float*)o_h;
  double err_bias = 0.0, err_s1_init = 0.0;
  for (uint32_t h = 0U; h < n_head; ++h) {
    for (uint32_t d = 0U; d < dv; ++d) {
      const double e0 = fabs((double)of[((size_t)0U * n_head + h) * dv + d] - 3.0);
      const double e1 = fabs((double)of[((size_t)1U * n_head + h) * dv + d] - 2.0);
      if (e0 > err_bias) err_bias = e0;
      if (e1 > err_s1_init) err_s1_init = e1;
    }
  }
  assert(err_bias < 5e-2);
  assert(err_s1_init < 5e-2);

  /* Step 2: Capture & Replay UniGraph containing SH_ROPE_FWHT128_KV (overwriting s1_old->0 and
   * planting s1_gpu->hot on GPU!) followed by sparse attention with FAST_FP active! */
  float* rsrc = (float*)rsrc_h;
  memset(rsrc, 0, rsrc_bytes);
  /* Token 0 -> s1_old (all zeros -> erases old needle!);
   * Token 1 -> s1_gpu (x[0] = +160.0 at pos=0 -> RoPE(0) leaves x[0]=+160 -> FWHT128 produces
   * uniform +160/sqrt(128) = +14.14 across all 128 dims!). */
  for (uint32_t g = 0U; g < n_head_kv; ++g) {
    rsrc[((size_t)1U * n_head_kv + g) * dv + 0U] = 160.0f;
  }
  int32_t* rpos = (int32_t*)rpos_h;
  rpos[0] = 0;
  rpos[1] = 0;
  int32_t* ridx = (int32_t*)ridx_h;
  ridx[0] = (int32_t)s1_old;
  ridx[1] = (int32_t)s1_gpu;

  mf_compute_rope_gemm_f32_request rreq;
  memset(&rreq, 0, sizeof(rreq));
  rreq.rope.src = rsrc_va;
  rreq.rope.positions = rpos;
  rreq.rope.positions_va = rpos_va;
  rreq.rope.rows = 2U * n_head_kv;
  rreq.rope.n_dims = dv;
  rreq.rope.n_tokens = 2U;
  rreq.rope.head_dim = dv;
  rreq.rope.n_head = n_head_kv;
  rreq.rope.freq_base = 1000000.0f;
  rreq.rope.freq_scale = 1.0f;
  rreq.rope.attn_factor = 1.0f;
  rreq.dst = k_va;
  rreq.b = h128_va;
  rreq.kv_indices = ridx_va;
  rreq.kv_dst_stride = (uint64_t)n_head_kv * k_rb;
  rreq.n = dv;
  rreq.kv_columns = n_head_kv * dv;
  rreq.kv_dst_rows = n_kv;
  rreq.flags = 2U | 16U; /* dst_q8 | idx_i32 */

  double err_gpu_dirty = 0.0;
  if (mf_vk_graph_capture_supported()) {
    const uint32_t cap_nkv[1] = {n_kv};
    const uint32_t cap_mst[1] = {mask_st};
    mf_vk_queue_begin_graph();
    assert(mf_vk_step_params_update(cap_nkv, cap_mst, 1U));
    assert(mf_vk_graph_begin_capture(2U));
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &rreq, sizeof(rreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req, sizeof(req), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    const uint64_t graph = mf_vk_graph_end_capture(true);
    assert(graph != 0U);

    memset(o_h, 0, o_bytes);
    assert(mf_vk_step_params_update(cap_nkv, cap_mst, 1U));
    assert(mf_vk_graph_replay(graph, true));
    assert(mf_vk_queue_flush());
    mf_vk_graph_destroy(graph);
  } else {
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &rreq, sizeof(rreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req, sizeof(req), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());
  }
  for (uint32_t h = 0U; h < n_head; ++h) {
    for (uint32_t d = 0U; d < dv; ++d) {
      const double e = fabs((double)of[((size_t)1U * n_head + h) * dv + d] - 3.5);
      if (e > err_gpu_dirty) err_gpu_dirty = e;
    }
  }
  assert(err_gpu_dirty < 5e-2);

  /* Step 3: Host-side K overwrite + mf_vk_direct_invalidate_sparse_host_range() moves needle to s1_cpu (v=1.0). */
  for (uint32_t g = 0U; g < n_head_kv; ++g) {
    uint8_t* kold = kb + ((size_t)s1_gpu * n_head_kv + g) * k_rb;
    uint8_t* knew = kb + ((size_t)s1_cpu * n_head_kv + g) * k_rb;
    memset(kold, 0, k_rb);
    for (uint32_t b = 0U; b < 4U; ++b) {
      const uint16_t dk_h = test_f32_to_f16(0.15f);
      memcpy(knew + b * 34U, &dk_h, 2U);
      for (uint32_t i = 0U; i < 32U; ++i) knew[b * 34U + 2U + i] = 100U;
    }
  }
  mf_vk_direct_invalidate_sparse_host_range(kb + (size_t)s1_gpu * n_head_kv * k_rb,
                                            (size_t)n_head_kv * k_rb);
  mf_vk_direct_invalidate_sparse_host_range(kb + (size_t)s1_cpu * n_head_kv * k_rb,
                                            (size_t)n_head_kv * k_rb);

  mf_vk_queue_begin_graph();
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &req, sizeof(req), NULL, 0U) ==
         MF_BACKEND_SUCCESS);
  assert(mf_vk_queue_flush());

  double err_cpu_inval = 0.0;
  for (uint32_t h = 0U; h < n_head; ++h) {
    for (uint32_t d = 0U; d < dv; ++d) {
      const double e = fabs((double)of[((size_t)1U * n_head + h) * dv + d] - 1.0);
      if (e > err_cpu_inval) err_cpu_inval = e;
    }
  }
  assert(err_cpu_inval < 5e-2);

  printf("Unified-KV PAGE_AZ (finite-bias=%.3e) + FAST_FP Dirty-Tracking (init=%.3e gpu_rope_dirty=%.3e cpu_inval=%.3e) (PASS)\n",
         err_bias, err_s1_init, err_gpu_dirty, err_cpu_inval);
  fflush(stdout);

  (void)mf_vk_direct_free(ridx_h, ridx_bytes);
  (void)mf_vk_direct_free(rpos_h, rpos_bytes);
  (void)mf_vk_direct_free(rsrc_h, rsrc_bytes);
  (void)mf_vk_direct_free(h128_h, h128_bytes);
  (void)mf_vk_direct_free(o_h, o_bytes);
  (void)mf_vk_direct_free(m_h, m_bytes);
  (void)mf_vk_direct_free(v_h, v_bytes);
  (void)mf_vk_direct_free(k_h, k_bytes);
  (void)mf_vk_direct_free(q_h, q_bytes);
}

static void run_gpu_multistream_sparse_batch_parity_test(void) {
  run_gpu_multistream_sparse_batch_parity_case(2U, 1U);  /* Single-dispatch 2-stream Split-KV + Combine */
  run_gpu_multistream_sparse_batch_parity_case(4U, 1U);  /* Single-dispatch 4-stream Direct-Out SparseWMMA F32/F16 */
  run_gpu_multistream_sparse_batch_parity_case(8U, 1U);  /* Single-dispatch 8-stream Direct-Out SparseWMMA */
  run_gpu_multistream_sparse_batch_parity_case(16U, 1U); /* Single-dispatch 16-stream Direct-Out SparseWMMA (SpecConst2/3) */
  run_gpu_multistream_sparse_batch_parity_case(8U, 2U);  /* Single-dispatch 8-stream Direct-Out F32/F16 */
  run_gpu_multistream_sparse_batch_parity_case(8U, 20U); /* Single-dispatch 8-stream Sparse CoopMat (pack_heads=2) */
  run_gpu_unified_kv_disjoint_parity_test();
  run_gpu_unified_kv_segmented_suffix_parity_test();
  run_gpu_unified_kv_cached_pids_unigraph_test();
  run_gpu_unified_kv_page_az_and_fast_fp_test();
}

static float small_gemm_f16_to_f32(uint16_t h) {
  _Float16 f;
  memcpy(&f, &h, sizeof(f));
  return (float)f;
}

static void run_gpu_small_f32_tiled64_parity_test(void) {
  const uint32_t shapes[5][3] = {
      {520U, 128U, 128U}, {130U, 128U, 128U}, {70U, 64U, 64U}, {32U, 128U, 128U}, {12U, 64U, 64U}};
  mf_compute_context ctx = mf_vk_direct_context();
  for (uint32_t s = 0U; s < 5U; ++s) {
    const uint32_t m = shapes[s][0], n = shapes[s][1], k = shapes[s][2];
    const size_t a_bytes = (size_t)m * k * sizeof(float);
    const size_t b_bytes = (size_t)n * k * sizeof(float);
    const size_t c_bytes = (size_t)m * n * sizeof(float);
    const size_t c16_bytes = (size_t)m * n * sizeof(uint16_t);
    void *a_host = NULL, *b_host = NULL, *c_host = NULL, *c16_host = NULL;
    uint64_t a_va = 0, b_va = 0, c_va = 0, c16_va = 0;
    assert(mf_vk_direct_alloc_host_cached(a_bytes, &a_host, &a_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(b_bytes, &b_host, &b_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(c_bytes, &c_host, &c_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(c16_bytes, &c16_host, &c16_va) == 0);
    float* a = (float*)a_host;
    float* b = (float*)b_host;
    for (uint32_t i = 0U; i < m * k; ++i) a[i] = sinf(0.037f * (float)(i + 1U)) * 0.5f;
    for (uint32_t i = 0U; i < n * k; ++i) b[i] = cosf(0.053f * (float)(i + 3U)) * 0.5f;

    mf_compute_dense_f32_matmul_request req;
    memset(&req, 0, sizeof(req));
    req.c = c_va;
    req.a = a_va;
    req.b = b_va;
    req.m = m;
    req.n = n;
    req.k = k;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &req, sizeof(req), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    req.c = c16_va;
    req.pad = 2U; /* out_f16 */
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &req, sizeof(req), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    const float* c = (const float*)c_host;
    const uint16_t* c16 = (const uint16_t*)c16_host;
    double worst = 0.0, worst16 = 0.0;
    for (uint32_t r = 0U; r < m; ++r) {
      for (uint32_t col = 0U; col < n; ++col) {
        double acc = 0.0;
        for (uint32_t kk = 0U; kk < k; ++kk) {
          acc += (double)a[(size_t)r * k + kk] * (double)b[(size_t)col * k + kk];
        }
        const double err = fabs((double)c[(size_t)r * n + col] - acc);
        const double ref16 = (double)(float)(_Float16)c[(size_t)r * n + col];
        const double err16 = fabs((double)small_gemm_f16_to_f32(c16[(size_t)r * n + col]) - ref16);
        if (err > worst) worst = err;
        if (err16 > worst16) worst16 = err16;
      }
    }
    printf("Small F32 GEMM Parity (m=%u n=%u k=%u): f32_err=%.3e f16_vs_f32cast=%.3e (PASS)\n",
           m, n, k, worst, worst16);
    assert(worst < 1e-5);
    assert(worst16 == 0.0);
    if (m >= 64U && ((n == 64U && k == 64U) || (n == 128U && k == 128U))) {
      req.c = c16_va;
      req.pad = 2U | 8U; /* out_f16 + allow_wmma_f16 */
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &req, sizeof(req), NULL, 0U) ==
             MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());
      double worst_w = 0.0, max_ref = 0.0;
      for (uint32_t i = 0U; i < m * n; ++i) {
        const double rv = fabs((double)c[i]);
        const double ew = fabs((double)small_gemm_f16_to_f32(c16[i]) - (double)c[i]);
        if (rv > max_ref) max_ref = rv;
        if (ew > worst_w) worst_w = ew;
      }
      const double rel_w = worst_w / (max_ref > 1e-6 ? max_ref : 1.0);
      printf("Small F16 WMMA Parity (m=%u n=%u k=%u): worst_err=%.3e rel=%.3e (PASS)\n",
             m, n, k, worst_w, rel_w);
      assert(rel_w < 2e-3);
    }
    (void)mf_vk_direct_free(c16_host, c16_bytes);
    (void)mf_vk_direct_free(c_host, c_bytes);
    (void)mf_vk_direct_free(b_host, b_bytes);
    (void)mf_vk_direct_free(a_host, a_bytes);
  }
}

static void verify_kv_wmma_buffer(uint32_t fi, const void* ref_host, const void* wmma_host,
                                  const int64_t* idxs, uint32_t n_toks, uint32_t dst_rows,
                                  uint64_t row_stride, uint32_t cols, uint8_t sentinel,
                                  const char* label) {
  const uint8_t* rb = (const uint8_t*)ref_host;
  const uint8_t* wb = (const uint8_t*)wmma_host;
  uint8_t touched[128];
  assert(dst_rows <= 128U);
  memset(touched, 0, sizeof(touched));
  for (uint32_t t = 0U; t < n_toks; ++t) {
    assert(idxs[t] >= 0 && (uint64_t)idxs[t] < (uint64_t)dst_rows);
    touched[idxs[t]] = 1U;
  }
  double worst = 0.0, max_ref = 0.0, sum_err = 0.0;
  size_t count = 0U;
  for (uint32_t row = 0U; row < dst_rows; ++row) {
    const uint8_t* rr = rb + (size_t)row * (size_t)row_stride;
    const uint8_t* wr = wb + (size_t)row * (size_t)row_stride;
    if (!touched[row]) {
      for (uint64_t b = 0ULL; b < row_stride; ++b) {
        assert(rr[b] == sentinel && wr[b] == sentinel);
      }
      continue;
    }
    if (fi == 0U) {
      const uint16_t* r16 = (const uint16_t*)rr;
      const uint16_t* w16 = (const uint16_t*)wr;
      for (uint32_t c = 0U; c < cols; ++c) {
        const double rv = (double)small_gemm_f16_to_f32(r16[c]);
        const double wv = (double)small_gemm_f16_to_f32(w16[c]);
        const double e = fabs(wv - rv);
        if (fabs(rv) > max_ref) max_ref = fabs(rv);
        if (e > worst) worst = e;
        sum_err += e;
        ++count;
      }
    } else if (fi == 1U) {
      const uint32_t nb = cols / 32U;
      for (uint32_t bi = 0U; bi < nb; ++bi) {
        const uint8_t* rblk = rr + (size_t)bi * 34U;
        const uint8_t* wblk = wr + (size_t)bi * 34U;
        uint16_t rd_bits = 0U, wd_bits = 0U;
        memcpy(&rd_bits, rblk, 2U);
        memcpy(&wd_bits, wblk, 2U);
        const double rd = (double)small_gemm_f16_to_f32(rd_bits);
        const double wd = (double)small_gemm_f16_to_f32(wd_bits);
        for (uint32_t j = 0U; j < 32U; ++j) {
          const double rv = rd * (double)(int8_t)rblk[2U + j];
          const double wv = wd * (double)(int8_t)wblk[2U + j];
          const double e = fabs(wv - rv);
          if (fabs(rv) > max_ref) max_ref = fabs(rv);
          if (e > worst) worst = e;
          sum_err += e;
          ++count;
        }
      }
    } else {
      const uint32_t nb = cols / 32U;
      for (uint32_t bi = 0U; bi < nb; ++bi) {
        const uint8_t* rblk = rr + (size_t)bi * 18U;
        const uint8_t* wblk = wr + (size_t)bi * 18U;
        uint16_t rd_bits = 0U, wd_bits = 0U;
        memcpy(&rd_bits, rblk, 2U);
        memcpy(&wd_bits, wblk, 2U);
        const double rd = (double)small_gemm_f16_to_f32(rd_bits);
        const double wd = (double)small_gemm_f16_to_f32(wd_bits);
        for (uint32_t j = 0U; j < 16U; ++j) {
          const int r0 = (int)(rblk[2U + j] & 0x0FU) - 8;
          const int r1 = (int)(rblk[2U + j] >> 4U) - 8;
          const int w0 = (int)(wblk[2U + j] & 0x0FU) - 8;
          const int w1 = (int)(wblk[2U + j] >> 4U) - 8;
          const double rv0 = rd * (double)r0, wv0 = wd * (double)w0;
          const double rv1 = rd * (double)r1, wv1 = wd * (double)w1;
          const double e0 = fabs(wv0 - rv0), e1 = fabs(wv1 - rv1);
          if (fabs(rv0) > max_ref) max_ref = fabs(rv0);
          if (fabs(rv1) > max_ref) max_ref = fabs(rv1);
          if (e0 > worst) worst = e0;
          if (e1 > worst) worst = e1;
          sum_err += e0 + e1;
          count += 2U;
        }
      }
    }
  }
  const double denom = max_ref > 1e-6 ? max_ref : 1.0;
  const double rel_worst = worst / denom;
  const double rel_mean = (count > 0U) ? (sum_err / (double)count) / denom : 0.0;
  printf("%s: worst_rel=%.3e mean_rel=%.3e (PASS)\n", label, rel_worst, rel_mean);
  fflush(stdout);
  if (fi == 0U) {
    assert(rel_worst < 2e-3);
  } else if (fi == 1U) {
    assert(rel_worst < 1.5e-2 && rel_mean < 2e-3);
  } else {
    assert(rel_worst < 1.6e-1 && rel_mean < 5e-3);
  }
}

static void run_gpu_small_f32_matmul_kv_parity_case(uint32_t n_toks, uint32_t n, uint32_t k,
                                                    uint32_t sub_per_tok, bool test_wmma) {
  const uint32_t m = n_toks * sub_per_tok;
  const uint32_t cols = n * sub_per_tok;
  const uint32_t dst_rows = (n_toks + 16U < 120U) ? (n_toks + 16U) : 120U;
  const size_t a_bytes = (size_t)m * k * sizeof(float);
  const size_t b_bytes = (size_t)n * k * sizeof(float);
  const size_t c_bytes = (size_t)m * n * sizeof(float);
  const size_t idx_bytes = (size_t)n_toks * sizeof(int64_t);

  void *a_host = NULL, *b_host = NULL, *c_host = NULL, *idx_host = NULL;
  uint64_t a_va = 0, b_va = 0, c_va = 0, idx_va = 0;
  assert(mf_vk_direct_alloc_host_cached(a_bytes, &a_host, &a_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(b_bytes, &b_host, &b_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(c_bytes, &c_host, &c_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(idx_bytes, &idx_host, &idx_va) == 0);
  float* a = (float*)a_host;
  float* b = (float*)b_host;
  int64_t* idxs = (int64_t*)idx_host;
  for (uint32_t i = 0U; i < m * k; ++i) a[i] = sinf(0.041f * (float)(i + 1U)) * 0.7f;
  for (uint32_t i = 0U; i < n * k; ++i) b[i] = cosf(0.059f * (float)(i + 5U)) * 0.5f;
  for (uint32_t t = 0U; t < n_toks; ++t) idxs[t] = (int64_t)((t * 7U + 3U) % dst_rows);

  mf_compute_context ctx = mf_vk_direct_context();
  mf_compute_dense_f32_matmul_request mm_req;
  memset(&mm_req, 0, sizeof(mm_req));
  mm_req.c = c_va;
  mm_req.a = a_va;
  mm_req.b = b_va;
  mm_req.m = m;
  mm_req.n = n;
  mm_req.k = k;
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &mm_req, sizeof(mm_req), NULL, 0U) ==
         MF_BACKEND_SUCCESS);
  assert(mf_vk_queue_flush());

  const uint32_t fmt_flags[3] = {0U, 2U, 4U}; /* F16, Q8_0, Q4_0 */
  const uint64_t row_strides[3] = {(uint64_t)cols * 2ULL, (uint64_t)(cols / 32U) * 34ULL,
                                   (uint64_t)(cols / 32U) * 18ULL};
  const char* fmt_names[3] = {"F16", "Q8_0", "Q4_0"};

  for (uint32_t fi = 0U; fi < 3U; ++fi) {
    const size_t kv_bytes = (size_t)dst_rows * (size_t)row_strides[fi];
    void *ref_host = NULL, *fus_host = NULL;
    uint64_t ref_va = 0, fus_va = 0;
    assert(mf_vk_direct_alloc_host_cached(kv_bytes, &ref_host, &ref_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(kv_bytes, &fus_host, &fus_va) == 0);
    memset(ref_host, 0xA5, kv_bytes);
    memset(fus_host, 0xA5, kv_bytes);

    mf_compute_kv_rows_request ref_req;
    memset(&ref_req, 0, sizeof(ref_req));
    ref_req.dst = ref_va;
    ref_req.src = c_va;
    ref_req.indices = idx_va;
    ref_req.dst_stride = row_strides[fi];
    ref_req.src_stride = (uint64_t)cols * sizeof(float);
    ref_req.columns = cols;
    ref_req.rows = n_toks;
    ref_req.dst_rows = dst_rows;
    ref_req.pad = fmt_flags[fi];
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_DIRECT_KV, &ref_req, sizeof(ref_req), NULL, 0U) ==
           MF_BACKEND_SUCCESS);

    mf_compute_dense_f32_matmul_kv_request fus_req;
    memset(&fus_req, 0, sizeof(fus_req));
    fus_req.dst_kv = fus_va;
    fus_req.a = a_va;
    fus_req.b = b_va;
    fus_req.indices = idx_va;
    fus_req.dst_stride = row_strides[fi];
    fus_req.m = m;
    fus_req.n = n;
    fus_req.k = k;
    fus_req.columns = cols;
    fus_req.dst_rows = dst_rows;
    fus_req.flags = fmt_flags[fi];
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &fus_req, sizeof(fus_req), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    size_t diff_bytes = 0U;
    const uint8_t* rb = (const uint8_t*)ref_host;
    const uint8_t* fb = (const uint8_t*)fus_host;
    for (size_t bi = 0U; bi < kv_bytes; ++bi) {
      if (rb[bi] != fb[bi]) ++diff_bytes;
    }
    printf("Fused Small F32 Matmul + KV Scatter (%s, m=%u n=%u k=%u cols=%u): diff_bytes=%zu (PASS)\n",
           fmt_names[fi], m, n, k, cols, diff_bytes);
    fflush(stdout);
    assert(diff_bytes == 0U);
    if (test_wmma) {
      memset(fus_host, 0xA5, kv_bytes);
      fus_req.flags = fmt_flags[fi] | 32U;
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &fus_req, sizeof(fus_req), NULL, 0U) ==
             MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());
      char lbl[128];
      snprintf(lbl, sizeof(lbl), "WMMA Small F16 Matmul + KV Scatter (%s, m=%u n=%u k=%u)",
               fmt_names[fi], m, n, k);
      verify_kv_wmma_buffer(fi, ref_host, fus_host, idxs, n_toks, dst_rows, row_strides[fi], cols,
                            0xA5U, lbl);
    }
    (void)mf_vk_direct_free(fus_host, kv_bytes);
    (void)mf_vk_direct_free(ref_host, kv_bytes);
  }

  (void)mf_vk_direct_free(idx_host, idx_bytes);
  (void)mf_vk_direct_free(c_host, c_bytes);
  (void)mf_vk_direct_free(b_host, b_bytes);
  (void)mf_vk_direct_free(a_host, a_bytes);
}

static void run_gpu_small_f32_matmul_kv_parity_test(void) {
  run_gpu_small_f32_matmul_kv_parity_case(17U, 128U, 128U, 4U, false); /* K scalar */
  run_gpu_small_f32_matmul_kv_parity_case(17U, 64U, 64U, 8U, false);   /* V scalar */
  run_gpu_small_f32_matmul_kv_parity_case(41U, 64U, 64U, 8U, true);    /* V WMMA m=328 */
  run_gpu_small_f32_matmul_kv_parity_case(65U, 128U, 128U, 4U, true);  /* K WMMA m=260 */
}

static void run_gpu_rope_small_f32_matmul_parity_test(void) {
  /* Verify fused NeoX RoPE + Small F32 Hadamard Matmul (+ Optional Direct KV Scatter)
   * matches unfused RoPE + Small F32 Matmul (+ ggml_kv_set_rows) bit-for-bit across:
   *  - Dense F32 Q path (n_head=28, n_toks=16 -> M=448 -> SPEC_CPL=4 BN=128)
   *  - Dense F32 Q small path (n_head=28, n_toks=3 -> M=84 -> SPEC_CPL=1 BN=32, YaRN)
   *  - KV Scatter K path (n_head=4, n_toks=17 -> M=68 -> F16, Q8_0, Q4_0). */
  mf_compute_context ctx = mf_vk_direct_context();
  const uint32_t d = 128U;

  /* Case 1, 2 & 3: Dense F32 Q path (BM=32 m=560 edge, BM=16 m=448, BN=32+YaRN m=84) */
  const uint32_t q_toks[3] = {20U, 16U, 3U};
  const float q_ext[3] = {0.0f, 0.0f, 1.0f};
  for (uint32_t ci = 0U; ci < 3U; ++ci) {
    const uint32_t n_toks = q_toks[ci];
    const uint32_t n_head = 28U;
    const uint32_t m = n_toks * n_head;
    const size_t x_bytes = (size_t)m * d * sizeof(float);
    const size_t b_bytes = (size_t)d * d * sizeof(float);
    const size_t p_bytes = (size_t)n_toks * sizeof(int32_t);
    void *x_host = NULL, *r_host = NULL, *b_host = NULL, *ref_host = NULL, *fus_host = NULL, *p_host = NULL;
    uint64_t x_va = 0, r_va = 0, b_va = 0, ref_va = 0, fus_va = 0, p_va = 0;
    assert(mf_vk_direct_alloc_host_cached(x_bytes, &x_host, &x_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(x_bytes, &r_host, &r_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(b_bytes, &b_host, &b_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(x_bytes, &ref_host, &ref_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(x_bytes, &fus_host, &fus_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(p_bytes, &p_host, &p_va) == 0);
    float* x = (float*)x_host;
    float* b = (float*)b_host;
    int32_t* pos = (int32_t*)p_host;
    for (uint32_t i = 0U; i < m * d; ++i) x[i] = sinf(0.031f * (float)(i + 1U)) * 0.6f;
    for (uint32_t i = 0U; i < d * d; ++i) b[i] = cosf(0.047f * (float)(i + 7U)) * 0.4f;
    for (uint32_t t = 0U; t < n_toks; ++t) pos[t] = (int32_t)(t * 37U + 5U);

    mf_compute_rope_yarn_request rreq;
    memset(&rreq, 0, sizeof(rreq));
    rreq.base.dst = r_va;
    rreq.base.src = x_va;
    rreq.base.rows = m;
    rreq.base.n_head = n_head;
    rreq.base.head_dim = d;
    rreq.base.n_dims = d;
    rreq.base.n_tokens = n_toks;
    rreq.base.positions = pos;
    rreq.base.freq_base = 1000000.0f;
    rreq.base.freq_scale = (q_ext[ci] != 0.0f) ? 0.25f : 1.0f;
    rreq.base.attn_factor = (q_ext[ci] != 0.0f) ? 1.1386f : 1.0f;
    rreq.base.positions_va = p_va;
    rreq.ext_factor = q_ext[ci];
    rreq.corr_low = 2.5f;
    rreq.corr_high = 24.0f;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &rreq, sizeof(rreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    mf_compute_dense_f32_matmul_request mreq;
    memset(&mreq, 0, sizeof(mreq));
    mreq.c = ref_va;
    mreq.a = r_va;
    mreq.b = b_va;
    mreq.m = m;
    mreq.n = d;
    mreq.k = d;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &mreq, sizeof(mreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);

    mf_compute_rope_gemm_f32_request freq;
    memset(&freq, 0, sizeof(freq));
    freq.rope = rreq.base;
    freq.b = b_va;
    freq.dst = fus_va;
    freq.n = d;
    freq.flags = 8U; /* DENSE_F32 */
    freq.ext_factor = rreq.ext_factor;
    freq.corr_low = rreq.corr_low;
    freq.corr_high = rreq.corr_high;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &freq, sizeof(freq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    /* Also verify exact in-place execution (dst == src, grid.x == 1 BN=128) for Q_rope+Q_had. */
    void* inp_host = NULL;
    uint64_t inp_va = 0;
    assert(mf_vk_direct_alloc_host_cached(x_bytes, &inp_host, &inp_va) == 0);
    memcpy(inp_host, x_host, x_bytes);
    mf_compute_rope_gemm_f32_request ireq = freq;
    ireq.rope.src = inp_va;
    ireq.dst = inp_va;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &ireq, sizeof(ireq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    const float* rf = (const float*)ref_host;
    const float* ff = (const float*)fus_host;
    const float* ip = (const float*)inp_host;
    double worst = 0.0, worst_ip = 0.0;
    for (uint32_t i = 0U; i < m * d; ++i) {
      const double err = fabs((double)rf[i] - (double)ff[i]);
      const double eip = fabs((double)rf[i] - (double)ip[i]);
      if (err > worst) worst = err;
      if (eip > worst_ip) worst_ip = eip;
    }
    printf("Fused RoPE+Hadamard Q Dense F32 (m=%u bn=%u yarn=%.0f): worst_err=%.3e inplace_err=%.3e (PASS)\n",
           m, (m >= 384U) ? 128U : 32U, q_ext[ci], worst, worst_ip);
    fflush(stdout);
    assert(worst < 1e-5);
    assert(worst_ip < 1e-5);
    if (m >= 256U) {
      /* Verify Wave32 FP16->FP32 WMMA in-place path (flags = 8U | 32U) for Q_rope+Q_had. */
      memcpy(inp_host, x_host, x_bytes);
      mf_compute_rope_gemm_f32_request wreq = freq;
      wreq.rope.src = inp_va;
      wreq.dst = inp_va;
      wreq.flags = 8U | 32U;
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &wreq, sizeof(wreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());
      double worst_w = 0.0, max_ref = 0.0;
      for (uint32_t i = 0U; i < m * d; ++i) {
        const double av = fabs((double)rf[i]);
        const double ew = fabs(av - fabs((double)ip[i]));
        const double ed = fabs((double)rf[i] - (double)ip[i]);
        (void)ew;
        if (av > max_ref) max_ref = av;
        if (ed > worst_w) worst_w = ed;
      }
      const double rel_w = worst_w / (max_ref > 1e-6 ? max_ref : 1.0);
      printf("Fused RoPE+Hadamard Q WMMA FP16->FP32 (m=%u in-place): worst_err=%.3e rel=%.3e (PASS)\n",
             m, worst_w, rel_w);
      fflush(stdout);
      assert(rel_w < 2e-3);
    }
    (void)mf_vk_direct_free(inp_host, x_bytes);
    (void)mf_vk_direct_free(p_host, p_bytes);
    (void)mf_vk_direct_free(fus_host, x_bytes);
    (void)mf_vk_direct_free(ref_host, x_bytes);
    (void)mf_vk_direct_free(b_host, b_bytes);
    (void)mf_vk_direct_free(r_host, x_bytes);
    (void)mf_vk_direct_free(x_host, x_bytes);
  }

  /* Case 3: K_rope + K_had + K_set_rows (F16, Q8_0, Q4_0) */
  const uint32_t n_toks = 17U, n_head = 4U, m = n_toks * n_head, cols = n_head * d, dst_rows = 40U;
  const size_t x_bytes = (size_t)m * d * sizeof(float);
  const size_t b_bytes = (size_t)d * d * sizeof(float);
  const size_t p_bytes = (size_t)n_toks * sizeof(int32_t);
  const size_t idx_bytes = (size_t)n_toks * sizeof(int64_t);
  void *x_host = NULL, *r_host = NULL, *c_host = NULL, *b_host = NULL, *p_host = NULL, *idx_host = NULL;
  uint64_t x_va = 0, r_va = 0, c_va = 0, b_va = 0, p_va = 0, idx_va = 0;
  assert(mf_vk_direct_alloc_host_cached(x_bytes, &x_host, &x_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(x_bytes, &r_host, &r_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(x_bytes, &c_host, &c_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(b_bytes, &b_host, &b_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(p_bytes, &p_host, &p_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(idx_bytes, &idx_host, &idx_va) == 0);
  float* x = (float*)x_host;
  float* b = (float*)b_host;
  int32_t* pos = (int32_t*)p_host;
  int64_t* idxs = (int64_t*)idx_host;
  for (uint32_t i = 0U; i < m * d; ++i) x[i] = sinf(0.029f * (float)(i + 3U)) * 0.7f;
  for (uint32_t i = 0U; i < d * d; ++i) b[i] = cosf(0.061f * (float)(i + 2U)) * 0.5f;
  for (uint32_t t = 0U; t < n_toks; ++t) {
    pos[t] = (int32_t)(t * 19U + 11U);
    idxs[t] = (int64_t)((t * 7U + 5U) % dst_rows);
  }
  mf_compute_rope_request rreq;
  memset(&rreq, 0, sizeof(rreq));
  rreq.dst = r_va;
  rreq.src = x_va;
  rreq.rows = m;
  rreq.n_head = n_head;
  rreq.head_dim = d;
  rreq.n_dims = d;
  rreq.n_tokens = n_toks;
  rreq.positions = pos;
  rreq.freq_base = 1000000.0f;
  rreq.freq_scale = 1.0f;
  rreq.attn_factor = 1.0f;
  rreq.positions_va = p_va;
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &rreq, sizeof(rreq), NULL, 0U) ==
         MF_BACKEND_SUCCESS);
  mf_compute_dense_f32_matmul_request mreq;
  memset(&mreq, 0, sizeof(mreq));
  mreq.c = c_va;
  mreq.a = r_va;
  mreq.b = b_va;
  mreq.m = m;
  mreq.n = d;
  mreq.k = d;
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &mreq, sizeof(mreq), NULL, 0U) ==
         MF_BACKEND_SUCCESS);
  assert(mf_vk_queue_flush());

  const uint32_t fmt_flags[3] = {0U, 2U, 4U};
  const uint64_t row_strides[3] = {(uint64_t)cols * 2ULL, (uint64_t)(cols / 32U) * 34ULL,
                                   (uint64_t)(cols / 32U) * 18ULL};
  const char* fmt_names[3] = {"F16", "Q8_0", "Q4_0"};
  for (uint32_t fi = 0U; fi < 3U; ++fi) {
    const size_t kv_bytes = (size_t)dst_rows * (size_t)row_strides[fi];
    void *ref_host = NULL, *fus_host = NULL;
    uint64_t ref_va = 0, fus_va = 0;
    assert(mf_vk_direct_alloc_host_cached(kv_bytes, &ref_host, &ref_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(kv_bytes, &fus_host, &fus_va) == 0);
    memset(ref_host, 0x5A, kv_bytes);
    memset(fus_host, 0x5A, kv_bytes);
    mf_compute_kv_rows_request kreq;
    memset(&kreq, 0, sizeof(kreq));
    kreq.dst = ref_va;
    kreq.src = c_va;
    kreq.indices = idx_va;
    kreq.dst_stride = row_strides[fi];
    kreq.src_stride = (uint64_t)cols * sizeof(float);
    kreq.columns = cols;
    kreq.rows = n_toks;
    kreq.dst_rows = dst_rows;
    kreq.pad = fmt_flags[fi];
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_DIRECT_KV, &kreq, sizeof(kreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);

    mf_compute_rope_gemm_f32_request freq;
    memset(&freq, 0, sizeof(freq));
    freq.rope = rreq;
    freq.b = b_va;
    freq.dst = fus_va;
    freq.kv_indices = idx_va;
    freq.kv_dst_stride = row_strides[fi];
    freq.n = d;
    freq.kv_columns = cols;
    freq.kv_dst_rows = dst_rows;
    freq.flags = fmt_flags[fi];
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &freq, sizeof(freq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    size_t diff_bytes = 0U;
    const uint8_t* rb = (const uint8_t*)ref_host;
    const uint8_t* fb = (const uint8_t*)fus_host;
    for (size_t bi = 0U; bi < kv_bytes; ++bi) {
      if (rb[bi] != fb[bi]) ++diff_bytes;
    }
    printf("Fused RoPE+Hadamard+KV Scatter K (%s, m=%u cols=%u): diff_bytes=%zu (PASS)\n",
           fmt_names[fi], m, cols, diff_bytes);
    fflush(stdout);
    assert(diff_bytes == 0U);
    (void)mf_vk_direct_free(fus_host, kv_bytes);
    (void)mf_vk_direct_free(ref_host, kv_bytes);
  }
  (void)mf_vk_direct_free(idx_host, idx_bytes);
  (void)mf_vk_direct_free(p_host, p_bytes);
  (void)mf_vk_direct_free(b_host, b_bytes);
  (void)mf_vk_direct_free(c_host, x_bytes);
  (void)mf_vk_direct_free(r_host, x_bytes);
  (void)mf_vk_direct_free(x_host, x_bytes);

  /* Case 4: WMMA RoPE+Hadamard+KV Scatter K path (n_toks=67 -> M=268 >= 256, non-multiple of 32) */
  {
    const uint32_t wn_toks = 67U;
    const uint32_t wn_head = 4U;
    const uint32_t wm = wn_toks * wn_head;
    const uint32_t wcols = wn_head * d;
    const uint32_t wdst_rows = 80U;
    const size_t wx_bytes = (size_t)wm * d * sizeof(float);
    const size_t wb_bytes = (size_t)d * d * sizeof(float);
    const size_t wp_bytes = (size_t)wn_toks * sizeof(int32_t);
    const size_t wi_bytes = (size_t)wn_toks * sizeof(int64_t);
    void *wxh = NULL, *wrh = NULL, *wch = NULL, *wbh = NULL, *wph = NULL, *wih = NULL;
    uint64_t wxv = 0, wrv = 0, wcv = 0, wbv = 0, wpv = 0, wiv = 0;
    assert(mf_vk_direct_alloc_host_cached(wx_bytes, &wxh, &wxv) == 0);
    assert(mf_vk_direct_alloc_host_cached(wx_bytes, &wrh, &wrv) == 0);
    assert(mf_vk_direct_alloc_host_cached(wx_bytes, &wch, &wcv) == 0);
    assert(mf_vk_direct_alloc_host_cached(wb_bytes, &wbh, &wbv) == 0);
    assert(mf_vk_direct_alloc_host_cached(wp_bytes, &wph, &wpv) == 0);
    assert(mf_vk_direct_alloc_host_cached(wi_bytes, &wih, &wiv) == 0);
    float* wx = (float*)wxh;
    float* wb = (float*)wbh;
    int32_t* wpos = (int32_t*)wph;
    int64_t* widx = (int64_t*)wih;
    for (uint32_t i = 0U; i < wm * d; ++i) wx[i] = sinf(0.023f * (float)(i + 5U)) * 0.7f;
    for (uint32_t i = 0U; i < d * d; ++i) wb[i] = cosf(0.053f * (float)(i + 3U)) * 0.5f;
    for (uint32_t t = 0U; t < wn_toks; ++t) {
      wpos[t] = (int32_t)(t * 17U + 9U);
      widx[t] = (int64_t)((t * 11U + 3U) % wdst_rows);
    }
    mf_compute_rope_request wrreq;
    memset(&wrreq, 0, sizeof(wrreq));
    wrreq.dst = wrv;
    wrreq.src = wxv;
    wrreq.rows = wm;
    wrreq.n_head = wn_head;
    wrreq.head_dim = d;
    wrreq.n_dims = d;
    wrreq.n_tokens = wn_toks;
    wrreq.positions = wpos;
    wrreq.freq_base = 1000000.0f;
    wrreq.freq_scale = 1.0f;
    wrreq.attn_factor = 1.0f;
    wrreq.positions_va = wpv;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &wrreq, sizeof(wrreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    mf_compute_dense_f32_matmul_request wmreq;
    memset(&wmreq, 0, sizeof(wmreq));
    wmreq.c = wcv;
    wmreq.a = wrv;
    wmreq.b = wbv;
    wmreq.m = wm;
    wmreq.n = d;
    wmreq.k = d;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &wmreq, sizeof(wmreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    for (uint32_t fi = 0U; fi < 3U; ++fi) {
      const size_t kv_bytes = (size_t)wdst_rows * (size_t)row_strides[fi];
      void *ref_h = NULL, *fus_h = NULL;
      uint64_t ref_v = 0, fus_v = 0;
      assert(mf_vk_direct_alloc_host_cached(kv_bytes, &ref_h, &ref_v) == 0);
      assert(mf_vk_direct_alloc_host_cached(kv_bytes, &fus_h, &fus_v) == 0);
      memset(ref_h, 0x5A, kv_bytes);
      memset(fus_h, 0x5A, kv_bytes);
      mf_compute_kv_rows_request kreq;
      memset(&kreq, 0, sizeof(kreq));
      kreq.dst = ref_v;
      kreq.src = wcv;
      kreq.indices = wiv;
      kreq.dst_stride = row_strides[fi];
      kreq.src_stride = (uint64_t)wcols * sizeof(float);
      kreq.columns = wcols;
      kreq.rows = wn_toks;
      kreq.dst_rows = wdst_rows;
      kreq.pad = fmt_flags[fi];
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_DIRECT_KV, &kreq, sizeof(kreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);

      mf_compute_rope_gemm_f32_request freq;
      memset(&freq, 0, sizeof(freq));
      freq.rope = wrreq;
      freq.b = wbv;
      freq.dst = fus_v;
      freq.kv_indices = wiv;
      freq.kv_dst_stride = row_strides[fi];
      freq.n = d;
      freq.kv_columns = wcols;
      freq.kv_dst_rows = wdst_rows;
      freq.flags = fmt_flags[fi] | 32U; /* allow_wmma_f16 */
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &freq, sizeof(freq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());

      char lbl[128];
      snprintf(lbl, sizeof(lbl), "WMMA RoPE+Hadamard+KV Scatter K (%s, m=%u cols=%u)",
               fmt_names[fi], wm, wcols);
      verify_kv_wmma_buffer(fi, ref_h, fus_h, widx, wn_toks, wdst_rows, row_strides[fi], wcols,
                            0x5AU, lbl);
      (void)mf_vk_direct_free(fus_h, kv_bytes);
      (void)mf_vk_direct_free(ref_h, kv_bytes);
    }
    (void)mf_vk_direct_free(wih, wi_bytes);
    (void)mf_vk_direct_free(wph, wp_bytes);
    (void)mf_vk_direct_free(wbh, wb_bytes);
    (void)mf_vk_direct_free(wch, wx_bytes);
    (void)mf_vk_direct_free(wrh, wx_bytes);
    (void)mf_vk_direct_free(wxh, wx_bytes);
  }
}

static void run_gpu_w4_qkv_parity_test(void) {
  mf_compute_context ctx = mf_vk_direct_context();
  const uint64_t gen = mf_vk_direct_generation();
  const uint32_t k = 256U;
  const uint32_t ns[3] = {384U, 256U, 128U};
  const uint32_t ms[7] = {1U, 2U, 3U, 4U, 16U, 20U, 70U};
  void *b_host[3] = {NULL, NULL, NULL}, *s_host[3] = {NULL, NULL, NULL}, *bi_host[3] = {NULL, NULL, NULL};
  uint64_t b_va[3] = {0, 0, 0}, s_va[3] = {0, 0, 0}, bi_va[3] = {0, 0, 0};
  mf_compute_weight w[3];
  memset(w, 0, sizeof(w));
  for (uint32_t p = 0U; p < 3U; ++p) {
    const size_t pb = (size_t)(k / 8U) * ns[p] * sizeof(uint32_t);
    const size_t sb = (size_t)(k / 32U) * ns[p] * sizeof(uint16_t);
    const size_t bib = (size_t)ns[p] * sizeof(float);
    assert(mf_vk_direct_alloc_host_cached(pb, &b_host[p], &b_va[p]) == 0);
    assert(mf_vk_direct_alloc_host_cached(sb, &s_host[p], &s_va[p]) == 0);
    assert(mf_vk_direct_alloc_host_cached(bib, &bi_host[p], &bi_va[p]) == 0);
    uint32_t* pw = (uint32_t*)b_host[p];
    uint16_t* ps = (uint16_t*)s_host[p];
    float* pbi = (float*)bi_host[p];
    for (size_t i = 0U; i < pb / sizeof(uint32_t); ++i) {
      pw[i] = (uint32_t)((i * 2654435761U + p * 97U) ^ 0x5A3C96A5U);
    }
    for (size_t i = 0U; i < sb / sizeof(uint16_t); ++i) {
      /* Valid small FP16 scales ~0.05..0.15 */
      const float sv = 0.05f + 0.01f * (float)((i + p * 3U) % 9U);
      const _Float16 hv = (_Float16)sv;
      memcpy(&ps[i], &hv, sizeof(uint16_t));
    }
    for (uint32_t i = 0U; i < ns[p]; ++i) {
      pbi[i] = sinf(0.07f * (float)(i + p * 13U)) * 0.25f;
    }
    w[p].packed_va = b_va[p];
    w[p].scales_va = s_va[p];
    w[p].k = k;
    w[p].n = ns[p];
    w[p].w4 = true;
    w[p].generation = gen;
  }

  for (uint32_t mi = 0U; mi < 7U; ++mi) {
    const uint32_t m = ms[mi];
    const size_t a_bytes = (size_t)m * k * sizeof(float);
    void* a_host = NULL;
    uint64_t a_va = 0ULL;
    assert(mf_vk_direct_alloc_host_cached(a_bytes, &a_host, &a_va) == 0);
    float* af = (float*)a_host;
    for (uint32_t i = 0U; i < m * k; ++i) af[i] = sinf(0.037f * (float)(i + 1U)) * 0.6f;

    void *ref_h[3] = {NULL, NULL, NULL}, *qkv_h[3] = {NULL, NULL, NULL};
    uint64_t ref_v[3] = {0, 0, 0}, qkv_v[3] = {0, 0, 0};
    for (uint32_t p = 0U; p < 3U; ++p) {
      const size_t cb = (size_t)m * ns[p] * sizeof(float);
      assert(mf_vk_direct_alloc_host_cached(cb, &ref_h[p], &ref_v[p]) == 0);
      assert(mf_vk_direct_alloc_host_cached(cb, &qkv_h[p], &qkv_v[p]) == 0);
      mf_compute_fused_matmul freq;
      memset(&freq, 0, sizeof(freq));
      freq.request.weight = &w[p];
      freq.request.m = m;
      freq.request.activation_va = a_va;
      freq.request.output_va = ref_v[p];
      freq.request.output_cpu = ref_h[p];
      freq.request.output_row_stride = (size_t)ns[p] * sizeof(float);
      freq.input_version = (uint64_t)(mi + 1U) * 100ULL + 1ULL;
      freq.bias_va = bi_va[p];
      mf_compute_matmul_result res;
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &freq, sizeof(freq), &res, sizeof(res)) ==
             MF_BACKEND_SUCCESS);
    }

    const uint32_t pc_cnt = (m == 2U || m == 16U) ? 2U : 3U;
    mf_compute_matmul_qkv_request qreq;
    memset(&qreq, 0, sizeof(qreq));
    qreq.activation_va = a_va;
    qreq.input_version = (uint64_t)(mi + 1U) * 100ULL + 2ULL;
    qreq.m = m;
    qreq.proj_count = pc_cnt;
    for (uint32_t p = 0U; p < pc_cnt; ++p) {
      qreq.weights[p] = &w[p];
      qreq.output_va[p] = qkv_v[p];
      qreq.bias_va[p] = bi_va[p];
    }
    mf_compute_matmul_result qres;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_FFN, &qreq, sizeof(qreq), &qres, sizeof(qres)) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    double worst = 0.0;
    for (uint32_t p = 0U; p < pc_cnt; ++p) {
      const float* rf = (const float*)ref_h[p];
      const float* qf = (const float*)qkv_h[p];
      for (uint32_t i = 0U; i < m * ns[p]; ++i) {
        const double e = fabs((double)rf[i] - (double)qf[i]);
        if (e > worst) worst = e;
      }
    }
    printf("Fused W4A16 QKV CoopMat Parity (m=%u projs=%u): worst_err=%.3e (PASS)\n",
           m, pc_cnt, worst);
    fflush(stdout);
    assert(worst < 1e-4);

    if (m <= 4U) {
      /* Also lock M in [1, 4] zero-split-K fused FFN Gate+Up+SwiGLU GEMV parity against ref_h[0] (w[0]) and ref_h[1] (w[1] -> use w[0] twice with distinct bias=0). */
      const size_t ffn_b = (size_t)m * ns[0] * sizeof(float);
      void *ffn_h = NULL, *rg_h = NULL, *ru_h = NULL;
      uint64_t ffn_v = 0ULL, rg_v = 0ULL, ru_v = 0ULL;
      assert(mf_vk_direct_alloc_host_cached(ffn_b, &ffn_h, &ffn_v) == 0);
      assert(mf_vk_direct_alloc_host_cached(ffn_b, &rg_h, &rg_v) == 0);
      assert(mf_vk_direct_alloc_host_cached(ffn_b, &ru_h, &ru_v) == 0);
      mf_compute_fused_matmul fg, fu;
      memset(&fg, 0, sizeof(fg));
      memset(&fu, 0, sizeof(fu));
      fg.request.weight = &w[0];
      fg.request.m = m;
      fg.request.activation_va = a_va;
      fg.request.output_va = rg_v;
      fg.request.output_cpu = rg_h;
      fg.request.output_row_stride = (size_t)ns[0] * sizeof(float);
      fg.input_version = (uint64_t)(mi + 1U) * 100ULL + 10ULL;
      fu = fg;
      fu.request.output_va = ru_v;
      fu.request.output_cpu = ru_h;
      fu.input_version = (uint64_t)(mi + 1U) * 100ULL + 11ULL;
      mf_compute_matmul_result fres;
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &fg, sizeof(fg), &fres, sizeof(fres)) ==
             MF_BACKEND_SUCCESS);
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &fu, sizeof(fu), &fres, sizeof(fres)) ==
             MF_BACKEND_SUCCESS);
      mf_compute_ffn_swiglu_request sreq;
      memset(&sreq, 0, sizeof(sreq));
      sreq.gate_weight = &w[0];
      sreq.up_weight = &w[0];
      sreq.m = m;
      sreq.activation_va = a_va;
      sreq.output_va = ffn_v;
      sreq.output_f16 = 0U;
      sreq.input_version = (uint64_t)(mi + 1U) * 100ULL + 12ULL;
      mf_vk_queue_set_graph_async(true);
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_FFN, &sreq, sizeof(sreq), &fres, sizeof(fres)) ==
             MF_BACKEND_SUCCESS);
      mf_vk_queue_set_graph_async(false);
      assert(mf_vk_queue_flush());
      double ffn_worst = 0.0;
      const float* rgf = (const float*)rg_h;
      const float* ruf = (const float*)ru_h;
      const float* ff = (const float*)ffn_h;
      for (uint32_t i = 0U; i < m * ns[0]; ++i) {
        const double gv = (double)rgf[i];
        const double ref_s = (gv / (1.0 + exp(-gv))) * (double)ruf[i];
        const double e = fabs(ref_s - (double)ff[i]);
        if (e > ffn_worst) ffn_worst = e;
      }
      printf("Fused W4A16 FFN SwiGLU GEMV Parity (m=%u): worst_err=%.3e (PASS)\n", m, ffn_worst);
      fflush(stdout);
      assert(ffn_worst < 1e-4);
      (void)mf_vk_direct_free(ru_h, ffn_b);
      (void)mf_vk_direct_free(rg_h, ffn_b);
      (void)mf_vk_direct_free(ffn_h, ffn_b);
    }

    for (uint32_t p = 0U; p < 3U; ++p) {
      const size_t cb = (size_t)m * ns[p] * sizeof(float);
      (void)mf_vk_direct_free(qkv_h[p], cb);
      (void)mf_vk_direct_free(ref_h[p], cb);
    }
    (void)mf_vk_direct_free(a_host, a_bytes);
  }

  for (uint32_t p = 0U; p < 3U; ++p) {
    (void)mf_vk_direct_free(bi_host[p], (size_t)ns[p] * sizeof(float));
    (void)mf_vk_direct_free(s_host[p], (size_t)(k / 32U) * ns[p] * sizeof(uint16_t));
    (void)mf_vk_direct_free(b_host[p], (size_t)(k / 8U) * ns[p] * sizeof(uint32_t));
  }
}

static void run_gpu_w4_m1_wg64_parity_test(void) {
  /* Lock M=1 64-thread uvec4 split_k=2 W4A16 GEMV (N=3584 -> 14 exact WGs x 2 = 28 WGs / 56 waves)
   * on both standalone matmul and fused matmul+residual+RMSNorm against exact CPU FP64 reference. */
  mf_compute_context ctx = mf_vk_direct_context();
  const uint64_t gen = mf_vk_direct_generation();
  const uint32_t n = 3584U;
  const uint32_t k = 256U;
  const size_t pb = (size_t)(k / 8U) * n * sizeof(uint32_t);
  const size_t sb = (size_t)(k / 32U) * n * sizeof(uint16_t);
  const size_t ab = (size_t)k * sizeof(float);
  const size_t ob = (size_t)n * sizeof(float);
  void *b_h = NULL, *s_h = NULL, *a_h = NULL, *res_in_h = NULL, *gamma_h = NULL;
  void *mm_h = NULL, *res_out_h = NULL, *norm_h = NULL;
  uint64_t b_v = 0, s_v = 0, a_v = 0, res_in_v = 0, gamma_v = 0;
  uint64_t mm_v = 0, res_out_v = 0, norm_v = 0;
  assert(mf_vk_direct_alloc_host_cached(pb, &b_h, &b_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(sb, &s_h, &s_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(ab, &a_h, &a_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(ob, &res_in_h, &res_in_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(ob, &gamma_h, &gamma_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(ob, &mm_h, &mm_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(ob, &res_out_h, &res_out_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(ob, &norm_h, &norm_v) == 0);

  uint32_t* pw = (uint32_t*)b_h;
  uint16_t* ps = (uint16_t*)s_h;
  float* af = (float*)a_h;
  float* rin = (float*)res_in_h;
  float* gm = (float*)gamma_h;
  for (size_t i = 0U; i < pb / sizeof(uint32_t); ++i) {
    pw[i] = (uint32_t)((i * 2654435761U + 131U) ^ 0xA53C695AU);
  }
  for (size_t i = 0U; i < sb / sizeof(uint16_t); ++i) {
    const _Float16 hv = (_Float16)(0.04f + 0.01f * (float)(i % 7U));
    memcpy(&ps[i], &hv, sizeof(uint16_t));
  }
  for (uint32_t i = 0U; i < k; ++i) af[i] = sinf(0.053f * (float)(i + 1U)) * 0.5f;
  for (uint32_t i = 0U; i < n; ++i) {
    rin[i] = cosf(0.019f * (float)(i + 3U)) * 0.35f;
    gm[i] = 0.85f + 0.25f * sinf(0.011f * (float)i);
  }

  mf_compute_weight w;
  memset(&w, 0, sizeof(w));
  w.packed_va = b_v;
  w.scales_va = s_v;
  w.k = k;
  w.n = n;
  w.w4 = true;
  w.generation = gen;

  mf_compute_fused_matmul mreq;
  memset(&mreq, 0, sizeof(mreq));
  mreq.request.weight = &w;
  mreq.request.m = 1U;
  mreq.request.activation_va = a_v;
  mreq.request.output_va = mm_v;
  mreq.request.output_cpu = mm_h;
  mreq.request.output_row_stride = ob;
  mreq.input_version = 7701ULL;

  mf_compute_matmul_residual_norm_request rreq;
  memset(&rreq, 0, sizeof(rreq));
  rreq.request.weight = &w;
  rreq.request.m = 1U;
  rreq.request.activation_va = a_v;
  rreq.request.output_va = res_out_v;
  rreq.request.output_cpu = res_out_h;
  rreq.request.output_row_stride = ob;
  rreq.residual_in = res_in_v;
  rreq.residual_out = res_out_v;
  rreq.gamma = gamma_v;
  rreq.norm_out = norm_v;
  rreq.eps = 1e-6f;
  rreq.input_version = 7702ULL;

  mf_compute_matmul_result mres;
  mf_vk_queue_set_graph_async(true);
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &mreq, sizeof(mreq), &mres, sizeof(mres)) ==
         MF_BACKEND_SUCCESS);
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &rreq, sizeof(rreq), &mres, sizeof(mres)) ==
         MF_BACKEND_SUCCESS);
  mf_vk_queue_set_graph_async(false);
  assert(mf_vk_queue_flush());

  double* ref_mm = (double*)malloc((size_t)n * sizeof(double));
  double* ref_res = (double*)malloc((size_t)n * sizeof(double));
  assert(ref_mm != NULL && ref_res != NULL);
  double ss = 0.0;
  for (uint32_t col = 0U; col < n; ++col) {
    double acc = 0.0;
    for (uint32_t g = 0U; g < k / 32U; ++g) {
      _Float16 sc_h = 0;
      memcpy(&sc_h, &ps[g * n + col], sizeof(uint16_t));
      const double sc = (double)sc_h;
      double gacc = 0.0;
      for (uint32_t j = 0U; j < 4U; ++j) {
        const uint32_t word = pw[(g * 4U + j) * n + col];
        for (uint32_t q = 0U; q < 4U; ++q) {
          const uint32_t sh = q << 2U;
          const int q0 = (int)((word >> sh) & 0xFU) - 8;
          const int q1 = (int)((word >> (sh + 16U)) & 0xFU) - 8;
          const double a0 = (double)(_Float16)af[g * 32U + j * 8U + q * 2U + 0U];
          const double a1 = (double)(_Float16)af[g * 32U + j * 8U + q * 2U + 1U];
          gacc += a0 * (double)q0 + a1 * (double)q1;
        }
      }
      acc += gacc * sc;
    }
    ref_mm[col] = acc;
    ref_res[col] = acc + (double)rin[col];
    ss += ref_res[col] * ref_res[col];
  }
  const double inv_rms = 1.0 / sqrt(ss / (double)n + 1e-6);
  const float* got_mm = (const float*)mm_h;
  const float* got_res = (const float*)res_out_h;
  const float* got_norm = (const float*)norm_h;
  double worst_mm = 0.0, worst_res = 0.0, worst_norm = 0.0;
  for (uint32_t col = 0U; col < n; ++col) {
    const double em = fabs(ref_mm[col] - (double)got_mm[col]);
    const double er = fabs(ref_res[col] - (double)got_res[col]);
    const double en = fabs(ref_res[col] * inv_rms * (double)gm[col] - (double)got_norm[col]);
    if (em > worst_mm) worst_mm = em;
    if (er > worst_res) worst_res = er;
    if (en > worst_norm) worst_norm = en;
  }
  printf("M=1 WG64 Split-K=2 W4A16 GEMV+ResRMSNorm Parity (N=%u K=%u): mm=%.3e res=%.3e norm=%.3e (PASS)\n",
         n, k, worst_mm, worst_res, worst_norm);
  fflush(stdout);
  assert(worst_mm < 1e-4 && worst_res < 1e-4 && worst_norm < 1e-4);

  free(ref_res);
  free(ref_mm);
  (void)mf_vk_direct_free(norm_h, ob);
  (void)mf_vk_direct_free(res_out_h, ob);
  (void)mf_vk_direct_free(mm_h, ob);
  (void)mf_vk_direct_free(gamma_h, ob);
  (void)mf_vk_direct_free(res_in_h, ob);
  (void)mf_vk_direct_free(a_h, ab);
  (void)mf_vk_direct_free(s_h, sb);
  (void)mf_vk_direct_free(b_h, pb);
}

static void run_gpu_w4_rows_wg128_parity_test(void) {
  /* Lock M=2 & M=4 128-thread exact-tile (512 cols/WG, 4 waves/WG) W4A16 GEMV:
   * - N=3584, K=512 (7 exact WGs x split_k=6 = 42 WGs / 168 waves) standalone + fused res_rmsnorm
   * - N=1536, K=256 (3 exact WGs) fused FFN Gate+Up+SwiGLU GEMV */
  mf_compute_context ctx = mf_vk_direct_context();
  const uint64_t gen = mf_vk_direct_generation();
  const uint32_t n = 3584U;
  const uint32_t k = 512U;
  const uint32_t max_m = 4U;
  const size_t pb = (size_t)(k / 8U) * n * sizeof(uint32_t);
  const size_t sb = (size_t)(k / 32U) * n * sizeof(uint16_t);
  const size_t ab = (size_t)max_m * k * sizeof(float);
  const size_t ob = (size_t)max_m * n * sizeof(float);
  const size_t gb = (size_t)n * sizeof(float);
  void *b_h = NULL, *s_h = NULL, *a_h = NULL, *res_in_h = NULL, *gamma_h = NULL;
  void *mm_h = NULL, *res_out_h = NULL, *norm_h = NULL;
  uint64_t b_v = 0, s_v = 0, a_v = 0, res_in_v = 0, gamma_v = 0;
  uint64_t mm_v = 0, res_out_v = 0, norm_v = 0;
  assert(mf_vk_direct_alloc_host_cached(pb, &b_h, &b_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(sb, &s_h, &s_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(ab, &a_h, &a_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(ob, &res_in_h, &res_in_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(gb, &gamma_h, &gamma_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(ob, &mm_h, &mm_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(ob, &res_out_h, &res_out_v) == 0);
  assert(mf_vk_direct_alloc_host_cached(ob, &norm_h, &norm_v) == 0);

  uint32_t* pw = (uint32_t*)b_h;
  uint16_t* ps = (uint16_t*)s_h;
  float* af = (float*)a_h;
  float* rin = (float*)res_in_h;
  float* gm = (float*)gamma_h;
  for (size_t i = 0U; i < pb / sizeof(uint32_t); ++i) {
    pw[i] = (uint32_t)((i * 2246822519U + 193U) ^ 0x5AC396A5U);
  }
  for (size_t i = 0U; i < sb / sizeof(uint16_t); ++i) {
    const _Float16 hv = (_Float16)(0.03f + 0.008f * (float)(i % 9U));
    memcpy(&ps[i], &hv, sizeof(uint16_t));
  }
  for (size_t i = 0U; i < (size_t)max_m * k; ++i) af[i] = sinf(0.041f * (float)(i + 1U)) * 0.45f;
  for (size_t i = 0U; i < (size_t)max_m * n; ++i) rin[i] = cosf(0.017f * (float)(i + 5U)) * 0.3f;
  for (uint32_t i = 0U; i < n; ++i) gm[i] = 0.8f + 0.3f * sinf(0.013f * (float)i);

  mf_compute_weight w;
  memset(&w, 0, sizeof(w));
  w.packed_va = b_v;
  w.scales_va = s_v;
  w.k = k;
  w.n = n;
  w.w4 = true;
  w.generation = gen;

  const uint32_t ms[2] = {2U, 4U};
  for (uint32_t mi = 0U; mi < 2U; ++mi) {
    const uint32_t m = ms[mi];
    mf_compute_fused_matmul mreq;
    memset(&mreq, 0, sizeof(mreq));
    mreq.request.weight = &w;
    mreq.request.m = m;
    mreq.request.activation_va = a_v;
    mreq.request.output_va = mm_v;
    mreq.request.output_cpu = mm_h;
    mreq.request.output_row_stride = (size_t)n * sizeof(float);
    mreq.input_version = 7801ULL + mi * 10ULL;

    mf_compute_matmul_residual_norm_request rreq;
    memset(&rreq, 0, sizeof(rreq));
    rreq.request.weight = &w;
    rreq.request.m = m;
    rreq.request.activation_va = a_v;
    rreq.request.output_va = res_out_v;
    rreq.request.output_cpu = res_out_h;
    rreq.request.output_row_stride = (size_t)n * sizeof(float);
    rreq.residual_in = res_in_v;
    rreq.residual_out = res_out_v;
    rreq.gamma = gamma_v;
    rreq.norm_out = norm_v;
    rreq.eps = 1e-6f;
    rreq.input_version = 7802ULL + mi * 10ULL;

    mf_compute_matmul_result mres;
    mf_vk_queue_set_graph_async(true);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &mreq, sizeof(mreq), &mres, sizeof(mres)) ==
           MF_BACKEND_SUCCESS);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &rreq, sizeof(rreq), &mres, sizeof(mres)) ==
           MF_BACKEND_SUCCESS);
    mf_vk_queue_set_graph_async(false);
    assert(mf_vk_queue_flush());

    const float* got_mm = (const float*)mm_h;
    const float* got_res = (const float*)res_out_h;
    const float* got_norm = (const float*)norm_h;
    double worst_mm = 0.0, worst_res = 0.0, worst_norm = 0.0;
    double* ref_res = (double*)malloc((size_t)n * sizeof(double));
    assert(ref_res != NULL);
    for (uint32_t r = 0U; r < m; ++r) {
      double ss = 0.0;
      for (uint32_t col = 0U; col < n; ++col) {
        double acc = 0.0;
        for (uint32_t g = 0U; g < k / 32U; ++g) {
          _Float16 sc_h = 0;
          memcpy(&sc_h, &ps[g * n + col], sizeof(uint16_t));
          const double sc = (double)sc_h;
          double gacc = 0.0;
          for (uint32_t j = 0U; j < 4U; ++j) {
            const uint32_t word = pw[(g * 4U + j) * n + col];
            for (uint32_t q = 0U; q < 4U; ++q) {
              const uint32_t sh = q << 2U;
              const int q0 = (int)((word >> sh) & 0xFU) - 8;
              const int q1 = (int)((word >> (sh + 16U)) & 0xFU) - 8;
              const double a0 = (double)(_Float16)af[r * k + g * 32U + j * 8U + q * 2U + 0U];
              const double a1 = (double)(_Float16)af[r * k + g * 32U + j * 8U + q * 2U + 1U];
              gacc += a0 * (double)q0 + a1 * (double)q1;
            }
          }
          acc += gacc * sc;
        }
        const size_t idx = (size_t)r * n + col;
        const double em = fabs(acc - (double)got_mm[idx]);
        if (em > worst_mm) worst_mm = em;
        ref_res[col] = acc + (double)rin[idx];
        const double er = fabs(ref_res[col] - (double)got_res[idx]);
        if (er > worst_res) worst_res = er;
        ss += ref_res[col] * ref_res[col];
      }
      const double inv_rms = 1.0 / sqrt(ss / (double)n + 1e-6);
      for (uint32_t col = 0U; col < n; ++col) {
        const double en =
            fabs(ref_res[col] * inv_rms * (double)gm[col] - (double)got_norm[(size_t)r * n + col]);
        if (en > worst_norm) worst_norm = en;
      }
    }
    free(ref_res);
    printf("M=%u WG128 Split-K=6 W4A16 GEMV+ResRMSNorm Parity (N=%u K=%u): mm=%.3e res=%.3e norm=%.3e (PASS)\n",
           m, n, k, worst_mm, worst_res, worst_norm);
    fflush(stdout);
    assert(worst_mm < 2e-4 && worst_res < 2e-4 && worst_norm < 2e-4);
  }

  /* Also lock M=4 WG128 FFN Gate+Up+SwiGLU path (N=3584 -> 7 exact WGs). */
  mf_compute_ffn_swiglu_request freq;
  memset(&freq, 0, sizeof(freq));
  freq.gate_weight = &w;
  freq.up_weight = &w;
  freq.m = 4U;
  freq.activation_va = a_v;
  freq.output_va = res_out_v;
  freq.input_version = 7899ULL;
  freq.output_f16 = 0U;
  mf_compute_matmul_result fres;
  mf_vk_queue_set_graph_async(true);
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_FFN, &freq, sizeof(freq), &fres, sizeof(fres)) ==
         MF_BACKEND_SUCCESS);
  mf_vk_queue_set_graph_async(false);
  assert(mf_vk_queue_flush());
  const float* got_mm4 = (const float*)mm_h;
  const float* got_ffn = (const float*)res_out_h;
  double worst_ffn = 0.0;
  for (size_t i = 0U; i < (size_t)4U * n; ++i) {
    const double g = (double)got_mm4[i];
    const double ref_s = (g / (1.0 + exp(-g))) * g;
    const double ef = fabs(ref_s - (double)got_ffn[i]);
    if (ef > worst_ffn) worst_ffn = ef;
  }
  printf("M=4 WG128 FFN SwiGLU Parity (N=%u K=%u): err=%.3e (PASS)\n", n, k, worst_ffn);
  fflush(stdout);
  assert(worst_ffn < 5e-4);

  (void)mf_vk_direct_free(norm_h, ob);
  (void)mf_vk_direct_free(res_out_h, ob);
  (void)mf_vk_direct_free(mm_h, ob);
  (void)mf_vk_direct_free(gamma_h, gb);
  (void)mf_vk_direct_free(res_in_h, ob);
  (void)mf_vk_direct_free(a_h, ab);
  (void)mf_vk_direct_free(s_h, sb);
  (void)mf_vk_direct_free(b_h, pb);
}

static void fill_sylvester_hadamard(float* h, uint32_t dim) {
  const double sc = 1.0 / sqrt((double)dim);
  for (uint32_t r = 0U; r < dim; ++r) {
    for (uint32_t c = 0U; c < dim; ++c) {
      const double sgn = (__builtin_popcount(r & c) & 1) ? -1.0 : 1.0;
      h[(size_t)r * dim + c] = (float)(sgn * sc);
    }
  }
}

static void cpu_fwht_f64(const float* in, double* out, uint32_t dim, double scale) {
  for (uint32_t i = 0U; i < dim; ++i) out[i] = (double)in[i];
  for (uint32_t len = 1U; len < dim; len <<= 1U) {
    for (uint32_t i = 0U; i < dim; i += (len << 1U)) {
      for (uint32_t j = 0U; j < len; ++j) {
        const double u = out[i + j];
        const double v = out[i + j + len];
        out[i + j] = u + v;
        out[i + j + len] = u - v;
      }
    }
  }
  for (uint32_t i = 0U; i < dim; ++i) out[i] *= scale;
}

static void run_gpu_sylvester_fwht_parity_test(void) {
  mf_compute_context ctx = mf_vk_direct_context();

  void *h64_host = NULL, *h128_host = NULL;
  uint64_t h64_va = 0, h128_va = 0;
  assert(mf_vk_direct_alloc_host_cached(64U * 64U * sizeof(float), &h64_host, &h64_va) == 0);
  assert(mf_vk_direct_alloc_host_cached(128U * 128U * sizeof(float), &h128_host, &h128_va) == 0);
  fill_sylvester_hadamard((float*)h64_host, 64U);
  fill_sylvester_hadamard((float*)h128_host, 128U);

  /* 1. Dense FWHT64 (odd M=13 exercises half-wave guard!) & FWHT128 (M=11) -> F32 & F16 */
  const uint32_t dims[2] = {64U, 128U};
  const uint32_t ms[2] = {13U, 11U};
  const uint64_t hvas[2] = {h64_va, h128_va};
  for (uint32_t di = 0U; di < 2U; ++di) {
    const uint32_t d = dims[di];
    const uint32_t m = ms[di];
    const size_t x_bytes = (size_t)m * d * sizeof(float);
    const size_t y16_bytes = (size_t)m * d * sizeof(uint16_t);
    void *x_h = NULL, *y32_h = NULL, *y16_h = NULL;
    uint64_t x_va = 0, y32_va = 0, y16_va = 0;
    assert(mf_vk_direct_alloc_host_cached(x_bytes, &x_h, &x_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(x_bytes, &y32_h, &y32_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(y16_bytes, &y16_h, &y16_va) == 0);
    float* x = (float*)x_h;
    for (uint32_t i = 0U; i < m * d; ++i) x[i] = sinf(0.053f * (float)(i + 5U)) * 0.7f;

    mf_compute_dense_f32_matmul_request req32;
    memset(&req32, 0, sizeof(req32));
    req32.c = y32_va;
    req32.a = x_va;
    req32.b = hvas[di];
    req32.m = m;
    req32.n = d;
    req32.k = d;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &req32, sizeof(req32), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    mf_compute_dense_f32_matmul_request req16 = req32;
    req16.c = y16_va;
    req16.pad = 2U;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &req16, sizeof(req16), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    double worst32 = 0.0, worst16 = 0.0, max_ref = 1e-6;
    double ref_row[128];
    const double sc = 1.0 / sqrt((double)d);
    const float* y32 = (const float*)y32_h;
    const uint16_t* y16 = (const uint16_t*)y16_h;
    for (uint32_t r = 0U; r < m; ++r) {
      cpu_fwht_f64(x + (size_t)r * d, ref_row, d, sc);
      for (uint32_t c = 0U; c < d; ++c) {
        const double e32 = fabs((double)y32[(size_t)r * d + c] - ref_row[c]);
        const double e16 = fabs((double)test_f16_to_f32(y16[(size_t)r * d + c]) - ref_row[c]);
        if (fabs(ref_row[c]) > max_ref) max_ref = fabs(ref_row[c]);
        if (e32 > worst32) worst32 = e32;
        if (e16 > worst16) worst16 = e16;
      }
    }
    const double rel16 = worst16 / max_ref;
    printf("Wave32 Sylvester FWHT%u Dense Parity (m=%u): f32_err=%.3e f16_rel=%.3e (PASS)\n",
           d, m, worst32, rel16);
    fflush(stdout);
    assert(worst32 < 1e-5);
    assert(rel16 < 1e-3);
    (void)mf_vk_direct_free(y16_h, y16_bytes);
    (void)mf_vk_direct_free(y32_h, x_bytes);
    (void)mf_vk_direct_free(x_h, x_bytes);
  }

  /* 2. FWHT64_KV (F16 & F32 input -> Q4_0 / Q8_0 / F16 scatter) with n_toks=7 (M=56) */
  {
    const uint32_t n_toks = 7U, cols = 512U, dst_rows = 32U, d = 64U;
    const uint32_t m = n_toks * (cols / d);
    const size_t x32_b = (size_t)m * d * sizeof(float);
    const size_t x16_b = (size_t)m * d * sizeof(uint16_t);
    const size_t idx_b = (size_t)n_toks * sizeof(int64_t);
    void *x32_h = NULL, *x16_h = NULL, *ref_f32_h = NULL, *idx_h = NULL;
    uint64_t x32_va = 0, x16_va = 0, ref_f32_va = 0, idx_va = 0;
    assert(mf_vk_direct_alloc_host_cached(x32_b, &x32_h, &x32_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(x16_b, &x16_h, &x16_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(x32_b, &ref_f32_h, &ref_f32_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(idx_b, &idx_h, &idx_va) == 0);
    float* x32 = (float*)x32_h;
    uint16_t* x16 = (uint16_t*)x16_h;
    float* ref_f32 = (float*)ref_f32_h;
    int64_t* idxs = (int64_t*)idx_h;
    for (uint32_t i = 0U; i < m * d; ++i) {
      x16[i] = test_f32_to_f16(sinf(0.041f * (float)(i + 3U)) * 0.65f);
      x32[i] = test_f16_to_f32(x16[i]);
    }
    for (uint32_t t = 0U; t < n_toks; ++t) idxs[t] = (int64_t)(t * 3U + 2U);
    double ref_row[64];
    for (uint32_t r = 0U; r < m; ++r) {
      cpu_fwht_f64(x32 + (size_t)r * d, ref_row, d, 0.125);
      for (uint32_t c = 0U; c < d; ++c) ref_f32[(size_t)r * d + c] = (float)ref_row[c];
    }
    const uint32_t qflags[3] = {0U, 2U, 4U};
    const uint64_t strides[3] = {(uint64_t)cols * 2ULL, (uint64_t)(cols / 32U) * 34ULL,
                                 (uint64_t)(cols / 32U) * 18ULL};
    const char* fnames[3] = {"F16", "Q8_0", "Q4_0"};
    for (uint32_t fi = 0U; fi < 3U; ++fi) {
      const size_t kv_b = (size_t)dst_rows * (size_t)strides[fi];
      void *ref_kv_h = NULL, *f32_kv_h = NULL, *f16_kv_h = NULL;
      uint64_t ref_kv_va = 0, f32_kv_va = 0, f16_kv_va = 0;
      assert(mf_vk_direct_alloc_host_cached(kv_b, &ref_kv_h, &ref_kv_va) == 0);
      assert(mf_vk_direct_alloc_host_cached(kv_b, &f32_kv_h, &f32_kv_va) == 0);
      assert(mf_vk_direct_alloc_host_cached(kv_b, &f16_kv_h, &f16_kv_va) == 0);
      memset(ref_kv_h, 0xA5, kv_b);
      memset(f32_kv_h, 0xA5, kv_b);
      memset(f16_kv_h, 0xA5, kv_b);

      mf_compute_kv_rows_request sreq;
      memset(&sreq, 0, sizeof(sreq));
      sreq.dst = ref_kv_va;
      sreq.src = ref_f32_va;
      sreq.indices = idx_va;
      sreq.dst_stride = strides[fi];
      sreq.src_stride = (uint64_t)cols * sizeof(float);
      sreq.columns = cols;
      sreq.rows = n_toks;
      sreq.dst_rows = dst_rows;
      sreq.pad = qflags[fi];
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_DIRECT_KV, &sreq, sizeof(sreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);

      mf_compute_dense_f32_matmul_kv_request kreq;
      memset(&kreq, 0, sizeof(kreq));
      kreq.dst_kv = f32_kv_va;
      kreq.a = x32_va;
      kreq.b = h64_va;
      kreq.indices = idx_va;
      kreq.dst_stride = strides[fi];
      kreq.m = m;
      kreq.n = d;
      kreq.k = d;
      kreq.columns = cols;
      kreq.dst_rows = dst_rows;
      kreq.flags = qflags[fi];
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &kreq, sizeof(kreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);
      kreq.dst_kv = f16_kv_va;
      kreq.a = x16_va;
      kreq.flags = qflags[fi] | 64U; /* src_f16 */
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &kreq, sizeof(kreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());

      char lbl[128];
      snprintf(lbl, sizeof(lbl), "Wave32 FWHT64_KV F32->%s", fnames[fi]);
      verify_kv_wmma_buffer(fi, ref_kv_h, f32_kv_h, idxs, n_toks, dst_rows, strides[fi], cols,
                            0xA5U, lbl);
      snprintf(lbl, sizeof(lbl), "Wave32 FWHT64_KV F16->%s", fnames[fi]);
      verify_kv_wmma_buffer(fi, ref_kv_h, f16_kv_h, idxs, n_toks, dst_rows, strides[fi], cols,
                            0xA5U, lbl);
      (void)mf_vk_direct_free(f16_kv_h, kv_b);
      (void)mf_vk_direct_free(f32_kv_h, kv_b);
      (void)mf_vk_direct_free(ref_kv_h, kv_b);
    }
    (void)mf_vk_direct_free(idx_h, idx_b);
    (void)mf_vk_direct_free(ref_f32_h, x32_b);
    (void)mf_vk_direct_free(x16_h, x16_b);
    (void)mf_vk_direct_free(x32_h, x32_b);
  }

  /* 3. RoPE+FWHT128 (F32/F16 -> F32/F16, in-place F32, and KV Q8_0/Q4_0/F16 scatter) */
  {
    const uint32_t n_toks = 7U, n_head = 4U, d = 128U, cols = n_head * d, dst_rows = 32U;
    const uint32_t m = n_toks * n_head;
    const size_t x32_b = (size_t)m * d * sizeof(float);
    const size_t x16_b = (size_t)m * d * sizeof(uint16_t);
    const size_t pos_b = (size_t)n_toks * sizeof(int32_t);
    const size_t idx_b = (size_t)n_toks * sizeof(int64_t);
    void *x32_h = NULL, *x16_h = NULL, *r_h = NULL, *ref_h = NULL, *o32_h = NULL, *o16_h = NULL;
    void *inp_h = NULL, *pos_h = NULL, *idx_h = NULL;
    uint64_t x32_va = 0, x16_va = 0, r_va = 0, ref_va = 0, o32_va = 0, o16_va = 0;
    uint64_t inp_va = 0, pos_va = 0, idx_va = 0;
    assert(mf_vk_direct_alloc_host_cached(x32_b, &x32_h, &x32_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(x16_b, &x16_h, &x16_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(x32_b, &r_h, &r_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(x32_b, &ref_h, &ref_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(x32_b, &o32_h, &o32_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(x16_b, &o16_h, &o16_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(x32_b, &inp_h, &inp_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(pos_b, &pos_h, &pos_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(idx_b, &idx_h, &idx_va) == 0);
    float* x32 = (float*)x32_h;
    uint16_t* x16 = (uint16_t*)x16_h;
    int32_t* pos = (int32_t*)pos_h;
    int64_t* idxs = (int64_t*)idx_h;
    for (uint32_t i = 0U; i < m * d; ++i) {
      x16[i] = test_f32_to_f16(cosf(0.029f * (float)(i + 1U)) * 0.55f);
      x32[i] = test_f16_to_f32(x16[i]);
    }
    memcpy(inp_h, x32_h, x32_b);
    for (uint32_t t = 0U; t < n_toks; ++t) {
      pos[t] = (int32_t)(t * 19U + 11U);
      idxs[t] = (int64_t)(t * 3U + 1U);
    }

    mf_compute_rope_yarn_request rreq;
    memset(&rreq, 0, sizeof(rreq));
    rreq.base.dst = r_va;
    rreq.base.src = x32_va;
    rreq.base.rows = m;
    rreq.base.n_head = n_head;
    rreq.base.head_dim = d;
    rreq.base.n_dims = d;
    rreq.base.n_tokens = n_toks;
    rreq.base.positions = pos;
    rreq.base.freq_base = 1000000.0f;
    rreq.base.freq_scale = 1.0f;
    rreq.base.attn_factor = 1.0f;
    rreq.base.positions_va = pos_va;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &rreq, sizeof(rreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    float* ref_f32 = (float*)ref_h;
    const float* roped = (const float*)r_h;
    double ref_row[128];
    const double sc128 = 1.0 / sqrt(128.0);
    for (uint32_t r = 0U; r < m; ++r) {
      cpu_fwht_f64(roped + (size_t)r * d, ref_row, d, sc128);
      for (uint32_t c = 0U; c < d; ++c) ref_f32[(size_t)r * d + c] = (float)ref_row[c];
    }

    mf_compute_rope_gemm_f32_request freq;
    memset(&freq, 0, sizeof(freq));
    freq.rope = rreq.base;
    freq.b = h128_va;
    freq.dst = o32_va;
    freq.n = d;
    freq.flags = 8U; /* DENSE_F32 */
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &freq, sizeof(freq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    mf_compute_rope_gemm_f32_request f16req = freq;
    f16req.rope.src = x16_va;
    f16req.dst = o16_va;
    f16req.flags = 8U | 64U | 128U; /* F16->F16 */
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &f16req, sizeof(f16req), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    mf_compute_rope_gemm_f32_request ireq = freq;
    ireq.rope.src = inp_va;
    ireq.dst = inp_va;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &ireq, sizeof(ireq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    const float* o32 = (const float*)o32_h;
    const float* ip = (const float*)inp_h;
    const uint16_t* o16 = (const uint16_t*)o16_h;
    double w32 = 0.0, wip = 0.0, w16 = 0.0;
    for (uint32_t i = 0U; i < m * d; ++i) {
      const double e32 = fabs((double)o32[i] - (double)ref_f32[i]);
      const double eip = fabs((double)ip[i] - (double)ref_f32[i]);
      const double r16 = (double)test_f16_to_f32(test_f32_to_f16(ref_f32[i]));
      const double e16 = fabs((double)test_f16_to_f32(o16[i]) - r16);
      if (e32 > w32) w32 = e32;
      if (eip > wip) wip = eip;
      if (e16 > w16) w16 = e16;
    }
    printf("Wave32 RoPE+FWHT128 Dense Parity: f32=%.3e inplace=%.3e f16_vs_ref16=%.3e (PASS)\n",
           w32, wip, w16);
    fflush(stdout);
    assert(w32 < 1e-5);
    assert(wip < 1e-5);
    assert(w16 < 2e-3);

    /* Token-batched multi-head RoPE+FWHT128 (n_tok=20, n_head=28) + M=1 GPU q_lm[128] parity */
    {
      const uint32_t tb_tok = 20U;
      const uint32_t tb_head = 28U;
      const uint32_t tb_rows = tb_tok * tb_head;
      const size_t tb_bytes = (size_t)tb_rows * d * sizeof(float);
      void *tb_x_h = NULL, *tb_r_h = NULL, *tb_o_h = NULL, *tb_pos_h = NULL;
      uint64_t tb_x_va = 0, tb_r_va = 0, tb_o_va = 0, tb_pos_va = 0;
      assert(mf_vk_direct_alloc_host_cached(tb_bytes, &tb_x_h, &tb_x_va) == 0);
      assert(mf_vk_direct_alloc_host_cached(tb_bytes, &tb_r_h, &tb_r_va) == 0);
      assert(mf_vk_direct_alloc_host_cached(tb_bytes, &tb_o_h, &tb_o_va) == 0);
      assert(mf_vk_direct_alloc_host_cached(tb_tok * sizeof(int32_t), &tb_pos_h, &tb_pos_va) == 0);
      float* tb_x = (float*)tb_x_h;
      int32_t* tb_pos = (int32_t*)tb_pos_h;
      for (uint32_t i = 0U; i < tb_rows * d; ++i) {
        tb_x[i] = sinf((float)(i * 7U + 3U) * 0.031f) * 0.75f;
      }
      for (uint32_t t = 0U; t < tb_tok; ++t) tb_pos[t] = (int32_t)(100U + t * 5U);

      mf_compute_rope_yarn_request trreq;
      memset(&trreq, 0, sizeof(trreq));
      trreq.base.dst = tb_r_va;
      trreq.base.src = tb_x_va;
      trreq.base.rows = tb_rows;
      trreq.base.head_dim = d;
      trreq.base.n_head = tb_head;
      trreq.base.n_dims = d;
      trreq.base.n_tokens = tb_tok;
      trreq.base.positions = tb_pos;
      trreq.base.freq_base = 1000000.0f;
      trreq.base.freq_scale = 1.0f;
      trreq.base.attn_factor = 1.0f;
      trreq.base.positions_va = tb_pos_va;
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &trreq, sizeof(trreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);
      mf_compute_rope_gemm_f32_request tfreq;
      memset(&tfreq, 0, sizeof(tfreq));
      tfreq.rope = trreq.base;
      tfreq.b = h128_va;
      tfreq.dst = tb_o_va;
      tfreq.n = d;
      tfreq.flags = 8U;
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &tfreq, sizeof(tfreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());

      const float* tb_r = (const float*)tb_r_h;
      const float* tb_o = (const float*)tb_o_h;
      double worst_tb = 0.0;
      for (uint32_t r = 0U; r < tb_rows; ++r) {
        cpu_fwht_f64(tb_r + (size_t)r * d, ref_row, d, sc128);
        for (uint32_t c = 0U; c < d; ++c) {
          const double e = fabs((double)tb_o[(size_t)r * d + c] - ref_row[c]);
          if (e > worst_tb) worst_tb = e;
        }
      }
      assert(worst_tb < 1e-5);
      printf("Wave32 RoPE+FWHT128 TokenBatched Parity (tok=20, head=28): worst=%.3e (PASS)\n",
             worst_tb);
      fflush(stdout);

      assert(mf_vk_direct_free(tb_x_h, tb_bytes) == 0);
      assert(mf_vk_direct_free(tb_r_h, tb_bytes) == 0);
      assert(mf_vk_direct_free(tb_o_h, tb_bytes) == 0);
      assert(mf_vk_direct_free(tb_pos_h, tb_tok * sizeof(int32_t)) == 0);
    }

    /* RoPE+FWHT128_KV Q8_0 & Q4_0 scatter from F16 input */
    const uint32_t qflags[2] = {2U, 4U};
    const uint64_t strides[2] = {(uint64_t)(cols / 32U) * 34ULL, (uint64_t)(cols / 32U) * 18ULL};
    const char* fnames[2] = {"Q8_0", "Q4_0"};
    for (uint32_t qi = 0U; qi < 2U; ++qi) {
      const size_t kv_b = (size_t)dst_rows * (size_t)strides[qi];
      void *rkv_h = NULL, *fkv_h = NULL;
      uint64_t rkv_va = 0, fkv_va = 0;
      assert(mf_vk_direct_alloc_host_cached(kv_b, &rkv_h, &rkv_va) == 0);
      assert(mf_vk_direct_alloc_host_cached(kv_b, &fkv_h, &fkv_va) == 0);
      memset(rkv_h, 0x5A, kv_b);
      memset(fkv_h, 0x5A, kv_b);

      mf_compute_kv_rows_request sreq;
      memset(&sreq, 0, sizeof(sreq));
      sreq.dst = rkv_va;
      sreq.src = ref_va;
      sreq.indices = idx_va;
      sreq.dst_stride = strides[qi];
      sreq.src_stride = (uint64_t)cols * sizeof(float);
      sreq.columns = cols;
      sreq.rows = n_toks;
      sreq.dst_rows = dst_rows;
      sreq.pad = qflags[qi];
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_DIRECT_KV, &sreq, sizeof(sreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);

      mf_compute_rope_gemm_f32_request kreq = freq;
      kreq.rope.src = x16_va;
      kreq.dst = fkv_va;
      kreq.kv_indices = idx_va;
      kreq.kv_dst_stride = strides[qi];
      kreq.kv_columns = cols;
      kreq.kv_dst_rows = dst_rows;
      kreq.flags = qflags[qi] | 128U; /* src_f16 -> KV Q8_0/Q4_0 */
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &kreq, sizeof(kreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());

      char lbl[128];
      snprintf(lbl, sizeof(lbl), "Wave32 RoPE+FWHT128_KV F16->%s", fnames[qi]);
      verify_kv_wmma_buffer(qi + 1U, rkv_h, fkv_h, idxs, n_toks, dst_rows, strides[qi], cols,
                            0x5AU, lbl);
      (void)mf_vk_direct_free(fkv_h, kv_b);
      (void)mf_vk_direct_free(rkv_h, kv_b);
    }

    (void)mf_vk_direct_free(idx_h, idx_b);
    (void)mf_vk_direct_free(pos_h, pos_b);
    (void)mf_vk_direct_free(inp_h, x32_b);
    (void)mf_vk_direct_free(o16_h, x16_b);
    (void)mf_vk_direct_free(o32_h, x32_b);
    (void)mf_vk_direct_free(ref_h, x32_b);
    (void)mf_vk_direct_free(r_h, x32_b);
    (void)mf_vk_direct_free(x16_h, x16_b);
    (void)mf_vk_direct_free(x32_h, x32_b);
  }

  /* 4. Attention CoopMat store_output_fwht64 (n_q=64, F32 & F16) + Split-KV Combine FWHT64/128 (n_q=1) */
  {
    const uint32_t n_head = 8U, n_head_kv = 2U, dv = 128U, n_kv = 2624U;
    const size_t k_b = (size_t)n_head_kv * n_kv * dv * sizeof(uint16_t);
    const size_t q64_b = (size_t)256U * n_head * dv * sizeof(float);
    const size_t o64_f16_b = (size_t)256U * n_head * dv * sizeof(uint16_t);
    void *q_h = NULL, *k_h = NULL, *v_h = NULL, *oref_h = NULL, *of32_h = NULL, *of16_h = NULL;
    uint64_t q_va = 0, k_va = 0, v_va = 0, oref_va = 0, of32_va = 0, of16_va = 0;
    assert(mf_vk_direct_alloc_host_cached(q64_b, &q_h, &q_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(k_b, &k_h, &k_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(k_b, &v_h, &v_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(q64_b, &oref_h, &oref_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(q64_b, &of32_h, &of32_va) == 0);
    assert(mf_vk_direct_alloc_host_cached(o64_f16_b, &of16_h, &of16_va) == 0);
    float* qf = (float*)q_h;
    uint16_t* kh = (uint16_t*)k_h;
    uint16_t* vh = (uint16_t*)v_h;
    for (size_t i = 0U; i < 256U * n_head * dv; ++i) qf[i] = sinf(0.017f * (float)(i + 1U)) * 0.4f;
    for (size_t i = 0U; i < (size_t)n_head_kv * n_kv * dv; ++i) {
      kh[i] = test_f32_to_f16(cosf(0.023f * (float)(i + 3U)) * 0.35f);
      vh[i] = test_f32_to_f16(sinf(0.031f * (float)(i + 7U)) * 0.5f);
    }

    const uint32_t test_nqs[6] = {64U, 256U, 1U, 1U, 1U, 1U};
    const uint32_t test_nkvs[6] = {1024U, 2624U, 1024U, 1024U, 64U, 64U};
    const uint32_t test_hds[6] = {64U, 64U, 64U, 128U, 64U, 128U};
    const uint64_t test_hvas[6] = {h64_va, h64_va, h64_va, h128_va, h64_va, h128_va};
    for (uint32_t ti = 0U; ti < 6U; ++ti) {
      const uint32_t nq = test_nqs[ti];
      const uint32_t tkv = test_nkvs[ti];
      const uint32_t hd = test_hds[ti];
      mf_compute_attention_request areq;
      memset(&areq, 0, sizeof(areq));
      areq.out = oref_va;
      areq.q = q_va;
      areq.k = k_va;
      areq.v = v_va;
      areq.n_kv = tkv;
      areq.n_head = n_head;
      areq.n_head_kv = n_head_kv;
      areq.n_q = nq;
      areq.dv = dv;
      areq.scale = 1.0f / sqrtf((float)dv);
      areq.q_st_h = dv;
      areq.q_st_t = n_head * dv;
      areq.kv_st_k = dv;
      areq.kv_st_g = tkv * dv;
      areq.out_st_h = dv;
      areq.out_st_t = n_head * dv;
      areq.mask_pass = 16U; /* causal */
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &areq, sizeof(areq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);

      mf_compute_attention_hadamard_request hreq;
      memset(&hreq, 0, sizeof(hreq));
      hreq.batch.base = areq;
      hreq.batch.base.out = of32_va;
      hreq.batch.n_streams = 1U;
      hreq.had_addr = test_hvas[ti];
      hreq.had_dim = hd;
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq, sizeof(hreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);

      hreq.batch.base.out = of16_va;
      hreq.batch.base.mask_pass = 16U | 2U; /* causal + out_f16 */
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &hreq, sizeof(hreq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());

      const float* oref = (const float*)oref_h;
      const float* of32 = (const float*)of32_h;
      const uint16_t* of16 = (const uint16_t*)of16_h;
      double w32 = 0.0, w16 = 0.0;
      double ref_blk[128];
      const double sc_hd = 1.0 / sqrt((double)hd);
      const uint32_t total_blks = (nq * n_head * dv) / hd;
      for (uint32_t bi = 0U; bi < total_blks; ++bi) {
        cpu_fwht_f64(oref + (size_t)bi * hd, ref_blk, hd, sc_hd);
        for (uint32_t c = 0U; c < hd; ++c) {
          const size_t idx = (size_t)bi * hd + c;
          const double e32 = fabs((double)of32[idx] - ref_blk[c]);
          const double e16 = fabs((double)test_f16_to_f32(of16[idx]) - ref_blk[c]);
          if (e32 > w32) w32 = e32;
          if (e16 > w16) w16 = e16;
        }
      }
      printf("Wave32 Attention+%s FWHT%u Parity (n_q=%u n_kv=%u): f32=%.3e f16=%.3e (PASS)\n",
             (nq >= 256U) ? "CoopMat128"
                          : ((nq == 64U) ? "CoopMat" : ((tkv >= 512U) ? "Combine" : "SinglePass")),
             hd, nq, tkv, w32, w16);
      fflush(stdout);
      assert(w32 < 1e-4);
      assert(w16 < 2e-3);
    }

    /* 5. UniGraph capture step_params rollback test:
     *    Declining a speculative non-Sylvester had_addr dispatch on single-pass GQA128 must
     *    roll back g_tls_capture_attn_idx so subsequent unfused retries stay aligned with
     *    step_params slots [0, 1] across dynamic n_kv replay (64 -> 96)! */
    if (mf_vk_graph_capture_supported()) {
      void* bad_had_h = NULL;
      uint64_t bad_had_va = 0;
      assert(mf_vk_direct_alloc_host_cached(64U * 64U * sizeof(float), &bad_had_h, &bad_had_va) == 0);
      float* bh = (float*)bad_had_h;
      for (uint32_t i = 0U; i < 64U * 64U; ++i) bh[i] = 0.25f * sinf(0.13f * (float)(i + 1U));

      const size_t one_o_b = (size_t)n_head * dv * sizeof(float);
      mf_compute_attention_request areq;
      memset(&areq, 0, sizeof(areq));
      areq.q = q_va;
      areq.k = k_va;
      areq.v = v_va;
      areq.n_kv = 64U;
      areq.n_head = n_head;
      areq.n_head_kv = n_head_kv;
      areq.n_q = 1U;
      areq.dv = dv;
      areq.scale = 1.0f / sqrtf((float)dv);
      areq.q_st_h = dv;
      areq.q_st_t = n_head * dv;
      areq.kv_st_k = dv;
      areq.kv_st_g = 256U * dv;
      areq.out_st_h = dv;
      areq.out_st_t = n_head * dv;
      areq.mask_pass = 16U;

      const uint32_t cap_nkv[2] = {64U, 64U};
      const uint32_t cap_mst[2] = {0U, 0U};
      assert(mf_vk_step_params_update(cap_nkv, cap_mst, 2U));
      assert(mf_vk_graph_begin_capture(0U));
      for (uint32_t ly = 0U; ly < 2U; ++ly) {
        areq.out = of32_va + (uint64_t)ly * one_o_b;
        mf_compute_attention_hadamard_request bad_hreq;
        memset(&bad_hreq, 0, sizeof(bad_hreq));
        bad_hreq.batch.base = areq;
        bad_hreq.batch.n_streams = 1U;
        bad_hreq.had_addr = bad_had_va;
        bad_hreq.had_dim = 64U;
        assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &bad_hreq, sizeof(bad_hreq), NULL, 0U) !=
               MF_BACKEND_SUCCESS);
        assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &areq, sizeof(areq), NULL, 0U) ==
               MF_BACKEND_SUCCESS);
      }
      const uint64_t cap_graph = mf_vk_graph_end_capture(true);
      assert(cap_graph != 0U);

      /* Replay captured graph at dynamic n_kv = 96 and verify BOTH layer 0 and layer 1! */
      const uint32_t rep_nkv[2] = {96U, 96U};
      assert(mf_vk_step_params_update(rep_nkv, cap_mst, 2U));
      memset(of32_h, 0, 2U * one_o_b);
      assert(mf_vk_graph_replay(cap_graph, true));
      assert(mf_vk_queue_flush());

      areq.out = oref_va;
      areq.n_kv = 96U;
      assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &areq, sizeof(areq), NULL, 0U) ==
             MF_BACKEND_SUCCESS);
      assert(mf_vk_queue_flush());

      const float* ref96 = (const float*)oref_h;
      const float* cap96_l0 = (const float*)of32_h;
      const float* cap96_l1 = cap96_l0 + n_head * dv;
      double w_l0 = 0.0, w_l1 = 0.0;
      for (uint32_t i = 0U; i < n_head * dv; ++i) {
        const double e0 = fabs((double)cap96_l0[i] - (double)ref96[i]);
        const double e1 = fabs((double)cap96_l1[i] - (double)ref96[i]);
        if (e0 > w_l0) w_l0 = e0;
        if (e1 > w_l1) w_l1 = e1;
      }
      printf("UniGraph Capture step_params Rollback Parity (2 layers, n_kv 64->96): l0=%.3e l1=%.3e (PASS)\n",
             w_l0, w_l1);
      fflush(stdout);
      assert(w_l0 < 1e-4);
      assert(w_l1 < 1e-4);
      mf_vk_graph_destroy(cap_graph);
      (void)mf_vk_direct_free(bad_had_h, 64U * 64U * sizeof(float));
    }

    (void)mf_vk_direct_free(of16_h, o64_f16_b);
    (void)mf_vk_direct_free(of32_h, q64_b);
    (void)mf_vk_direct_free(oref_h, q64_b);
    (void)mf_vk_direct_free(v_h, k_b);
    (void)mf_vk_direct_free(k_h, k_b);
    (void)mf_vk_direct_free(q_h, q64_b);
  }

  (void)mf_vk_direct_free(h128_host, 128U * 128U * sizeof(float));
  (void)mf_vk_direct_free(h64_host, 64U * 64U * sizeof(float));
}

static void run_gpu_draft_q50_k896_gqa64_parity_test(void) {
  mf_compute_context ctx = mf_vk_direct_context();
  const uint64_t gen = mf_vk_direct_generation();

  /* 1. GET_ROWS Q5_0 (src_fmt == 6u, hidden = 896 = 28 blocks of 32, 22 B/block) */
  {
    const uint32_t cols = 896U;
    const uint32_t n_blk = cols / 32U;
    const uint32_t src_rows = 32U;
    const uint32_t rows = 12U;
    const uint64_t src_stride = (uint64_t)n_blk * 22ULL;
    const size_t src_b = (size_t)src_rows * (size_t)src_stride;
    const size_t idx_b = (size_t)rows * sizeof(int32_t);
    const size_t dst_b = (size_t)rows * (size_t)cols * sizeof(float);
    void *src_h = NULL, *idx_h = NULL, *dst_h = NULL;
    uint64_t src_v = 0, idx_v = 0, dst_v = 0;
    assert(mf_vk_direct_alloc_host_cached(src_b, &src_h, &src_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(idx_b, &idx_h, &idx_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(dst_b, &dst_h, &dst_v) == 0);

    uint8_t* sb = (uint8_t*)src_h;
    for (uint32_t r = 0U; r < src_rows; ++r) {
      for (uint32_t b = 0U; b < n_blk; ++b) {
        uint8_t* blk = sb + (size_t)r * (size_t)src_stride + (size_t)b * 22U;
        const uint16_t d16 = test_f32_to_f16(0.03f + 0.007f * (float)((r * 7U + b) % 13U));
        blk[0] = (uint8_t)(d16 & 0xFFU);
        blk[1] = (uint8_t)(d16 >> 8U);
        const uint32_t qh = (r * 0x9E3779B9U) ^ (b * 0x85EBCA6BU) ^ 0xA55A3CC3U;
        memcpy(blk + 2U, &qh, 4U);
        for (uint32_t j = 0U; j < 16U; ++j) {
          blk[6U + j] = (uint8_t)((r * 31U + b * 17U + j * 13U + 5U) & 0xFFU);
        }
      }
    }
    int32_t* idxs = (int32_t*)idx_h;
    for (uint32_t r = 0U; r < rows; ++r) {
      idxs[r] = (int32_t)((r * 5U + 3U) % src_rows);
    }

    mf_compute_get_rows_request greq;
    memset(&greq, 0, sizeof(greq));
    greq.dst = dst_v;
    greq.src = src_v;
    greq.indices = idx_v;
    greq.columns = cols;
    greq.rows = rows;
    greq.src_rows = src_rows;
    greq.flags = 6U << 1U; /* src_fmt = 6 (Q5_0 -> F32) */
    greq.src_stride = src_stride;
    greq.dst_stride = (uint64_t)cols * sizeof(float);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_DIRECT_KV, &greq, sizeof(greq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    const float* got = (const float*)dst_h;
    double worst = 0.0;
    for (uint32_t r = 0U; r < rows; ++r) {
      const uint8_t* row_p = sb + (size_t)idxs[r] * (size_t)src_stride;
      for (uint32_t b = 0U; b < n_blk; ++b) {
        const uint8_t* blk = row_p + (size_t)b * 22U;
        const uint16_t d16 = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8U);
        const float d = test_f16_to_f32(d16);
        uint32_t qh = 0U;
        memcpy(&qh, blk + 2U, 4U);
        for (uint32_t j = 0U; j < 16U; ++j) {
          const uint8_t qbyte = blk[6U + j];
          const int x0 = (int)((qbyte & 0x0FU) | (((qh >> j) & 1U) << 4U)) - 16;
          const int x1 = (int)((qbyte >> 4U) | (((qh >> (j + 16U)) & 1U) << 4U)) - 16;
          const float r0 = d * (float)x0;
          const float r1 = d * (float)x1;
          const double e0 = fabs((double)got[(size_t)r * cols + b * 32U + j] - (double)r0);
          const double e1 = fabs((double)got[(size_t)r * cols + b * 32U + j + 16U] - (double)r1);
          if (e0 > worst) worst = e0;
          if (e1 > worst) worst = e1;
        }
      }
    }
    printf("GET_ROWS Q5_0 Parity (rows=%u, cols=%u): worst=%.3e (PASS)\n", rows, cols, worst);
    fflush(stdout);
    assert(worst < 1e-6);

    (void)mf_vk_direct_free(dst_h, dst_b);
    (void)mf_vk_direct_free(idx_h, idx_b);
    (void)mf_vk_direct_free(src_h, src_b);
  }

  /* 2. K % 64 W4A16 GEMV + WG64 (K=896, N=896, M=1 standalone & fused res+RMSNorm) */
  {
    const uint32_t n = 896U;
    const uint32_t k = 896U;
    const size_t pb = (size_t)(k / 8U) * n * sizeof(uint32_t);
    const size_t sb = (size_t)(k / 32U) * n * sizeof(uint16_t);
    const size_t ab = (size_t)k * sizeof(float);
    const size_t ob = (size_t)n * sizeof(float);
    void *b_h = NULL, *s_h = NULL, *a_h = NULL, *rin_h = NULL, *gm_h = NULL;
    void *mm_h = NULL, *rout_h = NULL, *norm_h = NULL;
    uint64_t b_v = 0, s_v = 0, a_v = 0, rin_v = 0, gm_v = 0, mm_v = 0, rout_v = 0, norm_v = 0;
    assert(mf_vk_direct_alloc_host_cached(pb, &b_h, &b_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(sb, &s_h, &s_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(ab, &a_h, &a_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(ob, &rin_h, &rin_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(ob, &gm_h, &gm_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(ob, &mm_h, &mm_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(ob, &rout_h, &rout_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(ob, &norm_h, &norm_v) == 0);

    uint32_t* pw = (uint32_t*)b_h;
    uint16_t* ps = (uint16_t*)s_h;
    float* af = (float*)a_h;
    float* rin = (float*)rin_h;
    float* gm = (float*)gm_h;
    for (size_t i = 0U; i < pb / sizeof(uint32_t); ++i) {
      pw[i] = (uint32_t)((i * 2246822519U + 97U) ^ 0x5A3C96A5U);
    }
    for (size_t i = 0U; i < sb / sizeof(uint16_t); ++i) {
      ps[i] = test_f32_to_f16(0.03f + 0.008f * (float)(i % 9U));
    }
    for (uint32_t i = 0U; i < k; ++i) af[i] = sinf(0.041f * (float)(i + 1U)) * 0.45f;
    for (uint32_t i = 0U; i < n; ++i) {
      rin[i] = cosf(0.023f * (float)(i + 2U)) * 0.3f;
      gm[i] = 0.9f + 0.2f * sinf(0.017f * (float)i);
    }

    mf_compute_weight w;
    memset(&w, 0, sizeof(w));
    w.packed_va = b_v;
    w.scales_va = s_v;
    w.k = k;
    w.n = n;
    w.w4 = true;
    w.generation = gen;

    mf_compute_fused_matmul mreq;
    memset(&mreq, 0, sizeof(mreq));
    mreq.request.weight = &w;
    mreq.request.m = 1U;
    mreq.request.activation_va = a_v;
    mreq.request.output_va = mm_v;
    mreq.request.output_cpu = mm_h;
    mreq.request.output_row_stride = ob;
    mreq.input_version = 89601ULL;

    mf_compute_matmul_residual_norm_request rreq;
    memset(&rreq, 0, sizeof(rreq));
    rreq.request.weight = &w;
    rreq.request.m = 1U;
    rreq.request.activation_va = a_v;
    rreq.request.output_va = rout_v;
    rreq.request.output_cpu = rout_h;
    rreq.request.output_row_stride = ob;
    rreq.residual_in = rin_v;
    rreq.residual_out = rout_v;
    rreq.gamma = gm_v;
    rreq.norm_out = norm_v;
    rreq.eps = 1e-6f;
    rreq.input_version = 89602ULL;

    mf_compute_matmul_result mres;
    mf_vk_queue_set_graph_async(true);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &mreq, sizeof(mreq), &mres, sizeof(mres)) ==
           MF_BACKEND_SUCCESS);
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_GEMM, &rreq, sizeof(rreq), &mres, sizeof(mres)) ==
           MF_BACKEND_SUCCESS);
    mf_vk_queue_set_graph_async(false);
    assert(mf_vk_queue_flush());

    double ref_res[896];
    double ss = 0.0, w_mm = 0.0, w_res = 0.0, w_norm = 0.0;
    const float* got_mm = (const float*)mm_h;
    const float* got_res = (const float*)rout_h;
    const float* got_norm = (const float*)norm_h;
    for (uint32_t col = 0U; col < n; ++col) {
      double acc = 0.0;
      for (uint32_t g = 0U; g < k / 32U; ++g) {
        const double sc = (double)test_f16_to_f32(ps[g * n + col]);
        double gacc = 0.0;
        for (uint32_t j = 0U; j < 4U; ++j) {
          const uint32_t word = pw[(g * 4U + j) * n + col];
          for (uint32_t q = 0U; q < 4U; ++q) {
            const uint32_t sh = q << 2U;
            const int q0 = (int)((word >> sh) & 0xFU) - 8;
            const int q1 = (int)((word >> (sh + 16U)) & 0xFU) - 8;
            const double a0 = (double)test_f16_to_f32(test_f32_to_f16(af[g * 32U + j * 8U + q * 2U + 0U]));
            const double a1 = (double)test_f16_to_f32(test_f32_to_f16(af[g * 32U + j * 8U + q * 2U + 1U]));
            gacc += a0 * (double)q0 + a1 * (double)q1;
          }
        }
        acc += gacc * sc;
      }
      const double em = fabs((double)got_mm[col] - acc);
      if (em > w_mm) w_mm = em;
      ref_res[col] = acc + (double)rin[col];
      const double er = fabs((double)got_res[col] - ref_res[col]);
      if (er > w_res) w_res = er;
      ss += ref_res[col] * ref_res[col];
    }
    const double inv_rms = 1.0 / sqrt(ss / (double)n + 1e-6);
    for (uint32_t col = 0U; col < n; ++col) {
      const double rn = ref_res[col] * inv_rms * (double)gm[col];
      const double en = fabs((double)got_norm[col] - rn);
      if (en > w_norm) w_norm = en;
    }
    printf("W4A16 K%%64 WG64 Parity (K=%u, N=%u): mm=%.3e res=%.3e norm=%.3e (PASS)\n",
           k, n, w_mm, w_res, w_norm);
    fflush(stdout);
    assert(w_mm < 5e-3);
    assert(w_res < 5e-3);
    assert(w_norm < 5e-3);

    (void)mf_vk_direct_free(norm_h, ob);
    (void)mf_vk_direct_free(rout_h, ob);
    (void)mf_vk_direct_free(mm_h, ob);
    (void)mf_vk_direct_free(gm_h, ob);
    (void)mf_vk_direct_free(rin_h, ob);
    (void)mf_vk_direct_free(a_h, ab);
    (void)mf_vk_direct_free(s_h, sb);
    (void)mf_vk_direct_free(b_h, pb);
  }

  /* 3. SH_FLASH_ATTN_GQA64 (dv=64, n_head=14, n_head_kv=2, n_kv=128, n_q=4): F16 & Split Q8_0/Q4_0 */
  {
    const uint32_t dv = 64U;
    const uint32_t n_head = 14U;
    const uint32_t n_head_kv = 2U;
    const uint32_t group = n_head / n_head_kv;
    const uint32_t n_kv = 128U;
    const uint32_t n_q = 4U;
    const float scale = 1.0f / sqrtf((float)dv);

    const size_t q_b = (size_t)n_q * n_head * dv * sizeof(float);
    const size_t kv_f16_b = (size_t)n_kv * n_head_kv * dv * sizeof(uint16_t);
    const size_t k_q8_row = (size_t)n_head_kv * 68U; /* 2 blocks * 34 B per head */
    const size_t v_q4_row = (size_t)n_head_kv * 36U; /* 2 blocks * 18 B per head */
    const size_t k_q8_b = (size_t)n_kv * k_q8_row;
    const size_t v_q4_b = (size_t)n_kv * v_q4_row;
    const size_t o_f32_b = (size_t)n_q * n_head * dv * sizeof(float);
    const size_t o_f16_b = (size_t)n_q * n_head * dv * sizeof(uint16_t);

    void *q_h = NULL, *kf_h = NULL, *vf_h = NULL, *kq8_h = NULL, *vq4_h = NULL;
    void *of32_h = NULL, *of16_h = NULL, *oq_h = NULL;
    uint64_t q_v = 0, kf_v = 0, vf_v = 0, kq8_v = 0, vq4_v = 0, of32_v = 0, of16_v = 0, oq_v = 0;
    assert(mf_vk_direct_alloc_host_cached(q_b, &q_h, &q_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(kv_f16_b, &kf_h, &kf_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(kv_f16_b, &vf_h, &vf_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(k_q8_b, &kq8_h, &kq8_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(v_q4_b, &vq4_h, &vq4_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(o_f32_b, &of32_h, &of32_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(o_f16_b, &of16_h, &of16_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(o_f16_b, &oq_h, &oq_v) == 0);

    float* qf = (float*)q_h;
    uint16_t* kf16 = (uint16_t*)kf_h;
    uint16_t* vf16 = (uint16_t*)vf_h;
    uint8_t* kq8 = (uint8_t*)kq8_h;
    uint8_t* vq4 = (uint8_t*)vq4_h;
    for (uint32_t i = 0U; i < n_q * n_head * dv; ++i) {
      qf[i] = sinf((float)(i * 11U + 5U) * 0.037f) * 0.6f;
    }
    for (uint32_t i = 0U; i < n_kv * n_head_kv * dv; ++i) {
      kf16[i] = test_f32_to_f16(cosf((float)(i * 7U + 1U) * 0.029f) * 0.55f);
      vf16[i] = test_f32_to_f16(sinf((float)(i * 13U + 3U) * 0.023f) * 0.5f);
    }
    /* Populate deterministic Q8_0 K and Q4_0 V blocks (64 elems = 2 blocks per head) */
    for (uint32_t kv = 0U; kv < n_kv; ++kv) {
      for (uint32_t kh = 0U; kh < n_head_kv; ++kh) {
        for (uint32_t b = 0U; b < 2U; ++b) {
          uint8_t* kb = kq8 + (size_t)kv * k_q8_row + (size_t)kh * 68U + (size_t)b * 34U;
          const uint16_t kd = test_f32_to_f16(0.012f + 0.003f * (float)((kv + kh + b) % 5U));
          kb[0] = (uint8_t)(kd & 0xFFU);
          kb[1] = (uint8_t)(kd >> 8U);
          for (uint32_t e = 0U; e < 32U; ++e) {
            const int8_t qv = (int8_t)(((int)((kv * 17U + kh * 29U + b * 13U + e * 7U) % 91U)) - 45);
            kb[2U + e] = (uint8_t)qv;
          }
          uint8_t* vb = vq4 + (size_t)kv * v_q4_row + (size_t)kh * 36U + (size_t)b * 18U;
          const uint16_t vd = test_f32_to_f16(0.06f + 0.01f * (float)((kv * 3U + kh + b) % 5U));
          vb[0] = (uint8_t)(vd & 0xFFU);
          vb[1] = (uint8_t)(vd >> 8U);
          for (uint32_t e = 0U; e < 16U; ++e) {
            const uint8_t lo = (uint8_t)((kv * 5U + kh * 7U + b * 3U + e * 11U) & 0xFU);
            const uint8_t hi = (uint8_t)((kv * 9U + kh * 11U + b * 5U + e * 13U + 3U) & 0xFU);
            vb[2U + e] = (uint8_t)(lo | (hi << 4U));
          }
        }
      }
    }

    mf_compute_attention_request areq;
    memset(&areq, 0, sizeof(areq));
    areq.out = of32_v;
    areq.q = q_v;
    areq.k = kf_v;
    areq.v = vf_v;
    areq.dv = dv;
    areq.n_kv = n_kv;
    areq.n_head = n_head;
    areq.n_head_kv = n_head_kv;
    areq.n_q = n_q;
    areq.scale = scale;
    areq.q_st_t = n_head * dv;
    areq.q_st_h = dv;
    areq.kv_st_k = n_head_kv * dv;
    areq.kv_st_g = dv;
    areq.out_st_h = dv;
    areq.out_st_t = n_head * dv;
    areq.mask_pass = 16U; /* causal, F16 KV, F32 out */
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &areq, sizeof(areq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);

    mf_compute_attention_request areq16 = areq;
    areq16.out = of16_v;
    areq16.mask_pass = 16U | 2U; /* causal, F16 KV, F16 out */
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &areq16, sizeof(areq16), NULL, 0U) ==
           MF_BACKEND_SUCCESS);

    mf_compute_attention_request areqq = areq;
    areqq.out = oq_v;
    areqq.k = kq8_v;
    areqq.v = vq4_v;
    areqq.kv_st_k = n_head_kv; /* split_kv unit = 1 head row (68 B for K Q8_0, 36 B for V Q4_0) */
    areqq.kv_st_g = 1U;
    areqq.mask_pass = 16U | 2U | 4U | 256U | 512U; /* causal + out_f16 + K=Q8_0 + V=Q4_0 + split_kv */
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &areqq, sizeof(areqq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    const float* got32 = (const float*)of32_h;
    const uint16_t* got16 = (const uint16_t*)of16_h;
    const uint16_t* gotq = (const uint16_t*)oq_h;
    double w_f32 = 0.0, w_f16 = 0.0, w_q = 0.0;
    for (uint32_t t = 0U; t < n_q; ++t) {
      const uint32_t eff_kv = (n_kv - n_q) + t + 1U;
      for (uint32_t h = 0U; h < n_head; ++h) {
        const uint32_t kh = h / group;
        const float* qr = qf + ((size_t)t * n_head + h) * dv;
        /* F16 KV reference */
        double sc_f[128], sc_q[128];
        double mx_f = -1e30, mx_q = -1e30;
        for (uint32_t kv = 0U; kv < eff_kv; ++kv) {
          const uint16_t* kr = kf16 + ((size_t)kv * n_head_kv + kh) * dv;
          const uint8_t* kqb = kq8 + (size_t)kv * k_q8_row + (size_t)kh * 68U;
          double df = 0.0, dq = 0.0;
          for (uint32_t d = 0U; d < dv; ++d) {
            df += (double)qr[d] * (double)test_f16_to_f32(kr[d]);
            const uint8_t* blk = kqb + (size_t)(d >> 5U) * 34U;
            const double kd = (double)test_f16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8U));
            dq += (double)qr[d] * (kd * (double)(int8_t)blk[2U + (d & 31U)]);
          }
          sc_f[kv] = df * (double)scale;
          sc_q[kv] = dq * (double)scale;
          if (sc_f[kv] > mx_f) mx_f = sc_f[kv];
          if (sc_q[kv] > mx_q) mx_q = sc_q[kv];
        }
        double sum_f = 0.0, sum_q = 0.0;
        double acc_f[64], acc_q[64];
        memset(acc_f, 0, sizeof(acc_f));
        memset(acc_q, 0, sizeof(acc_q));
        for (uint32_t kv = 0U; kv < eff_kv; ++kv) {
          const double pf = exp(sc_f[kv] - mx_f);
          const double pq = exp(sc_q[kv] - mx_q);
          sum_f += pf;
          sum_q += pq;
          const uint16_t* vr = vf16 + ((size_t)kv * n_head_kv + kh) * dv;
          const uint8_t* vqb = vq4 + (size_t)kv * v_q4_row + (size_t)kh * 36U;
          for (uint32_t d = 0U; d < dv; ++d) {
            acc_f[d] += pf * (double)test_f16_to_f32(vr[d]);
            const uint8_t* blk = vqb + (size_t)(d >> 5U) * 18U;
            const double vd = (double)test_f16_to_f32((uint16_t)blk[0] | ((uint16_t)blk[1] << 8U));
            const uint32_t sub = d & 31U;
            const uint8_t bv = blk[2U + (sub & 15U)];
            const int qi = (int)((sub < 16U) ? (bv & 15U) : (bv >> 4U)) - 8;
            acc_q[d] += pq * (vd * (double)qi);
          }
        }
        const size_t base = ((size_t)t * n_head + h) * dv;
        for (uint32_t d = 0U; d < dv; ++d) {
          const double rf = acc_f[d] / sum_f;
          const double rq = acc_q[d] / sum_q;
          const double ef32 = fabs((double)got32[base + d] - rf);
          const double ef16 = fabs((double)test_f16_to_f32(got16[base + d]) - rf);
          const double eq = fabs((double)test_f16_to_f32(gotq[base + d]) - rq);
          if (ef32 > w_f32) w_f32 = ef32;
          if (ef16 > w_f16) w_f16 = ef16;
          if (eq > w_q) w_q = eq;
        }
      }
    }
    printf("SH_FLASH_ATTN_GQA64 Parity (dv=64, H=14/2, KV=128): f16_out32=%.3e f16_out16=%.3e split_q8k_q4v=%.3e (PASS)\n",
           w_f32, w_f16, w_q);
    fflush(stdout);
    assert(w_f32 < 2e-3);
    assert(w_f16 < 3e-3);
    assert(w_q < 3e-3);

    (void)mf_vk_direct_free(oq_h, o_f16_b);
    (void)mf_vk_direct_free(of16_h, o_f16_b);
    (void)mf_vk_direct_free(of32_h, o_f32_b);
    (void)mf_vk_direct_free(vq4_h, v_q4_b);
    (void)mf_vk_direct_free(kq8_h, k_q8_b);
    (void)mf_vk_direct_free(vf_h, kv_f16_b);
    (void)mf_vk_direct_free(kf_h, kv_f16_b);
    (void)mf_vk_direct_free(q_h, q_b);
  }
}

static void run_gpu_128k_yarn_and_topk2048_parity_test(void) {
  mf_compute_context ctx = mf_vk_direct_context();

  /* 1. 4x YaRN Cody-Waite Parity across full 128K range (pos = 0..131071) */
  {
    const uint32_t n_tokens = 6U;
    const uint32_t n_head = 4U;
    const uint32_t head_dim = 128U;
    const uint32_t pairs = head_dim / 2U;
    const uint32_t rows = n_tokens * n_head;
    const int n_ctx_orig = 32768;
    const float freq_base = 1000000.0f;
    const float freq_scale = 0.25f; /* 4x YaRN: 32K -> 128K */
    const float ext_factor = 1.0f;
    const float beta_fast = 32.0f;
    const float beta_slow = 1.0f;
    const float mscale = 1.0f + 0.1f * logf(1.0f / freq_scale);
    float corr_low = floorf(yarn_corr_dim_ref((int)head_dim, n_ctx_orig, beta_fast, freq_base));
    float corr_high = ceilf(yarn_corr_dim_ref((int)head_dim, n_ctx_orig, beta_slow, freq_base));
    if (corr_low < 0.0f) corr_low = 0.0f;
    if (corr_high > (float)(head_dim - 1U)) corr_high = (float)(head_dim - 1U);

    void *src_h = NULL, *dst_h = NULL, *pos_h = NULL;
    uint64_t src_v = 0ULL, dst_v = 0ULL, pos_v = 0ULL;
    const size_t x_b = (size_t)rows * head_dim * sizeof(float);
    assert(mf_vk_direct_alloc_host_cached(x_b, &src_h, &src_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(x_b, &dst_h, &dst_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(4096U, &pos_h, &pos_v) == 0);

    float* x = (float*)src_h;
    float* y = (float*)dst_h;
    int32_t* pos = (int32_t*)pos_h;
    const int32_t test_pos[6] = {0, 32767, 65535, 98303, 114688, 131071};
    for (uint32_t t = 0U; t < n_tokens; ++t) pos[t] = test_pos[t];
    for (uint32_t i = 0U; i < rows * head_dim; ++i) {
      x[i] = sinf((float)i * 0.113f) * 0.8f + cosf((float)i * 0.047f) * 0.25f;
      y[i] = 0.0f;
    }

    mf_compute_rope_yarn_request yreq;
    memset(&yreq, 0, sizeof(yreq));
    yreq.base.dst = dst_v;
    yreq.base.src = src_v;
    yreq.base.rows = rows;
    yreq.base.n_head = n_head;
    yreq.base.head_dim = head_dim;
    yreq.base.n_dims = head_dim;
    yreq.base.n_tokens = n_tokens;
    yreq.base.positions = pos;
    yreq.base.positions_va = pos_v;
    yreq.base.freq_base = freq_base;
    yreq.base.freq_scale = freq_scale;
    yreq.base.attn_factor = mscale;
    yreq.ext_factor = ext_factor;
    yreq.corr_low = corr_low;
    yreq.corr_high = corr_high;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ROPE, &yreq, sizeof(yreq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    const float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
    double worst = 0.0;
    for (uint32_t t = 0U; t < n_tokens; ++t) {
      float theta = (float)pos[t];
      for (uint32_t p = 0U; p < pairs; ++p) {
        const double ti = (double)freq_scale * (double)theta;
        const double yd = ((double)p - (double)corr_low) /
                          fmax(0.001, (double)corr_high - (double)corr_low);
        const double rm = (1.0 - fmin(1.0, fmax(0.0, yd))) * (double)ext_factor;
        const double ang = ti * (1.0 - rm) + (double)theta * rm;
        const double cs = cos(ang) * (double)mscale;
        const double sn = sin(ang) * (double)mscale;
        for (uint32_t h = 0U; h < n_head; ++h) {
          const size_t base = ((size_t)t * n_head + h) * head_dim;
          const double x0 = (double)x[base + p];
          const double x1 = (double)x[base + p + pairs];
          const double r0 = x0 * cs - x1 * sn;
          const double r1 = x0 * sn + x1 * cs;
          const double e0 = fabs((double)y[base + p] - r0);
          const double e1 = fabs((double)y[base + p + pairs] - r1);
          if (e0 > worst) worst = e0;
          if (e1 > worst) worst = e1;
        }
        theta *= theta_scale;
      }
    }
    printf("GPU-Native 128K 4x YaRN RoPE Parity (pos=0..131071): worst_err=%.3e (PASS)\n", worst);
    fflush(stdout);
    assert(worst < 1e-4);

    (void)mf_vk_direct_free(pos_h, 4096U);
    (void)mf_vk_direct_free(dst_h, x_b);
    (void)mf_vk_direct_free(src_h, x_b);
  }

  /* 2. Full 128K (n_kv=131072, 2048 pages) SH_KV_SPARSE_SCORE_TOPK_2048 + Split Q8_0/Q4_0 WMMA
   *    Planted needle at page 1537 (token 98368 > 65536) verified across cold + warm FAST_FP pass. */
  {
    const uint32_t dv = 128U;
    const uint32_t n_head = 28U;
    const uint32_t n_head_kv = 4U;
    const uint32_t n_kv = 131072U;
    const uint32_t needle_page = 1537U;
    const uint32_t needle_tok0 = needle_page * 64U;
    const size_t q_b = (size_t)n_head * dv * sizeof(float);
    const size_t k_row_b = (size_t)n_head_kv * 136U;
    const size_t v_row_b = (size_t)n_head_kv * 72U;
    const size_t k_b = (size_t)n_kv * k_row_b;
    const size_t v_b = (size_t)n_kv * v_row_b;

    void *q_h = NULL, *k_h = NULL, *v_h = NULL, *o1_h = NULL, *o2_h = NULL;
    uint64_t q_v = 0ULL, k_v = 0ULL, v_v = 0ULL, o1_v = 0ULL, o2_v = 0ULL;
    assert(mf_vk_direct_alloc_host_cached(q_b, &q_h, &q_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(k_b, &k_h, &k_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(v_b, &v_h, &v_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(q_b, &o1_h, &o1_v) == 0);
    assert(mf_vk_direct_alloc_host_cached(q_b, &o2_h, &o2_v) == 0);

    memset(k_h, 0, k_b);
    memset(v_h, 0, v_b);
    float* qf = (float*)q_h;
    for (uint32_t h = 0U; h < n_head; ++h) {
      for (uint32_t d = 0U; d < dv; ++d) {
        qf[(size_t)h * dv + d] = ((d & 3U) == 0U) ? 1.5f : 0.0f;
      }
    }
    /* Plant sharp matching Q8_0 K and distinct Q4_0 V at needle_page (all 64 tokens). */
    const uint16_t k_d16 = test_f32_to_f16(0.25f);
    const uint16_t v_d16 = test_f32_to_f16(0.125f);
    uint8_t* kq = (uint8_t*)k_h;
    uint8_t* vq = (uint8_t*)v_h;
    for (uint32_t t = 0U; t < 64U; ++t) {
      const uint32_t tok = needle_tok0 + t;
      for (uint32_t kh = 0U; kh < n_head_kv; ++kh) {
        for (uint32_t b = 0U; b < 4U; ++b) {
          uint8_t* kb = kq + (size_t)tok * k_row_b + (size_t)kh * 136U + (size_t)b * 34U;
          kb[0] = (uint8_t)(k_d16 & 0xFFU);
          kb[1] = (uint8_t)(k_d16 >> 8U);
          for (uint32_t e = 0U; e < 32U; ++e) {
            kb[2U + e] = (uint8_t)((e & 3U) == 0U ? (int8_t)64 : (int8_t)0);
          }
          uint8_t* vb = vq + (size_t)tok * v_row_b + (size_t)kh * 72U + (size_t)b * 18U;
          vb[0] = (uint8_t)(v_d16 & 0xFFU);
          vb[1] = (uint8_t)(v_d16 >> 8U);
          /* lo nibble (elems 0..15): +7 -> +0.875; hi nibble (elems 16..31): -5 -> -0.625 */
          for (uint32_t e = 0U; e < 16U; ++e) {
            vb[2U + e] = (uint8_t)((15U) | (3U << 4U));
          }
        }
      }
    }

    mf_compute_attention_request areq;
    memset(&areq, 0, sizeof(areq));
    areq.out = o1_v;
    areq.q = q_v;
    areq.k = k_v;
    areq.v = v_v;
    areq.dv = dv;
    areq.n_kv = n_kv;
    areq.n_head = n_head;
    areq.n_head_kv = n_head_kv;
    areq.n_q = 1U;
    areq.scale = 1.0f / sqrtf((float)dv);
    areq.q_st_t = n_head * dv;
    areq.q_st_h = dv;
    areq.kv_st_k = n_head_kv;
    areq.kv_st_g = 1U;
    areq.out_st_h = dv;
    areq.out_st_t = n_head * dv;
    areq.mask_pass = 16U | 4U | 256U | 512U; /* causal + K=Q8_0 + V=Q4_0 + split_kv */

    /* Pass 1 (cold landmark build + SH_KV_SPARSE_SCORE_TOPK_2048) */
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &areq, sizeof(areq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    /* Pass 2 (warm FAST_FP + SH_KV_SPARSE_SCORE_TOPK_2048) */
    areq.out = o2_v;
    assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ATTENTION, &areq, sizeof(areq), NULL, 0U) ==
           MF_BACKEND_SUCCESS);
    assert(mf_vk_queue_flush());

    const float* g1 = (const float*)o1_h;
    const float* g2 = (const float*)o2_h;
    double w1 = 0.0, w2 = 0.0, wdiff = 0.0;
    for (uint32_t h = 0U; h < n_head; ++h) {
      for (uint32_t d = 0U; d < dv; ++d) {
        const double want = ((d & 31U) < 16U) ? 0.875 : -0.625;
        const size_t idx = (size_t)h * dv + d;
        const double e1 = fabs((double)g1[idx] - want);
        const double e2 = fabs((double)g2[idx] - want);
        const double ed = fabs((double)g1[idx] - (double)g2[idx]);
        if (e1 > w1) w1 = e1;
        if (e2 > w2) w2 = e2;
        if (ed > wdiff) wdiff = ed;
      }
    }
    printf("128K SH_KV_SPARSE_SCORE_TOPK_2048 Needle Recovery (n_kv=131072, page=1537): cold=%.3e warm=%.3e diff=%.3e (PASS)\n",
           w1, w2, wdiff);
    fflush(stdout);
    assert(w1 < 1e-3);
    assert(w2 < 1e-3);
    assert(wdiff < 1e-6);

    (void)mf_vk_direct_free(o2_h, q_b);
    (void)mf_vk_direct_free(o1_h, q_b);
    (void)mf_vk_direct_free(v_h, v_b);
    (void)mf_vk_direct_free(k_h, k_b);
    (void)mf_vk_direct_free(q_h, q_b);
  }
}

int main(void) {
  setenv("METAFLUX_NVME_SPARSE_EXEC", "1", 0);
  setenv("METAFLUX_NVME_SPARSE_MIN_CTX", "2048", 0);
  setenv("METAFLUX_NVME_SPARSE_TOPK", "8", 0);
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
  run_gpu_w4_qkv_parity_test();
  run_gpu_w4_m1_wg64_parity_test();
  run_gpu_draft_q50_k896_gqa64_parity_test();
  run_gpu_128k_yarn_and_topk2048_parity_test();
  run_gpu_w4_rows_wg128_parity_test();
  run_gpu_small_f32_tiled64_parity_test();
  run_gpu_small_f32_matmul_kv_parity_test();
  run_gpu_rope_small_f32_matmul_parity_test();
  run_gpu_sylvester_fwht_parity_test();
  run_gpu_quant_coopmat_flash_attn_parity_test();
  run_gpu_sparse_multiquery_parity_test();
  run_gpu_unified_suffix_page_az_parity_test();
  run_gpu_unified_suffix_cm128_sparse_parity_test();
  run_gpu_multistream_sparse_batch_parity_test();
  run_gpu_quant_nvme_paged_slab_parity_test(&cfg);
  run_p3_live_sparse_kv_gpu_test(&cfg);
  run_p4_live_moe_nvme_gemm_test(&cfg);
  printf("metaflux.vulkan-uni.kv-sparse-moe-e2e: ALL PASSED\n");
  return 0;
}
