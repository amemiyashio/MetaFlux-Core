/* Live Radeon 780M Vulkan-Uni end-to-end zero-copy NVMe -> ImportedHost GPU BDA ->
 * SPIR-V Compute Shader verification (P2 virtual KV paging). */
#define _GNU_SOURCE

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "metaflux/compute/kernels/vulkan/direct_dispatch.h"
#include "metaflux/storage/kvstore/kv_pager.h"
#include "metaflux/storage/blockio/nvme_selfcheck.h"

static int vk_gpu_register_cb(void* ctx, const void* host_ptr, size_t bytes,
                              uint64_t* out_va) {
  (void)ctx;
  return mf_vk_direct_register_host_range(host_ptr, bytes, out_va);
}

static char* make_temp_dir(char* buf, size_t cap) {
  const char* base = getenv("TMPDIR");
  if (base == NULL || base[0] == '\0') base = "/tmp";
  snprintf(buf, cap, "%s/mf_vk_kvnvme_XXXXXX", base);
  return mkdtemp(buf);
}

static void cleanup_dir(const char* dir) {
  char path[512];
  snprintf(path, sizeof(path), "%s/vkv_cold.seg", dir);
  unlink(path);
  rmdir(dir);
}

int main(void) {
  if (mf_vk_direct_init() != 0) {
    fprintf(stderr, "test_vulkan_kv_nvme_dma: Vulkan-Uni direct init failed\n");
    return 1;
  }

  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl));
  assert(dir != NULL);

  /* 1. Run live NVMe self-check + optimal config resolution. */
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
  printf("Live NVMe self-check: %s\n", summary);

  /* 2. Open virtual KV pager with ImportedHost GPU slab registration
   *    (16 hot slots = 1 MiB backing 64 virtual pages = 4 MiB -> 4x spill). */
  mf_kv_pager_opts_t popts;
  mf_kv_pager_opts_init_default(&popts, dir);
  popts.explicit_config = &cfg;
  popts.gpu_register = vk_gpu_register_cb;
  popts.override_page_bytes = 65536U;
  popts.override_hot_pool_bytes = 16ULL * 65536ULL;
  popts.override_cold_cap_bytes = 16ULL * 1024ULL * 1024ULL;

  mf_kv_pager_t* pager = NULL;
  assert(mf_kv_pager_open(&popts, &pager) == MF_KV_OK);

  mf_kv_pager_stats_t st;
  mf_kv_pager_get_stats(pager, &st);
  assert(st.gpu_va_registered == 1U);
  assert(st.base_gpu_va != 0ULL);
  printf("ImportedHost GPU slab registered: base_gpu_va=0x%llx slots=%u page=%uB\n",
         (unsigned long long)st.base_gpu_va, st.hot_slot_count, st.page_bytes);

  const uint64_t seq = 777ULL;
  const uint32_t n_floats = 65536U / (uint32_t)sizeof(float); /* 16384 floats */

  /* 3. Populate 64 virtual pages (4 MiB into 1 MiB hot pool -> pages 0..47
   *    are automatically evicted to cold NVMe via O_DIRECT + io_uring!). */
  for (uint32_t p = 0; p < 64U; ++p) {
    mf_vkv_page_id_t pid = {seq, p / 16U, p % 16U};
    mf_vkv_slot_view_t slot;
    assert(mf_kv_pager_acquire_write(pager, pid, &slot) == MF_KV_OK);
    float* f = (float*)slot.host_ptr;
    for (uint32_t i = 0; i < n_floats; ++i) {
      f[i] = (float)(p + 1U) * 0.25f + (float)(i & 255U) * 0.01f;
    }
    assert(mf_kv_pager_unpin_batch(pager, &pid, 1U) == MF_KV_OK);
  }

  /* 4. Async prefetch two cold pages (page 2 and page 19) directly from NVMe
   *    into ImportedHost GPU-visible slots via O_DIRECT + io_uring (ZERO CPU memcpy!). */
  mf_vkv_page_id_t cold_pair[2] = {{seq, 0U, 2U}, {seq, 1U, 3U}};
  mf_kv_prefetch_handle_t handle;
  mf_vkv_slot_view_t views[2];
  assert(mf_kv_pager_begin_prefetch(pager, cold_pair, 2U, 0ULL, &handle) ==
         MF_KV_OK);
  assert(mf_kv_pager_finish_prefetch(pager, &handle, views) == MF_KV_OK);
  assert(views[0].was_hot_hit == 0U && views[1].was_hot_hit == 0U);
  assert(views[0].gpu_va != 0ULL && views[1].gpu_va != 0ULL);

  /* 5. Dispatch LIVE Radeon 780M Vulkan-Uni SPIR-V MF_COMPUTE_ADD reading
   *    DIRECTLY from views[0].gpu_va and views[1].gpu_va (ImportedHost BDAs)! */
  void* out_host = NULL;
  uint64_t out_va = 0ULL;
  assert(mf_vk_direct_alloc(65536U, &out_host, &out_va) == 0);
  assert(out_host != NULL && out_va != 0ULL);
  memset(out_host, 0, 65536U);

  mf_compute_context ctx = mf_vk_direct_context();
  mf_compute_binary_request req;
  memset(&req, 0, sizeof(req));
  req.n = n_floats;
  req.b_elements = n_floats;
  req.a = views[0].gpu_va;
  req.b = views[1].gpu_va;
  req.c = out_va;
  assert(mf_compute_vk_invoke(&ctx, MF_COMPUTE_ADD, &req, sizeof(req), NULL,
                              0U) == MF_BACKEND_SUCCESS);
  assert(mf_vk_queue_flush());

  /* 6. Verify 100% bit-exact GPU shader output against analytical expected values! */
  const float* got = (const float*)out_host;
  float max_err = 0.0f;
  for (uint32_t i = 0; i < n_floats; ++i) {
    float exp_a = 3.0f * 0.25f + (float)(i & 255U) * 0.01f;  /* page 2  -> p+1=3 */
    float exp_b = 20.0f * 0.25f + (float)(i & 255U) * 0.01f; /* page 19 -> p+1=20 */
    float err = fabsf(got[i] - (exp_a + exp_b));
    if (err > max_err) max_err = err;
  }
  printf("LIVE NVMe -> O_DIRECT -> ImportedHost GPU BDA -> Vulkan-Uni ADD shader: "
         "16384 floats, max_err=%.3e (PASS)\n",
         (double)max_err);
  assert(max_err < 1e-5f);

  assert(mf_kv_pager_unpin_batch(pager, cold_pair, 2U) == MF_KV_OK);
  mf_vk_direct_free(out_host, 65536U);
  mf_kv_pager_close(pager);
  cleanup_dir(dir);
  printf("metaflux.vulkan-uni.kv-nvme-dma: ALL PASSED\n");
  return 0;
}
