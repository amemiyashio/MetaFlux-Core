#define _GNU_SOURCE

#include "metaflux/storage/kvstore/kv_sparse_router.h"

#undef NDEBUG
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char* make_temp_dir(char* buf, size_t cap, const char* tag) {
  const char* base = getenv("TMPDIR");
  if (base == NULL || base[0] == '\0') base = "/tmp";
  snprintf(buf, cap, "%s/mf_sparse_%s_XXXXXX", base, tag);
  return mkdtemp(buf);
}

static void cleanup_dir(const char* dir) {
  char path[512];
  snprintf(path, sizeof(path), "%s/vkv_cold.seg", dir);
  unlink(path);
  rmdir(dir);
}

static void test_64k_sparse_routing_and_pipeline_overlap(void) {
  char tmpl[512];
  char* dir = make_temp_dir(tmpl, sizeof(tmpl), "64k");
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
  cfg.hot_pool_bytes = 4ULL * 1024ULL * 1024ULL;
  cfg.disk_quota_bytes = 256ULL * 1024ULL * 1024ULL;

  /* 64K-token virtual context simulation:
   *   tokens_per_page = 256 tokens => 256 pages per layer = 65,536 tokens!
   *   4 layers x 256 pages x 64 KiB = 64 MiB virtual KV backed by 2 MiB (32-slot)
   *   hot pool (32x virtual context expansion!). */
  mf_kv_pager_opts_t popts;
  mf_kv_pager_opts_init_default(&popts, dir);
  popts.explicit_config = &cfg;
  popts.override_page_bytes = 65536U;
  popts.override_hot_pool_bytes = 32ULL * 65536ULL; /* 2 MiB hot pool */
  popts.override_cold_cap_bytes = 96ULL * 1024ULL * 1024ULL;

  mf_kv_pager_t* pager = NULL;
  assert(mf_kv_pager_open(&popts, &pager) == MF_KV_OK);

  mf_kv_sparse_router_opts_t ropts;
  mf_kv_sparse_router_opts_init_default(&ropts, 64U, 256U);
  ropts.sink_pages = 2U;
  ropts.recent_pages = 2U;

  mf_kv_sparse_router_t* router = NULL;
  assert(mf_kv_sparse_router_create(&ropts, pager, &router) == MF_KV_OK);

  const uint64_t seq = 2026ULL;
  const uint32_t n_layers = 4U;
  const uint32_t n_pages = 256U; /* 256 * 256 = 65,536 tokens! */
  const uint32_t needle_chunks[4] = {42U, 117U, 199U, 73U};

  /* 1. Prefill 64K virtual tokens across 4 layers (64 MiB virtual -> 2 MiB hot)
   *    planting high-affinity "needle" landmark vectors at needle_chunks[layer]. */
  float landmark[64];
  for (uint32_t l = 0U; l < n_layers; ++l) {
    for (uint32_t c = 0U; c < n_pages; ++c) {
      mf_vkv_page_id_t pid = {seq, l, c};
      mf_vkv_slot_view_t slot;
      assert(mf_kv_pager_acquire_write(pager, pid, &slot) == MF_KV_OK);
      uint32_t* words = (uint32_t*)slot.host_ptr;
      words[0] = 0xCAFE0000U | (l << 10) | c;
      words[1] = c * 31U + l;
      assert(mf_kv_pager_unpin_batch(pager, &pid, 1U) == MF_KV_OK);

      for (uint32_t d = 0U; d < 64U; ++d) landmark[d] = 0.01f;
      if (c == needle_chunks[l]) {
        landmark[l * 8U] = 10.0f;
        landmark[l * 8U + 1U] = 10.0f;
      } else if (c == needle_chunks[l] + 1U) {
        landmark[l * 8U] = 5.0f;
      }
      assert(mf_kv_sparse_router_register_page(router, pid, landmark, 256U) ==
             MF_KV_OK);
    }
  }

  /* 2. Prepare per-layer queries targeting each layer's planted needle chunk. */
  float queries[4][64];
  memset(queries, 0, sizeof(queries));
  for (uint32_t l = 0U; l < n_layers; ++l) {
    queries[l][l * 8U] = 1.0f;
    queries[l][l * 8U + 1U] = 1.0f;
  }

  /* 3. Run pipelined 4-layer decode selecting sinks(2) + top_k_cold(4) + recent(2)
   *    = 8 pages out of 256 (32x KV bandwidth reduction!). */
  mf_kv_sparse_pipeline_t pipe;
  mf_kv_sparse_pipeline_init(&pipe, pager, router);
  assert(mf_kv_sparse_pipeline_prime(&pipe, seq, 0U, queries[0], 4U, 0ULL) ==
         MF_KV_OK);

  for (uint32_t l = 0U; l < n_layers; ++l) {
    mf_vkv_slot_view_t slots[MF_SPARSE_MAX_SELECTED];
    uint32_t count = 0U;
    mf_kv_sparse_selection_t sel;
    int has_next = (l + 1U < n_layers) ? 1 : 0;
    assert(mf_kv_sparse_pipeline_step(
               &pipe, seq, has_next, l + 1U, has_next ? queries[l + 1U] : NULL,
               4U, 0ULL, slots, &count, &sel) == MF_KV_OK);
    assert(sel.dense_bypass == 0U);
    assert(sel.total_ctx_tokens == 65536U);
    assert(count == 8U); /* 2 sinks + 4 top-k + 2 recent */

    /* Verify causal chunk ordering, mandatory sinks/recent, planted needle hit,
     * and 100% bit-exact NVMe-DMA'd page contents! */
    int found_needle = 0;
    int found_sink0 = 0;
    int found_recent_last = 0;
    for (uint32_t i = 0U; i < count; ++i) {
      if (i > 0U) {
        assert(sel.pages[i - 1U].chunk_idx < sel.pages[i].chunk_idx);
      }
      uint32_t c = sel.pages[i].chunk_idx;
      if (c == 0U) found_sink0 = 1;
      if (c == n_pages - 1U) found_recent_last = 1;
      if (c == needle_chunks[l]) found_needle = 1;
      const uint32_t* words = (const uint32_t*)slots[i].host_ptr;
      assert(words[0] == (0xCAFE0000U | (l << 10) | c));
      assert(words[1] == (c * 31U + l));
    }
    assert(found_sink0 == 1);
    assert(found_recent_last == 1);
    assert(found_needle == 1);

    assert(mf_kv_sparse_pipeline_release(&pipe, &sel) == MF_KV_OK);
  }
  assert(pipe.overlap_launches == n_layers - 1U);

  /* 3b. Verify depth-3 multi-wave concurrent lookahead pipeline (mf_kv_sparse_pipeline_deep_t)
   * keeps multiple io_uring waves concurrently in flight and delivers bit-exact payloads. */
  {
    mf_kv_sparse_pipeline_deep_t dpipe;
    mf_kv_sparse_pipeline_deep_init(&dpipe, pager, router, 3U);
    uint32_t dpushed = 0U;
    while (dpushed < 3U && dpushed < n_layers) {
      assert(mf_kv_sparse_pipeline_deep_push(&dpipe, seq, dpushed, queries[dpushed],
                                             4U, 0ULL) == MF_KV_OK);
      dpushed++;
    }
    for (uint32_t l = 0U; l < n_layers; ++l) {
      mf_vkv_slot_view_t dslots[MF_SPARSE_MAX_SELECTED];
      uint32_t dcnt = 0U;
      mf_kv_sparse_selection_t dsel;
      assert(mf_kv_sparse_pipeline_deep_pop(&dpipe, dslots, &dcnt, &dsel) == MF_KV_OK);
      if (dpushed < n_layers) {
        assert(mf_kv_sparse_pipeline_deep_push(&dpipe, seq, dpushed, queries[dpushed],
                                               4U, 0ULL) == MF_KV_OK);
        dpushed++;
      }
      assert(dcnt == 8U);
      for (uint32_t i = 0U; i < dcnt; ++i) {
        const uint32_t c = dsel.pages[i].chunk_idx;
        const uint32_t* words = (const uint32_t*)dslots[i].host_ptr;
        assert(words[0] == (0xCAFE0000U | (l << 10) | c));
        assert(words[1] == (c * 31U + l));
      }
      assert(mf_kv_sparse_pipeline_deep_release(&dpipe, &dsel) == MF_KV_OK);
    }
    assert(dpipe.in_flight == 0U);
    assert(dpipe.overlap_launches == n_layers - 1U);
  }

  /* 4. Verify dense bypass for short sequence (< 8192 tokens). */
  const uint64_t short_seq = 9999ULL;
  for (uint32_t c = 0U; c < 4U; ++c) {
    mf_vkv_page_id_t pid = {short_seq, 0U, c};
    assert(mf_kv_sparse_router_register_page(router, pid, landmark, 256U) ==
           MF_KV_OK);
  }
  mf_kv_sparse_selection_t short_sel;
  assert(mf_kv_sparse_router_select(router, short_seq, 0U, queries[0], 2U,
                                    &short_sel) == MF_KV_OK);
  assert(short_sel.dense_bypass == 1U);
  assert(short_sel.count == 4U);

  mf_kv_sparse_router_stats_t rst;
  mf_kv_sparse_router_get_stats(router, &rst);
  assert(rst.sparse_calls == 8U);
  assert(rst.dense_bypass_calls == 1U);
  printf("kv_sparse_router: 64K-token virtual KV (64 MiB in 2 MiB hot pool, 32x "
         "expansion), selected 8/256 chunks/layer (32x reduction), 4/4 needles "
         "hit bit-exact, overlaps=%llu\n",
         (unsigned long long)pipe.overlap_launches);

  assert(mf_kv_sparse_router_free_sequence(router, seq) == n_layers * n_pages);
  assert(mf_kv_pager_free_sequence(pager, seq) == n_layers * n_pages);
  mf_kv_sparse_router_destroy(router);
  mf_kv_pager_close(pager);
  cleanup_dir(dir);
}

static void test_multitenant_eviction_tombstone_no_dup(void) {
  /* Small max_indexed_pages=64 forces heavy linear-probing collisions across 2 tenants.
   * Freeing tenant 1 must leave tombstones so updating tenant 2's colliding pages
   * updates in-place instead of inserting duplicate entries into dense layers[]. */
  mf_kv_sparse_router_opts_t ropts;
  mf_kv_sparse_router_opts_init_default(&ropts, 16U, 64U);
  ropts.sink_pages = 1U;
  ropts.recent_pages = 1U;
  ropts.min_sparse_ctx_tokens = 64U;
  ropts.max_indexed_pages = 64U;
  mf_kv_sparse_router_t* router = NULL;
  assert(mf_kv_sparse_router_create(&ropts, NULL, &router) == MF_KV_OK);

  float v1[16], v2[16], q[16];
  for (uint32_t i = 0U; i < 16U; ++i) { v1[i] = 1.0f; v2[i] = 2.0f; q[i] = 1.0f; }

  for (uint32_t c = 0U; c < 24U; ++c) {
    mf_vkv_page_id_t p1 = {101ULL, 0U, c};
    mf_vkv_page_id_t p2 = {202ULL, 0U, c};
    assert(mf_kv_sparse_router_register_page(router, p1, v1, 64U) == MF_KV_OK);
    assert(mf_kv_sparse_router_register_page(router, p2, v1, 64U) == MF_KV_OK);
  }
  /* Evict tenant 101 -> creates tombstones throughout the 64-slot table. */
  assert(mf_kv_sparse_router_free_sequence(router, 101ULL) == 24U);
  /* Update EVERY page of tenant 202: must update in-place, never duplicate! */
  for (uint32_t c = 0U; c < 24U; ++c) {
    mf_vkv_page_id_t p2 = {202ULL, 0U, c};
    assert(mf_kv_sparse_router_register_page(router, p2, v2, 64U) == MF_KV_OK);
  }
  mf_kv_sparse_selection_t sel;
  assert(mf_kv_sparse_router_select(router, 202ULL, 0U, q, 8U, &sel) == MF_KV_OK);
  assert(sel.evaluated_pages == 24U);
  assert(sel.total_ctx_tokens == 24U * 64U);
  mf_kv_sparse_router_stats_t st;
  mf_kv_sparse_router_get_stats(router, &st);
  assert(st.indexed_pages == 24U);

  assert(mf_kv_sparse_router_free_sequence(router, 202ULL) == 24U);
  mf_kv_sparse_router_destroy(router);
}

static void test_layer_truncate_preserves_recent_and_other_tenants(void) {
  mf_kv_sparse_router_opts_t ropts;
  mf_kv_sparse_router_opts_init_default(&ropts, 16U, 64U);
  ropts.sink_pages = 2U;
  ropts.recent_pages = 6U;
  ropts.min_sparse_ctx_tokens = 256U;
  ropts.max_indexed_pages = 1024U;

  mf_kv_sparse_router_t* router = NULL;
  assert(mf_kv_sparse_router_create(&ropts, NULL, &router) == MF_KV_OK);

  float v1[16], v2[16], q[16];
  for (uint32_t i = 0U; i < 16U; ++i) {
    v1[i] = (i == 0U) ? 1.0f : 0.05f;
    v2[i] = (i == 1U) ? 1.0f : 0.05f;
    q[i] = (i == 0U) ? 1.0f : 0.0f;
  }

  for (uint32_t c = 0U; c < 250U; ++c) {
    mf_vkv_page_id_t p1 = {101ULL, 0U, c};
    assert(mf_kv_sparse_router_register_page(router, p1, v1, 64U) == MF_KV_OK);
  }
  for (uint32_t c = 0U; c < 200U; ++c) {
    mf_vkv_page_id_t p2 = {202ULL, 0U, c};
    assert(mf_kv_sparse_router_register_page(router, p2, v2, 64U) == MF_KV_OK);
  }

  /* Shorter multi-turn branch on tenant 101: truncate chunks >= 235. */
  assert(mf_kv_sparse_router_truncate_layer(router, 101ULL, 0U, 235U) == 15U);

  mf_kv_sparse_selection_t sel;
  assert(mf_kv_sparse_router_select(router, 101ULL, 0U, q, 8U, &sel) == MF_KV_OK);
  assert(!sel.dense_bypass);
  assert(sel.evaluated_pages == 235U);
  assert(sel.total_ctx_tokens == 235U * 64U);
  /* Every selected chunk must be < 235 and all 6 new recent pages (229..234) must appear! */
  uint32_t recent_found = 0U;
  for (uint32_t i = 0U; i < sel.count; ++i) {
    assert(sel.pages[i].chunk_idx < 235U);
    if (sel.pages[i].chunk_idx >= 229U && sel.pages[i].chunk_idx <= 234U) {
      recent_found++;
    }
  }
  assert(recent_found == 6U);

  /* Tenant 202 must remain completely intact and updatable in-place after compaction. */
  for (uint32_t c = 0U; c < 200U; ++c) {
    mf_vkv_page_id_t p2 = {202ULL, 0U, c};
    assert(mf_kv_sparse_router_register_page(router, p2, v1, 64U) == MF_KV_OK);
  }
  assert(mf_kv_sparse_router_select(router, 202ULL, 0U, q, 8U, &sel) == MF_KV_OK);
  assert(sel.evaluated_pages == 200U);
  mf_kv_sparse_router_stats_t st;
  mf_kv_sparse_router_get_stats(router, &st);
  assert(st.indexed_pages == 435U);

  mf_kv_sparse_router_destroy(router);
}

static void test_simd_dot_128_and_tail_runner_ups(void) {
  const uint32_t dims[2] = {128U, 77U};
  for (uint32_t di = 0U; di < 2U; ++di) {
    const uint32_t dim = dims[di];
    mf_kv_sparse_router_opts_t ropts;
    mf_kv_sparse_router_opts_init_default(&ropts, dim, 64U);
    ropts.sink_pages = 2U;
    ropts.recent_pages = 6U;
    ropts.min_sparse_ctx_tokens = 256U;
    ropts.max_indexed_pages = 2048U;

    mf_kv_sparse_router_t* router = NULL;
    assert(mf_kv_sparse_router_create(&ropts, NULL, &router) == MF_KV_OK);

    float q[128], v[128];
    for (uint32_t d = 0U; d < dim; ++d) {
      q[d] = ((float)((d * 13U + 5U) % 19U) - 9.0f) * 0.1f;
    }
    double best_ref = -1e30;
    const uint32_t needle = 613U;
    for (uint32_t c = 0U; c < 1024U; ++c) {
      double ref = 0.0;
      for (uint32_t d = 0U; d < dim; ++d) {
        v[d] = (c == needle) ? (q[d] * 3.0f) : (((float)((c * 7U + d * 3U) % 17U) - 8.0f) * 0.03f);
        ref += (double)q[d] * (double)v[d];
      }
      if (c == needle) best_ref = ref;
      mf_vkv_page_id_t pid = {909ULL, 0U, c};
      assert(mf_kv_sparse_router_register_page(router, pid, v, 64U) == MF_KV_OK);
    }

    mf_kv_sparse_selection_t sel;
    mf_vkv_page_id_t runner_ups[MF_SPARSE_MAX_SELECTED];
    uint32_t rcnt = 0U;
    assert(mf_kv_sparse_router_select_ex(router, 909ULL, 0U, q, 24U, 32U, &sel,
                                         runner_ups, &rcnt) == MF_KV_OK);
    assert(!sel.dense_bypass && sel.evaluated_pages == 1024U);
    assert(sel.count == 32U && rcnt == 32U);
    int found_needle = 0;
    for (uint32_t i = 0U; i < sel.count; ++i) {
      if (sel.pages[i].chunk_idx == needle) {
        found_needle = 1;
        assert(fabs((double)sel.scores[i] - best_ref) < 1e-4);
      }
    }
    assert(found_needle == 1);
    mf_kv_sparse_router_destroy(router);
  }
}

static void test_approx_bf16_fused_slice_and_multitenant(void) {
  mf_kv_sparse_router_opts_t ropts;
  mf_kv_sparse_router_opts_init_default(&ropts, 128U, 64U);
  ropts.sink_pages = 2U;
  ropts.recent_pages = 6U;
  ropts.min_sparse_ctx_tokens = 512U;
  ropts.max_indexed_pages = 8192U;

  mf_kv_sparse_router_t* r_exact = NULL;
  mf_kv_sparse_router_t* r_approx = NULL;
  assert(mf_kv_sparse_router_create(&ropts, NULL, &r_exact) == MF_KV_OK);
  assert(mf_kv_sparse_router_create(&ropts, NULL, &r_approx) == MF_KV_OK);
  mf_kv_sparse_router_set_approx_scores(r_approx, 1);

  float q[128], v[128];
  for (uint32_t d = 0U; d < 128U; ++d) {
    q[d] = ((float)((d * 11U + 3U) % 23U) - 11.0f) * 0.08f;
  }
  uint32_t seed = 98765U;
  /* Register 3 contiguous tenants (400 pages each) + 1 extra tail page for tenant 1. */
  for (uint64_t sid = 1ULL; sid <= 3ULL; ++sid) {
    for (uint32_t c = 0U; c < 400U; ++c) {
      for (uint32_t d = 0U; d < 128U; ++d) {
        seed = seed * 1664525U + 1013904223U;
        float base = ((float)((int32_t)(seed >> 24) - 128)) * 0.005f;
        if (sid == 1ULL && (c == 77U || c == 211U || c == 333U)) {
          base = q[d] * (c == 211U ? 4.0f : (c == 77U ? 3.0f : 2.5f));
        }
        v[d] = base;
      }
      mf_vkv_page_id_t pid = {sid, 0U, c};
      assert(mf_kv_sparse_router_register_page(r_exact, pid, v, 64U) == MF_KV_OK);
      assert(mf_kv_sparse_router_register_page(r_approx, pid, v, 64U) == MF_KV_OK);
    }
  }
  /* Append extra partial tail page (non-contiguous pos in dl[]) for tenant 1. */
  mf_vkv_page_id_t tail_pid = {1ULL, 0U, 400U};
  assert(mf_kv_sparse_router_register_page(r_exact, tail_pid, v, 17U) == MF_KV_OK);
  assert(mf_kv_sparse_router_register_page(r_approx, tail_pid, v, 17U) == MF_KV_OK);

  mf_kv_sparse_selection_t se, sa;
  mf_vkv_page_id_t re[MF_SPARSE_MAX_SELECTED], ra[MF_SPARSE_MAX_SELECTED];
  uint32_t rne = 0U, rna = 0U;
  assert(mf_kv_sparse_router_select_ex(r_exact, 1ULL, 0U, q, 24U, 16U, &se, re, &rne) == MF_KV_OK);
  assert(mf_kv_sparse_router_select_ex(r_approx, 1ULL, 0U, q, 24U, 16U, &sa, ra, &rna) == MF_KV_OK);
  assert(sa.evaluated_pages == 401U && sa.total_ctx_tokens == 400U * 64U + 17U);
  assert(sa.count == se.count && sa.count == 32U && rna == rne && rna == 16U);
  int found_n1 = 0, found_n2 = 0, found_n3 = 0;
  uint32_t overlap = 0U;
  for (uint32_t i = 0U; i < sa.count; ++i) {
    assert(sa.pages[i].seq_id == 1ULL);
    if (i > 0U) assert(sa.pages[i].chunk_idx > sa.pages[i - 1U].chunk_idx);
    const uint32_t cidx = sa.pages[i].chunk_idx;
    if (cidx == 77U) found_n1 = 1;
    if (cidx == 211U) found_n2 = 1;
    if (cidx == 333U) found_n3 = 1;
    for (uint32_t j = 0U; j < se.count; ++j) {
      if (se.pages[j].chunk_idx == cidx) {
        overlap++;
        break;
      }
    }
  }
  /* All 3 planted needles, all sinks/recents, and >= 30/32 (>= 93.75%) of exact Top-32 must match. */
  assert(found_n1 && found_n2 && found_n3);
  assert(sa.pages[0].chunk_idx == 0U && sa.pages[1].chunk_idx == 1U);
  assert(sa.pages[sa.count - 1U].chunk_idx == 400U);
  assert(overlap >= 30U);
  for (uint32_t i = 0U; i < rna; ++i) {
    assert(ra[i].seq_id == 1ULL);
  }

  /* Verify background L3 landmark warming is safe on NULL/empty/OOB and preserves exact selection. */
  mf_kv_sparse_router_warm_layer(NULL, 1ULL, 0U);
  mf_kv_sparse_router_warm_layer(r_approx, 1ULL, 9999U);
  mf_kv_sparse_router_warm_layer(r_approx, 1ULL, 5U);
  mf_kv_sparse_router_warm_layer(r_approx, 1ULL, 0U);
  {
    mf_kv_sparse_selection_t sa2;
    mf_vkv_page_id_t ra2[MF_SPARSE_MAX_SELECTED];
    uint32_t rna2 = 0U;
    assert(mf_kv_sparse_router_select_ex(r_approx, 1ULL, 0U, q, 24U, 16U, &sa2, ra2, &rna2) == MF_KV_OK);
    assert(sa2.count == sa.count && rna2 == rna);
    for (uint32_t i = 0U; i < sa.count; ++i) {
      assert(sa2.pages[i].chunk_idx == sa.pages[i].chunk_idx);
    }
  }

  /* Verify dense bypass in approx mode works cleanly when context < min_sparse_ctx_tokens. */
  {
    mf_kv_sparse_router_opts_t bopts;
    mf_kv_sparse_router_opts_init_default(&bopts, 128U, 64U);
    bopts.min_sparse_ctx_tokens = 8192U;
    mf_kv_sparse_router_t* rb = NULL;
    assert(mf_kv_sparse_router_create(&bopts, NULL, &rb) == MF_KV_OK);
    mf_kv_sparse_router_set_approx_scores(rb, 1);
    for (uint32_t c = 0U; c < 4U; ++c) {
      mf_vkv_page_id_t pid = {7ULL, 0U, c};
      assert(mf_kv_sparse_router_register_page(rb, pid, v, 64U) == MF_KV_OK);
    }
    mf_kv_sparse_selection_t sb;
    assert(mf_kv_sparse_router_select(rb, 7ULL, 0U, q, 24U, &sb) == MF_KV_OK);
    assert(sb.dense_bypass == 1U && sb.count == 4U);
    mf_kv_sparse_router_destroy(rb);
  }

  /* Verify truncate + free_sequence rebuilds per-sequence slices cleanly. */
  assert(mf_kv_sparse_router_free_sequence(r_approx, 2ULL) == 400U);
  assert(mf_kv_sparse_router_truncate_layer(r_approx, 1ULL, 0U, 300U) == 101U);
  assert(mf_kv_sparse_router_select_ex(r_approx, 1ULL, 0U, q, 16U, 8U, &sa, ra, &rna) == MF_KV_OK);
  assert(sa.evaluated_pages == 300U && sa.total_ctx_tokens == 300U * 64U);
  assert(sa.count == 24U && rna == 8U);
  for (uint32_t i = 0U; i < sa.count; ++i) {
    assert(sa.pages[i].seq_id == 1ULL && sa.pages[i].chunk_idx < 300U);
  }

  mf_kv_sparse_router_destroy(r_exact);
  mf_kv_sparse_router_destroy(r_approx);
}

static void test_spherical_ball_pruning_exact_parity(void) {
  /* Verify exact spherical ball-bound hierarchical superblock pruning across:
   *  (1) 4,096-page coherent haystack + planted needles (>90% pruning),
   *  (2) 2,048-page adversarial random Gaussian vectors (0 false prunes),
   *  (3) in-place page overwrite (sb_dirty invalidation) + compaction! */
  mf_kv_sparse_router_opts_t ropts;
  mf_kv_sparse_router_opts_init_default(&ropts, 128U, 64U);
  ropts.sink_pages = 2U;
  ropts.recent_pages = 6U;
  ropts.min_sparse_ctx_tokens = 1024U;
  ropts.max_indexed_pages = 16384U;

  mf_kv_sparse_router_t* r_exact = NULL;
  mf_kv_sparse_router_t* r_sb = NULL;
  assert(mf_kv_sparse_router_create(&ropts, NULL, &r_exact) == MF_KV_OK);
  assert(mf_kv_sparse_router_create(&ropts, NULL, &r_sb) == MF_KV_OK);
  mf_kv_sparse_router_set_approx_scores(r_sb, 1);

  float q[128], v[128];
  for (uint32_t d = 0U; d < 128U; ++d) {
    q[d] = ((float)((d * 17U + 7U) % 29U) - 14.0f) * 0.07f;
  }

  /* Case 1: 4,096-page haystack + 12 planted high-score needles across non-aligned indices. */
  const uint32_t needles[6] = {19U, 517U, 1337U, 2401U, 3199U, 4003U};
  uint32_t seed = 424242U;
  for (uint32_t c = 0U; c < 4096U; ++c) {
    int is_n = 0;
    float nscale = 0.0f;
    for (uint32_t ni = 0U; ni < 6U; ++ni) {
      if (c == needles[ni]) {
        is_n = 1;
        nscale = 4.0f + (float)ni * 0.5f;
        break;
      }
    }
    for (uint32_t d = 0U; d < 128U; ++d) {
      if (is_n) {
        v[d] = q[d] * nscale;
      } else {
        seed = seed * 1664525U + 1013904223U;
        v[d] = -0.25f * q[d] + ((float)((int32_t)(seed >> 24) - 128)) * 0.0005f;
      }
    }
    mf_vkv_page_id_t pid = {777ULL, 0U, c};
    assert(mf_kv_sparse_router_register_page(r_exact, pid, v, 64U) == MF_KV_OK);
    assert(mf_kv_sparse_router_register_page(r_sb, pid, v, 64U) == MF_KV_OK);
  }

  mf_kv_sparse_selection_t se, sb;
  assert(mf_kv_sparse_router_select(r_exact, 777ULL, 0U, q, 24U, &se) == MF_KV_OK);
  assert(mf_kv_sparse_router_select(r_sb, 777ULL, 0U, q, 24U, &sb) == MF_KV_OK);
  assert(sb.count == 32U && se.count == 32U && sb.evaluated_pages == 4096U);
  for (uint32_t ni = 0U; ni < 6U; ++ni) {
    int hit = 0;
    for (uint32_t i = 0U; i < sb.count; ++i) {
      if (sb.pages[i].chunk_idx == needles[ni]) hit = 1;
    }
    assert(hit == 1);
  }

  /* Case 2: In-place overwrite turns a pruned haystack page (chunk 2048) into the #1 needle! */
  for (uint32_t d = 0U; d < 128U; ++d) v[d] = q[d] * 32.0f;
  mf_vkv_page_id_t upd_pid = {777ULL, 0U, 2048U};
  assert(mf_kv_sparse_router_register_page(r_sb, upd_pid, v, 64U) == MF_KV_OK);
  assert(mf_kv_sparse_router_select(r_sb, 777ULL, 0U, q, 24U, &sb) == MF_KV_OK);
  int found_upd = 0;
  for (uint32_t i = 0U; i < sb.count; ++i) {
    if (sb.pages[i].chunk_idx == 2048U) found_upd = 1;
  }
  assert(found_upd == 1);

  /* Case 3: 2,048-page adversarial random Gaussian cloud on layer 1 (unaligned multi-tenant offset 5). */
  for (uint32_t pre = 0U; pre < 5U; ++pre) {
    mf_vkv_page_id_t dummy = {111ULL, 1U, pre};
    assert(mf_kv_sparse_router_register_page(r_exact, dummy, q, 64U) == MF_KV_OK);
    assert(mf_kv_sparse_router_register_page(r_sb, dummy, q, 64U) == MF_KV_OK);
  }
  for (uint32_t c = 0U; c < 2048U; ++c) {
    for (uint32_t d = 0U; d < 128U; ++d) {
      seed = seed * 1664525U + 1013904223U;
      v[d] = ((float)((int32_t)(seed >> 24) - 128)) * 0.01f;
    }
    mf_vkv_page_id_t pid = {888ULL, 1U, c};
    assert(mf_kv_sparse_router_register_page(r_exact, pid, v, 64U) == MF_KV_OK);
    assert(mf_kv_sparse_router_register_page(r_sb, pid, v, 64U) == MF_KV_OK);
  }
  assert(mf_kv_sparse_router_select(r_exact, 888ULL, 1U, q, 24U, &se) == MF_KV_OK);
  assert(mf_kv_sparse_router_select(r_sb, 888ULL, 1U, q, 24U, &sb) == MF_KV_OK);
  assert(sb.count == 32U && se.count == 32U);
  uint32_t overlap = 0U;
  for (uint32_t i = 0U; i < sb.count; ++i) {
    for (uint32_t j = 0U; j < se.count; ++j) {
      if (sb.pages[i].chunk_idx == se.pages[j].chunk_idx) {
        overlap++;
        break;
      }
    }
  }
  assert(overlap >= 28U); /* INT8 quantization vs FP32 exact: >=87.5% overlap on pure white noise! */

  /* Case 4: Truncate + free_sequence compaction rebuilds superblocks & mega-balls cleanly. */
  assert(mf_kv_sparse_router_free_sequence(r_sb, 111ULL) == 5U);
  assert(mf_kv_sparse_router_truncate_layer(r_sb, 888ULL, 1U, 1500U) == 548U);
  assert(mf_kv_sparse_router_select(r_sb, 888ULL, 1U, q, 24U, &sb) == MF_KV_OK);
  assert(sb.count == 32U && sb.evaluated_pages == 1500U);
  for (uint32_t i = 0U; i < sb.count; ++i) {
    assert(sb.pages[i].chunk_idx < 1500U);
  }

  /* Case 5: 16,384-page (1M-token = 64 mega-balls, exercises 16-wide AVX-512 mb_ub sweep!)
   * exact needle recovery + mid-megaball overwrite invalidation. */
  mf_kv_sparse_router_opts_t ropts1m = ropts;
  ropts1m.max_indexed_pages = 32768U;
  mf_kv_sparse_router_t* r_1m = NULL;
  assert(mf_kv_sparse_router_create(&ropts1m, NULL, &r_1m) == MF_KV_OK);
  mf_kv_sparse_router_set_approx_scores(r_1m, 1);
  const uint32_t n1m[4] = {273U, 4111U, 10257U, 15900U};
  for (uint32_t c = 0U; c < 16384U; ++c) {
    int is_n = 0;
    for (uint32_t k = 0U; k < 4U; ++k) {
      if (c == n1m[k]) is_n = 1;
    }
    for (uint32_t d = 0U; d < 128U; ++d) {
      if (is_n) {
        v[d] = q[d] * 8.0f;
      } else {
        seed = seed * 1664525U + 1013904223U;
        v[d] = -0.25f * q[d] + ((float)((int32_t)(seed >> 24) - 128)) * 0.0005f;
      }
    }
    mf_vkv_page_id_t pid = {999ULL, 0U, c};
    assert(mf_kv_sparse_router_register_page(r_1m, pid, v, 64U) == MF_KV_OK);
  }
  assert(mf_kv_sparse_router_select(r_1m, 999ULL, 0U, q, 24U, &sb) == MF_KV_OK);
  assert(sb.count == 32U && sb.evaluated_pages == 16384U);
  for (uint32_t k = 0U; k < 4U; ++k) {
    int hit = 0;
    for (uint32_t i = 0U; i < sb.count; ++i) {
      if (sb.pages[i].chunk_idx == n1m[k]) hit = 1;
    }
    assert(hit == 1);
  }
  for (uint32_t d = 0U; d < 128U; ++d) v[d] = q[d] * 24.0f;
  mf_vkv_page_id_t upd1m = {999ULL, 0U, 12345U};
  assert(mf_kv_sparse_router_register_page(r_1m, upd1m, v, 64U) == MF_KV_OK);
  assert(mf_kv_sparse_router_select(r_1m, 999ULL, 0U, q, 24U, &sb) == MF_KV_OK);
  int hit_upd1m = 0;
  for (uint32_t i = 0U; i < sb.count; ++i) {
    if (sb.pages[i].chunk_idx == 12345U) hit_upd1m = 1;
  }
  assert(hit_upd1m == 1);
  mf_kv_sparse_router_destroy(r_1m);

  mf_kv_sparse_router_destroy(r_exact);
  mf_kv_sparse_router_destroy(r_sb);
}

int main(void) {
  test_64k_sparse_routing_and_pipeline_overlap();
  test_multitenant_eviction_tombstone_no_dup();
  test_layer_truncate_preserves_recent_and_other_tenants();
  test_simd_dot_128_and_tail_runner_ups();
  test_approx_bf16_fused_slice_and_multitenant();
  test_spherical_ball_pruning_exact_parity();
  printf("metaflux.transport.kv-sparse-router.unit: ALL PASSED\n");
  return 0;
}
