/* MetaFlux ggml backend: integrated NVMe self-check, P2 virtual KV pager,
 * P3 online DeepSelect sparse Top-K KV execution, and P4 MoE expert NVMe
 * tiering lifecycle (pure C17). */
#define _GNU_SOURCE

#include "ggml_metaflux_internal.h"
#include "metaflux_compute.h"
#include "metaflux_tensor.h"
#include "metaflux/storage/kvstore/kvstore.h"
#include "metaflux/storage/blockio/nvme_selfcheck.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

static inline uint64_t kvtier_now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
static void kvtier_nt_memcpy_avx512(void * dst_p, const void * src_p, size_t len) {
    uint8_t * dst = (uint8_t *)dst_p;
    const uint8_t * src = (const uint8_t *)src_p;
    size_t i = 0U;
    while (i < len && (((uintptr_t)(dst + i)) & 63U) != 0U) {
        dst[i] = src[i];
        ++i;
    }
    for (; i + 256U <= len; i += 256U) {
        __m512i v0 = _mm512_loadu_si512((const void *)(src + i + 0U));
        __m512i v1 = _mm512_loadu_si512((const void *)(src + i + 64U));
        __m512i v2 = _mm512_loadu_si512((const void *)(src + i + 128U));
        __m512i v3 = _mm512_loadu_si512((const void *)(src + i + 192U));
        _mm512_stream_si512((__m512i *)(dst + i + 0U), v0);
        _mm512_stream_si512((__m512i *)(dst + i + 64U), v1);
        _mm512_stream_si512((__m512i *)(dst + i + 128U), v2);
        _mm512_stream_si512((__m512i *)(dst + i + 192U), v3);
    }
    for (; i + 64U <= len; i += 64U) {
        __m512i v0 = _mm512_loadu_si512((const void *)(src + i));
        _mm512_stream_si512((__m512i *)(dst + i), v0);
    }
    if (i < len) {
        memcpy(dst + i, src + i, len - i);
    }
}

__attribute__((target("avx512f")))
static void kvtier_nt_zero_avx512(void * dst_p, size_t len) {
    uint8_t * dst = (uint8_t *)dst_p;
    size_t i = 0U;
    while (i < len && (((uintptr_t)(dst + i)) & 63U) != 0U) {
        dst[i] = 0U;
        ++i;
    }
    const __m512i z = _mm512_setzero_si512();
    for (; i + 256U <= len; i += 256U) {
        _mm512_stream_si512((__m512i *)(dst + i + 0U), z);
        _mm512_stream_si512((__m512i *)(dst + i + 64U), z);
        _mm512_stream_si512((__m512i *)(dst + i + 128U), z);
        _mm512_stream_si512((__m512i *)(dst + i + 192U), z);
    }
    for (; i + 64U <= len; i += 64U) {
        _mm512_stream_si512((__m512i *)(dst + i), z);
    }
    if (i < len) {
        memset(dst + i, 0, len - i);
    }
}

__attribute__((target("avx2")))
static void kvtier_nt_memcpy_avx2(void * dst_p, const void * src_p, size_t len) {
    uint8_t * dst = (uint8_t *)dst_p;
    const uint8_t * src = (const uint8_t *)src_p;
    size_t i = 0U;
    while (i < len && (((uintptr_t)(dst + i)) & 31U) != 0U) {
        dst[i] = src[i];
        ++i;
    }
    for (; i + 128U <= len; i += 128U) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(src + i + 0U));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(src + i + 32U));
        __m256i v2 = _mm256_loadu_si256((const __m256i *)(src + i + 64U));
        __m256i v3 = _mm256_loadu_si256((const __m256i *)(src + i + 96U));
        _mm256_stream_si256((__m256i *)(dst + i + 0U), v0);
        _mm256_stream_si256((__m256i *)(dst + i + 32U), v1);
        _mm256_stream_si256((__m256i *)(dst + i + 64U), v2);
        _mm256_stream_si256((__m256i *)(dst + i + 96U), v3);
    }
    for (; i + 32U <= len; i += 32U) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(src + i));
        _mm256_stream_si256((__m256i *)(dst + i), v0);
    }
    if (i < len) {
        memcpy(dst + i, src + i, len - i);
    }
}

__attribute__((target("avx2")))
static void kvtier_nt_zero_avx2(void * dst_p, size_t len) {
    uint8_t * dst = (uint8_t *)dst_p;
    size_t i = 0U;
    while (i < len && (((uintptr_t)(dst + i)) & 31U) != 0U) {
        dst[i] = 0U;
        ++i;
    }
    const __m256i z = _mm256_setzero_si256();
    for (; i + 128U <= len; i += 128U) {
        _mm256_stream_si256((__m256i *)(dst + i + 0U), z);
        _mm256_stream_si256((__m256i *)(dst + i + 32U), z);
        _mm256_stream_si256((__m256i *)(dst + i + 64U), z);
        _mm256_stream_si256((__m256i *)(dst + i + 96U), z);
    }
    for (; i + 32U <= len; i += 32U) {
        _mm256_stream_si256((__m256i *)(dst + i), z);
    }
    if (i < len) {
        memset(dst + i, 0, len - i);
    }
}
#endif

static int kvtier_nt_mode(void) {
    static int mode = -1;
    if (mode < 0) {
        const char * env = getenv("MF_KV_PAGER_NT");
        if (env != NULL && strcmp(env, "0") == 0) {
            mode = 0;
        } else {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            __builtin_cpu_init();
            mode = __builtin_cpu_supports("avx512f")
                       ? 2
                       : (__builtin_cpu_supports("avx2") ? 1 : 0);
#else
            mode = 0;
#endif
        }
    }
    return mode;
}

static inline void kvtier_nt_memcpy(void * dst, const void * src, size_t len, int nt) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (nt == 2 && len >= 64U) {
        kvtier_nt_memcpy_avx512(dst, src, len);
        return;
    }
    if (nt == 1 && len >= 32U) {
        kvtier_nt_memcpy_avx2(dst, src, len);
        return;
    }
#else
    (void)nt;
#endif
    memcpy(dst, src, len);
}

static inline void kvtier_nt_zero(void * dst, size_t len, int nt) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (nt == 2 && len >= 64U) {
        kvtier_nt_zero_avx512(dst, len);
        return;
    }
    if (nt == 1 && len >= 32U) {
        kvtier_nt_zero_avx2(dst, len);
        return;
    }
#else
    (void)nt;
#endif
    memset(dst, 0, len);
}

static inline void kvtier_nt_fence(int nt) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (nt > 0) _mm_sfence();
#else
    (void)nt;
#endif
}

#define MF_KVTIER_SUMMARY_DIM 128U
#define MF_KVTIER_PAGE_TOKENS 64U
#define MF_KVTIER_MAX_LAYERS  128U
#define MF_KVTIER_PAGED_MAX_NQ 16U

typedef struct {
    const void * k_base;
    uint32_t layer_id;
    uint32_t indexed_pages;
    uint32_t paged_full_pages;
    uint32_t indexed_tokens;
    uint64_t first_page_hash;
} mf_kvtier_layer_state_t;

static int g_nvme_resolved = 0;
static int g_nvme_active = 0;
static int g_sparse_armed_logged = 0;
static int g_sparse_exec_logged = 0;
static int g_paged_exec_logged = 0;
static int g_moe_armed_logged = 0;

static int g_sparse_exec_checked = 0;
static int g_sparse_exec_flag = 0;
static int g_paged_exec_checked = 0;
static int g_paged_exec_flag = 0;
static int g_paged_force_cold = 0;
static int g_paged_spec_prefetch_flag = 1;
static uint32_t g_paged_hot_slots_req = 128U;
static uint32_t g_sparse_top_k_cold = 24U;
static uint32_t g_sparse_min_ctx_override = 0U;

static mf_nvme_optimal_config_v1 g_nvme_cfg;
static mf_nvme_selfcheck_report_v1 g_nvme_rep;

#define MF_KVTIER_MOE_BUCKETS 4U

typedef struct {
    mf_moe_tier_t * tier;
    uint32_t max_experts;
    uint32_t expert_bytes_aligned;
    uint64_t base_gpu_va;
    void * l1_bo_host;
    size_t l1_bo_bytes;
} mf_kvtier_moe_bucket_t;

static mf_kv_pager_t * g_kv_pager = NULL;
static void * g_pager_l1_bo_host = NULL;
static size_t g_pager_l1_bo_bytes = 0U;
static mf_kv_sparse_router_t * g_kv_router = NULL;
static mf_moe_tier_t * g_moe_tier = NULL;
static mf_kvtier_moe_bucket_t g_moe_buckets[MF_KVTIER_MOE_BUCKETS];
static uint32_t g_moe_num_buckets = 0U;
static uint32_t g_paged_n_head_kv = 0U;
static uint32_t g_paged_page_bytes = 0U;
static uint32_t g_paged_hot_slot_count = 0U;
static uint64_t g_paged_hot_pool_bytes = 0ULL;
static enum ggml_type g_paged_k_type = GGML_TYPE_F16;
static enum ggml_type g_paged_v_type = GGML_TYPE_F16;
static int32_t * g_paged_hot_ids[2] = {NULL, NULL};
static uint64_t g_paged_hot_ids_va[2] = {0ULL, 0ULL};
static uint32_t g_paged_buf_idx = 0U;
static mf_kv_prefetch_handle_t g_paged_prev_ph;
static uint32_t g_paged_prev_n = 0U;
static uint32_t g_paged_prev_ephemeral_slot = UINT32_MAX;
static const void * g_paged_prefix_k_ptr = NULL;
static uint64_t g_paged_prefix_buf_gen = UINT64_MAX;
static uint64_t g_paged_prefix_pf_gen = UINT64_MAX;
static uint64_t g_paged_prefill_epoch = 0ULL;
/* Incremental 1-token L3-warm tail page cache: avoids re-reading 1..63 cold tokens
 * from 1.35+ GiB GPU K/V on every layer of every steady decode step. */
static uint8_t * g_tail_cache_buf = NULL;
static uint32_t g_tail_cache_layers = 0U;
static uint32_t g_tail_cache_page_bytes = 0U;
static uint64_t g_tail_cache_seq_id = 0ULL;
static uint64_t g_tail_cache_buf_gen = UINT64_MAX;
static uint64_t g_tail_cache_pf_gen = UINT64_MAX;
static uint32_t g_tail_cache_page[MF_KVTIER_MAX_LAYERS];
static uint32_t g_tail_cache_tokens[MF_KVTIER_MAX_LAYERS];
static uint16_t * g_paged_slab_mask = NULL;
static size_t g_paged_slab_mask_bytes = 0U;
static uint64_t g_paged_slab_mask_va = 0ULL;
static uint8_t * g_paged_slab_mask_zero = NULL;
static uint32_t g_paged_slab_mask_zero_slots = 0U;
/* Per-graph immutable mask cache (invalidated in metaflux_kvtier_end_graph):
 * avoids 27 redundant n_valid scans and ~837 scattered GPU mask reads per token. */
static const void * g_graph_mask_ptr = NULL;
static uint32_t g_graph_mask_n_kv = 0U;
static uint32_t g_graph_mask_n_q = 0U;
static uint32_t g_graph_mask_n_valid = 0U;
static int g_graph_mask_full_zero = 0;
static int g_graph_mask_cached = 0;
static uint8_t * g_paged_pack_stage[2] = {NULL, NULL};
static size_t g_paged_pack_stage_bytes = 0U;
static uint32_t g_paged_l2_slot_count = 0U;

/* Persistent 8-thread (main + 7 worker pthreads) parallel cold-ingest pack pool:
 * splits BULK_N=64 page waves (8 MiB) across 8 cores so AVX2+F16C dequant /
 * memcpy + landmark projection + 64-bit page hashing run in parallel AND overlap
 * with double-buffered wQD=64 NVMe O_DIRECT writes (0 overhead on steady decode). */
enum { MF_PACK_WORKERS = 7U, MF_PACK_MAX_BULK = 96U };
typedef struct {
    const struct ggml_tensor * k;
    const struct ggml_tensor * v;
    uint32_t n_head_kv;
    uint32_t base_page;
    uint32_t count;
    uint8_t * stage_base;
    uint32_t page_bytes;
    float (*lms)[MF_KVTIER_SUMMARY_DIM];
    uint32_t * hashes;
} mf_pack_wave_job_t;
static pthread_t g_pack_thr[MF_PACK_WORKERS];
static pthread_mutex_t g_pack_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_pack_cv = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_pack_done_cv = PTHREAD_COND_INITIALIZER;
static int g_pack_pool_started = 0;
static int g_pack_pool_stop = 0;
static uint64_t g_pack_wave_gen = 0ULL;
static uint32_t g_pack_workers_done = 0U;
static mf_pack_wave_job_t g_pack_job;
#ifdef METAFLUX_GGML_BACKEND_VULKAN
static void kvtier_stop_pack_pool(void);
#endif
static uint64_t g_paged_exec_dispatches = 0ULL;
static uint64_t g_paged_pages_packed = 0ULL;
static mf_vkv_page_id_t g_paged_last_sel[MF_KVTIER_MAX_LAYERS][MF_SPARSE_MAX_SELECTED];
static uint32_t g_paged_last_sel_n[MF_KVTIER_MAX_LAYERS];
static mf_kv_prefetch_handle_t g_paged_spec_ph;
static mf_vkv_page_id_t g_paged_spec_pids[MF_SPARSE_MAX_SELECTED];
static uint32_t g_paged_spec_n = 0U;
static uint32_t g_paged_spec_target_layer = UINT32_MAX;
static int g_paged_spec_active = 0;
static pthread_t g_spec_thr;
static pthread_mutex_t g_spec_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_spec_cv = PTHREAD_COND_INITIALIZER;
static int g_spec_thr_started = 0;
static int g_spec_thr_stop = 0;
static int g_spec_job_state = 0; /* 0=idle, 1=pending, 2=running */
static mf_vkv_page_id_t g_spec_req_pids[MF_SPARSE_MAX_SELECTED];
static uint32_t g_spec_req_n = 0U;
static uint32_t g_spec_req_layer = UINT32_MAX;
static uint64_t g_spec_req_seq_id = 0ULL;
static mf_vkv_page_id_t g_spec_ru_pids[MF_SPARSE_MAX_SELECTED];
static uint32_t g_spec_ru_n = 0U;
static uint32_t g_spec_ru_layer = UINT32_MAX;
static uint32_t g_spec_ru_base_n = 0U;
static uint32_t g_spec_ru_cap = 0U;
static uint32_t g_spec_ru_full_pages = 0U;
static uint32_t g_spec_ru_l2_keep = 0U;
static mf_kv_l2_copy_batch_t g_spec_l2_ins;
static uint32_t g_paged_reaped_chunks[MF_SPARSE_MAX_SELECTED];
static uint32_t g_paged_reaped_n = 0U;
static uint32_t g_paged_reaped_layer = UINT32_MAX;
static uint64_t g_paged_spec_launches = 0ULL;
static uint64_t g_paged_spec_pages_prefetched = 0ULL;
static uint64_t g_paged_spec_pages_needed = 0ULL;
static uint64_t g_paged_spec_pages_hit = 0ULL;
static uint64_t g_paged_us_flush = 0ULL;
static uint64_t g_paged_us_spec_reap = 0ULL;
static uint64_t g_paged_us_pack = 0ULL;
static uint64_t g_paged_us_route = 0ULL;
static uint64_t g_paged_us_delta_io = 0ULL;
static uint64_t g_paged_us_dispatch = 0ULL;

#define MF_KVTIER_MAX_TENANTS 8U

typedef struct {
    uint64_t seq_id;
    uint64_t last_use;
    uint32_t paged_full_pages[MF_KVTIER_MAX_LAYERS];
    uint32_t indexed_pages[MF_KVTIER_MAX_LAYERS];
    uint32_t indexed_tokens[MF_KVTIER_MAX_LAYERS];
    uint32_t * page_hashes[MF_KVTIER_MAX_LAYERS];
    uint32_t page_hash_cap[MF_KVTIER_MAX_LAYERS];
    uint32_t tail_lm_page[MF_KVTIER_MAX_LAYERS];
    uint32_t tail_lm_tokens[MF_KVTIER_MAX_LAYERS];
    float tail_lm_sum[MF_KVTIER_MAX_LAYERS][MF_KVTIER_SUMMARY_DIM];
    uint32_t last_sel_n[MF_KVTIER_MAX_LAYERS];
    uint32_t last_sel_chunks[MF_KVTIER_MAX_LAYERS][MF_SPARSE_MAX_SELECTED];
    uint8_t last_was_multi_q[MF_KVTIER_MAX_LAYERS];
} mf_kvtier_tenant_t;

static mf_kvtier_tenant_t g_tenants[MF_KVTIER_MAX_TENANTS];
static uint64_t g_tenant_clock = 0ULL;
static int g_active_tenant_idx = -1;
static uint64_t g_paged_tenant_hits = 0ULL;
static uint64_t g_paged_tenant_evicts = 0ULL;

static void kvtier_tenant_free_hashes(mf_kvtier_tenant_t * t) {
    if (t == NULL) return;
    for (uint32_t l = 0U; l < MF_KVTIER_MAX_LAYERS; ++l) {
        free(t->page_hashes[l]);
        t->page_hashes[l] = NULL;
        t->page_hash_cap[l] = 0U;
        t->tail_lm_page[l] = UINT32_MAX;
        t->tail_lm_tokens[l] = 0U;
    }
}

static mf_kvtier_layer_state_t g_layers[MF_KVTIER_MAX_LAYERS];
static uint32_t g_num_layers = 0U;

/* Persistent ImportedHost GPU-BDA compact KV/mask staging buffers for sparse decode. */
static uint16_t * g_compact_k = NULL;
static uint16_t * g_compact_v = NULL;
static uint16_t * g_compact_mask = NULL;
static size_t g_compact_kv_bytes = 0U;
static size_t g_compact_mask_bytes = 0U;
static uint64_t g_compact_k_va = 0ULL;
static uint64_t g_compact_v_va = 0ULL;
static uint64_t g_compact_mask_va = 0ULL;

static uint64_t g_attn_nodes_observed = 0;
static uint64_t g_sparse_threshold_hits = 0;
static uint64_t g_moe_nodes_observed = 0;
static uint32_t g_max_n_kv_seen = 0;
static uint64_t g_pager_gpu_va = 0;
static uint64_t g_pager_l2_gpu_va = 0;
static uint64_t g_moe_gpu_va = 0;

static uint64_t g_sparse_pages_indexed = 0;
static uint64_t g_sparse_exec_dispatches = 0;
static uint64_t g_dense_bypass_dispatches = 0;
static uint64_t g_sparse_tokens_evaluated = 0;
static uint64_t g_sparse_tokens_selected = 0;

static inline float mf_f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
    const uint32_t exp = (uint32_t)(h >> 10) & 0x1FU;
    const uint32_t mant = (uint32_t)(h & 0x03FFU);
    uint32_t bits;
    if (exp == 0U) {
        if (mant == 0U) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127U - 14U;
            while ((m & 0x0400U) == 0U) {
                m <<= 1;
                e--;
            }
            m &= 0x03FFU;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31U) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + (127U - 15U)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float g_f16_to_f32_lut[65536];
static int g_f16_lut_ready = 0;

static void kvtier_ensure_f16_lut(void) {
    if (g_f16_lut_ready) return;
    for (uint32_t i = 0U; i < 65536U; ++i) {
        g_f16_to_f32_lut[i] = mf_f16_to_f32((uint16_t)i);
    }
    g_f16_lut_ready = 1;
}

static inline uint32_t kvtier_kv_row128_bytes(enum ggml_type t) {
    if (t == GGML_TYPE_Q8_0) return 136U;
    if (t == GGML_TYPE_Q4_0) return 72U;
    return 256U;
}

static inline uint32_t kvtier_kv_type_flags(enum ggml_type k_type, enum ggml_type v_type) {
    const uint32_t k_q8 = (k_type == GGML_TYPE_Q8_0) ? 4U : 0U;
    const uint32_t k_q4 = (k_type == GGML_TYPE_Q4_0) ? 8U : 0U;
    const uint32_t v_q8 = (v_type == GGML_TYPE_Q8_0) ? 128U : 0U;
    const uint32_t v_q4 = (v_type == GGML_TYPE_Q4_0) ? 256U : 0U;
    if ((k_q8 | k_q4 | v_q8 | v_q4) == 0U) return 0U;
    return 512U | k_q8 | k_q4 | v_q8 | v_q4;
}

static inline size_t kvtier_kv_row_bytes(enum ggml_type type) {
    if (type == GGML_TYPE_Q8_0) return 136U;
    if (type == GGML_TYPE_Q4_0) return 72U;
    return 128U * sizeof(uint16_t);
}

static inline bool mf_f16_is_neg_inf_or_nan(uint16_t h) {
    const uint32_t exp = (uint32_t)(h >> 10) & 0x1FU;
    if (exp != 31U) return false;
    const uint32_t mant = (uint32_t)(h & 0x03FFU);
    const uint32_t sign = (uint32_t)(h & 0x8000U);
    return (mant != 0U) || (sign != 0U);
}

static uint32_t kvtier_effective_sparse_thresh(void) {
    if (g_sparse_min_ctx_override > 0U) {
        return g_sparse_min_ctx_override;
    }
    return g_nvme_cfg.min_sparse_ctx_tokens ? g_nvme_cfg.min_sparse_ctx_tokens : 8192U;
}

bool metaflux_kvtier_sparse_exec_enabled(void) {
    if (!g_sparse_exec_checked) {
        const char * env = getenv("METAFLUX_NVME_SPARSE_EXEC");
        g_sparse_exec_flag = (env != NULL && strcmp(env, "1") == 0) ? 1 : 0;
        const char * tk_env = getenv("METAFLUX_NVME_SPARSE_TOPK");
        if (tk_env != NULL && tk_env[0] != '\0') {
            unsigned long v = strtoul(tk_env, NULL, 10);
            if (v >= 4UL && v <= (unsigned long)(MF_SPARSE_MAX_SELECTED - 8U)) {
                g_sparse_top_k_cold = (uint32_t)v;
            }
        }
        const char * mc_env = getenv("METAFLUX_NVME_SPARSE_MIN_CTX");
        if (mc_env != NULL && mc_env[0] != '\0') {
            unsigned long v = strtoul(mc_env, NULL, 10);
            if (v >= 256UL) {
                g_sparse_min_ctx_override = (uint32_t)v;
            }
        }
        g_sparse_exec_checked = 1;
    }
    return g_sparse_exec_flag != 0;
}

bool metaflux_kvtier_paged_exec_enabled(void) {
    if (!g_paged_exec_checked) {
        (void)metaflux_kvtier_sparse_exec_enabled();
        const char * env = getenv("METAFLUX_NVME_PAGED_EXEC");
        g_paged_exec_flag = (env != NULL && strcmp(env, "1") == 0) ? 1 : 0;
        const char * fc = getenv("METAFLUX_NVME_PAGED_FORCE_COLD");
        g_paged_force_cold = (fc != NULL && strcmp(fc, "1") == 0) ? 1 : 0;
        const char * sp = getenv("METAFLUX_NVME_PAGED_SPEC_PREFETCH");
        g_paged_spec_prefetch_flag = (sp != NULL && strcmp(sp, "0") == 0) ? 0 : 1;
        const char * hs = getenv("METAFLUX_NVME_PAGED_HOT_SLOTS");
        if (hs != NULL && hs[0] != '\0') {
            unsigned long v = strtoul(hs, NULL, 10);
            if (v >= 64UL && v <= 4096UL) {
                g_paged_hot_slots_req = (uint32_t)v;
            }
        }
        g_paged_exec_checked = 1;
    }
    return g_paged_exec_flag != 0;
}

static int kvtier_probe_gpu_buf_alloc(void * ctx, size_t bytes, void ** out_buf) {
    (void) ctx;
    void * base = NULL;
    uint64_t va = 0;
    if (mf_kfd_bridge_alloc(bytes, &base, &va) != 0 || base == NULL) {
        return -1;
    }
    *out_buf = base;
    return 0;
}

static void kvtier_probe_gpu_buf_free(void * ctx, void * buf, size_t bytes) {
    (void) ctx;
    if (buf != NULL) {
        mf_kfd_bridge_free(buf, bytes);
    }
}

static int kvtier_gpu_register_host(void * ctx, const void * host_ptr,
                                    size_t bytes, uint64_t * out_va) {
    (void) ctx;
    if (!metaflux_bridge_up()) {
        return -1;
    }
    return mf_kfd_bridge_register_host_range((void *) (uintptr_t) host_ptr, bytes, out_va);
}

static void kvtier_gpu_unregister_host(void * ctx, const void * host_ptr, size_t bytes) {
    (void) ctx;
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    if (host_ptr != NULL && bytes > 0U && metaflux_bridge_up()) {
        (void) mf_vk_direct_unregister_host_range(host_ptr, bytes);
    }
#else
    (void) host_ptr;
    (void) bytes;
#endif
}

static const char * kvtier_resolve_dir(void) {
    const char * dir = getenv("METAFLUX_NVME_DIR");
    return (dir != NULL && dir[0] != '\0') ? dir : ".";
}

void metaflux_kvtier_init_once(bool force_resolve) {
    if (g_nvme_resolved) {
        return;
    }
    const char * nvme_dir = getenv("METAFLUX_NVME_DIR");
    const char * nvme_tier = getenv("METAFLUX_NVME_TIER_MODE");
    const char * nvme_auto = getenv("METAFLUX_NVME_AUTO");
    const char * nvme_verbose = getenv("METAFLUX_NVME_VERBOSE");
    const char * nvme_moe = getenv("METAFLUX_NVME_MOE_TIER");
    const bool sparse_req = metaflux_kvtier_sparse_exec_enabled();
    const bool paged_req = metaflux_kvtier_paged_exec_enabled();
    const bool requested =
        force_resolve || sparse_req || paged_req ||
        (nvme_dir != NULL && nvme_dir[0] != '\0') ||
        (nvme_tier != NULL && nvme_tier[0] != '\0' && strcmp(nvme_tier, "disabled") != 0 && strcmp(nvme_tier, "0") != 0) ||
        (nvme_auto != NULL && strcmp(nvme_auto, "1") == 0) ||
        (nvme_verbose != NULL && strcmp(nvme_verbose, "1") == 0) ||
        (nvme_moe != NULL && strcmp(nvme_moe, "1") == 0);
    if (!requested) {
        return;
    }

    mf_nvme_resolve_opts_t ropts;
    memset(&ropts, 0, sizeof(ropts));
    ropts.probe.target_dir = kvtier_resolve_dir();
    ropts.probe.quick_mode = 1U;
    if (metaflux_bridge_up()) {
        ropts.probe.gpu_buf_alloc = kvtier_probe_gpu_buf_alloc;
        ropts.probe.gpu_buf_free = kvtier_probe_gpu_buf_free;
    }
    mf_nvme_policy_bounds_init_default(&ropts.bounds);
    ropts.cache_dir = getenv("METAFLUX_NVME_CACHE_DIR");
    const char * calib_env = getenv("METAFLUX_NVME_CALIBRATE");
    ropts.allow_auto_calibrate = (calib_env != NULL && strcmp(calib_env, "0") == 0) ? 0U : 1U;
    ropts.save_cache = ropts.allow_auto_calibrate;
    ropts.apply_env_overrides = 1U;

    memset(&g_nvme_cfg, 0, sizeof(g_nvme_cfg));
    memset(&g_nvme_rep, 0, sizeof(g_nvme_rep));
    if (mf_nvme_resolve_runtime_config(&ropts, &g_nvme_cfg, &g_nvme_rep) == 0) {
        g_nvme_resolved = 1;
        g_nvme_active = (g_nvme_cfg.effective_tier_mode != MF_NVME_TIER_DISABLED &&
                         g_nvme_cfg.health_state != MF_NVME_HEALTH_UNAVAILABLE) ? 1 : 0;
        char summary[512];
        mf_nvme_format_summary(&g_nvme_rep, summary, sizeof(summary));
        fprintf(stderr, "MetaFlux NVMe: %s\n", summary);
        fflush(stderr);
    }
}

const mf_nvme_optimal_config_v1 * metaflux_ggml_nvme_config(void) {
    if (!g_nvme_resolved) {
        metaflux_kvtier_init_once(true);
    }
    return g_nvme_resolved ? &g_nvme_cfg : NULL;
}

const mf_nvme_selfcheck_report_v1 * metaflux_ggml_nvme_report(void) {
    if (!g_nvme_resolved) {
        metaflux_kvtier_init_once(true);
    }
    return g_nvme_resolved ? &g_nvme_rep : NULL;
}

mf_kv_pager_t * metaflux_ggml_kv_pager(void) {
    if (g_kv_pager != NULL) {
        return g_kv_pager;
    }
    const mf_nvme_optimal_config_v1 * cfg = metaflux_ggml_nvme_config();
    if (cfg == NULL || cfg->effective_tier_mode != MF_NVME_TIER_FULL_TIERED) {
        return NULL;
    }
    mf_kv_pager_opts_t popts;
    mf_kv_pager_opts_init_default(&popts, kvtier_resolve_dir());
    popts.explicit_config = cfg;
    popts.gpu_register = kvtier_gpu_register_host;
    popts.gpu_unregister = kvtier_gpu_unregister_host;
    popts.l2_gpu_direct = 1U;
    const char * hot_mb_env = getenv("METAFLUX_NVME_HOT_POOL_MB");
    if (hot_mb_env != NULL && hot_mb_env[0] != '\0') {
        unsigned long mb = strtoul(hot_mb_env, NULL, 10);
        if (mb >= 1UL) popts.override_hot_pool_bytes = (uint64_t)mb * 1024ULL * 1024ULL;
    } else {
        popts.override_hot_pool_bytes = 4ULL * 1024ULL * 1024ULL;
    }
    if (mf_kv_pager_open(&popts, &g_kv_pager) == MF_KV_OK && g_kv_pager != NULL) {
        mf_kv_pager_stats_t pst;
        mf_kv_pager_get_stats(g_kv_pager, &pst);
        g_pager_gpu_va = pst.base_gpu_va;
        g_paged_hot_slot_count = pst.hot_slot_count;
        g_paged_hot_pool_bytes = pst.hot_pool_bytes;
        g_paged_l2_slot_count = (pst.hot_slot_count > 0U && pst.hot_pool_bytes > 0ULL)
                                    ? (uint32_t)(pst.l2_cache_bytes / (pst.hot_pool_bytes / pst.hot_slot_count))
                                    : 0U;
    } else {
        g_kv_pager = NULL;
    }
    return g_kv_pager;
}

mf_kv_sparse_router_t * metaflux_ggml_kv_sparse_router(void) {
    if (g_kv_router != NULL) {
        return g_kv_router;
    }
    mf_kv_pager_t * pager = metaflux_ggml_kv_pager();
    if (pager == NULL) {
        return NULL;
    }
    mf_kv_sparse_router_opts_t ropts;
    mf_kv_sparse_router_opts_init_default(&ropts, MF_KVTIER_SUMMARY_DIM, MF_KVTIER_PAGE_TOKENS);
    ropts.sink_pages = 2U;
    ropts.recent_pages = 6U;
    ropts.min_sparse_ctx_tokens = kvtier_effective_sparse_thresh();
    if (mf_kv_sparse_router_create(&ropts, pager, &g_kv_router) != MF_KV_OK) {
        g_kv_router = NULL;
    } else if (g_kv_router != NULL) {
        mf_kv_sparse_router_set_approx_scores(g_kv_router, 1);
    }
    return g_kv_router;
}

mf_moe_tier_t * metaflux_ggml_moe_tier(uint32_t num_layers,
                                       uint32_t num_experts,
                                       uint32_t expert_bytes) {
    if (num_layers < 64U) num_layers = 64U;
    if (num_experts == 0U) num_experts = 8U;
    if (expert_bytes < 65536U) expert_bytes = 65536U;

    /* Reuse an existing bucket that fits (num_experts, expert_bytes). */
    for (uint32_t b = 0U; b < g_moe_num_buckets; ++b) {
        if (g_moe_buckets[b].tier != NULL &&
            num_experts <= g_moe_buckets[b].max_experts &&
            expert_bytes <= g_moe_buckets[b].expert_bytes_aligned) {
            return g_moe_buckets[b].tier;
        }
    }
    if (g_moe_num_buckets >= MF_KVTIER_MOE_BUCKETS) {
        return g_moe_tier;
    }

    const mf_nvme_optimal_config_v1 * cfg = metaflux_ggml_nvme_config();
    if (cfg == NULL || cfg->effective_tier_mode != MF_NVME_TIER_FULL_TIERED) {
        return NULL;
    }

    uint32_t hot_slots = (num_experts < 8U) ? num_experts : 8U;
    const char * hs_env = getenv("METAFLUX_NVME_MOE_HOT_SLOTS");
    if (hs_env != NULL && hs_env[0] != '\0') {
        unsigned long v = strtoul(hs_env, NULL, 10);
        if (v >= 2UL && v <= 256UL) hot_slots = (uint32_t)v;
    }

    char bucket_dir[512];
    const char * base_dir = kvtier_resolve_dir();
    if (g_moe_num_buckets == 0U) {
        snprintf(bucket_dir, sizeof(bucket_dir), "%s", base_dir);
    } else {
        snprintf(bucket_dir, sizeof(bucket_dir), "%s/moe_b%u", base_dir, g_moe_num_buckets);
        (void)mkdir(bucket_dir, 0755);
    }

    mf_moe_tier_opts_t mopts;
    mf_moe_tier_opts_init_default(&mopts, bucket_dir,
                                  num_layers, num_experts, expert_bytes);
    mopts.explicit_config = cfg;
    mopts.gpu_register = kvtier_gpu_register_host;
    mopts.gpu_unregister = kvtier_gpu_unregister_host;
    mopts.hot_expert_slots = hot_slots;
    {
        unsigned long moe_l2_mb = 128UL;
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
        const long phys_pages = sysconf(_SC_PHYS_PAGES);
        const long page_sz = sysconf(_SC_PAGE_SIZE);
        if (phys_pages > 0L && page_sz > 0L) {
            const uint64_t total_ram = (uint64_t)phys_pages * (uint64_t)page_sz;
            if (total_ram >= 28ULL * 1024ULL * 1024ULL * 1024ULL) {
                moe_l2_mb = 512UL;
            } else if (total_ram >= 16ULL * 1024ULL * 1024ULL * 1024ULL) {
                moe_l2_mb = 256UL;
            }
        }
#endif
        const char * ml2_env = getenv("METAFLUX_NVME_MOE_L2_MB");
        if (ml2_env != NULL && ml2_env[0] != '\0') {
            moe_l2_mb = strtoul(ml2_env, NULL, 10);
            if (moe_l2_mb > 4096UL) moe_l2_mb = 4096UL;
        }
        mopts.l2_cache_bytes = (uint64_t)moe_l2_mb * 1024ULL * 1024ULL;
        mopts.l2_gpu_direct = 1U;
        const char * ml2_gd = getenv("METAFLUX_NVME_MOE_L2_GPU_DIRECT");
        if (ml2_gd != NULL && ml2_gd[0] == '0') {
            mopts.l2_gpu_direct = 0U;
        }
    }
    void * l1_bo_host = NULL;
    uint64_t l1_bo_va = 0ULL;
    size_t l1_bo_bytes = 0U;
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    if (mopts.l2_gpu_direct && metaflux_bridge_up()) {
        const size_t exp_al = ((size_t)expert_bytes + 4095U) & ~((size_t)4095U);
        const size_t try_bytes = (size_t)hot_slots * exp_al;
        if (try_bytes > 0U && try_bytes <= (64ULL * 1024ULL * 1024ULL) &&
            mf_vk_direct_alloc_host_cached(try_bytes, &l1_bo_host, &l1_bo_va) == 0 &&
            l1_bo_host != NULL && l1_bo_va != 0ULL) {
            l1_bo_bytes = try_bytes;
            mopts.l1_external_host_ptr = l1_bo_host;
            mopts.l1_external_gpu_va = l1_bo_va;
            mopts.l1_promote_threshold = 2U;
        }
    }
#endif
    mf_moe_tier_t * tier = NULL;
    if (mf_moe_tier_open(&mopts, &tier) == MF_KV_OK && tier != NULL) {
        mf_moe_tier_stats_t mst;
        mf_moe_tier_get_stats(tier, &mst);
        mf_kvtier_moe_bucket_t * bk = &g_moe_buckets[g_moe_num_buckets++];
        bk->tier = tier;
        bk->max_experts = mst.num_experts_per_layer;
        bk->expert_bytes_aligned = mst.expert_bytes_aligned;
        bk->base_gpu_va = mst.base_gpu_va;
        bk->l1_bo_host = l1_bo_host;
        bk->l1_bo_bytes = l1_bo_bytes;
        if (g_moe_tier == NULL) {
            g_moe_tier = tier;
            g_moe_gpu_va = mst.base_gpu_va;
        }
        return tier;
    }
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    if (l1_bo_host != NULL && l1_bo_bytes > 0U) {
        mf_vk_direct_free(l1_bo_host, l1_bo_bytes);
    }
#endif
    return NULL;
}

static bool kvtier_ensure_compact_buffers(size_t need_kv_bytes, size_t need_mask_bytes) {
    if (!metaflux_bridge_up()) return false;
    const size_t align = 4096U;
    const size_t kv_aligned = (need_kv_bytes + align - 1U) & ~(align - 1U);
    const size_t mask_aligned = (need_mask_bytes + align - 1U) & ~(align - 1U);

    if (g_compact_k != NULL && g_compact_kv_bytes >= kv_aligned &&
        g_compact_mask != NULL && g_compact_mask_bytes >= mask_aligned) {
        return true;
    }

    if (g_compact_k != NULL) { free(g_compact_k); g_compact_k = NULL; g_compact_k_va = 0ULL; }
    if (g_compact_v != NULL) { free(g_compact_v); g_compact_v = NULL; g_compact_v_va = 0ULL; }
    if (g_compact_mask != NULL) { free(g_compact_mask); g_compact_mask = NULL; g_compact_mask_va = 0ULL; }
    g_compact_kv_bytes = 0U;
    g_compact_mask_bytes = 0U;

    void * pk = NULL;
    void * pv = NULL;
    void * pm = NULL;
    if (posix_memalign(&pk, align, kv_aligned) != 0 ||
        posix_memalign(&pv, align, kv_aligned) != 0 ||
        posix_memalign(&pm, align, mask_aligned) != 0) {
        free(pk);
        free(pv);
        free(pm);
        return false;
    }
    memset(pk, 0, kv_aligned);
    memset(pv, 0, kv_aligned);
    memset(pm, 0, mask_aligned);

    uint64_t k_va = 0ULL, v_va = 0ULL, m_va = 0ULL;
    if (mf_kfd_bridge_register_host_range(pk, kv_aligned, &k_va) != 0 ||
        mf_kfd_bridge_register_host_range(pv, kv_aligned, &v_va) != 0 ||
        mf_kfd_bridge_register_host_range(pm, mask_aligned, &m_va) != 0 ||
        k_va == 0ULL || v_va == 0ULL || m_va == 0ULL) {
        free(pk);
        free(pv);
        free(pm);
        return false;
    }
    g_compact_k = (uint16_t *)pk;
    g_compact_v = (uint16_t *)pv;
    g_compact_mask = (uint16_t *)pm;
    g_compact_kv_bytes = kv_aligned;
    g_compact_mask_bytes = mask_aligned;
    g_compact_k_va = k_va;
    g_compact_v_va = v_va;
    g_compact_mask_va = m_va;
    return true;
}

static mf_kvtier_layer_state_t * kvtier_find_or_add_layer(const void * k_base) {
    for (uint32_t i = 0U; i < g_num_layers; ++i) {
        if (g_layers[i].k_base == k_base) {
            return &g_layers[i];
        }
    }
    if (g_num_layers >= MF_KVTIER_MAX_LAYERS) {
        return NULL;
    }
    mf_kvtier_layer_state_t * st = &g_layers[g_num_layers];
    memset(st, 0, sizeof(*st));
    st->k_base = k_base;
    st->layer_id = g_num_layers;
    g_num_layers++;
    return st;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static int kvtier_lm_simd_ok(void);

__attribute__((target("avx2")))
static bool kvtier_mask_range_all_zero_avx2(const uint16_t * m, uint32_t count) {
    const uint8_t * p = (const uint8_t *)m;
    const size_t nbytes = (size_t)count * sizeof(uint16_t);
    size_t i = 0U;
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    for (; i + 64U <= nbytes; i += 64U) {
        acc0 = _mm256_or_si256(acc0, _mm256_loadu_si256((const __m256i *)(p + i)));
        acc1 = _mm256_or_si256(acc1, _mm256_loadu_si256((const __m256i *)(p + i + 32U)));
    }
    __m256i acc = _mm256_or_si256(acc0, acc1);
    for (; i + 32U <= nbytes; i += 32U) {
        acc = _mm256_or_si256(acc, _mm256_loadu_si256((const __m256i *)(p + i)));
    }
    if (!_mm256_testz_si256(acc, acc)) {
        return false;
    }
    for (; i < nbytes; ++i) {
        if (p[i] != 0U) return false;
    }
    return true;
}
#endif

static bool kvtier_mask_range_all_zero_row(const uint16_t * m, uint32_t count) {
    if (m == NULL || count == 0U) {
        return true;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (kvtier_lm_simd_ok()) {
        return kvtier_mask_range_all_zero_avx2(m, count);
    }
#endif
    const uint64_t * s64 = (const uint64_t *)m;
    const uint32_t n64 = count / 4U;
    uint64_t or_bits = 0ULL;
    for (uint32_t i = 0U; i < n64; ++i) {
        uint64_t v64;
        memcpy(&v64, s64 + i, sizeof(v64));
        or_bits |= v64;
    }
    if (or_bits != 0ULL) return false;
    for (uint32_t i = n64 * 4U; i < count; ++i) {
        if (m[i] != 0U) return false;
    }
    return true;
}

static bool kvtier_mask_range_all_zero(const struct ggml_tensor * mask, uint32_t count) {
    if (mask == NULL || mask->data == NULL || count == 0U) {
        return true;
    }
    return kvtier_mask_range_all_zero_row((const uint16_t *)mask->data, count);
}

static uint32_t kvtier_count_valid_tokens_row(const uint16_t * m, uint32_t n_kv) {
    if (m == NULL || n_kv == 0U) {
        return n_kv;
    }
    if (!mf_f16_is_neg_inf_or_nan(m[n_kv - 1U])) {
        return n_kv;
    }
    /* Find last page containing at least one unmasked token. */
    uint32_t last_valid = 0U;
    uint32_t p = (n_kv + MF_KVTIER_PAGE_TOKENS - 1U) / MF_KVTIER_PAGE_TOKENS;
    while (p > 0U) {
        p--;
        const uint32_t t0 = p * MF_KVTIER_PAGE_TOKENS;
        uint32_t t1 = t0 + MF_KVTIER_PAGE_TOKENS;
        if (t1 > n_kv) t1 = n_kv;
        if (!mf_f16_is_neg_inf_or_nan(m[t0])) {
            uint32_t t = t1;
            while (t > t0 && mf_f16_is_neg_inf_or_nan(m[t - 1U])) {
                t--;
            }
            last_valid = t;
            break;
        }
    }
    return last_valid;
}

static uint32_t kvtier_count_valid_tokens(const struct ggml_tensor * mask, uint32_t n_kv) {
    if (mask == NULL || mask->data == NULL || n_kv == 0U) {
        return n_kv;
    }
    return kvtier_count_valid_tokens_row((const uint16_t *)mask->data, n_kv);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static void kvtier_accum_q8_d128_s4_avx2(const uint8_t * head_base, size_t nb1,
                                         uint32_t t0, uint32_t t1,
                                         const float * lut, float * dst) {
    __m256 a0 = _mm256_loadu_ps(dst + 0U);
    __m256 a1 = _mm256_loadu_ps(dst + 8U);
    __m256 a2 = _mm256_loadu_ps(dst + 16U);
    __m256 a3 = _mm256_loadu_ps(dst + 24U);
    for (uint32_t t = t0; t < t1; ++t) {
        const uint8_t * row = head_base + (size_t)t * nb1;
        uint16_t d0, d1, d2, d3;
        memcpy(&d0, row + 0U, sizeof(d0));
        memcpy(&d1, row + 34U, sizeof(d1));
        memcpy(&d2, row + 68U, sizeof(d2));
        memcpy(&d3, row + 102U, sizeof(d3));
        __m256i q0 = _mm256_srai_epi32(_mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(row + 2U)), 24), 24);
        __m256i q1 = _mm256_srai_epi32(_mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(row + 36U)), 24), 24);
        __m256i q2 = _mm256_srai_epi32(_mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(row + 70U)), 24), 24);
        __m256i q3 = _mm256_srai_epi32(_mm256_slli_epi32(_mm256_loadu_si256((const __m256i *)(row + 104U)), 24), 24);
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(lut[d0]), _mm256_cvtepi32_ps(q0), a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(lut[d1]), _mm256_cvtepi32_ps(q1), a1);
        a2 = _mm256_fmadd_ps(_mm256_set1_ps(lut[d2]), _mm256_cvtepi32_ps(q2), a2);
        a3 = _mm256_fmadd_ps(_mm256_set1_ps(lut[d3]), _mm256_cvtepi32_ps(q3), a3);
    }
    _mm256_storeu_ps(dst + 0U, a0);
    _mm256_storeu_ps(dst + 8U, a1);
    _mm256_storeu_ps(dst + 16U, a2);
    _mm256_storeu_ps(dst + 24U, a3);
}

__attribute__((target("avx2,f16c")))
static void kvtier_accum_f16_d128_s4_avx2(const uint8_t * head_base, size_t nb1,
                                          uint32_t t0, uint32_t t1, float * dst) {
    __m256 a0 = _mm256_loadu_ps(dst + 0U);
    __m256 a1 = _mm256_loadu_ps(dst + 8U);
    __m256 a2 = _mm256_loadu_ps(dst + 16U);
    __m256 a3 = _mm256_loadu_ps(dst + 24U);
    for (uint32_t t = t0; t < t1; ++t) {
        const uint16_t * r = (const uint16_t *)(head_base + (size_t)t * nb1);
        __m128i h0 = _mm_setr_epi16((short)r[0], (short)r[4], (short)r[8], (short)r[12],
                                    (short)r[16], (short)r[20], (short)r[24], (short)r[28]);
        __m128i h1 = _mm_setr_epi16((short)r[32], (short)r[36], (short)r[40], (short)r[44],
                                    (short)r[48], (short)r[52], (short)r[56], (short)r[60]);
        __m128i h2 = _mm_setr_epi16((short)r[64], (short)r[68], (short)r[72], (short)r[76],
                                    (short)r[80], (short)r[84], (short)r[88], (short)r[92]);
        __m128i h3 = _mm_setr_epi16((short)r[96], (short)r[100], (short)r[104], (short)r[108],
                                    (short)r[112], (short)r[116], (short)r[120], (short)r[124]);
        a0 = _mm256_add_ps(a0, _mm256_cvtph_ps(h0));
        a1 = _mm256_add_ps(a1, _mm256_cvtph_ps(h1));
        a2 = _mm256_add_ps(a2, _mm256_cvtph_ps(h2));
        a3 = _mm256_add_ps(a3, _mm256_cvtph_ps(h3));
    }
    _mm256_storeu_ps(dst + 0U, a0);
    _mm256_storeu_ps(dst + 8U, a1);
    _mm256_storeu_ps(dst + 16U, a2);
    _mm256_storeu_ps(dst + 24U, a3);
}

static int kvtier_lm_simd_ok(void) {
    static int ok = -1;
    if (ok < 0) {
        __builtin_cpu_init();
        ok = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
              __builtin_cpu_supports("f16c"))
                 ? 1
                 : 0;
    }
    return ok;
}
#endif

static void kvtier_accum_landmark_range(const struct ggml_tensor * k, uint32_t d,
                                        uint32_t n_head_kv, uint32_t t0, uint32_t t1,
                                        float sum_lm[MF_KVTIER_SUMMARY_DIM]) {
    if (t1 <= t0 || n_head_kv == 0U || d == 0U) return;

    const uint32_t heads_used = (n_head_kv <= MF_KVTIER_SUMMARY_DIM) ? n_head_kv : MF_KVTIER_SUMMARY_DIM;
    const uint32_t slice = MF_KVTIER_SUMMARY_DIM / heads_used;
    const uint32_t stride = (d >= slice && slice > 0U) ? (d / slice) : 1U;
    const uint8_t * k_bytes = (const uint8_t *)k->data;
    const size_t nb1 = k->nb[1];
    const size_t nb2 = k->nb[2];

    kvtier_ensure_f16_lut();
    const float * lut = g_f16_to_f32_lut;
    const bool is_q8 = (k->type == GGML_TYPE_Q8_0);
    const bool is_q4 = (k->type == GGML_TYPE_Q4_0);
    const bool fast_d128 = (d == 128U && slice >= 4U && (slice & 3U) == 0U &&
                            (slice * stride) == 128U && (32U % stride) == 0U);
    const uint32_t per_blk = fast_d128 ? (slice >> 2U) : 0U;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool simd_s4 = (d == 128U && slice == 32U && stride == 4U && kvtier_lm_simd_ok());
#endif

    for (uint32_t g = 0U; g < heads_used; ++g) {
        float * dst = sum_lm + g * slice;
        const uint8_t * head_base = k_bytes + (size_t)g * nb2;
        if (is_q8) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (simd_s4) {
                kvtier_accum_q8_d128_s4_avx2(head_base, nb1, t0, t1, lut, dst);
            } else
#endif
            if (fast_d128) {
                for (uint32_t t = t0; t < t1; ++t) {
                    const uint8_t * row = head_base + (size_t)t * nb1;
                    for (uint32_t b = 0U; b < 4U; ++b) {
                        const uint8_t * blk = row + (size_t)b * 34U;
                        uint16_t d_bits;
                        memcpy(&d_bits, blk, sizeof(d_bits));
                        const float sc = lut[d_bits];
                        const int8_t * qs = (const int8_t *)(blk + 2U);
                        float * out_b = dst + b * per_blk;
                        for (uint32_t s = 0U; s < per_blk; ++s) {
                            out_b[s] += sc * (float)qs[s * stride];
                        }
                    }
                }
            } else {
                for (uint32_t t = t0; t < t1; ++t) {
                    const uint8_t * row = head_base + (size_t)t * nb1;
                    float scales[4];
                    for (uint32_t b = 0U; b < 4U; ++b) {
                        uint16_t d_bits;
                        memcpy(&d_bits, row + (size_t)b * 34U, sizeof(d_bits));
                        scales[b] = lut[d_bits];
                    }
                    for (uint32_t j = 0U; j < slice; ++j) {
                        const uint32_t c = (j * stride < d) ? (j * stride) : (d - 1U);
                        const uint32_t blk_i = c >> 5U;
                        dst[j] += scales[blk_i] * (float)((int8_t)row[(size_t)blk_i * 34U + 2U + (c & 31U)]);
                    }
                }
            }
        } else if (is_q4) {
            for (uint32_t t = t0; t < t1; ++t) {
                const uint8_t * row = head_base + (size_t)t * nb1;
                float scales[4];
                for (uint32_t b = 0U; b < 4U; ++b) {
                    uint16_t d_bits;
                    memcpy(&d_bits, row + (size_t)b * 18U, sizeof(d_bits));
                    scales[b] = lut[d_bits];
                }
                for (uint32_t j = 0U; j < slice; ++j) {
                    const uint32_t c = (j * stride < d) ? (j * stride) : (d - 1U);
                    const uint32_t blk_i = c >> 5U;
                    const uint32_t off = c & 31U;
                    const uint8_t bv = row[(size_t)blk_i * 18U + 2U + (off & 15U)];
                    const int qi = (int)((off < 16U) ? (bv & 0x0FU) : (bv >> 4U)) - 8;
                    dst[j] += scales[blk_i] * (float)qi;
                }
            }
        } else {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (simd_s4) {
                kvtier_accum_f16_d128_s4_avx2(head_base, nb1, t0, t1, dst);
            } else
#endif
            if (fast_d128) {
                for (uint32_t t = t0; t < t1; ++t) {
                    const uint16_t * row = (const uint16_t *)(head_base + (size_t)t * nb1);
                    for (uint32_t j = 0U; j < slice; ++j) {
                        dst[j] += lut[row[j * stride]];
                    }
                }
            } else {
                for (uint32_t t = t0; t < t1; ++t) {
                    const uint16_t * row = (const uint16_t *)(head_base + (size_t)t * nb1);
                    for (uint32_t j = 0U; j < slice; ++j) {
                        const uint32_t c = (j * stride < d) ? (j * stride) : (d - 1U);
                        dst[j] += lut[row[c]];
                    }
                }
            }
        }
    }
}

static void kvtier_build_page_landmark(const struct ggml_tensor * k, uint32_t d,
                                       uint32_t n_head_kv, uint32_t t0, uint32_t t1,
                                       float out_lm[MF_KVTIER_SUMMARY_DIM]) {
    memset(out_lm, 0, sizeof(float) * MF_KVTIER_SUMMARY_DIM);
    if (t1 <= t0 || n_head_kv == 0U || d == 0U) return;
    kvtier_accum_landmark_range(k, d, n_head_kv, t0, t1, out_lm);
    const uint32_t heads_used = (n_head_kv <= MF_KVTIER_SUMMARY_DIM) ? n_head_kv : MF_KVTIER_SUMMARY_DIM;
    const uint32_t used_dims = heads_used * (MF_KVTIER_SUMMARY_DIM / heads_used);
    const float inv_tok = 1.0f / (float)(t1 - t0);
    for (uint32_t j = 0U; j < used_dims; ++j) {
        out_lm[j] *= inv_tok;
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
static void kvtier_build_q_lm_d128_s4_avx512(const uint8_t * q_bytes, size_t nb2,
                                             uint32_t heads_used, uint32_t gqa_ratio,
                                             float inv_grp,
                                             float out_q[MF_KVTIER_SUMMARY_DIM]) {
    const __m512 v_inv = _mm512_set1_ps(inv_grp);
    const __m512i idx_lo = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28,
                                             0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i idx_hi = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0,
                                             0, 4, 8, 12, 16, 20, 24, 28);
    for (uint32_t g = 0U; g < heads_used; ++g) {
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        const uint32_t h_base = g * gqa_ratio;
        for (uint32_t r = 0U; r < gqa_ratio; ++r) {
            const float * row = (const float *)(q_bytes + (size_t)(h_base + r) * nb2);
            if (r + 1U < gqa_ratio) {
                const uint8_t * nxt = q_bytes + (size_t)(h_base + r + 1U) * nb2;
                __builtin_prefetch(nxt + 0U, 0, 0);
                __builtin_prefetch(nxt + 64U, 0, 0);
                __builtin_prefetch(nxt + 128U, 0, 0);
                __builtin_prefetch(nxt + 192U, 0, 0);
                __builtin_prefetch(nxt + 256U, 0, 0);
                __builtin_prefetch(nxt + 320U, 0, 0);
                __builtin_prefetch(nxt + 384U, 0, 0);
                __builtin_prefetch(nxt + 448U, 0, 0);
            }
            const __m512 z0 = _mm512_loadu_ps(row + 0U);
            const __m512 z1 = _mm512_loadu_ps(row + 16U);
            const __m512 z2 = _mm512_loadu_ps(row + 32U);
            const __m512 z3 = _mm512_loadu_ps(row + 48U);
            const __m512 p0 = _mm512_permutex2var_ps(z0, idx_lo, z1);
            const __m512 p1 = _mm512_permutex2var_ps(z2, idx_hi, z3);
            a0 = _mm512_add_ps(a0, _mm512_mask_mov_ps(p0, (__mmask16)0xFF00U, p1));

            const __m512 z4 = _mm512_loadu_ps(row + 64U);
            const __m512 z5 = _mm512_loadu_ps(row + 80U);
            const __m512 z6 = _mm512_loadu_ps(row + 96U);
            const __m512 z7 = _mm512_loadu_ps(row + 112U);
            const __m512 p2 = _mm512_permutex2var_ps(z4, idx_lo, z5);
            const __m512 p3 = _mm512_permutex2var_ps(z6, idx_hi, z7);
            a1 = _mm512_add_ps(a1, _mm512_mask_mov_ps(p2, (__mmask16)0xFF00U, p3));
        }
        float * dst = out_q + g * 32U;
        _mm512_storeu_ps(dst + 0U, _mm512_mul_ps(a0, v_inv));
        _mm512_storeu_ps(dst + 16U, _mm512_mul_ps(a1, v_inv));
    }
}

__attribute__((target("avx2")))
static void kvtier_build_q_lm_d128_s4_avx2(const uint8_t * q_bytes, size_t nb2,
                                           uint32_t heads_used, uint32_t gqa_ratio,
                                           float inv_grp,
                                           float out_q[MF_KVTIER_SUMMARY_DIM]) {
    const __m256 v_inv = _mm256_set1_ps(inv_grp);
    for (uint32_t g = 0U; g < heads_used; ++g) {
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        const uint32_t h_base = g * gqa_ratio;
        for (uint32_t r = 0U; r < gqa_ratio; ++r) {
            const float * row = (const float *)(q_bytes + (size_t)(h_base + r) * nb2);
            if (r + 1U < gqa_ratio) {
                const uint8_t * nxt = q_bytes + (size_t)(h_base + r + 1U) * nb2;
                __builtin_prefetch(nxt + 0U, 0, 0);
                __builtin_prefetch(nxt + 64U, 0, 0);
                __builtin_prefetch(nxt + 128U, 0, 0);
                __builtin_prefetch(nxt + 192U, 0, 0);
                __builtin_prefetch(nxt + 256U, 0, 0);
                __builtin_prefetch(nxt + 320U, 0, 0);
                __builtin_prefetch(nxt + 384U, 0, 0);
                __builtin_prefetch(nxt + 448U, 0, 0);
            }
            a0 = _mm256_add_ps(a0, _mm256_set_ps(row[28], row[24], row[20], row[16],
                                                 row[12], row[8], row[4], row[0]));
            a1 = _mm256_add_ps(a1, _mm256_set_ps(row[60], row[56], row[52], row[48],
                                                 row[44], row[40], row[36], row[32]));
            a2 = _mm256_add_ps(a2, _mm256_set_ps(row[92], row[88], row[84], row[80],
                                                 row[76], row[72], row[68], row[64]));
            a3 = _mm256_add_ps(a3, _mm256_set_ps(row[124], row[120], row[116], row[112],
                                                 row[108], row[104], row[100], row[96]));
        }
        float * dst = out_q + g * 32U;
        _mm256_storeu_ps(dst + 0U, _mm256_mul_ps(a0, v_inv));
        _mm256_storeu_ps(dst + 8U, _mm256_mul_ps(a1, v_inv));
        _mm256_storeu_ps(dst + 16U, _mm256_mul_ps(a2, v_inv));
        _mm256_storeu_ps(dst + 24U, _mm256_mul_ps(a3, v_inv));
    }
}
#endif

static void kvtier_build_query_landmark_row(const uint8_t * q_bytes, size_t nb2,
                                            uint32_t d, uint32_t n_head, uint32_t n_head_kv,
                                            float out_q[MF_KVTIER_SUMMARY_DIM]) {
    if (q_bytes == NULL || n_head == 0U || n_head_kv == 0U || d == 0U) {
        memset(out_q, 0, sizeof(float) * MF_KVTIER_SUMMARY_DIM);
        return;
    }

    const uint32_t heads_used = (n_head_kv <= MF_KVTIER_SUMMARY_DIM) ? n_head_kv : MF_KVTIER_SUMMARY_DIM;
    const uint32_t slice = MF_KVTIER_SUMMARY_DIM / heads_used;
    const uint32_t stride = (d >= slice && slice > 0U) ? (d / slice) : 1U;
    const uint32_t gqa_ratio = (n_head >= n_head_kv) ? (n_head / n_head_kv) : 1U;
    const float inv_grp = 1.0f / (float)gqa_ratio;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (d == 128U && heads_used == 4U && slice == 32U && stride == 4U) {
        if (kvtier_nt_mode() == 2) {
            kvtier_build_q_lm_d128_s4_avx512(q_bytes, nb2, heads_used, gqa_ratio, inv_grp, out_q);
            return;
        }
        if (kvtier_lm_simd_ok()) {
            kvtier_build_q_lm_d128_s4_avx2(q_bytes, nb2, heads_used, gqa_ratio, inv_grp, out_q);
            return;
        }
    }
#endif
    memset(out_q, 0, sizeof(float) * MF_KVTIER_SUMMARY_DIM);

    const bool fast_q = (d == 128U && (slice * stride) == 128U);
    for (uint32_t g = 0U; g < heads_used; ++g) {
        float * dst = out_q + g * slice;
        if (fast_q) {
            for (uint32_t r = 0U; r < gqa_ratio; ++r) {
                const uint32_t h = g * gqa_ratio + r;
                const float * row = (const float *)(q_bytes + (size_t)h * nb2);
                for (uint32_t j = 0U; j < slice; ++j) {
                    dst[j] += row[j * stride];
                }
            }
        } else {
            for (uint32_t r = 0U; r < gqa_ratio; ++r) {
                const uint32_t h = g * gqa_ratio + r;
                const float * row = (const float *)(q_bytes + (size_t)h * nb2);
                for (uint32_t j = 0U; j < slice; ++j) {
                    const uint32_t c = (j * stride < d) ? (j * stride) : (d - 1U);
                    dst[j] += row[c];
                }
            }
        }
        for (uint32_t j = 0U; j < slice; ++j) {
            dst[j] *= inv_grp;
        }
    }
}

static void kvtier_build_query_landmark(const struct ggml_tensor * q, uint32_t d,
                                        uint32_t n_head, uint32_t n_head_kv,
                                        float out_q[MF_KVTIER_SUMMARY_DIM]) {
    if (q == NULL || q->data == NULL) {
        memset(out_q, 0, sizeof(float) * MF_KVTIER_SUMMARY_DIM);
        return;
    }
    kvtier_build_query_landmark_row((const uint8_t *)q->data, q->nb[2], d, n_head, n_head_kv, out_q);
}

static void kvtier_build_query_landmark_nq(const struct ggml_tensor * q, uint32_t d,
                                           uint32_t n_head, uint32_t n_head_kv,
                                           uint32_t n_q,
                                           float out_q[MF_KVTIER_SUMMARY_DIM]) {
    if (n_q <= 1U) {
        kvtier_build_query_landmark(q, d, n_head, n_head_kv, out_q);
        return;
    }
    const uint8_t * base = (const uint8_t *)q->data;
    kvtier_build_query_landmark_row(base, q->nb[2], d, n_head, n_head_kv, out_q);
    float tmp[MF_KVTIER_SUMMARY_DIM];
    for (uint32_t qi = 1U; qi < n_q; ++qi) {
        kvtier_build_query_landmark_row(base + (size_t)qi * q->nb[1], q->nb[2],
                                        d, n_head, n_head_kv, tmp);
        for (uint32_t j = 0U; j < MF_KVTIER_SUMMARY_DIM; ++j) {
            out_q[j] += tmp[j];
        }
    }
    const float inv_nq = 1.0f / (float)n_q;
    for (uint32_t j = 0U; j < MF_KVTIER_SUMMARY_DIM; ++j) {
        out_q[j] *= inv_nq;
    }
}

static void kvtier_sort_chunks_asc(uint32_t * arr, uint32_t count) {
    for (uint32_t i = 1U; i < count; ++i) {
        uint32_t v = arr[i];
        uint32_t j = i;
        while (j > 0U && arr[j - 1U] > v) {
            arr[j] = arr[j - 1U];
            j--;
        }
        arr[j] = v;
    }
}

static void * kvtier_spec_worker_fn(void * arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&g_spec_mu);
        while (g_spec_job_state == 0 && !g_spec_thr_stop) {
            pthread_cond_wait(&g_spec_cv, &g_spec_mu);
        }
        if (g_spec_thr_stop) {
            pthread_mutex_unlock(&g_spec_mu);
            break;
        }
        g_spec_job_state = 2;
        const uint32_t sn = g_spec_req_n;
        const uint32_t nl = g_spec_req_layer;
        const uint64_t spec_seq = g_spec_req_seq_id;
        mf_vkv_page_id_t pids[MF_SPARSE_MAX_SELECTED];
        if (sn > 0U) {
            memcpy(pids, g_spec_req_pids, (size_t)sn * sizeof(mf_vkv_page_id_t));
        }
        const uint32_t ru_n = g_spec_ru_n;
        const uint32_t ru_layer = g_spec_ru_layer;
        const uint32_t ru_base_n = g_spec_ru_base_n;
        const uint32_t ru_cap = g_spec_ru_cap;
        const uint32_t ru_full_pages = g_spec_ru_full_pages;
        const uint32_t ru_l2_keep = g_spec_ru_l2_keep;
        mf_vkv_page_id_t ru_pids[MF_SPARSE_MAX_SELECTED];
        if (ru_n > 0U) {
            memcpy(ru_pids, g_spec_ru_pids, (size_t)ru_n * sizeof(mf_vkv_page_id_t));
        }
        mf_kv_l2_copy_batch_t l2_ins = g_spec_l2_ins;
        g_spec_l2_ins.count = 0U;
        mf_kv_pager_t * pager = g_kv_pager;
        pthread_mutex_unlock(&g_spec_mu);

        /* Complete deferred cold-miss Slab->L2 inserts first (off the main decode critical path)
         * so hot-slab copy-out pins are released before Layer L+1 speculative prefetch runs. */
        if (pager != NULL && l2_ins.count > 0U) {
            mf_kv_pager_complete_l2_insert(pager, &l2_ins);
        }

        int launched = 0;
        int reaped = 0;
        if (pager != NULL && sn > 0U &&
            mf_kv_pager_begin_prefetch(pager, pids, sn, 0ULL, &g_paged_spec_ph) == MF_KV_OK) {
            launched = 1;
            /* Complete io_uring CQE reaping, L2 population, and unpin right here in the
             * background worker while the GPU executes Layer L's FFN + Layer L+1 QKV (~1.6 ms),
             * eliminating synchronous spec_reap + L2-insert stalls on the main decode thread! */
            if (mf_kv_pager_finish_prefetch_unpin(pager, &g_paged_spec_ph) == MF_KV_OK) {
                reaped = 1;
            }
        }
        /* Offload runner-up selection from main decode thread to background spec_worker
         * (safe because ru_layer == cur_l != next_l for multi-layer models): promote all
         * score-ranked L2-warm/resident runner-ups (0 extra NVMe DMA; L2->Slab copy hides
         * behind GPU FFN) while strictly bounding cold NVMe-miss promotions to ru_l2_keep. */
        if (pager != NULL && ru_n > 0U && ru_layer < MF_KVTIER_MAX_LAYERS &&
            ru_base_n < ru_cap) {
            uint32_t save_n = ru_base_n;
            const uint32_t max_add = (ru_cap < MF_SPARSE_MAX_SELECTED ? ru_cap : MF_SPARSE_MAX_SELECTED) - save_n;
            mf_vkv_page_id_t chosen[MF_SPARSE_MAX_SELECTED];
            const uint32_t cn = mf_kv_pager_select_spec_runners(
                pager, ru_pids, ru_n, max_add, ru_l2_keep, chosen);
            for (uint32_t i = 0U; i < cn && save_n < ru_cap &&
                                  save_n < MF_SPARSE_MAX_SELECTED; ++i) {
                if (chosen[i].chunk_idx < ru_full_pages) {
                    g_paged_last_sel[ru_layer][save_n++] = chosen[i];
                }
            }
            g_paged_last_sel_n[ru_layer] = save_n;
        }
        /* Pre-warm Layer L+1's compact landmark slice into shared CCX cache AFTER L2->Slab
         * copies complete so the main decode thread hits warm cache instead of cold DDR5
         * (-23% router latency off the critical path). */
        if (g_kv_router != NULL && spec_seq != 0ULL && nl < MF_KVTIER_MAX_LAYERS) {
            mf_kv_sparse_router_warm_layer(g_kv_router, spec_seq, nl);
        }

        pthread_mutex_lock(&g_spec_mu);
        if (launched) {
            g_paged_spec_launches++;
            g_paged_spec_pages_prefetched += sn;
        }
        if (reaped) {
            g_paged_reaped_layer = nl;
            g_paged_reaped_n = sn;
            for (uint32_t i = 0U; i < sn; ++i) {
                g_paged_reaped_chunks[i] = pids[i].chunk_idx;
            }
        }
        g_paged_spec_active = 0;
        g_spec_job_state = 0;
        pthread_cond_signal(&g_spec_cv);
        pthread_mutex_unlock(&g_spec_mu);
    }
    return NULL;
}

static void kvtier_wait_spec_launch_done(void) {
    if (!g_spec_thr_started) return;
    pthread_mutex_lock(&g_spec_mu);
    while (g_spec_job_state != 0) {
        pthread_cond_wait(&g_spec_cv, &g_spec_mu);
    }
    pthread_mutex_unlock(&g_spec_mu);
}

static void kvtier_stop_spec_worker(void) {
    if (!g_spec_thr_started) return;
    pthread_mutex_lock(&g_spec_mu);
    while (g_spec_job_state != 0) {
        pthread_cond_wait(&g_spec_cv, &g_spec_mu);
    }
    g_spec_thr_stop = 1;
    pthread_cond_signal(&g_spec_cv);
    pthread_mutex_unlock(&g_spec_mu);
    (void)pthread_join(g_spec_thr, NULL);
    g_spec_thr_started = 0;
    g_spec_thr_stop = 0;
}

static void kvtier_submit_spec_async_ex(const mf_vkv_page_id_t * pids, uint32_t sn,
                                        uint32_t next_l, uint64_t seq_id,
                                        const mf_vkv_page_id_t * ru_pids, uint32_t ru_n,
                                        uint32_t ru_layer, uint32_t ru_base_n,
                                        uint32_t ru_cap, uint32_t ru_full_pages,
                                        uint32_t ru_l2_keep,
                                        mf_kv_l2_copy_batch_t * l2_ins) {
    const uint32_t l2_n = (l2_ins != NULL) ? l2_ins->count : 0U;
    const bool want_warm = (seq_id != 0ULL && next_l < MF_KVTIER_MAX_LAYERS && g_kv_router != NULL);
    if ((sn == 0U && ru_n == 0U && l2_n == 0U && !want_warm) || g_kv_pager == NULL) return;
    if (!g_spec_thr_started) {
        g_spec_thr_stop = 0;
        if (pthread_create(&g_spec_thr, NULL, kvtier_spec_worker_fn, NULL) == 0) {
            g_spec_thr_started = 1;
        }
    }
    if (g_spec_thr_started) {
        pthread_mutex_lock(&g_spec_mu);
        while (g_spec_job_state != 0) {
            pthread_cond_wait(&g_spec_cv, &g_spec_mu);
        }
        if (sn > 0U && pids != NULL) {
            memcpy(g_spec_req_pids, pids, (size_t)sn * sizeof(mf_vkv_page_id_t));
        }
        g_spec_req_n = sn;
        g_spec_req_layer = next_l;
        g_spec_req_seq_id = seq_id;
        if (ru_n > 0U && ru_pids != NULL) {
            memcpy(g_spec_ru_pids, ru_pids, (size_t)ru_n * sizeof(mf_vkv_page_id_t));
        }
        g_spec_ru_n = ru_n;
        g_spec_ru_layer = ru_layer;
        g_spec_ru_base_n = ru_base_n;
        g_spec_ru_cap = ru_cap;
        g_spec_ru_full_pages = ru_full_pages;
        g_spec_ru_l2_keep = ru_l2_keep;
        if (l2_n > 0U) {
            g_spec_l2_ins = *l2_ins;
            l2_ins->count = 0U;
        } else {
            g_spec_l2_ins.count = 0U;
        }
        g_spec_job_state = 1;
        pthread_cond_signal(&g_spec_cv);
        pthread_mutex_unlock(&g_spec_mu);
        return;
    }
    if (l2_n > 0U) {
        mf_kv_pager_complete_l2_insert(g_kv_pager, l2_ins);
    }
    if (ru_n > 0U && ru_pids != NULL && ru_layer < MF_KVTIER_MAX_LAYERS && ru_base_n < ru_cap) {
        mf_vkv_page_id_t chosen[MF_SPARSE_MAX_SELECTED];
        const uint32_t cap_lim = (ru_cap < MF_SPARSE_MAX_SELECTED) ? ru_cap : MF_SPARSE_MAX_SELECTED;
        const uint32_t cn = mf_kv_pager_select_spec_runners(
            g_kv_pager, ru_pids, ru_n, cap_lim - ru_base_n, ru_l2_keep, chosen);
        uint32_t save_n = ru_base_n;
        for (uint32_t i = 0U; i < cn && save_n < cap_lim; ++i) {
            if (chosen[i].chunk_idx < ru_full_pages) {
                g_paged_last_sel[ru_layer][save_n++] = chosen[i];
            }
        }
        g_paged_last_sel_n[ru_layer] = save_n;
    }
    if (sn > 0U && pids != NULL &&
        mf_kv_pager_begin_prefetch(g_kv_pager, pids, sn, 0ULL, &g_paged_spec_ph) == MF_KV_OK) {
        memcpy(g_paged_spec_pids, pids, (size_t)sn * sizeof(mf_vkv_page_id_t));
        g_paged_spec_n = sn;
        g_paged_spec_target_layer = next_l;
        g_paged_spec_active = 1;
        g_paged_spec_launches++;
        g_paged_spec_pages_prefetched += sn;
    }
}

static void kvtier_finish_and_release_spec_prefetch(void) {
    kvtier_wait_spec_launch_done();
    if (!g_paged_spec_active || g_kv_pager == NULL) {
        g_paged_spec_active = 0;
        g_paged_spec_n = 0U;
        g_paged_spec_target_layer = UINT32_MAX;
        return;
    }
    if (mf_kv_pager_finish_prefetch_unpin(g_kv_pager, &g_paged_spec_ph) == MF_KV_OK) {
        g_paged_reaped_layer = g_paged_spec_target_layer;
        g_paged_reaped_n = g_paged_spec_n;
        for (uint32_t i = 0U; i < g_paged_spec_n; ++i) {
            g_paged_reaped_chunks[i] = g_paged_spec_pids[i].chunk_idx;
        }
    }
    g_paged_spec_active = 0;
    g_paged_spec_n = 0U;
    g_paged_spec_target_layer = UINT32_MAX;
}

#ifdef METAFLUX_GGML_BACKEND_VULKAN
static bool kvtier_ensure_paged_engine(uint32_t n_head_kv, enum ggml_type k_type,
                                       enum ggml_type v_type) {
    if (!metaflux_bridge_up() || n_head_kv == 0U || n_head_kv > 64U) {
        return false;
    }
    const uint32_t k_rb = kvtier_kv_row128_bytes(k_type);
    const uint32_t v_rb = kvtier_kv_row128_bytes(v_type);
    const uint32_t raw_page_bytes = n_head_kv * MF_KVTIER_PAGE_TOKENS * (k_rb + v_rb);
    const uint32_t page_bytes = (raw_page_bytes + 4095U) & ~4095U;
    if (g_kv_pager != NULL && g_kv_router != NULL &&
        g_paged_n_head_kv == n_head_kv && g_paged_page_bytes == page_bytes &&
        g_paged_k_type == k_type && g_paged_v_type == v_type &&
        g_paged_hot_ids[0] != NULL && g_paged_hot_ids_va[0] != 0ULL &&
        g_paged_hot_ids[1] != NULL && g_paged_hot_ids_va[1] != 0ULL &&
        g_paged_slab_mask != NULL && g_paged_slab_mask_va != 0ULL) {
        return true;
    }

    const mf_nvme_optimal_config_v1 * cfg = metaflux_ggml_nvme_config();
    if (cfg == NULL || cfg->effective_tier_mode != MF_NVME_TIER_FULL_TIERED) {
        return false;
    }

    kvtier_finish_and_release_spec_prefetch();
    kvtier_stop_spec_worker();
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    kvtier_stop_pack_pool();
#endif
    for (uint32_t ti = 0U; ti < MF_KVTIER_MAX_TENANTS; ++ti) {
        kvtier_tenant_free_hashes(&g_tenants[ti]);
    }
    if (g_kv_router != NULL) {
        mf_kv_sparse_router_destroy(g_kv_router);
        g_kv_router = NULL;
    }
    if (g_kv_pager != NULL) {
        mf_kv_pager_close(g_kv_pager);
        g_kv_pager = NULL;
    }
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    if (g_pager_l1_bo_host != NULL && g_pager_l1_bo_bytes > 0U) {
        mf_vk_direct_free(g_pager_l1_bo_host, g_pager_l1_bo_bytes);
        g_pager_l1_bo_host = NULL;
        g_pager_l1_bo_bytes = 0U;
    }
#endif
    g_pager_gpu_va = 0ULL;
    g_pager_l2_gpu_va = 0ULL;

    const uint32_t hot_slots = g_paged_hot_slots_req;
    mf_kv_pager_opts_t popts;
    mf_kv_pager_opts_init_default(&popts, kvtier_resolve_dir());
    popts.explicit_config = cfg;
    popts.gpu_register = kvtier_gpu_register_host;
    popts.gpu_unregister = kvtier_gpu_unregister_host;
    popts.override_page_bytes = page_bytes;
    popts.override_hot_pool_bytes = (uint64_t)hot_slots * (uint64_t)page_bytes;
    uint64_t cold_cap_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    const char * cap_env = getenv("METAFLUX_NVME_PAGED_COLD_CAP_MIB");
    if (cap_env != NULL && cap_env[0] != '\0') {
        long mib = strtol(cap_env, NULL, 10);
        if (mib >= 256 && mib <= 65536) {
            cold_cap_bytes = (uint64_t)mib * 1024ULL * 1024ULL;
        }
    }
    if (cfg->disk_quota_bytes >= 256ULL * 1024ULL * 1024ULL &&
        cold_cap_bytes > cfg->disk_quota_bytes) {
        cold_cap_bytes = cfg->disk_quota_bytes;
    }
    popts.override_cold_cap_bytes = cold_cap_bytes;
    popts.max_virtual_pages = 262144U;
    /* Tiered adaptive host-DRAM L2 page cache (lazily demand-paged, 0 GPU VRAM change):
     *   - >= 28 GiB RAM: 1024 MiB (~20,160 x 52 KiB / 8,192 x 128 KiB slots; holds all 6
     *     tenants' active working sets in 161.7K multi-tenant serving simultaneously while
     *     single-tenant workloads only fault ~280 MiB physical RSS!)
     *   - >= 16 GiB RAM: 384 MiB (~7,560 x 52 KiB slots)
     *   - <  16 GiB RAM: 192 MiB (~3,780 x 52 KiB slots)
     * METAFLUX_NVME_L2_MB=<N> overrides (0 disables). */
    {
        unsigned long l2_mb = 192UL;
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
        const long phys_pages = sysconf(_SC_PHYS_PAGES);
        const long page_sz = sysconf(_SC_PAGE_SIZE);
        if (phys_pages > 0L && page_sz > 0L) {
            const uint64_t total_ram = (uint64_t)phys_pages * (uint64_t)page_sz;
            if (total_ram >= 28ULL * 1024ULL * 1024ULL * 1024ULL) {
                l2_mb = 1024UL;
            } else if (total_ram >= 16ULL * 1024ULL * 1024ULL * 1024ULL) {
                l2_mb = 384UL;
            }
        }
#endif
        const char * l2_env = getenv("METAFLUX_NVME_L2_MB");
        if (l2_env != NULL && l2_env[0] != '\0') {
            l2_mb = strtoul(l2_env, NULL, 10);
            if (l2_mb > 4096UL) l2_mb = 4096UL;
        }
        popts.l2_cache_bytes = (uint64_t)l2_mb * 1024ULL * 1024ULL;
        popts.l2_gpu_direct = 1U;
        const char * l2_gd_env = getenv("METAFLUX_NVME_L2_GPU_DIRECT");
        if (l2_gd_env != NULL && l2_gd_env[0] == '0') {
            popts.l2_gpu_direct = 0U;
        }
    }

    void * l1_bo_host = NULL;
    uint64_t l1_bo_va = 0ULL;
    size_t l1_bo_bytes = 0U;
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    if (popts.l2_gpu_direct && metaflux_bridge_up()) {
        const size_t try_bytes = (size_t)hot_slots * (size_t)page_bytes;
        uint32_t promo_thresh = 3U;
        const char * pr_env = getenv("METAFLUX_NVME_L1_PROMOTE");
        if (pr_env != NULL && pr_env[0] != '\0') {
            promo_thresh = (uint32_t)strtoul(pr_env, NULL, 10);
        }
        if (try_bytes > 0U && try_bytes <= (64ULL * 1024ULL * 1024ULL) &&
            mf_vk_direct_alloc_host_cached(try_bytes, &l1_bo_host, &l1_bo_va) == 0 &&
            l1_bo_host != NULL && l1_bo_va != 0ULL) {
            l1_bo_bytes = try_bytes;
            popts.l1_external_host_ptr = l1_bo_host;
            popts.l1_external_gpu_va = l1_bo_va;
            popts.l1_promote_threshold = promo_thresh;
        }
    }
#endif

    if (mf_kv_pager_open(&popts, &g_kv_pager) != MF_KV_OK || g_kv_pager == NULL) {
#ifdef METAFLUX_GGML_BACKEND_VULKAN
        if (l1_bo_host != NULL && l1_bo_bytes > 0U) {
            mf_vk_direct_free(l1_bo_host, l1_bo_bytes);
        }
#endif
        g_kv_pager = NULL;
        return false;
    }
    mf_kv_pager_stats_t pst;
    mf_kv_pager_get_stats(g_kv_pager, &pst);
    if (pst.base_gpu_va == 0ULL || pst.hot_slot_count < 64U) {
        mf_kv_pager_close(g_kv_pager);
        g_kv_pager = NULL;
#ifdef METAFLUX_GGML_BACKEND_VULKAN
        if (l1_bo_host != NULL && l1_bo_bytes > 0U) {
            mf_vk_direct_free(l1_bo_host, l1_bo_bytes);
        }
#endif
        return false;
    }
    g_pager_l1_bo_host = l1_bo_host;
    g_pager_l1_bo_bytes = l1_bo_bytes;
    g_pager_gpu_va = pst.base_gpu_va;
    g_pager_l2_gpu_va = pst.l2_gpu_va_registered ? pst.l2_gpu_va : 0ULL;
    g_paged_hot_slot_count = pst.hot_slot_count;
    g_paged_hot_pool_bytes = pst.hot_pool_bytes;
    g_paged_l2_slot_count =
        (page_bytes > 0U) ? (uint32_t)(pst.l2_cache_bytes / (uint64_t)page_bytes) : 0U;

    mf_kv_sparse_router_opts_t ropts;
    mf_kv_sparse_router_opts_init_default(&ropts, MF_KVTIER_SUMMARY_DIM, MF_KVTIER_PAGE_TOKENS);
    ropts.sink_pages = 2U;
    ropts.recent_pages = 6U;
    ropts.min_sparse_ctx_tokens = kvtier_effective_sparse_thresh();
    ropts.max_indexed_pages = 262144U;
    if (mf_kv_sparse_router_create(&ropts, g_kv_pager, &g_kv_router) != MF_KV_OK || g_kv_router == NULL) {
        mf_kv_pager_close(g_kv_pager);
        g_kv_pager = NULL;
        g_kv_router = NULL;
        return false;
    }
    mf_kv_sparse_router_set_approx_scores(g_kv_router, 1);

    for (int b = 0; b < 2; ++b) {
        if (g_paged_hot_ids[b] == NULL) {
            void * p_ids = NULL;
            if (posix_memalign(&p_ids, 4096U, 4096U) != 0 || p_ids == NULL) {
                return false;
            }
            memset(p_ids, 0, 4096U);
            uint64_t ids_va = 0ULL;
            if (mf_kfd_bridge_register_host_range(p_ids, 4096U, &ids_va) != 0 || ids_va == 0ULL) {
                free(p_ids);
                return false;
            }
            g_paged_hot_ids[b] = (int32_t *)p_ids;
            g_paged_hot_ids_va[b] = ids_va;
        }
    }

    const size_t mask_slots =
        (size_t)pst.hot_slot_count + (g_pager_l2_gpu_va != 0ULL ? 64U : 0U);
    const size_t mask_need = (size_t)MF_KVTIER_PAGED_MAX_NQ * mask_slots *
                             MF_KVTIER_PAGE_TOKENS * sizeof(uint16_t);
    const size_t mask_aligned = (mask_need + 4095U) & ~((size_t)4095U);
    if (g_paged_slab_mask == NULL || g_paged_slab_mask_bytes < mask_aligned) {
        free(g_paged_slab_mask);
        g_paged_slab_mask = NULL;
        g_paged_slab_mask_bytes = 0U;
        g_paged_slab_mask_va = 0ULL;
        void * p_mask = NULL;
        if (posix_memalign(&p_mask, 4096U, mask_aligned) != 0 || p_mask == NULL) {
            return false;
        }
        memset(p_mask, 0, mask_aligned);
        uint64_t m_va = 0ULL;
        if (mf_kfd_bridge_register_host_range(p_mask, mask_aligned, &m_va) != 0 || m_va == 0ULL) {
            free(p_mask);
            return false;
        }
        g_paged_slab_mask = (uint16_t *)p_mask;
        g_paged_slab_mask_bytes = mask_aligned;
        g_paged_slab_mask_va = m_va;
        free(g_paged_slab_mask_zero);
        g_paged_slab_mask_zero = (uint8_t *)malloc(pst.hot_slot_count);
        if (g_paged_slab_mask_zero != NULL) {
            memset(g_paged_slab_mask_zero, 1, pst.hot_slot_count);
            g_paged_slab_mask_zero_slots = pst.hot_slot_count;
        } else {
            g_paged_slab_mask_zero_slots = 0U;
        }
    } else if (g_paged_slab_mask_zero == NULL || g_paged_slab_mask_zero_slots < pst.hot_slot_count) {
        free(g_paged_slab_mask_zero);
        g_paged_slab_mask_zero = (uint8_t *)calloc(pst.hot_slot_count, 1U);
        g_paged_slab_mask_zero_slots = (g_paged_slab_mask_zero != NULL) ? pst.hot_slot_count : 0U;
    }

    g_paged_n_head_kv = n_head_kv;
    g_paged_page_bytes = page_bytes;
    g_paged_k_type = k_type;
    g_paged_v_type = v_type;
    return true;
}

static inline uint64_t kvtier_fast_hash64(const void * data, size_t len);
static uint32_t kvtier_page_k_hash32(const struct ggml_tensor * k, uint32_t page_idx);

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
static void kvtier_deinterleave4_72_avx512(uint8_t * dst_base, size_t head_bytes,
                                           const uint8_t * src, uint32_t cnt) {
    uint8_t * d0 = dst_base + 0U * head_bytes;
    uint8_t * d1 = dst_base + 1U * head_bytes;
    uint8_t * d2 = dst_base + 2U * head_bytes;
    uint8_t * d3 = dst_base + 3U * head_bytes;
    for (uint32_t t = 0U; t < cnt; ++t) {
        const uint8_t * s = src + (size_t)t * 288U;
        const size_t off = (size_t)t * 72U;
        __m512i v0 = _mm512_loadu_si512((const void *)(s + 0U));
        __m512i v1 = _mm512_loadu_si512((const void *)(s + 72U));
        __m512i v2 = _mm512_loadu_si512((const void *)(s + 144U));
        __m512i v3 = _mm512_loadu_si512((const void *)(s + 216U));
        uint64_t t0, t1, t2, t3;
        memcpy(&t0, s + 64U, 8U);
        memcpy(&t1, s + 136U, 8U);
        memcpy(&t2, s + 208U, 8U);
        memcpy(&t3, s + 280U, 8U);
        _mm512_storeu_si512((void *)(d0 + off), v0);
        memcpy(d0 + off + 64U, &t0, 8U);
        _mm512_storeu_si512((void *)(d1 + off), v1);
        memcpy(d1 + off + 64U, &t1, 8U);
        _mm512_storeu_si512((void *)(d2 + off), v2);
        memcpy(d2 + off + 64U, &t2, 8U);
        _mm512_storeu_si512((void *)(d3 + off), v3);
        memcpy(d3 + off + 64U, &t3, 8U);
    }
}

__attribute__((target("avx512f")))
static void kvtier_deinterleave4_136_avx512(uint8_t * dst_base, size_t head_bytes,
                                            const uint8_t * src, uint32_t cnt) {
    uint8_t * d0 = dst_base + 0U * head_bytes;
    uint8_t * d1 = dst_base + 1U * head_bytes;
    uint8_t * d2 = dst_base + 2U * head_bytes;
    uint8_t * d3 = dst_base + 3U * head_bytes;
    for (uint32_t t = 0U; t < cnt; ++t) {
        const uint8_t * s = src + (size_t)t * 544U;
        const size_t off = (size_t)t * 136U;
        __m512i a0 = _mm512_loadu_si512((const void *)(s + 0U));
        __m512i b0 = _mm512_loadu_si512((const void *)(s + 64U));
        uint64_t r0;
        memcpy(&r0, s + 128U, 8U);
        _mm512_storeu_si512((void *)(d0 + off + 0U), a0);
        _mm512_storeu_si512((void *)(d0 + off + 64U), b0);
        memcpy(d0 + off + 128U, &r0, 8U);

        __m512i a1 = _mm512_loadu_si512((const void *)(s + 136U));
        __m512i b1 = _mm512_loadu_si512((const void *)(s + 200U));
        uint64_t r1;
        memcpy(&r1, s + 264U, 8U);
        _mm512_storeu_si512((void *)(d1 + off + 0U), a1);
        _mm512_storeu_si512((void *)(d1 + off + 64U), b1);
        memcpy(d1 + off + 128U, &r1, 8U);

        __m512i a2 = _mm512_loadu_si512((const void *)(s + 272U));
        __m512i b2 = _mm512_loadu_si512((const void *)(s + 336U));
        uint64_t r2;
        memcpy(&r2, s + 400U, 8U);
        _mm512_storeu_si512((void *)(d2 + off + 0U), a2);
        _mm512_storeu_si512((void *)(d2 + off + 64U), b2);
        memcpy(d2 + off + 128U, &r2, 8U);

        __m512i a3 = _mm512_loadu_si512((const void *)(s + 408U));
        __m512i b3 = _mm512_loadu_si512((const void *)(s + 472U));
        uint64_t r3;
        memcpy(&r3, s + 536U, 8U);
        _mm512_storeu_si512((void *)(d3 + off + 0U), a3);
        _mm512_storeu_si512((void *)(d3 + off + 64U), b3);
        memcpy(d3 + off + 128U, &r3, 8U);
    }
}

__attribute__((target("avx512f")))
static void kvtier_deinterleave4_256_avx512(uint8_t * dst_base, size_t head_bytes,
                                            const uint8_t * src, uint32_t cnt) {
    for (uint32_t t = 0U; t < cnt; ++t) {
        const uint8_t * s = src + (size_t)t * 1024U;
        const size_t off = (size_t)t * 256U;
        for (uint32_t g = 0U; g < 4U; ++g) {
            const uint8_t * sg = s + (size_t)g * 256U;
            uint8_t * dg = dst_base + (size_t)g * head_bytes + off;
            __m512i v0 = _mm512_loadu_si512((const void *)(sg + 0U));
            __m512i v1 = _mm512_loadu_si512((const void *)(sg + 64U));
            __m512i v2 = _mm512_loadu_si512((const void *)(sg + 128U));
            __m512i v3 = _mm512_loadu_si512((const void *)(sg + 192U));
            _mm512_storeu_si512((void *)(dg + 0U), v0);
            _mm512_storeu_si512((void *)(dg + 64U), v1);
            _mm512_storeu_si512((void *)(dg + 128U), v2);
            _mm512_storeu_si512((void *)(dg + 192U), v3);
        }
    }
}
#endif

static void kvtier_pack_ggml_kv_page_fused(const struct ggml_tensor * k,
                                           const struct ggml_tensor * v,
                                           uint32_t n_head_kv,
                                           uint32_t t0,
                                           uint32_t cnt,
                                           void * dst_page,
                                           bool do_fence,
                                           bool direct_dram_dst,
                                           float * out_lm,
                                           uint32_t * out_hash) {
    /* Native zero-dequantization page packing + single-pass 4-head sequential
     * deinterleave + L1/L2-fused landmark & CRC32C page hashing: reads token-major
     * interleaved GPU K/V ONCE sequentially (eliminating 4x strided L1d thrashing),
     * writes directly to cacheable host staging DRAM during bulk cold ingest (zero
     * intermediate stack double-copy!), computes AVX2 landmarks + head-0 hash from
     * L1/L2-hot heads, and trims ephemeral tail NT writes to 16-token WMMA tiles. */
    const size_t k_row_bytes = kvtier_kv_row128_bytes(k->type);
    const size_t v_row_bytes = kvtier_kv_row128_bytes(v->type);
    const size_t k_head_bytes = (size_t)MF_KVTIER_PAGE_TOKENS * k_row_bytes;
    const size_t v_head_bytes = (size_t)MF_KVTIER_PAGE_TOKENS * v_row_bytes;
    const size_t k_page_bytes = (size_t)n_head_kv * k_head_bytes;
    const size_t v_page_bytes = (size_t)n_head_kv * v_head_bytes;
    uint8_t * k_dst_base = (uint8_t *)dst_page;
    uint8_t * v_dst_base = k_dst_base + k_page_bytes;
    const uint8_t * k_src = (const uint8_t *)k->data;
    const uint8_t * v_src = (const uint8_t *)v->data;
    const size_t k_nb1 = k->nb[1];
    const size_t v_nb1 = v->nb[1];
    const bool k_contig = (k_nb1 == k_row_bytes);
    const bool v_contig = (v_nb1 == v_row_bytes);
    const bool v_interleaved4 =
        (n_head_kv == 4U && !v_contig && v->nb[2] == v_row_bytes && v_nb1 == 4U * v_row_bytes);
    const bool k_interleaved4 =
        (n_head_kv == 4U && !k_contig && k->nb[2] == k_row_bytes && k_nb1 == 4U * k_row_bytes);
    const bool ephemeral_tail =
        (cnt < MF_KVTIER_PAGE_TOKENS && out_lm == NULL && out_hash == NULL);
    const bool direct_full = (direct_dram_dst && cnt == MF_KVTIER_PAGE_TOKENS);
    const uint32_t pad_cnt = ephemeral_tail ? ((cnt + 15U) & ~15U) : MF_KVTIER_PAGE_TOKENS;
    const int nt = kvtier_nt_mode();
    _Alignas(64) uint8_t heads_stage[4U * MF_KVTIER_PAGE_TOKENS * 256U];

    const bool fuse_lm =
        (out_lm != NULL && cnt == MF_KVTIER_PAGE_TOKENS && n_head_kv == 4U &&
         (k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_F16));
    const float * lut = NULL;
    if (fuse_lm) {
        kvtier_ensure_f16_lut();
        lut = g_f16_to_f32_lut;
        memset(out_lm, 0, sizeof(float) * MF_KVTIER_SUMMARY_DIM);
    }

    const size_t v_copy_b = (size_t)cnt * v_row_bytes;
    const size_t v_pad_b = (size_t)pad_cnt * v_row_bytes;
    size_t v_nt_b = ephemeral_tail ? ((v_pad_b + 63U) & ~((size_t)63U)) : v_head_bytes;
    if (v_nt_b > v_head_bytes) v_nt_b = v_head_bytes;

    if (v_interleaved4) {
        const uint8_t * vs_base = v_src + (size_t)t0 * v_nb1;
        uint8_t * v_target = direct_full ? v_dst_base : heads_stage;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (nt == 2 && v_row_bytes == 72U) {
            kvtier_deinterleave4_72_avx512(v_target, v_head_bytes, vs_base, cnt);
        } else if (nt == 2 && v_row_bytes == 136U) {
            kvtier_deinterleave4_136_avx512(v_target, v_head_bytes, vs_base, cnt);
        } else if (nt == 2 && v_row_bytes == 256U) {
            kvtier_deinterleave4_256_avx512(v_target, v_head_bytes, vs_base, cnt);
        } else
#endif
        {
            for (uint32_t t = 0U; t < cnt; ++t) {
                const uint8_t * row = vs_base + (size_t)t * v_nb1;
                const size_t off = (size_t)t * v_row_bytes;
                for (uint32_t g = 0U; g < 4U; ++g) {
                    memcpy(v_target + (size_t)g * v_head_bytes + off,
                           row + (size_t)g * v_row_bytes, v_row_bytes);
                }
            }
        }
        if (!direct_full) {
            for (uint32_t g = 0U; g < 4U; ++g) {
                uint8_t * vd = v_dst_base + (size_t)g * v_head_bytes;
                uint8_t * hs = heads_stage + (size_t)g * v_head_bytes;
                if (v_nt_b > v_copy_b) {
                    memset(hs + v_copy_b, 0, v_nt_b - v_copy_b);
                }
                kvtier_nt_memcpy(vd, hs, v_nt_b, nt);
            }
        }
    } else {
        for (uint32_t g = 0U; g < n_head_kv; ++g) {
            uint8_t * vd = v_dst_base + (size_t)g * v_head_bytes;
            const uint8_t * vs = v_src + (size_t)g * v->nb[2] + (size_t)t0 * v_nb1;
            if (v_contig) {
                if (direct_full) {
                    memcpy(vd, vs, v_copy_b);
                } else {
                    kvtier_nt_memcpy(vd, vs, v_copy_b, nt);
                    if (v_nt_b > v_copy_b) {
                        kvtier_nt_zero(vd + v_copy_b, v_nt_b - v_copy_b, nt);
                    }
                }
            } else {
                uint8_t * vt = direct_full ? vd : heads_stage;
                if (v_row_bytes == 72U) {
                    for (uint32_t t = 0U; t < cnt; ++t) {
                        memcpy(vt + (size_t)t * 72U, vs + (size_t)t * v_nb1, 72U);
                    }
                } else if (v_row_bytes == 136U) {
                    for (uint32_t t = 0U; t < cnt; ++t) {
                        memcpy(vt + (size_t)t * 136U, vs + (size_t)t * v_nb1, 136U);
                    }
                } else {
                    for (uint32_t t = 0U; t < cnt; ++t) {
                        memcpy(vt + (size_t)t * 256U, vs + (size_t)t * v_nb1, 256U);
                    }
                }
                if (!direct_full) {
                    if (v_nt_b > v_copy_b) {
                        memset(heads_stage + v_copy_b, 0, v_nt_b - v_copy_b);
                    }
                    kvtier_nt_memcpy(vd, heads_stage, v_nt_b, nt);
                }
            }
        }
    }

    const size_t k_copy_b = (size_t)cnt * k_row_bytes;
    const size_t k_pad_b = (size_t)pad_cnt * k_row_bytes;
    size_t k_nt_b = ephemeral_tail ? ((k_pad_b + 63U) & ~((size_t)63U)) : k_head_bytes;
    if (k_nt_b > k_head_bytes) k_nt_b = k_head_bytes;

    if (k_interleaved4) {
        const uint8_t * ks_base = k_src + (size_t)t0 * k_nb1;
        uint8_t * k_target = direct_full ? k_dst_base : heads_stage;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (nt == 2 && k_row_bytes == 136U) {
            kvtier_deinterleave4_136_avx512(k_target, k_head_bytes, ks_base, cnt);
        } else if (nt == 2 && k_row_bytes == 72U) {
            kvtier_deinterleave4_72_avx512(k_target, k_head_bytes, ks_base, cnt);
        } else if (nt == 2 && k_row_bytes == 256U) {
            kvtier_deinterleave4_256_avx512(k_target, k_head_bytes, ks_base, cnt);
        } else
#endif
        {
            for (uint32_t t = 0U; t < cnt; ++t) {
                const uint8_t * row = ks_base + (size_t)t * k_nb1;
                const size_t off = (size_t)t * k_row_bytes;
                for (uint32_t g = 0U; g < 4U; ++g) {
                    memcpy(k_target + (size_t)g * k_head_bytes + off,
                           row + (size_t)g * k_row_bytes, k_row_bytes);
                }
            }
        }
    }

    for (uint32_t g = 0U; g < n_head_kv; ++g) {
        uint8_t * kd = k_dst_base + (size_t)g * k_head_bytes;
        const uint8_t * ks = k_src + (size_t)g * k->nb[2] + (size_t)t0 * k_nb1;
        const uint8_t * k_l1 = ks;
        if (k_interleaved4) {
            if (direct_full) {
                k_l1 = kd;
            } else {
                uint8_t * hs = heads_stage + (size_t)g * k_head_bytes;
                if (k_nt_b > k_copy_b) {
                    memset(hs + k_copy_b, 0, k_nt_b - k_copy_b);
                }
                kvtier_nt_memcpy(kd, hs, k_nt_b, nt);
                k_l1 = hs;
            }
        } else if (k_contig) {
            if (direct_full) {
                memcpy(kd, ks, k_copy_b);
                k_l1 = kd;
            } else {
                kvtier_nt_memcpy(kd, ks, k_copy_b, nt);
                if (k_nt_b > k_copy_b) {
                    kvtier_nt_zero(kd + k_copy_b, k_nt_b - k_copy_b, nt);
                }
            }
        } else {
            uint8_t * kt = direct_full ? kd : heads_stage;
            if (k_row_bytes == 136U) {
                for (uint32_t t = 0U; t < cnt; ++t) {
                    memcpy(kt + (size_t)t * 136U, ks + (size_t)t * k_nb1, 136U);
                }
            } else if (k_row_bytes == 72U) {
                for (uint32_t t = 0U; t < cnt; ++t) {
                    memcpy(kt + (size_t)t * 72U, ks + (size_t)t * k_nb1, 72U);
                }
            } else {
                for (uint32_t t = 0U; t < cnt; ++t) {
                    memcpy(kt + (size_t)t * 256U, ks + (size_t)t * k_nb1, 256U);
                }
            }
            if (!direct_full) {
                if (k_nt_b > k_copy_b) {
                    memset(heads_stage + k_copy_b, 0, k_nt_b - k_copy_b);
                }
                kvtier_nt_memcpy(kd, heads_stage, k_nt_b, nt);
            }
            k_l1 = kt;
        }
        if (fuse_lm) {
            float * dst_lm = out_lm + g * 32U;
            if (k->type == GGML_TYPE_Q8_0) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (kvtier_lm_simd_ok()) {
                    kvtier_accum_q8_d128_s4_avx2(k_l1, 136U, 0U, cnt, lut, dst_lm);
                } else
#endif
                {
                    for (uint32_t t = 0U; t < cnt; ++t) {
                        const uint8_t * row = k_l1 + (size_t)t * 136U;
                        for (uint32_t b = 0U; b < 4U; ++b) {
                            const uint8_t * blk = row + (size_t)b * 34U;
                            uint16_t d_bits;
                            memcpy(&d_bits, blk, sizeof(d_bits));
                            const float sc = lut[d_bits];
                            const int8_t * qs = (const int8_t *)(blk + 2U);
                            float * out_b = dst_lm + b * 8U;
                            for (uint32_t s = 0U; s < 8U; ++s) {
                                out_b[s] += sc * (float)qs[s * 4U];
                            }
                        }
                    }
                }
            } else {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (kvtier_lm_simd_ok()) {
                    kvtier_accum_f16_d128_s4_avx2(k_l1, 256U, 0U, cnt, dst_lm);
                } else
#endif
                {
                    for (uint32_t t = 0U; t < cnt; ++t) {
                        const uint16_t * row = (const uint16_t *)(k_l1 + (size_t)t * 256U);
                        for (uint32_t j = 0U; j < 32U; ++j) {
                            dst_lm[j] += lut[row[j * 4U]];
                        }
                    }
                }
            }
        }
        if (out_hash != NULL && g == 0U && cnt == MF_KVTIER_PAGE_TOKENS) {
            uint64_t h;
            if (k_contig) {
                h = kvtier_fast_hash64(k_l1, (size_t)MF_KVTIER_PAGE_TOKENS * k_row_bytes);
            } else {
                h = 0x517CC1B727220A95ULL;
                for (uint32_t t = 0U; t < MF_KVTIER_PAGE_TOKENS; ++t) {
                    const uint64_t s = kvtier_fast_hash64(k_l1 + (size_t)t * k_row_bytes, k_row_bytes);
                    h ^= s + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
                }
            }
            *out_hash = (uint32_t)(h ^ (h >> 32));
        }
    }
    if (fuse_lm) {
        const float inv_tok = 1.0f / (float)MF_KVTIER_PAGE_TOKENS;
        for (uint32_t j = 0U; j < MF_KVTIER_SUMMARY_DIM; ++j) {
            out_lm[j] *= inv_tok;
        }
    } else if (out_lm != NULL) {
        kvtier_build_page_landmark(k, 128U, n_head_kv, t0, t0 + cnt, out_lm);
    }
    if (out_hash != NULL && cnt != MF_KVTIER_PAGE_TOKENS) {
        *out_hash = kvtier_page_k_hash32(k, t0 / MF_KVTIER_PAGE_TOKENS);
    }
    const size_t used_bytes = k_page_bytes + v_page_bytes;
    if (!ephemeral_tail && g_paged_page_bytes > used_bytes) {
        if (direct_full) {
            memset(k_dst_base + used_bytes, 0, (size_t)g_paged_page_bytes - used_bytes);
        } else {
            kvtier_nt_zero(k_dst_base + used_bytes, (size_t)g_paged_page_bytes - used_bytes, nt);
        }
    }
    if (do_fence && !direct_full) {
        kvtier_nt_fence(nt);
    }
}

static inline void kvtier_pack_ggml_kv_page(const struct ggml_tensor * k,
                                            const struct ggml_tensor * v,
                                            uint32_t n_head_kv,
                                            uint32_t t0,
                                            uint32_t cnt,
                                            void * dst_page) {
    kvtier_pack_ggml_kv_page_fused(k, v, n_head_kv, t0, cnt, dst_page, true, false, NULL, NULL);
}

static void kvtier_tail_cache_invalidate_all(void) {
    for (uint32_t l = 0U; l < MF_KVTIER_MAX_LAYERS; ++l) {
        g_tail_cache_page[l] = UINT32_MAX;
        g_tail_cache_tokens[l] = 0U;
    }
}

static bool kvtier_ensure_tail_cache(uint32_t lid, uint32_t page_bytes) {
    if (lid >= MF_KVTIER_MAX_LAYERS || page_bytes == 0U) return false;
    if (g_tail_cache_buf != NULL && lid < g_tail_cache_layers &&
        g_tail_cache_page_bytes == page_bytes) {
        return true;
    }
    uint32_t want_layers = (g_tail_cache_layers > 0U) ? g_tail_cache_layers : 32U;
    while (want_layers <= lid && want_layers < MF_KVTIER_MAX_LAYERS) {
        want_layers <<= 1U;
    }
    if (want_layers > MF_KVTIER_MAX_LAYERS) want_layers = MF_KVTIER_MAX_LAYERS;
    const size_t bytes = (size_t)want_layers * (size_t)page_bytes;
    void * ptr = NULL;
    if (posix_memalign(&ptr, 64U, bytes) != 0 || ptr == NULL) {
        return false;
    }
    free(g_tail_cache_buf);
    g_tail_cache_buf = (uint8_t *)ptr;
    g_tail_cache_layers = want_layers;
    g_tail_cache_page_bytes = page_bytes;
    kvtier_tail_cache_invalidate_all();
    return true;
}

static void kvtier_pack_ephemeral_tail_cached(const struct ggml_tensor * k,
                                              const struct ggml_tensor * v,
                                              uint64_t seq_id,
                                              uint32_t lid,
                                              uint32_t n_head_kv,
                                              uint32_t tail_p,
                                              uint32_t cnt,
                                              uint64_t cur_buf_gen,
                                              uint64_t cur_pf_gen,
                                              void * dst_page) {
    const uint32_t t0 = tail_p * MF_KVTIER_PAGE_TOKENS;
    if (cnt == 0U || cnt >= MF_KVTIER_PAGE_TOKENS ||
        !kvtier_ensure_tail_cache(lid, g_paged_page_bytes)) {
        kvtier_pack_ggml_kv_page(k, v, n_head_kv, t0, cnt, dst_page);
        return;
    }
    if (g_tail_cache_seq_id != seq_id || g_tail_cache_buf_gen != cur_buf_gen ||
        g_tail_cache_pf_gen != cur_pf_gen) {
        kvtier_tail_cache_invalidate_all();
        g_tail_cache_seq_id = seq_id;
        g_tail_cache_buf_gen = cur_buf_gen;
        g_tail_cache_pf_gen = cur_pf_gen;
    }

    const size_t k_row_bytes = kvtier_kv_row128_bytes(k->type);
    const size_t v_row_bytes = kvtier_kv_row128_bytes(v->type);
    const size_t k_head_bytes = (size_t)MF_KVTIER_PAGE_TOKENS * k_row_bytes;
    const size_t v_head_bytes = (size_t)MF_KVTIER_PAGE_TOKENS * v_row_bytes;
    const size_t k_page_bytes = (size_t)n_head_kv * k_head_bytes;
    uint8_t * cache_base = g_tail_cache_buf + (size_t)lid * (size_t)g_paged_page_bytes;
    uint8_t * kc_base = cache_base;
    uint8_t * vc_base = cache_base + k_page_bytes;
    const uint8_t * k_src = (const uint8_t *)k->data;
    const uint8_t * v_src = (const uint8_t *)v->data;

    const bool inc_hit =
        (g_tail_cache_page[lid] == tail_p && g_tail_cache_tokens[lid] + 1U == cnt);
    if (inc_hit) {
        const uint32_t ti = cnt - 1U;
        const size_t k_off = (size_t)ti * k_row_bytes;
        const size_t v_off = (size_t)ti * v_row_bytes;
        const uint8_t * k_tok = k_src + (size_t)(t0 + ti) * k->nb[1];
        const uint8_t * v_tok = v_src + (size_t)(t0 + ti) * v->nb[1];
        for (uint32_t g = 0U; g < n_head_kv; ++g) {
            memcpy(kc_base + (size_t)g * k_head_bytes + k_off,
                   k_tok + (size_t)g * k->nb[2], k_row_bytes);
            memcpy(vc_base + (size_t)g * v_head_bytes + v_off,
                   v_tok + (size_t)g * v->nb[2], v_row_bytes);
        }
        g_tail_cache_tokens[lid] = cnt;
    } else {
        memset(cache_base, 0, k_page_bytes + (size_t)n_head_kv * v_head_bytes);
        for (uint32_t ti = 0U; ti < cnt; ++ti) {
            const size_t k_off = (size_t)ti * k_row_bytes;
            const size_t v_off = (size_t)ti * v_row_bytes;
            const uint8_t * k_tok = k_src + (size_t)(t0 + ti) * k->nb[1];
            const uint8_t * v_tok = v_src + (size_t)(t0 + ti) * v->nb[1];
            for (uint32_t g = 0U; g < n_head_kv; ++g) {
                memcpy(kc_base + (size_t)g * k_head_bytes + k_off,
                       k_tok + (size_t)g * k->nb[2], k_row_bytes);
                memcpy(vc_base + (size_t)g * v_head_bytes + v_off,
                       v_tok + (size_t)g * v->nb[2], v_row_bytes);
            }
        }
        g_tail_cache_page[lid] = tail_p;
        g_tail_cache_tokens[lid] = cnt;
    }

    const uint32_t pad_cnt = (cnt + 15U) & ~15U;
    size_t k_nt_b = (((size_t)pad_cnt * k_row_bytes) + 63U) & ~((size_t)63U);
    if (k_nt_b > k_head_bytes) k_nt_b = k_head_bytes;
    size_t v_nt_b = (((size_t)pad_cnt * v_row_bytes) + 63U) & ~((size_t)63U);
    if (v_nt_b > v_head_bytes) v_nt_b = v_head_bytes;
    const int nt = kvtier_nt_mode();
    uint8_t * kd_base = (uint8_t *)dst_page;
    uint8_t * vd_base = kd_base + k_page_bytes;
    for (uint32_t g = 0U; g < n_head_kv; ++g) {
        kvtier_nt_memcpy(kd_base + (size_t)g * k_head_bytes,
                         kc_base + (size_t)g * k_head_bytes, k_nt_b, nt);
        kvtier_nt_memcpy(vd_base + (size_t)g * v_head_bytes,
                         vc_base + (size_t)g * v_head_bytes, v_nt_b, nt);
    }
    kvtier_nt_fence(nt);
}

static void kvtier_tenant_set_page_hash(mf_kvtier_tenant_t * t, uint32_t lid,
                                        uint32_t page_idx, uint32_t h) {
    if (t == NULL || lid >= MF_KVTIER_MAX_LAYERS) return;
    if (page_idx >= t->page_hash_cap[lid]) {
        uint32_t cap = (t->page_hash_cap[lid] > 0U) ? t->page_hash_cap[lid] : 512U;
        while (cap <= page_idx) cap *= 2U;
        uint32_t * arr = (uint32_t *)realloc(t->page_hashes[lid], (size_t)cap * sizeof(uint32_t));
        if (arr == NULL) return;
        memset(arr + t->page_hash_cap[lid], 0,
               (size_t)(cap - t->page_hash_cap[lid]) * sizeof(uint32_t));
        t->page_hashes[lid] = arr;
        t->page_hash_cap[lid] = cap;
    }
    t->page_hashes[lid][page_idx] = h;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("sse4.2")))
static uint64_t kvtier_fast_hash64_crc32(const uint8_t * p, size_t len) {
    uint64_t c0 = 0x517CC1B727220A95ULL ^ (uint64_t)len;
    uint64_t c1 = 0x9E3779B97F4A7C15ULL;
    uint64_t c2 = 0xBF58476D1CE4E5B9ULL;
    while (len >= 24U) {
        uint64_t v0, v1, v2;
        memcpy(&v0, p, 8U);
        memcpy(&v1, p + 8U, 8U);
        memcpy(&v2, p + 16U, 8U);
        c0 = _mm_crc32_u64(c0, v0);
        c1 = _mm_crc32_u64(c1, v1);
        c2 = _mm_crc32_u64(c2, v2);
        p += 24U;
        len -= 24U;
    }
    while (len >= 8U) {
        uint64_t v;
        memcpy(&v, p, 8U);
        c0 = _mm_crc32_u64(c0, v);
        p += 8U;
        len -= 8U;
    }
    while (len > 0U) {
        c0 = _mm_crc32_u8((uint32_t)c0, *p++);
        len--;
    }
    uint64_t h = (c0 ^ (c1 << 21)) ^ ((c2 << 42) ^ (c1 >> 11));
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

static int kvtier_crc32_ok(void) {
    static int ok = -1;
    if (ok < 0) {
        __builtin_cpu_init();
        ok = __builtin_cpu_supports("sse4.2") ? 1 : 0;
    }
    return ok;
}
#endif

static inline uint64_t kvtier_fast_hash64(const void * data, size_t len) {
    const uint8_t * p = (const uint8_t *)data;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (kvtier_crc32_ok()) {
        return kvtier_fast_hash64_crc32(p, len);
    }
#endif
    uint64_t h0 = 0x517CC1B727220A95ULL ^ (uint64_t)len;
    uint64_t h1 = 0x9E3779B97F4A7C15ULL;
    uint64_t h2 = 0xBF58476D1CE4E5B9ULL;
    uint64_t h3 = 0x94D049BB133111EBULL;
    while (len >= 32U) {
        uint64_t v0, v1, v2, v3;
        memcpy(&v0, p, 8U);
        memcpy(&v1, p + 8U, 8U);
        memcpy(&v2, p + 16U, 8U);
        memcpy(&v3, p + 24U, 8U);
        h0 = (h0 ^ v0) * 0x9E3779B97F4A7C15ULL;
        h1 = (h1 ^ v1) * 0xBF58476D1CE4E5B9ULL;
        h2 = (h2 ^ v2) * 0x94D049BB133111EBULL;
        h3 = (h3 ^ v3) * 0xD6E8FEB86659FD93ULL;
        p += 32U;
        len -= 32U;
    }
    while (len >= 8U) {
        uint64_t v;
        memcpy(&v, p, 8U);
        h0 = (h0 ^ v) * 0x9E3779B97F4A7C15ULL;
        p += 8U;
        len -= 8U;
    }
    uint64_t h = (h0 ^ (h1 >> 17)) ^ ((h2 << 13) ^ h3);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

static uint32_t kvtier_page_k_hash32(const struct ggml_tensor * k, uint32_t page_idx) {
    const uint8_t * base = (const uint8_t *)k->data;
    const size_t row_bytes = kvtier_kv_row_bytes(k->type);
    const size_t st_t = k->nb[1];
    const uint32_t t0 = page_idx * MF_KVTIER_PAGE_TOKENS;
    uint64_t h;
    if (st_t == row_bytes) {
        h = kvtier_fast_hash64(base + (size_t)t0 * row_bytes,
                               (size_t)MF_KVTIER_PAGE_TOKENS * row_bytes);
    } else {
        h = 0x517CC1B727220A95ULL;
        for (uint32_t t = 0U; t < MF_KVTIER_PAGE_TOKENS; ++t) {
            const uint64_t s = kvtier_fast_hash64(base + (size_t)(t0 + t) * st_t, row_bytes);
            h ^= s + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        }
    }
    return (uint32_t)(h ^ (h >> 32));
}

static void kvtier_pack_run_slice(const mf_pack_wave_job_t * job,
                                  uint32_t tid, uint32_t nthreads) {
    const uint32_t begin = (job->count * tid) / nthreads;
    const uint32_t end = (job->count * (tid + 1U)) / nthreads;
    for (uint32_t bi = begin; bi < end; ++bi) {
        const uint32_t cp = job->base_page + bi;
        const uint32_t t0 = cp * MF_KVTIER_PAGE_TOKENS;
        void * dst = job->stage_base + (size_t)bi * (size_t)job->page_bytes;
        kvtier_pack_ggml_kv_page_fused(job->k, job->v, job->n_head_kv, t0,
                                       MF_KVTIER_PAGE_TOKENS, dst, false, true,
                                       job->lms[bi], &job->hashes[bi]);
    }
}

static void * kvtier_pack_worker_fn(void * arg) {
    const uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint64_t seen_gen = 0ULL;
    for (;;) {
        pthread_mutex_lock(&g_pack_mu);
        while (g_pack_wave_gen == seen_gen && !g_pack_pool_stop) {
            pthread_cond_wait(&g_pack_cv, &g_pack_mu);
        }
        if (g_pack_pool_stop) {
            pthread_mutex_unlock(&g_pack_mu);
            break;
        }
        seen_gen = g_pack_wave_gen;
        const mf_pack_wave_job_t job = g_pack_job;
        pthread_mutex_unlock(&g_pack_mu);

        kvtier_pack_run_slice(&job, tid, MF_PACK_WORKERS + 1U);

        pthread_mutex_lock(&g_pack_mu);
        g_pack_workers_done++;
        if (g_pack_workers_done == MF_PACK_WORKERS) {
            pthread_cond_signal(&g_pack_done_cv);
        }
        pthread_mutex_unlock(&g_pack_mu);
    }
    return NULL;
}

static bool kvtier_ensure_pack_pool(void) {
    if (g_pack_pool_started) return true;
    g_pack_pool_stop = 0;
    g_pack_wave_gen = 0ULL;
    g_pack_workers_done = 0U;
    for (uint32_t w = 0U; w < MF_PACK_WORKERS; ++w) {
        if (pthread_create(&g_pack_thr[w], NULL, kvtier_pack_worker_fn,
                           (void *)(uintptr_t)(w + 1U)) != 0) {
            pthread_mutex_lock(&g_pack_mu);
            g_pack_pool_stop = 1;
            pthread_cond_broadcast(&g_pack_cv);
            pthread_mutex_unlock(&g_pack_mu);
            for (uint32_t j = 0U; j < w; ++j) {
                pthread_join(g_pack_thr[j], NULL);
            }
            return false;
        }
    }
    g_pack_pool_started = 1;
    return true;
}

static void kvtier_stop_pack_pool(void) {
    if (!g_pack_pool_started) return;
    pthread_mutex_lock(&g_pack_mu);
    g_pack_pool_stop = 1;
    pthread_cond_broadcast(&g_pack_cv);
    pthread_mutex_unlock(&g_pack_mu);
    for (uint32_t w = 0U; w < MF_PACK_WORKERS; ++w) {
        pthread_join(g_pack_thr[w], NULL);
    }
    g_pack_pool_started = 0;
}

static void kvtier_pack_wave_parallel(const struct ggml_tensor * k,
                                      const struct ggml_tensor * v,
                                      uint32_t n_head_kv,
                                      uint32_t base_page,
                                      uint32_t count,
                                      uint8_t * stage_base,
                                      uint32_t page_bytes,
                                      float (*lms)[MF_KVTIER_SUMMARY_DIM],
                                      uint32_t * hashes) {
    kvtier_ensure_f16_lut();
    mf_pack_wave_job_t job;
    job.k = k;
    job.v = v;
    job.n_head_kv = n_head_kv;
    job.base_page = base_page;
    job.count = count;
    job.stage_base = stage_base;
    job.page_bytes = page_bytes;
    job.lms = lms;
    job.hashes = hashes;
    if (count >= 8U && kvtier_ensure_pack_pool()) {
        pthread_mutex_lock(&g_pack_mu);
        g_pack_job = job;
        g_pack_workers_done = 0U;
        g_pack_wave_gen++;
        pthread_cond_broadcast(&g_pack_cv);
        pthread_mutex_unlock(&g_pack_mu);

        kvtier_pack_run_slice(&job, 0U, MF_PACK_WORKERS + 1U);

        pthread_mutex_lock(&g_pack_mu);
        while (g_pack_workers_done < MF_PACK_WORKERS) {
            pthread_cond_wait(&g_pack_done_cv, &g_pack_mu);
        }
        pthread_mutex_unlock(&g_pack_mu);
    } else {
        kvtier_pack_run_slice(&job, 0U, 1U);
    }
}

static uint64_t kvtier_compute_prefix_hash(const struct ggml_tensor * k, uint32_t n_valid) {
    /* Hash 9 fixed 64-token pages (dense tokens 0..255 + fixed logarithmic anchors
     * up to token 8,191). Because Layer-0 K depends only on single-token embeddings,
     * sparse 5-token probing could collide when distinct tenant headers align to
     * identical boilerplate positions; full-page hashing over pages {0..3,7,15,31,63,127}
     * stays 100% invariant to multi-turn appends while preventing prefix collisions. */
    const uint32_t full_pages = n_valid / MF_KVTIER_PAGE_TOKENS;
    const uint32_t page_probes[9] = {0U, 1U, 2U, 3U, 7U, 15U, 31U, 63U, 127U};
    uint64_t h = 0x517CC1B727220A95ULL;
    uint32_t hashed = 0U;
    for (uint32_t i = 0U; i < 9U; ++i) {
        if (page_probes[i] >= full_pages) break;
        const uint64_t s = (uint64_t)kvtier_page_k_hash32(k, page_probes[i]) * 0x9E3779B97F4A7C15ULL;
        h ^= s + 0xBF58476D1CE4E5B9ULL + (h << 6) + (h >> 2);
        hashed++;
    }
    if (hashed == 0U && n_valid > 0U) {
        const uint8_t * base = (const uint8_t *)k->data;
        const size_t row_bytes = kvtier_kv_row_bytes(k->type);
        const size_t st_t = k->nb[1];
        for (uint32_t t = 0U; t < n_valid && t < 64U; ++t) {
            const uint64_t s = mf_kvstore_hash64(base + (size_t)t * st_t, row_bytes);
            h ^= s + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        }
    }
    return (h | 1ULL);
}

static mf_kvtier_tenant_t * kvtier_activate_tenant(uint64_t sig, uint32_t est_pages) {
    if (g_active_tenant_idx >= 0 && g_tenants[g_active_tenant_idx].seq_id == sig) {
        g_tenants[g_active_tenant_idx].last_use = ++g_tenant_clock;
        return &g_tenants[g_active_tenant_idx];
    }

    /* Tenant switch: preserve outgoing tenant's per-layer speculative history
     * so revisits immediately recover ~92% speculative prefetch overlap on Token 0. */
    if (g_active_tenant_idx >= 0 && (uint32_t)g_active_tenant_idx < MF_KVTIER_MAX_TENANTS) {
        mf_kvtier_tenant_t * prev = &g_tenants[g_active_tenant_idx];
        for (uint32_t l = 0U; l < MF_KVTIER_MAX_LAYERS; ++l) {
            const uint32_t n = (g_paged_last_sel_n[l] <= MF_SPARSE_MAX_SELECTED)
                                   ? g_paged_last_sel_n[l]
                                   : MF_SPARSE_MAX_SELECTED;
            prev->last_sel_n[l] = n;
            for (uint32_t j = 0U; j < n; ++j) {
                prev->last_sel_chunks[l][j] = g_paged_last_sel[l][j].chunk_idx;
            }
        }
    }
    memset(g_paged_last_sel_n, 0, sizeof(g_paged_last_sel_n));
    g_paged_reaped_layer = UINT32_MAX;
    g_paged_reaped_n = 0U;

    for (uint32_t i = 0U; i < MF_KVTIER_MAX_TENANTS; ++i) {
        if (g_tenants[i].seq_id == sig) {
            g_active_tenant_idx = (int)i;
            g_tenants[i].last_use = ++g_tenant_clock;
            g_paged_tenant_hits++;
            for (uint32_t l = 0U; l < MF_KVTIER_MAX_LAYERS; ++l) {
                const uint32_t fp = g_tenants[i].paged_full_pages[l];
                const uint32_t n = g_tenants[i].last_sel_n[l];
                uint32_t dst_n = 0U;
                for (uint32_t j = 0U; j < n && j < MF_SPARSE_MAX_SELECTED; ++j) {
                    const uint32_t ch = g_tenants[i].last_sel_chunks[l][j];
                    if (ch < fp) {
                        g_paged_last_sel[l][dst_n].seq_id = sig;
                        g_paged_last_sel[l][dst_n].layer_id = l;
                        g_paged_last_sel[l][dst_n].chunk_idx = ch;
                        dst_n++;
                    }
                }
                g_paged_last_sel_n[l] = dst_n;
            }
            return &g_tenants[i];
        }
    }

    /* Evict LRU tenants if table is full or virtual page budget (~224K of 256K) is tight. */
    const uint32_t est_need = est_pages * ((g_num_layers > 0U) ? g_num_layers : 32U);
    for (;;) {
        int free_slot = -1;
        for (uint32_t i = 0U; i < MF_KVTIER_MAX_TENANTS; ++i) {
            if (g_tenants[i].seq_id == 0ULL) {
                free_slot = (int)i;
                break;
            }
        }
        mf_kv_pager_stats_t pst;
        mf_kv_pager_get_stats(g_kv_pager, &pst);
        const uint32_t cold_budget =
            (pst.cold_slot_count > 1024U) ? (pst.cold_slot_count - 1024U) : 1024U;
        const uint32_t virt_budget = (cold_budget < 224000U) ? cold_budget : 224000U;
        const bool over_budget = (pst.total_virtual_pages + est_need > virt_budget);
        if (free_slot >= 0 && !over_budget) {
            mf_kvtier_tenant_t * t = &g_tenants[free_slot];
            memset(t, 0, sizeof(*t));
            for (uint32_t l = 0U; l < MF_KVTIER_MAX_LAYERS; ++l) {
                t->tail_lm_page[l] = UINT32_MAX;
            }
            t->seq_id = sig;
            t->last_use = ++g_tenant_clock;
            g_active_tenant_idx = free_slot;
            return t;
        }
        int victim = -1;
        uint64_t best_use = UINT64_MAX;
        for (uint32_t i = 0U; i < MF_KVTIER_MAX_TENANTS; ++i) {
            if (g_tenants[i].seq_id != 0ULL && g_tenants[i].last_use < best_use) {
                best_use = g_tenants[i].last_use;
                victim = (int)i;
            }
        }
        if (victim < 0) {
            break;
        }
        const uint64_t vseq = g_tenants[victim].seq_id;
        if (g_kv_router != NULL) {
            (void)mf_kv_sparse_router_free_sequence(g_kv_router, vseq);
        }
        if (g_kv_pager != NULL) {
            (void)mf_kv_pager_free_sequence(g_kv_pager, vseq);
        }
        kvtier_tenant_free_hashes(&g_tenants[victim]);
        memset(&g_tenants[victim], 0, sizeof(g_tenants[victim]));
        g_paged_tenant_evicts++;
    }
    return NULL;
}

static float kvtier_dot_summary(const float a[MF_KVTIER_SUMMARY_DIM],
                                const float b[MF_KVTIER_SUMMARY_DIM]) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint32_t j = 0U; j < MF_KVTIER_SUMMARY_DIM; j += 4U) {
        s0 += a[j + 0U] * b[j + 0U];
        s1 += a[j + 1U] * b[j + 1U];
        s2 += a[j + 2U] * b[j + 2U];
        s3 += a[j + 3U] * b[j + 3U];
    }
    return (s0 + s1) + (s2 + s3);
}

static void kvtier_seed_wave_topk_l2(mf_kv_pager_t * pager,
                                     uint64_t seq_id,
                                     uint32_t lid,
                                     uint32_t prev_p,
                                     uint32_t prev_bn,
                                     uint32_t recent_start,
                                     uint8_t * stage_buf,
                                     uint32_t page_bytes,
                                     const float * prev_scores,
                                     float * top_sc,
                                     uint32_t * top_pg,
                                     uint32_t k_seed,
                                     float * io_min_sc,
                                     uint32_t * io_min_idx) {
    float min_sc = *io_min_sc;
    uint32_t min_idx = *io_min_idx;
    if (k_seed > 0U && prev_scores != NULL) {
        for (uint32_t bi = 0U; bi < prev_bn; ++bi) {
            const uint32_t cp = prev_p + bi;
            if (cp < 2U || cp >= recent_start) continue;
            const float sc = prev_scores[bi];
            if (sc > min_sc) {
                top_sc[min_idx] = sc;
                top_pg[min_idx] = cp;
                uint32_t nmin = 0U;
                float nval = top_sc[0];
                for (uint32_t j = 1U; j < k_seed; ++j) {
                    if (top_sc[j] < nval) {
                        nval = top_sc[j];
                        nmin = j;
                    }
                }
                min_sc = nval;
                min_idx = nmin;
            }
        }
        *io_min_sc = min_sc;
        *io_min_idx = min_idx;
    }

    mf_vkv_page_id_t spids[MF_VKV_MAX_PREFETCH_BATCH];
    void * sptrs[MF_VKV_MAX_PREFETCH_BATCH];
    uint32_t sn_seed = 0U;
    for (uint32_t bi = 0U; bi < prev_bn; ++bi) {
        const uint32_t cp = prev_p + bi;
        if (cp < 2U || cp >= recent_start) {
            spids[sn_seed].seq_id = seq_id;
            spids[sn_seed].layer_id = lid;
            spids[sn_seed].chunk_idx = cp;
            sptrs[sn_seed] = stage_buf + (size_t)bi * (size_t)page_bytes;
            sn_seed++;
            if (sn_seed == MF_VKV_MAX_PREFETCH_BATCH) {
                (void)mf_kv_pager_seed_l2_batch(pager, spids, sptrs, sn_seed);
                sn_seed = 0U;
            }
        }
    }
    const uint32_t prev_end = prev_p + prev_bn;
    for (uint32_t j = 0U; j < k_seed; ++j) {
        const uint32_t cp = top_pg[j];
        if (cp >= prev_p && cp < prev_end) {
            spids[sn_seed].seq_id = seq_id;
            spids[sn_seed].layer_id = lid;
            spids[sn_seed].chunk_idx = cp;
            sptrs[sn_seed] = stage_buf + (size_t)(cp - prev_p) * (size_t)page_bytes;
            sn_seed++;
            if (sn_seed == MF_VKV_MAX_PREFETCH_BATCH) {
                (void)mf_kv_pager_seed_l2_batch(pager, spids, sptrs, sn_seed);
                sn_seed = 0U;
            }
        }
    }
    if (sn_seed > 0U) {
        (void)mf_kv_pager_seed_l2_batch(pager, spids, sptrs, sn_seed);
    }
}

static bool kvtier_try_nvme_paged_attention(struct ggml_tensor * node,
                                            const struct ggml_tensor * had_mat,
                                            uint64_t dst_va,
                                            bool dst_is_f16) {
    const struct ggml_tensor * q = node->src[0];
    const struct ggml_tensor * k = node->src[1];
    const struct ggml_tensor * v = node->src[2];
    const struct ggml_tensor * mask = node->src[3];
    const struct ggml_tensor * sinks = node->src[4];
    const uint32_t d = (uint32_t)q->ne[0];
    const uint32_t n_q = (uint32_t)q->ne[1];
    const uint32_t n_kv = (uint32_t)k->ne[1];
    const uint32_t n_head = (uint32_t)q->ne[2];
    const uint32_t n_head_kv = (uint32_t)k->ne[2];
    if (d != 128U || n_q == 0U || n_q > MF_KVTIER_PAGED_MAX_NQ || (n_head / n_head_kv) < 2U) {
        return false;
    }
    if (n_q > 1U && mask != NULL &&
        (mask->ne[1] < (int64_t)n_q || (mask->nb[1] % sizeof(uint16_t)) != 0U)) {
        return false;
    }
    uint64_t had_va = 0ULL;
    uint32_t had_dim = 0U;
    if (had_mat != NULL) {
        if (!had_mat->data || had_mat->type != GGML_TYPE_F32 ||
            had_mat->ne[2] != 1 || had_mat->ne[3] != 1 ||
            had_mat->ne[0] != had_mat->ne[1] ||
            (had_mat->ne[0] != 64 && had_mat->ne[0] != 128) ||
            (size_t)had_mat->nb[0] != sizeof(float) ||
            (size_t)had_mat->nb[1] != (size_t)had_mat->ne[0] * sizeof(float) ||
            !mf_tensor_address(had_mat, &had_va) || (had_va & 15ULL) != 0ULL) {
            return false;
        }
        had_dim = (uint32_t)had_mat->ne[0];
    }

    float op_f1 = 0.0f, op_f2 = 0.0f, scale = 0.0f;
    memcpy(&scale, &node->op_params[0], sizeof(scale));
    memcpy(&op_f1, &node->op_params[1], sizeof(op_f1));
    memcpy(&op_f2, &node->op_params[2], sizeof(op_f2));
    if (op_f1 != 0.0f || op_f2 != 0.0f || node->op_params[3] != 10) {
        return false;
    }

    const uint64_t t0_fl = kvtier_now_us();
    if (!mf_queue_flush()) {
        return false;
    }
    const uint64_t t1_fl = kvtier_now_us();
    g_paged_us_flush += (t1_fl - t0_fl);
    /* Ensure background spec_io thread finished submitting Layer L's async NVMe
     * prefetch (completed ~1,400 us ago during GPU compute), then release Layer L-1
     * pins and reap Layer L's completed CQEs in ~4 us (0 syscalls)! */
    kvtier_wait_spec_launch_done();
    if ((g_paged_prev_n > 0U || g_paged_prev_ephemeral_slot != UINT32_MAX) && g_kv_pager != NULL) {
        if (g_paged_prev_n == 0U) {
            g_paged_prev_ph.req_count = 0U;
        }
        (void)mf_kv_pager_release_handle_ephemeral(g_kv_pager, &g_paged_prev_ph,
                                                   g_paged_prev_ephemeral_slot);
        g_paged_prev_n = 0U;
        g_paged_prev_ephemeral_slot = UINT32_MAX;
    }
    if (g_paged_spec_active) {
        kvtier_finish_and_release_spec_prefetch();
    }
    const uint64_t t2_reap = kvtier_now_us();
    g_paged_us_spec_reap += (t2_reap - t1_fl);

    const uint32_t thresh = kvtier_effective_sparse_thresh();
    const void * mask_ptr = (mask != NULL) ? mask->data : NULL;
    const bool is_layer0 = (g_num_layers == 0U || g_layers[0].k_base == k->data);
    uint32_t n_valid = 0U;
    bool full_mask_all_zero = false;
    if (!is_layer0 && g_graph_mask_cached && g_graph_mask_ptr == mask_ptr &&
        g_graph_mask_n_kv == n_kv && g_graph_mask_n_q == n_q) {
        n_valid = g_graph_mask_n_valid;
        full_mask_all_zero = (g_graph_mask_full_zero != 0);
    } else {
        g_graph_mask_cached = 0;
        if (mask_ptr != NULL && n_kv > 0U &&
            mf_f16_is_neg_inf_or_nan(((const uint16_t *)mask_ptr)[0])) {
            /* Non-zero-origin unified-KV slot (e.g. slot >= 1 under -np >= 2): bypass cleanly. */
            g_dense_bypass_dispatches++;
            return false;
        }
        if (mask_ptr != NULL && n_q > 1U) {
            const uint16_t * m_last =
                (const uint16_t *)((const uint8_t *)mask_ptr + (size_t)(n_q - 1U) * mask->nb[1]);
            n_valid = kvtier_count_valid_tokens_row(m_last, n_kv);
        } else {
            n_valid = kvtier_count_valid_tokens(mask, n_kv);
        }
        if (n_valid < thresh) {
            g_dense_bypass_dispatches++;
            return false;
        }
        const uint32_t fp_tok = (n_valid / MF_KVTIER_PAGE_TOKENS) * MF_KVTIER_PAGE_TOKENS;
        if (n_q == 1U) {
            full_mask_all_zero = kvtier_mask_range_all_zero(mask, fp_tok);
        } else if (mask_ptr == NULL) {
            full_mask_all_zero = true;
        } else {
            const uint32_t safe_tok =
                ((n_valid > n_q ? (n_valid - n_q) : 0U) / MF_KVTIER_PAGE_TOKENS) * MF_KVTIER_PAGE_TOKENS;
            bool all_z = true;
            for (uint32_t qi = 0U; qi < n_q; ++qi) {
                const uint16_t * mr =
                    (const uint16_t *)((const uint8_t *)mask_ptr + (size_t)qi * mask->nb[1]);
                if (!kvtier_mask_range_all_zero_row(mr, safe_tok)) {
                    all_z = false;
                    break;
                }
            }
            full_mask_all_zero = all_z;
        }
        g_graph_mask_ptr = mask_ptr;
        g_graph_mask_n_kv = n_kv;
        g_graph_mask_n_q = n_q;
        g_graph_mask_n_valid = n_valid;
        g_graph_mask_full_zero = full_mask_all_zero ? 1 : 0;
        g_graph_mask_cached = 1;
    }
    if (n_valid < thresh) {
        g_dense_bypass_dispatches++;
        return false;
    }

    if (!kvtier_ensure_paged_engine(n_head_kv, k->type, v->type)) {
        return false;
    }
    mf_kvtier_layer_state_t * layer = kvtier_find_or_add_layer(k->data);
    if (layer == NULL) {
        return false;
    }

    const uint32_t full_pages = n_valid / MF_KVTIER_PAGE_TOKENS;
    const uint32_t tail_tokens = n_valid % MF_KVTIER_PAGE_TOKENS;
    const uint32_t total_pages = full_pages + (tail_tokens > 0U ? 1U : 0U);
    const uint32_t lid = layer->layer_id;
    const uint64_t cur_buf_gen = mf_buffer_host_write_generation();
    const uint64_t cur_pf_gen = g_paged_prefill_epoch;
    mf_kvtier_tenant_t * ten = NULL;
    if (lid == 0U || g_active_tenant_idx < 0) {
        /* Steady +1 decode fast path: when neither a host KV write (restore/clear) nor a
         * prefill (n_q > 1) occurred since the previous token and n_valid > 8192, prefix
         * pages 0..127 are strictly invariant — skip 313-590 KiB cold-DRAM CRC32C rehash! */
        if (n_q == 1U && g_active_tenant_idx >= 0 &&
            !g_tenants[g_active_tenant_idx].last_was_multi_q[0] && n_valid > 8192U &&
            n_valid == g_tenants[g_active_tenant_idx].indexed_tokens[0] + 1U &&
            k->data == g_paged_prefix_k_ptr &&
            cur_buf_gen == g_paged_prefix_buf_gen &&
            cur_pf_gen == g_paged_prefix_pf_gen) {
            ten = &g_tenants[g_active_tenant_idx];
            ten->last_use = ++g_tenant_clock;
        } else {
            const uint64_t sig = kvtier_compute_prefix_hash(k, n_valid);
            ten = kvtier_activate_tenant(sig, total_pages);
            if (ten != NULL) {
                g_paged_prefix_k_ptr = k->data;
                g_paged_prefix_buf_gen = cur_buf_gen;
                g_paged_prefix_pf_gen = cur_pf_gen;
            }
        }
    } else {
        ten = &g_tenants[g_active_tenant_idx];
    }
    if (ten == NULL) {
        return false;
    }
    const uint64_t seq_id = ten->seq_id;

    const bool prev_multi_q = (ten->last_was_multi_q[lid] != 0U);
    if (ten->indexed_tokens[lid] > 0U &&
        (n_q > 1U || prev_multi_q || n_valid != ten->indexed_tokens[lid] + 1U)) {
        /* Once-per-turn boundary coherence check (0 overhead during steady +1 decode):
         * catches BOTH shorter branches, same-length edits, AND longer branches replacing
         * an earlier question! Pure multi-turn appends verify 1 page hash (~2 us) with 0
         * re-packs; branches binary-search the exact diverged page in <= 10 checks (~15 us)
         * and truncate stale router/pager pages so recent_pages never see stale turns. */
        const uint32_t prev_full = ten->paged_full_pages[lid];
        const uint32_t prev_indexed = ten->indexed_pages[lid];
        const uint32_t overlap = (full_pages < prev_full) ? full_pages : prev_full;
        uint32_t keep = overlap;
        if (overlap > 0U && ten->page_hashes[lid] != NULL &&
            overlap <= ten->page_hash_cap[lid]) {
            if (kvtier_page_k_hash32(k, overlap - 1U) != ten->page_hashes[lid][overlap - 1U]) {
                uint32_t lo = 0U;
                uint32_t hi = overlap - 1U;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1U);
                    if (kvtier_page_k_hash32(k, mid) == ten->page_hashes[lid][mid]) {
                        lo = mid + 1U;
                    } else {
                        hi = mid;
                    }
                }
                keep = lo;
            }
        } else if (n_valid < ten->indexed_tokens[lid]) {
            keep = (full_pages > 4U) ? (full_pages - 4U) : 0U;
        }
        if (keep < prev_full || total_pages < prev_indexed) {
            const uint32_t trunc_at = (keep < total_pages) ? keep : total_pages;
            (void)mf_kv_sparse_router_truncate_layer(g_kv_router, seq_id, lid, trunc_at);
            for (uint32_t dp = keep; dp < prev_full; ++dp) {
                mf_vkv_page_id_t dpid = {seq_id, lid, dp};
                (void)mf_kv_pager_discard_page(g_kv_pager, dpid);
            }
            ten->paged_full_pages[lid] = keep;
            ten->indexed_pages[lid] = keep;
            ten->indexed_tokens[lid] = keep * MF_KVTIER_PAGE_TOKENS;
            ten->tail_lm_page[lid] = UINT32_MAX;
            ten->tail_lm_tokens[lid] = 0U;
            if (lid < MF_KVTIER_MAX_LAYERS) {
                g_tail_cache_page[lid] = UINT32_MAX;
                g_tail_cache_tokens[lid] = 0U;
            }
            g_paged_last_sel_n[lid] = 0U;
            ten->last_sel_n[lid] = 0U;
        }
    }

    /* 1. Incrementally pack newly completed 64-token full pages into mf_kv_pager
     *    & index landmarks. When >= 4 pages need packing (Turn 1 cold ingest or
     *    multi-turn branch refresh), double-buffer batches of 32 directly to NVMe
     *    via overlapped wQD>=32 async io_uring write waves (CPU pack + NVMe DMA
     *    execute in hardware parallel without touching the GPU hot slab!). */
    float lm[MF_KVTIER_SUMMARY_DIM];
    float q_lm[MF_KVTIER_SUMMARY_DIM];
    bool q_lm_ready = false;
    const uint32_t new_full =
        (full_pages > ten->paged_full_pages[lid]) ? (full_pages - ten->paged_full_pages[lid]) : 0U;
    if (new_full >= 4U) {
        kvtier_build_query_landmark_nq(q, 128U, n_head, n_head_kv, n_q, q_lm);
        q_lm_ready = true;
        enum { BULK_N = 96U, K_SEED_MAX = 96U };
        uint32_t k_seed_want = 0U;
        if (g_paged_l2_slot_count >= 16000U) {
            k_seed_want = 64U;
        } else if (g_paged_l2_slot_count >= 6000U) {
            k_seed_want = 48U;
        } else if (g_paged_l2_slot_count > 0U) {
            k_seed_want = g_sparse_top_k_cold + 4U;
        }
        const char * ks_env = getenv("METAFLUX_NVME_K_SEED");
        if (ks_env != NULL && ks_env[0] != '\0') {
            unsigned long v = strtoul(ks_env, NULL, 10);
            k_seed_want = (v > K_SEED_MAX) ? K_SEED_MAX : (uint32_t)v;
        }
        const uint32_t k_seed = (k_seed_want <= K_SEED_MAX) ? k_seed_want : K_SEED_MAX;
        const size_t need_stage = (size_t)BULK_N * (size_t)g_paged_page_bytes;
        if (g_paged_pack_stage[0] == NULL || g_paged_pack_stage[1] == NULL ||
            g_paged_pack_stage_bytes < need_stage) {
            for (int sb = 0; sb < 2; ++sb) {
                free(g_paged_pack_stage[sb]);
                g_paged_pack_stage[sb] = NULL;
            }
            g_paged_pack_stage_bytes = 0U;
            const size_t stg_align =
                (need_stage >= (2U * 1024U * 1024U)) ? (2U * 1024U * 1024U) : 4096U;
            void * stg0 = NULL;
            void * stg1 = NULL;
            if (posix_memalign(&stg0, stg_align, need_stage) == 0 && stg0 != NULL &&
                posix_memalign(&stg1, stg_align, need_stage) == 0 && stg1 != NULL) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
                (void)madvise(stg0, need_stage, MADV_HUGEPAGE);
                (void)madvise(stg1, need_stage, MADV_HUGEPAGE);
#endif
                g_paged_pack_stage[0] = (uint8_t *)stg0;
                g_paged_pack_stage[1] = (uint8_t *)stg1;
                g_paged_pack_stage_bytes = need_stage;
            } else {
                free(stg0);
                free(stg1);
            }
        }
        if (g_paged_pack_stage[0] != NULL && g_paged_pack_stage[1] != NULL) {
            uint32_t p = ten->paged_full_pages[lid];
            const uint32_t recent_start = (full_pages > 6U) ? (full_pages - 6U) : 0U;
            float top_sc[K_SEED_MAX];
            uint32_t top_pg[K_SEED_MAX];
            for (uint32_t j = 0U; j < k_seed; ++j) {
                top_sc[j] = -1.0e30f;
                top_pg[j] = UINT32_MAX;
            }
            float min_sc = -1.0e30f;
            uint32_t min_idx = 0U;
            float wave_scores[2][BULK_N];
            mf_kv_prefetch_handle_t store_h;
            int store_active = 0;
            uint32_t prev_p = 0U;
            uint32_t prev_bn = 0U;
            uint32_t prev_sb = 0U;
            uint32_t sb = 0U;
            while (p < full_pages) {
                uint32_t bn = full_pages - p;
                if (bn > BULK_N) bn = BULK_N;
                mf_vkv_page_id_t bpids[BULK_N];
                void * bptrs[BULK_N];
                float blms[BULK_N][MF_KVTIER_SUMMARY_DIM];
                uint32_t bhashes[BULK_N];
                /* Pack stage[sb] + register INT8 landmarks + score against q_lm while the
                 * previous wave's NVMe O_DIRECT write (stage[prev_sb]) is still in flight. */
                kvtier_pack_wave_parallel(k, v, n_head_kv, p, bn, g_paged_pack_stage[sb],
                                          g_paged_page_bytes, blms, bhashes);
                for (uint32_t bi = 0U; bi < bn; ++bi) {
                    const uint32_t cp = p + bi;
                    bpids[bi].seq_id = seq_id;
                    bpids[bi].layer_id = lid;
                    bpids[bi].chunk_idx = cp;
                    bptrs[bi] = g_paged_pack_stage[sb] + (size_t)bi * (size_t)g_paged_page_bytes;
                    (void)mf_kv_sparse_router_register_page(g_kv_router, bpids[bi], blms[bi], MF_KVTIER_PAGE_TOKENS);
                    kvtier_tenant_set_page_hash(ten, lid, cp, bhashes[bi]);
                    wave_scores[sb][bi] = kvtier_dot_summary(q_lm, blms[bi]);
                }
                const int had_prev = store_active;
                if (store_active) {
                    if (mf_kv_pager_finish_store_cold_batch(g_kv_pager, &store_h) != MF_KV_OK) {
                        return false;
                    }
                    store_active = 0;
                }
                /* Submit stage[sb] NVMe write IMMEDIATELY after prev_sb finishes so the NVMe
                 * queue has zero idle bubble, then overlap prev_sb Top-K L2 pre-seeding with
                 * stage[sb]'s in-flight NVMe write wave! */
                if (mf_kv_pager_begin_store_cold_batch(g_kv_pager, bpids, bptrs, bn, &store_h) != MF_KV_OK) {
                    return false;
                }
                store_active = 1;
                if (had_prev) {
                    kvtier_seed_wave_topk_l2(g_kv_pager, seq_id, lid, prev_p, prev_bn, recent_start,
                                             g_paged_pack_stage[prev_sb], g_paged_page_bytes,
                                             wave_scores[prev_sb], top_sc, top_pg, k_seed,
                                             &min_sc, &min_idx);
                }
                prev_p = p;
                prev_bn = bn;
                prev_sb = sb;
                sb ^= 1U;
                g_paged_pages_packed += bn;
                g_sparse_pages_indexed += bn;
                p += bn;
            }
            if (store_active) {
                /* Overlap final wave's Top-K L2 seeding behind the final in-flight NVMe write! */
                kvtier_seed_wave_topk_l2(g_kv_pager, seq_id, lid, prev_p, prev_bn, recent_start,
                                         g_paged_pack_stage[prev_sb], g_paged_page_bytes,
                                         wave_scores[prev_sb], top_sc, top_pg, k_seed,
                                         &min_sc, &min_idx);
                if (mf_kv_pager_finish_store_cold_batch(g_kv_pager, &store_h) != MF_KV_OK) {
                    return false;
                }
            }
            ten->paged_full_pages[lid] = full_pages;
        }
    }
    for (uint32_t p = ten->paged_full_pages[lid]; p < full_pages; ++p) {
        const uint32_t t0 = p * MF_KVTIER_PAGE_TOKENS;
        mf_vkv_page_id_t pid = {seq_id, lid, p};
        mf_vkv_slot_view_t slot;
        if (mf_kv_pager_acquire_write(g_kv_pager, pid, &slot) != MF_KV_OK) {
            return false;
        }
        uint32_t page_hash = 0U;
        const bool incremental_lm =
            (ten->tail_lm_page[lid] == p && ten->tail_lm_tokens[lid] == MF_KVTIER_PAGE_TOKENS - 1U);
        kvtier_pack_ggml_kv_page_fused(k, v, n_head_kv, t0, MF_KVTIER_PAGE_TOKENS, slot.host_ptr,
                                       true, false, incremental_lm ? NULL : lm, &page_hash);
        if (mf_kv_pager_unpin_batch(g_kv_pager, &pid, 1U) != MF_KV_OK) {
            return false;
        }
        if (g_paged_force_cold) {
            (void)mf_kv_pager_evict_page(g_kv_pager, pid);
        }
        if (incremental_lm) {
            kvtier_accum_landmark_range(k, 128U, n_head_kv, t0 + MF_KVTIER_PAGE_TOKENS - 1U,
                                        t0 + MF_KVTIER_PAGE_TOKENS, ten->tail_lm_sum[lid]);
            const float inv_full = 1.0f / (float)MF_KVTIER_PAGE_TOKENS;
            for (uint32_t j = 0U; j < MF_KVTIER_SUMMARY_DIM; ++j) {
                lm[j] = ten->tail_lm_sum[lid][j] * inv_full;
            }
            ten->tail_lm_page[lid] = UINT32_MAX;
            ten->tail_lm_tokens[lid] = 0U;
        } else if (ten->tail_lm_page[lid] == p) {
            ten->tail_lm_page[lid] = UINT32_MAX;
            ten->tail_lm_tokens[lid] = 0U;
        }
        (void)mf_kv_sparse_router_register_page(g_kv_router, pid, lm, MF_KVTIER_PAGE_TOKENS);
        kvtier_tenant_set_page_hash(ten, lid, p, page_hash);
        g_paged_pages_packed++;
        g_sparse_pages_indexed++;
    }
    ten->paged_full_pages[lid] = full_pages;
    layer->paged_full_pages = full_pages;

    /* 2. Pack/refresh the single active partial tail page (1..63 tokens) into an O(1)
     *    zero-tombstone ephemeral hot slot using the L3-warm incremental 1-token tail cache
     *    (avoiding pager->pages[] hash inserts/tombstones AND 32x cold-DRAM token repacks!). */
    uint32_t tail_ephemeral_slot = UINT32_MAX;
    mf_vkv_page_id_t tail_pid = {seq_id, lid, full_pages};
    mf_vkv_slot_view_t tail_slot;
    memset(&tail_slot, 0, sizeof(tail_slot));
    if (tail_tokens > 0U) {
        const uint32_t tail_p = full_pages;
        if (mf_kv_pager_acquire_ephemeral_slot(g_kv_pager, &tail_slot) != MF_KV_OK) {
            return false;
        }
        tail_ephemeral_slot = tail_slot.hot_slot_id;
        if ((n_q > 1U || prev_multi_q) && lid < MF_KVTIER_MAX_LAYERS) {
            g_tail_cache_page[lid] = UINT32_MAX;
            g_tail_cache_tokens[lid] = 0U;
        }
        kvtier_pack_ephemeral_tail_cached(k, v, seq_id, lid, n_head_kv, tail_p, tail_tokens,
                                          cur_buf_gen, cur_pf_gen, tail_slot.host_ptr);
        if (ten->tail_lm_page[lid] != tail_p ||
            (full_pages * MF_KVTIER_PAGE_TOKENS) < thresh) {
            memset(lm, 0, sizeof(lm));
            (void)mf_kv_sparse_router_register_page(g_kv_router, tail_pid, lm, tail_tokens);
            ten->tail_lm_page[lid] = tail_p;
            ten->tail_lm_tokens[lid] = 0U;
        }
        g_paged_pages_packed++;
    } else if (lid < MF_KVTIER_MAX_LAYERS) {
        g_tail_cache_page[lid] = UINT32_MAX;
        g_tail_cache_tokens[lid] = 0U;
    }
    ten->indexed_pages[lid] = total_pages;
    ten->indexed_tokens[lid] = n_valid;
    layer->indexed_pages = total_pages;
    layer->indexed_tokens = n_valid;
    const uint64_t t3_pack = kvtier_now_us();
    g_paged_us_pack += (t3_pack - t2_reap);

    /* 3. Route Top-K sparse pages (2 sinks + top_k_cold + 6 recent) + runner-ups for spec overlap. */
    if (!q_lm_ready) {
        kvtier_build_query_landmark_nq(q, 128U, n_head, n_head_kv, n_q, q_lm);
    }
    mf_kv_sparse_selection_t sel;
    mf_vkv_page_id_t runner_ups[MF_SPARSE_MAX_SELECTED];
    uint32_t runner_up_n = 0U;
    const uint32_t hot_slot_count = g_paged_hot_slot_count;
    uint32_t want_extra = 0U;
    if (g_paged_spec_prefetch_flag) {
        if (hot_slot_count >= 128U) {
            want_extra = (g_paged_page_bytes <= 65536U) ? 24U : 16U;
        } else if (hot_slot_count >= 96U) {
            want_extra = 12U;
        }
    }
    if (mf_kv_sparse_router_select_ex(g_kv_router, seq_id, layer->layer_id, q_lm,
                                      g_sparse_top_k_cold, want_extra, &sel,
                                      want_extra ? runner_ups : NULL,
                                      want_extra ? &runner_up_n : NULL) != MF_KV_OK ||
        sel.dense_bypass || sel.count == 0U) {
        if (tail_ephemeral_slot != UINT32_MAX) {
            mf_kv_prefetch_handle_t empty_h;
            empty_h.req_count = 0U;
            (void)mf_kv_pager_release_handle_ephemeral(g_kv_pager, &empty_h, tail_ephemeral_slot);
        }
        g_dense_bypass_dispatches++;
        return false;
    }

    uint32_t chunks[MF_SPARSE_MAX_SELECTED];
    uint32_t n_sel = 0U;
    for (uint32_t i = 0U; i < sel.count && n_sel < MF_SPARSE_MAX_SELECTED; ++i) {
        if (sel.pages[i].chunk_idx < total_pages) {
            chunks[n_sel++] = sel.pages[i].chunk_idx;
        }
    }
    if (n_sel == 0U) {
        if (tail_ephemeral_slot != UINT32_MAX) {
            mf_kv_prefetch_handle_t empty_h;
            empty_h.req_count = 0U;
            (void)mf_kv_pager_release_handle_ephemeral(g_kv_pager, &empty_h, tail_ephemeral_slot);
        }
        return false;
    }
    kvtier_sort_chunks_asc(chunks, n_sel);

    mf_vkv_page_id_t sel_pids[MF_SPARSE_MAX_SELECTED];
    uint32_t sel_tokens = 0U;
    for (uint32_t i = 0U; i < n_sel; ++i) {
        sel_pids[i].seq_id = seq_id;
        sel_pids[i].layer_id = layer->layer_id;
        sel_pids[i].chunk_idx = chunks[i];
        const uint32_t t0 = chunks[i] * MF_KVTIER_PAGE_TOKENS;
        const uint32_t cnt = (t0 + MF_KVTIER_PAGE_TOKENS <= n_valid)
                                 ? MF_KVTIER_PAGE_TOKENS
                                 : (n_valid - t0);
        sel_tokens += cnt;
    }

    /* Account for cross-layer speculative prefetch coverage (including L_last -> L_0 wrap-around). */
    if (g_paged_reaped_layer == layer->layer_id && g_paged_reaped_n > 0U) {
        uint32_t hits = 0U;
        uint32_t needed = 0U;
        for (uint32_t i = 0U; i < n_sel; ++i) {
            if (chunks[i] >= full_pages) continue;
            needed++;
            for (uint32_t j = 0U; j < g_paged_reaped_n; ++j) {
                if (chunks[i] == g_paged_reaped_chunks[j]) {
                    hits++;
                    break;
                }
            }
        }
        g_paged_spec_pages_needed += needed;
        g_paged_spec_pages_hit += hits;
        g_paged_reaped_layer = UINT32_MAX;
        g_paged_reaped_n = 0U;
    }

    /* 4. Batched async io_uring O_DIRECT DMA into ImportedHost GPU BDA hot slab
     *    (completed full pages only; active partial tail page is already pinned in tail_slot!). */
    const uint64_t t4_route = kvtier_now_us();
    g_paged_us_route += (t4_route - t3_pack);
    const bool tail_in_sel =
        (tail_ephemeral_slot != UINT32_MAX && n_sel > 0U && chunks[n_sel - 1U] == full_pages);
    if (tail_ephemeral_slot != UINT32_MAX && !tail_in_sel) {
        mf_kv_prefetch_handle_t empty_h;
        empty_h.req_count = 0U;
        (void)mf_kv_pager_release_handle_ephemeral(g_kv_pager, &empty_h, tail_ephemeral_slot);
        tail_ephemeral_slot = UINT32_MAX;
    }
    const uint32_t n_prefetch = tail_in_sel ? (n_sel - 1U) : n_sel;
    mf_kv_prefetch_handle_t ph;
    ph.req_count = 0U;
    mf_kv_l2_copy_batch_t l2_ins;
    l2_ins.count = 0U;
    mf_vkv_slot_view_t slots[MF_SPARSE_MAX_SELECTED];
    int p_rc1 = MF_KV_OK;
    int p_rc2 = MF_KV_OK;
    if (n_prefetch > 0U) {
        p_rc1 = mf_kv_pager_begin_prefetch(g_kv_pager, sel_pids, n_prefetch, 0ULL, &ph);
        p_rc2 = (p_rc1 == MF_KV_OK)
                    ? mf_kv_pager_finish_prefetch_deferred_l2(g_kv_pager, &ph, slots, &l2_ins)
                    : p_rc1;
    }
    if (p_rc1 != MF_KV_OK || p_rc2 != MF_KV_OK) {
        if (l2_ins.count > 0U) {
            mf_kv_pager_complete_l2_insert(g_kv_pager, &l2_ins);
        }
        if (tail_ephemeral_slot != UINT32_MAX) {
            mf_kv_prefetch_handle_t empty_h;
            empty_h.req_count = 0U;
            (void)mf_kv_pager_release_handle_ephemeral(g_kv_pager, &empty_h, tail_ephemeral_slot);
        }
        static uint32_t err_log_cnt = 0U;
        if (err_log_cnt < 10U) {
            err_log_cnt++;
            mf_kv_pager_stats_t est;
            mf_kv_pager_get_stats(g_kv_pager, &est);
            fprintf(stderr,
                    "MetaFlux NVMe Paged WARN: prefetch failed layer=%u n_sel=%u "
                    "rc1=%d rc2=%d res=%u cold=%u pin=%u hot=%u\n",
                    layer->layer_id, n_sel, p_rc1, p_rc2,
                    est.resident_pages, est.cold_pages, est.pinned_pages, est.hot_slot_count);
            fflush(stderr);
        }
        return false;
    }
    if (tail_in_sel) {
        slots[n_sel - 1U] = tail_slot;
    }
    const uint64_t t5_io = kvtier_now_us();
    g_paged_us_delta_io += (t5_io - t4_route);

    /* 5. Populate double-buffered GPU-visible hot_slot_ids & per-slot exact f16 mask
     *    via zero-snoop non-temporal streaming stores, skipping all-zero mask writes
     *    for slots already clean in g_paged_slab_mask (~97% of pages on steady decode!). */
    const uint32_t bidx = g_paged_buf_idx & 1U;
    int32_t * ids_dst = g_paged_hot_ids[bidx];
    const uint16_t * m_src = (mask != NULL && mask->data != NULL)
                                 ? (const uint16_t *)mask->data
                                 : NULL;
    const int nt_gpu = kvtier_nt_mode();
    uint8_t * zmask = g_paged_slab_mask_zero;
    const uint32_t zslots = g_paged_slab_mask_zero_slots;
    int32_t tmp_ids[MF_SPARSE_MAX_SELECTED];
    bool all_sel_zero_mask = (n_q == 1U);
    if (n_q == 1U) {
        for (uint32_t i = 0U; i < n_sel; ++i) {
            const uint32_t hslot = slots[i].hot_slot_id;
            const bool is_l2 = (hslot & MF_VKV_SLOT_L2_BIT) != 0U;
            const uint32_t mask_slot = is_l2 ? (hot_slot_count + i) : hslot;
            const uint32_t t0 = chunks[i] * MF_KVTIER_PAGE_TOKENS;
            const uint32_t cnt = (t0 + MF_KVTIER_PAGE_TOKENS <= n_valid)
                                     ? MF_KVTIER_PAGE_TOKENS
                                     : (n_valid - t0);
            if (cnt == MF_KVTIER_PAGE_TOKENS) {
                bool all_zero = (full_mask_all_zero || m_src == NULL);
                if (!all_zero) {
                    const uint64_t * s64 = (const uint64_t *)(m_src + t0);
                    uint64_t or_bits = 0ULL;
                    for (uint32_t w = 0U; w < 16U; ++w) {
                        uint64_t v64;
                        memcpy(&v64, s64 + w, sizeof(v64));
                        or_bits |= v64;
                    }
                    all_zero = (or_bits == 0ULL);
                }
                if (all_zero) {
                    /* Bit 30 tells the GPU paged WMMA kernel this full 64-tok page has an
                     * all-zero mask -> skip both CPU slab_mask write AND GPU mask DRAM read! */
                    tmp_ids[i] = (int32_t)(hslot | 0x40000000U);
                } else {
                    all_sel_zero_mask = false;
                    tmp_ids[i] = (int32_t)hslot;
                    uint16_t * m_dst = g_paged_slab_mask + (size_t)mask_slot * MF_KVTIER_PAGE_TOKENS;
                    kvtier_nt_memcpy(m_dst, m_src + t0,
                                     (size_t)MF_KVTIER_PAGE_TOKENS * sizeof(uint16_t), nt_gpu);
                    if (!is_l2 && zmask != NULL && hslot < zslots) zmask[hslot] = 0U;
                }
            } else {
                all_sel_zero_mask = false;
                tmp_ids[i] = (int32_t)hslot;
                uint16_t * m_dst = g_paged_slab_mask + (size_t)mask_slot * MF_KVTIER_PAGE_TOKENS;
                uint16_t tmp_m[MF_KVTIER_PAGE_TOKENS];
                if (m_src != NULL) {
                    memcpy(tmp_m, m_src + t0, (size_t)cnt * sizeof(uint16_t));
                } else {
                    memset(tmp_m, 0, (size_t)cnt * sizeof(uint16_t));
                }
                for (uint32_t t = cnt; t < MF_KVTIER_PAGE_TOKENS; ++t) {
                    tmp_m[t] = 0xFC00U; /* IEEE-754 f16 -inf */
                }
                kvtier_nt_memcpy(m_dst, tmp_m, (size_t)MF_KVTIER_PAGE_TOKENS * sizeof(uint16_t), nt_gpu);
                if (!is_l2 && zmask != NULL && hslot < zslots) zmask[hslot] = 0U;
            }
        }
    } else {
        const size_t row_slots_elems =
            (size_t)(hot_slot_count + (g_pager_l2_gpu_va != 0ULL ? 64U : 0U)) *
            MF_KVTIER_PAGE_TOKENS;
        const uint32_t safe_zero_tok =
            ((n_valid > n_q ? (n_valid - n_q) : 0U) / MF_KVTIER_PAGE_TOKENS) * MF_KVTIER_PAGE_TOKENS;
        uint8_t page_is_zero[MF_SPARSE_MAX_SELECTED];
        for (uint32_t i = 0U; i < n_sel; ++i) {
            const uint32_t hslot = slots[i].hot_slot_id;
            const uint32_t t0 = chunks[i] * MF_KVTIER_PAGE_TOKENS;
            const bool is_z = (full_mask_all_zero && t0 + MF_KVTIER_PAGE_TOKENS <= safe_zero_tok);
            page_is_zero[i] = is_z ? 1U : 0U;
            tmp_ids[i] = is_z ? (int32_t)(hslot | 0x40000000U) : (int32_t)hslot;
        }
        for (uint32_t qi = 0U; qi < n_q; ++qi) {
            const uint16_t * m_src_q =
                (mask != NULL && mask->data != NULL)
                    ? (const uint16_t *)((const uint8_t *)mask->data + (size_t)qi * mask->nb[1])
                    : NULL;
            uint16_t * m_row_base = g_paged_slab_mask + (size_t)qi * row_slots_elems;
            for (uint32_t i = 0U; i < n_sel; ++i) {
                if (page_is_zero[i]) continue;
                const uint32_t hslot = slots[i].hot_slot_id;
                const bool is_l2 = (hslot & MF_VKV_SLOT_L2_BIT) != 0U;
                const uint32_t mask_slot = is_l2 ? (hot_slot_count + i) : hslot;
                uint16_t * m_dst = m_row_base + (size_t)mask_slot * MF_KVTIER_PAGE_TOKENS;
                const uint32_t t0 = chunks[i] * MF_KVTIER_PAGE_TOKENS;
                const uint32_t cnt = (t0 + MF_KVTIER_PAGE_TOKENS <= n_valid)
                                         ? MF_KVTIER_PAGE_TOKENS
                                         : (n_valid - t0);
                if (cnt == MF_KVTIER_PAGE_TOKENS) {
                    if (m_src_q == NULL) {
                        kvtier_nt_zero(m_dst, (size_t)MF_KVTIER_PAGE_TOKENS * sizeof(uint16_t), nt_gpu);
                    } else {
                        kvtier_nt_memcpy(m_dst, m_src_q + t0,
                                         (size_t)MF_KVTIER_PAGE_TOKENS * sizeof(uint16_t), nt_gpu);
                    }
                } else {
                    uint16_t tmp_m[MF_KVTIER_PAGE_TOKENS];
                    if (m_src_q != NULL) {
                        memcpy(tmp_m, m_src_q + t0, (size_t)cnt * sizeof(uint16_t));
                    } else {
                        memset(tmp_m, 0, (size_t)cnt * sizeof(uint16_t));
                    }
                    for (uint32_t t = cnt; t < MF_KVTIER_PAGE_TOKENS; ++t) {
                        tmp_m[t] = 0xFC00U;
                    }
                    kvtier_nt_memcpy(m_dst, tmp_m, (size_t)MF_KVTIER_PAGE_TOKENS * sizeof(uint16_t), nt_gpu);
                }
                if (!is_l2 && qi == 0U && zmask != NULL && hslot < zslots) {
                    zmask[hslot] = 0U;
                }
            }
        }
    }
    kvtier_nt_memcpy(ids_dst, tmp_ids, (size_t)n_sel * sizeof(int32_t), nt_gpu);
    kvtier_nt_fence(nt_gpu);

    uint64_t out_va = dst_va;
    uint64_t q_va = 0ULL;
    uint64_t sinks_va = 0ULL;
    if ((out_va == 0ULL && !mf_tensor_address(node, &out_va)) ||
        !mf_tensor_address(q, &q_va) ||
        (sinks != NULL && !mf_tensor_address(sinks, &sinks_va))) {
        if (l2_ins.count > 0U) {
            mf_kv_pager_complete_l2_insert(g_kv_pager, &l2_ins);
        }
        (void)mf_kv_pager_release_handle_ephemeral(g_kv_pager, &ph,
                                                   tail_in_sel ? tail_ephemeral_slot : UINT32_MAX);
        return false;
    }

    const uint32_t q_st_t = (uint32_t)(q->nb[1] / sizeof(float));
    const uint32_t q_st_h = (uint32_t)(q->nb[2] / sizeof(float));
    const uint32_t out_st_h = (uint32_t)(node->nb[1] / sizeof(float));
    const uint32_t out_st_t = (uint32_t)(node->nb[2] / sizeof(float));

    const uint32_t kv_flags = kvtier_kv_type_flags(k->type, v->type);
    const uint64_t eff_slab_mask_va = all_sel_zero_mask ? 0ULL : g_paged_slab_mask_va;
    const bool ok = mf_vk_direct_nvme_paged_flash_attn_l2(
        out_va, q_va, g_pager_gpu_va, g_pager_l2_gpu_va, g_paged_hot_ids_va[bidx],
        eff_slab_mask_va, sinks_va, had_va, had_dim, n_sel, hot_slot_count, n_head,
        n_head_kv, n_q, q_st_t, q_st_h, out_st_h, out_st_t, dst_is_f16 ? 1U : 0U, scale,
        kv_flags, g_paged_page_bytes);
    if (!ok) {
        if (l2_ins.count > 0U) {
            mf_kv_pager_complete_l2_insert(g_kv_pager, &l2_ins);
        }
        (void)mf_kv_pager_release_handle_ephemeral(g_kv_pager, &ph,
                                                   tail_in_sel ? tail_ephemeral_slot : UINT32_MAX);
        return false;
    }
    /* Keep pins alive until next layer's opening flush (or graph end): eliminates
     * 28 synchronous GPU flushes per decode token! Mark incomplete tail page for O(1)
     * atomic unpin+discard on release so decode incurs zero tail-page NVMe write amplification. */
    g_paged_prev_ph.req_count = ph.req_count;
    if (n_prefetch > 0U) {
        memcpy(g_paged_prev_ph.req_pages, ph.req_pages,
               (size_t)n_prefetch * sizeof(mf_vkv_page_id_t));
        memcpy(g_paged_prev_ph.req_entry_idx, ph.req_entry_idx,
               (size_t)n_prefetch * sizeof(uint32_t));
        memcpy(g_paged_prev_ph.req_slot_id, ph.req_slot_id,
               (size_t)n_prefetch * sizeof(uint32_t));
    }
    g_paged_prev_n = n_prefetch;
    g_paged_prev_ephemeral_slot = tail_in_sel ? tail_ephemeral_slot : UINT32_MAX;
    g_paged_buf_idx ^= 1U;

    /* Record this layer's completed full pages for next-token temporal speculation,
     * and offload cold-NVMe runner-up L2-miss filtering + Layer L+1 async io_uring
     * prefetch together to the background spec_worker (zero pager->mu lock on main thread!). */
    uint32_t spec_cap = 0U;
    if (hot_slot_count >= 128U) {
        /* 56 x 28 = 1,568 << 3,780 quantized 52 KiB L2 slots (48 x 28 = 1,344 < 1,536 F16 L2 slots). */
        spec_cap = (g_paged_page_bytes <= 65536U) ? 56U : 48U;
    } else if (hot_slot_count >= 96U) {
        spec_cap = 44U;
    } else if (hot_slot_count >= 64U) {
        spec_cap = 31U; /* 32 pinned (Layer L) + 31 spec (Layer L+1) = 63 <= 64 slots */
    }
    const uint32_t max_safe =
        (hot_slot_count > n_sel + 1U) ? (hot_slot_count - n_sel - 1U) : 0U;
    if (spec_cap > max_safe) {
        spec_cap = max_safe;
    }
    uint32_t spec_save_n = 0U;
    for (uint32_t i = 0U; i < n_sel && spec_save_n < spec_cap &&
                          spec_save_n < MF_SPARSE_MAX_SELECTED; ++i) {
        if (sel_pids[i].chunk_idx < full_pages) {
            g_paged_last_sel[layer->layer_id][spec_save_n++] = sel_pids[i];
        }
    }
    g_paged_last_sel_n[layer->layer_id] = spec_save_n;

    uint32_t next_l = layer->layer_id + 1U;
    if (next_l >= g_num_layers && g_num_layers > 1U && g_paged_last_sel_n[0] > 0U) {
        next_l = 0U;
    }
    const uint32_t sn =
        (g_paged_spec_prefetch_flag && hot_slot_count >= 64U &&
         next_l < MF_KVTIER_MAX_LAYERS)
            ? g_paged_last_sel_n[next_l]
            : 0U;
    /* Promote all L2-warm/resident runner-ups (0 extra NVMe DMA; L2->Slab hides behind
     * GPU FFN) while strictly capping cold NVMe-miss promotions to 8 (quantized) / 6 (F16). */
    const uint32_t ru_cold_budget =
        (hot_slot_count >= 128U) ? ((g_paged_page_bytes <= 65536U) ? 8U : 6U) : 4U;
    const bool offload_ru =
        (g_paged_spec_prefetch_flag && runner_up_n > 0U && spec_save_n < spec_cap &&
         next_l != layer->layer_id);
    if (runner_up_n > 0U && spec_save_n < spec_cap && !offload_ru) {
        mf_vkv_page_id_t chosen[MF_SPARSE_MAX_SELECTED];
        const uint32_t cap_lim = (spec_cap < MF_SPARSE_MAX_SELECTED) ? spec_cap : MF_SPARSE_MAX_SELECTED;
        const uint32_t cn = mf_kv_pager_select_spec_runners(
            g_kv_pager, runner_ups, runner_up_n, cap_lim - spec_save_n, ru_cold_budget, chosen);
        for (uint32_t i = 0U; i < cn && spec_save_n < cap_lim; ++i) {
            if (chosen[i].chunk_idx < full_pages) {
                g_paged_last_sel[layer->layer_id][spec_save_n++] = chosen[i];
            }
        }
        g_paged_last_sel_n[layer->layer_id] = spec_save_n;
    }
    const bool warm_next = (next_l < MF_KVTIER_MAX_LAYERS && next_l != layer->layer_id);
    if (sn > 0U || offload_ru || l2_ins.count > 0U || warm_next) {
        kvtier_submit_spec_async_ex((sn > 0U) ? g_paged_last_sel[next_l] : NULL, sn, next_l,
                                    warm_next ? seq_id : 0ULL,
                                    offload_ru ? runner_ups : NULL,
                                    offload_ru ? runner_up_n : 0U,
                                    layer->layer_id, spec_save_n, spec_cap, full_pages,
                                    ru_cold_budget,
                                    (l2_ins.count > 0U) ? &l2_ins : NULL);
    }

    ten->last_was_multi_q[lid] = (n_q > 1U) ? 1U : 0U;
    g_paged_us_dispatch += (kvtier_now_us() - t5_io);
    g_paged_exec_dispatches++;
    g_sparse_exec_dispatches++;
    g_sparse_tokens_evaluated += n_valid;
    g_sparse_tokens_selected += sel_tokens;
    if (!g_paged_exec_logged) {
        g_paged_exec_logged = 1;
        fprintf(stderr,
                "MetaFlux NVMe KV: LIVE paged FlashAttention active "
                "(n_valid=%u -> selected=%u tok/%u pages, %.1fx reduction, "
                "hot_slab=%.1f MiB/%u slots @ 0x%llx, l2_gpu_va=0x%llx, page=%u KiB)\n",
                n_valid, sel_tokens, n_sel, (double)n_valid / (double)sel_tokens,
                (double)g_paged_hot_pool_bytes / (1024.0 * 1024.0),
                hot_slot_count, (unsigned long long)g_pager_gpu_va,
                (unsigned long long)g_pager_l2_gpu_va,
                g_paged_page_bytes / 1024U);
        fflush(stderr);
    }
    return true;
}
#endif

bool metaflux_kvtier_try_sparse_attention_had_ex(struct ggml_tensor * node,
                                                 const struct ggml_tensor * had_mat,
                                                 uint64_t dst_va,
                                                 bool dst_is_f16) {
    const bool paged_on = metaflux_kvtier_paged_exec_enabled();
    const bool sparse_on = metaflux_kvtier_sparse_exec_enabled();
    if ((!sparse_on && !paged_on) || !g_nvme_active || node == NULL ||
        node->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const struct ggml_tensor * q = node->src[0];
    const struct ggml_tensor * k = node->src[1];
    const struct ggml_tensor * v = node->src[2];
    const struct ggml_tensor * mask = node->src[3];
    const struct ggml_tensor * sinks = node->src[4];
    if (q == NULL || k == NULL || v == NULL || node->data == NULL ||
        q->data == NULL || k->data == NULL || v->data == NULL) {
        return false;
    }
    const bool k_ok = (k->type == GGML_TYPE_F16) ||
                      (k->type == GGML_TYPE_Q8_0 && k->nb[0] == 34U) ||
                      (k->type == GGML_TYPE_Q4_0 && k->nb[0] == 18U);
    const bool v_ok = (v->type == GGML_TYPE_F16) ||
                      (v->type == GGML_TYPE_Q8_0 && v->nb[0] == 34U) ||
                      (v->type == GGML_TYPE_Q4_0 && v->nb[0] == 18U);
    const bool kv_quant = (k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16);
    const bool nq_ok = (q->ne[1] == 1) ||
                       (paged_on && q->ne[1] > 1 && q->ne[1] <= (int64_t)MF_KVTIER_PAGED_MAX_NQ);
    if (!nq_ok || q->ne[3] != 1 || q->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
        !k_ok || !v_ok ||
        (mask != NULL && mask->type != GGML_TYPE_F16)) {
        return false;
    }
    const uint32_t d = (uint32_t)q->ne[0];
    const uint32_t n_kv = (uint32_t)k->ne[1];
    const uint32_t n_head = (uint32_t)q->ne[2];
    const uint32_t n_head_kv = (uint32_t)k->ne[2];
    const uint32_t thresh = kvtier_effective_sparse_thresh();
    if (n_kv < thresh || d == 0U || (d % 8U) != 0U || d > 256U ||
        (dst_is_f16 && d != 128U) || n_head_kv == 0U ||
        (n_head % n_head_kv) != 0U) {
        return false;
    }
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    if (paged_on && d == 128U && (n_head / n_head_kv) >= 2U) {
        return kvtier_try_nvme_paged_attention(node, had_mat, dst_va, dst_is_f16);
    }
    /* On Vulkan-Uni, GQA-128 F16/Q8_0/Q4_0 decode runs the 100% GPU-resident 4-stage
     * DeepSelect sparse pipeline directly inside direct_dispatch (0 CPU flushes,
     * 0 CPU gather, full UniGraph capture/replay). */
    if (d == 128U && (n_head / n_head_kv) >= 2U) {
        return false;
    }
#endif
    if (q->ne[1] != 1 || had_mat != NULL || kv_quant) {
        return false;
    }
    float op_f1 = 0.0f, op_f2 = 0.0f, scale = 0.0f;
    memcpy(&scale, &node->op_params[0], sizeof(scale));
    memcpy(&op_f1, &node->op_params[1], sizeof(op_f1));
    memcpy(&op_f2, &node->op_params[2], sizeof(op_f2));
    if (op_f1 != 0.0f || op_f2 != 0.0f || node->op_params[3] != 10) {
        return false;
    }

    /* Flush pending GPU ops so Q and the latest K/V token are coherent in UMA RAM
     * and the previous layer's attention has finished reading compact buffers. */
    if (!mf_queue_flush()) {
        return false;
    }

    const uint32_t n_valid = kvtier_count_valid_tokens(mask, n_kv);
    if (n_valid < thresh) {
        g_dense_bypass_dispatches++;
        return false;
    }

    mf_kv_sparse_router_t * router = metaflux_ggml_kv_sparse_router();
    mf_kvtier_layer_state_t * layer = kvtier_find_or_add_layer(k->data);
    if (router == NULL || layer == NULL) {
        return false;
    }

    const uint32_t total_pages = (n_valid + MF_KVTIER_PAGE_TOKENS - 1U) / MF_KVTIER_PAGE_TOKENS;
    const size_t hash_len = ((size_t)d * 2U < 256U) ? (size_t)d * 2U : 256U;
    const uint64_t p0_hash = mf_kvstore_hash64(k->data, hash_len);
    const uint64_t seq_id = 1ULL;

    if (layer->first_page_hash != p0_hash || n_valid < layer->indexed_tokens) {
        layer->indexed_pages = 0U;
        layer->indexed_tokens = 0U;
        layer->first_page_hash = p0_hash;
    }

    /* Index any newly completed or trailing pages incrementally. */
    uint32_t start_p = layer->indexed_pages;
    if (start_p > 0U && layer->indexed_tokens < n_valid &&
        (layer->indexed_tokens % MF_KVTIER_PAGE_TOKENS) != 0U) {
        start_p--; /* refresh previously partial tail page */
    }
    float lm[MF_KVTIER_SUMMARY_DIM];
    for (uint32_t p = start_p; p < total_pages; ++p) {
        const uint32_t t0 = p * MF_KVTIER_PAGE_TOKENS;
        uint32_t t1 = t0 + MF_KVTIER_PAGE_TOKENS;
        if (t1 > n_valid) t1 = n_valid;
        kvtier_build_page_landmark(k, d, n_head_kv, t0, t1, lm);
        mf_vkv_page_id_t pid;
        memset(&pid, 0, sizeof(pid));
        pid.seq_id = seq_id;
        pid.layer_id = layer->layer_id;
        pid.chunk_idx = p;
        (void)mf_kv_sparse_router_register_page(router, pid, lm, t1 - t0);
        g_sparse_pages_indexed++;
    }
    layer->indexed_pages = total_pages;
    layer->indexed_tokens = n_valid;

    float q_lm[MF_KVTIER_SUMMARY_DIM];
    kvtier_build_query_landmark(q, d, n_head, n_head_kv, q_lm);

    mf_kv_sparse_selection_t sel;
    memset(&sel, 0, sizeof(sel));
    if (mf_kv_sparse_router_select(router, seq_id, layer->layer_id, q_lm,
                                   g_sparse_top_k_cold, &sel) != MF_KV_OK ||
        sel.dense_bypass || sel.count == 0U) {
        g_dense_bypass_dispatches++;
        return false;
    }

    uint32_t chunks[MF_SPARSE_MAX_SELECTED];
    uint32_t n_chunks = 0U;
    for (uint32_t i = 0U; i < sel.count && n_chunks < MF_SPARSE_MAX_SELECTED; ++i) {
        if (sel.pages[i].chunk_idx < total_pages) {
            chunks[n_chunks++] = sel.pages[i].chunk_idx;
        }
    }
    if (n_chunks == 0U) {
        return false;
    }
    kvtier_sort_chunks_asc(chunks, n_chunks);

    uint32_t sel_tokens = 0U;
    for (uint32_t i = 0U; i < n_chunks; ++i) {
        const uint32_t t0 = chunks[i] * MF_KVTIER_PAGE_TOKENS;
        uint32_t t1 = t0 + MF_KVTIER_PAGE_TOKENS;
        if (t1 > n_valid) t1 = n_valid;
        sel_tokens += (t1 - t0);
    }
    if (sel_tokens == 0U || sel_tokens >= n_valid) {
        g_dense_bypass_dispatches++;
        return false;
    }

    const size_t need_kv = (size_t)n_head_kv * (size_t)sel_tokens * (size_t)d * sizeof(uint16_t);
    const size_t need_mask = (size_t)sel_tokens * sizeof(uint16_t);
    if (!kvtier_ensure_compact_buffers(need_kv, need_mask)) {
        return false;
    }

    /* Gather selected K, V, and exact f16 mask pages into ImportedHost GPU BDA slabs. */
    const uint8_t * k_src = (const uint8_t *)k->data;
    const uint8_t * v_src = (const uint8_t *)v->data;
    const size_t row_bytes = (size_t)d * sizeof(uint16_t);
    const bool k_contig = (k->nb[1] == row_bytes);
    const bool v_contig = (v->nb[1] == row_bytes);

    for (uint32_t g = 0U; g < n_head_kv; ++g) {
        uint8_t * kd = (uint8_t *)g_compact_k + (size_t)g * (size_t)sel_tokens * row_bytes;
        uint8_t * vd = (uint8_t *)g_compact_v + (size_t)g * (size_t)sel_tokens * row_bytes;
        const uint8_t * ks_head = k_src + (size_t)g * k->nb[2];
        const uint8_t * vs_head = v_src + (size_t)g * v->nb[2];
        uint32_t dst_tok = 0U;
        for (uint32_t i = 0U; i < n_chunks; ++i) {
            const uint32_t t0 = chunks[i] * MF_KVTIER_PAGE_TOKENS;
            uint32_t t1 = t0 + MF_KVTIER_PAGE_TOKENS;
            if (t1 > n_valid) t1 = n_valid;
            const uint32_t cnt = t1 - t0;
            if (k_contig) {
                memcpy(kd + (size_t)dst_tok * row_bytes,
                       ks_head + (size_t)t0 * row_bytes,
                       (size_t)cnt * row_bytes);
            } else {
                for (uint32_t t = 0U; t < cnt; ++t) {
                    memcpy(kd + (size_t)(dst_tok + t) * row_bytes,
                           ks_head + (size_t)(t0 + t) * k->nb[1], row_bytes);
                }
            }
            if (v_contig) {
                memcpy(vd + (size_t)dst_tok * row_bytes,
                       vs_head + (size_t)t0 * row_bytes,
                       (size_t)cnt * row_bytes);
            } else {
                for (uint32_t t = 0U; t < cnt; ++t) {
                    memcpy(vd + (size_t)(dst_tok + t) * row_bytes,
                           vs_head + (size_t)(t0 + t) * v->nb[1], row_bytes);
                }
            }
            dst_tok += cnt;
        }
    }
    if (mask != NULL && mask->data != NULL) {
        const uint16_t * m_src = (const uint16_t *)mask->data;
        uint32_t dst_tok = 0U;
        for (uint32_t i = 0U; i < n_chunks; ++i) {
            const uint32_t t0 = chunks[i] * MF_KVTIER_PAGE_TOKENS;
            uint32_t t1 = t0 + MF_KVTIER_PAGE_TOKENS;
            if (t1 > n_valid) t1 = n_valid;
            const uint32_t cnt = t1 - t0;
            memcpy(g_compact_mask + dst_tok, m_src + t0, (size_t)cnt * sizeof(uint16_t));
            dst_tok += cnt;
        }
    }

    uint64_t out_va = dst_va;
    uint64_t q_va = 0ULL;
    uint64_t sinks_va = 0ULL;
    if ((out_va == 0ULL && !mf_tensor_address(node, &out_va)) ||
        !mf_tensor_address(q, &q_va) ||
        (sinks != NULL && !mf_tensor_address(sinks, &sinks_va))) {
        return false;
    }

    mf_compute_attention_sinks_request sargs;
    memset(&sargs, 0, sizeof(sargs));
    mf_compute_attention_request * args = &sargs.base;
    args->out = out_va;
    args->q = q_va;
    args->k = g_compact_k_va;
    args->v = g_compact_v_va;
    args->mask = (mask != NULL) ? g_compact_mask_va : 0ULL;
    args->dv = d;
    args->n_kv = sel_tokens;
    args->n_head = n_head;
    args->n_head_kv = n_head_kv;
    args->n_q = 1U;
    args->scale = scale;
    args->q_st_t = (uint32_t)(q->nb[1] / sizeof(float));
    args->q_st_h = (uint32_t)(q->nb[2] / sizeof(float));
    args->kv_st_k = d;
    args->kv_st_g = sel_tokens * d;
    args->mask_st_t = (mask != NULL) ? sel_tokens : 0U;
    args->out_st_h = (uint32_t)(node->nb[1] / sizeof(float));
    args->out_st_t = (uint32_t)(node->nb[2] / sizeof(float));
    args->mask_pass = (mask != NULL ? 1U : 0U) |
                      (dst_is_f16 ? 2U : 0U) |
                      (sinks_va != 0ULL ? 32U : 0U);
    sargs.sinks = sinks_va;

    const bool launched = (sinks_va != 0ULL)
        ? mf_adapter_compute(MF_COMPUTE_ATTENTION, &sargs, sizeof(sargs), NULL, 0)
        : mf_adapter_compute(MF_COMPUTE_ATTENTION, args, sizeof(*args), NULL, 0);
    if (!launched) {
        return false;
    }

    g_sparse_exec_dispatches++;
    g_sparse_tokens_evaluated += n_valid;
    g_sparse_tokens_selected += sel_tokens;
    if (!g_sparse_exec_logged) {
        g_sparse_exec_logged = 1;
        fprintf(stderr,
                "MetaFlux NVMe KV: DeepSelect sparse decode active "
                "(n_valid=%u -> selected=%u tokens, %.1fx reduction, "
                "compact_k_va=0x%llx)\n",
                n_valid, sel_tokens, (double)n_valid / (double)sel_tokens,
                (unsigned long long)g_compact_k_va);
        fflush(stderr);
    }
    return true;
}

bool metaflux_kvtier_try_sparse_attention_had(struct ggml_tensor * node,
                                              const struct ggml_tensor * had_mat,
                                              uint64_t dst_f16_va) {
    return metaflux_kvtier_try_sparse_attention_had_ex(node, had_mat, dst_f16_va,
                                                       dst_f16_va != 0ULL);
}

bool metaflux_kvtier_try_sparse_attention(struct ggml_tensor * node, uint64_t dst_f16_va) {
    return metaflux_kvtier_try_sparse_attention_had_ex(node, NULL, dst_f16_va,
                                                       dst_f16_va != 0ULL);
}

void metaflux_kvtier_observe_attention(const struct ggml_tensor * attn_node) {
    if (attn_node != NULL && attn_node->src[0] != NULL && attn_node->src[0]->ne[1] > 1) {
        g_paged_prefill_epoch++;
    }
    if (!g_nvme_active || attn_node == NULL || attn_node->src[1] == NULL) {
        return;
    }
    g_attn_nodes_observed++;
    const uint32_t n_kv = (uint32_t)attn_node->src[1]->ne[1];
    if (n_kv > g_max_n_kv_seen) {
        g_max_n_kv_seen = n_kv;
    }
    const uint32_t thresh = kvtier_effective_sparse_thresh();
    if (n_kv >= thresh) {
        g_sparse_threshold_hits++;
        if (metaflux_kvtier_paged_exec_enabled()) {
            /* Paged mode opens a model-shaped pager (exact 2*n_head_kv*64*128*2 B)
             * inside kvtier_ensure_paged_engine(); do not pre-open a 64 KiB pager. */
            return;
        }
        mf_kv_sparse_router_t * router = metaflux_ggml_kv_sparse_router();
        if (router != NULL && !g_sparse_armed_logged) {
            g_sparse_armed_logged = 1;
            fprintf(stderr,
                    "MetaFlux NVMe KV: sparse tier armed at n_kv=%u (>= %u), "
                    "pager_gpu_va=0x%llx\n",
                    n_kv, thresh, (unsigned long long)g_pager_gpu_va);
            fflush(stderr);
        }
    }
}

void metaflux_kvtier_observe_moe(const struct ggml_tensor * moe_node) {
    if (!g_nvme_active || moe_node == NULL || moe_node->src[0] == NULL) {
        return;
    }
    g_moe_nodes_observed++;
    const char * moe_env = getenv("METAFLUX_NVME_MOE_TIER");
#define MF_KVTIER_MAX_MOE_LAYERS 256U

    const char * exec_env = getenv("METAFLUX_NVME_MOE_EXEC");
    if ((moe_env != NULL && strcmp(moe_env, "1") == 0) ||
        (exec_env != NULL && strcmp(exec_env, "1") == 0)) {
        const uint32_t n_experts =
            (moe_node->src[0]->ne[2] > 0) ? (uint32_t)moe_node->src[0]->ne[2] : 8U;
        const uint32_t expert_bytes =
            (moe_node->src[0]->nb[2] >= 4096U && moe_node->src[0]->nb[2] <= 64U * 1024U * 1024U)
                ? (uint32_t)moe_node->src[0]->nb[2]
                : 65536U;
        mf_moe_tier_t * tier =
        metaflux_ggml_moe_tier(MF_KVTIER_MAX_MOE_LAYERS, n_experts, expert_bytes);
        if (tier != NULL && !g_moe_armed_logged) {
            g_moe_armed_logged = 1;
            fprintf(stderr,
                    "MetaFlux NVMe MoE: expert tier armed (experts=%u, bytes=%u), "
                    "moe_gpu_va=0x%llx\n",
                    n_experts, expert_bytes, (unsigned long long)g_moe_gpu_va);
            fflush(stderr);
        }
    }
}

typedef struct {
    const void * as_base;
    const void * last_ids_ptr;
    mf_moe_tier_t * tier;
    uint32_t layer_id;
    uint32_t n_experts;
    uint32_t expert_bytes;
    uint32_t as_fmt;
    uint32_t last_uniq_ids[MF_MOE_MAX_TOPK];
    uint32_t last_uniq_cnt;
    uint64_t first_hash;
} mf_kvtier_moe_layer_t;

#define MF_MOE_IDS_RING   4U
#define MF_MOE_PREV_RING  4U
#define MF_MOE_SPEC_WAVES 3U

typedef struct {
    mf_moe_tier_t * tier;
    uint32_t layer_id;
    uint32_t ids[MF_MOE_MAX_TOPK];
    uint32_t cnt;
} mf_moe_prev_pin_t;

typedef struct {
    mf_moe_tier_t * tier;
    uint32_t layer_id;
    mf_moe_prefetch_handle_t ph;
    uint32_t ids[MF_MOE_MAX_TOPK];
    uint32_t cnt;
    int active;
} mf_moe_spec_wave_t;

static mf_kvtier_moe_layer_t g_moe_layers[MF_KVTIER_MAX_MOE_LAYERS];
static uint32_t g_moe_num_layers = 0U;
static int32_t * g_moe_hot_ids[MF_MOE_IDS_RING] = {NULL, NULL, NULL, NULL};
static size_t g_moe_hot_ids_bytes[MF_MOE_IDS_RING] = {0U, 0U, 0U, 0U};
static uint64_t g_moe_hot_ids_va[MF_MOE_IDS_RING] = {0ULL, 0ULL, 0ULL, 0ULL};
static uint32_t g_moe_buf_idx = 0U;
static mf_moe_prev_pin_t g_moe_prev[MF_MOE_PREV_RING];
static uint32_t g_moe_prev_len = 0U;
static const void * g_moe_last_flushed_ids_ptr = NULL;
static const void * g_moe_last_dst_ptr = NULL;
static const void * g_moe_last_b_ptr = NULL;
static mf_moe_spec_wave_t g_moe_spec[MF_MOE_SPEC_WAVES];
static int g_moe_spec_prefetch_flag = 1;
static uint64_t g_moe_exec_dispatches = 0ULL;
static uint64_t g_moe_spec_launches = 0ULL;
static uint64_t g_moe_spec_experts_prefetched = 0ULL;
static uint64_t g_moe_spec_experts_hit = 0ULL;

static bool kvtier_moe_exec_enabled(void) {
    static int checked = 0;
    static int enabled = 0;
    if (!checked) {
        const char * env = getenv("METAFLUX_NVME_MOE_EXEC");
        enabled = (env != NULL && strcmp(env, "1") == 0) ? 1 : 0;
        const char * sp = getenv("METAFLUX_NVME_MOE_SPEC_PREFETCH");
        g_moe_spec_prefetch_flag = (sp != NULL && strcmp(sp, "0") == 0) ? 0 : 1;
        checked = 1;
    }
    return enabled != 0;
}

static void kvtier_moe_finish_spec_slot(uint32_t w) {
    if (w >= MF_MOE_SPEC_WAVES) return;
    mf_moe_spec_wave_t * sw = &g_moe_spec[w];
    if (!sw->active || sw->tier == NULL) {
        sw->active = 0;
        sw->tier = NULL;
        sw->layer_id = UINT32_MAX;
        sw->cnt = 0U;
        return;
    }
    mf_moe_expert_view_t tmp_views[MF_MOE_MAX_TOPK];
    if (mf_moe_tier_finish_prefetch(sw->tier, &sw->ph, tmp_views) == MF_KV_OK) {
        (void)mf_moe_tier_unpin_experts(sw->tier, sw->layer_id, sw->ids, sw->cnt);
    }
    sw->active = 0;
    sw->tier = NULL;
    sw->layer_id = UINT32_MAX;
    sw->cnt = 0U;
}

static void kvtier_moe_finish_and_release_spec(void) {
    for (uint32_t w = 0U; w < MF_MOE_SPEC_WAVES; ++w) {
        kvtier_moe_finish_spec_slot(w);
    }
}

static void kvtier_moe_release_prev(void) {
    for (uint32_t i = 0U; i < g_moe_prev_len; ++i) {
        if (g_moe_prev[i].cnt > 0U && g_moe_prev[i].tier != NULL) {
            (void)mf_moe_tier_unpin_experts(g_moe_prev[i].tier, g_moe_prev[i].layer_id,
                                            g_moe_prev[i].ids, g_moe_prev[i].cnt);
            g_moe_prev[i].cnt = 0U;
            g_moe_prev[i].tier = NULL;
        }
    }
    g_moe_prev_len = 0U;
}

static bool kvtier_ensure_moe_hot_ids(uint32_t bidx, size_t need_bytes) {
    if (!metaflux_bridge_up()) return false;
    const size_t aligned = (need_bytes + 4095U) & ~((size_t)4095U);
    if (g_moe_hot_ids[bidx] != NULL && g_moe_hot_ids_bytes[bidx] >= aligned) return true;
    free(g_moe_hot_ids[bidx]);
    g_moe_hot_ids[bidx] = NULL;
    g_moe_hot_ids_bytes[bidx] = 0U;
    g_moe_hot_ids_va[bidx] = 0ULL;
    void * ptr = NULL;
    if (posix_memalign(&ptr, 4096U, aligned) != 0 || ptr == NULL) return false;
    memset(ptr, 0, aligned);
    uint64_t va = 0ULL;
    if (mf_kfd_bridge_register_host_range(ptr, aligned, &va) != 0 || va == 0ULL) {
        free(ptr);
        return false;
    }
    g_moe_hot_ids[bidx] = (int32_t *)ptr;
    g_moe_hot_ids_bytes[bidx] = aligned;
    g_moe_hot_ids_va[bidx] = va;
    return true;
}

bool metaflux_kvtier_try_moe_mul_mat_id(struct ggml_tensor * node) {
#ifndef METAFLUX_GGML_BACKEND_VULKAN
    (void)node;
    return false;
#else
    if (!kvtier_moe_exec_enabled() || !g_nvme_active || node == NULL ||
        node->op != GGML_OP_MUL_MAT_ID || node->data == NULL ||
        node->src[0] == NULL || node->src[1] == NULL || node->src[2] == NULL ||
        node->src[0]->data == NULL || node->src[1]->data == NULL || node->src[2]->data == NULL) {
        return false;
    }
    const struct ggml_tensor * as = node->src[0];
    const struct ggml_tensor * b = node->src[1];
    const struct ggml_tensor * ids = node->src[2];
    uint32_t as_fmt = 0xFFU;
    const int64_t k_dim = as->ne[0];
    if (as->type == GGML_TYPE_F16 && (size_t)as->nb[0] == sizeof(uint16_t)) {
        as_fmt = 0U;
    } else if (as->type == GGML_TYPE_F32 && (size_t)as->nb[0] == sizeof(float)) {
        as_fmt = 1U;
    } else if (as->type == GGML_TYPE_Q8_0 && (k_dim % 32) == 0 && (size_t)as->nb[0] == 34U) {
        as_fmt = 2U;
    } else if (as->type == GGML_TYPE_Q4_0 && (k_dim % 32) == 0 && (size_t)as->nb[0] == 18U) {
        as_fmt = 3U;
    } else if (as->type == GGML_TYPE_Q4_K && (k_dim % 256) == 0 && (size_t)as->nb[0] == 144U) {
        as_fmt = 4U;
    } else if (as->type == GGML_TYPE_Q6_K && (k_dim % 256) == 0 && (size_t)as->nb[0] == 210U) {
        as_fmt = 5U;
    }
    if (as_fmt == 0xFFU || b->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        node->type != GGML_TYPE_F32) {
        return false;
    }
    const uint32_t n_experts = (uint32_t)as->ne[2];
    const uint32_t n_used = (uint32_t)ids->ne[0];
    const uint32_t n_tokens = (uint32_t)b->ne[2];
    const uint32_t expert_bytes = (uint32_t)as->nb[2];
    if (n_experts == 0U || n_used == 0U || n_tokens == 0U || expert_bytes < 4096U) {
        return false;
    }

    mf_moe_tier_t * tier =
        metaflux_ggml_moe_tier(MF_KVTIER_MAX_MOE_LAYERS, n_experts, expert_bytes);
    if (tier == NULL) return false;
    mf_moe_tier_stats_t mst;
    mf_moe_tier_get_stats(tier, &mst);
    if (mst.base_gpu_va == 0ULL || expert_bytes > mst.expert_bytes_aligned ||
        n_experts > mst.num_experts_per_layer) {
        return false;
    }

    /* Fast zero-sync intra-layer path: when up_exps/down_exps share the exact same
     * already-flushed ids->data within the same graph AND enough L1/L2 slots exist,
     * skip synchronous mf_queue_flush() so gate_exps + up_exps overlap on GPU! */
    const uint32_t moe_avail_slots =
        (mst.l2_gpu_va_registered && mst.l2_expert_slots > mst.hot_expert_slots)
            ? mst.l2_expert_slots
            : mst.hot_expert_slots;
    const bool same_ids_in_graph =
        (g_moe_last_flushed_ids_ptr != NULL && ids->data == g_moe_last_flushed_ids_ptr &&
         g_moe_prev_len < MF_MOE_PREV_RING &&
         (mst.pinned_experts + n_used * n_tokens) <= moe_avail_slots);
    const bool disjoint_no_barrier =
        same_ids_in_graph && (b->data == g_moe_last_b_ptr) &&
        (b->data != g_moe_last_dst_ptr) && (node->data != g_moe_last_dst_ptr);
    if (!same_ids_in_graph) {
        if (!mf_queue_flush()) return false;
        kvtier_moe_release_prev();
        g_moe_last_flushed_ids_ptr = ids->data;
        mf_moe_tier_get_stats(tier, &mst);
    }

    /* Find or persist this MoE weight tensor's experts into cold NVMe store. */
    mf_kvtier_moe_layer_t * ml = NULL;
    for (uint32_t i = 0U; i < g_moe_num_layers; ++i) {
        if (g_moe_layers[i].as_base == as->data &&
            g_moe_layers[i].n_experts == n_experts &&
            g_moe_layers[i].expert_bytes == expert_bytes &&
            g_moe_layers[i].as_fmt == as_fmt) {
            ml = &g_moe_layers[i];
            break;
        }
    }
    const uint64_t fhash = mf_kvstore_hash64(as->data, (expert_bytes < 256U) ? expert_bytes : 256U);
    if (ml == NULL) {
        if (g_moe_num_layers >= MF_KVTIER_MAX_MOE_LAYERS) return false;
        ml = &g_moe_layers[g_moe_num_layers];
        memset(ml, 0, sizeof(*ml));
        ml->as_base = as->data;
        ml->tier = tier;
        ml->layer_id = g_moe_num_layers++;
        ml->n_experts = n_experts;
        ml->expert_bytes = expert_bytes;
        ml->as_fmt = as_fmt;
        ml->first_hash = 0ULL;
    }
    ml->tier = tier;
    if (ml->first_hash != fhash) {
        kvtier_moe_finish_and_release_spec();
        if (mf_moe_tier_store_experts_batch(tier, ml->layer_id, 0U, n_experts,
                                            as->data, (size_t)expert_bytes,
                                            expert_bytes) != MF_KV_OK) {
            return false;
        }
        ml->first_hash = fhash;
    }

    /* Reap any matching (or passed) speculative wave while keeping future lookahead
     * waves (down_exps, Layer L+1 gate_exps) concurrently in flight in io_uring! */
    uint32_t spec_loaded_layer = UINT32_MAX;
    uint32_t spec_loaded_ids[MF_MOE_MAX_TOPK];
    uint32_t spec_loaded_cnt = 0U;
    for (uint32_t w = 0U; w < MF_MOE_SPEC_WAVES; ++w) {
        if (!g_moe_spec[w].active) continue;
        if (g_moe_spec[w].tier == tier && g_moe_spec[w].layer_id == ml->layer_id) {
            spec_loaded_layer = g_moe_spec[w].layer_id;
            spec_loaded_cnt = g_moe_spec[w].cnt;
            memcpy(spec_loaded_ids, g_moe_spec[w].ids,
                   (size_t)spec_loaded_cnt * sizeof(uint32_t));
            kvtier_moe_finish_spec_slot(w);
        } else if (g_moe_spec[w].layer_id < ml->layer_id) {
            kvtier_moe_finish_spec_slot(w);
        }
    }

    /* Collect unique routed experts across all tokens in this dispatch. */
    uint32_t uniq_ids[MF_MOE_MAX_TOPK];
    uint32_t u_cnt = 0U;
    const uint8_t * ids_bytes = (const uint8_t *)ids->data;
    for (uint32_t t = 0U; t < n_tokens; ++t) {
        const int32_t * row = (const int32_t *)(ids_bytes + (size_t)t * ids->nb[1]);
        for (uint32_t u = 0U; u < n_used; ++u) {
            const int32_t eid = row[u];
            if (eid < 0 || (uint32_t)eid >= n_experts) return false;
            bool dup = false;
            for (uint32_t k = 0U; k < u_cnt; ++k) {
                if (uniq_ids[k] == (uint32_t)eid) { dup = true; break; }
            }
            if (!dup) {
                if (u_cnt >= MF_MOE_MAX_TOPK || (u_cnt + 1U) > moe_avail_slots) {
                    return false;
                }
                uniq_ids[u_cnt++] = (uint32_t)eid;
            }
        }
    }
    if (u_cnt == 0U) return false;

    if (spec_loaded_layer == ml->layer_id && spec_loaded_cnt > 0U) {
        uint32_t hits = 0U;
        for (uint32_t i = 0U; i < u_cnt; ++i) {
            for (uint32_t j = 0U; j < spec_loaded_cnt; ++j) {
                if (uniq_ids[i] == spec_loaded_ids[j]) {
                    hits++;
                    break;
                }
            }
        }
        g_moe_spec_experts_hit += hits;
    }

    const uint32_t bidx = g_moe_buf_idx & (MF_MOE_IDS_RING - 1U);
    const size_t ids_need = (size_t)n_tokens * (size_t)n_used * sizeof(int32_t);
    if (!kvtier_ensure_moe_hot_ids(bidx, ids_need)) return false;

    /* Stream cold routed experts from NVMe -> Zero-Copy GPU-Direct L2 / Hot L1 slab. */
    mf_moe_prefetch_handle_t ph;
    mf_moe_expert_view_t views[MF_MOE_MAX_TOPK];
    if (mf_moe_tier_begin_prefetch(tier, ml->layer_id, uniq_ids, u_cnt, 0ULL, &ph) != MF_KV_OK ||
        mf_moe_tier_finish_prefetch(tier, &ph, views) != MF_KV_OK) {
        return false;
    }

    /* Remap expert IDs -> resident hot_slot_id inside tier's ImportedHost GPU BDA slab
     * via zero-snoop non-temporal stores so Radeon GPU reads never snoop CPU L1/L2. */
    const int nt_moe = kvtier_nt_mode();
    int32_t tmp_row[MF_MOE_MAX_TOPK];
    for (uint32_t t = 0U; t < n_tokens; ++t) {
        const int32_t * src_row = (const int32_t *)(ids_bytes + (size_t)t * ids->nb[1]);
        int32_t * dst_row = g_moe_hot_ids[bidx] + (size_t)t * (size_t)n_used;
        if (n_used <= MF_MOE_MAX_TOPK) {
            for (uint32_t u = 0U; u < n_used; ++u) {
                const uint32_t eid = (uint32_t)src_row[u];
                uint32_t hslot = 0U;
                for (uint32_t k = 0U; k < u_cnt; ++k) {
                    if (views[k].expert_id == eid) { hslot = views[k].hot_slot_id; break; }
                }
                tmp_row[u] = (int32_t)hslot;
            }
            kvtier_nt_memcpy(dst_row, tmp_row, (size_t)n_used * sizeof(int32_t), nt_moe);
        } else {
            for (uint32_t u = 0U; u < n_used; ++u) {
                const uint32_t eid = (uint32_t)src_row[u];
                uint32_t hslot = 0U;
                for (uint32_t k = 0U; k < u_cnt; ++k) {
                    if (views[k].expert_id == eid) { hslot = views[k].hot_slot_id; break; }
                }
                dst_row[u] = (int32_t)hslot;
            }
        }
    }
    kvtier_nt_fence(nt_moe);

    mf_compute_mul_mat_id_request req;
    memset(&req, 0, sizeof(req));
    if (!mf_tensor_address(node, &req.dst) || !mf_tensor_address(b, &req.b)) {
        (void)mf_moe_tier_unpin_experts(tier, ml->layer_id, uniq_ids, u_cnt);
        return false;
    }
    req.as = mst.base_gpu_va;
    req.ids = g_moe_hot_ids_va[bidx];
    req.as_nb1 = (uint64_t)as->nb[1];
    req.as_nb2 = (uint64_t)mst.expert_bytes_aligned;
    req.b_nb1 = (uint64_t)b->nb[1];
    req.b_nb2 = (uint64_t)b->nb[2];
    req.ids_nb1 = (uint64_t)n_used * sizeof(int32_t);
    req.dst_nb1 = (uint64_t)node->nb[1];
    req.dst_nb2 = (uint64_t)node->nb[2];
    req.k = (uint32_t)as->ne[0];
    req.n = (uint32_t)as->ne[1];
    req.n_experts = mst.hot_expert_slots;
    req.n_used = n_used;
    req.b_ne1 = (uint32_t)b->ne[1];
    req.n_tokens = n_tokens;
    /* Launch up to MF_MOE_SPEC_WAVES (3) concurrent async io_uring O_DIRECT prefetch
     * waves ahead (e.g. gate launches BOTH exact up + exact down + Layer L+1 gate!)
     * FIRST so multi-wave NVMe DMA overlaps Layer L's GPU MUL_MAT_ID execution! */
    if (g_moe_spec_prefetch_flag) {
        for (uint32_t ahead = 1U; ahead <= MF_MOE_SPEC_WAVES; ++ahead) {
            const uint32_t next_idx = ml->layer_id + ahead;
            if (next_idx >= g_moe_num_layers) break;
            const mf_kvtier_moe_layer_t * next_ml = &g_moe_layers[next_idx];
            if (next_ml->tier == NULL) continue;
            bool already_in_flight = false;
            int free_slot = -1;
            for (uint32_t w = 0U; w < MF_MOE_SPEC_WAVES; ++w) {
                if (g_moe_spec[w].active) {
                    if (g_moe_spec[w].tier == next_ml->tier &&
                        g_moe_spec[w].layer_id == next_ml->layer_id) {
                        already_in_flight = true;
                        break;
                    }
                } else if (free_slot < 0) {
                    free_slot = (int)w;
                }
            }
            if (already_in_flight || free_slot < 0) continue;
            const uint32_t * pred_ids = NULL;
            uint32_t pred_cnt = 0U;
            if (next_ml->last_ids_ptr == ids->data && next_ml->n_experts == n_experts) {
                /* Same ids tensor (e.g. gate->up->down within one MoE layer): 100% exact! */
                pred_ids = uniq_ids;
                pred_cnt = u_cnt;
            } else if (next_ml->last_uniq_cnt > 0U) {
                /* Cross-layer temporal speculation (down_L -> gate_{L+1}). */
                pred_ids = next_ml->last_uniq_ids;
                pred_cnt = next_ml->last_uniq_cnt;
            }
            if (pred_ids != NULL && pred_cnt > 0U) {
                mf_moe_tier_stats_t nmst;
                mf_moe_tier_get_stats(next_ml->tier, &nmst);
                const uint32_t next_avail =
                    (nmst.l2_gpu_va_registered && nmst.l2_expert_slots > nmst.hot_expert_slots)
                        ? nmst.l2_expert_slots
                        : nmst.hot_expert_slots;
                if ((nmst.pinned_experts + pred_cnt) <= next_avail) {
                    mf_moe_spec_wave_t * sw = &g_moe_spec[free_slot];
                    if (mf_moe_tier_begin_prefetch(next_ml->tier, next_ml->layer_id,
                                                   pred_ids, pred_cnt, 0ULL,
                                                   &sw->ph) == MF_KV_OK) {
                        sw->tier = next_ml->tier;
                        sw->layer_id = next_ml->layer_id;
                        memcpy(sw->ids, pred_ids, (size_t)pred_cnt * sizeof(uint32_t));
                        sw->cnt = pred_cnt;
                        sw->active = 1;
                        g_moe_spec_launches++;
                        g_moe_spec_experts_prefetched += pred_cnt;
                    }
                }
            }
        }
    }

    /* Bit 4 (16U) triggers FLUSH_ASYNC to overlap GPU with in-flight io_uring DMA;
     * Bit 5 (32U) adds NO_BARRIER on disjoint gate_exps -> up_exps for concurrent GPU execution! */
    req.flags = as_fmt | 16U | (disjoint_no_barrier ? 32U : 0U);

    bool ok = false;
    if (mst.l2_gpu_va_registered && mst.l2_gpu_va != 0ULL) {
        mf_compute_mul_mat_id_l2_request l2req;
        memset(&l2req, 0, sizeof(l2req));
        l2req.base = req;
        l2req.as_l2 = mst.l2_gpu_va;
        l2req.n_l2_experts = mst.l2_expert_slots;
        ok = mf_adapter_compute(MF_COMPUTE_GEMM, &l2req, sizeof(l2req), NULL, 0);
    } else {
        ok = mf_adapter_compute(MF_COMPUTE_GEMM, &req, sizeof(req), NULL, 0);
    }
    if (!ok) {
        kvtier_moe_finish_and_release_spec();
        (void)mf_moe_tier_unpin_experts(tier, ml->layer_id, uniq_ids, u_cnt);
        return false;
    }

    /* Queue deferred unpin into MF_MOE_PREV_RING (released at next layer's flush or graph end)
     * and record routing metadata for multi-wave intra-layer exact + temporal overlap. */
    if (g_moe_prev_len < MF_MOE_PREV_RING) {
        mf_moe_prev_pin_t * pp = &g_moe_prev[g_moe_prev_len++];
        pp->tier = tier;
        pp->layer_id = ml->layer_id;
        memcpy(pp->ids, uniq_ids, (size_t)u_cnt * sizeof(uint32_t));
        pp->cnt = u_cnt;
    } else {
        (void)mf_queue_flush();
        kvtier_moe_release_prev();
        (void)mf_moe_tier_unpin_experts(tier, ml->layer_id, uniq_ids, u_cnt);
    }
    g_moe_last_dst_ptr = node->data;
    g_moe_last_b_ptr = b->data;
    g_moe_buf_idx = (g_moe_buf_idx + 1U) & (MF_MOE_IDS_RING - 1U);
    ml->last_ids_ptr = ids->data;
    memcpy(ml->last_uniq_ids, uniq_ids, (size_t)u_cnt * sizeof(uint32_t));
    ml->last_uniq_cnt = u_cnt;
    g_moe_exec_dispatches++;
    return true;
#endif
}

__attribute__((visibility("default")))
void metaflux_ggml_kvtier_telemetry(mf_ggml_kvtier_telemetry_v1 * out) {
    if (out == NULL) return;
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->nvme_resolved = (uint32_t)g_nvme_resolved;
    out->nvme_active = (uint32_t)g_nvme_active;
    out->pager_active = (g_kv_pager != NULL) ? 1U : 0U;
    out->router_active = (g_kv_router != NULL) ? 1U : 0U;
    out->moe_tier_active = (g_moe_tier != NULL) ? 1U : 0U;
    out->chunk_bytes = g_nvme_cfg.chunk_bytes;
    out->min_sparse_ctx_tokens = kvtier_effective_sparse_thresh();
    out->max_n_kv_seen = g_max_n_kv_seen;
    out->pager_gpu_va = g_pager_gpu_va;
    out->moe_gpu_va = g_moe_gpu_va;
    out->attn_nodes_observed = g_attn_nodes_observed;
    out->sparse_threshold_hits = g_sparse_threshold_hits;
    out->moe_nodes_observed = g_moe_nodes_observed;
}

__attribute__((visibility("default")))
void metaflux_ggml_kvtier_sparse_stats(mf_ggml_kvtier_sparse_stats_v1 * out) {
    if (out == NULL) return;
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->sparse_exec_enabled = (uint32_t)(metaflux_kvtier_sparse_exec_enabled() ||
                                          metaflux_kvtier_paged_exec_enabled());
    out->top_k_cold = g_sparse_top_k_cold;
    out->page_tokens = MF_KVTIER_PAGE_TOKENS;
    out->min_sparse_ctx_tokens = kvtier_effective_sparse_thresh();
    out->active_layers = g_num_layers;
    out->pages_indexed = g_sparse_pages_indexed;
    out->sparse_exec_dispatches = g_sparse_exec_dispatches;
    out->dense_bypass_dispatches = g_dense_bypass_dispatches;
    out->tokens_evaluated_total = g_sparse_tokens_evaluated;
    out->tokens_selected_total = g_sparse_tokens_selected;
    out->compact_k_gpu_va = (g_compact_k_va != 0ULL) ? g_compact_k_va : g_pager_gpu_va;
    out->compact_v_gpu_va = (g_compact_v_va != 0ULL) ? g_compact_v_va : g_pager_gpu_va;
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    mf_vk_sparse_attn_stats_t vk_st;
    mf_vk_direct_sparse_attn_stats(&vk_st);
    if (!metaflux_kvtier_paged_exec_enabled() && vk_st.dispatches > 0ULL) {
        out->sparse_exec_enabled = vk_st.enabled;
        out->top_k_cold = vk_st.top_k_cold;
        out->min_sparse_ctx_tokens = vk_st.min_ctx_tokens;
        out->active_layers += vk_st.active_layers;
        out->pages_indexed += vk_st.pages_allocated;
        out->sparse_exec_dispatches += vk_st.dispatches;
        out->tokens_evaluated_total += vk_st.tokens_evaluated;
        out->tokens_selected_total += vk_st.tokens_selected;
        if (out->compact_k_gpu_va == 0ULL) out->compact_k_gpu_va = vk_st.landmark_gpu_va;
        if (out->compact_v_gpu_va == 0ULL) out->compact_v_gpu_va = vk_st.landmark_gpu_va;
    }
#endif
}

__attribute__((visibility("default")))
void metaflux_ggml_kvtier_moe_stats(mf_ggml_kvtier_moe_stats_v1 * out) {
    if (out == NULL) return;
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->moe_exec_enabled = (uint32_t)kvtier_moe_exec_enabled();
    out->moe_exec_dispatches = g_moe_exec_dispatches;
    out->spec_prefetches = g_moe_spec_launches;
    out->spec_experts_prefetched = g_moe_spec_experts_prefetched;
    out->spec_experts_hit = g_moe_spec_experts_hit;
    for (uint32_t b = 0U; b < g_moe_num_buckets; ++b) {
        if (g_moe_buckets[b].tier == NULL) continue;
        mf_moe_tier_stats_t mst;
        mf_moe_tier_get_stats(g_moe_buckets[b].tier, &mst);
        out->hot_expert_slots += mst.hot_expert_slots;
        out->stored_experts += mst.stored_experts;
        out->hot_hits += mst.hot_hits + mst.l2_hits;
        out->cold_loads += mst.cold_loads;
        out->evictions += mst.evictions;
        out->bytes_dma_read += mst.bytes_dma_read;
        if (out->base_gpu_va == 0ULL) out->base_gpu_va = mst.base_gpu_va;
    }
}

__attribute__((visibility("default")))
void metaflux_ggml_kvtier_paged_stats(mf_ggml_kvtier_paged_stats_v1 * out) {
    if (out == NULL) return;
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->paged_exec_enabled = (uint32_t)metaflux_kvtier_paged_exec_enabled();
    out->paged_exec_dispatches = g_paged_exec_dispatches;
    out->pages_packed = g_paged_pages_packed;
    out->spec_prefetches = g_paged_spec_launches;
    out->spec_pages_prefetched = g_paged_spec_pages_prefetched;
    out->spec_pages_hit = g_paged_spec_pages_hit;
    if (g_kv_pager != NULL) {
        mf_kv_pager_stats_t pst;
        mf_kv_pager_get_stats(g_kv_pager, &pst);
        out->page_bytes = pst.page_bytes;
        out->hot_slot_count = pst.hot_slot_count;
        out->resident_pages = pst.resident_pages;
        out->cold_pages = pst.cold_pages;
        out->hot_hits = pst.hot_hits;
        out->cold_faults = pst.cold_faults;
        out->clean_evictions_skipped = pst.clean_evictions_skipped;
        out->dirty_writebacks = pst.dirty_writebacks;
        out->bytes_dma_read = pst.bytes_dma_read;
        out->bytes_dma_written = pst.bytes_dma_written;
        out->base_gpu_va = pst.base_gpu_va;
    }
}

void metaflux_kvtier_end_graph(void) {
    g_graph_mask_cached = 0;
    kvtier_finish_and_release_spec_prefetch();
    if ((g_paged_prev_n > 0U || g_paged_prev_ephemeral_slot != UINT32_MAX) && g_kv_pager != NULL) {
        if (g_paged_prev_n == 0U) {
            g_paged_prev_ph.req_count = 0U;
        }
        (void)mf_kv_pager_release_handle_ephemeral(g_kv_pager, &g_paged_prev_ph,
                                                   g_paged_prev_ephemeral_slot);
        g_paged_prev_n = 0U;
        g_paged_prev_ephemeral_slot = UINT32_MAX;
    }
    kvtier_moe_finish_and_release_spec();
    kvtier_moe_release_prev();
    g_moe_last_flushed_ids_ptr = NULL;
    g_moe_last_dst_ptr = NULL;
    g_moe_last_b_ptr = NULL;
}

__attribute__((destructor))
static void metaflux_kvtier_shutdown(void) {
    metaflux_kvtier_end_graph();
    if (g_paged_exec_dispatches > 0ULL && g_kv_pager != NULL) {
        mf_kv_pager_stats_t pst;
        mf_kv_pager_get_stats(g_kv_pager, &pst);
        const double spec_hr = (g_paged_spec_pages_needed > 0ULL)
                                   ? (100.0 * (double)g_paged_spec_pages_hit /
                                      (double)g_paged_spec_pages_needed)
                                   : 0.0;
        uint32_t active_tenants = 0U;
        for (uint32_t ti = 0U; ti < MF_KVTIER_MAX_TENANTS; ++ti) {
            if (g_tenants[ti].seq_id != 0ULL) active_tenants++;
        }
        fprintf(stderr,
                "MetaFlux NVMe Paged KV summary: paged_dispatches=%llu pages_packed=%llu "
                "hot_slots=%u page=%uKiB hot_hits=%llu cold_faults=%llu "
                "clean_evicts=%llu writebacks=%llu dma_read=%.1fMiB dma_written=%.1fMiB "
                "spec_overlap=%llu(hit=%.1f%%) tenants=%u(hits=%llu,evicts=%llu) "
                "l2_hits=%llu(zc=%llu,l1_promo=%llu,l2=%.0fMiB,va=0x%llx)\n"
                "MetaFlux NVMe Paged KV profile (us/layer avg): flush=%.0f spec_reap=%.0f "
                "pack=%.0f route=%.0f delta_io=%.0f dispatch+spec_launch=%.0f\n",
                (unsigned long long)g_paged_exec_dispatches,
                (unsigned long long)g_paged_pages_packed,
                pst.hot_slot_count,
                pst.page_bytes / 1024U,
                (unsigned long long)pst.hot_hits,
                (unsigned long long)pst.cold_faults,
                (unsigned long long)pst.clean_evictions_skipped,
                (unsigned long long)pst.dirty_writebacks,
                (double)pst.bytes_dma_read / (1024.0 * 1024.0),
                (double)pst.bytes_dma_written / (1024.0 * 1024.0),
                (unsigned long long)g_paged_spec_launches,
                spec_hr,
                active_tenants,
                (unsigned long long)g_paged_tenant_hits,
                (unsigned long long)g_paged_tenant_evicts,
                (unsigned long long)pst.l2_hits,
                (unsigned long long)pst.l2_zero_copy_hits,
                (unsigned long long)pst.l1_promotions,
                (double)pst.l2_cache_bytes / (1024.0 * 1024.0),
                (unsigned long long)pst.l2_gpu_va,
                (double)g_paged_us_flush / (double)g_paged_exec_dispatches,
                (double)g_paged_us_spec_reap / (double)g_paged_exec_dispatches,
                (double)g_paged_us_pack / (double)g_paged_exec_dispatches,
                (double)g_paged_us_route / (double)g_paged_exec_dispatches,
                (double)g_paged_us_delta_io / (double)g_paged_exec_dispatches,
                (double)g_paged_us_dispatch / (double)g_paged_exec_dispatches);
        fflush(stderr);
    }
    mf_ggml_kvtier_sparse_stats_v1 sp_sum;
    metaflux_ggml_kvtier_sparse_stats(&sp_sum);
    if (sp_sum.sparse_exec_dispatches > 0ULL) {
        const double avg_eval = (double)sp_sum.tokens_evaluated_total / (double)sp_sum.sparse_exec_dispatches;
        const double avg_sel = (double)sp_sum.tokens_selected_total / (double)sp_sum.sparse_exec_dispatches;
        fprintf(stderr,
                "MetaFlux NVMe KV summary: sparse_dispatches=%llu dense_bypasses=%llu "
                "layers=%u pages_indexed=%llu avg_tokens=%.0f->%.0f (%.1fx reduction)\n",
                (unsigned long long)sp_sum.sparse_exec_dispatches,
                (unsigned long long)sp_sum.dense_bypass_dispatches,
                sp_sum.active_layers,
                (unsigned long long)sp_sum.pages_indexed,
                avg_eval, avg_sel, avg_eval / (avg_sel > 1.0 ? avg_sel : 1.0));
        fflush(stderr);
    }
    for (int b = 0; b < 2; ++b) {
        if (g_paged_hot_ids[b] != NULL && g_paged_hot_ids_va[b] != 0ULL) {
            kvtier_gpu_unregister_host(NULL, g_paged_hot_ids[b], 4096U);
        }
        free(g_paged_hot_ids[b]);
        g_paged_hot_ids[b] = NULL;
        g_paged_hot_ids_va[b] = 0ULL;
    }
    if (g_paged_slab_mask != NULL && g_paged_slab_mask_va != 0ULL) {
        kvtier_gpu_unregister_host(NULL, g_paged_slab_mask, g_paged_slab_mask_bytes);
    }
    free(g_paged_slab_mask);
    g_paged_slab_mask = NULL;
    g_paged_slab_mask_bytes = 0U;
    g_paged_slab_mask_va = 0ULL;
    free(g_tail_cache_buf);
    g_tail_cache_buf = NULL;
    g_tail_cache_layers = 0U;
    g_tail_cache_page_bytes = 0U;
    for (int sb = 0; sb < 2; ++sb) {
        free(g_paged_pack_stage[sb]);
        g_paged_pack_stage[sb] = NULL;
    }
    g_paged_pack_stage_bytes = 0U;
    for (uint32_t b = 0U; b < MF_MOE_IDS_RING; ++b) {
        if (g_moe_hot_ids[b] != NULL && g_moe_hot_ids_va[b] != 0ULL) {
            kvtier_gpu_unregister_host(NULL, g_moe_hot_ids[b], g_moe_hot_ids_bytes[b]);
        }
        free(g_moe_hot_ids[b]);
        g_moe_hot_ids[b] = NULL;
        g_moe_hot_ids_bytes[b] = 0U;
        g_moe_hot_ids_va[b] = 0ULL;
    }
    free(g_compact_k);
    free(g_compact_v);
    free(g_compact_mask);
    g_compact_k = NULL;
    g_compact_v = NULL;
    g_compact_mask = NULL;
    g_compact_kv_bytes = 0U;
    g_compact_mask_bytes = 0U;
    kvtier_finish_and_release_spec_prefetch();
    kvtier_stop_spec_worker();
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    kvtier_stop_pack_pool();
#endif
    for (uint32_t ti = 0U; ti < MF_KVTIER_MAX_TENANTS; ++ti) {
        kvtier_tenant_free_hashes(&g_tenants[ti]);
    }
    if (g_kv_router != NULL) {
        mf_kv_sparse_router_destroy(g_kv_router);
        g_kv_router = NULL;
    }
    if (g_kv_pager != NULL) {
        mf_kv_pager_close(g_kv_pager);
        g_kv_pager = NULL;
    }
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    if (g_pager_l1_bo_host != NULL && g_pager_l1_bo_bytes > 0U) {
        mf_vk_direct_free(g_pager_l1_bo_host, g_pager_l1_bo_bytes);
        g_pager_l1_bo_host = NULL;
        g_pager_l1_bo_bytes = 0U;
    }
#endif
    g_pager_gpu_va = 0ULL;
    g_pager_l2_gpu_va = 0ULL;
    for (uint32_t b = 0U; b < g_moe_num_buckets; ++b) {
        if (g_moe_buckets[b].tier != NULL) {
            mf_moe_tier_close(g_moe_buckets[b].tier);
            g_moe_buckets[b].tier = NULL;
        }
#ifdef METAFLUX_GGML_BACKEND_VULKAN
        if (g_moe_buckets[b].l1_bo_host != NULL && g_moe_buckets[b].l1_bo_bytes > 0U) {
            mf_vk_direct_free(g_moe_buckets[b].l1_bo_host, g_moe_buckets[b].l1_bo_bytes);
            g_moe_buckets[b].l1_bo_host = NULL;
            g_moe_buckets[b].l1_bo_bytes = 0U;
        }
#endif
    }
    g_moe_num_buckets = 0U;
    g_moe_tier = NULL;
}
