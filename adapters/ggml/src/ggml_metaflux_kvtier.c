/* MetaFlux ggml backend: integrated NVMe self-check, P2 virtual KV pager,
 * P3 online DeepSelect sparse Top-K KV execution, and P4 MoE expert NVMe
 * tiering lifecycle (pure C17). */
#define _POSIX_C_SOURCE 200809L

#include "ggml_metaflux_internal.h"
#include "metaflux_compute.h"
#include "metaflux_tensor.h"
#include "metaflux/transports/kvstore.h"
#include "metaflux/transports/nvme_selfcheck.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MF_KVTIER_SUMMARY_DIM 128U
#define MF_KVTIER_PAGE_TOKENS 64U
#define MF_KVTIER_MAX_LAYERS  128U

typedef struct {
    const void * k_base;
    uint32_t layer_id;
    uint32_t indexed_pages;
    uint32_t indexed_tokens;
    uint64_t first_page_hash;
} mf_kvtier_layer_state_t;

static int g_nvme_resolved = 0;
static int g_nvme_active = 0;
static int g_sparse_armed_logged = 0;
static int g_sparse_exec_logged = 0;
static int g_moe_armed_logged = 0;

static int g_sparse_exec_checked = 0;
static int g_sparse_exec_flag = 0;
static uint32_t g_sparse_top_k_cold = 24U;
static uint32_t g_sparse_min_ctx_override = 0U;

static mf_nvme_optimal_config_v1 g_nvme_cfg;
static mf_nvme_selfcheck_report_v1 g_nvme_rep;

static mf_kv_pager_t * g_kv_pager = NULL;
static mf_kv_sparse_router_t * g_kv_router = NULL;
static mf_moe_tier_t * g_moe_tier = NULL;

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
    const bool requested =
        force_resolve || sparse_req ||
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
    }
    return g_kv_router;
}

mf_moe_tier_t * metaflux_ggml_moe_tier(uint32_t num_layers,
                                       uint32_t num_experts,
                                       uint32_t expert_bytes) {
    if (g_moe_tier != NULL) {
        return g_moe_tier;
    }
    const mf_nvme_optimal_config_v1 * cfg = metaflux_ggml_nvme_config();
    if (cfg == NULL || cfg->effective_tier_mode != MF_NVME_TIER_FULL_TIERED) {
        return NULL;
    }
    if (num_layers < 64U) num_layers = 64U;
    if (num_experts == 0U) num_experts = 8U;
    if (expert_bytes < 65536U) expert_bytes = 65536U;

    uint32_t hot_slots = (num_experts < 8U) ? num_experts : 8U;
    const char * hs_env = getenv("METAFLUX_NVME_MOE_HOT_SLOTS");
    if (hs_env != NULL && hs_env[0] != '\0') {
        unsigned long v = strtoul(hs_env, NULL, 10);
        if (v >= 2UL && v <= 256UL) hot_slots = (uint32_t)v;
    }

    mf_moe_tier_opts_t mopts;
    mf_moe_tier_opts_init_default(&mopts, kvtier_resolve_dir(),
                                  num_layers, num_experts, expert_bytes);
    mopts.explicit_config = cfg;
    mopts.gpu_register = kvtier_gpu_register_host;
    mopts.hot_expert_slots = hot_slots;
    if (mf_moe_tier_open(&mopts, &g_moe_tier) == MF_KV_OK && g_moe_tier != NULL) {
        mf_moe_tier_stats_t mst;
        mf_moe_tier_get_stats(g_moe_tier, &mst);
        g_moe_gpu_va = mst.base_gpu_va;
    } else {
        g_moe_tier = NULL;
    }
    return g_moe_tier;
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

static uint32_t kvtier_count_valid_tokens(const struct ggml_tensor * mask, uint32_t n_kv) {
    if (mask == NULL || mask->data == NULL || n_kv == 0U) {
        return n_kv;
    }
    const uint16_t * m = (const uint16_t *)mask->data;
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

static void kvtier_build_page_landmark(const struct ggml_tensor * k, uint32_t d,
                                       uint32_t n_head_kv, uint32_t t0, uint32_t t1,
                                       float out_lm[MF_KVTIER_SUMMARY_DIM]) {
    memset(out_lm, 0, sizeof(float) * MF_KVTIER_SUMMARY_DIM);
    if (t1 <= t0 || n_head_kv == 0U || d == 0U) return;

    const uint32_t heads_used = (n_head_kv <= MF_KVTIER_SUMMARY_DIM) ? n_head_kv : MF_KVTIER_SUMMARY_DIM;
    const uint32_t slice = MF_KVTIER_SUMMARY_DIM / heads_used;
    const uint32_t stride = (d >= slice && slice > 0U) ? (d / slice) : 1U;
    const float inv_tok = 1.0f / (float)(t1 - t0);
    const uint8_t * k_bytes = (const uint8_t *)k->data;
    const size_t nb1 = k->nb[1];
    const size_t nb2 = k->nb[2];

    for (uint32_t g = 0U; g < heads_used; ++g) {
        float * dst = out_lm + g * slice;
        const uint8_t * head_base = k_bytes + (size_t)g * nb2;
        for (uint32_t t = t0; t < t1; ++t) {
            const uint16_t * row = (const uint16_t *)(head_base + (size_t)t * nb1);
            for (uint32_t j = 0U; j < slice; ++j) {
                const uint32_t c = (j * stride < d) ? (j * stride) : (d - 1U);
                dst[j] += mf_f16_to_f32(row[c]);
            }
        }
        for (uint32_t j = 0U; j < slice; ++j) {
            dst[j] *= inv_tok;
        }
    }
}

static void kvtier_build_query_landmark(const struct ggml_tensor * q, uint32_t d,
                                        uint32_t n_head, uint32_t n_head_kv,
                                        float out_q[MF_KVTIER_SUMMARY_DIM]) {
    memset(out_q, 0, sizeof(float) * MF_KVTIER_SUMMARY_DIM);
    if (n_head == 0U || n_head_kv == 0U || d == 0U) return;

    const uint32_t heads_used = (n_head_kv <= MF_KVTIER_SUMMARY_DIM) ? n_head_kv : MF_KVTIER_SUMMARY_DIM;
    const uint32_t slice = MF_KVTIER_SUMMARY_DIM / heads_used;
    const uint32_t stride = (d >= slice && slice > 0U) ? (d / slice) : 1U;
    const uint32_t gqa_ratio = (n_head >= n_head_kv) ? (n_head / n_head_kv) : 1U;
    const float inv_grp = 1.0f / (float)gqa_ratio;
    const uint8_t * q_bytes = (const uint8_t *)q->data;
    const size_t nb2 = q->nb[2];

    for (uint32_t g = 0U; g < heads_used; ++g) {
        float * dst = out_q + g * slice;
        for (uint32_t r = 0U; r < gqa_ratio; ++r) {
            const uint32_t h = g * gqa_ratio + r;
            const float * row = (const float *)(q_bytes + (size_t)h * nb2);
            for (uint32_t j = 0U; j < slice; ++j) {
                const uint32_t c = (j * stride < d) ? (j * stride) : (d - 1U);
                dst[j] += row[c];
            }
        }
        for (uint32_t j = 0U; j < slice; ++j) {
            dst[j] *= inv_grp;
        }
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

bool metaflux_kvtier_try_sparse_attention(struct ggml_tensor * node, uint64_t dst_f16_va) {
    if (!metaflux_kvtier_sparse_exec_enabled() || !g_nvme_active || node == NULL ||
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
    if (q->ne[1] != 1 || q->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
        k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
        (mask != NULL && mask->type != GGML_TYPE_F16)) {
        return false;
    }
    const uint32_t d = (uint32_t)q->ne[0];
    const uint32_t n_kv = (uint32_t)k->ne[1];
    const uint32_t n_head = (uint32_t)q->ne[2];
    const uint32_t n_head_kv = (uint32_t)k->ne[2];
    const uint32_t thresh = kvtier_effective_sparse_thresh();
    if (n_kv < thresh || d == 0U || (d % 8U) != 0U || d > 256U ||
        (dst_f16_va != 0ULL && d != 128U) || n_head_kv == 0U ||
        (n_head % n_head_kv) != 0U) {
        return false;
    }
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    /* On Vulkan-Uni, GQA-128 F16 decode runs the 100% GPU-resident 4-stage
     * DeepSelect sparse pipeline directly inside direct_dispatch (0 CPU flushes,
     * 0 CPU gather, full UniGraph capture/replay). */
    if (d == 128U && (n_head / n_head_kv) >= 2U) {
        return false;
    }
#endif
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

    uint64_t out_va = dst_f16_va;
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
                      (dst_f16_va != 0ULL ? 2U : 0U) |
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

void metaflux_kvtier_observe_attention(const struct ggml_tensor * attn_node) {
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
    const char * exec_env = getenv("METAFLUX_NVME_MOE_EXEC");
    if ((moe_env != NULL && strcmp(moe_env, "1") == 0) ||
        (exec_env != NULL && strcmp(exec_env, "1") == 0)) {
        const uint32_t n_experts =
            (moe_node->src[0]->ne[2] > 0) ? (uint32_t)moe_node->src[0]->ne[2] : 8U;
        const uint32_t expert_bytes =
            (moe_node->src[0]->nb[2] >= 4096U && moe_node->src[0]->nb[2] <= 64U * 1024U * 1024U)
                ? (uint32_t)moe_node->src[0]->nb[2]
                : 65536U;
        mf_moe_tier_t * tier = metaflux_ggml_moe_tier(64U, n_experts, expert_bytes);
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
    uint32_t layer_id;
    uint32_t n_experts;
    uint32_t expert_bytes;
    uint64_t first_hash;
} mf_kvtier_moe_layer_t;

static mf_kvtier_moe_layer_t g_moe_layers[64];
static uint32_t g_moe_num_layers = 0U;
static int32_t * g_moe_hot_ids = NULL;
static size_t g_moe_hot_ids_bytes = 0U;
static uint64_t g_moe_hot_ids_va = 0ULL;
static uint64_t g_moe_exec_dispatches = 0ULL;

static bool kvtier_moe_exec_enabled(void) {
    static int checked = 0;
    static int enabled = 0;
    if (!checked) {
        const char * env = getenv("METAFLUX_NVME_MOE_EXEC");
        enabled = (env != NULL && strcmp(env, "1") == 0) ? 1 : 0;
        checked = 1;
    }
    return enabled != 0;
}

static bool kvtier_ensure_moe_hot_ids(size_t need_bytes) {
    if (!metaflux_bridge_up()) return false;
    const size_t aligned = (need_bytes + 4095U) & ~((size_t)4095U);
    if (g_moe_hot_ids != NULL && g_moe_hot_ids_bytes >= aligned) return true;
    free(g_moe_hot_ids);
    g_moe_hot_ids = NULL;
    g_moe_hot_ids_bytes = 0U;
    g_moe_hot_ids_va = 0ULL;
    void * ptr = NULL;
    if (posix_memalign(&ptr, 4096U, aligned) != 0 || ptr == NULL) return false;
    memset(ptr, 0, aligned);
    uint64_t va = 0ULL;
    if (mf_kfd_bridge_register_host_range(ptr, aligned, &va) != 0 || va == 0ULL) {
        free(ptr);
        return false;
    }
    g_moe_hot_ids = (int32_t *)ptr;
    g_moe_hot_ids_bytes = aligned;
    g_moe_hot_ids_va = va;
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
    if ((as->type != GGML_TYPE_F16 && as->type != GGML_TYPE_F32) ||
        b->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || node->type != GGML_TYPE_F32) {
        return false;
    }
    const uint32_t n_experts = (uint32_t)as->ne[2];
    const uint32_t n_used = (uint32_t)ids->ne[0];
    const uint32_t n_tokens = (uint32_t)b->ne[2];
    const uint32_t expert_bytes = (uint32_t)as->nb[2];
    if (n_experts == 0U || n_used == 0U || n_tokens == 0U || expert_bytes < 4096U) {
        return false;
    }

    mf_moe_tier_t * tier = metaflux_ggml_moe_tier(64U, n_experts, expert_bytes);
    if (tier == NULL) return false;
    mf_moe_tier_stats_t mst;
    mf_moe_tier_get_stats(tier, &mst);
    if (mst.base_gpu_va == 0ULL || expert_bytes > mst.expert_bytes_aligned ||
        n_experts > mst.num_experts_per_layer) {
        return false;
    }

    /* Flush pending GPU ops so ids tensor and weights are coherent in UMA RAM. */
    if (!mf_queue_flush()) return false;

    /* Find or persist this MoE weight tensor's experts into cold NVMe store. */
    mf_kvtier_moe_layer_t * ml = NULL;
    for (uint32_t i = 0U; i < g_moe_num_layers; ++i) {
        if (g_moe_layers[i].as_base == as->data &&
            g_moe_layers[i].n_experts == n_experts &&
            g_moe_layers[i].expert_bytes == expert_bytes) {
            ml = &g_moe_layers[i];
            break;
        }
    }
    const uint64_t fhash = mf_kvstore_hash64(as->data, (expert_bytes < 256U) ? expert_bytes : 256U);
    if (ml == NULL) {
        if (g_moe_num_layers >= 64U) return false;
        ml = &g_moe_layers[g_moe_num_layers];
        ml->as_base = as->data;
        ml->layer_id = g_moe_num_layers++;
        ml->n_experts = n_experts;
        ml->expert_bytes = expert_bytes;
        ml->first_hash = 0ULL;
    }
    if (ml->first_hash != fhash) {
        const uint8_t * base_bytes = (const uint8_t *)as->data;
        for (uint32_t e = 0U; e < n_experts; ++e) {
            if (mf_moe_tier_store_expert(tier, ml->layer_id, e,
                                         base_bytes + (size_t)e * (size_t)expert_bytes,
                                         expert_bytes) != MF_KV_OK) {
                return false;
            }
        }
        ml->first_hash = fhash;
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
                if (u_cnt >= MF_MOE_MAX_TOPK || u_cnt >= mst.hot_expert_slots) {
                    /* wait: allow up to exact mst.hot_expert_slots unique experts */
                    if (u_cnt >= MF_MOE_MAX_TOPK || (u_cnt + 1U) > mst.hot_expert_slots) return false;
                }
                uniq_ids[u_cnt++] = (uint32_t)eid;
            }
        }
    }
    if (u_cnt == 0U) return false;

    const size_t ids_need = (size_t)n_tokens * (size_t)n_used * sizeof(int32_t);
    if (!kvtier_ensure_moe_hot_ids(ids_need)) return false;

    /* Stream cold routed experts from NVMe -> ImportedHost GPU BDA hot slab. */
    mf_moe_prefetch_handle_t ph;
    mf_moe_expert_view_t views[MF_MOE_MAX_TOPK];
    if (mf_moe_tier_begin_prefetch(tier, ml->layer_id, uniq_ids, u_cnt, 0ULL, &ph) != MF_KV_OK ||
        mf_moe_tier_finish_prefetch(tier, &ph, views) != MF_KV_OK) {
        return false;
    }

    /* Remap expert IDs -> resident hot_slot_id inside tier's ImportedHost GPU BDA slab. */
    for (uint32_t t = 0U; t < n_tokens; ++t) {
        const int32_t * src_row = (const int32_t *)(ids_bytes + (size_t)t * ids->nb[1]);
        int32_t * dst_row = g_moe_hot_ids + (size_t)t * (size_t)n_used;
        for (uint32_t u = 0U; u < n_used; ++u) {
            const uint32_t eid = (uint32_t)src_row[u];
            uint32_t hslot = 0U;
            for (uint32_t k = 0U; k < u_cnt; ++k) {
                if (views[k].expert_id == eid) { hslot = views[k].hot_slot_id; break; }
            }
            dst_row[u] = (int32_t)hslot;
        }
    }

    mf_compute_mul_mat_id_request req;
    memset(&req, 0, sizeof(req));
    if (!mf_tensor_address(node, &req.dst) || !mf_tensor_address(b, &req.b)) {
        (void)mf_moe_tier_unpin_experts(tier, ml->layer_id, uniq_ids, u_cnt);
        return false;
    }
    req.as = mst.base_gpu_va;
    req.ids = g_moe_hot_ids_va;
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
    req.flags = (as->type == GGML_TYPE_F32) ? 1U : 0U;

    const bool ok = mf_adapter_compute(MF_COMPUTE_GEMM, &req, sizeof(req), NULL, 0);
    if (ok) {
        (void)mf_queue_flush();
        g_moe_exec_dispatches++;
    }
    (void)mf_moe_tier_unpin_experts(tier, ml->layer_id, uniq_ids, u_cnt);
    return ok;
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
    out->sparse_exec_enabled = (uint32_t)metaflux_kvtier_sparse_exec_enabled();
    out->top_k_cold = g_sparse_top_k_cold;
    out->page_tokens = MF_KVTIER_PAGE_TOKENS;
    out->min_sparse_ctx_tokens = kvtier_effective_sparse_thresh();
    out->active_layers = g_num_layers;
    out->pages_indexed = g_sparse_pages_indexed;
    out->sparse_exec_dispatches = g_sparse_exec_dispatches;
    out->dense_bypass_dispatches = g_dense_bypass_dispatches;
    out->tokens_evaluated_total = g_sparse_tokens_evaluated;
    out->tokens_selected_total = g_sparse_tokens_selected;
    out->compact_k_gpu_va = g_compact_k_va;
    out->compact_v_gpu_va = g_compact_v_va;
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    mf_vk_sparse_attn_stats_t vk_st;
    mf_vk_direct_sparse_attn_stats(&vk_st);
    if (vk_st.dispatches > 0ULL) {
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
    if (g_moe_tier != NULL) {
        mf_moe_tier_stats_t mst;
        mf_moe_tier_get_stats(g_moe_tier, &mst);
        out->hot_expert_slots = mst.hot_expert_slots;
        out->stored_experts = mst.stored_experts;
        out->hot_hits = mst.hot_hits;
        out->cold_loads = mst.cold_loads;
        out->evictions = mst.evictions;
        out->bytes_dma_read = mst.bytes_dma_read;
        out->base_gpu_va = mst.base_gpu_va;
    }
}

__attribute__((destructor))
static void metaflux_kvtier_shutdown(void) {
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
    free(g_moe_hot_ids);
    g_moe_hot_ids = NULL;
    g_moe_hot_ids_bytes = 0U;
    g_moe_hot_ids_va = 0ULL;
    free(g_compact_k);
    free(g_compact_v);
    free(g_compact_mask);
    g_compact_k = NULL;
    g_compact_v = NULL;
    g_compact_mask = NULL;
    g_compact_kv_bytes = 0U;
    g_compact_mask_bytes = 0U;
    if (g_kv_router != NULL) {
        mf_kv_sparse_router_destroy(g_kv_router);
        g_kv_router = NULL;
    }
    if (g_kv_pager != NULL) {
        mf_kv_pager_close(g_kv_pager);
        g_kv_pager = NULL;
    }
    if (g_moe_tier != NULL) {
        mf_moe_tier_close(g_moe_tier);
        g_moe_tier = NULL;
    }
}
