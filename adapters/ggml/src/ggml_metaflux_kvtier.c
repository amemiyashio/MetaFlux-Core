/* MetaFlux ggml backend: integrated NVMe self-check, P2 virtual KV pager,
 * P3 sparse Top-K router, and P4 MoE expert NVMe tiering lifecycle (pure C17). */
#define _POSIX_C_SOURCE 200809L

#include "ggml_metaflux_internal.h"
#include "metaflux/transports/nvme_selfcheck.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_nvme_resolved = 0;
static int g_nvme_active = 0;
static int g_sparse_armed_logged = 0;
static int g_moe_armed_logged = 0;

static mf_nvme_optimal_config_v1 g_nvme_cfg;
static mf_nvme_selfcheck_report_v1 g_nvme_rep;

static mf_kv_pager_t * g_kv_pager = NULL;
static mf_kv_sparse_router_t * g_kv_router = NULL;
static mf_moe_tier_t * g_moe_tier = NULL;

static uint64_t g_attn_nodes_observed = 0;
static uint64_t g_sparse_threshold_hits = 0;
static uint64_t g_moe_nodes_observed = 0;
static uint32_t g_max_n_kv_seen = 0;
static uint64_t g_pager_gpu_va = 0;
static uint64_t g_moe_gpu_va = 0;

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
    return mf_kfd_bridge_register_host_range(host_ptr, bytes, out_va);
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
    const bool requested =
        force_resolve ||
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
    /* Keep default lazy hot slab bounded (4 MiB unless overridden) so
     * activation is instantaneous while backing multi-GiB cold KV. */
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
    mf_kv_sparse_router_opts_init_default(&ropts, 64U, 64U);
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
    if (num_layers == 0U) num_layers = 1U;
    if (num_experts == 0U) num_experts = 8U;
    if (expert_bytes < 4096U) expert_bytes = 65536U;

    mf_moe_tier_opts_t mopts;
    mf_moe_tier_opts_init_default(&mopts, kvtier_resolve_dir(),
                                  num_layers, num_experts, expert_bytes);
    mopts.explicit_config = cfg;
    mopts.gpu_register = kvtier_gpu_register_host;
    mopts.hot_expert_slots = (num_experts < 8U) ? num_experts : 8U;
    if (mf_moe_tier_open(&mopts, &g_moe_tier) == MF_KV_OK && g_moe_tier != NULL) {
        mf_moe_tier_stats_t mst;
        mf_moe_tier_get_stats(g_moe_tier, &mst);
        g_moe_gpu_va = mst.base_gpu_va;
    } else {
        g_moe_tier = NULL;
    }
    return g_moe_tier;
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
    const uint32_t thresh = g_nvme_cfg.min_sparse_ctx_tokens
                                ? g_nvme_cfg.min_sparse_ctx_tokens
                                : 8192U;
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
    if (moe_env != NULL && strcmp(moe_env, "1") == 0) {
        const uint32_t n_experts =
            (moe_node->src[0]->ne[2] > 0) ? (uint32_t)moe_node->src[0]->ne[2] : 8U;
        const uint32_t expert_bytes =
            (moe_node->src[0]->nb[2] >= 4096U && moe_node->src[0]->nb[2] <= 64U * 1024U * 1024U)
                ? (uint32_t)moe_node->src[0]->nb[2]
                : 65536U;
        mf_moe_tier_t * tier = metaflux_ggml_moe_tier(1U, n_experts, expert_bytes);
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
    out->min_sparse_ctx_tokens = g_nvme_cfg.min_sparse_ctx_tokens;
    out->max_n_kv_seen = g_max_n_kv_seen;
    out->pager_gpu_va = g_pager_gpu_va;
    out->moe_gpu_va = g_moe_gpu_va;
    out->attn_nodes_observed = g_attn_nodes_observed;
    out->sparse_threshold_hits = g_sparse_threshold_hits;
    out->moe_nodes_observed = g_moe_nodes_observed;
}

__attribute__((destructor))
static void metaflux_kvtier_shutdown(void) {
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
