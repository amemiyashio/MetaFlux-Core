/* MetaFlux ggml backend: device entry, graph executor, and async lifecycle. */
#define _POSIX_C_SOURCE 200809L

#include "ggml_metaflux_internal.h"

#include "metaflux_compute.h"
#include "metaflux_matmul.h"
#include "metaflux_ops.h"
#include "metaflux_quant.h"
#include "metaflux_tensor.h"
#include "metaflux/platform/amd_power.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------------- lifecycle */

static int metaflux_bridge_state = -1; /* -1 unknown, 1 up, 0 unavailable */
static int metaflux_power_logged = 0;

static void metaflux_log_power_status_once(void) {
    if (metaflux_power_logged) {
        return;
    }
    mf_power_caps_v1 caps;
    mf_power_telemetry_v1 tel;
    memset(&caps, 0, sizeof(caps));
    memset(&tel, 0, sizeof(tel));
    caps.struct_size = (uint32_t)sizeof(caps);
    tel.struct_size = (uint32_t)sizeof(tel);
    if (mf_power_query_caps(&caps) != MF_BACKEND_SUCCESS ||
        mf_power_read_telemetry(&tel) != MF_BACKEND_SUCCESS) {
        return;
    }
    const char * verbose = getenv("METAFLUX_POWER_VERBOSE");
    const bool show = (tel.effective_mode != MF_POWER_MODE_AUTO) ||
                      (verbose != NULL && strcmp(verbose, "1") == 0);
    if (!show) {
        return;
    }
    metaflux_power_logged = 1;
    char summary[384];
    mf_amd_power_format_summary(&caps, &tel, summary, sizeof(summary));
    fprintf(stderr, "MetaFlux power: %s\n", summary);
    fflush(stderr);
}

bool metaflux_bridge_up(void) {
    if (metaflux_bridge_state < 0) {
        metaflux_bridge_state = (mf_runtime_amd_init() == 0) ? 1 : 0;
        if (metaflux_bridge_state == 0) {
            fprintf(stderr, "MetaFlux backend: the KFD bridge is unavailable, so no operator is "
                            "claimed and the client keeps the graph where it is\n");
        } else {
            metaflux_log_power_status_once();
            metaflux_kvtier_init_once(false);
        }
    }
    return metaflux_bridge_state == 1;
}

static bool metaflux_async_backend_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char * env = getenv("MF_METAFLUX_ASYNC_BACKEND");
        cached = (!env || strcmp(env, "0") != 0) ? 1 : 0;
    }
    return cached != 0;
}

/* ------------------------------------------------------------------ device */

static const char * metaflux_dev_name(ggml_backend_dev_t dev) {
    (void) dev;
    return METAFLUX_DEVICE_NAME;
}

static const char * metaflux_dev_description(ggml_backend_dev_t dev) {
    (void) dev;
    return METAFLUX_DEVICE_DESC;
}

static void metaflux_dev_memory(ggml_backend_dev_t dev, size_t * free_bytes, size_t * total_bytes) {
    (void) dev;
    size_t available = 0;
    FILE * f = fopen("/proc/meminfo", "r");
    if (f != NULL) {
        char line[256];
        while (fgets(line, sizeof(line), f) != NULL) {
            size_t kib = 0;
            if (sscanf(line, "MemAvailable: %zu kB", &kib) == 1) {
                available = kib * 1024u;
                break;
            }
        }
        fclose(f);
    }
    if (free_bytes != NULL) *free_bytes = available;
    if (total_bytes != NULL) *total_bytes = available;
}

static enum ggml_backend_dev_type metaflux_dev_type(ggml_backend_dev_t dev) {
    (void) dev;
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void metaflux_dev_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name = metaflux_dev_name(dev);
    props->description = metaflux_dev_description(dev);
    props->type = metaflux_dev_type(dev);
    metaflux_dev_memory(dev, &props->memory_free, &props->memory_total);
    props->caps.async = metaflux_async_backend_enabled();
    props->caps.host_buffer = false;
    props->caps.buffer_from_host_ptr = false;
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    props->caps.events = true;
#else
    props->caps.events = false;
#endif
}

static ggml_backend_t metaflux_backend_create(ggml_backend_dev_t dev, const char * params);

/* DeepGEMM disable_fallback.py-inspired hard runtime gate:
 *   METAFLUX_DISABLE_FALLBACK=1     -> fail/abort on silent CPU or UniGraph fallback
 *   METAFLUX_DISABLE_FALLBACK=abort -> abort immediately on any blocked fallback
 *   METAFLUX_FALLBACK_ALLOW=a,b     -> comma/substring allowlist for tensor names */
static int metaflux_disable_fallback_mode(void) {
    const char * value = getenv("METAFLUX_DISABLE_FALLBACK");
    if (value == NULL || value[0] == '\0' || strcmp(value, "0") == 0) {
        return 0;
    }
    if (strcmp(value, "abort") == 0) {
        return 2;
    }
    return 1;
}

static bool metaflux_fallback_name_allowed(const struct ggml_tensor * op) {
    const char * allow = getenv("METAFLUX_FALLBACK_ALLOW");
    if (allow == NULL || allow[0] == '\0' || op == NULL) {
        return false;
    }
    const char * tname = (op->name[0] != '\0') ? op->name : NULL;
    const char * s0name = (op->src[0] != NULL && op->src[0]->name[0] != '\0') ? op->src[0]->name : NULL;
    const char * p = allow;
    while (*p != '\0') {
        while (*p == ',' || *p == ' ') ++p;
        const char * start = p;
        while (*p != '\0' && *p != ',') ++p;
        size_t len = (size_t) (p - start);
        while (len > 0 && start[len - 1] == ' ') --len;
        if (len > 0 && len < 128) {
            char pat[128];
            memcpy(pat, start, len);
            pat[len] = '\0';
            if ((tname != NULL && strstr(tname, pat) != NULL) ||
                (s0name != NULL && strstr(s0name, pat) != NULL)) {
                return true;
            }
        }
    }
    return false;
}

static bool metaflux_is_guarded_compute_op(enum ggml_op op) {
    return op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID || op == GGML_OP_FLASH_ATTN_EXT ||
           op == GGML_OP_RMS_NORM || op == GGML_OP_ROPE || op == GGML_OP_GLU;
}

static void metaflux_trace_unclaimed(const struct ggml_tensor * op) {
    static long budget = -2;
    if (budget == -2) {
        const char * value = getenv("MF_BACKEND_TRACE_OPS");
        budget = (value != NULL) ? atol(value) : 0;
    }
    if (budget <= 0 || op == NULL || op->op == GGML_OP_NONE) {
        return;
    }
    budget--;
    fprintf(stderr, "MetaFlux backend: unclaimed op=%d type=%d ne=%lld,%lld,%lld,%lld\n", (int) op->op,
            (int) op->type, (long long) op->ne[0], (long long) op->ne[1], (long long) op->ne[2],
            (long long) op->ne[3]);
    fflush(stderr);
}

static inline bool metaflux_is_meta_op(enum ggml_op op) {
    return op == GGML_OP_RESHAPE || op == GGML_OP_VIEW ||
           op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static bool metaflux_dev_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    (void) dev;
    if (op == NULL || !metaflux_bridge_up() || mf_kfd_bridge_is_wedged()) {
        return false;
    }
    static int only_checked = 0;
    static const char * only = NULL;
    if (!only_checked) {
        only = getenv("MF_METAFLUX_ONLY");
        if (only != NULL && only[0] == '\0') only = NULL;
        only_checked = 1;
    }
    if (only != NULL) {
        const char * family = (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) ? "matmul"
                            : (op->op == GGML_OP_RMS_NORM) ? "norm"
                            : (op->op == GGML_OP_ADD || op->op == GGML_OP_MUL) ? "ew"
                            : (op->op == GGML_OP_GLU) ? "glu"
                            : (op->op == GGML_OP_ROPE) ? "rope"
                            : (op->op == GGML_OP_FLASH_ATTN_EXT) ? "attn"
                            : (op->op == GGML_OP_ARGMAX) ? "argmax"
                            : (op->op == GGML_OP_ARGSORT) ? "argsort"
                            : NULL;
        if (family == NULL || strstr(only, family) == NULL) return false;
    }
    bool claimed = false;
    switch (op->op) {
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            claimed = true;
            break;
        case GGML_OP_RMS_NORM: {
            uint32_t rows = 0, hidden = 0;
            float eps = 0.0f;
            claimed = metaflux_norm_shape(op, &rows, &hidden, &eps);
            break;
        }
        case GGML_OP_ADD:
        case GGML_OP_MUL: {
            uint32_t elements = 0;
            claimed = metaflux_elementwise_shape(op, &elements);
            break;
        }
        case GGML_OP_MUL_MAT:
            claimed = mf_mul_mat_supported(op) || mf_ops_supported(op);
            break;
        default:
            claimed = mf_ops_supported(op);
            break;
    }
    if (!claimed) {
        metaflux_trace_unclaimed(op);
        const int dfb = metaflux_disable_fallback_mode();
        if (dfb > 0 && metaflux_is_guarded_compute_op(op->op) &&
            op->src[0] != NULL && op->src[0]->buffer != NULL &&
            ggml_backend_buffer_get_type(op->src[0]->buffer) == metaflux_buft(dev) &&
            !metaflux_fallback_name_allowed(op)) {
            fprintf(stderr,
                    "[METAFLUX_DISABLE_FALLBACK] silent CPU fallback blocked for GPU-resident "
                    "op=%d name='%s' src0='%s' type=%d ne=%lld,%lld,%lld,%lld\n",
                    (int) op->op, op->name, op->src[0]->name, (int) op->type,
                    (long long) op->ne[0], (long long) op->ne[1],
                    (long long) op->ne[2], (long long) op->ne[3]);
            fflush(stderr);
            abort();
        }
    }
    return claimed;
}

static bool metaflux_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == metaflux_buft(dev);
}

#ifdef METAFLUX_GGML_BACKEND_VULKAN
static ggml_backend_event_t metaflux_dev_event_new(ggml_backend_dev_t dev) {
    if (!metaflux_bridge_up()) {
        return NULL;
    }
    const uint64_t handle = mf_vk_event_create();
    if (handle == 0U) {
        return NULL;
    }
    struct ggml_backend_event * ev = calloc(1, sizeof(struct ggml_backend_event));
    if (ev == NULL) {
        mf_vk_event_destroy(handle);
        return NULL;
    }
    ev->device = dev;
    ev->context = (void *) (uintptr_t) handle;
    return ev;
}

static void metaflux_dev_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    (void) dev;
    if (event == NULL) {
        return;
    }
    const uint64_t handle = (uint64_t) (uintptr_t) event->context;
    if (handle != 0U) {
        mf_vk_event_destroy(handle);
    }
    free(event);
}

static void metaflux_dev_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    (void) dev;
    if (event == NULL || event->context == NULL) {
        return;
    }
    (void) mf_vk_event_synchronize((uint64_t) (uintptr_t) event->context);
}

static void metaflux_backend_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    (void) backend;
    if (event == NULL || event->context == NULL) {
        return;
    }
    (void) mf_vk_event_record((uint64_t) (uintptr_t) event->context);
}

static void metaflux_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    (void) backend;
    if (event == NULL || event->context == NULL) {
        return;
    }
    (void) mf_vk_event_wait_queue((uint64_t) (uintptr_t) event->context);
}
#endif

static const struct ggml_backend_device_i metaflux_device_iface = {
    .get_name             = metaflux_dev_name,
    .get_description      = metaflux_dev_description,
    .get_memory           = metaflux_dev_memory,
    .get_type             = metaflux_dev_type,
    .get_props            = metaflux_dev_props,
    .init_backend         = metaflux_backend_create,
    .get_buffer_type      = metaflux_buft,
    .get_host_buffer_type = NULL,
    .buffer_from_host_ptr = NULL,
    .supports_op          = metaflux_dev_supports_op,
    .supports_buft        = metaflux_dev_supports_buft,
    .offload_op           = NULL,
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    .event_new            = metaflux_dev_event_new,
    .event_free           = metaflux_dev_event_free,
    .event_synchronize    = metaflux_dev_event_synchronize,
#else
    .event_new            = NULL,
    .event_free           = NULL,
    .event_synchronize    = NULL,
#endif
};

/* ---------------------------------------------------------------- backend */

static const char * metaflux_backend_name(ggml_backend_t backend) {
    (void) backend;
    return METAFLUX_BACKEND_NAME;
}

static void metaflux_backend_free(ggml_backend_t backend);

#ifdef METAFLUX_GGML_BACKEND_VULKAN

enum {
    MF_VK_GRAPH_CACHE_SLOTS = 32U,
    MF_VK_GRAPH_MAX_ATTN    = 512U
};

typedef struct {
    uint64_t h1;
    uint64_t h2;
    uint64_t generation;
    uint64_t map_epoch;
    uint64_t graph_handle;
    uint64_t last_used;
    uint32_t n_exec;
    uint32_t n_attn;
    uint32_t seen_count;
    bool uncapturable;
} mf_vk_graph_cache_entry_t;

static mf_vk_graph_cache_entry_t g_vk_graph_cache[MF_VK_GRAPH_CACHE_SLOTS];
static uint64_t g_vk_graph_cache_gen = 0U;
static uint64_t g_vk_graph_cache_map_epoch = 0U;
static uint64_t g_vk_graph_cache_tick = 0U;
static uint64_t g_vk_graph_captures = 0U;
static uint64_t g_vk_graph_replays = 0U;
static uint64_t g_vk_graph_fallbacks = 0U;
static int g_vk_graph_stats_reg = 0;

static void mf_vk_graph_report_stats(void) {
    if (g_vk_graph_captures > 0U || g_vk_graph_replays > 0U || g_vk_graph_fallbacks > 0U) {
        fprintf(stderr,
                "MetaFlux Vulkan-Uni UniGraph: captures=%llu replays=%llu fallbacks=%llu "
                "step_ring_copies=%llu\n",
                (unsigned long long) g_vk_graph_captures,
                (unsigned long long) g_vk_graph_replays,
                (unsigned long long) g_vk_graph_fallbacks,
                (unsigned long long) mf_vk_step_params_ring_copies());
    }
}

static bool mf_vk_graph_capture_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char * env = getenv("METAFLUX_VULKAN_GRAPH_CAPTURE");
        const char * prof = getenv("MF_VK_PROFILE");
        const bool sync_prof = (prof != NULL && strcmp(prof, "1") == 0);
        const bool env_on = (env == NULL || strcmp(env, "0") != 0);
        cached = (env_on && !sync_prof && !metaflux_kvtier_paged_exec_enabled()) ? 1 : 0;
        if (cached != 0 && !g_vk_graph_stats_reg) {
            g_vk_graph_stats_reg = 1;
            atexit(mf_vk_graph_report_stats);
        }
    }
    return cached != 0;
}

static void mf_vk_graph_cache_clear(void) {
    for (uint32_t i = 0U; i < MF_VK_GRAPH_CACHE_SLOTS; ++i) {
        if (g_vk_graph_cache[i].graph_handle != 0U) {
            mf_vk_graph_destroy(g_vk_graph_cache[i].graph_handle);
        }
        memset(&g_vk_graph_cache[i], 0, sizeof(g_vk_graph_cache[i]));
    }
}

static inline void mf_hash_mix_u64(uint64_t * h1, uint64_t * h2, uint64_t v) {
    *h1 = (*h1 ^ v) * UINT64_C(1099511628211);
    uint64_t z = v + UINT64_C(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    *h2 = ((*h2 << 13) | (*h2 >> 51)) ^ (z ^ (z >> 31));
}

static bool mf_vk_graph_signature(struct ggml_cgraph * cgraph, int n_nodes, int last_exec,
                                  uint64_t mode_bits, uint64_t * out_h1, uint64_t * out_h2,
                                  uint32_t * out_n_exec, uint32_t * out_n_attn,
                                  uint32_t * n_kv_arr, uint32_t * mask_st_t_arr) {
    uint64_t h1 = UINT64_C(14695981039346656037);
    uint64_t h2 = UINT64_C(0x243f6a8885a308d3);
    mf_hash_mix_u64(&h1, &h2, mode_bits);
    mf_hash_mix_u64(&h1, &h2, (uint64_t) last_exec);

    uint32_t n_exec = 0U;
    uint32_t n_attn = 0U;
    for (int i = 0; i <= last_exec && i < n_nodes; ++i) {
        struct ggml_tensor * node = ggml_graph_node(cgraph, i);
        if (ggml_is_empty(node) || node->op == GGML_OP_NONE || metaflux_is_meta_op(node->op)) {
            continue;
        }
        ++n_exec;
        mf_hash_mix_u64(&h1, &h2, ((uint64_t) node->op << 32) | (uint64_t) node->type);
        mf_hash_mix_u64(&h1, &h2, (uint64_t) (uintptr_t) node->data);
        for (int d = 0; d < 4; ++d) {
            mf_hash_mix_u64(&h1, &h2, (uint64_t) node->ne[d]);
            mf_hash_mix_u64(&h1, &h2, (uint64_t) node->nb[d]);
        }
        for (int p = 0; p < (int) (sizeof(node->op_params) / sizeof(uint32_t)); ++p) {
            uint32_t pv = 0U;
            memcpy(&pv, &node->op_params[p], sizeof(pv));
            if (pv != 0U) {
                mf_hash_mix_u64(&h1, &h2, ((uint64_t) p << 32) | pv);
            }
        }
        const bool is_attn = (node->op == GGML_OP_FLASH_ATTN_EXT);
        if (is_attn) {
            const uint32_t st_cnt = (node->ne[3] > 1) ? (uint32_t) node->ne[3] : 1U;
            if (n_attn + st_cnt > MF_VK_GRAPH_MAX_ATTN) {
                return false;
            }
            const struct ggml_tensor * k = node->src[1];
            const struct ggml_tensor * mask = node->src[3];
            if (!k || k->ne[1] <= 0 || k->ne[1] > UINT32_MAX) {
                return false;
            }
            /* Include 64-token page bucket in signature so captured GPU-sparse graphs
             * always launch with an exact max_pages count across 64-token page boundaries. */
            if (k->ne[1] >= 256) {
                mf_hash_mix_u64(&h1, &h2, ((uint64_t) k->ne[1] + 63ULL) >> 6);
            }
            /* Mix unified-KV disjoint mask bits so dynamic mask-content switches never
             * replay a graph captured for a different disjoint-mask mode. */
            if (mask != NULL && mask->data != NULL && node->src[0] != NULL &&
                node->src[0]->ne[1] > 0 && node->src[0]->ne[1] <= 64) {
                const uint32_t m_nq = (uint32_t) node->src[0]->ne[1];
                const size_t m_s_stride = (mask->ne[3] == (int64_t) st_cnt) ? (size_t) mask->nb[3] : 0U;
                uint32_t disj_bits = 0U;
                for (uint32_t st = 0U; st < st_cnt && st < 32U; ++st) {
                    const uint8_t * base = (const uint8_t *) mask->data + (size_t) st * m_s_stride;
                    for (uint32_t r = 0U; r < m_nq; ++r) {
                        const uint16_t m0 = ((const uint16_t *) (base + (size_t) r * (size_t) mask->nb[1]))[0];
                        if ((m0 & 0x7FFFU) >= 0x7C00U) {
                            disj_bits |= (1U << st);
                            break;
                        }
                    }
                }
                mf_hash_mix_u64(&h1, &h2, (uint64_t) disj_bits | (UINT64_C(1) << 32));
            }
            for (uint32_t st = 0U; st < st_cnt; ++st) {
                n_kv_arr[n_attn] = (uint32_t) k->ne[1];
                mask_st_t_arr[n_attn] = (mask != NULL) ? (uint32_t) (mask->nb[1] / sizeof(uint16_t)) : 0U;
                ++n_attn;
            }
        }
        for (int s = 0; s < 5; ++s) {
            const struct ggml_tensor * src = node->src[s];
            if (src == NULL) {
                mf_hash_mix_u64(&h1, &h2, UINT64_C(0xdead0000) | (uint64_t) s);
                continue;
            }
            mf_hash_mix_u64(&h1, &h2, ((uint64_t) s << 32) | (uint64_t) src->type);
            mf_hash_mix_u64(&h1, &h2, (uint64_t) (uintptr_t) src->data);
            for (int d = 0; d < 4; ++d) {
                /* For FLASH_ATTN_EXT, K/V ne[1] (n_kv) and mask ne[0]/nb[1] (mask_st_t)
                 * are passed dynamically via the HostCached step_params BDA buffer! */
                if (is_attn && ((s == 1 || s == 2) && d == 1)) {
                    mf_hash_mix_u64(&h1, &h2, (uint64_t) src->nb[d]);
                    continue;
                }
                if (is_attn && s == 3 && d == 0) {
                    mf_hash_mix_u64(&h1, &h2, (uint64_t) src->nb[0]);
                    continue;
                }
                if (is_attn && s == 3 && d == 1) {
                    mf_hash_mix_u64(&h1, &h2, (uint64_t) src->ne[1]);
                    continue;
                }
                mf_hash_mix_u64(&h1, &h2, (uint64_t) src->ne[d]);
                mf_hash_mix_u64(&h1, &h2, (uint64_t) src->nb[d]);
            }
        }
    }
    *out_h1 = h1;
    *out_h2 = h2;
    *out_n_exec = n_exec;
    *out_n_attn = n_attn;
    return n_exec > 0U;
}

#endif /* METAFLUX_GGML_BACKEND_VULKAN */

static void metaflux_backend_free(ggml_backend_t backend) {
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    mf_vk_graph_cache_clear();
#endif
    (void) mf_queue_flush();
    free(backend);
}

static void metaflux_backend_synchronize(ggml_backend_t backend) {
    (void) backend;
    (void) mf_queue_flush();
}

static void metaflux_backend_set_tensor_async(ggml_backend_t backend, struct ggml_tensor * tensor,
                                              const void * data, size_t offset, size_t size) {
    (void) backend;
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    if (size > 0U && size <= 65536U &&
        mf_vk_direct_copy_h2d_async((char *) tensor->data + offset, data, size)) {
        return;
    }
#endif
    metaflux_buffer_copy_set(tensor, data, offset, size);
}

static void metaflux_backend_get_tensor_async(ggml_backend_t backend, const struct ggml_tensor * tensor,
                                              void * data, size_t offset, size_t size) {
    (void) backend;
    metaflux_buffer_copy_get(tensor, data, offset, size);
}

static const struct ggml_tensor * last_gpu_node;
const struct ggml_tensor * mf_repo_last_gpu_node(void) { return last_gpu_node; }

struct prepared_input {
    const struct ggml_tensor * tensor;
    uintptr_t address;
    size_t bytes;
    uint64_t version;
};

static uint64_t input_version(struct prepared_input * input, const struct ggml_tensor * tensor) {
    static _Thread_local uint64_t sequence;
    if (!tensor || !tensor->data) return 0;
    if (input->tensor != tensor) {
        input->tensor = tensor;
        input->address = (uintptr_t)tensor->data;
        input->bytes = ggml_nbytes(tensor);
        input->version = ++sequence;
    }
    return input->version;
}

static void retire_written_input(struct prepared_input * input, uintptr_t output, size_t bytes) {
    if (!input->tensor) return;
    const uintptr_t start = input->address;
    if (start <= output ? output - start < input->bytes : start - output < bytes) {
        input->tensor = NULL;
    }
}

static enum ggml_status metaflux_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    (void) backend;
    if (!metaflux_bridge_up()) {
        return GGML_STATUS_FAILED;
    }
    struct prepared_input positions = {0}, activation = {0};
    static int reuse_cached = -1;
    if (reuse_cached < 0) {
        const char * mode = getenv("MF_GRAPH_REUSE");
        reuse_cached = (!mode || strcmp(mode, "both") == 0) ? 3 :
                       (strcmp(mode, "rope") == 0 ? 1 : (strcmp(mode, "cast") == 0 ? 2 : 0));
    }
    const bool rope_enabled = (reuse_cached & 1) != 0;
    const bool cast_enabled = (reuse_cached & 2) != 0;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    int last_exec = -1;
    for (int i = n_nodes - 1; i >= 0; --i) {
        struct ggml_tensor * node = ggml_graph_node(cgraph, i);
        if (!ggml_is_empty(node) && !metaflux_is_meta_op(node->op) && node->op != GGML_OP_NONE) {
            last_exec = i;
            break;
        }
    }
    mf_queue_begin_graph();
    if (last_exec > 0) {
        mf_queue_set_graph_async(true);
    }

    static int fuse_norm_mul_cached = -1;
    static int fuse_res_norm_cached = -1;
    static int fuse_mm_bias_cached = -1;
    static int fuse_f16_cast_cached = -1;
    static int fuse_f16_m1_blocked_cached = -1;
    static int fuse_ffn_cached = -1;
    static int fuse_mm_res_norm_cached = -1;
    static int fuse_attn_f16_cached = -1;
    static int fuse_rope_kv_cached = -1;
    if (fuse_norm_mul_cached < 0) {
        const char * fuse_env = getenv("MF_METAFLUX_FUSE_NORM_MUL");
        const char * res_env = getenv("MF_METAFLUX_FUSE_RES_NORM");
        const char * bias_env = getenv("MF_METAFLUX_FUSE_MM_BIAS");
        const char * f16_env = getenv("MF_METAFLUX_FUSE_F16_CAST");
        const char * audit_env = getenv("MF_GEMV_AUDIT");
        const char * m1_cast_env = getenv("MF_METAFLUX_W4_M1_FUSED_CAST");
        const char * ffn_env = getenv("MF_METAFLUX_FUSE_FFN");
        const char * mrn_env = getenv("MF_METAFLUX_FUSE_MM_RES_NORM");
        const char * af16_env = getenv("MF_METAFLUX_FUSE_ATTN_F16");
        const char * rkv_env = getenv("MF_METAFLUX_FUSE_ROPE_KV");
        const bool audit_on = audit_env != NULL && atol(audit_env) > 0;
        const bool m1_cast_on = m1_cast_env != NULL && m1_cast_env[0] != '\0' && strcmp(m1_cast_env, "0") != 0;
        fuse_norm_mul_cached = (!fuse_env || strcmp(fuse_env, "0") != 0) ? 1 : 0;
        fuse_res_norm_cached = (!res_env || strcmp(res_env, "0") != 0) ? 1 : 0;
        fuse_mm_bias_cached = (!bias_env || strcmp(bias_env, "0") != 0) ? 1 : 0;
        fuse_f16_cast_cached = (!audit_on && (!f16_env || strcmp(f16_env, "0") != 0)) ? 1 : 0;
        fuse_f16_m1_blocked_cached = m1_cast_on ? 1 : 0;
        fuse_ffn_cached = (!audit_on && (!ffn_env || strcmp(ffn_env, "0") != 0)) ? 1 : 0;
        fuse_mm_res_norm_cached = (!audit_on && (!mrn_env || strcmp(mrn_env, "0") != 0)) ? 1 : 0;
        fuse_attn_f16_cached = (!audit_on && (!af16_env || strcmp(af16_env, "0") != 0)) ? 1 : 0;
        fuse_rope_kv_cached = (!rkv_env || strcmp(rkv_env, "0") != 0) ? 1 : 0;
    }
    const bool weights_w4 = mf_compute_weights_are_w4();
    const bool f16_cast_enabled = fuse_f16_cast_cached != 0 && cast_enabled && weights_w4;
    const bool f16_cast_allow_m1 = fuse_f16_m1_blocked_cached == 0;

#ifdef METAFLUX_GGML_BACKEND_VULKAN
    mf_vk_graph_cache_entry_t * capture_slot = NULL;
    uint32_t capture_slot_idx = 0U;
    bool capturing_this_graph = false;
    uint32_t attn_n_kv[MF_VK_GRAPH_MAX_ATTN];
    uint32_t attn_mask_st[MF_VK_GRAPH_MAX_ATTN];
    uint32_t sig_n_attn = 0U;

    if (mf_vk_graph_capture_enabled() &&
        last_exec > 0 && mf_gpu_compute_enabled() &&
        mf_vk_graph_capture_supported()) {
        const uint64_t cur_gen = mf_vk_direct_generation();
        const uint64_t cur_map_epoch = mf_vk_direct_map_epoch();
        if (cur_gen != g_vk_graph_cache_gen || cur_map_epoch != g_vk_graph_cache_map_epoch) {
            mf_vk_graph_cache_clear();
            g_vk_graph_cache_gen = cur_gen;
            g_vk_graph_cache_map_epoch = cur_map_epoch;
        }
        const uint64_t mode_bits =
            ((uint64_t) reuse_cached) |
            ((uint64_t) (weights_w4 ? 1 : 0) << 4) |
            ((uint64_t) (fuse_norm_mul_cached ? 1 : 0) << 5) |
            ((uint64_t) (fuse_res_norm_cached ? 1 : 0) << 6) |
            ((uint64_t) (fuse_mm_bias_cached ? 1 : 0) << 7) |
            ((uint64_t) (f16_cast_enabled ? 1 : 0) << 8) |
            ((uint64_t) (f16_cast_allow_m1 ? 1 : 0) << 9) |
            ((uint64_t) (fuse_ffn_cached ? 1 : 0) << 10) |
            ((uint64_t) (fuse_mm_res_norm_cached ? 1 : 0) << 11) |
            ((uint64_t) (fuse_attn_f16_cached ? 1 : 0) << 12) |
            ((uint64_t) (fuse_rope_kv_cached ? 1 : 0) << 13);
        uint64_t h1 = 0U, h2 = 0U;
        uint32_t sig_n_exec = 0U;
        if (mf_vk_graph_signature(cgraph, n_nodes, last_exec, mode_bits, &h1, &h2,
                                  &sig_n_exec, &sig_n_attn, attn_n_kv, attn_mask_st)) {
            int found = -1;
            int victim = 0;
            uint64_t oldest_tick = UINT64_MAX;
            for (uint32_t si = 0U; si < MF_VK_GRAPH_CACHE_SLOTS; ++si) {
                const mf_vk_graph_cache_entry_t * e = &g_vk_graph_cache[si];
                if (e->seen_count > 0U && e->h1 == h1 && e->h2 == h2 &&
                    e->n_exec == sig_n_exec && e->n_attn == sig_n_attn &&
                    e->generation == cur_gen && e->map_epoch == cur_map_epoch) {
                    found = (int) si;
                    break;
                }
                if (e->seen_count == 0U && oldest_tick != 0U) {
                    victim = (int) si;
                    oldest_tick = 0U;
                } else if (e->last_used < oldest_tick) {
                    victim = (int) si;
                    oldest_tick = e->last_used;
                }
            }
            ++g_vk_graph_cache_tick;
            if (found >= 0) {
                mf_vk_graph_cache_entry_t * e = &g_vk_graph_cache[found];
                e->last_used = g_vk_graph_cache_tick;
                if (e->graph_handle != 0U) {
                    if (mf_vk_step_params_update(attn_n_kv, attn_mask_st, sig_n_attn) &&
                        mf_vk_graph_replay(e->graph_handle, metaflux_async_backend_enabled())) {
                        ++g_vk_graph_replays;
                        last_gpu_node = ggml_graph_node(cgraph, last_exec);
                        mf_queue_set_graph_async(false);
                        if (metaflux_async_backend_enabled()) {
                            return GGML_STATUS_SUCCESS;
                        }
                        return mf_queue_flush() ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
                    }
                    mf_vk_graph_destroy(e->graph_handle);
                    e->graph_handle = 0U;
                    e->uncapturable = true;
                    ++g_vk_graph_fallbacks;
                    if (metaflux_disable_fallback_mode() > 0) {
                        fprintf(stderr,
                                "[METAFLUX_DISABLE_FALLBACK] UniGraph replay fallback blocked "
                                "(slot=%d n_exec=%u n_attn=%u)\n",
                                found, sig_n_exec, sig_n_attn);
                        fflush(stderr);
                        if (metaflux_disable_fallback_mode() >= 2) {
                            abort();
                        }
                        mf_queue_set_graph_async(false);
                        return GGML_STATUS_FAILED;
                    }
                } else if (!e->uncapturable && e->seen_count >= 1U) {
                    if (mf_vk_step_params_update(attn_n_kv, attn_mask_st, sig_n_attn) &&
                        mf_vk_graph_begin_capture((uint32_t) found)) {
                        capture_slot = e;
                        capture_slot_idx = (uint32_t) found;
                        capturing_this_graph = true;
                    }
                }
                ++e->seen_count;
            } else {
                mf_vk_graph_cache_entry_t * e = &g_vk_graph_cache[victim];
                if (e->graph_handle != 0U) {
                    mf_vk_graph_destroy(e->graph_handle);
                }
                memset(e, 0, sizeof(*e));
                e->h1 = h1;
                e->h2 = h2;
                e->generation = cur_gen;
                e->map_epoch = cur_map_epoch;
                e->n_exec = sig_n_exec;
                e->n_attn = sig_n_attn;
                e->seen_count = 1U;
                e->last_used = g_vk_graph_cache_tick;
            }
        }
    }
    (void) capture_slot_idx;
#endif /* METAFLUX_GGML_BACKEND_VULKAN */

    mf_use_table_t uses = {0};
    mf_use_table_build(&uses, cgraph, n_nodes);

#ifdef METAFLUX_GGML_BACKEND_VULKAN
    /* Retry label: if capture aborts mid-graph (e.g. unexpected scratch resize),
     * cancel capture cleanly (zero GPU work issued) and run normal dispatch once. */
vk_dispatch_retry:
    if (!capturing_this_graph && last_exec > 0) {
        mf_vk_set_forbid_sync(true);
    }
#endif

    bool prev_was_topk = false;
    const void * prev_rope_dst = NULL;
    size_t prev_rope_bytes = 0;
    const void * prev_set_rows_dst = NULL;
    size_t prev_set_rows_dst_bytes = 0;
    const void * prev_set_rows_src = NULL;
    size_t prev_set_rows_src_bytes = 0;
    const struct ggml_tensor * deferred_kv_skip = NULL;
    int deferred_qkv_mm[2] = {-1, -1};
    int deferred_qkv_end[2] = {-1, -1};
    struct ggml_tensor * deferred_qkv_dst[2] = {NULL, NULL};
    uint32_t deferred_qkv_count = 0U;
    const struct ggml_tensor * deferred_qkv_redirect_rope = NULL;
    uint64_t deferred_qkv_redirect_va = 0ULL;
    bool deferred_qkv_redirect_f16 = false;
    const struct ggml_tensor * deferred_q_src_f16_rope = NULL;
    const struct ggml_tensor * deferred_v_src_f16_mm = NULL;
    const struct ggml_tensor * deferred_q_f16_attn = NULL;
    uint64_t deferred_q_f16_va = 0ULL;
    const void * conc_dst[2] = {NULL, NULL};
    size_t conc_dst_bytes[2] = {0, 0};
    const void * conc_src[2] = {NULL, NULL};
    size_t conc_src_bytes[2] = {0, 0};
    uint32_t conc_count = 0U;
    for (int i = 0; i < n_nodes; ++i) {
        struct ggml_tensor * node = ggml_graph_node(cgraph, i);
        if (ggml_is_empty(node)) continue;
        const enum ggml_op op = node->op;
        if (metaflux_is_meta_op(op)) {
            last_gpu_node = node;
            continue;
        }
        if (i == last_exec) {
            mf_queue_set_graph_final(true);
        }

        if (op != GGML_OP_ROPE && op != GGML_OP_MUL_MAT && op != GGML_OP_SET_ROWS) {
            conc_count = 0U;
        }
        if (op != GGML_OP_ROPE) {
            prev_rope_dst = NULL;
            prev_rope_bytes = 0;
        }
        if (op != GGML_OP_SET_ROWS) {
            prev_set_rows_dst = NULL;
            prev_set_rows_dst_bytes = 0;
            prev_set_rows_src = NULL;
            prev_set_rows_src_bytes = 0;
        }

        if (op == GGML_OP_FILL || op == GGML_OP_TOP_K) {
            mf_top_k_fused_item tk_batch[64];
            int tk_end = -1;
            if (metaflux_can_fuse_sampling_top_k(cgraph, i, n_nodes, &uses,
                                                 &tk_batch[0].top_k_node, &tk_batch[0].vals_node,
                                                 &tk_batch[0].logits_src, &tk_batch[0].bias_vals,
                                                 &tk_batch[0].bias_idxs, &tk_end)) {
                uint32_t tk_count = 1U;
                int batch_end = tk_end;
                const int64_t cols0 = tk_batch[0].logits_src->ne[0];
                const int64_t k0 = tk_batch[0].top_k_node->ne[0];
                while (tk_count < 64U) {
                    int nxt = batch_end + 1;
                    while (nxt < n_nodes) {
                        struct ggml_tensor * cand = ggml_graph_node(cgraph, nxt);
                        if (ggml_is_empty(cand) || metaflux_is_meta_op(cand->op)) ++nxt;
                        else break;
                    }
                    if (nxt >= n_nodes) break;
                    struct ggml_tensor * cn = ggml_graph_node(cgraph, nxt);
                    if (cn->op != GGML_OP_FILL && cn->op != GGML_OP_TOP_K) break;
                    mf_top_k_fused_item item = {0};
                    int next_end = -1;
                    if (!metaflux_can_fuse_sampling_top_k(cgraph, nxt, n_nodes, &uses,
                                                          &item.top_k_node, &item.vals_node,
                                                          &item.logits_src, &item.bias_vals,
                                                          &item.bias_idxs, &next_end)) {
                        break;
                    }
                    if (item.logits_src->ne[0] != cols0 || item.top_k_node->ne[0] != k0) break;
                    const size_t new_i_b = ggml_nbytes(item.top_k_node);
                    const size_t new_v_b = item.vals_node ? ggml_nbytes(item.vals_node) : 0;
                    const size_t new_l_b = ggml_nbytes(item.logits_src);
                    const size_t new_bv_b = item.bias_vals ? ggml_nbytes(item.bias_vals) : 0;
                    const size_t new_bi_b = item.bias_idxs ? ggml_nbytes(item.bias_idxs) : 0;
                    bool disjoint = true;
                    for (uint32_t pi = 0U; pi < tk_count; ++pi) {
                        const size_t pi_b = ggml_nbytes(tk_batch[pi].top_k_node);
                        const void * pi_p = tk_batch[pi].top_k_node->data;
                        const size_t pv_b = tk_batch[pi].vals_node ? ggml_nbytes(tk_batch[pi].vals_node) : 0;
                        const void * pv_p = tk_batch[pi].vals_node ? tk_batch[pi].vals_node->data : NULL;
                        if (!metaflux_ranges_disjoint(item.top_k_node->data, new_i_b, pi_p, pi_b) ||
                            (pv_p && !metaflux_ranges_disjoint(item.top_k_node->data, new_i_b, pv_p, pv_b)) ||
                            !metaflux_ranges_disjoint(item.top_k_node->data, new_i_b, tk_batch[pi].logits_src->data, ggml_nbytes(tk_batch[pi].logits_src)) ||
                            !metaflux_ranges_disjoint(item.logits_src->data, new_l_b, pi_p, pi_b) ||
                            (pv_p && !metaflux_ranges_disjoint(item.logits_src->data, new_l_b, pv_p, pv_b))) {
                            disjoint = false;
                            break;
                        }
                        if (item.vals_node &&
                            (!metaflux_ranges_disjoint(item.vals_node->data, new_v_b, pi_p, pi_b) ||
                             (pv_p && !metaflux_ranges_disjoint(item.vals_node->data, new_v_b, pv_p, pv_b)) ||
                             !metaflux_ranges_disjoint(item.vals_node->data, new_v_b, tk_batch[pi].logits_src->data, ggml_nbytes(tk_batch[pi].logits_src)))) {
                            disjoint = false;
                            break;
                        }
                        if (item.bias_vals &&
                            (!metaflux_ranges_disjoint(item.bias_vals->data, new_bv_b, pi_p, pi_b) ||
                             (pv_p && !metaflux_ranges_disjoint(item.bias_vals->data, new_bv_b, pv_p, pv_b)))) {
                            disjoint = false;
                            break;
                        }
                        if (item.bias_idxs &&
                            (!metaflux_ranges_disjoint(item.bias_idxs->data, new_bi_b, pi_p, pi_b) ||
                             (pv_p && !metaflux_ranges_disjoint(item.bias_idxs->data, new_bi_b, pv_p, pv_b)))) {
                            disjoint = false;
                            break;
                        }
                        if (tk_batch[pi].bias_vals &&
                            (!metaflux_ranges_disjoint(item.top_k_node->data, new_i_b, tk_batch[pi].bias_vals->data, ggml_nbytes(tk_batch[pi].bias_vals)) ||
                             (item.vals_node && !metaflux_ranges_disjoint(item.vals_node->data, new_v_b, tk_batch[pi].bias_vals->data, ggml_nbytes(tk_batch[pi].bias_vals))))) {
                            disjoint = false;
                            break;
                        }
                        if (tk_batch[pi].bias_idxs &&
                            (!metaflux_ranges_disjoint(item.top_k_node->data, new_i_b, tk_batch[pi].bias_idxs->data, ggml_nbytes(tk_batch[pi].bias_idxs)) ||
                             (item.vals_node && !metaflux_ranges_disjoint(item.vals_node->data, new_v_b, tk_batch[pi].bias_idxs->data, ggml_nbytes(tk_batch[pi].bias_idxs))))) {
                            disjoint = false;
                            break;
                        }
                    }
                    if (!disjoint) break;
                    tk_batch[tk_count++] = item;
                    batch_end = next_end;
                }
                if (tk_count > 1U) {
                    if (batch_end >= last_exec) mf_queue_set_graph_final(true);
                    if (mf_ops_dispatch_top_k_batch(tk_batch, tk_count)) {
                        if (positions.tensor || activation.tensor) {
                            for (uint32_t bi = 0U; bi < tk_count; ++bi) {
                                retire_written_input(&positions, (uintptr_t) tk_batch[bi].top_k_node->data, ggml_nbytes(tk_batch[bi].top_k_node));
                                retire_written_input(&activation, (uintptr_t) tk_batch[bi].top_k_node->data, ggml_nbytes(tk_batch[bi].top_k_node));
                                if (tk_batch[bi].vals_node) {
                                    retire_written_input(&positions, (uintptr_t) tk_batch[bi].vals_node->data, ggml_nbytes(tk_batch[bi].vals_node));
                                    retire_written_input(&activation, (uintptr_t) tk_batch[bi].vals_node->data, ggml_nbytes(tk_batch[bi].vals_node));
                                }
                            }
                        }
                        last_gpu_node = tk_batch[tk_count - 1U].vals_node ? tk_batch[tk_count - 1U].vals_node : tk_batch[tk_count - 1U].top_k_node;
                        prev_was_topk = true;
                        i = batch_end;
                        continue;
                    }
                }
                if (tk_end >= last_exec) mf_queue_set_graph_final(true);
                const bool tk_nb = prev_was_topk && (tk_end < last_exec);
                if (mf_ops_dispatch_top_k_fused(tk_batch[0].top_k_node, tk_batch[0].vals_node,
                                                tk_batch[0].logits_src, tk_batch[0].bias_vals,
                                                tk_batch[0].bias_idxs, tk_nb)) {
                    if (positions.tensor || activation.tensor) {
                        retire_written_input(&positions, (uintptr_t) tk_batch[0].top_k_node->data, ggml_nbytes(tk_batch[0].top_k_node));
                        retire_written_input(&activation, (uintptr_t) tk_batch[0].top_k_node->data, ggml_nbytes(tk_batch[0].top_k_node));
                        if (tk_batch[0].vals_node) {
                            retire_written_input(&positions, (uintptr_t) tk_batch[0].vals_node->data, ggml_nbytes(tk_batch[0].vals_node));
                            retire_written_input(&activation, (uintptr_t) tk_batch[0].vals_node->data, ggml_nbytes(tk_batch[0].vals_node));
                        }
                    }
                    last_gpu_node = tk_batch[0].vals_node ? tk_batch[0].vals_node : tk_batch[0].top_k_node;
                    prev_was_topk = true;
                    i = tk_end;
                    continue;
                }
            }
        }
        prev_was_topk = false;

        bool dispatched = false;
        switch (op) {
            case GGML_OP_ADD: {
                struct ggml_tensor * fused_gamma = NULL;
                if (fuse_res_norm_cached != 0 &&
                    metaflux_can_fuse_add_norm_mul_ex(cgraph, i, n_nodes, &uses, true, &fused_gamma)) {
                    struct ggml_tensor * norm_node = ggml_graph_node(cgraph, i + 1);
                    struct ggml_tensor * mul_node = ggml_graph_node(cgraph, i + 2);
                    if (f16_cast_enabled && i + 2 < last_exec &&
                        metaflux_sole_w4_matmul_consumers(cgraph, i + 3, n_nodes, last_exec, mul_node, &uses, f16_cast_allow_m1)) {
                        uint64_t f16_va = 0, src_va = 0;
                        const uint32_t m_rows = (uint32_t)mul_node->ne[1];
                        const uint32_t k_cols = (uint32_t)mul_node->ne[0];
                        if (mf_tensor_address(mul_node, &src_va) &&
                            mf_compute_reserve_activation_f16(m_rows, k_cols, &f16_va) &&
                            metaflux_dispatch_add_norm_mul_f16(node, norm_node, mul_node, fused_gamma, f16_va)) {
                            retire_written_input(&positions, (uintptr_t) node->data, ggml_nbytes(node));
                            retire_written_input(&positions, (uintptr_t) mul_node->data, ggml_nbytes(mul_node));
                            activation.tensor = NULL;
                            const uint64_t v = input_version(&activation, mul_node);
                            mf_compute_commit_activation_f16(src_va, v, m_rows, k_cols);
                            last_gpu_node = mul_node;
                            i += 2;
                            continue;
                        }
                    }
                    const size_t bytes = ggml_nbytes(mul_node);
                    const size_t gbytes = ggml_nbytes(fused_gamma);
                    if (metaflux_ranges_disjoint(mul_node->data, bytes, node->data, bytes) &&
                        metaflux_ranges_disjoint(mul_node->data, bytes, node->src[0]->data, bytes) &&
                        metaflux_ranges_disjoint(mul_node->data, bytes, node->src[1]->data, bytes) &&
                        metaflux_ranges_disjoint(mul_node->data, bytes, fused_gamma->data, gbytes)) {
                        if (i + 2 == last_exec) mf_queue_set_graph_final(true);
                        if (metaflux_dispatch_add_norm_mul(node, norm_node, mul_node, fused_gamma)) {
                            if (positions.tensor || activation.tensor) {
                                const size_t add_bytes = ggml_nbytes(node);
                                retire_written_input(&positions, (uintptr_t) node->data, add_bytes);
                                retire_written_input(&activation, (uintptr_t) node->data, add_bytes);
                                retire_written_input(&positions, (uintptr_t) mul_node->data, bytes);
                                retire_written_input(&activation, (uintptr_t) mul_node->data, bytes);
                            }
                            last_gpu_node = mul_node;
                            i += 2;
                            continue;
                        }
                    }
                }
                dispatched = metaflux_dispatch_elementwise(node);
                break;
            }
            case GGML_OP_MUL:
                dispatched = metaflux_dispatch_elementwise(node);
                break;
            case GGML_OP_RMS_NORM: {
                struct ggml_tensor * fused_gamma = NULL;
                if (fuse_norm_mul_cached != 0 &&
                    metaflux_can_fuse_norm_mul(cgraph, i, n_nodes, &uses, &fused_gamma)) {
                    struct ggml_tensor * mul_node = ggml_graph_node(cgraph, i + 1);
                    if (i + 1 == last_exec) mf_queue_set_graph_final(true);
                    bool norm_dispatched = false;
                    if (f16_cast_enabled && i + 1 < last_exec &&
                        metaflux_sole_w4_matmul_consumers(cgraph, i + 2, n_nodes, last_exec, mul_node, &uses, f16_cast_allow_m1)) {
                        uint64_t f16_va = 0, src_va = 0;
                        const uint32_t m_rows = (uint32_t)mul_node->ne[1];
                        const uint32_t k_cols = (uint32_t)mul_node->ne[0];
                        if (mf_tensor_address(mul_node, &src_va) &&
                            mf_compute_reserve_activation_f16(m_rows, k_cols, &f16_va) &&
                            metaflux_dispatch_norm_fused_mul_f16(node, mul_node, fused_gamma, f16_va)) {
                            retire_written_input(&positions, (uintptr_t) mul_node->data, ggml_nbytes(mul_node));
                            activation.tensor = NULL;
                            const uint64_t v = input_version(&activation, mul_node);
                            mf_compute_commit_activation_f16(src_va, v, m_rows, k_cols);
                            norm_dispatched = true;
                        }
                    }
                    if (!norm_dispatched && metaflux_dispatch_norm_fused_mul(node, mul_node, fused_gamma)) {
                        if (positions.tensor || activation.tensor) {
                            const size_t bytes = ggml_nbytes(mul_node);
                            retire_written_input(&positions, (uintptr_t) mul_node->data, bytes);
                            retire_written_input(&activation, (uintptr_t) mul_node->data, bytes);
                        }
                        norm_dispatched = true;
                    }
                    if (norm_dispatched) {
                        last_gpu_node = mul_node;
                        ++i;
                        continue;
                    }
                }
                dispatched = metaflux_dispatch_norm(node);
                break;
            }
            case GGML_OP_GLU: {
                if (f16_cast_enabled && i < last_exec &&
                    metaflux_sole_w4_matmul_consumers(cgraph, i + 1, n_nodes, last_exec, node, &uses, f16_cast_allow_m1)) {
                    uint64_t f16_va = 0, src_va = 0;
                    const uint32_t m_rows = (uint32_t)node->ne[1];
                    const uint32_t k_cols = (uint32_t)node->ne[0];
                    if (mf_tensor_address(node, &src_va) &&
                        mf_compute_reserve_activation_f16(m_rows, k_cols, &f16_va) &&
                        mf_ops_dispatch_glu_f16(node, f16_va)) {
                        retire_written_input(&positions, (uintptr_t) node->data, ggml_nbytes(node));
                        activation.tensor = NULL;
                        const uint64_t v = input_version(&activation, node);
                        mf_compute_commit_activation_f16(src_va, v, m_rows, k_cols);
                        last_gpu_node = node;
                        continue;
                    }
                }
                dispatched = mf_ops_dispatch_versioned(node, 0);
                break;
            }
            case GGML_OP_FLASH_ATTN_EXT: {
                metaflux_kvtier_observe_attention(node);
                const uint64_t q_f16_ov =
                    (deferred_q_f16_attn == node) ? deferred_q_f16_va : 0ULL;
                if (deferred_q_f16_attn == node) {
                    deferred_q_f16_attn = NULL;
                    deferred_q_f16_va = 0ULL;
                }
#ifdef METAFLUX_GGML_BACKEND_VULKAN
                if (f16_cast_enabled && fuse_attn_f16_cached != 0) {
                    const struct ggml_tensor * attn_had = NULL;
                    struct ggml_tensor * had_view = NULL;
                    int had_end_idx = -1;
                    if (metaflux_can_fuse_attn_had_f16(cgraph, i, n_nodes, last_exec, &uses,
                                                       f16_cast_allow_m1, &attn_had, &had_view,
                                                       &had_end_idx)) {
                        uint64_t f16_va = 0, src_va = 0;
                        const uint32_t m_rows = (uint32_t)had_view->ne[1];
                        const uint32_t k_cols = (uint32_t)had_view->ne[0];
                        if (mf_tensor_address(had_view, &src_va) &&
                            mf_compute_reserve_activation_f16(m_rows, k_cols, &f16_va) &&
                            ((q_f16_ov == 0ULL &&
                              metaflux_kvtier_try_sparse_attention_had(node, attn_had, f16_va)) ||
                             mf_ops_dispatch_attn_had_f16(node, attn_had, f16_va, q_f16_ov))) {
                            retire_written_input(&positions, (uintptr_t)node->data, ggml_nbytes(node));
                            activation.tensor = NULL;
                            const uint64_t v = input_version(&activation, had_view);
                            mf_compute_commit_activation_f16(src_va, v, m_rows, k_cols);
                            last_gpu_node = had_view;
                            i = had_end_idx;
                            continue;
                        }
                    }
                }
                if (fuse_attn_f16_cached != 0) {
                    const struct ggml_tensor * attn_had = NULL;
                    struct ggml_tensor * had_mm = NULL;
                    int had_end_idx = -1;
                    if (metaflux_can_fuse_attn_had_f32(cgraph, i, n_nodes, last_exec, &uses,
                                                       &attn_had, &had_mm, &had_end_idx)) {
                        uint64_t mm_va = 0ULL;
                        if (mf_tensor_address(had_mm, &mm_va) && (mm_va & 15ULL) == 0ULL) {
                            const bool set_final = (had_end_idx == last_exec);
                            if (set_final) mf_queue_set_graph_final(true);
                            if ((q_f16_ov == 0ULL &&
                                 metaflux_kvtier_try_sparse_attention_had_ex(node, attn_had, mm_va, false)) ||
                                mf_ops_dispatch_attn_had_f32(node, attn_had, had_mm, q_f16_ov)) {
                                const size_t mm_bytes = ggml_nbytes(had_mm);
                                retire_written_input(&positions, (uintptr_t)had_mm->data, mm_bytes);
                                retire_written_input(&activation, (uintptr_t)had_mm->data, mm_bytes);
                                if (node->data != had_mm->data) {
                                    const size_t n_bytes = ggml_nbytes(node);
                                    retire_written_input(&positions, (uintptr_t)node->data, n_bytes);
                                    retire_written_input(&activation, (uintptr_t)node->data, n_bytes);
                                }
                                last_gpu_node = had_mm;
                                i = had_end_idx;
                                continue;
                            }
                            if (set_final) mf_queue_set_graph_final(false);
                        }
                    }
                }
#endif
                struct ggml_tensor * attn_view = NULL;
                if (f16_cast_enabled && fuse_attn_f16_cached != 0 &&
                    metaflux_can_fuse_attn_f16(cgraph, i, n_nodes, last_exec, &uses, f16_cast_allow_m1, &attn_view)) {
                    uint64_t f16_va = 0, src_va = 0;
                    const uint32_t m_rows = (uint32_t)attn_view->ne[1];
                    const uint32_t k_cols = (uint32_t)attn_view->ne[0];
                    if (mf_tensor_address(attn_view, &src_va) &&
                        mf_compute_reserve_activation_f16(m_rows, k_cols, &f16_va) &&
                        ((q_f16_ov == 0ULL && metaflux_kvtier_try_sparse_attention(node, f16_va)) ||
                         mf_ops_dispatch_attn_f16(node, f16_va, q_f16_ov))) {
                        retire_written_input(&positions, (uintptr_t)node->data, ggml_nbytes(node));
                        activation.tensor = NULL;
                        const uint64_t v = input_version(&activation, attn_view);
                        mf_compute_commit_activation_f16(src_va, v, m_rows, k_cols);
                        last_gpu_node = attn_view;
                        ++i;
                        continue;
                    }
                }
                dispatched = metaflux_kvtier_try_sparse_attention(node, 0ULL) ||
                             mf_ops_dispatch_versioned(node, 0);
                break;
            }
            case GGML_OP_ROPE: {
#ifdef METAFLUX_GGML_BACKEND_VULKAN
                struct ggml_tensor * rg_mm = NULL;
                struct ggml_tensor * rg_kv = NULL;
                int rg_end_idx = -1;
                if (metaflux_can_fuse_rope_small_f32_matmul(cgraph, i, n_nodes, last_exec, &uses,
                                                            &rg_mm, &rg_kv, &rg_end_idx)) {
                    if (rg_end_idx == last_exec) mf_queue_set_graph_final(true);
                    const uint64_t rv = rope_enabled ? input_version(&positions, node->src[1]) : 0;
                    const uint64_t src_ov =
                        (deferred_qkv_redirect_rope == node) ? deferred_qkv_redirect_va : 0ULL;
                    const bool rg_src_f16 =
                        ((deferred_qkv_redirect_rope == node) && deferred_qkv_redirect_f16) ||
                        (deferred_q_src_f16_rope == node);
                    uint64_t dst_f16_ov = 0ULL;
                    struct ggml_tensor * q_f16_attn = NULL;
                    void * q_f16_host_ptr = NULL;
                    size_t q_f16_host_bytes = 0U;
                    if (rg_kv == NULL && rg_mm != NULL && deferred_q_f16_attn == NULL &&
                        f16_cast_enabled && fuse_attn_f16_cached != 0) {
                        q_f16_attn = metaflux_find_sole_prefill_attn_for_q(
                            cgraph, rg_end_idx, n_nodes, last_exec, &uses, f16_cast_allow_m1, rg_mm);
                        if (q_f16_attn != NULL) {
                            static void * g_q_f16_host = NULL;
                            static uint64_t g_q_f16_va = 0ULL;
                            static size_t g_q_f16_cap = 0U;
                            static uint64_t g_q_f16_gen = 0ULL;
                            const uint64_t cur_gen = mf_kfd_bridge_generation();
                            const size_t need = (size_t)rg_mm->ne[1] * 128U * sizeof(uint16_t);
                            const size_t want = need > (16ULL << 20) ? need : (16ULL << 20);
                            if (g_q_f16_gen != cur_gen) {
                                g_q_f16_host = NULL;
                                g_q_f16_va = 0ULL;
                                g_q_f16_cap = 0U;
                                g_q_f16_gen = cur_gen;
                            }
                            if (g_q_f16_cap < need) {
                                if (g_q_f16_host != NULL) {
                                    (void)mf_vk_direct_free(g_q_f16_host, g_q_f16_cap);
                                    g_q_f16_host = NULL;
                                    g_q_f16_va = 0ULL;
                                    g_q_f16_cap = 0U;
                                }
                                if (mf_vk_direct_alloc_host_cached(want, &g_q_f16_host, &g_q_f16_va) == 0 &&
                                    (g_q_f16_va & 15ULL) == 0ULL) {
                                    g_q_f16_cap = want;
                                } else {
                                    q_f16_attn = NULL;
                                }
                            }
                            if (q_f16_attn != NULL) {
                                dst_f16_ov = g_q_f16_va;
                                q_f16_host_ptr = g_q_f16_host;
                                q_f16_host_bytes = need;
                            }
                        }
                    }
                    struct ggml_tensor * rg_written = rg_kv ? rg_kv : rg_mm;
                    const void * rg_dst_ptr = (dst_f16_ov != 0ULL) ? q_f16_host_ptr : rg_written->data;
                    const size_t rg_dst_bytes = (dst_f16_ov != 0ULL) ? q_f16_host_bytes : ggml_nbytes(rg_written);
                    const void * rg_src_ptr = (src_ov != 0ULL) ? NULL : node->src[0]->data;
                    const size_t rg_src_bytes = (src_ov != 0ULL) ? 0 : ggml_nbytes(node->src[0]);
                    bool rg_nb = (conc_count > 0U && rg_end_idx < last_exec && rg_dst_ptr != NULL);
                    for (uint32_t ci = 0U; ci < conc_count && rg_nb; ++ci) {
                        if (!metaflux_ranges_disjoint(rg_dst_ptr, rg_dst_bytes, conc_dst[ci], conc_dst_bytes[ci]) ||
                            (conc_src[ci] && !metaflux_ranges_disjoint(rg_dst_ptr, rg_dst_bytes, conc_src[ci], conc_src_bytes[ci])) ||
                            (rg_src_ptr && !metaflux_ranges_disjoint(rg_src_ptr, rg_src_bytes, conc_dst[ci], conc_dst_bytes[ci]))) {
                            rg_nb = false;
                        }
                    }
                    if (mf_ops_dispatch_rope_small_f32_matmul(node, rg_mm, rg_kv, src_ov, rg_src_f16,
                                                              dst_f16_ov, rv, rg_nb)) {
                        if (deferred_qkv_redirect_rope == node) {
                            deferred_qkv_redirect_rope = NULL;
                            deferred_qkv_redirect_va = 0ULL;
                            deferred_qkv_redirect_f16 = false;
                        }
                        if (deferred_q_src_f16_rope == node) {
                            deferred_q_src_f16_rope = NULL;
                        }
                        if (dst_f16_ov != 0ULL && q_f16_attn != NULL) {
                            deferred_q_f16_attn = q_f16_attn;
                            deferred_q_f16_va = dst_f16_ov;
                        }
                        if (!rg_nb) conc_count = 0U;
                        if (conc_count < 2U && rg_dst_ptr != NULL) {
                            conc_dst[conc_count] = rg_dst_ptr;
                            conc_dst_bytes[conc_count] = rg_dst_bytes;
                            conc_src[conc_count] = rg_src_ptr;
                            conc_src_bytes[conc_count] = rg_src_bytes;
                            ++conc_count;
                        }
                        prev_rope_dst = NULL;
                        prev_rope_bytes = 0;
                        struct ggml_tensor * written = rg_written;
                        if (positions.tensor || activation.tensor) {
                            const size_t wb = ggml_nbytes(written);
                            retire_written_input(&positions, (uintptr_t)written->data, wb);
                            retire_written_input(&activation, (uintptr_t)written->data, wb);
                        }
                        last_gpu_node = written;
                        i = rg_end_idx;
                        continue;
                    }
                }
#endif
                struct ggml_tensor * rope_view = NULL;
                struct ggml_tensor * rope_kv = NULL;
                int rope_kv_idx = -1;
                if (fuse_rope_kv_cached != 0 &&
                    metaflux_can_fuse_rope_kv(cgraph, i, n_nodes, &uses, &rope_view, &rope_kv, &rope_kv_idx)) {
                    if (rope_kv_idx == last_exec) mf_queue_set_graph_final(true);
                    const uint64_t rv = rope_enabled ? input_version(&positions, node->src[1]) : 0;
                    const uint64_t rkv_src_ov =
                        (deferred_qkv_redirect_rope == node && !deferred_qkv_redirect_f16)
                            ? deferred_qkv_redirect_va
                            : 0ULL;
                    const bool rope_kv_nb = prev_rope_dst != NULL && rope_kv_idx < last_exec &&
                        node->src[0] && node->src[0]->data && rope_kv->data &&
                        (rkv_src_ov != 0ULL ||
                         metaflux_ranges_disjoint(prev_rope_dst, prev_rope_bytes,
                                                  node->src[0]->data, ggml_nbytes(node->src[0]))) &&
                        metaflux_ranges_disjoint(prev_rope_dst, prev_rope_bytes,
                                                 rope_kv->data, ggml_nbytes(rope_kv));
                    if (mf_ops_dispatch_rope_kv_override(node, rope_kv, rv, rope_kv_nb, rkv_src_ov)) {
                        if (deferred_qkv_redirect_rope == node) {
                            deferred_qkv_redirect_rope = NULL;
                            deferred_qkv_redirect_va = 0ULL;
                            deferred_qkv_redirect_f16 = false;
                        }
                        conc_count = 0U;
                        prev_rope_dst = NULL;
                        prev_rope_bytes = 0;
                        if (positions.tensor || activation.tensor) {
                            const size_t kv_bytes = ggml_nbytes(rope_kv);
                            retire_written_input(&positions, (uintptr_t)rope_kv->data, kv_bytes);
                            retire_written_input(&activation, (uintptr_t)rope_kv->data, kv_bytes);
                        }
                        last_gpu_node = rope_kv;
                        int v_idx = rope_kv_idx + 1;
                        while (v_idx < last_exec && v_idx <= rope_kv_idx + 2) {
                            struct ggml_tensor * cand = ggml_graph_node(cgraph, v_idx);
                            if (cand && !ggml_is_empty(cand) && metaflux_is_meta_op(cand->op)) ++v_idx;
                            else break;
                        }
                        if (v_idx < last_exec) {
                            struct ggml_tensor * v_kv = ggml_graph_node(cgraph, v_idx);
                            if (v_kv && !ggml_is_empty(v_kv) && v_kv->op == GGML_OP_SET_ROWS &&
                                v_kv->src[0] && v_kv->data && v_kv->src[0]->data && rope_kv->data &&
                                metaflux_ranges_disjoint(v_kv->data, ggml_nbytes(v_kv), rope_kv->data, ggml_nbytes(rope_kv)) &&
                                metaflux_ranges_disjoint(v_kv->src[0]->data, ggml_nbytes(v_kv->src[0]), rope_kv->data, ggml_nbytes(rope_kv)) &&
                                metaflux_ranges_disjoint(v_kv->src[0]->data, ggml_nbytes(v_kv->src[0]), v_kv->data, ggml_nbytes(v_kv)) &&
                                mf_ops_dispatch_kv_rows_flags(v_kv, true)) {
                                if (positions.tensor || activation.tensor) {
                                    const size_t v_bytes = ggml_nbytes(v_kv);
                                    retire_written_input(&positions, (uintptr_t)v_kv->data, v_bytes);
                                    retire_written_input(&activation, (uintptr_t)v_kv->data, v_bytes);
                                }
                                last_gpu_node = v_kv;
                                i = v_idx;
                                continue;
                            }
                        }
                        i = rope_kv_idx;
                        continue;
                    }
                }
                const uint64_t rope_version = rope_enabled ? input_version(&positions, node->src[1]) : 0;
                conc_count = 0U;
                dispatched = mf_ops_dispatch_versioned(node, rope_version);
                if (dispatched && node->data != NULL) {
                    prev_rope_dst = node->data;
                    prev_rope_bytes = ggml_nbytes(node);
                } else {
                    prev_rope_dst = NULL;
                    prev_rope_bytes = 0;
                }
                break;
            }
            case GGML_OP_MUL_MAT: {
#ifdef METAFLUX_GGML_BACKEND_VULKAN
                if (deferred_qkv_count > 0U) {
                    bool skipped = false;
                    for (uint32_t dq = 0U; dq < deferred_qkv_count; ++dq) {
                        if (i == deferred_qkv_mm[dq]) {
                            struct ggml_tensor * qkv_dst = deferred_qkv_dst[dq];
                            const int qkv_end = deferred_qkv_end[dq];
                            --deferred_qkv_count;
                            if (dq < deferred_qkv_count) {
                                deferred_qkv_mm[dq] = deferred_qkv_mm[deferred_qkv_count];
                                deferred_qkv_end[dq] = deferred_qkv_end[deferred_qkv_count];
                                deferred_qkv_dst[dq] = deferred_qkv_dst[deferred_qkv_count];
                            }
                            last_gpu_node = qkv_dst;
                            i = qkv_end;
                            skipped = true;
                            break;
                        }
                    }
                    if (skipped) continue;
                }
#endif
                if (mf_mul_mat_supported(node)) {
                    conc_count = 0U;
                }
                struct ggml_tensor * mrn_residual = NULL;
                struct ggml_tensor * mrn_gamma = NULL;
                if (fuse_mm_res_norm_cached != 0 && fuse_res_norm_cached != 0 &&
                    weights_w4 && i + 3 < last_exec &&
                    metaflux_can_fuse_matmul_add_norm_mul(cgraph, i, n_nodes, &uses, &mrn_residual, &mrn_gamma)) {
                    struct ggml_tensor * add_node = ggml_graph_node(cgraph, i + 1);
                    struct ggml_tensor * norm_node = ggml_graph_node(cgraph, i + 2);
                    struct ggml_tensor * mul_node = ggml_graph_node(cgraph, i + 3);
                    const bool mrn_out_f16 = f16_cast_enabled &&
                        metaflux_sole_w4_matmul_consumers(cgraph, i + 4, n_nodes, last_exec, mul_node, &uses, f16_cast_allow_m1);
                    const uint64_t in_v = cast_enabled ? input_version(&activation, node->src[1]) : 0;
                    uint64_t out_v = 0;
                    if (mrn_out_f16) {
                        struct prepared_input next_act = {0};
                        out_v = input_version(&next_act, mul_node);
                    }
                    if (mf_mul_mat_dispatch_residual_norm(node, add_node, norm_node, mul_node,
                                                          mrn_residual, mrn_gamma, in_v, out_v, mrn_out_f16)) {
                        const size_t add_bytes = ggml_nbytes(add_node);
                        const size_t mul_bytes = ggml_nbytes(mul_node);
                        retire_written_input(&positions, (uintptr_t)add_node->data, add_bytes);
                        retire_written_input(&positions, (uintptr_t)mul_node->data, mul_bytes);
                        if (mrn_out_f16) {
                            activation.tensor = mul_node;
                            activation.address = (uintptr_t)mul_node->data;
                            activation.bytes = mul_bytes;
                            activation.version = out_v;
                        } else {
                            retire_written_input(&activation, (uintptr_t)add_node->data, add_bytes);
                            retire_written_input(&activation, (uintptr_t)mul_node->data, mul_bytes);
                        }
                        last_gpu_node = mul_node;
                        i += 3;
                        continue;
                    }
                }
                struct ggml_tensor * ffn_gate = NULL;
                struct ggml_tensor * ffn_up = NULL;
                struct ggml_tensor * ffn_glu = NULL;
                if (fuse_ffn_cached != 0 && weights_w4 && i + 2 < last_exec &&
                    metaflux_can_fuse_gate_up_swiglu(cgraph, i, n_nodes, &uses, &ffn_gate, &ffn_up, &ffn_glu)) {
                    const bool ffn_out_f16 = f16_cast_enabled &&
                        metaflux_sole_w4_matmul_consumers(cgraph, i + 3, n_nodes, last_exec, ffn_glu, &uses, f16_cast_allow_m1);
                    const uint64_t in_v = cast_enabled ? input_version(&activation, ffn_gate->src[1]) : 0;
                    uint64_t out_v = 0;
                    if (ffn_out_f16) {
                        struct prepared_input next_act = {0};
                        out_v = input_version(&next_act, ffn_glu);
                    }
                    if (mf_mul_mat_dispatch_ffn_swiglu(ffn_gate, ffn_up, ffn_glu, in_v, out_v, ffn_out_f16)) {
                        retire_written_input(&positions, (uintptr_t) ffn_glu->data, ggml_nbytes(ffn_glu));
                        if (ffn_out_f16) {
                            activation.tensor = ffn_glu;
                            activation.address = (uintptr_t) ffn_glu->data;
                            activation.bytes = ggml_nbytes(ffn_glu);
                            activation.version = out_v;
                        } else {
                            retire_written_input(&activation, (uintptr_t) ffn_glu->data, ggml_nbytes(ffn_glu));
                        }
                        last_gpu_node = ffn_glu;
                        i += 2;
                        continue;
                    }
                }
#ifdef METAFLUX_GGML_BACKEND_VULKAN
                if (weights_w4 && deferred_qkv_count == 0U && deferred_qkv_redirect_rope == NULL &&
                    deferred_q_src_f16_rope == NULL) {
                    mf_qkv_fusion_t qkv;
                    if (metaflux_can_fuse_qkv(cgraph, i, n_nodes, last_exec, &uses,
                                              fuse_mm_bias_cached != 0, &qkv)) {
                        uint64_t dst_ov[3] = {0ULL, 0ULL, 0ULL};
                        uint32_t qkv_f16_mask = 0U;
                        const struct ggml_tensor * q_f16_rope = NULL;
                        const struct ggml_tensor * v_f16_mm = NULL;
                        bool redir_f16 = false;
                        bool scratch_ok = true;
                        const int64_t qkv_m = qkv.mm[0]->src[1]->ne[1];
                        if (qkv_m >= 65 && f16_cast_enabled && fuse_attn_f16_cached != 0) {
                            /* Check if proj 0 (Q_proj) feeds Q_rope -> Q_had -> sole prefill FA2 (FP16 Q handoff!). */
                            struct ggml_tensor * qrope = metaflux_find_sole_prefill_q_rope_for_qkv(
                                cgraph, qkv.end_idx[0], qkv.dst[0], n_nodes, last_exec, &uses,
                                f16_cast_allow_m1);
                            if (qrope != NULL) {
                                qkv_f16_mask |= 1U;
                                q_f16_rope = qrope;
                            }
                        }
                        if (qkv_m >= 65 && f16_cast_enabled && deferred_kv_skip == NULL) {
                            /* Check if V_proj feeds V_had+SET_ROWS WMMA directly (FP16 V handoff!). */
                            for (uint32_t p = 1U; p < qkv.count; ++p) {
                                if ((int)p == qkv.redirect_proj) continue;
                                struct ggml_tensor * vmm = metaflux_find_sole_prefill_v_mm_for_qkv(
                                    cgraph, qkv.end_idx[p], qkv.dst[p], n_nodes, last_exec, &uses);
                                if (vmm != NULL) {
                                    qkv_f16_mask |= (1U << p);
                                    v_f16_mm = vmm;
                                    break;
                                }
                            }
                        }
                        if (qkv.redirect_proj >= 0 && qkv.redirect_proj < 3) {
                            if (qkv_m >= 65 && f16_cast_enabled && !qkv.redirect_rope_is_kv &&
                                qkv.redirect_rope != NULL && qkv.redirect_rope->ne[0] == 128 &&
                                qkv.redirect_rope->ne[1] * qkv.redirect_rope->ne[2] >= 256) {
                                qkv_f16_mask |= (1U << (uint32_t)qkv.redirect_proj);
                                redir_f16 = true;
                            }
                            static void * g_qkv_s_host = NULL;
                            static uint64_t g_qkv_s_va = 0ULL;
                            static size_t g_qkv_s_cap = 0U;
                            static uint64_t g_qkv_s_gen = 0ULL;
                            const uint64_t cur_gen = mf_kfd_bridge_generation();
                            const size_t full_need = ggml_nbytes(qkv.dst[qkv.redirect_proj]);
                            const size_t need = redir_f16 ? (full_need >> 1) : full_need;
                            const size_t want = need > (4ULL << 20) ? need : (4ULL << 20);
                            if (g_qkv_s_gen != cur_gen) {
                                g_qkv_s_host = NULL;
                                g_qkv_s_va = 0ULL;
                                g_qkv_s_cap = 0U;
                                g_qkv_s_gen = cur_gen;
                            }
                            if (g_qkv_s_cap < need) {
                                if (g_qkv_s_host != NULL) {
                                    (void)mf_vk_direct_free(g_qkv_s_host, g_qkv_s_cap);
                                    g_qkv_s_host = NULL;
                                    g_qkv_s_va = 0ULL;
                                    g_qkv_s_cap = 0U;
                                }
                                if (mf_vk_direct_alloc_host_cached(want, &g_qkv_s_host, &g_qkv_s_va) == 0 &&
                                    (g_qkv_s_va & 15ULL) == 0ULL) {
                                    g_qkv_s_cap = want;
                                } else {
                                    scratch_ok = false;
                                }
                            }
                            if (scratch_ok) {
                                dst_ov[qkv.redirect_proj] = g_qkv_s_va;
                            }
                        }
                        const uint64_t cv = cast_enabled ? input_version(&activation, node->src[1]) : 0;
                        if (scratch_ok &&
                            mf_mul_mat_dispatch_qkv(qkv.mm, qkv.bias, qkv.dst, dst_ov, qkv.count,
                                                    qkv_f16_mask, cv)) {
                            if (positions.tensor || activation.tensor) {
                                for (uint32_t p = 0U; p < qkv.count; ++p) {
                                    if ((int)p == qkv.redirect_proj) continue;
                                    const size_t pb = ggml_nbytes(qkv.dst[p]);
                                    retire_written_input(&positions, (uintptr_t)qkv.dst[p]->data, pb);
                                    retire_written_input(&activation, (uintptr_t)qkv.dst[p]->data, pb);
                                }
                            }
                            for (uint32_t p = 1U; p < qkv.count; ++p) {
                                deferred_qkv_mm[p - 1U] = qkv.mm_idx[p];
                                deferred_qkv_end[p - 1U] = qkv.end_idx[p];
                                deferred_qkv_dst[p - 1U] = qkv.dst[p];
                            }
                            deferred_qkv_count = qkv.count - 1U;
                            if (qkv.redirect_proj >= 0) {
                                deferred_qkv_redirect_rope = qkv.redirect_rope;
                                deferred_qkv_redirect_va = dst_ov[qkv.redirect_proj];
                                deferred_qkv_redirect_f16 = redir_f16;
                            }
                            if (q_f16_rope != NULL) {
                                deferred_q_src_f16_rope = q_f16_rope;
                            }
                            if (v_f16_mm != NULL) {
                                deferred_v_src_f16_mm = v_f16_mm;
                            }
                            last_gpu_node = qkv.dst[0];
                            i = qkv.end_idx[0];
                            continue;
                        }
                    }
                }
#endif
                struct ggml_tensor * fused_bias = NULL;
                if (fuse_mm_bias_cached != 0 &&
                    metaflux_can_fuse_matmul_bias(cgraph, i, n_nodes, &uses, &fused_bias)) {
                    struct ggml_tensor * add_node = ggml_graph_node(cgraph, i + 1);
                    if (i + 1 == last_exec) mf_queue_set_graph_final(true);
                    const uint64_t cv = cast_enabled ? input_version(&activation, node->src[1]) : 0;
                    if (mf_mul_mat_dispatch_fused_bias(node, cv, fused_bias, add_node)) {
                        if (positions.tensor || activation.tensor) {
                            const size_t bytes = ggml_nbytes(add_node);
                            retire_written_input(&positions, (uintptr_t) add_node->data, bytes);
                            retire_written_input(&activation, (uintptr_t) add_node->data, bytes);
                        }
                        last_gpu_node = add_node;
                        ++i;
                        continue;
                    }
                }
                if (mf_mul_mat_supported(node)) {
                    const uint64_t cast_version = cast_enabled ? input_version(&activation, node->src[1]) : 0;
                    dispatched = mf_mul_mat_dispatch_versioned(node, cast_version);
                } else {
#ifdef METAFLUX_GGML_BACKEND_VULKAN
                    struct ggml_tensor * small_kv = NULL;
                    int small_kv_idx = -1;
                    bool small_kv_immediate = false;
                    if (metaflux_can_fuse_small_f32_matmul_kv(cgraph, i, n_nodes, last_exec, &uses,
                                                              &small_kv, &small_kv_idx,
                                                              &small_kv_immediate) &&
                        (small_kv_immediate || deferred_kv_skip == NULL)) {
                        if (small_kv_immediate && small_kv_idx == last_exec) {
                            mf_queue_set_graph_final(true);
                        }
                        const size_t sk_dst_bytes = ggml_nbytes(small_kv);
                        const void * sk_src_ptr = node->src[1] ? node->src[1]->data : NULL;
                        const size_t sk_src_bytes = sk_src_ptr ? ggml_nbytes(node->src[1]) : 0;
                        bool sk_nb = (conc_count > 0U && small_kv->data != NULL &&
                                      (!small_kv_immediate || small_kv_idx < last_exec));
                        for (uint32_t ci = 0U; ci < conc_count && sk_nb; ++ci) {
                            if (!metaflux_ranges_disjoint(small_kv->data, sk_dst_bytes, conc_dst[ci], conc_dst_bytes[ci]) ||
                                (conc_src[ci] && !metaflux_ranges_disjoint(small_kv->data, sk_dst_bytes, conc_src[ci], conc_src_bytes[ci])) ||
                                (sk_src_ptr && !metaflux_ranges_disjoint(sk_src_ptr, sk_src_bytes, conc_dst[ci], conc_dst_bytes[ci]))) {
                                sk_nb = false;
                            }
                        }
                        const bool v_src_f16 = (deferred_v_src_f16_mm == node);
                        if (mf_ops_dispatch_small_f32_matmul_kv(node, small_kv, v_src_f16, sk_nb)) {
                            if (v_src_f16) deferred_v_src_f16_mm = NULL;
                            if (!sk_nb) conc_count = 0U;
                            if (conc_count < 2U && small_kv->data != NULL) {
                                conc_dst[conc_count] = small_kv->data;
                                conc_dst_bytes[conc_count] = sk_dst_bytes;
                                conc_src[conc_count] = sk_src_ptr;
                                conc_src_bytes[conc_count] = sk_src_bytes;
                                ++conc_count;
                            }
                            if (positions.tensor || activation.tensor) {
                                const size_t kv_bytes = ggml_nbytes(small_kv);
                                retire_written_input(&positions, (uintptr_t)small_kv->data, kv_bytes);
                                retire_written_input(&activation, (uintptr_t)small_kv->data, kv_bytes);
                            }
                            last_gpu_node = small_kv;
                            if (small_kv_immediate) {
                                i = small_kv_idx;
                            } else {
                                deferred_kv_skip = small_kv;
                            }
                            continue;
                        }
                    }
                    struct ggml_tensor * small_view = NULL;
                    int small_end_idx = -1;
                    if (f16_cast_enabled &&
                        metaflux_can_fuse_small_f32_matmul_f16(cgraph, i, n_nodes, last_exec, &uses,
                                                               f16_cast_allow_m1, &small_view,
                                                               &small_end_idx)) {
                        conc_count = 0U;
                        uint64_t f16_va = 0, src_va = 0;
                        const uint32_t m_rows = (uint32_t)small_view->ne[1];
                        const uint32_t k_cols = (uint32_t)small_view->ne[0];
                        if (mf_tensor_address(small_view, &src_va) &&
                            mf_compute_reserve_activation_f16(m_rows, k_cols, &f16_va) &&
                            mf_ops_dispatch_small_f32_matmul_f16(node, f16_va, false)) {
                            retire_written_input(&positions, (uintptr_t)node->data, ggml_nbytes(node));
                            activation.tensor = NULL;
                            const uint64_t v = input_version(&activation, small_view);
                            mf_compute_commit_activation_f16(src_va, v, m_rows, k_cols);
                            last_gpu_node = small_view;
                            i = small_end_idx;
                            continue;
                        }
                    }
#endif
                    conc_count = 0U;
                    dispatched = mf_ops_dispatch_versioned(node, 0);
                }
                break;
            }
            case GGML_OP_SET_ROWS: {
                if (deferred_kv_skip != NULL && node == deferred_kv_skip) {
                    deferred_kv_skip = NULL;
                    dispatched = true;
                    break;
                }
                conc_count = 0U;
                const bool sr_nb = prev_set_rows_dst != NULL && i < last_exec &&
                    node->data != NULL && node->src[0] != NULL && node->src[0]->data != NULL &&
                    metaflux_ranges_disjoint(node->data, ggml_nbytes(node),
                                             prev_set_rows_dst, prev_set_rows_dst_bytes) &&
                    metaflux_ranges_disjoint(node->data, ggml_nbytes(node),
                                             prev_set_rows_src, prev_set_rows_src_bytes) &&
                    metaflux_ranges_disjoint(node->src[0]->data, ggml_nbytes(node->src[0]),
                                             prev_set_rows_dst, prev_set_rows_dst_bytes);
                dispatched = mf_ops_dispatch_kv_rows_flags(node, sr_nb);
                if (dispatched && node->data != NULL && node->src[0] != NULL && node->src[0]->data != NULL) {
                    prev_set_rows_dst = node->data;
                    prev_set_rows_dst_bytes = ggml_nbytes(node);
                    prev_set_rows_src = node->src[0]->data;
                    prev_set_rows_src_bytes = ggml_nbytes(node->src[0]);
                } else {
                    prev_set_rows_dst = NULL;
                    prev_set_rows_dst_bytes = 0;
                    prev_set_rows_src = NULL;
                    prev_set_rows_src_bytes = 0;
                }
                break;
            }
            case GGML_OP_MUL_MAT_ID: {
                metaflux_kvtier_observe_moe(node);
                const bool mmid_nb =
                    last_gpu_node != NULL && last_gpu_node->op == GGML_OP_MUL_MAT_ID &&
                    last_gpu_node->data != NULL && node->data != NULL &&
                    node->src[1] != NULL && node->src[1]->data != NULL &&
                    node->src[2] != NULL && node->src[2]->data != NULL &&
                    metaflux_ranges_disjoint(node->data, ggml_nbytes(node),
                                             last_gpu_node->data, ggml_nbytes(last_gpu_node)) &&
                    metaflux_ranges_disjoint(node->src[1]->data, ggml_nbytes(node->src[1]),
                                             last_gpu_node->data, ggml_nbytes(last_gpu_node)) &&
                    metaflux_ranges_disjoint(node->src[2]->data, ggml_nbytes(node->src[2]),
                                             last_gpu_node->data, ggml_nbytes(last_gpu_node));
                dispatched = metaflux_kvtier_try_moe_mul_mat_id(node) ||
                             mf_ops_dispatch_mul_mat_id_flags(node, mmid_nb);
                break;
            }
            default:
                dispatched = mf_ops_dispatch_versioned(node, 0);
                break;
        }

        if (dispatched) {
            if ((positions.tensor || activation.tensor) && op != GGML_OP_NONE) {
                const size_t bytes = ggml_nbytes(node);
                retire_written_input(&positions, (uintptr_t)node->data, bytes);
                retire_written_input(&activation, (uintptr_t)node->data, bytes);
            }
            last_gpu_node = node;
            continue;
        }
#ifdef METAFLUX_GGML_BACKEND_VULKAN
        if (capturing_this_graph) {
            (void) mf_vk_graph_end_capture(false);
            capturing_this_graph = false;
            if (capture_slot != NULL) {
                capture_slot->uncapturable = true;
            }
            ++g_vk_graph_fallbacks;
            if (metaflux_disable_fallback_mode() > 0) {
                fprintf(stderr,
                        "[METAFLUX_DISABLE_FALLBACK] UniGraph mid-capture fallback blocked at "
                        "op=%d name='%s'\n",
                        (int) node->op, node->name);
                fflush(stderr);
                if (metaflux_disable_fallback_mode() >= 2) {
                    abort();
                }
                mf_queue_set_graph_async(false);
                return GGML_STATUS_FAILED;
            }
            positions = (struct prepared_input){0};
            activation = (struct prepared_input){0};
            mf_queue_begin_graph();
            if (last_exec > 0) {
                mf_queue_set_graph_async(true);
            }
            goto vk_dispatch_retry;
        }
        mf_vk_set_forbid_sync(false);
#endif
        mf_queue_set_graph_async(false);
        (void)mf_queue_flush();
        if (metaflux_disable_fallback_mode() > 0 || getenv("MF_BACKEND_TRACE_OPS") != NULL) {
            fprintf(stderr,
                    "%sMetaFlux backend: cannot dispatch op=%d type=%d ne=%lld,%lld,%lld,%lld "
                    "src0=%d src1=%d data=%p src0_data=%p\n",
                    metaflux_disable_fallback_mode() > 0 ? "[METAFLUX_DISABLE_FALLBACK] " : "",
                    (int) node->op, (int) node->type, (long long) node->ne[0], (long long) node->ne[1],
                    (long long) node->ne[2], (long long) node->ne[3], node->src[0] ? (int) node->src[0]->type : -1,
                    node->src[1] ? (int) node->src[1]->type : -1, node->data,
                    node->src[0] ? node->src[0]->data : NULL);
            fflush(stderr);
            if (metaflux_disable_fallback_mode() >= 2) {
                abort();
            }
        }
        return GGML_STATUS_FAILED;
    }
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    mf_vk_set_forbid_sync(false);
    if (capturing_this_graph) {
        const uint64_t captured = mf_vk_graph_end_capture(true);
        capturing_this_graph = false;
        if (captured != 0U && capture_slot != NULL) {
            capture_slot->graph_handle = captured;
            capture_slot->map_epoch = mf_vk_direct_map_epoch();
            g_vk_graph_cache_map_epoch = capture_slot->map_epoch;
            ++g_vk_graph_captures;
            mf_queue_set_graph_async(false);
            if (!mf_vk_graph_replay(captured, metaflux_async_backend_enabled())) {
                return GGML_STATUS_FAILED;
            }
            if (metaflux_async_backend_enabled()) {
                return GGML_STATUS_SUCCESS;
            }
            return mf_queue_flush() ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
        }
        if (capture_slot != NULL) {
            capture_slot->uncapturable = true;
        }
        ++g_vk_graph_fallbacks;
        if (metaflux_disable_fallback_mode() > 0) {
            fprintf(stderr,
                    "[METAFLUX_DISABLE_FALLBACK] UniGraph end-capture fallback blocked\n");
            fflush(stderr);
            if (metaflux_disable_fallback_mode() >= 2) {
                abort();
            }
            mf_queue_set_graph_async(false);
            return GGML_STATUS_FAILED;
        }
        positions = (struct prepared_input){0};
        activation = (struct prepared_input){0};
        mf_queue_begin_graph();
        if (last_exec > 0) {
            mf_queue_set_graph_async(true);
        }
        goto vk_dispatch_retry;
    }
#endif
    mf_queue_set_graph_async(false);
    /* In async backend mode, the final node already released SYSTEM coherence and
     * rang the hardware doorbell; completion is awaited lazily on synchronize/get/set. */
    if (metaflux_async_backend_enabled()) {
        return GGML_STATUS_SUCCESS;
    }
    const bool ok = mf_queue_flush();
    metaflux_kvtier_end_graph();
    return ok ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static const struct ggml_backend_i metaflux_backend_iface = {
    .get_name            = metaflux_backend_name,
    .free                = metaflux_backend_free,
    .set_tensor_async    = metaflux_backend_set_tensor_async,
    .get_tensor_async    = metaflux_backend_get_tensor_async,
    .set_tensor_2d_async = NULL,
    .get_tensor_2d_async = NULL,
    .cpy_tensor_async    = NULL,
    .synchronize         = metaflux_backend_synchronize,
    .graph_plan_create   = NULL,
    .graph_plan_free     = NULL,
    .graph_plan_update   = NULL,
    .graph_plan_compute  = NULL,
    .graph_compute       = metaflux_backend_graph_compute,
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    .event_record        = metaflux_backend_event_record,
    .event_wait          = metaflux_backend_event_wait,
#else
    .event_record        = NULL,
    .event_wait          = NULL,
#endif
    .graph_optimize      = NULL,
};

static ggml_backend_t metaflux_backend_create(ggml_backend_dev_t dev, const char * params) {
    if (params != NULL && params[0] != '\0' && metaflux_bridge_up()) {
        mf_power_caps_v1 caps;
        memset(&caps, 0, sizeof(caps));
        caps.struct_size = (uint32_t)sizeof(caps);
        if (mf_power_query_caps(&caps) == MF_BACKEND_SUCCESS) {
            mf_power_policy_v1 pol;
            if (mf_amd_power_resolve_from_environment(&caps, MF_BRIDGE_IS_KFD, NULL, params, &pol) ==
                MF_BACKEND_SUCCESS) {
                mf_power_telemetry_v1 tel;
                memset(&tel, 0, sizeof(tel));
                tel.struct_size = (uint32_t)sizeof(tel);
                if (mf_power_set_policy(&pol, &tel) == MF_BACKEND_SUCCESS) {
                    metaflux_power_logged = 0;
                    metaflux_log_power_status_once();
                }
            }
        }
    }
    struct ggml_backend * backend = calloc(1, sizeof(struct ggml_backend));
    if (backend == NULL) return NULL;
    backend->guid = (ggml_guid_t) NULL;
    backend->iface = metaflux_backend_iface;
    backend->device = dev;
    backend->context = NULL;
    return backend;
}

/* ----------------------------------------------------------- registration */

static struct ggml_backend_device metaflux_device;

static const char * metaflux_reg_name(ggml_backend_reg_t reg) {
    (void) reg;
    return METAFLUX_BACKEND_NAME;
}

static size_t metaflux_reg_device_count(ggml_backend_reg_t reg) {
    (void) reg;
    return 1;
}

static ggml_backend_dev_t metaflux_reg_device(ggml_backend_reg_t reg, size_t index) {
    (void) reg;
    return (index == 0) ? &metaflux_device : NULL;
}

const char * ggml_backend_metaflux_device_description(void) {
    return METAFLUX_DEVICE_DESC;
}

bool mf_ggml_sample_fixed_f32(struct ggml_tensor * out_tokens, struct ggml_tensor * out_logprobs,
                              const struct ggml_tensor * probs, const struct ggml_tensor * seeds,
                              const struct ggml_tensor * positions, uint32_t stream_kind) {
    if (!metaflux_bridge_up() || mf_kfd_bridge_is_wedged()) {
        return false;
    }
    return mf_ops_sample_fixed_f32(out_tokens, out_logprobs, probs, seeds, positions, stream_kind);
}

bool mf_ggml_rejection_sample_f32(struct ggml_tensor * out_tokens,
                                  struct ggml_tensor * out_accepted,
                                  const struct ggml_tensor * target_probs,
                                  const struct ggml_tensor * draft_probs,
                                  const struct ggml_tensor * draft_tokens,
                                  const struct ggml_tensor * seeds,
                                  const struct ggml_tensor * positions) {
    if (!metaflux_bridge_up() || mf_kfd_bridge_is_wedged()) {
        return false;
    }
    return mf_ops_rejection_sample_f32(out_tokens, out_accepted, target_probs, draft_probs,
                                       draft_tokens, seeds, positions);
}

bool mf_ggml_set_power_policy(const mf_power_policy_v1 * policy,
                              mf_power_telemetry_v1 * out_telemetry) {
    if (!metaflux_bridge_up() || policy == NULL) {
        return false;
    }
    return mf_power_set_policy(policy, out_telemetry) == MF_BACKEND_SUCCESS;
}

bool mf_ggml_read_power_telemetry(mf_power_telemetry_v1 * out_telemetry) {
    if (!metaflux_bridge_up() || out_telemetry == NULL) {
        return false;
    }
    return mf_power_read_telemetry(out_telemetry) == MF_BACKEND_SUCCESS;
}

static void * metaflux_reg_proc_address(ggml_backend_reg_t reg, const char * name) {
    (void) reg;
    if (name == NULL) return NULL;
    if (strcmp(name, "ggml_backend_metaflux_device_description") == 0) {
        return (void *) ggml_backend_metaflux_device_description;
    }
    if (strcmp(name, "mf_ggml_sample_fixed_f32") == 0) {
        return (void *) mf_ggml_sample_fixed_f32;
    }
    if (strcmp(name, "mf_ggml_rejection_sample_f32") == 0) {
        return (void *) mf_ggml_rejection_sample_f32;
    }
    if (strcmp(name, "mf_ggml_set_power_policy") == 0) {
        return (void *) mf_ggml_set_power_policy;
    }
    if (strcmp(name, "mf_ggml_read_power_telemetry") == 0) {
        return (void *) mf_ggml_read_power_telemetry;
    }
    return NULL;
}

static const struct ggml_backend_reg_i metaflux_reg_iface = {
    .get_name         = metaflux_reg_name,
    .get_device_count = metaflux_reg_device_count,
    .get_device       = metaflux_reg_device,
    .get_proc_address = metaflux_reg_proc_address,
};

static struct ggml_backend_reg metaflux_reg = {
    .api_version = GGML_BACKEND_API_VERSION,
    .iface       = metaflux_reg_iface,
    .context     = NULL,
};

static struct ggml_backend_device metaflux_device = {
    .iface   = metaflux_device_iface,
    .reg     = NULL,
    .context = NULL,
};

int ggml_backend_score(void) {
    return 10;
}

ggml_backend_reg_t ggml_backend_init(void) {
    metaflux_device.reg = &metaflux_reg;
    metaflux_device.context = NULL;
    return &metaflux_reg;
}
