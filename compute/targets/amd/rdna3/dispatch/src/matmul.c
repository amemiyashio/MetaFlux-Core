#include "metaflux/compute/amd/rdna3/dispatch.h"
#include "metaflux/compute/amd/rdna3/w4.h"
#include "kfd_driver_bridge.h"
#include "metaflux_queue.h"
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MF_W_GROUP_SIZE MF_COMPUTE_WEIGHT_GROUP_SIZE
#define MF_W_ROW_TILE MF_COMPUTE_ROW_TILE
#define MF_W_GEMV_THREADS MF_COMPUTE_GEMV_THREADS
#define MF_W_WMMA_MIN_M MF_COMPUTE_WMMA_MIN_M
#define mf_now mf_queue_now

static inline float f16_bits(uint16_t bits) {
    _Float16 half;
    memcpy(&half, &bits, sizeof(half));
    return (float) half;
}

static uint16_t f32_to_f16_bits(float value) {
    _Float16 half = (_Float16) value;
    uint16_t bits;
    memcpy(&bits, &half, sizeof(bits));
    return bits;
}

/* One output column's k values as bytes with one scale per group. The kernel
 * streams a column, so each column is a contiguous run of k/4 words. */
static void mf_pack_column(const float * values, uint32_t k, uint32_t n, uint32_t col,
                           uint32_t * packed, uint16_t * scales) {
    for (uint32_t g = 0; g < k / MF_W_GROUP_SIZE; ++g) {
        const uint32_t base = g * MF_W_GROUP_SIZE;
        float max_abs = 0.0f;
        for (uint32_t i = 0; i < MF_W_GROUP_SIZE; ++i) {
            const float magnitude = fabsf(values[base + i]);
            if (magnitude > max_abs) {
                max_abs = magnitude;
            }
        }
        const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
        scales[(size_t) g * n + col] = f32_to_f16_bits(scale);

        for (uint32_t i = 0; i < MF_W_GROUP_SIZE; i += 4) {
            uint32_t word = 0;
            for (uint32_t p = 0; p < 4; ++p) {
                long quantized = lroundf(values[base + i + p] / scale);
                if (quantized > 127) {
                    quantized = 127;
                }
                if (quantized < -127) {
                    quantized = -127;
                }
                word |= ((uint32_t) (uint8_t) (int8_t) quantized) << (8U * p);
            }
            packed[(size_t) ((base + i) / 4U) * n + col] = word;
        }
    }
}

/* The four-bit layout the repository's nibble kernels read: one scale per
 * 32-value group (half bits), then each group's values quantized to a nibble in
 * offset binary, eight per word, words row-major over [k/8][n]. */
static bool mf_pack_column_w4(const float * values, uint32_t k, uint32_t n, uint32_t col,
                              uint32_t * packed, uint16_t * scales) {
    for (uint32_t g = 0; g < k / MF_W_GROUP_SIZE; ++g) {
        const uint32_t base = g * MF_W_GROUP_SIZE;
        float scale;
        if (!mf_w4_scale(values + base, MF_W_GROUP_SIZE, &scale)) return false;
        const uint16_t sc_bits = f32_to_f16_bits(scale);
        scales[(size_t) g * n + col] = sc_bits;
        const float sc_f16 = f16_bits(sc_bits);

        for (uint32_t i = 0; i < MF_W_GROUP_SIZE; i += 8) {
            uint32_t word = 0;
            for (uint32_t p = 0; p < 8; ++p) {
                long quantized = mf_w4_quantize(values[base + i + p], sc_f16);
                word |= ((uint32_t) (quantized + 8) & 0x0FU) << (4U * p);
            }
            packed[(size_t) ((base + i) / 8U) * n + col] = word;
        }
    }
    return true;
}

/* Which kernel family the packed weights target. Four-bit is the default: it
 * halves the weight traffic and the resident size; MF_METAFLUX_WEIGHTS=w8 keeps
 * the byte layout for comparison. */
bool mf_compute_weights_are_w4(void) {
    static int cached = -1;
    if (cached < 0) {
        const char * value = getenv("MF_METAFLUX_WEIGHTS");
        cached = (value != NULL && strcmp(value, "w8") == 0) ? 0 : 1;
    }
    return cached == 1;
}

typedef struct {
    const char *source;
    size_t row_stride;
    uint32_t k, n;
    uint32_t col_begin, col_end;
    bool w4;
    mf_compute_decode_row decode;
    uint32_t *packed;
    uint16_t *scales;
    bool ok;
} mf_pack_task;

static void *mf_pack_worker(void *arg) {
    mf_pack_task *t = (mf_pack_task *)arg;
    const uint32_t k = t->k, n = t->n;
    const uint32_t groups = k / MF_W_GROUP_SIZE;
    const uint32_t words_per_col = k / (t->w4 ? 8U : 4U);
    enum { TILE_C = 32U };
    float *rows = malloc((size_t)TILE_C * k * sizeof(float));
    uint32_t *tile_packed = malloc((size_t)words_per_col * TILE_C * sizeof(uint32_t));
    uint16_t *tile_scales = malloc((size_t)groups * TILE_C * sizeof(uint16_t));
    if (!rows || !tile_packed || !tile_scales) {
        free(rows); free(tile_packed); free(tile_scales);
        t->ok = false;
        return NULL;
    }
    bool ok = true;
    for (uint32_t cb = t->col_begin; ok && cb < t->col_end; cb += TILE_C) {
        const uint32_t cnt = (cb + TILE_C <= t->col_end) ? TILE_C : (t->col_end - cb);
        for (uint32_t c = 0; c < cnt; ++c) {
            t->decode(t->source + (size_t)(cb + c) * t->row_stride, rows + (size_t)c * k, k);
        }
        if (t->w4) {
            for (uint32_t c = 0; ok && c < cnt; ++c) {
                ok = mf_pack_column_w4(rows + (size_t)c * k, k, cnt, c, tile_packed, tile_scales);
            }
        } else {
            for (uint32_t c = 0; c < cnt; ++c) {
                mf_pack_column(rows + (size_t)c * k, k, cnt, c, tile_packed, tile_scales);
            }
        }
        if (!ok) break;
        for (uint32_t g = 0; g < groups; ++g) {
            memcpy(t->scales + (size_t)g * n + cb, tile_scales + (size_t)g * cnt, cnt * sizeof(uint16_t));
        }
        for (uint32_t w = 0; w < words_per_col; ++w) {
            memcpy(t->packed + (size_t)w * n + cb, tile_packed + (size_t)w * cnt, cnt * sizeof(uint32_t));
        }
    }
    free(rows); free(tile_packed); free(tile_scales);
    t->ok = ok;
    return NULL;
}

bool mf_compute_pack_weight(const void *source, size_t row_stride, uint32_t k, uint32_t n,
                            mf_compute_decode_row decode, mf_compute_weight *weight) {
    if (!weight || !source || !decode || !k || k % 256U || !n || n % MF_W_ROW_TILE || n > 262144U) return false;
    const uint64_t generation=mf_kfd_bridge_generation();
    if (!generation) return false;
    memset(weight, 0, sizeof(*weight));
    weight->generation=generation;
    weight->k=k; weight->n=n; weight->w4=mf_compute_weights_are_w4();
    weight->packed_bytes=(size_t)(k / (weight->w4 ? 8U : 4U)) * n * sizeof(uint32_t);
    weight->scales_bytes=(size_t)(k / MF_W_GROUP_SIZE) * n * sizeof(uint16_t);
    if (mf_kfd_bridge_alloc_raw(weight->packed_bytes, &weight->packed_host, &weight->packed_va) != 0) return false;
    if (mf_kfd_bridge_alloc_raw(weight->scales_bytes, &weight->scales_host, &weight->scales_va) != 0) {
        mf_compute_release_weight(weight); return false;
    }
    enum { MAX_PACK_THREADS = 8U };
    uint32_t n_threads = (n >= 512U && k >= 1024U) ? MAX_PACK_THREADS : 1U;
    const uint32_t cols_per = ((n / n_threads) + 31U) & ~31U;
    if (cols_per == 0U) n_threads = 1U;
    mf_pack_task tasks[MAX_PACK_THREADS];
    pthread_t tids[MAX_PACK_THREADS];
    uint32_t active = 0U;
    for (uint32_t t = 0; t < n_threads; ++t) {
        const uint32_t cb = t * cols_per;
        if (cb >= n) break;
        const uint32_t ce = (t + 1U == n_threads || cb + cols_per > n) ? n : (cb + cols_per);
        tasks[active] = (mf_pack_task){
            (const char *)source, row_stride, k, n, cb, ce, weight->w4, decode,
            (uint32_t *)weight->packed_host, (uint16_t *)weight->scales_host, false
        };
        ++active;
    }
    if (active <= 1U) {
        mf_pack_worker(&tasks[0]);
    } else {
        uint32_t spawned = 0U;
        for (uint32_t t = 1U; t < active; ++t) {
            if (pthread_create(&tids[t], NULL, mf_pack_worker, &tasks[t]) == 0) {
                ++spawned;
            } else {
                mf_pack_worker(&tasks[t]);
                tids[t] = (pthread_t)0;
            }
        }
        mf_pack_worker(&tasks[0]);
        for (uint32_t t = 1U; t < active; ++t) {
            if (spawned && tids[t]) pthread_join(tids[t], NULL);
        }
    }
    for (uint32_t t = 0; t < active; ++t) {
        if (!tasks[t].ok) {
            mf_compute_release_weight(weight);
            return false;
        }
    }
    return true;
}

bool mf_compute_pack_weight_gpu(uint32_t src_format, uint64_t src_va, size_t row_stride,
                                uint32_t k, uint32_t n, mf_compute_weight *weight) {
    static int gpu_pack_cached = -1;
    if (gpu_pack_cached < 0) {
        const char *env = getenv("MF_METAFLUX_GPU_PACK");
        gpu_pack_cached = (!env || strcmp(env, "0") != 0) ? 1 : 0;
    }
    if (gpu_pack_cached == 0 || !weight || !src_va || !k || k % 256U ||
        !n || n % MF_W_ROW_TILE || n > 262144U || !mf_compute_weights_are_w4()) {
        return false;
    }
    const char *kname = (src_format == MF_PACK_SRC_Q4_K) ? "pack_q4k_to_w4"
                      : (src_format == MF_PACK_SRC_Q6_K) ? "pack_q6k_to_w4" : NULL;
    if (!kname) return false;
    const size_t min_stride = (size_t)(k / 256U) * (src_format == MF_PACK_SRC_Q4_K ? 144U : 210U);
    if (row_stride < min_stride) return false;
    const uint64_t generation = mf_kfd_bridge_generation();
    if (!generation) return false;
    const uint64_t kernel = mf_kfd_bridge_get_kernel_object(kname);
    if (!kernel) return false;

    memset(weight, 0, sizeof(*weight));
    weight->generation = generation;
    weight->k = k;
    weight->n = n;
    weight->w4 = true;
    weight->packed_bytes = (size_t)(k / 8U) * n * sizeof(uint32_t);
    weight->scales_bytes = (size_t)(k / MF_W_GROUP_SIZE) * n * sizeof(uint16_t);
    if (mf_kfd_bridge_alloc_raw(weight->packed_bytes, &weight->packed_host, &weight->packed_va) != 0) {
        return false;
    }
    if (mf_kfd_bridge_alloc_raw(weight->scales_bytes, &weight->scales_host, &weight->scales_va) != 0) {
        mf_compute_release_weight(weight);
        return false;
    }
    struct {
        uint64_t packed, scales_out, src;
        uint32_t k, n;
        uint64_t row_stride;
    } args = {weight->packed_va, weight->scales_va, src_va, k, n, (uint64_t)row_stride};
    const uint32_t gx = ((n + 255U) / 256U) * 256U;
    const uint32_t gy = k / 32U;
    const bool graph_async = mf_queue_is_graph_async();
    const bool ok = mf_queue_enqueue_flags(kernel, &args, sizeof(args), gx, gy, 1U,
                                           256U, 1U, 1U, 0U, 0U);
    const bool drained = (!ok || !graph_async) ? mf_queue_flush() : true;
    if (!ok || !drained) {
        mf_compute_release_weight(weight);
        return false;
    }
    return true;
}
void mf_compute_release_weight(mf_compute_weight *weight) {
    if (!weight) return;
    if (weight->generation==mf_kfd_bridge_generation()) {
        if (weight->packed_host) (void)mf_kfd_bridge_free(weight->packed_host,weight->packed_bytes);
        if (weight->scales_host) (void)mf_kfd_bridge_free(weight->scales_host,weight->scales_bytes);
    }
    memset(weight,0,sizeof(*weight));
}
static _Thread_local void * g_a_cpu;
static _Thread_local uint64_t g_a_va;
static _Thread_local size_t g_a_capacity;
static _Thread_local void * g_a_alt_cpu;
static _Thread_local uint64_t g_a_alt_va;
static _Thread_local size_t g_a_alt_capacity;
static _Thread_local void * g_c_cpu;
static _Thread_local uint64_t g_c_va;
static _Thread_local size_t g_c_capacity;
static _Thread_local void * g_partials_cpu;
static _Thread_local uint64_t g_partials_va;
static _Thread_local size_t g_partials_capacity;

static bool mf_ensure_scratch(void ** cpu, uint64_t * va, size_t * capacity, size_t bytes) {
    if (*cpu != NULL && *capacity >= bytes) {
        return true;
    }
    size_t alloc_bytes = bytes;
    const size_t min_scratch = 16ULL * 1024ULL * 1024ULL;
    if (alloc_bytes < min_scratch) {
        alloc_bytes = min_scratch;
    }
    if (*cpu != NULL) {
        if (!mf_queue_flush()) {
            return false;
        }
        mf_kfd_bridge_free(*cpu, *capacity);
        *cpu = NULL;
        *capacity = 0;
    }
    if (mf_kfd_bridge_alloc(alloc_bytes, cpu, va) != 0) {
        return false;
    }
    *capacity = alloc_bytes;
    return true;
}

static uint32_t mf_choose_split_k(uint32_t n, uint32_t k) {
    uint32_t split = 1U;
    if (n < 8192U) {
        split = 8U;
    } else if (n < 16384U) {
        split = 4U;
    } else if (n < 32768U) {
        split = 2U;
    }
    if (k < 1024U) {
        split = split > 2U ? split / 2U : split;
    }
    return split;
}

struct mf_gemv_args {
    uint64_t c_partial;
    uint64_t a;
    uint64_t b_packed;
    uint64_t scales;
    uint32_t n;
    uint32_t k;
    uint32_t split_k;
    uint32_t group_size;
};

struct mf_wmma_args {
    uint64_t c;
    uint64_t a;
    uint64_t b_packed;
    uint64_t scales;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t group_size;
};

struct mf_wmma_bias_args {
    uint64_t c;
    uint64_t a;
    uint64_t b_packed;
    uint64_t scales;
    uint64_t bias;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t group_size;
};

struct mf_reduce_f4_args {
    uint64_t c;
    uint64_t c_partial;
    uint64_t bias;
    uint32_t m;
    uint32_t n;
    uint32_t split_k;
    uint32_t pad;
};

struct mf_reduce_args {
    uint64_t c;
    uint64_t c_partial;
    uint64_t bias;
    uint32_t total_elements;
    uint32_t n;
    uint32_t split_k;
    uint32_t epilogue_mode;
};

static _Thread_local uint64_t scratch_generation;
static _Thread_local uint64_t g_saved_version, g_saved_generation, g_saved_source;
static _Thread_local uint32_t g_saved_m, g_saved_k;
static _Thread_local bool g_saved_cast_valid;
static _Thread_local uint64_t g_saved_out_va[4];
static _Thread_local size_t g_saved_out_bytes[4];
static _Thread_local uint32_t g_saved_out_count;
static _Thread_local uint32_t g_partials_slot;

static void bind_scratch_generation(uint64_t generation) {
    if (scratch_generation==generation) return;
    /* Execution retains ownership through timeout/drain and frees an old
     * generation. Compute drops its stale views, never frees a new owner's VA. */
    g_a_cpu=g_a_alt_cpu=g_c_cpu=g_partials_cpu=NULL;
    g_a_va=g_a_alt_va=g_c_va=g_partials_va=0;
    g_a_capacity=g_a_alt_capacity=g_c_capacity=g_partials_capacity=0;
    g_saved_version=0; g_saved_generation=0; g_saved_source=0;
    g_saved_m=0; g_saved_k=0; g_saved_cast_valid=false;
    g_saved_out_count=0; g_partials_slot=0;
    scratch_generation=generation;
}

bool mf_compute_reserve_activation_f16(uint32_t m, uint32_t k, uint64_t *out_f16_va) {
    if (!m || !k || !out_f16_va || m > (UINT32_MAX - 1023U) / k) return false;
    const uint64_t generation = mf_kfd_bridge_generation();
    if (!generation) return false;
    bind_scratch_generation(generation);
    const size_t bytes = (size_t)m * (size_t)k * sizeof(uint16_t);
    if (!mf_ensure_scratch(&g_a_cpu, &g_a_va, &g_a_capacity, bytes)) return false;
    g_saved_version = 0;
    g_saved_cast_valid = false;
    g_saved_out_count = 0;
    g_partials_slot = 0;
    *out_f16_va = g_a_va;
    return true;
}

void mf_compute_commit_activation_f16(uint64_t source_va, uint64_t version, uint32_t m, uint32_t k) {
    const uint64_t generation = mf_kfd_bridge_generation();
    if (!generation || !version || !source_va) return;
    g_saved_version = version;
    g_saved_generation = generation;
    g_saved_source = source_va;
    g_saved_m = m;
    g_saved_k = k;
    g_saved_cast_valid = true;
    g_saved_out_count = 0;
    g_partials_slot = 0;
}

bool mf_compute_matmul(const mf_compute_matmul_request *request, mf_compute_matmul_result *result) {
    return mf_compute_matmul_fused(request,result,0,0);
}

bool mf_compute_matmul_prepared(const mf_compute_matmul_request *request, mf_compute_matmul_result *result,
                                uint64_t version) {
    return mf_compute_matmul_fused(request,result,version,0);
}

/* Only immutable launch metadata is shared across matching projections.
 * Weight, activation, output and scratch bindings come from the current call. */
struct projection_plan {
    uint64_t generation, cast, kernel, reduce;
    uint32_t m, n, k, split, tiled_m, kernel_lds, reduce_lds;
    uint32_t grid_x, grid_y, grid_z, reduce_x;
    uint16_t wg_threads;
    bool w4, batched, wmma16, wide_rows, fused_cast, has_bias, reduce_2d, tail_safe, allow_tail;
};

static const struct projection_plan *prepare_projection(uint64_t generation, uint32_t m, uint32_t n,
        uint32_t k, bool w4, bool shared_rows, bool batched, bool wmma16, bool wide_rows, bool fused_cast,
        bool has_bias, bool allow_tail) {
    enum { plan_slots = 64, probe_limit = 8 };
    static _Thread_local struct projection_plan plans[plan_slots];
    const uint32_t shape = (n / MF_W_ROW_TILE) * 31U + (k / 256U) * 17U + m + (has_bias ? 1021U : 0U) +
                           (allow_tail ? 2039U : 0U);
    const uint32_t first = (shape ^ (shape >> 5)) % plan_slots;
    struct projection_plan *slot = &plans[first];
    for (unsigned i = 0; i < probe_limit; ++i) {
        struct projection_plan *entry = &plans[(first + i) % plan_slots];
        if (entry->generation != generation) {
            slot = entry;
            break;
        }
        if (entry->m == m && entry->n == n && entry->k == k && entry->w4 == w4 &&
            entry->batched == batched && entry->wmma16 == wmma16 && entry->wide_rows == wide_rows &&
            entry->fused_cast == fused_cast && entry->has_bias == has_bias &&
            entry->allow_tail == allow_tail) return entry;
    }

    struct projection_plan plan = {.generation=generation, .m=m, .n=n, .k=k, .w4=w4,
                                   .batched=batched, .wmma16=wmma16, .wide_rows=wide_rows,
                                   .fused_cast=fused_cast, .has_bias=has_bias, .allow_tail=allow_tail};
    plan.tiled_m = m;
    plan.wg_threads = MF_W_GEMV_THREADS;
    const char *name;
    const uint32_t cols = w4 ? 4U : 1U;
    if (wmma16) {
        const bool use_n64 = (n >= 2048U && n <= 4096U && m >= 8U && m <= 64U && k >= 1024U && k <= 4096U);
        const bool use_128_split = (m > 64U && m <= 128U && n >= 2048U && n <= 4096U && k >= 8192U);
        if (use_n64) {
            const uint32_t wg_x = n / 64U;
            plan.split = 1U;
            plan.wg_threads = 128U;
            if (m > 32U) {
                name = "gemm_wmma_w4a16_64x64";
                plan.grid_y = (m + 63U) / 64U;
            } else if (m > 16U) {
                name = "gemm_wmma_w4a16_32x64";
                plan.grid_y = (m + 31U) / 32U;
            } else {
                name = "gemm_wmma_w4a16_16x64";
                plan.grid_y = (m + 15U) / 16U;
            }
            plan.grid_x = wg_x * plan.wg_threads;
            plan.grid_z = 1U;
        } else if (use_128_split) {
            const uint32_t wg_x = n / MF_W_ROW_TILE;
            const uint32_t wg_y = (m + 127U) / 128U;
            plan.split = (k >= 8192U) ? 3U : 2U;
            name = "gemm_wmma_w4a16_128x128_split_k";
            plan.grid_x = wg_x * MF_W_GEMV_THREADS;
            plan.grid_y = wg_y;
            plan.grid_z = plan.split;
        } else {
            const bool use_64 = (m > 32U);
            const bool use_32 = (!use_64 && m > 16U);
            const uint32_t wg_x = n / MF_W_ROW_TILE;
            const uint32_t wg_y = use_64 ? ((m + 63U) / 64U)
                                : (use_32 ? ((m + 31U) / 32U) : ((m + 15U) / 16U));
            const uint32_t cu = mf_kfd_bridge_cu_count();
            plan.split = mf_choose_split_k(n, k);
            static int wmma16_split_cap = -1;
            if (wmma16_split_cap < 0) {
                const char *sc = getenv("MF_METAFLUX_WMMA16_SPLIT_CAP");
                wmma16_split_cap = sc ? atoi(sc) : 0;
            }
            const uint32_t wgs = wg_x * wg_y;
            const uint32_t target_wgs = cu * 7U;
            uint32_t cap = wmma16_split_cap > 0 ? (uint32_t)wmma16_split_cap
                                                : ((target_wgs + wgs - 1U) / (wgs ? wgs : 1U));
            if (wmma16_split_cap == 0 && cap < 3U) cap = 3U;
            if (cap >= 2U && wgs >= cu * 2U && plan.split > 4U && plan.split > cap) {
                plan.split = cap;
            }
            name = use_64 ? "gemm_wmma_w4a16_64x128_split_k"
                          : (use_32 ? "gemm_wmma_w4a16_32x128_split_k" : "gemm_wmma_w4a16_16x128_split_k");
            plan.grid_x = wg_x * MF_W_GEMV_THREADS;
            plan.grid_y = wg_y;
            plan.grid_z = plan.split;
        }
    } else if (batched) {
        plan.split = 1U;
        const bool prefill64 = w4 && (m % MF_W_ROW_TILE) != 0U &&
            (m <= 64U || (m % 64U) == 0U || (m % MF_W_ROW_TILE) <= 64U);
        const uint32_t tile_rows = prefill64 ? 64U : MF_W_ROW_TILE;
        plan.tiled_m = ((m + tile_rows - 1U) / tile_rows) * tile_rows;
        if (w4) {
            if (allow_tail && plan.tiled_m != m) {
                const char *tail_name = prefill64 ? "gemm_wmma_w4a16_64x128_tail" : "gemm_wmma_w4a16_tail";
                const uint64_t tail_k = mf_kfd_bridge_get_kernel_object(tail_name);
                if (tail_k) {
                    name = tail_name;
                    plan.tail_safe = true;
                } else {
                    name = prefill64 ? (has_bias ? "gemm_wmma_w4a16_64x128_bias" : "gemm_wmma_w4a16_64x128")
                                     : (has_bias ? "gemm_wmma_w4a16_bias" : "gemm_wmma_w4a16");
                }
            } else if (prefill64) {
                name = has_bias ? "gemm_wmma_w4a16_64x128_bias" : "gemm_wmma_w4a16_64x128";
            } else {
                name = has_bias ? "gemm_wmma_w4a16_bias" : "gemm_wmma_w4a16";
            }
        } else {
            name = "gemm_wmma_w8a16";
        }
        plan.grid_x = (n / MF_W_ROW_TILE) * MF_W_GEMV_THREADS;
        plan.grid_y = plan.tiled_m / tile_rows;
        plan.grid_z = 1;
    } else {
        plan.split = mf_choose_split_k(n,k);
        /* Avoid CU starvation on narrow-N decode projections (e.g. N<=1024 -> 1 WG in X). */
        if (w4 && m <= 8U && n <= 1024U && k >= 2048U &&
            (k % (16U * MF_W_GROUP_SIZE)) == 0U && plan.split < 16U) {
            plan.split = 16U;
        }
        if (shared_rows) {
            static const char *const row_kernels[] = {
                "gemv_w4a16_rows5", "gemv_w4a16_rows6", "gemv_w4a16_rows7", "gemv_w4a16_rows8"
            };
            static const char *const small_row_kernels[] = {
                "gemv_w4a16_rows2", "gemv_w4a16_rows3", "gemv_w4a16_rows4_exact"
            };
            if (m <= 4U) name = small_row_kernels[m - 2U];
            else if (wide_rows) name = row_kernels[(m < 8U ? m : 8U) - 5U];
            else name = "gemv_w4a16_rows4";
        } else if (w4) name = fused_cast ? "gemv_w4a16_x4_lds_cast" : "gemv_w4a16_nibble_x4_split_k";
        else name = "gemv_w8a16_split_k";
        plan.grid_x = ((n / cols + MF_W_GEMV_THREADS - 1U) / MF_W_GEMV_THREADS) * MF_W_GEMV_THREADS;
        plan.grid_y = plan.split;
        const uint32_t rows = wide_rows ? 8U : 4U;
        plan.grid_z = shared_rows ? (m + rows - 1U) / rows : 1U;
    }
    if (!fused_cast && !(plan.cast = mf_kfd_bridge_get_kernel_object("cast_f32_to_f16"))) return NULL;
    plan.kernel = mf_kfd_bridge_get_kernel_object(name);
    if (!plan.kernel || mf_kfd_bridge_query_kernel_group_segment_size(name, &plan.kernel_lds)) return NULL;
    if (plan.split > 1U) {
        if ((has_bias || allow_tail) && (n & 3U) == 0U) {
            plan.reduce = mf_kfd_bridge_get_kernel_object("split_k_reduce_f4_2d");
            if (!plan.reduce || mf_kfd_bridge_query_kernel_group_segment_size("split_k_reduce_f4_2d", &plan.reduce_lds))
                return NULL;
            plan.reduce_2d = true;
            plan.reduce_x = ((n / 4U + MF_W_GEMV_THREADS - 1U) / MF_W_GEMV_THREADS) * MF_W_GEMV_THREADS;
        } else {
            plan.reduce = mf_kfd_bridge_get_kernel_object("split_k_reduce");
            if (!plan.reduce || mf_kfd_bridge_query_kernel_group_segment_size("split_k_reduce", &plan.reduce_lds))
                return NULL;
            const uint32_t elements = (shared_rows || wmma16) ? m * n : n;
            plan.reduce_x = ((elements / 4U + MF_W_GEMV_THREADS - 1U) / MF_W_GEMV_THREADS) * MF_W_GEMV_THREADS;
        }
    }
    *slot = plan;
    return slot;
}

bool mf_compute_matmul_fused(const mf_compute_matmul_request *request, mf_compute_matmul_result *result,
                             uint64_t version, uint64_t bias_va) {
    if (!request || !result || !request->weight || !request->m || !request->activation_va ||
        !request->output_va || !request->output_cpu) return false;
    const mf_compute_weight *weight = request->weight;
    const uint64_t generation = mf_kfd_bridge_generation();
    if (!generation || weight->generation != generation) return false;
    const uint32_t k = weight->k, n = weight->n, m = request->m;
    if (!k || k % 256U || !n || n % MF_W_ROW_TILE || n > 262144U ||
        m > UINT32_MAX - MF_W_ROW_TILE || m > (UINT32_MAX - 1023U) / k ||
        !weight->packed_va || !weight->scales_va ||
        request->output_row_stride != (size_t)n * sizeof(float)) return false;
    memset(result, 0, sizeof(*result));
    const bool graph_async = mf_queue_is_graph_async();
    /* Drain before touching or resizing scratch when outside a graph-chained region. */
    if (!graph_async && !mf_queue_flush()) return false;
    bind_scratch_generation(generation);
    static int wmma16_env_cached = -1;
    if (wmma16_env_cached < 0) {
        const char *w16 = getenv("MF_METAFLUX_W4_WMMA16");
        wmma16_env_cached = !w16 ? 2 : (strcmp(w16, "0") == 0 ? 0 : (strcmp(w16, "m9") == 0 ? 1 : 2));
    }
    /* Narrow 16x128 / 32x128 WMMA kernels handle M=8..32 in a single weight pass;
     * 64x128 split-K saturates CUs on M=33..64 (N<=4096) and starved narrow prefill
     * M=65..128 (N<=1024, e.g. K/V projections that otherwise launch only 4 WGs on 12 CUs). */
    const bool wmma64_narrow = weight->w4 && wmma16_env_cached != 0 && k >= 1024U && (
        (m > 32U && m <= 64U && n <= 4096U) ||
        (m > 64U && m <= 128U && (n <= 1024U || (n >= 2048U && n <= 4096U && k >= 8192U))));
    const bool wmma16 = wmma64_narrow ||
                        (weight->w4 && ((wmma16_env_cached == 1 && m >= 9U && m <= 32U) ||
                                        (wmma16_env_cached == 2 && m >= 8U && m <= 32U)));
    const bool shared_rows = weight->w4 && m > 1U && m < 32U && !wmma16;
    // Full tiles retain their qualified shapes. Narrow tails share weights across all live rows.
    const bool gate_up = n == 18944U && k == 3584U;
    const bool down = n == 3584U && k == 18944U;
    const bool small_ffn = (n == 8960U && k == 1536U) || (n == 1536U && k == 8960U);
    const bool attention_projection = (k == 3584U && (n == k || n == 512U)) ||
                                      (k == 1536U && (n == k || n == 256U));
    const bool wide_shape = (m >= 5U && m <= 7U) || ((m == 8U || m == 16U) &&
                             (gate_up || down || small_ffn || attention_projection));
    static int wide_env_cached = -1;
    if (wide_env_cached < 0) {
        const char *wm = getenv("MF_METAFLUX_W4_ROWS8");
        wide_env_cached = !wm ? 0 : (strcmp(wm, "1") == 0 ? 1 : (strcmp(wm, "m16") == 0 ? 2 : 0));
    }
    const bool wide_rows = shared_rows && wide_shape &&
        (wide_env_cached == 1 || (m == 16U && wide_env_cached == 2));
    const uint32_t m1_split = mf_choose_split_k(n, k);
    const bool lds_cast_fits = (k + m1_split - 1U) / m1_split <= 2368U;
    static int fused_env_cached = -1;
    if (fused_env_cached < 0) {
        const char *fm = getenv("MF_METAFLUX_W4_M1_FUSED_CAST");
        fused_env_cached = !fm ? 0 : (strcmp(fm, "1") == 0 ? 1 : (strcmp(fm, "gate-up") == 0 ? 2 : (strcmp(fm, "down") == 0 ? 3 : 0)));
    }
    const bool fused_cast = weight->w4 && m == 1U && lds_cast_fits &&
        (fused_env_cached == 1 || (gate_up && fused_env_cached == 2) || (down && fused_env_cached == 3));
    const bool batched = m >= MF_W_WMMA_MIN_M && !shared_rows && !wmma16;
    const bool has_bias = bias_va != 0U;
    const struct projection_plan *plan = prepare_projection(generation, m, n, k, weight->w4,
                                                            shared_rows, batched, wmma16, wide_rows, fused_cast,
                                                            has_bias, graph_async);
    if (!plan) return false;
    const uint32_t tiled_m = plan->tiled_m, split_k = plan->split;
    const uint32_t zero_rows = plan->tail_safe ? m :
        (batched && tiled_m == 64U && m < MF_W_ROW_TILE ? MF_W_ROW_TILE : tiled_m);
    const size_t activation_bytes = (size_t)zero_rows * k * sizeof(uint16_t);
    const bool same_input = version && version == g_saved_version &&
                            generation == g_saved_generation &&
                            request->activation_va == g_saved_source && m == g_saved_m && k == g_saved_k;
    const bool reuse = g_saved_cast_valid && g_a_capacity >= activation_bytes && same_input;
    if (!same_input || !graph_async) {
        g_saved_out_count = 0;
        g_partials_slot = 0;
    }
    g_saved_version = 0;
    g_saved_cast_valid = false;
    static int direct_cached = -1;
    if (direct_cached < 0) {
        const char *direct_env = getenv("MF_METAFLUX_DIRECT_OUT");
        direct_cached = (!direct_env || strcmp(direct_env, "0") != 0) ? 1 : 0;
    }
    static int route_trace_cached = -1;
    if (route_trace_cached < 0) {
        route_trace_cached = getenv("MF_REPO_ROUTE_TRACE") != NULL ? 1 : 0;
    }
    static int no_barrier_cached = -1;
    if (no_barrier_cached < 0) {
        const char *nb_env = getenv("MF_METAFLUX_SIBLING_CONCUR");
        no_barrier_cached = (!nb_env || strcmp(nb_env, "0") != 0) ? 1 : 0;
    }
    const bool direct_out = (direct_cached != 0) && request->output_va != request->activation_va &&
                            (shared_rows || wmma16 || (batched && (tiled_m == m || plan->tail_safe)));
    const uint32_t inter_flags = MF_BACKEND_LAUNCH_AGENT_COHERENCE;
    const bool need_post_bias = has_bias && !(weight->w4 && (batched || wmma16)) && (split_k == 1U);
    const size_t out_bytes = (size_t)m * n * sizeof(float);
    const size_t partials_bytes = ((size_t)split_k * n * m * sizeof(float) + 255ULL) & ~255ULL;
    /* Reserve 3 rotating partial slices when small so Q/K/V sibling split-K matmuls
     * can overlap without colliding in scratch. */
    const size_t partials_alloc = (split_k > 1U && partials_bytes <= (8ULL * 1024ULL * 1024ULL))
        ? (partials_bytes * 3ULL) : partials_bytes;
    /* Resolve kernels and allocate all resources before the first dispatch. */
    if ((!fused_cast && !mf_ensure_scratch(&g_a_cpu, &g_a_va, &g_a_capacity,
                                         activation_bytes)) ||
        ((batched || shared_rows || wmma16) && !direct_out &&
         !mf_ensure_scratch(&g_c_cpu, &g_c_va, &g_c_capacity, (size_t)tiled_m * n * sizeof(float))) ||
        (split_k > 1U && !mf_ensure_scratch(&g_partials_cpu, &g_partials_va, &g_partials_capacity,
                                           partials_alloc))) return false;
    bool sibling_disjoint = no_barrier_cached != 0 && graph_async && same_input &&
                            g_saved_out_count > 0U &&
                            (reuse || fused_cast) &&
                            (direct_out || !(batched || shared_rows || wmma16)) &&
                            (split_k == 1U || partials_bytes * 3ULL <= g_partials_capacity);
    if (sibling_disjoint) {
        for (uint32_t si = 0; si < g_saved_out_count; ++si) {
            if (!(request->output_va + out_bytes <= g_saved_out_va[si] ||
                  g_saved_out_va[si] + g_saved_out_bytes[si] <= request->output_va)) {
                sibling_disjoint = false;
                break;
            }
        }
    }
    const uint32_t sibling_flag = sibling_disjoint ? MF_BACKEND_LAUNCH_NO_BARRIER : 0U;
    if (sibling_disjoint && split_k > 1U) {
        g_partials_slot = (g_partials_slot + 1U) % 3U;
    } else {
        g_partials_slot = 0U;
    }
    const uint64_t active_partials_va = g_partials_va + (uint64_t)g_partials_slot * (uint64_t)partials_bytes;
    /* W4 kernels bounds-check actual rows; legacy W8 WMMA still requires zero-filled tail rows. */
    if (zero_rows > m) {
        if (!mf_queue_flush()) return false;
        memset((uint16_t *)g_a_cpu + (size_t)m * k, 0, (size_t)(zero_rows - m) * k * sizeof(uint16_t));
    }
    const uint32_t tail_flags = (graph_async && (direct_out || !(batched || shared_rows || wmma16)))
        ? MF_BACKEND_LAUNCH_AGENT_COHERENCE : 0U;
    const uint32_t matmul_tail_flags = need_post_bias ? inter_flags : tail_flags;
    const double started = mf_now();
    struct mf_cast_args { uint64_t dst, src; uint32_t n, pad; };
    struct mf_cast_args cast_args = {g_a_va, request->activation_va, m * k, 0};
    const uint32_t cast_groups = (m * k + 1023U) / 1024U;
    bool ok = fused_cast || reuse || mf_queue_enqueue_flags(plan->cast, &cast_args, sizeof(cast_args), cast_groups * 256U,
                                            1U, 1U, 256U, 1U, 1U, 0U, inter_flags);
    const uint64_t out_dst_va = direct_out ? request->output_va : g_c_va;
    if (ok && wmma16) {
        struct {
            uint64_t c, a, b, scales, bias;
            uint32_t m, n, k, group, split, pad;
        } args = {split_k > 1U ? active_partials_va : out_dst_va, g_a_va,
                  weight->packed_va, weight->scales_va, split_k == 1U ? bias_va : 0ULL,
                  m, n, k, MF_W_GROUP_SIZE, split_k, 0};
        ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x, plan->grid_y, plan->grid_z,
                                    plan->wg_threads, 1U, 1U, plan->kernel_lds,
                                    (split_k > 1U ? inter_flags : matmul_tail_flags) | sibling_flag);
        if (ok && split_k > 1U) {
            if (plan->reduce_2d) {
                struct mf_reduce_f4_args r = {out_dst_va, active_partials_va, bias_va, m, n, split_k, 0};
                ok = mf_queue_enqueue_flags(plan->reduce, &r, sizeof(r), plan->reduce_x, m, 1U,
                                            MF_W_GEMV_THREADS, 1U, 1U, plan->reduce_lds, tail_flags);
            } else {
                struct mf_reduce_args reduction = {out_dst_va, active_partials_va, bias_va, m * n, n, split_k, has_bias ? 1U : 0U};
                ok = mf_queue_enqueue_flags(plan->reduce, &reduction, sizeof(reduction), plan->reduce_x, 1U, 1U,
                                            MF_W_GEMV_THREADS, 1U, 1U, plan->reduce_lds, tail_flags);
            }
        }
    } else if (ok && batched) {
        if (plan->tail_safe || (has_bias && weight->w4)) {
            struct mf_wmma_bias_args args = {out_dst_va,
                g_a_va, weight->packed_va, weight->scales_va, bias_va,
                plan->tail_safe ? m : tiled_m, n, k, MF_W_GROUP_SIZE};
            ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x,
                                 plan->grid_y, plan->grid_z, MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, tail_flags | sibling_flag);
        } else {
            struct mf_wmma_args args = {out_dst_va,
                g_a_va, weight->packed_va, weight->scales_va, tiled_m, n, k, MF_W_GROUP_SIZE};
            ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x,
                                 plan->grid_y, plan->grid_z, MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, matmul_tail_flags | sibling_flag);
        }
    } else if (ok && shared_rows) {
        /* A weight vector serves one activation-row group. Partials use
         * [split][row][column], so the existing reducer handles all rows. */
        struct {
            uint64_t out,a,b,scales;
            uint32_t n,k,split,group,m,pad;
        } args={split_k>1U ? active_partials_va : out_dst_va,g_a_va,
            weight->packed_va,weight->scales_va,n,k,split_k,MF_W_GROUP_SIZE,m,0};
        ok=mf_queue_enqueue_flags(plan->kernel,&args,sizeof(args),plan->grid_x,plan->grid_y,plan->grid_z,
            MF_W_GEMV_THREADS,1U,1U,plan->kernel_lds, (split_k>1U ? inter_flags : matmul_tail_flags) | sibling_flag);
        if (ok && wide_rows && route_trace_cached)
            fprintf(stderr, "MF_ROWS8_DISPATCH m=%u n=%u k=%u\n", m, n, k);
        if (ok && split_k>1U) {
            if (plan->reduce_2d) {
                struct mf_reduce_f4_args r={out_dst_va,active_partials_va,bias_va,m,n,split_k,0};
                ok=mf_queue_enqueue_flags(plan->reduce,&r,sizeof(r),plan->reduce_x,m,1U,
                    MF_W_GEMV_THREADS,1U,1U,plan->reduce_lds, tail_flags);
            } else {
                struct mf_reduce_args reduction={out_dst_va,active_partials_va,bias_va,m*n,n,split_k,has_bias ? 1U : 0U};
                ok=mf_queue_enqueue_flags(plan->reduce,&reduction,sizeof(reduction),plan->reduce_x,1U,1U,
                    MF_W_GEMV_THREADS,1U,1U,plan->reduce_lds, tail_flags);
            }
        }
    } else if (ok) {
        for (uint32_t r = 0; r < m && ok; ++r) {
            const uint64_t row_out = request->output_va + (uint64_t)r * n * sizeof(float);
            const uint64_t row_partials = split_k > 1U
                ? active_partials_va + (uint64_t)r * split_k * n * sizeof(float) : row_out;
            const uint64_t activation = fused_cast ? request->activation_va :
                g_a_va + (uint64_t)r * k * sizeof(uint16_t);
            const bool is_last_row = (r + 1U == m);
            struct mf_gemv_args args = {row_partials, activation,
                weight->packed_va, weight->scales_va, n, k, split_k, MF_W_GROUP_SIZE};
            ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x, plan->grid_y, plan->grid_z,
                                 MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds,
                                 ((split_k > 1U || !is_last_row) ? inter_flags : matmul_tail_flags) |
                                 (r == 0U ? sibling_flag : 0U));
            if (ok && fused_cast && route_trace_cached)
                fprintf(stderr, "MF_M1_FUSED_CAST n=%u k=%u\n", n, k);
            if (ok && split_k > 1U) {
                if (plan->reduce_2d) {
                    struct mf_reduce_f4_args red = {row_out, row_partials, bias_va, 1U, n, split_k, 0};
                    ok = mf_queue_enqueue_flags(plan->reduce, &red, sizeof(red), plan->reduce_x, 1U, 1U,
                                         MF_W_GEMV_THREADS, 1U, 1U, plan->reduce_lds,
                                         is_last_row ? tail_flags : inter_flags);
                } else {
                    struct mf_reduce_args reduction = {row_out, row_partials, bias_va, n, n, split_k, has_bias ? 1U : 0U};
                    ok = mf_queue_enqueue_flags(plan->reduce, &reduction, sizeof(reduction), plan->reduce_x, 1U, 1U,
                                         MF_W_GEMV_THREADS, 1U, 1U, plan->reduce_lds,
                                         is_last_row ? tail_flags : inter_flags);
                }
            }
        }
    }
    if (ok && need_post_bias) {
        const uint64_t v4 = mf_kfd_bridge_get_kernel_object("binary_row_f32_v4");
        if (v4 && (n & 3U) == 0U && ((out_dst_va | bias_va) & 15ULL) == 0ULL) {
            const uint32_t bn4 = n >> 2;
            struct { uint64_t c, a, b; uint32_t bn4, rows, multiply, pad; } bargs = {
                out_dst_va, out_dst_va, bias_va, bn4, m, 0U, 0U};
            ok = mf_queue_enqueue_flags(v4, &bargs, sizeof(bargs), ((bn4 + 255U) / 256U) * 256U, m, 1U,
                                        256U, 1U, 1U, 0U, tail_flags);
        } else {
            const uint64_t br = mf_kfd_bridge_get_kernel_object("binary_row_f32");
            struct { uint64_t c, a, b; uint32_t total, bn, multiply, pad; } bargs = {
                out_dst_va, out_dst_va, bias_va, m * n, n, 0U, 0U};
            ok = br && mf_queue_enqueue_flags(br, &bargs, sizeof(bargs), ((m * n + 255U) / 256U) * 256U, 1U, 1U,
                                              256U, 1U, 1U, 0U, tail_flags);
        }
    }
    const bool need_host_copy = (batched || shared_rows || wmma16) && !direct_out;
    const bool drained = (!ok || need_host_copy || !graph_async) ? mf_queue_flush() : true;
    if (!ok || !drained) return false;
    if (need_host_copy) {
        const uint64_t copy_started = mf_repo_measurement_start();
        memcpy(request->output_cpu, g_c_cpu, (size_t)m * n * sizeof(float));
        mf_repo_measurement_transfer(copy_started);
    }
    if (version) {
        g_saved_version=version; g_saved_generation=generation; g_saved_source=request->activation_va;
        g_saved_m=m; g_saved_k=k; g_saved_cast_valid=!fused_cast;
        if (graph_async && g_saved_out_count < 4U) {
            g_saved_out_va[g_saved_out_count] = request->output_va;
            g_saved_out_bytes[g_saved_out_count] = out_bytes;
            ++g_saved_out_count;
        }
    }
    result->batched = batched || wmma16;
    /* Historical field name: host elapsed time, including cast and final wait. */
    result->gpu_seconds = mf_now() - started;
    return true;
}

bool mf_compute_ffn_swiglu(const mf_compute_ffn_swiglu_request *request, mf_compute_matmul_result *result) {
    if (!request || !result || !request->gate_weight || !request->up_weight ||
        !request->m || !request->activation_va || !request->output_va) return false;
    const bool graph_async = mf_queue_is_graph_async();
    if (!graph_async) return false;
    const mf_compute_weight *wg = request->gate_weight;
    const mf_compute_weight *wu = request->up_weight;
    const uint64_t generation = mf_kfd_bridge_generation();
    if (!generation || wg->generation != generation || wu->generation != generation ||
        !wg->w4 || !wu->w4 || wg->k != wu->k || wg->n != wu->n) return false;
    const uint32_t m = request->m, n = wg->n, k = wg->k;
    if (!k || k % 256U || !n || n % MF_W_ROW_TILE || n > 262144U ||
        m > UINT32_MAX - MF_W_ROW_TILE || m > (UINT32_MAX - 1023U) / k ||
        !wg->packed_va || !wg->scales_va || !wu->packed_va || !wu->scales_va) return false;
    memset(result, 0, sizeof(*result));
    bind_scratch_generation(generation);

    static _Thread_local uint64_t ffn_kgen;
    static _Thread_local uint64_t k_ffn_64, k_ffn_32, k_ffn_16, k_red_f16, k_red_f32, k_cast;
    static _Thread_local uint32_t lds_ffn_64, lds_ffn_32, lds_ffn_16;
    if (ffn_kgen != generation) {
        ffn_kgen = generation;
        k_ffn_64 = mf_kfd_bridge_get_kernel_object("gemm_wmma_w4a16_64x128_gate_up_swiglu_f16");
        lds_ffn_64 = k_ffn_64 ? mf_kfd_bridge_get_kernel_group_segment_size("gemm_wmma_w4a16_64x128_gate_up_swiglu_f16") : 0U;
        k_ffn_32 = mf_kfd_bridge_get_kernel_object("gemm_wmma_w4a16_32x128_gate_up_swiglu_f16");
        lds_ffn_32 = k_ffn_32 ? mf_kfd_bridge_get_kernel_group_segment_size("gemm_wmma_w4a16_32x128_gate_up_swiglu_f16") : 0U;
        k_ffn_16 = mf_kfd_bridge_get_kernel_object("gemm_wmma_w4a16_16x128_gate_up_swiglu_f16");
        lds_ffn_16 = k_ffn_16 ? mf_kfd_bridge_get_kernel_group_segment_size("gemm_wmma_w4a16_16x128_gate_up_swiglu_f16") : 0U;
        k_red_f16 = mf_kfd_bridge_get_kernel_object("split_k_reduce_swiglu_f16");
        k_red_f32 = mf_kfd_bridge_get_kernel_object("split_k_reduce_swiglu_f32");
        k_cast = mf_kfd_bridge_get_kernel_object("cast_f32_to_f16");
    }

    const bool out_f16 = request->output_f16 != 0U;
    const size_t activation_bytes = (size_t)m * (size_t)k * sizeof(uint16_t);
    const size_t out_f16_bytes = (size_t)m * (size_t)n * sizeof(uint16_t);
    const bool same_input = request->input_version && request->input_version == g_saved_version &&
                            generation == g_saved_generation &&
                            request->activation_va == g_saved_source && m == g_saved_m && k == g_saved_k;
    const bool reuse = g_saved_cast_valid && g_a_capacity >= activation_bytes && same_input;
    const uint32_t inter_flags = MF_BACKEND_LAUNCH_AGENT_COHERENCE;
    const double started = mf_now();

    /* Mode A (Short Prefill 33 <= M <= 64): dual-LDS 64x128 fused Gate+Up+SwiGLU -> F16 (2 barriers/tile).
     * M > 64 keeps 128x128 GEMM's 2x higher compute-to-dequant ratio.
     * Mode B (Medium batch M = 8..32, wide N >= 6144): single-pass dual-lds_b 16x128 / 32x128 fused kernel. */
    static int ffn_wmma16_m8 = -1;
    if (ffn_wmma16_m8 < 0) {
        const char *e16 = getenv("MF_METAFLUX_FFN_WMMA16_M8");
        ffn_wmma16_m8 = (!e16 || strcmp(e16, "0") != 0) ? 1 : 0;
    }
    static int ffn_wmma64_max_m = -1;
    if (ffn_wmma64_max_m < 0) {
        const char *em = getenv("MF_METAFLUX_FFN_WMMA64_MAX_M");
        ffn_wmma64_max_m = em ? atoi(em) : 128;
    }
    const bool use_wmma64 = out_f16 && m > 32U && m <= (uint32_t)ffn_wmma64_max_m && k_ffn_64 != 0ULL;
    const bool use_wmma32 = out_f16 && !use_wmma64 &&
                            m > 16U && m <= 32U && (n / 128U) >= 48U && k_ffn_32 != 0ULL;
    const bool use_wmma16 = out_f16 && !use_wmma64 && !use_wmma32 &&
                            m >= (ffn_wmma16_m8 != 0 ? 8U : 9U) && m <= 32U &&
                            (n / 128U) >= 48U && k_ffn_16 != 0ULL;
    if (use_wmma64 || use_wmma32 || use_wmma16) {
        if ((!reuse && (!k_cast || !mf_ensure_scratch(&g_a_cpu, &g_a_va, &g_a_capacity, activation_bytes))) ||
            !mf_ensure_scratch(&g_a_alt_cpu, &g_a_alt_va, &g_a_alt_capacity, out_f16_bytes)) {
            return false;
        }
        bool ok = true;
        if (!reuse) {
            struct mf_cast_args { uint64_t dst, src; uint32_t n, pad; } cast_args = {g_a_va, request->activation_va, m * k, 0};
            const uint32_t cast_groups = (m * k + 1023U) / 1024U;
            ok = mf_queue_enqueue_flags(k_cast, &cast_args, sizeof(cast_args), cast_groups * 256U,
                                        1U, 1U, 256U, 1U, 1U, 0U, inter_flags);
        }
        if (ok) {
            struct {
                uint64_t c_f16, a, b_gate, s_gate, b_up, s_up;
                uint32_t m, n, k, group;
            } fargs = {g_a_alt_va, g_a_va, wg->packed_va, wg->scales_va, wu->packed_va, wu->scales_va,
                       m, n, k, MF_W_GROUP_SIZE};
            const uint32_t gx = (n / 128U) * 256U;
            const uint32_t gy = use_wmma64 ? ((m + 63U) / 64U)
                              : (use_wmma32 ? ((m + 31U) / 32U) : ((m + 15U) / 16U));
            const uint64_t fk = use_wmma64 ? k_ffn_64 : (use_wmma32 ? k_ffn_32 : k_ffn_16);
            const uint32_t flds = use_wmma64 ? lds_ffn_64 : (use_wmma32 ? lds_ffn_32 : lds_ffn_16);
            ok = mf_queue_enqueue_flags(fk, &fargs, sizeof(fargs),
                                        gx, gy, 1U, 256U, 1U, 1U, flds, inter_flags);
        }
        if (!ok) return false;
        void *tmp_cpu = g_a_cpu; g_a_cpu = g_a_alt_cpu; g_a_alt_cpu = tmp_cpu;
        uint64_t tmp_va = g_a_va; g_a_va = g_a_alt_va; g_a_alt_va = tmp_va;
        size_t tmp_cap = g_a_capacity; g_a_capacity = g_a_alt_capacity; g_a_alt_capacity = tmp_cap;
        g_saved_version = request->output_version;
        g_saved_generation = generation;
        g_saved_source = request->output_va;
        g_saved_m = m;
        g_saved_k = n;
        g_saved_cast_valid = (request->output_version != 0ULL);
        g_saved_out_count = 0;
        g_partials_slot = 0;
        result->batched = true;
        result->gpu_seconds = mf_now() - started;
        return true;
    }

    /* Mode C (Small batch M = 1..8): concurrent Gate + Up split-K GEMV -> single fused SwiGLU reduce. */
    if (m > 8U) return false;
    const uint64_t red_kernel = out_f16 ? k_red_f16 : k_red_f32;
    if (!red_kernel) return false;
    const bool shared_rows = (m > 1U);
    const bool gate_up = (n == 18944U && k == 3584U);
    const bool small_ffn = (n == 8960U && k == 1536U);
    const bool wide_shape = (m >= 5U && m <= 7U) || (m == 8U && (gate_up || small_ffn));
    static int wide_env_cached = -1;
    if (wide_env_cached < 0) {
        const char *wm = getenv("MF_METAFLUX_W4_ROWS8");
        wide_env_cached = !wm ? 0 : (strcmp(wm, "1") == 0 ? 1 : 0);
    }
    const bool wide_rows = shared_rows && wide_shape && (wide_env_cached == 1);
    const uint32_t m1_split = mf_choose_split_k(n, k);
    const bool lds_cast_fits = (k + m1_split - 1U) / m1_split <= 2368U;
    static int fused_env_cached = -1;
    if (fused_env_cached < 0) {
        const char *fm = getenv("MF_METAFLUX_W4_M1_FUSED_CAST");
        fused_env_cached = !fm ? 0 : (strcmp(fm, "1") == 0 ? 1 : (strcmp(fm, "gate-up") == 0 ? 2 : 0));
    }
    const bool fused_cast = (m == 1U) && lds_cast_fits &&
        (fused_env_cached == 1 || (gate_up && fused_env_cached == 2));
    const struct projection_plan *plan = prepare_projection(generation, m, n, k, true,
                                                            shared_rows, false, false, wide_rows, fused_cast,
                                                            false, graph_async);
    if (!plan || plan->split <= 1U) return false;
    const uint32_t split_k = plan->split;
    const size_t partials_bytes = ((size_t)split_k * (size_t)m * (size_t)n * sizeof(float) + 255ULL) & ~255ULL;
    if ((!fused_cast && !reuse && !mf_ensure_scratch(&g_a_cpu, &g_a_va, &g_a_capacity, activation_bytes)) ||
        !mf_ensure_scratch(&g_partials_cpu, &g_partials_va, &g_partials_capacity, partials_bytes * 2ULL) ||
        (out_f16 && !mf_ensure_scratch(&g_a_alt_cpu, &g_a_alt_va, &g_a_alt_capacity, out_f16_bytes))) {
        return false;
    }
    const uint64_t p_gate = g_partials_va;
    const uint64_t p_up = g_partials_va + partials_bytes;
    bool ok = true;
    if (!fused_cast && !reuse) {
        struct mf_cast_args { uint64_t dst, src; uint32_t n, pad; } cast_args = {g_a_va, request->activation_va, m * k, 0};
        const uint32_t cast_groups = (m * k + 1023U) / 1024U;
        ok = mf_queue_enqueue_flags(plan->cast, &cast_args, sizeof(cast_args), cast_groups * 256U,
                                    1U, 1U, 256U, 1U, 1U, 0U, inter_flags);
    }
    if (ok && shared_rows) {
        struct { uint64_t out, a, b, scales; uint32_t n, k, split, group, m, pad; } ag = {
            p_gate, g_a_va, wg->packed_va, wg->scales_va, n, k, split_k, MF_W_GROUP_SIZE, m, 0};
        struct { uint64_t out, a, b, scales; uint32_t n, k, split, group, m, pad; } au = {
            p_up, g_a_va, wu->packed_va, wu->scales_va, n, k, split_k, MF_W_GROUP_SIZE, m, 0};
        ok = mf_queue_enqueue_flags(plan->kernel, &ag, sizeof(ag), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, inter_flags) &&
             mf_queue_enqueue_flags(plan->kernel, &au, sizeof(au), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds,
                                    inter_flags | MF_BACKEND_LAUNCH_NO_BARRIER);
    } else if (ok) {
        const uint64_t act = fused_cast ? request->activation_va : g_a_va;
        struct mf_gemv_args ag = {p_gate, act, wg->packed_va, wg->scales_va, n, k, split_k, MF_W_GROUP_SIZE};
        struct mf_gemv_args au = {p_up, act, wu->packed_va, wu->scales_va, n, k, split_k, MF_W_GROUP_SIZE};
        ok = mf_queue_enqueue_flags(plan->kernel, &ag, sizeof(ag), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, inter_flags) &&
             mf_queue_enqueue_flags(plan->kernel, &au, sizeof(au), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds,
                                    inter_flags | MF_BACKEND_LAUNCH_NO_BARRIER);
    }
    if (ok) {
        struct { uint64_t c, p_gate, p_up; uint32_t m, n, split_k, pad; } rargs = {
            out_f16 ? g_a_alt_va : request->output_va, p_gate, p_up, m, n, split_k, 0U};
        const uint32_t rx = ((n / 4U + MF_W_GEMV_THREADS - 1U) / MF_W_GEMV_THREADS) * MF_W_GEMV_THREADS;
        ok = mf_queue_enqueue_flags(red_kernel, &rargs, sizeof(rargs), rx, m, 1U,
                                    MF_W_GEMV_THREADS, 1U, 1U, 0U, inter_flags);
    }
    if (!ok) return false;
    if (out_f16) {
        void *tmp_cpu = g_a_cpu; g_a_cpu = g_a_alt_cpu; g_a_alt_cpu = tmp_cpu;
        uint64_t tmp_va = g_a_va; g_a_va = g_a_alt_va; g_a_alt_va = tmp_va;
        size_t tmp_cap = g_a_capacity; g_a_capacity = g_a_alt_capacity; g_a_alt_capacity = tmp_cap;
        g_saved_version = request->output_version;
        g_saved_generation = generation;
        g_saved_source = request->output_va;
        g_saved_m = m;
        g_saved_k = n;
        g_saved_cast_valid = (request->output_version != 0ULL);
    } else {
        g_saved_version = 0;
        g_saved_cast_valid = false;
    }
    g_saved_out_count = 0;
    g_partials_slot = 0;
    result->batched = false;
    result->gpu_seconds = mf_now() - started;
    return true;
}

bool mf_compute_matmul_residual_norm(const mf_compute_matmul_residual_norm_request *req,
                                     mf_compute_matmul_result *result) {
    if (!req || !result || !req->request.weight || !req->request.m ||
        !req->request.activation_va || !req->residual_in || !req->residual_out ||
        !isfinite(req->eps) || req->eps < 0.0f) return false;
    const bool graph_async = mf_queue_is_graph_async();
    if (!graph_async) return false;
    const mf_compute_weight *weight = req->request.weight;
    const uint64_t generation = mf_kfd_bridge_generation();
    if (!generation || weight->generation != generation || !weight->w4) return false;
    const uint32_t k = weight->k, n = weight->n, m = req->request.m;
    const bool out_f16 = req->output_f16 != 0U;
    if (!k || k % 256U || !n || n % MF_W_ROW_TILE || n > 4096U || (n & 3U) != 0U ||
        m > 64U || m > (UINT32_MAX - 1023U) / k ||
        !weight->packed_va || !weight->scales_va || (!out_f16 && !req->norm_out)) return false;
    if (((req->residual_in | req->residual_out | req->gamma | (out_f16 ? 0ULL : req->norm_out)) & 15ULL) != 0ULL)
        return false;
    memset(result, 0, sizeof(*result));
    bind_scratch_generation(generation);

    static _Thread_local uint64_t mrn_kgen;
    static _Thread_local uint64_t k_red_rn_f16, k_red_rn_f32;
    static _Thread_local uint32_t lds_red_rn_f16, lds_red_rn_f32;
    if (mrn_kgen != generation) {
        mrn_kgen = generation;
        k_red_rn_f16 = mf_kfd_bridge_get_kernel_object("split_k_reduce_residual_rmsnorm_f16");
        lds_red_rn_f16 = k_red_rn_f16 ? mf_kfd_bridge_get_kernel_group_segment_size("split_k_reduce_residual_rmsnorm_f16") : 0U;
        k_red_rn_f32 = mf_kfd_bridge_get_kernel_object("split_k_reduce_residual_rmsnorm_f32");
        lds_red_rn_f32 = k_red_rn_f32 ? mf_kfd_bridge_get_kernel_group_segment_size("split_k_reduce_residual_rmsnorm_f32") : 0U;
    }
    const uint64_t red_kernel = out_f16 ? k_red_rn_f16 : k_red_rn_f32;
    const uint32_t red_lds = out_f16 ? lds_red_rn_f16 : lds_red_rn_f32;
    if (!red_kernel) return false;

    static int wmma16_env_cached = -1;
    if (wmma16_env_cached < 0) {
        const char *w16 = getenv("MF_METAFLUX_W4_WMMA16");
        wmma16_env_cached = !w16 ? 2 : (strcmp(w16, "0") == 0 ? 0 : (strcmp(w16, "m9") == 0 ? 1 : 2));
    }
    const bool wmma16 = (wmma16_env_cached == 1 && m >= 9U) || (wmma16_env_cached == 2 && m >= 8U);
    const bool shared_rows = m > 1U && !wmma16;
    const bool down = (n == 3584U && k == 18944U);
    const bool small_ffn = (n == 1536U && k == 8960U);
    const bool attention_projection = (k == 3584U && n == 3584U) || (k == 1536U && n == 1536U);
    const bool wide_shape = (m >= 5U && m <= 7U) || ((m == 8U || m == 16U) && (down || small_ffn || attention_projection));
    static int wide_env_cached = -1;
    if (wide_env_cached < 0) {
        const char *wm = getenv("MF_METAFLUX_W4_ROWS8");
        wide_env_cached = !wm ? 0 : (strcmp(wm, "1") == 0 ? 1 : (strcmp(wm, "m16") == 0 ? 2 : 0));
    }
    const bool wide_rows = shared_rows && wide_shape && (wide_env_cached == 1 || (m == 16U && wide_env_cached == 2));
    const uint32_t m1_split = mf_choose_split_k(n, k);
    const bool lds_cast_fits = (k + m1_split - 1U) / m1_split <= 2368U;
    static int fused_env_cached = -1;
    if (fused_env_cached < 0) {
        const char *fm = getenv("MF_METAFLUX_W4_M1_FUSED_CAST");
        fused_env_cached = !fm ? 0 : (strcmp(fm, "1") == 0 ? 1 : (strcmp(fm, "down") == 0 ? 3 : 0));
    }
    const bool fused_cast = (m == 1U) && lds_cast_fits &&
        (fused_env_cached == 1 || (down && fused_env_cached == 3));
    const struct projection_plan *plan = prepare_projection(generation, m, n, k, true,
                                                            shared_rows, false, wmma16, wide_rows, fused_cast,
                                                            false, graph_async);
    if (!plan || plan->split <= 1U) return false;
    const uint32_t split_k = plan->split;
    const size_t activation_bytes = (size_t)m * (size_t)k * sizeof(uint16_t);
    const size_t out_f16_bytes = (size_t)m * (size_t)n * sizeof(uint16_t);
    const size_t need_a_bytes = (out_f16 && out_f16_bytes > activation_bytes) ? out_f16_bytes : activation_bytes;
    const size_t partials_bytes = ((size_t)split_k * (size_t)m * (size_t)n * sizeof(float) + 255ULL) & ~255ULL;
    const bool same_input = req->input_version && req->input_version == g_saved_version &&
                            generation == g_saved_generation &&
                            req->request.activation_va == g_saved_source && m == g_saved_m && k == g_saved_k;
    const bool reuse = g_saved_cast_valid && g_a_capacity >= need_a_bytes && same_input;
    if (((!fused_cast || out_f16) && !mf_ensure_scratch(&g_a_cpu, &g_a_va, &g_a_capacity, need_a_bytes)) ||
        !mf_ensure_scratch(&g_partials_cpu, &g_partials_va, &g_partials_capacity, partials_bytes)) {
        return false;
    }
    const uint32_t inter_flags = MF_BACKEND_LAUNCH_AGENT_COHERENCE;
    const double started = mf_now();
    bool ok = true;
    if (!fused_cast && !reuse) {
        struct mf_cast_args { uint64_t dst, src; uint32_t n, pad; } cast_args = {g_a_va, req->request.activation_va, m * k, 0};
        const uint32_t cast_groups = (m * k + 1023U) / 1024U;
        ok = mf_queue_enqueue_flags(plan->cast, &cast_args, sizeof(cast_args), cast_groups * 256U,
                                    1U, 1U, 256U, 1U, 1U, 0U, inter_flags);
    }
    if (ok && wmma16) {
        struct {
            uint64_t c, a, b, scales, bias;
            uint32_t m, n, k, group, split, pad;
        } args = {g_partials_va, g_a_va, weight->packed_va, weight->scales_va, 0ULL,
                  m, n, k, MF_W_GROUP_SIZE, split_k, 0};
        ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, inter_flags);
    } else if (ok && shared_rows) {
        struct {
            uint64_t out, a, b, scales;
            uint32_t n, k, split, group, m, pad;
        } args = {g_partials_va, g_a_va, weight->packed_va, weight->scales_va,
                  n, k, split_k, MF_W_GROUP_SIZE, m, 0};
        ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, inter_flags);
    } else if (ok) {
        const uint64_t act = fused_cast ? req->request.activation_va : g_a_va;
        struct mf_gemv_args args = {g_partials_va, act, weight->packed_va, weight->scales_va,
                                    n, k, split_k, MF_W_GROUP_SIZE};
        ok = mf_queue_enqueue_flags(plan->kernel, &args, sizeof(args), plan->grid_x, plan->grid_y, plan->grid_z,
                                    MF_W_GEMV_THREADS, 1U, 1U, plan->kernel_lds, inter_flags);
    }
    if (ok) {
        struct {
            uint64_t y_out, res_out, c_partial, res_in, gamma;
            uint32_t m, n, split_k;
            float eps;
        } rargs = {
            out_f16 ? g_a_va : req->norm_out, req->residual_out, g_partials_va,
            req->residual_in, req->gamma, m, n, split_k, req->eps
        };
        ok = mf_queue_enqueue_flags(red_kernel, &rargs, sizeof(rargs), 256U, m, 1U,
                                    256U, 1U, 1U, red_lds, inter_flags);
    }
    if (!ok) return false;
    if (out_f16) {
        g_saved_version = req->output_version;
        g_saved_generation = generation;
        g_saved_source = req->norm_out;
        g_saved_m = m;
        g_saved_k = n;
        g_saved_cast_valid = (req->output_version != 0ULL);
    } else {
        g_saved_version = 0;
        g_saved_cast_valid = false;
    }
    g_saved_out_count = 0;
    g_partials_slot = 0;
    result->batched = wmma16;
    result->gpu_seconds = mf_now() - started;
    return true;
}

const void * mf_compute_activation_scratch(size_t * out_capacity) {
    if (out_capacity != NULL) {
        *out_capacity = g_a_capacity;
    }
    return g_a_cpu;
}

uint64_t mf_compute_activation_scratch_va(void) {
    return g_a_va;
}
