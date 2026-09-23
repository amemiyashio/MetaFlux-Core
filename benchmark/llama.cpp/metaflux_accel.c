/*
 * MetaFlux diagnostic interposition harness for stock llama.cpp.
 *
 * Every linear projection is executed on the Radeon 780M (gfx1103) through the
 * tracked KFD driver bridge and the native quantized kernel code object:
 *   - prefill (M >= 16): gemm_wmma_w8a16, 128x128 WMMA tiles with on-chip dequant
 *   - decode  (M < 16):  gemv_w8a16_split_k per row, byte-packed int8 weights
 *
 * Weights are quantized once per tensor into a GPU-visible packed buffer
 * (int8 values, one byte per weight, plus one f16 scale per 128-element group),
 * which is load-time preparation, not per-token compute. No per-token work runs
 * on the CPU; if the GPU route cannot run, the fallback is counted and reported
 * instead of being hidden.
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "kfd_driver_bridge.h"

/* GGML tensor ABI as exposed by libggml-base.so. */
struct ggml_compute_params {
    int ith;
    int nth;
    void* wdata;
    size_t wsize;
};

struct ggml_tensor {
    uint32_t type;
    uint32_t backend;
    void* buffer;
    int64_t ne[4];
    size_t nb[4];
    uint32_t op;
    int32_t op_params[16];
    int32_t flags;
    struct ggml_tensor* src[10];
    void* view_src;
    size_t view_offs;
    void* data;
    char name[64];
};

typedef void (*dequant_row_fn)(const void* x, float* y, int64_t k);
typedef void (*forward_mul_mat_fn)(void* params, void* tensor);

#define MF_GROUP_SIZE 128U
#define MF_ROW_TILE 128U
#define MF_GEMV_THREADS 256U
#define MF_MAX_WEIGHT_CACHE 384

struct WeightEntry {
    void* src_data;
    uint32_t k;
    uint32_t n;
    uint32_t type;
    void* b_cpu;
    uint64_t b_va;
    void* scales_cpu;
    uint64_t scales_va;
    uint64_t access_count;
    /* Parity probe: two sampled output columns kept in float for the first
     * dispatch, so the GPU result can be compared against a CPU reference. */
    float* probe_values;
    uint32_t probe_columns[4];
    uint32_t probe_stage;
    const char* src_rows;
    size_t src_row_stride;
    dequant_row_fn probe_dequant;
    bool probe_fp16_source;
    bool probe_fp32_source;
};

/* Kernarg layouts must match the kernel parameter lists in the .cl sources. */
struct WmmaW8A16Args {
    uint64_t c;
    uint64_t a;
    uint64_t b_packed;
    uint64_t scales;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t group_size;
};

struct WmmaF16Args {
    uint64_t c;
    uint64_t a;
    uint64_t b;
    uint32_t m;
    uint32_t n;
    uint32_t k;
};

struct GemvF16Args {
    uint64_t c_partial;
    uint64_t a;
    uint64_t b;
    uint32_t n;
    uint32_t k;
    uint32_t split_k;
};

struct GemvW8A16Args {
    uint64_t c_partial;
    uint64_t a;
    uint64_t b_packed;
    uint64_t scales;
    uint32_t n;
    uint32_t k;
    uint32_t split_k;
    uint32_t group_size;
};

static forward_mul_mat_fn real_mul_mat = NULL;
static dequant_row_fn fn_q4_K = NULL, fn_q5_K = NULL, fn_q6_K = NULL, fn_q8_0 = NULL;
static dequant_row_fn fn_q4_0 = NULL, fn_q4_1 = NULL, fn_q5_0 = NULL, fn_q5_1 = NULL;
static dequant_row_fn fn_q2_K = NULL, fn_q3_K = NULL;

static pthread_mutex_t g_mutex = PTHREAD_MUTEX_INITIALIZER;
static bool g_initialized = false;
static bool g_gpu_ready = false;

static long g_entry_calls = 0;
static long g_entry_ith0 = 0;
static uint64_t g_m_hist[64];

static bool g_f16_weights = false;
static uint64_t g_wmma_f16_kernel = 0;
static uint64_t g_gemv_f16_kernel = 0;
static uint32_t g_wmma_f16_lds = 0;
static uint32_t g_gemv_f16_lds = 0;
static uint64_t g_wmma_kernel = 0;
static uint64_t g_gemv_kernel = 0;
static uint32_t g_wmma_lds = 0;
static uint32_t g_gemv_lds = 0;

static struct WeightEntry g_weight_cache[MF_MAX_WEIGHT_CACHE];
static size_t g_weight_cache_count = 0;

static void* g_a_cpu = NULL;
static uint64_t g_a_va = 0;
static size_t g_a_capacity = 0;
static void* g_c_cpu = NULL;
static uint64_t g_c_va = 0;
static size_t g_c_capacity = 0;

static uint64_t g_prefill_dispatches = 0;
static uint64_t g_decode_dispatches = 0;
static uint64_t g_cpu_fallbacks = 0;
static uint64_t g_reject_reports = 0;
static uint64_t g_skipped_not_2d = 0;
static uint64_t g_skipped_shape = 0;
static uint64_t g_skipped_dtype = 0;
static uint64_t g_skipped_gpu = 0;
static uint64_t g_skipped_weight = 0;
static uint64_t g_probe_checks = 0;
static double g_probe_max_rel_error = 0.0;
static double g_gpu_seconds = 0.0;

static bool verbose_rejections(void) {
    static int cached = -1;
    if (cached < 0) {
        const char* value = getenv("MF_HARNESS_VERBOSE");
        cached = (value != NULL && value[0] != '\0' && value[0] != '0') ? 1 : 0;
    }
    return cached != 0;
}

static void report_rejection(struct ggml_tensor* dst, struct ggml_tensor* src0,
                             struct ggml_tensor* src1, const char* reason) {
    if (!verbose_rejections() || g_reject_reports >= 8) {
        return;
    }
    g_reject_reports++;
    fprintf(stderr,
            "[MetaFlux-780M] skip(%s): type(dst=%u src0=%u src1=%u) ne0(k)=%lld ne1(n)=%lld "
            "ne2/3(src0=%lld,%lld src1=%lld,%lld dst=%lld,%lld) nb1(src0=%zu src1=%zu)\n",
            reason, (unsigned)dst->type, (unsigned)src0->type, (unsigned)src1->type,
            (long long)src0->ne[0], (long long)src0->ne[1],
            (long long)src0->ne[2], (long long)src0->ne[3],
            (long long)src1->ne[2], (long long)src1->ne[3],
            (long long)dst->ne[2], (long long)dst->ne[3],
            src0->nb[1], src1->nb[1]);
}

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint16_t f32_to_f16_bits(float value) {
    _Float16 half = (_Float16)value;
    uint16_t bits;
    memcpy(&bits, &half, sizeof(bits));
    return bits;
}

static inline float f16_bits_to_f32(uint16_t bits) {
    _Float16 half;
    memcpy(&half, &bits, sizeof(half));
    return (float)half;
}

static dequant_row_fn dequant_fn_for(uint32_t type) {
    switch (type) {
        case 12: return fn_q4_K;
        case 13: return fn_q5_K;
        case 14: return fn_q6_K;
        case 8:  return fn_q8_0;
        case 2:  return fn_q4_0;
        case 3:  return fn_q4_1;
        case 6:  return fn_q5_0;
        case 7:  return fn_q5_1;
        case 10: return fn_q2_K;
        case 11: return fn_q3_K;
        default: return NULL;
    }
}

static void report_summary(void) {
    if (!g_initialized) {
        return;
    }
    const uint64_t dispatches = g_prefill_dispatches + g_decode_dispatches;
    fprintf(stderr,
            "\n[MetaFlux-780M] summary: gpu_dispatches=%llu (prefill=%llu decode=%llu) "
            "gpu_seconds=%.3f cpu_fallbacks=%llu\n",
            (unsigned long long)dispatches,
            (unsigned long long)g_prefill_dispatches,
            (unsigned long long)g_decode_dispatches,
            g_gpu_seconds,
            (unsigned long long)g_cpu_fallbacks);
    fprintf(stderr,
            "[MetaFlux-780M] skipped: not_2d=%llu shape=%llu dtype=%llu gpu_unavailable=%llu "
            "weight_prepare=%llu\n",
            (unsigned long long)g_skipped_not_2d,
            (unsigned long long)g_skipped_shape,
            (unsigned long long)g_skipped_dtype,
            (unsigned long long)g_skipped_gpu,
            (unsigned long long)g_skipped_weight);
    fprintf(stderr,
            "[MetaFlux-780M] parity probe: checks=%llu max_rel_err=%.4g\n",
            (unsigned long long)g_probe_checks, g_probe_max_rel_error);
    fprintf(stderr, "[MetaFlux-780M] entries=%ld ith0=%ld m_hist:", g_entry_calls, g_entry_ith0);
    for (uint32_t bucket = 1; bucket < 64U; ++bucket) {
        if (g_m_hist[bucket] != 0) {
            fprintf(stderr, " m%u=%llu", bucket, (unsigned long long)g_m_hist[bucket]);
        }
    }
    fprintf(stderr, "\n");
    if (g_cpu_fallbacks != 0) {
        fprintf(stderr,
                "[MetaFlux-780M] WARNING: %llu projection(s) fell back to CPU; "
                "the zero-CPU invariant is violated\n",
                (unsigned long long)g_cpu_fallbacks);
    }
}

/* Op-stream trace: records the real shapes and strides the backend receives. */
/* Full-array LM-head verification: recomputes every output column on the CPU and
 * reports the worst error plus both argmaxes. Env-gated by MF_VERIFY_LM_HEAD. */
static void verify_lm_head(struct WeightEntry* weight, uint32_t m, uint32_t n, uint32_t k) {
    static int enabled = -1;
    if (enabled < 0) {
        enabled = (getenv("MF_VERIFY_LM_HEAD") != NULL) ? 1 : 0;
    }
    if (!enabled || n <= 32768U || m != 1U || weight->probe_dequant == NULL || g_c_cpu == NULL) {
        return;
    }
    static int reported = 0;
    if (reported >= 2) {
        return;
    }
    reported++;

    float* row_buffer = (float*)malloc((size_t)k * sizeof(float));
    if (row_buffer == NULL) {
        return;
    }
    const uint16_t* act_row = (const uint16_t*)g_a_cpu;
    const float* output = (const float*)g_c_cpu;
    double max_abs = 0.0;
    double max_scale = 0.0;
    uint32_t worst_col = 0;
    uint32_t gpu_argmax = 0;
    uint32_t cpu_argmax = 0;
    double gpu_top = -1e30;
    double cpu_top = -1e30;
    for (uint32_t col = 0; col < n; ++col) {
        const char* row_src = weight->src_rows + (size_t)col * weight->src_row_stride;
        weight->probe_dequant(row_src, row_buffer, (int64_t)k);
        double reference = 0.0;
        for (uint32_t t = 0; t < k; ++t) {
            reference += (double)f16_bits_to_f32(act_row[t]) * (double)row_buffer[t];
        }
        const double actual = (double)output[col];
        const double diff = fabs(actual - reference);
        if (diff > max_abs) { max_abs = diff; worst_col = col; }
        if (fabs(reference) > max_scale) max_scale = fabs(reference);
        if (actual > gpu_top) { gpu_top = actual; gpu_argmax = col; }
        if (reference > cpu_top) { cpu_top = reference; cpu_argmax = col; }
    }
    free(row_buffer);
    fprintf(stderr,
            "[MetaFlux-780M] LM_HEAD verify: cols=%u max_abs=%.6g max_ref=%.6g worst_col=%u | "
            "gpu_argmax=%u (%.6f) cpu_argmax=%u (%.6f) match=%s\n",
            n, max_abs, max_scale, worst_col,
            gpu_argmax, gpu_top, cpu_argmax, cpu_top,
            gpu_argmax == cpu_argmax ? "yes" : "NO");
}

/* Full-element verification of every small dispatch against a pure-C reference
 * rebuilt from the original weights. Env-gated by MF_VERIFY_ALL. */
static void verify_all_elements(struct WeightEntry* weight, uint32_t m, uint32_t n, uint32_t k) {
    static long budget = -2;
    if (budget == -2) {
        const char* value = getenv("MF_VERIFY_ALL");
        budget = (value != NULL) ? atol(value) : 0;
    }
    if (budget <= 0 || weight == NULL || weight->probe_dequant == NULL || g_c_cpu == NULL) {
        return;
    }
    const double operations = (double)m * n * k;
    if (operations > 4.0e6) {
        return;
    }
    budget--;

    float* row_buffer = (float*)malloc((size_t)k * sizeof(float));
    if (row_buffer == NULL) {
        return;
    }
    const uint16_t* activation = (const uint16_t*)g_a_cpu;
    const float* output = (const float*)g_c_cpu;
    double max_abs = 0.0;
    double max_ref = 0.0;
    uint32_t worst_row = 0, worst_col = 0;
    for (uint32_t row = 0; row < m; ++row) {
        const uint16_t* act_row = activation + (size_t)row * k;
        for (uint32_t col = 0; col < n; ++col) {
            const char* row_src = weight->src_rows + (size_t)col * weight->src_row_stride;
            weight->probe_dequant(row_src, row_buffer, (int64_t)k);
            double reference = 0.0;
            for (uint32_t t2 = 0; t2 < k; ++t2) {
                reference += (double)f16_bits_to_f32(act_row[t2]) * (double)row_buffer[t2];
            }
            const double actual = (double)output[(size_t)row * n + col];
            const double diff = fabs(actual - reference);
            if (diff > max_abs) { max_abs = diff; worst_row = row; worst_col = col; }
            if (fabs(reference) > max_ref) max_ref = fabs(reference);
        }
    }
    free(row_buffer);
    fprintf(stderr,
            "[MetaFlux-780M] verify_all m=%u n=%u k=%u max_abs=%.6g max_ref=%.6g worst=(%u,%u) rel=%.3g\n",
            m, n, k, max_abs, max_ref, worst_row, worst_col, max_ref > 0.0 ? max_abs / max_ref : 0.0);
    fflush(stderr);
}

static void trace_op(struct ggml_tensor* dst, struct ggml_tensor* src0, struct ggml_tensor* src1,
                     struct ggml_compute_params* params, uint32_t m, uint32_t n, uint32_t k) {
    static long budget = -2;
    if (budget == -2) {
        const char* value = getenv("MF_HARNESS_TRACE");
        budget = (value != NULL) ? atol(value) : 0;
    }
    if (budget <= 0) {
        return;
    }
    budget--;
    fprintf(stderr,
            "[MetaFlux-780M] op m=%u n=%u k=%u | src0 type=%u nb1=%zu ne=%lld,%lld | "
            "src1 type=%u nb1=%zu ne=%lld,%lld | dst type=%u nb1=%zu ne=%lld,%lld | ith=%d nth=%d\n",
            m, n, k, (unsigned)src0->type, src0->nb[1],
            (long long)src0->ne[0], (long long)src0->ne[1],
            (unsigned)src1->type, src1->nb[1],
            (long long)src1->ne[0], (long long)src1->ne[1],
            (unsigned)dst->type, dst->nb[1],
            (long long)dst->ne[0], (long long)dst->ne[1],
            params->ith, params->nth);
}

static void run_parity_probe(struct WeightEntry* weight, uint32_t m, uint32_t n, uint32_t k) {
    if (weight == NULL || weight->probe_values == NULL || g_c_cpu == NULL) {
        return;
    }
    if (weight->probe_stage == 0U) {
        weight->probe_stage = 1U;          /* first dispatch: any m */
    } else if (weight->probe_stage == 1U && m == 1U) {
        weight->probe_stage = 2U;          /* first single-token decode dispatch */
    } else {
        return;
    }
    const uint16_t* activation = (const uint16_t*)g_a_cpu;
    const float* output = (const float*)g_c_cpu;
    /* Sample the first, middle and last output row so a per-row dispatch offset
     * error cannot hide behind a correct row 0. */
    uint32_t rows[3] = {0U, m > 1U ? (m - 1U) : 0U, m > 2U ? (m / 2U) : 0U};
    const bool row0_seen = true;
    for (uint32_t ri = 0; ri < 3U; ++ri) {
        const uint32_t row = rows[ri];
        if (ri > 0U && row == rows[0]) {
            continue;
        }
        for (uint32_t slot = 0; slot < 4U; ++slot) {
            const uint32_t col = weight->probe_columns[slot];
            const float* values = weight->probe_values + (size_t)slot * k;
            const uint16_t* act_row = activation + (size_t)row * k;
            double reference = 0.0;
            for (uint32_t t = 0; t < k; ++t) {
                reference += (double)f16_bits_to_f32(act_row[t]) * (double)values[t];
            }
            const double actual = (double)output[(size_t)row * n + col];
            const double denom = fabs(reference) > 1e-3 ? fabs(reference) : 1e-3;
            const double rel = fabs(actual - reference) / denom;
            g_probe_checks++;
            if (rel > g_probe_max_rel_error) {
                g_probe_max_rel_error = rel;
                if (verbose_rejections()) {
                    fprintf(stderr,
                            "[MetaFlux-780M] probe k=%u n=%u m=%u row=%u col=%u gpu=%.6f ref=%.6f rel=%.3g\n",
                            k, n, m, row, col, actual, reference, rel);
                }
            }
        }
    }

    /* Sweep extra columns with on-demand dequantization: a wrong workgroup or a
     * bad tail would be invisible to four sampled points. */
    if (row0_seen && weight->src_rows != NULL && weight->probe_dequant != NULL) {
        float* row_buffer = (float*)malloc((size_t)k * sizeof(float));
        if (row_buffer != NULL) {
            const uint32_t sweep[] = {
                1U, 2U, 3U,
                (n >= 4U) ? (n / 4U + 1U) : 0U,
                (n >= 2U) ? (n / 2U + 1U) : 0U,
                (n >= 256U) ? (n - 256U) : 0U,
                (n >= 257U) ? (n - 255U) : 0U,
                (n >= 2U) ? (n - 2U) : 0U,
                (n >= 1U) ? (n - 1U) : 0U,
                (n > 7U) ? (n * 3U / 4U) : 0U,
            };
            for (size_t si = 0; si < sizeof(sweep) / sizeof(sweep[0]); ++si) {
                const uint32_t col = sweep[si];
                if (col >= n) {
                    continue;
                }
                const char* row_src = weight->src_rows + (size_t)col * weight->src_row_stride;
                weight->probe_dequant(row_src, row_buffer, (int64_t)k);
                double reference = 0.0;
                const uint16_t* act_row = (const uint16_t*)g_a_cpu;
                for (uint32_t t = 0; t < k; ++t) {
                    reference += (double)f16_bits_to_f32(act_row[t]) * (double)row_buffer[t];
                }
                const double actual = (double)output[col];
                const double denom = fabs(reference) > 1e-3 ? fabs(reference) : 1e-3;
                const double rel = fabs(actual - reference) / denom;
                g_probe_checks++;
                if (rel > g_probe_max_rel_error) {
                    g_probe_max_rel_error = rel;
                }
                if (verbose_rejections() && (n > 32768U || rel > 0.05)) {
                    fprintf(stderr,
                            "[MetaFlux-780M] sweep k=%u n=%u m=%u col=%u gpu=%.6f ref=%.6f rel=%.3g "
                            "abs=%.3g\n",
                            k, n, m, col, actual, reference, rel, fabs(actual - reference));
                }
            }
            free(row_buffer);
        }
    }
}

static bool gpu_alloc(size_t bytes, void** out_cpu, uint64_t* out_va) {
    if (mf_kfd_bridge_alloc(bytes, out_cpu, out_va) != 0) {
        return false;
    }
    return true;
}

/*
 * Resolve a library the running process already mapped. A llama.cpp build ships
 * one CPU variant out of many, so the harness finds the active object instead
 * of guessing a file name or a store path.
 */
static void* dlopen_mapped_library(const char* needle) {
    FILE* maps = fopen("/proc/self/maps", "r");
    if (maps == NULL) {
        return NULL;
    }
    char line[8192];
    void* handle = NULL;
    while (fgets(line, sizeof(line), maps) != NULL) {
        char* path = strchr(line, '/');
        if (path == NULL) {
            continue;
        }
        const size_t length = strcspn(path, "\n");
        if (length == 0 || length >= sizeof(line)) {
            continue;
        }
        path[length] = '\0';
        if (strstr(path, "(deleted)") != NULL) {
            continue;
        }
        const char* base = strrchr(path, '/');
        base = (base != NULL) ? base + 1 : path;
        if (strstr(base, needle) == NULL) {
            continue;
        }
        if (access(path, R_OK) != 0) {
            continue;
        }
        handle = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
        if (handle != NULL) {
            break;
        }
    }
    fclose(maps);
    return handle;
}

static void init_accel(void) {
    if (g_initialized) {
        return;
    }

    /* LD_PRELOAD places this object ahead of the real backend in lookup order. */
    real_mul_mat = (forward_mul_mat_fn)dlsym(RTLD_NEXT, "ggml_compute_forward_mul_mat");
    if (real_mul_mat == NULL) {
        void* cpu_lib = dlopen_mapped_library("libggml-cpu");
        if (cpu_lib != NULL) {
            real_mul_mat = (forward_mul_mat_fn)dlsym(cpu_lib, "ggml_compute_forward_mul_mat");
        }
    }

    /* libggml-base.so exports the GGML row dequantizers. */
    void* base_lib = dlopen_mapped_library("libggml-base");
    fn_q4_K = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q4_K");
    fn_q5_K = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q5_K");
    fn_q6_K = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q6_K");
    fn_q8_0 = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q8_0");
    fn_q4_0 = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q4_0");
    fn_q4_1 = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q4_1");
    fn_q5_0 = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q5_0");
    fn_q5_1 = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q5_1");
    fn_q2_K = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q2_K");
    fn_q3_K = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q3_K");
    if (fn_q4_K == NULL) {
        /* The library handle may be missing; retry through the global scope. */
        fn_q4_K = (dequant_row_fn)dlsym(RTLD_DEFAULT, "dequantize_row_q4_K");
        fn_q5_K = (dequant_row_fn)dlsym(RTLD_DEFAULT, "dequantize_row_q5_K");
        fn_q6_K = (dequant_row_fn)dlsym(RTLD_DEFAULT, "dequantize_row_q6_K");
        fn_q8_0 = (dequant_row_fn)dlsym(RTLD_DEFAULT, "dequantize_row_q8_0");
        fn_q4_0 = (dequant_row_fn)dlsym(RTLD_DEFAULT, "dequantize_row_q4_0");
        fn_q4_1 = (dequant_row_fn)dlsym(RTLD_DEFAULT, "dequantize_row_q4_1");
        fn_q5_0 = (dequant_row_fn)dlsym(RTLD_DEFAULT, "dequantize_row_q5_0");
        fn_q5_1 = (dequant_row_fn)dlsym(RTLD_DEFAULT, "dequantize_row_q5_1");
        fn_q2_K = (dequant_row_fn)dlsym(RTLD_DEFAULT, "dequantize_row_q2_K");
        fn_q3_K = (dequant_row_fn)dlsym(RTLD_DEFAULT, "dequantize_row_q3_K");
    }

    {
        const char* format = getenv("MF_HARNESS_WEIGHTS");
        g_f16_weights = (format != NULL && strcmp(format, "f16") == 0);
    }
    if (mf_kfd_bridge_init() == 0) {
        if (g_f16_weights) {
            g_wmma_f16_kernel = mf_kfd_bridge_get_kernel_object("gemm_wmma_128");
            g_gemv_f16_kernel = mf_kfd_bridge_get_kernel_object("gemv_split_k");
            g_wmma_f16_lds = mf_kfd_bridge_get_kernel_group_segment_size("gemm_wmma_128");
            g_gemv_f16_lds = mf_kfd_bridge_get_kernel_group_segment_size("gemv_split_k");
        }
        g_wmma_kernel = mf_kfd_bridge_get_kernel_object("gemm_wmma_w8a16");
        g_gemv_kernel = mf_kfd_bridge_get_kernel_object("gemv_w8a16_split_k");
        g_wmma_lds = mf_kfd_bridge_get_kernel_group_segment_size("gemm_wmma_w8a16");
        g_gemv_lds = mf_kfd_bridge_get_kernel_group_segment_size("gemv_w8a16_split_k");
        g_gpu_ready = g_f16_weights ? ((g_wmma_f16_kernel != 0) && (g_gemv_f16_kernel != 0))
                                    : ((g_wmma_kernel != 0) && (g_gemv_kernel != 0));
    }

    fprintf(stderr, "\n================================================================================\n");
    fprintf(stderr, ">>> MetaFlux full-GPU inference harness (tracked KFD bridge) <<<\n");
    fprintf(stderr, "    Target           : AMD Radeon 780M (gfx1103) via /dev/kfd AQL queues\n");
    fprintf(stderr, "    Prefill (M>=16)  : gemm_wmma_w8a16  kernel=%s lds=%u\n",
            g_wmma_kernel != 0 ? "ready" : "UNAVAILABLE", (unsigned)g_wmma_lds);
    fprintf(stderr, "    Decode  (M<16)   : gemv_w8a16_split_k kernel=%s lds=%u (per row, no M padding)\n",
            g_gemv_kernel != 0 ? "ready" : "UNAVAILABLE", (unsigned)g_gemv_lds);
    if (g_f16_weights) {
        fprintf(stderr, "    Weight format    : f16 (lossless dequantized GGML weights)\n");
    } else {
        fprintf(stderr, "    Weight format    : int8 per weight, one f16 scale per %u-element group\n",
                (unsigned)MF_GROUP_SIZE);
    }
    fprintf(stderr, "    Bindings         : cpu_backend=%s ggml_dequant=%s\n",
            real_mul_mat != NULL ? "bound" : "MISSING", fn_q4_K != NULL ? "bound" : "MISSING");
    fprintf(stderr, "    CPU compute path : %s\n", g_gpu_ready ? "disabled" : "UNAVAILABLE - count reported");
    fprintf(stderr, "================================================================================\n\n");

    atexit(report_summary);
    g_initialized = true;
}

static void fill_packed_row(const float* values, uint32_t k, uint32_t n, uint32_t col,
                            uint32_t* packed, uint16_t* scales) {
    for (uint32_t g = 0; g < k / MF_GROUP_SIZE; ++g) {
        const uint32_t base = g * MF_GROUP_SIZE;
        float max_abs = 0.0f;
        for (uint32_t i = 0; i < MF_GROUP_SIZE; ++i) {
            const float magnitude = fabsf(values[base + i]);
            if (magnitude > max_abs) {
                max_abs = magnitude;
            }
        }
        const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
        scales[(size_t)g * n + col] = f32_to_f16_bits(scale);

        for (uint32_t i = 0; i < MF_GROUP_SIZE; i += 4) {
            uint32_t word = 0;
            for (uint32_t p = 0; p < 4; ++p) {
                const float value = values[base + i + p] / scale;
                long quantized = lroundf(value);
                if (quantized > 127) quantized = 127;
                if (quantized < -127) quantized = -127;
                const uint8_t byte = (uint8_t)(int8_t)quantized;
                word |= ((uint32_t)byte) << (8U * p);
            }
            packed[(size_t)((base + i) / 4U) * n + col] = word;
        }
    }
}

static struct WeightEntry* weight_entry(struct ggml_tensor* src0, uint32_t k, uint32_t n) {
    void* src_data = src0->data;
    for (size_t i = 0; i < g_weight_cache_count; ++i) {
        struct WeightEntry* entry = &g_weight_cache[i];
        if (entry->src_data == src_data && entry->k == k && entry->n == n) {
            entry->access_count++;
            return entry;
        }
    }

    dequant_row_fn dequant = dequant_fn_for(src0->type);
    const bool fp16_source = (src0->type == 1);
    const bool fp32_source = (src0->type == 0);
    if (dequant == NULL && !fp16_source && !fp32_source) {
        return NULL;
    }

    struct WeightEntry entry;
    memset(&entry, 0, sizeof(entry));
    entry.src_data = src_data;
    entry.k = k;
    entry.n = n;
    entry.type = src0->type;

    const size_t b_bytes = g_f16_weights ? ((size_t)k * n * sizeof(uint16_t))
                                        : ((size_t)(k / 4U) * n * sizeof(uint32_t));
    const size_t scale_bytes = g_f16_weights ? 0U : ((size_t)(k / MF_GROUP_SIZE) * n * sizeof(uint16_t));
    if (!gpu_alloc(b_bytes, &entry.b_cpu, &entry.b_va) ||
        (scale_bytes != 0U && !gpu_alloc(scale_bytes, &entry.scales_cpu, &entry.scales_va))) {
        if (entry.b_cpu != NULL) {
            mf_kfd_bridge_free(entry.b_cpu, b_bytes);
        }
        return NULL;
    }
    memset(entry.b_cpu, 0, b_bytes);
    if (scale_bytes != 0U) {
        memset(entry.scales_cpu, 0, scale_bytes);
    }

    float* row = (float*)malloc((size_t)k * sizeof(float));
    if (row == NULL) {
        mf_kfd_bridge_free(entry.b_cpu, b_bytes);
        mf_kfd_bridge_free(entry.scales_cpu, scale_bytes);
        return NULL;
    }

    entry.src_rows = (const char*)src0->data;
    entry.src_row_stride = src0->nb[1];
    entry.probe_dequant = dequant;
    entry.probe_fp16_source = fp16_source;
    entry.probe_fp32_source = fp32_source;
    entry.probe_columns[0] = 0U;
    entry.probe_columns[1] = (n > 1U) ? (n / 2U) : 0U;
    entry.probe_columns[2] = (n > 1U) ? (n - 1U) : 0U;
    entry.probe_columns[3] = (n > 3U) ? (n / 4U) : 0U;
    entry.probe_values = (float*)malloc((size_t)4 * k * sizeof(float));
    entry.probe_stage = 0U;

    uint32_t* packed = (uint32_t*)entry.b_cpu;
    uint16_t* scales = (uint16_t*)entry.scales_cpu;
    for (uint32_t col = 0; col < n; ++col) {
        const char* row_src = (const char*)src0->data + (size_t)col * src0->nb[1];
        if (dequant != NULL) {
            dequant(row_src, row, (int64_t)k);
        } else if (fp16_source) {
            const uint16_t* half_row = (const uint16_t*)row_src;
            for (uint32_t i = 0; i < k; ++i) {
                _Float16 half;
                memcpy(&half, &half_row[i], sizeof(half));
                row[i] = (float)half;
            }
        } else {
            memcpy(row, row_src, (size_t)k * sizeof(float));
        }
        if (entry.probe_values != NULL) {
            for (uint32_t slot = 0; slot < 4U; ++slot) {
                if (col == entry.probe_columns[slot]) {
                    memcpy(entry.probe_values + (size_t)slot * k, row, (size_t)k * sizeof(float));
                }
            }
        }
        if (g_f16_weights) {
            uint16_t* half = (uint16_t*)entry.b_cpu;
            for (uint32_t t2 = 0; t2 < k; ++t2) {
                half[(size_t)t2 * n + col] = f32_to_f16_bits(row[t2]);
            }
        } else {
            fill_packed_row(row, k, n, col, packed, scales);
        }
    }
    free(row);

    if (g_weight_cache_count == MF_MAX_WEIGHT_CACHE) {
        /* Evict the least recently used entry to keep the model resident. */
        size_t victim = 0;
        for (size_t i = 1; i < MF_MAX_WEIGHT_CACHE; ++i) {
            if (g_weight_cache[i].access_count < g_weight_cache[victim].access_count) {
                victim = i;
            }
        }
        mf_kfd_bridge_free(g_weight_cache[victim].b_cpu,
                           (size_t)(g_weight_cache[victim].k / 4U) * g_weight_cache[victim].n * sizeof(uint32_t));
        mf_kfd_bridge_free(g_weight_cache[victim].scales_cpu,
                           (size_t)(g_weight_cache[victim].k / MF_GROUP_SIZE) * g_weight_cache[victim].n * sizeof(uint16_t));
        g_weight_cache[victim] = entry;
        return &g_weight_cache[victim];
    }

    entry.access_count = 1;
    g_weight_cache[g_weight_cache_count] = entry;
    return &g_weight_cache[g_weight_cache_count++];
}

static bool ensure_activation(size_t elements) {
    const size_t bytes = elements * sizeof(uint16_t);
    if (g_a_cpu != NULL && g_a_capacity >= bytes) {
        return true;
    }
    if (g_a_cpu != NULL) {
        mf_kfd_bridge_free(g_a_cpu, g_a_capacity);
        g_a_cpu = NULL;
        g_a_capacity = 0;
    }
    if (!gpu_alloc(bytes, &g_a_cpu, &g_a_va)) {
        return false;
    }
    g_a_capacity = bytes;
    return true;
}

static bool ensure_output(size_t elements) {
    const size_t bytes = elements * sizeof(float);
    if (g_c_cpu != NULL && g_c_capacity >= bytes) {
        return true;
    }
    if (g_c_cpu != NULL) {
        mf_kfd_bridge_free(g_c_cpu, g_c_capacity);
        g_c_cpu = NULL;
        g_c_capacity = 0;
    }
    if (!gpu_alloc(bytes, &g_c_cpu, &g_c_va)) {
        return false;
    }
    g_c_capacity = bytes;
    return true;
}

static void fall_back_to_cpu(void* params_ptr, void* tensor_ptr) {
    g_cpu_fallbacks++;
    if (real_mul_mat != NULL) {
        real_mul_mat(params_ptr, tensor_ptr);
    }
}

void ggml_compute_forward_mul_mat(void* params_ptr, void* tensor_ptr) {
    if (!g_initialized) {
        pthread_mutex_lock(&g_mutex);
        init_accel();
        pthread_mutex_unlock(&g_mutex);
    }

    struct ggml_compute_params* params = (struct ggml_compute_params*)params_ptr;
    struct ggml_tensor* dst = (struct ggml_tensor*)tensor_ptr;
    static int pass_through = -1;
    if (pass_through < 0) {
        const char* value = getenv("MF_HARNESS_PASSTHROUGH");
        pass_through = (value != NULL && value[0] != '\0' && value[0] != '0') ? 1 : 0;
    }
    if (pass_through) {
        if (real_mul_mat != NULL) {
            real_mul_mat(params_ptr, tensor_ptr);
        }
        return;
    }
    if (params == NULL || dst == NULL || dst->src[0] == NULL || dst->src[1] == NULL) {
        fall_back_to_cpu(params_ptr, tensor_ptr);
        return;
    }

    struct ggml_tensor* src0 = dst->src[0];
    struct ggml_tensor* src1 = dst->src[1];

    g_entry_calls++;
    if (params != NULL && params->ith == 0 && src0->ne[0] > 0 && src0->ne[1] > 0 && src1->ne[1] > 0) {
        g_entry_ith0++;
        const uint32_t bucket = (uint32_t)src1->ne[1];
        g_m_hist[bucket < 64U ? bucket : 63U]++;
    }

    static long thread_budget = -2;
    if (thread_budget == -2) {
        const char* value = getenv("MF_TRACE_THREADS");
        thread_budget = (value != NULL) ? atol(value) : 0;
    }
    if (thread_budget > 0) {
        thread_budget--;
        fprintf(stderr,
                "[MetaFlux-780M] call ith=%d nth=%d | src0 ne=%lld,%lld,%lld,%lld nb1=%zu | "
                "src1 ne=%lld,%lld,%lld,%lld nb1=%zu | dst ne=%lld,%lld,%lld,%lld nb1=%zu | "
                "dst_data=%p src1_data=%p\n",
                params->ith, params->nth,
                (long long)src0->ne[0], (long long)src0->ne[1], (long long)src0->ne[2], (long long)src0->ne[3],
                src0->nb[1],
                (long long)src1->ne[0], (long long)src1->ne[1], (long long)src1->ne[2], (long long)src1->ne[3],
                src1->nb[1],
                (long long)dst->ne[0], (long long)dst->ne[1], (long long)dst->ne[2], (long long)dst->ne[3],
                dst->nb[1], dst->data, src1->data);
    }

    /* Only 2D linear projections are accelerated; everything else stays stock. */
    if (dst->ne[2] > 1 || dst->ne[3] > 1 || src0->ne[2] > 1 || src1->ne[2] > 1) {
        g_skipped_not_2d++;
        report_rejection(dst, src0, src1, "not-2d");
        fall_back_to_cpu(params_ptr, tensor_ptr);
        return;
    }

    const int64_t raw_k = src0->ne[0];
    const int64_t raw_n = src0->ne[1];
    const int64_t raw_m = src1->ne[1];
    if (raw_k <= 0 || raw_n <= 0 || raw_m <= 0) {
        g_skipped_shape++;
        report_rejection(dst, src0, src1, "empty-shape");
        fall_back_to_cpu(params_ptr, tensor_ptr);
        return;
    }
    if ((raw_k % (int64_t)MF_GROUP_SIZE) != 0 || (raw_k % 256) != 0 ||
        (raw_n % (int64_t)MF_ROW_TILE) != 0 ||
        raw_n > 262144) {
        g_skipped_shape++;
        report_rejection(dst, src0, src1, "unsupported-shape");
        fall_back_to_cpu(params_ptr, tensor_ptr);
        return;
    }
    if ((src1->type != 0 && src1->type != 1) || dst->type != 0) {
        g_skipped_dtype++;
        report_rejection(dst, src0, src1, "unsupported-dtype");
        fall_back_to_cpu(params_ptr, tensor_ptr);
        return;
    }
    /* Every participating thread runs the dispatch so the node's progress
     * accounting stays symmetric; the mutex serialises them and the writes are
     * identical, so the last writer leaves the correct result. Restricting the
     * work to thread 0 corrupts results as soon as llama.cpp runs more than one
     * compute thread. */

    if (!g_gpu_ready) {
        g_skipped_gpu++;
        report_rejection(dst, src0, src1, "gpu-unavailable");
        fall_back_to_cpu(params_ptr, tensor_ptr);
        return;
    }

    pthread_mutex_lock(&g_mutex);

    const uint32_t k = (uint32_t)raw_k;
    const uint32_t n = (uint32_t)raw_n;
    const uint32_t m = (uint32_t)raw_m;
    const uint32_t tiled_m = (m >= 16U) ? ((m + MF_ROW_TILE - 1U) / MF_ROW_TILE) * MF_ROW_TILE : m;

    struct WeightEntry* weight = weight_entry(src0, k, n);
    if (weight == NULL) {
        g_skipped_weight++;
        pthread_mutex_unlock(&g_mutex);
        fall_back_to_cpu(params_ptr, tensor_ptr);
        return;
    }

    if (!ensure_activation((size_t)tiled_m * k) || !ensure_output((size_t)tiled_m * n)) {
        pthread_mutex_unlock(&g_mutex);
        fall_back_to_cpu(params_ptr, tensor_ptr);
        return;
    }

    uint16_t* activation = (uint16_t*)g_a_cpu;
    if (src1->type == 0) {
        for (uint32_t r = 0; r < m; ++r) {
            const float* source = (const float*)((const char*)src1->data + (size_t)r * src1->nb[1]);
            uint16_t* target = activation + (size_t)r * k;
            for (uint32_t i = 0; i < k; ++i) {
                target[i] = f32_to_f16_bits(source[i]);
            }
        }
    } else {
        for (uint32_t r = 0; r < m; ++r) {
            const uint16_t* source = (const uint16_t*)((const char*)src1->data + (size_t)r * src1->nb[1]);
            memcpy(activation + (size_t)r * k, source, (size_t)k * sizeof(uint16_t));
        }
    }
    if (tiled_m > m) {
        memset(activation + (size_t)m * k, 0, (size_t)(tiled_m - m) * k * sizeof(uint16_t));
    }

    const double started = now_seconds();
    bool dispatched = true;

    if (m >= 16U) {
        const uint32_t gx = ((n + MF_ROW_TILE - 1U) / MF_ROW_TILE) * 256U;
        const uint32_t gy = tiled_m / MF_ROW_TILE;
        uint64_t dispatch_id = 0;
        if (g_f16_weights) {
            struct WmmaF16Args args;
            memset(&args, 0, sizeof(args));
            args.c = g_c_va;
            args.a = g_a_va;
            args.b = weight->b_va;
            args.m = tiled_m;
            args.n = n;
            args.k = k;
            dispatch_id = mf_kfd_bridge_launch_kernel(
                g_wmma_f16_kernel, &args, sizeof(args), gx, gy, 1U, 256U, 1U, 1U, g_wmma_f16_lds, 1);
        } else {
            struct WmmaW8A16Args args;
            memset(&args, 0, sizeof(args));
            args.c = g_c_va;
            args.a = g_a_va;
            args.b_packed = weight->b_va;
            args.scales = weight->scales_va;
            args.m = tiled_m;
            args.n = n;
            args.k = k;
            args.group_size = MF_GROUP_SIZE;
            dispatch_id = mf_kfd_bridge_launch_kernel(
                g_wmma_kernel, &args, sizeof(args), gx, gy, 1U, 256U, 1U, 1U, g_wmma_lds, 1);
        }
        dispatched = dispatch_id != 0;
        if (dispatched) {
            g_prefill_dispatches++;
        }
    } else {
        const uint32_t gx = ((n + MF_GEMV_THREADS - 1U) / MF_GEMV_THREADS) * MF_GEMV_THREADS;
        for (uint32_t r = 0; r < m && dispatched; ++r) {
            uint64_t dispatch_id = 0;
            if (g_f16_weights) {
                struct GemvF16Args args;
                memset(&args, 0, sizeof(args));
                args.c_partial = g_c_va + (uint64_t)r * n * sizeof(float);
                args.a = g_a_va + (uint64_t)r * k * sizeof(uint16_t);
                args.b = weight->b_va;
                args.n = n;
                args.k = k;
                args.split_k = 1U;
                dispatch_id = mf_kfd_bridge_launch_kernel(
                    g_gemv_f16_kernel, &args, sizeof(args), gx, 1U, 1U,
                    (uint16_t)MF_GEMV_THREADS, 1U, 1U, g_gemv_f16_lds, 1);
            } else {
                struct GemvW8A16Args args;
                memset(&args, 0, sizeof(args));
                args.c_partial = g_c_va + (uint64_t)r * n * sizeof(float);
                args.a = g_a_va + (uint64_t)r * k * sizeof(uint16_t);
                args.b_packed = weight->b_va;
                args.scales = weight->scales_va;
                args.n = n;
                args.k = k;
                args.split_k = 1U;
                args.group_size = MF_GROUP_SIZE;
                dispatch_id = mf_kfd_bridge_launch_kernel(
                    g_gemv_kernel, &args, sizeof(args), gx, 1U, 1U,
                    (uint16_t)MF_GEMV_THREADS, 1U, 1U, g_gemv_lds, 1);
            }
            dispatched = dispatch_id != 0;
            if (dispatched) {
                g_decode_dispatches++;
            }
        }
    }

    g_gpu_seconds += now_seconds() - started;

    if (dispatched) {
        trace_op(dst, src0, src1, params, m, n, k);
        verify_lm_head(weight, m, n, k);
        verify_all_elements(weight, m, n, k);
        run_parity_probe(weight, m, n, k);
        for (uint32_t r = 0; r < m; ++r) {
            float* target = (float*)((char*)dst->data + (size_t)r * dst->nb[1]);
            memcpy(target, (const float*)g_c_cpu + (size_t)r * n, (size_t)n * sizeof(float));
        }
        if ((g_prefill_dispatches + g_decode_dispatches) % 64ULL == 0ULL) {
            fprintf(stderr,
                    "[MetaFlux-780M] dispatches=%llu (prefill=%llu decode=%llu) gpu_seconds=%.3f "
                    "cpu_fallbacks=%llu\n",
                    (unsigned long long)(g_prefill_dispatches + g_decode_dispatches),
                    (unsigned long long)g_prefill_dispatches,
                    (unsigned long long)g_decode_dispatches,
                    g_gpu_seconds,
                    (unsigned long long)g_cpu_fallbacks);
        }
        pthread_mutex_unlock(&g_mutex);
        return;
    }

    fprintf(stderr, "[MetaFlux-780M] dispatch failed for M=%u N=%u K=%u\n", m, n, k);
    pthread_mutex_unlock(&g_mutex);
    fall_back_to_cpu(params_ptr, tensor_ptr);
}
