/* Matmul packing and dispatch for the MetaFlux ggml backend.
 *
 * The kernels are the repository's, from the embedded code object: the int8
 * weight kernels `gemm_wmma_w8a16` for a batched pass and `gemv_w8a16_split_k`
 * with `split_k_reduce` for a narrow one. The weight layout they read is one
 * scale per 128-value group followed by the group's values quantized to a byte
 * each; the packer below produces exactly that from whatever type the client's
 * model carries, dequantizing with the client's own row dequantizer so the two
 * sides agree on the block formats.
 */

/* clock_gettime for the dispatch timings. */
#define _POSIX_C_SOURCE 200809L

#include "metaflux_matmul.h"
#include "metaflux_w4.h"

#include "kfd_driver_bridge.h"
#include "metaflux_queue.h"
#include "metaflux_tensor.h"

#include "ggml-backend.h"

#include <math.h>
#include <stdint.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ggml's row dequantizers, resolved from the client that loads this module. */
extern void dequantize_row_q4_0(const void * x, float * y, int64_t k);
extern void dequantize_row_q4_1(const void * x, float * y, int64_t k);
extern void dequantize_row_q5_0(const void * x, float * y, int64_t k);
extern void dequantize_row_q5_1(const void * x, float * y, int64_t k);
extern void dequantize_row_q8_0(const void * x, float * y, int64_t k);
extern void dequantize_row_q2_K(const void * x, float * y, int64_t k);
extern void dequantize_row_q3_K(const void * x, float * y, int64_t k);
extern void dequantize_row_q4_K(const void * x, float * y, int64_t k);
extern void dequantize_row_q5_K(const void * x, float * y, int64_t k);
extern void dequantize_row_q6_K(const void * x, float * y, int64_t k);

#define MF_W_GROUP_SIZE  32U
#define MF_W_ROW_TILE    128U
#define MF_W_GEMV_THREADS 256U
#define MF_W_WMMA_MIN_M  16U
#define MF_W_MAX_WEIGHTS 512U

typedef void (*mf_dequant_fn)(const void *, float *, int64_t);

typedef struct {
    const void * src_data;
    uint32_t k;
    uint32_t n;
    uint32_t type;
    uint64_t packed_va;
    uint64_t scales_va;
    size_t packed_bytes;
    size_t scales_bytes;
    void * packed_host;   /* kept for auditing what the device actually reads */
    void * scales_host;
} mf_weight_t;

static mf_weight_t g_weights[MF_W_MAX_WEIGHTS];
static size_t g_weight_count = 0;

/* Counters and timings, so a run says where its time went rather than only that
 * it produced a token. */
static uint64_t g_packed_weights;
static uint64_t g_prefill_dispatches;
static uint64_t g_decode_dispatches;
static uint64_t g_supported_queries;
static double g_gpu_seconds;
static double g_pack_seconds;
static int g_stats_registered;

static double mf_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

static void mf_report_stats(void) {
    fprintf(stderr,
            "MetaFlux backend: packed_weights=%llu prefill=%llu decode=%llu gpu_seconds=%.3f "
            "pack_seconds=%.3f | queued=%llu flushes=%llu wait_seconds=%.3f\n",
            (unsigned long long) g_packed_weights, (unsigned long long) g_prefill_dispatches,
            (unsigned long long) g_decode_dispatches, g_gpu_seconds, g_pack_seconds,
            (unsigned long long) mf_queue_queued(), (unsigned long long) mf_queue_flushes(),
            mf_queue_wait_seconds());
}

static void mf_register_stats(void) {
    if (!g_stats_registered) {
        g_stats_registered = 1;
        atexit(mf_report_stats);
    }
}

static inline float f16_bits(uint16_t bits) {
    _Float16 half;
    memcpy(&half, &bits, sizeof(half));
    return (float) half;
}

static mf_dequant_fn mf_dequant_for(uint32_t type) {
    switch (type) {
        case GGML_TYPE_Q4_0: return dequantize_row_q4_0;
        case GGML_TYPE_Q4_1: return dequantize_row_q4_1;
        case GGML_TYPE_Q5_0: return dequantize_row_q5_0;
        case GGML_TYPE_Q5_1: return dequantize_row_q5_1;
        case GGML_TYPE_Q8_0: return dequantize_row_q8_0;
        case GGML_TYPE_Q2_K: return dequantize_row_q2_K;
        case GGML_TYPE_Q3_K: return dequantize_row_q3_K;
        case GGML_TYPE_Q4_K: return dequantize_row_q4_K;
        case GGML_TYPE_Q5_K: return dequantize_row_q5_K;
        case GGML_TYPE_Q6_K: return dequantize_row_q6_K;
        default: return NULL;
    }
}

/* Half bits, so the scales have the representation the kernel reads. */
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
 * 128-value group (half bits), then each group's values quantized to a nibble in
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
static bool mf_weights_are_w4(void) {
    static int cached = -1;
    if (cached < 0) {
        const char * value = getenv("MF_METAFLUX_WEIGHTS");
        cached = (value != NULL && strcmp(value, "w8") == 0) ? 0 : 1;
    }
    return cached == 1;
}

static mf_weight_t * mf_weight_lookup(const struct ggml_tensor * tensor) {
    if (tensor == NULL || tensor->data == NULL) {
        return NULL;
    }
    for (size_t i = 0; i < g_weight_count; ++i) {
        const mf_weight_t * entry = &g_weights[i];
        if (entry->src_data == tensor->data && entry->k == (uint32_t) tensor->ne[0] &&
            entry->n == (uint32_t) tensor->ne[1] && entry->type == (uint32_t) tensor->type) {
            return &g_weights[i];
        }
    }
    return NULL;
}

/* Whether the tensor is a matmul weight this backend can pack: quantized,
 * two-dimensional, and with the group and column granularity the kernels read. */
/* Shape and type only. Whether the bytes are there yet is deliberately not part
 * of this: the scheduler asks about a node before it allocates the graph's
 * tensors, so a weight it is about to place still has no data. */
static bool mf_weight_packable(const struct ggml_tensor * tensor) {
    if (tensor == NULL) {
        return false;
    }
    const int64_t k = tensor->ne[0];
    const int64_t n = tensor->ne[1];
    if (tensor->ne[2] != 1 || tensor->ne[3] != 1 || k <= 0 || n <= 0) {
        return false;
    }
    if ((k % 256) != 0 || (n % MF_W_ROW_TILE) != 0 || n > 262144) {
        return false;
    }
    return mf_dequant_for((uint32_t) tensor->type) != NULL;
}

/* Packs on first use. A client that writes weights straight into a host buffer
 * never calls the buffer's set_tensor, so the pack cannot depend on that hook. */
static mf_weight_t * mf_weight_get(struct ggml_tensor * tensor) {
    if (!mf_weight_packable(tensor) || tensor->data == NULL) {
        return NULL;
    }
    mf_weight_t * existing = mf_weight_lookup(tensor);
    if (existing != NULL) {
        return existing;
    }
    const int64_t k = tensor->ne[0];
    const int64_t n = tensor->ne[1];
    mf_dequant_fn dequant = mf_dequant_for((uint32_t) tensor->type);
    if (g_weight_count == MF_W_MAX_WEIGHTS) {
        fprintf(stderr, "MetaFlux backend: more weights than the packer holds (%u)\n", MF_W_MAX_WEIGHTS);
        return NULL;
    }

    mf_register_stats();
    const double pack_started = mf_now();
    mf_weight_t entry;
    memset(&entry, 0, sizeof(entry));
    entry.src_data = tensor->data;
    entry.k = (uint32_t) k;
    entry.n = (uint32_t) n;
    entry.type = (uint32_t) tensor->type;
    const bool w4 = mf_weights_are_w4();
    entry.packed_bytes = w4 ? (size_t) (k / 8) * (size_t) n * sizeof(uint32_t)
                            : (size_t) (k / 4) * (size_t) n * sizeof(uint32_t);
    entry.scales_bytes = (size_t) (k / MF_W_GROUP_SIZE) * (size_t) n * sizeof(uint16_t);

    void * packed_cpu = NULL;
    void * scales_cpu = NULL;
    if (mf_kfd_bridge_alloc(entry.packed_bytes, &packed_cpu, &entry.packed_va) != 0) {
        return NULL;
    }
    if (mf_kfd_bridge_alloc(entry.scales_bytes, &scales_cpu, &entry.scales_va) != 0) {
        mf_kfd_bridge_free(packed_cpu, entry.packed_bytes);
        return NULL;
    }
    memset(packed_cpu, 0, entry.packed_bytes);
    memset(scales_cpu, 0, entry.scales_bytes);

    float * row = (float *) malloc((size_t) k * sizeof(float));
    if (row == NULL) {
        mf_kfd_bridge_free(packed_cpu, entry.packed_bytes);
        mf_kfd_bridge_free(scales_cpu, entry.scales_bytes);
        return NULL;
    }
    for (uint32_t col = 0; col < entry.n; ++col) {
        const char * row_src = (const char *) tensor->data + (size_t) col * tensor->nb[1];
        dequant(row_src, row, k);
        if (w4) {
            if (!mf_pack_column_w4(row, entry.k, entry.n, col, (uint32_t *) packed_cpu,
                                   (uint16_t *) scales_cpu)) {
                free(row);
                mf_kfd_bridge_free(packed_cpu, entry.packed_bytes);
                mf_kfd_bridge_free(scales_cpu, entry.scales_bytes);
                return NULL;
            }
        } else {
            mf_pack_column(row, entry.k, entry.n, col, (uint32_t *) packed_cpu,
                           (uint16_t *) scales_cpu);
        }
    }
    free(row);

    entry.packed_host = packed_cpu;
    entry.scales_host = scales_cpu;
    g_weights[g_weight_count] = entry;
    g_weight_count++;
    g_packed_weights++;
    g_pack_seconds += mf_now() - pack_started;
    return &g_weights[g_weight_count - 1];
}

static bool mf_node_in_our_buffer(const struct ggml_tensor * tensor) {
    return tensor != NULL && tensor->buffer != NULL &&
           ggml_backend_buft_is_host(ggml_backend_buffer_get_type(tensor->buffer));
}

/* Diagnostic: says which condition kept a matmul node off this backend. */
static void mf_trace_decision(const struct ggml_tensor * node, const char * reason) {
    static long budget = -2;
    if (budget == -2) {
        const char * value = getenv("MF_BACKEND_TRACE");
        budget = (value != NULL) ? atol(value) : 0;
    }
    if (budget <= 0) {
        return;
    }
    budget--;
    const struct ggml_tensor * weight = node->src[0];
    const struct ggml_tensor * activation = node->src[1];
    fprintf(stderr,
            "MetaFlux backend: matmul not claimed (%s) node_type=%d weight_type=%d act_type=%d "
            "k=%lld n=%lld m=%lld weight_buffer=%p weight_host=%d\n",
            reason, (int) node->type, weight ? (int) weight->type : -1,
            activation ? (int) activation->type : -1, weight ? (long long) weight->ne[0] : -1,
            weight ? (long long) weight->ne[1] : -1, activation ? (long long) activation->ne[1] : -1,
            weight ? (void *) weight->buffer : NULL,
            weight ? (int) mf_node_in_our_buffer(weight) : -1);
    if (weight != NULL) {
        fprintf(stderr,
                "MetaFlux backend:   ne=%lld,%lld,%lld,%lld data=%p dequant=%p packable=%d\n",
                (long long) weight->ne[0], (long long) weight->ne[1], (long long) weight->ne[2],
                (long long) weight->ne[3], weight->data,
                (void *) mf_dequant_for((uint32_t) weight->type), (int) mf_weight_packable(weight));
    }
    fflush(stderr);
}

const char * mf_mul_mat_rejection_reason(const struct ggml_tensor * node) {
    if (node == NULL || node->op != GGML_OP_MUL_MAT || node->src[0] == NULL || node->src[1] == NULL) {
        return "invalid matmul node";
    }
    const struct ggml_tensor * weight = node->src[0];
    const struct ggml_tensor * activation = node->src[1];
    const char * weight_name = ggml_get_name(weight);
    if (weight_name && strcmp(weight_name, "output.weight") == 0) {
        return "the output projection remains on CPU";
    }
    if (node->type != GGML_TYPE_F32) {
        return "the node is not f32";
    }
    if (activation->type != GGML_TYPE_F32) {
        return "the activation is not f32";
    }
    if (weight->type == GGML_TYPE_F32 || weight->type == GGML_TYPE_F16) {
        return "the weight is not quantized";
    }
    if (!mf_weight_packable(weight)) {
        return "the weight is not packable";
    }
    /* The weight has to live in this backend's buffer: that is what makes the
     * node this backend's to run rather than the CPU's. The activation is not
     * required to be placed yet - the scheduler allocates graph tensors after
     * asking - so only its type and shape are checked here, and the dispatch
     * reads it through ggml's buffer API whichever buffer it lands in. */
    if (!mf_node_in_our_buffer(weight)) {
        return "the weight is not in this backend's buffer";
    }
    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    if (k <= 0 || n <= 0 || activation->ne[0] != k || node->ne[0] != n ||
        node->ne[1] != activation->ne[1] || activation->ne[1] <= 0) {
        return "the shapes do not line up";
    }
    if (activation->ne[2] != 1 || activation->ne[3] != 1 ||
        node->ne[2] != 1 || node->ne[3] != 1) {
        return "higher batch/head dimensions not supported";
    }
    if ((k % 256) != 0 || (n % MF_W_ROW_TILE) != 0 || n > 262144) {
        return "the dimensions miss the kernel granularity";
    }
    /* Both the activation and the result are read and written by the kernels
     * directly, so both must be laid out as the kernels expect. */
    if ((size_t) activation->nb[0] != sizeof(float) || (size_t) node->nb[0] != sizeof(float) ||
        (size_t) activation->nb[1] != (size_t) k * sizeof(float) ||
        (size_t) node->nb[1] != (size_t) n * sizeof(float)) {
        return "the rows or elements are not contiguous";
    }
    return NULL;
}

bool mf_mul_mat_supported(const struct ggml_tensor * node) {
    mf_register_stats();
    const char * reason = mf_mul_mat_rejection_reason(node);
    if (reason && node && node->src[0] && node->src[1]) mf_trace_decision(node, reason);
    return reason == NULL;
}

/* Scratch the dispatch grows on demand: the activation read back, its half
 * representation, the output tile and the split-K partials. */
static float * g_activation_cpu;
static size_t g_activation_capacity;

static void * g_a_cpu;
static uint64_t g_a_va;
static size_t g_a_capacity;
static void * g_c_cpu;
static uint64_t g_c_va;
static size_t g_c_capacity;
static void * g_partials_cpu;
static uint64_t g_partials_va;
static size_t g_partials_capacity;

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
        mf_kfd_bridge_free(*cpu, *capacity);
        *cpu = NULL;
        *capacity = 0;
    }
    if (mf_kfd_bridge_alloc(alloc_bytes, cpu, va) != 0) {
        return false;
    }
    memset(*cpu, 0, alloc_bytes);
    *capacity = alloc_bytes;
    return true;
}

static uint32_t mf_choose_split_k(uint32_t n, uint32_t k) {
    uint32_t split = 1U;
    if (n < 8192U) {
        split = 8U;
    } else if (n < 32768U) {
        split = 4U;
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

struct mf_reduce_args {
    uint64_t c;
    uint64_t c_partial;
    uint64_t bias;
    uint32_t total_elements;
    uint32_t n;
    uint32_t split_k;
    uint32_t epilogue_mode;
};

/* Diagnostic: names the dispatch that is about to run, so a hang can be placed
 * at the last line printed rather than guessed at. */
static void mf_trace_dispatch(const char * what, uint32_t m, uint32_t n, uint32_t k, uint32_t grid_x,
                              uint32_t grid_y) {
    static long budget = -2;
    if (budget == -2) {
        const char * value = getenv("MF_BACKEND_TRACE_DISPATCH");
        budget = (value != NULL) ? atol(value) : 0;
    }
    if (budget <= 0) {
        return;
    }
    budget--;
    fprintf(stderr, "MetaFlux backend: dispatch %s m=%u n=%u k=%u grid=%ux%u\n", what, m, n, k, grid_x,
            grid_y);
    fflush(stderr);
}

/* Audit probe for the decode path: after a GEMV dispatch, recompute a few
 * output elements from the packed weights on the CPU. A mismatch under the
 * interacting configuration localizes the corruption to this kernel's results;
 * a match passes the suspicion to whatever consumes them. */
static void mf_gemv_audit(const struct ggml_tensor * node, const mf_weight_t * weight, uint32_t m) {
    static long budget = -2;
    if (budget == -2) {
        const char * value = getenv("MF_GEMV_AUDIT");
        budget = (value != NULL) ? atol(value) : 0;
    }
    if (budget <= 0) {
        return;
    }
    budget--;
    const struct ggml_tensor * activation = node->src[1];
    const uint32_t k = weight->k;
    const uint32_t n = weight->n;
    const uint16_t * scales = (const uint16_t *) weight->scales_host;
    const uint32_t * packed = (const uint32_t *) weight->packed_host;
    const bool w4 = mf_weights_are_w4();
    const size_t row_floats = (size_t) node->ne[0];
    float worst = 0.0f;
    for (uint32_t pi = 0; pi < 2U; ++pi) {
        const uint32_t probe = pi ? n - 1U : 0U;
        float acc = 0.0f;
        for (uint32_t g = 0; g < k / MF_W_GROUP_SIZE; ++g) {
            const float scale = f16_bits(scales[(size_t) g * n + probe]);
            /* the probe reads the last row's result, so its reference uses the
             * last row of the activation */
            const float * act = (const float *) activation->data + (size_t) (m - 1U) * activation->nb[1] / sizeof(float);
            float group = 0.0f;
            for (uint32_t i = 0; i < MF_W_GROUP_SIZE; ++i) {
                const uint32_t index = g * MF_W_GROUP_SIZE + i;
                int quantized;
                if (w4) {
                    const uint32_t word = packed[(size_t) (index / 8U) * n + probe];
                    quantized = (int) ((word >> (4U * (index % 8U))) & 0x0FU) - 8;
                } else {
                    const uint32_t word = packed[(size_t) (index / 4U) * n + probe];
                    const uint32_t byte = (word >> (8U * (index % 4U))) & 0xFFU;
                    quantized = (int) (uint8_t) byte;
                    if (quantized > 127) {
                        quantized -= 256;
                    }
                }
                /* the kernel reads the activation as halves, so the reference
                 * rounds the same way before multiplying */
                const _Float16 half_act = (_Float16) act[index];
                group += (float) half_act * (float) quantized * scale;
            }
            acc += group;
        }
        const float want = acc;
        const float got = ((const float *) node->data)[(size_t) m * row_floats - row_floats + probe];
        const float rel = (!isfinite(want) || !isfinite(got)) ? INFINITY : fabsf(got - want) / fmaxf(1.0f, fabsf(want));
        if (rel > worst) {
            worst = rel;
        }
    }
    if (worst > 5e-3f) {
        fprintf(stderr,
                "MetaFlux backend: MATMUL AUDIT MISMATCH n=%u k=%u m=%u worst rel=%.4g (w4=%d)\n", n, k, m,
                (double) worst, (int) w4);
        fflush(stderr);
    }
}

bool mf_mul_mat_dispatch(struct ggml_tensor * node) {
    if (!mf_mul_mat_supported(node)) return false;
    struct ggml_tensor * weight_tensor = node->src[0];
    struct ggml_tensor * activation = node->src[1];
    mf_weight_t * weight = mf_weight_get(weight_tensor);
    if (weight == NULL) {
        return false;
    }
    const uint32_t k = weight->k;
    const uint32_t n = weight->n;
    const uint32_t m = (uint32_t) activation->ne[1];

    /* The activation arrives as f32 and the kernels read halves. The cast runs on
     * the device, so nothing has to come back to the host between two nodes and a
     * whole graph can be queued. */
    /* The tiled kernels read whole tiles, so the scratch covers the padded row
     * count and the padding rows stay zero. */
    const uint32_t tiled_m = ((m + MF_W_ROW_TILE - 1U) / MF_W_ROW_TILE) * MF_W_ROW_TILE;
    const uint64_t cast = mf_kfd_bridge_get_kernel_object("cast_f32_to_f16");
    if (cast == 0 || !mf_ensure_scratch(&g_a_cpu, &g_a_va, &g_a_capacity,
                                        (size_t) tiled_m * k * sizeof(uint16_t))) {
        return false;
    }
    if (tiled_m > m) {
        memset((uint16_t *) g_a_cpu + (size_t) m * k, 0,
               (size_t) (tiled_m - m) * k * sizeof(uint16_t));
    }
    uint64_t activation_va = 0;
    uint64_t node_va = 0;
    if (!mf_tensor_address(activation, &activation_va) || !mf_tensor_address(node, &node_va)) {
        return false;
    }
    struct mf_cast_args {
        uint64_t dst;
        uint64_t src;
        uint32_t n;
        uint32_t pad;
    } cast_args;
    memset(&cast_args, 0, sizeof(cast_args));
    cast_args.dst = g_a_va;
    cast_args.src = activation_va;
    cast_args.n = m * k;
    const uint32_t cast_groups = ((m * k) + 1023U) / 1024U;
    if (!mf_queue_launch(cast, &cast_args, sizeof(cast_args), cast_groups * 256U, 1U, 1U, 256U, 1U, 1U, 0U)) {
        return false;
    }

    /* A batched pass covers a whole tile block, so it is used whenever the row
     * count reaches one tile: the kernel writes the padded tile into scratch, and
     * after the graph's single wait the m real rows are copied out. A prompt pass
     * is one graph, so that copy happens once per prompt rather than per node. */
    const bool batched = m >= MF_W_WMMA_MIN_M;
    const bool w4 = mf_weights_are_w4();
    const double gpu_launch_start = mf_now();
    if (batched) {
        const char * const kernel_name = w4 ? "gemm_wmma_w4a16" : "gemm_wmma_w8a16";
        const uint64_t kernel = mf_kfd_bridge_get_kernel_object(kernel_name);
        const uint32_t wmma_lds = mf_kfd_bridge_get_kernel_group_segment_size(kernel_name);
        if (kernel == 0) {
            return false;
        }
        if (!mf_ensure_scratch(&g_c_cpu, &g_c_va, &g_c_capacity,
                               (size_t) tiled_m * n * sizeof(float))) {
            return false;
        }
        if (tiled_m > m) {
            memset((float *) g_c_cpu + (size_t) m * n, 0,
                   (size_t) (tiled_m - m) * n * sizeof(float));
        }
        struct mf_wmma_args args;
        memset(&args, 0, sizeof(args));
        args.c = g_c_va;
        args.a = g_a_va;
        args.b_packed = weight->packed_va;
        args.scales = weight->scales_va;
        args.m = tiled_m;
        args.n = n;
        args.k = k;
        args.group_size = MF_W_GROUP_SIZE;
        const uint32_t gx = ((n + MF_W_ROW_TILE - 1U) / MF_W_ROW_TILE) * MF_W_GEMV_THREADS;
        const uint32_t gy = tiled_m / MF_W_ROW_TILE;
        if (!mf_queue_launch(kernel, &args, sizeof(args), gx, gy, 1U, MF_W_GEMV_THREADS, 1U, 1U, wmma_lds)) {
            return false;
        }
        /* The padded tile lives until the graph's wait; only then may it be read.
         * The copy below runs in graph order after that wait - the queue's flush
         * happens once at the end of the graph, so this copy must wait with it.
         * Registering the copy as a second pass keeps the ordering explicit. */
        mf_queue_flush();
        const float * tile = (const float *) g_c_cpu;
        for (uint32_t r = 0; r < m; ++r) {
            memcpy((char *) node->data + (size_t) r * node->nb[1], tile + (size_t) r * n,
                   (size_t) n * sizeof(float));
        }
        mf_gemv_audit(node, weight, m);
        g_prefill_dispatches++;
    } else {
        /* The nibble decode kernel covers four columns per thread, so its grid is
         * a quarter as wide as the byte kernel's. */
        const char * const kernel_name = w4 ? "gemv_w4a16_nibble_x4_split_k" : "gemv_w8a16_split_k";
        const uint64_t kernel = mf_kfd_bridge_get_kernel_object(kernel_name);
        const uint64_t reduce = mf_kfd_bridge_get_kernel_object("split_k_reduce");
        const uint32_t gemv_lds = mf_kfd_bridge_get_kernel_group_segment_size(kernel_name);
        const uint32_t reduce_lds = mf_kfd_bridge_get_kernel_group_segment_size("split_k_reduce");
        const uint32_t split_k = mf_choose_split_k(n, k);
        if (kernel == 0 || split_k == 0) {
            return false;
        }
        if (split_k > 1U) {
            if (reduce == 0 || !mf_ensure_scratch(&g_partials_cpu, &g_partials_va, &g_partials_capacity,
                                                  (size_t) split_k * n * m * sizeof(float))) {
                return false;
            }
        }
        const uint32_t columns_per_thread = w4 ? 4U : 1U;
        const uint32_t gx = (((n + columns_per_thread - 1U) / columns_per_thread +
                              MF_W_GEMV_THREADS - 1U) / MF_W_GEMV_THREADS) * MF_W_GEMV_THREADS;
        const uint32_t gx_reduce = (((n + 3U) / 4U + MF_W_GEMV_THREADS - 1U) / MF_W_GEMV_THREADS) *
                                   MF_W_GEMV_THREADS;
        for (uint32_t r = 0; r < m; ++r) {
            const uint64_t row_out = node_va + (uint64_t) r * n * sizeof(float);
            const uint64_t row_partials = (split_k > 1U)
                ? g_partials_va + (uint64_t) r * split_k * n * sizeof(float)
                : row_out;
            struct mf_gemv_args args;
            memset(&args, 0, sizeof(args));
            args.c_partial = row_partials;
            args.a = g_a_va + (uint64_t) r * k * sizeof(uint16_t);
            args.b_packed = weight->packed_va;
            args.scales = weight->scales_va;
            args.n = n;
            args.k = k;
            args.split_k = split_k;
            args.group_size = MF_W_GROUP_SIZE;
            if (!mf_queue_launch(kernel, &args, sizeof(args), gx, split_k, 1U, MF_W_GEMV_THREADS, 1U, 1U,
                                 gemv_lds)) {
                return false;
            }
            if (split_k > 1U) {
                struct mf_reduce_args reduce_args;
                memset(&reduce_args, 0, sizeof(reduce_args));
                reduce_args.c = row_out;
                reduce_args.c_partial = row_partials;
                reduce_args.bias = 0;
                reduce_args.total_elements = n;
                reduce_args.n = n;
                reduce_args.split_k = split_k;
                if (!mf_queue_launch(reduce, &reduce_args, sizeof(reduce_args), gx_reduce, 1U, 1U,
                                     MF_W_GEMV_THREADS, 1U, 1U, reduce_lds)) {
                    return false;
                }
            }
        }
        mf_queue_flush();
        mf_gemv_audit(node, weight, m);
        g_decode_dispatches++;
    }
    g_gpu_seconds += (mf_now() - gpu_launch_start);
    if (getenv("MF_REPO_ROUTE_TRACE")) fprintf(stderr, "MF_ROUTE_DISPATCH w4=%d m=%u n=%u k=%u\n", mf_weights_are_w4(), m, n, k);
    return true;
}

const void * mf_activation_scratch_ptr(size_t * out_capacity) {
    if (out_capacity != NULL) {
        *out_capacity = g_a_capacity;
    }
    return g_a_cpu;
}

uint64_t mf_activation_scratch_va(void) {
    return g_a_va;
}
