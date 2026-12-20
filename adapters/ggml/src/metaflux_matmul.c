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
#include "metaflux_compute.h"
#include "metaflux_quant.h"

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

#define MF_W_GROUP_SIZE   32U
#define MF_W_ROW_TILE     128U
#define MF_W_GEMV_THREADS 256U
#define MF_W_WMMA_MIN_M   16U
#define MF_W_CHUNK_SHIFT  8U
#define MF_W_CHUNK_SIZE   (1U << MF_W_CHUNK_SHIFT)
#define MF_W_CHUNK_MASK   (MF_W_CHUNK_SIZE - 1U)
#define MF_W_INIT_HASH    1024U

typedef void (*mf_dequant_fn)(const void *, float *, int64_t);

typedef struct {
    const void *src_data;
    uint32_t type;
    mf_compute_weight math;
} mf_weight_t;

/* Chunked stable-address table + dynamic open-addressed hash index:
 * pointers returned by mf_weight_get() NEVER move on growth, supporting
 * arbitrarily large models (70B+, MoE) with zero static weight ceiling. */
static mf_weight_t ** g_weight_chunks = NULL;
static size_t g_weight_chunk_count = 0;
static size_t g_weight_chunk_cap = 0;
static uint32_t * g_weight_hash = NULL; /* 0 = empty, else index + 1 */
static size_t g_weight_hash_slots = 0;
static size_t g_weight_count = 0;
static uint64_t g_weight_generation;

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

static inline mf_weight_t * mf_weight_at(size_t idx) {
    return &g_weight_chunks[idx >> MF_W_CHUNK_SHIFT][idx & MF_W_CHUNK_MASK];
}

static inline size_t mf_weight_hash_key(const void * data, size_t slots) {
    const uintptr_t p = (uintptr_t) data >> 6;
    return (size_t) ((p * UINT64_C(2654435761)) & (slots - 1U));
}

static void mf_weight_table_clear(void) {
    for (size_t i = 0; i < g_weight_count; ++i) {
        mf_weight_t * entry = mf_weight_at(i);
        mf_compute_release_weight(&entry->math);
        memset(entry, 0, sizeof(*entry));
    }
    if (g_weight_hash != NULL && g_weight_hash_slots > 0) {
        memset(g_weight_hash, 0, g_weight_hash_slots * sizeof(g_weight_hash[0]));
    }
    g_weight_count = 0;
}

static bool mf_weight_hash_grow(size_t new_slots) {
    uint32_t * table = (uint32_t *) calloc(new_slots, sizeof(uint32_t));
    if (table == NULL) {
        return false;
    }
    for (size_t i = 0; i < g_weight_count; ++i) {
        const mf_weight_t * entry = mf_weight_at(i);
        size_t slot = mf_weight_hash_key(entry->src_data, new_slots);
        while (table[slot] != 0U) {
            slot = (slot + 1U) & (new_slots - 1U);
        }
        table[slot] = (uint32_t) (i + 1U);
    }
    free(g_weight_hash);
    g_weight_hash = table;
    g_weight_hash_slots = new_slots;
    return true;
}

static bool mf_weight_table_ensure_slot(void) {
    const size_t needed_chunks = (g_weight_count >> MF_W_CHUNK_SHIFT) + 1U;
    if (needed_chunks > g_weight_chunk_count) {
        if (needed_chunks > g_weight_chunk_cap) {
            const size_t new_cap = g_weight_chunk_cap ? g_weight_chunk_cap * 2U : 8U;
            mf_weight_t ** grown = (mf_weight_t **) realloc(g_weight_chunks, new_cap * sizeof(mf_weight_t *));
            if (grown == NULL) {
                return false;
            }
            g_weight_chunks = grown;
            g_weight_chunk_cap = new_cap;
        }
        mf_weight_t * chunk = (mf_weight_t *) calloc(MF_W_CHUNK_SIZE, sizeof(mf_weight_t));
        if (chunk == NULL) {
            return false;
        }
        g_weight_chunks[g_weight_chunk_count++] = chunk;
    }
    if (g_weight_hash_slots == 0) {
        if (!mf_weight_hash_grow(MF_W_INIT_HASH)) {
            return false;
        }
    } else if ((g_weight_count + 1U) * 10U > g_weight_hash_slots * 7U) {
        if (!mf_weight_hash_grow(g_weight_hash_slots * 2U)) {
            return false;
        }
    }
    return true;
}

/* Half bits, so the scales have the representation the kernel reads. */
static mf_weight_t * mf_weight_lookup(const struct ggml_tensor * tensor) {
    if (tensor == NULL || tensor->data == NULL || g_weight_hash == NULL || g_weight_hash_slots == 0) {
        return NULL;
    }
    const uint32_t k = (uint32_t) tensor->ne[0];
    const uint32_t n = (uint32_t) tensor->ne[1];
    const uint32_t type = (uint32_t) tensor->type;
    size_t slot = mf_weight_hash_key(tensor->data, g_weight_hash_slots);
    for (size_t probe = 0; probe < g_weight_hash_slots; ++probe) {
        const uint32_t tag = g_weight_hash[slot];
        if (tag == 0U) {
            return NULL;
        }
        mf_weight_t * entry = mf_weight_at((size_t) (tag - 1U));
        if (entry->src_data == tensor->data && entry->math.k == k &&
            entry->math.n == n && entry->type == type) {
            return entry;
        }
        slot = (slot + 1U) & (g_weight_hash_slots - 1U);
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
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    if ((k % 64) != 0 || (n % MF_W_ROW_TILE) != 0 || n > 262144) {
        return false;
    }
#else
    if ((k % 256) != 0 || (n % MF_W_ROW_TILE) != 0 || n > 262144) {
        return false;
    }
#endif
    return mf_dequant_for((uint32_t) tensor->type) != NULL;
}

/* Packs on first use. A client that writes weights straight into a host buffer
 * never calls the buffer's set_tensor, so the pack cannot depend on that hook. */
static mf_weight_t * mf_weight_get(struct ggml_tensor * tensor) {
    const uint64_t generation = mf_kfd_bridge_generation();
    if (!generation) return NULL;
    if (g_weight_generation != generation) {
        mf_weight_table_clear();
        g_weight_generation = generation;
    }
    if (!mf_weight_packable(tensor) || tensor->data == NULL) {
        return NULL;
    }
    mf_weight_t * existing = mf_weight_lookup(tensor);
    if (existing != NULL) {
        return existing;
    }
    if (!mf_weight_table_ensure_slot()) {
        return NULL;
    }
    mf_register_stats();
    const double pack_started = mf_now();
    mf_weight_t entry;
    memset(&entry, 0, sizeof(entry));
    entry.src_data = tensor->data;
    entry.type = (uint32_t) tensor->type;
    bool packed = false;
    if (mf_compute_weights_are_w4() &&
        (tensor->type == GGML_TYPE_Q4_K || tensor->type == GGML_TYPE_Q6_K)) {
        uint64_t src_va = 0;
        if (mf_tensor_address(tensor, &src_va)) {
            const uint32_t fmt = (tensor->type == GGML_TYPE_Q4_K) ? MF_PACK_SRC_Q4_K : MF_PACK_SRC_Q6_K;
            packed = mf_compute_pack_weight_gpu(fmt, src_va, tensor->nb[1],
                                                (uint32_t) tensor->ne[0], (uint32_t) tensor->ne[1],
                                                &entry.math);
        }
    }
    if (!packed && !mf_compute_pack_weight(tensor->data, tensor->nb[1], (uint32_t) tensor->ne[0],
        (uint32_t) tensor->ne[1], mf_dequant_for((uint32_t) tensor->type), &entry.math)) {
        return NULL;
    }
    const size_t idx = g_weight_count;
    mf_weight_t * dst = mf_weight_at(idx);
    *dst = entry;
    size_t slot = mf_weight_hash_key(entry.src_data, g_weight_hash_slots);
    while (g_weight_hash[slot] != 0U) {
        slot = (slot + 1U) & (g_weight_hash_slots - 1U);
    }
    g_weight_hash[slot] = (uint32_t) (idx + 1U);
    g_weight_count++;
    g_packed_weights++;
    g_pack_seconds += mf_now() - pack_started;
    return dst;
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
    if (weight_name && strcmp(weight_name, "output.weight") == 0 && !mf_gpu_compute_enabled()) {
        return "the output projection remains on CPU";
    }
    if (mf_affine_weight_selected(weight) &&
        weight->type!=GGML_TYPE_Q4_K && weight->type!=GGML_TYPE_Q6_K)
        return "the precision-preserving GPU route requires Q4_K or Q6_K";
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
    if ((k % 64) != 0 || (n % MF_W_ROW_TILE) != 0 || n > 262144) {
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
    const uint32_t k = weight->math.k;
    const uint32_t n = weight->math.n;
    const uint16_t * scales = (const uint16_t *) weight->math.scales_host;
    const uint32_t * packed = (const uint32_t *) weight->math.packed_host;
    const bool w4 = mf_compute_weights_are_w4();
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
                    const uint32_t p = index % 8U;
#ifdef METAFLUX_GGML_BACKEND_VULKAN
                    const uint32_t sh = ((p & 1U) ? 16U : 0U) + ((p >> 1U) * 4U);
#else
                    const uint32_t sh = 4U * p;
#endif
                    quantized = (int) ((word >> sh) & 0x0FU) - 8;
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

bool mf_mul_mat_dispatch(struct ggml_tensor *node) {
    return mf_mul_mat_dispatch_versioned(node,0);
}

bool mf_mul_mat_dispatch_versioned(struct ggml_tensor *node, uint64_t version) {
    return mf_mul_mat_dispatch_fused_bias(node, version, NULL, node);
}

bool mf_mul_mat_dispatch_fused_bias(struct ggml_tensor *node, uint64_t version,
                                    struct ggml_tensor *bias, struct ggml_tensor *dst) {
    if (!mf_mul_mat_supported(node) || dst == NULL) return false;
    if (mf_affine_weight_selected(node->src[0])) {
        if (bias != NULL || dst != node) return false;
        return mf_affine_matmul_versioned(node, version);
    }
    mf_weight_t *weight=mf_weight_get(node->src[0]);
    if (!weight) return false;
    mf_compute_matmul_request request={0};
    request.weight=&weight->math;
    request.m=(uint32_t)node->src[1]->ne[1];
    request.output_cpu=dst->data;
    request.output_row_stride=dst->nb[1];
    uint64_t bias_va = 0U;
    if (!mf_tensor_address(node->src[1],&request.activation_va) ||
        !mf_tensor_address(dst,&request.output_va) ||
        (bias != NULL && !mf_tensor_address(bias, &bias_va))) return false;
    mf_compute_matmul_result result;
    if (bias != NULL) {
        const mf_compute_fused_matmul fused={request,version,bias_va};
        if (!mf_adapter_compute(MF_COMPUTE_GEMM,&fused,sizeof(fused),&result,sizeof(result))) return false;
    } else {
        const mf_compute_versioned_matmul prepared={request,version};
        if (!mf_adapter_compute(MF_COMPUTE_GEMM,&prepared,sizeof(prepared),&result,sizeof(result))) return false;
        mf_gemv_audit(node,weight,request.m);
    }
    if (result.batched) ++g_prefill_dispatches; else ++g_decode_dispatches;
    g_gpu_seconds+=result.gpu_seconds;
    static int route_trace_cached = -1;
    if (route_trace_cached < 0) route_trace_cached = getenv("MF_REPO_ROUTE_TRACE") != NULL ? 1 : 0;
    if (route_trace_cached) fprintf(stderr,"MF_ROUTE_DISPATCH w4=%d m=%u n=%u k=%u bias=%d\n",
        mf_compute_weights_are_w4(),request.m,weight->math.n,weight->math.k, bias != NULL ? 1 : 0);
    return true;
}

bool mf_mul_mat_dispatch_ffn_swiglu(struct ggml_tensor *gate_node, struct ggml_tensor *up_node,
                                    struct ggml_tensor *glu_node, uint64_t in_version,
                                    uint64_t out_version, bool output_f16) {
    if (!mf_mul_mat_supported(gate_node) || !mf_mul_mat_supported(up_node) || !glu_node) return false;
    if (mf_affine_weight_selected(gate_node->src[0]) || mf_affine_weight_selected(up_node->src[0])) {
#ifdef METAFLUX_GGML_BACKEND_VULKAN
        if (mf_affine_weight_selected(gate_node->src[0]) && mf_affine_weight_selected(up_node->src[0])) {
            if (!mf_affine_ffn_swiglu(gate_node, up_node, glu_node, in_version, out_version, output_f16)) {
                return false;
            }
            g_prefill_dispatches += 2;
            return true;
        }
#endif
        return false;
    }
    mf_weight_t *w_gate = mf_weight_get(gate_node->src[0]);
    mf_weight_t *w_up = mf_weight_get(up_node->src[0]);
    if (!w_gate || !w_up || !w_gate->math.w4 || !w_up->math.w4) return false;
    mf_compute_ffn_swiglu_request request = {0};
    request.gate_weight = &w_gate->math;
    request.up_weight = &w_up->math;
    request.m = (uint32_t)gate_node->src[1]->ne[1];
    request.output_f16 = output_f16 ? 1U : 0U;
    request.input_version = in_version;
    request.output_version = out_version;
    if (!mf_tensor_address(gate_node->src[1], &request.activation_va) ||
        !mf_tensor_address(glu_node, &request.output_va)) return false;
    mf_compute_matmul_result result;
    if (!mf_adapter_compute(MF_COMPUTE_FFN, &request, sizeof(request), &result, sizeof(result))) return false;
    if (result.batched) g_prefill_dispatches += 2; else g_decode_dispatches += 2;
    g_gpu_seconds += result.gpu_seconds;
    return true;
}

bool mf_mul_mat_dispatch_qkv(struct ggml_tensor * const mm_nodes[3],
                             struct ggml_tensor * const bias_nodes[3],
                             struct ggml_tensor * const dst_nodes[3],
                             const uint64_t dst_override_va[3],
                             uint32_t proj_count, uint32_t f16_out_mask, uint64_t in_version) {
    if ((proj_count != 2U && proj_count != 3U) || !mm_nodes[0] || !dst_nodes[0]) return false;
    mf_compute_matmul_qkv_request req = {0};
    req.m = (uint32_t)mm_nodes[0]->src[1]->ne[1];
    req.proj_count = proj_count | ((f16_out_mask & 7U) << 8U);
    req.input_version = in_version;
    if (!mf_tensor_address(mm_nodes[0]->src[1], &req.activation_va)) return false;
    for (uint32_t p = 0U; p < proj_count; ++p) {
        if (!mm_nodes[p] || !dst_nodes[p] || !mf_mul_mat_supported(mm_nodes[p]) ||
            mf_affine_weight_selected(mm_nodes[p]->src[0])) {
            return false;
        }
        mf_weight_t * w = mf_weight_get(mm_nodes[p]->src[0]);
        if (!w || !w->math.w4) return false;
        req.weights[p] = &w->math;
        if (dst_override_va != NULL && dst_override_va[p] != 0ULL) {
            req.output_va[p] = dst_override_va[p];
        } else if (!mf_tensor_address(dst_nodes[p], &req.output_va[p])) {
            return false;
        }
        if (bias_nodes[p] != NULL && !mf_tensor_address(bias_nodes[p], &req.bias_va[p])) {
            return false;
        }
    }
    mf_compute_matmul_result result;
    if (!mf_adapter_compute(MF_COMPUTE_FFN, &req, sizeof(req), &result, sizeof(result))) {
        return false;
    }
    if (result.batched) g_prefill_dispatches += proj_count; else g_decode_dispatches += proj_count;
    g_gpu_seconds += result.gpu_seconds;
    return true;
}

bool mf_mul_mat_dispatch_residual_norm(struct ggml_tensor *mm_node, struct ggml_tensor *add_node,
                                       struct ggml_tensor *norm_node, struct ggml_tensor *mul_node,
                                       struct ggml_tensor *residual_in, struct ggml_tensor *gamma,
                                       uint64_t in_version, uint64_t out_version, bool output_f16) {
    if (!mf_mul_mat_supported(mm_node) || !add_node || !norm_node || !mul_node || !residual_in || !gamma) return false;
    if (mf_affine_weight_selected(mm_node->src[0])) return false;
    mf_weight_t *weight = mf_weight_get(mm_node->src[0]);
    if (!weight || !weight->math.w4) return false;
    mf_compute_matmul_residual_norm_request req = {0};
    req.request.weight = &weight->math;
    req.request.m = (uint32_t)mm_node->src[1]->ne[1];
    req.request.output_cpu = add_node->data;
    req.request.output_row_stride = add_node->nb[1];
    req.input_version = in_version;
    req.output_version = out_version;
    memcpy(&req.eps, &norm_node->op_params[0], sizeof(req.eps));
    req.output_f16 = output_f16 ? 1U : 0U;
    if (!mf_tensor_address(mm_node->src[1], &req.request.activation_va) ||
        !mf_tensor_address(add_node, &req.request.output_va) ||
        !mf_tensor_address(residual_in, &req.residual_in) ||
        !mf_tensor_address(add_node, &req.residual_out) ||
        !mf_tensor_address(gamma, &req.gamma) ||
        !mf_tensor_address(mul_node, &req.norm_out)) {
        return false;
    }
    mf_compute_matmul_result result;
    if (!mf_adapter_compute(MF_COMPUTE_GEMM, &req, sizeof(req), &result, sizeof(result))) return false;
    if (result.batched) ++g_prefill_dispatches; else ++g_decode_dispatches;
    g_gpu_seconds += result.gpu_seconds;
    return true;
}
const void *mf_activation_scratch_ptr(size_t *capacity) { return mf_compute_activation_scratch(capacity); }
uint64_t mf_activation_scratch_va(void) { return mf_compute_activation_scratch_va(); }
