/* Rotation, gated-linear-unit and attention dispatch for the MetaFlux ggml
 * backend.
 *
 * These are the families that keep an offloaded layer from being split across
 * two backends: the matmul, the normalization and the elementwise work already
 * run here, and with these the whole layer does, so the client stops copying
 * state back and forth at a boundary inside every layer.
 *
 * A graph tensor is read through its own pointer: this backend's buffer type and
 * the CPU's are both host memory, so no placement the scheduler can choose is
 * out of reach. The attention kernel carries grouped-query heads, an f16
 * key/value cache and its own softmax accumulator; the rotation builds its
 * cosine and sine table on the host with the same formula the reference uses, so
 * the device rotates by exactly those angles.
 */

#include "metaflux_ops.h"
#include "ggml-backend.h"

#include "kfd_driver_bridge.h"
#include "metaflux_queue.h"

#include <math.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define MF_OP_GROUP_SIZE 128U
#define MF_ATTN_MAX_KV 4096U

static inline float f16_bits(uint16_t bits) {
    _Float16 half;
    memcpy(&half, &bits, sizeof(half));
    return (float) half;
}

static void mf_attn_audit(const struct ggml_tensor * node, uint32_t d, uint32_t n_kv, uint32_t n_head,
                          uint32_t n_head_kv, uint32_t n_q, float scale);

/* A cheap checksum over a tensor's bytes, to tell whether the inputs the kernel
 * should have read are the same bytes the CPU sees when auditing them. */
static uint64_t mf_hash_bytes(const void * data, size_t bytes) {
    const unsigned char * p = (const unsigned char *) data;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i + 8 <= bytes; i += 8) {
        uint64_t v;
        memcpy(&v, p + i, sizeof(v));
        h = (h ^ v) * 1099511628211ULL;
    }
    return h;
}

static uint64_t g_attn_hash_k_before;
static uint64_t g_attn_hash_v_before;
static uint64_t g_attn_hash_q_before;

/* Register the complete backing allocation for a tensor view. KV tensors expose
 * a growing logical length while their buffer is fixed; mapping only
 * ggml_nbytes(view) forces an unlock/relock on every decode step and can leave
 * the queue with a stale page mapping. */
static size_t mf_tensor_mapping_bytes(const struct ggml_tensor * tensor) {
    if (tensor == NULL || tensor->buffer == NULL || tensor->data == NULL) {
        return 0;
    }
    const uintptr_t base = (uintptr_t)ggml_backend_buffer_get_base(tensor->buffer);
    const uintptr_t data = (uintptr_t)tensor->data;
    const size_t capacity = ggml_backend_buffer_get_size(tensor->buffer);
    if (data < base || data - base >= capacity) {
        return 0;
    }
    return capacity - (size_t)(data - base);
}

static float mf_op_param_f32(const struct ggml_tensor * node, int index) {
    float value = 0.0f;
    memcpy(&value, &node->op_params[index], sizeof(value));
    return value;
}

/* ------------------------------------------------------------- rotation */

static bool mf_rope_shape(const struct ggml_tensor * node, uint32_t * rows, uint32_t * n_head,
                          uint32_t * n_dims, uint32_t * n_tokens, float * freq_base, float * freq_scale,
                          float * attn_factor) {
    if (node == NULL || node->op != GGML_OP_ROPE || node->src[0] == NULL || node->src[1] == NULL) {
        return false;
    }
    const struct ggml_tensor * x = node->src[0];
    const struct ggml_tensor * positions = node->src[1];
    if (node->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || positions->type != GGML_TYPE_I32) {
        return false;
    }
    /* Frequency factors change the table per pair, and a partial rotation leaves a
     * tail to copy; neither is matched. */
    if (node->src[2] != NULL) {
        return false;
    }
    const int32_t mode = node->op_params[2];
    const int32_t n_dims_param = node->op_params[1];
    if (mode != GGML_ROPE_TYPE_NEOX || n_dims_param <= 0 || (n_dims_param % 2) != 0) {
        return false;
    }
    if ((int64_t) n_dims_param != x->ne[0] || x->ne[2] < 1 || x->ne[3] != 1) {
        return false;
    }
    if (node->ne[0] != x->ne[0] || node->ne[1] != x->ne[1] || node->ne[2] != x->ne[2] ||
        node->ne[3] != x->ne[3]) {
        return false;
    }
    if (positions->ne[0] < x->ne[2] || positions->nb[0] != sizeof(int32_t)) {
        return false;
    }
    const size_t head_bytes = (size_t) x->ne[0] * sizeof(float);
    if ((size_t) x->nb[0] != sizeof(float) || (size_t) node->nb[0] != sizeof(float) ||
        (size_t) x->nb[1] != head_bytes || (size_t) node->nb[1] != head_bytes ||
        (size_t) x->nb[2] != head_bytes * (size_t) x->ne[1] ||
        (size_t) node->nb[2] != head_bytes * (size_t) node->ne[1]) {
        return false;
    }
    if (mf_op_param_f32(node, 7) != 0.0f) {
        return false;
    }
    *rows = (uint32_t) (x->ne[1] * x->ne[2]);
    *n_head = (uint32_t) x->ne[1];
    *n_dims = (uint32_t) n_dims_param;
    *n_tokens = (uint32_t) x->ne[2];
    *freq_base = mf_op_param_f32(node, 5);
    *freq_scale = mf_op_param_f32(node, 6);
    *attn_factor = mf_op_param_f32(node, 8);
    return true;
}

/* The table the reference's own rotation uses: theta starts at the position and is
 * multiplied by freq_base^(-2/n_dims) after every pair. */
static void mf_build_rope_table(float * table, uint32_t n_tokens, uint32_t n_dims,
                                const int32_t * positions, float freq_base, float freq_scale,
                                float attn_factor) {
    const float theta_scale = powf(freq_base, -2.0f / (float) n_dims);
    const uint32_t pairs = n_dims / 2U;
    for (uint32_t token = 0; token < n_tokens; ++token) {
        float theta = (float) positions[token];
        for (uint32_t j = 0; j < pairs; ++j) {
            const float theta_interp = freq_scale * theta;
            table[(size_t) token * n_dims + 2U * j] = cosf(theta_interp) * attn_factor;
            table[(size_t) token * n_dims + 2U * j + 1U] = sinf(theta_interp) * attn_factor;
            theta *= theta_scale;
        }
    }
}

static bool mf_rope_dispatch(struct ggml_tensor * node) {
    uint32_t rows = 0, n_head = 0, n_dims = 0, n_tokens = 0;
    float freq_base = 0.0f, freq_scale = 0.0f, attn_factor = 0.0f;
    if (!mf_rope_shape(node, &rows, &n_head, &n_dims, &n_tokens, &freq_base, &freq_scale, &attn_factor)) {
        return false;
    }
    const struct ggml_tensor * x = node->src[0];
    if (node->data == NULL || x->data == NULL || node->src[1]->data == NULL) {
        return false;
    }
    const size_t rotated_bytes = (size_t) x->ne[0] * (size_t) x->ne[1] * (size_t) x->ne[2] * sizeof(float);
    /* In place is the common case and is safe per pair; a partial overlap is not. */
    if (node->data != x->data &&
        !((const char *) node->data + rotated_bytes <= (const char *) x->data ||
          (const char *) x->data + rotated_bytes <= (const char *) node->data)) {
        return false;
    }
    const uint64_t kernel = mf_kfd_bridge_get_kernel_object("rope_neox_f32");
    if (kernel == 0) {
        return false;
    }
    static float * table_cpu;
    static uint64_t table_va;
    static size_t table_capacity;
    const size_t needed = (size_t) n_tokens * n_dims * sizeof(float);
    if (table_cpu == NULL || table_capacity < needed) {
        if (table_cpu != NULL) {
            mf_kfd_bridge_free(table_cpu, table_capacity);
            table_cpu = NULL;
        }
        if (mf_kfd_bridge_alloc(needed, (void **) &table_cpu, &table_va) != 0) {
            return false;
        }
        table_capacity = needed;
    }
    mf_build_rope_table(table_cpu, n_tokens, n_dims, (const int32_t *) node->src[1]->data, freq_base,
                        freq_scale, attn_factor);

    uint64_t dst_va = 0, src_va = 0;
    if (mf_kfd_bridge_register_host_range(node->data, ggml_nbytes(node), &dst_va) != 0 ||
        mf_kfd_bridge_register_host_range(node->src[0]->data, ggml_nbytes(node->src[0]), &src_va) != 0) {
        return false;
    }
    struct {
        uint64_t dst;
        uint64_t src;
        uint64_t table;
        uint32_t rows;
        uint32_t n_head;
        uint32_t head_dim;
        uint32_t n_dims;
    } args;
    memset(&args, 0, sizeof(args));
    args.dst = dst_va;
    args.src = src_va;
    args.table = table_va;
    args.rows = rows;
    args.n_head = n_head;
    args.head_dim = (uint32_t) node->ne[0];
    args.n_dims = n_dims;
    const uint32_t work = rows * (n_dims / 2U);
    const uint32_t groups = (work + 255U) / 256U;
    return mf_queue_launch(kernel, &args, sizeof(args), groups * 256U, 1U, 1U, 256U, 1U, 1U, 0U);
}

/* ------------------------------------------------------- gated linear unit */

static bool mf_glu_shape(const struct ggml_tensor * node, uint32_t * elements) {
    if (node == NULL || node->op != GGML_OP_GLU || node->src[0] == NULL || node->src[1] == NULL) {
        return false;
    }
    const struct ggml_tensor * a = node->src[0];
    const struct ggml_tensor * b = node->src[1];
    /* Only the two-source silu-gated form is matched; the single-source split form
     * has a different indexing rule. */
    if (node->op_params[0] != GGML_GLU_OP_SWIGLU || node->op_params[1] != 0) {
        return false;
    }
    if (node->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return false;
    }
    if (a->ne[0] != b->ne[0] || node->ne[0] != a->ne[0] || node->ne[1] != a->ne[1] ||
        a->ne[1] != b->ne[1] || a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) {
        return false;
    }
    const size_t row_bytes = (size_t) a->ne[0] * sizeof(float);
    if ((size_t) a->nb[1] != row_bytes || (size_t) b->nb[1] != row_bytes ||
        (size_t) node->nb[1] != row_bytes) {
        return false;
    }
    /* Placement and overlap are decided at dispatch; the scheduler asks before
     * the graph's tensors exist. */
    *elements = (uint32_t) (a->ne[0] * a->ne[1]);
    return true;
}

static bool mf_glu_ranges_ok(const struct ggml_tensor * node) {
    const struct ggml_tensor * a = node->src[0];
    const struct ggml_tensor * b = node->src[1];
    if (node->data == NULL || a->data == NULL || b->data == NULL) {
        return false;
    }
    const size_t bytes = (size_t) a->ne[0] * (size_t) a->ne[1] * sizeof(float);
    return ((const char *) node->data + bytes <= (const char *) a->data ||
            (const char *) a->data + bytes <= (const char *) node->data) &&
           ((const char *) node->data + bytes <= (const char *) b->data ||
            (const char *) b->data + bytes <= (const char *) node->data);
}

static bool mf_glu_dispatch(struct ggml_tensor * node) {
    uint32_t elements = 0;
    if (!mf_glu_shape(node, &elements) || elements == 0 || !mf_glu_ranges_ok(node)) {
        return false;
    }
    const uint64_t kernel = mf_kfd_bridge_get_kernel_object("glu_silu_mul_f32");
    if (kernel == 0) {
        return false;
    }
    uint64_t c = 0, a = 0, b = 0;
    const size_t bytes = (size_t) elements * sizeof(float);
    if (mf_kfd_bridge_register_host_range(node->data, bytes, &c) != 0 ||
        mf_kfd_bridge_register_host_range(node->src[0]->data, bytes, &a) != 0 ||
        mf_kfd_bridge_register_host_range(node->src[1]->data, bytes, &b) != 0) {
        return false;
    }
    struct {
        uint64_t c;
        uint64_t a;
        uint64_t b;
        uint32_t n;
        uint32_t pad;
    } args;
    memset(&args, 0, sizeof(args));
    args.c = c;
    args.a = a;
    args.b = b;
    args.n = elements;
    const uint32_t groups = (elements + 255U) / 256U;
    return mf_kfd_bridge_launch_kernel(kernel, &args, sizeof(args), groups * 256U, 1U, 1U, 256U, 1U, 1U,
                                       0U, 1) != 0;
}

/* -------------------------------------------------------------- attention */

static bool mf_attn_shape(const struct ggml_tensor * node, uint32_t * d, uint32_t * n_kv,
                          uint32_t * n_head, uint32_t * n_head_kv, uint32_t * n_q, uint32_t * mask_pass,
                          float * scale) {
    if (node == NULL || node->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const struct ggml_tensor * q = node->src[0];
    const struct ggml_tensor * k = node->src[1];
    const struct ggml_tensor * v = node->src[2];
    const struct ggml_tensor * mask = node->src[3];
    if (q == NULL || k == NULL || v == NULL || node->src[4] != NULL) {
        return false;
    }
    if (node->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 ||
        v->type != GGML_TYPE_F16) {
        return false;
    }
    if ((size_t) q->nb[0] != sizeof(float) || (size_t) node->nb[0] != sizeof(float) ||
        (size_t) k->nb[0] != sizeof(uint16_t) || (size_t) v->nb[0] != sizeof(uint16_t)) {
        return false;
    }
    const int64_t dk = q->ne[0];
    if (dk <= 0 || (dk % 8) != 0 || k->ne[0] != dk || v->ne[0] != dk || node->ne[0] != dk) {
        return false;
    }
    if (q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || node->ne[3] != 1) {
        return false;
    }
    if (q->ne[1] != node->ne[2] || q->ne[2] != node->ne[1] || k->ne[1] != v->ne[1] ||
        k->ne[2] != v->ne[2]) {
        return false;
    }
    if (q->ne[2] < 1 || k->ne[1] < 1 || k->ne[2] < 1 || (q->ne[2] % k->ne[2]) != 0) {
        return false;
    }
    if (k->ne[1] > (int64_t) MF_ATTN_MAX_KV) {
        return false;
    }
    /* No attention sink, no bias and no softcap, and f32 score precision. */
    if (mf_op_param_f32(node, 1) != 0.0f || mf_op_param_f32(node, 2) != 0.0f || node->op_params[3] != 10) {
        return false;
    }
    if (mask != NULL) {
        if (mask->type != GGML_TYPE_F16 || (size_t) mask->nb[0] != sizeof(uint16_t) ||
            mask->ne[0] < k->ne[1] || mask->ne[1] < q->ne[1]) {
            return false;
        }
    }
    *d = (uint32_t) dk;
    *n_kv = (uint32_t) k->ne[1];
    *n_head = (uint32_t) q->ne[2];
    *n_head_kv = (uint32_t) k->ne[2];
    *n_q = (uint32_t) q->ne[1];
    *mask_pass = (mask != NULL) ? 1U : 0U;
    *scale = mf_op_param_f32(node, 0);
    return true;
}

static bool mf_attn_dispatch(struct ggml_tensor * node) {
    uint32_t d = 0, n_kv = 0, n_head = 0, n_head_kv = 0, n_q = 0, mask_pass = 0;
    float scale = 0.0f;
    if (!mf_attn_shape(node, &d, &n_kv, &n_head, &n_head_kv, &n_q, &mask_pass, &scale)) {
        return false;
    }
    if (node->src[0]->data == NULL || node->src[1]->data == NULL || node->src[2]->data == NULL ||
        node->data == NULL || (node->src[3] != NULL && node->src[3]->data == NULL)) {
        return false;
    }
    const uint64_t kernel = mf_kfd_bridge_get_kernel_object("flash_attn_f32");
    if (kernel == 0) {
        return false;
    }
    const struct ggml_tensor * q = node->src[0];
    const struct ggml_tensor * k = node->src[1];
    const struct ggml_tensor * v = node->src[2];
    const struct ggml_tensor * mask = node->src[3];
    uint64_t out_va = 0, q_va = 0, k_va = 0, v_va = 0, mask_va = 0;
    /* Register the tensors' full storage, not the logical length of this step:
     * a key or value cache grows by one row per generated token, so a
     * length-keyed registration would unlock and relock overlapping pages on
     * every step, and the remap can race the next dispatch's page-table state
     * even under per-dispatch waits - measured as one abruptly corrupt forward
     * pass per long generation, which then poisons the cache for the rest of
     * that conversation. The storage size is fixed at allocation, so the
     * pointer-keyed cache holds one mapping per tensor for the process's life. */
    static int fresh_locks = -1;
    if (fresh_locks < 0) {
        const char * value = getenv("MF_ATTN_FRESH_LOCKS");
        fresh_locks = (value != NULL) ? atoi(value) : 0;
    }
    int (*const pin)(void *, size_t, uint64_t *) =
        fresh_locks ? mf_kfd_bridge_lock_fresh : mf_kfd_bridge_register_host_range;
    const size_t out_bytes = mf_tensor_mapping_bytes(node);
    const size_t q_bytes = mf_tensor_mapping_bytes(q);
    const size_t k_bytes = mf_tensor_mapping_bytes(k);
    const size_t v_bytes = mf_tensor_mapping_bytes(v);
    if (out_bytes == 0 || q_bytes == 0 || k_bytes == 0 || v_bytes == 0 ||
        pin(node->data, out_bytes, &out_va) != 0 ||
        pin(q->data, q_bytes, &q_va) != 0 ||
        pin(k->data, k_bytes, &k_va) != 0 ||
        pin(v->data, v_bytes, &v_va) != 0) {
        return false;
    }
    if (mask != NULL) {
        const size_t mask_bytes = mf_tensor_mapping_bytes(mask);
        if (mask_bytes == 0 || pin(mask->data, mask_bytes, &mask_va) != 0) {
            return false;
        }
    }
    struct {
        uint64_t out;
        uint64_t q;
        uint64_t k;
        uint64_t v;
        uint64_t mask;
        uint32_t dv;
        uint32_t n_kv;
        uint32_t n_head;
        uint32_t n_head_kv;
        uint32_t n_q;
        float scale;
        uint32_t q_st_t;
        uint32_t q_st_h;
        uint32_t kv_st_k;
        uint32_t kv_st_g;
        uint32_t mask_st_t;
        uint32_t out_st_h;
        uint32_t out_st_t;
        uint32_t mask_pass;
    } args;
    memset(&args, 0, sizeof(args));
    args.out = out_va;
    args.q = q_va;
    args.k = k_va;
    args.v = v_va;
    args.mask = mask_va;
    args.dv = d;
    args.n_kv = n_kv;
    args.n_head = n_head;
    args.n_head_kv = n_head_kv;
    args.n_q = n_q;
    args.scale = scale;
    args.q_st_t = (uint32_t) (q->nb[1] / sizeof(float));
    args.q_st_h = (uint32_t) (q->nb[2] / sizeof(float));
    args.kv_st_k = (uint32_t) (k->nb[1] / sizeof(uint16_t));
    args.kv_st_g = (uint32_t) (k->nb[2] / sizeof(uint16_t));
    args.mask_st_t = (mask != NULL) ? (uint32_t) (mask->nb[1] / sizeof(uint16_t)) : 0U;
    args.out_st_h = (uint32_t) (node->nb[1] / sizeof(float));
    args.out_st_t = (uint32_t) (node->nb[2] / sizeof(float));
    args.mask_pass = mask_pass;
    const uint32_t lds = mf_kfd_bridge_get_kernel_group_segment_size("flash_attn_f32");
    g_attn_hash_k_before = mf_hash_bytes(k->data, ggml_nbytes(k));
    g_attn_hash_v_before = mf_hash_bytes(v->data, ggml_nbytes(v));
    g_attn_hash_q_before = mf_hash_bytes(q->data, ggml_nbytes(q));
    const bool launched = mf_queue_launch(kernel, &args, sizeof(args), n_q * n_head * 256U, 1U, 1U, 256U,
                                          1U, 1U, lds);
    if (launched) {
        mf_queue_flush();
        mf_attn_audit(node, d, n_kv, n_head, n_head_kv, n_q, scale);
    }
    return launched;
}

/* ----------------------------------------------------------- metadata ops */

/* A client's scheduler places these on the backend that holds their source, so a
 * backend whose tensors an offloaded layer lives in receives them whether or not
 * it asked. They move no data: the node's data pointer already describes the view
 * of its source, and only the strides differ from a contiguous tensor. */
static bool mf_meta_op(const struct ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            return false;
    }
}

static bool mf_meta_supported(const struct ggml_tensor * node) {
    return node != NULL && mf_meta_op(node);
}

static bool mf_meta_dispatch(struct ggml_tensor * node) {
    /* Nothing to compute: the result is a view of its source. A consumer that
     * needs a contiguous layout asks for it with its own node, and that node's
     * kernel reads the strides rather than assuming them. */
    return mf_meta_op(node);
}

/* Audit probe: when a corruption reproduces, this decides which side of the
 * matmul-times-attention interaction actually computes wrong. After an attention
 * dispatch it recomputes one element from the documented arithmetic on the CPU;
 * a mismatch means the attention kernel itself returned wrong data, while a
 * match means its output was right and the corruption entered elsewhere - which,
 * under the single-pair configuration, points at the matmul results it consumed.
 * Enabled with MF_ATTN_AUDIT=<checks>. */
static void mf_attn_audit(const struct ggml_tensor * node, uint32_t d, uint32_t n_kv, uint32_t n_head,
                          uint32_t n_head_kv, uint32_t n_q, float scale) {
    static long budget = -2;
    if (budget == -2) {
        const char * value = getenv("MF_ATTN_AUDIT");
        budget = (value != NULL) ? atol(value) : 0;
    }
    if (budget <= 0) {
        return;
    }
    budget--;
    const struct ggml_tensor * q = node->src[0];
    const struct ggml_tensor * k = node->src[1];
    const struct ggml_tensor * v = node->src[2];
    const struct ggml_tensor * mask = node->src[3];
    const uint16_t * kh = (const uint16_t *) k->data;
    const uint16_t * vh = (const uint16_t *) v->data;
    const uint16_t * mh = (mask != NULL) ? (const uint16_t *) mask->data : NULL;
    const size_t q_st_t = q->nb[1] / sizeof(float);
    const size_t q_st_h = q->nb[2] / sizeof(float);
    const size_t kv_st_k = k->nb[1] / sizeof(uint16_t);
    const size_t kv_st_g = k->nb[2] / sizeof(uint16_t);
    const size_t mask_st_t = (mask != NULL) ? mask->nb[1] / sizeof(uint16_t) : 0;
    const size_t out_st_h = node->nb[1] / sizeof(float);
    const size_t out_st_t = node->nb[2] / sizeof(float);
    const uint32_t group = n_head / n_head_kv;
    const uint32_t kv_head = 0; /* audit head 0 */
    const uint32_t token = n_q - 1U; /* the newest row */
    const uint32_t probe_dim = 0;
    const float * q_row = (const float *) q->data + (size_t) token * q_st_t;
    float m = -INFINITY;
    bool any = false;
    for (uint32_t kv = 0; kv < n_kv; ++kv) {
        const float mv = mh ? f16_bits(mh[(size_t) kv + (size_t) token * mask_st_t]) : 0.0f;
        if (mv == -INFINITY) {
            continue;
        }
        const uint16_t * k_row = kh + (size_t) kv_head * kv_st_g + (size_t) kv * kv_st_k;
        float s = 0.0f;
        for (uint32_t i = 0; i < d; ++i) {
            s += q_row[i] * f16_bits(k_row[i]);
        }
        m = fmaxf(m, s * scale + mv);
        any = true;
    }
    float sum = 0.0f;
    float acc = 0.0f;
    if (any) {
        for (uint32_t kv = 0; kv < n_kv; ++kv) {
            const float mv = mh ? f16_bits(mh[(size_t) kv + (size_t) token * mask_st_t]) : 0.0f;
            if (mv == -INFINITY) {
                continue;
            }
            const uint16_t * k_row = kh + (size_t) kv_head * kv_st_g + (size_t) kv * kv_st_k;
            float s = 0.0f;
            for (uint32_t i = 0; i < d; ++i) {
                s += q_row[i] * f16_bits(k_row[i]);
            }
            const float p = expf(s * scale + mv - m);
            sum += p;
            acc = (float) (_Float16) (acc + p * f16_bits(vh[(size_t) kv_head * kv_st_g +
                                                            (size_t) kv * kv_st_k + probe_dim]));
        }
    }
    const float want = (sum == 0.0f) ? 0.0f : acc / sum;
    const float got = ((const float *) node->data)[(size_t) token * out_st_t + probe_dim];
    const float rel = (fabsf(want) > 1e-6f) ? fabsf(got - want) / fabsf(want) : fabsf(got - want);
    const uint64_t k_after = mf_hash_bytes(k->data, ggml_nbytes(k));
    const uint64_t v_after = mf_hash_bytes(v->data, ggml_nbytes(v));
    const uint64_t q_after = mf_hash_bytes(q->data, ggml_nbytes(q));
    if (rel > 5e-3f) {
        fprintf(stderr,
                "MetaFlux backend: AUDIT MISMATCH attn head0 token%u dim0 want=%.6g got=%.6g rel=%.4g "
                "(n_kv=%u n_q=%u) | input stable: k=%d v=%d q=%d\n",
                token, (double) want, (double) got, (double) rel, n_kv, n_q,
                k_after == g_attn_hash_k_before, v_after == g_attn_hash_v_before,
                q_after == g_attn_hash_q_before);
        fflush(stderr);
    }
}

/* ------------------------------------------------------------ entry points */

bool mf_ops_supported(const struct ggml_tensor * node) {
    uint32_t rows = 0, n_head = 0, n_dims = 0, n_tokens = 0, elements = 0, d = 0, n_kv = 0;
    uint32_t n_head_kv = 0, n_q = 0, mask_pass = 0;
    float freq_base = 0.0f, freq_scale = 0.0f, attn_factor = 0.0f, scale = 0.0f;
    return mf_meta_supported(node) ||
           mf_rope_shape(node, &rows, &n_head, &n_dims, &n_tokens, &freq_base, &freq_scale, &attn_factor) ||
           mf_glu_shape(node, &elements) ||
           mf_attn_shape(node, &d, &n_kv, &n_head, &n_head_kv, &n_q, &mask_pass, &scale);
}

bool mf_ops_dispatch(struct ggml_tensor * node) {
    return mf_meta_dispatch(node) || mf_rope_dispatch(node) || mf_glu_dispatch(node) ||
           mf_attn_dispatch(node);
}
