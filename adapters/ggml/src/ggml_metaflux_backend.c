/* MetaFlux ggml backend.
 *
 * An unmodified llama.cpp resolves its ggml backends from shared objects at
 * startup, so this module is the application-side entry to the repository's own
 * GPU execution: the client loads it from its backend path, lists the MetaFlux
 * device and hands it the tensors it can hold. Nothing here interposes a client
 * symbol and nothing here loads a CUDA library, which is what makes the path
 * direct.
 *
 * The module resolves ggml's ABI from the client that loads it, so it is built
 * against the pinned client revision named in
 * toolchains/llama-cpp-client-1.json; the backend api_version must equal the
 * client's own constant or the client refuses the module.
 *
 * Scope today: the device entry, its properties, and a buffer type whose
 * allocations are page-aligned host ranges the device reaches through the
 * bridge's registration. Operator execution arrives with the dispatch that
 * follows this same route, one family at a time.
 */

/* posix_memalign is what gives a buffer its page alignment. */
#define _POSIX_C_SOURCE 200809L

#include "metaflux_compute.h"
#include "metaflux_quant.h"

#include "ggml-backend-impl.h"

#include "kfd_driver_bridge.h"
#include "metaflux_matmul.h"
#include "metaflux_ops.h"
#include "metaflux_queue.h"
#include "metaflux_tensor.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

#define METAFLUX_BACKEND_NAME "MetaFlux"
#define METAFLUX_DEVICE_NAME  "MetaFlux0"
#define METAFLUX_DEVICE_DESC  "MetaFlux direct KFD execution on gfx1103"

/* -------------------------------------------------------------- execution */

/* The bridge owns the device queue and the kernel code object; a client process
 * brings it up once and every node the backend claims runs through it. Nothing
 * here is CUDA: the bridge talks to /dev/kfd directly. */
static int metaflux_bridge_state = -1; /* -1 unknown, 1 up, 0 unavailable */

static bool metaflux_bridge_up(void) {
    if (metaflux_bridge_state < 0) {
        metaflux_bridge_state = (mf_runtime_amd_init() == 0) ? 1 : 0;
        if (metaflux_bridge_state == 0) {
            fprintf(stderr, "MetaFlux backend: the KFD bridge is unavailable, so no operator is "
                            "claimed and the client keeps the graph where it is\n");
        }
    }
    return metaflux_bridge_state == 1;
}

static float metaflux_op_param_f32(const struct ggml_tensor * node, int index) {
    float value = 0.0f;
    memcpy(&value, &node->op_params[index], sizeof(value));
    return value;
}

/* A unit norm weight, allocated once per hidden size, for the RMSNorm nodes the
 * client builds without one. */
/* RMSNorm over contiguous rows of an F32 tensor, as the repository's kernel
 * implements it. */
static bool metaflux_norm_shape(const struct ggml_tensor * node, uint32_t * rows, uint32_t * hidden,
                               float * eps) {
    if (node == NULL || node->op != GGML_OP_RMS_NORM || node->src[0] == NULL) {
        return false;
    }
    const struct ggml_tensor * x = node->src[0];
    const struct ggml_tensor * gamma = node->src[1];
    if (node->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32) {
        return false;
    }
    if (x->ne[0] <= 0 || x->ne[1] <= 0 || node->ne[0] != x->ne[0] || node->ne[1] != x->ne[1] ||
        node->ne[2] != 1 || node->ne[3] != 1) {
        return false;
    }
    if (gamma != NULL && (gamma->type != GGML_TYPE_F32 || gamma->ne[0] != x->ne[0] || gamma->ne[1] != 1)) {
        return false;
    }
    if ((size_t) x->nb[1] != (size_t) x->ne[0] * sizeof(float) ||
        (size_t) node->nb[1] != (size_t) node->ne[0] * sizeof(float)) {
        return false;
    }
    *rows = (uint32_t) x->ne[1];
    *hidden = (uint32_t) x->ne[0];
    *eps = metaflux_op_param_f32(node, 0);
    return true;
}

/* Flat add/multiply; GPU-compute also accepts a contiguous broadcast row. */
static bool metaflux_elementwise_shape(const struct ggml_tensor * node, uint32_t * elements) {
    if (node == NULL || (node->op != GGML_OP_ADD && node->op != GGML_OP_MUL) || node->src[0] == NULL ||
        node->src[1] == NULL) {
        return false;
    }
    const struct ggml_tensor * a = node->src[0];
    const struct ggml_tensor * b = node->src[1];
    if (node->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return false;
    }
    if (a->ne[0]<=0 || a->ne[1]<=0 || (uint64_t)a->ne[0]*(uint64_t)a->ne[1]>UINT32_MAX-255U ||
        a->ne[0] != b->ne[0] || (a->ne[1] != b->ne[1] && !(mf_gpu_compute_enabled() && b->ne[1]==1)) ||
        node->ne[0] != a->ne[0] || node->ne[1] != a->ne[1] ||
        a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1 ||
        node->ne[2]!=1 || node->ne[3]!=1 || a->nb[0]!=4 || b->nb[0]!=4 || node->nb[0]!=4) {
        return false;
    }
    const size_t row_bytes = (size_t) a->ne[0] * sizeof(float);
    if ((size_t) a->nb[1] != row_bytes || (size_t) b->nb[1] != row_bytes ||
        (size_t) node->nb[1] != row_bytes) {
        return false;
    }
    /* Whether the bytes are placed and whether the ranges overlap is decided at
     * dispatch: the scheduler asks about a node before it allocates the graph. */
    *elements = (uint32_t) (a->ne[0] * a->ne[1]);
    return true;
}

/* A single flat pass reads element i then writes element i, so overlapping
 * buffers are only safe when the destination shares an operand's address. */
static bool metaflux_elementwise_ranges_ok(const struct ggml_tensor * node) {
    const struct ggml_tensor * a = node->src[0];
    const struct ggml_tensor * b = node->src[1];
    if (node->data == NULL || a->data == NULL || b->data == NULL) {
        return false;
    }
    const size_t bytes=ggml_nbytes(node),b_bytes=ggml_nbytes(b);
    const uintptr_t dst=(uintptr_t)node->data,pa=(uintptr_t)a->data,pb=(uintptr_t)b->data;
    return (dst==pa || dst+bytes<=pa || pa+bytes<=dst) &&
        ((dst==pb && b_bytes==bytes) || dst+bytes<=pb || pb+b_bytes<=dst);
}

static bool metaflux_dispatch_norm(struct ggml_tensor * node) {
    uint32_t rows = 0, hidden = 0;
    float eps = 0.0f;
    if (!metaflux_norm_shape(node, &rows, &hidden, &eps) || node->data == NULL ||
        node->src[0]->data == NULL ||
        (node->src[1] != NULL && node->src[1]->data == NULL)) {
        return false;
    }
    mf_compute_norm_request request={0};
    request.rows=rows; request.hidden=hidden; request.eps=eps;
    if (!mf_tensor_address(node,&request.y) || !mf_tensor_address(node->src[0],&request.x)) return false;
    if (node->src[1] && !mf_tensor_address(node->src[1],&request.gamma)) return false;
    return mf_adapter_compute(MF_COMPUTE_NORM,&request,sizeof(request),NULL,0);
}

/* O(N) consumer-reference table built once per graph_compute to replace O(N^2)
 * forward scans during fusion eligibility checks. Sized for 64+ concurrent
 * backend-sampling slots (>2048 nodes per graph). */
#define MF_GRAPH_USE_SLOTS 16384U
typedef struct {
    const struct ggml_tensor * tensor;
    uint32_t count;
    uint32_t gen;
} mf_use_entry_t;

typedef struct {
    mf_use_entry_t * entries;
    uint32_t mask;
    uint32_t gen;
    bool valid;
} mf_use_table_t;

static inline uint32_t mf_ptr_hash(const void * p) {
    uint64_t x = (uint64_t)(uintptr_t)p;
    x ^= x >> 33;
    x *= UINT64_C(0xff51afd7ed558ccd);
    x ^= x >> 33;
    return (uint32_t)x;
}

static inline void mf_use_table_inc(mf_use_table_t * tbl, const struct ggml_tensor * t) {
    if (!tbl->valid || t == NULL) return;
    uint32_t slot = mf_ptr_hash(t) & tbl->mask;
    const uint32_t gen = tbl->gen;
    for (uint32_t probe = 0; probe <= tbl->mask; ++probe) {
        mf_use_entry_t * e = &tbl->entries[slot];
        if (e->gen != gen) {
            e->tensor = t;
            e->count = 1U;
            e->gen = gen;
            return;
        }
        if (e->tensor == t) {
            e->count++;
            return;
        }
        slot = (slot + 1U) & tbl->mask;
    }
    tbl->valid = false;
}

static inline uint32_t mf_use_table_count(const mf_use_table_t * tbl, const struct ggml_tensor * t) {
    if (!tbl || !tbl->valid || t == NULL) return UINT32_MAX;
    uint32_t slot = mf_ptr_hash(t) & tbl->mask;
    const uint32_t gen = tbl->gen;
    for (uint32_t probe = 0; probe <= tbl->mask; ++probe) {
        const mf_use_entry_t * e = &tbl->entries[slot];
        if (e->gen != gen) return 0U;
        if (e->tensor == t) return e->count;
        slot = (slot + 1U) & tbl->mask;
    }
    return UINT32_MAX;
}

static bool metaflux_has_later_consumer(const struct ggml_cgraph * cgraph, int start_index, int n_nodes,
                                        const struct ggml_tensor * target, const mf_use_table_t * uses,
                                        uint32_t expected_total_uses) {
    if (uses != NULL && uses->valid) {
        return mf_use_table_count(uses, target) != expected_total_uses;
    }
    for (int j = start_index; j < n_nodes; ++j) {
        const struct ggml_tensor * later = ggml_graph_node((struct ggml_cgraph *) cgraph, j);
        if (later == NULL) continue;
        if (later->view_src == target) return true;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (later->src[s] == target) return true;
        }
    }
    return false;
}

/* Fuse GGML_OP_RMS_NORM(x, gamma=NULL) + GGML_OP_MUL(norm, weight) into one rmsnorm_f32 launch
 * when the intermediate norm tensor has no other consumer in the graph. Bit-exact with unfused
 * execution because rmsnorm_f32 computes (x * inv_rms) * gamma in the exact same order. */
static bool metaflux_can_fuse_norm_mul(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                       const mf_use_table_t * uses,
                                       struct ggml_tensor ** out_gamma) {
    if (index + 1 >= n_nodes) {
        return false;
    }
    struct ggml_tensor * norm = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * mul = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    if (norm == NULL || mul == NULL || ggml_is_empty(mul) ||
        norm->op != GGML_OP_RMS_NORM || norm->src[1] != NULL ||
        mul->op != GGML_OP_MUL || mul->src[0] == NULL || mul->src[1] == NULL) {
        return false;
    }
    uint32_t rows = 0, hidden = 0, elements = 0;
    float eps = 0.0f;
    if (!metaflux_norm_shape(norm, &rows, &hidden, &eps) ||
        !metaflux_elementwise_shape(mul, &elements) ||
        !metaflux_elementwise_ranges_ok(mul)) {
        return false;
    }
    if (mul->ne[0] != norm->ne[0] || mul->ne[1] != norm->ne[1]) {
        return false;
    }
    struct ggml_tensor * gamma = NULL;
    if (mul->src[0] == norm && mul->src[1] != norm) {
        gamma = mul->src[1];
    } else if (mul->src[1] == norm && mul->src[0] != norm) {
        gamma = mul->src[0];
    } else {
        return false;
    }
    if (gamma->type != GGML_TYPE_F32 || gamma->ne[0] != norm->ne[0] || gamma->ne[1] != 1 ||
        gamma->ne[2] != 1 || gamma->ne[3] != 1 || gamma->nb[0] != sizeof(float) ||
        norm->src[0]->data == NULL || mul->data == NULL || gamma->data == NULL) {
        return false;
    }
    const size_t bytes = ggml_nbytes(mul);
    const size_t gbytes = ggml_nbytes(gamma);
    const uintptr_t dst = (uintptr_t) mul->data;
    const uintptr_t px = (uintptr_t) norm->src[0]->data;
    const uintptr_t pg = (uintptr_t) gamma->data;
    if (!(dst == px || dst + bytes <= px || px + bytes <= dst)) {
        return false;
    }
    if (!((dst == pg && gbytes == bytes) || dst + bytes <= pg || pg + gbytes <= dst)) {
        return false;
    }
    if (metaflux_has_later_consumer(cgraph, index + 2, n_nodes, norm, uses, 1U)) {
        return false;
    }
    *out_gamma = gamma;
    return true;
}

static bool metaflux_ranges_disjoint(const void * a, size_t a_bytes, const void * b, size_t b_bytes) {
    const uintptr_t pa = (uintptr_t) a;
    const uintptr_t pb = (uintptr_t) b;
    return (pa + a_bytes <= pb) || (pb + b_bytes <= pa);
}

static bool metaflux_can_fuse_add_norm_mul_ex(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                              const mf_use_table_t * uses, bool f16_only_out,
                                              struct ggml_tensor ** out_gamma) {
    if (index + 2 >= n_nodes) {
        return false;
    }
    struct ggml_tensor * add = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * norm = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    struct ggml_tensor * mul = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 2);
    if (add == NULL || norm == NULL || mul == NULL || ggml_is_empty(add) || ggml_is_empty(norm) ||
        ggml_is_empty(mul) || add->op != GGML_OP_ADD || norm->op != GGML_OP_RMS_NORM ||
        norm->src[0] != add || norm->src[1] != NULL) {
        return false;
    }
    uint32_t elements = 0;
    if (!metaflux_elementwise_shape(add, &elements) || !metaflux_elementwise_ranges_ok(add) ||
        add->src[0]->ne[1] != add->src[1]->ne[1]) {
        return false;
    }
    struct ggml_tensor * gamma = NULL;
    if (!metaflux_can_fuse_norm_mul(cgraph, index + 1, n_nodes, uses, &gamma)) {
        return false;
    }
    const size_t bytes = ggml_nbytes(mul);
    const size_t gbytes = ggml_nbytes(gamma);
    if (!metaflux_ranges_disjoint(add->data, bytes, gamma->data, gbytes)) {
        return false;
    }
    if (!f16_only_out) {
        if (!metaflux_ranges_disjoint(mul->data, bytes, add->data, bytes) ||
            !metaflux_ranges_disjoint(mul->data, bytes, add->src[0]->data, bytes) ||
            !metaflux_ranges_disjoint(mul->data, bytes, add->src[1]->data, bytes) ||
            !metaflux_ranges_disjoint(mul->data, bytes, gamma->data, gbytes)) {
            return false;
        }
    }
    *out_gamma = gamma;
    return true;
}

static bool metaflux_can_fuse_add_norm_mul(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                           const mf_use_table_t * uses,
                                           struct ggml_tensor ** out_gamma) {
    return metaflux_can_fuse_add_norm_mul_ex(cgraph, index, n_nodes, uses, false, out_gamma);
}

static bool metaflux_sole_w4_matmul_consumers(const struct ggml_cgraph * cgraph, int next_index,
                                              int n_nodes, int last_exec,
                                              const struct ggml_tensor * out_tensor,
                                              const mf_use_table_t * uses,
                                              bool allow_m1) {
    if (!uses || !uses->valid || !out_tensor || !out_tensor->data || next_index > last_exec) {
        return false;
    }
    if (out_tensor->type != GGML_TYPE_F32 || out_tensor->ne[2] != 1 || out_tensor->ne[3] != 1 ||
        out_tensor->ne[0] <= 0 || out_tensor->ne[1] <= 0 || (out_tensor->ne[0] % 256) != 0) {
        return false;
    }
    const int64_t m_rows = out_tensor->ne[1];
    if (m_rows == 1 && !allow_m1) {
        return false;
    }
    if ((size_t)out_tensor->nb[0] != sizeof(float) ||
        (size_t)out_tensor->nb[1] != (size_t)out_tensor->ne[0] * sizeof(float)) {
        return false;
    }
    const uint32_t total = mf_use_table_count(uses, out_tensor);
    if (total < 1U || total > 4U) {
        return false;
    }
    uint32_t matched = 0U;
    const int scan_end = (next_index + 12 < n_nodes) ? (next_index + 12) : n_nodes;
    for (int j = next_index; j < scan_end; ++j) {
        const struct ggml_tensor * later = ggml_graph_node((struct ggml_cgraph *) cgraph, j);
        if (later == NULL || ggml_is_empty(later)) continue;
        if (later->view_src == out_tensor) return false;
        if (later->op == GGML_OP_MUL_MAT) {
            if (later->src[1] == out_tensor) {
                if (later->src[0] == out_tensor || !mf_mul_mat_supported(later) ||
                    mf_affine_weight_selected(later->src[0]) ||
                    later->src[0]->ne[0] != out_tensor->ne[0]) {
                    return false;
                }
                ++matched;
                if (matched == total) return true;
            } else {
                /* Another matmul runs before all consumers read g_a_va, so it would clobber scratch. */
                return false;
            }
        } else {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (later->src[s] == out_tensor) return false;
            }
        }
    }
    return false;
}

static bool metaflux_dispatch_add_norm_mul_f16(struct ggml_tensor * add, struct ggml_tensor * norm,
                                               struct ggml_tensor * mul, struct ggml_tensor * gamma,
                                               uint64_t f16_va) {
    uint32_t rows = 0, hidden = 0;
    float eps = 0.0f;
    if (!f16_va || !metaflux_norm_shape(norm, &rows, &hidden, &eps)) {
        return false;
    }
    mf_compute_residual_norm_f16_request request = {0};
    request.res.norm.rows = rows;
    request.res.norm.hidden = hidden;
    request.res.norm.eps = eps;
    request.y_f16 = f16_va;
    if (!mf_tensor_address(mul, &request.res.norm.y) ||
        !mf_tensor_address(add->src[0], &request.res.norm.x) ||
        !mf_tensor_address(gamma, &request.res.norm.gamma) ||
        !mf_tensor_address(add->src[1], &request.res.residual_in) ||
        !mf_tensor_address(add, &request.res.residual_out)) {
        return false;
    }
    return mf_adapter_compute(MF_COMPUTE_NORM, &request, sizeof(request), NULL, 0);
}

static bool metaflux_dispatch_norm_fused_mul_f16(struct ggml_tensor * norm, struct ggml_tensor * mul,
                                                 struct ggml_tensor * gamma, uint64_t f16_va) {
    uint32_t rows = 0, hidden = 0;
    float eps = 0.0f;
    if (!f16_va || !metaflux_norm_shape(norm, &rows, &hidden, &eps)) {
        return false;
    }
    mf_compute_norm_f16_request request = {0};
    request.norm.rows = rows;
    request.norm.hidden = hidden;
    request.norm.eps = eps;
    request.y_f16 = f16_va;
    if (!mf_tensor_address(mul, &request.norm.y) ||
        !mf_tensor_address(norm->src[0], &request.norm.x) ||
        !mf_tensor_address(gamma, &request.norm.gamma)) {
        return false;
    }
    return mf_adapter_compute(MF_COMPUTE_NORM, &request, sizeof(request), NULL, 0);
}

static bool metaflux_dispatch_add_norm_mul(struct ggml_tensor * add, struct ggml_tensor * norm,
                                           struct ggml_tensor * mul, struct ggml_tensor * gamma) {
    uint32_t rows = 0, hidden = 0;
    float eps = 0.0f;
    if (!metaflux_norm_shape(norm, &rows, &hidden, &eps)) {
        return false;
    }
    mf_compute_residual_norm_request request = {0};
    request.norm.rows = rows;
    request.norm.hidden = hidden;
    request.norm.eps = eps;
    if (!mf_tensor_address(mul, &request.norm.y) ||
        !mf_tensor_address(add->src[0], &request.norm.x) ||
        !mf_tensor_address(gamma, &request.norm.gamma) ||
        !mf_tensor_address(add->src[1], &request.residual_in) ||
        !mf_tensor_address(add, &request.residual_out)) {
        return false;
    }
    return mf_adapter_compute(MF_COMPUTE_NORM, &request, sizeof(request), NULL, 0);
}

static uint32_t metaflux_expected_ref_uses(const struct ggml_tensor * consumer,
                                           const struct ggml_tensor * target) {
    uint32_t u = (consumer->view_src == target) ? 1U : 0U;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (consumer->src[s] == target) ++u;
    }
    return u;
}

/* Fuse llama.cpp backend sampling chains:
 *   (A) [logit_bias] FILL(0.0f) -> RESHAPE -> SET_ROWS(F32, bias, idxs) -> RESHAPE -> ADD(logits, cur)
 *       -> [optional RESHAPE] -> TOP_K -> [optional RESHAPE + GET_ROWS(vals)]
 *   (B) TOP_K(logits) -> [optional RESHAPE + GET_ROWS(vals)]
 * Eliminates 3-4 full-vocab DRAM passes per slot and allows concurrent NO_BARRIER across slots. */
static bool metaflux_can_fuse_sampling_top_k(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                             const mf_use_table_t * uses,
                                             struct ggml_tensor ** out_topk,
                                             struct ggml_tensor ** out_vals,
                                             const struct ggml_tensor ** out_logits,
                                             const struct ggml_tensor ** out_bias_vals,
                                             const struct ggml_tensor ** out_bias_idxs,
                                             int * out_end_idx) {
    if (!uses || !uses->valid || index >= n_nodes) return false;
    struct ggml_tensor * n0 = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    if (!n0 || ggml_is_empty(n0)) return false;

    const struct ggml_tensor * logits_src = NULL;
    const struct ggml_tensor * bias_vals = NULL;
    const struct ggml_tensor * bias_idxs = NULL;
    int k_idx = index;

    if (n0->op == GGML_OP_FILL) {
        if (index + 6 >= n_nodes) return false;
        if (metaflux_op_param_f32(n0, 0) != 0.0f || n0->type != GGML_TYPE_F32) return false;
        struct ggml_tensor * r1 = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
        struct ggml_tensor * sr = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 2);
        struct ggml_tensor * r2 = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 3);
        struct ggml_tensor * ad = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 4);
        if (!r1 || !sr || !r2 || !ad || ggml_is_empty(r1) || ggml_is_empty(sr) ||
            ggml_is_empty(r2) || ggml_is_empty(ad)) return false;
        if (r1->op != GGML_OP_RESHAPE || r1->src[0] != n0 ||
            sr->op != GGML_OP_SET_ROWS || sr->src[2] != r1 || sr->type != GGML_TYPE_F32 ||
            !sr->src[0] || !sr->src[1] || sr->src[0]->ne[0] != 1 || sr->src[0]->ne[1] > 64 ||
            sr->src[1]->type != GGML_TYPE_I32 ||
            r2->op != GGML_OP_RESHAPE || r2->src[0] != sr ||
            ad->op != GGML_OP_ADD) {
            return false;
        }
        if (ad->src[0] == r2 && ad->src[1] != r2) {
            logits_src = ad->src[1];
        } else if (ad->src[1] == r2 && ad->src[0] != r2) {
            logits_src = ad->src[0];
        } else {
            return false;
        }
        if (!logits_src || logits_src->type != GGML_TYPE_F32 || logits_src->ne[1] != 1 ||
            logits_src->ne[2] != 1 || logits_src->ne[3] != 1 ||
            !n0->data || !logits_src->data || n0->data == logits_src->data) {
            return false;
        }
        /* ggml propagates view_src to the root non-view tensor, so r1/sr/r2 may all
         * carry view_src == n0. Account for all internal references within [r1..r2]. */
        const uint32_t expected_n0_uses =
            metaflux_expected_ref_uses(r1, n0) +
            metaflux_expected_ref_uses(sr, n0) +
            metaflux_expected_ref_uses(r2, n0);
        const uint32_t expected_r1_uses =
            metaflux_expected_ref_uses(sr, r1) +
            metaflux_expected_ref_uses(r2, r1);
        if (mf_use_table_count(uses, n0) != expected_n0_uses ||
            mf_use_table_count(uses, r1) != expected_r1_uses ||
            mf_use_table_count(uses, sr) != metaflux_expected_ref_uses(r2, sr) ||
            mf_use_table_count(uses, r2) != metaflux_expected_ref_uses(ad, r2)) {
            return false;
        }
        bias_vals = sr->src[0];
        bias_idxs = sr->src[1];

        int next_i = index + 5;
        struct ggml_tensor * tk_in = ad;
        struct ggml_tensor * maybe_r = ggml_graph_node((struct ggml_cgraph *) cgraph, next_i);
        if (maybe_r && !ggml_is_empty(maybe_r) && maybe_r->op == GGML_OP_RESHAPE &&
            maybe_r->src[0] == ad && next_i + 1 < n_nodes) {
            tk_in = maybe_r;
            ++next_i;
        }
        /* ggml DFS visits GET_ROWS->src[0] (r4 = RESHAPE(tk_in)) BEFORE src[1] (tk = TOP_K(tk_in)),
         * so accept both (r4, tk, gr) and (tk, r4, gr) orders! */
        struct ggml_tensor * r4_pre = NULL;
        struct ggml_tensor * cand_pre = ggml_graph_node((struct ggml_cgraph *) cgraph, next_i);
        if (cand_pre && !ggml_is_empty(cand_pre) && cand_pre->op == GGML_OP_RESHAPE &&
            cand_pre->src[0] == tk_in && next_i + 2 < n_nodes) {
            r4_pre = cand_pre;
            ++next_i;
        }
        struct ggml_tensor * tk = ggml_graph_node((struct ggml_cgraph *) cgraph, next_i);
        if (!tk || ggml_is_empty(tk) || tk->op != GGML_OP_TOP_K || tk->src[0] != tk_in) {
            return false;
        }
        struct ggml_tensor * vals = NULL;
        struct ggml_tensor * r4_used = NULL;
        int end_i = next_i;
        uint32_t expected_tkin_uses = metaflux_expected_ref_uses(tk, tk_in);
        if (r4_pre != NULL) {
            struct ggml_tensor * gr = ggml_graph_node((struct ggml_cgraph *) cgraph, next_i + 1);
            if (!gr || ggml_is_empty(gr) || gr->op != GGML_OP_GET_ROWS ||
                gr->src[0] != r4_pre || gr->src[1] != tk ||
                mf_use_table_count(uses, r4_pre) != metaflux_expected_ref_uses(gr, r4_pre)) {
                return false;
            }
            expected_tkin_uses += metaflux_expected_ref_uses(r4_pre, tk_in);
            r4_used = r4_pre;
            vals = gr;
            end_i = next_i + 1;
        } else if (next_i + 2 < n_nodes) {
            struct ggml_tensor * r4 = ggml_graph_node((struct ggml_cgraph *) cgraph, next_i + 1);
            struct ggml_tensor * gr = ggml_graph_node((struct ggml_cgraph *) cgraph, next_i + 2);
            if (r4 && gr && !ggml_is_empty(r4) && !ggml_is_empty(gr) &&
                r4->op == GGML_OP_RESHAPE && r4->src[0] == tk_in &&
                gr->op == GGML_OP_GET_ROWS && gr->src[0] == r4 && gr->src[1] == tk &&
                mf_use_table_count(uses, r4) == metaflux_expected_ref_uses(gr, r4)) {
                expected_tkin_uses += metaflux_expected_ref_uses(r4, tk_in);
                r4_used = r4;
                vals = gr;
                end_i = next_i + 2;
            }
        }
        if (tk_in != ad) {
            uint32_t expected_ad_uses = metaflux_expected_ref_uses(tk_in, ad);
            if (r4_used != NULL) {
                expected_ad_uses += metaflux_expected_ref_uses(r4_used, ad);
            }
            if (mf_use_table_count(uses, ad) != expected_ad_uses) {
                return false;
            }
        }
        if (mf_use_table_count(uses, tk_in) != expected_tkin_uses) {
            return false;
        }
        *out_topk = tk;
        *out_vals = vals;
        *out_logits = logits_src;
        *out_bias_vals = bias_vals;
        *out_bias_idxs = bias_idxs;
        *out_end_idx = end_i;
        return true;
    }

    if (n0->op == GGML_OP_TOP_K && n0->src[0] != NULL && n0->src[0]->ne[1] == 1) {
        struct ggml_tensor * tk = n0;
        struct ggml_tensor * tk_in = tk->src[0];
        struct ggml_tensor * vals = NULL;
        int end_i = k_idx;
        if (k_idx + 1 < n_nodes) {
            struct ggml_tensor * nxt = ggml_graph_node((struct ggml_cgraph *) cgraph, k_idx + 1);
            if (nxt && !ggml_is_empty(nxt) && nxt->op == GGML_OP_GET_ROWS && nxt->src[1] == tk &&
                nxt->src[0] && nxt->src[0]->op == GGML_OP_RESHAPE && nxt->src[0]->src[0] == tk_in) {
                vals = nxt;
                end_i = k_idx + 1;
            } else if (k_idx + 2 < n_nodes && nxt && !ggml_is_empty(nxt) &&
                       nxt->op == GGML_OP_RESHAPE && nxt->src[0] == tk_in) {
                struct ggml_tensor * gr = ggml_graph_node((struct ggml_cgraph *) cgraph, k_idx + 2);
                if (gr && !ggml_is_empty(gr) && gr->op == GGML_OP_GET_ROWS &&
                    gr->src[0] == nxt && gr->src[1] == tk &&
                    mf_use_table_count(uses, nxt) == metaflux_expected_ref_uses(gr, nxt)) {
                    vals = gr;
                    end_i = k_idx + 2;
                }
            }
        }
        *out_topk = tk;
        *out_vals = vals;
        *out_logits = tk_in;
        *out_bias_vals = NULL;
        *out_bias_idxs = NULL;
        *out_end_idx = end_i;
        return true;
    }

    return false;
}

static bool metaflux_can_fuse_matmul_bias(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                          const mf_use_table_t * uses,
                                          struct ggml_tensor ** out_bias) {
    if (index + 1 >= n_nodes) {
        return false;
    }
    struct ggml_tensor * mm = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * add = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    if (mm == NULL || add == NULL || ggml_is_empty(mm) || ggml_is_empty(add) ||
        mm->op != GGML_OP_MUL_MAT || add->op != GGML_OP_ADD ||
        add->src[0] == NULL || add->src[1] == NULL) {
        return false;
    }
    if (mf_affine_weight_selected(mm->src[0]) || !mf_mul_mat_supported(mm)) {
        return false;
    }
    uint32_t elements = 0;
    if (!metaflux_elementwise_shape(add, &elements) || !metaflux_elementwise_ranges_ok(add) ||
        add->ne[0] != mm->ne[0] || add->ne[1] != mm->ne[1] ||
        add->nb[1] != mm->nb[1]) {
        return false;
    }
    struct ggml_tensor * bias = NULL;
    if (add->src[0] == mm && add->src[1] != mm) {
        bias = add->src[1];
    } else if (add->src[1] == mm && add->src[0] != mm) {
        bias = add->src[0];
    } else {
        return false;
    }
    if (bias->type != GGML_TYPE_F32 || bias->ne[0] != mm->ne[0] || bias->ne[1] != 1 ||
        bias->ne[2] != 1 || bias->ne[3] != 1 || bias->nb[0] != sizeof(float) ||
        bias->data == NULL || add->data == NULL ||
        (((uintptr_t) bias->data | (uintptr_t) add->data) & 15U) != 0U) {
        return false;
    }
    if (!metaflux_ranges_disjoint(add->data, ggml_nbytes(add), bias->data, ggml_nbytes(bias))) {
        return false;
    }
    if (metaflux_has_later_consumer(cgraph, index + 2, n_nodes, mm, uses, 1U)) {
        return false;
    }
    *out_bias = bias;
    return true;
}

static bool metaflux_can_fuse_gate_up_swiglu(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                             const mf_use_table_t * uses,
                                             struct ggml_tensor ** out_gate,
                                             struct ggml_tensor ** out_up,
                                             struct ggml_tensor ** out_glu) {
    if (!uses || !uses->valid || index + 2 >= n_nodes) {
        return false;
    }
    struct ggml_tensor * mm0 = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * mm1 = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    struct ggml_tensor * glu = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 2);
    if (!mm0 || !mm1 || !glu || ggml_is_empty(mm0) || ggml_is_empty(mm1) || ggml_is_empty(glu)) {
        return false;
    }
    if (mm0->op != GGML_OP_MUL_MAT || mm1->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (glu->op_params[0] != GGML_GLU_OP_SWIGLU || glu->op_params[1] != 0) {
        return false;
    }
    if (mm0->src[1] == NULL || mm0->src[1] != mm1->src[1]) {
        return false;
    }
    struct ggml_tensor * gate = NULL;
    struct ggml_tensor * up = NULL;
    if (glu->src[0] == mm0 && glu->src[1] == mm1) {
        gate = mm0; up = mm1;
    } else if (glu->src[0] == mm1 && glu->src[1] == mm0) {
        gate = mm1; up = mm0;
    } else {
        return false;
    }
    if (mf_use_table_count(uses, gate) != 1U || mf_use_table_count(uses, up) != 1U) {
        return false;
    }
    if (!mf_mul_mat_supported(gate) || !mf_mul_mat_supported(up) ||
        mf_affine_weight_selected(gate->src[0]) || mf_affine_weight_selected(up->src[0])) {
        return false;
    }
    if (gate->ne[0] != up->ne[0] || gate->ne[1] != up->ne[1] ||
        glu->ne[0] != gate->ne[0] || glu->ne[1] != gate->ne[1] ||
        glu->type != GGML_TYPE_F32 || glu->ne[2] != 1 || glu->ne[3] != 1 ||
        (size_t)glu->nb[0] != sizeof(float) ||
        (size_t)glu->nb[1] != (size_t)glu->ne[0] * sizeof(float) ||
        glu->data == NULL) {
        return false;
    }
    *out_gate = gate;
    *out_up = up;
    *out_glu = glu;
    return true;
}

static bool metaflux_can_fuse_matmul_add_norm_mul(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                                  const mf_use_table_t * uses,
                                                  struct ggml_tensor ** out_residual,
                                                  struct ggml_tensor ** out_gamma) {
    if (!uses || !uses->valid || index + 3 >= n_nodes) {
        return false;
    }
    struct ggml_tensor * mm = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * add = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    if (!mm || !add || ggml_is_empty(mm) || ggml_is_empty(add) ||
        mm->op != GGML_OP_MUL_MAT || add->op != GGML_OP_ADD ||
        !add->src[0] || !add->src[1]) {
        return false;
    }
    if (mm->ne[1] > 64 || mm->ne[0] > 4096 || (mm->ne[0] & 3) != 0 ||
        mf_use_table_count(uses, mm) != 1U ||
        !mf_mul_mat_supported(mm) || mf_affine_weight_selected(mm->src[0])) {
        return false;
    }
    struct ggml_tensor * residual = NULL;
    if (add->src[0] == mm && add->src[1] != mm) {
        residual = add->src[1];
    } else if (add->src[1] == mm && add->src[0] != mm) {
        residual = add->src[0];
    } else {
        return false;
    }
    struct ggml_tensor * norm = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 2);
    struct ggml_tensor * mul = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 3);
    if (!norm || !mul || ggml_is_empty(norm) || ggml_is_empty(mul) ||
        norm->op != GGML_OP_RMS_NORM || norm->src[0] != add || norm->src[1] != NULL) {
        return false;
    }
    uint32_t elements = 0;
    if (!metaflux_elementwise_shape(add, &elements) ||
        add->src[0]->ne[1] != add->src[1]->ne[1]) {
        return false;
    }
    struct ggml_tensor * gamma = NULL;
    if (!metaflux_can_fuse_norm_mul(cgraph, index + 2, n_nodes, uses, &gamma)) {
        return false;
    }
    const size_t bytes = ggml_nbytes(mul);
    const size_t gbytes = ggml_nbytes(gamma);
    if (!residual->data || !add->data || !gamma->data || !mul->data ||
        (((uintptr_t)residual->data | (uintptr_t)add->data | (uintptr_t)gamma->data | (uintptr_t)mul->data) & 15U) != 0U) {
        return false;
    }
    /* mm->data is never written or read by split_k_reduce_residual_rmsnorm, and each row WG
     * loads residual_in into h_cache before barrier() and only writes y_out after barrier().
     * Thus mul->data == residual->data (recycled dead residual slot) is race-free per row. */
    const bool add_res_ok = (add->data == residual->data) ||
        metaflux_ranges_disjoint(add->data, bytes, residual->data, bytes);
    const bool mul_res_ok = (mul->data == residual->data) ||
        metaflux_ranges_disjoint(mul->data, bytes, residual->data, bytes);
    if (!add_res_ok || !mul_res_ok ||
        !metaflux_ranges_disjoint(mul->data, bytes, add->data, bytes) ||
        !metaflux_ranges_disjoint(mul->data, bytes, gamma->data, gbytes) ||
        !metaflux_ranges_disjoint(add->data, bytes, gamma->data, gbytes)) {
        return false;
    }
    *out_residual = residual;
    *out_gamma = gamma;
    return true;
}

static bool metaflux_can_fuse_rope_kv(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                      const mf_use_table_t * uses,
                                      struct ggml_tensor ** out_view,
                                      struct ggml_tensor ** out_kv,
                                      int * out_kv_index) {
    if (!uses || !uses->valid || index + 2 >= n_nodes) {
        return false;
    }
    struct ggml_tensor * rope = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * view = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    if (!rope || !view || ggml_is_empty(rope) || ggml_is_empty(view)) {
        return false;
    }
    if (rope->op != GGML_OP_ROPE ||
        (view->op != GGML_OP_VIEW && view->op != GGML_OP_RESHAPE)) {
        return false;
    }
    if (view->src[0] != rope ||
        !rope->data || !view->data || view->data != rope->data ||
        view->type != GGML_TYPE_F32 ||
        view->ne[0] != rope->ne[0] * rope->ne[1] || view->ne[1] != rope->ne[2] ||
        view->ne[2] != 1 || view->ne[3] != 1 ||
        (size_t)view->nb[0] != sizeof(float) ||
        (size_t)view->nb[1] != (size_t)view->ne[0] * sizeof(float)) {
        return false;
    }
    /* For multi-stream KV caches (n_stream > 1), llama.cpp inserts a meta-op
     * ggml_reshape_2d(k_cache) between view(K) and set_rows(k_cache, view(K), k_idxs). */
    int kv_idx = index + 2;
    struct ggml_tensor * kv = ggml_graph_node((struct ggml_cgraph *) cgraph, kv_idx);
    if (kv && !ggml_is_empty(kv) && mf_meta_op(kv) && kv->src[0] != rope && kv->src[0] != view &&
        kv->view_src != rope && kv->view_src != view && kv_idx + 1 < n_nodes) {
        ++kv_idx;
        kv = ggml_graph_node((struct ggml_cgraph *) cgraph, kv_idx);
    }
    if (!kv || ggml_is_empty(kv) || kv->op != GGML_OP_SET_ROWS || kv->src[0] != view) {
        return false;
    }
    const uint32_t expected_rope_uses = (view->view_src == rope ? 1U : 0U) + (view->src[0] == rope ? 1U : 0U);
    const uint32_t expected_view_uses = (kv->view_src == view ? 1U : 0U) + (kv->src[0] == view ? 1U : 0U);
    if (mf_use_table_count(uses, rope) != expected_rope_uses ||
        mf_use_table_count(uses, view) != expected_view_uses) {
        return false;
    }
    *out_view = view;
    *out_kv = kv;
    *out_kv_index = kv_idx;
    return true;
}

static bool metaflux_can_fuse_attn_f16(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                       int last_exec, const mf_use_table_t * uses, bool allow_m1,
                                       struct ggml_tensor ** out_view) {
    if (!uses || !uses->valid || index + 1 >= last_exec) {
        return false;
    }
    struct ggml_tensor * attn = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * view = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    if (!attn || !view || ggml_is_empty(attn) || ggml_is_empty(view) ||
        attn->op != GGML_OP_FLASH_ATTN_EXT ||
        (view->op != GGML_OP_RESHAPE && view->op != GGML_OP_VIEW)) {
        return false;
    }
    if (attn->ne[0] != 128 || attn->ne[3] != 1 ||
        (size_t)attn->nb[0] != sizeof(float) ||
        (size_t)attn->nb[1] != 128U * sizeof(float) ||
        (size_t)attn->nb[2] != (size_t)attn->ne[1] * 128U * sizeof(float)) {
        return false;
    }
    if (view->src[0] != attn || !attn->data || view->data != attn->data ||
        view->type != GGML_TYPE_F32 ||
        view->ne[0] != attn->ne[0] * attn->ne[1] || view->ne[1] != attn->ne[2] ||
        view->ne[2] != 1 || view->ne[3] != 1 ||
        (size_t)view->nb[0] != sizeof(float) ||
        (size_t)view->nb[1] != (size_t)view->ne[0] * sizeof(float)) {
        return false;
    }
    const uint32_t expected_attn_uses = (view->view_src == attn ? 1U : 0U) + (view->src[0] == attn ? 1U : 0U);
    if (mf_use_table_count(uses, attn) != expected_attn_uses) {
        return false;
    }
    if (!metaflux_sole_w4_matmul_consumers(cgraph, index + 2, n_nodes, last_exec, view, uses, allow_m1)) {
        return false;
    }
    *out_view = view;
    return true;
}

static bool metaflux_dispatch_norm_fused_mul(struct ggml_tensor * norm, struct ggml_tensor * mul,
                                             struct ggml_tensor * gamma) {
    uint32_t rows = 0, hidden = 0;
    float eps = 0.0f;
    if (!metaflux_norm_shape(norm, &rows, &hidden, &eps)) {
        return false;
    }
    mf_compute_norm_request request = {0};
    request.rows = rows;
    request.hidden = hidden;
    request.eps = eps;
    if (!mf_tensor_address(mul, &request.y) ||
        !mf_tensor_address(norm->src[0], &request.x) ||
        !mf_tensor_address(gamma, &request.gamma)) {
        return false;
    }
    return mf_adapter_compute(MF_COMPUTE_NORM, &request, sizeof(request), NULL, 0);
}

static bool metaflux_dispatch_elementwise(struct ggml_tensor * node) {
    uint32_t elements = 0;
    if (!metaflux_elementwise_shape(node, &elements) || elements == 0 ||
        !metaflux_elementwise_ranges_ok(node)) {
        return false;
    }
    mf_compute_binary_request request={0};
    request.n=elements;
    request.b_elements=(uint32_t)ggml_nelements(node->src[1]);
    if (!mf_tensor_address(node,&request.c) || !mf_tensor_address(node->src[0],&request.a) ||
        !mf_tensor_address(node->src[1],&request.b)) return false;
    return mf_adapter_compute(node->op==GGML_OP_ADD ? MF_COMPUTE_ADD : MF_COMPUTE_MUL,&request,sizeof(request),NULL,0);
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
    /* The device executes out of system memory, so the arena the client may use
     * is bounded by the host, not by a separate pool. */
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
    if (free_bytes != NULL) {
        *free_bytes = available;
    }
    if (total_bytes != NULL) {
        *total_bytes = available;
    }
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
    props->caps.async = false;
    /* Host-accessible storage does not implement these optional callbacks. */
    props->caps.host_buffer = false;
    props->caps.buffer_from_host_ptr = false;
    props->caps.events = false;
}

static ggml_backend_t metaflux_backend_create(ggml_backend_dev_t dev, const char * params);
static ggml_backend_buffer_type_t metaflux_buft(ggml_backend_dev_t dev);

/* Diagnostic: names the operators this backend does not claim, once each, so a
 * graph split can be attributed rather than guessed at. */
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

static bool metaflux_dev_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    (void) dev;
    /* A wedged queue stops being claimed: the client routes new graphs to the CPU
     * rather than sending them to a device that will not answer. */
    if (!metaflux_bridge_up() || mf_kfd_bridge_is_wedged()) {
        return false;
    }
    /* Diagnostic filter: MF_METAFLUX_ONLY=<family> claims that one family alone
     * and leaves the rest to the CPU, so a corruption can be attributed to the
     * family whose presence causes it. Families: matmul, norm, ew, glu, rope,
     * attn. */
    static const char * only = NULL;
    if (only == NULL) {
        only = getenv("MF_METAFLUX_ONLY");
        if (only != NULL && only[0] == '\0') {
            only = NULL;
        }
    }
    if (only != NULL) {
        const char * family = (op->op == GGML_OP_MUL_MAT) ? "matmul"
                            : (op->op == GGML_OP_RMS_NORM) ? "norm"
                            : (op->op == GGML_OP_ADD || op->op == GGML_OP_MUL) ? "ew"
                            : (op->op == GGML_OP_GLU) ? "glu"
                            : (op->op == GGML_OP_ROPE) ? "rope"
                            : (op->op == GGML_OP_FLASH_ATTN_EXT) ? "attn"
                            : (op->op == GGML_OP_ARGMAX) ? "argmax"
                            : NULL;
        if (family == NULL || strstr(only, family) == NULL) {
            return false;
        }
    }
    /* Claim exactly what the dispatch below executes, so the client only routes
     * nodes this backend can actually run. */
    uint32_t rows = 0, hidden = 0, elements = 0;
    float eps = 0.0f;
    const bool claimed = metaflux_norm_shape(op, &rows, &hidden, &eps) ||
                         metaflux_elementwise_shape(op, &elements) || mf_ops_supported(op) ||
                         mf_mul_mat_supported(op);
    if (!claimed) {
        metaflux_trace_unclaimed(op);
    }
    return claimed;
}

static bool metaflux_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    (void) dev;
    return buft == metaflux_buft(dev);
}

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
    .event_new            = NULL,
    .event_free           = NULL,
    .event_synchronize    = NULL,
};

/* ------------------------------------------------------------- buffer type */

static const char * metaflux_buft_name(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return METAFLUX_BACKEND_NAME;
}

static size_t metaflux_buft_alignment(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return 4096;
}

static size_t metaflux_buft_max_size(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return SIZE_MAX;
}

static size_t metaflux_buft_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    (void) buft;
    return ggml_nbytes(tensor);
}

static bool metaflux_buft_is_host(ggml_backend_buffer_type_t buft) {
    (void) buft;
    /* The arena is host memory the device has mapped, so a host copy into it is
     * valid and the client may hand tensors to it directly. */
    return true;
}

/* ---------------------------------------------------------------- buffers */

static void metaflux_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer->context == NULL) {
        return;
    }
    mf_kfd_bridge_free(buffer->context, buffer->size);
}

static void * metaflux_buffer_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

static enum ggml_status metaflux_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    (void) buffer;
    (void) tensor;
    return GGML_STATUS_SUCCESS;
}

static void metaflux_buffer_memset(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value,
                                   size_t offset, size_t size) {
    (void) buffer;
    (void) mf_queue_flush();
    memset((char *) tensor->data + offset, value, size);
}

/* Persistent 4-thread parallel memcpy for large (>= 2 MiB) KFD<->host transfers.
 * On RDNA3 APU coarse-grained pools, single-thread CPU memcpy tops out at ~5.6 GB/s
 * while 4 threads reach ~18-21 GB/s (cutting 64-way 38.9 MiB logits D2H by ~5 ms/step). */
enum { MF_COPY_WORKERS = 3 }; /* + calling thread = 4 threads total */

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_t       threads[MF_COPY_WORKERS];
    int             initialized;
    int             stop;
    uint64_t        epoch;
    int             remaining;
    char *          dst;
    const char *    src;
    size_t          chunk;
    int             nt_mode;
} mf_copy_pool_t;

static mf_copy_pool_t g_mf_copy_pool = {
    .mu      = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
};

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
static void mf_copy_nt_avx512(char * dst, const char * src, size_t len) {
    size_t i = 0;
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
    _mm_sfence();
    if (i < len) {
        memcpy(dst + i, src + i, len - i);
    }
}

__attribute__((target("avx2")))
static void mf_copy_nt_avx2(char * dst, const char * src, size_t len) {
    size_t i = 0;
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
    _mm_sfence();
    if (i < len) {
        memcpy(dst + i, src + i, len - i);
    }
}
#endif

static void mf_copy_chunk(char * dst, const char * src, size_t len, int nt_mode) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (nt_mode == 2) {
        mf_copy_nt_avx512(dst, src, len);
        return;
    }
    if (nt_mode == 1) {
        mf_copy_nt_avx2(dst, src, len);
        return;
    }
#else
    (void) nt_mode;
#endif
    memcpy(dst, src, len);
}

static void * mf_copy_worker_fn(void * arg) {
    const int idx = (int) (intptr_t) arg;
    uint64_t seen = 0;
    pthread_mutex_lock(&g_mf_copy_pool.mu);
    for (;;) {
        while (!g_mf_copy_pool.stop && g_mf_copy_pool.epoch == seen) {
            pthread_cond_wait(&g_mf_copy_pool.cv_work, &g_mf_copy_pool.mu);
        }
        if (g_mf_copy_pool.stop) {
            break;
        }
        seen = g_mf_copy_pool.epoch;
        char * dst = g_mf_copy_pool.dst + (size_t) idx * g_mf_copy_pool.chunk;
        const char * src = g_mf_copy_pool.src + (size_t) idx * g_mf_copy_pool.chunk;
        const size_t len = g_mf_copy_pool.chunk;
        const int nt_mode = g_mf_copy_pool.nt_mode;
        pthread_mutex_unlock(&g_mf_copy_pool.mu);

        mf_copy_chunk(dst, src, len, nt_mode);

        pthread_mutex_lock(&g_mf_copy_pool.mu);
        if (--g_mf_copy_pool.remaining == 0) {
            pthread_cond_signal(&g_mf_copy_pool.cv_done);
        }
    }
    pthread_mutex_unlock(&g_mf_copy_pool.mu);
    return NULL;
}

__attribute__((destructor))
static void mf_copy_pool_shutdown(void) {
    pthread_mutex_lock(&g_mf_copy_pool.mu);
    if (!g_mf_copy_pool.initialized) {
        pthread_mutex_unlock(&g_mf_copy_pool.mu);
        return;
    }
    g_mf_copy_pool.stop = 1;
    pthread_cond_broadcast(&g_mf_copy_pool.cv_work);
    pthread_mutex_unlock(&g_mf_copy_pool.mu);
    for (int i = 0; i < MF_COPY_WORKERS; ++i) {
        pthread_join(g_mf_copy_pool.threads[i], NULL);
    }
    g_mf_copy_pool.initialized = 0;
}

static void metaflux_parallel_memcpy(void * dst, const void * src, size_t size, bool allow_nt_store) {
    static int enabled = -1;
    static int nt_cap = -1;
    if (enabled < 0) {
        const char * env = getenv("MF_METAFLUX_COPY_THREADS");
        enabled = (!env || strcmp(env, "1") != 0) ? 1 : 0;
    }
    if (nt_cap < 0) {
        const char * nt_env = getenv("MF_METAFLUX_COPY_NT");
        if (nt_env && strcmp(nt_env, "0") == 0) {
            nt_cap = 0;
        } else {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            __builtin_cpu_init();
            nt_cap = __builtin_cpu_supports("avx512f") ? 2 : (__builtin_cpu_supports("avx2") ? 1 : 0);
#else
            nt_cap = 0;
#endif
        }
    }
    const int nt_mode = (allow_nt_store && size >= (16U * 1024U * 1024U)) ? nt_cap : 0;
    if (!enabled || size < (2U * 1024U * 1024U)) {
        mf_copy_chunk((char *) dst, (const char *) src, size, nt_mode);
        return;
    }
    pthread_mutex_lock(&g_mf_copy_pool.mu);
    if (!g_mf_copy_pool.initialized && !g_mf_copy_pool.stop) {
        int started = 0;
        for (int i = 0; i < MF_COPY_WORKERS; ++i) {
            if (pthread_create(&g_mf_copy_pool.threads[i], NULL, mf_copy_worker_fn,
                               (void *) (intptr_t) i) == 0) {
                ++started;
            } else {
                break;
            }
        }
        if (started == MF_COPY_WORKERS) {
            g_mf_copy_pool.initialized = 1;
        } else {
            g_mf_copy_pool.stop = 1;
            pthread_cond_broadcast(&g_mf_copy_pool.cv_work);
            pthread_mutex_unlock(&g_mf_copy_pool.mu);
            for (int i = 0; i < started; ++i) {
                pthread_join(g_mf_copy_pool.threads[i], NULL);
            }
            mf_copy_chunk((char *) dst, (const char *) src, size, nt_mode);
            return;
        }
    }
    if (!g_mf_copy_pool.initialized || g_mf_copy_pool.stop) {
        pthread_mutex_unlock(&g_mf_copy_pool.mu);
        mf_copy_chunk((char *) dst, (const char *) src, size, nt_mode);
        return;
    }
    const size_t chunk = (size / (MF_COPY_WORKERS + 1U)) & ~(size_t) 63U;
    g_mf_copy_pool.dst = (char *) dst;
    g_mf_copy_pool.src = (const char *) src;
    g_mf_copy_pool.chunk = chunk;
    g_mf_copy_pool.nt_mode = nt_mode;
    g_mf_copy_pool.remaining = MF_COPY_WORKERS;
    g_mf_copy_pool.epoch++;
    pthread_cond_broadcast(&g_mf_copy_pool.cv_work);
    pthread_mutex_unlock(&g_mf_copy_pool.mu);

    const size_t tail_off = chunk * MF_COPY_WORKERS;
    mf_copy_chunk((char *) dst + tail_off, (const char *) src + tail_off, size - tail_off, nt_mode);

    pthread_mutex_lock(&g_mf_copy_pool.mu);
    while (g_mf_copy_pool.remaining > 0) {
        pthread_cond_wait(&g_mf_copy_pool.cv_done, &g_mf_copy_pool.mu);
    }
    pthread_mutex_unlock(&g_mf_copy_pool.mu);
}

static void metaflux_buffer_set(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
                                size_t offset, size_t size) {
    (void) buffer;
    (void) mf_queue_flush();
    const uint64_t started = mf_repo_measurement_start();
    metaflux_parallel_memcpy((char *) tensor->data + offset, data, size, false);
    mf_repo_measurement_transfer(started);
}

static void metaflux_buffer_get(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
                                size_t offset, size_t size) {
    (void) buffer;
    (void) mf_queue_flush();
    const uint64_t started = mf_repo_measurement_start();
    metaflux_parallel_memcpy(data, (const char *) tensor->data + offset, size, true);
    mf_repo_measurement_transfer(started);
}

static void metaflux_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    (void) mf_queue_flush();
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i metaflux_buffer_iface = {
    .free_buffer   = metaflux_buffer_free,
    .get_base      = metaflux_buffer_base,
    .init_tensor   = metaflux_buffer_init_tensor,
    .memset_tensor = metaflux_buffer_memset,
    .set_tensor    = metaflux_buffer_set,
    .get_tensor    = metaflux_buffer_get,
    .set_tensor_2d = NULL,
    .get_tensor_2d = NULL,
    .cpy_tensor    = NULL,
    .clear         = metaflux_buffer_clear,
    .reset         = NULL,
};

static ggml_backend_buffer_t metaflux_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    if (size == 0) {
        return NULL;
    }
    void * base = NULL;
    uint64_t va = 0;
    /* The bridge's arena is host memory the device can address, so a tensor in
     * this buffer is readable by a kernel without a copy. mf_kfd_bridge_alloc
     * already zero-fills the allocation after MADV_HUGEPAGE. */
    if (metaflux_bridge_up() && mf_kfd_bridge_alloc(size, &base, &va) == 0) {
        return ggml_backend_buffer_init(buft, metaflux_buffer_iface, base, size);
    }
    /* A device buffer must have a live mapping; surface allocation failure. */
    return NULL;
}

static const struct ggml_backend_buffer_type_i metaflux_buft_iface = {
    .get_name       = metaflux_buft_name,
    .alloc_buffer   = metaflux_buft_alloc_buffer,
    .get_alignment  = metaflux_buft_alignment,
    .get_max_size   = metaflux_buft_max_size,
    .get_alloc_size = metaflux_buft_alloc_size,
    .is_host        = metaflux_buft_is_host,
};

static ggml_backend_buffer_type_t metaflux_buft(ggml_backend_dev_t dev) {
    static struct ggml_backend_buffer_type buffer_type;
    buffer_type.iface = metaflux_buft_iface;
    buffer_type.device = dev;
    buffer_type.context = NULL;
    return &buffer_type;
}

/* ---------------------------------------------------------------- backend */

static const char * metaflux_backend_name(ggml_backend_t backend) {
    (void) backend;
    return METAFLUX_BACKEND_NAME;
}

static void metaflux_backend_free(ggml_backend_t backend) {
    free(backend);
}

/* Diagnostic identity of the last successfully submitted node. Used together
 * with the client's per-node evaluation callback, not inferred from buffers. */
static const struct ggml_tensor *last_gpu_node;
const struct ggml_tensor *mf_repo_last_gpu_node(void) { return last_gpu_node; }
/* The graph owns tensor identities. Another node, including an in-place or
 * strided view writer, may overwrite the same storage under a different name. */
struct prepared_input {
    const struct ggml_tensor *tensor;
    uintptr_t address;
    size_t bytes;
    uint64_t version;
};

static uint64_t input_version(struct prepared_input *input, const struct ggml_tensor *tensor) {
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

static void retire_written_input(struct prepared_input *input, uintptr_t output, size_t bytes) {
    if (!input->tensor) return;
    const uintptr_t start = input->address;
    if (start <= output ? output-start < input->bytes : start-output < bytes)
        input->tensor = NULL;
}

static enum ggml_status metaflux_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    (void) backend;
    if (!metaflux_bridge_up()) {
        return GGML_STATUS_FAILED;
    }
    struct prepared_input positions={0}, activation={0};
    static int reuse_cached = -1;
    if (reuse_cached < 0) {
        const char *mode = getenv("MF_GRAPH_REUSE");
        reuse_cached = (!mode || strcmp(mode,"both")==0) ? 3 :
                       (strcmp(mode,"rope")==0 ? 1 : (strcmp(mode,"cast")==0 ? 2 : 0));
    }
    const bool rope_enabled = (reuse_cached & 1) != 0;
    const bool cast_enabled = (reuse_cached & 2) != 0;
    const int n_nodes = ggml_graph_n_nodes(cgraph);
    int last_exec = -1;
    for (int i = n_nodes - 1; i >= 0; --i) {
        struct ggml_tensor * node = ggml_graph_node(cgraph, i);
        if (!ggml_is_empty(node) && !mf_meta_op(node) && node->op != GGML_OP_NONE) {
            last_exec = i;
            break;
        }
    }
    if (last_exec > 0) {
        mf_queue_set_graph_async(true);
    }
    static int fuse_norm_mul_cached = -1;
    if (fuse_norm_mul_cached < 0) {
        const char *fuse_env = getenv("MF_METAFLUX_FUSE_NORM_MUL");
        fuse_norm_mul_cached = (!fuse_env || strcmp(fuse_env, "0") != 0) ? 1 : 0;
    }
    static int fuse_res_norm_cached = -1;
    if (fuse_res_norm_cached < 0) {
        const char *res_env = getenv("MF_METAFLUX_FUSE_RES_NORM");
        fuse_res_norm_cached = (!res_env || strcmp(res_env, "0") != 0) ? 1 : 0;
    }
    static int fuse_mm_bias_cached = -1;
    if (fuse_mm_bias_cached < 0) {
        const char *bias_env = getenv("MF_METAFLUX_FUSE_MM_BIAS");
        fuse_mm_bias_cached = (!bias_env || strcmp(bias_env, "0") != 0) ? 1 : 0;
    }
    static int fuse_f16_cast_cached = -1;
    static int fuse_f16_m1_blocked_cached = -1;
    if (fuse_f16_cast_cached < 0) {
        const char *f16_env = getenv("MF_METAFLUX_FUSE_F16_CAST");
        const char *audit_env = getenv("MF_GEMV_AUDIT");
        const char *m1_cast_env = getenv("MF_METAFLUX_W4_M1_FUSED_CAST");
        const bool audit_on = audit_env != NULL && atol(audit_env) > 0;
        const bool m1_cast_on = m1_cast_env != NULL && m1_cast_env[0] != '\0' && strcmp(m1_cast_env, "0") != 0;
        fuse_f16_cast_cached = (!audit_on && (!f16_env || strcmp(f16_env, "0") != 0)) ? 1 : 0;
        fuse_f16_m1_blocked_cached = m1_cast_on ? 1 : 0;
    }
    const bool f16_cast_enabled = fuse_f16_cast_cached != 0 && cast_enabled && mf_compute_weights_are_w4();
    const bool f16_cast_allow_m1 = fuse_f16_m1_blocked_cached == 0;
    static _Thread_local mf_use_entry_t tls_use_entries[MF_GRAPH_USE_SLOTS];
    static _Thread_local uint32_t tls_use_gen;
    mf_use_table_t uses = {tls_use_entries, MF_GRAPH_USE_SLOTS - 1U, 0U, false};
    if (n_nodes > 0 && n_nodes <= (int)(MF_GRAPH_USE_SLOTS / 2U)) {
        if (++tls_use_gen == 0U) {
            memset(tls_use_entries, 0, sizeof(tls_use_entries));
            tls_use_gen = 1U;
        }
        uses.gen = tls_use_gen;
        uses.valid = true;
        for (int i = 0; i < n_nodes && uses.valid; ++i) {
            const struct ggml_tensor * cur = ggml_graph_node(cgraph, i);
            if (cur == NULL) continue;
            if (cur->view_src != NULL) mf_use_table_inc(&uses, cur->view_src);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (cur->src[s] != NULL) mf_use_table_inc(&uses, cur->src[s]);
            }
        }
    }
    bool prev_was_topk = false;
    for (int i = 0; i < n_nodes; ++i) {
        struct ggml_tensor * node = ggml_graph_node(cgraph, i);
        /* Microbatches without requested logits can contain zero-row nodes.
         * Like the client CPU backend, skip them without touching storage. */
        if (ggml_is_empty(node)) {
            continue;
        }
        if (mf_meta_op(node)) {
            last_gpu_node = node;
            continue;
        }
        /* Final compute node releases SYSTEM coherence and rings doorbell without
         * forcing an intermediate pre-flush drain before launching it. */
        if (i == last_exec) {
            mf_queue_set_graph_final(true);
        }
        struct ggml_tensor * tk_node = NULL;
        struct ggml_tensor * tk_vals = NULL;
        const struct ggml_tensor * tk_logits = NULL;
        const struct ggml_tensor * tk_bvals = NULL;
        const struct ggml_tensor * tk_bidxs = NULL;
        int tk_end = -1;
        if ((node->op == GGML_OP_FILL || node->op == GGML_OP_TOP_K) &&
            metaflux_can_fuse_sampling_top_k(cgraph, i, n_nodes, &uses,
                                             &tk_node, &tk_vals, &tk_logits,
                                             &tk_bvals, &tk_bidxs, &tk_end)) {
            if (tk_end >= last_exec) {
                mf_queue_set_graph_final(true);
            }
            const bool tk_nb = prev_was_topk && (tk_end < last_exec);
            if (mf_ops_dispatch_top_k_fused(tk_node, tk_vals, tk_logits, tk_bvals, tk_bidxs, tk_nb)) {
                if (positions.tensor || activation.tensor) {
                    retire_written_input(&positions, (uintptr_t) tk_node->data, ggml_nbytes(tk_node));
                    retire_written_input(&activation, (uintptr_t) tk_node->data, ggml_nbytes(tk_node));
                    if (tk_vals) {
                        retire_written_input(&positions, (uintptr_t) tk_vals->data, ggml_nbytes(tk_vals));
                        retire_written_input(&activation, (uintptr_t) tk_vals->data, ggml_nbytes(tk_vals));
                    }
                }
                last_gpu_node = tk_vals ? tk_vals : tk_node;
                prev_was_topk = true;
                i = tk_end;
                continue;
            }
        }
        prev_was_topk = false;
        struct ggml_tensor * fused_gamma = NULL;
        if (fuse_res_norm_cached != 0 && f16_cast_enabled && i + 2 < last_exec &&
            metaflux_can_fuse_add_norm_mul_ex(cgraph, i, n_nodes, &uses, true, &fused_gamma)) {
            struct ggml_tensor * norm_node = ggml_graph_node(cgraph, i + 1);
            struct ggml_tensor * mul_node = ggml_graph_node(cgraph, i + 2);
            if (metaflux_sole_w4_matmul_consumers(cgraph, i + 3, n_nodes, last_exec, mul_node, &uses, f16_cast_allow_m1)) {
                uint64_t f16_va = 0, src_va = 0;
                const uint32_t m_rows = (uint32_t)mul_node->ne[1];
                const uint32_t k_cols = (uint32_t)mul_node->ne[0];
                if (mf_tensor_address(mul_node, &src_va) &&
                    mf_compute_reserve_activation_f16(m_rows, k_cols, &f16_va) &&
                    metaflux_dispatch_add_norm_mul_f16(node, norm_node, mul_node, fused_gamma, f16_va)) {
                    const size_t add_bytes = ggml_nbytes(node);
                    retire_written_input(&positions, (uintptr_t) node->data, add_bytes);
                    retire_written_input(&positions, (uintptr_t) mul_node->data, ggml_nbytes(mul_node));
                    activation.tensor = NULL;
                    const uint64_t v = input_version(&activation, mul_node);
                    mf_compute_commit_activation_f16(src_va, v, m_rows, k_cols);
                    last_gpu_node = mul_node;
                    i += 2;
                    continue;
                }
            }
        }
        fused_gamma = NULL;
        if (fuse_res_norm_cached != 0 &&
            metaflux_can_fuse_add_norm_mul(cgraph, i, n_nodes, &uses, &fused_gamma)) {
            struct ggml_tensor * norm_node = ggml_graph_node(cgraph, i + 1);
            struct ggml_tensor * mul_node = ggml_graph_node(cgraph, i + 2);
            if (i + 2 == last_exec) {
                mf_queue_set_graph_final(true);
            }
            bool dispatched = false;
            if (f16_cast_enabled && i + 2 < last_exec &&
                metaflux_sole_w4_matmul_consumers(cgraph, i + 3, n_nodes, last_exec, mul_node, &uses, f16_cast_allow_m1)) {
                uint64_t f16_va = 0, src_va = 0;
                const uint32_t m_rows = (uint32_t)mul_node->ne[1];
                const uint32_t k_cols = (uint32_t)mul_node->ne[0];
                if (mf_tensor_address(mul_node, &src_va) &&
                    mf_compute_reserve_activation_f16(m_rows, k_cols, &f16_va) &&
                    metaflux_dispatch_add_norm_mul_f16(node, norm_node, mul_node, fused_gamma, f16_va)) {
                    const size_t add_bytes = ggml_nbytes(node);
                    retire_written_input(&positions, (uintptr_t) node->data, add_bytes);
                    retire_written_input(&positions, (uintptr_t) mul_node->data, ggml_nbytes(mul_node));
                    activation.tensor = NULL;
                    const uint64_t v = input_version(&activation, mul_node);
                    mf_compute_commit_activation_f16(src_va, v, m_rows, k_cols);
                    dispatched = true;
                }
            }
            if (!dispatched && metaflux_dispatch_add_norm_mul(node, norm_node, mul_node, fused_gamma)) {
                if (positions.tensor || activation.tensor) {
                    const size_t add_bytes = ggml_nbytes(node);
                    const size_t mul_bytes = ggml_nbytes(mul_node);
                    retire_written_input(&positions, (uintptr_t) node->data, add_bytes);
                    retire_written_input(&activation, (uintptr_t) node->data, add_bytes);
                    retire_written_input(&positions, (uintptr_t) mul_node->data, mul_bytes);
                    retire_written_input(&activation, (uintptr_t) mul_node->data, mul_bytes);
                }
                dispatched = true;
            }
            if (dispatched) {
                last_gpu_node = mul_node;
                i += 2;
                continue;
            }
        }
        if (fuse_norm_mul_cached != 0 &&
            metaflux_can_fuse_norm_mul(cgraph, i, n_nodes, &uses, &fused_gamma)) {
            struct ggml_tensor * mul_node = ggml_graph_node(cgraph, i + 1);
            if (i + 1 == last_exec) {
                mf_queue_set_graph_final(true);
            }
            bool dispatched = false;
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
                    dispatched = true;
                }
            }
            if (!dispatched && metaflux_dispatch_norm_fused_mul(node, mul_node, fused_gamma)) {
                if (positions.tensor || activation.tensor) {
                    const size_t bytes = ggml_nbytes(mul_node);
                    retire_written_input(&positions, (uintptr_t) mul_node->data, bytes);
                    retire_written_input(&activation, (uintptr_t) mul_node->data, bytes);
                }
                dispatched = true;
            }
            if (dispatched) {
                last_gpu_node = mul_node;
                ++i;
                continue;
            }
        }
        if (f16_cast_enabled && node->op == GGML_OP_GLU && i < last_exec &&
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
        static int fuse_ffn_cached = -1;
        static int fuse_mm_res_norm_cached = -1;
        static int fuse_attn_f16_cached = -1;
        static int fuse_rope_kv_cached = -1;
        if (fuse_ffn_cached < 0) {
            const char *ffn_env = getenv("MF_METAFLUX_FUSE_FFN");
            const char *mrn_env = getenv("MF_METAFLUX_FUSE_MM_RES_NORM");
            const char *af16_env = getenv("MF_METAFLUX_FUSE_ATTN_F16");
            const char *rkv_env = getenv("MF_METAFLUX_FUSE_ROPE_KV");
            const char *audit_env = getenv("MF_GEMV_AUDIT");
            const bool audit_on = audit_env != NULL && atol(audit_env) > 0;
            fuse_ffn_cached = (!audit_on && (!ffn_env || strcmp(ffn_env, "0") != 0)) ? 1 : 0;
            fuse_mm_res_norm_cached = (!audit_on && (!mrn_env || strcmp(mrn_env, "0") != 0)) ? 1 : 0;
            fuse_attn_f16_cached = (!audit_on && (!af16_env || strcmp(af16_env, "0") != 0)) ? 1 : 0;
            fuse_rope_kv_cached = (!rkv_env || strcmp(rkv_env, "0") != 0) ? 1 : 0;
        }
        struct ggml_tensor * attn_view = NULL;
        if (f16_cast_enabled && fuse_attn_f16_cached != 0 &&
            metaflux_can_fuse_attn_f16(cgraph, i, n_nodes, last_exec, &uses, f16_cast_allow_m1, &attn_view)) {
            uint64_t f16_va = 0, src_va = 0;
            const uint32_t m_rows = (uint32_t)attn_view->ne[1];
            const uint32_t k_cols = (uint32_t)attn_view->ne[0];
            if (mf_tensor_address(attn_view, &src_va) &&
                mf_compute_reserve_activation_f16(m_rows, k_cols, &f16_va) &&
                mf_ops_dispatch_attn_f16(node, f16_va)) {
                retire_written_input(&positions, (uintptr_t)node->data, ggml_nbytes(node));
                activation.tensor = NULL;
                const uint64_t v = input_version(&activation, attn_view);
                mf_compute_commit_activation_f16(src_va, v, m_rows, k_cols);
                last_gpu_node = attn_view;
                ++i;
                continue;
            }
        }
        struct ggml_tensor * rope_view = NULL;
        struct ggml_tensor * rope_kv = NULL;
        int rope_kv_idx = -1;
        if (fuse_rope_kv_cached != 0 &&
            metaflux_can_fuse_rope_kv(cgraph, i, n_nodes, &uses, &rope_view, &rope_kv, &rope_kv_idx)) {
            if (rope_kv_idx == last_exec) {
                mf_queue_set_graph_final(true);
            }
            const uint64_t rv = rope_enabled ? input_version(&positions, node->src[1]) : 0;
            if (mf_ops_dispatch_rope_kv(node, rope_kv, rv, false)) {
                if (positions.tensor || activation.tensor) {
                    const size_t kv_bytes = ggml_nbytes(rope_kv);
                    retire_written_input(&positions, (uintptr_t)rope_kv->data, kv_bytes);
                    retire_written_input(&activation, (uintptr_t)rope_kv->data, kv_bytes);
                }
                last_gpu_node = rope_kv;
                /* If the immediately following meta-ops + SET_ROWS writes V cache independently, overlap via NO_BARRIER. */
                int v_idx = rope_kv_idx + 1;
                while (v_idx < last_exec && v_idx <= rope_kv_idx + 2) {
                    struct ggml_tensor * cand = ggml_graph_node(cgraph, v_idx);
                    if (cand && !ggml_is_empty(cand) && mf_meta_op(cand)) {
                        ++v_idx;
                    } else {
                        break;
                    }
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
        struct ggml_tensor * mrn_residual = NULL;
        struct ggml_tensor * mrn_gamma = NULL;
        if (fuse_mm_res_norm_cached != 0 && fuse_res_norm_cached != 0 &&
            mf_compute_weights_are_w4() && i + 3 < last_exec &&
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
        if (fuse_ffn_cached != 0 && mf_compute_weights_are_w4() && i + 2 < last_exec &&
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
        struct ggml_tensor * fused_bias = NULL;
        if (fuse_mm_bias_cached != 0 &&
            metaflux_can_fuse_matmul_bias(cgraph, i, n_nodes, &uses, &fused_bias)) {
            struct ggml_tensor * add_node = ggml_graph_node(cgraph, i + 1);
            if (i + 1 == last_exec) {
                mf_queue_set_graph_final(true);
            }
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
        uint64_t rope_version=0, cast_version=0;
        if (rope_enabled && node->op==GGML_OP_ROPE)
            rope_version=input_version(&positions,node->src[1]);
        if (cast_enabled && node->op==GGML_OP_MUL_MAT)
            cast_version=input_version(&activation,node->src[1]);
        if (metaflux_dispatch_norm(node) || metaflux_dispatch_elementwise(node) ||
            mf_ops_dispatch_versioned(node,rope_version) || mf_mul_mat_dispatch_versioned(node,cast_version)) {
            if ((positions.tensor || activation.tensor) && !mf_meta_op(node) && node->op!=GGML_OP_NONE) {
                const size_t bytes=ggml_nbytes(node);
                retire_written_input(&positions,(uintptr_t)node->data,bytes);
                retire_written_input(&activation,(uintptr_t)node->data,bytes);
            }
            last_gpu_node=node;
            continue;
        }
        mf_queue_set_graph_async(false);
        (void)mf_queue_flush();
        /* The client routed a node this backend does not execute. Saying so is
         * the honest answer: silence would leave the tensor stale. */
        if (getenv("MF_BACKEND_TRACE_OPS") != NULL) {
            fprintf(stderr,
                    "MetaFlux backend: cannot dispatch op=%d type=%d ne=%lld,%lld,%lld,%lld "
                    "src0=%d src1=%d data=%p src0_data=%p\n",
                    (int) node->op, (int) node->type, (long long) node->ne[0], (long long) node->ne[1],
                    (long long) node->ne[2], (long long) node->ne[3], node->src[0] ? (int) node->src[0]->type : -1,
                    node->src[1] ? (int) node->src[1]->type : -1, node->data,
                    node->src[0] ? node->src[0]->data : NULL);
            fflush(stderr);
        }
        return GGML_STATUS_FAILED;
    }
    mf_queue_set_graph_async(false);
    /* One wait per graph: the queue runs its packets in order, so waiting for the
     * last of them proves every dispatch of this graph finished. */
    return mf_queue_flush() ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
}

static const struct ggml_backend_i metaflux_backend_iface = {
    .get_name           = metaflux_backend_name,
    .free               = metaflux_backend_free,
    .set_tensor_async   = NULL,
    .get_tensor_async   = NULL,
    .set_tensor_2d_async = NULL,
    .get_tensor_2d_async = NULL,
    .cpy_tensor_async   = NULL,
    .synchronize        = NULL,
    .graph_plan_create  = NULL,
    .graph_plan_free    = NULL,
    .graph_plan_update  = NULL,
    .graph_plan_compute = NULL,
    .graph_compute      = metaflux_backend_graph_compute,
    .event_record       = NULL,
    .event_wait         = NULL,
    .graph_optimize     = NULL,
};

static ggml_backend_t metaflux_backend_create(ggml_backend_dev_t dev, const char * params) {
    (void) params;
    struct ggml_backend * backend = calloc(1, sizeof(struct ggml_backend));
    if (backend == NULL) {
        return NULL;
    }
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

/* A backend may publish functions beyond the standard interface. This one lets
 * a caller identify the device the module registers without opening it. */
const char * ggml_backend_metaflux_device_description(void) {
    return METAFLUX_DEVICE_DESC;
}

static void * metaflux_reg_proc_address(ggml_backend_reg_t reg, const char * name) {
    (void) reg;
    if (name == NULL) {
        return NULL;
    }
    if (strcmp(name, "ggml_backend_metaflux_device_description") == 0) {
        return (void *) ggml_backend_metaflux_device_description;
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

/* The client calls this first; a zero score means the module does not apply to
 * this system. */
int ggml_backend_score(void) {
    return 10;
}

ggml_backend_reg_t ggml_backend_init(void) {
    metaflux_device.reg = &metaflux_reg;
    metaflux_device.context = NULL;
    return &metaflux_reg;
}
