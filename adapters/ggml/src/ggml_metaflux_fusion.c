/* Graph consumer-use analysis, norm/elementwise predicates, and operator fusion matchers. */
#define _POSIX_C_SOURCE 200809L

#include "ggml_metaflux_internal.h"

#include "metaflux_compute.h"
#include "metaflux_matmul.h"
#include "metaflux_ops.h"
#include "metaflux_quant.h"
#include "metaflux_tensor.h"

#include <stdlib.h>
#include <string.h>

static float metaflux_op_param_f32(const struct ggml_tensor * node, int index) {
    float value = 0.0f;
    memcpy(&value, &node->op_params[index], sizeof(value));
    return value;
}

bool metaflux_ranges_disjoint(const void * a, size_t a_bytes, const void * b, size_t b_bytes) {
    const uintptr_t pa = (uintptr_t) a;
    const uintptr_t pb = (uintptr_t) b;
    return (pa + a_bytes <= pb) || (pb + b_bytes <= pa);
}

bool metaflux_norm_shape(const struct ggml_tensor * node, uint32_t * rows, uint32_t * hidden, float * eps) {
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

bool metaflux_elementwise_shape(const struct ggml_tensor * node, uint32_t * elements) {
    if (node == NULL || (node->op != GGML_OP_ADD && node->op != GGML_OP_MUL) || node->src[0] == NULL ||
        node->src[1] == NULL) {
        return false;
    }
    const struct ggml_tensor * a = node->src[0];
    const struct ggml_tensor * b = node->src[1];
    if (node->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return false;
    }
    if (a->ne[0] <= 0 || a->ne[1] <= 0 || (uint64_t)a->ne[0] * (uint64_t)a->ne[1] > UINT32_MAX - 255U ||
        a->ne[0] != b->ne[0] || (a->ne[1] != b->ne[1] && !(mf_gpu_compute_enabled() && b->ne[1] == 1)) ||
        node->ne[0] != a->ne[0] || node->ne[1] != a->ne[1] ||
        a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1 ||
        node->ne[2] != 1 || node->ne[3] != 1 || a->nb[0] != 4 || b->nb[0] != 4 || node->nb[0] != 4) {
        return false;
    }
    const size_t row_bytes = (size_t) a->ne[0] * sizeof(float);
    if ((size_t) a->nb[1] != row_bytes || (size_t) b->nb[1] != row_bytes ||
        (size_t) node->nb[1] != row_bytes) {
        return false;
    }
    *elements = (uint32_t) (a->ne[0] * a->ne[1]);
    return true;
}

bool metaflux_elementwise_ranges_ok(const struct ggml_tensor * node) {
    const struct ggml_tensor * a = node->src[0];
    const struct ggml_tensor * b = node->src[1];
    if (node->data == NULL || a->data == NULL || b->data == NULL) {
        return false;
    }
    const size_t bytes = ggml_nbytes(node), b_bytes = ggml_nbytes(b);
    const uintptr_t dst = (uintptr_t)node->data, pa = (uintptr_t)a->data, pb = (uintptr_t)b->data;
    return (dst == pa || dst + bytes <= pa || pa + bytes <= dst) &&
        ((dst == pb && b_bytes == bytes) || dst + bytes <= pb || pb + b_bytes <= dst);
}

bool metaflux_dispatch_norm(struct ggml_tensor * node) {
    uint32_t rows = 0, hidden = 0;
    float eps = 0.0f;
    if (!metaflux_norm_shape(node, &rows, &hidden, &eps) || node->data == NULL ||
        node->src[0]->data == NULL ||
        (node->src[1] != NULL && node->src[1]->data == NULL)) {
        return false;
    }
    mf_compute_norm_request request = {0};
    request.rows = rows; request.hidden = hidden; request.eps = eps;
    if (!mf_tensor_address(node, &request.y) || !mf_tensor_address(node->src[0], &request.x)) return false;
    if (node->src[1] && !mf_tensor_address(node->src[1], &request.gamma)) return false;
    return mf_adapter_compute(MF_COMPUTE_NORM, &request, sizeof(request), NULL, 0);
}

bool metaflux_dispatch_elementwise(struct ggml_tensor * node) {
    uint32_t elements = 0;
    if (!metaflux_elementwise_shape(node, &elements) || elements == 0 ||
        !metaflux_elementwise_ranges_ok(node)) {
        return false;
    }
    mf_compute_binary_request request = {0};
    request.n = elements;
    request.b_elements = (uint32_t)ggml_nelements(node->src[1]);
    if (!mf_tensor_address(node, &request.c) || !mf_tensor_address(node->src[0], &request.a) ||
        !mf_tensor_address(node->src[1], &request.b)) return false;
    return mf_adapter_compute(node->op == GGML_OP_ADD ? MF_COMPUTE_ADD : MF_COMPUTE_MUL,
                              &request, sizeof(request), NULL, 0);
}

bool metaflux_dispatch_norm_fused_mul(struct ggml_tensor * norm, struct ggml_tensor * mul,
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

bool metaflux_dispatch_norm_fused_mul_f16(struct ggml_tensor * norm, struct ggml_tensor * mul,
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

bool metaflux_dispatch_add_norm_mul(struct ggml_tensor * add, struct ggml_tensor * norm,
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

bool metaflux_dispatch_add_norm_mul_f16(struct ggml_tensor * add, struct ggml_tensor * norm,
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

void mf_use_table_build(mf_use_table_t * tbl, const struct ggml_cgraph * cgraph, int n_nodes) {
    static _Thread_local mf_use_entry_t tls_use_entries[MF_GRAPH_USE_SLOTS];
    static _Thread_local uint32_t tls_use_gen;
    tbl->entries = tls_use_entries;
    tbl->mask = MF_GRAPH_USE_SLOTS - 1U;
    tbl->gen = 0U;
    tbl->valid = false;
    if (n_nodes <= 0 || n_nodes > (int)(MF_GRAPH_USE_SLOTS / 2U)) {
        return;
    }
    if (++tls_use_gen == 0U) {
        memset(tls_use_entries, 0, sizeof(tls_use_entries));
        tls_use_gen = 1U;
    }
    tbl->gen = tls_use_gen;
    tbl->valid = true;
    for (int i = 0; i < n_nodes && tbl->valid; ++i) {
        const struct ggml_tensor * cur = ggml_graph_node((struct ggml_cgraph *) cgraph, i);
        if (cur == NULL) continue;
        if (cur->view_src != NULL) mf_use_table_inc(tbl, cur->view_src);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (cur->src[s] != NULL) mf_use_table_inc(tbl, cur->src[s]);
        }
    }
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

bool metaflux_can_fuse_norm_mul(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                const mf_use_table_t * uses, struct ggml_tensor ** out_gamma) {
    if (index + 1 >= n_nodes) return false;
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
    if (mul->ne[0] != norm->ne[0] || mul->ne[1] != norm->ne[1]) return false;
    struct ggml_tensor * gamma = NULL;
    if (mul->src[0] == norm && mul->src[1] != norm) gamma = mul->src[1];
    else if (mul->src[1] == norm && mul->src[0] != norm) gamma = mul->src[0];
    else return false;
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
    if (!(dst == px || dst + bytes <= px || px + bytes <= dst)) return false;
    if (!((dst == pg && gbytes == bytes) || dst + bytes <= pg || pg + gbytes <= dst)) return false;
    if (metaflux_has_later_consumer(cgraph, index + 2, n_nodes, norm, uses, 1U)) return false;
    *out_gamma = gamma;
    return true;
}

bool metaflux_can_fuse_add_norm_mul_ex(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                       const mf_use_table_t * uses, bool f16_only_out,
                                       struct ggml_tensor ** out_gamma) {
    if (index + 2 >= n_nodes) return false;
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
    if (!metaflux_can_fuse_norm_mul(cgraph, index + 1, n_nodes, uses, &gamma)) return false;
    const size_t bytes = ggml_nbytes(mul);
    const size_t gbytes = ggml_nbytes(gamma);
    if (!metaflux_ranges_disjoint(add->data, bytes, gamma->data, gbytes)) return false;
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

bool metaflux_can_fuse_add_norm_mul(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                    const mf_use_table_t * uses, struct ggml_tensor ** out_gamma) {
    return metaflux_can_fuse_add_norm_mul_ex(cgraph, index, n_nodes, uses, false, out_gamma);
}

#ifdef METAFLUX_GGML_BACKEND_VULKAN
static bool metaflux_affine_f16_coop_ok(const struct ggml_tensor * weight, int64_t m) {
    if (!weight || (weight->ne[1] % 128) != 0) return false;
    if (weight->type == GGML_TYPE_Q4_K) {
        if (m < 8) return false;
    } else if (weight->type == GGML_TYPE_Q6_K) {
        if (m < ((weight->ne[1] < 4096) ? 8 : 16)) return false;
    } else {
        return false;
    }
    static int enabled_cached = -1;
    if (enabled_cached < 0) {
        const char * e_wmma = getenv("MF_METAFLUX_AFFINE_WMMA");
        const char * e_comp = getenv("MF_METAFLUX_AFFINE_COMPACT");
        const char * e_af16 = getenv("MF_METAFLUX_AFFINE_F16");
        enabled_cached = ((!e_wmma || strcmp(e_wmma, "0") != 0) &&
                          (!e_comp || strcmp(e_comp, "0") != 0) &&
                          (!e_af16 || strcmp(e_af16, "0") != 0)) ? 1 : 0;
    }
    return enabled_cached != 0;
}
#endif

bool metaflux_sole_w4_matmul_consumers(const struct ggml_cgraph * cgraph, int next_index,
                                       int n_nodes, int last_exec,
                                       const struct ggml_tensor * out_tensor,
                                       const mf_use_table_t * uses, bool allow_m1) {
    if (!uses || !uses->valid || !out_tensor || !out_tensor->data || next_index > last_exec) return false;
    if (out_tensor->type != GGML_TYPE_F32 || out_tensor->ne[2] != 1 || out_tensor->ne[3] != 1 ||
        out_tensor->ne[0] <= 0 || out_tensor->ne[1] <= 0 || (out_tensor->ne[0] % 64) != 0) {
        return false;
    }
    if (out_tensor->ne[1] == 1 && !allow_m1) return false;
    if ((size_t)out_tensor->nb[0] != sizeof(float) ||
        (size_t)out_tensor->nb[1] != (size_t)out_tensor->ne[0] * sizeof(float)) {
        return false;
    }
    const uint32_t total = mf_use_table_count(uses, out_tensor);
    if (total < 1U || total > 4U) return false;
    uint32_t matched = 0U;
    const int scan_end = (next_index + 24 < n_nodes) ? (next_index + 24) : n_nodes;
    for (int j = next_index; j < scan_end; ++j) {
        const struct ggml_tensor * later = ggml_graph_node((struct ggml_cgraph *) cgraph, j);
        if (later == NULL || ggml_is_empty(later)) continue;
        if (later->view_src == out_tensor) return false;
        if (later->op == GGML_OP_MUL_MAT) {
            if (later->src[1] == out_tensor) {
                const bool is_aff = mf_affine_weight_selected(later->src[0]);
#ifdef METAFLUX_GGML_BACKEND_VULKAN
                const bool aff_ok = !is_aff || metaflux_affine_f16_coop_ok(later->src[0], out_tensor->ne[1]);
#else
                const bool aff_ok = !is_aff;
#endif
                if (later->src[0] == out_tensor || !mf_mul_mat_supported(later) ||
                    !aff_ok || later->src[0]->ne[0] != out_tensor->ne[0]) {
                    return false;
                }
                ++matched;
                if (matched == total) return true;
            } else if (later->src[0] == out_tensor ||
                       (mf_mul_mat_supported(later) && !mf_affine_weight_selected(later->src[0]))) {
                /* Another W4 matmul would overwrite the shared F16 activation scratch before
                 * all consumers of out_tensor finish; unrelated dense F32 matmuls (e.g. KV
                 * Hadamard rotations between Q/K/V) do not touch the W4 F16 scratch. */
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

static uint32_t metaflux_expected_ref_uses(const struct ggml_tensor * consumer,
                                           const struct ggml_tensor * target) {
    uint32_t u = (consumer->view_src == target) ? 1U : 0U;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (consumer->src[s] == target) ++u;
    }
    return u;
}

bool metaflux_can_fuse_sampling_top_k(const struct ggml_cgraph * cgraph, int index, int n_nodes,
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
        if (ad->src[0] == r2 && ad->src[1] != r2) logits_src = ad->src[1];
        else if (ad->src[1] == r2 && ad->src[0] != r2) logits_src = ad->src[0];
        else return false;
        if (!logits_src || logits_src->type != GGML_TYPE_F32 || logits_src->ne[1] != 1 ||
            logits_src->ne[2] != 1 || logits_src->ne[3] != 1 ||
            !n0->data || !logits_src->data || n0->data == logits_src->data) {
            return false;
        }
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
        struct ggml_tensor * r4_pre = NULL;
        struct ggml_tensor * cand_pre = ggml_graph_node((struct ggml_cgraph *) cgraph, next_i);
        if (cand_pre && !ggml_is_empty(cand_pre) && cand_pre->op == GGML_OP_RESHAPE &&
            cand_pre->src[0] == tk_in && next_i + 2 < n_nodes) {
            r4_pre = cand_pre;
            ++next_i;
        }
        struct ggml_tensor * tk = ggml_graph_node((struct ggml_cgraph *) cgraph, next_i);
        if (!tk || ggml_is_empty(tk) || tk->op != GGML_OP_TOP_K || tk->src[0] != tk_in) return false;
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
            if (r4_used != NULL) expected_ad_uses += metaflux_expected_ref_uses(r4_used, ad);
            if (mf_use_table_count(uses, ad) != expected_ad_uses) return false;
        }
        if (mf_use_table_count(uses, tk_in) != expected_tkin_uses) return false;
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

bool metaflux_can_fuse_matmul_bias(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                   const mf_use_table_t * uses, struct ggml_tensor ** out_bias) {
    if (index + 1 >= n_nodes) return false;
    struct ggml_tensor * mm = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * add = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    if (mm == NULL || add == NULL || ggml_is_empty(mm) || ggml_is_empty(add) ||
        mm->op != GGML_OP_MUL_MAT || add->op != GGML_OP_ADD ||
        add->src[0] == NULL || add->src[1] == NULL) {
        return false;
    }
    if (mf_affine_weight_selected(mm->src[0]) || !mf_mul_mat_supported(mm)) return false;
    uint32_t elements = 0;
    if (!metaflux_elementwise_shape(add, &elements) || !metaflux_elementwise_ranges_ok(add) ||
        add->ne[0] != mm->ne[0] || add->ne[1] != mm->ne[1] || add->nb[1] != mm->nb[1]) {
        return false;
    }
    struct ggml_tensor * bias = NULL;
    if (add->src[0] == mm && add->src[1] != mm) bias = add->src[1];
    else if (add->src[1] == mm && add->src[0] != mm) bias = add->src[0];
    else return false;
    if (bias->type != GGML_TYPE_F32 || bias->ne[0] != mm->ne[0] || bias->ne[1] != 1 ||
        bias->ne[2] != 1 || bias->ne[3] != 1 || bias->nb[0] != sizeof(float) ||
        bias->data == NULL || add->data == NULL ||
        (((uintptr_t) bias->data | (uintptr_t) add->data) & 15U) != 0U) {
        return false;
    }
    if (!metaflux_ranges_disjoint(add->data, ggml_nbytes(add), bias->data, ggml_nbytes(bias))) return false;
    if (metaflux_has_later_consumer(cgraph, index + 2, n_nodes, mm, uses, 1U)) return false;
    *out_bias = bias;
    return true;
}

bool metaflux_can_fuse_gate_up_swiglu(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                      const mf_use_table_t * uses,
                                      struct ggml_tensor ** out_gate,
                                      struct ggml_tensor ** out_up,
                                      struct ggml_tensor ** out_glu) {
    if (!uses || !uses->valid || index + 2 >= n_nodes) return false;
    struct ggml_tensor * mm0 = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * mm1 = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    struct ggml_tensor * glu = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 2);
    if (!mm0 || !mm1 || !glu || ggml_is_empty(mm0) || ggml_is_empty(mm1) || ggml_is_empty(glu)) return false;
    if (mm0->op != GGML_OP_MUL_MAT || mm1->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) return false;
    if (glu->op_params[0] != GGML_GLU_OP_SWIGLU || glu->op_params[1] != 0) return false;
    if (mm0->src[1] == NULL || mm0->src[1] != mm1->src[1]) return false;
    struct ggml_tensor * gate = NULL;
    struct ggml_tensor * up = NULL;
    if (glu->src[0] == mm0 && glu->src[1] == mm1) { gate = mm0; up = mm1; }
    else if (glu->src[0] == mm1 && glu->src[1] == mm0) { gate = mm1; up = mm0; }
    else return false;
    if (mf_use_table_count(uses, gate) != 1U || mf_use_table_count(uses, up) != 1U) return false;
    if (!mf_mul_mat_supported(gate) || !mf_mul_mat_supported(up)) {
        return false;
    }
    const bool gate_aff = mf_affine_weight_selected(gate->src[0]);
    const bool up_aff = mf_affine_weight_selected(up->src[0]);
    if (gate_aff || up_aff) {
#ifdef METAFLUX_GGML_BACKEND_VULKAN
        if (!(gate_aff && up_aff &&
              gate->src[0]->type == GGML_TYPE_Q4_K && up->src[0]->type == GGML_TYPE_Q4_K &&
              metaflux_affine_f16_coop_ok(gate->src[0], gate->src[1]->ne[1]) &&
              metaflux_affine_f16_coop_ok(up->src[0], up->src[1]->ne[1]))) {
            return false;
        }
#else
        return false;
#endif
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

static bool metaflux_qkv_proj_valid(struct ggml_tensor * mm, struct ggml_tensor * dst,
                                    const struct ggml_tensor * cur) {
    if (!mm || !dst || ggml_is_empty(mm) || ggml_is_empty(dst) || mm->op != GGML_OP_MUL_MAT ||
        mm->src[1] != cur || !mm->src[0] || !dst->data ||
        !mf_mul_mat_supported(mm) || mf_affine_weight_selected(mm->src[0])) {
        return false;
    }
    const int64_t n = mm->src[0]->ne[1];
    const int64_t k = mm->src[0]->ne[0];
    if (n <= 0 || (n % 128) != 0 || k <= 0 || (k % 64) != 0 ||
        dst->type != GGML_TYPE_F32 || dst->ne[0] != n || dst->ne[1] != cur->ne[1] ||
        dst->ne[2] != 1 || dst->ne[3] != 1 || (size_t)dst->nb[0] != sizeof(float) ||
        (size_t)dst->nb[1] != (size_t)n * sizeof(float) ||
        (((uintptr_t)dst->data) & 15U) != 0U) {
        return false;
    }
    return metaflux_ranges_disjoint(dst->data, ggml_nbytes(dst), cur->data, ggml_nbytes(cur));
}

bool metaflux_can_fuse_qkv(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                           int last_exec, const mf_use_table_t * uses, bool allow_bias,
                           mf_qkv_fusion_t * out) {
    if (!uses || !uses->valid || !out || index >= last_exec) return false;
    struct ggml_tensor * mm0 = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    if (!mm0 || ggml_is_empty(mm0) || mm0->op != GGML_OP_MUL_MAT || !mm0->src[1] || !mm0->src[1]->data) {
        return false;
    }
    struct ggml_tensor * cur = mm0->src[1];
    const int64_t m = cur->ne[1];
    if (m < 1 || m > 2048 || cur->ne[2] != 1 || cur->ne[3] != 1) return false;
    if (mf_use_table_count(uses, cur) < 2U) return false;

    struct ggml_tensor * bias0 = NULL;
    struct ggml_tensor * dst0 = mm0;
    int end0 = index;
    if (allow_bias && metaflux_can_fuse_matmul_bias(cgraph, index, n_nodes, uses, &bias0)) {
        dst0 = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
        end0 = index + 1;
    }
    if (end0 >= last_exec || !metaflux_qkv_proj_valid(mm0, dst0, cur)) return false;

    memset(out, 0, sizeof(*out));
    out->count = 1U;
    out->mm[0] = mm0;
    out->bias[0] = bias0;
    out->dst[0] = dst0;
    out->mm_idx[0] = index;
    out->end_idx[0] = end0;
    out->redirect_proj = -1;
    out->redirect_rope = NULL;

    const size_t cur_bytes = ggml_nbytes(cur);
    const int max_scan = (index + 40 < last_exec) ? (index + 40) : last_exec;
    for (int j = end0 + 1; j < max_scan && out->count < 3U; ++j) {
        struct ggml_tensor * cand = ggml_graph_node((struct ggml_cgraph *) cgraph, j);
        if (!cand || ggml_is_empty(cand)) continue;
        if (cand->op == GGML_OP_FLASH_ATTN_EXT || cand->op == GGML_OP_RMS_NORM ||
            cand->op == GGML_OP_GLU) {
            break;
        }
        if (cand->op == GGML_OP_MUL_MAT && cand->src[1] == cur) {
            struct ggml_tensor * bias_p = NULL;
            struct ggml_tensor * dst_p = cand;
            int end_p = j;
            if (allow_bias && metaflux_can_fuse_matmul_bias(cgraph, j, n_nodes, uses, &bias_p)) {
                dst_p = ggml_graph_node((struct ggml_cgraph *) cgraph, j + 1);
                end_p = j + 1;
            }
            if (end_p < last_exec && metaflux_qkv_proj_valid(cand, dst_p, cur) &&
                cand->src[0]->ne[0] == mm0->src[0]->ne[0]) {
                const size_t dst_p_bytes = ggml_nbytes(dst_p);
                bool ok = true;
                for (uint32_t q = 0U; q < out->count && ok; ++q) {
                    if ((int)q != out->redirect_proj &&
                        !metaflux_ranges_disjoint(dst_p->data, dst_p_bytes,
                                                  out->dst[q]->data, ggml_nbytes(out->dst[q]))) {
                        ok = false;
                    }
                    if (out->bias[q] && !metaflux_ranges_disjoint(dst_p->data, dst_p_bytes,
                                                                  out->bias[q]->data, ggml_nbytes(out->bias[q]))) {
                        ok = false;
                    }
                    if (bias_p && (int)q != out->redirect_proj &&
                        !metaflux_ranges_disjoint(out->dst[q]->data, ggml_nbytes(out->dst[q]),
                                                  bias_p->data, ggml_nbytes(bias_p))) {
                        ok = false;
                    }
                }
                /* Verify no intervening non-meta op in (end0, j) reads or overwrites dst_p.
                 * Account for fused ROPE+Hadamard (in-place on src[0], never writes rope->data)
                 * and fused V_had+SET_ROWS (writes KV cache directly, never writes mm->data). */
                for (int k = end0 + 1; k < j && ok; ++k) {
                    const struct ggml_tensor * inter = ggml_graph_node((struct ggml_cgraph *) cgraph, k);
                    if (!inter || ggml_is_empty(inter) ||
                        inter->op == GGML_OP_RESHAPE || inter->op == GGML_OP_VIEW ||
                        inter->op == GGML_OP_PERMUTE || inter->op == GGML_OP_TRANSPOSE) {
                        continue;
                    }
                    bool is_claimed = false;
                    for (uint32_t q = 1U; q < out->count; ++q) {
                        if (k == out->mm_idx[q] || k == out->end_idx[q]) {
                            is_claimed = true;
                            break;
                        }
                    }
                    if (is_claimed) continue;
                    struct ggml_tensor * rg_mm = NULL;
                    struct ggml_tensor * rg_kv = NULL;
                    struct ggml_tensor * rg_view = NULL;
                    int rg_end = -1;
                    if (inter->op == GGML_OP_ROPE &&
                        metaflux_can_fuse_rope_small_f32_matmul(cgraph, k, n_nodes, last_exec, uses,
                                                                &rg_mm, &rg_kv, &rg_end) &&
                        rg_end < j) {
                        const struct ggml_tensor * wr = rg_kv ? rg_kv : rg_mm;
                        const bool src_redir = (inter == out->redirect_rope);
                        if ((wr->data && !metaflux_ranges_disjoint(wr->data, ggml_nbytes(wr), dst_p->data, dst_p_bytes)) ||
                            (!src_redir && inter->src[0] && inter->src[0]->data &&
                             !metaflux_ranges_disjoint(inter->src[0]->data, ggml_nbytes(inter->src[0]), dst_p->data, dst_p_bytes))) {
                            ok = false;
                            break;
                        }
                        k = rg_end;
                        continue;
                    }
                    if (inter->op == GGML_OP_ROPE &&
                        metaflux_can_fuse_rope_kv(cgraph, k, n_nodes, uses,
                                                  &rg_view, &rg_kv, &rg_end) &&
                        rg_end < j) {
                        const bool src_redir = (inter == out->redirect_rope);
                        if ((rg_kv->data && !metaflux_ranges_disjoint(rg_kv->data, ggml_nbytes(rg_kv), dst_p->data, dst_p_bytes)) ||
                            (!src_redir && inter->src[0] && inter->src[0]->data &&
                             !metaflux_ranges_disjoint(inter->src[0]->data, ggml_nbytes(inter->src[0]), dst_p->data, dst_p_bytes))) {
                            ok = false;
                            break;
                        }
                        k = rg_end;
                        continue;
                    }
                    struct ggml_tensor * skv = NULL;
                    int skv_idx = -1;
                    bool skv_imm = false;
                    if (inter->op == GGML_OP_MUL_MAT &&
                        metaflux_can_fuse_small_f32_matmul_kv(cgraph, k, n_nodes, last_exec, uses,
                                                              &skv, &skv_idx, &skv_imm)) {
                        if ((skv->data && !metaflux_ranges_disjoint(skv->data, ggml_nbytes(skv), dst_p->data, dst_p_bytes)) ||
                            (inter->src[1] && inter->src[1]->data &&
                             !metaflux_ranges_disjoint(inter->src[1]->data, ggml_nbytes(inter->src[1]), dst_p->data, dst_p_bytes))) {
                            ok = false;
                            break;
                        }
                        continue;
                    }
                    if (inter->data &&
                        !metaflux_ranges_disjoint(inter->data, ggml_nbytes(inter), dst_p->data, dst_p_bytes)) {
                        ok = false;
                        break;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (inter->src[s] && inter->src[s]->data &&
                            !metaflux_ranges_disjoint(inter->src[s]->data, ggml_nbytes(inter->src[s]),
                                                      dst_p->data, dst_p_bytes)) {
                            ok = false;
                            break;
                        }
                    }
                }
                /* If dst_p aliased an earlier projection's scratch (e.g. K_proj reusing V_proj's
                 * GGML slot), redirect dst_p into an isolated GPU scratch buffer whenever its sole
                 * consumer is a fused ROPE+Hadamard(+KV) op immediately after end_p. */
                struct ggml_tensor * redir_rope = NULL;
                bool redir_is_kv = false;
                if (!ok && out->redirect_proj < 0 && end_p + 2 < last_exec) {
                    struct ggml_tensor * r_node = ggml_graph_node((struct ggml_cgraph *) cgraph, end_p + 1);
                    struct ggml_tensor * rope_node = ggml_graph_node((struct ggml_cgraph *) cgraph, end_p + 2);
                    struct ggml_tensor * tmp_mm = NULL;
                    struct ggml_tensor * tmp_kv = NULL;
                    struct ggml_tensor * tmp_view = NULL;
                    int tmp_end = -1;
                    bool is_rg = false;
                    bool is_rkv = false;
                    if (r_node && rope_node && !ggml_is_empty(r_node) && !ggml_is_empty(rope_node) &&
                        (r_node->op == GGML_OP_RESHAPE || r_node->op == GGML_OP_VIEW) &&
                        r_node->src[0] == dst_p && r_node->data == dst_p->data &&
                        ggml_nbytes(r_node) == dst_p_bytes &&
                        rope_node->op == GGML_OP_ROPE && rope_node->src[0] == r_node &&
                        mf_use_table_count(uses, dst_p) == metaflux_expected_ref_uses(r_node, dst_p) &&
                        mf_use_table_count(uses, r_node) == metaflux_expected_ref_uses(rope_node, r_node)) {
                        is_rg = metaflux_can_fuse_rope_small_f32_matmul(
                            cgraph, end_p + 2, n_nodes, last_exec, uses, &tmp_mm, &tmp_kv, &tmp_end);
                        if (!is_rg) {
                            is_rkv = metaflux_can_fuse_rope_kv(
                                cgraph, end_p + 2, n_nodes, uses, &tmp_view, &tmp_kv, &tmp_end);
                        }
                    }
                    if (is_rg || is_rkv) {
                        /* Verify bias_p does not overlap any existing non-redirected output. */
                        bool bias_ok = true;
                        if (bias_p) {
                            for (uint32_t q = 0U; q < out->count; ++q) {
                                if (!metaflux_ranges_disjoint(out->dst[q]->data, ggml_nbytes(out->dst[q]),
                                                              bias_p->data, ggml_nbytes(bias_p))) {
                                    bias_ok = false;
                                    break;
                                }
                            }
                        }
                        if (bias_ok) {
                            ok = true;
                            redir_rope = rope_node;
                            redir_is_kv = is_rkv;
                        }
                    }
                }
                if (ok) {
                    const uint32_t idx = out->count++;
                    out->mm[idx] = cand;
                    out->bias[idx] = bias_p;
                    out->dst[idx] = dst_p;
                    out->mm_idx[idx] = j;
                    out->end_idx[idx] = end_p;
                    if (redir_rope != NULL) {
                        out->redirect_proj = (int)idx;
                        out->redirect_rope = redir_rope;
                        out->redirect_rope_is_kv = redir_is_kv;
                    }
                    j = end_p;
                    continue;
                }
            }
        }
        /* Stop if any non-meta op mutates the shared input activation cur (skipping dead
         * fused ROPE intermediate outputs). */
        if (cand->op == GGML_OP_ROPE) {
            struct ggml_tensor * rg_mm = NULL;
            struct ggml_tensor * rg_kv = NULL;
            struct ggml_tensor * rg_view = NULL;
            int rg_end = -1;
            if (metaflux_can_fuse_rope_small_f32_matmul(cgraph, j, n_nodes, last_exec, uses,
                                                        &rg_mm, &rg_kv, &rg_end)) {
                const struct ggml_tensor * wr = rg_kv ? rg_kv : rg_mm;
                if (wr->data && !metaflux_ranges_disjoint(wr->data, ggml_nbytes(wr), cur->data, cur_bytes)) {
                    break;
                }
                j = rg_end;
                continue;
            }
            if (metaflux_can_fuse_rope_kv(cgraph, j, n_nodes, uses, &rg_view, &rg_kv, &rg_end)) {
                if (rg_kv->data && !metaflux_ranges_disjoint(rg_kv->data, ggml_nbytes(rg_kv), cur->data, cur_bytes)) {
                    break;
                }
                j = rg_end;
                continue;
            }
        }
        if (cand->op != GGML_OP_RESHAPE && cand->op != GGML_OP_VIEW &&
            cand->op != GGML_OP_PERMUTE && cand->op != GGML_OP_TRANSPOSE &&
            cand->data != NULL &&
            !metaflux_ranges_disjoint(cand->data, ggml_nbytes(cand), cur->data, cur_bytes)) {
            break;
        }
    }

    if (out->count < 2U) return false;
    uint32_t total_tiles = 0U;
    for (uint32_t p = 0U; p < out->count; ++p) {
        total_tiles += (uint32_t)(out->mm[p]->src[0]->ne[1] >> 7);
    }
    /* Ensure fused split_k=1 grid saturates CUs (e.g. Q+K+V = 36 tiles, Q+K = 32 tiles). */
    return (total_tiles >= 20U) || (m > 32);
}

bool metaflux_can_fuse_matmul_add_norm_mul(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                           const mf_use_table_t * uses,
                                           struct ggml_tensor ** out_residual,
                                           struct ggml_tensor ** out_gamma) {
    if (!uses || !uses->valid || index + 3 >= n_nodes) return false;
    struct ggml_tensor * mm = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * add = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    if (!mm || !add || ggml_is_empty(mm) || ggml_is_empty(add) ||
        mm->op != GGML_OP_MUL_MAT || add->op != GGML_OP_ADD ||
        !add->src[0] || !add->src[1]) {
        return false;
    }
    if (mm->ne[1] > 2048 || mm->ne[0] > 4096 || (mm->ne[0] & 3) != 0 ||
        mf_use_table_count(uses, mm) != 1U ||
        !mf_mul_mat_supported(mm) || mf_affine_weight_selected(mm->src[0])) {
        return false;
    }
    struct ggml_tensor * residual = NULL;
    if (add->src[0] == mm && add->src[1] != mm) residual = add->src[1];
    else if (add->src[1] == mm && add->src[0] != mm) residual = add->src[0];
    else return false;
    struct ggml_tensor * norm = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 2);
    struct ggml_tensor * mul = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 3);
    if (!norm || !mul || ggml_is_empty(norm) || ggml_is_empty(mul) ||
        norm->op != GGML_OP_RMS_NORM || norm->src[0] != add || norm->src[1] != NULL) {
        return false;
    }
    uint32_t elements = 0;
    if (!metaflux_elementwise_shape(add, &elements) || add->src[0]->ne[1] != add->src[1]->ne[1]) return false;
    struct ggml_tensor * gamma = NULL;
    if (!metaflux_can_fuse_norm_mul(cgraph, index + 2, n_nodes, uses, &gamma)) return false;
    const size_t bytes = ggml_nbytes(mul);
    const size_t gbytes = ggml_nbytes(gamma);
    if (!residual->data || !add->data || !gamma->data || !mul->data ||
        (((uintptr_t)residual->data | (uintptr_t)add->data | (uintptr_t)gamma->data | (uintptr_t)mul->data) & 15U) != 0U) {
        return false;
    }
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

bool metaflux_can_fuse_rope_kv(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                               const mf_use_table_t * uses,
                               struct ggml_tensor ** out_view,
                               struct ggml_tensor ** out_kv,
                               int * out_kv_index) {
    if (!uses || !uses->valid || index + 2 >= n_nodes) return false;
    struct ggml_tensor * rope = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * view = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    if (!rope || !view || ggml_is_empty(rope) || ggml_is_empty(view)) return false;
    if (rope->op != GGML_OP_ROPE || (view->op != GGML_OP_VIEW && view->op != GGML_OP_RESHAPE)) return false;
    if (view->src[0] != rope || !rope->data || !view->data || view->data != rope->data ||
        view->type != GGML_TYPE_F32 ||
        view->ne[0] != rope->ne[0] * rope->ne[1] || view->ne[1] != rope->ne[2] ||
        view->ne[2] != 1 || view->ne[3] != 1 ||
        (size_t)view->nb[0] != sizeof(float) ||
        (size_t)view->nb[1] != (size_t)view->ne[0] * sizeof(float)) {
        return false;
    }
    int kv_idx = index + 2;
    struct ggml_tensor * kv = ggml_graph_node((struct ggml_cgraph *) cgraph, kv_idx);
    if (kv && !ggml_is_empty(kv) && mf_meta_op(kv) && kv->src[0] != rope && kv->src[0] != view &&
        kv->view_src != rope && kv->view_src != view && kv_idx + 1 < n_nodes) {
        ++kv_idx;
        kv = ggml_graph_node((struct ggml_cgraph *) cgraph, kv_idx);
    }
    if (!kv || ggml_is_empty(kv) || kv->op != GGML_OP_SET_ROWS || kv->src[0] != view) return false;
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

bool metaflux_can_fuse_attn_f16(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                int last_exec, const mf_use_table_t * uses, bool allow_m1,
                                struct ggml_tensor ** out_view) {
    if (!uses || !uses->valid || index + 1 >= last_exec) return false;
    struct ggml_tensor * attn = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * view = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    if (!attn || !view || ggml_is_empty(attn) || ggml_is_empty(view) ||
        attn->op != GGML_OP_FLASH_ATTN_EXT ||
        (view->op != GGML_OP_RESHAPE && view->op != GGML_OP_VIEW)) {
        return false;
    }
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    const bool valid_dk = (attn->ne[0] == 128 || attn->ne[0] == 64);
#else
    const bool valid_dk = (attn->ne[0] == 128);
#endif
    const size_t dk_sz = (size_t) attn->ne[0];
    if (!valid_dk || attn->ne[3] < 1 || attn->ne[3] > 32 ||
        (size_t)attn->nb[0] != sizeof(float) ||
        (size_t)attn->nb[1] != dk_sz * sizeof(float) ||
        (size_t)attn->nb[2] != (size_t)attn->ne[1] * dk_sz * sizeof(float) ||
        (attn->ne[3] > 1 && (size_t)attn->nb[3] != (size_t)attn->ne[2] * (size_t)attn->nb[2])) {
        return false;
    }
    if (view->src[0] != attn || !attn->data || view->data != attn->data ||
        view->type != GGML_TYPE_F32 ||
        view->ne[0] != attn->ne[0] * attn->ne[1] || view->ne[1] != attn->ne[2] * attn->ne[3] ||
        view->ne[2] != 1 || view->ne[3] != 1 ||
        (size_t)view->nb[0] != sizeof(float) ||
        (size_t)view->nb[1] != (size_t)view->ne[0] * sizeof(float)) {
        return false;
    }
    const uint32_t expected_attn_uses = (view->view_src == attn ? 1U : 0U) + (view->src[0] == attn ? 1U : 0U);
    if (mf_use_table_count(uses, attn) != expected_attn_uses) return false;
    if (!metaflux_sole_w4_matmul_consumers(cgraph, index + 2, n_nodes, last_exec, view, uses, allow_m1)) {
        return false;
    }
    *out_view = view;
    return true;
}

bool metaflux_can_fuse_small_f32_matmul_f16(const struct ggml_cgraph * cgraph, int index,
                                            int n_nodes, int last_exec,
                                            const mf_use_table_t * uses, bool allow_m1,
                                            struct ggml_tensor ** out_view, int * out_end_idx) {
    if (!uses || !uses->valid || index >= last_exec) return false;
    struct ggml_tensor * mm = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    if (!mm || ggml_is_empty(mm) || !mf_ops_small_f32_matmul_supported(mm) ||
        mm->data == NULL) {
        return false;
    }
    const size_t mm_bytes = ggml_nbytes(mm);
    struct ggml_tensor * cur = mm;
    int cur_idx = index;
    for (int step = 0; step <= 3; ++step) {
        if (cur_idx < last_exec &&
            metaflux_sole_w4_matmul_consumers(cgraph, cur_idx + 1, n_nodes, last_exec, cur, uses,
                                              allow_m1)) {
            *out_view = cur;
            *out_end_idx = cur_idx;
            return true;
        }
        if (cur_idx + 1 >= last_exec) break;
        struct ggml_tensor * nxt = ggml_graph_node((struct ggml_cgraph *) cgraph, cur_idx + 1);
        if (!nxt || ggml_is_empty(nxt) ||
            (nxt->op != GGML_OP_RESHAPE && nxt->op != GGML_OP_VIEW) ||
            nxt->src[0] != cur || nxt->data != cur->data || nxt->type != GGML_TYPE_F32 ||
            ggml_nbytes(nxt) != mm_bytes ||
            (size_t)nxt->nb[0] != sizeof(float) ||
            (size_t)nxt->nb[1] != (size_t)nxt->ne[0] * sizeof(float) ||
            (nxt->ne[2] > 1 && (size_t)nxt->nb[2] != (size_t)nxt->ne[1] * (size_t)nxt->nb[1]) ||
            (nxt->ne[3] > 1 && (size_t)nxt->nb[3] != (size_t)nxt->ne[2] * (size_t)nxt->nb[2])) {
            break;
        }
        if (mf_use_table_count(uses, cur) != metaflux_expected_ref_uses(nxt, cur)) {
            break;
        }
        cur = nxt;
        ++cur_idx;
    }
    return false;
}

bool metaflux_can_fuse_small_f32_matmul_kv(const struct ggml_cgraph * cgraph, int index,
                                           int n_nodes, int last_exec, const mf_use_table_t * uses,
                                           struct ggml_tensor ** out_kv, int * out_kv_idx,
                                           bool * out_immediate) {
    if (!uses || !uses->valid || index + 1 >= n_nodes) return false;
    struct ggml_tensor * mm = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    if (!mm || ggml_is_empty(mm) || !mf_ops_small_f32_matmul_supported(mm) ||
        !mm->data || !mm->src[0]->data || !mm->src[1]->data) {
        return false;
    }
    const int64_t n = mm->src[0]->ne[1];
    const int64_t k = mm->src[0]->ne[0];
    const int64_t m = mm->src[1]->ne[1];
    if ((n & 31) != 0 || (k & 15) != 0) {
        return false;
    }
    if ((((uintptr_t)mm->src[0]->data | (uintptr_t)mm->src[1]->data) & 15U) != 0U) {
        return false;
    }
    const size_t mm_bytes = ggml_nbytes(mm);
    struct ggml_tensor * chain[4];
    int chain_len = 1;
    chain[0] = mm;
    bool all_meta_between = true;
    struct ggml_tensor * kv = NULL;
    int kv_idx = -1;

    /* Scan forward up to 24 nodes: K_had -> reshape -> view -> SET_ROWS is immediate (+3),
     * while V_had -> reshape -> (K_proj, K_bias, K_rope, K_had, K_set_rows) -> view -> SET_ROWS
     * is ~12 nodes ahead with completely disjoint K-branch ops in between. */
    const int max_scan = (index + 24 < n_nodes) ? (index + 24) : n_nodes;
    for (int scan_idx = index + 1; scan_idx < max_scan; ++scan_idx) {
        struct ggml_tensor * nxt = ggml_graph_node((struct ggml_cgraph *) cgraph, scan_idx);
        if (!nxt || ggml_is_empty(nxt)) continue;
        struct ggml_tensor * cur = chain[chain_len - 1];
        if (nxt->op == GGML_OP_SET_ROWS && nxt->src[0] == cur) {
            kv = nxt;
            kv_idx = scan_idx;
            break;
        }
        if ((nxt->op == GGML_OP_RESHAPE || nxt->op == GGML_OP_VIEW) && nxt->src[0] == cur) {
            if (chain_len >= 4 || nxt->data != cur->data || nxt->type != GGML_TYPE_F32 ||
                ggml_nbytes(nxt) != mm_bytes ||
                (size_t)nxt->nb[0] != sizeof(float) ||
                (size_t)nxt->nb[1] != (size_t)nxt->ne[0] * sizeof(float) ||
                (nxt->ne[2] > 1 && (size_t)nxt->nb[2] != (size_t)nxt->ne[1] * (size_t)nxt->nb[1]) ||
                (nxt->ne[3] > 1 && (size_t)nxt->nb[3] != (size_t)nxt->ne[2] * (size_t)nxt->nb[2])) {
                return false;
            }
            chain[chain_len++] = nxt;
            continue;
        }
        if (!mf_meta_op(nxt)) {
            all_meta_between = false;
        }
    }
    if (!kv || kv_idx < 0) return false;
    if (!all_meta_between && kv_idx >= last_exec) return false;
    if (kv->type != GGML_TYPE_F16 && kv->type != GGML_TYPE_Q8_0 && kv->type != GGML_TYPE_Q4_0) {
        return false;
    }
    if (!kv->data || !kv->src[1] || !kv->src[1]->data) return false;
    const int64_t cols = kv->ne[0];
    if (cols <= 0 || (cols % n) != 0 || kv->src[0]->ne[0] != cols) return false;
    const int64_t sub_per_tok = cols / n;
    if (kv->src[0]->ne[1] * sub_per_tok != m) return false;

    /* Verify that EVERY tensor in chain[0..chain_len-1] is referenced ONLY by later members
     * of chain[] and kv (accounts for ggml_view_2d pointing view_src at root mm!). */
    for (int r = 0; r < chain_len; ++r) {
        uint32_t expected = metaflux_expected_ref_uses(kv, chain[r]);
        for (int q = r + 1; q < chain_len; ++q) {
            expected += metaflux_expected_ref_uses(chain[q], chain[r]);
        }
        if (mf_use_table_count(uses, chain[r]) != expected) {
            return false;
        }
    }

    const size_t kv_bytes = ggml_nbytes(kv);
    const size_t idx_bytes = ggml_nbytes(kv->src[1]);
    if (!metaflux_ranges_disjoint(kv->data, kv_bytes, mm->src[0]->data, ggml_nbytes(mm->src[0])) ||
        !metaflux_ranges_disjoint(kv->data, kv_bytes, mm->src[1]->data, ggml_nbytes(mm->src[1]))) {
        return false;
    }

    /* If non-meta ops sit between mm and kv (e.g. K branch between V_had and V_set_rows),
     * verify kv->src[1] (indices) is already ready and no intervening op reads/writes kv->data
     * or writes kv->src[1]->data. */
    if (!all_meta_between) {
        if (kv->src[1]->op != GGML_OP_NONE) return false;
        for (int j = index + 1; j < kv_idx; ++j) {
            struct ggml_tensor * mid = ggml_graph_node((struct ggml_cgraph *) cgraph, j);
            if (!mid || ggml_is_empty(mid) || mf_meta_op(mid)) continue;
            if (mid->data != NULL) {
                const size_t mb = ggml_nbytes(mid);
                if (!metaflux_ranges_disjoint(mid->data, mb, kv->data, kv_bytes) ||
                    !metaflux_ranges_disjoint(mid->data, mb, kv->src[1]->data, idx_bytes)) {
                    return false;
                }
            }
            for (int si = 0; si < GGML_MAX_SRC; ++si) {
                if (mid->src[si] != NULL && mid->src[si]->data != NULL) {
                    if (!metaflux_ranges_disjoint(mid->src[si]->data, ggml_nbytes(mid->src[si]),
                                                  kv->data, kv_bytes)) {
                        return false;
                    }
                }
            }
        }
    }

    *out_kv = kv;
    *out_kv_idx = kv_idx;
    *out_immediate = all_meta_between;
    return true;
}

bool metaflux_can_fuse_rope_small_f32_matmul(const struct ggml_cgraph * cgraph, int index,
                                             int n_nodes, int last_exec,
                                             const mf_use_table_t * uses,
                                             struct ggml_tensor ** out_mm,
                                             struct ggml_tensor ** out_kv,
                                             int * out_end_idx) {
    if (!uses || !uses->valid || index + 2 >= n_nodes) return false;
    struct ggml_tensor * rope = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    struct ggml_tensor * reshape = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 1);
    struct ggml_tensor * mm = ggml_graph_node((struct ggml_cgraph *) cgraph, index + 2);
    if (!rope || !reshape || !mm || ggml_is_empty(rope) || ggml_is_empty(reshape) ||
        ggml_is_empty(mm)) {
        return false;
    }
    if (rope->op != GGML_OP_ROPE ||
        (reshape->op != GGML_OP_RESHAPE && reshape->op != GGML_OP_VIEW) ||
        mm->op != GGML_OP_MUL_MAT || !mf_ops_small_f32_matmul_supported(mm)) {
        return false;
    }
    if (!rope->src[0] || !rope->src[0]->data || !rope->src[1] || !rope->src[1]->data ||
        !rope->data || reshape->src[0] != rope || reshape->data != rope->data ||
        reshape->type != GGML_TYPE_F32 || mm->src[1] != reshape || !mm->src[0]->data) {
        return false;
    }
    const int64_t head_dim = rope->ne[0];
    const int64_t n_head = rope->ne[1];
    const int64_t n_tokens = rope->ne[2];
    const int64_t rows = n_head * n_tokens;
    const int64_t n = mm->src[0]->ne[1];
    const int64_t k = mm->src[0]->ne[0];
    if (rope->ne[3] != 1 || head_dim <= 0 || head_dim > 128 || (head_dim & 15) != 0 ||
        k != head_dim || (n & 31) != 0 || reshape->ne[0] != head_dim || reshape->ne[1] != rows ||
        reshape->ne[2] != 1 || reshape->ne[3] != 1 ||
        (size_t)reshape->nb[0] != sizeof(float) ||
        (size_t)reshape->nb[1] != (size_t)head_dim * sizeof(float)) {
        return false;
    }
    if ((((uintptr_t)rope->src[0]->data | (uintptr_t)mm->src[0]->data) & 15U) != 0U) {
        return false;
    }
    const uint32_t exp_rope =
        metaflux_expected_ref_uses(reshape, rope) + metaflux_expected_ref_uses(mm, rope);
    const uint32_t exp_reshape = metaflux_expected_ref_uses(mm, reshape);
    if (mf_use_table_count(uses, rope) != exp_rope ||
        mf_use_table_count(uses, reshape) != exp_reshape) {
        return false;
    }

    /* Check if mm immediately feeds SET_ROWS (K_rope -> K_had -> K_set_rows: 6 ops into 1!). */
    struct ggml_tensor * kv = NULL;
    int kv_idx = -1;
    bool kv_imm = false;
    if (metaflux_can_fuse_small_f32_matmul_kv(cgraph, index + 2, n_nodes, last_exec, uses,
                                              &kv, &kv_idx, &kv_imm) &&
        kv_imm) {
        const size_t kv_bytes = ggml_nbytes(kv);
        if (metaflux_ranges_disjoint(kv->data, kv_bytes, rope->src[0]->data, ggml_nbytes(rope->src[0])) &&
            metaflux_ranges_disjoint(kv->data, kv_bytes, mm->src[0]->data, ggml_nbytes(mm->src[0]))) {
            *out_mm = mm;
            *out_kv = kv;
            *out_end_idx = kv_idx;
            return true;
        }
    }

    /* Otherwise fuse Q_rope -> Q_had into dense F32 output (3 ops into 1!).
     * Exact in-place (mm->data == rope->src[0]->data) is 100% race-free when N == K == 128
     * because SPEC_CPL=4 (BN=128, grid.x=1) loads all 16x128 inputs into LDS before barrier(). */
    if (!mm->data) return false;
    const size_t mm_bytes = ggml_nbytes(mm);
    const bool exact_inplace_ok = (mm->data == rope->src[0]->data && n == 128 && k == 128);
    if ((!exact_inplace_ok &&
         !metaflux_ranges_disjoint(mm->data, mm_bytes, rope->src[0]->data, ggml_nbytes(rope->src[0]))) ||
        !metaflux_ranges_disjoint(mm->data, mm_bytes, mm->src[0]->data, ggml_nbytes(mm->src[0]))) {
        return false;
    }
    *out_mm = mm;
    *out_kv = NULL;
    *out_end_idx = index + 2;
    return true;
}

static bool metaflux_match_attn_had_mm(const struct ggml_cgraph * cgraph, int index,
                                       int last_exec, const mf_use_table_t * uses,
                                       struct ggml_tensor ** out_attn,
                                       const struct ggml_tensor ** out_had_mat,
                                       struct ggml_tensor ** out_mm,
                                       int * out_mm_idx) {
    if (!uses || !uses->valid || index + 1 > last_exec) return false;
    struct ggml_tensor * attn = ggml_graph_node((struct ggml_cgraph *) cgraph, index);
    if (!attn || ggml_is_empty(attn) || attn->op != GGML_OP_FLASH_ATTN_EXT || !attn->data ||
        attn->ne[0] != 128 || attn->ne[2] < 1 || attn->ne[3] < 1 || attn->ne[3] > 32 ||
        (size_t)attn->nb[0] != sizeof(float) ||
        (size_t)attn->nb[1] != 128U * sizeof(float) ||
        (size_t)attn->nb[2] != (size_t)attn->ne[1] * 128U * sizeof(float) ||
        (attn->ne[3] > 1 && (size_t)attn->nb[3] != (size_t)attn->ne[2] * (size_t)attn->nb[2])) {
        return false;
    }
    const size_t attn_bytes = ggml_nbytes(attn);
    struct ggml_tensor * chain[4];
    int chain_len = 1;
    chain[0] = attn;
    struct ggml_tensor * mm = NULL;
    int mm_idx = -1;
    const int max_pre = (index + 5 <= last_exec) ? (index + 5) : (last_exec + 1);
    for (int idx = index + 1; idx < max_pre; ++idx) {
        struct ggml_tensor * nxt = ggml_graph_node((struct ggml_cgraph *) cgraph, idx);
        if (!nxt || ggml_is_empty(nxt)) return false;
        struct ggml_tensor * cur = chain[chain_len - 1];
        if (nxt->op == GGML_OP_MUL_MAT && nxt->src[1] == cur) {
            mm = nxt;
            mm_idx = idx;
            break;
        }
        if ((nxt->op == GGML_OP_RESHAPE || nxt->op == GGML_OP_VIEW) && nxt->src[0] == cur) {
            if (chain_len >= 4 || nxt->data != cur->data || nxt->type != GGML_TYPE_F32 ||
                ggml_nbytes(nxt) != attn_bytes ||
                (size_t)nxt->nb[0] != sizeof(float) ||
                (size_t)nxt->nb[1] != (size_t)nxt->ne[0] * sizeof(float) ||
                (nxt->ne[2] > 1 && (size_t)nxt->nb[2] != (size_t)nxt->ne[1] * (size_t)nxt->nb[1]) ||
                (nxt->ne[3] > 1 && (size_t)nxt->nb[3] != (size_t)nxt->ne[2] * (size_t)nxt->nb[2])) {
                return false;
            }
            chain[chain_len++] = nxt;
            continue;
        }
        return false;
    }
    if (!mm || mm_idx < 0 || !mf_ops_small_f32_matmul_supported(mm) || !mm->src[0]->data) {
        return false;
    }
    const struct ggml_tensor * had = mm->src[0];
    if (had->ne[0] != had->ne[1] || (had->ne[0] != 64 && had->ne[0] != 128) ||
        (((uintptr_t)had->data) & 15U) != 0U) {
        return false;
    }
    if (ggml_nbytes(mm) != attn_bytes) return false;
    for (int r = 0; r < chain_len; ++r) {
        uint32_t expected = metaflux_expected_ref_uses(mm, chain[r]);
        for (int q = r + 1; q < chain_len; ++q) {
            expected += metaflux_expected_ref_uses(chain[q], chain[r]);
        }
        if (mf_use_table_count(uses, chain[r]) != expected) {
            return false;
        }
    }
    *out_attn = attn;
    *out_had_mat = had;
    *out_mm = mm;
    *out_mm_idx = mm_idx;
    return true;
}

bool metaflux_can_fuse_attn_had_f16(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                    int last_exec, const mf_use_table_t * uses, bool allow_m1,
                                    const struct ggml_tensor ** out_had_mat,
                                    struct ggml_tensor ** out_view, int * out_end_idx) {
    if (index + 2 >= last_exec) return false;
    struct ggml_tensor * attn = NULL;
    const struct ggml_tensor * had = NULL;
    struct ggml_tensor * mm = NULL;
    int mm_idx = -1;
    if (!metaflux_match_attn_had_mm(cgraph, index, last_exec, uses, &attn, &had, &mm, &mm_idx)) {
        return false;
    }
    struct ggml_tensor * final_view = NULL;
    int end_idx = -1;
    if (!metaflux_can_fuse_small_f32_matmul_f16(cgraph, mm_idx, n_nodes, last_exec, uses, allow_m1,
                                                &final_view, &end_idx)) {
        return false;
    }
    if (!final_view || final_view->ne[0] != attn->ne[0] * attn->ne[1] ||
        final_view->ne[1] != attn->ne[2] * attn->ne[3] ||
        final_view->ne[2] != 1 || final_view->ne[3] != 1) {
        return false;
    }
    *out_had_mat = had;
    *out_view = final_view;
    *out_end_idx = end_idx;
    return true;
}

bool metaflux_can_fuse_attn_had_f32(const struct ggml_cgraph * cgraph, int index, int n_nodes,
                                    int last_exec, const mf_use_table_t * uses,
                                    const struct ggml_tensor ** out_had_mat,
                                    struct ggml_tensor ** out_mm, int * out_end_idx) {
    (void)n_nodes;
    struct ggml_tensor * attn = NULL;
    const struct ggml_tensor * had = NULL;
    struct ggml_tensor * mm = NULL;
    int mm_idx = -1;
    if (!metaflux_match_attn_had_mm(cgraph, index, last_exec, uses, &attn, &had, &mm, &mm_idx)) {
        return false;
    }
    if (!mm->data || mm->type != GGML_TYPE_F32 || (((uintptr_t)mm->data) & 15U) != 0U) {
        return false;
    }
    if (attn->ne[2] > 1 && had->ne[0] != 64) {
        return false;
    }
    const size_t mm_bytes = ggml_nbytes(mm);
    if (!metaflux_ranges_disjoint(mm->data, mm_bytes, had->data, ggml_nbytes(had))) {
        return false;
    }
    for (int s = 0; s < 5; ++s) {
        const struct ggml_tensor * src = attn->src[s];
        if (!src || !src->data) continue;
        if (metaflux_ranges_disjoint(mm->data, mm_bytes, src->data, ggml_nbytes(src))) {
            continue;
        }
        /* ggml_gallocr frequently reuses Q's dead buffer (src[0]) for O_had (mm).
         * Exact element-wise aliasing (out[s,t,h] === q[s,t,h]) is 100% race-free because
         * every GQA-128 shader loads Q into registers in the prologue (or finishes Split-KV
         * before Combine) and only writes its own (s,t,h) output row in the epilogue. */
        const bool exact_q_inplace =
            (s == 0 && mm->data == src->data && mm_bytes == ggml_nbytes(src) &&
             src->type == GGML_TYPE_F32 && (size_t)src->nb[0] == sizeof(float) &&
             src->nb[1] == attn->nb[2] && src->nb[2] == attn->nb[1] &&
             (attn->ne[3] == 1 || src->nb[3] == attn->nb[3]));
        if (!exact_q_inplace) {
            return false;
        }
    }
    *out_had_mat = had;
    *out_mm = mm;
    *out_end_idx = mm_idx;
    return true;
}

struct ggml_tensor * metaflux_find_sole_prefill_attn_for_q(
    const struct ggml_cgraph * cgraph, int rg_end_idx, int n_nodes, int last_exec,
    const mf_use_table_t * uses, bool allow_m1, struct ggml_tensor * rg_mm) {
    if (!uses || !uses->valid || !rg_mm || !rg_mm->data || rg_mm->type != GGML_TYPE_F32 ||
        rg_mm->ne[0] != 128 || rg_mm->ne[1] < 128 || rg_mm->ne[2] != 1 || rg_mm->ne[3] != 1) {
        return NULL;
    }
    struct ggml_tensor * chain[6];
    int chain_len = 1;
    chain[0] = rg_mm;
    const int max_scan = (rg_end_idx + 32 < last_exec) ? (rg_end_idx + 32) : last_exec;
    for (int idx = rg_end_idx + 1; idx < max_scan; ++idx) {
        struct ggml_tensor * nxt = ggml_graph_node((struct ggml_cgraph *) cgraph, idx);
        if (!nxt || ggml_is_empty(nxt)) continue;
        struct ggml_tensor * cur = chain[chain_len - 1];
        if ((nxt->op == GGML_OP_RESHAPE || nxt->op == GGML_OP_VIEW || nxt->op == GGML_OP_PERMUTE) &&
            nxt->src[0] == cur && nxt->data == cur->data && nxt->type == GGML_TYPE_F32) {
            if (chain_len >= 6) return NULL;
            chain[chain_len++] = nxt;
            continue;
        }
        if (nxt->op == GGML_OP_FLASH_ATTN_EXT && nxt->src[0] == cur) {
            if (nxt->ne[0] != 128 || nxt->ne[2] < 65 || nxt->ne[3] != 1) return NULL;
            if (cur->ne[0] != 128 || cur->ne[1] != nxt->ne[2] || cur->ne[2] != nxt->ne[1] ||
                cur->ne[3] != 1 || (size_t)cur->nb[0] != sizeof(float) ||
                (size_t)cur->nb[2] != 128U * sizeof(float) ||
                (size_t)cur->nb[1] != (size_t)nxt->ne[1] * 128U * sizeof(float) ||
                rg_mm->ne[1] != nxt->ne[1] * nxt->ne[2]) {
                return NULL;
            }
            for (int r = 0; r < chain_len; ++r) {
                uint32_t expected = metaflux_expected_ref_uses(nxt, chain[r]);
                for (int q = r + 1; q < chain_len; ++q) {
                    expected += metaflux_expected_ref_uses(chain[q], chain[r]);
                }
                if (mf_use_table_count(uses, chain[r]) != expected) {
                    return NULL;
                }
            }
            const struct ggml_tensor * dummy_had = NULL;
            struct ggml_tensor * dummy_view = NULL;
            int dummy_end = -1;
            if (!metaflux_can_fuse_attn_had_f16(cgraph, idx, n_nodes, last_exec, uses, allow_m1,
                                                &dummy_had, &dummy_view, &dummy_end) &&
                !metaflux_can_fuse_attn_f16(cgraph, idx, n_nodes, last_exec, uses, allow_m1,
                                            &dummy_view)) {
                return NULL;
            }
            return nxt;
        }
    }
    return NULL;
}

struct ggml_tensor * metaflux_find_sole_prefill_q_rope_for_qkv(
    const struct ggml_cgraph * cgraph, int q_end_idx, const struct ggml_tensor * q_dst,
    int n_nodes, int last_exec, const mf_use_table_t * uses, bool allow_m1) {
    if (!uses || !uses->valid || !q_dst || !q_dst->data || q_end_idx + 2 >= last_exec) {
        return NULL;
    }
    struct ggml_tensor * qr = ggml_graph_node((struct ggml_cgraph *) cgraph, q_end_idx + 1);
    struct ggml_tensor * qrope = ggml_graph_node((struct ggml_cgraph *) cgraph, q_end_idx + 2);
    struct ggml_tensor * q_mm = NULL;
    struct ggml_tensor * q_kv = NULL;
    int q_end = -1;
    if (!qr || !qrope || ggml_is_empty(qr) || ggml_is_empty(qrope) ||
        (qr->op != GGML_OP_RESHAPE && qr->op != GGML_OP_VIEW) ||
        qr->src[0] != q_dst || qr->data != q_dst->data ||
        ggml_nbytes(qr) != ggml_nbytes(q_dst) ||
        qrope->op != GGML_OP_ROPE || qrope->src[0] != qr ||
        qrope->ne[0] != 128 || qrope->ne[1] * qrope->ne[2] < 256 ||
        mf_use_table_count(uses, q_dst) != metaflux_expected_ref_uses(qr, q_dst) ||
        mf_use_table_count(uses, qr) != metaflux_expected_ref_uses(qrope, qr)) {
        return NULL;
    }
    if (!metaflux_can_fuse_rope_small_f32_matmul(cgraph, q_end_idx + 2, n_nodes, last_exec,
                                                 uses, &q_mm, &q_kv, &q_end) ||
        q_kv != NULL || q_mm == NULL) {
        return NULL;
    }
    if (metaflux_find_sole_prefill_attn_for_q(cgraph, q_end, n_nodes, last_exec, uses,
                                              allow_m1, q_mm) == NULL) {
        return NULL;
    }
    return qrope;
}

struct ggml_tensor * metaflux_find_sole_prefill_v_mm_for_qkv(
    const struct ggml_cgraph * cgraph, int v_end_idx, const struct ggml_tensor * v_dst,
    int n_nodes, int last_exec, const mf_use_table_t * uses) {
    if (!uses || !uses->valid || !v_dst || !v_dst->data || v_end_idx + 2 >= last_exec) {
        return NULL;
    }
    const struct ggml_tensor * chain[4];
    int chain_len = 1;
    chain[0] = v_dst;
    const size_t v_bytes = ggml_nbytes(v_dst);
    const int max_scan = (v_end_idx + 5 < last_exec) ? (v_end_idx + 5) : last_exec;
    for (int idx = v_end_idx + 1; idx < max_scan; ++idx) {
        struct ggml_tensor * nxt = ggml_graph_node((struct ggml_cgraph *) cgraph, idx);
        if (!nxt || ggml_is_empty(nxt)) continue;
        const struct ggml_tensor * cur = chain[chain_len - 1];
        if ((nxt->op == GGML_OP_RESHAPE || nxt->op == GGML_OP_VIEW) &&
            nxt->src[0] == cur && nxt->data == cur->data && ggml_nbytes(nxt) == v_bytes) {
            if (chain_len >= 4) return NULL;
            chain[chain_len++] = nxt;
            continue;
        }
        if (nxt->op == GGML_OP_MUL_MAT && nxt->src[1] == cur) {
            if (!mf_ops_small_f32_matmul_supported(nxt) || !nxt->src[0]) return NULL;
            const int64_t k = nxt->src[0]->ne[0];
            const int64_t n = nxt->src[0]->ne[1];
            const int64_t m = nxt->src[1]->ne[1];
            if (!((k == 64 && n == 64) || (k == 128 && n == 128)) || m < 256) {
                return NULL;
            }
            for (int r = 0; r < chain_len; ++r) {
                uint32_t expected = metaflux_expected_ref_uses(nxt, chain[r]);
                for (int q = r + 1; q < chain_len; ++q) {
                    expected += metaflux_expected_ref_uses(chain[q], chain[r]);
                }
                if (mf_use_table_count(uses, chain[r]) != expected) {
                    return NULL;
                }
            }
            struct ggml_tensor * tmp_kv = NULL;
            int tmp_idx = -1;
            bool tmp_imm = false;
            if (!metaflux_can_fuse_small_f32_matmul_kv(cgraph, idx, n_nodes, last_exec, uses,
                                                       &tmp_kv, &tmp_idx, &tmp_imm)) {
                return NULL;
            }
            return nxt;
        }
        return NULL;
    }
    return NULL;
}
