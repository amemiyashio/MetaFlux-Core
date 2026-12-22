#include "metaflux_compute.h"
#include "metaflux_quant.h"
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
 * cosine and sine table on the GPU in the GPU-compute profile. The retained
 * legacy profile uses its original host table for baseline comparisons.
 */

#include "metaflux_ops.h"

#include "metaflux_tensor.h"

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
static long g_attn_audit_budget = -2;

static bool mf_attn_audit_requested(void) {
    if (g_attn_audit_budget == -2) {
        const char *value = getenv("MF_ATTN_AUDIT");
        g_attn_audit_budget = value ? atol(value) : 0;
    }
    return g_attn_audit_budget > 0;
}

static float mf_op_param_f32(const struct ggml_tensor * node, int index) {
    float value = 0.0f;
    memcpy(&value, &node->op_params[index], sizeof(value));
    return value;
}

/* ------------------------------------------------------------- rotation */

static float mf_yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return (float) n_dims * logf((float) n_ctx_orig / (n_rot * 6.28318530717958647692f)) /
           (2.0f * logf(base));
}

static bool mf_rope_shape(const struct ggml_tensor * node, uint32_t * rows, uint32_t * n_head,
                          uint32_t * n_dims, uint32_t * n_tokens, float * freq_base, float * freq_scale,
                          float * attn_factor, float * ext_factor, float * corr_low, float * corr_high) {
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
    const float fb = mf_op_param_f32(node, 5);
    const float fs = mf_op_param_f32(node, 6);
    const float ef = mf_op_param_f32(node, 7);
    float af = mf_op_param_f32(node, 8);
    float cl = 0.0f;
    float ch = 0.0f;
    if (ef != 0.0f) {
#ifndef METAFLUX_GGML_BACKEND_VULKAN
        return false;
#else
        const int32_t n_ctx_orig = node->op_params[4];
        const float beta_fast = mf_op_param_f32(node, 9);
        const float beta_slow = mf_op_param_f32(node, 10);
        if (n_ctx_orig <= 0 || fb <= 1.0f || fs <= 0.0f || beta_fast <= 0.0f || beta_slow <= 0.0f) {
            return false;
        }
        const float start = floorf(mf_yarn_corr_dim(n_dims_param, n_ctx_orig, beta_fast, fb));
        const float end = ceilf(mf_yarn_corr_dim(n_dims_param, n_ctx_orig, beta_slow, fb));
        cl = (start > 0.0f) ? start : 0.0f;
        ch = (end < (float) (n_dims_param - 1)) ? end : (float) (n_dims_param - 1);
        af *= 1.0f + 0.1f * logf(1.0f / fs);
#endif
    }
    *rows = (uint32_t) (x->ne[1] * x->ne[2]);
    *n_head = (uint32_t) x->ne[1];
    *n_dims = (uint32_t) n_dims_param;
    *n_tokens = (uint32_t) x->ne[2];
    *freq_base = fb;
    *freq_scale = fs;
    *attn_factor = af;
    if (ext_factor) *ext_factor = ef;
    if (corr_low) *corr_low = cl;
    if (corr_high) *corr_high = ch;
    return true;
}

/* The table the reference's own rotation uses: theta starts at the position and is
 * multiplied by freq_base^(-2/n_dims) after every pair. */
static bool mf_rope_dispatch(struct ggml_tensor * node, uint64_t version) {
    uint32_t rows = 0, n_head = 0, n_dims = 0, n_tokens = 0;
    float freq_base = 0.0f, freq_scale = 0.0f, attn_factor = 0.0f;
    float ext_factor = 0.0f, corr_low = 0.0f, corr_high = 0.0f;
    if (!mf_rope_shape(node, &rows, &n_head, &n_dims, &n_tokens, &freq_base, &freq_scale,
                       &attn_factor, &ext_factor, &corr_low, &corr_high)) {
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
    mf_compute_rope_request request={0};
    request.rows=rows; request.n_head=n_head; request.head_dim=(uint32_t)node->ne[0];
    request.n_dims=n_dims; request.n_tokens=n_tokens;
    request.positions=(const int32_t *)node->src[1]->data;
    request.freq_base=freq_base; request.freq_scale=freq_scale; request.attn_factor=attn_factor;
    if (mf_gpu_compute_enabled() && !mf_tensor_address(node->src[1],&request.positions_va)) return false;
    if (!mf_tensor_address(node,&request.dst) || !mf_tensor_address(x,&request.src)) return false;
    if (ext_factor != 0.0f) {
        mf_compute_rope_yarn_request yreq = {0};
        yreq.base = request;
        yreq.input_version = version;
        yreq.ext_factor = ext_factor;
        yreq.corr_low = corr_low;
        yreq.corr_high = corr_high;
        return mf_adapter_compute(MF_COMPUTE_ROPE, &yreq, sizeof(yreq), NULL, 0);
    }
    if (version) {
        const mf_compute_versioned_rope prepared={request,version};
        return mf_adapter_compute(MF_COMPUTE_ROPE,&prepared,sizeof(prepared),NULL,0);
    }
    return mf_adapter_compute(MF_COMPUTE_ROPE,&request,sizeof(request),NULL,0);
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
    mf_compute_binary_request request={0};
    request.n=elements;
    if (!mf_tensor_address(node,&request.c) || !mf_tensor_address(node->src[0],&request.a) ||
        !mf_tensor_address(node->src[1],&request.b)) return false;
    return mf_adapter_compute(MF_COMPUTE_GLU,&request,sizeof(request),NULL,0);
}

bool mf_ops_dispatch_glu_f16(struct ggml_tensor * node, uint64_t dst_f16_va) {
    uint32_t elements = 0;
    if (!dst_f16_va || !mf_glu_shape(node, &elements) || elements == 0 || !mf_glu_ranges_ok(node)) {
        return false;
    }
    mf_compute_glu_f16_request request = {0};
    request.binary.n = elements;
    request.c_f16 = dst_f16_va;
    if (!mf_tensor_address(node, &request.binary.c) ||
        !mf_tensor_address(node->src[0], &request.binary.a) ||
        !mf_tensor_address(node->src[1], &request.binary.b)) {
        return false;
    }
    return mf_adapter_compute(MF_COMPUTE_GLU, &request, sizeof(request), NULL, 0);
}

/* -------------------------------------------------------------- attention */

static size_t mf_kv_type_row_bytes(enum ggml_type t, int64_t dk) {
    const size_t n_blk = (size_t) (dk / 32);
    if (t == GGML_TYPE_Q8_0) return n_blk * 34U;
    if (t == GGML_TYPE_Q4_0) return n_blk * 18U;
    return (size_t) dk * 2U;
}

static inline bool mf_attn_mask_is_disjoint_batch_at(const struct ggml_tensor * mask,
                                                     size_t stream_byte_off,
                                                     uint32_t n_q, uint32_t n_kv) {
    if (mask == NULL || mask->data == NULL || n_q == 0U || n_q > 64U || n_kv == 0U) {
        return false;
    }
    const uint8_t * base = (const uint8_t *) mask->data + stream_byte_off;
    const size_t nb1 = mask->nb[1];
    for (uint32_t r = 0U; r < n_q; ++r) {
        const uint16_t m0 = ((const uint16_t *) (base + (size_t) r * nb1))[0];
        if ((m0 & 0x7FFFU) >= 0x7C00U) {
            return true; /* row r does not attend to token 0 (multi-slot -np >= 2 unified KV) */
        }
    }
    if (n_kv >= 2048U) {
        /* Detect Slot 0 running alone under --kv-unified with an interior -inf hole
         * between its prefix and its tail tokens at the end of the unified KV buffer. */
        const uint16_t * row_last = (const uint16_t *) (base + (size_t) (n_q - 1U) * nb1);
        uint32_t last_k = 0U;
        bool found = false;
        uint32_t c = n_kv;
        while (c > 0U && (c & 3U) != 0U) {
            --c;
            if ((row_last[c] & 0x7FFFU) < 0x7C00U) {
                last_k = c;
                found = true;
                break;
            }
        }
        if (!found && (((uintptr_t) row_last) & 7U) == 0U) {
            const uint64_t * r64 = (const uint64_t *) row_last;
            for (uint32_t i = c >> 2U; i > 0U; --i) {
                if (r64[i - 1U] != UINT64_C(0xFC00FC00FC00FC00)) {
                    const uint32_t b = (i - 1U) << 2U;
                    for (uint32_t k = 4U; k > 0U; --k) {
                        if ((row_last[b + k - 1U] & 0x7FFFU) < 0x7C00U) {
                            last_k = b + k - 1U;
                            found = true;
                            break;
                        }
                    }
                    if (found) break;
                }
            }
        } else if (!found) {
            while (c > 0U) {
                --c;
                if ((row_last[c] & 0x7FFFU) < 0x7C00U) {
                    last_k = c;
                    found = true;
                    break;
                }
            }
        }
        if (found && last_k >= 1024U) {
            for (uint32_t p = 1U; p <= 7U; ++p) {
                const uint32_t probe = (uint32_t) (((uint64_t) last_k * p) >> 3U);
                if ((row_last[probe] & 0x7FFFU) >= 0x7C00U) {
                    return true;
                }
            }
        }
    }
    return false;
}

static bool mf_kv_tensor_valid(const struct ggml_tensor * t) {
    if (t->type == GGML_TYPE_F16) return (size_t) t->nb[0] == sizeof(uint16_t);
    if (t->type == GGML_TYPE_Q8_0) return (size_t) t->nb[0] == 34U;
    if (t->type == GGML_TYPE_Q4_0) return (size_t) t->nb[0] == 18U;
    return false;
}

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
    const struct ggml_tensor * sinks = node->src[4];
    if (q == NULL || k == NULL || v == NULL) {
        return false;
    }
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    if (sinks != NULL) {
        if (sinks->type != GGML_TYPE_F32 || (size_t) sinks->nb[0] != sizeof(float) ||
            sinks->ne[0] != q->ne[2] || sinks->ne[1] != 1 || sinks->ne[2] != 1 || sinks->ne[3] != 1) {
            return false;
        }
    }
#else
    if (sinks != NULL) {
        return false;
    }
#endif
    const bool kv_same = (k->type == v->type);
    const bool kv_f16 = (k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16);
    const bool kv_quant = (k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16);
    if (node->type != GGML_TYPE_F32 || q->type != GGML_TYPE_F32 ||
        !mf_kv_tensor_valid(k) || !mf_kv_tensor_valid(v)) {
        return false;
    }
    if ((size_t) q->nb[0] != sizeof(float) || (size_t) node->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t dk = q->ne[0];
    if (dk <= 0 || (dk % 8) != 0 || k->ne[0] != dk || v->ne[0] != dk || node->ne[0] != dk) {
        return false;
    }
    if (kv_same) {
        if (kv_quant && (k->nb[1] != v->nb[1] || k->nb[2] != v->nb[2])) {
            return false;
        }
    } else {
#ifdef METAFLUX_GGML_BACKEND_VULKAN
        if (dk != 128 && dk != 64) return false;
#else
        if (dk != 128) return false;
#endif
        const size_t k_rb = mf_kv_type_row_bytes(k->type, dk);
        const size_t v_rb = mf_kv_type_row_bytes(v->type, dk);
        if ((k->nb[1] % k_rb) != 0 || (k->nb[2] % k_rb) != 0 ||
            (v->nb[1] % v_rb) != 0 || (v->nb[2] % v_rb) != 0 ||
            (k->nb[1] / k_rb) != (v->nb[1] / v_rb) ||
            (k->nb[2] / k_rb) != (v->nb[2] / v_rb)) {
            return false;
        }
    }
    const int64_t n_streams = q->ne[3];
    if (n_streams < 1 || k->ne[3] != n_streams || v->ne[3] != n_streams || node->ne[3] != n_streams) {
        return false;
    }
    if (q->ne[1] != node->ne[2] || q->ne[2] != node->ne[1] || k->ne[1] != v->ne[1] ||
        k->ne[2] != v->ne[2]) {
        return false;
    }
    if (q->ne[2] < 1 || k->ne[1] < 1 || k->ne[2] < 1 || (q->ne[2] % k->ne[2]) != 0) {
        return false;
    }
    const bool gqa128_streaming = (dk == 128) && ((q->ne[2] / k->ne[2]) >= 2) &&
        ((q->nb[1] % 16) == 0) && ((q->nb[2] % 16) == 0) &&
        ((node->nb[1] % 16) == 0) && ((node->nb[2] % 16) == 0) &&
        (kv_f16 ? (((k->nb[1] % 16) == 0) && ((k->nb[2] % 16) == 0))
                : (((k->nb[1] % 2) == 0) && ((k->nb[2] % 2) == 0) &&
                   ((v->nb[1] % 2) == 0) && ((v->nb[2] % 2) == 0)));
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    const bool gqa64_streaming = (dk == 64) &&
        ((q->nb[1] % 8) == 0) && ((q->nb[2] % 8) == 0) &&
        ((node->nb[1] % 8) == 0) && ((node->nb[2] % 8) == 0) &&
        (kv_f16 ? (((k->nb[1] % 16) == 0) && ((k->nb[2] % 16) == 0))
                : (((k->nb[1] % 2) == 0) && ((k->nb[2] % 2) == 0) &&
                   ((v->nb[1] % 2) == 0) && ((v->nb[2] % 2) == 0)));
    if (kv_quant && !gqa128_streaming && !gqa64_streaming) {
        return false;
    }
#else
    if (kv_quant && !gqa128_streaming) {
        return false;
    }
#endif
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    /* ggml_flash_attn_generic is streaming online-softmax with no n_kv ceiling (dv <= 256). */
    if (!gqa128_streaming && dk > 256) {
        return false;
    }
#else
    if (!gqa128_streaming && k->ne[1] > (int64_t) MF_ATTN_MAX_KV) {
        return false;
    }
#endif
    /* No attention sink, no bias and no softcap, and f32 score precision. */
    if (mf_op_param_f32(node, 1) != 0.0f || mf_op_param_f32(node, 2) != 0.0f || node->op_params[3] != 10) {
        return false;
    }
    if (mask != NULL) {
        if (mask->type != GGML_TYPE_F16 || (size_t) mask->nb[0] != sizeof(uint16_t) ||
            mask->ne[0] < k->ne[1] || mask->ne[1] < q->ne[1] ||
            mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != n_streams)) {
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

/* Prevent Linux AMDGPU 10s CS lockup_timeout during long quantized KV prefill
 * by splitting command submissions asynchronously (zero CPU wait / zero GPU drain!)
 * so every GPU CS stays well under ~1.0s even at 64K+ context. */
static void mf_maybe_flush_heavy_quant_prefill(uint32_t n_q, uint32_t n_kv, bool kv_quant) {
    const uint64_t work = (uint64_t) n_q * (uint64_t) n_kv;
    if (n_q > 1U && kv_quant && work >= 4000000ULL) {
        static uint32_t heavy_cnt = 0U;
        const uint32_t mask = (work >= 64000000ULL) ? 3U : 7U;
        if ((++heavy_cnt & mask) == 0U) {
            mf_queue_submit_async();
        }
    }
}

static bool mf_attn_dispatch(struct ggml_tensor * node) {
    uint32_t d = 0, n_kv = 0, n_head = 0, n_head_kv = 0, n_q = 0, mask_pass = 0;
    float scale = 0.0f;
    if (!mf_attn_shape(node, &d, &n_kv, &n_head, &n_head_kv, &n_q, &mask_pass, &scale)) {
        return false;
    }
    if (node->src[0]->data == NULL || node->src[1]->data == NULL || node->src[2]->data == NULL ||
        node->data == NULL || (node->src[3] != NULL && node->src[3]->data == NULL) ||
        (node->src[4] != NULL && node->src[4]->data == NULL)) {
        return false;
    }
    const struct ggml_tensor * q = node->src[0];
    const struct ggml_tensor * k = node->src[1];
    const struct ggml_tensor * v = node->src[2];
    const struct ggml_tensor * mask = node->src[3];
    const struct ggml_tensor * sinks = node->src[4];
    uint64_t out_va = 0, q_va = 0, k_va = 0, v_va = 0, mask_va = 0, sinks_va = 0;
    /* Cache one mapping per backing buffer; temporary unlocks of overlapping
     * tensor views can invalidate another operator's still-live device address. */
    if (!mf_tensor_address(node, &out_va) || !mf_tensor_address(q, &q_va) ||
        !mf_tensor_address(k, &k_va) || !mf_tensor_address(v, &v_va) ||
        (mask != NULL && !mf_tensor_address(mask, &mask_va)) ||
        (sinks != NULL && !mf_tensor_address(sinks, &sinks_va))) {
        return false;
    }
    mf_compute_attention_sinks_request sargs;
    memset(&sargs, 0, sizeof(sargs));
    mf_compute_attention_request * args = &sargs.base;
    args->out = out_va;
    args->q = q_va;
    args->k = k_va;
    args->v = v_va;
    args->mask = mask_va;
    args->dv = d;
    args->n_kv = n_kv;
    args->n_head = n_head;
    args->n_head_kv = n_head_kv;
    args->n_q = n_q;
    args->scale = scale;
    const bool k_q8_0 = (k->type == GGML_TYPE_Q8_0);
    const bool k_q4_0 = (k->type == GGML_TYPE_Q4_0);
    const bool v_q8_0 = (v->type == GGML_TYPE_Q8_0);
    const bool v_q4_0 = (v->type == GGML_TYPE_Q4_0);
    const bool split_kv = (k->type != v->type);
    const bool kv_quant = k_q8_0 || k_q4_0 || v_q8_0 || v_q4_0;
    args->q_st_t = (uint32_t) (q->nb[1] / sizeof(float));
    args->q_st_h = (uint32_t) (q->nb[2] / sizeof(float));
    if (split_kv) {
        const size_t k_rb = mf_kv_type_row_bytes(k->type, d);
        args->kv_st_k = (uint32_t) (k->nb[1] / k_rb);
        args->kv_st_g = (uint32_t) (k->nb[2] / k_rb);
    } else {
        args->kv_st_k = kv_quant ? (uint32_t) k->nb[1] : (uint32_t) (k->nb[1] / sizeof(uint16_t));
        args->kv_st_g = kv_quant ? (uint32_t) k->nb[2] : (uint32_t) (k->nb[2] / sizeof(uint16_t));
    }
    args->mask_st_t = (mask != NULL) ? (uint32_t) (mask->nb[1] / sizeof(uint16_t)) : 0U;
    args->out_st_h = (uint32_t) (node->nb[1] / sizeof(float));
    args->out_st_t = (uint32_t) (node->nb[2] / sizeof(float));
    const uint32_t base_mask_pass = mask_pass | (k_q8_0 ? 4U : 0U) | (k_q4_0 ? 8U : 0U) |
                                    (sinks_va != 0ULL ? 32U : 0U) |
                                    (split_kv ? (512U | (v_q8_0 ? 128U : 0U) | (v_q4_0 ? 256U : 0U)) : 0U);
    sargs.sinks = sinks_va;
    const int64_t n_streams = q->ne[3];
    /* Diagnostic scans touch the entire strided KV span on the host. Keep them
     * out of normal GPU execution, including after an audit budget is spent. */
    const bool audit = (n_streams == 1) && mf_attn_audit_requested() && !kv_quant && sinks == NULL;
    if (audit) {
        g_attn_hash_k_before = mf_hash_bytes(k->data, ggml_nbytes(k));
        g_attn_hash_v_before = mf_hash_bytes(v->data, ggml_nbytes(v));
        g_attn_hash_q_before = mf_hash_bytes(q->data, ggml_nbytes(q));
    }
    bool launched = true;
    if (n_streams > 1 && n_streams <= 32) {
        mf_compute_attention_batch_request breq;
        memset(&breq, 0, sizeof(breq));
        breq.base = *args;
        breq.base.mask_pass = base_mask_pass;
        breq.sinks = sinks_va;
        breq.out_stride_s = (uint64_t) node->nb[3];
        breq.q_stride_s = (uint64_t) q->nb[3];
        breq.k_stride_s = (uint64_t) k->nb[3];
        breq.v_stride_s = (uint64_t) v->nb[3];
        breq.mask_stride_s = (mask != NULL && mask->ne[3] == n_streams) ? (uint64_t) mask->nb[3] : 0ULL;
        breq.n_streams = (uint32_t) n_streams;
        uint32_t disj_bits = 0U;
        for (int64_t st = 0; st < n_streams; ++st) {
            const size_t mask_s_off = (size_t) st * (size_t) breq.mask_stride_s;
            if (mf_attn_mask_is_disjoint_batch_at(mask, mask_s_off, n_q, n_kv)) {
                disj_bits |= (1U << (uint32_t) st);
            }
        }
        breq.disjoint_mask_bits = disj_bits;
        launched = mf_adapter_compute(MF_COMPUTE_ATTENTION, &breq, sizeof(breq), NULL, 0);
    } else {
        for (int64_t st = 0; st < n_streams; ++st) {
            const size_t mask_s_off =
                (mask != NULL && mask->ne[3] == n_streams) ? (size_t) st * mask->nb[3] : 0U;
            const bool disjoint_batch = mf_attn_mask_is_disjoint_batch_at(mask, mask_s_off, n_q, n_kv);
            args->out = out_va + (uint64_t) st * (uint64_t) node->nb[3];
            args->q = q_va + (uint64_t) st * (uint64_t) q->nb[3];
            args->k = k_va + (uint64_t) st * (uint64_t) k->nb[3];
            args->v = v_va + (uint64_t) st * (uint64_t) v->nb[3];
            args->mask = (mask != NULL) ? (mask_va + (uint64_t) mask_s_off) : 0ULL;
            args->mask_pass = base_mask_pass | (disjoint_batch ? 2048U : 0U);
            const bool ok_st = (sinks_va != 0ULL)
                ? mf_adapter_compute(MF_COMPUTE_ATTENTION, &sargs, sizeof(sargs), NULL, 0)
                : mf_adapter_compute(MF_COMPUTE_ATTENTION, args, sizeof(*args), NULL, 0);
            if (!ok_st) {
                launched = false;
                break;
            }
        }
    }
    if (launched && audit) {
        mf_attn_audit(node, d, n_kv, n_head, n_head_kv, n_q, scale);
    }
    if (launched) {
        mf_maybe_flush_heavy_quant_prefill(n_q, n_kv, kv_quant);
    }
    return launched;
}

static bool mf_ops_dispatch_attn_ex(struct ggml_tensor * node, uint64_t dst_va,
                                    bool dst_is_f16, uint64_t had_va, uint32_t had_dim,
                                    uint64_t q_f16_override_va) {
    uint32_t d = 0, n_kv = 0, n_head = 0, n_head_kv = 0, n_q = 0, mask_pass = 0;
    float scale = 0.0f;
    if (!dst_va || mf_attn_audit_requested() ||
        !mf_attn_shape(node, &d, &n_kv, &n_head, &n_head_kv, &n_q, &mask_pass, &scale) ||
#ifdef METAFLUX_GGML_BACKEND_VULKAN
        (d != 128U && !(d == 64U && had_va == 0ULL && q_f16_override_va == 0ULL)) ||
#else
        d != 128U ||
#endif
        node->ne[3] < 1 || node->ne[3] > 32) {
        return false;
    }
    if (had_va != 0ULL &&
        (n_q == 0U || (had_dim != 64U && had_dim != 128U) || (n_q > 1U && had_dim != 64U) ||
         (had_va & 15ULL) != 0ULL)) {
        return false;
    }
    const int64_t n_streams = node->ne[3];
    if (n_streams > 1 && (size_t) node->nb[3] != (size_t) node->ne[2] * (size_t) node->nb[2]) {
        return false;
    }
    if (node->src[0]->data == NULL || node->src[1]->data == NULL || node->src[2]->data == NULL ||
        node->data == NULL || (node->src[3] != NULL && node->src[3]->data == NULL) ||
        (node->src[4] != NULL && node->src[4]->data == NULL)) {
        return false;
    }
    const struct ggml_tensor * q = node->src[0];
    const struct ggml_tensor * k = node->src[1];
    const struct ggml_tensor * v = node->src[2];
    const struct ggml_tensor * mask = node->src[3];
    const struct ggml_tensor * sinks = node->src[4];
    uint64_t q_va = 0, k_va = 0, v_va = 0, mask_va = 0, sinks_va = 0;
    if (!mf_tensor_address(q, &q_va) || !mf_tensor_address(k, &k_va) ||
        !mf_tensor_address(v, &v_va) || (mask != NULL && !mf_tensor_address(mask, &mask_va)) ||
        (sinks != NULL && !mf_tensor_address(sinks, &sinks_va))) {
        return false;
    }
    mf_compute_attention_sinks_request sargs;
    memset(&sargs, 0, sizeof(sargs));
    mf_compute_attention_request * args = &sargs.base;
    args->out = dst_va;
    args->q = (q_f16_override_va != 0ULL) ? q_f16_override_va : q_va;
    args->k = k_va;
    args->v = v_va;
    args->mask = mask_va;
    args->dv = d;
    args->n_kv = n_kv;
    args->n_head = n_head;
    args->n_head_kv = n_head_kv;
    args->n_q = n_q;
    args->scale = scale;
    const bool k_q8_0 = (k->type == GGML_TYPE_Q8_0);
    const bool k_q4_0 = (k->type == GGML_TYPE_Q4_0);
    const bool v_q8_0 = (v->type == GGML_TYPE_Q8_0);
    const bool v_q4_0 = (v->type == GGML_TYPE_Q4_0);
    const bool split_kv = (k->type != v->type);
    const bool kv_quant = k_q8_0 || k_q4_0 || v_q8_0 || v_q4_0;
    args->q_st_t = (uint32_t) (q->nb[1] / sizeof(float));
    args->q_st_h = (uint32_t) (q->nb[2] / sizeof(float));
    if (split_kv) {
        const size_t k_rb = mf_kv_type_row_bytes(k->type, d);
        args->kv_st_k = (uint32_t) (k->nb[1] / k_rb);
        args->kv_st_g = (uint32_t) (k->nb[2] / k_rb);
    } else {
        args->kv_st_k = kv_quant ? (uint32_t) k->nb[1] : (uint32_t) (k->nb[1] / sizeof(uint16_t));
        args->kv_st_g = kv_quant ? (uint32_t) k->nb[2] : (uint32_t) (k->nb[2] / sizeof(uint16_t));
    }
    args->mask_st_t = (mask != NULL) ? (uint32_t) (mask->nb[1] / sizeof(uint16_t)) : 0U;
    args->out_st_h = (uint32_t) (node->nb[1] / sizeof(float));
    args->out_st_t = (uint32_t) (node->nb[2] / sizeof(float));
    const uint32_t base_mask_pass = mask_pass | (dst_is_f16 ? 2U : 0U) | (k_q8_0 ? 4U : 0U) | (k_q4_0 ? 8U : 0U) |
                                    (sinks_va != 0ULL ? 32U : 0U) |
                                    (q_f16_override_va != 0ULL ? 32768U : 0U) |
                                    (split_kv ? (512U | (v_q8_0 ? 128U : 0U) | (v_q4_0 ? 256U : 0U)) : 0U);
    const uint64_t out_elem_bytes = dst_is_f16 ? sizeof(uint16_t) : sizeof(float);
    bool launched = false;
    if (had_va != 0ULL) {
        mf_compute_attention_hadamard_request hreq;
        memset(&hreq, 0, sizeof(hreq));
        hreq.batch.base = *args;
        hreq.batch.base.mask_pass = base_mask_pass;
        hreq.batch.sinks = sinks_va;
        hreq.batch.out_stride_s = (uint64_t) n_q * (uint64_t) n_head * 128ULL * out_elem_bytes;
        hreq.batch.q_stride_s = (uint64_t) q->nb[3];
        hreq.batch.k_stride_s = (uint64_t) k->nb[3];
        hreq.batch.v_stride_s = (uint64_t) v->nb[3];
        hreq.batch.mask_stride_s = (mask != NULL && mask->ne[3] == n_streams) ? (uint64_t) mask->nb[3] : 0ULL;
        hreq.batch.n_streams = (uint32_t) n_streams;
        if (n_streams > 1) {
            uint32_t disj_bits = 0U;
            for (int64_t st = 0; st < n_streams; ++st) {
                const size_t mask_s_off = (size_t) st * (size_t) hreq.batch.mask_stride_s;
                if (mf_attn_mask_is_disjoint_batch_at(mask, mask_s_off, n_q, n_kv)) {
                    disj_bits |= (1U << (uint32_t) st);
                }
            }
            hreq.batch.disjoint_mask_bits = disj_bits;
        } else if (mf_attn_mask_is_disjoint_batch_at(mask, 0U, n_q, n_kv)) {
            hreq.batch.base.mask_pass |= 2048U;
        }
        hreq.had_addr = had_va;
        hreq.had_dim = had_dim;
        launched = mf_adapter_compute(MF_COMPUTE_ATTENTION, &hreq, sizeof(hreq), NULL, 0);
    } else if (n_streams > 1) {
        mf_compute_attention_batch_request breq;
        memset(&breq, 0, sizeof(breq));
        breq.base = *args;
        breq.base.mask_pass = base_mask_pass;
        breq.sinks = sinks_va;
        breq.out_stride_s = (uint64_t) n_q * (uint64_t) n_head * 128ULL * out_elem_bytes;
        breq.q_stride_s = (uint64_t) q->nb[3];
        breq.k_stride_s = (uint64_t) k->nb[3];
        breq.v_stride_s = (uint64_t) v->nb[3];
        breq.mask_stride_s = (mask != NULL && mask->ne[3] == n_streams) ? (uint64_t) mask->nb[3] : 0ULL;
        breq.n_streams = (uint32_t) n_streams;
        uint32_t disj_bits = 0U;
        for (int64_t st = 0; st < n_streams; ++st) {
            const size_t mask_s_off = (size_t) st * (size_t) breq.mask_stride_s;
            if (mf_attn_mask_is_disjoint_batch_at(mask, mask_s_off, n_q, n_kv)) {
                disj_bits |= (1U << (uint32_t) st);
            }
        }
        breq.disjoint_mask_bits = disj_bits;
        launched = mf_adapter_compute(MF_COMPUTE_ATTENTION, &breq, sizeof(breq), NULL, 0);
    } else {
        const bool disjoint_batch = mf_attn_mask_is_disjoint_batch_at(mask, 0U, n_q, n_kv);
        args->mask_pass = base_mask_pass | (disjoint_batch ? 2048U : 0U);
        sargs.sinks = sinks_va;
        launched = (sinks_va != 0ULL)
            ? mf_adapter_compute(MF_COMPUTE_ATTENTION, &sargs, sizeof(sargs), NULL, 0)
            : mf_adapter_compute(MF_COMPUTE_ATTENTION, args, sizeof(*args), NULL, 0);
    }
    if (launched) {
        mf_maybe_flush_heavy_quant_prefill(n_q, n_kv, kv_quant);
    }
    return launched;
}

bool mf_ops_dispatch_attn_f16(struct ggml_tensor * node, uint64_t dst_f16_va,
                              uint64_t q_f16_override_va) {
    return mf_ops_dispatch_attn_ex(node, dst_f16_va, true, 0ULL, 0U, q_f16_override_va);
}

static bool mf_ops_resolve_had_mat(const struct ggml_tensor * had_mat, uint64_t * out_had_va,
                                   uint32_t * out_had_dim) {
    if (!had_mat || !had_mat->data || had_mat->type != GGML_TYPE_F32 ||
        had_mat->ne[2] != 1 || had_mat->ne[3] != 1 ||
        had_mat->ne[0] != had_mat->ne[1] ||
        (had_mat->ne[0] != 64 && had_mat->ne[0] != 128) ||
        (size_t)had_mat->nb[0] != sizeof(float) ||
        (size_t)had_mat->nb[1] != (size_t)had_mat->ne[0] * sizeof(float)) {
        return false;
    }
    uint64_t had_va = 0ULL;
    if (!mf_tensor_address(had_mat, &had_va) || (had_va & 15ULL) != 0ULL) {
        return false;
    }
    *out_had_va = had_va;
    *out_had_dim = (uint32_t)had_mat->ne[0];
    return true;
}

bool mf_ops_dispatch_attn_had_f16(struct ggml_tensor * node, const struct ggml_tensor * had_mat,
                                  uint64_t dst_f16_va, uint64_t q_f16_override_va) {
    uint64_t had_va = 0ULL;
    uint32_t had_dim = 0U;
    if (!mf_ops_resolve_had_mat(had_mat, &had_va, &had_dim)) {
        return false;
    }
    return mf_ops_dispatch_attn_ex(node, dst_f16_va, true, had_va, had_dim, q_f16_override_va);
}

bool mf_ops_dispatch_attn_had_f32(struct ggml_tensor * node, const struct ggml_tensor * had_mat,
                                  struct ggml_tensor * out_mm, uint64_t q_f16_override_va) {
    uint64_t had_va = 0ULL, mm_va = 0ULL;
    uint32_t had_dim = 0U;
    if (!out_mm || !out_mm->data || out_mm->type != GGML_TYPE_F32 ||
        !mf_ops_resolve_had_mat(had_mat, &had_va, &had_dim) ||
        !mf_tensor_address(out_mm, &mm_va) || (mm_va & 15ULL) != 0ULL) {
        return false;
    }
    return mf_ops_dispatch_attn_ex(node, mm_va, false, had_va, had_dim, q_f16_override_va);
}

/* ----------------------------------------------------------- metadata ops */

/* A client's scheduler places these on the backend that holds their source, so a
 * backend whose tensors an offloaded layer lives in receives them whether or not
 * it asked. They move no data: the node's data pointer already describes the view
 * of its source, and only the strides differ from a contiguous tensor. */
static bool mf_kv_rows_supported(const struct ggml_tensor *node) {
    if (!node || node->op!=GGML_OP_SET_ROWS || !node->src[0] || !node->src[1]) return false;
    const struct ggml_tensor *src=node->src[0],*idx=node->src[1];
    const bool dst_f32 = (node->type == GGML_TYPE_F32 && node->nb[0] == 4 &&
                          node->nb[1] >= (size_t)node->ne[0] * 4U);
    if (!dst_f32 && !mf_gpu_compute_enabled()) return false;
    const bool dst_f16 = (node->type == GGML_TYPE_F16 && node->nb[0] == 2 &&
                          node->nb[1] >= (size_t)node->ne[0] * 2U);
    const bool dst_q8_0 = (node->type == GGML_TYPE_Q8_0 && (node->ne[0] % 32) == 0 &&
                           node->nb[0] == 34 &&
                           node->nb[1] >= (size_t)(node->ne[0] / 32) * 34U);
    const bool dst_q4_0 = (node->type == GGML_TYPE_Q4_0 && (node->ne[0] % 32) == 0 &&
                           node->nb[0] == 18 &&
                           node->nb[1] >= (size_t)(node->ne[0] / 32) * 18U);
    const bool idx_ok = (idx->type == GGML_TYPE_I64 && idx->nb[0] == 8) ||
                        (dst_f32 && idx->type == GGML_TYPE_I32 && idx->nb[0] == 4);
    return (dst_f16 || dst_q8_0 || dst_q4_0 || dst_f32) && src->type==GGML_TYPE_F32 && idx_ok &&
        src->ne[0]>0 && src->ne[1]>0 && node->ne[1]>0 &&
        src->ne[0]==node->ne[0] && src->ne[1]==idx->ne[0] &&
        src->ne[2]==1 && src->ne[3]==1 && node->ne[2]==1 && node->ne[3]==1 &&
        idx->ne[1]==1 && idx->ne[2]==1 && idx->ne[3]==1 &&
        src->nb[0]==4 &&
        src->nb[1]>=(size_t)src->ne[0]*4 &&
        (uint64_t)src->ne[0]*(uint64_t)src->ne[1]<=UINT32_MAX-255U && node->ne[1]<=UINT32_MAX;
}
static bool mf_kv_rows_dispatch(struct ggml_tensor *node) {
    return mf_ops_dispatch_kv_rows_flags(node, false);
}

static bool mf_get_rows_src_fmt(const struct ggml_tensor *node, uint32_t *out_fmt) {
    const struct ggml_tensor *src = node->src[0];
    if (node->type == GGML_TYPE_I32) {
        if (src->type != GGML_TYPE_I32 || src->nb[0] != 4 || node->nb[0] != 4 ||
            src->nb[1] < (size_t)src->ne[0] * 4U || node->nb[1] < (size_t)node->ne[0] * 4U) {
            return false;
        }
        *out_fmt = 0U;
        return true;
    }
    if (node->type != GGML_TYPE_F32 || node->nb[0] != 4 || node->nb[1] < (size_t)node->ne[0] * 4U) {
        return false;
    }
    switch (src->type) {
        case GGML_TYPE_F32:
            if (src->nb[0] != 4 || src->nb[1] < (size_t)src->ne[0] * 4U) return false;
            *out_fmt = 0U;
            return true;
        case GGML_TYPE_F16:
            if (src->nb[0] != 2 || src->nb[1] < (size_t)src->ne[0] * 2U) return false;
            *out_fmt = 1U;
            return true;
        case GGML_TYPE_Q8_0:
            if ((src->ne[0] % 32) != 0 || src->nb[0] != 34 ||
                src->nb[1] < (size_t)(src->ne[0] / 32) * 34U) return false;
            *out_fmt = 2U;
            return true;
        case GGML_TYPE_Q4_0:
            if ((src->ne[0] % 32) != 0 || src->nb[0] != 18 ||
                src->nb[1] < (size_t)(src->ne[0] / 32) * 18U) return false;
            *out_fmt = 3U;
            return true;
        case GGML_TYPE_Q4_K:
            if ((src->ne[0] % 256) != 0 || src->nb[0] != 144 ||
                src->nb[1] < (size_t)(src->ne[0] / 256) * 144U) return false;
            *out_fmt = 4U;
            return true;
        case GGML_TYPE_Q6_K:
            if ((src->ne[0] % 256) != 0 || src->nb[0] != 210 ||
                src->nb[1] < (size_t)(src->ne[0] / 256) * 210U) return false;
            *out_fmt = 5U;
            return true;
        case GGML_TYPE_Q5_0:
            if ((src->ne[0] % 32) != 0 || src->nb[0] != 22 ||
                src->nb[1] < (size_t)(src->ne[0] / 32) * 22U) return false;
            *out_fmt = 6U;
            return true;
        default:
            return false;
    }
}

static bool mf_get_rows_supported(const struct ggml_tensor *node) {
    if (!node || node->op != GGML_OP_GET_ROWS || !node->src[0] || !node->src[1]) return false;
    const struct ggml_tensor *src = node->src[0], *idx = node->src[1];
    /* Do not claim GET_ROWS on CPU-resident weight tables (e.g. mmap token_embd),
     * otherwise ggml_backend_sched copies the entire table every graph compute. */
    if (src->buffer != NULL && src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_I32) {
        const char *bname = ggml_backend_buffer_name(src->buffer);
        if (!bname || strcmp(bname, "MetaFlux") != 0) return false;
    }
    uint32_t fmt = 0U;
    if (idx->type != GGML_TYPE_I32 || idx->nb[0] != 4 ||
        src->ne[0] <= 0 || src->ne[1] <= 0 || idx->ne[0] <= 0 ||
        node->ne[0] != src->ne[0] || node->ne[1] != idx->ne[0] ||
        src->ne[2] != 1 || src->ne[3] != 1 || node->ne[2] != 1 || node->ne[3] != 1 ||
        idx->ne[1] != 1 || idx->ne[2] != 1 || idx->ne[3] != 1 ||
        (uint64_t)node->ne[0] * (uint64_t)node->ne[1] > UINT32_MAX - 255U ||
        src->ne[1] > UINT32_MAX) {
        return false;
    }
    return mf_get_rows_src_fmt(node, &fmt);
}

static bool mf_get_rows_dispatch(struct ggml_tensor *node) {
    if (!mf_get_rows_supported(node) || !node->data || !node->src[0]->data || !node->src[1]->data) {
        return false;
    }
    uint32_t fmt = 0U;
    if (!mf_get_rows_src_fmt(node, &fmt)) return false;
    const struct ggml_tensor *src = node->src[0];
    const size_t dst_bytes = ggml_nbytes(node);
    const size_t src_bytes = ggml_nbytes(src);
    if (!((const char *)node->data + dst_bytes <= (const char *)src->data ||
          (const char *)src->data + src_bytes <= (const char *)node->data)) {
        return false;
    }
    mf_compute_get_rows_request r = {0};
    r.columns = (uint32_t)node->ne[0];
    r.rows = (uint32_t)node->ne[1];
    r.src_rows = (uint32_t)src->ne[1];
    r.flags = fmt << 1U;
    r.src_stride = src->nb[1];
    r.dst_stride = node->nb[1];
    if (!mf_tensor_address(node, &r.dst) || !mf_tensor_address(src, &r.src) ||
        !mf_tensor_address(node->src[1], &r.indices)) {
        return false;
    }
    return mf_adapter_compute(MF_COMPUTE_DIRECT_KV, &r, sizeof(r), NULL, 0);
}

static bool mf_kv_i64_indices_valid(const struct ggml_tensor * idx_tensor, int64_t dst_rows) {
    if (!idx_tensor || !idx_tensor->data || idx_tensor->ne[0] <= 0 || dst_rows <= 0) return false;
    static _Thread_local uint64_t kv_epoch;
    static _Thread_local const void * kv_ptr;
    static _Thread_local int64_t kv_len, kv_dst_rows;
    static _Thread_local bool kv_valid;
    const bool graph_async = mf_queue_is_graph_async();
    const uint64_t epoch = mf_queue_flushes() ^ (mf_queue_graph_epoch() * UINT64_C(0x9e3779b97f4a7c15));
    if (graph_async && kv_valid && kv_epoch == epoch &&
        kv_ptr == idx_tensor->data && kv_len == idx_tensor->ne[0] && kv_dst_rows == dst_rows) {
        return true;
    }
    const int64_t * indices = (const int64_t *)idx_tensor->data;
    for (int64_t i = 0; i < idx_tensor->ne[0]; ++i) {
        if (indices[i] < 0 || indices[i] >= dst_rows) return false;
    }
    kv_epoch = epoch; kv_ptr = idx_tensor->data; kv_len = idx_tensor->ne[0];
    kv_dst_rows = dst_rows; kv_valid = graph_async;
    return true;
}

bool mf_ops_dispatch_kv_rows_flags(struct ggml_tensor *node, bool no_barrier) {
    if (!mf_kv_rows_supported(node) || !node->data || !node->src[0]->data || !node->src[1]->data) return false;
    const bool dst_f32 = (node->type == GGML_TYPE_F32);
    const bool idx_i32 = (node->src[1]->type == GGML_TYPE_I32);
    if (!dst_f32 && !idx_i32) {
        if (!mf_kv_i64_indices_valid(node->src[1], node->ne[1])) return false;
    }
    mf_compute_kv_rows_request r={0};
    r.columns=(uint32_t)node->ne[0];r.rows=(uint32_t)node->src[0]->ne[1];r.dst_rows=(uint32_t)node->ne[1];
    r.pad = (no_barrier ? 1U : 0U) |
            (node->type == GGML_TYPE_Q8_0 ? 2U : 0U) |
            (node->type == GGML_TYPE_Q4_0 ? 4U : 0U) |
            (dst_f32 ? 8U : 0U) |
            (idx_i32 ? 16U : 0U);
    r.src_stride=node->src[0]->nb[1];r.dst_stride=node->nb[1];
    if (!mf_tensor_address(node,&r.dst) || !mf_tensor_address(node->src[0],&r.src) ||
        !mf_tensor_address(node->src[1],&r.indices)) return false;
    return mf_adapter_compute(MF_COMPUTE_DIRECT_KV,&r,sizeof(r),NULL,0);
}

bool mf_ops_dispatch_rope_kv_override(struct ggml_tensor *rope_node, struct ggml_tensor *kv_node,
                                      uint64_t version, bool no_barrier, uint64_t src_va_override) {
    uint32_t rows = 0, n_head = 0, n_dims = 0, n_tokens = 0;
    float freq_base = 0.0f, freq_scale = 0.0f, attn_factor = 0.0f;
    float ext_factor = 0.0f, corr_low = 0.0f, corr_high = 0.0f;
    if (!mf_rope_shape(rope_node, &rows, &n_head, &n_dims, &n_tokens, &freq_base, &freq_scale,
                       &attn_factor, &ext_factor, &corr_low, &corr_high) ||
        !mf_kv_rows_supported(kv_node) || !kv_node->src[1]->data) {
        return false;
    }
    const bool kv_q8_0 = (kv_node->type == GGML_TYPE_Q8_0);
    const bool kv_q4_0 = (kv_node->type == GGML_TYPE_Q4_0);
    if ((kv_q8_0 || kv_q4_0) && (n_dims % 64U) != 0U) {
        return false;
    }
    const struct ggml_tensor *x = rope_node->src[0];
    if (!x || !x->data || !rope_node->src[1]->data || !kv_node->data) return false;
    if ((uint32_t)kv_node->ne[0] != n_head * (uint32_t)rope_node->ne[0] ||
        (uint32_t)kv_node->src[0]->ne[1] != n_tokens) {
        return false;
    }
    if (!mf_kv_i64_indices_valid(kv_node->src[1], kv_node->ne[1])) return false;
    mf_compute_rope_kv_request req = {0};
    req.rope.rows = rows;
    req.rope.n_head = n_head;
    req.rope.head_dim = (uint32_t)rope_node->ne[0];
    req.rope.n_dims = n_dims;
    req.rope.n_tokens = n_tokens;
    req.rope.positions = (const int32_t *)rope_node->src[1]->data;
    req.rope.freq_base = freq_base;
    req.rope.freq_scale = freq_scale;
    req.rope.attn_factor = attn_factor;
    req.input_version = version;
    req.kv_dst_rows = (uint32_t)kv_node->ne[1];
    req.flags = (no_barrier ? 1U : 0U) | (kv_q8_0 ? 2U : 0U) | (kv_q4_0 ? 4U : 0U);
    req.kv_dst_stride = kv_node->nb[1];
    if (mf_gpu_compute_enabled() && !mf_tensor_address(rope_node->src[1], &req.rope.positions_va)) return false;
    if (src_va_override != 0ULL) {
        req.rope.src = src_va_override;
    } else if (!mf_tensor_address(x, &req.rope.src)) {
        return false;
    }
    if (!mf_tensor_address(kv_node, &req.kv_dst) ||
        !mf_tensor_address(kv_node->src[1], &req.kv_indices)) {
        return false;
    }
    if (ext_factor != 0.0f) {
        mf_compute_rope_kv_yarn_request yreq = {0};
        yreq.base = req;
        yreq.ext_factor = ext_factor;
        yreq.corr_low = corr_low;
        yreq.corr_high = corr_high;
        return mf_adapter_compute(MF_COMPUTE_ROPE, &yreq, sizeof(yreq), NULL, 0);
    }
    return mf_adapter_compute(MF_COMPUTE_ROPE, &req, sizeof(req), NULL, 0);
}

bool mf_ops_dispatch_rope_kv(struct ggml_tensor *rope_node, struct ggml_tensor *kv_node,
                             uint64_t version, bool no_barrier) {
    return mf_ops_dispatch_rope_kv_override(rope_node, kv_node, version, no_barrier, 0ULL);
}

bool mf_ops_dispatch_rope_small_f32_matmul(struct ggml_tensor * rope_node,
                                           struct ggml_tensor * mm_node,
                                           struct ggml_tensor * kv_node,
                                           uint64_t src_override_va,
                                           bool src_is_f16,
                                           uint64_t dst_f16_override_va,
                                           uint64_t version, bool no_barrier) {
    uint32_t rows = 0, n_head = 0, n_dims = 0, n_tokens = 0;
    float freq_base = 0.0f, freq_scale = 0.0f, attn_factor = 0.0f;
    float ext_factor = 0.0f, corr_low = 0.0f, corr_high = 0.0f;
    if (!mf_rope_shape(rope_node, &rows, &n_head, &n_dims, &n_tokens, &freq_base, &freq_scale,
                       &attn_factor, &ext_factor, &corr_low, &corr_high) ||
        !mf_ops_small_f32_matmul_supported(mm_node)) {
        return false;
    }
    const struct ggml_tensor * x = rope_node->src[0];
    const struct ggml_tensor * b = mm_node->src[0];
    if (!x || !x->data || !rope_node->src[1]->data || !b || !b->data) return false;
    const uint32_t head_dim = (uint32_t)rope_node->ne[0];
    const uint32_t n = (uint32_t)b->ne[1];
    const uint32_t k = (uint32_t)b->ne[0];
    if (n_dims != head_dim || k != head_dim || head_dim > 128U || (head_dim & 15U) != 0U ||
        (n & 31U) != 0U || (uint32_t)mm_node->src[1]->ne[1] != rows) {
        return false;
    }
    mf_compute_rope_gemm_f32_request req = {0};
    req.rope.rows = rows;
    req.rope.n_head = n_head;
    req.rope.head_dim = head_dim;
    req.rope.n_dims = n_dims;
    req.rope.n_tokens = n_tokens;
    req.rope.positions = (const int32_t *)rope_node->src[1]->data;
    req.rope.freq_base = freq_base;
    req.rope.freq_scale = freq_scale;
    req.rope.attn_factor = attn_factor;
    req.input_version = version;
    req.n = n;
    req.ext_factor = ext_factor;
    req.corr_low = corr_low;
    req.corr_high = corr_high;
    if (mf_gpu_compute_enabled() && !mf_tensor_address(rope_node->src[1], &req.rope.positions_va)) {
        return false;
    }
    if (src_override_va != 0ULL) {
        req.rope.src = src_override_va;
    } else if (!mf_tensor_address(x, &req.rope.src)) {
        return false;
    }
    if (!mf_tensor_address(b, &req.b)) return false;
    if (((req.rope.src | req.b) & 15ULL) != 0ULL) return false;
    if (kv_node != NULL) {
        if (!mf_kv_rows_supported(kv_node) || !kv_node->data || !kv_node->src[1]->data) {
            return false;
        }
        const bool dst_f16 = (kv_node->type == GGML_TYPE_F16);
        const bool dst_q8 = (kv_node->type == GGML_TYPE_Q8_0);
        const bool dst_q4 = (kv_node->type == GGML_TYPE_Q4_0);
        if (!dst_f16 && !dst_q8 && !dst_q4) return false;
        const uint32_t cols = (uint32_t)kv_node->ne[0];
        if ((cols % n) != 0U || (cols / n) == 0U ||
            (uint64_t)kv_node->src[0]->ne[1] * (uint64_t)(cols / n) != (uint64_t)rows) {
            return false;
        }
        if (!mf_tensor_address(kv_node, &req.dst) ||
            !mf_tensor_address(kv_node->src[1], &req.kv_indices)) {
            return false;
        }
        req.kv_dst_stride = (uint64_t)kv_node->nb[1];
        req.kv_columns = cols;
        req.kv_dst_rows = (uint32_t)kv_node->ne[1];
        req.flags = (no_barrier ? 1U : 0U) | (dst_q8 ? 2U : 0U) | (dst_q4 ? 4U : 0U) |
                    (kv_node->src[1]->type == GGML_TYPE_I32 ? 16U : 0U) | 32U |
                    (src_is_f16 ? 128U : 0U);
    } else if (dst_f16_override_va != 0ULL) {
        if ((dst_f16_override_va & 15ULL) != 0ULL || n != 128U || head_dim != 128U) return false;
        req.dst = dst_f16_override_va;
        req.flags = (no_barrier ? 1U : 0U) | 8U | 32U | 64U |
                    (src_is_f16 ? 128U : 0U); /* DENSE + WMMA + OUT_F16 */
    } else {
        if (src_is_f16 || !mm_node->data || !mf_tensor_address(mm_node, &req.dst)) return false;
        req.flags = (no_barrier ? 1U : 0U) | 8U | 32U; /* DENSE_F32 + allow_wmma_f16 for Q->FA */
    }
    return mf_adapter_compute(MF_COMPUTE_ROPE, &req, sizeof(req), NULL, 0);
}
bool mf_meta_op(const struct ggml_tensor * node) {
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
    --g_attn_audit_budget;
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
            acc += p * f16_bits(vh[(size_t) kv_head * kv_st_g + (size_t) kv * kv_st_k + probe_dim]);
        }
    }
    const float want = (sum == 0.0f) ? 0.0f : acc / sum;
    const float got = ((const float *) node->data)[(size_t) token * out_st_t + probe_dim];
    const float rel = (fabsf(want) > 1e-6f) ? fabsf(got - want) / fabsf(want) : fabsf(got - want);
    const uint64_t k_after = mf_hash_bytes(k->data, ggml_nbytes(k));
    const uint64_t v_after = mf_hash_bytes(v->data, ggml_nbytes(v));
    const uint64_t q_after = mf_hash_bytes(q->data, ggml_nbytes(q));
    if (!isfinite(want) || !isfinite(got) || rel > 5e-3f) {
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

static bool mf_small_f32_matmul_supported(const struct ggml_tensor * node) {
    if (!mf_gpu_compute_enabled() || !node || node->op != GGML_OP_MUL_MAT ||
        !node->src[0] || !node->src[1]) return false;
    const struct ggml_tensor * b = node->src[0];
    const struct ggml_tensor * a = node->src[1];
    if (node->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        return false;
    }
    if (node->ne[2] != 1 || node->ne[3] != 1 ||
        a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) {
        return false;
    }
    const int64_t k = b->ne[0], n = b->ne[1], m = a->ne[1];
    if (k <= 0 || k > 256 || (k & 3) != 0 || n <= 0 || n > 256 || m <= 0 ||
        a->ne[0] != k || node->ne[0] != n || node->ne[1] != m) {
        return false;
    }
    return (size_t)a->nb[0] == sizeof(float) && (size_t)a->nb[1] == (size_t)k * sizeof(float) &&
           (size_t)b->nb[0] == sizeof(float) && (size_t)b->nb[1] == (size_t)k * sizeof(float) &&
           (size_t)node->nb[0] == sizeof(float) && (size_t)node->nb[1] == (size_t)n * sizeof(float);
}

static bool mf_small_f32_matmul_dispatch_ex(struct ggml_tensor * node, uint64_t dst_f16_va,
                                            bool no_barrier) {
    if (!mf_small_f32_matmul_supported(node) ||
        !node->data || !node->src[0]->data || !node->src[1]->data) {
        return false;
    }
    const struct ggml_tensor * b = node->src[0];
    const struct ggml_tensor * a = node->src[1];
    if (dst_f16_va == 0ULL) {
        const size_t c_bytes = ggml_nbytes(node), a_bytes = ggml_nbytes(a), b_bytes = ggml_nbytes(b);
        const uintptr_t pc = (uintptr_t)node->data, pa = (uintptr_t)a->data, pb = (uintptr_t)b->data;
        if (!((pc + c_bytes <= pa || pa + a_bytes <= pc) &&
              (pc + c_bytes <= pb || pb + b_bytes <= pc))) {
            return false;
        }
    }
    mf_compute_dense_f32_matmul_request req = {0};
    req.m = (uint32_t)a->ne[1];
    req.n = (uint32_t)b->ne[1];
    req.k = (uint32_t)b->ne[0];
    req.pad = (no_barrier ? 1U : 0U) | (dst_f16_va != 0ULL ? (2U | 8U) : 0U);
    if (!mf_tensor_address(a, &req.a) || !mf_tensor_address(b, &req.b)) {
        return false;
    }
    if (dst_f16_va != 0ULL) {
        req.c = dst_f16_va;
    } else if (!mf_tensor_address(node, &req.c)) {
        return false;
    }
    return mf_adapter_compute(MF_COMPUTE_GEMM, &req, sizeof(req), NULL, 0);
}

static bool mf_small_f32_matmul_dispatch(struct ggml_tensor * node) {
    return mf_small_f32_matmul_dispatch_ex(node, 0ULL, false);
}

bool mf_ops_small_f32_matmul_supported(const struct ggml_tensor * node) {
    return mf_small_f32_matmul_supported(node);
}

bool mf_ops_dispatch_small_f32_matmul_f16(struct ggml_tensor * node, uint64_t dst_f16_va,
                                          bool no_barrier) {
    return (dst_f16_va != 0ULL) && mf_small_f32_matmul_dispatch_ex(node, dst_f16_va, no_barrier);
}

bool mf_ops_dispatch_small_f32_matmul_kv(struct ggml_tensor * mm_node,
                                         struct ggml_tensor * kv_node,
                                         bool src_is_f16,
                                         bool no_barrier) {
    if (!mf_small_f32_matmul_supported(mm_node) || !mf_kv_rows_supported(kv_node) ||
        !mm_node->src[0]->data || !mm_node->src[1]->data ||
        !kv_node->data || !kv_node->src[1]->data) {
        return false;
    }
    const bool dst_f16 = (kv_node->type == GGML_TYPE_F16);
    const bool dst_q8 = (kv_node->type == GGML_TYPE_Q8_0);
    const bool dst_q4 = (kv_node->type == GGML_TYPE_Q4_0);
    if (!dst_f16 && !dst_q8 && !dst_q4) {
        return false;
    }
    const struct ggml_tensor * b = mm_node->src[0];
    const struct ggml_tensor * a = mm_node->src[1];
    const uint32_t m = (uint32_t)a->ne[1];
    const uint32_t n = (uint32_t)b->ne[1];
    const uint32_t k = (uint32_t)b->ne[0];
    const uint32_t cols = (uint32_t)kv_node->ne[0];
    if ((n & 31U) != 0U || (k & 15U) != 0U || (cols % n) != 0U) {
        return false;
    }
    const uint32_t sub_per_tok = cols / n;
    if (sub_per_tok == 0U || (uint64_t)kv_node->src[0]->ne[1] * (uint64_t)sub_per_tok != (uint64_t)m) {
        return false;
    }
    mf_compute_dense_f32_matmul_kv_request req = {0};
    req.m = m;
    req.n = n;
    req.k = k;
    req.columns = cols;
    req.dst_rows = (uint32_t)kv_node->ne[1];
    req.dst_stride = (uint64_t)kv_node->nb[1];
    req.flags = (no_barrier ? 1U : 0U) | (dst_q8 ? 2U : 0U) | (dst_q4 ? 4U : 0U) |
                (kv_node->src[1]->type == GGML_TYPE_I32 ? 16U : 0U) | 32U |
                (src_is_f16 ? 64U : 0U);
    if (!mf_tensor_address(kv_node, &req.dst_kv) || !mf_tensor_address(a, &req.a) ||
        !mf_tensor_address(b, &req.b) || !mf_tensor_address(kv_node->src[1], &req.indices)) {
        return false;
    }
    if (((req.a | req.b) & 15ULL) != 0ULL) {
        return false;
    }
    return mf_adapter_compute(MF_COMPUTE_GEMM, &req, sizeof(req), NULL, 0);
}

#ifdef METAFLUX_GGML_BACKEND_VULKAN
static int mf_mul_mat_id_fmt(const struct ggml_tensor * as) {
    const int64_t k = as->ne[0];
    if (k <= 0) return -1;
    switch (as->type) {
        case GGML_TYPE_F16:  return ((size_t)as->nb[0] == sizeof(uint16_t)) ? 0 : -1;
        case GGML_TYPE_F32:  return ((size_t)as->nb[0] == sizeof(float)) ? 1 : -1;
        case GGML_TYPE_Q8_0: return ((k % 32) == 0 && (size_t)as->nb[0] == 34U) ? 2 : -1;
        case GGML_TYPE_Q4_0: return ((k % 32) == 0 && (size_t)as->nb[0] == 18U) ? 3 : -1;
        case GGML_TYPE_Q4_K: return ((k % 256) == 0 && (size_t)as->nb[0] == 144U) ? 4 : -1;
        case GGML_TYPE_Q6_K: return ((k % 256) == 0 && (size_t)as->nb[0] == 210U) ? 5 : -1;
        default: return -1;
    }
}

static bool mf_mul_mat_id_supported(const struct ggml_tensor * node) {
    if (!node || node->op != GGML_OP_MUL_MAT_ID ||
        !node->src[0] || !node->src[1] || !node->src[2]) {
        return false;
    }
    const struct ggml_tensor * as = node->src[0];
    const struct ggml_tensor * b = node->src[1];
    const struct ggml_tensor * ids = node->src[2];
    if (mf_mul_mat_id_fmt(as) < 0 || b->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        node->type != GGML_TYPE_F32) {
        return false;
    }
    if (as->ne[3] != 1 || b->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 || node->ne[3] != 1) {
        return false;
    }
    if (as->ne[0] <= 0 || as->ne[1] <= 0 || as->ne[2] <= 0 ||
        b->ne[0] != as->ne[0] || b->ne[1] <= 0 || b->ne[2] <= 0 ||
        ids->ne[0] <= 0 || ids->ne[1] != b->ne[2] || (ids->ne[0] % b->ne[1]) != 0 ||
        node->ne[0] != as->ne[1] || node->ne[1] != ids->ne[0] || node->ne[2] != b->ne[2]) {
        return false;
    }
    return (size_t)b->nb[0] == sizeof(float) && (size_t)ids->nb[0] == sizeof(int32_t) &&
           (size_t)node->nb[0] == sizeof(float);
}

bool mf_ops_dispatch_mul_mat_id_flags(struct ggml_tensor * node, bool no_barrier) {
    if (!mf_mul_mat_id_supported(node) || !node->data ||
        !node->src[0]->data || !node->src[1]->data || !node->src[2]->data) {
        return false;
    }
    const struct ggml_tensor * as = node->src[0];
    const struct ggml_tensor * b = node->src[1];
    const struct ggml_tensor * ids = node->src[2];
    const int fmt = mf_mul_mat_id_fmt(as);
    if (fmt < 0) return false;
    mf_compute_mul_mat_id_request req = {0};
    if (!mf_tensor_address(node, &req.dst) || !mf_tensor_address(as, &req.as) ||
        !mf_tensor_address(b, &req.b) || !mf_tensor_address(ids, &req.ids)) {
        return false;
    }
    req.as_nb1 = (uint64_t)as->nb[1];
    req.as_nb2 = (uint64_t)as->nb[2];
    req.b_nb1 = (uint64_t)b->nb[1];
    req.b_nb2 = (uint64_t)b->nb[2];
    req.ids_nb1 = (uint64_t)ids->nb[1];
    req.dst_nb1 = (uint64_t)node->nb[1];
    req.dst_nb2 = (uint64_t)node->nb[2];
    req.k = (uint32_t)as->ne[0];
    req.n = (uint32_t)as->ne[1];
    req.n_experts = (uint32_t)as->ne[2];
    req.n_used = (uint32_t)ids->ne[0];
    req.b_ne1 = (uint32_t)b->ne[1];
    req.n_tokens = (uint32_t)b->ne[2];
    req.flags = (uint32_t)fmt | (no_barrier ? 32U : 0U);
    return mf_adapter_compute(MF_COMPUTE_GEMM, &req, sizeof(req), NULL, 0);
}

static bool mf_mul_mat_id_dispatch(struct ggml_tensor * node) {
    return mf_ops_dispatch_mul_mat_id_flags(node, false);
}
#else
bool mf_ops_dispatch_mul_mat_id_flags(struct ggml_tensor * node, bool no_barrier) {
    (void)node;
    (void)no_barrier;
    return false;
}
#endif

static bool mf_argmax_supported(const struct ggml_tensor * node) {
    if (!node || node->op != GGML_OP_ARGMAX || !node->src[0]) {
        return false;
    }
    const struct ggml_tensor * a = node->src[0];
    if (node->type != GGML_TYPE_I32 || a->type != GGML_TYPE_F32) {
        return false;
    }
    if (a->ne[0] <= 0 || a->ne[0] > INT32_MAX || a->ne[1] <= 0 || a->ne[1] > UINT32_MAX ||
        a->ne[2] != 1 || a->ne[3] != 1) {
        return false;
    }
    if (node->ne[0] != a->ne[1] || node->ne[1] != 1 || node->ne[2] != 1 || node->ne[3] != 1) {
        return false;
    }
    return (size_t)a->nb[0] == sizeof(float) &&
           (size_t)a->nb[1] >= (size_t)a->ne[0] * sizeof(float) &&
           (a->nb[1] & 3U) == 0U &&
           (size_t)node->nb[0] == sizeof(int32_t);
}

static bool mf_argmax_dispatch(struct ggml_tensor * node) {
    if (!mf_argmax_supported(node) || !node->data || !node->src[0]->data) {
        return false;
    }
    const struct ggml_tensor * a = node->src[0];
    const size_t dst_bytes = ggml_nbytes(node), src_bytes = ggml_nbytes(a);
    const uintptr_t pd = (uintptr_t)node->data, ps = (uintptr_t)a->data;
    if (!(pd + dst_bytes <= ps || ps + src_bytes <= pd)) {
        return false;
    }
    mf_compute_argmax_request req = {0};
    req.cols = (uint32_t)a->ne[0];
    req.rows = (uint32_t)a->ne[1];
    req.src_stride = a->nb[1];
    if (!mf_tensor_address(node, &req.dst) || !mf_tensor_address(a, &req.src)) {
        return false;
    }
    return mf_adapter_compute(MF_COMPUTE_REDUCE, &req, sizeof(req), NULL, 0);
}

static bool mf_fill_supported(const struct ggml_tensor * node) {
    if (!node || node->op != GGML_OP_FILL || node->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n = ggml_nelements(node);
    if (n <= 0 || (uint64_t)n > UINT32_MAX - 255U) return false;
    return (size_t)node->nb[0] == sizeof(float) &&
           (size_t)node->nb[1] == (size_t)node->ne[0] * sizeof(float) &&
           (size_t)node->nb[2] == (size_t)node->nb[1] * (size_t)node->ne[1] &&
           (size_t)node->nb[3] == (size_t)node->nb[2] * (size_t)node->ne[2];
}

static bool mf_fill_dispatch(struct ggml_tensor * node) {
    if (!mf_fill_supported(node) || !node->data) return false;
    mf_compute_fill_request req = {0};
    req.n = (uint32_t)ggml_nelements(node);
    req.value = mf_op_param_f32(node, 0);
    if (!mf_tensor_address(node, &req.dst)) return false;
    return mf_adapter_compute(MF_COMPUTE_FILL, &req, sizeof(req), NULL, 0);
}

static bool mf_pad_supported(const struct ggml_tensor * node) {
    if (!node || node->op != GGML_OP_PAD || !node->src[0]) {
        return false;
    }
    const struct ggml_tensor * src = node->src[0];
    if (node->type != GGML_TYPE_F32 || src->type != GGML_TYPE_F32) return false;
    if (node->ne[2] != 1 || node->ne[3] != 1 || src->ne[2] != 1 || src->ne[3] != 1) return false;
    if (node->ne[0] <= 0 || node->ne[1] <= 0 || src->ne[0] <= 0 || src->ne[1] <= 0) return false;
    const int32_t lp0 = node->op_params[0], rp0 = node->op_params[1];
    const int32_t lp1 = node->op_params[2], rp1 = node->op_params[3];
    if (lp0 < 0 || rp0 < 0 || lp1 < 0 || rp1 < 0 ||
        node->op_params[4] != 0 || node->op_params[5] != 0 ||
        node->op_params[6] != 0 || node->op_params[7] != 0 ||
        node->op_params[8] != 0) {
        return false;
    }
    if (node->ne[0] != src->ne[0] + lp0 + rp0 || node->ne[1] != src->ne[1] + lp1 + rp1) {
        return false;
    }
    return (size_t)src->nb[0] == sizeof(float) && (size_t)node->nb[0] == sizeof(float) &&
           (size_t)src->nb[1] >= (size_t)src->ne[0] * sizeof(float) &&
           (size_t)node->nb[1] >= (size_t)node->ne[0] * sizeof(float) &&
           (uint64_t)node->ne[0] <= UINT32_MAX - 255U && (uint64_t)node->ne[1] <= UINT32_MAX;
}

static bool mf_pad_dispatch(struct ggml_tensor * node) {
    if (!mf_pad_supported(node) || !node->data || !node->src[0]->data) return false;
    const struct ggml_tensor * src = node->src[0];
    const size_t dst_bytes = ggml_nbytes(node), src_bytes = ggml_nbytes(src);
    const uintptr_t pd = (uintptr_t)node->data, ps = (uintptr_t)src->data;
    if (!(pd + dst_bytes <= ps || ps + src_bytes <= pd)) return false;
    mf_compute_pad_request req = {0};
    req.dst_ne0 = (uint32_t)node->ne[0];
    req.dst_ne1 = (uint32_t)node->ne[1];
    req.src_ne0 = (uint32_t)src->ne[0];
    req.src_ne1 = (uint32_t)src->ne[1];
    req.lp0 = (uint32_t)node->op_params[0];
    req.lp1 = (uint32_t)node->op_params[2];
    req.src_stride = src->nb[1];
    req.dst_stride = node->nb[1];
    if (!mf_tensor_address(node, &req.dst) || !mf_tensor_address(src, &req.src)) return false;
    return mf_adapter_compute(MF_COMPUTE_FILL, &req, sizeof(req), NULL, 0);
}

static bool mf_top_k_supported(const struct ggml_tensor * node) {
    if (!node || node->op != GGML_OP_TOP_K || !node->src[0]) {
        return false;
    }
    const struct ggml_tensor * a = node->src[0];
    if (node->type != GGML_TYPE_I32 || a->type != GGML_TYPE_F32) return false;
    if (node->ne[0] <= 0 || node->ne[0] > 256 || a->ne[0] < node->ne[0] || a->ne[0] > INT32_MAX) {
        return false;
    }
    if (a->ne[1] <= 0 || a->ne[1] > UINT32_MAX || node->ne[1] != a->ne[1] ||
        a->ne[2] != 1 || a->ne[3] != 1 || node->ne[2] != 1 || node->ne[3] != 1) {
        return false;
    }
    return (size_t)a->nb[0] == sizeof(float) &&
           (size_t)a->nb[1] >= (size_t)a->ne[0] * sizeof(float) && (a->nb[1] & 3U) == 0U &&
           (size_t)node->nb[0] == sizeof(int32_t) &&
           (size_t)node->nb[1] >= (size_t)node->ne[0] * sizeof(int32_t);
}

static bool mf_top_k_dispatch(struct ggml_tensor * node) {
    if (!mf_top_k_supported(node) || !node->data || !node->src[0]->data) return false;
    const struct ggml_tensor * a = node->src[0];
    const size_t dst_bytes = ggml_nbytes(node), src_bytes = ggml_nbytes(a);
    const uintptr_t pd = (uintptr_t)node->data, ps = (uintptr_t)a->data;
    if (!(pd + dst_bytes <= ps || ps + src_bytes <= pd)) return false;
    mf_compute_top_k_request req = {0};
    req.cols = (uint32_t)a->ne[0];
    req.rows = (uint32_t)a->ne[1];
    req.k = (uint32_t)node->ne[0];
    req.src_stride = a->nb[1];
    req.dst_idx_stride = node->nb[1];
    if (!mf_tensor_address(node, &req.dst_idx) || !mf_tensor_address(a, &req.src)) return false;
    return mf_adapter_compute(MF_COMPUTE_REDUCE, &req, sizeof(req), NULL, 0);
}

bool mf_ops_dispatch_top_k_fused(struct ggml_tensor * top_k_node,
                                 struct ggml_tensor * vals_node,
                                 const struct ggml_tensor * logits_src,
                                 const struct ggml_tensor * bias_vals,
                                 const struct ggml_tensor * bias_idxs,
                                 bool no_barrier) {
    if (!mf_top_k_supported(top_k_node) || !logits_src || !top_k_node->data || !logits_src->data) {
        return false;
    }
    if (logits_src->type != GGML_TYPE_F32 || logits_src->ne[1] != 1 ||
        logits_src->ne[2] != 1 || logits_src->ne[3] != 1 ||
        (size_t)logits_src->nb[0] != sizeof(float) ||
        logits_src->ne[0] != top_k_node->src[0]->ne[0]) {
        return false;
    }
    uint32_t n_bias = 0U;
    if (bias_vals != NULL || bias_idxs != NULL) {
        if (!bias_vals || !bias_idxs || !bias_vals->data || !bias_idxs->data ||
            bias_vals->type != GGML_TYPE_F32 || bias_idxs->type != GGML_TYPE_I32 ||
            bias_vals->ne[0] != 1 || bias_vals->ne[1] <= 0 || bias_vals->ne[1] > 64 ||
            bias_idxs->ne[0] != bias_vals->ne[1] ||
            (size_t)bias_vals->nb[0] != sizeof(float) || (size_t)bias_vals->nb[1] != sizeof(float) ||
            (size_t)bias_idxs->nb[0] != sizeof(int32_t)) {
            return false;
        }
        n_bias = (uint32_t)bias_vals->ne[1];
    }
    if (vals_node != NULL) {
        if (!vals_node->data || vals_node->type != GGML_TYPE_F32 ||
            vals_node->ne[0] != 1 || vals_node->ne[1] != top_k_node->ne[0] ||
            vals_node->ne[2] != 1 || vals_node->ne[3] != 1 ||
            (size_t)vals_node->nb[0] != sizeof(float) || (size_t)vals_node->nb[1] != sizeof(float)) {
            return false;
        }
    }
    const size_t idx_bytes = ggml_nbytes(top_k_node), src_bytes = ggml_nbytes(logits_src);
    const uintptr_t pid = (uintptr_t)top_k_node->data, ps = (uintptr_t)logits_src->data;
    if (!(pid + idx_bytes <= ps || ps + src_bytes <= pid)) return false;
    if (vals_node != NULL) {
        const size_t vb = ggml_nbytes(vals_node);
        const uintptr_t pv = (uintptr_t)vals_node->data;
        if (!(pv + vb <= ps || ps + src_bytes <= pv) || !(pv + vb <= pid || pid + idx_bytes <= pv)) {
            return false;
        }
    }
    mf_compute_top_k_request req = {0};
    req.cols = (uint32_t)logits_src->ne[0];
    req.rows = 1U;
    req.k = (uint32_t)top_k_node->ne[0];
    req.n_bias = n_bias;
    req.flags = no_barrier ? 1U : 0U;
    req.src_stride = logits_src->nb[1];
    req.dst_idx_stride = top_k_node->nb[1];
    req.dst_vals_stride = vals_node ? (uint64_t)req.k * sizeof(float) : 0ULL;
    if (!mf_tensor_address(top_k_node, &req.dst_idx) ||
        !mf_tensor_address(logits_src, &req.src) ||
        (vals_node != NULL && !mf_tensor_address(vals_node, &req.dst_vals)) ||
        (n_bias > 0U && (!mf_tensor_address(bias_vals, &req.bias_vals) ||
                         !mf_tensor_address(bias_idxs, &req.bias_idxs)))) {
        return false;
    }
    return mf_adapter_compute(MF_COMPUTE_REDUCE, &req, sizeof(req), NULL, 0);
}

bool mf_ops_dispatch_top_k_batch(const mf_top_k_fused_item * items, uint32_t count) {
    if (!items || count < 2U || count > 64U || !items[0].logits_src || !items[0].top_k_node) {
        return false;
    }
    const uint32_t cols = (uint32_t)items[0].logits_src->ne[0];
    const uint32_t k = (uint32_t)items[0].top_k_node->ne[0];
    uint64_t host_descs[64U * 6U];
    for (uint32_t i = 0U; i < count; ++i) {
        const struct ggml_tensor * tk = items[i].top_k_node;
        const struct ggml_tensor * vn = items[i].vals_node;
        const struct ggml_tensor * lg = items[i].logits_src;
        const struct ggml_tensor * bv = items[i].bias_vals;
        const struct ggml_tensor * bi = items[i].bias_idxs;
        if (!mf_top_k_supported(tk) || !lg || !tk->data || !lg->data) return false;
        if (lg->type != GGML_TYPE_F32 || lg->ne[1] != 1 || lg->ne[2] != 1 || lg->ne[3] != 1 ||
            (size_t)lg->nb[0] != sizeof(float) || lg->ne[0] != tk->src[0]->ne[0] ||
            (uint32_t)lg->ne[0] != cols || (uint32_t)tk->ne[0] != k) {
            return false;
        }
        uint32_t n_bias = 0U;
        if (bv != NULL || bi != NULL) {
            if (!bv || !bi || !bv->data || !bi->data ||
                bv->type != GGML_TYPE_F32 || bi->type != GGML_TYPE_I32 ||
                bv->ne[0] != 1 || bv->ne[1] <= 0 || bv->ne[1] > 64 ||
                bi->ne[0] != bv->ne[1] ||
                (size_t)bv->nb[0] != sizeof(float) || (size_t)bv->nb[1] != sizeof(float) ||
                (size_t)bi->nb[0] != sizeof(int32_t)) {
                return false;
            }
            n_bias = (uint32_t)bv->ne[1];
        }
        if (vn != NULL) {
            if (!vn->data || vn->type != GGML_TYPE_F32 ||
                vn->ne[0] != 1 || vn->ne[1] != tk->ne[0] ||
                vn->ne[2] != 1 || vn->ne[3] != 1 ||
                (size_t)vn->nb[0] != sizeof(float) || (size_t)vn->nb[1] != sizeof(float)) {
                return false;
            }
        }
        const size_t idx_bytes = ggml_nbytes(tk), src_bytes = ggml_nbytes(lg);
        const uintptr_t pid = (uintptr_t)tk->data, ps = (uintptr_t)lg->data;
        if (!(pid + idx_bytes <= ps || ps + src_bytes <= pid)) return false;
        if (vn != NULL) {
            const size_t vb = ggml_nbytes(vn);
            const uintptr_t pv = (uintptr_t)vn->data;
            if (!(pv + vb <= ps || ps + src_bytes <= pv) || !(pv + vb <= pid || pid + idx_bytes <= pv)) {
                return false;
            }
        }
        uint64_t dst_idx_va = 0ULL, dst_vals_va = 0ULL, src_va = 0ULL, bvals_va = 0ULL, bidxs_va = 0ULL;
        if (!mf_tensor_address(tk, &dst_idx_va) ||
            !mf_tensor_address(lg, &src_va) ||
            (vn != NULL && !mf_tensor_address(vn, &dst_vals_va)) ||
            (n_bias > 0U && (!mf_tensor_address(bv, &bvals_va) || !mf_tensor_address(bi, &bidxs_va)))) {
            return false;
        }
        host_descs[i * 6U + 0U] = dst_idx_va;
        host_descs[i * 6U + 1U] = dst_vals_va;
        host_descs[i * 6U + 2U] = src_va;
        host_descs[i * 6U + 3U] = bvals_va;
        host_descs[i * 6U + 4U] = bidxs_va;
        host_descs[i * 6U + 5U] = (uint64_t)n_bias;
    }

    enum {
        MF_TK_RING_SLOTS = 16U,
        MF_TK_GRAPH_SLOTS = 32U,
        MF_TK_GRAPH_SUBSLOTS = 8U,
        MF_TK_TOTAL_SLOTS = MF_TK_RING_SLOTS + MF_TK_GRAPH_SLOTS * MF_TK_GRAPH_SUBSLOTS,
        MF_TK_SLOT_U64 = 64U * 6U
    };
    static _Thread_local uint32_t tk_slot;
    static _Thread_local uint64_t tk_last_flush;
    static _Thread_local uint32_t tk_in_flight;
    uint32_t slot = 0U;
    uint64_t tk_va = 0ULL;
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    const bool capturing = mf_vk_graph_is_capturing();
    if (capturing) {
        const uint32_t sub = mf_vk_graph_capture_next_topk_subslot();
        if (sub >= MF_TK_GRAPH_SUBSLOTS) {
            return false;
        }
        slot = MF_TK_RING_SLOTS +
               (mf_vk_graph_capture_slot() % MF_TK_GRAPH_SLOTS) * MF_TK_GRAPH_SUBSLOTS + sub;
    } else {
        const uint64_t cur_flushes = mf_queue_flushes();
        if (cur_flushes != tk_last_flush) {
            tk_last_flush = cur_flushes;
            tk_in_flight = 0U;
        }
        if (tk_in_flight >= MF_TK_RING_SLOTS) {
            if (!mf_queue_flush()) return false;
            tk_last_flush = mf_queue_flushes();
            tk_in_flight = 0U;
        }
        slot = tk_slot;
    }
    const size_t slot_off = (size_t)slot * (size_t)MF_TK_SLOT_U64 * sizeof(uint64_t);
    static _Thread_local uint64_t * tk_ring_ptr;
    static _Thread_local uint64_t tk_ring_va;
    static _Thread_local uint64_t tk_ring_gen;
    const uint64_t cur_gen = mf_vk_direct_generation();
    if (!cur_gen) return false;
    if (tk_ring_gen != cur_gen || tk_ring_ptr == NULL) {
        if (capturing) return false;
        void * ring_host = NULL;
        uint64_t ring_va = 0ULL;
        const size_t ring_bytes = (size_t)MF_TK_TOTAL_SLOTS * (size_t)MF_TK_SLOT_U64 * sizeof(uint64_t);
        if (mf_vk_direct_alloc_host_cached(ring_bytes, &ring_host, &ring_va) != 0) {
            return false;
        }
        tk_ring_ptr = (uint64_t *)ring_host;
        tk_ring_va = ring_va;
        tk_ring_gen = cur_gen;
    }
    tk_va = tk_ring_va;
    memcpy((char *)tk_ring_ptr + slot_off, host_descs, (size_t)count * 6U * sizeof(uint64_t));
    if (!capturing) {
        tk_slot = (tk_slot + 1U) % MF_TK_RING_SLOTS;
        ++tk_in_flight;
    }
#else
    const uint64_t cur_flushes = mf_queue_flushes();
    if (cur_flushes != tk_last_flush) {
        tk_last_flush = cur_flushes;
        tk_in_flight = 0U;
    }
    if (tk_in_flight >= MF_TK_RING_SLOTS) {
        if (!mf_queue_flush()) return false;
        tk_last_flush = mf_queue_flushes();
        tk_in_flight = 0U;
    }
    slot = tk_slot;
    const size_t slot_off = (size_t)slot * (size_t)MF_TK_SLOT_U64 * sizeof(uint64_t);
    static _Thread_local uint64_t tk_ring[MF_TK_RING_SLOTS][MF_TK_SLOT_U64] __attribute__((aligned(64)));
    if (mf_kfd_bridge_register_host_range(tk_ring, sizeof(tk_ring), &tk_va) != 0) {
        return false;
    }
    memcpy(tk_ring[slot], host_descs, (size_t)count * 6U * sizeof(uint64_t));
    tk_slot = (tk_slot + 1U) % MF_TK_RING_SLOTS;
    ++tk_in_flight;
#endif

    mf_compute_top_k_request req = {0};
    req.src = tk_va + (uint64_t)slot_off;
    req.cols = cols;
    req.rows = count;
    req.k = k;
    req.flags = 2U;
    return mf_adapter_compute(MF_COMPUTE_REDUCE, &req, sizeof(req), NULL, 0);
}

static bool mf_argsort_supported(const struct ggml_tensor * node) {
    if (!node || node->op != GGML_OP_ARGSORT || !node->src[0]) {
        return false;
    }
    const struct ggml_tensor * a = node->src[0];
    if (node->type != GGML_TYPE_I32 || a->type != GGML_TYPE_F32) return false;
    const int32_t order = node->op_params[0];
    if (order != GGML_SORT_ORDER_ASC && order != GGML_SORT_ORDER_DESC) return false;
    if (a->ne[0] <= 0 || a->ne[0] > 2048 || node->ne[0] != a->ne[0] ||
        node->ne[1] != a->ne[1] || node->ne[2] != a->ne[2] || node->ne[3] != a->ne[3]) {
        return false;
    }
    const int64_t nrows = ggml_nrows(a);
    if (nrows <= 0 || nrows > UINT32_MAX) return false;
    if (a->ne[2] != 1 || a->ne[3] != 1) {
        if (!ggml_is_contiguous(a) || !ggml_is_contiguous(node)) return false;
    }
    return (size_t)a->nb[0] == sizeof(float) &&
           (size_t)a->nb[1] >= (size_t)a->ne[0] * sizeof(float) && (a->nb[1] & 3U) == 0U &&
           (size_t)node->nb[0] == sizeof(int32_t) &&
           (size_t)node->nb[1] >= (size_t)node->ne[0] * sizeof(int32_t) && (node->nb[1] & 3U) == 0U;
}

static bool mf_argsort_dispatch(struct ggml_tensor * node) {
    if (!mf_argsort_supported(node) || !node->data || !node->src[0]->data) return false;
    const struct ggml_tensor * a = node->src[0];
    const size_t dst_bytes = ggml_nbytes(node), src_bytes = ggml_nbytes(a);
    const uintptr_t pd = (uintptr_t)node->data, ps = (uintptr_t)a->data;
    if (!(pd + dst_bytes <= ps || ps + src_bytes <= pd)) return false;
    mf_compute_argsort_request req = {0};
    req.cols = (uint32_t)a->ne[0];
    req.rows = (uint32_t)ggml_nrows(a);
    req.order = (node->op_params[0] == GGML_SORT_ORDER_DESC) ? 1U : 0U;
    req.src_stride = a->nb[1];
    req.dst_stride = node->nb[1];
    if (!mf_tensor_address(node, &req.dst_idx) || !mf_tensor_address(a, &req.src)) return false;
    return mf_adapter_compute(MF_COMPUTE_REDUCE, &req, sizeof(req), NULL, 0);
}

bool mf_ops_supported(const struct ggml_tensor * node) {
    if (node == NULL) return false;
    switch (node->op) {
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return mf_meta_supported(node);
        case GGML_OP_SET_ROWS:
            return mf_kv_rows_supported(node);
        case GGML_OP_GET_ROWS:
            return mf_get_rows_supported(node);
        case GGML_OP_MUL_MAT:
            return mf_small_f32_matmul_supported(node);
#ifdef METAFLUX_GGML_BACKEND_VULKAN
        case GGML_OP_MUL_MAT_ID:
            return mf_mul_mat_id_supported(node);
#endif
        case GGML_OP_ARGMAX:
            return mf_argmax_supported(node);
        case GGML_OP_FILL:
            return mf_fill_supported(node);
        case GGML_OP_PAD:
            return mf_pad_supported(node);
        case GGML_OP_TOP_K:
            return mf_top_k_supported(node);
        case GGML_OP_ARGSORT:
            return mf_argsort_supported(node);
        case GGML_OP_ROPE: {
            uint32_t rows = 0, n_head = 0, n_dims = 0, n_tokens = 0;
            float freq_base = 0.0f, freq_scale = 0.0f, attn_factor = 0.0f;
            return mf_rope_shape(node, &rows, &n_head, &n_dims, &n_tokens, &freq_base, &freq_scale,
                                 &attn_factor, NULL, NULL, NULL);
        }
        case GGML_OP_GLU: {
            uint32_t elements = 0;
            return mf_glu_shape(node, &elements);
        }
        case GGML_OP_FLASH_ATTN_EXT: {
            uint32_t d = 0, n_kv = 0, n_head = 0, n_head_kv = 0, n_q = 0, mask_pass = 0;
            float scale = 0.0f;
            return mf_attn_shape(node, &d, &n_kv, &n_head, &n_head_kv, &n_q, &mask_pass, &scale);
        }
        default:
            return false;
    }
}

bool mf_ops_dispatch(struct ggml_tensor * node) {
    return mf_ops_dispatch_versioned(node, 0);
}

bool mf_ops_dispatch_versioned(struct ggml_tensor * node, uint64_t version) {
    if (node == NULL) return false;
    switch (node->op) {
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return mf_meta_dispatch(node);
        case GGML_OP_SET_ROWS:
            return mf_kv_rows_dispatch(node);
        case GGML_OP_GET_ROWS:
            return mf_get_rows_dispatch(node);
        case GGML_OP_MUL_MAT:
            return mf_small_f32_matmul_dispatch(node);
#ifdef METAFLUX_GGML_BACKEND_VULKAN
        case GGML_OP_MUL_MAT_ID:
            return mf_mul_mat_id_dispatch(node);
#endif
        case GGML_OP_ARGMAX:
            return mf_argmax_dispatch(node);
        case GGML_OP_FILL:
            return mf_fill_dispatch(node);
        case GGML_OP_PAD:
            return mf_pad_dispatch(node);
        case GGML_OP_TOP_K:
            return mf_top_k_dispatch(node);
        case GGML_OP_ARGSORT:
            return mf_argsort_dispatch(node);
        case GGML_OP_ROPE:
            return mf_rope_dispatch(node, version);
        case GGML_OP_GLU:
            return mf_glu_dispatch(node);
        case GGML_OP_FLASH_ATTN_EXT:
            return mf_attn_dispatch(node);
        default:
            return false;
    }
}

bool mf_ops_sample_fixed_f32(struct ggml_tensor * out_tokens, struct ggml_tensor * out_logprobs,
                             const struct ggml_tensor * probs, const struct ggml_tensor * seeds,
                             const struct ggml_tensor * positions, uint32_t stream_kind) {
    if (out_tokens == NULL || probs == NULL || seeds == NULL || positions == NULL ||
        out_tokens->data == NULL || probs->data == NULL || seeds->data == NULL ||
        positions->data == NULL) {
        return false;
    }
    if (probs->type != GGML_TYPE_F32 || out_tokens->type != GGML_TYPE_I32 ||
        seeds->type != GGML_TYPE_I64 || positions->type != GGML_TYPE_I32 ||
        (out_logprobs != NULL && (out_logprobs->data == NULL || out_logprobs->type != GGML_TYPE_F32))) {
        return false;
    }
    if (probs->ne[0] <= 0 || probs->ne[1] <= 0 || probs->ne[2] != 1 || probs->ne[3] != 1) {
        return false;
    }
    const uint32_t vocab = (uint32_t) probs->ne[0];
    const uint32_t rows = (uint32_t) probs->ne[1];
    if (out_tokens->ne[0] < (int64_t) rows || seeds->ne[0] < (int64_t) rows ||
        positions->ne[0] < (int64_t) rows ||
        (out_logprobs != NULL && out_logprobs->ne[0] < (int64_t) rows)) {
        return false;
    }
    uint64_t out_tok_va = 0, out_lp_va = 0, probs_va = 0, seeds_va = 0, pos_va = 0;
    if (!mf_tensor_address(out_tokens, &out_tok_va) || !mf_tensor_address(probs, &probs_va) ||
        !mf_tensor_address(seeds, &seeds_va) || !mf_tensor_address(positions, &pos_va) ||
        (out_logprobs != NULL && !mf_tensor_address(out_logprobs, &out_lp_va))) {
        return false;
    }
    const uint64_t probs_stride = (uint64_t) probs->nb[1];
    return mf_compute_sample_fixed_f32(out_tok_va, out_lp_va, probs_va, seeds_va, pos_va,
                                       probs_stride, vocab, rows, stream_kind);
}

bool mf_ops_rejection_sample_f32(struct ggml_tensor * out_tokens,
                                 struct ggml_tensor * out_accepted,
                                 const struct ggml_tensor * target_probs,
                                 const struct ggml_tensor * draft_probs,
                                 const struct ggml_tensor * draft_tokens,
                                 const struct ggml_tensor * seeds,
                                 const struct ggml_tensor * positions) {
    if (out_tokens == NULL || out_accepted == NULL || target_probs == NULL || draft_probs == NULL ||
        draft_tokens == NULL || seeds == NULL || positions == NULL || out_tokens->data == NULL ||
        out_accepted->data == NULL || target_probs->data == NULL || draft_probs->data == NULL ||
        draft_tokens->data == NULL || seeds->data == NULL || positions->data == NULL) {
        return false;
    }
    if (target_probs->type != GGML_TYPE_F32 || draft_probs->type != GGML_TYPE_F32 ||
        out_tokens->type != GGML_TYPE_I32 || out_accepted->type != GGML_TYPE_I32 ||
        draft_tokens->type != GGML_TYPE_I32 || seeds->type != GGML_TYPE_I64 ||
        positions->type != GGML_TYPE_I32) {
        return false;
    }
    if (target_probs->ne[0] <= 0 || target_probs->ne[1] <= 0 ||
        target_probs->ne[0] != draft_probs->ne[0] || target_probs->ne[1] != draft_probs->ne[1] ||
        target_probs->nb[1] != draft_probs->nb[1]) {
        return false;
    }
    const uint32_t vocab = (uint32_t) target_probs->ne[0];
    const uint32_t rows = (uint32_t) target_probs->ne[1];
    uint64_t out_tok_va = 0, out_acc_va = 0, tp_va = 0, dp_va = 0, dt_va = 0, seeds_va = 0, pos_va = 0;
    if (!mf_tensor_address(out_tokens, &out_tok_va) ||
        !mf_tensor_address(out_accepted, &out_acc_va) ||
        !mf_tensor_address(target_probs, &tp_va) || !mf_tensor_address(draft_probs, &dp_va) ||
        !mf_tensor_address(draft_tokens, &dt_va) || !mf_tensor_address(seeds, &seeds_va) ||
        !mf_tensor_address(positions, &pos_va)) {
        return false;
    }
    return mf_compute_rejection_sample_f32(out_tok_va, out_acc_va, tp_va, dp_va, dt_va, seeds_va,
                                           pos_va, (uint64_t) target_probs->nb[1], vocab, rows);
}
