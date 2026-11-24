/* Parity test for the MetaFlux ggml backend.
 *
 * It loads the module the way the client does (dlopen, then ggml_backend_init),
 * takes the device it registers, allocates tensors in this backend's buffer type
 * and computes a small graph through the client's own ggml API. The result is
 * compared against the arithmetic the same operators document, written out here
 * independently, so a passing run means the device produced the values rather
 * than that the call returned success.
 */

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef ggml_backend_reg_t (*backend_init_fn)(void);

static float pattern(uint32_t i) {
    /* A deterministic, sign-changing pattern with a nonzero mean, so a wrong
     * reduction order or a dropped row shows up in the comparison. */
    return 0.5f * sinf(0.37f * (float) i) + 0.25f * cosf(0.11f * (float) i) - 0.05f;
}

static float reference_rms_norm(uint32_t i, const float * x, uint32_t hidden,
                                uint32_t rows, float eps) {
    const uint32_t row = i / hidden;
    const uint32_t column = i % hidden;
    float sum = 0.0f;
    for (uint32_t c = 0; c < hidden; ++c) {
        const float value = x[row * hidden + c];
        sum += value * value;
    }
    const float scale = 1.0f / sqrtf(sum / (float) hidden + eps);
    return x[row * hidden + column] * scale;
}

/* Masked cache slots may contain arbitrary prior data. They must contribute
 * neither scores nor values, including when the whole query row is masked. */
static bool attention_mask_parity(ggml_backend_t backend, ggml_backend_buffer_type_t buft, int nk) {
    const int d = 128, nq = 8, heads = 2;
    struct ggml_init_params params = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), NULL, true};
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, nq, heads);
    struct ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, nk, 1);
    struct ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, nk, 1);
    struct ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nk, 16);
    struct ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / sqrtf((float)d), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buffer || !ggml_backend_supports_op(backend, out)) return false;
    memset(q->data, 0, ggml_nbytes(q));
    _Float16 * keys = k->data, * values = v->data, * masks = mask->data;
    bool ok = true;
    for (int poison = 0; poison < 3; ++poison) {
        for (int i = 0; i < nk * d; ++i) {
            keys[i] = poison == 1 && i >= 2 * d ? (_Float16)NAN : 0;
            values[i] = poison == 2 ? (i < nk * d / 2 ? 1 : 1.0f / 1024.0f)
                : i < d ? 1 : i < 2 * d ? 3 : (poison == 1 ? (_Float16)INFINITY : 0);
        }
        for (int row = 0; row < 16; ++row)
            for (int col = 0; col < nk; ++col)
                masks[row * nk + col] = row > 0 && (poison == 2 || col < 2) ? 0 : -INFINITY;
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) { ok = false; break; }
        for (int row = 0; row < nq; ++row)
            for (int head = 0; head < heads; ++head)
                for (int col = 0; col < d; ++col) {
                    float got;
                    ggml_backend_tensor_get(out, &got, (size_t)row * out->nb[2] + (size_t)head * out->nb[1] + col * sizeof(float), sizeof(float));
                    float want = row == 0 ? 0 : poison == 2 ? 0.50048828125f : 2;
                    if (!isfinite(got) || fabsf(got - want) > 1e-5f) ok = false;
                }
        printf("backend_parity: masked attention (%s cache) %s\n", poison == 2 ? "FP32 accumulation" : poison ? "NaN/Inf" : "finite", ok ? "PASS" : "FAIL");
    }
    ggml_backend_buffer_free(buffer); ggml_free(ctx);
    return ok;
}

/* A microbatch with no requested logits can leave zero-row residual nodes.
 * They are no-ops even without storage, and must not stop later live nodes. */
static bool empty_graph_parity(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    struct ggml_init_params params = {
        ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2, NULL, true,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    struct ggml_tensor * empty = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3584, 0);
    struct ggml_tensor * empty_add = ggml_add(ctx, empty, empty);
    struct ggml_tensor * empty_mul = ggml_mul(ctx, empty, empty);
    struct ggml_cgraph * empty_graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(empty_graph, empty_add);
    ggml_build_forward_expand(empty_graph, empty_mul);
    bool ok = ggml_is_empty(empty_add) && empty_add->data == NULL &&
              ggml_backend_graph_compute(backend, empty_graph) == GGML_STATUS_SUCCESS;
    if (!ok) {
        printf("backend_parity: empty graph without storage FAIL\n");
        ggml_free(ctx);
        return false;
    }

    struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    struct ggml_tensor * sum = ggml_add(ctx, a, b);
    struct ggml_cgraph * mixed = ggml_new_graph(ctx);
    ggml_build_forward_expand(mixed, empty_add);
    ggml_build_forward_expand(mixed, sum);
    ggml_build_forward_expand(mixed, empty_mul);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buffer) { ggml_free(ctx); return false; }
    const float av[] = {1, -2, 3, -4}, bv[] = {4, 3, -2, -1};
    float got[4], unchanged[4];
    ggml_backend_tensor_set(a, av, 0, sizeof(av));
    ggml_backend_tensor_set(b, bv, 0, sizeof(bv));
    for (int repeat = 0; repeat < 2 && ok; ++repeat) {
        ok = ggml_backend_graph_compute(backend, mixed) == GGML_STATUS_SUCCESS;
        if (!ok) break;
        ggml_backend_tensor_get(sum, got, 0, sizeof(got));
        for (int i = 0; i < 4; ++i) ok = ok && got[i] == av[i] + bv[i];
        ggml_backend_tensor_get(a, unchanged, 0, sizeof(unchanged));
        ok = ok && memcmp(unchanged, av, sizeof(av)) == 0;
        ggml_backend_tensor_get(b, unchanged, 0, sizeof(unchanged));
        ok = ok && memcmp(unchanged, bv, sizeof(bv)) == 0;
    }
    printf("backend_parity: empty and mixed graph replay %s\n", ok ? "PASS" : "FAIL");
    ggml_backend_buffer_free(buffer); ggml_free(ctx);
    return ok;
}

static void mf_ref_quantize_q8_0(const float * src, uint8_t * dst, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const float * x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float a = fabsf(x[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        _Float16 dh = (_Float16) d;
        uint8_t * blk = dst + (size_t) b * 34U;
        memcpy(blk, &dh, 2);
        for (int i = 0; i < 32; ++i) {
            int q = (int) lroundf(x[i] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            ((int8_t *)(blk + 2))[i] = (int8_t) q;
        }
    }
}

static void mf_ref_dequantize_q8_0(const uint8_t * src, float * dst, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t * blk = src + (size_t) b * 34U;
        _Float16 dh;
        memcpy(&dh, blk, 2);
        const float d = (float) dh;
        for (int i = 0; i < 32; ++i) {
            dst[b * 32 + i] = (float) ((const int8_t *)(blk + 2))[i] * d;
        }
    }
}

static bool q8_0_kv_attention_parity(ggml_backend_t backend, ggml_backend_buffer_type_t buft,
                                     int nq, int nk, const char * label) {
    const int d = 128, heads = 4, kv_heads = 2;
    const float scale = 1.0f / sqrtf((float) d);
    struct ggml_init_params params = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), NULL, true};
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, nq, heads);
    struct ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, d, nk, kv_heads);
    struct ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0, d, nk, kv_heads);
    struct ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nk, nq);
    struct ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buffer || !ggml_backend_supports_op(backend, out)) {
        printf("backend_parity: q8_0 attn (%s) UNSUPPORTED\n", label);
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return false;
    }

    float * q_host = (float *) malloc((size_t) d * (size_t) nq * (size_t) heads * sizeof(float));
    float * k_f32 = (float *) malloc((size_t) d * (size_t) nk * (size_t) kv_heads * sizeof(float));
    float * v_f32 = (float *) malloc((size_t) d * (size_t) nk * (size_t) kv_heads * sizeof(float));
    float * k_deq = (float *) malloc((size_t) d * (size_t) nk * (size_t) kv_heads * sizeof(float));
    float * v_deq = (float *) malloc((size_t) d * (size_t) nk * (size_t) kv_heads * sizeof(float));
    uint8_t * k_q8 = (uint8_t *) malloc(ggml_nbytes(k));
    uint8_t * v_q8 = (uint8_t *) malloc(ggml_nbytes(v));
    _Float16 * m_host = (_Float16 *) malloc((size_t) nk * (size_t) nq * sizeof(_Float16));
    for (int i = 0; i < d * nq * heads; ++i) q_host[i] = pattern((uint32_t) i);
    for (int i = 0; i < d * nk * kv_heads; ++i) {
        k_f32[i] = 0.6f * sinf(0.19f * (float) i) - 0.1f;
        v_f32[i] = 0.5f * cosf(0.23f * (float) i) + 0.15f;
    }
    mf_ref_quantize_q8_0(k_f32, k_q8, d * nk * kv_heads);
    mf_ref_quantize_q8_0(v_f32, v_q8, d * nk * kv_heads);
    mf_ref_dequantize_q8_0(k_q8, k_deq, d * nk * kv_heads);
    mf_ref_dequantize_q8_0(v_q8, v_deq, d * nk * kv_heads);
    for (int r = 0; r < nq; ++r) {
        for (int c = 0; c < nk; ++c) {
            m_host[r * nk + c] = (c <= (nk - nq + r)) ? (_Float16) 0.0f : (_Float16) (-INFINITY);
        }
    }
    ggml_backend_tensor_set(q, q_host, 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, k_q8, 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, v_q8, 0, ggml_nbytes(v));
    ggml_backend_tensor_set(mask, m_host, 0, ggml_nbytes(mask));

    bool ok = (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    float worst = 0.0f;
    if (ok) {
        const int group = heads / kv_heads;
        for (int t = 0; t < nq && ok; ++t) {
            for (int h = 0; h < heads && ok; ++h) {
                const int kvh = h / group;
                const float * qr = q_host + ((size_t) h * (size_t) nq + (size_t) t) * (size_t) d;
                float m_max = -INFINITY;
                for (int kv = 0; kv < nk; ++kv) {
                    if ((float) m_host[t * nk + kv] == -INFINITY) continue;
                    const float * kr = k_deq + ((size_t) kvh * (size_t) nk + (size_t) kv) * (size_t) d;
                    float s = 0.0f;
                    for (int i = 0; i < d; ++i) s += qr[i] * kr[i];
                    s = s * scale + (float) m_host[t * nk + kv];
                    if (s > m_max) m_max = s;
                }
                float lsum = 0.0f;
                float acc[128] = {0};
                for (int kv = 0; kv < nk; ++kv) {
                    if ((float) m_host[t * nk + kv] == -INFINITY) continue;
                    const float * kr = k_deq + ((size_t) kvh * (size_t) nk + (size_t) kv) * (size_t) d;
                    const float * vr = v_deq + ((size_t) kvh * (size_t) nk + (size_t) kv) * (size_t) d;
                    float s = 0.0f;
                    for (int i = 0; i < d; ++i) s += qr[i] * kr[i];
                    const float p = expf(s * scale + (float) m_host[t * nk + kv] - m_max);
                    lsum += p;
                    for (int i = 0; i < d; ++i) acc[i] += p * vr[i];
                }
                float got_row[128];
                ggml_backend_tensor_get(out, got_row, (size_t) t * out->nb[2] + (size_t) h * out->nb[1], sizeof(got_row));
                for (int i = 0; i < d; ++i) {
                    const float want = (lsum == 0.0f) ? 0.0f : (acc[i] / lsum);
                    const float err = fabsf(got_row[i] - want);
                    if (!isfinite(got_row[i]) || err > 2e-3f) ok = false;
                    if (err > worst) worst = err;
                }
            }
        }
    }
    printf("backend_parity: q8_0 attn (%s, nq=%d nk=%d) worst=%.4g %s\n",
           label, nq, nk, (double) worst, ok ? "PASS" : "FAIL");
    free(q_host); free(k_f32); free(v_f32); free(k_deq); free(v_deq); free(k_q8); free(v_q8); free(m_host);
    ggml_backend_buffer_free(buffer); ggml_free(ctx);
    return ok;
}

static void mf_ref_quantize_q4_0(const float * src, uint8_t * dst, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const float * x = src + b * 32;
        float amax = 0.0f;
        float vmax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float v = fabsf(x[i]);
            if (v > amax) {
                amax = v;
                vmax = x[i];
            }
        }
        const float d = vmax / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        const _Float16 dh = (_Float16) d;
        uint8_t * out = dst + (size_t) b * 18U;
        memcpy(out, &dh, 2);
        for (int j = 0; j < 16; ++j) {
            int x0 = (int) (x[j] * id + 8.5f);
            int x1 = (int) (x[j + 16] * id + 8.5f);
            if (x0 < 0) x0 = 0;
            if (x0 > 15) x0 = 15;
            if (x1 < 0) x1 = 0;
            if (x1 > 15) x1 = 15;
            out[2 + j] = (uint8_t) (x0 | (x1 << 4));
        }
    }
}

static void mf_ref_dequantize_q4_0(const uint8_t * src, float * dst, int n) {
    for (int b = 0; b < n / 32; ++b) {
        const uint8_t * in = src + (size_t) b * 18U;
        _Float16 dh = 0;
        memcpy(&dh, in, 2);
        const float d = (float) dh;
        for (int j = 0; j < 16; ++j) {
            const int q0 = (int) (in[2 + j] & 0x0FU) - 8;
            const int q1 = (int) (in[2 + j] >> 4) - 8;
            dst[b * 32 + j] = d * (float) q0;
            dst[b * 32 + j + 16] = d * (float) q1;
        }
    }
}

static bool q4_0_kv_attention_parity(ggml_backend_t backend, ggml_backend_buffer_type_t buft,
                                     int nq, int nk, const char * label) {
    const int d = 128, heads = 4, kv_heads = 2;
    const float scale = 1.0f / sqrtf((float) d);
    struct ggml_init_params params = {ggml_tensor_overhead() * 32 + ggml_graph_overhead(), NULL, true};
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, nq, heads, 1);
    struct ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, d, nk, kv_heads, 1);
    struct ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, d, nk, kv_heads, 1);
    struct ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nk, nq, 1, 1);
    struct ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buffer || !ggml_backend_supports_op(backend, out)) {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return false;
    }
    float * q_host = malloc((size_t) d * (size_t) nq * (size_t) heads * sizeof(float));
    float * k_f32 = malloc((size_t) d * (size_t) nk * (size_t) kv_heads * sizeof(float));
    float * v_f32 = malloc((size_t) d * (size_t) nk * (size_t) kv_heads * sizeof(float));
    float * k_deq = malloc((size_t) d * (size_t) nk * (size_t) kv_heads * sizeof(float));
    float * v_deq = malloc((size_t) d * (size_t) nk * (size_t) kv_heads * sizeof(float));
    uint8_t * k_q4 = malloc(ggml_nbytes(k));
    uint8_t * v_q4 = malloc(ggml_nbytes(v));
    _Float16 * m_host = malloc((size_t) nk * (size_t) nq * sizeof(_Float16));
    for (int i = 0; i < d * nq * heads; ++i) q_host[i] = pattern((uint32_t) i);
    for (int i = 0; i < d * nk * kv_heads; ++i) {
        k_f32[i] = 0.6f * sinf(0.19f * (float) i) - 0.1f;
        v_f32[i] = 0.5f * cosf(0.23f * (float) i) + 0.15f;
    }
    mf_ref_quantize_q4_0(k_f32, k_q4, d * nk * kv_heads);
    mf_ref_quantize_q4_0(v_f32, v_q4, d * nk * kv_heads);
    mf_ref_dequantize_q4_0(k_q4, k_deq, d * nk * kv_heads);
    mf_ref_dequantize_q4_0(v_q4, v_deq, d * nk * kv_heads);
    for (int r = 0; r < nq; ++r) {
        for (int c = 0; c < nk; ++c) {
            m_host[r * nk + c] = (c <= (nk - nq + r)) ? (_Float16) 0.0f : (_Float16) (-INFINITY);
        }
    }
    ggml_backend_tensor_set(q, q_host, 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, k_q4, 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, v_q4, 0, ggml_nbytes(v));
    ggml_backend_tensor_set(mask, m_host, 0, ggml_nbytes(mask));

    bool ok = (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    float worst = 0.0f;
    if (ok) {
        const int group = heads / kv_heads;
        for (int t = 0; t < nq && ok; ++t) {
            for (int h = 0; h < heads && ok; ++h) {
                const int kvh = h / group;
                const float * qr = q_host + ((size_t) h * (size_t) nq + (size_t) t) * (size_t) d;
                float m_max = -INFINITY;
                for (int kv = 0; kv < nk; ++kv) {
                    if ((float) m_host[t * nk + kv] == -INFINITY) continue;
                    const float * kr = k_deq + ((size_t) kvh * (size_t) nk + (size_t) kv) * (size_t) d;
                    float s = 0.0f;
                    for (int i = 0; i < d; ++i) s += qr[i] * kr[i];
                    s = s * scale + (float) m_host[t * nk + kv];
                    if (s > m_max) m_max = s;
                }
                float lsum = 0.0f;
                float acc[128] = {0};
                for (int kv = 0; kv < nk; ++kv) {
                    if ((float) m_host[t * nk + kv] == -INFINITY) continue;
                    const float * kr = k_deq + ((size_t) kvh * (size_t) nk + (size_t) kv) * (size_t) d;
                    const float * vr = v_deq + ((size_t) kvh * (size_t) nk + (size_t) kv) * (size_t) d;
                    float s = 0.0f;
                    for (int i = 0; i < d; ++i) s += qr[i] * kr[i];
                    const float p = expf(s * scale + (float) m_host[t * nk + kv] - m_max);
                    lsum += p;
                    for (int i = 0; i < d; ++i) acc[i] += p * vr[i];
                }
                float got_row[128];
                ggml_backend_tensor_get(out, got_row, (size_t) t * out->nb[2] + (size_t) h * out->nb[1], sizeof(got_row));
                for (int i = 0; i < d; ++i) {
                    const float want = (lsum == 0.0f) ? 0.0f : (acc[i] / lsum);
                    const float err = fabsf(got_row[i] - want);
                    if (!isfinite(got_row[i]) || err > 2e-3f) ok = false;
                    if (err > worst) worst = err;
                }
            }
        }
    }
    printf("backend_parity: q4_0 attn (%s, nq=%d nk=%d) worst=%.4g %s\n",
           label, nq, nk, (double) worst, ok ? "PASS" : "FAIL");
    free(q_host); free(k_f32); free(v_f32); free(k_deq); free(v_deq); free(k_q4); free(v_q4); free(m_host);
    ggml_backend_buffer_free(buffer); ggml_free(ctx);
    return ok;
}

static bool argmax_parity(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    const int cols = 4096 + 17;
    const int rows = 5;
    struct ggml_init_params params = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), NULL, true};
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
    struct ggml_tensor * out = ggml_argmax(ctx, a);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buffer || !ggml_backend_supports_op(backend, out)) {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return false;
    }
    float * host = malloc((size_t) cols * (size_t) rows * sizeof(float));
    int32_t want[5] = {0};
    for (int r = 0; r < rows; ++r) {
        float * row = host + (size_t) r * (size_t) cols;
        for (int c = 0; c < cols; ++c) {
            row[c] = -10.0f + 0.001f * sinf(0.13f * (float) (r * cols + c));
        }
    }
    /* Row 0: peak in scalar tail. */
    host[0 * cols + (cols - 1)] = 3.5f;
    want[0] = cols - 1;
    /* Row 1: exact tie — smallest index must win. */
    host[1 * cols + 137] = 7.25f;
    host[1 * cols + 2901] = 7.25f;
    want[1] = 137;
    /* Row 2: all negative values, peak at index 0. */
    host[2 * cols + 0] = -0.25f;
    want[2] = 0;
    /* Row 3: peak in middle across waves. */
    host[3 * cols + 3333] = 42.0f;
    want[3] = 3333;
    /* Row 4: tie across lane boundaries within same wave. */
    host[4 * cols + 512] = 1.5f;
    host[4 * cols + 515] = 1.5f;
    want[4] = 512;

    ggml_backend_tensor_set(a, host, 0, ggml_nbytes(a));
    bool ok = (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    int32_t got[5] = {-1, -1, -1, -1, -1};
    if (ok) {
        ggml_backend_tensor_get(out, got, 0, sizeof(got));
        for (int r = 0; r < rows; ++r) {
            if (got[r] != want[r]) ok = false;
        }
    }
    printf("backend_parity: argmax (rows=%d cols=%d) %s\n", rows, cols, ok ? "PASS" : "FAIL");
    free(host);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

static bool gqa7_dec_wmma_parity(ggml_backend_t backend, ggml_backend_buffer_type_t buft,
                                 enum ggml_type kv_type, int nq, int nk, const char * label) {
    const int d = 128, heads = 14, kv_heads = 2; /* group = 7 -> dec_wmma + split-kv */
    const float scale = 1.0f / sqrtf((float) d);
    struct ggml_init_params params = {ggml_tensor_overhead() * 32 + ggml_graph_overhead(), NULL, true};
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, nq, heads, 1);
    struct ggml_tensor * k = ggml_new_tensor_4d(ctx, kv_type, d, nk, kv_heads, 1);
    struct ggml_tensor * v = ggml_new_tensor_4d(ctx, kv_type, d, nk, kv_heads, 1);
    struct ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, nk, nq, 1, 1);
    struct ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buffer || !ggml_backend_supports_op(backend, out)) {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return false;
    }
    const size_t n_kv_elems = (size_t) d * (size_t) nk * (size_t) kv_heads;
    float * q_host = malloc((size_t) d * (size_t) nq * (size_t) heads * sizeof(float));
    float * k_f32 = malloc(n_kv_elems * sizeof(float));
    float * v_f32 = malloc(n_kv_elems * sizeof(float));
    float * k_deq = malloc(n_kv_elems * sizeof(float));
    float * v_deq = malloc(n_kv_elems * sizeof(float));
    void * k_raw = malloc(ggml_nbytes(k));
    void * v_raw = malloc(ggml_nbytes(v));
    _Float16 * m_host = malloc((size_t) nk * (size_t) nq * sizeof(_Float16));
    for (int i = 0; i < d * nq * heads; ++i) q_host[i] = pattern((uint32_t) i);
    for (size_t i = 0; i < n_kv_elems; ++i) {
        k_f32[i] = 0.6f * sinf(0.19f * (float) i) - 0.1f;
        v_f32[i] = 0.5f * cosf(0.23f * (float) i) + 0.15f;
    }
    if (kv_type == GGML_TYPE_Q8_0) {
        mf_ref_quantize_q8_0(k_f32, (uint8_t *) k_raw, (int) n_kv_elems);
        mf_ref_quantize_q8_0(v_f32, (uint8_t *) v_raw, (int) n_kv_elems);
        mf_ref_dequantize_q8_0((const uint8_t *) k_raw, k_deq, (int) n_kv_elems);
        mf_ref_dequantize_q8_0((const uint8_t *) v_raw, v_deq, (int) n_kv_elems);
    } else if (kv_type == GGML_TYPE_Q4_0) {
        mf_ref_quantize_q4_0(k_f32, (uint8_t *) k_raw, (int) n_kv_elems);
        mf_ref_quantize_q4_0(v_f32, (uint8_t *) v_raw, (int) n_kv_elems);
        mf_ref_dequantize_q4_0((const uint8_t *) k_raw, k_deq, (int) n_kv_elems);
        mf_ref_dequantize_q4_0((const uint8_t *) v_raw, v_deq, (int) n_kv_elems);
    } else {
        _Float16 * kh = (_Float16 *) k_raw;
        _Float16 * vh = (_Float16 *) v_raw;
        for (size_t i = 0; i < n_kv_elems; ++i) {
            kh[i] = (_Float16) k_f32[i];
            vh[i] = (_Float16) v_f32[i];
            k_deq[i] = (float) kh[i];
            v_deq[i] = (float) vh[i];
        }
    }
    /* Sparse unified-KV style mask: each slot owns a disjoint window with >128 -inf prefix/suffix. */
    for (int r = 0; r < nq; ++r) {
        const int win_start = (r * 256) % (nk > 256 ? nk - 128 : 1);
        const int win_end = win_start + 173;
        for (int c = 0; c < nk; ++c) {
            m_host[r * nk + c] = (c >= win_start && c < win_end) ? (_Float16) 0.0f : (_Float16) (-INFINITY);
        }
    }
    ggml_backend_tensor_set(q, q_host, 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, k_raw, 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, v_raw, 0, ggml_nbytes(v));
    ggml_backend_tensor_set(mask, m_host, 0, ggml_nbytes(mask));

    bool ok = (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    float worst = 0.0f;
    if (ok) {
        const int group = heads / kv_heads;
        for (int t = 0; t < nq && ok; ++t) {
            for (int h = 0; h < heads && ok; ++h) {
                const int kvh = h / group;
                const float * qr = q_host + ((size_t) h * (size_t) nq + (size_t) t) * (size_t) d;
                float m_max = -INFINITY;
                for (int kv = 0; kv < nk; ++kv) {
                    if ((float) m_host[t * nk + kv] == -INFINITY) continue;
                    const float * kr = k_deq + ((size_t) kvh * (size_t) nk + (size_t) kv) * (size_t) d;
                    float s = 0.0f;
                    for (int i = 0; i < d; ++i) s += qr[i] * kr[i];
                    s = s * scale + (float) m_host[t * nk + kv];
                    if (s > m_max) m_max = s;
                }
                float lsum = 0.0f;
                float acc[128] = {0};
                for (int kv = 0; kv < nk; ++kv) {
                    if ((float) m_host[t * nk + kv] == -INFINITY) continue;
                    const float * kr = k_deq + ((size_t) kvh * (size_t) nk + (size_t) kv) * (size_t) d;
                    const float * vr = v_deq + ((size_t) kvh * (size_t) nk + (size_t) kv) * (size_t) d;
                    float s = 0.0f;
                    for (int i = 0; i < d; ++i) s += qr[i] * kr[i];
                    const float p = expf(s * scale + (float) m_host[t * nk + kv] - m_max);
                    lsum += p;
                    for (int i = 0; i < d; ++i) acc[i] += p * vr[i];
                }
                float got_row[128];
                ggml_backend_tensor_get(out, got_row, (size_t) t * out->nb[2] + (size_t) h * out->nb[1], sizeof(got_row));
                for (int i = 0; i < d; ++i) {
                    const float want = (lsum == 0.0f) ? 0.0f : (acc[i] / lsum);
                    const float err = fabsf(got_row[i] - want);
                    if (!isfinite(got_row[i]) || err > 2e-3f) ok = false;
                    if (err > worst) worst = err;
                }
            }
        }
    }
    printf("backend_parity: gqa7 dec-wmma (%s, nq=%d nk=%d) worst=%.4g %s\n",
           label, nq, nk, (double) worst, ok ? "PASS" : "FAIL");
    free(q_host); free(k_f32); free(v_f32); free(k_deq); free(v_deq); free(k_raw); free(v_raw); free(m_host);
    ggml_backend_buffer_free(buffer); ggml_free(ctx);
    return ok;
}

static bool large_transfer_parity(ggml_backend_buffer_type_t buft) {
    /* Verify parallel (>= 2 MiB) host<->device tensor transfer with non-multiple-of-64 tail. */
    const size_t nbytes = (4U * 1024U * 1024U) + 137U;
    struct ggml_init_params params = { ggml_tensor_overhead() * 4, NULL, true };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    struct ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) nbytes);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    uint8_t * src = (uint8_t *) malloc(nbytes);
    uint8_t * dst = (uint8_t *) malloc(nbytes);
    bool ok = buffer && src && dst;
    if (ok) {
        for (size_t i = 0; i < nbytes; ++i) {
            src[i] = (uint8_t) ((i * 131U + (i >> 11) * 17U + 7U) & 0xFFU);
        }
        memset(dst, 0, nbytes);
        ggml_backend_tensor_set(t, src, 0, nbytes);
        ggml_backend_tensor_get(t, dst, 0, nbytes);
        ok = (memcmp(src, dst, nbytes) == 0);
    }
    printf("backend_parity: large parallel transfer (%zu bytes) %s\n", nbytes, ok ? "PASS" : "FAIL");
    free(src); free(dst);
    if (buffer) ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: backend_parity <libggml-metaflux.so>\n");
        return 2;
    }
    void * module = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (module == NULL) {
        fprintf(stderr, "backend_parity: cannot load %s: %s\n", argv[1], dlerror());
        return 1;
    }
    backend_init_fn init = (backend_init_fn) dlsym(module, "ggml_backend_init");
    if (init == NULL) {
        fprintf(stderr, "backend_parity: the module exports no ggml_backend_init\n");
        return 1;
    }
    ggml_backend_reg_t reg = init();
    if (reg == NULL || ggml_backend_reg_dev_count(reg) < 1) {
        fprintf(stderr, "backend_parity: the module registered no device\n");
        return 1;
    }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    ggml_backend_t backend = ggml_backend_dev_init(dev, NULL);
    if (backend == NULL || buft == NULL) {
        fprintf(stderr, "backend_parity: the device did not provide a backend and a buffer type\n");
        return 1;
    }
    printf("backend_parity: device %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));

    const uint32_t hidden = 256;
    const uint32_t rows = 8;
    const uint32_t elements = hidden * rows;
    const float eps = 1e-5f;

    struct ggml_init_params params = {
        /* .mem_size   */ ggml_tensor_overhead() * 64 + ggml_graph_overhead(),
        /* .mem_buffer */ NULL,
        /* .no_alloc   */ true,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == NULL) {
        fprintf(stderr, "backend_parity: no context\n");
        return 1;
    }

    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, rows);
    struct ggml_tensor * scale = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, rows);
    struct ggml_tensor * norm = ggml_rms_norm(ctx, x, eps);
    struct ggml_tensor * scaled = ggml_mul(ctx, norm, scale);
    struct ggml_tensor * shifted = ggml_add(ctx, scaled, scale);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, shifted);

    if (!ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)) {
        fprintf(stderr, "backend_parity: the buffer type refused the context tensors\n");
        return 1;
    }

    float * x_data = malloc(elements * sizeof(float));
    float * scale_data = malloc(elements * sizeof(float));
    for (uint32_t i = 0; i < elements; ++i) {
        x_data[i] = pattern(i);
        scale_data[i] = 1.0f + 0.125f * sinf(0.05f * (float) i);
    }
    ggml_backend_tensor_set(x, x_data, 0, elements * sizeof(float));
    ggml_backend_tensor_set(scale, scale_data, 0, elements * sizeof(float));

    /* The client hands this backend only nodes its supports_op accepted. */
    if (!ggml_backend_supports_op(backend, norm) || !ggml_backend_supports_op(backend, scaled) ||
        !ggml_backend_supports_op(backend, shifted)) {
        fprintf(stderr, "backend_parity: the backend does not claim the graph it is given\n");
        return 1;
    }
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "backend_parity: the graph did not compute\n");
        return 1;
    }

    /* The reference rearranges the same arithmetic; only the norm node can
     * differ, because the device may reduce the row in another order. Both an
     * absolute and a relative bound are reported, because a value that lands
     * near zero through cancellation says nothing about the reduction. */
    float worst_abs = 0.0f;
    float worst_rel = 0.0f;
    float worst_abs_want = 0.0f;
    float worst_abs_got = 0.0f;
    for (uint32_t i = 0; i < elements; ++i) {
        const float want = reference_rms_norm(i, x_data, hidden, rows, eps) * scale_data[i] +
                           scale_data[i];
        float got = 0.0f;
        ggml_backend_tensor_get(shifted, &got, i * sizeof(float), sizeof(float));
        if (!isfinite(got) || !isfinite(want)) {
            fprintf(stderr, "backend_parity: non-finite arithmetic at element %u\n", i);
            return 1;
        }
        const float diff = fabsf(got - want);
        if (diff > worst_abs) {
            worst_abs = diff;
            worst_abs_want = want;
            worst_abs_got = got;
        }
        const float rel = (fabsf(want) > 1.0f) ? diff / fabsf(want) : diff;
        if (rel > worst_rel) {
            worst_rel = rel;
        }
    }

    /* The device's own scale for the first row, recovered from its norm output,
     * separates a different reduction order from different arithmetic. */
    float device_norm = 0.0f;
    ggml_backend_tensor_get(norm, &device_norm, 0, sizeof(float));
    const float device_scale = (x_data[0] != 0.0f) ? device_norm / x_data[0] : 0.0f;
    float row_sum = 0.0f;
    for (uint32_t c = 0; c < hidden; ++c) {
        row_sum += x_data[c] * x_data[c];
    }
    const float host_scale = 1.0f / sqrtf(row_sum / (float) hidden + eps);

    printf("backend_parity: %u elements, worst absolute %.4g (want %.6g got %.6g), "
           "worst relative %.4g\n",
           elements, (double) worst_abs, (double) worst_abs_want, (double) worst_abs_got,
           (double) worst_rel);
    printf("backend_parity: row 0 scale device %.9g host %.9g (relative %.3g)\n", (double) device_scale,
           (double) host_scale, (double) (fabsf(device_scale - host_scale) / host_scale));
    const int ok = worst_abs < 1e-5f && attention_mask_parity(backend, buft, 512) &&
                   attention_mask_parity(backend, buft, 2048) && attention_mask_parity(backend, buft, 2050) &&
                   q8_0_kv_attention_parity(backend, buft, 8, 64, "gqa128") &&
                   q8_0_kv_attention_parity(backend, buft, 1, 320, "split-kv") &&
                   q8_0_kv_attention_parity(backend, buft, 32, 64, "wmma-prefill") &&
                   q4_0_kv_attention_parity(backend, buft, 8, 64, "gqa128") &&
                   q4_0_kv_attention_parity(backend, buft, 1, 320, "split-kv") &&
                   q4_0_kv_attention_parity(backend, buft, 32, 64, "wmma-prefill") &&
                   gqa7_dec_wmma_parity(backend, buft, GGML_TYPE_F16, 4, 1024, "f16-split-sparse") &&
                   gqa7_dec_wmma_parity(backend, buft, GGML_TYPE_Q8_0, 4, 1024, "q8_0-split-sparse") &&
                   gqa7_dec_wmma_parity(backend, buft, GGML_TYPE_Q4_0, 4, 1024, "q4_0-split-sparse") &&
                   gqa7_dec_wmma_parity(backend, buft, GGML_TYPE_Q4_0, 2, 320, "q4_0-direct-sparse") &&
                   gqa7_dec_wmma_parity(backend, buft, GGML_TYPE_F16, 48, 2048, "f16-multislot-disjoint") &&
                   gqa7_dec_wmma_parity(backend, buft, GGML_TYPE_Q4_0, 48, 2048, "q4_0-multislot-disjoint") &&
                   argmax_parity(backend, buft) &&
                   large_transfer_parity(buft) &&
                   empty_graph_parity(backend, buft);
    printf("backend_parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
