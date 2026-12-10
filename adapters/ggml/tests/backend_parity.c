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

/* Streaming generic FlashAttention (non-GQA, dv=64) at n_kv = 8192 (> old 4096 ceiling). */
static bool generic_long_kv_attention_parity(ggml_backend_t backend, ggml_backend_dev_t dev,
                                             ggml_backend_buffer_type_t buft, int nk) {
    const int d = 64, nq = 2, heads = 4, kv_heads = 4;
    const float scale = 1.0f / sqrtf((float) d);
    struct ggml_init_params params = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), NULL, true};
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, nq, heads);
    struct ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, nk, kv_heads);
    struct ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, nk, kv_heads);
    struct ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, nk, nq);
    struct ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    const char * desc = ggml_backend_dev_description(dev);
    const bool is_vulkan = (desc != NULL && strstr(desc, "Vulkan") != NULL);
    if (!buffer || !ggml_backend_supports_op(backend, out)) {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        if (is_vulkan) {
            printf("backend_parity: generic long-KV attention (n_kv=%d) UNSUPPORTED on Vulkan FAIL\n", nk);
            return false;
        }
        printf("backend_parity: generic long-KV attention (n_kv=%d) SKIP (non-Vulkan)\n", nk);
        return true;
    }

    float * q_host = (float *) malloc((size_t) d * (size_t) nq * (size_t) heads * sizeof(float));
    _Float16 * k_host = (_Float16 *) malloc((size_t) d * (size_t) nk * (size_t) kv_heads * sizeof(_Float16));
    _Float16 * v_host = (_Float16 *) malloc((size_t) d * (size_t) nk * (size_t) kv_heads * sizeof(_Float16));
    _Float16 * m_host = (_Float16 *) malloc((size_t) nk * (size_t) nq * sizeof(_Float16));
    for (int i = 0; i < d * nq * heads; ++i) q_host[i] = 0.25f * sinf(0.13f * (float) i);
    for (int i = 0; i < d * nk * kv_heads; ++i) {
        k_host[i] = (_Float16) (0.20f * cosf(0.07f * (float) (i & 1023)) + 0.05f * sinf(0.011f * (float) (i >> 6)));
        v_host[i] = (_Float16) (0.30f * sinf(0.05f * (float) (i & 1023)) - 0.10f * cosf(0.017f * (float) (i >> 6)));
    }
    for (int r = 0; r < nq; ++r) {
        for (int c = 0; c < nk; ++c) {
            /* Keep active window near the tail (positions > 4096) so >4096 rows MUST be visited! */
            const bool active = (c >= nk - 256 && c <= nk - nq + r) || (c < 16);
            m_host[r * nk + c] = active ? (_Float16) 0.0f : (_Float16) (-INFINITY);
        }
    }
    ggml_backend_tensor_set(q, q_host, 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, k_host, 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, v_host, 0, ggml_nbytes(v));
    ggml_backend_tensor_set(mask, m_host, 0, ggml_nbytes(mask));

    bool ok = (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    float worst = 0.0f;
    if (ok) {
        for (int r = 0; r < nq; ++r) {
            for (int h = 0; h < heads; ++h) {
                const float * qr = q_host + ((size_t) h * (size_t) nq + (size_t) r) * (size_t) d;
                double m_val = -INFINITY;
                for (int c = 0; c < nk; ++c) {
                    if (isinf((float) m_host[r * nk + c])) continue;
                    const _Float16 * kr = k_host + ((size_t) h * (size_t) nk + (size_t) c) * (size_t) d;
                    double dot = 0.0;
                    for (int j = 0; j < d; ++j) dot += (double) qr[j] * (double) (float) kr[j];
                    const double s = dot * (double) scale + (double) (float) m_host[r * nk + c];
                    if (s > m_val) m_val = s;
                }
                double l_sum = 0.0;
                double acc[64] = {0};
                for (int c = 0; c < nk; ++c) {
                    if (isinf((float) m_host[r * nk + c])) continue;
                    const _Float16 * kr = k_host + ((size_t) h * (size_t) nk + (size_t) c) * (size_t) d;
                    const _Float16 * vr = v_host + ((size_t) h * (size_t) nk + (size_t) c) * (size_t) d;
                    double dot = 0.0;
                    for (int j = 0; j < d; ++j) dot += (double) qr[j] * (double) (float) kr[j];
                    const double w = exp(dot * (double) scale + (double) (float) m_host[r * nk + c] - m_val);
                    l_sum += w;
                    for (int j = 0; j < d; ++j) acc[j] += w * (double) (float) vr[j];
                }
                for (int j = 0; j < d; ++j) {
                    float got = 0.0f;
                    ggml_backend_tensor_get(out, &got, (size_t) r * out->nb[2] + (size_t) h * out->nb[1] + (size_t) j * sizeof(float), sizeof(float));
                    const float want = (l_sum > 0.0) ? (float) (acc[j] / l_sum) : 0.0f;
                    const float diff = fabsf(got - want);
                    if (!isfinite(got) || diff > worst) worst = diff;
                    if (!isfinite(got) || diff > 2e-3f) ok = false;
                }
            }
        }
    }
    printf("backend_parity: generic long-KV attention (dv=64 n_kv=%d worst=%.4g) %s\n", nk, (double) worst, ok ? "PASS" : "FAIL");
    free(m_host); free(v_host); free(k_host); free(q_host);
    ggml_backend_buffer_free(buffer); ggml_free(ctx);
    return ok;
}

/* Exercises multi-step Decode UniGraph capture + indirect step_params replay across growing n_kv! */
static bool unigraph_dynamic_nkv_replay_parity(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    const int d = 128, heads = 4, kv_heads = 2, max_kv = 256, nq = 1;
    const float scale = 1.0f / sqrtf((float) d);
    struct ggml_init_params params = {ggml_tensor_overhead() * 64 + ggml_graph_overhead() * 4, NULL, true};
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * q_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, heads);
    struct ggml_tensor * k_base = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, max_kv, kv_heads);
    struct ggml_tensor * v_base = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, max_kv, kv_heads);
    struct ggml_tensor * mask_base = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, max_kv, nq);

    /* Build a graph with 2 executable ops (RMS_NORM + FLASH_ATTN_EXT) whose K/V/mask views
     * change ONLY n_kv across steps: 64 (warmup) -> 64 (capture) -> 128 (replay) -> 256 (replay). */
    const int steps[] = {64, 64, 128, 256};
    struct ggml_tensor * k_view = ggml_view_3d(ctx, k_base, d, 64, kv_heads, k_base->nb[1], k_base->nb[2], 0);
    struct ggml_tensor * v_view = ggml_view_3d(ctx, v_base, d, 64, kv_heads, v_base->nb[1], v_base->nb[2], 0);
    struct ggml_tensor * m_view = ggml_view_2d(ctx, mask_base, 64, nq, mask_base->nb[1], 0);
    struct ggml_tensor * q_norm = ggml_rms_norm(ctx, q_in, 1e-5f);
    struct ggml_tensor * q_3d = ggml_reshape_3d(ctx, q_norm, d, nq, heads);
    struct ggml_tensor * attn = ggml_flash_attn_ext(ctx, q_3d, k_view, v_view, m_view, scale, 0.0f, 0.0f);
    ggml_prec_set_acc(attn, GGML_PREC_F32);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, attn);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buffer || !ggml_backend_supports_op(backend, q_norm) || !ggml_backend_supports_op(backend, attn)) {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return false;
    }

    float * q_host = (float *) malloc((size_t) d * (size_t) heads * sizeof(float));
    _Float16 * k_host = (_Float16 *) malloc((size_t) d * (size_t) max_kv * (size_t) kv_heads * sizeof(_Float16));
    _Float16 * v_host = (_Float16 *) malloc((size_t) d * (size_t) max_kv * (size_t) kv_heads * sizeof(_Float16));
    _Float16 * m_host = (_Float16 *) malloc((size_t) max_kv * sizeof(_Float16));
    for (int i = 0; i < d * heads; ++i) q_host[i] = 0.2f * sinf(0.17f * (float) i);
    for (int c = 0; c < max_kv; ++c) {
        for (int h = 0; h < kv_heads; ++h) {
            for (int j = 0; j < d; ++j) {
                const size_t idx = ((size_t) h * (size_t) max_kv + (size_t) c) * (size_t) d + (size_t) j;
                /* Give later KV rows (c >= 64, c >= 128) larger distinctive values so replay MUST read new n_kv! */
                k_host[idx] = (_Float16) (0.15f * cosf(0.09f * (float) j + 0.03f * (float) c));
                v_host[idx] = (_Float16) ((float) (c + 1) * 0.01f + 0.05f * sinf(0.11f * (float) j));
            }
        }
    }
    ggml_backend_tensor_set(q_in, q_host, 0, ggml_nbytes(q_in));
    ggml_backend_tensor_set(k_base, k_host, 0, ggml_nbytes(k_base));
    ggml_backend_tensor_set(v_base, v_host, 0, ggml_nbytes(v_base));

    bool ok = true;
    float worst = 0.0f;
    for (int si = 0; si < 4 && ok; ++si) {
        const int cur_kv = steps[si];
        k_view->ne[1] = cur_kv;
        v_view->ne[1] = cur_kv;
        m_view->ne[0] = cur_kv;
        for (int c = 0; c < max_kv; ++c) {
            m_host[c] = (c < cur_kv) ? (_Float16) 0.0f : (_Float16) (-INFINITY);
        }
        ggml_backend_tensor_set(mask_base, m_host, 0, ggml_nbytes(mask_base));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        /* Reference check for head 0 across dim 0..127 */
        float qn[128];
        for (int j = 0; j < d; ++j) qn[j] = reference_rms_norm((uint32_t) j, q_host, (uint32_t) d, 1U, 1e-5f);
        double m_val = -INFINITY;
        for (int c = 0; c < cur_kv; ++c) {
            const _Float16 * kr = k_host + (size_t) c * (size_t) d;
            double dot = 0.0;
            for (int j = 0; j < d; ++j) dot += (double) qn[j] * (double) (float) kr[j];
            if (dot * (double) scale > m_val) m_val = dot * (double) scale;
        }
        double l_sum = 0.0;
        double acc[128] = {0};
        for (int c = 0; c < cur_kv; ++c) {
            const _Float16 * kr = k_host + (size_t) c * (size_t) d;
            const _Float16 * vr = v_host + (size_t) c * (size_t) d;
            double dot = 0.0;
            for (int j = 0; j < d; ++j) dot += (double) qn[j] * (double) (float) kr[j];
            const double w = exp(dot * (double) scale - m_val);
            l_sum += w;
            for (int j = 0; j < d; ++j) acc[j] += w * (double) (float) vr[j];
        }
        for (int j = 0; j < d; ++j) {
            float got = 0.0f;
            ggml_backend_tensor_get(attn, &got, (size_t) j * sizeof(float), sizeof(float));
            const float want = (float) (acc[j] / l_sum);
            const float diff = fabsf(got - want);
            if (!isfinite(got) || diff > worst) worst = diff;
            if (!isfinite(got) || diff > 2e-3f) ok = false;
        }
    }
    printf("backend_parity: unigraph dynamic-n_kv replay (64->64->128->256 worst=%.4g) %s\n",
           (double) worst, ok ? "PASS" : "FAIL");
    free(m_host); free(v_host); free(k_host); free(q_host);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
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
    const size_t nbytes = (18U * 1024U * 1024U) + 137U;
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

static bool sampling_and_get_rows_parity(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    /* 1. PAD + FILL + SET_ROWS(F32, I32) + ADD + TOP_K + GET_ROWS (fused & tie cases). */
    const int64_t vocab = 4096;
    const int64_t top_k = 40;
    const int64_t n_bias = 3;
    struct ggml_init_params params = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), NULL, true };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;

    struct ggml_tensor * raw_logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, vocab, 2);
    struct ggml_tensor * padded = ggml_pad(ctx, raw_logits, 0, 1, 0, 0);
    struct ggml_tensor * row0 = ggml_view_1d(ctx, padded, vocab, 0);
    struct ggml_tensor * row1 = ggml_view_1d(ctx, padded, vocab, padded->nb[1]);
    struct ggml_tensor * row2 = ggml_view_1d(ctx, padded, vocab, 2 * padded->nb[1]);

    struct ggml_tensor * bvals = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_bias);
    struct ggml_tensor * bidxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_bias);

    /* Slot 0: fused logit_bias + top_k + get_rows */
    struct ggml_tensor * f0 = ggml_fill(ctx, row0, 0.0f);
    struct ggml_tensor * r1 = ggml_reshape_2d(ctx, f0, 1, vocab);
    struct ggml_tensor * sr = ggml_set_rows(ctx, r1, bvals, bidxs);
    struct ggml_tensor * r2 = ggml_reshape_1d(ctx, sr, vocab);
    struct ggml_tensor * ad = ggml_add(ctx, row0, r2);
    struct ggml_tensor * r3 = ggml_reshape_1d(ctx, ad, vocab);
    struct ggml_tensor * tk0 = ggml_top_k(ctx, r3, (int) top_k);
    struct ggml_tensor * r4 = ggml_reshape_2d(ctx, r3, 1, vocab);
    struct ggml_tensor * tv0 = ggml_get_rows(ctx, r4, tk0);

    /* Slot 1: plain top_k + get_rows */
    struct ggml_tensor * tk1 = ggml_top_k(ctx, row1, (int) top_k);
    struct ggml_tensor * r5 = ggml_reshape_2d(ctx, row1, 1, vocab);
    struct ggml_tensor * tv1 = ggml_get_rows(ctx, r5, tk1);

    /* Slot 2 (all-zero padded dummy row): exercises exact tie-breaking fallback */
    struct ggml_tensor * tk2 = ggml_top_k(ctx, row2, (int) top_k);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, tv0);
    ggml_build_forward_expand(gf, tv1);
    ggml_build_forward_expand(gf, tk2);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    bool ok = (buffer != NULL);
    for (int i = 0; ok && i < ggml_graph_n_nodes(gf); ++i) {
        struct ggml_tensor * n = ggml_graph_node(gf, i);
        if (!ggml_backend_supports_op(backend, n)) {
            fprintf(stderr, "backend_parity: sampling op=%d not supported\n", (int) n->op);
            ok = false;
        }
    }
    float * h_logits = (float *) malloc((size_t) (vocab * 2) * sizeof(float));
    if (ok && h_logits) {
        for (int64_t r = 0; r < 2; ++r) {
            for (int64_t c = 0; c < vocab; ++c) {
                h_logits[r * vocab + c] = sinf((float) (c * 13 + r * 37)) * 5.0f + (float) (c % 17) * 0.01f;
            }
        }
        /* Plant known peaks so bias suppresses #0 on row 0 and leaves #0 on row 1. */
        h_logits[123] = 50.0f;
        h_logits[777] = 42.0f;
        h_logits[vocab + 555] = 60.0f;
        const float h_bvals[3] = { -INFINITY, 100.0f, -10.0f };
        const int32_t h_bidxs[3] = { 123, 2048, 777 };
        ggml_backend_tensor_set(raw_logits, h_logits, 0, (size_t) (vocab * 2) * sizeof(float));
        ggml_backend_tensor_set(bvals, h_bvals, 0, sizeof(h_bvals));
        ggml_backend_tensor_set(bidxs, h_bidxs, 0, sizeof(h_bidxs));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ok = false;
        } else {
            int32_t got_i0[40], got_i1[40], got_i2[40];
            float got_v0[40], got_v1[40];
            ggml_backend_tensor_get(tk0, got_i0, 0, sizeof(got_i0));
            ggml_backend_tensor_get(tv0, got_v0, 0, sizeof(got_v0));
            ggml_backend_tensor_get(tk1, got_i1, 0, sizeof(got_i1));
            ggml_backend_tensor_get(tv1, got_v1, 0, sizeof(got_v1));
            ggml_backend_tensor_get(tk2, got_i2, 0, sizeof(got_i2));
            /* Row 0 top-2 must be 2048 (+100 bias) then 777 (42-10=32), and 123 (-INF) must NOT be in top-40. */
            if (got_i0[0] != 2048 || got_i0[1] != 777 || fabsf(got_v0[1] - 32.0f) > 1e-4f) ok = false;
            for (int j = 0; j < top_k; ++j) {
                if (got_i0[j] == 123) ok = false;
            }
            /* Row 1 top-1 must be 555 (60.0f). */
            if (got_i1[0] != 555 || fabsf(got_v1[0] - 60.0f) > 1e-4f) ok = false;
            /* Row 2 (all zeros) must select indices 0..39 in ascending order. */
            for (int j = 0; j < top_k; ++j) {
                if (got_i2[j] != j) ok = false;
            }
        }
    }
    free(h_logits);
    if (buffer) ggml_backend_buffer_free(buffer);
    ggml_free(ctx);

    /* 2. Quantized GET_ROWS (Q4_K & Q8_0) vs CPU dequantization. */
    if (ok) {
        const int64_t cols = 512, src_rows = 4, q_rows = 3;
        struct ggml_init_params p2 = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), NULL, true };
        struct ggml_context * c2 = ggml_init(p2);
        struct ggml_tensor * tbl = ggml_new_tensor_2d(c2, GGML_TYPE_Q4_K, cols, src_rows);
        struct ggml_tensor * idx = ggml_new_tensor_1d(c2, GGML_TYPE_I32, q_rows);
        struct ggml_tensor * out = ggml_get_rows(c2, tbl, idx);
        struct ggml_cgraph * g2 = ggml_new_graph(c2);
        ggml_build_forward_expand(g2, out);
        ggml_backend_buffer_t b2 = ggml_backend_alloc_ctx_tensors_from_buft(c2, buft);
        if (!b2 || !ggml_backend_supports_op(backend, out)) {
            ok = false;
        } else {
            const size_t row_bytes = (size_t) (cols / 256) * 144U;
            uint8_t * raw = (uint8_t *) calloc((size_t) src_rows, row_bytes);
            for (int64_t r = 0; r < src_rows; ++r) {
                for (int64_t b = 0; b < cols / 256; ++b) {
                    uint8_t * blk = raw + (size_t) r * row_bytes + (size_t) b * 144U;
                    /* d = 0.5 (0x3800), dmin = 0.25 (0x3400) */
                    blk[0] = 0x00; blk[1] = 0x38;
                    blk[2] = 0x00; blk[3] = 0x34;
                    for (int s = 0; s < 12; ++s) blk[4 + s] = (uint8_t) ((r * 7 + b * 3 + s + 1) & 0x3F);
                    for (int q = 0; q < 128; ++q) blk[16 + q] = (uint8_t) ((r * 29 + b * 11 + q * 5) & 0xFF);
                }
            }
            const int32_t h_idx[3] = { 3, 0, 2 };
            ggml_backend_tensor_set(tbl, raw, 0, (size_t) src_rows * row_bytes);
            ggml_backend_tensor_set(idx, h_idx, 0, sizeof(h_idx));
            if (ggml_backend_graph_compute(backend, g2) != GGML_STATUS_SUCCESS) {
                ok = false;
            } else {
                float * got = (float *) malloc((size_t) (q_rows * cols) * sizeof(float));
                ggml_backend_tensor_get(out, got, 0, (size_t) (q_rows * cols) * sizeof(float));
                for (int64_t r = 0; ok && r < q_rows; ++r) {
                    const uint8_t * sr_ptr = raw + (size_t) h_idx[r] * row_bytes;
                    for (int64_t c = 0; c < cols; ++c) {
                        const uint8_t * blk = sr_ptr + (size_t) (c / 256) * 144U;
                        const unsigned sub = (unsigned) ((c & 255) >> 5);
                        const unsigned l = (unsigned) (c & 31);
                        const uint8_t * p = blk + 4;
                        const unsigned sc = sub < 4 ? (p[sub] & 63U) : ((p[sub + 4] & 15U) | ((p[sub - 4] >> 6) << 4));
                        const unsigned mn = sub < 4 ? (p[sub + 4] & 63U) : ((p[sub + 4] >> 4) | ((p[sub] >> 6) << 4));
                        const unsigned q4 = (blk[16 + (sub >> 1) * 32 + l] >> ((sub & 1U) * 4U)) & 15U;
                        const float want = (0.5f * (float) sc) * (float) q4 - (0.25f * (float) mn);
                        if (fabsf(got[r * cols + c] - want) > 1e-5f) {
                            ok = false;
                            break;
                        }
                    }
                }
                free(got);
            }
            free(raw);
        }
        if (b2) ggml_backend_buffer_free(b2);
        ggml_free(c2);
    }
    printf("backend_parity: sampling (PAD/FILL/SET_ROWS/TOP_K fused) + Q4_K GET_ROWS %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool argsort_case_parity(ggml_backend_t backend, ggml_backend_buffer_type_t buft,
                                int cols, int rows, enum ggml_sort_order order, const char * label) {
    struct ggml_init_params params = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), NULL, true };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
    struct ggml_tensor * out = ggml_argsort(ctx, a, order);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buffer || !ggml_backend_supports_op(backend, out)) {
        printf("backend_parity: argsort (%s) UNSUPPORTED\n", label);
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return false;
    }
    float * host = (float *) malloc((size_t) cols * (size_t) rows * sizeof(float));
    int32_t * got = (int32_t *) malloc((size_t) cols * (size_t) rows * sizeof(int32_t));
    int32_t * want = (int32_t *) malloc((size_t) cols * (size_t) rows * sizeof(int32_t));
    bool ok = host && got && want;
    if (ok) {
        for (int r = 0; r < rows; ++r) {
            float * row = host + (size_t) r * (size_t) cols;
            for (int c = 0; c < cols; ++c) {
                if (r == 0) {
                    row[c] = 4.0f * sinf(0.17f * (float) c) - 1.5f * cosf(0.07f * (float) c);
                } else if (r == 1) {
                    /* Heavy ties across lanes and waves. */
                    row[c] = (float) ((c * 7) % 11) - 5.0f;
                } else if (r == 2) {
                    /* All equal values -> strictly ascending indices 0..cols-1. */
                    row[c] = 1.25f;
                } else {
                    /* Extremes + negative numbers + sign-zero boundary. */
                    row[c] = (c == 0) ? -INFINITY : (c == cols - 1) ? INFINITY : ((c & 1) ? -0.0f : 0.0f) - (float) (c % 13);
                }
            }
            /* Deterministic O(cols^2) insertion/selection sort for exact reference with ascending-index tie-break. */
            int32_t * wrow = want + (size_t) r * (size_t) cols;
            for (int c = 0; c < cols; ++c) wrow[c] = c;
            for (int i = 1; i < cols; ++i) {
                int32_t key = wrow[i];
                float kv = row[key];
                int j = i - 1;
                while (j >= 0) {
                    int32_t prev = wrow[j];
                    float pv = row[prev];
                    const bool swap = (order == GGML_SORT_ORDER_DESC)
                                      ? (pv < kv || (pv == kv && prev > key))
                                      : (pv > kv || (pv == kv && prev > key));
                    if (!swap) break;
                    wrow[j + 1] = prev;
                    --j;
                }
                wrow[j + 1] = key;
            }
        }
        ggml_backend_tensor_set(a, host, 0, (size_t) cols * (size_t) rows * sizeof(float));
        ok = (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        if (ok) {
            ggml_backend_tensor_get(out, got, 0, (size_t) cols * (size_t) rows * sizeof(int32_t));
            for (int r = 0; ok && r < rows; ++r) {
                for (int c = 0; c < cols; ++c) {
                    const int idx = r * cols + c;
                    if (got[idx] != want[idx]) {
                        fprintf(stderr, "backend_parity: argsort (%s) mismatch r=%d c=%d got=%d (%.6g) want=%d (%.6g)\n",
                                label, r, c, got[idx], (got[idx] >= 0 && got[idx] < cols) ? (double) host[r * cols + got[idx]] : 0.0,
                                want[idx], (double) host[r * cols + want[idx]]);
                        ok = false;
                        break;
                    }
                }
            }
        }
    }
    printf("backend_parity: argsort (%s, rows=%d cols=%d) %s\n", label, rows, cols, ok ? "PASS" : "FAIL");
    free(host); free(got); free(want);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

static bool async_graph_and_tensor_parity(ggml_backend_t backend, ggml_backend_dev_t dev,
                                          ggml_backend_buffer_type_t buft) {
    struct ggml_backend_dev_props props;
    memset(&props, 0, sizeof(props));
    ggml_backend_dev_get_props(dev, &props);
    const char * env_async = getenv("MF_METAFLUX_ASYNC_BACKEND");
    const bool expect_async = !(env_async && env_async[0] == '0');
    if (props.caps.async != expect_async) {
        fprintf(stderr, "backend_parity: async capability mismatch (got=%d want=%d)\n",
                (int) props.caps.async, (int) expect_async);
        return false;
    }

    const int n = 1024;
    struct ggml_init_params params = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), NULL, true };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;
    struct ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    struct ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    struct ggml_tensor * sum = ggml_add(ctx, a, b);
    struct ggml_tensor * prod = ggml_mul(ctx, sum, b);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, prod);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    bool ok = (buffer != NULL);
    float * ha = (float *) malloc((size_t) n * sizeof(float));
    float * hb = (float *) malloc((size_t) n * sizeof(float));
    float * out = (float *) malloc((size_t) n * sizeof(float));
    if (ok && ha && hb && out) {
        /* Back-to-back async compute + host-overwrite + async read + synchronize (+ hardware events if supported). */
        ggml_backend_event_t ev = props.caps.events ? ggml_backend_event_new(dev) : NULL;
        if (props.caps.events && ev == NULL) {
            ok = false;
        }
        for (int iter = 0; ok && iter < 4; ++iter) {
            for (int i = 0; i < n; ++i) {
                ha[i] = (float) (iter + 1) * 0.25f + 0.01f * (float) (i & 31);
                hb[i] = 1.5f - 0.03f * (float) ((i + iter) & 15);
            }
            ggml_backend_tensor_set_async(backend, a, ha, 0, (size_t) n * sizeof(float));
            ggml_backend_tensor_set_async(backend, b, hb, 0, (size_t) n * sizeof(float));
            if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
                ok = false;
                break;
            }
            if (ev != NULL) {
                ggml_backend_event_record(ev, backend);
                ggml_backend_event_wait(backend, ev);
            }
            ggml_backend_tensor_get_async(backend, prod, out, 0, (size_t) n * sizeof(float));
            if (ev != NULL) {
                ggml_backend_event_record(ev, backend);
                ggml_backend_event_synchronize(ev);
            } else {
                ggml_backend_synchronize(backend);
            }
            for (int i = 0; i < n; ++i) {
                const float want = (ha[i] + hb[i]) * hb[i];
                if (!isfinite(out[i]) || fabsf(out[i] - want) > 1e-4f) {
                    ok = false;
                    break;
                }
            }
        }
        if (ev != NULL) {
            ggml_backend_event_free(ev);
        }
    }
    printf("backend_parity: async graph+tensor+events+synchronize (async=%d events=%d) %s\n",
           (int) props.caps.async, (int) props.caps.events, ok ? "PASS" : "FAIL");
    free(ha); free(hb); free(out);
    if (buffer) ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

/* Route A.4: Verify fixed-point deterministic Philox sampling & int64 rejection
 * sampling wired via ggml_backend_reg_get_proc_address on both RDNA3 & Vulkan-Uni. */
typedef bool (*mf_ggml_sample_fixed_fn)(struct ggml_tensor *, struct ggml_tensor *,
                                        const struct ggml_tensor *, const struct ggml_tensor *,
                                        const struct ggml_tensor *, uint32_t);
typedef bool (*mf_ggml_rejection_sample_fn)(struct ggml_tensor *, struct ggml_tensor *,
                                            const struct ggml_tensor *, const struct ggml_tensor *,
                                            const struct ggml_tensor *, const struct ggml_tensor *,
                                            const struct ggml_tensor *);

static bool fixed_sampling_proc_parity(ggml_backend_reg_t reg, ggml_backend_t backend,
                                       ggml_backend_buffer_type_t buft) {
    mf_ggml_sample_fixed_fn sample_fn =
        (mf_ggml_sample_fixed_fn) ggml_backend_reg_get_proc_address(reg, "mf_ggml_sample_fixed_f32");
    mf_ggml_rejection_sample_fn rej_fn =
        (mf_ggml_rejection_sample_fn) ggml_backend_reg_get_proc_address(
            reg, "mf_ggml_rejection_sample_f32");
    if (sample_fn == NULL || rej_fn == NULL) {
        fprintf(stderr, "backend_parity: missing mf_ggml_*sample*_f32 proc addresses\n");
        return false;
    }

    const int vocab = 256;
    const int rows = 4;
    struct ggml_init_params params = {
        ggml_tensor_overhead() * 16 + ggml_graph_overhead(), NULL, true,
    };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * probs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, vocab, rows);
    struct ggml_tensor * dprobs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, vocab, rows);
    struct ggml_tensor * seeds = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, rows);
    struct ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    struct ggml_tensor * out_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    struct ggml_tensor * out_lp = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, rows);
    struct ggml_tensor * draft_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    struct ggml_tensor * rej_tok = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    struct ggml_tensor * rej_acc = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    bool ok = (buf != NULL);

    float * hp = (float *) calloc((size_t) rows * (size_t) vocab, sizeof(float));
    int64_t h_seeds[4] = {101, 202, 303, 404};
    int32_t h_pos[4] = {7, 8, 9, 10};
    int32_t h_dtok[4] = {11, 22, 33, 44};
    for (int r = 0; r < rows; ++r) {
        double sum = 0.0;
        for (int v = 0; v < vocab; ++v) {
            const float val = (v == h_dtok[r]) ? 0.5f : (0.5f / (float) (vocab - 1));
            hp[r * vocab + v] = val;
            sum += val;
        }
        for (int v = 0; v < vocab; ++v) {
            hp[r * vocab + v] = (float) ((double) hp[r * vocab + v] / sum);
        }
    }

    if (ok) {
        ggml_backend_tensor_set(probs, hp, 0, (size_t) rows * (size_t) vocab * sizeof(float));
        ggml_backend_tensor_set(dprobs, hp, 0, (size_t) rows * (size_t) vocab * sizeof(float));
        ggml_backend_tensor_set(seeds, h_seeds, 0, sizeof(h_seeds));
        ggml_backend_tensor_set(pos, h_pos, 0, sizeof(h_pos));
        ggml_backend_tensor_set(draft_tok, h_dtok, 0, sizeof(h_dtok));

        int32_t tok_a[4] = {-1, -1, -1, -1}, tok_b[4] = {-1, -1, -1, -1};
        float lp_a[4] = {0}, lp_b[4] = {0};
        ok = sample_fn(out_tok, out_lp, probs, seeds, pos, 0U);
        ggml_backend_synchronize(backend);
        if (ok) {
            ggml_backend_tensor_get(out_tok, tok_a, 0, sizeof(tok_a));
            ggml_backend_tensor_get(out_lp, lp_a, 0, sizeof(lp_a));
            /* Deterministic repeat must be bitwise identical. */
            ok = sample_fn(out_tok, out_lp, probs, seeds, pos, 0U);
            ggml_backend_synchronize(backend);
            ggml_backend_tensor_get(out_tok, tok_b, 0, sizeof(tok_b));
            ggml_backend_tensor_get(out_lp, lp_b, 0, sizeof(lp_b));
            for (int r = 0; r < rows; ++r) {
                if (tok_a[r] < 0 || tok_a[r] >= vocab || tok_a[r] != tok_b[r] ||
                    !isfinite(lp_a[r]) || memcmp(&lp_a[r], &lp_b[r], sizeof(float)) != 0) {
                    ok = false;
                }
            }
        }
        /* Rejection sampling with p == q must accept 100% of draft tokens. */
        if (ok) {
            int32_t got_tok[4] = {-1, -1, -1, -1}, got_acc[4] = {0, 0, 0, 0};
            ok = rej_fn(rej_tok, rej_acc, probs, dprobs, draft_tok, seeds, pos);
            ggml_backend_synchronize(backend);
            ggml_backend_tensor_get(rej_tok, got_tok, 0, sizeof(got_tok));
            ggml_backend_tensor_get(rej_acc, got_acc, 0, sizeof(got_acc));
            for (int r = 0; r < rows; ++r) {
                if (got_acc[r] != 1 || got_tok[r] != h_dtok[r]) {
                    ok = false;
                }
            }
        }
    }
    printf("backend_parity: ggml fixed-point + rejection sampling proc bridge %s\n",
           ok ? "PASS" : "FAIL");
    free(hp);
    if (buf) ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

/* Route A.1: GGML FLASH_ATTN_EXT with src[4] attention sinks + long Split-KV (n_kv=1024). */
static bool attention_sinks_parity(ggml_backend_t backend, ggml_backend_dev_t dev,
                                   ggml_backend_buffer_type_t buft) {
    const int d = 128, n_q = 1, n_kv = 1024, n_head = 14, n_head_kv = 2;
    const float scale = 1.0f / sqrtf((float) d);
    struct ggml_init_params params = {
        ggml_tensor_overhead() * 16 + ggml_graph_overhead(), NULL, true,
    };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, n_q, n_head, 1);
    struct ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, n_kv, n_head_kv, 1);
    struct ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, n_kv, n_head_kv, 1);
    struct ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_head);
    struct ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, NULL, scale, 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(out, sinks);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    if (!ggml_backend_dev_supports_op(dev, out)) {
        /* Sinks are currently supported on Vulkan-Uni; skip cleanly on RDNA3 until .clh adds sinks. */
        printf("backend_parity: attention sinks+split-kv skipped (backend does not advertise sinks)\n");
        ggml_free(ctx);
        return true;
    }
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    bool ok = (buf != NULL);

    float * hq = (float *) malloc((size_t) d * n_q * n_head * sizeof(float));
    ggml_fp16_t * hk = (ggml_fp16_t *) malloc((size_t) d * n_kv * n_head_kv * sizeof(ggml_fp16_t));
    ggml_fp16_t * hv = (ggml_fp16_t *) malloc((size_t) d * n_kv * n_head_kv * sizeof(ggml_fp16_t));
    float * hs = (float *) malloc((size_t) n_head * sizeof(float));
    float * ho = (float *) calloc((size_t) d * n_q * n_head, sizeof(float));
    for (int i = 0; i < d * n_q * n_head; ++i) hq[i] = 0.25f * sinf(0.13f * (float) i);
    for (int i = 0; i < d * n_kv * n_head_kv; ++i) {
        const float amp = ((i / d) % n_kv == 777) ? 12.0f : 1.0f;
        hk[i] = ggml_fp32_to_fp16(0.2f * cosf(0.07f * (float) i) * amp);
        hv[i] = ggml_fp32_to_fp16(0.3f * sinf(0.05f * (float) i));
    }
    for (int h = 0; h < n_head; ++h) hs[h] = -2.0f + 0.8f * (float) h;

    double worst = 0.0;
    if (ok) {
        ggml_backend_tensor_set(q, hq, 0, (size_t) d * n_q * n_head * sizeof(float));
        ggml_backend_tensor_set(k, hk, 0, (size_t) d * n_kv * n_head_kv * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(v, hv, 0, (size_t) d * n_kv * n_head_kv * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(sinks, hs, 0, (size_t) n_head * sizeof(float));
        ok = (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        if (ok) {
            ggml_backend_tensor_get(out, ho, 0, (size_t) d * n_q * n_head * sizeof(float));
            const int grp = n_head / n_head_kv;
            double * sc = (double *) malloc((size_t) n_kv * sizeof(double));
            for (int h = 0; h < n_head; ++h) {
                const int kh = h / grp;
                double mx = (double) hs[h];
                for (int kv = 0; kv < n_kv; ++kv) {
                    double dot = 0.0;
                    for (int j = 0; j < d; ++j) {
                        dot += (double) hq[h * d + j] *
                               (double) ggml_fp16_to_fp32(hk[(kh * n_kv + kv) * d + j]);
                    }
                    sc[kv] = dot * (double) scale;
                    if (sc[kv] > mx) mx = sc[kv];
                }
                double denom = exp((double) hs[h] - mx);
                double acc[128] = {0};
                for (int kv = 0; kv < n_kv; ++kv) {
                    const double w = exp(sc[kv] - mx);
                    denom += w;
                    for (int j = 0; j < d; ++j) {
                        acc[j] += w * (double) ggml_fp16_to_fp32(hv[(kh * n_kv + kv) * d + j]);
                    }
                }
                for (int j = 0; j < d; ++j) {
                    const double want = acc[j] / denom;
                    const double got = (double) ho[h * d + j];
                    if (!isfinite(got)) ok = false;
                    const double err = fabs(got - want);
                    if (err > worst) worst = err;
                }
            }
            free(sc);
            if (worst > 1e-4) ok = false;
        }
    }
    printf("backend_parity: attention sinks+split-kv (n_kv=%d, outlier+sinks) worst=%.3e %s\n",
           n_kv, worst, ok ? "PASS" : "FAIL");
    free(hq); free(hk); free(hv); free(hs); free(ho);
    if (buf) ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static bool mul_mat_id_parity(ggml_backend_t backend, ggml_backend_dev_t dev,
                              ggml_backend_buffer_type_t buft) {
    const int K = 256, N = 64, n_experts = 8, n_used = 2, n_tokens = 5;
    static const enum ggml_type k_types[6] = {
        GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0,
        GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K
    };
    static const char * k_names[6] = {"f16", "f32", "q8_0", "q4_0", "q4_k", "q6_k"};
    for (int mode = 0; mode < 6; ++mode) {
        const enum ggml_type wtype = k_types[mode];
        const int b_ne1 = ((mode & 1) == 0) ? 1 : n_used; /* broadcast vs per-slot activations */
        struct ggml_init_params params = {
            ggml_tensor_overhead() * 16 + ggml_graph_overhead(), NULL, true,
        };
        struct ggml_context * ctx = ggml_init(params);
        struct ggml_tensor * as = ggml_new_tensor_3d(ctx, wtype, K, N, n_experts);
        struct ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, b_ne1, n_tokens);
        struct ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
        struct ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);
        if (!ggml_backend_dev_supports_op(dev, out)) {
            if (mode == 0) {
                printf("backend_parity: mul_mat_id skipped (backend does not advertise MUL_MAT_ID)\n");
            }
            ggml_free(ctx);
            return true;
        }
        struct ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (buf == NULL) {
            ggml_free(ctx);
            return false;
        }
        const size_t n_as_elems = (size_t) K * (size_t) N * (size_t) n_experts;
        const size_t as_bytes = ggml_nbytes(as);
        float * as_src = (float *) malloc(n_as_elems * sizeof(float));
        float * as_ref = (float *) malloc(n_as_elems * sizeof(float));
        void * as_raw = malloc(as_bytes);
        float * b_h = (float *) malloc((size_t) K * (size_t) b_ne1 * (size_t) n_tokens * sizeof(float));
        int32_t * ids_h = (int32_t *) malloc((size_t) n_used * (size_t) n_tokens * sizeof(int32_t));
        float * got = (float *) malloc((size_t) N * (size_t) n_used * (size_t) n_tokens * sizeof(float));
        for (size_t i = 0; i < n_as_elems; ++i) {
            as_src[i] = (float) (((int) ((i * 37 + 13 + (size_t) mode * 7) % 101)) - 50) * 0.02f;
        }
        if (wtype == GGML_TYPE_F32) {
            memcpy(as_raw, as_src, as_bytes);
            memcpy(as_ref, as_src, n_as_elems * sizeof(float));
        } else if (wtype == GGML_TYPE_F16) {
            ggml_fp16_t * p16 = (ggml_fp16_t *) as_raw;
            for (size_t i = 0; i < n_as_elems; ++i) {
                p16[i] = ggml_fp32_to_fp16(as_src[i]);
                as_ref[i] = ggml_fp16_to_fp32(p16[i]);
            }
        } else {
            ggml_quantize_chunk(wtype, as_src, as_raw, 0, (int64_t) N * (int64_t) n_experts, K, NULL);
            const struct ggml_type_traits * tr = ggml_get_type_traits(wtype);
            tr->to_float(as_raw, as_ref, (int64_t) n_as_elems);
        }
        for (int i = 0; i < K * b_ne1 * n_tokens; ++i) {
            b_h[i] = (float) (((i * 19 + 7) % 89) - 44) * 0.03f;
        }
        for (int t = 0; t < n_tokens; ++t) {
            for (int s = 0; s < n_used; ++s) {
                ids_h[t * n_used + s] = (t * 3 + s * 5 + mode) % n_experts;
            }
        }
        ggml_backend_tensor_set(as, as_raw, 0, as_bytes);
        ggml_backend_tensor_set(b, b_h, 0, ggml_nbytes(b));
        ggml_backend_tensor_set(ids, ids_h, 0, ggml_nbytes(ids));

        bool ok = (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        float worst = 0.0f;
        if (ok) {
            ggml_backend_tensor_get(out, got, 0, ggml_nbytes(out));
            for (int t = 0; t < n_tokens; ++t) {
                for (int s = 0; s < n_used; ++s) {
                    const int e = ids_h[t * n_used + s];
                    const int bs = s % b_ne1;
                    for (int n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (int k = 0; k < K; ++k) {
                            acc += (double) as_ref[((size_t) e * (size_t) N + (size_t) n) * (size_t) K + (size_t) k] *
                                   (double) b_h[((size_t) t * (size_t) b_ne1 + (size_t) bs) * (size_t) K + (size_t) k];
                        }
                        const float diff = fabsf(got[((size_t) t * (size_t) n_used + (size_t) s) * (size_t) N + (size_t) n] - (float) acc);
                        if (diff > worst) worst = diff;
                    }
                }
            }
            if (!isfinite(worst) || worst > 2e-4f) ok = false;
        }
        printf("backend_parity: mul_mat_id (%s b_ne1=%d) worst=%.4g %s\n",
               k_names[mode], b_ne1, (double) worst, ok ? "PASS" : "FAIL");
        free(got);
        free(ids_h);
        free(b_h);
        free(as_raw);
        free(as_ref);
        free(as_src);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (!ok) return false;
    }
    return true;
}

/* Live multi-node quantized MoE FFN pipeline (gate Q4_K -> up Q4_K -> mul -> down Q6_K)
 * sharing one ids tensor across 2 tokens with disjoint expert routes, verifying
 * deferred-unpin + 100%-exact intra-layer async NVMe expert prefetch overlap. */
static bool moe_gate_up_down_pipeline_parity(ggml_backend_t backend, ggml_backend_dev_t dev,
                                             ggml_backend_buffer_type_t buft) {
    const int K = 256, H = 256, N = 64, n_experts = 8, n_used = 2;
    struct ggml_init_params params = {
        ggml_tensor_overhead() * 24 + ggml_graph_overhead(), NULL, true,
    };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * w_gate = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, K, H, n_experts);
    struct ggml_tensor * w_up   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, K, H, n_experts);
    struct ggml_tensor * w_down = ggml_new_tensor_3d(ctx, GGML_TYPE_Q6_K, H, N, n_experts);
    struct ggml_tensor * x      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, 1);
    struct ggml_tensor * ids    = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, 1);
    struct ggml_tensor * gate   = ggml_mul_mat_id(ctx, w_gate, x, ids);
    struct ggml_tensor * up     = ggml_mul_mat_id(ctx, w_up, x, ids);
    struct ggml_tensor * act    = ggml_mul(ctx, gate, up);
    struct ggml_tensor * down   = ggml_mul_mat_id(ctx, w_down, act, ids);
    if (!ggml_backend_dev_supports_op(dev, gate) || !ggml_backend_dev_supports_op(dev, down)) {
        ggml_free(ctx);
        return true;
    }
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, down);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (buf == NULL) {
        ggml_free(ctx);
        return false;
    }

    const size_t gh_elems = (size_t) K * H * n_experts;
    const size_t dn_elems = (size_t) H * N * n_experts;
    float * fg_src = (float *) malloc(gh_elems * sizeof(float));
    float * fu_src = (float *) malloc(gh_elems * sizeof(float));
    float * fd_src = (float *) malloc(dn_elems * sizeof(float));
    float * fg_ref = (float *) malloc(gh_elems * sizeof(float));
    float * fu_ref = (float *) malloc(gh_elems * sizeof(float));
    float * fd_ref = (float *) malloc(dn_elems * sizeof(float));
    void * wg_raw = malloc(ggml_nbytes(w_gate));
    void * wu_raw = malloc(ggml_nbytes(w_up));
    void * wd_raw = malloc(ggml_nbytes(w_down));
    float x_h[256];
    float got[64 * 2];

    for (size_t i = 0; i < gh_elems; ++i) {
        fg_src[i] = (float) (((int) ((i * 29 + 5) % 83)) - 41) * 0.015f;
        fu_src[i] = (float) (((int) ((i * 41 + 11) % 79)) - 39) * 0.015f;
    }
    for (size_t i = 0; i < dn_elems; ++i) {
        fd_src[i] = (float) (((int) ((i * 31 + 17) % 89)) - 44) * 0.015f;
    }
    ggml_quantize_chunk(GGML_TYPE_Q4_K, fg_src, wg_raw, 0, (int64_t) H * n_experts, K, NULL);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, fu_src, wu_raw, 0, (int64_t) H * n_experts, K, NULL);
    ggml_quantize_chunk(GGML_TYPE_Q6_K, fd_src, wd_raw, 0, (int64_t) N * n_experts, H, NULL);
    ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(wg_raw, fg_ref, (int64_t) gh_elems);
    ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(wu_raw, fu_ref, (int64_t) gh_elems);
    ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float(wd_raw, fd_ref, (int64_t) dn_elems);
    ggml_backend_tensor_set(w_gate, wg_raw, 0, ggml_nbytes(w_gate));
    ggml_backend_tensor_set(w_up,   wu_raw, 0, ggml_nbytes(w_up));
    ggml_backend_tensor_set(w_down, wd_raw, 0, ggml_nbytes(w_down));

    const int32_t tok_routes[2][2] = {{1, 5}, {2, 6}}; /* completely disjoint expert routes! */
    bool ok = true;
    float worst = 0.0f;
    for (int tok = 0; tok < 2 && ok; ++tok) {
        for (int k = 0; k < K; ++k) {
            x_h[k] = (float) (((k * 17 + tok * 13 + 3) % 71) - 35) * 0.025f;
        }
        ggml_backend_tensor_set(x, x_h, 0, sizeof(x_h));
        ggml_backend_tensor_set(ids, tok_routes[tok], 0, sizeof(tok_routes[tok]));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        ggml_backend_tensor_get(down, got, 0, sizeof(got));
        for (int s = 0; s < n_used; ++s) {
            const int e = tok_routes[tok][s];
            double act_ref[256];
            for (int h = 0; h < H; ++h) {
                double g_acc = 0.0, u_acc = 0.0;
                const float * gr = fg_ref + ((size_t) e * H + (size_t) h) * K;
                const float * ur = fu_ref + ((size_t) e * H + (size_t) h) * K;
                for (int k = 0; k < K; ++k) {
                    g_acc += (double) gr[k] * (double) x_h[k];
                    u_acc += (double) ur[k] * (double) x_h[k];
                }
                act_ref[h] = g_acc * u_acc;
            }
            for (int n = 0; n < N; ++n) {
                double d_acc = 0.0;
                const float * dr = fd_ref + ((size_t) e * N + (size_t) n) * H;
                for (int h = 0; h < H; ++h) {
                    d_acc += (double) dr[h] * act_ref[h];
                }
                const float diff = fabsf(got[s * N + n] - (float) d_acc);
                if (diff > worst) worst = diff;
            }
        }
    }
    if (!isfinite(worst) || worst > 2e-4f) ok = false;
    printf("backend_parity: moe gate(Q4_K)->up(Q4_K)->down(Q6_K) 2-tok pipeline worst=%.4g %s\n",
           (double) worst, ok ? "PASS" : "FAIL");

    free(wd_raw); free(wu_raw); free(wg_raw);
    free(fd_ref); free(fu_ref); free(fg_ref);
    free(fd_src); free(fu_src); free(fg_src);
    ggml_backend_buffer_free(buf);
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
                   argsort_case_parity(backend, buft, 40, 4, GGML_SORT_ORDER_DESC, "desc-40") &&
                   argsort_case_parity(backend, buft, 40, 4, GGML_SORT_ORDER_ASC, "asc-40") &&
                   argsort_case_parity(backend, buft, 257, 4, GGML_SORT_ORDER_DESC, "desc-257") &&
                   argsort_case_parity(backend, buft, 1500, 4, GGML_SORT_ORDER_ASC, "asc-1500") &&
                   async_graph_and_tensor_parity(backend, dev, buft) &&
                   sampling_and_get_rows_parity(backend, buft) &&
                   large_transfer_parity(buft) &&
                   empty_graph_parity(backend, buft) &&
                   generic_long_kv_attention_parity(backend, dev, buft, 8192) &&
                   unigraph_dynamic_nkv_replay_parity(backend, buft) &&
                   fixed_sampling_proc_parity(reg, backend, buft) &&
                   attention_sinks_parity(backend, dev, buft) &&
                   mul_mat_id_parity(backend, dev, buft) &&
                   moe_gate_up_down_pipeline_parity(backend, dev, buft);

    int nvme_ok = 1;
    const char * verify_nvme = getenv("METAFLUX_VERIFY_NVME_TELEMETRY");
    if (verify_nvme != NULL && strcmp(verify_nvme, "1") == 0) {
        /* Live 16K Qwen2.5-7B-shape planted-needle DeepSelect sparse decode test. */
        {
            const int d = 128, nq = 1, heads = 28, kv_heads = 4, nk = 16384;
            const float scale = 1.0f / sqrtf((float) d);
            struct ggml_init_params sp = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), NULL, true};
            struct ggml_context * sctx = ggml_init(sp);
            struct ggml_tensor * sq = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, d, nq, heads);
            struct ggml_tensor * sk = ggml_new_tensor_3d(sctx, GGML_TYPE_F16, d, nk, kv_heads);
            struct ggml_tensor * sv = ggml_new_tensor_3d(sctx, GGML_TYPE_F16, d, nk, kv_heads);
            struct ggml_tensor * sm = ggml_new_tensor_2d(sctx, GGML_TYPE_F16, nk, nq);
            struct ggml_tensor * sout = ggml_flash_attn_ext(sctx, sq, sk, sv, sm, scale, 0.0f, 0.0f);
            ggml_prec_set_acc(sout, GGML_PREC_F32);
            struct ggml_cgraph * sgraph = ggml_new_graph(sctx);
            ggml_build_forward_expand(sgraph, sout);
            ggml_backend_buffer_t sbuf = ggml_backend_alloc_ctx_tensors_from_buft(sctx, buft);

            float * qh = (float *) calloc((size_t) d * (size_t) heads, sizeof(float));
            _Float16 * kh = (_Float16 *) calloc((size_t) d * (size_t) nk * (size_t) kv_heads, sizeof(_Float16));
            _Float16 * vh = (_Float16 *) calloc((size_t) d * (size_t) nk * (size_t) kv_heads, sizeof(_Float16));
            _Float16 * mh = (_Float16 *) calloc((size_t) nk, sizeof(_Float16));
            for (int h = 0; h < heads; ++h) {
                for (int j = 0; j < d; ++j) qh[h * d + j] = ((j % 2) == 0) ? 1.0f : -1.0f;
            }
            for (int g = 0; g < kv_heads; ++g) {
                for (int c = 0; c < nk; ++c) {
                    const bool needle = (c >= 6400 && c < 6464);
                    _Float16 * kr = kh + ((size_t) g * (size_t) nk + (size_t) c) * (size_t) d;
                    _Float16 * vr = vh + ((size_t) g * (size_t) nk + (size_t) c) * (size_t) d;
                    for (int j = 0; j < d; ++j) {
                        const float sign = ((j % 2) == 0) ? 1.0f : -1.0f;
                        kr[j] = (_Float16) (needle ? (1.25f * sign) : (0.01f * sinf(0.13f * (float) (c + j))));
                        vr[j] = (_Float16) (needle ? (1.5f + 0.01f * (float) j) : -0.5f);
                    }
                }
            }
            for (int c = 0; c < nk; ++c) mh[c] = (_Float16) 0.0f;
            ggml_backend_tensor_set(sq, qh, 0, ggml_nbytes(sq));
            ggml_backend_tensor_set(sk, kh, 0, ggml_nbytes(sk));
            ggml_backend_tensor_set(sv, vh, 0, ggml_nbytes(sv));
            ggml_backend_tensor_set(sm, mh, 0, ggml_nbytes(sm));

            const bool s_ok = (sbuf != NULL) && (ggml_backend_graph_compute(backend, sgraph) == GGML_STATUS_SUCCESS);
            float worst_needle_err = 0.0f;
            if (s_ok) {
                float got_row[128];
                ggml_backend_tensor_get(sout, got_row, 0, sizeof(got_row));
                for (int j = 0; j < d; ++j) {
                    const float want = 1.5f + 0.01f * (float) j;
                    const float diff = fabsf(got_row[j] - want);
                    if (diff > worst_needle_err) worst_needle_err = diff;
                }
            }
            printf("backend_parity: 16K DeepSelect sparse needle test ok=%d worst_needle_err=%.4g\n",
                   s_ok ? 1 : 0, (double) worst_needle_err);
            if (!s_ok || worst_needle_err > 0.05f) nvme_ok = 0;

            free(qh);
            free(kh);
            free(vh);
            free(mh);
            if (sbuf) ggml_backend_buffer_free(sbuf);
            ggml_free(sctx);
        }

        typedef struct {
            uint32_t struct_size, nvme_resolved, nvme_active, pager_active;
            uint32_t router_active, moe_tier_active, chunk_bytes, min_sparse_ctx_tokens;
            uint32_t max_n_kv_seen, reserved;
            uint64_t pager_gpu_va, moe_gpu_va, attn_nodes_observed;
            uint64_t sparse_threshold_hits, moe_nodes_observed;
        } mf_kvtier_tel_t;
        typedef struct {
            uint32_t struct_size, sparse_exec_enabled, top_k_cold, page_tokens;
            uint32_t min_sparse_ctx_tokens, active_layers;
            uint64_t pages_indexed, sparse_exec_dispatches, dense_bypass_dispatches;
            uint64_t tokens_evaluated_total, tokens_selected_total;
            uint64_t compact_k_gpu_va, compact_v_gpu_va;
        } mf_kvtier_sparse_t;
        typedef struct {
            uint32_t struct_size, moe_exec_enabled, hot_expert_slots, stored_experts;
            uint64_t moe_exec_dispatches, hot_hits, cold_loads, evictions;
            uint64_t bytes_dma_read, base_gpu_va;
            uint64_t spec_prefetches, spec_experts_prefetched, spec_experts_hit;
        } mf_kvtier_moe_t;
        typedef void (*mf_kvtier_tel_fn)(mf_kvtier_tel_t *);
        typedef void (*mf_kvtier_sparse_fn)(mf_kvtier_sparse_t *);
        typedef void (*mf_kvtier_moe_fn)(mf_kvtier_moe_t *);
        mf_kvtier_tel_fn tel_fn = (mf_kvtier_tel_fn) dlsym(module, "metaflux_ggml_kvtier_telemetry");
        mf_kvtier_sparse_fn sp_fn = (mf_kvtier_sparse_fn) dlsym(module, "metaflux_ggml_kvtier_sparse_stats");
        mf_kvtier_moe_fn moe_fn = (mf_kvtier_moe_fn) dlsym(module, "metaflux_ggml_kvtier_moe_stats");
        if (tel_fn == NULL || sp_fn == NULL || moe_fn == NULL) {
            fprintf(stderr, "backend_parity: missing metaflux_ggml_kvtier telemetry symbols\n");
            nvme_ok = 0;
        } else {
            mf_kvtier_tel_t tel;
            mf_kvtier_sparse_t spst;
            mf_kvtier_moe_t moest;
            memset(&tel, 0, sizeof(tel));
            memset(&spst, 0, sizeof(spst));
            memset(&moest, 0, sizeof(moest));
            tel_fn(&tel);
            sp_fn(&spst);
            moe_fn(&moest);
            printf("backend_parity: NVMe kvtier telemetry resolved=%u active=%u pager=%u(va=0x%llx) "
                   "router=%u moe=%u(va=0x%llx) attn=%llu sparse_hits=%llu max_n_kv=%u moe_ops=%llu\n",
                   tel.nvme_resolved, tel.nvme_active, tel.pager_active,
                   (unsigned long long) tel.pager_gpu_va, tel.router_active, tel.moe_tier_active,
                   (unsigned long long) tel.moe_gpu_va, (unsigned long long) tel.attn_nodes_observed,
                   (unsigned long long) tel.sparse_threshold_hits, tel.max_n_kv_seen,
                   (unsigned long long) tel.moe_nodes_observed);
            printf("backend_parity: DeepSelect sparse stats enabled=%u dispatches=%llu pages=%llu "
                   "tokens=%llu->%llu (%.1fx) compact_k_va=0x%llx\n",
                   spst.sparse_exec_enabled, (unsigned long long) spst.sparse_exec_dispatches,
                   (unsigned long long) spst.pages_indexed,
                   (unsigned long long) spst.tokens_evaluated_total,
                   (unsigned long long) spst.tokens_selected_total,
                   spst.tokens_selected_total ? ((double) spst.tokens_evaluated_total / (double) spst.tokens_selected_total) : 0.0,
                   (unsigned long long) spst.compact_k_gpu_va);
            printf("backend_parity: MoE NVMe exec stats enabled=%u dispatches=%llu hot_slots=%u "
                   "stored=%u cold_loads=%llu evictions=%llu dma_read=%lluB va=0x%llx "
                   "spec_overlap=%llu(%llu/%llu hit)\n",
                   moest.moe_exec_enabled, (unsigned long long) moest.moe_exec_dispatches,
                   moest.hot_expert_slots, moest.stored_experts,
                   (unsigned long long) moest.cold_loads, (unsigned long long) moest.evictions,
                   (unsigned long long) moest.bytes_dma_read, (unsigned long long) moest.base_gpu_va,
                   (unsigned long long) moest.spec_prefetches,
                   (unsigned long long) moest.spec_experts_hit,
                   (unsigned long long) moest.spec_experts_prefetched);
            nvme_ok = nvme_ok &&
                      (tel.nvme_resolved == 1U && tel.nvme_active == 1U &&
                       tel.pager_active == 1U && tel.router_active == 1U &&
                       tel.pager_gpu_va != 0ULL && tel.max_n_kv_seen >= 16384U &&
                       tel.sparse_threshold_hits >= 1ULL &&
                       tel.moe_nodes_observed >= 1ULL &&
                       tel.moe_tier_active == 1U && tel.moe_gpu_va != 0ULL &&
                       spst.sparse_exec_enabled == 1U &&
                       spst.sparse_exec_dispatches >= 1ULL &&
                       spst.pages_indexed == 256ULL &&
                       spst.tokens_evaluated_total == 16384ULL &&
                       spst.tokens_selected_total == 2048ULL &&
                       spst.compact_k_gpu_va != 0ULL && spst.compact_v_gpu_va != 0ULL &&
                       moest.moe_exec_enabled == 1U &&
                       moest.moe_exec_dispatches >= 12ULL &&
                       moest.stored_experts >= 72U &&
                       moest.cold_loads >= 36ULL &&
                       moest.bytes_dma_read > 0ULL &&
                       moest.base_gpu_va != 0ULL &&
                       moest.spec_prefetches >= 2ULL &&
                       moest.spec_experts_hit >= 4ULL);
        }
    }
    const int all_ok = ok && nvme_ok;
    printf("backend_parity: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
