#define _POSIX_C_SOURCE 200809L
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-quants.h"

#include <dlfcn.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef bool (*decode_fn)(const void *, int8_t *, float *, float *, uint32_t);

static bool check_affine(ggml_backend_t backend, ggml_backend_buffer_type_t buft, void *module,
                         enum ggml_type type, int m, int n, int k) {
    struct ggml_init_params params = {
        .mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2,
        .no_alloc = true,
    };
    struct ggml_context *ctx = ggml_init(params);
    struct ggml_tensor *w = ggml_new_tensor_2d(ctx, type, k, n);
    ggml_set_name(w, type == GGML_TYPE_Q6_K ? "output.weight" : "blk.0.attn_q.weight");
    struct ggml_tensor *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    struct ggml_tensor *o = ggml_mul_mat(ctx, w, a);
    struct ggml_cgraph *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, o);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buffer || !ggml_backend_supports_op(backend, o)) {
        if (buffer) ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return false;
    }

    float *row = (float *) malloc((size_t) k * sizeof(float));
    float *deq = (float *) malloc((size_t) n * (size_t) k * sizeof(float));
    int8_t *codes = (int8_t *) malloc((size_t) k);
    float *sc = (float *) malloc((size_t) (k / 16) * sizeof(float));
    float *off = (float *) malloc((size_t) (k / 16) * sizeof(float));
    decode_fn decode = (decode_fn) dlsym(
        module, type == GGML_TYPE_Q6_K ? "mf_decode_affine_q6k" : "mf_decode_affine_q4k");
    if (!decode || !row || !deq || !codes || !sc || !off) {
        free(row); free(deq); free(codes); free(sc); free(off);
        ggml_backend_buffer_free(buffer); ggml_free(ctx);
        return false;
    }

    bool ok = true;
    double roundtrip = 0.0;
    double worst = 0.0;
    for (int c = 0; c < n; ++c) {
        for (int i = 0; i < k; ++i) {
            row[i] = 0.6f * sinf((float) i * 0.17f + (float) c * 0.31f) +
                     0.2f * cosf((float) i * 0.03f - (float) c * 0.41f) +
                     (float) (c % 3 - 1) * 0.07f;
        }
        void *dst = (char *) w->data + (size_t) c * w->nb[1];
        if (type == GGML_TYPE_Q4_K) {
            quantize_row_q4_K_ref(row, dst, k);
            dequantize_row_q4_K(dst, deq + (size_t) c * (size_t) k, k);
        } else {
            quantize_row_q6_K_ref(row, dst, k);
            dequantize_row_q6_K(dst, deq + (size_t) c * (size_t) k, k);
        }
        ok = decode(dst, codes, sc, off, (uint32_t) k) && ok;
        for (int i = 0; i < k; ++i) {
            roundtrip = fmax(roundtrip,
                             fabs((double) (sc[i / 16] * (float) codes[i] + off[i / 16]) -
                                  (double) deq[(size_t) c * (size_t) k + (size_t) i]));
        }
    }

    for (int r = 0; r < m; ++r) {
        for (int i = 0; i < k; ++i) {
            ((float *) a->data)[(size_t) r * (size_t) k + (size_t) i] =
                0.31f * sinf((float) i * 0.23f + (float) r * 0.71f) +
                0.11f * cosf((float) i * 0.07f);
        }
    }

    for (int repeat = 0; repeat < 2; ++repeat) {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            ok = false;
            break;
        }
        for (int r = 0; r < m; ++r) {
            for (int c = 0; c < n; ++c) {
                double want = 0.0;
                for (int i = 0; i < k; ++i) {
                    want += (double) ((float *) a->data)[(size_t) r * (size_t) k + (size_t) i] *
                            (double) deq[(size_t) c * (size_t) k + (size_t) i];
                }
                double got = (double) ((float *) o->data)[(size_t) r * (size_t) n + (size_t) c];
                if (!isfinite(got)) ok = false;
                worst = fmax(worst, fabs(got - want) / fmax(1.0, fabs(want)));
            }
        }
    }

    ok = ok && roundtrip == 0.0 && worst <= 1e-4;
    printf("{\"type\":\"%s\",\"m\":%d,\"n\":%d,\"k\":%d,\"roundtrip_max\":%.9g,\"worst_error\":%.9g,\"passed\":%s}\n",
           ggml_type_name(type), m, n, k, roundtrip, worst, ok ? "true" : "false");

    free(row);
    free(deq);
    free(codes);
    free(sc);
    free(off);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    setenv("MF_METAFLUX_GPU_COMPUTE", "1", 1);
    setenv("MF_METAFLUX_ASYNC", "0", 1);

    void *module = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!module) {
        fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    ggml_backend_reg_t (*init)(void) = (ggml_backend_reg_t (*)(void)) dlsym(module, "ggml_backend_init");
    ggml_backend_reg_t reg = init ? init() : NULL;
    if (!reg || !ggml_backend_reg_dev_count(reg)) return 1;

    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_t backend = ggml_backend_dev_init(dev, NULL);
    if (!backend) return 1;
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    bool ok = true;
    const int rows[] = {1, 2, 4, 6, 8, 15, 16, 64, 128};
    for (int t = 0; t < 2; ++t) {
        const enum ggml_type qtype = t ? GGML_TYPE_Q6_K : GGML_TYPE_Q4_K;
        for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
            ok = check_affine(backend, buft, module, qtype, rows[i], 128, 512) && ok;
        }
    }
    /* Split-K and grid tail shapes matching real LM-head / projection geometry. */
    ok = check_affine(backend, buft, module, GGML_TYPE_Q6_K, 1, 8320, 256) && ok;
    ok = check_affine(backend, buft, module, GGML_TYPE_Q6_K, 1, 32896, 256) && ok;
    ok = check_affine(backend, buft, module, GGML_TYPE_Q4_K, 1, 512, 3584) && ok;
    ok = check_affine(backend, buft, module, GGML_TYPE_Q6_K, 1, 512, 3584) && ok;
    ok = check_affine(backend, buft, module, GGML_TYPE_Q4_K, 40, 512, 512) && ok;
    ok = check_affine(backend, buft, module, GGML_TYPE_Q6_K, 40, 512, 512) && ok;
    ok = check_affine(backend, buft, module, GGML_TYPE_Q6_K, 64, 256, 512) && ok;
    ok = check_affine(backend, buft, module, GGML_TYPE_Q4_K, 64, 256, 512) && ok;

    /* Verify dynamic affine weight cache holds >16 simultaneous live weights (no static cache[16] ceiling). */
    {
        enum { kSimWeights = 24 };
        struct ggml_context * ctxs[kSimWeights];
        ggml_backend_buffer_t bufs[kSimWeights];
        memset(ctxs, 0, sizeof(ctxs));
        memset(bufs, 0, sizeof(bufs));
        bool dyn_ok = true;
        const int m = 1, n = 128, k = 256;
        float row[256];
        float deq[128 * 256];
        for (int wi = 0; wi < kSimWeights && dyn_ok; ++wi) {
            struct ggml_init_params p = {
                .mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2,
                .no_alloc = true,
            };
            ctxs[wi] = ggml_init(p);
            struct ggml_tensor * w = ggml_new_tensor_2d(ctxs[wi], GGML_TYPE_Q4_K, k, n);
            char wname[64];
            snprintf(wname, sizeof(wname), "blk.0.sim_%d.weight", wi);
            ggml_set_name(w, wname);
            struct ggml_tensor * a = ggml_new_tensor_2d(ctxs[wi], GGML_TYPE_F32, k, m);
            struct ggml_tensor * o = ggml_mul_mat(ctxs[wi], w, a);
            struct ggml_cgraph * g = ggml_new_graph(ctxs[wi]);
            ggml_build_forward_expand(g, o);
            bufs[wi] = ggml_backend_alloc_ctx_tensors_from_buft(ctxs[wi], buft);
            if (!bufs[wi] || !ggml_backend_supports_op(backend, o)) {
                dyn_ok = false;
                break;
            }
            for (int c = 0; c < n; ++c) {
                for (int i = 0; i < k; ++i) {
                    row[i] = 0.4f * sinf((float) (i + wi * 7) * 0.13f + (float) c * 0.19f);
                }
                void * dst = (char *) w->data + (size_t) c * w->nb[1];
                quantize_row_q4_K_ref(row, dst, k);
                dequantize_row_q4_K(dst, deq + (size_t) c * (size_t) k, k);
            }
            for (int i = 0; i < k; ++i) {
                ((float *) a->data)[i] = 0.25f * cosf((float) (i + wi) * 0.11f);
            }
            if (ggml_backend_graph_compute(backend, g) != GGML_STATUS_SUCCESS) {
                dyn_ok = false;
                break;
            }
            for (int c = 0; c < n; ++c) {
                double want = 0.0;
                for (int i = 0; i < k; ++i) {
                    want += (double) ((float *) a->data)[i] * (double) deq[(size_t) c * (size_t) k + (size_t) i];
                }
                double got = (double) ((float *) o->data)[c];
                if (!isfinite(got) || fabs(got - want) / fmax(1.0, fabs(want)) > 1e-4) {
                    dyn_ok = false;
                    break;
                }
            }
        }
        printf("{\"case\":\"dynamic-affine-24-simultaneous\",\"passed\":%s}\n", dyn_ok ? "true" : "false");
        for (int wi = 0; wi < kSimWeights; ++wi) {
            if (bufs[wi]) ggml_backend_buffer_free(bufs[wi]);
            if (ctxs[wi]) ggml_free(ctxs[wi]);
        }
        ok = ok && dyn_ok;
    }

    /* Verify fused RMSNorm+mul -> FP16 single-WMMA affine CoopMat parity (Q4_K & Q6_K, M=8/16/64/256). */
    for (int t = 0; t < 2; ++t) {
        const enum ggml_type qtype = t ? GGML_TYPE_Q6_K : GGML_TYPE_Q4_K;
        const int f16_rows[4] = {8, 16, 64, 256};
        const int f16_cols[4] = {256, 256, 256, 2304};
        const int f16_ks[4]   = {512, 512, 512, 256};
        for (int ri = 0; ri < 4; ++ri) {
            const int m = f16_rows[ri], n = f16_cols[ri], k = f16_ks[ri];
            struct ggml_init_params p = {
                .mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2,
                .no_alloc = true,
            };
            struct ggml_context * c = ggml_init(p);
            struct ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, m);
            struct ggml_tensor * g = ggml_new_tensor_1d(c, GGML_TYPE_F32, k);
            struct ggml_tensor * w = ggml_new_tensor_2d(c, qtype, k, n);
            ggml_set_name(w, t ? "output.weight" : "blk.0.attn_q.weight");
            struct ggml_tensor * rn = ggml_rms_norm(c, x, 1e-6f);
            struct ggml_tensor * xn = ggml_mul(c, rn, g);
            struct ggml_tensor * o = ggml_mul_mat(c, w, xn);
            struct ggml_cgraph * gr = ggml_new_graph(c);
            ggml_build_forward_expand(gr, o);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(c, buft);
            float * row = (float *) malloc((size_t) k * sizeof(float));
            float * deq = (float *) malloc((size_t) n * (size_t) k * sizeof(float));
            bool f16_ok = (buf != NULL && row != NULL && deq != NULL);
            if (f16_ok) {
                for (int col = 0; col < n; ++col) {
                    for (int i = 0; i < k; ++i) {
                        row[i] = 0.5f * sinf((float) i * 0.17f + (float) col * 0.31f) +
                                 0.15f * cosf((float) i * 0.05f - (float) col * 0.29f);
                    }
                    void * dst = (char *) w->data + (size_t) col * w->nb[1];
                    if (qtype == GGML_TYPE_Q4_K) {
                        quantize_row_q4_K_ref(row, dst, k);
                        dequantize_row_q4_K(dst, deq + (size_t) col * (size_t) k, k);
                    } else {
                        quantize_row_q6_K_ref(row, dst, k);
                        dequantize_row_q6_K(dst, deq + (size_t) col * (size_t) k, k);
                    }
                }
                for (int i = 0; i < k; ++i) {
                    ((float *) g->data)[i] = 0.8f + 0.4f * sinf((float) i * 0.13f);
                }
                for (int r = 0; r < m; ++r) {
                    for (int i = 0; i < k; ++i) {
                        ((float *) x->data)[(size_t) r * (size_t) k + (size_t) i] =
                            0.35f * sinf((float) i * 0.21f + (float) r * 0.53f) +
                            0.12f * cosf((float) i * 0.09f);
                    }
                }
                f16_ok = (ggml_backend_graph_compute(backend, gr) == GGML_STATUS_SUCCESS);
                double worst = 0.0;
                double worst_f16 = 0.0;
                for (int r = 0; r < m && f16_ok; ++r) {
                    double ss = 0.0;
                    for (int i = 0; i < k; ++i) {
                        const double v = (double) ((float *) x->data)[(size_t) r * (size_t) k + (size_t) i];
                        ss += v * v;
                    }
                    const double inv = 1.0 / sqrt(ss / (double) k + 1e-6);
                    const float inv_f = (float) inv;
                    for (int i = 0; i < k; ++i) {
                        row[i] = (((float *) x->data)[(size_t) r * (size_t) k + (size_t) i] * inv_f) *
                                 ((float *) g->data)[i];
                    }
                    for (int col = 0; col < n; ++col) {
                        double want = 0.0;
                        double want_f16 = 0.0;
                        for (int i = 0; i < k; ++i) {
                            const double wi = (double) deq[(size_t) col * (size_t) k + (size_t) i];
                            want += (double) row[i] * wi;
                            want_f16 += (double) ((_Float16) row[i]) * (double) ((_Float16) wi);
                        }
                        const double got = (double) ((float *) o->data)[(size_t) r * (size_t) n + (size_t) col];
                        if (!isfinite(got)) f16_ok = false;
                        worst = fmax(worst, fabs(got - want) / fmax(1.0, fabs(want)));
                        worst_f16 = fmax(worst_f16, fabs(got - want_f16) / fmax(1.0, fabs(want_f16)));
                    }
                }
                f16_ok = f16_ok && worst_f16 <= 1e-4;
                printf("{\"case\":\"fused-f16-%s\",\"m\":%d,\"n\":%d,\"k\":%d,\"worst_f64\":%.9g,\"worst_f16\":%.9g,\"passed\":%s}\n",
                       ggml_type_name(qtype), m, n, k, worst, worst_f16, f16_ok ? "true" : "false");
            }
            free(row);
            free(deq);
            if (buf) ggml_backend_buffer_free(buf);
            ggml_free(c);
            ok = ok && f16_ok;
        }
    }

    /* Verify fused affine Q4_K Gate+Up+SwiGLU -> direct FP16 -> Q6_K ffn_down parity across all
     * CoopMat tile sizes (BM={16,32,64,128}, including non-multiple edge tiles M=8 and M=200). */
    {
        const int ffn_rows[5] = {8, 16, 32, 64, 200};
        const int ffn_ns[5]   = {256, 256, 256, 256, 2304};
        const int k = 256;
        for (int ri = 0; ri < 5; ++ri) {
            const int m = ffn_rows[ri];
            const int n = ffn_ns[ri];
            struct ggml_init_params p = {
                .mem_size = ggml_tensor_overhead() * 24 + ggml_graph_overhead() * 2,
                .no_alloc = true,
            };
            struct ggml_context * c = ggml_init(p);
            struct ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, k, m);
            struct ggml_tensor * g = ggml_new_tensor_1d(c, GGML_TYPE_F32, k);
            struct ggml_tensor * wg = ggml_new_tensor_2d(c, GGML_TYPE_Q4_K, k, n);
            struct ggml_tensor * wu = ggml_new_tensor_2d(c, GGML_TYPE_Q4_K, k, n);
            struct ggml_tensor * wd = ggml_new_tensor_2d(c, GGML_TYPE_Q6_K, n, k);
            ggml_set_name(wg, "blk.0.ffn_gate.weight");
            ggml_set_name(wu, "blk.0.ffn_up.weight");
            ggml_set_name(wd, "blk.0.ffn_down.weight");
            struct ggml_tensor * rn = ggml_rms_norm(c, x, 1e-6f);
            struct ggml_tensor * xn = ggml_mul(c, rn, g);
            struct ggml_tensor * gate = ggml_mul_mat(c, wg, xn);
            struct ggml_tensor * up = ggml_mul_mat(c, wu, xn);
            struct ggml_tensor * glu = ggml_swiglu_split(c, gate, up);
            struct ggml_tensor * o = ggml_mul_mat(c, wd, glu);
            struct ggml_cgraph * gr = ggml_new_graph(c);
            ggml_build_forward_expand(gr, o);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(c, buft);
            const int row_cap = (n > k) ? n : k;
            float * row = (float *) malloc((size_t) row_cap * sizeof(float));
            float * deq_g = (float *) malloc((size_t) n * (size_t) k * sizeof(float));
            float * deq_u = (float *) malloc((size_t) n * (size_t) k * sizeof(float));
            float * deq_d = (float *) malloc((size_t) k * (size_t) n * sizeof(float));
            float * mid_f16 = (float *) malloc((size_t) n * sizeof(float));
            bool ffn_ok = (buf != NULL && row != NULL && deq_g != NULL && deq_u != NULL &&
                           deq_d != NULL && mid_f16 != NULL);
            if (ffn_ok) {
                for (int col = 0; col < n; ++col) {
                    for (int i = 0; i < k; ++i) {
                        row[i] = 0.45f * sinf((float) i * 0.19f + (float) col * 0.27f) +
                                 0.13f * cosf((float) i * 0.07f - (float) col * 0.23f);
                    }
                    void * dg = (char *) wg->data + (size_t) col * wg->nb[1];
                    quantize_row_q4_K_ref(row, dg, k);
                    dequantize_row_q4_K(dg, deq_g + (size_t) col * (size_t) k, k);

                    for (int i = 0; i < k; ++i) {
                        row[i] = 0.41f * cosf((float) i * 0.13f + (float) col * 0.31f) -
                                 0.17f * sinf((float) i * 0.05f + (float) col * 0.19f);
                    }
                    void * du = (char *) wu->data + (size_t) col * wu->nb[1];
                    quantize_row_q4_K_ref(row, du, k);
                    dequantize_row_q4_K(du, deq_u + (size_t) col * (size_t) k, k);
                }
                for (int col = 0; col < k; ++col) {
                    for (int i = 0; i < n; ++i) {
                        row[i] = 0.39f * sinf((float) i * 0.11f - (float) col * 0.29f) +
                                 0.14f * cosf((float) i * 0.09f + (float) col * 0.17f);
                    }
                    void * dd = (char *) wd->data + (size_t) col * wd->nb[1];
                    quantize_row_q6_K_ref(row, dd, n);
                    dequantize_row_q6_K(dd, deq_d + (size_t) col * (size_t) n, n);
                }
                for (int i = 0; i < k; ++i) {
                    ((float *) g->data)[i] = 0.85f + 0.35f * sinf((float) i * 0.11f);
                }
                for (int r = 0; r < m; ++r) {
                    for (int i = 0; i < k; ++i) {
                        ((float *) x->data)[(size_t) r * (size_t) k + (size_t) i] =
                            0.33f * sinf((float) i * 0.23f + (float) r * 0.47f) +
                            0.11f * cosf((float) i * 0.07f - (float) r * 0.13f);
                    }
                }
                ffn_ok = (ggml_backend_graph_compute(backend, gr) == GGML_STATUS_SUCCESS);
                double worst_l1 = 0.0;
                for (int r = 0; r < m && ffn_ok; ++r) {
                    double ss = 0.0;
                    for (int i = 0; i < k; ++i) {
                        const double v = (double) ((float *) x->data)[(size_t) r * (size_t) k + (size_t) i];
                        ss += v * v;
                    }
                    const float inv_f = (float) (1.0 / sqrt(ss / (double) k + 1e-6));
                    for (int i = 0; i < k; ++i) {
                        row[i] = (float) ((_Float16) ((((float *) x->data)[(size_t) r * (size_t) k + (size_t) i] * inv_f) *
                                                      ((float *) g->data)[i]));
                    }
                    for (int c_idx = 0; c_idx < n; ++c_idx) {
                        double sg = 0.0;
                        double su = 0.0;
                        for (int i = 0; i < k; ++i) {
                            sg += (double) row[i] * (double) ((_Float16) deq_g[(size_t) c_idx * (size_t) k + (size_t) i]);
                            su += (double) row[i] * (double) ((_Float16) deq_u[(size_t) c_idx * (size_t) k + (size_t) i]);
                        }
                        const double sw = (sg / (1.0 + exp(-sg))) * su;
                        mid_f16[c_idx] = (float) ((_Float16) sw);
                    }
                    for (int col = 0; col < k; ++col) {
                        double want = 0.0;
                        double l1 = 0.0;
                        for (int i = 0; i < n; ++i) {
                            const double term = (double) mid_f16[i] * (double) ((_Float16) deq_d[(size_t) col * (size_t) n + (size_t) i]);
                            want += term;
                            l1 += fabs(term);
                        }
                        const double got = (double) ((float *) o->data)[(size_t) r * (size_t) k + (size_t) col];
                        if (!isfinite(got)) ffn_ok = false;
                        worst_l1 = fmax(worst_l1, fabs(got - want) / fmax(1.0, l1));
                    }
                }
                ffn_ok = ffn_ok && worst_l1 <= 1e-4;
                printf("{\"case\":\"fused-ffn-affine-q4k-swiglu-q6k\",\"m\":%d,\"n\":%d,\"k\":%d,\"worst_l1\":%.9g,\"passed\":%s}\n",
                       m, n, k, worst_l1, ffn_ok ? "true" : "false");
            }
            free(row);
            free(deq_g);
            free(deq_u);
            free(deq_d);
            free(mid_f16);
            if (buf) ggml_backend_buffer_free(buf);
            ggml_free(c);
            ok = ok && ffn_ok;
        }
    }

    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
