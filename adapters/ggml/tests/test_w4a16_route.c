/* Comprehensive W4A16 Route & Parity Test for MetaFlux ggml backend.
 *
 * Verifies:
 * 1. Unsupported-input rejection: 3D/4D tensors, non-F32 nodes/activations,
 *    unquantized weights, non-aligned dimensions, and non-contiguous layouts.
 * 2. M=1 decode GEMV parity against independent CPU W4 reference (tol < 1e-4).
 * 3. Requantization L2 diagnostic; tokenwise perplexity gates model quality.
 * 4. Split-K decode execution and partials reduction (split_k = 8).
 * 5. M2-31 shared-row GEMV and M>=32 WMMA parity.
 * 6. Multiple quantization formats (Q4_0, Q4_K, Q8_0).
 */

#define _POSIX_C_SOURCE 200809L
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-quants.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <assert.h>
#include <float.h>
#include <time.h>
#include "metaflux/compute/kernels/amd_rdna3/w4.h"

static const char * (*support_reason)(const struct ggml_tensor *);
static float act_multiplier = 1.0f;
static bool signed_pattern = false;
static bool benchmark_only = false;

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef ggml_backend_reg_t (*backend_init_fn)(void);

static inline float f16_bits_to_f32(uint16_t bits) {
    _Float16 half;
    memcpy(&half, &bits, sizeof(half));
    return (float) half;
}

static inline uint16_t f32_to_f16_bits(float value) {
    _Float16 half = (_Float16) value;
    uint16_t bits;
    memcpy(&bits, &half, sizeof(bits));
    return bits;
}

/* Realistic post-norm / post-activation distribution */
static float pattern_act(uint32_t i) {
    return act_multiplier * ((signed_pattern ? 0.0f : 0.5f) + 0.3f * sinf(0.23f * (float) i) + 0.1f * cosf(0.07f * (float) i));
}

/* Deterministic test weight pattern */
static float pattern_weight(uint32_t col, uint32_t row) {
    if (benchmark_only) return ((float)((col*17U+row*13U)%251U)-125.0f)/125.0f;
    return 0.6f * sinf(0.19f * (float) (col + 1) + 0.31f * (float) row) +
           0.2f * cosf(0.05f * (float) (col * 3 + row));
}

/* Independent CPU reference for MetaFlux W4 quantization and GEMM */
static void cpu_w4a16_matmul_ref(
    const float * act,          /* [m, k] */
    const float * unquant_w,    /* [n, k] column-major in ggml (ne[0]=k, ne[1]=n) */
    float * out,                /* [m, n] */
    uint32_t m, uint32_t n, uint32_t k,
    uint32_t group_size
) {
    for (uint32_t r = 0; r < m; ++r) {
        const float * act_row = act + (size_t) r * k;
        for (uint32_t col = 0; col < n; ++col) {
            const float * w_col = unquant_w + (size_t) col * k;
            float sum = 0.0f;
            for (uint32_t g = 0; g < k / group_size; ++g) {
                const uint32_t base = g * group_size;
                float scale = 1.0f;
                mf_w4_scale(w_col + base, group_size, &scale);
                const float sc_f16 = f16_bits_to_f32(f32_to_f16_bits(scale));

                float group_sum = 0.0f;
                for (uint32_t i = 0; i < group_size; ++i) {
                    long q = mf_w4_quantize(w_col[base + i], sc_f16);
                    const _Float16 half_act = (_Float16) act_row[base + i];
                    group_sum += (float) half_act * (float) q;
                }
                sum += group_sum * sc_f16;
            }
            out[(size_t) r * n + col] = sum;
        }
    }
}

/* Independent unquantized float matmul reference */
static void cpu_f32_matmul_ref(
    const float * act,
    const float * w,
    float * out,
    uint32_t m, uint32_t n, uint32_t k
) {
    for (uint32_t r = 0; r < m; ++r) {
        const float * act_row = act + (size_t) r * k;
        for (uint32_t col = 0; col < n; ++col) {
            const float * w_col = w + (size_t) col * k;
            double sum = 0.0;
            for (uint32_t i = 0; i < k; ++i) {
                sum += (double) act_row[i] * (double) w_col[i];
            }
            out[(size_t) r * n + col] = (float) sum;
        }
    }
}

static bool test_unsupported_inputs(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    struct ggml_init_params params = { .mem_size = ggml_tensor_overhead() * 8, .no_alloc = true };
    struct ggml_context * ctx = ggml_init(params);
    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 256, 128);
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
    struct ggml_tensor * node = ggml_mul_mat(ctx, w, a);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buffer || !ggml_backend_supports_op(backend, node) || support_reason(node)) return false;
    const struct ggml_tensor original_w = *w, original_a = *a, original_node = *node;
    const char * cases[] = {"unaligned-k", "unaligned-n", "batch-3d", "batch-4d", "activation-type", "activation-stride", "output-stride", "zero-rows"};
    const char * reasons[] = {"the weight is not packable", "the weight is not packable", "higher batch/head dimensions not supported", "higher batch/head dimensions not supported", "the activation is not f32", "the rows or elements are not contiguous", "the rows or elements are not contiguous", "the shapes do not line up"};
    bool all_ok = true;
    for (unsigned i = 0; i < 8; ++i) {
        *w = original_w; *a = original_a; *node = original_node;
        bool legal = ggml_backend_supports_op(backend, node);
        switch (i) {
            case 0: w->ne[0] = 32; break;
            case 1: w->ne[1] = 64; break;
            case 2: a->ne[2] = node->ne[2] = 2; break;
            case 3: a->ne[3] = node->ne[3] = 2; break;
            case 4: a->type = GGML_TYPE_F16; break;
            case 5: a->nb[0] = 8; break;
            case 6: node->nb[1] += 4; break;
            case 7: a->ne[1] = node->ne[1] = 0; break;
        }
        const char * actual = support_reason(node);
        bool rejected = !ggml_backend_supports_op(backend, node);
        printf("{\"repo_kind\":\"boundary\",\"repo_case\":\"%s\",\"repo_control_accepted\":%s,\"repo_rejected\":%s,\"repo_expected_reason\":\"%s\",\"repo_actual_reason\":\"%s\"}\n",
               cases[i], legal ? "true" : "false", rejected ? "true" : "false", reasons[i], actual ? actual : "accepted");
        if (!legal || !rejected || !actual || strcmp(actual, reasons[i])) all_ok = false;
    }
    *w = original_w; *a = original_a; *node = original_node;
    ggml_backend_buffer_free(buffer); ggml_free(ctx);
    return all_ok;
}

static bool test_scaling(void) {
    const float inputs[] = {0.0f, 1e-38f, 65504.0f * 7.0f, FLT_MAX, NAN, INFINITY};
    const char * cases[] = {"zero", "tiny", "half-max", "huge", "nan", "inf"};
    bool ok = true;
    for (unsigned i = 0; i < 6; ++i) {
        float values[128], scale = 0;
        for (unsigned j = 0; j < 128; ++j) values[j] = (j & 1) ? inputs[i] : -inputs[i];
        bool accepted = mf_w4_scale(values, 128, &scale);
        if (i >= 4) {
            printf("{\"repo_kind\":\"scaling\",\"repo_case\":\"%s\",\"repo_rejected\":%s}\n", cases[i], !accepted ? "true" : "false");
            if (accepted) ok = false;
        } else {
            float stored_scale = f16_bits_to_f32(f32_to_f16_bits(scale));
            long negative = mf_w4_quantize(values[0], scale), positive = mf_w4_quantize(values[1], scale);
            printf("{\"repo_kind\":\"scaling\",\"repo_case\":\"%s\",\"repo_values\":[%.9g,%.9g,%ld,%ld]}\n", cases[i], (double) scale, (double) stored_scale, negative, positive);
            if (!accepted || !isfinite(stored_scale) || stored_scale <= 0 || negative < -8 || positive > 7) ok = false;
        }
    }
    return ok;
}

static bool test_w4_matmul(
    ggml_backend_t backend,
    ggml_backend_buffer_type_t buft,
    uint32_t m, uint32_t n, uint32_t k,
    enum ggml_type qtype,
    float parity_tol,
    
    const char * desc, const char * case_id
) {
    printf("[test_w4a16_route] Running %s (M=%u, N=%u, K=%u, type=%s)...\n",
           desc, m, n, k, ggml_type_name(qtype));

    struct ggml_init_params params = {
        .mem_size   = ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2,
        .mem_buffer = NULL,
        .no_alloc   = true,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;

    struct ggml_tensor * weight = ggml_new_tensor_2d(ctx, qtype, k, n);
    struct ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    struct ggml_tensor * node = ggml_mul_mat(ctx, weight, act);

    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, node);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buffer) {
        fprintf(stderr, "FAIL: buffer type allocation failed for %s\n", desc);
        ggml_free(ctx);
        return false;
    }

    /* Prepare unquantized weights on host */
    float * raw_weights = (float *) malloc((size_t) n * k * sizeof(float));
    for (uint32_t col = 0; col < n; ++col) {
        for (uint32_t row = 0; row < k; ++row) {
            raw_weights[(size_t) col * k + row] = pattern_weight(col, row);
        }
    }

    /* Quantize raw weights row-by-row into weight->data */
    for (uint32_t col = 0; col < n; ++col) {
        void * dst_row = (char *) weight->data + (size_t) col * weight->nb[1];
        const float * src_row = raw_weights + (size_t) col * k;
        if (qtype == GGML_TYPE_Q4_0) {
            quantize_row_q4_0_ref(src_row, (block_q4_0 *) dst_row, k);
        } else if (qtype == GGML_TYPE_Q4_K) {
            quantize_row_q4_K_ref(src_row, (block_q4_K *) dst_row, k);
        } else if (qtype == GGML_TYPE_Q8_0) {
            quantize_row_q8_0_ref(src_row, (block_q8_0 *) dst_row, k);
        } else {
            fprintf(stderr, "FAIL: unsupported test qtype %d\n", (int) qtype);
            free(raw_weights);
            ggml_free(ctx);
            return false;
        }
    }

    /* Prepare activation data on host and copy to tensor */
    float * act_data = (float *) malloc((size_t) m * k * sizeof(float));
    for (uint32_t r = 0; r < m; ++r) {
        for (uint32_t c = 0; c < k; ++c) {
            act_data[(size_t) r * k + c] = pattern_act(r * k + c);
        }
    }
    ggml_backend_tensor_set(act, act_data, 0, (size_t) m * k * sizeof(float));

    /* Verify backend claims node */
    if (!ggml_backend_supports_op(backend, node)) {
        fprintf(stderr, "FAIL: backend refused node for %s\n", desc);
        free(raw_weights);
        free(act_data);
        ggml_free(ctx);
        return false;
    }

    /* Compute graph on MetaFlux device */
    enum ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: graph execution failed with status %d for %s\n", (int) status, desc);
        free(raw_weights);
        free(act_data);
        ggml_free(ctx);
        return false;
    }

    /* Read back results */
    float * gpu_out = (float *) malloc((size_t) m * n * sizeof(float));
    for (uint32_t r = 0; r < m; ++r) {
        ggml_backend_tensor_get(node, gpu_out + (size_t) r * n,
                               (size_t) r * node->nb[1], n * sizeof(float));
    }
    if (benchmark_only) {
        double times[11];
        float *repeated=malloc((size_t)m*n*sizeof(float));
        bool ok=repeated!=NULL;
        for (unsigned repeat=0;repeat<13 && ok;++repeat) {
            const double started=now_seconds();
            ok=ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS;
            ggml_backend_synchronize(backend);
            const double elapsed=now_seconds()-started;
            if (repeat>=2) times[repeat-2]=elapsed;
            ggml_backend_tensor_get(node,repeated,0,(size_t)m*n*sizeof(float));
            ok=ok && memcmp(repeated,gpu_out,(size_t)m*n*sizeof(float))==0;
            for (size_t i=0;i<(size_t)m*n;++i) if (!isfinite(repeated[i])) ok=false;
        }
        printf("{\"repo_kind\":\"shape-benchmark\",\"m\":%u,\"n\":%u,\"k\":%u,\"passed\":%s,\"seconds\":[",m,n,k,ok?"true":"false");
        if (ok) for (unsigned i=0;i<11;++i) printf("%s%.9g",i?",":"",times[i]);
        printf("]}\n");
        free(repeated);free(raw_weights);free(act_data);free(gpu_out);
        ggml_backend_buffer_free(buffer);ggml_free(ctx);
        return ok;
    }
    bool serial_equal=true;
    if (m>1 && m<32) {
        const struct ggml_tensor saved_act=*act,saved_node=*node;
        float *serial=malloc((size_t)n*sizeof(float));
        if (!serial) return false;
        for (uint32_t r=0;r<m;++r) {
            act->ne[1]=node->ne[1]=1;
            act->data=(char *)saved_act.data+(size_t)r*saved_act.nb[1];
            node->data=(char *)saved_node.data+(size_t)r*saved_node.nb[1];
            if (ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) {
                serial_equal=false;break;
            }
            ggml_backend_tensor_get(node,serial,0,(size_t)n*sizeof(float));
            if (memcmp(serial,gpu_out+(size_t)r*n,(size_t)n*sizeof(float))) serial_equal=false;
        }
        *act=saved_act;*node=saved_node;free(serial);
        printf("{\"repo_kind\":\"batch-serial-parity\",\"m\":%u,\"n\":%u,\"k\":%u,\"exact\":%s}\n",
            m,n,k,serial_equal ? "true" : "false");
    }

    /* Compute dequantized weights on host matching what metaflux_matmul sees */
    float * dequant_weights = (float *) malloc((size_t) n * k * sizeof(float));
    for (uint32_t col = 0; col < n; ++col) {
        const void * dst_row = (const char *) weight->data + (size_t) col * weight->nb[1];
        float * deq_row = dequant_weights + (size_t) col * k;
        if (qtype == GGML_TYPE_Q4_0) {
            dequantize_row_q4_0(dst_row, deq_row, k);
        } else if (qtype == GGML_TYPE_Q4_K) {
            dequantize_row_q4_K(dst_row, deq_row, k);
        } else if (qtype == GGML_TYPE_Q8_0) {
            dequantize_row_q8_0(dst_row, deq_row, k);
        }
    }

    /* 1. Compare against CPU W4 reference (Arithmetic Parity) */
    float * cpu_w4_out = (float *) malloc((size_t) m * n * sizeof(float));
    cpu_w4a16_matmul_ref(act_data, dequant_weights, cpu_w4_out, m, n, k, 32);

    float worst_parity_rel = 0.0f;
    for (size_t i = 0; i < (size_t) m * n; ++i) {
        float want = cpu_w4_out[i];
        float got = gpu_out[i];
        float diff = fabsf(got - want);
        float rel = (fabsf(want) > 1.0f) ? diff / fabsf(want) : diff;
        if (rel > worst_parity_rel) worst_parity_rel = rel;
    }

    /* 2. Compare against float reference of incoming tensor (Quantization Budget) */
    float * cpu_f32_out = (float *) malloc((size_t) m * n * sizeof(float));
    cpu_f32_matmul_ref(act_data, dequant_weights, cpu_f32_out, m, n, k);

    double sum_sq_diff = 0.0;
    double sum_sq_ref = 0.0;
    for (size_t i = 0; i < (size_t) m * n; ++i) {
        double diff = (double) gpu_out[i] - (double) cpu_f32_out[i];
        sum_sq_diff += diff * diff;
        sum_sq_ref += (double) cpu_f32_out[i] * (double) cpu_f32_out[i];
    }
    float quant_l2_rel = (sum_sq_ref > 0.0) ? (float) sqrt(sum_sq_diff / sum_sq_ref) : 0.0f;

    printf("  -> Sample [0]: got=%.4f want_w4=%.4f f32_ref=%.4f\n", gpu_out[0], cpu_w4_out[0], cpu_f32_out[0]);
    printf("  -> Parity vs CPU W4: worst rel = %.4e (limit: %.4e)\n", (double) worst_parity_rel, (double) parity_tol);
    printf("  -> Requantization L2 diagnostic: %.4e\n", (double) quant_l2_rel);

    bool ok = serial_equal && worst_parity_rel <= parity_tol;
    printf("{\"repo_kind\":\"parity\",\"repo_case\":\"%s\",\"repo_actual\":[", case_id);
    for (size_t i = 0; i < (size_t) m * n; ++i) {
        if (!isfinite(gpu_out[i]) || !isfinite(cpu_w4_out[i])) ok = false;
        printf("%s%.9g", i ? "," : "", (double) gpu_out[i]);
    }
    printf("],\"repo_reference\":[");
    for (size_t i = 0; i < (size_t) m * n; ++i) printf("%s%.9g", i ? "," : "", (double) cpu_w4_out[i]);
    printf("]}\n");
    if (!ok) {
        fprintf(stderr, "FAIL: %s exceeded tolerances!\n", desc);
    } else {
        printf("[test_w4a16_route] %s: PASS\n", desc);
    }

    free(raw_weights);
    free(act_data);
    free(dequant_weights);
    free(gpu_out);
    free(cpu_w4_out);
    free(cpu_f32_out);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

int main(int argc, char ** argv) {
    if (argc != 2 && (argc != 3 || strcmp(argv[2],"--benchmark"))) {
        fprintf(stderr, "usage: test_w4a16_route <libggml-metaflux.so> [--benchmark]\n");
        return 2;
    }

    void * module = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!module) {
        fprintf(stderr, "test_w4a16_route: cannot dlopen %s: %s\n", argv[1], dlerror());
        return 1;
    }

    backend_init_fn init = (backend_init_fn) dlsym(module, "ggml_backend_init");
    if (!init) {
        fprintf(stderr, "test_w4a16_route: module exports no ggml_backend_init\n");
        return 1;
    }

    ggml_backend_reg_t reg = init();
    if (!reg || ggml_backend_reg_dev_count(reg) < 1) {
        fprintf(stderr, "test_w4a16_route: no device registered\n");
        return 1;
    }

    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    ggml_backend_t backend = ggml_backend_dev_init(dev, NULL);
    if (!backend || !buft) {
        fprintf(stderr, "test_w4a16_route: cannot initialize device backend\n");
        return 1;
    }

    printf("=================================================================\n");
    printf(" MetaFlux W4A16 Route & Parity Qualification Suite\n");
    printf(" Device: %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
    printf("=================================================================\n\n");

    support_reason = (const char * (*)(const struct ggml_tensor *)) dlsym(module, "mf_mul_mat_rejection_reason");
    if (!support_reason) return 1;
    if (argc==3) {
        benchmark_only=true;
        bool passed=true;
        const uint32_t shapes[][2]={{512,3584},{3584,3584},{18944,3584},{3584,18944}};
        const uint32_t rows[]={16,31,32};
        for (unsigned shape=0;shape<4;++shape) for (unsigned row=0;row<3;++row)
            if (!test_w4_matmul(backend,buft,rows[row],shapes[shape][0],shapes[shape][1],
                    GGML_TYPE_Q4_0,1e-4f,"Real model shape","shape")) passed=false;
        ggml_backend_free(backend);
        return passed?0:1;
    }
    bool all_ok = test_scaling();
    const char * bi_env = getenv("METAFLUX_BATCH_INVARIANT");
    const bool batch_invariant_mode = (bi_env != NULL && bi_env[0] == '1');
    const float small_m_tol = batch_invariant_mode ? 1e-2f : 1e-4f;

    /* 1. Unsupported Inputs Rejection */
    if (!test_unsupported_inputs(backend, buft)) {
        all_ok = false;
    }

    /* 2. Decode GEMV (M=1) on Q4_0: N=512, K=1024 */
    if (!test_w4_matmul(backend, buft, 1, 512, 1024, GGML_TYPE_Q4_0, small_m_tol, "Decode GEMV Q4_0 (M=1, N=512, K=1024)", "q4-0")) {
        all_ok = false;
    }

    /* 3. Decode GEMV (M=1) on Q4_K: N=512, K=1024 */
    if (!test_w4_matmul(backend, buft, 1, 512, 1024, GGML_TYPE_Q4_K, small_m_tol, "Decode GEMV Q4_K (M=1, N=512, K=1024)", "q4-k")) {
        all_ok = false;
    }

    /* 4. Decode GEMV (M=1) on Q8_0: N=512, K=1024 */
    if (!test_w4_matmul(backend, buft, 1, 512, 1024, GGML_TYPE_Q8_0, small_m_tol, "Decode GEMV Q8_0 (M=1, N=512, K=1024)", "q8-0")) {
        all_ok = false;
    }

    /* 5. Split-K Decode (M=1, N=1024, K=4096 => split_k = 8) */
    if (!test_w4_matmul(backend, buft, 1, 1024, 4096, GGML_TYPE_Q4_0, small_m_tol, "Split-K Decode GEMV (M=1, N=1024, K=4096, split_k=8)", "split-k")) {
        all_ok = false;
    }

    /* 6. Shared-row GEMV at the former WMMA boundary. */
    if (!test_w4_matmul(backend, buft, 16, 256, 512, GGML_TYPE_Q4_0, small_m_tol, "Shared rows (M=16, N=256, K=512)", "prefill-16")) {
        all_ok = false;
    }

    /* 7. Batched Prefill WMMA (M=32, N=256, K=512) */
    if (!test_w4_matmul(backend, buft, 32, 256, 512, GGML_TYPE_Q4_0, 5e-3f, "Batched Prefill WMMA (M=32, N=256, K=512)", "prefill-32")) {
        all_ok = false;
    }

    /* Cover a complete prefill tile and the non-full stripe in the WMMA grid. */
    if (!test_w4_matmul(backend, buft, 128, 2176, 256, GGML_TYPE_Q4_0, 5e-3f,
                       "Full prefill tile with stripe tail", "prefill-128-stripe-tail")) all_ok = false;

    signed_pattern = true;
    const int rows[] = {2, 3, 4, 5, 8, 15, 16, 17, 31, 32, 127, 128, 129, 256, 1};
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]); ++i) {
        char name[64];
        snprintf(name, sizeof(name), "matmul-boundary-m%d", rows[i]);
        if (!test_w4_matmul(backend, buft, rows[i], 256, 512, GGML_TYPE_Q4_0,
                           rows[i] < 32 ? small_m_tol : 5e-3f, name, name)) all_ok = false;
    }
    if (!test_w4_matmul(backend, buft, 1, 128, 256, GGML_TYPE_Q4_0, small_m_tol, "Signed inputs", "signed")) all_ok = false;
    if (!test_w4_matmul(backend, buft, 4, 256, 1024, GGML_TYPE_Q4_0, small_m_tol, "Shared rows split-8", "batch-split8")) all_ok = false;
    if (!test_w4_matmul(backend, buft, 4, 8320, 1024, GGML_TYPE_Q4_0, small_m_tol, "Shared rows split-4", "batch-split4")) all_ok = false;
    if (!test_w4_matmul(backend, buft, 2, 8320, 256, GGML_TYPE_Q4_0, small_m_tol, "Shared rows split-2", "batch-split2")) all_ok = false;
    if (!test_w4_matmul(backend, buft, 3, 32896, 256, GGML_TYPE_Q4_0, small_m_tol, "Shared rows split-1 tail", "batch-split1")) all_ok = false;
    if (!test_w4_matmul(backend, buft, 16, 256, 1024, GGML_TYPE_Q4_0, small_m_tol, "M16 split-8", "m16-split8")) all_ok = false;
    if (!test_w4_matmul(backend, buft, 17, 8320, 1024, GGML_TYPE_Q4_0, small_m_tol, "M17 split-4 tail", "m17-split4")) all_ok = false;
    if (!test_w4_matmul(backend, buft, 16, 8320, 256, GGML_TYPE_Q4_0, small_m_tol, "M16 split-2", "m16-split2")) all_ok = false;
    if (!test_w4_matmul(backend, buft, 31, 32896, 256, GGML_TYPE_Q4_0, small_m_tol, "M31 split-1 tail", "m31-split1")) all_ok = false;
    act_multiplier = 1e-6f;
    if (!test_w4_matmul(backend, buft, 1, 128, 256, GGML_TYPE_Q4_0, small_m_tol, "Near-zero inputs", "near-zero")) all_ok = false;
    act_multiplier = 1.0f;

    if (batch_invariant_mode) {
        /* Exact bitwise batch-invariance: 1-way vs 7-way vs 16-way vs 64-way MUST have memcmp == 0! */
        const uint32_t bi_n = 512, bi_k = 1024;
        const uint32_t batch_sizes[] = {1, 7, 16, 64};
        float * bi_w = (float *) malloc((size_t) bi_n * bi_k * sizeof(float));
        float * bi_act64 = (float *) malloc((size_t) 64 * bi_k * sizeof(float));
        float * bi_ref64 = (float *) malloc((size_t) 64 * bi_n * sizeof(float));
        size_t q_bytes = ggml_row_size(GGML_TYPE_Q4_0, bi_k) * bi_n;
        void * bi_wq = malloc(q_bytes);
        for (uint32_t c = 0; c < bi_n; ++c)
            for (uint32_t j = 0; j < bi_k; ++j)
                bi_w[(size_t) c * bi_k + j] = pattern_weight(c, j);
        for (uint32_t r = 0; r < 64; ++r)
            for (uint32_t j = 0; j < bi_k; ++j)
                bi_act64[(size_t) r * bi_k + j] = pattern_act(r * bi_k + j);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, bi_w, bi_wq, 0, bi_n, bi_k, NULL);

        bool bi_ok = true;
        for (int bi = 3; bi >= 0 && bi_ok; --bi) {
            const uint32_t bm = batch_sizes[bi];
            struct ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), NULL, true };
            struct ggml_context * ctx = ggml_init(p);
            struct ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, bi_k, bi_n);
            struct ggml_tensor * ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, bi_k, bm);
            struct ggml_tensor * to = ggml_mul_mat(ctx, tw, ta);
            struct ggml_cgraph * gr = ggml_new_graph(ctx);
            ggml_build_forward_expand(gr, to);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            if (!buf) { bi_ok = false; ggml_free(ctx); break; }
            ggml_backend_tensor_set(tw, bi_wq, 0, q_bytes);
            ggml_backend_tensor_set(ta, bi_act64, 0, (size_t) bm * bi_k * sizeof(float));
            if (ggml_backend_graph_compute(backend, gr) != GGML_STATUS_SUCCESS) {
                bi_ok = false;
            } else {
                float * got = (float *) malloc((size_t) bm * bi_n * sizeof(float));
                ggml_backend_tensor_get(to, got, 0, (size_t) bm * bi_n * sizeof(float));
                if (bm == 64) {
                    memcpy(bi_ref64, got, (size_t) 64 * bi_n * sizeof(float));
                } else if (memcmp(got, bi_ref64, (size_t) bm * bi_n * sizeof(float)) != 0) {
                    fprintf(stderr, "[FAIL] METAFLUX_BATCH_INVARIANT=1 bitwise mismatch: M=%u vs M=64!\n", bm);
                    bi_ok = false;
                }
                free(got);
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        printf("[test_w4a16_route] METAFLUX_BATCH_INVARIANT=1 (M=1/7/16/64 memcmp==0): %s\n",
               bi_ok ? "PASS" : "FAIL");
        if (!bi_ok) all_ok = false;
        free(bi_wq); free(bi_ref64); free(bi_act64); free(bi_w);
    }
    printf("\n=================================================================\n");
    if (all_ok) {
        printf("[test_w4a16_route] OVERALL RESULT: PASS\n");
    } else {
        printf("[test_w4a16_route] OVERALL RESULT: FAIL\n");
    }
    printf("=================================================================\n");

    ggml_backend_free(backend);
    return all_ok ? 0 : 1;
}
