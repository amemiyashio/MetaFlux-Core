/* Regression test for W4 prefill activation scratch padding.
 *
 * Verifies contract revision 7:
 * When m < tiled_m, the tail padding region of the activation scratch buffer
 * must be deterministically zeroed every time, even when the buffer was
 * previously dirtied by a large-M dispatch, and repeated runs must produce
 * identical results.
 */

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-quants.h"

#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <assert.h>

typedef ggml_backend_reg_t (*backend_init_fn)(void);
typedef const void * (*scratch_ptr_fn)(size_t *);

static float pattern_weight(uint32_t col, uint32_t row) {
    return 0.6f * sinf(0.19f * (float) (col + 1) + 0.31f * (float) row) +
           0.2f * cosf(0.05f * (float) (col * 3 + row));
}

static float pattern_act(uint32_t i) {
    return 0.5f + 0.3f * sinf(0.23f * (float) i) + 0.1f * cosf(0.07f * (float) i);
}

static bool run_matmul_dispatch(
    ggml_backend_t backend,
    ggml_backend_buffer_type_t buft,
    uint32_t m, uint32_t n, uint32_t k,
    float * out_result
) {
    struct ggml_init_params params = {
        .mem_size   = ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2,
        .mem_buffer = NULL,
        .no_alloc   = true,
    };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) return false;

    struct ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, k, n);
    struct ggml_tensor * act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    struct ggml_tensor * node = ggml_mul_mat(ctx, weight, act);

    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, node);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    if (!buffer) {
        ggml_free(ctx);
        return false;
    }

    /* Fill weight */
    float * raw_weights = (float *) malloc((size_t) n * k * sizeof(float));
    if (!raw_weights) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return false;
    }
    for (uint32_t col = 0; col < n; ++col) {
        for (uint32_t row = 0; row < k; ++row) {
            raw_weights[(size_t) col * k + row] = pattern_weight(col, row);
        }
        void * dst_row = (char *) weight->data + (size_t) col * weight->nb[1];
        const float * src_row = raw_weights + (size_t) col * k;
        quantize_row_q4_0_ref(src_row, (block_q4_0 *) dst_row, k);
    }
    free(raw_weights);

    /* Fill activation */
    float * act_data = (float *) malloc((size_t) m * k * sizeof(float));
    if (!act_data) {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return false;
    }
    for (size_t i = 0; i < (size_t) m * k; ++i) {
        act_data[i] = pattern_act((uint32_t) i);
    }
    ggml_backend_tensor_set(act, act_data, 0, (size_t) m * k * sizeof(float));
    free(act_data);

    if (!ggml_backend_supports_op(backend, node)) {
        fprintf(stderr, "scratch_padding_regression: backend does not support node\n");
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return false;
    }

    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "scratch_padding_regression: compute failed\n");
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
        return false;
    }

    if (out_result) {
        ggml_backend_tensor_get(node, out_result, 0, (size_t) m * n * sizeof(float));
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: metaflux_scratch_padding_regression <libggml-metaflux.so>\n");
        return 2;
    }

    void * module = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!module) {
        fprintf(stderr, "cannot dlopen %s: %s\n", argv[1], dlerror());
        return 1;
    }

    backend_init_fn init = (backend_init_fn) dlsym(module, "ggml_backend_init");
    scratch_ptr_fn get_scratch = (scratch_ptr_fn) dlsym(module, "mf_activation_scratch_ptr");
    if (!init || !get_scratch) {
        fprintf(stderr, "missing exported symbols from backend\n");
        return 1;
    }

    ggml_backend_reg_t reg = init();
    if (!reg || ggml_backend_reg_dev_count(reg) < 1) {
        fprintf(stderr, "no device registered\n");
        return 1;
    }

    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    ggml_backend_t backend = ggml_backend_dev_init(dev, NULL);
    if (!backend || !buft) {
        fprintf(stderr, "failed to initialize backend device\n");
        return 1;
    }

    const uint32_t n = 256;
    const uint32_t k = 512;
    const uint32_t large_m = 128;
    const uint32_t test_m = 40;
    const uint32_t tiled_m = 128;

    float * out_run1 = (float *) malloc((size_t) test_m * n * sizeof(float));
    float * out_run2 = (float *) malloc((size_t) test_m * n * sizeof(float));
    if (!out_run1 || !out_run2) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }

    printf("=================================================================\n");
    printf(" MetaFlux Activation Scratch Padding Regression Test (Contract v7)\n");
    printf("=================================================================\n");

    /* Iteration 1:
     * Step 1: Run large M=128 to dirty the scratch buffer up to 128*k elements. */
    printf("[Iteration 1] Step 1: Running large M=%u to populate full tile...\n", large_m);
    if (!run_matmul_dispatch(backend, buft, large_m, n, k, NULL)) {
        fprintf(stderr, "FAIL: large M dispatch failed\n");
        return 1;
    }

    size_t scratch_cap = 0;
    const uint16_t * scratch_fp16 = (const uint16_t *) get_scratch(&scratch_cap);
    if (!scratch_fp16 || scratch_cap < (size_t) tiled_m * k * sizeof(uint16_t)) {
        fprintf(stderr, "FAIL: invalid scratch capacity: %zu\n", scratch_cap);
        return 1;
    }

    /* Verify that rows 40..127 contain non-zero data from large M run */
    bool has_dirty = false;
    for (size_t i = (size_t) test_m * k; i < (size_t) tiled_m * k; ++i) {
        if (scratch_fp16[i] != 0) {
            has_dirty = true;
            break;
        }
    }
    if (!has_dirty) {
        fprintf(stderr, "FAIL: large M run did not populate tail rows\n");
        return 1;
    }
    printf("  -> Verified scratch tail rows 40..127 contain dirty data.\n");

    /* Step 2: Run test M=40. Scratch tail must be deterministically zeroed. */
    printf("[Iteration 1] Step 2: Running test M=%u...\n", test_m);
    if (!run_matmul_dispatch(backend, buft, test_m, n, k, out_run1)) {
        fprintf(stderr, "FAIL: test M=40 dispatch failed\n");
        return 1;
    }

    scratch_fp16 = (const uint16_t *) get_scratch(&scratch_cap);
    size_t non_zero_count = 0;
    for (size_t i = (size_t) test_m * k; i < (size_t) tiled_m * k; ++i) {
        if (scratch_fp16[i] != 0) {
            non_zero_count++;
        }
    }
    if (non_zero_count > 0) {
        fprintf(stderr, "FAIL: scratch padding region contains %zu non-zero halfwords!\n", non_zero_count);
        return 1;
    }
    printf("  -> PASS: All %u padding elements (rows 40..127) are deterministically 0x0000.\n",
           (tiled_m - test_m) * k);

    /* Iteration 2:
     * Step 3: Run large M=128 again to dirty the scratch buffer once more. */
    printf("[Iteration 2] Step 3: Running large M=%u to re-dirty scratch...\n", large_m);
    if (!run_matmul_dispatch(backend, buft, large_m, n, k, NULL)) {
        fprintf(stderr, "FAIL: re-dirty large M dispatch failed\n");
        return 1;
    }

    /* Step 4: Run test M=40 again. Scratch tail must be zeroed again, and output must match run 1. */
    printf("[Iteration 2] Step 4: Running test M=%u for consistency check...\n", test_m);
    if (!run_matmul_dispatch(backend, buft, test_m, n, k, out_run2)) {
        fprintf(stderr, "FAIL: second test M=40 dispatch failed\n");
        return 1;
    }

    scratch_fp16 = (const uint16_t *) get_scratch(&scratch_cap);
    non_zero_count = 0;
    for (size_t i = (size_t) test_m * k; i < (size_t) tiled_m * k; ++i) {
        if (scratch_fp16[i] != 0) {
            non_zero_count++;
        }
    }
    if (non_zero_count > 0) {
        fprintf(stderr, "FAIL: iteration 2 scratch padding region contains %zu non-zero halfwords!\n", non_zero_count);
        return 1;
    }
    printf("  -> PASS: All %u padding elements are deterministically 0x0000 on iteration 2.\n",
           (tiled_m - test_m) * k);

    /* Compare outputs */
    float worst_diff = 0.0f;
    for (size_t i = 0; i < (size_t) test_m * n; ++i) {
        if (!isfinite(out_run1[i]) || !isfinite(out_run2[i])) {
            fprintf(stderr, "FAIL: non-finite output at element %zu (run1=%.4g, run2=%.4g)\n",
                    i, (double) out_run1[i], (double) out_run2[i]);
            return 1;
        }
        float diff = fabsf(out_run1[i] - out_run2[i]);
        if (diff > worst_diff) {
            worst_diff = diff;
        }
    }
    if (worst_diff != 0.0f) {
        fprintf(stderr, "FAIL: outputs between runs differ (worst diff=%.6e)!\n", (double) worst_diff);
        return 1;
    }
    printf("  -> PASS: Output results are 100%% bitwise identical between runs (worst diff=0.0).\n");

    printf("\n=================================================================\n");
    printf(" RESULT: PASS (Scratch padding is deterministically zero and consistent)\n");
    printf("=================================================================\n");

    free(out_run1);
    free(out_run2);
    ggml_backend_free(backend);
    return 0;
}
