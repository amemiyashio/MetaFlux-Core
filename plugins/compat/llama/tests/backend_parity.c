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
    const int ok = worst_abs < 1e-5f;
    printf("backend_parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
