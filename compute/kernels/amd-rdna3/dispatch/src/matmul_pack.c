/* W4/W8 weight packing (CPU multi-threaded and GPU direct) and weight release. */
#include "matmul_internal.h"

#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

static inline float f16_bits(uint16_t bits) {
    _Float16 half;
    memcpy(&half, &bits, sizeof(half));
    return (float) half;
}

static uint16_t f32_to_f16_bits(float value) {
    _Float16 half = (_Float16) value;
    uint16_t bits;
    memcpy(&bits, &half, sizeof(bits));
    return bits;
}

static void mf_pack_column(const float *values, uint32_t k, uint32_t n, uint32_t col,
                           uint32_t *packed, uint16_t *scales) {
    for (uint32_t g = 0; g < k / MF_W_GROUP_SIZE; ++g) {
        const uint32_t base = g * MF_W_GROUP_SIZE;
        float max_abs = 0.0f;
        for (uint32_t i = 0; i < MF_W_GROUP_SIZE; ++i) {
            const float magnitude = fabsf(values[base + i]);
            if (magnitude > max_abs) {
                max_abs = magnitude;
            }
        }
        const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
        scales[(size_t) g * n + col] = f32_to_f16_bits(scale);

        for (uint32_t i = 0; i < MF_W_GROUP_SIZE; i += 4) {
            uint32_t word = 0;
            for (uint32_t p = 0; p < 4; ++p) {
                long quantized = lroundf(values[base + i + p] / scale);
                if (quantized > 127) {
                    quantized = 127;
                }
                if (quantized < -127) {
                    quantized = -127;
                }
                word |= ((uint32_t) (uint8_t) (int8_t) quantized) << (8U * p);
            }
            packed[(size_t) ((base + i) / 4U) * n + col] = word;
        }
    }
}

static bool mf_pack_column_w4(const float *values, uint32_t k, uint32_t n, uint32_t col,
                              uint32_t *packed, uint16_t *scales) {
    for (uint32_t g = 0; g < k / MF_W_GROUP_SIZE; ++g) {
        const uint32_t base = g * MF_W_GROUP_SIZE;
        float scale;
        if (!mf_w4_scale(values + base, MF_W_GROUP_SIZE, &scale)) return false;
        const uint16_t sc_bits = f32_to_f16_bits(scale);
        scales[(size_t) g * n + col] = sc_bits;
        const float sc_f16 = f16_bits(sc_bits);

        for (uint32_t i = 0; i < MF_W_GROUP_SIZE; i += 8) {
            uint32_t word = 0;
            for (uint32_t p = 0; p < 8; ++p) {
                long quantized = mf_w4_quantize(values[base + i + p], sc_f16);
                word |= ((uint32_t) (quantized + 8) & 0x0FU) << (4U * p);
            }
            packed[(size_t) ((base + i) / 8U) * n + col] = word;
        }
    }
    return true;
}

bool mf_compute_weights_are_w4(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *value = getenv("MF_METAFLUX_WEIGHTS");
        cached = (value != NULL && strcmp(value, "w8") == 0) ? 0 : 1;
    }
    return cached == 1;
}

typedef struct {
    const char *source;
    size_t row_stride;
    uint32_t k, n;
    uint32_t col_begin, col_end;
    bool w4;
    mf_compute_decode_row decode;
    uint32_t *packed;
    uint16_t *scales;
    bool ok;
} mf_pack_task;

static void *mf_pack_worker(void *arg) {
    mf_pack_task *t = (mf_pack_task *)arg;
    const uint32_t k = t->k, n = t->n;
    const uint32_t groups = k / MF_W_GROUP_SIZE;
    const uint32_t words_per_col = k / (t->w4 ? 8U : 4U);
    enum { TILE_C = 32U };
    float *rows = malloc((size_t)TILE_C * k * sizeof(float));
    uint32_t *tile_packed = malloc((size_t)words_per_col * TILE_C * sizeof(uint32_t));
    uint16_t *tile_scales = malloc((size_t)groups * TILE_C * sizeof(uint16_t));
    if (!rows || !tile_packed || !tile_scales) {
        free(rows); free(tile_packed); free(tile_scales);
        t->ok = false;
        return NULL;
    }
    bool ok = true;
    for (uint32_t cb = t->col_begin; ok && cb < t->col_end; cb += TILE_C) {
        const uint32_t cnt = (cb + TILE_C <= t->col_end) ? TILE_C : (t->col_end - cb);
        for (uint32_t c = 0; c < cnt; ++c) {
            t->decode(t->source + (size_t)(cb + c) * t->row_stride, rows + (size_t)c * k, k);
        }
        if (t->w4) {
            for (uint32_t c = 0; ok && c < cnt; ++c) {
                ok = mf_pack_column_w4(rows + (size_t)c * k, k, cnt, c, tile_packed, tile_scales);
            }
        } else {
            for (uint32_t c = 0; c < cnt; ++c) {
                mf_pack_column(rows + (size_t)c * k, k, cnt, c, tile_packed, tile_scales);
            }
        }
        if (!ok) break;
        for (uint32_t g = 0; g < groups; ++g) {
            memcpy(t->scales + (size_t)g * n + cb, tile_scales + (size_t)g * cnt, cnt * sizeof(uint16_t));
        }
        for (uint32_t w = 0; w < words_per_col; ++w) {
            memcpy(t->packed + (size_t)w * n + cb, tile_packed + (size_t)w * cnt, cnt * sizeof(uint32_t));
        }
    }
    free(rows); free(tile_packed); free(tile_scales);
    t->ok = ok;
    return NULL;
}

bool mf_compute_pack_weight(const void *source, size_t row_stride, uint32_t k, uint32_t n,
                            mf_compute_decode_row decode, mf_compute_weight *weight) {
    if (!weight || !source || !decode || !k || k % 256U || !n || n % MF_W_ROW_TILE || n > 262144U) return false;
    const mf_rdna3_device_ops *dev = mf_rdna3_get_device_ops();
    const uint64_t generation = dev->generation();
    if (!generation) return false;
    memset(weight, 0, sizeof(*weight));
    weight->generation = generation;
    weight->k = k; weight->n = n; weight->w4 = mf_compute_weights_are_w4();
    weight->packed_bytes = (size_t)(k / (weight->w4 ? 8U : 4U)) * n * sizeof(uint32_t);
    weight->scales_bytes = (size_t)(k / MF_W_GROUP_SIZE) * n * sizeof(uint16_t);
    if (dev->alloc_raw(weight->packed_bytes, &weight->packed_host, &weight->packed_va) != 0) return false;
    if (dev->alloc_raw(weight->scales_bytes, &weight->scales_host, &weight->scales_va) != 0) {
        mf_compute_release_weight(weight); return false;
    }
    enum { MAX_PACK_THREADS = 8U };
    uint32_t n_threads = (n >= 512U && k >= 1024U) ? MAX_PACK_THREADS : 1U;
    const uint32_t cols_per = ((n / n_threads) + 31U) & ~31U;
    if (cols_per == 0U) n_threads = 1U;
    mf_pack_task tasks[MAX_PACK_THREADS];
    pthread_t tids[MAX_PACK_THREADS];
    uint32_t active = 0U;
    for (uint32_t t = 0; t < n_threads; ++t) {
        const uint32_t cb = t * cols_per;
        if (cb >= n) break;
        const uint32_t ce = (t + 1U == n_threads || cb + cols_per > n) ? n : (cb + cols_per);
        tasks[active] = (mf_pack_task){
            (const char *)source, row_stride, k, n, cb, ce, weight->w4, decode,
            (uint32_t *)weight->packed_host, (uint16_t *)weight->scales_host, false
        };
        ++active;
    }
    if (active <= 1U) {
        mf_pack_worker(&tasks[0]);
    } else {
        uint32_t spawned = 0U;
        for (uint32_t t = 1U; t < active; ++t) {
            if (pthread_create(&tids[t], NULL, mf_pack_worker, &tasks[t]) == 0) {
                ++spawned;
            } else {
                mf_pack_worker(&tasks[t]);
                tids[t] = (pthread_t)0;
            }
        }
        mf_pack_worker(&tasks[0]);
        for (uint32_t t = 1U; t < active; ++t) {
            if (spawned && tids[t]) pthread_join(tids[t], NULL);
        }
    }
    for (uint32_t t = 0; t < active; ++t) {
        if (!tasks[t].ok) {
            mf_compute_release_weight(weight);
            return false;
        }
    }
    return true;
}

bool mf_compute_pack_weight_gpu(uint32_t src_format, uint64_t src_va, size_t row_stride,
                                uint32_t k, uint32_t n, mf_compute_weight *weight) {
    static int gpu_pack_cached = -1;
    if (gpu_pack_cached < 0) {
        const char *env = getenv("MF_METAFLUX_GPU_PACK");
        gpu_pack_cached = (!env || strcmp(env, "0") != 0) ? 1 : 0;
    }
    if (gpu_pack_cached == 0 || !weight || !src_va || !k || k % 256U ||
        !n || n % MF_W_ROW_TILE || n > 262144U || !mf_compute_weights_are_w4()) {
        return false;
    }
    const char *kname = (src_format == MF_PACK_SRC_Q4_K) ? "pack_q4k_to_w4"
                      : (src_format == MF_PACK_SRC_Q6_K) ? "pack_q6k_to_w4" : NULL;
    if (!kname) return false;
    const size_t min_stride = (size_t)(k / 256U) * (src_format == MF_PACK_SRC_Q4_K ? 144U : 210U);
    if (row_stride < min_stride) return false;
    const mf_rdna3_device_ops *dev = mf_rdna3_get_device_ops();
    const uint64_t generation = dev->generation();
    if (!generation) return false;
    const uint64_t kernel = dev->get_kernel_object(kname);
    if (!kernel) return false;

    memset(weight, 0, sizeof(*weight));
    weight->generation = generation;
    weight->k = k;
    weight->n = n;
    weight->w4 = true;
    weight->packed_bytes = (size_t)(k / 8U) * n * sizeof(uint32_t);
    weight->scales_bytes = (size_t)(k / MF_W_GROUP_SIZE) * n * sizeof(uint16_t);
    if (dev->alloc_raw(weight->packed_bytes, &weight->packed_host, &weight->packed_va) != 0) {
        return false;
    }
    if (dev->alloc_raw(weight->scales_bytes, &weight->scales_host, &weight->scales_va) != 0) {
        mf_compute_release_weight(weight);
        return false;
    }
    struct {
        uint64_t packed, scales_out, src;
        uint32_t k, n;
        uint64_t row_stride;
    } args = {weight->packed_va, weight->scales_va, src_va, k, n, (uint64_t)row_stride};
    const uint32_t gx = ((n + 255U) / 256U) * 256U;
    const uint32_t gy = k / 32U;
    const bool graph_async = mf_queue_is_graph_async();
    const bool ok = mf_queue_enqueue_flags(kernel, &args, sizeof(args), gx, gy, 1U,
                                           256U, 1U, 1U, 0U, 0U);
    const bool drained = (!ok || !graph_async) ? mf_queue_flush() : true;
    if (!ok || !drained) {
        mf_compute_release_weight(weight);
        return false;
    }
    return true;
}

void mf_compute_release_weight(mf_compute_weight *weight) {
    if (!weight) return;
    const mf_rdna3_device_ops *dev = mf_rdna3_get_device_ops();
    if (weight->generation == dev->generation()) {
        if (weight->packed_host) (void)dev->free(weight->packed_host, weight->packed_bytes);
        if (weight->scales_host) (void)dev->free(weight->scales_host, weight->scales_bytes);
    }
    memset(weight, 0, sizeof(*weight));
}
