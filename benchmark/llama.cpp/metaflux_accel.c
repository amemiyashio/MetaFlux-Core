#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdbool.h>
#include <pthread.h>
#include <unistd.h>
#include <immintrin.h>

// Forward declarations of GGML types matching libggml-base.so ABI
struct ggml_compute_params {
    int ith;
    int nth;
    void * wdata;
    size_t wsize;
};

struct ggml_tensor {
    uint32_t type;
    uint32_t backend;
    void* buffer;
    int64_t ne[4];
    size_t nb[4];
    uint32_t op;
    int32_t op_params[16];
    int32_t flags;
    struct ggml_tensor* src[10];
    void* view_src;
    size_t view_offs;
    void* data;
    char name[64];
};

typedef void (*dequant_row_fn)(const void* x, float* y, int64_t k);
typedef void (*forward_mul_mat_fn)(void* params, void* tensor);

typedef int (*metaflux_gemm_fn)(
    uint32_t m, uint32_t n, uint32_t k,
    const uint16_t* a_host, const uint16_t* b_host, float* c_host,
    double* out_latency_ms, double* out_tflops);
typedef int (*metaflux_init_fn)(const char* hsaco_path);
typedef void* (*metaflux_alloc_weight_fn)(size_t bytes, uint64_t* out_gpu_va);

static forward_mul_mat_fn real_mul_mat = NULL;
static metaflux_init_fn metaflux_init = NULL;
static metaflux_gemm_fn metaflux_gemm = NULL;
static metaflux_alloc_weight_fn metaflux_alloc_weight = NULL;

// Direct dequantize functions
static dequant_row_fn fn_q4_K = NULL;
static dequant_row_fn fn_q5_K = NULL;
static dequant_row_fn fn_q6_K = NULL;
static dequant_row_fn fn_q8_0 = NULL;
static dequant_row_fn fn_q4_0 = NULL;
static dequant_row_fn fn_q4_1 = NULL;
static dequant_row_fn fn_q5_0 = NULL;
static dequant_row_fn fn_q5_1 = NULL;
static dequant_row_fn fn_q2_K = NULL;
static dequant_row_fn fn_q3_K = NULL;

static pthread_mutex_t g_accel_mutex = PTHREAD_MUTEX_INITIALIZER;
static bool g_initialized = false;
static uint64_t g_gpu_dispatch_count = 0;
static double g_gpu_total_tflops = 0.0;
static double g_gpu_total_latency_ms = 0.0;

// Weight Matrix Cache Structure
#define WEIGHT_CACHE_CAPACITY 256

struct WeightCacheEntry {
    void* src_data;
    uint32_t k;
    uint32_t n;
    uint16_t* b_fp16; // K * N in FP16 row-major
    uint64_t access_count;
};

static struct WeightCacheEntry g_weight_cache[WEIGHT_CACHE_CAPACITY];
static size_t g_weight_cache_count = 0;

// Reusable staging buffers
static uint16_t* g_stage_a = NULL;
static size_t g_stage_a_capacity = 0;
static float* g_stage_c = NULL;
static size_t g_stage_c_capacity = 0;

static inline uint16_t f32_to_f16(float val) {
    _Float16 h = (_Float16)val;
    uint16_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static dequant_row_fn get_dequant_fn(uint32_t type) {
    switch (type) {
        case 12: return fn_q4_K;
        case 13: return fn_q5_K;
        case 14: return fn_q6_K;
        case 8:  return fn_q8_0;
        case 2:  return fn_q4_0;
        case 3:  return fn_q4_1;
        case 6:  return fn_q5_0;
        case 7:  return fn_q5_1;
        case 10: return fn_q2_K;
        case 11: return fn_q3_K;
        default: return NULL;
    }
}

static void init_accel(void) {
    if (g_initialized) return;

    // Load real CPU forward_mul_mat fallback
    void* zen4_lib = dlopen("/nix/store/5m3hrzv6gsh3wijbrm0145s1rp8c38rh-llama-cpp-0.4.1/bin/libggml-cpu-zen4.so", RTLD_NOW);
    if (!zen4_lib) {
        zen4_lib = dlopen("libggml-cpu-zen4.so", RTLD_NOW);
    }
    if (zen4_lib) {
        real_mul_mat = (forward_mul_mat_fn)dlsym(zen4_lib, "ggml_compute_forward_mul_mat");
    }
    if (!real_mul_mat) {
        real_mul_mat = (forward_mul_mat_fn)dlsym(RTLD_NEXT, "ggml_compute_forward_mul_mat");
    }

    // Load direct dequantize functions from libggml-base.so
    void* base_lib = dlopen("libggml-base.so", RTLD_NOW);
    if (!base_lib) {
        base_lib = dlopen("/nix/store/5m3hrzv6gsh3wijbrm0145s1rp8c38rh-llama-cpp-0.4.1/lib/libggml-base.so", RTLD_NOW);
    }
    if (base_lib) {
        fn_q4_K = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q4_K");
        fn_q5_K = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q5_K");
        fn_q6_K = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q6_K");
        fn_q8_0 = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q8_0");
        fn_q4_0 = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q4_0");
        fn_q4_1 = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q4_1");
        fn_q5_0 = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q5_0");
        fn_q5_1 = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q5_1");
        fn_q2_K = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q2_K");
        fn_q3_K = (dequant_row_fn)dlsym(base_lib, "dequantize_row_q3_K");
    }

    // Load MetaFlux Qwen KFD Engine
    const char* engine_paths[] = {
        "tmp/libmetaflux_qwen_engine.so",
        "../../tmp/libmetaflux_qwen_engine.so",
        "/home/amamiya/Dev-ws-next/repos/MetaFlux-Core/tmp/libmetaflux_qwen_engine.so",
        NULL
    };
    void* engine_lib = NULL;
    for (int i = 0; engine_paths[i]; ++i) {
        engine_lib = dlopen(engine_paths[i], RTLD_NOW);
        if (engine_lib) break;
    }

    if (engine_lib) {
        metaflux_init = (metaflux_init_fn)dlsym(engine_lib, "metaflux_qwen_engine_init");
        metaflux_gemm = (metaflux_gemm_fn)dlsym(engine_lib, "metaflux_qwen_gemm");
        metaflux_alloc_weight = (metaflux_alloc_weight_fn)dlsym(engine_lib, "metaflux_qwen_alloc_weight");
        if (metaflux_init) {
            const char* hsaco_paths[] = {
                "tmp/build/dev/benchmark/amdgpu_rdna3_kfd_direct/gemm_wmma_pingpong.hsaco",
                "../../tmp/build/dev/benchmark/amdgpu_rdna3_kfd_direct/gemm_wmma_pingpong.hsaco",
                "/home/amamiya/Dev-ws-next/repos/MetaFlux-Core/tmp/build/dev/benchmark/amdgpu_rdna3_kfd_direct/gemm_wmma_pingpong.hsaco",
                "tmp/build/bench/benchmark/amdgpu_rdna3_kfd_direct/gemm_wmma_pingpong.hsaco",
                "../../tmp/build/bench/benchmark/amdgpu_rdna3_kfd_direct/gemm_wmma_pingpong.hsaco",
                "/home/amamiya/Dev-ws-next/repos/MetaFlux-Core/tmp/build/bench/benchmark/amdgpu_rdna3_kfd_direct/gemm_wmma_pingpong.hsaco",
                NULL
            };
            for (int i = 0; hsaco_paths[i]; ++i) {
                if (access(hsaco_paths[i], R_OK) == 0) {
                    setenv("MF_DPM_NO_TOGGLE", "1", 1);
                    metaflux_init(hsaco_paths[i]);
                    break;
                }
            }
        }
    }

    fprintf(stderr, "\n================================================================================\n");
    fprintf(stderr, ">>> MetaFlux Native Hardware Acceleration Engine Initialized <<<\n");
    fprintf(stderr, "    Physical Target : AMD Radeon 780M APU (gfx1103)\n");
    fprintf(stderr, "    Execution Substrate: Direct /dev/kfd MMIO Doorbell Queue (0 Syscalls)\n");
    fprintf(stderr, "    Compute Kernel  : gemm_wmma_pingpong.hsaco (256x256 Double-Buffered WMMA)\n");
    fprintf(stderr, "    Direct Engine   : %s\n", (metaflux_gemm ? "ACTIVE (KFD Bound)" : "DISABLED (Fallback to CPU)"));
    fprintf(stderr, "================================================================================\n\n");

    g_initialized = true;
}

static uint16_t* get_or_create_cached_weight(struct ggml_tensor* src0, uint32_t k, uint32_t n) {
    void* src_data = src0->data;

    // Check existing cache
    for (size_t i = 0; i < g_weight_cache_count; ++i) {
        if (g_weight_cache[i].src_data == src_data &&
            g_weight_cache[i].k == k && g_weight_cache[i].n == n) {
            g_weight_cache[i].access_count++;
            return g_weight_cache[i].b_fp16;
        }
    }

    dequant_row_fn dequant = get_dequant_fn(src0->type);
    if (!dequant && src0->type != 0 && src0->type != 1) {
        return NULL; // Unsupported type
    }

    size_t b_elems = (size_t)k * n;
    uint16_t* b_fp16 = (uint16_t*)malloc(b_elems * sizeof(uint16_t));
    if (!b_fp16) return NULL;

    float* row_buf = (float*)malloc(k * sizeof(float));
    if (!row_buf) {
        free(b_fp16);
        return NULL;
    }

    if (dequant) {
        // Quantized tensor: dequantize each row n and transpose into b_fp16[col * N + row]
        for (uint32_t row = 0; row < n; ++row) {
            const void* row_src = (const char*)src0->data + (size_t)row * src0->nb[1];
            dequant(row_src, row_buf, (int64_t)k);
            for (uint32_t col = 0; col < k; ++col) {
                b_fp16[(size_t)col * n + row] = f32_to_f16(row_buf[col]);
            }
        }
    } else if (src0->type == 1) { // GGML_TYPE_F16
        for (uint32_t row = 0; row < n; ++row) {
            const uint16_t* row_src = (const uint16_t*)((const char*)src0->data + (size_t)row * src0->nb[1]);
            for (uint32_t col = 0; col < k; ++col) {
                b_fp16[(size_t)col * n + row] = row_src[col];
            }
        }
    } else if (src0->type == 0) { // GGML_TYPE_F32
        for (uint32_t row = 0; row < n; ++row) {
            const float* row_src = (const float*)((const char*)src0->data + (size_t)row * src0->nb[1]);
            for (uint32_t col = 0; col < k; ++col) {
                b_fp16[(size_t)col * n + row] = f32_to_f16(row_src[col]);
            }
        }
    }

    free(row_buf);

    // Insert into cache (evict LRU if full)
    size_t target_slot = 0;
    if (g_weight_cache_count < WEIGHT_CACHE_CAPACITY) {
        target_slot = g_weight_cache_count++;
    } else {
        uint64_t min_access = UINT64_MAX;
        for (size_t i = 0; i < WEIGHT_CACHE_CAPACITY; ++i) {
            if (g_weight_cache[i].access_count < min_access) {
                min_access = g_weight_cache[i].access_count;
                target_slot = i;
            }
        }
        if (g_weight_cache[target_slot].b_fp16) {
            free(g_weight_cache[target_slot].b_fp16);
        }
    }

    g_weight_cache[target_slot].src_data = src_data;
    g_weight_cache[target_slot].k = k;
    g_weight_cache[target_slot].n = n;
    g_weight_cache[target_slot].b_fp16 = b_fp16;
    g_weight_cache[target_slot].access_count = 1;

    return b_fp16;
}

void ggml_compute_forward_mul_mat(void* params_ptr, void* tensor_ptr) {
    if (!g_initialized) {
        pthread_mutex_lock(&g_accel_mutex);
        init_accel();
        pthread_mutex_unlock(&g_accel_mutex);
    }

    struct ggml_compute_params* params = (struct ggml_compute_params*)params_ptr;
    struct ggml_tensor* dst = (struct ggml_tensor*)tensor_ptr;

    if (!params) {
        if (real_mul_mat) real_mul_mat(params_ptr, tensor_ptr);
        return;
    }

    if (!metaflux_gemm || !dst || !dst->src[0] || !dst->src[1]) {
        if (real_mul_mat) real_mul_mat(params_ptr, tensor_ptr);
        return;
    }

    struct ggml_tensor* src0 = dst->src[0]; // Weight: [K, N]
    struct ggml_tensor* src1 = dst->src[1]; // Activation: [K, M]

    // Only accelerate 2D linear projections (Q, K, V, O, Gate, Up, Down)
    if (dst->ne[2] > 1 || dst->ne[3] > 1 || src0->ne[2] > 1 || src1->ne[2] > 1) {
        if (real_mul_mat) real_mul_mat(params_ptr, tensor_ptr);
        return;
    }

    int64_t raw_k = src0->ne[0];
    int64_t raw_n = src0->ne[1];
    int64_t raw_m = src1->ne[1];

    // Hardware kernel requirements: K and N must be multiples of 256
    // Skip LM head (N > 32768) which runs on CPU using direct quantized dot-product
    if (raw_k <= 0 || raw_n <= 0 || raw_m <= 0 || (raw_k % 256 != 0) || (raw_n % 256 != 0) || raw_n > 32768) {
        if (real_mul_mat) real_mul_mat(params_ptr, tensor_ptr);
        return;
    }

    // Decode phase (M < 16): Zen 4 AVX-512 computes in-register quantized dot-products directly
    // at full hardware speed with 0 latency. GPU WMMA tensor core accelerates Prefill (M >= 16).
    if (raw_m < 16) {
        if (real_mul_mat) real_mul_mat(params_ptr, tensor_ptr);
        return;
    }

    // Activations must be F32 or F16, and output must be F32
    if ((src1->type != 0 && src1->type != 1) || dst->type != 0) {
        if (real_mul_mat) real_mul_mat(params_ptr, tensor_ptr);
        return;
    }

    // Worker threads (ith > 0) return immediately; Thread 0 computes full matrix on GPU
    if (params->ith > 0) {
        return;
    }

    pthread_mutex_lock(&g_accel_mutex);

    uint32_t k = (uint32_t)raw_k;
    uint32_t n = (uint32_t)raw_n;
    uint32_t m = (uint32_t)raw_m;
    uint32_t m_pad = ((m + 255u) / 256u) * 256u;

    uint16_t* b_fp16 = get_or_create_cached_weight(src0, k, n);
    if (!b_fp16) {
        pthread_mutex_unlock(&g_accel_mutex);
        if (real_mul_mat) real_mul_mat(params_ptr, tensor_ptr);
        return;
    }

    // Allocate or resize staging buffers
    size_t required_a_elems = (size_t)m_pad * k;
    if (g_stage_a_capacity < required_a_elems) {
        free(g_stage_a);
        g_stage_a = (uint16_t*)malloc(required_a_elems * sizeof(uint16_t));
        g_stage_a_capacity = required_a_elems;
    }

    size_t required_c_elems = (size_t)m_pad * n;
    if (g_stage_c_capacity < required_c_elems) {
        free(g_stage_c);
        g_stage_c = (float*)malloc(required_c_elems * sizeof(float));
        g_stage_c_capacity = required_c_elems;
    }

    if (!g_stage_a || !g_stage_c) {
        pthread_mutex_unlock(&g_accel_mutex);
        if (real_mul_mat) real_mul_mat(params_ptr, tensor_ptr);
        return;
    }

    // Pack activations A into FP16 row-major format
    if (src1->type == 0) { // F32
        for (uint32_t m_idx = 0; m_idx < m; ++m_idx) {
            const float* act_row = (const float*)((const char*)src1->data + (size_t)m_idx * src1->nb[1]);
            uint16_t* a_row = g_stage_a + (size_t)m_idx * k;
            for (uint32_t k_idx = 0; k_idx < k; ++k_idx) {
                a_row[k_idx] = f32_to_f16(act_row[k_idx]);
            }
        }
    } else if (src1->type == 1) { // F16
        for (uint32_t m_idx = 0; m_idx < m; ++m_idx) {
            const uint16_t* act_row = (const uint16_t*)((const char*)src1->data + (size_t)m_idx * src1->nb[1]);
            uint16_t* a_row = g_stage_a + (size_t)m_idx * k;
            memcpy(a_row, act_row, k * sizeof(uint16_t));
        }
    }

    // Zero-pad rows m..m_pad-1
    if (m_pad > m) {
        memset(g_stage_a + (size_t)m * k, 0, (size_t)(m_pad - m) * k * sizeof(uint16_t));
    }

    // Dispatch directly to AMD GPU via KFD queue doorbell
    if (g_gpu_dispatch_count < 10 || g_gpu_dispatch_count % 50 == 0 || m >= 16) {
        fprintf(stderr, "[MetaFlux-AMDGPU-780M] Submit #%lu: M=%u (pad=%u), N=%u, K=%u\n", (unsigned long)(g_gpu_dispatch_count + 1), m, m_pad, n, k);
        fflush(stderr);
    }
    double latency_ms = 0.0;
    double tflops = 0.0;
    int rc = metaflux_gemm(m_pad, n, k, g_stage_a, b_fp16, g_stage_c, &latency_ms, &tflops);

    if (rc != 0) {
        fprintf(stderr, "[MetaFlux-AMDGPU-780M] WARNING: GPU dispatch failed (rc=%d), falling back to CPU\n", rc);
        pthread_mutex_unlock(&g_accel_mutex);
        if (real_mul_mat) real_mul_mat(params_ptr, tensor_ptr);
        return;
    }

    // Copy C results back into dst->data
    for (uint32_t m_idx = 0; m_idx < m; ++m_idx) {
        float* dst_row = (float*)((char*)dst->data + (size_t)m_idx * dst->nb[1]);
        const float* c_row = g_stage_c + (size_t)m_idx * n;
        memcpy(dst_row, c_row, n * sizeof(float));
    }

    g_gpu_dispatch_count++;
    g_gpu_total_tflops += tflops;
    g_gpu_total_latency_ms += latency_ms;

    if (g_gpu_dispatch_count <= 10 || g_gpu_dispatch_count % 50 == 0 || m >= 16) {
        fprintf(stderr, "[MetaFlux-AMDGPU-780M] GEMM #%lu: M=%u (pad=%u), N=%u, K=%u | Latency=%.2f ms | Speed=%.2f TFLOP/s | MMIO Doorbell\n",
                (unsigned long)g_gpu_dispatch_count, m, m_pad, n, k, latency_ms, tflops);
        fflush(stderr);
    }

    pthread_mutex_unlock(&g_accel_mutex);
}
