/* Host-visible KFD buffer type and parallel AVX-512/AVX2 transfer pool for MetaFlux ggml. */
#define _POSIX_C_SOURCE 200809L

#include "ggml_metaflux_internal.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

static const char * metaflux_buft_name(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return METAFLUX_BACKEND_NAME;
}

static size_t metaflux_buft_alignment(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return 4096;
}

static size_t metaflux_buft_max_size(ggml_backend_buffer_type_t buft) {
    (void) buft;
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    return mf_vk_direct_max_buffer_size();
#else
    return SIZE_MAX;
#endif
}

static size_t metaflux_buft_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    (void) buft;
    return ggml_nbytes(tensor);
}

static bool metaflux_buft_is_host(ggml_backend_buffer_type_t buft) {
    (void) buft;
    return true;
}

/* Persistent 8-thread parallel memcpy for large (>= 1 MiB) KFD/Vulkan<->host transfers.
 * On RDNA3 APU UMA pools, 8 threads with AVX-512/AVX2 non-temporal stores saturate DDR5
 * bandwidth without RFO cache thrashing (accelerating 1.35 GiB KV slot restores & logits D2H). */
enum { MF_COPY_WORKERS = 7 }; /* + calling thread = 8 threads total */

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv_work;
    pthread_cond_t  cv_done;
    pthread_t       threads[MF_COPY_WORKERS];
    int             initialized;
    int             stop;
    uint64_t        epoch;
    int             remaining;
    char *          dst;
    const char *    src;
    size_t          chunk;
    int             nt_mode;
} mf_copy_pool_t;

static mf_copy_pool_t g_mf_copy_pool = {
    .mu      = PTHREAD_MUTEX_INITIALIZER,
    .cv_work = PTHREAD_COND_INITIALIZER,
    .cv_done = PTHREAD_COND_INITIALIZER,
};

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
static void mf_copy_nt_avx512(char * dst, const char * src, size_t len) {
    size_t i = 0;
    while (i < len && (((uintptr_t)(dst + i)) & 63U) != 0U) {
        dst[i] = src[i];
        ++i;
    }
    for (; i + 256U <= len; i += 256U) {
        __m512i v0 = _mm512_loadu_si512((const void *)(src + i + 0U));
        __m512i v1 = _mm512_loadu_si512((const void *)(src + i + 64U));
        __m512i v2 = _mm512_loadu_si512((const void *)(src + i + 128U));
        __m512i v3 = _mm512_loadu_si512((const void *)(src + i + 192U));
        _mm512_stream_si512((__m512i *)(dst + i + 0U), v0);
        _mm512_stream_si512((__m512i *)(dst + i + 64U), v1);
        _mm512_stream_si512((__m512i *)(dst + i + 128U), v2);
        _mm512_stream_si512((__m512i *)(dst + i + 192U), v3);
    }
    _mm_sfence();
    if (i < len) {
        memcpy(dst + i, src + i, len - i);
    }
}

__attribute__((target("avx2")))
static void mf_copy_nt_avx2(char * dst, const char * src, size_t len) {
    size_t i = 0;
    while (i < len && (((uintptr_t)(dst + i)) & 31U) != 0U) {
        dst[i] = src[i];
        ++i;
    }
    for (; i + 128U <= len; i += 128U) {
        __m256i v0 = _mm256_loadu_si256((const __m256i *)(src + i + 0U));
        __m256i v1 = _mm256_loadu_si256((const __m256i *)(src + i + 32U));
        __m256i v2 = _mm256_loadu_si256((const __m256i *)(src + i + 64U));
        __m256i v3 = _mm256_loadu_si256((const __m256i *)(src + i + 96U));
        _mm256_stream_si256((__m256i *)(dst + i + 0U), v0);
        _mm256_stream_si256((__m256i *)(dst + i + 32U), v1);
        _mm256_stream_si256((__m256i *)(dst + i + 64U), v2);
        _mm256_stream_si256((__m256i *)(dst + i + 96U), v3);
    }
    _mm_sfence();
    if (i < len) {
        memcpy(dst + i, src + i, len - i);
    }
}
#endif

static void mf_copy_chunk(char * dst, const char * src, size_t len, int nt_mode) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (nt_mode == 2) {
        mf_copy_nt_avx512(dst, src, len);
        return;
    }
    if (nt_mode == 1) {
        mf_copy_nt_avx2(dst, src, len);
        return;
    }
#else
    (void) nt_mode;
#endif
    memcpy(dst, src, len);
}

static void * mf_copy_worker_fn(void * arg) {
    const int idx = (int) (intptr_t) arg;
    uint64_t seen = 0;
    pthread_mutex_lock(&g_mf_copy_pool.mu);
    for (;;) {
        while (!g_mf_copy_pool.stop && g_mf_copy_pool.epoch == seen) {
            pthread_cond_wait(&g_mf_copy_pool.cv_work, &g_mf_copy_pool.mu);
        }
        if (g_mf_copy_pool.stop) {
            break;
        }
        seen = g_mf_copy_pool.epoch;
        char * dst = g_mf_copy_pool.dst + (size_t) idx * g_mf_copy_pool.chunk;
        const char * src = g_mf_copy_pool.src + (size_t) idx * g_mf_copy_pool.chunk;
        const size_t len = g_mf_copy_pool.chunk;
        const int nt_mode = g_mf_copy_pool.nt_mode;
        pthread_mutex_unlock(&g_mf_copy_pool.mu);

        mf_copy_chunk(dst, src, len, nt_mode);

        pthread_mutex_lock(&g_mf_copy_pool.mu);
        if (--g_mf_copy_pool.remaining == 0) {
            pthread_cond_signal(&g_mf_copy_pool.cv_done);
        }
    }
    pthread_mutex_unlock(&g_mf_copy_pool.mu);
    return NULL;
}

__attribute__((destructor))
static void mf_copy_pool_shutdown(void) {
    pthread_mutex_lock(&g_mf_copy_pool.mu);
    if (!g_mf_copy_pool.initialized) {
        pthread_mutex_unlock(&g_mf_copy_pool.mu);
        return;
    }
    g_mf_copy_pool.stop = 1;
    pthread_cond_broadcast(&g_mf_copy_pool.cv_work);
    pthread_mutex_unlock(&g_mf_copy_pool.mu);
    for (int i = 0; i < MF_COPY_WORKERS; ++i) {
        pthread_join(g_mf_copy_pool.threads[i], NULL);
    }
    g_mf_copy_pool.initialized = 0;
}

static void metaflux_parallel_memcpy(void * dst, const void * src, size_t size, bool allow_nt_store) {
    static int enabled = -1;
    static int nt_cap = -1;
    if (enabled < 0) {
        const char * env = getenv("MF_METAFLUX_COPY_THREADS");
        enabled = (!env || strcmp(env, "1") != 0) ? 1 : 0;
    }
    if (nt_cap < 0) {
        const char * nt_env = getenv("MF_METAFLUX_COPY_NT");
        if (nt_env && strcmp(nt_env, "0") == 0) {
            nt_cap = 0;
        } else {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            __builtin_cpu_init();
            nt_cap = __builtin_cpu_supports("avx512f") ? 2 : (__builtin_cpu_supports("avx2") ? 1 : 0);
#else
            nt_cap = 0;
#endif
        }
    }
    const int nt_mode = (allow_nt_store && size >= (1U * 1024U * 1024U)) ? nt_cap : 0;
    if (!enabled || size < (1U * 1024U * 1024U)) {
        mf_copy_chunk((char *) dst, (const char *) src, size, nt_mode);
        return;
    }
    pthread_mutex_lock(&g_mf_copy_pool.mu);
    if (!g_mf_copy_pool.initialized && !g_mf_copy_pool.stop) {
        int started = 0;
        for (int i = 0; i < MF_COPY_WORKERS; ++i) {
            if (pthread_create(&g_mf_copy_pool.threads[i], NULL, mf_copy_worker_fn,
                               (void *) (intptr_t) i) == 0) {
                ++started;
            } else {
                break;
            }
        }
        if (started == MF_COPY_WORKERS) {
            g_mf_copy_pool.initialized = 1;
        } else {
            g_mf_copy_pool.stop = 1;
            pthread_cond_broadcast(&g_mf_copy_pool.cv_work);
            pthread_mutex_unlock(&g_mf_copy_pool.mu);
            for (int i = 0; i < started; ++i) {
                pthread_join(g_mf_copy_pool.threads[i], NULL);
            }
            mf_copy_chunk((char *) dst, (const char *) src, size, nt_mode);
            return;
        }
    }
    if (!g_mf_copy_pool.initialized || g_mf_copy_pool.stop) {
        pthread_mutex_unlock(&g_mf_copy_pool.mu);
        mf_copy_chunk((char *) dst, (const char *) src, size, nt_mode);
        return;
    }
    const size_t chunk = (size / (MF_COPY_WORKERS + 1U)) & ~(size_t) 63U;
    g_mf_copy_pool.dst = (char *) dst;
    g_mf_copy_pool.src = (const char *) src;
    g_mf_copy_pool.chunk = chunk;
    g_mf_copy_pool.nt_mode = nt_mode;
    g_mf_copy_pool.remaining = MF_COPY_WORKERS;
    g_mf_copy_pool.epoch++;
    pthread_cond_broadcast(&g_mf_copy_pool.cv_work);
    pthread_mutex_unlock(&g_mf_copy_pool.mu);

    const size_t tail_off = chunk * MF_COPY_WORKERS;
    mf_copy_chunk((char *) dst + tail_off, (const char *) src + tail_off, size - tail_off, nt_mode);

    pthread_mutex_lock(&g_mf_copy_pool.mu);
    while (g_mf_copy_pool.remaining > 0) {
        pthread_cond_wait(&g_mf_copy_pool.cv_done, &g_mf_copy_pool.mu);
    }
    pthread_mutex_unlock(&g_mf_copy_pool.mu);
}

void metaflux_buffer_copy_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    (void) mf_queue_flush();
    const uint64_t started = mf_repo_measurement_start();
    metaflux_parallel_memcpy((char *) tensor->data + offset, data, size, true);
    mf_repo_measurement_transfer(started);
}

void metaflux_buffer_copy_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    (void) mf_queue_flush();
    const uint64_t started = mf_repo_measurement_start();
    const void * src = (const char *) tensor->data + offset;
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    if (size >= 65536U && !mf_vk_direct_is_host_cached(src) &&
        mf_vk_direct_copy_d2h(data, src, size)) {
        mf_repo_measurement_transfer(started);
        return;
    }
#endif
    /* Keep <= 8 MiB D2H reads (e.g. 2.6-5.0 MiB KV layers during slot save/checkpoint)
     * warm in CPU L3 cache for llama-server's immediate fwrite()/RAM-cache readback. */
    metaflux_parallel_memcpy(data, src, size, size > (8U * 1024U * 1024U));
    mf_repo_measurement_transfer(started);
}

static void metaflux_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer->context == NULL) {
        return;
    }
    (void) mf_queue_flush();
    mf_kfd_bridge_free(buffer->context, buffer->size);
}

static void * metaflux_buffer_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

static enum ggml_status metaflux_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    (void) buffer;
    (void) tensor;
    return GGML_STATUS_SUCCESS;
}

static void metaflux_buffer_memset(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value,
                                   size_t offset, size_t size) {
    (void) buffer;
    (void) mf_queue_flush();
    memset((char *) tensor->data + offset, value, size);
}

static void metaflux_buffer_set(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
                                size_t offset, size_t size) {
    (void) buffer;
    metaflux_buffer_copy_set(tensor, data, offset, size);
}

static void metaflux_buffer_get(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
                                size_t offset, size_t size) {
    (void) buffer;
    metaflux_buffer_copy_get(tensor, data, offset, size);
}

static void metaflux_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    (void) mf_queue_flush();
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i metaflux_buffer_iface = {
    .free_buffer   = metaflux_buffer_free,
    .get_base      = metaflux_buffer_base,
    .init_tensor   = metaflux_buffer_init_tensor,
    .memset_tensor = metaflux_buffer_memset,
    .set_tensor    = metaflux_buffer_set,
    .get_tensor    = metaflux_buffer_get,
    .set_tensor_2d = NULL,
    .get_tensor_2d = NULL,
    .cpy_tensor    = NULL,
    .clear         = metaflux_buffer_clear,
    .reset         = NULL,
};

static ggml_backend_buffer_t metaflux_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    if (size == 0) {
        return NULL;
    }
    void * base = NULL;
    uint64_t va = 0;
    if (metaflux_bridge_up() && mf_kfd_bridge_alloc(size, &base, &va) == 0) {
        return ggml_backend_buffer_init(buft, metaflux_buffer_iface, base, size);
    }
    return NULL;
}

static const struct ggml_backend_buffer_type_i metaflux_buft_iface = {
    .get_name       = metaflux_buft_name,
    .alloc_buffer   = metaflux_buft_alloc_buffer,
    .get_alignment  = metaflux_buft_alignment,
    .get_max_size   = metaflux_buft_max_size,
    .get_alloc_size = metaflux_buft_alloc_size,
    .is_host        = metaflux_buft_is_host,
};

ggml_backend_buffer_type_t metaflux_buft(ggml_backend_dev_t dev) {
    static struct ggml_backend_buffer_type buffer_type;
    buffer_type.iface = metaflux_buft_iface;
    buffer_type.device = dev;
    buffer_type.context = NULL;
    return &buffer_type;
}
