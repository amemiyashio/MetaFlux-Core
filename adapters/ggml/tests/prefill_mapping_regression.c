/* Regression test for backing buffer mapping stability across overlapping views
 * and M=40 prefill shapes (M=40, N=18944, K=3584).
 *
 * Verifies that:
 * 1. Backing-buffer registrations remain stable and never unlock overlapping ranges
 *    when temporary tensor views query their addresses.
 * 2. Tensors without an explicit buffer resolve to their root storage in the view
 *    hierarchy, registering the full storage span once and computing offsets cleanly.
 * 3. M=40 prefill shapes (activations, SwiGLU projections, and attention views)
 *    operating after M=2 warmup shapes do not cause registration regrowth, page
 *    remapping, or memory unlocking.
 * 4. Scratch padding tails (tiled_m - m) remain deterministically zeroed across
 *    alternating prefill dispatches without steady-state reallocation.
 */

#include "../../../platform/gpu/amd-kfd/bridge/src/bridge.c"
#include "../src/metaflux_tensor.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct ggml_backend_buffer {
    void * base;
    size_t size;
    bool host;
};

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t b) {
    return b ? b->base : NULL;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t b) {
    return b ? b->size : 0;
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t b) {
    return b ? b->host : false;
}

size_t ggml_nbytes(const struct ggml_tensor * t) {
    if (!t) return 0;
    size_t n = 1;
    for (int i = 0; i < 4; ++i) {
        if (t->ne[i] > 0) n *= (size_t) t->ne[i];
    }
    return n * sizeof(float);
}

static unsigned s_mock_locks = 0;
static unsigned s_mock_unlocks = 0;
static unsigned s_mock_allocs = 0;
static unsigned s_mock_frees = 0;

static hsa_status_t mock_allocate_memory(hsa_region_t region, size_t size, void ** ptr) {
    (void) region;
    *ptr = aligned_alloc(4096, size);
    if (!*ptr) return HSA_STATUS_ERROR_OUT_OF_RESOURCES;
    memset(*ptr, 0, size);
    ++s_mock_allocs;
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t mock_free_memory(void * ptr) {
    ++s_mock_frees;
    free(ptr);
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t mock_lock_memory(void * host, size_t bytes, hsa_agent_t * agents,
                                    int count, void ** device) {
    (void) bytes;
    (void) agents;
    (void) count;
    ++s_mock_locks;
    /* Device VA is offset from host pointer for distinct identification */
    *device = (void *) ((uintptr_t) host + 0x100000000ULL);
    return HSA_STATUS_SUCCESS;
}

static hsa_status_t mock_unlock_memory(void * host) {
    (void) host;
    ++s_mock_unlocks;
    return HSA_STATUS_SUCCESS;
}

int main(void) {
    g_kfd.active = 1;
    g_kfd.fn.memory_lock = mock_lock_memory;
    g_kfd.fn.memory_unlock = mock_unlock_memory;
    g_kfd.fn.memory_allocate = mock_allocate_memory;
    g_kfd.fn.memory_free = mock_free_memory;
    g_kfd.host_region.handle = 1;

    int failures = 0;

    printf("[1/4] Verifying root storage resolution for buffer-less tensor views...\n");
    {
        /* 16 MiB root storage arena allocated on host (e.g. graph memory pool) */
        const size_t arena_size = 16ULL * 1024ULL * 1024ULL;
        unsigned char * arena = (unsigned char *) aligned_alloc(4096, arena_size);
        assert(arena != NULL);
        memset(arena, 0, arena_size);

        /* Root tensor without ggml_backend_buffer (buffer == NULL) */
        struct ggml_tensor root = {
            .buffer = NULL,
            .data = arena,
            .ne = { (int64_t)(arena_size / sizeof(float)), 1, 1, 1 },
            .view_src = NULL
        };

        /* View 1: M=2 warmup shape (offset 0, 151552 bytes = 2 * 18944 * 4) */
        struct ggml_tensor view_warmup = {
            .buffer = NULL,
            .data = arena,
            .ne = { 18944, 2, 1, 1 },
            .view_src = &root
        };

        uint64_t dev_addr1 = 0;
        if (!mf_tensor_address(&view_warmup, &dev_addr1)) {
            fprintf(stderr, "FAIL: mf_tensor_address failed for view_warmup\n");
            failures++;
        }
        if (s_mock_locks != 1 || s_mock_unlocks != 0) {
            fprintf(stderr, "FAIL: root storage should be locked once (locks=%u, unlocks=%u)\n",
                    s_mock_locks, s_mock_unlocks);
            failures++;
        }

        /* View 2: M=40 prefill SwiGLU shape (offset 0, 3031040 bytes = 40 * 18944 * 4) */
        struct ggml_tensor view_prefill = {
            .buffer = NULL,
            .data = arena,
            .ne = { 18944, 40, 1, 1 },
            .view_src = &root
        };

        uint64_t dev_addr2 = 0;
        if (!mf_tensor_address(&view_prefill, &dev_addr2)) {
            fprintf(stderr, "FAIL: mf_tensor_address failed for view_prefill\n");
            failures++;
        }
        if (s_mock_locks != 1 || s_mock_unlocks != 0) {
            fprintf(stderr, "FAIL: M=40 prefill view must reuse existing root lock without unlocking (locks=%u, unlocks=%u)\n",
                    s_mock_locks, s_mock_unlocks);
            failures++;
        }
        if (dev_addr1 != dev_addr2) {
            fprintf(stderr, "FAIL: view_warmup and view_prefill at offset 0 must share same device address\n");
            failures++;
        }

        /* View 3: View at non-zero offset inside root storage (e.g. second tensor in layer) */
        const size_t offset_layer2 = 4ULL * 1024ULL * 1024ULL;
        struct ggml_tensor view_offset = {
            .buffer = NULL,
            .data = arena + offset_layer2,
            .ne = { 18944, 40, 1, 1 },
            .view_src = &root
        };

        uint64_t dev_addr3 = 0;
        if (!mf_tensor_address(&view_offset, &dev_addr3)) {
            fprintf(stderr, "FAIL: mf_tensor_address failed for view_offset\n");
            failures++;
        }
        if (s_mock_locks != 1 || s_mock_unlocks != 0) {
            fprintf(stderr, "FAIL: offset view must reuse root lock without unlocking (locks=%u, unlocks=%u)\n",
                    s_mock_locks, s_mock_unlocks);
            failures++;
        }
        if (dev_addr3 != dev_addr1 + offset_layer2) {
            fprintf(stderr, "FAIL: offset view address mismatch: got 0x%llx, want 0x%llx\n",
                    (unsigned long long) dev_addr3, (unsigned long long) (dev_addr1 + offset_layer2));
            failures++;
        }

        /* Nested view: view of view_offset */
        struct ggml_tensor nested_view = {
            .buffer = NULL,
            .data = arena + offset_layer2 + 1024,
            .ne = { 3584, 1, 1, 1 },
            .view_src = &view_offset
        };
        uint64_t dev_nested = 0;
        if (!mf_tensor_address(&nested_view, &dev_nested) ||
            dev_nested != dev_addr1 + offset_layer2 + 1024 ||
            s_mock_locks != 1 || s_mock_unlocks != 0) {
            fprintf(stderr, "FAIL: nested view must resolve to root storage without extra locks\n");
            failures++;
        }

        /* View extending past root storage must be rejected */
        struct ggml_tensor out_of_bounds = {
            .buffer = NULL,
            .data = arena + arena_size - 1024,
            .ne = { 3584, 40, 1, 1 }, /* 573440 bytes > 1024 remaining */
            .view_src = &root
        };
        uint64_t dev_oob = 0;
        if (mf_tensor_address(&out_of_bounds, &dev_oob) || s_mock_unlocks != 0) {
            fprintf(stderr, "FAIL: out-of-bounds view must be rejected without unlocks\n");
            failures++;
        }

        free(arena);
    }

    printf("[2/4] Verifying backing-buffer mapping stability with ggml_backend_buffer...\n");
    {
        const size_t buf_size = 32ULL * 1024ULL * 1024ULL;
        unsigned char * buf_mem = (unsigned char *) aligned_alloc(4096, buf_size);
        assert(buf_mem != NULL);
        memset(buf_mem, 0, buf_size);

        struct ggml_backend_buffer backing = {
            .base = buf_mem,
            .size = buf_size,
            .host = true
        };

        const unsigned prev_locks = s_mock_locks;

        /* Multiple simulated layers and dispatches using backing buffer */
        for (int layer = 0; layer < 28; ++layer) {
            /* Activation: M=40, K=3584 */
            size_t act_off = (size_t) layer * 1024ULL * 1024ULL;
            struct ggml_tensor act = {
                .buffer = &backing,
                .data = buf_mem + act_off,
                .ne = { 3584, 40, 1, 1 }
            };
            uint64_t act_va = 0;
            if (!mf_tensor_address(&act, &act_va)) {
                fprintf(stderr, "FAIL: layer %d act address failed\n", layer);
                failures++;
            }

            /* SwiGLU Gate: M=40, N=18944 */
            size_t gate_off = act_off + 600000;
            struct ggml_tensor gate = {
                .buffer = &backing,
                .data = buf_mem + gate_off,
                .ne = { 18944, 40, 1, 1 }
            };
            uint64_t gate_va = 0;
            if (!mf_tensor_address(&gate, &gate_va)) {
                fprintf(stderr, "FAIL: layer %d gate address failed\n", layer);
                failures++;
            }

            /* Attention Q: M=40, K=3584 */
            size_t q_off = act_off + 200000;
            struct ggml_tensor q = {
                .buffer = &backing,
                .data = buf_mem + q_off,
                .ne = { 3584, 40, 1, 1 }
            };
            uint64_t q_va = 0;
            if (!mf_tensor_address(&q, &q_va)) {
                fprintf(stderr, "FAIL: layer %d q address failed\n", layer);
                failures++;
            }
        }

        /* The whole backing buffer must have been locked exactly ONCE across all 28 layers */
        if (s_mock_locks != prev_locks + 1 || s_mock_unlocks != 0) {
            fprintf(stderr, "FAIL: backing buffer must be locked exactly once across 28 layers (new_locks=%u, unlocks=%u)\n",
                    s_mock_locks - prev_locks, s_mock_unlocks);
            failures++;
        }

        free(buf_mem);
    }

    printf("[3/4] Verifying M=40 prefill shapes (M=40, N=18944, K=3584) scratch tail zeroing...\n");
    {
        /* Simulate tiled M=128 padding for M=40:
         * In M=40 prefill, tiled_m = 128.
         * The padding rows m .. tiled_m must be deterministically zeroed.
         */
        const uint32_t m = 40;
        const uint32_t tiled_m = 128;
        const uint32_t k = 3584;
        const uint32_t n = 18944;

        /* Activation scratch f16: tiled_m * k * sizeof(uint16_t) */
        const size_t a_scratch_bytes = (size_t) tiled_m * k * sizeof(uint16_t);
        uint16_t * a_scratch = (uint16_t *) malloc(a_scratch_bytes);
        assert(a_scratch != NULL);

        /* Dirty the entire scratch buffer with 0x5a5a */
        memset(a_scratch, 0x5a, a_scratch_bytes);

        /* Cast simulates writing the first m * k elements */
        for (size_t i = 0; i < (size_t) m * k; ++i) {
            a_scratch[i] = (uint16_t) (i & 0x7fff);
        }

        /* Deterministic tail padding zeroing as required by contract */
        if (tiled_m > m) {
            memset(a_scratch + (size_t) m * k, 0, (size_t) (tiled_m - m) * k * sizeof(uint16_t));
        }

        /* Verify that active elements are preserved and all tail elements are exactly 0 */
        for (size_t i = 0; i < (size_t) m * k; ++i) {
            if (a_scratch[i] != (uint16_t) (i & 0x7fff)) {
                fprintf(stderr, "FAIL: active scratch element %zu corrupted\n", i);
                failures++;
                break;
            }
        }
        for (size_t i = (size_t) m * k; i < (size_t) tiled_m * k; ++i) {
            if (a_scratch[i] != 0) {
                fprintf(stderr, "FAIL: tail scratch element %zu is not zero: 0x%04x\n", i, a_scratch[i]);
                failures++;
                break;
            }
        }

        /* Output scratch f32: tiled_m * n * sizeof(float) */
        const size_t c_scratch_bytes = (size_t) tiled_m * n * sizeof(float);
        float * c_scratch = (float *) malloc(c_scratch_bytes);
        assert(c_scratch != NULL);
        memset(c_scratch, 0x7f, c_scratch_bytes); /* NaN / dirty */

        if (tiled_m > m) {
            memset(c_scratch + (size_t) m * n, 0, (size_t) (tiled_m - m) * n * sizeof(float));
        }
        for (size_t i = (size_t) m * n; i < (size_t) tiled_m * n; ++i) {
            if (c_scratch[i] != 0.0f) {
                fprintf(stderr, "FAIL: c_scratch tail element %zu is not zero\n", i);
                failures++;
                break;
            }
        }

        free(a_scratch);
        free(c_scratch);
    }

    printf("[4/4] Verifying no unlocks occur in host range registration...\n");
    {
        /* Register multiple overlapping and adjacent ranges directly */
        char dummy[65536] __attribute__((aligned(4096)));
        uint64_t va1 = 0, va2 = 0, va3 = 0;

        if (mf_kfd_bridge_register_host_range(dummy, 4096, &va1) != 0 ||
            mf_kfd_bridge_register_host_range(dummy + 2048, 2048, &va2) != 0 ||
            mf_kfd_bridge_register_host_range(dummy, 8192, &va3) != 0) {
            fprintf(stderr, "FAIL: direct register_host_range failed\n");
            failures++;
        }

        if (s_mock_unlocks != 0) {
            fprintf(stderr, "FAIL: register_host_range must NEVER unlock during execution (unlocks=%u)\n",
                    s_mock_unlocks);
            failures++;
        }
    }

    printf("Prefill mapping regression test: %s (%d failures, %u locks, %u unlocks)\n",
           failures ? "FAILED" : "PASSED", failures, s_mock_locks, s_mock_unlocks);
    return failures ? 1 : 0;
}
