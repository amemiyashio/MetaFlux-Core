/* Internal declarations shared across modular RDNA3 matmul compilation units. */
#ifndef METAFLUX_COMPUTE_AMD_RDNA3_MATMUL_INTERNAL_H
#define METAFLUX_COMPUTE_AMD_RDNA3_MATMUL_INTERNAL_H

#include "metaflux/compute/kernels/amd_rdna3/device_ops.h"
#include "metaflux/compute/kernels/amd_rdna3/dispatch.h"
#include "metaflux/compute/kernels/amd_rdna3/w4.h"
#include "metaflux/hal/binding/queue.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define MF_W_GROUP_SIZE MF_COMPUTE_WEIGHT_GROUP_SIZE
#define MF_W_ROW_TILE MF_COMPUTE_ROW_TILE
#define MF_W_GEMV_THREADS MF_COMPUTE_GEMV_THREADS
#define MF_W_WMMA_MIN_M MF_COMPUTE_WMMA_MIN_M
#define mf_now mf_queue_now

struct mf_gemv_args {
    uint64_t c_partial;
    uint64_t a;
    uint64_t b_packed;
    uint64_t scales;
    uint32_t n;
    uint32_t k;
    uint32_t split_k;
    uint32_t group_size;
};

struct mf_wmma_args {
    uint64_t c;
    uint64_t a;
    uint64_t b_packed;
    uint64_t scales;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t group_size;
};

struct mf_wmma_bias_args {
    uint64_t c;
    uint64_t a;
    uint64_t b_packed;
    uint64_t scales;
    uint64_t bias;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t group_size;
};

struct mf_reduce_f4_args {
    uint64_t c;
    uint64_t c_partial;
    uint64_t bias;
    uint32_t m;
    uint32_t n;
    uint32_t split_k;
    uint32_t pad;
};

struct mf_reduce_args {
    uint64_t c;
    uint64_t c_partial;
    uint64_t bias;
    uint32_t total_elements;
    uint32_t n;
    uint32_t split_k;
    uint32_t epilogue_mode;
};

struct mf_projection_plan {
    uint64_t generation, cast, kernel, reduce;
    uint32_t m, n, k, split, tiled_m, kernel_lds, reduce_lds;
    uint32_t grid_x, grid_y, grid_z, reduce_x;
    uint16_t wg_threads;
    bool w4, batched, wmma16, wide_rows, fused_cast, has_bias, reduce_2d, tail_safe, allow_tail;
};

/* Thread-local scratch state shared between matmul_plan.c and matmul_dispatch.c. */
typedef struct mf_matmul_tls_state {
    void *a_cpu;
    uint64_t a_va;
    size_t a_capacity;
    void *a_alt_cpu;
    uint64_t a_alt_va;
    size_t a_alt_capacity;
    void *c_cpu;
    uint64_t c_va;
    size_t c_capacity;
    void *partials_cpu;
    uint64_t partials_va;
    size_t partials_capacity;

    uint64_t scratch_generation;
    uint64_t saved_version;
    uint64_t saved_generation;
    uint64_t saved_source;
    uint32_t saved_m;
    uint32_t saved_k;
    bool saved_cast_valid;
    uint64_t saved_out_va[4];
    size_t saved_out_bytes[4];
    uint32_t saved_out_count;
    uint32_t partials_slot;
} mf_matmul_tls_state;

mf_matmul_tls_state *mf_matmul_tls(void);
void mf_matmul_bind_scratch_generation(uint64_t generation);
bool mf_matmul_ensure_scratch(void **cpu, uint64_t *va, size_t *capacity, size_t bytes);
uint32_t mf_matmul_choose_split_k(uint32_t n, uint32_t k);
const struct mf_projection_plan *mf_matmul_prepare_projection(
    uint64_t generation, uint32_t m, uint32_t n, uint32_t k, bool w4,
    bool shared_rows, bool batched, bool wmma16, bool wide_rows, bool fused_cast,
    bool has_bias, bool allow_tail);

#endif /* METAFLUX_COMPUTE_AMD_RDNA3_MATMUL_INTERNAL_H */
