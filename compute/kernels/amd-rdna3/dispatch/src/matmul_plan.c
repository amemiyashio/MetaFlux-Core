/* Thread-local scratch management, split-K heuristics, and projection plan cache. */
#include "metaflux/hal/gpu/amd_kfd/bridge.h"
#include "matmul_internal.h"
#include "metaflux/compute/hw_cost_model.h"

#include <stdlib.h>

static mf_hw_desc_t rdna3_active_hw_desc(uint32_t cu) {
    mf_hw_desc_t hw = mf_hw_desc_default_rdna3(cu);
    mf_power_policy_v1 pol;
    pol.struct_size = (uint32_t)sizeof(pol);
    if (mf_kfd_bridge_get_power_policy(&pol) == MF_BACKEND_SUCCESS) {
        mf_hw_desc_apply_power_policy(&hw, &pol);
    }
    return hw;
}

static _Thread_local mf_matmul_tls_state g_matmul_tls;

mf_matmul_tls_state *mf_matmul_tls(void) {
    return &g_matmul_tls;
}

bool mf_matmul_ensure_scratch(void **cpu, uint64_t *va, size_t *capacity, size_t bytes) {
    if (*cpu != NULL && *capacity >= bytes) {
        return true;
    }
    size_t alloc_bytes = bytes;
    const size_t min_scratch = 16ULL * 1024ULL * 1024ULL;
    if (alloc_bytes < min_scratch) {
        alloc_bytes = min_scratch;
    }
    const mf_rdna3_device_ops *dev = mf_rdna3_get_device_ops();
    if (*cpu != NULL) {
        if (!mf_queue_flush()) {
            return false;
        }
        dev->free(*cpu, *capacity);
        *cpu = NULL;
        *capacity = 0;
    }
    if (dev->alloc(alloc_bytes, cpu, va) != 0) {
        return false;
    }
    *capacity = alloc_bytes;
    return true;
}

uint32_t mf_matmul_choose_split_k(uint32_t n, uint32_t k) {
    const mf_rdna3_device_ops *dev = mf_rdna3_get_device_ops();
    const uint32_t cu = (dev != NULL && dev->cu_count != NULL) ? dev->cu_count() : 12U;
    const mf_hw_desc_t hw = rdna3_active_hw_desc(cu);
    /* Each 256-thread W4 vec4 GEMV workgroup processes 256 * 4 = 1024 output columns. */
    return mf_select_gemv_split_k(&hw, 1U, n, k, MF_W_GROUP_SIZE, 1024U);
}

void mf_matmul_bind_scratch_generation(uint64_t generation) {
    mf_matmul_tls_state *tls = &g_matmul_tls;
    if (tls->scratch_generation == generation) return;
    /* Execution retains ownership through timeout/drain and frees an old
     * generation. Compute drops its stale views, never frees a new owner's VA. */
    tls->a_cpu = tls->a_alt_cpu = tls->c_cpu = tls->partials_cpu = NULL;
    tls->a_va = tls->a_alt_va = tls->c_va = tls->partials_va = 0;
    tls->a_capacity = tls->a_alt_capacity = tls->c_capacity = tls->partials_capacity = 0;
    tls->saved_version = 0; tls->saved_generation = 0; tls->saved_source = 0;
    tls->saved_m = 0; tls->saved_k = 0; tls->saved_cast_valid = false;
    tls->saved_out_count = 0; tls->partials_slot = 0;
    tls->scratch_generation = generation;
}

bool mf_compute_reserve_activation_f16(uint32_t m, uint32_t k, uint64_t *out_f16_va) {
    if (!m || !k || !out_f16_va || m > (UINT32_MAX - 1023U) / k) return false;
    const uint64_t generation = mf_rdna3_get_device_ops()->generation();
    if (!generation) return false;
    mf_matmul_bind_scratch_generation(generation);
    mf_matmul_tls_state *tls = &g_matmul_tls;
    const size_t bytes = (size_t)m * (size_t)k * sizeof(uint16_t);
    if (!mf_matmul_ensure_scratch(&tls->a_cpu, &tls->a_va, &tls->a_capacity, bytes)) return false;
    tls->saved_version = 0;
    tls->saved_cast_valid = false;
    tls->saved_out_count = 0;
    tls->partials_slot = 0;
    *out_f16_va = tls->a_va;
    return true;
}

void mf_compute_commit_activation_f16(uint64_t source_va, uint64_t version, uint32_t m, uint32_t k) {
    const uint64_t generation = mf_rdna3_get_device_ops()->generation();
    if (!generation || !version || !source_va) return;
    mf_matmul_tls_state *tls = &g_matmul_tls;
    tls->saved_version = version;
    tls->saved_generation = generation;
    tls->saved_source = source_va;
    tls->saved_m = m;
    tls->saved_k = k;
    tls->saved_cast_valid = true;
    tls->saved_out_count = 0;
    tls->partials_slot = 0;
}

const void *mf_compute_activation_scratch(size_t *out_capacity) {
    if (out_capacity != NULL) {
        *out_capacity = g_matmul_tls.a_capacity;
    }
    return g_matmul_tls.a_cpu;
}

uint64_t mf_compute_activation_scratch_va(void) {
    return g_matmul_tls.a_va;
}

const struct mf_projection_plan *mf_matmul_prepare_projection(
        uint64_t generation, uint32_t m, uint32_t n, uint32_t k, bool w4,
        bool shared_rows, bool batched, bool wmma16, bool wide_rows, bool fused_cast,
        bool has_bias, bool allow_tail) {
    enum { plan_slots = 64, probe_limit = 8 };
    static _Thread_local struct mf_projection_plan plans[plan_slots];
    const uint32_t shape = (n / MF_W_ROW_TILE) * 31U + (k / 256U) * 17U + m + (has_bias ? 1021U : 0U) +
                           (allow_tail ? 2039U : 0U);
    const uint32_t first = (shape ^ (shape >> 5)) % plan_slots;
    struct mf_projection_plan *slot = &plans[first];
    for (unsigned i = 0; i < probe_limit; ++i) {
        struct mf_projection_plan *entry = &plans[(first + i) % plan_slots];
        if (entry->generation != generation) {
            slot = entry;
            break;
        }
        if (entry->m == m && entry->n == n && entry->k == k && entry->w4 == w4 &&
            entry->batched == batched && entry->wmma16 == wmma16 && entry->wide_rows == wide_rows &&
            entry->fused_cast == fused_cast && entry->has_bias == has_bias &&
            entry->allow_tail == allow_tail) return entry;
    }

    const mf_rdna3_device_ops *dev = mf_rdna3_get_device_ops();
    struct mf_projection_plan plan = {.generation = generation, .m = m, .n = n, .k = k, .w4 = w4,
                                      .batched = batched, .wmma16 = wmma16, .wide_rows = wide_rows,
                                      .fused_cast = fused_cast, .has_bias = has_bias, .allow_tail = allow_tail};
    plan.tiled_m = m;
    plan.wg_threads = MF_W_GEMV_THREADS;
    const char *name;
    const uint32_t cols = w4 ? 4U : 1U;
    if (wmma16) {
        const bool bi = (mf_hw_batch_invariant_env() != 0U);
        const bool use_n64 = !bi && (n >= 2048U && n <= 4096U && m >= 8U && m <= 64U && k >= 1024U && k <= 4096U);
        const bool use_128_split = !bi && (m > 64U && m <= 128U && n >= 2048U && n <= 4096U && k >= 8192U);
        if (bi) {
            plan.split = 1U;
            name = "gemm_wmma_w4a16_16x128_split_k";
            plan.grid_x = (n / MF_W_ROW_TILE) * MF_W_GEMV_THREADS;
            plan.grid_y = (m + 15U) / 16U;
            plan.grid_z = 1U;
        } else if (use_n64) {
            const uint32_t wg_x = n / 64U;
            plan.split = 1U;
            plan.wg_threads = 128U;
            if (m > 32U) {
                name = "gemm_wmma_w4a16_64x64";
                plan.grid_y = (m + 63U) / 64U;
            } else if (m > 16U) {
                name = "gemm_wmma_w4a16_32x64";
                plan.grid_y = (m + 31U) / 32U;
            } else {
                name = "gemm_wmma_w4a16_16x64";
                plan.grid_y = (m + 15U) / 16U;
            }
            plan.grid_x = wg_x * plan.wg_threads;
            plan.grid_z = 1U;
        } else if (use_128_split) {
            const uint32_t wg_x = n / MF_W_ROW_TILE;
            const uint32_t wg_y = (m + 127U) / 128U;
            plan.split = (k >= 8192U) ? 3U : 2U;
            name = "gemm_wmma_w4a16_128x128_split_k";
            plan.grid_x = wg_x * MF_W_GEMV_THREADS;
            plan.grid_y = wg_y;
            plan.grid_z = plan.split;
        } else {
            const uint32_t cu = (dev != NULL && dev->cu_count != NULL) ? dev->cu_count() : 12U;
            const mf_hw_desc_t hw = rdna3_active_hw_desc(cu);
            static const mf_gemm_tile_candidate_t kRdna3WmmaTiles[] = {
                {16U, 128U, 32U, 1U, 0U, MF_W_GEMV_THREADS, 16384U, 8U, 0U},
                {32U, 128U, 32U, 1U, 0U, MF_W_GEMV_THREADS, 24576U, 8U, 1U},
                {64U, 128U, 32U, 1U, 4U, MF_W_GEMV_THREADS, 32768U, 8U, 2U},
            };
            mf_gemm_cost_plan_t cost_plan;
            const bool have_plan = mf_select_gemm_plan_cached(
                &hw, MF_GEMM_KIND_W4A16, m, n, k, MF_W_GROUP_SIZE, kRdna3WmmaTiles, 3U, 0x52444E33U,
                &cost_plan);
            const uint32_t tile_m =
                have_plan ? cost_plan.tile_m : (m > 32U ? 64U : (m > 16U ? 32U : 16U));
            const uint32_t wg_x = n / MF_W_ROW_TILE;
            const uint32_t wg_y = (m + tile_m - 1U) / tile_m;
            /* Preserve exact M=1 vs M=2..31 split-K reduction order for small-batch parity;
             * use the full HWDesc roofline split_k for M >= 32 prefill/large-batch. */
            plan.split = (m < 32U) ? mf_matmul_choose_split_k(n, k)
                                   : (have_plan ? cost_plan.split_k : mf_matmul_choose_split_k(n, k));
            static int wmma16_split_cap = -1;
            if (wmma16_split_cap < 0) {
                const char *sc = getenv("MF_METAFLUX_WMMA16_SPLIT_CAP");
                wmma16_split_cap = sc ? atoi(sc) : 0;
            }
            if (m >= 32U && wmma16_split_cap > 0 && plan.split > (uint32_t)wmma16_split_cap) {
                plan.split = (uint32_t)wmma16_split_cap;
            }
            if (hw.batch_invariant != 0U) {
                plan.split = 1U;
            }
            name = tile_m == 64U ? "gemm_wmma_w4a16_64x128_split_k"
                                 : (tile_m == 32U ? "gemm_wmma_w4a16_32x128_split_k"
                                                  : "gemm_wmma_w4a16_16x128_split_k");
            plan.grid_x = wg_x * MF_W_GEMV_THREADS;
            plan.grid_y = wg_y;
            plan.grid_z = plan.split;
        }
    } else if (batched) {
        plan.split = 1U;
        const bool prefill64 = w4 && (m % MF_W_ROW_TILE) != 0U &&
            (m <= 64U || (m % 64U) == 0U || (m % MF_W_ROW_TILE) <= 64U);
        const uint32_t tile_rows = prefill64 ? 64U : MF_W_ROW_TILE;
        plan.tiled_m = ((m + tile_rows - 1U) / tile_rows) * tile_rows;
        if (w4) {
            if (allow_tail && plan.tiled_m != m) {
                const char *tail_name = prefill64 ? "gemm_wmma_w4a16_64x128_tail" : "gemm_wmma_w4a16_tail";
                const uint64_t tail_k = dev->get_kernel_object(tail_name);
                if (tail_k) {
                    name = tail_name;
                    plan.tail_safe = true;
                } else {
                    name = prefill64 ? (has_bias ? "gemm_wmma_w4a16_64x128_bias" : "gemm_wmma_w4a16_64x128")
                                     : (has_bias ? "gemm_wmma_w4a16_bias" : "gemm_wmma_w4a16");
                }
            } else if (prefill64) {
                name = has_bias ? "gemm_wmma_w4a16_64x128_bias" : "gemm_wmma_w4a16_64x128";
            } else {
                name = has_bias ? "gemm_wmma_w4a16_bias" : "gemm_wmma_w4a16";
            }
        } else {
            name = "gemm_wmma_w8a16";
        }
        plan.grid_x = (n / MF_W_ROW_TILE) * MF_W_GEMV_THREADS;
        plan.grid_y = plan.tiled_m / tile_rows;
        plan.grid_z = 1;
    } else {
        plan.split = mf_matmul_choose_split_k(n, k);
        if (w4 && m <= 8U && n <= 1024U && k >= 2048U &&
            (k % (16U * MF_W_GROUP_SIZE)) == 0U && plan.split < 16U) {
            plan.split = 16U;
        }
        if (shared_rows) {
            static const char *const row_kernels[] = {
                "gemv_w4a16_rows5", "gemv_w4a16_rows6", "gemv_w4a16_rows7", "gemv_w4a16_rows8"
            };
            static const char *const small_row_kernels[] = {
                "gemv_w4a16_rows2", "gemv_w4a16_rows3", "gemv_w4a16_rows4_exact"
            };
            if (m <= 4U) name = small_row_kernels[m - 2U];
            else if (wide_rows) name = row_kernels[(m < 8U ? m : 8U) - 5U];
            else name = "gemv_w4a16_rows4";
        } else if (w4) name = fused_cast ? "gemv_w4a16_x4_lds_cast" : "gemv_w4a16_nibble_x4_split_k";
        else name = "gemv_w8a16_split_k";
        plan.grid_x = ((n / cols + MF_W_GEMV_THREADS - 1U) / MF_W_GEMV_THREADS) * MF_W_GEMV_THREADS;
        plan.grid_y = plan.split;
        const uint32_t rows = wide_rows ? 8U : 4U;
        plan.grid_z = shared_rows ? (m + rows - 1U) / rows : 1U;
    }
    if (!fused_cast && !(plan.cast = dev->get_kernel_object("cast_f32_to_f16"))) return NULL;
    plan.kernel = dev->get_kernel_object(name);
    if (!plan.kernel || dev->query_kernel_group_segment_size(name, &plan.kernel_lds)) return NULL;
    if (plan.split > 1U) {
        if ((has_bias || allow_tail) && (n & 3U) == 0U) {
            plan.reduce = dev->get_kernel_object("split_k_reduce_f4_2d");
            if (!plan.reduce || dev->query_kernel_group_segment_size("split_k_reduce_f4_2d", &plan.reduce_lds))
                return NULL;
            plan.reduce_2d = true;
            plan.reduce_x = ((n / 4U + MF_W_GEMV_THREADS - 1U) / MF_W_GEMV_THREADS) * MF_W_GEMV_THREADS;
        } else {
            plan.reduce = dev->get_kernel_object("split_k_reduce");
            if (!plan.reduce || dev->query_kernel_group_segment_size("split_k_reduce", &plan.reduce_lds))
                return NULL;
            const uint32_t elements = (shared_rows || wmma16) ? m * n : n;
            plan.reduce_x = ((elements / 4U + MF_W_GEMV_THREADS - 1U) / MF_W_GEMV_THREADS) * MF_W_GEMV_THREADS;
        }
    }
    *slot = plan;
    return slot;
}
