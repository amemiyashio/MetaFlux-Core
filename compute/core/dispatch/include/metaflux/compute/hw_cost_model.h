/* Hardware-parameterized analytical GEMM/GEMV tile & split-K cost model.
 * Pure C17 so both C dispatch targets (compute/targets/amd/rdna3/dispatch) and
 * C++ targets (compute/targets/vulkan-uni, compute/core) share one source of
 * truth without violating the C/C++ component language wall. */
#ifndef METAFLUX_COMPUTE_HW_COST_MODEL_H
#define METAFLUX_COMPUTE_HW_COST_MODEL_H

#include "metaflux/contracts/hal/api.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum mf_gemm_kind_t {
  MF_GEMM_KIND_W4A16 = 0,
  MF_GEMM_KIND_W8A16 = 1,
  MF_GEMM_KIND_FFN_SWIGLU_W4 = 2,
  MF_GEMM_KIND_AFFINE_U4 = 3,
  MF_GEMM_KIND_AFFINE_I6B = 4
} mf_gemm_kind_t;

typedef struct mf_hw_desc_t {
  uint32_t cu_count;                /* Compute Units / SMs (e.g., 12 on 780M) */
  uint32_t subgroup_size;           /* Wave / warp width (32 or 64) */
  uint32_t clock_mhz;               /* Sustained boost clock MHz */
  uint32_t wmma_flops_per_cu_cycle; /* Peak FP16->FP32 matrix FLOPs per CU per cycle */
  uint32_t dram_bw_gbps;            /* Sustained DRAM/HBM bandwidth (GB/s) */
  uint32_t l2_bw_gbps;              /* Aggregate L2 cache bandwidth (GB/s) */
  uint32_t l2_size_bytes;           /* Total L2 cache capacity (bytes) */
  uint32_t lds_bytes_per_cu;        /* Shared memory / LDS capacity per CU (bytes) */
  uint32_t max_wgs_per_cu;          /* Max concurrent workgroups per CU */
  uint32_t max_waves_per_cu;        /* Max concurrent subgroups/waves per CU */
  uint32_t wmma_m;                  /* Matrix instruction M (16; 0 if unavailable) */
  uint32_t wmma_n;                  /* Matrix instruction N (16) */
  uint32_t wmma_k;                  /* Matrix instruction K (16) */
  uint32_t has_coopmat_fp16;        /* 1 if FP16 CoopMat/WMMA available */
  uint32_t batch_invariant;         /* 1 if METAFLUX_BATCH_INVARIANT=1 (locks split_k=1) */
  uint32_t power_mode;              /* MF_POWER_MODE_* (AUTO/EFFICIENCY/PERFORMANCE/CUSTOM) */
  uint32_t energy_weight_q8;        /* 0..255 Q8.8 energy penalty (0 = pure latency optimal) */
} mf_hw_desc_t;

typedef struct mf_gemm_tile_candidate_t {
  uint32_t tile_m;         /* Output rows per WG (e.g., 16, 32, 64, 128) */
  uint32_t tile_n;         /* Output cols per WG (e.g., 64, 128) */
  uint32_t tile_k;         /* K step per main-loop iteration (e.g., 32) */
  uint32_t num_stages;     /* LDS pipeline stages (1 or 2) */
  uint32_t swizzle_tx;     /* Stripe swizzle width (0 = disabled, 4 or 8) */
  uint32_t wg_threads;     /* Threads per workgroup (e.g., 128 or 256) */
  uint32_t wg_lds_bytes;   /* Shared memory / LDS footprint per WG */
  uint32_t max_split_k;    /* Max allowed split_k for this template (0 = auto) */
  uint32_t template_index; /* Caller-defined template/shader tag */
} mf_gemm_tile_candidate_t;

typedef struct mf_gemm_cost_plan_t {
  uint32_t valid;
  uint32_t tile_m;
  uint32_t tile_n;
  uint32_t tile_k;
  uint32_t num_stages;
  uint32_t swizzle_tx;
  uint32_t wg_threads;
  uint32_t split_k;
  uint32_t template_index;
  uint32_t wgs_per_cu;
  uint32_t num_waves;
  uint64_t compute_ns;
  uint64_t memory_ns;
  uint64_t reduce_ns;
  uint64_t total_cost_ns;
} mf_gemm_cost_plan_t;

/* Returns 1 if METAFLUX_BATCH_INVARIANT=1 is active in the environment. */
uint32_t mf_hw_batch_invariant_env(void);

/* Construct a canonical RDNA3 / Radeon 780M hardware descriptor. */
mf_hw_desc_t mf_hw_desc_default_rdna3(uint32_t cu_count);

/* Derive a hardware descriptor from live Vulkan-Uni device capabilities. */
mf_hw_desc_t mf_hw_desc_from_vulkan_caps(const mf_backend_vulkan_uni_device_caps_v1 *caps,
                                         uint32_t cu_override);

/* Apply an active power policy (effective sweet-spot clock + energy weight) to hw. */
void mf_hw_desc_apply_power_policy(mf_hw_desc_t *hw, const mf_power_policy_v1 *policy);

/* Evaluate one tile candidate + split_k under the integer-ns roofline model. */
bool mf_evaluate_gemm_candidate(const mf_hw_desc_t *hw, mf_gemm_kind_t kind, uint32_t m,
                                uint32_t n, uint32_t k, uint32_t group_size,
                                const mf_gemm_tile_candidate_t *cand, uint32_t split_k,
                                mf_gemm_cost_plan_t *out_plan);

/* Select the lowest-cost legal (candidate, split_k) from a caller candidate table. */
bool mf_select_gemm_plan(const mf_hw_desc_t *hw, mf_gemm_kind_t kind, uint32_t m, uint32_t n,
                         uint32_t k, uint32_t group_size,
                         const mf_gemm_tile_candidate_t *candidates, uint32_t candidate_count,
                         mf_gemm_cost_plan_t *out_plan);

/* Cached wrapper (64-slot open-addressed TLS cache) for hot-path dispatchers. */
bool mf_select_gemm_plan_cached(const mf_hw_desc_t *hw, mf_gemm_kind_t kind, uint32_t m,
                                uint32_t n, uint32_t k, uint32_t group_size,
                                const mf_gemm_tile_candidate_t *candidates,
                                uint32_t candidate_count, uint32_t candidate_tag,
                                mf_gemm_cost_plan_t *out_plan);

/* Analytical CU-saturation + reduction-cost split-K selector for decode GEMV. */
uint32_t mf_select_gemv_split_k(const mf_hw_desc_t *hw, uint32_t m, uint32_t n, uint32_t k,
                                uint32_t group_size, uint32_t cols_per_wg);

/* FlashMLA-inspired overhead-aware greedy Split-KV plan for decode attention.
 * Runs in < 1 us on CPU (zero extra GPU kernel launch), avoids pathological
 * tiny splits below fixed_overhead_blocks, and forces num_splits = 1 under
 * METAFLUX_BATCH_INVARIANT=1. */
typedef struct mf_attn_split_kv_plan_t {
  uint32_t num_splits;
  uint32_t kv_block_size;
  uint32_t blocks_per_split;
  uint32_t fixed_overhead_blocks;
  uint64_t est_cost_ns;
} mf_attn_split_kv_plan_t;

mf_attn_split_kv_plan_t mf_select_attn_split_kv(const mf_hw_desc_t *hw, uint32_t n_q,
                                                uint32_t n_head_kv, uint32_t group,
                                                uint32_t n_kv, uint32_t kv_block_size,
                                                uint32_t max_splits_cap);

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_COMPUTE_HW_COST_MODEL_H */
