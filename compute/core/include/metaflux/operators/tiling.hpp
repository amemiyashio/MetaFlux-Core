#ifndef METAFLUX_OPERATORS_TILING_HPP
#define METAFLUX_OPERATORS_TILING_HPP

#include "metaflux/compute/hw_cost_model.h"

#include <cstdint>
#include <span>
#include <vector>

namespace metaflux::operators {

struct BalancedStripeConfig {
  uint32_t num_stripes;
  uint32_t base_stripe_width;
  uint32_t extra_stripes; // Number of stripes with (base_stripe_width + 1)
  uint32_t tile_m;
  uint32_t tile_n;
  uint32_t tile_k;
};

struct SlcCacheConfig {
  uint32_t matrix_b_cache_bytes{0};
  uint32_t l2_capacity_bytes{2097152};
  float l2_occupancy_ratio{0.0f};
  bool enable_slc_bypass_a{true};
  uint32_t tile_m{256};
  uint32_t tile_n{256};
  uint32_t tile_k{64};
};

struct RegisterMicroTileConfig {
  uint32_t micro_tile_m{32};
  uint32_t micro_tile_n{32};
  uint32_t wmma_m{16};
  uint32_t wmma_n{16};
  uint32_t wmma_k{16};
  uint32_t wmma_count_per_step{4};
  uint32_t accumulator_registers{16};
  float lds_traffic_reduction_ratio{0.5f};
};

class TilingPlanner {
public:
  /// Plan balanced stripe partitioning for N dimension to eliminate DDR5 precharge conflicts.
  /// For instance, on 780M APU with N_workgroups=32, partitioning into 5 stripes [7, 7, 6, 6, 6]
  /// completely breaks the 4-wide DDR5 stride resonance that degrades L2 crossbar bandwidth.
  static BalancedStripeConfig plan_balanced_stripes(uint64_t m, uint64_t n, uint64_t k,
                                                   uint32_t total_n_workgroups,
                                                   uint32_t preferred_stripe_count = 5);

  /// Compute mapped (tile_x, tile_y) for a given linear workgroup ID based on balanced stripes.
  static void map_workgroup(uint32_t linear_wg_id,
                            const BalancedStripeConfig& config,
                            uint32_t grid_m,
                            uint32_t& out_tile_x,
                            uint32_t& out_tile_y);

  /// Compute mapped (tile_x, tile_y) using a Snake column traversal to maximize
  /// on-chip L2 cache reuse across adjacent workgroup blocks.
  static void map_workgroup_snake(uint32_t linear_wg_id,
                                  uint32_t grid_m,
                                  uint32_t grid_n,
                                  uint32_t& out_tile_x,
                                  uint32_t& out_tile_y);

  /// Plan 2 MB L2 cache residence with SLC (System Level Coherent) streaming bypass for Matrix A.
  /// Reserves 100% of L2 cache exclusively for Matrix B tiles to eliminate DDR5 bandwidth thrashing.
  static SlcCacheConfig plan_slc_l2_cache_residence(uint64_t m, uint64_t n, uint64_t k,
                                                   uint32_t l2_capacity_bytes = 2097152);

  /// Plan 2.5D register micro-tiling: expands Wave tile to 32x32 via 2x2 WMMA 16x16 grid,
  /// reducing LDS read traffic by 50% and amortizing operand loading across 4 WMMA operations.
  static RegisterMicroTileConfig plan_2_5d_register_micro_tile(uint32_t wave_size = 32);

  /// Analytical HWDesc roofline selector backed by pure-C17 hw_cost_model.
  static mf_hw_desc_t default_rdna3_hw(uint32_t cu_count = 12U) noexcept;
  static mf_gemm_cost_plan_t select_gemm_plan(const mf_hw_desc_t& hw, mf_gemm_kind_t kind,
                                              uint32_t m, uint32_t n, uint32_t k,
                                              uint32_t group_size,
                                              std::span<const mf_gemm_tile_candidate_t> candidates,
                                              uint32_t candidate_tag = 0U) noexcept;
  static uint32_t select_gemv_split_k(const mf_hw_desc_t& hw, uint32_t m, uint32_t n, uint32_t k,
                                      uint32_t group_size = 32U,
                                      uint32_t cols_per_wg = 256U) noexcept;
};

} // namespace metaflux::operators

#endif // METAFLUX_OPERATORS_TILING_HPP
