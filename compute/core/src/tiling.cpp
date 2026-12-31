#include "metaflux/compute/core/tiling.hpp"

namespace metaflux::operators {

BalancedStripeConfig TilingPlanner::plan_balanced_stripes(
    uint64_t m, uint64_t n, uint64_t k,
    uint32_t total_n_workgroups,
    uint32_t preferred_stripe_count) {
  BalancedStripeConfig config{};
  config.tile_m = 256;
  config.tile_n = 256;
  config.tile_k = 64;

  if (total_n_workgroups == 0) {
    config.num_stripes = 1;
    config.base_stripe_width = 1;
    config.extra_stripes = 0;
    return config;
  }

  uint32_t stripes = preferred_stripe_count;
  if (stripes > total_n_workgroups) {
    stripes = total_n_workgroups;
  }
  if (stripes == 0) {
    stripes = 1;
  }

  config.num_stripes = stripes;
  config.base_stripe_width = total_n_workgroups / stripes;
  config.extra_stripes = total_n_workgroups % stripes;

  return config;
}

void TilingPlanner::map_workgroup(
    uint32_t linear_wg_id,
    const BalancedStripeConfig& config,
    uint32_t grid_m,
    uint32_t& out_tile_x,
    uint32_t& out_tile_y) {
  if (config.num_stripes == 0) {
    out_tile_x = 0;
    out_tile_y = linear_wg_id;
    return;
  }

  uint32_t wide_stripe_width = config.base_stripe_width + 1;
  uint32_t wide_stripe_capacity = config.extra_stripes * wide_stripe_width * grid_m;

  if (linear_wg_id < wide_stripe_capacity) {
    uint32_t stripe_id = linear_wg_id / (wide_stripe_width * grid_m);
    uint32_t within_stripe = linear_wg_id % (wide_stripe_width * grid_m);
    out_tile_x = within_stripe % wide_stripe_width + stripe_id * wide_stripe_width;
    out_tile_y = within_stripe / wide_stripe_width;
  } else {
    uint32_t remainder_id = linear_wg_id - wide_stripe_capacity;
    uint32_t base_stripe_capacity = config.base_stripe_width * grid_m;
    uint32_t stripe_id = config.extra_stripes + (base_stripe_capacity > 0 ? (remainder_id / base_stripe_capacity) : 0);
    uint32_t within_stripe = base_stripe_capacity > 0 ? (remainder_id % base_stripe_capacity) : 0;
    out_tile_x = (config.base_stripe_width > 0 ? (within_stripe % config.base_stripe_width) : 0) +
                 config.extra_stripes * wide_stripe_width +
                 (stripe_id - config.extra_stripes) * config.base_stripe_width;
    out_tile_y = config.base_stripe_width > 0 ? (within_stripe / config.base_stripe_width) : 0;
  }
}

void TilingPlanner::map_workgroup_snake(
    uint32_t linear_wg_id,
    uint32_t grid_m,
    uint32_t grid_n,
    uint32_t& out_tile_x,
    uint32_t& out_tile_y) {
  if (grid_m == 0 || grid_n == 0) {
    out_tile_x = 0;
    out_tile_y = 0;
    return;
  }
  uint32_t col = linear_wg_id / grid_m;
  uint32_t row_in_col = linear_wg_id % grid_m;
  if (col >= grid_n) {
    col = grid_n - 1;
  }
  out_tile_y = col;
  if ((col & 1U) == 0U) {
    out_tile_x = row_in_col;
  } else {
    out_tile_x = (grid_m - 1U) - row_in_col;
  }
}

SlcCacheConfig TilingPlanner::plan_slc_l2_cache_residence(
    uint64_t m, uint64_t n, uint64_t k,
    uint32_t l2_capacity_bytes) {
  SlcCacheConfig config{};
  config.l2_capacity_bytes = l2_capacity_bytes > 0 ? l2_capacity_bytes : 2097152;
  config.tile_m = 256;
  config.tile_n = 256;
  config.tile_k = 64;
  config.enable_slc_bypass_a = true;

  uint32_t single_b_tile_bytes = config.tile_k * config.tile_n * 2;
  config.matrix_b_cache_bytes = single_b_tile_bytes * 12;
  config.l2_occupancy_ratio = static_cast<float>(config.matrix_b_cache_bytes) /
                              static_cast<float>(config.l2_capacity_bytes);

  return config;
}

RegisterMicroTileConfig TilingPlanner::plan_2_5d_register_micro_tile(uint32_t /*wave_size*/) {
  RegisterMicroTileConfig config{};
  config.micro_tile_m = 32;
  config.micro_tile_n = 32;
  config.wmma_m = 16;
  config.wmma_n = 16;
  config.wmma_k = 16;
  config.wmma_count_per_step = 4;
  config.accumulator_registers = 16;
  config.lds_traffic_reduction_ratio = 0.5f;
  return config;
}

mf_hw_desc_t TilingPlanner::default_rdna3_hw(uint32_t cu_count) noexcept {
  return mf_hw_desc_default_rdna3(cu_count);
}

mf_gemm_cost_plan_t TilingPlanner::select_gemm_plan(
    const mf_hw_desc_t& hw, mf_gemm_kind_t kind, uint32_t m, uint32_t n, uint32_t k,
    uint32_t group_size, std::span<const mf_gemm_tile_candidate_t> candidates,
    uint32_t candidate_tag) noexcept {
  mf_gemm_cost_plan_t plan{};
  if (candidates.empty()) {
    return plan;
  }
  if (candidate_tag != 0U) {
    (void)mf_select_gemm_plan_cached(&hw, kind, m, n, k, group_size, candidates.data(),
                                     static_cast<uint32_t>(candidates.size()), candidate_tag,
                                     &plan);
  } else {
    (void)mf_select_gemm_plan(&hw, kind, m, n, k, group_size, candidates.data(),
                              static_cast<uint32_t>(candidates.size()), &plan);
  }
  return plan;
}

uint32_t TilingPlanner::select_gemv_split_k(const mf_hw_desc_t& hw, uint32_t m, uint32_t n,
                                            uint32_t k, uint32_t group_size,
                                            uint32_t cols_per_wg) noexcept {
  return mf_select_gemv_split_k(&hw, m, n, k, group_size, cols_per_wg);
}

} // namespace metaflux::operators
