#include "metaflux/operators/tiling.hpp"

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

} // namespace metaflux::operators
