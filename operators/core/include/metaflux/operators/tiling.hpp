#ifndef METAFLUX_OPERATORS_TILING_HPP
#define METAFLUX_OPERATORS_TILING_HPP

#include <cstdint>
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
};

} // namespace metaflux::operators

#endif // METAFLUX_OPERATORS_TILING_HPP
