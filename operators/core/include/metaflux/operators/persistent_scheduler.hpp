#ifndef METAFLUX_OPERATORS_PERSISTENT_SCHEDULER_HPP
#define METAFLUX_OPERATORS_PERSISTENT_SCHEDULER_HPP

#include <cstdint>

namespace metaflux::operators {

struct PersistentGridConfig {
  uint32_t active_workgroups{12};
  uint32_t total_tiles{0};
  uint32_t tiles_m{0};
  uint32_t tiles_n{0};
  uint32_t tile_size_m{256};
  uint32_t tile_size_n{256};
  uint32_t tile_size_k{32};
  bool use_snake_traversal{true};
};

class PersistentTaskScheduler {
public:
  /// Plan persistent workgroup grid configuration for target hardware topology (e.g. 6 WGPs on 780M).
  /// Launches a fixed number of resident workgroups that dynamically pull tile tasks via atomic_fetch_add,
  /// completely amortizing hardware workgroup dispatch overhead.
  static PersistentGridConfig plan_persistent_grid(
      uint64_t m, uint64_t n, uint64_t k,
      uint32_t num_wgp = 6,
      uint32_t waves_per_simd = 2,
      uint32_t tile_m = 256,
      uint32_t tile_n = 256);

  /// Map dynamically stolen linear tile_id to 2D output tile coordinates (out_tile_m, out_tile_n)
  /// using Snake L2 Cache traversal to preserve Matrix B reuse in on-chip L2.
  static void map_tile_id(
      uint32_t tile_id,
      const PersistentGridConfig& config,
      uint32_t& out_tile_m,
      uint32_t& out_tile_n);

  /// Plan persistent WGP cluster grid configuration: binds pairs of workgroups to the
  /// same physical WGP (Dual-CU cluster) sharing 64 KiB LDS and instruction cache.
  static PersistentGridConfig plan_cluster_wgp_grid(
      uint64_t m, uint64_t n, uint64_t k,
      uint32_t num_wgp = 6,
      uint32_t workgroups_per_wgp = 2,
      uint32_t tile_m = 256,
      uint32_t tile_n = 256);

  /// Map logical workgroup ID to physical WGP cluster, CU index within WGP, and partner workgroup
  static void map_wgp_cluster_affinity(
      uint32_t logical_wg_id,
      const PersistentGridConfig& config,
      uint32_t& physical_wgp_id,
      uint32_t& cu_in_wgp,
      uint32_t& partner_wg_id);
};

} // namespace metaflux::operators

#endif // METAFLUX_OPERATORS_PERSISTENT_SCHEDULER_HPP
