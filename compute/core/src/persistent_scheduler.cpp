#include "metaflux/compute/core/persistent_scheduler.hpp"
#include "metaflux/compute/core/tiling.hpp"

namespace metaflux::operators {

PersistentGridConfig PersistentTaskScheduler::plan_persistent_grid(
    uint64_t m, uint64_t n, uint64_t /*k*/,
    uint32_t num_wgp,
    uint32_t waves_per_simd,
    uint32_t tile_m,
    uint32_t tile_n) {
  PersistentGridConfig config{};
  config.tile_size_m = tile_m > 0 ? tile_m : 256;
  config.tile_size_n = tile_n > 0 ? tile_n : 256;
  config.tile_size_k = 64;

  config.tiles_m = static_cast<uint32_t>((m + config.tile_size_m - 1) / config.tile_size_m);
  config.tiles_n = static_cast<uint32_t>((n + config.tile_size_n - 1) / config.tile_size_n);
  config.total_tiles = config.tiles_m * config.tiles_n;

  // On RDNA3 (gfx1103), each WGP contains 2 CUs (4 SIMD32s).
  // Launching 2 workgroups per WGP (or 1 per CU) saturates the physical SIMDs.
  uint32_t persistent_wgs = num_wgp * waves_per_simd;
  if (persistent_wgs > config.total_tiles && config.total_tiles > 0) {
    persistent_wgs = config.total_tiles;
  }
  config.active_workgroups = persistent_wgs > 0 ? persistent_wgs : 1;
  config.use_snake_traversal = true;

  return config;
}

void PersistentTaskScheduler::map_tile_id(
    uint32_t tile_id,
    const PersistentGridConfig& config,
    uint32_t& out_tile_m,
    uint32_t& out_tile_n) {
  if (config.tiles_m == 0 || config.tiles_n == 0) {
    out_tile_m = 0;
    out_tile_n = 0;
    return;
  }
  if (config.use_snake_traversal) {
    TilingPlanner::map_workgroup_snake(
        tile_id, config.tiles_m, config.tiles_n, out_tile_m, out_tile_n);
  } else {
    out_tile_n = tile_id / config.tiles_m;
    out_tile_m = tile_id % config.tiles_m;
  }
}

PersistentGridConfig PersistentTaskScheduler::plan_cluster_wgp_grid(
    uint64_t m, uint64_t n, uint64_t k,
    uint32_t num_wgp,
    uint32_t workgroups_per_wgp,
    uint32_t tile_m,
    uint32_t tile_n) {
  auto cfg = plan_persistent_grid(m, n, k, num_wgp, workgroups_per_wgp, tile_m, tile_n);
  // Ensure active workgroups are an even multiple to enforce complete WGP pairings
  if (cfg.active_workgroups > 1 && (cfg.active_workgroups % 2 != 0)) {
    cfg.active_workgroups += 1;
  }
  return cfg;
}

void PersistentTaskScheduler::map_wgp_cluster_affinity(
    uint32_t logical_wg_id,
    const PersistentGridConfig& config,
    uint32_t& physical_wgp_id,
    uint32_t& cu_in_wgp,
    uint32_t& partner_wg_id) {
  uint32_t num_wgp = config.active_workgroups / 2;
  if (num_wgp == 0) {
    num_wgp = 1;
  }
  physical_wgp_id = (logical_wg_id / 2) % num_wgp;
  cu_in_wgp = logical_wg_id % 2;
  partner_wg_id = logical_wg_id ^ 1;
  if (partner_wg_id >= config.active_workgroups) {
    partner_wg_id = logical_wg_id;
  }
}

} // namespace metaflux::operators
