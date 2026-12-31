#include "metaflux/compute/core/micro_pipeline.hpp"

namespace metaflux::operators {

PipelineScheduleConfig MicroPipelineScheduler::plan_schedule(
    uint32_t /*tile_m*/, uint32_t /*tile_n*/, uint32_t tile_k,
    uint32_t target_occupancy_waves) {
  PipelineScheduleConfig config{};
  config.target_waves_per_simd = target_occupancy_waves;

  // On RDNA3 (gfx1103), total physical VGPRs per SIMD32 is 256.
  // Max VGPRs allowed per wave to hit target occupancy:
  // Occupancy 4 waves -> <= 64 VGPRs
  // Occupancy 6 waves -> <= 42 VGPRs
  // Occupancy 8 waves -> <= 32 VGPRs
  if (target_occupancy_waves >= 8) {
    config.max_vgprs = 32;
    config.unroll_k = 2;
  } else if (target_occupancy_waves >= 6) {
    config.max_vgprs = 42;
    config.unroll_k = 2;
  } else {
    config.max_vgprs = 64;
    config.unroll_k = (tile_k >= 64) ? 4 : 2;
  }

  config.enable_dual_issue = true;
  config.interleave_salu_valum = true;

  return config;
}

float MicroPipelineScheduler::estimate_effective_ipc(const PipelineScheduleConfig& config) {
  if (!config.enable_dual_issue) {
    return 1.0f;
  }
  // With 4-way instruction interleaving (VMEM + SALU + VALU + WMMA),
  // dual-issue pair efficiency reaches 85-90% of theoretical 2.0 limit.
  if (config.interleave_salu_valum) {
    return 1.85f;
  }
  return 1.50f;
}

} // namespace metaflux::operators
