#ifndef METAFLUX_OPERATORS_MICRO_PIPELINE_HPP
#define METAFLUX_OPERATORS_MICRO_PIPELINE_HPP

#include <cstdint>

namespace metaflux::operators {

struct PipelineScheduleConfig {
  uint32_t unroll_k{4};
  uint32_t max_vgprs{64};
  uint32_t target_waves_per_simd{4};
  bool enable_dual_issue{true};
  bool interleave_salu_valum{true};
};

class MicroPipelineScheduler {
public:
  /// Plan micro-pipelined instruction interleaving to maximize dual-issue execution
  /// and sustain IPC close to 2.0 while keeping VGPR usage within the target wave occupancy budget.
  static PipelineScheduleConfig plan_schedule(
      uint32_t tile_m, uint32_t tile_n, uint32_t tile_k,
      uint32_t target_occupancy_waves = 4);

  /// Compute estimated instructions and IPC for an unrolled WMMA compute loop.
  static float estimate_effective_ipc(const PipelineScheduleConfig& config);
};

} // namespace metaflux::operators

#endif // METAFLUX_OPERATORS_MICRO_PIPELINE_HPP
