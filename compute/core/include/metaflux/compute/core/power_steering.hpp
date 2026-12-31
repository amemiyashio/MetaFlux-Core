#ifndef METAFLUX_OPERATORS_POWER_STEERING_HPP
#define METAFLUX_OPERATORS_POWER_STEERING_HPP

#include "metaflux/contracts/hal/power.h"
#include "metaflux/contracts/operator/power_steering.h"
#include <cstdint>

namespace metaflux::operators {

struct PowerSteeringPlan {
  float cpu_idle_power_watts{1.5f};
  float cpu_active_poll_power_watts{22.0f};
  float gpu_budget_watts{33.5f};
  float power_diverted_to_gpu_watts{20.5f};
  uint32_t sustained_gpu_clock_mhz{2650};
  float effective_compute_boost_ratio{1.45f};
};

class PowerSteeringCoordinator {
public:
  /// Plan SoC-level power budget reallocation between Zen4 CPU cores and RDNA3 GPU.
  /// When CPU enters C6 sleep during kernel execution, package power is redirected
  /// to the GPU, preventing thermal throttling from 2.7 GHz down to 1.6 GHz.
  static PowerSteeringPlan plan(const mf_power_steering_descriptor_t& desc);

  /// Simulate dynamic power shifting across a target package power limit (e.g. 35W, 45W, 54W)
  static float estimate_gpu_tflops(
      float package_power_watts,
      mf_power_steering_mode_t mode,
      float peak_sol_tflops = 15.42f);

  /// Translate an analytical SoC power-steering descriptor into a concrete C17 backend
  /// power policy consumable by MF_BACKEND_EXT_POWER_V1 (Vulkan-Uni / AMD KFD).
  static mf_power_policy_v1 to_backend_power_policy(const mf_power_steering_descriptor_t& desc);
};

} // namespace metaflux::operators

#endif // METAFLUX_OPERATORS_POWER_STEERING_HPP
