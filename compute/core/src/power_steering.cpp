#include "metaflux/operators/power_steering.hpp"

#include <algorithm>

namespace metaflux::operators {

PowerSteeringPlan PowerSteeringCoordinator::plan(const mf_power_steering_descriptor_t& desc) {
  PowerSteeringPlan plan{};
  float ppt = desc.target_package_power_watts > 0.0f ? desc.target_package_power_watts : 35.0f;

  if (desc.mode == MF_POWER_STEERING_MODE_ACTIVE_POLL) {
    // CPU spins at high frequency, consuming ~22W
    plan.cpu_idle_power_watts = 22.0f;
    plan.gpu_budget_watts = std::max(5.0f, ppt - 22.0f);
    plan.power_diverted_to_gpu_watts = 0.0f;
    // GPU clocks down to ~1500-1800 MHz due to power throttling
    plan.sustained_gpu_clock_mhz = static_cast<uint32_t>(1400.0f + (plan.gpu_budget_watts / 25.0f) * 600.0f);
    plan.effective_compute_boost_ratio = 1.0f;
  } else {
    // C6 Interrupt Sleep or SMU Boost: CPU sleeps at ~1.5W
    plan.cpu_idle_power_watts = 1.5f;
    plan.gpu_budget_watts = std::max(10.0f, ppt - 1.5f);
    plan.power_diverted_to_gpu_watts = 20.5f;
    // Full power diverted: GPU sustains 2600-2700 MHz
    uint32_t target_clock = desc.target_gpu_clock_mhz > 0 ? desc.target_gpu_clock_mhz : 2650;
    plan.sustained_gpu_clock_mhz = std::min(2700U, target_clock);
    plan.effective_compute_boost_ratio = static_cast<float>(plan.sustained_gpu_clock_mhz) / 1800.0f;
  }

  return plan;
}

float PowerSteeringCoordinator::estimate_gpu_tflops(
    float package_power_watts,
    mf_power_steering_mode_t mode,
    float peak_sol_tflops) {
  mf_power_steering_descriptor_t desc{};
  desc.target_package_power_watts = package_power_watts;
  desc.mode = mode;
  auto plan_result = plan(desc);

  // Scaled by sustained clock ratio against 2700 MHz peak
  float clock_ratio = static_cast<float>(plan_result.sustained_gpu_clock_mhz) / 2700.0f;
  return peak_sol_tflops * clock_ratio;
}

} // namespace metaflux::operators
