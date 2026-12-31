#include "metaflux/compute/core/power_steering.hpp"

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

mf_power_policy_v1 PowerSteeringCoordinator::to_backend_power_policy(
    const mf_power_steering_descriptor_t& desc) {
  mf_power_policy_v1 pol{};
  pol.struct_size = static_cast<uint32_t>(sizeof(pol));
  pol.flags = MF_POWER_FLAG_APPLY_SYSFS | MF_POWER_FLAG_NO_THRASH;
  if (desc.target_package_power_watts > 0.0f) {
    pol.target_ppt_mw = static_cast<uint32_t>(desc.target_package_power_watts * 1000.0f);
  }
  if (desc.target_gpu_clock_mhz > 0U) {
    pol.sclk_max_mhz = desc.target_gpu_clock_mhz;
    pol.effective_clock_mhz = desc.target_gpu_clock_mhz;
  }
  switch (desc.mode) {
    case MF_POWER_STEERING_MODE_C6_INTERRUPT_WAIT:
      pol.mode = MF_POWER_MODE_EFFICIENCY;
      pol.base_preset = MF_POWER_MODE_EFFICIENCY;
      pol.efficiency_tier = (desc.target_gpu_clock_mhz > 0U && desc.target_gpu_clock_mhz <= 1200U)
                                ? MF_POWER_EFF_TIER_ECO_LOW_SCLK
                                : MF_POWER_EFF_TIER_SWEETSPOT;
      pol.wait_policy = MF_POWER_WAIT_INTERRUPT_C6;
      pol.spin_threshold_us = 0U;
      pol.flags |= MF_POWER_FLAG_EXPLICIT_SPIN_US | MF_POWER_FLAG_LOCK_MCLK_HIGH;
      break;
    case MF_POWER_STEERING_MODE_SMU_BOOST:
      pol.mode = MF_POWER_MODE_PERFORMANCE;
      pol.base_preset = MF_POWER_MODE_PERFORMANCE;
      pol.wait_policy = MF_POWER_WAIT_HYBRID_SPIN;
      pol.spin_threshold_us = 200U;
      pol.dpm_level = MF_POWER_DPM_PROFILE_PEAK;
      pol.flags |= MF_POWER_FLAG_EXPLICIT_SPIN_US;
      break;
    case MF_POWER_STEERING_MODE_ACTIVE_POLL:
    default:
      pol.mode = MF_POWER_MODE_PERFORMANCE;
      pol.base_preset = MF_POWER_MODE_PERFORMANCE;
      pol.wait_policy = MF_POWER_WAIT_ACTIVE_POLL;
      pol.spin_threshold_us = 200U;
      pol.dpm_level = MF_POWER_DPM_PROFILE_PEAK;
      pol.flags |= MF_POWER_FLAG_EXPLICIT_SPIN_US;
      break;
  }
  return pol;
}

} // namespace metaflux::operators
