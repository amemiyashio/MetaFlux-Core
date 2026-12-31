#include "metaflux/compute/kernels/amd_rdna3/power_steering.hpp"
#include "metaflux/compute/core/power_steering.hpp"

namespace metaflux::operators::amd_rdna3 {

Rdna3PowerSteeringExecutor::Rdna3PowerSteeringExecutor() = default;

OperatorStatus Rdna3PowerSteeringExecutor::execute(
    const mf_power_steering_descriptor_t& desc, mf_compute_context* context) {
  if (context) return execute_context(TargetBackend::AmdRdna3,MF_COMPUTE_POWER,&desc,sizeof(desc),context);
  if (desc.target_package_power_watts < 10.0f || desc.target_package_power_watts > 65.0f) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.mode > MF_POWER_STEERING_MODE_SMU_BOOST) {
    return OperatorStatus::Unsupported;
  }

  [[maybe_unused]] auto plan = PowerSteeringCoordinator::plan(desc);

  return OperatorStatus::Unsupported;
}

} // namespace metaflux::operators::amd_rdna3
