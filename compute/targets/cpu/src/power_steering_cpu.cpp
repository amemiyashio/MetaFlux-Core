#include "metaflux/operators/targets/cpu/power_steering_cpu.hpp"
#include "metaflux/operators/power_steering.hpp"

namespace metaflux::operators::cpu {

CpuPowerSteeringExecutor::CpuPowerSteeringExecutor() = default;

OperatorStatus CpuPowerSteeringExecutor::execute(
    const mf_power_steering_descriptor_t& desc, void* stream) {
  if (stream) return execute_context(TargetBackend::Cpu,MF_COMPUTE_POWER_DESCRIPTOR,&desc,sizeof(desc),stream);
  if (desc.target_package_power_watts < 10.0f || desc.target_package_power_watts > 65.0f) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.mode > MF_POWER_STEERING_MODE_SMU_BOOST) {
    return OperatorStatus::Unsupported;
  }

  [[maybe_unused]] auto plan = PowerSteeringCoordinator::plan(desc);

  return OperatorStatus::Unsupported;
}

} // namespace metaflux::operators::cpu
