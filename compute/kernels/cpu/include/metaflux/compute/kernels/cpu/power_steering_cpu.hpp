#ifndef METAFLUX_OPERATORS_TARGETS_CPU_POWER_STEERING_CPU_HPP
#define METAFLUX_OPERATORS_TARGETS_CPU_POWER_STEERING_CPU_HPP

#include "metaflux/contracts/operator/power_steering.h"
#include "metaflux/compute/core/registry.hpp"

namespace metaflux::operators::cpu {

class CpuPowerSteeringExecutor : public PowerSteeringExecutor {
public:
  CpuPowerSteeringExecutor();
  ~CpuPowerSteeringExecutor() override = default;

  OperatorStatus execute(const mf_power_steering_descriptor_t& desc, mf_compute_context* context) override;
};

} // namespace metaflux::operators::cpu

#endif // METAFLUX_OPERATORS_TARGETS_CPU_POWER_STEERING_CPU_HPP
