#ifndef METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_POWER_STEERING_HPP
#define METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_POWER_STEERING_HPP

#include "metaflux/contracts/operator/power_steering.h"
#include "metaflux/compute/core/registry.hpp"

namespace metaflux::operators::amd_rdna3 {

class Rdna3PowerSteeringExecutor : public PowerSteeringExecutor {
public:
  Rdna3PowerSteeringExecutor();
  ~Rdna3PowerSteeringExecutor() override = default;

  OperatorStatus execute(const mf_power_steering_descriptor_t& desc, mf_compute_context* context) override;
};

} // namespace metaflux::operators::amd_rdna3

#endif // METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_POWER_STEERING_HPP
