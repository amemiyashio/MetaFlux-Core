#ifndef METAFLUX_OPERATORS_TARGETS_CPU_SPECULATIVE_CPU_HPP
#define METAFLUX_OPERATORS_TARGETS_CPU_SPECULATIVE_CPU_HPP

#include "metaflux/contracts/operator/speculative.h"
#include "metaflux/compute/core/registry.hpp"

namespace metaflux::operators::cpu {

class CpuSpeculativeVerifier : public SpeculativeVerifierExecutor {
public:
  CpuSpeculativeVerifier();
  ~CpuSpeculativeVerifier() override = default;

  OperatorStatus execute(const mf_speculative_verify_descriptor_t& desc, mf_compute_context* context) override;
};

} // namespace metaflux::operators::cpu

#endif // METAFLUX_OPERATORS_TARGETS_CPU_SPECULATIVE_CPU_HPP
