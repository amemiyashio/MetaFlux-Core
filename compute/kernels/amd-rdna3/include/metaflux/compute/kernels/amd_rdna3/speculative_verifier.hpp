#ifndef METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_SPECULATIVE_VERIFIER_HPP
#define METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_SPECULATIVE_VERIFIER_HPP

#include "metaflux/contracts/operator/speculative.h"
#include "metaflux/compute/core/registry.hpp"

namespace metaflux::operators::amd_rdna3 {

class Rdna3SpeculativeVerifier : public SpeculativeVerifierExecutor {
public:
  Rdna3SpeculativeVerifier();
  ~Rdna3SpeculativeVerifier() override = default;

  OperatorStatus execute(const mf_speculative_verify_descriptor_t& desc, mf_compute_context* context) override;

  static const char* get_speculative_verify_kernel_source();
};

} // namespace metaflux::operators::amd_rdna3

#endif // METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_SPECULATIVE_VERIFIER_HPP
