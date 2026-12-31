#ifndef METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_PAGED_ATTENTION_HPP
#define METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_PAGED_ATTENTION_HPP

#include "metaflux/compute/core/registry.hpp"
#include "metaflux/compute/core/traits.hpp"

namespace metaflux::operators::amd_rdna3 {

class Rdna3AttentionExecutor final : public AttentionExecutor {
public:
  Rdna3AttentionExecutor();
  ~Rdna3AttentionExecutor() override = default;

  OperatorStatus execute(const mf_paged_attention_descriptor_t& desc, mf_compute_context* context) override;

  /// Returns the OpenCL C source for vectorized 128-bit DPP PagedAttention kernel.
  static const char* get_attention_kernel_source();
};

} // namespace metaflux::operators::amd_rdna3

#endif // METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_PAGED_ATTENTION_HPP
