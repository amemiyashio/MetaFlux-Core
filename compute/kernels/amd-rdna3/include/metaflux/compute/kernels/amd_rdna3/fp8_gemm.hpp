#ifndef METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_FP8_GEMM_HPP
#define METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_FP8_GEMM_HPP

#include "metaflux/compute/core/registry.hpp"
#include "metaflux/compute/core/traits.hpp"

namespace metaflux::operators::amd_rdna3 {

class Rdna3Fp8GemmExecutor final : public GemmExecutor {
public:
  Rdna3Fp8GemmExecutor();
  ~Rdna3Fp8GemmExecutor() override = default;

  OperatorStatus execute(const mf_gemm_descriptor_t& desc, mf_compute_context* context) override;

  static const char* get_fp8_wmma_kernel_source();
};

} // namespace metaflux::operators::amd_rdna3

#endif // METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_FP8_GEMM_HPP
