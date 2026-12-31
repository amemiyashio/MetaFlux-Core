#ifndef METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_DECODE_GEMV_HPP
#define METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_DECODE_GEMV_HPP

#include "metaflux/compute/core/registry.hpp"
#include "metaflux/compute/core/traits.hpp"

namespace metaflux::operators::amd_rdna3 {

class Rdna3DecodeGemvExecutor final : public GemmExecutor {
public:
  Rdna3DecodeGemvExecutor();
  ~Rdna3DecodeGemvExecutor() override = default;

  OperatorStatus execute(const mf_gemm_descriptor_t& desc, mf_compute_context* context) override;

  /// Returns the OpenCL C source for Split-K 128-bit DPP Wave-Shuffle GEMV kernel.
  static const char* get_decode_gemv_kernel_source();
};

} // namespace metaflux::operators::amd_rdna3

#endif // METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_DECODE_GEMV_HPP
