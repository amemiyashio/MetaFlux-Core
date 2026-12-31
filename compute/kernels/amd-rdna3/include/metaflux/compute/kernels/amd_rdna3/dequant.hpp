#ifndef METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_DEQUANT_HPP
#define METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_DEQUANT_HPP

#include "metaflux/compute/core/registry.hpp"
#include "metaflux/compute/core/traits.hpp"

namespace metaflux::operators::amd_rdna3 {

class Rdna3DequantExecutor final : public DequantExecutor {
public:
  Rdna3DequantExecutor();
  ~Rdna3DequantExecutor() override = default;

  OperatorStatus execute(const mf_dequant_descriptor_t& desc, mf_compute_context* context) override;

  /// Returns the OpenCL C source for on-the-fly W4A16 / W8A16 dequantization GEMV kernel.
  static const char* get_dequant_kernel_source();
};

} // namespace metaflux::operators::amd_rdna3

#endif // METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_DEQUANT_HPP
