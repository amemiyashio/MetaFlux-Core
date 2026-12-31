#ifndef METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_DIRECT_LDS_DMA_HPP
#define METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_DIRECT_LDS_DMA_HPP

#include "metaflux/compute/core/registry.hpp"
#include "metaflux/compute/core/traits.hpp"

namespace metaflux::operators::amd_rdna3 {

class Rdna3DirectLdsDmaExecutor final : public GemmExecutor {
public:
  Rdna3DirectLdsDmaExecutor();
  ~Rdna3DirectLdsDmaExecutor() override = default;

  OperatorStatus execute(const mf_gemm_descriptor_t& desc, mf_compute_context* context) override;

  static const char* get_direct_lds_dma_kernel_source();
};

} // namespace metaflux::operators::amd_rdna3

#endif // METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_DIRECT_LDS_DMA_HPP
