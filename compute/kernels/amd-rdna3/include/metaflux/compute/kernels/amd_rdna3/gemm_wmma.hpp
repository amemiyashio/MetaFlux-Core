#ifndef METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_GEMM_WMMA_HPP
#define METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_GEMM_WMMA_HPP

#include "metaflux/compute/core/registry.hpp"
#include "metaflux/compute/core/traits.hpp"

namespace metaflux::operators::amd_rdna3 {

struct Rdna3MmaTraits {
  static constexpr uint32_t tile_m = 16;
  static constexpr uint32_t tile_n = 16;
  static constexpr uint32_t tile_k = 16;
  static constexpr uint32_t waves_per_group = 8;
  static constexpr uint32_t vector_bytes = 16; // 128-bit dwordx4
  static constexpr bool supports_async_prefetch = true;
  static constexpr uint32_t warp_size = 32;
  static constexpr bool has_cross_lane_dpp = true;
};

static_assert(hal::HardwareMmaTraits<Rdna3MmaTraits>);
static_assert(hal::HardwareCopyTraits<Rdna3MmaTraits>);
static_assert(hal::HardwareShuffleTraits<Rdna3MmaTraits>);

class Rdna3GemmExecutor final : public GemmExecutor {
public:
  Rdna3GemmExecutor();
  ~Rdna3GemmExecutor() override = default;

  OperatorStatus execute(const mf_gemm_descriptor_t& desc, mf_compute_context* context) override;

  /// Returns the raw OpenCL C source text for the 12.14 TFLOP/s Balanced Stripe WMMA kernel.
  static const char* get_wmma_kernel_source();
};

/// Helper to register RDNA3 operators into the global OperatorRegistry.
void register_amd_rdna3_operators();

} // namespace metaflux::operators::amd_rdna3

#endif // METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_GEMM_WMMA_HPP
