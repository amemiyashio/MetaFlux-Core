#ifndef METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_FLASH_ATTENTION_HPP
#define METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_FLASH_ATTENTION_HPP

#include "metaflux/compute/core/registry.hpp"
#include "metaflux/compute/core/traits.hpp"

namespace metaflux::operators::amd_rdna3 {

class Rdna3FlashAttentionExecutor final : public FlashAttentionExecutor {
public:
  Rdna3FlashAttentionExecutor();
  ~Rdna3FlashAttentionExecutor() override = default;

  OperatorStatus execute(const mf_flash_attention_descriptor_t& desc, mf_compute_context* context) override;

  static const char* get_flash_attention_kernel_source();
};

} // namespace metaflux::operators::amd_rdna3

#endif // METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_FLASH_ATTENTION_HPP
