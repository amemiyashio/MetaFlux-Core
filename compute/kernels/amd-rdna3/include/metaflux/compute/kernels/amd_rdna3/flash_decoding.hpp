#ifndef METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_FLASH_DECODING_HPP
#define METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_FLASH_DECODING_HPP

#include "metaflux/contracts/operator/attention.h"
#include "metaflux/compute/core/registry.hpp"

namespace metaflux::operators::amd_rdna3 {

class Rdna3FlashDecodingExecutor : public FlashDecodingExecutor {
public:
  Rdna3FlashDecodingExecutor();
  ~Rdna3FlashDecodingExecutor() override = default;

  OperatorStatus execute(const mf_flash_decoding_descriptor_t& desc, mf_compute_context* context) override;

  static const char* get_flash_decoding_stage1_kernel_source();
  static const char* get_flash_decoding_stage2_kernel_source();
};

} // namespace metaflux::operators::amd_rdna3

#endif // METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_FLASH_DECODING_HPP
