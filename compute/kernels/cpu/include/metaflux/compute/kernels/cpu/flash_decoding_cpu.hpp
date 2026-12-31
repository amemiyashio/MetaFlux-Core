#ifndef METAFLUX_OPERATORS_TARGETS_CPU_FLASH_DECODING_CPU_HPP
#define METAFLUX_OPERATORS_TARGETS_CPU_FLASH_DECODING_CPU_HPP

#include "metaflux/contracts/operator/attention.h"
#include "metaflux/compute/core/registry.hpp"

namespace metaflux::operators::cpu {

class CpuFlashDecodingExecutor : public FlashDecodingExecutor {
public:
  CpuFlashDecodingExecutor();
  ~CpuFlashDecodingExecutor() override = default;

  OperatorStatus execute(const mf_flash_decoding_descriptor_t& desc, mf_compute_context* context) override;
};

} // namespace metaflux::operators::cpu

#endif // METAFLUX_OPERATORS_TARGETS_CPU_FLASH_DECODING_CPU_HPP
