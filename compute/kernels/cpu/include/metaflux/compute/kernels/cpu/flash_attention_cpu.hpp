#ifndef METAFLUX_OPERATORS_TARGETS_CPU_FLASH_ATTENTION_CPU_HPP
#define METAFLUX_OPERATORS_TARGETS_CPU_FLASH_ATTENTION_CPU_HPP

#include "metaflux/compute/core/registry.hpp"
#include "metaflux/compute/core/traits.hpp"

namespace metaflux::operators::cpu {

class CpuFlashAttentionExecutor final : public FlashAttentionExecutor {
public:
  CpuFlashAttentionExecutor();
  ~CpuFlashAttentionExecutor() override = default;

  OperatorStatus execute(const mf_flash_attention_descriptor_t& desc, mf_compute_context* context) override;
};

} // namespace metaflux::operators::cpu

#endif // METAFLUX_OPERATORS_TARGETS_CPU_FLASH_ATTENTION_CPU_HPP
