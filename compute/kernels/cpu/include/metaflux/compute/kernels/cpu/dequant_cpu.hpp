#ifndef METAFLUX_OPERATORS_TARGETS_CPU_DEQUANT_CPU_HPP
#define METAFLUX_OPERATORS_TARGETS_CPU_DEQUANT_CPU_HPP

#include "metaflux/compute/core/registry.hpp"
#include "metaflux/compute/core/traits.hpp"

namespace metaflux::operators::cpu {

class CpuDequantExecutor final : public DequantExecutor {
public:
  CpuDequantExecutor();
  ~CpuDequantExecutor() override = default;

  OperatorStatus execute(const mf_dequant_descriptor_t& desc, mf_compute_context* context) override;
};

} // namespace metaflux::operators::cpu

#endif // METAFLUX_OPERATORS_TARGETS_CPU_DEQUANT_CPU_HPP
