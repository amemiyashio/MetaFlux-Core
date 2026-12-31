#ifndef METAFLUX_OPERATORS_TARGETS_CPU_GEMM_CPU_HPP
#define METAFLUX_OPERATORS_TARGETS_CPU_GEMM_CPU_HPP

#include "metaflux/compute/core/registry.hpp"
#include "metaflux/compute/core/traits.hpp"

namespace metaflux::operators::cpu {

class CpuGemmExecutor final : public GemmExecutor {
public:
  CpuGemmExecutor();
  ~CpuGemmExecutor() override = default;

  OperatorStatus execute(const mf_gemm_descriptor_t& desc, mf_compute_context* context) override;
};

void register_cpu_operators();

} // namespace metaflux::operators::cpu

#endif // METAFLUX_OPERATORS_TARGETS_CPU_GEMM_CPU_HPP
