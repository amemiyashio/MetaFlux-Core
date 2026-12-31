#ifndef METAFLUX_OPERATORS_TARGETS_CPU_DIRECT_TO_KV_CPU_HPP
#define METAFLUX_OPERATORS_TARGETS_CPU_DIRECT_TO_KV_CPU_HPP

#include "metaflux/contracts/operator/attention.h"
#include "metaflux/compute/core/registry.hpp"

namespace metaflux::operators::cpu {

class CpuDirectToKvExecutor : public DirectToKvExecutor {
public:
  CpuDirectToKvExecutor();
  ~CpuDirectToKvExecutor() override = default;

  OperatorStatus execute(const mf_direct_to_kv_descriptor_t& desc, mf_compute_context* context) override;
};

} // namespace metaflux::operators::cpu

#endif // METAFLUX_OPERATORS_TARGETS_CPU_DIRECT_TO_KV_CPU_HPP
