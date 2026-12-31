#ifndef METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_DIRECT_TO_KV_HPP
#define METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_DIRECT_TO_KV_HPP

#include "metaflux/contracts/operator/attention.h"
#include "metaflux/compute/core/registry.hpp"

namespace metaflux::operators::amd_rdna3 {

class Rdna3DirectToKvExecutor : public DirectToKvExecutor {
public:
  Rdna3DirectToKvExecutor();
  ~Rdna3DirectToKvExecutor() override = default;

  OperatorStatus execute(const mf_direct_to_kv_descriptor_t& desc, mf_compute_context* context) override;

  static const char* get_direct_to_kv_kernel_source();
};

} // namespace metaflux::operators::amd_rdna3

#endif // METAFLUX_OPERATORS_TARGETS_AMD_RDNA3_DIRECT_TO_KV_HPP
