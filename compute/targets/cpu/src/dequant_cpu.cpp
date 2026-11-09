#include "metaflux/operators/targets/cpu/dequant_cpu.hpp"

namespace metaflux::operators::cpu {

CpuDequantExecutor::CpuDequantExecutor() = default;

OperatorStatus CpuDequantExecutor::execute(
    const mf_dequant_descriptor_t& desc, mf_compute_context* context) {
  if (context) return execute_context(TargetBackend::Cpu,MF_COMPUTE_DEQUANT,&desc,sizeof(desc),context);
  if (desc.m == 0 || desc.n == 0 || desc.k == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.mode == MF_DEQUANT_MODE_NONE) {
    return OperatorStatus::Unsupported;
  }
  if (desc.packed_weights_ptr == 0 || desc.scales_ptr == 0 ||
      desc.activation_ptr == 0 || desc.out_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }

  return OperatorStatus::Unsupported;
}

} // namespace metaflux::operators::cpu
