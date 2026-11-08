#include "metaflux/operators/targets/cpu/flash_attention_cpu.hpp"

namespace metaflux::operators::cpu {

CpuFlashAttentionExecutor::CpuFlashAttentionExecutor() = default;

OperatorStatus CpuFlashAttentionExecutor::execute(
    const mf_flash_attention_descriptor_t& desc, void* stream) {
  if (stream) return execute_context(TargetBackend::Cpu,MF_COMPUTE_FLASH_ATTENTION_DESCRIPTOR,&desc,sizeof(desc),stream);
  if (desc.batch_size == 0 || desc.num_heads_q == 0 || desc.num_heads_kv == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.head_dim == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.seq_len_q == 0 || desc.seq_len_kv == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.q_ptr == 0 || desc.k_ptr == 0 || desc.v_ptr == 0 || desc.out_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }

  return OperatorStatus::Unsupported;
}

} // namespace metaflux::operators::cpu
