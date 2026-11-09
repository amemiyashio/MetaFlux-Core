#include "metaflux/operators/targets/cpu/attention_cpu.hpp"

namespace metaflux::operators::cpu {

CpuAttentionExecutor::CpuAttentionExecutor() = default;

OperatorStatus CpuAttentionExecutor::execute(
    const mf_paged_attention_descriptor_t& desc, mf_compute_context* context) {
  if (context) return execute_context(TargetBackend::Cpu,MF_COMPUTE_ATTENTION,&desc,sizeof(desc),context);
  if (desc.batch_size == 0 || desc.num_heads_q == 0 || desc.num_heads_kv == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.head_dim == 0 || desc.block_size == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.q_ptr == 0 || desc.k_cache_ptr == 0 || desc.v_cache_ptr == 0 ||
      desc.block_tables_ptr == 0 || desc.out_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }

  return OperatorStatus::Unsupported;
}

} // namespace metaflux::operators::cpu
