#include "metaflux/compute/kernels/cpu/direct_to_kv_cpu.hpp"
#include "metaflux/compute/core/direct_to_kv.hpp"

namespace metaflux::operators::cpu {

CpuDirectToKvExecutor::CpuDirectToKvExecutor() = default;

OperatorStatus CpuDirectToKvExecutor::execute(
    const mf_direct_to_kv_descriptor_t& desc, mf_compute_context* context) {
  if (context) return execute_context(TargetBackend::Cpu,MF_COMPUTE_DIRECT_KV,&desc,sizeof(desc),context);
  if (desc.batch_size == 0 || desc.seq_len == 0 ||
      desc.num_heads_q == 0 || desc.num_heads_kv == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.head_dim == 0 || desc.rotary_dim == 0 || desc.rotary_dim > desc.head_dim) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.qkv_in_ptr == 0 || desc.rope_cos_sin_ptr == 0 ||
      desc.k_cache_dest_ptr == 0 || desc.v_cache_dest_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.quant_mode != 0 && desc.kv_scales_dest_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }

  [[maybe_unused]] auto plan = DirectToKvPipeline::plan(desc);

  return OperatorStatus::Unsupported;
}

} // namespace metaflux::operators::cpu
