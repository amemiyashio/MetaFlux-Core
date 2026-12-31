#include "metaflux/compute/kernels/cpu/flash_decoding_cpu.hpp"
#include "metaflux/compute/core/flash_decoding.hpp"

namespace metaflux::operators::cpu {

CpuFlashDecodingExecutor::CpuFlashDecodingExecutor() = default;

OperatorStatus CpuFlashDecodingExecutor::execute(
    const mf_flash_decoding_descriptor_t& desc, mf_compute_context* context) {
  if (context) return execute_context(TargetBackend::Cpu,MF_COMPUTE_FLASH_DECODING,&desc,sizeof(desc),context);
  if (desc.batch_size == 0 || desc.num_heads_q == 0 || desc.num_heads_kv == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.head_dim == 0 || desc.seq_len_kv == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.q_ptr == 0 || desc.k_cache_ptr == 0 || desc.v_cache_ptr == 0 || desc.out_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }

  // CPU supports F16, BF16, FP8, and INT4 KV
  bool is_compressed = (desc.kv_dtype == MF_OPERATOR_DTYPE_FP8_E4M3 ||
                        desc.kv_dtype == MF_OPERATOR_DTYPE_FP8_E5M2 ||
                        desc.kv_dtype == MF_OPERATOR_DTYPE_I4 ||
                        desc.kv_dtype == MF_OPERATOR_DTYPE_U4);
  if (is_compressed && desc.kv_scale_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }

  auto plan = FlashDecodingPlanner::plan(desc, 16);
  if (plan.requires_reduction && (desc.mid_out_ptr == 0 || desc.mid_lse_ptr == 0)) {
    return OperatorStatus::InvalidArgs;
  }

  return OperatorStatus::Unsupported;
}

} // namespace metaflux::operators::cpu
