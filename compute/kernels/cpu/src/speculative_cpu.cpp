#include "metaflux/compute/kernels/cpu/speculative_cpu.hpp"
#include "metaflux/compute/core/speculative_verifier.hpp"

namespace metaflux::operators::cpu {

CpuSpeculativeVerifier::CpuSpeculativeVerifier() = default;

OperatorStatus CpuSpeculativeVerifier::execute(
    const mf_speculative_verify_descriptor_t& desc, mf_compute_context* context) {
  if (context) return execute_context(TargetBackend::Cpu,MF_COMPUTE_SPECULATIVE,&desc,sizeof(desc),context);
  if (desc.batch_size == 0 || desc.num_candidates == 0 || desc.vocab_size == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.mode > MF_SPECULATIVE_MODE_TREE) {
    return OperatorStatus::Unsupported;
  }
  if (desc.draft_tokens_ptr == 0 || desc.target_logits_ptr == 0 ||
      desc.accepted_tokens_out_ptr == 0 || desc.num_accepted_out_ptr == 0 ||
      desc.bonus_token_out_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.mode == MF_SPECULATIVE_MODE_REJECTION_SAMPLING && desc.draft_probs_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.mode == MF_SPECULATIVE_MODE_TREE && desc.tree_mask_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }

  [[maybe_unused]] auto plan = SpeculativeVerifier::plan(desc, 16);

  return OperatorStatus::Unsupported;
}

} // namespace metaflux::operators::cpu
