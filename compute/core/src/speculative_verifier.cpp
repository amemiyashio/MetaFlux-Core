#include "metaflux/compute/core/speculative_verifier.hpp"

#include <algorithm>
#include <cmath>

namespace metaflux::operators {

SpeculativePlan SpeculativeVerifier::plan(
    const mf_speculative_verify_descriptor_t& desc,
    uint32_t target_simds) {
  SpeculativePlan plan{};
  if (desc.vocab_size == 0 || desc.num_candidates == 0) {
    return plan;
  }

  // Break vocab into chunks of 1024 or 2048 elements per workgroup
  constexpr uint32_t kVocabChunkSize = 2048;
  plan.vocab_chunks = (desc.vocab_size + kVocabChunkSize - 1) / kVocabChunkSize;
  if (plan.vocab_chunks == 0) {
    plan.vocab_chunks = 1;
  }

  // Workgroups = batch_size * (num_candidates + 1) * vocab_chunks
  uint32_t total_positions = desc.batch_size * (desc.num_candidates + 1);
  plan.total_workgroups = total_positions * plan.vocab_chunks;

  // Active waves (each workgroup typically 4 waves = 128 threads on RDNA3)
  plan.active_waves = plan.total_workgroups * 4;

  // LDS requirement per workgroup: local reduction across 4 waves (4 * sizeof(float2)) = 32 bytes
  plan.shared_lds_bytes = 256;

  // Estimated speedup based on an assumed 75% speculative acceptance rate:
  // Speedup = (1 + gamma * alpha) / (1 + overhead)
  float alpha = 0.75f;
  float gamma = static_cast<float>(desc.num_candidates);
  plan.estimated_speedup = (1.0f + gamma * alpha) / 1.15f; // ~2.5x to 3.5x for gamma=4..6

  return plan;
}

uint32_t SpeculativeVerifier::verify_greedy(
    const uint32_t* draft_tokens,
    const float* target_logits,
    uint32_t num_candidates,
    uint32_t vocab_size,
    uint32_t* accepted_tokens_out,
    uint32_t& bonus_token_out) {
  if (!draft_tokens || !target_logits || num_candidates == 0 || vocab_size == 0) {
    return 0;
  }

  uint32_t accepted_count = 0;

  for (uint32_t i = 0; i < num_candidates; ++i) {
    // Find argmax for position i
    const float* logits_i = target_logits + static_cast<uint64_t>(i) * vocab_size;
    uint32_t best_token = 0;
    float max_logit = logits_i[0];

    for (uint32_t v = 1; v < vocab_size; ++v) {
      if (logits_i[v] > max_logit) {
        max_logit = logits_i[v];
        best_token = v;
      }
    }

    if (best_token == draft_tokens[i]) {
      // Draft token verified and accepted!
      if (accepted_tokens_out) {
        accepted_tokens_out[accepted_count] = best_token;
      }
      accepted_count++;
    } else {
      // Speculative divergence: reject and use target model's corrected prediction as bonus token
      bonus_token_out = best_token;
      return accepted_count;
    }
  }

  // All gamma draft tokens were accepted!
  // Evaluate the bonus token from position gamma:
  const float* logits_last = target_logits + static_cast<uint64_t>(num_candidates) * vocab_size;
  uint32_t best_token = 0;
  float max_logit = logits_last[0];
  for (uint32_t v = 1; v < vocab_size; ++v) {
    if (logits_last[v] > max_logit) {
      max_logit = logits_last[v];
      best_token = v;
    }
  }
  bonus_token_out = best_token;

  return accepted_count;
}

} // namespace metaflux::operators
