#ifndef METAFLUX_OPERATORS_SPECULATIVE_VERIFIER_HPP
#define METAFLUX_OPERATORS_SPECULATIVE_VERIFIER_HPP

#include "metaflux/contracts/operator/speculative.h"
#include <cstdint>

namespace metaflux::operators {

struct SpeculativePlan {
  uint32_t active_waves{0};
  uint32_t vocab_chunks{1};
  uint32_t total_workgroups{1};
  float estimated_speedup{1.0f};
  uint32_t shared_lds_bytes{0};
};

class SpeculativeVerifier {
public:
  /// Plan speculative verification kernel dispatch configuration.
  /// Launches SIMD-parallel waves across vocabulary chunks to perform fast argmax or top-p sampling.
  static SpeculativePlan plan(
      const mf_speculative_verify_descriptor_t& desc,
      uint32_t target_simds = 24);

  /// Reference CPU verification for Greedy mode:
  /// Matches target_argmax(logits[i]) == draft_tokens[i].
  /// Stops at first mismatch, writing accepted tokens, accepted count, and bonus token.
  static uint32_t verify_greedy(
      const uint32_t* draft_tokens,
      const float* target_logits,
      uint32_t num_candidates,
      uint32_t vocab_size,
      uint32_t* accepted_tokens_out,
      uint32_t& bonus_token_out);
};

} // namespace metaflux::operators

#endif // METAFLUX_OPERATORS_SPECULATIVE_VERIFIER_HPP
