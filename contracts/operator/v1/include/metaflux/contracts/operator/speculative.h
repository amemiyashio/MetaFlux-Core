#ifndef METAFLUX_CONTRACTS_OPERATOR_SPECULATIVE_H
#define METAFLUX_CONTRACTS_OPERATOR_SPECULATIVE_H

#include "metaflux/contracts/operator/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum mf_speculative_verification_mode {
  MF_SPECULATIVE_MODE_GREEDY = 0,             /* Argmax matching between target and draft */
  MF_SPECULATIVE_MODE_REJECTION_SAMPLING = 1, /* Stochastic acceptance: min(1, P/Q) */
  MF_SPECULATIVE_MODE_TREE = 2,               /* Multi-candidate tree / Medusa / Eagle verification */
} mf_speculative_verification_mode_t;

typedef struct mf_speculative_verify_descriptor {
  uint32_t schema_version;
  uint32_t batch_size;
  uint32_t num_candidates;       /* Number of draft tokens (gamma, e.g. 4..6) */
  uint32_t vocab_size;          /* Target model vocab size (e.g. 32000, 128256) */
  uint32_t mode;                /* mf_speculative_verification_mode_t */
  float temperature;
  float top_p;

  uint64_t draft_tokens_ptr;        /* uint32_t [batch_size, num_candidates] */
  uint64_t target_logits_ptr;      /* float16/float32 [batch_size, num_candidates + 1, vocab_size] */
  uint64_t draft_probs_ptr;        /* float16/float32 [batch_size, num_candidates, vocab_size] (optional for greedy) */
  uint64_t tree_mask_ptr;          /* uint32_t [batch_size, num_candidates, num_candidates] (optional for tree) */

  uint64_t accepted_tokens_out_ptr; /* uint32_t [batch_size, num_candidates + 1] */
  uint64_t num_accepted_out_ptr;    /* uint32_t [batch_size] (accepted length 0..gamma) */
  uint64_t bonus_token_out_ptr;     /* uint32_t [batch_size] (next token after last accepted) */

  uint32_t reserved[4];
} mf_speculative_verify_descriptor_t;

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_CONTRACTS_OPERATOR_SPECULATIVE_H */
