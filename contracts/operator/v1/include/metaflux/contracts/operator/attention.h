#ifndef METAFLUX_CONTRACTS_OPERATOR_ATTENTION_H
#define METAFLUX_CONTRACTS_OPERATOR_ATTENTION_H

#include "metaflux/contracts/operator/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mf_paged_attention_descriptor {
  uint32_t schema_version;
  uint32_t batch_size;
  uint32_t num_heads_q;
  uint32_t num_heads_kv;
  uint32_t head_dim;
  uint32_t max_context_len;
  uint32_t block_size;
  float sm_scale;

  uint64_t q_ptr;
  uint64_t k_cache_ptr;
  uint64_t v_cache_ptr;
  uint64_t block_tables_ptr;
  uint64_t context_lens_ptr;
  uint64_t out_ptr;

  uint32_t block_table_stride;
  uint32_t reserved;
} mf_paged_attention_descriptor_t;

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_CONTRACTS_OPERATOR_ATTENTION_H */
