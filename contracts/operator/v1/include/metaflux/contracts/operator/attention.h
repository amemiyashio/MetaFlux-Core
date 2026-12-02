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

typedef struct mf_flash_attention_descriptor {
  uint32_t schema_version;
  uint32_t batch_size;
  uint32_t num_heads_q;
  uint32_t num_heads_kv;
  uint32_t head_dim;
  uint32_t seq_len_q;
  uint32_t seq_len_kv;
  float sm_scale;
  uint8_t is_causal;
  uint8_t reserved[3];

  uint64_t q_ptr;
  uint64_t k_ptr;
  uint64_t v_ptr;
  uint64_t out_ptr;

  uint64_t q_stride_batch;
  uint64_t q_stride_head;
  uint64_t k_stride_batch;
  uint64_t k_stride_head;
  uint64_t v_stride_batch;
  uint64_t v_stride_head;
  uint64_t out_stride_batch;
  uint64_t out_stride_head;
} mf_flash_attention_descriptor_t;

typedef struct mf_flash_decoding_descriptor {
  uint32_t schema_version;
  uint32_t batch_size;
  uint32_t num_heads_q;
  uint32_t num_heads_kv;
  uint32_t head_dim;
  uint32_t seq_len_kv;
  uint32_t chunk_size;
  float sm_scale;

  uint32_t kv_dtype;
  uint32_t reserved0;

  uint64_t q_ptr;
  uint64_t k_cache_ptr;
  uint64_t v_cache_ptr;
  uint64_t kv_scale_ptr;

  uint64_t mid_out_ptr;
  uint64_t mid_lse_ptr;
  uint64_t out_ptr;

  uint32_t reserved[4];
} mf_flash_decoding_descriptor_t;

typedef struct mf_direct_to_kv_descriptor {
  uint32_t schema_version;
  uint32_t batch_size;
  uint32_t seq_len;
  uint32_t num_heads_q;
  uint32_t num_heads_kv;
  uint32_t head_dim;
  uint32_t rotary_dim;
  uint32_t quant_mode;

  uint64_t qkv_in_ptr;
  uint64_t rope_cos_sin_ptr;
  uint64_t paged_block_tables_ptr;
  uint64_t k_cache_dest_ptr;
  uint64_t v_cache_dest_ptr;
  uint64_t kv_scales_dest_ptr;
  uint64_t q_out_ptr;

  uint32_t reserved[4];
} mf_direct_to_kv_descriptor_t;

/* Multi-Head Latent Attention (MLA) paged KV descriptor for absorbed low-rank KV caches
 * (e.g. DeepSeek-V2/V3/R1 latent compression: shared c_KV [kv_lora_rank] + decoupled k_RoPE). */
typedef struct mf_mla_attention_descriptor {
  uint32_t schema_version;
  uint32_t batch_size;
  uint32_t num_heads_q;
  uint32_t kv_lora_rank;
  uint32_t qk_nope_head_dim;
  uint32_t qk_rope_head_dim;
  uint32_t v_head_dim;
  uint32_t block_size;
  uint32_t max_context_len;
  float sm_scale;

  uint64_t q_nope_ptr;
  uint64_t q_rope_ptr;
  uint64_t kv_latent_cache_ptr;
  uint64_t k_rope_cache_ptr;
  uint64_t block_tables_ptr;
  uint64_t context_lens_ptr;
  uint64_t out_ptr;

  uint32_t block_table_stride;
  uint32_t reserved[3];
} mf_mla_attention_descriptor_t;

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_CONTRACTS_OPERATOR_ATTENTION_H */
