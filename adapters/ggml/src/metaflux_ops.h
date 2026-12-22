/* Rotation, gated-linear-unit and attention dispatch for the MetaFlux ggml
 * backend. These complete the operator set an offloaded layer needs, so the
 * client no longer splits a layer across two backends.
 */

#ifndef METAFLUX_LLAMA_OPS_H
#define METAFLUX_LLAMA_OPS_H

#include "ggml.h"

#include <stdbool.h>

/* Whether the node is one of the families this backend executes. */
bool mf_meta_op(const struct ggml_tensor *node);
bool mf_ops_supported(const struct ggml_tensor * node);

/* Executes the node, returning false if it could not be dispatched. */
bool mf_ops_dispatch(struct ggml_tensor * node);
bool mf_ops_dispatch_versioned(struct ggml_tensor * node, uint64_t version);
bool mf_ops_dispatch_glu_f16(struct ggml_tensor * node, uint64_t dst_f16_va);
bool mf_ops_dispatch_attn_f16(struct ggml_tensor * node, uint64_t dst_f16_va,
                              uint64_t q_f16_override_va);
bool mf_ops_dispatch_attn_had_f16(struct ggml_tensor * node, const struct ggml_tensor * had_mat,
                                  uint64_t dst_f16_va, uint64_t q_f16_override_va);
bool mf_ops_dispatch_attn_had_f32(struct ggml_tensor * node, const struct ggml_tensor * had_mat,
                                  struct ggml_tensor * out_mm, uint64_t q_f16_override_va);
bool mf_ops_small_f32_matmul_supported(const struct ggml_tensor * node);
bool mf_ops_dispatch_small_f32_matmul_f16(struct ggml_tensor * node, uint64_t dst_f16_va,
                                          bool no_barrier);
bool mf_ops_dispatch_small_f32_matmul_kv(struct ggml_tensor * mm_node,
                                         struct ggml_tensor * kv_node,
                                         bool src_is_f16,
                                         bool no_barrier);
bool mf_ops_dispatch_rope_kv(struct ggml_tensor * rope_node, struct ggml_tensor * kv_node,
                             uint64_t version, bool no_barrier);
bool mf_ops_dispatch_rope_kv_override(struct ggml_tensor * rope_node, struct ggml_tensor * kv_node,
                                      uint64_t version, bool no_barrier, uint64_t src_va_override);
bool mf_ops_dispatch_rope_small_f32_matmul(struct ggml_tensor * rope_node,
                                           struct ggml_tensor * mm_node,
                                           struct ggml_tensor * kv_node,
                                           uint64_t src_override_va,
                                           bool src_is_f16,
                                           uint64_t dst_f16_override_va,
                                           uint64_t version, bool no_barrier);
bool mf_ops_dispatch_kv_rows_flags(struct ggml_tensor * node, bool no_barrier);
bool mf_ops_dispatch_mul_mat_id_flags(struct ggml_tensor * node, bool no_barrier);
typedef struct {
    struct ggml_tensor * top_k_node;
    struct ggml_tensor * vals_node;
    const struct ggml_tensor * logits_src;
    const struct ggml_tensor * bias_vals;
    const struct ggml_tensor * bias_idxs;
} mf_top_k_fused_item;

bool mf_ops_dispatch_top_k_fused(struct ggml_tensor * top_k_node,
                                 struct ggml_tensor * vals_node,
                                 const struct ggml_tensor * logits_src,
                                 const struct ggml_tensor * bias_vals,
                                 const struct ggml_tensor * bias_idxs,
                                 bool no_barrier);
bool mf_ops_dispatch_top_k_batch(const mf_top_k_fused_item * items, uint32_t count);

/* Bit-exact fixed-point Philox4x32-10 sampling & int64 speculative rejection sampling
 * bridged cleanly onto both RDNA3 and Vulkan-Uni backends. */
bool mf_ops_sample_fixed_f32(struct ggml_tensor * out_tokens, struct ggml_tensor * out_logprobs,
                             const struct ggml_tensor * probs, const struct ggml_tensor * seeds,
                             const struct ggml_tensor * positions, uint32_t stream_kind);
bool mf_ops_rejection_sample_f32(struct ggml_tensor * out_tokens,
                                 struct ggml_tensor * out_accepted,
                                 const struct ggml_tensor * target_probs,
                                 const struct ggml_tensor * draft_probs,
                                 const struct ggml_tensor * draft_tokens,
                                 const struct ggml_tensor * seeds,
                                 const struct ggml_tensor * positions);

#endif /* METAFLUX_LLAMA_OPS_H */
