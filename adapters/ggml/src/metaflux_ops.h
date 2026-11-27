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
bool mf_ops_dispatch_attn_f16(struct ggml_tensor * node, uint64_t dst_f16_va);
bool mf_ops_dispatch_rope_kv(struct ggml_tensor * rope_node, struct ggml_tensor * kv_node,
                             uint64_t version, bool no_barrier);
bool mf_ops_dispatch_kv_rows_flags(struct ggml_tensor * node, bool no_barrier);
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

#endif /* METAFLUX_LLAMA_OPS_H */
