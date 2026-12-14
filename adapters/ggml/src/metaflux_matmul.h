/* Matmul support for the MetaFlux ggml backend.
 *
 * A client hands this backend the model's weights by allocating them in its
 * buffer type and writing them there, so the packing happens where the data
 * arrives: the weight is dequantized with the client's own dequantizer, requantized
 * to the layout the repository's kernels read, and kept in the device arena. The
 * dispatch then runs a graph node against those buffers with no further copying
 * of the weight.
 */

#ifndef METAFLUX_LLAMA_MATMUL_H
#define METAFLUX_LLAMA_MATMUL_H

#include "ggml.h"

#include <stdbool.h>

/* Whether the node is a matmul this backend can execute. */
bool mf_mul_mat_supported(const struct ggml_tensor * node);
const char * mf_mul_mat_rejection_reason(const struct ggml_tensor * node);

/* Executes the node, returning false if it could not be dispatched. */
bool mf_mul_mat_dispatch(struct ggml_tensor * node);
bool mf_mul_mat_dispatch_versioned(struct ggml_tensor * node, uint64_t version);
bool mf_mul_mat_dispatch_fused_bias(struct ggml_tensor * node, uint64_t version,
                                    struct ggml_tensor * bias, struct ggml_tensor * dst);
bool mf_mul_mat_dispatch_ffn_swiglu(struct ggml_tensor * gate_node, struct ggml_tensor * up_node,
                                    struct ggml_tensor * glu_node, uint64_t in_version,
                                    uint64_t out_version, bool output_f16);
bool mf_mul_mat_dispatch_qkv(struct ggml_tensor * const mm_nodes[3],
                             struct ggml_tensor * const bias_nodes[3],
                             struct ggml_tensor * const dst_nodes[3],
                             const uint64_t dst_override_va[3],
                             uint32_t proj_count, uint32_t f16_out_mask, uint64_t in_version);
bool mf_mul_mat_dispatch_residual_norm(struct ggml_tensor * mm_node, struct ggml_tensor * add_node,
                                       struct ggml_tensor * norm_node, struct ggml_tensor * mul_node,
                                       struct ggml_tensor * residual_in, struct ggml_tensor * gamma,
                                       uint64_t in_version, uint64_t out_version, bool output_f16);

/* Returns pointer and byte extent of the current activation scratch */
const void * mf_activation_scratch_ptr(size_t * out_capacity);
uint64_t mf_activation_scratch_va(void);

#endif /* METAFLUX_LLAMA_MATMUL_H */
