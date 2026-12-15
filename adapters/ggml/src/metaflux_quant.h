#ifndef METAFLUX_GGML_QUANT_H
#define METAFLUX_GGML_QUANT_H
#include "ggml.h"
#include <stdbool.h>
#include <stdint.h>
bool mf_gpu_compute_enabled(void);
bool mf_affine_weight_selected(const struct ggml_tensor *);
bool mf_affine_matmul(struct ggml_tensor *);
bool mf_affine_matmul_versioned(struct ggml_tensor *, uint64_t version);
bool mf_affine_ffn_swiglu(struct ggml_tensor * gate_node, struct ggml_tensor * up_node,
                          struct ggml_tensor * glu_node, uint64_t in_version,
                          uint64_t out_version, bool output_f16);
/* Decodes original GGUF integers and F32 group parameters, without rounding
 * to a new quantizer. Exported for independent round-trip regression. */
bool mf_decode_affine_q4k(const void *,int8_t *,float *,float *,uint32_t);
bool mf_decode_affine_q6k(const void *,int8_t *,float *,float *,uint32_t);
#endif
