#ifndef METAFLUX_ADAPTER_CUDA_NATIVE_SYMBOLS_H
#define METAFLUX_ADAPTER_CUDA_NATIVE_SYMBOLS_H
#include <string.h>
typedef struct MfCudaSymbolAlias {
  const char* alias;
  const char* native_symbol;
} MfCudaSymbolAlias;

static const MfCudaSymbolAlias mf_cuda_symbol_aliases[] = {
  {"metaflux_cublas_sgemm_f32", "gemm_wmma_128"},
  {"metaflux_cublas_hgemm_f16", "gemm_wmma_128"},
  {"metaflux_cublas_lt_matmul_bias_f32", "gemm_wmma_128_bias"},
  {"matmul_f32", "gemm_wmma_128"},
  {"matmul_rect_f32", "gemm_wmma_128"},
  {"matmul_f16", "gemm_wmma_128"},
  {"matmul_rect_f16", "gemm_wmma_128"},
  {"linear_f32", "gemm_wmma_128"},
  {"linear_f16", "gemm_wmma_128"},
  {"addmm_f32", "gemm_wmma_128"},
  {"addmm_f16", "gemm_wmma_128"},
  {"linear_bias_f32", "gemm_wmma_128_bias"},
  {"linear_bias_f16", "gemm_wmma_128_bias"},
  {"sdpa_f16", "flash_attention_2_f16"},
  {"sdpa_bf16", "flash_attention_2_f16"},
  {"add_f32", "elementwise_add_f32"},
  {"mul_f32", "elementwise_mul_f32"},
  {"add_f16", "elementwise_add_f16"},
  {"mul_f16", "elementwise_mul_f16"},
  {"fill_i32", "fill_u32"},
  {NULL, NULL}
};


static inline const char *mf_cuda_native_symbol(const char *name) {
  for (size_t i=0;mf_cuda_symbol_aliases[i].alias;i++)
    if (!strcmp(mf_cuda_symbol_aliases[i].alias,name)) return mf_cuda_symbol_aliases[i].native_symbol;
  return name;
}
#endif
