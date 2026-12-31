#ifndef METAFLUX_CONTRACTS_OPERATOR_COMPUTE_H
#define METAFLUX_CONTRACTS_OPERATOR_COMPUTE_H
#include "metaflux/contracts/hal/api.h"
#include "metaflux/contracts/hal/buffer.h"
#include <stdbool.h>
#include <stddef.h>
#ifdef __cplusplus
#include <cstddef>
typedef std::byte mf_compute_byte;
extern "C" {
#else
typedef unsigned char mf_compute_byte;
#endif
/* Mathematical identity is independent of argument representation or host. */
typedef enum mf_compute_operation {
  MF_COMPUTE_GEMM=1, MF_COMPUTE_NORM=2, MF_COMPUTE_ADD=3,
  MF_COMPUTE_MUL=4, MF_COMPUTE_GLU=5, MF_COMPUTE_ROPE=6,
  MF_COMPUTE_ATTENTION=7, MF_COMPUTE_DEQUANT=8,
  MF_COMPUTE_FLASH_ATTENTION=9, MF_COMPUTE_FLASH_DECODING=10,
  MF_COMPUTE_DIRECT_KV=11, MF_COMPUTE_SPECULATIVE=12, MF_COMPUTE_POWER=13,
  MF_COMPUTE_FILL=14, MF_COMPUTE_REDUCE=15, MF_COMPUTE_FFN=16
} mf_compute_operation;
typedef enum mf_compute_argument_format {
  MF_COMPUTE_ARGUMENTS_NATIVE=1,
  MF_COMPUTE_ARGUMENTS_DESCRIPTOR=2,
  MF_COMPUTE_ARGUMENTS_PREPARED=3
} mf_compute_argument_format;
typedef struct mf_compute_call {
  uint32_t struct_size;
  uint32_t operation;
  uint32_t argument_format;
  const void* arguments;
  size_t argument_size;
  void* result;
  size_t result_size;
} mf_compute_call;
typedef struct mf_compute_context {
  uint32_t struct_size;
  uint32_t target;
  uint64_t generation;
  void* state;
  mf_backend_status_v1 (*execute)(struct mf_compute_context*, const mf_compute_call*);
} mf_compute_context;
typedef mf_buffer_view_v1 mf_compute_buffer;
#ifdef __cplusplus
}
#endif
#endif
