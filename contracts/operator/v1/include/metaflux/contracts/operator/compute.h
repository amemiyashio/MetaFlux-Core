#ifndef METAFLUX_CONTRACTS_OPERATOR_COMPUTE_H
#define METAFLUX_CONTRACTS_OPERATOR_COMPUTE_H
#include "metaflux/backend/api.h"
#include <stdbool.h>
#include <stddef.h>
#ifdef __cplusplus
#include <cstddef>
typedef std::byte mf_compute_byte;
extern "C" {
#else
typedef unsigned char mf_compute_byte;
#endif
typedef enum mf_compute_operation {
  MF_COMPUTE_PACKED_MATMUL=1, MF_COMPUTE_NORM=2, MF_COMPUTE_ADD=3,
  MF_COMPUTE_MUL=4, MF_COMPUTE_GLU=5, MF_COMPUTE_ROPE=6,
  MF_COMPUTE_ATTENTION=7, MF_COMPUTE_RESERVED_8=8,
  MF_COMPUTE_WORKER=9, MF_COMPUTE_WORKER_PIPELINE=10,
  MF_COMPUTE_GEMM_DESCRIPTOR=11, MF_COMPUTE_ATTENTION_DESCRIPTOR=12,
  MF_COMPUTE_DEQUANT_DESCRIPTOR=13, MF_COMPUTE_FLASH_ATTENTION_DESCRIPTOR=14,
  MF_COMPUTE_FLASH_DECODING_DESCRIPTOR=15, MF_COMPUTE_DIRECT_KV_DESCRIPTOR=16,
  MF_COMPUTE_SPECULATIVE_DESCRIPTOR=17, MF_COMPUTE_POWER_DESCRIPTOR=18
} mf_compute_operation;
typedef struct mf_compute_call {
  uint32_t struct_size;
  uint32_t operation;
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
typedef struct mf_compute_buffer {
#ifdef __cplusplus
  mf_compute_byte* bytes = nullptr;
  size_t size_bytes = 0;
  bool writable = false;
  uint64_t gpu_va = 0;
#else
  mf_compute_byte* bytes;
  size_t size_bytes;
  bool writable;
  uint64_t gpu_va;
#endif
} mf_compute_buffer;
/* Local handles and borrowed views, never a serialized application ABI. The
 * target owns module preparation and execution-bound resource retention. */
typedef struct mf_compute_worker_request {
  void* module;
  void* auxiliary_module;
  const mf_compute_buffer* buffers;
  size_t buffer_count;
  uint32_t elements;
  uint32_t grid[3];
  uint32_t block[3];
  uint32_t n,k;
  char* diagnostic;
  size_t diagnostic_capacity;
} mf_compute_worker_request;
#ifdef __cplusplus
}
#endif
#endif
