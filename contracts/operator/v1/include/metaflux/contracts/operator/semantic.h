#ifndef METAFLUX_CONTRACTS_OPERATOR_SEMANTIC_H
#define METAFLUX_CONTRACTS_OPERATOR_SEMANTIC_H
#include <stdint.h>
#define MF_COMPUTE_SEMANTIC_VERSION_V1 UINT32_C(1)
#define MF_COMPUTE_SEMANTIC_ADD_U32 UINT32_C(1)
/* Compiler-proven local operation. Parameter positions refer to verified IR;
 * this record carries no target, executable symbol or hardware address. */
typedef struct mf_compute_semantic_v1 {
  uint32_t struct_size;
  uint32_t version;
  uint32_t operation;
  uint32_t count_parameter;
  uint32_t buffer_parameters[3]; /* output, left, right */
  uint32_t reserved;
} mf_compute_semantic_v1;
#endif
