#ifndef METAFLUX_CONTRACTS_OPERATOR_PACKET_CHAIN_H
#define METAFLUX_CONTRACTS_OPERATOR_PACKET_CHAIN_H

#include "metaflux/contracts/operator/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum mf_packet_barrier_kind {
  MF_PACKET_BARRIER_NONE = 0,
  MF_PACKET_BARRIER_AND = 1,
  MF_PACKET_BARRIER_OR = 2,
} mf_packet_barrier_kind_t;

typedef struct mf_packet_node {
  uint32_t operator_kind; // 1: GEMM, 2: Attention, 3: Dequant, 4: Epilogue
  uint32_t barrier_before;
  uint64_t descriptor_address;
  uint64_t completion_signal_address;
} mf_packet_node_t;

typedef struct mf_packet_chain_descriptor {
  uint32_t schema_version;
  uint32_t num_nodes;
  uint64_t nodes_array_ptr;
  uint32_t single_doorbell;
  uint32_t reserved;
} mf_packet_chain_descriptor_t;

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_CONTRACTS_OPERATOR_PACKET_CHAIN_H */
