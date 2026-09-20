#ifndef METAFLUX_CONTRACTS_OPERATOR_DEQUANT_H
#define METAFLUX_CONTRACTS_OPERATOR_DEQUANT_H

#include "metaflux/contracts/operator/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum mf_dequant_mode {
  MF_DEQUANT_MODE_NONE = 0,
  MF_DEQUANT_MODE_W4A16_SYMMETRIC = 1,
  MF_DEQUANT_MODE_W4A16_ASYMMETRIC = 2,
  MF_DEQUANT_MODE_W8A16_SYMMETRIC = 3,
  MF_DEQUANT_MODE_W8A16_ASYMMETRIC = 4,
  MF_DEQUANT_MODE_W2A16_LUT = 5,
  MF_DEQUANT_MODE_W3A16 = 6,
} mf_dequant_mode_t;


typedef struct mf_dequant_descriptor {
  uint32_t schema_version;
  mf_dequant_mode_t mode;
  uint32_t group_size;

  uint64_t m;
  uint64_t n;
  uint64_t k;

  uint64_t packed_weights_ptr;
  uint64_t scales_ptr;
  uint64_t zeros_ptr;
  uint64_t activation_ptr;
  uint64_t out_ptr;
} mf_dequant_descriptor_t;

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_CONTRACTS_OPERATOR_DEQUANT_H */
