#ifndef METAFLUX_CONTRACTS_OPERATOR_TYPES_H
#define METAFLUX_CONTRACTS_OPERATOR_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum mf_operator_dtype {
  MF_OPERATOR_DTYPE_UNKNOWN = 0,
  MF_OPERATOR_DTYPE_F32 = 1,
  MF_OPERATOR_DTYPE_F16 = 2,
  MF_OPERATOR_DTYPE_BF16 = 3,
  MF_OPERATOR_DTYPE_I32 = 4,
  MF_OPERATOR_DTYPE_I8 = 5,
  MF_OPERATOR_DTYPE_I4 = 6,
  MF_OPERATOR_DTYPE_U8 = 7,
  MF_OPERATOR_DTYPE_U4 = 8,
  MF_OPERATOR_DTYPE_FP8_E4M3 = 9,
  MF_OPERATOR_DTYPE_FP8_E5M2 = 10,
  MF_OPERATOR_DTYPE_I2 = 11,
  MF_OPERATOR_DTYPE_U2 = 12,
  MF_OPERATOR_DTYPE_I3 = 13,
  MF_OPERATOR_DTYPE_U3 = 14,
  MF_OPERATOR_DTYPE_FP4_E2M1 = 15,
  MF_OPERATOR_DTYPE_UE8M0 = 16,
} mf_operator_dtype_t;


typedef enum mf_operator_layout {
  MF_OPERATOR_LAYOUT_ROW_MAJOR = 0,
  MF_OPERATOR_LAYOUT_COL_MAJOR = 1,
} mf_operator_layout_t;

typedef struct mf_tensor_view {
  uint64_t device_address;
  mf_operator_dtype_t dtype;
  mf_operator_layout_t layout;
  uint32_t rank;
  uint64_t shape[4];
  uint64_t strides[4];
} mf_tensor_view_t;

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_CONTRACTS_OPERATOR_TYPES_H */
