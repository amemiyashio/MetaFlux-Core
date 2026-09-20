#ifndef METAFLUX_CONTRACTS_OPERATOR_EPILOGUE_H
#define METAFLUX_CONTRACTS_OPERATOR_EPILOGUE_H

#include "metaflux/contracts/operator/types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum mf_epilogue_kind {
  MF_EPILOGUE_KIND_NONE = 0,
  MF_EPILOGUE_KIND_BIAS = 1,
  MF_EPILOGUE_KIND_RELU = 2,
  MF_EPILOGUE_KIND_GELU = 3,
  MF_EPILOGUE_KIND_SILU = 4,
  MF_EPILOGUE_KIND_BIAS_SILU = 5,
  MF_EPILOGUE_KIND_RMSNORM = 6,
  MF_EPILOGUE_KIND_SWIGLU = 7,
  MF_EPILOGUE_KIND_ROPE = 8,
  MF_EPILOGUE_KIND_DIRECT_TO_KV = 9,
} mf_epilogue_kind_t;


typedef struct mf_epilogue_descriptor {
  uint32_t schema_version;
  mf_epilogue_kind_t kind;
  uint64_t bias_ptr;
  uint64_t scale_ptr;
  uint64_t aux2_ptr;
  float epsilon;
} mf_epilogue_descriptor_t;

#ifdef __cplusplus
}
#endif

#endif /* METAFLUX_CONTRACTS_OPERATOR_EPILOGUE_H */
