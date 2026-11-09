#ifndef METAFLUX_GGML_COMPUTE_H
#define METAFLUX_GGML_COMPUTE_H
#include "metaflux/compute/amd/rdna3/dispatch.h"
#include "metaflux/runtime/amd.h"
/* This module presents the fixed native AMD route; unsupported nodes stay with
 * the client's scheduler. All accepted mathematical requests use compute core. */
static inline bool mf_adapter_compute(uint32_t operation,const void* request,size_t size,
    void* result,size_t result_size) {
  mf_compute_context context=mf_runtime_amd_context();
  return mf_compute_invoke(&context,operation,request,size,result,result_size)==MF_BACKEND_SUCCESS;
}
#endif
