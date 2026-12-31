#ifndef METAFLUX_RUNTIME_AMD_H
#define METAFLUX_RUNTIME_AMD_H
#include "metaflux/compute/dispatch.h"
#ifdef __cplusplus
extern "C" {
#endif
/* One in-process C17 execution owner. No worker or transport is involved. */
int mf_runtime_amd_init(void);
mf_compute_context mf_runtime_amd_context(void);
const void* mf_runtime_amd_code(size_t* size);
#ifdef __cplusplus
}
#endif
#endif
