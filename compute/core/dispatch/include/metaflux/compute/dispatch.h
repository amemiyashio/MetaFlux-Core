#ifndef METAFLUX_COMPUTE_DISPATCH_H
#define METAFLUX_COMPUTE_DISPATCH_H
#include "metaflux/contracts/operator/compute.h"
#include "metaflux/contracts/operator/semantic.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Success follows declared submission/completion semantics. Packed matmul and
 * prepared calls verify completion; graph-queued nodes complete at graph wait. */
mf_backend_status_v1 mf_compute_execute(mf_compute_context*, const mf_compute_call*);
mf_backend_status_v1 mf_compute_invoke(mf_compute_context*, uint32_t operation,
    const void* arguments,size_t argument_size,void* result,size_t result_size);
mf_backend_status_v1 mf_compute_invoke_format(mf_compute_context*,uint32_t operation,uint32_t format,
    const void* arguments,size_t argument_size,void* result,size_t result_size);
bool mf_compute_semantic_launch_compatible(const mf_compute_semantic_v1*,
    const mf_compute_buffer*,size_t,const uint32_t grid[3],const uint32_t block[3]);
#ifdef __cplusplus
}
#endif
#endif
