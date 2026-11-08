#ifndef METAFLUX_COMPUTE_DISPATCH_H
#define METAFLUX_COMPUTE_DISPATCH_H
#include "metaflux/contracts/operator/compute.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Success follows the operation's declared semantics: native means accepted
 * submission; synchronous packed math and worker calls verify completion. */
mf_backend_status_v1 mf_compute_execute(mf_compute_context*, const mf_compute_call*);
mf_backend_status_v1 mf_compute_invoke(mf_compute_context*, uint32_t operation,
    const void* arguments,size_t argument_size,void* result,size_t result_size);
#ifdef __cplusplus
}
#endif
#endif
