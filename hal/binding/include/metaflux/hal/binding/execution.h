#ifndef METAFLUX_RUNTIME_EXECUTION_H
#define METAFLUX_RUNTIME_EXECUTION_H
#include "metaflux/contracts/hal/execution.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct mf_runtime_execution {
  mf_backend_binding_v1 binding;
  uint64_t submitted;
  uint64_t completed;
  uint64_t completion_event;
  uint64_t completion_sequence;
  uint32_t invalidated;
} mf_runtime_execution;
typedef struct mf_runtime_resource {
  uint64_t handle;
  uint64_t generation;
} mf_runtime_resource;
mf_backend_status_v1 mf_runtime_execution_bind(mf_runtime_execution*, const mf_backend_binding_v1*);
mf_backend_status_v1 mf_runtime_execution_validate(const mf_runtime_execution*, uint64_t capabilities);
mf_backend_status_v1 mf_runtime_resource_validate(const mf_runtime_execution*, const mf_runtime_resource*);
mf_backend_status_v1 mf_runtime_submit(mf_runtime_execution*, const mf_backend_launch_v1*, mf_backend_event_v1);
mf_backend_status_v1 mf_runtime_wait(mf_runtime_execution*, mf_backend_event_v1, uint64_t timeout_ns);
void mf_runtime_execution_invalidate(mf_runtime_execution*);
#ifdef __cplusplus
}
#endif
#endif
