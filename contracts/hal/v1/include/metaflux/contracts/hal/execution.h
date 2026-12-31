#ifndef METAFLUX_BACKEND_EXECUTION_H
#define METAFLUX_BACKEND_EXECUTION_H
#include "metaflux/contracts/hal/api.h"
#ifdef __cplusplus
extern "C" {
#endif
/* In-process binding to an execution owner. It borrows the owner's lifetime;
 * it is never serialized or accepted as a client-provided pointer. */
typedef struct mf_backend_binding_v1 {
  uint32_t struct_size;
  uint32_t target;
  const mf_backend_api_v1* api;
  mf_backend_instance_v1 instance;
  mf_backend_context_v1 context;
  mf_backend_queue_v1 queue;
  uint64_t generation;
  uint64_t (*read_generation)(mf_backend_instance_v1);
} mf_backend_binding_v1;
#define MF_BACKEND_TARGET_CPU UINT32_C(1)
#define MF_BACKEND_TARGET_AMD_RDNA3 UINT32_C(2)
#define MF_BACKEND_TARGET_VULKAN UINT32_C(3)
/* Flags describe execution ordering, independent of any mathematical kernel. */
#define MF_BACKEND_LAUNCH_NO_COMPLETION UINT32_C(1)
#define MF_BACKEND_LAUNCH_DEFER_DOORBELL UINT32_C(2)
#define MF_BACKEND_LAUNCH_AGENT_COHERENCE UINT32_C(4)
#define MF_BACKEND_LAUNCH_NO_BARRIER UINT32_C(8)
#define MF_BACKEND_LAUNCH_BARRIER_ALL UINT32_C(16)
#ifdef __cplusplus
}
#endif
#endif
