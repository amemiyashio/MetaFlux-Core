#include "metaflux/runtime/client/amd_direct.h"
#include "metaflux/compute/kernels/amd_rdna3/dispatch.h"
#include "metaflux/hal/gpu/amd_kfd/bridge.h"
#include "metaflux/hal/binding/queue.h"
#include "kfd-kernels-blob.h"

const void* mf_runtime_amd_code(size_t* size) {
  if (size) *size=g_kfd_kernels_hsaco_size;
  return g_kfd_kernels_hsaco;
}
int mf_runtime_amd_init(void) {
  return mf_kfd_bridge_init(g_kfd_kernels_hsaco,g_kfd_kernels_hsaco_size);
}
static mf_backend_status_v1 execute(mf_compute_context* context,const mf_compute_call* call) {
  if (mf_kfd_bridge_begin_operation(context->generation)) return MF_BACKEND_DEVICE_LOST;
  mf_backend_binding_v1 binding;
  mf_backend_status_v1 status=MF_BACKEND_DEVICE_LOST;
  if (mf_kfd_bridge_binding(&binding)==MF_BACKEND_SUCCESS &&
      mf_queue_bind(&binding,mf_kfd_bridge_queue_depth()))
    status=mf_compute_amd_execute(context,call);
  mf_kfd_bridge_end_operation();
  return status;
}
mf_compute_context mf_runtime_amd_context(void) {
  return (mf_compute_context){sizeof(mf_compute_context),MF_BACKEND_TARGET_AMD_RDNA3,
      mf_kfd_bridge_generation(),0,execute};
}
