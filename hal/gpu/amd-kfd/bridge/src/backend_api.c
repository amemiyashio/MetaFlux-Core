#include "metaflux/hal/gpu/amd_kfd/bridge.h"

static uint64_t current_generation(mf_backend_instance_v1 instance) {
  (void)instance;return mf_kfd_bridge_is_wedged() ? 0 : mf_kfd_bridge_generation();
}
static mf_backend_status_v1 submit(mf_backend_instance_v1 instance,
    mf_backend_queue_v1 queue,const mf_backend_launch_v1* request,mf_backend_event_v1 event) {
  if (!request || queue!=1 || event!=1) return MF_BACKEND_INVALID_ARGUMENT;
  if (instance!=mf_kfd_bridge_generation()) return MF_BACKEND_DEVICE_LOST;
  if (request->flags & ~(MF_BACKEND_LAUNCH_NO_COMPLETION | MF_BACKEND_LAUNCH_AGENT_COHERENCE |
                         MF_BACKEND_LAUNCH_DEFER_DOORBELL | MF_BACKEND_LAUNCH_NO_BARRIER)) {
    return MF_BACKEND_UNSUPPORTED;
  }
  const uint64_t ticket=mf_kfd_bridge_launch_bound_flags(instance,request->kernel_id,
      request->argument_bytes,(size_t)request->argument_size,
      request->grid[0],request->grid[1],request->grid[2],
      (uint16_t)request->block[0],(uint16_t)request->block[1],(uint16_t)request->block[2],
      request->dynamic_shared_bytes,0,request->flags);
  if (ticket) return MF_BACKEND_SUCCESS;
  return instance!=mf_kfd_bridge_generation() || mf_kfd_bridge_is_wedged()
      ? MF_BACKEND_DEVICE_LOST : MF_BACKEND_BUSY;
}
static mf_backend_status_v1 wait_event(mf_backend_instance_v1 instance,
    mf_backend_event_v1 event,uint64_t timeout_ns) {
  if (event!=1) return MF_BACKEND_INVALID_ARGUMENT;
  if (instance!=mf_kfd_bridge_generation()) return MF_BACKEND_DEVICE_LOST;
  if (!timeout_ns) return mf_kfd_bridge_lowest_uncompleted_ticket()>mf_kfd_bridge_highest_submitted_ticket()
      ? MF_BACKEND_SUCCESS : MF_BACKEND_TIMEOUT;
  if (!mf_kfd_bridge_sync_bound(instance,timeout_ns)) return MF_BACKEND_SUCCESS;
  return instance!=mf_kfd_bridge_generation() ? MF_BACKEND_DEVICE_LOST : MF_BACKEND_TIMEOUT;
}
mf_backend_status_v1 mf_kfd_bridge_binding(mf_backend_binding_v1* out) {
  static const mf_backend_api_v1 api={
    .header={MF_BACKEND_ABI_VERSION_1,sizeof(mf_backend_api_v1),
             MF_BACKEND_CAP_LAUNCH|MF_BACKEND_CAP_EVENTS,0},
    .submit=submit,.wait_event=wait_event
  };
  if (!out) return MF_BACKEND_INVALID_ARGUMENT;
  const uint64_t generation=mf_kfd_bridge_generation();
  if (!generation) return MF_BACKEND_DEVICE_LOST;
  *out=(mf_backend_binding_v1){sizeof(*out),MF_BACKEND_TARGET_AMD_RDNA3,&api,
      generation,1,1,generation,current_generation};
  return MF_BACKEND_SUCCESS;
}
