#include "metaflux/hal/binding/execution.h"
#include <stddef.h>
#include <string.h>

mf_backend_status_v1 mf_runtime_execution_validate(const mf_runtime_execution* context, uint64_t caps) {
  if (!context || __atomic_load_n(&context->invalidated,__ATOMIC_ACQUIRE) ||
      !context->binding.generation || !context->binding.read_generation ||
      context->binding.read_generation(context->binding.instance)!=context->binding.generation)
    return MF_BACKEND_DEVICE_LOST;
  return mf_backend_api_validate_v1(context->binding.api,sizeof(mf_backend_api_v1),caps);
}
mf_backend_status_v1 mf_runtime_execution_bind(mf_runtime_execution* context,const mf_backend_binding_v1* binding) {
  if (!context || !binding || binding->struct_size!=sizeof(*binding) ||
      !binding->instance || !binding->context || !binding->queue ||
      binding->target<MF_BACKEND_TARGET_CPU || binding->target>MF_BACKEND_TARGET_VULKAN)
    return MF_BACKEND_INVALID_ARGUMENT;
  mf_runtime_execution candidate={0};
  candidate.binding=*binding;
  const mf_backend_status_v1 status=mf_runtime_execution_validate(&candidate,MF_BACKEND_CAP_LAUNCH);
  if (status!=MF_BACKEND_SUCCESS) return status;
  *context=candidate;
  return MF_BACKEND_SUCCESS;
}
mf_backend_status_v1 mf_runtime_resource_validate(const mf_runtime_execution* context,const mf_runtime_resource* resource) {
  const mf_backend_status_v1 status=mf_runtime_execution_validate(context,0);
  if (status!=MF_BACKEND_SUCCESS) return status;
  if (!resource || !resource->handle) return MF_BACKEND_INVALID_ARGUMENT;
  return resource->generation==context->binding.generation ? MF_BACKEND_SUCCESS : MF_BACKEND_DEVICE_LOST;
}
mf_backend_status_v1 mf_runtime_submit(mf_runtime_execution* context,const mf_backend_launch_v1* launch,mf_backend_event_v1 event) {
  mf_backend_status_v1 status=mf_runtime_execution_validate(context,MF_BACKEND_CAP_LAUNCH);
  if (status!=MF_BACKEND_SUCCESS) return status;
  if (!launch || launch->struct_size!=sizeof(*launch) || !launch->kernel_id ||
      (launch->argument_size && !launch->argument_bytes) || launch->reserved_word ||
      (launch->flags & ~(MF_BACKEND_LAUNCH_NO_COMPLETION|MF_BACKEND_LAUNCH_DEFER_DOORBELL|MF_BACKEND_LAUNCH_AGENT_COHERENCE|MF_BACKEND_LAUNCH_NO_BARRIER|MF_BACKEND_LAUNCH_BARRIER_ALL)) ||
      !launch->grid[0] || !launch->grid[1] || !launch->grid[2] ||
      !launch->block[0] || !launch->block[1] || !launch->block[2] ||
      launch->block[0]>UINT16_MAX || launch->block[1]>UINT16_MAX || launch->block[2]>UINT16_MAX)
    return MF_BACKEND_INVALID_ARGUMENT;
  if (!context->binding.api->submit) return MF_BACKEND_UNSUPPORTED;
  status=context->binding.api->submit(context->binding.instance,context->binding.queue,launch,event);
  if (status==MF_BACKEND_SUCCESS) {
    const uint64_t sequence=__atomic_add_fetch(&context->submitted,UINT64_C(1),__ATOMIC_RELEASE);
    if (event && !(launch->flags & MF_BACKEND_LAUNCH_NO_COMPLETION)) {
      __atomic_store_n(&context->completion_sequence,sequence,__ATOMIC_RELEASE);
      __atomic_store_n(&context->completion_event,event,__ATOMIC_RELEASE);
    }
  }
  return status;
}
mf_backend_status_v1 mf_runtime_wait(mf_runtime_execution* context,mf_backend_event_v1 event,uint64_t timeout_ns) {
  mf_backend_status_v1 status=mf_runtime_execution_validate(context,MF_BACKEND_CAP_EVENTS);
  if (status!=MF_BACKEND_SUCCESS) return status;
  if (!event || !context->binding.api->wait_event) return MF_BACKEND_INVALID_ARGUMENT;
  const uint64_t submitted=event==__atomic_load_n(&context->completion_event,__ATOMIC_ACQUIRE)
      ? __atomic_load_n(&context->completion_sequence,__ATOMIC_ACQUIRE) : 0;
  status=context->binding.api->wait_event(context->binding.instance,event,timeout_ns);
  if (status==MF_BACKEND_SUCCESS) {
    status=mf_runtime_execution_validate(context,0);
    if (status==MF_BACKEND_SUCCESS) {
      uint64_t completed=__atomic_load_n(&context->completed,__ATOMIC_ACQUIRE);
      while (completed<submitted &&
          !__atomic_compare_exchange_n(&context->completed,&completed,submitted,0,__ATOMIC_RELEASE,__ATOMIC_ACQUIRE)) {}
    }
  }
  return status;
}
void mf_runtime_execution_invalidate(mf_runtime_execution* context) {
  if (context) __atomic_store_n(&context->invalidated,UINT32_C(1),__ATOMIC_RELEASE);
}
