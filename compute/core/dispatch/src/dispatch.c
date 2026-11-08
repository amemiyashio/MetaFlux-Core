#include "metaflux/compute/dispatch.h"
#include "metaflux/backend/execution.h"
mf_backend_status_v1 mf_compute_execute(mf_compute_context* context,const mf_compute_call* call) {
  if (!context || context->struct_size!=sizeof(*context) || !context->execute ||
      !call || call->struct_size!=sizeof(*call) || !call->arguments || !call->argument_size ||
      (call->result_size && !call->result)) return MF_BACKEND_INVALID_ARGUMENT;
  if (context->target<MF_BACKEND_TARGET_CPU || context->target>MF_BACKEND_TARGET_VULKAN ||
      call->operation<MF_COMPUTE_PACKED_MATMUL || call->operation>MF_COMPUTE_FLASH_DECODING_DESCRIPTOR)
    return MF_BACKEND_UNSUPPORTED;
  return context->execute(context->state,call);
}
mf_backend_status_v1 mf_compute_invoke(mf_compute_context* context,uint32_t operation,
    const void* arguments,size_t argument_size,void* result,size_t result_size) {
  const mf_compute_call call={sizeof(call),operation,arguments,argument_size,result,result_size};
  return mf_compute_execute(context,&call);
}
