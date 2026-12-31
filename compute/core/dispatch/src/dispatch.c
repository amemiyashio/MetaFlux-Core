#include "metaflux/compute/dispatch.h"
#include "metaflux/contracts/hal/execution.h"
#include <string.h>
mf_backend_status_v1 mf_compute_execute(mf_compute_context* context,const mf_compute_call* call) {
  if (!context || context->struct_size!=sizeof(*context) || !context->execute ||
      !call || call->struct_size!=sizeof(*call) || !call->arguments || !call->argument_size ||
      (call->result_size && !call->result)) return MF_BACKEND_INVALID_ARGUMENT;
  if (context->target<MF_BACKEND_TARGET_CPU || context->target>MF_BACKEND_TARGET_VULKAN ||
      call->operation<MF_COMPUTE_GEMM || call->operation>MF_COMPUTE_FFN ||
      call->argument_format<MF_COMPUTE_ARGUMENTS_NATIVE || call->argument_format>MF_COMPUTE_ARGUMENTS_PREPARED)
    return MF_BACKEND_UNSUPPORTED;
  return context->execute(context,call);
}
mf_backend_status_v1 mf_compute_invoke(mf_compute_context* context,uint32_t operation,
    const void* arguments,size_t argument_size,void* result,size_t result_size) {
  return mf_compute_invoke_format(context,operation,MF_COMPUTE_ARGUMENTS_NATIVE,arguments,argument_size,result,result_size);
}
mf_backend_status_v1 mf_compute_invoke_format(mf_compute_context* context,uint32_t operation,uint32_t format,
    const void* arguments,size_t argument_size,void* result,size_t result_size) {
  const mf_compute_call call={sizeof(call),operation,format,arguments,argument_size,result,result_size};
  return mf_compute_execute(context,&call);
}
bool mf_compute_semantic_launch_compatible(const mf_compute_semantic_v1* semantic,
    const mf_compute_buffer* buffers,size_t count,const uint32_t grid[3],const uint32_t block[3]) {
  if (!semantic || semantic->struct_size!=sizeof(*semantic) ||
      semantic->version!=MF_COMPUTE_SEMANTIC_VERSION_V1 ||
      semantic->operation!=MF_COMPUTE_SEMANTIC_ADD_U32 || semantic->reserved ||
      semantic->count_parameter!=3 || semantic->buffer_parameters[0]!=0 ||
      semantic->buffer_parameters[1]!=1 || semantic->buffer_parameters[2]!=2 ||
      !buffers || count!=4 || !buffers[3].bytes || buffers[3].size_bytes!=sizeof(uint32_t) ||
      !buffers[0].writable || !grid || !block ||
      grid[1]!=1 || grid[2]!=1 || block[1]!=1 || block[2]!=1) return false;
  uint32_t elements;
  memcpy(&elements,buffers[3].bytes,sizeof(elements));
  const uint64_t threads=(uint64_t)grid[0]*block[0];
  if (!elements || threads<elements || threads>UINT32_MAX) return false;
  const uint64_t bytes=(uint64_t)elements*sizeof(uint32_t);
  uint64_t addresses[3];
  for (unsigned i=0;i<3;++i) {
    addresses[i]=buffers[i].gpu_va ? buffers[i].gpu_va : (uint64_t)(uintptr_t)buffers[i].bytes;
    if (!addresses[i] || buffers[i].size_bytes<bytes || addresses[i]>UINT64_MAX-bytes) return false;
  }
  for (unsigned i=1;i<3;++i)
    if (addresses[0]!=addresses[i] && addresses[0]<addresses[i]+bytes &&
        addresses[i]<addresses[0]+bytes) return false;
  return true;
}
