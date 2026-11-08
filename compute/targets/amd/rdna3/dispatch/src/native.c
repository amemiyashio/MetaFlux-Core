#include "metaflux/compute/amd/rdna3/dispatch.h"
#include "kfd_driver_bridge.h"
#include "metaflux/runtime/execution.h"

static mf_backend_status_v1 execute_native(void* state,const mf_compute_call* call) {
  (void)state;
  if (call->operation!=MF_COMPUTE_NATIVE) return MF_BACKEND_UNSUPPORTED;
  if (call->argument_size!=sizeof(mf_compute_native_request) ||
      call->result_size!=sizeof(mf_compute_submission)) return MF_BACKEND_INVALID_ARGUMENT;
  const mf_compute_submission result=mf_compute_submit_native(call->arguments);
  *(mf_compute_submission*)call->result=result;
  return result==MF_COMPUTE_SUBMITTED ? MF_BACKEND_SUCCESS :
      (result==MF_COMPUTE_SUBMIT_UNSUPPORTED ? MF_BACKEND_UNSUPPORTED : MF_BACKEND_INTERNAL_ERROR);
}
mf_compute_context mf_compute_amd_native_context(void) {
  return (mf_compute_context){sizeof(mf_compute_context),MF_BACKEND_TARGET_AMD_RDNA3,0,execute_native};
}

static uint64_t submit_native(uint64_t kernel,const void* args,size_t bytes,
    uint32_t gx,uint32_t gy,uint32_t gz,uint16_t bx,uint16_t by,uint16_t bz,uint32_t lds,int wait) {
  mf_backend_binding_v1 binding;mf_runtime_execution context;
  if (mf_kfd_bridge_binding(&binding)!=MF_BACKEND_SUCCESS ||
      mf_runtime_execution_bind(&context,&binding)!=MF_BACKEND_SUCCESS) return 0;
  mf_backend_launch_v1 launch={0};
  launch.struct_size=sizeof(launch);launch.module=1;launch.kernel_id=kernel;
  launch.argument_bytes=args;launch.argument_size=bytes;
  launch.grid[0]=gx;launch.grid[1]=gy;launch.grid[2]=gz;
  launch.block[0]=bx;launch.block[1]=by;launch.block[2]=bz;
  launch.dynamic_shared_bytes=lds;
  if (mf_runtime_submit(&context,&launch,1)!=MF_BACKEND_SUCCESS) return 0;
  return !wait || mf_runtime_wait(&context,1,UINT64_MAX)==MF_BACKEND_SUCCESS;
}
mf_compute_submission mf_compute_submit_native(const mf_compute_native_request *request) {
  if (!request || !request->c || !request->a || !request->b) return MF_COMPUTE_SUBMIT_FAILED;
  const char *symbol=request->symbol;
  if (request->kind==MF_COMPUTE_NATIVE_GEMM) symbol=request->m<=4U ? "gemv_split_k" : "gemm_wmma_128";
  if (!symbol || request->kind==MF_COMPUTE_NATIVE_NONE) return MF_COMPUTE_SUBMIT_UNSUPPORTED;
  const uint64_t kernel=mf_kfd_bridge_get_kernel_object(symbol);
  if (!kernel) return MF_COMPUTE_SUBMIT_UNSUPPORTED;
  const uint32_t lds=mf_kfd_bridge_get_kernel_group_segment_size(symbol);
  uint64_t ticket=0;
  switch (request->kind) {
    case MF_COMPUTE_NATIVE_GEMM:
      if (!request->m || !request->n || !request->k) return MF_COMPUTE_SUBMIT_FAILED;
      if (request->m<=4U) {
        struct {uint64_t c,a,b;uint32_t n,k,split;} args={request->c,request->a,request->b,request->n,request->k,1};
        ticket=submit_native(kernel,&args,sizeof(args),((request->n+255U)/256U)*256U,1,1,256,1,1,lds,0);
      } else {
        struct {uint64_t c,a,b;uint32_t m,n,k;} args={request->c,request->a,request->b,request->m,request->n,request->k};
        ticket=submit_native(kernel,&args,sizeof(args),((request->n+127U)/128U)*256U,
                                           (request->m+127U)/128U,1,256,1,1,lds,0);
      }
      break;
    case MF_COMPUTE_NATIVE_NORM: {
      struct {uint64_t y,x,gamma;uint32_t rows,hidden;float eps;} args={request->c,request->a,request->b,
          request->rows,request->hidden,request->eps};
      uint32_t gx=request->rows*256U;if (!gx) gx=256U;
      ticket=submit_native(kernel,&args,sizeof(args),gx,1,1,256,1,1,lds,0);
      break;
    }
    case MF_COMPUTE_NATIVE_BINARY: {
      struct {uint64_t c,a,b;uint32_t n;} args={request->c,request->a,request->b,request->elements};
      uint32_t gx=((request->elements/4U+255U)/256U)*256U;if (!gx) gx=256U;
      ticket=submit_native(kernel,&args,sizeof(args),gx,1,1,256,1,1,lds,0);
      break;
    }
    default: return MF_COMPUTE_SUBMIT_UNSUPPORTED;
  }
  return ticket ? MF_COMPUTE_SUBMITTED : MF_COMPUTE_SUBMIT_FAILED;
}
