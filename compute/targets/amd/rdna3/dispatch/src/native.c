#include "metaflux/compute/amd/rdna3/dispatch.h"
#include "kfd_driver_bridge.h"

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
        ticket=mf_kfd_bridge_launch_kernel(kernel,&args,sizeof(args),((request->n+255U)/256U)*256U,1,1,256,1,1,lds,0);
      } else {
        struct {uint64_t c,a,b;uint32_t m,n,k;} args={request->c,request->a,request->b,request->m,request->n,request->k};
        ticket=mf_kfd_bridge_launch_kernel(kernel,&args,sizeof(args),((request->n+127U)/128U)*256U,
                                           (request->m+127U)/128U,1,256,1,1,lds,0);
      }
      break;
    case MF_COMPUTE_NATIVE_NORM: {
      struct {uint64_t y,x,gamma;uint32_t rows,hidden;float eps;} args={request->c,request->a,request->b,
          request->rows,request->hidden,request->eps};
      uint32_t gx=request->rows*256U;if (!gx) gx=256U;
      ticket=mf_kfd_bridge_launch_kernel(kernel,&args,sizeof(args),gx,1,1,256,1,1,lds,0);
      break;
    }
    case MF_COMPUTE_NATIVE_BINARY: {
      struct {uint64_t c,a,b;uint32_t n;} args={request->c,request->a,request->b,request->elements};
      uint32_t gx=((request->elements/4U+255U)/256U)*256U;if (!gx) gx=256U;
      ticket=mf_kfd_bridge_launch_kernel(kernel,&args,sizeof(args),gx,1,1,256,1,1,lds,0);
      break;
    }
    default: return MF_COMPUTE_SUBMIT_UNSUPPORTED;
  }
  return ticket ? MF_COMPUTE_SUBMITTED : MF_COMPUTE_SUBMIT_FAILED;
}
