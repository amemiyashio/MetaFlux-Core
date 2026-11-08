#include "metaflux/compute/amd/rdna3/dispatch.h"
#include "metaflux/backend/execution.h"

static mf_backend_status_v1 execute(void* state,const mf_compute_call* call) {
  (void)state;
  bool success=false;
  switch (call->operation) {
    case MF_COMPUTE_PACKED_MATMUL:
      if (call->argument_size!=sizeof(mf_compute_matmul_request) ||
          call->result_size!=sizeof(mf_compute_matmul_result)) return MF_BACKEND_INVALID_ARGUMENT;
      success=mf_compute_matmul(call->arguments,call->result);break;
    case MF_COMPUTE_NORM:
      if (call->argument_size!=sizeof(mf_compute_norm_request)) return MF_BACKEND_INVALID_ARGUMENT;
      success=mf_compute_norm(call->arguments);break;
    case MF_COMPUTE_ADD: case MF_COMPUTE_MUL: case MF_COMPUTE_GLU: {
      if (call->argument_size!=sizeof(mf_compute_binary_request)) return MF_BACKEND_INVALID_ARGUMENT;
      const mf_compute_binary_kind kind=call->operation==MF_COMPUTE_ADD ? MF_COMPUTE_ADD_F32 :
          (call->operation==MF_COMPUTE_MUL ? MF_COMPUTE_MUL_F32 : MF_COMPUTE_GLU_F32);
      success=mf_compute_binary(kind,call->arguments);break;
    }
    case MF_COMPUTE_ROPE:
      if (call->argument_size!=sizeof(mf_compute_rope_request)) return MF_BACKEND_INVALID_ARGUMENT;
      success=mf_compute_rope(call->arguments);break;
    case MF_COMPUTE_ATTENTION:
      if (call->argument_size!=sizeof(mf_compute_attention_request)) return MF_BACKEND_INVALID_ARGUMENT;
      success=mf_compute_attention(call->arguments);break;
    default: return MF_BACKEND_UNSUPPORTED;
  }
  return success ? MF_BACKEND_SUCCESS : MF_BACKEND_INTERNAL_ERROR;
}
mf_compute_context mf_compute_amd_context(void) {
  return (mf_compute_context){sizeof(mf_compute_context),MF_BACKEND_TARGET_AMD_RDNA3,0,execute};
}
