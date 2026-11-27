#include "metaflux/compute/amd/rdna3/device_ops.h"
#include "metaflux/compute/amd/rdna3/dispatch.h"
#include "metaflux/contracts/operator/gemm.h"
#include <string.h>

static mf_backend_status_v1 execute_gemm(mf_compute_context* context,const mf_gemm_descriptor_t* desc) {
  if (desc->quant_flags==MF_GEMM_QUANT_I8_AFFINE_GROUP16 ||
      desc->quant_flags==MF_GEMM_QUANT_U4_AFFINE_GROUP32 ||
      desc->quant_flags==MF_GEMM_QUANT_I6_AFFINE_GROUP16 ||
      desc->quant_flags==MF_GEMM_QUANT_I6_BLOCK256_GROUP16)
    return mf_compute_affine_gemm(context,desc);
  if (!desc->m || !desc->n || !desc->k || !desc->a.device_address ||
      !desc->b.device_address || !desc->d.device_address || !desc->quant_scale_address)
    return MF_BACKEND_INVALID_ARGUMENT;
  if (desc->algorithm_hint!=MF_GEMM_ALGO_W4A16_QUANTIZED ||
      desc->quant_flags!=MF_GEMM_QUANT_W4_OFFSET_BINARY_GROUP32 ||
      desc->quant_group_size!=32 || desc->quant_zero_address || desc->alpha!=1.0f ||
      desc->beta!=0.0f || desc->trans_a || desc->trans_b || desc->epilogue_op_id ||
      desc->m>UINT32_MAX || desc->n>262144U || desc->k>UINT32_MAX ||
      desc->k%256U || desc->n%128U || desc->m>UINT32_MAX/desc->k ||
      desc->a.dtype!=MF_OPERATOR_DTYPE_F32 || desc->b.dtype!=MF_OPERATOR_DTYPE_I4 ||
      desc->d.dtype!=MF_OPERATOR_DTYPE_F32 ||
      desc->a.layout!=MF_OPERATOR_LAYOUT_ROW_MAJOR || desc->b.layout!=MF_OPERATOR_LAYOUT_ROW_MAJOR ||
      desc->d.layout!=MF_OPERATOR_LAYOUT_ROW_MAJOR) return MF_BACKEND_UNSUPPORTED;
  const mf_tensor_view_t* views[3]={&desc->a,&desc->b,&desc->d};
  for (unsigned i=0;i<3;++i) {
    if (views[i]->rank!=2) return MF_BACKEND_UNSUPPORTED;
    for (unsigned j=0;j<4;++j) if (views[i]->strides[j]) return MF_BACKEND_UNSUPPORTED;
  }
  if (desc->a.shape[0]!=desc->m || desc->a.shape[1]!=desc->k ||
      desc->b.shape[0]!=desc->k || desc->b.shape[1]!=desc->n ||
      desc->d.shape[0]!=desc->m || desc->d.shape[1]!=desc->n) return MF_BACKEND_INVALID_ARGUMENT;
  void* output=NULL;
  if (mf_rdna3_get_device_ops()->resolve_host(context->generation,desc->d.device_address,
      (size_t)desc->m*(size_t)desc->n*sizeof(float),&output)) return MF_BACKEND_INVALID_ARGUMENT;
  mf_compute_weight weight={0};
  weight.k=(uint32_t)desc->k;weight.n=(uint32_t)desc->n;weight.w4=true;
  weight.generation=context->generation;weight.packed_va=desc->b.device_address;
  weight.scales_va=desc->quant_scale_address;
  const mf_compute_matmul_request request={&weight,(uint32_t)desc->m,desc->a.device_address,
      desc->d.device_address,output,(size_t)desc->n*sizeof(float)};
  mf_compute_matmul_result result;
  return mf_compute_matmul(&request,&result) ? MF_BACKEND_SUCCESS : MF_BACKEND_INTERNAL_ERROR;
}

mf_backend_status_v1 mf_compute_amd_execute(mf_compute_context* context,const mf_compute_call* call) {
  if (!context->generation || context->generation!=mf_rdna3_get_device_ops()->generation()) return MF_BACKEND_DEVICE_LOST;
  if (call->argument_format==MF_COMPUTE_ARGUMENTS_DESCRIPTOR) {
    if (call->operation!=MF_COMPUTE_GEMM) return MF_BACKEND_UNSUPPORTED;
    if (call->argument_size!=sizeof(mf_gemm_descriptor_t)) return MF_BACKEND_INVALID_ARGUMENT;
    return execute_gemm(context,call->arguments);
  }
  if (call->argument_format!=MF_COMPUTE_ARGUMENTS_NATIVE) return MF_BACKEND_UNSUPPORTED;
  bool success=false;
  switch (call->operation) {
    case MF_COMPUTE_GEMM:
      if (call->argument_size==sizeof(mf_compute_dense_f32_matmul_request) && call->result_size==0) {
        success=mf_compute_dense_f32_matmul(call->arguments);break;
      }
      if (call->result_size!=sizeof(mf_compute_matmul_result)) return MF_BACKEND_INVALID_ARGUMENT;
      if (call->argument_size==sizeof(mf_compute_matmul_residual_norm_request)) {
        success=mf_compute_matmul_residual_norm(call->arguments,call->result);break;
      }
      if (call->argument_size==sizeof(mf_compute_fused_matmul)) {
        const mf_compute_fused_matmul *args=call->arguments;
        success=mf_compute_matmul_fused(&args->request,call->result,args->input_version,args->bias_va);break;
      }
      if (call->argument_size==sizeof(mf_compute_versioned_matmul)) {
        const mf_compute_versioned_matmul *args=call->arguments;
        success=mf_compute_matmul_prepared(&args->request,call->result,args->input_version);break;
      }
      if (call->argument_size!=sizeof(mf_compute_matmul_request)) return MF_BACKEND_INVALID_ARGUMENT;
      success=mf_compute_matmul(call->arguments,call->result);break;
    case MF_COMPUTE_NORM:
      if (call->argument_size==sizeof(mf_compute_residual_norm_f16_request)) {
        success=mf_compute_residual_norm_f16(call->arguments);break;
      }
      if (call->argument_size==sizeof(mf_compute_residual_norm_request)) {
        success=mf_compute_residual_norm(call->arguments);break;
      }
      if (call->argument_size==sizeof(mf_compute_norm_f16_request)) {
        success=mf_compute_norm_f16(call->arguments);break;
      }
      if (call->argument_size!=sizeof(mf_compute_norm_request)) return MF_BACKEND_INVALID_ARGUMENT;
      success=mf_compute_norm(call->arguments);break;
    case MF_COMPUTE_ADD: case MF_COMPUTE_MUL: case MF_COMPUTE_GLU: {
      if (call->operation==MF_COMPUTE_GLU && call->argument_size==sizeof(mf_compute_glu_f16_request)) {
        success=mf_compute_glu_f16(call->arguments);break;
      }
      if (call->argument_size!=sizeof(mf_compute_binary_request)) return MF_BACKEND_INVALID_ARGUMENT;
      const mf_compute_binary_kind kind=call->operation==MF_COMPUTE_ADD ? MF_COMPUTE_ADD_F32 :
          (call->operation==MF_COMPUTE_MUL ? MF_COMPUTE_MUL_F32 : MF_COMPUTE_GLU_F32);
      success=mf_compute_binary(kind,call->arguments);break;
    }
    case MF_COMPUTE_ROPE:
      if (call->argument_size==sizeof(mf_compute_rope_kv_request)) {
        success=mf_compute_rope_kv(call->arguments);break;
      }
      if (call->argument_size==sizeof(mf_compute_versioned_rope)) {
        const mf_compute_versioned_rope *args=call->arguments;
        success=mf_compute_rope_prepared(&args->request,args->input_version);break;
      }
      if (call->argument_size!=sizeof(mf_compute_rope_request)) return MF_BACKEND_INVALID_ARGUMENT;
      success=mf_compute_rope(call->arguments);break;
    case MF_COMPUTE_ATTENTION:
      if (call->argument_size!=sizeof(mf_compute_attention_request)) return MF_BACKEND_INVALID_ARGUMENT;
      success=mf_compute_attention(call->arguments);break;
    case MF_COMPUTE_DIRECT_KV:
      if (call->argument_size==sizeof(mf_compute_get_rows_request)) {
        success=mf_compute_get_rows(call->arguments);break;
      }
      if (call->argument_size!=sizeof(mf_compute_kv_rows_request)) return MF_BACKEND_INVALID_ARGUMENT;
      success=mf_compute_kv_rows(call->arguments);break;
    case MF_COMPUTE_FFN:
      if (call->argument_size!=sizeof(mf_compute_ffn_swiglu_request) ||
          call->result_size!=sizeof(mf_compute_matmul_result)) return MF_BACKEND_INVALID_ARGUMENT;
      success=mf_compute_ffn_swiglu(call->arguments,call->result);break;
    case MF_COMPUTE_FILL:
      if (call->argument_size==sizeof(mf_compute_pad_request)) {
        success=mf_compute_pad(call->arguments);break;
      }
      if (call->argument_size!=sizeof(mf_compute_fill_request)) return MF_BACKEND_INVALID_ARGUMENT;
      success=mf_compute_fill(call->arguments);break;
    case MF_COMPUTE_REDUCE:
      if (call->argument_size==sizeof(mf_compute_top_k_request)) {
        success=mf_compute_top_k(call->arguments);break;
      }
      if (call->argument_size==sizeof(mf_compute_argsort_request)) {
        success=mf_compute_argsort(call->arguments);break;
      }
      if (call->argument_size!=sizeof(mf_compute_argmax_request)) return MF_BACKEND_INVALID_ARGUMENT;
      success=mf_compute_argmax(call->arguments);break;
    default: return MF_BACKEND_UNSUPPORTED;
  }
  return success ? MF_BACKEND_SUCCESS : MF_BACKEND_INTERNAL_ERROR;
}
