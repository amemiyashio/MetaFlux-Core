#include "metaflux/compute/amd/rdna3/device_ops.h"
#include "metaflux/compute/amd/rdna3/dispatch.h"
#include "metaflux/contracts/operator/attention.h"
#include "metaflux/contracts/operator/gemm.h"
#include "metaflux_queue.h"
#include <math.h>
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

static mf_backend_status_v1 execute_flash_attention(mf_compute_context* context,
                                                    const mf_flash_attention_descriptor_t* desc) {
  if (!desc->batch_size || !desc->num_heads_q || !desc->num_heads_kv || !desc->head_dim ||
      !desc->seq_len_q || !desc->seq_len_kv || !desc->q_ptr || !desc->k_ptr || !desc->v_ptr ||
      !desc->out_ptr || !isfinite(desc->sm_scale)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if ((desc->schema_version != 0U && desc->schema_version != 1U) || desc->is_causal > 1U ||
      (desc->num_heads_q % desc->num_heads_kv) != 0U ||
      (desc->head_dim != 64U && desc->head_dim != 128U) ||
      desc->seq_len_kv > 16384U || desc->seq_len_q > 16384U) {
    return MF_BACKEND_UNSUPPORTED;
  }
  const uint64_t d = desc->head_dim;
  const uint64_t hq = desc->num_heads_q;
  const uint64_t hkv = desc->num_heads_kv;
  const uint64_t sq = desc->seq_len_q;
  const uint64_t skv = desc->seq_len_kv;
  uint32_t q_st_h = 0U, q_st_t = 0U;
  if (desc->q_stride_head == 0ULL || desc->q_stride_head == d) {
    q_st_h = (uint32_t)d;
    q_st_t = (uint32_t)(hq * d);
  } else if (desc->q_stride_head == sq * d) {
    q_st_h = (uint32_t)(sq * d);
    q_st_t = (uint32_t)d;
  } else {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (desc->k_stride_head != desc->v_stride_head || desc->k_stride_batch != desc->v_stride_batch) {
    return MF_BACKEND_UNSUPPORTED;
  }
  uint32_t kv_st_g = 0U, kv_st_k = 0U;
  if (desc->k_stride_head == 0ULL || desc->k_stride_head == d) {
    kv_st_g = (uint32_t)d;
    kv_st_k = (uint32_t)(hkv * d);
  } else if (desc->k_stride_head == skv * d) {
    kv_st_g = (uint32_t)(skv * d);
    kv_st_k = (uint32_t)d;
  } else {
    return MF_BACKEND_UNSUPPORTED;
  }
  uint32_t out_st_h = 0U, out_st_t = 0U;
  if (desc->out_stride_head == 0ULL || desc->out_stride_head == d) {
    out_st_h = (uint32_t)d;
    out_st_t = (uint32_t)(hq * d);
  } else if (desc->out_stride_head == sq * d) {
    out_st_h = (uint32_t)(sq * d);
    out_st_t = (uint32_t)d;
  } else {
    return MF_BACKEND_UNSUPPORTED;
  }
  const uint64_t q_b_elems = desc->q_stride_batch ? desc->q_stride_batch : (sq * hq * d);
  const uint64_t kv_b_elems = desc->k_stride_batch ? desc->k_stride_batch : (skv * hkv * d);
  const uint64_t out_b_elems = desc->out_stride_batch ? desc->out_stride_batch : (sq * hq * d);
  if (q_b_elems < sq * hq * d || kv_b_elems < skv * hkv * d || out_b_elems < sq * hq * d) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const size_t q_bytes = (size_t)desc->batch_size * (size_t)q_b_elems * sizeof(float);
  const size_t kv_bytes = (size_t)desc->batch_size * (size_t)kv_b_elems * sizeof(uint16_t);
  const size_t out_bytes = (size_t)desc->batch_size * (size_t)out_b_elems * sizeof(float);
  void* checked = NULL;
  const mf_rdna3_device_ops* dev = mf_rdna3_get_device_ops();
  if (dev->resolve_host(context->generation, desc->q_ptr, q_bytes, &checked) ||
      dev->resolve_host(context->generation, desc->k_ptr, kv_bytes, &checked) ||
      dev->resolve_host(context->generation, desc->v_ptr, kv_bytes, &checked) ||
      dev->resolve_host(context->generation, desc->out_ptr, out_bytes, &checked)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  uint64_t mask_va = 0ULL;
  uint32_t mask_st_t = 0U;
  uint32_t mask_pass = 0U;
  if (desc->is_causal) {
    static _Thread_local uint64_t causal_gen;
    static _Thread_local uint16_t* causal_cpu;
    static _Thread_local uint64_t causal_va;
    static _Thread_local size_t causal_cap;
    static _Thread_local uint32_t causal_sq;
    static _Thread_local uint32_t causal_skv;
    if (causal_gen != context->generation) {
      causal_gen = context->generation;
      causal_cpu = NULL;
      causal_va = 0ULL;
      causal_cap = 0U;
      causal_sq = 0U;
      causal_skv = 0U;
    }
    const size_t mask_bytes = (size_t)sq * (size_t)skv * sizeof(uint16_t);
    if (!causal_cpu || causal_cap < mask_bytes) {
      if (causal_cpu) {
        if (!mf_queue_flush()) return MF_BACKEND_INTERNAL_ERROR;
        (void)dev->free(causal_cpu, causal_cap);
        causal_cpu = NULL;
        causal_va = 0ULL;
        causal_cap = 0U;
      }
      const size_t alloc_bytes = mask_bytes < 4096U ? 4096U : mask_bytes;
      if (dev->alloc(alloc_bytes, (void**)&causal_cpu, &causal_va) != 0) {
        return MF_BACKEND_OUT_OF_MEMORY;
      }
      causal_cap = alloc_bytes;
      causal_sq = 0U;
      causal_skv = 0U;
    }
    if (causal_sq != desc->seq_len_q || causal_skv != desc->seq_len_kv) {
      if (!mf_queue_flush()) return MF_BACKEND_INTERNAL_ERROR;
      const uint32_t offset = (desc->seq_len_kv >= desc->seq_len_q)
                                  ? (desc->seq_len_kv - desc->seq_len_q)
                                  : 0U;
      for (uint32_t tq = 0U; tq < desc->seq_len_q; ++tq) {
        const uint32_t max_k = tq + offset;
        uint16_t* row = causal_cpu + (size_t)tq * (size_t)desc->seq_len_kv;
        for (uint32_t tk = 0U; tk < desc->seq_len_kv; ++tk) {
          row[tk] = (tk <= max_k) ? 0x0000U : 0xFC00U;
        }
      }
      causal_sq = desc->seq_len_q;
      causal_skv = desc->seq_len_kv;
    }
    mask_va = causal_va;
    mask_st_t = desc->seq_len_kv;
    mask_pass = 1U;
  }

  for (uint32_t b = 0U; b < desc->batch_size; ++b) {
    mf_compute_attention_request req = {0};
    req.q = desc->q_ptr + (uint64_t)b * q_b_elems * sizeof(float);
    req.k = desc->k_ptr + (uint64_t)b * kv_b_elems * sizeof(uint16_t);
    req.v = desc->v_ptr + (uint64_t)b * kv_b_elems * sizeof(uint16_t);
    req.out = desc->out_ptr + (uint64_t)b * out_b_elems * sizeof(float);
    req.mask = mask_va;
    req.dv = desc->head_dim;
    req.n_kv = desc->seq_len_kv;
    req.n_head = desc->num_heads_q;
    req.n_head_kv = desc->num_heads_kv;
    req.n_q = desc->seq_len_q;
    req.scale = desc->sm_scale;
    req.q_st_t = q_st_t;
    req.q_st_h = q_st_h;
    req.kv_st_k = kv_st_k;
    req.kv_st_g = kv_st_g;
    req.mask_st_t = mask_st_t;
    req.out_st_h = out_st_h;
    req.out_st_t = out_st_t;
    req.mask_pass = mask_pass;
    if (!mf_compute_attention(&req)) {
      return MF_BACKEND_INTERNAL_ERROR;
    }
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 mf_compute_amd_execute(mf_compute_context* context,const mf_compute_call* call) {
  if (!context->generation || context->generation!=mf_rdna3_get_device_ops()->generation()) return MF_BACKEND_DEVICE_LOST;
  if (call->argument_format==MF_COMPUTE_ARGUMENTS_DESCRIPTOR) {
    if (call->operation==MF_COMPUTE_GEMM) {
      if (call->argument_size!=sizeof(mf_gemm_descriptor_t)) return MF_BACKEND_INVALID_ARGUMENT;
      return execute_gemm(context,call->arguments);
    }
    if (call->operation==MF_COMPUTE_FLASH_ATTENTION) {
      if (call->argument_size!=sizeof(mf_flash_attention_descriptor_t)) return MF_BACKEND_INVALID_ARGUMENT;
      return execute_flash_attention(context,call->arguments);
    }
    return MF_BACKEND_UNSUPPORTED;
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
