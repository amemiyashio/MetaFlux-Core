#include "metaflux/compute/amd/rdna3/dispatch.h"
#include "kfd_driver_bridge.h"
#include "metaflux_queue.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

bool mf_compute_norm(const mf_compute_norm_request *request) {
  if (!request || !request->rows || !request->hidden || !request->x || !request->y ||
      !isfinite(request->eps) || request->eps < 0) return false;
  mf_compute_norm_request args=*request;
  const uint64_t kernel=mf_kfd_bridge_get_kernel_object("rmsnorm_f32");
  if (!kernel) return false;
  const uint32_t lds=mf_kfd_bridge_get_kernel_group_segment_size("rmsnorm_f32");
  return mf_queue_launch(kernel,&args,sizeof(args),request->rows*256U,1,1,256,1,1,lds);
}

bool mf_compute_residual_norm(const mf_compute_residual_norm_request *request) {
  if (!request || !request->norm.rows || !request->norm.hidden ||
      !request->norm.x || !request->norm.y ||
      !request->residual_in || !request->residual_out ||
      !isfinite(request->norm.eps) || request->norm.eps < 0) return false;
  struct {
    uint64_t y, res_out, x, res_in, gamma;
    uint32_t rows, hidden;
    float eps;
  } args = {
    request->norm.y, request->residual_out, request->norm.x,
    request->residual_in, request->norm.gamma,
    request->norm.rows, request->norm.hidden, request->norm.eps
  };
  const uint64_t kernel=mf_kfd_bridge_get_kernel_object("residual_rmsnorm_f32");
  if (!kernel) return false;
  const uint32_t lds=mf_kfd_bridge_get_kernel_group_segment_size("residual_rmsnorm_f32");
  return mf_queue_launch(kernel,&args,sizeof(args),request->norm.rows*256U,1,1,256,1,1,lds);
}

bool mf_compute_binary(mf_compute_binary_kind kind, const mf_compute_binary_request *request) {
  if (!request || !request->n || !request->a || !request->b || !request->c) return false;
  if (request->b_elements && request->b_elements!=request->n) {
    if (request->b_elements>request->n || request->n%request->b_elements ||
        (kind!=MF_COMPUTE_ADD_F32 && kind!=MF_COMPUTE_MUL_F32)) return false;
    if ((request->b_elements & 3U) == 0U &&
        ((request->a | request->b | request->c) & 15ULL) == 0ULL) {
      const uint64_t v4=mf_kfd_bridge_get_kernel_object("binary_row_f32_v4");
      if (v4) {
        const uint32_t bn4=request->b_elements>>2;
        const uint32_t rows=request->n/request->b_elements;
        struct {uint64_t c,a,b;uint32_t bn4,rows,multiply,pad;} vargs={
          request->c,request->a,request->b,bn4,rows,kind==MF_COMPUTE_MUL_F32,0};
        return mf_queue_launch(v4,&vargs,sizeof(vargs),
          ((bn4+255U)/256U)*256U,rows,1,256,1,1,0);
      }
    }
    const uint64_t kernel=mf_kfd_bridge_get_kernel_object("binary_row_f32");
    struct {uint64_t c,a,b;uint32_t n,bn,multiply,pad;} args={
      request->c,request->a,request->b,request->n,request->b_elements,kind==MF_COMPUTE_MUL_F32,0};
    return kernel && mf_queue_launch(kernel,&args,sizeof(args),
      ((request->n+255U)/256U)*256U,1,1,256,1,1,0);
  }
  const char *name;
  switch (kind) {
    case MF_COMPUTE_ADD_F32: name="elementwise_add_f32"; break;
    case MF_COMPUTE_MUL_F32: name="elementwise_mul_f32"; break;
    case MF_COMPUTE_GLU_F32: name="glu_silu_mul_f32"; break;
    default: return false;
  }
  const uint64_t kernel=mf_kfd_bridge_get_kernel_object(name);
  if (!kernel) return false;
  const uint32_t work = (request->n + 3U) / 4U;
  const uint32_t groups=(work+255U)/256U;
  return mf_queue_launch(kernel,request,sizeof(*request),groups*256U,1,1,256,1,1,0);
}

bool mf_compute_attention(const mf_compute_attention_request *request) {
  if (!request || !request->out || !request->q || !request->k || !request->v ||
      !request->dv || !request->n_head || !request->n_head_kv || !request->n_q ||
      !request->n_kv || !isfinite(request->scale)) return false;
  static int gqa_cached = -1;
  if (gqa_cached < 0) {
    const char *gqa_env = getenv("MF_METAFLUX_ATTN_GQA");
    gqa_cached = (!gqa_env || strcmp(gqa_env, "0") != 0) ? 1 : 0;
  }
  const bool gqa_eligible = (gqa_cached != 0) &&
      request->dv == 128U &&
      (request->n_head % request->n_head_kv) == 0U &&
      (request->n_head / request->n_head_kv) >= 2U &&
      (request->q & 15ULL) == 0ULL && (request->out & 15ULL) == 0ULL &&
      (request->k & 15ULL) == 0ULL && (request->v & 15ULL) == 0ULL &&
      (request->q_st_t & 3U) == 0U && (request->q_st_h & 3U) == 0U &&
      (request->out_st_t & 3U) == 0U && (request->out_st_h & 3U) == 0U &&
      (request->kv_st_k & 7U) == 0U && (request->kv_st_g & 7U) == 0U;
  if (gqa_eligible) {
    const uint32_t group = request->n_head / request->n_head_kv;
    const uint32_t q_chunks = (group + 7U) >> 3;
    const uint32_t groups = request->n_q * request->n_head_kv * q_chunks;
    static int split_cached = -1;
    if (split_cached < 0) {
      const char *split_env = getenv("MF_METAFLUX_ATTN_SPLIT_KV");
      split_cached = (!split_env || strcmp(split_env, "0") != 0) ? 1 : 0;
    }
    if (split_cached != 0 && groups <= 8U && request->n_kv >= 512U) {
      uint32_t num_splits = (request->n_kv + 255U) / 256U;
      if (num_splits > 8U) num_splits = 8U;
      const uint64_t split_k = mf_kfd_bridge_get_kernel_object("flash_attn_f32_gqa128_split");
      const uint64_t combine_k = mf_kfd_bridge_get_kernel_object("flash_attn_f32_gqa128_combine");
      if (split_k && combine_k && num_splits > 1U) {
        static _Thread_local void *split_cpu;
        static _Thread_local uint64_t split_va;
        static _Thread_local size_t split_cap;
        static _Thread_local uint64_t split_gen;
        const uint64_t gen = mf_kfd_bridge_generation();
        if (!gen) return false;
        if (split_gen != gen) { split_cpu = NULL; split_va = 0; split_cap = 0; split_gen = gen; }
        const size_t needed = (size_t)request->n_q * request->n_head * num_splits * 132U * sizeof(float);
        if (!split_cpu || split_cap < needed) {
          if (split_cpu) {
            if (!mf_queue_flush()) return false;
            (void)mf_kfd_bridge_free(split_cpu, split_cap);
            split_cpu = NULL; split_cap = 0;
          }
          size_t bytes = needed < (256U * 1024U) ? (256U * 1024U) : needed;
          if (mf_kfd_bridge_alloc(bytes, &split_cpu, &split_va) != 0) return false;
          split_cap = bytes;
        }
        const uint32_t split_lds = mf_kfd_bridge_get_kernel_group_segment_size("flash_attn_f32_gqa128_split");
        struct {
          uint64_t split_out, q, k, v, mask;
          uint32_t dv, n_kv, n_head, n_head_kv, n_q;
          float scale;
          uint32_t q_st_t, q_st_h, kv_st_k, kv_st_g, mask_st_t, num_splits, mask_pass;
        } sargs = {
          split_va, request->q, request->k, request->v, request->mask,
          request->dv, request->n_kv, request->n_head, request->n_head_kv, request->n_q,
          request->scale, request->q_st_t, request->q_st_h, request->kv_st_k, request->kv_st_g,
          request->mask_st_t, num_splits, request->mask_pass
        };
        struct {
          uint64_t out, split_out;
          uint32_t n_q, n_head, num_splits, out_st_h, out_st_t;
        } cargs = {
          request->out, split_va, request->n_q, request->n_head, num_splits,
          request->out_st_h, request->out_st_t
        };
        const bool graph_async = mf_queue_is_graph_async();
        const uint32_t tail_flags = graph_async ? MF_BACKEND_LAUNCH_AGENT_COHERENCE : 0U;
        if (!mf_queue_enqueue_flags(split_k, &sargs, sizeof(sargs), groups * 256U, num_splits, 1U,
                                    256U, 1U, 1U, split_lds, MF_BACKEND_LAUNCH_AGENT_COHERENCE)) return false;
        const bool ok = mf_queue_enqueue_flags(combine_k, &cargs, sizeof(cargs),
                                               request->n_q * request->n_head * 32U, 1U, 1U,
                                               32U, 1U, 1U, 0U, tail_flags);
        const bool drained = (!ok || !graph_async) ? mf_queue_flush() : true;
        return ok && drained;
      }
    }
    const uint64_t kernel = mf_kfd_bridge_get_kernel_object("flash_attn_f32_gqa128");
    if (kernel) {
      const uint32_t lds = mf_kfd_bridge_get_kernel_group_segment_size("flash_attn_f32_gqa128");
      if (!mf_queue_launch(kernel, request, sizeof(*request), groups * 256U,
                           1, 1, 256, 1, 1, lds)) return false;
      return mf_queue_is_graph_async() || mf_queue_flush();
    }
  }
  static int wave8_cached = -1;
  if (wave8_cached < 0) {
    const char *wave8 = getenv("MF_METAFLUX_ATTN_WAVE8");
    wave8_cached = (wave8 && strcmp(wave8, "1") == 0) ? 1 : 0;
  }
  const char *name = (request->n_kv <= 2048U && wave8_cached != 0) ? "flash_attn_f32_wave8" : "flash_attn_f32";
  const uint64_t kernel=mf_kfd_bridge_get_kernel_object(name);
  if (!kernel) return false;
  const uint32_t lds=mf_kfd_bridge_get_kernel_group_segment_size(name);
  if (!mf_queue_launch(kernel,request,sizeof(*request),request->n_q*request->n_head*256U,
                       1,1,256,1,1,lds)) return false;
  return mf_queue_is_graph_async() || mf_queue_flush();
}

bool mf_compute_rope(const mf_compute_rope_request *request) {
  return mf_compute_rope_prepared(request,0);
}

bool mf_compute_rope_prepared(const mf_compute_rope_request *request, uint64_t version) {
  static _Thread_local uint64_t saved_version;
  static _Thread_local mf_compute_rope_request saved;
  if (!request || !request->dst || !request->src || !request->positions ||
      !request->rows || !request->n_dims || request->n_dims%2U || !request->n_tokens ||
      !request->head_dim || request->n_dims>request->head_dim || !request->n_head ||
      !isfinite(request->freq_base) || request->freq_base<=0 ||
      !isfinite(request->freq_scale) || !isfinite(request->attn_factor)) return false;
  const bool graph_async = mf_queue_is_graph_async();
  if (!graph_async && !mf_queue_flush()) return false;
  const uint64_t kernel=mf_kfd_bridge_get_kernel_object("rope_neox_f32");
  if (!kernel) return false;
  static _Thread_local float *table_cpu;
  static _Thread_local uint64_t table_va;
  static _Thread_local size_t table_capacity;
  static _Thread_local uint64_t table_generation;
  const uint64_t generation=mf_kfd_bridge_generation();
  if (!generation) return false;
  if (table_generation!=generation) { table_cpu=NULL; table_va=0; table_capacity=0; table_generation=generation; saved_version=0; }
  const size_t needed=(size_t)request->n_tokens*request->n_dims*sizeof(float);
  if (!table_cpu || table_capacity<needed) {
    saved_version=0;
    if (table_cpu) {
      if (!mf_queue_flush()) return false;
      (void)mf_kfd_bridge_free(table_cpu,table_capacity);
      table_cpu=NULL; table_capacity=0;
    }
    size_t bytes=needed;
    const size_t minimum=512U*128U*sizeof(float);
    if (bytes<minimum) bytes=minimum;
    if (mf_kfd_bridge_alloc(bytes,(void **)&table_cpu,&table_va)!=0) return false;
    table_capacity=bytes;
  }
  const uint32_t pairs=request->n_dims/2U;
  const bool reuse=version && version==saved_version && request->positions_va &&
      request->positions_va==saved.positions_va && request->n_tokens==saved.n_tokens &&
      request->n_dims==saved.n_dims && !memcmp(&request->freq_base,&saved.freq_base,sizeof(float)) &&
      !memcmp(&request->freq_scale,&saved.freq_scale,sizeof(float)) &&
      !memcmp(&request->attn_factor,&saved.attn_factor,sizeof(float));
  if (!reuse) saved_version=0;
  if (!reuse && request->positions_va) {
    const uint64_t table_kernel=mf_kfd_bridge_get_kernel_object("rope_table_f32");
    struct { uint64_t table,positions;uint32_t tokens,dims;float base,scale,factor;uint32_t pad; }
      table_args={table_va,request->positions_va,request->n_tokens,request->n_dims,
        request->freq_base,request->freq_scale,request->attn_factor,0};
    const uint32_t inter_flags = MF_BACKEND_LAUNCH_AGENT_COHERENCE;
    if (!table_kernel || !mf_queue_enqueue_flags(table_kernel,&table_args,sizeof(table_args),
        ((request->n_tokens+63U)/64U)*64U,1,1,64,1,1,0,inter_flags)) return false;
    if (version) { saved=*request; saved_version=version; }
  } else if (!reuse) {
    if (!mf_queue_flush()) return false;
    const float theta_scale=powf(request->freq_base,-2.0f/(float)request->n_dims);
    for (uint32_t token=0;token<request->n_tokens;++token) {
      float theta=(float)request->positions[token];
      for (uint32_t j=0;j<pairs;++j) {
        const float theta_interp=request->freq_scale*theta;
        table_cpu[(size_t)token*request->n_dims+2U*j]=cosf(theta_interp)*request->attn_factor;
        table_cpu[(size_t)token*request->n_dims+2U*j+1U]=sinf(theta_interp)*request->attn_factor;
        theta*=theta_scale;
      }
    }
  }
  const uint32_t tail_flags = graph_async ? MF_BACKEND_LAUNCH_AGENT_COHERENCE : 0U;
  bool ok = false;
  if (request->rows == request->n_tokens * request->n_head) {
    const uint64_t kernel3d = mf_kfd_bridge_get_kernel_object("rope_neox_f32_3d");
    if (kernel3d) {
      struct {
        uint64_t dst, src, table;
        uint32_t n_tokens, n_head, head_dim, n_dims;
      } args3d = {request->dst, request->src, table_va,
                  request->n_tokens, request->n_head, request->head_dim, request->n_dims};
      ok = mf_queue_enqueue_flags(kernel3d, &args3d, sizeof(args3d),
                                  ((pairs + 63U) / 64U) * 64U, request->n_head, request->n_tokens,
                                  64, 1, 1, 0, tail_flags);
    }
  }
  if (!ok) {
    struct {
      uint64_t dst,src,table;
      uint32_t rows,n_head,head_dim,n_dims;
    } args={request->dst,request->src,table_va,request->rows,request->n_head,request->head_dim,request->n_dims};
    const uint32_t work=request->rows*pairs;
    ok = mf_queue_enqueue_flags(kernel,&args,sizeof(args),((work+255U)/256U)*256U,1,1,256,1,1,0,tail_flags);
  }
  const bool drained = (!ok || !graph_async) ? mf_queue_flush() : true;
  if (!ok || !drained) { saved_version = 0; return false; }
  return true;
}
bool mf_compute_kv_rows(const mf_compute_kv_rows_request *r) {
  if (!r || !r->dst || !r->src || !r->indices || !r->columns || !r->rows ||
      !r->dst_rows || r->rows>(UINT32_MAX-255U)/r->columns ||
      r->src_stride<(uint64_t)r->columns*4 || r->dst_stride<(uint64_t)r->columns*2) return false;
  if ((r->columns & 3U) == 0U &&
      ((r->src | r->src_stride) & 15ULL) == 0ULL &&
      ((r->dst | r->dst_stride) & 7ULL) == 0ULL) {
    const uint64_t v4=mf_kfd_bridge_get_kernel_object("kv_set_rows_f32_f16_v4");
    if (v4) {
      const uint32_t cols4=r->columns>>2;
      return mf_queue_launch(v4,r,sizeof(*r),((cols4+255U)/256U)*256U,r->rows,1,256,1,1,0);
    }
  }
  const uint64_t kernel=mf_kfd_bridge_get_kernel_object("kv_set_rows_f32_f16");
  return kernel && mf_queue_launch(kernel,r,sizeof(*r),
    ((r->columns*r->rows+255U)/256U)*256U,1,1,256,1,1,0);
}
