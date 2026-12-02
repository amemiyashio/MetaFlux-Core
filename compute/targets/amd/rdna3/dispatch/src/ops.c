#include "metaflux/compute/amd/rdna3/dispatch.h"
#include "metaflux/compute/amd/rdna3/device_ops.h"
#include "metaflux_queue.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  uint64_t obj;
  uint32_t lds;
  bool resolved;
} mf_cached_kernel;

enum {
  MF_OPK_RMSNORM = 0,
  MF_OPK_RMSNORM_F16_OUT,
  MF_OPK_RESIDUAL_RMSNORM,
  MF_OPK_RESIDUAL_RMSNORM_F16_OUT,
  MF_OPK_BINARY_ROW_V4,
  MF_OPK_BINARY_ROW,
  MF_OPK_ADD_F32,
  MF_OPK_MUL_F32,
  MF_OPK_GLU_F32,
  MF_OPK_GLU_F16_OUT,
  MF_OPK_ATTN_GQA128,
  MF_OPK_ATTN_GQA128_WMMA,
  MF_OPK_ATTN_GQA128_SPLIT,
  MF_OPK_ATTN_GQA128_COMBINE,
  MF_OPK_ATTN_GQA128_Q8_0,
  MF_OPK_ATTN_GQA128_Q8_0_WMMA,
  MF_OPK_ATTN_GQA128_Q8_0_SPLIT,
  MF_OPK_ATTN_GQA128_Q4_0,
  MF_OPK_ATTN_GQA128_Q4_0_WMMA,
  MF_OPK_ATTN_GQA128_Q4_0_SPLIT,
  MF_OPK_ATTN_GQA128_Q8_0_DEC_WMMA,
  MF_OPK_ATTN_GQA128_Q4_0_DEC_WMMA,
  MF_OPK_ATTN_GQA128_F16_DEC_WMMA,
  MF_OPK_ATTN_F32,
  MF_OPK_ATTN_WAVE8,
  MF_OPK_ATTN_MASK_RANGES,
  MF_OPK_ROPE_TABLE,
  MF_OPK_ROPE_NEOX,
  MF_OPK_ROPE_NEOX_3D,
  MF_OPK_ROPE_NEOX_KV_F16,
  MF_OPK_ROPE_NEOX_KV_Q8_0,
  MF_OPK_ROPE_NEOX_KV_Q4_0,
  MF_OPK_KV_ROWS_V4,
  MF_OPK_KV_ROWS,
  MF_OPK_KV_ROWS_Q8_0,
  MF_OPK_KV_ROWS_Q4_0,
  MF_OPK_SET_ROWS_F32_I32,
  MF_OPK_SET_ROWS_F32_I64,
  MF_OPK_GET_ROWS_V4,
  MF_OPK_GET_ROWS,
  MF_OPK_GET_ROWS_F16,
  MF_OPK_GET_ROWS_Q8_0,
  MF_OPK_GET_ROWS_Q4_0,
  MF_OPK_GET_ROWS_Q4_K,
  MF_OPK_GET_ROWS_Q6_K,
  MF_OPK_GEMM_F32_SMALL,
  MF_OPK_GEMM_F32_SMALL_M4,
  MF_OPK_ARGMAX_F32,
  MF_OPK_FILL_F32,
  MF_OPK_PAD_F32_2D,
  MF_OPK_TOP_K_F32,
  MF_OPK_TOP_K_F32_BATCH,
  MF_OPK_ARGSORT_F32,
  MF_OPK_SAMPLE_FIXED_F32,
  MF_OPK_REJECTION_SAMPLE_F32,
  MF_OPK_COUNT
};

static _Thread_local uint64_t g_ops_kgen;
static _Thread_local mf_cached_kernel g_ops_kernels[MF_OPK_COUNT];

static inline uint64_t mf_ops_kernel(unsigned slot, const char *name, uint32_t *out_lds) {
  const uint64_t gen = mf_rdna3_get_device_ops()->generation();
  if (!gen) return 0;
  if (g_ops_kgen != gen) {
    memset(g_ops_kernels, 0, sizeof(g_ops_kernels));
    g_ops_kgen = gen;
  }
  mf_cached_kernel *entry = &g_ops_kernels[slot];
  if (!entry->resolved) {
    entry->obj = mf_rdna3_get_device_ops()->get_kernel_object(name);
    entry->lds = entry->obj ? mf_rdna3_get_device_ops()->get_kernel_group_segment_size(name) : 0U;
    entry->resolved = true;
  }
  if (out_lds) *out_lds = entry->lds;
  return entry->obj;
}

bool mf_compute_norm(const mf_compute_norm_request *request) {
  if (!request || !request->rows || !request->hidden || !request->x || !request->y ||
      !isfinite(request->eps) || request->eps < 0) return false;
  mf_compute_norm_request args=*request;
  uint32_t lds=0;
  const uint64_t kernel=mf_ops_kernel(MF_OPK_RMSNORM,"rmsnorm_f32",&lds);
  if (!kernel) return false;
  return mf_queue_launch(kernel,&args,sizeof(args),request->rows*256U,1,1,256,1,1,lds);
}

bool mf_compute_norm_f16(const mf_compute_norm_f16_request *request) {
  if (!request || !request->norm.rows || !request->norm.hidden ||
      !request->norm.x || !request->y_f16 ||
      !isfinite(request->norm.eps) || request->norm.eps < 0) return false;
  mf_compute_norm_request args = request->norm;
  args.y = request->y_f16;
  uint32_t lds = 0;
  const uint64_t kernel = mf_ops_kernel(MF_OPK_RMSNORM_F16_OUT, "rmsnorm_f32_to_f16", &lds);
  if (!kernel) return false;
  return mf_queue_launch(kernel, &args, sizeof(args), request->norm.rows * 256U, 1, 1, 256, 1, 1, lds);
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
  uint32_t lds=0;
  const uint64_t kernel=mf_ops_kernel(MF_OPK_RESIDUAL_RMSNORM,"residual_rmsnorm_f32",&lds);
  if (!kernel) return false;
  return mf_queue_launch(kernel,&args,sizeof(args),request->norm.rows*256U,1,1,256,1,1,lds);
}

bool mf_compute_residual_norm_f16(const mf_compute_residual_norm_f16_request *request) {
  if (!request || !request->res.norm.rows || !request->res.norm.hidden ||
      !request->res.norm.x || !request->y_f16 ||
      !request->res.residual_in || !request->res.residual_out ||
      !isfinite(request->res.norm.eps) || request->res.norm.eps < 0) return false;
  struct {
    uint64_t y_f16, res_out, x, res_in, gamma;
    uint32_t rows, hidden;
    float eps;
  } args = {
    request->y_f16, request->res.residual_out, request->res.norm.x,
    request->res.residual_in, request->res.norm.gamma,
    request->res.norm.rows, request->res.norm.hidden, request->res.norm.eps
  };
  uint32_t lds = 0;
  const uint64_t kernel = mf_ops_kernel(MF_OPK_RESIDUAL_RMSNORM_F16_OUT, "residual_rmsnorm_f32_to_f16", &lds);
  if (!kernel) return false;
  return mf_queue_launch(kernel, &args, sizeof(args), request->res.norm.rows * 256U, 1, 1, 256, 1, 1, lds);
}

bool mf_compute_glu_f16(const mf_compute_glu_f16_request *request) {
  if (!request || !request->binary.n || !request->binary.a || !request->binary.b ||
      !request->c_f16) return false;
  const uint64_t kernel = mf_ops_kernel(MF_OPK_GLU_F16_OUT, "glu_silu_mul_f32_to_f16", NULL);
  if (!kernel) return false;
  mf_compute_binary_request args = request->binary;
  args.c = request->c_f16;
  const uint32_t work = (request->binary.n + 3U) / 4U;
  const uint32_t groups = (work + 255U) / 256U;
  return mf_queue_launch(kernel, &args, sizeof(args), groups * 256U, 1, 1, 256, 1, 1, 0);
}

bool mf_compute_binary(mf_compute_binary_kind kind, const mf_compute_binary_request *request) {
  if (!request || !request->n || !request->a || !request->b || !request->c) return false;
  if (request->b_elements && request->b_elements!=request->n) {
    if (request->b_elements>request->n || request->n%request->b_elements ||
        (kind!=MF_COMPUTE_ADD_F32 && kind!=MF_COMPUTE_MUL_F32)) return false;
    if ((request->b_elements & 3U) == 0U &&
        ((request->a | request->b | request->c) & 15ULL) == 0ULL) {
      const uint64_t v4=mf_ops_kernel(MF_OPK_BINARY_ROW_V4,"binary_row_f32_v4",NULL);
      if (v4) {
        const uint32_t bn4=request->b_elements>>2;
        const uint32_t rows=request->n/request->b_elements;
        struct {uint64_t c,a,b;uint32_t bn4,rows,multiply,pad;} vargs={
          request->c,request->a,request->b,bn4,rows,kind==MF_COMPUTE_MUL_F32,0};
        return mf_queue_launch(v4,&vargs,sizeof(vargs),
          ((bn4+255U)/256U)*256U,rows,1,256,1,1,0);
      }
    }
    const uint64_t kernel=mf_ops_kernel(MF_OPK_BINARY_ROW,"binary_row_f32",NULL);
    struct {uint64_t c,a,b;uint32_t n,bn,multiply,pad;} args={
      request->c,request->a,request->b,request->n,request->b_elements,kind==MF_COMPUTE_MUL_F32,0};
    return kernel && mf_queue_launch(kernel,&args,sizeof(args),
      ((request->n+255U)/256U)*256U,1,1,256,1,1,0);
  }
  const char *name;
  unsigned slot;
  switch (kind) {
    case MF_COMPUTE_ADD_F32: name="elementwise_add_f32"; slot=MF_OPK_ADD_F32; break;
    case MF_COMPUTE_MUL_F32: name="elementwise_mul_f32"; slot=MF_OPK_MUL_F32; break;
    case MF_COMPUTE_GLU_F32: name="glu_silu_mul_f32"; slot=MF_OPK_GLU_F32; break;
    default: return false;
  }
  const uint64_t kernel=mf_ops_kernel(slot,name,NULL);
  if (!kernel) return false;
  const uint32_t work = (request->n + 3U) / 4U;
  const uint32_t groups=(work+255U)/256U;
  return mf_queue_launch(kernel,request,sizeof(*request),groups*256U,1,1,256,1,1,0);
}

static bool mf_attn_mask_prefers_prefill_wmma(const mf_compute_attention_request *request) {
  if ((request->mask_pass & 1U) == 0U || !request->mask || request->n_q < 2U || request->n_kv < 64U) {
    return true;
  }
  const uint64_t gen = mf_rdna3_get_device_ops()->generation();
  if (!gen) return true;
  static _Thread_local uint64_t mp_gen, mp_epoch, mp_mask;
  static _Thread_local uint32_t mp_nq, mp_nkv, mp_st;
  static _Thread_local bool mp_valid, mp_result;
  const bool graph_async = mf_queue_is_graph_async();
  const uint64_t epoch = mf_queue_flushes() ^ (mf_queue_graph_epoch() * UINT64_C(0x9e3779b97f4a7c15));
  if (graph_async && mp_valid && mp_gen == gen && mp_epoch == epoch &&
      mp_mask == request->mask && mp_nq == request->n_q &&
      mp_nkv == request->n_kv && mp_st == request->mask_st_t) {
    return mp_result;
  }
  const size_t mask_bytes = (size_t)request->n_q * (size_t)request->mask_st_t * sizeof(uint16_t);
  void *mask_host = NULL;
  if (mf_rdna3_get_device_ops()->resolve_host(gen, request->mask, mask_bytes, &mask_host) != 0 || !mask_host) {
    return true;
  }
  const uint16_t *m = (const uint16_t *)mask_host;
  const uint32_t step = (request->n_kv >= 1024U) ? 8U : 1U;
  uint32_t pairs_checked = 0U;
  uint32_t pairs_disjoint = 0U;
  const uint32_t bases[2] = { 0U, 16U };
  for (uint32_t bi = 0U; bi < 2U; ++bi) {
    const uint32_t r0 = bases[bi];
    if (r0 + 1U >= request->n_q) break;
    const uint16_t *p0 = m + (size_t)r0 * (size_t)request->mask_st_t;
    const uint16_t *p1 = m + (size_t)(r0 + 1U) * (size_t)request->mask_st_t;
    uint32_t a0 = 0U, a1 = 0U, both = 0U;
    for (uint32_t c = 0U; c < request->n_kv; c += step) {
      const bool v0 = (p0[c] != 0xFC00U);
      const bool v1 = (p1[c] != 0xFC00U);
      a0 += v0 ? 1U : 0U;
      a1 += v1 ? 1U : 0U;
      both += (v0 && v1) ? 1U : 0U;
    }
    const uint32_t min_a = a0 < a1 ? a0 : a1;
    if (min_a > 0U) {
      ++pairs_checked;
      if (both * 2U < min_a) ++pairs_disjoint;
    }
  }
  const bool pref = !(pairs_checked > 0U && pairs_disjoint == pairs_checked);
  mp_gen = gen; mp_epoch = epoch; mp_mask = request->mask;
  mp_nq = request->n_q; mp_nkv = request->n_kv; mp_st = request->mask_st_t;
  mp_result = pref; mp_valid = graph_async;
  return pref;
}

static bool mf_attn_get_mask_ranges(const mf_compute_attention_request *request,
                                    int mask_ranges_cached,
                                    uint64_t *out_va) {
  *out_va = 0ULL;
  if (mask_ranges_cached == 0 || (request->mask_pass & 1U) == 0U ||
      request->mask == 0ULL || request->n_kv < 256U) {
    return true;
  }
  const uint64_t gen = mf_rdna3_get_device_ops()->generation();
  uint32_t ranges_lds = 0U;
  const uint64_t ranges_k = gen ? mf_ops_kernel(MF_OPK_ATTN_MASK_RANGES, "attn_mask_ranges_f16", &ranges_lds) : 0ULL;
  if (!ranges_k) return true;
  static _Thread_local void *mr_cpu;
  static _Thread_local uint64_t mr_va;
  static _Thread_local size_t mr_cap;
  static _Thread_local uint64_t mr_gen;
  static _Thread_local uint64_t mr_epoch;
  static _Thread_local uint64_t mr_mask;
  static _Thread_local uint32_t mr_nq, mr_nkv, mr_st;
  static _Thread_local bool mr_valid;
  if (mr_gen != gen) {
    mr_cpu = NULL; mr_va = 0ULL; mr_cap = 0; mr_gen = gen; mr_valid = false;
  }
  const size_t needed = (size_t)request->n_q * 2U * sizeof(uint32_t);
  if (!mr_cpu || mr_cap < needed) {
    mr_valid = false;
    if (mr_cpu) {
      if (!mf_queue_flush()) return false;
      (void)mf_rdna3_get_device_ops()->free(mr_cpu, mr_cap);
      mr_cpu = NULL; mr_cap = 0;
    }
    size_t bytes = needed < 4096U ? 4096U : needed;
    if (mf_rdna3_get_device_ops()->alloc(bytes, &mr_cpu, &mr_va) != 0) return false;
    mr_cap = bytes;
  }
  const uint64_t epoch = mf_queue_flushes() ^ (mf_queue_graph_epoch() * UINT64_C(0x9e3779b97f4a7c15));
  const bool graph_async = mf_queue_is_graph_async();
  const bool hit = graph_async && mr_valid && mr_epoch == epoch &&
                   mr_mask == request->mask && mr_nq == request->n_q &&
                   mr_nkv == request->n_kv && mr_st == request->mask_st_t;
  if (!hit) {
    struct {
      uint64_t out_ranges, mask;
      uint32_t n_q, n_kv, mask_st_t, pad;
    } rargs = { mr_va, request->mask, request->n_q, request->n_kv, request->mask_st_t, 0U };
    if (!mf_queue_enqueue_flags(ranges_k, &rargs, sizeof(rargs), 256U, request->n_q, 1U,
                                256U, 1U, 1U, ranges_lds, MF_BACKEND_LAUNCH_AGENT_COHERENCE)) {
      return false;
    }
    mr_epoch = epoch;
    mr_mask = request->mask;
    mr_nq = request->n_q;
    mr_nkv = request->n_kv;
    mr_st = request->mask_st_t;
    mr_valid = graph_async;
  }
  *out_va = mr_va;
  return true;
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
  const bool out_f16 = (request->mask_pass & 2U) != 0U;
  const bool kv_q8_0 = (request->mask_pass & 4U) != 0U;
  const bool kv_q4_0 = (request->mask_pass & 8U) != 0U;
  const bool kv_quant = kv_q8_0 || kv_q4_0;
  if (kv_q8_0 && kv_q4_0) return false;
  const bool gqa_eligible = (gqa_cached != 0) &&
      request->dv == 128U &&
      (request->n_head % request->n_head_kv) == 0U &&
      (request->n_head / request->n_head_kv) >= 2U &&
      (request->q & 15ULL) == 0ULL &&
      ((request->out & (out_f16 ? 7ULL : 15ULL)) == 0ULL) &&
      (kv_quant ? ((request->k & 1ULL) == 0ULL && (request->v & 1ULL) == 0ULL)
                : ((request->k & 15ULL) == 0ULL && (request->v & 15ULL) == 0ULL)) &&
      (request->q_st_t & 3U) == 0U && (request->q_st_h & 3U) == 0U &&
      (request->out_st_t & 3U) == 0U && (request->out_st_h & 3U) == 0U &&
      (!out_f16 || (request->out_st_h == 128U && request->out_st_t == request->n_head * 128U)) &&
      (kv_quant ? ((request->kv_st_k & 1U) == 0U && (request->kv_st_g & 1U) == 0U)
                : ((request->kv_st_k & 7U) == 0U && (request->kv_st_g & 7U) == 0U));
  if ((out_f16 || kv_quant) && !gqa_eligible) return false;
  if (gqa_eligible) {
    const uint32_t group = request->n_head / request->n_head_kv;
    static int attn_wmma_cached = -1;
    static int split_cached = -1;
    static int dec_wmma_cached = -1;
    static int f16_dec_wmma_cached = -1;
    static int f16_dec_wmma_min_kv = -1;
    static int mask_ranges_cached = -1;
    if (attn_wmma_cached < 0) {
      const char *wmma_env = getenv("MF_METAFLUX_ATTN_WMMA");
      attn_wmma_cached = (!wmma_env || strcmp(wmma_env, "0") != 0) ? 1 : 0;
      const char *split_env = getenv("MF_METAFLUX_ATTN_SPLIT_KV");
      split_cached = (!split_env || strcmp(split_env, "0") != 0) ? 1 : 0;
      const char *dw_env = getenv("MF_METAFLUX_ATTN_DEC_WMMA");
      dec_wmma_cached = (!dw_env || strcmp(dw_env, "0") != 0) ? 1 : 0;
      const char *fdw_env = getenv("MF_METAFLUX_ATTN_F16_DEC_WMMA");
      f16_dec_wmma_cached = (!fdw_env || strcmp(fdw_env, "0") != 0) ? 1 : 0;
      const char *mk_env = getenv("MF_METAFLUX_ATTN_F16_DEC_WMMA_MIN_KV");
      f16_dec_wmma_min_kv = mk_env ? atoi(mk_env) : 12288;
      const char *mr_env = getenv("MF_METAFLUX_ATTN_MASK_RANGES");
      mask_ranges_cached = (!mr_env || strcmp(mr_env, "0") != 0) ? 1 : 0;
    }
    if (attn_wmma_cached != 0 && request->n_q >= 32U && mf_attn_mask_prefers_prefill_wmma(request)) {
      uint32_t wmma_lds = 0;
      const uint64_t wmma_k = mf_ops_kernel(
          kv_q4_0 ? MF_OPK_ATTN_GQA128_Q4_0_WMMA : (kv_q8_0 ? MF_OPK_ATTN_GQA128_Q8_0_WMMA : MF_OPK_ATTN_GQA128_WMMA),
          kv_q4_0 ? "flash_attn_f32_gqa128_q4_0_wmma" : (kv_q8_0 ? "flash_attn_f32_gqa128_q8_0_wmma" : "flash_attn_f32_gqa128_wmma"),
          &wmma_lds);
      if (wmma_k) {
        uint64_t mask_ranges_va = 0ULL;
        if (!mf_attn_get_mask_ranges(request, mask_ranges_cached, &mask_ranges_va)) return false;
        const uint32_t q_blocks = (request->n_q + 15U) >> 4;
        const uint32_t h_pairs = (group + 1U) >> 1;
        const uint32_t wmma_groups = q_blocks * request->n_head_kv * h_pairs;
        struct {
          uint64_t out, q, k, v, mask, mask_ranges;
          uint32_t dv, n_kv, n_head, n_head_kv, n_q;
          float scale;
          uint32_t q_st_t, q_st_h, kv_st_k, kv_st_g, mask_st_t, out_st_h, out_st_t, mask_pass;
        } wargs = {
          request->out, request->q, request->k, request->v, request->mask, mask_ranges_va,
          request->dv, request->n_kv, request->n_head, request->n_head_kv, request->n_q,
          request->scale, request->q_st_t, request->q_st_h, request->kv_st_k, request->kv_st_g,
          request->mask_st_t, request->out_st_h, request->out_st_t, request->mask_pass
        };
        if (!mf_queue_launch(wmma_k, &wargs, sizeof(wargs), wmma_groups * 256U,
                             1, 1, 256, 1, 1, wmma_lds)) return false;
        return mf_queue_is_graph_async() || mf_queue_flush();
      }
    }
    const uint32_t q_chunks = (group + 7U) >> 3;
    const uint32_t groups = request->n_q * request->n_head_kv * q_chunks;
    uint32_t num_splits = 1U;
    if (split_cached != 0 &&
        ((groups <= 4U && request->n_kv >= 256U) ||
         (groups <= 8U && request->n_kv >= 512U) ||
         (groups <= 32U && request->n_kv >= 1024U))) {
      const uint32_t cu = mf_rdna3_get_device_ops()->cu_count();
      num_splits = (request->n_kv + 255U) / 256U;
      if (groups <= 4U) {
        const uint32_t max_lo = cu > 32U ? 32U : cu;
        if (num_splits < 4U) num_splits = 4U;
        if (num_splits > max_lo) num_splits = max_lo;
      } else if (groups <= 8U) {
        const uint32_t max_hi = (cu * 2U / 3U) > 24U ? 24U : ((cu * 2U / 3U) > 4U ? (cu * 2U / 3U) : 4U);
        if (num_splits > max_hi) num_splits = max_hi;
      } else if (groups <= 16U) {
        const uint32_t max_mid = (request->n_kv >= 8192U) ? 8U
            : ((request->n_kv >= 4096U) ? 6U : ((request->n_kv >= 1024U) ? 3U : 2U));
        if (num_splits > max_mid) num_splits = max_mid;
      } else {
        const uint32_t max_wide = (request->n_kv >= 8192U) ? 4U : ((request->n_kv >= 2048U) ? 3U : 2U);
        if (num_splits > max_wide) num_splits = max_wide;
      }
      if (num_splits < 1U) num_splits = 1U;
    }
    const bool use_dec_wmma = (dec_wmma_cached != 0 && group >= 4U && group <= 16U && request->n_kv >= 256U &&
                               (kv_quant || (f16_dec_wmma_cached != 0 &&
                                             ((num_splits > 1U && request->n_kv >= 4096U) ||
                                              request->n_kv >= (uint32_t)f16_dec_wmma_min_kv))));
    if (use_dec_wmma) {
      uint32_t dw_lds = 0;
      const uint64_t dw_k = mf_ops_kernel(
          kv_q4_0 ? MF_OPK_ATTN_GQA128_Q4_0_DEC_WMMA : (kv_q8_0 ? MF_OPK_ATTN_GQA128_Q8_0_DEC_WMMA : MF_OPK_ATTN_GQA128_F16_DEC_WMMA),
          kv_q4_0 ? "flash_attn_f32_gqa128_q4_0_dec_wmma" : (kv_q8_0 ? "flash_attn_f32_gqa128_q8_0_dec_wmma" : "flash_attn_f32_gqa128_f16_dec_wmma"),
          &dw_lds);
      const uint64_t combine_k = (num_splits > 1U) ? mf_ops_kernel(MF_OPK_ATTN_GQA128_COMBINE, "flash_attn_f32_gqa128_combine", NULL) : 0ULL;
      if (dw_k && (num_splits == 1U || combine_k)) {
        const uint32_t dw_groups = request->n_q * request->n_head_kv;
        uint64_t dst_va = request->out;
        if (num_splits > 1U) {
          static _Thread_local void *dw_split_cpu;
          static _Thread_local uint64_t dw_split_va;
          static _Thread_local size_t dw_split_cap;
          static _Thread_local uint64_t dw_split_gen;
          const uint64_t gen = mf_rdna3_get_device_ops()->generation();
          if (!gen) return false;
          if (dw_split_gen != gen) { dw_split_cpu = NULL; dw_split_va = 0; dw_split_cap = 0; dw_split_gen = gen; }
          const size_t needed = (size_t)request->n_q * request->n_head * num_splits * 132U * sizeof(float);
          if (!dw_split_cpu || dw_split_cap < needed) {
            if (dw_split_cpu) {
              if (!mf_queue_flush()) return false;
              (void)mf_rdna3_get_device_ops()->free(dw_split_cpu, dw_split_cap);
              dw_split_cpu = NULL; dw_split_cap = 0;
            }
            size_t bytes = needed < (256U * 1024U) ? (256U * 1024U) : needed;
            if (mf_rdna3_get_device_ops()->alloc(bytes, &dw_split_cpu, &dw_split_va) != 0) return false;
            dw_split_cap = bytes;
          }
          dst_va = dw_split_va;
        }
        uint64_t mask_ranges_va = 0ULL;
        if (num_splits > 1U || request->n_q <= 16U) {
          if (!mf_attn_get_mask_ranges(request, mask_ranges_cached, &mask_ranges_va)) return false;
        }
        struct {
          uint64_t out, q, k, v, mask, mask_ranges;
          uint32_t dv, n_kv, n_head, n_head_kv, n_q;
          float scale;
          uint32_t q_st_t, q_st_h, kv_st_k, kv_st_g, mask_st_t, out_st_h, out_st_t, num_splits, mask_pass;
        } dw_args = {
          dst_va, request->q, request->k, request->v, request->mask, mask_ranges_va,
          request->dv, request->n_kv, request->n_head, request->n_head_kv, request->n_q,
          request->scale, request->q_st_t, request->q_st_h, request->kv_st_k, request->kv_st_g,
          request->mask_st_t, request->out_st_h, request->out_st_t, num_splits, request->mask_pass
        };
        if (num_splits == 1U) {
          if (!mf_queue_launch(dw_k, &dw_args, sizeof(dw_args), dw_groups * 128U, 1U, 1U, 128U, 1U, 1U, dw_lds)) {
            return false;
          }
          return mf_queue_is_graph_async() || mf_queue_flush();
        }
        struct {
          uint64_t out, split_out;
          uint32_t n_q, n_head, num_splits, out_st_h, out_st_t, out_f16;
        } cargs = {
          request->out, dst_va, request->n_q, request->n_head, num_splits,
          request->out_st_h, request->out_st_t, out_f16 ? 1U : 0U
        };
        const bool graph_async = mf_queue_is_graph_async();
        const uint32_t tail_flags = graph_async ? MF_BACKEND_LAUNCH_AGENT_COHERENCE : 0U;
        if (!mf_queue_enqueue_flags(dw_k, &dw_args, sizeof(dw_args), dw_groups * 128U, num_splits, 1U,
                                    128U, 1U, 1U, dw_lds, MF_BACKEND_LAUNCH_AGENT_COHERENCE)) return false;
        const bool ok = mf_queue_enqueue_flags(combine_k, &cargs, sizeof(cargs),
                                               request->n_q * request->n_head * 32U, 1U, 1U,
                                               32U, 1U, 1U, 0U, tail_flags);
        const bool drained = (!ok || !graph_async) ? mf_queue_flush() : true;
        return ok && drained;
      }
    }
    if (num_splits > 1U) {
      uint32_t split_lds = 0;
      const uint64_t split_k = mf_ops_kernel(
          kv_q4_0 ? MF_OPK_ATTN_GQA128_Q4_0_SPLIT : (kv_q8_0 ? MF_OPK_ATTN_GQA128_Q8_0_SPLIT : MF_OPK_ATTN_GQA128_SPLIT),
          kv_q4_0 ? "flash_attn_f32_gqa128_q4_0_split" : (kv_q8_0 ? "flash_attn_f32_gqa128_q8_0_split" : "flash_attn_f32_gqa128_split"),
          &split_lds);
      const uint64_t combine_k = mf_ops_kernel(MF_OPK_ATTN_GQA128_COMBINE, "flash_attn_f32_gqa128_combine", NULL);
      if (split_k && combine_k) {
        static _Thread_local void *split_cpu;
        static _Thread_local uint64_t split_va;
        static _Thread_local size_t split_cap;
        static _Thread_local uint64_t split_gen;
        const uint64_t gen = mf_rdna3_get_device_ops()->generation();
        if (!gen) return false;
        if (split_gen != gen) { split_cpu = NULL; split_va = 0; split_cap = 0; split_gen = gen; }
        const size_t needed = (size_t)request->n_q * request->n_head * num_splits * 132U * sizeof(float);
        if (!split_cpu || split_cap < needed) {
          if (split_cpu) {
            if (!mf_queue_flush()) return false;
            (void)mf_rdna3_get_device_ops()->free(split_cpu, split_cap);
            split_cpu = NULL; split_cap = 0;
          }
          size_t bytes = needed < (256U * 1024U) ? (256U * 1024U) : needed;
          if (mf_rdna3_get_device_ops()->alloc(bytes, &split_cpu, &split_va) != 0) return false;
          split_cap = bytes;
        }
        uint64_t mask_ranges_va = 0ULL;
        if (!mf_attn_get_mask_ranges(request, mask_ranges_cached, &mask_ranges_va)) return false;
        struct {
          uint64_t split_out, q, k, v, mask, mask_ranges;
          uint32_t dv, n_kv, n_head, n_head_kv, n_q;
          float scale;
          uint32_t q_st_t, q_st_h, kv_st_k, kv_st_g, mask_st_t, num_splits, mask_pass;
        } sargs = {
          split_va, request->q, request->k, request->v, request->mask, mask_ranges_va,
          request->dv, request->n_kv, request->n_head, request->n_head_kv, request->n_q,
          request->scale, request->q_st_t, request->q_st_h, request->kv_st_k, request->kv_st_g,
          request->mask_st_t, num_splits, request->mask_pass
        };
        struct {
          uint64_t out, split_out;
          uint32_t n_q, n_head, num_splits, out_st_h, out_st_t, out_f16;
        } cargs = {
          request->out, split_va, request->n_q, request->n_head, num_splits,
          request->out_st_h, request->out_st_t, out_f16 ? 1U : 0U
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
    uint32_t lds = 0;
    const uint64_t kernel = mf_ops_kernel(
        kv_q4_0 ? MF_OPK_ATTN_GQA128_Q4_0 : (kv_q8_0 ? MF_OPK_ATTN_GQA128_Q8_0 : MF_OPK_ATTN_GQA128),
        kv_q4_0 ? "flash_attn_f32_gqa128_q4_0" : (kv_q8_0 ? "flash_attn_f32_gqa128_q8_0" : "flash_attn_f32_gqa128"),
        &lds);
    if (kernel) {
      if (!mf_queue_launch(kernel, request, sizeof(*request), groups * 256U,
                           1, 1, 256, 1, 1, lds)) return false;
      return mf_queue_is_graph_async() || mf_queue_flush();
    }
    if (kv_quant) return false;
  }
  static int wave8_cached = -1;
  if (wave8_cached < 0) {
    const char *wave8 = getenv("MF_METAFLUX_ATTN_WAVE8");
    wave8_cached = (wave8 && strcmp(wave8, "1") == 0) ? 1 : 0;
  }
  const bool use_wave8 = (request->n_kv <= 2048U && wave8_cached != 0);
  uint32_t lds = 0;
  const uint64_t kernel = mf_ops_kernel(use_wave8 ? MF_OPK_ATTN_WAVE8 : MF_OPK_ATTN_F32,
                                        use_wave8 ? "flash_attn_f32_wave8" : "flash_attn_f32", &lds);
  if (!kernel) return false;
  if (!mf_queue_launch(kernel,request,sizeof(*request),request->n_q*request->n_head*256U,
                       1,1,256,1,1,lds)) return false;
  return mf_queue_is_graph_async() || mf_queue_flush();
}

bool mf_compute_rope(const mf_compute_rope_request *request) {
  return mf_compute_rope_prepared(request,0);
}

static _Thread_local uint64_t g_rope_saved_version;
static _Thread_local mf_compute_rope_request g_rope_saved;
static _Thread_local float *g_rope_table_cpu;
static _Thread_local uint64_t g_rope_table_va;
static _Thread_local size_t g_rope_table_capacity;
static _Thread_local uint64_t g_rope_table_generation;

static bool mf_rope_prepare_table(const mf_compute_rope_request *request, uint64_t version, bool *out_reused) {
  const uint64_t generation = mf_rdna3_get_device_ops()->generation();
  if (!generation) return false;
  if (g_rope_table_generation != generation) {
    g_rope_table_cpu = NULL; g_rope_table_va = 0; g_rope_table_capacity = 0;
    g_rope_table_generation = generation; g_rope_saved_version = 0;
  }
  const size_t needed = (size_t)request->n_tokens * request->n_dims * sizeof(float);
  if (!g_rope_table_cpu || g_rope_table_capacity < needed) {
    g_rope_saved_version = 0;
    if (g_rope_table_cpu) {
      if (!mf_queue_flush()) return false;
      (void)mf_rdna3_get_device_ops()->free(g_rope_table_cpu, g_rope_table_capacity);
      g_rope_table_cpu = NULL; g_rope_table_capacity = 0;
    }
    size_t bytes = needed;
    const size_t minimum = 512U * 128U * sizeof(float);
    if (bytes < minimum) bytes = minimum;
    if (mf_rdna3_get_device_ops()->alloc(bytes, (void **)&g_rope_table_cpu, &g_rope_table_va) != 0) return false;
    g_rope_table_capacity = bytes;
  }
  const uint32_t pairs = request->n_dims / 2U;
  const bool reuse = version && version == g_rope_saved_version && request->positions_va &&
      request->positions_va == g_rope_saved.positions_va && request->n_tokens == g_rope_saved.n_tokens &&
      request->n_dims == g_rope_saved.n_dims && !memcmp(&request->freq_base, &g_rope_saved.freq_base, sizeof(float)) &&
      !memcmp(&request->freq_scale, &g_rope_saved.freq_scale, sizeof(float)) &&
      !memcmp(&request->attn_factor, &g_rope_saved.attn_factor, sizeof(float));
  if (!reuse) g_rope_saved_version = 0;
  if (!reuse && request->positions_va) {
    struct { uint64_t table, positions; uint32_t tokens, dims; float base, scale, factor; uint32_t pad; }
      table_args = {g_rope_table_va, request->positions_va, request->n_tokens, request->n_dims,
        request->freq_base, request->freq_scale, request->attn_factor, 0};
    const uint32_t inter_flags = MF_BACKEND_LAUNCH_AGENT_COHERENCE;
    const uint64_t table_kernel = mf_ops_kernel(MF_OPK_ROPE_TABLE, "rope_table_f32", NULL);
    if (!table_kernel || !mf_queue_enqueue_flags(table_kernel, &table_args, sizeof(table_args),
        ((pairs + 63U) / 64U) * 64U, request->n_tokens, 1, 64, 1, 1, 0, inter_flags)) return false;
    if (version) { g_rope_saved = *request; g_rope_saved_version = version; }
  } else if (!reuse) {
    if (!mf_queue_flush()) return false;
    const float theta_scale = powf(request->freq_base, -2.0f / (float)request->n_dims);
    for (uint32_t token = 0; token < request->n_tokens; ++token) {
      float theta = (float)request->positions[token];
      for (uint32_t j = 0; j < pairs; ++j) {
        const float theta_interp = request->freq_scale * theta;
        g_rope_table_cpu[(size_t)token * request->n_dims + 2U * j] = cosf(theta_interp) * request->attn_factor;
        g_rope_table_cpu[(size_t)token * request->n_dims + 2U * j + 1U] = sinf(theta_interp) * request->attn_factor;
        theta *= theta_scale;
      }
    }
  }
  if (out_reused) *out_reused = reuse;
  return true;
}

bool mf_compute_rope_prepared(const mf_compute_rope_request *request, uint64_t version) {
  if (!request || !request->dst || !request->src || !request->positions ||
      !request->rows || !request->n_dims || request->n_dims%2U || !request->n_tokens ||
      !request->head_dim || request->n_dims>request->head_dim || !request->n_head ||
      !isfinite(request->freq_base) || request->freq_base<=0 ||
      !isfinite(request->freq_scale) || !isfinite(request->attn_factor)) return false;
  const bool graph_async = mf_queue_is_graph_async();
  if (!graph_async && !mf_queue_flush()) return false;
  const uint64_t kernel = mf_ops_kernel(MF_OPK_ROPE_NEOX, "rope_neox_f32", NULL);
  if (!kernel) return false;
  if (!mf_rope_prepare_table(request, version, NULL)) return false;
  const uint32_t pairs = request->n_dims / 2U;
  const uint32_t tail_flags = graph_async ? MF_BACKEND_LAUNCH_AGENT_COHERENCE : 0U;
  bool ok = false;
  if (request->rows == request->n_tokens * request->n_head) {
    const uint64_t kernel3d = mf_ops_kernel(MF_OPK_ROPE_NEOX_3D, "rope_neox_f32_3d", NULL);
    if (kernel3d) {
      struct {
        uint64_t dst, src, table;
        uint32_t n_tokens, n_head, head_dim, n_dims;
      } args3d = {request->dst, request->src, g_rope_table_va,
                  request->n_tokens, request->n_head, request->head_dim, request->n_dims};
      ok = mf_queue_enqueue_flags(kernel3d, &args3d, sizeof(args3d),
                                  ((pairs + 63U) / 64U) * 64U, request->n_head, request->n_tokens,
                                  64, 1, 1, 0, tail_flags);
    }
  }
  if (!ok) {
    struct {
      uint64_t dst, src, table;
      uint32_t rows, n_head, head_dim, n_dims;
    } args = {request->dst, request->src, g_rope_table_va, request->rows, request->n_head, request->head_dim, request->n_dims};
    const uint32_t work = request->rows * pairs;
    ok = mf_queue_enqueue_flags(kernel, &args, sizeof(args), ((work + 255U) / 256U) * 256U, 1, 1, 256, 1, 1, 0, tail_flags);
  }
  const bool drained = (!ok || !graph_async) ? mf_queue_flush() : true;
  if (!ok || !drained) { g_rope_saved_version = 0; return false; }
  return true;
}

bool mf_compute_rope_kv(const mf_compute_rope_kv_request *req) {
  if (!req || !req->kv_dst || !req->kv_indices || !req->kv_dst_rows) return false;
  const mf_compute_rope_request *request = &req->rope;
  const bool kv_q8_0 = (req->flags & 2U) != 0U;
  const bool kv_q4_0 = (req->flags & 4U) != 0U;
  const bool kv_quant = kv_q8_0 || kv_q4_0;
  if (kv_q8_0 && kv_q4_0) return false;
  const uint64_t min_kv_stride = kv_q4_0
      ? ((uint64_t)request->n_head * (uint64_t)(request->head_dim / 32U) * 18ULL)
      : (kv_q8_0
          ? ((uint64_t)request->n_head * (uint64_t)(request->head_dim / 32U) * 34ULL)
          : ((uint64_t)request->n_head * (uint64_t)request->head_dim * 2ULL));
  if (req->kv_dst_stride < min_kv_stride) return false;
  if (!request->src || !request->positions || !request->rows || !request->n_dims ||
      request->n_dims % 2U || (kv_quant && (request->n_dims % 64U) != 0U) ||
      !request->n_tokens || !request->head_dim ||
      request->n_dims != request->head_dim || !request->n_head ||
      request->rows != request->n_tokens * request->n_head ||
      !isfinite(request->freq_base) || request->freq_base <= 0 ||
      !isfinite(request->freq_scale) || !isfinite(request->attn_factor)) return false;
  const bool graph_async = mf_queue_is_graph_async();
  if (!graph_async && !mf_queue_flush()) return false;
  const uint64_t kernel = mf_ops_kernel(
      kv_q4_0 ? MF_OPK_ROPE_NEOX_KV_Q4_0 : (kv_q8_0 ? MF_OPK_ROPE_NEOX_KV_Q8_0 : MF_OPK_ROPE_NEOX_KV_F16),
      kv_q4_0 ? "rope_neox_f32_to_kv_q4_0" : (kv_q8_0 ? "rope_neox_f32_to_kv_q8_0" : "rope_neox_f32_to_kv_f16"),
      NULL);
  if (!kernel) return false;
  bool reused = false;
  if (!mf_rope_prepare_table(request, req->input_version, &reused)) return false;
  const uint32_t pairs = request->n_dims / 2U;
  const uint32_t nb_flag = (graph_async && reused && (req->flags & 1U)) ? MF_BACKEND_LAUNCH_NO_BARRIER : 0U;
  const uint32_t tail_flags = (graph_async ? MF_BACKEND_LAUNCH_AGENT_COHERENCE : 0U) | nb_flag;
  struct {
    uint64_t dst_kv, src, table, indices;
    uint32_t n_tokens, n_head, head_dim, n_dims, dst_rows, pad;
    uint64_t dst_stride;
  } args = {
    req->kv_dst, request->src, g_rope_table_va, req->kv_indices,
    request->n_tokens, request->n_head, request->head_dim, request->n_dims,
    req->kv_dst_rows, 0U, req->kv_dst_stride
  };
  const uint16_t local_x = kv_quant ? 32U : 64U;
  const uint32_t grid_x = kv_quant ? pairs : (((pairs + 63U) / 64U) * 64U);
  const bool ok = mf_queue_enqueue_flags(kernel, &args, sizeof(args),
                                         grid_x, request->n_head, request->n_tokens,
                                         local_x, 1, 1, 0, tail_flags);
  const bool drained = (!ok || !graph_async) ? mf_queue_flush() : true;
  if (!ok || !drained) { g_rope_saved_version = 0; return false; }
  return true;
}

bool mf_compute_kv_rows(const mf_compute_kv_rows_request *r) {
  if (!r || !r->dst || !r->src || !r->indices || !r->columns || !r->rows ||
      !r->dst_rows || r->rows>(UINT32_MAX-255U)/r->columns ||
      r->src_stride<(uint64_t)r->columns*4) return false;
  const bool kv_q8_0 = (r->pad & 2U) != 0U;
  const bool kv_q4_0 = (r->pad & 4U) != 0U;
  const bool dst_f32 = (r->pad & 8U) != 0U;
  const bool idx_i32 = (r->pad & 16U) != 0U;
  const bool kv_quant = kv_q8_0 || kv_q4_0;
  if ((kv_q8_0 && kv_q4_0) || (dst_f32 && kv_quant)) return false;
  const uint64_t min_dst_stride = dst_f32
      ? ((uint64_t)r->columns * 4ULL)
      : (kv_q4_0
          ? ((uint64_t)(r->columns / 32U) * 18ULL)
          : (kv_q8_0
              ? ((uint64_t)(r->columns / 32U) * 34ULL)
              : ((uint64_t)r->columns * 2ULL)));
  if (r->dst_stride < min_dst_stride || (kv_quant && (r->columns & 31U) != 0U)) return false;
  const bool graph_async = mf_queue_is_graph_async();
  const bool no_barrier = graph_async && ((r->pad & 1U) != 0U);
  const uint32_t flags = (graph_async ? MF_BACKEND_LAUNCH_AGENT_COHERENCE : 0U) |
                         (no_barrier ? MF_BACKEND_LAUNCH_NO_BARRIER : 0U);
  if (dst_f32) {
    const uint64_t kf = mf_ops_kernel(
        idx_i32 ? MF_OPK_SET_ROWS_F32_I32 : MF_OPK_SET_ROWS_F32_I64,
        idx_i32 ? "set_rows_f32_i32" : "set_rows_f32_i64", NULL);
    if (!kf) return false;
    const uint32_t gx = ((r->columns + 255U) / 256U) * 256U;
    if (no_barrier) {
      return mf_queue_enqueue_flags(kf, r, sizeof(*r), gx, r->rows, 1U, 256U, 1U, 1U, 0U, flags);
    }
    return mf_queue_launch(kf, r, sizeof(*r), gx, r->rows, 1U, 256U, 1U, 1U, 0U);
  }
  if (idx_i32) return false;
  if (kv_quant) {
    const uint64_t kq = mf_ops_kernel(
        kv_q4_0 ? MF_OPK_KV_ROWS_Q4_0 : MF_OPK_KV_ROWS_Q8_0,
        kv_q4_0 ? "kv_set_rows_f32_q4_0" : "kv_set_rows_f32_q8_0", NULL);
    if (!kq) return false;
    const uint32_t blocks = r->columns >> 5;
    const uint32_t gx = ((blocks + 7U) / 8U) * 256U;
    if (no_barrier) {
      return mf_queue_enqueue_flags(kq, r, sizeof(*r), gx, r->rows, 1U, 256U, 1U, 1U, 0U, flags);
    }
    return mf_queue_launch(kq, r, sizeof(*r), gx, r->rows, 1U, 256U, 1U, 1U, 0U);
  }
  if ((r->columns & 3U) == 0U &&
      ((r->src | r->src_stride) & 15ULL) == 0ULL &&
      ((r->dst | r->dst_stride) & 7ULL) == 0ULL) {
    const uint64_t v4=mf_ops_kernel(MF_OPK_KV_ROWS_V4,"kv_set_rows_f32_f16_v4",NULL);
    if (v4) {
      const uint32_t cols4=r->columns>>2;
      if (no_barrier) {
        return mf_queue_enqueue_flags(v4,r,sizeof(*r),((cols4+255U)/256U)*256U,r->rows,1,256,1,1,0,flags);
      }
      return mf_queue_launch(v4,r,sizeof(*r),((cols4+255U)/256U)*256U,r->rows,1,256,1,1,0);
    }
  }
  const uint64_t kernel=mf_ops_kernel(MF_OPK_KV_ROWS,"kv_set_rows_f32_f16",NULL);
  if (!kernel) return false;
  if (no_barrier) {
    return mf_queue_enqueue_flags(kernel,r,sizeof(*r),((r->columns*r->rows+255U)/256U)*256U,1,1,256,1,1,0,flags);
  }
  return mf_queue_launch(kernel,r,sizeof(*r),
    ((r->columns*r->rows+255U)/256U)*256U,1,1,256,1,1,0);
}

bool mf_compute_get_rows(const mf_compute_get_rows_request *r) {
  if (!r || !r->dst || !r->src || !r->indices || !r->columns || !r->rows ||
      !r->src_rows || r->rows > (UINT32_MAX - 255U) / r->columns ||
      r->dst_stride < (uint64_t)r->columns * 4U) {
    return false;
  }
  const uint32_t src_fmt = (r->flags >> 1U) & 7U;
  uint64_t min_src_stride = (uint64_t)r->columns * 4ULL;
  if (src_fmt == 1U) {
    min_src_stride = (uint64_t)r->columns * 2ULL;
  } else if (src_fmt == 2U) {
    if ((r->columns & 31U) != 0U) return false;
    min_src_stride = (uint64_t)(r->columns / 32U) * 34ULL;
  } else if (src_fmt == 3U) {
    if ((r->columns & 31U) != 0U) return false;
    min_src_stride = (uint64_t)(r->columns / 32U) * 18ULL;
  } else if (src_fmt == 4U) {
    if ((r->columns & 255U) != 0U) return false;
    min_src_stride = (uint64_t)(r->columns / 256U) * 144ULL;
  } else if (src_fmt == 5U) {
    if ((r->columns & 255U) != 0U) return false;
    min_src_stride = (uint64_t)(r->columns / 256U) * 210ULL;
  } else if (src_fmt != 0U) {
    return false;
  }
  if (r->src_stride < min_src_stride) return false;
  struct {
    uint64_t dst, src, indices;
    uint32_t columns, rows, src_rows, pad;
    uint64_t src_stride, dst_stride;
  } args = {
    r->dst, r->src, r->indices,
    r->columns, r->rows, r->src_rows, 0U,
    r->src_stride, r->dst_stride
  };
  const bool graph_async = mf_queue_is_graph_async();
  const bool no_barrier = graph_async && ((r->flags & 1U) != 0U);
  const uint32_t flags = (graph_async ? MF_BACKEND_LAUNCH_AGENT_COHERENCE : 0U) |
                         (no_barrier ? MF_BACKEND_LAUNCH_NO_BARRIER : 0U);
  if (src_fmt != 0U) {
    static const unsigned slots[6] = {
      MF_OPK_GET_ROWS, MF_OPK_GET_ROWS_F16, MF_OPK_GET_ROWS_Q8_0,
      MF_OPK_GET_ROWS_Q4_0, MF_OPK_GET_ROWS_Q4_K, MF_OPK_GET_ROWS_Q6_K
    };
    static const char *const names[6] = {
      "get_rows_f32_i32", "get_rows_f16_i32", "get_rows_q8_0_i32",
      "get_rows_q4_0_i32", "get_rows_q4_k_i32", "get_rows_q6_k_i32"
    };
    const uint64_t kq = mf_ops_kernel(slots[src_fmt], names[src_fmt], NULL);
    if (!kq) return false;
    const uint32_t gx = ((r->columns + 255U) / 256U) * 256U;
    if (no_barrier) {
      return mf_queue_enqueue_flags(kq, &args, sizeof(args), gx, r->rows, 1U, 256U, 1U, 1U, 0U, flags);
    }
    return mf_queue_launch(kq, &args, sizeof(args), gx, r->rows, 1U, 256U, 1U, 1U, 0U);
  }
  if ((r->columns & 3U) == 0U &&
      ((r->src | r->src_stride) & 15ULL) == 0ULL &&
      ((r->dst | r->dst_stride) & 15ULL) == 0ULL) {
    const uint64_t v4 = mf_ops_kernel(MF_OPK_GET_ROWS_V4, "get_rows_f32_i32_v4", NULL);
    if (v4) {
      const uint32_t cols4 = r->columns >> 2;
      if (no_barrier) {
        return mf_queue_enqueue_flags(v4, &args, sizeof(args), ((cols4 + 255U) / 256U) * 256U,
                                      r->rows, 1, 256, 1, 1, 0, flags);
      }
      return mf_queue_launch(v4, &args, sizeof(args), ((cols4 + 255U) / 256U) * 256U,
                             r->rows, 1, 256, 1, 1, 0);
    }
  }
  const uint64_t kernel = mf_ops_kernel(MF_OPK_GET_ROWS, "get_rows_f32_i32", NULL);
  if (!kernel) return false;
  if (no_barrier) {
    return mf_queue_enqueue_flags(kernel, &args, sizeof(args),
                                  ((r->columns * r->rows + 255U) / 256U) * 256U, 1, 1, 256, 1, 1, 0, flags);
  }
  return mf_queue_launch(kernel, &args, sizeof(args),
                         ((r->columns * r->rows + 255U) / 256U) * 256U, 1, 1, 256, 1, 1, 0);
}

bool mf_compute_dense_f32_matmul(const mf_compute_dense_f32_matmul_request *r) {
  if (!r || !r->c || !r->a || !r->b || !r->m || !r->n || !r->k ||
      r->k > 256U || (r->k & 3U) != 0U || r->n > 256U) {
    return false;
  }
  const bool use_m4 = (r->m > 16U);
  uint32_t lds = 0U;
  const uint64_t kernel = mf_ops_kernel(
      use_m4 ? MF_OPK_GEMM_F32_SMALL_M4 : MF_OPK_GEMM_F32_SMALL,
      use_m4 ? "gemm_f32_small_m4" : "gemm_f32_small", &lds);
  if (!kernel) return false;
  const uint32_t gx = ((r->n + 31U) / 32U) * 256U;
  const uint32_t gy = use_m4 ? ((r->m + 3U) / 4U) : r->m;
  return mf_queue_launch(kernel, r, sizeof(*r), gx, gy, 1U, 256U, 1U, 1U, lds);
}

bool mf_compute_argmax(const mf_compute_argmax_request *r) {
  if (!r || !r->dst || !r->src || !r->cols || !r->rows ||
      r->src_stride < (uint64_t)r->cols * 4ULL || (r->src_stride & 3ULL) != 0ULL) {
    return false;
  }
  uint32_t lds = 0U;
  const uint64_t kernel = mf_ops_kernel(MF_OPK_ARGMAX_F32, "argmax_f32", &lds);
  if (!kernel) return false;
  return mf_queue_launch(kernel, r, sizeof(*r), 256U, r->rows, 1U, 256U, 1U, 1U, lds);
}

bool mf_compute_fill(const mf_compute_fill_request *r) {
  if (!r || !r->dst || !r->n) return false;
  const uint64_t kernel = mf_ops_kernel(MF_OPK_FILL_F32, "fill_f32", NULL);
  if (!kernel) return false;
  const uint32_t work = (r->n + 3U) / 4U;
  const uint32_t gx = ((work + 255U) / 256U) * 256U;
  const bool graph_async = mf_queue_is_graph_async();
  const bool no_barrier = graph_async && ((r->flags & 1U) != 0U);
  if (no_barrier) {
    const uint32_t flags = MF_BACKEND_LAUNCH_AGENT_COHERENCE | MF_BACKEND_LAUNCH_NO_BARRIER;
    return mf_queue_enqueue_flags(kernel, r, sizeof(*r), gx, 1U, 1U, 256U, 1U, 1U, 0U, flags);
  }
  return mf_queue_launch(kernel, r, sizeof(*r), gx, 1U, 1U, 256U, 1U, 1U, 0U);
}

bool mf_compute_pad(const mf_compute_pad_request *r) {
  if (!r || !r->dst || !r->src || !r->dst_ne0 || !r->dst_ne1 || !r->src_ne0 || !r->src_ne1 ||
      r->lp0 + r->src_ne0 > r->dst_ne0 || r->lp1 + r->src_ne1 > r->dst_ne1 ||
      r->src_stride < (uint64_t)r->src_ne0 * 4ULL || r->dst_stride < (uint64_t)r->dst_ne0 * 4ULL) {
    return false;
  }
  const uint64_t kernel = mf_ops_kernel(MF_OPK_PAD_F32_2D, "pad_f32_2d", NULL);
  if (!kernel) return false;
  const uint32_t work = (r->dst_ne0 + 3U) / 4U;
  const uint32_t gx = ((work + 255U) / 256U) * 256U;
  return mf_queue_launch(kernel, r, sizeof(*r), gx, r->dst_ne1, 1U, 256U, 1U, 1U, 0U);
}

bool mf_compute_top_k(const mf_compute_top_k_request *r) {
  if (!r || !r->src || !r->cols || !r->rows ||
      !r->k || r->k > 256U || r->k > r->cols) {
    return false;
  }
  if ((r->flags & 2U) != 0U) {
    uint32_t lds = 0U;
    const uint64_t kernel = mf_ops_kernel(MF_OPK_TOP_K_F32_BATCH, "top_k_f32_batch", &lds);
    if (!kernel) return false;
    struct {
      uint64_t items;
      uint32_t cols, rows, k, flags;
    } bargs = { r->src, r->cols, r->rows, r->k, r->flags };
    /* Descriptor table is host-written during graph construction; acquire SYSTEM coherence. */
    const bool graph_async = mf_queue_is_graph_async();
    if (graph_async) {
      return mf_queue_enqueue_flags(kernel, &bargs, sizeof(bargs), 256U, r->rows, 1U, 256U, 1U, 1U, lds, 0U);
    }
    return mf_queue_launch(kernel, &bargs, sizeof(bargs), 256U, r->rows, 1U, 256U, 1U, 1U, lds);
  }
  if (!r->dst_idx || r->n_bias > 64U ||
      (r->n_bias > 0U && (!r->bias_vals || !r->bias_idxs)) ||
      r->src_stride < (uint64_t)r->cols * 4ULL || (r->src_stride & 3ULL) != 0ULL ||
      r->dst_idx_stride < (uint64_t)r->k * 4ULL ||
      (r->dst_vals != 0ULL && r->dst_vals_stride < (uint64_t)r->k * 4ULL)) {
    return false;
  }
  uint32_t lds = 0U;
  const uint64_t kernel = mf_ops_kernel(MF_OPK_TOP_K_F32, "top_k_f32", &lds);
  if (!kernel) return false;
  const bool graph_async = mf_queue_is_graph_async();
  const bool no_barrier = graph_async && ((r->flags & 1U) != 0U);
  if (no_barrier) {
    const uint32_t flags = MF_BACKEND_LAUNCH_AGENT_COHERENCE | MF_BACKEND_LAUNCH_NO_BARRIER;
    return mf_queue_enqueue_flags(kernel, r, sizeof(*r), 256U, r->rows, 1U, 256U, 1U, 1U, lds, flags);
  }
  return mf_queue_launch(kernel, r, sizeof(*r), 256U, r->rows, 1U, 256U, 1U, 1U, lds);
}

bool mf_compute_argsort(const mf_compute_argsort_request *r) {
  if (!r || !r->dst_idx || !r->src || !r->cols || r->cols > 2048U || !r->rows ||
      r->order > 1U ||
      r->src_stride < (uint64_t)r->cols * 4ULL || (r->src_stride & 3ULL) != 0ULL ||
      r->dst_stride < (uint64_t)r->cols * 4ULL || (r->dst_stride & 3ULL) != 0ULL) {
    return false;
  }
  uint32_t lds = 0U;
  const uint64_t kernel = mf_ops_kernel(MF_OPK_ARGSORT_F32, "argsort_f32", &lds);
  if (!kernel) return false;
  const bool graph_async = mf_queue_is_graph_async();
  const bool no_barrier = graph_async && ((r->flags & 1U) != 0U);
  if (no_barrier) {
    const uint32_t flags = MF_BACKEND_LAUNCH_AGENT_COHERENCE | MF_BACKEND_LAUNCH_NO_BARRIER;
    return mf_queue_enqueue_flags(kernel, r, sizeof(*r), 256U, r->rows, 1U, 256U, 1U, 1U, lds, flags);
  }
  return mf_queue_launch(kernel, r, sizeof(*r), 256U, r->rows, 1U, 256U, 1U, 1U, lds);
}

bool mf_compute_sample_fixed_f32(uint64_t out_tokens, uint64_t out_logprobs, uint64_t probs,
                                 uint64_t seeds, uint64_t positions, uint64_t probs_stride,
                                 uint32_t vocab, uint32_t rows, uint32_t stream_kind) {
  if (!out_tokens || !probs || !seeds || !positions || !vocab || !rows ||
      probs_stride < (uint64_t)vocab * 4ULL) {
    return false;
  }
  uint32_t lds = 0U;
  const uint64_t kernel = mf_ops_kernel(MF_OPK_SAMPLE_FIXED_F32, "sample_fixed_f32", &lds);
  if (!kernel) return false;
  struct {
    uint64_t out_tokens, out_logprobs, probs, seeds, positions, probs_stride;
    uint32_t vocab, rows, stream_kind, pad;
  } args = { out_tokens, out_logprobs, probs, seeds, positions, probs_stride,
             vocab, rows, stream_kind, 0U };
  return mf_queue_launch(kernel, &args, sizeof(args), 256U, rows, 1U, 256U, 1U, 1U, lds);
}

bool mf_compute_rejection_sample_f32(uint64_t out_tokens, uint64_t out_accepted,
                                     uint64_t target_probs, uint64_t draft_probs,
                                     uint64_t draft_tokens, uint64_t seeds, uint64_t positions,
                                     uint64_t probs_stride, uint32_t vocab, uint32_t rows) {
  if (!out_tokens || !target_probs || !draft_probs || !draft_tokens || !seeds || !positions ||
      !vocab || !rows || probs_stride < (uint64_t)vocab * 4ULL) {
    return false;
  }
  uint32_t lds = 0U;
  const uint64_t kernel =
      mf_ops_kernel(MF_OPK_REJECTION_SAMPLE_F32, "rejection_sample_f32", &lds);
  if (!kernel) return false;
  struct {
    uint64_t out_tokens, out_accepted, target_probs, draft_probs, draft_tokens, seeds, positions,
        probs_stride;
    uint32_t vocab, rows;
  } args = { out_tokens, out_accepted, target_probs, draft_probs, draft_tokens, seeds, positions,
             probs_stride, vocab, rows };
  return mf_queue_launch(kernel, &args, sizeof(args), 256U, rows, 1U, 256U, 1U, 1U, lds);
}
