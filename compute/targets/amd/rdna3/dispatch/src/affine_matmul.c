#include "metaflux/compute/amd/rdna3/dispatch.h"
#include "kfd_driver_bridge.h"
#include "metaflux_queue.h"
#include <stdlib.h>
#include <string.h>

void mf_compute_release_affine(mf_compute_affine_weight *w) {
    if (!w) return;
    if (w->generation==mf_kfd_bridge_generation()) {
        if (w->packed_host) mf_kfd_bridge_free(w->packed_host,w->packed_bytes);
        if (w->scales_host) mf_kfd_bridge_free(w->scales_host,w->group_bytes);
        if (w->offsets_host) mf_kfd_bridge_free(w->offsets_host,w->group_bytes);
    }
    memset(w,0,sizeof(*w));
}

bool mf_compute_pack_affine(const void *src,size_t stride,uint32_t k,uint32_t n,
        bool offsets,mf_compute_decode_affine_row decode,mf_compute_affine_weight *w) {
    if (!src || !w || !decode || !k || k%256 || !n || n%4 || n>262144) return false;
    memset(w,0,sizeof(*w));
    w->generation=mf_kfd_bridge_generation();
    if (!w->generation) return false;
    w->k=k; w->n=n; w->packed_bytes=(size_t)k*n; w->group_bytes=(size_t)(k/16)*n*sizeof(float);
    if (mf_kfd_bridge_alloc(w->packed_bytes,&w->packed_host,&w->packed_va) ||
        mf_kfd_bridge_alloc(w->group_bytes,&w->scales_host,&w->scales_va) ||
        (offsets && mf_kfd_bridge_alloc(w->group_bytes,&w->offsets_host,&w->offsets_va))) {
        mf_compute_release_affine(w); return false;
    }
    int8_t *q=malloc(k);
    float *sc=malloc((size_t)(k/16)*sizeof(float)),*off=calloc(k/16,sizeof(float));
    bool ok=q && sc && off;
    for (uint32_t c=0;ok && c<n;++c) {
        ok=decode((const char *)src+(size_t)c*stride,q,sc,off,k);
        if (!ok) break;
        for (uint32_t i=0;i<k;i+=4) {
            uint32_t word=0;
            for (unsigned j=0;j<4;++j) word|=(uint32_t)(uint8_t)q[i+j]<<(8*j);
            ((uint32_t *)w->packed_host)[(size_t)(i/4)*n+c]=word;
        }
        for (uint32_t g=0;g<k/16;++g) {
            ((float *)w->scales_host)[(size_t)g*n+c]=sc[g];
            if (offsets) ((float *)w->offsets_host)[(size_t)g*n+c]=off[g];
        }
    }
    free(q);free(sc);free(off);
    if (!ok) mf_compute_release_affine(w);
    return ok;
}

bool mf_compute_pack_affine_u4(const void *src,size_t stride,uint32_t k,uint32_t n,
        bool offsets,mf_compute_decode_affine_row decode,mf_compute_affine_weight *w) {
    if (!src || !w || !decode || !k || k%256 || !n || n%4 || n>262144) return false;
    memset(w,0,sizeof(*w));
    w->generation=mf_kfd_bridge_generation();
    if (!w->generation) return false;
    w->k=k; w->n=n; w->packed_bytes=(size_t)(k/8)*n*sizeof(uint32_t);
    w->group_bytes=(size_t)(k/32)*n*sizeof(float);
    if (mf_kfd_bridge_alloc(w->packed_bytes,&w->packed_host,&w->packed_va) ||
        mf_kfd_bridge_alloc(w->group_bytes,&w->scales_host,&w->scales_va) ||
        (offsets && mf_kfd_bridge_alloc(w->group_bytes,&w->offsets_host,&w->offsets_va))) {
        mf_compute_release_affine(w); return false;
    }
    int8_t *q=malloc(k);
    float *sc=malloc((size_t)(k/16)*sizeof(float)),*off=calloc(k/16,sizeof(float));
    bool ok=q && sc && off;
    for (uint32_t c=0;ok && c<n;++c) {
        ok=decode((const char *)src+(size_t)c*stride,q,sc,off,k);
        if (!ok) break;
        for (uint32_t i=0;i<k;i+=8) {
            uint32_t word=0;
            for (unsigned j=0;j<8;++j) {
                if (q[i+j]<0 || q[i+j]>15) { ok=false; break; }
                word|=(uint32_t)(uint8_t)q[i+j]<<(4*j);
            }
            if (!ok) break;
            ((uint32_t *)w->packed_host)[(size_t)(i/8)*n+c]=word;
        }
        for (uint32_t g=0;ok && g<k/32;++g) {
            if (sc[g*2]!=sc[g*2+1] || (offsets && off[g*2]!=off[g*2+1])) { ok=false; break; }
            ((float *)w->scales_host)[(size_t)g*n+c]=sc[g*2];
            if (offsets) ((float *)w->offsets_host)[(size_t)g*n+c]=off[g*2];
        }
    }
    free(q);free(sc);free(off);
    if (!ok) mf_compute_release_affine(w);
    return ok;
}

bool mf_compute_pack_affine_i6(const void *src,size_t stride,uint32_t k,uint32_t n,
        mf_compute_decode_affine_row decode,mf_compute_affine_weight *w) {
    if (!src || !w || !decode || !k || k%256 || !n || n%4 || n>262144) return false;
    memset(w,0,sizeof(*w));
    w->generation=mf_kfd_bridge_generation();
    if (!w->generation) return false;
    w->k=k; w->n=n; w->packed_bytes=(size_t)(k/16)*3U*n*sizeof(uint32_t);
    w->group_bytes=(size_t)(k/16)*n*sizeof(float);
    if (mf_kfd_bridge_alloc(w->packed_bytes,&w->packed_host,&w->packed_va) ||
        mf_kfd_bridge_alloc(w->group_bytes,&w->scales_host,&w->scales_va)) {
        mf_compute_release_affine(w); return false;
    }
    int8_t *q=malloc(k);
    float *sc=malloc((size_t)(k/16)*sizeof(float)),*off=calloc(k/16,sizeof(float));
    bool ok=q && sc && off;
    for (uint32_t c=0;ok && c<n;++c) {
        ok=decode((const char *)src+(size_t)c*stride,q,sc,off,k);
        if (!ok) break;
        for (uint32_t g=0;ok && g<k/16;++g) {
            uint32_t w0=0,w1=0,w2=0;
            for (unsigned j=0;j<16;++j) {
                const int v=(int)q[g*16+j]+32;
                if (v<0 || v>63) { ok=false; break; }
                const uint32_t u=(uint32_t)v;
                if (j<8) w0|=(u&15U)<<(4*j);
                else w1|=(u&15U)<<(4*(j-8));
                w2|=((u>>4)&3U)<<(2*j);
            }
            if (!ok) break;
            ((uint32_t *)w->packed_host)[(size_t)(g*3U+0U)*n+c]=w0;
            ((uint32_t *)w->packed_host)[(size_t)(g*3U+1U)*n+c]=w1;
            ((uint32_t *)w->packed_host)[(size_t)(g*3U+2U)*n+c]=w2;
            ((float *)w->scales_host)[(size_t)g*n+c]=sc[g];
        }
    }
    free(q);free(sc);free(off);
    if (!ok) mf_compute_release_affine(w);
    return ok;
}

/* Scratch belongs to execution. No live view survives its generation. */
static _Thread_local uint64_t generation,partial_va,output_va;
static _Thread_local void *partial_host,*output_host;
static _Thread_local size_t partial_capacity,output_capacity;
static bool reserve(void **host,uint64_t *va,size_t *capacity,size_t bytes) {
    if (*host && *capacity>=bytes) return true;
    if (*host) { if (!mf_queue_flush()) return false; mf_kfd_bridge_free(*host,*capacity); *host=NULL; *capacity=0; }
    if (mf_kfd_bridge_alloc(bytes,host,va)) return false;
    *capacity=bytes;return true;
}
mf_backend_status_v1 mf_compute_affine_gemm(mf_compute_context *ctx,const mf_gemm_descriptor_t *d) {
    if (!ctx || !d || !d->m || !d->n || !d->k ||
        !d->a.device_address || !d->b.device_address || !d->d.device_address ||
        !d->quant_scale_address) return MF_BACKEND_INVALID_ARGUMENT;
    const bool is_i8 = d->quant_flags==MF_GEMM_QUANT_I8_AFFINE_GROUP16 && d->quant_group_size==16;
    const bool is_u4 = d->quant_flags==MF_GEMM_QUANT_U4_AFFINE_GROUP32 && d->quant_group_size==32;
    const bool is_i6 = d->quant_flags==MF_GEMM_QUANT_I6_AFFINE_GROUP16 && d->quant_group_size==16 && !d->quant_zero_address;
    if (d->schema_version!=1 || d->algorithm_hint!=MF_GEMM_ALGO_DEFAULT ||
        !(is_i8 || is_u4 || is_i6) ||
        d->alpha!=1 || d->beta!=0 || d->trans_a || d->trans_b || d->epilogue_op_id ||
        d->epilogue_aux_address || d->c.device_address || d->reserved ||
        d->m>4096 || d->n>262144 || d->k>65536 || d->k%256 || d->n%4 ||
        d->a.dtype!=MF_OPERATOR_DTYPE_F32 || d->b.dtype!=MF_OPERATOR_DTYPE_I8 ||
        d->d.dtype!=MF_OPERATOR_DTYPE_F32) return MF_BACKEND_UNSUPPORTED;
    const mf_tensor_view_t *views[]={&d->a,&d->b,&d->d};
    for (unsigned i=0;i<3;++i) {
        if (views[i]->rank!=2 || views[i]->layout!=MF_OPERATOR_LAYOUT_ROW_MAJOR) return MF_BACKEND_UNSUPPORTED;
        for (unsigned j=0;j<4;++j) if (views[i]->strides[j]) return MF_BACKEND_UNSUPPORTED;
    }
    if (d->a.shape[0]!=d->m || d->a.shape[1]!=d->k || d->b.shape[0]!=d->k ||
        d->b.shape[1]!=d->n || d->d.shape[0]!=d->m || d->d.shape[1]!=d->n)
        return MF_BACKEND_INVALID_ARGUMENT;
    const uint32_t m=(uint32_t)d->m,n=(uint32_t)d->n,k=(uint32_t)d->k;
    const size_t weight_bytes = is_u4 ? (size_t)(k/8)*n*4U : (is_i6 ? (size_t)(k/16)*3U*n*4U : (size_t)k*n);
    const size_t group_bytes = (size_t)(k/(is_u4 ? 32U : 16U))*n*4U;
    void *destination=NULL,*checked=NULL;
    if (mf_kfd_bridge_resolve_host(ctx->generation,d->d.device_address,(size_t)m*n*4,&destination) ||
        mf_kfd_bridge_resolve_host(ctx->generation,d->a.device_address,(size_t)m*k*4,&checked) ||
        mf_kfd_bridge_resolve_host(ctx->generation,d->b.device_address,weight_bytes,&checked) ||
        mf_kfd_bridge_resolve_host(ctx->generation,d->quant_scale_address,group_bytes,&checked) ||
        (d->quant_zero_address && mf_kfd_bridge_resolve_host(ctx->generation,d->quant_zero_address,group_bytes,&checked)))
        return MF_BACKEND_INVALID_ARGUMENT;
    const bool graph_async = mf_queue_is_graph_async();
    if (!graph_async && !mf_queue_flush()) return MF_BACKEND_INTERNAL_ERROR;
    if (generation!=ctx->generation) {
        generation=ctx->generation; partial_host=output_host=NULL;
        partial_capacity=output_capacity=0; partial_va=output_va=0;
    }
    uint32_t row_groups = 1U;
    uint32_t col_step = 4U;
    const char *name = NULL;
    if (is_u4) {
        static const char *const u4_kernels[8] = {
            "gemm_affine_u4_f32_m1", "gemm_affine_u4_f32_m2",
            "gemm_affine_u4_f32_m3", "gemm_affine_u4_f32_m4",
            "gemm_affine_u4_f32_m5", "gemm_affine_u4_f32_m6",
            "gemm_affine_u4_f32_m7", "gemm_affine_u4_f32_m8"
        };
        if (m <= 8U) { row_groups = 1U; name = u4_kernels[m - 1U]; }
        else { row_groups = (m + 15U) / 16U; name = "gemm_affine_u4_f32_m16"; }
    } else if (is_i6) {
        static const char *const i6_kernels[8] = {
            "gemm_affine_i6_f32_m1", "gemm_affine_i6_f32_m2",
            "gemm_affine_i6_f32_m3", "gemm_affine_i6_f32_m4",
            "gemm_affine_i6_f32_m5", "gemm_affine_i6_f32_m6",
            "gemm_affine_i6_f32_m7", "gemm_affine_i6_f32_m8"
        };
        if (m <= 8U) { row_groups = 1U; name = i6_kernels[m - 1U]; }
        else { row_groups = (m + 15U) / 16U; name = "gemm_affine_i6_f32_m16"; }
    } else {
        /* The measured output projection uses scale-only weights and full eight-row tiles. */
        const bool rows8 = (m == 8 || m == 16) && n == 152064 && k == 3584 && !d->quant_zero_address;
        /* Within each K partition, one row group can share decoded weights across
         * every live row. The reducer still consumes [row][split][column]. */
        const bool tail = m >= 5 && m <= 8 &&
            (n < 8192U || n < 32768U || (m < 8 && !d->quant_zero_address));
        row_groups = tail ? 1 : (rows8 ? m / 8 : (m + 3) / 4);
        name = m == 1 ? "gemm_affine_i8_f32" : "gemm_affine_i8_f32_m4";
        if (tail) {
            static const char *const kernels[] = {
                "gemm_affine_i8_f32_m5", "gemm_affine_i8_f32_m6",
                "gemm_affine_i8_f32_m7", "gemm_affine_i8_f32_m8"
            };
            name = kernels[m - 5];
        } else if (rows8) name = "gemm_affine_i8_f32_m8";
    }
    const uint32_t col_groups = (n / col_step + 255U) / 256U;
    uint32_t split = n < 8192U ? 8U : (n < 32768U ? 4U : 1U);
    if (m >= 16U && col_groups * row_groups >= 48U) {
        split = 1U;
    } else if (m >= 8U && col_groups * row_groups >= 24U && split > 2U) {
        split = 2U;
    }
    static int direct_cached = -1;
    if (direct_cached < 0) {
        const char *direct_env = getenv("MF_METAFLUX_DIRECT_OUT");
        direct_cached = (!direct_env || strcmp(direct_env, "0") != 0) ? 1 : 0;
    }
    const bool direct_out = (direct_cached != 0) &&
                            d->d.device_address != d->a.device_address;
    const uint32_t inter_flags = MF_BACKEND_LAUNCH_AGENT_COHERENCE;
    static _Thread_local uint64_t kcache_gen;
    static _Thread_local struct { const char *name; uint64_t obj; uint32_t lds; } kcache[32];
    static _Thread_local uint32_t kcache_count;
    static _Thread_local uint64_t reduce_cached;
    if (kcache_gen != ctx->generation) {
        kcache_gen = ctx->generation;
        kcache_count = 0;
        reduce_cached = 0;
    }
    uint64_t kernel = 0;
    uint32_t kernel_lds = 0;
    for (uint32_t ci = 0; ci < kcache_count; ++ci) {
        if (kcache[ci].name == name) {
            kernel = kcache[ci].obj;
            kernel_lds = kcache[ci].lds;
            break;
        }
    }
    if (!kernel) {
        kernel = mf_kfd_bridge_get_kernel_object(name);
        if (kernel) {
            kernel_lds = mf_kfd_bridge_get_kernel_group_segment_size(name);
            if (kcache_count < 32U) {
                kcache[kcache_count].name = name;
                kcache[kcache_count].obj = kernel;
                kcache[kcache_count].lds = kernel_lds;
                ++kcache_count;
            }
        }
    }
    if (!reduce_cached) reduce_cached = mf_kfd_bridge_get_kernel_object("affine_reduce_f4");
    const uint64_t reduce = reduce_cached;
    if (!kernel || !reduce ||
        (!direct_out && !reserve(&output_host,&output_va,&output_capacity,(size_t)m*n*4)) ||
        (split>1 && !reserve(&partial_host,&partial_va,&partial_capacity,(size_t)m*split*n*4)))
        return MF_BACKEND_INTERNAL_ERROR;
    const uint64_t out_dst_va = direct_out ? d->d.device_address : output_va;
    const uint32_t tail_flags = (graph_async && direct_out) ? MF_BACKEND_LAUNCH_AGENT_COHERENCE : 0U;
    struct { uint64_t out,a,q,s,o; uint32_t m,n,k,split; } args={
        split>1?partial_va:out_dst_va,d->a.device_address,d->b.device_address,
        d->quant_scale_address,d->quant_zero_address,m,n,k,split};
    bool ok=mf_queue_enqueue_flags(kernel,&args,sizeof(args),col_groups*256U,
        row_groups,split,256,1,1,kernel_lds,
        split>1 ? inter_flags : tail_flags);
    if (ok && split>1) {
        struct { uint64_t out,partials; uint32_t m,n,split,pad; } r={out_dst_va,partial_va,m,n,split,0};
        const uint32_t n4 = n >> 2;
        ok=mf_queue_enqueue_flags(reduce,&r,sizeof(r),((n4+255U)/256U)*256U,m,1,256,1,1,0,tail_flags);
    }
    const bool drained=(!ok || !direct_out || !graph_async) ? mf_queue_flush() : true;
    if (!ok || !drained) return MF_BACKEND_INTERNAL_ERROR;
    if (!direct_out) {
        const uint64_t started=mf_repo_measurement_start();
        memcpy(destination,output_host,(size_t)m*n*4);
        mf_repo_measurement_transfer(started);
    }
    return MF_BACKEND_SUCCESS;
}
