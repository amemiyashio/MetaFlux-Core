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

/* Scratch belongs to execution. No live view survives its generation. */
static _Thread_local uint64_t generation,partial_va,output_va;
static _Thread_local void *partial_host,*output_host;
static _Thread_local size_t partial_capacity,output_capacity;
static bool reserve(void **host,uint64_t *va,size_t *capacity,size_t bytes) {
    if (*host && *capacity>=bytes) return true;
    if (*host) { mf_kfd_bridge_free(*host,*capacity); *host=NULL; *capacity=0; }
    if (mf_kfd_bridge_alloc(bytes,host,va)) return false;
    *capacity=bytes;return true;
}
mf_backend_status_v1 mf_compute_affine_gemm(mf_compute_context *ctx,const mf_gemm_descriptor_t *d) {
    if (!ctx || !d || !d->m || !d->n || !d->k ||
        !d->a.device_address || !d->b.device_address || !d->d.device_address ||
        !d->quant_scale_address) return MF_BACKEND_INVALID_ARGUMENT;
    if (d->schema_version!=1 || d->algorithm_hint!=MF_GEMM_ALGO_DEFAULT ||
        d->quant_flags!=MF_GEMM_QUANT_I8_AFFINE_GROUP16 || d->quant_group_size!=16 ||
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
    void *destination=NULL,*checked=NULL;
    if (mf_kfd_bridge_resolve_host(ctx->generation,d->d.device_address,(size_t)m*n*4,&destination) ||
        mf_kfd_bridge_resolve_host(ctx->generation,d->a.device_address,(size_t)m*k*4,&checked) ||
        mf_kfd_bridge_resolve_host(ctx->generation,d->b.device_address,(size_t)k*n,&checked) ||
        mf_kfd_bridge_resolve_host(ctx->generation,d->quant_scale_address,(size_t)(k/16)*n*4,&checked) ||
        (d->quant_zero_address && mf_kfd_bridge_resolve_host(ctx->generation,d->quant_zero_address,(size_t)(k/16)*n*4,&checked)))
        return MF_BACKEND_INVALID_ARGUMENT;
    if (!mf_queue_flush()) return MF_BACKEND_INTERNAL_ERROR;
    if (generation!=ctx->generation) {
        generation=ctx->generation; partial_host=output_host=NULL;
        partial_capacity=output_capacity=0; partial_va=output_va=0;
    }
    const uint32_t split=n<8192 ? 8 : (n<32768 ? 4 : 1);
    /* The measured output projection uses scale-only weights and full eight-row tiles. */
    const bool rows8 = (m == 8 || m == 16) && n == 152064 && k == 3584 && !d->quant_zero_address;
    /* Within each K partition, one row group can share decoded weights across
     * every live row. The reducer still consumes [row][split][column]. */
    const bool tail = m >= 5 && m <= 8 &&
        (split > 1 || (m < 8 && !d->quant_zero_address));
    const uint32_t row_groups = tail ? 1 : (rows8 ? m / 8 : (m + 3) / 4);
    const char *name = m == 1 ? "gemm_affine_i8_f32" : "gemm_affine_i8_f32_m4";
    if (tail) {
        static const char *const kernels[] = {
            "gemm_affine_i8_f32_m5", "gemm_affine_i8_f32_m6",
            "gemm_affine_i8_f32_m7", "gemm_affine_i8_f32_m8"
        };
        name = kernels[m - 5];
    } else if (rows8) name = "gemm_affine_i8_f32_m8";
    const uint64_t kernel=mf_kfd_bridge_get_kernel_object(name);
    const uint64_t reduce=mf_kfd_bridge_get_kernel_object("affine_reduce");
    if (!kernel || !reduce || !reserve(&output_host,&output_va,&output_capacity,(size_t)m*n*4) ||
        (split>1 && !reserve(&partial_host,&partial_va,&partial_capacity,(size_t)m*split*n*4)))
        return MF_BACKEND_INTERNAL_ERROR;
    struct { uint64_t out,a,q,s,o; uint32_t m,n,k,split; } args={
        split>1?partial_va:output_va,d->a.device_address,d->b.device_address,
        d->quant_scale_address,d->quant_zero_address,m,n,k,split};
    bool ok=mf_queue_launch(kernel,&args,sizeof(args),((n/4+255)/256)*256,
        row_groups,split,256,1,1,mf_kfd_bridge_get_kernel_group_segment_size(name));
    if (ok && split>1) {
        struct { uint64_t out,partials; uint32_t m,n,split,pad; } r={output_va,partial_va,m,n,split,0};
        ok=mf_queue_launch(reduce,&r,sizeof(r),((m*n+255)/256)*256,1,1,256,1,1,0);
    }
    const bool drained=mf_queue_flush();
    if (!ok || !drained) return MF_BACKEND_INTERNAL_ERROR;
    const uint64_t started=mf_repo_measurement_start();
    memcpy(destination,output_host,(size_t)m*n*4);
    mf_repo_measurement_transfer(started);
    return MF_BACKEND_SUCCESS;
}
