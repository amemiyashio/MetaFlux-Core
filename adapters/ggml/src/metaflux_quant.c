#include "metaflux_quant.h"
#include "metaflux_compute.h"
#include "metaflux_tensor.h"
#include "ggml-quants.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

bool mf_gpu_compute_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *s=getenv("MF_METAFLUX_GPU_COMPUTE");
        cached = (s && strcmp(s,"1")==0) ? 1 : 0;
    }
    return cached != 0;
}
bool mf_affine_weight_selected(const struct ggml_tensor *w) {
    return w && (!strcmp(w->name,"output.weight") || !strncmp(w->name,"blk.0.",6)) &&
        mf_gpu_compute_enabled();
}
static float half_float(ggml_half h) {
    _Float16 f;memcpy(&f,&h,2);return (float)f;
}
bool mf_decode_affine_q4k(const void *src,int8_t *q,float *s,float *o,uint32_t k) {
    if (!src || !q || !s || !o || !k || k%256) return false;
    const block_q4_K *b=src;
    for (uint32_t i=0;i<k/256;++i) {
        const float d=half_float(b[i].d),dm=half_float(b[i].dmin);
        for (unsigned g=0;g<8;++g) {
            const uint8_t *p=b[i].scales;
            const unsigned sc=g<4 ? p[g]&63 : (p[g+4]&15)|((p[g-4]>>6)<<4);
            const unsigned mn=g<4 ? p[g+4]&63 : (p[g+4]>>4)|((p[g]>>6)<<4);
            for (unsigned h=0;h<2;++h) {
                s[i*16+g*2+h]=d*sc;
                o[i*16+g*2+h]=-dm*mn;
            }
            for (unsigned j=0;j<32;++j)
                q[i*256+g*32+j]=(b[i].qs[(g/2)*32+j]>>(4*(g%2)))&15;
        }
    }
    return true;
}
bool mf_decode_affine_q6k(const void *src,int8_t *q,float *s,float *o,uint32_t k) {
    if (!src || !q || !s || !o || !k || k%256) return false;
    const block_q6_K *b=src;
    for (uint32_t i=0;i<k/256;++i) {
        const float d=half_float(b[i].d);
        for (unsigned g=0;g<16;++g) { s[i*16+g]=d*b[i].scales[g];o[i*16+g]=0; }
        for (unsigned h=0;h<2;++h) for (unsigned j=0;j<32;++j)
            for (unsigned part=0;part<4;++part) {
                const unsigned low=b[i].ql[h*64+(part%2)*32+j]>>(part>=2?4:0);
                const unsigned high=(b[i].qh[h*32+j]>>(part*2))&3;
                q[i*256+h*128+part*32+j]=(int)((low&15)|(high<<4))-32;
            }
    }
    return true;
}
static bool mf_decode_affine_q6k_block256(const void *src,int8_t *q,int8_t *sub_s,uint16_t *super_d,uint32_t k) {
    if (!src || !q || !sub_s || !super_d || !k || k%256) return false;
    const block_q6_K *b=src;
    for (uint32_t i=0;i<k/256;++i) {
        memcpy(&super_d[i], &b[i].d, sizeof(uint16_t));
        memcpy(&sub_s[i*16], b[i].scales, 16);
        for (unsigned h=0;h<2;++h) for (unsigned j=0;j<32;++j)
            for (unsigned part=0;part<4;++part) {
                const unsigned low=b[i].ql[h*64+(part%2)*32+j]>>(part>=2?4:0);
                const unsigned high=(b[i].qh[h*32+j]>>(part*2))&3;
                q[i*256+h*128+part*32+j]=(int)((low&15)|(high<<4))-32;
            }
    }
    return true;
}
typedef struct { const void *data; enum ggml_type type; uint32_t quant_flags, group_size; mf_compute_affine_weight weight; } entry;
static entry cache[16];
static unsigned count;
static uint64_t generation;
static bool affine_compact_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *s = getenv("MF_METAFLUX_AFFINE_COMPACT");
        cached = (!s || strcmp(s, "0") != 0) ? 1 : 0;
    }
    return cached != 0;
}
static entry *get_weight_entry(const struct ggml_tensor *t) {
    const uint64_t gen=mf_kfd_bridge_generation();
    if (!gen || !t->data) return NULL;
    if (generation!=gen) { memset(cache,0,sizeof(cache));count=0;generation=gen; }
    for (unsigned i=0;i<count;++i)
        if (cache[i].data==t->data && cache[i].type==t->type &&
            cache[i].weight.k==t->ne[0] && cache[i].weight.n==t->ne[1]) return &cache[i];
    if (count==16) return NULL;
    mf_compute_decode_affine_row decode=t->type==GGML_TYPE_Q4_K ? mf_decode_affine_q4k :
        (t->type==GGML_TYPE_Q6_K ? mf_decode_affine_q6k : NULL);
    if (!decode) return NULL;
    bool packed = false;
    uint32_t qflags = MF_GEMM_QUANT_I8_AFFINE_GROUP16;
    uint32_t gsize = 16U;
    if (affine_compact_enabled()) {
        uint64_t src_va = 0;
        const bool have_va = mf_tensor_address(t, &src_va);
        if (t->type==GGML_TYPE_Q4_K) {
            if (have_va) {
                packed = mf_compute_pack_affine_u4_gpu(src_va, t->nb[1], (uint32_t)t->ne[0], (uint32_t)t->ne[1],
                                                       &cache[count].weight);
            }
            if (!packed) {
                packed = mf_compute_pack_affine_u4(t->data,t->nb[1],t->ne[0],t->ne[1],true,decode,&cache[count].weight);
            }
            qflags = MF_GEMM_QUANT_U4_AFFINE_GROUP32;
            gsize = 32U;
        } else if (t->type==GGML_TYPE_Q6_K) {
            if (have_va) {
                packed = mf_compute_pack_affine_i6_block256_gpu(src_va, t->nb[1], (uint32_t)t->ne[0], (uint32_t)t->ne[1],
                                                                &cache[count].weight);
            }
            if (!packed) {
                packed = mf_compute_pack_affine_i6_block256(t->data,t->nb[1],t->ne[0],t->ne[1],
                                                            mf_decode_affine_q6k_block256,&cache[count].weight);
            }
            qflags = MF_GEMM_QUANT_I6_BLOCK256_GROUP16;
            gsize = 16U;
        }
    } else {
        packed = mf_compute_pack_affine(t->data,t->nb[1],t->ne[0],t->ne[1],
            t->type==GGML_TYPE_Q4_K,decode,&cache[count].weight);
    }
    if (!packed) return NULL;
    cache[count].data=t->data;cache[count].type=t->type;
    cache[count].quant_flags=qflags;cache[count].group_size=gsize;
    return &cache[count++];
}
bool mf_affine_matmul(struct ggml_tensor *node) {
    entry *e=get_weight_entry(node->src[0]);
    if (!e) return false;
    mf_compute_affine_weight *w=&e->weight;
    mf_gemm_descriptor_t d={0};
    d.schema_version=1;d.m=node->ne[1];d.n=w->n;d.k=w->k;d.alpha=1;
    d.quant_flags=e->quant_flags;d.quant_group_size=e->group_size;
    d.quant_scale_address=w->scales_va;d.quant_zero_address=w->offsets_va;
    d.b.device_address=w->packed_va;
    if (!mf_tensor_address(node->src[1],&d.a.device_address) ||
        !mf_tensor_address(node,&d.d.device_address)) return false;
    d.a.rank=d.b.rank=d.d.rank=2;
    d.a.layout=d.b.layout=d.d.layout=MF_OPERATOR_LAYOUT_ROW_MAJOR;
    d.a.dtype=d.d.dtype=MF_OPERATOR_DTYPE_F32;d.b.dtype=MF_OPERATOR_DTYPE_I8;
    d.a.shape[0]=d.m;d.a.shape[1]=d.k;d.b.shape[0]=d.k;d.b.shape[1]=d.n;
    d.d.shape[0]=d.m;d.d.shape[1]=d.n;
    mf_compute_context context=mf_runtime_amd_context();
    const bool ok=mf_compute_invoke_format(&context,MF_COMPUTE_GEMM,MF_COMPUTE_ARGUMENTS_DESCRIPTOR,
        &d,sizeof(d),NULL,0)==MF_BACKEND_SUCCESS;
    static int route_trace_cached = -1;
    if (route_trace_cached < 0) route_trace_cached = getenv("MF_REPO_ROUTE_TRACE") != NULL ? 1 : 0;
    if (ok && route_trace_cached)
        fprintf(stderr,"MF_ROUTE_AFFINE weight=%s m=%u n=%u k=%u\n",node->src[0]->name,(unsigned)d.m,w->n,w->k);
    return ok;
}
