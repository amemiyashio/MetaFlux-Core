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
static bool mf_name_matches_policy_list(const char * name, const char * policy) {
    if (!name || !policy) return false;
    const char * p = policy;
    while (*p != '\0') {
        while (*p == ' ' || *p == ',') ++p;
        if (*p == '\0') break;
        const char * start = p;
        while (*p != '\0' && *p != ',') ++p;
        size_t len = (size_t) (p - start);
        while (len > 0 && start[len - 1] == ' ') --len;
        if (len == 0) continue;
        if (start[len - 1] == '*') {
            if (strncmp(name, start, len - 1) == 0) return true;
        } else if (start[len - 1] == '.') {
            if (strncmp(name, start, len) == 0) return true;
        } else {
            if (strlen(name) == len && memcmp(name, start, len) == 0) return true;
        }
    }
    return false;
}

bool mf_affine_weight_selected(const struct ggml_tensor *w) {
    if (!w || !mf_gpu_compute_enabled()) return false;
    static int policy_mode = -1; /* 0 = default, 1 = all, 2 = none, 3 = custom list */
    static const char * policy_str = NULL;
    if (policy_mode < 0) {
        policy_str = getenv("MF_METAFLUX_AFFINE_POLICY");
        if (!policy_str || policy_str[0] == '\0' || strcmp(policy_str, "default") == 0) {
            policy_mode = 0;
        } else if (strcmp(policy_str, "all") == 0) {
            policy_mode = 1;
        } else if (strcmp(policy_str, "none") == 0) {
            policy_mode = 2;
        } else {
            policy_mode = 3;
        }
    }
    if (policy_mode == 2) return false;
    if (policy_mode == 1) {
        return (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q6_K) && (w->ne[0] % 256) == 0;
    }
    if (policy_mode == 3) {
        return mf_name_matches_policy_list(w->name, policy_str);
    }
    if ((w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K) || (w->ne[0] % 256) != 0) {
        return false;
    }
    return !strcmp(w->name, "output.weight") || !strncmp(w->name, "blk.0.", 6);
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
#define MF_AFFINE_CHUNK_SHIFT 5U
#define MF_AFFINE_CHUNK_SIZE  (1U << MF_AFFINE_CHUNK_SHIFT)
#define MF_AFFINE_CHUNK_MASK  (MF_AFFINE_CHUNK_SIZE - 1U)

typedef struct { const void *data; enum ggml_type type; uint32_t quant_flags, group_size; mf_compute_affine_weight weight; } entry;
static entry ** affine_chunks = NULL;
static size_t affine_chunk_count = 0;
static size_t affine_chunk_cap = 0;
static size_t count = 0;
static uint64_t generation = 0;

static inline entry * affine_entry_at(size_t idx) {
    return &affine_chunks[idx >> MF_AFFINE_CHUNK_SHIFT][idx & MF_AFFINE_CHUNK_MASK];
}

static void affine_cache_clear(void) {
    for (size_t i = 0; i < count; ++i) {
        entry * e = affine_entry_at(i);
        mf_compute_release_affine(&e->weight);
        memset(e, 0, sizeof(*e));
    }
    count = 0;
}

static bool affine_cache_ensure_slot(void) {
    const size_t needed_chunks = (count >> MF_AFFINE_CHUNK_SHIFT) + 1U;
    if (needed_chunks <= affine_chunk_count) {
        return true;
    }
    if (needed_chunks > affine_chunk_cap) {
        const size_t new_cap = affine_chunk_cap ? affine_chunk_cap * 2U : 4U;
        entry ** grown = (entry **) realloc(affine_chunks, new_cap * sizeof(entry *));
        if (grown == NULL) {
            return false;
        }
        affine_chunks = grown;
        affine_chunk_cap = new_cap;
    }
    entry * chunk = (entry *) calloc(MF_AFFINE_CHUNK_SIZE, sizeof(entry));
    if (chunk == NULL) {
        return false;
    }
    affine_chunks[affine_chunk_count++] = chunk;
    return true;
}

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
    if (generation!=gen) { affine_cache_clear(); generation=gen; }
    for (size_t i=0;i<count;++i) {
        entry *e = affine_entry_at(i);
        if (e->data==t->data && e->type==t->type &&
            e->weight.k==t->ne[0] && e->weight.n==t->ne[1]) return e;
    }
    if (!affine_cache_ensure_slot()) return NULL;
    mf_compute_decode_affine_row decode=t->type==GGML_TYPE_Q4_K ? mf_decode_affine_q4k :
        (t->type==GGML_TYPE_Q6_K ? mf_decode_affine_q6k : NULL);
    if (!decode) return NULL;
    entry *dst = affine_entry_at(count);
    memset(dst, 0, sizeof(*dst));
    bool packed = false;
    uint32_t qflags = MF_GEMM_QUANT_I8_AFFINE_GROUP16;
    uint32_t gsize = 16U;
    if (affine_compact_enabled()) {
        uint64_t src_va = 0;
        const bool have_va = mf_tensor_address(t, &src_va);
        if (t->type==GGML_TYPE_Q4_K) {
            if (have_va) {
                packed = mf_compute_pack_affine_u4_gpu(src_va, t->nb[1], (uint32_t)t->ne[0], (uint32_t)t->ne[1],
                                                       &dst->weight);
            }
            if (!packed) {
                packed = mf_compute_pack_affine_u4(t->data,t->nb[1],t->ne[0],t->ne[1],true,decode,&dst->weight);
            }
            qflags = MF_GEMM_QUANT_U4_AFFINE_GROUP32;
            gsize = 32U;
        } else if (t->type==GGML_TYPE_Q6_K) {
            if (have_va) {
                packed = mf_compute_pack_affine_i6_block256_gpu(src_va, t->nb[1], (uint32_t)t->ne[0], (uint32_t)t->ne[1],
                                                                &dst->weight);
            }
            if (!packed) {
                packed = mf_compute_pack_affine_i6_block256(t->data,t->nb[1],t->ne[0],t->ne[1],
                                                            mf_decode_affine_q6k_block256,&dst->weight);
            }
            qflags = MF_GEMM_QUANT_I6_BLOCK256_GROUP16;
            gsize = 16U;
        }
    } else {
        packed = mf_compute_pack_affine(t->data,t->nb[1],t->ne[0],t->ne[1],
            t->type==GGML_TYPE_Q4_K,decode,&dst->weight);
    }
    if (!packed) return NULL;
    dst->data=t->data; dst->type=t->type;
    dst->quant_flags=qflags; dst->group_size=gsize;
    ++count;
    return dst;
}
bool mf_affine_matmul_versioned(struct ggml_tensor *node, uint64_t version) {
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
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    if (version != 0ULL) {
        uint64_t f16_va = 0ULL;
        if (mf_compute_lookup_activation_f16(d.a.device_address, version,
                                             (uint32_t)d.m, (uint32_t)d.k, &f16_va)) {
            d.a.device_address = f16_va;
            d.a.dtype = MF_OPERATOR_DTYPE_F16;
        }
    }
#else
    (void)version;
#endif
    d.a.shape[0]=d.m;d.a.shape[1]=d.k;d.b.shape[0]=d.k;d.b.shape[1]=d.n;
    d.d.shape[0]=d.m;d.d.shape[1]=d.n;
    mf_compute_context context=mf_runtime_amd_context();
    const bool ok=mf_compute_invoke_format(&context,MF_COMPUTE_GEMM,MF_COMPUTE_ARGUMENTS_DESCRIPTOR,
        &d,sizeof(d),NULL,0)==MF_BACKEND_SUCCESS;
    static int route_trace_cached = -1;
    if (route_trace_cached < 0) route_trace_cached = getenv("MF_REPO_ROUTE_TRACE") != NULL ? 1 : 0;
    if (ok && route_trace_cached)
        fprintf(stderr,"MF_ROUTE_AFFINE weight=%s m=%u n=%u k=%u f16=%d\n",node->src[0]->name,
                (unsigned)d.m,w->n,w->k,(int)(d.a.dtype==MF_OPERATOR_DTYPE_F16));
    return ok;
}
bool mf_affine_matmul(struct ggml_tensor *node) {
    return mf_affine_matmul_versioned(node, 0ULL);
}
bool mf_affine_ffn_swiglu(struct ggml_tensor * gate_node, struct ggml_tensor * up_node,
                          struct ggml_tensor * glu_node, uint64_t in_version,
                          uint64_t out_version, bool output_f16) {
#ifdef METAFLUX_GGML_BACKEND_VULKAN
    if (!output_f16 || !gate_node || !up_node || !glu_node) return false;
    if (gate_node->src[0]->type != GGML_TYPE_Q4_K || up_node->src[0]->type != GGML_TYPE_Q4_K) {
        return false;
    }
    entry * eg = get_weight_entry(gate_node->src[0]);
    entry * eu = get_weight_entry(up_node->src[0]);
    if (!eg || !eu || eg->quant_flags != MF_GEMM_QUANT_U4_AFFINE_GROUP32 ||
        eu->quant_flags != MF_GEMM_QUANT_U4_AFFINE_GROUP32) {
        return false;
    }
    mf_compute_ffn_affine_swiglu_request req = {0};
    req.gate_weight = &eg->weight;
    req.up_weight = &eu->weight;
    req.m = (uint32_t) gate_node->src[1]->ne[1];
    req.output_f16 = 1U;
    req.quant_flags = eg->quant_flags;
    req.quant_group_size = eg->group_size;
    req.input_version = in_version;
    req.output_version = out_version;
    if (!mf_tensor_address(gate_node->src[1], &req.activation_va) ||
        !mf_tensor_address(glu_node, &req.output_va)) {
        return false;
    }
    mf_compute_matmul_result res = {0};
    mf_compute_context context = mf_runtime_amd_context();
    return mf_compute_invoke(&context, MF_COMPUTE_FFN, &req, sizeof(req), &res, sizeof(res)) ==
           MF_BACKEND_SUCCESS;
#else
    (void)gate_node; (void)up_node; (void)glu_node;
    (void)in_version; (void)out_version; (void)output_f16;
    return false;
#endif
}
