#define _POSIX_C_SOURCE 200809L
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-quants.h"
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef bool (*decode_fn)(const void *,int8_t *,float *,float *,uint32_t);
static bool attention_repeated(ggml_backend_t backend,ggml_backend_buffer_type_t buft) {
    const int lengths[]={64,128,192,256,320,512,1024,4096},queries[]={1,4,40,128};
    for (unsigned mi=0;mi<2;++mi) for (unsigned ki=0;ki<8;++ki) for (unsigned qi=0;qi<4;++qi) {
        const bool masked=mi==0;
        const int nk=lengths[ki],nq=queries[qi],heads=28,kv_heads=4,d=128;
        struct ggml_init_params params={.mem_size=ggml_tensor_overhead()*8+ggml_graph_overhead(),.no_alloc=true};
        struct ggml_context *ctx=ggml_init(params);
        if (!ctx) return false;
        struct ggml_tensor *q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,d,nq,heads);
        struct ggml_tensor *k=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,d,nk,kv_heads);
        struct ggml_tensor *v=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,d,nk,kv_heads);
        struct ggml_tensor *mask=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,nk,nq);
        struct ggml_tensor *y=ggml_flash_attn_ext(ctx,q,k,v,masked?mask:NULL,1.f,0.f,0.f);
        if (!ggml_prec_set_acc(y,GGML_PREC_F32)) return false;
        struct ggml_cgraph *graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,y);
        ggml_backend_buffer_t buffer=ggml_backend_alloc_ctx_tensors_from_buft(ctx,buft);
        bool ok=buffer && ggml_backend_supports_op(backend,y);
        int completed=0;
        double average=0;
        const int first=masked?nk/2:0;
        for (int key=first;key<nk;++key) average+=1+(key/32)%7;
        average/=nk-first;
        /* Equal large scores give uniform probabilities. Values vary between
         * waves, so an incorrect maximum in one wave also changes finite output,
         * rather than cancelling between the numerator and denominator. */
        for (int repeat=0;ok && repeat<200;++repeat) {
            for (int t=0;t<nq;++t) for (int key=0;key<nk;++key)
                ((_Float16 *)mask->data)[(size_t)t*nk+key]=key<nk/2?-INFINITY:0.f;
            for (int i=0;i<d*nq*heads;++i) ((float *)q->data)[i]=1.f+(repeat%4)*.25f;
            for (int h=0;h<kv_heads;++h) for (int key=0;key<nk;++key) for (int c=0;c<d;++c) {
                const size_t i=((size_t)h*nk+key)*d+c;
                ((_Float16 *)k->data)[i]=1;
                ((_Float16 *)v->data)[i]=(_Float16)ldexpf(((h+c)&1?-1.f:1.f)*(1+(key/32)%7),repeat%7-6);
            }
            ok=ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS;
            if (!ok) break;
            for (int t=0;t<nq && ok;++t) for (int h=0;h<heads && ok;++h) for (int c=0;c<d;++c) {
                const float want=(float)ldexp(average*(((h/(heads/kv_heads))+c)&1?-1.:1.),repeat%7-6);
                const size_t i=((size_t)t*heads+h)*d+c;
                const float got=((float *)y->data)[i];
                if (!isfinite(got) || fabsf(got-want)>1e-5f) {
                    fprintf(stderr,"Attention masked=%d keys=%d queries=%d iteration=%d index=%zu got=%.9g want=%.9g\n",
                        masked,nk,nq,repeat,i,got,want);ok=false;break;
                }
            }
            if (ok) ++completed;
        }
        printf("{\"case\":\"attention-repeated\",\"masked\":%s,\"keys\":%d,\"queries\":%d,\"iterations\":%d,\"passed\":%s}\n",
            masked?"true":"false",nk,nq,completed,ok?"true":"false");
        if (buffer) ggml_backend_buffer_free(buffer);ggml_free(ctx);
        if (!ok) return false;
    }
    return true;
}
static bool rmsnorm_alternating_widths(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    const size_t widths[] = {1536, 3584};
    struct ggml_init_params params = {
        .mem_size = ggml_tensor_overhead() * 8 + ggml_graph_overhead() * 2, .no_alloc = true};
    struct ggml_context *ctx = ggml_init(params);
    if (!ctx) return false;
    struct ggml_tensor *inputs[2], *outputs[2];
    struct ggml_cgraph *graphs[2];
    for (size_t i = 0; i < 2; ++i) {
        inputs[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t) widths[i], 1);
        outputs[i] = ggml_rms_norm(ctx, inputs[i], 0.f);
        graphs[i] = ggml_new_graph(ctx);
        ggml_build_forward_expand(graphs[i], outputs[i]);
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    bool ok = buffer && ggml_backend_supports_op(backend, outputs[0]) &&
              ggml_backend_supports_op(backend, outputs[1]);
    float input[3584], output[3584];
    int completed = 0;
    for (int repeat = 0; ok && repeat < 2048; ++repeat) {
        const size_t i = (size_t) (repeat % 2);
        const size_t bytes = widths[i] * sizeof(float);
        const float magnitude = ldexpf(1.f, repeat % 20 - 10);
        for (size_t j = 0; j < widths[i]; ++j) input[j] = j % 2 ? -magnitude : magnitude;
        ggml_backend_tensor_set(inputs[i], input, 0, bytes);
        ok = ggml_backend_graph_compute(backend, graphs[i]) == GGML_STATUS_SUCCESS;
        if (!ok) break;
        ggml_backend_tensor_get(outputs[i], output, 0, bytes);
        for (size_t j = 0; j < widths[i]; ++j) {
            if (!isfinite(output[j]) || fabsf(output[j] - (j % 2 ? -1.f : 1.f)) > 1e-5f) {
                ok = false;
                break;
            }
        }
        if (ok) ++completed;
    }
    printf("{\"case\":\"rmsnorm-alternating-widths\",\"iterations\":%d,\"passed\":%s}\n",
           completed, ok ? "true" : "false");
    if (buffer) ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

static bool rmsnorm_repeated(ggml_backend_t backend,ggml_backend_buffer_type_t buft) {
    const int widths[]={256,3584,18944}, row_counts[]={1,5,40,129};
    for (unsigned wi=0;wi<3;++wi) for (unsigned ri=0;ri<4;++ri) {
        const int hidden=widths[wi],rows=row_counts[ri];
        struct ggml_init_params params={.mem_size=ggml_tensor_overhead()*4+ggml_graph_overhead(),.no_alloc=true};
        struct ggml_context *ctx=ggml_init(params);
        if (!ctx) return false;
        struct ggml_tensor *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,hidden,rows);
        struct ggml_tensor *y=ggml_rms_norm(ctx,x,0.f);
        struct ggml_cgraph *graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,y);
        ggml_backend_buffer_t buffer=ggml_backend_alloc_ctx_tensors_from_buft(ctx,buft);
        const size_t count=(size_t)hidden*rows;
        float *input=malloc(count*sizeof(float)),*output=malloc(count*sizeof(float));
        bool ok=buffer && input && output && ggml_backend_supports_op(backend,y);
        int completed=0;
        /* Constant magnitude per row gives an independent exact +/-1 reference.
         * Change the magnitude between rows and dispatches to expose stale LDS
         * contributions in the eight-wave reduction, including decode M=1. */
        for (int repeat=0;ok && repeat<1000;++repeat) {
            for (int row=0;row<rows;++row) for (int i=0;i<hidden;++i)
                input[(size_t)row*hidden+i]=ldexpf(i&1?-1.f:1.f,(repeat+row)%20-10);
            ggml_backend_tensor_set(x,input,0,count*sizeof(float));
            ok=ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS;
            if (!ok) break;
            ggml_backend_tensor_get(y,output,0,count*sizeof(float));
            for (size_t i=0;i<count;++i) if (!isfinite(output[i]) ||
                fabsf(output[i]-((i%(size_t)hidden)&1?-1.f:1.f))>1e-5f) {
                fprintf(stderr,"RMSNorm hidden=%d rows=%d iteration=%d index=%zu got=%.9g\n",
                    hidden,rows,repeat,i,output[i]);ok=false;break;
            }
            if (ok) ++completed;
        }
        printf("{\"case\":\"rmsnorm-repeated\",\"hidden\":%d,\"rows\":%d,\"iterations\":%d,\"passed\":%s}\n",
            hidden,rows,completed,ok?"true":"false");
        free(input);free(output);if (buffer) ggml_backend_buffer_free(buffer);ggml_free(ctx);
        if (!ok) return false;
    }
    return true;
}
static bool elementwise_and_rope(ggml_backend_t backend,ggml_backend_buffer_type_t buft) {
    struct ggml_init_params params={.mem_size=ggml_tensor_overhead()*20+ggml_graph_overhead()*2,.no_alloc=true};
    struct ggml_context *ctx=ggml_init(params);
    struct ggml_tensor *a=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,128,5);
    struct ggml_tensor *b=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,128);
    struct ggml_tensor *sum=ggml_add(ctx,a,b),*product=ggml_mul(ctx,a,b);
    struct ggml_tensor *cache=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,128,8);
    struct ggml_tensor *indices=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,5);
    struct ggml_tensor *store=ggml_set_rows(ctx,cache,a,indices);
    struct ggml_tensor *x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,128,4,5);
    struct ggml_tensor *positions=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,5);
    struct ggml_tensor *rope=ggml_rope_ext(ctx,x,positions,NULL,128,GGML_ROPE_TYPE_NEOX,4096,
        1000000.f,1.f,0.f,1.f,32.f,1.f);
    struct ggml_cgraph *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,sum);ggml_build_forward_expand(graph,product);
    ggml_build_forward_expand(graph,store);
    ggml_build_forward_expand(graph,rope);
    ggml_backend_buffer_t buffer=ggml_backend_alloc_ctx_tensors_from_buft(ctx,buft);
    if (!buffer || !ggml_backend_supports_op(backend,sum) ||
        !ggml_backend_supports_op(backend,product) || !ggml_backend_supports_op(backend,rope) ||
        !ggml_backend_supports_op(backend,store)) return false;
    for (int i=0;i<128*5;++i) ((float *)a->data)[i]=sinf(i*.31f);
    for (int i=0;i<128;++i) ((float *)b->data)[i]=cosf(i*.17f);
    for (int i=0;i<128*4*5;++i) ((float *)x->data)[i]=sinf(i*.13f);
    const int32_t pos[]={0,1,31,511,4095};memcpy(positions->data,pos,sizeof(pos));
    const int64_t idx[]={7,0,5,2,4};memcpy(indices->data,idx,sizeof(idx));
    memset(cache->data,0,ggml_nbytes(cache));
    bool ok=ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS;
    double worst=0;
    for (int row=0;row<8;++row) for (int col=0;col<128;++col) {
        _Float16 want=0;
        for (int r=0;r<5;++r) if (idx[r]==row) want=(_Float16)((float *)a->data)[r*128+col];
        if (((_Float16 *)cache->data)[row*128+col]!=want) ok=false;
    }
    for (int i=0;i<128*5;++i) {
        float av=((float *)a->data)[i],bv=((float *)b->data)[i%128];
        if (((float *)sum->data)[i]!=av+bv || ((float *)product->data)[i]!=av*bv) ok=false;
    }
    const float factor=powf(1000000.f,-2.f/128.f);
    for (int token=0;token<5;++token) for (int head=0;head<4;++head) {
        float theta=(float)pos[token];
        for (int pair=0;pair<64;++pair) {
            int base=(token*4+head)*128;
            float x0=((float *)x->data)[base+pair],x1=((float *)x->data)[base+pair+64];
            const float want0=x0*cosf(theta)-x1*sinf(theta),want1=x0*sinf(theta)+x1*cosf(theta);
            const float got0=((float *)rope->data)[base+pair],got1=((float *)rope->data)[base+pair+64];
            if (!isfinite(got0) || !isfinite(got1)) ok=false;
            worst=fmax(worst,fmax(fabs(got0-want0),fabs(got1-want1)));
            theta*=factor;
        }
    }
    ok=ok && worst<=1e-4;
    printf("{\"case\":\"broadcast-rope-kv\",\"rope_max_error\":%.9g,\"passed\":%s}\n",worst,ok?"true":"false");
    ggml_backend_buffer_free(buffer);ggml_free(ctx);
    return ok;
}
static bool check(ggml_backend_t backend,ggml_backend_buffer_type_t buft,void *module,
                  enum ggml_type type,int m,int n,int k) {
    struct ggml_init_params params={.mem_size=ggml_tensor_overhead()*16+ggml_graph_overhead()*2,.no_alloc=true};
    struct ggml_context *ctx=ggml_init(params);
    struct ggml_tensor *w=ggml_new_tensor_2d(ctx,type,k,n);
    ggml_set_name(w,type==GGML_TYPE_Q6_K?"output.weight":"blk.0.attn_q.weight");
    struct ggml_tensor *a=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,m);
    struct ggml_tensor *o=ggml_mul_mat(ctx,w,a);
    struct ggml_cgraph *graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,o);
    ggml_backend_buffer_t buffer=ggml_backend_alloc_ctx_tensors_from_buft(ctx,buft);
    if (!buffer || !ggml_backend_supports_op(backend,o)) return false;
    float *row=malloc(k*4),*deq=malloc((size_t)n*k*4);
    int8_t *codes=malloc(k);
    float *sc=malloc(k/16*4),*off=malloc(k/16*4);
    decode_fn decode=(decode_fn)dlsym(module,type==GGML_TYPE_Q4_K?"mf_decode_affine_q4k":"mf_decode_affine_q6k");
    if (!decode || !row || !deq || !codes || !sc || !off) return false;
    bool ok=true; double roundtrip=0,worst=0;
    for (int c=0;c<n;++c) {
        for (int i=0;i<k;++i) row[i]=.6f*sinf(i*.17f+c*.31f)+.2f*cosf(i*.03f-c*.41f)+(c%3-1)*.07f;
        void *dst=(char *)w->data+c*w->nb[1];
        if (type==GGML_TYPE_Q4_K) {
            quantize_row_q4_K_ref(row,dst,k);dequantize_row_q4_K(dst,deq+(size_t)c*k,k);
        } else {
            quantize_row_q6_K_ref(row,dst,k);dequantize_row_q6_K(dst,deq+(size_t)c*k,k);
        }
        ok=decode(dst,codes,sc,off,k)&&ok;
        for (int i=0;i<k;++i)
            roundtrip=fmax(roundtrip,fabs((sc[i/16]*codes[i]+off[i/16])-deq[(size_t)c*k+i]));
    }
    for (int r=0;r<m;++r) for (int i=0;i<k;++i)
        ((float *)a->data)[(size_t)r*k+i]=.31f*sinf(i*.23f+r*.71f)+.11f*cosf(i*.07f);
    for (int repeat=0;repeat<2;++repeat) {
        if (ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS) {ok=false;break;}
        for (int r=0;r<m;++r) for (int c=0;c<n;++c) {
            double want=0;
            for (int i=0;i<k;++i) want+=(double)((float *)a->data)[(size_t)r*k+i]*deq[(size_t)c*k+i];
            double got=((float *)o->data)[(size_t)r*n+c];
            if (!isfinite(got)) ok=false;
            worst=fmax(worst,fabs(got-want)/fmax(1.,fabs(want)));
        }
    }
    ok=ok && roundtrip==0 && worst<=1e-4;
    printf("{\"type\":\"%s\",\"m\":%d,\"n\":%d,\"k\":%d,\"roundtrip_max\":%.9g,\"worst_error\":%.9g,\"passed\":%s}\n",
        ggml_type_name(type),m,n,k,roundtrip,worst,ok?"true":"false");
    free(row);free(deq);free(codes);free(sc);free(off);
    ggml_backend_buffer_free(buffer);ggml_free(ctx);
    return ok;
}
int main(int argc,char **argv) {
    if (argc!=2 && (argc!=3 || strcmp(argv[2],"--attention-stress"))) return 2;
    setenv("MF_METAFLUX_GPU_COMPUTE","1",1);setenv("MF_METAFLUX_ASYNC","0",1);
    void *module=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if (!module) {fprintf(stderr,"%s\n",dlerror());return 1;}
    ggml_backend_reg_t (*init)(void)=dlsym(module,"ggml_backend_init");
    ggml_backend_reg_t reg=init?init():NULL;
    if (!reg || !ggml_backend_reg_dev_count(reg)) return 1;
    ggml_backend_dev_t dev=ggml_backend_reg_dev_get(reg,0);
    struct ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev,&props);
    if (props.caps.host_buffer || props.caps.buffer_from_host_ptr) {
        fprintf(stderr,"Device advertises an unimplemented host-buffer callback\n");return 1;
    }
    ggml_backend_t backend=ggml_backend_dev_init(dev,NULL);
    if (!backend) return 1;
    if (argc==3) {
        bool ok=attention_repeated(backend,ggml_backend_dev_buffer_type(dev));
        ggml_backend_free(backend);return ok?0:1;
    }
    ggml_backend_buffer_t initial=ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev),4096);
    if (!initial) return 1;
    ggml_backend_buffer_free(initial);
    /* Full model arenas cross 4 GiB. Verify the execution owner retains the
     * complete span, plus bytes on either side of the old 32-bit boundary. */
    int (*alloc)(size_t,void **,uint64_t *)=dlsym(module,"mf_kfd_bridge_alloc");
    int (*release)(void *,size_t)=dlsym(module,"mf_kfd_bridge_free");
    int (*resolve)(uint64_t,uint64_t,size_t,void **)=dlsym(module,"mf_kfd_bridge_resolve_host");
    uint64_t (*generation)(void)=dlsym(module,"mf_kfd_bridge_generation");
    const size_t boundary=(size_t)UINT64_C(1)<<32;
    const size_t large=boundary+4097;
    void *host=NULL,*resolved=NULL;uint64_t va=0;
    if (!alloc || !release || !resolve || !generation || alloc(large,&host,&va) ||
        resolve(generation(),va,large,&resolved) || resolved!=host) return 1;
    volatile unsigned char *bytes=host;
    bytes[0]=17;bytes[boundary-1]=31;bytes[boundary]=43;bytes[large-1]=59;
    if (bytes[0]!=17 || bytes[boundary-1]!=31 || bytes[boundary]!=43 || bytes[large-1]!=59 ||
        release(host,large)) return 1;
    if (resolve(generation(),va,large,&resolved)==0) return 1;
    puts("{\"case\":\"allocation-above-4GiB\",\"passed\":true}");
    bool ok=rmsnorm_alternating_widths(backend,ggml_backend_dev_buffer_type(dev)) &&
        rmsnorm_repeated(backend,ggml_backend_dev_buffer_type(dev));
    ok=attention_repeated(backend,ggml_backend_dev_buffer_type(dev))&&ok;
    ok=elementwise_and_rope(backend,ggml_backend_dev_buffer_type(dev))&&ok;
    const int rows[]={1,2,4,15,128};
    for (int t=0;t<2;++t) for (unsigned i=0;i<sizeof(rows)/sizeof(rows[0]);++i)
        ok=check(backend,ggml_backend_dev_buffer_type(dev),module,t?GGML_TYPE_Q6_K:GGML_TYPE_Q4_K,rows[i],128,512)&&ok;
    /* Split=4 and split=1, including a vector/grid tail. */
    ok=check(backend,ggml_backend_dev_buffer_type(dev),module,GGML_TYPE_Q6_K,1,8320,256)&&ok;
    ok=check(backend,ggml_backend_dev_buffer_type(dev),module,GGML_TYPE_Q6_K,1,32896,256)&&ok;
    ggml_backend_free(backend);
    return ok?0:1;
}
