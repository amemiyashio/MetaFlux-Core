#define _POSIX_C_SOURCE 200809L
/* Placement experiment over the unmodified delivered compute/runtime module.
 * CPU prepares and checks inputs outside the timed interval. Timed iterations
 * use the production GPU cast, W4 GEMV/WMMA, reduction, wait and output path. */
#include <dlfcn.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <hsa/hsa.h>
#include "metaflux/contracts/operator/dispatch.h"
#include "metaflux/contracts/operator/compute.h"
#include "metaflux/execution/amd/kfd/core.h"

#define CHECK(x) do { if (!(x)) { fprintf(stderr,"FAIL line %d: %s\n",__LINE__,#x); return 1; } } while(0)
#define LOAD(h,n) do { *(void **)(&p_##n)=dlsym(h,#n); CHECK(p_##n); } while(0)
static int (*p_mf_runtime_amd_init)(void);
static int (*p_mf_kfd_bridge_shutdown)(void);
static mf_compute_context (*p_mf_runtime_amd_context)(void);
static int (*p_mf_kfd_bridge_alloc)(size_t,void**,uint64_t*);
static int (*p_mf_kfd_bridge_free)(void*,size_t);
static bool (*p_mf_compute_pack_weight)(const void*,size_t,uint32_t,uint32_t,mf_compute_decode_row,mf_compute_weight*);
static void (*p_mf_compute_release_weight)(mf_compute_weight*);
static hsa_status_t (*p_mf_kfd_find_gpu)(const mf_kfd_hsa_api*,hsa_agent_t*);
static hsa_status_t (*p_mf_kfd_find_regions)(const mf_kfd_hsa_api*,hsa_agent_t,mf_kfd_regions*);
static hsa_status_t (*p_hsa_memory_copy)(void*,const void*,size_t);
static double now(void) { struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9; }
static void decode(const void *src,float *dst,int64_t n) { memcpy(dst,src,(size_t)n*sizeof(float)); }
static float weight_at(unsigned col,unsigned k,unsigned index) { return ((int)((col*13U+k*7U+index*11U)%15U)-7)*0.125f; }
static float activation_at(unsigned row,unsigned k) { return ((int)((row*3U+k*5U)%17U)-8)*0.0625f; }
static bool compute(mf_compute_context *ctx,mf_compute_weight *w,unsigned m,void *a,void *c) {
    mf_compute_matmul_request req={w,m,(uint64_t)(uintptr_t)a,(uint64_t)(uintptr_t)c,c,(size_t)w->n*sizeof(float)};
    mf_compute_matmul_result result;
    mf_compute_call call={sizeof(call),MF_COMPUTE_GEMM,MF_COMPUTE_ARGUMENTS_NATIVE,&req,sizeof(req),&result,sizeof(result)};
    return ctx->execute(ctx,&call)==MF_BACKEND_SUCCESS;
}
int main(int argc,char **argv) {
    CHECK(argc==8); /* module, fine|coarse, M, N, K, rotating weights, seconds */
    const bool coarse=!strcmp(argv[2],"coarse");
    CHECK(coarse || !strcmp(argv[2],"fine"));
    unsigned m=atoi(argv[3]),n=atoi(argv[4]),k=atoi(argv[5]),count=atoi(argv[6]);
    double seconds=atof(argv[7]);
    CHECK(m && n && k && n%128==0 && k%256==0 && count>=1 && count<=16 && seconds>0);
    void *mod=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);CHECK(mod);
    LOAD(mod,mf_runtime_amd_init);LOAD(mod,mf_runtime_amd_context);
    LOAD(mod,mf_kfd_bridge_shutdown);LOAD(mod,mf_kfd_bridge_alloc);LOAD(mod,mf_kfd_bridge_free);
    LOAD(mod,mf_compute_pack_weight);LOAD(mod,mf_compute_release_weight);
    LOAD(mod,mf_kfd_find_gpu);LOAD(mod,mf_kfd_find_regions);
    CHECK(p_mf_runtime_amd_init()==0);
    mf_compute_context ctx=p_mf_runtime_amd_context();
    void *hsa=dlopen("libhsa-runtime64.so.1",RTLD_NOW|RTLD_LOCAL);CHECK(hsa);
    mf_kfd_hsa_api api={0};
    #define API(n) do { *(void **)(&api.n)=dlsym(hsa,"hsa_"#n);CHECK(api.n); } while(0)
    API(iterate_agents);API(agent_get_info);API(agent_iterate_regions);API(region_get_info);
    API(memory_allocate);API(memory_free);LOAD(hsa,hsa_memory_copy);
    hsa_agent_t agent;mf_kfd_regions regions;
    CHECK(p_mf_kfd_find_gpu(&api,&agent)==HSA_STATUS_SUCCESS);
    CHECK(p_mf_kfd_find_regions(&api,agent,&regions)==HSA_STATUS_SUCCESS);
    CHECK(regions.coarse.handle && regions.fine.handle);
    uint32_t flags=0;size_t region_bytes=0;
    CHECK(api.region_get_info(coarse?regions.coarse:regions.fine,HSA_REGION_INFO_GLOBAL_FLAGS,&flags)==0);
    CHECK(api.region_get_info(coarse?regions.coarse:regions.fine,HSA_REGION_INFO_SIZE,&region_bytes)==0);
    CHECK(!coarse || (flags&HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED));
    float *raw=malloc((size_t)n*k*sizeof(float));CHECK(raw);
    mf_compute_weight original[16]={0},selected[16]={0};
    double stage_start=now();
    for (unsigned w=0;w<count;++w) {
        for (unsigned col=0;col<n;++col) for(unsigned j=0;j<k;++j) raw[(size_t)col*k+j]=weight_at(col,j,w);
        CHECK(p_mf_compute_pack_weight(raw,(size_t)k*sizeof(float),k,n,decode,&original[w]));
        /* Verify the independent reference's actual quantized operands. */
        for(size_t i=0;i<original[w].scales_bytes/sizeof(uint16_t);++i)
            CHECK(((uint16_t*)original[w].scales_host)[i]==0x3000); /* F16 0.125 */
        for(unsigned col=0;col<n;++col) for(unsigned j=0;j<k;++j) {
            uint32_t packed=((uint32_t*)original[w].packed_host)[(size_t)(j/8)*n+col];
            int q=(int)((packed>>((j%8)*4))&15)-8;
            CHECK(q*0.125f==weight_at(col,j,w));
        }
        selected[w]=original[w];
        if (coarse) {
            void *packed=NULL,*scales=NULL;
            CHECK(api.memory_allocate(regions.coarse,original[w].packed_bytes,&packed)==0);
            CHECK(api.memory_allocate(regions.coarse,original[w].scales_bytes,&scales)==0);
            CHECK(p_hsa_memory_copy(packed,original[w].packed_host,original[w].packed_bytes)==0);
            CHECK(p_hsa_memory_copy(scales,original[w].scales_host,original[w].scales_bytes)==0);
            selected[w].packed_va=(uint64_t)(uintptr_t)packed;
            selected[w].scales_va=(uint64_t)(uintptr_t)scales;
            /* Keep originals alive for paired, exact output validation. Never
             * CPU-dereference a coarse allocation or give it to bridge_free. */
        }
    }
    double setup_seconds=now()-stage_start;free(raw);
    void *a,*out;uint64_t av,cv;
    CHECK(p_mf_kfd_bridge_alloc((size_t)m*k*sizeof(float),&a,&av)==0);
    CHECK(p_mf_kfd_bridge_alloc((size_t)m*n*sizeof(float),&out,&cv)==0);
    CHECK(av==(uint64_t)(uintptr_t)a && cv==(uint64_t)(uintptr_t)out);
    for(unsigned row=0;row<m;++row) for(unsigned j=0;j<k;++j) ((float*)a)[(size_t)row*k+j]=activation_at(row,j);
    float *expected[16]={0};unsigned cpu_samples=0;double max_error=0;
    for(unsigned w=0;w<count;++w) {
        expected[w]=malloc((size_t)m*n*sizeof(float));CHECK(expected[w]);
        CHECK(compute(&ctx,&original[w],m,a,out));
        memcpy(expected[w],out,(size_t)m*n*sizeof(float));
        /* Independent double sum over verified packed operands. Use the same
         * 1e-4 normalized error bound as the accepted W4 energy probe.
         * Placement-to-placement comparison below remains bit-for-bit. */
        for(unsigned s=0;s<66;++s) {
            unsigned row=s==0?0:s==1?m-1:(uint64_t)s*2654435761ULL%m;
            unsigned col=s==0?0:s==1?n-1:(uint64_t)s*40503ULL%n;
            double ref=0;
            for(unsigned j=0;j<k;++j) ref+=(double)activation_at(row,j)*weight_at(col,j,w);
            double error=fabs(expected[w][(size_t)row*n+col]-ref)/fmax(1.0,fabs(ref));
            if(error>max_error) max_error=error;
            CHECK(isfinite(expected[w][(size_t)row*n+col]) && error<=1e-4);
            ++cpu_samples;
        }
        CHECK(compute(&ctx,&selected[w],m,a,out));
        CHECK(memcmp(out,expected[w],(size_t)m*n*sizeof(float))==0);
        for(size_t i=0;i<(size_t)m*n;++i) CHECK(isfinite(((float*)out)[i]));
    }
    for(unsigned i=0;i<5;++i) CHECK(compute(&ctx,&selected[i%count],m,a,out));
    unsigned iterations=0;double start=now(),end=start;
    do { CHECK(compute(&ctx,&selected[iterations%count],m,a,out));++iterations;end=now(); } while(end-start<seconds);
    CHECK(memcmp(out,expected[(iterations-1)%count],(size_t)m*n*sizeof(float))==0);
    /* Recheck each distinct resident weight after timing, including poison
     * before dispatch, to detect a skipped launch or stale output. */
    for(unsigned w=0;w<count;++w) {
        for(size_t i=0;i<(size_t)m*n;++i) ((float*)out)[i]=NAN;
        CHECK(compute(&ctx,&selected[w],m,a,out));
        CHECK(memcmp(out,expected[w],(size_t)m*n*sizeof(float))==0);
    }
    printf("{\"kind\":\"gpu-weight-cache\",\"placement\":\"%s\",\"m\":%u,\"n\":%u,\"k\":%u,\"weight_count\":%u,\"weight_bytes\":%zu,\"region_flags\":%u,\"region_bytes\":%zu,\"setup_seconds\":%.9f,\"start\":%.9f,\"end\":%.9f,\"iterations\":%u,\"cpu_samples\":%u,\"max_normalized_error\":%.9g,\"cpu_tolerance\":0.0001,\"exact_parity\":true,\"passed\":true}\n",argv[2],m,n,k,count,original[0].packed_bytes+original[0].scales_bytes,flags,region_bytes,setup_seconds,start,end,iterations,cpu_samples,max_error);
    for(unsigned w=0;w<count;++w) {
        if(coarse) { CHECK(api.memory_free((void*)(uintptr_t)selected[w].packed_va)==0);CHECK(api.memory_free((void*)(uintptr_t)selected[w].scales_va)==0); }
        p_mf_compute_release_weight(&original[w]);free(expected[w]);
    }
    CHECK(p_mf_kfd_bridge_free(a,(size_t)m*k*sizeof(float))==0);
    CHECK(p_mf_kfd_bridge_free(out,(size_t)m*n*sizeof(float))==0);
    CHECK(p_mf_kfd_bridge_shutdown()==0);
    return 0;
}
