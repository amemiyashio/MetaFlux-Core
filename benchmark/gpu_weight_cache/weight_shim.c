#define _GNU_SOURCE
/* Benchmark-only interposer. Preserve original module and packed bytes, move
 * immutable weights to coarse HSA allocations, restore ownership on release.
 * No application CPU dereference of coarse memory; no silent allocation fallback. */
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hsa/hsa.h>
#include "metaflux/contracts/operator/dispatch.h"
#include "metaflux/execution/amd/kfd/core.h"

typedef struct Entry { mf_compute_weight original;uint64_t packed,scales;struct Entry *next; } Entry;
static Entry *entries;
static pthread_mutex_t lock=PTHREAD_MUTEX_INITIALIZER;
static mf_kfd_hsa_api api;
static hsa_region_t coarse,fine;
static bool (*real_pack)(const void*,size_t,uint32_t,uint32_t,mf_compute_decode_row,mf_compute_weight*);
static void (*real_release)(mf_compute_weight*);
static hsa_status_t (*copy_bytes)(void*,const void*,size_t);
static size_t total_bytes,total_weights,released;
static void fail(const char *why) { fprintf(stderr,"MF_CACHE_FATAL %s\n",why);abort(); }
static void initialize(void) {
    if(real_pack) return;
    const char *path=getenv("MF_CACHE_MODULE");
    if(!path) fail("MF_CACHE_MODULE missing");
    void *mod=dlopen(path,RTLD_NOW|RTLD_LOCAL);
    void *hsa=dlopen("libhsa-runtime64.so.1",RTLD_NOW|RTLD_LOCAL);
    if(!mod||!hsa) fail("module or HSA missing");
    *(void**)&real_pack=dlsym(mod,"mf_compute_pack_weight");
    *(void**)&real_release=dlsym(mod,"mf_compute_release_weight");
    hsa_status_t (*find_gpu)(const mf_kfd_hsa_api*,hsa_agent_t*);
    hsa_status_t (*find_regions)(const mf_kfd_hsa_api*,hsa_agent_t,mf_kfd_regions*);
    *(void**)&find_gpu=dlsym(mod,"mf_kfd_find_gpu");
    *(void**)&find_regions=dlsym(mod,"mf_kfd_find_regions");
    #define API(n) do { *(void **)(&api.n)=dlsym(hsa,"hsa_"#n);if(!api.n)fail(#n); } while(0)
    API(iterate_agents);API(agent_get_info);API(agent_iterate_regions);API(region_get_info);
    API(memory_allocate);API(memory_free);
    *(void**)&copy_bytes=dlsym(hsa,"hsa_memory_copy");
    if(!real_pack||!real_release||!find_gpu||!find_regions||!copy_bytes)fail("missing symbol");
    hsa_agent_t agent;mf_kfd_regions regions;
    if(find_gpu(&api,&agent)!=0||find_regions(&api,agent,&regions)!=0||!regions.coarse.handle)fail("coarse region unavailable");
    coarse=regions.coarse;fine=regions.fine;
    uint32_t flags=0;
    if(api.region_get_info(coarse,HSA_REGION_INFO_GLOBAL_FLAGS,&flags)!=0 ||
        !(flags&HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED))fail("wrong region flags");
    fprintf(stderr,"MF_CACHE_INIT coarse_flags=%u\n",flags);
}
bool mf_compute_pack_weight(const void *src,size_t stride,uint32_t k,uint32_t n,
                            mf_compute_decode_row decoder,mf_compute_weight *out) {
    pthread_mutex_lock(&lock);
    initialize();
    pthread_mutex_unlock(&lock);
    if(!real_pack(src,stride,k,n,decoder,out)) return false;
    pthread_mutex_lock(&lock);
    Entry *entry=calloc(1,sizeof(*entry));if(!entry)fail("entry allocation");
    entry->original=*out;
    void *packed=NULL,*scales=NULL;
    if(api.memory_allocate(coarse,out->packed_bytes,&packed)!=0 ||
       api.memory_allocate(coarse,out->scales_bytes,&scales)!=0)fail("coarse allocation");
    if(copy_bytes(packed,out->packed_host,out->packed_bytes)!=0 ||
       copy_bytes(scales,out->scales_host,out->scales_bytes)!=0)fail("initial staging");
    /* Read back through HSA and verify every byte before exposing device VAs.
     * This is startup-only verification, outside steady-state token windows. */
    size_t bytes=out->packed_bytes>out->scales_bytes?out->packed_bytes:out->scales_bytes;
    void *check=NULL;
    if(!fine.handle || api.memory_allocate(fine,bytes,&check)!=0)fail("temporary allocation");
    if(copy_bytes(check,packed,out->packed_bytes)!=0 ||
        memcmp(check,out->packed_host,out->packed_bytes))fail("packed staging parity");
    if(copy_bytes(check,scales,out->scales_bytes)!=0 ||
        memcmp(check,out->scales_host,out->scales_bytes))fail("scales staging parity");
    if(api.memory_free(check)!=0)fail("temporary free");
    /* Fine original allocations retain CPU access and lifecycle ownership.
     * The operator probe independently validates actual coarse reads. */
    entry->packed=(uint64_t)(uintptr_t)packed;entry->scales=(uint64_t)(uintptr_t)scales;
    out->packed_va=entry->packed;out->scales_va=entry->scales;
    entry->next=entries;entries=entry;
    total_bytes+=out->packed_bytes+out->scales_bytes;++total_weights;
    fprintf(stderr,"MF_CACHE_PACK weights=%zu bytes=%zu n=%u k=%u\n",total_weights,total_bytes,n,k);
    pthread_mutex_unlock(&lock);
    return true;
}
void mf_compute_release_weight(mf_compute_weight *out) {
    if(!out) return;
    pthread_mutex_lock(&lock);
    /* A release may precede packing on a rejected graph. */
    if(!real_release) {
        const char *path=getenv("MF_CACHE_MODULE");
        void *mod=path?dlopen(path,RTLD_NOW|RTLD_LOCAL):NULL;
        if(mod) *(void**)&real_release=dlsym(mod,"mf_compute_release_weight");
        if(!real_release)fail("release symbol");
    }
    Entry **cursor=&entries;
    while(*cursor && (*cursor)->packed!=out->packed_va)cursor=&(*cursor)->next;
    if(*cursor) {
        Entry *entry=*cursor;
        if(api.memory_free((void*)(uintptr_t)entry->packed)!=0 ||
           api.memory_free((void*)(uintptr_t)entry->scales)!=0)fail("coarse free");
        *out=entry->original;*cursor=entry->next;free(entry);++released;
    }
    real_release(out);
    pthread_mutex_unlock(&lock);
}
__attribute__((destructor)) static void summary(void) {
    fprintf(stderr,"MF_CACHE_SUMMARY weights=%zu bytes=%zu released=%zu\n",total_weights,total_bytes,released);
}
