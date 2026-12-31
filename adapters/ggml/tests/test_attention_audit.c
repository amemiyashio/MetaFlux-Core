#define _GNU_SOURCE
#include "ggml.h"
#include "metaflux_ops.h"
#include "metaflux_compute.h"
#include "metaflux_quant.h"
#include "metaflux/hal/gpu/amd_kfd/bridge.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>

/* Exercise the real adapter dispatch with a device stub. Tensor contents can
 * be host-inaccessible: normal dispatch may describe them, but must not scan
 * them for diagnostics. Real GPU numerical parity is a separate check. */
static unsigned submissions;
bool mf_gpu_compute_enabled(void) { return true; }
mf_compute_context mf_runtime_amd_context(void) { return (mf_compute_context){0}; }
int mf_kfd_bridge_register_host_range(void *p,size_t n,uint64_t *va) {
    if (!p || !n || !va) return -1;
    *va=(uint64_t)(uintptr_t)p;return 0;
}
mf_backend_status_v1 mf_compute_invoke(mf_compute_context *context,uint32_t operation,
    const void *request,size_t size,void *result,size_t result_size) {
    (void)context;(void)result;(void)result_size;
    if (operation!=MF_COMPUTE_ATTENTION || size!=sizeof(mf_compute_attention_request)) return MF_BACKEND_INVALID_ARGUMENT;
    const mf_compute_attention_request *r=request;
    if (r->dv!=8 || r->n_kv!=1 || r->n_head!=1 || r->n_q!=1) return MF_BACKEND_INVALID_ARGUMENT;
    ++submissions;return MF_BACKEND_SUCCESS;
}
int main(int argc,char **argv) {
    if (argc!=2) return 2;
    const struct rlimit no_core={0,0};setrlimit(RLIMIT_CORE,&no_core);
    const bool enabled=strcmp(argv[1],"budget")==0;
    if (strcmp(argv[1],"unset")==0) unsetenv("MF_ATTN_AUDIT");
    else setenv("MF_ATTN_AUDIT",enabled?"1":"0",1);
    const size_t page_size=(size_t)sysconf(_SC_PAGESIZE);
    unsigned char *page=mmap(NULL,page_size,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if (page==MAP_FAILED) return 2;
    struct ggml_init_params params={.mem_size=ggml_tensor_overhead()*8,.no_alloc=true};
    struct ggml_context *ctx=ggml_init(params);if (!ctx) return 2;
    struct ggml_tensor *q=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,8,1,1);
    struct ggml_tensor *k=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,8,1,1);
    struct ggml_tensor *v=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,8,1,1);
    struct ggml_tensor *out=ggml_flash_attn_ext(ctx,q,k,v,NULL,1.f,0.f,0.f);
    if (!ggml_prec_set_acc(out,GGML_PREC_F32)) return 2;
    q->data=page;k->data=page+64;v->data=page+128;out->data=page+192;
    bool ok=mf_ops_supported(out);
    if (enabled) {
        for (int i=0;i<8;++i) {((_Float16 *)v->data)[i]=1;((float *)out->data)[i]=2;}
        int fds[2];if (pipe(fds)) return 2;
        const int saved=dup(STDERR_FILENO);if (saved<0 || dup2(fds[1],STDERR_FILENO)<0) return 2;
        close(fds[1]);ok=mf_ops_dispatch(out)&&ok;
        fflush(stderr);if (dup2(saved,STDERR_FILENO)<0) return 2;close(saved);
        char log[2048]={0};const ssize_t got=read(fds[0],log,sizeof(log)-1);close(fds[0]);
        ok=got>0 && strstr(log,"AUDIT MISMATCH") && ok;
    }
    if (mprotect(page,page_size,PROT_NONE)) return 2;
    ok=mf_ops_dispatch(out)&&ok;
    ok=ok && submissions==(enabled?2U:1U);
    munmap(page,page_size);ggml_free(ctx);
    printf("attention audit %s: %s\n",argv[1],ok?"PASS":"FAIL");
    return ok?0:1;
}
