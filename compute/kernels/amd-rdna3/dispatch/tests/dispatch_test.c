#ifdef NDEBUG
#undef NDEBUG
#endif
#include "metaflux/compute/kernels/amd_rdna3/device_ops.h"
#include "metaflux/compute/kernels/amd_rdna3/dispatch.h"
#include "metaflux/contracts/hal/execution.h"
#include "metaflux/runtime/client/amd_direct.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* A CPU execution fixture interprets actual launch records from production
 * compute. Expected answers below come from fixed integer matrices. The GPU
 * parity tests separately execute the same routes through the real module. */
static unsigned launches,fail_launch,cast_launches,table_launches;
static bool fail_wait;
static bool missing_kernel;
static bool missing_group_size;
static unsigned metadata_queries;
static uint64_t generation=1;
int mf_kfd_bridge_init(const void* code,size_t size) { return code && size ? 0 : -1; }
uint64_t mf_kfd_bridge_generation(void) { return generation; }
int mf_kfd_bridge_alloc(size_t bytes,void **cpu,uint64_t *address) {
  *cpu=calloc(1,bytes);*address=(uint64_t)(uintptr_t)*cpu;return *cpu ? 0 : -1;
}
int mf_kfd_bridge_alloc_raw(size_t bytes,void **cpu,uint64_t *address) {
  return mf_kfd_bridge_alloc(bytes,cpu,address);
}
uint32_t mf_kfd_bridge_cu_count(void) { return 12U; }
int mf_kfd_bridge_free(void *cpu,size_t bytes) { (void)bytes;free(cpu);return 0; }
uint64_t mf_kfd_bridge_get_kernel_object(const char *name) {
  if (missing_kernel) return 0;
  if (!strcmp(name,"cast_f32_to_f16")) return 1;
  if (!strcmp(name,"rope_table_f32")) return 6;
  if (!strcmp(name,"gemm_wmma_w4a16_64x128")) return 7;
  if (!strncmp(name,"gemm_wmma_",10)) return 2;
  if (!strncmp(name,"gemv_w",6)) return 3;
  if (!strcmp(name,"split_k_reduce")) return 4;
  return 5;
}
uint32_t mf_kfd_bridge_get_kernel_group_segment_size(const char *name) { (void)name;return 0; }
int mf_kfd_bridge_query_kernel_group_segment_size(const char *name, uint32_t *size) {
  (void)name;
  ++metadata_queries;
  if (missing_group_size) return -1;
  *size=0;
  return 0;
}
int mf_kfd_bridge_begin_operation(uint64_t expected) { return expected==generation ? 0 : -1; }
void mf_kfd_bridge_end_operation(void) {}
uint32_t mf_kfd_bridge_queue_depth(void) { return 1024; }
mf_backend_status_v1 mf_kfd_bridge_binding(mf_backend_binding_v1* out) {
  *out=(mf_backend_binding_v1){.struct_size=sizeof(*out),.generation=generation};
  return MF_BACKEND_SUCCESS;
}
bool mf_queue_bind(const mf_backend_binding_v1* binding,uint32_t depth) {
  assert(depth==1024 && binding->generation==generation);return true;
}
int mf_kfd_bridge_resolve_host(uint64_t owner,uint64_t address,size_t bytes,void** host) {
  (void)owner;(void)address;(void)bytes;(void)host;return -1;
}
static uint64_t flush_count;
static uint64_t graph_epoch;
double mf_queue_now(void) { return 0.0; }
bool mf_queue_flush(void) { ++flush_count; return !fail_wait; }
uint64_t mf_queue_flushes(void) { return flush_count; }
void mf_queue_begin_graph(void) { ++graph_epoch; }
uint64_t mf_queue_graph_epoch(void) { return graph_epoch; }
void mf_queue_set_graph_async(bool enabled) { (void)enabled; }
bool mf_queue_is_graph_async(void) { return false; }

static float half_value(uint16_t bits) { _Float16 value;memcpy(&value,&bits,2);return (float)value; }
static float packed_weight(uint64_t packed,uint64_t scales,uint32_t n,uint32_t k,uint32_t col,uint32_t group) {
  const bool w4=mf_compute_weights_are_w4();
  const uint32_t lanes=w4 ? 8U : 4U;
  uint32_t word=((const uint32_t *)(uintptr_t)packed)[(size_t)(k/lanes)*n+col];
  int value=w4 ? (int)((word>>(4U*(k%8U)))&15U)-8 :
      (int)(int8_t)((word>>(8U*(k%4U)))&255U);
  return (float)value*half_value(((const uint16_t *)(uintptr_t)scales)[(size_t)(k/group)*n+col]);
}
bool mf_queue_launch(uint64_t kernel,const void *data,size_t size,uint32_t gx,uint32_t gy,
    uint32_t gz,uint16_t bx,uint16_t by,uint16_t bz,uint32_t lds) {
  (void)size;(void)gx;(void)gz;(void)bx;(void)by;(void)bz;(void)lds;
  ++launches;if (fail_launch && launches==fail_launch) return false;
  if (kernel==6) ++table_launches;
  if (kernel==1) {
    ++cast_launches;
    struct args {uint64_t dst,src;uint32_t n,pad;};const struct args *a=data;
    const float *input=(const float *)(uintptr_t)a->src;
    uint16_t *output=(uint16_t *)(uintptr_t)a->dst;
    for (uint32_t i=0;i<a->n;++i) { _Float16 value=(_Float16)input[i];memcpy(output+i,&value,2); }
  } else if (kernel==2 || kernel==7) {
    struct args {uint64_t c,a,b,scales;uint32_t m,n,k,group;};const struct args *a=data;
    float *output=(float *)(uintptr_t)a->c;const uint16_t *input=(const uint16_t *)(uintptr_t)a->a;
    const uint32_t tile=kernel==7 ? 64U : 128U;
    assert(a->m%tile==0 && gy==a->m/tile);
    for (uint32_t row=0;row<a->m;++row) for (uint32_t col=0;col<a->n;++col) {
      float sum=0;
      for (uint32_t k=0;k<a->k;++k) sum+=half_value(input[(size_t)row*a->k+k])*packed_weight(a->b,a->scales,a->n,k,col,a->group);
      output[(size_t)row*a->n+col]=sum;
    }
  } else if (kernel==3) {
    struct args {uint64_t c,a,b,scales;uint32_t n,k,split,group;};const struct args *a=data;
    float *output=(float *)(uintptr_t)a->c;const uint16_t *input=(const uint16_t *)(uintptr_t)a->a;
    assert(gy==a->split && a->k%a->split==0);
    for (uint32_t part=0;part<a->split;++part) for (uint32_t col=0;col<a->n;++col) {
      float sum=0;
      for (uint32_t k=part*(a->k/a->split);k<(part+1U)*(a->k/a->split);++k)
        sum+=half_value(input[k])*packed_weight(a->b,a->scales,a->n,k,col,a->group);
      output[(size_t)part*a->n+col]=sum;
    }
  } else if (kernel==4) {
    struct args {uint64_t c,partial,bias;uint32_t elements,n,split,epilogue;};const struct args *a=data;
    float *output=(float *)(uintptr_t)a->c;const float *parts=(const float *)(uintptr_t)a->partial;
    assert(!a->bias && !a->epilogue);
    for (uint32_t col=0;col<a->elements;++col) {
      float sum=0;for (uint32_t part=0;part<a->split;++part) sum+=parts[(size_t)part*a->n+col];
      output[col]=sum;
    }
  }
  return true;
}
bool mf_queue_enqueue_flags(uint64_t kernel,const void *data,size_t size,uint32_t gx,uint32_t gy,
    uint32_t gz,uint16_t bx,uint16_t by,uint16_t bz,uint32_t lds,uint32_t flags) {
  (void)flags;
  return mf_queue_launch(kernel,data,size,gx,gy,gz,bx,by,bz,lds);
}
bool mf_queue_enqueue(uint64_t kernel,const void *data,size_t size,uint32_t gx,uint32_t gy,
    uint32_t gz,uint16_t bx,uint16_t by,uint16_t bz,uint32_t lds) {
  return mf_queue_launch(kernel,data,size,gx,gy,gz,bx,by,bz,lds);
}

static void decode_float_row(const void *source,float *output,int64_t count) {
  memcpy(output,source,(size_t)count*sizeof(float));
}
static bool invoke_matmul(const mf_compute_matmul_request* request,mf_compute_matmul_result* result) {
  mf_compute_context context=mf_runtime_amd_context();
  return mf_compute_invoke(&context,MF_COMPUTE_GEMM,request,sizeof(*request),
                           result,sizeof(*result))==MF_BACKEND_SUCCESS;
}
static void run_matmul(const mf_compute_weight *weight,uint32_t m) {
  const uint32_t k=weight->k,n=weight->n;
  float *input=malloc((size_t)m*k*sizeof(float)),*output=malloc((size_t)m*n*sizeof(float));
  assert(input && output);
  for (uint32_t row=0;row<m;++row) for (uint32_t j=0;j<k;++j) input[(size_t)row*k+j]=(float)(row%4U+1U)*0.25f;
  memset(output,0,(size_t)m*n*sizeof(float));
  mf_compute_matmul_request request={weight,m,(uint64_t)(uintptr_t)input,(uint64_t)(uintptr_t)output,output,(size_t)n*sizeof(float)};
  mf_compute_matmul_result result;
  const unsigned before=launches;
  missing_kernel=true;assert(!invoke_matmul(&request,&result));missing_kernel=false;
  missing_group_size=true;assert(!invoke_matmul(&request,&result));missing_group_size=false;
  assert(launches==before);
  assert(invoke_matmul(&request,&result));assert(result.batched==(m>=16));
  const unsigned prepared=metadata_queries;
  assert(invoke_matmul(&request,&result) && metadata_queries==prepared);
  const float weight_sum=(weight->w4 ? -28.0f : -988.0f)*(float)(k/8U);
  for (uint32_t row=0;row<m;++row) for (uint32_t col=0;col<n;++col)
    assert(output[(size_t)row*n+col]==weight_sum*(float)(row%4U+1U)*0.25f);
  if (m==40) {
    size_t capacity;const uint16_t *scratch=mf_compute_activation_scratch(&capacity);
    assert(capacity>=(size_t)128*k*2U);
    for (size_t i=(size_t)m*k;i<(size_t)128*k;++i) assert(scratch[i]==0);
  }
  if (m==1) {
    unsigned initial=cast_launches;
    assert(mf_compute_matmul_prepared(&request,&result,1));
    assert(mf_compute_matmul_prepared(&request,&result,1));
    assert(cast_launches==initial+1 && output[0]==weight_sum*0.25f);
    for (uint32_t j=0;j<k;++j) input[j]=0.5f;
    assert(mf_compute_matmul_prepared(&request,&result,2));
    assert(cast_launches==initial+2 && output[0]==weight_sum*0.5f);
    assert(invoke_matmul(&request,&result));
    assert(mf_compute_matmul_prepared(&request,&result,2));
    assert(cast_launches==initial+4);
  }
  request.m=0;assert(!invoke_matmul(&request,&result));request.m=m;
  fail_launch=launches+1U;assert(!invoke_matmul(&request,&result));fail_launch=0;
  fail_wait=true;assert(!invoke_matmul(&request,&result));fail_wait=false;
  free(input);free(output);
}
static void test_rope_preparation(void) {
  int32_t positions[]={2,1};
  mf_compute_rope_request r={.dst=1,.src=1,.rows=2,.n_head=1,.head_dim=8,.n_dims=8,
    .n_tokens=2,.positions=positions,.positions_va=(uintptr_t)positions,
    .freq_base=10000.0f,.freq_scale=1.0f,.attn_factor=1.0f};
  assert(mf_compute_rope_prepared(&r,7));
  assert(mf_compute_rope_prepared(&r,7) && table_launches==1);
  r.freq_scale=0.5f;
  assert(mf_compute_rope_prepared(&r,7) && table_launches==2);
  positions[0]=3;
  assert(mf_compute_rope_prepared(&r,8) && table_launches==3);
  assert(mf_compute_rope(&r) && table_launches==4);
  assert(mf_compute_rope_prepared(&r,8) && table_launches==5);
  fail_launch=launches+1;
  assert(!mf_compute_rope_prepared(&r,9));
  fail_launch=0;
  assert(mf_compute_rope_prepared(&r,8) && table_launches==6);
}

int main(void) {
  test_rope_preparation();
  enum { K=256,N=128 };
  float *weights=malloc((size_t)K*N*sizeof(float));assert(weights);
  const bool w4=mf_compute_weights_are_w4();
  for (uint32_t col=0;col<N;++col) for (uint32_t k=0;k<K;++k)
    weights[(size_t)col*K+k]=(float)((int)(k%8U)-(w4 ? 7 : 127));
  mf_compute_weight weight;
  assert(mf_compute_pack_weight(weights,K*sizeof(float),K,N,decode_float_row,&weight));
  assert(weight.w4==w4 && weight.k==K && weight.n==N);
  for (uint32_t col=0;col<N;++col) {
    assert(((uint32_t *)weight.packed_host)[col]==(w4 ? UINT32_C(0x87654321) : UINT32_C(0x84838281)));
    assert(((uint16_t *)weight.scales_host)[col]==UINT16_C(0x3c00));
  }
  run_matmul(&weight,1);run_matmul(&weight,128);run_matmul(&weight,40);
  mf_compute_context stale_context=mf_runtime_amd_context();
  const uint64_t previous_generation=weight.generation;
  ++generation;
  float input=1,output=0;
  mf_compute_matmul_request stale={&weight,1,(uint64_t)(uintptr_t)&input,(uint64_t)(uintptr_t)&output,&output,N*sizeof(float)};
  mf_compute_matmul_result result;
  assert(!mf_compute_matmul(&stale,&result));
  const unsigned before=launches;
  assert(mf_compute_invoke(&stale_context,MF_COMPUTE_GEMM,&stale,sizeof(stale),
                           &result,sizeof(result))==MF_BACKEND_DEVICE_LOST);
  assert(launches==before);
  generation=previous_generation;
  mf_compute_context context=mf_runtime_amd_context();
  assert(mf_compute_invoke_format(&context,MF_COMPUTE_GEMM,MF_COMPUTE_ARGUMENTS_PREPARED,
      &stale,sizeof(stale),&result,sizeof(result))==MF_BACKEND_UNSUPPORTED);
  assert(mf_compute_invoke_format(&context,MF_COMPUTE_GEMM,99,
      &stale,sizeof(stale),&result,sizeof(result))==MF_BACKEND_UNSUPPORTED);
  assert(launches==before);
  mf_compute_release_weight(&weight);assert(!weight.packed_va && !weight.scales_va);
  ++generation;
  assert(mf_compute_pack_weight(weights,K*sizeof(float),K,N,decode_float_row,&weight));
  run_matmul(&weight,1);
  mf_compute_release_weight(&weight);
  weights[0]=NAN;
  if (w4) assert(!mf_compute_pack_weight(weights,K*sizeof(float),K,N,decode_float_row,&weight));
  mf_compute_binary_request binary={.a=1,.b=2,.c=3,.n=4};
  assert(!mf_compute_binary((mf_compute_binary_kind)99,&binary));
  mf_compute_norm_request norm={0};assert(!mf_compute_norm(&norm));
  mf_compute_attention_request attention={0};assert(!mf_compute_attention(&attention));
  /* Verify pluggable device_ops vtable override and restore. */
  {
    const mf_rdna3_device_ops *def = mf_rdna3_default_device_ops();
    assert(mf_rdna3_get_device_ops() == def);
    mf_rdna3_device_ops custom = *def;
    mf_rdna3_set_device_ops(&custom);
    assert(mf_rdna3_get_device_ops() == &custom);
    mf_rdna3_set_device_ops(NULL);
    assert(mf_rdna3_get_device_ops() == def);
  }
  free(weights);return 0;
}
