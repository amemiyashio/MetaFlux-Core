#ifdef NDEBUG
#undef NDEBUG
#endif
#include "metaflux/compute/amd/rdna3/dispatch.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* A CPU execution fixture interprets actual launch records from production
 * compute. Expected answers below come from fixed integer matrices. The GPU
 * parity tests separately execute the same routes through the real module. */
static unsigned launches,fail_launch;
static bool fail_wait;
static bool missing_kernel;
static uint64_t native_ticket=9;
static uint32_t native_grid_x,native_grid_y;
static unsigned char native_arguments[64];
static uint64_t generation=1;
uint64_t mf_kfd_bridge_generation(void) { return generation; }
int mf_kfd_bridge_alloc(size_t bytes,void **cpu,uint64_t *address) {
  *cpu=calloc(1,bytes);*address=(uint64_t)(uintptr_t)*cpu;return *cpu ? 0 : -1;
}
int mf_kfd_bridge_free(void *cpu,size_t bytes) { (void)bytes;free(cpu);return 0; }
uint64_t mf_kfd_bridge_get_kernel_object(const char *name) {
  if (missing_kernel) return 0;
  if (!strcmp(name,"cast_f32_to_f16")) return 1;
  if (!strncmp(name,"gemm_wmma_",10)) return 2;
  if (!strncmp(name,"gemv_w",6)) return 3;
  if (!strcmp(name,"split_k_reduce")) return 4;
  return 5;
}
uint32_t mf_kfd_bridge_get_kernel_group_segment_size(const char *name) { (void)name;return 0; }
uint64_t mf_kfd_bridge_launch_kernel(uint64_t kernel,const void *args,size_t size,
    uint32_t gx,uint32_t gy,uint32_t gz,uint16_t bx,uint16_t by,uint16_t bz,uint32_t lds,int wait) {
  assert(kernel && size<=sizeof(native_arguments));
  assert(gz==1 && bx==256 && by==1 && bz==1 && !lds && !wait);
  memcpy(native_arguments,args,size);native_grid_x=gx;native_grid_y=gy;
  return native_ticket;
}
double mf_queue_now(void) { return 0.0; }
bool mf_queue_flush(void) { return !fail_wait; }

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
  if (kernel==1) {
    struct args {uint64_t dst,src;uint32_t n,pad;};const struct args *a=data;
    const float *input=(const float *)(uintptr_t)a->src;
    uint16_t *output=(uint16_t *)(uintptr_t)a->dst;
    for (uint32_t i=0;i<a->n;++i) { _Float16 value=(_Float16)input[i];memcpy(output+i,&value,2); }
  } else if (kernel==2) {
    struct args {uint64_t c,a,b,scales;uint32_t m,n,k,group;};const struct args *a=data;
    float *output=(float *)(uintptr_t)a->c;const uint16_t *input=(const uint16_t *)(uintptr_t)a->a;
    assert(a->m%128U==0 && gy==a->m/128U);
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

static void decode_float_row(const void *source,float *output,int64_t count) {
  memcpy(output,source,(size_t)count*sizeof(float));
}
static void run_matmul(const mf_compute_weight *weight,uint32_t m) {
  const uint32_t k=weight->k,n=weight->n;
  float *input=malloc((size_t)m*k*sizeof(float)),*output=malloc((size_t)m*n*sizeof(float));
  assert(input && output);
  for (uint32_t row=0;row<m;++row) for (uint32_t j=0;j<k;++j) input[(size_t)row*k+j]=(float)(row%4U+1U)*0.25f;
  memset(output,0,(size_t)m*n*sizeof(float));
  mf_compute_matmul_request request={weight,m,(uint64_t)(uintptr_t)input,(uint64_t)(uintptr_t)output,output,(size_t)n*sizeof(float)};
  mf_compute_matmul_result result;
  assert(mf_compute_matmul(&request,&result));assert(result.batched==(m>=16));
  const float weight_sum=(weight->w4 ? -28.0f : -988.0f)*(float)(k/8U);
  for (uint32_t row=0;row<m;++row) for (uint32_t col=0;col<n;++col)
    assert(output[(size_t)row*n+col]==weight_sum*(float)(row%4U+1U)*0.25f);
  if (m==40) {
    size_t capacity;const uint16_t *scratch=mf_compute_activation_scratch(&capacity);
    assert(capacity>=(size_t)128*k*2U);
    for (size_t i=(size_t)m*k;i<(size_t)128*k;++i) assert(scratch[i]==0);
  }
  request.m=0;assert(!mf_compute_matmul(&request,&result));request.m=m;
  fail_launch=launches+1U;assert(!mf_compute_matmul(&request,&result));fail_launch=0;
  fail_wait=true;assert(!mf_compute_matmul(&request,&result));fail_wait=false;
  free(input);free(output);
}
static void native_submission(void) {
  mf_compute_native_request request={.kind=MF_COMPUTE_NATIVE_GEMM,.symbol="gemm",
      .c=11,.a=22,.b=33,.m=129,.n=256,.k=64};
  assert(mf_compute_submit_native(&request)==MF_COMPUTE_SUBMITTED);
  assert(native_grid_x==512 && native_grid_y==2);
  const struct {uint64_t c,a,b;uint32_t m,n,k;} expected={11,22,33,129,256,64};
  assert(!memcmp(native_arguments,&expected,36));
  request.m=1;assert(mf_compute_submit_native(&request)==MF_COMPUTE_SUBMITTED);
  assert(native_grid_x==256 && native_grid_y==1);
  const struct {uint64_t c,a,b;uint32_t n,k,split;} gemv={11,22,33,256,64,1};
  assert(!memcmp(native_arguments,&gemv,36));
  native_ticket=0;assert(mf_compute_submit_native(&request)==MF_COMPUTE_SUBMIT_FAILED);native_ticket=9;
  missing_kernel=true;assert(mf_compute_submit_native(&request)==MF_COMPUTE_SUBMIT_UNSUPPORTED);missing_kernel=false;
  request.kind=MF_COMPUTE_NATIVE_NORM;request.rows=3;request.hidden=64;request.eps=1e-5f;
  assert(mf_compute_submit_native(&request)==MF_COMPUTE_SUBMITTED);
  assert(native_grid_x==768 && native_grid_y==1);
  request.kind=MF_COMPUTE_NATIVE_BINARY;request.elements=2048;
  assert(mf_compute_submit_native(&request)==MF_COMPUTE_SUBMITTED);
  assert(native_grid_x==512 && native_grid_y==1);
  request.kind=MF_COMPUTE_NATIVE_NONE;
  assert(mf_compute_submit_native(&request)==MF_COMPUTE_SUBMIT_UNSUPPORTED);
  request.a=0;assert(mf_compute_submit_native(&request)==MF_COMPUTE_SUBMIT_FAILED);
}
int main(void) {
  native_submission();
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
  const uint64_t previous_generation=weight.generation;
  ++generation;
  float input=1,output=0;
  mf_compute_matmul_request stale={&weight,1,(uint64_t)(uintptr_t)&input,(uint64_t)(uintptr_t)&output,&output,N*sizeof(float)};
  mf_compute_matmul_result result;
  assert(!mf_compute_matmul(&stale,&result));
  generation=previous_generation;
  mf_compute_release_weight(&weight);assert(!weight.packed_va && !weight.scales_va);
  weights[0]=NAN;
  if (w4) assert(!mf_compute_pack_weight(weights,K*sizeof(float),K,N,decode_float_row,&weight));
  mf_compute_binary_request binary={.a=1,.b=2,.c=3,.n=4};
  assert(!mf_compute_binary((mf_compute_binary_kind)99,&binary));
  mf_compute_norm_request norm={0};assert(!mf_compute_norm(&norm));
  mf_compute_attention_request attention={0};assert(!mf_compute_attention(&attention));
  free(weights);return 0;
}
