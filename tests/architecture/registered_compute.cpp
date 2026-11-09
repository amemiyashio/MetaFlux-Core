#ifdef NDEBUG
#undef NDEBUG
#endif
#include "metaflux/operators/targets/amd_rdna3/gemm_wmma.hpp"
#include "metaflux/compute/amd/rdna3/dispatch.h"
#include "kfd_driver_bridge.h"
#include "metaflux/runtime/amd.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>
static void decode(const void* source,float* target,int64_t count) {
  std::memcpy(target,source,static_cast<std::size_t>(count)*sizeof(float));
}
int main() {
  using namespace metaflux::operators;
  assert(mf_kfd_bridge_init(nullptr,1)==-1 && !mf_kfd_bridge_is_active());
  assert(mf_kfd_bridge_init(nullptr,0)==0);
  assert(mf_kfd_bridge_get_kernel_object("elementwise_add_f32")==0);
  assert(mf_kfd_bridge_shutdown()==0);
  assert(mf_kfd_bridge_init("bad",3)==-1 && !mf_kfd_bridge_is_active());
  if (mf_runtime_amd_init()) { std::cerr<<"mandatory registered compute device unavailable\n";return 1; }
  constexpr std::uint32_t k=256,n=128;
  std::vector<float> source(static_cast<std::size_t>(k)*n);
  for (std::uint32_t col=0;col<n;++col)
    for (std::uint32_t row=0;row<k;++row) source[static_cast<std::size_t>(col)*k+row]=static_cast<float>(static_cast<int>(row%8U)-7);
  mf_compute_weight weight{};
  assert(mf_compute_pack_weight(source.data(),k*sizeof(float),k,n,decode,&weight));
  assert(weight.w4);
  amd_rdna3::register_amd_rdna3_operators();
  auto executor=OperatorRegistry::instance().get_gemm(TargetBackend::AmdRdna3);
  assert(executor);
  auto context=mf_runtime_amd_context();
  for (const std::uint32_t m:{1U,40U,128U}) {
    void* input=nullptr;void* output=nullptr;std::uint64_t input_va=0,output_va=0;
    const std::size_t input_bytes=static_cast<std::size_t>(m)*k*sizeof(float);
    const std::size_t output_bytes=static_cast<std::size_t>(m)*n*sizeof(float);
    assert(!mf_kfd_bridge_alloc(input_bytes,&input,&input_va));
    assert(!mf_kfd_bridge_alloc(output_bytes,&output,&output_va));
    auto* input_values=static_cast<float*>(input);auto* output_values=static_cast<float*>(output);
    for (std::size_t i=0;i<input_bytes/sizeof(float);++i) input_values[i]=0.25f;
    for (std::size_t i=0;i<output_bytes/sizeof(float);++i) output_values[i]=777.0f;
    mf_gemm_descriptor_t request{};
    request.m=m;request.n=n;request.k=k;request.alpha=1.0f;
    request.algorithm_hint=MF_GEMM_ALGO_W4A16_QUANTIZED;
    request.quant_group_size=32;request.quant_flags=MF_GEMM_QUANT_W4_OFFSET_BINARY_GROUP32;
    request.quant_scale_address=weight.scales_va;
    request.a.device_address=input_va;request.b.device_address=weight.packed_va;request.d.device_address=output_va;
    request.a.dtype=request.d.dtype=MF_OPERATOR_DTYPE_F32;request.b.dtype=MF_OPERATOR_DTYPE_I4;
    request.a.rank=request.b.rank=request.d.rank=2;
    request.a.shape[0]=m;request.a.shape[1]=k;request.b.shape[0]=k;request.b.shape[1]=n;
    request.d.shape[0]=m;request.d.shape[1]=n;
    auto wrong=request;wrong.algorithm_hint=MF_GEMM_ALGO_FP8_WMMA;
    assert(executor->execute(wrong,&context)==OperatorStatus::Unsupported);
    assert(output_values[0]==777.0f);
    const auto generation=context.generation;
    ++context.generation;
    assert(executor->execute(request,&context)==OperatorStatus::ExecutionFailed);
    assert(output_values[0]==777.0f);context.generation=generation;
    assert(executor->execute(request,&context)==OperatorStatus::Success);
    for (std::size_t i=0;i<output_bytes/sizeof(float);++i) assert(output_values[i]==-224.0f);
    assert(!mf_kfd_bridge_free(input,input_bytes));assert(!mf_kfd_bridge_free(output,output_bytes));
  }
  mf_compute_release_weight(&weight);
  assert(!mf_kfd_bridge_shutdown());
  std::cout<<"Registered C++ GEMM executed native W4 output through common compute and runtime contracts\n";
}
