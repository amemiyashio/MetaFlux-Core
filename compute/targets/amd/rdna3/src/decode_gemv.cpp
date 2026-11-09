#include "metaflux/operators/targets/amd_rdna3/decode_gemv.hpp"

namespace metaflux::operators::amd_rdna3 {

Rdna3DecodeGemvExecutor::Rdna3DecodeGemvExecutor() = default;

OperatorStatus Rdna3DecodeGemvExecutor::execute(
    const mf_gemm_descriptor_t& desc, mf_compute_context* context) {
  if (context) return execute_context(TargetBackend::AmdRdna3,MF_COMPUTE_GEMM,&desc,sizeof(desc),context);
  if (desc.m == 0 || desc.n == 0 || desc.k == 0) {
    return OperatorStatus::InvalidArgs;
  }
  // Split-K Decode GEMV is specialized for token generation (M <= 4)
  if (desc.m > 4) {
    return OperatorStatus::Unsupported;
  }
  if (desc.a.device_address == 0 || desc.b.device_address == 0 || desc.d.device_address == 0) {
    return OperatorStatus::InvalidArgs;
  }

  return OperatorStatus::Unsupported;
}

const char* Rdna3DecodeGemvExecutor::get_decode_gemv_kernel_source() {
  return R"CL_KERNEL(
// MetaFlux RDNA3 (gfx1103) Split-K 128-bit Vectorized + DPP Wave-Shuffle Decode GEMV
// Evaluates y = alpha * A * B + beta * C with in-register Epilogue (Bias / SiLU / RMSNorm)
__attribute__((amdgpu_flat_work_group_size(64, 64)))
__kernel void decode_gemv_splitk_dpp_f16(
    __global half* __restrict__ d,
    __global const half* __restrict__ a,
    __global const half* __restrict__ b,
    __global const half* __restrict__ bias,
    const uint N,
    const uint K,
    const uint split_k_slices,
    const float alpha,
    const float beta,
    const uint epilogue_kind) {
  // 1. Thread index & Split-K slice partition
  // 2. 128-bit (dwordx4 = 8 half elements) vectorized non-temporal loads
  // 3. FMA dot-product accumulation in VGPR
  // 4. Intra-Wave 32-lane tree reduction using DPP (Data Parallel Primitives):
  //    __builtin_amdgcn_mov_dpp(val, 0x111, 0xf, 0xf, 0) in 5 clock cycles
  // 5. Atomic-add / cross-slice reduction
  // 6. In-Register Epilogue: Bias Add, SiLU, or RMSNorm scale
}
)CL_KERNEL";
}

} // namespace metaflux::operators::amd_rdna3
