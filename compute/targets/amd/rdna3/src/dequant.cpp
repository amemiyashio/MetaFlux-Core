#include "metaflux/operators/targets/amd_rdna3/dequant.hpp"

namespace metaflux::operators::amd_rdna3 {

Rdna3DequantExecutor::Rdna3DequantExecutor() = default;

OperatorStatus Rdna3DequantExecutor::execute(
    const mf_dequant_descriptor_t& desc, mf_compute_context* context) {
  if (context) return execute_context(TargetBackend::AmdRdna3,MF_COMPUTE_DEQUANT,&desc,sizeof(desc),context);
  if (desc.m == 0 || desc.n == 0 || desc.k == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.mode == MF_DEQUANT_MODE_NONE || desc.mode > MF_DEQUANT_MODE_W3A16) {
    return OperatorStatus::Unsupported;
  }

  if (desc.packed_weights_ptr == 0 || desc.scales_ptr == 0 ||
      desc.activation_ptr == 0 || desc.out_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }

  return OperatorStatus::Unsupported;
}

const char* Rdna3DequantExecutor::get_dequant_kernel_source() {
  return R"CL_KERNEL(
// MetaFlux RDNA3 (gfx1103) On-The-Fly W4A16 / W8A16 Dequantization GEMV Kernel
__attribute__((amdgpu_flat_work_group_size(256, 256)))
__kernel void dequant_gemv_w4a16(
    __global half* __restrict__ out,
    __global const uint* __restrict__ packed_w,
    __global const half* __restrict__ scales,
    __global const half* __restrict__ act,
    const uint M, const uint N, const uint K,
    const uint group_size) {
  // In-Register 4-bit / 8-bit Integer Bit-Unpacking and FP16 FMA Accumulation
}
)CL_KERNEL";
}

} // namespace metaflux::operators::amd_rdna3
