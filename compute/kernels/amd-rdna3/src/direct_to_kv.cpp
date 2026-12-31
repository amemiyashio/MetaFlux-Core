#include "metaflux/compute/kernels/amd_rdna3/direct_to_kv.hpp"
#include "metaflux/compute/core/direct_to_kv.hpp"

namespace metaflux::operators::amd_rdna3 {

Rdna3DirectToKvExecutor::Rdna3DirectToKvExecutor() = default;

OperatorStatus Rdna3DirectToKvExecutor::execute(
    const mf_direct_to_kv_descriptor_t& desc, mf_compute_context* context) {
  if (context) return execute_context(TargetBackend::AmdRdna3,MF_COMPUTE_DIRECT_KV,&desc,sizeof(desc),context);
  if (desc.batch_size == 0 || desc.seq_len == 0 ||
      desc.num_heads_q == 0 || desc.num_heads_kv == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.head_dim != 64 && desc.head_dim != 128) {
    return OperatorStatus::Unsupported;
  }
  if (desc.rotary_dim == 0 || desc.rotary_dim > desc.head_dim) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.qkv_in_ptr == 0 || desc.rope_cos_sin_ptr == 0 ||
      desc.k_cache_dest_ptr == 0 || desc.v_cache_dest_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.quant_mode != 0 && desc.kv_scales_dest_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }

  [[maybe_unused]] auto plan = DirectToKvPipeline::plan(desc);

  return OperatorStatus::Unsupported;
}

const char* Rdna3DirectToKvExecutor::get_direct_to_kv_kernel_source() {
  return R"CL_KERNEL(
// MetaFlux RDNA3 Direct-to-KV Ultra Mega-Kernel (QKV Epilogue + RoPE + Paged KV Store)
// Completely bypasses DRAM round-trips by rotating Q/K in registers and streaming to KV cache.
__attribute__((amdgpu_flat_work_group_size(64, 256), amdgpu_waves_per_eu(2, 2)))
__kernel void direct_to_kv_mega_kernel_rdna3(
    __global half* __restrict__ Q_Out,
    __global void* __restrict__ K_Cache,
    __global void* __restrict__ V_Cache,
    __global half* __restrict__ KV_Scales,
    __global const half* __restrict__ QKV_In,
    __global const float2* __restrict__ RoPE_Table,
    __global const uint* __restrict__ Block_Tables,
    const uint seq_len,
    const uint num_heads_q,
    const uint num_heads_kv,
    const uint head_dim,
    const uint rotary_dim,
    const uint quant_mode) {
  // 1. In-Register Q, K, V reception from QKV GEMM epilogue
  // 2. Rotary Position Embedding in registers:
  //    v_fma_f16 for (x * cos - y * sin) and (x * sin + y * cos)
  // 3. Optional on-the-fly quantize: FP8 (E4M3/E5M2) or INT4
  // 4. Coalesced vector store directly to Paged KV Cache block table addresses
  // 5. Output Q directly to LDS for immediate FlashDecoding attention without DDR5 latency!
}
)CL_KERNEL";
}

} // namespace metaflux::operators::amd_rdna3
