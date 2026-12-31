#include "metaflux/compute/kernels/amd_rdna3/flash_decoding.hpp"
#include "metaflux/compute/core/flash_decoding.hpp"

namespace metaflux::operators::amd_rdna3 {

Rdna3FlashDecodingExecutor::Rdna3FlashDecodingExecutor() = default;

OperatorStatus Rdna3FlashDecodingExecutor::execute(
    const mf_flash_decoding_descriptor_t& desc, mf_compute_context* context) {
  if (context) return execute_context(TargetBackend::AmdRdna3,MF_COMPUTE_FLASH_DECODING,&desc,sizeof(desc),context);
  if (desc.batch_size == 0 || desc.num_heads_q == 0 || desc.num_heads_kv == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.head_dim != 64 && desc.head_dim != 128) {
    return OperatorStatus::Unsupported;
  }
  if (desc.seq_len_kv == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.q_ptr == 0 || desc.k_cache_ptr == 0 || desc.v_cache_ptr == 0 || desc.out_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }

  // Validate KV Cache data type and scales
  bool is_compressed = (desc.kv_dtype == MF_OPERATOR_DTYPE_FP8_E4M3 ||
                        desc.kv_dtype == MF_OPERATOR_DTYPE_FP8_E5M2 ||
                        desc.kv_dtype == MF_OPERATOR_DTYPE_I4 ||
                        desc.kv_dtype == MF_OPERATOR_DTYPE_U4);
  bool is_supported_dtype = (desc.kv_dtype == MF_OPERATOR_DTYPE_F16 ||
                             desc.kv_dtype == MF_OPERATOR_DTYPE_BF16 ||
                             is_compressed);
  if (!is_supported_dtype) {
    return OperatorStatus::Unsupported;
  }

  if (is_compressed && desc.kv_scale_ptr == 0) {
    return OperatorStatus::InvalidArgs;
  }

  // Plan FlashDecoding chunking
  auto plan = FlashDecodingPlanner::plan(desc, 24);
  if (plan.requires_reduction && (desc.mid_out_ptr == 0 || desc.mid_lse_ptr == 0)) {
    return OperatorStatus::InvalidArgs;
  }

  return OperatorStatus::Unsupported;
}

const char* Rdna3FlashDecodingExecutor::get_flash_decoding_stage1_kernel_source() {
  return R"CL_KERNEL(
// MetaFlux RDNA3 (gfx1103) FlashDecoding Stage 1: Parallel Chunked Attention with KV Dequantization
// Splits long KV sequence dimension into BK=256 chunks across 24 SIMDs for 100% CU utilization.
__attribute__((amdgpu_flat_work_group_size(64, 256), amdgpu_waves_per_eu(2, 2)))
__kernel void flash_decoding_stage1_rdna3(
    __global float* __restrict__ MidOut,
    __global float2* __restrict__ MidLSE,
    __global const half* __restrict__ Q,
    __global const void* __restrict__ K_Cache,
    __global const void* __restrict__ V_Cache,
    __global const half* __restrict__ KV_Scales,
    const uint seq_len_kv,
    const uint head_dim,
    const uint chunk_size,
    const float sm_scale,
    const uint kv_dtype) {
  // 1. Load 1 Query vector into VGPRs (1x64 or 1x128 FP16)
  // 2. Loop over local chunk [chunk_start, chunk_end):
  //    a. Vectorized fetch of K tokens (dwordx4) from DDR5
  //    b. If compressed (FP8 E4M3/E5M2 or INT4), in-register dequant using v_cvt / v_perm + scale
  //    c. Dot product Q * K^T via DPP wave32 reduction: __builtin_amdgcn_update_dpp
  //    d. Online running max (m_chunk) and running sum (l_chunk) update
  //    e. Accumulate partial output: O_chunk = O_chunk * rescale + exp(S - m) * V
  // 3. Write partial O_chunk to MidOut and (m_chunk, l_chunk) to MidLSE
}
)CL_KERNEL";
}

const char* Rdna3FlashDecodingExecutor::get_flash_decoding_stage2_kernel_source() {
  return R"CL_KERNEL(
// MetaFlux RDNA3 (gfx1103) FlashDecoding Stage 2: Hierarchical Chunk Reduction
// Combines partial outputs across chunks into final attention output in a single fast wave pass.
__attribute__((amdgpu_flat_work_group_size(32, 64), amdgpu_waves_per_eu(1, 1)))
__kernel void flash_decoding_stage2_reduction_rdna3(
    __global half* __restrict__ Out,
    __global const float* __restrict__ MidOut,
    __global const float2* __restrict__ MidLSE,
    const uint num_chunks,
    const uint head_dim) {
  // 1. One wave (32 threads) processes one (batch, head)
  // 2. Read all (m_c, l_c) pairs from MidLSE and find global maximum m_global via DPP max
  // 3. Compute rescale_c = exp(m_c - m_global) and l_global = sum(l_c * rescale_c)
  // 4. Reduce MidOut across chunks: Out[d] = sum(MidOut[c, d] * rescale_c) / l_global
  // 5. Vectorized write (dwordx2) to Out
}
)CL_KERNEL";
}

} // namespace metaflux::operators::amd_rdna3
