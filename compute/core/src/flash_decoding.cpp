#include "metaflux/compute/core/flash_decoding.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace metaflux::operators {

FlashDecodingConfig FlashDecodingPlanner::plan(
    const mf_flash_decoding_descriptor_t& desc,
    uint32_t target_simd_count) {
  FlashDecodingConfig config{};
  if (desc.seq_len_kv == 0 || desc.head_dim == 0) {
    return config;
  }

  // Determine chunk size
  if (desc.chunk_size > 0) {
    config.chunk_size = desc.chunk_size;
  } else {
    // If KV length is small (< 512), use single chunk or 128
    if (desc.seq_len_kv < 512) {
      config.chunk_size = 256;
    } else {
      // Scale chunk size so that total workgroups across heads saturate target SIMDs
      // For instance: 32 Q heads * 4 chunks = 128 workgroups on 24 SIMDs
      config.chunk_size = 256;
    }
  }

  config.num_chunks = (desc.seq_len_kv + config.chunk_size - 1) / config.chunk_size;
  if (config.num_chunks == 0) {
    config.num_chunks = 1;
  }
  config.total_workgroups = desc.batch_size * desc.num_heads_q * config.num_chunks;
  config.requires_reduction = (config.num_chunks > 1);

  // Intermediate buffer sizes
  config.mid_out_bytes = static_cast<uint64_t>(desc.batch_size) * desc.num_heads_q *
                         config.num_chunks * desc.head_dim * sizeof(float);
  // Each chunk stores float2 (max and sum)
  config.mid_lse_bytes = static_cast<uint64_t>(desc.batch_size) * desc.num_heads_q *
                         config.num_chunks * 2 * sizeof(float);

  // Check if compressed KV cache is enabled
  config.is_compressed_kv = (desc.kv_dtype == MF_OPERATOR_DTYPE_FP8_E4M3 ||
                             desc.kv_dtype == MF_OPERATOR_DTYPE_FP8_E5M2 ||
                             desc.kv_dtype == MF_OPERATOR_DTYPE_I4 ||
                             desc.kv_dtype == MF_OPERATOR_DTYPE_U4);

  return config;
}

void FlashDecodingPlanner::reduce_chunks(
    const float* mid_out,
    const float* mid_lse,
    float* out,
    uint32_t num_chunks,
    uint32_t head_dim) {
  if (num_chunks == 0 || head_dim == 0 || !mid_out || !mid_lse || !out) {
    return;
  }

  if (num_chunks == 1) {
    // Fast path: single chunk, output is already normalized or directly copied
    float sum_l = mid_lse[1];
    float inv_sum = (sum_l > 0.0f) ? (1.0f / sum_l) : 1.0f;
    for (uint32_t d = 0; d < head_dim; ++d) {
      out[d] = mid_out[d] * inv_sum;
    }
    return;
  }

  // 1. Find global maximum across all chunks
  float m_global = -1e30f;
  for (uint32_t c = 0; c < num_chunks; ++c) {
    float m_c = mid_lse[2 * c];
    if (m_c > m_global) {
      m_global = m_c;
    }
  }

  // 2. Compute rescale factors and total sum
  std::vector<float> rescales(num_chunks);
  float l_global = 0.0f;
  for (uint32_t c = 0; c < num_chunks; ++c) {
    float m_c = mid_lse[2 * c];
    float l_c = mid_lse[2 * c + 1];
    float rescale = std::exp(m_c - m_global);
    rescales[c] = rescale;
    l_global += l_c * rescale;
  }

  float inv_l_global = (l_global > 0.0f) ? (1.0f / l_global) : 1.0f;

  // 3. Hierarchical reduction of partial outputs
  for (uint32_t d = 0; d < head_dim; ++d) {
    float acc = 0.0f;
    for (uint32_t c = 0; c < num_chunks; ++c) {
      acc += mid_out[c * head_dim + d] * rescales[c];
    }
    out[d] = acc * inv_l_global;
  }
}

} // namespace metaflux::operators
