#ifndef METAFLUX_OPERATORS_FLASH_DECODING_HPP
#define METAFLUX_OPERATORS_FLASH_DECODING_HPP

#include "metaflux/contracts/operator/attention.h"
#include <cstdint>

namespace metaflux::operators {

struct FlashDecodingConfig {
  uint32_t chunk_size{256};
  uint32_t num_chunks{1};
  uint32_t total_workgroups{1};
  uint64_t mid_out_bytes{0};
  uint64_t mid_lse_bytes{0};
  bool requires_reduction{false};
  bool is_compressed_kv{false};
};

class FlashDecodingPlanner {
public:
  /// Plan FlashDecoding chunking configuration for single-token decode (M=1) on long KV sequences.
  /// Determines optimal chunk size to saturate hardware SIMDs (e.g. 24 SIMDs on 780M).
  static FlashDecodingConfig plan(
      const mf_flash_decoding_descriptor_t& desc,
      uint32_t target_simd_count = 24);

  /// Reference reduction combining partial Softmax chunks into final Attention output:
  /// m_total = max(m_c)
  /// l_total = sum(l_c * exp(m_c - m_total))
  /// O = sum(O_c * exp(m_c - m_total)) / l_total
  static void reduce_chunks(
      const float* mid_out,
      const float* mid_lse,
      float* out,
      uint32_t num_chunks,
      uint32_t head_dim);
};

} // namespace metaflux::operators

#endif // METAFLUX_OPERATORS_FLASH_DECODING_HPP
