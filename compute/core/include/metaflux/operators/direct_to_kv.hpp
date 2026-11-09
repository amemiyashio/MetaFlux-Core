#ifndef METAFLUX_OPERATORS_DIRECT_TO_KV_HPP
#define METAFLUX_OPERATORS_DIRECT_TO_KV_HPP

#include "metaflux/contracts/operator/attention.h"
#include <cstdint>

namespace metaflux::operators {

struct DirectToKvPlan {
  uint32_t total_tokens{0};
  uint64_t dram_intermediate_traffic_eliminated_bytes{0};
  bool is_compressed_kv{false};
  uint32_t active_waves{0};
};

class DirectToKvPipeline {
public:
  /// Plan Direct-to-KV fused execution pipeline: fuses QKV GEMM in-register epilogue with
  /// RoPE rotary position embedding and direct Paged-KV Cache store.
  /// Eliminates 100% of intermediate DRAM round-trips for Q, K, and V tensors.
  static DirectToKvPlan plan(const mf_direct_to_kv_descriptor_t& desc);

  /// Reference RoPE rotary position embedding transformation for a vector pair (x0, x1):
  /// out0 = x0 * cos - x1 * sin
  /// out1 = x0 * sin + x1 * cos
  static void apply_rope_reference(
      const float* in_vec,
      const float* cos_sin_table,
      float* out_vec,
      uint32_t dim);
};

} // namespace metaflux::operators

#endif // METAFLUX_OPERATORS_DIRECT_TO_KV_HPP
