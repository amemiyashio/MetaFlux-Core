#include "metaflux/compute/core/direct_to_kv.hpp"

namespace metaflux::operators {

DirectToKvPlan DirectToKvPipeline::plan(const mf_direct_to_kv_descriptor_t& desc) {
  DirectToKvPlan plan{};
  plan.total_tokens = desc.batch_size * desc.seq_len;
  if (plan.total_tokens == 0 || desc.head_dim == 0) {
    return plan;
  }

  // Intermediate traffic eliminated:
  // QKV write + QKV read for RoPE + RoPE write + KV read for PagedKV store
  // Total bytes per token = (num_heads_q + 2 * num_heads_kv) * head_dim * sizeof(FP16) * 4
  uint64_t bytes_per_token = static_cast<uint64_t>(desc.num_heads_q + 2 * desc.num_heads_kv) *
                             desc.head_dim * 2 * 4;
  plan.dram_intermediate_traffic_eliminated_bytes = bytes_per_token * plan.total_tokens;

  plan.is_compressed_kv = (desc.quant_mode != 0);

  // Active waves = total_tokens * (num_heads_q + num_heads_kv) / 4
  uint32_t total_heads = desc.num_heads_q + desc.num_heads_kv;
  plan.active_waves = (plan.total_tokens * total_heads + 3) / 4;
  if (plan.active_waves == 0) {
    plan.active_waves = 1;
  }

  return plan;
}

void DirectToKvPipeline::apply_rope_reference(
    const float* in_vec,
    const float* cos_sin_table,
    float* out_vec,
    uint32_t dim) {
  if (!in_vec || !cos_sin_table || !out_vec || dim == 0) {
    return;
  }
  uint32_t half_dim = dim / 2;
  for (uint32_t i = 0; i < half_dim; ++i) {
    float cos_val = cos_sin_table[2 * i];
    float sin_val = cos_sin_table[2 * i + 1];
    float x0 = in_vec[2 * i];
    float x1 = in_vec[2 * i + 1];

    out_vec[2 * i] = x0 * cos_val - x1 * sin_val;
    out_vec[2 * i + 1] = x0 * sin_val + x1 * cos_val;
  }
}

} // namespace metaflux::operators
