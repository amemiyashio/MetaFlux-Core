#include "metaflux/compute/core/sub_byte_quant.hpp"

namespace metaflux::operators {

SubBytePlan SubByteQuant::plan_w2(uint64_t num_weights) {
  SubBytePlan plan{};
  plan.num_weights = num_weights;
  plan.weights_per_dword = 16;
  plan.lut_entries = 4;
  uint64_t num_dwords = (num_weights + 15) / 16;
  plan.packed_bytes = num_dwords * sizeof(uint32_t);
  if (plan.packed_bytes > 0) {
    plan.compression_ratio_vs_fp16 =
        static_cast<float>(num_weights * 2) / static_cast<float>(plan.packed_bytes);
  }
  return plan;
}

SubBytePlan SubByteQuant::plan_w3(uint64_t num_weights) {
  SubBytePlan plan{};
  plan.num_weights = num_weights;
  plan.weights_per_dword = 10;
  plan.lut_entries = 8;
  uint64_t num_dwords = (num_weights + 9) / 10;
  plan.packed_bytes = num_dwords * sizeof(uint32_t);
  if (plan.packed_bytes > 0) {
    plan.compression_ratio_vs_fp16 =
        static_cast<float>(num_weights * 2) / static_cast<float>(plan.packed_bytes);
  }
  return plan;
}

void SubByteQuant::unpack_w2_reference(
    const uint32_t* packed_weights,
    const float* lut,
    float* out_weights,
    uint64_t num_weights) {
  if (!packed_weights || !lut || !out_weights || num_weights == 0) {
    return;
  }
  uint64_t out_idx = 0;
  uint64_t num_dwords = (num_weights + 15) / 16;

  for (uint64_t dw = 0; dw < num_dwords && out_idx < num_weights; ++dw) {
    uint32_t dword = packed_weights[dw];
    for (uint32_t bit_idx = 0; bit_idx < 16 && out_idx < num_weights; ++bit_idx) {
      uint32_t code = (dword >> (bit_idx * 2)) & 0x3U;
      out_weights[out_idx++] = lut[code];
    }
  }
}

void SubByteQuant::unpack_w3_reference(
    const uint32_t* packed_weights,
    const float* lut,
    float* out_weights,
    uint64_t num_weights) {
  if (!packed_weights || !lut || !out_weights || num_weights == 0) {
    return;
  }
  uint64_t out_idx = 0;
  uint64_t num_dwords = (num_weights + 9) / 10;

  for (uint64_t dw = 0; dw < num_dwords && out_idx < num_weights; ++dw) {
    uint32_t dword = packed_weights[dw];
    for (uint32_t bit_idx = 0; bit_idx < 10 && out_idx < num_weights; ++bit_idx) {
      uint32_t code = (dword >> (bit_idx * 3)) & 0x7U;
      out_weights[out_idx++] = lut[code];
    }
  }
}

} // namespace metaflux::operators
