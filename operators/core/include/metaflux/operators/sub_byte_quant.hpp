#ifndef METAFLUX_OPERATORS_SUB_BYTE_QUANT_HPP
#define METAFLUX_OPERATORS_SUB_BYTE_QUANT_HPP

#include "metaflux/contracts/operator/dequant.h"
#include <cstdint>

namespace metaflux::operators {

struct SubBytePlan {
  uint64_t num_weights{0};
  uint64_t packed_bytes{0};
  float compression_ratio_vs_fp16{8.0f};
  uint32_t weights_per_dword{16};
  uint32_t lut_entries{4};
};

class SubByteQuant {
public:
  /// Plan W2A16 (2-bit weight) quantization layout: 16 weights packed per 32-bit dword.
  /// Achieves 8x memory reduction compared to FP16, dropping 7B model footprint to ~1.9 GB.
  static SubBytePlan plan_w2(uint64_t num_weights);

  /// Plan W3A16 (3-bit weight) quantization layout: 10 weights packed per 32-bit dword (with 2-bit pad).
  /// Achieves 5.33x memory reduction compared to FP16, dropping 7B model footprint to ~3.1 GB.
  static SubBytePlan plan_w3(uint64_t num_weights);

  /// Reference C++ unpacking of 2-bit weights using bit-field extraction and LUT
  static void unpack_w2_reference(
      const uint32_t* packed_weights,
      const float* lut,
      float* out_weights,
      uint64_t num_weights);

  /// Reference C++ unpacking of 3-bit weights
  static void unpack_w3_reference(
      const uint32_t* packed_weights,
      const float* lut,
      float* out_weights,
      uint64_t num_weights);
};

} // namespace metaflux::operators

#endif // METAFLUX_OPERATORS_SUB_BYTE_QUANT_HPP
