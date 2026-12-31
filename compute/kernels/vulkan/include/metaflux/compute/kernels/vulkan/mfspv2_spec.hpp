#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace metaflux::compute::vulkan_uni {

struct SpecConstEntry {
  std::uint32_t constant_id = 0U;
  std::uint32_t value_u32 = 0U;
};

// Stamps runtime VkSpecializationInfo entries into an embedded MFSPV2 binary envelope
// without recompiling GLSL or mutating the static template bytes.
inline bool stamp_mfspv2_spec_consts(std::span<const std::uint8_t> base_artifact,
                                     std::span<const SpecConstEntry> spec_consts,
                                     std::vector<std::uint8_t>& out_artifact) noexcept {
  out_artifact.clear();
  static constexpr std::uint8_t kMagic[8] = {'M', 'F', 'S', 'P', 'V', '2', '\0', '\0'};
  constexpr std::size_t kHeaderBytes = 32U;
  if (base_artifact.size() < kHeaderBytes + 4U ||
      std::memcmp(base_artifact.data(), kMagic, sizeof(kMagic)) != 0 ||
      spec_consts.size() > 64U) {
    return false;
  }

  std::uint32_t entry_len = 0U;
  std::uint32_t old_spec_count = 0U;
  std::memcpy(&entry_len, base_artifact.data() + 24U, sizeof(entry_len));
  std::memcpy(&old_spec_count, base_artifact.data() + 28U, sizeof(old_spec_count));
  if (entry_len == 0U || entry_len > 256U || old_spec_count > 64U) {
    return false;
  }

  const std::size_t entry_aligned = (static_cast<std::size_t>(entry_len) + 3U) & ~std::size_t{3U};
  const std::size_t prefix_bytes = kHeaderBytes + entry_aligned;
  const std::size_t old_spec_bytes = static_cast<std::size_t>(old_spec_count) * 8U;
  if (prefix_bytes + old_spec_bytes >= base_artifact.size()) {
    return false;
  }

  const std::size_t spv_offset = prefix_bytes + old_spec_bytes;
  const std::size_t spv_bytes = base_artifact.size() - spv_offset;
  const std::size_t new_spec_bytes = spec_consts.size() * 8U;

  try {
    out_artifact.resize(prefix_bytes + new_spec_bytes + spv_bytes);
  } catch (...) {
    return false;
  }

  std::memcpy(out_artifact.data(), base_artifact.data(), prefix_bytes);
  const auto new_spec_count = static_cast<std::uint32_t>(spec_consts.size());
  std::memcpy(out_artifact.data() + 28U, &new_spec_count, sizeof(new_spec_count));

  for (std::size_t i = 0U; i < spec_consts.size(); ++i) {
    const std::size_t off = prefix_bytes + i * 8U;
    std::memcpy(out_artifact.data() + off, &spec_consts[i].constant_id, sizeof(std::uint32_t));
    std::memcpy(out_artifact.data() + off + 4U, &spec_consts[i].value_u32, sizeof(std::uint32_t));
  }
  std::memcpy(out_artifact.data() + prefix_bytes + new_spec_bytes, base_artifact.data() + spv_offset,
              spv_bytes);
  return true;
}

} // namespace metaflux::compute::vulkan_uni
