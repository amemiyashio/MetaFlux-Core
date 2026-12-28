#pragma once

#include "vk_loader.hpp"

#include <array>
#include <cstdint>
#include <cstring>

namespace metaflux::platform::vulkan_uni {

constexpr std::uint32_t kMaxCachedPushBytes = 128U;

struct PushConstantCache {
  VkPipelineLayout layout = VK_NULL_HANDLE;
  std::uint32_t size = 0U;
  std::array<std::uint8_t, kMaxCachedPushBytes> bytes{};

  void reset() noexcept {
    layout = VK_NULL_HANDLE;
    size = 0U;
  }

  // Returns true if vkCmdPushConstants must be emitted (updating cached state),
  // or false when (layout, size, bytes[0..size)) matches the previous push.
  // Payloads larger than kMaxCachedPushBytes invalidate the cache and always push.
  [[nodiscard]] bool needs_push(VkPipelineLayout next_layout, const void* data,
                                std::uint32_t send_bytes) noexcept {
    if (send_bytes == 0U || data == nullptr || next_layout == VK_NULL_HANDLE) {
      return false;
    }
    if (send_bytes > kMaxCachedPushBytes) {
      reset();
      return true;
    }
    if (layout == next_layout && size == send_bytes &&
        std::memcmp(bytes.data(), data, send_bytes) == 0) {
      return false;
    }
    layout = next_layout;
    size = send_bytes;
    std::memcpy(bytes.data(), data, send_bytes);
    return true;
  }
};

} // namespace metaflux::platform::vulkan_uni
