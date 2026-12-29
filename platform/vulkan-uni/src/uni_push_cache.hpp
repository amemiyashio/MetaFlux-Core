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
  [[gnu::always_inline]] [[nodiscard]] bool needs_push(VkPipelineLayout next_layout,
                                                       const void* data,
                                                       std::uint32_t send_bytes) noexcept {
    if (__builtin_expect(send_bytes == 0U || data == nullptr || next_layout == VK_NULL_HANDLE, 0)) {
      return false;
    }
    if (__builtin_expect(send_bytes > kMaxCachedPushBytes, 0)) {
      reset();
      return true;
    }
    const auto* src = static_cast<const std::uint8_t*>(data);
    if (__builtin_expect(layout == next_layout && size == send_bytes, 1)) {
      const auto* dst = bytes.data();
      std::uint64_t diff = 0U;
      std::uint32_t off = 0U;
      for (; off + 8U <= send_bytes; off += 8U) {
        std::uint64_t a = 0U;
        std::uint64_t b = 0U;
        std::memcpy(&a, dst + off, sizeof(a));
        std::memcpy(&b, src + off, sizeof(b));
        diff |= (a ^ b);
      }
      if (off + 4U <= send_bytes) {
        std::uint32_t a = 0U;
        std::uint32_t b = 0U;
        std::memcpy(&a, dst + off, sizeof(a));
        std::memcpy(&b, src + off, sizeof(b));
        diff |= static_cast<std::uint64_t>(a ^ b);
        off += 4U;
      }
      for (; off < send_bytes; ++off) {
        diff |= static_cast<std::uint64_t>(dst[off] ^ src[off]);
      }
      if (__builtin_expect(diff == 0U, 1)) {
        return false;
      }
    }
    layout = next_layout;
    size = send_bytes;
    auto* dst = bytes.data();
    std::uint32_t off = 0U;
    for (; off + 8U <= send_bytes; off += 8U) {
      std::uint64_t v = 0U;
      std::memcpy(&v, src + off, sizeof(v));
      std::memcpy(dst + off, &v, sizeof(v));
    }
    if (off + 4U <= send_bytes) {
      std::uint32_t v = 0U;
      std::memcpy(&v, src + off, sizeof(v));
      std::memcpy(dst + off, &v, sizeof(v));
      off += 4U;
    }
    for (; off < send_bytes; ++off) {
      dst[off] = src[off];
    }
    return true;
  }
};

} // namespace metaflux::platform::vulkan_uni
