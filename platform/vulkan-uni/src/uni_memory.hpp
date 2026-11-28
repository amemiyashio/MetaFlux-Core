#pragma once

#include "uni_device.hpp"

#include <cstdint>
#include <mutex>
#include <vector>

namespace metaflux::platform::vulkan_uni {

enum class MemoryTier : std::uint32_t {
  RebarUnified = 0U,
  DeviceLocal = 1U,
};

struct UniAllocation {
  std::uint32_t slab_index = UINT32_MAX;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceSize offset = 0U;
  VkDeviceSize requested_size = 0U;
  VkDeviceSize aligned_size = 0U;
  std::uint64_t bda = 0U;
  std::uint8_t* mapped = nullptr;
  MemoryTier tier = MemoryTier::RebarUnified;
  bool is_coherent = true;
  bool is_host_cached = false;
  bool dedicated_slab = false;
};

struct StagingBuffer {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize size = 0U;
  std::uint8_t* mapped = nullptr;
  bool is_coherent = true;
  bool is_cached = false;
};

class UniMemoryPool final {
public:
  explicit UniMemoryPool(UniDevice& device);
  ~UniMemoryPool() noexcept;

  UniMemoryPool(const UniMemoryPool&) = delete;
  UniMemoryPool& operator=(const UniMemoryPool&) = delete;

  [[nodiscard]] mf_backend_status_v1 allocate(std::uint64_t byte_count, std::uint64_t alignment,
                                              UniAllocation& out_alloc) noexcept;
  void free(const UniAllocation& alloc) noexcept;

  [[nodiscard]] mf_backend_status_v1 ensure_staging(VkDeviceSize min_bytes,
                                                    StagingBuffer& out_staging) noexcept;
  void flush_host_range(const UniAllocation& alloc, VkDeviceSize offset,
                        VkDeviceSize size) noexcept;
  void invalidate_host_range(const UniAllocation& alloc, VkDeviceSize offset,
                             VkDeviceSize size) noexcept;

  [[nodiscard]] MemoryTier preferred_tier() const noexcept { return preferred_tier_; }
  void destroy_all() noexcept;

private:
  struct FreeBlock {
    VkDeviceSize offset = 0U;
    VkDeviceSize size = 0U;
  };

  struct MemorySlab {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize total_size = 0U;
    std::uint64_t base_bda = 0U;
    std::uint8_t* mapped = nullptr;
    MemoryTier tier = MemoryTier::RebarUnified;
    bool is_coherent = true;
    bool is_host_cached = false;
    bool dedicated = false;
    bool alive = false;
    std::vector<FreeBlock> free_list;
  };

  [[nodiscard]] mf_backend_status_v1 create_slab(VkDeviceSize slab_bytes, MemoryTier tier,
                                                 bool dedicated, std::uint32_t* out_idx) noexcept;
  void destroy_slab_locked(MemorySlab& slab) noexcept;
  [[nodiscard]] std::uint32_t resolve_mem_type(std::uint32_t type_bits, MemoryTier tier,
                                               VkMemoryPropertyFlags* out_flags) const noexcept;

  UniDevice& device_;
  MemoryTier preferred_tier_ = MemoryTier::RebarUnified;
  std::mutex mutex_;
  std::vector<MemorySlab> slabs_;
  StagingBuffer staging_{};
};

} // namespace metaflux::platform::vulkan_uni
