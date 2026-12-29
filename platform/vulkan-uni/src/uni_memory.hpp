#pragma once

#include "uni_device.hpp"

#include <array>
#include <cstdint>
#include <mutex>
#include <vector>

namespace metaflux::platform::vulkan_uni {

constexpr std::uint32_t kStagingRingSlots = 4U;

enum class MemoryTier : std::uint32_t {
  RebarUnified = 0U,
  DeviceLocal = 1U,
  ImportedHost = 2U,
  HostCached = 3U,
};

struct UniAllocation {
  // Hot dispatch-resolution fields packed into the leading 32 bytes so
  // SlotTable<UniMemoryRecord>::Entry metadata + context_id + these fields
  // fit in a single 64-byte cache line on every vuni_submit buffer arg.
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceSize offset = 0U;
  VkDeviceSize requested_size = 0U;
  std::uint64_t bda = 0U;
  std::uint8_t* mapped = nullptr;
  VkDeviceSize aligned_size = 0U;
  std::uint32_t slab_index = UINT32_MAX;
  MemoryTier tier = MemoryTier::RebarUnified;
  bool is_coherent = true;
  bool is_host_cached = false;
  bool dedicated_slab = false;
};

struct UniMemoryRecord {
  mf_backend_context_v1 context_id = 0U;
  UniAllocation alloc{};
  std::uint64_t byte_count = 0U;
};

struct StagingRing {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkDeviceSize slot_size = 0U;
  VkDeviceSize total_size = 0U;
  std::uint8_t* mapped = nullptr;
  bool is_coherent = true;
  bool is_cached = false;

  [[nodiscard]] VkDeviceSize slot_offset(std::uint32_t slot) const noexcept {
    return static_cast<VkDeviceSize>(slot % kStagingRingSlots) * slot_size;
  }
  [[nodiscard]] std::uint8_t* slot_mapped(std::uint32_t slot) const noexcept {
    return mapped + slot_offset(slot);
  }
};

class UniMemoryPool final {
public:
  explicit UniMemoryPool(UniDevice& device);
  ~UniMemoryPool() noexcept;

  UniMemoryPool(const UniMemoryPool&) = delete;
  UniMemoryPool& operator=(const UniMemoryPool&) = delete;

  [[nodiscard]] mf_backend_status_v1 allocate(std::uint64_t byte_count, std::uint64_t alignment,
                                              UniAllocation& out_alloc) noexcept;
  [[nodiscard]] mf_backend_status_v1 allocate_in_tier(std::uint64_t byte_count,
                                                      std::uint64_t alignment, MemoryTier tier,
                                                      UniAllocation& out_alloc) noexcept;
  [[nodiscard]] mf_backend_status_v1 import_host_memory(void* host_ptr, std::uint64_t byte_count,
                                                        UniAllocation& out_alloc) noexcept;
  [[nodiscard]] mf_backend_status_v1 allocate_exportable(std::uint64_t byte_count,
                                                         std::uint64_t alignment,
                                                         UniAllocation& out_alloc) noexcept;
  [[nodiscard]] mf_backend_status_v1 export_memory_fd(const UniAllocation& alloc, int* out_fd,
                                                      std::uint64_t* out_alloc_size,
                                                      std::uint32_t* out_mem_type) noexcept;
  [[nodiscard]] mf_backend_status_v1 import_memory_fd(int fd, std::uint64_t byte_count,
                                                      std::uint64_t alloc_size,
                                                      std::uint32_t preferred_mem_type,
                                                      UniAllocation& out_alloc) noexcept;
  void free(const UniAllocation& alloc) noexcept;

  [[nodiscard]] mf_backend_status_v1 ensure_staging_ring(VkDeviceSize min_slot_bytes,
                                                         StagingRing& out_ring) noexcept;
  void flush_host_range(const UniAllocation& alloc, VkDeviceSize offset,
                        VkDeviceSize size) noexcept;
  void invalidate_host_range(const UniAllocation& alloc, VkDeviceSize offset,
                             VkDeviceSize size) noexcept;

  [[nodiscard]] MemoryTier preferred_tier() const noexcept { return preferred_tier_; }
  void destroy_all() noexcept;

private:
  static constexpr std::uint32_t kNumSizeBins = 18U; // 256B .. 32MiB power-of-two bins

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
    bool imported_host = false;
    bool exportable_fd = false;
    std::uint32_t memory_type_index = UINT32_MAX;
    bool alive = false;
    // Offset-sorted coalesced free list + segregated O(1) bin mask for fast first-fit.
    std::vector<FreeBlock> free_list;
    std::uint32_t bin_mask = 0U;
    VkDeviceSize max_free_block = 0U;
  };

  static std::uint32_t size_to_bin(VkDeviceSize sz) noexcept;
  static void rebuild_slab_summary(MemorySlab& slab) noexcept;

  [[nodiscard]] mf_backend_status_v1 create_slab(VkDeviceSize slab_bytes, MemoryTier tier,
                                                 bool dedicated, std::uint32_t* out_idx) noexcept;
  void destroy_slab_locked(MemorySlab& slab) noexcept;
  [[nodiscard]] std::uint32_t resolve_mem_type(std::uint32_t type_bits, MemoryTier tier,
                                               VkMemoryPropertyFlags* out_flags) const noexcept;

  UniDevice& device_;
  MemoryTier preferred_tier_ = MemoryTier::RebarUnified;
  std::mutex mutex_;
  std::vector<MemorySlab> slabs_;
  StagingRing staging_ring_{};
};

} // namespace metaflux::platform::vulkan_uni
