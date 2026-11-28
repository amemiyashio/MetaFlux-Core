#pragma once

#include "uni_device.hpp"
#include "uni_memory.hpp"
#include "uni_pipeline.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <mutex>

namespace metaflux::platform::vulkan_uni {

constexpr std::uint32_t kCommandRingSlots = 16U;

using MemoryResolverFn =
    std::function<bool(mf_backend_memory_v1 handle, UniAllocation& out_alloc)>;

class UniQueue final {
public:
  explicit UniQueue(UniDevice& device);
  ~UniQueue() noexcept;

  UniQueue(const UniQueue&) = delete;
  UniQueue& operator=(const UniQueue&) = delete;

  [[nodiscard]] mf_backend_status_v1 initialize() noexcept;

  [[nodiscard]] mf_backend_status_v1 record_dispatch(const UniPipeline& pipeline,
                                                     const mf_backend_launch_v1& launch,
                                                     const MemoryResolverFn& resolve_memory,
                                                     std::uint64_t* out_timeline) noexcept;

  [[nodiscard]] mf_backend_status_v1 record_buffer_copy(VkBuffer src_buffer, VkDeviceSize src_off,
                                                        VkBuffer dst_buffer, VkDeviceSize dst_off,
                                                        VkDeviceSize bytes,
                                                        std::uint64_t* out_timeline) noexcept;

  [[nodiscard]] mf_backend_status_v1 flush() noexcept;
  [[nodiscard]] mf_backend_status_v1 poll_timeline(std::uint64_t target_timeline,
                                                   std::uint32_t* out_complete) noexcept;
  [[nodiscard]] mf_backend_status_v1 wait_timeline(std::uint64_t target_timeline,
                                                   std::uint64_t timeout_ns) noexcept;
  [[nodiscard]] mf_backend_status_v1 synchronize(std::uint64_t timeout_ns) noexcept;

  [[nodiscard]] bool has_pending_work() const noexcept;
  [[nodiscard]] std::uint64_t last_recorded_timeline() const noexcept {
    return last_recorded_timeline_;
  }
  [[nodiscard]] std::uint64_t completed_timeline() const noexcept { return completed_timeline_; }

private:
  struct CommandSlot {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkDescriptorPool fallback_pool = VK_NULL_HANDLE;
    std::uint64_t pending_timeline = 0U;
    std::uint32_t dispatch_count = 0U;
    VkPipeline last_pipeline = VK_NULL_HANDLE;
    bool recording = false;
  };

  [[nodiscard]] mf_backend_status_v1 ensure_recording_locked() noexcept;
  [[nodiscard]] mf_backend_status_v1 flush_locked() noexcept;
  [[nodiscard]] mf_backend_status_v1 wait_timeline_locked(std::uint64_t target_timeline,
                                                          std::uint64_t timeout_ns) noexcept;
  void emit_intra_batch_barrier_locked(VkCommandBuffer cmd) noexcept;
  void emit_flush_barrier_locked(VkCommandBuffer cmd) noexcept;
  void destroy_handles() noexcept;

  UniDevice& device_;
  VkQueue queue_ = VK_NULL_HANDLE;
  std::uint32_t queue_index_ = 0U;
  VkCommandPool command_pool_ = VK_NULL_HANDLE;
  VkSemaphore timeline_sem_ = VK_NULL_HANDLE;
  std::array<CommandSlot, kCommandRingSlots> slots_{};

  std::uint32_t active_slot_ = 0U;
  std::uint32_t batch_limit_ = 32U;
  std::uint32_t spin_us_ = 20U;
  std::uint64_t next_timeline_ = 1U;
  std::uint64_t last_recorded_timeline_ = 0U;
  std::uint64_t submitted_timeline_ = 0U;
  std::uint64_t completed_timeline_ = 0U;

  mutable std::mutex mutex_;
};

} // namespace metaflux::platform::vulkan_uni
