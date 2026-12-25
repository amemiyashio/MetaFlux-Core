#pragma once

#include "uni_device.hpp"
#include "uni_memory.hpp"
#include "uni_pipeline.hpp"

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

namespace metaflux::platform::vulkan_uni {

constexpr std::uint32_t kCommandRingSlots = 16U;
constexpr std::uint32_t kMaxTrackedHazardHandles = 128U;
constexpr std::uint32_t kMaxCoalescedGraphs = 64U;
constexpr std::uint32_t kMaxPendingQueueWaits = 16U;

using MemoryLookupFn = bool (*)(const void* ctx, mf_backend_memory_v1 handle,
                                UniAllocation& out_alloc) noexcept;

struct UniGraph final {
  UniDevice* device = nullptr;
  VkCommandPool command_pool = VK_NULL_HANDLE;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  VkCommandBuffer pingpong_cmd = VK_NULL_HANDLE;
  std::array<VkQueryPool, 2> query_pools{VK_NULL_HANDLE, VK_NULL_HANDLE};
  std::uint32_t query_capacity = 0U;
  std::vector<std::uint32_t> scope_ids{};
  VkDescriptorPool fallback_pool = VK_NULL_HANDLE;
  std::uint32_t dispatch_count = 0U;
  std::uint32_t queue_family_index = UINT32_MAX;
  mutable std::array<std::uint64_t, 2> half_timeline{0U, 0U};
  mutable std::array<bool, 2> half_submitted{false, false};
  mutable std::array<bool, 2> half_read{true, true};
  mutable std::uint32_t next_half = 0U;

  UniGraph() = default;
  ~UniGraph() noexcept;

  UniGraph(const UniGraph&) = delete;
  UniGraph& operator=(const UniGraph&) = delete;

  [[nodiscard]] mf_backend_status_v1
  read_timestamps(mf_backend_timestamp_record_v1* out_records, std::uint32_t capacity,
                  std::uint32_t* out_count) const noexcept;
};

class UniQueue final {
public:
  enum class QueueKind : std::uint32_t {
    Compute = 0U,
    Transfer = 1U,
  };

  explicit UniQueue(UniDevice& device);
  ~UniQueue() noexcept;

  UniQueue(const UniQueue&) = delete;
  UniQueue& operator=(const UniQueue&) = delete;

  [[nodiscard]] mf_backend_status_v1 initialize(QueueKind kind = QueueKind::Compute) noexcept;
  [[nodiscard]] bool is_transfer_only() const noexcept { return is_transfer_only_; }

  [[nodiscard]] mf_backend_status_v1 record_dispatch(const UniPipeline& pipeline,
                                                     const mf_backend_launch_v1& launch,
                                                     MemoryLookupFn resolve_fn,
                                                     const void* resolve_ctx,
                                                     std::uint64_t* out_timeline) noexcept;

  [[nodiscard]] mf_backend_status_v1 record_raw_bda_dispatch(const UniPipeline& pipeline,
                                                             const void* push_bytes,
                                                             std::uint32_t push_size,
                                                             std::uint32_t gx, std::uint32_t gy,
                                                             std::uint32_t gz,
                                                             std::uint32_t flags) noexcept;

  [[nodiscard]] mf_backend_status_v1 record_buffer_copy(VkBuffer src_buffer, VkDeviceSize src_off,
                                                        VkBuffer dst_buffer, VkDeviceSize dst_off,
                                                        VkDeviceSize bytes,
                                                        mf_backend_memory_v1 src_handle,
                                                        mf_backend_memory_v1 dst_handle,
                                                        std::uint64_t* out_timeline) noexcept;

  [[nodiscard]] mf_backend_status_v1 begin_capture() noexcept;
  [[nodiscard]] mf_backend_status_v1 end_capture(std::unique_ptr<UniGraph>& out_graph) noexcept;
  [[nodiscard]] mf_backend_status_v1 replay_graph(const UniGraph& graph,
                                                  std::uint64_t* out_timeline) noexcept;

  // Ping-pong hardware timestamp profiling (non-blocking, works inside & outside UniGraph).
  [[nodiscard]] mf_backend_status_v1 set_timestamps(bool enable,
                                                    std::uint32_t max_scopes) noexcept;
  [[nodiscard]] mf_backend_status_v1 begin_scope(std::uint32_t scope_id) noexcept;
  [[nodiscard]] mf_backend_status_v1 end_scope(std::uint32_t scope_id) noexcept;
  [[nodiscard]] mf_backend_status_v1
  read_timestamps(mf_backend_timestamp_record_v1* out_records, std::uint32_t capacity,
                  std::uint32_t* out_count) noexcept;

  // GPU-side cross-queue dependency: wait on producer's timeline semaphore without stalling CPU.
  [[nodiscard]] mf_backend_status_v1
  enqueue_gpu_wait(VkSemaphore producer_sem, std::uint64_t wait_value) noexcept;
  [[nodiscard]] mf_backend_status_v1
  ensure_submitted_for_cross_queue(std::uint64_t target_timeline) noexcept;
  [[nodiscard]] VkSemaphore timeline_semaphore() const noexcept { return timeline_sem_; }

  [[nodiscard]] mf_backend_status_v1 flush() noexcept;
  [[nodiscard]] mf_backend_status_v1 flush_for_gpu_overlap() noexcept;
  [[nodiscard]] mf_backend_status_v1 poll_timeline(std::uint64_t target_timeline,
                                                   std::uint32_t* out_complete) noexcept;
  [[nodiscard]] mf_backend_status_v1 wait_timeline(std::uint64_t target_timeline,
                                                   std::uint64_t timeout_ns) noexcept;
  [[nodiscard]] mf_backend_status_v1 synchronize(std::uint64_t timeout_ns) noexcept;
  [[nodiscard]] mf_backend_status_v1 wait_idle_for_destroy(std::uint64_t timeout_ns) noexcept;

  // Hot-update wait/spin/batching hints from MF_BACKEND_EXT_POWER_V1 without recreating queue.
  void apply_power_runtime_hints(std::uint32_t wait_policy, std::uint32_t spin_us,
                                 std::uint32_t batch_limit, std::uint32_t pace_us) noexcept;

  [[nodiscard]] bool has_pending_work() const noexcept;
  [[nodiscard]] bool is_capturing() const noexcept;
  [[nodiscard]] std::uint64_t last_recorded_timeline() const noexcept {
    return last_recorded_timeline_;
  }
  [[nodiscard]] std::uint64_t completed_timeline() const noexcept { return completed_timeline_; }

private:
  struct HazardRange {
    mf_backend_memory_v1 handle = 0U;
    std::uint64_t offset = 0U;
    std::uint64_t size = 0U; // 0 == full buffer

    [[nodiscard]] bool overlaps(const HazardRange& other) const noexcept {
      if (handle != other.handle) {
        return false;
      }
      if (size == 0U || other.size == 0U) {
        return true;
      }
      const std::uint64_t a_end =
          (UINT64_MAX - offset < size) ? UINT64_MAX : (offset + size);
      const std::uint64_t b_end =
          (UINT64_MAX - other.offset < other.size) ? UINT64_MAX : (other.offset + other.size);
      return offset < b_end && other.offset < a_end;
    }
  };

  struct HazardTracker {
    std::array<HazardRange, kMaxTrackedHazardHandles> dirty_writes{};
    std::array<HazardRange, kMaxTrackedHazardHandles> dirty_reads{};
    std::uint32_t write_count = 0U;
    std::uint32_t read_count = 0U;
    bool overflow = false;

    void reset() noexcept {
      write_count = 0U;
      read_count = 0U;
      overflow = false;
    }

    [[nodiscard]] bool overlaps_write(const HazardRange& r) const noexcept {
      for (std::uint32_t i = 0U; i < write_count; ++i) {
        if (dirty_writes[i].overlaps(r)) {
          return true;
        }
      }
      return false;
    }

    [[nodiscard]] bool overlaps_read(const HazardRange& r) const noexcept {
      for (std::uint32_t i = 0U; i < read_count; ++i) {
        if (dirty_reads[i].overlaps(r)) {
          return true;
        }
      }
      return false;
    }

    static void add_range(std::array<HazardRange, kMaxTrackedHazardHandles>& arr,
                          std::uint32_t& count, bool& overflow_flag,
                          const HazardRange& r) noexcept {
      if (r.handle == 0U) {
        overflow_flag = true;
        return;
      }
      const std::uint64_t r_end =
          (r.size == 0U) ? UINT64_MAX
                         : ((UINT64_MAX - r.offset < r.size) ? UINT64_MAX : (r.offset + r.size));
      for (std::uint32_t i = 0U; i < count; ++i) {
        auto& e = arr[i];
        if (e.handle != r.handle) {
          continue;
        }
        if (e.size == 0U) {
          return;
        }
        if (r.size == 0U) {
          e.offset = 0U;
          e.size = 0U;
          return;
        }
        const std::uint64_t e_end =
            (UINT64_MAX - e.offset < e.size) ? UINT64_MAX : (e.offset + e.size);
        if (e.offset <= r.offset && e_end >= r_end) {
          return;
        }
        if (r.offset <= e.offset && r_end >= e_end) {
          e = r;
          return;
        }
      }
      if (count < kMaxTrackedHazardHandles) {
        arr[count++] = r;
      } else {
        overflow_flag = true;
      }
    }

    void add_write(const HazardRange& r) noexcept {
      add_range(dirty_writes, write_count, overflow, r);
    }

    void add_read(const HazardRange& r) noexcept {
      add_range(dirty_reads, read_count, overflow, r);
    }
  };

  struct CommandSlot {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkDescriptorPool fallback_pool = VK_NULL_HANDLE;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    std::uint32_t query_capacity = 0U;
    std::vector<std::uint32_t> scope_ids{};
    std::int32_t open_scope_idx = -1;
    bool timestamps_harvested = true;
    std::uint64_t pending_timeline = 0U;
    std::uint32_t dispatch_count = 0U;
    VkPipeline last_pipeline = VK_NULL_HANDLE;
    HazardTracker hazard{};
    bool recording = false;
  };

  struct PendingWait {
    VkSemaphore semaphore = VK_NULL_HANDLE;
    std::uint64_t value = 0U;
  };

  [[nodiscard]] mf_backend_status_v1 init_host_fence_buffer_locked() noexcept;
  [[nodiscard]] mf_backend_status_v1 prepare_active_slot_locked(std::uint64_t timeline_value) noexcept;
  [[nodiscard]] mf_backend_status_v1 ensure_recording_locked() noexcept;
  [[nodiscard]] mf_backend_status_v1 flush_pending_graphs_locked(bool need_host_visibility) noexcept;
  [[nodiscard]] mf_backend_status_v1 flush_locked(bool need_host_visibility) noexcept;
  [[nodiscard]] mf_backend_status_v1 wait_timeline_locked(std::uint64_t target_timeline,
                                                          std::uint64_t timeout_ns) noexcept;
  [[nodiscard]] mf_backend_status_v1 ensure_retired_locked(std::uint64_t target_timeline,
                                                           std::uint64_t timeout_ns) noexcept;
  [[nodiscard]] std::mutex& submit_mutex() noexcept;
  void update_completed_from_host_fence_locked() noexcept;
  void emit_intra_batch_barrier_locked(VkCommandBuffer cmd) noexcept;
  void emit_batch_epilogue_locked(VkCommandBuffer cmd, std::uint64_t timeline_value,
                                  bool need_host_visibility) noexcept;
  void harvest_slot_timestamps_locked(CommandSlot& slot) noexcept;
  void abort_capture_locked() noexcept;
  void destroy_handles() noexcept;

  UniDevice& device_;
  VkQueue queue_ = VK_NULL_HANDLE;
  std::uint32_t queue_index_ = 0U;
  std::uint32_t queue_family_index_ = UINT32_MAX;
  bool is_transfer_only_ = false;
  VkCommandPool command_pool_ = VK_NULL_HANDLE;
  VkSemaphore timeline_sem_ = VK_NULL_HANDLE;
  std::array<CommandSlot, kCommandRingSlots> slots_{};

  // Zero-syscall user-space completion counter written by GPU vkCmdFillBuffer.
  VkBuffer fence_buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory fence_memory_ = VK_NULL_HANDLE;
  std::uint32_t* fence_mapped_ = nullptr;

  // Coalesced pending graph replays (up to 64 graphs submitted in ONE vkQueueSubmit2!).
  std::array<VkCommandBuffer, kMaxCoalescedGraphs> pending_graphs_{};
  std::uint32_t pending_graph_count_ = 0U;
  std::uint32_t pending_graph_dispatches_ = 0U;
  std::uint64_t pending_graph_timeline_ = 0U;

  // Pending GPU-side cross-queue semaphore waits attached to the next submission.
  std::array<PendingWait, kMaxPendingQueueWaits> pending_waits_{};
  std::uint32_t pending_wait_count_ = 0U;

  // Active command-graph capture state.
  bool capturing_ = false;
  VkCommandPool capture_pool_ = VK_NULL_HANDLE;
  VkCommandBuffer capture_cmd_ = VK_NULL_HANDLE;
  VkCommandBuffer capture_pingpong_cmd_ = VK_NULL_HANDLE;
  std::array<VkQueryPool, 2> capture_query_pools_{VK_NULL_HANDLE, VK_NULL_HANDLE};
  std::uint32_t capture_query_capacity_ = 0U;
  std::vector<std::uint32_t> capture_scope_ids_{};
  std::int32_t capture_open_scope_idx_ = -1;
  VkDescriptorPool capture_fallback_pool_ = VK_NULL_HANDLE;
  VkPipeline capture_last_pipeline_ = VK_NULL_HANDLE;
  std::uint32_t capture_dispatch_count_ = 0U;
  HazardTracker capture_hazard_{};

  // Ping-pong hardware timestamp profiling state.
  bool timestamps_enabled_ = false;
  std::uint32_t timestamp_max_scopes_ = 64U;
  std::deque<mf_backend_timestamp_record_v1> completed_timestamps_{};

  std::uint32_t active_slot_ = 0U;
  std::atomic<std::uint32_t> batch_limit_{512U};
  std::atomic<std::uint32_t> spin_us_{200U};
  std::atomic<std::uint32_t> inter_batch_pace_us_{0U};
  bool force_barrier_ = false;
  bool host_visible_dirty_ = false;
  struct WaitProfile {
    std::uint32_t key = 0U;
    std::uint32_t streak = 0U;
    std::uint32_t oversleeps = 0U;
    std::uint64_t ema_ns = 0U;
    std::uint64_t last_use = 0U;
  };
  static constexpr std::size_t kWaitProfileSlots = 8U;

  bool adaptive_wait_ = true;
  std::uint32_t dispatches_since_sync_ = 0U;
  bool had_copy_since_sync_ = false;
  bool had_graph_since_sync_ = false;
  std::uint64_t wait_profile_tick_ = 0U;
  std::array<WaitProfile, kWaitProfileSlots> wait_profiles_{};
  std::uint64_t next_timeline_ = 1U;
  std::uint64_t last_recorded_timeline_ = 0U;
  std::uint64_t submitted_timeline_ = 0U;
  std::uint64_t completed_timeline_ = 0U;
  std::uint64_t retired_timeline_ = 0U;

  mutable std::mutex mutex_;
};

} // namespace metaflux::platform::vulkan_uni
