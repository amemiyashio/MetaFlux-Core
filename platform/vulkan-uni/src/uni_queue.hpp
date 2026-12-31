#pragma once

#include "slot_table.hpp"
#include "uni_device.hpp"
#include "uni_hazard.hpp"
#include "uni_memory.hpp"
#include "uni_pipeline.hpp"
#include "uni_push_cache.hpp"
#include "uni_wait_profile.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace metaflux::platform::vulkan_uni {

// Zero-PLT 3-state Linux futex mutex (Drepper algorithm 3) for hot dispatch paths.
class FastFutexMutex final {
public:
  FastFutexMutex() = default;
  FastFutexMutex(const FastFutexMutex&) = delete;
  FastFutexMutex& operator=(const FastFutexMutex&) = delete;

#if defined(__linux__)
  [[gnu::always_inline]] void lock() noexcept {
    std::uint32_t expected = 0U;
    if (__builtin_expect(
            state_.compare_exchange_strong(expected, 1U, std::memory_order_acquire,
                                           std::memory_order_relaxed),
            1)) {
      return;
    }
    lock_slow();
  }

  [[gnu::always_inline]] void unlock() noexcept {
    if (__builtin_expect(state_.exchange(0U, std::memory_order_release) == 1U, 1)) {
      return;
    }
    unlock_slow();
  }

private:
  [[gnu::noinline]] void lock_slow() noexcept {
    for (;;) {
      std::uint32_t expected = 0U;
      if (state_.compare_exchange_strong(expected, 2U, std::memory_order_acquire,
                                         std::memory_order_relaxed)) {
        return;
      }
      if (expected == 1U) {
        (void)state_.compare_exchange_strong(expected, 2U, std::memory_order_relaxed,
                                             std::memory_order_relaxed);
      }
      (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(&state_), FUTEX_WAIT_PRIVATE, 2U,
                      nullptr, nullptr, 0);
    }
  }

  [[gnu::noinline]] void unlock_slow() noexcept {
    (void)::syscall(SYS_futex, reinterpret_cast<std::uint32_t*>(&state_), FUTEX_WAKE_PRIVATE, 1,
                    nullptr, nullptr, 0);
  }

  static_assert(sizeof(std::atomic<std::uint32_t>) == sizeof(std::uint32_t));
  static_assert(std::atomic<std::uint32_t>::is_always_lock_free);
  std::atomic<std::uint32_t> state_{0U};
#else
  void lock() { mu_.lock(); }
  void unlock() { mu_.unlock(); }
private:
  std::mutex mu_;
#endif
};

constexpr std::uint32_t kCommandRingSlots = 16U;
constexpr std::uint32_t kMaxCoalescedGraphs = 64U;
constexpr std::uint32_t kMaxPendingQueueWaits = 16U;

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
  bool has_transfer = false;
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
  [[nodiscard]] const std::uint32_t* host_fence_ptr() const noexcept { return fence_mapped_; }

  [[nodiscard]] [[gnu::visibility("hidden")]] mf_backend_status_v1
  record_dispatch(const UniPipeline& pipeline, const mf_backend_launch_v1& launch,
                  const SlotTable<UniMemoryRecord>::Entry* mem_entries, std::size_t mem_count,
                  mf_backend_context_v1 context_id, std::uint64_t* out_timeline) noexcept;

  [[nodiscard]] [[gnu::visibility("hidden")]] mf_backend_status_v1
  record_dispatch_fast(const UniPipeline& pipeline,
                       const mf_vulkan_uni_fast_dispatch_v1& dispatch,
                       std::uint64_t* out_timeline) noexcept;

  [[nodiscard]] [[gnu::visibility("hidden")]] mf_backend_status_v1
  record_dispatch_fast_and_flush(const UniPipeline& pipeline,
                                 const mf_vulkan_uni_fast_dispatch_v1& dispatch,
                                 std::uint64_t* out_timeline) noexcept;

  [[gnu::visibility("hidden")]] void preopen_next_slot() noexcept;

  [[nodiscard]] [[gnu::visibility("hidden")]] mf_backend_status_v1
  record_dispatch_fast_extra_buffers(const UniPipeline& pipeline,
                                     const mf_vulkan_uni_fast_dispatch_v1& dispatch,
                                     const std::uint64_t* extra_vk_buffers,
                                     std::uint32_t extra_vk_buffer_count,
                                     std::uint64_t* out_timeline) noexcept;

  [[nodiscard]] [[gnu::visibility("hidden")]] mf_backend_status_v1
  record_dispatch_batch_fast(const mf_vulkan_uni_fast_batch_item_v1* items,
                             std::uint32_t item_count, std::uint64_t* out_timelines) noexcept;

  [[gnu::visibility("hidden")]] void begin_batch_fast() noexcept;
  [[nodiscard]] [[gnu::visibility("hidden")]] mf_backend_status_v1
  record_dispatch_fast_locked(const UniPipeline& pipeline,
                              const mf_vulkan_uni_fast_dispatch_v1& dispatch,
                              std::uint64_t* out_timeline,
                              const std::uint64_t* extra_vk_buffers = nullptr,
                              std::uint32_t extra_vk_buffer_count = 0U) noexcept;
  [[gnu::visibility("hidden")]] void end_batch_fast() noexcept;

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
  [[nodiscard]] mf_backend_status_v1 ensure_retired(std::uint64_t target_timeline,
                                                    std::uint64_t timeout_ns) noexcept;
  [[nodiscard]] mf_backend_status_v1 synchronize(std::uint64_t timeout_ns) noexcept;
  [[nodiscard]] mf_backend_status_v1 wait_idle_for_destroy(std::uint64_t timeout_ns) noexcept;
  [[nodiscard]] mf_backend_status_v1 wait_buffer_idle_for_free(VkBuffer buffer,
                                                               std::uint64_t timeout_ns) noexcept;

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
  struct CommandSlot {
    // Hot dispatch-recording control fields packed in the leading 64B cache line.
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    std::uint64_t pending_timeline = 0U;
    VkPipeline last_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout last_ssbo_layout = VK_NULL_HANDLE;
    std::uint32_t dispatch_count = 0U;
    std::uint32_t last_ssbo_valid_mask = 0U;
    bool recording = false;
    bool pre_opened = false;
    bool timestamps_harvested = true;
    bool has_pending_transfer = false;
    std::int32_t open_scope_idx = -1;
    std::array<VkDescriptorBufferInfo, kMaxSsboBindings> last_ssbo_infos{};
    PushConstantCache push_cache{};
    HazardTracker hazard{};
    VkDescriptorPool fallback_pool = VK_NULL_HANDLE;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    std::uint32_t query_capacity = 0U;
    std::vector<std::uint32_t> scope_ids{};
    // 256-bit zero-false-negative bloom filter of VkBuffers referenced in this command buffer
    // so vuni_free_memory only drains when a pending/recording slot actually uses that buffer.
    std::array<std::uint64_t, 4> used_buf_bloom{};
    bool all_buffers_used = false;

    void clear_used_buffers() noexcept {
      used_buf_bloom.fill(0U);
      all_buffers_used = false;
    }
    void mark_buffer_used_u64(std::uint64_t buf_u64) noexcept {
      std::uint64_t h = buf_u64 ^ (buf_u64 >> 30U);
      h *= UINT64_C(0xBF58476D1CE4E5B9);
      h ^= h >> 27U;
      const std::uint32_t b1 = static_cast<std::uint32_t>(h & 255U);
      const std::uint32_t b2 = static_cast<std::uint32_t>((h >> 8U) & 255U);
      used_buf_bloom[b1 >> 6U] |= (UINT64_C(1) << (b1 & 63U));
      used_buf_bloom[b2 >> 6U] |= (UINT64_C(1) << (b2 & 63U));
    }
    void mark_buffer_used(VkBuffer buf) noexcept {
      std::uint64_t u = 0U;
      std::memcpy(&u, &buf, sizeof(u));
      mark_buffer_used_u64(u);
    }
    [[nodiscard]] bool may_use_buffer(VkBuffer buf) const noexcept {
      if (all_buffers_used) {
        return true;
      }
      std::uint64_t u = 0U;
      std::memcpy(&u, &buf, sizeof(u));
      std::uint64_t h = u ^ (u >> 30U);
      h *= UINT64_C(0xBF58476D1CE4E5B9);
      h ^= h >> 27U;
      const std::uint32_t b1 = static_cast<std::uint32_t>(h & 255U);
      const std::uint32_t b2 = static_cast<std::uint32_t>((h >> 8U) & 255U);
      return ((used_buf_bloom[b1 >> 6U] & (UINT64_C(1) << (b1 & 63U))) != 0U) &&
             ((used_buf_bloom[b2 >> 6U] & (UINT64_C(1) << (b2 & 63U))) != 0U);
    }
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
  void note_retired_timeline_locked(std::uint64_t observed) noexcept;
  void flush_committed_to_device_locked() noexcept;
  void emit_intra_batch_barrier_locked(VkCommandBuffer cmd, bool include_transfer = true) noexcept;
  [[nodiscard]] bool emit_batch_epilogue_locked(VkCommandBuffer cmd, std::uint64_t timeline_value,
                                                bool need_host_visibility,
                                                bool has_pending_transfer = true,
                                                std::uint32_t fence_slot = 0U) noexcept;
  [[gnu::noinline]] [[nodiscard]] mf_backend_status_v1 record_dispatch_capturing_locked(
      const UniPipeline& pipeline, const mf_backend_launch_v1& launch, bool is_bda,
      bool barrier_all, bool no_barrier, const HazardRange* op_reads, std::uint32_t op_read_count,
      const HazardRange* op_writes, std::uint32_t op_write_count, bool op_hazard_overflow,
      const std::array<VkDescriptorBufferInfo, kMaxSsboBindings>& ssbo_infos,
      std::uint32_t ssbo_count, const std::uint8_t* push_data, std::size_t push_cursor,
      std::uint32_t pc_limit, std::uint64_t* out_timeline) noexcept;
  [[gnu::noinline]] [[nodiscard]] mf_backend_status_v1 record_dispatch_fast_capturing_locked(
      const UniPipeline& pipeline, const mf_vulkan_uni_fast_dispatch_v1& dispatch, bool is_bda,
      bool barrier_all, bool no_barrier, std::uint64_t* out_timeline) noexcept;
  [[gnu::noinline]] [[nodiscard]] mf_backend_status_v1 bind_ssbo_fast_fallback_locked(
      const UniPipeline& pipeline, const mf_vulkan_uni_ssbo_binding_v1* ssbo_bindings,
      std::uint32_t ssbo_count) noexcept;
  [[gnu::noinline]] [[nodiscard]] mf_backend_status_v1 bind_ssbo_fallback_locked(
      const UniPipeline& pipeline,
      const std::array<VkDescriptorBufferInfo, kMaxSsboBindings>& ssbo_infos,
      std::uint32_t ssbo_count) noexcept;
  void harvest_slot_timestamps_locked(CommandSlot& slot) noexcept;
  void abort_capture_locked() noexcept;
  void destroy_handles() noexcept;

  UniDevice& device_;
  // Hot dispatch state packed before the 110 KiB command-slot ring.
  mutable FastFutexMutex mutex_;
  const VkDeviceDispatch* ddisp_ = nullptr;
  std::uint32_t active_slot_ = 0U;
  std::atomic<std::uint32_t> batch_limit_{512U};
  std::uint32_t push_constant_limit_ = 128U;
  std::array<std::uint32_t, 3> max_wg_count_{65535U, 65535U, 65535U};
  std::uint32_t pending_graph_count_ = 0U;
  bool is_transfer_only_ = false;
  bool uses_push_descriptor_ = false;
  bool uses_buffer_marker_ = false;
  bool capturing_ = false;
  bool force_barrier_ = false;
  std::uint64_t last_recorded_timeline_ = 0U;
  std::uint64_t pending_committed_ = 0U;
  WaitProfileTracker wait_tracker_{};

  VkQueue queue_ = VK_NULL_HANDLE;
  std::uint32_t queue_index_ = 0U;
  std::uint32_t queue_family_index_ = UINT32_MAX;
  VkCommandPool command_pool_ = VK_NULL_HANDLE;
  VkSemaphore timeline_sem_ = VK_NULL_HANDLE;
  std::array<CommandSlot, kCommandRingSlots> slots_{};

  // Zero-syscall user-space completion counters (16 disjoint 4-byte slots in 1 cache line for
  // VK_AMD_buffer_marker so consecutive submissions have zero WAW barrier overhead).
  VkBuffer fence_buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory fence_memory_ = VK_NULL_HANDLE;
  std::uint32_t* fence_mapped_ = nullptr;
  std::array<std::uint64_t, kCommandRingSlots> fence_slot_submitted_{};

  // Coalesced pending graph replays (up to 64 graphs submitted in ONE vkQueueSubmit2!).
  std::array<VkCommandBuffer, kMaxCoalescedGraphs> pending_graphs_{};
  std::uint32_t pending_graph_dispatches_ = 0U;
  std::uint64_t pending_graph_timeline_ = 0U;
  bool pending_graph_has_transfer_ = false;

  // Pending GPU-side cross-queue semaphore waits attached to the next submission.
  std::array<PendingWait, kMaxPendingQueueWaits> pending_waits_{};
  std::uint32_t pending_wait_count_ = 0U;

  // Active command-graph capture state.
  VkCommandPool capture_pool_ = VK_NULL_HANDLE;
  VkCommandBuffer capture_cmd_ = VK_NULL_HANDLE;
  VkCommandBuffer capture_pingpong_cmd_ = VK_NULL_HANDLE;
  std::array<VkQueryPool, 2> capture_query_pools_{VK_NULL_HANDLE, VK_NULL_HANDLE};
  std::uint32_t capture_query_capacity_ = 0U;
  std::vector<std::uint32_t> capture_scope_ids_{};
  std::int32_t capture_open_scope_idx_ = -1;
  VkDescriptorPool capture_fallback_pool_ = VK_NULL_HANDLE;
  VkPipeline capture_last_pipeline_ = VK_NULL_HANDLE;
  VkPipelineLayout capture_last_ssbo_layout_ = VK_NULL_HANDLE;
  std::uint32_t capture_last_ssbo_valid_mask_ = 0U;
  std::array<VkDescriptorBufferInfo, kMaxSsboBindings> capture_last_ssbo_infos_{};
  PushConstantCache capture_push_cache_{};
  std::uint32_t capture_dispatch_count_ = 0U;
  bool capture_has_pending_transfer_ = false;
  bool capture_any_transfer_ = false;
  HazardTracker capture_hazard_{};

  // Ping-pong hardware timestamp profiling state.
  bool timestamps_enabled_ = false;
  std::uint32_t timestamp_max_scopes_ = 64U;
  std::deque<mf_backend_timestamp_record_v1> completed_timestamps_{};

  std::atomic<std::uint32_t> spin_us_{200U};
  std::atomic<std::uint32_t> inter_batch_pace_us_{0U};
  bool adaptive_wait_ = true;
  VkDeviceSize ssbo_offset_align_ = 256U;
  VkDeviceSize ssbo_offset_align_mask_ = 255U;
  bool ssbo_offset_align_pow2_ = true;
  std::uint64_t next_timeline_ = 1U;
  std::uint64_t submitted_timeline_ = 0U;
  std::uint64_t completed_timeline_ = 0U;
  std::uint64_t retired_timeline_ = 0U;
  std::uint64_t dirty_host_timeline_ = 0U;
  std::uint64_t fence_submitted_timeline_ = 0U;
  std::uint64_t untracked_use_timeline_ = 0U;
};

} // namespace metaflux::platform::vulkan_uni
