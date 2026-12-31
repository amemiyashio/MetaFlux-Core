#include "metaflux/compute/engines/vulkan/worker.hpp"

#include <mutex>
#include <new>
#include <vector>

#if METAFLUX_EXECUTION_VULKAN_WORKER

#include "metaflux/contracts/hal/api.h"
#include "metaflux/contracts/hal/vulkan.h"

extern "C" const mf_backend_api_v1* mf_execution_vulkan_get_api_v1(void);
extern "C" __attribute__((weak)) std::uint64_t
mf_platform_vulkan_uni_min_ssbo_offset_alignment_v1(mf_backend_instance_v1 instance,
                                                    std::uint32_t device_index);
extern "C" __attribute__((weak)) mf_backend_status_v1
mf_platform_vulkan_uni_max_workgroup_count_v1(mf_backend_instance_v1 instance,
                                              std::uint32_t device_index,
                                              std::uint32_t out_counts[3]);

// Optional zero-lookup fast-submit ABI exported by platform/vulkan-uni.
// Bound weakly so alternative Vulkan backends fall back cleanly to api->submit.
struct mf_vulkan_uni_mem_desc_v1 {
  std::uint64_t vk_buffer;
  std::uint64_t base_offset;
  std::uint64_t requested_size;
  std::uint64_t bda;
};
struct mf_vulkan_uni_ssbo_binding_v1 {
  std::uint64_t vk_buffer;
  std::uint64_t offset;
  std::uint64_t range;
};
struct mf_vulkan_uni_hazard_range_v1 {
  std::uint64_t handle;
  std::uint64_t offset;
  std::uint64_t size;
};
struct mf_vulkan_uni_fast_dispatch_v1 {
  const mf_vulkan_uni_ssbo_binding_v1* ssbo_bindings;
  std::uint32_t ssbo_count;
  const void* push_bytes;
  std::uint32_t push_size;
  const mf_vulkan_uni_hazard_range_v1* read_hazards;
  std::uint32_t read_hazard_count;
  const mf_vulkan_uni_hazard_range_v1* write_hazards;
  std::uint32_t write_hazard_count;
  std::uint32_t grid[3];
  std::uint32_t flags;
};
struct mf_vulkan_uni_fast_batch_item_v1 {
  const void* resolved_pipeline;
  mf_vulkan_uni_fast_dispatch_v1 dispatch;
};

extern "C" {
__attribute__((weak)) void* mf_platform_vulkan_uni_resolve_queue_v1(
    mf_backend_instance_v1 instance, mf_backend_queue_v1 queue);
__attribute__((weak)) const void* mf_platform_vulkan_uni_resolve_pipeline_v1(
    mf_backend_instance_v1 instance, mf_backend_module_v1 module);
__attribute__((weak)) mf_backend_status_v1 mf_platform_vulkan_uni_query_mem_desc_v1(
    mf_backend_instance_v1 instance, mf_backend_memory_v1 memory,
    mf_vulkan_uni_mem_desc_v1* out_desc);
__attribute__((weak)) mf_backend_status_v1 mf_platform_vulkan_uni_submit_fast_v1(
    void* resolved_queue, const void* resolved_pipeline,
    const mf_vulkan_uni_fast_dispatch_v1* dispatch, std::uint64_t* out_timeline);
__attribute__((weak)) mf_backend_status_v1 mf_platform_vulkan_uni_submit_fast_and_flush_v1(
    void* resolved_queue, const void* resolved_pipeline,
    const mf_vulkan_uni_fast_dispatch_v1* dispatch, std::uint64_t* out_timeline);
__attribute__((weak)) void mf_platform_vulkan_uni_preopen_next_slot_v1(void* resolved_queue);
__attribute__((weak)) mf_backend_status_v1 mf_platform_vulkan_uni_submit_fast_extra_buffers_v1(
    void* resolved_queue, const void* resolved_pipeline,
    const mf_vulkan_uni_fast_dispatch_v1* dispatch, const std::uint64_t* extra_vk_buffers,
    std::uint32_t extra_vk_buffer_count, std::uint64_t* out_timeline);
__attribute__((weak)) mf_backend_status_v1 mf_platform_vulkan_uni_submit_batch_fast_v1(
    void* resolved_queue, const mf_vulkan_uni_fast_batch_item_v1* items, std::uint32_t item_count,
    std::uint64_t* out_timelines);
__attribute__((weak)) void mf_platform_vulkan_uni_begin_batch_fast_v1(void* resolved_queue);
__attribute__((weak)) mf_backend_status_v1 mf_platform_vulkan_uni_submit_fast_locked_v1(
    void* resolved_queue, const void* resolved_pipeline,
    const mf_vulkan_uni_fast_dispatch_v1* dispatch, std::uint64_t* out_timeline);
__attribute__((weak)) void mf_platform_vulkan_uni_end_batch_fast_v1(void* resolved_queue);
__attribute__((weak)) mf_backend_status_v1 mf_platform_vulkan_uni_poll_timeline_v1(
    void* resolved_queue, std::uint64_t timeline, std::uint32_t* out_complete);
__attribute__((weak)) mf_backend_status_v1 mf_platform_vulkan_uni_wait_timeline_v1(
    void* resolved_queue, std::uint64_t timeline, std::uint64_t timeout_ns);
__attribute__((weak)) mf_backend_status_v1 mf_platform_vulkan_uni_flush_resolved_queue_v1(
    void* resolved_queue);
__attribute__((weak)) mf_backend_status_v1 mf_platform_vulkan_uni_sync_resolved_queue_v1(
    void* resolved_queue, std::uint64_t timeout_ns);
__attribute__((weak)) const std::uint32_t* mf_platform_vulkan_uni_host_fence_ptr_v1(
    void* resolved_queue);
}

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace metaflux::backend::vulkan {
namespace {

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

constexpr std::uint32_t kWorkgroupSizeX = 128U;
constexpr std::size_t kPackedArgRecordSize = 48U;
constexpr std::uint64_t kFastTicketTag = UINT64_C(0x8000000000000000);
constexpr char kSpv1Magic[8] = {'M', 'F', 'S', 'P', 'V', '\0', '\0', '\0'};
constexpr char kSpv2Magic[8] = {'M', 'F', 'S', 'P', 'V', '2', '\0', '\0'};
constexpr std::uint32_t kSpv2ModeSsboPushDesc = 1U;
constexpr std::uint32_t kSpirvOpCapability = 17U;
constexpr std::uint32_t kSpirvOpFunction = 54U;
constexpr std::uint32_t kSpirvCapCooperativeMatrixKhr = 6022U;
std::atomic<std::uint64_t> next_generation{1U};

bool spirv_uses_coopmat_khr(const std::vector<std::uint32_t>& words) noexcept {
  if (words.size() < 5U) {
    return false;
  }
  std::size_t idx = 5U;
  while (idx < words.size()) {
    const std::uint32_t word = words[idx];
    const std::uint32_t wc = word >> 16U;
    const std::uint32_t op = word & 0xFFFFU;
    if (wc == 0U || idx + wc > words.size() || op == kSpirvOpFunction) {
      break;
    }
    if (op == kSpirvOpCapability && wc >= 2U && words[idx + 1U] == kSpirvCapCooperativeMatrixKhr) {
      return true;
    }
    idx += wc;
  }
  return false;
}

struct PackedArgRecord final {
  std::uint32_t kind;
  std::uint32_t access_hint;
  std::uint32_t size_bytes;
  std::uint32_t reserved0;
  std::uint64_t reserved1;
  std::uint64_t value;
  std::uint64_t byte_offset;
  std::uint64_t byte_range;
};
static_assert(sizeof(PackedArgRecord) == kPackedArgRecordSize);
static_assert(kMaxBindingArguments <= 32U);

[[gnu::always_inline]] inline void pack_buffer_arg(std::uint8_t* rec, std::uint32_t access_hint,
                                                   mf_backend_memory_v1 handle,
                                                   std::uint64_t byte_offset = 0U,
                                                   std::uint64_t byte_range = 0U) noexcept {
  PackedArgRecord out{1U, access_hint, 8U, 0U, 0U, handle, byte_offset, byte_range};
  std::memcpy(rec, &out, sizeof(out));
}

[[gnu::always_inline]] inline void pack_scalar_arg(std::uint8_t* rec, std::uint32_t size_bytes,
                                                   std::uint64_t val) noexcept {
  PackedArgRecord out{0U, 0U, size_bytes, 0U, 0U, val, 0U, 0U};
  std::memcpy(rec, &out, sizeof(out));
}

[[gnu::always_inline]] inline void append_coalesced_read_hazard(
    mf_vulkan_uni_hazard_range_v1* hazards, std::uint32_t& count, std::uint64_t handle,
    std::uint64_t offset, std::uint64_t size) noexcept {
  if (count > 0U && hazards[count - 1U].handle == handle) {
    auto& prev = hazards[count - 1U];
    if (__builtin_expect(prev.size == 0U, 0)) {
      return;
    }
    if (__builtin_expect(size == 0U, 0)) {
      prev.offset = 0U;
      prev.size = 0U;
      return;
    }
    // Caller guarantees offset + size <= req_sz < UINT64_MAX for mapped/arena ranges.
    const std::uint64_t p_end = prev.offset + prev.size;
    const std::uint64_t n_end = offset + size;
    const std::uint64_t u_off = (prev.offset < offset) ? prev.offset : offset;
    const std::uint64_t u_end = (p_end > n_end) ? p_end : n_end;
    prev.offset = u_off;
    prev.size = u_end - u_off;
    return;
  }
  hazards[count++] = mf_vulkan_uni_hazard_range_v1{handle, offset, size};
}

bool bytes_all_zero(const std::uint8_t* p, std::size_t n) noexcept {
  for (std::size_t i = 0U; i < n; ++i) {
    if (p[i] != 0U) {
      return false;
    }
  }
  return true;
}

struct SharedBackendOwner final {
  static constexpr std::uint32_t kEventRingSlots = 1024U;
  static_assert((kEventRingSlots & (kEventRingSlots - 1U)) == 0U);
  static constexpr std::uint32_t kScalarRingFrames = kEventRingSlots;
  static constexpr std::uint32_t kScalarCacheSets = 32U;
  static constexpr std::uint32_t kScalarCacheWays = 4U;
  static constexpr std::uint32_t kScalarCacheSlots = kScalarCacheSets * kScalarCacheWays;
  static constexpr std::uint32_t kBdaRingEntries = kEventRingSlots;

  const mf_backend_api_v1* api = nullptr;
  const mf_backend_fastpath_ext_v1* fp = nullptr;
  const mf_backend_vulkan_uni_ext_v1* uni_ext = nullptr;
  mf_backend_instance_v1 instance = 0U;
  mf_backend_context_v1 context = 0U;
  mf_backend_queue_v1 queue = 0U;
  void* fast_queue = nullptr;
  std::array<mf_backend_event_v1, kEventRingSlots> event_ring{};
  mf_backend_memory_v1 scalar_arena = 0U;
  std::uint8_t* scalar_arena_mapped = nullptr;
  std::uint64_t scalar_slot_stride = 256U;
  std::uint64_t scalar_ring_base_offset = 0U;
  std::uint64_t scalar_arena_bytes = 0U;
  mf_vulkan_uni_mem_desc_v1 scalar_arena_desc{};
  mf_backend_memory_v1 bda_arena = 0U;
  std::uint8_t* bda_arena_mapped = nullptr;
  std::uint64_t bda_arena_bytes = 0U;
  mf_vulkan_uni_mem_desc_v1 bda_arena_desc{};

  [[nodiscard]] bool is_ready() const noexcept {
    return api != nullptr && instance != 0U && context != 0U && queue != 0U &&
           event_ring[kEventRingSlots - 1U] != 0U;
  }

  ~SharedBackendOwner() {
    if (api == nullptr || instance == 0U) {
      return;
    }
    if (queue != 0U) {
      auto flush_fn = (fp != nullptr && fp->flush_queue != nullptr)
                          ? fp->flush_queue
                          : (uni_ext != nullptr ? uni_ext->flush_queue : nullptr);
      if (flush_fn != nullptr) {
        (void)flush_fn(instance, queue);
      }
      if (api->synchronize_queue != nullptr) {
        (void)api->synchronize_queue(instance, queue, UINT64_C(5000000000));
      }
    }
    for (auto& ev : event_ring) {
      if (ev != 0U) {
        api->destroy_event(instance, ev);
        ev = 0U;
      }
    }
    if (bda_arena != 0U) {
      api->free_memory(instance, bda_arena);
      bda_arena = 0U;
      bda_arena_mapped = nullptr;
      bda_arena_bytes = 0U;
    }
    if (scalar_arena != 0U) {
      api->free_memory(instance, scalar_arena);
      scalar_arena = 0U;
      scalar_arena_mapped = nullptr;
      scalar_ring_base_offset = 0U;
      scalar_arena_bytes = 0U;
    }
    if (queue != 0U) {
      api->destroy_queue(instance, queue);
      queue = 0U;
    }
    if (context != 0U) {
      api->destroy_context(instance, context);
      context = 0U;
    }
    api->destroy_instance(instance);
    instance = 0U;
  }
};

std::uint64_t hash_inline_scalar(std::uint64_t lo, std::uint64_t hi,
                                 std::uint32_t byte_len) noexcept {
  std::uint64_t z =
      lo ^ (hi * UINT64_C(0x9e3779b97f4a7c15)) ^
      (static_cast<std::uint64_t>(byte_len) * UINT64_C(0xbf58476d1ce4e5b9));
  z = (z ^ (z >> 30U)) * UINT64_C(0xbf58476d1ce4e5b9);
  z = (z ^ (z >> 27U)) * UINT64_C(0x94d049bb133111eb);
  return z ^ (z >> 31U);
}

} // namespace

struct VulkanExecutionRoute::State final {
  struct alignas(64) MappedBuffer final {
    mf_backend_memory_v1 handle = 0U;
    std::uintptr_t base_addr = 0U;
    std::uint64_t byte_count = 0U;
    std::uint64_t vk_buffer = 0U;
    std::uint64_t vk_base_offset = 0U;
    std::uint64_t vk_requested_size = 0U;
    std::uint64_t bda = 0U;
  };
  static_assert(sizeof(MappedBuffer) == 64U);

  struct BdaRange final {
    std::uint64_t base_bda = 0U;
    std::uint64_t end_bda = 0U;
    std::uint64_t vk_buffer = 0U;
  };

  std::shared_ptr<SharedBackendOwner> backend = std::make_shared<SharedBackendOwner>();
  mf_vulkan_capability_profile_v1 profile{};
  std::array<std::uint32_t, 3> max_workgroup_count{65535U, 65535U, 65535U};
  std::uint64_t generation = next_generation.fetch_add(1U, std::memory_order_relaxed);
  std::uint64_t ssbo_offset_align = 256U;
  std::uint64_t ssbo_offset_align_mask = 255U;
  bool ssbo_offset_align_pow2 = true;
  FastFutexMutex launch_mutex;
  mutable FastFutexMutex buffer_map_mutex;
  std::atomic<std::uint64_t> buffer_map_epoch{1U};
  struct HandleCacheEntry final {
    std::uint64_t handle = 0U;
    void* ptr = nullptr;
    std::uint64_t byte_count = 0U;
  };
  static constexpr std::size_t kHandleCacheSlots = 64U;
  mutable std::array<HandleCacheEntry, kHandleCacheSlots> handle_cache{};
  static constexpr std::size_t handle_cache_slot(std::uint64_t h) noexcept {
    return static_cast<std::size_t>((h ^ (h >> 32U)) & (kHandleCacheSlots - 1U));
  }
  std::vector<MappedBuffer> sorted_buffers;
  std::vector<BdaRange> sorted_bda_ranges;
  std::unordered_map<std::uint64_t, MappedBuffer> addr_by_handle;
  std::uintptr_t min_mapped_addr = std::numeric_limits<std::uintptr_t>::max();
  std::uintptr_t max_mapped_end = 0U;
  std::uintptr_t mapped_span = 0U;
  bool has_overlapping_ranges = false;
  mutable std::array<MappedBuffer, 2> direct_mru{};
  static constexpr std::size_t kDirectCacheSlots = 128U;
  mutable std::array<MappedBuffer, kDirectCacheSlots> direct_cache{};
  std::atomic<std::uint64_t> timeline_value{1U};
  std::atomic<std::uint64_t> submitted_timeline{0U};
  std::atomic<std::uint64_t> completed_timeline{0U};
  std::atomic<std::uint64_t> submitted_gpu_timeline{0U};
  std::atomic<std::uint64_t> completed_gpu_timeline{0U};
  std::uint64_t last_submitted_gpu_tl = 0U;
  struct EventSlot final {
    mf_backend_event_v1 handle = 0U;
    std::atomic<std::uint64_t> timeline{0U};
  };

  struct ScalarCacheSlot final {
    std::uint64_t lo = 0U;
    std::uint64_t hi = 0U;
    std::uint64_t last_timeline = 0U;
    std::uint64_t last_gpu_timeline = 0U;
    std::uint32_t byte_len = 0U;
    std::uint32_t last_use = 0U;
    std::uint32_t last_epoch = 0U;
    bool valid = false;
  };

  struct BdaRingEntry final {
    std::uint64_t offset = 0U;
    std::uint64_t timeline = 0U;
    std::uint64_t gpu_timeline = 0U;
    mf_backend_event_v1 event = 0U;
  };

  std::array<EventSlot, SharedBackendOwner::kEventRingSlots> event_slots{};
  std::array<std::uint64_t, SharedBackendOwner::kScalarRingFrames> scalar_frame_gpu_tl{};
  std::uint32_t next_scalar_frame = 0U;
  std::unordered_map<mf_backend_event_v1, std::uint32_t> event_slot_by_handle;
  mf_backend_event_v1 event_handle_base = 0U;
  bool event_handles_contiguous = false;
  std::array<ScalarCacheSlot, SharedBackendOwner::kScalarCacheSlots> scalar_cache{};
  std::uint32_t scalar_cache_clock = 0U;
  std::uint32_t scalar_cache_epoch = 0U;
  std::uint32_t last_scalar_slot = SharedBackendOwner::kScalarCacheSlots;
  std::array<BdaRingEntry, SharedBackendOwner::kBdaRingEntries> bda_entries{};
  std::uint32_t bda_head = 0U;
  std::uint32_t bda_tail = 0U;
  std::uint32_t bda_live_count = 0U;
  std::uint64_t bda_write_cursor = 0U;
  std::uint32_t next_event_slot = 0U;
  std::atomic<std::uint64_t> direct_bindings{0U};
  std::atomic<std::uint64_t> staged_copies{0U};
  bool queue_batch_locked = false;
  std::uint32_t batch_depth = 0U;
  std::uint64_t batch_direct_inc = 0U;
  std::uint64_t batch_staged_inc = 0U;
  std::uint64_t batch_last_gpu_tl = 0U;

  struct QueueBatchTempUnlock final {
    VulkanExecutionRoute::State* st = nullptr;
    bool was_locked = false;
    explicit QueueBatchTempUnlock(VulkanExecutionRoute::State* s) noexcept : st(s) {
      if (__builtin_expect(st != nullptr && st->queue_batch_locked, 0)) {
        mf_platform_vulkan_uni_end_batch_fast_v1(st->backend->fast_queue);
        st->queue_batch_locked = false;
        was_locked = true;
      }
    }
    ~QueueBatchTempUnlock() {
      if (__builtin_expect(was_locked, 0)) {
        mf_platform_vulkan_uni_begin_batch_fast_v1(st->backend->fast_queue);
        st->queue_batch_locked = true;
      }
    }
  };

  [[nodiscard]] bool is_ready() const noexcept { return backend && backend->is_ready(); }

  void init_event_slot_index() {
    auto& b = *backend;
    event_handle_base = b.event_ring[0U];
    event_handles_contiguous = true;
    for (std::uint32_t i = 0U; i < SharedBackendOwner::kEventRingSlots; ++i) {
      event_slots[i].handle = b.event_ring[i];
      event_slots[i].timeline.store(0U, std::memory_order_relaxed);
      if (b.event_ring[i] != event_handle_base + i) {
        event_handles_contiguous = false;
      }
    }
    if (!event_handles_contiguous) {
      event_slot_by_handle.clear();
      event_slot_by_handle.reserve(SharedBackendOwner::kEventRingSlots);
      for (std::uint32_t i = 0U; i < SharedBackendOwner::kEventRingSlots; ++i) {
        event_slot_by_handle.emplace(b.event_ring[i], i);
      }
    }
  }

  [[nodiscard]] std::uint64_t resolve_event_slot_timeline(
      mf_backend_event_v1 handle) const noexcept {
    if (event_handles_contiguous) {
      const std::uint64_t delta = handle - event_handle_base;
      if (delta < SharedBackendOwner::kEventRingSlots) {
        const auto& slot = event_slots[static_cast<std::size_t>(delta)];
        if (slot.handle == handle) {
          return slot.timeline.load(std::memory_order_acquire);
        }
      }
      return 0U;
    }
    const auto it = event_slot_by_handle.find(handle);
    if (it == event_slot_by_handle.end()) {
      return 0U;
    }
    return event_slots[it->second].timeline.load(std::memory_order_acquire);
  }

  void rebuild_buffer_bounds_locked() noexcept {
    direct_mru = {};
    direct_cache = {};
    sorted_bda_ranges.clear();
    if (sorted_buffers.empty()) {
      min_mapped_addr = std::numeric_limits<std::uintptr_t>::max();
      max_mapped_end = 0U;
      mapped_span = 0U;
      has_overlapping_ranges = false;
      return;
    }
    min_mapped_addr = sorted_buffers.front().base_addr;
    std::uintptr_t max_end = 0U;
    bool overlap = false;
    sorted_bda_ranges.reserve(sorted_buffers.size());
    for (std::size_t i = 0U; i < sorted_buffers.size(); ++i) {
      const auto& reg = sorted_buffers[i];
      const std::uintptr_t end =
          (reg.byte_count > std::numeric_limits<std::uintptr_t>::max() - reg.base_addr)
              ? std::numeric_limits<std::uintptr_t>::max()
              : (reg.base_addr + static_cast<std::uintptr_t>(reg.byte_count));
      if (i > 0U && max_end > reg.base_addr) {
        overlap = true;
      }
      if (end > max_end) {
        max_end = end;
      }
      if (reg.bda != 0U && reg.vk_buffer != 0U && reg.byte_count > 0U) {
        const std::uint64_t bda_end =
            (reg.byte_count > std::numeric_limits<std::uint64_t>::max() - reg.bda)
                ? std::numeric_limits<std::uint64_t>::max()
                : (reg.bda + reg.byte_count);
        sorted_bda_ranges.push_back(BdaRange{reg.bda, bda_end, reg.vk_buffer});
      }
    }
    if (sorted_bda_ranges.size() > 1U) {
      std::sort(sorted_bda_ranges.begin(), sorted_bda_ranges.end(),
                [](const BdaRange& a, const BdaRange& b) noexcept {
                  return a.base_bda < b.base_bda;
                });
    }
    max_mapped_end = max_end;
    mapped_span = (max_end > min_mapped_addr) ? (max_end - min_mapped_addr) : 0U;
    has_overlapping_ranges = overlap;
  }

  [[nodiscard]] std::uint64_t find_vk_buffer_by_bda_locked(std::uint64_t bda) const noexcept {
    if (bda == 0U || sorted_bda_ranges.empty()) {
      return 0U;
    }
    auto it = std::upper_bound(
        sorted_bda_ranges.begin(), sorted_bda_ranges.end(), bda,
        [](std::uint64_t addr, const BdaRange& r) noexcept { return addr < r.base_bda; });
    if (it == sorted_bda_ranges.begin()) {
      return 0U;
    }
    --it;
    if (bda >= it->base_bda && bda < it->end_bda) {
      return it->vk_buffer;
    }
    return 0U;
  }

  void upsert_buffer_locked(const MappedBuffer& buf) {
    const auto it = std::lower_bound(
        sorted_buffers.begin(), sorted_buffers.end(), buf.base_addr,
        [](const MappedBuffer& entry, std::uintptr_t addr) { return entry.base_addr < addr; });
    const bool replaced = (it != sorted_buffers.end() && it->base_addr == buf.base_addr);
    const std::size_t pos = static_cast<std::size_t>(it - sorted_buffers.begin());
    const MappedBuffer old_buf = replaced ? *it : MappedBuffer{};
    if (replaced) {
      *it = buf;
    } else {
      sorted_buffers.insert(it, buf);
    }
    addr_by_handle[buf.handle] = buf;
    handle_cache[handle_cache_slot(buf.handle)] = HandleCacheEntry{
        buf.handle, reinterpret_cast<void*>(buf.base_addr), buf.byte_count};
    buffer_map_epoch.fetch_add(1U, std::memory_order_release);

    const std::uintptr_t buf_end =
        (buf.byte_count > std::numeric_limits<std::uintptr_t>::max() - buf.base_addr)
            ? std::numeric_limits<std::uintptr_t>::max()
            : (buf.base_addr + static_cast<std::uintptr_t>(buf.byte_count));
    if (!replaced && !has_overlapping_ranges) {
      bool overlaps_neighbor = false;
      if (pos > 0U) {
        const auto& prev = sorted_buffers[pos - 1U];
        const std::uintptr_t prev_end =
            (prev.byte_count > std::numeric_limits<std::uintptr_t>::max() - prev.base_addr)
                ? std::numeric_limits<std::uintptr_t>::max()
                : (prev.base_addr + static_cast<std::uintptr_t>(prev.byte_count));
        if (prev_end > buf.base_addr) {
          overlaps_neighbor = true;
        }
      }
      if (!overlaps_neighbor && pos + 1U < sorted_buffers.size()) {
        if (buf_end > sorted_buffers[pos + 1U].base_addr) {
          overlaps_neighbor = true;
        }
      }
      if (!overlaps_neighbor) {
        if (sorted_buffers.size() == 1U) {
          min_mapped_addr = buf.base_addr;
          max_mapped_end = buf_end;
        } else {
          if (buf.base_addr < min_mapped_addr) {
            min_mapped_addr = buf.base_addr;
          }
          if (buf_end > max_mapped_end) {
            max_mapped_end = buf_end;
          }
        }
        mapped_span = (max_mapped_end > min_mapped_addr) ? (max_mapped_end - min_mapped_addr) : 0U;
        if (buf.bda != 0U && buf.vk_buffer != 0U && buf.byte_count > 0U) {
          const std::uint64_t bda_end =
              (buf.byte_count > std::numeric_limits<std::uint64_t>::max() - buf.bda)
                  ? std::numeric_limits<std::uint64_t>::max()
                  : (buf.bda + buf.byte_count);
          const BdaRange nr{buf.bda, bda_end, buf.vk_buffer};
          auto bit = std::lower_bound(
              sorted_bda_ranges.begin(), sorted_bda_ranges.end(), nr.base_bda,
              [](const BdaRange& r, std::uint64_t addr) noexcept { return r.base_bda < addr; });
          sorted_bda_ranges.insert(bit, nr);
        }
        return;
      }
    }
    (void)old_buf;
    rebuild_buffer_bounds_locked();
  }

  void erase_buffer_locked(std::uint64_t handle) noexcept {
    const auto it = addr_by_handle.find(handle);
    if (it == addr_by_handle.end()) {
      return;
    }
    const MappedBuffer removed = it->second;
    addr_by_handle.erase(it);
    auto& hslot = handle_cache[handle_cache_slot(handle)];
    if (hslot.handle == handle) {
      hslot = {};
    }
    buffer_map_epoch.fetch_add(1U, std::memory_order_release);
    auto sit = std::lower_bound(
        sorted_buffers.begin(), sorted_buffers.end(), removed.base_addr,
        [](const MappedBuffer& entry, std::uintptr_t addr) { return entry.base_addr < addr; });
    if (sit != sorted_buffers.end() && sit->base_addr == removed.base_addr &&
        sit->handle == handle) {
      sorted_buffers.erase(sit);
      if (sorted_buffers.empty() || has_overlapping_ranges) {
        rebuild_buffer_bounds_locked();
        return;
      }
      for (auto& m : direct_mru) {
        if (m.handle == handle) {
          m = {};
        }
      }
      for (auto& c : direct_cache) {
        if (c.handle == handle) {
          c.handle = 0U;
        }
      }
      if (removed.bda != 0U && removed.vk_buffer != 0U && !sorted_bda_ranges.empty()) {
        auto bit = std::lower_bound(
            sorted_bda_ranges.begin(), sorted_bda_ranges.end(), removed.bda,
            [](const BdaRange& r, std::uint64_t addr) noexcept { return r.base_bda < addr; });
        while (bit != sorted_bda_ranges.end() && bit->base_bda == removed.bda) {
          if (bit->vk_buffer == removed.vk_buffer) {
            sorted_bda_ranges.erase(bit);
            break;
          }
          ++bit;
        }
      }
      const std::uintptr_t rem_end =
          (removed.byte_count > std::numeric_limits<std::uintptr_t>::max() - removed.base_addr)
              ? std::numeric_limits<std::uintptr_t>::max()
              : (removed.base_addr + static_cast<std::uintptr_t>(removed.byte_count));
      min_mapped_addr = sorted_buffers.front().base_addr;
      if (rem_end >= max_mapped_end) {
        const auto& last = sorted_buffers.back();
        max_mapped_end =
            (last.byte_count > std::numeric_limits<std::uintptr_t>::max() - last.base_addr)
                ? std::numeric_limits<std::uintptr_t>::max()
                : (last.base_addr + static_cast<std::uintptr_t>(last.byte_count));
      }
      mapped_span = (max_mapped_end > min_mapped_addr) ? (max_mapped_end - min_mapped_addr) : 0U;
    }
  }

  [[nodiscard]] bool is_offset_aligned(std::uint64_t off) const noexcept {
    return ssbo_offset_align_pow2 ? ((off & ssbo_offset_align_mask) == 0U)
                                  : ((off % ssbo_offset_align) == 0U);
  }

  void mark_timeline_completed(std::uint64_t tl) noexcept {
    std::uint64_t cur = completed_timeline.load(std::memory_order_acquire);
    while (tl > cur &&
           !completed_timeline.compare_exchange_weak(cur, tl, std::memory_order_acq_rel,
                                                     std::memory_order_acquire)) {
    }
  }

  void mark_gpu_timeline_completed(std::uint64_t gpu_tl) noexcept {
    std::uint64_t cur = completed_gpu_timeline.load(std::memory_order_acquire);
    while (gpu_tl > cur &&
           !completed_gpu_timeline.compare_exchange_weak(cur, gpu_tl, std::memory_order_acq_rel,
                                                         std::memory_order_acquire)) {
    }
  }

  [[nodiscard]] bool acquire_scalar_frame_fast_locked(std::uint32_t& out_frame,
                                                      std::string& diagnostic) noexcept {
    const std::uint32_t slot = next_scalar_frame;
    const std::uint64_t prev_gpu_tl = scalar_frame_gpu_tl[slot];
    if (prev_gpu_tl != 0U && prev_gpu_tl > completed_gpu_timeline.load(std::memory_order_acquire)) {
      QueueBatchTempUnlock temp_unlock(this);
      std::uint32_t done = 0U;
      if (mf_platform_vulkan_uni_poll_timeline_v1(backend->fast_queue, prev_gpu_tl, &done) !=
          MF_BACKEND_SUCCESS) {
        diagnostic = "vulkan scalar ring: poll_timeline failed";
        return false;
      }
      if (done == 0U) {
        if (mf_platform_vulkan_uni_wait_timeline_v1(backend->fast_queue, prev_gpu_tl,
                                                    UINT64_C(10000000000)) != MF_BACKEND_SUCCESS) {
          diagnostic = "vulkan scalar ring: wait_timeline failed";
          return false;
        }
      }
      mark_gpu_timeline_completed(prev_gpu_tl);
    }
    out_frame = slot;
    return true;
  }

  [[nodiscard]] bool acquire_event_slot_locked(std::uint32_t& out_slot,
                                               mf_backend_event_v1& out_event,
                                               std::string& diagnostic) noexcept {
    auto& b = *backend;
    const std::uint32_t slot = next_event_slot;
    const mf_backend_event_v1 ev = event_slots[slot].handle;
    const std::uint64_t prev_tl = event_slots[slot].timeline.load(std::memory_order_relaxed);
    if (prev_tl != 0U && prev_tl > completed_timeline.load(std::memory_order_acquire)) {
      std::uint32_t done = 0U;
      if (b.api->query_event != nullptr) {
        const auto qst = b.api->query_event(b.instance, ev, &done);
        if (qst != MF_BACKEND_SUCCESS) {
          diagnostic = "vulkan event ring: query_event failed";
          return false;
        }
      }
      if (done == 0U) {
        const auto wst = b.api->wait_event(b.instance, ev, UINT64_C(10000000000));
        if (wst != MF_BACKEND_SUCCESS) {
          diagnostic = "vulkan event ring: wait_event on recycled slot failed";
          return false;
        }
      }
      mark_timeline_completed(prev_tl);
    }
    out_slot = slot;
    out_event = ev;
    return true;
  }

  [[nodiscard]] std::uint32_t next_scalar_cache_epoch_locked() noexcept {
    if (++scalar_cache_epoch == 0U) {
      for (auto& slot : scalar_cache) {
        slot.last_epoch = 0U;
      }
      scalar_cache_epoch = 1U;
    }
    return scalar_cache_epoch;
  }

  // Content-addressed read-only scalar slot lookup (<= 16 B) so repeated scalar
  // shapes reuse identical VkDescriptorBufferInfo offsets and avoid rotating
  // vkCmdPushDescriptorSetKHR writes. Returns slot offset or UINT64_MAX when the
  // caller should fall back to the rotating scalar_frame ring slot.
  [[nodiscard]] std::uint64_t stage_scalar_cached_locked(
      const void* data, std::size_t bytes, std::uint32_t epoch,
      std::array<std::int16_t, kMaxBindingArguments>& touched_slots,
      std::uint32_t& touched_count, bool& out_copied) noexcept {
    out_copied = false;
    auto& b = *backend;
    if (bytes == 0U || bytes > 16U || b.scalar_arena == 0U || b.scalar_arena_mapped == nullptr) {
      return std::numeric_limits<std::uint64_t>::max();
    }
    std::uint64_t lo = 0U;
    std::uint64_t hi = 0U;
    if (bytes == 4U) {
      std::uint32_t v32 = 0U;
      std::memcpy(&v32, data, sizeof(v32));
      lo = v32;
    } else if (bytes == 8U) {
      std::memcpy(&lo, data, sizeof(lo));
    } else if (bytes < 8U) {
      std::memcpy(&lo, data, bytes);
    } else {
      std::memcpy(&lo, data, 8U);
      std::memcpy(&hi, static_cast<const std::uint8_t*>(data) + 8U, bytes - 8U);
    }
    const auto len = static_cast<std::uint32_t>(bytes);
    if (last_scalar_slot < SharedBackendOwner::kScalarCacheSlots) {
      auto& s = scalar_cache[last_scalar_slot];
      if (s.valid && s.byte_len == len && s.lo == lo && s.hi == hi) {
        s.last_epoch = epoch;
        if (touched_count < kMaxBindingArguments) {
          touched_slots[touched_count++] = static_cast<std::int16_t>(last_scalar_slot);
        }
        return static_cast<std::uint64_t>(last_scalar_slot) * b.scalar_slot_stride;
      }
    }
    const std::uint64_t h = hash_inline_scalar(lo, hi, len);
    const std::uint32_t base =
        static_cast<std::uint32_t>(h & (SharedBackendOwner::kScalarCacheSets - 1U)) *
        SharedBackendOwner::kScalarCacheWays;
    const std::uint64_t done_tl = completed_timeline.load(std::memory_order_acquire);
    const std::uint64_t done_gpu_tl = completed_gpu_timeline.load(std::memory_order_acquire);

    std::uint32_t victim = SharedBackendOwner::kScalarCacheSlots;
    std::uint32_t victim_age = std::numeric_limits<std::uint32_t>::max();
    for (std::uint32_t w = 0U; w < SharedBackendOwner::kScalarCacheWays; ++w) {
      const std::uint32_t idx = base + w;
      const auto& s = scalar_cache[idx];
      if (s.valid && s.byte_len == len && s.lo == lo && s.hi == hi) {
        scalar_cache[idx].last_epoch = epoch;
        last_scalar_slot = idx;
        if (touched_count < kMaxBindingArguments) {
          touched_slots[touched_count++] = static_cast<std::int16_t>(idx);
        }
        return static_cast<std::uint64_t>(idx) * b.scalar_slot_stride;
      }
      if (s.last_epoch == epoch) {
        continue;
      }
      if (!s.valid) {
        victim = idx;
        victim_age = 0U;
      } else if (s.last_timeline <= done_tl && s.last_gpu_timeline <= done_gpu_tl &&
                 s.last_use < victim_age) {
        victim = idx;
        victim_age = s.last_use;
      }
    }
    if (victim == SharedBackendOwner::kScalarCacheSlots) {
      return std::numeric_limits<std::uint64_t>::max();
    }
    const std::uint64_t slot_offset = static_cast<std::uint64_t>(victim) * b.scalar_slot_stride;
    if (bytes == 4U) {
      std::uint32_t v32 = static_cast<std::uint32_t>(lo);
      std::memcpy(b.scalar_arena_mapped + slot_offset, &v32, sizeof(v32));
    } else if (bytes == 8U) {
      std::memcpy(b.scalar_arena_mapped + slot_offset, &lo, sizeof(lo));
    } else {
      std::memcpy(b.scalar_arena_mapped + slot_offset, data, bytes);
    }
    auto& dst = scalar_cache[victim];
    dst.lo = lo;
    dst.hi = hi;
    dst.byte_len = len;
    dst.last_timeline = 0U;
    dst.last_gpu_timeline = 0U;
    dst.last_use = ++scalar_cache_clock;
    dst.last_epoch = epoch;
    dst.valid = true;
    last_scalar_slot = victim;
    if (touched_count < kMaxBindingArguments) {
      touched_slots[touched_count++] = static_cast<std::int16_t>(victim);
    }
    out_copied = true;
    return slot_offset;
  }

  void commit_scalar_cache_slots_locked(
      const std::array<std::int16_t, kMaxBindingArguments>& touched_slots,
      std::uint32_t touched_count, std::uint64_t tl, std::uint64_t gpu_tl = 0U) noexcept {
    const std::uint32_t use_stamp = ++scalar_cache_clock;
    for (std::uint32_t i = 0U; i < touched_count; ++i) {
      const std::int16_t idx = touched_slots[i];
      if (idx >= 0 && static_cast<std::uint32_t>(idx) < SharedBackendOwner::kScalarCacheSlots) {
        auto& s = scalar_cache[static_cast<std::size_t>(idx)];
        if (tl > 0U) {
          s.last_timeline = tl;
        }
        if (gpu_tl > 0U) {
          s.last_gpu_timeline = gpu_tl;
        }
        s.last_use = use_stamp;
      }
    }
  }

  void pop_bda_head_locked() noexcept {
    bda_head = (bda_head + 1U) & (SharedBackendOwner::kBdaRingEntries - 1U);
    --bda_live_count;
  }

  [[nodiscard]] bool wait_and_pop_bda_head_locked(std::string& diagnostic) noexcept {
    auto& b = *backend;
    const auto head = bda_entries[bda_head];
    if (head.gpu_timeline != 0U && b.fast_queue != nullptr) {
      if (head.gpu_timeline > completed_gpu_timeline.load(std::memory_order_acquire)) {
        std::uint32_t done = 0U;
        if (mf_platform_vulkan_uni_poll_timeline_v1(b.fast_queue, head.gpu_timeline, &done) !=
            MF_BACKEND_SUCCESS) {
          diagnostic = "vulkan bda ring: poll_timeline failed";
          return false;
        }
        if (done == 0U) {
          if (mf_platform_vulkan_uni_wait_timeline_v1(b.fast_queue, head.gpu_timeline,
                                                      UINT64_C(10000000000)) !=
              MF_BACKEND_SUCCESS) {
            diagnostic = "vulkan bda ring: wait_timeline on recycled slice failed";
            return false;
          }
        }
        mark_gpu_timeline_completed(head.gpu_timeline);
      }
    } else if (head.timeline != 0U &&
               head.timeline > completed_timeline.load(std::memory_order_acquire)) {
      std::uint32_t done = 0U;
      if (b.api->query_event != nullptr) {
        const auto qst = b.api->query_event(b.instance, head.event, &done);
        if (qst != MF_BACKEND_SUCCESS) {
          diagnostic = "vulkan bda ring: query_event failed";
          return false;
        }
      }
      if (done == 0U) {
        const auto wst = b.api->wait_event(b.instance, head.event, UINT64_C(10000000000));
        if (wst != MF_BACKEND_SUCCESS) {
          diagnostic = "vulkan bda ring: wait_event on recycled slice failed";
          return false;
        }
      }
      mark_timeline_completed(head.timeline);
    }
    pop_bda_head_locked();
    return true;
  }

  [[nodiscard]] bool acquire_bda_slice_locked(std::uint64_t aligned_bytes,
                                              std::uint64_t& out_offset,
                                              std::string& diagnostic) noexcept {
    const std::uint64_t cap = backend->bda_arena_bytes;
    if (aligned_bytes == 0U || aligned_bytes > cap) {
      diagnostic = "vulkan bda ring: slice exceeds ring capacity";
      return false;
    }
    for (;;) {
      const std::uint64_t done_tl = completed_timeline.load(std::memory_order_acquire);
      const std::uint64_t done_gpu_tl = completed_gpu_timeline.load(std::memory_order_acquire);
      while (bda_live_count > 0U &&
             ((bda_entries[bda_head].gpu_timeline != 0U)
                  ? (bda_entries[bda_head].gpu_timeline <= done_gpu_tl)
                  : (bda_entries[bda_head].timeline <= done_tl))) {
        pop_bda_head_locked();
      }
      if (bda_live_count == 0U) {
        bda_write_cursor = 0U;
        out_offset = 0U;
        return true;
      }
      if (bda_live_count < SharedBackendOwner::kBdaRingEntries) {
        const std::uint64_t head_off = bda_entries[bda_head].offset;
        if (head_off < bda_write_cursor) {
          if (bda_write_cursor + aligned_bytes <= cap) {
            out_offset = bda_write_cursor;
            return true;
          }
          if (aligned_bytes <= head_off) {
            out_offset = 0U;
            return true;
          }
        } else {
          if (bda_write_cursor + aligned_bytes <= head_off) {
            out_offset = bda_write_cursor;
            return true;
          }
        }
      }
      if (!wait_and_pop_bda_head_locked(diagnostic)) {
        return false;
      }
    }
  }

  void push_bda_slice_locked(std::uint64_t offset, std::uint64_t aligned_bytes,
                             mf_backend_event_v1 ev, std::uint64_t tl,
                             std::uint64_t gpu_tl = 0U) noexcept {
    bda_entries[bda_tail] = BdaRingEntry{offset, tl, gpu_tl, ev};
    bda_tail = (bda_tail + 1U) & (SharedBackendOwner::kBdaRingEntries - 1U);
    ++bda_live_count;
    bda_write_cursor = offset + aligned_bytes;
  }

  [[nodiscard]] bool ensure_bda_arena_locked(std::uint64_t aligned_required_bytes,
                                             std::string& diagnostic) noexcept {
    static constexpr std::uint64_t kDefaultBdaArenaBytes = UINT64_C(2) * UINT64_C(1024) * UINT64_C(1024);
    static constexpr std::uint64_t kMaxSingleBdaBytes = UINT64_C(4) * UINT64_C(1024) * UINT64_C(1024);
    static constexpr std::uint64_t kMaxBdaArenaBytes = UINT64_C(16) * UINT64_C(1024) * UINT64_C(1024);
    auto& b = *backend;
    if (aligned_required_bytes == 0U || aligned_required_bytes > kMaxSingleBdaBytes) {
      return false;
    }
    if (b.bda_arena != 0U && b.bda_arena_mapped != nullptr &&
        b.bda_arena_bytes >= aligned_required_bytes) {
      return true;
    }
    if (b.fp == nullptr || b.fp->allocate_memory_ex == nullptr ||
        b.fp->get_memory_info == nullptr) {
      diagnostic = "vulkan bda ring: fastpath allocation extension unavailable";
      return false;
    }
    const std::uint64_t align = std::max<std::uint64_t>(256U, ssbo_offset_align);
    const std::uint64_t doubled =
        (b.bda_arena_bytes > kMaxBdaArenaBytes / UINT64_C(2)) ? kMaxBdaArenaBytes
                                                              : (b.bda_arena_bytes * UINT64_C(2));
    const std::uint64_t target = std::max<std::uint64_t>(
        {kDefaultBdaArenaBytes,
         std::min<std::uint64_t>(kMaxBdaArenaBytes, aligned_required_bytes * UINT64_C(2)),
         doubled});
    const std::uint64_t new_total = (target + align - 1U) & ~(align - 1U);
    if (new_total < aligned_required_bytes) {
      return false;
    }
    if (b.bda_arena != 0U) {
      auto flush_fn = (b.fp != nullptr && b.fp->flush_queue != nullptr)
                          ? b.fp->flush_queue
                          : (b.uni_ext != nullptr ? b.uni_ext->flush_queue : nullptr);
      if (flush_fn != nullptr) {
        (void)flush_fn(b.instance, b.queue);
      }
      if (b.api->synchronize_queue != nullptr) {
        if (b.api->synchronize_queue(b.instance, b.queue, UINT64_C(10000000000)) !=
            MF_BACKEND_SUCCESS) {
          diagnostic = "vulkan bda ring: queue synchronize failed before grow";
          return false;
        }
      }
      const std::uint64_t sub_tl = submitted_timeline.load(std::memory_order_acquire);
      if (sub_tl > 0U) {
        mark_timeline_completed(sub_tl);
      }
      const std::uint64_t sub_gpu_tl = submitted_gpu_timeline.load(std::memory_order_acquire);
      if (sub_gpu_tl > 0U) {
        mark_gpu_timeline_completed(sub_gpu_tl);
      }
      b.api->free_memory(b.instance, b.bda_arena);
      b.bda_arena = 0U;
      b.bda_arena_mapped = nullptr;
      b.bda_arena_bytes = 0U;
      b.bda_arena_desc = {};
      bda_head = 0U;
      bda_tail = 0U;
      bda_live_count = 0U;
      bda_write_cursor = 0U;
    }
    mf_backend_memory_v1 mem = 0U;
    if (b.fp->allocate_memory_ex(b.instance, b.context, new_total, align,
                                 MF_BACKEND_MEM_HOST_CACHED, &mem) != MF_BACKEND_SUCCESS ||
        mem == 0U) {
      diagnostic = "vulkan bda ring: allocate_memory_ex failed";
      return false;
    }
    void* mapped = nullptr;
    std::uint64_t bda = 0U;
    if (b.fp->get_memory_info(b.instance, mem, &mapped, &bda) != MF_BACKEND_SUCCESS ||
        mapped == nullptr) {
      b.api->free_memory(b.instance, mem);
      diagnostic = "vulkan bda ring: get_memory_info failed";
      return false;
    }
    std::memset(mapped, 0, static_cast<std::size_t>(new_total));
    b.bda_arena = mem;
    b.bda_arena_mapped = static_cast<std::uint8_t*>(mapped);
    b.bda_arena_bytes = new_total;
    b.bda_arena_desc = {};
    if (mf_platform_vulkan_uni_query_mem_desc_v1 != nullptr) {
      (void)mf_platform_vulkan_uni_query_mem_desc_v1(b.instance, mem, &b.bda_arena_desc);
    }
    bda_head = 0U;
    bda_tail = 0U;
    bda_live_count = 0U;
    bda_write_cursor = 0U;
    return true;
  }

  [[gnu::always_inline]] static std::size_t direct_cache_slot(std::uintptr_t addr) noexcept {
    // Mix 4 KiB, 2 MiB, and 1 GiB page bits so hugepage/slab-aligned buffers never collide.
    return ((addr >> 12U) ^ (addr >> 21U) ^ (addr >> 30U)) & (kDirectCacheSlots - 1U);
  }

  [[gnu::noinline]] [[nodiscard]] const MappedBuffer* find_direct_buffer_slow_ptr_locked(
      std::uintptr_t addr, std::size_t bytes, std::uint64_t& out_offset) const noexcept {
    const std::size_t slot = direct_cache_slot(addr);
    if (!has_overlapping_ranges) {
      for (std::size_t m = 0U; m < direct_mru.size(); ++m) {
        const auto& reg = direct_mru[m];
        if (reg.handle != 0U && addr >= reg.base_addr) {
          const std::uint64_t off = static_cast<std::uint64_t>(addr - reg.base_addr);
          if (off < reg.byte_count && bytes <= reg.byte_count - off) {
            if (!is_offset_aligned(off)) {
              return nullptr;
            }
            direct_cache[slot] = reg;
            out_offset = off;
            return &direct_cache[slot];
          }
        }
      }
    }
    auto it = std::upper_bound(
        sorted_buffers.begin(), sorted_buffers.end(), addr,
        [](std::uintptr_t target, const MappedBuffer& entry) { return target < entry.base_addr; });
    if (it == sorted_buffers.begin()) {
      return nullptr;
    }
    --it;
    const auto& reg = *it;
    if (addr < reg.base_addr) {
      return nullptr;
    }
    const std::uint64_t off = static_cast<std::uint64_t>(addr - reg.base_addr);
    if (off >= reg.byte_count || bytes > reg.byte_count - off) {
      return nullptr;
    }
    if (!is_offset_aligned(off)) {
      return nullptr;
    }
    if (!has_overlapping_ranges) {
      direct_cache[slot] = reg;
      if (direct_mru[0].handle != reg.handle) {
        direct_mru[1] = direct_mru[0];
        direct_mru[0] = reg;
      }
      out_offset = off;
      return &direct_cache[slot];
    }
    out_offset = off;
    return &reg;
  }

  [[gnu::always_inline]] [[nodiscard]] inline const MappedBuffer* find_direct_buffer_hoisted_locked(
      std::uintptr_t addr, std::size_t bytes, std::uintptr_t min_addr, std::uintptr_t span,
      bool no_overlap, bool align_pow2, std::uint64_t align_mask, std::uint64_t align_val,
      const MappedBuffer* cache_ptr, const MappedBuffer*& last_buf,
      std::uint64_t& out_offset) const noexcept {
    const std::uintptr_t rel = addr - min_addr;
    if (__builtin_expect(rel >= span || bytes > span - rel, 0)) {
      return nullptr;
    }
    if (__builtin_expect(no_overlap, 1)) {
      if (last_buf != nullptr) {
        const std::uint64_t off = static_cast<std::uint64_t>(addr - last_buf->base_addr);
        if (off < last_buf->byte_count && bytes <= last_buf->byte_count - off) {
          const bool ok = align_pow2 ? ((off & align_mask) == 0U) : ((off % align_val) == 0U);
          if (__builtin_expect(!ok, 0)) {
            return nullptr;
          }
          out_offset = off;
          return last_buf;
        }
      }
      const auto& reg = cache_ptr[direct_cache_slot(addr)];
      const std::uint64_t off = static_cast<std::uint64_t>(addr - reg.base_addr);
      if (__builtin_expect(reg.handle != 0U && off < reg.byte_count && bytes <= reg.byte_count - off,
                           1)) {
        const bool ok = align_pow2 ? ((off & align_mask) == 0U) : ((off % align_val) == 0U);
        if (__builtin_expect(!ok, 0)) {
          return nullptr;
        }
        last_buf = &reg;
        out_offset = off;
        return &reg;
      }
    }
    const MappedBuffer* slow = find_direct_buffer_slow_ptr_locked(addr, bytes, out_offset);
    if (slow != nullptr && no_overlap) {
      last_buf = slow;
    }
    return slow;
  }

  [[gnu::always_inline]] [[nodiscard]] inline const MappedBuffer* find_direct_buffer_fast_locked(
      std::uintptr_t addr, std::size_t bytes, const MappedBuffer*& last_buf,
      std::uint64_t& out_offset) const noexcept {
    if (__builtin_expect(bytes == 0U, 0)) {
      return nullptr;
    }
    return find_direct_buffer_hoisted_locked(addr, bytes, min_mapped_addr, mapped_span,
                                             !has_overlapping_ranges, ssbo_offset_align_pow2,
                                             ssbo_offset_align_mask, ssbo_offset_align,
                                             direct_cache.data(), last_buf, out_offset);
  }

  [[gnu::noinline]] bool stage_unregistered_scalar_fast_locked(
      const VulkanLaunchBuffer& view, std::uint32_t binding, bool barrier_all,
      mf_vulkan_uni_ssbo_binding_v1* ssbo_bindings, std::uint32_t& ssbo_count,
      mf_vulkan_uni_hazard_range_v1* read_hazards, std::uint32_t& read_hazard_count,
      std::uint32_t& scalar_epoch, std::uint32_t& scalar_frame, bool& used_scalar_frame,
      std::array<std::int16_t, kMaxBindingArguments>& touched_scalar_slots,
      std::uint32_t& touched_scalar_count, std::uint64_t& staged_inc,
      std::string& diagnostic) noexcept {
    auto& b = *backend;
    const std::size_t bytes = view.size_bytes;
    if (bytes > b.scalar_slot_stride || b.scalar_arena == 0U || b.scalar_arena_mapped == nullptr ||
        b.scalar_arena_desc.vk_buffer == 0U) {
      diagnostic = "vulkan async submit: unregistered host buffer requires synchronous launch";
      return false;
    }
    if (scalar_epoch == 0U) {
      scalar_epoch = next_scalar_cache_epoch_locked();
    }
    bool copied = false;
    std::uint64_t slot_offset = stage_scalar_cached_locked(
        view.bytes, bytes, scalar_epoch, touched_scalar_slots, touched_scalar_count, copied);
    if (slot_offset == std::numeric_limits<std::uint64_t>::max()) {
      if (!used_scalar_frame) {
        if (!acquire_scalar_frame_fast_locked(scalar_frame, diagnostic)) {
          return false;
        }
        used_scalar_frame = true;
      }
      slot_offset = b.scalar_ring_base_offset +
                    (static_cast<std::uint64_t>(scalar_frame) * kMaxBindingArguments + binding) *
                        b.scalar_slot_stride;
      std::memcpy(b.scalar_arena_mapped + slot_offset, view.bytes, bytes);
      copied = true;
    }
    ssbo_bindings[ssbo_count++] = mf_vulkan_uni_ssbo_binding_v1{
        b.scalar_arena_desc.vk_buffer, b.scalar_arena_desc.base_offset + slot_offset,
        b.scalar_arena_desc.requested_size - slot_offset};
    if (!barrier_all) {
      append_coalesced_read_hazard(read_hazards, read_hazard_count, b.scalar_arena, slot_offset,
                                   static_cast<std::uint64_t>(bytes));
    }
    if (copied) {
      ++staged_inc;
    }
    return true;
  }

  [[gnu::always_inline]] [[nodiscard]] inline bool find_direct_buffer_locked(
      std::uintptr_t addr, std::size_t bytes, mf_backend_memory_v1& out_handle,
      std::uint64_t& out_offset) const noexcept {
    const MappedBuffer* last = nullptr;
    const MappedBuffer* hit = find_direct_buffer_fast_locked(addr, bytes, last, out_offset);
    if (hit == nullptr) {
      return false;
    }
    out_handle = hit->handle;
    return true;
  }

  [[gnu::noinline]] bool submit_async_legacy_locked(
      VulkanKernelModule::State& state, const VulkanLaunchBuffer* buf_ptr, std::size_t buf_count,
      std::uint32_t element_count, std::uint32_t launch_flags, std::uint32_t grid_y,
      std::uint32_t grid_z, VulkanAsyncTicket& out_ticket, std::string& diagnostic);

  template <bool HasPush, bool QueueLocked = false>
  [[gnu::always_inline]] inline bool submit_async_fast_locked(
      VulkanKernelModule::State& state, const VulkanLaunchBuffer* buf_ptr, std::size_t buf_count,
      std::uint32_t element_count, std::uint32_t launch_flags, std::uint32_t grid_y,
      std::uint32_t grid_z, VulkanAsyncTicket& out_ticket, std::string& diagnostic);

  static inline thread_local State* tls_active_batch_state = nullptr;
  static inline thread_local std::shared_ptr<State> tls_batch_owner_hold{};
  static inline thread_local std::weak_ptr<State> tls_last_route_state{};
  static inline thread_local const State* tls_last_route_raw = nullptr;
};

struct VulkanKernelModule::State final {
  std::shared_ptr<SharedBackendOwner> backend;
  std::uint64_t generation = 0U;
  VulkanProgram lowered{};
  mf_backend_module_v1 module_handle = 0U;
  const void* fast_pipeline = nullptr;
  std::uint32_t argument_count = 0U;
  std::uint32_t max_source_index = 0U;
  std::uint32_t write_mask = 0U;
  std::uint32_t push_mask = 0U;
  std::uint32_t push_packed_bytes = 0U;
  bool push_has_padding = false;
  bool identity_sources = false;
  std::array<std::uint8_t, kMaxBindingArguments> push_offsets{};
  std::array<std::uint8_t, kMaxBindingArguments> push_sizes{};
  std::vector<mf_backend_memory_v1> device_buffers;
  std::vector<std::uint64_t> buffer_capacities;

  ~State() {
    if (!backend || !backend->is_ready()) {
      return;
    }
    for (mf_backend_memory_v1 mem : device_buffers) {
      if (mem != 0U) {
        backend->api->free_memory(backend->instance, mem);
      }
    }
    device_buffers.clear();
    buffer_capacities.clear();
    if (module_handle != 0U) {
      backend->api->unload_module(backend->instance, module_handle);
      module_handle = 0U;
    }
  }
};

struct VulkanLaunch::State final {
  std::shared_ptr<VulkanExecutionRoute::State> owner;
  std::shared_ptr<VulkanKernelModule::State> module;
  std::unique_lock<FastFutexMutex> lock;
  std::array<VulkanLaunchBuffer, kMaxBindingArguments> inline_buffers;
  std::size_t inline_buffer_count = 0U;
  std::vector<VulkanLaunchBuffer> overflow_buffers;
  alignas(16) std::array<std::uint8_t, kMaxBindingArguments * kPackedArgRecordSize> packed_args;
  std::uint32_t packed_args_size = 0U;
  std::array<std::uint8_t, kMaxBindingArguments> skip_writeback{};
  std::array<std::uint8_t, kMaxBindingArguments> direct_binding{};
  std::array<std::int16_t, kMaxBindingArguments> touched_scalar_slots;
  std::uint32_t touched_scalar_count = 0U;
  mf_backend_event_v1 event_handle = 0U;
  std::uint32_t event_slot = 0U;
  std::uint64_t timeline = 0U;
  std::uint32_t groups = 0U;
  std::uint32_t grid_y = 1U;
  std::uint32_t grid_z = 1U;
  bool has_staged_write = false;
  bool submitted = false;
  bool completed = false;
  bool reacquire_queue_batch = false;

  State(std::shared_ptr<VulkanExecutionRoute::State> route,
        std::shared_ptr<VulkanKernelModule::State> kernel,
        std::span<const VulkanLaunchBuffer> views)
      : owner(std::move(route)),
        module(std::move(kernel)),
        lock(owner->launch_mutex, std::defer_lock) {
    if (VulkanExecutionRoute::State::tls_active_batch_state != owner.get()) {
      lock.lock();
    } else if (owner->queue_batch_locked) {
      mf_platform_vulkan_uni_end_batch_fast_v1(owner->backend->fast_queue);
      owner->queue_batch_locked = false;
      reacquire_queue_batch = true;
    }
    if (views.size() <= kMaxBindingArguments) {
      inline_buffer_count = views.size();
      std::copy(views.begin(), views.end(), inline_buffers.begin());
    } else {
      overflow_buffers.assign(views.begin(), views.end());
    }
  }

  [[nodiscard]] const VulkanLaunchBuffer* buffer_data() const noexcept {
    return overflow_buffers.empty() ? inline_buffers.data() : overflow_buffers.data();
  }

  [[nodiscard]] std::size_t buffer_count() const noexcept {
    return overflow_buffers.empty() ? inline_buffer_count : overflow_buffers.size();
  }

  ~State() {
    if (event_handle != 0U && owner && owner->is_ready()) {
      auto& b = *owner->backend;
      if (submitted && !completed) {
        if (b.api->wait_event(b.instance, event_handle, UINT64_C(5000000000)) ==
            MF_BACKEND_SUCCESS) {
          owner->mark_timeline_completed(timeline);
        }
      }
      event_handle = 0U;
    }
    if (reacquire_queue_batch && owner && owner->is_ready() && owner->backend->fast_queue != nullptr) {
      mf_platform_vulkan_uni_begin_batch_fast_v1(owner->backend->fast_queue);
      owner->queue_batch_locked = true;
      reacquire_queue_batch = false;
    }
  }

  static std::uint64_t generation(mf_backend_instance_v1 instance) {
    auto& self = *reinterpret_cast<State*>(instance);
    return self.owner->is_ready() ? self.owner->generation : 0U;
  }

  static mf_backend_status_v1 submit(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                     const mf_backend_launch_v1* request,
                                     mf_backend_event_v1 event) {
    auto& self = *reinterpret_cast<State*>(instance);
    if (!request || queue != 1U || event != self.timeline ||
        request->module != reinterpret_cast<std::uintptr_t>(self.module.get()) ||
        request->kernel_id != 1U || request->grid[0] != self.groups ||
        request->grid[1] != self.grid_y || request->grid[2] != self.grid_z ||
        request->block[0] != kWorkgroupSizeX || request->block[1] != 1U ||
        request->block[2] != 1U || request->argument_size || request->dynamic_shared_bytes) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    if (request->flags) {
      return MF_BACKEND_UNSUPPORTED;
    }
    if (self.submitted) {
      return MF_BACKEND_BUSY;
    }
    auto& b = *self.owner->backend;
    mf_backend_launch_v1 real_launch{};
    real_launch.struct_size = static_cast<std::uint32_t>(sizeof(real_launch));
    real_launch.module = self.module->module_handle;
    real_launch.argument_bytes = self.packed_args.data();
    real_launch.argument_size = static_cast<std::uint64_t>(self.packed_args_size);
    real_launch.grid[0] = self.groups;
    real_launch.grid[1] = self.grid_y;
    real_launch.grid[2] = self.grid_z;
    real_launch.block[0] = kWorkgroupSizeX;
    real_launch.block[1] = 1U;
    real_launch.block[2] = 1U;
    const auto st = b.api->submit(b.instance, b.queue, &real_launch, self.event_handle);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    if (b.fp != nullptr && b.fp->flush_queue != nullptr) {
      const auto fl = b.fp->flush_queue(b.instance, b.queue);
      if (fl != MF_BACKEND_SUCCESS) {
        return fl;
      }
    }
    self.owner->event_slots[self.event_slot].timeline.store(self.timeline,
                                                            std::memory_order_release);
    if (self.touched_scalar_count > 0U) {
      self.owner->commit_scalar_cache_slots_locked(self.touched_scalar_slots,
                                                   self.touched_scalar_count, self.timeline);
    }
    self.owner->next_event_slot =
        (self.event_slot + 1U) & (SharedBackendOwner::kEventRingSlots - 1U);
    self.owner->submitted_timeline.store(self.timeline, std::memory_order_release);
    self.submitted = true;
    return MF_BACKEND_SUCCESS;
  }

  static mf_backend_status_v1 wait(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                   std::uint64_t timeout_ns) {
    auto& self = *reinterpret_cast<State*>(instance);
    if (event != self.timeline || !self.submitted) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    auto& b = *self.owner->backend;
    const auto st = b.api->wait_event(b.instance, self.event_handle, timeout_ns);
    if (st == MF_BACKEND_SUCCESS) {
      self.completed = true;
      self.owner->mark_timeline_completed(self.timeline);
    }
    return st;
  }
};

VulkanLaunch::VulkanLaunch(std::unique_ptr<State> state) : state_(std::move(state)) {}
VulkanLaunch::~VulkanLaunch() = default;

mf_backend_binding_v1 VulkanLaunch::binding() noexcept {
  static const mf_backend_api_v1 api = [] {
    mf_backend_api_v1 value{};
    value.header = {MF_BACKEND_ABI_VERSION_1, sizeof(value),
                    MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_EVENTS, nullptr};
    value.submit = State::submit;
    value.wait_event = State::wait;
    return value;
  }();
  return {sizeof(mf_backend_binding_v1), MF_BACKEND_TARGET_VULKAN, &api,
          reinterpret_cast<std::uintptr_t>(state_.get()), 1U, 1U, state_->owner->generation,
          State::generation};
}

mf_backend_launch_v1 VulkanLaunch::request() const noexcept {
  mf_backend_launch_v1 value{};
  value.struct_size = sizeof(value);
  value.module = reinterpret_cast<std::uintptr_t>(state_->module.get());
  value.kernel_id = 1U;
  value.grid[0] = state_->groups;
  value.grid[1] = state_->grid_y;
  value.grid[2] = state_->grid_z;
  value.block[0] = kWorkgroupSizeX;
  value.block[1] = value.block[2] = 1U;
  return value;
}

mf_backend_event_v1 VulkanLaunch::event() const noexcept { return state_->timeline; }

bool VulkanLaunch::complete(std::string& diagnostic) {
  if (!state_->completed) {
    diagnostic = "vulkan launch: work has not completed";
    return false;
  }
  if (!state_->has_staged_write) {
    return true;
  }
  auto& module = *state_->module;
  auto& b = *state_->owner->backend;
  struct WritebackEntry {
    std::uint32_t binding;
    std::uintptr_t addr;
    std::uint64_t bytes;
    bool direct;
  };
  std::array<WritebackEntry, kMaxBindingArguments> writes{};
  std::size_t write_count = 0U;
  const VulkanLaunchBuffer* buf_ptr = state_->buffer_data();
  for (std::uint32_t binding = 0U; binding < module.argument_count; ++binding) {
    if (module.lowered.reflection.argument_roles[binding] != kBindingRoleWrite) {
      continue;
    }
    const bool is_direct = state_->direct_binding[binding] != 0U;
    if (!is_direct && state_->skip_writeback[binding] != 0U) {
      continue;
    }
    const auto source = module.lowered.reflection.argument_sources[binding];
    const auto& view = buf_ptr[source];
    writes[write_count++] =
        WritebackEntry{binding, reinterpret_cast<std::uintptr_t>(view.bytes),
                       static_cast<std::uint64_t>(view.size_bytes), is_direct};
  }
  // Sort distinct writeback views by ascending host address so sub-allocations
  // inside the same caching-allocator slab never overwrite a higher-offset
  // output binding with stale pre-launch bytes; clamp shared-tail slabs to the
  // non-overlapping prefix before the next write binding. Direct-mapped GPU
  // bindings stay in the sorted list as clamp boundaries but require 0 D2H copy.
  if (write_count > 1U) {
    std::sort(writes.begin(), writes.begin() + static_cast<std::ptrdiff_t>(write_count),
              [](const WritebackEntry& lhs, const WritebackEntry& rhs) {
                return lhs.addr < rhs.addr;
              });
  }
  for (std::size_t idx = 0U; idx < write_count; ++idx) {
    if (writes[idx].direct) {
      continue;
    }
    std::uint64_t copy_bytes = writes[idx].bytes;
    if (idx + 1U < write_count && writes[idx + 1U].addr > writes[idx].addr) {
      const std::uint64_t gap = static_cast<std::uint64_t>(writes[idx + 1U].addr - writes[idx].addr);
      if (gap < copy_bytes &&
          writes[idx].addr + writes[idx].bytes == writes[idx + 1U].addr + writes[idx + 1U].bytes) {
        copy_bytes = gap;
      }
    }
    mf_backend_copy_v1 d2h{};
    d2h.struct_size = static_cast<std::uint32_t>(sizeof(d2h));
    d2h.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
    d2h.source = module.device_buffers[writes[idx].binding];
    d2h.destination = writes[idx].addr;
    d2h.byte_count = copy_bytes;
    if (b.api->copy(b.instance, b.queue, &d2h, 0U) != MF_BACKEND_SUCCESS) {
      diagnostic = "vulkan launch: readback copy failed";
      return false;
    }
  }
  return true;
}

VulkanExecutionRoute::VulkanExecutionRoute() : state_(std::make_shared<State>()) {}
VulkanExecutionRoute::~VulkanExecutionRoute() = default;

const mf_vulkan_capability_profile_v1& VulkanExecutionRoute::profile() const noexcept {
  return state_->profile;
}

const std::array<std::uint32_t, 3>& VulkanExecutionRoute::max_workgroup_count() const noexcept {
  return state_->max_workgroup_count;
}

bool VulkanExecutionRoute::ready() const noexcept { return state_->is_ready(); }

std::unique_ptr<VulkanKernelModule> VulkanExecutionRoute::prepare(const VulkanProgram& program,
                                                                  std::string& diagnostic) {
  if (!state_->is_ready()) {
    diagnostic = "vulkan worker: execution route is not ready";
    return nullptr;
  }
  auto module = std::make_unique<VulkanKernelModule>();
  VulkanKernelModule::State& state = *module->state();
  state.lowered = program;
  state.argument_count = state.lowered.reflection.argument_count;
  if (state.argument_count == 0U || state.argument_count > kMaxBindingArguments) {
    diagnostic = "vulkan lowering: unsupported argument count";
    return nullptr;
  }
  if (state.lowered.spirv_binary.empty() || state.lowered.entry_point.empty() ||
      state.lowered.entry_point.size() > 256U) {
    diagnostic = "vulkan lowering: empty SPIR-V binary or entry point";
    return nullptr;
  }

  const auto& refl = state.lowered.reflection;
  if (refl.push_constant_bytes > 128U || (refl.push_constant_bytes & 3U) != 0U ||
      (refl.push_constant_bytes > 0U &&
       (refl.push_constant_mask == 0U || refl.ssbo_binding_count > state.argument_count))) {
    diagnostic = "vulkan lowering: invalid push-constant reflection";
    return nullptr;
  }

  // Wrap lowered SPIR-V + entry_point in MFSPV2 (Wave32 required subgroup size for
  // CooperativeMatrixKHR and direct SPIR-V 1.6 compute kernels, unlocking RDNA3 Wave32
  // WMMA and VOPD dual-issue FP32, and/or inline push constants) or MFSPV1 envelope
  // for platform/vulkan-uni.
  const auto name_len = static_cast<std::uint32_t>(state.lowered.entry_point.size());
  const std::size_t spv_bytes = state.lowered.spirv_binary.size() * sizeof(std::uint32_t);
  const bool is_spv_16 =
      state.lowered.spirv_binary.size() >= 2U && state.lowered.spirv_binary[1U] >= 0x00010600U;
  const bool needs_wave32 = (is_spv_16 || spirv_uses_coopmat_khr(state.lowered.spirv_binary)) &&
                            state_->profile.subgroup_size_min <= 32U &&
                            state_->profile.subgroup_size_max >= 32U;
  std::vector<std::uint8_t> envelope;
  if (needs_wave32 || refl.push_constant_bytes > 0U) {
    struct Spv2Header {
      std::uint8_t magic[8];
      std::uint32_t mode;
      std::uint32_t required_subgroup_size;
      std::uint32_t push_constant_bytes;
      std::uint32_t ssbo_binding_count;
      std::uint32_t entry_name_len;
      std::uint32_t spec_const_count;
    } hdr{};
    std::memcpy(hdr.magic, kSpv2Magic, sizeof(hdr.magic));
    hdr.mode = kSpv2ModeSsboPushDesc;
    hdr.required_subgroup_size = needs_wave32 ? 32U : 0U;
    hdr.push_constant_bytes = refl.push_constant_bytes;
    hdr.ssbo_binding_count =
        refl.push_constant_bytes > 0U ? refl.ssbo_binding_count : state.argument_count;
    hdr.entry_name_len = name_len;
    hdr.spec_const_count = 0U;
    const std::size_t padded_name = (static_cast<std::size_t>(name_len) + 3U) & ~std::size_t{3U};
    envelope.reserve(sizeof(hdr) + padded_name + spv_bytes);
    const auto* hdr_ptr = reinterpret_cast<const std::uint8_t*>(&hdr);
    envelope.insert(envelope.end(), hdr_ptr, hdr_ptr + sizeof(hdr));
    envelope.insert(envelope.end(),
                    reinterpret_cast<const std::uint8_t*>(state.lowered.entry_point.data()),
                    reinterpret_cast<const std::uint8_t*>(state.lowered.entry_point.data()) +
                        name_len);
    envelope.insert(envelope.end(), padded_name - name_len, static_cast<std::uint8_t>(0U));
  } else {
    envelope.reserve(12U + name_len + spv_bytes);
    envelope.insert(envelope.end(), reinterpret_cast<const std::uint8_t*>(kSpv1Magic),
                    reinterpret_cast<const std::uint8_t*>(kSpv1Magic) + 8U);
    const auto* len_ptr = reinterpret_cast<const std::uint8_t*>(&name_len);
    envelope.insert(envelope.end(), len_ptr, len_ptr + sizeof(name_len));
    envelope.insert(envelope.end(),
                    reinterpret_cast<const std::uint8_t*>(state.lowered.entry_point.data()),
                    reinterpret_cast<const std::uint8_t*>(state.lowered.entry_point.data()) +
                        name_len);
  }
  const auto* spv_ptr = reinterpret_cast<const std::uint8_t*>(state.lowered.spirv_binary.data());
  envelope.insert(envelope.end(), spv_ptr, spv_ptr + spv_bytes);

  auto& b = *state_->backend;
  mf_backend_module_v1 mod_handle = 0U;
  if (b.api->load_module(b.instance, 0U, envelope.data(), envelope.size(), &mod_handle) !=
          MF_BACKEND_SUCCESS ||
      mod_handle == 0U) {
    diagnostic = "vulkan pipeline: platform/vulkan-uni module creation failed";
    return nullptr;
  }
  state.backend = state_->backend;
  state.generation = state_->generation;
  state.module_handle = mod_handle;
  state.fast_pipeline =
      (b.fast_queue != nullptr && mf_platform_vulkan_uni_resolve_pipeline_v1 != nullptr)
          ? mf_platform_vulkan_uni_resolve_pipeline_v1(b.instance, mod_handle)
          : nullptr;
  state.push_mask = refl.push_constant_bytes > 0U ? refl.push_constant_mask : 0U;
  state.push_packed_bytes = 0U;
  state.push_has_padding = false;
  state.max_source_index = 0U;
  state.write_mask = 0U;
  state.identity_sources = true;
  state.push_sizes = {};
  for (std::uint32_t b_idx = 0U; b_idx < state.argument_count; ++b_idx) {
    const std::uint32_t src = refl.argument_sources[b_idx];
    if (src > state.max_source_index) {
      state.max_source_index = src;
    }
    if (src != b_idx) {
      state.identity_sources = false;
    }
    if (refl.argument_roles[b_idx] == kBindingRoleWrite) {
      state.write_mask |= (1U << b_idx);
    }
  }
  if (state.push_mask != 0U) {
    std::uint32_t cursor = 0U;
    for (std::uint32_t b_idx = 0U; b_idx < state.argument_count; ++b_idx) {
      if ((state.push_mask & (1U << b_idx)) != 0U) {
        const std::uint32_t raw_sz = refl.push_constant_sizes[b_idx];
        const std::uint32_t sz = (raw_sz == 8U) ? 8U : 4U;
        const std::uint32_t aligned = (cursor + (sz - 1U)) & ~(sz - 1U);
        if (aligned > cursor) {
          state.push_has_padding = true;
        }
        state.push_offsets[b_idx] = static_cast<std::uint8_t>(aligned);
        state.push_sizes[b_idx] =
            (refl.argument_roles[b_idx] == kBindingRoleScalar && (raw_sz == 4U || raw_sz == 8U))
                ? static_cast<std::uint8_t>(raw_sz)
                : static_cast<std::uint8_t>(0U);
        cursor = aligned + sz;
      }
    }
    state.push_packed_bytes = cursor;
  }
  state.device_buffers.assign(state.argument_count, 0U);
  state.buffer_capacities.assign(state.argument_count, 0U);
  return module;
}

bool VulkanExecutionRoute::allocate_device_buffer(std::uint64_t byte_count, std::uint64_t alignment,
                                                  std::uint64_t& out_handle, void*& out_mapped_ptr,
                                                  std::uint64_t& out_device_address) {
  out_handle = 0U;
  out_mapped_ptr = nullptr;
  out_device_address = 0U;
  if (byte_count == 0U || !state_ || !state_->is_ready()) {
    return false;
  }
  auto& b = *state_->backend;
  if (b.fp == nullptr || b.fp->allocate_memory_ex == nullptr || b.fp->get_memory_info == nullptr) {
    return false;
  }
  const std::uint64_t effective_align = std::max<std::uint64_t>(alignment, 256U);
  mf_backend_memory_v1 mem = 0U;
  if (b.fp->allocate_memory_ex(b.instance, b.context, byte_count, effective_align,
                               MF_BACKEND_MEM_HOST_CACHED, &mem) != MF_BACKEND_SUCCESS ||
      mem == 0U) {
    return false;
  }
  void* mapped = nullptr;
  std::uint64_t bda = 0U;
  if (b.fp->get_memory_info(b.instance, mem, &mapped, &bda) != MF_BACKEND_SUCCESS ||
      mapped == nullptr) {
    b.api->free_memory(b.instance, mem);
    return false;
  }
  std::memset(mapped, 0, static_cast<std::size_t>(byte_count));
  mf_vulkan_uni_mem_desc_v1 mdesc{};
  if (b.fast_queue != nullptr && mf_platform_vulkan_uni_query_mem_desc_v1 != nullptr) {
    (void)mf_platform_vulkan_uni_query_mem_desc_v1(b.instance, mem, &mdesc);
  }
  const auto base_addr = reinterpret_cast<std::uintptr_t>(mapped);
  {
    std::unique_lock<FastFutexMutex> launch_lock(state_->launch_mutex, std::defer_lock);
    if (State::tls_active_batch_state != state_.get()) {
      launch_lock.lock();
    }
    std::lock_guard<FastFutexMutex> map_lock(state_->buffer_map_mutex);
    state_->upsert_buffer_locked(VulkanExecutionRoute::State::MappedBuffer{
        mem, base_addr, byte_count, mdesc.vk_buffer, mdesc.base_offset, mdesc.requested_size,
        mdesc.bda != 0U ? mdesc.bda : bda});
  }
  out_handle = mem;
  out_mapped_ptr = mapped;
  out_device_address = bda;
  return true;
}

void VulkanExecutionRoute::free_device_buffer(std::uint64_t handle) noexcept {
  if (handle == 0U || !state_ || !state_->is_ready()) {
    return;
  }
  const bool in_batch = (State::tls_active_batch_state == state_.get());
  {
    std::unique_lock<FastFutexMutex> launch_lock(state_->launch_mutex, std::defer_lock);
    if (!in_batch) {
      launch_lock.lock();
    }
    std::lock_guard<FastFutexMutex> map_lock(state_->buffer_map_mutex);
    state_->erase_buffer_locked(handle);
  }
  VulkanExecutionRoute::State::QueueBatchTempUnlock temp_unlock(in_batch ? state_.get() : nullptr);
  auto& b = *state_->backend;
  b.api->free_memory(b.instance, static_cast<mf_backend_memory_v1>(handle));
}

bool VulkanExecutionRoute::register_host_buffer(void* host_ptr, std::uint64_t byte_count,
                                                std::uint64_t& out_handle,
                                                std::uint64_t& out_device_address) {
  out_handle = 0U;
  out_device_address = 0U;
  if (host_ptr == nullptr || byte_count == 0U || !state_ || !state_->is_ready()) {
    return false;
  }
  auto& b = *state_->backend;
  auto import_fn = (b.fp != nullptr && b.fp->import_host_memory != nullptr)
                       ? b.fp->import_host_memory
                       : (b.uni_ext != nullptr ? b.uni_ext->import_host_memory : nullptr);
  if (import_fn == nullptr) {
    return false;
  }
  mf_backend_memory_v1 mem = 0U;
  if (import_fn(b.instance, b.context, host_ptr, byte_count, &mem) != MF_BACKEND_SUCCESS ||
      mem == 0U) {
    return false;
  }
  void* mapped = nullptr;
  std::uint64_t bda = 0U;
  if (b.fp != nullptr && b.fp->get_memory_info != nullptr) {
    (void)b.fp->get_memory_info(b.instance, mem, &mapped, &bda);
  } else if (b.uni_ext != nullptr && b.uni_ext->get_memory_info != nullptr) {
    (void)b.uni_ext->get_memory_info(b.instance, mem, &mapped, &bda);
  }
  mf_vulkan_uni_mem_desc_v1 mdesc{};
  if (b.fast_queue != nullptr && mf_platform_vulkan_uni_query_mem_desc_v1 != nullptr) {
    (void)mf_platform_vulkan_uni_query_mem_desc_v1(b.instance, mem, &mdesc);
  }
  const auto base_addr = reinterpret_cast<std::uintptr_t>(host_ptr);
  {
    std::unique_lock<FastFutexMutex> launch_lock(state_->launch_mutex, std::defer_lock);
    if (State::tls_active_batch_state != state_.get()) {
      launch_lock.lock();
    }
    std::lock_guard<FastFutexMutex> map_lock(state_->buffer_map_mutex);
    state_->upsert_buffer_locked(VulkanExecutionRoute::State::MappedBuffer{
        mem, base_addr, byte_count, mdesc.vk_buffer, mdesc.base_offset, mdesc.requested_size,
        mdesc.bda != 0U ? mdesc.bda : bda});
  }
  out_handle = mem;
  out_device_address = bda;
  return true;
}

void VulkanExecutionRoute::unregister_host_buffer(std::uint64_t handle) noexcept {
  free_device_buffer(handle);
}

bool VulkanExecutionRoute::lookup_device_buffer(std::uint64_t handle, void*& out_ptr,
                                                std::uint64_t& out_byte_count) const noexcept {
  out_ptr = nullptr;
  out_byte_count = 0U;
  if (handle == 0U || !state_ || !state_->is_ready()) {
    return false;
  }
  std::lock_guard<FastFutexMutex> map_lock(state_->buffer_map_mutex);
  auto& hslot = state_->handle_cache[State::handle_cache_slot(handle)];
  if (hslot.handle == handle) {
    out_ptr = hslot.ptr;
    out_byte_count = hslot.byte_count;
    return true;
  }
  const auto hit = state_->addr_by_handle.find(handle);
  if (hit == state_->addr_by_handle.end()) {
    return false;
  }
  out_ptr = reinterpret_cast<void*>(hit->second.base_addr);
  out_byte_count = hit->second.byte_count;
  hslot = State::HandleCacheEntry{handle, out_ptr, out_byte_count};
  return true;
}

std::uint64_t VulkanExecutionRoute::buffer_map_epoch() const noexcept {
  return state_ ? state_->buffer_map_epoch.load(std::memory_order_acquire) : 0U;
}

bool VulkanExecutionRoute::lookup_device_buffers_batch(const std::uint64_t* handles,
                                                       std::size_t count, void** out_ptrs,
                                                       std::uint64_t* out_byte_counts,
                                                       std::uint64_t* out_epoch) const noexcept {
  if (out_epoch != nullptr) {
    *out_epoch = 0U;
  }
  if (!state_ || !state_->is_ready()) {
    return false;
  }
  if (count == 0U) {
    if (out_epoch != nullptr) {
      *out_epoch = state_->buffer_map_epoch.load(std::memory_order_acquire);
    }
    return true;
  }
  if (handles == nullptr || out_ptrs == nullptr || out_byte_counts == nullptr) {
    return false;
  }
  std::lock_guard<FastFutexMutex> map_lock(state_->buffer_map_mutex);
  for (std::size_t i = 0U; i < count; ++i) {
    const std::uint64_t h = handles[i];
    if (h == 0U) {
      out_ptrs[i] = nullptr;
      out_byte_counts[i] = 0U;
      continue;
    }
    auto& hslot = state_->handle_cache[State::handle_cache_slot(h)];
    if (__builtin_expect(hslot.handle == h, 1)) {
      out_ptrs[i] = hslot.ptr;
      out_byte_counts[i] = hslot.byte_count;
      continue;
    }
    const auto hit = state_->addr_by_handle.find(h);
    if (__builtin_expect(hit == state_->addr_by_handle.end(), 0)) {
      return false;
    }
    void* ptr = reinterpret_cast<void*>(hit->second.base_addr);
    const std::uint64_t bytes = hit->second.byte_count;
    hslot = State::HandleCacheEntry{h, ptr, bytes};
    out_ptrs[i] = ptr;
    out_byte_counts[i] = bytes;
  }
  if (out_epoch != nullptr) {
    *out_epoch = state_->buffer_map_epoch.load(std::memory_order_acquire);
  }
  return true;
}

const std::uint32_t* VulkanExecutionRoute::host_fence_ptr() const noexcept {
  if (!state_ || !state_->is_ready()) {
    return nullptr;
  }
  const auto& b = *state_->backend;
  if (b.fast_queue == nullptr || mf_platform_vulkan_uni_host_fence_ptr_v1 == nullptr) {
    return nullptr;
  }
  return mf_platform_vulkan_uni_host_fence_ptr_v1(b.fast_queue);
}

bool VulkanExecutionRoute::fast_ticket_timeline_u32(std::uint64_t ticket_handle,
                                                    std::uint32_t& out_tl32) noexcept {
  if ((ticket_handle & kFastTicketTag) == 0U) {
    return false;
  }
  out_tl32 = static_cast<std::uint32_t>(ticket_handle & ~kFastTicketTag);
  return true;
}

std::uint64_t VulkanExecutionRoute::direct_binding_count() const noexcept {
  return state_ ? state_->direct_bindings.load(std::memory_order_relaxed) : 0U;
}

std::uint64_t VulkanExecutionRoute::staged_copy_count() const noexcept {
  return state_ ? state_->staged_copies.load(std::memory_order_relaxed) : 0U;
}

bool VulkanExecutionRoute::State::submit_async_legacy_locked(
    VulkanKernelModule::State& state, const VulkanLaunchBuffer* buf_ptr, std::size_t buf_count,
    std::uint32_t element_count, std::uint32_t launch_flags, std::uint32_t grid_y,
    std::uint32_t grid_z, VulkanAsyncTicket& out_ticket, std::string& diagnostic) {
  auto& route_state = *this;
  const std::uint32_t groups_raw =
      element_count / kWorkgroupSizeX + (element_count % kWorkgroupSizeX != 0U ? 1U : 0U);
  const std::uint32_t gx = groups_raw == 0U ? 1U : groups_raw;
  if (grid_y == 0U || grid_z == 0U || gx > route_state.max_workgroup_count[0] ||
      grid_y > route_state.max_workgroup_count[1] || grid_z > route_state.max_workgroup_count[2]) {
    diagnostic = "vulkan async submit: dispatch grid exceeds device maxComputeWorkGroupCount";
    return false;
  }
  auto& b = *route_state.backend;
  const auto& refl = state.lowered.reflection;
  const auto& sources = refl.argument_sources;
  const auto& roles = refl.argument_roles;
  const std::uint32_t push_mask = state.push_mask;
  const std::uint32_t arg_count = state.argument_count;

  std::uint32_t ev_slot = 0U;
  mf_backend_event_v1 ev = 0U;
  if (!route_state.acquire_event_slot_locked(ev_slot, ev, diagnostic)) {
    return false;
  }

  alignas(16) std::array<std::uint8_t, kMaxBindingArguments * kPackedArgRecordSize> packed_args;
  std::array<std::int16_t, kMaxBindingArguments> touched_scalar_slots;
  std::uint32_t touched_scalar_count = 0U;
  std::uint32_t scalar_epoch = 0U;
  const std::uint32_t scalar_frame = ev_slot;
  std::uint64_t direct_inc = 0U;
  std::uint64_t staged_inc = 0U;

  for (std::uint32_t binding = 0U; binding < arg_count; ++binding) {
    const std::uint8_t source = sources[binding];
    if (source >= buf_count) {
      diagnostic = "vulkan async submit: binding source exceeds the launch arguments";
      return false;
    }
    const VulkanLaunchBuffer& view = buf_ptr[source];
    const std::size_t bytes = view.size_bytes;
    if (!bytes || !view.bytes || (roles[binding] == kBindingRoleWrite && !view.writable)) {
      diagnostic = "vulkan async submit: invalid buffer view";
      return false;
    }
    const auto view_addr = reinterpret_cast<std::uintptr_t>(view.bytes);
    if ((push_mask & (1U << binding)) != 0U) {
      const std::uint32_t expected_sz = refl.push_constant_sizes[binding];
      if (roles[binding] != kBindingRoleScalar || (expected_sz != 4U && expected_sz != 8U) ||
          bytes != expected_sz) {
        diagnostic = "vulkan async submit: push-constant scalar size mismatch";
        return false;
      }
      std::uint64_t val = 0U;
      std::memcpy(&val, view.bytes, expected_sz);
      pack_scalar_arg(packed_args.data() + binding * kPackedArgRecordSize, expected_sz, val);
      mf_backend_memory_v1 direct_handle = 0U;
      std::uint64_t direct_offset = 0U;
      if (route_state.find_direct_buffer_locked(view_addr, bytes, direct_handle, direct_offset)) {
        ++direct_inc;
      } else {
        ++staged_inc;
      }
      continue;
    }
    mf_backend_memory_v1 direct_handle = 0U;
    std::uint64_t direct_offset = 0U;
    if (route_state.find_direct_buffer_locked(view_addr, bytes, direct_handle, direct_offset)) {
      const std::uint32_t access = (roles[binding] == kBindingRoleWrite)
                                       ? MF_BACKEND_ARG_BUFFER_ACCESS_WO
                                       : MF_BACKEND_ARG_BUFFER_ACCESS_RO;
      pack_buffer_arg(packed_args.data() + binding * kPackedArgRecordSize, access, direct_handle,
                      direct_offset, static_cast<std::uint64_t>(bytes));
      ++direct_inc;
      continue;
    }
    if (roles[binding] != kBindingRoleWrite && bytes <= b.scalar_slot_stride &&
        b.scalar_arena != 0U && b.scalar_arena_mapped != nullptr) {
      if (scalar_epoch == 0U) {
        scalar_epoch = route_state.next_scalar_cache_epoch_locked();
      }
      bool copied = false;
      std::uint64_t slot_offset = route_state.stage_scalar_cached_locked(
          view.bytes, bytes, scalar_epoch, touched_scalar_slots, touched_scalar_count, copied);
      if (slot_offset == std::numeric_limits<std::uint64_t>::max()) {
        slot_offset =
            b.scalar_ring_base_offset +
            (static_cast<std::uint64_t>(scalar_frame) * kMaxBindingArguments + binding) *
                b.scalar_slot_stride;
        std::memcpy(b.scalar_arena_mapped + slot_offset, view.bytes, bytes);
        copied = true;
      }
      pack_buffer_arg(packed_args.data() + binding * kPackedArgRecordSize,
                      MF_BACKEND_ARG_BUFFER_ACCESS_RO, b.scalar_arena, slot_offset,
                      static_cast<std::uint64_t>(bytes));
      if (copied) {
        ++staged_inc;
      }
      continue;
    }
    diagnostic = "vulkan async submit: unregistered host buffer requires synchronous launch";
    return false;
  }

  mf_backend_launch_v1 real_launch{};
  real_launch.struct_size = static_cast<std::uint32_t>(sizeof(real_launch));
  real_launch.flags = launch_flags;
  real_launch.module = state.module_handle;
  real_launch.argument_bytes = packed_args.data();
  real_launch.argument_size = static_cast<std::uint64_t>(arg_count) * kPackedArgRecordSize;
  real_launch.grid[0] = gx;
  real_launch.grid[1] = grid_y;
  real_launch.grid[2] = grid_z;
  real_launch.block[0] = kWorkgroupSizeX;
  real_launch.block[1] = 1U;
  real_launch.block[2] = 1U;

  if (b.api->submit(b.instance, b.queue, &real_launch, ev) != MF_BACKEND_SUCCESS) {
    diagnostic = "vulkan async submit: backend submit failed";
    return false;
  }

  const std::uint64_t tl = route_state.timeline_value.load(std::memory_order_relaxed);
  route_state.timeline_value.store(tl + 1U, std::memory_order_relaxed);
  route_state.event_slots[ev_slot].timeline.store(tl, std::memory_order_release);
  if (touched_scalar_count > 0U) {
    route_state.commit_scalar_cache_slots_locked(touched_scalar_slots, touched_scalar_count, tl);
  }
  route_state.next_event_slot = (ev_slot + 1U) & (SharedBackendOwner::kEventRingSlots - 1U);
  route_state.submitted_timeline.store(tl, std::memory_order_release);
  if (direct_inc > 0U) {
    route_state.direct_bindings.store(
        route_state.direct_bindings.load(std::memory_order_relaxed) + direct_inc,
        std::memory_order_relaxed);
  }
  if (staged_inc > 0U) {
    route_state.staged_copies.store(
        route_state.staged_copies.load(std::memory_order_relaxed) + staged_inc,
        std::memory_order_relaxed);
  }
  out_ticket = VulkanAsyncTicket{ev, tl};
  return true;
}

template <bool HasPush, bool QueueLocked>
[[gnu::always_inline]] inline bool VulkanExecutionRoute::State::submit_async_fast_locked(
    VulkanKernelModule::State& state, const VulkanLaunchBuffer* buf_ptr, std::size_t buf_count,
    std::uint32_t element_count, std::uint32_t launch_flags, std::uint32_t grid_y,
    std::uint32_t grid_z, VulkanAsyncTicket& out_ticket, std::string& diagnostic) {
  auto& rs = *this;
  const std::uint32_t groups_raw =
      (element_count == 0U) ? 1U : ((element_count - 1U) / kWorkgroupSizeX + 1U);
  if (__builtin_expect(grid_y == 0U || grid_z == 0U ||
                           groups_raw > rs.max_workgroup_count[0] ||
                           grid_y > rs.max_workgroup_count[1] ||
                           grid_z > rs.max_workgroup_count[2],
                       0)) {
    diagnostic = "vulkan async submit: dispatch grid exceeds device maxComputeWorkGroupCount";
    return false;
  }
  const std::uint32_t arg_count = state.argument_count;
  if (__builtin_expect(state.max_source_index >= buf_count, 0)) {
    diagnostic = "vulkan async submit: binding source exceeds the launch arguments";
    return false;
  }
  auto& b = *rs.backend;
  const auto* sources = state.lowered.reflection.argument_sources.data();
  const bool identity_sources = state.identity_sources;
  const std::uint32_t write_mask = state.write_mask;
  const std::uint32_t push_mask = HasPush ? state.push_mask : 0U;

  std::array<mf_vulkan_uni_ssbo_binding_v1, kMaxBindingArguments> ssbo_bindings;
  std::array<mf_vulkan_uni_hazard_range_v1, kMaxBindingArguments> read_hazards;
  std::array<mf_vulkan_uni_hazard_range_v1, kMaxBindingArguments> write_hazards;
  alignas(8) std::array<std::uint8_t, 128U> push_buf;
  if constexpr (HasPush) {
    if (__builtin_expect(state.push_has_padding, 0)) {
      std::memset(push_buf.data(), 0, state.push_packed_bytes);
    }
  }
  std::uint32_t ssbo_count = 0U;
  std::uint32_t read_hazard_count = 0U;
  std::uint32_t write_hazard_count = 0U;
  std::array<std::int16_t, kMaxBindingArguments> touched_scalar_slots;
  std::uint32_t touched_scalar_count = 0U;
  std::uint32_t scalar_epoch = 0U;
  std::uint32_t scalar_frame = 0U;
  bool used_scalar_frame = false;
  std::uint64_t direct_inc = 0U;
  std::uint64_t staged_inc = 0U;

  const std::uintptr_t min_addr = rs.min_mapped_addr;
  const std::uintptr_t span_val = rs.mapped_span;
  const bool no_overlap = !rs.has_overlapping_ranges;
  const bool align_pow2 = rs.ssbo_offset_align_pow2;
  const std::uint64_t align_mask = rs.ssbo_offset_align_mask;
  const std::uint64_t align_val = rs.ssbo_offset_align;
  const auto* const cache_ptr = rs.direct_cache.data();
  const MappedBuffer* last_buf = nullptr;
  const bool barrier_all = (launch_flags & MF_BACKEND_LAUNCH_BARRIER_ALL) != 0U;

  for (std::uint32_t binding = 0U; binding < arg_count; ++binding) {
    const std::uint32_t src_idx = identity_sources ? binding : sources[binding];
    const VulkanLaunchBuffer& view = buf_ptr[src_idx];
    const std::size_t bytes = view.size_bytes;
    const std::uint32_t bind_bit = UINT32_C(1) << binding;
    const bool is_write = (write_mask & bind_bit) != 0U;
    if (__builtin_expect(!bytes || !view.bytes || (is_write && !view.writable), 0)) {
      diagnostic = "vulkan async submit: invalid buffer view";
      return false;
    }
    const auto view_addr = reinterpret_cast<std::uintptr_t>(view.bytes);
    if constexpr (HasPush) {
      if ((push_mask & bind_bit) != 0U) {
        const std::uint32_t expected_sz = state.push_sizes[binding];
        if (__builtin_expect(bytes != expected_sz, 0)) {
          diagnostic = "vulkan async submit: push-constant scalar size mismatch";
          return false;
        }
        std::uint8_t* dst = push_buf.data() + state.push_offsets[binding];
        if (expected_sz == 4U) {
          std::uint32_t v32;
          std::memcpy(&v32, view.bytes, 4U);
          std::memcpy(dst, &v32, 4U);
        } else {
          std::uint64_t v64;
          std::memcpy(&v64, view.bytes, 8U);
          std::memcpy(dst, &v64, 8U);
        }
        if (__builtin_expect(view_addr - min_addr >= span_val, 1)) {
          ++staged_inc;
        } else {
          std::uint64_t direct_offset = 0U;
          if (rs.find_direct_buffer_hoisted_locked(view_addr, bytes, min_addr, span_val,
                                                   no_overlap, align_pow2, align_mask, align_val,
                                                   cache_ptr, last_buf, direct_offset) != nullptr) {
            ++direct_inc;
          } else {
            ++staged_inc;
          }
        }
        continue;
      }
    }
    std::uint64_t direct_offset = 0U;
    const auto* hit = rs.find_direct_buffer_hoisted_locked(
        view_addr, bytes, min_addr, span_val, no_overlap, align_pow2, align_mask, align_val,
        cache_ptr, last_buf, direct_offset);
    if (__builtin_expect(hit != nullptr && hit->vk_buffer != 0U, 1)) {
      const std::uint64_t req_sz = hit->vk_requested_size;
      const std::uint64_t rem = req_sz - direct_offset;
      ssbo_bindings[ssbo_count++] =
          mf_vulkan_uni_ssbo_binding_v1{hit->vk_buffer, hit->vk_base_offset + direct_offset, rem};
      if (__builtin_expect(!barrier_all, 1)) {
        const std::uint64_t hsz =
            (direct_offset == 0U && static_cast<std::uint64_t>(bytes) >= req_sz)
                ? 0U
                : (static_cast<std::uint64_t>(bytes) < rem ? static_cast<std::uint64_t>(bytes)
                                                           : rem);
        if (is_write) {
          write_hazards[write_hazard_count++] =
              mf_vulkan_uni_hazard_range_v1{hit->handle, direct_offset, hsz};
        } else {
          append_coalesced_read_hazard(read_hazards.data(), read_hazard_count, hit->handle,
                                       direct_offset, hsz);
        }
      }
      ++direct_inc;
      continue;
    }
    if (is_write ||
        !rs.stage_unregistered_scalar_fast_locked(
            view, binding, barrier_all, ssbo_bindings.data(), ssbo_count, read_hazards.data(),
            read_hazard_count, scalar_epoch, scalar_frame, used_scalar_frame, touched_scalar_slots,
            touched_scalar_count, staged_inc, diagnostic)) {
      if (is_write) {
        diagnostic = "vulkan async submit: unregistered host buffer requires synchronous launch";
      }
      return false;
    }
  }

  mf_vulkan_uni_fast_dispatch_v1 fast_disp{};
  fast_disp.ssbo_bindings = ssbo_bindings.data();
  fast_disp.ssbo_count = ssbo_count;
  fast_disp.push_bytes = HasPush ? push_buf.data() : nullptr;
  fast_disp.push_size = HasPush ? state.push_packed_bytes : 0U;
  fast_disp.read_hazards = read_hazards.data();
  fast_disp.read_hazard_count = read_hazard_count;
  fast_disp.write_hazards = write_hazards.data();
  fast_disp.write_hazard_count = write_hazard_count;
  fast_disp.grid[0] = groups_raw;
  fast_disp.grid[1] = grid_y;
  fast_disp.grid[2] = grid_z;
  fast_disp.flags = launch_flags;

  std::uint64_t gpu_tl = 0U;
  const mf_backend_status_v1 sub_st =
      QueueLocked
          ? mf_platform_vulkan_uni_submit_fast_locked_v1(b.fast_queue, state.fast_pipeline,
                                                         &fast_disp, &gpu_tl)
          : mf_platform_vulkan_uni_submit_fast_v1(b.fast_queue, state.fast_pipeline, &fast_disp,
                                                  &gpu_tl);
  if (__builtin_expect(sub_st != MF_BACKEND_SUCCESS, 0)) {
    diagnostic = "vulkan async submit: backend submit failed";
    return false;
  }
  if (__builtin_expect(touched_scalar_count > 0U, 0)) {
    rs.commit_scalar_cache_slots_locked(touched_scalar_slots, touched_scalar_count, 0U, gpu_tl);
  }
  if (__builtin_expect(used_scalar_frame, 0)) {
    rs.scalar_frame_gpu_tl[scalar_frame] = gpu_tl;
    rs.next_scalar_frame = (scalar_frame + 1U) & (SharedBackendOwner::kScalarRingFrames - 1U);
  }
  if constexpr (QueueLocked) {
    rs.batch_last_gpu_tl = gpu_tl;
    rs.batch_direct_inc += direct_inc;
    rs.batch_staged_inc += staged_inc;
  } else {
    if (__builtin_expect(gpu_tl != rs.last_submitted_gpu_tl, 0)) {
      rs.last_submitted_gpu_tl = gpu_tl;
      rs.submitted_gpu_timeline.store(gpu_tl, std::memory_order_release);
    }
    if (direct_inc > 0U) {
      rs.direct_bindings.store(rs.direct_bindings.load(std::memory_order_relaxed) + direct_inc,
                               std::memory_order_relaxed);
    }
    if (staged_inc > 0U) {
      rs.staged_copies.store(rs.staged_copies.load(std::memory_order_relaxed) + staged_inc,
                             std::memory_order_relaxed);
    }
  }
  out_ticket = VulkanAsyncTicket{kFastTicketTag | gpu_tl, gpu_tl};
  return true;
}

bool VulkanExecutionRoute::submit_async(VulkanKernelModule& module,
                                        std::span<const VulkanLaunchBuffer> buffers,
                                        std::uint32_t element_count, std::uint32_t launch_flags,
                                        VulkanAsyncTicket& out_ticket, std::string& diagnostic,
                                        std::uint32_t grid_y, std::uint32_t grid_z) {
  out_ticket = {};
  if (__builtin_expect(!state_ || !state_->is_ready(), 0)) {
    diagnostic = "vulkan async submit: execution route is not ready";
    return false;
  }
  VulkanKernelModule::State& state = *module.state();
  if (__builtin_expect(state.module_handle == 0U || buffers.size() < state.argument_count, 0)) {
    diagnostic = "vulkan async submit: module is not dispatchable";
    return false;
  }
  if (__builtin_expect(state.generation != state_->generation || state.backend != state_->backend,
                       0)) {
    diagnostic = "vulkan async submit: module belongs to another execution owner";
    return false;
  }

  if (__builtin_expect(State::tls_last_route_raw != state_.get(), 0)) {
    State::tls_last_route_state = state_;
    State::tls_last_route_raw = state_.get();
  }

  auto& b = *state_->backend;
  if (__builtin_expect(State::tls_active_batch_state == state_.get(), 0)) {
    if (__builtin_expect(b.fast_queue != nullptr && state.fast_pipeline != nullptr &&
                             state_->queue_batch_locked,
                         1)) {
      if (state.push_mask == 0U) {
        return state_->submit_async_fast_locked<false, true>(state, buffers.data(), buffers.size(),
                                                             element_count, launch_flags, grid_y,
                                                             grid_z, out_ticket, diagnostic);
      }
      return state_->submit_async_fast_locked<true, true>(state, buffers.data(), buffers.size(),
                                                          element_count, launch_flags, grid_y,
                                                          grid_z, out_ticket, diagnostic);
    }
    VulkanExecutionRoute::State::QueueBatchTempUnlock temp_unlock(state_.get());
    if (b.fast_queue != nullptr && state.fast_pipeline != nullptr) {
      if (state.push_mask == 0U) {
        return state_->submit_async_fast_locked<false, false>(state, buffers.data(), buffers.size(),
                                                              element_count, launch_flags, grid_y,
                                                              grid_z, out_ticket, diagnostic);
      }
      return state_->submit_async_fast_locked<true, false>(state, buffers.data(), buffers.size(),
                                                           element_count, launch_flags, grid_y,
                                                           grid_z, out_ticket, diagnostic);
    }
    return state_->submit_async_legacy_locked(state, buffers.data(), buffers.size(), element_count,
                                              launch_flags, grid_y, grid_z, out_ticket, diagnostic);
  }

  std::lock_guard<FastFutexMutex> launch_lock(state_->launch_mutex);
  if (__builtin_expect(b.fast_queue != nullptr && state.fast_pipeline != nullptr, 1)) {
    if (state.push_mask == 0U) {
      return state_->submit_async_fast_locked<false, false>(state, buffers.data(), buffers.size(),
                                                            element_count, launch_flags, grid_y,
                                                            grid_z, out_ticket, diagnostic);
    }
    return state_->submit_async_fast_locked<true, false>(state, buffers.data(), buffers.size(),
                                                         element_count, launch_flags, grid_y,
                                                         grid_z, out_ticket, diagnostic);
  }
  return state_->submit_async_legacy_locked(state, buffers.data(), buffers.size(), element_count,
                                            launch_flags, grid_y, grid_z, out_ticket, diagnostic);
}

bool VulkanExecutionRoute::prepare_fast_dispatch(VulkanKernelModule& module,
                                                 std::span<const VulkanLaunchBuffer> buffers,
                                                 std::uint32_t element_count,
                                                 std::uint32_t launch_flags,
                                                 VulkanPreparedFastDispatch& out_prepared,
                                                 std::uint32_t grid_y,
                                                 std::uint32_t grid_z) noexcept {
  static_assert(sizeof(VulkanPreparedFastDispatch::SsboBinding) ==
                sizeof(mf_vulkan_uni_ssbo_binding_v1));
  static_assert(alignof(VulkanPreparedFastDispatch::SsboBinding) ==
                alignof(mf_vulkan_uni_ssbo_binding_v1));
  static_assert(offsetof(VulkanPreparedFastDispatch::SsboBinding, vk_buffer) ==
                offsetof(mf_vulkan_uni_ssbo_binding_v1, vk_buffer));
  static_assert(offsetof(VulkanPreparedFastDispatch::SsboBinding, offset) ==
                offsetof(mf_vulkan_uni_ssbo_binding_v1, offset));
  static_assert(offsetof(VulkanPreparedFastDispatch::SsboBinding, range) ==
                offsetof(mf_vulkan_uni_ssbo_binding_v1, range));
  static_assert(sizeof(VulkanPreparedFastDispatch::HazardRange) ==
                sizeof(mf_vulkan_uni_hazard_range_v1));
  static_assert(alignof(VulkanPreparedFastDispatch::HazardRange) ==
                alignof(mf_vulkan_uni_hazard_range_v1));
  static_assert(offsetof(VulkanPreparedFastDispatch::HazardRange, handle) ==
                offsetof(mf_vulkan_uni_hazard_range_v1, handle));
  static_assert(offsetof(VulkanPreparedFastDispatch::HazardRange, offset) ==
                offsetof(mf_vulkan_uni_hazard_range_v1, offset));
  static_assert(offsetof(VulkanPreparedFastDispatch::HazardRange, size) ==
                offsetof(mf_vulkan_uni_hazard_range_v1, size));
  static_assert(VulkanPreparedFastDispatch::kMaxBindings == kMaxBindingArguments);

  out_prepared.valid = false;
  if (!state_ || !state_->is_ready()) {
    return false;
  }
  VulkanKernelModule::State& state = *module.state();
  auto& b = *state_->backend;
  if (state.module_handle == 0U || b.fast_queue == nullptr || state.fast_pipeline == nullptr ||
      state.generation != state_->generation || state.backend != state_->backend ||
      buffers.size() < state.argument_count || state.max_source_index >= buffers.size()) {
    return false;
  }
  const std::uint32_t groups_raw =
      (element_count == 0U) ? 1U : ((element_count - 1U) / kWorkgroupSizeX + 1U);
  if (grid_y == 0U || grid_z == 0U || groups_raw > state_->max_workgroup_count[0] ||
      grid_y > state_->max_workgroup_count[1] || grid_z > state_->max_workgroup_count[2]) {
    return false;
  }

  std::unique_lock<FastFutexMutex> launch_lock(state_->launch_mutex, std::defer_lock);
  if (State::tls_active_batch_state != state_.get()) {
    launch_lock.lock();
  }

  auto& rs = *state_;
  const std::uint32_t arg_count = state.argument_count;
  const auto* sources = state.lowered.reflection.argument_sources.data();
  const bool identity_sources = state.identity_sources;
  const std::uint32_t write_mask = state.write_mask;
  const std::uint32_t push_mask = state.push_mask;
  const bool barrier_all = (launch_flags & MF_BACKEND_LAUNCH_BARRIER_ALL) != 0U;

  if (push_mask != 0U && state.push_has_padding) {
    std::memset(out_prepared.push_buf.data(), 0, state.push_packed_bytes);
  }
  std::uint32_t ssbo_count = 0U;
  std::uint32_t read_hazard_count = 0U;
  std::uint32_t write_hazard_count = 0U;
  std::uint64_t direct_inc = 0U;
  std::uint64_t staged_inc = 0U;

  auto* read_haz_ptr =
      reinterpret_cast<mf_vulkan_uni_hazard_range_v1*>(out_prepared.read_hazards.data());

  const std::uintptr_t min_addr = rs.min_mapped_addr;
  const std::uintptr_t span_val = rs.mapped_span;
  const bool no_overlap = !rs.has_overlapping_ranges;
  const bool align_pow2 = rs.ssbo_offset_align_pow2;
  const std::uint64_t align_mask = rs.ssbo_offset_align_mask;
  const std::uint64_t align_val = rs.ssbo_offset_align;
  const auto* const cache_ptr = rs.direct_cache.data();
  const State::MappedBuffer* last_buf = nullptr;

  for (std::uint32_t binding = 0U; binding < arg_count; ++binding) {
    const std::uint32_t src_idx = identity_sources ? binding : sources[binding];
    const VulkanLaunchBuffer& view = buffers[src_idx];
    const std::size_t bytes = view.size_bytes;
    const std::uint32_t bind_bit = UINT32_C(1) << binding;
    const bool is_write = (write_mask & bind_bit) != 0U;
    if (!bytes || !view.bytes || (is_write && !view.writable)) {
      return false;
    }
    const auto view_addr = reinterpret_cast<std::uintptr_t>(view.bytes);
    if ((push_mask & bind_bit) != 0U) {
      const std::uint32_t expected_sz = state.push_sizes[binding];
      if (bytes != expected_sz) {
        return false;
      }
      std::uint8_t* dst = out_prepared.push_buf.data() + state.push_offsets[binding];
      if (expected_sz == 4U) {
        std::uint32_t v32;
        std::memcpy(&v32, view.bytes, 4U);
        std::memcpy(dst, &v32, 4U);
      } else {
        std::uint64_t v64;
        std::memcpy(&v64, view.bytes, 8U);
        std::memcpy(dst, &v64, 8U);
      }
      if (view_addr - min_addr >= span_val) {
        ++staged_inc;
      } else {
        std::uint64_t direct_offset = 0U;
        if (rs.find_direct_buffer_hoisted_locked(view_addr, bytes, min_addr, span_val, no_overlap,
                                                 align_pow2, align_mask, align_val, cache_ptr,
                                                 last_buf, direct_offset) != nullptr) {
          ++direct_inc;
        } else {
          ++staged_inc;
        }
      }
      continue;
    }
    std::uint64_t direct_offset = 0U;
    const auto* hit = rs.find_direct_buffer_hoisted_locked(
        view_addr, bytes, min_addr, span_val, no_overlap, align_pow2, align_mask, align_val,
        cache_ptr, last_buf, direct_offset);
    if (hit == nullptr || hit->vk_buffer == 0U) {
      return false;
    }
    const std::uint64_t req_sz = hit->vk_requested_size;
    const std::uint64_t rem = req_sz - direct_offset;
    out_prepared.ssbo_bindings[ssbo_count++] = VulkanPreparedFastDispatch::SsboBinding{
        hit->vk_buffer, hit->vk_base_offset + direct_offset, rem};
    if (!barrier_all) {
      const std::uint64_t hsz =
          (direct_offset == 0U && static_cast<std::uint64_t>(bytes) >= req_sz)
              ? 0U
              : (static_cast<std::uint64_t>(bytes) < rem ? static_cast<std::uint64_t>(bytes) : rem);
      if (is_write) {
        out_prepared.write_hazards[write_hazard_count++] =
            VulkanPreparedFastDispatch::HazardRange{hit->handle, direct_offset, hsz};
      } else {
        append_coalesced_read_hazard(read_haz_ptr, read_hazard_count, hit->handle, direct_offset,
                                     hsz);
      }
    }
    ++direct_inc;
  }

  out_prepared.fast_pipeline = state.fast_pipeline;
  out_prepared.buffer_map_epoch = rs.buffer_map_epoch.load(std::memory_order_acquire);
  out_prepared.direct_inc = direct_inc;
  out_prepared.staged_inc = staged_inc;
  out_prepared.ssbo_count = ssbo_count;
  out_prepared.read_hazard_count = read_hazard_count;
  out_prepared.write_hazard_count = write_hazard_count;
  out_prepared.push_size = (push_mask != 0U) ? state.push_packed_bytes : 0U;
  out_prepared.grid[0] = groups_raw;
  out_prepared.grid[1] = grid_y;
  out_prepared.grid[2] = grid_z;
  out_prepared.flags = launch_flags;
  out_prepared.valid = true;
  return true;
}

bool VulkanExecutionRoute::submit_prepared_async(const VulkanPreparedFastDispatch& prepared,
                                                 VulkanAsyncTicket& out_ticket,
                                                 bool flush_now) noexcept {
  out_ticket = {};
  if (__builtin_expect(!prepared.valid || prepared.fast_pipeline == nullptr || !state_ ||
                           !state_->is_ready(),
                       0)) {
    return false;
  }
  auto& rs = *state_;
  auto& b = *rs.backend;
  if (__builtin_expect(b.fast_queue == nullptr, 0)) {
    return false;
  }
  if (__builtin_expect(State::tls_last_route_raw != state_.get(), 0)) {
    State::tls_last_route_state = state_;
    State::tls_last_route_raw = state_.get();
  }

  mf_vulkan_uni_fast_dispatch_v1 fast_disp{};
  fast_disp.ssbo_bindings =
      reinterpret_cast<const mf_vulkan_uni_ssbo_binding_v1*>(prepared.ssbo_bindings.data());
  fast_disp.ssbo_count = prepared.ssbo_count;
  fast_disp.push_bytes = (prepared.push_size > 0U) ? prepared.push_buf.data() : nullptr;
  fast_disp.push_size = prepared.push_size;
  fast_disp.read_hazards =
      reinterpret_cast<const mf_vulkan_uni_hazard_range_v1*>(prepared.read_hazards.data());
  fast_disp.read_hazard_count = prepared.read_hazard_count;
  fast_disp.write_hazards =
      reinterpret_cast<const mf_vulkan_uni_hazard_range_v1*>(prepared.write_hazards.data());
  fast_disp.write_hazard_count = prepared.write_hazard_count;
  fast_disp.grid[0] = prepared.grid[0];
  fast_disp.grid[1] = prepared.grid[1];
  fast_disp.grid[2] = prepared.grid[2];
  fast_disp.flags = prepared.flags;

  std::uint64_t gpu_tl = 0U;
  if (__builtin_expect(!flush_now && State::tls_active_batch_state == state_.get(), 1)) {
    if (__builtin_expect(rs.buffer_map_epoch.load(std::memory_order_relaxed) !=
                             prepared.buffer_map_epoch,
                         0)) {
      return false;
    }
    if (__builtin_expect(rs.queue_batch_locked, 1)) {
      if (__builtin_expect(mf_platform_vulkan_uni_submit_fast_locked_v1(
                               b.fast_queue, prepared.fast_pipeline, &fast_disp, &gpu_tl) !=
                               MF_BACKEND_SUCCESS,
                           0)) {
        return false;
      }
      rs.batch_last_gpu_tl = gpu_tl;
      rs.batch_direct_inc += prepared.direct_inc;
      rs.batch_staged_inc += prepared.staged_inc;
      out_ticket = VulkanAsyncTicket{kFastTicketTag | gpu_tl, gpu_tl};
      return true;
    }
    if (__builtin_expect(mf_platform_vulkan_uni_submit_fast_v1(
                             b.fast_queue, prepared.fast_pipeline, &fast_disp, &gpu_tl) !=
                             MF_BACKEND_SUCCESS,
                         0)) {
      return false;
    }
    if (__builtin_expect(gpu_tl != rs.last_submitted_gpu_tl, 0)) {
      rs.last_submitted_gpu_tl = gpu_tl;
      rs.submitted_gpu_timeline.store(gpu_tl, std::memory_order_release);
    }
    if (prepared.direct_inc > 0U) {
      rs.direct_bindings.store(rs.direct_bindings.load(std::memory_order_relaxed) +
                                   prepared.direct_inc,
                               std::memory_order_relaxed);
    }
    if (prepared.staged_inc > 0U) {
      rs.staged_copies.store(rs.staged_copies.load(std::memory_order_relaxed) +
                                 prepared.staged_inc,
                             std::memory_order_relaxed);
    }
    out_ticket = VulkanAsyncTicket{kFastTicketTag | gpu_tl, gpu_tl};
    return true;
  }

  std::unique_lock<FastFutexMutex> launch_lock(rs.launch_mutex, std::defer_lock);
  if (State::tls_active_batch_state != state_.get()) {
    launch_lock.lock();
  }
  VulkanExecutionRoute::State::QueueBatchTempUnlock temp_unlock(
      State::tls_active_batch_state == state_.get() ? state_.get() : nullptr);
  if (__builtin_expect(rs.buffer_map_epoch.load(std::memory_order_relaxed) !=
                           prepared.buffer_map_epoch,
                       0)) {
    return false;
  }
  mf_backend_status_v1 sub_st = MF_BACKEND_INTERNAL_ERROR;
  if (flush_now && mf_platform_vulkan_uni_submit_fast_and_flush_v1 != nullptr) {
    sub_st = mf_platform_vulkan_uni_submit_fast_and_flush_v1(b.fast_queue, prepared.fast_pipeline,
                                                             &fast_disp, &gpu_tl);
  } else {
    sub_st = mf_platform_vulkan_uni_submit_fast_v1(b.fast_queue, prepared.fast_pipeline, &fast_disp,
                                                   &gpu_tl);
    if (sub_st == MF_BACKEND_SUCCESS && flush_now &&
        mf_platform_vulkan_uni_flush_resolved_queue_v1 != nullptr) {
      sub_st = mf_platform_vulkan_uni_flush_resolved_queue_v1(b.fast_queue);
    }
  }
  if (__builtin_expect(sub_st != MF_BACKEND_SUCCESS, 0)) {
    return false;
  }
  if (__builtin_expect(gpu_tl != rs.last_submitted_gpu_tl, 0)) {
    rs.last_submitted_gpu_tl = gpu_tl;
    rs.submitted_gpu_timeline.store(gpu_tl, std::memory_order_release);
  }
  if (prepared.direct_inc > 0U) {
    rs.direct_bindings.store(rs.direct_bindings.load(std::memory_order_relaxed) +
                                 prepared.direct_inc,
                             std::memory_order_relaxed);
  }
  if (prepared.staged_inc > 0U) {
    rs.staged_copies.store(rs.staged_copies.load(std::memory_order_relaxed) +
                               prepared.staged_inc,
                           std::memory_order_relaxed);
  }
  out_ticket = VulkanAsyncTicket{kFastTicketTag | gpu_tl, gpu_tl};
  return true;
}

void VulkanExecutionRoute::poll_and_preopen_next_slot() noexcept {
  if (__builtin_expect(!state_ || !state_->is_ready(), 0)) {
    return;
  }
  auto& b = *state_->backend;
  if (__builtin_expect(
          b.fast_queue != nullptr && mf_platform_vulkan_uni_preopen_next_slot_v1 != nullptr, 1)) {
    mf_platform_vulkan_uni_preopen_next_slot_v1(b.fast_queue);
  }
}

void VulkanExecutionRoute::begin_submit_batch() noexcept {
  if (!state_ || !state_->is_ready()) {
    return;
  }
  if (State::tls_active_batch_state == state_.get()) {
    ++state_->batch_depth;
    return;
  }
  state_->launch_mutex.lock();
  auto& b = *state_->backend;
  if (b.fast_queue != nullptr && mf_platform_vulkan_uni_begin_batch_fast_v1 != nullptr &&
      mf_platform_vulkan_uni_submit_fast_locked_v1 != nullptr &&
      mf_platform_vulkan_uni_end_batch_fast_v1 != nullptr) {
    mf_platform_vulkan_uni_begin_batch_fast_v1(b.fast_queue);
    state_->queue_batch_locked = true;
  } else {
    state_->queue_batch_locked = false;
  }
  state_->batch_depth = 1U;
  state_->batch_direct_inc = 0U;
  state_->batch_staged_inc = 0U;
  state_->batch_last_gpu_tl = 0U;
  State::tls_active_batch_state = state_.get();
}

void VulkanExecutionRoute::end_submit_batch() noexcept {
  if (!state_ || State::tls_active_batch_state != state_.get()) {
    return;
  }
  if (state_->batch_depth > 1U) {
    --state_->batch_depth;
    return;
  }
  auto& rs = *state_;
  if (rs.batch_last_gpu_tl != 0U && rs.batch_last_gpu_tl != rs.last_submitted_gpu_tl) {
    rs.last_submitted_gpu_tl = rs.batch_last_gpu_tl;
    rs.submitted_gpu_timeline.store(rs.batch_last_gpu_tl, std::memory_order_release);
  }
  if (rs.batch_direct_inc > 0U) {
    rs.direct_bindings.store(rs.direct_bindings.load(std::memory_order_relaxed) + rs.batch_direct_inc,
                             std::memory_order_relaxed);
  }
  if (rs.batch_staged_inc > 0U) {
    rs.staged_copies.store(rs.staged_copies.load(std::memory_order_relaxed) + rs.batch_staged_inc,
                           std::memory_order_relaxed);
  }
  rs.batch_direct_inc = 0U;
  rs.batch_staged_inc = 0U;
  rs.batch_last_gpu_tl = 0U;
  rs.batch_depth = 0U;
  State::tls_active_batch_state = nullptr;
  if (rs.queue_batch_locked) {
    mf_platform_vulkan_uni_end_batch_fast_v1(rs.backend->fast_queue);
    rs.queue_batch_locked = false;
  }
  rs.launch_mutex.unlock();
}

bool VulkanExecutionRoute::submit_async_batch(std::span<const VulkanBatchDispatch> dispatches,
                                              std::span<VulkanAsyncTicket> out_tickets,
                                              std::string& diagnostic) {
  if (dispatches.empty()) {
    return true;
  }
  if (__builtin_expect(out_tickets.size() < dispatches.size(), 0)) {
    diagnostic = "vulkan async batch submit: out_tickets smaller than dispatches";
    return false;
  }
  if (__builtin_expect(!state_ || !state_->is_ready(), 0)) {
    diagnostic = "vulkan async batch submit: execution route is not ready";
    return false;
  }
  auto& rs = *state_;
  auto& b = *rs.backend;
  if (__builtin_expect(b.fast_queue == nullptr ||
                           mf_platform_vulkan_uni_submit_batch_fast_v1 == nullptr ||
                           State::tls_active_batch_state == state_.get(),
                       0)) {
    for (std::size_t i = 0U; i < dispatches.size(); ++i) {
      if (dispatches[i].module == nullptr ||
          !submit_async(*dispatches[i].module, dispatches[i].buffers, dispatches[i].element_count,
                        dispatches[i].launch_flags, out_tickets[i], diagnostic,
                        dispatches[i].grid_y, dispatches[i].grid_z)) {
        return false;
      }
    }
    return true;
  }

  constexpr std::size_t kChunk = 32U;
  std::array<std::array<mf_vulkan_uni_ssbo_binding_v1, kMaxBindingArguments>, kChunk> ssbo_arr;
  std::array<std::array<mf_vulkan_uni_hazard_range_v1, kMaxBindingArguments>, kChunk> r_haz_arr;
  std::array<std::array<mf_vulkan_uni_hazard_range_v1, kMaxBindingArguments>, kChunk> w_haz_arr;
  alignas(8) std::array<std::array<std::uint8_t, 128U>, kChunk> push_arr;
  std::array<mf_vulkan_uni_fast_batch_item_v1, kChunk> batch_items;
  std::array<std::uint64_t, kChunk> batch_tls;

  std::lock_guard<FastFutexMutex> launch_lock(rs.launch_mutex);
  const std::uintptr_t min_addr = rs.min_mapped_addr;
  const std::uintptr_t span_val = rs.mapped_span;
  const bool no_overlap = !rs.has_overlapping_ranges;
  const bool align_pow2 = rs.ssbo_offset_align_pow2;
  const std::uint64_t align_mask = rs.ssbo_offset_align_mask;
  const std::uint64_t align_val = rs.ssbo_offset_align;
  const auto* const cache_ptr = rs.direct_cache.data();
  const State::MappedBuffer* last_buf = nullptr;
  std::uint64_t total_direct_inc = 0U;
  std::uint64_t total_staged_inc = 0U;
  std::uint64_t last_gpu_tl = rs.last_submitted_gpu_tl;

  std::size_t idx = 0U;
  while (idx < dispatches.size()) {
    std::size_t chunk_n = 0U;
    const std::size_t chunk_start = idx;
    bool hit_slow = false;

    while (idx < dispatches.size() && chunk_n < kChunk) {
      const VulkanBatchDispatch& req = dispatches[idx];
      if (__builtin_expect(req.module == nullptr, 0)) {
        diagnostic = "vulkan async batch submit: null module";
        return false;
      }
      VulkanKernelModule::State& mstate = *req.module->state();
      if (__builtin_expect(mstate.module_handle == 0U || req.buffers.size() < mstate.argument_count,
                           0)) {
        diagnostic = "vulkan async batch submit: module is not dispatchable";
        return false;
      }
      if (__builtin_expect(mstate.generation != rs.generation || mstate.backend != rs.backend, 0)) {
        diagnostic = "vulkan async batch submit: module belongs to another execution owner";
        return false;
      }
      if (__builtin_expect(mstate.fast_pipeline == nullptr, 0)) {
        hit_slow = true;
        break;
      }
      const std::uint32_t arg_count = mstate.argument_count;
      if (__builtin_expect(mstate.max_source_index >= req.buffers.size(), 0)) {
        diagnostic = "vulkan async batch submit: binding source exceeds launch arguments";
        return false;
      }

      const VulkanLaunchBuffer* buf_ptr = req.buffers.data();
      const auto* sources = mstate.lowered.reflection.argument_sources.data();
      const bool identity_sources = mstate.identity_sources;
      const std::uint32_t write_mask = mstate.write_mask;
      const std::uint32_t push_mask = mstate.push_mask;
      const bool has_push = (push_mask != 0U);
      const bool barrier_all = (req.launch_flags & MF_BACKEND_LAUNCH_BARRIER_ALL) != 0U;

      auto* ssbos = ssbo_arr[chunk_n].data();
      auto* rhaz = r_haz_arr[chunk_n].data();
      auto* whaz = w_haz_arr[chunk_n].data();
      auto* pbuf = push_arr[chunk_n].data();
      if (has_push && __builtin_expect(mstate.push_has_padding, 0)) {
        std::memset(pbuf, 0, mstate.push_packed_bytes);
      }

      std::uint32_t ssbo_count = 0U;
      std::uint32_t rh_count = 0U;
      std::uint32_t wh_count = 0U;
      std::uint64_t item_direct = 0U;
      std::uint64_t item_staged = 0U;
      bool needs_scalar_staging = false;

      for (std::uint32_t binding = 0U; binding < arg_count; ++binding) {
        const std::uint32_t src_idx = identity_sources ? binding : sources[binding];
        const VulkanLaunchBuffer& view = buf_ptr[src_idx];
        const std::size_t bytes = view.size_bytes;
        const std::uint32_t bind_bit = UINT32_C(1) << binding;
        const bool is_write = (write_mask & bind_bit) != 0U;
        if (__builtin_expect(!bytes || !view.bytes || (is_write && !view.writable), 0)) {
          diagnostic = "vulkan async batch submit: invalid buffer view";
          return false;
        }
        const auto view_addr = reinterpret_cast<std::uintptr_t>(view.bytes);
        if (has_push && (push_mask & bind_bit) != 0U) {
          const std::uint32_t expected_sz = mstate.push_sizes[binding];
          if (__builtin_expect(bytes != expected_sz, 0)) {
            diagnostic = "vulkan async batch submit: push-constant scalar size mismatch";
            return false;
          }
          std::uint8_t* dst = pbuf + mstate.push_offsets[binding];
          if (expected_sz == 4U) {
            std::uint32_t v32;
            std::memcpy(&v32, view.bytes, 4U);
            std::memcpy(dst, &v32, 4U);
          } else {
            std::uint64_t v64;
            std::memcpy(&v64, view.bytes, 8U);
            std::memcpy(dst, &v64, 8U);
          }
          if (__builtin_expect(view_addr - min_addr >= span_val, 1)) {
            ++item_staged;
          } else {
            std::uint64_t direct_offset = 0U;
            if (rs.find_direct_buffer_hoisted_locked(view_addr, bytes, min_addr, span_val,
                                                     no_overlap, align_pow2, align_mask, align_val,
                                                     cache_ptr, last_buf, direct_offset) !=
                nullptr) {
              ++item_direct;
            } else {
              ++item_staged;
            }
          }
          continue;
        }
        std::uint64_t direct_offset = 0U;
        const auto* hit = rs.find_direct_buffer_hoisted_locked(
            view_addr, bytes, min_addr, span_val, no_overlap, align_pow2, align_mask, align_val,
            cache_ptr, last_buf, direct_offset);
        if (__builtin_expect(hit != nullptr && hit->vk_buffer != 0U, 1)) {
          const std::uint64_t req_sz = hit->vk_requested_size;
          const std::uint64_t rem = req_sz - direct_offset;
          ssbos[ssbo_count++] =
              mf_vulkan_uni_ssbo_binding_v1{hit->vk_buffer, hit->vk_base_offset + direct_offset, rem};
          if (__builtin_expect(!barrier_all, 1)) {
            const std::uint64_t hsz =
                (direct_offset == 0U && static_cast<std::uint64_t>(bytes) >= req_sz)
                    ? 0U
                    : (static_cast<std::uint64_t>(bytes) < rem ? static_cast<std::uint64_t>(bytes)
                                                               : rem);
            if (is_write) {
              whaz[wh_count++] = mf_vulkan_uni_hazard_range_v1{hit->handle, direct_offset, hsz};
            } else {
              append_coalesced_read_hazard(rhaz, rh_count, hit->handle, direct_offset, hsz);
            }
          }
          ++item_direct;
          continue;
        }
        needs_scalar_staging = true;
        break;
      }

      if (__builtin_expect(needs_scalar_staging, 0)) {
        hit_slow = true;
        break;
      }

      const std::uint32_t gx =
          (req.element_count == 0U) ? 1U : ((req.element_count - 1U) / kWorkgroupSizeX + 1U);
      if (__builtin_expect(req.grid_y == 0U || req.grid_z == 0U ||
                               gx > rs.max_workgroup_count[0] ||
                               req.grid_y > rs.max_workgroup_count[1] ||
                               req.grid_z > rs.max_workgroup_count[2],
                           0)) {
        diagnostic = "vulkan async batch submit: dispatch grid exceeds device maxComputeWorkGroupCount";
        return false;
      }
      mf_vulkan_uni_fast_batch_item_v1& item = batch_items[chunk_n];
      item.resolved_pipeline = mstate.fast_pipeline;
      item.dispatch.ssbo_bindings = ssbos;
      item.dispatch.ssbo_count = ssbo_count;
      item.dispatch.push_bytes = has_push ? pbuf : nullptr;
      item.dispatch.push_size = has_push ? mstate.push_packed_bytes : 0U;
      item.dispatch.read_hazards = rhaz;
      item.dispatch.read_hazard_count = rh_count;
      item.dispatch.write_hazards = whaz;
      item.dispatch.write_hazard_count = wh_count;
      item.dispatch.grid[0] = gx;
      item.dispatch.grid[1] = req.grid_y;
      item.dispatch.grid[2] = req.grid_z;
      item.dispatch.flags = req.launch_flags;

      total_direct_inc += item_direct;
      total_staged_inc += item_staged;
      ++chunk_n;
      ++idx;
    }

    if (chunk_n > 0U) {
      if (__builtin_expect(mf_platform_vulkan_uni_submit_batch_fast_v1(
                               b.fast_queue, batch_items.data(),
                               static_cast<std::uint32_t>(chunk_n), batch_tls.data()) !=
                               MF_BACKEND_SUCCESS,
                           0)) {
        diagnostic = "vulkan async batch submit: backend batch submit failed";
        return false;
      }
      for (std::size_t j = 0U; j < chunk_n; ++j) {
        const std::uint64_t tl = batch_tls[j];
        out_tickets[chunk_start + j] = VulkanAsyncTicket{kFastTicketTag | tl, tl};
        last_gpu_tl = tl;
      }
    }

    if (__builtin_expect(hit_slow, 0)) {
      const VulkanBatchDispatch& req = dispatches[idx];
      VulkanKernelModule::State& mstate = *req.module->state();
      bool ok = false;
      if (mstate.fast_pipeline != nullptr) {
        ok = (mstate.push_mask == 0U)
                 ? rs.submit_async_fast_locked<false, false>(
                       mstate, req.buffers.data(), req.buffers.size(), req.element_count,
                       req.launch_flags, req.grid_y, req.grid_z, out_tickets[idx], diagnostic)
                 : rs.submit_async_fast_locked<true, false>(
                       mstate, req.buffers.data(), req.buffers.size(), req.element_count,
                       req.launch_flags, req.grid_y, req.grid_z, out_tickets[idx], diagnostic);
      } else {
        ok = rs.submit_async_legacy_locked(mstate, req.buffers.data(), req.buffers.size(),
                                           req.element_count, req.launch_flags, req.grid_y,
                                           req.grid_z, out_tickets[idx], diagnostic);
      }
      if (!ok) {
        return false;
      }
      last_gpu_tl = rs.last_submitted_gpu_tl;
      ++idx;
    }
  }

  if (last_gpu_tl != rs.last_submitted_gpu_tl) {
    rs.last_submitted_gpu_tl = last_gpu_tl;
    rs.submitted_gpu_timeline.store(last_gpu_tl, std::memory_order_release);
  }
  if (total_direct_inc > 0U) {
    rs.direct_bindings.store(rs.direct_bindings.load(std::memory_order_relaxed) + total_direct_inc,
                             std::memory_order_relaxed);
  }
  if (total_staged_inc > 0U) {
    rs.staged_copies.store(rs.staged_copies.load(std::memory_order_relaxed) + total_staged_inc,
                           std::memory_order_relaxed);
  }
  return true;
}

void* VulkanExecutionRoute::begin_active_thread_batch() noexcept {
  auto sp = State::tls_last_route_state.lock();
  if (!sp || !sp->is_ready() || State::tls_active_batch_state != nullptr) {
    return nullptr;
  }
  sp->launch_mutex.lock();
  auto& b = *sp->backend;
  if (b.fast_queue != nullptr && mf_platform_vulkan_uni_begin_batch_fast_v1 != nullptr &&
      mf_platform_vulkan_uni_submit_fast_locked_v1 != nullptr &&
      mf_platform_vulkan_uni_end_batch_fast_v1 != nullptr) {
    mf_platform_vulkan_uni_begin_batch_fast_v1(b.fast_queue);
    sp->queue_batch_locked = true;
  } else {
    sp->queue_batch_locked = false;
  }
  sp->batch_depth = 1U;
  sp->batch_direct_inc = 0U;
  sp->batch_staged_inc = 0U;
  sp->batch_last_gpu_tl = 0U;
  State::tls_active_batch_state = sp.get();
  State::tls_batch_owner_hold = std::move(sp);
  return State::tls_active_batch_state;
}

void VulkanExecutionRoute::end_active_thread_batch(void* token) noexcept {
  if (token == nullptr || token != State::tls_active_batch_state || !State::tls_batch_owner_hold) {
    return;
  }
  auto sp = std::move(State::tls_batch_owner_hold);
  auto& rs = *sp;
  if (rs.batch_last_gpu_tl != 0U && rs.batch_last_gpu_tl != rs.last_submitted_gpu_tl) {
    rs.last_submitted_gpu_tl = rs.batch_last_gpu_tl;
    rs.submitted_gpu_timeline.store(rs.batch_last_gpu_tl, std::memory_order_release);
  }
  if (rs.batch_direct_inc > 0U) {
    rs.direct_bindings.store(rs.direct_bindings.load(std::memory_order_relaxed) + rs.batch_direct_inc,
                             std::memory_order_relaxed);
  }
  if (rs.batch_staged_inc > 0U) {
    rs.staged_copies.store(rs.staged_copies.load(std::memory_order_relaxed) + rs.batch_staged_inc,
                           std::memory_order_relaxed);
  }
  rs.batch_direct_inc = 0U;
  rs.batch_staged_inc = 0U;
  rs.batch_last_gpu_tl = 0U;
  rs.batch_depth = 0U;
  State::tls_active_batch_state = nullptr;
  if (rs.queue_batch_locked) {
    mf_platform_vulkan_uni_end_batch_fast_v1(rs.backend->fast_queue);
    rs.queue_batch_locked = false;
  }
  rs.launch_mutex.unlock();
}

extern "C" void* mf_vulkan_worker_begin_active_route_batch_v1(void) {
  return VulkanExecutionRoute::begin_active_thread_batch();
}

extern "C" void mf_vulkan_worker_end_active_route_batch_v1(void* token) {
  VulkanExecutionRoute::end_active_thread_batch(token);
}

bool VulkanExecutionRoute::submit_async_with_bda_table(
    VulkanKernelModule& module, std::span<const VulkanLaunchBuffer> buffers,
    std::uint32_t element_count, std::uint32_t launch_flags,
    std::span<const VulkanBdaTablePatch> bda_patches, VulkanAsyncTicket& out_ticket,
    std::string& diagnostic, std::uint32_t grid_y, std::uint32_t grid_z) {
  if (bda_patches.empty()) {
    return submit_async(module, buffers, element_count, launch_flags, out_ticket, diagnostic,
                        grid_y, grid_z);
  }
  out_ticket = {};
  if (!state_ || !state_->is_ready()) {
    diagnostic = "vulkan async bda submit: execution route is not ready";
    return false;
  }
  const std::uint32_t gx =
      (element_count == 0U) ? 1U : ((element_count - 1U) / kWorkgroupSizeX + 1U);
  if (grid_y == 0U || grid_z == 0U || gx > state_->max_workgroup_count[0] ||
      grid_y > state_->max_workgroup_count[1] || grid_z > state_->max_workgroup_count[2]) {
    diagnostic = "vulkan async bda submit: dispatch grid exceeds device maxComputeWorkGroupCount";
    return false;
  }
  VulkanKernelModule::State& state = *module.state();
  if (state.module_handle == 0U || buffers.size() < state.argument_count) {
    diagnostic = "vulkan async bda submit: module is not dispatchable";
    return false;
  }
  if (state.generation != state_->generation || state.backend != state_->backend) {
    diagnostic = "vulkan async bda submit: module belongs to another execution owner";
    return false;
  }

  const auto& refl = state.lowered.reflection;
  const auto& sources = refl.argument_sources;
  const auto& roles = refl.argument_roles;
  const std::uint32_t push_mask = state.push_mask;
  const VulkanLaunchBuffer* buf_ptr = buffers.data();
  const std::size_t buf_count = buffers.size();
  const std::uint32_t arg_count = state.argument_count;
  std::uint32_t patch_mask = 0U;
  for (const auto& patch : bda_patches) {
    if (patch.binding_index >= arg_count || patch.device_address == 0U ||
        (patch.byte_offset % 4U) != 0U || roles[patch.binding_index] == kBindingRoleWrite ||
        (push_mask & (1U << patch.binding_index)) != 0U) {
      diagnostic = "vulkan async bda submit: invalid BDA table patch entry";
      return false;
    }
    const std::uint8_t src = sources[patch.binding_index];
    if (src >= buf_count || buf_ptr[src].bytes == nullptr ||
        patch.byte_offset > buf_ptr[src].size_bytes ||
        8U > buf_ptr[src].size_bytes - patch.byte_offset) {
      diagnostic = "vulkan async bda submit: BDA table patch offset out of bounds";
      return false;
    }
    patch_mask |= (1U << patch.binding_index);
  }

  std::unique_lock<FastFutexMutex> launch_lock(state_->launch_mutex, std::defer_lock);
  if (State::tls_active_batch_state != state_.get()) {
    launch_lock.lock();
  }
  VulkanExecutionRoute::State::QueueBatchTempUnlock temp_unlock(state_.get());
  auto& b = *state_->backend;
  const std::uint64_t bda_align = std::max<std::uint64_t>(256U, state_->ssbo_offset_align);

  // Pre-compute total aligned BDA arena bytes and grow ONCE before packing any binding:
  // growing mid-loop frees the old b.bda_arena handle and discards earlier patched tables.
  std::uint64_t total_bda_bytes = 0U;
  for (std::uint32_t m = patch_mask; m != 0U; m &= (m - 1U)) {
    const std::uint32_t binding = static_cast<std::uint32_t>(__builtin_ctz(m));
    const std::uint8_t source = sources[binding];
    if (source >= buf_count) {
      diagnostic = "vulkan async bda submit: binding source exceeds the launch arguments";
      return false;
    }
    const std::size_t bytes = buf_ptr[source].size_bytes;
    if (!bytes || !buf_ptr[source].bytes) {
      diagnostic = "vulkan async bda submit: invalid buffer view";
      return false;
    }
    if (total_bda_bytes > std::numeric_limits<std::uint64_t>::max() - (bda_align - 1U)) {
      diagnostic = "vulkan async bda submit: BDA ring size overflow";
      return false;
    }
    const std::uint64_t aligned_used = (total_bda_bytes + bda_align - 1U) & ~(bda_align - 1U);
    if (bytes > std::numeric_limits<std::uint64_t>::max() - aligned_used) {
      diagnostic = "vulkan async bda submit: BDA ring size overflow";
      return false;
    }
    total_bda_bytes = aligned_used + static_cast<std::uint64_t>(bytes);
  }
  if (total_bda_bytes > std::numeric_limits<std::uint64_t>::max() - (bda_align - 1U)) {
    diagnostic = "vulkan async bda submit: BDA ring size overflow";
    return false;
  }
  const std::uint64_t aligned_total_bda =
      (total_bda_bytes + bda_align - 1U) & ~(bda_align - 1U);
  std::uint64_t bda_base_offset = 0U;
  if (aligned_total_bda > 0U) {
    if (!state_->ensure_bda_arena_locked(aligned_total_bda, diagnostic)) {
      if (diagnostic.empty()) {
        diagnostic = "vulkan async bda submit: BDA table exceeds ring slot limit";
      }
      return false;
    }
    if (!state_->acquire_bda_slice_locked(aligned_total_bda, bda_base_offset, diagnostic)) {
      return false;
    }
  }

  // Fast-submit path with exact per-VkBuffer bloom tracking for all indirect BDA targets:
  // avoids record_dispatch()'s conservative all_buffers_used=true (which forced full GPU
  // queue drains on every vuni_free_memory during oversubscribed fused_adamw!).
  if (__builtin_expect(
          b.fast_queue != nullptr && state.fast_pipeline != nullptr &&
              mf_platform_vulkan_uni_submit_fast_extra_buffers_v1 != nullptr &&
              (aligned_total_bda == 0U || b.bda_arena_desc.vk_buffer != 0U),
          1)) {
    auto& rs = *state_;
    std::array<mf_vulkan_uni_ssbo_binding_v1, kMaxBindingArguments> ssbo_bindings;
    std::array<mf_vulkan_uni_hazard_range_v1, kMaxBindingArguments> unused_reads;
    alignas(8) std::array<std::uint8_t, 128U> push_buf;
    if (push_mask != 0U && state.push_has_padding) {
      std::memset(push_buf.data(), 0, state.push_packed_bytes);
    }
    std::uint32_t ssbo_count = 0U;
    std::uint32_t unused_read_count = 0U;
    std::array<std::uint8_t*, kMaxBindingArguments> patched_dst;
    std::array<std::int16_t, kMaxBindingArguments> touched_scalar_slots;
    std::uint32_t touched_scalar_count = 0U;
    std::uint32_t scalar_epoch = 0U;
    std::uint32_t scalar_frame = 0U;
    bool used_scalar_frame = false;
    std::uint64_t bda_slot_used = 0U;
    std::uint64_t direct_inc = 0U;
    std::uint64_t staged_inc = 0U;
    const std::uintptr_t min_addr = rs.min_mapped_addr;
    const std::uintptr_t span_val = rs.mapped_span;
    const bool no_overlap = !rs.has_overlapping_ranges;
    const bool align_pow2 = rs.ssbo_offset_align_pow2;
    const std::uint64_t align_mask = rs.ssbo_offset_align_mask;
    const std::uint64_t align_val = rs.ssbo_offset_align;
    const auto* const cache_ptr = rs.direct_cache.data();
    const VulkanExecutionRoute::State::MappedBuffer* last_buf = nullptr;

    for (std::uint32_t binding = 0U; binding < arg_count; ++binding) {
      const std::uint8_t source = sources[binding];
      if (source >= buf_count) {
        diagnostic = "vulkan async bda submit: binding source exceeds the launch arguments";
        return false;
      }
      const VulkanLaunchBuffer& view = buf_ptr[source];
      const std::size_t bytes = view.size_bytes;
      const std::uint32_t bind_bit = UINT32_C(1) << binding;
      if (!bytes || !view.bytes || (roles[binding] == kBindingRoleWrite && !view.writable)) {
        diagnostic = "vulkan async bda submit: invalid buffer view";
        return false;
      }
      if ((patch_mask & bind_bit) != 0U) {
        const std::uint64_t aligned_used = (bda_slot_used + bda_align - 1U) & ~(bda_align - 1U);
        const std::uint64_t needed = aligned_used + static_cast<std::uint64_t>(bytes);
        const std::uint64_t slot_offset = bda_base_offset + aligned_used;
        std::uint8_t* dst = b.bda_arena_mapped + slot_offset;
        std::memcpy(dst, view.bytes, bytes);
        patched_dst[binding] = dst;
        ssbo_bindings[ssbo_count++] = mf_vulkan_uni_ssbo_binding_v1{
            b.bda_arena_desc.vk_buffer, b.bda_arena_desc.base_offset + slot_offset,
            static_cast<std::uint64_t>(bytes)};
        bda_slot_used = needed;
        ++staged_inc;
        continue;
      }
      const auto view_addr = reinterpret_cast<std::uintptr_t>(view.bytes);
      if ((push_mask & bind_bit) != 0U) {
        const std::uint32_t expected_sz = state.push_sizes[binding];
        if (roles[binding] != kBindingRoleScalar || (expected_sz != 4U && expected_sz != 8U) ||
            bytes != expected_sz) {
          diagnostic = "vulkan async bda submit: push-constant scalar size mismatch";
          return false;
        }
        std::uint8_t* dst = push_buf.data() + state.push_offsets[binding];
        if (expected_sz == 4U) {
          std::uint32_t v32;
          std::memcpy(&v32, view.bytes, 4U);
          std::memcpy(dst, &v32, 4U);
        } else {
          std::uint64_t v64;
          std::memcpy(&v64, view.bytes, 8U);
          std::memcpy(dst, &v64, 8U);
        }
        if (__builtin_expect(view_addr - min_addr >= span_val, 1)) {
          ++staged_inc;
        } else {
          std::uint64_t direct_offset = 0U;
          if (rs.find_direct_buffer_hoisted_locked(view_addr, bytes, min_addr, span_val,
                                                   no_overlap, align_pow2, align_mask, align_val,
                                                   cache_ptr, last_buf, direct_offset) != nullptr) {
            ++direct_inc;
          } else {
            ++staged_inc;
          }
        }
        continue;
      }
      std::uint64_t direct_offset = 0U;
      const auto* hit = rs.find_direct_buffer_hoisted_locked(
          view_addr, bytes, min_addr, span_val, no_overlap, align_pow2, align_mask, align_val,
          cache_ptr, last_buf, direct_offset);
      if (__builtin_expect(hit != nullptr && hit->vk_buffer != 0U, 1)) {
        const std::uint64_t rem = hit->vk_requested_size - direct_offset;
        ssbo_bindings[ssbo_count++] =
            mf_vulkan_uni_ssbo_binding_v1{hit->vk_buffer, hit->vk_base_offset + direct_offset, rem};
        ++direct_inc;
        continue;
      }
      if (roles[binding] == kBindingRoleWrite ||
          !rs.stage_unregistered_scalar_fast_locked(
              view, binding, /*barrier_all=*/true, ssbo_bindings.data(), ssbo_count,
              unused_reads.data(), unused_read_count, scalar_epoch, scalar_frame,
              used_scalar_frame, touched_scalar_slots, touched_scalar_count, staged_inc,
              diagnostic)) {
        if (roles[binding] == kBindingRoleWrite) {
          diagnostic = "vulkan async bda submit: unregistered host buffer requires synchronous launch";
        }
        return false;
      }
    }

    std::array<std::uint64_t, 64U> extra_stack{};
    std::vector<std::uint64_t> extra_heap;
    std::uint32_t extra_count = 0U;
    bool extra_unknown = false;
    for (const auto& patch : bda_patches) {
      std::uint8_t* dst = patched_dst[patch.binding_index];
      const auto lo = static_cast<std::uint32_t>(patch.device_address & UINT64_C(0xffffffff));
      const auto hi = static_cast<std::uint32_t>(patch.device_address >> 32U);
      std::memcpy(dst + patch.byte_offset, &lo, sizeof(lo));
      std::memcpy(dst + patch.byte_offset + 4U, &hi, sizeof(hi));
      if (!extra_unknown) {
        const std::uint64_t vkb = rs.find_vk_buffer_by_bda_locked(patch.device_address);
        if (vkb == 0U) {
          extra_unknown = true;
        } else if (extra_heap.empty()) {
          if (extra_count < extra_stack.size()) {
            extra_stack[extra_count++] = vkb;
          } else {
            extra_heap.assign(extra_stack.begin(), extra_stack.end());
            extra_heap.push_back(vkb);
            extra_count = static_cast<std::uint32_t>(extra_heap.size());
          }
        } else {
          extra_heap.push_back(vkb);
          extra_count = static_cast<std::uint32_t>(extra_heap.size());
        }
      }
    }

    mf_vulkan_uni_fast_dispatch_v1 fast_disp{};
    fast_disp.ssbo_bindings = ssbo_bindings.data();
    fast_disp.ssbo_count = ssbo_count;
    fast_disp.push_bytes = (push_mask != 0U) ? push_buf.data() : nullptr;
    fast_disp.push_size = (push_mask != 0U) ? state.push_packed_bytes : 0U;
    fast_disp.read_hazards = nullptr;
    fast_disp.read_hazard_count = 0U;
    fast_disp.write_hazards = nullptr;
    fast_disp.write_hazard_count = 0U;
    fast_disp.grid[0] = gx;
    fast_disp.grid[1] = grid_y;
    fast_disp.grid[2] = grid_z;
    fast_disp.flags = launch_flags | MF_BACKEND_LAUNCH_BARRIER_ALL;

    const std::uint64_t* extra_ptr =
        extra_unknown ? nullptr : (extra_heap.empty() ? extra_stack.data() : extra_heap.data());
    const std::uint32_t eff_extra_count =
        extra_unknown ? std::numeric_limits<std::uint32_t>::max() : extra_count;
    std::uint64_t gpu_tl = 0U;
    if (mf_platform_vulkan_uni_submit_fast_extra_buffers_v1(
            b.fast_queue, state.fast_pipeline, &fast_disp, extra_ptr, eff_extra_count, &gpu_tl) !=
        MF_BACKEND_SUCCESS) {
      diagnostic = "vulkan async bda submit: fast backend submit failed";
      return false;
    }
    if (__builtin_expect(touched_scalar_count > 0U, 0)) {
      rs.commit_scalar_cache_slots_locked(touched_scalar_slots, touched_scalar_count, 0U, gpu_tl);
    }
    if (__builtin_expect(used_scalar_frame, 0)) {
      rs.scalar_frame_gpu_tl[scalar_frame] = gpu_tl;
      rs.next_scalar_frame = (scalar_frame + 1U) & (SharedBackendOwner::kScalarRingFrames - 1U);
    }
    if (aligned_total_bda > 0U) {
      rs.push_bda_slice_locked(bda_base_offset, aligned_total_bda, 0U, 0U, gpu_tl);
    }
    if (gpu_tl != rs.last_submitted_gpu_tl) {
      rs.last_submitted_gpu_tl = gpu_tl;
      rs.submitted_gpu_timeline.store(gpu_tl, std::memory_order_release);
    }
    if (direct_inc > 0U) {
      rs.direct_bindings.store(rs.direct_bindings.load(std::memory_order_relaxed) + direct_inc,
                               std::memory_order_relaxed);
    }
    if (staged_inc > 0U) {
      rs.staged_copies.store(rs.staged_copies.load(std::memory_order_relaxed) + staged_inc,
                             std::memory_order_relaxed);
    }
    out_ticket = VulkanAsyncTicket{kFastTicketTag | gpu_tl, gpu_tl};
    return true;
  }

  std::uint32_t ev_slot = 0U;
  mf_backend_event_v1 ev = 0U;
  if (!state_->acquire_event_slot_locked(ev_slot, ev, diagnostic)) {
    return false;
  }

  alignas(16) std::array<std::uint8_t, kMaxBindingArguments * kPackedArgRecordSize> packed_args;
  std::array<std::uint8_t*, kMaxBindingArguments> patched_dst;
  std::array<std::int16_t, kMaxBindingArguments> touched_scalar_slots;
  std::uint32_t touched_scalar_count = 0U;
  std::uint32_t scalar_epoch = 0U;
  const std::uint32_t scalar_frame = ev_slot;
  std::uint64_t bda_slot_used = 0U;
  std::uint64_t direct_inc = 0U;
  std::uint64_t staged_inc = 0U;

  // launch_mutex is held here and by all buffer-map mutators (allocate/register/free).
  for (std::uint32_t binding = 0U; binding < arg_count; ++binding) {
    const std::uint8_t source = sources[binding];
    if (source >= buf_count) {
      diagnostic = "vulkan async bda submit: binding source exceeds the launch arguments";
      return false;
    }
    const VulkanLaunchBuffer& view = buf_ptr[source];
    const std::size_t bytes = view.size_bytes;
    if (!bytes || !view.bytes || (roles[binding] == kBindingRoleWrite && !view.writable)) {
      diagnostic = "vulkan async bda submit: invalid buffer view";
      return false;
    }
    const std::uint32_t bind_bit = 1U << binding;
    if ((patch_mask & bind_bit) != 0U) {
      const std::uint64_t aligned_used = (bda_slot_used + bda_align - 1U) & ~(bda_align - 1U);
      const std::uint64_t needed = aligned_used + static_cast<std::uint64_t>(bytes);
      const std::uint64_t slot_offset = bda_base_offset + aligned_used;
      std::uint8_t* dst = b.bda_arena_mapped + slot_offset;
      std::memcpy(dst, view.bytes, bytes);
      patched_dst[binding] = dst;
      pack_buffer_arg(packed_args.data() + binding * kPackedArgRecordSize,
                      MF_BACKEND_ARG_BUFFER_ACCESS_RO, b.bda_arena, slot_offset,
                      static_cast<std::uint64_t>(bytes));
      bda_slot_used = needed;
      ++staged_inc;
      continue;
    }
    const auto view_addr = reinterpret_cast<std::uintptr_t>(view.bytes);
    if ((push_mask & bind_bit) != 0U) {
      const std::uint32_t expected_sz = refl.push_constant_sizes[binding];
      if (roles[binding] != kBindingRoleScalar || (expected_sz != 4U && expected_sz != 8U) ||
          bytes != expected_sz) {
        diagnostic = "vulkan async bda submit: push-constant scalar size mismatch";
        return false;
      }
      std::uint64_t val = 0U;
      std::memcpy(&val, view.bytes, expected_sz);
      pack_scalar_arg(packed_args.data() + binding * kPackedArgRecordSize, expected_sz, val);
      mf_backend_memory_v1 direct_handle = 0U;
      std::uint64_t direct_offset = 0U;
      if (state_->find_direct_buffer_locked(view_addr, bytes, direct_handle, direct_offset)) {
        ++direct_inc;
      } else {
        ++staged_inc;
      }
      continue;
    }
    mf_backend_memory_v1 direct_handle = 0U;
    std::uint64_t direct_offset = 0U;
    if (state_->find_direct_buffer_locked(view_addr, bytes, direct_handle, direct_offset)) {
      const std::uint32_t access = (roles[binding] == kBindingRoleWrite)
                                       ? MF_BACKEND_ARG_BUFFER_ACCESS_WO
                                       : MF_BACKEND_ARG_BUFFER_ACCESS_RO;
      pack_buffer_arg(packed_args.data() + binding * kPackedArgRecordSize, access, direct_handle,
                      direct_offset, static_cast<std::uint64_t>(bytes));
      ++direct_inc;
      continue;
    }
    if (roles[binding] != kBindingRoleWrite && bytes <= b.scalar_slot_stride &&
        b.scalar_arena != 0U && b.scalar_arena_mapped != nullptr) {
      if (scalar_epoch == 0U) {
        scalar_epoch = state_->next_scalar_cache_epoch_locked();
      }
      bool copied = false;
      std::uint64_t slot_offset = state_->stage_scalar_cached_locked(
          view.bytes, bytes, scalar_epoch, touched_scalar_slots, touched_scalar_count, copied);
      if (slot_offset == std::numeric_limits<std::uint64_t>::max()) {
        slot_offset =
            b.scalar_ring_base_offset +
            (static_cast<std::uint64_t>(scalar_frame) * kMaxBindingArguments + binding) *
                b.scalar_slot_stride;
        std::memcpy(b.scalar_arena_mapped + slot_offset, view.bytes, bytes);
        copied = true;
      }
      pack_buffer_arg(packed_args.data() + binding * kPackedArgRecordSize,
                      MF_BACKEND_ARG_BUFFER_ACCESS_RO, b.scalar_arena, slot_offset,
                      static_cast<std::uint64_t>(bytes));
      if (copied) {
        ++staged_inc;
      }
      continue;
    }
    diagnostic = "vulkan async bda submit: unregistered host buffer requires synchronous launch";
    return false;
  }
  for (const auto& patch : bda_patches) {
    std::uint8_t* dst = patched_dst[patch.binding_index];
    const auto lo = static_cast<std::uint32_t>(patch.device_address & UINT64_C(0xffffffff));
    const auto hi = static_cast<std::uint32_t>(patch.device_address >> 32U);
    std::memcpy(dst + patch.byte_offset, &lo, sizeof(lo));
    std::memcpy(dst + patch.byte_offset + 4U, &hi, sizeof(hi));
  }

  mf_backend_launch_v1 real_launch{};
  real_launch.struct_size = static_cast<std::uint32_t>(sizeof(real_launch));
  real_launch.flags = launch_flags;
  real_launch.module = state.module_handle;
  real_launch.argument_bytes = packed_args.data();
  real_launch.argument_size = static_cast<std::uint64_t>(state.argument_count) * kPackedArgRecordSize;
  real_launch.grid[0] = gx;
  real_launch.grid[1] = grid_y;
  real_launch.grid[2] = grid_z;
  real_launch.block[0] = kWorkgroupSizeX;
  real_launch.block[1] = 1U;
  real_launch.block[2] = 1U;

  if (b.api->submit(b.instance, b.queue, &real_launch, ev) != MF_BACKEND_SUCCESS) {
    diagnostic = "vulkan async bda submit: backend submit failed";
    return false;
  }

  const std::uint64_t tl = state_->timeline_value.load(std::memory_order_relaxed);
  state_->timeline_value.store(tl + 1U, std::memory_order_relaxed);
  state_->event_slots[ev_slot].timeline.store(tl, std::memory_order_release);
  if (touched_scalar_count > 0U) {
    state_->commit_scalar_cache_slots_locked(touched_scalar_slots, touched_scalar_count, tl);
  }
  state_->next_event_slot = (ev_slot + 1U) & (SharedBackendOwner::kEventRingSlots - 1U);
  if (aligned_total_bda > 0U) {
    state_->push_bda_slice_locked(bda_base_offset, aligned_total_bda, ev, tl);
  }
  state_->submitted_timeline.store(tl, std::memory_order_release);
  if (direct_inc > 0U) {
    state_->direct_bindings.store(
        state_->direct_bindings.load(std::memory_order_relaxed) + direct_inc,
        std::memory_order_relaxed);
  }
  if (staged_inc > 0U) {
    state_->staged_copies.store(
        state_->staged_copies.load(std::memory_order_relaxed) + staged_inc,
        std::memory_order_relaxed);
  }
  out_ticket = VulkanAsyncTicket{ev, tl};
  return true;
}

bool VulkanExecutionRoute::flush_async(std::string& diagnostic) {
  if (!state_ || !state_->is_ready()) {
    diagnostic = "vulkan async flush: execution route is not ready";
    return false;
  }
  std::unique_lock<FastFutexMutex> launch_lock(state_->launch_mutex, std::defer_lock);
  if (State::tls_active_batch_state != state_.get()) {
    launch_lock.lock();
  }
  VulkanExecutionRoute::State::QueueBatchTempUnlock temp_unlock(state_.get());
  auto& b = *state_->backend;
  if (b.fast_queue != nullptr && mf_platform_vulkan_uni_flush_resolved_queue_v1 != nullptr) {
    if (mf_platform_vulkan_uni_flush_resolved_queue_v1(b.fast_queue) != MF_BACKEND_SUCCESS) {
      diagnostic = "vulkan async flush: queue flush failed";
      return false;
    }
    return true;
  }
  auto flush_fn = (b.fp != nullptr && b.fp->flush_queue != nullptr)
                      ? b.fp->flush_queue
                      : (b.uni_ext != nullptr ? b.uni_ext->flush_queue : nullptr);
  if (flush_fn != nullptr) {
    if (flush_fn(b.instance, b.queue) != MF_BACKEND_SUCCESS) {
      diagnostic = "vulkan async flush: queue flush failed";
      return false;
    }
  }
  return true;
}

bool VulkanExecutionRoute::poll_ticket(const VulkanAsyncTicket& ticket,
                                       bool& out_complete) const noexcept {
  out_complete = false;
  if (!state_ || !state_->is_ready()) {
    return false;
  }
  if (ticket.event_handle == 0U) {
    out_complete = true;
    return true;
  }
  auto& b = *state_->backend;
  if ((ticket.event_handle & kFastTicketTag) != 0U && b.fast_queue != nullptr) {
    const std::uint64_t gpu_tl = ticket.event_handle & ~kFastTicketTag;
    if (gpu_tl == 0U || gpu_tl <= state_->completed_gpu_timeline.load(std::memory_order_acquire)) {
      out_complete = true;
      return true;
    }
    std::uint32_t done = 0U;
    if (mf_platform_vulkan_uni_poll_timeline_v1(b.fast_queue, gpu_tl, &done) !=
        MF_BACKEND_SUCCESS) {
      return false;
    }
    out_complete = (done != 0U);
    if (out_complete) {
      state_->mark_gpu_timeline_completed(gpu_tl);
    }
    return true;
  }
  const std::uint64_t effective_tl =
      (ticket.timeline != 0U)
          ? ticket.timeline
          : state_->resolve_event_slot_timeline(
                static_cast<mf_backend_event_v1>(ticket.event_handle));
  if (effective_tl != 0U &&
      effective_tl <= state_->completed_timeline.load(std::memory_order_acquire)) {
    out_complete = true;
    return true;
  }
  if (b.api->query_event == nullptr) {
    return false;
  }
  std::uint32_t done = 0U;
  if (b.api->query_event(b.instance, static_cast<mf_backend_event_v1>(ticket.event_handle),
                         &done) != MF_BACKEND_SUCCESS) {
    return false;
  }
  out_complete = (done != 0U);
  if (out_complete && effective_tl != 0U) {
    state_->mark_timeline_completed(effective_tl);
  }
  return true;
}

bool VulkanExecutionRoute::wait_ticket(const VulkanAsyncTicket& ticket,
                                       std::uint64_t timeout_ns) noexcept {
  if (!state_ || !state_->is_ready()) {
    return false;
  }
  if (ticket.event_handle == 0U) {
    return true;
  }
  auto& b = *state_->backend;
  if ((ticket.event_handle & kFastTicketTag) != 0U && b.fast_queue != nullptr) {
    const std::uint64_t gpu_tl = ticket.event_handle & ~kFastTicketTag;
    if (gpu_tl == 0U || gpu_tl <= state_->completed_gpu_timeline.load(std::memory_order_acquire)) {
      return true;
    }
    if (mf_platform_vulkan_uni_wait_timeline_v1(b.fast_queue, gpu_tl, timeout_ns) !=
        MF_BACKEND_SUCCESS) {
      return false;
    }
    state_->mark_gpu_timeline_completed(gpu_tl);
    return true;
  }
  const std::uint64_t effective_tl =
      (ticket.timeline != 0U)
          ? ticket.timeline
          : state_->resolve_event_slot_timeline(
                static_cast<mf_backend_event_v1>(ticket.event_handle));
  if (effective_tl != 0U &&
      effective_tl <= state_->completed_timeline.load(std::memory_order_acquire)) {
    return true;
  }
  if (b.api->wait_event(b.instance, static_cast<mf_backend_event_v1>(ticket.event_handle),
                        timeout_ns) != MF_BACKEND_SUCCESS) {
    return false;
  }
  if (effective_tl != 0U) {
    state_->mark_timeline_completed(effective_tl);
  }
  return true;
}

bool VulkanExecutionRoute::synchronize(std::uint64_t timeout_ns) noexcept {
  if (!state_ || !state_->is_ready()) {
    return false;
  }
  const std::uint64_t target_tl = state_->submitted_timeline.load(std::memory_order_acquire);
  const std::uint64_t target_gpu_tl =
      state_->submitted_gpu_timeline.load(std::memory_order_acquire);
  auto& b = *state_->backend;
  if (b.fast_queue != nullptr && mf_platform_vulkan_uni_sync_resolved_queue_v1 != nullptr) {
    if (mf_platform_vulkan_uni_sync_resolved_queue_v1(b.fast_queue, timeout_ns) !=
        MF_BACKEND_SUCCESS) {
      return false;
    }
  } else {
    if (b.api->synchronize_queue == nullptr) {
      return false;
    }
    if (b.api->synchronize_queue(b.instance, b.queue, timeout_ns) != MF_BACKEND_SUCCESS) {
      return false;
    }
  }
  if (target_tl > 0U) {
    state_->mark_timeline_completed(target_tl);
  }
  if (target_gpu_tl > 0U) {
    state_->mark_gpu_timeline_completed(target_gpu_tl);
  }
  return true;
}

std::unique_ptr<VulkanLaunch> VulkanExecutionRoute::prepare_launch(
    VulkanKernelModule& module, std::span<const VulkanLaunchBuffer> buffers,
    std::uint32_t element_count, std::string& diagnostic, std::uint32_t grid_y,
    std::uint32_t grid_z) {
  VulkanKernelModule::State& state = *module.state();
  if (state.module_handle == 0U || buffers.size() < state.argument_count) {
    diagnostic = "vulkan launch: module is not dispatchable";
    return nullptr;
  }
  const std::uint32_t gx =
      (element_count == 0U) ? 1U : ((element_count - 1U) / kWorkgroupSizeX + 1U);
  if (grid_y == 0U || grid_z == 0U || gx > state_->max_workgroup_count[0] ||
      grid_y > state_->max_workgroup_count[1] || grid_z > state_->max_workgroup_count[2]) {
    diagnostic = "vulkan launch: dispatch grid exceeds device maxComputeWorkGroupCount";
    return nullptr;
  }
  auto frame = std::make_unique<VulkanLaunch::State>(state_, module.state_, buffers);
  if (state.generation != state_->generation || state.backend != state_->backend) {
    diagnostic = "vulkan launch: module belongs to another execution owner";
    return nullptr;
  }

  auto& b = *state_->backend;
  if (!state_->acquire_event_slot_locked(frame->event_slot, frame->event_handle, diagnostic)) {
    return nullptr;
  }
  const auto& refl = state.lowered.reflection;
  const auto& sources = refl.argument_sources;
  const auto& roles = refl.argument_roles;
  const std::uint32_t push_mask = state.push_mask;
  const std::uint32_t arg_count = state.argument_count;
  const VulkanLaunchBuffer* buf_ptr = buffers.data();
  const std::size_t buf_count = buffers.size();
  frame->packed_args_size = arg_count * static_cast<std::uint32_t>(kPackedArgRecordSize);

  std::uint32_t scalar_epoch = 0U;
  const std::uint32_t scalar_frame = frame->event_slot;
  std::uint64_t direct_inc = 0U;
  std::uint64_t staged_inc = 0U;

  // frame->lock holds launch_mutex, which serializes all buffer-map mutators.
  for (std::uint32_t binding = 0U; binding < arg_count; ++binding) {
    const std::uint8_t source = sources[binding];
    if (source >= buf_count) {
      diagnostic = "vulkan launch: binding source exceeds the launch arguments";
      return nullptr;
    }
    const VulkanLaunchBuffer& view = buf_ptr[source];
    const std::size_t bytes = view.size_bytes;
    if (!bytes || !view.bytes || (roles[binding] == kBindingRoleWrite && !view.writable)) {
      diagnostic = "vulkan launch: invalid buffer view";
      return nullptr;
    }
    const auto view_addr = reinterpret_cast<std::uintptr_t>(view.bytes);
    if ((push_mask & (1U << binding)) != 0U) {
      const std::uint32_t expected_sz = refl.push_constant_sizes[binding];
      if (roles[binding] != kBindingRoleScalar || (expected_sz != 4U && expected_sz != 8U) ||
          bytes != expected_sz) {
        diagnostic = "vulkan launch: push-constant scalar size mismatch";
        return nullptr;
      }
      std::uint64_t val = 0U;
      std::memcpy(&val, view.bytes, expected_sz);
      frame->direct_binding[binding] = 1U;
      frame->skip_writeback[binding] = 1U;
      pack_scalar_arg(frame->packed_args.data() + binding * kPackedArgRecordSize, expected_sz, val);
      mf_backend_memory_v1 direct_handle = 0U;
      std::uint64_t direct_offset = 0U;
      if (state_->find_direct_buffer_locked(view_addr, bytes, direct_handle, direct_offset)) {
        ++direct_inc;
      } else {
        ++staged_inc;
      }
      continue;
    }
    mf_backend_memory_v1 direct_handle = 0U;
    std::uint64_t direct_offset = 0U;
    if (state_->find_direct_buffer_locked(view_addr, bytes, direct_handle, direct_offset)) {
      frame->direct_binding[binding] = 1U;
      frame->skip_writeback[binding] = 1U;
      ++direct_inc;
      const std::uint32_t access = (roles[binding] == kBindingRoleWrite)
                                       ? MF_BACKEND_ARG_BUFFER_ACCESS_WO
                                       : MF_BACKEND_ARG_BUFFER_ACCESS_RO;
      pack_buffer_arg(frame->packed_args.data() + binding * kPackedArgRecordSize, access,
                      direct_handle, direct_offset, static_cast<std::uint64_t>(bytes));
      continue;
    }
    if (roles[binding] != kBindingRoleWrite && bytes <= b.scalar_slot_stride &&
        b.scalar_arena != 0U && b.scalar_arena_mapped != nullptr) {
      if (scalar_epoch == 0U) {
        scalar_epoch = state_->next_scalar_cache_epoch_locked();
      }
      bool copied = false;
      std::uint64_t slot_offset = state_->stage_scalar_cached_locked(
          view.bytes, bytes, scalar_epoch, frame->touched_scalar_slots,
          frame->touched_scalar_count, copied);
      if (slot_offset == std::numeric_limits<std::uint64_t>::max()) {
        slot_offset =
            b.scalar_ring_base_offset +
            (static_cast<std::uint64_t>(scalar_frame) * kMaxBindingArguments + binding) *
                b.scalar_slot_stride;
        std::memcpy(b.scalar_arena_mapped + slot_offset, view.bytes, bytes);
        copied = true;
      }
      frame->direct_binding[binding] = 1U;
      frame->skip_writeback[binding] = 1U;
      if (copied) {
        ++staged_inc;
      }
      pack_buffer_arg(frame->packed_args.data() + binding * kPackedArgRecordSize,
                      MF_BACKEND_ARG_BUFFER_ACCESS_RO, b.scalar_arena, slot_offset,
                      static_cast<std::uint64_t>(bytes));
      continue;
    }
    if (roles[binding] == kBindingRoleWrite) {
      std::uint32_t aliased_write = arg_count;
      for (std::uint32_t prev = 0U; prev < binding; ++prev) {
        if (roles[prev] == kBindingRoleWrite && frame->direct_binding[prev] == 0U &&
            buf_ptr[sources[prev]].bytes == view.bytes &&
            buf_ptr[sources[prev]].size_bytes >= bytes && state.device_buffers[prev] != 0U) {
          aliased_write = prev;
          break;
        }
      }
      if (aliased_write < arg_count) {
        frame->skip_writeback[binding] = 1U;
        pack_buffer_arg(frame->packed_args.data() + binding * kPackedArgRecordSize,
                        MF_BACKEND_ARG_BUFFER_ACCESS_WO, state.device_buffers[aliased_write], 0U,
                        static_cast<std::uint64_t>(bytes));
        continue;
      }
      frame->has_staged_write = true;
    }
    if (state.device_buffers[binding] == 0U || state.buffer_capacities[binding] < bytes) {
      if (state.device_buffers[binding] != 0U) {
        b.api->free_memory(b.instance, state.device_buffers[binding]);
        state.device_buffers[binding] = 0U;
        state.buffer_capacities[binding] = 0U;
      }
      mf_backend_memory_v1 mem = 0U;
      const auto st =
          (b.fp != nullptr && b.fp->allocate_memory_ex != nullptr)
              ? b.fp->allocate_memory_ex(b.instance, b.context, bytes, 256U,
                                         MF_BACKEND_MEM_HOST_CACHED, &mem)
              : b.api->allocate_memory(b.instance, b.context, bytes, 256U, &mem);
      if (st != MF_BACKEND_SUCCESS || mem == 0U) {
        diagnostic = "vulkan launch: device buffer allocation failed";
        return nullptr;
      }
      state.device_buffers[binding] = mem;
      state.buffer_capacities[binding] = bytes;
    }
    mf_backend_copy_v1 h2d{};
    h2d.struct_size = static_cast<std::uint32_t>(sizeof(h2d));
    h2d.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
    h2d.destination = state.device_buffers[binding];
    h2d.source = view_addr;
    h2d.byte_count = static_cast<std::uint64_t>(bytes);
    if (b.api->copy(b.instance, b.queue, &h2d, 0U) != MF_BACKEND_SUCCESS) {
      diagnostic = "vulkan launch: upload copy failed";
      return nullptr;
    }
    ++staged_inc;
    const std::uint32_t access = (roles[binding] == kBindingRoleWrite)
                                     ? MF_BACKEND_ARG_BUFFER_ACCESS_WO
                                     : MF_BACKEND_ARG_BUFFER_ACCESS_RO;
    pack_buffer_arg(frame->packed_args.data() + binding * kPackedArgRecordSize, access,
                    state.device_buffers[binding], 0U, static_cast<std::uint64_t>(bytes));
  }

  if (direct_inc > 0U) {
    state_->direct_bindings.store(
        state_->direct_bindings.load(std::memory_order_relaxed) + direct_inc,
        std::memory_order_relaxed);
  }
  if (staged_inc > 0U) {
    state_->staged_copies.store(
        state_->staged_copies.load(std::memory_order_relaxed) + staged_inc,
        std::memory_order_relaxed);
  }
  const std::uint64_t tl = state_->timeline_value.load(std::memory_order_relaxed);
  state_->timeline_value.store(tl + 1U, std::memory_order_relaxed);
  frame->timeline = tl;
  frame->groups = gx;
  frame->grid_y = grid_y;
  frame->grid_z = grid_z;
  return std::make_unique<VulkanLaunch>(std::move(frame));
}

VulkanKernelModule::VulkanKernelModule() : state_(std::make_shared<State>()) {}
VulkanKernelModule::VulkanKernelModule(VulkanKernelModule&&) noexcept = default;
VulkanKernelModule& VulkanKernelModule::operator=(VulkanKernelModule&&) noexcept = default;
VulkanKernelModule::~VulkanKernelModule() = default;

bool VulkanKernelModule::dispatchable() const noexcept {
  return state_ != nullptr && state_->module_handle != 0U;
}

std::string_view VulkanKernelModule::entry_point() const noexcept {
  if (state_ == nullptr) {
    return {};
  }
  return state_->lowered.entry_point;
}

std::shared_ptr<VulkanExecutionRoute> create_vulkan_execution_route() {
  const char* enabled = std::getenv("METAFLUX_VULKAN_EXECUTION");
  if (enabled == nullptr || enabled[0] != '1') {
    return nullptr;
  }
  const mf_backend_api_v1* api = mf_execution_vulkan_get_api_v1();
  if (api == nullptr) {
    return nullptr;
  }
  const auto* uni_ext = mf_backend_find_vulkan_uni_ext_v1(api);
  const auto* fp = mf_backend_find_fastpath_ext_v1(api);

  auto candidate = std::make_shared<VulkanExecutionRoute>();
  auto& st = *candidate->state_;
  auto& b = *st.backend;
  b.api = api;
  b.fp = fp;
  b.uni_ext = uni_ext;

  mf_backend_host_api_v1 host{};
  host.abi_version = MF_BACKEND_ABI_VERSION_1;
  host.struct_size = static_cast<std::uint32_t>(sizeof(host));
  if (api->create_instance(&host, &b.instance) != MF_BACKEND_SUCCESS || b.instance == 0U) {
    return nullptr;
  }
  std::uint32_t dev_count = 0U;
  if (api->enumerate_devices(b.instance, &dev_count, nullptr) != MF_BACKEND_SUCCESS ||
      dev_count == 0U) {
    return nullptr;
  }
  mf_backend_device_info_v1 dev_info{};
  dev_info.struct_size = static_cast<std::uint32_t>(sizeof(dev_info));
  std::uint32_t one = 1U;
  if (api->enumerate_devices(b.instance, &one, &dev_info) != MF_BACKEND_SUCCESS || one == 0U) {
    return nullptr;
  }
  mf_backend_vulkan_uni_device_caps_v1 caps{};
  caps.struct_size = static_cast<std::uint32_t>(sizeof(caps));
  if (uni_ext == nullptr || uni_ext->query_device_caps == nullptr ||
      uni_ext->query_device_caps(b.instance, 0U, &caps) != MF_BACKEND_SUCCESS) {
    return nullptr;
  }

  if (api->create_context(b.instance, 0U, &b.context) != MF_BACKEND_SUCCESS || b.context == 0U) {
    return nullptr;
  }
  if (api->create_queue(b.instance, b.context, &b.queue) != MF_BACKEND_SUCCESS || b.queue == 0U) {
    return nullptr;
  }
  if (mf_platform_vulkan_uni_resolve_queue_v1 != nullptr &&
      mf_platform_vulkan_uni_resolve_pipeline_v1 != nullptr &&
      mf_platform_vulkan_uni_query_mem_desc_v1 != nullptr &&
      mf_platform_vulkan_uni_submit_fast_v1 != nullptr &&
      mf_platform_vulkan_uni_poll_timeline_v1 != nullptr &&
      mf_platform_vulkan_uni_wait_timeline_v1 != nullptr) {
    b.fast_queue = mf_platform_vulkan_uni_resolve_queue_v1(b.instance, b.queue);
  }
  for (std::uint32_t i = 0U; i < SharedBackendOwner::kEventRingSlots; ++i) {
    if (api->create_event(b.instance, b.context, &b.event_ring[i]) != MF_BACKEND_SUCCESS ||
        b.event_ring[i] == 0U) {
      return nullptr;
    }
  }
  st.init_event_slot_index();
  if (fp != nullptr && fp->query_fastpath_caps != nullptr) {
    mf_backend_fastpath_caps_v1 fp_caps{};
    fp_caps.struct_size = static_cast<std::uint32_t>(sizeof(fp_caps));
    if (fp->query_fastpath_caps(b.instance, 0U, &fp_caps) == MF_BACKEND_SUCCESS &&
        fp_caps.min_buffer_alignment >= 16U) {
      st.ssbo_offset_align = fp_caps.min_buffer_alignment;
    }
  }
  if (mf_platform_vulkan_uni_min_ssbo_offset_alignment_v1 != nullptr) {
    const std::uint64_t ssbo_align =
        mf_platform_vulkan_uni_min_ssbo_offset_alignment_v1(b.instance, 0U);
    if (ssbo_align > 0U) {
      st.ssbo_offset_align = ssbo_align;
    }
  }
  if (mf_platform_vulkan_uni_max_workgroup_count_v1 != nullptr) {
    std::array<std::uint32_t, 3> wg_counts{65535U, 65535U, 65535U};
    if (mf_platform_vulkan_uni_max_workgroup_count_v1(b.instance, 0U, wg_counts.data()) ==
            MF_BACKEND_SUCCESS &&
        wg_counts[0] > 0U && wg_counts[1] > 0U && wg_counts[2] > 0U) {
      st.max_workgroup_count = wg_counts;
    }
  }
  st.ssbo_offset_align_pow2 =
      (st.ssbo_offset_align & (st.ssbo_offset_align - 1U)) == 0U;
  st.ssbo_offset_align_mask = st.ssbo_offset_align - 1U;
  // Persistent HostCached scalar arena: 128-slot content-addressed read-only cache at offset 0
  // (32 KiB, hot in the first dTLB page) followed by the 512-frame x 16-binding event-indexed
  // fallback ring (2 MiB) so high-churn scalars never stall.
  b.scalar_slot_stride = std::max<std::uint64_t>(256U, st.ssbo_offset_align);
  b.scalar_ring_base_offset =
      static_cast<std::uint64_t>(SharedBackendOwner::kScalarCacheSlots) * b.scalar_slot_stride;
  b.scalar_arena_bytes =
      b.scalar_ring_base_offset +
      static_cast<std::uint64_t>(SharedBackendOwner::kScalarRingFrames) * kMaxBindingArguments *
          b.scalar_slot_stride;
  if (fp != nullptr && fp->allocate_memory_ex != nullptr && fp->get_memory_info != nullptr) {
    mf_backend_memory_v1 smem = 0U;
    if (fp->allocate_memory_ex(b.instance, b.context, b.scalar_arena_bytes, b.scalar_slot_stride,
                               MF_BACKEND_MEM_HOST_CACHED, &smem) == MF_BACKEND_SUCCESS &&
        smem != 0U) {
      void* smapped = nullptr;
      std::uint64_t sbda = 0U;
      if (fp->get_memory_info(b.instance, smem, &smapped, &sbda) == MF_BACKEND_SUCCESS &&
          smapped != nullptr) {
        std::memset(smapped, 0, static_cast<std::size_t>(b.scalar_arena_bytes));
        b.scalar_arena = smem;
        b.scalar_arena_mapped = static_cast<std::uint8_t*>(smapped);
        if (b.fast_queue != nullptr && mf_platform_vulkan_uni_query_mem_desc_v1 != nullptr) {
          (void)mf_platform_vulkan_uni_query_mem_desc_v1(b.instance, smem, &b.scalar_arena_desc);
        }
      } else {
        api->free_memory(b.instance, smem);
      }
    }
  }

  // Populate mf_vulkan_capability_profile_v1 for compiler/targets/vulkan target preflight.
  auto& p = st.profile;
  std::memset(&p, 0, sizeof(p));
  p.struct_size = static_cast<std::uint32_t>(sizeof(p));
  p.abi_version = MF_VULKAN_CAPABILITY_ABI_VERSION_1;
  p.status = MF_VULKAN_PROBE_SUCCESS;
  p.api_version = std::max<std::uint32_t>(caps.api_version, MF_VULKAN_API_VERSION_1_3);
  p.driver_version = caps.driver_version;
  p.vendor_id = caps.vendor_id != 0U ? caps.vendor_id : 1U;
  p.device_id = caps.device_id;
  p.device_type = caps.device_type;
  p.queue_family_index = 0U;
  p.queue_count = std::max<std::uint32_t>(caps.compute_queue_count, 1U);
  p.subgroup_size_min = std::max<std::uint32_t>(caps.subgroup_size_min, 32U);
  p.subgroup_size_max = std::max<std::uint32_t>(caps.subgroup_size_max, p.subgroup_size_min);
  p.max_compute_workgroup_invocations =
      std::max<std::uint32_t>(caps.max_workgroup_invocations, kWorkgroupSizeX);
  p.max_compute_workgroup_size[0] = std::max<std::uint32_t>(p.max_compute_workgroup_invocations, 1024U);
  p.max_compute_workgroup_size[1] = 1024U;
  p.max_compute_workgroup_size[2] = 64U;
  p.max_storage_buffer_range = UINT64_C(128) * UINT64_C(1024) * UINT64_C(1024);
  p.max_uniform_buffer_range = UINT64_C(65536);
  p.feature_flags = MF_VULKAN_BASELINE_REQUIRED_FEATURE_FLAGS;
  p.memory_tier_flags = MF_VULKAN_MEMORY_TIER_STAGING;
  p.memory_heap_count = 1U;
  p.memory_type_count = 1U;
  p.device_local_heap_bytes = std::max<std::uint64_t>(caps.device_local_bytes, UINT64_C(1));
  p.host_visible_heap_bytes = std::max<std::uint64_t>(
      caps.rebar_direct_bytes != 0U ? caps.rebar_direct_bytes : caps.device_local_bytes,
      UINT64_C(1));
  std::memcpy(p.device_uuid, dev_info.backend_uuid, sizeof(p.device_uuid));
  if (bytes_all_zero(p.device_uuid, sizeof(p.device_uuid))) {
    p.device_uuid[0] = 0x55U;
  }
  p.driver_uuid[0] = 0x56U;
  p.pipeline_cache_uuid[0] = 0x57U;
  std::memcpy(p.device_name, dev_info.display_name,
              std::min(sizeof(p.device_name) - 1U, sizeof(dev_info.display_name)));
  if (p.device_name[0] == '\0') {
    std::strcpy(p.device_name, "MetaFlux Vulkan-Uni");
  }
  (void)std::snprintf(p.target_environment, sizeof(p.target_environment),
                      "schema=metaflux.vulkan.target.v1;api=%x;vendor=%x;device=%x", p.api_version,
                      p.vendor_id, p.device_id);
  for (std::size_t i = 0U; i < sizeof(p.target_digest); ++i) {
    p.target_digest[i] = static_cast<std::uint8_t>((p.vendor_id + p.device_id + i + 1U) & 0xFFU);
  }
  return candidate;
}

} // namespace metaflux::backend::vulkan

#else // !METAFLUX_EXECUTION_VULKAN_WORKER

namespace metaflux::backend::vulkan {

struct VulkanKernelModule::State final {};
VulkanKernelModule::VulkanKernelModule() : state_(std::make_shared<State>()) {}
VulkanKernelModule::~VulkanKernelModule() = default;
VulkanKernelModule::VulkanKernelModule(VulkanKernelModule&&) noexcept = default;
VulkanKernelModule& VulkanKernelModule::operator=(VulkanKernelModule&&) noexcept = default;
struct VulkanLaunch::State final {};
VulkanLaunch::VulkanLaunch(std::unique_ptr<State> state) : state_(std::move(state)) {}
VulkanLaunch::~VulkanLaunch() = default;
mf_backend_binding_v1 VulkanLaunch::binding() noexcept { return {}; }
mf_backend_launch_v1 VulkanLaunch::request() const noexcept { return {}; }
mf_backend_event_v1 VulkanLaunch::event() const noexcept { return 0U; }
bool VulkanLaunch::complete(std::string&) { return false; }

bool VulkanKernelModule::dispatchable() const noexcept { return false; }

std::string_view VulkanKernelModule::entry_point() const noexcept { return {}; }

struct VulkanExecutionRoute::State final {};
VulkanExecutionRoute::VulkanExecutionRoute() = default;
VulkanExecutionRoute::~VulkanExecutionRoute() = default;
const mf_vulkan_capability_profile_v1& VulkanExecutionRoute::profile() const noexcept {
  static const mf_vulkan_capability_profile_v1 empty{};
  return empty;
}

const std::array<std::uint32_t, 3>& VulkanExecutionRoute::max_workgroup_count() const noexcept {
  static constexpr std::array<std::uint32_t, 3> kDefault{65535U, 65535U, 65535U};
  return kDefault;
}

bool VulkanExecutionRoute::ready() const noexcept { return false; }
std::unique_ptr<VulkanKernelModule> VulkanExecutionRoute::prepare(const VulkanProgram& program,
                                                                  std::string& diagnostic) {
  static_cast<void>(program);
  diagnostic = "vulkan execution route is not built into this daemon";
  return nullptr;
}
bool VulkanExecutionRoute::allocate_device_buffer(std::uint64_t, std::uint64_t, std::uint64_t&,
                                                  void*&, std::uint64_t&) {
  return false;
}
void VulkanExecutionRoute::free_device_buffer(std::uint64_t) noexcept {}
bool VulkanExecutionRoute::register_host_buffer(void*, std::uint64_t, std::uint64_t&,
                                                std::uint64_t&) {
  return false;
}
void VulkanExecutionRoute::unregister_host_buffer(std::uint64_t) noexcept {}
bool VulkanExecutionRoute::lookup_device_buffer(std::uint64_t, void*&,
                                                std::uint64_t&) const noexcept {
  return false;
}
std::uint64_t VulkanExecutionRoute::buffer_map_epoch() const noexcept { return 0U; }
bool VulkanExecutionRoute::lookup_device_buffers_batch(const std::uint64_t*, std::size_t, void**,
                                                       std::uint64_t*,
                                                       std::uint64_t* out_epoch) const noexcept {
  if (out_epoch != nullptr) {
    *out_epoch = 0U;
  }
  return false;
}
std::uint64_t VulkanExecutionRoute::direct_binding_count() const noexcept { return 0U; }
std::uint64_t VulkanExecutionRoute::staged_copy_count() const noexcept { return 0U; }
bool VulkanExecutionRoute::submit_async(VulkanKernelModule&, std::span<const VulkanLaunchBuffer>,
                                        std::uint32_t, std::uint32_t, VulkanAsyncTicket&,
                                        std::string& diagnostic, std::uint32_t, std::uint32_t) {
  diagnostic = "vulkan execution route is not built into this daemon";
  return false;
}
bool VulkanExecutionRoute::prepare_fast_dispatch(VulkanKernelModule&,
                                                 std::span<const VulkanLaunchBuffer>, std::uint32_t,
                                                 std::uint32_t, VulkanPreparedFastDispatch& out,
                                                 std::uint32_t, std::uint32_t) noexcept {
  out.valid = false;
  return false;
}
bool VulkanExecutionRoute::submit_prepared_async(const VulkanPreparedFastDispatch&,
                                                 VulkanAsyncTicket&, bool) noexcept {
  return false;
}
void VulkanExecutionRoute::poll_and_preopen_next_slot() noexcept {}
bool VulkanExecutionRoute::submit_async_batch(std::span<const VulkanBatchDispatch>,
                                              std::span<VulkanAsyncTicket>,
                                              std::string& diagnostic) {
  diagnostic = "vulkan execution route is not built into this daemon";
  return false;
}
void VulkanExecutionRoute::begin_submit_batch() noexcept {}
void VulkanExecutionRoute::end_submit_batch() noexcept {}
void* VulkanExecutionRoute::begin_active_thread_batch() noexcept { return nullptr; }
void VulkanExecutionRoute::end_active_thread_batch(void*) noexcept {}
extern "C" void* mf_vulkan_worker_begin_active_route_batch_v1(void) { return nullptr; }
extern "C" void mf_vulkan_worker_end_active_route_batch_v1(void*) {}
bool VulkanExecutionRoute::submit_async_with_bda_table(VulkanKernelModule&,
                                                       std::span<const VulkanLaunchBuffer>,
                                                       std::uint32_t, std::uint32_t,
                                                       std::span<const VulkanBdaTablePatch>,
                                                       VulkanAsyncTicket&,
                                                       std::string& diagnostic, std::uint32_t,
                                                       std::uint32_t) {
  diagnostic = "vulkan execution route is not built into this daemon";
  return false;
}
bool VulkanExecutionRoute::flush_async(std::string& diagnostic) {
  diagnostic = "vulkan execution route is not built into this daemon";
  return false;
}
const std::uint32_t* VulkanExecutionRoute::host_fence_ptr() const noexcept { return nullptr; }
bool VulkanExecutionRoute::fast_ticket_timeline_u32(std::uint64_t, std::uint32_t&) noexcept {
  return false;
}
bool VulkanExecutionRoute::poll_ticket(const VulkanAsyncTicket&, bool&) const noexcept {
  return false;
}
bool VulkanExecutionRoute::wait_ticket(const VulkanAsyncTicket&, std::uint64_t) noexcept {
  return false;
}
bool VulkanExecutionRoute::synchronize(std::uint64_t) noexcept { return false; }
std::unique_ptr<VulkanLaunch> VulkanExecutionRoute::prepare_launch(
    VulkanKernelModule& module, std::span<const VulkanLaunchBuffer> buffers,
    std::uint32_t element_count, std::string& diagnostic, std::uint32_t grid_y,
    std::uint32_t grid_z) {
  static_cast<void>(module);
  static_cast<void>(buffers);
  static_cast<void>(element_count);
  static_cast<void>(diagnostic);
  static_cast<void>(grid_y);
  static_cast<void>(grid_z);
  return nullptr;
}

std::shared_ptr<VulkanExecutionRoute> create_vulkan_execution_route() { return nullptr; }

} // namespace metaflux::backend::vulkan

#endif
