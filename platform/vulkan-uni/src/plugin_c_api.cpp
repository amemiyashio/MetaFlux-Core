#include "metaflux/platform/vulkan_uni.h"
#include "metaflux/backend/collective_ops.hpp"
#include "metaflux/platform/amd_power.h"

#include "slot_table.hpp"
#include "uni_device.hpp"
#include "uni_memory.hpp"
#include "uni_pipeline.hpp"
#include "uni_queue.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace {

namespace vu = metaflux::platform::vulkan_uni;

constexpr std::uint64_t kCapabilities = MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY |
                                        MF_BACKEND_CAP_EVENTS | MF_BACKEND_CAP_METRICS;
constexpr std::size_t kPackedArgRecordSize = 48U;
constexpr std::uint64_t kDefaultTimeoutNs = UINT64_C(10000000000);
constexpr VkDeviceSize kStagingChunkBytes = 4ULL * 1024ULL * 1024ULL;
constexpr VkDeviceSize kSmallH2DCoalesceMaxBytes = 64ULL * 1024ULL;
constexpr VkDeviceSize kStagingPackAlign = 16ULL;
constexpr mf_backend_memory_v1 kStagingReadSentinel = UINT64_MAX - 1ULL;
// For large D2H reads from non-cached write-combining ReBAR VRAM, DMA via
// HOST_CACHED staging avoids slow WC scalar CPU reads (~0.4 GB/s -> 15+ GB/s).
constexpr VkDeviceSize kCachedReadbackThreshold = 256ULL * 1024ULL;

struct StagingSlotTicket {
  mf_backend_queue_v1 queue_id = 0U;
  std::uint64_t timeline = 0U;
  bool cpu_done = false;
};

struct ContextRecord {
  std::uint32_t device_index = 0U;
  std::shared_ptr<vu::UniDevice> device;
  std::unique_ptr<vu::UniMemoryPool> memory_pool;
  std::mutex staging_copy_mutex;
  std::array<StagingSlotTicket, vu::kStagingRingSlots> staging_slots{};
  std::uint32_t next_staging_slot = 0U;
  VkDeviceSize staging_slot_capacity = 0U;

  ~ContextRecord() {
    if (memory_pool) {
      memory_pool->destroy_all();
      memory_pool.reset();
    }
    device.reset();
  }
};

struct QueueRecord {
  mf_backend_context_v1 context_id = 0U;
  std::unique_ptr<vu::UniQueue> queue;
  std::atomic<std::uint32_t> watchdog_state{MF_BACKEND_WATCHDOG_DISARMED};
  std::atomic<std::uint64_t> watchdog_armed_ns{0U};
  std::atomic<std::uint64_t> watchdog_timeout_ns{0U};
};

using MemoryRecord = vu::UniMemoryRecord;

struct CommOpRecord {
  mf_backend_context_v1 context_id = 0U;
  mf_backend_queue_v1 queue_id = 0U;
  std::uint64_t timeline = 0U;
  mf_backend_status_v1 status = MF_BACKEND_SUCCESS;
};

std::uint64_t monotonic_now_ns() noexcept {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count());
}

struct EventRecord {
  mf_backend_context_v1 context_id = 0U;
  std::atomic<mf_backend_queue_v1> queue_id{0U};
  std::atomic<std::uint64_t> timeline{0U};

  explicit EventRecord(mf_backend_context_v1 ctx) noexcept : context_id(ctx) {}
};

struct ModuleRecord {
  mf_backend_context_v1 context_id = 0U;
  std::uint32_t device_index = 0U;
  std::unique_ptr<vu::UniPipeline> pipeline;
};

struct GraphRecord {
  mf_backend_context_v1 context_id = 0U;
  std::unique_ptr<vu::UniGraph> graph;
};

struct PowerControllerDeleter {
  void operator()(mf_amd_power_controller_t* ctrl) const noexcept {
    mf_amd_power_destroy(ctrl);
  }
};

inline void rw_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#elif defined(__aarch64__)
  __asm__ volatile("yield" ::: "memory");
#endif
}

struct SharedStripedMutex {
  static constexpr std::size_t kStripes = 8U;
  static constexpr std::uint32_t kWriterBit = UINT32_C(0x80000000);
  static constexpr std::uint32_t kReaderMask = ~kWriterBit;

  struct alignas(64) Stripe {
    std::atomic<std::uint32_t> state{0U};
  };
  std::array<Stripe, kStripes> stripes{};
  std::mutex writer_mutex;

  [[gnu::always_inline]] static std::size_t current_stripe() noexcept {
    // Derive stripe from thread stack address (spaced >= 2 MiB apart) to avoid
    // shared-library __tls_get_addr PLT calls on every submission.
    char stack_tag = 0;
    const auto addr = reinterpret_cast<std::uintptr_t>(&stack_tag);
    return ((addr >> 16U) ^ (addr >> 22U)) & (kStripes - 1U);
  }

  [[gnu::always_inline]] void lock_shared_at(std::size_t s) noexcept {
    auto& st = stripes[s].state;
    const std::uint32_t prev = st.fetch_add(1U, std::memory_order_acquire);
    if (__builtin_expect((prev & kWriterBit) == 0U, 1)) {
      return;
    }
    st.fetch_sub(1U, std::memory_order_release);
    for (std::uint32_t spins = 0U;; ++spins) {
      std::uint32_t cur = st.load(std::memory_order_relaxed);
      if ((cur & kWriterBit) == 0U &&
          st.compare_exchange_weak(cur, cur + 1U, std::memory_order_acquire,
                                   std::memory_order_relaxed)) {
        return;
      }
      if (spins < 64U) {
        rw_cpu_relax();
      } else {
        std::this_thread::yield();
      }
    }
  }
  [[gnu::always_inline]] void unlock_shared_at(std::size_t s) noexcept {
    stripes[s].state.fetch_sub(1U, std::memory_order_release);
  }
  void lock_shared() noexcept { lock_shared_at(current_stripe()); }
  void unlock_shared() noexcept { unlock_shared_at(current_stripe()); }
  void lock() noexcept {
    writer_mutex.lock();
    for (std::size_t i = 0U; i < kStripes; ++i) {
      auto& st = stripes[i].state;
      st.fetch_or(kWriterBit, std::memory_order_acq_rel);
      for (std::uint32_t spins = 0U; (st.load(std::memory_order_acquire) & kReaderMask) != 0U;
           ++spins) {
        if (spins < 64U) {
          rw_cpu_relax();
        } else {
          std::this_thread::yield();
        }
      }
    }
  }
  void unlock() noexcept {
    for (std::size_t i = kStripes; i-- > 0U;) {
      stripes[i].state.fetch_and(~kWriterBit, std::memory_order_release);
    }
    writer_mutex.unlock();
  }
};

struct VulkanUniInstance {
  SharedStripedMutex table_mutex;
  std::shared_ptr<vu::UniInstance> uni;
  std::vector<std::unique_ptr<mf_amd_power_controller_t, PowerControllerDeleter>> power_controllers;
  vu::SlotTable<std::unique_ptr<ContextRecord>> contexts;
  vu::SlotTable<std::unique_ptr<QueueRecord>> queues;
  vu::SlotTable<MemoryRecord> memories;
  vu::SlotTable<std::unique_ptr<EventRecord>> events;
  vu::SlotTable<std::unique_ptr<ModuleRecord>> modules;
  vu::SlotTable<std::unique_ptr<GraphRecord>> graphs;
  vu::SlotTable<CommOpRecord> comm_ops;

  ~VulkanUniInstance() {
    std::unique_lock lock(table_mutex);
    // Drain all queues first so cross-queue timeline semaphore waits retire before any queue teardown.
    queues.for_each([](std::uint64_t, std::unique_ptr<QueueRecord>& qrec) {
      if (qrec && qrec->queue) {
        (void)qrec->queue->wait_idle_for_destroy(kDefaultTimeoutNs);
      }
    });
    comm_ops.clear();
    events.clear();
    queues.clear();  // Destroys all queues before graphs/modules/memories.
    graphs.clear();  // Safe: all queues drained.
    modules.clear();
    memories.for_each([this](std::uint64_t, MemoryRecord& mrec) {
      auto* crec = contexts.find(mrec.context_id);
      if (crec != nullptr && *crec && (*crec)->memory_pool) {
        (*crec)->memory_pool->free(mrec.alloc);
      }
    });
    memories.clear();
    contexts.clear();
    power_controllers.clear(); // RAII restore any mutated AMD power/DPM/ACPI states.
    uni.reset();
  }
};

struct InstanceRegistry {
  SharedStripedMutex mutex;
  vu::SlotTable<std::shared_ptr<VulkanUniInstance>> instances;
};

InstanceRegistry& instance_registry() {
  // Immortal registry avoids invoking Vulkan destroy APIs during C++ static teardown
  // (after validation layer static dispatch tables are destroyed). Callers that own an
  // explicit lifecycle call vuni_destroy_instance() to release all Vulkan handles.
  static auto* reg = new InstanceRegistry();
  return *reg;
}

struct StripedSharedLockGuard {
  SharedStripedMutex& mutex;
  std::size_t stripe;

  [[gnu::always_inline]] StripedSharedLockGuard(SharedStripedMutex& m, std::size_t s) noexcept
      : mutex(m), stripe(s) {
    mutex.lock_shared_at(stripe);
  }
  [[gnu::always_inline]] ~StripedSharedLockGuard() noexcept { mutex.unlock_shared_at(stripe); }
  StripedSharedLockGuard(const StripedSharedLockGuard&) = delete;
  StripedSharedLockGuard& operator=(const StripedSharedLockGuard&) = delete;
};

struct InstanceReadGuard {
  std::size_t stripe = SharedStripedMutex::current_stripe();
  VulkanUniInstance* ptr = nullptr;

  [[gnu::always_inline]] explicit InstanceReadGuard(mf_backend_instance_v1 id) noexcept {
    auto& reg = instance_registry();
    reg.mutex.lock_shared_at(stripe);
    const auto* found = reg.instances.find(id);
    ptr = (found != nullptr) ? found->get() : nullptr;
  }
  [[gnu::always_inline]] ~InstanceReadGuard() noexcept {
    instance_registry().mutex.unlock_shared_at(stripe);
  }
  InstanceReadGuard(const InstanceReadGuard&) = delete;
  InstanceReadGuard& operator=(const InstanceReadGuard&) = delete;
  explicit operator bool() const noexcept { return ptr != nullptr; }
  VulkanUniInstance* operator->() const noexcept { return ptr; }
  VulkanUniInstance& operator*() const noexcept { return *ptr; }
};

std::shared_ptr<VulkanUniInstance> lookup_instance(mf_backend_instance_v1 id) {
  auto& reg = instance_registry();
  std::shared_lock lock(reg.mutex);
  const auto* found = reg.instances.find(id);
  return found != nullptr ? *found : nullptr;
}

void flush_non_coherent_staging(const vu::UniDevice& dev, const vu::StagingRing& ring,
                                VkDeviceSize offset, VkDeviceSize size, bool invalidate) noexcept {
  if (ring.is_coherent || ring.memory == VK_NULL_HANDLE || size == 0U) {
    return;
  }
  const VkDeviceSize atom = std::max<VkDeviceSize>(1U, dev.info().non_coherent_atom_size);
  const VkDeviceSize aligned_off = (offset / atom) * atom;
  const VkDeviceSize end = offset + size;
  const VkDeviceSize aligned_end =
      std::min(((end + atom - 1U) / atom) * atom, ring.total_size);
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = ring.memory;
  range.offset = aligned_off;
  range.size = aligned_end - aligned_off;
  if (invalidate) {
    (void)dev.ddisp().invalidate_mapped_memory_ranges(dev.handle(), 1U, &range);
  } else {
    (void)dev.ddisp().flush_mapped_memory_ranges(dev.handle(), 1U, &range);
  }
}

VkDeviceSize align_up_dev_size(VkDeviceSize val, VkDeviceSize align) noexcept {
  const VkDeviceSize mask = align - 1U;
  return (val + mask) & ~mask;
}

mf_backend_status_v1 wait_staging_slot_locked(VulkanUniInstance& inst, ContextRecord& crec,
                                              std::uint32_t slot_index,
                                              mf_backend_queue_v1 consumer_queue_id) noexcept {
  auto& ticket = crec.staging_slots[slot_index];
  if (ticket.timeline == 0U || ticket.queue_id == 0U) {
    ticket = {};
    return MF_BACKEND_SUCCESS;
  }
  const bool cross_queue = (ticket.queue_id != consumer_queue_id);
  if (!cross_queue && ticket.cpu_done) {
    return MF_BACKEND_SUCCESS;
  }
  auto* q_ptr = inst.queues.find(ticket.queue_id);
  if (q_ptr != nullptr && *q_ptr && (*q_ptr)->queue) {
    // Cross-queue reuse of the shared staging ring requires a real Vulkan timeline
    // semaphore host retirement (not just user-space fence_mapped_ polling) for
    // strict spec compliance and syncval happens-before tracking.
    const auto wait_st =
        cross_queue ? (*q_ptr)->queue->ensure_retired(ticket.timeline, kDefaultTimeoutNs)
                    : (*q_ptr)->queue->wait_timeline(ticket.timeline, kDefaultTimeoutNs);
    if (wait_st != MF_BACKEND_SUCCESS) {
      return wait_st;
    }
  }
  ticket = {};
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 ensure_staging_ring_locked(VulkanUniInstance& inst, ContextRecord& crec,
                                                VkDeviceSize want_slot,
                                                vu::StagingRing& out_ring) noexcept {
  if (want_slot > crec.staging_slot_capacity) {
    for (std::uint32_t s = 0U; s < vu::kStagingRingSlots; ++s) {
      const auto wst = wait_staging_slot_locked(inst, crec, s, 0U);
      if (wst != MF_BACKEND_SUCCESS) {
        return wst;
      }
    }
  }
  const auto st = crec.memory_pool->ensure_staging_ring(want_slot, out_ring);
  if (st == MF_BACKEND_SUCCESS) {
    crec.staging_slot_capacity = out_ring.slot_size;
  }
  return st;
}

mf_backend_status_v1 copy_via_staging_h2d(VulkanUniInstance& inst, mf_backend_queue_v1 queue_id,
                                          vu::UniQueue& queue, ContextRecord& crec,
                                          const std::uint8_t* host_src,
                                          mf_backend_memory_v1 dst_handle,
                                          const vu::UniAllocation& dst, VkDeviceSize dst_off,
                                          VkDeviceSize total_bytes, bool async_mode,
                                          std::uint64_t* out_timeline) noexcept {
  std::lock_guard staging_lock(crec.staging_copy_mutex);
  vu::StagingRing ring{};
  const VkDeviceSize want_slot = std::min<VkDeviceSize>(total_bytes, kStagingChunkBytes);
  const auto st = ensure_staging_ring_locked(inst, crec, want_slot, ring);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }

  std::uint64_t last_tl = 0U;
  VkDeviceSize copied = 0U;

  while (copied < total_bytes) {
    const std::uint32_t s = crec.next_staging_slot % vu::kStagingRingSlots;
    crec.next_staging_slot = (s + 1U) % vu::kStagingRingSlots;
    const auto wst = wait_staging_slot_locked(inst, crec, s, queue_id);
    if (wst != MF_BACKEND_SUCCESS) {
      return wst;
    }

    const VkDeviceSize chunk = std::min(total_bytes - copied, ring.slot_size);
    const VkDeviceSize slot_off = ring.slot_offset(s);
    std::memcpy(ring.slot_mapped(s), host_src + copied, static_cast<std::size_t>(chunk));
    flush_non_coherent_staging(*crec.device, ring, slot_off, chunk, false);

    std::uint64_t tl = 0U;
    const auto rec_st = queue.record_buffer_copy(ring.buffer, slot_off, dst.buffer,
                                                 dst.offset + dst_off + copied, chunk,
                                                 kStagingReadSentinel, dst_handle, &tl);
    if (rec_st != MF_BACKEND_SUCCESS) {
      return rec_st;
    }
    const auto fl_st = queue.flush();
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }

    crec.staging_slots[s] = StagingSlotTicket{queue_id, tl, false};
    last_tl = tl;
    copied += chunk;
  }

  if (!async_mode && last_tl != 0U) {
    const auto wait_st = queue.wait_timeline(last_tl, kDefaultTimeoutNs);
    if (wait_st != MF_BACKEND_SUCCESS) {
      return wait_st;
    }
    for (auto& ticket : crec.staging_slots) {
      if (ticket.queue_id == queue_id && ticket.timeline <= last_tl) {
        ticket.cpu_done = true;
      }
    }
  }
  if (out_timeline != nullptr) {
    *out_timeline = last_tl;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 copy_via_staging_d2h(VulkanUniInstance& inst, mf_backend_queue_v1 queue_id,
                                          vu::UniQueue& queue, ContextRecord& crec,
                                          mf_backend_memory_v1 src_handle,
                                          const vu::UniAllocation& src, VkDeviceSize src_off,
                                          std::uint8_t* host_dst,
                                          VkDeviceSize total_bytes) noexcept {
  std::lock_guard staging_lock(crec.staging_copy_mutex);
  vu::StagingRing ring{};
  const VkDeviceSize want_slot = std::min<VkDeviceSize>(total_bytes, kStagingChunkBytes);
  const auto st = ensure_staging_ring_locked(inst, crec, want_slot, ring);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }

  struct PendingSlot {
    std::uint32_t slot = 0U;
    VkDeviceSize host_off = 0U;
    VkDeviceSize bytes = 0U;
    std::uint64_t timeline = 0U;
  };
  std::array<PendingSlot, vu::kStagingRingSlots> pending{};
  std::uint32_t head = 0U;
  std::uint32_t tail = 0U;
  std::uint32_t inflight = 0U;
  VkDeviceSize issued = 0U;

  while (issued < total_bytes || inflight > 0U) {
    while (issued < total_bytes && inflight < vu::kStagingRingSlots) {
      const std::uint32_t s = crec.next_staging_slot % vu::kStagingRingSlots;
      crec.next_staging_slot = (s + 1U) % vu::kStagingRingSlots;
      const auto wst = wait_staging_slot_locked(inst, crec, s, queue_id);
      if (wst != MF_BACKEND_SUCCESS) {
        return wst;
      }

      const VkDeviceSize chunk = std::min(total_bytes - issued, ring.slot_size);
      const VkDeviceSize slot_off = ring.slot_offset(s);
      std::uint64_t tl = 0U;
      const auto rec_st = queue.record_buffer_copy(src.buffer, src.offset + src_off + issued,
                                                   ring.buffer, slot_off, chunk, src_handle, 0U,
                                                   &tl);
      if (rec_st != MF_BACKEND_SUCCESS) {
        return rec_st;
      }
      const auto fl_st = queue.flush();
      if (fl_st != MF_BACKEND_SUCCESS) {
        return fl_st;
      }
      crec.staging_slots[s] = StagingSlotTicket{queue_id, tl, false};
      pending[tail] = PendingSlot{s, issued, chunk, tl};
      tail = (tail + 1U) % vu::kStagingRingSlots;
      ++inflight;
      issued += chunk;
    }

    const PendingSlot item = pending[head];
    head = (head + 1U) % vu::kStagingRingSlots;
    --inflight;

    const auto wait_st = queue.wait_timeline(item.timeline, kDefaultTimeoutNs);
    if (wait_st != MF_BACKEND_SUCCESS) {
      return wait_st;
    }
    if (crec.staging_slots[item.slot].queue_id == queue_id &&
        crec.staging_slots[item.slot].timeline == item.timeline) {
      crec.staging_slots[item.slot].cpu_done = true;
    }
    flush_non_coherent_staging(*crec.device, ring, ring.slot_offset(item.slot), item.bytes, true);
    std::memcpy(host_dst + item.host_off, ring.slot_mapped(item.slot),
                static_cast<std::size_t>(item.bytes));
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 copy_coalesced_small_h2d(VulkanUniInstance& inst, mf_backend_queue_v1 queue_id,
                                              vu::UniQueue& queue, ContextRecord& crec,
                                              const mf_backend_copy_v1* copies,
                                              std::uint32_t begin_idx, std::uint32_t end_idx,
                                              std::uint64_t* out_timeline) noexcept {
  std::lock_guard staging_lock(crec.staging_copy_mutex);
  vu::StagingRing ring{};
  const auto st = ensure_staging_ring_locked(inst, crec, kStagingChunkBytes, ring);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }

  std::uint64_t last_tl = 0U;
  std::uint32_t idx = begin_idx;
  while (idx < end_idx) {
    const std::uint32_t s = crec.next_staging_slot % vu::kStagingRingSlots;
    crec.next_staging_slot = (s + 1U) % vu::kStagingRingSlots;
    const auto wst = wait_staging_slot_locked(inst, crec, s, queue_id);
    if (wst != MF_BACKEND_SUCCESS) {
      return wst;
    }

    const VkDeviceSize slot_off = ring.slot_offset(s);
    std::uint8_t* slot_ptr = ring.slot_mapped(s);
    VkDeviceSize cursor = 0U;
    std::uint32_t packed_end = idx;
    std::uint64_t batch_tl = 0U;

    while (packed_end < end_idx) {
      const auto& c = copies[packed_end];
      const VkDeviceSize aligned_off = align_up_dev_size(cursor, kStagingPackAlign);
      if (aligned_off + c.byte_count > ring.slot_size) {
        break;
      }
      const auto* dst_rec = inst.memories.find(c.destination);
      if (dst_rec == nullptr) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      const auto* src_ptr =
          reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(c.source)) +
          c.source_offset;
      std::memcpy(slot_ptr + aligned_off, src_ptr, static_cast<std::size_t>(c.byte_count));
      cursor = aligned_off + c.byte_count;
      ++packed_end;
    }

    if (packed_end == idx) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    flush_non_coherent_staging(*crec.device, ring, slot_off, cursor, false);

    VkDeviceSize replay_cursor = 0U;
    for (std::uint32_t k = idx; k < packed_end; ++k) {
      const auto& c = copies[k];
      const VkDeviceSize aligned_off = align_up_dev_size(replay_cursor, kStagingPackAlign);
      const auto* dst_rec = inst.memories.find(c.destination);
      const auto rec_st = queue.record_buffer_copy(
          ring.buffer, slot_off + aligned_off, dst_rec->alloc.buffer,
          dst_rec->alloc.offset + c.destination_offset, c.byte_count, kStagingReadSentinel,
          c.destination, &batch_tl);
      if (rec_st != MF_BACKEND_SUCCESS) {
        return rec_st;
      }
      replay_cursor = aligned_off + c.byte_count;
    }

    const auto fl_st = queue.flush();
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
    crec.staging_slots[s] = StagingSlotTicket{queue_id, batch_tl, false};
    last_tl = batch_tl;
    idx = packed_end;
  }

  if (out_timeline != nullptr) {
    *out_timeline = last_tl;
  }
  return MF_BACKEND_SUCCESS;
}

void drain_context_queues_locked(VulkanUniInstance& inst, mf_backend_context_v1 context_id) noexcept {
  inst.queues.for_each([context_id](std::uint64_t, std::unique_ptr<QueueRecord>& qrec) {
    if (qrec && qrec->context_id == context_id && qrec->queue) {
      (void)qrec->queue->wait_idle_for_destroy(kDefaultTimeoutNs);
    }
  });
}

extern "C" {

mf_backend_status_v1 vuni_create_instance(const mf_backend_host_api_v1* host_api,
                                          mf_backend_instance_v1* out_instance) {
  if (host_api == nullptr || out_instance == nullptr ||
      host_api->abi_version != MF_BACKEND_ABI_VERSION_1 ||
      host_api->struct_size < sizeof(mf_backend_host_api_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_instance = 0U;
  try {
    auto inst = std::make_shared<VulkanUniInstance>();
    auto uni = std::make_shared<vu::UniInstance>();
    if (uni->initialize(nullptr)) {
      inst->uni = std::move(uni);
      const auto& devs = inst->uni->devices();
      inst->power_controllers.reserve(devs.size());
      for (const auto& dinfo : devs) {
        mf_amd_power_device_selector_t sel{};
        sel.vendor_id = dinfo.caps.vendor_id;
        sel.device_id = dinfo.caps.device_id;
        sel.is_integrated_apu = (dinfo.caps.device_type == 1U) ? 1U : 0U;
        sel.drm_render_minor = dinfo.has_drm_props ? dinfo.drm_render_minor : -1;
        sel.drm_card_index = -1;
        sel.has_pci_bdf = dinfo.has_pci_bus_info ? 1U : 0U;
        sel.pci_domain = dinfo.pci_domain;
        sel.pci_bus = dinfo.pci_bus;
        sel.pci_device = dinfo.pci_device;
        sel.pci_function = dinfo.pci_function;
        sel.is_kfd_backend = 0U;
        std::unique_ptr<mf_amd_power_controller_t, PowerControllerDeleter> ctrl(
            mf_amd_power_create(&sel));
        if (ctrl) {
          mf_power_caps_v1 pcaps{};
          pcaps.struct_size = static_cast<std::uint32_t>(sizeof(pcaps));
          if (mf_amd_power_query_caps(ctrl.get(), &pcaps) == MF_BACKEND_SUCCESS) {
            mf_power_policy_v1 env_pol{};
            if (mf_amd_power_resolve_from_environment(&pcaps, 0U, nullptr, nullptr, &env_pol) ==
                    MF_BACKEND_SUCCESS &&
                (env_pol.mode != MF_POWER_MODE_AUTO ||
                 (env_pol.flags & MF_POWER_FLAG_EXPLICIT_SPIN_US) != 0U ||
                 env_pol.batch_coalesce_limit != 512U)) {
              (void)mf_amd_power_apply_policy(ctrl.get(), &env_pol, nullptr);
            }
          }
        }
        inst->power_controllers.push_back(std::move(ctrl));
      }
    }
    auto& reg = instance_registry();
    std::unique_lock lock(reg.mutex);
    const mf_backend_instance_v1 id = reg.instances.emplace(std::move(inst));
    *out_instance = id;
    return MF_BACKEND_SUCCESS;
  } catch (...) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }
}

void vuni_destroy_instance(mf_backend_instance_v1 instance) {
  std::shared_ptr<VulkanUniInstance> owned;
  {
    auto& reg = instance_registry();
    std::unique_lock lock(reg.mutex);
    auto* found = reg.instances.find(instance);
    if (found == nullptr) {
      return;
    }
    owned = std::move(*found);
    reg.instances.erase(instance);
  }
}

mf_backend_status_v1 vuni_enumerate_devices(mf_backend_instance_v1 instance,
                                            std::uint32_t* inout_count,
                                            mf_backend_device_info_v1* devices) {
  auto inst = lookup_instance(instance);
  if (!inst || inout_count == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  const std::uint32_t total =
      inst->uni ? static_cast<std::uint32_t>(inst->uni->devices().size()) : 0U;
  if (devices == nullptr) {
    *inout_count = total;
    return MF_BACKEND_SUCCESS;
  }
  const std::uint32_t to_write = std::min(total, *inout_count);
  for (std::uint32_t i = 0U; i < to_write; ++i) {
    const auto& src = inst->uni->devices()[i];
    auto& dst = devices[i];
    std::memset(&dst, 0, sizeof(dst));
    dst.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_device_info_v1));
    dst.backend_device_index = i;
    dst.capability_bits = kCapabilities;
    dst.memory_capacity_bytes = src.caps.device_local_bytes;
    const std::uint32_t api_maj = VK_API_VERSION_MAJOR(src.caps.api_version);
    const std::uint32_t api_min = VK_API_VERSION_MINOR(src.caps.api_version);
    dst.virtual_compute_capability = api_maj * 100U + api_min * 10U;
    std::memcpy(dst.backend_uuid, src.device_uuid.data(), sizeof(dst.backend_uuid));
    const std::size_t n = std::min(src.name.size(), sizeof(dst.display_name) - 1U);
    std::memcpy(dst.display_name, src.name.data(), n);
  }
  *inout_count = to_write;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_query_device_caps(mf_backend_instance_v1 instance,
                                            std::uint32_t device_index,
                                            mf_backend_vulkan_uni_device_caps_v1* out_caps) {
  auto inst = lookup_instance(instance);
  if (!inst || out_caps == nullptr ||
      out_caps->struct_size < sizeof(mf_backend_vulkan_uni_device_caps_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (!inst->uni || inst->uni->devices().empty()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (device_index >= inst->uni->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_caps = inst->uni->devices()[device_index].caps;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_query_fastpath_caps(mf_backend_instance_v1 instance,
                                              std::uint32_t device_index,
                                              mf_backend_fastpath_caps_v1* out_caps) {
  auto inst = lookup_instance(instance);
  if (!inst || out_caps == nullptr ||
      out_caps->struct_size < sizeof(mf_backend_fastpath_caps_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (!inst->uni || inst->uni->devices().empty()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (device_index >= inst->uni->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto& dev = inst->uni->devices()[device_index];
  std::memset(out_caps, 0, sizeof(*out_caps));
  out_caps->struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_fastpath_caps_v1));
  out_caps->preferred_subgroup_size = dev.caps.preferred_subgroup_size;
  out_caps->max_push_constants_bytes = dev.caps.max_push_constants_bytes;
  out_caps->max_shared_memory_bytes = dev.caps.max_shared_memory_bytes;
  std::uint64_t flags = MF_FASTPATH_CAP_HOST_MAPPED | MF_FASTPATH_CAP_DEVICE_LOCAL |
                        MF_FASTPATH_CAP_GRAPH_CAPTURE | MF_FASTPATH_CAP_QUEUE_WAIT_EVENT |
                        MF_FASTPATH_CAP_BATCH_COPY | MF_FASTPATH_CAP_RAW_DISPATCH;
  if ((dev.caps.capability_flags & MF_VULKAN_UNI_CAP_REBAR_UNIFIED) != 0U) {
    flags |= MF_FASTPATH_CAP_REBAR_UNIFIED;
  }
  if ((dev.caps.capability_flags & MF_VULKAN_UNI_CAP_TRANSFER_QUEUE) != 0U) {
    flags |= MF_FASTPATH_CAP_TRANSFER_QUEUE;
  }
  if ((dev.caps.capability_flags & MF_VULKAN_UNI_CAP_EXT_HOST_MEMORY) != 0U) {
    flags |= MF_FASTPATH_CAP_HOST_IMPORT;
  }
  out_caps->capability_flags = flags;
  out_caps->min_buffer_alignment =
      std::max<std::uint64_t>(256ULL, dev.min_storage_buffer_offset_alignment);
  out_caps->min_host_import_alignment = dev.min_imported_host_pointer_alignment;
  out_caps->device_local_bytes = dev.caps.device_local_bytes;
  out_caps->host_visible_bytes = dev.caps.rebar_direct_bytes;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_create_context(mf_backend_instance_v1 instance, std::uint32_t device_index,
                                         mf_backend_context_v1* out_context) {
  auto inst = lookup_instance(instance);
  if (!inst || out_context == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_context = 0U;
  std::unique_lock lock(inst->table_mutex);
  if (!inst->uni || inst->uni->devices().empty()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (device_index >= inst->uni->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  auto crec = std::make_unique<ContextRecord>();
  crec->device_index = device_index;
  crec->device = std::make_shared<vu::UniDevice>(inst->uni, device_index);
  const auto st = crec->device->initialize();
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  crec->memory_pool = std::make_unique<vu::UniMemoryPool>(*crec->device);

  *out_context = inst->contexts.emplace(std::move(crec));
  return MF_BACKEND_SUCCESS;
}

void vuni_destroy_context(mf_backend_instance_v1 instance, mf_backend_context_v1 context) {
  auto inst = lookup_instance(instance);
  if (!inst || context == 0U) {
    return;
  }
  std::unique_lock lock(inst->table_mutex);
  auto* crec_ptr = inst->contexts.find(context);
  if (crec_ptr == nullptr) {
    return;
  }

  drain_context_queues_locked(*inst, context);
  inst->comm_ops.erase_if(
      [context](std::uint64_t, const CommOpRecord& op) { return op.context_id == context; });
  inst->events.erase_if([context](std::uint64_t, const std::unique_ptr<EventRecord>& e) {
    return e && e->context_id == context;
  });
  inst->queues.erase_if([context](std::uint64_t, const std::unique_ptr<QueueRecord>& q) {
    return q && q->context_id == context;
  });
  inst->graphs.erase_if([context](std::uint64_t, const std::unique_ptr<GraphRecord>& g) {
    return g && g->context_id == context;
  });
  inst->modules.erase_if([context](std::uint64_t, const std::unique_ptr<ModuleRecord>& m) {
    return m && m->context_id == context;
  });
  inst->memories.erase_if([context, crec_ptr](std::uint64_t, MemoryRecord& mrec) {
    if (mrec.context_id != context) {
      return false;
    }
    if (*crec_ptr && (*crec_ptr)->memory_pool) {
      (*crec_ptr)->memory_pool->free(mrec.alloc);
    }
    return true;
  });
  inst->contexts.erase(context);
}

mf_backend_status_v1 create_queue_internal(mf_backend_instance_v1 instance,
                                           mf_backend_context_v1 context,
                                           vu::UniQueue::QueueKind kind,
                                           mf_backend_queue_v1* out_queue) {
  auto inst = lookup_instance(instance);
  if (!inst || out_queue == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_queue = 0U;
  std::unique_lock lock(inst->table_mutex);
  auto* crec = inst->contexts.find(context);
  if (crec == nullptr || !(*crec)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  auto qrec = std::make_unique<QueueRecord>();
  qrec->context_id = context;
  qrec->queue = std::make_unique<vu::UniQueue>(*(*crec)->device);
  const auto st = qrec->queue->initialize(kind);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  const std::uint32_t dev_idx = (*crec)->device_index;
  if (dev_idx < inst->power_controllers.size() && inst->power_controllers[dev_idx]) {
    mf_power_policy_v1 cur_pol{};
    cur_pol.struct_size = static_cast<std::uint32_t>(sizeof(cur_pol));
    if (mf_amd_power_get_policy(inst->power_controllers[dev_idx].get(), &cur_pol) ==
        MF_BACKEND_SUCCESS) {
      qrec->queue->apply_power_runtime_hints(cur_pol.wait_policy, cur_pol.spin_threshold_us,
                                             cur_pol.batch_coalesce_limit,
                                             cur_pol.inter_batch_pace_us);
    }
  }

  *out_queue = inst->queues.emplace(std::move(qrec));
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_create_queue(mf_backend_instance_v1 instance,
                                       mf_backend_context_v1 context,
                                       mf_backend_queue_v1* out_queue) {
  return create_queue_internal(instance, context, vu::UniQueue::QueueKind::Compute, out_queue);
}

void vuni_destroy_queue(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U) {
    return;
  }
  std::unique_lock lock(inst->table_mutex);
  auto* qrec = inst->queues.find(queue);
  if (qrec == nullptr || !(*qrec)) {
    return;
  }
  // Drain sibling queues in case another queue holds a cross-queue wait on this semaphore.
  const mf_backend_context_v1 ctx_id = (*qrec)->context_id;
  drain_context_queues_locked(*inst, ctx_id);
  if (auto* crec = inst->contexts.find(ctx_id); crec != nullptr && *crec) {
    std::lock_guard staging_lock((*crec)->staging_copy_mutex);
    for (auto& ticket : (*crec)->staging_slots) {
      if (ticket.queue_id == queue) {
        ticket = {};
      }
    }
  }
  inst->queues.erase(queue);
}

mf_backend_status_v1 vuni_allocate_memory(mf_backend_instance_v1 instance,
                                          mf_backend_context_v1 context, std::uint64_t byte_count,
                                          std::uint64_t alignment,
                                          mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (alignment != 0ULL && (alignment & (alignment - 1ULL)) != 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  auto* crec = inst->contexts.find(context);
  if (crec == nullptr || !(*crec)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  vu::UniAllocation alloc{};
  const auto st = (*crec)->memory_pool->allocate(byte_count, alignment, alloc);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  *out_memory = inst->memories.emplace(MemoryRecord{context, alloc, byte_count});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_import_host_memory(mf_backend_instance_v1 instance,
                                             mf_backend_context_v1 context, void* host_ptr,
                                             std::uint64_t byte_count,
                                             mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || host_ptr == nullptr || byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  auto* crec = inst->contexts.find(context);
  if (crec == nullptr || !(*crec)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  vu::UniAllocation alloc{};
  const auto st = (*crec)->memory_pool->import_host_memory(host_ptr, byte_count, alloc);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  *out_memory = inst->memories.emplace(MemoryRecord{context, alloc, byte_count});
  return MF_BACKEND_SUCCESS;
}

void vuni_free_memory(mf_backend_instance_v1 instance, mf_backend_memory_v1 memory) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U) {
    return;
  }
  std::unique_lock lock(inst->table_mutex);
  auto* mrec = inst->memories.find(memory);
  if (mrec == nullptr) {
    return;
  }
  const mf_backend_context_v1 ctx_id = mrec->context_id;
  const VkBuffer freed_buf = mrec->alloc.buffer;
  inst->queues.for_each([ctx_id, freed_buf](std::uint64_t, std::unique_ptr<QueueRecord>& qrec) {
    if (qrec && qrec->context_id == ctx_id && qrec->queue) {
      (void)qrec->queue->wait_buffer_idle_for_free(freed_buf, kDefaultTimeoutNs);
    }
  });
  auto* crec = inst->contexts.find(ctx_id);
  if (crec != nullptr && *crec && (*crec)->memory_pool) {
    (*crec)->memory_pool->free(mrec->alloc);
  }
  inst->memories.erase(memory);
}

mf_backend_status_v1 vuni_load_module(mf_backend_instance_v1 instance, std::uint32_t device_index,
                                      const std::uint8_t* artifact_bytes,
                                      std::uint64_t artifact_size,
                                      mf_backend_module_v1* out_module) {
  auto inst = lookup_instance(instance);
  if (!inst || out_module == nullptr || artifact_bytes == nullptr || artifact_size < 4ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_module = 0U;

  vu::ParsedSpirvModule parsed{};
  if (!vu::parse_spirv_artifact(artifact_bytes, artifact_size, parsed)) {
    return MF_BACKEND_COMPILATION_FAILED;
  }

  mf_backend_context_v1 ctx_id = 0U;
  std::shared_ptr<vu::UniDevice> dev;
  {
    std::shared_lock lock(inst->table_mutex);
    if (!inst->uni || inst->uni->devices().empty()) {
      return MF_BACKEND_UNSUPPORTED;
    }
    if (device_index >= inst->uni->devices().size()) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    inst->contexts.for_each(
        [&](std::uint64_t cid, std::unique_ptr<ContextRecord>& rec) {
          if (!dev && rec && rec->device_index == device_index && rec->device) {
            ctx_id = cid;
            dev = rec->device;
          }
        });
  }
  if (!dev) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  auto mrec = std::make_unique<ModuleRecord>();
  mrec->context_id = ctx_id;
  mrec->device_index = device_index;
  mrec->pipeline = std::make_unique<vu::UniPipeline>(*dev);
  const auto st = mrec->pipeline->create(parsed);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }

  {
    std::unique_lock lock(inst->table_mutex);
    if (inst->contexts.find(ctx_id) == nullptr) {
      mrec->pipeline->destroy();
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    *out_module = inst->modules.emplace(std::move(mrec));
  }
  return MF_BACKEND_SUCCESS;
}

void vuni_unload_module(mf_backend_instance_v1 instance, mf_backend_module_v1 module) {
  auto inst = lookup_instance(instance);
  if (!inst || module == 0U) {
    return;
  }
  std::unique_lock lock(inst->table_mutex);
  auto* mrec = inst->modules.find(module);
  if (mrec == nullptr || !(*mrec)) {
    return;
  }
  drain_context_queues_locked(*inst, (*mrec)->context_id);
  inst->modules.erase(module);
}

mf_backend_status_v1 vuni_copy(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                               const mf_backend_copy_v1* copy,
                               mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || copy == nullptr || copy->struct_size < sizeof(mf_backend_copy_v1) ||
      copy->byte_count == 0ULL || copy->destination == 0U || copy->source == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  constexpr std::uint32_t kKnownFlags =
      MF_BACKEND_COPY_FLAG_HOST_SOURCE | MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  if ((copy->flags & ~kKnownFlags) != 0U || copy->flags == kKnownFlags) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  std::shared_lock lock(inst->table_mutex);
  auto* qrec_ptr = inst->queues.find(queue);
  if (qrec_ptr == nullptr || !(*qrec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  auto* crec_ptr = inst->contexts.find((*qrec_ptr)->context_id);
  if (crec_ptr == nullptr || !(*crec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  EventRecord* ev = nullptr;
  if (completion_event != 0U) {
    auto* e_ptr = inst->events.find(completion_event);
    if (e_ptr == nullptr || !(*e_ptr) || (*e_ptr)->context_id != (*qrec_ptr)->context_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    ev = e_ptr->get();
  }

  const bool host_src = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_SOURCE) != 0U;
  const bool host_dst = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_DESTINATION) != 0U;
  const MemoryRecord* dst_rec = host_dst ? nullptr : inst->memories.find(copy->destination);
  const MemoryRecord* src_rec = host_src ? nullptr : inst->memories.find(copy->source);
  const bool dst_is_dev = (dst_rec != nullptr);
  const bool src_is_dev = (src_rec != nullptr);
  if (!dst_is_dev && !src_is_dev) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (dst_is_dev && (dst_rec->context_id != (*qrec_ptr)->context_id ||
                     copy->destination_offset > dst_rec->byte_count ||
                     copy->byte_count > dst_rec->byte_count - copy->destination_offset)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (src_is_dev && (src_rec->context_id != (*qrec_ptr)->context_id ||
                     copy->source_offset > src_rec->byte_count ||
                     copy->byte_count > src_rec->byte_count - copy->source_offset)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  auto& uni_q = *(*qrec_ptr)->queue;
  auto& crec = *(*crec_ptr);
  auto& pool = *crec.memory_pool;

  // Case 1: Device-to-Device (100% async on GPU command buffer, also capture-compatible!)
  if (src_is_dev && dst_is_dev) {
    std::uint64_t tl = 0U;
    const auto st = uni_q.record_buffer_copy(
        src_rec->alloc.buffer, src_rec->alloc.offset + copy->source_offset, dst_rec->alloc.buffer,
        dst_rec->alloc.offset + copy->destination_offset, copy->byte_count, copy->source,
        copy->destination, &tl);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    if (ev != nullptr) {
      ev->queue_id.store(queue, std::memory_order_relaxed);
      ev->timeline.store(tl, std::memory_order_release);
    }
    return MF_BACKEND_SUCCESS;
  }

  // Host-pointer copies cannot be recorded inside a reusable command graph capture.
  if (uni_q.is_capturing()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  // Case 2: Host-to-Device
  if (host_src && dst_is_dev) {
    const auto* src_ptr =
        reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(copy->source)) +
        copy->source_offset;
    const auto& dst_alloc = dst_rec->alloc;
    if (dst_alloc.mapped != nullptr) {
      if (uni_q.has_pending_work()) {
        const auto sync_st = uni_q.synchronize(kDefaultTimeoutNs);
        if (sync_st != MF_BACKEND_SUCCESS) {
          return sync_st;
        }
      }
      std::memcpy(dst_alloc.mapped + copy->destination_offset, src_ptr,
                  static_cast<std::size_t>(copy->byte_count));
      pool.flush_host_range(dst_alloc, copy->destination_offset, copy->byte_count);
      if (ev != nullptr) {
        ev->queue_id.store(queue, std::memory_order_relaxed);
        ev->timeline.store(uni_q.completed_timeline(), std::memory_order_release);
      }
      return MF_BACKEND_SUCCESS;
    }

    std::uint64_t h2d_tl = 0U;
    const bool async_h2d = (ev != nullptr);
    const auto st = copy_via_staging_h2d(*inst, queue, uni_q, crec, src_ptr, copy->destination,
                                         dst_alloc, copy->destination_offset, copy->byte_count,
                                         async_h2d, &h2d_tl);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    if (ev != nullptr) {
      ev->queue_id.store(queue, std::memory_order_relaxed);
      ev->timeline.store(h2d_tl, std::memory_order_release);
    }
    return MF_BACKEND_SUCCESS;
  }

  // Case 3: Device-to-Host
  if (src_is_dev && host_dst) {
    auto* dst_ptr =
        reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(copy->destination)) +
        copy->destination_offset;
    const auto& src_alloc = src_rec->alloc;
    const bool use_cached_staging =
        (src_alloc.mapped == nullptr) ||
        (!src_alloc.is_host_cached && copy->byte_count >= kCachedReadbackThreshold);
    if (use_cached_staging) {
      const auto st = copy_via_staging_d2h(*inst, queue, uni_q, crec, copy->source, src_alloc,
                                           copy->source_offset, dst_ptr, copy->byte_count);
      if (st != MF_BACKEND_SUCCESS) {
        return st;
      }
    } else {
      const auto sync_st = uni_q.synchronize(kDefaultTimeoutNs);
      if (sync_st != MF_BACKEND_SUCCESS) {
        return sync_st;
      }
      pool.invalidate_host_range(src_alloc, copy->source_offset, copy->byte_count);
      std::memcpy(dst_ptr, src_alloc.mapped + copy->source_offset,
                  static_cast<std::size_t>(copy->byte_count));
    }
    if (ev != nullptr) {
      ev->queue_id.store(queue, std::memory_order_relaxed);
      ev->timeline.store(uni_q.completed_timeline(), std::memory_order_release);
    }
    return MF_BACKEND_SUCCESS;
  }

  return MF_BACKEND_INVALID_ARGUMENT;
}

mf_backend_status_v1 vuni_submit(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                 const mf_backend_launch_v1* launch,
                                 mf_backend_event_v1 completion_event) {
  if (launch == nullptr || launch->struct_size < sizeof(mf_backend_launch_v1) ||
      launch->module == 0U || launch->grid[0] == 0U || launch->grid[1] == 0U ||
      launch->grid[2] == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (launch->argument_size > 0U &&
      (launch->argument_bytes == nullptr || (launch->argument_size % kPackedArgRecordSize) != 0U)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  InstanceReadGuard inst(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  // Concurrent multi-queue submission: reader lock only! (reuse TLS stripe!)
  StripedSharedLockGuard lock(inst->table_mutex, inst.stripe);
  auto* qrec_ptr = inst->queues.find(queue);
  auto* mrec_ptr = inst->modules.find(launch->module);
  if (qrec_ptr == nullptr || !(*qrec_ptr) || mrec_ptr == nullptr || !(*mrec_ptr) ||
      (*qrec_ptr)->context_id != (*mrec_ptr)->context_id) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  EventRecord* ev = nullptr;
  if (completion_event != 0U) {
    auto* e_ptr = inst->events.find(completion_event);
    if (e_ptr == nullptr || !(*e_ptr) || (*e_ptr)->context_id != (*qrec_ptr)->context_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    ev = e_ptr->get();
  }

  std::uint64_t timeline = 0U;
  const auto st = (*qrec_ptr)->queue->record_dispatch(
      *(*mrec_ptr)->pipeline, *launch, inst->memories.raw_entries(), inst->memories.raw_size(),
      (*qrec_ptr)->context_id, &timeline);
  if (st != MF_BACKEND_SUCCESS) {
    std::fprintf(stderr,
                 "vulkan-uni: vuni_submit record_dispatch failed status=%d q=%llu mod=%llu ev=%llu grid=[%u,%u,%u] arg_bytes=%llu\n",
                 static_cast<int>(st), static_cast<unsigned long long>(queue),
                 static_cast<unsigned long long>(launch->module),
                 static_cast<unsigned long long>(completion_event), launch->grid[0],
                 launch->grid[1], launch->grid[2],
                 static_cast<unsigned long long>(launch->argument_size));
    return st;
  }
  if (ev != nullptr) {
    ev->queue_id.store(queue, std::memory_order_relaxed);
    ev->timeline.store(timeline, std::memory_order_release);
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_begin_capture(mf_backend_instance_v1 instance,
                                        mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* qrec_ptr = inst->queues.find(queue);
  if (qrec_ptr == nullptr || !(*qrec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return (*qrec_ptr)->queue->begin_capture();
}

mf_backend_status_v1 vuni_end_capture(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                      mf_backend_graph_v1* out_graph) {
  auto inst = lookup_instance(instance);
  if (!inst || out_graph == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_graph = 0U;
  std::unique_lock lock(inst->table_mutex);
  auto* qrec_ptr = inst->queues.find(queue);
  if (qrec_ptr == nullptr || !(*qrec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  std::unique_ptr<vu::UniGraph> uni_graph;
  const auto st = (*qrec_ptr)->queue->end_capture(uni_graph);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  auto grec = std::make_unique<GraphRecord>();
  grec->context_id = (*qrec_ptr)->context_id;
  grec->graph = std::move(uni_graph);
  *out_graph = inst->graphs.emplace(std::move(grec));
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_replay_graph(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                       mf_backend_graph_v1 graph,
                                       mf_backend_event_v1 completion_event) {
  if (graph == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  InstanceReadGuard inst(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  StripedSharedLockGuard lock(inst->table_mutex, inst.stripe);
  auto* qrec_ptr = inst->queues.find(queue);
  auto* grec_ptr = inst->graphs.find(graph);
  if (qrec_ptr == nullptr || !(*qrec_ptr) || grec_ptr == nullptr || !(*grec_ptr) ||
      (*qrec_ptr)->context_id != (*grec_ptr)->context_id) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  EventRecord* ev = nullptr;
  if (completion_event != 0U) {
    auto* e_ptr = inst->events.find(completion_event);
    if (e_ptr == nullptr || !(*e_ptr) || (*e_ptr)->context_id != (*qrec_ptr)->context_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    ev = e_ptr->get();
  }

  std::uint64_t timeline = 0U;
  const auto st = (*qrec_ptr)->queue->replay_graph(*(*grec_ptr)->graph, &timeline);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  if (ev != nullptr) {
    ev->queue_id.store(queue, std::memory_order_relaxed);
    ev->timeline.store(timeline, std::memory_order_release);
  }
  return MF_BACKEND_SUCCESS;
}

void vuni_destroy_graph(mf_backend_instance_v1 instance, mf_backend_graph_v1 graph) {
  auto inst = lookup_instance(instance);
  if (!inst || graph == 0U) {
    return;
  }
  std::unique_lock lock(inst->table_mutex);
  auto* grec_ptr = inst->graphs.find(graph);
  if (grec_ptr == nullptr || !(*grec_ptr)) {
    return;
  }
  drain_context_queues_locked(*inst, (*grec_ptr)->context_id);
  inst->graphs.erase(graph);
}

mf_backend_status_v1 vuni_flush_queue(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue) {
  InstanceReadGuard inst(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  StripedSharedLockGuard lock(inst->table_mutex, inst.stripe);
  auto* qrec_ptr = inst->queues.find(queue);
  if (qrec_ptr == nullptr || !(*qrec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return (*qrec_ptr)->queue->flush();
}

mf_backend_status_v1 vuni_queue_wait_event(mf_backend_instance_v1 instance,
                                           mf_backend_queue_v1 queue, mf_backend_event_v1 event) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || event == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* q_ptr = inst->queues.find(queue);
  auto* e_ptr = inst->events.find(event);
  if (q_ptr == nullptr || !(*q_ptr) || e_ptr == nullptr || !(*e_ptr) ||
      (*q_ptr)->context_id != (*e_ptr)->context_id) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::uint64_t tl = (*e_ptr)->timeline.load(std::memory_order_acquire);
  const mf_backend_queue_v1 prod_qid = (*e_ptr)->queue_id.load(std::memory_order_relaxed);
  if (tl == 0U || prod_qid == 0U || prod_qid == queue) {
    return MF_BACKEND_SUCCESS;
  }
  auto* prod_q_ptr = inst->queues.find(prod_qid);
  if (prod_q_ptr == nullptr || !(*prod_q_ptr)) {
    return MF_BACKEND_SUCCESS;
  }
  // Ensure producer batch signaling tl is already submitted to avoid timeline deadlock.
  const auto sub_st = (*prod_q_ptr)->queue->ensure_submitted_for_cross_queue(tl);
  if (sub_st != MF_BACKEND_SUCCESS) {
    return sub_st;
  }
  return (*q_ptr)->queue->enqueue_gpu_wait((*prod_q_ptr)->queue->timeline_semaphore(), tl);
}

mf_backend_status_v1 vuni_get_memory_info(mf_backend_instance_v1 instance,
                                          mf_backend_memory_v1 memory, void** out_mapped_ptr,
                                          std::uint64_t* out_device_address) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  const auto* mrec = inst->memories.find(memory);
  if (mrec == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (out_mapped_ptr != nullptr) {
    *out_mapped_ptr = mrec->alloc.mapped;
  }
  if (out_device_address != nullptr) {
    *out_device_address = mrec->alloc.bda;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_allocate_host_cached(mf_backend_instance_v1 instance,
                                               mf_backend_context_v1 context,
                                               std::uint64_t byte_count, std::uint64_t alignment,
                                               mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (alignment != 0ULL && (alignment & (alignment - 1ULL)) != 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  auto* crec = inst->contexts.find(context);
  if (crec == nullptr || !(*crec)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  vu::UniAllocation alloc{};
  const auto st =
      (*crec)->memory_pool->allocate_in_tier(byte_count, alignment, vu::MemoryTier::HostCached, alloc);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  *out_memory = inst->memories.emplace(MemoryRecord{context, alloc, byte_count});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_allocate_memory_ex(mf_backend_instance_v1 instance,
                                             mf_backend_context_v1 context,
                                             std::uint64_t byte_count, std::uint64_t alignment,
                                             std::uint32_t memory_flags,
                                             mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (alignment != 0ULL && (alignment & (alignment - 1ULL)) != 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  auto* crec = inst->contexts.find(context);
  if (crec == nullptr || !(*crec)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  vu::UniAllocation alloc{};
  mf_backend_status_v1 st = MF_BACKEND_SUCCESS;
  if ((memory_flags & (MF_BACKEND_MEM_HOST_CACHED | MF_BACKEND_MEM_HOST_PINNED)) != 0U) {
    st = (*crec)->memory_pool->allocate_in_tier(byte_count, alignment, vu::MemoryTier::HostCached,
                                                alloc);
  } else if ((memory_flags & MF_BACKEND_MEM_DEVICE_LOCAL) != 0U) {
    st = (*crec)->memory_pool->allocate_in_tier(byte_count, alignment, vu::MemoryTier::DeviceLocal,
                                                alloc);
  } else if ((memory_flags & MF_BACKEND_MEM_REBAR_UNIFIED) != 0U) {
    st = (*crec)->memory_pool->allocate_in_tier(byte_count, alignment, vu::MemoryTier::RebarUnified,
                                                alloc);
    if (st != MF_BACKEND_SUCCESS) {
      st = (*crec)->memory_pool->allocate(byte_count, alignment, alloc);
    }
  } else {
    st = (*crec)->memory_pool->allocate(byte_count, alignment, alloc);
  }
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  *out_memory = inst->memories.emplace(MemoryRecord{context, alloc, byte_count});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_create_queue_ex(mf_backend_instance_v1 instance,
                                          mf_backend_context_v1 context, std::uint32_t queue_kind,
                                          std::uint32_t flags, mf_backend_queue_v1* out_queue) {
  if (flags != 0U ||
      (queue_kind != MF_BACKEND_QUEUE_COMPUTE && queue_kind != MF_BACKEND_QUEUE_TRANSFER)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto kind = (queue_kind == MF_BACKEND_QUEUE_TRANSFER) ? vu::UniQueue::QueueKind::Transfer
                                                              : vu::UniQueue::QueueKind::Compute;
  return create_queue_internal(instance, context, kind, out_queue);
}

mf_backend_status_v1 vuni_copy_batch(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                     const mf_backend_copy_v1* copies, std::uint32_t copy_count,
                                     mf_backend_event_v1 completion_event) {
  if (copy_count == 0U) {
    return MF_BACKEND_SUCCESS;
  }
  auto inst = lookup_instance(instance);
  if (!inst || copies == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  constexpr std::uint32_t kKnownFlags =
      MF_BACKEND_COPY_FLAG_HOST_SOURCE | MF_BACKEND_COPY_FLAG_HOST_DESTINATION;

  std::shared_lock lock(inst->table_mutex);
  auto* qrec_ptr = inst->queues.find(queue);
  if (qrec_ptr == nullptr || !(*qrec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const mf_backend_context_v1 ctx_id = (*qrec_ptr)->context_id;
  auto* crec_ptr = inst->contexts.find(ctx_id);
  if (crec_ptr == nullptr || !(*crec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  EventRecord* ev = nullptr;
  if (completion_event != 0U) {
    auto* e_ptr = inst->events.find(completion_event);
    if (e_ptr == nullptr || !(*e_ptr) || (*e_ptr)->context_id != ctx_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    ev = e_ptr->get();
  }

  auto& uni_q = *(*qrec_ptr)->queue;
  auto& crec = *(*crec_ptr);
  auto& pool = *crec.memory_pool;
  const bool capturing = uni_q.is_capturing();

  // Up-front validation of every copy item so partial side effects never occur on invalid args.
  for (std::uint32_t i = 0U; i < copy_count; ++i) {
    const auto& c = copies[i];
    if (c.struct_size < sizeof(mf_backend_copy_v1) || c.byte_count == 0ULL ||
        c.destination == 0U || c.source == 0U || (c.flags & ~kKnownFlags) != 0U ||
        c.flags == kKnownFlags) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    const bool host_src = (c.flags & MF_BACKEND_COPY_FLAG_HOST_SOURCE) != 0U;
    const bool host_dst = (c.flags & MF_BACKEND_COPY_FLAG_HOST_DESTINATION) != 0U;
    if (capturing && (host_src || host_dst)) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    const MemoryRecord* dst_rec = host_dst ? nullptr : inst->memories.find(c.destination);
    const MemoryRecord* src_rec = host_src ? nullptr : inst->memories.find(c.source);
    if (dst_rec == nullptr && src_rec == nullptr) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    if (dst_rec != nullptr && (dst_rec->context_id != ctx_id ||
                               c.destination_offset > dst_rec->byte_count ||
                               c.byte_count > dst_rec->byte_count - c.destination_offset)) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    if (src_rec != nullptr && (src_rec->context_id != ctx_id ||
                               c.source_offset > src_rec->byte_count ||
                               c.byte_count > src_rec->byte_count - c.source_offset)) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
  }

  auto is_coalesceable_small_h2d = [&](const mf_backend_copy_v1& c) -> bool {
    if ((c.flags & MF_BACKEND_COPY_FLAG_HOST_SOURCE) == 0U ||
        (c.flags & MF_BACKEND_COPY_FLAG_HOST_DESTINATION) != 0U ||
        c.byte_count > kSmallH2DCoalesceMaxBytes) {
      return false;
    }
    const auto* dst_rec = inst->memories.find(c.destination);
    return dst_rec != nullptr && dst_rec->alloc.mapped == nullptr;
  };

  std::uint64_t last_tl = uni_q.completed_timeline();
  std::uint64_t pending_h2d_sync_tl = 0U;

  std::uint32_t i = 0U;
  while (i < copy_count) {
    // Coalesce contiguous runs of small (<= 64 KiB) unmapped H2D copies into single staging slots.
    if (is_coalesceable_small_h2d(copies[i])) {
      std::uint32_t run_end = i + 1U;
      while (run_end < copy_count && is_coalesceable_small_h2d(copies[run_end])) {
        ++run_end;
      }
      std::uint64_t tl = 0U;
      const auto st =
          copy_coalesced_small_h2d(*inst, queue, uni_q, crec, copies, i, run_end, &tl);
      if (st != MF_BACKEND_SUCCESS) {
        return st;
      }
      last_tl = tl;
      pending_h2d_sync_tl = tl;
      i = run_end;
      continue;
    }

    const auto& c = copies[i];
    const bool host_src = (c.flags & MF_BACKEND_COPY_FLAG_HOST_SOURCE) != 0U;
    const bool host_dst = (c.flags & MF_BACKEND_COPY_FLAG_HOST_DESTINATION) != 0U;
    const MemoryRecord* dst_rec = host_dst ? nullptr : inst->memories.find(c.destination);
    const MemoryRecord* src_rec = host_src ? nullptr : inst->memories.find(c.source);

    if (src_rec != nullptr && dst_rec != nullptr) {
      std::uint64_t tl = 0U;
      const auto st = uni_q.record_buffer_copy(
          src_rec->alloc.buffer, src_rec->alloc.offset + c.source_offset, dst_rec->alloc.buffer,
          dst_rec->alloc.offset + c.destination_offset, c.byte_count, c.source, c.destination,
          &tl);
      if (st != MF_BACKEND_SUCCESS) {
        return st;
      }
      last_tl = tl;
    } else if (host_src && dst_rec != nullptr) {
      const auto* src_ptr =
          reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(c.source)) +
          c.source_offset;
      const auto& dst_alloc = dst_rec->alloc;
      if (dst_alloc.mapped != nullptr) {
        if (uni_q.has_pending_work()) {
          const auto sync_st = uni_q.synchronize(kDefaultTimeoutNs);
          if (sync_st != MF_BACKEND_SUCCESS) {
            return sync_st;
          }
          pending_h2d_sync_tl = 0U;
        }
        std::memcpy(dst_alloc.mapped + c.destination_offset, src_ptr,
                    static_cast<std::size_t>(c.byte_count));
        pool.flush_host_range(dst_alloc, c.destination_offset, c.byte_count);
        last_tl = uni_q.completed_timeline();
      } else {
        std::uint64_t tl = 0U;
        const auto st = copy_via_staging_h2d(*inst, queue, uni_q, crec, src_ptr, c.destination,
                                             dst_alloc, c.destination_offset, c.byte_count,
                                             true, &tl);
        if (st != MF_BACKEND_SUCCESS) {
          return st;
        }
        last_tl = tl;
        pending_h2d_sync_tl = tl;
      }
    } else if (src_rec != nullptr && host_dst) {
      auto* dst_ptr =
          reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(c.destination)) +
          c.destination_offset;
      const auto& src_alloc = src_rec->alloc;
      const bool use_cached_staging =
          (src_alloc.mapped == nullptr) ||
          (!src_alloc.is_host_cached && c.byte_count >= kCachedReadbackThreshold);
      if (use_cached_staging) {
        const auto st = copy_via_staging_d2h(*inst, queue, uni_q, crec, c.source, src_alloc,
                                             c.source_offset, dst_ptr, c.byte_count);
        if (st != MF_BACKEND_SUCCESS) {
          return st;
        }
      } else {
        const auto sync_st = uni_q.synchronize(kDefaultTimeoutNs);
        if (sync_st != MF_BACKEND_SUCCESS) {
          return sync_st;
        }
        pool.invalidate_host_range(src_alloc, c.source_offset, c.byte_count);
        std::memcpy(dst_ptr, src_alloc.mapped + c.source_offset,
                    static_cast<std::size_t>(c.byte_count));
      }
      pending_h2d_sync_tl = 0U;
      last_tl = uni_q.completed_timeline();
    } else {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    ++i;
  }

  if (ev != nullptr) {
    ev->queue_id.store(queue, std::memory_order_relaxed);
    ev->timeline.store(last_tl, std::memory_order_release);
  } else if (pending_h2d_sync_tl != 0U) {
    const auto wait_st = uni_q.wait_timeline(pending_h2d_sync_tl, kDefaultTimeoutNs);
    if (wait_st != MF_BACKEND_SUCCESS) {
      return wait_st;
    }
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_submit_raw_bda(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                         mf_backend_module_v1 module, const void* push_bytes,
                                         std::uint32_t push_size, std::uint32_t grid_x,
                                         std::uint32_t grid_y, std::uint32_t grid_z,
                                         std::uint32_t flags) {
  if (module == 0U || grid_x == 0U || grid_y == 0U || grid_z == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  InstanceReadGuard inst(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  StripedSharedLockGuard lock(inst->table_mutex, inst.stripe);
  auto* qrec_ptr = inst->queues.find(queue);
  auto* mrec_ptr = inst->modules.find(module);
  if (qrec_ptr == nullptr || !(*qrec_ptr) || mrec_ptr == nullptr || !(*mrec_ptr) ||
      (*qrec_ptr)->context_id != (*mrec_ptr)->context_id) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return (*qrec_ptr)->queue->record_raw_bda_dispatch(*(*mrec_ptr)->pipeline, push_bytes, push_size,
                                                     grid_x, grid_y, grid_z, flags);
}

mf_backend_status_v1 vuni_create_event(mf_backend_instance_v1 instance,
                                       mf_backend_context_v1 context,
                                       mf_backend_event_v1* out_event) {
  auto inst = lookup_instance(instance);
  if (!inst || out_event == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_event = 0U;
  std::unique_lock lock(inst->table_mutex);
  if (inst->contexts.find(context) == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_event = inst->events.emplace(std::make_unique<EventRecord>(context));
  return MF_BACKEND_SUCCESS;
}

void vuni_destroy_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event) {
  auto inst = lookup_instance(instance);
  if (!inst || event == 0U) {
    return;
  }
  std::unique_lock lock(inst->table_mutex);
  inst->events.erase(event);
}

mf_backend_status_v1 vuni_query_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                      std::uint32_t* out_complete) {
  if (out_complete == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  InstanceReadGuard inst(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  StripedSharedLockGuard lock(inst->table_mutex, inst.stripe);
  auto* e_ptr = inst->events.find(event);
  if (e_ptr == nullptr || !(*e_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::uint64_t tl = (*e_ptr)->timeline.load(std::memory_order_acquire);
  const mf_backend_queue_v1 qid = (*e_ptr)->queue_id.load(std::memory_order_relaxed);
  if (tl == 0U || qid == 0U) {
    *out_complete = 1U;
    return MF_BACKEND_SUCCESS;
  }
  auto* q_ptr = inst->queues.find(qid);
  if (q_ptr == nullptr || !(*q_ptr)) {
    *out_complete = 1U;
    return MF_BACKEND_SUCCESS;
  }
  return (*q_ptr)->queue->poll_timeline(tl, out_complete);
}

mf_backend_status_v1 vuni_wait_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                     std::uint64_t timeout_ns) {
  InstanceReadGuard inst(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  StripedSharedLockGuard lock(inst->table_mutex, inst.stripe);
  auto* e_ptr = inst->events.find(event);
  if (e_ptr == nullptr || !(*e_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::uint64_t tl = (*e_ptr)->timeline.load(std::memory_order_acquire);
  const mf_backend_queue_v1 qid = (*e_ptr)->queue_id.load(std::memory_order_relaxed);
  if (tl == 0U || qid == 0U) {
    return MF_BACKEND_SUCCESS;
  }
  auto* q_ptr = inst->queues.find(qid);
  if (q_ptr == nullptr || !(*q_ptr)) {
    return MF_BACKEND_SUCCESS;
  }
  return (*q_ptr)->queue->wait_timeline(tl, timeout_ns);
}

mf_backend_status_v1 vuni_synchronize_queue(mf_backend_instance_v1 instance,
                                            mf_backend_queue_v1 queue, std::uint64_t timeout_ns) {
  InstanceReadGuard inst(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  StripedSharedLockGuard lock(inst->table_mutex, inst.stripe);
  auto* q_ptr = inst->queues.find(queue);
  if (q_ptr == nullptr || !(*q_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return (*q_ptr)->queue->synchronize(timeout_ns);
}

mf_backend_status_v1 vuni_read_metrics(mf_backend_instance_v1 instance, std::uint32_t device_index,
                                       mf_backend_metrics_v1* metrics) {
  auto inst = lookup_instance(instance);
  if (!inst || metrics == nullptr || metrics->struct_size < sizeof(mf_backend_metrics_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (!inst->uni || device_index >= inst->uni->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::uint64_t committed = 0U;
  std::uint64_t completed = 0U;
  std::uint64_t mem_used = 0U;
  std::uint64_t active_ns = 0U;
  inst->contexts.for_each(
      [&](std::uint64_t, const std::unique_ptr<ContextRecord>& crec) {
        if (crec && crec->device_index == device_index && crec->device) {
          committed += crec->device->committed_work_items.load(std::memory_order_relaxed);
          completed += crec->device->completed_work_items.load(std::memory_order_relaxed);
          mem_used += crec->device->active_memory_bytes.load(std::memory_order_relaxed);
          active_ns += crec->device->accumulated_active_ns.load(std::memory_order_relaxed);
        }
      });
  metrics->state = 1U;
  metrics->committed_work_items = committed;
  metrics->completed_work_items = completed;
  metrics->active_time_ns = active_ns;
  metrics->memory_used_bytes = mem_used;
  metrics->sample_time_ns = monotonic_now_ns();
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_query_comm_caps(mf_backend_instance_v1 instance,
                                          std::uint32_t device_index,
                                          mf_backend_comm_caps_v1* out_caps) {
  auto inst = lookup_instance(instance);
  if (!inst || out_caps == nullptr || out_caps->struct_size < sizeof(mf_backend_comm_caps_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (!inst->uni || inst->uni->devices().empty()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (device_index >= inst->uni->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto& dev = inst->uni->devices()[device_index];
  const long page_sz = ::sysconf(_SC_PAGESIZE);
  const std::uint64_t page_align = page_sz > 0 ? static_cast<std::uint64_t>(page_sz) : 4096ULL;
  const std::uint64_t ipc_align = std::max<std::uint64_t>(
      page_align, static_cast<std::uint64_t>(dev.min_imported_host_pointer_alignment));
  std::memset(out_caps, 0, sizeof(*out_caps));
  out_caps->struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_comm_caps_v1));
  out_caps->max_ranks = metaflux::backend::kMaxCollectiveRanks;
  std::uint64_t flags = MF_BACKEND_COMM_CAP_PEER_COPY | MF_BACKEND_COMM_CAP_COLLECTIVES |
                        MF_BACKEND_COMM_CAP_WATCHDOG;
  if (dev.feat_ext_memory_fd) {
    flags |= MF_BACKEND_COMM_CAP_IPC_FD | MF_BACKEND_COMM_CAP_SYMMETRIC_MEMORY;
  }
  out_caps->capability_flags = flags;
  out_caps->ipc_alignment_bytes = ipc_align;
  out_caps->symmetric_granularity_bytes = ipc_align;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_allocate_symmetric_memory(mf_backend_instance_v1 instance,
                                                    mf_backend_context_v1 context,
                                                    std::uint64_t byte_count,
                                                    std::uint64_t alignment,
                                                    mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (alignment != 0ULL && (alignment & (alignment - 1ULL)) != 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  auto* crec_ptr = inst->contexts.find(context);
  if (crec_ptr == nullptr || !(*crec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  auto& crec = **crec_ptr;
  vu::UniAllocation alloc{};
  const auto st = crec.memory_pool->allocate_exportable(byte_count, alignment, alloc);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  *out_memory = inst->memories.emplace(MemoryRecord{context, alloc, byte_count});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_export_ipc_memory(mf_backend_instance_v1 instance,
                                            mf_backend_memory_v1 memory,
                                            mf_backend_ipc_handle_v1* out_handle) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U || out_handle == nullptr ||
      out_handle->struct_size < sizeof(mf_backend_ipc_handle_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  const auto* mrec = inst->memories.find(memory);
  if (mrec == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  auto* crec_ptr = inst->contexts.find(mrec->context_id);
  if (crec_ptr == nullptr || !(*crec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  int fd = -1;
  std::uint64_t alloc_size = 0U;
  std::uint32_t mem_type = UINT32_MAX;
  const auto st = (*crec_ptr)->memory_pool->export_memory_fd(mrec->alloc, &fd, &alloc_size,
                                                             &mem_type);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  std::memset(out_handle, 0, sizeof(*out_handle));
  out_handle->struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_ipc_handle_v1));
  out_handle->flags = 0U;
  out_handle->fd = fd;
  out_handle->byte_count = mrec->byte_count;
  out_handle->offset = 0ULL;
  constexpr char kMagic[] = "MFVUNIFD1";
  std::memcpy(out_handle->opaque, kMagic, sizeof(kMagic) - 1U);
  std::memcpy(out_handle->opaque + 16U, &alloc_size, sizeof(alloc_size));
  std::memcpy(out_handle->opaque + 24U, &mem_type, sizeof(mem_type));
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_import_ipc_memory(mf_backend_instance_v1 instance,
                                            mf_backend_context_v1 context,
                                            const mf_backend_ipc_handle_v1* handle,
                                            mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || handle == nullptr || out_memory == nullptr ||
      handle->struct_size < sizeof(mf_backend_ipc_handle_v1) || handle->fd < 0 ||
      handle->byte_count == 0ULL || handle->offset != 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  auto* crec_ptr = inst->contexts.find(context);
  if (crec_ptr == nullptr || !(*crec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  auto& crec = **crec_ptr;
  std::uint64_t alloc_size = 0ULL;
  std::uint32_t mem_type = UINT32_MAX;
  constexpr char kMagic[] = "MFVUNIFD1";
  if (std::memcmp(handle->opaque, kMagic, sizeof(kMagic) - 1U) == 0) {
    std::memcpy(&alloc_size, handle->opaque + 16U, sizeof(alloc_size));
    std::memcpy(&mem_type, handle->opaque + 24U, sizeof(mem_type));
  }
  vu::UniAllocation alloc{};
  const auto st =
      crec.memory_pool->import_memory_fd(handle->fd, handle->byte_count, alloc_size, mem_type, alloc);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  *out_memory = inst->memories.emplace(MemoryRecord{context, alloc, handle->byte_count});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_peer_copy(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                    mf_backend_memory_v1 dst_memory, std::uint64_t dst_offset,
                                    mf_backend_memory_v1 src_memory, std::uint64_t src_offset,
                                    std::uint64_t byte_count,
                                    mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || dst_memory == 0U || src_memory == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (byte_count == 0ULL) {
    return MF_BACKEND_SUCCESS;
  }
  mf_backend_context_v1 q_ctx = 0U;
  mf_backend_context_v1 src_ctx = 0U;
  mf_backend_context_v1 dst_ctx = 0U;
  {
    std::shared_lock lock(inst->table_mutex);
    const auto* qrec = inst->queues.find(queue);
    const auto* srec = inst->memories.find(src_memory);
    const auto* drec = inst->memories.find(dst_memory);
    if (qrec == nullptr || !(*qrec) || srec == nullptr || drec == nullptr) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    if (src_offset > srec->byte_count || byte_count > srec->byte_count - src_offset ||
        dst_offset > drec->byte_count || byte_count > drec->byte_count - dst_offset) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    q_ctx = (*qrec)->context_id;
    src_ctx = srec->context_id;
    dst_ctx = drec->context_id;
  }

  if (src_ctx == q_ctx && dst_ctx == q_ctx) {
    mf_backend_copy_v1 c{};
    c.struct_size = static_cast<std::uint32_t>(sizeof(c));
    c.flags = 0U;
    c.destination = dst_memory;
    c.destination_offset = dst_offset;
    c.source = src_memory;
    c.source_offset = src_offset;
    c.byte_count = byte_count;
    return vuni_copy(instance, queue, &c, completion_event);
  }

  std::shared_lock lock(inst->table_mutex);
  const auto* srec = inst->memories.find(src_memory);
  const auto* drec = inst->memories.find(dst_memory);
  auto* screc_ptr = inst->contexts.find(src_ctx);
  auto* dcrec_ptr = inst->contexts.find(dst_ctx);
  if (srec == nullptr || drec == nullptr || screc_ptr == nullptr || !(*screc_ptr) ||
      dcrec_ptr == nullptr || !(*dcrec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  drain_context_queues_locked(*inst, src_ctx);
  if (dst_ctx != src_ctx) {
    drain_context_queues_locked(*inst, dst_ctx);
  }
  if (srec->alloc.mapped != nullptr && drec->alloc.mapped != nullptr) {
    (*screc_ptr)->memory_pool->invalidate_host_range(srec->alloc, src_offset, byte_count);
    std::memmove(drec->alloc.mapped + dst_offset, srec->alloc.mapped + src_offset,
                 static_cast<std::size_t>(byte_count));
    (*dcrec_ptr)->memory_pool->flush_host_range(drec->alloc, dst_offset, byte_count);
  } else {
    std::vector<std::uint8_t> bounce;
    try {
      bounce.resize(static_cast<std::size_t>(byte_count));
    } catch (...) {
      return MF_BACKEND_OUT_OF_MEMORY;
    }
    if (srec->alloc.mapped != nullptr) {
      (*screc_ptr)->memory_pool->invalidate_host_range(srec->alloc, src_offset, byte_count);
      std::memcpy(bounce.data(), srec->alloc.mapped + src_offset,
                  static_cast<std::size_t>(byte_count));
    } else {
      vu::UniQueue tmp_q(*(*screc_ptr)->device);
      const auto qst = tmp_q.initialize(vu::UniQueue::QueueKind::Compute);
      if (qst != MF_BACKEND_SUCCESS) {
        return qst;
      }
      const auto st = copy_via_staging_d2h(*inst, 0U, tmp_q, **screc_ptr, src_memory, srec->alloc,
                                           src_offset, bounce.data(), byte_count);
      if (st != MF_BACKEND_SUCCESS) {
        return st;
      }
    }
    if (drec->alloc.mapped != nullptr) {
      std::memcpy(drec->alloc.mapped + dst_offset, bounce.data(),
                  static_cast<std::size_t>(byte_count));
      (*dcrec_ptr)->memory_pool->flush_host_range(drec->alloc, dst_offset, byte_count);
    } else {
      vu::UniQueue tmp_q(*(*dcrec_ptr)->device);
      const auto qst = tmp_q.initialize(vu::UniQueue::QueueKind::Compute);
      if (qst != MF_BACKEND_SUCCESS) {
        return qst;
      }
      const auto st = copy_via_staging_h2d(*inst, 0U, tmp_q, **dcrec_ptr, bounce.data(), dst_memory,
                                           drec->alloc, dst_offset, byte_count, false, nullptr);
      if (st != MF_BACKEND_SUCCESS) {
        return st;
      }
    }
  }
  if (completion_event != 0U) {
    auto* ev = inst->events.find(completion_event);
    if (ev != nullptr && *ev) {
      (*ev)->queue_id.store(0U, std::memory_order_relaxed);
      (*ev)->timeline.store(0U, std::memory_order_release);
    }
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_collective_issue(mf_backend_instance_v1 instance,
                                           mf_backend_queue_v1 queue,
                                           const mf_backend_collective_desc_v1* desc,
                                           mf_backend_comm_op_v1* out_op) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || desc == nullptr || out_op == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_op = 0U;
  std::uint64_t send_bytes = 0U;
  std::uint64_t recv_bytes = 0U;
  const auto vst = metaflux::backend::validate_collective_desc(*desc, &send_bytes, &recv_bytes);
  if (vst != MF_BACKEND_SUCCESS) {
    return vst;
  }

  std::unique_lock lock(inst->table_mutex);
  auto* qrec_ptr = inst->queues.find(queue);
  if (qrec_ptr == nullptr || !(*qrec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const mf_backend_context_v1 q_ctx = (*qrec_ptr)->context_id;
  const std::size_t R = desc->rank_count;

  std::vector<const MemoryRecord*> send_recs(R, nullptr);
  std::vector<const MemoryRecord*> recv_recs(R, nullptr);
  std::vector<std::uint64_t> send_offs(R, 0U);
  std::vector<std::uint64_t> recv_offs(R, 0U);
  std::vector<mf_backend_context_v1> touched_ctxs;
  touched_ctxs.push_back(q_ctx);
  auto add_ctx = [&](mf_backend_context_v1 cid) {
    if (std::find(touched_ctxs.begin(), touched_ctxs.end(), cid) == touched_ctxs.end()) {
      touched_ctxs.push_back(cid);
    }
  };

  for (std::size_t r = 0U; r < R; ++r) {
    send_recs[r] = inst->memories.find(desc->send_buffers[r]);
    recv_recs[r] = inst->memories.find(desc->recv_buffers[r]);
    send_offs[r] = desc->send_offsets != nullptr ? desc->send_offsets[r] : 0ULL;
    recv_offs[r] = desc->recv_offsets != nullptr ? desc->recv_offsets[r] : 0ULL;
    if (send_recs[r] == nullptr || recv_recs[r] == nullptr) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    if (send_offs[r] > send_recs[r]->byte_count ||
        send_bytes > send_recs[r]->byte_count - send_offs[r] ||
        recv_offs[r] > recv_recs[r]->byte_count ||
        recv_bytes > recv_recs[r]->byte_count - recv_offs[r]) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    add_ctx(send_recs[r]->context_id);
    add_ctx(recv_recs[r]->context_id);
  }

  for (mf_backend_context_v1 cid : touched_ctxs) {
    drain_context_queues_locked(*inst, cid);
  }

  std::vector<std::vector<std::uint8_t>> send_stage(R);
  std::vector<std::vector<std::uint8_t>> recv_stage(R);
  std::vector<const std::uint8_t*> send_ptrs(R, nullptr);
  std::vector<std::uint8_t*> recv_ptrs(R, nullptr);

  for (std::size_t r = 0U; r < R; ++r) {
    auto* screc_ptr = inst->contexts.find(send_recs[r]->context_id);
    if (screc_ptr == nullptr || !(*screc_ptr)) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    if (send_recs[r]->alloc.mapped != nullptr) {
      (*screc_ptr)
          ->memory_pool->invalidate_host_range(send_recs[r]->alloc, send_offs[r], send_bytes);
      send_ptrs[r] = send_recs[r]->alloc.mapped + send_offs[r];
    } else {
      send_stage[r].resize(static_cast<std::size_t>(send_bytes));
      vu::UniQueue* use_q = (send_recs[r]->context_id == q_ctx) ? (*qrec_ptr)->queue.get() : nullptr;
      std::unique_ptr<vu::UniQueue> tmp_q;
      if (use_q == nullptr) {
        tmp_q = std::make_unique<vu::UniQueue>(*(*screc_ptr)->device);
        const auto qst = tmp_q->initialize(vu::UniQueue::QueueKind::Compute);
        if (qst != MF_BACKEND_SUCCESS) {
          return qst;
        }
        use_q = tmp_q.get();
      }
      const auto st = copy_via_staging_d2h(
          *inst, send_recs[r]->context_id == q_ctx ? queue : 0U, *use_q, **screc_ptr,
          desc->send_buffers[r], send_recs[r]->alloc, send_offs[r], send_stage[r].data(),
          send_bytes);
      if (st != MF_BACKEND_SUCCESS) {
        return st;
      }
      send_ptrs[r] = send_stage[r].data();
    }

    if (recv_recs[r]->alloc.mapped != nullptr) {
      recv_ptrs[r] = recv_recs[r]->alloc.mapped + recv_offs[r];
    } else {
      recv_stage[r].resize(static_cast<std::size_t>(recv_bytes));
      recv_ptrs[r] = recv_stage[r].data();
    }
  }

  const auto exec_st = metaflux::backend::execute_host_collective(*desc, send_ptrs, recv_ptrs);
  if (exec_st != MF_BACKEND_SUCCESS) {
    return exec_st;
  }

  std::uint64_t final_tl = 0U;
  for (std::size_t r = 0U; r < R; ++r) {
    auto* dcrec_ptr = inst->contexts.find(recv_recs[r]->context_id);
    if (dcrec_ptr == nullptr || !(*dcrec_ptr)) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    if (recv_recs[r]->alloc.mapped != nullptr) {
      (*dcrec_ptr)->memory_pool->flush_host_range(recv_recs[r]->alloc, recv_offs[r], recv_bytes);
    } else {
      vu::UniQueue* use_q = (recv_recs[r]->context_id == q_ctx) ? (*qrec_ptr)->queue.get() : nullptr;
      std::unique_ptr<vu::UniQueue> tmp_q;
      const bool on_caller_q = (use_q != nullptr);
      if (!on_caller_q) {
        tmp_q = std::make_unique<vu::UniQueue>(*(*dcrec_ptr)->device);
        const auto qst = tmp_q->initialize(vu::UniQueue::QueueKind::Compute);
        if (qst != MF_BACKEND_SUCCESS) {
          return qst;
        }
        use_q = tmp_q.get();
      }
      std::uint64_t tl = 0U;
      const auto st = copy_via_staging_h2d(
          *inst, on_caller_q ? queue : 0U, *use_q, **dcrec_ptr, recv_stage[r].data(),
          desc->recv_buffers[r], recv_recs[r]->alloc, recv_offs[r], recv_bytes, on_caller_q, &tl);
      if (st != MF_BACKEND_SUCCESS) {
        return st;
      }
      if (on_caller_q) {
        final_tl = std::max(final_tl, tl);
      }
    }
  }

  CommOpRecord op{};
  op.context_id = q_ctx;
  op.queue_id = queue;
  op.timeline = final_tl;
  op.status = MF_BACKEND_SUCCESS;
  *out_op = inst->comm_ops.emplace(op);
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_collective_complete(mf_backend_instance_v1 instance,
                                              mf_backend_comm_op_v1 op, std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst || op == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  CommOpRecord rec{};
  {
    std::unique_lock lock(inst->table_mutex);
    const auto* found = inst->comm_ops.find(op);
    if (found == nullptr) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    rec = *found;
    inst->comm_ops.erase(op);
  }
  if (rec.status != MF_BACKEND_SUCCESS) {
    return rec.status;
  }
  if (rec.timeline != 0U && rec.queue_id != 0U) {
    std::shared_lock lock(inst->table_mutex);
    auto* qrec = inst->queues.find(rec.queue_id);
    if (qrec != nullptr && *qrec && (*qrec)->queue) {
      const std::uint64_t eff_timeout = timeout_ns == 0ULL ? kDefaultTimeoutNs : timeout_ns;
      return (*qrec)->queue->wait_timeline(rec.timeline, eff_timeout);
    }
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_watchdog_arm(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                       std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || timeout_ns == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* qrec = inst->queues.find(queue);
  if (qrec == nullptr || !(*qrec)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  (*qrec)->watchdog_armed_ns.store(monotonic_now_ns(), std::memory_order_relaxed);
  (*qrec)->watchdog_timeout_ns.store(timeout_ns, std::memory_order_relaxed);
  (*qrec)->watchdog_state.store(MF_BACKEND_WATCHDOG_ARMED, std::memory_order_release);
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_watchdog_poll(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                        mf_backend_watchdog_status_v1* out_status) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || out_status == nullptr ||
      out_status->struct_size < sizeof(mf_backend_watchdog_status_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* qrec = inst->queues.find(queue);
  if (qrec == nullptr || !(*qrec)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::memset(out_status, 0, sizeof(*out_status));
  out_status->struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_watchdog_status_v1));
  std::uint32_t st = (*qrec)->watchdog_state.load(std::memory_order_acquire);
  const std::uint64_t armed_ns = (*qrec)->watchdog_armed_ns.load(std::memory_order_relaxed);
  const std::uint64_t timeout_ns = (*qrec)->watchdog_timeout_ns.load(std::memory_order_relaxed);
  const std::uint64_t now_ns = monotonic_now_ns();
  const std::uint64_t elapsed = (st != MF_BACKEND_WATCHDOG_DISARMED && now_ns >= armed_ns)
                                    ? (now_ns - armed_ns)
                                    : 0ULL;
  if (st == MF_BACKEND_WATCHDOG_ARMED && elapsed >= timeout_ns) {
    (*qrec)->watchdog_state.store(MF_BACKEND_WATCHDOG_EXPIRED, std::memory_order_release);
    st = MF_BACKEND_WATCHDOG_EXPIRED;
  }
  out_status->state = st;
  out_status->error_code =
      (st == MF_BACKEND_WATCHDOG_EXPIRED) ? MF_BACKEND_TIMEOUT : MF_BACKEND_SUCCESS;
  out_status->elapsed_ns = elapsed;
  out_status->timeout_ns = timeout_ns;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_watchdog_reset(mf_backend_instance_v1 instance,
                                         mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* qrec = inst->queues.find(queue);
  if (qrec == nullptr || !(*qrec)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  (*qrec)->watchdog_state.store(MF_BACKEND_WATCHDOG_DISARMED, std::memory_order_release);
  (*qrec)->watchdog_armed_ns.store(0ULL, std::memory_order_relaxed);
  (*qrec)->watchdog_timeout_ns.store(0ULL, std::memory_order_relaxed);
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_query_timestamp_info(mf_backend_instance_v1 instance,
                                               std::uint32_t device_index, float* out_period_ns,
                                               std::uint32_t* out_valid_bits) {
  auto inst = lookup_instance(instance);
  if (!inst || out_period_ns == nullptr || out_valid_bits == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (!inst->uni || device_index >= inst->uni->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto& info = inst->uni->devices()[device_index];
  *out_period_ns = info.timestamp_period;
  *out_valid_bits = info.compute_timestamp_valid_bits;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_queue_set_timestamps(mf_backend_instance_v1 instance,
                                               mf_backend_queue_v1 queue, std::uint32_t enable,
                                               std::uint32_t max_scopes) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* qrec = inst->queues.find(queue);
  if (qrec == nullptr || !(*qrec) || !(*qrec)->queue) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return (*qrec)->queue->set_timestamps(enable != 0U, max_scopes);
}

mf_backend_status_v1 vuni_queue_begin_scope(mf_backend_instance_v1 instance,
                                            mf_backend_queue_v1 queue, std::uint32_t scope_id) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* qrec = inst->queues.find(queue);
  if (qrec == nullptr || !(*qrec) || !(*qrec)->queue) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return (*qrec)->queue->begin_scope(scope_id);
}

mf_backend_status_v1 vuni_queue_end_scope(mf_backend_instance_v1 instance,
                                          mf_backend_queue_v1 queue, std::uint32_t scope_id) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* qrec = inst->queues.find(queue);
  if (qrec == nullptr || !(*qrec) || !(*qrec)->queue) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return (*qrec)->queue->end_scope(scope_id);
}

mf_backend_status_v1 vuni_queue_read_timestamps(mf_backend_instance_v1 instance,
                                                mf_backend_queue_v1 queue,
                                                mf_backend_timestamp_record_v1* out_records,
                                                std::uint32_t capacity,
                                                std::uint32_t* out_count) {
  auto inst = lookup_instance(instance);
  if (!inst || out_count == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* qrec = inst->queues.find(queue);
  if (qrec == nullptr || !(*qrec) || !(*qrec)->queue) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return (*qrec)->queue->read_timestamps(out_records, capacity, out_count);
}

mf_backend_status_v1 vuni_graph_read_timestamps(mf_backend_instance_v1 instance,
                                                mf_backend_graph_v1 graph,
                                                mf_backend_timestamp_record_v1* out_records,
                                                std::uint32_t capacity,
                                                std::uint32_t* out_count) {
  auto inst = lookup_instance(instance);
  if (!inst || out_count == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* grec = inst->graphs.find(graph);
  if (grec == nullptr || !(*grec) || !(*grec)->graph) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return (*grec)->graph->read_timestamps(out_records, capacity, out_count);
}

void broadcast_queue_power_hints_locked(VulkanUniInstance& inst, std::uint32_t device_index,
                                        const mf_power_policy_v1& pol) noexcept {
  inst.queues.for_each([&](std::uint64_t, std::unique_ptr<QueueRecord>& qrec) {
    if (!qrec || !qrec->queue) {
      return;
    }
    const auto* crec = inst.contexts.find(qrec->context_id);
    if (crec != nullptr && *crec && (*crec)->device_index == device_index) {
      qrec->queue->apply_power_runtime_hints(pol.wait_policy, pol.spin_threshold_us,
                                             pol.batch_coalesce_limit, pol.inter_batch_pace_us);
    }
  });
}

mf_backend_status_v1 vuni_query_power_caps(mf_backend_instance_v1 instance,
                                           std::uint32_t device_index,
                                           mf_power_caps_v1* out_caps) {
  auto inst = lookup_instance(instance);
  if (!inst || out_caps == nullptr || out_caps->struct_size < sizeof(mf_power_caps_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (device_index >= inst->power_controllers.size() || !inst->power_controllers[device_index]) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return mf_amd_power_query_caps(inst->power_controllers[device_index].get(), out_caps);
}

mf_backend_status_v1 vuni_get_power_policy(mf_backend_instance_v1 instance,
                                           std::uint32_t device_index,
                                           mf_power_policy_v1* out_policy) {
  auto inst = lookup_instance(instance);
  if (!inst || out_policy == nullptr || out_policy->struct_size < sizeof(mf_power_policy_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (device_index >= inst->power_controllers.size() || !inst->power_controllers[device_index]) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return mf_amd_power_get_policy(inst->power_controllers[device_index].get(), out_policy);
}

mf_backend_status_v1 vuni_set_power_policy(mf_backend_instance_v1 instance,
                                           std::uint32_t device_index,
                                           const mf_power_policy_v1* policy,
                                           mf_power_telemetry_v1* out_telemetry) {
  auto inst = lookup_instance(instance);
  if (!inst || policy == nullptr || policy->struct_size < sizeof(mf_power_policy_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (device_index >= inst->power_controllers.size() || !inst->power_controllers[device_index]) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  auto* ctrl = inst->power_controllers[device_index].get();
  const auto st = mf_amd_power_apply_policy(ctrl, policy, out_telemetry);
  mf_power_policy_v1 active{};
  active.struct_size = static_cast<std::uint32_t>(sizeof(active));
  if (mf_amd_power_get_policy(ctrl, &active) == MF_BACKEND_SUCCESS) {
    broadcast_queue_power_hints_locked(*inst, device_index, active);
  }
  return st;
}

mf_backend_status_v1 vuni_read_power_telemetry(mf_backend_instance_v1 instance,
                                               std::uint32_t device_index,
                                               mf_power_telemetry_v1* out_telemetry) {
  auto inst = lookup_instance(instance);
  if (!inst || out_telemetry == nullptr ||
      out_telemetry->struct_size < sizeof(mf_power_telemetry_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (device_index >= inst->power_controllers.size() || !inst->power_controllers[device_index]) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return mf_amd_power_read_telemetry(inst->power_controllers[device_index].get(), out_telemetry);
}

mf_backend_status_v1 vuni_restore_power_defaults(mf_backend_instance_v1 instance,
                                                 std::uint32_t device_index) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (device_index >= inst->power_controllers.size() || !inst->power_controllers[device_index]) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  auto* ctrl = inst->power_controllers[device_index].get();
  const auto st = mf_amd_power_restore(ctrl);
  mf_power_policy_v1 active{};
  active.struct_size = static_cast<std::uint32_t>(sizeof(active));
  if (mf_amd_power_get_policy(ctrl, &active) == MF_BACKEND_SUCCESS) {
    broadcast_queue_power_hints_locked(*inst, device_index, active);
  }
  return st;
}

} // extern "C"

} // namespace

extern "C" const mf_backend_api_v1* mf_platform_vulkan_uni_get_api_v1(void) {
  static const mf_backend_power_ext_v1 kPowerExt = [] {
    mf_backend_power_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_POWER_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_power_ext_v1));
    ext.header.next = nullptr;
    ext.query_power_caps = &vuni_query_power_caps;
    ext.get_power_policy = &vuni_get_power_policy;
    ext.set_power_policy = &vuni_set_power_policy;
    ext.read_power_telemetry = &vuni_read_power_telemetry;
    ext.restore_power_defaults = &vuni_restore_power_defaults;
    return ext;
  }();

  static const mf_backend_profiling_ext_v1 kProfilingExt = [] {
    mf_backend_profiling_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_PROFILING_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_profiling_ext_v1));
    ext.header.next = &kPowerExt;
    ext.query_timestamp_info = &vuni_query_timestamp_info;
    ext.queue_set_timestamps = &vuni_queue_set_timestamps;
    ext.queue_begin_scope = &vuni_queue_begin_scope;
    ext.queue_end_scope = &vuni_queue_end_scope;
    ext.queue_read_timestamps = &vuni_queue_read_timestamps;
    ext.graph_read_timestamps = &vuni_graph_read_timestamps;
    return ext;
  }();

  static const mf_backend_comm_ext_v1 kCommExt = [] {
    mf_backend_comm_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_COMM_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_comm_ext_v1));
    ext.header.next = &kProfilingExt;
    ext.query_comm_caps = &vuni_query_comm_caps;
    ext.allocate_symmetric_memory = &vuni_allocate_symmetric_memory;
    ext.export_ipc_memory = &vuni_export_ipc_memory;
    ext.import_ipc_memory = &vuni_import_ipc_memory;
    ext.peer_copy = &vuni_peer_copy;
    ext.collective_issue = &vuni_collective_issue;
    ext.collective_complete = &vuni_collective_complete;
    ext.watchdog_arm = &vuni_watchdog_arm;
    ext.watchdog_poll = &vuni_watchdog_poll;
    ext.watchdog_reset = &vuni_watchdog_reset;
    return ext;
  }();

  static const mf_backend_fastpath_ext_v1 kFastpathExt = [] {
    mf_backend_fastpath_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_FASTPATH_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_fastpath_ext_v1));
    ext.header.next = &kCommExt;
    ext.query_fastpath_caps = &vuni_query_fastpath_caps;
    ext.allocate_memory_ex = &vuni_allocate_memory_ex;
    ext.import_host_memory = &vuni_import_host_memory;
    ext.get_memory_info = &vuni_get_memory_info;
    ext.create_queue_ex = &vuni_create_queue_ex;
    ext.flush_queue = &vuni_flush_queue;
    ext.queue_wait_event = &vuni_queue_wait_event;
    ext.copy_batch = &vuni_copy_batch;
    ext.begin_capture = &vuni_begin_capture;
    ext.end_capture = &vuni_end_capture;
    ext.replay_graph = &vuni_replay_graph;
    ext.destroy_graph = &vuni_destroy_graph;
    ext.submit_raw = &vuni_submit_raw_bda;
    return ext;
  }();

  static const mf_backend_vulkan_uni_ext_v1 kVulkanUniExt = [] {
    mf_backend_vulkan_uni_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_VULKAN_UNI_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_vulkan_uni_ext_v1));
    ext.header.next = &kFastpathExt;
    ext.query_device_caps = &vuni_query_device_caps;
    ext.flush_queue = &vuni_flush_queue;
    ext.begin_capture = &vuni_begin_capture;
    ext.end_capture = &vuni_end_capture;
    ext.replay_graph = &vuni_replay_graph;
    ext.destroy_graph = &vuni_destroy_graph;
    ext.import_host_memory = &vuni_import_host_memory;
    ext.queue_wait_event = &vuni_queue_wait_event;
    ext.get_memory_info = &vuni_get_memory_info;
    ext.allocate_host_cached = &vuni_allocate_host_cached;
    ext.submit_raw_bda = &vuni_submit_raw_bda;
    return ext;
  }();

  static const mf_backend_descriptor_ext_v1 kDescriptor = [] {
    mf_backend_descriptor_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_DESCRIPTOR_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_descriptor_ext_v1));
    ext.header.next = &kVulkanUniExt;
    ext.backend_class = MF_BACKEND_CLASS_PORTABLE_API;
    ext.argument_format = MF_BACKEND_ARG_FORMAT_PACKED_48B;
    ext.artifact_formats = MF_BACKEND_ARTIFACT_SPIRV;
    ext.device_kind = MF_BACKEND_DEVICE_KIND_GPU;
    ext.target_arch = MF_BACKEND_ARCH_VULKAN_SPIRV;
    constexpr char kId[] = "vulkan-uni";
    std::memcpy(ext.backend_id, kId, sizeof(kId) - 1U);
    return ext;
  }();

  static const mf_backend_api_v1 kApi = [] {
    mf_backend_api_v1 table = {};
    table.header.abi_version = MF_BACKEND_ABI_VERSION_1;
    table.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_api_v1));
    table.header.capabilities = kCapabilities;
    table.header.extensions = &kDescriptor;
    table.create_instance = &vuni_create_instance;
    table.destroy_instance = &vuni_destroy_instance;
    table.enumerate_devices = &vuni_enumerate_devices;
    table.load_module = &vuni_load_module;
    table.unload_module = &vuni_unload_module;
    table.create_context = &vuni_create_context;
    table.destroy_context = &vuni_destroy_context;
    table.create_queue = &vuni_create_queue;
    table.destroy_queue = &vuni_destroy_queue;
    table.allocate_memory = &vuni_allocate_memory;
    table.free_memory = &vuni_free_memory;
    table.submit = &vuni_submit;
    table.copy = &vuni_copy;
    table.create_event = &vuni_create_event;
    table.destroy_event = &vuni_destroy_event;
    table.query_event = &vuni_query_event;
    table.wait_event = &vuni_wait_event;
    table.synchronize_queue = &vuni_synchronize_queue;
    table.read_metrics = &vuni_read_metrics;
    return table;
  }();

  return &kApi;
}

extern "C" std::uint64_t mf_platform_vulkan_uni_min_ssbo_offset_alignment_v1(
    mf_backend_instance_v1 instance, std::uint32_t device_index) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return 0ULL;
  }
  std::shared_lock lock(inst->table_mutex);
  if (!inst->uni || device_index >= inst->uni->devices().size()) {
    return 0ULL;
  }
  return static_cast<std::uint64_t>(
      inst->uni->devices()[device_index].min_storage_buffer_offset_alignment);
}

extern "C" mf_backend_status_v1 mf_platform_vulkan_uni_max_workgroup_count_v1(
    mf_backend_instance_v1 instance, std::uint32_t device_index, std::uint32_t out_counts[3]) {
  if (out_counts == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (!inst->uni || device_index >= inst->uni->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto& counts = inst->uni->devices()[device_index].max_compute_workgroup_count;
  out_counts[0] = counts[0];
  out_counts[1] = counts[1];
  out_counts[2] = counts[2];
  return MF_BACKEND_SUCCESS;
}

extern "C" void* mf_platform_vulkan_uni_resolve_queue_v1(mf_backend_instance_v1 instance,
                                                         mf_backend_queue_v1 queue) {
  InstanceReadGuard inst(instance);
  if (!inst) {
    return nullptr;
  }
  StripedSharedLockGuard lock(inst->table_mutex, inst.stripe);
  auto* qrec = inst->queues.find(queue);
  return (qrec != nullptr && *qrec) ? (*qrec)->queue.get() : nullptr;
}

extern "C" const void* mf_platform_vulkan_uni_resolve_pipeline_v1(mf_backend_instance_v1 instance,
                                                                  mf_backend_module_v1 module) {
  InstanceReadGuard inst(instance);
  if (!inst) {
    return nullptr;
  }
  StripedSharedLockGuard lock(inst->table_mutex, inst.stripe);
  auto* mrec = inst->modules.find(module);
  return (mrec != nullptr && *mrec) ? (*mrec)->pipeline.get() : nullptr;
}

extern "C" mf_backend_status_v1 mf_platform_vulkan_uni_query_mem_desc_v1(
    mf_backend_instance_v1 instance, mf_backend_memory_v1 memory,
    mf_vulkan_uni_mem_desc_v1* out_desc) {
  if (out_desc == nullptr || memory == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  InstanceReadGuard inst(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  StripedSharedLockGuard lock(inst->table_mutex, inst.stripe);
  const auto* mrec = inst->memories.find(memory);
  if (mrec == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  static_assert(sizeof(VkBuffer) == sizeof(std::uint64_t));
  std::uint64_t buf_bits = 0U;
  std::memcpy(&buf_bits, &mrec->alloc.buffer, sizeof(buf_bits));
  out_desc->vk_buffer = buf_bits;
  out_desc->base_offset = static_cast<std::uint64_t>(mrec->alloc.offset);
  out_desc->requested_size = static_cast<std::uint64_t>(mrec->alloc.requested_size);
  out_desc->bda = mrec->alloc.bda;
  return MF_BACKEND_SUCCESS;
}

extern "C" mf_backend_status_v1 mf_platform_vulkan_uni_submit_fast_v1(
    void* resolved_queue, const void* resolved_pipeline,
    const mf_vulkan_uni_fast_dispatch_v1* dispatch, std::uint64_t* out_timeline) {
  if (__builtin_expect(resolved_queue == nullptr || resolved_pipeline == nullptr ||
                           dispatch == nullptr || dispatch->grid[0] == 0U ||
                           dispatch->grid[1] == 0U || dispatch->grid[2] == 0U,
                       0)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return static_cast<vu::UniQueue*>(resolved_queue)
      ->record_dispatch_fast(*static_cast<const vu::UniPipeline*>(resolved_pipeline), *dispatch,
                             out_timeline);
}

extern "C" mf_backend_status_v1 mf_platform_vulkan_uni_submit_fast_and_flush_v1(
    void* resolved_queue, const void* resolved_pipeline,
    const mf_vulkan_uni_fast_dispatch_v1* dispatch, std::uint64_t* out_timeline) {
  if (__builtin_expect(resolved_queue == nullptr || resolved_pipeline == nullptr ||
                           dispatch == nullptr || dispatch->grid[0] == 0U ||
                           dispatch->grid[1] == 0U || dispatch->grid[2] == 0U,
                       0)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return static_cast<vu::UniQueue*>(resolved_queue)
      ->record_dispatch_fast_and_flush(*static_cast<const vu::UniPipeline*>(resolved_pipeline),
                                       *dispatch, out_timeline);
}

extern "C" void mf_platform_vulkan_uni_preopen_next_slot_v1(void* resolved_queue) {
  if (__builtin_expect(resolved_queue != nullptr, 1)) {
    static_cast<vu::UniQueue*>(resolved_queue)->preopen_next_slot();
  }
}

extern "C" mf_backend_status_v1 mf_platform_vulkan_uni_submit_fast_extra_buffers_v1(
    void* resolved_queue, const void* resolved_pipeline,
    const mf_vulkan_uni_fast_dispatch_v1* dispatch, const std::uint64_t* extra_vk_buffers,
    std::uint32_t extra_vk_buffer_count, std::uint64_t* out_timeline) {
  if (__builtin_expect(resolved_queue == nullptr || resolved_pipeline == nullptr ||
                           dispatch == nullptr || dispatch->grid[0] == 0U ||
                           dispatch->grid[1] == 0U || dispatch->grid[2] == 0U,
                       0)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return static_cast<vu::UniQueue*>(resolved_queue)
      ->record_dispatch_fast_extra_buffers(*static_cast<const vu::UniPipeline*>(resolved_pipeline),
                                           *dispatch, extra_vk_buffers, extra_vk_buffer_count,
                                           out_timeline);
}

extern "C" mf_backend_status_v1 mf_platform_vulkan_uni_submit_batch_fast_v1(
    void* resolved_queue, const mf_vulkan_uni_fast_batch_item_v1* items, std::uint32_t item_count,
    std::uint64_t* out_timelines) {
  if (__builtin_expect(resolved_queue == nullptr || (item_count > 0U && items == nullptr), 0)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (__builtin_expect(item_count == 0U, 0)) {
    return MF_BACKEND_SUCCESS;
  }
  return static_cast<vu::UniQueue*>(resolved_queue)
      ->record_dispatch_batch_fast(items, item_count, out_timelines);
}

extern "C" void mf_platform_vulkan_uni_begin_batch_fast_v1(void* resolved_queue) {
  if (__builtin_expect(resolved_queue != nullptr, 1)) {
    static_cast<vu::UniQueue*>(resolved_queue)->begin_batch_fast();
  }
}

extern "C" mf_backend_status_v1 mf_platform_vulkan_uni_submit_fast_locked_v1(
    void* resolved_queue, const void* resolved_pipeline,
    const mf_vulkan_uni_fast_dispatch_v1* dispatch, std::uint64_t* out_timeline) {
  if (__builtin_expect(resolved_queue == nullptr || resolved_pipeline == nullptr ||
                           dispatch == nullptr || dispatch->grid[0] == 0U ||
                           dispatch->grid[1] == 0U || dispatch->grid[2] == 0U,
                       0)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return static_cast<vu::UniQueue*>(resolved_queue)
      ->record_dispatch_fast_locked(*static_cast<const vu::UniPipeline*>(resolved_pipeline),
                                    *dispatch, out_timeline);
}

extern "C" void mf_platform_vulkan_uni_end_batch_fast_v1(void* resolved_queue) {
  if (__builtin_expect(resolved_queue != nullptr, 1)) {
    static_cast<vu::UniQueue*>(resolved_queue)->end_batch_fast();
  }
}

extern "C" mf_backend_status_v1 mf_platform_vulkan_uni_poll_timeline_v1(void* resolved_queue,
                                                                        std::uint64_t timeline,
                                                                        std::uint32_t* out_complete) {
  if (resolved_queue == nullptr || out_complete == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return static_cast<vu::UniQueue*>(resolved_queue)->poll_timeline(timeline, out_complete);
}

extern "C" mf_backend_status_v1 mf_platform_vulkan_uni_wait_timeline_v1(void* resolved_queue,
                                                                        std::uint64_t timeline,
                                                                        std::uint64_t timeout_ns) {
  if (resolved_queue == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return static_cast<vu::UniQueue*>(resolved_queue)->wait_timeline(timeline, timeout_ns);
}

extern "C" mf_backend_status_v1 mf_platform_vulkan_uni_flush_resolved_queue_v1(
    void* resolved_queue) {
  if (resolved_queue == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return static_cast<vu::UniQueue*>(resolved_queue)->flush();
}

extern "C" mf_backend_status_v1 mf_platform_vulkan_uni_sync_resolved_queue_v1(
    void* resolved_queue, std::uint64_t timeout_ns) {
  if (resolved_queue == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return static_cast<vu::UniQueue*>(resolved_queue)->synchronize(timeout_ns);
}

extern "C" const std::uint32_t* mf_platform_vulkan_uni_host_fence_ptr_v1(void* resolved_queue) {
  if (resolved_queue == nullptr) {
    return nullptr;
  }
  return static_cast<vu::UniQueue*>(resolved_queue)->host_fence_ptr();
}
