#ifndef METAFLUX_STORAGE_TIERING_NVME_SPILLER_HPP
#define METAFLUX_STORAGE_TIERING_NVME_SPILLER_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <span>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <utility>
#include <vector>

#include "metaflux/storage/tiering/host_slab.hpp"
#include "metaflux/storage/tiering/slab_pool.hpp"

namespace metaflux::storage::tiering {

namespace detail {

[[nodiscard]] inline std::uint64_t monotonic_time_ns() noexcept {
  struct timespec ts {};
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
    return 0U;
  }
  return static_cast<std::uint64_t>(ts.tv_sec) * UINT64_C(1000000000) +
         static_cast<std::uint64_t>(ts.tv_nsec);
}

[[nodiscard]] inline std::uint64_t monotonic_time_ns_coarse() noexcept {
  struct timespec ts {};
#ifdef CLOCK_MONOTONIC_COARSE
  if (clock_gettime(CLOCK_MONOTONIC_COARSE, &ts) == 0) {
    return static_cast<std::uint64_t>(ts.tv_sec) * UINT64_C(1000000000) +
           static_cast<std::uint64_t>(ts.tv_nsec);
  }
#endif
  return monotonic_time_ns();
}

[[nodiscard]] inline std::size_t parse_nvme_concurrency_env(const char* name,
                                                            std::size_t default_value,
                                                            std::size_t max_value) noexcept {
  if (const char* v = std::getenv(name); v != nullptr && v[0] >= '0' && v[0] <= '9') {
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (end != v && end != nullptr && *end == '\0') {
      return std::clamp<std::size_t>(static_cast<std::size_t>(parsed), std::size_t{1U},
                                     max_value);
    }
  }
  return default_value;
}

[[nodiscard]] inline std::uint64_t parse_nvme_mib_env(const char* name,
                                                      std::uint64_t default_bytes,
                                                      std::uint64_t min_mib,
                                                      std::uint64_t max_mib) noexcept {
  if (const char* v = std::getenv(name); v != nullptr && v[0] >= '0' && v[0] <= '9') {
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 10);
    if (end != v && end != nullptr && *end == '\0' && parsed > 0ULL) {
      const std::uint64_t clamped_mib =
          std::clamp<std::uint64_t>(static_cast<std::uint64_t>(parsed), min_mib, max_mib);
      return clamped_mib * UINT64_C(1024) * UINT64_C(1024);
    }
  }
  return default_bytes;
}

struct NvmeSpillerReserveGuard final {
  std::mutex* mu = nullptr;
  std::condition_variable* cv = nullptr;
  std::uint64_t* next_reserve_seq = nullptr;
  bool released = false;

  void release() noexcept {
    if (!released && mu != nullptr && cv != nullptr && next_reserve_seq != nullptr) {
      released = true;
      {
        std::lock_guard<std::mutex> lock(*mu);
        ++(*next_reserve_seq);
      }
      cv->notify_all();
    }
  }

  ~NvmeSpillerReserveGuard() { release(); }
};

struct NvmeSpillerDmaGuard final {
  std::mutex* mu = nullptr;
  std::condition_variable* cv = nullptr;
  std::size_t* active = nullptr;
  ~NvmeSpillerDmaGuard() noexcept {
    if (mu == nullptr || cv == nullptr || active == nullptr) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(*mu);
      if (*active > 0U) {
        --(*active);
      }
    }
    cv->notify_all();
  }
};

inline void nvme_spiller_on_reserved_cb(void* ctx) {
  if (ctx != nullptr) {
    static_cast<NvmeSpillerReserveGuard*>(ctx)->release();
  }
}

struct SpillWaiterGuard final {
  std::atomic<std::size_t>* active = nullptr;
  std::condition_variable* cv_worker = nullptr;
  std::mutex* reserve_mu = nullptr;
  std::condition_variable* reserve_cv = nullptr;
  explicit SpillWaiterGuard(std::atomic<std::size_t>* a, std::condition_variable* cv,
                            std::mutex* rmu = nullptr,
                            std::condition_variable* rcv = nullptr) noexcept
      : active(a), cv_worker(cv), reserve_mu(rmu), reserve_cv(rcv) {
    if (active != nullptr) {
      const std::size_t prev = active->fetch_add(1U, std::memory_order_acq_rel);
      if (prev == 0U) {
        if (cv_worker != nullptr) {
          cv_worker->notify_all();
        }
        if (reserve_mu != nullptr && reserve_cv != nullptr) {
          {
            std::lock_guard<std::mutex> rlock(*reserve_mu);
          }
          reserve_cv->notify_all();
        }
      }
    }
  }
  SpillWaiterGuard(const SpillWaiterGuard&) = delete;
  SpillWaiterGuard& operator=(const SpillWaiterGuard&) = delete;
  ~SpillWaiterGuard() {
    if (active != nullptr) {
      active->fetch_sub(1U, std::memory_order_release);
    }
  }
};

}  // namespace detail

enum class SpillState : std::uint8_t {
  kEmpty = 0U,
  kCompQueued = 1U,
  kCompressing = 2U,
  kQueued = 3U,
  kWriting = 4U,
  kDone = 5U,
  kFailed = 6U,
};

template <typename DeviceHandleT>
struct SpillSlot final {
  SpillState state = SpillState::kEmpty;
  std::uint64_t object_id = 0U;
  std::uint32_t object_generation = 0U;
  std::uint32_t stored_bytes = 0U;
  std::uint32_t comp_bytes = 0U;
  std::uint64_t logical_bytes = 0U;
  std::uint64_t accounted_bytes = 0U;
  std::uint64_t registered_bytes = 0U;
  std::uint64_t enqueue_seq = 0U;
  bool borrowed = false;
  bool borrowed_comp = false;
  bool stale_write = false;
  std::uint16_t decompress_pins = 0U;
  bool detached_comp = false;
  bool precomp_ready = false;
  bool precomp_attempted = false;
  std::uint8_t spill_prio = 1U;  // 0=GPU RMW-only (m/v), 1=cold H2D, 2=GPU-updated reusable (W), 3=GPU transient (dW)
  bool discard_on_done = false;
  bool erase_on_discard = false;
  std::atomic<bool> discard_requested{false};
  const void* raw_src_ptr = nullptr;
  typename L2SlabPool<DeviceHandleT>::Entry entry;
  AnonymousHostSlab comp_slab;
};

template <typename DeviceHandleT>
struct CompletedSpill final {
  std::uint64_t object_id = 0U;
  std::uint32_t object_generation = 0U;
  std::uint32_t stored_bytes = 0U;
  std::uint32_t comp_bytes = 0U;
  std::uint64_t logical_bytes = 0U;
  bool succeeded = false;
  bool was_borrowed = false;
  bool was_borrowed_comp = false;
  bool was_stale_write = false;
  bool detached_comp = false;
  bool precomp_ready = false;
  typename L2SlabPool<DeviceHandleT>::Entry entry;
  AnonymousHostSlab comp_slab;
};

struct ReclaimedCompData final {
  AnonymousHostSlab comp_slab;
  const void* borrowed_comp_ptr = nullptr;
  std::size_t pinned_slot_idx = ~std::size_t{0};
  std::uint32_t comp_bytes = 0U;
  bool detached_comp = false;
  bool precomp_ready = false;
  bool borrowed_comp = false;
};

// Race-free detached-slab background dirty L2->L3 NVMe spiller.
// Parameterized on DeviceHandleT and SupervisorT so L04 storage/tiering stays
// strictly free of upward L07 runtime/ and L10 services/ dependencies.
template <typename DeviceHandleT, typename SupervisorT>
class NvmeSpiller final {
 public:
  using Entry = typename L2SlabPool<DeviceHandleT>::Entry;
  using Slot = SpillSlot<DeviceHandleT>;
  using Completed = CompletedSpill<DeviceHandleT>;

  static constexpr std::size_t kMaxSlots = 1024U;
  static constexpr std::size_t kSlotHashCap = 2048U;
  static constexpr std::size_t kBitmapWords = (kMaxSlots + 63U) / 64U;
  static constexpr std::int16_t kHashEmpty = -1;
  static_assert((kSlotHashCap & (kSlotHashCap - 1U)) == 0U && kSlotHashCap >= kMaxSlots * 2U);
  static constexpr std::uint64_t kMaxQueuedSpillBytes =
      UINT64_C(2048) * UINT64_C(1024) * UINT64_C(1024);

  [[nodiscard]] static std::uint64_t default_max_queued_spill_bytes() noexcept {
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
      const std::uint64_t total_ram =
          static_cast<std::uint64_t>(pages) * static_cast<std::uint64_t>(page_size);
      constexpr std::uint64_t kMiB = UINT64_C(1024) * UINT64_C(1024);
      if (total_ram >= UINT64_C(28) * UINT64_C(1024) * kMiB) {
        return UINT64_C(8192) * kMiB;
      }
      return std::clamp<std::uint64_t>(total_ram / UINT64_C(6), UINT64_C(256) * kMiB,
                                       UINT64_C(4096) * kMiB);
    }
    return kMaxQueuedSpillBytes;
  }

  static constexpr std::size_t kDefaultMaxDmaWriters = 6U;
  static constexpr std::size_t kExtraPrecompWorkers = 3U;
  static constexpr std::size_t kWorkerCount = kDefaultMaxDmaWriters + kExtraPrecompWorkers;
  static constexpr std::size_t kCompWorkerCount = 6U;
  static constexpr std::size_t kMaxSeqBatch = 4U;
  static constexpr std::size_t kPendingSeqRing = 32U;
  static constexpr std::size_t kPendingSeqMask = kPendingSeqRing - 1U;
  static_assert((kPendingSeqRing & kPendingSeqMask) == 0U && kPendingSeqRing >= kWorkerCount * 2U);

  NvmeSpiller() noexcept {
    slot_hash_.fill(kHashEmpty);
    empty_bitmap_.fill(~UINT64_C(0));
  }
  ~NvmeSpiller() { shutdown(); }
  NvmeSpiller(const NvmeSpiller&) = delete;
  NvmeSpiller& operator=(const NvmeSpiller&) = delete;

  void start(SupervisorT* supervisor, std::uint64_t incarnation, std::uint64_t session_id,
             std::size_t max_slots = kMaxSlots,
             const std::atomic<std::uint64_t>* last_read_ns = nullptr,
             const std::atomic<std::size_t>* prefetch_in_flight = nullptr,
             const std::atomic<std::size_t>* demand_read_waiter = nullptr,
             bool allow_read_deferral = false) noexcept {
    if (running_ || supervisor == nullptr || max_slots == 0U) {
      return;
    }
    supervisor_ = supervisor;
    incarnation_ = incarnation;
    session_id_ = session_id;
    max_slots_ = std::min<std::size_t>(max_slots, kMaxSlots);
    max_active_writers_ = detail::parse_nvme_concurrency_env(
        "METAFLUX_NVME_MAX_ACTIVE_WRITERS", kDefaultMaxDmaWriters, kDefaultMaxDmaWriters);
    const std::size_t default_seq_batch =
        (max_active_writers_ >= std::size_t{2U}) ? std::size_t{2U} : std::size_t{1U};
    seq_batch_size_ = detail::parse_nvme_concurrency_env(
        "METAFLUX_NVME_SEQ_BATCH_SIZE", default_seq_batch, kMaxSeqBatch);
    if (max_active_writers_ < std::size_t{2U}) {
      seq_batch_size_ = std::size_t{1U};
    }
    max_queued_spill_bytes_ = detail::parse_nvme_mib_env(
        "METAFLUX_NVME_MAX_SPILL_MIB", default_max_queued_spill_bytes(), UINT64_C(1),
        UINT64_C(8192));
    allow_read_deferral_ =
        allow_read_deferral &&
        (max_queued_spill_bytes_ >= UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024));
    last_read_ns_ = last_read_ns;
    prefetch_in_flight_ = prefetch_in_flight;
    demand_read_waiter_ = demand_read_waiter;
    next_dispatch_seq_ = 0U;
    next_reserve_seq_ = 0U;
    dma_active_ = 0U;
    seq_batch_active_ = false;
    pending_seq_.fill(nullptr);
    l3_working_set_bytes_.store(0U, std::memory_order_relaxed);
    last_activity_ns_.store(0U, std::memory_order_relaxed);
    precomp_reuse_count_.store(0U, std::memory_order_relaxed);
    for (auto& c : prio_spills_) {
      c.store(0U, std::memory_order_relaxed);
    }
    allowed_dma_writers_.store(max_active_writers_, std::memory_order_release);
    stop_ = false;
    const std::size_t extra_precomp =
        (supervisor_->compress_enabled() && max_active_writers_ >= std::size_t{2U})
            ? kExtraPrecompWorkers
            : std::size_t{0U};
    const std::size_t target_workers = std::min<std::size_t>(
        std::min<std::size_t>(max_active_writers_ + extra_precomp, kWorkerCount), max_slots_);
    try {
      for (std::size_t w = 0U; w < target_workers; ++w) {
        workers_[w] = std::thread([this]() { worker_loop(); });
      }
      running_ = true;
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
      }
      cv_worker_.notify_all();
      for (auto& t : workers_) {
        if (t.joinable()) {
          t.join();
        }
      }
      running_ = false;
      max_slots_ = 0U;
      stop_ = false;
    }
  }

  void wake_workers() noexcept {
    {
      std::lock_guard<std::mutex> lock(mu_);
    }
    cv_worker_.notify_all();
    {
      std::lock_guard<std::mutex> rlock(reserve_mu_);
    }
    reserve_cv_.notify_all();
  }

  void notify_demand_wait_released() noexcept {
    {
      std::lock_guard<std::mutex> rlock(reserve_mu_);
    }
    reserve_cv_.notify_all();
  }

  void stop_worker() noexcept {
    bool any_joinable = false;
    for (const auto& t : workers_) {
      if (t.joinable()) {
        any_joinable = true;
        break;
      }
    }
    if (!any_joinable) {
      for (const auto& t : comp_workers_) {
        if (t.joinable()) {
          any_joinable = true;
          break;
        }
      }
    }
    if (any_joinable) {
      {
        std::lock_guard<std::mutex> lock(mu_);
        stop_ = true;
      }
      cv_comp_.notify_all();
      cv_worker_.notify_all();
      for (auto& t : comp_workers_) {
        if (t.joinable()) {
          t.join();
        }
      }
      for (auto& t : workers_) {
        if (t.joinable()) {
          t.join();
        }
      }
    }
    comp_workers_started_ = false;
    running_ = false;
  }

  void clear_remaining_slots() noexcept {
    for (auto& slot : slots_) {
      slot.entry.reset();
      slot.comp_slab.reset();
      slot.state = SpillState::kEmpty;
      slot.object_id = 0U;
      slot.object_generation = 0U;
      slot.stored_bytes = 0U;
      slot.comp_bytes = 0U;
      slot.logical_bytes = 0U;
      slot.registered_bytes = 0U;
      slot.enqueue_seq = 0U;
      slot.borrowed = false;
      slot.borrowed_comp = false;
      slot.stale_write = false;
      slot.decompress_pins = 0U;
      slot.detached_comp = false;
      slot.precomp_ready = false;
      slot.precomp_attempted = false;
      slot.spill_prio = 1U;
      slot.discard_on_done = false;
      slot.erase_on_discard = false;
      slot.discard_requested.store(false, std::memory_order_relaxed);
      slot.raw_src_ptr = nullptr;
    }
    detached_entries_.clear();
    active_slots_.store(0U, std::memory_order_release);
    completed_slots_.store(0U, std::memory_order_release);
    detached_entry_count_.store(0U, std::memory_order_release);
    comp_in_flight_.store(0U, std::memory_order_release);
    pending_discards_.store(0U, std::memory_order_release);
    active_bytes_.store(0U, std::memory_order_release);
    registered_bytes_.store(0U, std::memory_order_release);
    comp_queued_count_ = 0U;
    compressing_count_ = 0U;
    comp_non_transient_count_ = 0U;
    queued_count_ = 0U;
    writing_count_ = 0U;
    writing_non_transient_count_ = 0U;
    pending_bytes_ = 0U;
    high_water_slot_ = 0U;
    slot_hash_.fill(kHashEmpty);
    empty_bitmap_.fill(~UINT64_C(0));
    comp_queued_bitmap_.fill(0U);
    queued_bitmap_.fill(0U);
    done_bitmap_.fill(0U);
    comp_workers_started_ = false;
    running_ = false;
    stop_ = false;
    seq_batch_active_ = false;
    pending_seq_.fill(nullptr);
  }

  void shutdown() noexcept {
    stop_worker();
    clear_remaining_slots();
  }

  [[nodiscard]] bool enabled() const noexcept { return running_ && max_slots_ > 0U; }
  [[nodiscard]] std::size_t max_slots() const noexcept { return max_slots_; }
  [[nodiscard]] std::size_t active_slot_count() const noexcept {
    return active_slots_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::size_t completed_slot_count() const noexcept {
    return completed_slots_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::size_t detached_entry_count() const noexcept {
    return detached_entry_count_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::size_t comp_in_flight_count() const noexcept {
    return comp_in_flight_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t active_bytes() const noexcept {
    return active_bytes_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t registered_bytes() const noexcept {
    return registered_bytes_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t max_queued_spill_bytes() const noexcept {
    return max_queued_spill_bytes_;
  }
  [[nodiscard]] std::uint64_t wait_ns() const noexcept {
    return wait_ns_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t write_ns() const noexcept {
    return write_ns_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::size_t spill_waiter_count() const noexcept {
    return spill_waiter_active_.load(std::memory_order_acquire);
  }
  [[nodiscard]] const std::atomic<std::size_t>* spill_waiter_counter() const noexcept {
    return &spill_waiter_active_;
  }
  void set_l3_working_set_bytes(std::uint64_t bytes) noexcept {
    l3_working_set_bytes_.store(bytes, std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t prio_spill_count(std::size_t prio) const noexcept {
    return (prio < prio_spills_.size()) ? prio_spills_[prio].load(std::memory_order_relaxed) : 0U;
  }
  [[nodiscard]] std::uint64_t precomp_reuse_count() const noexcept {
    return precomp_reuse_count_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] bool has_free_slot(std::uint64_t next_bytes = 0U) const noexcept {
    const std::size_t active = active_slots_.load(std::memory_order_acquire);
    if (active >= max_slots_) {
      return false;
    }
    if (next_bytes > 0U && active > 0U &&
        active_bytes_.load(std::memory_order_acquire) + next_bytes > max_queued_spill_bytes_) {
      return false;
    }
    return true;
  }

  [[nodiscard]] bool enqueue(std::uint64_t object_id, std::uint32_t generation,
                             std::uint64_t logical_bytes, Entry& entry,
                             bool keep_device_buffer = false,
                             bool detach_after_compress = false,
                             AnonymousHostSlab* prealloc_comp_slab = nullptr,
                             std::uint8_t spill_prio = 1U) noexcept {
    if (!running_ || max_slots_ == 0U || !entry.slab.valid() || logical_bytes == 0U) {
      return false;
    }
    std::size_t new_active = 0U;
    bool routed_to_comp = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stop_) {
        return false;
      }
      const std::size_t cur_active = active_slots_.load(std::memory_order_relaxed);
      if (cur_active > 0U &&
          active_bytes_.load(std::memory_order_relaxed) + logical_bytes > max_queued_spill_bytes_) {
        return false;
      }
      if (slot_hash_find_locked(object_id, generation) < max_slots_) {
        return false;
      }
      const std::size_t free_idx = find_empty_slot_locked();
      if (free_idx >= max_slots_) {
        return false;
      }
      const bool use_stage1_detach =
          detach_after_compress && entry.device_buffer.valid() &&
          logical_bytes <= SupervisorT::kTensorChunkBytes && ensure_comp_workers_locked();
      Slot& slot = slots_[free_idx];
      slot.object_id = object_id;
      slot.object_generation = generation;
      slot.stored_bytes = 0U;
      slot.comp_bytes = 0U;
      slot.logical_bytes = logical_bytes;
      slot.accounted_bytes = logical_bytes;
      slot.enqueue_seq = ++next_seq_;
      slot.borrowed = false;
      slot.borrowed_comp = false;
      slot.stale_write = false;
      slot.decompress_pins = 0U;
      slot.detached_comp = use_stage1_detach;
      slot.precomp_ready = false;
      slot.precomp_attempted = false;
      slot.spill_prio = spill_prio;
      slot.discard_on_done = false;
      slot.erase_on_discard = false;
      slot.discard_requested.store(false, std::memory_order_relaxed);
      slot.raw_src_ptr = entry.slab.data();
      slot.comp_slab.reset();
      if (use_stage1_detach && prealloc_comp_slab != nullptr && prealloc_comp_slab->valid()) {
        slot.comp_slab = std::move(*prealloc_comp_slab);
      }
      if (use_stage1_detach || (keep_device_buffer && entry.device_buffer.valid())) {
        slot.registered_bytes = entry.slab.mapped_size();
        slot.entry = std::move(entry);
        registered_bytes_.store(
            registered_bytes_.load(std::memory_order_relaxed) + slot.registered_bytes,
            std::memory_order_release);
      } else {
        slot.registered_bytes = 0U;
        slot.entry.reset();
        slot.entry.slab = std::move(entry.slab);
      }
      clear_bitmap_bit(empty_bitmap_, free_idx);
      slot_hash_insert_locked(free_idx);
      if (use_stage1_detach) {
        slot.state = SpillState::kCompQueued;
        set_bitmap_bit(comp_queued_bitmap_, free_idx);
        ++comp_queued_count_;
        if (spill_prio < 3U) {
          ++comp_non_transient_count_;
        }
        comp_in_flight_.fetch_add(1U, std::memory_order_release);
        routed_to_comp = true;
      } else {
        slot.state = SpillState::kQueued;
        set_bitmap_bit(queued_bitmap_, free_idx);
        ++queued_count_;
      }
      pending_bytes_ += logical_bytes;
      if (free_idx + 1U > high_water_slot_) {
        high_water_slot_ = free_idx + 1U;
      }
      active_bytes_.store(active_bytes_.load(std::memory_order_relaxed) + logical_bytes,
                          std::memory_order_release);
      new_active = active_slots_.fetch_add(1U, std::memory_order_release) + 1U;
    }
    last_activity_ns_.store(detail::monotonic_time_ns_coarse(), std::memory_order_relaxed);
    if (routed_to_comp) {
      cv_comp_.notify_one();
    } else if (new_active >= 2U) {
      cv_worker_.notify_all();
    } else {
      cv_worker_.notify_one();
    }
    return true;
  }

  [[nodiscard]] bool enqueue_precompressed(std::uint64_t object_id, std::uint32_t generation,
                                           std::uint64_t logical_bytes,
                                           AnonymousHostSlab& comp_slab,
                                           std::uint32_t comp_bytes, bool precomp_ready,
                                           std::uint8_t spill_prio = 1U) noexcept {
    if (!running_ || max_slots_ == 0U || !comp_slab.valid() || logical_bytes == 0U) {
      return false;
    }
    const std::uint64_t accounted =
        (precomp_ready && comp_bytes > 0U && comp_bytes < logical_bytes)
            ? static_cast<std::uint64_t>(comp_bytes)
            : logical_bytes;
    std::size_t new_active = 0U;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stop_) {
        return false;
      }
      const std::size_t cur_active = active_slots_.load(std::memory_order_relaxed);
      if (cur_active > 0U &&
          active_bytes_.load(std::memory_order_relaxed) + accounted > max_queued_spill_bytes_) {
        return false;
      }
      if (slot_hash_find_locked(object_id, generation) < max_slots_) {
        return false;
      }
      const std::size_t free_idx = find_empty_slot_locked();
      if (free_idx >= max_slots_) {
        return false;
      }
      Slot& slot = slots_[free_idx];
      slot.object_id = object_id;
      slot.object_generation = generation;
      slot.stored_bytes = 0U;
      slot.comp_bytes = precomp_ready ? comp_bytes : 0U;
      slot.logical_bytes = logical_bytes;
      slot.accounted_bytes = accounted;
      slot.registered_bytes = 0U;
      slot.enqueue_seq = ++next_seq_;
      slot.borrowed = false;
      slot.borrowed_comp = false;
      slot.stale_write = false;
      slot.decompress_pins = 0U;
      slot.detached_comp = true;
      slot.precomp_ready = precomp_ready;
      slot.precomp_attempted = precomp_ready;
      slot.spill_prio = spill_prio;
      slot.discard_on_done = false;
      slot.erase_on_discard = false;
      slot.discard_requested.store(false, std::memory_order_relaxed);
      slot.entry.reset();
      slot.comp_slab = std::move(comp_slab);
      slot.raw_src_ptr = slot.comp_slab.data();
      slot.state = SpillState::kQueued;
      clear_bitmap_bit(empty_bitmap_, free_idx);
      set_bitmap_bit(queued_bitmap_, free_idx);
      slot_hash_insert_locked(free_idx);
      ++queued_count_;
      pending_bytes_ += accounted;
      if (free_idx + 1U > high_water_slot_) {
        high_water_slot_ = free_idx + 1U;
      }
      active_bytes_.store(active_bytes_.load(std::memory_order_relaxed) + accounted,
                          std::memory_order_release);
      new_active = active_slots_.fetch_add(1U, std::memory_order_release) + 1U;
    }
    last_activity_ns_.store(detail::monotonic_time_ns_coarse(), std::memory_order_relaxed);
    precomp_reuse_count_.fetch_add(1U, std::memory_order_relaxed);
    if (new_active >= 2U) {
      cv_worker_.notify_all();
    } else {
      cv_worker_.notify_one();
    }
    return true;
  }

  void reap_detached_entries(std::vector<Entry>& out_entries) noexcept {
    out_entries.clear();
    if (detached_entry_count_.load(std::memory_order_acquire) == 0U) {
      return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (detached_entries_.empty()) {
      detached_entry_count_.store(0U, std::memory_order_release);
      return;
    }
    out_entries.swap(detached_entries_);
    detached_entry_count_.store(0U, std::memory_order_release);
  }

  [[nodiscard]] bool wait_one_detached_entry(Entry& out_entry) noexcept {
    out_entry.reset();
    std::unique_lock<std::mutex> lock(mu_);
    if (detached_entries_.empty() && comp_queued_count_ == 0U && compressing_count_ == 0U) {
      return false;
    }
    if (detached_entries_.empty()) {
      ++session_waiters_;
      cv_session_.wait(lock, [this]() {
        return !detached_entries_.empty() ||
               (comp_queued_count_ == 0U && compressing_count_ == 0U) || stop_;
      });
      --session_waiters_;
    }
    if (detached_entries_.empty()) {
      return false;
    }
    out_entry = std::move(detached_entries_.back());
    detached_entries_.pop_back();
    detached_entry_count_.store(detached_entries_.size(), std::memory_order_release);
    return true;
  }

  [[nodiscard]] bool enqueue_writeback(std::uint64_t object_id, std::uint32_t generation,
                                       std::uint64_t logical_bytes,
                                       const void* raw_src_ptr) noexcept {
    if (!running_ || max_slots_ == 0U || raw_src_ptr == nullptr || logical_bytes == 0U) {
      return false;
    }
    std::size_t new_active = 0U;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (stop_) {
        return false;
      }
      const std::size_t cur_active = active_slots_.load(std::memory_order_relaxed);
      if (cur_active > 0U &&
          active_bytes_.load(std::memory_order_relaxed) + logical_bytes > max_queued_spill_bytes_) {
        return false;
      }
      if (slot_hash_find_locked(object_id, generation) < max_slots_) {
        return false;
      }
      const std::size_t free_idx = find_empty_slot_locked();
      if (free_idx >= max_slots_) {
        return false;
      }
      Slot& slot = slots_[free_idx];
      slot.state = SpillState::kQueued;
      slot.object_id = object_id;
      slot.object_generation = generation;
      slot.logical_bytes = logical_bytes;
      slot.accounted_bytes = logical_bytes;
      slot.enqueue_seq = ++next_seq_;
      slot.borrowed = true;
      slot.borrowed_comp = false;
      slot.stale_write = false;
      slot.decompress_pins = 0U;
      slot.spill_prio = 1U;
      slot.discard_on_done = false;
      slot.erase_on_discard = false;
      slot.discard_requested.store(false, std::memory_order_relaxed);
      slot.raw_src_ptr = raw_src_ptr;
      slot.entry.reset();
      clear_bitmap_bit(empty_bitmap_, free_idx);
      set_bitmap_bit(queued_bitmap_, free_idx);
      slot_hash_insert_locked(free_idx);
      ++queued_count_;
      pending_bytes_ += logical_bytes;
      if (free_idx + 1U > high_water_slot_) {
        high_water_slot_ = free_idx + 1U;
      }
      active_bytes_.store(active_bytes_.load(std::memory_order_relaxed) + logical_bytes,
                          std::memory_order_release);
      new_active = active_slots_.fetch_add(1U, std::memory_order_release) + 1U;
    }
    if (new_active >= 2U) {
      cv_worker_.notify_all();
    } else {
      cv_worker_.notify_one();
    }
    return true;
  }

  void unpin_borrowed_comp(std::size_t slot_idx) noexcept {
    if (slot_idx >= max_slots_) {
      return;
    }
    bool notify_session = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (slots_[slot_idx].decompress_pins > 0U) {
        if (--slots_[slot_idx].decompress_pins == 0U && session_waiters_ > 0U) {
          notify_session = true;
        }
      }
    }
    if (notify_session) {
      cv_session_.notify_all();
    }
  }

  [[nodiscard]] bool can_prefetch_comp(std::uint64_t object_id,
                                       std::uint32_t generation) noexcept {
    if (active_slots_.load(std::memory_order_acquire) == 0U) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    const std::size_t idx = slot_hash_find_locked(object_id, generation);
    if (idx >= max_slots_) {
      return false;
    }
    const Slot& s = slots_[idx];
    return (s.state == SpillState::kQueued || s.state == SpillState::kWriting ||
            s.state == SpillState::kDone) &&
           s.detached_comp && s.comp_slab.valid() && !s.discard_on_done && !s.stale_write;
  }

  [[nodiscard]] bool can_prefetch_queued_comp(std::uint64_t object_id,
                                              std::uint32_t generation) noexcept {
    if (active_slots_.load(std::memory_order_acquire) == 0U) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    const std::size_t idx = slot_hash_find_locked(object_id, generation);
    if (idx >= max_slots_) {
      return false;
    }
    const Slot& s = slots_[idx];
    return s.state == SpillState::kQueued && s.detached_comp && s.comp_slab.valid() &&
           !s.discard_on_done && !s.stale_write;
  }

  [[nodiscard]] bool pin_comp_for_prefetch(std::uint64_t object_id, std::uint32_t generation,
                                           const void*& out_comp_ptr,
                                           std::uint32_t& out_comp_bytes,
                                           std::uint64_t& out_logical_bytes,
                                           bool& out_precomp_ready,
                                           std::size_t& out_slot_idx) noexcept {
    out_comp_ptr = nullptr;
    out_comp_bytes = 0U;
    out_logical_bytes = 0U;
    out_precomp_ready = false;
    out_slot_idx = kMaxSlots;
    if (active_slots_.load(std::memory_order_acquire) == 0U) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    const std::size_t idx = slot_hash_find_locked(object_id, generation);
    if (idx >= max_slots_) {
      return false;
    }
    Slot& s = slots_[idx];
    if ((s.state != SpillState::kQueued && s.state != SpillState::kWriting &&
         s.state != SpillState::kDone) ||
        !s.detached_comp || !s.comp_slab.valid() || s.discard_on_done || s.stale_write) {
      return false;
    }
    ++s.decompress_pins;
    out_comp_ptr = s.comp_slab.data();
    out_comp_bytes = s.comp_bytes;
    out_logical_bytes = s.logical_bytes;
    out_precomp_ready = s.precomp_ready;
    out_slot_idx = idx;
    return true;
  }

  [[nodiscard]] bool handle_prefetched_reclaim(std::uint64_t object_id, std::uint32_t generation,
                                               bool for_write, bool& out_still_in_flight,
                                               bool& out_wrote_ok,
                                               std::uint32_t& out_stored_bytes,
                                               AnonymousHostSlab& out_comp_slab,
                                               std::uint32_t* out_comp_bytes = nullptr,
                                               bool* out_detached_comp = nullptr,
                                               bool* out_precomp_ready = nullptr) noexcept {
    out_still_in_flight = false;
    out_wrote_ok = false;
    out_stored_bytes = 0U;
    out_comp_slab.reset();
    if (out_comp_bytes != nullptr) {
      *out_comp_bytes = 0U;
    }
    if (out_detached_comp != nullptr) {
      *out_detached_comp = false;
    }
    if (out_precomp_ready != nullptr) {
      *out_precomp_ready = false;
    }
    if (active_slots_.load(std::memory_order_acquire) == 0U) {
      return false;
    }
    last_activity_ns_.store(detail::monotonic_time_ns_coarse(), std::memory_order_relaxed);
    bool wake_reserve = false;
    {
      std::unique_lock<std::mutex> lock(mu_);
      const std::size_t idx = slot_hash_find_locked(object_id, generation);
      if (idx >= max_slots_) {
        return false;
      }
      Slot& s = slots_[idx];
      if (s.state == SpillState::kQueued) {
        if (s.decompress_pins > 0U) {
          ++session_waiters_;
          cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
          --session_waiters_;
        }
        if (s.state == SpillState::kQueued) {
          const std::uint64_t freed_bytes = s.accounted_bytes;
          if (out_comp_bytes != nullptr) {
            *out_comp_bytes = s.comp_bytes;
          }
          if (out_detached_comp != nullptr) {
            *out_detached_comp = s.detached_comp;
          }
          if (out_precomp_ready != nullptr) {
            *out_precomp_ready = s.precomp_ready;
          }
          out_comp_slab = std::move(s.comp_slab);
          s.entry.reset();
          release_slot_to_empty_locked(idx);
          if (queued_count_ > 0U) {
            --queued_count_;
          }
          release_pending_bytes_locked(freed_bytes);
          shrink_high_water_locked();
          release_active_bytes_locked(freed_bytes);
          active_slots_.fetch_sub(1U, std::memory_order_release);
          out_still_in_flight = false;
          out_wrote_ok = false;
          return true;
        }
      }
      if (s.state == SpillState::kWriting) {
        s.borrowed_comp = true;
        if (for_write) {
          s.stale_write = true;
          s.discard_requested.store(true, std::memory_order_release);
          wake_reserve = true;
        }
        out_still_in_flight = true;
      } else if (s.state == SpillState::kDone || s.state == SpillState::kFailed) {
        if (s.decompress_pins > 0U) {
          ++session_waiters_;
          cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
          --session_waiters_;
        }
        const std::uint64_t freed_bytes = s.accounted_bytes;
        out_wrote_ok = (s.state == SpillState::kDone) && !s.stale_write;
        out_stored_bytes = out_wrote_ok ? s.stored_bytes : 0U;
        out_comp_slab = std::move(s.comp_slab);
        s.entry.reset();
        release_slot_to_empty_locked(idx);
        shrink_high_water_locked();
        release_active_bytes_locked(freed_bytes);
        completed_slots_.fetch_sub(1U, std::memory_order_release);
        active_slots_.fetch_sub(1U, std::memory_order_release);
        out_still_in_flight = false;
      } else {
        return false;
      }
    }
    if (wake_reserve) {
      {
        std::lock_guard<std::mutex> rlock(reserve_mu_);
      }
      reserve_cv_.notify_all();
    }
    return true;
  }

  [[nodiscard]] bool promote_borrowed_to_evict(
      std::uint64_t object_id, std::uint32_t generation, Entry& entry, bool& out_already_done,
      bool& out_wrote_ok, std::uint32_t* out_stored_bytes = nullptr,
      bool keep_device_buffer = false, AnonymousHostSlab* out_comp_slab = nullptr,
      bool* out_stale_drained = nullptr, void (*before_wait)(void*) noexcept = nullptr,
      void* before_wait_ctx = nullptr, bool allow_wait = true) noexcept {
    out_already_done = false;
    out_wrote_ok = false;
    if (out_stored_bytes != nullptr) {
      *out_stored_bytes = 0U;
    }
    if (out_comp_slab != nullptr) {
      out_comp_slab->reset();
    }
    if (out_stale_drained != nullptr) {
      *out_stale_drained = false;
    }
    if (active_slots_.load(std::memory_order_acquire) == 0U || !entry.slab.valid()) {
      return false;
    }
    std::unique_lock<std::mutex> lock(mu_);
    const std::size_t idx = slot_hash_find_locked(object_id, generation);
    if (idx >= max_slots_) {
      return false;
    }
    Slot& s = slots_[idx];
    if (!s.borrowed && !s.borrowed_comp) {
      return false;
    }
    if (s.borrowed_comp) {
      if (s.stale_write) {
        if (s.state == SpillState::kQueued) {
          if (s.decompress_pins > 0U) {
            ++session_waiters_;
            cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
            --session_waiters_;
          }
          if (s.state == SpillState::kQueued) {
            const std::uint64_t freed_bytes = s.accounted_bytes;
            if (out_comp_slab != nullptr) {
              *out_comp_slab = std::move(s.comp_slab);
            }
            release_slot_to_empty_locked(idx);
            if (queued_count_ > 0U) {
              --queued_count_;
            }
            release_pending_bytes_locked(freed_bytes);
            shrink_high_water_locked();
            release_active_bytes_locked(freed_bytes);
            active_slots_.fetch_sub(1U, std::memory_order_release);
            if (out_stale_drained != nullptr) {
              *out_stale_drained = true;
            }
            return true;
          }
        }
        if (s.state == SpillState::kWriting) {
          if (!allow_wait) {
            return false;
          }
          if (before_wait != nullptr) {
            lock.unlock();
            before_wait(before_wait_ctx);
            lock.lock();
          }
          if (s.state == SpillState::kWriting) {
            const std::uint64_t wait_t0 = detail::monotonic_time_ns();
            {
              detail::SpillWaiterGuard waiter_guard(&spill_waiter_active_, &cv_worker_,
                                                    &reserve_mu_, &reserve_cv_);
              ++session_waiters_;
              cv_session_.wait(lock, [&]() { return s.state != SpillState::kWriting; });
              --session_waiters_;
            }
            wait_ns_.fetch_add(detail::monotonic_time_ns() - wait_t0, std::memory_order_relaxed);
          }
        }
        if (s.decompress_pins > 0U) {
          ++session_waiters_;
          cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
          --session_waiters_;
        }
        const std::uint64_t freed_bytes = s.accounted_bytes;
        if (out_comp_slab != nullptr) {
          *out_comp_slab = std::move(s.comp_slab);
        }
        release_slot_to_empty_locked(idx);
        shrink_high_water_locked();
        release_active_bytes_locked(freed_bytes);
        completed_slots_.fetch_sub(1U, std::memory_order_release);
        active_slots_.fetch_sub(1U, std::memory_order_release);
        if (out_stale_drained != nullptr) {
          *out_stale_drained = true;
        }
        return true;
      }
      if (s.state == SpillState::kQueued || s.state == SpillState::kWriting) {
        s.borrowed_comp = false;
        out_already_done = false;
        out_wrote_ok = false;
        return true;
      }
      if (s.decompress_pins > 0U) {
        ++session_waiters_;
        cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
        --session_waiters_;
      }
      out_already_done = true;
      out_wrote_ok = (s.state == SpillState::kDone);
      if (out_stored_bytes != nullptr && out_wrote_ok) {
        *out_stored_bytes = s.stored_bytes;
      }
      const std::uint64_t freed_bytes = s.accounted_bytes;
      if (out_comp_slab != nullptr) {
        *out_comp_slab = std::move(s.comp_slab);
      }
      s.entry.reset();
      release_slot_to_empty_locked(idx);
      shrink_high_water_locked();
      release_active_bytes_locked(freed_bytes);
      completed_slots_.fetch_sub(1U, std::memory_order_release);
      active_slots_.fetch_sub(1U, std::memory_order_release);
      return true;
    }
    if (s.state == SpillState::kQueued || s.state == SpillState::kWriting) {
      if (entry.slab.data() != s.raw_src_ptr) {
        return false;
      }
      if (keep_device_buffer && entry.device_buffer.valid()) {
        s.registered_bytes = entry.slab.mapped_size();
        s.entry = std::move(entry);
        registered_bytes_.store(
            registered_bytes_.load(std::memory_order_relaxed) + s.registered_bytes,
            std::memory_order_release);
      } else {
        s.registered_bytes = 0U;
        s.entry.reset();
        s.entry.slab = std::move(entry.slab);
      }
      s.borrowed = false;
      out_already_done = false;
      out_wrote_ok = false;
      return true;
    }
    out_already_done = true;
    out_wrote_ok = (s.state == SpillState::kDone);
    if (out_stored_bytes != nullptr && out_wrote_ok) {
      *out_stored_bytes = s.stored_bytes;
    }
    const std::uint64_t freed_bytes = s.accounted_bytes;
    s.entry.reset();
    release_slot_to_empty_locked(idx);
    shrink_high_water_locked();
    release_active_bytes_locked(freed_bytes);
    completed_slots_.fetch_sub(1U, std::memory_order_release);
    active_slots_.fetch_sub(1U, std::memory_order_release);
    return true;
  }

  void reap_completed(std::span<Completed> out_completed, std::size_t& out_count) noexcept {
    out_count = 0U;
    if (completed_slots_.load(std::memory_order_acquire) == 0U || out_completed.empty()) {
      return;
    }
    const std::size_t out_cap = out_completed.size();
    std::lock_guard<std::mutex> lock(mu_);
    for (std::size_t w = 0U; w < kBitmapWords && out_count < out_cap; ++w) {
      std::uint64_t bits = done_bitmap_[w];
      while (bits != 0U && out_count < out_cap) {
        const std::size_t idx = (w << 6U) + static_cast<std::size_t>(__builtin_ctzll(bits));
        bits &= (bits - 1U);
        Slot& s = slots_[idx];
        if (s.decompress_pins > 0U) {
          continue;
        }
        const std::uint64_t freed_bytes = s.accounted_bytes;
        Completed& dst = out_completed[out_count++];
        dst.object_id = s.object_id;
        dst.object_generation = s.object_generation;
        dst.stored_bytes = (s.state == SpillState::kDone) ? s.stored_bytes : 0U;
        dst.comp_bytes = s.comp_bytes;
        dst.logical_bytes = s.logical_bytes;
        dst.succeeded = (s.state == SpillState::kDone);
        dst.was_borrowed = s.borrowed;
        dst.was_borrowed_comp = s.borrowed_comp;
        dst.was_stale_write = s.stale_write;
        dst.detached_comp = s.detached_comp;
        dst.precomp_ready = s.precomp_ready;
        dst.entry = std::move(s.entry);
        dst.comp_slab = std::move(s.comp_slab);
        release_slot_to_empty_locked(idx);
        release_active_bytes_locked(freed_bytes);
        completed_slots_.fetch_sub(1U, std::memory_order_release);
        active_slots_.fetch_sub(1U, std::memory_order_release);
      }
    }
    shrink_high_water_locked();
  }

  [[nodiscard]] bool wait_one_completed(Completed& out_completed,
                                        void (*before_wait)(void*) noexcept = nullptr,
                                        void* before_wait_ctx = nullptr,
                                        std::uint64_t wake_if_free_bytes = 0U,
                                        bool* out_woke_free = nullptr) noexcept {
    if (out_woke_free != nullptr) {
      *out_woke_free = false;
    }
    if (active_slots_.load(std::memory_order_acquire) == 0U) {
      return false;
    }
    std::unique_lock<std::mutex> lock(mu_);
    auto can_fit_free = [this, wake_if_free_bytes]() -> bool {
      if (wake_if_free_bytes == 0U) {
        return false;
      }
      const std::size_t active = active_slots_.load(std::memory_order_relaxed);
      if (active >= max_slots_) {
        return false;
      }
      return active == 0U ||
             active_bytes_.load(std::memory_order_relaxed) + wake_if_free_bytes <=
                 max_queued_spill_bytes_;
    };
    auto find_completed = [this]() -> std::size_t {
      if (completed_slots_.load(std::memory_order_relaxed) == 0U) {
        return kMaxSlots;
      }
      std::size_t best = kMaxSlots;
      std::uint64_t best_seq = std::numeric_limits<std::uint64_t>::max();
      for (std::size_t w = 0U; w < kBitmapWords; ++w) {
        std::uint64_t bits = done_bitmap_[w];
        while (bits != 0U) {
          const std::size_t idx = (w << 6U) + static_cast<std::size_t>(__builtin_ctzll(bits));
          bits &= (bits - 1U);
          if (slots_[idx].decompress_pins == 0U && slots_[idx].enqueue_seq < best_seq) {
            best_seq = slots_[idx].enqueue_seq;
            best = idx;
          }
        }
      }
      return best;
    };
    auto has_pending_work = [this]() -> bool {
      return writing_count_ > 0U || compressing_count_ > 0U ||
             (!stop_ && (queued_count_ > 0U || comp_queued_count_ > 0U));
    };

    std::size_t idx = find_completed();
    if (idx >= max_slots_) {
      if (can_fit_free()) {
        if (out_woke_free != nullptr) {
          *out_woke_free = true;
        }
        return true;
      }
      if (!has_pending_work()) {
        return false;
      }
      if (before_wait != nullptr) {
        lock.unlock();
        before_wait(before_wait_ctx);
        lock.lock();
      }
      const std::uint64_t wait_t0 = detail::monotonic_time_ns();
      {
        detail::SpillWaiterGuard waiter_guard(&spill_waiter_active_, &cv_worker_, &reserve_mu_,
                                              &reserve_cv_);
        ++session_waiters_;
        cv_session_.wait(lock, [&]() {
          return find_completed() < max_slots_ || can_fit_free() || !has_pending_work();
        });
        --session_waiters_;
      }
      wait_ns_.fetch_add(detail::monotonic_time_ns() - wait_t0, std::memory_order_relaxed);
      idx = find_completed();
      if (idx >= max_slots_) {
        if (can_fit_free()) {
          if (out_woke_free != nullptr) {
            *out_woke_free = true;
          }
          return true;
        }
        return false;
      }
    }

    Slot& s = slots_[idx];
    const std::uint64_t freed_bytes = s.accounted_bytes;
    out_completed.object_id = s.object_id;
    out_completed.object_generation = s.object_generation;
    out_completed.stored_bytes = (s.state == SpillState::kDone) ? s.stored_bytes : 0U;
    out_completed.comp_bytes = s.comp_bytes;
    out_completed.logical_bytes = s.logical_bytes;
    out_completed.succeeded = (s.state == SpillState::kDone);
    out_completed.was_borrowed = s.borrowed;
    out_completed.was_borrowed_comp = s.borrowed_comp;
    out_completed.was_stale_write = s.stale_write;
    out_completed.detached_comp = s.detached_comp;
    out_completed.precomp_ready = s.precomp_ready;
    out_completed.entry = std::move(s.entry);
    out_completed.comp_slab = std::move(s.comp_slab);
    release_slot_to_empty_locked(idx);
    shrink_high_water_locked();
    release_active_bytes_locked(freed_bytes);
    completed_slots_.fetch_sub(1U, std::memory_order_release);
    active_slots_.fetch_sub(1U, std::memory_order_release);
    return true;
  }

  [[nodiscard]] bool reclaim_object(std::uint64_t object_id, std::uint32_t generation,
                                    Entry& out_entry, bool& out_wrote_ok, bool allow_borrow,
                                    bool& out_borrowed,
                                    void (*before_wait)(void*) noexcept = nullptr,
                                    void* before_wait_ctx = nullptr,
                                    std::uint32_t* out_stored_bytes = nullptr,
                                    ReclaimedCompData* out_comp_data = nullptr) noexcept {
    out_wrote_ok = false;
    out_borrowed = false;
    if (out_stored_bytes != nullptr) {
      *out_stored_bytes = 0U;
    }
    if (out_comp_data != nullptr) {
      out_comp_data->comp_slab.reset();
      out_comp_data->borrowed_comp_ptr = nullptr;
      out_comp_data->pinned_slot_idx = kMaxSlots;
      out_comp_data->comp_bytes = 0U;
      out_comp_data->detached_comp = false;
      out_comp_data->precomp_ready = false;
      out_comp_data->borrowed_comp = false;
    }
    if (active_slots_.load(std::memory_order_acquire) == 0U) {
      return false;
    }
    last_activity_ns_.store(detail::monotonic_time_ns_coarse(), std::memory_order_relaxed);
    std::unique_lock<std::mutex> lock(mu_);
    const std::size_t idx = slot_hash_find_locked(object_id, generation);
    if (idx >= max_slots_) {
      return false;
    }
    Slot& s = slots_[idx];
    if (s.state == SpillState::kCompQueued) {
      const std::uint64_t freed_bytes = s.accounted_bytes;
      const bool was_non_transient = (s.spill_prio < 3U);
      out_entry = std::move(s.entry);
      if (out_comp_data != nullptr && s.comp_slab.valid()) {
        out_comp_data->comp_slab = std::move(s.comp_slab);
        out_comp_data->detached_comp = false;
      }
      out_wrote_ok = false;
      out_borrowed = false;
      release_slot_to_empty_locked(idx);
      if (comp_queued_count_ > 0U) {
        --comp_queued_count_;
      }
      if (was_non_transient && comp_non_transient_count_ > 0U) {
        --comp_non_transient_count_;
      }
      comp_in_flight_.fetch_sub(1U, std::memory_order_release);
      release_pending_bytes_locked(freed_bytes);
      shrink_high_water_locked();
      release_active_bytes_locked(freed_bytes);
      active_slots_.fetch_sub(1U, std::memory_order_release);
      return true;
    }
    if (s.state == SpillState::kCompressing) {
      if (before_wait != nullptr) {
        lock.unlock();
        before_wait(before_wait_ctx);
        lock.lock();
      }
      if (s.state == SpillState::kCompressing) {
        const std::uint64_t wait_t0 = detail::monotonic_time_ns();
        ++session_waiters_;
        cv_session_.wait(lock, [&]() { return s.state != SpillState::kCompressing; });
        --session_waiters_;
        wait_ns_.fetch_add(detail::monotonic_time_ns() - wait_t0, std::memory_order_relaxed);
      }
    }
    if (s.state == SpillState::kQueued) {
      if (s.decompress_pins > 0U) {
        ++session_waiters_;
        cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
        --session_waiters_;
      }
      if (s.state == SpillState::kQueued) {
        const std::uint64_t freed_bytes = s.accounted_bytes;
        if (s.detached_comp) {
          if (out_comp_data != nullptr) {
            out_comp_data->comp_slab = std::move(s.comp_slab);
            out_comp_data->comp_bytes = s.comp_bytes;
            out_comp_data->detached_comp = true;
            out_comp_data->precomp_ready = s.precomp_ready;
          } else {
            out_entry.reset();
            out_entry.slab = std::move(s.comp_slab);
          }
        } else {
          out_entry = std::move(s.entry);
        }
        out_wrote_ok = false;
        out_borrowed = false;
        release_slot_to_empty_locked(idx);
        if (queued_count_ > 0U) {
          --queued_count_;
        }
        release_pending_bytes_locked(freed_bytes);
        shrink_high_water_locked();
        release_active_bytes_locked(freed_bytes);
        active_slots_.fetch_sub(1U, std::memory_order_release);
        return true;
      }
    }
    if (s.state == SpillState::kWriting) {
      if (s.detached_comp && s.comp_slab.valid() && !s.discard_on_done &&
          out_comp_data != nullptr) {
        s.borrowed_comp = true;
        ++s.decompress_pins;
        bool wake_reserve = false;
        if (!allow_borrow) {
          s.stale_write = true;
          s.discard_requested.store(true, std::memory_order_release);
          wake_reserve = true;
        }
        out_comp_data->borrowed_comp = true;
        out_comp_data->borrowed_comp_ptr = s.comp_slab.data();
        out_comp_data->pinned_slot_idx = idx;
        out_comp_data->comp_bytes = s.comp_bytes;
        out_comp_data->detached_comp = true;
        out_comp_data->precomp_ready = s.precomp_ready;
        out_wrote_ok = false;
        out_borrowed = true;
        lock.unlock();
        if (wake_reserve) {
          {
            std::lock_guard<std::mutex> rlock(reserve_mu_);
          }
          reserve_cv_.notify_all();
        }
        return true;
      }
      if (allow_borrow && !s.borrowed && !s.detached_comp) {
        s.borrowed = true;
        release_registered_bytes_locked(s.registered_bytes);
        s.registered_bytes = 0U;
        out_entry = std::move(s.entry);
        out_wrote_ok = false;
        out_borrowed = true;
        return true;
      }
      if (before_wait != nullptr) {
        lock.unlock();
        before_wait(before_wait_ctx);
        lock.lock();
      }
      if (s.state == SpillState::kWriting) {
        const std::uint64_t wait_t0 = detail::monotonic_time_ns();
        {
          detail::SpillWaiterGuard waiter_guard(&spill_waiter_active_, &cv_worker_, &reserve_mu_,
                                                &reserve_cv_);
          ++session_waiters_;
          cv_session_.wait(lock, [&]() { return s.state != SpillState::kWriting; });
          --session_waiters_;
        }
        wait_ns_.fetch_add(detail::monotonic_time_ns() - wait_t0, std::memory_order_relaxed);
      }
    }
    if (s.decompress_pins > 0U) {
      ++session_waiters_;
      cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
      --session_waiters_;
    }
    const std::uint64_t freed_bytes = s.accounted_bytes;
    out_wrote_ok = (s.state == SpillState::kDone);
    if (out_stored_bytes != nullptr && out_wrote_ok) {
      *out_stored_bytes = s.stored_bytes;
    }
    if (s.detached_comp) {
      if (out_comp_data != nullptr) {
        out_comp_data->comp_slab = std::move(s.comp_slab);
        out_comp_data->comp_bytes = s.comp_bytes;
        out_comp_data->detached_comp = true;
        out_comp_data->precomp_ready = s.precomp_ready;
      } else {
        out_entry.reset();
        out_entry.slab = std::move(s.comp_slab);
      }
    } else if (!s.borrowed) {
      out_entry = std::move(s.entry);
    }
    out_borrowed = false;
    release_slot_to_empty_locked(idx);
    shrink_high_water_locked();
    release_active_bytes_locked(freed_bytes);
    completed_slots_.fetch_sub(1U, std::memory_order_release);
    active_slots_.fetch_sub(1U, std::memory_order_release);
    return true;
  }

  [[nodiscard]] bool wait_borrowed_complete(std::uint64_t object_id, std::uint32_t generation,
                                            bool& out_wrote_ok,
                                            void (*before_wait)(void*) noexcept = nullptr,
                                            void* before_wait_ctx = nullptr,
                                            std::uint32_t* out_stored_bytes = nullptr,
                                            bool* out_still_in_flight = nullptr,
                                            AnonymousHostSlab* out_comp_slab = nullptr) noexcept {
    out_wrote_ok = false;
    if (out_stored_bytes != nullptr) {
      *out_stored_bytes = 0U;
    }
    if (out_still_in_flight != nullptr) {
      *out_still_in_flight = false;
    }
    if (out_comp_slab != nullptr) {
      out_comp_slab->reset();
    }
    if (active_slots_.load(std::memory_order_acquire) == 0U) {
      return false;
    }
    std::unique_lock<std::mutex> lock(mu_);
    const std::size_t idx = slot_hash_find_locked(object_id, generation);
    if (idx >= max_slots_) {
      return false;
    }
    Slot& s = slots_[idx];
    if (s.state == SpillState::kQueued) {
      if (s.decompress_pins > 0U) {
        ++session_waiters_;
        cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
        --session_waiters_;
      }
      if (s.state == SpillState::kQueued) {
        const std::uint64_t freed_bytes = s.accounted_bytes;
        out_wrote_ok = false;
        if (out_comp_slab != nullptr && s.comp_slab.valid()) {
          *out_comp_slab = std::move(s.comp_slab);
        }
        s.entry.reset();
        release_slot_to_empty_locked(idx);
        if (queued_count_ > 0U) {
          --queued_count_;
        }
        release_pending_bytes_locked(freed_bytes);
        shrink_high_water_locked();
        release_active_bytes_locked(freed_bytes);
        active_slots_.fetch_sub(1U, std::memory_order_release);
        return true;
      }
    }
    if (s.state == SpillState::kWriting) {
      if (s.borrowed_comp && out_still_in_flight != nullptr) {
        s.stale_write = true;
        s.discard_requested.store(true, std::memory_order_release);
        *out_still_in_flight = true;
        lock.unlock();
        {
          std::lock_guard<std::mutex> rlock(reserve_mu_);
        }
        reserve_cv_.notify_all();
        return true;
      }
      if (before_wait != nullptr) {
        lock.unlock();
        before_wait(before_wait_ctx);
        lock.lock();
      }
      if (s.state == SpillState::kWriting) {
        const std::uint64_t wait_t0 = detail::monotonic_time_ns();
        {
          detail::SpillWaiterGuard waiter_guard(&spill_waiter_active_, &cv_worker_, &reserve_mu_,
                                                &reserve_cv_);
          ++session_waiters_;
          cv_session_.wait(lock, [&]() { return s.state != SpillState::kWriting; });
          --session_waiters_;
        }
        wait_ns_.fetch_add(detail::monotonic_time_ns() - wait_t0, std::memory_order_relaxed);
      }
    }
    if (s.decompress_pins > 0U) {
      ++session_waiters_;
      cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
      --session_waiters_;
    }
    const std::uint64_t freed_bytes = s.accounted_bytes;
    out_wrote_ok = (s.state == SpillState::kDone) && !s.stale_write;
    if (out_stored_bytes != nullptr && out_wrote_ok) {
      *out_stored_bytes = s.stored_bytes;
    }
    if (out_comp_slab != nullptr && s.comp_slab.valid()) {
      *out_comp_slab = std::move(s.comp_slab);
    }
    s.entry.reset();
    release_slot_to_empty_locked(idx);
    shrink_high_water_locked();
    release_active_bytes_locked(freed_bytes);
    completed_slots_.fetch_sub(1U, std::memory_order_release);
    active_slots_.fetch_sub(1U, std::memory_order_release);
    return true;
  }

  [[nodiscard]] bool cancel_and_reclaim(std::uint64_t object_id, std::uint32_t generation,
                                        Entry& out_entry, bool& out_wrote_ok,
                                        void (*before_wait)(void*) noexcept = nullptr,
                                        void* before_wait_ctx = nullptr,
                                        ReclaimedCompData* out_comp_data = nullptr) noexcept {
    bool borrowed = false;
    return reclaim_object(object_id, generation, out_entry, out_wrote_ok, false, borrowed,
                          before_wait, before_wait_ctx, nullptr, out_comp_data);
  }

  [[nodiscard]] bool has_pending_discards() const noexcept {
    return pending_discards_.load(std::memory_order_acquire) > 0U;
  }

  void drain_pending_discards() noexcept {
    if (pending_discards_.load(std::memory_order_acquire) == 0U) {
      return;
    }
    std::unique_lock<std::mutex> lock(mu_);
    if (pending_discards_.load(std::memory_order_acquire) == 0U) {
      return;
    }
    ++session_waiters_;
    cv_session_.wait(lock, [this]() {
      return stop_ || pending_discards_.load(std::memory_order_acquire) == 0U;
    });
    --session_waiters_;
  }

  [[nodiscard]] bool cancel_or_discard(std::uint64_t object_id, std::uint32_t generation,
                                       bool already_spilled_on_nvme,
                                       AnonymousHostSlab* borrowed_l2_slab, Entry& out_entry,
                                       AnonymousHostSlab& out_comp_slab, bool& out_wrote_ok,
                                       bool& out_deferred_erase) noexcept {
    out_entry.reset();
    out_comp_slab.reset();
    out_wrote_ok = false;
    out_deferred_erase = false;
    if (active_slots_.load(std::memory_order_acquire) == 0U) {
      return false;
    }
    last_activity_ns_.store(detail::monotonic_time_ns_coarse(), std::memory_order_relaxed);
    bool wake_reserve = false;
    {
      std::unique_lock<std::mutex> lock(mu_);
      const std::size_t idx = slot_hash_find_locked(object_id, generation);
      if (idx >= max_slots_) {
        return false;
      }
      Slot& s = slots_[idx];
      if (s.state == SpillState::kCompQueued) {
        const std::uint64_t freed_bytes = s.accounted_bytes;
        const bool was_non_transient = (s.spill_prio < 3U);
        out_entry = std::move(s.entry);
        out_comp_slab = std::move(s.comp_slab);
        release_slot_to_empty_locked(idx);
        if (comp_queued_count_ > 0U) {
          --comp_queued_count_;
        }
        if (was_non_transient && comp_non_transient_count_ > 0U) {
          --comp_non_transient_count_;
        }
        comp_in_flight_.fetch_sub(1U, std::memory_order_release);
        release_pending_bytes_locked(freed_bytes);
        shrink_high_water_locked();
        release_active_bytes_locked(freed_bytes);
        active_slots_.fetch_sub(1U, std::memory_order_release);
        return true;
      }
      if (s.state == SpillState::kQueued) {
        if (s.decompress_pins > 0U) {
          ++session_waiters_;
          cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
          --session_waiters_;
        }
        if (s.state == SpillState::kQueued) {
          const std::uint64_t freed_bytes = s.accounted_bytes;
          if (!s.borrowed) {
            out_entry = std::move(s.entry);
            out_comp_slab = std::move(s.comp_slab);
          }
          release_slot_to_empty_locked(idx);
          if (queued_count_ > 0U) {
            --queued_count_;
          }
          release_pending_bytes_locked(freed_bytes);
          shrink_high_water_locked();
          release_active_bytes_locked(freed_bytes);
          active_slots_.fetch_sub(1U, std::memory_order_release);
          return true;
        }
      }
      if (s.state == SpillState::kCompressing) {
        if (!s.discard_on_done) {
          s.discard_on_done = true;
          pending_discards_.fetch_add(1U, std::memory_order_release);
        }
        s.erase_on_discard = s.erase_on_discard || already_spilled_on_nvme;
        s.discard_requested.store(true, std::memory_order_release);
        out_deferred_erase = true;
        return true;
      }
      if (s.state == SpillState::kWriting) {
        if (s.borrowed) {
          if (borrowed_l2_slab == nullptr || !borrowed_l2_slab->valid() ||
              borrowed_l2_slab->data() != s.raw_src_ptr) {
            return false;
          }
          s.registered_bytes = 0U;
          s.entry.reset();
          s.entry.slab = std::move(*borrowed_l2_slab);
          s.borrowed = false;
        }
        if (!s.discard_on_done) {
          s.discard_on_done = true;
          pending_discards_.fetch_add(1U, std::memory_order_release);
        }
        s.erase_on_discard = s.erase_on_discard || already_spilled_on_nvme;
        s.discard_requested.store(true, std::memory_order_release);
        out_deferred_erase = true;
        wake_reserve = true;
      } else {
        if (s.decompress_pins > 0U) {
          ++session_waiters_;
          cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
          --session_waiters_;
        }
        const std::uint64_t freed_bytes = s.accounted_bytes;
        out_wrote_ok = (s.state == SpillState::kDone);
        if (!s.borrowed) {
          out_entry = std::move(s.entry);
          out_comp_slab = std::move(s.comp_slab);
        }
        release_slot_to_empty_locked(idx);
        shrink_high_water_locked();
        release_active_bytes_locked(freed_bytes);
        completed_slots_.fetch_sub(1U, std::memory_order_release);
        active_slots_.fetch_sub(1U, std::memory_order_release);
        return true;
      }
    }
    if (wake_reserve) {
      {
        std::lock_guard<std::mutex> rlock(reserve_mu_);
      }
      reserve_cv_.notify_all();
    }
    return true;
  }

 private:
  [[nodiscard]] bool ensure_comp_workers_locked() noexcept {
    if (comp_workers_started_) {
      return true;
    }
    if (stop_ || !running_) {
      return false;
    }
    try {
      for (std::size_t w = 0U; w < kCompWorkerCount; ++w) {
        comp_workers_[w] = std::thread([this]() { comp_worker_loop(); });
      }
      comp_workers_started_ = true;
      return true;
    } catch (...) {
      return false;
    }
  }

  void comp_worker_loop() noexcept {
    for (;;) {
      std::size_t chosen = kMaxSlots;
      const void* src_ptr = nullptr;
      std::uint64_t logical_bytes = 0U;
      std::uint8_t slot_prio = 1U;
      AnonymousHostSlab comp_buf;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_comp_.wait(lock, [this]() { return stop_ || comp_queued_count_ > 0U; });
        if (stop_) {
          return;
        }
        std::uint64_t best_seq = std::numeric_limits<std::uint64_t>::max();
        for (std::size_t w = 0U; w < kBitmapWords; ++w) {
          std::uint64_t bits = comp_queued_bitmap_[w];
          while (bits != 0U) {
            const std::size_t idx = (w << 6U) + static_cast<std::size_t>(__builtin_ctzll(bits));
            bits &= (bits - 1U);
            if (slots_[idx].enqueue_seq < best_seq) {
              best_seq = slots_[idx].enqueue_seq;
              chosen = idx;
            }
          }
        }
        if (chosen >= max_slots_) {
          if (stop_) {
            return;
          }
          continue;
        }
        Slot& slot = slots_[chosen];
        slot.state = SpillState::kCompressing;
        clear_bitmap_bit(comp_queued_bitmap_, chosen);
        if (comp_queued_count_ > 0U) {
          --comp_queued_count_;
        }
        ++compressing_count_;
        src_ptr = slot.raw_src_ptr;
        logical_bytes = slot.logical_bytes;
        slot_prio = slot.spill_prio;
        comp_buf = std::move(slot.comp_slab);
      }
      bool precomp_ok = false;
      bool precomp_attempted = false;
      std::uint32_t comp_bytes = 0U;
      if (!slots_[chosen].discard_requested.load(std::memory_order_acquire)) {
        if (!comp_buf.valid()) {
          (void)comp_buf.allocate(logical_bytes, /*huge_align=*/false);
        }
        if (comp_buf.valid() && src_ptr != nullptr && logical_bytes > 0U) {
          const std::uint64_t ws_now = l3_working_set_bytes_.load(std::memory_order_relaxed);
          const std::uint64_t act_now = active_bytes_.load(std::memory_order_relaxed);
          // Bypass Stage-1 CPU compression whenever the spill queue has ample RAM headroom
          // (0.4 ms memcpy vs ~3-11 ms compress + ~2.5 ms synchronous RAM-reclaim decode).
          // Keep p2 (W) and p3 (dW) uncompressed up to 5/8 capacity (the critical flush
          // threshold), then compress above 5/8 so accounted_bytes shrinks and avoids forcing
          // W/dW onto NVMe. Keep p0/p1 gated by ws_now <= 3/4 so likely-spilled m/v slabs
          // still precompress in Stage-1 background workers. Leaving precomp_attempted=false
          // lets worker_loop() compress 100% of slabs that actually spill to NVMe.
          const bool skip_ram_compress =
              allow_read_deferral_ &&
              ((slot_prio >= 2U &&
                act_now <= (max_queued_spill_bytes_ * UINT64_C(5)) / UINT64_C(8)) ||
               (slot_prio < 2U &&
                ws_now <= (max_queued_spill_bytes_ * UINT64_C(3)) / UINT64_C(4) &&
                act_now <= (max_queued_spill_bytes_ * UINT64_C(5)) / UINT64_C(8)));
          if (!skip_ram_compress && supervisor_ != nullptr && supervisor_->compress_enabled()) {
            precomp_attempted = true;
            if (supervisor_->compress_chunk_into(src_ptr, logical_bytes, comp_buf.data(),
                                                 comp_buf.mapped_size(), comp_bytes)) {
              precomp_ok = true;
            } else {
              std::memcpy(comp_buf.data(), src_ptr, static_cast<std::size_t>(logical_bytes));
              precomp_ok = false;
              comp_bytes = 0U;
            }
          } else {
            std::memcpy(comp_buf.data(), src_ptr, static_cast<std::size_t>(logical_bytes));
            precomp_ok = false;
            comp_bytes = 0U;
          }
        }
      }
      std::size_t new_queued = 0U;
      bool notify_session = false;
      bool discarded = false;
      {
        std::unique_lock<std::mutex> lock(mu_);
        Slot& slot = slots_[chosen];
        if (slot.discard_on_done) {
          discarded = true;
          const bool need_erase = slot.erase_on_discard;
          const std::uint64_t disc_obj_id = slot.object_id;
          const std::uint32_t disc_obj_gen = slot.object_generation;
          slot.comp_slab = std::move(comp_buf);
          slot.comp_bytes = 0U;
          slot.precomp_ready = false;
          slot.precomp_attempted = true;
          slot.raw_src_ptr = nullptr;
          if (slot.entry.slab.valid() || slot.entry.device_buffer.valid()) {
            release_registered_bytes_locked(slot.registered_bytes);
            slot.registered_bytes = 0U;
            try {
              detached_entries_.push_back(std::move(slot.entry));
              detached_entry_count_.store(detached_entries_.size(), std::memory_order_release);
            } catch (...) {
            }
          }
          if (need_erase && supervisor_ != nullptr) {
            lock.unlock();
            supervisor_->erase_tensor(incarnation_, session_id_, disc_obj_id, disc_obj_gen,
                                      logical_bytes);
            lock.lock();
          }
          if (compressing_count_ > 0U) {
            --compressing_count_;
          }
          if (slot.spill_prio < 3U && comp_non_transient_count_ > 0U) {
            --comp_non_transient_count_;
          }
          slot.state = SpillState::kFailed;
          set_bitmap_bit(done_bitmap_, chosen);
          release_pending_bytes_locked(slot.accounted_bytes);
          comp_in_flight_.fetch_sub(1U, std::memory_order_release);
          completed_slots_.fetch_add(1U, std::memory_order_release);
          pending_discards_.fetch_sub(1U, std::memory_order_release);
          notify_session = (session_waiters_ > 0U);
        } else {
          if (compressing_count_ > 0U) {
            --compressing_count_;
          }
          if (slot.spill_prio < 3U && comp_non_transient_count_ > 0U) {
            --comp_non_transient_count_;
          }
          if (comp_buf.valid()) {
            slot.comp_slab = std::move(comp_buf);
            slot.comp_bytes = comp_bytes;
            slot.precomp_ready = precomp_ok;
            slot.precomp_attempted = precomp_attempted;
            slot.raw_src_ptr = slot.comp_slab.data();
            if (precomp_ok && comp_bytes > 0U && comp_bytes < slot.accounted_bytes) {
              const std::uint64_t saved = slot.accounted_bytes - comp_bytes;
              slot.accounted_bytes = comp_bytes;
              release_pending_bytes_locked(saved);
              release_active_bytes_locked(saved);
            }
            release_registered_bytes_locked(slot.registered_bytes);
            slot.registered_bytes = 0U;
            try {
              detached_entries_.push_back(std::move(slot.entry));
              detached_entry_count_.store(detached_entries_.size(), std::memory_order_release);
            } catch (...) {
              slot.detached_comp = false;
            }
          } else {
            slot.detached_comp = false;
          }
          slot.state = SpillState::kQueued;
          set_bitmap_bit(queued_bitmap_, chosen);
          ++queued_count_;
          new_queued = queued_count_;
          comp_in_flight_.fetch_sub(1U, std::memory_order_release);
          notify_session = (session_waiters_ > 0U);
        }
      }
      if (!discarded) {
        if (new_queued >= 2U) {
          cv_worker_.notify_all();
        } else {
          cv_worker_.notify_one();
        }
      }
      if (notify_session) {
        cv_session_.notify_all();
      }
    }
  }

  void worker_loop() noexcept {
    for (;;) {
      std::size_t chosen = kMaxSlots;
      std::uint64_t obj_id = 0U;
      std::uint32_t obj_gen = 0U;
      const void* src_ptr = nullptr;
      std::uint64_t logical_bytes = 0U;
      std::uint64_t my_seq = 0U;
      bool slot_precomp_ready = false;
      bool slot_precomp_attempted = false;
      std::uint32_t slot_comp_bytes = 0U;
      std::uint8_t slot_prio = 1U;
      {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
          if (stop_) {
            return;
          }
          const std::size_t queued = queued_count_;
          if (queued == 0U) {
            cv_worker_.wait(lock, [this]() { return stop_ || queued_count_ > 0U; });
            continue;
          }
          const std::size_t writing = writing_count_;
          const std::uint64_t pending_bytes = pending_bytes_;
          const std::size_t pending_total = writing + queued;
          const bool high_write_backlog =
              (pending_bytes >= UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024)) ||
              (pending_total >= 20U);
          const bool prefetch_reading =
              (prefetch_in_flight_ != nullptr &&
               prefetch_in_flight_->load(std::memory_order_acquire) > 0U);
          bool recent_read = prefetch_reading;
          bool transient_recent_read = prefetch_reading;
          const std::uint64_t now_coarse =
              (!recent_read && (last_read_ns_ != nullptr ||
                                last_activity_ns_.load(std::memory_order_relaxed) != 0U))
                  ? detail::monotonic_time_ns_coarse()
                  : UINT64_C(0);
          if (!recent_read && last_read_ns_ != nullptr) {
            const std::uint64_t lr = last_read_ns_->load(std::memory_order_relaxed);
            if (lr != 0U && now_coarse >= lr) {
              const std::uint64_t dt = now_coarse - lr;
              if (dt < UINT64_C(5000000)) {
                recent_read = true;
                transient_recent_read = true;
              } else if (dt < UINT64_C(50000000)) {
                transient_recent_read = true;
              }
            }
          }
          const bool demand_read_waiter =
              (demand_read_waiter_ != nullptr &&
               demand_read_waiter_->load(std::memory_order_acquire) > 0U);
          const bool spill_waiter =
              (spill_waiter_active_.load(std::memory_order_acquire) > 0U);
          const bool large_spill_queue = allow_read_deferral_;
          const std::uint64_t ws_bytes = l3_working_set_bytes_.load(std::memory_order_relaxed);
          const std::uint64_t la = last_activity_ns_.load(std::memory_order_relaxed);
          const bool session_active =
              recent_read || transient_recent_read ||
              (la != 0U && now_coarse >= la && (now_coarse - la) < UINT64_C(500000000));
          // 4-priority working-set-aware Belady deferral:
          // - prio 0 (GPU RMW-only m/v):
          //   - ws <= 1.25x max_spill (<= 5 GiB): stays in RAM up to 7/8 capacity while active!
          //   - ws > 1.25x max_spill (> 5 GiB): drains immediately (thr = 0) so W and dW stay in RAM.
          // - prio 1 (cold H2D / host-written weights):
          //   - ONLY deferred by real NVMe reads (never by session_active), so 32/80 GiB cold load
          //     streams to NVMe at full 6-writer bandwidth.
          // - prio 2 (GPU-updated reusable weights W):
          //   - ws <= 2.25x max_spill (<= 13.5 GiB at 6 GiB queue): stays in RAM up to 7/8 capacity!
          //   - ws > 2.25x max_spill (> 13.5 GiB): drains right behind prio 0 (thr = 0).
          // - prio 3 (GPU-transient gradients dW):
          //   - Always deferred up to 15/16 capacity while active AND never spilled while any
          //     higher-priority prio 0..2 slab is in Stage-1 compression or actively writing.
          const bool large_ws_p0 =
              large_spill_queue &&
              (ws_bytes > (max_queued_spill_bytes_ * UINT64_C(5)) / UINT64_C(4));
          const bool large_ws_p1 =
              large_spill_queue && (ws_bytes > max_queued_spill_bytes_ * UINT64_C(2));
          const bool large_ws_p2 =
              large_spill_queue &&
              (ws_bytes > (max_queued_spill_bytes_ * UINT64_C(9)) / UINT64_C(4));
          const std::uint64_t defer_p0_bytes_thr =
              large_ws_p0 ? UINT64_C(0) : ((max_queued_spill_bytes_ * UINT64_C(7)) / UINT64_C(8));
          const std::uint64_t defer_p1_bytes_thr =
              large_ws_p1 ? UINT64_C(0) : ((max_queued_spill_bytes_ * UINT64_C(3)) / UINT64_C(4));
          const std::uint64_t defer_p2_bytes_thr =
              large_ws_p2 ? UINT64_C(0) : ((max_queued_spill_bytes_ * UINT64_C(7)) / UINT64_C(8));
          const std::uint64_t defer_p3_bytes_thr =
              (max_queued_spill_bytes_ * UINT64_C(15)) / UINT64_C(16);
          const std::uint64_t crit_bytes_thr =
              large_spill_queue
                  ? ((max_queued_spill_bytes_ * (large_ws_p0 ? UINT64_C(5) : UINT64_C(6))) /
                     UINT64_C(8))
                  : std::min<std::uint64_t>(max_queued_spill_bytes_ / UINT64_C(2),
                                            UINT64_C(512) * UINT64_C(1024) * UINT64_C(1024));
          const std::size_t crit_slots_thr =
              large_spill_queue
                  ? ((max_slots_ * std::size_t{3U}) / std::size_t{4U})
                  : std::min<std::size_t>(max_slots_ / std::size_t{2U}, std::size_t{32U});
          std::array<std::size_t, 4U> best_idx{kMaxSlots, kMaxSlots, kMaxSlots, kMaxSlots};
          std::array<std::uint64_t, 4U> best_seq{
              std::numeric_limits<std::uint64_t>::max(),
              std::numeric_limits<std::uint64_t>::max(),
              std::numeric_limits<std::uint64_t>::max(),
              std::numeric_limits<std::uint64_t>::max(),
          };
          for (std::size_t w = 0U; w < kBitmapWords; ++w) {
            std::uint64_t bits = queued_bitmap_[w];
            while (bits != 0U) {
              const std::size_t idx = (w << 6U) + static_cast<std::size_t>(__builtin_ctzll(bits));
              bits &= (bits - 1U);
              const std::uint8_t p = (slots_[idx].spill_prio <= 3U) ? slots_[idx].spill_prio : 1U;
              const std::uint64_t seq = slots_[idx].enqueue_seq;
              if (seq < best_seq[p]) {
                best_seq[p] = seq;
                best_idx[p] = idx;
              }
            }
          }
          const bool defer_p0 =
              large_spill_queue && !spill_waiter && session_active &&
              pending_bytes < defer_p0_bytes_thr && pending_total < crit_slots_thr;
          const bool defer_p1 =
              large_spill_queue && !spill_waiter && (prefetch_reading || recent_read) &&
              pending_bytes < defer_p1_bytes_thr && pending_total < crit_slots_thr;
          const bool defer_p2 =
              large_spill_queue && !spill_waiter && session_active &&
              pending_bytes < defer_p2_bytes_thr && pending_total < crit_slots_thr;
          const bool defer_p3 =
              large_spill_queue &&
              (comp_non_transient_count_ > 0U || writing_non_transient_count_ > 0U ||
               (!spill_waiter && session_active && pending_bytes < defer_p3_bytes_thr &&
                pending_total < crit_slots_thr));
          std::size_t candidate = kMaxSlots;
          if (best_idx[0] < max_slots_ && !defer_p0) {
            candidate = best_idx[0];
          } else if (best_idx[1] < max_slots_ && !defer_p1) {
            candidate = best_idx[1];
          } else if (best_idx[2] < max_slots_ && !defer_p2) {
            candidate = best_idx[2];
          } else if (best_idx[3] < max_slots_ && !defer_p3) {
            candidate = best_idx[3];
          }
          const bool critical_write_backlog =
              (pending_bytes >= crit_bytes_thr) || (pending_total >= crit_slots_thr);
          constexpr bool kHasBatchPut =
              requires(SupervisorT* s) { s->put_tensors_batch(UINT64_C(0), UINT64_C(0), nullptr, 0U); };
          const bool candidate_seq_batch =
              kHasBatchPut && (seq_batch_size_ >= std::size_t{2U}) &&
              (candidate < max_slots_) && (slots_[candidate].spill_prio == 1U) &&
              (slots_[candidate].logical_bytes <= SupervisorT::kTensorChunkBytes);
          const bool proactive_p0_drain =
              large_ws_p0 && (candidate < max_slots_) && (slots_[candidate].spill_prio == 0U) &&
              (pending_bytes >= max_queued_spill_bytes_ / UINT64_C(2));
          std::size_t allowed_writers = max_active_writers_;
          if (candidate >= max_slots_) {
            allowed_writers = 0U;
          } else if (demand_read_waiter) {
            allowed_writers = std::min<std::size_t>(
                allowed_writers, critical_write_backlog ? std::size_t{3U} : std::size_t{1U});
          } else if (spill_waiter || critical_write_backlog) {
          } else if (prefetch_reading) {
            const std::size_t read_active_cap =
                proactive_p0_drain ? std::size_t{4U}
                                   : (high_write_backlog ? std::size_t{3U} : std::size_t{2U});
            allowed_writers = std::min<std::size_t>(allowed_writers, read_active_cap);
          } else if (recent_read) {
            const std::size_t recent_cap =
                (proactive_p0_drain ||
                 pending_bytes >= UINT64_C(384) * UINT64_C(1024) * UINT64_C(1024))
                    ? std::size_t{4U}
                    : (high_write_backlog ? std::size_t{3U} : std::size_t{2U});
            allowed_writers = std::min<std::size_t>(allowed_writers, recent_cap);
          }
          allowed_dma_writers_.store(allowed_writers, std::memory_order_release);
          const std::size_t allowed_dispatch =
              (candidate < max_slots_ && !demand_read_waiter &&
               (spill_waiter || critical_write_backlog))
                  ? max_active_writers_
                  : allowed_writers;
          std::size_t effective_dispatch = allowed_dispatch;
          if (candidate_seq_batch) {
            if (demand_read_waiter) {
              effective_dispatch = std::size_t{1U};
            } else if (prefetch_reading || recent_read) {
              effective_dispatch = std::min<std::size_t>(seq_batch_size_, kWorkerCount);
            } else {
              // Pin up to seq_batch_size_ workers in the active single-wave NVMe batch while
              // up to seq_batch_size_ sibling workers precompress the next batch in parallel.
              effective_dispatch =
                  std::min<std::size_t>(seq_batch_size_ * std::size_t{2U}, kWorkerCount);
            }
          } else {
            const bool needs_inline_comp =
                (candidate < max_slots_) && !slots_[candidate].precomp_ready &&
                !slots_[candidate].precomp_attempted && supervisor_ != nullptr &&
                supervisor_->compress_enabled();
            const std::size_t precomp_slack =
                (needs_inline_comp && allowed_dispatch >= std::size_t{2U} && !demand_read_waiter)
                    ? kExtraPrecompWorkers
                    : std::size_t{0U};
            effective_dispatch =
                std::min<std::size_t>(allowed_dispatch + precomp_slack, kWorkerCount);
          }
          if (candidate < max_slots_ && writing < effective_dispatch) {
            chosen = candidate;
            break;
          }
          if (candidate >= max_slots_ || recent_read) {
            (void)cv_worker_.wait_for(lock, std::chrono::milliseconds(2));
          } else {
            cv_worker_.wait(lock);
          }
        }
        if (chosen >= max_slots_) {
          continue;
        }
        Slot& slot = slots_[chosen];
        slot.state = SpillState::kWriting;
        clear_bitmap_bit(queued_bitmap_, chosen);
        if (queued_count_ > 0U) {
          --queued_count_;
        }
        ++writing_count_;
        obj_id = slot.object_id;
        obj_gen = slot.object_generation;
        src_ptr = slot.raw_src_ptr;
        logical_bytes = slot.logical_bytes;
        slot_precomp_ready = slot.precomp_ready;
        slot_precomp_attempted = slot.precomp_attempted;
        slot_comp_bytes = slot.comp_bytes;
        slot_prio = (slot.spill_prio <= 3U) ? slot.spill_prio : 1U;
        if (slot_prio < 3U) {
          ++writing_non_transient_count_;
        }
        my_seq = next_dispatch_seq_++;
        if (queued_count_ > 0U && writing_count_ < kWorkerCount) {
          cv_worker_.notify_all();
        }
      }
      std::uint32_t precomp_bytes = slot_precomp_ready ? slot_comp_bytes : 0U;
      const void* precomp_ptr = slot_precomp_ready ? src_ptr : nullptr;
      bool precomp_attempted = slot_precomp_attempted;
      if (!slot_precomp_ready && !slot_precomp_attempted && supervisor_ != nullptr &&
          src_ptr != nullptr && logical_bytes > 0U && supervisor_->compress_enabled() &&
          !slots_[chosen].discard_requested.load(std::memory_order_acquire)) {
        const std::uint64_t precomp_len =
            std::min<std::uint64_t>(logical_bytes, SupervisorT::kTensorChunkBytes);
        precomp_ptr = supervisor_->try_compress_chunk(src_ptr, precomp_len, precomp_bytes);
        precomp_attempted = true;
      }
      constexpr bool kHasBatchPut =
          requires(SupervisorT* s) { s->put_tensors_batch(UINT64_C(0), UINT64_C(0), nullptr, 0U); };
      const bool item_can_batch =
          kHasBatchPut && (seq_batch_size_ >= std::size_t{2U}) && (slot_prio == 1U) &&
          (supervisor_ != nullptr) && (src_ptr != nullptr) && (logical_bytes > 0U) &&
          (logical_bytes <= SupervisorT::kTensorChunkBytes);
      PendingSeqItem local_item{};
      local_item.seq = my_seq;
      local_item.slot_idx = chosen;
      local_item.obj_id = obj_id;
      local_item.obj_gen = obj_gen;
      local_item.src_ptr = src_ptr;
      local_item.logical_bytes = logical_bytes;
      local_item.precomp_ptr = precomp_ptr;
      local_item.precomp_bytes = precomp_bytes;
      local_item.precomp_attempted = precomp_attempted;
      local_item.can_batch = item_can_batch;

      bool skipped_put = false;
      bool handled_by_batch = false;
      bool ok = false;
      std::uint32_t stored_bytes = 0U;
      std::array<PendingSeqItem*, kMaxSeqBatch> batch_ptrs{};
      std::size_t batch_n = 0U;
      {
        std::unique_lock<std::mutex> rlock(reserve_mu_);
        const std::size_t ring_idx = static_cast<std::size_t>(my_seq & kPendingSeqMask);
        if (pending_seq_[ring_idx] != nullptr) {
          reserve_cv_.wait(rlock, [this, ring_idx]() { return pending_seq_[ring_idx] == nullptr; });
        }
        pending_seq_[ring_idx] = &local_item;
        if (local_item.can_batch && my_seq > next_reserve_seq_ &&
            my_seq < next_reserve_seq_ + seq_batch_size_) {
          reserve_cv_.notify_all();
        }
        auto read_or_waiter_active = [this]() noexcept -> bool {
          if (demand_read_waiter_ != nullptr &&
              demand_read_waiter_->load(std::memory_order_acquire) > 0U) {
            return true;
          }
          if (prefetch_in_flight_ != nullptr &&
              prefetch_in_flight_->load(std::memory_order_acquire) > 0U) {
            return true;
          }
          if (last_read_ns_ != nullptr) {
            const std::uint64_t lr = last_read_ns_->load(std::memory_order_relaxed);
            if (lr != 0U) {
              const std::uint64_t now = detail::monotonic_time_ns_coarse();
              if (now >= lr && (now - lr) < UINT64_C(5000000)) {
                return true;
              }
            }
          }
          return false;
        };
        reserve_cv_.wait(rlock, [this, my_seq, chosen, &local_item]() {
          if (local_item.done) {
            return true;
          }
          if (local_item.claimed || next_reserve_seq_ != my_seq) {
            return false;
          }
          if (slots_[chosen].discard_requested.load(std::memory_order_acquire)) {
            return true;
          }
          if (seq_batch_active_) {
            return false;
          }
          if (local_item.can_batch) {
            return dma_active_ == 0U;
          }
          const std::size_t act_slots = active_slots_.load(std::memory_order_acquire);
          const std::size_t done_slots = completed_slots_.load(std::memory_order_acquire);
          const std::size_t pending_slots =
              (act_slots > done_slots) ? (act_slots - done_slots) : 0U;
          const std::uint64_t pending_bytes = active_bytes_.load(std::memory_order_acquire);
          const bool large_spill_queue = allow_read_deferral_;
          const std::uint64_t ws_now = l3_working_set_bytes_.load(std::memory_order_relaxed);
          const bool large_ws_p0_now =
              large_spill_queue &&
              (ws_now > (max_queued_spill_bytes_ * UINT64_C(5)) / UINT64_C(4));
          const std::uint64_t crit_bytes_thr =
              large_spill_queue
                  ? ((max_queued_spill_bytes_ * (large_ws_p0_now ? UINT64_C(5) : UINT64_C(6))) /
                     UINT64_C(8))
                  : std::min<std::uint64_t>(max_queued_spill_bytes_ / UINT64_C(2),
                                            UINT64_C(512) * UINT64_C(1024) * UINT64_C(1024));
          const std::size_t crit_slots_thr =
              large_spill_queue
                  ? ((max_slots_ * std::size_t{3U}) / std::size_t{4U})
                  : std::min<std::size_t>(max_slots_ / std::size_t{2U}, std::size_t{32U});
          const bool critical_backlog =
              (pending_bytes >= crit_bytes_thr) || (pending_slots >= crit_slots_thr);
          const bool high_backlog =
              (pending_bytes >= UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024)) ||
              (pending_slots >= 20U);
          const bool demand_waiter =
              (demand_read_waiter_ != nullptr &&
               demand_read_waiter_->load(std::memory_order_acquire) > 0U);
          const bool spill_waiter =
              (spill_waiter_active_.load(std::memory_order_acquire) > 0U);
          const bool pf_reading =
              (prefetch_in_flight_ != nullptr &&
               prefetch_in_flight_->load(std::memory_order_acquire) > 0U);
          bool recent_read = pf_reading;
          if (!recent_read && last_read_ns_ != nullptr) {
            const std::uint64_t lr = last_read_ns_->load(std::memory_order_relaxed);
            if (lr != 0U) {
              const std::uint64_t now = detail::monotonic_time_ns_coarse();
              if (now >= lr && (now - lr) < UINT64_C(5000000)) {
                recent_read = true;
              }
            }
          }
          const bool proactive_p0 =
              large_ws_p0_now && (slots_[chosen].spill_prio == 0U) &&
              (pending_bytes >= max_queued_spill_bytes_ / UINT64_C(2));
          std::size_t dma_cap = max_active_writers_;
          if (demand_waiter) {
            dma_cap = std::min<std::size_t>(
                dma_cap, critical_backlog ? std::size_t{3U} : std::size_t{1U});
          } else if (spill_waiter || critical_backlog) {
          } else if (pf_reading) {
            dma_cap = std::min<std::size_t>(
                dma_cap, proactive_p0 ? std::size_t{4U}
                                      : (high_backlog ? std::size_t{3U} : std::size_t{2U}));
          } else if (recent_read) {
            const std::size_t recent_cap =
                (proactive_p0 ||
                 pending_bytes >= UINT64_C(384) * UINT64_C(1024) * UINT64_C(1024))
                    ? std::size_t{4U}
                    : (high_backlog ? std::size_t{3U} : std::size_t{2U});
            dma_cap = std::min<std::size_t>(dma_cap, recent_cap);
          }
          dma_cap = std::max<std::size_t>(std::size_t{1U}, dma_cap);
          return dma_active_ < dma_cap;
        });
        if (local_item.done) {
          ok = local_item.ok;
          stored_bytes = local_item.stored_bytes;
          handled_by_batch = true;
        } else {
          pending_seq_[ring_idx] = nullptr;
          if (slots_[chosen].discard_requested.load(std::memory_order_acquire)) {
            ++next_reserve_seq_;
            skipped_put = true;
          } else if (local_item.can_batch) {
            if (!read_or_waiter_active() &&
                spill_waiter_active_.load(std::memory_order_acquire) == 0U) {
              const std::size_t act_s = active_slots_.load(std::memory_order_acquire);
              const std::size_t done_s = completed_slots_.load(std::memory_order_acquire);
              const std::size_t avail_s = (act_s > done_s) ? (act_s - done_s) : std::size_t{1U};
              const std::size_t target_batch = std::min<std::size_t>(seq_batch_size_, avail_s);
              if (target_batch >= std::size_t{2U}) {
                auto batch_ready_or_blocked = [this, my_seq, chosen, target_batch,
                                               &read_or_waiter_active]() noexcept -> bool {
                  if (read_or_waiter_active() ||
                      spill_waiter_active_.load(std::memory_order_acquire) > 0U ||
                      slots_[chosen].discard_requested.load(std::memory_order_acquire)) {
                    return true;
                  }
                  for (std::size_t k = 1U; k < target_batch; ++k) {
                    const std::uint64_t ns = my_seq + k;
                    PendingSeqItem* np =
                        pending_seq_[static_cast<std::size_t>(ns & kPendingSeqMask)];
                    if (np == nullptr || np->seq != ns) {
                      return false;
                    }
                    if (np->claimed || !np->can_batch ||
                        slots_[np->slot_idx].discard_requested.load(std::memory_order_acquire)) {
                      return true;
                    }
                  }
                  return true;
                };
                if (!batch_ready_or_blocked()) {
                  (void)reserve_cv_.wait_for(rlock, std::chrono::milliseconds(2),
                                             batch_ready_or_blocked);
                }
              }
            }
            if (slots_[chosen].discard_requested.load(std::memory_order_acquire)) {
              ++next_reserve_seq_;
              skipped_put = true;
            } else {
              const std::size_t max_take =
                  read_or_waiter_active() ? std::size_t{1U} : seq_batch_size_;
              batch_ptrs[0] = &local_item;
              batch_n = 1U;
              while (batch_n < max_take) {
                const std::uint64_t next_s = my_seq + batch_n;
                const std::size_t next_idx = static_cast<std::size_t>(next_s & kPendingSeqMask);
                PendingSeqItem* next_p = pending_seq_[next_idx];
                if (next_p == nullptr || next_p->seq != next_s || next_p->claimed ||
                    !next_p->can_batch ||
                    slots_[next_p->slot_idx].discard_requested.load(std::memory_order_acquire)) {
                  break;
                }
                next_p->claimed = true;
                pending_seq_[next_idx] = nullptr;
                batch_ptrs[batch_n++] = next_p;
              }
              next_reserve_seq_ += batch_n;
              seq_batch_active_ = true;
              ++dma_active_;
              handled_by_batch = true;
            }
          } else {
            ++dma_active_;
          }
        }
      }
      if (skipped_put) {
        reserve_cv_.notify_all();
      }
      if (batch_n > 0U) {
        if constexpr (kHasBatchPut) {
          std::array<typename SupervisorT::BatchPutItem, kMaxSeqBatch> batch_items{};
          for (std::size_t i = 0U; i < batch_n; ++i) {
            const PendingSeqItem* p = batch_ptrs[i];
            batch_items[i].object_id = p->obj_id;
            batch_items[i].generation = p->obj_gen;
            batch_items[i].data = p->src_ptr;
            batch_items[i].byte_count = p->logical_bytes;
            batch_items[i].precomp_data = p->precomp_ptr;
            batch_items[i].precomp_bytes = p->precomp_bytes;
            batch_items[i].precomp_attempted = p->precomp_attempted;
            batch_items[i].out_stored_bytes = 0U;
          }
          const std::uint64_t write_t0 = detail::monotonic_time_ns();
          const bool batch_ok = supervisor_->put_tensors_batch(incarnation_, session_id_,
                                                               batch_items.data(), batch_n);
          write_ns_.fetch_add(detail::monotonic_time_ns() - write_t0, std::memory_order_relaxed);
          ok = batch_ok;
          stored_bytes = batch_ok ? batch_items[0].out_stored_bytes : 0U;
          {
            std::lock_guard<std::mutex> rlock(reserve_mu_);
            seq_batch_active_ = false;
            if (dma_active_ > 0U) {
              --dma_active_;
            }
            for (std::size_t i = 1U; i < batch_n; ++i) {
              batch_ptrs[i]->ok = batch_ok;
              batch_ptrs[i]->stored_bytes = batch_ok ? batch_items[i].out_stored_bytes : 0U;
              batch_ptrs[i]->done = true;
            }
          }
          reserve_cv_.notify_all();
        }
      } else if (!skipped_put && !handled_by_batch) {
        const std::uint64_t write_t0 = detail::monotonic_time_ns();
        {
          detail::NvmeSpillerDmaGuard dma_guard{&reserve_mu_, &reserve_cv_, &dma_active_};
          detail::NvmeSpillerReserveGuard reserve_guard{&reserve_mu_, &reserve_cv_,
                                                        &next_reserve_seq_, false};
          ok = (supervisor_ != nullptr && src_ptr != nullptr && logical_bytes > 0U) &&
               supervisor_->put_tensor_ordered(incarnation_, session_id_, obj_id, obj_gen, src_ptr,
                                               logical_bytes, &detail::nvme_spiller_on_reserved_cb,
                                               &reserve_guard, precomp_ptr, precomp_bytes,
                                               &stored_bytes, precomp_attempted);
        }
        write_ns_.fetch_add(detail::monotonic_time_ns() - write_t0, std::memory_order_relaxed);
      }
      std::size_t remaining_queued = 0U;
      bool notify_session = false;
      {
        std::unique_lock<std::mutex> lock(mu_);
        if (slots_[chosen].discard_on_done) {
          const bool need_erase = ok || slots_[chosen].erase_on_discard;
          if (need_erase && supervisor_ != nullptr) {
            lock.unlock();
            supervisor_->erase_tensor(incarnation_, session_id_, obj_id, obj_gen, logical_bytes);
            lock.lock();
          }
          slots_[chosen].stored_bytes = 0U;
          slots_[chosen].state = SpillState::kFailed;
          pending_discards_.fetch_sub(1U, std::memory_order_release);
        } else if (slots_[chosen].stale_write) {
          if (ok && supervisor_ != nullptr) {
            lock.unlock();
            supervisor_->erase_tensor(incarnation_, session_id_, obj_id, obj_gen, logical_bytes);
            lock.lock();
          }
          if (slots_[chosen].discard_on_done) {
            if (!ok && slots_[chosen].erase_on_discard && supervisor_ != nullptr) {
              lock.unlock();
              supervisor_->erase_tensor(incarnation_, session_id_, obj_id, obj_gen, logical_bytes);
              lock.lock();
            }
            pending_discards_.fetch_sub(1U, std::memory_order_release);
          }
          slots_[chosen].stored_bytes = 0U;
          slots_[chosen].state = SpillState::kFailed;
        } else {
          if (ok) {
            prio_spills_[slot_prio].fetch_add(1U, std::memory_order_relaxed);
          }
          slots_[chosen].stored_bytes = ok ? stored_bytes : 0U;
          slots_[chosen].state = ok ? SpillState::kDone : SpillState::kFailed;
        }
        set_bitmap_bit(done_bitmap_, chosen);
        if (writing_count_ > 0U) {
          --writing_count_;
        }
        if (slot_prio < 3U && writing_non_transient_count_ > 0U) {
          --writing_non_transient_count_;
        }
        release_pending_bytes_locked(slots_[chosen].accounted_bytes);
        completed_slots_.fetch_add(1U, std::memory_order_release);
        remaining_queued = queued_count_;
        notify_session = (session_waiters_ > 0U);
      }
      if (remaining_queued >= 2U) {
        cv_worker_.notify_all();
      } else {
        cv_worker_.notify_one();
      }
      if (notify_session) {
        cv_session_.notify_all();
      }
    }
  }

  void release_active_bytes_locked(std::uint64_t bytes) noexcept {
    const std::uint64_t cur = active_bytes_.load(std::memory_order_relaxed);
    active_bytes_.store((cur >= bytes) ? (cur - bytes) : 0U, std::memory_order_release);
  }

  void release_registered_bytes_locked(std::uint64_t bytes) noexcept {
    if (bytes == 0U) {
      return;
    }
    const std::uint64_t cur = registered_bytes_.load(std::memory_order_relaxed);
    registered_bytes_.store((cur >= bytes) ? (cur - bytes) : 0U, std::memory_order_release);
  }

  [[nodiscard]] static constexpr std::size_t hash_slot_key(std::uint64_t object_id,
                                                           std::uint32_t generation) noexcept {
    std::uint64_t h =
        object_id ^ (static_cast<std::uint64_t>(generation) * UINT64_C(0x9E3779B97F4A7C15));
    h ^= h >> 30U;
    h *= UINT64_C(0xBF58476D1CE4E5B9);
    h ^= h >> 27U;
    return static_cast<std::size_t>(h) & (kSlotHashCap - 1U);
  }

  static void set_bitmap_bit(std::array<std::uint64_t, kBitmapWords>& bm,
                             std::size_t idx) noexcept {
    bm[idx >> 6U] |= (UINT64_C(1) << (idx & 63U));
  }

  static void clear_bitmap_bit(std::array<std::uint64_t, kBitmapWords>& bm,
                               std::size_t idx) noexcept {
    bm[idx >> 6U] &= ~(UINT64_C(1) << (idx & 63U));
  }

  [[nodiscard]] std::size_t find_empty_slot_locked() const noexcept {
    for (std::size_t w = 0U; w < kBitmapWords; ++w) {
      const std::uint64_t bits = empty_bitmap_[w];
      if (bits != 0U) {
        const std::size_t idx =
            (w << 6U) + static_cast<std::size_t>(__builtin_ctzll(bits));
        return (idx < max_slots_) ? idx : kMaxSlots;
      }
    }
    return kMaxSlots;
  }

  [[nodiscard]] std::size_t slot_hash_find_locked(std::uint64_t object_id,
                                                  std::uint32_t generation) const noexcept {
    constexpr std::size_t mask = kSlotHashCap - 1U;
    std::size_t b = hash_slot_key(object_id, generation);
    for (std::size_t probe = 0U; probe < kSlotHashCap; ++probe) {
      const std::int16_t slot = slot_hash_[b];
      if (slot < 0) {
        return kMaxSlots;
      }
      const auto idx = static_cast<std::size_t>(slot);
      const Slot& s = slots_[idx];
      if (s.state != SpillState::kEmpty && s.object_id == object_id &&
          s.object_generation == generation) {
        return idx;
      }
      b = (b + 1U) & mask;
    }
    return kMaxSlots;
  }

  void slot_hash_insert_locked(std::size_t slot_idx) noexcept {
    constexpr std::size_t mask = kSlotHashCap - 1U;
    const Slot& s = slots_[slot_idx];
    std::size_t b = hash_slot_key(s.object_id, s.object_generation);
    for (std::size_t probe = 0U; probe < kSlotHashCap; ++probe) {
      const std::int16_t cur = slot_hash_[b];
      if (cur < 0) {
        slot_hash_[b] = static_cast<std::int16_t>(slot_idx);
        return;
      }
      if (static_cast<std::size_t>(cur) == slot_idx) {
        return;
      }
      b = (b + 1U) & mask;
    }
  }

  void slot_hash_remove_locked(std::size_t slot_idx) noexcept {
    constexpr std::size_t mask = kSlotHashCap - 1U;
    const Slot& s = slots_[slot_idx];
    std::size_t b = hash_slot_key(s.object_id, s.object_generation);
    std::size_t pos = kSlotHashCap;
    for (std::size_t probe = 0U; probe < kSlotHashCap; ++probe) {
      const std::int16_t cur = slot_hash_[b];
      if (cur < 0) {
        return;
      }
      if (static_cast<std::size_t>(cur) == slot_idx) {
        pos = b;
        break;
      }
      b = (b + 1U) & mask;
    }
    if (pos >= kSlotHashCap) {
      return;
    }
    std::size_t hole = pos;
    std::size_t cur = (hole + 1U) & mask;
    for (;;) {
      const std::int16_t cur_slot = slot_hash_[cur];
      if (cur_slot < 0) {
        slot_hash_[hole] = kHashEmpty;
        return;
      }
      const Slot& cs = slots_[static_cast<std::size_t>(cur_slot)];
      const std::size_t home = hash_slot_key(cs.object_id, cs.object_generation);
      if (((hole - home) & mask) < ((cur - home) & mask)) {
        slot_hash_[hole] = cur_slot;
        hole = cur;
      }
      cur = (cur + 1U) & mask;
    }
  }

  void release_slot_to_empty_locked(std::size_t idx) noexcept {
    slot_hash_remove_locked(idx);
    clear_bitmap_bit(comp_queued_bitmap_, idx);
    clear_bitmap_bit(queued_bitmap_, idx);
    clear_bitmap_bit(done_bitmap_, idx);
    set_bitmap_bit(empty_bitmap_, idx);
    Slot& s = slots_[idx];
    s.state = SpillState::kEmpty;
    s.object_id = 0U;
    s.object_generation = 0U;
    s.stored_bytes = 0U;
    s.comp_bytes = 0U;
    s.logical_bytes = 0U;
    s.accounted_bytes = 0U;
    release_registered_bytes_locked(s.registered_bytes);
    s.registered_bytes = 0U;
    s.enqueue_seq = 0U;
    s.borrowed = false;
    s.borrowed_comp = false;
    s.stale_write = false;
    s.decompress_pins = 0U;
    s.detached_comp = false;
    s.precomp_ready = false;
    s.precomp_attempted = false;
    s.discard_on_done = false;
    s.erase_on_discard = false;
    s.discard_requested.store(false, std::memory_order_relaxed);
    s.raw_src_ptr = nullptr;
    s.comp_slab.reset();
  }

  void shrink_high_water_locked() noexcept {
    while (high_water_slot_ > 0U && slots_[high_water_slot_ - 1U].state == SpillState::kEmpty) {
      --high_water_slot_;
    }
  }

  void release_pending_bytes_locked(std::uint64_t bytes) noexcept {
    pending_bytes_ = (pending_bytes_ >= bytes) ? (pending_bytes_ - bytes) : 0U;
  }

  struct PendingSeqItem final {
    std::uint64_t seq = 0U;
    std::size_t slot_idx = 0U;
    std::uint64_t obj_id = 0U;
    std::uint32_t obj_gen = 0U;
    const void* src_ptr = nullptr;
    std::uint64_t logical_bytes = 0U;
    const void* precomp_ptr = nullptr;
    std::uint32_t precomp_bytes = 0U;
    std::uint32_t stored_bytes = 0U;
    bool precomp_attempted = false;
    bool can_batch = false;
    bool claimed = false;
    bool done = false;
    bool ok = false;
  };

  SupervisorT* supervisor_ = nullptr;
  std::uint64_t incarnation_ = 0U;
  std::uint64_t session_id_ = 0U;
  std::size_t max_slots_ = 0U;
  std::size_t max_active_writers_ = kDefaultMaxDmaWriters;
  std::size_t seq_batch_size_ = kMaxSeqBatch;
  std::uint64_t max_queued_spill_bytes_ = kMaxQueuedSpillBytes;
  bool running_ = false;
  std::uint64_t next_seq_ = 0U;
  std::atomic<std::size_t> active_slots_{0U};
  std::atomic<std::size_t> completed_slots_{0U};
  std::atomic<std::size_t> detached_entry_count_{0U};
  std::atomic<std::size_t> comp_in_flight_{0U};
  std::atomic<std::size_t> pending_discards_{0U};
  std::atomic<std::uint64_t> active_bytes_{0U};
  std::atomic<std::uint64_t> registered_bytes_{0U};
  std::atomic<std::uint64_t> wait_ns_{0U};
  std::atomic<std::uint64_t> write_ns_{0U};
  std::atomic<std::uint64_t> l3_working_set_bytes_{0U};
  std::atomic<std::uint64_t> last_activity_ns_{0U};
  std::atomic<std::uint64_t> precomp_reuse_count_{0U};
  std::array<std::atomic<std::uint64_t>, 4U> prio_spills_{};
  std::atomic<std::size_t> spill_waiter_active_{0U};
  const std::atomic<std::uint64_t>* last_read_ns_ = nullptr;
  const std::atomic<std::size_t>* prefetch_in_flight_ = nullptr;
  const std::atomic<std::size_t>* demand_read_waiter_ = nullptr;

  std::mutex mu_;
  std::condition_variable cv_worker_;
  std::condition_variable cv_comp_;
  std::condition_variable cv_session_;
  std::size_t session_waiters_ = 0U;
  std::size_t comp_queued_count_ = 0U;
  std::size_t compressing_count_ = 0U;
  std::size_t comp_non_transient_count_ = 0U;
  std::size_t queued_count_ = 0U;
  std::size_t writing_count_ = 0U;
  std::size_t writing_non_transient_count_ = 0U;
  std::uint64_t pending_bytes_ = 0U;
  std::size_t high_water_slot_ = 0U;
  std::mutex reserve_mu_;
  std::condition_variable reserve_cv_;
  std::uint64_t next_dispatch_seq_ = 0U;
  std::uint64_t next_reserve_seq_ = 0U;
  std::size_t dma_active_ = 0U;
  bool seq_batch_active_ = false;
  std::array<PendingSeqItem*, kPendingSeqRing> pending_seq_{};
  std::atomic<std::size_t> allowed_dma_writers_{kDefaultMaxDmaWriters};
  bool stop_ = false;
  bool comp_workers_started_ = false;
  bool allow_read_deferral_ = false;
  std::array<Slot, kMaxSlots> slots_{};
  std::array<std::int16_t, kSlotHashCap> slot_hash_{};
  std::array<std::uint64_t, kBitmapWords> empty_bitmap_{};
  std::array<std::uint64_t, kBitmapWords> comp_queued_bitmap_{};
  std::array<std::uint64_t, kBitmapWords> queued_bitmap_{};
  std::array<std::uint64_t, kBitmapWords> done_bitmap_{};
  std::vector<Entry> detached_entries_;
  std::array<std::thread, kWorkerCount> workers_{};
  std::array<std::thread, kCompWorkerCount> comp_workers_{};
};

}  // namespace metaflux::storage::tiering

#endif  // METAFLUX_STORAGE_TIERING_NVME_SPILLER_HPP
