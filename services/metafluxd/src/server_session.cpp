#include "server_internal.hpp"

#include <sys/prctl.h>

extern "C" {
__attribute__((weak)) void* mf_vulkan_worker_begin_active_route_batch_v1(void);
__attribute__((weak)) void mf_vulkan_worker_end_active_route_batch_v1(void* token);
}

namespace metaflux::service::detail {

void Session::notify_spiller_demand_zero(void* ctx) noexcept {
  if (ctx != nullptr) {
    static_cast<NvmeSpiller*>(ctx)->wake_workers();
  }
}

namespace {

inline constexpr std::uint32_t kFirstBurstFlushLaunches = 16U;
inline constexpr std::uint32_t kSecondBurstFlushLaunches = 32U;
inline constexpr std::uint32_t kSteadyBurstFlushLaunches = 64U;

[[nodiscard]] inline std::uint32_t burst_flush_target(std::uint32_t flushes_since_idle) noexcept {
  if (flushes_since_idle == 0U) {
    return kFirstBurstFlushLaunches;
  }
  if (flushes_since_idle == 1U) {
    return kSecondBurstFlushLaunches;
  }
  return kSteadyBurstFlushLaunches;
}

struct ActiveVulkanBatchScope final {
  void* token = nullptr;
  explicit ActiveVulkanBatchScope(bool enable) noexcept {
    if (enable && mf_vulkan_worker_begin_active_route_batch_v1 != nullptr &&
        mf_vulkan_worker_end_active_route_batch_v1 != nullptr) {
      token = mf_vulkan_worker_begin_active_route_batch_v1();
    }
  }
  ActiveVulkanBatchScope(const ActiveVulkanBatchScope&) = delete;
  ActiveVulkanBatchScope& operator=(const ActiveVulkanBatchScope&) = delete;
  void release() noexcept {
    if (token != nullptr) {
      void* t = token;
      token = nullptr;
      mf_vulkan_worker_end_active_route_batch_v1(t);
    }
  }
  ~ActiveVulkanBatchScope() { release(); }
};

inline constexpr std::uint64_t kZeroElisionMinBytes = UINT64_C(1024) * UINT64_C(1024);
inline constexpr std::uint64_t kLargeL2BudgetThresholdBytes =
    UINT64_C(128) * UINT64_C(1024) * UINT64_C(1024);
inline constexpr std::uint64_t kPureRoDirtyToleranceBytes =
    UINT64_C(4) * UINT64_C(1024) * UINT64_C(1024);
// Explicit 60 s deadline for in-flight GPU launch waits so heavy L2/L3 spill
// bursts (>10 s default in runtime/session.hpp) complete instead of timing out.
inline constexpr std::uint64_t kGpuLaunchWaitTimeoutNs = UINT64_C(60000000000);

[[nodiscard]] std::size_t parse_nvme_concurrency_env(const char* name,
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

[[nodiscard]] std::uint64_t parse_nvme_mib_env(const char* name,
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

extern "C" void nvme_spiller_on_reserved_cb(void* ctx) {
  if (ctx != nullptr) {
    static_cast<NvmeSpillerReserveGuard*>(ctx)->release();
  }
}

struct SpillWaiterGuard final {
  std::atomic<std::size_t>* active = nullptr;
  std::condition_variable* cv_worker = nullptr;
  std::mutex* reserve_mu = nullptr;
  std::condition_variable* reserve_cv = nullptr;
  explicit SpillWaiterGuard(std::atomic<std::size_t>* a,
                            std::condition_variable* cv,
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

} // namespace

void L2SlabPool::configure(std::uint64_t max_bytes, std::size_t max_entries,
                           std::uint64_t max_registered_bytes,
                           std::size_t max_registered_entries) noexcept {
  max_bytes_ = max_bytes;
  max_entries_ = max_entries;
  reg_max_bytes_ =
      (max_registered_bytes > 0U) ? std::min<std::uint64_t>(max_registered_bytes, max_bytes)
                                  : max_bytes;
  reg_max_entries_ =
      (max_registered_entries > 0U) ? std::min<std::size_t>(max_registered_entries, max_entries)
                                    : max_entries;
  trim_registered_to_budget(0U);
  trim_unregistered_to_budget(0U);
}

bool L2SlabPool::acquire(std::uint64_t aligned_bytes, Entry& out,
                         bool prefer_registered, bool allow_unreg_fallback) noexcept {
  auto pop_reg = [&]() noexcept -> bool {
    if (auto it = buckets_.find(aligned_bytes); it != buckets_.end() && !it->second.empty()) {
      out = std::move(it->second.back());
      it->second.pop_back();
      if (it->second.empty() && buckets_.size() > 64U) {
        buckets_.erase(it);
      }
      cached_bytes_ = (cached_bytes_ >= aligned_bytes) ? (cached_bytes_ - aligned_bytes) : 0U;
      if (cached_entries_ > 0U) {
        --cached_entries_;
      }
      return true;
    }
    return false;
  };
  auto pop_unreg = [&](bool huge_only) noexcept -> bool {
    if (auto uit = unreg_buckets_.find(aligned_bytes);
        uit != unreg_buckets_.end() && !uit->second.empty()) {
      auto& vec = uit->second;
      std::size_t pick = vec.size();
      if (!huge_only) {
        pick = vec.size() - 1U;
      } else {
        for (std::size_t i = vec.size(); i > 0U; --i) {
          if (vec[i - 1U].slab.is_huge_aligned()) {
            pick = i - 1U;
            break;
          }
        }
      }
      if (pick >= vec.size()) {
        return false;
      }
      out.reset();
      out.slab = std::move(vec[pick].slab);
      if (pick + 1U == vec.size()) {
        vec.pop_back();
      } else {
        vec.erase(vec.begin() + static_cast<std::ptrdiff_t>(pick));
      }
      if (vec.empty() && unreg_buckets_.size() > 64U) {
        unreg_buckets_.erase(uit);
      }
      unreg_cached_bytes_ =
          (unreg_cached_bytes_ >= aligned_bytes) ? (unreg_cached_bytes_ - aligned_bytes) : 0U;
      if (unreg_cached_entries_ > 0U) {
        --unreg_cached_entries_;
      }
      return true;
    }
    return false;
  };
  if (prefer_registered) {
    return pop_reg() || pop_unreg(/*huge_only=*/!allow_unreg_fallback);
  }
  return pop_unreg(/*huge_only=*/false);
}

bool L2SlabPool::recycle_unregistered(AnonymousHostSlab&& slab) noexcept {
  if (!slab.valid()) {
    return false;
  }
  const std::uint64_t sz = slab.mapped_size();
  if (sz == 0U || max_bytes_ == 0U || max_entries_ == 0U || sz > max_bytes_) {
    return false;
  }
  trim_unregistered_to_budget(sz);
  if (cached_bytes_ + unreg_cached_bytes_ + sz > max_bytes_ ||
      cached_entries_ + unreg_cached_entries_ >= max_entries_) {
    return false;
  }
  try {
    unreg_buckets_[sz].push_back(UnregEntry{std::move(slab), ++seq_});
    unreg_cached_bytes_ += sz;
    ++unreg_cached_entries_;
    return true;
  } catch (...) {
    return false;
  }
}

bool L2SlabPool::recycle(Entry&& entry) noexcept {
  if (!entry.slab.valid()) {
    return false;
  }
  const std::uint64_t sz = entry.slab.mapped_size();
  if (sz == 0U || max_bytes_ == 0U || max_entries_ == 0U || sz > max_bytes_) {
    return false;
  }
  if (!entry.device_buffer.valid() || reg_max_bytes_ == 0U || reg_max_entries_ == 0U ||
      sz > reg_max_bytes_) {
    entry.device_buffer.reset();
    return recycle_unregistered(std::move(entry.slab));
  }
  trim_registered_to_budget(sz);
  trim_unregistered_to_budget(sz);
  try {
    entry.lru_seq = ++seq_;
    buckets_[sz].push_back(std::move(entry));
    cached_bytes_ += sz;
    ++cached_entries_;
    return true;
  } catch (...) {
    return false;
  }
}

void L2SlabPool::clear() noexcept {
  // Destroy all registered DeviceBuffers strictly before releasing unregistered slabs.
  buckets_.clear();
  unreg_buckets_.clear();
  cached_bytes_ = 0U;
  cached_entries_ = 0U;
  unreg_cached_bytes_ = 0U;
  unreg_cached_entries_ = 0U;
}

void L2SlabPool::trim_registered_to_budget(std::uint64_t incoming_bytes) noexcept {
  while ((cached_bytes_ + incoming_bytes > reg_max_bytes_ ||
          (incoming_bytes > 0U && cached_entries_ >= reg_max_entries_)) &&
         cached_entries_ > 0U) {
    auto best_bucket = buckets_.end();
    std::uint64_t best_seq = std::numeric_limits<std::uint64_t>::max();
    // recycle() pushes monotonically increasing lru_seq to the back and acquire()
    // pops from the back, so vec.front() is always the oldest entry in each bucket.
    for (auto it = buckets_.begin(); it != buckets_.end(); ++it) {
      const auto& vec = it->second;
      if (!vec.empty() && vec.front().lru_seq < best_seq) {
        best_seq = vec.front().lru_seq;
        best_bucket = it;
      }
    }
    if (best_bucket == buckets_.end()) {
      break;
    }
    const std::uint64_t victim_bytes = best_bucket->first;
    auto& vec = best_bucket->second;
    Entry demoted = std::move(vec.front());
    vec.erase(vec.begin());
    if (vec.empty() && buckets_.size() > 64U) {
      buckets_.erase(best_bucket);
    }
    cached_bytes_ = (cached_bytes_ >= victim_bytes) ? (cached_bytes_ - victim_bytes) : 0U;
    if (cached_entries_ > 0U) {
      --cached_entries_;
    }
    // Demote userptr BO into the warm faulted unregistered pool (no munmap/re-fault!).
    demoted.device_buffer.reset();
    (void)recycle_unregistered(std::move(demoted.slab));
  }
}

void L2SlabPool::trim_unregistered_to_budget(std::uint64_t incoming_bytes) noexcept {
  while ((cached_bytes_ + unreg_cached_bytes_ + incoming_bytes > max_bytes_ ||
          (incoming_bytes > 0U && cached_entries_ + unreg_cached_entries_ >= max_entries_)) &&
         unreg_cached_entries_ > 0U) {
    auto best_bucket = unreg_buckets_.end();
    std::uint64_t best_seq = std::numeric_limits<std::uint64_t>::max();
    for (auto it = unreg_buckets_.begin(); it != unreg_buckets_.end(); ++it) {
      const auto& vec = it->second;
      if (!vec.empty() && vec.front().lru_seq < best_seq) {
        best_seq = vec.front().lru_seq;
        best_bucket = it;
      }
    }
    if (best_bucket == unreg_buckets_.end()) {
      break;
    }
    const std::uint64_t victim_bytes = best_bucket->first;
    auto& vec = best_bucket->second;
    vec.erase(vec.begin());
    if (vec.empty() && unreg_buckets_.size() > 64U) {
      unreg_buckets_.erase(best_bucket);
    }
    unreg_cached_bytes_ =
        (unreg_cached_bytes_ >= victim_bytes) ? (unreg_cached_bytes_ - victim_bytes) : 0U;
    if (unreg_cached_entries_ > 0U) {
      --unreg_cached_entries_;
    }
  }
}

void NvmePrefetcher::start(NvmeTierSupervisor* supervisor, std::uint64_t incarnation,
                           std::uint64_t session_id, std::size_t max_slots,
                           void (*on_demand_wait_zero)(void*) noexcept,
                           void* on_demand_wait_zero_ctx) noexcept {
  if (running_ || supervisor == nullptr || max_slots == 0U) {
    return;
  }
  supervisor_ = supervisor;
  incarnation_ = incarnation;
  session_id_ = session_id;
  on_demand_wait_zero_ = on_demand_wait_zero;
  on_demand_wait_zero_ctx_ = on_demand_wait_zero_ctx;
  max_slots_ = std::min<std::size_t>(max_slots, kMaxSlots);
  max_active_readers_ =
      parse_nvme_concurrency_env("METAFLUX_NVME_MAX_ACTIVE_READERS", kWorkerCount, kWorkerCount);
  max_dma_readers_ = parse_nvme_concurrency_env("METAFLUX_NVME_MAX_DMA_READERS",
                                                kDefaultMaxDmaReaders, kWorkerCount);
  stop_ = false;
  {
    std::lock_guard<std::mutex> dlock(dma_mu_);
    dma_active_ = 0U;
    dma_stop_ = false;
  }
  const std::size_t target_workers = std::min<std::size_t>(max_active_readers_, max_slots_);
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
    {
      std::lock_guard<std::mutex> dlock(dma_mu_);
      dma_stop_ = true;
    }
    dma_cv_.notify_all();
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

void NvmePrefetcher::shutdown() noexcept {
  bool any_joinable = false;
  for (const auto& t : workers_) {
    if (t.joinable()) {
      any_joinable = true;
      break;
    }
  }
  if (any_joinable) {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
      for (auto& slot : slots_) {
        if (slot.state == PrefetchState::kQueued || slot.state == PrefetchState::kLoading) {
          slot.cancelled = true;
        }
      }
    }
    {
      std::lock_guard<std::mutex> dlock(dma_mu_);
      dma_stop_ = true;
    }
    dma_cv_.notify_all();
    cv_worker_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) {
        t.join();
      }
    }
  }
  // Worker is fully stopped/joined: safe to unpin any remaining queued spiller comp pins
  // and destroy all slot DeviceBuffers before slabs on the session thread.
  for (auto& slot : slots_) {
    if (slot.from_spiller_comp && slot.spiller != nullptr) {
      slot.spiller->unpin_borrowed_comp(slot.spiller_slot_idx);
    }
    slot.entry.reset();
    slot.state = PrefetchState::kEmpty;
    slot.object_id = 0U;
    slot.object_generation = 0U;
    slot.logical_bytes = 0U;
    slot.registered_bytes = 0U;
    slot.enqueue_seq = 0U;
    slot.cancelled = false;
    slot.dma_started = false;
    slot.from_spiller_comp = false;
    slot.comp_precomp_ready = false;
    slot.comp_src_bytes = 0U;
    slot.comp_src_ptr = nullptr;
    slot.spiller_slot_idx = 0U;
    slot.spiller = nullptr;
  }
  reserved_bytes_ = 0U;
  registered_bytes_ = 0U;
  active_slots_.store(0U, std::memory_order_release);
  in_flight_reads_.store(0U, std::memory_order_release);
  running_ = false;
  stop_ = false;
  on_demand_wait_zero_ = nullptr;
  on_demand_wait_zero_ctx_ = nullptr;
  {
    std::lock_guard<std::mutex> dlock(dma_mu_);
    dma_active_ = 0U;
    dma_stop_ = false;
  }
}

bool NvmePrefetcher::has_object(std::uint64_t object_id, std::uint32_t generation) noexcept {
  if (active_slots_.load(std::memory_order_acquire) == 0U) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  for (std::size_t i = 0U; i < max_slots_; ++i) {
    const auto& s = slots_[i];
    if (s.state != PrefetchState::kEmpty && s.state != PrefetchState::kFailed && !s.cancelled &&
        s.object_id == object_id && s.object_generation == generation) {
      return true;
    }
  }
  return false;
}

bool NvmePrefetcher::enqueue(std::uint64_t object_id, std::uint32_t generation,
                             std::uint64_t logical_bytes, L2SlabPool::Entry& entry,
                             std::uint32_t hint_stored_bytes,
                             LaunchGroupKey pf_group_key) noexcept {
  if (!running_ || max_slots_ == 0U || !entry.slab.valid() || logical_bytes == 0U) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (stop_) {
      return false;
    }
    std::size_t free_idx = kMaxSlots;
    for (std::size_t i = 0U; i < max_slots_; ++i) {
      const auto& s = slots_[i];
      if (s.state == PrefetchState::kEmpty) {
        if (free_idx == kMaxSlots) {
          free_idx = i;
        }
      } else if (s.state != PrefetchState::kFailed && !s.cancelled &&
                 s.object_id == object_id && s.object_generation == generation) {
        return false;
      }
    }
    if (free_idx >= max_slots_) {
      return false;
    }
    PrefetchSlot& slot = slots_[free_idx];
    slot.state = PrefetchState::kQueued;
    slot.object_id = object_id;
    slot.object_generation = generation;
    slot.nvme_stored_bytes = hint_stored_bytes;
    slot.logical_bytes = logical_bytes;
    slot.registered_bytes = entry.device_buffer.valid() ? entry.slab.mapped_size() : 0U;
    slot.enqueue_seq = ++next_seq_;
    slot.cancelled = false;
    slot.dma_started = false;
    slot.from_spiller_comp = false;
    slot.comp_precomp_ready = false;
    slot.comp_src_bytes = 0U;
    slot.comp_src_ptr = nullptr;
    slot.spiller_slot_idx = 0U;
    slot.spiller = nullptr;
    slot.pf_group_key = pf_group_key;
    slot.demand_wait_state.store(0U, std::memory_order_relaxed);
    slot.entry = std::move(entry);
    reserved_bytes_ += logical_bytes;
    registered_bytes_ += slot.registered_bytes;
    active_slots_.fetch_add(1U, std::memory_order_release);
  }
  cv_worker_.notify_one();
  return true;
}

bool NvmePrefetcher::enqueue_spiller_comp(std::uint64_t object_id, std::uint32_t generation,
                                          std::uint64_t logical_bytes, L2SlabPool::Entry& entry,
                                          NvmeSpiller* spiller, std::size_t spiller_slot_idx,
                                          const void* comp_ptr, std::uint32_t comp_bytes,
                                          bool precomp_ready,
                                          LaunchGroupKey pf_group_key) noexcept {
  if (!running_ || max_slots_ == 0U || !entry.slab.valid() || logical_bytes == 0U ||
      spiller == nullptr || comp_ptr == nullptr) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (stop_) {
      return false;
    }
    std::size_t free_idx = kMaxSlots;
    for (std::size_t i = 0U; i < max_slots_; ++i) {
      const auto& s = slots_[i];
      if (s.state == PrefetchState::kEmpty) {
        if (free_idx == kMaxSlots) {
          free_idx = i;
        }
      } else if (s.state != PrefetchState::kFailed && !s.cancelled &&
                 s.object_id == object_id && s.object_generation == generation) {
        return false;
      }
    }
    if (free_idx >= max_slots_) {
      return false;
    }
    PrefetchSlot& slot = slots_[free_idx];
    slot.state = PrefetchState::kQueued;
    slot.object_id = object_id;
    slot.object_generation = generation;
    slot.nvme_stored_bytes = 0U;
    slot.logical_bytes = logical_bytes;
    slot.registered_bytes = entry.device_buffer.valid() ? entry.slab.mapped_size() : 0U;
    slot.enqueue_seq = ++next_seq_;
    slot.cancelled = false;
    slot.dma_started = false;
    slot.from_spiller_comp = true;
    slot.comp_precomp_ready = precomp_ready;
    slot.comp_src_bytes = comp_bytes;
    slot.comp_src_ptr = comp_ptr;
    slot.spiller_slot_idx = spiller_slot_idx;
    slot.spiller = spiller;
    slot.pf_group_key = pf_group_key;
    slot.demand_wait_state.store(1U, std::memory_order_relaxed);
    slot.entry = std::move(entry);
    reserved_bytes_ += logical_bytes;
    registered_bytes_ += slot.registered_bytes;
    active_slots_.fetch_add(1U, std::memory_order_release);
  }
  cv_worker_.notify_one();
  return true;
}

namespace {
struct SpillerUnpinList final {
  std::array<std::pair<NvmeSpiller*, std::size_t>, NvmePrefetcher::kMaxSlots> items{};
  std::size_t count = 0U;
  void push(PrefetchSlot& s) noexcept {
    if (s.from_spiller_comp && s.spiller != nullptr && count < items.size()) {
      items[count++] = {s.spiller, s.spiller_slot_idx};
    }
    s.from_spiller_comp = false;
    s.comp_precomp_ready = false;
    s.comp_src_bytes = 0U;
    s.comp_src_ptr = nullptr;
    s.spiller_slot_idx = 0U;
    s.spiller = nullptr;
  }
  ~SpillerUnpinList() {
    for (std::size_t i = 0U; i < count; ++i) {
      items[i].first->unpin_borrowed_comp(items[i].second);
    }
  }
};
}  // namespace

NvmePrefetcher::ClaimStatus NvmePrefetcher::try_claim(
    std::uint64_t object_id, std::uint32_t generation, L2SlabPool::Entry& out_entry,
    std::array<L2SlabPool::Entry, kMaxSlots>& out_reclaimed, std::size_t& out_reclaimed_count,
    void (*before_wait)(void*) noexcept, void* before_wait_ctx, bool* out_waited) noexcept {
  out_reclaimed_count = 0U;
  if (out_waited != nullptr) {
    *out_waited = false;
  }
  if (active_slots_.load(std::memory_order_acquire) == 0U) {
    return ClaimStatus::kMiss;
  }
  SpillerUnpinList unpins;
  std::unique_lock<std::mutex> lock(mu_);
  for (std::size_t i = 0U; i < max_slots_; ++i) {
    PrefetchSlot& s = slots_[i];
    if (s.state == PrefetchState::kEmpty || s.object_id != object_id ||
        s.object_generation != generation) {
      continue;
    }
    if (s.state == PrefetchState::kLoading) {
      if (before_wait != nullptr) {
        lock.unlock();
        before_wait(before_wait_ctx);
        lock.lock();
      }
      if (s.state == PrefetchState::kLoading) {
        // Track DMA wait separately from post-DMA CPU decompression so NvmeSpiller is only
        // throttled to 1U while the waited prefetch slot still has NVMe read DMA in flight.
        struct DemandWaitGuard final {
          std::atomic<std::size_t>* counter = nullptr;
          std::atomic<std::uint8_t>* state = nullptr;
          bool active = false;
          DemandWaitGuard(std::atomic<std::size_t>* c, std::atomic<std::uint8_t>* st) noexcept
              : counter(c), state(st) {
            counter->fetch_add(1U, std::memory_order_acq_rel);
            const std::uint8_t prev = state->fetch_or(2U, std::memory_order_acq_rel);
            if ((prev & 1U) != 0U) {
              state->fetch_and(static_cast<std::uint8_t>(~2U), std::memory_order_acq_rel);
              counter->fetch_sub(1U, std::memory_order_release);
              return;
            }
            active = true;
          }
          ~DemandWaitGuard() {
            if (!active) {
              return;
            }
            const std::uint8_t after =
                state->fetch_and(static_cast<std::uint8_t>(~2U), std::memory_order_acq_rel);
            if ((after & 1U) == 0U) {
              counter->fetch_sub(1U, std::memory_order_release);
            }
          }
        };
        if (out_waited != nullptr) {
          *out_waited = true;
        }
        const DemandWaitGuard dw_guard{&demand_wait_active_, &s.demand_wait_state};
        const std::uint64_t wait_t0 = monotonic_time_ns();
        ++session_waiters_;
        cv_session_.wait(lock, [&]() { return s.state != PrefetchState::kLoading; });
        --session_waiters_;
        wait_ns_.fetch_add(monotonic_time_ns() - wait_t0, std::memory_order_relaxed);
      }
    }
    const std::uint64_t bytes = s.logical_bytes;
    const std::uint64_t reg_bytes = s.registered_bytes;
    if (s.state == PrefetchState::kReady && !s.cancelled) {
      out_entry = std::move(s.entry);
      s.state = PrefetchState::kEmpty;
      s.object_id = 0U;
      s.object_generation = 0U;
      s.logical_bytes = 0U;
      s.registered_bytes = 0U;
      s.enqueue_seq = 0U;
      s.cancelled = false;
      s.dma_started = false;
      unpins.push(s);
      reserved_bytes_ = (reserved_bytes_ >= bytes) ? (reserved_bytes_ - bytes) : 0U;
      registered_bytes_ = (registered_bytes_ >= reg_bytes) ? (registered_bytes_ - reg_bytes) : 0U;
      active_slots_.fetch_sub(1U, std::memory_order_release);
      return ClaimStatus::kReady;
    }
    if (s.state == PrefetchState::kQueued && !s.cancelled) {
      // Zero-cancel direct handoff: prediction was accurate but worker had not started
      // reading yet. Steal the already-reserved slab directly onto the session thread
      // (no false cancel, no wide-prefetch backoff, no extra eviction/pool bounce).
      out_entry = std::move(s.entry);
      s.state = PrefetchState::kEmpty;
      s.object_id = 0U;
      s.object_generation = 0U;
      s.logical_bytes = 0U;
      s.registered_bytes = 0U;
      s.enqueue_seq = 0U;
      s.cancelled = false;
      s.dma_started = false;
      unpins.push(s);
      reserved_bytes_ = (reserved_bytes_ >= bytes) ? (reserved_bytes_ - bytes) : 0U;
      registered_bytes_ = (registered_bytes_ >= reg_bytes) ? (registered_bytes_ - reg_bytes) : 0U;
      active_slots_.fetch_sub(1U, std::memory_order_release);
      return ClaimStatus::kQueued;
    }
    if (out_reclaimed_count < kMaxSlots) {
      out_reclaimed[out_reclaimed_count++] = std::move(s.entry);
    } else {
      s.entry.reset();
    }
    s.state = PrefetchState::kEmpty;
    s.object_id = 0U;
    s.object_generation = 0U;
    s.logical_bytes = 0U;
    s.registered_bytes = 0U;
    s.enqueue_seq = 0U;
    s.cancelled = false;
    s.dma_started = false;
    unpins.push(s);
    reserved_bytes_ = (reserved_bytes_ >= bytes) ? (reserved_bytes_ - bytes) : 0U;
    registered_bytes_ = (registered_bytes_ >= reg_bytes) ? (registered_bytes_ - reg_bytes) : 0U;
    active_slots_.fetch_sub(1U, std::memory_order_release);
    return ClaimStatus::kMiss;
  }
  return ClaimStatus::kMiss;
}

void NvmePrefetcher::reap_failed(std::array<L2SlabPool::Entry, kMaxSlots>& out_reclaimed,
                                 std::size_t& out_reclaimed_count) noexcept {
  out_reclaimed_count = 0U;
  if (active_slots_.load(std::memory_order_acquire) == 0U) {
    return;
  }
  SpillerUnpinList unpins;
  std::lock_guard<std::mutex> lock(mu_);
  for (std::size_t i = 0U; i < max_slots_; ++i) {
    PrefetchSlot& s = slots_[i];
    if (s.state == PrefetchState::kFailed) {
      const std::uint64_t bytes = s.logical_bytes;
      const std::uint64_t reg_bytes = s.registered_bytes;
      if (out_reclaimed_count < kMaxSlots) {
        out_reclaimed[out_reclaimed_count++] = std::move(s.entry);
      } else {
        s.entry.reset();
      }
      s.state = PrefetchState::kEmpty;
      s.object_id = 0U;
      s.object_generation = 0U;
      s.logical_bytes = 0U;
      s.registered_bytes = 0U;
      s.enqueue_seq = 0U;
      s.cancelled = false;
      s.dma_started = false;
      unpins.push(s);
      reserved_bytes_ = (reserved_bytes_ >= bytes) ? (reserved_bytes_ - bytes) : 0U;
      registered_bytes_ = (registered_bytes_ >= reg_bytes) ? (registered_bytes_ - reg_bytes) : 0U;
      active_slots_.fetch_sub(1U, std::memory_order_release);
    }
  }
}

bool NvmePrefetcher::evict_stale_slot(std::span<const std::uint64_t> keep_ids,
                                      L2SlabPool::Entry& out_reclaimed,
                                      std::uint64_t& out_cancels,
                                      std::uint64_t* out_queued_evicts,
                                      bool allow_ready_evict) noexcept {
  if (active_slots_.load(std::memory_order_acquire) == 0U) {
    return false;
  }
  SpillerUnpinList unpins;
  std::lock_guard<std::mutex> lock(mu_);
  auto is_kept = [&](std::uint64_t obj_id) noexcept -> bool {
    for (std::uint64_t keep_id : keep_ids) {
      if (obj_id == keep_id) {
        return true;
      }
    }
    return false;
  };
  std::size_t best = kMaxSlots;
  // 1. Prefer already-failed slot (0 wasted DMA, 0 cancels).
  for (std::size_t i = 0U; i < max_slots_; ++i) {
    if (slots_[i].state == PrefetchState::kFailed) {
      best = i;
      break;
    }
  }
  // 2. Next prefer kQueued with highest enqueue_seq (furthest lookahead, 0 wasted DMA).
  if (best >= max_slots_) {
    std::uint64_t max_seq = 0U;
    for (std::size_t i = 0U; i < max_slots_; ++i) {
      const PrefetchSlot& s = slots_[i];
      if (s.state == PrefetchState::kQueued && !is_kept(s.object_id) &&
          s.enqueue_seq >= max_seq) {
        max_seq = s.enqueue_seq;
        best = i;
      }
    }
  }
  // 3. Finally prefer kReady with highest enqueue_seq (never discard soonest-needed lookahead).
  if (best >= max_slots_ && allow_ready_evict) {
    std::uint64_t max_seq = 0U;
    for (std::size_t i = 0U; i < max_slots_; ++i) {
      const PrefetchSlot& s = slots_[i];
      if (s.state == PrefetchState::kReady && !is_kept(s.object_id) &&
          s.enqueue_seq >= max_seq) {
        max_seq = s.enqueue_seq;
        best = i;
      }
    }
  }
  if (best >= max_slots_) {
    return false;
  }
  PrefetchSlot& s = slots_[best];
  const std::uint64_t bytes = s.logical_bytes;
  const std::uint64_t reg_bytes = s.registered_bytes;
  if (s.state == PrefetchState::kQueued) {
    // Unstarted kQueued eviction wastes zero NVMe DMA; track separately from real cancels
    // so it does not falsely trigger wide-prefetch cooldown/backoff.
    if (out_queued_evicts != nullptr) {
      ++(*out_queued_evicts);
    }
  } else if (s.state != PrefetchState::kFailed) {
    ++out_cancels;
  }
  out_reclaimed = std::move(s.entry);
  s.state = PrefetchState::kEmpty;
  s.object_id = 0U;
  s.object_generation = 0U;
  s.logical_bytes = 0U;
  s.registered_bytes = 0U;
  s.enqueue_seq = 0U;
  s.cancelled = false;
  s.dma_started = false;
  unpins.push(s);
  reserved_bytes_ = (reserved_bytes_ >= bytes) ? (reserved_bytes_ - bytes) : 0U;
  registered_bytes_ = (registered_bytes_ >= reg_bytes) ? (registered_bytes_ - reg_bytes) : 0U;
  active_slots_.fetch_sub(1U, std::memory_order_release);
  return true;
}

bool NvmePrefetcher::evict_one_slot(L2SlabPool::Entry& out_reclaimed,
                                    std::uint64_t& out_cancels,
                                    void (*before_wait)(void*) noexcept,
                                    void* before_wait_ctx,
                                    std::uint64_t* out_queued_evicts) noexcept {
  if (active_slots_.load(std::memory_order_acquire) == 0U) {
    return false;
  }
  SpillerUnpinList unpins;
  std::unique_lock<std::mutex> lock(mu_);
  std::size_t victim = kMaxSlots;

  // 1. Prefer already-failed slot (0 wasted work, 0 cancels).
  for (std::size_t i = 0U; i < max_slots_; ++i) {
    if (slots_[i].state == PrefetchState::kFailed) {
      victim = i;
      break;
    }
  }
  // 2. Next prefer kQueued slot with highest enqueue_seq (furthest lookahead, 0 wasted DMA).
  if (victim >= max_slots_) {
    std::uint64_t max_seq = 0U;
    for (std::size_t i = 0U; i < max_slots_; ++i) {
      if (slots_[i].state == PrefetchState::kQueued && slots_[i].enqueue_seq >= max_seq) {
        max_seq = slots_[i].enqueue_seq;
        victim = i;
      }
    }
  }
  // 3. Next prefer kReady slot with highest enqueue_seq (preserves soonest-needed lookahead).
  if (victim >= max_slots_) {
    std::uint64_t max_seq = 0U;
    for (std::size_t i = 0U; i < max_slots_; ++i) {
      if (slots_[i].state == PrefetchState::kReady && slots_[i].enqueue_seq >= max_seq) {
        max_seq = slots_[i].enqueue_seq;
        victim = i;
      }
    }
  }
  // 4. Fallback only if all active slots are kLoading: cancel & wait on furthest lookahead.
  if (victim >= max_slots_) {
    std::uint64_t max_seq = 0U;
    for (std::size_t i = 0U; i < max_slots_; ++i) {
      if (slots_[i].state == PrefetchState::kLoading && slots_[i].enqueue_seq >= max_seq) {
        max_seq = slots_[i].enqueue_seq;
        victim = i;
      }
    }
  }
  if (victim >= max_slots_) {
    return false;
  }

  PrefetchSlot& s = slots_[victim];
  const PrefetchState initial_state = s.state;
  if (s.state == PrefetchState::kLoading) {
    s.cancelled = true;
    if (before_wait != nullptr) {
      lock.unlock();
      before_wait(before_wait_ctx);
      lock.lock();
    }
    if (s.state == PrefetchState::kLoading) {
      const std::uint64_t wait_t0 = monotonic_time_ns();
      ++session_waiters_;
      cv_session_.wait(lock, [&]() { return s.state != PrefetchState::kLoading; });
      --session_waiters_;
      wait_ns_.fetch_add(monotonic_time_ns() - wait_t0, std::memory_order_relaxed);
    }
  }
  const std::uint64_t bytes = s.logical_bytes;
  const std::uint64_t reg_bytes = s.registered_bytes;
  const bool dma_started = s.dma_started;
  if (initial_state == PrefetchState::kQueued ||
      (initial_state == PrefetchState::kLoading && !dma_started)) {
    if (out_queued_evicts != nullptr) {
      ++(*out_queued_evicts);
    }
  } else if (initial_state != PrefetchState::kFailed) {
    ++out_cancels;
  }
  out_reclaimed = std::move(s.entry);
  s.state = PrefetchState::kEmpty;
  s.object_id = 0U;
  s.object_generation = 0U;
  s.logical_bytes = 0U;
  s.registered_bytes = 0U;
  s.enqueue_seq = 0U;
  s.cancelled = false;
  s.dma_started = false;
  unpins.push(s);
  reserved_bytes_ = (reserved_bytes_ >= bytes) ? (reserved_bytes_ - bytes) : 0U;
  registered_bytes_ = (registered_bytes_ >= reg_bytes) ? (registered_bytes_ - reg_bytes) : 0U;
  active_slots_.fetch_sub(1U, std::memory_order_release);
  return true;
}

void NvmePrefetcher::invalidate(std::uint64_t object_id, std::uint32_t generation,
                                std::array<L2SlabPool::Entry, kMaxSlots>& out_reclaimed,
                                std::size_t& out_reclaimed_count,
                                std::uint64_t& out_cancels,
                                std::uint64_t* out_queued_evicts,
                                std::array<LaunchGroupKey, kMaxSlots>* out_cancelled_keys,
                                std::size_t* out_cancelled_key_count) noexcept {
  out_reclaimed_count = 0U;
  if (out_cancelled_key_count != nullptr) {
    *out_cancelled_key_count = 0U;
  }
  if (active_slots_.load(std::memory_order_acquire) == 0U) {
    return;
  }
  SpillerUnpinList unpins;
  std::unique_lock<std::mutex> lock(mu_);
  for (std::size_t i = 0U; i < max_slots_; ++i) {
    PrefetchSlot& s = slots_[i];
    if (s.state != PrefetchState::kEmpty && s.state != PrefetchState::kFailed &&
        s.object_id == object_id && (generation == 0U || s.object_generation == generation)) {
      s.cancelled = true;
    }
  }
  for (std::size_t i = 0U; i < max_slots_; ++i) {
    PrefetchSlot& s = slots_[i];
    if (s.state == PrefetchState::kEmpty || s.object_id != object_id ||
        (generation != 0U && s.object_generation != generation)) {
      continue;
    }
    if (s.state == PrefetchState::kLoading) {
      ++session_waiters_;
      cv_session_.wait(lock, [&]() { return s.state != PrefetchState::kLoading; });
      --session_waiters_;
    }
    const PrefetchState state = s.state;
    const bool was_cancelled = s.cancelled;
    const bool dma_started = s.dma_started;
    const std::uint64_t bytes = s.logical_bytes;
    const std::uint64_t reg_bytes = s.registered_bytes;
    const LaunchGroupKey slot_group_key = s.pf_group_key;
    if (out_reclaimed_count < kMaxSlots) {
      out_reclaimed[out_reclaimed_count++] = std::move(s.entry);
    } else {
      s.entry.reset();
    }
    s.state = PrefetchState::kEmpty;
    s.object_id = 0U;
    s.object_generation = 0U;
    s.logical_bytes = 0U;
    s.registered_bytes = 0U;
    s.enqueue_seq = 0U;
    s.cancelled = false;
    s.dma_started = false;
    unpins.push(s);
    s.pf_group_key = LaunchGroupKey{};
    reserved_bytes_ = (reserved_bytes_ >= bytes) ? (reserved_bytes_ - bytes) : 0U;
    registered_bytes_ = (registered_bytes_ >= reg_bytes) ? (registered_bytes_ - reg_bytes) : 0U;
    active_slots_.fetch_sub(1U, std::memory_order_release);
    if (was_cancelled) {
      if (state == PrefetchState::kQueued || !dma_started) {
        // Unstarted kQueued or zero-DMA skip_dma cancellation wastes zero NVMe DMA;
        // track separately from real cancels so it does not falsely trigger
        // wide-prefetch cooldown/backoff.
        if (out_queued_evicts != nullptr) {
          ++(*out_queued_evicts);
        }
      } else {
        ++out_cancels;
        if (out_cancelled_keys != nullptr && out_cancelled_key_count != nullptr &&
            slot_group_key.cur_anchor != 0U && *out_cancelled_key_count < kMaxSlots) {
          (*out_cancelled_keys)[(*out_cancelled_key_count)++] = slot_group_key;
        }
      }
    }
  }
}

void NvmePrefetcher::worker_loop() noexcept {
  for (;;) {
    std::size_t chosen = kMaxSlots;
    std::uint64_t obj_id = 0U;
    std::uint32_t obj_gen = 0U;
    std::uint32_t hint_stored_bytes = 0U;
    void* dst_ptr = nullptr;
    std::uint64_t logical_bytes = 0U;
    std::uint64_t mapped_cap = 0U;
    bool from_spiller_comp = false;
    bool comp_precomp_ready = false;
    std::uint32_t comp_src_bytes = 0U;
    const void* comp_src_ptr = nullptr;
    std::size_t spiller_slot_idx = 0U;
    NvmeSpiller* spiller_ptr = nullptr;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_worker_.wait(lock, [this]() {
        if (stop_) {
          return true;
        }
        std::size_t loading = 0U;
        bool has_queued = false;
        for (std::size_t i = 0U; i < max_slots_; ++i) {
          if (slots_[i].state == PrefetchState::kLoading) {
            ++loading;
          } else if (slots_[i].state == PrefetchState::kQueued && !slots_[i].cancelled) {
            has_queued = true;
          }
        }
        return has_queued && loading < max_active_readers_;
      });
      if (stop_) {
        return;
      }
      std::uint64_t best_seq = std::numeric_limits<std::uint64_t>::max();
      for (std::size_t i = 0U; i < max_slots_; ++i) {
        if (slots_[i].state == PrefetchState::kQueued && !slots_[i].cancelled &&
            slots_[i].enqueue_seq < best_seq) {
          best_seq = slots_[i].enqueue_seq;
          chosen = i;
        }
      }
      if (chosen >= max_slots_) {
        continue;
      }
      PrefetchSlot& slot = slots_[chosen];
      slot.state = PrefetchState::kLoading;
      obj_id = slot.object_id;
      obj_gen = slot.object_generation;
      hint_stored_bytes = slot.nvme_stored_bytes;
      dst_ptr = slot.entry.slab.data();
      logical_bytes = slot.logical_bytes;
      mapped_cap = slot.entry.slab.mapped_size();
      from_spiller_comp = slot.from_spiller_comp;
      comp_precomp_ready = slot.comp_precomp_ready;
      comp_src_bytes = slot.comp_src_bytes;
      comp_src_ptr = slot.comp_src_ptr;
      spiller_slot_idx = slot.spiller_slot_idx;
      spiller_ptr = slot.spiller;
      slot.spiller = nullptr;
    }
    bool ok = false;
    if (from_spiller_comp) {
      // Zero-DMA background RAM decompression directly from NvmeSpiller's pinned comp_slab:
      // never touches dma_mu_ or in_flight_reads_ and always unpins spiller_slot_idx on exit!
      if (comp_src_ptr != nullptr && dst_ptr != nullptr && logical_bytes > 0U) {
        if (comp_precomp_ready) {
          ok = (supervisor_ != nullptr) &&
               supervisor_->decompress_chunk(comp_src_ptr, comp_src_bytes, dst_ptr, logical_bytes);
        } else {
          std::memcpy(dst_ptr, comp_src_ptr, static_cast<std::size_t>(logical_bytes));
          ok = true;
        }
      }
      if (spiller_ptr != nullptr) {
        spiller_ptr->unpin_borrowed_comp(spiller_slot_idx);
      }
    } else {
    // Decoupled DMA permit gate (leaf dma_mu_, zero lock nesting with mu_ or kvstore):
    // up to max_active_readers_ (12) workers overlap NVMe DMA (capped at max_dma_readers_=8
    // matching MF_KVSTORE_READ_LANES) with parallel AVX-512 CPU decompression!
    struct DmaPermitGuard final {
      std::atomic<std::size_t>* in_flight = nullptr;
      std::mutex* dma_mu = nullptr;
      std::condition_variable* dma_cv = nullptr;
      std::size_t* dma_active = nullptr;
      std::atomic<std::uint8_t>* wait_state = nullptr;
      std::atomic<std::size_t>* demand_wait_active = nullptr;
      void (*on_demand_wait_zero)(void*) noexcept = nullptr;
      void* on_demand_wait_zero_ctx = nullptr;
      bool gate_used = false;
      bool released = false;
      void release() noexcept {
        if (!released) {
          released = true;
          if (wait_state != nullptr && demand_wait_active != nullptr) {
            const std::uint8_t prev = wait_state->fetch_or(1U, std::memory_order_acq_rel);
            if (prev == 2U) {
              if (demand_wait_active->fetch_sub(1U, std::memory_order_release) == 1U &&
                  on_demand_wait_zero != nullptr) {
                on_demand_wait_zero(on_demand_wait_zero_ctx);
              }
            }
          }
          if (in_flight != nullptr) {
            in_flight->fetch_sub(1U, std::memory_order_acq_rel);
          }
          if (gate_used && dma_mu != nullptr && dma_cv != nullptr && dma_active != nullptr) {
            {
              std::lock_guard<std::mutex> dlock(*dma_mu);
              if (*dma_active > 0U) {
                --(*dma_active);
              }
            }
            dma_cv->notify_one();
          }
        }
      }
      ~DmaPermitGuard() { release(); }
    };
    const bool use_dma_gate = (max_dma_readers_ < max_active_readers_);
    bool skip_dma = false;
    if (use_dma_gate) {
      std::unique_lock<std::mutex> dlock(dma_mu_);
      dma_cv_.wait(dlock, [this]() { return dma_stop_ || dma_active_ < max_dma_readers_; });
      if (dma_stop_) {
        skip_dma = true;
      } else {
        ++dma_active_;
      }
    }
    if (!skip_dma) {
      // Avoid issuing wasted DMA if the slot was cancelled while waiting for a DMA permit.
      std::lock_guard<std::mutex> lock(mu_);
      if (stop_ || slots_[chosen].cancelled || supervisor_ == nullptr || dst_ptr == nullptr ||
          logical_bytes == 0U) {
        skip_dma = true;
      } else {
        slots_[chosen].dma_started = true;
      }
    }
    if (skip_dma) {
      if (use_dma_gate) {
        std::lock_guard<std::mutex> dlock(dma_mu_);
        if (dma_active_ > 0U) {
          --dma_active_;
        }
        dma_cv_.notify_one();
      }
    } else {
      in_flight_reads_.fetch_add(1U, std::memory_order_acq_rel);
      DmaPermitGuard dma_guard{&in_flight_reads_, &dma_mu_, &dma_cv_, &dma_active_,
                               &slots_[chosen].demand_wait_state, &demand_wait_active_,
                               on_demand_wait_zero_, on_demand_wait_zero_ctx_,
                               use_dma_gate, false};
      const auto on_dma_done = [](void* ctx) noexcept {
        static_cast<DmaPermitGuard*>(ctx)->release();
      };
      const std::uint64_t read_t0 = monotonic_time_ns();
      ok = (supervisor_ != nullptr && dst_ptr != nullptr && logical_bytes > 0U) &&
           supervisor_->get_tensor(incarnation_, session_id_, obj_id, obj_gen, dst_ptr,
                                   logical_bytes, mapped_cap, hint_stored_bytes, on_dma_done,
                                   &dma_guard);
      read_ns_.fetch_add(monotonic_time_ns() - read_t0, std::memory_order_relaxed);
      dma_guard.release();
    }
    }
    bool notify_session = false;
    bool notify_worker = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      PrefetchSlot& slot = slots_[chosen];
      slot.state = (ok && !slot.cancelled) ? PrefetchState::kReady : PrefetchState::kFailed;
      notify_session = (session_waiters_ > 0U);
      notify_worker = (max_active_readers_ < max_slots_);
    }
    if (notify_worker) {
      cv_worker_.notify_one();
    }
    if (notify_session) {
      cv_session_.notify_all();
    }
  }
}

void NvmeSpiller::start(NvmeTierSupervisor* supervisor, std::uint64_t incarnation,
                        std::uint64_t session_id, std::size_t max_slots,
                        const std::atomic<std::uint64_t>* last_read_ns,
                        const std::atomic<std::size_t>* prefetch_in_flight,
                        const std::atomic<std::size_t>* demand_read_waiter,
                        bool allow_read_deferral) noexcept {
  if (running_ || supervisor == nullptr || max_slots == 0U) {
    return;
  }
  supervisor_ = supervisor;
  incarnation_ = incarnation;
  session_id_ = session_id;
  max_slots_ = std::min<std::size_t>(max_slots, kMaxSlots);
  max_active_writers_ = parse_nvme_concurrency_env(
      "METAFLUX_NVME_MAX_ACTIVE_WRITERS", kDefaultMaxDmaWriters, kDefaultMaxDmaWriters);
  max_queued_spill_bytes_ = parse_nvme_mib_env("METAFLUX_NVME_MAX_SPILL_MIB",
                                               default_max_queued_spill_bytes(), UINT64_C(1),
                                               UINT64_C(4096));
  allow_read_deferral_ =
      allow_read_deferral &&
      (max_queued_spill_bytes_ >= UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024));
  last_read_ns_ = last_read_ns;
  prefetch_in_flight_ = prefetch_in_flight;
  demand_read_waiter_ = demand_read_waiter;
  next_dispatch_seq_ = 0U;
  next_reserve_seq_ = 0U;
  dma_active_ = 0U;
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

void NvmeSpiller::stop_worker() noexcept {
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

void NvmeSpiller::clear_remaining_slots() noexcept {
  // All workers & compressors are stopped/joined: safe to destroy all remaining
  // DeviceBuffers strictly before their AnonymousHostSlabs on the session thread.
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
  queued_count_ = 0U;
  writing_count_ = 0U;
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
}

bool NvmeSpiller::ensure_comp_workers_locked() noexcept {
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

void NvmeSpiller::reap_detached_entries(std::vector<L2SlabPool::Entry>& out_entries) noexcept {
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

bool NvmeSpiller::wait_one_detached_entry(L2SlabPool::Entry& out_entry) noexcept {
  out_entry.reset();
  std::unique_lock<std::mutex> lock(mu_);
  if (detached_entries_.empty() && comp_queued_count_ == 0U && compressing_count_ == 0U) {
    return false;
  }
  if (detached_entries_.empty()) {
    ++session_waiters_;
    cv_session_.wait(lock, [this]() {
      return !detached_entries_.empty() || (comp_queued_count_ == 0U && compressing_count_ == 0U) ||
             stop_;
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

bool NvmeSpiller::enqueue(std::uint64_t object_id, std::uint32_t generation,
                          std::uint64_t logical_bytes, L2SlabPool::Entry& entry,
                          bool keep_device_buffer, bool detach_after_compress,
                          AnonymousHostSlab* prealloc_comp_slab,
                          std::uint8_t spill_prio) noexcept {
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
        logical_bytes <= NvmeTierSupervisor::kTensorChunkBytes && ensure_comp_workers_locked();
    SpillSlot& slot = slots_[free_idx];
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
      // Transfer ONLY the host slab into NvmeSpiller (worker never touches DeviceBuffer);
      // caller's entry.device_buffer is unregistered immediately on the session thread so
      // detached spill slabs never accumulate AMDGPU_GEM_USERPTR BOs in vkQueueSubmit2.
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
  if (routed_to_comp) {
    cv_comp_.notify_one();
  } else if (new_active >= 2U) {
    cv_worker_.notify_all();
  } else {
    cv_worker_.notify_one();
  }
  return true;
}

bool NvmeSpiller::enqueue_writeback(std::uint64_t object_id, std::uint32_t generation,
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
    SpillSlot& slot = slots_[free_idx];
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

void NvmeSpiller::unpin_borrowed_comp(std::size_t slot_idx) noexcept {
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

bool NvmeSpiller::can_prefetch_comp(std::uint64_t object_id, std::uint32_t generation) noexcept {
  if (active_slots_.load(std::memory_order_acquire) == 0U) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  const std::size_t idx = slot_hash_find_locked(object_id, generation);
  if (idx >= max_slots_) {
    return false;
  }
  const SpillSlot& s = slots_[idx];
  return (s.state == SpillState::kQueued || s.state == SpillState::kWriting ||
          s.state == SpillState::kDone) &&
         s.detached_comp && s.comp_slab.valid() && !s.discard_on_done && !s.stale_write;
}

bool NvmeSpiller::can_prefetch_queued_comp(std::uint64_t object_id,
                                           std::uint32_t generation) noexcept {
  if (active_slots_.load(std::memory_order_acquire) == 0U) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mu_);
  const std::size_t idx = slot_hash_find_locked(object_id, generation);
  if (idx >= max_slots_) {
    return false;
  }
  const SpillSlot& s = slots_[idx];
  return s.state == SpillState::kQueued && s.detached_comp && s.comp_slab.valid() &&
         !s.discard_on_done && !s.stale_write;
}

bool NvmeSpiller::pin_comp_for_prefetch(std::uint64_t object_id, std::uint32_t generation,
                                        const void*& out_comp_ptr, std::uint32_t& out_comp_bytes,
                                        std::uint64_t& out_logical_bytes, bool& out_precomp_ready,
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
  SpillSlot& s = slots_[idx];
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

bool NvmeSpiller::handle_prefetched_reclaim(std::uint64_t object_id, std::uint32_t generation,
                                            bool for_write, bool& out_still_in_flight,
                                            bool& out_wrote_ok, std::uint32_t& out_stored_bytes,
                                            AnonymousHostSlab& out_comp_slab) noexcept {
  out_still_in_flight = false;
  out_wrote_ok = false;
  out_stored_bytes = 0U;
  out_comp_slab.reset();
  if (active_slots_.load(std::memory_order_acquire) == 0U) {
    return false;
  }
  bool wake_reserve = false;
  {
    std::unique_lock<std::mutex> lock(mu_);
    const std::size_t idx = slot_hash_find_locked(object_id, generation);
    if (idx >= max_slots_) {
      return false;
    }
    SpillSlot& s = slots_[idx];
    if (s.state == SpillState::kQueued) {
      if (s.decompress_pins > 0U) {
        ++session_waiters_;
        cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
        --session_waiters_;
      }
      if (s.state == SpillState::kQueued) {
        const std::uint64_t freed_bytes = s.accounted_bytes;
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

bool NvmeSpiller::promote_borrowed_to_evict(std::uint64_t object_id, std::uint32_t generation,
                                            L2SlabPool::Entry& entry, bool& out_already_done,
                                            bool& out_wrote_ok,
                                            std::uint32_t* out_stored_bytes,
                                            bool keep_device_buffer,
                                            AnonymousHostSlab* out_comp_slab,
                                            bool* out_stale_drained,
                                            void (*before_wait)(void*) noexcept,
                                            void* before_wait_ctx,
                                            bool allow_wait) noexcept {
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
  SpillSlot& s = slots_[idx];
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
          const std::uint64_t wait_t0 = monotonic_time_ns();
          {
            SpillWaiterGuard waiter_guard(&spill_waiter_active_, &cv_worker_, &reserve_mu_,
                                          &reserve_cv_);
            ++session_waiters_;
            cv_session_.wait(lock, [&]() { return s.state != SpillState::kWriting; });
            --session_waiters_;
          }
          wait_ns_.fetch_add(monotonic_time_ns() - wait_t0, std::memory_order_relaxed);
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
      // Unmutated borrowed_comp: s.comp_slab already holds the exact current bytes;
      // keep it spilling and let caller immediately recycle entry (0 wait, 0 recompress!).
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
      // Transfer ONLY slab ownership into the active spill slot without unmapping or changing
      // the virtual address that the worker thread reads via O_DIRECT: 0 wait, 0 extra write.
      // Caller's entry.device_buffer is unregistered immediately on the session thread.
      s.registered_bytes = 0U;
      s.entry.reset();
      s.entry.slab = std::move(entry.slab);
    }
    s.borrowed = false;
    out_already_done = false;
    out_wrote_ok = false;
    return true;
  }
  // Already kDone or kFailed: reap slot atomically; caller retains entry to recycle or restore.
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

void NvmeSpiller::reap_completed(std::span<CompletedSpill> out_completed,
                                 std::size_t& out_count) noexcept {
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
      SpillSlot& s = slots_[idx];
      if (s.decompress_pins > 0U) {
        continue;
      }
      const std::uint64_t freed_bytes = s.accounted_bytes;
      CompletedSpill& dst = out_completed[out_count++];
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

bool NvmeSpiller::wait_one_completed(CompletedSpill& out_completed,
                                     void (*before_wait)(void*) noexcept,
                                     void* before_wait_ctx,
                                     std::uint64_t wake_if_free_bytes,
                                     bool* out_woke_free) noexcept {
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
    const std::uint64_t wait_t0 = monotonic_time_ns();
    {
      SpillWaiterGuard waiter_guard(&spill_waiter_active_, &cv_worker_, &reserve_mu_, &reserve_cv_);
      ++session_waiters_;
      cv_session_.wait(lock, [&]() {
        return find_completed() < max_slots_ || can_fit_free() || !has_pending_work();
      });
      --session_waiters_;
    }
    wait_ns_.fetch_add(monotonic_time_ns() - wait_t0, std::memory_order_relaxed);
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

  SpillSlot& s = slots_[idx];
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

bool NvmeSpiller::reclaim_object(std::uint64_t object_id, std::uint32_t generation,
                                 L2SlabPool::Entry& out_entry, bool& out_wrote_ok,
                                 bool allow_borrow, bool& out_borrowed,
                                 void (*before_wait)(void*) noexcept,
                                 void* before_wait_ctx,
                                 std::uint32_t* out_stored_bytes,
                                 ReclaimedCompData* out_comp_data) noexcept {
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
  std::unique_lock<std::mutex> lock(mu_);
  const std::size_t idx = slot_hash_find_locked(object_id, generation);
  if (idx >= max_slots_) {
    return false;
  }
  SpillSlot& s = slots_[idx];
  if (s.state == SpillState::kCompQueued) {
    // Cancel strictly BEFORE Stage-1 compressor touches it: 0 compress, 0 NVMe write, 0 read!
    const std::uint64_t freed_bytes = s.accounted_bytes;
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
      const std::uint64_t wait_t0 = monotonic_time_ns();
      ++session_waiters_;
      cv_session_.wait(lock, [&]() { return s.state != SpillState::kCompressing; });
      --session_waiters_;
      wait_ns_.fetch_add(monotonic_time_ns() - wait_t0, std::memory_order_relaxed);
    }
  }
  if (s.state == SpillState::kQueued) {
    if (s.decompress_pins > 0U) {
      ++session_waiters_;
      cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
      --session_waiters_;
    }
    if (s.state == SpillState::kQueued) {
      // Cancel strictly BEFORE Stage-2 DMA worker picks it up: 0-byte NVMe write + 0-byte read!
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
    if (s.detached_comp && s.comp_slab.valid() && !s.discard_on_done && out_comp_data != nullptr) {
      // Zero-wait borrow-decompress of immutable s.comp_slab while O_DIRECT write runs:
      // s.comp_slab stays owned and pinned on SpillSlot until reap_completed(), while caller
      // decompresses into a brand-new disjoint L2 slab with 0 ms wait!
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
      // Zero-wait read-only borrow: worker only reads immutable slab bytes via O_DIRECT;
      // Session keeps object.nvme_spill_in_flight == true so slab is never mutated, evicted,
      // promoted, or freed until this slot finishes and is reaped or waited.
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
      const std::uint64_t wait_t0 = monotonic_time_ns();
      {
        SpillWaiterGuard waiter_guard(&spill_waiter_active_, &cv_worker_, &reserve_mu_,
                                      &reserve_cv_);
        ++session_waiters_;
        cv_session_.wait(lock, [&]() { return s.state != SpillState::kWriting; });
        --session_waiters_;
      }
      wait_ns_.fetch_add(monotonic_time_ns() - wait_t0, std::memory_order_relaxed);
    }
  }
  // Now guaranteed kDone or kFailed; intact RAM slab (or comp_slab) returned with 0-byte NVMe read!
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

bool NvmeSpiller::wait_borrowed_complete(std::uint64_t object_id, std::uint32_t generation,
                                         bool& out_wrote_ok,
                                         void (*before_wait)(void*) noexcept,
                                         void* before_wait_ctx,
                                         std::uint32_t* out_stored_bytes,
                                         bool* out_still_in_flight,
                                         AnonymousHostSlab* out_comp_slab) noexcept {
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
  SpillSlot& s = slots_[idx];
  if (s.state == SpillState::kQueued) {
    if (s.decompress_pins > 0U) {
      ++session_waiters_;
      cv_session_.wait(lock, [&]() { return s.decompress_pins == 0U; });
      --session_waiters_;
    }
    if (s.state == SpillState::kQueued) {
      // Cancel proactive writeback or borrowed_comp strictly BEFORE worker starts reading: O(1), 0 wait!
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
      // Disjoint L2 slab vs s.comp_slab: mark write stale and let caller mutate L2 immediately!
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
      const std::uint64_t wait_t0 = monotonic_time_ns();
      {
        SpillWaiterGuard waiter_guard(&spill_waiter_active_, &cv_worker_, &reserve_mu_,
                                      &reserve_cv_);
        ++session_waiters_;
        cv_session_.wait(lock, [&]() { return s.state != SpillState::kWriting; });
        --session_waiters_;
      }
      wait_ns_.fetch_add(monotonic_time_ns() - wait_t0, std::memory_order_relaxed);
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

void NvmeSpiller::drain_pending_discards() noexcept {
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

bool NvmeSpiller::cancel_or_discard(std::uint64_t object_id, std::uint32_t generation,
                                    bool already_spilled_on_nvme,
                                    AnonymousHostSlab* borrowed_l2_slab,
                                    L2SlabPool::Entry& out_entry,
                                    AnonymousHostSlab& out_comp_slab, bool& out_wrote_ok,
                                    bool& out_deferred_erase) noexcept {
  out_entry.reset();
  out_comp_slab.reset();
  out_wrote_ok = false;
  out_deferred_erase = false;
  if (active_slots_.load(std::memory_order_acquire) == 0U) {
    return false;
  }
  bool wake_reserve = false;
  {
    std::unique_lock<std::mutex> lock(mu_);
    const std::size_t idx = slot_hash_find_locked(object_id, generation);
    if (idx >= max_slots_) {
      return false;
    }
    SpillSlot& s = slots_[idx];
    if (s.state == SpillState::kCompQueued) {
      const std::uint64_t freed_bytes = s.accounted_bytes;
      out_entry = std::move(s.entry);
      out_comp_slab = std::move(s.comp_slab);
      release_slot_to_empty_locked(idx);
      if (comp_queued_count_ > 0U) {
        --comp_queued_count_;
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
      // kDone or kFailed: reap immediately with 0 wait.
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

void NvmeSpiller::comp_worker_loop() noexcept {
  for (;;) {
    std::size_t chosen = kMaxSlots;
    const void* src_ptr = nullptr;
    std::uint64_t logical_bytes = 0U;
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
      SpillSlot& slot = slots_[chosen];
      slot.state = SpillState::kCompressing;
      clear_bitmap_bit(comp_queued_bitmap_, chosen);
      if (comp_queued_count_ > 0U) {
        --comp_queued_count_;
      }
      ++compressing_count_;
      src_ptr = slot.raw_src_ptr;
      logical_bytes = slot.logical_bytes;
      comp_buf = std::move(slot.comp_slab);
    }
    // mu_ strictly UNLOCKED: compress directly into unregistered comp_buf (or raw copy fallback)
    // so the registered 2 MiB hugepage slab returns to Session in ~1.5 ms with 0 session-thread copy!
    bool precomp_ok = false;
    std::uint32_t comp_bytes = 0U;
    if (!slots_[chosen].discard_requested.load(std::memory_order_acquire)) {
      if (!comp_buf.valid()) {
        (void)comp_buf.allocate(logical_bytes, /*huge_align=*/false);
      }
      if (comp_buf.valid() && src_ptr != nullptr && logical_bytes > 0U) {
        if (supervisor_ != nullptr && supervisor_->compress_enabled() &&
            supervisor_->compress_chunk_into(src_ptr, logical_bytes, comp_buf.data(),
                                             comp_buf.mapped_size(), comp_bytes)) {
          precomp_ok = true;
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
      SpillSlot& slot = slots_[chosen];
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
            // Leave on slot.entry; reap_completed_spills() recycles it on session thread.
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
        if (comp_buf.valid()) {
          slot.comp_slab = std::move(comp_buf);
          slot.comp_bytes = comp_bytes;
          slot.precomp_ready = precomp_ok;
          slot.precomp_attempted = true;
          slot.raw_src_ptr = slot.comp_slab.data();
          if (precomp_ok && comp_bytes > 0U && comp_bytes < slot.accounted_bytes) {
            const std::uint64_t saved = slot.accounted_bytes - comp_bytes;
            slot.accounted_bytes = comp_bytes;
            release_pending_bytes_locked(saved);
            release_active_bytes_locked(saved);
          }
          release_registered_bytes_locked(slot.registered_bytes);
          slot.registered_bytes = 0U;
          // Move registered {slab, device_buffer} to detached_entries_ (never runs ~DeviceBuffer here!).
          try {
            detached_entries_.push_back(std::move(slot.entry));
            detached_entry_count_.store(detached_entries_.size(), std::memory_order_release);
          } catch (...) {
            // OOM pushing vector: keep entry attached on slot until completion.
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

void NvmeSpiller::worker_loop() noexcept {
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
        if (!recent_read && last_read_ns_ != nullptr) {
          const std::uint64_t lr = last_read_ns_->load(std::memory_order_relaxed);
          if (lr != 0U) {
            const std::uint64_t now = monotonic_time_ns_coarse();
            if (now >= lr) {
              const std::uint64_t dt = now - lr;
              if (dt < UINT64_C(5000000)) {
                recent_read = true;
                transient_recent_read = true;
              } else if (dt < UINT64_C(50000000)) {
                transient_recent_read = true;
              }
            }
          }
        }
        const bool demand_read_waiter =
            (demand_read_waiter_ != nullptr &&
             demand_read_waiter_->load(std::memory_order_acquire) > 0U);
        const bool spill_waiter =
            (spill_waiter_active_.load(std::memory_order_acquire) > 0U);
        const bool large_spill_queue = allow_read_deferral_;
        const std::uint64_t defer_p0_bytes_thr = max_queued_spill_bytes_ / UINT64_C(2);
        const std::uint64_t defer_p1_bytes_thr =
            (max_queued_spill_bytes_ * UINT64_C(3)) / UINT64_C(4);
        const std::uint64_t defer_p2_bytes_thr =
            (max_queued_spill_bytes_ * UINT64_C(7)) / UINT64_C(8);
        const std::uint64_t crit_bytes_thr =
            large_spill_queue
                ? ((max_queued_spill_bytes_ * UINT64_C(3)) / UINT64_C(4))
                : std::min<std::uint64_t>(max_queued_spill_bytes_ / UINT64_C(2),
                                          UINT64_C(512) * UINT64_C(1024) * UINT64_C(1024));
        const std::size_t crit_slots_thr =
            large_spill_queue
                ? ((max_slots_ * std::size_t{3U}) / std::size_t{4U})
                : std::min<std::size_t>(max_slots_ / std::size_t{2U}, std::size_t{32U});
        std::array<std::size_t, 3U> best_idx{kMaxSlots, kMaxSlots, kMaxSlots};
        std::array<std::uint64_t, 3U> best_seq{
            std::numeric_limits<std::uint64_t>::max(),
            std::numeric_limits<std::uint64_t>::max(),
            std::numeric_limits<std::uint64_t>::max(),
        };
        for (std::size_t w = 0U; w < kBitmapWords; ++w) {
          std::uint64_t bits = queued_bitmap_[w];
          while (bits != 0U) {
            const std::size_t idx = (w << 6U) + static_cast<std::size_t>(__builtin_ctzll(bits));
            bits &= (bits - 1U);
            const std::uint8_t p = (slots_[idx].spill_prio <= 2U) ? slots_[idx].spill_prio : 1U;
            const std::uint64_t seq = slots_[idx].enqueue_seq;
            if (seq < best_seq[p]) {
              best_seq[p] = seq;
              best_idx[p] = idx;
            }
          }
        }
        const bool defer_p0 =
            large_spill_queue && !spill_waiter && (prefetch_reading || recent_read) &&
            pending_bytes < defer_p0_bytes_thr && pending_total < crit_slots_thr;
        const bool defer_p1 =
            large_spill_queue && !spill_waiter && (prefetch_reading || recent_read) &&
            pending_bytes < defer_p1_bytes_thr && pending_total < crit_slots_thr;
        const bool defer_p2 =
            large_spill_queue && !spill_waiter && transient_recent_read &&
            pending_bytes < defer_p2_bytes_thr && pending_total < crit_slots_thr;
        std::size_t candidate = kMaxSlots;
        if (best_idx[0] < max_slots_ && !defer_p0) {
          candidate = best_idx[0];
        } else if (best_idx[1] < max_slots_ && !defer_p1) {
          candidate = best_idx[1];
        } else if (best_idx[2] < max_slots_ && !defer_p2) {
          candidate = best_idx[2];
        }
        const bool critical_write_backlog =
            (pending_bytes >= crit_bytes_thr) || (pending_total >= crit_slots_thr);
        std::size_t allowed_writers = max_active_writers_;
        if (candidate >= max_slots_) {
          // Only transient freshly-produced slabs are queued while reads are active and
          // spill buffer is < 87.5% full: keep them in RAM for 0-I/O cancel on reclaim!
          allowed_writers = 0U;
        } else if (demand_read_waiter) {
          allowed_writers = std::min<std::size_t>(
              allowed_writers, critical_write_backlog ? std::size_t{3U} : std::size_t{1U});
        } else if (spill_waiter || critical_write_backlog) {
          // Under spill_waiter or critical backlog with no demand-read waiter, unleash all
          // max_active_writers_ (up to 6 write lanes matching MF_KVSTORE_WRITE_LANES).
        } else if (prefetch_reading) {
          const std::size_t read_active_cap =
              high_write_backlog ? std::size_t{3U} : std::size_t{2U};
          allowed_writers = std::min<std::size_t>(allowed_writers, read_active_cap);
        } else if (recent_read) {
          const std::size_t recent_cap =
              (pending_bytes >= UINT64_C(384) * UINT64_C(1024) * UINT64_C(1024))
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
        const bool needs_inline_comp =
            (candidate < max_slots_) && !slots_[candidate].precomp_ready &&
            !slots_[candidate].precomp_attempted && supervisor_ != nullptr &&
            supervisor_->compress_enabled();
        const std::size_t precomp_slack =
            (needs_inline_comp && allowed_dispatch >= std::size_t{2U} && !demand_read_waiter)
                ? kExtraPrecompWorkers
                : std::size_t{0U};
        const std::size_t effective_dispatch =
            std::min<std::size_t>(allowed_dispatch + precomp_slack, kWorkerCount);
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
      SpillSlot& slot = slots_[chosen];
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
      my_seq = next_dispatch_seq_++;
    }
    // Compress chunk 0 in FULL PARALLEL across all 6 writer threads BEFORE waiting on reserve_mu_
    // (skip when Stage-1 compressor already pre-compressed or attempted this slot, or discarded!).
    std::uint32_t precomp_bytes = slot_precomp_ready ? slot_comp_bytes : 0U;
    const void* precomp_ptr = slot_precomp_ready ? src_ptr : nullptr;
    bool precomp_attempted = slot_precomp_attempted;
    if (!slot_precomp_ready && !slot_precomp_attempted && supervisor_ != nullptr &&
        src_ptr != nullptr && logical_bytes > 0U && supervisor_->compress_enabled() &&
        !slots_[chosen].discard_requested.load(std::memory_order_acquire)) {
      const std::uint64_t precomp_len =
          std::min<std::uint64_t>(logical_bytes, NvmeTierSupervisor::kTensorChunkBytes);
      precomp_ptr = supervisor_->try_compress_chunk(src_ptr, precomp_len, precomp_bytes);
      precomp_attempted = true;
    }
    // Serialize Phase 1 LBA reservation strictly by my_seq with ZERO locks held across
    // put_tensor_ordered(): on_reserved_cb advances next_reserve_seq_ right before Phase 2 DMA!
    bool skipped_put = false;
    {
      std::unique_lock<std::mutex> rlock(reserve_mu_);
      reserve_cv_.wait(rlock, [this, my_seq, chosen]() {
        if (next_reserve_seq_ != my_seq) {
          return false;
        }
        if (slots_[chosen].discard_requested.load(std::memory_order_acquire)) {
          return true;
        }
        // Recompute DMA cap from live atomics so threads woken after demand_read_waiter
        // drops or spill_waiter activates never stall on a stale allowed_dma_writers_.
        const std::size_t act_slots = active_slots_.load(std::memory_order_acquire);
        const std::size_t done_slots = completed_slots_.load(std::memory_order_acquire);
        const std::size_t pending_slots = (act_slots > done_slots) ? (act_slots - done_slots) : 0U;
        const std::uint64_t pending_bytes = active_bytes_.load(std::memory_order_acquire);
        const bool large_spill_queue = allow_read_deferral_;
        const std::uint64_t crit_bytes_thr =
            large_spill_queue
                ? ((max_queued_spill_bytes_ * UINT64_C(3)) / UINT64_C(4))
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
            const std::uint64_t now = monotonic_time_ns_coarse();
            if (now >= lr && (now - lr) < UINT64_C(5000000)) {
              recent_read = true;
            }
          }
        }
        std::size_t dma_cap = max_active_writers_;
        if (demand_waiter) {
          dma_cap = std::min<std::size_t>(
              dma_cap, critical_backlog ? std::size_t{3U} : std::size_t{1U});
        } else if (spill_waiter || critical_backlog) {
          // Keep full wQD (up to max_active_writers_) while session is blocked on spills or
          // backlog is critical and no demand-read waiter is active.
        } else if (pf_reading) {
          dma_cap = std::min<std::size_t>(
              dma_cap, high_backlog ? std::size_t{3U} : std::size_t{2U});
        } else if (recent_read) {
          const std::size_t recent_cap =
              (pending_bytes >= UINT64_C(384) * UINT64_C(1024) * UINT64_C(1024))
                  ? std::size_t{4U}
                  : (high_backlog ? std::size_t{3U} : std::size_t{2U});
          dma_cap = std::min<std::size_t>(dma_cap, recent_cap);
        }
        dma_cap = std::max<std::size_t>(std::size_t{1U}, dma_cap);
        return dma_active_ < dma_cap;
      });
      if (slots_[chosen].discard_requested.load(std::memory_order_acquire)) {
        ++next_reserve_seq_;
        skipped_put = true;
      } else {
        ++dma_active_;
      }
    }
    if (skipped_put) {
      reserve_cv_.notify_all();
    }
    // Both mu_ and reserve_mu_ are strictly UNLOCKED across NVMe write DMA (zero lock nesting).
    bool ok = false;
    std::uint32_t stored_bytes = 0U;
    if (!skipped_put) {
      const std::uint64_t write_t0 = monotonic_time_ns();
      {
        NvmeSpillerDmaGuard dma_guard{&reserve_mu_, &reserve_cv_, &dma_active_};
        NvmeSpillerReserveGuard reserve_guard{&reserve_mu_, &reserve_cv_, &next_reserve_seq_,
                                              false};
        ok = (supervisor_ != nullptr && src_ptr != nullptr && logical_bytes > 0U) &&
             supervisor_->put_tensor_ordered(incarnation_, session_id_, obj_id, obj_gen, src_ptr,
                                             logical_bytes, &nvme_spiller_on_reserved_cb,
                                             &reserve_guard, precomp_ptr, precomp_bytes,
                                             &stored_bytes, precomp_attempted);
      }
      write_ns_.fetch_add(monotonic_time_ns() - write_t0, std::memory_order_relaxed);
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
        slots_[chosen].stored_bytes = ok ? stored_bytes : 0U;
        slots_[chosen].state = ok ? SpillState::kDone : SpillState::kFailed;
      }
      set_bitmap_bit(done_bitmap_, chosen);
      if (writing_count_ > 0U) {
        --writing_count_;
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

Session::~Session() {
  synchronize_in_flight_launches();
  flush_trace_buffer();
  // Stop/join NvmePrefetcher strictly BEFORE NvmeSpiller so any worker decompressing
  // a pinned NvmeSpiller comp_slab finishes before NvmeSpiller tears down its slots.
  shutdown_prefetcher();
  shutdown_spiller();
  if (process_registered_) {
    process_authority_->unregister_session(process_session_id_);
    process_registered_ = false;
    cached_stop_token_ = std::stop_token{};
    process_admission_.reset();
  }
#if METAFLUX_DAEMON_CDEV_BACKEND
  if (cdev_worker_ != nullptr && cdev_lifecycle_attached_) {
    (void)registry_authority_->detach_cdev_worker(*cdev_worker_);
    cdev_lifecycle_attached_ = false;
  }
  cdev_worker_.reset();
#endif
  mf_client_ring_close_v1(&completion_);
  mf_client_ring_close_v1(&submission_);
  objects_.for_each([this](std::uint64_t, std::unique_ptr<Object>& object) {
    if (object != nullptr && object->alive) {
      if (object->nvme_spilled) {
        erase_object_nvme(*object);
      }
      if (object->mapped_bytes.size() != 0U) {
        resource_authority_->release_mapping(static_cast<std::uint32_t>(credentials_.uid),
                                             object->mapped_bytes.size());
      }
    }
  });
  if (nvme_tier_enabled_ && nvme_supervisor_ != nullptr) {
    nvme_supervisor_->trim_empty_segment();
  }
#if METAFLUX_DAEMON_CDEV_BACKEND
  objects_.for_each([this](std::uint64_t, std::unique_ptr<Object>& object) {
    if (object != nullptr && object->cdev_backend_memory != 0U) {
      retire_cdev_object_memory(*object);
    }
  });
  objects_.for_each([this](std::uint64_t, std::unique_ptr<Object>& object) {
    if (object != nullptr) {
      retire_cdev_module(*object);
    }
  });
  release_cdev_payload_memory();
  destroy_cdev_backend();
  cdev_worker_session_.close();
#endif
  if (nvme_tier_enabled_) {
    std::cerr << "metafluxd: cuda-nvme-tier session=" << process_session_id_
              << " l1_hits=" << tier_stats_.l1_hits << " l2_hits=" << tier_stats_.l2_hits
              << " l3_loads=" << tier_stats_.l3_loads << " l3_spills=" << tier_stats_.l3_spills
              << " l3_clean_evicts=" << tier_stats_.l3_clean_evicts
              << " l1_promotions=" << tier_stats_.l1_promotions
              << " l2_zc_imports=" << tier_stats_.l2_zc_imports
              << " host_zc=" << tier_stats_.host_zc_registrations
              << " async_launches=" << tier_stats_.async_launches
              << " async_flushes=" << tier_stats_.async_flushes
              << " l2_pool_hits=" << tier_stats_.l2_pool_hits
              << " l2_pool_misses=" << tier_stats_.l2_pool_misses
              << " l2_pool_recycles=" << tier_stats_.l2_pool_recycles
              << " l3_prefetch_hits=" << tier_stats_.l3_prefetch_hits
              << " l3_prefetch_enqueued=" << tier_stats_.l3_prefetch_enqueued
              << " l3_prefetch_cancels=" << tier_stats_.l3_prefetch_cancels
              << " l3_prefetch_queued_evicts=" << tier_stats_.l3_prefetch_queued_evicts
              << " async_spills=" << tier_stats_.async_spills
              << " async_spill_reclaims=" << tier_stats_.async_spill_reclaims
              << " zero_sync_evicts=" << tier_stats_.zero_sync_evicts
              << " l3_load_skips=" << tier_stats_.l3_load_skips
              << " zero_elided_writes=" << tier_stats_.nvme_zero_elided_writes
              << " zero_elided_reads=" << tier_stats_.nvme_zero_elided_reads
              << " pf_slots=" << nvme_prefetch_slots_
              << " evict_wait_ns=" << (tier_stats_.evict_wait_ns + nvme_spiller_.wait_ns())
              << " prefetch_wait_ns=" << (tier_stats_.prefetch_wait_ns + nvme_prefetcher_.wait_ns())
              << " retire_wait_ns=" << tier_stats_.retire_wait_ns
              << " h2d_copy_ns=" << tier_stats_.h2d_copy_ns
              << " nvme_read_ns=" << (tier_stats_.nvme_read_ns + nvme_prefetcher_.read_ns())
              << " nvme_write_ns=" << (tier_stats_.nvme_write_ns + nvme_spiller_.write_ns())
              << '\n';
  }
  l1_resident_objects_.clear();
  l2_resident_objects_.clear();
  objects_.clear();
  l2_slab_pool_.clear();
  device_memory_bytes_ = 0U;
  mapped_memory_bytes_ = 0U;
  l1_used_bytes_ = 0U;
  l2_used_bytes_ = 0U;
  l3_used_bytes_ = 0U;
}

mf_shared_status_v1 validate_argument_block_v1(
    const std::uint8_t* bytes, std::uint64_t byte_count,
    const mf_bda_table_header_v1** out_bda_header,
    const mf_bda_table_entry_v1** out_bda_entries) noexcept {
  if (out_bda_header != nullptr) {
    *out_bda_header = nullptr;
  }
  if (out_bda_entries != nullptr) {
    *out_bda_entries = nullptr;
  }
  if (bytes == nullptr || byte_count < sizeof(mf_argument_block_header_v1) ||
      (reinterpret_cast<std::uintptr_t>(bytes) % alignof(mf_argument_block_header_v1)) != 0U) {
    return MF_SHARED_MALFORMED;
  }
  const auto* header = reinterpret_cast<const mf_argument_block_header_v1*>(bytes);
  if ((header->flags & MF_ARGUMENT_BLOCK_FLAG_BDA_TABLE_V1) == 0U) {
    return mf_client_argument_block_validate_v1(bytes, byte_count);
  }
  constexpr std::uint32_t kAllowedWithBda =
      MF_ARGUMENT_BLOCK_FLAG_LAUNCH_DIMENSIONS_XY_V1 |
      MF_ARGUMENT_BLOCK_FLAG_LAUNCH_DIMENSIONS_Z_V1 | MF_ARGUMENT_BLOCK_FLAG_BDA_TABLE_V1;
  if (header->magic != MF_SHARED_ARGUMENT_BLOCK_MAGIC ||
      header->abi_version != MF_SHARED_DEVICE_ABI_VERSION_1 ||
      header->header_size != sizeof(*header) ||
      header->entry_size != sizeof(mf_argument_entry_v1) ||
      (header->flags & ~kAllowedWithBda) != 0U || header->total_size != byte_count) {
    return MF_SHARED_MALFORMED;
  }
  const bool has_dims = (header->flags & MF_ARGUMENT_BLOCK_FLAG_LAUNCH_DIMENSIONS_XY_V1) != 0U;
  const bool has_dim_z = (header->flags & MF_ARGUMENT_BLOCK_FLAG_LAUNCH_DIMENSIONS_Z_V1) != 0U;
  if (has_dim_z && !has_dims) {
    return MF_SHARED_MALFORMED;
  }
  if (has_dim_z) {
    const std::uint64_t gx_word = header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_X_INDEX_V1];
    const std::uint64_t gy_word = header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_GRID_Y_INDEX_V1];
    const std::uint64_t bx_word = header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_X_INDEX_V1];
    const std::uint64_t by_word = header->reserved[MF_ARGUMENT_BLOCK_LAUNCH_BLOCK_Y_INDEX_V1];
    if (mf_client_unpack_dim_x_v1(gx_word) == 0U || mf_client_unpack_dim_z_v1(gx_word) == 0U ||
        gy_word == 0U || gy_word > UINT32_MAX || mf_client_unpack_dim_x_v1(bx_word) == 0U ||
        mf_client_unpack_dim_z_v1(bx_word) == 0U || by_word == 0U || by_word > UINT32_MAX) {
      return MF_SHARED_MALFORMED;
    }
  } else {
    for (std::uint32_t r = 0U; r < 4U; ++r) {
      if (!has_dims && header->reserved[r] != 0U) {
        return MF_SHARED_MALFORMED;
      }
      if (has_dims && (header->reserved[r] == 0U || header->reserved[r] > UINT32_MAX)) {
        return MF_SHARED_MALFORMED;
      }
    }
  }
  std::uint64_t base_size = 0U;
  if (mf_client_argument_block_size_v1(header->entry_count, &base_size) != MF_SHARED_SUCCESS ||
      byte_count < base_size ||
      byte_count - base_size < sizeof(mf_bda_table_header_v1)) {
    return MF_SHARED_MALFORMED;
  }
  const auto* entries =
      reinterpret_cast<const mf_argument_entry_v1*>(bytes + sizeof(mf_argument_block_header_v1));
  for (std::uint32_t i = 0U; i < header->entry_count; ++i) {
    const mf_argument_entry_v1& entry = entries[i];
    if (entry.kind == MF_ARGUMENT_KIND_U32 || entry.kind == MF_ARGUMENT_KIND_F32 ||
        entry.kind == MF_ARGUMENT_KIND_F16) {
      if (entry.flags != 0U || entry.object_id != 0U || entry.object_generation != 0U ||
          entry.value > UINT32_MAX) {
        return MF_SHARED_MALFORMED;
      }
    } else if (entry.kind == MF_ARGUMENT_KIND_U64 || entry.kind == MF_ARGUMENT_KIND_F64) {
      if (entry.flags != 0U || entry.object_id != 0U || entry.object_generation != 0U) {
        return MF_SHARED_MALFORMED;
      }
    } else if (entry.kind == MF_ARGUMENT_KIND_BUFFER) {
      if (entry.flags == 0U || (entry.flags & ~MF_ARGUMENT_BUFFER_KNOWN_FLAGS) != 0U ||
          ((entry.flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != 0U &&
           ((entry.flags & MF_ARGUMENT_BUFFER_WRITE) == 0U ||
            (entry.flags & MF_ARGUMENT_BUFFER_READ) != 0U || entry.value != 0U)) ||
          entry.object_id == 0U || entry.object_generation == 0U ||
          (entry.value % sizeof(std::uint16_t)) != 0U) {
        return MF_SHARED_MALFORMED;
      }
    } else {
      return MF_SHARED_MALFORMED;
    }
  }
  const auto* bda_hdr = reinterpret_cast<const mf_bda_table_header_v1*>(bytes + base_size);
  if (bda_hdr->magic != MF_SHARED_BDA_TABLE_MAGIC_V1 ||
      bda_hdr->abi_version != MF_SHARED_DEVICE_ABI_VERSION_1 ||
      bda_hdr->entry_size != sizeof(mf_bda_table_entry_v1) || bda_hdr->entry_count == 0U ||
      bda_hdr->reserved[0] != 0U || bda_hdr->reserved[1] != 0U) {
    return MF_SHARED_MALFORMED;
  }
  const std::uint64_t bda_hdr_end = base_size + sizeof(mf_bda_table_header_v1);
  if (bda_hdr->entry_count >
          (std::numeric_limits<std::uint64_t>::max() - bda_hdr_end) /
              sizeof(mf_bda_table_entry_v1)) {
    return MF_SHARED_MALFORMED;
  }
  const std::uint64_t expected_total =
      bda_hdr_end +
      static_cast<std::uint64_t>(bda_hdr->entry_count) * sizeof(mf_bda_table_entry_v1);
  if (expected_total != byte_count) {
    return MF_SHARED_MALFORMED;
  }
  const auto* bda_entries = reinterpret_cast<const mf_bda_table_entry_v1*>(bytes + bda_hdr_end);
  for (std::uint32_t i = 0U; i < bda_hdr->entry_count; ++i) {
    const mf_bda_table_entry_v1& bda = bda_entries[i];
    if (bda.table_arg_index >= header->entry_count ||
        entries[bda.table_arg_index].kind != MF_ARGUMENT_KIND_BUFFER ||
        (entries[bda.table_arg_index].flags & MF_ARGUMENT_BUFFER_DISCARD_V1) != 0U ||
        (bda.table_byte_off % sizeof(std::uint32_t)) != 0U ||
        bda.table_byte_off > UINT32_MAX - 8U || bda.object_id == 0U ||
        bda.object_generation == 0U || bda.access_flags == 0U ||
        (bda.access_flags & ~MF_BDA_TABLE_ACCESS_KNOWN_FLAGS_V1) != 0U || bda.reserved != 0U) {
      return MF_SHARED_MALFORMED;
    }
    if ((bda.access_flags & MF_BDA_TABLE_ACCESS_DISCARD_V1) != 0U &&
        ((bda.access_flags & MF_BDA_TABLE_ACCESS_WRITE_V1) == 0U ||
         (bda.access_flags & MF_BDA_TABLE_ACCESS_READ_V1) != 0U || bda.byte_off != 0U)) {
      return MF_SHARED_MALFORMED;
    }
    if (bda.byte_len == 0U ||
        bda.byte_off > std::numeric_limits<std::uint64_t>::max() - bda.byte_len) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
  }
  if (out_bda_header != nullptr) {
    *out_bda_header = bda_hdr;
  }
  if (out_bda_entries != nullptr) {
    *out_bda_entries = bda_entries;
  }
  return MF_SHARED_SUCCESS;
}

void Session::unpin_launch_objects(const SmallPinIds& ids) noexcept {
  ids.for_each([](Object* obj) noexcept {
    if (obj != nullptr && obj->tier_pin_count > 0U) {
      --obj->tier_pin_count;
    }
  });
}

void Session::flush_gpu_batch_if_dirty() noexcept {
  if (gpu_batch_dirty_) {
    (void)runtime_session_.flush();
    gpu_batch_dirty_ = false;
    pump_retire_skip_ = 0U;
    for (auto& launch : in_flight_launches_) {
      launch.flushed = true;
    }
    ++tier_stats_.async_flushes;
    ++burst_flushes_since_idle_;
  }
  pending_l2_flush_ = false;
  unflushed_l2_pinned_bytes_ = 0U;
  unflushed_l2_launches_ = 0U;
  unflushed_bda_launches_ = 0U;
  unflushed_async_launches_ = 0U;
}

void Session::flush_gpu_before_nvme_wait(void* ctx) noexcept {
  if (ctx != nullptr) {
    static_cast<Session*>(ctx)->flush_gpu_batch_if_dirty();
  }
}

mf_shared_status_v1 Session::retire_completed_gpu_launches(bool wait_all) noexcept {
  if (pending_completion_.has_value()) {
    const mf_shared_status_v1 st =
        mf_client_ring_try_submit_v1(&completion_, &*pending_completion_);
    if (st == MF_SHARED_SUCCESS) {
      pending_completion_.reset();
      if (terminate_after_response_) {
        return MF_SHARED_STALE_HANDLE;
      }
    } else {
      return st;
    }
  }
  if (in_flight_launches_.empty()) {
    return MF_SHARED_SUCCESS;
  }
  if (!wait_all && in_flight_launches_.front().async_ticket != 0U &&
      !in_flight_launches_.front().flushed) {
    return MF_SHARED_SUCCESS;
  }
  if (wait_all) {
    flush_gpu_batch_if_dirty();
    // Single newest-ticket wait fast path: waiting once on the newest FIFO GPU ticket
    // retires all N in-flight launches in 1 Vulkan fence wait and <= 2 HPET clock reads
    // instead of N fence waits + 2N HPET stalls. On timeout/error, fall through to the
    // front-to-back loop for exact per-launch error attribution and partial retirement.
    std::size_t newest_gpu_idx = in_flight_launches_.size();
    for (std::size_t i = in_flight_launches_.size(); i > 0U; --i) {
      if (in_flight_launches_[i - 1U].async_ticket != 0U) {
        newest_gpu_idx = i - 1U;
        break;
      }
    }
    if (newest_gpu_idx < in_flight_launches_.size()) {
      const std::uint64_t newest_ticket = in_flight_launches_[newest_gpu_idx].async_ticket;
      const std::uint64_t rt0 = nvme_tier_enabled_ ? monotonic_time_ns() : UINT64_C(0);
      const mf_shared_status_v1 wst =
          runtime_session_.wait_launch(newest_ticket, kGpuLaunchWaitTimeoutNs);
      if (nvme_tier_enabled_) {
        tier_stats_.retire_wait_ns += monotonic_time_ns() - rt0;
      }
      if (wst == MF_SHARED_SUCCESS) {
        for (std::size_t i = 0U; i <= newest_gpu_idx; ++i) {
          in_flight_launches_[i].async_ticket = 0U;
        }
      }
    }
  } else {
    // Non-blocking batch poll fast path: when >= 4 flushed GPU launches are pending,
    // probe the newest flushed ticket once so an already-finished batch retires in 1 query.
    std::size_t flushed_gpu_count = 0U;
    std::size_t last_flushed_gpu_idx = in_flight_launches_.size();
    for (std::size_t i = 0U; i < in_flight_launches_.size(); ++i) {
      const auto& entry = in_flight_launches_[i];
      if (entry.async_ticket == 0U) {
        continue;
      }
      if (!entry.flushed) {
        break;
      }
      ++flushed_gpu_count;
      last_flushed_gpu_idx = i;
    }
    if (flushed_gpu_count >= 4U && last_flushed_gpu_idx < in_flight_launches_.size()) {
      bool all_done = false;
      const mf_shared_status_v1 pst = runtime_session_.poll_launch(
          in_flight_launches_[last_flushed_gpu_idx].async_ticket, all_done);
      if (pst == MF_SHARED_SUCCESS && all_done) {
        for (std::size_t i = 0U; i <= last_flushed_gpu_idx; ++i) {
          in_flight_launches_[i].async_ticket = 0U;
        }
      }
    }
  }
  std::uint64_t retired_count = 0U;
  std::uint64_t min_start_ns = UINT64_MAX;
  std::uint64_t mem_min_start_ns = UINT64_MAX;
  bool any_mem_active = false;
  std::uint64_t batch_now_ns = 0U;
  bool batch_admitted = true;
  bool have_batch_meta = false;
  constexpr std::uint32_t kCompBatchMax = 64U;
  std::array<mf_ring_descriptor_v1, kCompBatchMax> comp_batch;
  std::uint32_t comp_batch_count = 0U;
  auto flush_work_batch = [&]() noexcept {
    if (retired_count > 0U) {
      const std::uint64_t end_ns =
          batch_now_ns >= min_start_ns ? batch_now_ns : min_start_ns;
      (void)registry_authority_->record_work_batch(
          retired_count, min_start_ns,
          (any_mem_active && end_ns < mem_min_start_ns) ? mem_min_start_ns : end_ns,
          mem_min_start_ns, any_mem_active);
      retired_count = 0U;
      min_start_ns = UINT64_MAX;
      mem_min_start_ns = UINT64_MAX;
      any_mem_active = false;
    }
  };
  auto flush_comp_batch = [&]() noexcept -> mf_shared_status_v1 {
    if (comp_batch_count == 0U) {
      return MF_SHARED_SUCCESS;
    }
    const std::uint32_t n = comp_batch_count;
    comp_batch_count = 0U;
    const mf_shared_status_v1 bsub =
        mf_client_ring_try_submit_batch_v1(&completion_, comp_batch.data(), n);
    if (__builtin_expect(bsub == MF_SHARED_SUCCESS, 1)) {
      return MF_SHARED_SUCCESS;
    }
    if (bsub != MF_SHARED_WOULD_BLOCK) {
      return bsub;
    }
    for (std::uint32_t i = 0U; i < n; ++i) {
      const mf_shared_status_v1 sub = mf_client_ring_try_submit_v1(&completion_, &comp_batch[i]);
      if (sub == MF_SHARED_SUCCESS) {
        continue;
      }
      if (sub == MF_SHARED_WOULD_BLOCK) {
        pending_completion_ = comp_batch[i];
        for (std::uint32_t j = n; j > i + 1U; --j) {
          in_flight_launches_.push_front(PendingGpuLaunch{
              .completion = comp_batch[j - 1U],
              .async_ticket = 0U,
              .work_start_ns = 0U,
              .memory_active = false,
              .flushed = true,
              .writes_host_memory = false,
              .pinned_ids = {},
          });
        }
        return MF_SHARED_WOULD_BLOCK;
      }
      return sub;
    }
    return MF_SHARED_SUCCESS;
  };
  std::uint64_t last_done_ticket = 0U;
  while (!in_flight_launches_.empty()) {
    auto& front = in_flight_launches_.front();
    if (front.async_ticket != 0U) {
      if (wait_all) {
        const std::uint64_t rt0 = nvme_tier_enabled_ ? monotonic_time_ns() : UINT64_C(0);
        const mf_shared_status_v1 wst =
            runtime_session_.wait_launch(front.async_ticket, kGpuLaunchWaitTimeoutNs);
        if (nvme_tier_enabled_) {
          tier_stats_.retire_wait_ns += monotonic_time_ns() - rt0;
        }
        batch_now_ns = monotonic_time_ns_coarse();
        batch_admitted = process_admitted();
        have_batch_meta = true;
        if (wst == MF_SHARED_TIMEOUT) {
          flush_work_batch();
          const mf_shared_status_v1 fb_st = flush_comp_batch();
          return fb_st == MF_SHARED_SUCCESS ? MF_SHARED_RETRY : fb_st;
        }
        if (wst != MF_SHARED_SUCCESS) {
          front.completion.arguments[0] = static_cast<std::uint32_t>(wst);
        }
        front.async_ticket = 0U;
      } else {
        if (!front.flushed) {
          break;
        }
        if (last_done_ticket != 0U && front.async_ticket == last_done_ticket) {
          front.async_ticket = 0U;
        } else {
          bool done = false;
          const mf_shared_status_v1 pst = runtime_session_.poll_launch(front.async_ticket, done);
          if (pst != MF_SHARED_SUCCESS) {
            front.completion.arguments[0] = static_cast<std::uint32_t>(pst);
            front.async_ticket = 0U;
          } else if (!done) {
            break;
          } else {
            last_done_ticket = front.async_ticket;
            front.async_ticket = 0U;
          }
        }
      }
    }
    if (!have_batch_meta) {
      batch_now_ns = monotonic_time_ns_coarse();
      batch_admitted = process_admitted();
      have_batch_meta = true;
    }
    unpin_launch_objects(front.pinned_ids);
    recycle_pinned_ids(front.pinned_ids);
    if (front.work_start_ns != 0U) {
      ++retired_count;
      if (front.work_start_ns < min_start_ns) {
        min_start_ns = front.work_start_ns;
      }
      if (front.memory_active) {
        any_mem_active = true;
        if (front.work_start_ns < mem_min_start_ns) {
          mem_min_start_ns = front.work_start_ns;
        }
      }
    }
    if (__builtin_expect(!batch_admitted, 0)) {
      front.completion.arguments[0] = static_cast<std::uint32_t>(MF_SHARED_STALE_HANDLE);
      terminate_after_response_ = true;
    }
    comp_batch[comp_batch_count++] = front.completion;
    in_flight_launches_.pop_front();
    if (__builtin_expect(terminate_after_response_, 0)) {
      flush_work_batch();
      const mf_shared_status_v1 fb_st = flush_comp_batch();
      return fb_st == MF_SHARED_SUCCESS ? MF_SHARED_STALE_HANDLE : fb_st;
    }
    if (comp_batch_count == kCompBatchMax) {
      const mf_shared_status_v1 fb_st = flush_comp_batch();
      if (fb_st != MF_SHARED_SUCCESS) {
        flush_work_batch();
        return fb_st;
      }
    }
  }
  flush_work_batch();
  const mf_shared_status_v1 final_sub = flush_comp_batch();
  if (final_sub != MF_SHARED_SUCCESS) {
    return final_sub;
  }
  if (in_flight_launches_.empty() && !gpu_batch_dirty_) {
    burst_flushes_since_idle_ = 0U;
  }
  return MF_SHARED_SUCCESS;
}

bool Session::retire_oldest_in_flight_launch() noexcept {
  if (pending_completion_.has_value()) {
    const mf_shared_status_v1 st =
        mf_client_ring_try_submit_v1(&completion_, &*pending_completion_);
    if (st == MF_SHARED_SUCCESS) {
      pending_completion_.reset();
    }
  }
  if (in_flight_launches_.empty()) {
    return false;
  }
  if (!pending_completion_.has_value()) {
    bool retired_any = false;
    while (!in_flight_launches_.empty()) {
      auto& front = in_flight_launches_.front();
      const bool had_gpu_work = (front.async_ticket != 0U || !front.pinned_ids.empty());
      if (front.async_ticket != 0U) {
        if (!front.flushed) {
          flush_gpu_batch_if_dirty();
        }
        const std::uint64_t rt0 = nvme_tier_enabled_ ? monotonic_time_ns() : UINT64_C(0);
        const mf_shared_status_v1 wst =
            runtime_session_.wait_launch(front.async_ticket, kGpuLaunchWaitTimeoutNs);
        if (nvme_tier_enabled_) {
          tier_stats_.retire_wait_ns += monotonic_time_ns() - rt0;
        }
        if (wst == MF_SHARED_TIMEOUT) {
          return retired_any;
        }
        if (wst != MF_SHARED_SUCCESS) {
          front.completion.arguments[0] = static_cast<std::uint32_t>(wst);
        }
        front.async_ticket = 0U;
      }
      unpin_launch_objects(front.pinned_ids);
      recycle_pinned_ids(front.pinned_ids);
      const std::uint64_t now_ns = monotonic_time_ns_coarse();
      (void)registry_authority_->record_work(
          front.work_start_ns, now_ns >= front.work_start_ns ? now_ns : front.work_start_ns,
          front.memory_active);
      if (!process_admitted()) {
        front.completion.arguments[0] = static_cast<std::uint32_t>(MF_SHARED_STALE_HANDLE);
        terminate_after_response_ = true;
      }
      const mf_ring_descriptor_v1 comp = front.completion;
      in_flight_launches_.pop_front();
      retired_any = true;
      const mf_shared_status_v1 sub = mf_client_ring_try_submit_v1(&completion_, &comp);
      if (sub == MF_SHARED_WOULD_BLOCK) {
        pending_completion_ = comp;
        return true;
      }
      if (had_gpu_work) {
        if (in_flight_launches_.empty() && !gpu_batch_dirty_) {
          burst_flushes_since_idle_ = 0U;
        }
        return true;
      }
    }
    if (in_flight_launches_.empty() && !gpu_batch_dirty_) {
      burst_flushes_since_idle_ = 0U;
    }
    return retired_any;
  }
  for (auto& entry : in_flight_launches_) {
    if (entry.async_ticket != 0U || !entry.pinned_ids.empty()) {
      if (entry.async_ticket != 0U) {
        if (!entry.flushed) {
          flush_gpu_batch_if_dirty();
        }
        const std::uint64_t rt0 = nvme_tier_enabled_ ? monotonic_time_ns() : UINT64_C(0);
        const mf_shared_status_v1 wst =
            runtime_session_.wait_launch(entry.async_ticket, kGpuLaunchWaitTimeoutNs);
        if (nvme_tier_enabled_) {
          tier_stats_.retire_wait_ns += monotonic_time_ns() - rt0;
        }
        if (wst == MF_SHARED_TIMEOUT) {
          return false;
        }
        if (wst != MF_SHARED_SUCCESS) {
          entry.completion.arguments[0] = static_cast<std::uint32_t>(wst);
        }
        entry.async_ticket = 0U;
      }
      unpin_launch_objects(entry.pinned_ids);
      entry.pinned_ids.clear();
      return true;
    }
  }
  return false;
}

void Session::synchronize_in_flight_launches() noexcept {
  if (in_flight_launches_.empty() && !gpu_batch_dirty_) {
    return;
  }
  flush_gpu_batch_if_dirty();
  std::size_t newest_gpu_idx = in_flight_launches_.size();
  for (std::size_t i = in_flight_launches_.size(); i > 0U; --i) {
    if (in_flight_launches_[i - 1U].async_ticket != 0U) {
      newest_gpu_idx = i - 1U;
      break;
    }
  }
  if (newest_gpu_idx < in_flight_launches_.size()) {
    const std::uint64_t newest_ticket = in_flight_launches_[newest_gpu_idx].async_ticket;
    if (runtime_session_.wait_launch(newest_ticket, kGpuLaunchWaitTimeoutNs) ==
        MF_SHARED_SUCCESS) {
      for (std::size_t i = 0U; i <= newest_gpu_idx; ++i) {
        in_flight_launches_[i].async_ticket = 0U;
      }
    }
  }
  for (auto& entry : in_flight_launches_) {
    if (entry.async_ticket != 0U) {
      const mf_shared_status_v1 wst =
          runtime_session_.wait_launch(entry.async_ticket, kGpuLaunchWaitTimeoutNs);
      if (wst == MF_SHARED_TIMEOUT) {
        // Leave this and all subsequent FIFO entries pinned/in-flight while the
        // GPU event is still running.
        break;
      }
      if (wst != MF_SHARED_SUCCESS) {
        entry.completion.arguments[0] = static_cast<std::uint32_t>(wst);
      }
      entry.async_ticket = 0U;
    }
    if (!entry.pinned_ids.empty()) {
      unpin_launch_objects(entry.pinned_ids);
      entry.pinned_ids.clear();
    }
  }
  (void)retire_completed_gpu_launches(false);
}

void Session::erase_object_nvme(Object& object) noexcept {
  if (!object.nvme_spilled || nvme_supervisor_ == nullptr) {
    object.nvme_zero_backed = false;
    object.nvme_lazy_alloc = false;
    return;
  }
  if (!object.nvme_zero_backed) {
    nvme_supervisor_->erase_tensor(view_id_.daemon_incarnation, process_session_id_, object.id,
                                   static_cast<std::uint32_t>(object.generation),
                                   object.logical_byte_size);
  }
  object.nvme_spilled = false;
  object.nvme_dirty = false;
  object.nvme_zero_backed = false;
  object.nvme_lazy_alloc = false;
  object.nvme_stored_bytes = 0U;
}

void Session::account_tier_release(const Object& object) noexcept {
  const std::uint64_t sz = object.logical_byte_size;
  if (sz == 0U) {
    return;
  }
  if (object.memory_tier == MemoryTier::kL1Gpu) {
    l1_used_bytes_ = (l1_used_bytes_ >= sz) ? (l1_used_bytes_ - sz) : 0U;
  } else if (object.memory_tier == MemoryTier::kL2ZeroCopy) {
    l2_used_bytes_ = (l2_used_bytes_ >= sz) ? (l2_used_bytes_ - sz) : 0U;
  } else if (object.memory_tier == MemoryTier::kL3Nvme) {
    l3_used_bytes_ = (l3_used_bytes_ >= sz) ? (l3_used_bytes_ - sz) : 0U;
  }
}

void Session::track_l1_enter(Object* obj) noexcept {
  bump_objects_mutation_epoch();
  if (obj == nullptr) {
    return;
  }
  for (Object* existing : l1_resident_objects_) {
    if (existing == obj) {
      return;
    }
  }
  try {
    l1_resident_objects_.push_back(obj);
  } catch (...) {
  }
}

void Session::track_l1_exit(Object* obj) noexcept {
  bump_objects_mutation_epoch();
  for (std::size_t i = 0U; i < l1_resident_objects_.size(); ++i) {
    if (l1_resident_objects_[i] == obj) {
      l1_resident_objects_[i] = l1_resident_objects_.back();
      l1_resident_objects_.pop_back();
      return;
    }
  }
}

void Session::track_l2_enter(Object* obj) noexcept {
  bump_objects_mutation_epoch();
  if (obj == nullptr) {
    return;
  }
  for (Object* existing : l2_resident_objects_) {
    if (existing == obj) {
      return;
    }
  }
  try {
    l2_resident_objects_.push_back(obj);
  } catch (...) {
  }
}

void Session::track_l2_exit(Object* obj) noexcept {
  bump_objects_mutation_epoch();
  for (std::size_t i = 0U; i < l2_resident_objects_.size(); ++i) {
    if (l2_resident_objects_[i] == obj) {
      l2_resident_objects_[i] = l2_resident_objects_.back();
      l2_resident_objects_.pop_back();
      return;
    }
  }
}

bool Session::register_l2_slab(AnonymousHostSlab& slab,
                               runtime::DeviceBuffer& out_buf) noexcept {
  if (!slab.valid()) {
    return false;
  }
  out_buf = runtime_session_.register_host_buffer(slab.data(), slab.mapped_size());
  if (out_buf.valid()) {
    ++tier_stats_.l2_zc_imports;
    return true;
  }
  return false;
}

bool Session::ensure_l2_gpu_registered(Object& obj) noexcept {
  if (obj.memory_tier != MemoryTier::kL2ZeroCopy || !obj.l2_host_slab.valid()) {
    return false;
  }
  if (obj.device_buffer.valid() && obj.device_buffer.device_address() != 0U) {
    return true;
  }
  constexpr std::uint64_t kHugeSlabMinBytes = UINT64_C(2) * UINT64_C(1024) * UINT64_C(1024);
  constexpr std::uint64_t kHugeL2MinBudget = UINT64_C(64) * UINT64_C(1024) * UINT64_C(1024);
  const bool want_huge_reg = (nvme_policy_.l2_budget_bytes >= kHugeL2MinBudget) &&
                             (obj.l2_host_slab.mapped_size() >= kHugeSlabMinBytes);
  // Never move/recycle obj.l2_host_slab while NvmeSpiller holds a borrowed raw pointer to it;
  // fall through to in-place register_l2_slab() instead so background compression stays safe.
  if (want_huge_reg && !obj.l2_host_slab.is_huge_aligned() && !obj.nvme_spill_in_flight) {
    L2SlabPool::Entry reg_entry;
    if (acquire_l2_entry(obj.logical_byte_size, reg_entry, /*prefer_registered=*/true,
                         /*register_now=*/true) &&
        reg_entry.device_buffer.valid() && reg_entry.slab.valid()) {
      peer_copy_pool_.copy_local(reg_entry.slab.data(), obj.l2_host_slab.data(),
                                 static_cast<std::size_t>(obj.logical_byte_size), std::size_t{1U});
      L2SlabPool::Entry old_unreg;
      old_unreg.slab = std::move(obj.l2_host_slab);
      old_unreg.device_buffer = std::move(obj.device_buffer);
      recycle_l2_entry(std::move(old_unreg));
      obj.l2_host_slab = std::move(reg_entry.slab);
      obj.device_buffer = std::move(reg_entry.device_buffer);
      bump_objects_mutation_epoch();
      return true;
    }
  }
  if (register_l2_slab(obj.l2_host_slab, obj.device_buffer)) {
    bump_objects_mutation_epoch();
    return true;
  }
  return false;
}

bool Session::enqueue_dirty_l2_spill(Object& victim, std::uint64_t sz) noexcept {
  const std::uint32_t gen = static_cast<std::uint32_t>(victim.generation);
  const bool detach_registered =
      victim.device_buffer.valid() && victim.l2_host_slab.valid() &&
      nvme_policy_.l2_budget_bytes >= UINT64_C(64) * UINT64_C(1024) * UINT64_C(1024) &&
      sz <= NvmeTierSupervisor::kTensorChunkBytes;
  L2SlabPool::Entry prealloc_comp;
  if (detach_registered) {
    // Pull an already-faulted unregistered slab from L2SlabPool::unreg_buckets_ (zero page
    // faults!) so Stage-1 compression reuses the exact same slab pool as cold H2D/L3 loads.
    const std::uint64_t aligned = (sz + UINT64_C(4095)) & ~UINT64_C(4095);
    if (l2_slab_pool_.acquire(aligned, prealloc_comp, /*prefer_registered=*/false,
                              /*allow_unreg_fallback=*/true)) {
      ++tier_stats_.l2_pool_hits;
    }
  }
  L2SlabPool::Entry spill_entry;
  spill_entry.slab = std::move(victim.l2_host_slab);
  spill_entry.device_buffer = std::move(victim.device_buffer);
  const std::uint8_t spill_prio =
      victim.nvme_gpu_transient
          ? UINT8_C(2)
          : ((victim.nvme_in_place_updated && !victim.nvme_seen_readonly_gpu) ? UINT8_C(0)
                                                                              : UINT8_C(1));
  if (nvme_spiller_.enqueue(victim.id, gen, sz, spill_entry,
                            /*keep_device_buffer=*/detach_registered || can_keep_spill_registered(),
                            /*detach_after_compress=*/detach_registered,
                            prealloc_comp.slab.valid() ? &prealloc_comp.slab : nullptr,
                            spill_prio)) {
    if (prealloc_comp.slab.valid()) {
      recycle_l2_entry(std::move(prealloc_comp));
    }
    spill_entry.device_buffer.reset();
    return true;
  }
  if (prealloc_comp.slab.valid()) {
    recycle_l2_entry(std::move(prealloc_comp));
  }
  victim.l2_host_slab = std::move(spill_entry.slab);
  victim.device_buffer = std::move(spill_entry.device_buffer);
  return false;
}

std::uint64_t Session::live_l2_registered_bytes() const noexcept {
  std::uint64_t total = l2_slab_pool_.registered_bytes() + nvme_spiller_.registered_bytes() +
                        nvme_prefetcher_.registered_bytes();
  for (const Object* obj : l2_resident_objects_) {
    if (obj != nullptr && obj->alive && obj->device_buffer.valid() && obj->l2_host_slab.valid()) {
      total += obj->l2_host_slab.mapped_size();
    }
  }
  return total;
}

bool Session::acquire_l2_entry(std::uint64_t logical_bytes, L2SlabPool::Entry& out,
                               bool prefer_registered, bool register_now) noexcept {
  out.reset();
  reap_completed_spills();
  if (logical_bytes == 0U ||
      logical_bytes > std::numeric_limits<std::uint64_t>::max() - UINT64_C(4095)) {
    return false;
  }
  const std::uint64_t aligned = (logical_bytes + UINT64_C(4095)) & ~UINT64_C(4095);
  constexpr std::uint64_t kHugeSlabMinBytes = UINT64_C(2) * UINT64_C(1024) * UINT64_C(1024);
  constexpr std::uint64_t kHugeL2MinBudget = UINT64_C(64) * UINT64_C(1024) * UINT64_C(1024);
  const bool want_huge_reg = prefer_registered &&
                             (nvme_policy_.l2_budget_bytes >= kHugeL2MinBudget) &&
                             (aligned >= kHugeSlabMinBytes);
  const std::uint64_t max_huge_bytes = std::clamp<std::uint64_t>(
      nvme_policy_.l2_budget_bytes + UINT64_C(128) * UINT64_C(1024) * UINT64_C(1024),
      UINT64_C(64) * UINT64_C(1024) * UINT64_C(1024),
      UINT64_C(384) * UINT64_C(1024) * UINT64_C(1024));
  if (l2_slab_pool_.acquire(aligned, out, prefer_registered,
                            /*allow_unreg_fallback=*/!want_huge_reg)) {
    ++tier_stats_.l2_pool_hits;
    if (register_now && !out.device_buffer.valid()) {
      (void)register_l2_slab(out.slab, out.device_buffer);
    }
    return true;
  }
  if (want_huge_reg && live_l2_registered_bytes() + aligned > max_huge_bytes &&
      nvme_spiller_.comp_in_flight_count() > 0U) {
    // Hard-cap total live 2 MiB-hugepage USERPTR slabs at max_huge_bytes by waiting ~1 ms
    // for a Stage-1 compressor to release a persistent registered hugepage slab.
    while (live_l2_registered_bytes() + aligned > max_huge_bytes &&
           (nvme_spiller_.comp_in_flight_count() > 0U ||
            nvme_spiller_.detached_entry_count() > 0U)) {
      L2SlabPool::Entry detached;
      if (!nvme_spiller_.wait_one_detached_entry(detached)) {
        break;
      }
      if (detached.slab.valid() && detached.slab.mapped_size() == aligned) {
        out = std::move(detached);
        ++tier_stats_.l2_pool_hits;
        if (register_now && !out.device_buffer.valid()) {
          (void)register_l2_slab(out.slab, out.device_buffer);
        }
        return true;
      }
      recycle_l2_entry(std::move(detached));
      if (l2_slab_pool_.acquire(aligned, out, true, /*allow_unreg_fallback=*/false)) {
        ++tier_stats_.l2_pool_hits;
        if (register_now && !out.device_buffer.valid()) {
          (void)register_l2_slab(out.slab, out.device_buffer);
        }
        return true;
      }
    }
  }
  ++tier_stats_.l2_pool_misses;
  const bool alloc_huge = want_huge_reg && (live_l2_registered_bytes() + aligned <= max_huge_bytes);
  if (!out.slab.allocate(logical_bytes, alloc_huge)) {
    return false;
  }
  if (register_now) {
    (void)register_l2_slab(out.slab, out.device_buffer);
  }
  return true;
}

void Session::recycle_l2_entry(L2SlabPool::Entry&& entry) noexcept {
  if (!entry.slab.valid()) {
    return;
  }
  if (l2_slab_pool_.recycle(std::move(entry))) {
    ++tier_stats_.l2_pool_recycles;
  }
}

void Session::update_l3_stride_detector(Object& cur_obj, std::uint32_t cur_slot_idx,
                                        bool for_write, std::uint8_t arg_slot,
                                        bool multi_tensor_launch, std::int64_t& out_stride,
                                        std::uint32_t& out_streak) noexcept {
  out_stride = 0;
  out_streak = 0U;
  const std::uint64_t tick = ++stride_clock_;

  auto record_stride_hint = [&](std::uint64_t obj_id, std::int64_t stride_val) noexcept {
    if (obj_id == 0U || stride_val == 0 || stride_val < -16 || stride_val > 16) {
      return;
    }
    if (Object* obj = find(obj_id);
        obj != nullptr && obj->alive && obj->kind == ObjectKind::kDeviceMemory &&
        obj->logical_byte_size == cur_obj.logical_byte_size) {
      obj->l3_confirmed_stride = static_cast<std::int16_t>(stride_val);
    }
  };

  // Pass 1: Exact match against an established stream (same access direction, stride,
  // and arg_slot when inside a multi-tensor launch).
  std::size_t exact_idx = kStrideStreamCount;
  std::uint64_t exact_lru = 0U;
  const std::int64_t cur_abs_hint =
      (cur_obj.l3_confirmed_stride < 0)
          ? -static_cast<std::int64_t>(cur_obj.l3_confirmed_stride)
          : static_cast<std::int64_t>(cur_obj.l3_confirmed_stride);
  for (std::size_t i = 0U; i < kStrideStreamCount; ++i) {
    const StrideStream& s = stride_streams_[i];
    if (!s.valid || s.for_write != for_write || s.stride == 0) {
      continue;
    }
    if (multi_tensor_launch && s.arg_slot != arg_slot) {
      continue;
    }
    if (cur_abs_hint != 0) {
      const std::int64_t s_abs = (s.stride < 0) ? -s.stride : s.stride;
      if (s_abs != cur_abs_hint && (s_abs != 1 || s.hint_only)) {
        continue;
      }
    }
    const std::int64_t diff =
        static_cast<std::int64_t>(cur_slot_idx) - static_cast<std::int64_t>(s.last_idx);
    if (diff == s.stride && (exact_idx == kStrideStreamCount || s.lru > exact_lru)) {
      exact_idx = i;
      exact_lru = s.lru;
    }
  }
  // Prevent a contiguous unit-stride (+1/-1) sweep from splitting into dual even/odd
  // stride-+2/-2 streams after a single L2 hit skips one element: if a more recent stream
  // on the same (for_write, arg_slot) sits 1 unit step behind cur_slot_idx in the same
  // direction, drop the stale |stride| > 1 match so Pass 2 locks onto unit stride +1/-1.
  if (exact_idx < kStrideStreamCount) {
    const std::int64_t m_stride = stride_streams_[exact_idx].stride;
    if (m_stride > 1 || m_stride < -1) {
      const std::int64_t unit_dir = (m_stride > 0) ? 1 : -1;
      for (std::size_t j = 0U; j < kStrideStreamCount; ++j) {
        if (j == exact_idx) {
          continue;
        }
        const StrideStream& recent = stride_streams_[j];
        if (!recent.valid || recent.for_write != for_write || recent.lru <= exact_lru) {
          continue;
        }
        if (multi_tensor_launch && recent.arg_slot != arg_slot) {
          continue;
        }
        const std::int64_t rdiff =
            static_cast<std::int64_t>(cur_slot_idx) - static_cast<std::int64_t>(recent.last_idx);
        if (rdiff == unit_dir) {
          stride_streams_[exact_idx].valid = false;
          exact_idx = kStrideStreamCount;
          break;
        }
      }
    }
  }
  if (exact_idx < kStrideStreamCount) {
    StrideStream& s = stride_streams_[exact_idx];
    const bool was_unconfirmed = (s.streak == 0U || s.hint_only);
    s.last_idx = cur_slot_idx;
    s.hint_only = false;
    s.lru = tick;
    if (s.streak < std::numeric_limits<std::uint32_t>::max()) {
      ++s.streak;
    }
    if (was_unconfirmed) {
      record_stride_hint(s.head_obj_id, s.stride);
    }
    record_stride_hint(s.prev_obj_id, s.stride);
    if ((s.stride == 1 || s.stride == -1) && cur_abs_hint > 1) {
      cur_obj.l3_confirmed_stride = static_cast<std::int16_t>(s.stride);
    }
    s.prev_obj_id = cur_obj.id;
    out_stride = s.stride;
    out_streak = s.streak;
    return;
  }

  // Pass 2: Pair with an unestablished (or unconfirmed-hint) stream within close distance
  // (1..4 single-tensor, 1..16 with arg_slot isolation for multi-tensor launches) so
  // interleaved multi-stream sweeps (e.g. AdamW W/dW/m/v) never hijack each other!
  // Also track the LRU slot for Pass 3 fallback allocation.
  const std::uint64_t max_pair_dist = multi_tensor_launch ? UINT64_C(16) : UINT64_C(4);
  std::size_t pair_idx = kStrideStreamCount;
  std::uint64_t pair_dist = std::numeric_limits<std::uint64_t>::max();
  std::size_t replace_idx = 0U;
  std::uint64_t oldest_lru = std::numeric_limits<std::uint64_t>::max();
  for (std::size_t i = 0U; i < kStrideStreamCount; ++i) {
    const StrideStream& s = stride_streams_[i];
    if (!s.valid) {
      if (oldest_lru != 0U) {
        oldest_lru = 0U;
        replace_idx = i;
      }
      continue;
    }
    if (s.lru < oldest_lru) {
      oldest_lru = s.lru;
      replace_idx = i;
    }
    if (s.for_write != for_write || (s.stride != 0 && !s.hint_only)) {
      continue;
    }
    if (multi_tensor_launch && s.arg_slot != arg_slot) {
      continue;
    }
    const std::int64_t diff =
        static_cast<std::int64_t>(cur_slot_idx) - static_cast<std::int64_t>(s.last_idx);
    const std::uint64_t dist = static_cast<std::uint64_t>(diff < 0 ? -diff : diff);
    if (dist >= 1U && dist <= max_pair_dist && dist < pair_dist) {
      pair_idx = i;
      pair_dist = dist;
    }
  }
  if (pair_idx < kStrideStreamCount) {
    StrideStream& s = stride_streams_[pair_idx];
    const std::int64_t diff =
        static_cast<std::int64_t>(cur_slot_idx) - static_cast<std::int64_t>(s.last_idx);
    s.last_idx = cur_slot_idx;
    s.stride = diff;
    s.arg_slot = arg_slot;
    s.hint_only = false;
    bool next_confirms = (diff == 1 || diff == -1);
    if (!next_confirms && multi_tensor_launch) {
      const std::int64_t probe_i64 = static_cast<std::int64_t>(cur_slot_idx) + diff;
      const auto* raw_entries = objects_.raw_entries();
      const std::size_t raw_size = objects_.raw_size();
      if (probe_i64 >= 0 && static_cast<std::size_t>(probe_i64) < raw_size) {
        const auto& raw = raw_entries[static_cast<std::size_t>(probe_i64)];
        if (raw.occupied && raw.value != nullptr) {
          const Object& probe_obj = *raw.value;
          if (probe_obj.alive && probe_obj.kind == ObjectKind::kDeviceMemory &&
              probe_obj.id != cur_obj.id && probe_obj.memory_tier == MemoryTier::kL3Nvme &&
              !probe_obj.nvme_zero_backed &&
              (probe_obj.nvme_spilled || probe_obj.nvme_spill_in_flight) &&
              probe_obj.logical_byte_size == cur_obj.logical_byte_size) {
            next_confirms = true;
          }
        }
      }
    }
    s.streak = next_confirms ? 1U : 0U;
    s.lru = tick;
    if (s.streak >= 1U) {
      record_stride_hint(s.head_obj_id, s.stride);
      record_stride_hint(s.prev_obj_id, s.stride);
    }
    s.prev_obj_id = cur_obj.id;
    out_stride = s.stride;
    out_streak = s.streak;
    return;
  }

  // Pass 3: Allocate a fresh stream without disturbing active sibling streams.
  // If cur_obj carries a previously confirmed stride whose immediate successor is a live L3
  // peer-sized tensor, seed a cold-start hint so short repeat sweeps prefetch from element 0.
  StrideStream& s = stride_streams_[replace_idx];
  s.last_idx = cur_slot_idx;
  s.head_obj_id = cur_obj.id;
  s.prev_obj_id = cur_obj.id;
  s.lru = tick;
  s.arg_slot = arg_slot;
  s.for_write = for_write;
  s.valid = true;
  s.stride = 0;
  s.streak = 0U;
  s.hint_only = false;
  if (cur_obj.l3_confirmed_stride != 0) {
    const std::int64_t hint_stride = static_cast<std::int64_t>(cur_obj.l3_confirmed_stride);
    const auto* raw_entries = objects_.raw_entries();
    const std::size_t raw_size = objects_.raw_size();
    bool hint_valid = false;
    for (std::int64_t step = 1; step <= 2; ++step) {
      const std::int64_t next_i64 = static_cast<std::int64_t>(cur_slot_idx) + hint_stride * step;
      if (next_i64 < 0 || static_cast<std::size_t>(next_i64) >= raw_size) {
        break;
      }
      const auto& raw = raw_entries[static_cast<std::size_t>(next_i64)];
      if (!raw.occupied || raw.value == nullptr) {
        break;
      }
      const Object& next_obj = *raw.value;
      if (!next_obj.alive || next_obj.kind != ObjectKind::kDeviceMemory ||
          next_obj.id == cur_obj.id || next_obj.logical_byte_size != cur_obj.logical_byte_size ||
          next_obj.logical_byte_size < nvme_policy_.min_tier_bytes ||
          next_obj.logical_byte_size > nvme_policy_.l2_budget_bytes) {
        break;
      }
      if (next_obj.memory_tier == MemoryTier::kL3Nvme && next_obj.nvme_spilled &&
          !next_obj.nvme_zero_backed && !next_obj.nvme_spill_in_flight) {
        hint_valid = true;
        break;
      }
      if (next_obj.memory_tier != MemoryTier::kL2ZeroCopy) {
        break;
      }
    }
    if (hint_valid) {
      s.stride = hint_stride;
      s.streak = 1U;
      s.hint_only = true;
      out_stride = s.stride;
      out_streak = s.streak;
    }
  }
}

void Session::reap_failed_prefetches() noexcept {
  if (nvme_prefetcher_.active_slot_count() == 0U) {
    return;
  }
  std::array<L2SlabPool::Entry, NvmePrefetcher::kMaxSlots> reclaimed{};
  std::size_t count = 0U;
  nvme_prefetcher_.reap_failed(reclaimed, count);
  for (std::size_t i = 0U; i < count; ++i) {
    recycle_l2_entry(std::move(reclaimed[i]));
  }
}

NvmePrefetcher::ClaimStatus Session::try_claim_prefetch(std::uint64_t object_id,
                                                         std::uint32_t generation,
                                                         L2SlabPool::Entry& out) noexcept {
  if (nvme_prefetcher_.active_slot_count() == 0U) {
    return NvmePrefetcher::ClaimStatus::kMiss;
  }
  std::array<L2SlabPool::Entry, NvmePrefetcher::kMaxSlots> reclaimed{};
  std::size_t reclaimed_count = 0U;
  bool waited = false;
  const NvmePrefetcher::ClaimStatus status =
      nvme_prefetcher_.try_claim(object_id, generation, out, reclaimed, reclaimed_count,
                                 &Session::flush_gpu_before_nvme_wait, this, &waited);
  if (waited && nvme_spiller_.enabled()) {
    nvme_spiller_.wake_workers();
  }
  for (std::size_t i = 0U; i < reclaimed_count; ++i) {
    recycle_l2_entry(std::move(reclaimed[i]));
  }
  return status;
}

void Session::record_first_spill_markov(Object& victim) noexcept {
  if (victim.l3_first_spill_recorded || victim.nvme_spilled || victim.nvme_mutated_after_spill ||
      victim.logical_byte_size < nvme_policy_.min_tier_bytes) {
    return;
  }
  const std::uint64_t markov_min_bytes =
      std::max<std::uint64_t>(nvme_policy_.min_tier_bytes,
                              nvme_policy_.l2_budget_bytes / UINT64_C(16));
  if (has_large_tiered_objects_ && victim.logical_byte_size < markov_min_bytes) {
    return;
  }
  victim.l3_first_spill_recorded = true;
  if (last_first_spill_obj_id_ != 0U && last_first_spill_obj_id_ != victim.id) {
    if (Object* prev = find(last_first_spill_obj_id_);
        prev != nullptr && prev->alive && !prev->nvme_mutated_after_spill &&
        prev->logical_byte_size == victim.logical_byte_size && prev->l3_markov_next_id == 0U) {
      prev->l3_markov_next_id = victim.id;
      if (victim.l3_markov_prev_id == 0U) {
        victim.l3_markov_prev_id = prev->id;
      }
    }
  }
  last_first_spill_obj_id_ = victim.id;
}

void Session::collect_ref_prefetch_candidates(
    std::uint32_t cur_slot_idx, std::uint64_t current_object_id, std::int64_t active_stride,
    std::uint32_t active_streak, bool allow_markov, std::size_t max_slots,
    std::size_t active_stream_count, std::span<const std::uint64_t> exclude_ids,
    std::array<PrefetchCandidate, NvmePrefetcher::kMaxSlots>& candidates, std::size_t& cand_count,
    std::array<std::uint64_t, kKeepIdsCapacity>& keep_ids, std::size_t& keep_count,
    std::uint64_t prev_object_id, std::uint32_t prev_anchor,
    std::uint64_t markov_next_hint) noexcept {
  if (cand_count >= max_slots) {
    return;
  }
  const Object* cur_obj = find(current_object_id);
  const bool cur_clean =
      allow_markov && (cur_obj != nullptr && cur_obj->alive &&
                       (!cur_obj->nvme_dirty ||
                        (cur_obj->nvme_spill_in_flight && !cur_obj->nvme_spill_stale)) &&
                       !cur_obj->nvme_mutated_after_spill);
  const bool reverse_markov_match =
      cur_clean && cur_obj->l3_markov_prev_id != 0U && cur_obj->l3_markov_next_id != 0U &&
      ((prev_object_id != 0U && cur_obj->l3_markov_next_id == prev_object_id) ||
       (prev_anchor != 0U &&
        LaunchGroupMarkov::encode_anchor(cur_obj->l3_markov_next_id) == prev_anchor) ||
       (active_streak >= 1U && active_stride == -1 &&
        static_cast<std::int64_t>(
            metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_index(
                cur_obj->l3_markov_next_id)) > static_cast<std::int64_t>(cur_slot_idx)));
  const bool has_clean_markov =
      cur_clean && (cur_obj->l3_markov_next_id != 0U || reverse_markov_match);
  const bool has_write_markov_hint =
      !allow_markov && markov_next_hint != 0U && cur_obj != nullptr && cur_obj->alive;
  if (!has_clean_markov && !has_write_markov_hint && (active_streak < 1U || active_stride == 0)) {
    return;
  }
  const auto* raw_entries = objects_.raw_entries();
  const std::size_t raw_size = objects_.raw_size();

  auto is_excluded = [&](std::uint64_t id) noexcept -> bool {
    if (id == current_object_id) {
      return true;
    }
    for (std::uint64_t ex : exclude_ids) {
      if (ex == id) {
        return true;
      }
    }
    return false;
  };
  auto is_in_keep = [&](std::uint64_t id) noexcept -> bool {
    for (std::size_t k = 0U; k < keep_count; ++k) {
      if (keep_ids[k] == id) {
        return true;
      }
    }
    return false;
  };
  auto push_candidate = [&](const Object& obj, bool spill_in_flight = false) noexcept {
    if (cand_count >= max_slots) {
      return;
    }
    candidates[cand_count] = PrefetchCandidate{
        .id = obj.id,
        .generation = static_cast<std::uint32_t>(obj.generation),
        .nvme_stored_bytes = obj.nvme_stored_bytes,
        .logical_bytes = obj.logical_byte_size,
        .spill_in_flight = spill_in_flight,
    };
    if (keep_count < keep_ids.size()) {
      keep_ids[keep_count++] = obj.id;
    }
    ++cand_count;
  };
  auto is_prefetchable_l3 = [&](const Object& obj, bool& out_spill_comp) noexcept -> bool {
    out_spill_comp = false;
    if (!obj.alive || obj.kind != ObjectKind::kDeviceMemory || is_excluded(obj.id) ||
        obj.memory_tier != MemoryTier::kL3Nvme || obj.nvme_zero_backed ||
        obj.tier_pin_count != 0U || obj.logical_byte_size < nvme_policy_.min_tier_bytes ||
        obj.logical_byte_size > nvme_policy_.l2_budget_bytes || is_in_keep(obj.id)) {
      return false;
    }
    if (obj.nvme_spill_in_flight) {
      out_spill_comp = nvme_spiller_.can_prefetch_queued_comp(
          obj.id, static_cast<std::uint32_t>(obj.generation));
      return out_spill_comp;
    }
    return obj.nvme_spilled && !obj.nvme_dirty;
  };

  // Skip forward per-object l3_markov_next_id when active unit-stride is moving in the
  // opposite direction (e.g. reverse Backward pass); step 2 stride lookahead still runs.
  // Allow non-adjacent backward freelist jumps (markov_delta < -1, != prev_object_id) on
  // active_stride == +1 so SlotTable reuse does not discard valid forward Markov chains.
  bool skip_markov_opposite_dir = false;
  if (has_clean_markov && active_streak >= 1U && (active_stride == 1 || active_stride == -1)) {
    const std::uint32_t markov_next_slot =
        metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_index(
            cur_obj->l3_markov_next_id);
    const std::int64_t markov_delta =
        static_cast<std::int64_t>(markov_next_slot) - static_cast<std::int64_t>(cur_slot_idx);
    if (markov_delta * active_stride < 0 &&
        (active_stride == -1 || markov_delta == -active_stride ||
         (prev_object_id != 0U && cur_obj->l3_markov_next_id == prev_object_id))) {
      skip_markov_opposite_dir = true;
    }
  }

  // Detect newly-spilled unit-stride continuation (e.g. final layer spilled mid-pass while
  // previous pass wrapped Markov directly to layer 0): prefer the unvisited unit-stride tail
  // over a stale wraparound Markov jump.
  bool skip_markov_for_tail = false;
  if (has_clean_markov && !skip_markov_opposite_dir && active_streak >= 2U &&
      (active_stride == 1 || active_stride == -1)) {
    const std::int64_t next_i64 = static_cast<std::int64_t>(cur_slot_idx) + active_stride;
    if (next_i64 >= 0 && static_cast<std::size_t>(next_i64) < raw_size) {
      const auto& raw = raw_entries[static_cast<std::size_t>(next_i64)];
      if (raw.occupied && raw.value != nullptr) {
        const Object& obj = *raw.value;
        bool spill_comp = false;
        if (obj.id != cur_obj->l3_markov_next_id && obj.l3_markov_next_id == 0U &&
            obj.logical_byte_size == cur_obj->logical_byte_size &&
            is_prefetchable_l3(obj, spill_comp)) {
          push_candidate(obj, spill_comp);
          skip_markov_for_tail = true;
        }
      }
    }
  }

  // 1. Walk clean-tensor Markov correlation chain FIRST when available (immune to SlotTable
  //    fragmentation and avoids spurious stride blocking valid Markov chains). On a Step-1
  //    Backward reversal (cur_obj->l3_markov_next_id == prev), walk l3_markov_prev_id!
  if (reverse_markov_match) {
    constexpr std::size_t kMaxMarkovHops = 16U;
    std::array<std::uint64_t, kMaxMarkovHops> visited{};
    std::size_t visited_count = 0U;
    std::uint64_t walk_id = cur_obj->l3_markov_prev_id;
    for (std::size_t hop = 0U; hop < kMaxMarkovHops && walk_id != 0U && cand_count < max_slots;
         ++hop) {
      if (walk_id == current_object_id) {
        break;
      }
      bool seen = false;
      for (std::size_t v = 0U; v < visited_count; ++v) {
        if (visited[v] == walk_id) {
          seen = true;
          break;
        }
      }
      if (seen) {
        break;
      }
      visited[visited_count++] = walk_id;
      const Object* prev_step = find(walk_id);
      if (prev_step == nullptr || !prev_step->alive ||
          prev_step->kind != ObjectKind::kDeviceMemory ||
          (prev_step->nvme_dirty &&
           (!prev_step->nvme_spill_in_flight || prev_step->nvme_spill_stale)) ||
          prev_step->nvme_mutated_after_spill ||
          prev_step->logical_byte_size != cur_obj->logical_byte_size) {
        break;
      }
      bool spill_comp = false;
      if (is_prefetchable_l3(*prev_step, spill_comp)) {
        push_candidate(*prev_step, spill_comp);
      }
      walk_id = prev_step->l3_markov_prev_id;
    }
  } else if (has_clean_markov && !skip_markov_for_tail && !skip_markov_opposite_dir) {
    constexpr std::size_t kMaxMarkovHops = 16U;
    std::array<std::uint64_t, kMaxMarkovHops> visited{};
    std::size_t visited_count = 0U;
    std::uint64_t walk_id = cur_obj->l3_markov_next_id;
    for (std::size_t hop = 0U; hop < kMaxMarkovHops && walk_id != 0U && cand_count < max_slots;
         ++hop) {
      if (walk_id == current_object_id) {
        break;
      }
      bool seen = false;
      for (std::size_t v = 0U; v < visited_count; ++v) {
        if (visited[v] == walk_id) {
          seen = true;
          break;
        }
      }
      if (seen) {
        break;
      }
      visited[visited_count++] = walk_id;
      const Object* next_obj = find(walk_id);
      if (next_obj == nullptr || !next_obj->alive || next_obj->kind != ObjectKind::kDeviceMemory ||
          (next_obj->nvme_dirty &&
           (!next_obj->nvme_spill_in_flight || next_obj->nvme_spill_stale)) ||
          next_obj->nvme_mutated_after_spill ||
          next_obj->logical_byte_size != cur_obj->logical_byte_size) {
        break;
      }
      bool spill_comp = false;
      if (is_prefetchable_l3(*next_obj, spill_comp)) {
        push_candidate(*next_obj, spill_comp);
      }
      std::uint64_t next_walk_id = next_obj->l3_markov_next_id;
      if (active_streak >= 2U && (active_stride == 1 || active_stride == -1)) {
        const std::uint32_t next_slot_idx =
            metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_index(next_obj->id);
        const std::int64_t tail_i64 = static_cast<std::int64_t>(next_slot_idx) + active_stride;
        if (tail_i64 >= 0 && static_cast<std::size_t>(tail_i64) < raw_size) {
          const auto& raw = raw_entries[static_cast<std::size_t>(tail_i64)];
          if (raw.occupied && raw.value != nullptr) {
            const Object& tail_obj = *raw.value;
            bool tail_spill_comp = false;
            if (tail_obj.id != next_walk_id && tail_obj.l3_markov_next_id == 0U &&
                tail_obj.logical_byte_size == cur_obj->logical_byte_size &&
                is_prefetchable_l3(tail_obj, tail_spill_comp)) {
              next_walk_id = tail_obj.id;
            }
          }
        }
      }
      walk_id = next_walk_id;
    }
  } else if (has_write_markov_hint) {
    // First-time mutable sweep over previously clean read-only objects (e.g. Step-1
    // AdamW opt.step() over W[0..D-1] under cross-config SlotTable fragmentation):
    // walk the saved clean l3_markov_next_id chain for up to 3 L3 candidates before
    // LaunchGroupMarkov has learned the mutable group transitions.
    constexpr std::size_t kMaxWriteMarkovHops = 8U;
    const std::size_t write_push_limit = std::min<std::size_t>(max_slots, std::size_t{3U});
    std::size_t pushed = 0U;
    std::array<std::uint64_t, kMaxWriteMarkovHops> visited{};
    std::size_t visited_count = 0U;
    std::uint64_t walk_id = markov_next_hint;
    for (std::size_t hop = 0U;
         hop < kMaxWriteMarkovHops && walk_id != 0U && cand_count < max_slots &&
         pushed < write_push_limit;
         ++hop) {
      if (walk_id == current_object_id) {
        break;
      }
      bool seen = false;
      for (std::size_t v = 0U; v < visited_count; ++v) {
        if (visited[v] == walk_id) {
          seen = true;
          break;
        }
      }
      if (seen) {
        break;
      }
      visited[visited_count++] = walk_id;
      const Object* next_obj = find(walk_id);
      if (next_obj == nullptr || !next_obj->alive || next_obj->kind != ObjectKind::kDeviceMemory ||
          (next_obj->nvme_dirty &&
           (!next_obj->nvme_spill_in_flight || next_obj->nvme_spill_stale)) ||
          next_obj->nvme_mutated_after_spill ||
          next_obj->logical_byte_size != cur_obj->logical_byte_size) {
        break;
      }
      bool spill_comp = false;
      if (is_prefetchable_l3(*next_obj, spill_comp)) {
        push_candidate(*next_obj, spill_comp);
        ++pushed;
      }
      walk_id = next_obj->l3_markov_next_id;
    }
    if (pushed > 0U) {
      skip_markov_for_tail = true;
    }
  }

  // 2. Multi-stream stride lookahead (primary for write/mutable sweeps, or top-up after Markov).
  if (!skip_markov_for_tail && cand_count < max_slots && active_streak >= 1U &&
      active_stride != 0) {
    const std::size_t eff_streams = (active_stream_count > 0U) ? active_stream_count : 1U;
    const std::uint64_t markov_min_bytes =
        std::max<std::uint64_t>(nvme_policy_.min_tier_bytes,
                                nvme_policy_.l2_budget_bytes / UINT64_C(16));
    const bool is_small_l3_ref =
        !allow_markov && (cur_obj != nullptr) && (cur_obj->logical_byte_size < markov_min_bytes);
    const std::size_t per_stream_depth =
        is_small_l3_ref
            ? std::size_t{1U}
            : (allow_markov ? std::max<std::size_t>(1U, max_slots / eff_streams)
                            : (eff_streams > 1U ? std::size_t{1U}
                                                : std::min<std::size_t>(max_slots, std::size_t{2U})));
    const bool unit_stride = (active_stride == 1 || active_stride == -1);
    bool hit_run_end = false;
    std::size_t resident_skip_count = 0U;
    const std::size_t cands_before_stride = cand_count;
    for (std::size_t step = 1U; step <= per_stream_depth && cand_count < max_slots; ++step) {
      const std::int64_t cand_i64 =
          static_cast<std::int64_t>(cur_slot_idx) + active_stride * static_cast<std::int64_t>(step);
      if (cand_i64 < 0 || static_cast<std::size_t>(cand_i64) >= raw_size) {
        if (unit_stride) {
          hit_run_end = true;
        }
        break;
      }
      const auto& raw = raw_entries[static_cast<std::size_t>(cand_i64)];
      if (!raw.occupied || raw.value == nullptr) {
        if (unit_stride) {
          hit_run_end = true;
          break;
        }
        continue;
      }
      const Object& obj = *raw.value;
      if (!obj.alive || obj.kind != ObjectKind::kDeviceMemory ||
          (cur_obj != nullptr && obj.logical_byte_size != cur_obj->logical_byte_size)) {
        if (unit_stride) {
          hit_run_end = true;
          break;
        }
        continue;
      }
      if (obj.l3_confirmed_stride != 0) {
        const std::int64_t s_abs = (active_stride < 0) ? -active_stride : active_stride;
        const std::int64_t o_abs =
            (obj.l3_confirmed_stride < 0)
                ? -static_cast<std::int64_t>(obj.l3_confirmed_stride)
                : static_cast<std::int64_t>(obj.l3_confirmed_stride);
        if (s_abs != o_abs) {
          if (unit_stride) {
            hit_run_end = true;
          }
          break;
        }
      }
      bool spill_comp = false;
      if (!is_prefetchable_l3(obj, spill_comp)) {
        if (obj.memory_tier == MemoryTier::kL1Gpu || obj.memory_tier == MemoryTier::kL2ZeroCopy) {
          ++resident_skip_count;
        }
        continue;
      }
      push_candidate(obj, spill_comp);
    }
    if (!hit_run_end && unit_stride && cand_count == cands_before_stride &&
        resident_skip_count == per_stream_depth) {
      const std::int64_t probe_i64 =
          static_cast<std::int64_t>(cur_slot_idx) +
          active_stride * static_cast<std::int64_t>(per_stream_depth + 1U);
      if (probe_i64 < 0 || static_cast<std::size_t>(probe_i64) >= raw_size) {
        hit_run_end = true;
      } else {
        const auto& raw = raw_entries[static_cast<std::size_t>(probe_i64)];
        if (!raw.occupied || raw.value == nullptr || !raw.value->alive ||
            raw.value->kind != ObjectKind::kDeviceMemory ||
            (cur_obj != nullptr && raw.value->logical_byte_size != cur_obj->logical_byte_size)) {
          hit_run_end = true;
        }
      }
    }
    // End-of-run wraparound speculative prefetch: pure read-only sweeps ONLY (never wrap
    // Forward->W[0] while dirty L2 slabs exist or background spills are active).
    bool has_dirty_l2_slabs = false;
    if (hit_run_end && nvme_spiller_.active_slot_count() == 0U) {
      for (const Object* l2_obj : l2_resident_objects_) {
        if (l2_obj != nullptr && l2_obj->alive && l2_obj->kind == ObjectKind::kDeviceMemory &&
            l2_obj->memory_tier == MemoryTier::kL2ZeroCopy &&
            l2_obj->logical_byte_size >= nvme_policy_.min_tier_bytes &&
            (l2_obj->nvme_dirty || !l2_obj->nvme_spilled || l2_obj->nvme_spill_in_flight)) {
          has_dirty_l2_slabs = true;
          break;
        }
      }
    }
    if (hit_run_end && unit_stride && allow_markov && cand_count < max_slots &&
        active_streak >= 4U && cur_obj != nullptr && cur_obj->alive && !cur_obj->nvme_dirty &&
        !cur_obj->nvme_mutated_after_spill && nvme_spiller_.active_slot_count() == 0U &&
        !has_dirty_l2_slabs) {
      std::int64_t head_i64 = static_cast<std::int64_t>(cur_slot_idx);
      std::size_t run_len = 1U;
      constexpr std::size_t kMaxRunWalk = 16384U;
      for (std::size_t walk = 0U; walk < kMaxRunWalk; ++walk) {
        const std::int64_t prev_i64 = head_i64 - active_stride;
        if (prev_i64 < 0 || static_cast<std::size_t>(prev_i64) >= raw_size) {
          break;
        }
        const auto& prev_raw = raw_entries[static_cast<std::size_t>(prev_i64)];
        if (!prev_raw.occupied || prev_raw.value == nullptr) {
          break;
        }
        const Object& prev_obj = *prev_raw.value;
        if (!prev_obj.alive || prev_obj.kind != ObjectKind::kDeviceMemory ||
            prev_obj.logical_byte_size != cur_obj->logical_byte_size || prev_obj.nvme_dirty ||
            prev_obj.nvme_mutated_after_spill) {
          break;
        }
        head_i64 = prev_i64;
        ++run_len;
      }
      if (run_len >= 4U && head_i64 != static_cast<std::int64_t>(cur_slot_idx)) {
        const std::size_t wrap_budget = std::min<std::size_t>(
            max_slots - cand_count, std::min<std::size_t>(per_stream_depth, 2U));
        for (std::size_t w = 0U; w < wrap_budget && cand_count < max_slots; ++w) {
          const std::int64_t wi64 = head_i64 + active_stride * static_cast<std::int64_t>(w);
          if (wi64 < 0 || static_cast<std::size_t>(wi64) >= raw_size) {
            break;
          }
          const auto& wraw = raw_entries[static_cast<std::size_t>(wi64)];
          if (!wraw.occupied || wraw.value == nullptr) {
            break;
          }
          const Object& wobj = *wraw.value;
          if (!wobj.alive || wobj.kind != ObjectKind::kDeviceMemory || is_excluded(wobj.id) ||
              wobj.memory_tier != MemoryTier::kL3Nvme || !wobj.nvme_spilled ||
              wobj.nvme_zero_backed || wobj.nvme_dirty ||
              wobj.nvme_mutated_after_spill || wobj.nvme_spill_in_flight ||
              wobj.tier_pin_count != 0U || wobj.logical_byte_size != cur_obj->logical_byte_size ||
              wobj.logical_byte_size < nvme_policy_.min_tier_bytes ||
              wobj.logical_byte_size > nvme_policy_.l2_budget_bytes || is_in_keep(wobj.id)) {
            continue;
          }
          push_candidate(wobj);
        }
      }
    }
  }
}

bool Session::is_pure_ro_l2_streaming(bool launch_writes_host) const noexcept {
  if (launch_writes_host || nvme_spiller_.active_slot_count() > 0U) {
    return false;
  }
  std::uint64_t dirty_l2_bytes = 0U;
  for (const Object* l2_obj : l2_resident_objects_) {
    if (l2_obj != nullptr && l2_obj->alive && l2_obj->kind == ObjectKind::kDeviceMemory &&
        l2_obj->memory_tier == MemoryTier::kL2ZeroCopy &&
        (l2_obj->nvme_dirty || !l2_obj->nvme_spilled || l2_obj->nvme_spill_in_flight)) {
      dirty_l2_bytes += l2_obj->logical_byte_size;
      if (dirty_l2_bytes >= kPureRoDirtyToleranceBytes) {
        return false;
      }
    }
  }
  return true;
}

std::uint32_t Session::l2_flush_launch_limit(bool pure_ro_128m) const noexcept {
  constexpr std::uint64_t kXL2BudgetThresholdBytes =
      UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024);
  if (nvme_policy_.l2_budget_bytes >= kXL2BudgetThresholdBytes) {
    return UINT32_C(8);
  }
  if (nvme_policy_.l2_budget_bytes >= kLargeL2BudgetThresholdBytes) {
    return pure_ro_128m ? UINT32_C(2) : kL2FlushBatchLimit;
  }
  return UINT32_C(2);
}

void Session::enqueue_prefetch_candidates(
    std::span<const PrefetchCandidate> candidates, std::span<const std::uint64_t> keep_span,
    std::span<const std::uint64_t> exclude_ids, std::size_t active_stream_count,
    std::size_t max_slots, std::size_t min_keep_in_flight, bool allow_stale_evict,
    bool pure_ro_streaming) noexcept {
  if (candidates.empty() || max_slots == 0U) {
    return;
  }
  auto is_excluded = [&](std::uint64_t id) noexcept -> bool {
    for (std::uint64_t ex : exclude_ids) {
      if (ex == id) {
        return true;
      }
    }
    return false;
  };
  auto is_in_keep = [&](std::uint64_t id) noexcept -> bool {
    for (std::uint64_t kid : keep_span) {
      if (kid == id) {
        return true;
      }
    }
    return false;
  };

  const std::uint64_t markov_min_bytes =
      std::max<std::uint64_t>(nvme_policy_.min_tier_bytes,
                              nvme_policy_.l2_budget_bytes / UINT64_C(16));
  const std::size_t cand_count = candidates.size();
  std::size_t dirty_spill_pf_cap = std::min<std::size_t>(
      max_slots, std::max<std::size_t>({std::size_t{2U}, active_stream_count, cand_count}));
  if (nvme_policy_.l2_budget_bytes >= kLargeL2BudgetThresholdBytes) {
    const std::size_t mixed_rw_cap = std::max<std::size_t>(
        std::size_t{2U},
        static_cast<std::size_t>((nvme_policy_.l2_budget_bytes / UINT64_C(2)) /
                                 (UINT64_C(16) * UINT64_C(1024) * UINT64_C(1024))));
    dirty_spill_pf_cap = std::min<std::size_t>(dirty_spill_pf_cap, mixed_rw_cap);
  }
  const std::size_t base_retire_pf_limit =
      (pure_ro_streaming && nvme_policy_.l2_budget_bytes >= kLargeL2BudgetThresholdBytes)
          ? effective_wide_prefetch_cap(
                std::min<std::size_t>(
                    max_slots,
                    (nvme_policy_.l2_budget_bytes >= UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024))
                        ? std::size_t{12U}
                        : std::size_t{6U}),
                pure_ro_streaming)
          : std::size_t{2U};
  const std::size_t retire_pf_limit = std::min<std::size_t>(
      max_slots, std::max<std::size_t>(base_retire_pf_limit, active_stream_count));
  const std::size_t min_pf_wait = std::min<std::size_t>(
      dirty_spill_pf_cap,
      std::min<std::size_t>(NvmePrefetcher::kDefaultMaxDmaReaders,
                            std::max<std::size_t>({std::size_t{1U}, active_stream_count,
                                                   cand_count})));
  const std::size_t s0_ready_evict_limit =
      pure_ro_streaming ? std::size_t{1U}
                        : std::max<std::size_t>(std::size_t{1U},
                                                std::min<std::size_t>(std::size_t{2U},
                                                                      active_stream_count));
  std::size_t s0_ready_evicts = 0U;

  for (std::size_t c = 0U; c < cand_count; ++c) {
    const PrefetchCandidate& cand = candidates[c];
    if (nvme_prefetcher_.has_object(cand.id, cand.generation)) {
      continue;
    }
    const bool can_evict_stale = allow_stale_evict && (cand.logical_bytes >= markov_min_bytes);
    const std::size_t active_pf_slots = nvme_prefetcher_.active_slot_count();
    if (active_pf_slots >= max_slots) {
      // During mixed R/W transitions (effective_max_slots < active slots already queued/ready),
      // let existing valid lookahead drain instead of cancelling slots to stay above max_slots.
      if (!can_evict_stale || active_pf_slots > max_slots) {
        continue;
      }
      L2SlabPool::Entry stale_entry;
      std::uint64_t cancels = 0U;
      std::uint64_t queued_evicts = 0U;
      const bool allow_s0_ready =
          (pure_ro_streaming || pf_miss_streak_ >= UINT32_C(2)) &&
          (s0_ready_evicts < s0_ready_evict_limit);
      if (nvme_prefetcher_.evict_stale_slot(keep_span, stale_entry, cancels, &queued_evicts,
                                            allow_s0_ready)) {
        tier_stats_.l3_prefetch_queued_evicts += queued_evicts;
        if (cancels > 0U) {
          ++s0_ready_evicts;
        }
        const bool pure_ro_non_overflow =
            pure_ro_streaming &&
            (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() <= nvme_policy_.l2_budget_bytes);
        record_prefetch_cancels(cancels, /*trigger_cooldown=*/!pure_ro_non_overflow);
        recycle_l2_entry(std::move(stale_entry));
      } else {
        break;
      }
    }
    // 1. Evict zero-wait L2 victims FIRST before evicting prefetch slots, preferring
    //    sized_clean > sized_borrowed > small_clean so one 16 MiB slab is chosen over
    //    evicting 8 x 2 MiB small activation blocks!
    while (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + cand.logical_bytes >
           nvme_policy_.l2_budget_bytes) {
      if (nvme_spiller_.completed_slot_count() > 0U) {
        reap_completed_spills();
      }
      const std::uint64_t total_needed =
          l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + cand.logical_bytes;
      if (total_needed <= nvme_policy_.l2_budget_bytes) {
        break;
      }
      const std::uint64_t rem_needed = total_needed - nvme_policy_.l2_budget_bytes;
      const bool can_promote_borrowed = nvme_async_spill_enabled_ && nvme_spiller_.enabled();
      Object* sized_clean = nullptr;
      Object* sized_borrowed = nullptr;
      Object* small_clean = nullptr;
      bool has_pinned_clean = false;
      for (Object* obj : l2_resident_objects_) {
        if (obj == nullptr || !obj->alive || obj->kind != ObjectKind::kDeviceMemory ||
            is_excluded(obj->id) || obj->memory_tier != MemoryTier::kL2ZeroCopy ||
            obj->logical_byte_size < nvme_policy_.min_tier_bytes || !obj->l2_host_slab.valid()) {
          continue;
        }
        const bool is_clean = !obj->nvme_dirty && obj->nvme_spilled && !obj->nvme_spill_in_flight;
        if (obj->tier_pin_count != 0U) {
          if (is_clean) {
            has_pinned_clean = true;
          }
          continue;
        }
        if (is_clean) {
          if (obj->logical_byte_size >= rem_needed) {
            if (sized_clean == nullptr || obj->tier_lru_tick < sized_clean->tier_lru_tick) {
              sized_clean = obj;
            }
          } else if (small_clean == nullptr || obj->tier_lru_tick < small_clean->tier_lru_tick) {
            small_clean = obj;
          }
        } else if (can_promote_borrowed && obj->nvme_spill_in_flight && !obj->nvme_spill_stale &&
                   obj->logical_byte_size >= rem_needed && !is_in_keep(obj->id)) {
          if (sized_borrowed == nullptr || obj->tier_lru_tick < sized_borrowed->tier_lru_tick) {
            sized_borrowed = obj;
          }
        }
      }
      if (sized_clean != nullptr) {
        const std::uint64_t vsz = sized_clean->logical_byte_size;
        L2SlabPool::Entry recycled;
        recycled.slab = std::move(sized_clean->l2_host_slab);
        recycled.device_buffer = std::move(sized_clean->device_buffer);
        sized_clean->memory_tier = MemoryTier::kL3Nvme;
        track_l2_exit(sized_clean);
        l2_used_bytes_ = (l2_used_bytes_ >= vsz) ? (l2_used_bytes_ - vsz) : 0U;
        l3_used_bytes_ += vsz;
        ++tier_stats_.l3_clean_evicts;
        ++tier_stats_.zero_sync_evicts;
        recycle_l2_entry(std::move(recycled));
        continue;
      }
      if (sized_borrowed != nullptr) {
        const std::uint64_t vsz = sized_borrowed->logical_byte_size;
        invalidate_object_prefetch(sized_borrowed->id,
                                   static_cast<std::uint32_t>(sized_borrowed->generation));
        L2SlabPool::Entry spill_entry;
        spill_entry.slab = std::move(sized_borrowed->l2_host_slab);
        spill_entry.device_buffer = std::move(sized_borrowed->device_buffer);
        bool already_done = false;
        bool wrote_ok = false;
        bool stale_drained = false;
        std::uint32_t stored_bytes = 0U;
        AnonymousHostSlab reclaimed_comp_slab;
        if (nvme_spiller_.promote_borrowed_to_evict(
                sized_borrowed->id, static_cast<std::uint32_t>(sized_borrowed->generation),
                spill_entry, already_done, wrote_ok, &stored_bytes, can_keep_spill_registered(),
                &reclaimed_comp_slab, &stale_drained, &Session::flush_gpu_before_nvme_wait,
                this, /*allow_wait=*/false)) {
          if (reclaimed_comp_slab.valid()) {
            L2SlabPool::Entry unreg_rec;
            unreg_rec.slab = std::move(reclaimed_comp_slab);
            recycle_l2_entry(std::move(unreg_rec));
          }
          if (stale_drained) {
            sized_borrowed->l2_host_slab = std::move(spill_entry.slab);
            sized_borrowed->device_buffer = std::move(spill_entry.device_buffer);
            sized_borrowed->nvme_spill_in_flight = false;
            sized_borrowed->nvme_spill_stale = false;
            sized_borrowed->nvme_dirty = true;
            continue;
          }
          if (!already_done) {
            if (spill_entry.slab.valid() || spill_entry.device_buffer.valid()) {
              recycle_l2_entry(std::move(spill_entry));
            }
            record_first_spill_markov(*sized_borrowed);
            sized_borrowed->memory_tier = MemoryTier::kL3Nvme;
            sized_borrowed->nvme_spill_in_flight = true;
            sized_borrowed->nvme_spill_stale = false;
            track_l2_exit(sized_borrowed);
            l2_used_bytes_ = (l2_used_bytes_ >= vsz) ? (l2_used_bytes_ - vsz) : 0U;
            l3_used_bytes_ += vsz;
            ++tier_stats_.zero_sync_evicts;
            continue;
          }
          if (wrote_ok) {
            record_first_spill_markov(*sized_borrowed);
            sized_borrowed->nvme_spill_in_flight = false;
            sized_borrowed->nvme_spill_stale = false;
            sized_borrowed->nvme_spilled = true;
            sized_borrowed->nvme_dirty = false;
            sized_borrowed->nvme_zero_backed = false;
            sized_borrowed->nvme_stored_bytes = stored_bytes;
            sized_borrowed->memory_tier = MemoryTier::kL3Nvme;
            track_l2_exit(sized_borrowed);
            l2_used_bytes_ = (l2_used_bytes_ >= vsz) ? (l2_used_bytes_ - vsz) : 0U;
            l3_used_bytes_ += vsz;
            ++tier_stats_.l3_spills;
            ++tier_stats_.async_spills;
            ++tier_stats_.zero_sync_evicts;
            recycle_l2_entry(std::move(spill_entry));
            continue;
          }
          sized_borrowed->l2_host_slab = std::move(spill_entry.slab);
          sized_borrowed->device_buffer = std::move(spill_entry.device_buffer);
          sized_borrowed->nvme_spill_in_flight = false;
          sized_borrowed->nvme_spill_stale = false;
          sized_borrowed->nvme_dirty = true;
          continue;
        }
        sized_borrowed->l2_host_slab = std::move(spill_entry.slab);
        sized_borrowed->device_buffer = std::move(spill_entry.device_buffer);
        reap_completed_spills();
        if (sized_borrowed->nvme_spill_in_flight) {
          break;
        }
        continue;
      }
      if (small_clean != nullptr) {
        const std::uint64_t vsz = small_clean->logical_byte_size;
        L2SlabPool::Entry recycled;
        recycled.slab = std::move(small_clean->l2_host_slab);
        recycled.device_buffer = std::move(small_clean->device_buffer);
        small_clean->memory_tier = MemoryTier::kL3Nvme;
        track_l2_exit(small_clean);
        l2_used_bytes_ = (l2_used_bytes_ >= vsz) ? (l2_used_bytes_ - vsz) : 0U;
        l3_used_bytes_ += vsz;
        ++tier_stats_.l3_clean_evicts;
        ++tier_stats_.zero_sync_evicts;
        recycle_l2_entry(std::move(recycled));
        continue;
      }
      if (has_pinned_clean && !in_flight_launches_.empty() &&
          in_flight_launches_.front().flushed) {
        const std::size_t before_in_flight = in_flight_launches_.size();
        (void)retire_completed_gpu_launches(false);
        if (in_flight_launches_.size() < before_in_flight) {
          continue;
        }
      }
      const bool allow_blocking_retire =
          (nvme_prefetcher_.active_slot_count() < std::size_t{2U}) ||
          (!in_flight_launches_.empty() && in_flight_launches_.front().flushed &&
           nvme_prefetcher_.active_slot_count() <
               ((pure_ro_streaming &&
                 nvme_policy_.l2_budget_bytes >= UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024))
                    ? std::size_t{6U}
                    : std::size_t{4U}));
      if (has_pinned_clean && allow_blocking_retire &&
          nvme_prefetcher_.active_slot_count() < retire_pf_limit &&
          in_flight_launches_.size() > min_keep_in_flight && retire_oldest_in_flight_launch()) {
        continue;
      }
      break;
    }
    // 2. Evict stale prefetch slots only if still short on L2 budget (never for small
    //    < markov_min_bytes candidates or empty cur_targets launches!).
    //    Under pure_ro_streaming with >= 6 slots (256 MiB+ L2) or >= 4 slots already
    //    queued/ready (matching Step 1's allow_blocking_retire threshold), an L2 shortfall
    //    is transient pinning from in-flight GPU launches (infl=4..8), not capacity overflow
    //    from wide lookahead — let ready lookahead drain naturally instead of cancelling
    //    kReady slots (s2_ro) and triggering cooldown clamps.
    const std::size_t ro_pin_pressure_slots =
        (nvme_policy_.l2_budget_bytes >= UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024))
            ? std::size_t{6U}
            : std::size_t{4U};
    const bool transient_ro_pin_pressure =
        pure_ro_streaming && (nvme_prefetcher_.active_slot_count() >= ro_pin_pressure_slots);
    if (can_evict_stale && !transient_ro_pin_pressure) {
      while (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + cand.logical_bytes >
             nvme_policy_.l2_budget_bytes) {
        L2SlabPool::Entry stale_entry;
        std::uint64_t cancels = 0U;
        std::uint64_t queued_evicts = 0U;
        // Only reclaim kFailed/kQueued slots before Step 3 async dirty spills; kReady slots
        // are evicted in Step 2b only if non-blocking L2 spills still leave us short.
        if (!nvme_prefetcher_.evict_stale_slot(keep_span, stale_entry, cancels, &queued_evicts,
                                               /*allow_ready_evict=*/false)) {
          break;
        }
        tier_stats_.l3_prefetch_queued_evicts += queued_evicts;
        record_prefetch_cancels(cancels);
        recycle_l2_entry(std::move(stale_entry));
      }
    }
    if (transient_ro_pin_pressure &&
        l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + cand.logical_bytes >
            nvme_policy_.l2_budget_bytes) {
      break;
    }
    // 3. If still short on L2 budget and active_slot_count() < dirty_spill_pf_cap, allow up to
    //    48 non-blocking (<1 us) evictions so 20-48 x 2 MiB cold small-pool blocks can be evicted
    //    in ONE pass to admit a 16 MiB candidate: clean victims first, then in-flight proactive
    //    writebacks via zero-wait promote_borrowed_to_evict (0 new spill slots), and only then
    //    new async spills of cold unpinned dirty L2 victims.
    if (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + cand.logical_bytes >
            nvme_policy_.l2_budget_bytes &&
        nvme_prefetcher_.active_slot_count() < dirty_spill_pf_cap && nvme_async_spill_enabled_) {
      if (!nvme_spiller_.enabled()) {
        nvme_spiller_.start(nvme_supervisor_, view_id_.daemon_incarnation, process_session_id_,
                            NvmeSpiller::kMaxSlots, &last_l3_read_ns_,
                            nvme_prefetcher_.in_flight_counter(),
                            nvme_prefetcher_.demand_wait_counter(),
                            nvme_policy_.l2_budget_bytes >= kLargeL2BudgetThresholdBytes);
      }
      for (std::size_t evict_iter = 0U;
           evict_iter < 48U &&
           l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + cand.logical_bytes >
               nvme_policy_.l2_budget_bytes &&
           nvme_spiller_.enabled();
           ++evict_iter) {
        reap_completed_spills();
        const std::uint64_t total_needed =
            l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + cand.logical_bytes;
        const std::uint64_t rem_needed =
            (total_needed > nvme_policy_.l2_budget_bytes)
                ? (total_needed - nvme_policy_.l2_budget_bytes)
                : 0U;
        if (rem_needed == 0U) {
          break;
        }
        Object* victim = nullptr;
        for (;;) {
          Object* sized_clean_v = nullptr;
          Object* fallback_clean_v = nullptr;
          Object* sized_borrowed_v = nullptr;
          Object* fallback_borrowed_v = nullptr;
          Object* sized_dirty_v = nullptr;
          Object* fallback_dirty_v = nullptr;
          std::uint64_t unpinned_total = 0U;
          bool has_pinned_evictable = false;
          for (Object* obj : l2_resident_objects_) {
            if (obj == nullptr || !obj->alive || obj->kind != ObjectKind::kDeviceMemory ||
                is_excluded(obj->id) || obj->memory_tier != MemoryTier::kL2ZeroCopy ||
                obj->logical_byte_size < nvme_policy_.min_tier_bytes ||
                !obj->l2_host_slab.valid() || is_in_keep(obj->id)) {
              continue;
            }
            if (obj->tier_pin_count != 0U) {
              has_pinned_evictable = true;
              continue;
            }
            unpinned_total += obj->logical_byte_size;
            const bool meets_size = (obj->logical_byte_size >= rem_needed);
            const bool is_clean = !obj->nvme_spill_in_flight && obj->nvme_spilled && !obj->nvme_dirty;
            if (is_clean) {
              if (meets_size) {
                if (sized_clean_v == nullptr || obj->tier_lru_tick < sized_clean_v->tier_lru_tick) {
                  sized_clean_v = obj;
                }
              } else if (fallback_clean_v == nullptr ||
                         obj->tier_lru_tick < fallback_clean_v->tier_lru_tick) {
                fallback_clean_v = obj;
              }
            } else if (obj->nvme_spill_in_flight) {
              if (obj->nvme_spill_stale) {
                continue;
              }
              if (meets_size) {
                if (sized_borrowed_v == nullptr ||
                    obj->tier_lru_tick < sized_borrowed_v->tier_lru_tick) {
                  sized_borrowed_v = obj;
                }
              } else if (fallback_borrowed_v == nullptr ||
                         obj->tier_lru_tick < fallback_borrowed_v->tier_lru_tick) {
                fallback_borrowed_v = obj;
              }
            } else {
              if (meets_size) {
                if (sized_dirty_v == nullptr || obj->tier_lru_tick < sized_dirty_v->tier_lru_tick) {
                  sized_dirty_v = obj;
                }
              } else if (fallback_dirty_v == nullptr ||
                         obj->tier_lru_tick < fallback_dirty_v->tier_lru_tick) {
                fallback_dirty_v = obj;
              }
            }
          }
          if (sized_clean_v != nullptr) {
            victim = sized_clean_v;
            break;
          }
          if (sized_borrowed_v != nullptr) {
            victim = sized_borrowed_v;
            break;
          }
          if (fallback_clean_v != nullptr && unpinned_total >= rem_needed) {
            victim = fallback_clean_v;
            break;
          }
          if (fallback_borrowed_v != nullptr && unpinned_total >= rem_needed) {
            victim = fallback_borrowed_v;
            break;
          }
          if (sized_dirty_v != nullptr) {
            victim = sized_dirty_v;
            break;
          }
          if (fallback_dirty_v != nullptr && unpinned_total >= rem_needed) {
            victim = fallback_dirty_v;
            break;
          }
          if (has_pinned_evictable && nvme_prefetcher_.active_slot_count() < retire_pf_limit &&
              in_flight_launches_.size() > min_keep_in_flight && retire_oldest_in_flight_launch()) {
            continue;
          }
          break;
        }
        if (victim == nullptr) {
          break;
        }
        const std::uint64_t vsz = victim->logical_byte_size;
        if (vsz >= std::max<std::uint64_t>(nvme_policy_.min_tier_bytes,
                                           nvme_policy_.l2_budget_bytes / UINT64_C(16))) {
          has_large_tiered_objects_ = true;
        }
        if (!victim->nvme_spill_in_flight && victim->nvme_spilled && !victim->nvme_dirty) {
          L2SlabPool::Entry recycled;
          recycled.slab = std::move(victim->l2_host_slab);
          recycled.device_buffer = std::move(victim->device_buffer);
          victim->memory_tier = MemoryTier::kL3Nvme;
          track_l2_exit(victim);
          l2_used_bytes_ = (l2_used_bytes_ >= vsz) ? (l2_used_bytes_ - vsz) : 0U;
          l3_used_bytes_ += vsz;
          ++tier_stats_.l3_clean_evicts;
          ++tier_stats_.zero_sync_evicts;
          recycle_l2_entry(std::move(recycled));
          continue;
        }
        if (victim->nvme_spill_in_flight) {
          invalidate_object_prefetch(victim->id, static_cast<std::uint32_t>(victim->generation));
          L2SlabPool::Entry spill_entry;
          spill_entry.slab = std::move(victim->l2_host_slab);
          spill_entry.device_buffer = std::move(victim->device_buffer);
          bool already_done = false;
          bool wrote_ok = false;
          bool stale_drained = false;
          std::uint32_t stored_bytes = 0U;
          AnonymousHostSlab reclaimed_comp_slab;
          if (nvme_spiller_.promote_borrowed_to_evict(
                  victim->id, static_cast<std::uint32_t>(victim->generation), spill_entry,
                  already_done, wrote_ok, &stored_bytes, can_keep_spill_registered(),
                  &reclaimed_comp_slab, &stale_drained, &Session::flush_gpu_before_nvme_wait,
                  this, /*allow_wait=*/false)) {
            if (reclaimed_comp_slab.valid()) {
              L2SlabPool::Entry unreg_rec;
              unreg_rec.slab = std::move(reclaimed_comp_slab);
              recycle_l2_entry(std::move(unreg_rec));
            }
            if (stale_drained) {
              victim->l2_host_slab = std::move(spill_entry.slab);
              victim->device_buffer = std::move(spill_entry.device_buffer);
              victim->nvme_spill_in_flight = false;
              victim->nvme_spill_stale = false;
              victim->nvme_dirty = true;
              continue;
            }
            if (!already_done) {
              if (spill_entry.slab.valid() || spill_entry.device_buffer.valid()) {
                recycle_l2_entry(std::move(spill_entry));
              }
              record_first_spill_markov(*victim);
              victim->memory_tier = MemoryTier::kL3Nvme;
              victim->nvme_spill_in_flight = true;
              victim->nvme_spill_stale = false;
              track_l2_exit(victim);
              l2_used_bytes_ = (l2_used_bytes_ >= vsz) ? (l2_used_bytes_ - vsz) : 0U;
              l3_used_bytes_ += vsz;
              ++tier_stats_.zero_sync_evicts;
              continue;
            }
            if (wrote_ok) {
              record_first_spill_markov(*victim);
              victim->nvme_spill_in_flight = false;
              victim->nvme_spill_stale = false;
              victim->nvme_spilled = true;
              victim->nvme_dirty = false;
              victim->nvme_zero_backed = false;
              victim->nvme_stored_bytes = stored_bytes;
              victim->memory_tier = MemoryTier::kL3Nvme;
              track_l2_exit(victim);
              l2_used_bytes_ = (l2_used_bytes_ >= vsz) ? (l2_used_bytes_ - vsz) : 0U;
              l3_used_bytes_ += vsz;
              ++tier_stats_.l3_spills;
              ++tier_stats_.async_spills;
              ++tier_stats_.zero_sync_evicts;
              recycle_l2_entry(std::move(spill_entry));
              continue;
            }
            victim->l2_host_slab = std::move(spill_entry.slab);
            victim->device_buffer = std::move(spill_entry.device_buffer);
            victim->nvme_spill_in_flight = false;
            victim->nvme_spill_stale = false;
            victim->nvme_dirty = true;
            break;
          }
          victim->l2_host_slab = std::move(spill_entry.slab);
          victim->device_buffer = std::move(spill_entry.device_buffer);
          reap_completed_spills();
          break;
        }
        if (vsz >= kZeroElisionMinBytes &&
            peer_copy_pool_.is_all_zero(victim->l2_host_slab.data(),
                                        static_cast<std::size_t>(vsz))) {
          invalidate_object_prefetch(victim->id, static_cast<std::uint32_t>(victim->generation));
          if (victim->nvme_spilled && !victim->nvme_zero_backed) {
            nvme_supervisor_->erase_tensor(view_id_.daemon_incarnation, process_session_id_,
                                           victim->id,
                                           static_cast<std::uint32_t>(victim->generation), vsz);
          }
          victim->nvme_zero_backed = true;
          victim->nvme_spilled = true;
          victim->nvme_dirty = false;
          victim->nvme_stored_bytes = 0U;
          ++tier_stats_.nvme_zero_elided_writes;
          L2SlabPool::Entry recycled;
          recycled.slab = std::move(victim->l2_host_slab);
          recycled.device_buffer = std::move(victim->device_buffer);
          victim->memory_tier = MemoryTier::kL3Nvme;
          track_l2_exit(victim);
          l2_used_bytes_ = (l2_used_bytes_ >= vsz) ? (l2_used_bytes_ - vsz) : 0U;
          l3_used_bytes_ += vsz;
          ++tier_stats_.zero_sync_evicts;
          recycle_l2_entry(std::move(recycled));
          continue;
        }
        if (!nvme_spiller_.has_free_slot(vsz) &&
            nvme_prefetcher_.active_slot_count() < min_pf_wait) {
          (void)wait_and_reap_one_spill();
        }
        if (!nvme_spiller_.has_free_slot(vsz)) {
          break;
        }
        invalidate_object_prefetch(victim->id, static_cast<std::uint32_t>(victim->generation));
        if (enqueue_dirty_l2_spill(*victim, vsz)) {
          record_first_spill_markov(*victim);
          victim->memory_tier = MemoryTier::kL3Nvme;
          victim->nvme_spill_in_flight = true;
          victim->nvme_spill_stale = false;
          track_l2_exit(victim);
          l2_used_bytes_ = (l2_used_bytes_ >= vsz) ? (l2_used_bytes_ - vsz) : 0U;
          l3_used_bytes_ += vsz;
          ++tier_stats_.zero_sync_evicts;
        } else {
          break;
        }
      }
    }
    // 2b. Fallback after Step 3: only evict kReady stale slots if non-blocking dirty spills
    //     still left us short on L2 budget.
    if (can_evict_stale && !transient_ro_pin_pressure) {
      while (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + cand.logical_bytes >
             nvme_policy_.l2_budget_bytes) {
        L2SlabPool::Entry stale_entry;
        std::uint64_t cancels = 0U;
        std::uint64_t queued_evicts = 0U;
        if (!nvme_prefetcher_.evict_stale_slot(keep_span, stale_entry, cancels, &queued_evicts,
                                               /*allow_ready_evict=*/true)) {
          break;
        }
        tier_stats_.l3_prefetch_queued_evicts += queued_evicts;
        record_prefetch_cancels(cancels);
        recycle_l2_entry(std::move(stale_entry));
      }
    }
    if (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + cand.logical_bytes >
        nvme_policy_.l2_budget_bytes) {
      if (!can_evict_stale) {
        continue;
      }
      break;
    }
    L2SlabPool::Entry entry;
    if (!acquire_l2_entry(cand.logical_bytes, entry, /*prefer_registered=*/true,
                          /*register_now=*/false)) {
      break;
    }
    bool enqueued = false;
    if (cand.spill_in_flight) {
      const void* comp_ptr = nullptr;
      std::uint32_t comp_bytes = 0U;
      std::uint64_t comp_logical = 0U;
      bool comp_precomp_ready = false;
      std::size_t comp_slot_idx = NvmeSpiller::kMaxSlots;
      if (nvme_spiller_.pin_comp_for_prefetch(cand.id, cand.generation, comp_ptr, comp_bytes,
                                              comp_logical, comp_precomp_ready, comp_slot_idx) &&
          comp_logical == cand.logical_bytes) {
        enqueued = nvme_prefetcher_.enqueue_spiller_comp(
            cand.id, cand.generation, cand.logical_bytes, entry, &nvme_spiller_, comp_slot_idx,
            comp_ptr, comp_bytes, comp_precomp_ready, cand.pf_group_key);
        if (!enqueued) {
          nvme_spiller_.unpin_borrowed_comp(comp_slot_idx);
        }
      } else {
        reap_completed_spills();
        if (const Object* obj = find(cand.id);
            obj != nullptr && obj->alive && obj->memory_tier == MemoryTier::kL3Nvme &&
            !obj->nvme_spill_in_flight && obj->nvme_spilled && !obj->nvme_zero_backed &&
            !obj->nvme_dirty) {
          enqueued = nvme_prefetcher_.enqueue(cand.id, cand.generation, cand.logical_bytes, entry,
                                              obj->nvme_stored_bytes, cand.pf_group_key);
        }
      }
    } else {
      enqueued = nvme_prefetcher_.enqueue(cand.id, cand.generation, cand.logical_bytes, entry,
                                          cand.nvme_stored_bytes, cand.pf_group_key);
    }
    if (enqueued) {
      ++tier_stats_.l3_prefetch_enqueued;
      ++pf_window_enqueued_;
      if (pure_ro_streaming) {
        ++pf_pure_ro_clean_streak_;
        // Reset mixed-R/W cooldown and stale window counters after 16 clean pure-RO enqueues
        // so read-only streaming recovers full lookahead without waiting out 256 layers.
        if (pf_pure_ro_clean_streak_ >= UINT64_C(16) &&
            (pf_wide_cooldown_enqueues_ > 0U || pf_wide_backoff_mult_ > UINT64_C(1))) {
          pf_wide_cooldown_enqueues_ = 0U;
          pf_wide_backoff_mult_ = UINT64_C(1);
          pf_window_enqueued_ = 0U;
          pf_window_cancels_ = 0U;
        }
      } else {
        pf_pure_ro_clean_streak_ = 0U;
      }
      if (pf_wide_cooldown_enqueues_ > 0U) {
        --pf_wide_cooldown_enqueues_;
      }
      if (pf_window_enqueued_ >= UINT64_C(32)) {
        if (pf_window_cancels_ * UINT64_C(10) >= pf_window_enqueued_) {
          pf_wide_cooldown_enqueues_ = UINT64_C(64) * pf_wide_backoff_mult_;
          pf_wide_backoff_mult_ =
              std::min<std::uint64_t>(pf_wide_backoff_mult_ * UINT64_C(2), UINT64_C(4));
        } else if (pf_window_cancels_ * UINT64_C(20) <= pf_window_enqueued_ &&
                   pf_wide_cooldown_enqueues_ == 0U &&
                   pf_wide_backoff_mult_ > UINT64_C(1)) {
          pf_wide_backoff_mult_ =
              std::max<std::uint64_t>(UINT64_C(1), pf_wide_backoff_mult_ / UINT64_C(2));
        }
        pf_window_enqueued_ = 0U;
        pf_window_cancels_ = 0U;
      }
    } else {
      recycle_l2_entry(std::move(entry));
    }
  }
}

void Session::maybe_schedule_prefetch(std::uint32_t cur_slot_idx, std::uint64_t current_object_id,
                                      std::int64_t active_stride, std::uint32_t active_streak,
                                      bool allow_markov, std::uint64_t prev_object_id,
                                      std::uint64_t markov_next_hint) noexcept {
  if (!nvme_tier_enabled_ || observer_ || nvme_supervisor_ == nullptr ||
      nvme_prefetch_slots_ == 0U) {
    return;
  }
  const Object* cur_obj = find(current_object_id);
  const bool has_clean_markov =
      allow_markov && (cur_obj != nullptr && cur_obj->alive &&
                       (!cur_obj->nvme_dirty ||
                        (cur_obj->nvme_spill_in_flight && !cur_obj->nvme_spill_stale)) &&
                       !cur_obj->nvme_mutated_after_spill &&
                       (cur_obj->l3_markov_next_id != 0U || cur_obj->l3_markov_prev_id != 0U));
  const bool has_write_markov_hint =
      !allow_markov && markov_next_hint != 0U && cur_obj != nullptr && cur_obj->alive;
  if (!has_clean_markov && !has_write_markov_hint && (active_streak < 1U || active_stride == 0)) {
    return;
  }
  reap_completed_spills();
  reap_failed_prefetches();
  if (!in_flight_launches_.empty()) {
    (void)retire_completed_gpu_launches(false);
  }
  if (nvme_prefetcher_.active_slot_count() == 0U) {
    pf_miss_streak_ = 0U;
  }
  const std::size_t max_slots =
      std::min<std::size_t>(nvme_prefetch_slots_, NvmePrefetcher::kMaxSlots);
  std::size_t effective_max_slots = max_slots;
  bool pure_ro_streaming = false;
  if (nvme_policy_.l2_budget_bytes >= kLargeL2BudgetThresholdBytes) {
    std::uint64_t dirty_l2_bytes = 0U;
    for (const Object* l2_obj : l2_resident_objects_) {
      if (l2_obj != nullptr && l2_obj->alive && l2_obj->kind == ObjectKind::kDeviceMemory &&
          l2_obj->memory_tier == MemoryTier::kL2ZeroCopy &&
          (l2_obj->nvme_dirty || !l2_obj->nvme_spilled || l2_obj->nvme_spill_in_flight)) {
        dirty_l2_bytes += l2_obj->logical_byte_size;
      }
    }
    if (!allow_markov || nvme_spiller_.active_slot_count() > 0U ||
        dirty_l2_bytes >= (nvme_policy_.l2_budget_bytes / UINT64_C(8))) {
      const std::size_t mixed_rw_cap = std::min<std::size_t>(
          max_slots,
          std::max<std::size_t>(
              std::size_t{2U},
              static_cast<std::size_t>((nvme_policy_.l2_budget_bytes / UINT64_C(2)) /
                                       (UINT64_C(16) * UINT64_C(1024) * UINT64_C(1024)))));
      effective_max_slots = mixed_rw_cap;
    } else if (dirty_l2_bytes < kPureRoDirtyToleranceBytes) {
      pure_ro_streaming = true;
    }
  }
  effective_max_slots = effective_wide_prefetch_cap(effective_max_slots, pure_ro_streaming);
  std::size_t active_stream_count = 0U;
  if (active_streak >= 1U && active_stride != 0) {
    for (const StrideStream& s : stride_streams_) {
      if (s.valid && s.streak >= 1U && s.stride != 0 &&
          (stride_clock_ - s.lru) < static_cast<std::uint64_t>(kStrideStreamCount)) {
        ++active_stream_count;
      }
    }
    if (active_stream_count == 0U) {
      active_stream_count = 1U;
    }
  }

  std::array<PrefetchCandidate, NvmePrefetcher::kMaxSlots> candidates{};
  std::array<std::uint64_t, kKeepIdsCapacity> keep_ids{};
  std::size_t cand_count = 0U;
  std::size_t keep_count = 0U;
  const std::array<std::uint64_t, 1U> exclude_ids{current_object_id};
  collect_ref_prefetch_candidates(cur_slot_idx, current_object_id, active_stride, active_streak,
                                  allow_markov, effective_max_slots, active_stream_count,
                                  exclude_ids, candidates, cand_count, keep_ids, keep_count,
                                  prev_object_id, 0U, markov_next_hint);
  if (cand_count == 0U) {
    return;
  }
  if (!nvme_prefetcher_.enabled()) {
    pf_miss_streak_ = 0U;
    nvme_prefetcher_.start(nvme_supervisor_, view_id_.daemon_incarnation, process_session_id_,
                           nvme_prefetch_slots_, &Session::notify_spiller_demand_zero,
                           &nvme_spiller_);
    if (!nvme_prefetcher_.enabled()) {
      return;
    }
  }
  // Protect next-step predictions of sibling active streams from stale-slot eviction.
  if (active_stream_count > 1U) {
    const auto* raw_entries = objects_.raw_entries();
    const std::size_t raw_size = objects_.raw_size();
    auto is_in_keep = [&](std::uint64_t id) noexcept -> bool {
      for (std::size_t k = 0U; k < keep_count; ++k) {
        if (keep_ids[k] == id) {
          return true;
        }
      }
      return false;
    };
    for (const StrideStream& s : stride_streams_) {
      if (!s.valid || s.streak < 1U || s.stride == 0 ||
          (stride_clock_ - s.lru) >= static_cast<std::uint64_t>(kStrideStreamCount) ||
          s.last_idx == cur_slot_idx) {
        continue;
      }
      const std::int64_t pred_i64 = static_cast<std::int64_t>(s.last_idx) + s.stride;
      if (pred_i64 < 0 || static_cast<std::size_t>(pred_i64) >= raw_size) {
        continue;
      }
      const auto& raw = raw_entries[static_cast<std::size_t>(pred_i64)];
      if (raw.occupied && raw.value != nullptr && raw.value->alive &&
          keep_count < keep_ids.size() && !is_in_keep(raw.value->id)) {
        bool stride_compat = true;
        if (raw.value->l3_confirmed_stride != 0) {
          const std::int64_t s_abs = (s.stride < 0) ? -s.stride : s.stride;
          const std::int64_t o_abs =
              (raw.value->l3_confirmed_stride < 0)
                  ? -static_cast<std::int64_t>(raw.value->l3_confirmed_stride)
                  : static_cast<std::int64_t>(raw.value->l3_confirmed_stride);
          stride_compat = (s_abs == o_abs);
        }
        if (stride_compat) {
          keep_ids[keep_count++] = raw.value->id;
        }
      }
    }
  }
  enqueue_prefetch_candidates(std::span<const PrefetchCandidate>(candidates.data(), cand_count),
                              std::span<const std::uint64_t>(keep_ids.data(), keep_count),
                              exclude_ids, active_stream_count,
                              std::min<std::size_t>(nvme_prefetcher_.max_slots(),
                                                    effective_max_slots),
                              /*min_keep_in_flight=*/0U, /*allow_stale_evict=*/true,
                              pure_ro_streaming);
}

void Session::run_post_launch_prefetch(bool just_launched_async) noexcept {
  if (!pending_post_launch_prefetch_.valid) {
    return;
  }
  pending_post_launch_prefetch_.valid = false;
  if (!nvme_tier_enabled_ || observer_ || nvme_supervisor_ == nullptr ||
      nvme_prefetch_slots_ == 0U) {
    pending_post_launch_prefetch_.cur_target_count = 0U;
    pending_post_launch_prefetch_.deferred_refs.clear();
    return;
  }
  reap_completed_spills();

  if (nvme_prefetcher_.active_slot_count() == 0U) {
    pf_miss_streak_ = 0U;
  }
  const std::size_t max_slots =
      std::min<std::size_t>(nvme_prefetch_slots_, NvmePrefetcher::kMaxSlots);
  std::array<PrefetchCandidate, NvmePrefetcher::kMaxSlots> candidates{};
  std::array<std::uint64_t, kKeepIdsCapacity> keep_ids{};
  std::size_t cand_count = 0U;
  std::size_t keep_count = 0U;

  std::array<std::uint64_t, 16U> exclude_buf{};
  std::size_t exclude_count = 0U;
  auto push_exclude = [&](std::uint64_t id) noexcept {
    if (id == 0U || exclude_count >= exclude_buf.size()) {
      return;
    }
    for (std::size_t i = 0U; i < exclude_count; ++i) {
      if (exclude_buf[i] == id) {
        return;
      }
    }
    exclude_buf[exclude_count++] = id;
  };
  for (std::size_t i = 0U; i < pending_post_launch_prefetch_.cur_target_count; ++i) {
    push_exclude(pending_post_launch_prefetch_.cur_targets[i]);
  }
  for (const DeferredPrefetch& dp : pending_post_launch_prefetch_.deferred_refs) {
    if (dp.valid) {
      push_exclude(dp.object_id);
    }
  }
  const std::span<const std::uint64_t> exclude_ids(exclude_buf.data(), exclude_count);
  auto is_excluded = [&](std::uint64_t id) noexcept -> bool {
    for (std::uint64_t ex : exclude_ids) {
      if (ex == id) {
        return true;
      }
    }
    return false;
  };
  auto is_in_keep = [&](std::uint64_t id) noexcept -> bool {
    for (std::size_t k = 0U; k < keep_count; ++k) {
      if (keep_ids[k] == id) {
        return true;
      }
    }
    return false;
  };

  // A. Query 2nd-order context-tagged LaunchGroupMarkov (with 1st-order fallback), walking
  //    up to hop_limit hops while strictly filtering targets to live kDeviceMemory objects
  //    currently in kL3Nvme && nvme_spilled && !nvme_spill_in_flight && tier_pin_count == 0
  //    and not in cur_targets. Skip for clean single-target read-only sequential sweeps where
  //    unlimited per-object l3_markov_next_id / unit-stride +1 is already active.
  const bool cur_group_has_writes = ((pending_post_launch_prefetch_.group_sig >> 8U) != 0U);
  bool prefer_clean_seq_markov = false;
  if (!cur_group_has_writes && pending_post_launch_prefetch_.cur_target_count >= 1U &&
      pending_post_launch_prefetch_.deferred_refs.size() == 1U &&
      pending_post_launch_prefetch_.deferred_refs[0].valid &&
      pending_post_launch_prefetch_.deferred_refs[0].allow_markov &&
      pending_post_launch_prefetch_.cur_targets[0] ==
          pending_post_launch_prefetch_.deferred_refs[0].object_id) {
    const DeferredPrefetch& dp = pending_post_launch_prefetch_.deferred_refs[0];
    if (!(dp.streak >= 1U && dp.stride < 0)) {
      const Object* cur_obj = find(dp.object_id);
      const bool clean_immutable =
          cur_obj != nullptr && cur_obj->alive && cur_obj->nvme_spilled && !cur_obj->nvme_dirty &&
          !cur_obj->nvme_mutated_after_spill;
      const bool has_clean_chain = clean_immutable && cur_obj->l3_markov_next_id != 0U;
      const bool has_unit_stride =
          clean_immutable && dp.streak >= 1U && (dp.stride == 1 || dp.stride == -1);
      prefer_clean_seq_markov = has_clean_chain || has_unit_stride;
    }
  }

  bool group_markov_matched = false;
  bool matched_order2 = false;
  bool matched_next_has_writes = false;
  std::uint32_t matched_next_group_sig = 0U;
  std::size_t hop0_cand_count = 0U;
  std::uint64_t cand_total_bytes = 0U;
  std::uint64_t cur_group_bytes = 0U;
  for (std::size_t i = 0U; i < pending_post_launch_prefetch_.cur_target_count; ++i) {
    if (const Object* cur_t = find(pending_post_launch_prefetch_.cur_targets[i]);
        cur_t != nullptr && cur_t->alive) {
      cur_group_bytes += cur_t->logical_byte_size;
    }
  }
  const bool large_l2 = (nvme_policy_.l2_budget_bytes >= kLargeL2BudgetThresholdBytes);
  const bool had_cur_targets = (pending_post_launch_prefetch_.cur_target_count > 0U);
  std::uint64_t dirty_l2_bytes = 0U;
  if (large_l2) {
    for (const Object* l2_obj : l2_resident_objects_) {
      if (l2_obj != nullptr && l2_obj->alive && l2_obj->kind == ObjectKind::kDeviceMemory &&
          l2_obj->memory_tier == MemoryTier::kL2ZeroCopy &&
          (l2_obj->nvme_dirty || !l2_obj->nvme_spilled || l2_obj->nvme_spill_in_flight)) {
        dirty_l2_bytes += l2_obj->logical_byte_size;
      }
    }
  }
  const bool pure_ro_streaming =
      large_l2 && !cur_group_has_writes && nvme_spiller_.active_slot_count() == 0U &&
      dirty_l2_bytes < kPureRoDirtyToleranceBytes;
  const std::size_t mixed_rw_slot_cap = std::min<std::size_t>(
      max_slots,
      std::max<std::size_t>(
          std::size_t{2U},
          static_cast<std::size_t>((nvme_policy_.l2_budget_bytes / UINT64_C(2)) /
                                   (UINT64_C(16) * UINT64_C(1024) * UINT64_C(1024)))));
  std::size_t effective_max_slots =
      (large_l2 &&
       (cur_group_has_writes || nvme_spiller_.active_slot_count() > 0U ||
        dirty_l2_bytes >= (nvme_policy_.l2_budget_bytes / UINT64_C(8))))
          ? mixed_rw_slot_cap
          : max_slots;
  if (large_l2 && cur_group_has_writes &&
      cur_group_bytes >= (nvme_policy_.l2_budget_bytes / UINT64_C(2))) {
    const std::uint64_t headroom_bytes =
        (nvme_policy_.l2_budget_bytes > cur_group_bytes)
            ? (nvme_policy_.l2_budget_bytes - cur_group_bytes)
            : UINT64_C(0);
    const std::size_t heavy_group_cap = std::max<std::size_t>(
        std::size_t{2U},
        static_cast<std::size_t>(headroom_bytes /
                                 (UINT64_C(16) * UINT64_C(1024) * UINT64_C(1024))));
    effective_max_slots = std::min<std::size_t>(effective_max_slots, heavy_group_cap);
  }
  effective_max_slots = effective_wide_prefetch_cap(effective_max_slots, pure_ro_streaming);
  std::uint64_t markov_covered_arg_slots = 0U;
  if (!prefer_clean_seq_markov && pending_post_launch_prefetch_.cur_anchor != 0U) {
    constexpr std::size_t kMaxGroupHops = 12U;
    std::array<std::uint64_t, kMaxGroupHops> visited_states{};
    std::size_t visited_count = 0U;
    std::uint32_t walk_prev = pending_post_launch_prefetch_.prev_anchor;
    std::uint32_t walk_cur = pending_post_launch_prefetch_.cur_anchor;
    std::uint32_t walk_sig = pending_post_launch_prefetch_.group_sig;
    const std::uint64_t root_state =
        (static_cast<std::uint64_t>(walk_cur) << 32U) | static_cast<std::uint64_t>(walk_sig);
    for (std::size_t hop = 0U; hop < kMaxGroupHops && cand_count < effective_max_slots; ++hop) {
      const LaunchGroupMarkov::LookupResult lookup =
          launch_group_markov_.lookup(walk_prev, walk_cur, walk_sig);
      const LaunchGroupMarkov::Entry* entry = lookup.entry;
      if (entry == nullptr || entry->target_count == 0U) {
        break;
      }
      // Order-1 reversal guard: when order-2 misses and order-1 predicts a single target
      // forming an immediate 2-cycle back to walk_prev (fragmentation-proof!) or moving
      // opposite to cur_targets[0]'s active unit stride, bail out so Step B's reverse
      // bidirectional Markov / stride wins with zero wasted prefetches.
      if (!lookup.is_order2 && hop == 0U && entry->target_count == 1U &&
          pending_post_launch_prefetch_.cur_target_count > 0U && entry->targets[0] != 0U) {
        if (walk_prev != 0U &&
            LaunchGroupMarkov::encode_anchor(entry->targets[0]) == walk_prev) {
          break;
        }
        const std::uint64_t cur_t0 = pending_post_launch_prefetch_.cur_targets[0];
        bool opposite_dir = false;
        for (const DeferredPrefetch& dp : pending_post_launch_prefetch_.deferred_refs) {
          if (dp.valid && dp.object_id == cur_t0 && dp.streak >= 1U &&
              (dp.stride == 1 || dp.stride == -1)) {
            const std::uint32_t next_slot_idx =
                metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_index(
                    entry->targets[0]);
            const std::int64_t delta = static_cast<std::int64_t>(next_slot_idx) -
                                       static_cast<std::int64_t>(dp.slot_idx);
            if (delta * dp.stride < 0) {
              opposite_dir = true;
            }
            break;
          }
        }
        if (opposite_dir) {
          break;
        }
      }
      if (hop == 0U) {
        group_markov_matched = true;
        matched_order2 = lookup.is_order2;
        matched_next_group_sig = entry->next_group_sig;
      }
      if ((entry->next_group_sig >> 8U) != 0U) {
        matched_next_has_writes = true;
        if (large_l2 && effective_max_slots > mixed_rw_slot_cap) {
          effective_max_slots = mixed_rw_slot_cap;
          if (cand_count >= effective_max_slots) {
            break;
          }
        }
      }
      for (std::uint8_t t = 0U; t < entry->target_count && cand_count < effective_max_slots; ++t) {
        const std::uint64_t tid = entry->targets[t];
        if (tid == 0U || is_excluded(tid) || is_in_keep(tid)) {
          continue;
        }
        Object* obj = find(tid);
        if (obj == nullptr || !obj->alive || obj->kind != ObjectKind::kDeviceMemory ||
            obj->memory_tier != MemoryTier::kL3Nvme || obj->nvme_zero_backed ||
            obj->tier_pin_count != 0U || obj->logical_byte_size < nvme_policy_.min_tier_bytes ||
            obj->logical_byte_size > nvme_policy_.l2_budget_bytes) {
          continue;
        }
        const bool spill_comp_ready =
            obj->nvme_spill_in_flight &&
            nvme_spiller_.can_prefetch_comp(obj->id, static_cast<std::uint32_t>(obj->generation));
        const bool disk_l3_ready = !obj->nvme_spill_in_flight && obj->nvme_spilled && !obj->nvme_dirty;
        if (!spill_comp_ready && !disk_l3_ready) {
          continue;
        }
        candidates[cand_count] = PrefetchCandidate{
            .id = obj->id,
            .generation = static_cast<std::uint32_t>(obj->generation),
            .nvme_stored_bytes = obj->nvme_stored_bytes,
            .logical_bytes = obj->logical_byte_size,
            .pf_group_key = lookup.is_order2 ? LaunchGroupKey{walk_prev, walk_cur, walk_sig}
                                             : LaunchGroupKey{0U, walk_cur, walk_sig},
            .spill_in_flight = spill_comp_ready,
        };
        cand_total_bytes += obj->logical_byte_size;
        if (keep_count < keep_ids.size()) {
          keep_ids[keep_count++] = obj->id;
        }
        if (hop == 0U) {
          ++hop0_cand_count;
          if (entry->next_group_sig == pending_post_launch_prefetch_.group_sig &&
              t < pending_post_launch_prefetch_.cur_target_count) {
            const std::uint8_t covered_slot = pending_post_launch_prefetch_.cur_target_arg_slots[t];
            if (covered_slot < 64U) {
              markov_covered_arg_slots |= (UINT64_C(1) << covered_slot);
            }
          }
        }
        ++cand_count;
      }
      const std::uint32_t next_write_mask = (entry->next_group_sig >> 8U);
      const bool next_is_multi_write =
          (next_write_mask != 0U && (next_write_mask & (next_write_mask - 1U)) != 0U);
      const bool next_is_heavy_write = next_is_multi_write || (entry->target_count >= 3U);
      const std::size_t heavy_hops =
          (nvme_policy_.l2_budget_bytes >= UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024) &&
           cur_group_bytes <= (nvme_policy_.l2_budget_bytes / UINT64_C(4)))
              ? std::size_t{2U}
              : std::size_t{1U};
      const std::size_t hop_limit =
          (next_is_heavy_write && cand_count > 0U) ? heavy_hops : effective_max_slots;
      if (hop + 1U >= hop_limit) {
        break;
      }
      const std::uint32_t next_anchor = LaunchGroupMarkov::encode_anchor(entry->targets[0]);
      const std::uint32_t next_sig = entry->next_group_sig;
      if (next_anchor == 0U) {
        break;
      }
      const std::uint64_t next_state = (static_cast<std::uint64_t>(next_anchor) << 32U) |
                                       static_cast<std::uint64_t>(next_sig);
      if (next_state == root_state) {
        break;
      }
      bool seen = false;
      for (std::size_t v = 0U; v < visited_count; ++v) {
        if (visited_states[v] == next_state) {
          seen = true;
          break;
        }
      }
      if (seen) {
        break;
      }
      visited_states[visited_count++] = next_state;
      walk_prev = walk_cur;
      walk_cur = next_anchor;
      walk_sig = next_sig;
    }
  }

  std::size_t active_stream_count = 0U;
  for (const StrideStream& s : stride_streams_) {
    if (s.valid && s.streak >= 1U && s.stride != 0 &&
        (stride_clock_ - s.lru) < static_cast<std::uint64_t>(kStrideStreamCount)) {
      ++active_stream_count;
    }
  }

  // B. Top up remaining slots via per-ref sequential Markov (l3_markov_next_id) & arg_slot-
  //    isolated multi-stream stride lookahead for any arg_slot not already covered by a live
  //    LaunchGroupMarkov candidate (while still skipping conflicting stride at phase switches).
  const bool phase_switch_skip =
      group_markov_matched && hop0_cand_count > 0U &&
      (matched_next_group_sig != pending_post_launch_prefetch_.group_sig);
  const bool group_fills_l2_headroom =
      group_markov_matched && hop0_cand_count > 0U &&
      (cur_group_bytes + cand_total_bytes >= nvme_policy_.l2_budget_bytes);
  const bool skip_large_stride_topup =
      group_markov_matched && hop0_cand_count > 0U && matched_order2 && !cur_group_has_writes &&
      !matched_next_has_writes && markov_covered_arg_slots != 0U;
  const bool skip_stride_topup = phase_switch_skip || group_fills_l2_headroom;
  if (!skip_stride_topup && cand_count < effective_max_slots &&
      !pending_post_launch_prefetch_.deferred_refs.empty()) {
    const std::size_t eff_streams = (active_stream_count > 0U) ? active_stream_count : 1U;
    const std::uint64_t markov_min_bytes =
        std::max<std::uint64_t>(nvme_policy_.min_tier_bytes,
                                nvme_policy_.l2_budget_bytes / UINT64_C(16));
    for (const DeferredPrefetch& dp : pending_post_launch_prefetch_.deferred_refs) {
      if (!dp.valid || cand_count >= effective_max_slots) {
        continue;
      }
      if (skip_large_stride_topup) {
        const Object* dp_obj = find(dp.object_id);
        const bool is_small_l3 =
            !dp.allow_markov && (dp_obj != nullptr) &&
            (dp_obj->logical_byte_size < markov_min_bytes);
        if (!is_small_l3) {
          continue;
        }
      }
      if (group_markov_matched && dp.arg_slot < 64U &&
          (markov_covered_arg_slots & (UINT64_C(1) << dp.arg_slot)) != 0U) {
        continue;
      }
      const std::uint32_t dp_prev_anchor =
          (had_cur_targets && dp.object_id == pending_post_launch_prefetch_.cur_targets[0])
              ? pending_post_launch_prefetch_.prev_anchor
              : 0U;
      collect_ref_prefetch_candidates(dp.slot_idx, dp.object_id, dp.stride, dp.streak,
                                      dp.allow_markov, effective_max_slots, eff_streams,
                                      exclude_ids, candidates, cand_count, keep_ids, keep_count,
                                      dp.prev_object_id, dp_prev_anchor, dp.markov_next_hint);
    }
  }

  pending_post_launch_prefetch_.cur_target_count = 0U;
  pending_post_launch_prefetch_.deferred_refs.clear();

  if (cand_count == 0U) {
    proactive_writeback_cold_dirty_l2(exclude_ids);
    return;
  }

  reap_failed_prefetches();
  if (!in_flight_launches_.empty()) {
    (void)retire_completed_gpu_launches(false);
  }
  if (!nvme_prefetcher_.enabled()) {
    pf_miss_streak_ = 0U;
    nvme_prefetcher_.start(nvme_supervisor_, view_id_.daemon_incarnation, process_session_id_,
                           nvme_prefetch_slots_, &Session::notify_spiller_demand_zero,
                           &nvme_spiller_);
    if (!nvme_prefetcher_.enabled()) {
      proactive_writeback_cold_dirty_l2(exclude_ids);
      return;
    }
  }
  // Protect next-step predictions of sibling active streams from stale-slot eviction
  // even when skip_stride_topup or skip_large_stride_topup suppresses extra enqueues.
  if (active_stream_count > 1U) {
    const auto* raw_entries = objects_.raw_entries();
    const std::size_t raw_size = objects_.raw_size();
    for (const StrideStream& s : stride_streams_) {
      if (!s.valid || s.streak < 1U || s.stride == 0 ||
          (stride_clock_ - s.lru) >= static_cast<std::uint64_t>(kStrideStreamCount)) {
        continue;
      }
      if (group_markov_matched && s.arg_slot < 64U &&
          (markov_covered_arg_slots & (UINT64_C(1) << s.arg_slot)) != 0U) {
        continue;
      }
      const std::int64_t pred_i64 = static_cast<std::int64_t>(s.last_idx) + s.stride;
      if (pred_i64 < 0 || static_cast<std::size_t>(pred_i64) >= raw_size) {
        continue;
      }
      const auto& raw = raw_entries[static_cast<std::size_t>(pred_i64)];
      if (raw.occupied && raw.value != nullptr && raw.value->alive &&
          keep_count < keep_ids.size() && !is_in_keep(raw.value->id)) {
        bool stride_compat = true;
        if (raw.value->l3_confirmed_stride != 0) {
          const std::int64_t s_abs = (s.stride < 0) ? -s.stride : s.stride;
          const std::int64_t o_abs =
              (raw.value->l3_confirmed_stride < 0)
                  ? -static_cast<std::int64_t>(raw.value->l3_confirmed_stride)
                  : static_cast<std::int64_t>(raw.value->l3_confirmed_stride);
          stride_compat = (s_abs == o_abs);
        }
        if (stride_compat) {
          keep_ids[keep_count++] = raw.value->id;
        }
      }
    }
  }
  enqueue_prefetch_candidates(
      std::span<const PrefetchCandidate>(candidates.data(), cand_count),
      std::span<const std::uint64_t>(keep_ids.data(), keep_count), exclude_ids,
      active_stream_count, std::min<std::size_t>(nvme_prefetcher_.max_slots(), effective_max_slots),
      just_launched_async ? std::size_t{1U} : std::size_t{0U},
      /*allow_stale_evict=*/had_cur_targets, pure_ro_streaming);

  std::array<std::uint64_t, 16U + kKeepIdsCapacity> wb_exclude{};
  std::size_t wb_exclude_count = 0U;
  for (std::uint64_t id : exclude_ids) {
    if (wb_exclude_count < wb_exclude.size()) {
      wb_exclude[wb_exclude_count++] = id;
    }
  }
  for (std::size_t k = 0U; k < keep_count && wb_exclude_count < wb_exclude.size(); ++k) {
    wb_exclude[wb_exclude_count++] = keep_ids[k];
  }
  proactive_writeback_cold_dirty_l2(
      std::span<const std::uint64_t>(wb_exclude.data(), wb_exclude_count));
}

void Session::record_prefetch_cancels(std::uint64_t cancels, bool trigger_cooldown) noexcept {
  if (cancels == 0U) {
    return;
  }
  tier_stats_.l3_prefetch_cancels += cancels;
  if (!trigger_cooldown) {
    return;
  }
  pf_window_cancels_ += cancels;
  pf_pure_ro_clean_streak_ = 0U;
  if (cancels >= UINT64_C(4) ||
      (pf_window_enqueued_ >= UINT64_C(16) &&
       pf_window_cancels_ * UINT64_C(10) >= pf_window_enqueued_)) {
    pf_wide_cooldown_enqueues_ = UINT64_C(64) * pf_wide_backoff_mult_;
    pf_wide_backoff_mult_ =
        std::min<std::uint64_t>(pf_wide_backoff_mult_ * UINT64_C(2), UINT64_C(4));
    pf_window_enqueued_ = 0U;
    pf_window_cancels_ = 0U;
  }
}

std::size_t Session::effective_wide_prefetch_cap(std::size_t max_slots,
                                                 bool pure_ro_streaming) const noexcept {
  constexpr std::uint64_t kWidePrefetchMinL2Bytes =
      UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024);
  if (pure_ro_streaming && nvme_policy_.l2_budget_bytes >= kWidePrefetchMinL2Bytes &&
      pf_wide_cooldown_enqueues_ == 0U) {
    // Reserve 80 MiB (4 x 16 MiB pinned in-flight launches + x/y/scratch) so wide
    // lookahead never overflows L2 (12*16 + 4*16 + 4 = 260 > 256 MiB -> s2_ro cancels).
    constexpr std::uint64_t kPureRoLaunchHeadroomBytes =
        UINT64_C(80) * UINT64_C(1024) * UINT64_C(1024);
    constexpr std::uint64_t kPureRoSlotBytes =
        UINT64_C(16) * UINT64_C(1024) * UINT64_C(1024);
    const std::size_t budget_safe_slots =
        (nvme_policy_.l2_budget_bytes > kPureRoLaunchHeadroomBytes)
            ? std::max<std::size_t>(
                  NvmePrefetcher::kDefaultMaxDmaReaders,
                  static_cast<std::size_t>(
                      (nvme_policy_.l2_budget_bytes - kPureRoLaunchHeadroomBytes) /
                      kPureRoSlotBytes))
            : NvmePrefetcher::kDefaultMaxDmaReaders;
    return std::min<std::size_t>(max_slots, budget_safe_slots);
  }
  return std::min<std::size_t>(max_slots, NvmePrefetcher::kDefaultMaxDmaReaders);
}

void Session::invalidate_object_prefetch(std::uint64_t object_id,
                                         std::uint32_t generation,
                                         bool trigger_cooldown,
                                         bool prune_markov_on_discard,
                                         bool* out_had_cancel) noexcept {
  if (out_had_cancel != nullptr) {
    *out_had_cancel = false;
  }
  if (nvme_prefetcher_.active_slot_count() == 0U) {
    return;
  }
  std::array<L2SlabPool::Entry, NvmePrefetcher::kMaxSlots> reclaimed{};
  std::size_t count = 0U;
  std::uint64_t cancels = 0U;
  std::uint64_t queued_evicts = 0U;
  std::array<LaunchGroupKey, NvmePrefetcher::kMaxSlots> cancelled_keys{};
  std::size_t cancelled_key_count = 0U;
  nvme_prefetcher_.invalidate(object_id, generation, reclaimed, count, cancels, &queued_evicts,
                              prune_markov_on_discard ? &cancelled_keys : nullptr,
                              prune_markov_on_discard ? &cancelled_key_count : nullptr);
  if (out_had_cancel != nullptr && cancels > 0U) {
    *out_had_cancel = true;
  }
  tier_stats_.l3_prefetch_queued_evicts += queued_evicts;
  if (prune_markov_on_discard) {
    for (std::size_t ki = 0U; ki < cancelled_key_count; ++ki) {
      launch_group_markov_.prune_target(cancelled_keys[ki], object_id);
    }
  }
  record_prefetch_cancels(cancels, trigger_cooldown);
  for (std::size_t i = 0U; i < count; ++i) {
    recycle_l2_entry(std::move(reclaimed[i]));
  }
}

void Session::shutdown_prefetcher() noexcept { nvme_prefetcher_.shutdown(); }

void Session::reap_detached_spill_entries() noexcept {
  if (nvme_spiller_.detached_entry_count() == 0U) {
    return;
  }
  nvme_spiller_.reap_detached_entries(scratch_detached_entries_);
  for (auto& e : scratch_detached_entries_) {
    recycle_l2_entry(std::move(e));
  }
  scratch_detached_entries_.clear();
}

void Session::apply_completed_spill(CompletedSpill& cs, bool* out_any_failed) noexcept {
  Object* obj = find(cs.object_id);
  if (obj != nullptr && obj->alive &&
      static_cast<std::uint32_t>(obj->generation) == cs.object_generation) {
    obj->nvme_spill_in_flight = false;
    obj->nvme_spill_stale = false;
    if (cs.was_borrowed_comp) {
      if (cs.entry.slab.valid() || cs.entry.device_buffer.valid()) {
        recycle_l2_entry(std::move(cs.entry));
      }
      if (cs.comp_slab.valid()) {
        L2SlabPool::Entry unreg_rec;
        unreg_rec.slab = std::move(cs.comp_slab);
        recycle_l2_entry(std::move(unreg_rec));
      }
      if (!cs.was_stale_write) {
        if (cs.succeeded) {
          obj->nvme_spilled = true;
          obj->nvme_dirty = false;
          obj->nvme_zero_backed = false;
          obj->nvme_stored_bytes = cs.stored_bytes;
          ++tier_stats_.l3_spills;
          ++tier_stats_.async_spills;
        } else {
          if (out_any_failed != nullptr) {
            *out_any_failed = true;
          }
          obj->nvme_dirty = true;
        }
      }
      return;
    }
    if (cs.was_borrowed) {
      // Object already owns its intact RAM slab in kL2ZeroCopy; just finalize NVMe status.
      // Never call record_first_spill_markov here: multi-threaded spill completion order is
      // non-deterministic and would scramble sequential l3_markov_next_id chains.
      if (cs.succeeded) {
        obj->nvme_spilled = true;
        obj->nvme_dirty = false;
        obj->nvme_zero_backed = false;
        obj->nvme_stored_bytes = cs.stored_bytes;
        ++tier_stats_.l3_spills;
        ++tier_stats_.async_spills;
      } else {
        if (out_any_failed != nullptr) {
          *out_any_failed = true;
        }
        obj->nvme_dirty = true;
      }
      return;
    }
    if (cs.succeeded) {
      obj->nvme_spilled = true;
      obj->nvme_dirty = false;
      obj->nvme_zero_backed = false;
      obj->nvme_stored_bytes = cs.stored_bytes;
      ++tier_stats_.l3_spills;
      ++tier_stats_.async_spills;
      if (cs.detached_comp) {
        L2SlabPool::Entry unreg_rec;
        unreg_rec.slab = std::move(cs.comp_slab);
        recycle_l2_entry(std::move(unreg_rec));
      } else {
        recycle_l2_entry(std::move(cs.entry));
      }
    } else {
      // Failed spill: restore intact RAM slab back onto obj (kL2ZeroCopy, nvme_dirty = true) — NO DATA LOSS!
      if (out_any_failed != nullptr) {
        *out_any_failed = true;
      }
      const std::uint64_t sz = obj->logical_byte_size;
      if (obj->memory_tier == MemoryTier::kL3Nvme) {
        l3_used_bytes_ = (l3_used_bytes_ >= sz) ? (l3_used_bytes_ - sz) : 0U;
        l2_used_bytes_ += sz;
      }
      if (cs.detached_comp && cs.comp_slab.valid()) {
        L2SlabPool::Entry restored;
        if (acquire_l2_entry(sz, restored, /*prefer_registered=*/false, /*register_now=*/false) &&
            restored.slab.valid()) {
          if (cs.precomp_ready && nvme_supervisor_ != nullptr) {
            (void)nvme_supervisor_->decompress_chunk(cs.comp_slab.data(), cs.comp_bytes,
                                                     restored.slab.data(), sz);
          } else {
            std::memcpy(restored.slab.data(), cs.comp_slab.data(), static_cast<std::size_t>(sz));
          }
          L2SlabPool::Entry unreg_rec;
          unreg_rec.slab = std::move(cs.comp_slab);
          recycle_l2_entry(std::move(unreg_rec));
          obj->l2_host_slab = std::move(restored.slab);
          obj->device_buffer = std::move(restored.device_buffer);
        } else {
          obj->l2_host_slab = std::move(cs.comp_slab);
          obj->device_buffer.reset();
        }
      } else {
        if (!cs.entry.device_buffer.valid() && cs.entry.slab.valid()) {
          (void)register_l2_slab(cs.entry.slab, cs.entry.device_buffer);
        }
        obj->l2_host_slab = std::move(cs.entry.slab);
        obj->device_buffer = std::move(cs.entry.device_buffer);
      }
      obj->memory_tier = MemoryTier::kL2ZeroCopy;
      obj->nvme_dirty = true;
      bump_objects_mutation_epoch();
      track_l2_enter(obj);
    }
  } else if (!cs.was_borrowed) {
    if (cs.entry.slab.valid() || cs.entry.device_buffer.valid()) {
      recycle_l2_entry(std::move(cs.entry));
    }
    if (cs.comp_slab.valid()) {
      L2SlabPool::Entry unreg_rec;
      unreg_rec.slab = std::move(cs.comp_slab);
      recycle_l2_entry(std::move(unreg_rec));
    }
  }
}

void Session::reap_completed_spills(bool* out_any_failed) noexcept {
  reap_detached_spill_entries();
  if (nvme_spiller_.completed_slot_count() == 0U) {
    return;
  }
  constexpr std::size_t kReapChunk = 64U;
  std::array<CompletedSpill, kReapChunk> completed{};
  for (;;) {
    std::size_t count = 0U;
    nvme_spiller_.reap_completed(completed, count);
    if (count == 0U) {
      break;
    }
    for (std::size_t i = 0U; i < count; ++i) {
      apply_completed_spill(completed[i], out_any_failed);
      completed[i].entry.reset();
      completed[i].comp_slab.reset();
    }
    if (count < kReapChunk || nvme_spiller_.completed_slot_count() == 0U) {
      break;
    }
  }
}

bool Session::wait_and_reap_one_spill(bool* out_any_failed,
                                      std::uint64_t wake_if_free_bytes) noexcept {
  reap_detached_spill_entries();
  CompletedSpill cs;
  bool woke_free = false;
  if (!nvme_spiller_.wait_one_completed(cs, &Session::flush_gpu_before_nvme_wait, this,
                                        wake_if_free_bytes, &woke_free)) {
    return false;
  }
  if (!woke_free) {
    apply_completed_spill(cs, out_any_failed);
  }
  return true;
}

void Session::shutdown_spiller() noexcept {
  nvme_spiller_.stop_worker();
  reap_completed_spills();
  nvme_spiller_.clear_remaining_slots();
}

void Session::evict_l1_to_l2(std::uint64_t needed_bytes, std::uint64_t exclude_id) noexcept {
  if (!nvme_tier_enabled_) {
    return;
  }
  const std::uint64_t l1_budget = nvme_policy_.l1_budget_bytes;
  if (needed_bytes > l1_budget) {
    return;
  }
  const std::uint64_t target_used = l1_budget - needed_bytes;
  if (l1_used_bytes_ <= target_used) {
    return;
  }
  if (!in_flight_launches_.empty()) {
    (void)retire_completed_gpu_launches(false);
  }
  bool synced_for_victim = false;
  const std::uint64_t large_threshold = l1_budget / UINT64_C(4);
  const std::uint64_t small_threshold = l1_budget / UINT64_C(8);
  while (l1_used_bytes_ > target_used) {
    Object* cold_large_victim = nullptr;
    Object* medium_victim = nullptr;
    Object* cold_small_victim = nullptr;
    Object* hot_large_victim = nullptr;
    Object* hot_small_victim = nullptr;
    for (Object* obj : l1_resident_objects_) {
      if (obj == nullptr || !obj->alive || obj->kind != ObjectKind::kDeviceMemory ||
          obj->id == exclude_id || obj->memory_tier != MemoryTier::kL1Gpu ||
          obj->tier_pin_count != 0U || obj->logical_byte_size < nvme_policy_.min_tier_bytes ||
          !obj->device_buffer.valid() || obj->device_buffer.mapped_ptr() == nullptr) {
        continue;
      }
      const bool recently_touched =
          (obj->tier_last_touch_tick <= tier_clock_) &&
          ((tier_clock_ - obj->tier_last_touch_tick) < UINT64_C(16));
      if (obj->logical_byte_size > large_threshold) {
        const bool recently_hot_ro =
            recently_touched && (obj->tier_touch_count >= 2U) &&
            (obj->tier_lru_tick == obj->tier_last_touch_tick);
        if (recently_hot_ro) {
          if (hot_large_victim == nullptr || obj->tier_lru_tick < hot_large_victim->tier_lru_tick) {
            hot_large_victim = obj;
          }
        } else {
          if (cold_large_victim == nullptr ||
              obj->tier_lru_tick < cold_large_victim->tier_lru_tick) {
            cold_large_victim = obj;
          }
        }
      } else if (obj->logical_byte_size > small_threshold) {
        if (medium_victim == nullptr || obj->tier_lru_tick < medium_victim->tier_lru_tick) {
          medium_victim = obj;
        }
      } else if (recently_touched && obj->tier_touch_count >= 4U) {
        if (hot_small_victim == nullptr || obj->tier_lru_tick < hot_small_victim->tier_lru_tick) {
          hot_small_victim = obj;
        }
      } else {
        if (cold_small_victim == nullptr || obj->tier_lru_tick < cold_small_victim->tier_lru_tick) {
          cold_small_victim = obj;
        }
      }
    }
    Object* victim =
        (cold_large_victim != nullptr)
            ? cold_large_victim
            : ((medium_victim != nullptr)
                   ? medium_victim
                   : ((cold_small_victim != nullptr)
                          ? cold_small_victim
                          : ((hot_large_victim != nullptr) ? hot_large_victim
                                                           : hot_small_victim)));
    if (victim == nullptr) {
      if (!in_flight_launches_.empty() && retire_oldest_in_flight_launch()) {
        synced_for_victim = true;
        continue;
      }
      break;
    }
    if (!synced_for_victim) {
      ++tier_stats_.zero_sync_evicts;
    }
    synced_for_victim = false;
    const std::uint64_t sz = victim->logical_byte_size;
    evict_l2_to_l3(sz, exclude_id);
    L2SlabPool::Entry entry;
    if (!acquire_l2_entry(sz, entry, /*prefer_registered=*/false, /*register_now=*/false)) {
      break;
    }
    peer_copy_pool_.copy_local(entry.slab.data(), victim->device_buffer.mapped_ptr(),
                               static_cast<std::size_t>(sz));
    victim->device_buffer.reset();
    victim->l2_host_slab = std::move(entry.slab);
    victim->device_buffer = std::move(entry.device_buffer);
    victim->memory_tier = MemoryTier::kL2ZeroCopy;
    victim->tier_touch_count = 0U;
    victim->l1_demote_tick = tier_clock_;
    l1_used_bytes_ = (l1_used_bytes_ >= sz) ? (l1_used_bytes_ - sz) : 0U;
    l2_used_bytes_ += sz;
    track_l1_exit(victim);
    track_l2_enter(victim);
  }
}

void Session::evict_l2_to_l3(std::uint64_t needed_bytes, std::uint64_t exclude_id) noexcept {
  if (!nvme_tier_enabled_ || nvme_supervisor_ == nullptr) {
    return;
  }
  reap_completed_spills();
  reap_failed_prefetches();
  const std::uint64_t l2_budget = nvme_policy_.l2_budget_bytes;
  const std::uint64_t target_used = (needed_bytes < l2_budget) ? (l2_budget - needed_bytes) : 0U;
  if (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() <= target_used) {
    return;
  }
  if (!in_flight_launches_.empty()) {
    (void)retire_completed_gpu_launches(false);
  }
  bool synced_for_victim = false;
  bool saw_spill_failure = false;
  while (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() > target_used) {
    reap_completed_spills(&saw_spill_failure);
    const bool spiller_full =
        nvme_async_spill_enabled_ && nvme_spiller_.enabled() && !nvme_spiller_.has_free_slot();
    // Prefer unpinned clean L2 victims (0-byte I/O) first, then in-flight proactive
    // writebacks via promote_borrowed_to_evict (0 wait, 0 new spill slots), then dirty spills;
    // within each class prefer peer-sized victims (>= rem_needed).
    const std::uint64_t rem_needed =
        (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() > target_used)
            ? (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() - target_used)
            : 0U;
    Object* lru_victim = nullptr;
    Object* sized_dirty_victim = nullptr;
    Object* borrowed_victim = nullptr;
    Object* sized_borrowed_victim = nullptr;
    Object* stale_borrowed_victim = nullptr;
    Object* sized_stale_borrowed_victim = nullptr;
    Object* clean_victim = nullptr;
    Object* sized_clean_victim = nullptr;
    for (Object* obj : l2_resident_objects_) {
      if (obj == nullptr || !obj->alive || obj->kind != ObjectKind::kDeviceMemory ||
          obj->id == exclude_id || obj->memory_tier != MemoryTier::kL2ZeroCopy ||
          obj->tier_pin_count != 0U ||
          obj->logical_byte_size < nvme_policy_.min_tier_bytes ||
          !obj->l2_host_slab.valid()) {
        continue;
      }
      const bool is_clean = !obj->nvme_spill_in_flight && obj->nvme_spilled && !obj->nvme_dirty;
      if (saw_spill_failure && !is_clean) {
        continue;
      }
      const bool meets_size = (obj->logical_byte_size >= rem_needed);
      if (is_clean) {
        if (clean_victim == nullptr || obj->tier_lru_tick < clean_victim->tier_lru_tick) {
          clean_victim = obj;
        }
        if (meets_size &&
            (sized_clean_victim == nullptr ||
             obj->tier_lru_tick < sized_clean_victim->tier_lru_tick)) {
          sized_clean_victim = obj;
        }
      } else if (obj->nvme_spill_in_flight && !obj->nvme_spill_stale) {
        if (borrowed_victim == nullptr || obj->tier_lru_tick < borrowed_victim->tier_lru_tick) {
          borrowed_victim = obj;
        }
        if (meets_size &&
            (sized_borrowed_victim == nullptr ||
             obj->tier_lru_tick < sized_borrowed_victim->tier_lru_tick)) {
          sized_borrowed_victim = obj;
        }
      } else if (obj->nvme_spill_in_flight) {
        if (stale_borrowed_victim == nullptr ||
            obj->tier_lru_tick < stale_borrowed_victim->tier_lru_tick) {
          stale_borrowed_victim = obj;
        }
        if (meets_size &&
            (sized_stale_borrowed_victim == nullptr ||
             obj->tier_lru_tick < sized_stale_borrowed_victim->tier_lru_tick)) {
          sized_stale_borrowed_victim = obj;
        }
      } else {
        if (meets_size &&
            (sized_dirty_victim == nullptr ||
             obj->tier_lru_tick < sized_dirty_victim->tier_lru_tick)) {
          sized_dirty_victim = obj;
        }
        if (lru_victim == nullptr || obj->tier_lru_tick < lru_victim->tier_lru_tick) {
          lru_victim = obj;
        }
      }
    }
    (void)spiller_full;
    Object* victim =
        (sized_clean_victim != nullptr)
            ? sized_clean_victim
            : ((sized_borrowed_victim != nullptr)
                   ? sized_borrowed_victim
                   : ((clean_victim != nullptr)
                          ? clean_victim
                          : ((borrowed_victim != nullptr)
                                 ? borrowed_victim
                                 : ((sized_dirty_victim != nullptr)
                                        ? sized_dirty_victim
                                        : ((lru_victim != nullptr)
                                               ? lru_victim
                                               : ((sized_stale_borrowed_victim != nullptr)
                                                      ? sized_stale_borrowed_victim
                                                      : stale_borrowed_victim))))));
    if (victim == nullptr) {
      if (!in_flight_launches_.empty() && retire_oldest_in_flight_launch()) {
        synced_for_victim = true;
        continue;
      }
      if (nvme_prefetcher_.active_slot_count() > 0U) {
        L2SlabPool::Entry evicted_entry;
        std::uint64_t cancels = 0U;
        std::uint64_t queued_evicts = 0U;
        if (nvme_prefetcher_.evict_one_slot(evicted_entry, cancels,
                                            &Session::flush_gpu_before_nvme_wait, this,
                                            &queued_evicts)) {
          tier_stats_.l3_prefetch_queued_evicts += queued_evicts;
          record_prefetch_cancels(cancels);
          recycle_l2_entry(std::move(evicted_entry));
          continue;
        }
      }
      break;
    }
    if (!synced_for_victim) {
      ++tier_stats_.zero_sync_evicts;
    }
    synced_for_victim = false;
    const std::uint64_t sz = victim->logical_byte_size;
    if (sz >= std::max<std::uint64_t>(nvme_policy_.min_tier_bytes,
                                      nvme_policy_.l2_budget_bytes / UINT64_C(16))) {
      has_large_tiered_objects_ = true;
    }
    if (!victim->nvme_spill_in_flight && victim->nvme_spilled && !victim->nvme_dirty) {
      L2SlabPool::Entry recycled;
      recycled.slab = std::move(victim->l2_host_slab);
      recycled.device_buffer = std::move(victim->device_buffer);
      victim->memory_tier = MemoryTier::kL3Nvme;
      track_l2_exit(victim);
      l2_used_bytes_ = (l2_used_bytes_ >= sz) ? (l2_used_bytes_ - sz) : 0U;
      l3_used_bytes_ += sz;
      ++tier_stats_.l3_clean_evicts;
      recycle_l2_entry(std::move(recycled));
      continue;
    }
    if (victim->nvme_spill_in_flight) {
      invalidate_object_prefetch(victim->id, static_cast<std::uint32_t>(victim->generation));
      L2SlabPool::Entry spill_entry;
      spill_entry.slab = std::move(victim->l2_host_slab);
      spill_entry.device_buffer = std::move(victim->device_buffer);
      bool already_done = false;
      bool wrote_ok = false;
      bool stale_drained = false;
      std::uint32_t stored_bytes = 0U;
      AnonymousHostSlab reclaimed_comp_slab;
      if (nvme_spiller_.promote_borrowed_to_evict(
              victim->id, static_cast<std::uint32_t>(victim->generation), spill_entry,
              already_done, wrote_ok, &stored_bytes, can_keep_spill_registered(),
              &reclaimed_comp_slab, &stale_drained, &Session::flush_gpu_before_nvme_wait, this)) {
        if (reclaimed_comp_slab.valid()) {
          L2SlabPool::Entry unreg_rec;
          unreg_rec.slab = std::move(reclaimed_comp_slab);
          recycle_l2_entry(std::move(unreg_rec));
        }
        if (stale_drained) {
          victim->l2_host_slab = std::move(spill_entry.slab);
          victim->device_buffer = std::move(spill_entry.device_buffer);
          victim->nvme_spill_in_flight = false;
          victim->nvme_spill_stale = false;
          victim->nvme_dirty = true;
          continue;
        }
        if (!already_done) {
          if (spill_entry.slab.valid() || spill_entry.device_buffer.valid()) {
            recycle_l2_entry(std::move(spill_entry));
          }
          record_first_spill_markov(*victim);
          victim->memory_tier = MemoryTier::kL3Nvme;
          victim->nvme_spill_in_flight = true;
          victim->nvme_spill_stale = false;
          track_l2_exit(victim);
          l2_used_bytes_ = (l2_used_bytes_ >= sz) ? (l2_used_bytes_ - sz) : 0U;
          l3_used_bytes_ += sz;
          continue;
        }
        if (wrote_ok) {
          record_first_spill_markov(*victim);
          victim->nvme_spill_in_flight = false;
          victim->nvme_spill_stale = false;
          victim->nvme_spilled = true;
          victim->nvme_dirty = false;
          victim->nvme_zero_backed = false;
          victim->nvme_stored_bytes = stored_bytes;
          victim->memory_tier = MemoryTier::kL3Nvme;
          track_l2_exit(victim);
          l2_used_bytes_ = (l2_used_bytes_ >= sz) ? (l2_used_bytes_ - sz) : 0U;
          l3_used_bytes_ += sz;
          ++tier_stats_.l3_spills;
          ++tier_stats_.async_spills;
          recycle_l2_entry(std::move(spill_entry));
          continue;
        }
        // Proactive writeback failed: keep intact RAM slab on victim — ZERO DATA LOSS!
        victim->l2_host_slab = std::move(spill_entry.slab);
        victim->device_buffer = std::move(spill_entry.device_buffer);
        victim->nvme_spill_in_flight = false;
        victim->nvme_spill_stale = false;
        victim->nvme_dirty = true;
        saw_spill_failure = true;
        continue;
      }
      victim->l2_host_slab = std::move(spill_entry.slab);
      victim->device_buffer = std::move(spill_entry.device_buffer);
      reap_completed_spills(&saw_spill_failure);
      if (victim->nvme_spill_in_flight) {
        break;
      }
      continue;
    }

    invalidate_object_prefetch(victim->id, static_cast<std::uint32_t>(victim->generation));
    if (sz >= kZeroElisionMinBytes &&
        peer_copy_pool_.is_all_zero(victim->l2_host_slab.data(), static_cast<std::size_t>(sz))) {
      if (victim->nvme_spilled && !victim->nvme_zero_backed) {
        nvme_supervisor_->erase_tensor(view_id_.daemon_incarnation, process_session_id_, victim->id,
                                       static_cast<std::uint32_t>(victim->generation), sz);
      }
      victim->nvme_zero_backed = true;
      victim->nvme_spilled = true;
      victim->nvme_dirty = false;
      victim->nvme_stored_bytes = 0U;
      ++tier_stats_.nvme_zero_elided_writes;
      L2SlabPool::Entry recycled;
      recycled.slab = std::move(victim->l2_host_slab);
      recycled.device_buffer = std::move(victim->device_buffer);
      victim->memory_tier = MemoryTier::kL3Nvme;
      track_l2_exit(victim);
      l2_used_bytes_ = (l2_used_bytes_ >= sz) ? (l2_used_bytes_ - sz) : 0U;
      l3_used_bytes_ += sz;
      recycle_l2_entry(std::move(recycled));
      continue;
    }
    if (nvme_async_spill_enabled_) {
      if (!nvme_spiller_.enabled()) {
        nvme_spiller_.start(nvme_supervisor_, view_id_.daemon_incarnation, process_session_id_,
                            NvmeSpiller::kMaxSlots, &last_l3_read_ns_,
                            nvme_prefetcher_.in_flight_counter(),
                            nvme_prefetcher_.demand_wait_counter(),
                            nvme_policy_.l2_budget_bytes >= kLargeL2BudgetThresholdBytes);
      }
      if (nvme_spiller_.enabled()) {
        while (!nvme_spiller_.has_free_slot(sz)) {
          reap_completed_spills(&saw_spill_failure);
          if (nvme_spiller_.has_free_slot(sz)) {
            break;
          }
          if (!wait_and_reap_one_spill(&saw_spill_failure, sz)) {
            break;
          }
        }
        if (saw_spill_failure) {
          break;
        }
        if (enqueue_dirty_l2_spill(*victim, sz)) {
          record_first_spill_markov(*victim);
          victim->memory_tier = MemoryTier::kL3Nvme;
          victim->nvme_spill_in_flight = true;
          victim->nvme_spill_stale = false;
          track_l2_exit(victim);
          l2_used_bytes_ = (l2_used_bytes_ >= sz) ? (l2_used_bytes_ - sz) : 0U;
          l3_used_bytes_ += sz;
          continue;
        }
      }
    }

    flush_gpu_batch_if_dirty();
    const std::uint64_t wt0 = monotonic_time_ns();
    std::uint32_t stored_bytes = 0U;
    const bool put_ok = nvme_supervisor_->put_tensor(
        view_id_.daemon_incarnation, process_session_id_, victim->id,
        static_cast<std::uint32_t>(victim->generation), victim->l2_host_slab.data(), sz,
        &stored_bytes);
    tier_stats_.nvme_write_ns += monotonic_time_ns() - wt0;
    if (!put_ok) {
      break;
    }
    record_first_spill_markov(*victim);
    victim->nvme_spilled = true;
    victim->nvme_dirty = false;
    victim->nvme_zero_backed = false;
    victim->nvme_stored_bytes = stored_bytes;
    ++tier_stats_.l3_spills;
    L2SlabPool::Entry recycled;
    recycled.slab = std::move(victim->l2_host_slab);
    recycled.device_buffer = std::move(victim->device_buffer);
    victim->memory_tier = MemoryTier::kL3Nvme;
    track_l2_exit(victim);
    l2_used_bytes_ = (l2_used_bytes_ >= sz) ? (l2_used_bytes_ - sz) : 0U;
    l3_used_bytes_ += sz;
    recycle_l2_entry(std::move(recycled));
  }
}

void Session::proactive_writeback_cold_dirty_l2(std::span<const std::uint64_t> exclude_ids,
                                                bool bulk_cold_load) noexcept {
  if (!nvme_tier_enabled_ || observer_ || nvme_supervisor_ == nullptr ||
      !nvme_async_spill_enabled_) {
    return;
  }
  reap_completed_spills();
  const std::uint64_t l2_budget = nvme_policy_.l2_budget_bytes;
  if (l2_budget == 0U) {
    return;
  }
  const std::uint64_t occupancy = l2_used_bytes_ + nvme_prefetcher_.reserved_bytes();
  const std::uint64_t occ_threshold =
      bulk_cold_load ? (l2_budget / UINT64_C(4)) : ((l2_budget / UINT64_C(4)) * UINT64_C(3));
  if (occupancy < occ_threshold) {
    return;
  }
  const std::size_t max_spill_slots =
      nvme_spiller_.enabled() ? nvme_spiller_.max_slots() : NvmeSpiller::kMaxSlots;
  const std::size_t reserved_urgent_slots = std::max<std::size_t>(
      std::size_t{2U}, std::min<std::size_t>(std::size_t{16U}, max_spill_slots / std::size_t{4U}));
  if (max_spill_slots <= reserved_urgent_slots) {
    return;
  }
  const std::size_t proactive_limit = max_spill_slots - reserved_urgent_slots;
  if (nvme_spiller_.enabled() && nvme_spiller_.active_slot_count() >= proactive_limit) {
    return;
  }

  auto is_excluded = [&](std::uint64_t id) noexcept -> bool {
    for (std::uint64_t ex : exclude_ids) {
      if (ex == id) {
        return true;
      }
    }
    return false;
  };

  std::uint64_t unpinned_dirty_bytes = 0U;
  std::array<Object*, 4U> coldest{nullptr, nullptr, nullptr, nullptr};
  const std::uint64_t large_slab_threshold = l2_budget / UINT64_C(16);
  const std::uint64_t cur_clock = tier_clock_;
  constexpr std::uint64_t kColdSmallIdleTicks = UINT64_C(64);
  auto is_colder = [large_slab_threshold, cur_clock](const Object* a,
                                                     const Object* b) noexcept -> bool {
    const bool a_prio = (a->logical_byte_size >= large_slab_threshold) ||
                        (cur_clock >= a->tier_last_touch_tick &&
                         (cur_clock - a->tier_last_touch_tick) >= kColdSmallIdleTicks);
    const bool b_prio = (b->logical_byte_size >= large_slab_threshold) ||
                        (cur_clock >= b->tier_last_touch_tick &&
                         (cur_clock - b->tier_last_touch_tick) >= kColdSmallIdleTicks);
    if (a_prio != b_prio) {
      return a_prio;
    }
    if (a->tier_lru_tick != b->tier_lru_tick) {
      return a->tier_lru_tick < b->tier_lru_tick;
    }
    return a->tier_last_touch_tick < b->tier_last_touch_tick;
  };
  for (Object* obj : l2_resident_objects_) {
    if (obj == nullptr || !obj->alive || obj->kind != ObjectKind::kDeviceMemory ||
        obj->memory_tier != MemoryTier::kL2ZeroCopy || obj->tier_pin_count != 0U ||
        obj->nvme_spill_in_flight || (!obj->nvme_dirty && obj->nvme_spilled) ||
        obj->logical_byte_size < nvme_policy_.min_tier_bytes || !obj->l2_host_slab.valid() ||
        obj->device_buffer.valid()) {
      continue;
    }
    const bool is_small = (obj->logical_byte_size < large_slab_threshold);
    if (is_small &&
        (obj->nvme_mutated_after_spill || obj->nvme_spilled || obj->tier_touch_count >= 2U)) {
      continue;
    }
    const std::uint64_t idle_ticks =
        (cur_clock >= obj->tier_last_touch_tick) ? (cur_clock - obj->tier_last_touch_tick) : 0U;
    if (is_small && idle_ticks < kColdSmallIdleTicks) {
      continue;
    }
    unpinned_dirty_bytes += obj->logical_byte_size;
    if (is_excluded(obj->id)) {
      continue;
    }
    const std::uint64_t min_idle_ticks =
        is_small ? kColdSmallIdleTicks : (bulk_cold_load ? UINT64_C(1) : UINT64_C(2));
    if (cur_clock < obj->tier_last_touch_tick || idle_ticks < min_idle_ticks) {
      continue;
    }
    for (std::size_t pos = 0U; pos < coldest.size(); ++pos) {
      if (coldest[pos] == nullptr || is_colder(obj, coldest[pos])) {
        for (std::size_t shift = coldest.size() - 1U; shift > pos; --shift) {
          coldest[shift] = coldest[shift - 1U];
        }
        coldest[pos] = obj;
        break;
      }
    }
  }
  if (unpinned_dirty_bytes < (l2_budget / UINT64_C(4)) || coldest[0] == nullptr) {
    return;
  }
  for (Object* obj : coldest) {
    if (obj == nullptr) {
      break;
    }
    const std::uint64_t osz = obj->logical_byte_size;
    if (osz >= kZeroElisionMinBytes &&
        peer_copy_pool_.is_all_zero(obj->l2_host_slab.data(), static_cast<std::size_t>(osz))) {
      invalidate_object_prefetch(obj->id, static_cast<std::uint32_t>(obj->generation));
      if (obj->nvme_spilled && !obj->nvme_zero_backed) {
        nvme_supervisor_->erase_tensor(view_id_.daemon_incarnation, process_session_id_, obj->id,
                                       static_cast<std::uint32_t>(obj->generation), osz);
      }
      obj->nvme_zero_backed = true;
      obj->nvme_spilled = true;
      obj->nvme_dirty = false;
      obj->nvme_stored_bytes = 0U;
      ++tier_stats_.nvme_zero_elided_writes;
      continue;
    }
    if (!nvme_spiller_.enabled()) {
      nvme_spiller_.start(nvme_supervisor_, view_id_.daemon_incarnation, process_session_id_,
                          NvmeSpiller::kMaxSlots, &last_l3_read_ns_,
                          nvme_prefetcher_.in_flight_counter(),
                          nvme_prefetcher_.demand_wait_counter(),
                          nvme_policy_.l2_budget_bytes >= kLargeL2BudgetThresholdBytes);
      if (!nvme_spiller_.enabled()) {
        return;
      }
    }
    const std::uint64_t max_spill_bytes = nvme_spiller_.max_queued_spill_bytes();
    const std::uint64_t reserved_urgent_bytes = std::min<std::uint64_t>(
        UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024),
        std::max<std::uint64_t>(
            max_spill_bytes / UINT64_C(4),
            std::min<std::uint64_t>(UINT64_C(32) * UINT64_C(1024) * UINT64_C(1024),
                                    max_spill_bytes / UINT64_C(2))));
    if (nvme_spiller_.active_slot_count() >= proactive_limit ||
        (nvme_spiller_.active_slot_count() > 0U &&
         nvme_spiller_.active_bytes() + osz + reserved_urgent_bytes > max_spill_bytes)) {
      break;
    }
    if (nvme_spiller_.enqueue_writeback(obj->id, static_cast<std::uint32_t>(obj->generation), osz,
                                        obj->l2_host_slab.data())) {
      record_first_spill_markov(*obj);
      obj->nvme_spill_in_flight = true;
      obj->nvme_spill_stale = false;
    }
  }
}

mf_shared_status_v1 Session::ensure_object_resident(
    Object& object, bool for_write, bool discard_contents,
    DeferredPrefetch* out_deferred_prefetch, std::uint8_t arg_slot,
    bool multi_tensor_launch, bool for_gpu_launch) noexcept {
  if (out_deferred_prefetch != nullptr) {
    out_deferred_prefetch->valid = false;
  }
  if (!nvme_tier_enabled_ || object.kind != ObjectKind::kDeviceMemory ||
      object.memory_tier == MemoryTier::kNone) {
    return MF_SHARED_SUCCESS;
  }
  const bool suppress_predictors = multi_tensor_launch && (arg_slot == UINT8_C(255));
  reap_completed_spills();
  ++tier_clock_;
  object.tier_lru_tick = for_write ? (tier_clock_ + UINT64_C(8)) : tier_clock_;
  object.tier_last_touch_tick = tier_clock_;
  const bool was_lazy_alloc = object.nvme_lazy_alloc;
  const std::uint64_t saved_markov_next_id =
      (for_write && !was_lazy_alloc && !object.nvme_mutated_after_spill &&
       object.l3_markov_next_id != 0U)
          ? object.l3_markov_next_id
          : UINT64_C(0);
  if (for_write) {
    if (object.nvme_spill_in_flight && object.memory_tier == MemoryTier::kL2ZeroCopy) {
      // Wait for borrowed background O_DIRECT spill write to finish reading slab before mutating
      // (or mark borrowed_comp stale with 0 wait since object.l2_host_slab is disjoint!).
      bool wrote_ok = false;
      bool still_in_flight = false;
      std::uint32_t stored_bytes = 0U;
      AnonymousHostSlab reclaimed_comp_slab;
      if (nvme_spiller_.wait_borrowed_complete(
              object.id, static_cast<std::uint32_t>(object.generation), wrote_ok,
              &Session::flush_gpu_before_nvme_wait, this, &stored_bytes, &still_in_flight,
              &reclaimed_comp_slab)) {
        if (reclaimed_comp_slab.valid()) {
          L2SlabPool::Entry unreg_rec;
          unreg_rec.slab = std::move(reclaimed_comp_slab);
          recycle_l2_entry(std::move(unreg_rec));
        }
        object.nvme_spill_in_flight = still_in_flight;
        object.nvme_spill_stale = still_in_flight;
        if (!still_in_flight && wrote_ok) {
          object.nvme_spilled = true;
          object.nvme_stored_bytes = stored_bytes;
          ++tier_stats_.l3_spills;
          ++tier_stats_.async_spills;
        }
      } else {
        reap_completed_spills();
      }
    }
    if ((object.nvme_spilled || object.nvme_spill_in_flight) && !was_lazy_alloc) {
      object.nvme_mutated_after_spill = true;
      object.l3_markov_next_id = 0U;
      object.l3_markov_prev_id = 0U;
    }
    if (object.memory_tier != MemoryTier::kL3Nvme) {
      if (object.nvme_zero_backed) {
        object.nvme_zero_backed = false;
        object.nvme_spilled = false;
        object.nvme_stored_bytes = 0U;
      }
      object.nvme_lazy_alloc = false;
      object.nvme_dirty = true;
      if (for_gpu_launch) {
        object.nvme_gpu_transient = true;
        object.nvme_in_place_updated = false;
        object.nvme_seen_readonly_gpu = false;
      } else {
        object.nvme_gpu_transient = false;
        object.nvme_in_place_updated = false;
      }
      invalidate_object_prefetch(object.id, static_cast<std::uint32_t>(object.generation));
    }
  }
  if (object.memory_tier == MemoryTier::kL1Gpu) {
    ++tier_stats_.l1_hits;
    if (object.tier_touch_count < std::numeric_limits<std::uint32_t>::max()) {
      ++object.tier_touch_count;
    }
    return MF_SHARED_SUCCESS;
  }
  const std::uint64_t sz = object.logical_byte_size;
  if (object.memory_tier == MemoryTier::kL2ZeroCopy) {
    ++tier_stats_.l2_hits;
    ++object.tier_touch_count;
    // Anti-thrash Zipfian promotion: frequently reused unpinned tensors
    // (<= 50% of L1 budget, or <= 75% of L1 budget for hot read-only objects touched >= 4x
    // such as a 20 MiB activation pool in 32 MiB L1) migrate from L2 Zero-Copy into L1
    // HostCached BO with ZERO GPU sync, gated by global cooldown, per-object anti-bounce
    // cooldown, and an atomic cold-victim pre-check when eviction is required.
    // Large (>= 8 MiB) objects that were NVMe-spilled or mutated after spill cannot
    // speculatively promote to L1 unless touched >= 8x AND fitting within 3/4 of L1
    // without evicting any hot L1 objects.
    // Hot multi-touch small blocks (<= min(2 MiB, l1_budget/8), e.g. step_ptr in
    // fused_adam) bypass the 24-tick global cooldown so they remain resident in L1.
    const std::uint64_t hot_small_cap = std::min<std::uint64_t>(
        UINT64_C(2) * UINT64_C(1024) * UINT64_C(1024),
        nvme_policy_.l1_budget_bytes / UINT64_C(8));
    const bool hot_small_l1_promote =
        (sz <= hot_small_cap) && (object.tier_touch_count >= 16U);
    const std::uint64_t hot_read_l1_cap =
        (nvme_policy_.l1_budget_bytes / UINT64_C(4)) * UINT64_C(3);
    constexpr std::uint64_t kLargeSpilledL1GuardBytes =
        UINT64_C(8) * UINT64_C(1024) * UINT64_C(1024);
    const bool spilled_large_object =
        (sz >= kLargeSpilledL1GuardBytes) &&
        (object.nvme_spilled || object.nvme_mutated_after_spill);
    const bool hot_read_l1_promote =
        !for_write && (sz <= hot_read_l1_cap) &&
        (spilled_large_object
             ? ((object.tier_touch_count >= 8U) && (l1_used_bytes_ + sz <= hot_read_l1_cap))
             : (object.tier_touch_count >= 4U));
    const bool l1_size_eligible =
        spilled_large_object
            ? hot_read_l1_promote
            : ((sz <= nvme_policy_.l1_budget_bytes / UINT64_C(2)) || hot_read_l1_promote);
    if (object.tier_pin_count != 0U && !in_flight_launches_.empty() &&
        (!for_write || hot_small_l1_promote) && !object.nvme_spill_in_flight &&
        object.tier_touch_count >= 2U && sz >= nvme_policy_.min_tier_bytes && l1_size_eligible) {
      (void)retire_completed_gpu_launches(false);
    }
    if ((!for_write || hot_small_l1_promote) && !object.nvme_spill_in_flight &&
        object.tier_touch_count >= 2U && object.tier_pin_count == 0U &&
        sz >= nvme_policy_.min_tier_bytes && l1_size_eligible && object.l2_host_slab.valid()) {
      const std::uint64_t needed_evict =
          (l1_used_bytes_ + sz > nvme_policy_.l1_budget_bytes)
              ? (l1_used_bytes_ + sz - nvme_policy_.l1_budget_bytes)
              : 0U;
      bool allow_promote = true;
      if (needed_evict > 0U) {
        if (!in_flight_launches_.empty()) {
          (void)retire_completed_gpu_launches(false);
        }
        const std::uint64_t large_l1_threshold = nvme_policy_.l1_budget_bytes / UINT64_C(4);
        std::uint64_t cold_large_bytes = 0U;
        std::uint64_t cold_evictable_bytes = 0U;
        for (Object* obj : l1_resident_objects_) {
          if (obj == nullptr || !obj->alive || obj->kind != ObjectKind::kDeviceMemory ||
              obj->id == object.id || obj->memory_tier != MemoryTier::kL1Gpu ||
              obj->tier_pin_count != 0U ||
              obj->logical_byte_size < nvme_policy_.min_tier_bytes ||
              !obj->device_buffer.valid() || obj->device_buffer.mapped_ptr() == nullptr) {
            continue;
          }
          const bool is_large = (obj->logical_byte_size > large_l1_threshold);
          const bool recently_hot_ro =
              is_large && (obj->tier_touch_count >= 2U) &&
              (obj->tier_lru_tick == obj->tier_last_touch_tick) &&
              (obj->tier_last_touch_tick <= tier_clock_) &&
              ((tier_clock_ - obj->tier_last_touch_tick) < UINT64_C(16));
          if (is_large && !recently_hot_ro) {
            const bool large_cold =
                hot_small_l1_promote ||
                (obj->tier_lru_tick <= tier_clock_ &&
                 (tier_clock_ - obj->tier_lru_tick) >= UINT64_C(12));
            if (large_cold) {
              cold_large_bytes += obj->logical_byte_size;
              cold_evictable_bytes += obj->logical_byte_size;
            }
          } else if (!is_large) {
            // Prevent small-pool activation blocks (e.g. >16 x 2 MiB on 32 MiB L1 at
            // depth >= 144) from thrashing each other out of L1: only replace a non-large
            // L1 resident if it is genuinely epoch-cold (>= 4096 ticks) or strictly colder
            // in both frequency (touch_count + 8) and recency (>= 64 ticks).
            const bool epoch_cold =
                (obj->tier_lru_tick <= tier_clock_) &&
                ((tier_clock_ - obj->tier_lru_tick) >= UINT64_C(4096));
            const bool strictly_hotter_incoming =
                (object.tier_touch_count >= obj->tier_touch_count + UINT32_C(8)) &&
                (obj->tier_lru_tick <= tier_clock_) &&
                ((tier_clock_ - obj->tier_lru_tick) >= UINT64_C(64));
            if (epoch_cold || strictly_hotter_incoming) {
              cold_evictable_bytes += obj->logical_byte_size;
            }
          }
        }
        const bool replacing_large_only = (cold_large_bytes >= needed_evict);
        const bool global_ok =
            (hot_small_l1_promote && replacing_large_only) ||
            last_l1_promotion_clock_ == 0U ||
            (tier_clock_ >= last_l1_promotion_clock_ &&
             (tier_clock_ - last_l1_promotion_clock_) >= UINT64_C(24));
        const std::uint64_t min_bounce_ticks =
            (hot_small_l1_promote && !replacing_large_only) ? UINT64_C(256) : UINT64_C(48);
        const bool bounce_ok =
            object.l1_demote_tick == 0U ||
            (tier_clock_ >= object.l1_demote_tick &&
             (tier_clock_ - object.l1_demote_tick) >= min_bounce_ticks);
        allow_promote = global_ok && bounce_ok && (cold_evictable_bytes >= needed_evict);
      }
      if (allow_promote) {
        if (needed_evict > 0U) {
          evict_l1_to_l2(sz, object.id);
        }
        if (l1_used_bytes_ + sz <= nvme_policy_.l1_budget_bytes &&
            object.memory_tier == MemoryTier::kL2ZeroCopy && object.l2_host_slab.valid()) {
          runtime::DeviceBuffer l1_buf = runtime_session_.allocate_buffer(sz);
          if (l1_buf.valid() && l1_buf.mapped_ptr() != nullptr) {
            peer_copy_pool_.copy_local(l1_buf.mapped_ptr(), object.l2_host_slab.data(),
                                       static_cast<std::size_t>(sz));
            // Move old {l2_host_slab, device_buffer} out BEFORE assigning L1 buffer!
            L2SlabPool::Entry recycled;
            recycled.slab = std::move(object.l2_host_slab);
            recycled.device_buffer = std::move(object.device_buffer);
            object.device_buffer = std::move(l1_buf);
            object.memory_tier = MemoryTier::kL1Gpu;
            track_l2_exit(&object);
            track_l1_enter(&object);
            l2_used_bytes_ = (l2_used_bytes_ >= sz) ? (l2_used_bytes_ - sz) : 0U;
            l1_used_bytes_ += sz;
            if (!hot_small_l1_promote) {
              last_l1_promotion_clock_ = tier_clock_;
            }
            ++tier_stats_.l1_promotions;
            recycle_l2_entry(std::move(recycled));
          }
        }
      }
    }
    if (!suppress_predictors && !discard_contents && object.memory_tier == MemoryTier::kL2ZeroCopy &&
        sz >= nvme_policy_.min_tier_bytes &&
        ((object.tier_touch_count <= 2U &&
          (object.nvme_spilled || object.l3_confirmed_stride != 0)) ||
         saved_markov_next_id != 0U)) {
      const std::uint32_t cur_slot_idx =
          metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_index(object.id);
      std::int64_t probe_stride = static_cast<std::int64_t>(object.l3_confirmed_stride);
      for (const StrideStream& s : stride_streams_) {
        if (s.valid && s.for_write == for_write &&
            (!multi_tensor_launch || s.arg_slot == arg_slot) && s.stride != 0 &&
            (static_cast<std::int64_t>(cur_slot_idx) - static_cast<std::int64_t>(s.last_idx)) ==
                s.stride) {
          probe_stride = s.stride;
          break;
        }
      }
      bool next_in_l3 = false;
      if (saved_markov_next_id != 0U) {
        if (const Object* mn = find(saved_markov_next_id);
            mn != nullptr && mn->alive && mn->kind == ObjectKind::kDeviceMemory &&
            mn->id != object.id && mn->memory_tier == MemoryTier::kL3Nvme &&
            !mn->nvme_zero_backed && !mn->nvme_mutated_after_spill &&
            mn->logical_byte_size == sz &&
            ((!mn->nvme_spill_in_flight && mn->nvme_spilled && !mn->nvme_dirty) ||
             (mn->nvme_spill_in_flight && !mn->nvme_spill_stale))) {
          next_in_l3 = true;
        }
      }
      if (!next_in_l3 && probe_stride != 0) {
        const auto* raw_entries = objects_.raw_entries();
        const std::size_t raw_size = objects_.raw_size();
        for (std::int64_t step = 1; step <= 2; ++step) {
          const std::int64_t next_i64 = static_cast<std::int64_t>(cur_slot_idx) + probe_stride * step;
          if (next_i64 < 0 || static_cast<std::size_t>(next_i64) >= raw_size) {
            break;
          }
          const auto& raw = raw_entries[static_cast<std::size_t>(next_i64)];
          if (raw.occupied && raw.value != nullptr && raw.value->alive &&
              raw.value->kind == ObjectKind::kDeviceMemory && raw.value->id != object.id &&
              raw.value->memory_tier == MemoryTier::kL3Nvme && !raw.value->nvme_zero_backed &&
              (raw.value->nvme_spilled || raw.value->nvme_spill_in_flight) &&
              raw.value->logical_byte_size == sz) {
            next_in_l3 = true;
            break;
          }
        }
      }
      if (next_in_l3) {
        std::int64_t active_stride = 0;
        std::uint32_t active_streak = 0U;
        update_l3_stride_detector(object, cur_slot_idx, for_write, arg_slot, multi_tensor_launch,
                                  active_stride, active_streak);
        if (out_deferred_prefetch != nullptr) {
          *out_deferred_prefetch = DeferredPrefetch{
              .slot_idx = cur_slot_idx,
              .object_id = object.id,
              .prev_object_id = last_nvme_obj_id_,
              .markov_next_hint = saved_markov_next_id,
              .stride = active_stride,
              .streak = active_streak,
              .arg_slot = arg_slot,
              .allow_markov = !for_write,
              .valid = true,
          };
        } else {
          maybe_schedule_prefetch(cur_slot_idx, object.id, active_stride, active_streak,
                                  /*allow_markov=*/!for_write, last_nvme_obj_id_,
                                  saved_markov_next_id);
        }
      }
    }
    return MF_SHARED_SUCCESS;
  }
  if (object.memory_tier == MemoryTier::kL3Nvme) {
    const std::uint32_t obj_gen = static_cast<std::uint32_t>(object.generation);
    if (for_write && discard_contents) {
      bool had_cancel = false;
      invalidate_object_prefetch(object.id, obj_gen, true,
                                 /*prune_markov_on_discard=*/true, &had_cancel);
      if (had_cancel) {
        object.nvme_discard_suppressed = true;
      }
      L2SlabPool::Entry entry;
      bool reclaimed_spill = false;
      if (object.nvme_spill_in_flight) {
        ReclaimedCompData reclaimed_comp;
        bool wrote_ok = false;
        bool borrowed_unused = false;
        std::uint32_t stored_bytes = 0U;
        if (nvme_spiller_.reclaim_object(object.id, obj_gen, entry, wrote_ok,
                                         /*allow_borrow=*/false, borrowed_unused,
                                         &Session::flush_gpu_before_nvme_wait, this,
                                         &stored_bytes, &reclaimed_comp)) {
          if (reclaimed_comp.borrowed_comp) {
            nvme_spiller_.unpin_borrowed_comp(reclaimed_comp.pinned_slot_idx);
          } else if (reclaimed_comp.comp_slab.valid()) {
            if (reclaimed_comp.detached_comp && !entry.slab.valid()) {
              entry.slab = std::move(reclaimed_comp.comp_slab);
            } else {
              L2SlabPool::Entry unreg_rec;
              unreg_rec.slab = std::move(reclaimed_comp.comp_slab);
              recycle_l2_entry(std::move(unreg_rec));
            }
          }
          object.nvme_spill_in_flight = borrowed_unused;
          object.nvme_spill_stale = borrowed_unused;
          if (!borrowed_unused && wrote_ok) {
            object.nvme_spilled = true;
            object.nvme_stored_bytes = stored_bytes;
            ++tier_stats_.l3_spills;
            ++tier_stats_.async_spills;
          }
          ++tier_stats_.async_spill_reclaims;
          reclaimed_spill = entry.slab.valid();
        } else {
          reap_completed_spills();
          if (object.memory_tier == MemoryTier::kL2ZeroCopy) {
            ++tier_stats_.l2_hits;
            object.nvme_dirty = true;
            object.nvme_mutated_after_spill = true;
            object.l3_markov_next_id = 0U;
            object.l3_markov_prev_id = 0U;
            return MF_SHARED_SUCCESS;
          }
        }
      }
      if (!reclaimed_spill) {
        evict_l2_to_l3(sz, object.id);
        if (!acquire_l2_entry(sz, entry, /*prefer_registered=*/for_gpu_launch,
                              /*register_now=*/for_gpu_launch)) {
          return MF_SHARED_RESOURCE_EXHAUSTED;
        }
      } else if (for_gpu_launch && !entry.device_buffer.valid() && entry.slab.valid()) {
        // Leave unregistered until ensure_l2_gpu_registered() in process_launch so hugepage
        // swap can occur cleanly if enabled.
      }
      object.l2_host_slab = std::move(entry.slab);
      object.device_buffer = std::move(entry.device_buffer);
      object.memory_tier = MemoryTier::kL2ZeroCopy;
      object.tier_touch_count = 1U;
      if (object.nvme_zero_backed) {
        object.nvme_zero_backed = false;
        object.nvme_spilled = false;
        object.nvme_stored_bytes = 0U;
      }
      object.nvme_lazy_alloc = false;
      object.nvme_dirty = true;
      if (for_gpu_launch) {
        object.nvme_gpu_transient = true;
        object.nvme_in_place_updated = false;
        object.nvme_seen_readonly_gpu = false;
      } else {
        object.nvme_gpu_transient = false;
        object.nvme_in_place_updated = false;
      }
      if (!was_lazy_alloc) {
        object.nvme_mutated_after_spill = true;
        object.l3_markov_next_id = 0U;
        object.l3_markov_prev_id = 0U;
      }
      l3_used_bytes_ = (l3_used_bytes_ >= sz) ? (l3_used_bytes_ - sz) : 0U;
      l2_used_bytes_ += sz;
      track_l2_enter(&object);
      if (!was_lazy_alloc) {
        ++tier_stats_.l3_load_skips;
      }
      if (reclaimed_spill &&
          l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() > nvme_policy_.l2_budget_bytes) {
        evict_l2_to_l3(0U, object.id);
      }
      return MF_SHARED_SUCCESS;
    }
    if (object.nvme_zero_backed) {
      invalidate_object_prefetch(object.id, obj_gen);
      evict_l2_to_l3(sz, object.id);
      L2SlabPool::Entry entry;
      if (!acquire_l2_entry(sz, entry, /*prefer_registered=*/for_gpu_launch,
                            /*register_now=*/for_gpu_launch)) {
        return MF_SHARED_RESOURCE_EXHAUSTED;
      }
      peer_copy_pool_.zero_local(entry.slab.data(), static_cast<std::size_t>(sz));
      object.l2_host_slab = std::move(entry.slab);
      object.device_buffer = std::move(entry.device_buffer);
      object.memory_tier = MemoryTier::kL2ZeroCopy;
      object.tier_touch_count = 1U;
      object.nvme_lazy_alloc = false;
      if (for_write) {
        object.nvme_zero_backed = false;
        object.nvme_spilled = false;
        object.nvme_dirty = true;
        if (!was_lazy_alloc) {
          object.nvme_mutated_after_spill = true;
          object.l3_markov_next_id = 0U;
          object.l3_markov_prev_id = 0U;
        }
      } else {
        object.nvme_zero_backed = true;
        object.nvme_spilled = true;
        object.nvme_dirty = false;
      }
      l3_used_bytes_ = (l3_used_bytes_ >= sz) ? (l3_used_bytes_ - sz) : 0U;
      l2_used_bytes_ += sz;
      track_l2_enter(&object);
      ++tier_stats_.nvme_zero_elided_reads;
      if (!suppress_predictors && sz >= nvme_policy_.min_tier_bytes) {
        const std::uint32_t cur_slot_idx =
            metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_index(object.id);
        std::int64_t active_stride = 0;
        std::uint32_t active_streak = 0U;
        update_l3_stride_detector(object, cur_slot_idx, for_write, arg_slot, multi_tensor_launch,
                                  active_stride, active_streak);
        if (out_deferred_prefetch != nullptr) {
          *out_deferred_prefetch = DeferredPrefetch{
              .slot_idx = cur_slot_idx,
              .object_id = object.id,
              .prev_object_id = last_nvme_obj_id_,
              .stride = active_stride,
              .streak = active_streak,
              .arg_slot = arg_slot,
              .allow_markov = !for_write,
              .valid = true,
          };
        } else {
          maybe_schedule_prefetch(cur_slot_idx, object.id, active_stride, active_streak,
                                  /*allow_markov=*/!for_write, last_nvme_obj_id_);
        }
      }
      return MF_SHARED_SUCCESS;
    }
    if (object.nvme_spill_in_flight) {
      L2SlabPool::Entry pf_entry;
      const NvmePrefetcher::ClaimStatus pf_st = try_claim_prefetch(object.id, obj_gen, pf_entry);
      if (pf_st == NvmePrefetcher::ClaimStatus::kReady) {
        pf_miss_streak_ = 0U;
        ++tier_stats_.l3_prefetch_hits;
        // Reclaim/cancel object from NvmeSpiller BEFORE evict_l2_to_l3():
        // frees spill queue capacity immediately (avoiding sp_wait_full stalls), cancels
        // queued spills before a writer grabs them, and recycles comp_slab for the next spill!
        bool still_in_flight = false;
        bool wrote_ok = false;
        std::uint32_t stored_bytes = 0U;
        AnonymousHostSlab reclaimed_comp_slab;
        if (nvme_spiller_.handle_prefetched_reclaim(object.id, obj_gen, for_write, still_in_flight,
                                                    wrote_ok, stored_bytes, reclaimed_comp_slab)) {
          if (reclaimed_comp_slab.valid()) {
            L2SlabPool::Entry unreg_rec;
            unreg_rec.slab = std::move(reclaimed_comp_slab);
            recycle_l2_entry(std::move(unreg_rec));
          }
          object.nvme_spill_in_flight = still_in_flight;
          object.nvme_spill_stale = still_in_flight && for_write;
          if (!still_in_flight) {
            if (wrote_ok) {
              object.nvme_spilled = true;
              object.nvme_dirty = for_write;
              object.nvme_stored_bytes = stored_bytes;
              ++tier_stats_.l3_spills;
              ++tier_stats_.async_spills;
            } else {
              object.nvme_dirty = true;
            }
          } else {
            object.nvme_dirty = for_write;
          }
        } else {
          reap_completed_spills();
          if (for_write) {
            object.nvme_dirty = true;
          }
        }
        if (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + sz >
            nvme_policy_.l2_budget_bytes) {
          evict_l2_to_l3(sz, object.id);
        }
        object.l2_host_slab = std::move(pf_entry.slab);
        object.device_buffer = std::move(pf_entry.device_buffer);
        object.memory_tier = MemoryTier::kL2ZeroCopy;
        object.tier_touch_count = 1U;
        object.nvme_lazy_alloc = false;
        if (for_write) {
          object.nvme_zero_backed = false;
          object.nvme_mutated_after_spill = true;
          object.l3_markov_next_id = 0U;
          object.l3_markov_prev_id = 0U;
          if (!for_gpu_launch) {
            object.nvme_gpu_transient = false;
            object.nvme_in_place_updated = false;
          }
        } else {
          object.nvme_discard_suppressed = false;
        }
        l3_used_bytes_ = (l3_used_bytes_ >= sz) ? (l3_used_bytes_ - sz) : 0U;
        l2_used_bytes_ += sz;
        track_l2_enter(&object);
        ++tier_stats_.async_spill_reclaims;
        if (!suppress_predictors && sz >= nvme_policy_.min_tier_bytes) {
          const std::uint32_t cur_slot_idx =
              metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_index(object.id);
          std::int64_t active_stride = 0;
          std::uint32_t active_streak = 0U;
          update_l3_stride_detector(object, cur_slot_idx, for_write, arg_slot, multi_tensor_launch,
                                    active_stride, active_streak);
          if (out_deferred_prefetch != nullptr) {
            *out_deferred_prefetch = DeferredPrefetch{
                .slot_idx = cur_slot_idx,
                .object_id = object.id,
                .prev_object_id = last_nvme_obj_id_,
                .markov_next_hint = saved_markov_next_id,
                .stride = active_stride,
                .streak = active_streak,
                .arg_slot = arg_slot,
                .allow_markov = !for_write,
                .valid = true,
            };
          } else {
            maybe_schedule_prefetch(cur_slot_idx, object.id, active_stride, active_streak,
                                    /*allow_markov=*/!for_write, last_nvme_obj_id_,
                                    saved_markov_next_id);
          }
        }
        return MF_SHARED_SUCCESS;
      }
      if (pf_st == NvmePrefetcher::ClaimStatus::kQueued) {
        pf_miss_streak_ = 0U;
        recycle_l2_entry(std::move(pf_entry));
      }
      L2SlabPool::Entry reclaimed_entry;
      ReclaimedCompData reclaimed_comp;
      bool wrote_ok = false;
      bool borrowed = false;
      std::uint32_t stored_bytes = 0U;
      if (nvme_spiller_.reclaim_object(object.id, obj_gen, reclaimed_entry, wrote_ok,
                                       /*allow_borrow=*/!for_write, borrowed,
                                       &Session::flush_gpu_before_nvme_wait, this,
                                       &stored_bytes, &reclaimed_comp)) {
        if (reclaimed_comp.borrowed_comp && reclaimed_comp.borrowed_comp_ptr != nullptr) {
          struct UnpinGuard final {
            NvmeSpiller* sp = nullptr;
            std::size_t idx = NvmeSpiller::kMaxSlots;
            ~UnpinGuard() {
              if (sp != nullptr && idx < NvmeSpiller::kMaxSlots) {
                sp->unpin_borrowed_comp(idx);
              }
            }
          } unpin_guard{&nvme_spiller_, reclaimed_comp.pinned_slot_idx};
          if (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + sz >
              nvme_policy_.l2_budget_bytes) {
            evict_l2_to_l3(sz, object.id);
          }
          if (!acquire_l2_entry(sz, reclaimed_entry, /*prefer_registered=*/for_gpu_launch,
                                /*register_now=*/for_gpu_launch)) {
            return MF_SHARED_RESOURCE_EXHAUSTED;
          }
          if (reclaimed_comp.precomp_ready && nvme_supervisor_ != nullptr) {
            flush_gpu_batch_if_dirty();
            if (!nvme_supervisor_->decompress_chunk(reclaimed_comp.borrowed_comp_ptr,
                                                    reclaimed_comp.comp_bytes,
                                                    reclaimed_entry.slab.data(), sz)) {
              recycle_l2_entry(std::move(reclaimed_entry));
              return MF_SHARED_SYSTEM_ERROR;
            }
          } else {
            peer_copy_pool_.copy_local(reclaimed_entry.slab.data(),
                                       reclaimed_comp.borrowed_comp_ptr,
                                       static_cast<std::size_t>(sz), std::size_t{1U});
          }
        } else if (reclaimed_comp.detached_comp && reclaimed_comp.comp_slab.valid()) {
          if (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + sz >
              nvme_policy_.l2_budget_bytes) {
            evict_l2_to_l3(sz, object.id);
          }
          if (!acquire_l2_entry(sz, reclaimed_entry, /*prefer_registered=*/for_gpu_launch,
                                /*register_now=*/for_gpu_launch)) {
            L2SlabPool::Entry unreg_rec;
            unreg_rec.slab = std::move(reclaimed_comp.comp_slab);
            recycle_l2_entry(std::move(unreg_rec));
            return MF_SHARED_RESOURCE_EXHAUSTED;
          }
          if (reclaimed_comp.precomp_ready && nvme_supervisor_ != nullptr) {
            flush_gpu_batch_if_dirty();
            if (!nvme_supervisor_->decompress_chunk(reclaimed_comp.comp_slab.data(),
                                                    reclaimed_comp.comp_bytes,
                                                    reclaimed_entry.slab.data(), sz)) {
              L2SlabPool::Entry unreg_rec;
              unreg_rec.slab = std::move(reclaimed_comp.comp_slab);
              recycle_l2_entry(std::move(unreg_rec));
              recycle_l2_entry(std::move(reclaimed_entry));
              return MF_SHARED_SYSTEM_ERROR;
            }
          } else {
            peer_copy_pool_.copy_local(reclaimed_entry.slab.data(),
                                       reclaimed_comp.comp_slab.data(),
                                       static_cast<std::size_t>(sz), std::size_t{1U});
          }
          L2SlabPool::Entry unreg_rec;
          unreg_rec.slab = std::move(reclaimed_comp.comp_slab);
          recycle_l2_entry(std::move(unreg_rec));
        } else if (reclaimed_comp.comp_slab.valid()) {
          L2SlabPool::Entry unreg_rec;
          unreg_rec.slab = std::move(reclaimed_comp.comp_slab);
          recycle_l2_entry(std::move(unreg_rec));
        }
        object.l2_host_slab = std::move(reclaimed_entry.slab);
        object.device_buffer = std::move(reclaimed_entry.device_buffer);
        object.memory_tier = MemoryTier::kL2ZeroCopy;
        object.tier_touch_count = 1U;
        object.nvme_lazy_alloc = false;
        if (for_write) {
          object.nvme_zero_backed = false;
          if (!for_gpu_launch) {
            object.nvme_gpu_transient = false;
            object.nvme_in_place_updated = false;
          }
        }
        object.nvme_spill_in_flight = borrowed;
        object.nvme_spill_stale = borrowed && for_write;
        if (!borrowed) {
          if (wrote_ok) {
            object.nvme_spilled = true;
            object.nvme_dirty = for_write;
            object.nvme_stored_bytes = stored_bytes;
            ++tier_stats_.l3_spills;
            ++tier_stats_.async_spills;
          } else {
            object.nvme_dirty = true;
          }
        } else {
          object.nvme_dirty = true;
        }
        l3_used_bytes_ = (l3_used_bytes_ >= sz) ? (l3_used_bytes_ - sz) : 0U;
        l2_used_bytes_ += sz;
        track_l2_enter(&object);
        ++tier_stats_.async_spill_reclaims;
        if (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() > nvme_policy_.l2_budget_bytes) {
          evict_l2_to_l3(0U, object.id);
        }
        if (!suppress_predictors && sz >= nvme_policy_.min_tier_bytes) {
          const std::uint32_t cur_slot_idx =
              metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_index(object.id);
          std::int64_t active_stride = 0;
          std::uint32_t active_streak = 0U;
          update_l3_stride_detector(object, cur_slot_idx, for_write, arg_slot, multi_tensor_launch,
                                    active_stride, active_streak);
          if (out_deferred_prefetch != nullptr) {
            *out_deferred_prefetch = DeferredPrefetch{
                .slot_idx = cur_slot_idx,
                .object_id = object.id,
                .prev_object_id = last_nvme_obj_id_,
                .markov_next_hint = saved_markov_next_id,
                .stride = active_stride,
                .streak = active_streak,
                .arg_slot = arg_slot,
                .allow_markov = !for_write,
                .valid = true,
            };
          } else {
            maybe_schedule_prefetch(cur_slot_idx, object.id, active_stride, active_streak,
                                    /*allow_markov=*/!for_write, last_nvme_obj_id_,
                                    saved_markov_next_id);
          }
        }
        return MF_SHARED_SUCCESS;
      }
      reap_completed_spills();
      if (object.memory_tier == MemoryTier::kL2ZeroCopy) {
        ++tier_stats_.l2_hits;
        if (for_write) {
          object.nvme_dirty = true;
          object.nvme_lazy_alloc = false;
          object.nvme_zero_backed = false;
          if (!for_gpu_launch) {
            object.nvme_gpu_transient = false;
            object.nvme_in_place_updated = false;
          }
          invalidate_object_prefetch(object.id, obj_gen);
        }
        return MF_SHARED_SUCCESS;
      }
    }
    if (nvme_supervisor_ == nullptr || !object.nvme_spilled) {
      if (for_write) {
        object.nvme_dirty = true;
        invalidate_object_prefetch(object.id, obj_gen);
      }
      return MF_SHARED_SYSTEM_ERROR;
    }
    last_l3_read_ns_.store(monotonic_time_ns_coarse(), std::memory_order_relaxed);
    const std::uint64_t markov_min_bytes =
        std::max<std::uint64_t>(nvme_policy_.min_tier_bytes,
                                nvme_policy_.l2_budget_bytes / UINT64_C(16));
    std::uint64_t prev_nvme_obj_id = 0U;
    if (!suppress_predictors && !for_write && !object.nvme_dirty &&
        !object.nvme_mutated_after_spill && sz >= nvme_policy_.min_tier_bytes &&
        (!has_large_tiered_objects_ || sz >= markov_min_bytes)) {
      prev_nvme_obj_id = last_nvme_obj_id_;
      if (last_nvme_obj_id_ != 0U && last_nvme_obj_id_ != object.id) {
        if (Object* prev_obj = find(last_nvme_obj_id_);
            prev_obj != nullptr && prev_obj->alive && !prev_obj->nvme_dirty &&
            !prev_obj->nvme_mutated_after_spill && prev_obj->logical_byte_size == sz) {
          if (object.l3_markov_next_id != prev_obj->id) {
            prev_obj->l3_markov_next_id = object.id;
            if (object.l3_markov_prev_id == 0U) {
              object.l3_markov_prev_id = prev_obj->id;
            }
          }
        }
      }
      last_nvme_obj_id_ = object.id;
    }
    const std::uint32_t cur_slot_idx =
        metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_index(object.id);
    std::int64_t active_stride = 0;
    std::uint32_t active_streak = 0U;
    if (!suppress_predictors) {
      update_l3_stride_detector(object, cur_slot_idx, for_write, arg_slot, multi_tensor_launch,
                                active_stride, active_streak);
    }

    L2SlabPool::Entry entry;
    const NvmePrefetcher::ClaimStatus claim_st = try_claim_prefetch(object.id, obj_gen, entry);
    if (claim_st == NvmePrefetcher::ClaimStatus::kReady) {
      pf_miss_streak_ = 0U;
      ++tier_stats_.l3_prefetch_hits;
      if (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + sz > nvme_policy_.l2_budget_bytes) {
        evict_l2_to_l3(sz, object.id);
      }
    } else {
      if (claim_st == NvmePrefetcher::ClaimStatus::kQueued) {
        pf_miss_streak_ = 0U;
        // Reused the prefetcher's already-reserved slab directly; evict only if over budget.
        if (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + sz >
            nvme_policy_.l2_budget_bytes) {
          evict_l2_to_l3(sz, object.id);
        }
      } else {
        if (nvme_prefetcher_.active_slot_count() > 0U &&
            pf_miss_streak_ < std::numeric_limits<std::uint32_t>::max()) {
          ++pf_miss_streak_;
        }
        if (for_write) {
          invalidate_object_prefetch(object.id, obj_gen);
        }
        evict_l2_to_l3(sz, object.id);
        if (!acquire_l2_entry(sz, entry, /*prefer_registered=*/for_gpu_launch,
                              /*register_now=*/for_gpu_launch)) {
          return MF_SHARED_RESOURCE_EXHAUSTED;
        }
      }
      // Flush queued GPU work right before a synchronous NVMe read so GPU stays busy!
      flush_gpu_batch_if_dirty();
      bool get_ok = false;
      {
        NvmePrefetcher::DemandReadGuard dr_guard{&nvme_prefetcher_};
        const auto on_dma_done = [](void* ctx) noexcept {
          static_cast<NvmePrefetcher::DemandReadGuard*>(ctx)->release_dma();
        };
        const std::uint64_t rt0 = monotonic_time_ns();
        get_ok = nvme_supervisor_->get_tensor(
            view_id_.daemon_incarnation, process_session_id_, object.id, obj_gen,
            entry.slab.data(), sz, entry.slab.mapped_size(), object.nvme_stored_bytes,
            on_dma_done, &dr_guard);
        tier_stats_.nvme_read_ns += monotonic_time_ns() - rt0;
      }
      if (nvme_spiller_.enabled()) {
        nvme_spiller_.wake_workers();
      }
      if (!get_ok) {
        recycle_l2_entry(std::move(entry));
        return MF_SHARED_SYSTEM_ERROR;
      }
    }
    object.l2_host_slab = std::move(entry.slab);
    object.device_buffer = std::move(entry.device_buffer);
    object.memory_tier = MemoryTier::kL2ZeroCopy;
    object.tier_touch_count = 1U;
    object.nvme_dirty = for_write;
    if (for_write) {
      object.nvme_mutated_after_spill = true;
      object.l3_markov_next_id = 0U;
      object.l3_markov_prev_id = 0U;
    } else {
      object.nvme_discard_suppressed = false;
    }
    l3_used_bytes_ = (l3_used_bytes_ >= sz) ? (l3_used_bytes_ - sz) : 0U;
    l2_used_bytes_ += sz;
    track_l2_enter(&object);
    ++tier_stats_.l3_loads;

    if (!suppress_predictors) {
      if (out_deferred_prefetch != nullptr) {
      *out_deferred_prefetch = DeferredPrefetch{
          .slot_idx = cur_slot_idx,
          .object_id = object.id,
          .prev_object_id = prev_nvme_obj_id,
          .markov_next_hint = saved_markov_next_id,
          .stride = active_stride,
          .streak = active_streak,
          .arg_slot = arg_slot,
          .allow_markov = !for_write,
          .valid = true,
      };
      } else {
        maybe_schedule_prefetch(cur_slot_idx, object.id, active_stride, active_streak,
                                /*allow_markov=*/!for_write, prev_nvme_obj_id,
                                saved_markov_next_id);
      }
    }
    return MF_SHARED_SUCCESS;
  }
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 Session::initialize() noexcept {
  if (credentials_.pid <= 0 || registry_authority_->borrow_fd() < 0 ||
      !session_lease_.valid_for(static_cast<std::uint32_t>(credentials_.uid))) {
    return MF_SHARED_SYSTEM_ERROR;
  }
#if METAFLUX_DAEMON_CDEV_BACKEND
  if (initialize_cdev_backend() != MF_SHARED_SUCCESS) {
    return MF_SHARED_SYSTEM_ERROR;
  }
#endif
  if (mf_client_ring_create_v1(kRingCapacity, view_id_, MF_CLIENT_SUBMISSION_QUEUE_ID_V1,
                               MF_CLIENT_QUEUE_GENERATION_V1, &submission_) != MF_SHARED_SUCCESS ||
      mf_client_ring_create_v1(kRingCapacity, view_id_, MF_CLIENT_COMPLETION_QUEUE_ID_V1,
                               MF_CLIENT_QUEUE_GENERATION_V1, &completion_) != MF_SHARED_SUCCESS) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  return MF_SHARED_SUCCESS;
}

Object* Session::find(std::uint64_t id) noexcept {
  auto* slot = objects_.find(id);
  return slot != nullptr ? slot->get() : nullptr;
}

mf_shared_status_v1 Session::resolve(std::uint64_t id, std::uint64_t generation, ObjectKind kind,
                                     Object*& out_object) noexcept {
  Object* object = find(id);
  if (object == nullptr || !object->alive || object->generation != generation) {
    return MF_SHARED_STALE_HANDLE;
  }
  if (object->kind != kind) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  out_object = object;
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 Session::resolve_memory(std::uint64_t id, std::uint64_t generation,
                                            bool for_write, Object*& out_object) noexcept {
  Object* object = find(id);
  if (object == nullptr || !object->alive || object->generation != generation) {
    return MF_SHARED_STALE_HANDLE;
  }
  if (object->kind != ObjectKind::kDeviceMemory && object->kind != ObjectKind::kHostMemory) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  if (object->kind == ObjectKind::kHostMemory) {
    const std::uint32_t required =
        for_write ? MF_CLIENT_CONTROL_FLAG_WRITE : MF_CLIENT_CONTROL_FLAG_READ;
    if ((object->access_flags & required) == 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
  }
  out_object = object;
  return MF_SHARED_SUCCESS;
}

mf_shared_status_v1 Session::add_owned_object(ObjectKind kind, std::uint64_t byte_count,
                                              std::uint64_t& out_id,
                                              std::uint64_t& out_generation) noexcept {
  if (byte_count == 0U || byte_count > kMaximumObjectSize ||
      byte_count > std::numeric_limits<std::size_t>::max() ||
      objects_.live_count() >= kMaximumObjects) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  const std::uint64_t memory_capacity = registry_authority_->memory_capacity();
  if (kind == ObjectKind::kDeviceMemory &&
      (device_memory_bytes_ > memory_capacity ||
       byte_count > memory_capacity - device_memory_bytes_)) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  bool process_accounted = false;
  try {
    auto object = std::make_unique<Object>();
    object->kind = kind;
    object->alive = true;
    object->logical_byte_size = byte_count;
    if (kind == ObjectKind::kDeviceMemory) {
      const bool tier_eligible = nvme_tier_enabled_ && byte_count >= nvme_policy_.min_tier_bytes;
      bool allocated_l1 = false;
      bool allocated_l2 = false;
      bool allocated_l3 = false;
      if (!tier_eligible) {
        runtime::DeviceBuffer dev_buf = runtime_session_.allocate_buffer(byte_count);
        if (dev_buf.valid()) {
          object->device_buffer = std::move(dev_buf);
          allocated_l1 = true;
        } else {
          object->owned_bytes.resize(static_cast<std::size_t>(byte_count));
        }
      } else {
        constexpr std::uint64_t kLazyL3AllocMinBytes =
            UINT64_C(4) * UINT64_C(1024) * UINT64_C(1024);
        const bool large_cold_alloc =
            (byte_count > (nvme_policy_.l1_budget_bytes / UINT64_C(4))) ||
            (byte_count >= kLazyL3AllocMinBytes);
        if (large_cold_alloc &&
            consecutive_cold_tier_allocs_ < std::numeric_limits<std::uint32_t>::max()) {
          ++consecutive_cold_tier_allocs_;
        }
        const bool direct_l2_bypass =
            large_cold_alloc &&
            (l1_used_bytes_ + byte_count > nvme_policy_.l1_budget_bytes) &&
            (consecutive_cold_tier_allocs_ >= 2U || l3_used_bytes_ > 0U);
        if (!direct_l2_bypass && byte_count <= nvme_policy_.l1_budget_bytes) {
          evict_l1_to_l2(byte_count);
          if (l1_used_bytes_ + byte_count <= nvme_policy_.l1_budget_bytes) {
            runtime::DeviceBuffer dev_buf = runtime_session_.allocate_buffer(byte_count);
            if (dev_buf.valid()) {
              object->device_buffer = std::move(dev_buf);
              object->memory_tier = MemoryTier::kL1Gpu;
              object->tier_lru_tick = ++tier_clock_;
              object->tier_last_touch_tick = tier_clock_;
              object->nvme_dirty = true;
              allocated_l1 = true;
            }
          }
        }
        if (!allocated_l1) {
          reap_completed_spills();
          const bool l2_has_headroom =
              (l2_used_bytes_ + nvme_prefetcher_.reserved_bytes() + byte_count <=
               nvme_policy_.l2_budget_bytes);
          if (nvme_supervisor_ != nullptr &&
              (consecutive_cold_tier_allocs_ >= 4U || l3_used_bytes_ > 0U) &&
              byte_count >= kLazyL3AllocMinBytes && !l2_has_headroom) {
            object->memory_tier = MemoryTier::kL3Nvme;
            object->tier_lru_tick = ++tier_clock_;
            object->tier_last_touch_tick = tier_clock_;
            object->nvme_spilled = true;
            object->nvme_zero_backed = true;
            object->nvme_lazy_alloc = true;
            object->nvme_dirty = false;
            allocated_l3 = true;
          } else {
            evict_l2_to_l3(byte_count);
            L2SlabPool::Entry entry;
            if (!acquire_l2_entry(byte_count, entry, /*prefer_registered=*/false,
                                  /*register_now=*/false)) {
              return MF_SHARED_RESOURCE_EXHAUSTED;
            }
            object->l2_host_slab = std::move(entry.slab);
            object->device_buffer = std::move(entry.device_buffer);
            object->memory_tier = MemoryTier::kL2ZeroCopy;
            object->tier_lru_tick = ++tier_clock_;
            object->tier_last_touch_tick = tier_clock_;
            object->nvme_dirty = true;
            allocated_l2 = true;
          }
        }
      }
      const mf_shared_status_v1 account_status =
          process_authority_->allocate(process_session_id_, byte_count);
      if (account_status != MF_SHARED_SUCCESS) {
        return account_status;
      }
      process_accounted = true;
      (void)allocated_l1;
      (void)allocated_l2;
      (void)allocated_l3;
    } else {
      object->owned_bytes.resize(static_cast<std::size_t>(byte_count));
    }
    const std::uint64_t handle = objects_.emplace(std::move(object));
    Object* stored = objects_.find(handle)->get();
    stored->id = handle;
    stored->generation =
        static_cast<std::uint64_t>(metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_generation(handle));
    if (kind == ObjectKind::kDeviceMemory) {
      device_memory_bytes_ += byte_count;
      if (stored->memory_tier == MemoryTier::kL1Gpu) {
        l1_used_bytes_ += byte_count;
        track_l1_enter(stored);
      } else if (stored->memory_tier == MemoryTier::kL2ZeroCopy) {
        l2_used_bytes_ += byte_count;
        track_l2_enter(stored);
      } else if (stored->memory_tier == MemoryTier::kL3Nvme) {
        l3_used_bytes_ += byte_count;
        if (byte_count >= std::max<std::uint64_t>(nvme_policy_.min_tier_bytes,
                                                  nvme_policy_.l2_budget_bytes / UINT64_C(16))) {
          has_large_tiered_objects_ = true;
        }
      }
    }
    // Brand-new objects cannot be referenced by any existing CachedLaunchPlan (which
    // only stores pointers/spans to live objects); tier evictions above already bump
    // objects_mutation_epoch_ via track_l1_exit / track_l2_exit.
    out_id = stored->id;
    out_generation = stored->generation;
    return MF_SHARED_SUCCESS;
  } catch (const std::bad_alloc&) {
    if (process_accounted) {
      (void)process_authority_->release(process_session_id_, byte_count);
    }
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
}

mf_shared_status_v1 Session::add_mapped_object(ObjectKind kind, std::uint32_t access_flags,
                                               PayloadMapping mapping,
                                               ArtifactSourceRange artifact_source,
                                               std::uint64_t& out_id,
                                               std::uint64_t& out_generation) noexcept {
  if (mapping.size() == 0U) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  if ((kind == ObjectKind::kArtifact &&
       (artifact_source.size == 0U || artifact_source.offset > mapping.size() ||
        artifact_source.size > mapping.size() - artifact_source.offset)) ||
      (kind != ObjectKind::kArtifact &&
       (artifact_source.offset != 0U || artifact_source.size != 0U))) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  if (objects_.live_count() >= kMaximumObjects || mapped_memory_bytes_ > kMaximumMappedBytes ||
      mapping.size() > kMaximumMappedBytes - mapped_memory_bytes_) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  const std::uint64_t mapping_size = mapping.size();
  const mf_shared_status_v1 reserve_status = resource_authority_->reserve_mapping(
      static_cast<std::uint32_t>(credentials_.uid), mapping_size);
  if (reserve_status != MF_SHARED_SUCCESS) {
    return reserve_status;
  }
  try {
    auto object = std::make_unique<Object>();
    object->kind = kind;
    object->alive = true;
    object->access_flags = access_flags;
    object->artifact_source = artifact_source;
    object->mapped_bytes = std::move(mapping);
    if (kind == ObjectKind::kHostMemory && object->mapped_bytes.mutable_data() != nullptr &&
        object->mapped_bytes.size() >= UINT64_C(4096) &&
        (object->mapped_bytes.size() % UINT64_C(4096)) == 0U) {
      runtime::DeviceBuffer zc = runtime_session_.register_host_buffer(
          object->mapped_bytes.mutable_data(), object->mapped_bytes.size());
      if (zc.valid()) {
        object->device_buffer = std::move(zc);
        ++tier_stats_.host_zc_registrations;
      }
    }
    const std::uint64_t handle = objects_.emplace(std::move(object));
    Object* stored = objects_.find(handle)->get();
    stored->id = handle;
    stored->generation =
        static_cast<std::uint64_t>(metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_generation(handle));
    mapped_memory_bytes_ += mapping_size;
    if (kind != ObjectKind::kArgumentBlock && kind != ObjectKind::kArtifact) {
      bump_objects_mutation_epoch();
    }
    out_id = stored->id;
    out_generation = stored->generation;
    return MF_SHARED_SUCCESS;
  } catch (const std::bad_alloc&) {
    resource_authority_->release_mapping(static_cast<std::uint32_t>(credentials_.uid),
                                         mapping_size);
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
}

mf_shared_status_v1 Session::add_module(std::unique_ptr<PreparedModule> module,
                                        std::uint64_t& out_id,
                                        std::uint64_t& out_generation) noexcept {
  if (module == nullptr) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  if (objects_.live_count() >= kMaximumObjects) {
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
  mf_backend_module_v1 cdev_module = 0U;
#if METAFLUX_DAEMON_CDEV_BACKEND
  if (cdev_backend_api_ == nullptr || cdev_backend_api_->load_module == nullptr ||
      cdev_backend_api_->unload_module == nullptr || module->canonical_kernel_ir().empty()) {
    return MF_SHARED_NOT_SUPPORTED;
  }
  const std::string_view canonical_kernel_ir = module->canonical_kernel_ir();
  const mf_backend_status_v1 load_status = cdev_backend_api_->load_module(
      cdev_backend_instance_, 0U,
      reinterpret_cast<const std::uint8_t*>(canonical_kernel_ir.data()),
      static_cast<std::uint64_t>(canonical_kernel_ir.size()), &cdev_module);
  if (load_status != MF_BACKEND_SUCCESS) {
    return cdev_backend_status(load_status);
  }
  if (cdev_module == 0U) {
    return MF_SHARED_SYSTEM_ERROR;
  }
#endif
  try {
    auto object = std::make_unique<Object>();
    object->kind = ObjectKind::kModule;
    object->alive = true;
    object->prepared_module = std::move(module);
#if METAFLUX_DAEMON_CDEV_BACKEND
    object->cdev_backend_module = cdev_module;
#endif
    const std::uint64_t handle = objects_.emplace(std::move(object));
    Object* stored = objects_.find(handle)->get();
    stored->id = handle;
    stored->generation =
        static_cast<std::uint64_t>(metaflux::backend::SlotTable<std::unique_ptr<Object>>::decode_generation(handle));
    out_id = stored->id;
    out_generation = stored->generation;
    return MF_SHARED_SUCCESS;
  } catch (const std::bad_alloc&) {
#if METAFLUX_DAEMON_CDEV_BACKEND
    cdev_backend_api_->unload_module(cdev_backend_instance_, cdev_module);
#endif
    return MF_SHARED_RESOURCE_EXHAUSTED;
  }
}

mf_shared_status_v1 Session::release_object(std::uint64_t id, std::uint64_t generation,
                                            ObjectKind kind) noexcept {
  Object* object = nullptr;
  const mf_shared_status_v1 status = resolve(id, generation, kind, object);
  if (status != MF_SHARED_SUCCESS) {
    return status;
  }
  if (!in_flight_launches_.empty()) {
    (void)retire_completed_gpu_launches(false);
  }
  if (object->tier_pin_count != 0U) {
    synchronize_in_flight_launches();
    if (object->tier_pin_count != 0U) {
      return MF_SHARED_TIMEOUT;
    }
  }
  const std::uint64_t obj_bytes = object->byte_size();
  const std::uint64_t map_bytes = object->mapped_bytes.size();
  if (kind == ObjectKind::kDeviceMemory) {
    const mf_shared_status_v1 account_status =
        process_authority_->release(process_session_id_, obj_bytes);
    if (account_status != MF_SHARED_SUCCESS) {
      return account_status;
    }
    if (device_memory_bytes_ >= obj_bytes) {
      device_memory_bytes_ -= obj_bytes;
    } else {
      device_memory_bytes_ = 0U;
    }
    invalidate_object_prefetch(object->id, static_cast<std::uint32_t>(object->generation),
                               /*trigger_cooldown=*/false);
    bool deferred_nvme_erase = false;
    if (object->nvme_spill_in_flight) {
      bool wrote_ok = false;
      L2SlabPool::Entry reclaimed_entry;
      AnonymousHostSlab reclaimed_comp_slab;
      AnonymousHostSlab* borrowed_slab =
          (object->memory_tier == MemoryTier::kL2ZeroCopy && object->l2_host_slab.valid())
              ? &object->l2_host_slab
              : nullptr;
      const bool already_on_nvme = object->nvme_spilled && !object->nvme_zero_backed;
      if (nvme_spiller_.cancel_or_discard(object->id,
                                          static_cast<std::uint32_t>(object->generation),
                                          already_on_nvme, borrowed_slab, reclaimed_entry,
                                          reclaimed_comp_slab, wrote_ok, deferred_nvme_erase)) {
        object->nvme_spill_in_flight = false;
        object->nvme_spill_stale = false;
        if (wrote_ok) {
          object->nvme_spilled = true;
          object->nvme_zero_backed = false;
          ++tier_stats_.l3_spills;
          ++tier_stats_.async_spills;
        }
        if (reclaimed_entry.slab.valid() || reclaimed_entry.device_buffer.valid()) {
          recycle_l2_entry(std::move(reclaimed_entry));
        }
        if (reclaimed_comp_slab.valid()) {
          L2SlabPool::Entry unreg_rec;
          unreg_rec.slab = std::move(reclaimed_comp_slab);
          recycle_l2_entry(std::move(unreg_rec));
        }
        if (deferred_nvme_erase && object->memory_tier == MemoryTier::kL2ZeroCopy &&
            !object->l2_host_slab.valid()) {
          // Slab ownership moved to NvmeSpiller while kWriting finishes; unregister
          // VK_EXT_external_memory_host strictly on session thread now.
          object->device_buffer.reset();
        }
      } else if (object->memory_tier == MemoryTier::kL2ZeroCopy) {
        if (nvme_spiller_.wait_borrowed_complete(
                object->id, static_cast<std::uint32_t>(object->generation), wrote_ok,
                &Session::flush_gpu_before_nvme_wait, this)) {
          object->nvme_spill_in_flight = false;
          object->nvme_spill_stale = false;
          if (wrote_ok) {
            object->nvme_spilled = true;
            ++tier_stats_.l3_spills;
            ++tier_stats_.async_spills;
          }
        } else {
          reap_completed_spills();
        }
      } else {
        reap_completed_spills();
      }
    }
    if (!deferred_nvme_erase) {
      erase_object_nvme(*object);
    }
    account_tier_release(*object);
    if (l3_used_bytes_ == 0U && l2_used_bytes_ == 0U) {
      has_large_tiered_objects_ = false;
      stride_streams_ = {};
      last_nvme_obj_id_ = 0U;
      last_first_spill_obj_id_ = 0U;
      prev_launch_anchor_id_ = 0U;
      last_launch_anchor_id_ = 0U;
      last_launch_group_sig_ = 0U;
      pf_window_enqueued_ = 0U;
      pf_window_cancels_ = 0U;
      pf_wide_cooldown_enqueues_ = 0U;
      pf_wide_backoff_mult_ = 1U;
      pf_pure_ro_clean_streak_ = 0U;
      pf_miss_streak_ = 0U;
      consecutive_cold_tier_allocs_ = 0U;
      consecutive_cold_h2d_copies_ = 0U;
      launch_group_markov_.clear();
      if (nvme_spiller_.has_pending_discards()) {
        nvme_spiller_.drain_pending_discards();
        reap_completed_spills();
      }
    }
    track_l1_exit(object);
    track_l2_exit(object);
    if (nvme_tier_enabled_ && object->memory_tier == MemoryTier::kL2ZeroCopy &&
        object->l2_host_slab.valid()) {
      L2SlabPool::Entry recycled;
      recycled.slab = std::move(object->l2_host_slab);
      recycled.device_buffer = std::move(object->device_buffer);
      recycle_l2_entry(std::move(recycled));
    }
  }
  if (map_bytes != 0U) {
    resource_authority_->release_mapping(static_cast<std::uint32_t>(credentials_.uid), map_bytes);
    if (mapped_memory_bytes_ >= map_bytes) {
      mapped_memory_bytes_ -= map_bytes;
    } else {
      mapped_memory_bytes_ = 0U;
    }
  }
#if METAFLUX_DAEMON_CDEV_BACKEND
  retire_cdev_object_memory(*object);
  retire_cdev_module(*object);
#endif
  (void)objects_.erase(id);
  if (kind != ObjectKind::kArgumentBlock && kind != ObjectKind::kArtifact) {
    bump_objects_mutation_epoch();
  }
  return MF_SHARED_SUCCESS;
}

[[nodiscard]] std::uint32_t shared_to_control_status(mf_shared_status_v1 status) noexcept {
  switch (status) {
  case MF_SHARED_SUCCESS:
    return MF_CLIENT_CONTROL_OK;
  case MF_SHARED_STALE_HANDLE:
    return MF_CLIENT_CONTROL_STALE_GENERATION;
  case MF_SHARED_INVALID_ARGUMENT:
    return MF_CLIENT_CONTROL_INVALID_ARGUMENT;
  case MF_SHARED_RESOURCE_EXHAUSTED:
    return MF_CLIENT_CONTROL_RESOURCE_EXHAUSTED;
  case MF_SHARED_NOT_SUPPORTED:
    return MF_CLIENT_CONTROL_UNSUPPORTED;
  case MF_SHARED_PERMISSION_DENIED:
    return MF_CLIENT_CONTROL_NO_PERMISSION;
  case MF_SHARED_MALFORMED:
    return MF_CLIENT_CONTROL_MALFORMED;
  default:
    return MF_CLIENT_CONTROL_INTERNAL_ERROR;
  }
}

[[nodiscard]] mf_shared_status_v1 module_preparation_status(ModulePreparationError error) noexcept {
  switch (error) {
  case ModulePreparationError::None:
    return MF_SHARED_SUCCESS;
  case ModulePreparationError::CacheMiss:
  case ModulePreparationError::NotSupported:
    return MF_SHARED_NOT_SUPPORTED;
  case ModulePreparationError::Malformed:
    return MF_SHARED_MALFORMED;
  case ModulePreparationError::ResourceExhausted:
    return MF_SHARED_RESOURCE_EXHAUSTED;
  case ModulePreparationError::System:
    return MF_SHARED_SYSTEM_ERROR;
  }
  return MF_SHARED_SYSTEM_ERROR;
}

ControlReply Session::control(const mf_client_control_request_v1& request, UniqueFd payload,
                              bool process_was_admitted) noexcept {
  const std::uint16_t opcode = mf_client_load_le16_v1(request.bytes + 12);
  const std::uint16_t flags = mf_client_load_le16_v1(request.bytes + 14);
  const std::uint64_t request_id = mf_client_load_le64_v1(request.bytes + 24);
  const mf_registry_view_id_v1 requested_view{
      mf_client_load_le64_v1(request.bytes + 32),
      mf_client_load_le64_v1(request.bytes + 40),
  };
  const std::uint64_t object_id = mf_client_load_le64_v1(request.bytes + 48);
  const std::uint64_t argument = mf_client_load_le64_v1(request.bytes + 56);
  const std::uint64_t generation = device_generation();
  ControlReply reply{};
  std::uint64_t response_id = object_id;
  std::uint64_t response_generation = argument;
  std::uint32_t response_flags = 0;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;

  if (!observer_ && !process_was_admitted) {
    status = MF_SHARED_STALE_HANDLE;
    terminate_after_response_ = true;
  } else if (mf_registry_view_id_equal_v1(requested_view, view_id_) == 0) {
    status = MF_SHARED_STALE_HANDLE;
  } else if ((observer_ && opcode != MF_CLIENT_CONTROL_PROCESS_SNAPSHOT_V1 &&
              opcode != MF_CLIENT_CONTROL_DEVICE_SET_PERSISTENCE_MODE_V1 &&
              opcode != MF_CLIENT_CONTROL_DEVICE_SET_COMPUTE_MODE_V1) ||
             (!observer_ && (opcode == MF_CLIENT_CONTROL_PROCESS_SNAPSHOT_V1 ||
                             opcode == MF_CLIENT_CONTROL_DEVICE_SET_PERSISTENCE_MODE_V1 ||
                             opcode == MF_CLIENT_CONTROL_DEVICE_SET_COMPUTE_MODE_V1))) {
    status = MF_SHARED_NOT_SUPPORTED;
  } else {
    switch (opcode) {
    case MF_CLIENT_CONTROL_CDEV_BIND_V1:
#if METAFLUX_DAEMON_CDEV_BACKEND
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_CDEV_BINDING_V1) == 0U) {
        status = MF_SHARED_NOT_SUPPORTED;
      } else if (flags != 0U || payload.valid() ||
                 object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || argument != generation) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else {
        status = bind_cdev_worker();
      }
#else
      status = MF_SHARED_NOT_SUPPORTED;
#endif
      break;
    case MF_CLIENT_CONTROL_HOST_ADDRESS_SPACE_REGISTER_V1:
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_DIRECT_HOST_COPY_V1) == 0U) {
        status = MF_SHARED_NOT_SUPPORTED;
      } else if (flags != (MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_READ |
                           MF_CLIENT_CONTROL_FLAG_WRITE) ||
                 object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || argument != 0U ||
                 !payload.valid() || host_address_space_.valid() ||
                 !is_peer_memory_descriptor(payload.get(), credentials_.pid)) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else {
        host_address_space_ = std::move(payload);
        (void)copy_path_statistics_->address_space_registrations.fetch_add(
            1U, std::memory_order_relaxed);
        response_id = object_id;
        response_generation = kObjectGeneration;
      }
      break;
    case MF_CLIENT_CONTROL_DEVICE_MEMORY_ALLOC_V1:
      if (flags != 0U || payload.valid() || object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 ||
          argument == 0U) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else {
        status =
            add_owned_object(ObjectKind::kDeviceMemory, argument, response_id, response_generation);
      }
      break;
    case MF_CLIENT_CONTROL_DEVICE_MEMORY_FREE_V1:
      status = flags == 0U && !payload.valid()
                   ? release_object(object_id, argument, ObjectKind::kDeviceMemory)
                   : MF_SHARED_INVALID_ARGUMENT;
      break;
    case MF_CLIENT_CONTROL_HOST_MEMORY_REGISTER_V1: {
      const bool writable = (flags & MF_CLIENT_CONTROL_FLAG_WRITE) != 0U;
      const std::uint16_t access =
          flags & (MF_CLIENT_CONTROL_FLAG_READ | MF_CLIENT_CONTROL_FLAG_WRITE);
      if ((flags & MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD) == 0U || access == 0U ||
          (flags & MF_CLIENT_CONTROL_FLAG_PTX) != 0U ||
          object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || !payload.valid()) {
        status = MF_SHARED_INVALID_ARGUMENT;
        break;
      }
      PayloadMapping mapping;
      status = PayloadMapping::map(std::move(payload), argument, writable, !writable, mapping);
      if (status == MF_SHARED_SUCCESS) {
        status = add_mapped_object(ObjectKind::kHostMemory, access, std::move(mapping),
                                   ArtifactSourceRange{}, response_id, response_generation);
      }
      break;
    }
    case MF_CLIENT_CONTROL_HOST_MEMORY_RELEASE_V1:
      status = flags == 0U && !payload.valid()
                   ? release_object(object_id, argument, ObjectKind::kHostMemory)
                   : MF_SHARED_INVALID_ARGUMENT;
      break;
    case MF_CLIENT_CONTROL_ARTIFACT_REGISTER_V1: {
      if (flags != (MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD | MF_CLIENT_CONTROL_FLAG_PTX) ||
          object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || !payload.valid()) {
        status = MF_SHARED_INVALID_ARGUMENT;
        break;
      }
      PayloadMapping mapping;
      status = PayloadMapping::map(std::move(payload), argument, false, true, mapping);
      if (status == MF_SHARED_SUCCESS) {
        const ArtifactSourceRange artifact_source{0U, mapping.size()};
        status = add_mapped_object(ObjectKind::kArtifact, 0U, std::move(mapping), artifact_source,
                                   response_id, response_generation);
      }
      break;
    }
    case MF_CLIENT_CONTROL_KERNEL_REQUEST_REGISTER_V1: {
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_KERNEL_REQUEST_V1) == 0U) {
        status = MF_SHARED_NOT_SUPPORTED;
        break;
      }
      if (flags != MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD ||
          object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || !payload.valid()) {
        status = MF_SHARED_INVALID_ARGUMENT;
        break;
      }
      PayloadMapping mapping;
      status = PayloadMapping::map(std::move(payload), argument, false, true, mapping);
      if (status == MF_SHARED_SUCCESS &&
          mf_client_kernel_request_validate_v1(mapping.data(), mapping.size()) !=
              MF_CLIENT_CONTROL_OK) {
        status = MF_SHARED_INVALID_ARGUMENT;
      }
      if (status == MF_SHARED_SUCCESS) {
        const auto* kernel_request =
            reinterpret_cast<const mf_client_kernel_request_v1*>(mapping.data());
        const uint32_t kernel_operation =
            mf_client_load_le32_v1(kernel_request->bytes + 20);
        status = add_mapped_object(
            ObjectKind::kArtifact, 0U, std::move(mapping),
            ArtifactSourceRange{mf_client_kernel_request_payload_offset_v1(kernel_request),
                                mf_client_kernel_request_payload_size_v1(kernel_request)},
            response_id, response_generation);
        if (status == MF_SHARED_SUCCESS) {
          Object* stored_artifact = nullptr;
          if (resolve(response_id, response_generation, ObjectKind::kArtifact,
                      stored_artifact) == MF_SHARED_SUCCESS) {
            stored_artifact->kernel_operation = kernel_operation;
          }
        }
      }
      break;
    }
    case MF_CLIENT_CONTROL_ARTIFACT_RESOLVE_V1: {
      Object* artifact = nullptr;
      status = flags == 0U && !payload.valid()
                   ? resolve(object_id, argument, ObjectKind::kArtifact, artifact)
                   : MF_SHARED_INVALID_ARGUMENT;
      if (status == MF_SHARED_SUCCESS) {
        reply.payload_fd = artifact->mapped_bytes.fd();
        response_flags = MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD;
      }
      break;
    }
    case MF_CLIENT_CONTROL_ARTIFACT_RELEASE_V1:
      status = flags == 0U && !payload.valid()
                   ? release_object(object_id, argument, ObjectKind::kArtifact)
                   : MF_SHARED_INVALID_ARGUMENT;
      break;
    case MF_CLIENT_CONTROL_ARGUMENT_BLOCK_REGISTER_V1: {
      if (flags != MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD ||
          object_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || !payload.valid()) {
        status = MF_SHARED_INVALID_ARGUMENT;
        break;
      }
      // Read small sealed immutable argument blocks via pread into a 64-byte-aligned heap
      // buffer to avoid mmap/page-fault/munmap TLB shootdowns across daemon worker threads.
      constexpr std::uint64_t kInlineArgumentBlockMaxBytes = UINT64_C(16384);
      PayloadMapping mapping;
      status = (argument > 0U && argument <= kInlineArgumentBlockMaxBytes)
                   ? PayloadMapping::map_inline_immutable(std::move(payload), argument, mapping)
                   : PayloadMapping::map(std::move(payload), argument, false, true, mapping);
      if (status == MF_SHARED_SUCCESS && mapping.size() >= sizeof(mf_argument_block_header_v1)) {
        const auto* header = reinterpret_cast<const mf_argument_block_header_v1*>(mapping.data());
        if (header->flags == MF_ARGUMENT_BLOCK_FLAG_COPY_REGION_V1 &&
            (negotiated_capabilities_ & MF_CLIENT_CAP_COPY_REGION_V1) == 0U) {
          status = MF_SHARED_NOT_SUPPORTED;
        }
      }
      const mf_bda_table_header_v1* bda_hdr = nullptr;
      const mf_bda_table_entry_v1* bda_ent = nullptr;
      if (status == MF_SHARED_SUCCESS) {
        status = validate_argument_block_v1(mapping.data(), mapping.size(), &bda_hdr, &bda_ent);
      }
      if (status == MF_SHARED_SUCCESS) {
        const std::uint64_t bda_off =
            (bda_hdr != nullptr)
                ? static_cast<std::uint64_t>(reinterpret_cast<const std::uint8_t*>(bda_hdr) -
                                             mapping.data())
                : UINT64_C(0);
        const bool has_bda = (bda_hdr != nullptr);
        status = add_mapped_object(ObjectKind::kArgumentBlock, 0U, std::move(mapping),
                                   ArtifactSourceRange{}, response_id, response_generation);
        if (status == MF_SHARED_SUCCESS) {
          if (Object* arg_obj = find(response_id); arg_obj != nullptr) {
            arg_obj->arg_block_validated = true;
            arg_obj->arg_block_has_bda = has_bda;
            arg_obj->arg_block_bda_offset = bda_off;
          }
        }
      }
      break;
    }
    case MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1:
      status = flags == 0U && !payload.valid()
                   ? release_object(object_id, argument, ObjectKind::kArgumentBlock)
                   : MF_SHARED_INVALID_ARGUMENT;
      break;
    case MF_CLIENT_CONTROL_CONTEXT_ACQUIRE_V1:
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_LIVE_CONTEXT_ACCOUNTING_V1) == 0U) {
        status = MF_SHARED_NOT_SUPPORTED;
      } else {
        status = flags == 0U && !payload.valid() && process_registered_ &&
                         object_id == MF_CLIENT_RUNTIME_CONTEXT_ID_V1 &&
                         argument == generation
                     ? process_authority_->context_acquire(process_session_id_)
                     : MF_SHARED_INVALID_ARGUMENT;
      }
      break;
    case MF_CLIENT_CONTROL_CONTEXT_RELEASE_V1:
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_LIVE_CONTEXT_ACCOUNTING_V1) == 0U) {
        status = MF_SHARED_NOT_SUPPORTED;
      } else {
        status = flags == 0U && !payload.valid() && process_registered_ &&
                         object_id == MF_CLIENT_RUNTIME_CONTEXT_ID_V1 &&
                         argument == generation
                     ? process_authority_->context_release(process_session_id_)
                     : MF_SHARED_INVALID_ARGUMENT;
      }
      break;
    case MF_CLIENT_CONTROL_PROCESS_SNAPSHOT_V1: {
      ProcessSnapshotPayload snapshot;
      if (flags != 0U || payload.valid() || object_id != MF_CLIENT_PROCESS_SNAPSHOT_VERSION_V1 ||
          argument != MF_CLIENT_PROCESS_SNAPSHOT_CAPACITY_V1) {
        status = MF_SHARED_INVALID_ARGUMENT;
        break;
      }
      status = process_authority_->snapshot(snapshot);
      if (status == MF_SHARED_SUCCESS) {
        response_id = snapshot.revision;
        response_generation = snapshot.size;
        response_flags = MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD;
        reply.owned_payload = std::move(snapshot.fd);
        reply.payload_fd = reply.owned_payload.get();
      }
      break;
    }
    case MF_CLIENT_CONTROL_DEVICE_SET_PERSISTENCE_MODE_V1:
    case MF_CLIENT_CONTROL_DEVICE_SET_COMPUTE_MODE_V1: {
      const bool persistence = opcode == MF_CLIENT_CONTROL_DEVICE_SET_PERSISTENCE_MODE_V1;
      const std::uint64_t maximum_value =
          persistence ? UINT64_C(1) : MF_DEVICE_POLICY_COMPUTE_MODE_EXCLUSIVE_PROCESS_V1;
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_POLICY_SETTERS_V1) == 0U) {
        status = MF_SHARED_NOT_SUPPORTED;
      } else if (flags != 0U || payload.valid() || object_id != kIdentityRecordId ||
                 argument > maximum_value) {
        status = MF_SHARED_INVALID_ARGUMENT;
      } else if (credentials_.uid != 0U && credentials_.uid != static_cast<uid_t>(geteuid())) {
        status = MF_SHARED_PERMISSION_DENIED;
      } else {
        const std::uint64_t policy_mask = persistence ? MF_DEVICE_POLICY_PERSISTENCE_ENABLED_V1
                                                      : MF_DEVICE_POLICY_COMPUTE_MODE_MASK_V1;
        const std::uint64_t policy_value =
            persistence ? argument : argument << MF_DEVICE_POLICY_COMPUTE_MODE_SHIFT_V1;
        status = registry_authority_->update_policy(object_id, policy_mask, policy_value,
                                                    response_generation);
      }
      break;
    }
    default:
      status = MF_SHARED_NOT_SUPPORTED;
      break;
    }
  }

  if (!observer_ && !process_admitted()) {
    status = MF_SHARED_STALE_HANDLE;
    response_flags = 0U;
    reply.payload_fd = -1;
    terminate_after_response_ = true;
  }

  mf_client_control_response_init_v1(&reply.response, shared_to_control_status(status),
                                     response_flags, request_id, view_id_.daemon_incarnation,
                                     view_id_.view_serial,
                                     status == MF_SHARED_SUCCESS ? response_id : 0U,
                                     status == MF_SHARED_SUCCESS ? response_generation : 0U);
  return reply;
}

bool Session::handle_control_packet(ReceivedPacket packet) noexcept {
  mf_client_control_request_v1 request{};
  std::memcpy(request.bytes, packet.bytes.data(), sizeof(request.bytes));
  if (mf_client_control_request_validate_v1(&request) != MF_CLIENT_CONTROL_OK) {
    return false;
  }
  const std::uint16_t flags = mf_client_load_le16_v1(request.bytes + 14);
  const bool expects_payload = (flags & MF_CLIENT_CONTROL_FLAG_PAYLOAD_FD) != 0U;
  if (packet.descriptor_count != (expects_payload ? 1U : 0U)) {
    return false;
  }
  const bool process_was_admitted = observer_ || process_admitted();
  if (!observer_ && !process_was_admitted && pending_completion_.has_value()) {
    if (deferred_control_.has_value()) {
      return false;
    }
    deferred_control_.emplace(std::move(packet));
    return true;
  }
  UniqueFd payload;
  if (expects_payload) {
    payload = std::move(packet.descriptors[0]);
  }
  const ControlReply reply = control(request, std::move(payload), process_was_admitted);
  const std::array<int, 1> response_fd{reply.payload_fd};
  const bool sent = send_packet(peer_.get(), reply.response.bytes,
                                reply.payload_fd >= 0 ? std::span<const int>(response_fd)
                                                      : std::span<const int>{});
  return sent && !terminate_after_response_;
}

mf_shared_status_v1 launch_cpu_artifact(void* owner,std::span<const backend::Argument> arguments,
    backend::LaunchDimensions dimensions,std::stop_token cancellation) {
  const auto result=static_cast<PreparedModule*>(owner)->launch(arguments,dimensions,cancellation);
  if (result.ok()) return MF_SHARED_SUCCESS;
  if (result.diagnostic->error == backend::cpu::ExecutionError::UnsupportedOperation) {
    return MF_SHARED_NOT_SUPPORTED;
  }
  if (result.diagnostic->error == backend::cpu::ExecutionError::InvalidArtifact ||
      result.diagnostic->error == backend::cpu::ExecutionError::SchemaMismatch) {
    return MF_SHARED_MALFORMED;
  }
  if (result.diagnostic->error == backend::cpu::ExecutionError::PlacementUnavailable ||
      result.diagnostic->error == backend::cpu::ExecutionError::PlacementPinLost) {
    return MF_SHARED_DEVICE_LOST;
  }
  if (result.diagnostic->error == backend::cpu::ExecutionError::Cancelled) {
    return MF_SHARED_STALE_HANDLE;
  }
  if (result.diagnostic->error == backend::cpu::ExecutionError::System) {
    return MF_SHARED_SYSTEM_ERROR;
  }
  return MF_SHARED_INVALID_ARGUMENT;
}

mf_shared_status_v1 Session::process_command(const mf_ring_descriptor_v1& command,
                                             std::uint64_t& result_id,
                                             std::uint64_t& result_generation,
                                             std::uint64_t& timeline, std::uint64_t& detail,
                                             bool& memory_active,
                                             std::uint64_t& async_ticket,
                                             SmallPinIds& pinned_ids) {
  result_id = command.target_id;
  result_generation = 0U;
  timeline = 0U;
  detail = 0U;
  memory_active = false;
  async_ticket = 0U;
  pinned_ids.clear();
  if (observer_) {
    return MF_SHARED_NOT_SUPPORTED;
  }
  if (command.request_id == 0U || command.target_id == 0U) {
    return MF_SHARED_MALFORMED;
  }

  switch (command.opcode) {
  case MF_RING_OPCODE_NOOP:
    result_generation = 1U;
    return MF_SHARED_SUCCESS;
  case MF_RING_OPCODE_MEMORY_ALLOC:
    if (command.target_id != MF_CLIENT_RUNTIME_CONTEXT_ID_V1 || command.arguments[0] == 0U ||
        command.arguments[1] == 0U || (command.arguments[1] & (command.arguments[1] - 1U)) != 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    return add_owned_object(ObjectKind::kDeviceMemory, command.arguments[0], result_id,
                            result_generation);
  case MF_RING_OPCODE_MEMORY_FREE:
    result_generation = command.arguments[0];
    return release_object(command.target_id, command.arguments[0], ObjectKind::kDeviceMemory);
  case MF_RING_OPCODE_MODULE_LOAD: {
    Object* artifact = nullptr;
    if (resolve(command.target_id, command.arguments[0], ObjectKind::kArtifact, artifact) !=
        MF_SHARED_SUCCESS) {
      return MF_SHARED_STALE_HANDLE;
    }
    if (artifact->artifact_source.size == 0U ||
        artifact->artifact_source.offset > artifact->byte_size() ||
        artifact->artifact_source.size > artifact->byte_size() - artifact->artifact_source.offset) {
      return MF_SHARED_MALFORMED;
    }
    const std::string_view ptx(
        reinterpret_cast<const char*>(artifact->data() + artifact->artifact_source.offset),
        static_cast<std::size_t>(artifact->artifact_source.size));
    const compiler::ptx::ParseResult parsed = compiler::ptx::parse(ptx);
    if (!parsed.ok()) {
      return MF_SHARED_MALFORMED;
    }
    compiler::SerializationResult serialized = compiler::serialize_kernel(*parsed.kernel);
    if (!serialized.ok()) {
      return MF_SHARED_MALFORMED;
    }
    const std::stop_token cancellation = process_stop_token();
    auto prepared = execution_->prepare(static_cast<std::uint32_t>(credentials_.uid),
                                        *parsed.kernel, std::move(serialized.text), cancellation);
    if (cancellation.stop_requested()) {
      return MF_SHARED_STALE_HANDLE;
    }
    if (!prepared.ok()) {
      std::cerr << "metafluxd: module preparation failed mode="
                << cpu_execution_mode_name(execution_->mode()) << " peer-uid=" << credentials_.uid
                << " diagnostic=" << prepared.diagnostic << '\n';
      return module_preparation_status(prepared.error);
    }
    const mf_shared_status_v1 added =
        add_module(std::move(prepared.module), result_id, result_generation);
    if (added != MF_SHARED_SUCCESS) {
      return added;
    }
    Object* module_object=nullptr;
    if (resolve(result_id,result_generation,ObjectKind::kModule,module_object)!=MF_SHARED_SUCCESS)
      return MF_SHARED_STALE_HANDLE;
    module_object->kernel_operation=artifact->kernel_operation;
    runtime::CpuKernel cpu{module_object->prepared_module.get(),launch_cpu_artifact,
        module_object->prepared_module->executor_name(),
        module_object->prepared_module->accesses_global_memory(),module_object->prepared_module};
    module_object->runtime_kernel=runtime_session_.prepare(*parsed.kernel,module_object->kernel_operation,cpu);
    if (!module_object->runtime_kernel) {
      (void)release_object(result_id, result_generation, ObjectKind::kModule);
      result_id = command.target_id;
      result_generation = 0U;
      return MF_SHARED_SYSTEM_ERROR;
    }
    backend_kind_=module_object->runtime_kernel->preferred_backend();
    return MF_SHARED_SUCCESS;
  }
  case MF_RING_OPCODE_MODULE_UNLOAD:
    result_generation = command.arguments[0];
    return release_object(command.target_id, command.arguments[0], ObjectKind::kModule);
  case MF_RING_OPCODE_COPY: {
    Object* destination = nullptr;
    Object* source = nullptr;
    std::uint64_t destination_offset = 0U;
    std::uint64_t source_offset = 0U;
    std::uint64_t byte_count = 0U;
    result_generation = command.arguments[0];
    mf_shared_status_v1 destination_status = MF_SHARED_SUCCESS;
    mf_shared_status_v1 source_status = MF_SHARED_SUCCESS;
    if (command.flags == MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1 ||
        command.flags == MF_RING_COPY_FLAG_DIRECT_HOST_DESTINATION_V1) {
      Object* device_memory = nullptr;
      const bool host_is_source = command.flags == MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1;
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_DIRECT_HOST_COPY_V1) == 0U) {
        return MF_SHARED_NOT_SUPPORTED;
      }
      if (!host_address_space_.valid()) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      const mf_shared_status_v1 resolve_status =
          resolve_memory(command.target_id, command.arguments[0], host_is_source, device_memory);
      if (resolve_status != MF_SHARED_SUCCESS) {
        return resolve_status;
      }
      const std::uint64_t host_address = command.arguments[1];
      const std::uint64_t device_offset = command.arguments[2];
      byte_count = command.arguments[3];
      if (device_memory->kind != ObjectKind::kDeviceMemory || byte_count == 0U ||
          device_offset > device_memory->byte_size() ||
          byte_count > device_memory->byte_size() - device_offset) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      const bool discard_contents =
          host_is_source && device_offset == 0U && byte_count == device_memory->logical_byte_size;
      const mf_shared_status_v1 res_status =
          ensure_object_resident(*device_memory, host_is_source, discard_contents, nullptr, 0U,
                                 false, /*for_gpu_launch=*/false);
      if (res_status != MF_SHARED_SUCCESS) {
        return res_status;
      }
      if (host_is_source && !device_memory->has_device_buffer() &&
          device_memory->mutable_data() == nullptr) {
        return MF_SHARED_INVALID_ARGUMENT;
      }
      mf_shared_status_v1 copy_status = MF_SHARED_SUCCESS;
      const bool time_h2d =
          host_is_source && nvme_tier_enabled_ && (byte_count >= nvme_policy_.min_tier_bytes);
      const std::uint64_t h2d_t0 = time_h2d ? monotonic_time_ns() : UINT64_C(0);
      if (device_memory->has_device_buffer() && device_memory->mutable_data() == nullptr) {
        constexpr std::size_t kBounceBytes = 65536U;
        std::vector<std::uint8_t> bounce(
            static_cast<std::size_t>(std::min<std::uint64_t>(byte_count, kBounceBytes)));
        std::uint64_t copied = 0U;
        while (copied < byte_count && copy_status == MF_SHARED_SUCCESS) {
          const std::uint64_t chunk =
              std::min<std::uint64_t>(byte_count - copied, bounce.size());
          if (host_is_source) {
            copy_status = copy_peer_memory(host_address_space_.get(), host_address + copied,
                                           bounce.data(), chunk, true);
            if (copy_status == MF_SHARED_SUCCESS) {
              copy_status =
                  device_memory->device_buffer.upload(bounce.data(), chunk, device_offset + copied);
            }
          } else {
            copy_status = device_memory->device_buffer.download(bounce.data(), chunk,
                                                                device_offset + copied);
            if (copy_status == MF_SHARED_SUCCESS) {
              copy_status = copy_peer_memory(host_address_space_.get(), host_address + copied,
                                             bounce.data(), chunk, false);
            }
          }
          copied += chunk;
        }
      } else {
        std::uint8_t* device_bytes =
            host_is_source ? device_memory->mutable_data() + static_cast<std::size_t>(device_offset)
                           : const_cast<std::uint8_t*>(device_memory->data()) +
                                 static_cast<std::size_t>(device_offset);
        copy_status = copy_peer_memory_fast(host_address_space_.get(), credentials_.pid,
                                            host_address, device_bytes, byte_count, host_is_source,
                                            peer_vm_io_state_, peer_copy_pool_);
      }
      if (time_h2d) {
        tier_stats_.h2d_copy_ns += monotonic_time_ns() - h2d_t0;
      }
      if (copy_status == MF_SHARED_SUCCESS) {
        if (host_is_source) {
          (void)copy_path_statistics_->direct_host_source_operations.fetch_add(
              1U, std::memory_order_relaxed);
          (void)copy_path_statistics_->direct_host_source_bytes.fetch_add(
              byte_count, std::memory_order_relaxed);
        } else {
          (void)copy_path_statistics_->direct_host_destination_operations.fetch_add(
              1U, std::memory_order_relaxed);
          (void)copy_path_statistics_->direct_host_destination_bytes.fetch_add(
              byte_count, std::memory_order_relaxed);
        }
        memory_active = true;
        if (host_is_source && nvme_tier_enabled_) {
          constexpr std::uint64_t kBulkColdCopyMinBytes =
              UINT64_C(4) * UINT64_C(1024) * UINT64_C(1024);
          if (byte_count >= kBulkColdCopyMinBytes &&
              consecutive_cold_h2d_copies_ < std::numeric_limits<std::uint32_t>::max()) {
            ++consecutive_cold_h2d_copies_;
          }
          if (consecutive_cold_tier_allocs_ >= 3U || consecutive_cold_h2d_copies_ >= 3U) {
            const std::array<std::uint64_t, 1U> exclude_self{device_memory->id};
            proactive_writeback_cold_dirty_l2(exclude_self, /*bulk_cold_load=*/true);
          }
        }
      }
      return copy_status;
    }
    if (command.flags == MF_RING_COPY_FLAG_REGION_ARGUMENT_BLOCK_V1) {
      Object* argument_block = nullptr;
      if ((negotiated_capabilities_ & MF_CLIENT_CAP_COPY_REGION_V1) == 0U) {
        return MF_SHARED_NOT_SUPPORTED;
      }
      if (command.arguments[1] != 0U || command.arguments[2] != 0U || command.arguments[3] != 0U) {
        return MF_SHARED_MALFORMED;
      }
      const mf_shared_status_v1 argument_status = resolve(
          command.target_id, command.arguments[0], ObjectKind::kArgumentBlock, argument_block);
      if (argument_status != MF_SHARED_SUCCESS) {
        return argument_status;
      }
      const mf_shared_status_v1 validation_status =
          mf_client_copy_region_argument_block_validate_v1(argument_block->data(),
                                                           argument_block->byte_size());
      if (validation_status != MF_SHARED_SUCCESS) {
        return validation_status;
      }
      const auto* entries = reinterpret_cast<const mf_argument_entry_v1*>(
          argument_block->data() + sizeof(mf_argument_block_header_v1));
      const mf_argument_entry_v1& destination_entry = entries[MF_COPY_REGION_DESTINATION_INDEX_V1];
      const mf_argument_entry_v1& source_entry = entries[MF_COPY_REGION_SOURCE_INDEX_V1];
#if METAFLUX_DAEMON_CDEV_BACKEND
      if (cdev_worker_ != nullptr) {
      metaflux::transport::cdev::CdevObjectTableResolver resolver(
          this, &Session::cdev_object_lookup, this, &Session::cdev_memory_import,
          cdev_backend_instance_, cdev_backend_context_);
      metaflux::transport::cdev::CdevCopyResolution resolution{};
      const mf_shared_status_v1 resolve_status = resolver.resolve_copy(&command, &resolution);
      if (resolve_status != MF_SHARED_SUCCESS) {
        return resolve_status;
      }
      mf_backend_copy_v1 backend_copy{};
      backend_copy.struct_size = sizeof(backend_copy);
      backend_copy.destination = resolution.destination;
      backend_copy.destination_offset = resolution.destination_offset;
      backend_copy.source = resolution.source;
      backend_copy.source_offset = resolution.source_offset;
      backend_copy.byte_count = resolution.byte_count;
      const mf_shared_status_v1 destination_retain =
          cdev_retain_reference(resolution.destination_reference);
      const mf_shared_status_v1 source_retain =
          destination_retain == MF_SHARED_SUCCESS
              ? cdev_retain_reference(resolution.source_reference)
              : destination_retain;
      if (destination_retain != MF_SHARED_SUCCESS || source_retain != MF_SHARED_SUCCESS) {
        cdev_release_reference(resolution.destination_reference);
        cdev_release_reference(resolution.source_reference);
        return source_retain;
      }
      const mf_shared_status_v1 copy_status = cdev_backend_status(
          cdev_backend_api_->copy(cdev_backend_instance_, cdev_backend_queue_, &backend_copy, 0U));
      cdev_release_reference(resolution.destination_reference);
      cdev_release_reference(resolution.source_reference);
      if (copy_status != MF_SHARED_SUCCESS) {
        return copy_status;
      }
      metaflux::transport::cdev::CdevObjectTableView destination_view{};
      metaflux::transport::cdev::CdevObjectTableView source_view{};
      const mf_shared_status_v1 destination_view_status =
          cdev_object_lookup(this, destination_entry.object_id, destination_entry.object_generation,
                             0U, true, &destination_view);
      const mf_shared_status_v1 source_view_status = cdev_object_lookup(
          this, source_entry.object_id, source_entry.object_generation, 0U, false, &source_view);
      byte_count = resolution.byte_count;
      if (destination_view_status == MF_SHARED_SUCCESS &&
          destination_view.object_kind == MF_OBJECT_TYPE_HOST_MEMORY) {
        (void)copy_path_statistics_->staged_host_destination_operations.fetch_add(
            1U, std::memory_order_relaxed);
        (void)copy_path_statistics_->staged_host_destination_bytes.fetch_add(
            byte_count, std::memory_order_relaxed);
      }
      if (source_view_status == MF_SHARED_SUCCESS &&
          source_view.object_kind == MF_OBJECT_TYPE_HOST_MEMORY) {
        (void)copy_path_statistics_->staged_host_source_operations.fetch_add(
            1U, std::memory_order_relaxed);
        (void)copy_path_statistics_->staged_host_source_bytes.fetch_add(byte_count,
                                                                        std::memory_order_relaxed);
      }
      memory_active = true;
      return MF_SHARED_SUCCESS;
      }
#endif
      destination_status = resolve_memory(destination_entry.object_id,
                                          destination_entry.object_generation, true, destination);
      source_status =
          resolve_memory(source_entry.object_id, source_entry.object_generation, false, source);
      destination_offset = destination_entry.value;
      source_offset = source_entry.value;
      byte_count = entries[MF_COPY_REGION_BYTE_COUNT_INDEX_V1].value;
    } else if (command.flags == 0U) {
      destination_status =
          resolve_memory(command.target_id, command.arguments[0], true, destination);
      source_status = resolve_memory(command.arguments[1], command.arguments[2], false, source);
      byte_count = command.arguments[3];
    } else {
      return MF_SHARED_MALFORMED;
    }
    if (destination_status != MF_SHARED_SUCCESS) {
      return destination_status;
    }
    if (source_status != MF_SHARED_SUCCESS) {
      return source_status;
    }
    if (byte_count == 0U || destination_offset > destination->byte_size() ||
        source_offset > source->byte_size() ||
        byte_count > destination->byte_size() - destination_offset ||
        byte_count > source->byte_size() - source_offset) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (nvme_tier_enabled_) {
      const bool discard_dst = (destination != source) && (destination_offset == 0U) &&
                               (byte_count == destination->logical_byte_size);
      const mf_shared_status_v1 dst_res =
          ensure_object_resident(*destination, true, discard_dst, nullptr, 0U, false,
                                 /*for_gpu_launch=*/false);
      if (dst_res != MF_SHARED_SUCCESS) {
        return dst_res;
      }
      ++destination->tier_pin_count;
      const mf_shared_status_v1 src_res =
          (source == destination)
              ? MF_SHARED_SUCCESS
              : ensure_object_resident(*source, false, false, nullptr, 0U, false,
                                       /*for_gpu_launch=*/false);
      if (destination->tier_pin_count > 0U) {
        --destination->tier_pin_count;
      }
      if (src_res != MF_SHARED_SUCCESS) {
        return src_res;
      }
    }
    if ((!destination->has_device_buffer() && destination->mutable_data() == nullptr) ||
        (!source->has_device_buffer() && source->data() == nullptr)) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (destination->mutable_data() != nullptr && source->data() != nullptr) {
      std::uint8_t* dst_ptr =
          destination->mutable_data() + static_cast<std::size_t>(destination_offset);
      const std::uint8_t* src_ptr =
          source->data() + static_cast<std::size_t>(source_offset);
      constexpr std::uint64_t kParallelLocalCopyMinBytes =
          UINT64_C(2) * UINT64_C(1024) * UINT64_C(1024);
      const auto dst_addr = reinterpret_cast<std::uintptr_t>(dst_ptr);
      const auto src_addr = reinterpret_cast<std::uintptr_t>(src_ptr);
      const bool disjoint_ptrs =
          (dst_addr >= src_addr ? (dst_addr - src_addr) >= byte_count
                                : (src_addr - dst_addr) >= byte_count);
      const bool parallel_eligible =
          (destination->kind == ObjectKind::kDeviceMemory &&
           (source->kind == ObjectKind::kDeviceMemory ||
            source->kind == ObjectKind::kHostMemory)) ||
          (destination->kind == ObjectKind::kHostMemory &&
           source->kind == ObjectKind::kDeviceMemory);
      const bool time_h2d =
          nvme_tier_enabled_ && (source->kind == ObjectKind::kHostMemory) &&
          (destination->kind == ObjectKind::kDeviceMemory) &&
          (byte_count >= nvme_policy_.min_tier_bytes);
      const std::uint64_t h2d_t0 = time_h2d ? monotonic_time_ns() : UINT64_C(0);
      if (parallel_eligible && byte_count >= kParallelLocalCopyMinBytes && disjoint_ptrs) {
        peer_copy_pool_.copy_local(dst_ptr, src_ptr, static_cast<std::size_t>(byte_count));
      } else {
        std::memmove(dst_ptr, src_ptr, static_cast<std::size_t>(byte_count));
      }
      if (time_h2d) {
        tier_stats_.h2d_copy_ns += monotonic_time_ns() - h2d_t0;
      }
    } else if (destination->has_device_buffer() && source->data() != nullptr) {
      const mf_shared_status_v1 st = destination->device_buffer.upload(
          source->data() + static_cast<std::size_t>(source_offset), byte_count, destination_offset);
      if (st != MF_SHARED_SUCCESS) {
        return st;
      }
    } else if (source->has_device_buffer() && destination->mutable_data() != nullptr) {
      const mf_shared_status_v1 st = source->device_buffer.download(
          destination->mutable_data() + static_cast<std::size_t>(destination_offset), byte_count,
          source_offset);
      if (st != MF_SHARED_SUCCESS) {
        return st;
      }
    } else if (destination->has_device_buffer() && source->has_device_buffer()) {
      constexpr std::size_t kBounceBytes = 65536U;
      std::vector<std::uint8_t> bounce(
          static_cast<std::size_t>(std::min<std::uint64_t>(byte_count, kBounceBytes)));
      std::uint64_t copied = 0U;
      while (copied < byte_count) {
        const std::uint64_t chunk = std::min<std::uint64_t>(byte_count - copied, bounce.size());
        mf_shared_status_v1 st =
            source->device_buffer.download(bounce.data(), chunk, source_offset + copied);
        if (st == MF_SHARED_SUCCESS) {
          st = destination->device_buffer.upload(bounce.data(), chunk, destination_offset + copied);
        }
        if (st != MF_SHARED_SUCCESS) {
          return st;
        }
        copied += chunk;
      }
    } else {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (source->kind == ObjectKind::kHostMemory) {
      (void)copy_path_statistics_->staged_host_source_operations.fetch_add(
          1U, std::memory_order_relaxed);
      (void)copy_path_statistics_->staged_host_source_bytes.fetch_add(byte_count,
                                                                      std::memory_order_relaxed);
    }
    if (destination->kind == ObjectKind::kHostMemory) {
      (void)copy_path_statistics_->staged_host_destination_operations.fetch_add(
          1U, std::memory_order_relaxed);
      (void)copy_path_statistics_->staged_host_destination_bytes.fetch_add(
          byte_count, std::memory_order_relaxed);
    }
    if (source->kind == ObjectKind::kHostMemory &&
        destination->kind == ObjectKind::kDeviceMemory && nvme_tier_enabled_) {
      constexpr std::uint64_t kBulkColdCopyMinBytes =
          UINT64_C(4) * UINT64_C(1024) * UINT64_C(1024);
      if (byte_count >= kBulkColdCopyMinBytes &&
          consecutive_cold_h2d_copies_ < std::numeric_limits<std::uint32_t>::max()) {
        ++consecutive_cold_h2d_copies_;
      }
      if (consecutive_cold_tier_allocs_ >= 3U || consecutive_cold_h2d_copies_ >= 3U) {
        const std::array<std::uint64_t, 1U> exclude_self{destination->id};
        proactive_writeback_cold_dirty_l2(exclude_self, /*bulk_cold_load=*/true);
      }
    }
    memory_active = true;
    return MF_SHARED_SUCCESS;
  }
  case MF_RING_OPCODE_LAUNCH:
    result_generation = command.arguments[0];
    return process_launch(command, memory_active, async_ticket, pinned_ids);
  case MF_RING_OPCODE_EVENT_RECORD:
    result_generation = command.arguments[0];
    if (command.target_id != MF_CLIENT_RUNTIME_EVENT_ID_V1 ||
        command.arguments[0] != MF_CLIENT_RUNTIME_EVENT_GENERATION_V1 ||
        command.arguments[1] == 0U) {
      return MF_SHARED_STALE_HANDLE;
    }
    event_timeline_ = command.arguments[1];
    timeline = event_timeline_;
    return MF_SHARED_SUCCESS;
  case MF_RING_OPCODE_EVENT_WAIT:
    result_generation = command.arguments[0];
    if (command.target_id != MF_CLIENT_RUNTIME_EVENT_ID_V1 ||
        command.arguments[0] != MF_CLIENT_RUNTIME_EVENT_GENERATION_V1) {
      return MF_SHARED_STALE_HANDLE;
    }
    if (event_timeline_ < command.arguments[1]) {
      return MF_SHARED_WOULD_BLOCK;
    }
    timeline = event_timeline_;
    return MF_SHARED_SUCCESS;
  case MF_RING_OPCODE_QUEUE_SYNCHRONIZE:
  case MF_RING_OPCODE_QUEUE_CANCEL:
    if (trace_execution_) {
      flush_trace_buffer();
    }
    result_generation = MF_CLIENT_QUEUE_GENERATION_V1;
    return command.target_id == MF_CLIENT_SUBMISSION_QUEUE_ID_V1 ? MF_SHARED_SUCCESS
                                                                 : MF_SHARED_STALE_HANDLE;
  default:
    return MF_SHARED_NOT_SUPPORTED;
  }
}

mf_shared_status_v1 Session::pump_once() noexcept {
  if (pending_completion_.has_value()) {
    const mf_shared_status_v1 status =
        mf_client_ring_try_submit_v1(&completion_, &*pending_completion_);
    if (status == MF_SHARED_SUCCESS) {
      pending_completion_.reset();
      if (terminate_after_response_) {
        return MF_SHARED_STALE_HANDLE;
      }
    }
    return status;
  }

  if (!in_flight_launches_.empty()) {
    const std::size_t inflight_count = in_flight_launches_.size();
    const bool must_poll =
        inflight_count >= (kMaxInFlightGpuLaunches - 32U) || (pump_retire_skip_++ & 15U) == 0U;
    if (must_poll) {
      const mf_shared_status_v1 retire_st = retire_completed_gpu_launches(false);
      if (retire_st != MF_SHARED_SUCCESS) {
        return retire_st;
      }
      if (in_flight_launches_.size() < inflight_count) {
        pump_retire_skip_ = 0U;
      }
    }
    if (in_flight_launches_.size() >= kMaxInFlightGpuLaunches) {
      (void)retire_oldest_in_flight_launch();
      if (pending_completion_.has_value()) {
        return MF_SHARED_WOULD_BLOCK;
      }
      if (terminate_after_response_) {
        return MF_SHARED_STALE_HANDLE;
      }
      const mf_shared_status_v1 more_st = retire_completed_gpu_launches(false);
      if (more_st != MF_SHARED_SUCCESS) {
        return more_st;
      }
    }
  }

  mf_ring_descriptor_v1 command{};
  if (deferred_ring_command_.has_value()) {
    command = *deferred_ring_command_;
    deferred_ring_command_.reset();
  } else {
    const mf_shared_status_v1 consume_status =
        mf_client_ring_try_consume_v1(&submission_, &command);
    if (consume_status != MF_SHARED_SUCCESS) {
      return consume_status;
    }
  }

  // Drain in-flight GPU batches ONLY for commands with ordering or memory visibility
  // dependency on GPU work (D2H/D2D/pinned COPY, SYNC, EVENT_WAIT, UNLOAD). Pure ring
  // commands (NOOP / MEMORY_ALLOC / MODULE_LOAD), unpinned MEMORY_FREE (release_object
  // drains if object->tier_pin_count != 0U), EVENT_RECORD (its completion queues in
  // strict FIFO order behind prior GPU launches, while EVENT_WAIT still drains),
  // unpinned resident direct H2D COPY (zero in-flight GPU dependency), and LAUNCH
  // overlap without stalling the GPU!
  bool requires_gpu_drain =
      command.opcode != MF_RING_OPCODE_LAUNCH &&
      command.opcode != MF_RING_OPCODE_MEMORY_ALLOC &&
      command.opcode != MF_RING_OPCODE_MEMORY_FREE &&
      command.opcode != MF_RING_OPCODE_MODULE_LOAD &&
      command.opcode != MF_RING_OPCODE_EVENT_RECORD &&
      command.opcode != MF_RING_OPCODE_NOOP;
  if (requires_gpu_drain && !in_flight_launches_.empty() &&
      command.opcode == MF_RING_OPCODE_COPY) {
    const bool any_host_write = std::any_of(
        in_flight_launches_.begin(), in_flight_launches_.end(),
        [](const PendingGpuLaunch& l) noexcept {
          return l.writes_host_memory && !l.pinned_ids.empty();
        });
    if (!any_host_write) {
      if (command.flags == MF_RING_COPY_FLAG_DIRECT_HOST_SOURCE_V1) {
        Object* dst = nullptr;
        if (resolve_memory(command.target_id, command.arguments[0], true, dst) ==
                MF_SHARED_SUCCESS &&
            dst != nullptr && dst->kind == ObjectKind::kDeviceMemory &&
            dst->tier_pin_count == 0U && dst->memory_tier != MemoryTier::kL3Nvme &&
            dst->mutable_data() != nullptr) {
          requires_gpu_drain = false;
        }
      } else if (command.flags == 0U) {
        Object* dst = nullptr;
        Object* src = nullptr;
        if (resolve_memory(command.target_id, command.arguments[0], true, dst) ==
                MF_SHARED_SUCCESS &&
            resolve_memory(command.arguments[1], command.arguments[2], false, src) ==
                MF_SHARED_SUCCESS &&
            dst != nullptr && src != nullptr && dst->kind == ObjectKind::kDeviceMemory &&
            src->kind == ObjectKind::kHostMemory && dst->tier_pin_count == 0U &&
            src->tier_pin_count == 0U && dst->memory_tier != MemoryTier::kL3Nvme &&
            dst->mutable_data() != nullptr && src->data() != nullptr) {
          requires_gpu_drain = false;
        }
      } else if (command.flags == MF_RING_COPY_FLAG_REGION_ARGUMENT_BLOCK_V1
#if METAFLUX_DAEMON_CDEV_BACKEND
                 && cdev_worker_ == nullptr
#endif
      ) {
        Object* arg_block = nullptr;
        if ((negotiated_capabilities_ & MF_CLIENT_CAP_COPY_REGION_V1) != 0U &&
            command.arguments[1] == 0U && command.arguments[2] == 0U &&
            command.arguments[3] == 0U &&
            resolve(command.target_id, command.arguments[0], ObjectKind::kArgumentBlock,
                    arg_block) == MF_SHARED_SUCCESS &&
            arg_block != nullptr &&
            mf_client_copy_region_argument_block_validate_v1(
                arg_block->data(), arg_block->byte_size()) == MF_SHARED_SUCCESS) {
          const auto* entries = reinterpret_cast<const mf_argument_entry_v1*>(
              arg_block->data() + sizeof(mf_argument_block_header_v1));
          const mf_argument_entry_v1& dst_entry = entries[MF_COPY_REGION_DESTINATION_INDEX_V1];
          const mf_argument_entry_v1& src_entry = entries[MF_COPY_REGION_SOURCE_INDEX_V1];
          Object* dst = nullptr;
          Object* src = nullptr;
          if (resolve_memory(dst_entry.object_id, dst_entry.object_generation, true, dst) ==
                  MF_SHARED_SUCCESS &&
              resolve_memory(src_entry.object_id, src_entry.object_generation, false, src) ==
                  MF_SHARED_SUCCESS &&
              dst != nullptr && src != nullptr && dst->kind == ObjectKind::kDeviceMemory &&
              src->kind == ObjectKind::kHostMemory && dst->tier_pin_count == 0U &&
              src->tier_pin_count == 0U && dst->memory_tier != MemoryTier::kL3Nvme &&
              dst->mutable_data() != nullptr && src->data() != nullptr) {
            requires_gpu_drain = false;
          }
        }
      }
    }
  }
  // Coalesced QUEUE_SYNCHRONIZE fast path: when GPU launches are in flight, append the
  // SYNC completion directly behind them and drain in ONE wait + ONE record_work_batch +
  // ONE completion ring batch push (saves a mutex lock, telemetry publish, and SEQ_CST fence).
  if (command.opcode == MF_RING_OPCODE_QUEUE_SYNCHRONIZE && !in_flight_launches_.empty() &&
      !observer_ && command.request_id != 0U &&
      command.target_id == MF_CLIENT_SUBMISSION_QUEUE_ID_V1 && process_admitted()) {
    if (trace_execution_) {
      flush_trace_buffer();
    }
    const bool single_l1_sync =
        (in_flight_launches_.size() == 1U && unflushed_l2_launches_ == 0U &&
         in_flight_launches_.front().async_ticket != 0U);
    if (single_l1_sync) {
      last_pump_single_sync_ = true;
      if (sync_pingpong_streak_ < 16U) {
        ++sync_pingpong_streak_;
      }
    }
    mf_ring_descriptor_v1 sync_comp{};
    sync_comp.opcode = MF_RING_OPCODE_COMPLETION;
    sync_comp.flags = command.flags;
    sync_comp.request_id = command.request_id;
    sync_comp.target_id = command.target_id;
    sync_comp.arguments[0] = static_cast<std::uint32_t>(MF_SHARED_SUCCESS);
    sync_comp.arguments[1] = MF_CLIENT_QUEUE_GENERATION_V1;
    sync_comp.arguments[2] = 0U;
    sync_comp.arguments[3] = 0U;
#if METAFLUX_DAEMON_VULKAN_EXECUTION
    if (single_l1_sync && !pending_completion_.has_value() && !terminate_after_response_ &&
        vulkan_host_fence_ptr_ != nullptr) {
      flush_gpu_batch_if_dirty();
      std::uint32_t fast_target_tl32 = 0U;
      if (backend::vulkan::VulkanExecutionRoute::fast_ticket_timeline_u32(
              in_flight_launches_.front().async_ticket, fast_target_tl32) &&
          fast_target_tl32 != 0U && fast_target_tl32 < UINT32_C(0x70000000)) {
        const std::uint32_t* const fence_ptr = vulkan_host_fence_ptr_;
        const std::uint32_t hint_next = (vulkan_host_fence_hint_slot_ + 1U) & 15U;
        const std::uint32_t hint_cur = vulkan_host_fence_hint_slot_ & 15U;
        bool gpu_ready = false;
        for (std::uint32_t spin = 0U; spin < 10240U; ++spin) {
          const std::uint32_t vn = __atomic_load_n(fence_ptr + hint_next, __ATOMIC_ACQUIRE);
          if (__builtin_expect(vn >= fast_target_tl32 && vn < UINT32_C(0x80000000), 0)) {
            vulkan_host_fence_hint_slot_ = hint_next;
            gpu_ready = true;
            break;
          }
          const std::uint32_t vc = __atomic_load_n(fence_ptr + hint_cur, __ATOMIC_ACQUIRE);
          if (__builtin_expect(vc >= fast_target_tl32 && vc < UINT32_C(0x80000000), 0)) {
            gpu_ready = true;
            break;
          }
          if (__builtin_expect((spin & 7U) == 0U, 0)) {
            for (std::uint32_t s = 0U; s < 16U; ++s) {
              const std::uint32_t v = __atomic_load_n(fence_ptr + s, __ATOMIC_ACQUIRE);
              if (v >= fast_target_tl32 && v < UINT32_C(0x80000000)) {
                vulkan_host_fence_hint_slot_ = s;
                gpu_ready = true;
                break;
              }
            }
            if (gpu_ready) {
              break;
            }
          }
#if defined(__x86_64__) || defined(_M_X64)
          __builtin_ia32_pause();
#elif defined(__aarch64__)
          __asm__ __volatile__("yield");
#endif
        }
        if (__builtin_expect(gpu_ready, 1)) {
          PendingGpuLaunch done_launch = std::move(in_flight_launches_.front());
          in_flight_launches_.pop_front();
          unpin_launch_objects(done_launch.pinned_ids);
          recycle_pinned_ids(done_launch.pinned_ids);
          std::array<mf_ring_descriptor_v1, 2U> comp2{done_launch.completion, sync_comp};
          const mf_shared_status_v1 bsub =
              mf_client_ring_try_submit_batch_v1(&completion_, comp2.data(), 2U);
          burst_flushes_since_idle_ = 0U;
          // Overlap telemetry update + UniQueue fence sync & next-slot preopen with client wake-up.
          const std::uint64_t end_ns = monotonic_time_ns_coarse();
          const std::uint64_t min_start =
              done_launch.work_start_ns != 0U ? done_launch.work_start_ns : end_ns;
          const std::uint64_t work_end = end_ns >= min_start ? end_ns : min_start;
          (void)registry_authority_->record_work_batch(
              2U, min_start, work_end,
              done_launch.memory_active ? min_start : UINT64_MAX, done_launch.memory_active);
          if (vulkan_route_ref_ != nullptr) {
            vulkan_route_ref_->poll_and_preopen_next_slot();
          } else {
            bool synced_done = false;
            (void)runtime_session_.poll_launch(done_launch.async_ticket, synced_done);
          }
          if (__builtin_expect(bsub == MF_SHARED_SUCCESS, 1)) {
            return MF_SHARED_SUCCESS;
          }
          if (bsub == MF_SHARED_WOULD_BLOCK) {
            const mf_shared_status_v1 s0 =
                mf_client_ring_try_submit_v1(&completion_, &comp2[0]);
            if (s0 == MF_SHARED_SUCCESS) {
              const mf_shared_status_v1 s1 =
                  mf_client_ring_try_submit_v1(&completion_, &comp2[1]);
              if (s1 == MF_SHARED_SUCCESS) {
                return MF_SHARED_SUCCESS;
              }
              if (s1 == MF_SHARED_WOULD_BLOCK) {
                pending_completion_ = comp2[1];
              }
              return s1;
            }
            if (s0 == MF_SHARED_WOULD_BLOCK) {
              pending_completion_ = comp2[0];
              in_flight_launches_.push_front(PendingGpuLaunch{
                  .completion = comp2[1],
                  .async_ticket = 0U,
                  .work_start_ns = 0U,
                  .memory_active = false,
                  .flushed = true,
                  .writes_host_memory = false,
                  .pinned_ids = {},
              });
            }
            return s0;
          }
          return bsub;
        }
      }
    }
#endif
    in_flight_launches_.push_back(PendingGpuLaunch{
        .completion = sync_comp,
        .async_ticket = 0U,
        .work_start_ns = monotonic_time_ns_coarse(),
        .memory_active = false,
        .flushed = true,
        .writes_host_memory = false,
        .pinned_ids = {},
    });
    return retire_completed_gpu_launches(true);
  }
  if (requires_gpu_drain && !in_flight_launches_.empty()) {
    const mf_shared_status_v1 drain_st = retire_completed_gpu_launches(true);
    if (drain_st != MF_SHARED_SUCCESS) {
      deferred_ring_command_ = command;
      return drain_st;
    }
  }

  std::uint64_t result_id = command.target_id;
  std::uint64_t result_generation = 0U;
  std::uint64_t timeline = 0U;
  std::uint64_t detail = 0U;
  std::uint64_t async_ticket = 0U;
  if (scratch_pinned_ids_.overflow.capacity() == 0U && !pinned_ids_pool_.empty()) {
    scratch_pinned_ids_.overflow = std::move(pinned_ids_pool_.back());
    pinned_ids_pool_.pop_back();
  }
  scratch_pinned_ids_.clear();
  auto& pinned_ids = scratch_pinned_ids_;
  mf_shared_status_v1 command_status = MF_SHARED_SYSTEM_ERROR;
  const std::uint64_t work_start_ns = monotonic_time_ns_coarse();
  bool memory_active = false;
  if (!process_admitted()) {
    if (!in_flight_launches_.empty()) {
      (void)retire_completed_gpu_launches(true);
    }
    command_status = MF_SHARED_STALE_HANDLE;
    terminate_after_response_ = true;
  } else {
    try {
      command_status = process_command(command, result_id, result_generation, timeline, detail,
                                       memory_active, async_ticket, pinned_ids);
    } catch (const std::bad_alloc&) {
      command_status = MF_SHARED_RESOURCE_EXHAUSTED;
      pending_post_launch_prefetch_.valid = false;
    } catch (...) {
      command_status = MF_SHARED_SYSTEM_ERROR;
      pending_post_launch_prefetch_.valid = false;
    }
    if (async_ticket != 0U && command_status == MF_SHARED_SUCCESS) {
      mf_ring_descriptor_v1 completion{};
      completion.opcode = MF_RING_OPCODE_COMPLETION;
      completion.flags = command.flags;
      completion.request_id = command.request_id;
      completion.target_id = result_id;
      completion.arguments[0] = static_cast<std::uint32_t>(MF_SHARED_SUCCESS);
      completion.arguments[1] = result_generation;
      completion.arguments[2] = timeline;
      completion.arguments[3] = detail;
      in_flight_launches_.push_back(PendingGpuLaunch{
          .completion = completion,
          .async_ticket = async_ticket,
          .work_start_ns = work_start_ns,
          .memory_active = memory_active,
          .flushed = false,
          .writes_host_memory = last_launch_writes_host_memory_,
          .pinned_ids = pinned_ids.empty() ? SmallPinIds{} : std::move(pinned_ids),
      });
      if (pending_l2_flush_ || in_flight_launches_.size() >= kMaxInFlightGpuLaunches) {
        pending_l2_flush_ = false;
        flush_gpu_batch_if_dirty();
      }
      if (pending_post_launch_prefetch_.valid) {
        run_post_launch_prefetch(/*just_launched_async=*/true);
      }
      return MF_SHARED_SUCCESS;
    }
    if (command_status == MF_SHARED_SUCCESS && pending_post_launch_prefetch_.valid) {
      run_post_launch_prefetch(/*just_launched_async=*/false);
    } else {
      pending_post_launch_prefetch_.valid = false;
    }
    if (!in_flight_launches_.empty()) {
      if (requires_gpu_drain || command.opcode == MF_RING_OPCODE_LAUNCH) {
        const mf_shared_status_v1 drain_st = retire_completed_gpu_launches(true);
        if (drain_st != MF_SHARED_SUCCESS && drain_st != MF_SHARED_WOULD_BLOCK &&
            drain_st != MF_SHARED_RETRY) {
          return drain_st;
        }
      } else {
        const mf_shared_status_v1 retire_st = retire_completed_gpu_launches(false);
        if (retire_st != MF_SHARED_SUCCESS && retire_st != MF_SHARED_WOULD_BLOCK) {
          return retire_st;
        }
      }
    }
    if (!process_admitted()) {
      command_status = MF_SHARED_STALE_HANDLE;
      terminate_after_response_ = true;
    }
  }

  mf_ring_descriptor_v1 completion{};
  completion.opcode = MF_RING_OPCODE_COMPLETION;
  completion.flags = command.flags;
  completion.request_id = command.request_id;
  completion.target_id = result_id;
  completion.arguments[0] = static_cast<std::uint32_t>(command_status);
  completion.arguments[1] = result_generation;
  completion.arguments[2] = timeline;
  completion.arguments[3] = detail;
  if (pending_completion_.has_value() || !in_flight_launches_.empty()) {
    // Queue behind earlier in-flight GPU work to preserve strict FIFO completion order
    // without stalling the GPU pipeline!
    in_flight_launches_.push_back(PendingGpuLaunch{
        .completion = completion,
        .async_ticket = 0U,
        .work_start_ns = work_start_ns,
        .memory_active = memory_active,
        .flushed = true,
        .pinned_ids = {},
    });
    return pending_completion_.has_value() ? MF_SHARED_WOULD_BLOCK : MF_SHARED_SUCCESS;
  }
  const std::uint64_t work_end_ns = monotonic_time_ns_coarse();
  (void)registry_authority_->record_work(
      work_start_ns, work_end_ns >= work_start_ns ? work_end_ns : work_start_ns, memory_active);
  const mf_shared_status_v1 submit_status = mf_client_ring_try_submit_v1(&completion_, &completion);
  if (submit_status == MF_SHARED_WOULD_BLOCK) {
    pending_completion_ = completion;
  }
  if (submit_status == MF_SHARED_SUCCESS && terminate_after_response_) {
    return MF_SHARED_STALE_HANDLE;
  }
  return submit_status;
}

void Session::flush_trace_buffer() noexcept {
  if (trace_buf_.empty()) {
    return;
  }
  (void)std::fwrite(trace_buf_.data(), 1U, trace_buf_.size(), stderr);
  (void)std::fflush(stderr);
  trace_buf_.clear();
}

void Session::emit_execution_trace(runtime::BackendKind backend,
                                   const std::string& executor_name,
                                   const mf_ring_descriptor_v1& command,
                                   std::uint32_t kernel_operation) noexcept {
  const char* trace =
      backend == runtime::BackendKind::AmdgpuRdna3KfdDirect
          ? "MF_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION"
          : backend == runtime::BackendKind::Vulkan
                ? "MF_VULKAN_EXECUTION"
                : backend == runtime::BackendKind::Plugin ? "MF_PLUGIN_EXECUTION"
                                                          : "MF_CPU_EXECUTION";
  char line[320];
  int n = 0;
  if (backend == runtime::BackendKind::Cpu) {
    n = std::snprintf(
        line, sizeof(line),
        "%s pid=%ld session=%llu request=%llu module=%llu generation=%llu operation=%u executor=%s status=complete\n",
        trace, static_cast<long>(credentials_.pid),
        static_cast<unsigned long long>(process_session_id_),
        static_cast<unsigned long long>(command.request_id),
        static_cast<unsigned long long>(command.target_id),
        static_cast<unsigned long long>(command.arguments[0]), kernel_operation,
        executor_name.c_str());
  } else {
    n = std::snprintf(
        line, sizeof(line),
        "%s pid=%ld session=%llu request=%llu module=%llu generation=%llu operation=%u status=complete\n",
        trace, static_cast<long>(credentials_.pid),
        static_cast<unsigned long long>(process_session_id_),
        static_cast<unsigned long long>(command.request_id),
        static_cast<unsigned long long>(command.target_id),
        static_cast<unsigned long long>(command.arguments[0]), kernel_operation);
  }
  if (n <= 0) {
    return;
  }
  const std::size_t len = std::min<std::size_t>(static_cast<std::size_t>(n), sizeof(line) - 1U);
  if (trace_buf_.capacity() == 0U) {
    try {
      trace_buf_.reserve(16384U);
    } catch (...) {
      (void)std::fwrite(line, 1U, len, stderr);
      return;
    }
  }
  if (trace_buf_.size() + len > 16384U) {
    flush_trace_buffer();
  }
  try {
    trace_buf_.append(line, len);
  } catch (...) {
    (void)std::fwrite(line, 1U, len, stderr);
  }
}

std::uint32_t Session::pump_launch_burst(bool& fatal_error) noexcept {
  fatal_error = false;
  if (observer_ || pending_completion_.has_value() || deferred_ring_command_.has_value() ||
      !daemon_async_launch_ || process_tombstoned() ||
      in_flight_launches_.size() >= kMaxInFlightGpuLaunches) {
    return 0U;
  }
#if METAFLUX_DAEMON_CDEV_BACKEND
  if (cdev_worker_ != nullptr) {
    return 0U;
  }
#endif
  auto peek_ready_slot = [&]() noexcept -> const mf_ring_descriptor_v1* {
    const std::uint64_t pos =
        __atomic_load_n(&submission_.header->consumer.position, __ATOMIC_RELAXED);
    const std::uint32_t mask = submission_.capacity - UINT32_C(1);
    const mf_ring_descriptor_v1* slot =
        &submission_.descriptors[pos & static_cast<std::uint64_t>(mask)];
    if (__atomic_load_n(&slot->sequence, __ATOMIC_ACQUIRE) != pos + UINT64_C(1)) {
      return nullptr;
    }
    return slot;
  };
  std::uint64_t mru_ab_id = 0U;
  std::uint64_t mru_ab_gen = 0U;
  Object* mru_ab_ptr = nullptr;
  auto slot_is_batch_safe = [&](const mf_ring_descriptor_v1* s, Object*& out_mod,
                                Object*& out_ab) noexcept -> bool {
    out_mod = nullptr;
    out_ab = nullptr;
    if (s == nullptr || s->opcode != MF_RING_OPCODE_LAUNCH || s->request_id == 0U ||
        s->target_id == 0U || s->arguments[1] != MF_KERNEL_PRIMARY_ENTRY_ID) {
      return false;
    }
    Object* ab = nullptr;
    if (__builtin_expect(s->arguments[2] == mru_ab_id && s->arguments[3] == mru_ab_gen &&
                             mru_ab_ptr != nullptr && mru_ab_ptr->alive,
                         1)) {
      ab = mru_ab_ptr;
    } else {
      ab = find(s->arguments[2]);
      if (ab == nullptr || !ab->alive || ab->kind != ObjectKind::kArgumentBlock ||
          ab->generation != s->arguments[3] || !ab->arg_block_validated || ab->arg_block_has_bda) {
        return false;
      }
      mru_ab_id = s->arguments[2];
      mru_ab_gen = s->arguments[3];
      mru_ab_ptr = ab;
    }
    if (!nvme_tier_enabled_) {
      if (ab->cached_launch != nullptr) {
        const CachedLaunchPlan& plan = *ab->cached_launch;
        if (__builtin_expect(plan.mutation_epoch == objects_mutation_epoch_ &&
                                 plan.module != nullptr && plan.module->id == s->target_id &&
                                 plan.module_generation == s->arguments[0] && plan.module->alive &&
                                 plan.module->runtime_kernel != nullptr &&
                                 plan.module->runtime_kernel->preferred_backend() ==
                                     runtime::BackendKind::Vulkan,
                             1)) {
          out_mod = plan.module;
          out_ab = ab;
          return true;
        }
      }
      Object* mod = find(s->target_id);
      if (mod != nullptr && mod->alive && mod->kind == ObjectKind::kModule &&
          mod->generation == s->arguments[0] && mod->runtime_kernel != nullptr &&
          mod->runtime_kernel->preferred_backend() == runtime::BackendKind::Vulkan) {
        out_mod = mod;
        out_ab = ab;
        return true;
      }
      return false;
    }
    // Under NVMe auto-tier, ONLY hold VulkanBatchScope for verified untiered or L1-fast
    // CachedLaunchPlan hits (guaranteed zero alloc/free/register/NVMe/wait inside).
    if (ab->cached_launch == nullptr) {
      return false;
    }
    const CachedLaunchPlan& plan = *ab->cached_launch;
    if ((plan.all_untiered || plan.l1_fast_eligible) &&
        plan.mutation_epoch == objects_mutation_epoch_ && plan.module != nullptr &&
        plan.module->id == s->target_id && plan.module_generation == s->arguments[0] &&
        plan.module->alive && plan.module->runtime_kernel != nullptr &&
        plan.module->runtime_kernel->preferred_backend() == runtime::BackendKind::Vulkan) {
      out_mod = plan.module;
      out_ab = ab;
      return true;
    }
    return false;
  };

  Object* first_mod = nullptr;
  Object* first_ab = nullptr;
  const mf_ring_descriptor_v1* first = peek_ready_slot();
  if (!slot_is_batch_safe(first, first_mod, first_ab)) {
    return 0U;
  }

  const std::uint32_t batch_target = burst_flush_target(burst_flushes_since_idle_);
  if (gpu_batch_dirty_ && unflushed_async_launches_ >= batch_target) {
    flush_gpu_batch_if_dirty();
  }
  if (!in_flight_launches_.empty() && in_flight_launches_.front().flushed) {
    const mf_shared_status_v1 retire_st = retire_completed_gpu_launches(false);
    if (retire_st != MF_SHARED_SUCCESS && retire_st != MF_SHARED_WOULD_BLOCK &&
        retire_st != MF_SHARED_RETRY) {
      fatal_error = true;
      return 0U;
    }
    if (pending_completion_.has_value() ||
        in_flight_launches_.size() >= kMaxInFlightGpuLaunches) {
      return 0U;
    }
  }

  const std::uint32_t eff_target = burst_flush_target(burst_flushes_since_idle_);
  const std::size_t avail_inflight = kMaxInFlightGpuLaunches - in_flight_launches_.size();
  const std::size_t target_rem =
      (unflushed_async_launches_ < eff_target)
          ? static_cast<std::size_t>(eff_target - unflushed_async_launches_)
          : std::size_t{1U};
  const std::size_t max_burst = std::min<std::size_t>(avail_inflight, target_rem);
  if (max_burst == 0U) {
    return 0U;
  }

  const std::uint64_t burst_start_ns = monotonic_time_ns_coarse();
  std::uint32_t launched = 0U;
  constexpr std::uint32_t kConsumeChunkMax = 64U;
  std::array<mf_ring_descriptor_v1, kConsumeChunkMax> cmd_batch;
  std::array<Object*, kConsumeChunkMax> mod_batch;
  std::array<Object*, kConsumeChunkMax> ab_batch;
  const std::uint32_t ring_mask = submission_.capacity - UINT32_C(1);
  const bool allow_in_burst_spin =
      (!nvme_tier_enabled_ || (unflushed_l2_launches_ == 0U)) &&
      !(sync_pingpong_streak_ >= 2U && in_flight_launches_.size() <= 1U);
  bool have_prefetched_first = true;
  {
    ActiveVulkanBatchScope batch_scope(true);
    while (launched < max_burst) {
      if (__builtin_expect(!process_admitted(), 0)) {
        break;
      }
      const std::uint64_t cur_pos =
          __atomic_load_n(&submission_.header->consumer.position, __ATOMIC_RELAXED);
      const std::uint32_t rem = static_cast<std::uint32_t>(
          std::min<std::size_t>(max_burst - launched, kConsumeChunkMax));
      std::uint32_t ready_safe = 0U;
      if (have_prefetched_first && rem > 0U) {
        have_prefetched_first = false;
        mod_batch[0] = first_mod;
        ab_batch[0] = first_ab;
        ready_safe = 1U;
      }
      for (; ready_safe < rem; ++ready_safe) {
        const std::uint64_t cand = cur_pos + static_cast<std::uint64_t>(ready_safe);
        const mf_ring_descriptor_v1* s =
            &submission_.descriptors[cand & static_cast<std::uint64_t>(ring_mask)];
        if (__atomic_load_n(&s->sequence, __ATOMIC_ACQUIRE) != cand + UINT64_C(1) ||
            !slot_is_batch_safe(s, mod_batch[ready_safe], ab_batch[ready_safe])) {
          break;
        }
      }
      if (ready_safe == 0U) {
        if (launched > 0U && allow_in_burst_spin && unflushed_async_launches_ < eff_target &&
            !pending_l2_flush_) {
          // Bounded ~2.2 us in-scope spin catches streaming burst launches without
          // releasing Vulkan batch locks; exits immediately on non-launch (e.g. SYNC).
          const mf_ring_descriptor_v1* next_slot = nullptr;
          for (std::uint32_t spin = 0U; spin < 160U; ++spin) {
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            __asm__ __volatile__("yield");
#endif
            next_slot = peek_ready_slot();
            if (next_slot != nullptr) {
              break;
            }
          }
          if (next_slot != nullptr && slot_is_batch_safe(next_slot, first_mod, first_ab)) {
            have_prefetched_first = true;
            continue;
          }
        }
        break;
      }
      std::uint32_t consumed = 0U;
      if (__builtin_expect(
              mf_client_ring_try_consume_batch_v1(&submission_, cmd_batch.data(), ready_safe,
                                                  &consumed) != MF_SHARED_SUCCESS ||
                  consumed == 0U,
              0)) {
        break;
      }
      bool abort_burst = false;
      for (std::uint32_t ci = 0U; ci < consumed; ++ci) {
        const mf_ring_descriptor_v1& command = cmd_batch[ci];
#if METAFLUX_DAEMON_VULKAN_EXECUTION
        if (__builtin_expect(!abort_burst && ab_batch[ci] != nullptr &&
                                 ab_batch[ci]->cached_launch != nullptr && !trace_execution_ &&
                                 !cached_stop_token_.stop_requested() &&
                                 !pending_post_launch_prefetch_.valid,
                             1)) {
          const CachedLaunchPlan& plan = *ab_batch[ci]->cached_launch;
          if (__builtin_expect(plan.vk_direct_ready && plan.vk_prepared.valid &&
                                   plan.vk_route != nullptr && plan.vk_module != nullptr &&
                                   plan.mutation_epoch == objects_mutation_epoch_ &&
                                   plan.module == mod_batch[ci] &&
                                   plan.module_generation == command.arguments[0] &&
                                   (!nvme_tier_enabled_ || plan.all_untiered ||
                                    plan.l1_fast_eligible),
                               1)) {
            backend::vulkan::VulkanAsyncTicket ticket{};
            if (__builtin_expect(plan.vk_route->submit_prepared_async(plan.vk_prepared, ticket),
                                 1)) {
              if (nvme_tier_enabled_ && plan.l1_count > 0U) {
                for (std::uint8_t li = 0U; li < plan.l1_count; ++li) {
                  Object* obj = plan.l1_objects[li];
                  const bool writable = (plan.l1_write_mask & (UINT16_C(1) << li)) != 0U;
                  ++tier_clock_;
                  obj->tier_lru_tick = writable ? (tier_clock_ + UINT64_C(8)) : tier_clock_;
                  obj->tier_last_touch_tick = tier_clock_;
                  if (writable) {
                    obj->nvme_dirty = true;
                  }
                  ++tier_stats_.l1_hits;
                  if (obj->tier_touch_count < std::numeric_limits<std::uint32_t>::max()) {
                    ++obj->tier_touch_count;
                  }
                }
              }
              last_launch_writes_host_memory_ = plan.writes_host_memory;
              consecutive_cold_tier_allocs_ = 0U;
              consecutive_cold_h2d_copies_ = 0U;
              gpu_batch_dirty_ = true;
              ++tier_stats_.async_launches;
              ++unflushed_async_launches_;
              auto& inflight = in_flight_launches_.emplace_back();
              inflight.completion.opcode = MF_RING_OPCODE_COMPLETION;
              inflight.completion.flags = command.flags;
              inflight.completion.request_id = command.request_id;
              inflight.completion.target_id = command.target_id;
              inflight.completion.arguments[0] = static_cast<std::uint32_t>(MF_SHARED_SUCCESS);
              inflight.completion.arguments[1] = command.arguments[0];
              inflight.completion.arguments[2] = 0U;
              inflight.completion.arguments[3] = 0U;
              inflight.async_ticket = ticket.event_handle;
              inflight.work_start_ns = burst_start_ns;
              inflight.memory_active = true;
              inflight.flushed = false;
              inflight.writes_host_memory = plan.writes_host_memory;
              for (std::uint8_t pi = 0U; pi < plan.pin_count; ++pi) {
                ++plan.pin_objects[pi]->tier_pin_count;
                inflight.pinned_ids.push_back(plan.pin_objects[pi]);
              }
              ++launched;
              continue;
            }
          }
        }
#endif
        if (scratch_pinned_ids_.overflow.capacity() == 0U && !pinned_ids_pool_.empty()) {
          scratch_pinned_ids_.overflow = std::move(pinned_ids_pool_.back());
          pinned_ids_pool_.pop_back();
        }
        scratch_pinned_ids_.clear();
        bool memory_active = false;
        std::uint64_t async_ticket = 0U;
        mf_shared_status_v1 cmd_status = MF_SHARED_SYSTEM_ERROR;
        try {
          cmd_status = process_launch(command, memory_active, async_ticket, scratch_pinned_ids_,
                                      mod_batch[ci], ab_batch[ci]);
        } catch (const std::bad_alloc&) {
          cmd_status = MF_SHARED_RESOURCE_EXHAUSTED;
          pending_post_launch_prefetch_.valid = false;
        } catch (...) {
          cmd_status = MF_SHARED_SYSTEM_ERROR;
          pending_post_launch_prefetch_.valid = false;
        }
        if (__builtin_expect(cmd_status == MF_SHARED_SUCCESS && async_ticket != 0U, 1)) {
          mf_ring_descriptor_v1 completion{};
          completion.opcode = MF_RING_OPCODE_COMPLETION;
          completion.flags = command.flags;
          completion.request_id = command.request_id;
          completion.target_id = command.target_id;
          completion.arguments[0] = static_cast<std::uint32_t>(MF_SHARED_SUCCESS);
          completion.arguments[1] = command.arguments[0];
          completion.arguments[2] = 0U;
          completion.arguments[3] = 0U;
          in_flight_launches_.push_back(PendingGpuLaunch{
              .completion = completion,
              .async_ticket = async_ticket,
              .work_start_ns = burst_start_ns,
              .memory_active = memory_active,
              .flushed = false,
              .writes_host_memory = last_launch_writes_host_memory_,
              .pinned_ids =
                  scratch_pinned_ids_.empty() ? SmallPinIds{} : std::move(scratch_pinned_ids_),
          });
          ++launched;
          if (__builtin_expect(pending_post_launch_prefetch_.valid, 0)) {
            batch_scope.release();
            run_post_launch_prefetch(/*just_launched_async=*/true);
            abort_burst = true;
          }
          continue;
        }
        // Rare synchronous fallback or error: release VulkanBatchScope before draining/completing,
        // and keep iterating through any remaining already-consumed commands in cmd_batch.
        batch_scope.release();
        abort_burst = true;
        if (cmd_status == MF_SHARED_SUCCESS && pending_post_launch_prefetch_.valid) {
          run_post_launch_prefetch(/*just_launched_async=*/false);
        } else {
          pending_post_launch_prefetch_.valid = false;
        }
        if (!in_flight_launches_.empty()) {
          const mf_shared_status_v1 drain_st = retire_completed_gpu_launches(true);
          if (drain_st != MF_SHARED_SUCCESS && drain_st != MF_SHARED_WOULD_BLOCK &&
              drain_st != MF_SHARED_RETRY) {
            fatal_error = true;
            return launched;
          }
        }
        if (!process_admitted()) {
          cmd_status = MF_SHARED_STALE_HANDLE;
          terminate_after_response_ = true;
        }
        mf_ring_descriptor_v1 completion{};
        completion.opcode = MF_RING_OPCODE_COMPLETION;
        completion.flags = command.flags;
        completion.request_id = command.request_id;
        completion.target_id = command.target_id;
        completion.arguments[0] = static_cast<std::uint32_t>(cmd_status);
        completion.arguments[1] = command.arguments[0];
        completion.arguments[2] = 0U;
        completion.arguments[3] = 0U;
        if (pending_completion_.has_value() || !in_flight_launches_.empty()) {
          in_flight_launches_.push_back(PendingGpuLaunch{
              .completion = completion,
              .async_ticket = 0U,
              .work_start_ns = burst_start_ns,
              .memory_active = memory_active,
              .flushed = true,
              .pinned_ids = {},
          });
        } else {
          const std::uint64_t work_end_ns = monotonic_time_ns_coarse();
          (void)registry_authority_->record_work(
              burst_start_ns, work_end_ns >= burst_start_ns ? work_end_ns : burst_start_ns,
              memory_active);
          const mf_shared_status_v1 sub_st = mf_client_ring_try_submit_v1(&completion_, &completion);
          if (sub_st == MF_SHARED_WOULD_BLOCK) {
            pending_completion_ = completion;
          } else if (sub_st != MF_SHARED_SUCCESS || terminate_after_response_) {
            fatal_error = true;
            return launched + 1U;
          }
        }
        ++launched;
      }
      if (abort_burst || pending_l2_flush_ ||
          in_flight_launches_.size() >= kMaxInFlightGpuLaunches ||
          unflushed_async_launches_ >= eff_target) {
        break;
      }
    }
  }

  if (launched >= 2U || unflushed_async_launches_ >= 2U) {
    sync_pingpong_streak_ = 0U;
  }
  if (launched > 0U &&
      (pending_l2_flush_ || in_flight_launches_.size() >= kMaxInFlightGpuLaunches ||
       unflushed_async_launches_ >= eff_target)) {
    flush_gpu_batch_if_dirty();
    const mf_shared_status_v1 retire_st = retire_completed_gpu_launches(false);
    if (retire_st != MF_SHARED_SUCCESS && retire_st != MF_SHARED_WOULD_BLOCK &&
        retire_st != MF_SHARED_RETRY) {
      fatal_error = true;
    }
  }
  return launched;
}

std::uint32_t Session::pump_noop_burst(bool& fatal_error) noexcept {
  fatal_error = false;
  if (observer_ || pending_completion_.has_value() || deferred_ring_command_.has_value() ||
      !in_flight_launches_.empty() || process_tombstoned()) {
    return 0U;
  }
#if METAFLUX_DAEMON_CDEV_BACKEND
  if (cdev_worker_ != nullptr) {
    return 0U;
  }
#endif
  constexpr std::uint32_t kNoopBatchMax = 64U;
  const std::uint32_t mask = submission_.capacity - UINT32_C(1);
  const std::uint64_t pos =
      __atomic_load_n(&submission_.header->consumer.position, __ATOMIC_RELAXED);
  std::uint32_t ready_noops = 0U;
  for (; ready_noops < kNoopBatchMax; ++ready_noops) {
    const std::uint64_t cand = pos + static_cast<std::uint64_t>(ready_noops);
    const mf_ring_descriptor_v1* s =
        &submission_.descriptors[cand & static_cast<std::uint64_t>(mask)];
    if (__atomic_load_n(&s->sequence, __ATOMIC_ACQUIRE) != cand + UINT64_C(1) ||
        s->opcode != MF_RING_OPCODE_NOOP || s->request_id == 0U) {
      break;
    }
  }
  if (ready_noops < 2U) {
    return 0U;
  }
  if (__builtin_expect(!process_admitted(), 0)) {
    return 0U;
  }
  std::array<mf_ring_descriptor_v1, kNoopBatchMax> cmds{};
  std::uint32_t consumed = 0U;
  if (mf_client_ring_try_consume_batch_v1(&submission_, cmds.data(), ready_noops, &consumed) !=
          MF_SHARED_SUCCESS ||
      consumed == 0U) {
    return 0U;
  }
  const std::uint64_t work_ts = monotonic_time_ns_coarse();
  std::array<mf_ring_descriptor_v1, kNoopBatchMax> comps{};
  for (std::uint32_t i = 0U; i < consumed; ++i) {
    comps[i].opcode = MF_RING_OPCODE_COMPLETION;
    comps[i].flags = cmds[i].flags;
    comps[i].request_id = cmds[i].request_id;
    comps[i].target_id = cmds[i].target_id;
    comps[i].arguments[0] = static_cast<std::uint32_t>(MF_SHARED_SUCCESS);
    comps[i].arguments[1] = 1U;
    comps[i].arguments[2] = 0U;
    comps[i].arguments[3] = 0U;
  }
  (void)registry_authority_->record_work_batch(consumed, work_ts, work_ts, UINT64_MAX, false);
  const mf_shared_status_v1 bsub =
      mf_client_ring_try_submit_batch_v1(&completion_, comps.data(), consumed);
  if (__builtin_expect(bsub == MF_SHARED_SUCCESS, 1)) {
    return consumed;
  }
  if (bsub == MF_SHARED_WOULD_BLOCK) {
    for (std::uint32_t i = 0U; i < consumed; ++i) {
      const mf_shared_status_v1 sub = mf_client_ring_try_submit_v1(&completion_, &comps[i]);
      if (sub == MF_SHARED_SUCCESS) {
        continue;
      }
      if (sub == MF_SHARED_WOULD_BLOCK) {
        pending_completion_ = comps[i];
        for (std::uint32_t j = i + 1U; j < consumed; ++j) {
          in_flight_launches_.push_back(PendingGpuLaunch{
              .completion = comps[j],
              .async_ticket = 0U,
              .work_start_ns = 0U,
              .memory_active = false,
              .flushed = true,
              .writes_host_memory = false,
              .pinned_ids = {},
          });
        }
        return consumed;
      }
      fatal_error = true;
      return consumed;
    }
    return consumed;
  }
  fatal_error = true;
  return consumed;
}

mf_shared_status_v1 EmbeddedCpuWorker::pump_once() noexcept { return session_.pump_once(); }

void Session::serve(const mf_client_negotiation_request_v1& request,
                    std::stop_token stop_token) noexcept {
  mf_client_negotiation_response_v1 response{};
  const std::uint32_t negotiation = mf_client_negotiate_v1(
      &request, 1U, 1U, kRuntimeCapabilities, MF_SHARED_DEVICE_ABI_VERSION_1,
      MF_SHARED_DEVICE_ABI_VERSION_1, view_id_.daemon_incarnation, view_id_.view_serial, &response);
  if (negotiation != MF_CLIENT_NEGOTIATION_OK) {
    (void)send_packet(peer_.get(), response.bytes, {});
    return;
  }
  negotiated_capabilities_ = mf_client_load_le64_v1(response.bytes + 24);
  if (!observer_) {
    const mf_shared_status_v1 register_status = process_authority_->register_session(
        static_cast<std::uint32_t>(credentials_.pid),
        (negotiated_capabilities_ & MF_CLIENT_CAP_LIVE_CONTEXT_ACCOUNTING_V1) != 0U,
        process_session_id_, process_admission_);
    if (register_status != MF_SHARED_SUCCESS) {
      mf_client_negotiation_response_init_v1(&response, MF_CLIENT_NEGOTIATION_MALFORMED, 0U, 0U, 0U,
                                             0U, 0U, 0U);
      (void)send_packet(peer_.get(), response.bytes, {});
      return;
    }
    process_registered_ = true;
    cached_stop_token_ =
        process_admission_ != nullptr ? process_admission_->cancellation.get_token()
                                      : std::stop_token{};
  }
  const std::array<int, 3> descriptors{
      registry_authority_->borrow_fd(),
      mf_client_ring_borrow_fd_v1(&submission_),
      mf_client_ring_borrow_fd_v1(&completion_),
  };
  if (!send_packet(peer_.get(), response.bytes, descriptors)) {
    return;
  }

  EmbeddedCpuWorker embedded_worker(*this);
#if METAFLUX_DAEMON_CDEV_BACKEND
  CdevDataPlaneWorker cdev_worker(*this);
#endif
  std::uint32_t hot_ring_streak = 0U;
  std::uint32_t hot_ctrl_streak = 0U;
  std::uint32_t idle_wait_rounds = 0U;
  std::uint32_t gpu_coalesce_rounds = 0U;
  std::uint32_t ctrl_poll_skip = 0U;
  bool ctrl_recheck_pending = false;
  std::uint64_t last_async_flushes = tier_stats_.async_flushes;
#ifdef PR_SET_TIMERSLACK
  // Tighten session-thread futex timer slack so 20-100 us ring waits do not overshoot by ~50 us.
  (void)prctl(PR_SET_TIMERSLACK, 1000UL, 0UL, 0UL, 0UL);
#endif
  auto wait_ring_or_ctrl = [&](std::uint64_t wait_ns, std::uint32_t ctrl_poll_mask = 7U,
                               bool* out_ctrl_ready = nullptr) noexcept -> bool {
    if (out_ctrl_ready != nullptr) {
      *out_ctrl_ready = false;
    }
    const std::uint64_t pos =
        __atomic_load_n(&submission_.header->consumer.position, __ATOMIC_RELAXED);
    const std::uint32_t mask = submission_.capacity - UINT32_C(1);
    const std::uint64_t* const slot_seq =
        &submission_.descriptors[pos & static_cast<std::uint64_t>(mask)].sequence;
    const std::uint64_t target_seq = pos + UINT64_C(1);
    if (__atomic_load_n(slot_seq, __ATOMIC_ACQUIRE) == target_seq) {
      return true;
    }
    if (wait_ns == 0U) {
      return false;
    }
    // Pure pause-count backoff (~1 us per 64 pauses) avoids HPET CLOCK_MONOTONIC
    // (~1,480 ns/call) and cross-core RDTSC skew; coarse deadline bounds worst case.
    const std::uint32_t max_rounds = static_cast<std::uint32_t>(
        std::clamp<std::uint64_t>((wait_ns + UINT64_C(999)) / UINT64_C(1000), 1U, 1024U));
    const std::uint64_t coarse_deadline =
        (max_rounds >= 32U)
            ? (monotonic_time_ns_coarse() + std::max<std::uint64_t>(wait_ns, UINT64_C(2000000)))
            : UINT64_C(0);
    for (std::uint32_t round = 1U; round <= max_rounds; ++round) {
      for (std::uint32_t spin = 0U; spin < 64U; ++spin) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        __asm__ __volatile__("yield");
#endif
        if (__atomic_load_n(slot_seq, __ATOMIC_ACQUIRE) == target_seq) {
          return true;
        }
      }
      if (((round & ctrl_poll_mask) == 0U || round == max_rounds)) {
        pollfd ctrl_check{.fd = peer_.get(), .events = POLLIN, .revents = 0};
        int ready = -1;
        do {
          ready = poll(&ctrl_check, 1U, 0);
        } while (ready < 0 && errno == EINTR && shutdown_requested == 0);
        if (ready != 0) {
          if (out_ctrl_ready != nullptr) {
            *out_ctrl_ready = true;
          }
          return false;
        }
        if (coarse_deadline != 0U && monotonic_time_ns_coarse() >= coarse_deadline) {
          return false;
        }
      }
    }
    return false;
  };
  while (shutdown_requested == 0 && !stop_token.stop_requested()) {
    if (tombstone_deadline_expired()) {
      return;
    }
    bool did_work = false;
    last_pump_single_sync_ = false;
    const bool had_in_flight_before_pump = !in_flight_launches_.empty();
#if METAFLUX_DAEMON_VULKAN_EXECUTION
    // Single-lock direct pingpong launch+flush fast path: when proven isolated single-op
    // pingpong is active, submit + host-visible flush in ONE lock on a pre-opened cmdbuf
    // without entering/exiting ActiveVulkanBatchScope or bouncing through serve().
    if (sync_pingpong_streak_ >= 2U && in_flight_launches_.empty() && !gpu_batch_dirty_ &&
        !observer_ && !pending_completion_.has_value() && !deferred_ring_command_.has_value() &&
        daemon_async_launch_ && !process_tombstoned() &&
        !cached_stop_token_.stop_requested()
#if METAFLUX_DAEMON_CDEV_BACKEND
        && cdev_worker_ == nullptr
#endif
    ) {
      const std::uint64_t ppos =
          __atomic_load_n(&submission_.header->consumer.position, __ATOMIC_RELAXED);
      const std::uint32_t pmask = submission_.capacity - UINT32_C(1);
      const mf_ring_descriptor_v1* pslot =
          &submission_.descriptors[ppos & static_cast<std::uint64_t>(pmask)];
      const mf_ring_descriptor_v1* nslot =
          &submission_.descriptors[(ppos + UINT64_C(1)) & static_cast<std::uint64_t>(pmask)];
      if (__atomic_load_n(&pslot->sequence, __ATOMIC_ACQUIRE) == ppos + UINT64_C(1) &&
          __atomic_load_n(&nslot->sequence, __ATOMIC_ACQUIRE) != ppos + UINT64_C(2) &&
          pslot->opcode == MF_RING_OPCODE_LAUNCH && pslot->request_id != 0U &&
          pslot->target_id != 0U && pslot->arguments[1] == MF_KERNEL_PRIMARY_ENTRY_ID) {
        Object* ab = find(pslot->arguments[2]);
        if (ab != nullptr && ab->alive && ab->kind == ObjectKind::kArgumentBlock &&
            ab->generation == pslot->arguments[3] && ab->arg_block_validated &&
            !ab->arg_block_has_bda && ab->cached_launch != nullptr) {
          const CachedLaunchPlan& plan = *ab->cached_launch;
          if (__builtin_expect(plan.vk_direct_ready && plan.vk_prepared.valid &&
                                   plan.vk_route != nullptr && plan.vk_module != nullptr &&
                                   plan.mutation_epoch == objects_mutation_epoch_ &&
                                   (!nvme_tier_enabled_ || plan.all_untiered ||
                                    plan.l1_fast_eligible) &&
                                   plan.module != nullptr &&
                                   plan.module->id == pslot->target_id &&
                                   plan.module_generation == pslot->arguments[0] &&
                                   plan.module->alive && plan.module->runtime_kernel != nullptr &&
                                   process_admitted(),
                               1)) {
            mf_ring_descriptor_v1 cmd{};
            if (__builtin_expect(mf_client_ring_try_consume_v1(&submission_, &cmd) ==
                                     MF_SHARED_SUCCESS,
                                 1)) {
              const std::uint64_t work_start_ns = monotonic_time_ns_coarse();
              backend::vulkan::VulkanAsyncTicket ticket{};
              if (__builtin_expect(
                      plan.vk_route->submit_prepared_async(plan.vk_prepared, ticket,
                                                           /*flush_now=*/true),
                      1)) {
                if (nvme_tier_enabled_ && plan.l1_count > 0U) {
                  for (std::uint8_t li = 0U; li < plan.l1_count; ++li) {
                    Object* obj = plan.l1_objects[li];
                    const bool writable = (plan.l1_write_mask & (UINT16_C(1) << li)) != 0U;
                    ++tier_clock_;
                    obj->tier_lru_tick = writable ? (tier_clock_ + UINT64_C(8)) : tier_clock_;
                    obj->tier_last_touch_tick = tier_clock_;
                    if (writable) {
                      obj->nvme_dirty = true;
                    }
                    ++tier_stats_.l1_hits;
                    if (obj->tier_touch_count < std::numeric_limits<std::uint32_t>::max()) {
                      ++obj->tier_touch_count;
                    }
                  }
                }
                last_launch_writes_host_memory_ = plan.writes_host_memory;
                consecutive_cold_tier_allocs_ = 0U;
                consecutive_cold_h2d_copies_ = 0U;
                SmallPinIds pins{};
                for (std::uint8_t i = 0U; i < plan.pin_count; ++i) {
                  ++plan.pin_objects[i]->tier_pin_count;
                  pins.push_back(plan.pin_objects[i]);
                }
                ++tier_stats_.async_launches;
                ++tier_stats_.async_flushes;
                last_async_flushes = tier_stats_.async_flushes;
                if (__builtin_expect(trace_execution_, 0)) {
                  emit_execution_trace(runtime::BackendKind::Vulkan, "vulkan-native", cmd,
                                       plan.module->kernel_operation);
                }
                mf_ring_descriptor_v1 completion{};
                completion.opcode = MF_RING_OPCODE_COMPLETION;
                completion.flags = cmd.flags;
                completion.request_id = cmd.request_id;
                completion.target_id = cmd.target_id;
                completion.arguments[0] = static_cast<std::uint32_t>(MF_SHARED_SUCCESS);
                completion.arguments[1] = cmd.arguments[0];
                completion.arguments[2] = 0U;
                completion.arguments[3] = 0U;
                in_flight_launches_.push_back(PendingGpuLaunch{
                    .completion = completion,
                    .async_ticket = ticket.event_handle,
                    .work_start_ns = work_start_ns,
                    .memory_active = true,
                    .flushed = true,
                    .writes_host_memory = plan.writes_host_memory,
                    .pinned_ids = std::move(pins),
                });
                did_work = true;
              } else {
                deferred_ring_command_ = cmd;
              }
            }
          }
        }
      }
    }
    if (!did_work)
#endif
    for (std::uint32_t count = 0; count < kRingCapacity; ++count) {
      bool burst_fatal = false;
      const std::uint32_t burst_count = pump_launch_burst(burst_fatal);
      if (burst_fatal) {
        return;
      }
      if (burst_count > 0U) {
        did_work = true;
        if (burst_count == 1U && sync_pingpong_streak_ >= 2U && in_flight_launches_.size() == 1U &&
            gpu_batch_dirty_ && unflushed_l2_launches_ == 0U) {
          const std::uint64_t pos =
              __atomic_load_n(&submission_.header->consumer.position, __ATOMIC_RELAXED);
          const std::uint32_t mask = submission_.capacity - UINT32_C(1);
          if (__atomic_load_n(
                  &submission_.descriptors[pos & static_cast<std::uint64_t>(mask)].sequence,
                  __ATOMIC_ACQUIRE) != pos + UINT64_C(1)) {
            break;
          }
        }
        continue;
      }
      const std::uint32_t noop_count = pump_noop_burst(burst_fatal);
      if (burst_fatal) {
        return;
      }
      if (noop_count > 0U) {
        did_work = true;
        continue;
      }
      bool round_work = false;
      const mf_shared_status_v1 unix_status = embedded_worker.pump_once();
      if (unix_status == MF_SHARED_SUCCESS) {
        round_work = true;
      } else if (unix_status != MF_SHARED_WOULD_BLOCK && unix_status != MF_SHARED_RETRY) {
        return;
      }
#if METAFLUX_DAEMON_CDEV_BACKEND
      if (cdev_worker_ != nullptr) {
        const mf_shared_status_v1 cdev_status = cdev_worker.pump_once();
        if (cdev_status == MF_SHARED_SUCCESS) {
          round_work = true;
        } else if (cdev_status != MF_SHARED_WOULD_BLOCK && cdev_status != MF_SHARED_RETRY) {
          return;
        }
      }
#endif
      if (round_work) {
        did_work = true;
        continue;
      }
      break;
    }
    if (did_work && had_in_flight_before_pump && !last_pump_single_sync_) {
      sync_pingpong_streak_ = 0U;
    }

    // Reap completed background NVMe spills and check if an open GPU command batch can
    // coalesce across interleaved control packets or brief inter-launch gaps before flushing.
    reap_completed_spills();
    if (tier_stats_.async_flushes != last_async_flushes) {
      last_async_flushes = tier_stats_.async_flushes;
      gpu_coalesce_rounds = 0U;
    }
    const bool tombstoned = process_tombstoned();
    const bool can_ring_wait = !observer_ && !pending_completion_.has_value() && !tombstoned
#if METAFLUX_DAEMON_CDEV_BACKEND
                               && !cdev_worker_
#endif
                               ;
    if (gpu_batch_dirty_ && !pending_l2_flush_ && !tombstoned && !pending_completion_.has_value() &&
        in_flight_launches_.size() < kMaxInFlightGpuLaunches) {
      const std::uint32_t l1_flush_target = burst_flush_target(burst_flushes_since_idle_);
      const std::uint32_t ctrl_coalesce_limit =
          (unflushed_l2_launches_ == 0U)
              ? std::min<std::uint32_t>(l1_flush_target, UINT32_C(32))
              : UINT32_C(8);
      int ctrl_ready = 0;
      pollfd ctrl_poll{.fd = peer_.get(), .events = POLLIN, .revents = 0};
      const bool pingpong_isolated_fast =
          (sync_pingpong_streak_ >= 2U && unflushed_l2_launches_ == 0U &&
           unflushed_async_launches_ == 1U && in_flight_launches_.size() == 1U &&
           gpu_coalesce_rounds == 0U);
      const bool check_ctrl_now =
          !pingpong_isolated_fast &&
          (ctrl_recheck_pending || (gpu_coalesce_rounds == 0U && !did_work) ||
           ((ctrl_poll_skip++ & 15U) == 0U));
      if (check_ctrl_now) {
        ctrl_recheck_pending = false;
        do {
          ctrl_ready = poll(&ctrl_poll, 1U, 0);
        } while (ctrl_ready < 0 && errno == EINTR && shutdown_requested == 0);
        if (ctrl_ready < 0 || (ctrl_poll.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
          flush_gpu_batch_if_dirty();
          return;
        }
      }
      const bool ctrl_pollin = (ctrl_ready > 0 && (ctrl_poll.revents & POLLIN) != 0);
      if (ctrl_pollin && gpu_coalesce_rounds < ctrl_coalesce_limit) {
        sync_pingpong_streak_ = 0U;
        ReceivedPacket packet;
        const PacketStatus packet_status = receive_packet(peer_.get(), 1U, packet);
        if (packet_status != PacketStatus::kOk || !handle_control_packet(std::move(packet))) {
          flush_gpu_batch_if_dirty();
          return;
        }
        hot_ctrl_streak = 32U;
        if (!gpu_batch_dirty_) {
          last_async_flushes = tier_stats_.async_flushes;
          gpu_coalesce_rounds = 0U;
          ctrl_recheck_pending = false;
          continue;
        }
        pollfd more_ctrl{.fd = peer_.get(), .events = POLLIN, .revents = 0};
        const int more_ready = poll(&more_ctrl, 1U, 0);
        if (more_ready > 0 && (more_ctrl.revents & POLLIN) != 0) {
          ctrl_recheck_pending = true;
        } else if (can_ring_wait && !wait_ring_or_ctrl(UINT64_C(40000), /*ctrl_poll_mask=*/1U)) {
          ctrl_recheck_pending = true;
        }
        ++gpu_coalesce_rounds;
        continue;
      }
      const std::uint64_t l2_coalesce_byte_limit =
          (nvme_policy_.l2_budget_bytes >= UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024))
              ? ((nvme_policy_.l2_budget_bytes / UINT64_C(4)) * UINT64_C(3))
              : (nvme_policy_.l2_budget_bytes / UINT64_C(2));
      const std::uint32_t l2_coalesce_round_limit =
          (nvme_policy_.l2_budget_bytes >= UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024))
              ? UINT32_C(8)
              : UINT32_C(4);
      const bool allow_light_l2_coalesce =
          nvme_tier_enabled_ && (nvme_policy_.l2_budget_bytes >= kLargeL2BudgetThresholdBytes) &&
          !pending_l2_flush_ && (unflushed_l2_launches_ < l2_flush_launch_limit(false)) &&
          (unflushed_l2_pinned_bytes_ < l2_coalesce_byte_limit);
      const bool allow_l1_coalesce_wait =
          !ctrl_pollin && in_flight_launches_.size() < kMaxInFlightGpuLaunches &&
          ((unflushed_l2_launches_ == 0U && unflushed_async_launches_ < l1_flush_target &&
            gpu_coalesce_rounds < l1_flush_target) ||
           (allow_light_l2_coalesce && gpu_coalesce_rounds < l2_coalesce_round_limit));
      if (can_ring_wait && allow_l1_coalesce_wait) {
        const bool is_single_isolated_launch =
            (unflushed_l2_launches_ == 0U && unflushed_async_launches_ == 1U &&
             in_flight_launches_.size() == 1U && gpu_coalesce_rounds == 0U);
        if (is_single_isolated_launch && sync_pingpong_streak_ >= 2U) {
          // Proven synchronous single-op pingpong: flush immediately instead of spinning 40 us
          // on an empty submission ring while the client waits for completion.
        } else {
          if (in_flight_launches_.size() >= std::size_t{256U} &&
              in_flight_launches_.front().flushed) {
            const mf_shared_status_v1 retire_st = retire_completed_gpu_launches(false);
            if (retire_st != MF_SHARED_SUCCESS && retire_st != MF_SHARED_WOULD_BLOCK &&
                retire_st != MF_SHARED_RETRY) {
              flush_gpu_batch_if_dirty();
              return;
            }
            if (pending_completion_.has_value()) {
              continue;
            }
          }
          const std::uint64_t coalesce_wait_ns = UINT64_C(40000);
          bool coalesce_ctrl_ready = false;
          const std::uint32_t coalesce_ctrl_mask =
              (hot_ctrl_streak > 0U) ? UINT32_C(3) : UINT32_C(15);
          if (wait_ring_or_ctrl(coalesce_wait_ns, coalesce_ctrl_mask, &coalesce_ctrl_ready)) {
            const std::uint64_t arr_pos =
                __atomic_load_n(&submission_.header->consumer.position, __ATOMIC_RELAXED);
            const mf_ring_descriptor_v1& arr_slot =
                submission_.descriptors[arr_pos & static_cast<std::uint64_t>(submission_.capacity - UINT32_C(1))];
            if (is_single_isolated_launch &&
                arr_slot.opcode == MF_RING_OPCODE_QUEUE_SYNCHRONIZE) {
              if (sync_pingpong_streak_ < 16U) {
                ++sync_pingpong_streak_;
              }
            } else {
              sync_pingpong_streak_ = 0U;
            }
            ++gpu_coalesce_rounds;
            continue;
          }
          if (coalesce_ctrl_ready) {
            pollfd recheck{.fd = peer_.get(), .events = POLLIN, .revents = 0};
            int recheck_ready = -1;
            do {
              recheck_ready = poll(&recheck, 1U, 0);
            } while (recheck_ready < 0 && errno == EINTR && shutdown_requested == 0);
            if (recheck_ready < 0 || (recheck.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
              flush_gpu_batch_if_dirty();
              return;
            }
            if (recheck_ready > 0 && (recheck.revents & POLLIN) != 0 &&
                gpu_coalesce_rounds < ctrl_coalesce_limit) {
              sync_pingpong_streak_ = 0U;
              ctrl_recheck_pending = true;
              ++gpu_coalesce_rounds;
              continue;
            }
          }
          if (is_single_isolated_launch) {
            if (sync_pingpong_streak_ < 16U) {
              ++sync_pingpong_streak_;
            }
          } else {
            sync_pingpong_streak_ = 0U;
          }
        }
      }
    }

    // Flush any accumulated async GPU command batch as soon as the submission
    // ring burst empties and non-blockingly retire completed GPU tickets.
    if (gpu_batch_dirty_) {
      flush_gpu_batch_if_dirty();
      last_async_flushes = tier_stats_.async_flushes;
      gpu_coalesce_rounds = 0U;
      ctrl_recheck_pending = false;
    } else if (gpu_coalesce_rounds != 0U) {
      gpu_coalesce_rounds = 0U;
      ctrl_recheck_pending = false;
    }
    if (!in_flight_launches_.empty()) {
      pump_retire_skip_ = 0U;
      const bool pingpong_dual_poll =
          can_ring_wait && sync_pingpong_streak_ >= 2U && in_flight_launches_.size() == 1U &&
          in_flight_launches_.front().async_ticket != 0U && in_flight_launches_.front().flushed;
#if METAFLUX_DAEMON_VULKAN_EXECUTION
      std::uint32_t fast_target_tl32 = 0U;
      const bool use_lockfree_fence =
          pingpong_dual_poll && vulkan_host_fence_ptr_ != nullptr &&
          backend::vulkan::VulkanExecutionRoute::fast_ticket_timeline_u32(
              in_flight_launches_.front().async_ticket, fast_target_tl32) &&
          fast_target_tl32 != 0U && fast_target_tl32 < UINT32_C(0x70000000);
#else
      constexpr bool use_lockfree_fence = false;
#endif
      if (!use_lockfree_fence) {
        const mf_shared_status_v1 retire_st = retire_completed_gpu_launches(false);
        if (retire_st == MF_SHARED_SUCCESS) {
          did_work = true;
        } else if (retire_st != MF_SHARED_WOULD_BLOCK && retire_st != MF_SHARED_RETRY) {
          return;
        }
      }
      // Low-latency dual-poll for proven single-op sync pingpong: detect either GPU fence
      // completion OR an incoming ring submission within ~15 ns instead of locking UniQueue
      // every 32 pauses or spinning 10 us blind to GPU completion in wait_ring_or_ctrl().
      if (pingpong_dual_poll && !in_flight_launches_.empty()) {
        const std::uint64_t pos =
            __atomic_load_n(&submission_.header->consumer.position, __ATOMIC_RELAXED);
        const std::uint32_t mask = submission_.capacity - UINT32_C(1);
        const std::uint64_t* const slot_seq =
            &submission_.descriptors[pos & static_cast<std::uint64_t>(mask)].sequence;
        const std::uint64_t target_seq = pos + UINT64_C(1);
        bool ring_arrived = false;
#if METAFLUX_DAEMON_VULKAN_EXECUTION
        if (use_lockfree_fence) {
          const std::uint32_t* const fence_ptr = vulkan_host_fence_ptr_;
          const std::uint32_t hint_next = (vulkan_host_fence_hint_slot_ + 1U) & 15U;
          const std::uint32_t hint_cur = vulkan_host_fence_hint_slot_ & 15U;
          bool gpu_ready = false;
          for (std::uint32_t spin = 0U; spin < 12288U; ++spin) {
            const std::uint32_t vn = __atomic_load_n(fence_ptr + hint_next, __ATOMIC_ACQUIRE);
            if (__builtin_expect(vn >= fast_target_tl32 && vn < UINT32_C(0x80000000), 0)) {
              vulkan_host_fence_hint_slot_ = hint_next;
              gpu_ready = true;
              break;
            }
            if (__builtin_expect((spin & 31U) == 31U, 0)) {
              const std::uint32_t vc = __atomic_load_n(fence_ptr + hint_cur, __ATOMIC_ACQUIRE);
              if (vc >= fast_target_tl32 && vc < UINT32_C(0x80000000)) {
                gpu_ready = true;
                break;
              }
              for (std::uint32_t s = 0U; s < 16U; ++s) {
                const std::uint32_t v = __atomic_load_n(fence_ptr + s, __ATOMIC_ACQUIRE);
                if (v >= fast_target_tl32 && v < UINT32_C(0x80000000)) {
                  vulkan_host_fence_hint_slot_ = s;
                  gpu_ready = true;
                  break;
                }
              }
              if (gpu_ready) {
                break;
              }
            }
            if (__builtin_expect(__atomic_load_n(slot_seq, __ATOMIC_ACQUIRE) == target_seq, 0)) {
              ring_arrived = true;
              break;
            }
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            __asm__ __volatile__("yield");
#endif
          }
          if (ring_arrived) {
            const mf_ring_descriptor_v1& arr_slot =
                submission_.descriptors[pos & static_cast<std::uint64_t>(mask)];
            if (arr_slot.opcode != MF_RING_OPCODE_QUEUE_SYNCHRONIZE) {
              sync_pingpong_streak_ = 0U;
            }
            continue;
          }
          if (gpu_ready) {
            if (!pending_completion_.has_value() && !terminate_after_response_ &&
                in_flight_launches_.size() == 1U && process_admitted()) {
              PendingGpuLaunch done_launch = std::move(in_flight_launches_.front());
              in_flight_launches_.pop_front();
              unpin_launch_objects(done_launch.pinned_ids);
              recycle_pinned_ids(done_launch.pinned_ids);
              burst_flushes_since_idle_ = 0U;
              const mf_shared_status_v1 sub_st =
                  mf_client_ring_try_submit_v1(&completion_, &done_launch.completion);
              // Overlap telemetry + UniQueue fence sync & next-slot preopen with client wake-up.
              const std::uint64_t end_ns = monotonic_time_ns_coarse();
              const std::uint64_t work_end =
                  end_ns >= done_launch.work_start_ns ? end_ns : done_launch.work_start_ns;
              (void)registry_authority_->record_work_batch(
                  1U, done_launch.work_start_ns, work_end,
                  done_launch.memory_active ? done_launch.work_start_ns : UINT64_MAX,
                  done_launch.memory_active);
              if (vulkan_route_ref_ != nullptr) {
                vulkan_route_ref_->poll_and_preopen_next_slot();
              } else {
                bool synced_done = false;
                (void)runtime_session_.poll_launch(done_launch.async_ticket, synced_done);
              }
              if (sub_st == MF_SHARED_SUCCESS) {
                did_work = true;
              } else if (sub_st == MF_SHARED_WOULD_BLOCK) {
                pending_completion_ = done_launch.completion;
              } else {
                return;
              }
            } else {
              const mf_shared_status_v1 poll_st = retire_completed_gpu_launches(false);
              if (poll_st == MF_SHARED_SUCCESS) {
                did_work = true;
              } else if (poll_st != MF_SHARED_WOULD_BLOCK && poll_st != MF_SHARED_RETRY) {
                return;
              }
            }
          }
        } else
#endif
        {
          for (std::uint32_t round = 0U; round < 384U; ++round) {
            for (std::uint32_t spin = 0U; spin < 32U; ++spin) {
#if defined(__x86_64__) || defined(_M_X64)
              __builtin_ia32_pause();
#elif defined(__aarch64__)
              __asm__ __volatile__("yield");
#endif
              if (__atomic_load_n(slot_seq, __ATOMIC_ACQUIRE) == target_seq) {
                ring_arrived = true;
                break;
              }
            }
            if (ring_arrived) {
              sync_pingpong_streak_ = 0U;
              break;
            }
            const mf_shared_status_v1 poll_st = retire_completed_gpu_launches(false);
            if (poll_st == MF_SHARED_SUCCESS && in_flight_launches_.empty()) {
              did_work = true;
              break;
            }
            if (poll_st != MF_SHARED_SUCCESS && poll_st != MF_SHARED_WOULD_BLOCK &&
                poll_st != MF_SHARED_RETRY) {
              return;
            }
          }
          if (ring_arrived) {
            continue;
          }
        }
      }
    }
    proactive_writeback_cold_dirty_l2();

    if (tombstone_deadline_expired()) {
      return;
    }
    if (tombstoned && !pending_completion_.has_value() && in_flight_launches_.empty() &&
        deferred_control_.has_value()) {
      ReceivedPacket packet = std::move(*deferred_control_);
      deferred_control_.reset();
      if (!handle_control_packet(std::move(packet))) {
        return;
      }
      continue;
    }

    const bool has_in_flight = !in_flight_launches_.empty();
    if (did_work || has_in_flight) {
      idle_wait_rounds = 0U;
    }
    if (can_ring_wait && (did_work || has_in_flight) &&
        (did_work || hot_ring_streak < 32U)) {
      const std::uint64_t rpos =
          __atomic_load_n(&submission_.header->consumer.position, __ATOMIC_RELAXED);
      const std::uint32_t rmask = submission_.capacity - UINT32_C(1);
      if (__atomic_load_n(
              &submission_.descriptors[rpos & static_cast<std::uint64_t>(rmask)].sequence,
              __ATOMIC_ACQUIRE) == rpos + UINT64_C(1)) {
        ++hot_ring_streak;
        continue;
      }
      int hot_ctrl_ready = 0;
      if ((hot_ring_streak & 15U) == 0U && !(sync_pingpong_streak_ >= 2U && !has_in_flight)) {
        pollfd hot_ctrl{.fd = peer_.get(), .events = POLLIN, .revents = 0};
        do {
          hot_ctrl_ready = poll(&hot_ctrl, 1U, 0);
        } while (hot_ctrl_ready < 0 && errno == EINTR && shutdown_requested == 0);
      }
      if (hot_ctrl_ready == 0) {
        ++hot_ring_streak;
        bool ctrl_arrived = false;
        const std::uint32_t hot_ctrl_mask =
            (sync_pingpong_streak_ >= 2U && !has_in_flight)
                ? UINT32_C(31)
                : ((hot_ctrl_streak > 0U) ? UINT32_C(3) : UINT32_C(15));
        if (!has_in_flight) {
          if (wait_ring_or_ctrl(UINT64_C(50000), hot_ctrl_mask, &ctrl_arrived)) {
            continue;
          }
        } else if (wait_ring_or_ctrl(UINT64_C(10000), hot_ctrl_mask, &ctrl_arrived) ||
                   (!ctrl_arrived && has_in_flight)) {
          continue;
        }
      }
    }
    hot_ring_streak = 0U;

    const bool draining_completion = tombstoned && (pending_completion_.has_value() || has_in_flight);
    pollfd descriptor{.fd = peer_.get(),
                      .events = static_cast<short>(draining_completion ? 0 : POLLIN),
                      .revents = 0};
    int poll_result = -1;
    const int poll_timeout =
        draining_completion
            ? tombstone_poll_timeout_ms()
            : ((tombstoned || can_ring_wait || has_in_flight) ? 0 : kSessionPollMilliseconds);
    do {
      poll_result = poll(&descriptor, 1U, poll_timeout);
    } while (poll_result < 0 && errno == EINTR && shutdown_requested == 0);
    if (poll_result < 0) {
      return;
    }
    if ((descriptor.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
      return;
    }
    if (draining_completion) {
      continue;
    }
    if (poll_result == 0) {
      if (tombstoned) {
        return;
      }
      if (can_ring_wait && hot_ctrl_streak > 0U) {
        // Avoid sleeping 100-500 us in ring futex wait during active control-socket bursts
        // (e.g. empty_cache() cuMemFree/arg-block releases, storm_alloc, full_rope).
        bool ctrl_arrived = false;
        if (wait_ring_or_ctrl(UINT64_C(40000), /*ctrl_poll_mask=*/1U, &ctrl_arrived)) {
          continue;
        }
        if (ctrl_arrived) {
          --hot_ctrl_streak;
          continue;
        }
        hot_ctrl_streak = 0U;
      }
      // Wait on the submission ring so both hot bursts and active-window requests wake quickly
      // without a 2 ms poll blindspot, while keeping true long-idle CPU usage low.
      if (can_ring_wait) {
        if (idle_wait_rounds < 200U) {
          ++idle_wait_rounds;
        }
        const std::uint64_t wait_ns =
            has_in_flight
                ? UINT64_C(20000)
                : (did_work ? UINT64_C(50000)
                            : ((idle_wait_rounds < 200U) ? UINT64_C(100000) : UINT64_C(500000)));
        (void)mf_client_ring_wait_readable_v1(&submission_, wait_ns);
      }
      continue;
    }
    if ((descriptor.revents & POLLIN) != 0) {
      idle_wait_rounds = 0U;
      hot_ctrl_streak = 32U;
      ReceivedPacket packet;
      const PacketStatus packet_status = receive_packet(peer_.get(), 1U, packet);
      if (packet_status != PacketStatus::kOk || !handle_control_packet(std::move(packet))) {
        return;
      }
    }
    if (tombstoned) {
      return;
    }
  }
}

} // namespace metaflux::service::detail
