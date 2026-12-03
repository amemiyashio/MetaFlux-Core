#include "hsa_api.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/power.h"

#include <hsa/hsa.h>

#include <atomic>
#include <chrono>
#include <utility>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {

namespace {
std::atomic<std::uint32_t> g_kfd_fence_spin_iters{4000U};
std::atomic<std::uint32_t> g_kfd_fence_active_wait{0U};
} // namespace

void KfdFence::set_wait_policy(std::uint32_t wait_policy, std::uint32_t spin_us) noexcept {
  if (wait_policy == MF_POWER_WAIT_INTERRUPT_C6) {
    g_kfd_fence_spin_iters.store(spin_us > 0U ? spin_us * 20U : 0U, std::memory_order_relaxed);
    g_kfd_fence_active_wait.store(0U, std::memory_order_relaxed);
  } else if (wait_policy == MF_POWER_WAIT_ACTIVE_POLL) {
    g_kfd_fence_spin_iters.store(spin_us > 0U ? spin_us * 20U : 4000U, std::memory_order_relaxed);
    g_kfd_fence_active_wait.store(1U, std::memory_order_relaxed);
  } else if (wait_policy == MF_POWER_WAIT_HYBRID_SPIN) {
    g_kfd_fence_spin_iters.store(spin_us > 0U ? spin_us * 20U : 4000U, std::memory_order_relaxed);
    g_kfd_fence_active_wait.store(0U, std::memory_order_relaxed);
  } else {
    g_kfd_fence_spin_iters.store(4000U, std::memory_order_relaxed);
    g_kfd_fence_active_wait.store(0U, std::memory_order_relaxed);
  }
}

KfdFence::KfdFence(KfdMemoryPool& pool) {
  (void)pool;
  if (!ensure_hsa_loaded()) return;
  hsa_signal_t sig{0};
  hsa_status_t s = hsa_dispatch().signal_create(1, 0, nullptr, &sig);
  if (s == HSA_STATUS_SUCCESS) {
    signal_ptr_ = reinterpret_cast<AmdSignal*>(sig.handle);
  }
}

KfdFence::~KfdFence() {
  if (signal_ptr_) {
    hsa_signal_t sig{reinterpret_cast<std::uint64_t>(signal_ptr_)};
    if (const auto& hsa = hsa_dispatch(); hsa.signal_destroy != nullptr) {
      hsa.signal_destroy(sig);
    }
    signal_ptr_ = nullptr;
  }
}

KfdFence::KfdFence(KfdFence&& other) noexcept
    : buffer_(std::move(other.buffer_)),
      signal_ptr_(other.signal_ptr_),
      dispatch_time_(other.dispatch_time_),
      elapsed_ns_(other.elapsed_ns_),
      timing_enabled_(other.timing_enabled_) {
  other.signal_ptr_ = nullptr;
}

KfdFence& KfdFence::operator=(KfdFence&& other) noexcept {
  if (this != &other) {
    if (signal_ptr_) {
      hsa_signal_t sig{reinterpret_cast<std::uint64_t>(signal_ptr_)};
      if (const auto& hsa = hsa_dispatch(); hsa.signal_destroy != nullptr) {
        hsa.signal_destroy(sig);
      }
    }
    buffer_ = std::move(other.buffer_);
    signal_ptr_ = other.signal_ptr_;
    dispatch_time_ = other.dispatch_time_;
    elapsed_ns_ = other.elapsed_ns_;
    timing_enabled_ = other.timing_enabled_;
    other.signal_ptr_ = nullptr;
  }
  return *this;
}

std::uint64_t KfdFence::signal_handle() const noexcept {
  return reinterpret_cast<std::uint64_t>(signal_ptr_);
}

std::int64_t KfdFence::read_value() const noexcept {
  if (!signal_ptr_) return -1;
  return __atomic_load_n(&signal_ptr_->value, __ATOMIC_ACQUIRE);
}

void KfdFence::reset(std::int64_t initial_value) noexcept {
  if (signal_ptr_) {
    __atomic_store_n(&signal_ptr_->value, initial_value, __ATOMIC_RELEASE);
  }
  elapsed_ns_ = 0;
}

void KfdFence::mark_dispatch_time() noexcept {
  if (timing_enabled_) {
    dispatch_time_ = std::chrono::steady_clock::now();
  }
}

std::uint64_t KfdFence::elapsed_nanoseconds() const noexcept {
  return elapsed_ns_;
}

bool KfdFence::wait_equal(std::int64_t expected_value, std::chrono::nanoseconds timeout) noexcept {
  if (!signal_ptr_) return false;

  hsa_signal_t signal{reinterpret_cast<std::uint64_t>(signal_ptr_)};
  if (!hsa_dispatch().loaded) return false;
  const std::uint32_t spins = g_kfd_fence_spin_iters.load(std::memory_order_relaxed);
  const hsa_wait_state_t wstate = (g_kfd_fence_active_wait.load(std::memory_order_relaxed) != 0U)
                                      ? HSA_WAIT_STATE_ACTIVE
                                      : HSA_WAIT_STATE_BLOCKED;
  hsa_signal_value_t val = mf_kfd_signal_wait(&native_hsa_core_api(), signal,
      HSA_SIGNAL_CONDITION_EQ, expected_value, spins,
      static_cast<std::uint64_t>(timeout.count()), wstate);

  if (val == expected_value) {
    if (timing_enabled_) {
      auto end = std::chrono::steady_clock::now();
      elapsed_ns_ = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(end - dispatch_time_).count());
    }
    return true;
  }
  return false;
}

std::uint64_t KfdFence::hardware_start_ts() const noexcept {
  return signal_ptr_ ? signal_ptr_->start_ts : 0;
}

std::uint64_t KfdFence::hardware_end_ts() const noexcept {
  return signal_ptr_ ? signal_ptr_->end_ts : 0;
}

std::uint64_t KfdFence::hardware_duration_cycles() const noexcept {
  if (!signal_ptr_ || signal_ptr_->end_ts < signal_ptr_->start_ts) return 0;
  return signal_ptr_->end_ts - signal_ptr_->start_ts;
}

} // namespace metaflux::backend::amdgpu_rdna3_kfd_direct
