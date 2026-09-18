#include "metaflux/backend/amdgpu_native/fence.hpp"

#include <hsa/hsa.h>

#include <chrono>
#include <utility>

namespace metaflux::backend::amdgpu_native {

KfdFence::KfdFence(KfdMemoryPool& pool) {
  (void)pool;
  hsa_signal_t sig{0};
  hsa_status_t s = hsa_signal_create(1, 0, nullptr, &sig);
  if (s == HSA_STATUS_SUCCESS) {
    signal_ptr_ = reinterpret_cast<AmdSignal*>(sig.handle);
  }
}

KfdFence::~KfdFence() {
  if (signal_ptr_) {
    hsa_signal_t sig{reinterpret_cast<std::uint64_t>(signal_ptr_)};
    hsa_signal_destroy(sig);
    signal_ptr_ = nullptr;
  }
}

KfdFence::KfdFence(KfdFence&& other) noexcept
    : buffer_(std::move(other.buffer_)),
      signal_ptr_(other.signal_ptr_),
      dispatch_time_(other.dispatch_time_),
      elapsed_ns_(other.elapsed_ns_) {
  other.signal_ptr_ = nullptr;
}

KfdFence& KfdFence::operator=(KfdFence&& other) noexcept {
  if (this != &other) {
    if (signal_ptr_) {
      hsa_signal_t sig{reinterpret_cast<std::uint64_t>(signal_ptr_)};
      hsa_signal_destroy(sig);
    }
    buffer_ = std::move(other.buffer_);
    signal_ptr_ = other.signal_ptr_;
    dispatch_time_ = other.dispatch_time_;
    elapsed_ns_ = other.elapsed_ns_;
    other.signal_ptr_ = nullptr;
  }
  return *this;
}

std::uint64_t KfdFence::signal_handle() const noexcept {
  return reinterpret_cast<std::uint64_t>(signal_ptr_);
}

std::int64_t KfdFence::read_value() const noexcept {
  if (!signal_ptr_) return -1;
  hsa_signal_t sig{reinterpret_cast<std::uint64_t>(signal_ptr_)};
  return hsa_signal_load_scacquire(sig);
}

void KfdFence::reset(std::int64_t initial_value) noexcept {
  if (signal_ptr_) {
    hsa_signal_t sig{reinterpret_cast<std::uint64_t>(signal_ptr_)};
    hsa_signal_store_screlease(sig, initial_value);
  }
  elapsed_ns_ = 0;
}

void KfdFence::mark_dispatch_time() noexcept {
  dispatch_time_ = std::chrono::steady_clock::now();
}

std::uint64_t KfdFence::elapsed_nanoseconds() const noexcept {
  return elapsed_ns_;
}

bool KfdFence::wait_equal(std::int64_t expected_value, std::chrono::nanoseconds timeout) noexcept {
  if (!signal_ptr_) return false;

  hsa_signal_t sig{reinterpret_cast<std::uint64_t>(signal_ptr_)};

  // Fast-path 1: Immediate check with zero syscalls or waitcnt overhead
  if (hsa_signal_load_scacquire(sig) == expected_value) {
    auto end = std::chrono::steady_clock::now();
    elapsed_ns_ = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - dispatch_time_).count());
    return true;
  }

  // Fast-path 2: Active spin window using CPU pause for sub-microsecond latency
  constexpr int MAX_SPIN_ITERS = 4000;
  for (int spin = 0; spin < MAX_SPIN_ITERS; ++spin) {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
    if (hsa_signal_load_scacquire(sig) == expected_value) {
      auto end = std::chrono::steady_clock::now();
      elapsed_ns_ = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(end - dispatch_time_).count());
      return true;
    }
  }

  // Slow-path fallback: Sleep on kernel interrupt for long-running compute
  auto timeout_count = static_cast<std::uint64_t>(timeout.count());
  hsa_signal_value_t val = hsa_signal_wait_scacquire(
      sig, HSA_SIGNAL_CONDITION_EQ, expected_value, timeout_count, HSA_WAIT_STATE_BLOCKED);

  if (val == expected_value) {
    auto end = std::chrono::steady_clock::now();
    elapsed_ns_ = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - dispatch_time_).count());
    return true;
  }
  return false;
}

} // namespace metaflux::backend::amdgpu_native
