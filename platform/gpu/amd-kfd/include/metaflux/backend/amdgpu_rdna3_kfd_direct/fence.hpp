#ifndef METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_FENCE_HPP
#define METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_FENCE_HPP

#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/types.hpp"

#include <chrono>
#include <cstdint>
#include <memory>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {

class KfdFence final {
public:
  explicit KfdFence(KfdMemoryPool& pool);
  ~KfdFence();

  KfdFence(KfdFence&& other) noexcept;
  KfdFence& operator=(KfdFence&& other) noexcept;
  KfdFence(const KfdFence&) = delete;
  KfdFence& operator=(const KfdFence&) = delete;

  [[nodiscard]] std::uint64_t signal_handle() const noexcept;
  [[nodiscard]] std::int64_t read_value() const noexcept;
  void reset(std::int64_t initial_value = 1) noexcept;

  [[nodiscard]] bool wait_equal(
      std::int64_t expected_value = 0,
      std::chrono::nanoseconds timeout = std::chrono::seconds(2)) noexcept;

  // Hot-update wait policy (MF_POWER_WAIT_*) across KfdFence waits.
  static void set_wait_policy(std::uint32_t wait_policy, std::uint32_t spin_us) noexcept;

  void set_timing_enabled(bool enabled) noexcept { timing_enabled_ = enabled; }
  void mark_dispatch_time() noexcept;
  [[nodiscard]] std::uint64_t elapsed_nanoseconds() const noexcept;

  // Direct CP hardware timestamp telemetry in GPU clock cycles
  [[nodiscard]] std::uint64_t hardware_start_ts() const noexcept;
  [[nodiscard]] std::uint64_t hardware_end_ts() const noexcept;
  [[nodiscard]] std::uint64_t hardware_duration_cycles() const noexcept;

private:
  std::shared_ptr<KfdBuffer> buffer_;
  AmdSignal* signal_ptr_ = nullptr;
  std::chrono::steady_clock::time_point dispatch_time_;
  std::uint64_t elapsed_ns_ = 0;
  bool timing_enabled_ = true;
};

} // namespace metaflux::backend::amdgpu_rdna3_kfd_direct

#endif // METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_FENCE_HPP
