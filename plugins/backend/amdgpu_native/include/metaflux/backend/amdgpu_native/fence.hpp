#ifndef METAFLUX_BACKEND_AMDGPU_NATIVE_FENCE_HPP
#define METAFLUX_BACKEND_AMDGPU_NATIVE_FENCE_HPP

#include "metaflux/backend/amdgpu_native/memory.hpp"
#include "metaflux/backend/amdgpu_native/types.hpp"

#include <chrono>
#include <cstdint>
#include <memory>

namespace metaflux::backend::amdgpu_native {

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
};

} // namespace metaflux::backend::amdgpu_native

#endif // METAFLUX_BACKEND_AMDGPU_NATIVE_FENCE_HPP
