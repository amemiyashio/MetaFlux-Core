#ifndef METAFLUX_COMPILER_IO_EXECUTOR_HPP
#define METAFLUX_COMPILER_IO_EXECUTOR_HPP

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>

namespace metaflux::compiler {

enum class IoStatus : std::uint32_t {
  Ok,
  TimedOut,
  Error,
};

struct IoExecutorConfig {
  // 0 means read METAFLUX_CACHE_IO_TIMEOUT_MS (or default 5000ms).
  std::chrono::milliseconds default_timeout{0};
  std::uint32_t max_abandoned_workers = 32U;
};

// Bounded-timeout I/O executor modeled on DeepJIT's detached-worker pattern:
// protects cache lookups/publications from hung network filesystems (NFS/Lustre)
// by detaching stalled worker threads on timeout and guarding against re-entrancy.
class IoExecutor final {
public:
  explicit IoExecutor(IoExecutorConfig config = {}) noexcept;
  ~IoExecutor() = default;

  IoExecutor(const IoExecutor&) = delete;
  IoExecutor& operator=(const IoExecutor&) = delete;

  [[nodiscard]] static std::chrono::milliseconds env_timeout_or(
      std::chrono::milliseconds fallback) noexcept;

  [[nodiscard]] std::chrono::milliseconds default_timeout() const noexcept {
    return default_timeout_;
  }

  [[nodiscard]] IoStatus
  run(std::function<bool()> operation,
      std::optional<std::chrono::milliseconds> timeout_override = std::nullopt) noexcept;

  [[nodiscard]] std::uint64_t abandoned_worker_count() const noexcept {
    return abandoned_workers_.load(std::memory_order_relaxed);
  }

  [[nodiscard]] std::uint64_t active_abandoned_count() const noexcept {
    return active_abandoned_.load(std::memory_order_relaxed);
  }

private:
  std::chrono::milliseconds default_timeout_{5000};
  std::uint32_t max_abandoned_workers_ = 32U;
  std::atomic<std::uint64_t> abandoned_workers_{0U};
  std::atomic<std::uint64_t> active_abandoned_{0U};
};

} // namespace metaflux::compiler

#endif
