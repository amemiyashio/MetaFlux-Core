#include "metaflux/compiler/ir/io_executor.hpp"

#include <condition_variable>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace metaflux::compiler {
namespace {

thread_local bool g_in_io_executor_thread = false;

struct SharedTask {
  std::mutex mutex;
  std::condition_variable cv;
  bool done = false;
  bool ok = false;
  bool abandoned = false;
  std::atomic<std::uint64_t>* active_abandoned = nullptr;
};

} // namespace

std::chrono::milliseconds
IoExecutor::env_timeout_or(std::chrono::milliseconds fallback) noexcept {
  const char* env = std::getenv("METAFLUX_CACHE_IO_TIMEOUT_MS");
  if (env == nullptr || env[0] == '\0') {
    return fallback;
  }
  char* end = nullptr;
  const long long parsed = std::strtoll(env, &end, 10);
  if (end == env || (end != nullptr && *end != '\0') || parsed <= 0) {
    return fallback;
  }
  return std::chrono::milliseconds(parsed);
}

IoExecutor::IoExecutor(IoExecutorConfig config) noexcept
    : default_timeout_(config.default_timeout.count() > 0
                           ? config.default_timeout
                           : env_timeout_or(std::chrono::milliseconds(5000))),
      max_abandoned_workers_(config.max_abandoned_workers > 0U ? config.max_abandoned_workers
                                                               : 32U) {}

IoStatus IoExecutor::run(std::function<bool()> operation,
                         std::optional<std::chrono::milliseconds> timeout_override) noexcept {
  if (!operation) {
    return IoStatus::Error;
  }
  // Re-entrancy guard: if we are already executing inside an IoExecutor worker thread,
  // run synchronously to prevent nested worker exhaustion or lock inversion.
  if (g_in_io_executor_thread) {
    try {
      return operation() ? IoStatus::Ok : IoStatus::Error;
    } catch (...) {
      return IoStatus::Error;
    }
  }

  const auto timeout =
      (timeout_override.has_value() && timeout_override->count() > 0) ? *timeout_override
                                                                      : default_timeout_;
  if (timeout.count() <= 0) {
    try {
      return operation() ? IoStatus::Ok : IoStatus::Error;
    } catch (...) {
      return IoStatus::Error;
    }
  }

  if (active_abandoned_.load(std::memory_order_relaxed) >= max_abandoned_workers_) {
    return IoStatus::TimedOut;
  }

  auto shared = std::make_shared<SharedTask>();
  shared->active_abandoned = &active_abandoned_;

  try {
    std::thread worker([shared, op = std::move(operation)]() mutable {
      struct ScopeGuard {
        ScopeGuard() noexcept { g_in_io_executor_thread = true; }
        ~ScopeGuard() noexcept { g_in_io_executor_thread = false; }
      } guard;

      bool result = false;
      try {
        result = op();
      } catch (...) {
        result = false;
      }

      bool was_abandoned = false;
      {
        std::scoped_lock lock(shared->mutex);
        shared->ok = result;
        shared->done = true;
        was_abandoned = shared->abandoned;
      }
      shared->cv.notify_one();
      if (was_abandoned && shared->active_abandoned != nullptr) {
        shared->active_abandoned->fetch_sub(1U, std::memory_order_relaxed);
      }
    });

    std::unique_lock lock(shared->mutex);
    const bool completed = shared->cv.wait_for(lock, timeout, [&]() { return shared->done; });
    if (completed) {
      const bool ok = shared->ok;
      lock.unlock();
      if (worker.joinable()) {
        worker.join();
      }
      return ok ? IoStatus::Ok : IoStatus::Error;
    }

    // Operation timed out (e.g., stalled NFS/Lustre syscall): mark abandoned and detach.
    shared->abandoned = true;
    abandoned_workers_.fetch_add(1U, std::memory_order_relaxed);
    active_abandoned_.fetch_add(1U, std::memory_order_relaxed);
    lock.unlock();
    if (worker.joinable()) {
      worker.detach();
    }
    return IoStatus::TimedOut;
  } catch (...) {
    return IoStatus::Error;
  }
}

} // namespace metaflux::compiler
