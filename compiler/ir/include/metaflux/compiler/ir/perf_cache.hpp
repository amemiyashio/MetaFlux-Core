#ifndef METAFLUX_COMPILER_PERF_CACHE_HPP
#define METAFLUX_COMPILER_PERF_CACHE_HPP

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace metaflux::compiler {

// Safe shared-object linker flags for NFS/Lustre-backed JIT artifact loading (DeepJIT):
//   - `-Wl,--no-mmap-output-file`: prevents SIGBUS crashes when linking onto shared filesystems.
//   - `-Wl,-Bsymbolic`: binds internal helper symbols within each compiled kernel .so so
//     co-loaded kernels never suffer dynamic linker symbol interposition collisions.
[[nodiscard]] inline constexpr std::array<std::string_view, 2> safe_shared_linker_flags() noexcept {
  return {"-Wl,--no-mmap-output-file", "-Wl,-Bsymbolic"};
}

// Wait-Free-Read Decode Kernel Performance Cache with 2-Hour Grace-Window Reclamation:
//   - Readers perform a single acquire atomic pointer load and read an immutable snapshot
//     hash map with ZERO locks and ZERO reference-count cache-line bouncing!
//   - Writers publish a new immutable snapshot atomically and retire the previous snapshot into
//     a grace-window list, reclaiming snapshots only once `now - retired_at >= grace_window`
//     (default 2 hours = 7200s, matching DeepInfer/DeepJIT long-running serving grace safety).
template <typename Key, typename Value> class DecodePerfCache {
public:
  using ClockFn = std::function<std::uint64_t()>;

  explicit DecodePerfCache(std::uint64_t grace_window_ns = 2ULL * 3600ULL * 1'000'000'000ULL,
                           ClockFn clock = {})
      : grace_window_ns_(grace_window_ns),
        clock_(clock ? std::move(clock) : default_clock_ns),
        current_owner_(std::make_unique<Snapshot>()),
        current_(current_owner_.get()) {}

  ~DecodePerfCache() = default;

  DecodePerfCache(const DecodePerfCache&) = delete;
  DecodePerfCache& operator=(const DecodePerfCache&) = delete;

  // Wait-free hot-path lookup (zero mutexes, zero writes!).
  [[nodiscard]] std::optional<Value> lookup(const Key& key) const noexcept {
    const Snapshot* snap = current_.load(std::memory_order_acquire);
    if (snap == nullptr) {
      return std::nullopt;
    }
    const auto it = snap->entries.find(key);
    if (it == snap->entries.end()) {
      return std::nullopt;
    }
    return it->second;
  }

  // Serialized copy-on-write update + grace-window reclamation of expired snapshots.
  void insert_or_assign(const Key& key, const Value& value) {
    std::scoped_lock lock(write_mu_);
    auto next = std::make_unique<Snapshot>(*current_owner_);
    next->entries.insert_or_assign(key, value);
    const std::uint64_t now_ns = clock_();
    Snapshot* raw_next = next.get();
    current_.store(raw_next, std::memory_order_release);
    retired_.push_back(RetiredSnapshot{
        .snapshot = std::move(current_owner_),
        .retired_at_ns = now_ns,
    });
    current_owner_ = std::move(next);
    reclaim_expired_locked(now_ns);
  }

  // Explicitly triggers reclamation of retired snapshots past the 2-hour grace window.
  std::size_t reclaim_expired() {
    std::scoped_lock lock(write_mu_);
    return reclaim_expired_locked(clock_());
  }

  [[nodiscard]] std::size_t retired_snapshot_count() const noexcept {
    std::scoped_lock lock(write_mu_);
    return retired_.size();
  }

  [[nodiscard]] std::size_t size() const noexcept {
    const Snapshot* snap = current_.load(std::memory_order_acquire);
    return snap != nullptr ? snap->entries.size() : 0U;
  }

private:
  struct Snapshot {
    std::unordered_map<Key, Value> entries;
  };
  struct RetiredSnapshot {
    std::unique_ptr<Snapshot> snapshot;
    std::uint64_t retired_at_ns = 0U;
  };

  static std::uint64_t default_clock_ns() noexcept {
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
  }

  std::size_t reclaim_expired_locked(std::uint64_t now_ns) noexcept {
    std::size_t reclaimed = 0U;
    std::size_t write_idx = 0U;
    for (std::size_t i = 0U; i < retired_.size(); ++i) {
      if (now_ns >= retired_[i].retired_at_ns &&
          (now_ns - retired_[i].retired_at_ns) >= grace_window_ns_) {
        retired_[i].snapshot.reset();
        ++reclaimed;
      } else {
        if (write_idx != i) {
          retired_[write_idx] = std::move(retired_[i]);
        }
        ++write_idx;
      }
    }
    retired_.resize(write_idx);
    return reclaimed;
  }

  std::uint64_t grace_window_ns_;
  ClockFn clock_;
  mutable std::mutex write_mu_;
  std::unique_ptr<Snapshot> current_owner_;
  std::atomic<const Snapshot*> current_{nullptr};
  std::vector<RetiredSnapshot> retired_;
};

} // namespace metaflux::compiler

#endif
