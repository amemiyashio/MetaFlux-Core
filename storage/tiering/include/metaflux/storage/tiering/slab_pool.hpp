#ifndef METAFLUX_STORAGE_TIERING_SLAB_POOL_HPP
#define METAFLUX_STORAGE_TIERING_SLAB_POOL_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "metaflux/storage/tiering/host_slab.hpp"

namespace metaflux::storage::tiering {

// Strictly owner-thread-owned pool of recycled 4 KiB-aligned AnonymousHostSlab +
// device host-pointer handle pairs, bucketed LIFO by slab.mapped_size().
// Parameterized on DeviceHandleT so L04 storage/tiering never depends upward on L07 runtime/.
template <typename DeviceHandleT>
class L2SlabPool final {
 public:
  struct Entry final {
    // CRITICAL destruction order: slab MUST be declared BEFORE device_buffer so ~Entry()
    // unregisters the external-host-memory device handle strictly BEFORE munmap().
    AnonymousHostSlab slab;
    DeviceHandleT device_buffer;
    std::uint64_t lru_seq = 0U;

    Entry() = default;
    ~Entry() = default;
    Entry(const Entry&) = delete;
    Entry& operator=(const Entry&) = delete;
    Entry(Entry&&) noexcept = default;
    Entry& operator=(Entry&& other) noexcept {
      if (this != &other) {
        // Unregister device handle strictly BEFORE munmap() of old slab.
        device_buffer.reset();
        slab = std::move(other.slab);
        device_buffer = std::move(other.device_buffer);
        lru_seq = std::exchange(other.lru_seq, 0U);
      }
      return *this;
    }

    void reset() noexcept {
      device_buffer.reset();
      slab.reset();
      lru_seq = 0U;
    }
  };

  L2SlabPool() = default;
  ~L2SlabPool() { clear(); }
  L2SlabPool(const L2SlabPool&) = delete;
  L2SlabPool& operator=(const L2SlabPool&) = delete;

  void configure(std::uint64_t max_bytes, std::size_t max_entries = 64U,
                 std::uint64_t max_registered_bytes = 0U,
                 std::size_t max_registered_entries = 0U) noexcept {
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

  [[nodiscard]] bool acquire(std::uint64_t aligned_bytes, Entry& out,
                             bool prefer_registered = true,
                             bool allow_unreg_fallback = true) noexcept {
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

  [[nodiscard]] bool recycle(Entry&& entry) noexcept {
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

  void clear() noexcept {
    // Destroy all registered device handles strictly before releasing unregistered slabs.
    buckets_.clear();
    unreg_buckets_.clear();
    cached_bytes_ = 0U;
    cached_entries_ = 0U;
    unreg_cached_bytes_ = 0U;
    unreg_cached_entries_ = 0U;
  }

  [[nodiscard]] std::uint64_t cached_bytes() const noexcept {
    return cached_bytes_ + unreg_cached_bytes_;
  }
  [[nodiscard]] std::uint64_t registered_bytes() const noexcept { return cached_bytes_; }
  [[nodiscard]] std::size_t cached_entries() const noexcept {
    return cached_entries_ + unreg_cached_entries_;
  }

 private:
  struct UnregEntry final {
    AnonymousHostSlab slab;
    std::uint64_t lru_seq = 0U;
  };

  void trim_registered_to_budget(std::uint64_t incoming_bytes) noexcept {
    while ((cached_bytes_ + incoming_bytes > reg_max_bytes_ ||
            (incoming_bytes > 0U && cached_entries_ >= reg_max_entries_)) &&
           cached_entries_ > 0U) {
      auto best_bucket = buckets_.end();
      std::uint64_t best_seq = std::numeric_limits<std::uint64_t>::max();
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

  void trim_unregistered_to_budget(std::uint64_t incoming_bytes) noexcept {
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

  [[nodiscard]] bool recycle_unregistered(AnonymousHostSlab&& slab) noexcept {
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

  std::unordered_map<std::uint64_t, std::vector<Entry>> buckets_;
  std::unordered_map<std::uint64_t, std::vector<UnregEntry>> unreg_buckets_;
  std::uint64_t max_bytes_ = UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024);
  std::size_t max_entries_ = 64U;
  std::uint64_t reg_max_bytes_ = UINT64_C(256) * UINT64_C(1024) * UINT64_C(1024);
  std::size_t reg_max_entries_ = 64U;
  std::uint64_t cached_bytes_ = 0U;
  std::size_t cached_entries_ = 0U;
  std::uint64_t unreg_cached_bytes_ = 0U;
  std::size_t unreg_cached_entries_ = 0U;
  std::uint64_t seq_ = 0U;
};

}  // namespace metaflux::storage::tiering

#endif  // METAFLUX_STORAGE_TIERING_SLAB_POOL_HPP
