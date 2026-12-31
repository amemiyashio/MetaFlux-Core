#ifndef METAFLUX_BACKEND_SLOT_TABLE_HPP
#define METAFLUX_BACKEND_SLOT_TABLE_HPP

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace metaflux::backend {

// O(1) flat generation-indexed handle table replacing std::unordered_map / linear vectors
// on hot paths across platform plugins, execution/native, and services/metafluxd.
// Handle wire encoding: (generation << 32) | (slot_index + 1). Zero is always invalid.
template <typename T>
class SlotTable final {
public:
  struct Entry {
    std::uint32_t generation = 1U;
    bool occupied = false;
    T value{};
  };

  static constexpr std::uint32_t decode_index(std::uint64_t handle) noexcept {
    return static_cast<std::uint32_t>(handle & UINT64_C(0xFFFFFFFF)) - 1U;
  }

  static constexpr std::uint32_t decode_generation(std::uint64_t handle) noexcept {
    return static_cast<std::uint32_t>(handle >> 32U);
  }

  std::uint64_t emplace(T val) {
    std::uint32_t idx = 0U;
    if (!free_indices_.empty()) {
      idx = free_indices_.back();
      free_indices_.pop_back();
      auto& e = entries_[idx];
      e.occupied = true;
      e.value = std::move(val);
      ++live_count_;
      return encode_handle(idx, e.generation);
    }
    idx = static_cast<std::uint32_t>(entries_.size());
    entries_.push_back(Entry{1U, true, std::move(val)});
    ++live_count_;
    return encode_handle(idx, 1U);
  }

  T* find(std::uint64_t handle) noexcept {
    if (handle == 0U) {
      return nullptr;
    }
    const std::uint32_t idx_plus_1 = static_cast<std::uint32_t>(handle & UINT64_C(0xFFFFFFFF));
    const std::uint32_t gen = static_cast<std::uint32_t>(handle >> 32U);
    if (idx_plus_1 == 0U) {
      return nullptr;
    }
    const std::uint32_t idx = idx_plus_1 - 1U;
    if (idx >= entries_.size()) {
      return nullptr;
    }
    auto& e = entries_[idx];
    if (!e.occupied || e.generation != gen) {
      return nullptr;
    }
    return &e.value;
  }

  const T* find(std::uint64_t handle) const noexcept {
    if (handle == 0U) {
      return nullptr;
    }
    const std::uint32_t idx_plus_1 = static_cast<std::uint32_t>(handle & UINT64_C(0xFFFFFFFF));
    const std::uint32_t gen = static_cast<std::uint32_t>(handle >> 32U);
    if (idx_plus_1 == 0U) {
      return nullptr;
    }
    const std::uint32_t idx = idx_plus_1 - 1U;
    if (idx >= entries_.size()) {
      return nullptr;
    }
    const auto& e = entries_[idx];
    if (!e.occupied || e.generation != gen) {
      return nullptr;
    }
    return &e.value;
  }

  bool erase(std::uint64_t handle) noexcept {
    if (handle == 0U) {
      return false;
    }
    const std::uint32_t idx_plus_1 = static_cast<std::uint32_t>(handle & UINT64_C(0xFFFFFFFF));
    const std::uint32_t gen = static_cast<std::uint32_t>(handle >> 32U);
    if (idx_plus_1 == 0U) {
      return false;
    }
    const std::uint32_t idx = idx_plus_1 - 1U;
    if (idx >= entries_.size()) {
      return false;
    }
    auto& e = entries_[idx];
    if (!e.occupied || e.generation != gen) {
      return false;
    }
    e.occupied = false;
    e.value = T{};
    e.generation = (e.generation + 1U == 0U) ? 1U : (e.generation + 1U);
    free_indices_.push_back(idx);
    --live_count_;
    return true;
  }

  template <typename Fn>
  void for_each(Fn&& fn) {
    for (std::uint32_t i = 0U; i < static_cast<std::uint32_t>(entries_.size()); ++i) {
      if (entries_[i].occupied) {
        fn(encode_handle(i, entries_[i].generation), entries_[i].value);
      }
    }
  }

  template <typename Fn>
  void for_each(Fn&& fn) const {
    for (std::uint32_t i = 0U; i < static_cast<std::uint32_t>(entries_.size()); ++i) {
      if (entries_[i].occupied) {
        fn(encode_handle(i, entries_[i].generation), entries_[i].value);
      }
    }
  }

  template <typename Pred>
  void erase_if(Pred&& pred) {
    for (std::uint32_t i = 0U; i < static_cast<std::uint32_t>(entries_.size()); ++i) {
      if (entries_[i].occupied && pred(encode_handle(i, entries_[i].generation), entries_[i].value)) {
        entries_[i].occupied = false;
        entries_[i].value = T{};
        entries_[i].generation =
            (entries_[i].generation + 1U == 0U) ? 1U : (entries_[i].generation + 1U);
        free_indices_.push_back(i);
        --live_count_;
      }
    }
  }

  void clear() noexcept {
    entries_.clear();
    free_indices_.clear();
    live_count_ = 0U;
  }

  [[nodiscard]] std::size_t live_count() const noexcept { return live_count_; }
  [[nodiscard]] bool empty() const noexcept { return live_count_ == 0U; }
  [[nodiscard]] const Entry* raw_entries() const noexcept { return entries_.data(); }
  [[nodiscard]] std::size_t raw_size() const noexcept { return entries_.size(); }

private:
  static constexpr std::uint64_t encode_handle(std::uint32_t idx, std::uint32_t gen) noexcept {
    return (static_cast<std::uint64_t>(gen) << 32U) | static_cast<std::uint64_t>(idx + 1U);
  }

  std::vector<Entry> entries_;
  std::vector<std::uint32_t> free_indices_;
  std::size_t live_count_ = 0U;
};

} // namespace metaflux::backend

#endif
