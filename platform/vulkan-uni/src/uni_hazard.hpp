#pragma once

#include <array>
#include <cstdint>

namespace metaflux::platform::vulkan_uni {

constexpr std::uint32_t kMaxTrackedHazardHandles = 128U;

struct HazardRange {
  std::uint64_t handle = 0U;
  std::uint64_t offset = 0U;
  std::uint64_t size = 0U; // 0 == full buffer

  [[nodiscard]] bool overlaps(const HazardRange& other) const noexcept {
    if (handle != other.handle) {
      return false;
    }
    if (size == 0U || other.size == 0U) {
      return true;
    }
    const std::uint64_t a_end =
        (UINT64_MAX - offset < size) ? UINT64_MAX : (offset + size);
    const std::uint64_t b_end =
        (UINT64_MAX - other.offset < other.size) ? UINT64_MAX : (other.offset + other.size);
    return offset < b_end && other.offset < a_end;
  }
};

struct HazardTracker {
  static constexpr std::uint32_t kBloomThreshold = 4U;
  static constexpr std::size_t kBloomWords = 8U; // 512-bit monotonic bloom (lazy when count > 4)

  // Hot control fields live first on cache line 0; bloom arrays sit cold at the tail
  // so dep/small-batch workloads (count <= 4) never touch them.
  std::uint32_t write_count = 0U;
  std::uint32_t read_count = 0U;
  bool overflow = false;
  std::array<HazardRange, kMaxTrackedHazardHandles> dirty_writes{};
  std::array<HazardRange, kMaxTrackedHazardHandles> dirty_reads{};
  std::array<std::uint64_t, kBloomWords> write_bloom{};
  std::array<std::uint64_t, kBloomWords> read_bloom{};

  [[nodiscard]] static constexpr std::uint64_t mix_handle(std::uint64_t h) noexcept {
    return h * UINT64_C(0x9e3779b97f4a7c15);
  }

  static constexpr void bloom_insert(std::array<std::uint64_t, kBloomWords>& bloom,
                                     std::uint64_t h) noexcept {
    const std::uint64_t z = mix_handle(h);
    const std::size_t w0 = static_cast<std::size_t>((z >> 58U) & 3U);
    const std::size_t w1 = static_cast<std::size_t>(4U + ((z >> 52U) & 3U));
    bloom[w0] |= (UINT64_C(1) << ((z >> 46U) & 63U));
    bloom[w1] |= (UINT64_C(1) << ((z >> 40U) & 63U));
  }

  static void bloom_init_from(std::array<std::uint64_t, kBloomWords>& bloom,
                              const std::array<HazardRange, kMaxTrackedHazardHandles>& arr,
                              std::uint64_t extra_handle) noexcept {
    bloom = {};
    for (std::uint32_t i = 0U; i < kBloomThreshold; ++i) {
      bloom_insert(bloom, arr[i].handle);
    }
    bloom_insert(bloom, extra_handle);
  }

  [[nodiscard]] static constexpr bool
  bloom_may_contain(const std::array<std::uint64_t, kBloomWords>& bloom,
                    std::uint64_t h) noexcept {
    const std::uint64_t z = mix_handle(h);
    const std::size_t w0 = static_cast<std::size_t>((z >> 58U) & 3U);
    const std::size_t w1 = static_cast<std::size_t>(4U + ((z >> 52U) & 3U));
    return ((bloom[w0] & (UINT64_C(1) << ((z >> 46U) & 63U))) != 0U) &&
           ((bloom[w1] & (UINT64_C(1) << ((z >> 40U) & 63U))) != 0U);
  }

  void reset() noexcept {
    write_count = 0U;
    read_count = 0U;
    overflow = false;
  }

  [[nodiscard]] bool overlaps_write(const HazardRange& r) const noexcept {
    if (write_count == 0U) {
      return false;
    }
    if (write_count > kBloomThreshold && !bloom_may_contain(write_bloom, r.handle)) {
      return false;
    }
    for (std::uint32_t i = 0U; i < write_count; ++i) {
      if (dirty_writes[i].overlaps(r)) {
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] bool overlaps_read(const HazardRange& r) const noexcept {
    if (read_count == 0U) {
      return false;
    }
    if (read_count > kBloomThreshold && !bloom_may_contain(read_bloom, r.handle)) {
      return false;
    }
    for (std::uint32_t i = 0U; i < read_count; ++i) {
      if (dirty_reads[i].overlaps(r)) {
        return true;
      }
    }
    return false;
  }

  static void add_range(std::array<HazardRange, kMaxTrackedHazardHandles>& arr,
                        std::uint32_t& count, std::array<std::uint64_t, kBloomWords>& bloom,
                        bool& overflow_flag, const HazardRange& r,
                        bool coalesce_same_handle) noexcept {
    if (r.handle == 0U) {
      overflow_flag = true;
      return;
    }
    const bool use_bloom = (count > kBloomThreshold);
    if (!use_bloom || bloom_may_contain(bloom, r.handle)) {
      for (std::uint32_t i = 0U; i < count; ++i) {
        auto& e = arr[i];
        if (e.handle != r.handle) {
          continue;
        }
        if (e.size == 0U) {
          return;
        }
        if (r.size == 0U) {
          e.offset = 0U;
          e.size = 0U;
          return;
        }
        const std::uint64_t r_end =
            (UINT64_MAX - r.offset < r.size) ? UINT64_MAX : (r.offset + r.size);
        const std::uint64_t e_end =
            (UINT64_MAX - e.offset < e.size) ? UINT64_MAX : (e.offset + e.size);
        if (e.offset <= r.offset && e_end >= r_end) {
          return;
        }
        if (r.offset <= e.offset && r_end >= e_end) {
          e = r;
          return;
        }
        if (coalesce_same_handle) {
          const std::uint64_t u_off = (e.offset < r.offset) ? e.offset : r.offset;
          const std::uint64_t u_end = (e_end > r_end) ? e_end : r_end;
          if (u_end == UINT64_MAX) {
            e.offset = 0U;
            e.size = 0U;
          } else {
            e.offset = u_off;
            e.size = u_end - u_off;
          }
          return;
        }
      }
    }
    if (count < kMaxTrackedHazardHandles) {
      if (count == kBloomThreshold) {
        bloom_init_from(bloom, arr, r.handle);
      } else if (use_bloom) {
        bloom_insert(bloom, r.handle);
      }
      arr[count++] = r;
    } else {
      overflow_flag = true;
    }
  }

  void add_write(const HazardRange& r) noexcept {
    add_range(dirty_writes, write_count, write_bloom, overflow, r, false);
  }

  void add_read(const HazardRange& r) noexcept {
    add_range(dirty_reads, read_count, read_bloom, overflow, r, true);
  }

  [[nodiscard]] bool evaluate_dispatch(std::uint32_t prior_dispatches, bool force_barrier,
                                       bool barrier_all, bool no_barrier,
                                       const HazardRange* reads, std::uint32_t op_read_count,
                                       const HazardRange* writes, std::uint32_t op_write_count,
                                       bool op_overflow) noexcept {
    const bool skip_barrier = !force_barrier && !barrier_all && no_barrier;
    bool need_barrier = false;
    if (prior_dispatches > 0U && !skip_barrier) {
      if (force_barrier || barrier_all || overflow || op_overflow) {
        need_barrier = true;
      } else if (write_count != 0U || read_count != 0U) {
        if (write_count != 0U) {
          for (std::uint32_t r = 0U; !need_barrier && r < op_read_count; ++r) {
            if (overlaps_write(reads[r])) {
              need_barrier = true;
            }
          }
        }
        for (std::uint32_t w = 0U; !need_barrier && w < op_write_count; ++w) {
          if (overlaps_write(writes[w]) || overlaps_read(writes[w])) {
            need_barrier = true;
          }
        }
      }
    }
    if (need_barrier) {
      reset();
    }
    // BARRIER_ALL taints the tracker so the next dispatch or copy in the same
    // command buffer emits an intra-batch barrier covering indirect BDA targets.
    if (op_overflow || barrier_all) {
      overflow = true;
    } else {
      for (std::uint32_t r = 0U; r < op_read_count; ++r) {
        add_read(reads[r]);
      }
      for (std::uint32_t w = 0U; w < op_write_count; ++w) {
        add_write(writes[w]);
      }
    }
    return need_barrier;
  }

  [[nodiscard]] bool evaluate_copy(std::uint32_t prior_ops, bool force_barrier,
                                   std::uint64_t src_handle,
                                   std::uint64_t dst_handle) noexcept {
    const HazardRange src_range{src_handle, 0U, 0U};
    const HazardRange dst_range{dst_handle, 0U, 0U};
    bool need_barrier = false;
    if (prior_ops > 0U) {
      if (force_barrier || overflow || src_handle == 0U || dst_handle == 0U) {
        need_barrier = true;
      } else if (overlaps_write(src_range) || overlaps_write(dst_range) ||
                 overlaps_read(dst_range)) {
        need_barrier = true;
      }
    }
    if (need_barrier) {
      reset();
    }
    add_read(src_range);
    add_write(dst_range);
    return need_barrier;
  }
};

} // namespace metaflux::platform::vulkan_uni
