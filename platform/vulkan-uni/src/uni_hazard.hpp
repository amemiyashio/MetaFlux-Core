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

struct HazardSpan {
  std::uint64_t offset = 0U;
  std::uint64_t size = 0U; // 0 == full buffer
};

struct HazardTracker {
  static constexpr std::uint32_t kBloomThreshold = 16U;
  static constexpr std::size_t kBloomWords = 8U; // 512-bit monotonic bloom (lazy when count > 16)

  // Hot control fields and compact SoA handle arrays (8 handles/cache line) sit first.
  // Subrange spans and bloom words sit cold at the tail so full-buffer dispatches with
  // <= 16 tracked handles never touch spans or bloom cache lines.
  std::uint32_t write_count = 0U;
  std::uint32_t read_count = 0U;
  bool overflow = false;
  bool write_has_subrange = false;
  bool read_has_subrange = false;
  std::array<std::uint64_t, kMaxTrackedHazardHandles> write_handles{};
  std::array<std::uint64_t, kMaxTrackedHazardHandles> read_handles{};
  std::array<HazardSpan, kMaxTrackedHazardHandles> write_spans{};
  std::array<HazardSpan, kMaxTrackedHazardHandles> read_spans{};
  std::array<std::uint64_t, kBloomWords> write_bloom{};
  std::array<std::uint64_t, kBloomWords> read_bloom{};

  [[nodiscard]] static constexpr std::uint64_t mix_handle(std::uint64_t h) noexcept {
    return h * UINT64_C(0x9e3779b97f4a7c15);
  }

  template <typename RangeT>
  [[nodiscard]] static constexpr bool span_overlaps(const HazardSpan& a,
                                                    const RangeT& b) noexcept {
    if (a.size == 0U || b.size == 0U) {
      return true;
    }
    const std::uint64_t a_end =
        (UINT64_MAX - a.offset < a.size) ? UINT64_MAX : (a.offset + a.size);
    const std::uint64_t b_end =
        (UINT64_MAX - b.offset < b.size) ? UINT64_MAX : (b.offset + b.size);
    return a.offset < b_end && b.offset < a_end;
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
                              const std::array<std::uint64_t, kMaxTrackedHazardHandles>& handles,
                              std::uint64_t extra_handle) noexcept {
    bloom = {};
    for (std::uint32_t i = 0U; i < kBloomThreshold; ++i) {
      bloom_insert(bloom, handles[i]);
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
    write_has_subrange = false;
    read_has_subrange = false;
  }

  template <typename RangeT>
  [[nodiscard]] bool overlaps_write(const RangeT& r) const noexcept {
    const std::uint32_t n = write_count;
    if (n == 0U) {
      return false;
    }
    const std::uint64_t h = r.handle;
    if (n > kBloomThreshold && !bloom_may_contain(write_bloom, h)) {
      return false;
    }
    if (!write_has_subrange || r.size == 0U) {
      for (std::uint32_t i = 0U; i < n; ++i) {
        if (write_handles[i] == h) {
          return true;
        }
      }
      return false;
    }
    for (std::uint32_t i = 0U; i < n; ++i) {
      if (write_handles[i] == h && span_overlaps(write_spans[i], r)) {
        return true;
      }
    }
    return false;
  }

  template <typename RangeT>
  [[nodiscard]] bool overlaps_read(const RangeT& r) const noexcept {
    const std::uint32_t n = read_count;
    if (n == 0U) {
      return false;
    }
    const std::uint64_t h = r.handle;
    if (n > kBloomThreshold && !bloom_may_contain(read_bloom, h)) {
      return false;
    }
    if (!read_has_subrange || r.size == 0U) {
      for (std::uint32_t i = 0U; i < n; ++i) {
        if (read_handles[i] == h) {
          return true;
        }
      }
      return false;
    }
    for (std::uint32_t i = 0U; i < n; ++i) {
      if (read_handles[i] == h && span_overlaps(read_spans[i], r)) {
        return true;
      }
    }
    return false;
  }

  template <typename RangeT>
  [[gnu::noinline]] static void add_range_slow(
      std::array<std::uint64_t, kMaxTrackedHazardHandles>& handles,
      std::array<HazardSpan, kMaxTrackedHazardHandles>& spans, std::uint32_t& count,
      bool& has_subrange, std::array<std::uint64_t, kBloomWords>& bloom, bool& overflow_flag,
      const RangeT& r, bool coalesce_same_handle) noexcept {
    const std::uint64_t h = r.handle;
    if (__builtin_expect(h == 0U, 0)) {
      overflow_flag = true;
      return;
    }
    const std::uint32_t n = count;
    const bool use_bloom = (n > kBloomThreshold);
    if (!use_bloom || bloom_may_contain(bloom, h)) {
      if (!has_subrange) {
        for (std::uint32_t i = 0U; i < n; ++i) {
          if (handles[i] == h) {
            return;
          }
        }
      } else {
        for (std::uint32_t i = 0U; i < n; ++i) {
          if (handles[i] != h) {
            continue;
          }
          auto& e = spans[i];
          if (e.size == 0U || (e.offset == r.offset && e.size == r.size)) {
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
            e.offset = r.offset;
            e.size = r.size;
            return;
          }
          // Exact set union for touching or overlapping spans (zero gaps, zero false hazards).
          if (e.offset <= r_end && r.offset <= e_end) {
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
    }
    if (n < kMaxTrackedHazardHandles) {
      if (n == kBloomThreshold) {
        bloom_init_from(bloom, handles, h);
      } else if (use_bloom) {
        bloom_insert(bloom, h);
      }
      handles[n] = h;
      if (r.size != 0U) {
        if (!has_subrange) {
          for (std::uint32_t i = 0U; i < n; ++i) {
            spans[i] = HazardSpan{0U, 0U};
          }
          has_subrange = true;
        }
        spans[n] = HazardSpan{r.offset, r.size};
      } else if (has_subrange) {
        spans[n] = HazardSpan{0U, 0U};
      }
      count = n + 1U;
    } else {
      overflow_flag = true;
    }
  }

  template <typename RangeT>
  [[gnu::always_inline]] static void add_range(
      std::array<std::uint64_t, kMaxTrackedHazardHandles>& handles,
      std::array<HazardSpan, kMaxTrackedHazardHandles>& spans, std::uint32_t& count,
      bool& has_subrange, std::array<std::uint64_t, kBloomWords>& bloom, bool& overflow_flag,
      const RangeT& r, bool coalesce_same_handle) noexcept {
    const std::uint64_t h = r.handle;
    const std::uint32_t n = count;
    if (__builtin_expect(h != 0U && n < kBloomThreshold, 1)) {
      if (!has_subrange) {
        for (std::uint32_t i = 0U; i < n; ++i) {
          if (handles[i] == h) {
            return;
          }
        }
        if (__builtin_expect(r.size == 0U, 1)) {
          handles[n] = h;
          count = n + 1U;
          return;
        }
      } else {
        for (std::uint32_t i = 0U; i < n; ++i) {
          if (handles[i] == h) {
            auto& e = spans[i];
            if (e.size == 0U || (e.offset == r.offset && e.size == r.size)) {
              return;
            }
            if (!coalesce_same_handle && r.size != 0U) {
              if (e.offset <= r.offset) {
                const std::uint64_t delta = r.offset - e.offset;
                if (delta == e.size && e.size <= UINT64_MAX - r.size) {
                  e.size += r.size;
                  return;
                }
                if (delta > e.size) {
                  continue;
                }
              } else {
                const std::uint64_t delta = e.offset - r.offset;
                if (delta == r.size && e.size <= UINT64_MAX - r.size) {
                  e.offset = r.offset;
                  e.size += r.size;
                  return;
                }
                if (delta > r.size) {
                  continue;
                }
              }
            }
            add_range_slow(handles, spans, count, has_subrange, bloom, overflow_flag, r,
                           coalesce_same_handle);
            return;
          }
        }
        handles[n] = h;
        spans[n] = HazardSpan{r.offset, r.size};
        count = n + 1U;
        return;
      }
    }
    add_range_slow(handles, spans, count, has_subrange, bloom, overflow_flag, r,
                   coalesce_same_handle);
  }

  template <typename RangeT>
  [[gnu::always_inline]] void add_write(const RangeT& r) noexcept {
    add_range(write_handles, write_spans, write_count, write_has_subrange, write_bloom, overflow, r,
              false);
  }

  template <typename RangeT>
  [[gnu::always_inline]] void add_read(const RangeT& r) noexcept {
    add_range(read_handles, read_spans, read_count, read_has_subrange, read_bloom, overflow, r,
              true);
  }

  template <typename RangeT>
  [[gnu::always_inline]] [[nodiscard]] bool evaluate_dispatch(
      std::uint32_t prior_dispatches, bool force_barrier, bool barrier_all, bool no_barrier,
      const RangeT* reads, std::uint32_t op_read_count, const RangeT* writes,
      std::uint32_t op_write_count, bool op_overflow) noexcept {
    const bool skip_barrier = !force_barrier && !barrier_all && no_barrier;
    bool need_barrier = false;
    if (prior_dispatches > 0U && !skip_barrier) {
      if (force_barrier || barrier_all || overflow || op_overflow) {
        need_barrier = true;
      } else if (write_count != 0U || read_count != 0U) {
        // Check writes first (typically 1 output vs 4..10 inputs) for fast WAW/WAR hit.
        for (std::uint32_t w = 0U; !need_barrier && w < op_write_count; ++w) {
          if (overlaps_write(writes[w]) || overlaps_read(writes[w])) {
            need_barrier = true;
          }
        }
        if (!need_barrier && write_count != 0U) {
          for (std::uint32_t r = 0U; r < op_read_count; ++r) {
            if (overlaps_write(reads[r])) {
              need_barrier = true;
              break;
            }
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
