#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace metaflux::platform::vulkan_uni {

struct WaitProfile {
  std::uint64_t key = 0U;
  std::uint32_t streak = 0U;
  std::uint32_t oversleeps = 0U;
  std::uint64_t ema_ns = 0U;
  std::uint64_t last_use = 0U;
};

static_assert(sizeof(WaitProfile) == 32U);

struct WaitProfileTracker {
  static constexpr std::size_t kSlots = 16U;

  std::uint32_t dispatches_since_sync = 0U;
  std::uint64_t dispatch_sig_since_sync = 0U;
  bool had_copy_since_sync = false;
  bool had_graph_since_sync = false;
  std::uint64_t tick = 0U;
  std::array<WaitProfile, kSlots> slots{};

  static constexpr std::uint64_t fold_sig(std::uint64_t sig, std::uint64_t tag, std::uint32_t a,
                                          std::uint32_t b, std::uint32_t c) noexcept {
    // Mix handle bits and grid dimensions with distinct odd multipliers so aligned
    // Vulkan handles and small grids avalanche without ordering collisions.
    const std::uint64_t v =
        tag ^ (static_cast<std::uint64_t>(a) * UINT64_C(0xD6E8FEB86659FD93)) ^
        (static_cast<std::uint64_t>(b) * UINT64_C(0xA0761D6478BD642F)) ^
        (static_cast<std::uint64_t>(c) * UINT64_C(0xE7037ED1A0B428DB));
    std::uint64_t h = (sig ^ v) * UINT64_C(0x9E3779B97F4A7C15);
    h ^= (h >> 31U);
    return h;
  }

  constexpr void record_dispatch(std::uint64_t pipeline_bits, std::uint32_t gx, std::uint32_t gy,
                                 std::uint32_t gz) noexcept {
    ++dispatches_since_sync;
    dispatch_sig_since_sync = fold_sig(dispatch_sig_since_sync, pipeline_bits, gx, gy, gz);
  }

  constexpr void record_copy() noexcept { had_copy_since_sync = true; }

  constexpr void record_graph(std::uint64_t graph_cmd_bits, std::uint32_t dispatch_count) noexcept {
    dispatches_since_sync += dispatch_count;
    had_graph_since_sync = true;
    dispatch_sig_since_sync =
        fold_sig(dispatch_sig_since_sync, graph_cmd_bits, dispatch_count, 0U, 1U);
  }

  [[nodiscard]] constexpr std::uint64_t consume_batch_key() noexcept {
    const std::uint64_t count_field = std::min<std::uint64_t>(dispatches_since_sync, 0xFFFFULL);
    const std::uint64_t flags =
        (had_graph_since_sync ? 2ULL : 0ULL) | (had_copy_since_sync ? 1ULL : 0ULL);
    // Bit 0 = copy flag, bit 1 = graph flag (checked directly by adaptive presleep).
    // Bits 2..17 = clamped dispatch count; bits 18..63 = rolling dispatch/graph signature.
    const std::uint64_t key = (dispatch_sig_since_sync << 18U) | (count_field << 2U) | flags;
    dispatches_since_sync = 0U;
    dispatch_sig_since_sync = 0U;
    had_copy_since_sync = false;
    had_graph_since_sync = false;
    return key;
  }

  [[nodiscard]] constexpr WaitProfile& lookup_or_insert(std::uint64_t batch_key) noexcept {
    const std::uint64_t cur_tick = ++tick;
    std::size_t victim = 0U;
    std::uint64_t oldest = UINT64_MAX;
    for (std::size_t i = 0U; i < kSlots; ++i) {
      if (slots[i].key == batch_key) {
        slots[i].last_use = cur_tick;
        return slots[i];
      }
      if (slots[i].key == 0U && oldest != 0U) {
        victim = i;
        oldest = 0U;
      } else if (slots[i].last_use < oldest) {
        victim = i;
        oldest = slots[i].last_use;
      }
    }
    WaitProfile& prof = slots[victim];
    prof.key = batch_key;
    prof.streak = 0U;
    prof.oversleeps = 0U;
    prof.ema_ns = 0U;
    prof.last_use = cur_tick;
    return prof;
  }
};

} // namespace metaflux::platform::vulkan_uni
