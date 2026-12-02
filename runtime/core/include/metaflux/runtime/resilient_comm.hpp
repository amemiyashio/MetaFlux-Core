#ifndef METAFLUX_RUNTIME_RESILIENT_COMM_HPP
#define METAFLUX_RUNTIME_RESILIENT_COMM_HPP

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace metaflux::runtime {

// Two-Phase Slab Allocator (DeepInfer BufferAllocator):
//   Phase 1 (`allocate`): records virtual offsets with exact alignment (zero syscalls/VRAM ops).
//   Phase 2 (`materialize`): binds a single contiguous slab VA/pointer, resolving every handle
//   deterministically with zero fragmentation and zero mid-graph allocator jitter.
class TwoPhaseBufferAllocator {
public:
  struct Allocation {
    std::uint32_t id = 0U;
    std::size_t offset = 0U;
    std::size_t bytes = 0U;
    std::size_t alignment = 256U;
    std::string label;
  };

  [[nodiscard]] std::uint32_t allocate(std::size_t bytes, std::size_t alignment = 256U,
                                       std::string_view label = {});
  void materialize(std::uint64_t slab_base_va) noexcept;

  [[nodiscard]] bool is_materialized() const noexcept { return materialized_; }
  [[nodiscard]] std::size_t total_bytes() const noexcept { return cursor_; }
  [[nodiscard]] std::uint64_t slab_base_va() const noexcept { return slab_base_va_; }
  [[nodiscard]] std::optional<std::uint64_t> resolve_va(std::uint32_t id) const noexcept;
  [[nodiscard]] const std::vector<Allocation>& allocations() const noexcept { return allocs_; }

private:
  std::vector<Allocation> allocs_;
  std::size_t cursor_ = 0U;
  std::uint64_t slab_base_va_ = 0U;
  bool materialized_ = false;
};

struct SymmetricPeerSlot {
  std::uint32_t peer_id = 0U;
  std::uint64_t remote_va = 0U;
  bool active = false;
  bool standby = false;
  bool invalidated = false;
};

// Resilient Standby-Takeover SymmetricMemory Bucket (DeepInfer BucketBuffer):
//   - Pre-allocates both active peer slots and standby takeover slots up front.
//   - Non-collective `invalidate(peer_id)`: surviving ranks mark a failed peer dead locally
//     and raise the host-mapped `error_status` side-channel (aborting any in-flight GPU spin
//     without entering a doomed collective barrier).
//   - Address-preserving `reconfigure(active_peer_ids)`: promotes standby slots & re-packs the
//     active peer VA table while guaranteeing `local_base_va()` NEVER changes (preserving live
//     UniGraph / captured GPU command buffers!).
class ResilientSymmetricBucket {
public:
  ResilientSymmetricBucket(std::uint32_t local_rank, std::uint64_t local_base_va,
                           std::size_t slab_bytes, std::uint32_t standby_slots = 2U);

  [[nodiscard]] bool register_peer(std::uint32_t peer_id, std::uint64_t remote_va,
                                   bool as_standby = false);

  // Non-collective local failure isolation: zero barrier, sets host-mapped error side-channel.
  [[nodiscard]] bool invalidate(std::uint32_t peer_id, std::uint32_t error_code = 1U) noexcept;

  // Address-preserving membership reconfiguration: promotes standbys, keeps local_base_va fixed.
  [[nodiscard]] bool reconfigure(std::span<const std::uint32_t> new_active_peers,
                                 std::vector<std::uint64_t>* out_active_va_table = nullptr);

  [[nodiscard]] std::uint64_t local_base_va() const noexcept { return local_base_va_; }
  [[nodiscard]] std::size_t slab_bytes() const noexcept { return slab_bytes_; }
  [[nodiscard]] std::uint32_t local_rank() const noexcept { return local_rank_; }
  [[nodiscard]] std::uint32_t standby_capacity() const noexcept { return standby_capacity_; }
  [[nodiscard]] std::uint64_t membership_epoch() const noexcept {
    return membership_epoch_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t error_status() const noexcept {
    return host_error_status_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::vector<std::uint64_t> active_va_table() const;
  [[nodiscard]] std::size_t active_peer_count() const noexcept;
  [[nodiscard]] std::size_t standby_available_count() const noexcept;

  // Helper encoding/decoding for bit-packed GPU atomic sync counter: [31:24]=arrivals | [23:0]=tag
  [[nodiscard]] static constexpr std::uint32_t pack_sync_delta(std::uint8_t arrivals,
                                                               std::uint32_t payload24) noexcept {
    return (static_cast<std::uint32_t>(arrivals) << 24U) | (payload24 & 0x00FFFFFFU);
  }
  [[nodiscard]] static constexpr std::uint32_t unpack_sync_arrivals(std::uint32_t word) noexcept {
    return word >> 24U;
  }
  [[nodiscard]] static constexpr std::uint32_t unpack_sync_payload(std::uint32_t word) noexcept {
    return word & 0x00FFFFFFU;
  }

private:
  std::uint32_t local_rank_ = 0U;
  std::uint64_t local_base_va_ = 0U;
  std::size_t slab_bytes_ = 0U;
  std::uint32_t standby_capacity_ = 0U;
  std::atomic<std::uint64_t> membership_epoch_{1U};
  std::atomic<std::uint32_t> host_error_status_{0U};
  std::vector<SymmetricPeerSlot> slots_;
};

} // namespace metaflux::runtime

#endif
