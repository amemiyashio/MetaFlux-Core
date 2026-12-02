#include "metaflux/runtime/resilient_comm.hpp"

#include <algorithm>

namespace metaflux::runtime {

namespace {

std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
  if (alignment <= 1U) {
    return value;
  }
  const std::size_t rem = value % alignment;
  return (rem == 0U) ? value : (value + (alignment - rem));
}

} // namespace

std::uint32_t TwoPhaseBufferAllocator::allocate(std::size_t bytes, std::size_t alignment,
                                                std::string_view label) {
  if (materialized_ || bytes == 0U) {
    return UINT32_MAX;
  }
  const std::size_t eff_align = std::max<std::size_t>(alignment, 16U);
  const std::size_t off = align_up(cursor_, eff_align);
  const std::uint32_t id = static_cast<std::uint32_t>(allocs_.size());
  allocs_.push_back(Allocation{
      .id = id,
      .offset = off,
      .bytes = bytes,
      .alignment = eff_align,
      .label = std::string(label),
  });
  cursor_ = off + bytes;
  return id;
}

void TwoPhaseBufferAllocator::materialize(std::uint64_t slab_base_va) noexcept {
  slab_base_va_ = slab_base_va;
  materialized_ = (slab_base_va != 0U);
}

std::optional<std::uint64_t> TwoPhaseBufferAllocator::resolve_va(std::uint32_t id) const noexcept {
  if (!materialized_ || id >= allocs_.size()) {
    return std::nullopt;
  }
  return slab_base_va_ + static_cast<std::uint64_t>(allocs_[id].offset);
}

ResilientSymmetricBucket::ResilientSymmetricBucket(std::uint32_t local_rank,
                                                   std::uint64_t local_base_va,
                                                   std::size_t slab_bytes,
                                                   std::uint32_t standby_slots)
    : local_rank_(local_rank),
      local_base_va_(local_base_va),
      slab_bytes_(slab_bytes),
      standby_capacity_(standby_slots) {
  // Local rank is always slot 0 with fixed VA preserved across all reconfigurations.
  slots_.push_back(SymmetricPeerSlot{
      .peer_id = local_rank,
      .remote_va = local_base_va,
      .active = true,
      .standby = false,
      .invalidated = false,
  });
}

bool ResilientSymmetricBucket::register_peer(std::uint32_t peer_id, std::uint64_t remote_va,
                                             bool as_standby) {
  if (remote_va == 0U) {
    return false;
  }
  for (auto& s : slots_) {
    if (s.peer_id == peer_id) {
      if (peer_id == local_rank_) {
        return remote_va == local_base_va_; // Local base VA is immutable!
      }
      s.remote_va = remote_va;
      s.standby = as_standby;
      s.active = !as_standby;
      s.invalidated = false;
      return true;
    }
  }
  if (as_standby && standby_available_count() >= standby_capacity_) {
    return false;
  }
  slots_.push_back(SymmetricPeerSlot{
      .peer_id = peer_id,
      .remote_va = remote_va,
      .active = !as_standby,
      .standby = as_standby,
      .invalidated = false,
  });
  return true;
}

bool ResilientSymmetricBucket::invalidate(std::uint32_t peer_id,
                                          std::uint32_t error_code) noexcept {
  if (peer_id == local_rank_) {
    return false; // Cannot invalidate own local rank
  }
  bool found = false;
  for (auto& s : slots_) {
    if (s.peer_id == peer_id) {
      s.active = false;
      s.standby = false;
      s.invalidated = true;
      s.remote_va = 0U;
      found = true;
      break;
    }
  }
  if (found) {
    host_error_status_.store(error_code != 0U ? error_code : 1U, std::memory_order_release);
  }
  return found;
}

bool ResilientSymmetricBucket::reconfigure(std::span<const std::uint32_t> new_active_peers,
                                           std::vector<std::uint64_t>* out_active_va_table) {
  // Verify every requested active peer is registered and not invalidated, and includes local_rank_.
  bool includes_local = false;
  for (std::uint32_t pid : new_active_peers) {
    if (pid == local_rank_) {
      includes_local = true;
    }
    const auto it = std::find_if(slots_.begin(), slots_.end(),
                                 [pid](const SymmetricPeerSlot& s) { return s.peer_id == pid; });
    if (it == slots_.end() || it->invalidated || it->remote_va == 0U) {
      return false;
    }
  }
  if (!includes_local) {
    return false;
  }

  // Transition slots in-place: local_base_va_ is guaranteed untouched!
  for (auto& s : slots_) {
    if (s.invalidated) {
      continue;
    }
    const bool want_active =
        std::find(new_active_peers.begin(), new_active_peers.end(), s.peer_id) !=
        new_active_peers.end();
    s.active = want_active;
    s.standby = !want_active;
  }

  host_error_status_.store(0U, std::memory_order_release);
  membership_epoch_.fetch_add(1U, std::memory_order_acq_rel);

  if (out_active_va_table != nullptr) {
    out_active_va_table->clear();
    out_active_va_table->reserve(new_active_peers.size());
    for (std::uint32_t pid : new_active_peers) {
      const auto it = std::find_if(slots_.begin(), slots_.end(),
                                   [pid](const SymmetricPeerSlot& s) { return s.peer_id == pid; });
      out_active_va_table->push_back(it->remote_va);
    }
  }
  return true;
}

std::vector<std::uint64_t> ResilientSymmetricBucket::active_va_table() const {
  std::vector<std::uint64_t> table;
  for (const auto& s : slots_) {
    if (s.active && !s.invalidated && s.remote_va != 0U) {
      table.push_back(s.remote_va);
    }
  }
  return table;
}

std::size_t ResilientSymmetricBucket::active_peer_count() const noexcept {
  std::size_t count = 0U;
  for (const auto& s : slots_) {
    if (s.active && !s.invalidated) {
      ++count;
    }
  }
  return count;
}

std::size_t ResilientSymmetricBucket::standby_available_count() const noexcept {
  std::size_t count = 0U;
  for (const auto& s : slots_) {
    if (s.standby && !s.invalidated) {
      ++count;
    }
  }
  return count;
}

} // namespace metaflux::runtime
