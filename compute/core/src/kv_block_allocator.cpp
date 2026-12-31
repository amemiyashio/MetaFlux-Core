#include "metaflux/compute/core/kv_block_allocator.hpp"

#include <algorithm>
#include <bit>

namespace metaflux::operators {

BuddyBlockAllocator::BuddyBlockAllocator(std::uint32_t total_blocks, std::uint32_t block_size)
    : total_blocks_(total_blocks),
      block_size_(std::max<std::uint32_t>(1U, block_size)),
      free_order_(total_blocks, kNotFreeHead),
      meta_(total_blocks) {
  if (total_blocks_ == 0U) {
    max_order_ = 0U;
    free_lists_.resize(1U);
    return;
  }
  max_order_ = static_cast<std::uint32_t>(std::bit_width(total_blocks_) - 1U);
  free_lists_.resize(static_cast<std::size_t>(max_order_) + 1U);
  add_free_range(0U, total_blocks_);
}

void BuddyBlockAllocator::add_free_range(std::uint32_t begin, std::uint32_t count) {
  std::uint32_t cur = begin;
  std::uint32_t rem = count;
  while (rem > 0U) {
    std::uint32_t order = 0U;
    while (order < max_order_) {
      const std::uint32_t next_sz = UINT32_C(1) << (order + 1U);
      if (next_sz > rem || (cur & (next_sz - 1U)) != 0U) {
        break;
      }
      ++order;
    }
    const std::uint32_t sz = UINT32_C(1) << order;
    insert_free_block(cur, order);
    free_blocks_ += sz;
    cur += sz;
    rem -= sz;
  }
}

void BuddyBlockAllocator::insert_free_block(std::uint32_t base, std::uint32_t order) {
  free_order_[base] = static_cast<std::uint8_t>(order);
  auto& vec = free_lists_[order];
  const auto it = std::lower_bound(vec.begin(), vec.end(), base);
  vec.insert(it, base);
}

void BuddyBlockAllocator::remove_free_block(std::uint32_t base, std::uint32_t order) {
  free_order_[base] = kNotFreeHead;
  auto& vec = free_lists_[order];
  const auto it = std::lower_bound(vec.begin(), vec.end(), base);
  if (it != vec.end() && *it == base) {
    vec.erase(it);
  }
}

bool BuddyBlockAllocator::try_take_specific_block(std::uint32_t block_id) {
  if (block_id >= total_blocks_) {
    return false;
  }
  // Find the enclosing free buddy interval containing block_id (O(log N) orders).
  std::uint32_t found_order = UINT32_MAX;
  std::uint32_t found_base = 0U;
  for (std::uint32_t ord = 0U; ord <= max_order_; ++ord) {
    const std::uint32_t base = block_id & ~((UINT32_C(1) << ord) - 1U);
    if (free_order_[base] == static_cast<std::uint8_t>(ord)) {
      found_order = ord;
      found_base = base;
      break;
    }
  }
  if (found_order == UINT32_MAX) {
    return false;
  }
  remove_free_block(found_base, found_order);
  std::uint32_t cur_base = found_base;
  std::uint32_t cur_ord = found_order;
  while (cur_ord > 0U) {
    --cur_ord;
    const std::uint32_t half = UINT32_C(1) << cur_ord;
    if (block_id >= cur_base + half) {
      insert_free_block(cur_base, cur_ord);
      cur_base += half;
    } else {
      insert_free_block(cur_base + half, cur_ord);
    }
  }
  --free_blocks_;
  ++allocated_blocks_;
  meta_[block_id].ref_count = 1U;
  return true;
}

bool BuddyBlockAllocator::try_allocate_order(std::uint32_t order, std::uint32_t& out_base) {
  if (order > max_order_) {
    return false;
  }
  std::uint32_t found = order;
  while (found <= max_order_ && free_lists_[found].empty()) {
    ++found;
  }
  if (found > max_order_) {
    return false;
  }
  const std::uint32_t base = free_lists_[found].front();
  remove_free_block(base, found);
  while (found > order) {
    --found;
    const std::uint32_t buddy = base + (UINT32_C(1) << found);
    insert_free_block(buddy, found);
  }
  out_base = base;
  return true;
}

void BuddyBlockAllocator::return_block_to_buddy(std::uint32_t block_id) {
  std::uint32_t cur = block_id;
  std::uint32_t ord = 0U;
  while (ord < max_order_) {
    const std::uint32_t sz = UINT32_C(1) << ord;
    const std::uint32_t buddy = cur ^ sz;
    if (buddy >= total_blocks_ || buddy + sz > total_blocks_) {
      break;
    }
    if (free_order_[buddy] != static_cast<std::uint8_t>(ord)) {
      break;
    }
    remove_free_block(buddy, ord);
    cur = std::min(cur, buddy);
    ++ord;
  }
  insert_free_block(cur, ord);
  ++free_blocks_;
}

void BuddyBlockAllocator::unbind_prefix(std::uint32_t block_id) {
  auto& m = meta_[block_id];
  if (m.in_evict_lru) {
    prefix_lru_.erase(m.lru_it);
    m.in_evict_lru = false;
  }
  if (m.has_prefix) {
    const auto it = prefix_to_block_.find(m.prefix_hash);
    if (it != prefix_to_block_.end() && it->second == block_id) {
      prefix_to_block_.erase(it);
    }
    m.has_prefix = false;
    m.prefix_hash = 0ULL;
  }
}

bool BuddyBlockAllocator::evict_one_prefix() {
  if (prefix_lru_.empty()) {
    return false;
  }
  const std::uint32_t victim = prefix_lru_.front();
  unbind_prefix(victim);
  return_block_to_buddy(victim);
  ++prefix_evictions_;
  return true;
}

std::optional<std::uint32_t>
BuddyBlockAllocator::allocate_next(std::optional<std::uint32_t> last_block) {
  if (last_block.has_value() && *last_block + 1U < total_blocks_) {
    const std::uint32_t preferred = *last_block + 1U;
    if (try_take_specific_block(preferred)) {
      ++contiguous_alloc_hits_;
      return preferred;
    }
  }
  std::uint32_t base = 0U;
  while (!try_allocate_order(0U, base)) {
    if (!evict_one_prefix()) {
      return std::nullopt;
    }
  }
  --free_blocks_;
  ++allocated_blocks_;
  meta_[base].ref_count = 1U;
  return base;
}

std::vector<std::uint32_t> BuddyBlockAllocator::allocate_contiguous(std::uint32_t count) {
  if (count == 0U || count > total_blocks_) {
    return {};
  }
  const std::uint32_t need_order =
      count <= 1U ? 0U : static_cast<std::uint32_t>(std::bit_width(count - 1U));
  std::uint32_t base = 0U;
  while (!try_allocate_order(need_order, base)) {
    if (!evict_one_prefix()) {
      return {};
    }
  }
  const std::uint32_t chunk_sz = UINT32_C(1) << need_order;
  free_blocks_ -= chunk_sz;
  allocated_blocks_ += count;

  // Return unused tail blocks in [base + count, base + chunk_sz) back to the buddy pool.
  for (std::uint32_t b = base + count; b < base + chunk_sz; ++b) {
    return_block_to_buddy(b);
  }

  std::vector<std::uint32_t> out;
  out.reserve(count);
  for (std::uint32_t i = 0U; i < count; ++i) {
    meta_[base + i].ref_count = 1U;
    out.push_back(base + i);
  }
  return out;
}

bool BuddyBlockAllocator::retain(std::uint32_t block_id) noexcept {
  if (block_id >= total_blocks_ || meta_[block_id].ref_count == 0U) {
    return false;
  }
  ++meta_[block_id].ref_count;
  return true;
}

std::uint32_t BuddyBlockAllocator::ref_count(std::uint32_t block_id) const noexcept {
  if (block_id >= total_blocks_) {
    return 0U;
  }
  return meta_[block_id].ref_count;
}

bool BuddyBlockAllocator::register_prefix(std::uint64_t prefix_hash, std::uint32_t block_id) {
  if (block_id >= total_blocks_ || meta_[block_id].ref_count == 0U) {
    return false;
  }
  if (auto it = prefix_to_block_.find(prefix_hash); it != prefix_to_block_.end()) {
    return it->second == block_id;
  }
  unbind_prefix(block_id);
  meta_[block_id].has_prefix = true;
  meta_[block_id].prefix_hash = prefix_hash;
  prefix_to_block_.emplace(prefix_hash, block_id);
  return true;
}

std::optional<std::uint32_t> BuddyBlockAllocator::acquire_prefix(std::uint64_t prefix_hash) {
  const auto it = prefix_to_block_.find(prefix_hash);
  if (it == prefix_to_block_.end()) {
    return std::nullopt;
  }
  const std::uint32_t block_id = it->second;
  auto& m = meta_[block_id];
  if (m.in_evict_lru) {
    prefix_lru_.erase(m.lru_it);
    m.in_evict_lru = false;
    ++allocated_blocks_;
  }
  ++m.ref_count;
  ++prefix_cache_hits_;
  return block_id;
}

void BuddyBlockAllocator::release(std::uint32_t block_id, bool keep_cached_prefix) {
  if (block_id >= total_blocks_ || meta_[block_id].ref_count == 0U) {
    return;
  }
  auto& m = meta_[block_id];
  --m.ref_count;
  if (m.ref_count > 0U) {
    return;
  }
  --allocated_blocks_;
  if (keep_cached_prefix && m.has_prefix) {
    prefix_lru_.push_back(block_id);
    m.lru_it = std::prev(prefix_lru_.end());
    m.in_evict_lru = true;
    return;
  }
  unbind_prefix(block_id);
  return_block_to_buddy(block_id);
}

void BuddyBlockAllocator::release_batch(std::span<const std::uint32_t> block_ids,
                                        bool keep_cached_prefix) {
  for (const std::uint32_t id : block_ids) {
    release(id, keep_cached_prefix);
  }
}

std::uint32_t BuddyBlockAllocator::evict_cached_prefixes(std::uint32_t max_blocks) {
  std::uint32_t evicted = 0U;
  while (evicted < max_blocks && evict_one_prefix()) {
    ++evicted;
  }
  return evicted;
}

BuddyBlockStats BuddyBlockAllocator::stats() const noexcept {
  BuddyBlockStats s{};
  s.total_blocks = total_blocks_;
  s.allocated_blocks = allocated_blocks_;
  s.free_blocks = free_blocks_;
  s.cached_prefix_blocks = static_cast<std::uint32_t>(prefix_lru_.size());
  s.contiguous_alloc_hits = contiguous_alloc_hits_;
  s.prefix_cache_hits = prefix_cache_hits_;
  s.prefix_evictions = prefix_evictions_;
  for (std::uint32_t ord = max_order_; ord <= max_order_; --ord) {
    if (!free_lists_[ord].empty()) {
      s.largest_free_order = ord;
      break;
    }
    if (ord == 0U) {
      break;
    }
  }
  return s;
}

StateKvSlotAllocator::StateKvSlotAllocator(std::uint32_t max_slots) : slots_(max_slots) {
  free_stack_.reserve(max_slots);
  for (std::uint32_t i = max_slots; i > 0U; --i) {
    slots_[i - 1U].slot_id = i - 1U;
    free_stack_.push_back(i - 1U);
  }
}

std::optional<std::uint32_t> StateKvSlotAllocator::allocate_slot(std::uint64_t sequence_id,
                                                                 std::uint32_t window_capacity) {
  if (free_stack_.empty() || window_capacity == 0U) {
    return std::nullopt;
  }
  const std::uint32_t id = free_stack_.back();
  free_stack_.pop_back();
  auto& s = slots_[id];
  s.slot_id = id;
  s.sequence_id = sequence_id;
  s.window_capacity = window_capacity;
  s.valid_tokens = 0U;
  s.ring_write_pos = 0U;
  s.total_tokens_seen = 0ULL;
  s.active = true;
  ++active_count_;
  return id;
}

bool StateKvSlotAllocator::advance_tokens(std::uint32_t slot_id,
                                          std::uint32_t token_count) noexcept {
  if (slot_id >= slots_.size() || !slots_[slot_id].active) {
    return false;
  }
  auto& s = slots_[slot_id];
  s.total_tokens_seen += token_count;
  s.valid_tokens = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(s.window_capacity, s.total_tokens_seen));
  s.ring_write_pos = static_cast<std::uint32_t>(s.total_tokens_seen % s.window_capacity);
  return true;
}

void StateKvSlotAllocator::free_slot(std::uint32_t slot_id) noexcept {
  if (slot_id >= slots_.size() || !slots_[slot_id].active) {
    return;
  }
  slots_[slot_id].active = false;
  slots_[slot_id].valid_tokens = 0U;
  slots_[slot_id].ring_write_pos = 0U;
  slots_[slot_id].total_tokens_seen = 0ULL;
  free_stack_.push_back(slot_id);
  --active_count_;
}

const StateKvSlot* StateKvSlotAllocator::inspect(std::uint32_t slot_id) const noexcept {
  if (slot_id >= slots_.size() || !slots_[slot_id].active) {
    return nullptr;
  }
  return &slots_[slot_id];
}

} // namespace metaflux::operators
