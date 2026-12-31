#pragma once

#include <cstdint>
#include <list>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace metaflux::operators {

struct BuddyBlockStats {
  std::uint32_t total_blocks = 0U;
  std::uint32_t allocated_blocks = 0U;
  std::uint32_t free_blocks = 0U;
  std::uint32_t cached_prefix_blocks = 0U;
  std::uint32_t largest_free_order = 0U;
  std::uint64_t contiguous_alloc_hits = 0U;
  std::uint64_t prefix_cache_hits = 0U;
  std::uint64_t prefix_evictions = 0U;
};

/* Binary buddy physical KV block allocator with:
 *  - Contiguous-preference `allocate_next(last_block)` preferring `last_block + 1`
 *    so sequential decode pages stay physically adjacent in VRAM.
 *  - O(log N) buddy coalescing on `free` / `free_batch`.
 *  - Prefix-hash Copy-on-Write (COW) refcounting with automatic LRU prefix cache eviction. */
class BuddyBlockAllocator final {
public:
  static constexpr std::uint32_t kInvalidBlock = UINT32_MAX;

  explicit BuddyBlockAllocator(std::uint32_t total_blocks, std::uint32_t block_size = 16U);

  [[nodiscard]] std::uint32_t total_blocks() const noexcept { return total_blocks_; }
  [[nodiscard]] std::uint32_t block_size() const noexcept { return block_size_; }

  /* Allocates a single physical KV block, preferring `last_block + 1` when free. */
  [[nodiscard]] std::optional<std::uint32_t>
  allocate_next(std::optional<std::uint32_t> last_block = std::nullopt);

  /* Allocates `count` physically contiguous KV blocks (returns empty vector if unavailable). */
  [[nodiscard]] std::vector<std::uint32_t> allocate_contiguous(std::uint32_t count);

  /* COW reference counting & prefix cache. */
  [[nodiscard]] bool retain(std::uint32_t block_id) noexcept;
  [[nodiscard]] std::uint32_t ref_count(std::uint32_t block_id) const noexcept;
  [[nodiscard]] bool is_shared(std::uint32_t block_id) const noexcept {
    return ref_count(block_id) > 1U;
  }

  /* Associates an allocated block with a rolling prefix hash for zero-copy sharing. */
  [[nodiscard]] bool register_prefix(std::uint64_t prefix_hash, std::uint32_t block_id);

  /* Looks up a cached/live prefix block and increments its refcount on hit. */
  [[nodiscard]] std::optional<std::uint32_t> acquire_prefix(std::uint64_t prefix_hash);

  /* Decrements refcount. When refcount drops to 0:
   *  - If `keep_cached_prefix` is true and the block has a prefix hash, it moves to the
   *    evictable LRU prefix cache (instant zero-copy reuse on future requests).
   *  - Otherwise it returns immediately to the buddy free lists with O(log N) coalescing. */
  void release(std::uint32_t block_id, bool keep_cached_prefix = false);
  void release_batch(std::span<const std::uint32_t> block_ids, bool keep_cached_prefix = false);

  /* Forces eviction of up to `max_blocks` unreferenced cached prefix blocks back to buddy pool. */
  std::uint32_t evict_cached_prefixes(std::uint32_t max_blocks);

  [[nodiscard]] BuddyBlockStats stats() const noexcept;

private:
  struct BlockMeta {
    std::uint32_t ref_count = 0U;
    bool has_prefix = false;
    bool in_evict_lru = false;
    std::uint64_t prefix_hash = 0ULL;
    std::list<std::uint32_t>::iterator lru_it{};
  };

  void add_free_range(std::uint32_t begin, std::uint32_t count);
  void insert_free_block(std::uint32_t base, std::uint32_t order);
  void remove_free_block(std::uint32_t base, std::uint32_t order);
  [[nodiscard]] bool try_take_specific_block(std::uint32_t block_id);
  [[nodiscard]] bool try_allocate_order(std::uint32_t order, std::uint32_t& out_base);
  void return_block_to_buddy(std::uint32_t block_id);
  void unbind_prefix(std::uint32_t block_id);
  bool evict_one_prefix();

  std::uint32_t total_blocks_ = 0U;
  std::uint32_t block_size_ = 16U;
  std::uint32_t max_order_ = 0U;
  std::uint32_t allocated_blocks_ = 0U;
  std::uint32_t free_blocks_ = 0U;
  std::uint64_t contiguous_alloc_hits_ = 0U;
  std::uint64_t prefix_cache_hits_ = 0U;
  std::uint64_t prefix_evictions_ = 0U;

  // Per-block ownership/state:
  // free_order_[base] == order when `base` is the head of a free buddy block of size (1<<order),
  // otherwise kNotFreeHead.
  static constexpr std::uint8_t kNotFreeHead = UINT8_MAX;
  std::vector<std::uint8_t> free_order_;
  std::vector<std::vector<std::uint32_t>> free_lists_;
  std::vector<BlockMeta> meta_;

  std::unordered_map<std::uint64_t, std::uint32_t> prefix_to_block_;
  std::list<std::uint32_t> prefix_lru_; // front = LRU (evict first), back = MRU
};

struct StateKvSlot {
  std::uint32_t slot_id = UINT32_MAX;
  std::uint64_t sequence_id = 0ULL;
  std::uint32_t window_capacity = 0U;
  std::uint32_t valid_tokens = 0U;
  std::uint32_t ring_write_pos = 0U;
  std::uint64_t total_tokens_seen = 0ULL;
  bool active = false;
};

/* Dedicated fixed-slot pool for hybrid Sliding-Window Attention (SWA) and SSM/recurrent
 * layer states, decoupled from the variable-length paged KV BuddyBlockAllocator. */
class StateKvSlotAllocator final {
public:
  explicit StateKvSlotAllocator(std::uint32_t max_slots);

  [[nodiscard]] std::optional<std::uint32_t> allocate_slot(std::uint64_t sequence_id,
                                                           std::uint32_t window_capacity);
  [[nodiscard]] bool advance_tokens(std::uint32_t slot_id, std::uint32_t token_count) noexcept;
  void free_slot(std::uint32_t slot_id) noexcept;
  [[nodiscard]] const StateKvSlot* inspect(std::uint32_t slot_id) const noexcept;
  [[nodiscard]] std::uint32_t active_slots() const noexcept { return active_count_; }
  [[nodiscard]] std::uint32_t capacity() const noexcept {
    return static_cast<std::uint32_t>(slots_.size());
  }

private:
  std::vector<StateKvSlot> slots_;
  std::vector<std::uint32_t> free_stack_;
  std::uint32_t active_count_ = 0U;
};

} // namespace metaflux::operators
