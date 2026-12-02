#ifndef METAFLUX_OPERATORS_STRUCTURED_OUTPUT_HPP
#define METAFLUX_OPERATORS_STRUCTURED_OUTPUT_HPP

#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace metaflux::operators {

// Compiled token-level vocabulary allowlist for one grammar state (packed uint32 bitmask).
struct CompiledGrammarSchema {
  std::string schema_key;
  std::uint32_t vocab_size = 0U;
  std::uint32_t num_states = 1U;
  // state_masks[state * words_per_state + w]: bit (v & 31) == 1 allows token v.
  std::vector<std::uint32_t> state_masks;
  // Optional deterministic transition function: next_state(cur_state, token_id).
  std::function<std::uint32_t(std::uint32_t, std::int32_t)> transition;

  [[nodiscard]] std::uint32_t words_per_state() const noexcept {
    return (vocab_size + 31U) >> 5U;
  }
  [[nodiscard]] std::size_t approx_bytes() const noexcept {
    return schema_key.size() + state_masks.size() * sizeof(std::uint32_t) + sizeof(*this);
  }
};

struct GrammarCacheStats {
  std::size_t current_bytes = 0U;
  std::size_t limit_bytes = 0U;
  std::size_t entries = 0U;
  std::uint64_t hits = 0U;
  std::uint64_t misses = 0U;
  std::uint64_t evictions = 0U;
  std::uint64_t rejected_oversize = 0U;
};

// Bounded LRU Grammar Schema Cache with strict memory ceiling (CVE-2025-32381 guard).
class GrammarSchemaCache {
public:
  explicit GrammarSchemaCache(std::size_t cache_limit_bytes = 64ULL * 1024ULL * 1024ULL) noexcept;

  [[nodiscard]] std::shared_ptr<const CompiledGrammarSchema>
  get_or_compile(std::string_view schema_key,
                 const std::function<std::shared_ptr<const CompiledGrammarSchema>()>& compiler);

  void clear() noexcept;
  [[nodiscard]] GrammarCacheStats stats() const noexcept;

private:
  using LruList = std::list<std::string>;
  struct Entry {
    std::shared_ptr<const CompiledGrammarSchema> schema;
    std::size_t bytes = 0U;
    LruList::iterator lru_it;
  };

  mutable std::mutex mutex_;
  std::size_t limit_bytes_;
  std::size_t current_bytes_ = 0U;
  std::uint64_t hits_ = 0U;
  std::uint64_t misses_ = 0U;
  std::uint64_t evictions_ = 0U;
  std::uint64_t rejected_oversize_ = 0U;
  LruList lru_;
  std::unordered_map<std::string, Entry> map_;
};

// Streaming KMP Trigger Grammar Matcher with bound_token lock & O(1) speculative rollback:
//   - Stays dormant while generating reasoning tokens until `trigger_sequence` (e.g. "</think>")
//     completes across arbitrary token boundaries via a Knuth-Morris-Pratt automaton.
//   - Supports speculative decoding rollback via a fixed-depth snapshot ring buffer.
//   - Writes zero-copy uint32 bitmasks directly into pinned HOST_VISIBLE GPU memory and returns
//     whether the row is active (dormant rows skip bitmask writes & GPU memory reads!).
class KmpTriggerGrammarMatcher {
public:
  struct Snapshot {
    std::uint32_t kmp_pos = 0U;
    std::uint32_t grammar_state = 0U;
    bool triggered = false;
  };

  KmpTriggerGrammarMatcher(std::shared_ptr<const CompiledGrammarSchema> schema,
                           std::string_view trigger_sequence = {},
                           std::size_t rollback_capacity = 64U);

  // Exclusive request binding (`bound_token` lock) preventing concurrent cross-request reuse.
  [[nodiscard]] bool bind_request(std::uint64_t request_token) noexcept;
  void unbind_request(std::uint64_t request_token) noexcept;
  [[nodiscard]] std::uint64_t bound_request() const noexcept { return bound_token_; }

  // Advances KMP trigger (when dormant) or grammar DFA state (when triggered).
  // Records pre-step snapshot into the rollback ring buffer.
  void accept_token(std::int32_t token_id, std::string_view token_piece);

  // Rolls back the last `count` speculative tokens in O(1). Returns false if count > history.
  [[nodiscard]] bool rollback(std::size_t count) noexcept;

  [[nodiscard]] bool is_triggered() const noexcept { return state_.triggered; }
  [[nodiscard]] std::uint32_t grammar_state() const noexcept { return state_.grammar_state; }
  [[nodiscard]] std::size_t rollback_depth() const noexcept { return history_size_; }

  // Writes bitmask for the current state into `dst_words` (zero-copy pinned GPU buffer) ONLY if
  // grammar enforcement is active. Returns true when active (caller sets row_mask[b] = 1),
  // false when dormant (caller sets row_mask[b] = 0 without zeroing dst_words!).
  [[nodiscard]] bool fill_bitmask(std::span<std::uint32_t> dst_words) const noexcept;

private:
  void build_kmp_lps();

  std::shared_ptr<const CompiledGrammarSchema> schema_;
  std::string trigger_;
  std::vector<std::uint32_t> lps_;
  Snapshot state_{};
  std::vector<Snapshot> ring_;
  std::size_t ring_head_ = 0U;
  std::size_t history_size_ = 0U;
  std::uint64_t bound_token_ = 0U;
};

} // namespace metaflux::operators

#endif
