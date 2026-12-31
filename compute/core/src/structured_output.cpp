#include "metaflux/compute/core/structured_output.hpp"

#include <algorithm>
#include <cstring>

namespace metaflux::operators {

GrammarSchemaCache::GrammarSchemaCache(std::size_t cache_limit_bytes) noexcept
    : limit_bytes_(cache_limit_bytes) {}

std::shared_ptr<const CompiledGrammarSchema> GrammarSchemaCache::get_or_compile(
    std::string_view schema_key,
    const std::function<std::shared_ptr<const CompiledGrammarSchema>()>& compiler) {
  {
    std::scoped_lock lock(mutex_);
    if (const auto it = map_.find(std::string(schema_key)); it != map_.end()) {
      ++hits_;
      lru_.splice(lru_.begin(), lru_, it->second.lru_it);
      return it->second.schema;
    }
    ++misses_;
  }

  if (!compiler) {
    return nullptr;
  }
  auto compiled = compiler();
  if (!compiled) {
    return nullptr;
  }
  const std::size_t sz = compiled->approx_bytes();

  std::scoped_lock lock(mutex_);
  if (limit_bytes_ > 0U && sz > limit_bytes_) {
    ++rejected_oversize_;
    return nullptr;
  }
  const std::string key_str(schema_key);
  if (const auto existing = map_.find(key_str); existing != map_.end()) {
    lru_.splice(lru_.begin(), lru_, existing->second.lru_it);
    return existing->second.schema;
  }

  while (limit_bytes_ > 0U && !lru_.empty() && current_bytes_ + sz > limit_bytes_) {
    const std::string& victim = lru_.back();
    if (const auto vit = map_.find(victim); vit != map_.end()) {
      current_bytes_ -= vit->second.bytes;
      map_.erase(vit);
      ++evictions_;
    }
    lru_.pop_back();
  }

  lru_.push_front(key_str);
  map_.emplace(key_str, Entry{.schema = compiled, .bytes = sz, .lru_it = lru_.begin()});
  current_bytes_ += sz;
  return compiled;
}

void GrammarSchemaCache::clear() noexcept {
  std::scoped_lock lock(mutex_);
  map_.clear();
  lru_.clear();
  current_bytes_ = 0U;
}

GrammarCacheStats GrammarSchemaCache::stats() const noexcept {
  std::scoped_lock lock(mutex_);
  return GrammarCacheStats{
      .current_bytes = current_bytes_,
      .limit_bytes = limit_bytes_,
      .entries = map_.size(),
      .hits = hits_,
      .misses = misses_,
      .evictions = evictions_,
      .rejected_oversize = rejected_oversize_,
  };
}

KmpTriggerGrammarMatcher::KmpTriggerGrammarMatcher(
    std::shared_ptr<const CompiledGrammarSchema> schema, std::string_view trigger_sequence,
    std::size_t rollback_capacity)
    : schema_(std::move(schema)),
      trigger_(trigger_sequence),
      ring_(std::max<std::size_t>(1U, rollback_capacity)) {
  if (trigger_.empty()) {
    state_.triggered = true;
  } else {
    build_kmp_lps();
  }
}

void KmpTriggerGrammarMatcher::build_kmp_lps() {
  lps_.assign(trigger_.size(), 0U);
  std::uint32_t len = 0U;
  for (std::size_t i = 1U; i < trigger_.size();) {
    if (trigger_[i] == trigger_[len]) {
      lps_[i++] = ++len;
    } else if (len > 0U) {
      len = lps_[len - 1U];
    } else {
      lps_[i++] = 0U;
    }
  }
}

bool KmpTriggerGrammarMatcher::bind_request(std::uint64_t request_token) noexcept {
  if (request_token == 0U) {
    return false;
  }
  if (bound_token_ != 0U && bound_token_ != request_token) {
    return false;
  }
  bound_token_ = request_token;
  return true;
}

void KmpTriggerGrammarMatcher::unbind_request(std::uint64_t request_token) noexcept {
  if (bound_token_ == request_token) {
    bound_token_ = 0U;
  }
}

void KmpTriggerGrammarMatcher::accept_token(std::int32_t token_id, std::string_view token_piece) {
  // Save pre-transition snapshot into O(1) rollback ring buffer.
  ring_[ring_head_] = state_;
  ring_head_ = (ring_head_ + 1U) % ring_.size();
  if (history_size_ < ring_.size()) {
    ++history_size_;
  }

  if (!state_.triggered) {
    // Advance streaming KMP automaton across characters in `token_piece`.
    for (char ch : token_piece) {
      while (state_.kmp_pos > 0U && ch != trigger_[state_.kmp_pos]) {
        state_.kmp_pos = lps_[state_.kmp_pos - 1U];
      }
      if (ch == trigger_[state_.kmp_pos]) {
        ++state_.kmp_pos;
        if (state_.kmp_pos == trigger_.size()) {
          state_.triggered = true;
          state_.kmp_pos = 0U;
          break;
        }
      }
    }
    return;
  }

  if (schema_ && schema_->transition) {
    const std::uint32_t next = schema_->transition(state_.grammar_state, token_id);
    if (next < schema_->num_states) {
      state_.grammar_state = next;
    }
  }
}

bool KmpTriggerGrammarMatcher::rollback(std::size_t count) noexcept {
  if (count == 0U) {
    return true;
  }
  if (count > history_size_) {
    return false;
  }
  const std::size_t target = (ring_head_ + ring_.size() - count) % ring_.size();
  state_ = ring_[target];
  ring_head_ = target;
  history_size_ -= count;
  return true;
}

bool KmpTriggerGrammarMatcher::fill_bitmask(std::span<std::uint32_t> dst_words) const noexcept {
  if (!state_.triggered || !schema_) {
    return false;
  }
  const std::uint32_t words = schema_->words_per_state();
  if (words == 0U || dst_words.size() < words || state_.grammar_state >= schema_->num_states) {
    return false;
  }
  const std::size_t offset = static_cast<std::size_t>(state_.grammar_state) * words;
  if (offset + words > schema_->state_masks.size()) {
    return false;
  }
  std::memcpy(dst_words.data(), schema_->state_masks.data() + offset,
              static_cast<std::size_t>(words) * sizeof(std::uint32_t));
  return true;
}

} // namespace metaflux::operators
