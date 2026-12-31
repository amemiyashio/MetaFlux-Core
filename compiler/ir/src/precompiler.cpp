#include "metaflux/compiler/ir/precompiler.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <thread>
#include <unordered_set>

namespace metaflux::compiler {

bool jit_dry_run_env_enabled() noexcept {
  const char* env = std::getenv("METAFLUX_JIT_DRY_RUN");
  return env != nullptr && env[0] == '1' && env[1] == '\0';
}

Precompiler::Precompiler(PersistentArtifactCache& cache, std::uint32_t worker_threads,
                         std::optional<bool> dry_run_override) noexcept
    : cache_(cache),
      worker_threads_(worker_threads > 0U
                          ? worker_threads
                          : std::max(1U, std::min(8U, std::thread::hardware_concurrency()))),
      dry_run_(dry_run_override.has_value() ? *dry_run_override : jit_dry_run_env_enabled()) {}

PrecompileSummary Precompiler::run(const std::vector<PrecompileTask>& tasks) {
  PrecompileSummary summary{};
  summary.submitted = tasks.size();

  // Deduplicate by (uid, cache_key) before launching worker threads.
  std::vector<const PrecompileTask*> unique_tasks;
  unique_tasks.reserve(tasks.size());
  std::unordered_set<std::string> seen;
  seen.reserve(tasks.size());
  for (const auto& task : tasks) {
    std::string dedup_id = std::to_string(task.uid);
    dedup_id.push_back(':');
    dedup_id.append(task.cache_key);
    if (!seen.insert(std::move(dedup_id)).second) {
      ++summary.deduplicated;
      continue;
    }
    unique_tasks.push_back(&task);
  }

  if (unique_tasks.empty()) {
    return summary;
  }

  std::atomic<std::size_t> next_index{0U};
  std::atomic<std::size_t> hits{0U};
  std::atomic<std::size_t> compiled{0U};
  std::atomic<std::size_t> dry_skipped{0U};
  std::atomic<std::size_t> failed{0U};

  const std::size_t thread_count =
      std::min<std::size_t>(worker_threads_, unique_tasks.size());

  auto worker_fn = [&]() {
    for (;;) {
      const std::size_t idx = next_index.fetch_add(1U, std::memory_order_relaxed);
      if (idx >= unique_tasks.size()) {
        break;
      }
      const PrecompileTask& task = *unique_tasks[idx];
      const auto existing = cache_.lookup(task.uid, task.cache_key);
      if (existing.hit()) {
        hits.fetch_add(1U, std::memory_order_relaxed);
        continue;
      }
      if (dry_run_) {
        dry_skipped.fetch_add(1U, std::memory_order_relaxed);
        continue;
      }
      if (!task.build) {
        failed.fetch_add(1U, std::memory_order_relaxed);
        continue;
      }

      auto artifact = task.build();
      if (!artifact.has_value() || artifact->empty()) {
        failed.fetch_add(1U, std::memory_order_relaxed);
        continue;
      }

      const std::uint64_t reserve_bytes =
          std::max<std::uint64_t>(task.estimated_bytes, artifact->size());
      const auto res = cache_.reserve(task.uid, task.cache_key, reserve_bytes);
      if (res.error == PersistentCacheError::EntryAvailable) {
        hits.fetch_add(1U, std::memory_order_relaxed);
        continue;
      }
      if (!res.ok()) {
        failed.fetch_add(1U, std::memory_order_relaxed);
        continue;
      }

      const auto pub = cache_.publish(*res.reservation, *artifact, task.descriptor);
      if (pub == PersistentCacheError::None) {
        compiled.fetch_add(1U, std::memory_order_relaxed);
      } else {
        cache_.cancel(*res.reservation);
        failed.fetch_add(1U, std::memory_order_relaxed);
      }
    }
  };

  if (thread_count <= 1U) {
    worker_fn();
  } else {
    std::vector<std::thread> workers;
    workers.reserve(thread_count);
    for (std::size_t t = 0U; t < thread_count; ++t) {
      workers.emplace_back(worker_fn);
    }
    for (auto& w : workers) {
      if (w.joinable()) {
        w.join();
      }
    }
  }

  summary.cache_hits = hits.load(std::memory_order_relaxed);
  summary.compiled = compiled.load(std::memory_order_relaxed);
  summary.dry_run_skipped = dry_skipped.load(std::memory_order_relaxed);
  summary.failed = failed.load(std::memory_order_relaxed);
  return summary;
}

} // namespace metaflux::compiler
