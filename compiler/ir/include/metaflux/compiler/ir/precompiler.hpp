#ifndef METAFLUX_COMPILER_PRECOMPILER_HPP
#define METAFLUX_COMPILER_PRECOMPILER_HPP

#include "metaflux/compiler/ir/artifact_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace metaflux::compiler {

struct PrecompileTask {
  std::uint32_t uid = 0U;
  std::string cache_key;
  std::uint64_t estimated_bytes = 4096U;
  ArtifactDescriptor descriptor;
  std::function<std::optional<std::vector<std::byte>>()> build;
};

struct PrecompileSummary {
  std::size_t submitted = 0U;
  std::size_t deduplicated = 0U;
  std::size_t cache_hits = 0U;
  std::size_t compiled = 0U;
  std::size_t dry_run_skipped = 0U;
  std::size_t failed = 0U;
};

[[nodiscard]] bool jit_dry_run_env_enabled() noexcept;

// DeepJIT-inspired deduplicating parallel precompiler with METAFLUX_JIT_DRY_RUN=1 support.
class Precompiler final {
public:
  explicit Precompiler(PersistentArtifactCache& cache, std::uint32_t worker_threads = 0U,
                       std::optional<bool> dry_run_override = std::nullopt) noexcept;

  [[nodiscard]] bool dry_run() const noexcept { return dry_run_; }
  [[nodiscard]] std::uint32_t worker_threads() const noexcept { return worker_threads_; }

  [[nodiscard]] PrecompileSummary run(const std::vector<PrecompileTask>& tasks);

private:
  PersistentArtifactCache& cache_;
  std::uint32_t worker_threads_ = 1U;
  bool dry_run_ = false;
};

} // namespace metaflux::compiler

#endif
