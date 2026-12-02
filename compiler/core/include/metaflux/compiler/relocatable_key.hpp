#ifndef METAFLUX_COMPILER_RELOCATABLE_KEY_HPP
#define METAFLUX_COMPILER_RELOCATABLE_KEY_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace metaflux::compiler {

// DeepJIT-inspired 5-segment relocatable cache key request:
//   [0] extra_signature (target arch, ABI, spec consts, IR schema)
//   [1] compiler_version
//   [2] normalized_flags (host/build paths stripped)
//   [3] post_hook_signature
//   [4] source_code + recursive content hash of whitelisted #include tree
struct RelocatableKeyRequest {
  std::string extra_signature{};
  std::string compiler_version{};
  std::vector<std::string> flags{};
  std::string post_hook_signature{};
  std::string source_code{};
  std::filesystem::path entry_file{};
  std::vector<std::filesystem::path> include_search_dirs{};
  std::vector<std::filesystem::path> whitelisted_include_roots{};
  std::uint32_t max_include_depth = 32U;
};

struct RelocatableKeyResult {
  // Valid mf-cache-v1-<64hex> key directly compatible with PersistentArtifactCache.
  std::string cache_key;
  std::array<std::string, 5> segment_hashes;
  std::size_t hashed_include_count = 0U;
  bool cycle_detected = false;
};

// Strips directory-dependent flags (-I, -isystem, -L, -o, -MF, -MT, -MQ, etc.)
// so builds from different workspace directories yield identical cache keys.
[[nodiscard]] std::vector<std::string>
normalize_relocatable_flags(const std::vector<std::string>& flags);

// Computes a deterministic 5-segment relocatable SHA-256 cache key with cycle-safe
// recursive whitelisted #include content hashing.
[[nodiscard]] RelocatableKeyResult
compute_relocatable_cache_key(const RelocatableKeyRequest& request);

struct SpillCheckResult {
  bool passed = true;
  std::uint64_t spill_bytes = 0U;
  std::uint64_t scratch_or_local_bytes = 0U;
  std::string diagnostic;
};

// Inspects compiler/assembler diagnostics (PTXAS, AMDGPU LLVM, RADV/ACO SPIR-V)
// and rejects any kernel with register spills or private/scratch frame usage above threshold.
[[nodiscard]] SpillCheckResult verify_zero_spills(std::string_view compiler_output,
                                                  std::uint64_t max_allowed_spill_bytes = 0U,
                                                  std::uint64_t max_allowed_scratch_bytes = 0U);

} // namespace metaflux::compiler

#endif
