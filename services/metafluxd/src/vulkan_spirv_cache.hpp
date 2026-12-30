#pragma once

#include "metaflux/runtime/provider.hpp"

#if METAFLUX_DAEMON_VULKAN_EXECUTION
#include "metaflux/backend/vulkan_program.hpp"
#include "metaflux/backend/vulkan_target.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>

namespace metaflux::service {

struct SpirvDiskCacheOptions final {
  std::filesystem::path cache_dir{};
  std::string compiler_fingerprint{};
  std::size_t max_memory_entries = 1024U;
  std::size_t max_disk_entries = 4096U;
  std::uint64_t max_disk_bytes = UINT64_C(256) * 1024U * 1024U;
  std::uint64_t max_entry_bytes = UINT64_C(16) * 1024U * 1024U;
  bool enable_disk = true;
};

struct SpirvDiskCacheStats final {
  std::uint64_t memory_hits = 0U;
  std::uint64_t disk_hits = 0U;
  std::uint64_t misses = 0U;
  std::uint64_t disk_writes = 0U;
  std::uint64_t corrupt_rejections = 0U;
  std::uint64_t evictions = 0U;
};

[[nodiscard]] std::string detect_elf_binary_fingerprint(const std::filesystem::path& binary_path);
[[nodiscard]] std::string detect_current_binary_fingerprint();
[[nodiscard]] bool spirv_disk_cache_env_enabled() noexcept;
[[nodiscard]] std::filesystem::path resolve_default_spirv_cache_dir();

class SpirvArtifactDiskCache final {
public:
  explicit SpirvArtifactDiskCache(SpirvDiskCacheOptions options = {});

  SpirvArtifactDiskCache(const SpirvArtifactDiskCache&) = delete;
  SpirvArtifactDiskCache& operator=(const SpirvArtifactDiskCache&) = delete;

  [[nodiscard]] std::string compute_key(const mf_vulkan_capability_profile_v1& profile,
                                        std::array<std::uint32_t, 3> wg_size,
                                        std::string_view canonical_kernel_ir) const;

  [[nodiscard]] bool lookup(const std::string& key_hex,
                            backend::vulkan::VulkanProgram& out_program);

  void store(const std::string& key_hex, const backend::vulkan::VulkanProgram& program);

  void clear_memory_cache();

  [[nodiscard]] SpirvDiskCacheStats stats() const noexcept;
  [[nodiscard]] const std::string& compiler_fingerprint() const noexcept {
    return compiler_fingerprint_;
  }
  [[nodiscard]] const std::filesystem::path& cache_dir() const noexcept { return cache_dir_; }
  [[nodiscard]] bool disk_enabled() const noexcept { return disk_enabled_; }

private:
  [[nodiscard]] std::filesystem::path entry_path_for(const std::string& key_hex) const;
  [[nodiscard]] bool read_from_disk(const std::string& key_hex,
                                    backend::vulkan::VulkanProgram& out_program);
  void write_to_disk(const std::string& key_hex, const backend::vulkan::VulkanProgram& program);
  void maybe_prune_disk_cache();

  std::filesystem::path cache_dir_;
  std::string compiler_fingerprint_;
  std::size_t max_memory_entries_ = 1024U;
  std::size_t max_disk_entries_ = 4096U;
  std::uint64_t max_disk_bytes_ = UINT64_C(256) * 1024U * 1024U;
  std::uint64_t max_entry_bytes_ = UINT64_C(16) * 1024U * 1024U;
  bool disk_enabled_ = false;

  mutable std::shared_mutex mem_mutex_;
  std::unordered_map<std::string, std::shared_ptr<const backend::vulkan::VulkanProgram>>
      mem_entries_;

  std::mutex prune_mutex_;
  std::atomic<std::uint64_t> writes_since_prune_{0U};

  std::atomic<std::uint64_t> memory_hits_{0U};
  std::atomic<std::uint64_t> disk_hits_{0U};
  std::atomic<std::uint64_t> misses_{0U};
  std::atomic<std::uint64_t> disk_writes_{0U};
  std::atomic<std::uint64_t> corrupt_rejections_{0U};
  std::atomic<std::uint64_t> evictions_{0U};
};

[[nodiscard]] SpirvArtifactDiskCache& shared_vulkan_spirv_cache();

[[nodiscard]] std::shared_ptr<runtime::Provider>
make_cached_vulkan_provider(SpirvArtifactDiskCache* cache = nullptr);

} // namespace metaflux::service
#endif

namespace metaflux::service {

[[nodiscard]] runtime::ProviderRegistry make_daemon_runtime_registry();

} // namespace metaflux::service
