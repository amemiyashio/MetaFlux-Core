#pragma once

#include "metaflux/runtime/provider.hpp"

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

#if METAFLUX_DAEMON_VULKAN_EXECUTION
#include "metaflux/contracts/hal/vulkan_program.hpp"
#include "metaflux/contracts/hal/vulkan_target.hpp"
#include "metaflux/compute/engines/vulkan/worker.hpp"
#endif

namespace metaflux::service {

// Scoped thread-local Z launch dimensions for forwarding (grid_z, block_z) from
// metafluxd Session::process_launch -> CachedVulkanCall across the frozen
// contracts/backend/launch.hpp LaunchDimensions boundary. Zero overhead when (1, 1).
struct ScopedVulkanLaunchDimZ final {
  std::uint32_t prev_grid_z = 1U;
  std::uint32_t prev_block_z = 1U;
  bool active = false;
  ScopedVulkanLaunchDimZ(std::uint32_t grid_z, std::uint32_t block_z) noexcept;
  ~ScopedVulkanLaunchDimZ() noexcept;
  ScopedVulkanLaunchDimZ(const ScopedVulkanLaunchDimZ&) = delete;
  ScopedVulkanLaunchDimZ& operator=(const ScopedVulkanLaunchDimZ&) = delete;
};

class SharedVulkanRuntime;

#if METAFLUX_DAEMON_VULKAN_EXECUTION

struct LastVulkanAsyncLaunchInfo final {
  std::shared_ptr<backend::vulkan::VulkanExecutionRoute> route;
  std::shared_ptr<backend::vulkan::VulkanKernelModule> module;
  std::uint32_t dispatch_threads = 0U;
  bool captured = false;
};

struct ScopedVulkanAsyncLaunchCapture final {
  LastVulkanAsyncLaunchInfo* prev = nullptr;
  LastVulkanAsyncLaunchInfo info{};
  ScopedVulkanAsyncLaunchCapture() noexcept;
  ~ScopedVulkanAsyncLaunchCapture() noexcept;
  ScopedVulkanAsyncLaunchCapture(const ScopedVulkanAsyncLaunchCapture&) = delete;
  ScopedVulkanAsyncLaunchCapture& operator=(const ScopedVulkanAsyncLaunchCapture&) = delete;
};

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

[[nodiscard]] bool shared_vulkan_route_env_enabled() noexcept;

// Server-owned shared VulkanExecutionRoute + compiled VulkanKernelModule cache
// across client sessions in one metafluxd process. Explicitly reset() after all
// sessions join and before run() exits (zero static-destructor Vulkan hazards).
class SharedVulkanRuntime final {
public:
  struct Stats final {
    std::uint64_t route_reuses = 0U;
    std::uint64_t pipeline_hits = 0U;
    std::uint64_t pipeline_misses = 0U;
  };

  SharedVulkanRuntime();
  ~SharedVulkanRuntime();
  SharedVulkanRuntime(const SharedVulkanRuntime&) = delete;
  SharedVulkanRuntime& operator=(const SharedVulkanRuntime&) = delete;

  void reset() noexcept;
  [[nodiscard]] Stats stats() const noexcept;

  struct Impl;
  [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }
  [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }

private:
  std::unique_ptr<Impl> impl_;
};

[[nodiscard]] std::shared_ptr<runtime::Provider>
make_cached_vulkan_provider(SpirvArtifactDiskCache* cache = nullptr,
                            std::shared_ptr<SharedVulkanRuntime> shared_runtime = {});

#endif

[[nodiscard]] runtime::ProviderRegistry
make_daemon_runtime_registry(std::shared_ptr<SharedVulkanRuntime> shared_runtime = {});

} // namespace metaflux::service
