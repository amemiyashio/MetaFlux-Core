#pragma once

#include "metaflux/contracts/hal/buffer.h"
#include "metaflux/runtime/provider.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace metaflux::runtime {

// Scoped thread-local Z launch dimensions for forwarding (grid_z, block_z) from
// a service session to prepared runtime calls across LaunchDimensions. Zero
// overhead when (1, 1).
struct ScopedLaunchDimZ final {
  std::uint32_t prev_grid_z = 1U;
  std::uint32_t prev_block_z = 1U;
  bool active = false;
  ScopedLaunchDimZ(std::uint32_t grid_z, std::uint32_t block_z) noexcept;
  ~ScopedLaunchDimZ() noexcept;
  ScopedLaunchDimZ(const ScopedLaunchDimZ&) = delete;
  ScopedLaunchDimZ& operator=(const ScopedLaunchDimZ&) = delete;
};

struct AsyncLaunchCaptureInfo final {
  std::shared_ptr<void> route;
  std::shared_ptr<void> module;
  const std::uint32_t* host_fence_ptr = nullptr;
  std::uint32_t dispatch_threads = 0U;
  bool captured = false;
};

struct ScopedAsyncLaunchCapture final {
  AsyncLaunchCaptureInfo* prev = nullptr;
  AsyncLaunchCaptureInfo info{};
  ScopedAsyncLaunchCapture() noexcept;
  ~ScopedAsyncLaunchCapture() noexcept;
  ScopedAsyncLaunchCapture(const ScopedAsyncLaunchCapture&) = delete;
  ScopedAsyncLaunchCapture& operator=(const ScopedAsyncLaunchCapture&) = delete;
};

struct SpirvCacheSummary final {
  std::uint64_t memory_hits = 0U;
  std::uint64_t disk_hits = 0U;
  std::uint64_t misses = 0U;
  std::uint64_t disk_writes = 0U;
  std::uint64_t corrupt_rejections = 0U;
  std::uint64_t evictions = 0U;
};

[[nodiscard]] SpirvCacheSummary shared_spirv_cache_summary() noexcept;
[[nodiscard]] bool shared_backend_runtime_env_enabled() noexcept;
[[nodiscard]] bool fast_ticket_timeline_u32(std::uint64_t ticket_handle,
                                            std::uint32_t& out_tl32) noexcept;
void poll_and_preopen_route_slot(void* opaque_route) noexcept;

// Server-owned shared backend route + compiled pipeline cache across client
// sessions in one host process. Explicitly reset() after all sessions join and
// before exit (zero static-destructor GPU driver hazards).
class SharedBackendRuntime final {
public:
  struct Stats final {
    std::uint64_t route_reuses = 0U;
    std::uint64_t pipeline_hits = 0U;
    std::uint64_t pipeline_misses = 0U;
  };

  SharedBackendRuntime();
  ~SharedBackendRuntime();
  SharedBackendRuntime(const SharedBackendRuntime&) = delete;
  SharedBackendRuntime& operator=(const SharedBackendRuntime&) = delete;

  void reset() noexcept;
  [[nodiscard]] Stats stats() const noexcept;

  struct Impl;
  [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }
  [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }

private:
  std::unique_ptr<Impl> impl_;
};

// Vendor-opaque pre-resolved fast-dispatch cache held per argument block so
// repeated direct launches avoid route/module/binding re-resolution while
// keeping L10 services completely decoupled from L06 compute engines.
class FastDispatchPlan final {
public:
  static constexpr std::size_t kMaxDirectViews = 16U;

  FastDispatchPlan();
  ~FastDispatchPlan();
  FastDispatchPlan(const FastDispatchPlan&) = delete;
  FastDispatchPlan& operator=(const FastDispatchPlan&) = delete;

  void reset() noexcept;
  [[nodiscard]] bool try_capture(const AsyncLaunchCaptureInfo& info,
                                 std::span<const backend::Argument> arguments) noexcept;
  [[nodiscard]] bool direct_ready() const noexcept { return direct_ready_; }
  [[nodiscard]] bool prepared_valid() const noexcept { return prepared_valid_; }
  [[nodiscard]] bool submit_prepared_async(std::uint64_t& out_ticket,
                                           bool flush_now = false) const noexcept;
  [[nodiscard]] bool prepare_and_submit_async(std::uint32_t grid_y, std::uint32_t grid_z,
                                              std::uint64_t& out_ticket,
                                              std::string& out_diagnostic);

private:
  struct PreparedState;
  std::shared_ptr<void> route_;
  std::shared_ptr<void> module_;
  std::unique_ptr<PreparedState> prepared_;
  std::uint32_t dispatch_threads_ = 0U;
  std::array<std::uint64_t, kMaxDirectViews> scalar_storage_{};
  std::array<mf_buffer_view_v1, kMaxDirectViews> views_{};
  std::uint8_t view_count_ = 0U;
  bool direct_ready_ = false;
  bool prepared_valid_ = false;
  bool prepared_attempted_ = false;
};

// Thread-scoped lock-amortized batching for back-to-back async launches.
struct ScopedActiveRouteBatch final {
  void* token = nullptr;
  explicit ScopedActiveRouteBatch(bool enable) noexcept;
  ~ScopedActiveRouteBatch() noexcept;
  ScopedActiveRouteBatch(const ScopedActiveRouteBatch&) = delete;
  ScopedActiveRouteBatch& operator=(const ScopedActiveRouteBatch&) = delete;
  void release() noexcept;
};

} // namespace metaflux::runtime
