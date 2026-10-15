#ifndef METAFLUX_SERVICE_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION_HPP
#define METAFLUX_SERVICE_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION_HPP

#include "metaflux/compiler/kernel_ir.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {
class KfdFence;
class KfdMemoryPool;
}

namespace metaflux::service {

// One routed native AMD GPU compute kernel module
class AmdgpuRdna3KfdDirectKernelModule final {
public:
  AmdgpuRdna3KfdDirectKernelModule();
  ~AmdgpuRdna3KfdDirectKernelModule();
  AmdgpuRdna3KfdDirectKernelModule(AmdgpuRdna3KfdDirectKernelModule&&) noexcept;
  AmdgpuRdna3KfdDirectKernelModule& operator=(AmdgpuRdna3KfdDirectKernelModule&&) noexcept;
  AmdgpuRdna3KfdDirectKernelModule(const AmdgpuRdna3KfdDirectKernelModule&) = delete;
  AmdgpuRdna3KfdDirectKernelModule& operator=(const AmdgpuRdna3KfdDirectKernelModule&) = delete;

  struct State;

  [[nodiscard]] State* state() noexcept { return state_.get(); }
  [[nodiscard]] const State* state() const noexcept { return state_.get(); }
  [[nodiscard]] std::string_view entry_point() const noexcept;
  [[nodiscard]] bool dispatchable() const noexcept;
  [[nodiscard]] std::uint32_t kernel_operation() const noexcept;

private:
  std::unique_ptr<State> state_;
};

// One launch buffer view: host bytes and writability mark
struct AmdgpuRdna3KfdDirectLaunchBuffer final {
  std::byte* bytes = nullptr;
  std::size_t size_bytes = 0;
  bool writable = false;
  std::uint64_t gpu_va = 0;
};

// Process-wide single-adapter AMD GPU native compute route
[[nodiscard]] std::shared_ptr<class AmdgpuRdna3KfdDirectExecutionRoute> global_amdgpu_rdna3_kfd_direct_execution_route();

class AmdgpuRdna3KfdDirectExecutionRoute final {
public:
  AmdgpuRdna3KfdDirectExecutionRoute();
  ~AmdgpuRdna3KfdDirectExecutionRoute();
  AmdgpuRdna3KfdDirectExecutionRoute(const AmdgpuRdna3KfdDirectExecutionRoute&) = delete;
  AmdgpuRdna3KfdDirectExecutionRoute& operator=(const AmdgpuRdna3KfdDirectExecutionRoute&) = delete;

  [[nodiscard]] bool ready() const noexcept;

  // Prepares a kernel module from Kernel IR and operation opcode
  [[nodiscard]] std::unique_ptr<AmdgpuRdna3KfdDirectKernelModule> prepare(const compiler::Kernel& kernel,
                                                                         std::uint32_t kernel_operation,
                                                                         std::string& diagnostic);

  // Launches kernel with zero syscalls on hot path
  [[nodiscard]] bool launch(AmdgpuRdna3KfdDirectKernelModule& module,
                            std::span<const AmdgpuRdna3KfdDirectLaunchBuffer> buffers,
                            std::uint32_t element_count,
                            std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t grid_z,
                            std::uint32_t block_x, std::uint32_t block_y, std::uint32_t block_z,
                            std::string& diagnostic);

  // Launches macro-pipelined SwiGLU FFN block (Gate+Up -> SiLU -> Down) with multi-packet doorbell coalescing
  [[nodiscard]] bool launch_swiglu_pipeline(AmdgpuRdna3KfdDirectKernelModule& swiglu_module,
                                            AmdgpuRdna3KfdDirectKernelModule& down_module,
                                            std::span<const AmdgpuRdna3KfdDirectLaunchBuffer> buffers,
                                            std::uint32_t n, std::uint32_t k,
                                            std::string& diagnostic);

  // Test hook: called between Phase 1 (buffer pinning/resolution) and Phase 2 (queue acquisition)
  using PreLaunchHook = void (*)(void* user_data);
  void set_test_pre_launch_hook(PreLaunchHook hook, void* user_data = nullptr) noexcept;

  // Test helpers for timeout, mapping lifecycle, and slot reuse verification
  void set_test_fence_timeout_override(std::optional<std::chrono::milliseconds> timeout) noexcept;
  void set_test_forced_queue_idx(std::optional<std::size_t> queue_idx) noexcept;
  void set_test_gate_fence(backend::amdgpu_rdna3_kfd_direct::KfdFence* fence) noexcept;
  [[nodiscard]] backend::amdgpu_rdna3_kfd_direct::KfdMemoryPool& test_pool() noexcept;
  [[nodiscard]] std::size_t test_pinned_cache_size() const noexcept;
  [[nodiscard]] std::uint32_t test_pin_count(void* host_ptr) const noexcept;
  [[nodiscard]] std::size_t test_pending_timeout_pins_count(std::size_t queue_idx) const noexcept;
  [[nodiscard]] bool test_queue_timed_out_in_flight(std::size_t queue_idx) const noexcept;
  [[nodiscard]] backend::amdgpu_rdna3_kfd_direct::KfdFence* test_queue_launch_fence(std::size_t queue_idx) noexcept;
  [[nodiscard]] void* test_queue_staging_ptr(std::size_t queue_idx, std::size_t buffer_idx) noexcept;

  // Deferred reclamation inspection and manual drain
  [[nodiscard]] static std::size_t test_deferred_route_count() noexcept;
  static bool drain_deferred_reclamation() noexcept;

  struct State;

private:
  std::unique_ptr<State> state_;

  friend std::shared_ptr<AmdgpuRdna3KfdDirectExecutionRoute> global_amdgpu_rdna3_kfd_direct_execution_route();
};

} // namespace metaflux::service

#endif // METAFLUX_SERVICE_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION_HPP
