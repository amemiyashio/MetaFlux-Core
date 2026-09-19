#ifndef METAFLUX_SERVICE_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION_HPP
#define METAFLUX_SERVICE_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION_HPP

#include "metaflux/compiler/kernel_ir.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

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

private:
  struct State;
  std::unique_ptr<State> state_;

  friend std::shared_ptr<AmdgpuRdna3KfdDirectExecutionRoute> global_amdgpu_rdna3_kfd_direct_execution_route();
};

// Aliases for seamless integration
using AmdgpuNativeKernelModule = AmdgpuRdna3KfdDirectKernelModule;
using AmdgpuNativeLaunchBuffer = AmdgpuRdna3KfdDirectLaunchBuffer;
using AmdgpuNativeExecutionRoute = AmdgpuRdna3KfdDirectExecutionRoute;
inline std::shared_ptr<AmdgpuRdna3KfdDirectExecutionRoute> global_amdgpu_native_execution_route() {
  return global_amdgpu_rdna3_kfd_direct_execution_route();
}

} // namespace metaflux::service

#endif // METAFLUX_SERVICE_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION_HPP
