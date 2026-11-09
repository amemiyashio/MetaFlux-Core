#ifndef METAFLUX_BACKEND_VULKAN_WORKER_HPP
#define METAFLUX_BACKEND_VULKAN_WORKER_HPP

#include "metaflux/backend/vulkan_program.hpp"
#include "metaflux/backend/execution.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace metaflux::backend::vulkan {

// One routed compute kernel: the lowered SPIR-V module plus its device-side
// pipelines and per-launch scratch. The type stays Vulkan-opaque so session
// code compiles whether or not the daemon was built with the route.
class VulkanKernelModule final {
public:
  VulkanKernelModule();
  ~VulkanKernelModule();
  VulkanKernelModule(VulkanKernelModule&&) noexcept;
  VulkanKernelModule& operator=(VulkanKernelModule&&) noexcept;
  VulkanKernelModule(const VulkanKernelModule&) = delete;
  VulkanKernelModule& operator=(const VulkanKernelModule&) = delete;

  struct State;

  [[nodiscard]] State* state() noexcept { return state_.get(); }
  [[nodiscard]] const State* state() const noexcept { return state_.get(); }
  [[nodiscard]] std::string_view entry_point() const noexcept;
  [[nodiscard]] bool dispatchable() const noexcept;

private:
  std::shared_ptr<State> state_;
  friend class VulkanExecutionRoute;
};

// One launch buffer view: the daemon-owned host bytes plus the writability
// mark that selects the copy-back set after the device dispatch.
struct VulkanLaunchBuffer final {
  std::byte* bytes = nullptr;
  std::size_t size_bytes = 0;
  bool writable = false;
};

// Owns prepared device work and borrows host views until completion. Runtime
// submits and waits through the neutral backend ABI before requesting copy-back.
class VulkanLaunch final {
public:
  struct State;
  explicit VulkanLaunch(std::unique_ptr<State>);
  ~VulkanLaunch();
  [[nodiscard]] mf_backend_binding_v1 binding() noexcept;
  [[nodiscard]] mf_backend_launch_v1 request() const noexcept;
  [[nodiscard]] mf_backend_event_v1 event() const noexcept;
  [[nodiscard]] bool complete(std::string& diagnostic);
private:
  std::unique_ptr<State> state_;
};

// Process-wide single-adapter compute route. Empty shared_ptr when the daemon
// lacks the route, the environment gate is unset, or no adapter admits the
// lowered target; session code treats absence as the CPU-only mode.
[[nodiscard]] std::shared_ptr<class VulkanExecutionRoute> global_vulkan_execution_route();

class VulkanExecutionRoute final {
public:
  VulkanExecutionRoute();
  ~VulkanExecutionRoute();
  VulkanExecutionRoute(const VulkanExecutionRoute&) = delete;
  VulkanExecutionRoute& operator=(const VulkanExecutionRoute&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] const mf_vulkan_capability_profile_v1& profile() const noexcept;

  // Lowers one daemon-owned Kernel IR and builds the device pipelines.
  // Returns an empty module when the kernel shape has no verified SPIR-V
  // route; the diagnostic then states why and the caller keeps the CPU path.
  [[nodiscard]] std::unique_ptr<VulkanKernelModule> prepare(const VulkanProgram& program,
                                                            std::string& diagnostic);

  // Uploads buffers and records work; submission and waiting belong to runtime.
  [[nodiscard]] std::unique_ptr<VulkanLaunch> prepare_launch(VulkanKernelModule& module,
                            std::span<const VulkanLaunchBuffer> buffers,
                            std::uint32_t element_count, std::string& diagnostic);

private:
  struct State;
  std::shared_ptr<State> state_;

  friend class VulkanLaunch;
  friend std::shared_ptr<VulkanExecutionRoute> global_vulkan_execution_route();
};

} // namespace metaflux::backend::vulkan

#endif
