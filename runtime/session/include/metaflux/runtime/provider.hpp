#pragma once
#include "metaflux/backend/buffer.h"
#include "metaflux/backend/launch.hpp"
#include "metaflux/shared/device.h"
#include <memory>
#include <span>
#include <stop_token>
#include <string>
#include <vector>
namespace metaflux::compiler {
struct Kernel;
}
namespace metaflux::runtime {
using backend::BackendKind;
// A validated CPU executable supplied by the host's compilation/cache policy.
// Set owner for retained artifacts. Otherwise the caller keeps state alive through Kernel
// destruction.
struct CpuKernel {
  void* state = nullptr;
  mf_shared_status_v1 (*launch)(void*, std::span<const backend::Argument>,
                                backend::LaunchDimensions, std::stop_token) = nullptr;
  const char* executor_name = "cpu-interpreter";
  bool accesses_global_memory = false;
  std::shared_ptr<void> owner{};
};
struct LaunchResult {
  mf_shared_status_v1 status = MF_SHARED_SYSTEM_ERROR;
  BackendKind backend = BackendKind::Cpu;
  bool memory_active = false;
  std::string executor_name = "cpu-interpreter";
  std::string diagnostic;
  [[nodiscard]] bool ok() const noexcept { return status == MF_SHARED_SUCCESS; }
};

// Build-time C++ extension seam. Binary plugins use the backend C ABI.
inline constexpr std::uint32_t provider_interface_version = 1;
enum ProviderCapability : std::uint32_t { Program = 1U, MathematicalOperation = 2U };
struct ProviderDescriptor {
  std::string id;
  std::uint32_t interface_version = provider_interface_version;
  std::uint32_t capabilities = 0;
};
struct PrepareRequest {
  const compiler::Kernel& program; // Borrowed during prepare only.
  std::uint32_t operation;
  CpuKernel cpu;
};
struct LaunchRequest {
  std::span<const backend::Argument> arguments;
  std::span<const mf_buffer_view_v1> buffers;
  backend::LaunchDimensions dimensions;
  std::stop_token cancellation;
  std::uint32_t element_count;
  bool native_compatible;
};
class PreparedCall {
public:
  virtual ~PreparedCall() = default;
  [[nodiscard]] virtual BackendKind backend() const noexcept = 0;
  // Pure admission: no submission or application-buffer mutation.
  [[nodiscard]] virtual bool supports(const LaunchRequest&) const noexcept = 0;
  // Errors after this entry are final; runtime never retries another provider.
  [[nodiscard]] virtual LaunchResult launch(const LaunchRequest&) = 0;
};
class Provider {
public:
  virtual ~Provider() = default;
  [[nodiscard]] virtual ProviderDescriptor descriptor() const = 0;
  // Null means unsupported/unavailable, before submitting application work.
  [[nodiscard]] virtual std::unique_ptr<PreparedCall> prepare(const PrepareRequest&) = 0;
};
class ProviderRegistry {
public:
  // Host priority is registration order. Sessions snapshot the registry.
  [[nodiscard]] bool add(std::shared_ptr<Provider>, std::string& diagnostic);

private:
  struct Entry {
    ProviderDescriptor descriptor;
    std::shared_ptr<Provider> provider;
  };
  std::vector<Entry> entries_;
  friend class Session;
};
[[nodiscard]] std::shared_ptr<Provider> make_cpu_provider();
} // namespace metaflux::runtime
