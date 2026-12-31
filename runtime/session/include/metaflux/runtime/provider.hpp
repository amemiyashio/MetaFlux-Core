#pragma once
#include "metaflux/contracts/hal/buffer.h"
#include "metaflux/contracts/hal/launch.hpp"
#include "metaflux/contracts/hal/power.h"
#include "metaflux/contracts/shared/device.h"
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
  std::uint64_t async_ticket = 0U;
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
struct BdaTablePatch {
  std::uint32_t arg_index = 0U;
  std::uint32_t byte_offset = 0U;
  std::uint64_t device_address = 0U;
};
struct LaunchRequest {
  std::span<const backend::Argument> arguments;
  std::span<const mf_buffer_view_v1> buffers;
  backend::LaunchDimensions dimensions;
  std::stop_token cancellation;
  std::uint32_t element_count;
  bool native_compatible;
  backend::LaunchMode mode = backend::LaunchMode::Synchronous;
  bool has_device_buffers = false;
};
class PreparedCall {
public:
  virtual ~PreparedCall() = default;
  [[nodiscard]] virtual BackendKind backend() const noexcept = 0;
  // Pure admission: no submission or application-buffer mutation.
  [[nodiscard]] virtual bool supports(const LaunchRequest&) const noexcept = 0;
  // Errors after this entry are final; runtime never retries another provider.
  [[nodiscard]] virtual LaunchResult launch(const LaunchRequest&) = 0;
  // Optional fast path: submit an async launch with eviction-safe BDA table
  // patches written into an execution-owner ring slot without mutating host memory.
  [[nodiscard]] virtual bool supports_bda_table_patches() const noexcept { return false; }
  // Errors after this entry are final; runtime never retries another provider
  // or falls back to launching unpatched caller memory.
  [[nodiscard]] virtual LaunchResult
  launch_with_bda_patches(const LaunchRequest& request,
                          std::span<const BdaTablePatch> bda_patches) {
    if (bda_patches.empty()) {
      return launch(request);
    }
    LaunchResult result;
    result.backend = backend();
    result.status = MF_SHARED_NOT_SUPPORTED;
    result.diagnostic = "provider does not support direct BDA table patches";
    return result;
  }
};
class Provider {
public:
  virtual ~Provider() = default;
  [[nodiscard]] virtual ProviderDescriptor descriptor() const = 0;
  // Null means unsupported/unavailable, before submitting application work.
  [[nodiscard]] virtual std::unique_ptr<PreparedCall> prepare(const PrepareRequest&) = 0;

  // Optional persistent device-buffer and async synchronization seam.
  [[nodiscard]] virtual mf_shared_status_v1
  allocate_device_buffer(std::uint64_t byte_count, std::uint64_t alignment,
                         std::uint32_t memory_flags, backend::DeviceBufferInfo& out_info) {
    (void)byte_count;
    (void)alignment;
    (void)memory_flags;
    out_info = {};
    return MF_SHARED_NOT_SUPPORTED;
  }
  virtual void free_device_buffer(std::uint64_t handle) noexcept { (void)handle; }
  [[nodiscard]] virtual mf_shared_status_v1
  register_host_buffer(void* host_ptr, std::uint64_t byte_count,
                       backend::DeviceBufferInfo& out_info) {
    (void)host_ptr;
    (void)byte_count;
    out_info = {};
    return MF_SHARED_NOT_SUPPORTED;
  }
  virtual void unregister_host_buffer(std::uint64_t handle) noexcept { (void)handle; }
  [[nodiscard]] virtual mf_shared_status_v1
  upload_device_buffer(std::uint64_t dst_handle, std::uint64_t dst_offset, const void* src_host,
                       std::uint64_t byte_count) {
    (void)dst_handle;
    (void)dst_offset;
    (void)src_host;
    (void)byte_count;
    return MF_SHARED_NOT_SUPPORTED;
  }
  [[nodiscard]] virtual mf_shared_status_v1
  download_device_buffer(std::uint64_t src_handle, std::uint64_t src_offset, void* dst_host,
                         std::uint64_t byte_count) {
    (void)src_handle;
    (void)src_offset;
    (void)dst_host;
    (void)byte_count;
    return MF_SHARED_NOT_SUPPORTED;
  }
  [[nodiscard]] virtual mf_shared_status_v1 flush_provider() {
    return MF_SHARED_SUCCESS;
  }
  [[nodiscard]] virtual mf_shared_status_v1 synchronize_provider() {
    return MF_SHARED_SUCCESS;
  }
  [[nodiscard]] virtual mf_shared_status_v1
  poll_async_ticket(std::uint64_t ticket_handle, bool& out_complete) {
    (void)ticket_handle;
    out_complete = true;
    return MF_SHARED_SUCCESS;
  }
  [[nodiscard]] virtual mf_shared_status_v1
  wait_async_ticket(std::uint64_t ticket_handle, std::uint64_t timeout_ns) {
    (void)ticket_handle;
    (void)timeout_ns;
    return MF_SHARED_SUCCESS;
  }

  // Optional model-scoped power/efficiency control seam (forwarded via MF_BACKEND_EXT_POWER_V1).
  [[nodiscard]] virtual mf_shared_status_v1 query_power_caps(mf_power_caps_v1& out_caps) {
    (void)out_caps;
    return MF_SHARED_NOT_SUPPORTED;
  }
  [[nodiscard]] virtual mf_shared_status_v1
  set_power_policy(const mf_power_policy_v1& policy, mf_power_telemetry_v1* out_telemetry) {
    (void)policy;
    (void)out_telemetry;
    return MF_SHARED_NOT_SUPPORTED;
  }
  [[nodiscard]] virtual mf_shared_status_v1
  read_power_telemetry(mf_power_telemetry_v1& out_telemetry) {
    (void)out_telemetry;
    return MF_SHARED_NOT_SUPPORTED;
  }
  [[nodiscard]] virtual mf_shared_status_v1 restore_power_defaults() {
    return MF_SHARED_NOT_SUPPORTED;
  }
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
