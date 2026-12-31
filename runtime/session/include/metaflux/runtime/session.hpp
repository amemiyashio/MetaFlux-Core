#ifndef METAFLUX_RUNTIME_SESSION_HPP
#define METAFLUX_RUNTIME_SESSION_HPP
#include "metaflux/runtime/provider.hpp"
#include "metaflux/contracts/shared/device.h"
#include <memory>
#include <span>
#include <stop_token>
#include <string>
namespace metaflux::compiler {
struct Kernel;
}
namespace metaflux::runtime {
class Kernel final {
public:
  struct State;
  ~Kernel();
  Kernel(const Kernel&) = delete;
  Kernel& operator=(const Kernel&) = delete;
  [[nodiscard]] BackendKind preferred_backend() const noexcept;

private:
  Kernel();
  std::unique_ptr<State> state_;
  friend class Session;
};
class DeviceBuffer final {
public:
  DeviceBuffer() = default;
  ~DeviceBuffer();
  DeviceBuffer(DeviceBuffer&& other) noexcept;
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  [[nodiscard]] bool valid() const noexcept { return info_.handle != 0U && provider_ != nullptr; }
  explicit operator bool() const noexcept { return valid(); }
  [[nodiscard]] std::uint64_t handle() const noexcept { return info_.handle; }
  [[nodiscard]] std::uint64_t byte_count() const noexcept { return info_.byte_count; }
  [[nodiscard]] void* mapped_ptr() const noexcept { return info_.mapped_ptr; }
  [[nodiscard]] std::uint64_t device_address() const noexcept { return info_.device_address; }
  [[nodiscard]] backend::DeviceBufferArgument
  arg(bool writable = false, std::uint64_t offset_bytes = 0U) const noexcept {
    const std::uint64_t remaining =
        (offset_bytes <= info_.byte_count) ? (info_.byte_count - offset_bytes) : 0U;
    return {info_.handle, offset_bytes, remaining, writable};
  }

  [[nodiscard]] mf_shared_status_v1 upload(const void* src_host, std::uint64_t byte_count,
                                           std::uint64_t dst_offset = 0U);
  [[nodiscard]] mf_shared_status_v1 download(void* dst_host, std::uint64_t byte_count,
                                             std::uint64_t src_offset = 0U) const;
  void reset() noexcept;

private:
  DeviceBuffer(std::shared_ptr<Provider> provider, backend::DeviceBufferInfo info,
               bool host_registered = false) noexcept;
  std::shared_ptr<Provider> provider_;
  backend::DeviceBufferInfo info_{};
  bool host_registered_ = false;
  friend class Session;
};
class Session final {
public:
  Session(); // CPU-only; no target probing.
  explicit Session(const ProviderRegistry&);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  [[nodiscard]] DeviceBuffer allocate_buffer(std::uint64_t byte_count,
                                             std::uint64_t alignment = 256U,
                                             std::uint32_t memory_flags = 0U);
  [[nodiscard]] DeviceBuffer allocate_buffer(const Kernel& target, std::uint64_t byte_count,
                                             std::uint64_t alignment = 256U,
                                             std::uint32_t memory_flags = 0U);
  [[nodiscard]] DeviceBuffer register_host_buffer(void* host_ptr, std::uint64_t byte_count);
  [[nodiscard]] DeviceBuffer register_host_buffer(const Kernel& target, void* host_ptr,
                                                  std::uint64_t byte_count);
  [[nodiscard]] std::unique_ptr<Kernel> prepare(const compiler::Kernel&, std::uint32_t operation,
                                                CpuKernel);
  [[nodiscard]] LaunchResult launch(Kernel&, std::span<const backend::Argument>,
                                    backend::LaunchDimensions, std::stop_token);
  [[nodiscard]] LaunchResult launch_async(Kernel&, std::span<const backend::Argument>,
                                          backend::LaunchDimensions, std::stop_token,
                                          backend::LaunchMode mode = backend::LaunchMode::Async);
  [[nodiscard]] LaunchResult
  launch_async_with_bda_table(Kernel&, std::span<const backend::Argument>,
                              backend::LaunchDimensions, std::stop_token,
                              std::span<const BdaTablePatch>,
                              backend::LaunchMode mode = backend::LaunchMode::Async);
  [[nodiscard]] mf_shared_status_v1 flush();
  [[nodiscard]] mf_shared_status_v1 synchronize();
  [[nodiscard]] mf_shared_status_v1 poll_launch(std::uint64_t ticket, bool& out_complete);
  [[nodiscard]] mf_shared_status_v1
  wait_launch(std::uint64_t ticket, std::uint64_t timeout_ns = UINT64_C(10000000000));
  [[nodiscard]] mf_shared_status_v1 query_power_caps(mf_power_caps_v1& out_caps);
  [[nodiscard]] mf_shared_status_v1 set_power_policy(const mf_power_policy_v1& policy,
                                                     mf_power_telemetry_v1* out_telemetry = nullptr);
  [[nodiscard]] mf_shared_status_v1 read_power_telemetry(mf_power_telemetry_v1& out_telemetry);
  [[nodiscard]] mf_shared_status_v1 restore_power_defaults();

private:
  [[nodiscard]] LaunchResult launch_impl(Kernel&, std::span<const backend::Argument>,
                                         backend::LaunchDimensions, std::stop_token,
                                         backend::LaunchMode,
                                         std::span<const BdaTablePatch> = {});
  struct State;
  std::unique_ptr<State> state_;
};
} // namespace metaflux::runtime
#endif
