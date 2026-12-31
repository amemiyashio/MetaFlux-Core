#pragma once
#include "metaflux/contracts/hal/api.h"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
namespace metaflux::runtime {
enum class BackendClass : std::uint32_t {
  Unknown = MF_BACKEND_CLASS_UNKNOWN,
  NativeHardware = MF_BACKEND_CLASS_NATIVE_HARDWARE,
  PortableApi = MF_BACKEND_CLASS_PORTABLE_API,
  HostReference = MF_BACKEND_CLASS_HOST_REFERENCE,
};
enum class BackendDeviceKind : std::uint32_t {
  Unknown = MF_BACKEND_DEVICE_KIND_UNKNOWN,
  Cpu = MF_BACKEND_DEVICE_KIND_CPU,
  Gpu = MF_BACKEND_DEVICE_KIND_GPU,
  Fpga = MF_BACKEND_DEVICE_KIND_FPGA,
  Npu = MF_BACKEND_DEVICE_KIND_NPU,
};
enum class BackendTargetArch : std::uint32_t {
  Generic = MF_BACKEND_ARCH_GENERIC,
  X86_64 = MF_BACKEND_ARCH_X86_64,
  Arm64 = MF_BACKEND_ARCH_ARM64,
  Riscv64 = MF_BACKEND_ARCH_RISCV64,
  AmdRdna3 = MF_BACKEND_ARCH_AMD_RDNA3,
  NvidiaCuda = MF_BACKEND_ARCH_NVIDIA_CUDA,
  VulkanSpirv = MF_BACKEND_ARCH_VULKAN_SPIRV,
  Fpga = MF_BACKEND_ARCH_FPGA,
};
struct BackendPluginDescriptor {
  std::string backend_id;
  BackendClass backend_class = BackendClass::Unknown;
  BackendDeviceKind device_kind = BackendDeviceKind::Unknown;
  BackendTargetArch target_arch = BackendTargetArch::Generic;
  std::uint32_t argument_format = MF_BACKEND_ARG_FORMAT_PACKED_48B;
  std::uint64_t artifact_formats = 0;
};
class BackendInstance;
// A trusted, explicitly chosen backend library. No directory scanning,
// implicit device selection or process-wide singleton.
class BackendPlugin final : public std::enable_shared_from_this<BackendPlugin> {
public:
  static std::shared_ptr<BackendPlugin>
  load(const std::string& path, std::uint64_t required_capabilities, std::string& diagnostic);
  // The static table and its function code must have process lifetime.
  static std::shared_ptr<BackendPlugin>
  builtin(const mf_backend_api_v1*, std::uint64_t required_capabilities, std::string& diagnostic);
  ~BackendPlugin();
  BackendPlugin(const BackendPlugin&) = delete;
  BackendPlugin& operator=(const BackendPlugin&) = delete;
  [[nodiscard]] const mf_backend_api_v1& api() const noexcept;
  [[nodiscard]] std::optional<BackendPluginDescriptor> descriptor() const;
  [[nodiscard]] std::shared_ptr<BackendInstance> create(mf_backend_host_api_v1 host,
                                                        std::string& diagnostic);

private:
  BackendPlugin(void*, const mf_backend_api_v1*);
  void* library_;
  const mf_backend_api_v1* api_;
  friend class BackendInstance;
};
// Retain this shared owner in each context/module/in-flight resource wrapper.
// The supplied host_context and extensions must outlive the instance.
class BackendInstance final {
public:
  ~BackendInstance();
  BackendInstance(const BackendInstance&) = delete;
  BackendInstance& operator=(const BackendInstance&) = delete;
  [[nodiscard]] const mf_backend_api_v1& api() const noexcept;
  [[nodiscard]] mf_backend_instance_v1 handle() const noexcept { return instance_; }

private:
  BackendInstance(std::shared_ptr<BackendPlugin>, mf_backend_host_api_v1);
  std::shared_ptr<BackendPlugin> plugin_;
  mf_backend_host_api_v1 host_;
  mf_backend_instance_v1 instance_ = 0;
  bool created_ = false;
  friend class BackendPlugin;
};
} // namespace metaflux::runtime
