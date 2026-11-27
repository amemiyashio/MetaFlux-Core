#include "metaflux/runtime/backend_plugin.hpp"
#include <cstring>
#include <dlfcn.h>
namespace metaflux::runtime {
namespace {
bool validate(const mf_backend_api_v1* api, std::uint64_t required, std::string& diagnostic) {
  if (mf_backend_api_validate_v1(api, sizeof(mf_backend_api_v1), required) != MF_BACKEND_SUCCESS) {
    diagnostic = "backend ABI version, table size or required capability mismatch";
    return false;
  }
  if (!api->create_instance || !api->destroy_instance || !api->enumerate_devices) {
    diagnostic = "backend instance/device callbacks missing";
    return false;
  }
  const auto caps = api->header.capabilities;
  const bool launch = (caps & MF_BACKEND_CAP_LAUNCH) != 0;
  const bool copy = (caps & MF_BACKEND_CAP_COPY) != 0;
  const bool events = (caps & MF_BACKEND_CAP_EVENTS) != 0;
  if (((launch || copy || events) && (!api->create_context || !api->destroy_context)) ||
      ((launch || copy) && (!api->create_queue || !api->destroy_queue || !api->allocate_memory ||
                            !api->free_memory || !api->synchronize_queue)) ||
      (launch && (!api->load_module || !api->unload_module || !api->submit)) ||
      (copy && !api->copy) ||
      (events &&
       (!api->create_event || !api->destroy_event || !api->query_event || !api->wait_event)) ||
      ((caps & MF_BACKEND_CAP_COMPILE) && !api->compile) ||
      ((caps & MF_BACKEND_CAP_CANCELLATION) && !api->cancel_queue) ||
      ((caps & MF_BACKEND_CAP_METRICS) && !api->read_metrics) ||
      ((caps & MF_BACKEND_CAP_POLICY) && !api->set_policy)) {
    diagnostic = "backend advertised capability has incomplete callbacks";
    return false;
  }
  return true;
}
} // namespace
BackendPlugin::BackendPlugin(void* library, const mf_backend_api_v1* api)
    : library_(library), api_(api) {}
BackendPlugin::~BackendPlugin() {
  if (library_)
    dlclose(library_);
}
const mf_backend_api_v1& BackendPlugin::api() const noexcept { return *api_; }
std::optional<BackendPluginDescriptor> BackendPlugin::descriptor() const {
  const auto* ext = mf_backend_find_descriptor_v1(api_);
  if (ext == nullptr)
    return std::nullopt;
  BackendPluginDescriptor desc;
  const std::size_t len = ::strnlen(reinterpret_cast<const char*>(ext->backend_id),
                                    sizeof(ext->backend_id));
  desc.backend_id.assign(reinterpret_cast<const char*>(ext->backend_id), len);
  switch (ext->backend_class) {
  case MF_BACKEND_CLASS_NATIVE_HARDWARE:
    desc.backend_class = BackendClass::NativeHardware;
    break;
  case MF_BACKEND_CLASS_PORTABLE_API:
    desc.backend_class = BackendClass::PortableApi;
    break;
  case MF_BACKEND_CLASS_HOST_REFERENCE:
    desc.backend_class = BackendClass::HostReference;
    break;
  default:
    desc.backend_class = BackendClass::Unknown;
    break;
  }
  switch (ext->device_kind) {
  case MF_BACKEND_DEVICE_KIND_CPU:
    desc.device_kind = BackendDeviceKind::Cpu;
    break;
  case MF_BACKEND_DEVICE_KIND_GPU:
    desc.device_kind = BackendDeviceKind::Gpu;
    break;
  case MF_BACKEND_DEVICE_KIND_FPGA:
    desc.device_kind = BackendDeviceKind::Fpga;
    break;
  case MF_BACKEND_DEVICE_KIND_NPU:
    desc.device_kind = BackendDeviceKind::Npu;
    break;
  default:
    desc.device_kind = BackendDeviceKind::Unknown;
    break;
  }
  switch (ext->target_arch) {
  case MF_BACKEND_ARCH_X86_64:
    desc.target_arch = BackendTargetArch::X86_64;
    break;
  case MF_BACKEND_ARCH_ARM64:
    desc.target_arch = BackendTargetArch::Arm64;
    break;
  case MF_BACKEND_ARCH_RISCV64:
    desc.target_arch = BackendTargetArch::Riscv64;
    break;
  case MF_BACKEND_ARCH_AMD_RDNA3:
    desc.target_arch = BackendTargetArch::AmdRdna3;
    break;
  case MF_BACKEND_ARCH_NVIDIA_CUDA:
    desc.target_arch = BackendTargetArch::NvidiaCuda;
    break;
  case MF_BACKEND_ARCH_VULKAN_SPIRV:
    desc.target_arch = BackendTargetArch::VulkanSpirv;
    break;
  case MF_BACKEND_ARCH_FPGA:
    desc.target_arch = BackendTargetArch::Fpga;
    break;
  default:
    desc.target_arch = BackendTargetArch::Generic;
    break;
  }
  desc.argument_format = ext->argument_format;
  desc.artifact_formats = ext->artifact_formats;
  return desc;
}
std::shared_ptr<BackendPlugin> BackendPlugin::builtin(const mf_backend_api_v1* api,
                                                      std::uint64_t required,
                                                      std::string& diagnostic) {
  diagnostic.clear();
  if (!validate(api, required, diagnostic))
    return {};
  return std::shared_ptr<BackendPlugin>(new BackendPlugin(nullptr, api));
}
std::shared_ptr<BackendPlugin> BackendPlugin::load(const std::string& path, std::uint64_t required,
                                                   std::string& diagnostic) {
  diagnostic.clear();
  if (path.empty()) {
    diagnostic = "empty backend plugin path";
    return {};
  }
  void* library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    const char* error = dlerror();
    diagnostic = error ? error : "dlopen failed";
    return {};
  }
  dlerror();
  auto entry = reinterpret_cast<mf_backend_get_api_v1_fn>(dlsym(library, "mf_backend_get_api_v1"));
  const char* error = dlerror();
  if (error || !entry) {
    diagnostic = error ? error : "missing mf_backend_get_api_v1";
    dlclose(library);
    return {};
  }
  const auto* api = entry();
  if (!validate(api, required, diagnostic)) {
    dlclose(library);
    return {};
  }
  return std::shared_ptr<BackendPlugin>(new BackendPlugin(library, api));
}
BackendInstance::BackendInstance(std::shared_ptr<BackendPlugin> plugin, mf_backend_host_api_v1 host)
    : plugin_(std::move(plugin)), host_(host) {}
BackendInstance::~BackendInstance() {
  if (created_)
    plugin_->api_->destroy_instance(instance_);
}
const mf_backend_api_v1& BackendInstance::api() const noexcept { return *plugin_->api_; }
std::shared_ptr<BackendInstance> BackendPlugin::create(mf_backend_host_api_v1 host,
                                                       std::string& diagnostic) {
  diagnostic.clear();
  if (host.abi_version != MF_BACKEND_ABI_VERSION_1 || host.struct_size < sizeof(host)) {
    diagnostic = "invalid host API";
    return {};
  }
  auto owner = std::shared_ptr<BackendInstance>(new BackendInstance(shared_from_this(), host));
  const auto status = api_->create_instance(&owner->host_, &owner->instance_);
  if (status != MF_BACKEND_SUCCESS) {
    diagnostic = "backend instance creation failed: " + std::to_string(status);
    return {};
  }
  owner->created_ = true;
  return owner;
}
} // namespace metaflux::runtime
