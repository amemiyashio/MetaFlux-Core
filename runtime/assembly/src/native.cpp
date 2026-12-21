#include "metaflux/compiler/kernel_ir.hpp"
#include "metaflux/runtime/assembly.hpp"
#include "metaflux/runtime/execution.h"
#if METAFLUX_RUNTIME_AMD
#include "metaflux/compiler/compute.hpp"
#include "metaflux/compute/amd/rdna3/worker.hpp"
#include "metaflux/execution/amd/kfd/session.hpp"
#endif
#if METAFLUX_RUNTIME_VULKAN
#include "metaflux/backend/vulkan_lowering.hpp"
#include "metaflux/backend/vulkan_worker.hpp"
#endif
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
namespace metaflux::runtime {
namespace {
#if METAFLUX_RUNTIME_AMD
class AmdCall final : public PreparedCall {
  std::shared_ptr<compute::amd_rdna3::ExecutionRoute> route_;
  std::unique_ptr<compute::amd_rdna3::KernelModule> module_;
  std::optional<mf_compute_semantic_v1> semantic_;

public:
  AmdCall(std::shared_ptr<compute::amd_rdna3::ExecutionRoute> route,
          std::unique_ptr<compute::amd_rdna3::KernelModule> module,
          std::optional<mf_compute_semantic_v1> semantic)
      : route_(std::move(route)), module_(std::move(module)), semantic_(semantic) {}
  BackendKind backend() const noexcept override { return BackendKind::AmdgpuRdna3KfdDirect; }
  bool supports(const LaunchRequest& request) const noexcept override {
    if (request.has_device_buffers)
      return false;
    const auto d = request.dimensions;
    const std::uint32_t grid[3] = {d.grid_x, d.grid_y, 1}, block[3] = {d.block_x, d.block_y, 1};
    return request.native_compatible && (!semantic_ || mf_compute_semantic_launch_compatible(
                                                           &*semantic_, request.buffers.data(),
                                                           request.buffers.size(), grid, block));
  }
  LaunchResult launch(const LaunchRequest& request) override {
    LaunchResult result;
    result.backend = backend();
    result.executor_name = "amd-native";
    const auto d = request.dimensions;
    result.status = route_->launch(*module_, request.buffers, request.element_count, d.grid_x,
                                   d.grid_y, 1, d.block_x, d.block_y, 1, result.diagnostic)
                        ? MF_SHARED_SUCCESS
                        : MF_SHARED_DEVICE_LOST;
    result.memory_active = result.ok();
    return result;
  }
};
class AmdProvider final : public Provider {
  std::shared_ptr<compute::amd_rdna3::ExecutionRoute> route_;

public:
  ProviderDescriptor descriptor() const override {
    return {"amd-rdna3", provider_interface_version, Program | MathematicalOperation};
  }
  std::unique_ptr<PreparedCall> prepare(const PrepareRequest& request) override {
    if (!route_) {
      const char* enabled = std::getenv("METAFLUX_AMDGPU_NATIVE_EXECUTION");
      if (enabled && (enabled[0] == '0' || enabled[0] == 'N' || enabled[0] == 'n'))
        return {};
      auto owner = std::make_shared<execution::amd_kfd::Session>();
      if (!owner->ready())
        return {};
      route_ = std::make_shared<compute::amd_rdna3::ExecutionRoute>(std::move(owner));
    }
    std::string diagnostic;
    std::optional<mf_compute_semantic_v1> semantic;
    std::unique_ptr<compute::amd_rdna3::KernelModule> module;
    if (request.operation)
      module = route_->prepare(request.program.name, request.operation, diagnostic);
    else {
      semantic = compiler::recognize_compute(request.program);
      if (semantic)
        module = route_->prepare(*semantic, diagnostic);
    }
    if (!module)
      return {};
    return std::make_unique<AmdCall>(route_, std::move(module), semantic);
  }
};
#endif
#if METAFLUX_RUNTIME_VULKAN
class VulkanCall final : public PreparedCall {
  std::shared_ptr<backend::vulkan::VulkanExecutionRoute> route_;
  std::unique_ptr<backend::vulkan::VulkanKernelModule> module_;
  bool elementwise_count_bound_ = false;
  bool uses_y_axis_ = false;
  bool accepts_f64_scalars_ = false;

public:
  VulkanCall(std::shared_ptr<backend::vulkan::VulkanExecutionRoute> route,
             std::unique_ptr<backend::vulkan::VulkanKernelModule> module,
             bool elementwise_count_bound, bool uses_y_axis, bool accepts_f64_scalars)
      : route_(std::move(route)),
        module_(std::move(module)),
        elementwise_count_bound_(elementwise_count_bound),
        uses_y_axis_(uses_y_axis),
        accepts_f64_scalars_(accepts_f64_scalars) {}
  BackendKind backend() const noexcept override { return BackendKind::Vulkan; }
  bool supports(const LaunchRequest& request) const noexcept override {
    if (request.has_device_buffers || (!request.native_compatible && !accepts_f64_scalars_)) {
      return false;
    }
    const auto d = request.dimensions;
    if (d.grid_x == 0U || d.block_x == 0U || d.grid_y == 0U || d.block_y == 0U) {
      return false;
    }
    if (uses_y_axis_ && (d.grid_y != 1U || d.block_y != 1U)) {
      return false;
    }
    const std::uint64_t threads = static_cast<std::uint64_t>(d.grid_x) * d.block_x;
    if (threads > UINT32_MAX) {
      return false;
    }
    if (elementwise_count_bound_ && request.element_count > 0U && threads < request.element_count) {
      return false;
    }
    return true;
  }
  LaunchResult launch(const LaunchRequest& request) override {
    LaunchResult result;
    result.backend = backend();
    result.executor_name = "vulkan-native";
    const auto d = request.dimensions;
    const std::uint64_t threads = static_cast<std::uint64_t>(d.grid_x) * d.block_x;
    const std::uint32_t dispatch_threads =
        threads > 0U ? static_cast<std::uint32_t>(threads) : request.element_count;
    auto frame =
        route_->prepare_launch(*module_, request.buffers, dispatch_threads, result.diagnostic);
    mf_runtime_execution execution{};
    const auto binding = frame ? frame->binding() : mf_backend_binding_v1{};
    const auto launch = frame ? frame->request() : mf_backend_launch_v1{};
    const bool completed =
        frame && mf_runtime_execution_bind(&execution, &binding) == MF_BACKEND_SUCCESS &&
        mf_runtime_submit(&execution, &launch, frame->event()) == MF_BACKEND_SUCCESS &&
        mf_runtime_wait(&execution, frame->event(), UINT64_C(10000000000)) == MF_BACKEND_SUCCESS &&
        frame->complete(result.diagnostic);
    result.status = completed ? MF_SHARED_SUCCESS : MF_SHARED_DEVICE_LOST;
    result.memory_active = completed;
    return result;
  }
};
class VulkanProvider final : public Provider {
  std::shared_ptr<backend::vulkan::VulkanExecutionRoute> route_;

public:
  ProviderDescriptor descriptor() const override {
    return {"vulkan", provider_interface_version, Program | MathematicalOperation};
  }
  mf_shared_status_v1 allocate_device_buffer(std::uint64_t byte_count, std::uint64_t alignment,
                                             std::uint32_t memory_flags,
                                             backend::DeviceBufferInfo& out_info) override {
    (void)memory_flags;
    out_info = {};
    if (byte_count == 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (!route_) {
      route_ = backend::vulkan::create_vulkan_execution_route();
    }
    if (!route_ || !route_->ready()) {
      return MF_SHARED_NOT_SUPPORTED;
    }
    std::uint64_t handle = 0U;
    void* mapped_ptr = nullptr;
    std::uint64_t device_addr = 0U;
    if (!route_->allocate_device_buffer(byte_count, alignment, handle, mapped_ptr, device_addr)) {
      return MF_SHARED_NOT_SUPPORTED;
    }
    out_info.handle = handle;
    out_info.byte_count = byte_count;
    out_info.mapped_ptr = mapped_ptr;
    out_info.device_address = device_addr;
    return MF_SHARED_SUCCESS;
  }
  void free_device_buffer(std::uint64_t handle) noexcept override {
    if (route_) {
      route_->free_device_buffer(handle);
    }
  }
  std::unique_ptr<PreparedCall> prepare(const PrepareRequest& request) override {
    if (!route_)
      route_ = backend::vulkan::create_vulkan_execution_route();
    if (!route_)
      return {};
    backend::vulkan::SpirvLoweredModule lowered;
    const auto status =
        backend::vulkan::lower_kernel(request.program, route_->profile(), {128, 1, 1}, &lowered);
    if (status.status != backend::vulkan::LoweringStatus::success)
      return {};
    const bool elementwise_count_bound =
        lowered.reflection.argument_count == 4U &&
        lowered.reflection.argument_roles[2] == backend::vulkan::kBindingRoleWrite &&
        lowered.reflection.argument_roles[3] == backend::vulkan::kBindingRoleScalar &&
        lowered.reflection.argument_sources[3] == 3U;
    bool uses_y_axis = false;
    for (const auto& op : request.program.operations) {
      if (op.opcode == compiler::Opcode::MoveSpecialU32) {
        const auto sp = static_cast<compiler::SpecialRegister>(op.attribute);
        if (sp == compiler::SpecialRegister::ThreadIdY ||
            sp == compiler::SpecialRegister::BlockIdY ||
            sp == compiler::SpecialRegister::BlockDimY ||
            sp == compiler::SpecialRegister::GridDimY) {
          uses_y_axis = true;
          break;
        }
      }
    }
    bool accepts_f64_scalars = false;
    for (const auto& param : request.program.parameters) {
      if (param.kind == compiler::ParameterKind::ScalarF64) {
        accepts_f64_scalars = true;
        break;
      }
    }
    backend::vulkan::VulkanProgram program{std::move(lowered.entry_point), lowered.requirements,
                                           std::move(lowered.reflection),
                                           std::move(lowered.spirv_binary)};
    std::string diagnostic;
    auto module = route_->prepare(program, diagnostic);
    if (!module)
      return {};
    return std::make_unique<VulkanCall>(route_, std::move(module), elementwise_count_bound,
                                        uses_y_axis, accepts_f64_scalars);
  }
};
#endif
} // namespace
std::shared_ptr<Provider> make_amd_provider() {
#if METAFLUX_RUNTIME_AMD
  return std::make_shared<AmdProvider>();
#else
  return {};
#endif
}
std::shared_ptr<Provider> make_vulkan_provider() {
#if METAFLUX_RUNTIME_VULKAN
  return std::make_shared<VulkanProvider>();
#else
  return {};
#endif
}
ProviderRegistry make_default_registry() {
  const char* plugin_list = std::getenv("METAFLUX_BACKEND_PLUGINS");
  if (plugin_list != nullptr && plugin_list[0] != '\0') {
    const char* strict_env = std::getenv("METAFLUX_BACKEND_PLUGINS_STRICT");
    const bool strict =
        strict_env != nullptr && (strict_env[0] == '1' || strict_env[0] == 'Y' || strict_env[0] == 'y');
    std::vector<PluginProviderOptions> specs;
    std::string raw(plugin_list);
    std::size_t start = 0U;
    while (start <= raw.size()) {
      const std::size_t sep = raw.find(':', start);
      const std::size_t len = (sep == std::string::npos) ? (raw.size() - start) : (sep - start);
      if (len > 0U) {
        PluginProviderOptions opt;
        opt.library_path = raw.substr(start, len);
        opt.optional = !strict;
        specs.push_back(std::move(opt));
      }
      if (sep == std::string::npos)
        break;
      start = sep + 1U;
    }
    std::string diagnostic;
    auto configured = make_registry_from_plugins(specs, diagnostic, !strict);
    if (!configured.has_value())
      throw std::runtime_error("METAFLUX_BACKEND_PLUGINS failed: " + diagnostic);
    return std::move(*configured);
  }

  ProviderRegistry registry;
  std::string diagnostic;
  auto add = [&](std::shared_ptr<Provider> provider) {
    if (!registry.add(std::move(provider), diagnostic))
      throw std::logic_error(diagnostic);
  };
  if (auto amd = make_amd_provider())
    add(std::move(amd));
  if (auto vulkan = make_vulkan_provider())
    add(std::move(vulkan));
  add(make_cpu_provider());
  return registry;
}
} // namespace metaflux::runtime
