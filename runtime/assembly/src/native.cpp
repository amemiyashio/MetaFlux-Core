#include "metaflux/compiler/ir/kernel_ir.hpp"
#include "metaflux/runtime/assembly.hpp"
#include "metaflux/hal/binding/execution.h"
#if METAFLUX_RUNTIME_AMD
#include "metaflux/compiler/ir/compute.hpp"
#include "metaflux/compute/engines/amd_rdna3/worker.hpp"
#include "metaflux/hal/gpu/amd_kfd/session.hpp"
#endif
#if METAFLUX_RUNTIME_VULKAN
#include "metaflux/compiler/targets/vulkan/lowering.hpp"
#include "metaflux/compute/engines/vulkan/worker.hpp"
#endif
#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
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
  static constexpr std::size_t kStackViews = 16U;
  static_assert(std::is_trivially_destructible_v<backend::vulkan::VulkanLaunchBuffer>);
  static_assert(std::is_trivially_destructible_v<backend::vulkan::VulkanBdaTablePatch>);
  struct alignas(backend::vulkan::VulkanLaunchBuffer) RawLaunchViewSlot {
    std::byte bytes[sizeof(backend::vulkan::VulkanLaunchBuffer)];
  };
  struct alignas(backend::vulkan::VulkanBdaTablePatch) RawBdaPatchSlot {
    std::byte bytes[sizeof(backend::vulkan::VulkanBdaTablePatch)];
  };

  std::shared_ptr<backend::vulkan::VulkanExecutionRoute> route_;
  std::unique_ptr<backend::vulkan::VulkanKernelModule> module_;
  bool elementwise_count_bound_ = false;
  bool uses_y_axis_ = false;
  bool accepts_f64_scalars_ = false;
  std::uint32_t binding_count_ = 0U;
  std::array<std::uint8_t, backend::vulkan::kMaxBindingArguments> binding_sources_{};
  std::array<std::uint8_t, backend::vulkan::kMaxBindingArguments> binding_roles_{};

  LaunchResult make_result(mf_shared_status_v1 status = MF_SHARED_SYSTEM_ERROR) const {
    return LaunchResult{
        .status = status,
        .backend = backend(),
        .memory_active = false,
        .executor_name = "vulkan-native",
        .diagnostic = {},
        .async_ticket = 0U,
    };
  }

  static std::uint32_t dispatch_threads_for(const LaunchRequest& request) noexcept {
    const auto d = request.dimensions;
    const std::uint64_t threads = static_cast<std::uint64_t>(d.grid_x) * d.block_x;
    return threads > 0U ? static_cast<std::uint32_t>(threads) : request.element_count;
  }

  bool resolve_launch_views(const LaunchRequest& request,
                            std::array<RawLaunchViewSlot, kStackViews>& stack_views,
                            std::vector<backend::vulkan::VulkanLaunchBuffer>& heap_views,
                            std::span<const backend::vulkan::VulkanLaunchBuffer>& out_views,
                            std::string& out_diagnostic) const {
    out_views = request.buffers;
    if (!request.has_device_buffers) {
      return true;
    }
    const std::size_t arg_count = request.arguments.size();
    auto* dst_views = reinterpret_cast<backend::vulkan::VulkanLaunchBuffer*>(stack_views.data());
    if (arg_count > kStackViews) {
      heap_views.resize(arg_count);
      dst_views = heap_views.data();
    }
    for (std::size_t i = 0U; i < arg_count; ++i) {
      if (const auto* dev_buf = std::get_if<backend::DeviceBufferArgument>(&request.arguments[i])) {
        void* ptr = nullptr;
        std::uint64_t total_bytes = 0U;
        if (!route_->lookup_device_buffer(dev_buf->handle, ptr, total_bytes) || ptr == nullptr ||
            dev_buf->byte_count == 0U || dev_buf->offset_bytes > total_bytes ||
            dev_buf->byte_count > total_bytes - dev_buf->offset_bytes) {
          out_diagnostic = "vulkan launch: invalid device buffer argument";
          return false;
        }
        ::new (static_cast<void*>(&dst_views[i])) backend::vulkan::VulkanLaunchBuffer{
            static_cast<std::byte*>(ptr) + dev_buf->offset_bytes,
            static_cast<std::size_t>(dev_buf->byte_count), dev_buf->writable, 0};
      } else {
        ::new (static_cast<void*>(&dst_views[i]))
            backend::vulkan::VulkanLaunchBuffer(request.buffers[i]);
      }
    }
    out_views = std::span<const backend::vulkan::VulkanLaunchBuffer>(dst_views, arg_count);
    return true;
  }

public:
  VulkanCall(std::shared_ptr<backend::vulkan::VulkanExecutionRoute> route,
             std::unique_ptr<backend::vulkan::VulkanKernelModule> module,
             bool elementwise_count_bound, bool uses_y_axis, bool accepts_f64_scalars,
             std::uint32_t binding_count,
             const std::array<std::uint8_t, backend::vulkan::kMaxBindingArguments>& binding_sources,
             const std::array<std::uint8_t, backend::vulkan::kMaxBindingArguments>& binding_roles)
      : route_(std::move(route)),
        module_(std::move(module)),
        elementwise_count_bound_(elementwise_count_bound),
        uses_y_axis_(uses_y_axis),
        accepts_f64_scalars_(accepts_f64_scalars),
        binding_count_(binding_count),
        binding_sources_(binding_sources),
        binding_roles_(binding_roles) {}
  BackendKind backend() const noexcept override { return BackendKind::Vulkan; }
  bool supports(const LaunchRequest& request) const noexcept override {
    if (request.has_device_buffers) {
      if (!route_ || !route_->ready()) {
        return false;
      }
      for (const auto& arg : request.arguments) {
        if (const auto* dev_buf = std::get_if<backend::DeviceBufferArgument>(&arg)) {
          void* ptr = nullptr;
          std::uint64_t total_bytes = 0U;
          if (!route_->lookup_device_buffer(dev_buf->handle, ptr, total_bytes) || ptr == nullptr ||
              dev_buf->byte_count == 0U || dev_buf->offset_bytes > total_bytes ||
              dev_buf->byte_count > total_bytes - dev_buf->offset_bytes) {
            return false;
          }
        } else if (!accepts_f64_scalars_ &&
                   std::holds_alternative<backend::Float64Argument>(arg)) {
          return false;
        }
      }
    } else if (!request.native_compatible && !accepts_f64_scalars_) {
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
    if (route_ && route_->ready()) {
      const auto& max_wg = route_->max_workgroup_count();
      const std::uint32_t dispatch_threads = dispatch_threads_for(request);
      const std::uint32_t gx =
          (dispatch_threads == 0U) ? 1U : ((dispatch_threads - 1U) / 128U + 1U);
      if (gx > max_wg[0] || d.grid_y > max_wg[1]) {
        return false;
      }
    }
    return true;
  }
  bool supports_bda_table_patches() const noexcept override {
    return route_ && route_->ready() && binding_count_ > 0U &&
           binding_count_ <= backend::vulkan::kMaxBindingArguments;
  }
  LaunchResult launch(const LaunchRequest& request) override {
    LaunchResult result = make_result();
    const std::uint32_t dispatch_threads = dispatch_threads_for(request);

    std::array<RawLaunchViewSlot, kStackViews> stack_views;
    std::vector<backend::vulkan::VulkanLaunchBuffer> heap_views;
    std::span<const backend::vulkan::VulkanLaunchBuffer> launch_views;
    if (!resolve_launch_views(request, stack_views, heap_views, launch_views, result.diagnostic)) {
      result.status = MF_SHARED_INVALID_ARGUMENT;
      return result;
    }

    if (request.mode == backend::LaunchMode::Async ||
        request.mode == backend::LaunchMode::AsyncNoBarrier ||
        request.mode == backend::LaunchMode::AsyncBarrierAll) {
      const std::uint32_t launch_flags =
          (request.mode == backend::LaunchMode::AsyncBarrierAll)
              ? MF_BACKEND_LAUNCH_BARRIER_ALL
              : ((request.mode == backend::LaunchMode::AsyncNoBarrier)
                     ? MF_BACKEND_LAUNCH_NO_BARRIER
                     : 0U);
      backend::vulkan::VulkanAsyncTicket ticket{};
      if (route_->submit_async(*module_, launch_views, dispatch_threads, launch_flags, ticket,
                               result.diagnostic, request.dimensions.grid_y, 1U)) {
        result.async_ticket = ticket.event_handle;
        result.status = MF_SHARED_SUCCESS;
        result.memory_active = true;
        return result;
      }
      result.diagnostic.clear();
    }

    auto frame = route_->prepare_launch(*module_, launch_views, dispatch_threads,
                                        result.diagnostic, request.dimensions.grid_y, 1U);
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
  LaunchResult launch_with_bda_patches(const LaunchRequest& request,
                                       std::span<const BdaTablePatch> bda_patches) override {
    if (bda_patches.empty()) {
      return launch(request);
    }
    LaunchResult result = make_result();
    if (request.mode != backend::LaunchMode::Async &&
        request.mode != backend::LaunchMode::AsyncNoBarrier &&
        request.mode != backend::LaunchMode::AsyncBarrierAll) {
      result.status = MF_SHARED_INVALID_ARGUMENT;
      result.diagnostic = "vulkan bda launch: async mode required";
      return result;
    }
    if (!route_ || !route_->ready() || binding_count_ == 0U ||
        binding_count_ > backend::vulkan::kMaxBindingArguments) {
      result.status = MF_SHARED_INVALID_ARGUMENT;
      result.diagnostic = "vulkan bda launch: execution route or reflection unavailable";
      return result;
    }

    constexpr std::size_t kStackPatches = 64U;
    std::array<RawBdaPatchSlot, kStackPatches> stack_patches;
    std::size_t stack_patch_count = 0U;
    std::vector<backend::vulkan::VulkanBdaTablePatch> heap_patches;
    auto append_patch = [&](const backend::vulkan::VulkanBdaTablePatch& patch) {
      if (heap_patches.empty() && stack_patch_count < kStackPatches) {
        auto* dst = reinterpret_cast<backend::vulkan::VulkanBdaTablePatch*>(
            stack_patches[stack_patch_count++].bytes);
        ::new (static_cast<void*>(dst)) backend::vulkan::VulkanBdaTablePatch(patch);
        return;
      }
      if (heap_patches.empty()) {
        heap_patches.reserve(stack_patch_count + 16U);
        const auto* base = reinterpret_cast<const backend::vulkan::VulkanBdaTablePatch*>(
            stack_patches.data());
        heap_patches.insert(heap_patches.end(), base, base + stack_patch_count);
      }
      heap_patches.push_back(patch);
    };

    for (const auto& patch : bda_patches) {
      if (patch.device_address == 0U || (patch.byte_offset % 4U) != 0U ||
          patch.arg_index >= request.buffers.size() ||
          patch.arg_index >= request.arguments.size() ||
          (!std::holds_alternative<backend::BufferArgument>(request.arguments[patch.arg_index]) &&
           !std::holds_alternative<backend::DeviceBufferArgument>(
               request.arguments[patch.arg_index]))) {
        result.status = MF_SHARED_INVALID_ARGUMENT;
        result.diagnostic = "vulkan bda launch: invalid BDA table patch";
        return result;
      }
      bool matched = false;
      for (std::uint32_t binding = 0U; binding < binding_count_; ++binding) {
        if (binding_sources_[binding] != patch.arg_index) {
          continue;
        }
        if (binding_roles_[binding] == backend::vulkan::kBindingRoleWrite) {
          result.status = MF_SHARED_INVALID_ARGUMENT;
          result.diagnostic = "vulkan bda launch: writable BDA table patch unsupported";
          return result;
        }
        append_patch(
            backend::vulkan::VulkanBdaTablePatch{binding, patch.byte_offset, patch.device_address});
        matched = true;
      }
      if (!matched) {
        result.status = MF_SHARED_INVALID_ARGUMENT;
        result.diagnostic = "vulkan bda launch: BDA table arg_index has no kernel binding";
        return result;
      }
    }

    std::array<RawLaunchViewSlot, kStackViews> stack_views;
    std::vector<backend::vulkan::VulkanLaunchBuffer> heap_views;
    std::span<const backend::vulkan::VulkanLaunchBuffer> launch_views;
    if (!resolve_launch_views(request, stack_views, heap_views, launch_views, result.diagnostic)) {
      result.status = MF_SHARED_INVALID_ARGUMENT;
      return result;
    }

    const std::span<const backend::vulkan::VulkanBdaTablePatch> translated_patches =
        heap_patches.empty()
            ? std::span<const backend::vulkan::VulkanBdaTablePatch>(
                  reinterpret_cast<const backend::vulkan::VulkanBdaTablePatch*>(
                      stack_patches.data()),
                  stack_patch_count)
            : std::span<const backend::vulkan::VulkanBdaTablePatch>(heap_patches);
    const std::uint32_t launch_flags =
        (request.mode == backend::LaunchMode::AsyncBarrierAll)
            ? MF_BACKEND_LAUNCH_BARRIER_ALL
            : ((request.mode == backend::LaunchMode::AsyncNoBarrier)
                   ? MF_BACKEND_LAUNCH_NO_BARRIER
                   : 0U);
    backend::vulkan::VulkanAsyncTicket ticket{};
    if (route_->submit_async_with_bda_table(*module_, launch_views, dispatch_threads_for(request),
                                            launch_flags, translated_patches, ticket,
                                            result.diagnostic, request.dimensions.grid_y, 1U)) {
      result.async_ticket = ticket.event_handle;
      result.status = MF_SHARED_SUCCESS;
      result.memory_active = true;
      return result;
    }
    // Never fall back to synchronous prepare_launch with unpatched caller memory.
    result.status = MF_SHARED_DEVICE_LOST;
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
  mf_shared_status_v1 register_host_buffer(void* host_ptr, std::uint64_t byte_count,
                                           backend::DeviceBufferInfo& out_info) override {
    out_info = {};
    if (host_ptr == nullptr || byte_count == 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (!route_) {
      route_ = backend::vulkan::create_vulkan_execution_route();
    }
    if (!route_ || !route_->ready()) {
      return MF_SHARED_NOT_SUPPORTED;
    }
    std::uint64_t handle = 0U;
    std::uint64_t device_addr = 0U;
    if (!route_->register_host_buffer(host_ptr, byte_count, handle, device_addr)) {
      return MF_SHARED_NOT_SUPPORTED;
    }
    out_info.handle = handle;
    out_info.byte_count = byte_count;
    out_info.mapped_ptr = host_ptr;
    out_info.device_address = device_addr;
    return MF_SHARED_SUCCESS;
  }
  void unregister_host_buffer(std::uint64_t handle) noexcept override {
    if (route_) {
      route_->unregister_host_buffer(handle);
    }
  }
  mf_shared_status_v1 upload_device_buffer(std::uint64_t dst_handle, std::uint64_t dst_offset,
                                           const void* src_host,
                                           std::uint64_t byte_count) override {
    if (!route_ || !route_->ready()) {
      return MF_SHARED_NOT_SUPPORTED;
    }
    if (dst_handle == 0U || src_host == nullptr || byte_count == 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    void* mapped = nullptr;
    std::uint64_t total_bytes = 0U;
    if (!route_->lookup_device_buffer(dst_handle, mapped, total_bytes) || mapped == nullptr ||
        dst_offset > total_bytes || byte_count > total_bytes - dst_offset) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (!route_->synchronize()) {
      return MF_SHARED_DEVICE_LOST;
    }
    std::memcpy(static_cast<std::uint8_t*>(mapped) + dst_offset, src_host,
                static_cast<std::size_t>(byte_count));
    return MF_SHARED_SUCCESS;
  }
  mf_shared_status_v1 download_device_buffer(std::uint64_t src_handle, std::uint64_t src_offset,
                                             void* dst_host,
                                             std::uint64_t byte_count) override {
    if (!route_ || !route_->ready()) {
      return MF_SHARED_NOT_SUPPORTED;
    }
    if (src_handle == 0U || dst_host == nullptr || byte_count == 0U) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    void* mapped = nullptr;
    std::uint64_t total_bytes = 0U;
    if (!route_->lookup_device_buffer(src_handle, mapped, total_bytes) || mapped == nullptr ||
        src_offset > total_bytes || byte_count > total_bytes - src_offset) {
      return MF_SHARED_INVALID_ARGUMENT;
    }
    if (!route_->synchronize()) {
      return MF_SHARED_DEVICE_LOST;
    }
    std::memcpy(dst_host, static_cast<const std::uint8_t*>(mapped) + src_offset,
                static_cast<std::size_t>(byte_count));
    return MF_SHARED_SUCCESS;
  }
  mf_shared_status_v1 flush_provider() override {
    if (!route_ || !route_->ready()) {
      return MF_SHARED_SUCCESS;
    }
    std::string diagnostic;
    return route_->flush_async(diagnostic) ? MF_SHARED_SUCCESS : MF_SHARED_DEVICE_LOST;
  }
  mf_shared_status_v1 synchronize_provider() override {
    if (!route_ || !route_->ready()) {
      return MF_SHARED_SUCCESS;
    }
    return route_->synchronize() ? MF_SHARED_SUCCESS : MF_SHARED_DEVICE_LOST;
  }
  mf_shared_status_v1 poll_async_ticket(std::uint64_t ticket_handle,
                                        bool& out_complete) override {
    out_complete = true;
    if (!route_ || !route_->ready() || ticket_handle == 0U) {
      return MF_SHARED_SUCCESS;
    }
    const backend::vulkan::VulkanAsyncTicket ticket{ticket_handle, 0U};
    return route_->poll_ticket(ticket, out_complete) ? MF_SHARED_SUCCESS
                                                     : MF_SHARED_INVALID_ARGUMENT;
  }
  mf_shared_status_v1 wait_async_ticket(std::uint64_t ticket_handle,
                                        std::uint64_t timeout_ns) override {
    if (!route_ || !route_->ready() || ticket_handle == 0U) {
      return MF_SHARED_SUCCESS;
    }
    const backend::vulkan::VulkanAsyncTicket ticket{ticket_handle, 0U};
    return route_->wait_ticket(ticket, timeout_ns) ? MF_SHARED_SUCCESS : MF_SHARED_TIMEOUT;
  }
  std::unique_ptr<PreparedCall> prepare(const PrepareRequest& request) override {
    if (!route_)
      route_ = backend::vulkan::create_vulkan_execution_route();
    if (!route_)
      return {};
    backend::vulkan::SpirvLoweredModule lowered;
    const std::string_view kname = request.program.name;
    const bool wave32_d1024 =
        kname == "metaflux_general_layernorm_f32_d1024" ||
        kname == "metaflux_general_layernorm_f16_d1024" ||
        kname == "metaflux_general_layernorm_bf16_d1024" ||
        kname == "metaflux_general_norm_bwd_f32_d1024" ||
        kname == "metaflux_general_norm_bwd_f16_d1024" ||
        kname == "metaflux_general_norm_bwd_bf16_d1024";
    const std::array<std::uint32_t, 3> wg_size =
        wave32_d1024 ? std::array<std::uint32_t, 3>{32U, 1U, 1U}
                     : std::array<std::uint32_t, 3>{128U, 1U, 1U};
    const auto status =
        backend::vulkan::lower_kernel(request.program, route_->profile(), wg_size, &lowered);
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
    const std::uint32_t binding_count = lowered.reflection.argument_count;
    const auto binding_sources = lowered.reflection.argument_sources;
    const auto binding_roles = lowered.reflection.argument_roles;
    backend::vulkan::VulkanProgram program{std::move(lowered.entry_point), lowered.requirements,
                                           std::move(lowered.reflection),
                                           std::move(lowered.spirv_binary)};
    std::string diagnostic;
    auto module = route_->prepare(program, diagnostic);
    if (!module)
      return {};
    return std::make_unique<VulkanCall>(route_, std::move(module), elementwise_count_bound,
                                        uses_y_axis, accepts_f64_scalars, binding_count,
                                        binding_sources, binding_roles);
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
