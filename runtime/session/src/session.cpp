#include "metaflux/runtime/session.hpp"
#include <array>
#include <atomic>
#include <cstddef>
#include <new>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>
namespace metaflux::runtime {
DeviceBuffer::DeviceBuffer(std::shared_ptr<Provider> provider,
                           backend::DeviceBufferInfo info, bool host_registered) noexcept
    : provider_(std::move(provider)), info_(info), host_registered_(host_registered) {}
DeviceBuffer::~DeviceBuffer() { reset(); }
DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : provider_(std::move(other.provider_)),
      info_(other.info_),
      host_registered_(other.host_registered_) {
  other.info_ = {};
  other.host_registered_ = false;
}
DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
  if (this != &other) {
    reset();
    provider_ = std::move(other.provider_);
    info_ = other.info_;
    host_registered_ = other.host_registered_;
    other.info_ = {};
    other.host_registered_ = false;
  }
  return *this;
}
void DeviceBuffer::reset() noexcept {
  if (provider_ && info_.handle != 0U) {
    if (host_registered_) {
      provider_->unregister_host_buffer(info_.handle);
    } else {
      provider_->free_device_buffer(info_.handle);
    }
  }
  provider_.reset();
  info_ = {};
  host_registered_ = false;
}
mf_shared_status_v1 DeviceBuffer::upload(const void* src_host, std::uint64_t byte_count,
                                         std::uint64_t dst_offset) {
  if (!valid() || src_host == nullptr || byte_count == 0U || dst_offset > info_.byte_count ||
      byte_count > info_.byte_count - dst_offset) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  return provider_->upload_device_buffer(info_.handle, dst_offset, src_host, byte_count);
}
mf_shared_status_v1 DeviceBuffer::download(void* dst_host, std::uint64_t byte_count,
                                           std::uint64_t src_offset) const {
  if (!valid() || dst_host == nullptr || byte_count == 0U || src_offset > info_.byte_count ||
      byte_count > info_.byte_count - src_offset) {
    return MF_SHARED_INVALID_ARGUMENT;
  }
  return provider_->download_device_buffer(info_.handle, src_offset, dst_host, byte_count);
}
struct Kernel::State {
  struct Candidate {
    // Destroy prepared code/state before its provider owner.
    std::shared_ptr<Provider> owner;
    std::unique_ptr<PreparedCall> call;
  };
  std::vector<Candidate> candidates;
  std::uint64_t owner = 0;
};
struct Session::State {
  ProviderRegistry providers;
  std::uint64_t generation;
  explicit State(const ProviderRegistry& registry) : providers(registry) {
    static std::atomic<std::uint64_t> next{1};
    generation = next.fetch_add(1, std::memory_order_relaxed);
  }
};
Kernel::Kernel() : state_(std::make_unique<State>()) {}
Kernel::~Kernel() = default;
BackendKind Kernel::preferred_backend() const noexcept {
  return state_->candidates.front().call->backend();
}
Session::Session()
    : Session([] {
        ProviderRegistry registry;
        std::string diagnostic;
        (void)registry.add(make_cpu_provider(), diagnostic);
        return registry;
      }()) {}
Session::Session(const ProviderRegistry& registry) : state_(std::make_unique<State>(registry)) {}
Session::~Session() = default;
DeviceBuffer Session::allocate_buffer(std::uint64_t byte_count, std::uint64_t alignment,
                                      std::uint32_t memory_flags) {
  if (byte_count == 0U)
    return {};
  for (const auto& entry : state_->providers.entries_) {
    backend::DeviceBufferInfo info{};
    if (entry.provider->allocate_device_buffer(byte_count, alignment, memory_flags, info) ==
            MF_SHARED_SUCCESS &&
        info.handle != 0U) {
      return DeviceBuffer(entry.provider, info);
    }
  }
  return {};
}
DeviceBuffer Session::allocate_buffer(const Kernel& target, std::uint64_t byte_count,
                                      std::uint64_t alignment, std::uint32_t memory_flags) {
  if (byte_count == 0U || target.state_->owner != state_->generation)
    return {};
  for (const auto& candidate : target.state_->candidates) {
    backend::DeviceBufferInfo info{};
    if (candidate.owner->allocate_device_buffer(byte_count, alignment, memory_flags, info) ==
            MF_SHARED_SUCCESS &&
        info.handle != 0U) {
      return DeviceBuffer(candidate.owner, info);
    }
  }
  return {};
}
DeviceBuffer Session::register_host_buffer(void* host_ptr, std::uint64_t byte_count) {
  if (host_ptr == nullptr || byte_count == 0U)
    return {};
  for (const auto& entry : state_->providers.entries_) {
    backend::DeviceBufferInfo info{};
    if (entry.provider->register_host_buffer(host_ptr, byte_count, info) == MF_SHARED_SUCCESS &&
        info.handle != 0U) {
      return DeviceBuffer(entry.provider, info, true);
    }
  }
  return {};
}
DeviceBuffer Session::register_host_buffer(const Kernel& target, void* host_ptr,
                                           std::uint64_t byte_count) {
  if (host_ptr == nullptr || byte_count == 0U || target.state_->owner != state_->generation)
    return {};
  for (const auto& candidate : target.state_->candidates) {
    backend::DeviceBufferInfo info{};
    if (candidate.owner->register_host_buffer(host_ptr, byte_count, info) == MF_SHARED_SUCCESS &&
        info.handle != 0U) {
      return DeviceBuffer(candidate.owner, info, true);
    }
  }
  return {};
}
std::unique_ptr<Kernel> Session::prepare(const compiler::Kernel& input, std::uint32_t operation,
                                         CpuKernel cpu) {
  auto module = std::unique_ptr<Kernel>(new Kernel);
  module->state_->owner = state_->generation;
  const PrepareRequest request{input, operation, cpu};
  const auto capability = operation ? MathematicalOperation : Program;
  for (const auto& entry : state_->providers.entries_) {
    if ((entry.descriptor.capabilities & capability) == 0)
      continue;
    auto call = entry.provider->prepare(request);
    if (call)
      module->state_->candidates.push_back({entry.provider, std::move(call)});
  }
  if (module->state_->candidates.empty())
    return {};
  return module;
}
LaunchResult Session::launch(Kernel& module, std::span<const backend::Argument> arguments,
                             backend::LaunchDimensions dimensions, std::stop_token cancellation) {
  return launch_impl(module, arguments, dimensions, cancellation, backend::LaunchMode::Synchronous);
}
LaunchResult Session::launch_async(Kernel& module, std::span<const backend::Argument> arguments,
                                   backend::LaunchDimensions dimensions,
                                   std::stop_token cancellation, backend::LaunchMode mode) {
  return launch_impl(module, arguments, dimensions, cancellation, mode);
}
LaunchResult Session::launch_async_with_bda_table(Kernel& module,
                                                  std::span<const backend::Argument> arguments,
                                                  backend::LaunchDimensions dimensions,
                                                  std::stop_token cancellation,
                                                  std::span<const BdaTablePatch> bda_patches,
                                                  backend::LaunchMode mode) {
  return launch_impl(module, arguments, dimensions, cancellation, mode, bda_patches);
}
mf_shared_status_v1 Session::flush() {
  for (const auto& entry : state_->providers.entries_) {
    const auto status = entry.provider->flush_provider();
    if (status != MF_SHARED_SUCCESS && status != MF_SHARED_NOT_SUPPORTED)
      return status;
  }
  return MF_SHARED_SUCCESS;
}
mf_shared_status_v1 Session::synchronize() {
  for (const auto& entry : state_->providers.entries_) {
    const auto status = entry.provider->synchronize_provider();
    if (status != MF_SHARED_SUCCESS)
      return status;
  }
  return MF_SHARED_SUCCESS;
}
mf_shared_status_v1 Session::poll_launch(std::uint64_t ticket, bool& out_complete) {
  out_complete = true;
  if (ticket == 0U)
    return MF_SHARED_SUCCESS;
  for (const auto& entry : state_->providers.entries_) {
    bool complete = true;
    const auto status = entry.provider->poll_async_ticket(ticket, complete);
    if (status != MF_SHARED_SUCCESS && status != MF_SHARED_NOT_SUPPORTED) {
      out_complete = false;
      return status;
    }
    if (status == MF_SHARED_SUCCESS && !complete)
      out_complete = false;
  }
  return MF_SHARED_SUCCESS;
}
mf_shared_status_v1 Session::wait_launch(std::uint64_t ticket, std::uint64_t timeout_ns) {
  if (ticket == 0U)
    return MF_SHARED_SUCCESS;
  for (const auto& entry : state_->providers.entries_) {
    const auto status = entry.provider->wait_async_ticket(ticket, timeout_ns);
    if (status != MF_SHARED_SUCCESS && status != MF_SHARED_NOT_SUPPORTED)
      return status;
  }
  return MF_SHARED_SUCCESS;
}
LaunchResult Session::launch_impl(Kernel& module, std::span<const backend::Argument> arguments,
                                  backend::LaunchDimensions dimensions,
                                  std::stop_token cancellation, backend::LaunchMode mode,
                                  std::span<const BdaTablePatch> bda_patches) {
  if (module.state_->owner != state_->generation || cancellation.stop_requested()) {
    LaunchResult result;
    result.status = MF_SHARED_STALE_HANDLE;
    return result;
  }
  if (!bda_patches.empty() && mode != backend::LaunchMode::Async &&
      mode != backend::LaunchMode::AsyncNoBarrier &&
      mode != backend::LaunchMode::AsyncBarrierAll) {
    LaunchResult result;
    result.status = MF_SHARED_INVALID_ARGUMENT;
    result.diagnostic = "BDA-patched launches require async mode";
    return result;
  }
  // Normalize once on the stack for <= 16 arguments (zero heap allocation and
  // zero redundant stack zero-fill on the hot path).
  static_assert(std::is_trivially_destructible_v<mf_buffer_view_v1>);
  constexpr std::size_t kStackArgs = 16U;
  struct alignas(mf_buffer_view_v1) RawViewSlot {
    std::byte bytes[sizeof(mf_buffer_view_v1)];
  };
  std::array<std::uint64_t, kStackArgs> stack_scalars;
  std::array<RawViewSlot, kStackArgs> stack_views;
  std::vector<std::uint64_t> heap_scalars;
  std::vector<mf_buffer_view_v1> heap_views;
  std::uint64_t* scalars = stack_scalars.data();
  auto* views = reinterpret_cast<mf_buffer_view_v1*>(stack_views.data());
  const std::size_t arg_count = arguments.size();
  if (arg_count > kStackArgs) {
    heap_scalars.resize(arg_count);
    heap_views.resize(arg_count);
    scalars = heap_scalars.data();
    views = heap_views.data();
  }

  std::uint32_t count = 0;
  bool native_compatible = true;
  bool has_device_buffers = false;
  for (std::size_t i = 0; i < arg_count; ++i) {
    std::visit(
        [&](const auto& arg) {
          using T = std::decay_t<decltype(arg)>;
          if constexpr (std::is_same_v<T, backend::BufferArgument>) {
            ::new (static_cast<void*>(&views[i]))
                mf_buffer_view_v1{reinterpret_cast<std::byte*>(arg.words.data()),
                                  arg.words.size_bytes(), arg.writable, 0};
          } else if constexpr (std::is_same_v<T, backend::DeviceBufferArgument>) {
            has_device_buffers = true;
            native_compatible = false;
            ::new (static_cast<void*>(&views[i])) mf_buffer_view_v1{nullptr, 0U, arg.writable, 0};
          } else if constexpr (std::is_same_v<T, std::uint32_t>) {
            scalars[i] = count = arg;
            ::new (static_cast<void*>(&views[i]))
                mf_buffer_view_v1{reinterpret_cast<std::byte*>(&scalars[i]),
                                  sizeof(std::uint32_t), false, 0};
          } else if constexpr (std::is_same_v<T, backend::Float32Argument>) {
            scalars[i] = arg.bits;
            ::new (static_cast<void*>(&views[i]))
                mf_buffer_view_v1{reinterpret_cast<std::byte*>(&scalars[i]),
                                  sizeof(std::uint32_t), false, 0};
          } else {
            static_assert(std::is_same_v<T, backend::Float64Argument>);
            scalars[i] = arg.bits;
            native_compatible = false;
            ::new (static_cast<void*>(&views[i]))
                mf_buffer_view_v1{reinterpret_cast<std::byte*>(&scalars[i]),
                                  sizeof(std::uint64_t), false, 0};
          }
        },
        arguments[i]);
  }

  const LaunchRequest request{arguments,
                              std::span<const mf_buffer_view_v1>(views, arg_count),
                              dimensions,
                              cancellation,
                              count,
                              native_compatible,
                              mode,
                              has_device_buffers};
  if (bda_patches.empty()) {
    for (auto& candidate : module.state_->candidates) {
      if (candidate.call->supports(request))
        return candidate.call->launch(request);
    }
  } else {
    for (auto& candidate : module.state_->candidates) {
      if (candidate.call->supports_bda_table_patches() && candidate.call->supports(request))
        return candidate.call->launch_with_bda_patches(request, bda_patches);
    }
  }
  LaunchResult result;
  result.status = MF_SHARED_NOT_SUPPORTED;
  result.diagnostic = bda_patches.empty()
                          ? "No prepared implementation supports this launch"
                          : "No prepared implementation supports this BDA-patched launch";
  return result;
}

mf_shared_status_v1 Session::query_power_caps(mf_power_caps_v1& out_caps) {
  for (const auto& entry : state_->providers.entries_) {
    const auto st = entry.provider->query_power_caps(out_caps);
    if (st != MF_SHARED_NOT_SUPPORTED)
      return st;
  }
  return MF_SHARED_NOT_SUPPORTED;
}

mf_shared_status_v1 Session::set_power_policy(const mf_power_policy_v1& policy,
                                              mf_power_telemetry_v1* out_telemetry) {
  for (const auto& entry : state_->providers.entries_) {
    const auto st = entry.provider->set_power_policy(policy, out_telemetry);
    if (st != MF_SHARED_NOT_SUPPORTED)
      return st;
  }
  return MF_SHARED_NOT_SUPPORTED;
}

mf_shared_status_v1 Session::read_power_telemetry(mf_power_telemetry_v1& out_telemetry) {
  for (const auto& entry : state_->providers.entries_) {
    const auto st = entry.provider->read_power_telemetry(out_telemetry);
    if (st != MF_SHARED_NOT_SUPPORTED)
      return st;
  }
  return MF_SHARED_NOT_SUPPORTED;
}

mf_shared_status_v1 Session::restore_power_defaults() {
  for (const auto& entry : state_->providers.entries_) {
    const auto st = entry.provider->restore_power_defaults();
    if (st != MF_SHARED_NOT_SUPPORTED)
      return st;
  }
  return MF_SHARED_NOT_SUPPORTED;
}
} // namespace metaflux::runtime
