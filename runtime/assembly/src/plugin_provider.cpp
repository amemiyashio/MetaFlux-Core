#include "metaflux/compiler/kernel_ir.hpp"
#include "metaflux/runtime/assembly.hpp"
#include "metaflux/runtime/backend_plugin.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace metaflux::runtime {
namespace {

constexpr std::uint64_t kRequiredPluginCaps =
    MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS;
constexpr std::size_t kPackedArgBytes = 48U;

void plugin_host_log(void*, std::uint32_t, const char*, std::uint64_t) {}

mf_shared_status_v1 map_backend_status(mf_backend_status_v1 status) noexcept {
  switch (status) {
  case MF_BACKEND_SUCCESS:
    return MF_SHARED_SUCCESS;
  case MF_BACKEND_TIMEOUT:
    return MF_SHARED_TIMEOUT;
  case MF_BACKEND_OUT_OF_MEMORY:
    return MF_SHARED_RESOURCE_EXHAUSTED;
  case MF_BACKEND_INVALID_ARGUMENT:
    return MF_SHARED_INVALID_ARGUMENT;
  case MF_BACKEND_UNSUPPORTED:
    return MF_SHARED_NOT_SUPPORTED;
  case MF_BACKEND_BUSY:
    return MF_SHARED_WOULD_BLOCK;
  case MF_BACKEND_DEVICE_LOST:
    return MF_SHARED_DEVICE_LOST;
  default:
    return MF_SHARED_SYSTEM_ERROR;
  }
}

void pack_arg(std::uint8_t* dst, std::uint32_t kind, std::uint64_t value) noexcept {
  std::memset(dst, 0, kPackedArgBytes);
  std::memcpy(dst, &kind, sizeof(kind));
  std::memcpy(dst + 24U, &value, sizeof(value));
}

// Retains the dynamic BackendInstance, context and queue in strict teardown order:
// modules (destroyed by PluginCall) -> queue -> context -> BackendInstance -> dlclose.
struct PluginContext final {
  std::shared_ptr<BackendInstance> instance;
  std::uint32_t device_index = 0;
  std::uint64_t timeout_ns = UINT64_C(10000000000);
  mf_backend_context_v1 context = 0;
  mf_backend_queue_v1 queue = 0;

  ~PluginContext() {
    if (!instance)
      return;
    const auto& api = instance->api();
    const auto inst = instance->handle();
    if (queue != 0U)
      api.destroy_queue(inst, queue);
    if (context != 0U)
      api.destroy_context(inst, context);
  }
};

struct LaunchScratchGuard final {
  const mf_backend_api_v1& api;
  mf_backend_instance_v1 inst;
  std::vector<mf_backend_memory_v1> memories;
  mf_backend_event_v1 event = 0U;

  ~LaunchScratchGuard() {
    if (event != 0U)
      api.destroy_event(inst, event);
    for (auto it = memories.rbegin(); it != memories.rend(); ++it) {
      if (*it != 0U)
        api.free_memory(inst, *it);
    }
  }
};

class PluginCall final : public PreparedCall {
  std::shared_ptr<PluginContext> ctx_;
  mf_backend_module_v1 module_ = 0U;
  std::uint64_t kernel_id_ = 0U;
  std::string executor_name_;

public:
  PluginCall(std::shared_ptr<PluginContext> ctx, mf_backend_module_v1 module,
             std::uint64_t kernel_id, std::string executor_name)
      : ctx_(std::move(ctx)), module_(module), kernel_id_(kernel_id),
        executor_name_(std::move(executor_name)) {}

  ~PluginCall() override {
    if (ctx_ && ctx_->instance && module_ != 0U)
      ctx_->instance->api().unload_module(ctx_->instance->handle(), module_);
  }

  BackendKind backend() const noexcept override { return BackendKind::Plugin; }

  bool supports(const LaunchRequest& request) const noexcept override {
    if (request.arguments.empty() || request.dimensions.grid_x == 0U ||
        request.dimensions.block_x == 0U) {
      return false;
    }
    return true;
  }

  LaunchResult launch(const LaunchRequest& request) override {
    LaunchResult result;
    result.backend = BackendKind::Plugin;
    result.executor_name = executor_name_;
    if (request.cancellation.stop_requested()) {
      result.status = MF_SHARED_STALE_HANDLE;
      result.diagnostic = "launch cancelled";
      return result;
    }

    const auto& api = ctx_->instance->api();
    const auto inst = ctx_->instance->handle();
    LaunchScratchGuard scratch{api, inst, {}, 0U};

    struct WritableBinding {
      mf_backend_memory_v1 dev_mem;
      std::span<std::uint32_t> host_words;
    };
    std::vector<WritableBinding> outputs;
    std::vector<std::uint8_t> packed(request.arguments.size() * kPackedArgBytes, 0U);

    for (std::size_t i = 0; i < request.arguments.size(); ++i) {
      const auto& arg = request.arguments[i];
      std::uint8_t* slot = packed.data() + i * kPackedArgBytes;
      if (const auto* buffer = std::get_if<backend::BufferArgument>(&arg)) {
        const std::uint64_t bytes = buffer->words.size_bytes();
        if (bytes == 0U || buffer->words.data() == nullptr) {
          result.status = MF_SHARED_INVALID_ARGUMENT;
          result.diagnostic = "plugin buffer argument is empty";
          return result;
        }
        mf_backend_memory_v1 dev_mem = 0U;
        const auto alloc_st = api.allocate_memory(inst, ctx_->context, bytes, 64U, &dev_mem);
        if (alloc_st != MF_BACKEND_SUCCESS || dev_mem == 0U) {
          result.status = map_backend_status(alloc_st);
          result.diagnostic = "plugin allocate_memory failed";
          return result;
        }
        scratch.memories.push_back(dev_mem);

        mf_backend_copy_v1 h2d{};
        h2d.struct_size = sizeof(h2d);
        h2d.destination = dev_mem;
        h2d.source = reinterpret_cast<std::uintptr_t>(buffer->words.data());
        h2d.byte_count = bytes;
        const auto copy_st = api.copy(inst, ctx_->queue, &h2d, 0U);
        if (copy_st != MF_BACKEND_SUCCESS) {
          result.status = map_backend_status(copy_st);
          result.diagnostic = "plugin H2D copy failed";
          return result;
        }
        if (buffer->writable)
          outputs.push_back({dev_mem, buffer->words});
        pack_arg(slot, 1U, dev_mem);
      } else if (const auto* u32 = std::get_if<std::uint32_t>(&arg)) {
        pack_arg(slot, 0U, static_cast<std::uint64_t>(*u32));
      } else if (const auto* f32 = std::get_if<backend::Float32Argument>(&arg)) {
        pack_arg(slot, 0U, static_cast<std::uint64_t>(f32->bits));
      } else if (const auto* f64 = std::get_if<backend::Float64Argument>(&arg)) {
        pack_arg(slot, 0U, f64->bits);
      } else {
        result.status = MF_SHARED_INVALID_ARGUMENT;
        result.diagnostic = "unsupported argument variant";
        return result;
      }
    }

    const auto ev_st = api.create_event(inst, ctx_->context, &scratch.event);
    if (ev_st != MF_BACKEND_SUCCESS || scratch.event == 0U) {
      result.status = map_backend_status(ev_st);
      result.diagnostic = "plugin create_event failed";
      return result;
    }

    mf_backend_launch_v1 launch_req{};
    launch_req.struct_size = sizeof(launch_req);
    launch_req.module = module_;
    launch_req.kernel_id = kernel_id_;
    launch_req.argument_bytes = packed.data();
    launch_req.argument_size = packed.size();
    launch_req.grid[0] = request.dimensions.grid_x;
    launch_req.grid[1] = request.dimensions.grid_y > 0U ? request.dimensions.grid_y : 1U;
    launch_req.grid[2] = 1U;
    launch_req.block[0] = request.dimensions.block_x;
    launch_req.block[1] = request.dimensions.block_y > 0U ? request.dimensions.block_y : 1U;
    launch_req.block[2] = 1U;

    const auto sub_st = api.submit(inst, ctx_->queue, &launch_req, scratch.event);
    if (sub_st != MF_BACKEND_SUCCESS) {
      result.status = map_backend_status(sub_st);
      result.diagnostic = "plugin submit failed";
      return result;
    }

    const auto wait_st = api.wait_event(inst, scratch.event, ctx_->timeout_ns);
    if (wait_st != MF_BACKEND_SUCCESS) {
      result.status = map_backend_status(wait_st);
      result.diagnostic = "plugin wait_event failed";
      return result;
    }

    const auto sync_st = api.synchronize_queue(inst, ctx_->queue, ctx_->timeout_ns);
    if (sync_st != MF_BACKEND_SUCCESS) {
      result.status = map_backend_status(sync_st);
      result.diagnostic = "plugin synchronize_queue failed";
      return result;
    }

    for (const auto& out : outputs) {
      mf_backend_copy_v1 d2h{};
      d2h.struct_size = sizeof(d2h);
      d2h.destination = reinterpret_cast<std::uintptr_t>(out.host_words.data());
      d2h.source = out.dev_mem;
      d2h.byte_count = out.host_words.size_bytes();
      const auto copy_st = api.copy(inst, ctx_->queue, &d2h, 0U);
      if (copy_st != MF_BACKEND_SUCCESS) {
        result.status = map_backend_status(copy_st);
        result.diagnostic = "plugin D2H copy failed";
        return result;
      }
    }
    if (!outputs.empty()) {
      const auto drain_st = api.synchronize_queue(inst, ctx_->queue, ctx_->timeout_ns);
      if (drain_st != MF_BACKEND_SUCCESS) {
        result.status = map_backend_status(drain_st);
        result.diagnostic = "plugin output drain failed";
        return result;
      }
    }

    result.status = MF_SHARED_SUCCESS;
    result.memory_active = true;
    return result;
  }
};

class PluginProvider final : public Provider {
  std::string provider_id_;
  std::shared_ptr<PluginContext> ctx_;
  PluginArtifactBuilder artifact_builder_;

public:
  PluginProvider(std::string provider_id, std::shared_ptr<PluginContext> ctx,
                 PluginArtifactBuilder artifact_builder)
      : provider_id_(std::move(provider_id)), ctx_(std::move(ctx)),
        artifact_builder_(std::move(artifact_builder)) {}

  ProviderDescriptor descriptor() const override {
    return {provider_id_, provider_interface_version, Program | MathematicalOperation};
  }

  std::unique_ptr<PreparedCall> prepare(const PrepareRequest& request) override {
    if (!artifact_builder_ || !ctx_ || !ctx_->instance)
      return {};
    auto artifact = artifact_builder_(request.program, request.operation);
    if (!artifact || artifact->bytes.empty())
      return {};

    mf_backend_module_v1 module = 0U;
    const auto status = ctx_->instance->api().load_module(
        ctx_->instance->handle(), ctx_->device_index, artifact->bytes.data(),
        artifact->bytes.size(), &module);
    if (status != MF_BACKEND_SUCCESS || module == 0U)
      return {};
    return std::make_unique<PluginCall>(ctx_, module, artifact->kernel_id, provider_id_);
  }
};

} // namespace

std::shared_ptr<Provider> make_plugin_provider(PluginProviderOptions options,
                                               std::string& diagnostic) {
  diagnostic.clear();
  if (options.provider_id.empty()) {
    diagnostic = "plugin provider_id is empty";
    return {};
  }
  if (options.library_path.empty()) {
    diagnostic = "plugin library_path is empty";
    return {};
  }
  if (!options.artifact_builder) {
    diagnostic = "plugin artifact_builder is missing";
    return {};
  }

  auto plugin = BackendPlugin::load(options.library_path, kRequiredPluginCaps, diagnostic);
  if (!plugin)
    return {};

  mf_backend_host_api_v1 host{};
  host.abi_version = MF_BACKEND_ABI_VERSION_1;
  host.struct_size = sizeof(host);
  host.host_context = nullptr;
  host.log = plugin_host_log;
  host.extensions = nullptr;

  auto instance = plugin->create(host, diagnostic);
  if (!instance)
    return {};

  const auto& api = instance->api();
  const auto inst = instance->handle();
  std::uint32_t device_count = 0U;
  const auto enum_st = api.enumerate_devices(inst, &device_count, nullptr);
  if (enum_st != MF_BACKEND_SUCCESS) {
    diagnostic = "plugin enumerate_devices failed: " + std::to_string(enum_st);
    return {};
  }
  if (device_count == 0U || options.device_index >= device_count) {
    diagnostic = "plugin device_index " + std::to_string(options.device_index) +
                 " unavailable (device_count=" + std::to_string(device_count) + ")";
    return {};
  }

  auto ctx = std::make_shared<PluginContext>();
  ctx->instance = std::move(instance);
  ctx->device_index = options.device_index;
  ctx->timeout_ns = options.timeout_ns;

  const auto ctx_st = api.create_context(inst, ctx->device_index, &ctx->context);
  if (ctx_st != MF_BACKEND_SUCCESS || ctx->context == 0U) {
    diagnostic = "plugin create_context failed: " + std::to_string(ctx_st);
    return {};
  }

  const auto q_st = api.create_queue(inst, ctx->context, &ctx->queue);
  if (q_st != MF_BACKEND_SUCCESS || ctx->queue == 0U) {
    diagnostic = "plugin create_queue failed: " + std::to_string(q_st);
    return {};
  }

  return std::make_shared<PluginProvider>(std::move(options.provider_id), std::move(ctx),
                                          std::move(options.artifact_builder));
}

} // namespace metaflux::runtime
