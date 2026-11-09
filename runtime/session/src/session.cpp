#include "metaflux/runtime/session.hpp"
#include <atomic>
#include <vector>
namespace metaflux::runtime {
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
  LaunchResult result;
  if (module.state_->owner != state_->generation || cancellation.stop_requested()) {
    result.status = MF_SHARED_STALE_HANDLE;
    return result;
  }
  // Normalize once. Scalar slots are allocated up front so all borrowed views
  // remain stable through submit, completion wait and copy-back.
  std::vector<std::uint64_t> scalars(arguments.size());
  std::vector<mf_buffer_view_v1> views;
  views.reserve(arguments.size());
  std::uint32_t count = 0;
  bool native_compatible = true;
  for (std::size_t i = 0; i < arguments.size(); ++i) {
    const auto& argument = arguments[i];
    if (const auto* buffer = std::get_if<backend::BufferArgument>(&argument)) {
      views.push_back({reinterpret_cast<std::byte*>(buffer->words.data()),
                       buffer->words.size_bytes(), buffer->writable, 0});
    } else {
      std::size_t bytes = sizeof(std::uint32_t);
      if (const auto* integer = std::get_if<std::uint32_t>(&argument))
        scalars[i] = count = *integer;
      else if (const auto* value = std::get_if<backend::Float32Argument>(&argument))
        scalars[i] = value->bits;
      else if (const auto* wide = std::get_if<backend::Float64Argument>(&argument)) {
        scalars[i] = wide->bits;
        bytes = sizeof(std::uint64_t);
        native_compatible = false;
      }
      views.push_back({reinterpret_cast<std::byte*>(&scalars[i]), bytes, false, 0});
    }
  }

  const LaunchRequest request{arguments, views, dimensions, cancellation, count, native_compatible};
  for (auto& candidate : module.state_->candidates) {
    if (candidate.call->supports(request))
      return candidate.call->launch(request);
  }
  result.status = MF_SHARED_NOT_SUPPORTED;
  result.diagnostic = "No prepared implementation supports this launch";
  return result;
}
} // namespace metaflux::runtime
