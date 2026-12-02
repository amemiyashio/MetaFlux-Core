#include "metaflux/runtime/provider.hpp"
#include <algorithm>
namespace metaflux::runtime {
bool ProviderRegistry::add(std::shared_ptr<Provider> provider, std::string& diagnostic) {
  diagnostic.clear();
  if (!provider) {
    diagnostic = "null provider";
    return false;
  }
  auto descriptor = provider->descriptor();
  constexpr auto known = Program | MathematicalOperation;
  if (descriptor.id.empty() || descriptor.interface_version != provider_interface_version ||
      descriptor.capabilities == 0 || (descriptor.capabilities & ~known) != 0) {
    diagnostic = "invalid provider identity, version or capabilities";
    return false;
  }
  if (std::any_of(entries_.begin(), entries_.end(),
                  [&](const auto& entry) { return entry.descriptor.id == descriptor.id; })) {
    diagnostic = "duplicate provider: " + descriptor.id;
    return false;
  }
  entries_.push_back({std::move(descriptor), std::move(provider)});
  return true;
}
namespace {
class CpuCall final : public PreparedCall {
  CpuKernel cpu_;

public:
  explicit CpuCall(CpuKernel cpu) : cpu_(cpu) {}
  BackendKind backend() const noexcept override { return BackendKind::Cpu; }
  bool supports(const LaunchRequest& request) const noexcept override {
    return !request.has_device_buffers;
  }
  LaunchResult launch(const LaunchRequest& request) override {
    LaunchResult result;
    result.executor_name = cpu_.executor_name;
    result.status =
        cpu_.launch(cpu_.state, request.arguments, request.dimensions, request.cancellation);
    result.memory_active = result.ok() && cpu_.accesses_global_memory;
    return result;
  }
};
class CpuProvider final : public Provider {
public:
  ProviderDescriptor descriptor() const override {
    return {"cpu", provider_interface_version, Program | MathematicalOperation};
  }
  std::unique_ptr<PreparedCall> prepare(const PrepareRequest& request) override {
    if (!request.cpu.state || !request.cpu.launch)
      return {};
    return std::make_unique<CpuCall>(request.cpu);
  }
};
} // namespace
std::shared_ptr<Provider> make_cpu_provider() { return std::make_shared<CpuProvider>(); }
} // namespace metaflux::runtime
