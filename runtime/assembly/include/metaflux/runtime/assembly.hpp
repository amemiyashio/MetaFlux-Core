#pragma once
#include "metaflux/runtime/provider.hpp"
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>
namespace metaflux::runtime {
struct PluginArtifact {
  std::vector<std::uint8_t> bytes;
  std::uint64_t kernel_id = 0;
};
using PluginArtifactBuilder =
    std::function<std::optional<PluginArtifact>(const compiler::Kernel&, std::uint32_t operation)>;
struct PluginProviderOptions {
  std::string provider_id; // Optional: defaults to plugin descriptor backend_id.
  std::string library_path;
  std::uint32_t device_index = 0;
  std::uint64_t timeout_ns = UINT64_C(10000000000);
  bool optional = false; // Used by make_registry_from_plugins to skip absent devices.
  PluginArtifactBuilder artifact_builder; // Optional for self-describing Kernel IR plugins.
};
// Empty if the corresponding capability was not compiled into this host.
[[nodiscard]] std::shared_ptr<Provider> make_amd_provider();
[[nodiscard]] std::shared_ptr<Provider> make_vulkan_provider();
// Load an explicit C ABI v1 backend plugin and adapt it into a runtime::Provider.
// Returns empty with a populated diagnostic if loading, validation or device
// initialization fails (never fabricates success when no device is present).
[[nodiscard]] std::shared_ptr<Provider> make_plugin_provider(PluginProviderOptions options,
                                                             std::string& diagnostic);
// Load an explicit ordered list of dynamic backend plugins into a ProviderRegistry.
// Stops with diagnostic on any non-optional plugin failure.
[[nodiscard]] std::optional<ProviderRegistry>
make_registry_from_plugins(std::span<const PluginProviderOptions> specs, std::string& diagnostic,
                           bool append_cpu_fallback = false);
class SharedBackendRuntime;

// Fresh native owners per host/session. Priority: AMD, Vulkan, CPU.
// Environment gates belong to this host boundary.
[[nodiscard]] ProviderRegistry make_default_registry();
[[nodiscard]] ProviderRegistry
make_default_registry(std::shared_ptr<SharedBackendRuntime> shared_runtime);
} // namespace metaflux::runtime
