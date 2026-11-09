#pragma once
#include "metaflux/runtime/provider.hpp"
namespace metaflux::runtime {
// Empty if the corresponding capability was not compiled into this host.
[[nodiscard]] std::shared_ptr<Provider> make_amd_provider();
[[nodiscard]] std::shared_ptr<Provider> make_vulkan_provider();
// Fresh native owners per host/session. Priority: AMD, Vulkan, CPU.
// Environment gates belong to this host boundary.
[[nodiscard]] ProviderRegistry make_default_registry();
} // namespace metaflux::runtime
