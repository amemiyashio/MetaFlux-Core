#ifndef METAFLUX_BACKEND_VULKAN_PROGRAM_HPP
#define METAFLUX_BACKEND_VULKAN_PROGRAM_HPP
#include "metaflux/contracts/hal/vulkan_target.hpp"
#include <vector>
namespace metaflux::backend::vulkan {
struct VulkanProgram final {
  std::string entry_point;
  SpirvModuleRequirements requirements{};
  SpirvReflection reflection{};
  std::vector<std::uint32_t> spirv_binary{};
};
}
#endif
