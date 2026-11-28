#pragma once

#include "metaflux/platform/vulkan_uni.h"
#include "uni_device.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace metaflux::platform::vulkan_uni {

struct ParsedSpirvModule {
  std::uint32_t mode = MF_VULKAN_UNI_MODE_SSBO_PUSH_DESC;
  std::uint32_t required_subgroup_size = 0U;
  std::uint32_t push_constant_bytes = 0U;
  std::uint32_t ssbo_binding_count = kMaxSsboBindings;
  std::string entry_point = "main";
  std::vector<mf_vulkan_uni_spec_const_v1> spec_constants;
  std::vector<std::uint32_t> spirv_words;
};

[[nodiscard]] bool parse_spirv_artifact(const std::uint8_t* bytes, std::uint64_t size,
                                        ParsedSpirvModule& out) noexcept;

class UniPipeline final {
public:
  explicit UniPipeline(UniDevice& device);
  ~UniPipeline() noexcept;

  UniPipeline(const UniPipeline&) = delete;
  UniPipeline& operator=(const UniPipeline&) = delete;

  [[nodiscard]] mf_backend_status_v1 create(const ParsedSpirvModule& parsed) noexcept;
  void destroy() noexcept;

  [[nodiscard]] VkPipeline handle() const noexcept { return pipeline_; }
  [[nodiscard]] VkPipelineLayout layout() const noexcept { return layout_; }
  [[nodiscard]] std::uint32_t mode() const noexcept { return mode_; }
  [[nodiscard]] std::uint32_t push_constant_bytes() const noexcept { return push_constant_bytes_; }
  [[nodiscard]] std::uint32_t ssbo_binding_count() const noexcept { return ssbo_binding_count_; }

private:
  UniDevice& device_;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  std::uint32_t mode_ = MF_VULKAN_UNI_MODE_SSBO_PUSH_DESC;
  std::uint32_t push_constant_bytes_ = 0U;
  std::uint32_t ssbo_binding_count_ = 0U;
};

} // namespace metaflux::platform::vulkan_uni
