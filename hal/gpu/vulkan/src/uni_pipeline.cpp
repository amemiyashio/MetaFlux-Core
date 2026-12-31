#include "uni_pipeline.hpp"

#include <cstring>

namespace metaflux::platform::vulkan_uni {
namespace {

constexpr std::uint32_t kSpirvMagic = UINT32_C(0x07230203);
constexpr char kSpv1Magic[8] = {'M', 'F', 'S', 'P', 'V', '\0', '\0', '\0'};
constexpr char kSpv2Magic[8] = MF_VULKAN_UNI_SPV2_MAGIC_BYTES;

} // namespace

bool parse_spirv_artifact(const std::uint8_t* bytes, std::uint64_t size,
                          ParsedSpirvModule& out) noexcept {
  out = {};
  if (bytes == nullptr || size < 4ULL) {
    return false;
  }

  try {
    const std::uint8_t* spv_ptr = bytes;
    std::uint64_t spv_size = size;

    if (size >= sizeof(mf_vulkan_uni_spv2_header_v1) &&
        std::memcmp(bytes, kSpv2Magic, sizeof(kSpv2Magic)) == 0) {
      mf_vulkan_uni_spv2_header_v1 hdr{};
      std::memcpy(&hdr, bytes, sizeof(hdr));
      if ((hdr.mode != MF_VULKAN_UNI_MODE_BDA_PUSH_CONST &&
           hdr.mode != MF_VULKAN_UNI_MODE_SSBO_PUSH_DESC) ||
          hdr.entry_name_len == 0U || hdr.entry_name_len > 256U ||
          hdr.ssbo_binding_count > kMaxSsboBindings ||
          hdr.push_constant_bytes > kMaxPushConstantBytes || hdr.spec_const_count > 64U) {
        return false;
      }

      std::uint64_t cursor = sizeof(mf_vulkan_uni_spv2_header_v1);
      if (cursor + hdr.entry_name_len > size) {
        return false;
      }
      out.entry_point.assign(reinterpret_cast<const char*>(bytes + cursor), hdr.entry_name_len);
      cursor += hdr.entry_name_len;
      // Align cursor to 4 bytes
      cursor = (cursor + 3ULL) & ~UINT64_C(3);

      const std::uint64_t spec_bytes =
          static_cast<std::uint64_t>(hdr.spec_const_count) * sizeof(mf_vulkan_uni_spec_const_v1);
      if (cursor + spec_bytes >= size) {
        return false;
      }
      out.spec_constants.resize(hdr.spec_const_count);
      if (hdr.spec_const_count > 0U) {
        std::memcpy(out.spec_constants.data(), bytes + cursor,
                    static_cast<std::size_t>(spec_bytes));
      }
      cursor += spec_bytes;

      out.mode = hdr.mode;
      out.required_subgroup_size = hdr.required_subgroup_size;
      out.push_constant_bytes = hdr.push_constant_bytes;
      out.ssbo_binding_count = hdr.ssbo_binding_count;
      spv_ptr = bytes + cursor;
      spv_size = size - cursor;
    } else if (size >= 12ULL && std::memcmp(bytes, kSpv1Magic, sizeof(kSpv1Magic)) == 0) {
      std::uint32_t name_len = 0U;
      std::memcpy(&name_len, bytes + 8U, sizeof(name_len));
      if (name_len == 0U || name_len > 256U || 12ULL + name_len >= size) {
        return false;
      }
      out.mode = MF_VULKAN_UNI_MODE_SSBO_PUSH_DESC;
      out.required_subgroup_size = 0U;
      out.push_constant_bytes = 0U;
      out.ssbo_binding_count = kMaxSsboBindings;
      out.entry_point.assign(reinterpret_cast<const char*>(bytes + 12U), name_len);
      spv_ptr = bytes + 12U + name_len;
      spv_size = size - 12U - name_len;
    } else {
      out.mode = MF_VULKAN_UNI_MODE_SSBO_PUSH_DESC;
      out.required_subgroup_size = 0U;
      out.push_constant_bytes = 0U;
      out.ssbo_binding_count = kMaxSsboBindings;
      out.entry_point = "main";
    }

    if (spv_size < 4ULL || (spv_size % 4ULL) != 0ULL) {
      return false;
    }
    out.spirv_words.resize(static_cast<std::size_t>(spv_size / 4ULL));
    std::memcpy(out.spirv_words.data(), spv_ptr, static_cast<std::size_t>(spv_size));
    return out.spirv_words[0] == kSpirvMagic;
  } catch (...) {
    return false;
  }
}

UniPipeline::UniPipeline(UniDevice& device) : device_(device) {}

UniPipeline::~UniPipeline() noexcept { destroy(); }

void UniPipeline::destroy() noexcept {
  if (pipeline_ != VK_NULL_HANDLE && device_.handle() != VK_NULL_HANDLE &&
      device_.ddisp().destroy_pipeline != nullptr) {
    device_.ddisp().destroy_pipeline(device_.handle(), pipeline_, nullptr);
  }
  pipeline_ = VK_NULL_HANDLE;
  layout_ = VK_NULL_HANDLE;
}

mf_backend_status_v1 UniPipeline::create(const ParsedSpirvModule& parsed) noexcept {
  destroy();
  if (device_.handle() == VK_NULL_HANDLE || parsed.spirv_words.empty()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (parsed.push_constant_bytes > device_.push_constant_limit()) {
    return MF_BACKEND_UNSUPPORTED;
  }

  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  const auto& info = device_.info();

  VkShaderModuleCreateInfo sm_info{};
  sm_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  sm_info.codeSize = parsed.spirv_words.size() * sizeof(std::uint32_t);
  sm_info.pCode = parsed.spirv_words.data();

  VkShaderModule shader = VK_NULL_HANDLE;
  if (d.create_shader_module(dev, &sm_info, nullptr, &shader) != VK_SUCCESS ||
      shader == VK_NULL_HANDLE) {
    return MF_BACKEND_COMPILATION_FAILED;
  }

  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_info{};
  sg_info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;

  VkPipelineShaderStageCreateInfo stage{};
  stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  stage.module = shader;
  stage.pName = parsed.entry_point.c_str();

  if (parsed.required_subgroup_size > 0U) {
    const std::uint32_t req_sg = parsed.required_subgroup_size;
    if (req_sg < info.caps.subgroup_size_min || req_sg > info.caps.subgroup_size_max) {
      d.destroy_shader_module(dev, shader, nullptr);
      return MF_BACKEND_UNSUPPORTED;
    }
    if (info.feat_subgroup_size_control) {
      sg_info.requiredSubgroupSize = req_sg;
      stage.pNext = &sg_info;
      if (info.feat_compute_full_subgroups) {
        stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
      }
    }
  }

  std::vector<VkSpecializationMapEntry> spec_entries;
  std::vector<std::uint32_t> spec_data;
  VkSpecializationInfo spec_info{};
  if (!parsed.spec_constants.empty()) {
    spec_entries.reserve(parsed.spec_constants.size());
    spec_data.reserve(parsed.spec_constants.size());
    for (std::size_t i = 0U; i < parsed.spec_constants.size(); ++i) {
      VkSpecializationMapEntry entry{};
      entry.constantID = parsed.spec_constants[i].constant_id;
      entry.offset = static_cast<std::uint32_t>(i * sizeof(std::uint32_t));
      entry.size = sizeof(std::uint32_t);
      spec_entries.push_back(entry);
      spec_data.push_back(parsed.spec_constants[i].value_u32);
    }
    spec_info.mapEntryCount = static_cast<std::uint32_t>(spec_entries.size());
    spec_info.pMapEntries = spec_entries.data();
    spec_info.dataSize = spec_data.size() * sizeof(std::uint32_t);
    spec_info.pData = spec_data.data();
    stage.pSpecializationInfo = &spec_info;
  }

  VkPipelineLayout chosen_layout = (parsed.mode == MF_VULKAN_UNI_MODE_BDA_PUSH_CONST)
                                       ? device_.bda_pipeline_layout()
                                       : device_.ssbo_pipeline_layout();

  VkComputePipelineCreateInfo cp_info{};
  cp_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cp_info.stage = stage;
  cp_info.layout = chosen_layout;

  const VkResult res = d.create_compute_pipelines(dev, device_.pipeline_cache(), 1U, &cp_info,
                                                  nullptr, &pipeline_);
  d.destroy_shader_module(dev, shader, nullptr);

  if (res != VK_SUCCESS || pipeline_ == VK_NULL_HANDLE) {
    pipeline_ = VK_NULL_HANDLE;
    return MF_BACKEND_COMPILATION_FAILED;
  }

  layout_ = chosen_layout;
  mode_ = parsed.mode;
  push_constant_bytes_ = parsed.push_constant_bytes;
  ssbo_binding_count_ = parsed.ssbo_binding_count;
  device_.mark_pipeline_cache_dirty();
  return MF_BACKEND_SUCCESS;
}

} // namespace metaflux::platform::vulkan_uni
