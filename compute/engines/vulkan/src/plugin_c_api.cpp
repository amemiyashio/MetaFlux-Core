/* Portable Vulkan Compute dynamic backend plugin exporting mf_backend_api_v1.
 * Delegates execution directly to the Layer 2 high-performance universal Vulkan
 * hardware platform (platform/vulkan-uni: Async Compute, ReBAR/3-tier Slab pool,
 * BDA + 256B Push Constants, Wave32 CoopMat, 16-slot Command Batching Ring,
 * persistent VkPipelineCache, and hybrid spin-wait). */
#include "metaflux/contracts/hal/api.h"
#include "metaflux/hal/gpu/vulkan.h"

#include <cstdint>
#include <cstring>

extern "C" const mf_backend_api_v1* mf_backend_get_api_v1(void) {
  static const mf_backend_api_v1* kUniApi = mf_platform_vulkan_uni_get_api_v1();
  static const mf_backend_vulkan_uni_ext_v1* kUniExt =
      mf_backend_find_vulkan_uni_ext_v1(kUniApi);

  static const mf_backend_descriptor_ext_v1 kDescriptor = [] {
    mf_backend_descriptor_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_DESCRIPTOR_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_descriptor_ext_v1));
    ext.header.next = kUniExt;
    ext.backend_class = MF_BACKEND_CLASS_PORTABLE_API;
    ext.argument_format = MF_BACKEND_ARG_FORMAT_PACKED_48B;
    ext.artifact_formats = MF_BACKEND_ARTIFACT_SPIRV;
    ext.device_kind = MF_BACKEND_DEVICE_KIND_GPU;
    ext.target_arch = MF_BACKEND_ARCH_VULKAN_SPIRV;
    constexpr char kId[] = "vulkan-portable";
    std::memcpy(ext.backend_id, kId, sizeof(kId) - 1U);
    return ext;
  }();

  static const mf_backend_api_v1 kApi = [] {
    mf_backend_api_v1 table = *kUniApi;
    table.header.extensions = &kDescriptor;
    return table;
  }();

  return &kApi;
}

extern "C" const mf_backend_api_v1* mf_execution_vulkan_get_api_v1(void) {
  return mf_backend_get_api_v1();
}
