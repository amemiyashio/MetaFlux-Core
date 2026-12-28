#ifndef METAFLUX_PLATFORM_VULKAN_UNI_H
#define METAFLUX_PLATFORM_VULKAN_UNI_H

#include "metaflux/backend/api.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MF_VULKAN_UNI_SPV2_MAGIC_BYTES {'M', 'F', 'S', 'P', 'V', '2', '\0', '\0'}
#define MF_VULKAN_UNI_SPV2_HEADER_SIZE UINT32_C(32)

#define MF_VULKAN_UNI_MODE_BDA_PUSH_CONST UINT32_C(0)
#define MF_VULKAN_UNI_MODE_SSBO_PUSH_DESC UINT32_C(1)

/* Binary envelope for high-performance SPIR-V compute modules ("MFSPV2\0\0").
 * Wire layout (little-endian):
 *   [0..31]  mf_vulkan_uni_spv2_header_v1
 *   [..]     entry_name bytes (entry_name_len bytes)
 *   [..]     0..3 zero padding bytes to align to 4 bytes
 *   [..]     spec_const_count * mf_vulkan_uni_spec_const_v1 (8 bytes each)
 *   [..]     SPIR-V words (multiple of 4 bytes, starts with 0x07230203)
 */
typedef struct mf_vulkan_uni_spv2_header_v1 {
  uint8_t magic[8];
  uint32_t mode;
  uint32_t required_subgroup_size;
  uint32_t push_constant_bytes;
  uint32_t ssbo_binding_count;
  uint32_t entry_name_len;
  uint32_t spec_const_count;
} mf_vulkan_uni_spv2_header_v1;

typedef struct mf_vulkan_uni_spec_const_v1 {
  uint32_t constant_id;
  uint32_t value_u32;
} mf_vulkan_uni_spec_const_v1;

/* Returns the singleton high-performance Vulkan-Uni platform backend API table
 * (exporting both MF_BACKEND_EXT_DESCRIPTOR_V1 and MF_BACKEND_EXT_VULKAN_UNI_V1). */
const mf_backend_api_v1* mf_platform_vulkan_uni_get_api_v1(void);

/* Returns the device's effective VkPhysicalDeviceLimits::minStorageBufferOffsetAlignment
 * for SSBO descriptor sub-buffer offsets (distinct from fastpath min_buffer_alignment,
 * which remains >= 256 for base allocations). Returns 0 if invalid or unavailable. */
uint64_t mf_platform_vulkan_uni_min_ssbo_offset_alignment_v1(
    mf_backend_instance_v1 instance, uint32_t device_index);

#ifdef __cplusplus
}
#endif

#endif
