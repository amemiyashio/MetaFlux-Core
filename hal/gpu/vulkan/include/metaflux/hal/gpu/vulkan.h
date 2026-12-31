#ifndef METAFLUX_PLATFORM_VULKAN_UNI_H
#define METAFLUX_PLATFORM_VULKAN_UNI_H

#include "metaflux/contracts/hal/api.h"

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

/* Queries VkPhysicalDeviceLimits::maxComputeWorkGroupCount[0..2] for device_index. */
mf_backend_status_v1 mf_platform_vulkan_uni_max_workgroup_count_v1(
    mf_backend_instance_v1 instance, uint32_t device_index, uint32_t out_counts[3]);

/* Immutable device-buffer descriptor for zero-lookup direct compute dispatch. */
typedef struct mf_vulkan_uni_mem_desc_v1 {
  uint64_t vk_buffer;
  uint64_t base_offset;
  uint64_t requested_size;
  uint64_t bda;
} mf_vulkan_uni_mem_desc_v1;

/* Pre-resolved SSBO descriptor matching VkDescriptorBufferInfo layout (24 bytes). */
typedef struct mf_vulkan_uni_ssbo_binding_v1 {
  uint64_t vk_buffer;
  uint64_t offset;
  uint64_t range;
} mf_vulkan_uni_ssbo_binding_v1;

/* Pre-resolved buffer hazard range matching HazardRange layout (24 bytes). */
typedef struct mf_vulkan_uni_hazard_range_v1 {
  uint64_t handle;
  uint64_t offset;
  uint64_t size;
} mf_vulkan_uni_hazard_range_v1;

typedef struct mf_vulkan_uni_fast_dispatch_v1 {
  const mf_vulkan_uni_ssbo_binding_v1* ssbo_bindings;
  uint32_t ssbo_count;
  const void* push_bytes;
  uint32_t push_size;
  const mf_vulkan_uni_hazard_range_v1* read_hazards;
  uint32_t read_hazard_count;
  const mf_vulkan_uni_hazard_range_v1* write_hazards;
  uint32_t write_hazard_count;
  uint32_t grid[3];
  uint32_t flags;
} mf_vulkan_uni_fast_dispatch_v1;

typedef struct mf_vulkan_uni_fast_batch_item_v1 {
  const void* resolved_pipeline;
  mf_vulkan_uni_fast_dispatch_v1 dispatch;
} mf_vulkan_uni_fast_batch_item_v1;

/* Resolve internal pointers owned by live Vulkan-Uni handles. Returned pointers
 * stay valid until the corresponding queue/module is destroyed. */
void* mf_platform_vulkan_uni_resolve_queue_v1(mf_backend_instance_v1 instance,
                                              mf_backend_queue_v1 queue);
const void* mf_platform_vulkan_uni_resolve_pipeline_v1(mf_backend_instance_v1 instance,
                                                       mf_backend_module_v1 module);
mf_backend_status_v1 mf_platform_vulkan_uni_query_mem_desc_v1(
    mf_backend_instance_v1 instance, mf_backend_memory_v1 memory,
    mf_vulkan_uni_mem_desc_v1* out_desc);

/* Direct pre-resolved compute dispatch returning the queue's GPU timeline value. */
mf_backend_status_v1 mf_platform_vulkan_uni_submit_fast_v1(
    void* resolved_queue, const void* resolved_pipeline,
    const mf_vulkan_uni_fast_dispatch_v1* dispatch, uint64_t* out_timeline);
/* Single-lock record + immediate host-visible flush for isolated low-latency dispatches. */
mf_backend_status_v1 mf_platform_vulkan_uni_submit_fast_and_flush_v1(
    void* resolved_queue, const void* resolved_pipeline,
    const mf_vulkan_uni_fast_dispatch_v1* dispatch, uint64_t* out_timeline);
/* Syncs completed_timeline_ from the host fence and pre-opens the next command buffer
 * slot off the critical path (e.g. while the client prepares the next request). */
void mf_platform_vulkan_uni_preopen_next_slot_v1(void* resolved_queue);
/* Same as submit_fast_v1, plus marks extra_vk_buffers[0..extra_vk_buffer_count-1]
 * (e.g. indirect BDA pointer-table targets) in the slot's buffer-use bloom filter
 * so vuni_free_memory skips unrelated queue drains. Pass UINT32_MAX to mark all. */
mf_backend_status_v1 mf_platform_vulkan_uni_submit_fast_extra_buffers_v1(
    void* resolved_queue, const void* resolved_pipeline,
    const mf_vulkan_uni_fast_dispatch_v1* dispatch, const uint64_t* extra_vk_buffers,
    uint32_t extra_vk_buffer_count, uint64_t* out_timeline);
/* Lock-amortized batched multi-dispatch fast submit: acquires the queue lock once
 * for all item_count dispatches and writes each item's GPU timeline into out_timelines
 * (when non-NULL). */
mf_backend_status_v1 mf_platform_vulkan_uni_submit_batch_fast_v1(
    void* resolved_queue, const mf_vulkan_uni_fast_batch_item_v1* items, uint32_t item_count,
    uint64_t* out_timelines);
/* Scoped lock-amortized fast-submit pair: caller acquires the queue lock once via
 * begin_batch_fast_v1, submits 1..N dispatches via submit_fast_locked_v1 on the SAME
 * thread (with no intervening wait/flush/sync on this queue), and releases via
 * end_batch_fast_v1. */
void mf_platform_vulkan_uni_begin_batch_fast_v1(void* resolved_queue);
mf_backend_status_v1 mf_platform_vulkan_uni_submit_fast_locked_v1(
    void* resolved_queue, const void* resolved_pipeline,
    const mf_vulkan_uni_fast_dispatch_v1* dispatch, uint64_t* out_timeline);
void mf_platform_vulkan_uni_end_batch_fast_v1(void* resolved_queue);
mf_backend_status_v1 mf_platform_vulkan_uni_poll_timeline_v1(void* resolved_queue,
                                                             uint64_t timeline,
                                                             uint32_t* out_complete);
mf_backend_status_v1 mf_platform_vulkan_uni_wait_timeline_v1(void* resolved_queue,
                                                             uint64_t timeline,
                                                             uint64_t timeout_ns);
mf_backend_status_v1 mf_platform_vulkan_uni_flush_resolved_queue_v1(void* resolved_queue);
mf_backend_status_v1 mf_platform_vulkan_uni_sync_resolved_queue_v1(void* resolved_queue,
                                                                   uint64_t timeout_ns);
/* Returns pointer to the permanently mapped 32-bit host-coherent monotonic timeline
 * completion counter written by the GPU at batch epilogue, or NULL if unavailable. */
const uint32_t* mf_platform_vulkan_uni_host_fence_ptr_v1(void* resolved_queue);

#ifdef __cplusplus
}
#endif

#endif
