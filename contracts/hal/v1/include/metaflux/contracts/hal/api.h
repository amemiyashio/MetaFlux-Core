#ifndef METAFLUX_BACKEND_API_H
#define METAFLUX_BACKEND_API_H

#include "metaflux/contracts/hal/power.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MF_BACKEND_ABI_VERSION_1 UINT32_C(1)

#define MF_BACKEND_SUCCESS INT32_C(0)
#define MF_BACKEND_INVALID_ARGUMENT INT32_C(1)
#define MF_BACKEND_UNSUPPORTED INT32_C(2)
#define MF_BACKEND_OUT_OF_MEMORY INT32_C(3)
#define MF_BACKEND_DEVICE_LOST INT32_C(4)
#define MF_BACKEND_TIMEOUT INT32_C(5)
#define MF_BACKEND_BUSY INT32_C(6)
#define MF_BACKEND_COMPILATION_FAILED INT32_C(7)
#define MF_BACKEND_INTERNAL_ERROR INT32_C(8)

#define MF_BACKEND_CAP_COMPILE (UINT64_C(1) << 0U)
#define MF_BACKEND_CAP_COPY (UINT64_C(1) << 1U)
#define MF_BACKEND_CAP_EVENTS (UINT64_C(1) << 2U)
#define MF_BACKEND_CAP_CANCELLATION (UINT64_C(1) << 3U)
#define MF_BACKEND_CAP_METRICS (UINT64_C(1) << 4U)
#define MF_BACKEND_CAP_POLICY (UINT64_C(1) << 5U)
#define MF_BACKEND_CAP_LAUNCH (UINT64_C(1) << 6U)

typedef int32_t mf_backend_status_v1;
typedef uint64_t mf_backend_instance_v1;
typedef uint64_t mf_backend_context_v1;
typedef uint64_t mf_backend_queue_v1;
typedef uint64_t mf_backend_memory_v1;
typedef uint64_t mf_backend_module_v1;
typedef uint64_t mf_backend_event_v1;
typedef uint64_t mf_backend_graph_v1;
typedef uint64_t mf_backend_comm_op_v1;

#define MF_BACKEND_EXT_DESCRIPTOR_V1 UINT32_C(1)
#define MF_BACKEND_EXT_VULKAN_UNI_V1 UINT32_C(2)
#define MF_BACKEND_EXT_FASTPATH_V1 UINT32_C(3)
#define MF_BACKEND_EXT_COMM_V1 UINT32_C(4)
#define MF_BACKEND_EXT_PROFILING_V1 UINT32_C(5)
#define MF_BACKEND_EXT_POWER_V1 UINT32_C(6)

#define MF_BACKEND_COMM_CAP_IPC_FD (UINT64_C(1) << 0U)
#define MF_BACKEND_COMM_CAP_SYMMETRIC_MEMORY (UINT64_C(1) << 1U)
#define MF_BACKEND_COMM_CAP_PEER_COPY (UINT64_C(1) << 2U)
#define MF_BACKEND_COMM_CAP_COLLECTIVES (UINT64_C(1) << 3U)
#define MF_BACKEND_COMM_CAP_WATCHDOG (UINT64_C(1) << 4U)
#define MF_BACKEND_COMM_CAP_DMA_BUF (UINT64_C(1) << 5U)

#define MF_BACKEND_COLLECTIVE_ALL_REDUCE UINT32_C(1)
#define MF_BACKEND_COLLECTIVE_ALL_GATHER UINT32_C(2)
#define MF_BACKEND_COLLECTIVE_REDUCE_SCATTER UINT32_C(3)
#define MF_BACKEND_COLLECTIVE_BROADCAST UINT32_C(4)
#define MF_BACKEND_COLLECTIVE_ALL_TO_ALL UINT32_C(5)

#define MF_BACKEND_REDUCE_SUM UINT32_C(1)
#define MF_BACKEND_REDUCE_MIN UINT32_C(2)
#define MF_BACKEND_REDUCE_MAX UINT32_C(3)

#define MF_BACKEND_COMM_DTYPE_F32 UINT32_C(1)
#define MF_BACKEND_COMM_DTYPE_F16 UINT32_C(2)
#define MF_BACKEND_COMM_DTYPE_I32 UINT32_C(3)
#define MF_BACKEND_COMM_DTYPE_U8 UINT32_C(4)

#define MF_BACKEND_WATCHDOG_DISARMED UINT32_C(0)
#define MF_BACKEND_WATCHDOG_ARMED UINT32_C(1)
#define MF_BACKEND_WATCHDOG_EXPIRED UINT32_C(2)

#define MF_FASTPATH_CAP_HOST_MAPPED (UINT64_C(1) << 0U)
#define MF_FASTPATH_CAP_DEVICE_LOCAL (UINT64_C(1) << 1U)
#define MF_FASTPATH_CAP_REBAR_UNIFIED (UINT64_C(1) << 2U)
#define MF_FASTPATH_CAP_HUGE_1G (UINT64_C(1) << 3U)
#define MF_FASTPATH_CAP_TRANSFER_QUEUE (UINT64_C(1) << 4U)
#define MF_FASTPATH_CAP_GRAPH_CAPTURE (UINT64_C(1) << 5U)
#define MF_FASTPATH_CAP_QUEUE_WAIT_EVENT (UINT64_C(1) << 6U)
#define MF_FASTPATH_CAP_BATCH_COPY (UINT64_C(1) << 7U)
#define MF_FASTPATH_CAP_RAW_DISPATCH (UINT64_C(1) << 8U)
#define MF_FASTPATH_CAP_HOST_IMPORT (UINT64_C(1) << 9U)

#define MF_BACKEND_MEM_DEFAULT UINT32_C(0)
#define MF_BACKEND_MEM_DEVICE_LOCAL (UINT32_C(1) << 0U)
#define MF_BACKEND_MEM_REBAR_UNIFIED (UINT32_C(1) << 1U)
#define MF_BACKEND_MEM_HOST_CACHED (UINT32_C(1) << 2U)
#define MF_BACKEND_MEM_HOST_PINNED (UINT32_C(1) << 3U)
#define MF_BACKEND_MEM_KV_HUGEPAGE (UINT32_C(1) << 4U)

#define MF_BACKEND_QUEUE_COMPUTE UINT32_C(0)
#define MF_BACKEND_QUEUE_TRANSFER UINT32_C(1)

#define MF_VULKAN_UNI_CAP_ASYNC_COMPUTE (UINT64_C(1) << 0U)
#define MF_VULKAN_UNI_CAP_TRANSFER_QUEUE (UINT64_C(1) << 1U)
#define MF_VULKAN_UNI_CAP_REBAR_UNIFIED (UINT64_C(1) << 2U)
#define MF_VULKAN_UNI_CAP_STORAGE_8BIT (UINT64_C(1) << 3U)
#define MF_VULKAN_UNI_CAP_STORAGE_16BIT (UINT64_C(1) << 4U)
#define MF_VULKAN_UNI_CAP_FLOAT16 (UINT64_C(1) << 5U)
#define MF_VULKAN_UNI_CAP_BFLOAT16 (UINT64_C(1) << 6U)
#define MF_VULKAN_UNI_CAP_INT8 (UINT64_C(1) << 7U)
#define MF_VULKAN_UNI_CAP_INT8_DOT (UINT64_C(1) << 8U)
#define MF_VULKAN_UNI_CAP_COOPMAT_FP16 (UINT64_C(1) << 9U)
#define MF_VULKAN_UNI_CAP_COOPMAT_BF16 (UINT64_C(1) << 10U)
#define MF_VULKAN_UNI_CAP_COOPMAT_I8 (UINT64_C(1) << 11U)
#define MF_VULKAN_UNI_CAP_PUSH_DESCRIPTOR (UINT64_C(1) << 12U)
#define MF_VULKAN_UNI_CAP_EXT_HOST_MEMORY (UINT64_C(1) << 13U)
#define MF_VULKAN_UNI_CAP_SUBGROUP_SIZE_CONTROL (UINT64_C(1) << 14U)
#define MF_VULKAN_UNI_CAP_SHADER_BDA (UINT64_C(1) << 15U)
#define MF_VULKAN_UNI_CAP_TIMESTAMPS (UINT64_C(1) << 16U)

#define MF_BACKEND_CLASS_UNKNOWN UINT32_C(0)
#define MF_BACKEND_CLASS_NATIVE_HARDWARE UINT32_C(1)
#define MF_BACKEND_CLASS_PORTABLE_API UINT32_C(2)
#define MF_BACKEND_CLASS_HOST_REFERENCE UINT32_C(3)

#define MF_BACKEND_DEVICE_KIND_UNKNOWN UINT32_C(0)
#define MF_BACKEND_DEVICE_KIND_CPU UINT32_C(1)
#define MF_BACKEND_DEVICE_KIND_GPU UINT32_C(2)
#define MF_BACKEND_DEVICE_KIND_FPGA UINT32_C(3)
#define MF_BACKEND_DEVICE_KIND_NPU UINT32_C(4)

#define MF_BACKEND_ARCH_GENERIC UINT32_C(0)
#define MF_BACKEND_ARCH_X86_64 UINT32_C(1)
#define MF_BACKEND_ARCH_ARM64 UINT32_C(2)
#define MF_BACKEND_ARCH_RISCV64 UINT32_C(3)
#define MF_BACKEND_ARCH_AMD_RDNA3 UINT32_C(4)
#define MF_BACKEND_ARCH_NVIDIA_CUDA UINT32_C(5)
#define MF_BACKEND_ARCH_VULKAN_SPIRV UINT32_C(6)
#define MF_BACKEND_ARCH_FPGA UINT32_C(7)

#define MF_BACKEND_ARTIFACT_PTX (UINT64_C(1) << 0U)
#define MF_BACKEND_ARTIFACT_SPIRV (UINT64_C(1) << 1U)
#define MF_BACKEND_ARTIFACT_AMD_HSACO (UINT64_C(1) << 2U)
#define MF_BACKEND_ARTIFACT_KERNEL_IR (UINT64_C(1) << 3U)
#define MF_BACKEND_ARTIFACT_SEMANTIC_V1 (UINT64_C(1) << 4U)

#define MF_BACKEND_ARG_FORMAT_PACKED_48B UINT32_C(0)
#define MF_BACKEND_ARG_FORMAT_CPU_BLOCK_V1 UINT32_C(1)
#define MF_BACKEND_ARG_FORMAT_RAW_KERNARG UINT32_C(2)

/* Optional buffer access hints carried in PACKED_48B subkind (offset 4) for
 * kind==1 (buffer) arguments. Default 0 preserves conservative read-write safety. */
#define MF_BACKEND_ARG_BUFFER_ACCESS_RW UINT32_C(0)
#define MF_BACKEND_ARG_BUFFER_ACCESS_RO UINT32_C(1)
#define MF_BACKEND_ARG_BUFFER_ACCESS_WO UINT32_C(2)

#define MF_BACKEND_COPY_FLAG_HOST_SOURCE (UINT32_C(1) << 0U)
#define MF_BACKEND_COPY_FLAG_HOST_DESTINATION (UINT32_C(1) << 1U)

typedef struct mf_backend_extension_header_v1 {
  uint32_t extension_id;
  uint32_t struct_size;
  const void* next;
} mf_backend_extension_header_v1;

typedef struct mf_backend_descriptor_ext_v1 {
  mf_backend_extension_header_v1 header;
  uint32_t backend_class;
  uint32_t argument_format;
  uint64_t artifact_formats;
  uint8_t backend_id[64];
  uint32_t device_kind;
  uint32_t target_arch;
  uint64_t reserved[3];
} mf_backend_descriptor_ext_v1;

typedef struct mf_backend_vulkan_uni_device_caps_v1 {
  uint32_t struct_size;
  uint32_t vendor_id;
  uint32_t device_id;
  uint32_t device_type;
  uint32_t api_version;
  uint32_t driver_version;
  uint32_t subgroup_size_min;
  uint32_t subgroup_size_max;
  uint32_t preferred_subgroup_size;
  uint32_t max_push_constants_bytes;
  uint32_t max_shared_memory_bytes;
  uint32_t max_workgroup_invocations;
  uint32_t compute_queue_count;
  uint32_t coopmat_m;
  uint32_t coopmat_n;
  uint32_t coopmat_k;
  uint64_t capability_flags;
  uint64_t device_local_bytes;
  uint64_t rebar_direct_bytes;
  uint64_t reserved[2];
} mf_backend_vulkan_uni_device_caps_v1;

typedef struct mf_backend_vulkan_uni_ext_v1 {
  mf_backend_extension_header_v1 header;
  mf_backend_status_v1 (*query_device_caps)(mf_backend_instance_v1 instance, uint32_t device_index,
                                            mf_backend_vulkan_uni_device_caps_v1* out_caps);
  mf_backend_status_v1 (*flush_queue)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue);
  /* Reusable command-graph capture and replay (zero per-step CPU recording). */
  mf_backend_status_v1 (*begin_capture)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue);
  mf_backend_status_v1 (*end_capture)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                      mf_backend_graph_v1* out_graph);
  mf_backend_status_v1 (*replay_graph)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                       mf_backend_graph_v1 graph,
                                       mf_backend_event_v1 completion_event);
  void (*destroy_graph)(mf_backend_instance_v1 instance, mf_backend_graph_v1 graph);
  /* Zero-copy host pointer import via VK_EXT_external_memory_host when supported. */
  mf_backend_status_v1 (*import_host_memory)(mf_backend_instance_v1 instance,
                                             mf_backend_context_v1 context, void* host_ptr,
                                             uint64_t byte_count,
                                             mf_backend_memory_v1* out_memory);
  /* GPU-side cross-queue timeline semaphore wait (zero CPU stall). */
  mf_backend_status_v1 (*queue_wait_event)(mf_backend_instance_v1 instance,
                                           mf_backend_queue_v1 queue, mf_backend_event_v1 event);
  /* Query host-mapped pointer (NULL if not host-visible) and 64-bit GPU BDA. */
  mf_backend_status_v1 (*get_memory_info)(mf_backend_instance_v1 instance,
                                          mf_backend_memory_v1 memory, void** out_mapped_ptr,
                                          uint64_t* out_device_address);
  /* Allocate HOST_VISIBLE | HOST_COHERENT | HOST_CACHED GPU-accessible memory. */
  mf_backend_status_v1 (*allocate_host_cached)(mf_backend_instance_v1 instance,
                                               mf_backend_context_v1 context, uint64_t byte_count,
                                               uint64_t alignment,
                                               mf_backend_memory_v1* out_memory);
  /* Zero-overhead raw BDA push-constant compute dispatch. */
  mf_backend_status_v1 (*submit_raw_bda)(mf_backend_instance_v1 instance,
                                         mf_backend_queue_v1 queue, mf_backend_module_v1 module,
                                         const void* push_bytes, uint32_t push_size,
                                         uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                         uint32_t flags);
} mf_backend_vulkan_uni_ext_v1;

#define MF_VULKAN_UNI_DISPATCH_NO_BARRIER (UINT32_C(1) << 0U)
#define MF_VULKAN_UNI_DISPATCH_FLUSH_NOW (UINT32_C(1) << 1U)
#define MF_VULKAN_UNI_DISPATCH_FLUSH_ASYNC (UINT32_C(1) << 2U)

#define MF_FASTPATH_DISPATCH_NO_BARRIER MF_VULKAN_UNI_DISPATCH_NO_BARRIER
#define MF_FASTPATH_DISPATCH_FLUSH_NOW MF_VULKAN_UNI_DISPATCH_FLUSH_NOW
#define MF_FASTPATH_DISPATCH_FLUSH_ASYNC MF_VULKAN_UNI_DISPATCH_FLUSH_ASYNC

struct mf_backend_copy_v1;

typedef struct mf_backend_fastpath_caps_v1 {
  uint32_t struct_size;
  uint32_t preferred_subgroup_size;
  uint32_t max_push_constants_bytes;
  uint32_t max_shared_memory_bytes;
  uint64_t capability_flags;
  uint64_t min_buffer_alignment;
  uint64_t min_host_import_alignment;
  uint64_t device_local_bytes;
  uint64_t host_visible_bytes;
  uint64_t reserved[3];
} mf_backend_fastpath_caps_v1;

typedef struct mf_backend_fastpath_ext_v1 {
  mf_backend_extension_header_v1 header;
  mf_backend_status_v1 (*query_fastpath_caps)(mf_backend_instance_v1 instance,
                                              uint32_t device_index,
                                              mf_backend_fastpath_caps_v1* out_caps);
  mf_backend_status_v1 (*allocate_memory_ex)(mf_backend_instance_v1 instance,
                                             mf_backend_context_v1 context, uint64_t byte_count,
                                             uint64_t alignment, uint32_t memory_flags,
                                             mf_backend_memory_v1* out_memory);
  mf_backend_status_v1 (*import_host_memory)(mf_backend_instance_v1 instance,
                                             mf_backend_context_v1 context, void* host_ptr,
                                             uint64_t byte_count,
                                             mf_backend_memory_v1* out_memory);
  mf_backend_status_v1 (*get_memory_info)(mf_backend_instance_v1 instance,
                                          mf_backend_memory_v1 memory, void** out_mapped_ptr,
                                          uint64_t* out_device_address);
  mf_backend_status_v1 (*create_queue_ex)(mf_backend_instance_v1 instance,
                                          mf_backend_context_v1 context, uint32_t queue_kind,
                                          uint32_t flags, mf_backend_queue_v1* out_queue);
  mf_backend_status_v1 (*flush_queue)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue);
  mf_backend_status_v1 (*queue_wait_event)(mf_backend_instance_v1 instance,
                                           mf_backend_queue_v1 queue, mf_backend_event_v1 event);
  mf_backend_status_v1 (*copy_batch)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                     const struct mf_backend_copy_v1* copies, uint32_t copy_count,
                                     mf_backend_event_v1 completion_event);
  mf_backend_status_v1 (*begin_capture)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue);
  mf_backend_status_v1 (*end_capture)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                      mf_backend_graph_v1* out_graph);
  mf_backend_status_v1 (*replay_graph)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                       mf_backend_graph_v1 graph,
                                       mf_backend_event_v1 completion_event);
  void (*destroy_graph)(mf_backend_instance_v1 instance, mf_backend_graph_v1 graph);
  mf_backend_status_v1 (*submit_raw)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                     mf_backend_module_v1 module, const void* push_bytes,
                                     uint32_t push_size, uint32_t grid_x, uint32_t grid_y,
                                     uint32_t grid_z, uint32_t flags);
} mf_backend_fastpath_ext_v1;

typedef struct mf_backend_comm_caps_v1 {
  uint32_t struct_size;
  uint32_t max_ranks;
  uint64_t capability_flags;
  uint64_t ipc_alignment_bytes;
  uint64_t symmetric_granularity_bytes;
  uint64_t reserved[3];
} mf_backend_comm_caps_v1;

typedef struct mf_backend_ipc_handle_v1 {
  uint32_t struct_size;
  uint32_t flags;
  int32_t fd;
  uint32_t reserved_word;
  uint64_t byte_count;
  uint64_t offset;
  uint8_t opaque[64];
} mf_backend_ipc_handle_v1;

typedef struct mf_backend_collective_desc_v1 {
  uint32_t struct_size;
  uint32_t op;
  uint32_t reduce_op;
  uint32_t dtype;
  uint32_t rank_count;
  uint32_t root_rank;
  uint64_t element_count;
  const mf_backend_memory_v1* send_buffers;
  const uint64_t* send_offsets;
  const mf_backend_memory_v1* recv_buffers;
  const uint64_t* recv_offsets;
  uint64_t timeout_ns;
  uint64_t reserved[2];
} mf_backend_collective_desc_v1;

typedef struct mf_backend_watchdog_status_v1 {
  uint32_t struct_size;
  uint32_t state;
  mf_backend_status_v1 error_code;
  uint32_t reserved_word;
  uint64_t elapsed_ns;
  uint64_t timeout_ns;
  uint64_t reserved[2];
} mf_backend_watchdog_status_v1;

typedef struct mf_backend_comm_ext_v1 {
  mf_backend_extension_header_v1 header;
  mf_backend_status_v1 (*query_comm_caps)(mf_backend_instance_v1 instance, uint32_t device_index,
                                          mf_backend_comm_caps_v1* out_caps);
  mf_backend_status_v1 (*allocate_symmetric_memory)(mf_backend_instance_v1 instance,
                                                    mf_backend_context_v1 context,
                                                    uint64_t byte_count, uint64_t alignment,
                                                    mf_backend_memory_v1* out_memory);
  mf_backend_status_v1 (*export_ipc_memory)(mf_backend_instance_v1 instance,
                                            mf_backend_memory_v1 memory,
                                            mf_backend_ipc_handle_v1* out_handle);
  mf_backend_status_v1 (*import_ipc_memory)(mf_backend_instance_v1 instance,
                                            mf_backend_context_v1 context,
                                            const mf_backend_ipc_handle_v1* handle,
                                            mf_backend_memory_v1* out_memory);
  mf_backend_status_v1 (*peer_copy)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                    mf_backend_memory_v1 dst_memory, uint64_t dst_offset,
                                    mf_backend_memory_v1 src_memory, uint64_t src_offset,
                                    uint64_t byte_count, mf_backend_event_v1 completion_event);
  mf_backend_status_v1 (*collective_issue)(mf_backend_instance_v1 instance,
                                           mf_backend_queue_v1 queue,
                                           const mf_backend_collective_desc_v1* desc,
                                           mf_backend_comm_op_v1* out_op);
  mf_backend_status_v1 (*collective_complete)(mf_backend_instance_v1 instance,
                                              mf_backend_comm_op_v1 op, uint64_t timeout_ns);
  mf_backend_status_v1 (*watchdog_arm)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                       uint64_t timeout_ns);
  mf_backend_status_v1 (*watchdog_poll)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                        mf_backend_watchdog_status_v1* out_status);
  mf_backend_status_v1 (*watchdog_reset)(mf_backend_instance_v1 instance,
                                         mf_backend_queue_v1 queue);
} mf_backend_comm_ext_v1;

#define MF_BACKEND_TS_FLAG_FROM_GRAPH UINT32_C(1)

typedef struct mf_backend_timestamp_record_v1 {
  uint32_t scope_id;
  uint32_t flags;
  uint64_t start_ticks;
  uint64_t end_ticks;
  uint64_t duration_ns;
} mf_backend_timestamp_record_v1;

/* Additive GPU hardware timestamp / ping-pong in-graph profiling extension.
 * Zero ABI impact on backends that do not advertise MF_BACKEND_EXT_PROFILING_V1. */
typedef struct mf_backend_profiling_ext_v1 {
  mf_backend_extension_header_v1 header;
  mf_backend_status_v1 (*query_timestamp_info)(mf_backend_instance_v1 instance,
                                               uint32_t device_index, float* out_period_ns,
                                               uint32_t* out_valid_bits);
  mf_backend_status_v1 (*queue_set_timestamps)(mf_backend_instance_v1 instance,
                                               mf_backend_queue_v1 queue, uint32_t enable,
                                               uint32_t max_scopes);
  mf_backend_status_v1 (*queue_begin_scope)(mf_backend_instance_v1 instance,
                                            mf_backend_queue_v1 queue, uint32_t scope_id);
  mf_backend_status_v1 (*queue_end_scope)(mf_backend_instance_v1 instance,
                                          mf_backend_queue_v1 queue, uint32_t scope_id);
  mf_backend_status_v1 (*queue_read_timestamps)(mf_backend_instance_v1 instance,
                                                mf_backend_queue_v1 queue,
                                                mf_backend_timestamp_record_v1* out_records,
                                                uint32_t capacity, uint32_t* out_count);
  mf_backend_status_v1 (*graph_read_timestamps)(mf_backend_instance_v1 instance,
                                                mf_backend_graph_v1 graph,
                                                mf_backend_timestamp_record_v1* out_records,
                                                uint32_t capacity, uint32_t* out_count);
} mf_backend_profiling_ext_v1;

/* Additive GPU model-scoped power/efficiency control & telemetry extension.
 * Zero ABI impact on backends that do not advertise MF_BACKEND_EXT_POWER_V1. */
typedef struct mf_backend_power_ext_v1 {
  mf_backend_extension_header_v1 header;
  mf_backend_status_v1 (*query_power_caps)(mf_backend_instance_v1 instance, uint32_t device_index,
                                           mf_power_caps_v1* out_caps);
  mf_backend_status_v1 (*get_power_policy)(mf_backend_instance_v1 instance, uint32_t device_index,
                                           mf_power_policy_v1* out_policy);
  mf_backend_status_v1 (*set_power_policy)(mf_backend_instance_v1 instance, uint32_t device_index,
                                           const mf_power_policy_v1* policy,
                                           mf_power_telemetry_v1* out_telemetry);
  mf_backend_status_v1 (*read_power_telemetry)(mf_backend_instance_v1 instance,
                                               uint32_t device_index,
                                               mf_power_telemetry_v1* out_telemetry);
  mf_backend_status_v1 (*restore_power_defaults)(mf_backend_instance_v1 instance,
                                                 uint32_t device_index);
} mf_backend_power_ext_v1;

typedef struct mf_backend_api_header_v1 {
  uint32_t abi_version;
  uint32_t struct_size;
  uint64_t capabilities;
  const void* extensions;
} mf_backend_api_header_v1;

typedef struct mf_backend_host_api_v1 {
  uint32_t abi_version;
  uint32_t struct_size;
  void* host_context;
  void (*log)(void* host_context, uint32_t level, const char* message, uint64_t message_size);
  const void* extensions;
} mf_backend_host_api_v1;

typedef struct mf_backend_device_info_v1 {
  uint32_t struct_size;
  uint32_t backend_device_index;
  uint64_t capability_bits;
  uint64_t memory_capacity_bytes;
  uint32_t virtual_compute_capability;
  uint32_t numa_node;
  uint8_t backend_uuid[16];
  uint8_t display_name[64];
  uint64_t reserved[4];
} mf_backend_device_info_v1;

typedef struct mf_backend_compile_request_v1 {
  uint32_t struct_size;
  uint32_t input_kind;
  const uint8_t* input_bytes;
  uint64_t input_size;
  const uint8_t* options_bytes;
  uint64_t options_size;
  uint64_t capability_profile;
  const void* extensions;
} mf_backend_compile_request_v1;

typedef struct mf_backend_launch_v1 {
  uint32_t struct_size;
  uint32_t flags;
  mf_backend_module_v1 module;
  uint64_t kernel_id;
  const uint8_t* argument_bytes;
  uint64_t argument_size;
  uint32_t grid[3];
  uint32_t block[3];
  uint32_t dynamic_shared_bytes;
  uint32_t reserved_word;
} mf_backend_launch_v1;

typedef struct mf_backend_copy_v1 {
  uint32_t struct_size;
  uint32_t flags;
  mf_backend_memory_v1 destination;
  uint64_t destination_offset;
  mf_backend_memory_v1 source;
  uint64_t source_offset;
  uint64_t byte_count;
  uint64_t reserved[2];
} mf_backend_copy_v1;

typedef struct mf_backend_metrics_v1 {
  uint32_t struct_size;
  uint32_t state;
  uint64_t committed_work_items;
  uint64_t completed_work_items;
  uint64_t active_time_ns;
  uint64_t memory_used_bytes;
  uint64_t sample_time_ns;
  uint64_t reserved[3];
} mf_backend_metrics_v1;

typedef struct mf_backend_policy_v1 {
  uint32_t struct_size;
  uint32_t flags;
  uint64_t memory_quota_bytes;
  uint64_t execution_quota_ns;
  uint64_t policy_bits;
  uint64_t reserved[3];
} mf_backend_policy_v1;

typedef struct mf_backend_api_v1 {
  mf_backend_api_header_v1 header;
  mf_backend_status_v1 (*create_instance)(const mf_backend_host_api_v1* host_api,
                                          mf_backend_instance_v1* out_instance);
  void (*destroy_instance)(mf_backend_instance_v1 instance);
  mf_backend_status_v1 (*enumerate_devices)(mf_backend_instance_v1 instance, uint32_t* inout_count,
                                            mf_backend_device_info_v1* devices);
  mf_backend_status_v1 (*compile)(mf_backend_instance_v1 instance,
                                  const mf_backend_compile_request_v1* request,
                                  uint8_t* artifact_bytes, uint64_t* inout_artifact_size);
  mf_backend_status_v1 (*load_module)(mf_backend_instance_v1 instance, uint32_t device_index,
                                      const uint8_t* artifact_bytes, uint64_t artifact_size,
                                      mf_backend_module_v1* out_module);
  void (*unload_module)(mf_backend_instance_v1 instance, mf_backend_module_v1 module);
  mf_backend_status_v1 (*create_context)(mf_backend_instance_v1 instance, uint32_t device_index,
                                         mf_backend_context_v1* out_context);
  void (*destroy_context)(mf_backend_instance_v1 instance, mf_backend_context_v1 context);
  mf_backend_status_v1 (*create_queue)(mf_backend_instance_v1 instance,
                                       mf_backend_context_v1 context,
                                       mf_backend_queue_v1* out_queue);
  void (*destroy_queue)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue);
  mf_backend_status_v1 (*allocate_memory)(mf_backend_instance_v1 instance,
                                          mf_backend_context_v1 context, uint64_t byte_count,
                                          uint64_t alignment, mf_backend_memory_v1* out_memory);
  void (*free_memory)(mf_backend_instance_v1 instance, mf_backend_memory_v1 memory);
  mf_backend_status_v1 (*submit)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                 const mf_backend_launch_v1* launch,
                                 mf_backend_event_v1 completion_event);
  mf_backend_status_v1 (*copy)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                               const mf_backend_copy_v1* copy,
                               mf_backend_event_v1 completion_event);
  mf_backend_status_v1 (*create_event)(mf_backend_instance_v1 instance,
                                       mf_backend_context_v1 context,
                                       mf_backend_event_v1* out_event);
  void (*destroy_event)(mf_backend_instance_v1 instance, mf_backend_event_v1 event);
  mf_backend_status_v1 (*query_event)(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                      uint32_t* out_complete);
  mf_backend_status_v1 (*wait_event)(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                     uint64_t timeout_ns);
  mf_backend_status_v1 (*synchronize_queue)(mf_backend_instance_v1 instance,
                                            mf_backend_queue_v1 queue, uint64_t timeout_ns);
  mf_backend_status_v1 (*cancel_queue)(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue);
  mf_backend_status_v1 (*read_metrics)(mf_backend_instance_v1 instance, uint32_t device_index,
                                       mf_backend_metrics_v1* metrics);
  mf_backend_status_v1 (*set_policy)(mf_backend_instance_v1 instance, uint32_t device_index,
                                     const mf_backend_policy_v1* policy);
} mf_backend_api_v1;

typedef const mf_backend_api_v1* (*mf_backend_get_api_v1_fn)(void);

static inline mf_backend_status_v1 mf_backend_api_validate_v1(const mf_backend_api_v1* api,
                                                              uint32_t required_size,
                                                              uint64_t required_capabilities) {
  if (api == (const mf_backend_api_v1*)0 || api->header.abi_version != MF_BACKEND_ABI_VERSION_1 ||
      api->header.struct_size < required_size ||
      (api->header.capabilities & required_capabilities) != required_capabilities) {
    return MF_BACKEND_UNSUPPORTED;
  }
  return MF_BACKEND_SUCCESS;
}

static inline const mf_backend_descriptor_ext_v1*
mf_backend_find_descriptor_v1(const mf_backend_api_v1* api) {
  const mf_backend_extension_header_v1* ext =
      api != (const mf_backend_api_v1*)0
          ? (const mf_backend_extension_header_v1*)api->header.extensions
          : (const mf_backend_extension_header_v1*)0;
  uint32_t hops = 0U;
  while (ext != (const mf_backend_extension_header_v1*)0 && hops < UINT32_C(16)) {
    if (ext->extension_id == MF_BACKEND_EXT_DESCRIPTOR_V1 &&
        ext->struct_size >= (uint32_t)sizeof(mf_backend_descriptor_ext_v1)) {
      return (const mf_backend_descriptor_ext_v1*)ext;
    }
    ext = (const mf_backend_extension_header_v1*)ext->next;
    ++hops;
  }
  return (const mf_backend_descriptor_ext_v1*)0;
}

static inline const mf_backend_vulkan_uni_ext_v1*
mf_backend_find_vulkan_uni_ext_v1(const mf_backend_api_v1* api) {
  const mf_backend_extension_header_v1* ext =
      api != (const mf_backend_api_v1*)0
          ? (const mf_backend_extension_header_v1*)api->header.extensions
          : (const mf_backend_extension_header_v1*)0;
  uint32_t hops = 0U;
  while (ext != (const mf_backend_extension_header_v1*)0 && hops < UINT32_C(16)) {
    if (ext->extension_id == MF_BACKEND_EXT_VULKAN_UNI_V1 &&
        ext->struct_size >= (uint32_t)sizeof(mf_backend_vulkan_uni_ext_v1)) {
      return (const mf_backend_vulkan_uni_ext_v1*)ext;
    }
    ext = (const mf_backend_extension_header_v1*)ext->next;
    ++hops;
  }
  return (const mf_backend_vulkan_uni_ext_v1*)0;
}

static inline const mf_backend_fastpath_ext_v1*
mf_backend_find_fastpath_ext_v1(const mf_backend_api_v1* api) {
  const mf_backend_extension_header_v1* ext =
      api != (const mf_backend_api_v1*)0
          ? (const mf_backend_extension_header_v1*)api->header.extensions
          : (const mf_backend_extension_header_v1*)0;
  uint32_t hops = 0U;
  while (ext != (const mf_backend_extension_header_v1*)0 && hops < UINT32_C(16)) {
    if (ext->extension_id == MF_BACKEND_EXT_FASTPATH_V1 &&
        ext->struct_size >= (uint32_t)sizeof(mf_backend_fastpath_ext_v1)) {
      return (const mf_backend_fastpath_ext_v1*)ext;
    }
    ext = (const mf_backend_extension_header_v1*)ext->next;
    ++hops;
  }
  return (const mf_backend_fastpath_ext_v1*)0;
}

static inline const mf_backend_comm_ext_v1*
mf_backend_find_comm_ext_v1(const mf_backend_api_v1* api) {
  const mf_backend_extension_header_v1* ext =
      api != (const mf_backend_api_v1*)0
          ? (const mf_backend_extension_header_v1*)api->header.extensions
          : (const mf_backend_extension_header_v1*)0;
  uint32_t hops = 0U;
  while (ext != (const mf_backend_extension_header_v1*)0 && hops < UINT32_C(16)) {
    if (ext->extension_id == MF_BACKEND_EXT_COMM_V1 &&
        ext->struct_size >= (uint32_t)sizeof(mf_backend_comm_ext_v1)) {
      return (const mf_backend_comm_ext_v1*)ext;
    }
    ext = (const mf_backend_extension_header_v1*)ext->next;
    ++hops;
  }
  return (const mf_backend_comm_ext_v1*)0;
}

static inline const mf_backend_profiling_ext_v1*
mf_backend_find_profiling_ext_v1(const mf_backend_api_v1* api) {
  const mf_backend_extension_header_v1* ext =
      api != (const mf_backend_api_v1*)0
          ? (const mf_backend_extension_header_v1*)api->header.extensions
          : (const mf_backend_extension_header_v1*)0;
  uint32_t hops = 0U;
  while (ext != (const mf_backend_extension_header_v1*)0 && hops < UINT32_C(16)) {
    if (ext->extension_id == MF_BACKEND_EXT_PROFILING_V1 &&
        ext->struct_size >= (uint32_t)sizeof(mf_backend_profiling_ext_v1)) {
      return (const mf_backend_profiling_ext_v1*)ext;
    }
    ext = (const mf_backend_extension_header_v1*)ext->next;
    ++hops;
  }
  return (const mf_backend_profiling_ext_v1*)0;
}

static inline const mf_backend_power_ext_v1*
mf_backend_find_power_ext_v1(const mf_backend_api_v1* api) {
  const mf_backend_extension_header_v1* ext =
      api != (const mf_backend_api_v1*)0
          ? (const mf_backend_extension_header_v1*)api->header.extensions
          : (const mf_backend_extension_header_v1*)0;
  uint32_t hops = 0U;
  while (ext != (const mf_backend_extension_header_v1*)0 && hops < UINT32_C(16)) {
    if (ext->extension_id == MF_BACKEND_EXT_POWER_V1 &&
        ext->struct_size >= (uint32_t)sizeof(mf_backend_power_ext_v1)) {
      return (const mf_backend_power_ext_v1*)ext;
    }
    ext = (const mf_backend_extension_header_v1*)ext->next;
    ++hops;
  }
  return (const mf_backend_power_ext_v1*)0;
}

#ifdef __cplusplus
}
#endif

#endif
