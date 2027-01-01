#ifndef METAFLUX_CUDA_PROVIDER_INTERNAL_H
#define METAFLUX_CUDA_PROVIDER_INTERNAL_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "managed-renames.h"

#ifndef METAFLUX_CUDA_ABI_INTERNAL
#define METAFLUX_CUDA_ABI_INTERNAL 1
#endif

#include "metaflux/adapters/cuda/driver/provider.h"

#include "metaflux/runtime/client/fastpath.h"
#include "metaflux/contracts/protocol/client.h"
#ifndef METAFLUX_PROVIDER_CDEV
#define METAFLUX_PROVIDER_CDEV 0
#endif
#if METAFLUX_PROVIDER_CDEV
#include "metaflux/transport/cdev.h"
#endif

#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

int mf_cuda_entry_trace_enabled(void);

#define MF_ENTRY_TRACE()                                                                           \
  do {                                                                                             \
    if (mf_cuda_entry_trace_enabled() != 0) {                                                      \
      fprintf(stderr, "MF_ENTRY %s\n", __func__);                                                  \
    }                                                                                              \
  } while (0)

#define MF_ENTRY_RET(expr)                                                                         \
  do {                                                                                             \
    CUresult _mf_entry_rc = (expr);                                                                \
    if (mf_cuda_entry_trace_enabled() != 0) {                                                      \
      fprintf(stderr, "MF_ENTRY_RET %s -> %d\n", __func__, (int)_mf_entry_rc);                     \
    }                                                                                              \
    return _mf_entry_rc;                                                                           \
  } while (0)

#define MF_CUDA_OBJECT_CAPACITY UINT32_C(256)
/* Framework clients (torch) register hundreds of fatbins through the CUDA 12
   library intake; each deferred module needs a record. The token index field
   is 16-bit, so 4096 stays well inside the encoding. */
#define MF_CUDA_MODULE_CAPACITY UINT32_C(4096)
/* Oversubscribed multi-GiB (up to 96 GiB) inference & AdamW training register
   thousands of device/managed/host buffers simultaneously via CUDACachingAllocator. */
#define MF_CUDA_MEMORY_CAPACITY UINT32_C(24576)
/* Broad PyTorch workloads resolve thousands of distinct CUDA kernel symbols
   across modules in a single process (<= MF_CUDA_MODULE_CAPACITY for token decoding). */
#define MF_CUDA_FUNCTION_CAPACITY UINT32_C(4096)

#define MF_CUDA_CONTEXT_STACK_CAPACITY UINT32_C(16)
#define MF_CUDA_PENDING_CAPACITY UINT32_C(512)
#define MF_CUDA_ARGUMENT_CACHE_CAPACITY UINT32_C(16384)
#define MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY UINT32_C(32768)
#define MF_CUDA_MEMORY_ADDR_HASH_CAPACITY UINT32_C(65536)
#define MF_CUDA_MEMORY_MRU_CAPACITY UINT32_C(16)
#define MF_CUDA_H2D_STAGE_SLOTS UINT32_C(4)
#define MF_CUDA_H2D_STAGE_MIN_BYTES (UINT64_C(1) * UINT64_C(1024) * UINT64_C(1024))
#define MF_CUDA_H2D_STAGE_MAX_BYTES (UINT64_C(16) * UINT64_C(1024) * UINT64_C(1024))
#define MF_CUDA_COPY_CACHE_CAPACITY UINT32_C(256)
#define MF_CUDA_BASELINE_CACHE_CAPACITY UINT32_C(256)
#define MF_CUDA_LAUNCH_ARGUMENT_CAPACITY UINT32_C(64)
#define MF_CUDA_LAUNCH_BUFFER_CAPACITY UINT32_C(32)
#define MF_CUDA_LAUNCH_BATCH_MAX UINT32_C(64)
#define MF_CUDA_NORMALIZED_KIND_U32 UINT32_C(1)
#define MF_CUDA_NORMALIZED_KIND_F32 UINT32_C(2)
#define MF_CUDA_NORMALIZED_KIND_F64 UINT32_C(3)
/* One destination, N sources, N lengths, and one total must fit in 64 entries. */
#define MF_CUDA_CONCAT_SOURCE_CAPACITY (MF_CUDA_LAUNCH_BUFFER_CAPACITY - UINT32_C(1))
#define MF_CUDA_COPY_ARGUMENT_SIZE                                                                 \
  (sizeof(mf_argument_block_header_v1) +                                                           \
   ((size_t)MF_COPY_REGION_ARGUMENT_ENTRY_COUNT_V1 * sizeof(mf_argument_entry_v1)))
#define MF_CUDA_WAIT_NS UINT64_C(5000000000)
#define MF_CUDA_WAIT_SLICE_NS UINT64_C(1000000)
#define MF_CUDA_ADDRESS_BASE UINT64_C(0x10000000)
#define MF_CUDA_ADDRESS_GUARD UINT64_C(4096)
#define MF_CUDA_INDEX_NONE UINT32_MAX
#define MF_CUDA_MEM_ARG_UNLINKED ((int32_t)UINT32_C(0xfefefefe))

#define MF_CUDA_CONSUME_NONBLOCKING UINT32_C(0)
#define MF_CUDA_CONSUME_BLOCKING_LOCKED UINT32_C(1)
#define MF_CUDA_CONSUME_BLOCKING_COOPERATIVE UINT32_C(2)

#define MF_CUDA_OBJECT_DEVICE MF_OBJECT_TYPE_CONTEXT
#define MF_CUDA_OBJECT_CONTEXT MF_OBJECT_TYPE_CONTEXT
#define MF_CUDA_OBJECT_MODULE MF_OBJECT_TYPE_MODULE
#define MF_CUDA_OBJECT_FUNCTION MF_OBJECT_TYPE_MODULE
#define MF_CUDA_OBJECT_MEMORY MF_OBJECT_TYPE_DEVICE_MEMORY
#define MF_CUDA_OBJECT_STREAM MF_OBJECT_TYPE_QUEUE
#define MF_CUDA_OBJECT_EVENT MF_OBJECT_TYPE_EVENT

#define MF_CUDA_TAG_CONTEXT UINT64_C(0x4355000000000000)
#define MF_CUDA_TAG_MODULE UINT64_C(0x4d4f000000000000)
#define MF_CUDA_TAG_FUNCTION UINT64_C(0x4655000000000000)
#define MF_CUDA_TAG_STREAM UINT64_C(0x5354000000000000)
#define MF_CUDA_TAG_EVENT UINT64_C(0x4556000000000000)
#define MF_CUDA_TAG_MASK UINT64_C(0xffff000000000000)
#define MF_CUDA_INDEX_MASK UINT64_C(0x0000ffff00000000)
#define MF_CUDA_GENERATION_MASK UINT64_C(0x00000000ffffffff)

#define MF_CUDA_COPY_H2D UINT32_C(1)
#define MF_CUDA_COPY_D2H UINT32_C(2)
#define MF_CUDA_COPY_D2D UINT32_C(3)
#define MF_CUDA_MATERIALIZED_POINTER UINT32_C(0x80000000)
#define MF_CUDA_MEMORY_FLAG_MANAGED UINT32_C(0x80000000)
#define MF_CUDA_MEMORY_FLAG_HOST_PINNED UINT32_C(0x40000000)
#define MF_CUDA_MEMORY_FLAG_HOST_REGISTERED UINT32_C(0x20000000)
#define MF_CUDA_MEMORY_FLAG_MEMFD_BACKED UINT32_C(0x10000000)
#define MF_CUDA_MEMORY_FLAG_READ_MOSTLY UINT32_C(0x08000000)
#define MF_CUDA_MEMORY_FLAG_PREFERRED_LOCATION UINT32_C(0x04000000)
#define MF_CUDA_MEMORY_FLAG_ACCESSED_BY UINT32_C(0x02000000)
#define MF_CUDA_MEMORY_HOST_FLAGS_MASK UINT32_C(0x0000ffff)

#define MF_CUDA_SUBMISSION_UNIX UINT32_C(0)
#define MF_CUDA_SUBMISSION_CDEV UINT32_C(1)

#define MF_CUDA_PENDING_STATE_FREE UINT32_C(0)
#define MF_CUDA_PENDING_STATE_PREPARING UINT32_C(1)
#define MF_CUDA_PENDING_STATE_SUBMITTED UINT32_C(2)
#define MF_CUDA_PENDING_STATE_COMPLETING UINT32_C(3)
#define MF_CUDA_PENDING_STATE_COMPLETION_READY UINT32_C(4)
#define MF_CUDA_PENDING_STATE_FINALIZING UINT32_C(5)
#define MF_CUDA_PENDING_STATE_COMPLETED UINT32_C(6)
#define MF_CUDA_PENDING_TAG_MAX (UINT64_MAX >> 8U)

#define MF_CUDA_ASYNC_ERROR_FREE UINT32_C(0)
#define MF_CUDA_ASYNC_ERROR_WRITING UINT32_C(1)
#define MF_CUDA_ASYNC_ERROR_READY UINT32_C(2)

#define MF_CUDA_CACHE_FREE UINT32_C(0)
#define MF_CUDA_CACHE_WRITING UINT32_C(1)
#define MF_CUDA_CACHE_READY UINT32_C(2)

typedef struct mf_cuda_object {
  uint64_t id;
  uint64_t remote_id;
  uint64_t remote_generation;
  uint64_t materialized_id;
  uint64_t materialized_generation;
  uint64_t address;
  uint64_t size;
  uint32_t generation;
  uint32_t active;
  uint32_t type;
  uint32_t device_index;
  uint32_t owner_context;
  uint32_t flags;
  uint32_t aux;
  uint32_t reserved;
  uint64_t last_request;
  uint64_t default_stream_last_request;
  uint32_t record_stream_index;
  uint32_t record_stream_generation;
  int32_t completion_status;
  uint32_t completion_reserved;
  mf_generation_handle_v1 handle;
  void* host_ptr;
  size_t host_mapped_bytes;
  mf_client_payload_v1 host_payload;
  uint32_t host_owner_context;
  uint32_t host_owner_generation;
} mf_cuda_object;

static inline int mf_cuda_memory_accessible_in_context(const mf_cuda_object* memory,
                                                       uint32_t context_index) {
  if (memory == (const mf_cuda_object*)0) {
    return 0;
  }
  if (memory->owner_context == context_index) {
    return 1;
  }
  if (memory->owner_context == MF_CUDA_INDEX_NONE &&
      (memory->flags & (MF_CUDA_MEMORY_FLAG_HOST_PINNED | MF_CUDA_MEMORY_FLAG_HOST_REGISTERED |
                        MF_CUDA_MEMORY_FLAG_MANAGED)) != UINT32_C(0)) {
    if (memory->host_owner_context == context_index ||
        memory->host_owner_context == MF_CUDA_INDEX_NONE) {
      return 1;
    }
    if ((memory->flags & MF_CUDA_MEMORY_FLAG_MANAGED) != UINT32_C(0) ||
        (memory->flags & UINT32_C(0x1)) != UINT32_C(0)) {
      return 1;
    }
  }
  return 0;
}

typedef enum mf_cuda_pending_kind {
  MF_CUDA_PENDING_GENERIC,
  MF_CUDA_PENDING_COPY,
  MF_CUDA_PENDING_LAUNCH,
  MF_CUDA_PENDING_EVENT_RECORD,
  MF_CUDA_PENDING_EVENT_WAIT
} mf_cuda_pending_kind;

typedef struct mf_cuda_pending {
  mf_client_payload_v1 host_payload;
  void* host_destination;
  uint64_t host_byte_count;
  uint64_t host_id;
  uint64_t host_generation;
  uint64_t argument_id;
  uint64_t argument_generation;
  uint64_t request_id;
  uint32_t context_index;
  uint32_t context_generation;
  uint32_t stream_index;
  uint32_t stream_generation;
  uint32_t event_index;
  uint32_t event_generation;
  uint32_t module_index;
  uint32_t module_generation;
  uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY];
  uint32_t memory_generations[MF_CUDA_LAUNCH_BUFFER_CAPACITY];
  uint32_t kind;
  uint32_t defer_error;
  uint32_t argument_cached;
  uint32_t synchronous;
  uint32_t submission_transport;
  uint32_t memory_count;
} mf_cuda_pending;

typedef struct mf_cuda_pending_slot {
  uint64_t tagged_state;
  uint64_t request_id;
  uint64_t context_key;
  mf_cuda_pending pending;
  mf_client_completion_v1 completion;
  int32_t completion_result;
  int16_t ctx_next_slot;
  int16_t reserved;
} mf_cuda_pending_slot;

typedef struct mf_cuda_add_argument_block {
  mf_argument_block_header_v1 header;
  mf_argument_entry_v1 entries[MF_CUDA_LAUNCH_ARGUMENT_CAPACITY];
} mf_cuda_add_argument_block;

typedef struct mf_cuda_copy_argument_block {
  mf_argument_block_header_v1 header;
  mf_argument_entry_v1 entries[4];
} mf_cuda_copy_argument_block;

typedef struct mf_cuda_argument_cache_entry {
  mf_cuda_add_argument_block block;
  uint64_t key_hash;
  uint64_t id;
  uint64_t generation;
  uint32_t context_index;
  uint32_t context_generation;
  uint32_t module_index;
  uint32_t module_generation;
  uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY];
  uint32_t memory_generations[MF_CUDA_LAUNCH_BUFFER_CAPACITY];
  uint32_t active;
} mf_cuda_argument_cache_entry;

typedef struct mf_cuda_copy_cache_entry {
  mf_cuda_copy_argument_block block;
  uint64_t id;
  uint64_t generation;
  uint32_t context_index;
  uint32_t context_generation;
  uint32_t memory_indices[2];
  uint32_t memory_generations[2];
  _Atomic(uint32_t) last_use;
  uint32_t active;
} mf_cuda_copy_cache_entry;

typedef struct mf_cuda_async_error {
  uint64_t request_id;
  int32_t result;
  uint32_t context_index;
  uint32_t context_generation;
  uint32_t stream_index;
  uint32_t stream_generation;
  uint32_t active;
  uint32_t reserved;
  uint64_t context_key;
} mf_cuda_async_error;

typedef struct mf_cuda_transport {
  int32_t registry_fd;
  int32_t submission_fd;
  int32_t completion_fd;
  mf_registry_view_id_v1 view_id;
  uint64_t submission_queue_id;
  uint64_t submission_queue_generation;
  uint64_t completion_queue_id;
  uint64_t completion_queue_generation;
  uint64_t runtime_context_id;
  uint64_t runtime_event_id;
  uint64_t runtime_event_generation;
  uint64_t runtime_add_kernel_id;
  uint64_t negotiated_capabilities;
  void* control_context;
  mf_shared_status_v1 (*control)(void*, const mf_client_control_request_v1*, const uint8_t*,
                                 uint64_t, mf_client_control_response_v1*);
  mf_shared_status_v1 (*read_object)(const void*, uint64_t, uint64_t, uint64_t, uint8_t*, uint64_t);
  uint32_t configured;
} mf_cuda_transport;

typedef struct mf_cuda_memory_range {
  uint64_t addr;
  uint64_t size;
  uint32_t slot;
  uint32_t reserved;
} mf_cuda_memory_range;

typedef struct mf_cuda_h2d_stage_slot {
  mf_client_payload_v1 payload;
  uint64_t host_id;
  uint64_t host_generation;
  uint64_t last_request;
  uint64_t used_bytes;
  uint32_t active;
  uint32_t reserved;
} mf_cuda_h2d_stage_slot;

typedef struct mf_cuda_h2d_stage_ring {
  mf_cuda_h2d_stage_slot slots[MF_CUDA_H2D_STAGE_SLOTS];
  uint32_t next_slot;
  uint32_t context_generation;
} mf_cuda_h2d_stage_ring;

typedef struct mf_subphase_step {
  uint32_t operation;
  const char* ptx;
  size_t ptx_size;
  const char* op_name;
  uint32_t buffer_count;
  uint32_t entry_total;
  uint32_t elem_count_idx;
  uint32_t elem_count;
  uint32_t write_mask;
  uint32_t output_read;
  uint32_t output_read_mask;
  uint32_t overwrite_all_mask;
  uint32_t out_elem_size;
  uint32_t in_elem_size;
  uint32_t grid_x;
  uint32_t grid_y;
  uint32_t grid_z;
  uint32_t block_x;
  uint64_t ptrs[12];
  uint32_t buf_elems[12];
  uint32_t kinds[16];
  uint64_t scalars[16];
} mf_subphase_step;

typedef struct mf_cuda_launch_scratch {
  mf_subphase_step subphases[MF_CUDA_LAUNCH_BATCH_MAX];
  uint32_t ctc_in_len[128];
  uint32_t ctc_tg_len[128];
  uint32_t ctc_tg_off[128];
  uint32_t ctc_go_bits[128];
  uint32_t ctc_nll_bits[128];
} mf_cuda_launch_scratch;

typedef struct mf_topk_sorted_hint {
  uint32_t valid;
  uint32_t context_index;
  uint32_t context_generation;
  uint32_t per_thread_default;
  CUstream stream;
  uint64_t next_request_after;
  uint64_t keys_ptr;
  uint64_t vals_ptr;
  uint32_t keys_mem_gen;
  uint32_t vals_mem_gen;
  uint64_t rows;
  uint64_t k_dim;
  uint64_t inner_stride;
  uint64_t dst_outer_stride;
  uint32_t dt;
  uint32_t is_i64;
  uint32_t largest;
} mf_topk_sorted_hint;

typedef struct mf_cuda_state {
  atomic_flag lock;
  atomic_uint active_waiters;
  atomic_uint_fast64_t global_lock_acquisitions;
  atomic_uint_fast64_t queue_gate_acquisitions;
  atomic_uint_fast64_t heap_allocation_attempts;
  mf_cuda_transport transport;
  mf_client_session_v1 session;
  mf_client_registry_v1 registry;
  mf_client_ring_v1 submission;
  mf_client_ring_v1 completion;
#if METAFLUX_PROVIDER_CDEV
  mf_cdev_session_v0 cdev_session;
  mf_cdev_memory_v0 cdev_payload;
#endif
  mf_cuda_object contexts[MF_CUDA_OBJECT_CAPACITY];
  mf_cuda_object modules[MF_CUDA_MODULE_CAPACITY];
  mf_cuda_object functions[MF_CUDA_FUNCTION_CAPACITY];
  mf_cuda_object memories[MF_CUDA_MEMORY_CAPACITY];
  mf_cuda_object streams[MF_CUDA_OBJECT_CAPACITY];
  mf_cuda_object events[MF_CUDA_OBJECT_CAPACITY];
  mf_cuda_pending_slot pending[MF_CUDA_PENDING_CAPACITY];
  mf_cuda_async_error async_errors[MF_CUDA_PENDING_CAPACITY];
  mf_cuda_argument_cache_entry argument_cache[MF_CUDA_ARGUMENT_CACHE_CAPACITY];
  mf_cuda_copy_cache_entry copy_cache[MF_CUDA_COPY_CACHE_CAPACITY];
  int32_t argument_cache_hash[MF_CUDA_ARGUMENT_CACHE_HASH_CAPACITY];
  int32_t mem_arg_head[MF_CUDA_MEMORY_CAPACITY];
  int32_t mem_arg_prev[MF_CUDA_ARGUMENT_CACHE_CAPACITY][MF_CUDA_LAUNCH_BUFFER_CAPACITY];
  int32_t mem_arg_next[MF_CUDA_ARGUMENT_CACHE_CAPACITY][MF_CUDA_LAUNCH_BUFFER_CAPACITY];
  int32_t memory_addr_hash[MF_CUDA_MEMORY_ADDR_HASH_CAPACITY];
  mf_cuda_memory_range memory_ranges[MF_CUDA_MEMORY_CAPACITY];
  mf_cuda_memory_range memory_mru[MF_CUDA_MEMORY_MRU_CAPACITY];
  _Atomic(uint32_t) memory_arg_cache_refs[MF_CUDA_MEMORY_CAPACITY];
  _Atomic(uint32_t) memory_copy_cache_refs[MF_CUDA_MEMORY_CAPACITY];
  _Atomic(uint32_t) memory_pending_refs[MF_CUDA_MEMORY_CAPACITY];
  mf_cuda_h2d_stage_ring h2d_stage[MF_CUDA_OBJECT_CAPACITY];
  mf_cuda_launch_scratch launch_scratch[MF_CUDA_OBJECT_CAPACITY];
  _Atomic(int16_t) pending_req_slot[MF_CUDA_PENDING_CAPACITY];
  int16_t ctx_pending_head[MF_CUDA_OBJECT_CAPACITY];
  int16_t ctx_pending_tail[MF_CUDA_OBJECT_CAPACITY];
  uint32_t memory_range_count;
  uint32_t memory_mru_count;
  uint32_t memory_mru_next;
  uint32_t memory_ranges_has_overlap;
  uint32_t memory_free_hint;
  uint32_t module_free_hint;
  uint32_t function_free_hint;
  uint32_t context_free_hint;
  uint32_t stream_free_hint;
  uint32_t event_free_hint;
  uint32_t argument_cache_free_hint;
  uint32_t argument_cache_hash_ready;
  uint32_t memory_addr_hash_ready;
  uint32_t pending_tables_ready;
  uint32_t argument_cache_gate;
  uint32_t memory_hash_gate;
  uint64_t next_id;
  _Atomic(uint64_t) next_request;
  uint64_t next_address;
  uint64_t next_timeline;
  uint32_t next_ptds_stream_generation;
  uint32_t pending_count;
  uint32_t argument_cache_clock;
  _Atomic(uint32_t) pending_bound;
  _Atomic(uint32_t) pending_slot_hint;
  _Atomic(uint32_t) completion_ready_count;
  _Atomic(uint32_t) active_graph_captures;
  _Atomic(uint32_t) argument_cache_bound;
  _Atomic(uint32_t) copy_cache_bound;
  _Atomic(uint32_t) copy_cache_clock;
  _Atomic(uint32_t) async_error_count;
  uint32_t memory_bound;
  uint32_t transport_error;
  uint32_t* visible_devices;
  uint32_t visible_count;
  uint64_t process_view_revision;
  uint32_t initialized;
  uint32_t closing;
  uint32_t direct_host_copy_ready;
  uint32_t cdev_active;
  uint32_t control_gate;
  uint32_t context_gate_bound;
  uint32_t locked_gate_bound;
  uint32_t context_gates[MF_CUDA_OBJECT_CAPACITY];
  mf_topk_sorted_hint topk_sorted_hint;
} mf_cuda_state;

typedef struct mf_cuda_tls_default_stream {
  uint64_t last_request;
  uint32_t context_generation;
  uint32_t stream_generation;
} mf_cuda_tls_default_stream;

typedef struct mf_cuda_tls_state {
  CUcontext current;
  CUcontext stack[MF_CUDA_CONTEXT_STACK_CAPACITY];
  mf_cuda_tls_default_stream default_streams[MF_CUDA_OBJECT_CAPACITY];
  uint32_t depth;
  uint32_t lock_depth;
  uint32_t queue_depth;
  uint32_t queue_context_index;
} mf_cuda_tls_state;

typedef enum mf_cuda_command_kind {
  MF_CUDA_COMMAND_ALLOC,
  MF_CUDA_COMMAND_FREE,
  MF_CUDA_COMMAND_MODULE_LOAD,
  MF_CUDA_COMMAND_MODULE_UNLOAD,
  MF_CUDA_COMMAND_COPY,
  MF_CUDA_COMMAND_LAUNCH,
  MF_CUDA_COMMAND_EVENT_RECORD,
  MF_CUDA_COMMAND_EVENT_WAIT,
  MF_CUDA_COMMAND_QUEUE_SYNC
} mf_cuda_command_kind;

typedef struct mf_cuda_command {
  mf_cuda_command_kind kind;
  uint64_t target;
  uint64_t arguments[4];
  uint32_t flags;
} mf_cuda_command;

typedef enum mf_cuda_direct_registration_result {
  MF_CUDA_DIRECT_REGISTRATION_READY,
  MF_CUDA_DIRECT_REGISTRATION_FALLBACK,
  MF_CUDA_DIRECT_REGISTRATION_FATAL
} mf_cuda_direct_registration_result;

typedef enum mf_cuda_argument_cache_scope {
  MF_CUDA_ARGUMENT_CACHE_ALL,
  MF_CUDA_ARGUMENT_CACHE_CONTEXT,
  MF_CUDA_ARGUMENT_CACHE_MODULE,
  MF_CUDA_ARGUMENT_CACHE_MEMORY
} mf_cuda_argument_cache_scope;

typedef enum mf_cuda_reference_kind {
  MF_CUDA_REFERENCE_CONTEXT,
  MF_CUDA_REFERENCE_STREAM,
  MF_CUDA_REFERENCE_EVENT,
  MF_CUDA_REFERENCE_MODULE,
  MF_CUDA_REFERENCE_MEMORY
} mf_cuda_reference_kind;

#if defined(METAFLUX_PROVIDER_TESTING)
typedef struct mf_cuda_direct_registration_override {
  mf_shared_status_v1 transport_status;
  uint32_t control_status;
  uint32_t local_unavailable;
  uint32_t active;
} mf_cuda_direct_registration_override;
#endif

/* Shared provider state (defined in provider_state.c). */
extern mf_cuda_state mf_cuda_global;
#if defined(METAFLUX_PROVIDER_TESTING)
extern mf_cuda_direct_registration_override mf_cuda_test_direct_registration;
#endif

typedef struct mf_cuda_baseline_cache_entry {
  uint64_t remote_id;
  uint64_t remote_generation;
  uint64_t artifact_id;
  uint64_t artifact_generation;
  uint32_t context_index;
  uint32_t context_generation;
  uint32_t operation;
  uint32_t variant;
  uint32_t active;
  uint32_t reserved;
} mf_cuda_baseline_cache_entry;

typedef struct mf_cuda_function_route_cache_entry {
  uint8_t is_vec_ew_grid; /* 0 = unknown, 1 = no, 2 = yes */
  uint8_t sub_kind;       /* cached sub-classification for hot routes (mf_route_1/2/3) */
  uint8_t sub_flags;      /* cached sub-route flags (dt / arity / variant) */
  uint8_t sub_extra;      /* cached sub-route extra metadata */
  uint32_t sub_scalar_bits; /* cached fixed scalar_bits (pow2/3/-2, rsqrt, no-eps logit) */
  uint16_t closure_ptr_off; /* cached closure pointer offset for mf_route_29/37/38/39 */
  uint16_t closure_reserved;
} mf_cuda_function_route_cache_entry;

typedef struct mf_cuda_module_mat_cache_entry {
  const char* last_op_name;
  uint64_t remote_id;
  uint64_t remote_generation;
  uint32_t operation;
  uint32_t variant;
  uint8_t vec_kind;
  uint8_t reserved[7];
} mf_cuda_module_mat_cache_entry;

/* Shared module/function metadata tables (defined in provider_module.c). */
extern uint8_t mf_module_deferred[MF_CUDA_MODULE_CAPACITY];
extern uint8_t mf_module_jiterator_flags[MF_CUDA_MODULE_CAPACITY];
extern uint8_t mf_module_jiterator_extra[MF_CUDA_MODULE_CAPACITY];
extern uint8_t mf_module_uses_baseline_cache[MF_CUDA_MODULE_CAPACITY];
extern mf_cuda_baseline_cache_entry mf_cuda_baseline_cache[MF_CUDA_BASELINE_CACHE_CAPACITY];
extern uint32_t mf_module_kernel_operation[MF_CUDA_MODULE_CAPACITY];
extern uint32_t mf_module_materialized_operation[MF_CUDA_MODULE_CAPACITY];
extern uint32_t mf_module_materialized_variant[MF_CUDA_MODULE_CAPACITY];
extern mf_cuda_module_mat_cache_entry mf_module_mat_cache[MF_CUDA_MODULE_CAPACITY];
extern char mf_function_names[MF_CUDA_FUNCTION_CAPACITY][512];
extern mf_cuda_function_route_cache_entry
    mf_function_route_cache[MF_CUDA_FUNCTION_CAPACITY];
extern const unsigned char* mf_module_blob[MF_CUDA_MODULE_CAPACITY];
extern size_t mf_module_blob_size[MF_CUDA_MODULE_CAPACITY];
extern uint32_t mf_kernel_entry_parsed[MF_CUDA_MODULE_CAPACITY];

/* Core state, locking, control channel, caches, and transport (provider_state.c). */
mf_cuda_tls_state* mf_cuda_thread_state(uint32_t create);
void mf_cuda_gate_lock(uint32_t* gate);
void mf_cuda_gate_unlock(uint32_t* gate);
CUresult mf_cuda_queue_lock(uint32_t create_thread_state);
CUresult mf_cuda_queue_lock_with_tls(uint32_t create_thread_state, mf_cuda_tls_state** out_tls,
                                     uint32_t* out_context_index,
                                     uint32_t* out_context_generation);
void mf_cuda_queue_unlock(void);
void mf_cuda_queue_unlock_tls(mf_cuda_tls_state* state);
void mf_cuda_lock(void);
void mf_cuda_unlock(void);
mf_shared_status_v1 mf_cuda_wait_deadline(uint64_t timeout_ns, uint64_t* out_deadline_ns);
mf_shared_status_v1 mf_cuda_wait_ring_locked(mf_client_ring_v1* ring, uint32_t readable,
                                             uint64_t deadline_ns);
uint32_t mf_cuda_next_generation(uint32_t generation);
uint64_t mf_cuda_next_id_locked(void);
CUresult mf_cuda_next_request_locked(uint64_t* out_request_id);
CUresult mf_cuda_next_timeline_locked(uint64_t* out_timeline);
uint64_t mf_cuda_token(uint64_t tag, uint32_t index, uint32_t generation);
int mf_cuda_decode(const void* token, uint64_t tag, uint32_t* index, uint32_t* generation);
CUresult mf_cuda_status(mf_shared_status_v1 status);
void mf_cuda_payload_initialize_empty(mf_client_payload_v1* payload);
CUresult mf_cuda_control_payload_locked(uint16_t opcode, uint16_t flags, uint64_t object_id,
                                        uint64_t argument, const void* payload,
                                        uint64_t payload_size, uint64_t* out_id,
                                        uint64_t* out_generation,
                                        mf_client_payload_v1* retained_payload);
CUresult mf_cuda_control_locked(uint16_t opcode, uint16_t flags, uint64_t object_id,
                                uint64_t argument, const void* payload, uint64_t payload_size,
                                uint64_t* out_id, uint64_t* out_generation);
int mf_cuda_command_uses_cdev_locked(const mf_cuda_command* command);
mf_client_ring_v1* mf_cuda_submission_ring_locked(const mf_cuda_command* command);
mf_client_ring_v1* mf_cuda_completion_ring_for_transport_locked(uint32_t transport);
void mf_cuda_pending_initialize(mf_cuda_pending* pending);
void mf_cuda_raise_bound(_Atomic(uint32_t)* bound, uint32_t needed);
void mf_cuda_argument_cache_hash_clear_locked(void);
CUresult mf_cuda_argument_cache_release_locked(mf_cuda_argument_cache_scope scope, uint32_t index,
                                               uint32_t generation);
int mf_cuda_argument_cache_is_empty_locked(void);
CUresult mf_cuda_argument_cache_acquire_slot_locked(
    const mf_cuda_add_argument_block* block, uint32_t context_index, uint32_t context_generation,
    uint32_t module_index, uint32_t module_generation, uint32_t buffer_count,
    const uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY],
    const uint32_t memory_generations[MF_CUDA_LAUNCH_BUFFER_CAPACITY], uint64_t* out_id,
    uint64_t* out_generation, uint32_t* out_cached, uint32_t* out_slot);
CUresult mf_cuda_argument_cache_acquire_locked(
    const mf_cuda_add_argument_block* block, uint32_t context_index, uint32_t context_generation,
    uint32_t module_index, uint32_t module_generation, uint32_t buffer_count,
    const uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY],
    const uint32_t memory_generations[MF_CUDA_LAUNCH_BUFFER_CAPACITY], uint64_t* out_id,
    uint64_t* out_generation, uint32_t* out_cached);
CUresult mf_cuda_copy_cache_release_locked(mf_cuda_argument_cache_scope scope, uint32_t index,
                                           uint32_t generation);
int mf_cuda_copy_cache_is_empty_locked(void);
CUresult mf_cuda_copy_cache_acquire_locked(
    const mf_cuda_copy_argument_block* block, uint32_t context_index, uint32_t context_generation,
    const uint32_t memory_indices[2], const uint32_t memory_generations[2], uint32_t cacheable,
    uint64_t* out_id, uint64_t* out_generation, uint32_t* out_cached);
CUresult mf_cuda_registry_index_locked(CUdevice device, uint32_t* out_registry_index);
CUresult mf_cuda_visible_ordinal_locked(uint32_t registry_index, CUdevice* out_device);
void mf_cuda_close_locked(void);
CUresult mf_cuda_initialize_locked(void);
CUresult mf_cuda_require_locked(void);

/* Queueing, pending ring, async errors, and object lookups (provider_queue.c). */
void mf_cuda_pending_tables_clear_locked(void);
void mf_cuda_abandon_pending_locked(void);
CUresult mf_cuda_take_async_error_locked(uint32_t context_index, uint32_t context_generation,
                                         uint32_t match_stream, uint32_t stream_index,
                                         uint32_t stream_generation, uint64_t target_request);
CUresult mf_cuda_clear_async_errors_locked(uint32_t context_index, uint32_t context_generation,
                                           uint32_t match_stream, uint32_t stream_index,
                                           uint32_t stream_generation, uint64_t target_request);
CUresult mf_cuda_poll_locked(void);
CUresult mf_cuda_drain_pending_below_locked(uint32_t target_count);
CUresult mf_cuda_enqueue_locked(const mf_cuda_command* command, mf_cuda_pending* pending,
                                uint64_t* out_request_id);

typedef struct mf_cuda_batch_launch_item {
  uint64_t module_remote_id;
  uint64_t module_remote_gen;
  uint64_t function_remote_id;
  uint64_t arg_id;
  uint64_t arg_gen;
  uint32_t arg_cached;
  uint32_t module_index;
  uint32_t module_generation;
  uint32_t buffer_count;
  uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY];
  uint32_t memory_generations[MF_CUDA_LAUNCH_BUFFER_CAPACITY];
} mf_cuda_batch_launch_item;

CUresult mf_cuda_enqueue_launch_fast_locked(
    uint64_t module_remote_id, uint64_t module_remote_gen, uint64_t function_remote_id,
    uint64_t arg_id, uint64_t arg_gen, uint32_t arg_cached, uint32_t context_index,
    mf_cuda_object* context, uint32_t module_index, uint32_t module_generation,
    uint32_t stream_index, uint32_t stream_generation, uint32_t buffer_count,
    const uint32_t* memory_indices, const uint32_t* memory_generations, uint64_t* out_request_id);
CUresult mf_cuda_enqueue_launch_batch_locked(
    const mf_cuda_batch_launch_item* items, uint32_t item_count, uint32_t context_index,
    mf_cuda_object* context, uint32_t stream_index, uint32_t stream_generation,
    uint64_t* out_last_request_id);
CUresult mf_cuda_drain_request_locked(uint64_t request_id, mf_client_completion_v1* out_completion,
                                      CUresult* out_completion_result);
CUresult mf_cuda_submit_locked(const mf_cuda_command* command, mf_client_completion_v1* completion);
CUresult mf_cuda_drain_reference_locked(mf_cuda_reference_kind kind, uint32_t index,
                                        uint32_t generation);
CUresult mf_cuda_drain_through_locked(uint64_t request_id);
int mf_cuda_request_pending_locked(uint64_t request_id);
int mf_cuda_copy_argument_in_pending_locked(uint64_t argument_id, uint64_t argument_generation);
int mf_cuda_has_pending_stream_locked(uint32_t context_index, uint32_t context_generation,
                                      uint32_t stream_index, uint32_t stream_generation);
uint32_t mf_cuda_free_slot(mf_cuda_object* objects);
uint32_t mf_cuda_free_module_slot(void);
uint32_t mf_cuda_free_function_slot(void);
uint32_t mf_cuda_free_memory_slot(void);
void mf_cuda_memory_addr_hash_clear_locked(void);
void mf_cuda_memory_addr_hash_insert_locked(uint32_t memory_index, uint64_t address);
void mf_cuda_memory_addr_hash_remove_locked(uint32_t memory_index, uint64_t address);
CUresult mf_cuda_activate_locked(mf_cuda_object* object, uint32_t type, uint32_t device_index,
                                 uint32_t owner_context);
CUresult mf_cuda_validate_locked(const mf_cuda_object* object, uint32_t generation, uint32_t type);
CUresult mf_cuda_validate_same_device_locked(const mf_cuda_object* object, uint32_t generation,
                                             uint32_t type, const mf_cuda_object* context);
CUresult mf_cuda_lookup_token_locked(void* token, uint64_t tag, uint32_t type,
                                     mf_cuda_object* objects, uint32_t* out_index,
                                     mf_cuda_object** out_object);
CUresult mf_cuda_lookup_token_same_device_locked(void* token, uint64_t tag, uint32_t type,
                                                 mf_cuda_object* objects,
                                                 const mf_cuda_object* context,
                                                 uint32_t* out_index, mf_cuda_object** out_object);
CUresult mf_cuda_context_locked(CUcontext token, uint32_t* index, mf_cuda_object** context);
CUresult mf_cuda_context_decoded_locked(uint32_t index, uint32_t generation,
                                        mf_cuda_object** context);
CUresult mf_cuda_current_locked(uint32_t* index, mf_cuda_object** context);
CUresult mf_cuda_stream_scope_locked(uint32_t context_index, const mf_cuda_object* context,
                                     mf_cuda_object* stream_record, uint32_t per_thread_default,
                                     uint32_t* stream_index, uint32_t* stream_generation,
                                     uint64_t* last_request);
CUresult mf_cuda_stream_locked(CUstream token, uint32_t owner_context, mf_cuda_object** stream);
CUresult mf_cuda_stream_same_device_locked(CUstream token, uint32_t owner_context,
                                           const mf_cuda_object* context, mf_cuda_object** stream);
CUresult mf_cuda_event_locked(CUevent token, mf_cuda_object** event);
CUresult mf_cuda_memory_locked(CUdeviceptr pointer, size_t bytes, mf_cuda_object** memory,
                               uint64_t* offset);
CUresult mf_cuda_memory_batch_locked(uint32_t count, const uint32_t* kinds,
                                     void* const* kernel_parameters, uint32_t context_index,
                                     CUdeviceptr* pointers, mf_cuda_object** memories,
                                     uint64_t* offsets);
CUresult mf_cuda_memory_batch_ptrs_locked(uint32_t count, const CUdeviceptr* pointers,
                                          uint32_t context_index, const mf_cuda_object* context,
                                          mf_cuda_object** memories, uint64_t* offsets);
size_t mf_cuda_string_length(const char* text, size_t limit);

/* Context resource release helpers (provider_context.c). */
CUresult mf_cuda_release_module_locked(uint32_t module_index, mf_cuda_object* record);
CUresult mf_cuda_release_baseline_cache_locked(uint32_t context_index, uint32_t context_generation);
CUresult mf_cuda_retire_materialized_variant_locked(uint32_t module_index,
                                                    uint32_t module_generation, uint64_t remote_id,
                                                    uint64_t remote_generation,
                                                    uint64_t artifact_id,
                                                    uint64_t artifact_generation);
CUresult mf_cuda_release_memory_locked(uint32_t memory_index, mf_cuda_object* record);

/* Stream priority, copy replay, and event helpers (provider_memory_stream.c). */
CUresult mf_cuda_stream_create_with_priority(CUstream* stream, unsigned int flags, int priority);
CUresult mf_cuda_stream_get_priority(CUstream stream, int* priority);
CUresult mf_cuda_copy_replay(uint32_t direction, CUdeviceptr destination_device,
                             void* destination_host, CUdeviceptr source_device,
                             const void* source_host, size_t bytes, CUstream stream,
                             uint32_t per_thread_default);
CUresult mf_cuda_h2d_async_locked(uint32_t context_index, mf_cuda_object* context,
                                  CUdeviceptr destination_device, const void* source_host,
                                  size_t bytes, CUstream stream, uint32_t per_thread_default);
CUresult mf_cuda_d2d_async_locked(uint32_t context_index, mf_cuda_object* context,
                                  CUdeviceptr destination_device, CUdeviceptr source_device,
                                  size_t bytes, CUstream stream, uint32_t per_thread_default);
CUresult mf_cuda_event_record_with_flags(CUevent event, CUstream stream, unsigned int flags);
CUresult mf_cuda_event_record_with_flags_ptsz(CUevent event, CUstream stream, unsigned int flags);
CUresult mf_cuda_memcpy(CUdeviceptr dst, CUdeviceptr src, size_t byte_count);
CUresult mf_cuda_memcpy_ptds(CUdeviceptr dst, CUdeviceptr src, size_t byte_count);
CUresult mf_cuda_memcpy_async(CUdeviceptr dst, CUdeviceptr src, size_t byte_count, CUstream stream);
CUresult mf_cuda_memcpy_async_ptsz(CUdeviceptr dst, CUdeviceptr src, size_t byte_count,
                                   CUstream stream);
CUresult mf_cuda_mem_advise(CUdeviceptr dev_ptr, size_t count, int advice, CUdevice device);
CUresult mf_cuda_mem_prefetch_async(CUdeviceptr dev_ptr, size_t count, CUdevice dst_device,
                                    CUstream stream);
CUresult mf_cuda_mem_alloc_async(CUdeviceptr* dptr, size_t bytesize, CUstream stream);
CUresult mf_cuda_mem_free_async(CUdeviceptr dptr, CUstream stream);
CUresult mf_cuda_h2d_stage_release_context_locked(uint32_t context_index);
void mf_cuda_h2d_stage_reset_local_locked(void);
void mf_cuda_invalidate_launch_hints_locked(void);

/* CUDA Graph capture, instantiation, replay, and user object helpers (provider_graph.c). */
void mf_cuda_graph_reset_capture_state(void);
void mf_cuda_graph_clear_stream_capture(uint32_t stream_index, uint32_t stream_generation);
int mf_cuda_graph_stream_is_capturing(uint32_t stream_index, uint32_t stream_generation);
CUresult mf_cuda_graph_try_record_launch(
    uint32_t stream_index, uint32_t stream_generation, const mf_cuda_command* command,
    const mf_cuda_add_argument_block* arguments, uint32_t context_index,
    uint32_t context_generation, uint32_t module_index, uint32_t module_generation,
    uint32_t buffer_count, const uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY],
    const uint32_t memory_generations[MF_CUDA_LAUNCH_BUFFER_CAPACITY], uint32_t* out_captured);
CUresult mf_cuda_graph_try_record_copy(uint32_t stream_index, uint32_t stream_generation,
                                       uint32_t direction, CUdeviceptr destination_device,
                                       void* destination_host, CUdeviceptr source_device,
                                       const void* source_host, size_t bytes,
                                       uint32_t* out_captured);
CUresult mf_cuda_graph_try_record_event_record(uint32_t stream_index, uint32_t stream_generation,
                                               CUevent event, uint32_t* out_captured);
CUresult mf_cuda_graph_try_record_event_wait(uint32_t stream_index, uint32_t stream_generation,
                                             CUevent event, unsigned int flags,
                                             uint32_t* out_captured);
CUresult mf_cuda_stream_begin_capture(CUstream stream, CUstreamCaptureMode mode);
CUresult mf_cuda_stream_end_capture(CUstream stream, CUgraph* out_graph);
CUresult mf_cuda_stream_is_capturing(CUstream stream, CUstreamCaptureStatus* capture_status);
CUresult mf_cuda_stream_get_capture_info_v1(CUstream stream, CUstreamCaptureStatus* capture_status,
                                            cuuint64_t* pid);
CUresult mf_cuda_graph_create(CUgraph* out_graph, unsigned int flags);
CUresult mf_cuda_graph_destroy(CUgraph graph_handle);
CUresult mf_cuda_graph_instantiate_with_flags(CUgraphExec* out_exec, CUgraph graph_handle,
                                              unsigned long long flags);
CUresult mf_cuda_graph_instantiate_with_params(CUgraphExec* out_exec, CUgraph graph_handle,
                                               CUDA_GRAPH_INSTANTIATE_PARAMS* params);
CUresult mf_cuda_graph_exec_destroy(CUgraphExec exec_handle);
CUresult mf_cuda_graph_exec_get_flags(CUgraphExec exec_handle, unsigned long long* flags);
CUresult mf_cuda_graph_upload(CUgraphExec exec_handle, CUstream stream);
CUresult mf_cuda_graph_exec_update(CUgraphExec exec_handle, CUgraph graph_handle,
                                   CUgraphExecUpdateResultInfo* result_info);
CUresult mf_cuda_graph_launch(CUgraphExec exec_handle, CUstream stream);
CUresult mf_cuda_graph_launch_ptsz(CUgraphExec exec_handle, CUstream stream);
CUresult mf_cuda_user_object_create(CUuserObject* object_out, void* ptr, CUhostFn destroy,
                                    unsigned int initial_refcount, unsigned int flags);
CUresult mf_cuda_user_object_retain(CUuserObject object, unsigned int count);
CUresult mf_cuda_user_object_release(CUuserObject object, unsigned int count);
CUresult mf_cuda_graph_retain_user_object(CUgraph graph_handle, CUuserObject object,
                                          unsigned int count, unsigned int flags);
CUresult mf_cuda_graph_release_user_object(CUgraph graph_handle, CUuserObject object,
                                           unsigned int count);
CUresult mf_cuda_graph_debug_dot_print(CUgraph graph_handle, const char* path, unsigned int flags);
void* mf_cuda_graph_proc_lookup(const char* symbol, int cuda_version, cuuint64_t flags);

/* Module/fatbin test reset helper (provider_module.c). */
#if defined(METAFLUX_PROVIDER_TESTING)
void mf_cuda_module_reset_test_state_locked(void);
#endif

/* Foreach AdamW peephole fusion & lazy temp guards (provider_launch.c). */
int mf_cuda_adam_ph_has_pending(void);
int mf_cuda_adam_ph_has_any(void);
void mf_cuda_norm_rstd_invalidate_range(uint64_t addr, uint64_t bytes);
CUresult mf_cuda_adam_ph_flush_locked(uint32_t context_index, mf_cuda_object* context);
CUresult mf_cuda_adam_ph_flush_for_sync_locked(uint32_t context_index, mf_cuda_object* context);
CUresult mf_cuda_adam_ph_flush_all_locked(uint32_t context_index, mf_cuda_object* context);
CUresult mf_cuda_adam_ph_sync_copy_locked(uint32_t context_index, mf_cuda_object* context,
                                          uint32_t direction, uint64_t dst_addr,
                                          uint64_t src_addr, uint64_t bytes);
int mf_cg_lp_try_stack_d2d_locked(uint32_t context_index, mf_cuda_object* context,
                                  uint32_t per_thread, uint64_t dst_addr, uint64_t src_addr);
int mf_lazy_sort_try_d2d_locked(uint32_t context_index, mf_cuda_object* context, uint64_t dst_addr,
                                uint64_t src_addr, uint64_t bytes);
CUresult mf_cuda_adam_ph_on_free_locked(uint32_t context_index, mf_cuda_object* context,
                                        uint64_t addr, uint64_t bytes);

#endif
