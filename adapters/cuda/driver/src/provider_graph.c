#include "provider_internal.h"

#define MF_CUDA_GRAPH_MAGIC UINT64_C(0x4d46475250485631)
#define MF_CUDA_GRAPH_EXEC_MAGIC UINT64_C(0x4d46474558454331)
#define MF_CUDA_USER_OBJECT_MAGIC UINT64_C(0x4d46555345524f31)

typedef enum mf_cuda_graph_node_kind {
  MF_CUDA_GRAPH_NODE_EMPTY = 0,
  MF_CUDA_GRAPH_NODE_LAUNCH = 1,
  MF_CUDA_GRAPH_NODE_COPY = 2,
  MF_CUDA_GRAPH_NODE_EVENT_RECORD = 3,
  MF_CUDA_GRAPH_NODE_EVENT_WAIT = 4
} mf_cuda_graph_node_kind;

typedef struct mf_cuda_graph_launch_node {
  mf_cuda_command command;
  mf_cuda_add_argument_block arguments;
  uint32_t context_index;
  uint32_t context_generation;
  uint32_t module_index;
  uint32_t module_generation;
  uint32_t buffer_count;
  uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY];
  uint32_t memory_generations[MF_CUDA_LAUNCH_BUFFER_CAPACITY];
} mf_cuda_graph_launch_node;

typedef struct mf_cuda_graph_copy_node {
  uint32_t direction;
  uint32_t reserved;
  CUdeviceptr destination_device;
  void* destination_host;
  CUdeviceptr source_device;
  const void* source_host;
  size_t bytes;
} mf_cuda_graph_copy_node;

typedef struct mf_cuda_graph_event_node {
  CUevent event;
  unsigned int flags;
  unsigned int reserved;
} mf_cuda_graph_event_node;

typedef struct mf_cuda_graph_node_t {
  mf_cuda_graph_node_kind kind;
  uint32_t enabled;
  union {
    mf_cuda_graph_launch_node launch;
    mf_cuda_graph_copy_node copy;
    mf_cuda_graph_event_node event;
  } u;
} mf_cuda_graph_node_t;

typedef struct mf_cuda_user_object_t {
  uint64_t magic;
  void* ptr;
  CUhostFn destroy;
  uint32_t refcount;
  uint32_t flags;
} mf_cuda_user_object_t;

typedef struct mf_cuda_graph_user_ref {
  mf_cuda_user_object_t* object;
  unsigned int count;
  unsigned int reserved;
} mf_cuda_graph_user_ref;

typedef struct mf_cuda_graph_t {
  uint64_t magic;
  uint32_t context_index;
  uint32_t context_generation;
  size_t node_count;
  size_t node_capacity;
  mf_cuda_graph_node_t* nodes;
  size_t user_ref_count;
  size_t user_ref_capacity;
  mf_cuda_graph_user_ref* user_refs;
} mf_cuda_graph_t;

typedef struct mf_cuda_graph_exec_t {
  uint64_t magic;
  uint32_t context_index;
  uint32_t context_generation;
  uint64_t flags;
  size_t node_count;
  mf_cuda_graph_node_t* nodes;
  size_t user_ref_count;
  mf_cuda_graph_user_ref* user_refs;
} mf_cuda_graph_exec_t;

typedef struct mf_cuda_stream_capture_entry {
  uint32_t status;
  uint32_t stream_generation;
  uint32_t mode;
  uint32_t owns_graph;
  uint64_t capture_id;
  mf_cuda_graph_t* graph;
} mf_cuda_stream_capture_entry;

static atomic_flag mf_cuda_graph_spinlock = ATOMIC_FLAG_INIT;
static uint64_t mf_cuda_graph_next_capture_id = UINT64_C(1);
static mf_cuda_stream_capture_entry mf_cuda_stream_captures[MF_CUDA_OBJECT_CAPACITY];

static void mf_cuda_graph_lock(void) {
  while (atomic_flag_test_and_set_explicit(&mf_cuda_graph_spinlock, memory_order_acquire)) {
  }
}

static void mf_cuda_graph_unlock(void) {
  atomic_flag_clear_explicit(&mf_cuda_graph_spinlock, memory_order_release);
}

static mf_cuda_graph_t* mf_cuda_graph_from_handle(CUgraph handle) {
  mf_cuda_graph_t* graph = (mf_cuda_graph_t*)(uintptr_t)handle;
  if (graph == (mf_cuda_graph_t*)0 || graph->magic != MF_CUDA_GRAPH_MAGIC) {
    return (mf_cuda_graph_t*)0;
  }
  return graph;
}

static mf_cuda_graph_exec_t* mf_cuda_graph_exec_from_handle(CUgraphExec handle) {
  mf_cuda_graph_exec_t* exec = (mf_cuda_graph_exec_t*)(uintptr_t)handle;
  if (exec == (mf_cuda_graph_exec_t*)0 || exec->magic != MF_CUDA_GRAPH_EXEC_MAGIC) {
    return (mf_cuda_graph_exec_t*)0;
  }
  return exec;
}

static mf_cuda_user_object_t* mf_cuda_user_object_from_handle(CUuserObject handle) {
  mf_cuda_user_object_t* obj = (mf_cuda_user_object_t*)(uintptr_t)handle;
  if (obj == (mf_cuda_user_object_t*)0 || obj->magic != MF_CUDA_USER_OBJECT_MAGIC) {
    return (mf_cuda_user_object_t*)0;
  }
  return obj;
}

static mf_cuda_graph_t* mf_cuda_graph_alloc(uint32_t context_index, uint32_t context_generation) {
  mf_cuda_graph_t* graph = (mf_cuda_graph_t*)calloc((size_t)1, sizeof(*graph));
  if (graph == (mf_cuda_graph_t*)0) {
    return (mf_cuda_graph_t*)0;
  }
  graph->magic = MF_CUDA_GRAPH_MAGIC;
  graph->context_index = context_index;
  graph->context_generation = context_generation;
  return graph;
}

static CUresult mf_cuda_graph_append_node_locked(mf_cuda_graph_t* graph,
                                                 const mf_cuda_graph_node_t* node,
                                                 CUgraphNode* out_node) {
  if (graph->node_count == graph->node_capacity) {
    const size_t new_capacity = graph->node_capacity == (size_t)0 ? (size_t)16
                                                                  : graph->node_capacity * (size_t)2;
    mf_cuda_graph_node_t* resized =
        (mf_cuda_graph_node_t*)realloc(graph->nodes, new_capacity * sizeof(*resized));
    if (resized == (mf_cuda_graph_node_t*)0) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    graph->nodes = resized;
    graph->node_capacity = new_capacity;
  }
  graph->nodes[graph->node_count] = *node;
  if (out_node != (CUgraphNode*)0) {
    *out_node = (CUgraphNode)(uintptr_t)&graph->nodes[graph->node_count];
  }
  graph->node_count += (size_t)1;
  return CUDA_SUCCESS;
}

static void mf_cuda_user_object_release_now(mf_cuda_user_object_t* obj, unsigned int count) {
  CUhostFn destroy = (CUhostFn)0;
  void* ptr = (void*)0;
  int should_free = 0;
  if (obj == (mf_cuda_user_object_t*)0 || count == 0U) {
    return;
  }
  mf_cuda_graph_lock();
  if (obj->magic == MF_CUDA_USER_OBJECT_MAGIC) {
    if (count >= obj->refcount) {
      obj->refcount = UINT32_C(0);
      obj->magic = UINT64_C(0);
      destroy = obj->destroy;
      ptr = obj->ptr;
      should_free = 1;
    } else {
      obj->refcount -= (uint32_t)count;
    }
  }
  mf_cuda_graph_unlock();
  if (should_free != 0) {
    if (destroy != (CUhostFn)0) {
      destroy(ptr);
    }
    free(obj);
  }
}

static void mf_cuda_graph_free(mf_cuda_graph_t* graph) {
  mf_cuda_graph_user_ref* refs = (mf_cuda_graph_user_ref*)0;
  size_t ref_count = (size_t)0;
  size_t index = (size_t)0;
  if (graph == (mf_cuda_graph_t*)0) {
    return;
  }
  graph->magic = UINT64_C(0);
  refs = graph->user_refs;
  ref_count = graph->user_ref_count;
  free(graph->nodes);
  free(graph);
  for (index = (size_t)0; index < ref_count; ++index) {
    mf_cuda_user_object_release_now(refs[index].object, refs[index].count);
  }
  free(refs);
}

static void mf_cuda_graph_exec_free(mf_cuda_graph_exec_t* exec) {
  mf_cuda_graph_user_ref* refs = (mf_cuda_graph_user_ref*)0;
  size_t ref_count = (size_t)0;
  size_t index = (size_t)0;
  if (exec == (mf_cuda_graph_exec_t*)0) {
    return;
  }
  exec->magic = UINT64_C(0);
  refs = exec->user_refs;
  ref_count = exec->user_ref_count;
  free(exec->nodes);
  free(exec);
  for (index = (size_t)0; index < ref_count; ++index) {
    mf_cuda_user_object_release_now(refs[index].object, refs[index].count);
  }
  free(refs);
}

void mf_cuda_graph_reset_capture_state(void) {
  mf_cuda_graph_t* owned[MF_CUDA_OBJECT_CAPACITY];
  uint32_t owned_count = UINT32_C(0);
  uint32_t index = UINT32_C(0);
  mf_cuda_graph_lock();
  for (index = UINT32_C(0); index < MF_CUDA_OBJECT_CAPACITY; ++index) {
    if (mf_cuda_stream_captures[index].owns_graph != UINT32_C(0) &&
        mf_cuda_stream_captures[index].graph != (mf_cuda_graph_t*)0) {
      owned[owned_count++] = mf_cuda_stream_captures[index].graph;
    }
    (void)memset(&mf_cuda_stream_captures[index], 0, sizeof(mf_cuda_stream_captures[index]));
  }
  atomic_store_explicit(&mf_cuda_global.active_graph_captures, UINT32_C(0), memory_order_release);
  mf_cuda_graph_unlock();
  for (index = UINT32_C(0); index < owned_count; ++index) {
    mf_cuda_graph_free(owned[index]);
  }
}

void mf_cuda_graph_clear_stream_capture(uint32_t stream_index, uint32_t stream_generation) {
  mf_cuda_graph_t* to_free = (mf_cuda_graph_t*)0;
  if (stream_index >= MF_CUDA_OBJECT_CAPACITY) {
    return;
  }
  mf_cuda_graph_lock();
  if (mf_cuda_stream_captures[stream_index].status != (uint32_t)CU_STREAM_CAPTURE_STATUS_NONE &&
      mf_cuda_stream_captures[stream_index].stream_generation == stream_generation) {
    if (mf_cuda_stream_captures[stream_index].owns_graph != UINT32_C(0)) {
      to_free = mf_cuda_stream_captures[stream_index].graph;
    }
    (void)memset(&mf_cuda_stream_captures[stream_index], 0,
                 sizeof(mf_cuda_stream_captures[stream_index]));
    if (atomic_load_explicit(&mf_cuda_global.active_graph_captures, memory_order_relaxed) !=
        UINT32_C(0)) {
      (void)atomic_fetch_sub_explicit(&mf_cuda_global.active_graph_captures, UINT32_C(1),
                                      memory_order_release);
    }
  }
  mf_cuda_graph_unlock();
  if (to_free != (mf_cuda_graph_t*)0) {
    mf_cuda_graph_free(to_free);
  }
}

int mf_cuda_graph_stream_is_capturing(uint32_t stream_index, uint32_t stream_generation) {
  int capturing = 0;
  if (stream_index >= MF_CUDA_OBJECT_CAPACITY ||
      atomic_load_explicit(&mf_cuda_global.active_graph_captures, memory_order_acquire) ==
          UINT32_C(0)) {
    return 0;
  }
  mf_cuda_graph_lock();
  capturing = mf_cuda_stream_captures[stream_index].status !=
                  (uint32_t)CU_STREAM_CAPTURE_STATUS_NONE &&
              mf_cuda_stream_captures[stream_index].stream_generation == stream_generation;
  mf_cuda_graph_unlock();
  return capturing;
}

static CUresult mf_cuda_graph_record_node(uint32_t stream_index, uint32_t stream_generation,
                                          const mf_cuda_graph_node_t* node,
                                          uint32_t* out_captured) {
  CUresult result = CUDA_SUCCESS;
  *out_captured = UINT32_C(0);
  if (stream_index >= MF_CUDA_OBJECT_CAPACITY) {
    return CUDA_SUCCESS;
  }
  mf_cuda_graph_lock();
  {
    mf_cuda_stream_capture_entry* entry = &mf_cuda_stream_captures[stream_index];
    if (entry->status != (uint32_t)CU_STREAM_CAPTURE_STATUS_NONE &&
        entry->stream_generation == stream_generation) {
      *out_captured = UINT32_C(1);
      if (entry->status == (uint32_t)CU_STREAM_CAPTURE_STATUS_INVALIDATED ||
          entry->graph == (mf_cuda_graph_t*)0) {
        result = CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
      } else {
        result = mf_cuda_graph_append_node_locked(entry->graph, node, (CUgraphNode*)0);
        if (result != CUDA_SUCCESS) {
          entry->status = (uint32_t)CU_STREAM_CAPTURE_STATUS_INVALIDATED;
        }
      }
    }
  }
  mf_cuda_graph_unlock();
  return result;
}

CUresult mf_cuda_graph_try_record_launch(
    uint32_t stream_index, uint32_t stream_generation, const mf_cuda_command* command,
    const mf_cuda_add_argument_block* arguments, uint32_t context_index,
    uint32_t context_generation, uint32_t module_index, uint32_t module_generation,
    uint32_t buffer_count, const uint32_t memory_indices[MF_CUDA_LAUNCH_BUFFER_CAPACITY],
    const uint32_t memory_generations[MF_CUDA_LAUNCH_BUFFER_CAPACITY], uint32_t* out_captured) {
  mf_cuda_graph_node_t node;
  uint32_t index = UINT32_C(0);
  if (out_captured == (uint32_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *out_captured = UINT32_C(0);
  if (stream_index >= MF_CUDA_OBJECT_CAPACITY ||
      mf_cuda_graph_stream_is_capturing(stream_index, stream_generation) == 0) {
    return CUDA_SUCCESS;
  }
  (void)memset(&node, 0, sizeof(node));
  node.kind = MF_CUDA_GRAPH_NODE_LAUNCH;
  node.enabled = UINT32_C(1);
  node.u.launch.command = *command;
  node.u.launch.arguments = *arguments;
  node.u.launch.context_index = context_index;
  node.u.launch.context_generation = context_generation;
  node.u.launch.module_index = module_index;
  node.u.launch.module_generation = module_generation;
  node.u.launch.buffer_count = buffer_count;
  for (index = UINT32_C(0); index < MF_CUDA_LAUNCH_BUFFER_CAPACITY; ++index) {
    node.u.launch.memory_indices[index] = memory_indices[index];
    node.u.launch.memory_generations[index] = memory_generations[index];
  }
  return mf_cuda_graph_record_node(stream_index, stream_generation, &node, out_captured);
}

CUresult mf_cuda_graph_try_record_copy(uint32_t stream_index, uint32_t stream_generation,
                                       uint32_t direction, CUdeviceptr destination_device,
                                       void* destination_host, CUdeviceptr source_device,
                                       const void* source_host, size_t bytes,
                                       uint32_t* out_captured) {
  mf_cuda_graph_node_t node;
  if (out_captured == (uint32_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *out_captured = UINT32_C(0);
  if (stream_index >= MF_CUDA_OBJECT_CAPACITY ||
      mf_cuda_graph_stream_is_capturing(stream_index, stream_generation) == 0) {
    return CUDA_SUCCESS;
  }
  (void)memset(&node, 0, sizeof(node));
  node.kind = MF_CUDA_GRAPH_NODE_COPY;
  node.enabled = UINT32_C(1);
  node.u.copy.direction = direction;
  node.u.copy.destination_device = destination_device;
  node.u.copy.destination_host = destination_host;
  node.u.copy.source_device = source_device;
  node.u.copy.source_host = source_host;
  node.u.copy.bytes = bytes;
  return mf_cuda_graph_record_node(stream_index, stream_generation, &node, out_captured);
}

CUresult mf_cuda_graph_try_record_event_record(uint32_t stream_index, uint32_t stream_generation,
                                               CUevent event, uint32_t* out_captured) {
  mf_cuda_graph_node_t node;
  if (out_captured == (uint32_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *out_captured = UINT32_C(0);
  if (stream_index >= MF_CUDA_OBJECT_CAPACITY ||
      mf_cuda_graph_stream_is_capturing(stream_index, stream_generation) == 0) {
    return CUDA_SUCCESS;
  }
  (void)memset(&node, 0, sizeof(node));
  node.kind = MF_CUDA_GRAPH_NODE_EVENT_RECORD;
  node.enabled = UINT32_C(1);
  node.u.event.event = event;
  return mf_cuda_graph_record_node(stream_index, stream_generation, &node, out_captured);
}

CUresult mf_cuda_graph_try_record_event_wait(uint32_t stream_index, uint32_t stream_generation,
                                             CUevent event, unsigned int flags,
                                             uint32_t* out_captured) {
  mf_cuda_graph_node_t node;
  if (out_captured == (uint32_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *out_captured = UINT32_C(0);
  if (stream_index >= MF_CUDA_OBJECT_CAPACITY ||
      mf_cuda_graph_stream_is_capturing(stream_index, stream_generation) == 0) {
    return CUDA_SUCCESS;
  }
  (void)memset(&node, 0, sizeof(node));
  node.kind = MF_CUDA_GRAPH_NODE_EVENT_WAIT;
  node.enabled = UINT32_C(1);
  node.u.event.event = event;
  node.u.event.flags = flags;
  return mf_cuda_graph_record_node(stream_index, stream_generation, &node, out_captured);
}

static CUresult mf_cuda_resolve_stream_for_capture(CUstream stream, uint32_t* out_context_index,
                                                   uint32_t* out_context_generation,
                                                   uint32_t* out_stream_index,
                                                   uint32_t* out_stream_generation) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (stream == (CUstream)0 || stream == (CUstream)(uintptr_t)1) {
    return CUDA_ERROR_STREAM_CAPTURE_IMPLICIT;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS) {
    if (stream_record == (mf_cuda_object*)0) {
      result = CUDA_ERROR_STREAM_CAPTURE_IMPLICIT;
    } else {
      *out_context_index = context_index;
      *out_context_generation = context->generation;
      *out_stream_index = (uint32_t)(stream_record - mf_cuda_global.streams);
      *out_stream_generation = stream_record->generation;
    }
  }
  mf_cuda_unlock();
  return result;
}

CUresult mf_cuda_stream_begin_capture(CUstream stream, CUstreamCaptureMode mode) {
  uint32_t context_index = UINT32_C(0);
  uint32_t context_generation = UINT32_C(0);
  uint32_t stream_index = UINT32_C(0);
  uint32_t stream_generation = UINT32_C(0);
  mf_cuda_graph_t* graph = (mf_cuda_graph_t*)0;
  CUresult result = CUDA_SUCCESS;
  if (mode != CU_STREAM_CAPTURE_MODE_GLOBAL && mode != CU_STREAM_CAPTURE_MODE_THREAD_LOCAL &&
      mode != CU_STREAM_CAPTURE_MODE_RELAXED) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = mf_cuda_resolve_stream_for_capture(stream, &context_index, &context_generation,
                                              &stream_index, &stream_generation);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  if (mf_cuda_adam_ph_has_any() != 0 && mf_cuda_queue_lock(UINT32_C(0)) == CUDA_SUCCESS) {
    mf_cuda_object* cap_ctx = (mf_cuda_object*)0;
    uint32_t cap_ctx_idx = UINT32_C(0);
    if (mf_cuda_require_locked() == CUDA_SUCCESS &&
        mf_cuda_current_locked(&cap_ctx_idx, &cap_ctx) == CUDA_SUCCESS) {
      result = mf_cuda_adam_ph_flush_all_locked(cap_ctx_idx, cap_ctx);
    }
    mf_cuda_queue_unlock();
    if (result != CUDA_SUCCESS) {
      return result;
    }
  }
  graph = mf_cuda_graph_alloc(context_index, context_generation);
  if (graph == (mf_cuda_graph_t*)0) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  mf_cuda_graph_lock();
  {
    mf_cuda_stream_capture_entry* entry = &mf_cuda_stream_captures[stream_index];
    if (entry->status != (uint32_t)CU_STREAM_CAPTURE_STATUS_NONE &&
        entry->stream_generation == stream_generation) {
      result = CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    } else {
      const uint32_t was_active =
          entry->status != (uint32_t)CU_STREAM_CAPTURE_STATUS_NONE ? UINT32_C(1) : UINT32_C(0);
      entry->status = (uint32_t)CU_STREAM_CAPTURE_STATUS_ACTIVE;
      entry->stream_generation = stream_generation;
      entry->mode = (uint32_t)mode;
      entry->owns_graph = UINT32_C(1);
      entry->capture_id = mf_cuda_graph_next_capture_id++;
      entry->graph = graph;
      graph = (mf_cuda_graph_t*)0;
      if (was_active == UINT32_C(0)) {
        (void)atomic_fetch_add_explicit(&mf_cuda_global.active_graph_captures, UINT32_C(1),
                                        memory_order_release);
      }
    }
  }
  mf_cuda_graph_unlock();
  if (graph != (mf_cuda_graph_t*)0) {
    mf_cuda_graph_free(graph);
  }
  return result;
}

CUresult mf_cuda_stream_begin_capture_to_graph(CUstream stream, CUgraph target_graph,
                                               const CUgraphNode* dependencies,
                                               const CUgraphEdgeData* dependency_data,
                                               size_t num_dependencies, CUstreamCaptureMode mode) {
  uint32_t context_index = UINT32_C(0);
  uint32_t context_generation = UINT32_C(0);
  uint32_t stream_index = UINT32_C(0);
  uint32_t stream_generation = UINT32_C(0);
  mf_cuda_graph_t* graph = (mf_cuda_graph_t*)0;
  CUresult result = CUDA_SUCCESS;
  (void)dependencies;
  (void)dependency_data;
  (void)num_dependencies;
  if (mode != CU_STREAM_CAPTURE_MODE_GLOBAL && mode != CU_STREAM_CAPTURE_MODE_THREAD_LOCAL &&
      mode != CU_STREAM_CAPTURE_MODE_RELAXED) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  graph = mf_cuda_graph_from_handle(target_graph);
  if (graph == (mf_cuda_graph_t*)0) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  result = mf_cuda_resolve_stream_for_capture(stream, &context_index, &context_generation,
                                              &stream_index, &stream_generation);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  mf_cuda_graph_lock();
  {
    mf_cuda_stream_capture_entry* entry = &mf_cuda_stream_captures[stream_index];
    if (entry->status != (uint32_t)CU_STREAM_CAPTURE_STATUS_NONE &&
        entry->stream_generation == stream_generation) {
      result = CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    } else {
      const uint32_t was_active =
          entry->status != (uint32_t)CU_STREAM_CAPTURE_STATUS_NONE ? UINT32_C(1) : UINT32_C(0);
      entry->status = (uint32_t)CU_STREAM_CAPTURE_STATUS_ACTIVE;
      entry->stream_generation = stream_generation;
      entry->mode = (uint32_t)mode;
      entry->owns_graph = UINT32_C(0);
      entry->capture_id = mf_cuda_graph_next_capture_id++;
      entry->graph = graph;
      if (was_active == UINT32_C(0)) {
        (void)atomic_fetch_add_explicit(&mf_cuda_global.active_graph_captures, UINT32_C(1),
                                        memory_order_release);
      }
    }
  }
  mf_cuda_graph_unlock();
  return result;
}

CUresult mf_cuda_stream_end_capture(CUstream stream, CUgraph* out_graph) {
  uint32_t context_index = UINT32_C(0);
  uint32_t context_generation = UINT32_C(0);
  uint32_t stream_index = UINT32_C(0);
  uint32_t stream_generation = UINT32_C(0);
  mf_cuda_graph_t* to_free = (mf_cuda_graph_t*)0;
  CUresult result = CUDA_SUCCESS;
  if (out_graph == (CUgraph*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *out_graph = (CUgraph)0;
  result = mf_cuda_resolve_stream_for_capture(stream, &context_index, &context_generation,
                                              &stream_index, &stream_generation);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  mf_cuda_graph_lock();
  {
    mf_cuda_stream_capture_entry* entry = &mf_cuda_stream_captures[stream_index];
    if (entry->status == (uint32_t)CU_STREAM_CAPTURE_STATUS_NONE ||
        entry->stream_generation != stream_generation) {
      result = CUDA_ERROR_INVALID_VALUE;
    } else if (entry->status == (uint32_t)CU_STREAM_CAPTURE_STATUS_INVALIDATED) {
      if (entry->owns_graph != UINT32_C(0)) {
        to_free = entry->graph;
      }
      (void)memset(entry, 0, sizeof(*entry));
      if (atomic_load_explicit(&mf_cuda_global.active_graph_captures, memory_order_relaxed) !=
          UINT32_C(0)) {
        (void)atomic_fetch_sub_explicit(&mf_cuda_global.active_graph_captures, UINT32_C(1),
                                        memory_order_release);
      }
      result = CUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    } else {
      *out_graph = (CUgraph)(uintptr_t)entry->graph;
      (void)memset(entry, 0, sizeof(*entry));
      if (atomic_load_explicit(&mf_cuda_global.active_graph_captures, memory_order_relaxed) !=
          UINT32_C(0)) {
        (void)atomic_fetch_sub_explicit(&mf_cuda_global.active_graph_captures, UINT32_C(1),
                                        memory_order_release);
      }
    }
  }
  mf_cuda_graph_unlock();
  if (to_free != (mf_cuda_graph_t*)0) {
    mf_cuda_graph_free(to_free);
  }
  return result;
}

CUresult mf_cuda_stream_is_capturing(CUstream stream, CUstreamCaptureStatus* capture_status) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (capture_status == (CUstreamCaptureStatus*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
  if (stream == (CUstream)0 || stream == (CUstream)(uintptr_t)1 ||
      stream == (CUstream)(uintptr_t)2) {
    return CUDA_SUCCESS;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS && stream_record != (mf_cuda_object*)0) {
    const uint32_t stream_index = (uint32_t)(stream_record - mf_cuda_global.streams);
    const uint32_t stream_generation = stream_record->generation;
    mf_cuda_graph_lock();
    if (mf_cuda_stream_captures[stream_index].stream_generation == stream_generation) {
      *capture_status = (CUstreamCaptureStatus)mf_cuda_stream_captures[stream_index].status;
    }
    mf_cuda_graph_unlock();
  }
  mf_cuda_unlock();
  return result == CUDA_ERROR_NOT_INITIALIZED || result == CUDA_ERROR_INVALID_CONTEXT
             ? CUDA_SUCCESS
             : result;
}

static CUresult mf_cuda_stream_get_capture_info_common(
    CUstream stream, CUstreamCaptureStatus* capture_status, cuuint64_t* id_out, CUgraph* graph_out,
    const CUgraphNode** dependencies_out, const CUgraphEdgeData** edge_data_out,
    size_t* num_dependencies_out) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  CUresult result = CUDA_SUCCESS;
  if (capture_status == (CUstreamCaptureStatus*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
  if (id_out != (cuuint64_t*)0) {
    *id_out = UINT64_C(0);
  }
  if (graph_out != (CUgraph*)0) {
    *graph_out = (CUgraph)0;
  }
  if (dependencies_out != (const CUgraphNode**)0) {
    *dependencies_out = (const CUgraphNode*)0;
  }
  if (edge_data_out != (const CUgraphEdgeData**)0) {
    *edge_data_out = (const CUgraphEdgeData*)0;
  }
  if (num_dependencies_out != (size_t*)0) {
    *num_dependencies_out = (size_t)0;
  }
  if (stream == (CUstream)0 || stream == (CUstream)(uintptr_t)1 ||
      stream == (CUstream)(uintptr_t)2) {
    return CUDA_SUCCESS;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS && stream_record != (mf_cuda_object*)0) {
    const uint32_t stream_index = (uint32_t)(stream_record - mf_cuda_global.streams);
    const uint32_t stream_generation = stream_record->generation;
    mf_cuda_graph_lock();
    {
      const mf_cuda_stream_capture_entry* entry = &mf_cuda_stream_captures[stream_index];
      if (entry->status != (uint32_t)CU_STREAM_CAPTURE_STATUS_NONE &&
          entry->stream_generation == stream_generation) {
        *capture_status = (CUstreamCaptureStatus)entry->status;
        if (id_out != (cuuint64_t*)0) {
          *id_out = (cuuint64_t)entry->capture_id;
        }
        if (graph_out != (CUgraph*)0 && entry->status == (uint32_t)CU_STREAM_CAPTURE_STATUS_ACTIVE) {
          *graph_out = (CUgraph)(uintptr_t)entry->graph;
        }
      }
    }
    mf_cuda_graph_unlock();
  }
  mf_cuda_unlock();
  return result == CUDA_ERROR_NOT_INITIALIZED || result == CUDA_ERROR_INVALID_CONTEXT
             ? CUDA_SUCCESS
             : result;
}

CUresult mf_cuda_stream_get_capture_info_v1(CUstream stream, CUstreamCaptureStatus* capture_status,
                                            cuuint64_t* pid) {
  if (capture_status == (CUstreamCaptureStatus*)0 || pid == (cuuint64_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  return mf_cuda_stream_get_capture_info_common(stream, capture_status, pid, (CUgraph*)0,
                                                (const CUgraphNode**)0, (const CUgraphEdgeData**)0,
                                                (size_t*)0);
}

CUresult mf_cuda_stream_get_capture_info_v2(CUstream stream, CUstreamCaptureStatus* capture_status,
                                            cuuint64_t* id_out, CUgraph* graph_out,
                                            const CUgraphNode** dependencies_out,
                                            size_t* num_dependencies_out) {
  return mf_cuda_stream_get_capture_info_common(stream, capture_status, id_out, graph_out,
                                                dependencies_out, (const CUgraphEdgeData**)0,
                                                num_dependencies_out);
}

CUresult mf_cuda_stream_get_capture_info_v3(CUstream stream, CUstreamCaptureStatus* capture_status,
                                            cuuint64_t* id_out, CUgraph* graph_out,
                                            const CUgraphNode** dependencies_out,
                                            const CUgraphEdgeData** edge_data_out,
                                            size_t* num_dependencies_out) {
  return mf_cuda_stream_get_capture_info_common(stream, capture_status, id_out, graph_out,
                                                dependencies_out, edge_data_out,
                                                num_dependencies_out);
}

CUresult mf_cuda_stream_update_capture_dependencies_v2(CUstream stream, CUgraphNode* dependencies,
                                                       const CUgraphEdgeData* dependency_data,
                                                       size_t num_dependencies, unsigned int flags) {
  (void)stream;
  (void)dependencies;
  (void)dependency_data;
  (void)num_dependencies;
  (void)flags;
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_create(CUgraph* out_graph, unsigned int flags) {
  uint32_t context_index = UINT32_C(0);
  uint32_t context_generation = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_graph_t* graph = (mf_cuda_graph_t*)0;
  if (out_graph == (CUgraph*)0 || flags != 0U) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  if (mf_cuda_require_locked() == CUDA_SUCCESS &&
      mf_cuda_current_locked(&context_index, &context) == CUDA_SUCCESS) {
    context_generation = context->generation;
  }
  mf_cuda_unlock();
  graph = mf_cuda_graph_alloc(context_index, context_generation);
  if (graph == (mf_cuda_graph_t*)0) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  *out_graph = (CUgraph)(uintptr_t)graph;
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_destroy(CUgraph graph_handle) {
  mf_cuda_graph_t* graph = mf_cuda_graph_from_handle(graph_handle);
  if (graph == (mf_cuda_graph_t*)0) {
    return graph_handle == (CUgraph)0 ? CUDA_SUCCESS : CUDA_ERROR_INVALID_HANDLE;
  }
  mf_cuda_graph_free(graph);
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_clone(CUgraph* out_graph, CUgraph original_handle) {
  mf_cuda_graph_t* original = mf_cuda_graph_from_handle(original_handle);
  mf_cuda_graph_t* copy = (mf_cuda_graph_t*)0;
  if (out_graph == (CUgraph*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (original == (mf_cuda_graph_t*)0) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  copy = mf_cuda_graph_alloc(original->context_index, original->context_generation);
  if (copy == (mf_cuda_graph_t*)0) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  mf_cuda_graph_lock();
  if (original->node_count > (size_t)0) {
    copy->nodes = (mf_cuda_graph_node_t*)malloc(original->node_count * sizeof(*copy->nodes));
    if (copy->nodes == (mf_cuda_graph_node_t*)0) {
      mf_cuda_graph_unlock();
      mf_cuda_graph_free(copy);
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    (void)memcpy(copy->nodes, original->nodes, original->node_count * sizeof(*copy->nodes));
    copy->node_count = original->node_count;
    copy->node_capacity = original->node_count;
  }
  mf_cuda_graph_unlock();
  *out_graph = (CUgraph)(uintptr_t)copy;
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_get_nodes(CUgraph graph_handle, CUgraphNode* nodes, size_t* num_nodes) {
  mf_cuda_graph_t* graph = mf_cuda_graph_from_handle(graph_handle);
  size_t index = (size_t)0;
  if (num_nodes == (size_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (graph == (mf_cuda_graph_t*)0) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  mf_cuda_graph_lock();
  if (nodes == (CUgraphNode*)0) {
    *num_nodes = graph->node_count;
  } else {
    const size_t limit = *num_nodes < graph->node_count ? *num_nodes : graph->node_count;
    for (index = (size_t)0; index < limit; ++index) {
      nodes[index] = (CUgraphNode)(uintptr_t)&graph->nodes[index];
    }
    *num_nodes = limit;
  }
  mf_cuda_graph_unlock();
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_get_root_nodes(CUgraph graph_handle, CUgraphNode* root_nodes,
                                      size_t* num_root_nodes) {
  mf_cuda_graph_t* graph = mf_cuda_graph_from_handle(graph_handle);
  if (num_root_nodes == (size_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (graph == (mf_cuda_graph_t*)0) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  mf_cuda_graph_lock();
  if (graph->node_count == (size_t)0) {
    *num_root_nodes = (size_t)0;
  } else if (root_nodes == (CUgraphNode*)0) {
    *num_root_nodes = (size_t)1;
  } else if (*num_root_nodes >= (size_t)1) {
    root_nodes[0] = (CUgraphNode)(uintptr_t)&graph->nodes[0];
    *num_root_nodes = (size_t)1;
  }
  mf_cuda_graph_unlock();
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_get_edges_v1(CUgraph graph_handle, CUgraphNode* from, CUgraphNode* to,
                                    size_t* num_edges) {
  mf_cuda_graph_t* graph = mf_cuda_graph_from_handle(graph_handle);
  size_t edge_count = (size_t)0;
  size_t index = (size_t)0;
  if (num_edges == (size_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (graph == (mf_cuda_graph_t*)0) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  mf_cuda_graph_lock();
  edge_count = graph->node_count > (size_t)1 ? graph->node_count - (size_t)1 : (size_t)0;
  if (from == (CUgraphNode*)0 || to == (CUgraphNode*)0) {
    *num_edges = edge_count;
  } else {
    const size_t limit = *num_edges < edge_count ? *num_edges : edge_count;
    for (index = (size_t)0; index < limit; ++index) {
      from[index] = (CUgraphNode)(uintptr_t)&graph->nodes[index];
      to[index] = (CUgraphNode)(uintptr_t)&graph->nodes[index + (size_t)1];
    }
    *num_edges = limit;
  }
  mf_cuda_graph_unlock();
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_get_edges_v2(CUgraph graph_handle, CUgraphNode* from, CUgraphNode* to,
                                    CUgraphEdgeData* edge_data, size_t* num_edges) {
  (void)edge_data;
  return mf_cuda_graph_get_edges_v1(graph_handle, from, to, num_edges);
}

CUresult mf_cuda_graph_add_empty_node(CUgraphNode* out_node, CUgraph graph_handle,
                                      const CUgraphNode* dependencies, size_t num_dependencies) {
  mf_cuda_graph_t* graph = mf_cuda_graph_from_handle(graph_handle);
  mf_cuda_graph_node_t node;
  CUresult result = CUDA_SUCCESS;
  (void)dependencies;
  (void)num_dependencies;
  if (out_node == (CUgraphNode*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (graph == (mf_cuda_graph_t*)0) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  (void)memset(&node, 0, sizeof(node));
  node.kind = MF_CUDA_GRAPH_NODE_EMPTY;
  node.enabled = UINT32_C(1);
  mf_cuda_graph_lock();
  result = mf_cuda_graph_append_node_locked(graph, &node, out_node);
  mf_cuda_graph_unlock();
  return result;
}

CUresult mf_cuda_graph_add_dependencies(CUgraph graph_handle, const CUgraphNode* from,
                                        const CUgraphNode* to, size_t num_dependencies) {
  (void)from;
  (void)to;
  (void)num_dependencies;
  return mf_cuda_graph_from_handle(graph_handle) != (mf_cuda_graph_t*)0 ? CUDA_SUCCESS
                                                                        : CUDA_ERROR_INVALID_HANDLE;
}

CUresult mf_cuda_graph_instantiate_core(CUgraphExec* out_exec, CUgraph graph_handle,
                                        uint64_t flags) {
  mf_cuda_graph_t* graph = mf_cuda_graph_from_handle(graph_handle);
  mf_cuda_graph_exec_t* exec = (mf_cuda_graph_exec_t*)0;
  size_t index = (size_t)0;
  if (out_exec == (CUgraphExec*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *out_exec = (CUgraphExec)0;
  if (graph == (mf_cuda_graph_t*)0) {
    /* Keep initialization probes that pass a synthetic/null graph handle working safely. */
    if (graph_handle == (CUgraph)0) {
      return CUDA_ERROR_INVALID_HANDLE;
    }
    *out_exec = (CUgraphExec)(uintptr_t)UINT64_C(0x4D464345);
    return CUDA_SUCCESS;
  }
  exec = (mf_cuda_graph_exec_t*)calloc((size_t)1, sizeof(*exec));
  if (exec == (mf_cuda_graph_exec_t*)0) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  exec->magic = MF_CUDA_GRAPH_EXEC_MAGIC;
  exec->context_index = graph->context_index;
  exec->context_generation = graph->context_generation;
  exec->flags = flags;
  mf_cuda_graph_lock();
  if (graph->node_count > (size_t)0) {
    exec->nodes = (mf_cuda_graph_node_t*)malloc(graph->node_count * sizeof(*exec->nodes));
    if (exec->nodes == (mf_cuda_graph_node_t*)0) {
      mf_cuda_graph_unlock();
      free(exec);
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    (void)memcpy(exec->nodes, graph->nodes, graph->node_count * sizeof(*exec->nodes));
    exec->node_count = graph->node_count;
  }
  if (graph->user_ref_count > (size_t)0) {
    exec->user_refs =
        (mf_cuda_graph_user_ref*)malloc(graph->user_ref_count * sizeof(*exec->user_refs));
    if (exec->user_refs == (mf_cuda_graph_user_ref*)0) {
      mf_cuda_graph_unlock();
      free(exec->nodes);
      free(exec);
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    for (index = (size_t)0; index < graph->user_ref_count; ++index) {
      exec->user_refs[index] = graph->user_refs[index];
      if (exec->user_refs[index].object != (mf_cuda_user_object_t*)0 &&
          exec->user_refs[index].object->magic == MF_CUDA_USER_OBJECT_MAGIC) {
        exec->user_refs[index].object->refcount += (uint32_t)exec->user_refs[index].count;
      }
    }
    exec->user_ref_count = graph->user_ref_count;
  }
  mf_cuda_graph_unlock();
  *out_exec = (CUgraphExec)(uintptr_t)exec;
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_instantiate_v1(CUgraphExec* out_exec, CUgraph graph_handle,
                                      CUgraphNode* error_node, char* log_buffer,
                                      size_t buffer_size) {
  if (error_node != (CUgraphNode*)0) {
    *error_node = (CUgraphNode)0;
  }
  if (log_buffer != (char*)0 && buffer_size > (size_t)0) {
    log_buffer[0] = '\0';
  }
  return mf_cuda_graph_instantiate_core(out_exec, graph_handle, UINT64_C(0));
}

CUresult mf_cuda_graph_instantiate_with_flags(CUgraphExec* out_exec, CUgraph graph_handle,
                                              unsigned long long flags) {
  return mf_cuda_graph_instantiate_core(out_exec, graph_handle, (uint64_t)flags);
}

CUresult mf_cuda_graph_instantiate_with_params(CUgraphExec* out_exec, CUgraph graph_handle,
                                               CUDA_GRAPH_INSTANTIATE_PARAMS* params) {
  const uint64_t flags = params != (CUDA_GRAPH_INSTANTIATE_PARAMS*)0 ? (uint64_t)params->flags
                                                                     : UINT64_C(0);
  const CUresult result = mf_cuda_graph_instantiate_core(out_exec, graph_handle, flags);
  if (params != (CUDA_GRAPH_INSTANTIATE_PARAMS*)0) {
    params->hErrNode_out = (CUgraphNode)0;
    params->result_out =
        result == CUDA_SUCCESS ? CUDA_GRAPH_INSTANTIATE_SUCCESS : CUDA_GRAPH_INSTANTIATE_ERROR;
  }
  return result;
}

CUresult mf_cuda_graph_exec_destroy(CUgraphExec exec_handle) {
  mf_cuda_graph_exec_t* exec = mf_cuda_graph_exec_from_handle(exec_handle);
  if (exec == (mf_cuda_graph_exec_t*)0) {
    if (exec_handle == (CUgraphExec)0 ||
        exec_handle == (CUgraphExec)(uintptr_t)UINT64_C(0x4D464345)) {
      return CUDA_SUCCESS;
    }
    return CUDA_ERROR_INVALID_HANDLE;
  }
  mf_cuda_graph_exec_free(exec);
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_exec_get_flags(CUgraphExec exec_handle, unsigned long long* flags) {
  mf_cuda_graph_exec_t* exec = (mf_cuda_graph_exec_t*)0;
  if (flags == (unsigned long long*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  exec = mf_cuda_graph_exec_from_handle(exec_handle);
  *flags = exec != (mf_cuda_graph_exec_t*)0 ? (unsigned long long)exec->flags : 0ULL;
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_upload(CUgraphExec exec_handle, CUstream stream) {
  (void)stream;
  if (exec_handle != (CUgraphExec)0 &&
      exec_handle != (CUgraphExec)(uintptr_t)UINT64_C(0x4D464345) &&
      mf_cuda_graph_exec_from_handle(exec_handle) == (mf_cuda_graph_exec_t*)0) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_exec_update(CUgraphExec exec_handle, CUgraph graph_handle,
                                   CUgraphExecUpdateResultInfo* result_info) {
  mf_cuda_graph_exec_t* exec = mf_cuda_graph_exec_from_handle(exec_handle);
  mf_cuda_graph_t* graph = mf_cuda_graph_from_handle(graph_handle);
  if (result_info == (CUgraphExecUpdateResultInfo*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result_info->errorNode = (CUgraphNode)0;
  result_info->errorFromNode = (CUgraphNode)0;
  if (exec == (mf_cuda_graph_exec_t*)0 || graph == (mf_cuda_graph_t*)0) {
    result_info->result = CU_GRAPH_EXEC_UPDATE_SUCCESS;
    return CUDA_SUCCESS;
  }
  mf_cuda_graph_lock();
  if (exec->node_count != graph->node_count) {
    mf_cuda_graph_unlock();
    result_info->result = CU_GRAPH_EXEC_UPDATE_ERROR;
    return CUDA_SUCCESS;
  }
  if (exec->node_count > (size_t)0) {
    (void)memcpy(exec->nodes, graph->nodes, exec->node_count * sizeof(*exec->nodes));
  }
  mf_cuda_graph_unlock();
  result_info->result = CU_GRAPH_EXEC_UPDATE_SUCCESS;
  return CUDA_SUCCESS;
}

static CUresult mf_cuda_graph_replay_launch_nodes(const mf_cuda_graph_node_t* nodes,
                                                  size_t start_index, size_t end_index,
                                                  CUstream stream, uint32_t per_thread_default) {
  uint32_t context_index = UINT32_C(0);
  mf_cuda_object* context = (mf_cuda_object*)0;
  mf_cuda_object* stream_record = (mf_cuda_object*)0;
  uint32_t stream_index = MF_CUDA_INDEX_NONE;
  uint32_t stream_generation = UINT32_C(0);
  uint64_t stream_last_request = UINT64_C(0);
  CUresult result = CUDA_SUCCESS;
  size_t index = start_index;
  result = mf_cuda_queue_lock(UINT32_C(0));
  if (result != CUDA_SUCCESS) {
    return result;
  }
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_current_locked(&context_index, &context);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_locked(stream, context_index, &stream_record);
  }
  if (result == CUDA_SUCCESS) {
    result = mf_cuda_stream_scope_locked(context_index, context, stream_record, per_thread_default,
                                         &stream_index, &stream_generation, &stream_last_request);
  }
  if (result == CUDA_SUCCESS && mf_cuda_adam_ph_has_any() != 0) {
    result = mf_cuda_adam_ph_flush_all_locked(context_index, context);
  }
  for (index = start_index; result == CUDA_SUCCESS && index < end_index; ++index) {
    const mf_cuda_graph_launch_node* launch = &nodes[index].u.launch;
    uint64_t argument_id = UINT64_C(0);
    uint64_t argument_generation = UINT64_C(0);
    uint32_t argument_cached = UINT32_C(0);
    uint64_t request_id = UINT64_C(0);
    mf_cuda_command command = launch->command;
    mf_cuda_pending pending;
    uint32_t param_index = UINT32_C(0);
    if (nodes[index].enabled == UINT32_C(0)) {
      continue;
    }
    if (stream_record != (mf_cuda_object*)0) {
      const uint32_t cap_stream_index = (uint32_t)(stream_record - mf_cuda_global.streams);
      uint32_t captured = UINT32_C(0);
      result = mf_cuda_graph_try_record_launch(
          cap_stream_index, stream_record->generation, &launch->command, &launch->arguments,
          launch->context_index, launch->context_generation, launch->module_index,
          launch->module_generation, launch->buffer_count, launch->memory_indices,
          launch->memory_generations, &captured);
      if (result != CUDA_SUCCESS || captured != UINT32_C(0)) {
        continue;
      }
    }
    if (launch->context_index != context_index ||
        launch->context_generation != context->generation) {
      result = CUDA_ERROR_INVALID_CONTEXT;
      break;
    }
    if (launch->module_index >= MF_CUDA_MODULE_CAPACITY ||
        mf_cuda_global.modules[launch->module_index].active == UINT32_C(0) ||
        mf_cuda_global.modules[launch->module_index].generation != launch->module_generation) {
      result = CUDA_ERROR_INVALID_HANDLE;
      break;
    }
    result = mf_cuda_argument_cache_acquire_locked(
        &launch->arguments, context_index, context->generation, launch->module_index,
        launch->module_generation, launch->buffer_count, launch->memory_indices,
        launch->memory_generations, &argument_id, &argument_generation, &argument_cached);
    if (result != CUDA_SUCCESS) {
      break;
    }
    command.arguments[2] = argument_id;
    command.arguments[3] = argument_generation;
    mf_cuda_pending_initialize(&pending);
    pending.stream_index = stream_index;
    pending.stream_generation = stream_generation;
    pending.kind = (uint32_t)MF_CUDA_PENDING_LAUNCH;
    pending.defer_error = UINT32_C(1);
    pending.context_index = context_index;
    pending.context_generation = context->generation;
    pending.module_index = launch->module_index;
    pending.module_generation = launch->module_generation;
    for (param_index = UINT32_C(0); param_index < launch->buffer_count; ++param_index) {
      pending.memory_indices[param_index] = launch->memory_indices[param_index];
      pending.memory_generations[param_index] = launch->memory_generations[param_index];
    }
    pending.argument_id = argument_id;
    pending.argument_generation = argument_generation;
    pending.argument_cached = argument_cached;
    result = mf_cuda_enqueue_locked(&command, &pending, &request_id);
    if (result == CUDA_ERROR_OUT_OF_MEMORY && request_id == UINT64_C(0) &&
        mf_atomic_load_u32_acquire(&mf_cuda_global.pending_count) != UINT32_C(0)) {
      /* Pace pipelined graph replays when all in-flight pending slots are busy. */
      const CUresult drain_result =
          stream_last_request != UINT64_C(0)
              ? mf_cuda_drain_through_locked(stream_last_request)
              : mf_cuda_drain_reference_locked(MF_CUDA_REFERENCE_CONTEXT, context_index,
                                               context->generation);
      if (drain_result == CUDA_SUCCESS) {
        result = mf_cuda_enqueue_locked(&command, &pending, &request_id);
      } else {
        result = drain_result;
      }
    }
    if (result == CUDA_SUCCESS && request_id != UINT64_C(0)) {
      stream_last_request = request_id;
    }
    if (result != CUDA_SUCCESS && request_id == UINT64_C(0) && argument_id != UINT64_C(0) &&
        argument_cached == UINT32_C(0)) {
      (void)mf_cuda_control_locked(MF_CLIENT_CONTROL_ARGUMENT_BLOCK_RELEASE_V1, UINT16_C(0),
                                   argument_id, argument_generation, (const void*)0, UINT64_C(0),
                                   (uint64_t*)0, (uint64_t*)0);
    }
  }
  mf_cuda_queue_unlock();
  return result;
}

static CUresult mf_cuda_graph_launch_common(CUgraphExec exec_handle, CUstream stream,
                                            uint32_t per_thread_default) {
  mf_cuda_graph_exec_t* exec = mf_cuda_graph_exec_from_handle(exec_handle);
  size_t index = (size_t)0;
  CUresult result = CUDA_SUCCESS;
  if (exec == (mf_cuda_graph_exec_t*)0) {
    return CUDA_ERROR_INVALID_HANDLE;
  }
  while (result == CUDA_SUCCESS && index < exec->node_count) {
    const mf_cuda_graph_node_t* node = &exec->nodes[index];
    if (node->enabled == UINT32_C(0) || node->kind == MF_CUDA_GRAPH_NODE_EMPTY) {
      index += (size_t)1;
      continue;
    }
    if (node->kind == MF_CUDA_GRAPH_NODE_LAUNCH) {
      size_t run_end = index + (size_t)1;
      while (run_end < exec->node_count &&
             exec->nodes[run_end].kind == MF_CUDA_GRAPH_NODE_LAUNCH) {
        run_end += (size_t)1;
      }
      result = mf_cuda_graph_replay_launch_nodes(exec->nodes, index, run_end, stream,
                                                 per_thread_default);
      index = run_end;
      continue;
    }
    if (node->kind == MF_CUDA_GRAPH_NODE_COPY) {
      result = mf_cuda_copy_replay(node->u.copy.direction, node->u.copy.destination_device,
                                   node->u.copy.destination_host, node->u.copy.source_device,
                                   node->u.copy.source_host, node->u.copy.bytes, stream,
                                   per_thread_default);
    } else if (node->kind == MF_CUDA_GRAPH_NODE_EVENT_RECORD) {
      result = per_thread_default != UINT32_C(0) ? cuEventRecord_ptsz(node->u.event.event, stream)
                                                 : cuEventRecord(node->u.event.event, stream);
    } else if (node->kind == MF_CUDA_GRAPH_NODE_EVENT_WAIT) {
      result = per_thread_default != UINT32_C(0)
                   ? cuStreamWaitEvent_ptsz(stream, node->u.event.event, node->u.event.flags)
                   : cuStreamWaitEvent(stream, node->u.event.event, node->u.event.flags);
    }
    index += (size_t)1;
  }
  return result;
}

CUresult mf_cuda_graph_launch(CUgraphExec exec_handle, CUstream stream) {
  return mf_cuda_graph_launch_common(exec_handle, stream, UINT32_C(0));
}

CUresult mf_cuda_graph_launch_ptsz(CUgraphExec exec_handle, CUstream stream) {
  return mf_cuda_graph_launch_common(exec_handle, stream, UINT32_C(1));
}

CUresult mf_cuda_user_object_create(CUuserObject* object_out, void* ptr, CUhostFn destroy,
                                    unsigned int initial_refcount, unsigned int flags) {
  mf_cuda_user_object_t* obj = (mf_cuda_user_object_t*)0;
  if (object_out == (CUuserObject*)0 || initial_refcount == 0U) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  obj = (mf_cuda_user_object_t*)calloc((size_t)1, sizeof(*obj));
  if (obj == (mf_cuda_user_object_t*)0) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  obj->magic = MF_CUDA_USER_OBJECT_MAGIC;
  obj->ptr = ptr;
  obj->destroy = destroy;
  obj->refcount = (uint32_t)initial_refcount;
  obj->flags = (uint32_t)flags;
  *object_out = (CUuserObject)(uintptr_t)obj;
  return CUDA_SUCCESS;
}

CUresult mf_cuda_user_object_retain(CUuserObject object, unsigned int count) {
  mf_cuda_user_object_t* obj = mf_cuda_user_object_from_handle(object);
  if (obj == (mf_cuda_user_object_t*)0) {
    return object == (CUuserObject)(uintptr_t)UINT64_C(0x4D464355) ? CUDA_SUCCESS
                                                                   : CUDA_ERROR_INVALID_HANDLE;
  }
  if (count == 0U) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_graph_lock();
  obj->refcount += (uint32_t)count;
  mf_cuda_graph_unlock();
  return CUDA_SUCCESS;
}

CUresult mf_cuda_user_object_release(CUuserObject object, unsigned int count) {
  mf_cuda_user_object_t* obj = mf_cuda_user_object_from_handle(object);
  if (obj == (mf_cuda_user_object_t*)0) {
    return object == (CUuserObject)(uintptr_t)UINT64_C(0x4D464355) ? CUDA_SUCCESS
                                                                   : CUDA_ERROR_INVALID_HANDLE;
  }
  if (count == 0U) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_user_object_release_now(obj, count);
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_retain_user_object(CUgraph graph_handle, CUuserObject object,
                                          unsigned int count, unsigned int flags) {
  mf_cuda_graph_t* graph = mf_cuda_graph_from_handle(graph_handle);
  mf_cuda_user_object_t* obj = mf_cuda_user_object_from_handle(object);
  if (count == 0U) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (graph == (mf_cuda_graph_t*)0 || obj == (mf_cuda_user_object_t*)0) {
    return CUDA_SUCCESS;
  }
  mf_cuda_graph_lock();
  if (graph->user_ref_count == graph->user_ref_capacity) {
    const size_t new_cap =
        graph->user_ref_capacity == (size_t)0 ? (size_t)4 : graph->user_ref_capacity * (size_t)2;
    mf_cuda_graph_user_ref* resized =
        (mf_cuda_graph_user_ref*)realloc(graph->user_refs, new_cap * sizeof(*resized));
    if (resized == (mf_cuda_graph_user_ref*)0) {
      mf_cuda_graph_unlock();
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
    graph->user_refs = resized;
    graph->user_ref_capacity = new_cap;
  }
  /* CU_GRAPH_USER_OBJECT_MOVE (flag bit 0) transfers existing count without incrementing. */
  if ((flags & 1U) == 0U) {
    obj->refcount += (uint32_t)count;
  }
  graph->user_refs[graph->user_ref_count].object = obj;
  graph->user_refs[graph->user_ref_count].count = count;
  graph->user_refs[graph->user_ref_count].reserved = 0U;
  graph->user_ref_count += (size_t)1;
  mf_cuda_graph_unlock();
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_release_user_object(CUgraph graph_handle, CUuserObject object,
                                           unsigned int count) {
  mf_cuda_graph_t* graph = mf_cuda_graph_from_handle(graph_handle);
  mf_cuda_user_object_t* obj = mf_cuda_user_object_from_handle(object);
  size_t index = (size_t)0;
  unsigned int release_count = 0U;
  if (count == 0U) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (graph == (mf_cuda_graph_t*)0 || obj == (mf_cuda_user_object_t*)0) {
    return CUDA_SUCCESS;
  }
  mf_cuda_graph_lock();
  for (index = (size_t)0; index < graph->user_ref_count; ++index) {
    if (graph->user_refs[index].object == obj) {
      release_count = count < graph->user_refs[index].count ? count : graph->user_refs[index].count;
      graph->user_refs[index].count -= release_count;
      if (graph->user_refs[index].count == 0U) {
        graph->user_refs[index] = graph->user_refs[graph->user_ref_count - (size_t)1];
        graph->user_ref_count -= (size_t)1;
      }
      break;
    }
  }
  mf_cuda_graph_unlock();
  if (release_count > 0U) {
    mf_cuda_user_object_release_now(obj, release_count);
  }
  return CUDA_SUCCESS;
}

CUresult mf_cuda_graph_debug_dot_print(CUgraph graph_handle, const char* path, unsigned int flags) {
  FILE* dot = (FILE*)0;
  mf_cuda_graph_t* graph = mf_cuda_graph_from_handle(graph_handle);
  size_t index = (size_t)0;
  (void)flags;
  if (path == (const char*)0 || path[0] == '\0') {
    return CUDA_ERROR_INVALID_VALUE;
  }
  dot = fopen(path, "w");
  if (dot == (FILE*)0) {
    return CUDA_ERROR_NOT_FOUND;
  }
  (void)fprintf(dot, "digraph {\n");
  if (graph != (mf_cuda_graph_t*)0) {
    mf_cuda_graph_lock();
    for (index = (size_t)0; index < graph->node_count; ++index) {
      const char* label = "empty";
      if (graph->nodes[index].kind == MF_CUDA_GRAPH_NODE_LAUNCH) {
        label = "kernel";
      } else if (graph->nodes[index].kind == MF_CUDA_GRAPH_NODE_COPY) {
        label = "memcpy";
      } else if (graph->nodes[index].kind == MF_CUDA_GRAPH_NODE_EVENT_RECORD) {
        label = "event_record";
      } else if (graph->nodes[index].kind == MF_CUDA_GRAPH_NODE_EVENT_WAIT) {
        label = "event_wait";
      }
      (void)fprintf(dot, "  n%zu [label=\"%s\"];\n", index, label);
      if (index > (size_t)0) {
        (void)fprintf(dot, "  n%zu -> n%zu;\n", index - (size_t)1, index);
      }
    }
    mf_cuda_graph_unlock();
  }
  (void)fprintf(dot, "}\n");
  (void)fclose(dot);
  return CUDA_SUCCESS;
}

static CUresult mf_cuda_device_get_graph_mem_attribute(CUdevice device, int attr, void* value) {
  (void)device;
  (void)attr;
  if (value == (void*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *(uint64_t*)value = UINT64_C(0);
  return CUDA_SUCCESS;
}

static CUresult mf_cuda_device_set_graph_mem_attribute(CUdevice device, int attr, void* value) {
  (void)device;
  (void)attr;
  (void)value;
  return CUDA_SUCCESS;
}

static CUresult mf_cuda_device_graph_mem_trim(CUdevice device) {
  (void)device;
  return CUDA_SUCCESS;
}

void* mf_cuda_graph_proc_lookup(const char* symbol, int cuda_version, cuuint64_t flags) {
  const int per_thread =
      (flags & (cuuint64_t)CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) != UINT64_C(0);
  if (symbol == (const char*)0) {
    return (void*)0;
  }
  if (strcmp(symbol, "cuStreamBeginCapture") == 0 ||
      strcmp(symbol, "cuStreamBeginCapture_v2") == 0 ||
      strcmp(symbol, "cuStreamBeginCapture_ptsz") == 0 ||
      strcmp(symbol, "cuStreamBeginCapture_v2_ptsz") == 0) {
    return __extension__((void*)(mf_cuda_stream_begin_capture));
  }
  if (strcmp(symbol, "cuStreamBeginCaptureToGraph") == 0) {
    return __extension__((void*)(mf_cuda_stream_begin_capture_to_graph));
  }
  if (strcmp(symbol, "cuStreamEndCapture") == 0 ||
      strcmp(symbol, "cuStreamEndCapture_ptsz") == 0) {
    return __extension__((void*)(mf_cuda_stream_end_capture));
  }
  if (strcmp(symbol, "cuStreamIsCapturing_ptsz") == 0) {
    return __extension__((void*)(mf_cuda_stream_is_capturing));
  }
  if (strcmp(symbol, "cuStreamGetCaptureInfo_v3") == 0 ||
      strcmp(symbol, "cuStreamGetCaptureInfo_v3_ptsz") == 0) {
    return __extension__((void*)(mf_cuda_stream_get_capture_info_v3));
  }
  if (strcmp(symbol, "cuStreamGetCaptureInfo_v2") == 0 ||
      strcmp(symbol, "cuStreamGetCaptureInfo_v2_ptsz") == 0) {
    return __extension__((void*)(mf_cuda_stream_get_capture_info_v2));
  }
  if (strcmp(symbol, "cuStreamGetCaptureInfo") == 0 ||
      strcmp(symbol, "cuStreamGetCaptureInfo_ptsz") == 0) {
    if (cuda_version >= 12030) {
      return __extension__((void*)(mf_cuda_stream_get_capture_info_v3));
    }
    if (cuda_version >= 11030) {
      return __extension__((void*)(mf_cuda_stream_get_capture_info_v2));
    }
    return __extension__((void*)(mf_cuda_stream_get_capture_info_v1));
  }
  if (strcmp(symbol, "cuStreamUpdateCaptureDependencies_v2") == 0 ||
      (strcmp(symbol, "cuStreamUpdateCaptureDependencies") == 0 && cuda_version >= 12030)) {
    return __extension__((void*)(mf_cuda_stream_update_capture_dependencies_v2));
  }
  if (strcmp(symbol, "cuGraphCreate") == 0) {
    return __extension__((void*)(mf_cuda_graph_create));
  }
  if (strcmp(symbol, "cuGraphDestroy") == 0) {
    return __extension__((void*)(mf_cuda_graph_destroy));
  }
  if (strcmp(symbol, "cuGraphClone") == 0) {
    return __extension__((void*)(mf_cuda_graph_clone));
  }
  if (strcmp(symbol, "cuGraphGetNodes") == 0) {
    return __extension__((void*)(mf_cuda_graph_get_nodes));
  }
  if (strcmp(symbol, "cuGraphGetRootNodes") == 0) {
    return __extension__((void*)(mf_cuda_graph_get_root_nodes));
  }
  if (strcmp(symbol, "cuGraphGetEdges_v2") == 0 ||
      (strcmp(symbol, "cuGraphGetEdges") == 0 && cuda_version >= 12030)) {
    return __extension__((void*)(mf_cuda_graph_get_edges_v2));
  }
  if (strcmp(symbol, "cuGraphGetEdges") == 0) {
    return __extension__((void*)(mf_cuda_graph_get_edges_v1));
  }
  if (strcmp(symbol, "cuGraphAddEmptyNode") == 0) {
    return __extension__((void*)(mf_cuda_graph_add_empty_node));
  }
  if (strcmp(symbol, "cuGraphAddDependencies") == 0) {
    return __extension__((void*)(mf_cuda_graph_add_dependencies));
  }
  if (strcmp(symbol, "cuGraphInstantiate") == 0) {
    if (cuda_version >= 12000) {
      return __extension__((void*)(mf_cuda_graph_instantiate_with_flags));
    }
    return __extension__((void*)(mf_cuda_graph_instantiate_v1));
  }
  if (strcmp(symbol, "cuGraphInstantiate_v2") == 0 ||
      strcmp(symbol, "cuGraphInstantiateWithFlags") == 0) {
    return __extension__((void*)(mf_cuda_graph_instantiate_with_flags));
  }
  if (strcmp(symbol, "cuGraphLaunch_ptsz") == 0 ||
      (strcmp(symbol, "cuGraphLaunch") == 0 && per_thread != 0)) {
    return __extension__((void*)(mf_cuda_graph_launch_ptsz));
  }
  if (strcmp(symbol, "cuGraphLaunch") == 0) {
    return __extension__((void*)(mf_cuda_graph_launch));
  }
  if (strcmp(symbol, "cuGraphExecDestroy") == 0) {
    return __extension__((void*)(mf_cuda_graph_exec_destroy));
  }
  if (strcmp(symbol, "cuEventRecordWithFlags_ptsz") == 0 ||
      (strcmp(symbol, "cuEventRecordWithFlags") == 0 && per_thread != 0)) {
    return __extension__((void*)(mf_cuda_event_record_with_flags_ptsz));
  }
  if (strcmp(symbol, "cuEventRecordWithFlags") == 0) {
    return __extension__((void*)(mf_cuda_event_record_with_flags));
  }
  if (strcmp(symbol, "cuDeviceGetGraphMemAttribute") == 0) {
    return __extension__((void*)(mf_cuda_device_get_graph_mem_attribute));
  }
  if (strcmp(symbol, "cuDeviceSetGraphMemAttribute") == 0) {
    return __extension__((void*)(mf_cuda_device_set_graph_mem_attribute));
  }
  if (strcmp(symbol, "cuDeviceGraphMemTrim") == 0) {
    return __extension__((void*)(mf_cuda_device_graph_mem_trim));
  }
  return (void*)0;
}
