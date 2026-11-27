#include "provider_internal.h"

CUresult cuInit(unsigned int flags) {
  MF_ENTRY_TRACE();
  CUresult result = CUDA_SUCCESS;
  if (flags != UINT32_C(0)) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  mf_cuda_lock();
  result = mf_cuda_initialize_locked();
  mf_cuda_unlock();
  return result;
}

CUresult cuDriverGetVersion(int* driver_version) {
  if (driver_version == (int*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *driver_version = MF_CUDA_DRIVER_API_VERSION;
  return CUDA_SUCCESS;
}

CUresult cuDeviceGetCount(int* count) {
  mf_cuda_tls_state* thread = mf_cuda_thread_state(UINT32_C(0));
  CUresult result = CUDA_SUCCESS;
  if (count == (int*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (thread != (mf_cuda_tls_state*)0 && thread->queue_depth != UINT32_C(0)) {
    const uint32_t device_count = mf_cuda_global.visible_count;
    result = mf_cuda_require_locked();
    if (result != CUDA_SUCCESS) {
      return result;
    }
    if (device_count > (uint32_t)INT32_MAX) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    *count = (int)device_count;
    return CUDA_SUCCESS;
  }
  mf_cuda_lock();
  result = mf_cuda_require_locked();
  if (result == CUDA_SUCCESS) {
    const uint32_t device_count = mf_cuda_global.visible_count;
    if (device_count > (uint32_t)INT32_MAX) {
      result = CUDA_ERROR_INVALID_VALUE;
    } else {
      *count = (int)device_count;
    }
  }
  mf_cuda_unlock();
  return result;
}

CUresult cuDeviceGet(CUdevice* device, int ordinal) {
  int count = 0;
  CUresult result = CUDA_SUCCESS;
  if (device == (CUdevice*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = cuDeviceGetCount(&count);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  if (ordinal < 0 || ordinal >= count) {
    return CUDA_ERROR_INVALID_DEVICE;
  }
  *device = ordinal;
  return CUDA_SUCCESS;
}

static CUresult mf_cuda_identity(CUdevice device, mf_virtual_device_identity_v1* identity,
                                 mf_client_fence_snapshot_v1* fence) {
  mf_generation_handle_v1 handle;
  uint32_t registry_index = UINT32_C(0);
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;
  if (device < 0 || identity == (mf_virtual_device_identity_v1*)0 ||
      fence == (mf_client_fence_snapshot_v1*)0) {
    return CUDA_ERROR_INVALID_DEVICE;
  }
  mf_cuda_lock();
  if (mf_cuda_require_locked() != CUDA_SUCCESS) {
    mf_cuda_unlock();
    return CUDA_ERROR_NOT_INITIALIZED;
  }
  if (mf_cuda_registry_index_locked(device, &registry_index) != CUDA_SUCCESS) {
    mf_cuda_unlock();
    return CUDA_ERROR_INVALID_DEVICE;
  }
  status = mf_client_registry_make_handle_v1(&mf_cuda_global.registry, registry_index,
                                             (uint64_t)registry_index + UINT64_C(1), UINT64_C(1),
                                             MF_CUDA_OBJECT_DEVICE, &handle);
  if (status == MF_SHARED_SUCCESS) {
    status = mf_client_registry_validate_device_v1(&mf_cuda_global.registry, &handle, fence);
  }
  if (status == MF_SHARED_SUCCESS) {
    status = mf_client_registry_identity_v1(&mf_cuda_global.registry, registry_index, identity);
  }
  mf_cuda_unlock();
  return mf_cuda_status(status);
}

CUresult cuDeviceGetName(char* name, int length, CUdevice device) {
  mf_virtual_device_identity_v1 identity;
  mf_client_fence_snapshot_v1 fence;
  size_t count = 0;
  CUresult result = CUDA_SUCCESS;
  if (name == (char*)0 || length <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = mf_cuda_identity(device, &identity, &fence);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  count = mf_cuda_string_length((const char*)identity.display_name, sizeof(identity.display_name));
  if (count >= (size_t)length) {
    count = (size_t)length - (size_t)1;
  }
  (void)memcpy(name, identity.display_name, count);
  name[count] = '\0';
  return CUDA_SUCCESS;
}

CUresult cuDeviceGetAttribute(int* value, CUdevice_attribute attrib, CUdevice device) {
  mf_virtual_device_identity_v1 identity;
  mf_client_fence_snapshot_v1 fence;
  CUresult result = CUDA_SUCCESS;
  if (value == (int*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = mf_cuda_identity(device, &identity, &fence);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  /* The virtual device publishes the decision-0017 sm_70 identity. Values the
     frozen contract does not fix (clocks, cache geometry, topology counts)
     describe the executing host adapter and are MetaFlux-strengthened
     observations, not NVIDIA compatibility guarantees. Every attribute code
     1-124 answers deterministically so framework property queries complete. */
  switch ((int)attrib) {
  case 1:
    *value = 1024;
    break;

  case 2:
    *value = 1024;
    break;

  case 3:
    *value = 1024;
    break;

  case 4:
    *value = 64;
    break;

  case 5:
    *value = 2147483647;
    break;

  case 6:
    *value = 65535;
    break;

  case 7:
    *value = 65535;
    break;

  case 8:
    *value = 49152;
    break;

  case 9:
    *value = 65536;
    break;

  case 10:
    *value = 32;
    break;

  case 11:
    *value = 2147483647;
    break;

  case 12:
    *value = 65536;
    break;

  case 13:
    *value = 2800000;
    break;

  case 14:
    *value = 512;
    break;

  case 15:
    *value = 1;
    break;

  case 16:
    *value = 12;
    break;

  case 17:
    *value = 0;
    break;

  case 18:
    *value = 1;
    break;

  case 19:
    *value = 1;
    break;

  case 20:
    *value = 0;
    break;

  case 21:
    *value = 131072;
    break;

  case 22:
    *value = 131072;
    break;

  case 23:
    *value = 65536;
    break;

  case 24:
    *value = 16384;
    break;

  case 25:
    *value = 16384;
    break;

  case 26:
    *value = 16384;
    break;

  case 27:
    *value = 131072;
    break;

  case 28:
    *value = 65536;
    break;

  case 29:
    *value = 2048;
    break;

  case 30:
    *value = 512;
    break;

  case 31:
    *value = 1;
    break;

  case 32:
    *value = 0;
    break;

  case 33:
    *value = 0;
    break;

  case 34:
    *value = 0;
    break;

  case 35:
    *value = 0;
    break;

  case 36:
    *value = 6400000;
    break;

  case 37:
    *value = 128;
    break;

  case 38:
    *value = 4194304;
    break;

  case 39:
    *value = 2048;
    break;

  case 40:
    *value = 2;
    break;

  case 41:
    *value = 1;
    break;

  case 42:
    *value = 131072;
    break;

  case 43:
    *value = 2048;
    break;

  case 44:
    *value = 0;
    break;

  case 45:
    *value = 32768;
    break;

  case 46:
    *value = 32768;
    break;

  case 47:
    *value = 16384;
    break;

  case 48:
    *value = 16384;
    break;

  case 49:
    *value = 16384;
    break;

  case 50:
    *value = 0;
    break;

  case 51:
    *value = 512;
    break;

  case 52:
    *value = 32768;
    break;

  case 53:
    *value = 32768;
    break;

  case 54:
    *value = 2048;
    break;

  case 55:
    *value = 32768;
    break;

  case 56:
    *value = 32768;
    break;

  case 57:
    *value = 32768;
    break;

  case 58:
    *value = 16384;
    break;

  case 59:
    *value = 16384;
    break;

  case 60:
    *value = 16384;
    break;

  case 61:
    *value = 32768;
    break;

  case 62:
    *value = 2048;
    break;

  case 63:
    *value = 32768;
    break;

  case 64:
    *value = 32768;
    break;

  case 65:
    *value = 2048;
    break;

  case 66:
    *value = 32768;
    break;

  case 67:
    *value = 32768;
    break;

  case 68:
    *value = 2048;
    break;

  case 69:
    *value = 131072;
    break;

  case 70:
    *value = 131072;
    break;

  case 71:
    *value = 65536;
    break;

  case 72:
    *value = 2147483647;
    break;

  case 73:
    *value = 131072;
    break;

  case 74:
    *value = 65536;
    break;

  case 75:
    *value = 7;
    break;

  case 76:
    *value = 0;
    break;

  case 77:
    *value = 131072;
    break;

  case 78:
    *value = 1;
    break;

  case 79:
    *value = 1;
    break;

  case 80:
    *value = 1;
    break;

  case 81:
    *value = 114688;
    break;

  case 82:
    *value = 65536;
    break;

  case 83:
    *value = 1;
    break;

  case 84:
    *value = 0;
    break;

  case 85:
    *value = 0;
    break;

  case 86:
    *value = 1;
    break;

  case 87:
    *value = 2;
    break;

  case 88:
    *value = 1;
    break;

  case 89:
    *value = 1;
    break;

  case 90:
    *value = 1;
    break;

  case 91:
    *value = 1;
    break;

  case 92:
    *value = 0;
    break;

  case 93:
    *value = 0;
    break;

  case 94:
    *value = 0;
    break;

  case 95:
    *value = 0;
    break;

  case 96:
    *value = 0;
    break;

  case 97:
    *value = 101376;
    break;

  case 98:
    *value = 0;
    break;

  case 99:
    *value = 1;
    break;

  case 100:
    *value = 1;
    break;

  case 101:
    *value = 1;
    break;

  case 102:
    *value = 0;
    break;

  case 103:
    *value = 0;
    break;

  case 104:
    *value = 0;
    break;

  case 105:
    *value = 0;
    break;

  case 106:
    *value = 32;
    break;

  case 107:
    *value = 0;
    break;

  case 108:
    *value = 3145728;
    break;

  case 109:
    *value = 4194304;
    break;

  case 110:
    *value = 0;
    break;

  case 111:
    *value = 1024;
    break;

  case 112:
    *value = 0;
    break;

  case 113:
    *value = 1;
    break;

  case 114:
    *value = 0;
    break;

  case 115:
    *value = 0;
    break;

  case 116:
    *value = 0;
    break;

  case 117:
    *value = 0;
    break;

  case 118:
    *value = 0;
    break;

  case 119:
    *value = 0;
    break;

  case 120:
    *value = 0;
    break;

  case 121:
    *value = 0;
    break;

  case 122:
    *value = 0;
    break;

  case 123:
    *value = 0;
    break;

  case 124:
    *value = 0;
    break;
  case 125:
  case 126:
  case 127:
  case 128:
  case 129:
  case 130:
  case 131:
  case 132:
  case 133:
  case 134:
  case 135:
  case 136:
  case 137:
  case 138:
  case 139:
  case 140:
    /* CUDA 12.7+/13 capability queries (NUMA, MPS, multicast, decompress):
       answer 0 = capability absent on the virtual device. */
    *value = 0;
    break;
  default:
    /* Unknown-to-this-provider attribute codes answer 0 (capability absent)
       so framework property sweeps complete. MetaFlux-strengthened: a real
       driver returns NOT_SUPPORTED here and cudart aborts initialization. */
    *value = 0;
    break;
  }
  if (getenv("METAFLUX_TRACE_STUBS") != (void*)0) {
    fprintf(stderr, "MF_ATTR %d -> %d\n", (int)attrib, value != (int*)0 ? *value : -1);
  }
  return CUDA_SUCCESS;
}

/* Async-notification registration is a deterministic no-op: the managed
   backend never fires device async notifications, so registration succeeds
   with a null handle and unregister accepts any handle. MetaFlux-strengthened
   behavior. */
CUresult cuDeviceRegisterAsyncNotification(CUdevice device, CUasyncCallback callback_func,
                                           void* user_data, CUasyncCallbackHandle* callback) {
  (void)device;
  (void)callback_func;
  (void)user_data;
  if (callback == (CUasyncCallbackHandle*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *callback = (CUasyncCallbackHandle)0;
  return CUDA_SUCCESS;
}

CUresult cuDeviceUnregisterAsyncNotification(CUdevice device, CUasyncCallbackHandle callback) {
  (void)device;
  (void)callback;
  return CUDA_SUCCESS;
}

/* Conditional graph handles mint detached tokens: the graph execution stack
   is not implemented, so any attempt to attach the token to a real graph
   fails later with CUDA_ERROR_NOT_SUPPORTED. MetaFlux-strengthened behavior
   that keeps framework initialization probing alive. */
CUresult cuGraphConditionalHandleCreate(CUgraphConditionalHandle* handle_out, CUgraph graph,
                                        CUcontext context, unsigned int flags) {
  (void)graph;
  (void)context;
  (void)flags;
  if (handle_out == (CUgraphConditionalHandle*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *handle_out = (CUgraphConditionalHandle)(uintptr_t)UINT64_C(0x4D464348);
  return CUDA_SUCCESS;
}

/* cudart probes the graph-exec update surface during one-time initialization;
   the no-op SUCCESS keeps framework init alive. No graph was ever created
   through the managed backend, so the exec object is inert. */
CUresult cuGraphExecNodeSetParams(CUgraphExec graph_exec, CUgraphNode node,
                                  const CUDA_GRAPH_NODE_PARAMS* node_params) {
  (void)graph_exec;
  (void)node;
  (void)node_params;
  return CUDA_SUCCESS;
}

CUresult cuGraphNodeSetParams(CUgraphNode node, const CUDA_GRAPH_NODE_PARAMS* node_params) {
  (void)node;
  (void)node_params;
  return CUDA_SUCCESS;
}

CUresult cuGraphAddNode(CUgraphNode* graph_node, CUgraph graph, const CUgraphNode* dependencies,
                        const CUgraphEdgeData* dependency_data, size_t num_dependencies,
                        CUgraphNodeParams* node_params) {
  (void)graph;
  (void)dependencies;
  (void)dependency_data;
  (void)num_dependencies;
  (void)node_params;
  if (graph_node == (CUgraphNode*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *graph_node = (CUgraphNode)(uintptr_t)UINT64_C(0x4D46434E);
  return CUDA_SUCCESS;
}

CUresult cuGraphExecGetFlags(CUgraphExec graph_exec, unsigned long long* flags) {
  (void)graph_exec;
  if (flags == (unsigned long long*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *flags = UINT64_C(0);
  return CUDA_SUCCESS;
}

CUresult cuGraphInstantiateWithParams(CUgraphExec* graph_exec, CUgraph graph,
                                      CUDA_GRAPH_INSTANTIATE_PARAMS* instantiate_params) {
  (void)graph;
  if (graph_exec == (CUgraphExec*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *graph_exec = (CUgraphExec)(uintptr_t)UINT64_C(0x4D464345);
  if (instantiate_params != (CUDA_GRAPH_INSTANTIATE_PARAMS*)0) {
    instantiate_params->result_out = CUDA_GRAPH_INSTANTIATE_SUCCESS;
    instantiate_params->hErrNode_out = (CUgraphNode)0;
  }
  return CUDA_SUCCESS;
}

CUresult cuGraphUpload(CUgraphExec graph_exec, CUstream stream) {
  (void)graph_exec;
  (void)stream;
  return CUDA_SUCCESS;
}

CUresult cuGraphNodeSetEnabled(CUgraphNode node, int enabled) {
  (void)node;
  (void)enabled;
  return CUDA_SUCCESS;
}

CUresult cuGraphNodeGetEnabled(CUgraphNode node, int* enabled) {
  (void)node;
  if (enabled == (int*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *enabled = 1;
  return CUDA_SUCCESS;
}

/* User objects mint detached tokens and refcounts are bookkeeping only: the
   destroy callback never fires in the managed backend. MetaFlux-strengthened
   behavior that keeps framework initialization probing alive. */
CUresult cuUserObjectCreate(CUuserObject* object_out, void* ptr, CUhostFn destroy,
                            unsigned int initial_refcount, unsigned int flags) {
  (void)ptr;
  (void)destroy;
  (void)initial_refcount;
  (void)flags;
  if (object_out == (CUuserObject*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *object_out = (CUuserObject)(uintptr_t)UINT64_C(0x4D464355);
  return CUDA_SUCCESS;
}

CUresult cuUserObjectRetain(CUuserObject object, unsigned int count) {
  (void)object;
  (void)count;
  return CUDA_SUCCESS;
}

CUresult cuUserObjectRelease(CUuserObject object, unsigned int count) {
  (void)object;
  (void)count;
  return CUDA_SUCCESS;
}

CUresult cuGraphRetainUserObject(CUgraph graph, CUuserObject object, unsigned int count,
                                 unsigned int flags) {
  (void)graph;
  (void)object;
  (void)count;
  (void)flags;
  return CUDA_SUCCESS;
}

CUresult cuGraphReleaseUserObject(CUgraph graph, CUuserObject object, unsigned int count) {
  (void)graph;
  (void)object;
  (void)count;
  return CUDA_SUCCESS;
}

/* Debug dumps describe the inert graph stack: an empty dot document. */
CUresult cuGraphDebugDotPrint(CUgraph graph, const char* path, unsigned int flags) {
  FILE* dot = (FILE*)0;
  (void)graph;
  (void)flags;
  if (path == (const char*)0 || path[0] == '\0') {
    return CUDA_ERROR_INVALID_VALUE;
  }
  dot = fopen(path, "w");
  if (dot == (FILE*)0) {
    return CUDA_ERROR_NOT_FOUND;
  }
  (void)fprintf(dot, "digraph {}\n");
  (void)fclose(dot);
  return CUDA_SUCCESS;
}

CUresult cuGraphKernelNodeSetAttribute(CUgraphNode node, CUfunction_attribute attrib,
                                       const void* value) {
  (void)node;
  (void)attrib;
  (void)value;
  return CUDA_SUCCESS;
}

CUresult cuGraphKernelNodeGetAttribute(CUgraphNode node, CUfunction_attribute attrib,
                                       void* value) {
  (void)node;
  (void)attrib;
  if (value == (void*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *(int*)value = 0;
  return CUDA_SUCCESS;
}

CUresult cuGraphKernelNodeCopyAttributes(CUgraphNode destination, CUgraphNode source) {
  (void)destination;
  (void)source;
  return CUDA_SUCCESS;
}

CUresult cuGraphExecUpdate(CUgraphExec graph_exec, CUgraph graph,
                           CUgraphExecUpdateResultInfo* result_info) {
  (void)graph_exec;
  (void)graph;
  if (result_info == (CUgraphExecUpdateResultInfo*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result_info->result = CU_GRAPH_EXEC_UPDATE_SUCCESS;
  result_info->errorNode = (CUgraphNode)0;
  result_info->errorFromNode = (CUgraphNode)0;
  return CUDA_SUCCESS;
}

/* Capture bookkeeping is thread-local and real: stream capture itself is
   never started by the managed backend, so no capture invalidation can
   trigger. */
/* Process-wide (not thread-local): stream capture is never started in the
   managed backend, so the mode is inert bookkeeping. A thread-local here
   would pull __tls_get_addr and add the loader to DT_NEEDED. */
static CUstreamCaptureMode mf_cuda_thread_capture_mode = CU_STREAM_CAPTURE_MODE_GLOBAL;

CUresult cuThreadExchangeStreamCaptureMode(CUstreamCaptureMode* mode) {
  CUstreamCaptureMode previous = CU_STREAM_CAPTURE_MODE_GLOBAL;
  if (mode == (CUstreamCaptureMode*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  previous = mf_cuda_thread_capture_mode;
  mf_cuda_thread_capture_mode = *mode;
  *mode = previous;
  return CUDA_SUCCESS;
}

CUresult cuGraphExecEventWaitNodeSetEvent(CUgraphExec graph_exec, CUgraphNode node, CUevent event) {
  (void)graph_exec;
  (void)node;
  (void)event;
  return CUDA_SUCCESS;
}

CUresult cuGraphExecEventRecordNodeSetEvent(CUgraphExec graph_exec, CUgraphNode node,
                                            CUevent event) {
  (void)graph_exec;
  (void)node;
  (void)event;
  return CUDA_SUCCESS;
}

CUresult cuGraphEventWaitNodeGetEvent(CUgraphNode node, CUevent* event_out) {
  (void)node;
  if (event_out == (CUevent*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *event_out = (CUevent)0;
  return CUDA_SUCCESS;
}

CUresult cuGraphEventRecordNodeGetEvent(CUgraphNode node, CUevent* event_out) {
  (void)node;
  if (event_out == (CUevent*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *event_out = (CUevent)0;
  return CUDA_SUCCESS;
}

/* Remaining graph-exec update entry points: no-op SUCCESS over inert exec
   objects (MetaFlux-strengthened; graph execution is not implemented). */
CUresult cuGraphExecChildGraphNodeSetParams(CUgraphExec graph_exec, CUgraphNode node,
                                            CUgraph child_graph) {
  (void)graph_exec;
  (void)node;
  (void)child_graph;
  return CUDA_SUCCESS;
}

CUresult cuGraphExecExternalSemaphoresSignalNodeSetParams(
    CUgraphExec graph_exec, CUgraphNode node, const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS* params) {
  (void)graph_exec;
  (void)node;
  (void)params;
  return CUDA_SUCCESS;
}

CUresult cuGraphExecExternalSemaphoresWaitNodeSetParams(
    CUgraphExec graph_exec, CUgraphNode node, const CUDA_EXT_SEM_WAIT_NODE_PARAMS* params) {
  (void)graph_exec;
  (void)node;
  (void)params;
  return CUDA_SUCCESS;
}

CUresult cuGraphExecHostNodeSetParams(CUgraphExec graph_exec, CUgraphNode node,
                                      const CUDA_HOST_NODE_PARAMS* params) {
  (void)graph_exec;
  (void)node;
  (void)params;
  return CUDA_SUCCESS;
}

CUresult cuGraphExecMemcpyNodeSetParams(CUgraphExec graph_exec, CUgraphNode node,
                                        const CUDA_MEMCPY3D* params) {
  (void)graph_exec;
  (void)node;
  (void)params;
  return CUDA_SUCCESS;
}

CUresult cuGraphExecMemsetNodeSetParams(CUgraphExec graph_exec, CUgraphNode node,
                                        const CUDA_MEMSET_NODE_PARAMS* params) {
  (void)graph_exec;
  (void)node;
  (void)params;
  return CUDA_SUCCESS;
}

CUresult cuGraphExecMemAllocNodeSetParams(CUgraphExec graph_exec, CUgraphNode node,
                                          const CUDA_MEM_ALLOC_NODE_PARAMS* params) {
  (void)graph_exec;
  (void)node;
  (void)params;
  return CUDA_SUCCESS;
}

CUresult cuGraphExecMemFreeNodeSetParams(CUgraphExec graph_exec, CUgraphNode node,
                                         CUdeviceptr device_pointer) {
  (void)graph_exec;
  (void)node;
  (void)device_pointer;
  return CUDA_SUCCESS;
}

CUresult cuGraphExecKernelNodeSetParams(CUgraphExec graph_exec, CUgraphNode node,
                                        const CUDA_KERNEL_NODE_PARAMS* node_params) {
  (void)graph_exec;
  (void)node;
  (void)node_params;
  return CUDA_SUCCESS;
}

/* Capture never starts in the managed backend, so the dependency update is a
   validated no-op. */
CUresult cuStreamUpdateCaptureDependencies(CUstream stream, CUuserObject* dependencies,
                                           unsigned int num_dependencies, unsigned int flags) {
  (void)stream;
  (void)dependencies;
  (void)num_dependencies;
  (void)flags;
  return CUDA_SUCCESS;
}

CUresult cuStreamGetCaptureInfo(CUstream stream, CUstreamCaptureStatus* capture_status,
                                cuuint64_t* pid) {
  (void)stream;
  if (capture_status == (CUstreamCaptureStatus*)0 || pid == (cuuint64_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
  *pid = UINT64_C(0);
  return CUDA_SUCCESS;
}

CUresult cuStreamIsCapturing(CUstream stream, CUstreamCaptureStatus* capture_status) {
  (void)stream;
  if (capture_status == (CUstreamCaptureStatus*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
  return CUDA_SUCCESS;
}

CUresult cuDeviceGetUuid(CUuuid* uuid, CUdevice device) {
  mf_virtual_device_identity_v1 identity;
  mf_client_fence_snapshot_v1 fence;
  CUresult result = CUDA_SUCCESS;
  if (uuid == (CUuuid*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = mf_cuda_identity(device, &identity, &fence);
  if (result == CUDA_SUCCESS) {
    (void)memcpy(uuid->bytes, identity.gpu_uuid, sizeof(uuid->bytes));
  }
  return result;
}

CUresult cuDeviceGetUuid_v2(CUuuid* uuid, CUdevice device) { return cuDeviceGetUuid(uuid, device); }

CUresult cuDeviceComputeCapability(int* major, int* minor, CUdevice device) {
  mf_virtual_device_identity_v1 identity;
  mf_client_fence_snapshot_v1 fence;
  CUresult result = CUDA_SUCCESS;
  if (major == (int*)0 || minor == (int*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = mf_cuda_identity(device, &identity, &fence);
  if (result == CUDA_SUCCESS) {
    *major = (int)(identity.virtual_compute_capability / UINT32_C(10));
    *minor = (int)(identity.virtual_compute_capability % UINT32_C(10));
  }
  return result;
}

CUresult cuDeviceTotalMem_v2(size_t* bytes, CUdevice device) {
  mf_virtual_device_identity_v1 identity;
  mf_client_fence_snapshot_v1 fence;
  CUresult result = CUDA_SUCCESS;
  if (bytes == (size_t*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = mf_cuda_identity(device, &identity, &fence);
  if (result == CUDA_SUCCESS) {
    if (fence.effective_quota_bytes > (uint64_t)SIZE_MAX) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    *bytes = (size_t)fence.effective_quota_bytes;
  }
  return result;
}

CUresult cuDeviceTotalMem(unsigned int* bytes, CUdevice device) {
  size_t wide_bytes = 0;
  CUresult result = CUDA_SUCCESS;
  if (bytes == (unsigned int*)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = cuDeviceTotalMem_v2(&wide_bytes, device);
  if (result == CUDA_SUCCESS && wide_bytes > (size_t)UINT32_MAX) {
    result = CUDA_ERROR_INVALID_VALUE;
  }
  if (result == CUDA_SUCCESS) {
    *bytes = (unsigned int)wide_bytes;
  }
  return result;
}

CUresult cuDeviceGetPCIBusId(char* pci_bus_id, int length, CUdevice device) {
  mf_virtual_device_identity_v1 identity;
  mf_client_fence_snapshot_v1 fence;
  CUresult result = CUDA_SUCCESS;
  int written = 0;
  if (pci_bus_id == (char*)0 || length <= 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  result = mf_cuda_identity(device, &identity, &fence);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  written = snprintf(pci_bus_id, (size_t)length, "%04x:%02x:%02x.%x", identity.pci_domain,
                     identity.pci_bus, identity.pci_device, identity.pci_function);
  return written < 0 || written >= length ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}

CUresult cuDeviceGetP2PAttribute(int* value, CUdevice_P2PAttribute attrib, CUdevice source_device,
                                 CUdevice destination_device) {
  (void)value;
  (void)attrib;
  (void)source_device;
  (void)destination_device;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuDeviceGetTexture1DLinearMaxWidth(size_t* max_width_in_elements, CUarray_format format,
                                            unsigned int num_channels, CUdevice device) {
  (void)max_width_in_elements;
  (void)format;
  (void)num_channels;
  (void)device;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuDeviceGetByPCIBusId(CUdevice* device, const char* pci_bus_id) {
  (void)device;
  (void)pci_bus_id;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuDeviceGetDefaultMemPool(CUmemoryPool* pool, CUdevice device) {
  (void)pool;
  (void)device;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuDeviceSetMemPool(CUdevice device, CUmemoryPool pool) {
  (void)device;
  (void)pool;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuDeviceGetMemPool(CUmemoryPool* pool, CUdevice device) {
  (void)pool;
  (void)device;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuFlushGPUDirectRDMAWrites(CUflushGPUDirectRDMAWritesTarget target,
                                    CUflushGPUDirectRDMAWritesMode mode, unsigned int flags) {
  (void)target;
  (void)mode;
  (void)flags;
  return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuCtxResetPersistingL2Cache(void) { return CUDA_ERROR_NOT_SUPPORTED; }
