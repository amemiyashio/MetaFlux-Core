#include "provider_internal.h"

typedef struct mf_cuda_error_entry {
  CUresult error;
  const char* name;
  const char* description;
} mf_cuda_error_entry;

static const mf_cuda_error_entry mf_cuda_errors[] = {
    {CUDA_SUCCESS, "CUDA_SUCCESS", "no error"},
    {CUDA_ERROR_INVALID_VALUE, "CUDA_ERROR_INVALID_VALUE", "invalid argument"},
    {CUDA_ERROR_OUT_OF_MEMORY, "CUDA_ERROR_OUT_OF_MEMORY", "out of memory"},
    {CUDA_ERROR_NOT_INITIALIZED, "CUDA_ERROR_NOT_INITIALIZED", "driver not initialized"},
    {CUDA_ERROR_DEINITIALIZED, "CUDA_ERROR_DEINITIALIZED", "driver view is terminal"},
    {CUDA_ERROR_NO_DEVICE, "CUDA_ERROR_NO_DEVICE", "no compatible device"},
    {CUDA_ERROR_INVALID_DEVICE, "CUDA_ERROR_INVALID_DEVICE", "invalid device ordinal"},
    {CUDA_ERROR_INVALID_IMAGE, "CUDA_ERROR_INVALID_IMAGE", "invalid module image"},
    {CUDA_ERROR_INVALID_CONTEXT, "CUDA_ERROR_INVALID_CONTEXT", "invalid context"},
    {CUDA_ERROR_INVALID_HANDLE, "CUDA_ERROR_INVALID_HANDLE", "invalid or stale handle"},
    {CUDA_ERROR_NOT_FOUND, "CUDA_ERROR_NOT_FOUND", "symbol or object not found"},
    {CUDA_ERROR_NOT_READY, "CUDA_ERROR_NOT_READY", "operation not ready"},
    {CUDA_ERROR_ILLEGAL_ADDRESS, "CUDA_ERROR_ILLEGAL_ADDRESS", "illegal device address"},
    {CUDA_ERROR_LAUNCH_FAILED, "CUDA_ERROR_LAUNCH_FAILED", "kernel launch failed"},
    {CUDA_ERROR_CONTEXT_IS_DESTROYED, "CUDA_ERROR_CONTEXT_IS_DESTROYED", "context is destroyed"},
    {CUDA_ERROR_NOT_SUPPORTED, "CUDA_ERROR_NOT_SUPPORTED", "operation not supported"},
    {CUDA_ERROR_SYSTEM_NOT_READY, "CUDA_ERROR_SYSTEM_NOT_READY", "runtime transport not ready"},
    {CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED, "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED",
     "operation not permitted when stream is capturing"},
    {CUDA_ERROR_STREAM_CAPTURE_INVALIDATED, "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
     "stream capture invalidated by a previous error"},
    {CUDA_ERROR_STREAM_CAPTURE_MERGE, "CUDA_ERROR_STREAM_CAPTURE_MERGE",
     "stream capture merge error"},
    {CUDA_ERROR_STREAM_CAPTURE_UNMATCHED, "CUDA_ERROR_STREAM_CAPTURE_UNMATCHED",
     "stream capture unmatched"},
    {CUDA_ERROR_STREAM_CAPTURE_UNJOINED, "CUDA_ERROR_STREAM_CAPTURE_UNJOINED",
     "stream capture unjoined"},
    {CUDA_ERROR_STREAM_CAPTURE_ISOLATION, "CUDA_ERROR_STREAM_CAPTURE_ISOLATION",
     "stream capture isolation error"},
    {CUDA_ERROR_STREAM_CAPTURE_IMPLICIT, "CUDA_ERROR_STREAM_CAPTURE_IMPLICIT",
     "operation not permitted on implicit stream capture"},
    {CUDA_ERROR_CAPTURED_EVENT, "CUDA_ERROR_CAPTURED_EVENT",
     "operation not permitted on an event last recorded in a capturing stream"},
    {CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD, "CUDA_ERROR_STREAM_CAPTURE_WRONG_THREAD",
     "stream capture ended on a different thread than it started"},
    {CUDA_ERROR_UNKNOWN, "CUDA_ERROR_UNKNOWN", "unknown error"}};

CUresult cuGetErrorName(CUresult error, const char** name) {
  size_t index = 0;
  if (name == (const char**)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  for (index = 0; index < sizeof(mf_cuda_errors) / sizeof(mf_cuda_errors[0]); ++index) {
    if (mf_cuda_errors[index].error == error) {
      *name = mf_cuda_errors[index].name;
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_INVALID_VALUE;
}

CUresult cuGetErrorString(CUresult error, const char** description) {
  size_t index = 0;
  if (description == (const char**)0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  for (index = 0; index < sizeof(mf_cuda_errors) / sizeof(mf_cuda_errors[0]); ++index) {
    if (mf_cuda_errors[index].error == error) {
      *description = mf_cuda_errors[index].description;
      return CUDA_SUCCESS;
    }
  }
  return CUDA_ERROR_INVALID_VALUE;
}

typedef struct mf_cuda_symbol_entry {
  const char* name;
  void* address;
  int minimum_version;
} mf_cuda_symbol_entry;

#define MF_CUDA_INTERNAL(name)
#define MF_CUDA_SYMBOL(name, version, status, route, parameters, arguments)                        \
  extern CUresult mf_cuda_public_##name parameters __asm__(#name);
#include "../symbols.def"
#undef MF_CUDA_SYMBOL
#undef MF_CUDA_INTERNAL

#define MF_CUDA_INTERNAL(name)
#define MF_CUDA_SYMBOL(name, version, status, route, parameters, arguments)                        \
  {#name, __extension__((void*)(mf_cuda_public_##name)), version},
static const mf_cuda_symbol_entry mf_cuda_symbols[] = {
#include "../symbols.def"
};
#undef MF_CUDA_SYMBOL
#undef MF_CUDA_INTERNAL

static const mf_cuda_symbol_entry* mf_cuda_find_symbol(const char* name) {
  size_t index = 0;
  for (index = 0; index < sizeof(mf_cuda_symbols) / sizeof(mf_cuda_symbols[0]); ++index) {
    if (strcmp(mf_cuda_symbols[index].name, name) == 0) {
      return &mf_cuda_symbols[index];
    }
  }
  return (const mf_cuda_symbol_entry*)0;
}

typedef struct mf_cuda_symbol_route {
  const char* base;
  const char* upgraded;
  int upgrade_version;
} mf_cuda_symbol_route;

static const mf_cuda_symbol_route mf_cuda_symbol_routes[] = {
    {"cuDeviceGetUuid", "cuDeviceGetUuid_v2", 11040},
    {"cuDeviceTotalMem", "cuDeviceTotalMem_v2", 3020},
    {"cuDevicePrimaryCtxRelease", "cuDevicePrimaryCtxRelease_v2", 11000},
    {"cuDevicePrimaryCtxReset", "cuDevicePrimaryCtxReset_v2", 11000},
    {"cuCtxCreate", "cuCtxCreate_v2", 3020},
    {"cuCtxDestroy", "cuCtxDestroy_v2", 4000},
    {"cuCtxPushCurrent", "cuCtxPushCurrent_v2", 4000},
    {"cuCtxPopCurrent", "cuCtxPopCurrent_v2", 4000},
    {"cuMemAlloc", "cuMemAlloc_v2", 3020},
    {"cuMemFree", "cuMemFree_v2", 3020},
    {"cuMemcpyHtoD", "cuMemcpyHtoD_v2", 3020},
    {"cuMemcpyDtoH", "cuMemcpyDtoH_v2", 3020},
    {"cuMemcpyDtoD", "cuMemcpyDtoD_v2", 3020},
    {"cuMemcpyHtoDAsync", "cuMemcpyHtoDAsync_v2", 3020},
    {"cuMemcpyDtoHAsync", "cuMemcpyDtoHAsync_v2", 3020},
    {"cuMemcpyDtoDAsync", "cuMemcpyDtoDAsync_v2", 3020},
    {"cuStreamDestroy", "cuStreamDestroy_v2", 4000},
    {"cuEventDestroy", "cuEventDestroy_v2", 4000},
    {"cuGetProcAddress", "cuGetProcAddress_v2", 12000}};

static const char* mf_cuda_versioned_symbol(const char* symbol, int cuda_version) {
  size_t index = 0;
  if (strcmp(symbol, "cuCtxCreate") == 0 && cuda_version >= 13000) {
    return "cuCtxCreate_v4";
  }
  for (index = 0; index < sizeof(mf_cuda_symbol_routes) / sizeof(mf_cuda_symbol_routes[0]);
       ++index) {
    if (strcmp(mf_cuda_symbol_routes[index].base, symbol) == 0) {
      return cuda_version >= mf_cuda_symbol_routes[index].upgrade_version
                 ? mf_cuda_symbol_routes[index].upgraded
                 : symbol;
    }
  }
  return symbol;
}

static const char* mf_cuda_per_thread_symbol(const char* symbol) {
  if (strcmp(symbol, "cuMemcpyHtoD") == 0 || strcmp(symbol, "cuMemcpyHtoD_v2") == 0) {
    return "cuMemcpyHtoD_v2_ptds";
  }
  if (strcmp(symbol, "cuMemcpyDtoH") == 0 || strcmp(symbol, "cuMemcpyDtoH_v2") == 0) {
    return "cuMemcpyDtoH_v2_ptds";
  }
  if (strcmp(symbol, "cuMemcpyDtoD") == 0 || strcmp(symbol, "cuMemcpyDtoD_v2") == 0) {
    return "cuMemcpyDtoD_v2_ptds";
  }
  if (strcmp(symbol, "cuMemcpyHtoDAsync") == 0 || strcmp(symbol, "cuMemcpyHtoDAsync_v2") == 0) {
    return "cuMemcpyHtoDAsync_v2_ptsz";
  }
  if (strcmp(symbol, "cuMemcpyDtoHAsync") == 0 || strcmp(symbol, "cuMemcpyDtoHAsync_v2") == 0) {
    return "cuMemcpyDtoHAsync_v2_ptsz";
  }
  if (strcmp(symbol, "cuMemcpyDtoDAsync") == 0 || strcmp(symbol, "cuMemcpyDtoDAsync_v2") == 0) {
    return "cuMemcpyDtoDAsync_v2_ptsz";
  }
  if (strcmp(symbol, "cuLaunchKernel") == 0) {
    return "cuLaunchKernel_ptsz";
  }
  if (strcmp(symbol, "cuStreamWaitEvent") == 0) {
    return "cuStreamWaitEvent_ptsz";
  }
  if (strcmp(symbol, "cuStreamQuery") == 0) {
    return "cuStreamQuery_ptsz";
  }
  if (strcmp(symbol, "cuStreamSynchronize") == 0) {
    return "cuStreamSynchronize_ptsz";
  }
  if (strcmp(symbol, "cuEventRecord") == 0) {
    return "cuEventRecord_ptsz";
  }
  return symbol;
}

/* Typed fallback for driver symbols the managed backend does not implement
   yet. cudart builds its dispatch table through one full lookup sweep and
   requires every entry to resolve, so unknown well-formed cu* symbols resolve
   to this stub and each real gap surfaces at call time as
   CUDA_ERROR_NOT_SUPPORTED. MetaFlux-strengthened behavior. */
void* mf_cuda_gap_lookup(const char* symbol);

CUresult cuGetProcAddress_v2(const char* symbol, void** function, int cuda_version,
                             cuuint64_t flags, CUdriverProcAddressQueryResult* symbol_status) {
  const mf_cuda_symbol_entry* entry = (const mf_cuda_symbol_entry*)0;
  const mf_cuda_symbol_entry* per_thread_entry = (const mf_cuda_symbol_entry*)0;
  const char* selected_symbol = (const char*)0;
  CUdriverProcAddressQueryResult query_result = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  const cuuint64_t known_flags = (cuuint64_t)(CU_GET_PROC_ADDRESS_LEGACY_STREAM |
                                              CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM);
  if (function == (void**)0 || symbol == (const char*)0 || cuda_version < 0 ||
      (flags & ~known_flags) != UINT64_C(0) || flags == known_flags) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  *function = (void*)0;
  {
    void* graph_fn = mf_cuda_graph_proc_lookup(symbol, cuda_version, flags);
    if (graph_fn != (void*)0) {
      *function = graph_fn;
      query_result = CU_GET_PROC_ADDRESS_SUCCESS;
      if (symbol_status != (CUdriverProcAddressQueryResult*)0) {
        *symbol_status = query_result;
      }
      return CUDA_SUCCESS;
    }
  }
  selected_symbol = mf_cuda_versioned_symbol(symbol, cuda_version);
  entry = mf_cuda_find_symbol(selected_symbol);
  if (entry == (const mf_cuda_symbol_entry*)0) {
    entry = mf_cuda_find_symbol(symbol);
  }
  if (entry != (const mf_cuda_symbol_entry*)0 && cuda_version < entry->minimum_version) {
    query_result = CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT;
    entry = (const mf_cuda_symbol_entry*)0;
  }
  if ((flags & (cuuint64_t)CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM) != UINT64_C(0)) {
    selected_symbol =
        mf_cuda_per_thread_symbol(entry == (const mf_cuda_symbol_entry*)0 ? symbol : entry->name);
    per_thread_entry = mf_cuda_find_symbol(selected_symbol);
    if (per_thread_entry != (const mf_cuda_symbol_entry*)0 &&
        cuda_version >= per_thread_entry->minimum_version) {
      entry = per_thread_entry;
    }
  }
  if (entry != (const mf_cuda_symbol_entry*)0) {
    *function = entry->address;
    query_result = CU_GET_PROC_ADDRESS_SUCCESS;
  } else {
    void* gap_fn = mf_cuda_gap_lookup(symbol);
    if (gap_fn != (void*)0) {
      *function = gap_fn;
      query_result = CU_GET_PROC_ADDRESS_SUCCESS;
    }
  }
  if (symbol_status != (CUdriverProcAddressQueryResult*)0) {
    *symbol_status = query_result;
  }
  return CUDA_SUCCESS;
}

CUresult cuGetProcAddress(const char* symbol, void** function, int cuda_version, cuuint64_t flags) {
  CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
  return cuGetProcAddress_v2(symbol, function, cuda_version, flags, &status);
}
