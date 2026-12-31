/* GPU passthrough backend: forwards mf_backend_api_v1 resource, copy, event,
   module, and launch operations to a real CUDA driver resolved via dlopen.
   Without a usable driver the backend enumerates zero devices and every
   device/execution entry point honestly returns MF_BACKEND_UNSUPPORTED. */
#include <metaflux/contracts/hal/api.h>

#include <dlfcn.h>

#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr auto kDefaultDriver = "libcuda.so.1";
constexpr int kCudaSuccess = 0;
constexpr int kCudaErrorInvalidValue = 1;
constexpr int kCudaErrorOutOfMemory = 2;
constexpr int kCudaErrorNotInitialized = 3;
constexpr int kCudaErrorNoDevice = 100;
constexpr int kCudaErrorInvalidDevice = 101;
constexpr int kCudaErrorInvalidImage = 200;
constexpr int kCudaErrorInvalidContext = 201;
constexpr int kCudaErrorNoBinaryForGpu = 209;
constexpr int kCudaErrorInvalidPtx = 218;
constexpr int kCudaErrorInvalidHandle = 400;
constexpr int kCudaErrorNotFound = 500;
constexpr int kCudaErrorNotReady = 600;
constexpr int kCudaErrorLaunchOutOfResources = 701;
constexpr int kCudaErrorLaunchTimeout = 702;
constexpr int kCudaErrorIllegalAddress = 700;
constexpr int kCudaErrorHardwareStackError = 714;
constexpr int kCudaErrorLaunchFailed = 719;

constexpr unsigned kCuStreamNonBlocking = 1U;
constexpr unsigned kCuEventDisableTiming = 2U;
constexpr int kCuDevAttrComputeCapabilityMajor = 75;
constexpr int kCuDevAttrComputeCapabilityMinor = 76;

constexpr std::uint64_t kCapabilities =
    MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS;
constexpr std::size_t kPackedArgRecordSize = 48U;
constexpr std::size_t kPackedArgValueOffset = 24U;
constexpr std::uint32_t kPackedArgKindBuffer = 1U;

mf_backend_status_v1 map_cuda_error(int rc) noexcept {
  switch (rc) {
    case kCudaSuccess:
      return MF_BACKEND_SUCCESS;
    case kCudaErrorInvalidValue:
    case kCudaErrorInvalidDevice:
    case kCudaErrorInvalidHandle:
    case kCudaErrorInvalidContext:
    case kCudaErrorNotFound:
      return MF_BACKEND_INVALID_ARGUMENT;
    case kCudaErrorOutOfMemory:
    case kCudaErrorLaunchOutOfResources:
      return MF_BACKEND_OUT_OF_MEMORY;
    case kCudaErrorInvalidImage:
    case kCudaErrorNoBinaryForGpu:
    case kCudaErrorInvalidPtx:
      return MF_BACKEND_COMPILATION_FAILED;
    case kCudaErrorNotReady:
      return MF_BACKEND_BUSY;
    case kCudaErrorLaunchTimeout:
      return MF_BACKEND_TIMEOUT;
    case kCudaErrorNoDevice:
    case kCudaErrorNotInitialized:
      return MF_BACKEND_UNSUPPORTED;
    case kCudaErrorIllegalAddress:
    case kCudaErrorHardwareStackError:
    case kCudaErrorLaunchFailed:
      return MF_BACKEND_DEVICE_LOST;
    default:
      return MF_BACKEND_INTERNAL_ERROR;
  }
}

struct DriverApi {
  void* handle = nullptr;
  int (*cu_init)(unsigned) = nullptr;
  int (*cu_device_get_count)(int*) = nullptr;
  int (*cu_device_get_name)(char*, int, int) = nullptr;
  int (*cu_device_total_mem)(std::size_t*, int) = nullptr;
  int (*cu_device_get_attribute)(int*, int, int) = nullptr;
  int (*cu_device_get)(int*, int) = nullptr;
  int (*cu_ctx_create_v3)(void**, void*, int, unsigned, int) = nullptr;
  int (*cu_ctx_create_v2)(void**, unsigned, int) = nullptr;
  int (*cu_ctx_destroy)(void*) = nullptr;
  int (*cu_ctx_set_current)(void*) = nullptr;
  int (*cu_ctx_synchronize)() = nullptr;
  int (*cu_stream_create)(void**, unsigned) = nullptr;
  int (*cu_stream_destroy)(void*) = nullptr;
  int (*cu_stream_synchronize)(void*) = nullptr;
  int (*cu_stream_query)(void*) = nullptr;
  int (*cu_event_create)(void**, unsigned) = nullptr;
  int (*cu_event_destroy)(void*) = nullptr;
  int (*cu_event_record)(void*, void*) = nullptr;
  int (*cu_event_query)(void*) = nullptr;
  int (*cu_event_synchronize)(void*) = nullptr;
  int (*cu_module_load_data)(void**, const void*) = nullptr;
  int (*cu_module_unload)(void*) = nullptr;
  int (*cu_module_get_function)(void**, void*, const char*) = nullptr;
  int (*cu_mem_alloc)(unsigned long long*, std::size_t) = nullptr;
  int (*cu_mem_free)(unsigned long long) = nullptr;
  int (*cu_memcpy_h_to_d)(unsigned long long, const void*, std::size_t) = nullptr;
  int (*cu_memcpy_d_to_h)(void*, unsigned long long, std::size_t) = nullptr;
  int (*cu_memcpy_d_to_d)(unsigned long long, unsigned long long, std::size_t) = nullptr;
  int (*cu_memcpy_h_to_d_async)(unsigned long long, const void*, std::size_t, void*) = nullptr;
  int (*cu_memcpy_d_to_h_async)(void*, unsigned long long, std::size_t, void*) = nullptr;
  int (*cu_memcpy_d_to_d_async)(unsigned long long, unsigned long long, std::size_t,
                                void*) = nullptr;
  int (*cu_launch_kernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                          unsigned, void*, void**, void**) = nullptr;
  bool usable = false;
  bool probed = false;
};

template <typename Fn>
Fn resolve_any(void* handle, const char* primary, const char* fallback = nullptr) noexcept {
  void* sym = dlsym(handle, primary);
  if (sym == nullptr && fallback != nullptr) {
    sym = dlsym(handle, fallback);
  }
  return reinterpret_cast<Fn>(sym);
}

void close_driver(DriverApi& api) noexcept {
  if (api.handle != nullptr) {
    dlclose(api.handle);
    api = DriverApi{};
  }
}

void probe_driver(DriverApi& api) {
  if (api.probed) {
    return;
  }
  api.probed = true;
  const char* configured = std::getenv("METAFLUX_GPU_PASSTHROUGH_DRIVER");
  const char* path = (configured != nullptr && configured[0] != '\0') ? configured : kDefaultDriver;
  api.handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (api.handle == nullptr) {
    return;
  }
  api.cu_init = resolve_any<int (*)(unsigned)>(api.handle, "cuInit");
  api.cu_device_get_count = resolve_any<int (*)(int*)>(api.handle, "cuDeviceGetCount");
  api.cu_device_get_name = resolve_any<int (*)(char*, int, int)>(api.handle, "cuDeviceGetName");
  api.cu_device_total_mem =
      resolve_any<int (*)(std::size_t*, int)>(api.handle, "cuDeviceTotalMem_v2", "cuDeviceTotalMem");
  api.cu_device_get_attribute =
      resolve_any<int (*)(int*, int, int)>(api.handle, "cuDeviceGetAttribute");
  api.cu_device_get = resolve_any<int (*)(int*, int)>(api.handle, "cuDeviceGet");
  api.cu_ctx_create_v3 =
      resolve_any<int (*)(void**, void*, int, unsigned, int)>(api.handle, "cuCtxCreate_v3");
  api.cu_ctx_create_v2 =
      resolve_any<int (*)(void**, unsigned, int)>(api.handle, "cuCtxCreate_v2", "cuCtxCreate");
  api.cu_ctx_destroy = resolve_any<int (*)(void*)>(api.handle, "cuCtxDestroy_v2", "cuCtxDestroy");
  api.cu_ctx_set_current = resolve_any<int (*)(void*)>(api.handle, "cuCtxSetCurrent");
  api.cu_ctx_synchronize = resolve_any<int (*)()>(api.handle, "cuCtxSynchronize");
  api.cu_stream_create = resolve_any<int (*)(void**, unsigned)>(api.handle, "cuStreamCreate");
  api.cu_stream_destroy =
      resolve_any<int (*)(void*)>(api.handle, "cuStreamDestroy_v2", "cuStreamDestroy");
  api.cu_stream_synchronize = resolve_any<int (*)(void*)>(api.handle, "cuStreamSynchronize");
  api.cu_stream_query = resolve_any<int (*)(void*)>(api.handle, "cuStreamQuery");
  api.cu_event_create = resolve_any<int (*)(void**, unsigned)>(api.handle, "cuEventCreate");
  api.cu_event_destroy =
      resolve_any<int (*)(void*)>(api.handle, "cuEventDestroy_v2", "cuEventDestroy");
  api.cu_event_record = resolve_any<int (*)(void*, void*)>(api.handle, "cuEventRecord");
  api.cu_event_query = resolve_any<int (*)(void*)>(api.handle, "cuEventQuery");
  api.cu_event_synchronize = resolve_any<int (*)(void*)>(api.handle, "cuEventSynchronize");
  api.cu_module_load_data =
      resolve_any<int (*)(void**, const void*)>(api.handle, "cuModuleLoadData");
  api.cu_module_unload = resolve_any<int (*)(void*)>(api.handle, "cuModuleUnload");
  api.cu_module_get_function =
      resolve_any<int (*)(void**, void*, const char*)>(api.handle, "cuModuleGetFunction");
  api.cu_mem_alloc =
      resolve_any<int (*)(unsigned long long*, std::size_t)>(api.handle, "cuMemAlloc_v2", "cuMemAlloc");
  api.cu_mem_free =
      resolve_any<int (*)(unsigned long long)>(api.handle, "cuMemFree_v2", "cuMemFree");
  api.cu_memcpy_h_to_d = resolve_any<int (*)(unsigned long long, const void*, std::size_t)>(
      api.handle, "cuMemcpyHtoD_v2", "cuMemcpyHtoD");
  api.cu_memcpy_d_to_h = resolve_any<int (*)(void*, unsigned long long, std::size_t)>(
      api.handle, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
  api.cu_memcpy_d_to_d = resolve_any<int (*)(unsigned long long, unsigned long long, std::size_t)>(
      api.handle, "cuMemcpyDtoD_v2", "cuMemcpyDtoD");
  api.cu_memcpy_h_to_d_async =
      resolve_any<int (*)(unsigned long long, const void*, std::size_t, void*)>(
          api.handle, "cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
  api.cu_memcpy_d_to_h_async =
      resolve_any<int (*)(void*, unsigned long long, std::size_t, void*)>(
          api.handle, "cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
  api.cu_memcpy_d_to_d_async =
      resolve_any<int (*)(unsigned long long, unsigned long long, std::size_t, void*)>(
          api.handle, "cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync");
  api.cu_launch_kernel =
      resolve_any<int (*)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                          unsigned, void*, void**, void**)>(api.handle, "cuLaunchKernel");

  const bool has_core =
      api.cu_init != nullptr && api.cu_device_get_count != nullptr && api.cu_device_get != nullptr &&
      (api.cu_ctx_create_v3 != nullptr || api.cu_ctx_create_v2 != nullptr) &&
      api.cu_ctx_destroy != nullptr && api.cu_stream_create != nullptr &&
      api.cu_stream_destroy != nullptr && api.cu_stream_synchronize != nullptr &&
      api.cu_event_create != nullptr && api.cu_event_destroy != nullptr &&
      api.cu_event_record != nullptr && api.cu_event_query != nullptr &&
      api.cu_event_synchronize != nullptr && api.cu_module_load_data != nullptr &&
      api.cu_module_unload != nullptr && api.cu_module_get_function != nullptr &&
      api.cu_mem_alloc != nullptr && api.cu_mem_free != nullptr &&
      api.cu_launch_kernel != nullptr &&
      (api.cu_memcpy_h_to_d_async != nullptr || api.cu_memcpy_h_to_d != nullptr) &&
      (api.cu_memcpy_d_to_h_async != nullptr || api.cu_memcpy_d_to_h != nullptr) &&
      (api.cu_memcpy_d_to_d_async != nullptr || api.cu_memcpy_d_to_d != nullptr);
  if (!has_core) {
    close_driver(api);
    api.probed = true;
    return;
  }
  if (api.cu_init(0U) != kCudaSuccess) {
    close_driver(api);
    api.probed = true;
    return;
  }
  int count = 0;
  if (api.cu_device_get_count(&count) != kCudaSuccess || count <= 0) {
    close_driver(api);
    api.probed = true;
    return;
  }
  api.usable = true;
}

int create_driver_context(const DriverApi& api, void** out_ctx, int dev) noexcept {
  if (api.cu_ctx_create_v3 != nullptr) {
    return api.cu_ctx_create_v3(out_ctx, nullptr, 0, 0U, dev);
  }
  return api.cu_ctx_create_v2(out_ctx, 0U, dev);
}

std::vector<std::string> parse_ptx_entries(const std::uint8_t* bytes, std::uint64_t size) {
  std::vector<std::string> entries;
  if (bytes == nullptr || size == 0U) {
    return entries;
  }
  const std::string text(reinterpret_cast<const char*>(bytes), static_cast<std::size_t>(size));
  std::size_t pos = 0U;
  while ((pos = text.find(".entry", pos)) != std::string::npos) {
    if (pos > 0U && (std::isalnum(static_cast<unsigned char>(text[pos - 1U])) != 0 ||
                     text[pos - 1U] == '_')) {
      pos += 6U;
      continue;
    }
    pos += 6U;
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0) {
      ++pos;
    }
    const std::size_t start = pos;
    while (pos < text.size() &&
           (std::isalnum(static_cast<unsigned char>(text[pos])) != 0 || text[pos] == '_' ||
            text[pos] == '$' || text[pos] == '.')) {
      ++pos;
    }
    if (pos > start) {
      entries.emplace_back(text.substr(start, pos - start));
    }
  }
  return entries;
}

struct ContextRecord {
  std::uint32_t device_index = 0U;
  void* cu_ctx = nullptr;
};

struct QueueRecord {
  mf_backend_context_v1 context_id = 0U;
  void* cu_stream = nullptr;
};

struct MemoryRecord {
  mf_backend_context_v1 context_id = 0U;
  unsigned long long device_ptr = 0ULL;
  std::uint64_t byte_count = 0ULL;
};

struct ModuleRecord {
  std::uint32_t device_index = 0U;
  mf_backend_context_v1 context_id = 0U;
  void* cu_module = nullptr;
  std::vector<void*> functions;
};

struct EventRecord {
  mf_backend_context_v1 context_id = 0U;
  void* cu_event = nullptr;
};

struct PassthroughInstance {
  mf_backend_host_api_v1 host = {};
  DriverApi api = {};
  std::mutex mutex;
  std::uint64_t next_handle = 1U;
  std::unordered_map<mf_backend_context_v1, ContextRecord> contexts;
  std::unordered_map<mf_backend_queue_v1, QueueRecord> queues;
  std::unordered_map<mf_backend_memory_v1, MemoryRecord> memories;
  std::unordered_map<mf_backend_module_v1, ModuleRecord> modules;
  std::unordered_map<mf_backend_event_v1, EventRecord> events;
  std::unordered_map<std::uint32_t, mf_backend_context_v1> module_contexts;

  void log(std::uint32_t level, const std::string& msg) const noexcept {
    if (host.log != nullptr) {
      host.log(host.host_context, level, msg.data(), msg.size());
    }
  }

  mf_backend_status_v1 bind_context_locked(mf_backend_context_v1 context_id) const noexcept {
    auto it = contexts.find(context_id);
    if (it == contexts.end()) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    if (api.cu_ctx_set_current != nullptr) {
      const int rc = api.cu_ctx_set_current(it->second.cu_ctx);
      if (rc != kCudaSuccess) {
        return map_cuda_error(rc);
      }
    }
    return MF_BACKEND_SUCCESS;
  }

  void teardown_locked() noexcept {
    if (api.usable) {
      for (auto& [id, ev] : events) {
        (void)id;
        (void)bind_context_locked(ev.context_id);
        if (ev.cu_event != nullptr) {
          (void)api.cu_event_destroy(ev.cu_event);
        }
      }
      for (auto& [id, q] : queues) {
        (void)id;
        (void)bind_context_locked(q.context_id);
        if (q.cu_stream != nullptr) {
          (void)api.cu_stream_destroy(q.cu_stream);
        }
      }
      for (auto& [id, mod] : modules) {
        (void)id;
        (void)bind_context_locked(mod.context_id);
        if (mod.cu_module != nullptr) {
          (void)api.cu_module_unload(mod.cu_module);
        }
      }
      for (auto& [id, mem] : memories) {
        (void)id;
        (void)bind_context_locked(mem.context_id);
        if (mem.device_ptr != 0ULL) {
          (void)api.cu_mem_free(mem.device_ptr);
        }
      }
      for (auto& [id, ctx] : contexts) {
        (void)id;
        if (ctx.cu_ctx != nullptr) {
          (void)api.cu_ctx_destroy(ctx.cu_ctx);
        }
      }
    }
    events.clear();
    queues.clear();
    modules.clear();
    memories.clear();
    module_contexts.clear();
    contexts.clear();
    close_driver(api);
  }
};

struct InstanceRegistry {
  std::mutex mutex;
  std::uint64_t next_id = 1U;
  std::unordered_map<mf_backend_instance_v1, std::shared_ptr<PassthroughInstance>> instances;
};

InstanceRegistry& registry() {
  static InstanceRegistry reg;
  return reg;
}

std::shared_ptr<PassthroughInstance> lookup_instance(mf_backend_instance_v1 id) {
  if (id == 0U) {
    return {};
  }
  auto& reg = registry();
  std::lock_guard lock(reg.mutex);
  auto it = reg.instances.find(id);
  return it == reg.instances.end() ? std::shared_ptr<PassthroughInstance>{} : it->second;
}

} // namespace

extern "C" {

mf_backend_status_v1 mf_gpu_passthrough_create_instance(const mf_backend_host_api_v1* host_api,
                                                        mf_backend_instance_v1* out_instance) {
  if (host_api == nullptr || out_instance == nullptr ||
      host_api->abi_version != MF_BACKEND_ABI_VERSION_1 ||
      host_api->struct_size < sizeof(mf_backend_host_api_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  auto inst = std::make_shared<PassthroughInstance>();
  inst->host = *host_api;
  probe_driver(inst->api);

  auto& reg = registry();
  std::lock_guard lock(reg.mutex);
  const mf_backend_instance_v1 id = reg.next_id++;
  reg.instances.emplace(id, std::move(inst));
  *out_instance = id;
  return MF_BACKEND_SUCCESS;
}

void mf_gpu_passthrough_destroy_instance(mf_backend_instance_v1 instance) {
  std::shared_ptr<PassthroughInstance> inst;
  {
    auto& reg = registry();
    std::lock_guard lock(reg.mutex);
    auto it = reg.instances.find(instance);
    if (it == reg.instances.end()) {
      return;
    }
    inst = std::move(it->second);
    reg.instances.erase(it);
  }
  std::lock_guard lock(inst->mutex);
  inst->teardown_locked();
}

mf_backend_status_v1
mf_gpu_passthrough_enumerate_devices(mf_backend_instance_v1 instance, std::uint32_t* inout_count,
                                     mf_backend_device_info_v1* devices) {
  auto inst = lookup_instance(instance);
  if (!inst || inout_count == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  if (!inst->api.usable) {
    *inout_count = 0U;
    return MF_BACKEND_SUCCESS;
  }
  int count = 0;
  const int rc = inst->api.cu_device_get_count(&count);
  if (rc != kCudaSuccess) {
    return map_cuda_error(rc);
  }
  if (count <= 0) {
    *inout_count = 0U;
    return MF_BACKEND_SUCCESS;
  }
  const auto total = static_cast<std::uint32_t>(count);
  if (devices == nullptr) {
    *inout_count = total;
    return MF_BACKEND_SUCCESS;
  }
  const std::uint32_t reportable = total < *inout_count ? total : *inout_count;
  for (std::uint32_t i = 0U; i < reportable; ++i) {
    auto& device = devices[i];
    device = mf_backend_device_info_v1{};
    device.struct_size = sizeof(mf_backend_device_info_v1);
    device.backend_device_index = i;
    device.capability_bits = kCapabilities;
    int cu_dev = static_cast<int>(i);
    (void)inst->api.cu_device_get(&cu_dev, static_cast<int>(i));
    if (inst->api.cu_device_get_name != nullptr) {
      (void)inst->api.cu_device_get_name(reinterpret_cast<char*>(device.display_name),
                                         static_cast<int>(sizeof(device.display_name)), cu_dev);
    }
    if (inst->api.cu_device_total_mem != nullptr) {
      std::size_t mem_bytes = 0U;
      if (inst->api.cu_device_total_mem(&mem_bytes, cu_dev) == kCudaSuccess) {
        device.memory_capacity_bytes = static_cast<std::uint64_t>(mem_bytes);
      }
    }
    if (inst->api.cu_device_get_attribute != nullptr) {
      int major = 0;
      int minor = 0;
      (void)inst->api.cu_device_get_attribute(&major, kCuDevAttrComputeCapabilityMajor, cu_dev);
      (void)inst->api.cu_device_get_attribute(&minor, kCuDevAttrComputeCapabilityMinor, cu_dev);
      device.virtual_compute_capability =
          static_cast<std::uint32_t>(major) * UINT32_C(10) + static_cast<std::uint32_t>(minor);
    }
  }
  *inout_count = reportable;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 mf_gpu_passthrough_create_context(mf_backend_instance_v1 instance,
                                                       std::uint32_t device_index,
                                                       mf_backend_context_v1* out_context) {
  auto inst = lookup_instance(instance);
  if (!inst || out_context == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  if (!inst->api.usable) {
    return MF_BACKEND_UNSUPPORTED;
  }
  int count = 0;
  int rc = inst->api.cu_device_get_count(&count);
  if (rc != kCudaSuccess) {
    return map_cuda_error(rc);
  }
  if (count <= 0 || device_index >= static_cast<std::uint32_t>(count)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  int cu_dev = 0;
  rc = inst->api.cu_device_get(&cu_dev, static_cast<int>(device_index));
  if (rc != kCudaSuccess) {
    return map_cuda_error(rc);
  }
  void* cu_ctx = nullptr;
  rc = create_driver_context(inst->api, &cu_ctx, cu_dev);
  if (rc != kCudaSuccess || cu_ctx == nullptr) {
    return rc != kCudaSuccess ? map_cuda_error(rc) : MF_BACKEND_INTERNAL_ERROR;
  }
  const mf_backend_context_v1 id = inst->next_handle++;
  inst->contexts.emplace(id, ContextRecord{device_index, cu_ctx});
  *out_context = id;
  return MF_BACKEND_SUCCESS;
}

void mf_gpu_passthrough_destroy_context(mf_backend_instance_v1 instance,
                                        mf_backend_context_v1 context) {
  auto inst = lookup_instance(instance);
  if (!inst || context == 0U) {
    return;
  }
  std::lock_guard lock(inst->mutex);
  auto it = inst->contexts.find(context);
  if (it == inst->contexts.end()) {
    return;
  }
  if (inst->api.usable) {
    (void)inst->bind_context_locked(context);
    for (auto ev_it = inst->events.begin(); ev_it != inst->events.end();) {
      if (ev_it->second.context_id == context) {
        if (ev_it->second.cu_event != nullptr) {
          (void)inst->api.cu_event_destroy(ev_it->second.cu_event);
        }
        ev_it = inst->events.erase(ev_it);
      } else {
        ++ev_it;
      }
    }
    for (auto q_it = inst->queues.begin(); q_it != inst->queues.end();) {
      if (q_it->second.context_id == context) {
        if (q_it->second.cu_stream != nullptr) {
          (void)inst->api.cu_stream_destroy(q_it->second.cu_stream);
        }
        q_it = inst->queues.erase(q_it);
      } else {
        ++q_it;
      }
    }
    for (auto m_it = inst->modules.begin(); m_it != inst->modules.end();) {
      if (m_it->second.context_id == context) {
        if (m_it->second.cu_module != nullptr) {
          (void)inst->api.cu_module_unload(m_it->second.cu_module);
        }
        m_it = inst->modules.erase(m_it);
      } else {
        ++m_it;
      }
    }
    for (auto mem_it = inst->memories.begin(); mem_it != inst->memories.end();) {
      if (mem_it->second.context_id == context) {
        if (mem_it->second.device_ptr != 0ULL) {
          (void)inst->api.cu_mem_free(mem_it->second.device_ptr);
        }
        mem_it = inst->memories.erase(mem_it);
      } else {
        ++mem_it;
      }
    }
    if (it->second.cu_ctx != nullptr) {
      (void)inst->api.cu_ctx_destroy(it->second.cu_ctx);
    }
  }
  for (auto mc_it = inst->module_contexts.begin(); mc_it != inst->module_contexts.end();) {
    if (mc_it->second == context) {
      mc_it = inst->module_contexts.erase(mc_it);
    } else {
      ++mc_it;
    }
  }
  inst->contexts.erase(it);
}

mf_backend_status_v1 mf_gpu_passthrough_create_queue(mf_backend_instance_v1 instance,
                                                     mf_backend_context_v1 context,
                                                     mf_backend_queue_v1* out_queue) {
  auto inst = lookup_instance(instance);
  if (!inst || out_queue == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  if (!inst->api.usable) {
    return MF_BACKEND_UNSUPPORTED;
  }
  const auto bind = inst->bind_context_locked(context);
  if (bind != MF_BACKEND_SUCCESS) {
    return bind;
  }
  void* cu_stream = nullptr;
  const int rc = inst->api.cu_stream_create(&cu_stream, kCuStreamNonBlocking);
  if (rc != kCudaSuccess || cu_stream == nullptr) {
    return rc != kCudaSuccess ? map_cuda_error(rc) : MF_BACKEND_INTERNAL_ERROR;
  }
  const mf_backend_queue_v1 id = inst->next_handle++;
  inst->queues.emplace(id, QueueRecord{context, cu_stream});
  *out_queue = id;
  return MF_BACKEND_SUCCESS;
}

void mf_gpu_passthrough_destroy_queue(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U) {
    return;
  }
  std::lock_guard lock(inst->mutex);
  auto it = inst->queues.find(queue);
  if (it == inst->queues.end()) {
    return;
  }
  if (inst->api.usable && it->second.cu_stream != nullptr) {
    (void)inst->bind_context_locked(it->second.context_id);
    (void)inst->api.cu_stream_destroy(it->second.cu_stream);
  }
  inst->queues.erase(it);
}

mf_backend_status_v1 mf_gpu_passthrough_allocate_memory(mf_backend_instance_v1 instance,
                                                        mf_backend_context_v1 context,
                                                        std::uint64_t byte_count,
                                                        std::uint64_t alignment,
                                                        mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (alignment != 0ULL && (alignment & (alignment - 1ULL)) != 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  if (!inst->api.usable) {
    return MF_BACKEND_UNSUPPORTED;
  }
  const auto bind = inst->bind_context_locked(context);
  if (bind != MF_BACKEND_SUCCESS) {
    return bind;
  }
  unsigned long long dptr = 0ULL;
  const int rc = inst->api.cu_mem_alloc(&dptr, static_cast<std::size_t>(byte_count));
  if (rc != kCudaSuccess || dptr == 0ULL) {
    return rc != kCudaSuccess ? map_cuda_error(rc) : MF_BACKEND_OUT_OF_MEMORY;
  }
  const mf_backend_memory_v1 id = inst->next_handle++;
  inst->memories.emplace(id, MemoryRecord{context, dptr, byte_count});
  *out_memory = id;
  return MF_BACKEND_SUCCESS;
}

void mf_gpu_passthrough_free_memory(mf_backend_instance_v1 instance, mf_backend_memory_v1 memory) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U) {
    return;
  }
  std::lock_guard lock(inst->mutex);
  auto it = inst->memories.find(memory);
  if (it == inst->memories.end()) {
    return;
  }
  if (inst->api.usable && it->second.device_ptr != 0ULL) {
    (void)inst->bind_context_locked(it->second.context_id);
    (void)inst->api.cu_mem_free(it->second.device_ptr);
  }
  inst->memories.erase(it);
}

mf_backend_status_v1
mf_gpu_passthrough_load_module(mf_backend_instance_v1 instance, std::uint32_t device_index,
                               const std::uint8_t* artifact_bytes, std::uint64_t artifact_size,
                               mf_backend_module_v1* out_module) {
  auto inst = lookup_instance(instance);
  if (!inst || artifact_bytes == nullptr || out_module == nullptr || artifact_size == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  if (!inst->api.usable) {
    return MF_BACKEND_UNSUPPORTED;
  }
  int count = 0;
  int rc = inst->api.cu_device_get_count(&count);
  if (rc != kCudaSuccess) {
    return map_cuda_error(rc);
  }
  if (count <= 0 || device_index >= static_cast<std::uint32_t>(count)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  mf_backend_context_v1 ctx_id = 0U;
  for (const auto& [cid, crec] : inst->contexts) {
    if (crec.device_index == device_index) {
      ctx_id = cid;
      break;
    }
  }
  if (ctx_id == 0U) {
    int cu_dev = 0;
    rc = inst->api.cu_device_get(&cu_dev, static_cast<int>(device_index));
    if (rc != kCudaSuccess) {
      return map_cuda_error(rc);
    }
    void* cu_ctx = nullptr;
    rc = create_driver_context(inst->api, &cu_ctx, cu_dev);
    if (rc != kCudaSuccess || cu_ctx == nullptr) {
      return rc != kCudaSuccess ? map_cuda_error(rc) : MF_BACKEND_INTERNAL_ERROR;
    }
    ctx_id = inst->next_handle++;
    inst->contexts.emplace(ctx_id, ContextRecord{device_index, cu_ctx});
    inst->module_contexts[device_index] = ctx_id;
  }
  const auto bind = inst->bind_context_locked(ctx_id);
  if (bind != MF_BACKEND_SUCCESS) {
    return bind;
  }

  std::vector<std::uint8_t> image(artifact_bytes,
                                  artifact_bytes + static_cast<std::size_t>(artifact_size));
  if (image.back() != 0U) {
    image.push_back(0U);
  }
  void* cu_mod = nullptr;
  rc = inst->api.cu_module_load_data(&cu_mod, image.data());
  if (rc != kCudaSuccess || cu_mod == nullptr) {
    return rc != kCudaSuccess ? map_cuda_error(rc) : MF_BACKEND_COMPILATION_FAILED;
  }

  std::vector<void*> funcs;
  const auto entries = parse_ptx_entries(artifact_bytes, artifact_size);
  for (const auto& name : entries) {
    void* fn = nullptr;
    if (inst->api.cu_module_get_function(&fn, cu_mod, name.c_str()) == kCudaSuccess &&
        fn != nullptr) {
      funcs.push_back(fn);
    }
  }
  if (funcs.empty()) {
    void* fn = nullptr;
    if (inst->api.cu_module_get_function(&fn, cu_mod, "main") == kCudaSuccess && fn != nullptr) {
      funcs.push_back(fn);
    }
  }
  if (funcs.empty()) {
    (void)inst->api.cu_module_unload(cu_mod);
    return MF_BACKEND_COMPILATION_FAILED;
  }

  const mf_backend_module_v1 id = inst->next_handle++;
  inst->modules.emplace(id, ModuleRecord{device_index, ctx_id, cu_mod, std::move(funcs)});
  *out_module = id;
  return MF_BACKEND_SUCCESS;
}

void mf_gpu_passthrough_unload_module(mf_backend_instance_v1 instance,
                                      mf_backend_module_v1 module) {
  auto inst = lookup_instance(instance);
  if (!inst || module == 0U) {
    return;
  }
  std::lock_guard lock(inst->mutex);
  auto it = inst->modules.find(module);
  if (it == inst->modules.end()) {
    return;
  }
  if (inst->api.usable && it->second.cu_module != nullptr) {
    (void)inst->bind_context_locked(it->second.context_id);
    (void)inst->api.cu_module_unload(it->second.cu_module);
  }
  inst->modules.erase(it);
}

mf_backend_status_v1
mf_gpu_passthrough_submit(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                          const mf_backend_launch_v1* launch,
                          mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || launch == nullptr || launch->struct_size < sizeof(mf_backend_launch_v1) ||
      launch->module == 0U || launch->grid[0] == 0U || launch->grid[1] == 0U ||
      launch->grid[2] == 0U || launch->block[0] == 0U || launch->block[1] == 0U ||
      launch->block[2] == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  if (!inst->api.usable) {
    return MF_BACKEND_UNSUPPORTED;
  }
  auto q_it = inst->queues.find(queue);
  auto m_it = inst->modules.find(launch->module);
  if (q_it == inst->queues.end() || m_it == inst->modules.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (launch->kernel_id >= m_it->second.functions.size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  void* cu_event = nullptr;
  if (completion_event != 0U) {
    auto ev_it = inst->events.find(completion_event);
    if (ev_it == inst->events.end() || ev_it->second.context_id != q_it->second.context_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    cu_event = ev_it->second.cu_event;
  }
  const auto bind = inst->bind_context_locked(q_it->second.context_id);
  if (bind != MF_BACKEND_SUCCESS) {
    return bind;
  }

  std::vector<std::uint64_t> translated_values;
  std::vector<void*> params;
  if (launch->argument_size > 0ULL) {
    if (launch->argument_bytes == nullptr || (launch->argument_size % kPackedArgRecordSize) != 0U) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    const std::size_t count = static_cast<std::size_t>(launch->argument_size / kPackedArgRecordSize);
    translated_values.resize(count);
    params.resize(count);
    for (std::size_t i = 0U; i < count; ++i) {
      const std::uint8_t* rec = launch->argument_bytes + i * kPackedArgRecordSize;
      std::uint32_t kind = 0U;
      std::uint64_t raw_val = 0ULL;
      std::memcpy(&kind, rec, sizeof(kind));
      std::memcpy(&raw_val, rec + kPackedArgValueOffset, sizeof(raw_val));
      if (kind == kPackedArgKindBuffer) {
        auto mem_it = inst->memories.find(raw_val);
        if (mem_it == inst->memories.end()) {
          return MF_BACKEND_INVALID_ARGUMENT;
        }
        translated_values[i] = static_cast<std::uint64_t>(mem_it->second.device_ptr);
        params[i] = &translated_values[i];
      } else {
        translated_values[i] = raw_val;
        params[i] = &translated_values[i];
      }
    }
  }

  void* cu_fn = m_it->second.functions[static_cast<std::size_t>(launch->kernel_id)];
  int rc = inst->api.cu_launch_kernel(
      cu_fn, launch->grid[0], launch->grid[1], launch->grid[2], launch->block[0], launch->block[1],
      launch->block[2], launch->dynamic_shared_bytes, q_it->second.cu_stream,
      params.empty() ? nullptr : params.data(), nullptr);
  if (rc != kCudaSuccess) {
    return map_cuda_error(rc);
  }
  if (cu_event != nullptr) {
    rc = inst->api.cu_event_record(cu_event, q_it->second.cu_stream);
    if (rc != kCudaSuccess) {
      return map_cuda_error(rc);
    }
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1
mf_gpu_passthrough_copy(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                        const mf_backend_copy_v1* copy, mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || copy == nullptr || copy->struct_size < sizeof(mf_backend_copy_v1) ||
      copy->byte_count == 0ULL || copy->destination == 0U || copy->source == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  if (!inst->api.usable) {
    return MF_BACKEND_UNSUPPORTED;
  }
  auto q_it = inst->queues.find(queue);
  if (q_it == inst->queues.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  void* cu_event = nullptr;
  if (completion_event != 0U) {
    auto ev_it = inst->events.find(completion_event);
    if (ev_it == inst->events.end() || ev_it->second.context_id != q_it->second.context_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    cu_event = ev_it->second.cu_event;
  }
  const auto bind = inst->bind_context_locked(q_it->second.context_id);
  if (bind != MF_BACKEND_SUCCESS) {
    return bind;
  }

  const std::uint32_t known_copy_flags =
      MF_BACKEND_COPY_FLAG_HOST_SOURCE | MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  if ((copy->flags & ~known_copy_flags) != 0U || copy->flags == known_copy_flags) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const bool explicit_host_src = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_SOURCE) != 0U;
  const bool explicit_host_dst = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_DESTINATION) != 0U;

  auto dst_it = explicit_host_dst ? inst->memories.end() : inst->memories.find(copy->destination);
  auto src_it = explicit_host_src ? inst->memories.end() : inst->memories.find(copy->source);
  const bool dst_is_dev = dst_it != inst->memories.end();
  const bool src_is_dev = src_it != inst->memories.end();
  if (!dst_is_dev && !src_is_dev) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (dst_is_dev && (copy->destination_offset > dst_it->second.byte_count ||
                     copy->byte_count > dst_it->second.byte_count - copy->destination_offset)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (src_is_dev && (copy->source_offset > src_it->second.byte_count ||
                     copy->byte_count > src_it->second.byte_count - copy->source_offset)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  const auto bytes = static_cast<std::size_t>(copy->byte_count);
  int rc = kCudaSuccess;
  if (dst_is_dev && src_is_dev) {
    const unsigned long long dptr = dst_it->second.device_ptr + copy->destination_offset;
    const unsigned long long sptr = src_it->second.device_ptr + copy->source_offset;
    rc = inst->api.cu_memcpy_d_to_d_async != nullptr
             ? inst->api.cu_memcpy_d_to_d_async(dptr, sptr, bytes, q_it->second.cu_stream)
             : inst->api.cu_memcpy_d_to_d(dptr, sptr, bytes);
  } else if (dst_is_dev) {
    const unsigned long long dptr = dst_it->second.device_ptr + copy->destination_offset;
    const auto* hsrc = reinterpret_cast<const std::uint8_t*>(
                           static_cast<std::uintptr_t>(copy->source)) +
                       copy->source_offset;
    rc = inst->api.cu_memcpy_h_to_d_async != nullptr
             ? inst->api.cu_memcpy_h_to_d_async(dptr, hsrc, bytes, q_it->second.cu_stream)
             : inst->api.cu_memcpy_h_to_d(dptr, hsrc, bytes);
  } else {
    auto* hdst = reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(copy->destination)) +
                 copy->destination_offset;
    const unsigned long long sptr = src_it->second.device_ptr + copy->source_offset;
    rc = inst->api.cu_memcpy_d_to_h_async != nullptr
             ? inst->api.cu_memcpy_d_to_h_async(hdst, sptr, bytes, q_it->second.cu_stream)
             : inst->api.cu_memcpy_d_to_h(hdst, sptr, bytes);
  }
  if (rc != kCudaSuccess) {
    return map_cuda_error(rc);
  }
  if (cu_event != nullptr) {
    rc = inst->api.cu_event_record(cu_event, q_it->second.cu_stream);
    if (rc != kCudaSuccess) {
      return map_cuda_error(rc);
    }
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 mf_gpu_passthrough_create_event(mf_backend_instance_v1 instance,
                                                     mf_backend_context_v1 context,
                                                     mf_backend_event_v1* out_event) {
  auto inst = lookup_instance(instance);
  if (!inst || out_event == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  if (!inst->api.usable) {
    return MF_BACKEND_UNSUPPORTED;
  }
  const auto bind = inst->bind_context_locked(context);
  if (bind != MF_BACKEND_SUCCESS) {
    return bind;
  }
  void* cu_event = nullptr;
  const int rc = inst->api.cu_event_create(&cu_event, kCuEventDisableTiming);
  if (rc != kCudaSuccess || cu_event == nullptr) {
    return rc != kCudaSuccess ? map_cuda_error(rc) : MF_BACKEND_INTERNAL_ERROR;
  }
  const mf_backend_event_v1 id = inst->next_handle++;
  inst->events.emplace(id, EventRecord{context, cu_event});
  *out_event = id;
  return MF_BACKEND_SUCCESS;
}

void mf_gpu_passthrough_destroy_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event) {
  auto inst = lookup_instance(instance);
  if (!inst || event == 0U) {
    return;
  }
  std::lock_guard lock(inst->mutex);
  auto it = inst->events.find(event);
  if (it == inst->events.end()) {
    return;
  }
  if (inst->api.usable && it->second.cu_event != nullptr) {
    (void)inst->bind_context_locked(it->second.context_id);
    (void)inst->api.cu_event_destroy(it->second.cu_event);
  }
  inst->events.erase(it);
}

mf_backend_status_v1 mf_gpu_passthrough_query_event(mf_backend_instance_v1 instance,
                                                    mf_backend_event_v1 event,
                                                    std::uint32_t* out_complete) {
  auto inst = lookup_instance(instance);
  if (!inst || out_complete == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  if (!inst->api.usable) {
    return MF_BACKEND_UNSUPPORTED;
  }
  auto it = inst->events.find(event);
  if (it == inst->events.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto bind = inst->bind_context_locked(it->second.context_id);
  if (bind != MF_BACKEND_SUCCESS) {
    return bind;
  }
  const int rc = inst->api.cu_event_query(it->second.cu_event);
  if (rc == kCudaSuccess) {
    *out_complete = 1U;
    return MF_BACKEND_SUCCESS;
  }
  if (rc == kCudaErrorNotReady) {
    *out_complete = 0U;
    return MF_BACKEND_SUCCESS;
  }
  return map_cuda_error(rc);
}

mf_backend_status_v1 mf_gpu_passthrough_wait_event(mf_backend_instance_v1 instance,
                                                   mf_backend_event_v1 event,
                                                   std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  if (!inst->api.usable) {
    return MF_BACKEND_UNSUPPORTED;
  }
  auto it = inst->events.find(event);
  if (it == inst->events.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto bind = inst->bind_context_locked(it->second.context_id);
  if (bind != MF_BACKEND_SUCCESS) {
    return bind;
  }
  if (timeout_ns == 0ULL) {
    return map_cuda_error(inst->api.cu_event_synchronize(it->second.cu_event));
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeout_ns);
  for (;;) {
    const int rc = inst->api.cu_event_query(it->second.cu_event);
    if (rc == kCudaSuccess) {
      return MF_BACKEND_SUCCESS;
    }
    if (rc != kCudaErrorNotReady) {
      return map_cuda_error(rc);
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      return MF_BACKEND_TIMEOUT;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

mf_backend_status_v1 mf_gpu_passthrough_synchronize_queue(mf_backend_instance_v1 instance,
                                                          mf_backend_queue_v1 queue,
                                                          std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  if (!inst->api.usable) {
    return MF_BACKEND_UNSUPPORTED;
  }
  auto it = inst->queues.find(queue);
  if (it == inst->queues.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto bind = inst->bind_context_locked(it->second.context_id);
  if (bind != MF_BACKEND_SUCCESS) {
    return bind;
  }
  if (timeout_ns == 0ULL || inst->api.cu_stream_query == nullptr) {
    return map_cuda_error(inst->api.cu_stream_synchronize(it->second.cu_stream));
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeout_ns);
  for (;;) {
    const int rc = inst->api.cu_stream_query(it->second.cu_stream);
    if (rc == kCudaSuccess) {
      return MF_BACKEND_SUCCESS;
    }
    if (rc != kCudaErrorNotReady) {
      return map_cuda_error(rc);
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      return MF_BACKEND_TIMEOUT;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

mf_backend_status_v1
mf_gpu_passthrough_unsupported_compile(mf_backend_instance_v1 instance,
                                       const mf_backend_compile_request_v1* request,
                                       std::uint8_t* artifact_bytes,
                                       std::uint64_t* inout_artifact_size) {
  (void)instance;
  (void)request;
  (void)artifact_bytes;
  (void)inout_artifact_size;
  return MF_BACKEND_UNSUPPORTED;
}

mf_backend_status_v1
mf_gpu_passthrough_unsupported_metrics(mf_backend_instance_v1 instance, std::uint32_t device_index,
                                       mf_backend_metrics_v1* metrics) {
  (void)instance;
  (void)device_index;
  (void)metrics;
  return MF_BACKEND_UNSUPPORTED;
}

mf_backend_status_v1
mf_gpu_passthrough_unsupported_policy(mf_backend_instance_v1 instance, std::uint32_t device_index,
                                      const mf_backend_policy_v1* policy) {
  (void)instance;
  (void)device_index;
  (void)policy;
  return MF_BACKEND_UNSUPPORTED;
}

mf_backend_status_v1 mf_gpu_passthrough_unsupported_cancel(mf_backend_instance_v1 instance,
                                                           mf_backend_queue_v1 queue) {
  (void)instance;
  (void)queue;
  return MF_BACKEND_UNSUPPORTED;
}

const mf_backend_api_v1* mf_backend_get_api_v1(void) {
  static const mf_backend_descriptor_ext_v1 descriptor = [] {
    mf_backend_descriptor_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_DESCRIPTOR_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_descriptor_ext_v1));
    ext.header.next = nullptr;
    ext.backend_class = MF_BACKEND_CLASS_NATIVE_HARDWARE;
    ext.argument_format = MF_BACKEND_ARG_FORMAT_PACKED_48B;
    ext.artifact_formats = MF_BACKEND_ARTIFACT_PTX;
    ext.device_kind = MF_BACKEND_DEVICE_KIND_GPU;
    ext.target_arch = MF_BACKEND_ARCH_NVIDIA_CUDA;
    constexpr char kId[] = "nvidia-cuda";
    std::memcpy(ext.backend_id, kId, sizeof(kId) - 1U);
    return ext;
  }();
  static const mf_backend_api_v1 api = [] {
    mf_backend_api_v1 table = {};
    table.header.abi_version = MF_BACKEND_ABI_VERSION_1;
    table.header.struct_size = sizeof(mf_backend_api_v1);
    table.header.capabilities = kCapabilities;
    table.header.extensions = &descriptor;
    table.create_instance = &mf_gpu_passthrough_create_instance;
    table.destroy_instance = &mf_gpu_passthrough_destroy_instance;
    table.enumerate_devices = &mf_gpu_passthrough_enumerate_devices;
    table.compile = &mf_gpu_passthrough_unsupported_compile;
    table.load_module = &mf_gpu_passthrough_load_module;
    table.unload_module = &mf_gpu_passthrough_unload_module;
    table.create_context = &mf_gpu_passthrough_create_context;
    table.destroy_context = &mf_gpu_passthrough_destroy_context;
    table.create_queue = &mf_gpu_passthrough_create_queue;
    table.destroy_queue = &mf_gpu_passthrough_destroy_queue;
    table.allocate_memory = &mf_gpu_passthrough_allocate_memory;
    table.free_memory = &mf_gpu_passthrough_free_memory;
    table.submit = &mf_gpu_passthrough_submit;
    table.copy = &mf_gpu_passthrough_copy;
    table.create_event = &mf_gpu_passthrough_create_event;
    table.destroy_event = &mf_gpu_passthrough_destroy_event;
    table.query_event = &mf_gpu_passthrough_query_event;
    table.wait_event = &mf_gpu_passthrough_wait_event;
    table.synchronize_queue = &mf_gpu_passthrough_synchronize_queue;
    table.cancel_queue = &mf_gpu_passthrough_unsupported_cancel;
    table.read_metrics = &mf_gpu_passthrough_unsupported_metrics;
    table.set_policy = &mf_gpu_passthrough_unsupported_policy;
    return table;
  }();
  return &api;
}

} // extern "C"
