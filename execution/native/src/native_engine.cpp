/* Zero-link native execution backend plugin (execution/native).
 * Depends ONLY on contracts/ (MetaFlux::BackendPluginApi) and dlopen.
 * Dynamically loads one or more Layer 2 hardware platform plugins from
 * METAFLUX_NATIVE_PLATFORMS=/path/a.so:/path/b.so, aggregates their devices,
 * translates arguments to each driver's declared argument_format, and enforces
 * strict reverse-dependency teardown before dlclose. */
#include "metaflux/backend/api.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr std::uint64_t kCapabilities =
    MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS;
constexpr std::uint64_t kRequiredDriverCaps = MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY;
constexpr std::size_t kPackedArgRecordSize = 48U;
constexpr std::size_t kPackedArgSubkindOffset = 4U;
constexpr std::size_t kPackedArgSizeOffset = 8U;
constexpr std::size_t kPackedArgValueOffset = 24U;
constexpr std::uint32_t kPackedArgKindBuffer = 1U;

// Mirror of the canonical CPU C ABI argument block layout (stable v1 wire format).
constexpr std::uint32_t kCpuArgBlockMagicV1 = UINT32_C(0x3141424d);
constexpr std::uint32_t kCpuArgBlockVersionV1 = UINT32_C(1);
constexpr std::uint32_t kCpuArgKindBufferV1 = UINT32_C(1);
constexpr std::uint32_t kCpuArgKindU32V1 = UINT32_C(2);
constexpr std::uint32_t kCpuArgKindF32V1 = UINT32_C(3);
constexpr std::uint32_t kCpuArgKindF64V1 = UINT32_C(4);
constexpr std::uint32_t kCpuArgBufferReadV1 = UINT32_C(1);
constexpr std::uint32_t kCpuArgBufferWriteV1 = UINT32_C(2);

struct CpuArgBlockHeader {
  std::uint32_t magic;
  std::uint32_t version;
  std::uint32_t header_size;
  std::uint32_t entry_size;
  std::uint32_t entry_count;
  std::uint32_t reserved_word;
  std::uint64_t total_size;
  std::uint64_t reserved[2];
};

struct CpuArgEntry {
  std::uint32_t kind;
  std::uint32_t flags;
  std::uint64_t memory;
  std::uint64_t offset;
  std::uint64_t byte_count;
  std::uint64_t value;
};

struct LoadedDriver {
  void* dl_handle = nullptr;
  const mf_backend_api_v1* api = nullptr;
  mf_backend_instance_v1 instance = 0U;
  std::uint32_t argument_format = MF_BACKEND_ARG_FORMAT_PACKED_48B;
  std::uint64_t artifact_formats = 0U;
  bool has_events = false;
  std::string backend_id;
};

struct DeviceRoute {
  std::size_t driver_index = 0U;
  std::uint32_t local_device_index = 0U;
  mf_backend_device_info_v1 info{};
};

struct ContextRecord {
  std::size_t driver_index = 0U;
  std::uint32_t global_device_index = 0U;
  mf_backend_context_v1 drv_context = 0U;
};

struct QueueRecord {
  std::size_t driver_index = 0U;
  mf_backend_context_v1 native_context = 0U;
  mf_backend_queue_v1 drv_queue = 0U;
};

struct MemoryRecord {
  std::size_t driver_index = 0U;
  mf_backend_context_v1 native_context = 0U;
  mf_backend_memory_v1 drv_memory = 0U;
  std::uint64_t byte_count = 0U;
};

struct EventRecord {
  std::size_t driver_index = 0U;
  mf_backend_context_v1 native_context = 0U;
  mf_backend_event_v1 drv_event = 0U; // 0 when emulated for synchronous drivers without CAP_EVENTS
};

struct ModuleRecord {
  std::size_t driver_index = 0U;
  std::uint32_t global_device_index = 0U;
  mf_backend_module_v1 drv_module = 0U;
};

struct NativeInstance {
  std::mutex mutex;
  mf_backend_host_api_v1 host_api{};
  std::vector<LoadedDriver> drivers;
  std::vector<DeviceRoute> devices;
  std::uint64_t next_handle = 1U;
  std::unordered_map<mf_backend_context_v1, ContextRecord> contexts;
  std::unordered_map<mf_backend_queue_v1, QueueRecord> queues;
  std::unordered_map<mf_backend_memory_v1, MemoryRecord> memories;
  std::unordered_map<mf_backend_event_v1, EventRecord> events;
  std::unordered_map<mf_backend_module_v1, ModuleRecord> modules;

  ~NativeInstance() {
    std::lock_guard lock(mutex);
    for (const auto& [id, ev] : events) {
      if (ev.drv_event != 0U && ev.driver_index < drivers.size()) {
        const auto& drv = drivers[ev.driver_index];
        if (drv.api && drv.api->destroy_event)
          drv.api->destroy_event(drv.instance, ev.drv_event);
      }
    }
    events.clear();
    for (const auto& [id, q] : queues) {
      if (q.driver_index < drivers.size()) {
        const auto& drv = drivers[q.driver_index];
        if (drv.api && drv.api->destroy_queue)
          drv.api->destroy_queue(drv.instance, q.drv_queue);
      }
    }
    queues.clear();
    for (const auto& [id, mod] : modules) {
      if (mod.driver_index < drivers.size()) {
        const auto& drv = drivers[mod.driver_index];
        if (drv.api && drv.api->unload_module)
          drv.api->unload_module(drv.instance, mod.drv_module);
      }
    }
    modules.clear();
    for (const auto& [id, mem] : memories) {
      if (mem.driver_index < drivers.size()) {
        const auto& drv = drivers[mem.driver_index];
        if (drv.api && drv.api->free_memory)
          drv.api->free_memory(drv.instance, mem.drv_memory);
      }
    }
    memories.clear();
    for (const auto& [id, ctx] : contexts) {
      if (ctx.driver_index < drivers.size()) {
        const auto& drv = drivers[ctx.driver_index];
        if (drv.api && drv.api->destroy_context)
          drv.api->destroy_context(drv.instance, ctx.drv_context);
      }
    }
    contexts.clear();
    for (auto& drv : drivers) {
      if (drv.instance != 0U && drv.api && drv.api->destroy_instance)
        drv.api->destroy_instance(drv.instance);
      drv.instance = 0U;
      if (drv.dl_handle != nullptr) {
        dlclose(drv.dl_handle);
        drv.dl_handle = nullptr;
      }
    }
    drivers.clear();
    devices.clear();
  }
};

std::mutex g_registry_mutex;
std::uint64_t g_next_instance_id = 1U;
std::unordered_map<mf_backend_instance_v1, std::shared_ptr<NativeInstance>> g_instances;

std::shared_ptr<NativeInstance> lookup_instance(mf_backend_instance_v1 id) {
  std::lock_guard lock(g_registry_mutex);
  const auto it = g_instances.find(id);
  return it != g_instances.end() ? it->second : nullptr;
}

bool validate_driver_api(const mf_backend_api_v1* api) noexcept {
  if (mf_backend_api_validate_v1(api, sizeof(mf_backend_api_v1), kRequiredDriverCaps) !=
      MF_BACKEND_SUCCESS) {
    return false;
  }
  return api->create_instance != nullptr && api->destroy_instance != nullptr &&
         api->enumerate_devices != nullptr && api->create_context != nullptr &&
         api->destroy_context != nullptr && api->create_queue != nullptr &&
         api->destroy_queue != nullptr && api->allocate_memory != nullptr &&
         api->free_memory != nullptr && api->load_module != nullptr &&
         api->unload_module != nullptr && api->submit != nullptr && api->copy != nullptr &&
         api->synchronize_queue != nullptr;
}

void try_load_driver(NativeInstance& inst, const std::string& path) {
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr)
    return;
  auto entry = reinterpret_cast<mf_backend_get_api_v1_fn>(dlsym(handle, "mf_backend_get_api_v1"));
  if (entry == nullptr) {
    dlclose(handle);
    return;
  }
  const mf_backend_api_v1* api = entry();
  if (!validate_driver_api(api)) {
    dlclose(handle);
    return;
  }
  mf_backend_instance_v1 drv_inst = 0U;
  if (api->create_instance(&inst.host_api, &drv_inst) != MF_BACKEND_SUCCESS || drv_inst == 0U) {
    dlclose(handle);
    return;
  }

  std::uint32_t count = 0U;
  if (api->enumerate_devices(drv_inst, &count, nullptr) != MF_BACKEND_SUCCESS || count == 0U) {
    api->destroy_instance(drv_inst);
    dlclose(handle);
    return;
  }
  std::vector<mf_backend_device_info_v1> infos(count);
  for (auto& info : infos) {
    info.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_device_info_v1));
  }
  if (api->enumerate_devices(drv_inst, &count, infos.data()) != MF_BACKEND_SUCCESS || count == 0U) {
    api->destroy_instance(drv_inst);
    dlclose(handle);
    return;
  }

  LoadedDriver drv;
  drv.dl_handle = handle;
  drv.api = api;
  drv.instance = drv_inst;
  drv.has_events = (api->header.capabilities & MF_BACKEND_CAP_EVENTS) != 0U &&
                   api->create_event != nullptr && api->destroy_event != nullptr &&
                   api->query_event != nullptr && api->wait_event != nullptr;
  if (const auto* desc = mf_backend_find_descriptor_v1(api)) {
    drv.argument_format = desc->argument_format;
    drv.artifact_formats = desc->artifact_formats;
    const std::size_t n = ::strnlen(reinterpret_cast<const char*>(desc->backend_id),
                                    sizeof(desc->backend_id));
    drv.backend_id.assign(reinterpret_cast<const char*>(desc->backend_id), n);
  }
  const std::size_t drv_idx = inst.drivers.size();
  inst.drivers.push_back(std::move(drv));
  for (std::uint32_t i = 0U; i < count; ++i) {
    DeviceRoute route;
    route.driver_index = drv_idx;
    route.local_device_index = infos[i].backend_device_index;
    route.info = infos[i];
    route.info.backend_device_index = static_cast<std::uint32_t>(inst.devices.size());
    route.info.capability_bits |= kCapabilities;
    inst.devices.push_back(route);
  }
}

extern "C" {

mf_backend_status_v1 native_create_instance(const mf_backend_host_api_v1* host_api,
                                            mf_backend_instance_v1* out_instance) {
  if (host_api == nullptr || out_instance == nullptr ||
      host_api->abi_version != MF_BACKEND_ABI_VERSION_1 ||
      host_api->struct_size < sizeof(mf_backend_host_api_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_instance = 0U;
  try {
    auto inst = std::make_shared<NativeInstance>();
    inst->host_api = *host_api;
    const char* env = std::getenv("METAFLUX_NATIVE_PLATFORMS");
    if (env != nullptr && env[0] != '\0') {
      const std::string raw(env);
      std::size_t start = 0U;
      while (start <= raw.size()) {
        const std::size_t sep = raw.find(':', start);
        const std::size_t len = (sep == std::string::npos) ? (raw.size() - start) : (sep - start);
        if (len > 0U)
          try_load_driver(*inst, raw.substr(start, len));
        if (sep == std::string::npos)
          break;
        start = sep + 1U;
      }
    }
    std::lock_guard lock(g_registry_mutex);
    const mf_backend_instance_v1 id = g_next_instance_id++;
    g_instances.emplace(id, std::move(inst));
    *out_instance = id;
    return MF_BACKEND_SUCCESS;
  } catch (...) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }
}

void native_destroy_instance(mf_backend_instance_v1 instance) {
  std::shared_ptr<NativeInstance> owned;
  {
    std::lock_guard lock(g_registry_mutex);
    const auto it = g_instances.find(instance);
    if (it == g_instances.end())
      return;
    owned = std::move(it->second);
    g_instances.erase(it);
  }
}

mf_backend_status_v1 native_enumerate_devices(mf_backend_instance_v1 instance,
                                              std::uint32_t* inout_count,
                                              mf_backend_device_info_v1* devices) {
  auto inst = lookup_instance(instance);
  if (!inst || inout_count == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::lock_guard lock(inst->mutex);
  const auto total = static_cast<std::uint32_t>(inst->devices.size());
  if (devices == nullptr) {
    *inout_count = total;
    return MF_BACKEND_SUCCESS;
  }
  const std::uint32_t to_write = std::min(total, *inout_count);
  for (std::uint32_t i = 0U; i < to_write; ++i) {
    devices[i] = inst->devices[i].info;
    devices[i].struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_device_info_v1));
  }
  *inout_count = to_write;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_create_context(mf_backend_instance_v1 instance,
                                           std::uint32_t device_index,
                                           mf_backend_context_v1* out_context) {
  auto inst = lookup_instance(instance);
  if (!inst || out_context == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_context = 0U;
  std::lock_guard lock(inst->mutex);
  if (inst->devices.empty())
    return MF_BACKEND_UNSUPPORTED;
  if (device_index >= inst->devices.size())
    return MF_BACKEND_INVALID_ARGUMENT;

  const auto& route = inst->devices[device_index];
  const auto& drv = inst->drivers[route.driver_index];
  mf_backend_context_v1 drv_ctx = 0U;
  const auto st = drv.api->create_context(drv.instance, route.local_device_index, &drv_ctx);
  if (st != MF_BACKEND_SUCCESS || drv_ctx == 0U)
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_INTERNAL_ERROR;

  const mf_backend_context_v1 id = inst->next_handle++;
  inst->contexts.emplace(id, ContextRecord{route.driver_index, device_index, drv_ctx});
  *out_context = id;
  return MF_BACKEND_SUCCESS;
}

void native_destroy_context(mf_backend_instance_v1 instance, mf_backend_context_v1 context) {
  auto inst = lookup_instance(instance);
  if (!inst || context == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  const auto it = inst->contexts.find(context);
  if (it == inst->contexts.end())
    return;
  const auto& drv = inst->drivers[it->second.driver_index];
  for (auto e = inst->events.begin(); e != inst->events.end();) {
    if (e->second.native_context == context) {
      if (e->second.drv_event != 0U && drv.api->destroy_event)
        drv.api->destroy_event(drv.instance, e->second.drv_event);
      e = inst->events.erase(e);
    } else {
      ++e;
    }
  }
  for (auto q = inst->queues.begin(); q != inst->queues.end();) {
    if (q->second.native_context == context) {
      drv.api->destroy_queue(drv.instance, q->second.drv_queue);
      q = inst->queues.erase(q);
    } else {
      ++q;
    }
  }
  for (auto m = inst->memories.begin(); m != inst->memories.end();) {
    if (m->second.native_context == context) {
      drv.api->free_memory(drv.instance, m->second.drv_memory);
      m = inst->memories.erase(m);
    } else {
      ++m;
    }
  }
  drv.api->destroy_context(drv.instance, it->second.drv_context);
  inst->contexts.erase(it);
}

mf_backend_status_v1 native_create_queue(mf_backend_instance_v1 instance,
                                         mf_backend_context_v1 context,
                                         mf_backend_queue_v1* out_queue) {
  auto inst = lookup_instance(instance);
  if (!inst || out_queue == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_queue = 0U;
  std::lock_guard lock(inst->mutex);
  const auto c_it = inst->contexts.find(context);
  if (c_it == inst->contexts.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[c_it->second.driver_index];
  mf_backend_queue_v1 drv_q = 0U;
  const auto st = drv.api->create_queue(drv.instance, c_it->second.drv_context, &drv_q);
  if (st != MF_BACKEND_SUCCESS || drv_q == 0U)
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_INTERNAL_ERROR;
  const mf_backend_queue_v1 id = inst->next_handle++;
  inst->queues.emplace(id, QueueRecord{c_it->second.driver_index, context, drv_q});
  *out_queue = id;
  return MF_BACKEND_SUCCESS;
}

void native_destroy_queue(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  const auto it = inst->queues.find(queue);
  if (it == inst->queues.end())
    return;
  const auto& drv = inst->drivers[it->second.driver_index];
  drv.api->destroy_queue(drv.instance, it->second.drv_queue);
  inst->queues.erase(it);
}

mf_backend_status_v1 native_allocate_memory(mf_backend_instance_v1 instance,
                                            mf_backend_context_v1 context,
                                            std::uint64_t byte_count, std::uint64_t alignment,
                                            mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_memory = 0U;
  std::lock_guard lock(inst->mutex);
  const auto c_it = inst->contexts.find(context);
  if (c_it == inst->contexts.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[c_it->second.driver_index];
  mf_backend_memory_v1 drv_mem = 0U;
  const auto st =
      drv.api->allocate_memory(drv.instance, c_it->second.drv_context, byte_count, alignment, &drv_mem);
  if (st != MF_BACKEND_SUCCESS || drv_mem == 0U)
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_OUT_OF_MEMORY;
  const mf_backend_memory_v1 id = inst->next_handle++;
  inst->memories.emplace(id, MemoryRecord{c_it->second.driver_index, context, drv_mem, byte_count});
  *out_memory = id;
  return MF_BACKEND_SUCCESS;
}

void native_free_memory(mf_backend_instance_v1 instance, mf_backend_memory_v1 memory) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  const auto it = inst->memories.find(memory);
  if (it == inst->memories.end())
    return;
  const auto& drv = inst->drivers[it->second.driver_index];
  drv.api->free_memory(drv.instance, it->second.drv_memory);
  inst->memories.erase(it);
}

mf_backend_status_v1 native_load_module(mf_backend_instance_v1 instance, std::uint32_t device_index,
                                        const std::uint8_t* artifact_bytes,
                                        std::uint64_t artifact_size,
                                        mf_backend_module_v1* out_module) {
  auto inst = lookup_instance(instance);
  if (!inst || out_module == nullptr || artifact_bytes == nullptr || artifact_size == 0ULL)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_module = 0U;
  std::lock_guard lock(inst->mutex);
  if (inst->devices.empty())
    return MF_BACKEND_UNSUPPORTED;
  if (device_index >= inst->devices.size())
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& route = inst->devices[device_index];
  const auto& drv = inst->drivers[route.driver_index];
  mf_backend_module_v1 drv_mod = 0U;
  const auto st = drv.api->load_module(drv.instance, route.local_device_index, artifact_bytes,
                                       artifact_size, &drv_mod);
  if (st != MF_BACKEND_SUCCESS || drv_mod == 0U)
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_COMPILATION_FAILED;
  const mf_backend_module_v1 id = inst->next_handle++;
  inst->modules.emplace(id, ModuleRecord{route.driver_index, device_index, drv_mod});
  *out_module = id;
  return MF_BACKEND_SUCCESS;
}

void native_unload_module(mf_backend_instance_v1 instance, mf_backend_module_v1 module) {
  auto inst = lookup_instance(instance);
  if (!inst || module == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  const auto it = inst->modules.find(module);
  if (it == inst->modules.end())
    return;
  const auto& drv = inst->drivers[it->second.driver_index];
  drv.api->unload_module(drv.instance, it->second.drv_module);
  inst->modules.erase(it);
}

mf_backend_status_v1 native_copy(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                 const mf_backend_copy_v1* copy,
                                 mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || copy == nullptr || copy->struct_size < sizeof(mf_backend_copy_v1))
    return MF_BACKEND_INVALID_ARGUMENT;
  std::lock_guard lock(inst->mutex);
  const auto q_it = inst->queues.find(queue);
  if (q_it == inst->queues.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  const std::size_t drv_idx = q_it->second.driver_index;
  const auto& drv = inst->drivers[drv_idx];

  mf_backend_event_v1 drv_ev = 0U;
  if (completion_event != 0U) {
    const auto e_it = inst->events.find(completion_event);
    if (e_it == inst->events.end() || e_it->second.driver_index != drv_idx)
      return MF_BACKEND_INVALID_ARGUMENT;
    drv_ev = drv.has_events ? e_it->second.drv_event : 0U;
  }

  mf_backend_copy_v1 fwd = *copy;
  const bool host_src = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_SOURCE) != 0U;
  const bool host_dst = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_DESTINATION) != 0U;
  if (!host_dst) {
    const auto dst_it = inst->memories.find(copy->destination);
    if (dst_it == inst->memories.end() || dst_it->second.driver_index != drv_idx)
      return MF_BACKEND_INVALID_ARGUMENT;
    fwd.destination = dst_it->second.drv_memory;
  }
  if (!host_src) {
    const auto src_it = inst->memories.find(copy->source);
    if (src_it == inst->memories.end() || src_it->second.driver_index != drv_idx)
      return MF_BACKEND_INVALID_ARGUMENT;
    fwd.source = src_it->second.drv_memory;
  }
  return drv.api->copy(drv.instance, q_it->second.drv_queue, &fwd, drv_ev);
}

mf_backend_status_v1 native_submit(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                   const mf_backend_launch_v1* launch,
                                   mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || launch == nullptr || launch->struct_size < sizeof(mf_backend_launch_v1) ||
      launch->module == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (launch->argument_size > 0U &&
      (launch->argument_bytes == nullptr || (launch->argument_size % kPackedArgRecordSize) != 0U)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  const auto q_it = inst->queues.find(queue);
  const auto m_it = inst->modules.find(launch->module);
  if (q_it == inst->queues.end() || m_it == inst->modules.end() ||
      q_it->second.driver_index != m_it->second.driver_index) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::size_t drv_idx = q_it->second.driver_index;
  const auto& drv = inst->drivers[drv_idx];

  mf_backend_event_v1 drv_ev = 0U;
  if (completion_event != 0U) {
    const auto e_it = inst->events.find(completion_event);
    if (e_it == inst->events.end() || e_it->second.driver_index != drv_idx)
      return MF_BACKEND_INVALID_ARGUMENT;
    drv_ev = drv.has_events ? e_it->second.drv_event : 0U;
  }

  const std::size_t arg_count = static_cast<std::size_t>(launch->argument_size / kPackedArgRecordSize);
  std::vector<std::uint8_t> translated;
  mf_backend_launch_v1 fwd = *launch;
  fwd.module = m_it->second.drv_module;

  if (drv.argument_format == MF_BACKEND_ARG_FORMAT_CPU_BLOCK_V1) {
    std::vector<CpuArgEntry> entries;
    entries.reserve(arg_count);
    for (std::size_t i = 0U; i < arg_count; ++i) {
      const std::uint8_t* rec = launch->argument_bytes + i * kPackedArgRecordSize;
      std::uint32_t kind = 0U, subkind = 0U, size_bytes = 0U;
      std::uint64_t val = 0U;
      std::memcpy(&kind, rec, sizeof(kind));
      std::memcpy(&subkind, rec + kPackedArgSubkindOffset, sizeof(subkind));
      std::memcpy(&size_bytes, rec + kPackedArgSizeOffset, sizeof(size_bytes));
      std::memcpy(&val, rec + kPackedArgValueOffset, sizeof(val));
      if (kind == kPackedArgKindBuffer) {
        const auto mem_it = inst->memories.find(val);
        if (mem_it == inst->memories.end() || mem_it->second.driver_index != drv_idx)
          return MF_BACKEND_INVALID_ARGUMENT;
        entries.push_back(CpuArgEntry{
            .kind = kCpuArgKindBufferV1,
            .flags = kCpuArgBufferReadV1 | kCpuArgBufferWriteV1,
            .memory = mem_it->second.drv_memory,
            .offset = 0U,
            .byte_count = mem_it->second.byte_count,
            .value = 0U,
        });
      } else {
        std::uint32_t cpu_kind = kCpuArgKindU32V1;
        if (subkind == 1U)
          cpu_kind = kCpuArgKindF32V1;
        else if (subkind == 2U || size_bytes == 8U)
          cpu_kind = kCpuArgKindF64V1;
        entries.push_back(CpuArgEntry{
            .kind = cpu_kind,
            .flags = 0U,
            .memory = 0U,
            .offset = 0U,
            .byte_count = 0U,
            .value = val,
        });
      }
    }
    const std::uint64_t total_size =
        sizeof(CpuArgBlockHeader) + static_cast<std::uint64_t>(entries.size()) * sizeof(CpuArgEntry);
    CpuArgBlockHeader hdr{};
    hdr.magic = kCpuArgBlockMagicV1;
    hdr.version = kCpuArgBlockVersionV1;
    hdr.header_size = static_cast<std::uint32_t>(sizeof(hdr));
    hdr.entry_size = static_cast<std::uint32_t>(sizeof(CpuArgEntry));
    hdr.entry_count = static_cast<std::uint32_t>(entries.size());
    hdr.total_size = total_size;
    translated.resize(static_cast<std::size_t>(total_size));
    std::memcpy(translated.data(), &hdr, sizeof(hdr));
    if (!entries.empty()) {
      std::memcpy(translated.data() + sizeof(hdr), entries.data(),
                  entries.size() * sizeof(CpuArgEntry));
    }
    fwd.kernel_id = 1U;
    fwd.argument_bytes = translated.data();
    fwd.argument_size = translated.size();
  } else {
    // Fast stack buffer for <= 16 packed 48B arguments (zero heap allocation on hot submit path).
    constexpr std::size_t kStackArgCapacity = 16U;
    alignas(8) std::array<std::uint8_t, kStackArgCapacity * kPackedArgRecordSize> stack_buf{};
    std::uint8_t* arg_dst = nullptr;
    if (arg_count > 0U) {
      if (arg_count <= kStackArgCapacity) {
        std::memcpy(stack_buf.data(), launch->argument_bytes,
                    static_cast<std::size_t>(launch->argument_size));
        arg_dst = stack_buf.data();
      } else {
        translated.assign(launch->argument_bytes,
                          launch->argument_bytes + static_cast<std::size_t>(launch->argument_size));
        arg_dst = translated.data();
      }
      for (std::size_t i = 0U; i < arg_count; ++i) {
        std::uint8_t* rec = arg_dst + i * kPackedArgRecordSize;
        std::uint32_t kind = 0U;
        std::uint64_t val = 0U;
        std::memcpy(&kind, rec, sizeof(kind));
        std::memcpy(&val, rec + kPackedArgValueOffset, sizeof(val));
        if (kind == kPackedArgKindBuffer) {
          const auto mem_it = inst->memories.find(val);
          if (mem_it == inst->memories.end() || mem_it->second.driver_index != drv_idx)
            return MF_BACKEND_INVALID_ARGUMENT;
          const std::uint64_t drv_mem = mem_it->second.drv_memory;
          std::memcpy(rec + kPackedArgValueOffset, &drv_mem, sizeof(drv_mem));
        }
      }
    }
    fwd.argument_bytes = arg_dst;
    fwd.argument_size = arg_count * kPackedArgRecordSize;
    return drv.api->submit(drv.instance, q_it->second.drv_queue, &fwd, drv_ev);
  }

  return drv.api->submit(drv.instance, q_it->second.drv_queue, &fwd, drv_ev);
}

mf_backend_status_v1 native_create_event(mf_backend_instance_v1 instance,
                                         mf_backend_context_v1 context,
                                         mf_backend_event_v1* out_event) {
  auto inst = lookup_instance(instance);
  if (!inst || out_event == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_event = 0U;
  std::lock_guard lock(inst->mutex);
  const auto c_it = inst->contexts.find(context);
  if (c_it == inst->contexts.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[c_it->second.driver_index];
  mf_backend_event_v1 drv_ev = 0U;
  if (drv.has_events) {
    const auto st = drv.api->create_event(drv.instance, c_it->second.drv_context, &drv_ev);
    if (st != MF_BACKEND_SUCCESS || drv_ev == 0U)
      return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_INTERNAL_ERROR;
  }
  const mf_backend_event_v1 id = inst->next_handle++;
  inst->events.emplace(id, EventRecord{c_it->second.driver_index, context, drv_ev});
  *out_event = id;
  return MF_BACKEND_SUCCESS;
}

void native_destroy_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event) {
  auto inst = lookup_instance(instance);
  if (!inst || event == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  const auto it = inst->events.find(event);
  if (it == inst->events.end())
    return;
  const auto& drv = inst->drivers[it->second.driver_index];
  if (it->second.drv_event != 0U && drv.api->destroy_event)
    drv.api->destroy_event(drv.instance, it->second.drv_event);
  inst->events.erase(it);
}

mf_backend_status_v1 native_query_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                        std::uint32_t* out_complete) {
  auto inst = lookup_instance(instance);
  if (!inst || out_complete == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::lock_guard lock(inst->mutex);
  const auto it = inst->events.find(event);
  if (it == inst->events.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  if (it->second.drv_event == 0U) {
    *out_complete = 1U;
    return MF_BACKEND_SUCCESS;
  }
  const auto& drv = inst->drivers[it->second.driver_index];
  return drv.api->query_event(drv.instance, it->second.drv_event, out_complete);
}

mf_backend_status_v1 native_wait_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                       std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::lock_guard lock(inst->mutex);
  const auto it = inst->events.find(event);
  if (it == inst->events.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  if (it->second.drv_event == 0U)
    return MF_BACKEND_SUCCESS;
  const auto& drv = inst->drivers[it->second.driver_index];
  return drv.api->wait_event(drv.instance, it->second.drv_event, timeout_ns);
}

mf_backend_status_v1 native_synchronize_queue(mf_backend_instance_v1 instance,
                                              mf_backend_queue_v1 queue,
                                              std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::lock_guard lock(inst->mutex);
  const auto it = inst->queues.find(queue);
  if (it == inst->queues.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[it->second.driver_index];
  return drv.api->synchronize_queue(drv.instance, it->second.drv_queue, timeout_ns);
}

const mf_backend_api_v1* mf_backend_get_api_v1(void) {
  static const mf_backend_descriptor_ext_v1 kDescriptor = [] {
    mf_backend_descriptor_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_DESCRIPTOR_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_descriptor_ext_v1));
    ext.header.next = nullptr;
    ext.backend_class = MF_BACKEND_CLASS_NATIVE_HARDWARE;
    ext.argument_format = MF_BACKEND_ARG_FORMAT_PACKED_48B;
    ext.artifact_formats = MF_BACKEND_ARTIFACT_AMD_HSACO | MF_BACKEND_ARTIFACT_KERNEL_IR |
                           MF_BACKEND_ARTIFACT_PTX | MF_BACKEND_ARTIFACT_SPIRV;
    ext.device_kind = MF_BACKEND_DEVICE_KIND_UNKNOWN;
    ext.target_arch = MF_BACKEND_ARCH_GENERIC;
    constexpr char kId[] = "exec-native";
    std::memcpy(ext.backend_id, kId, sizeof(kId) - 1U);
    return ext;
  }();
  static const mf_backend_api_v1 kApi = [] {
    mf_backend_api_v1 table = {};
    table.header.abi_version = MF_BACKEND_ABI_VERSION_1;
    table.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_api_v1));
    table.header.capabilities = kCapabilities;
    table.header.extensions = &kDescriptor;
    table.create_instance = &native_create_instance;
    table.destroy_instance = &native_destroy_instance;
    table.enumerate_devices = &native_enumerate_devices;
    table.load_module = &native_load_module;
    table.unload_module = &native_unload_module;
    table.create_context = &native_create_context;
    table.destroy_context = &native_destroy_context;
    table.create_queue = &native_create_queue;
    table.destroy_queue = &native_destroy_queue;
    table.allocate_memory = &native_allocate_memory;
    table.free_memory = &native_free_memory;
    table.submit = &native_submit;
    table.copy = &native_copy;
    table.create_event = &native_create_event;
    table.destroy_event = &native_destroy_event;
    table.query_event = &native_query_event;
    table.wait_event = &native_wait_event;
    table.synchronize_queue = &native_synchronize_queue;
    return table;
  }();
  return &kApi;
}

} // extern "C"

} // namespace
