/* Zero-link native execution backend plugin (execution/native).
 * Depends ONLY on contracts/ (MetaFlux::BackendPluginApi) and dlopen.
 * Dynamically loads one or more Layer 2 hardware platform plugins from
 * METAFLUX_NATIVE_PLATFORMS=/path/a.so:/path/b.so, aggregates their devices,
 * translates arguments to each driver's declared argument_format using O(1)
 * flat generation-indexed SlotTables + std::shared_mutex concurrent hot paths,
 * and enforces strict reverse-dependency teardown before dlclose. */
#include "metaflux/contracts/hal/api.h"
#include "metaflux/contracts/hal/collective_ops.hpp"
#include "metaflux/contracts/hal/slot_table.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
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

template <typename T>
using FlatSlotTable = metaflux::backend::SlotTable<T>;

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
  const mf_backend_fastpath_ext_v1* fastpath_ext = nullptr;
  const mf_backend_vulkan_uni_ext_v1* vulkan_uni_ext = nullptr;
  const mf_backend_comm_ext_v1* comm_ext = nullptr;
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
  std::mutex internal_queue_mutex;
  mf_backend_queue_v1 internal_transfer_queue = 0U;
};

struct QueueRecord {
  std::size_t driver_index = 0U;
  mf_backend_context_v1 native_context = 0U;
  mf_backend_queue_v1 drv_queue = 0U;
  std::uint32_t watchdog_state = MF_BACKEND_WATCHDOG_DISARMED;
  std::uint64_t watchdog_armed_ns = 0U;
  std::uint64_t watchdog_timeout_ns = 0U;
};

struct CommOpRecord {
  bool forwarded = false;
  std::size_t driver_index = 0U;
  mf_backend_comm_op_v1 drv_op = 0U;
  mf_backend_status_v1 status = MF_BACKEND_SUCCESS;
};

std::uint64_t native_monotonic_now_ns() noexcept {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count());
}

struct MemoryRecord {
  std::size_t driver_index = 0U;
  mf_backend_context_v1 native_context = 0U;
  mf_backend_memory_v1 drv_memory = 0U;
  std::uint64_t byte_count = 0U;
};

struct EventRecord {
  std::size_t driver_index = 0U;
  mf_backend_context_v1 native_context = 0U;
  mf_backend_event_v1 drv_event = 0U;
};

struct ModuleRecord {
  std::size_t driver_index = 0U;
  std::uint32_t global_device_index = 0U;
  mf_backend_module_v1 drv_module = 0U;
};

struct GraphRecord {
  std::size_t driver_index = 0U;
  mf_backend_context_v1 native_context = 0U;
  mf_backend_graph_v1 drv_graph = 0U;
};

void destroy_driver_graph(const LoadedDriver& drv, mf_backend_graph_v1 drv_graph) noexcept {
  if (drv_graph == 0U) {
    return;
  }
  if (drv.fastpath_ext != nullptr && drv.fastpath_ext->destroy_graph != nullptr) {
    drv.fastpath_ext->destroy_graph(drv.instance, drv_graph);
  } else if (drv.vulkan_uni_ext != nullptr && drv.vulkan_uni_ext->destroy_graph != nullptr) {
    drv.vulkan_uni_ext->destroy_graph(drv.instance, drv_graph);
  }
}

struct NativeInstance {
  std::shared_mutex table_mutex;
  mf_backend_host_api_v1 host_api{};
  std::vector<LoadedDriver> drivers;
  std::vector<DeviceRoute> devices;
  FlatSlotTable<std::unique_ptr<ContextRecord>> contexts;
  FlatSlotTable<QueueRecord> queues;
  FlatSlotTable<MemoryRecord> memories;
  FlatSlotTable<EventRecord> events;
  FlatSlotTable<ModuleRecord> modules;
  FlatSlotTable<GraphRecord> graphs;
  FlatSlotTable<CommOpRecord> comm_ops;

  ~NativeInstance() {
    std::unique_lock lock(table_mutex);
    comm_ops.clear();
    events.for_each([this](std::uint64_t, const EventRecord& ev) {
      if (ev.drv_event != 0U && ev.driver_index < drivers.size()) {
        const auto& drv = drivers[ev.driver_index];
        if (drv.api && drv.api->destroy_event)
          drv.api->destroy_event(drv.instance, ev.drv_event);
      }
    });
    events.clear();
    queues.for_each([this](std::uint64_t, const QueueRecord& q) {
      if (q.driver_index < drivers.size()) {
        const auto& drv = drivers[q.driver_index];
        if (drv.api && drv.api->destroy_queue)
          drv.api->destroy_queue(drv.instance, q.drv_queue);
      }
    });
    queues.clear();
    contexts.for_each([this](std::uint64_t, std::unique_ptr<ContextRecord>& ctx) {
      if (ctx && ctx->internal_transfer_queue != 0U && ctx->driver_index < drivers.size()) {
        const auto& drv = drivers[ctx->driver_index];
        if (drv.api && drv.api->destroy_queue)
          drv.api->destroy_queue(drv.instance, ctx->internal_transfer_queue);
        ctx->internal_transfer_queue = 0U;
      }
    });
    graphs.for_each([this](std::uint64_t, const GraphRecord& g) {
      if (g.driver_index < drivers.size()) {
        destroy_driver_graph(drivers[g.driver_index], g.drv_graph);
      }
    });
    graphs.clear();
    modules.for_each([this](std::uint64_t, const ModuleRecord& mod) {
      if (mod.driver_index < drivers.size()) {
        const auto& drv = drivers[mod.driver_index];
        if (drv.api && drv.api->unload_module)
          drv.api->unload_module(drv.instance, mod.drv_module);
      }
    });
    modules.clear();
    memories.for_each([this](std::uint64_t, const MemoryRecord& mem) {
      if (mem.driver_index < drivers.size()) {
        const auto& drv = drivers[mem.driver_index];
        if (drv.api && drv.api->free_memory)
          drv.api->free_memory(drv.instance, mem.drv_memory);
      }
    });
    memories.clear();
    contexts.for_each([this](std::uint64_t, std::unique_ptr<ContextRecord>& ctx) {
      if (ctx && ctx->driver_index < drivers.size()) {
        const auto& drv = drivers[ctx->driver_index];
        if (drv.api && drv.api->destroy_context)
          drv.api->destroy_context(drv.instance, ctx->drv_context);
      }
    });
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

std::shared_mutex g_registry_mutex;
FlatSlotTable<std::shared_ptr<NativeInstance>> g_instances;

std::shared_ptr<NativeInstance> lookup_instance(mf_backend_instance_v1 id) {
  std::shared_lock lock(g_registry_mutex);
  const auto* found = g_instances.find(id);
  return found != nullptr ? *found : nullptr;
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
  drv.fastpath_ext = mf_backend_find_fastpath_ext_v1(api);
  drv.vulkan_uni_ext = mf_backend_find_vulkan_uni_ext_v1(api);
  drv.comm_ext = mf_backend_find_comm_ext_v1(api);
  drv.instance = drv_inst;
  drv.has_events = (api->header.capabilities & MF_BACKEND_CAP_EVENTS) != 0U &&
                   api->create_event != nullptr && api->destroy_event != nullptr &&
                   api->query_event != nullptr && api->wait_event != nullptr;
  if (const auto* desc = mf_backend_find_descriptor_v1(api)) {
    drv.argument_format = desc->argument_format;
    drv.artifact_formats = desc->artifact_formats;
    const std::size_t n =
        ::strnlen(reinterpret_cast<const char*>(desc->backend_id), sizeof(desc->backend_id));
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
    std::unique_lock lock(g_registry_mutex);
    *out_instance = g_instances.emplace(std::move(inst));
    return MF_BACKEND_SUCCESS;
  } catch (...) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }
}

void native_destroy_instance(mf_backend_instance_v1 instance) {
  std::shared_ptr<NativeInstance> owned;
  {
    std::unique_lock lock(g_registry_mutex);
    auto* found = g_instances.find(instance);
    if (found == nullptr)
      return;
    owned = std::move(*found);
    g_instances.erase(instance);
  }
}

mf_backend_status_v1 native_enumerate_devices(mf_backend_instance_v1 instance,
                                              std::uint32_t* inout_count,
                                              mf_backend_device_info_v1* devices) {
  auto inst = lookup_instance(instance);
  if (!inst || inout_count == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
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
  std::unique_lock lock(inst->table_mutex);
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

  auto crec = std::make_unique<ContextRecord>();
  crec->driver_index = route.driver_index;
  crec->global_device_index = device_index;
  crec->drv_context = drv_ctx;
  *out_context = inst->contexts.emplace(std::move(crec));
  return MF_BACKEND_SUCCESS;
}

void native_destroy_context(mf_backend_instance_v1 instance, mf_backend_context_v1 context) {
  auto inst = lookup_instance(instance);
  if (!inst || context == 0U)
    return;
  std::unique_lock lock(inst->table_mutex);
  auto* ctx_ptr = inst->contexts.find(context);
  if (ctx_ptr == nullptr || !(*ctx_ptr))
    return;
  ContextRecord& ctx = **ctx_ptr;
  const auto& drv = inst->drivers[ctx.driver_index];
  inst->events.erase_if([context, &drv](std::uint64_t, const EventRecord& e) {
    if (e.native_context != context)
      return false;
    if (e.drv_event != 0U && drv.api->destroy_event)
      drv.api->destroy_event(drv.instance, e.drv_event);
    return true;
  });
  inst->queues.erase_if([context, &drv](std::uint64_t, const QueueRecord& q) {
    if (q.native_context != context)
      return false;
    drv.api->destroy_queue(drv.instance, q.drv_queue);
    return true;
  });
  if (ctx.internal_transfer_queue != 0U) {
    drv.api->destroy_queue(drv.instance, ctx.internal_transfer_queue);
    ctx.internal_transfer_queue = 0U;
  }
  inst->graphs.erase_if([context, &drv](std::uint64_t, const GraphRecord& g) {
    if (g.native_context != context)
      return false;
    destroy_driver_graph(drv, g.drv_graph);
    return true;
  });
  inst->memories.erase_if([context, &drv](std::uint64_t, const MemoryRecord& m) {
    if (m.native_context != context)
      return false;
    drv.api->free_memory(drv.instance, m.drv_memory);
    return true;
  });
  drv.api->destroy_context(drv.instance, ctx.drv_context);
  inst->contexts.erase(context);
}

mf_backend_status_v1 native_create_queue(mf_backend_instance_v1 instance,
                                         mf_backend_context_v1 context,
                                         mf_backend_queue_v1* out_queue) {
  auto inst = lookup_instance(instance);
  if (!inst || out_queue == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_queue = 0U;
  std::unique_lock lock(inst->table_mutex);
  const auto* ctx_ptr = inst->contexts.find(context);
  if (ctx_ptr == nullptr || !(*ctx_ptr))
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& ctx = **ctx_ptr;
  const auto& drv = inst->drivers[ctx.driver_index];
  mf_backend_queue_v1 drv_q = 0U;
  const auto st = drv.api->create_queue(drv.instance, ctx.drv_context, &drv_q);
  if (st != MF_BACKEND_SUCCESS || drv_q == 0U)
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_INTERNAL_ERROR;
  *out_queue = inst->queues.emplace(QueueRecord{ctx.driver_index, context, drv_q});
  return MF_BACKEND_SUCCESS;
}

void native_destroy_queue(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U)
    return;
  std::unique_lock lock(inst->table_mutex);
  const auto* q = inst->queues.find(queue);
  if (q == nullptr)
    return;
  const auto& drv = inst->drivers[q->driver_index];
  drv.api->destroy_queue(drv.instance, q->drv_queue);
  inst->queues.erase(queue);
}

mf_backend_status_v1 native_allocate_memory(mf_backend_instance_v1 instance,
                                            mf_backend_context_v1 context,
                                            std::uint64_t byte_count, std::uint64_t alignment,
                                            mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  const auto* ctx_ptr = inst->contexts.find(context);
  if (ctx_ptr == nullptr || !(*ctx_ptr))
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& ctx = **ctx_ptr;
  const auto& drv = inst->drivers[ctx.driver_index];
  mf_backend_memory_v1 drv_mem = 0U;
  const auto st =
      drv.api->allocate_memory(drv.instance, ctx.drv_context, byte_count, alignment, &drv_mem);
  if (st != MF_BACKEND_SUCCESS || drv_mem == 0U)
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_OUT_OF_MEMORY;
  *out_memory =
      inst->memories.emplace(MemoryRecord{ctx.driver_index, context, drv_mem, byte_count});
  return MF_BACKEND_SUCCESS;
}

void native_free_memory(mf_backend_instance_v1 instance, mf_backend_memory_v1 memory) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U)
    return;
  std::unique_lock lock(inst->table_mutex);
  const auto* m = inst->memories.find(memory);
  if (m == nullptr)
    return;
  const auto& drv = inst->drivers[m->driver_index];
  drv.api->free_memory(drv.instance, m->drv_memory);
  inst->memories.erase(memory);
}

mf_backend_status_v1 native_load_module(mf_backend_instance_v1 instance, std::uint32_t device_index,
                                        const std::uint8_t* artifact_bytes,
                                        std::uint64_t artifact_size,
                                        mf_backend_module_v1* out_module) {
  auto inst = lookup_instance(instance);
  if (!inst || out_module == nullptr || artifact_bytes == nullptr || artifact_size == 0ULL)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_module = 0U;
  std::unique_lock lock(inst->table_mutex);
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
  *out_module = inst->modules.emplace(ModuleRecord{route.driver_index, device_index, drv_mod});
  return MF_BACKEND_SUCCESS;
}

void native_unload_module(mf_backend_instance_v1 instance, mf_backend_module_v1 module) {
  auto inst = lookup_instance(instance);
  if (!inst || module == 0U)
    return;
  std::unique_lock lock(inst->table_mutex);
  const auto* mod = inst->modules.find(module);
  if (mod == nullptr)
    return;
  const auto& drv = inst->drivers[mod->driver_index];
  drv.api->unload_module(drv.instance, mod->drv_module);
  inst->modules.erase(module);
}

constexpr std::uint64_t kCrossDriverCopyTimeoutNs = UINT64_C(10000000000);
constexpr std::uint64_t kCrossDriverBounceBytes = 4ULL * 1024ULL * 1024ULL;

void* try_get_mapped_ptr(const LoadedDriver& drv, mf_backend_memory_v1 drv_mem) noexcept {
  void* mapped = nullptr;
  if (drv.fastpath_ext != nullptr && drv.fastpath_ext->get_memory_info != nullptr) {
    if (drv.fastpath_ext->get_memory_info(drv.instance, drv_mem, &mapped, nullptr) ==
        MF_BACKEND_SUCCESS) {
      return mapped;
    }
  } else if (drv.vulkan_uni_ext != nullptr && drv.vulkan_uni_ext->get_memory_info != nullptr) {
    if (drv.vulkan_uni_ext->get_memory_info(drv.instance, drv_mem, &mapped, nullptr) ==
        MF_BACKEND_SUCCESS) {
      return mapped;
    }
  }
  return nullptr;
}

mf_backend_status_v1 get_or_create_internal_queue(const LoadedDriver& drv, ContextRecord& ctx,
                                                  mf_backend_queue_v1* out_q) noexcept {
  std::lock_guard qlock(ctx.internal_queue_mutex);
  if (ctx.internal_transfer_queue != 0U) {
    *out_q = ctx.internal_transfer_queue;
    return MF_BACKEND_SUCCESS;
  }
  mf_backend_queue_v1 q = 0U;
  mf_backend_status_v1 st = MF_BACKEND_UNSUPPORTED;
  if (drv.fastpath_ext != nullptr && drv.fastpath_ext->create_queue_ex != nullptr) {
    st = drv.fastpath_ext->create_queue_ex(drv.instance, ctx.drv_context, MF_BACKEND_QUEUE_TRANSFER,
                                           0U, &q);
  }
  if (st != MF_BACKEND_SUCCESS || q == 0U) {
    st = drv.api->create_queue(drv.instance, ctx.drv_context, &q);
  }
  if (st != MF_BACKEND_SUCCESS || q == 0U) {
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_INTERNAL_ERROR;
  }
  ctx.internal_transfer_queue = q;
  *out_q = q;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_copy_cross_driver(NativeInstance& inst, const QueueRecord& q,
                                              const MemoryRecord& src, const MemoryRecord& dst,
                                              const mf_backend_copy_v1& copy,
                                              mf_backend_event_v1 drv_ev) {
  if (copy.source_offset > src.byte_count || copy.byte_count > src.byte_count - copy.source_offset ||
      copy.destination_offset > dst.byte_count ||
      copy.byte_count > dst.byte_count - copy.destination_offset) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (copy.byte_count == 0ULL) {
    return MF_BACKEND_SUCCESS;
  }
  auto* src_ctx_ptr = inst.contexts.find(src.native_context);
  auto* dst_ctx_ptr = inst.contexts.find(dst.native_context);
  if (src_ctx_ptr == nullptr || !(*src_ctx_ptr) || dst_ctx_ptr == nullptr || !(*dst_ctx_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  auto& src_ctx = **src_ctx_ptr;
  auto& dst_ctx = **dst_ctx_ptr;
  const auto& src_drv = inst.drivers[src.driver_index];
  const auto& dst_drv = inst.drivers[dst.driver_index];

  mf_backend_queue_v1 src_q = 0U;
  if (q.driver_index == src.driver_index && q.native_context == src.native_context) {
    src_q = q.drv_queue;
  } else {
    const auto st = get_or_create_internal_queue(src_drv, src_ctx, &src_q);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
  }

  mf_backend_queue_v1 dst_q = 0U;
  const bool dst_uses_caller_q =
      (q.driver_index == dst.driver_index && q.native_context == dst.native_context);
  if (dst_uses_caller_q) {
    dst_q = q.drv_queue;
  } else {
    const auto st = get_or_create_internal_queue(dst_drv, dst_ctx, &dst_q);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
  }

  void* const src_mapped = try_get_mapped_ptr(src_drv, src.drv_memory);
  void* const dst_mapped = try_get_mapped_ptr(dst_drv, dst.drv_memory);

  if (src_mapped != nullptr && dst_mapped != nullptr) {
    auto st = src_drv.api->synchronize_queue(src_drv.instance, src_q, kCrossDriverCopyTimeoutNs);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    st = dst_drv.api->synchronize_queue(dst_drv.instance, dst_q, kCrossDriverCopyTimeoutNs);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    std::memmove(static_cast<std::uint8_t*>(dst_mapped) + copy.destination_offset,
                 static_cast<const std::uint8_t*>(src_mapped) + copy.source_offset,
                 static_cast<std::size_t>(copy.byte_count));
    return MF_BACKEND_SUCCESS;
  }

  if (src_mapped != nullptr) {
    auto st = src_drv.api->synchronize_queue(src_drv.instance, src_q, kCrossDriverCopyTimeoutNs);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    mf_backend_copy_v1 h2d{};
    h2d.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_copy_v1));
    h2d.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
    h2d.destination = dst.drv_memory;
    h2d.destination_offset = copy.destination_offset;
    h2d.source = reinterpret_cast<std::uintptr_t>(static_cast<const std::uint8_t*>(src_mapped) +
                                                  copy.source_offset);
    h2d.source_offset = 0U;
    h2d.byte_count = copy.byte_count;
    st = dst_drv.api->copy(dst_drv.instance, dst_q, &h2d, dst_uses_caller_q ? drv_ev : 0U);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    if (!dst_uses_caller_q) {
      return dst_drv.api->synchronize_queue(dst_drv.instance, dst_q, kCrossDriverCopyTimeoutNs);
    }
    return MF_BACKEND_SUCCESS;
  }

  if (dst_mapped != nullptr) {
    auto st = dst_drv.api->synchronize_queue(dst_drv.instance, dst_q, kCrossDriverCopyTimeoutNs);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    mf_backend_copy_v1 d2h{};
    d2h.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_copy_v1));
    d2h.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
    d2h.destination = reinterpret_cast<std::uintptr_t>(static_cast<std::uint8_t*>(dst_mapped) +
                                                       copy.destination_offset);
    d2h.destination_offset = 0U;
    d2h.source = src.drv_memory;
    d2h.source_offset = copy.source_offset;
    d2h.byte_count = copy.byte_count;
    st = src_drv.api->copy(src_drv.instance, src_q, &d2h, 0U);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    return src_drv.api->synchronize_queue(src_drv.instance, src_q, kCrossDriverCopyTimeoutNs);
  }

  const std::uint64_t chunk_cap = std::min(copy.byte_count, kCrossDriverBounceBytes);
  std::vector<std::uint8_t> bounce;
  try {
    bounce.resize(static_cast<std::size_t>(chunk_cap));
  } catch (...) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  std::uint64_t done = 0U;
  while (done < copy.byte_count) {
    const std::uint64_t chunk = std::min(copy.byte_count - done, chunk_cap);
    mf_backend_copy_v1 d2h{};
    d2h.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_copy_v1));
    d2h.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
    d2h.destination = reinterpret_cast<std::uintptr_t>(bounce.data());
    d2h.destination_offset = 0U;
    d2h.source = src.drv_memory;
    d2h.source_offset = copy.source_offset + done;
    d2h.byte_count = chunk;
    auto st = src_drv.api->copy(src_drv.instance, src_q, &d2h, 0U);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    st = src_drv.api->synchronize_queue(src_drv.instance, src_q, kCrossDriverCopyTimeoutNs);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }

    mf_backend_copy_v1 h2d{};
    h2d.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_copy_v1));
    h2d.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
    h2d.destination = dst.drv_memory;
    h2d.destination_offset = copy.destination_offset + done;
    h2d.source = reinterpret_cast<std::uintptr_t>(bounce.data());
    h2d.source_offset = 0U;
    h2d.byte_count = chunk;
    const bool is_last = (done + chunk == copy.byte_count);
    st = dst_drv.api->copy(dst_drv.instance, dst_q, &h2d,
                           (is_last && dst_uses_caller_q) ? drv_ev : 0U);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    st = dst_drv.api->synchronize_queue(dst_drv.instance, dst_q, kCrossDriverCopyTimeoutNs);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    done += chunk;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_copy(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                 const mf_backend_copy_v1* copy,
                                 mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || copy == nullptr || copy->struct_size < sizeof(mf_backend_copy_v1))
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  const auto* q = inst->queues.find(queue);
  if (q == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  const std::size_t drv_idx = q->driver_index;
  const auto& drv = inst->drivers[drv_idx];

  mf_backend_event_v1 drv_ev = 0U;
  if (completion_event != 0U) {
    const auto* ev = inst->events.find(completion_event);
    if (ev == nullptr || ev->driver_index != drv_idx)
      return MF_BACKEND_INVALID_ARGUMENT;
    drv_ev = drv.has_events ? ev->drv_event : 0U;
  }

  mf_backend_copy_v1 fwd = *copy;
  const bool host_src = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_SOURCE) != 0U;
  const bool host_dst = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_DESTINATION) != 0U;
  const MemoryRecord* dst = host_dst ? nullptr : inst->memories.find(copy->destination);
  const MemoryRecord* src = host_src ? nullptr : inst->memories.find(copy->source);
  if (!host_dst && dst == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  if (!host_src && src == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;

  if (!host_src && !host_dst && (src->driver_index != dst->driver_index ||
                                 src->driver_index != drv_idx || dst->driver_index != drv_idx)) {
    return native_copy_cross_driver(*inst, *q, *src, *dst, *copy, drv_ev);
  }

  if (!host_dst) {
    if (dst->driver_index != drv_idx)
      return MF_BACKEND_INVALID_ARGUMENT;
    fwd.destination = dst->drv_memory;
  }
  if (!host_src) {
    if (src->driver_index != drv_idx)
      return MF_BACKEND_INVALID_ARGUMENT;
    fwd.source = src->drv_memory;
  }
  return drv.api->copy(drv.instance, q->drv_queue, &fwd, drv_ev);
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
  std::shared_lock lock(inst->table_mutex);
  const auto* q = inst->queues.find(queue);
  const auto* mod = inst->modules.find(launch->module);
  if (q == nullptr || mod == nullptr || q->driver_index != mod->driver_index) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::size_t drv_idx = q->driver_index;
  const auto& drv = inst->drivers[drv_idx];

  mf_backend_event_v1 drv_ev = 0U;
  if (completion_event != 0U) {
    const auto* ev = inst->events.find(completion_event);
    if (ev == nullptr || ev->driver_index != drv_idx)
      return MF_BACKEND_INVALID_ARGUMENT;
    drv_ev = drv.has_events ? ev->drv_event : 0U;
  }

  const std::size_t arg_count =
      static_cast<std::size_t>(launch->argument_size / kPackedArgRecordSize);
  std::vector<std::uint8_t> translated;
  mf_backend_launch_v1 fwd = *launch;
  fwd.module = mod->drv_module;

  if (drv.argument_format == MF_BACKEND_ARG_FORMAT_CPU_BLOCK_V1) {
    fwd.flags = 0U;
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
        const auto* mem = inst->memories.find(val);
        if (mem == nullptr || mem->driver_index != drv_idx)
          return MF_BACKEND_INVALID_ARGUMENT;
        const std::uint32_t buf_flags =
            (subkind == MF_BACKEND_ARG_BUFFER_ACCESS_RO)
                ? kCpuArgBufferReadV1
                : (kCpuArgBufferReadV1 | kCpuArgBufferWriteV1);
        entries.push_back(CpuArgEntry{
            .kind = kCpuArgKindBufferV1,
            .flags = buf_flags,
            .memory = mem->drv_memory,
            .offset = 0U,
            .byte_count = mem->byte_count,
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
    const std::uint64_t total_size = sizeof(CpuArgBlockHeader) +
                                     static_cast<std::uint64_t>(entries.size()) *
                                         sizeof(CpuArgEntry);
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
          const auto* mem = inst->memories.find(val);
          if (mem == nullptr || mem->driver_index != drv_idx)
            return MF_BACKEND_INVALID_ARGUMENT;
          const std::uint64_t drv_mem = mem->drv_memory;
          std::memcpy(rec + kPackedArgValueOffset, &drv_mem, sizeof(drv_mem));
        }
      }
    }
    fwd.argument_bytes = arg_dst;
    fwd.argument_size = arg_count * kPackedArgRecordSize;
    return drv.api->submit(drv.instance, q->drv_queue, &fwd, drv_ev);
  }

  return drv.api->submit(drv.instance, q->drv_queue, &fwd, drv_ev);
}

mf_backend_status_v1 native_create_event(mf_backend_instance_v1 instance,
                                         mf_backend_context_v1 context,
                                         mf_backend_event_v1* out_event) {
  auto inst = lookup_instance(instance);
  if (!inst || out_event == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_event = 0U;
  std::unique_lock lock(inst->table_mutex);
  const auto* ctx_ptr = inst->contexts.find(context);
  if (ctx_ptr == nullptr || !(*ctx_ptr))
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& ctx = **ctx_ptr;
  const auto& drv = inst->drivers[ctx.driver_index];
  mf_backend_event_v1 drv_ev = 0U;
  if (drv.has_events) {
    const auto st = drv.api->create_event(drv.instance, ctx.drv_context, &drv_ev);
    if (st != MF_BACKEND_SUCCESS || drv_ev == 0U)
      return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_INTERNAL_ERROR;
  }
  *out_event = inst->events.emplace(EventRecord{ctx.driver_index, context, drv_ev});
  return MF_BACKEND_SUCCESS;
}

void native_destroy_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event) {
  auto inst = lookup_instance(instance);
  if (!inst || event == 0U)
    return;
  std::unique_lock lock(inst->table_mutex);
  const auto* ev = inst->events.find(event);
  if (ev == nullptr)
    return;
  const auto& drv = inst->drivers[ev->driver_index];
  if (ev->drv_event != 0U && drv.api->destroy_event)
    drv.api->destroy_event(drv.instance, ev->drv_event);
  inst->events.erase(event);
}

mf_backend_status_v1 native_query_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                        std::uint32_t* out_complete) {
  auto inst = lookup_instance(instance);
  if (!inst || out_complete == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  const auto* ev = inst->events.find(event);
  if (ev == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  if (ev->drv_event == 0U) {
    *out_complete = 1U;
    return MF_BACKEND_SUCCESS;
  }
  const auto& drv = inst->drivers[ev->driver_index];
  return drv.api->query_event(drv.instance, ev->drv_event, out_complete);
}

mf_backend_status_v1 native_wait_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                       std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  const auto* ev = inst->events.find(event);
  if (ev == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  if (ev->drv_event == 0U)
    return MF_BACKEND_SUCCESS;
  const auto& drv = inst->drivers[ev->driver_index];
  return drv.api->wait_event(drv.instance, ev->drv_event, timeout_ns);
}

mf_backend_status_v1 native_synchronize_queue(mf_backend_instance_v1 instance,
                                              mf_backend_queue_v1 queue,
                                              std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  const auto* q = inst->queues.find(queue);
  if (q == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[q->driver_index];
  return drv.api->synchronize_queue(drv.instance, q->drv_queue, timeout_ns);
}

mf_backend_status_v1 native_query_fastpath_caps(mf_backend_instance_v1 instance,
                                                std::uint32_t device_index,
                                                mf_backend_fastpath_caps_v1* out_caps) {
  auto inst = lookup_instance(instance);
  if (!inst || out_caps == nullptr ||
      out_caps->struct_size < sizeof(mf_backend_fastpath_caps_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (inst->devices.empty())
    return MF_BACKEND_UNSUPPORTED;
  if (device_index >= inst->devices.size())
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& route = inst->devices[device_index];
  const auto& drv = inst->drivers[route.driver_index];
  if (drv.fastpath_ext == nullptr || drv.fastpath_ext->query_fastpath_caps == nullptr)
    return MF_BACKEND_UNSUPPORTED;
  return drv.fastpath_ext->query_fastpath_caps(drv.instance, route.local_device_index, out_caps);
}

mf_backend_status_v1 native_allocate_memory_ex(mf_backend_instance_v1 instance,
                                               mf_backend_context_v1 context,
                                               std::uint64_t byte_count, std::uint64_t alignment,
                                               std::uint32_t memory_flags,
                                               mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  const auto* ctx_ptr = inst->contexts.find(context);
  if (ctx_ptr == nullptr || !(*ctx_ptr))
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& ctx = **ctx_ptr;
  const auto& drv = inst->drivers[ctx.driver_index];
  mf_backend_memory_v1 drv_mem = 0U;
  mf_backend_status_v1 st = MF_BACKEND_UNSUPPORTED;
  if (drv.fastpath_ext != nullptr && drv.fastpath_ext->allocate_memory_ex != nullptr) {
    st = drv.fastpath_ext->allocate_memory_ex(drv.instance, ctx.drv_context, byte_count, alignment,
                                              memory_flags, &drv_mem);
  } else if (memory_flags == MF_BACKEND_MEM_DEFAULT) {
    st = drv.api->allocate_memory(drv.instance, ctx.drv_context, byte_count, alignment, &drv_mem);
  } else if ((memory_flags & (MF_BACKEND_MEM_HOST_CACHED | MF_BACKEND_MEM_HOST_PINNED)) != 0U &&
             drv.vulkan_uni_ext != nullptr && drv.vulkan_uni_ext->allocate_host_cached != nullptr) {
    st = drv.vulkan_uni_ext->allocate_host_cached(drv.instance, ctx.drv_context, byte_count,
                                                  alignment, &drv_mem);
  }
  if (st != MF_BACKEND_SUCCESS || drv_mem == 0U)
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_OUT_OF_MEMORY;
  *out_memory =
      inst->memories.emplace(MemoryRecord{ctx.driver_index, context, drv_mem, byte_count});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_import_host_memory(mf_backend_instance_v1 instance,
                                               mf_backend_context_v1 context, void* host_ptr,
                                               std::uint64_t byte_count,
                                               mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || host_ptr == nullptr || byte_count == 0ULL)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  const auto* ctx_ptr = inst->contexts.find(context);
  if (ctx_ptr == nullptr || !(*ctx_ptr))
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& ctx = **ctx_ptr;
  const auto& drv = inst->drivers[ctx.driver_index];
  mf_backend_memory_v1 drv_mem = 0U;
  mf_backend_status_v1 st = MF_BACKEND_UNSUPPORTED;
  if (drv.fastpath_ext != nullptr && drv.fastpath_ext->import_host_memory != nullptr) {
    st = drv.fastpath_ext->import_host_memory(drv.instance, ctx.drv_context, host_ptr, byte_count,
                                              &drv_mem);
  } else if (drv.vulkan_uni_ext != nullptr && drv.vulkan_uni_ext->import_host_memory != nullptr) {
    st = drv.vulkan_uni_ext->import_host_memory(drv.instance, ctx.drv_context, host_ptr, byte_count,
                                                &drv_mem);
  }
  if (st != MF_BACKEND_SUCCESS || drv_mem == 0U)
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_OUT_OF_MEMORY;
  *out_memory =
      inst->memories.emplace(MemoryRecord{ctx.driver_index, context, drv_mem, byte_count});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_get_memory_info(mf_backend_instance_v1 instance,
                                            mf_backend_memory_v1 memory, void** out_mapped_ptr,
                                            std::uint64_t* out_device_address) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  const auto* m = inst->memories.find(memory);
  if (m == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[m->driver_index];
  if (drv.fastpath_ext != nullptr && drv.fastpath_ext->get_memory_info != nullptr) {
    return drv.fastpath_ext->get_memory_info(drv.instance, m->drv_memory, out_mapped_ptr,
                                             out_device_address);
  }
  if (drv.vulkan_uni_ext != nullptr && drv.vulkan_uni_ext->get_memory_info != nullptr) {
    return drv.vulkan_uni_ext->get_memory_info(drv.instance, m->drv_memory, out_mapped_ptr,
                                               out_device_address);
  }
  return MF_BACKEND_UNSUPPORTED;
}

mf_backend_status_v1 native_create_queue_ex(mf_backend_instance_v1 instance,
                                            mf_backend_context_v1 context, std::uint32_t queue_kind,
                                            std::uint32_t flags, mf_backend_queue_v1* out_queue) {
  auto inst = lookup_instance(instance);
  if (!inst || out_queue == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_queue = 0U;
  std::unique_lock lock(inst->table_mutex);
  const auto* ctx_ptr = inst->contexts.find(context);
  if (ctx_ptr == nullptr || !(*ctx_ptr))
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& ctx = **ctx_ptr;
  const auto& drv = inst->drivers[ctx.driver_index];
  mf_backend_queue_v1 drv_q = 0U;
  mf_backend_status_v1 st = MF_BACKEND_UNSUPPORTED;
  if (drv.fastpath_ext != nullptr && drv.fastpath_ext->create_queue_ex != nullptr) {
    st = drv.fastpath_ext->create_queue_ex(drv.instance, ctx.drv_context, queue_kind, flags,
                                           &drv_q);
  } else if (queue_kind == MF_BACKEND_QUEUE_COMPUTE && flags == 0U) {
    st = drv.api->create_queue(drv.instance, ctx.drv_context, &drv_q);
  }
  if (st != MF_BACKEND_SUCCESS || drv_q == 0U)
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_INTERNAL_ERROR;
  *out_queue = inst->queues.emplace(QueueRecord{ctx.driver_index, context, drv_q});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_flush_queue(mf_backend_instance_v1 instance,
                                        mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  const auto* q = inst->queues.find(queue);
  if (q == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[q->driver_index];
  if (drv.fastpath_ext != nullptr && drv.fastpath_ext->flush_queue != nullptr)
    return drv.fastpath_ext->flush_queue(drv.instance, q->drv_queue);
  if (drv.vulkan_uni_ext != nullptr && drv.vulkan_uni_ext->flush_queue != nullptr)
    return drv.vulkan_uni_ext->flush_queue(drv.instance, q->drv_queue);
  return MF_BACKEND_UNSUPPORTED;
}

mf_backend_status_v1 native_queue_wait_event(mf_backend_instance_v1 instance,
                                             mf_backend_queue_v1 queue, mf_backend_event_v1 event) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || event == 0U)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  const auto* q = inst->queues.find(queue);
  const auto* ev = inst->events.find(event);
  if (q == nullptr || ev == nullptr || q->driver_index != ev->driver_index)
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[q->driver_index];
  if (ev->drv_event == 0U)
    return MF_BACKEND_SUCCESS;
  if (drv.fastpath_ext != nullptr && drv.fastpath_ext->queue_wait_event != nullptr)
    return drv.fastpath_ext->queue_wait_event(drv.instance, q->drv_queue, ev->drv_event);
  if (drv.vulkan_uni_ext != nullptr && drv.vulkan_uni_ext->queue_wait_event != nullptr)
    return drv.vulkan_uni_ext->queue_wait_event(drv.instance, q->drv_queue, ev->drv_event);
  return MF_BACKEND_UNSUPPORTED;
}

mf_backend_status_v1 native_copy_batch(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                       const mf_backend_copy_v1* copies, std::uint32_t copy_count,
                                       mf_backend_event_v1 completion_event) {
  if (copy_count == 0U)
    return MF_BACKEND_SUCCESS;
  auto inst = lookup_instance(instance);
  if (!inst || copies == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;

  bool can_direct_batch = false;
  std::size_t drv_idx = 0U;
  mf_backend_queue_v1 drv_q = 0U;
  mf_backend_event_v1 drv_ev = 0U;
  std::vector<mf_backend_copy_v1> translated;

  {
    std::shared_lock lock(inst->table_mutex);
    const auto* q = inst->queues.find(queue);
    if (q == nullptr)
      return MF_BACKEND_INVALID_ARGUMENT;
    drv_idx = q->driver_index;
    drv_q = q->drv_queue;
    const auto& drv = inst->drivers[drv_idx];
    if (completion_event != 0U) {
      const auto* ev = inst->events.find(completion_event);
      if (ev == nullptr || ev->driver_index != drv_idx)
        return MF_BACKEND_INVALID_ARGUMENT;
      drv_ev = drv.has_events ? ev->drv_event : 0U;
    }
    if (drv.fastpath_ext != nullptr && drv.fastpath_ext->copy_batch != nullptr) {
      can_direct_batch = true;
      translated.resize(copy_count);
      for (std::uint32_t i = 0U; i < copy_count; ++i) {
        const auto& c = copies[i];
        if (c.struct_size < sizeof(mf_backend_copy_v1))
          return MF_BACKEND_INVALID_ARGUMENT;
        translated[i] = c;
        const bool host_src = (c.flags & MF_BACKEND_COPY_FLAG_HOST_SOURCE) != 0U;
        const bool host_dst = (c.flags & MF_BACKEND_COPY_FLAG_HOST_DESTINATION) != 0U;
        if (!host_dst) {
          const auto* dst = inst->memories.find(c.destination);
          if (dst == nullptr)
            return MF_BACKEND_INVALID_ARGUMENT;
          if (dst->driver_index != drv_idx) {
            can_direct_batch = false;
            break;
          }
          translated[i].destination = dst->drv_memory;
        }
        if (!host_src) {
          const auto* src = inst->memories.find(c.source);
          if (src == nullptr)
            return MF_BACKEND_INVALID_ARGUMENT;
          if (src->driver_index != drv_idx) {
            can_direct_batch = false;
            break;
          }
          translated[i].source = src->drv_memory;
        }
      }
      if (can_direct_batch) {
        return drv.fastpath_ext->copy_batch(drv.instance, drv_q, translated.data(), copy_count,
                                            drv_ev);
      }
    }
  }

  for (std::uint32_t i = 0U; i < copy_count; ++i) {
    const mf_backend_event_v1 ev = (i + 1U == copy_count) ? completion_event : 0U;
    const auto st = native_copy(instance, queue, &copies[i], ev);
    if (st != MF_BACKEND_SUCCESS)
      return st;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_begin_capture(mf_backend_instance_v1 instance,
                                          mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  const auto* q = inst->queues.find(queue);
  if (q == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[q->driver_index];
  if (drv.fastpath_ext != nullptr && drv.fastpath_ext->begin_capture != nullptr)
    return drv.fastpath_ext->begin_capture(drv.instance, q->drv_queue);
  if (drv.vulkan_uni_ext != nullptr && drv.vulkan_uni_ext->begin_capture != nullptr)
    return drv.vulkan_uni_ext->begin_capture(drv.instance, q->drv_queue);
  return MF_BACKEND_UNSUPPORTED;
}

mf_backend_status_v1 native_end_capture(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                        mf_backend_graph_v1* out_graph) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || out_graph == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_graph = 0U;
  std::unique_lock lock(inst->table_mutex);
  const auto* q = inst->queues.find(queue);
  if (q == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[q->driver_index];
  mf_backend_graph_v1 drv_graph = 0U;
  mf_backend_status_v1 st = MF_BACKEND_UNSUPPORTED;
  if (drv.fastpath_ext != nullptr && drv.fastpath_ext->end_capture != nullptr) {
    st = drv.fastpath_ext->end_capture(drv.instance, q->drv_queue, &drv_graph);
  } else if (drv.vulkan_uni_ext != nullptr && drv.vulkan_uni_ext->end_capture != nullptr) {
    st = drv.vulkan_uni_ext->end_capture(drv.instance, q->drv_queue, &drv_graph);
  }
  if (st != MF_BACKEND_SUCCESS || drv_graph == 0U)
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_INTERNAL_ERROR;
  *out_graph = inst->graphs.emplace(GraphRecord{q->driver_index, q->native_context, drv_graph});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_replay_graph(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                         mf_backend_graph_v1 graph,
                                         mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || graph == 0U)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  const auto* q = inst->queues.find(queue);
  const auto* g = inst->graphs.find(graph);
  if (q == nullptr || g == nullptr || q->driver_index != g->driver_index ||
      q->native_context != g->native_context) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto& drv = inst->drivers[q->driver_index];
  mf_backend_event_v1 drv_ev = 0U;
  if (completion_event != 0U) {
    const auto* ev = inst->events.find(completion_event);
    if (ev == nullptr || ev->driver_index != q->driver_index)
      return MF_BACKEND_INVALID_ARGUMENT;
    drv_ev = drv.has_events ? ev->drv_event : 0U;
  }
  if (drv.fastpath_ext != nullptr && drv.fastpath_ext->replay_graph != nullptr)
    return drv.fastpath_ext->replay_graph(drv.instance, q->drv_queue, g->drv_graph, drv_ev);
  if (drv.vulkan_uni_ext != nullptr && drv.vulkan_uni_ext->replay_graph != nullptr)
    return drv.vulkan_uni_ext->replay_graph(drv.instance, q->drv_queue, g->drv_graph, drv_ev);
  return MF_BACKEND_UNSUPPORTED;
}

void native_destroy_graph(mf_backend_instance_v1 instance, mf_backend_graph_v1 graph) {
  auto inst = lookup_instance(instance);
  if (!inst || graph == 0U)
    return;
  std::unique_lock lock(inst->table_mutex);
  const auto* g = inst->graphs.find(graph);
  if (g == nullptr)
    return;
  destroy_driver_graph(inst->drivers[g->driver_index], g->drv_graph);
  inst->graphs.erase(graph);
}

mf_backend_status_v1 native_submit_raw(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                       mf_backend_module_v1 module, const void* push_bytes,
                                       std::uint32_t push_size, std::uint32_t grid_x,
                                       std::uint32_t grid_y, std::uint32_t grid_z,
                                       std::uint32_t flags) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || module == 0U)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  const auto* q = inst->queues.find(queue);
  const auto* mod = inst->modules.find(module);
  if (q == nullptr || mod == nullptr || q->driver_index != mod->driver_index)
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[q->driver_index];
  if (drv.fastpath_ext != nullptr && drv.fastpath_ext->submit_raw != nullptr) {
    return drv.fastpath_ext->submit_raw(drv.instance, q->drv_queue, mod->drv_module, push_bytes,
                                        push_size, grid_x, grid_y, grid_z, flags);
  }
  if (drv.vulkan_uni_ext != nullptr && drv.vulkan_uni_ext->submit_raw_bda != nullptr) {
    return drv.vulkan_uni_ext->submit_raw_bda(drv.instance, q->drv_queue, mod->drv_module,
                                              push_bytes, push_size, grid_x, grid_y, grid_z, flags);
  }
  return MF_BACKEND_UNSUPPORTED;
}

mf_backend_status_v1 native_vuni_query_device_caps(mf_backend_instance_v1 instance,
                                                   std::uint32_t device_index,
                                                   mf_backend_vulkan_uni_device_caps_v1* out_caps) {
  auto inst = lookup_instance(instance);
  if (!inst || out_caps == nullptr ||
      out_caps->struct_size < sizeof(mf_backend_vulkan_uni_device_caps_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (inst->devices.empty())
    return MF_BACKEND_UNSUPPORTED;
  if (device_index >= inst->devices.size())
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& route = inst->devices[device_index];
  const auto& drv = inst->drivers[route.driver_index];
  if (drv.vulkan_uni_ext == nullptr || drv.vulkan_uni_ext->query_device_caps == nullptr)
    return MF_BACKEND_UNSUPPORTED;
  return drv.vulkan_uni_ext->query_device_caps(drv.instance, route.local_device_index, out_caps);
}

mf_backend_status_v1 native_vuni_allocate_host_cached(mf_backend_instance_v1 instance,
                                                      mf_backend_context_v1 context,
                                                      std::uint64_t byte_count,
                                                      std::uint64_t alignment,
                                                      mf_backend_memory_v1* out_memory) {
  return native_allocate_memory_ex(instance, context, byte_count, alignment,
                                   MF_BACKEND_MEM_HOST_CACHED, out_memory);
}

mf_backend_status_v1 native_query_comm_caps(mf_backend_instance_v1 instance,
                                            std::uint32_t device_index,
                                            mf_backend_comm_caps_v1* out_caps) {
  auto inst = lookup_instance(instance);
  if (!inst || out_caps == nullptr || out_caps->struct_size < sizeof(mf_backend_comm_caps_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (inst->devices.empty()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (device_index >= inst->devices.size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto& route = inst->devices[device_index];
  const auto& drv = inst->drivers[route.driver_index];
  if (drv.comm_ext != nullptr && drv.comm_ext->query_comm_caps != nullptr) {
    const auto st = drv.comm_ext->query_comm_caps(drv.instance, route.local_device_index, out_caps);
    if (st == MF_BACKEND_SUCCESS) {
      out_caps->capability_flags |=
          MF_BACKEND_COMM_CAP_PEER_COPY | MF_BACKEND_COMM_CAP_COLLECTIVES |
          MF_BACKEND_COMM_CAP_WATCHDOG;
      return MF_BACKEND_SUCCESS;
    }
    return st;
  }
  std::memset(out_caps, 0, sizeof(*out_caps));
  out_caps->struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_comm_caps_v1));
  out_caps->max_ranks = metaflux::backend::kMaxCollectiveRanks;
  out_caps->capability_flags = MF_BACKEND_COMM_CAP_PEER_COPY | MF_BACKEND_COMM_CAP_COLLECTIVES |
                               MF_BACKEND_COMM_CAP_WATCHDOG;
  out_caps->ipc_alignment_bytes = 4096ULL;
  out_caps->symmetric_granularity_bytes = 4096ULL;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_allocate_symmetric_memory(mf_backend_instance_v1 instance,
                                                      mf_backend_context_v1 context,
                                                      std::uint64_t byte_count,
                                                      std::uint64_t alignment,
                                                      mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  const auto* ctx_ptr = inst->contexts.find(context);
  if (ctx_ptr == nullptr || !(*ctx_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto& ctx = **ctx_ptr;
  const auto& drv = inst->drivers[ctx.driver_index];
  if (drv.comm_ext == nullptr || drv.comm_ext->allocate_symmetric_memory == nullptr) {
    return MF_BACKEND_UNSUPPORTED;
  }
  mf_backend_memory_v1 drv_mem = 0U;
  const auto st = drv.comm_ext->allocate_symmetric_memory(drv.instance, ctx.drv_context, byte_count,
                                                          alignment, &drv_mem);
  if (st != MF_BACKEND_SUCCESS || drv_mem == 0U) {
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_OUT_OF_MEMORY;
  }
  *out_memory =
      inst->memories.emplace(MemoryRecord{ctx.driver_index, context, drv_mem, byte_count});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_export_ipc_memory(mf_backend_instance_v1 instance,
                                              mf_backend_memory_v1 memory,
                                              mf_backend_ipc_handle_v1* out_handle) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U || out_handle == nullptr ||
      out_handle->struct_size < sizeof(mf_backend_ipc_handle_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  const auto* m = inst->memories.find(memory);
  if (m == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto& drv = inst->drivers[m->driver_index];
  if (drv.comm_ext == nullptr || drv.comm_ext->export_ipc_memory == nullptr) {
    return MF_BACKEND_UNSUPPORTED;
  }
  return drv.comm_ext->export_ipc_memory(drv.instance, m->drv_memory, out_handle);
}

mf_backend_status_v1 native_import_ipc_memory(mf_backend_instance_v1 instance,
                                              mf_backend_context_v1 context,
                                              const mf_backend_ipc_handle_v1* handle,
                                              mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || handle == nullptr || out_memory == nullptr ||
      handle->struct_size < sizeof(mf_backend_ipc_handle_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  const auto* ctx_ptr = inst->contexts.find(context);
  if (ctx_ptr == nullptr || !(*ctx_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto& ctx = **ctx_ptr;
  const auto& drv = inst->drivers[ctx.driver_index];
  if (drv.comm_ext == nullptr || drv.comm_ext->import_ipc_memory == nullptr) {
    return MF_BACKEND_UNSUPPORTED;
  }
  mf_backend_memory_v1 drv_mem = 0U;
  const auto st = drv.comm_ext->import_ipc_memory(drv.instance, ctx.drv_context, handle, &drv_mem);
  if (st != MF_BACKEND_SUCCESS || drv_mem == 0U) {
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_OUT_OF_MEMORY;
  }
  *out_memory =
      inst->memories.emplace(MemoryRecord{ctx.driver_index, context, drv_mem, handle->byte_count});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_peer_copy(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                      mf_backend_memory_v1 dst_memory, std::uint64_t dst_offset,
                                      mf_backend_memory_v1 src_memory, std::uint64_t src_offset,
                                      std::uint64_t byte_count,
                                      mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || dst_memory == 0U || src_memory == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (byte_count == 0ULL) {
    return MF_BACKEND_SUCCESS;
  }
  {
    std::shared_lock lock(inst->table_mutex);
    const auto* q = inst->queues.find(queue);
    const auto* src = inst->memories.find(src_memory);
    const auto* dst = inst->memories.find(dst_memory);
    if (q == nullptr || src == nullptr || dst == nullptr) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    if (q->driver_index == src->driver_index && q->driver_index == dst->driver_index) {
      const auto& drv = inst->drivers[q->driver_index];
      if (drv.comm_ext != nullptr && drv.comm_ext->peer_copy != nullptr) {
        mf_backend_event_v1 drv_ev = 0U;
        if (completion_event != 0U) {
          const auto* ev = inst->events.find(completion_event);
          if (ev == nullptr || ev->driver_index != q->driver_index) {
            return MF_BACKEND_INVALID_ARGUMENT;
          }
          drv_ev = drv.has_events ? ev->drv_event : 0U;
        }
        return drv.comm_ext->peer_copy(drv.instance, q->drv_queue, dst->drv_memory, dst_offset,
                                       src->drv_memory, src_offset, byte_count, drv_ev);
      }
    }
  }
  mf_backend_copy_v1 c{};
  c.struct_size = static_cast<std::uint32_t>(sizeof(c));
  c.flags = 0U;
  c.destination = dst_memory;
  c.destination_offset = dst_offset;
  c.source = src_memory;
  c.source_offset = src_offset;
  c.byte_count = byte_count;
  return native_copy(instance, queue, &c, completion_event);
}

mf_backend_status_v1 native_collective_issue(mf_backend_instance_v1 instance,
                                             mf_backend_queue_v1 queue,
                                             const mf_backend_collective_desc_v1* desc,
                                             mf_backend_comm_op_v1* out_op) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || desc == nullptr || out_op == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_op = 0U;
  std::uint64_t send_bytes = 0U;
  std::uint64_t recv_bytes = 0U;
  const auto vst = metaflux::backend::validate_collective_desc(*desc, &send_bytes, &recv_bytes);
  if (vst != MF_BACKEND_SUCCESS) {
    return vst;
  }

  std::unique_lock lock(inst->table_mutex);
  const auto* q = inst->queues.find(queue);
  if (q == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::size_t q_drv_idx = q->driver_index;
  const std::size_t R = desc->rank_count;

  std::vector<const MemoryRecord*> send_recs(R, nullptr);
  std::vector<const MemoryRecord*> recv_recs(R, nullptr);
  std::vector<std::uint64_t> send_offs(R, 0U);
  std::vector<std::uint64_t> recv_offs(R, 0U);
  bool all_same_driver = true;

  for (std::size_t r = 0U; r < R; ++r) {
    send_recs[r] = inst->memories.find(desc->send_buffers[r]);
    recv_recs[r] = inst->memories.find(desc->recv_buffers[r]);
    send_offs[r] = desc->send_offsets != nullptr ? desc->send_offsets[r] : 0ULL;
    recv_offs[r] = desc->recv_offsets != nullptr ? desc->recv_offsets[r] : 0ULL;
    if (send_recs[r] == nullptr || recv_recs[r] == nullptr) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    if (send_offs[r] > send_recs[r]->byte_count ||
        send_bytes > send_recs[r]->byte_count - send_offs[r] ||
        recv_offs[r] > recv_recs[r]->byte_count ||
        recv_bytes > recv_recs[r]->byte_count - recv_offs[r]) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    if (send_recs[r]->driver_index != q_drv_idx || recv_recs[r]->driver_index != q_drv_idx) {
      all_same_driver = false;
    }
  }

  const auto& q_drv = inst->drivers[q_drv_idx];
  if (all_same_driver && q_drv.comm_ext != nullptr &&
      q_drv.comm_ext->collective_issue != nullptr) {
    std::vector<mf_backend_memory_v1> drv_send(R);
    std::vector<mf_backend_memory_v1> drv_recv(R);
    for (std::size_t r = 0U; r < R; ++r) {
      drv_send[r] = send_recs[r]->drv_memory;
      drv_recv[r] = recv_recs[r]->drv_memory;
    }
    mf_backend_collective_desc_v1 fwd = *desc;
    fwd.send_buffers = drv_send.data();
    fwd.recv_buffers = drv_recv.data();
    mf_backend_comm_op_v1 drv_op = 0U;
    const auto st =
        q_drv.comm_ext->collective_issue(q_drv.instance, q->drv_queue, &fwd, &drv_op);
    if (st != MF_BACKEND_SUCCESS || drv_op == 0U) {
      return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_INTERNAL_ERROR;
    }
    *out_op = inst->comm_ops.emplace(CommOpRecord{true, q_drv_idx, drv_op, MF_BACKEND_SUCCESS});
    return MF_BACKEND_SUCCESS;
  }

  // Heterogeneous multi-driver collective (e.g. Vulkan-Uni GPU + CPU ranks).
  const auto sync_st =
      q_drv.api->synchronize_queue(q_drv.instance, q->drv_queue, kCrossDriverCopyTimeoutNs);
  if (sync_st != MF_BACKEND_SUCCESS) {
    return sync_st;
  }

  auto get_ctx_queue = [&](const MemoryRecord& rec, mf_backend_queue_v1* out_q) -> mf_backend_status_v1 {
    if (rec.driver_index == q->driver_index && rec.native_context == q->native_context) {
      *out_q = q->drv_queue;
      return MF_BACKEND_SUCCESS;
    }
    auto* cptr = inst->contexts.find(rec.native_context);
    if (cptr == nullptr || !(*cptr)) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    return get_or_create_internal_queue(inst->drivers[rec.driver_index], **cptr, out_q);
  };

  std::vector<std::vector<std::uint8_t>> send_stage(R);
  std::vector<std::vector<std::uint8_t>> recv_stage(R);
  std::vector<const std::uint8_t*> send_ptrs(R, nullptr);
  std::vector<std::uint8_t*> recv_ptrs(R, nullptr);

  for (std::size_t r = 0U; r < R; ++r) {
    const auto& sdrv = inst->drivers[send_recs[r]->driver_index];
    mf_backend_queue_v1 sq = 0U;
    const auto qst = get_ctx_queue(*send_recs[r], &sq);
    if (qst != MF_BACKEND_SUCCESS) {
      return qst;
    }
    const auto sst = sdrv.api->synchronize_queue(sdrv.instance, sq, kCrossDriverCopyTimeoutNs);
    if (sst != MF_BACKEND_SUCCESS) {
      return sst;
    }
    if (void* mapped = try_get_mapped_ptr(sdrv, send_recs[r]->drv_memory); mapped != nullptr) {
      send_ptrs[r] = static_cast<const std::uint8_t*>(mapped) + send_offs[r];
    } else {
      send_stage[r].resize(static_cast<std::size_t>(send_bytes));
      mf_backend_copy_v1 d2h{};
      d2h.struct_size = static_cast<std::uint32_t>(sizeof(d2h));
      d2h.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
      d2h.destination = reinterpret_cast<std::uintptr_t>(send_stage[r].data());
      d2h.source = send_recs[r]->drv_memory;
      d2h.source_offset = send_offs[r];
      d2h.byte_count = send_bytes;
      auto cst = sdrv.api->copy(sdrv.instance, sq, &d2h, 0U);
      if (cst != MF_BACKEND_SUCCESS) {
        return cst;
      }
      cst = sdrv.api->synchronize_queue(sdrv.instance, sq, kCrossDriverCopyTimeoutNs);
      if (cst != MF_BACKEND_SUCCESS) {
        return cst;
      }
      send_ptrs[r] = send_stage[r].data();
    }

    const auto& rdrv = inst->drivers[recv_recs[r]->driver_index];
    if (void* mapped = try_get_mapped_ptr(rdrv, recv_recs[r]->drv_memory); mapped != nullptr) {
      recv_ptrs[r] = static_cast<std::uint8_t*>(mapped) + recv_offs[r];
    } else {
      recv_stage[r].resize(static_cast<std::size_t>(recv_bytes));
      recv_ptrs[r] = recv_stage[r].data();
    }
  }

  const auto exec_st = metaflux::backend::execute_host_collective(*desc, send_ptrs, recv_ptrs);
  if (exec_st != MF_BACKEND_SUCCESS) {
    return exec_st;
  }

  for (std::size_t r = 0U; r < R; ++r) {
    if (!recv_stage[r].empty()) {
      const auto& rdrv = inst->drivers[recv_recs[r]->driver_index];
      mf_backend_queue_v1 rq = 0U;
      const auto qst = get_ctx_queue(*recv_recs[r], &rq);
      if (qst != MF_BACKEND_SUCCESS) {
        return qst;
      }
      mf_backend_copy_v1 h2d{};
      h2d.struct_size = static_cast<std::uint32_t>(sizeof(h2d));
      h2d.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
      h2d.destination = recv_recs[r]->drv_memory;
      h2d.destination_offset = recv_offs[r];
      h2d.source = reinterpret_cast<std::uintptr_t>(recv_stage[r].data());
      h2d.byte_count = recv_bytes;
      auto cst = rdrv.api->copy(rdrv.instance, rq, &h2d, 0U);
      if (cst != MF_BACKEND_SUCCESS) {
        return cst;
      }
      cst = rdrv.api->synchronize_queue(rdrv.instance, rq, kCrossDriverCopyTimeoutNs);
      if (cst != MF_BACKEND_SUCCESS) {
        return cst;
      }
    }
  }

  *out_op = inst->comm_ops.emplace(CommOpRecord{false, 0U, 0U, MF_BACKEND_SUCCESS});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_collective_complete(mf_backend_instance_v1 instance,
                                                mf_backend_comm_op_v1 op,
                                                std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst || op == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  CommOpRecord rec{};
  {
    std::unique_lock lock(inst->table_mutex);
    const auto* found = inst->comm_ops.find(op);
    if (found == nullptr) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    rec = *found;
    inst->comm_ops.erase(op);
  }
  if (rec.forwarded) {
    std::shared_lock lock(inst->table_mutex);
    if (rec.driver_index >= inst->drivers.size()) {
      return MF_BACKEND_INTERNAL_ERROR;
    }
    const auto& drv = inst->drivers[rec.driver_index];
    if (drv.comm_ext == nullptr || drv.comm_ext->collective_complete == nullptr) {
      return MF_BACKEND_UNSUPPORTED;
    }
    return drv.comm_ext->collective_complete(drv.instance, rec.drv_op, timeout_ns);
  }
  return rec.status;
}

mf_backend_status_v1 native_watchdog_arm(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                         std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || timeout_ns == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::unique_lock lock(inst->table_mutex);
  auto* q = inst->queues.find(queue);
  if (q == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto& drv = inst->drivers[q->driver_index];
  if (drv.comm_ext != nullptr && drv.comm_ext->watchdog_arm != nullptr) {
    return drv.comm_ext->watchdog_arm(drv.instance, q->drv_queue, timeout_ns);
  }
  q->watchdog_armed_ns = native_monotonic_now_ns();
  q->watchdog_timeout_ns = timeout_ns;
  q->watchdog_state = MF_BACKEND_WATCHDOG_ARMED;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_watchdog_poll(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                          mf_backend_watchdog_status_v1* out_status) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || out_status == nullptr ||
      out_status->struct_size < sizeof(mf_backend_watchdog_status_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::unique_lock lock(inst->table_mutex);
  auto* q = inst->queues.find(queue);
  if (q == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto& drv = inst->drivers[q->driver_index];
  if (drv.comm_ext != nullptr && drv.comm_ext->watchdog_poll != nullptr) {
    return drv.comm_ext->watchdog_poll(drv.instance, q->drv_queue, out_status);
  }
  std::memset(out_status, 0, sizeof(*out_status));
  out_status->struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_watchdog_status_v1));
  const std::uint64_t now_ns = native_monotonic_now_ns();
  const std::uint64_t elapsed =
      (q->watchdog_state != MF_BACKEND_WATCHDOG_DISARMED && now_ns >= q->watchdog_armed_ns)
          ? (now_ns - q->watchdog_armed_ns)
          : 0ULL;
  if (q->watchdog_state == MF_BACKEND_WATCHDOG_ARMED && elapsed >= q->watchdog_timeout_ns) {
    q->watchdog_state = MF_BACKEND_WATCHDOG_EXPIRED;
  }
  out_status->state = q->watchdog_state;
  out_status->error_code =
      (q->watchdog_state == MF_BACKEND_WATCHDOG_EXPIRED) ? MF_BACKEND_TIMEOUT : MF_BACKEND_SUCCESS;
  out_status->elapsed_ns = elapsed;
  out_status->timeout_ns = q->watchdog_timeout_ns;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 native_watchdog_reset(mf_backend_instance_v1 instance,
                                           mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::unique_lock lock(inst->table_mutex);
  auto* q = inst->queues.find(queue);
  if (q == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto& drv = inst->drivers[q->driver_index];
  if (drv.comm_ext != nullptr && drv.comm_ext->watchdog_reset != nullptr) {
    return drv.comm_ext->watchdog_reset(drv.instance, q->drv_queue);
  }
  q->watchdog_state = MF_BACKEND_WATCHDOG_DISARMED;
  q->watchdog_armed_ns = 0ULL;
  q->watchdog_timeout_ns = 0ULL;
  return MF_BACKEND_SUCCESS;
}

const mf_backend_api_v1* mf_backend_get_api_v1(void) {
  static const mf_backend_comm_ext_v1 kCommExt = [] {
    mf_backend_comm_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_COMM_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_comm_ext_v1));
    ext.header.next = nullptr;
    ext.query_comm_caps = &native_query_comm_caps;
    ext.allocate_symmetric_memory = &native_allocate_symmetric_memory;
    ext.export_ipc_memory = &native_export_ipc_memory;
    ext.import_ipc_memory = &native_import_ipc_memory;
    ext.peer_copy = &native_peer_copy;
    ext.collective_issue = &native_collective_issue;
    ext.collective_complete = &native_collective_complete;
    ext.watchdog_arm = &native_watchdog_arm;
    ext.watchdog_poll = &native_watchdog_poll;
    ext.watchdog_reset = &native_watchdog_reset;
    return ext;
  }();

  static const mf_backend_vulkan_uni_ext_v1 kVulkanUniExt = [] {
    mf_backend_vulkan_uni_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_VULKAN_UNI_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_vulkan_uni_ext_v1));
    ext.header.next = &kCommExt;
    ext.query_device_caps = &native_vuni_query_device_caps;
    ext.flush_queue = &native_flush_queue;
    ext.begin_capture = &native_begin_capture;
    ext.end_capture = &native_end_capture;
    ext.replay_graph = &native_replay_graph;
    ext.destroy_graph = &native_destroy_graph;
    ext.import_host_memory = &native_import_host_memory;
    ext.queue_wait_event = &native_queue_wait_event;
    ext.get_memory_info = &native_get_memory_info;
    ext.allocate_host_cached = &native_vuni_allocate_host_cached;
    ext.submit_raw_bda = &native_submit_raw;
    return ext;
  }();

  static const mf_backend_fastpath_ext_v1 kFastpathExt = [] {
    mf_backend_fastpath_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_FASTPATH_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_fastpath_ext_v1));
    ext.header.next = &kVulkanUniExt;
    ext.query_fastpath_caps = &native_query_fastpath_caps;
    ext.allocate_memory_ex = &native_allocate_memory_ex;
    ext.import_host_memory = &native_import_host_memory;
    ext.get_memory_info = &native_get_memory_info;
    ext.create_queue_ex = &native_create_queue_ex;
    ext.flush_queue = &native_flush_queue;
    ext.queue_wait_event = &native_queue_wait_event;
    ext.copy_batch = &native_copy_batch;
    ext.begin_capture = &native_begin_capture;
    ext.end_capture = &native_end_capture;
    ext.replay_graph = &native_replay_graph;
    ext.destroy_graph = &native_destroy_graph;
    ext.submit_raw = &native_submit_raw;
    return ext;
  }();

  static const mf_backend_descriptor_ext_v1 kDescriptor = [] {
    mf_backend_descriptor_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_DESCRIPTOR_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_descriptor_ext_v1));
    ext.header.next = &kFastpathExt;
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
