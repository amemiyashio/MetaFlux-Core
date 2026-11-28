/* Zero-link native execution backend plugin (execution/native).
 * Depends ONLY on contracts/ (MetaFlux::BackendPluginApi) and dlopen.
 * Dynamically loads one or more Layer 2 hardware platform plugins from
 * METAFLUX_NATIVE_PLATFORMS=/path/a.so:/path/b.so, aggregates their devices,
 * translates arguments to each driver's declared argument_format using O(1)
 * flat generation-indexed SlotTables + std::shared_mutex concurrent hot paths,
 * and enforces strict reverse-dependency teardown before dlclose. */
#include "metaflux/backend/api.h"

#include <dlfcn.h>

#include <algorithm>
#include <array>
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
class FlatSlotTable final {
public:
  struct Entry {
    std::uint32_t generation = 1U;
    bool occupied = false;
    T value{};
  };

  std::uint64_t emplace(T val) {
    std::uint32_t idx = 0U;
    if (!free_indices_.empty()) {
      idx = free_indices_.back();
      free_indices_.pop_back();
      auto& e = entries_[idx];
      e.occupied = true;
      e.value = std::move(val);
      return encode(idx, e.generation);
    }
    idx = static_cast<std::uint32_t>(entries_.size());
    entries_.push_back(Entry{1U, true, std::move(val)});
    return encode(idx, 1U);
  }

  T* find(std::uint64_t handle) noexcept {
    if (handle == 0U)
      return nullptr;
    const auto idx1 = static_cast<std::uint32_t>(handle & UINT64_C(0xFFFFFFFF));
    const auto gen = static_cast<std::uint32_t>(handle >> 32U);
    if (idx1 == 0U || (idx1 - 1U) >= entries_.size())
      return nullptr;
    auto& e = entries_[idx1 - 1U];
    return (e.occupied && e.generation == gen) ? &e.value : nullptr;
  }

  const T* find(std::uint64_t handle) const noexcept {
    if (handle == 0U)
      return nullptr;
    const auto idx1 = static_cast<std::uint32_t>(handle & UINT64_C(0xFFFFFFFF));
    const auto gen = static_cast<std::uint32_t>(handle >> 32U);
    if (idx1 == 0U || (idx1 - 1U) >= entries_.size())
      return nullptr;
    const auto& e = entries_[idx1 - 1U];
    return (e.occupied && e.generation == gen) ? &e.value : nullptr;
  }

  bool erase(std::uint64_t handle) noexcept {
    if (handle == 0U)
      return false;
    const auto idx1 = static_cast<std::uint32_t>(handle & UINT64_C(0xFFFFFFFF));
    const auto gen = static_cast<std::uint32_t>(handle >> 32U);
    if (idx1 == 0U || (idx1 - 1U) >= entries_.size())
      return false;
    const std::uint32_t idx = idx1 - 1U;
    auto& e = entries_[idx];
    if (!e.occupied || e.generation != gen)
      return false;
    e.occupied = false;
    e.value = T{};
    e.generation = (e.generation + 1U == 0U) ? 1U : (e.generation + 1U);
    free_indices_.push_back(idx);
    return true;
  }

  template <typename Fn>
  void for_each(Fn&& fn) {
    for (std::uint32_t i = 0U; i < static_cast<std::uint32_t>(entries_.size()); ++i) {
      if (entries_[i].occupied)
        fn(encode(i, entries_[i].generation), entries_[i].value);
    }
  }

  template <typename Pred>
  void erase_if(Pred&& pred) {
    for (std::uint32_t i = 0U; i < static_cast<std::uint32_t>(entries_.size()); ++i) {
      if (entries_[i].occupied && pred(encode(i, entries_[i].generation), entries_[i].value)) {
        entries_[i].occupied = false;
        entries_[i].value = T{};
        entries_[i].generation =
            (entries_[i].generation + 1U == 0U) ? 1U : (entries_[i].generation + 1U);
        free_indices_.push_back(i);
      }
    }
  }

  void clear() noexcept {
    entries_.clear();
    free_indices_.clear();
  }

private:
  static constexpr std::uint64_t encode(std::uint32_t idx, std::uint32_t gen) noexcept {
    return (static_cast<std::uint64_t>(gen) << 32U) | static_cast<std::uint64_t>(idx + 1U);
  }

  std::vector<Entry> entries_;
  std::vector<std::uint32_t> free_indices_;
};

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
  mf_backend_event_v1 drv_event = 0U;
};

struct ModuleRecord {
  std::size_t driver_index = 0U;
  std::uint32_t global_device_index = 0U;
  mf_backend_module_v1 drv_module = 0U;
};

struct NativeInstance {
  std::shared_mutex table_mutex;
  mf_backend_host_api_v1 host_api{};
  std::vector<LoadedDriver> drivers;
  std::vector<DeviceRoute> devices;
  FlatSlotTable<ContextRecord> contexts;
  FlatSlotTable<QueueRecord> queues;
  FlatSlotTable<MemoryRecord> memories;
  FlatSlotTable<EventRecord> events;
  FlatSlotTable<ModuleRecord> modules;

  ~NativeInstance() {
    std::unique_lock lock(table_mutex);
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
    contexts.for_each([this](std::uint64_t, const ContextRecord& ctx) {
      if (ctx.driver_index < drivers.size()) {
        const auto& drv = drivers[ctx.driver_index];
        if (drv.api && drv.api->destroy_context)
          drv.api->destroy_context(drv.instance, ctx.drv_context);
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

  *out_context = inst->contexts.emplace(ContextRecord{route.driver_index, device_index, drv_ctx});
  return MF_BACKEND_SUCCESS;
}

void native_destroy_context(mf_backend_instance_v1 instance, mf_backend_context_v1 context) {
  auto inst = lookup_instance(instance);
  if (!inst || context == 0U)
    return;
  std::unique_lock lock(inst->table_mutex);
  auto* ctx = inst->contexts.find(context);
  if (ctx == nullptr)
    return;
  const auto& drv = inst->drivers[ctx->driver_index];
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
  inst->memories.erase_if([context, &drv](std::uint64_t, const MemoryRecord& m) {
    if (m.native_context != context)
      return false;
    drv.api->free_memory(drv.instance, m.drv_memory);
    return true;
  });
  drv.api->destroy_context(drv.instance, ctx->drv_context);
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
  const auto* ctx = inst->contexts.find(context);
  if (ctx == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[ctx->driver_index];
  mf_backend_queue_v1 drv_q = 0U;
  const auto st = drv.api->create_queue(drv.instance, ctx->drv_context, &drv_q);
  if (st != MF_BACKEND_SUCCESS || drv_q == 0U)
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_INTERNAL_ERROR;
  *out_queue = inst->queues.emplace(QueueRecord{ctx->driver_index, context, drv_q});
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
  const auto* ctx = inst->contexts.find(context);
  if (ctx == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[ctx->driver_index];
  mf_backend_memory_v1 drv_mem = 0U;
  const auto st =
      drv.api->allocate_memory(drv.instance, ctx->drv_context, byte_count, alignment, &drv_mem);
  if (st != MF_BACKEND_SUCCESS || drv_mem == 0U)
    return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_OUT_OF_MEMORY;
  *out_memory =
      inst->memories.emplace(MemoryRecord{ctx->driver_index, context, drv_mem, byte_count});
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
  if (!host_dst) {
    const auto* dst = inst->memories.find(copy->destination);
    if (dst == nullptr || dst->driver_index != drv_idx)
      return MF_BACKEND_INVALID_ARGUMENT;
    fwd.destination = dst->drv_memory;
  }
  if (!host_src) {
    const auto* src = inst->memories.find(copy->source);
    if (src == nullptr || src->driver_index != drv_idx)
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
  const auto* ctx = inst->contexts.find(context);
  if (ctx == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto& drv = inst->drivers[ctx->driver_index];
  mf_backend_event_v1 drv_ev = 0U;
  if (drv.has_events) {
    const auto st = drv.api->create_event(drv.instance, ctx->drv_context, &drv_ev);
    if (st != MF_BACKEND_SUCCESS || drv_ev == 0U)
      return st != MF_BACKEND_SUCCESS ? st : MF_BACKEND_INTERNAL_ERROR;
  }
  *out_event = inst->events.emplace(EventRecord{ctx->driver_index, context, drv_ev});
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
