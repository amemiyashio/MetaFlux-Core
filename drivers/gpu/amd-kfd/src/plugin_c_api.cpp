/* Pure-hardware AMD KFD dynamic backend plugin exporting mf_backend_api_v1.
 * Depends strictly on MetaFlux::ExecutionAmdKfd and MetaFlux::BackendPluginApi
 * (zero compute.* or runtime.* coupling). */
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/queue.hpp"
#include "metaflux/backend/api.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

namespace kfd = metaflux::backend::amdgpu_rdna3_kfd_direct;

constexpr std::uint64_t kCapabilities =
    MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS;
constexpr std::size_t kPackedArgRecordSize = 48U;
constexpr std::size_t kPackedArgSizeOffset = 8U;
constexpr std::size_t kPackedArgValueOffset = 24U;
constexpr std::uint32_t kPackedArgKindBuffer = 1U;
constexpr std::uint64_t kDefaultTimeoutNs = UINT64_C(5000000000);
constexpr char kHsacoEnvelopeMagic[8] = {'M', 'F', 'H', 'S', 'A', 'C', 'O', '\0'};

struct ContextRecord {
  std::uint32_t device_index = 0U;
  std::unique_ptr<kfd::KfdDevice> device;
  std::unique_ptr<kfd::KfdMemoryPool> pool;
};

struct QueueRecord {
  mf_backend_context_v1 context_id = 0U;
  std::unique_ptr<kfd::KfdQueue> queue;
  std::unique_ptr<kfd::KfdFence> sync_fence;
  kfd::KfdFence* last_fence = nullptr;
  bool armed = false;
};

struct MemoryRecord {
  mf_backend_context_v1 context_id = 0U;
  std::shared_ptr<kfd::KfdBuffer> buffer;
  std::uint64_t byte_count = 0U;
};

struct EventRecord {
  mf_backend_context_v1 context_id = 0U;
  std::unique_ptr<kfd::KfdFence> fence;
  bool armed = false;
};

struct ModuleRecord {
  std::uint32_t device_index = 0U;
  mf_backend_context_v1 context_id = 0U;
  std::shared_ptr<kfd::KfdKernel> kernel;
};

struct AmdKfdInstance {
  std::mutex mutex;
  std::vector<kfd::GpuDeviceInfo> devices;
  std::uint64_t next_handle = 1U;
  std::unordered_map<mf_backend_context_v1, std::unique_ptr<ContextRecord>> contexts;
  std::unordered_map<mf_backend_queue_v1, std::unique_ptr<QueueRecord>> queues;
  std::unordered_map<mf_backend_memory_v1, MemoryRecord> memories;
  std::unordered_map<mf_backend_event_v1, std::unique_ptr<EventRecord>> events;
  std::unordered_map<mf_backend_module_v1, ModuleRecord> modules;

  ~AmdKfdInstance() {
    std::lock_guard lock(mutex);
    events.clear();
    queues.clear();
    modules.clear();
    memories.clear();
    for (auto& [cid, crec] : contexts) {
      if (crec && crec->pool)
        crec->pool->shutdown();
      if (crec && crec->device)
        crec->device->shutdown();
    }
    contexts.clear();
  }
};

std::mutex g_registry_mutex;
std::uint64_t g_next_instance_id = 1U;
std::unordered_map<mf_backend_instance_v1, std::shared_ptr<AmdKfdInstance>> g_instances;

std::shared_ptr<AmdKfdInstance> lookup_instance(mf_backend_instance_v1 id) {
  std::lock_guard lock(g_registry_mutex);
  const auto it = g_instances.find(id);
  return it != g_instances.end() ? it->second : nullptr;
}

void align_vec(std::vector<std::uint8_t>& buf, std::size_t align) {
  while ((buf.size() % align) != 0U)
    buf.push_back(0U);
}

void append_raw(std::vector<std::uint8_t>& buf, const void* src, std::size_t len) {
  const auto* bytes = static_cast<const std::uint8_t*>(src);
  buf.insert(buf.end(), bytes, bytes + len);
}

extern "C" {

mf_backend_status_v1 amd_kfd_create_instance(const mf_backend_host_api_v1* host_api,
                                             mf_backend_instance_v1* out_instance) {
  if (host_api == nullptr || out_instance == nullptr ||
      host_api->abi_version != MF_BACKEND_ABI_VERSION_1 ||
      host_api->struct_size < sizeof(mf_backend_host_api_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_instance = 0U;
  try {
    auto inst = std::make_shared<AmdKfdInstance>();
    inst->devices = kfd::KfdDevice::enumerate_devices();
    std::lock_guard lock(g_registry_mutex);
    const mf_backend_instance_v1 id = g_next_instance_id++;
    g_instances.emplace(id, std::move(inst));
    *out_instance = id;
    return MF_BACKEND_SUCCESS;
  } catch (...) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }
}

void amd_kfd_destroy_instance(mf_backend_instance_v1 instance) {
  std::shared_ptr<AmdKfdInstance> owned;
  {
    std::lock_guard lock(g_registry_mutex);
    const auto it = g_instances.find(instance);
    if (it == g_instances.end())
      return;
    owned = std::move(it->second);
    g_instances.erase(it);
  }
}

mf_backend_status_v1 amd_kfd_enumerate_devices(mf_backend_instance_v1 instance,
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
    const auto& src = inst->devices[i];
    auto& dst = devices[i];
    std::memset(&dst, 0, sizeof(dst));
    dst.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_device_info_v1));
    dst.backend_device_index = i;
    dst.capability_bits = kCapabilities;
    dst.memory_capacity_bytes = src.vram_size_bytes + src.sys_mem_size_bytes;
    dst.virtual_compute_capability = 1103U;
    dst.numa_node = src.node_id;
    const std::string label = src.name.empty() ? "AMD KFD GPU" : src.name;
    const std::size_t n = std::min(label.size(), sizeof(dst.display_name) - 1U);
    std::memcpy(dst.display_name, label.data(), n);
  }
  *inout_count = to_write;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 amd_kfd_create_context(mf_backend_instance_v1 instance,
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

  auto crec = std::make_unique<ContextRecord>();
  crec->device_index = device_index;
  crec->device = std::make_unique<kfd::KfdDevice>();
  if (crec->device->initialize(inst->devices[device_index].gpu_id) != kfd::AmdgpuStatus::Success) {
    return MF_BACKEND_DEVICE_LOST;
  }
  crec->pool = std::make_unique<kfd::KfdMemoryPool>();
  if (crec->pool->initialize(*crec->device) != kfd::AmdgpuStatus::Success) {
    crec->device->shutdown();
    return MF_BACKEND_OUT_OF_MEMORY;
  }
  const mf_backend_context_v1 id = inst->next_handle++;
  inst->contexts.emplace(id, std::move(crec));
  *out_context = id;
  return MF_BACKEND_SUCCESS;
}

void amd_kfd_destroy_context(mf_backend_instance_v1 instance, mf_backend_context_v1 context) {
  auto inst = lookup_instance(instance);
  if (!inst || context == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  const auto it = inst->contexts.find(context);
  if (it == inst->contexts.end())
    return;
  for (auto e = inst->events.begin(); e != inst->events.end();) {
    if (e->second->context_id == context)
      e = inst->events.erase(e);
    else
      ++e;
  }
  for (auto q = inst->queues.begin(); q != inst->queues.end();) {
    if (q->second->context_id == context)
      q = inst->queues.erase(q);
    else
      ++q;
  }
  for (auto m = inst->modules.begin(); m != inst->modules.end();) {
    if (m->second.context_id == context)
      m = inst->modules.erase(m);
    else
      ++m;
  }
  for (auto mem = inst->memories.begin(); mem != inst->memories.end();) {
    if (mem->second.context_id == context)
      mem = inst->memories.erase(mem);
    else
      ++mem;
  }
  if (it->second->pool)
    it->second->pool->shutdown();
  if (it->second->device)
    it->second->device->shutdown();
  inst->contexts.erase(it);
}

mf_backend_status_v1 amd_kfd_create_queue(mf_backend_instance_v1 instance,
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
  auto qrec = std::make_unique<QueueRecord>();
  qrec->context_id = context;
  qrec->queue = std::make_unique<kfd::KfdQueue>();
  if (qrec->queue->initialize(*c_it->second->device, *c_it->second->pool) !=
      kfd::AmdgpuStatus::Success) {
    return MF_BACKEND_INTERNAL_ERROR;
  }
  qrec->sync_fence = std::make_unique<kfd::KfdFence>(*c_it->second->pool);
  qrec->sync_fence->reset(0);
  const mf_backend_queue_v1 id = inst->next_handle++;
  inst->queues.emplace(id, std::move(qrec));
  *out_queue = id;
  return MF_BACKEND_SUCCESS;
}

void amd_kfd_destroy_queue(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  inst->queues.erase(queue);
}

mf_backend_status_v1 amd_kfd_allocate_memory(mf_backend_instance_v1 instance,
                                             mf_backend_context_v1 context,
                                             std::uint64_t byte_count, std::uint64_t alignment,
                                             mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || byte_count == 0ULL)
    return MF_BACKEND_INVALID_ARGUMENT;
  if (alignment != 0U && (alignment & (alignment - 1U)) != 0U)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_memory = 0U;
  std::lock_guard lock(inst->mutex);
  const auto c_it = inst->contexts.find(context);
  if (c_it == inst->contexts.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  auto buf = c_it->second->pool->allocate_shared_host(static_cast<std::size_t>(byte_count));
  if (!buf || !buf->is_valid() || buf->cpu_ptr() == nullptr)
    return MF_BACKEND_OUT_OF_MEMORY;
  const mf_backend_memory_v1 id = inst->next_handle++;
  inst->memories.emplace(id, MemoryRecord{context, std::move(buf), byte_count});
  *out_memory = id;
  return MF_BACKEND_SUCCESS;
}

void amd_kfd_free_memory(mf_backend_instance_v1 instance, mf_backend_memory_v1 memory) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  inst->memories.erase(memory);
}

mf_backend_status_v1 amd_kfd_load_module(mf_backend_instance_v1 instance,
                                         std::uint32_t device_index,
                                         const std::uint8_t* artifact_bytes,
                                         std::uint64_t artifact_size,
                                         mf_backend_module_v1* out_module) {
  auto inst = lookup_instance(instance);
  if (!inst || out_module == nullptr || artifact_bytes == nullptr || artifact_size < 12ULL)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_module = 0U;
  if (std::memcmp(artifact_bytes, kHsacoEnvelopeMagic, sizeof(kHsacoEnvelopeMagic)) != 0)
    return MF_BACKEND_COMPILATION_FAILED;

  std::uint32_t name_len = 0U;
  std::memcpy(&name_len, artifact_bytes + 8U, sizeof(name_len));
  if (name_len == 0U || name_len > 256U ||
      static_cast<std::uint64_t>(12U) + name_len >= artifact_size) {
    return MF_BACKEND_COMPILATION_FAILED;
  }
  const std::string symbol_name(reinterpret_cast<const char*>(artifact_bytes + 12U), name_len);
  const std::uint8_t* elf_bytes = artifact_bytes + 12U + name_len;
  const std::size_t elf_size = static_cast<std::size_t>(artifact_size - 12U - name_len);

  std::lock_guard lock(inst->mutex);
  if (inst->devices.empty())
    return MF_BACKEND_UNSUPPORTED;
  if (device_index >= inst->devices.size())
    return MF_BACKEND_INVALID_ARGUMENT;

  mf_backend_context_v1 ctx_id = 0U;
  ContextRecord* crec = nullptr;
  for (auto& [cid, rec] : inst->contexts) {
    if (rec && rec->device_index == device_index) {
      ctx_id = cid;
      crec = rec.get();
      break;
    }
  }
  if (crec == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  auto kernel = std::make_shared<kfd::KfdKernel>();
  if (kernel->load_from_memory(*crec->device, elf_bytes, elf_size, symbol_name) !=
          kfd::AmdgpuStatus::Success ||
      !kernel->is_valid()) {
    return MF_BACKEND_COMPILATION_FAILED;
  }
  const mf_backend_module_v1 id = inst->next_handle++;
  inst->modules.emplace(id, ModuleRecord{device_index, ctx_id, std::move(kernel)});
  *out_module = id;
  return MF_BACKEND_SUCCESS;
}

void amd_kfd_unload_module(mf_backend_instance_v1 instance, mf_backend_module_v1 module) {
  auto inst = lookup_instance(instance);
  if (!inst || module == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  inst->modules.erase(module);
}

mf_backend_status_v1 amd_kfd_copy(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                  const mf_backend_copy_v1* copy,
                                  mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || copy == nullptr || copy->struct_size < sizeof(mf_backend_copy_v1) ||
      copy->byte_count == 0ULL || copy->destination == 0U || copy->source == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  constexpr std::uint32_t kKnownFlags =
      MF_BACKEND_COPY_FLAG_HOST_SOURCE | MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  if ((copy->flags & ~kKnownFlags) != 0U || copy->flags == kKnownFlags)
    return MF_BACKEND_INVALID_ARGUMENT;

  std::lock_guard lock(inst->mutex);
  const auto q_it = inst->queues.find(queue);
  if (q_it == inst->queues.end())
    return MF_BACKEND_INVALID_ARGUMENT;

  EventRecord* ev = nullptr;
  if (completion_event != 0U) {
    const auto e_it = inst->events.find(completion_event);
    if (e_it == inst->events.end() || e_it->second->context_id != q_it->second->context_id)
      return MF_BACKEND_INVALID_ARGUMENT;
    ev = e_it->second.get();
  }

  const bool host_src = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_SOURCE) != 0U;
  const bool host_dst = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_DESTINATION) != 0U;
  const auto dst_it = host_dst ? inst->memories.end() : inst->memories.find(copy->destination);
  const auto src_it = host_src ? inst->memories.end() : inst->memories.find(copy->source);
  const bool dst_is_dev = dst_it != inst->memories.end();
  const bool src_is_dev = src_it != inst->memories.end();
  if (!dst_is_dev && !src_is_dev)
    return MF_BACKEND_INVALID_ARGUMENT;
  if (dst_is_dev && (copy->destination_offset > dst_it->second.byte_count ||
                     copy->byte_count > dst_it->second.byte_count - copy->destination_offset)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (src_is_dev && (copy->source_offset > src_it->second.byte_count ||
                     copy->byte_count > src_it->second.byte_count - copy->source_offset)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  auto* dst_ptr = dst_is_dev
                      ? (static_cast<std::uint8_t*>(dst_it->second.buffer->cpu_ptr()) +
                         copy->destination_offset)
                      : (reinterpret_cast<std::uint8_t*>(
                             static_cast<std::uintptr_t>(copy->destination)) +
                         copy->destination_offset);
  const auto* src_ptr =
      src_is_dev
          ? (static_cast<const std::uint8_t*>(src_it->second.buffer->cpu_ptr()) +
             copy->source_offset)
          : (reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(copy->source)) +
             copy->source_offset);
  std::memmove(dst_ptr, src_ptr, static_cast<std::size_t>(copy->byte_count));
  if (ev != nullptr && ev->fence != nullptr) {
    ev->fence->reset(0);
    ev->armed = true;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 amd_kfd_submit(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                    const mf_backend_launch_v1* launch,
                                    mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || launch == nullptr || launch->struct_size < sizeof(mf_backend_launch_v1) ||
      launch->module == 0U || launch->grid[0] == 0U || launch->grid[1] == 0U ||
      launch->grid[2] == 0U || launch->block[0] == 0U || launch->block[1] == 0U ||
      launch->block[2] == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (launch->argument_size > 0U &&
      (launch->argument_bytes == nullptr || (launch->argument_size % kPackedArgRecordSize) != 0U)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  std::lock_guard lock(inst->mutex);
  const auto q_it = inst->queues.find(queue);
  const auto m_it = inst->modules.find(launch->module);
  if (q_it == inst->queues.end() || m_it == inst->modules.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto c_it = inst->contexts.find(q_it->second->context_id);
  if (c_it == inst->contexts.end())
    return MF_BACKEND_INVALID_ARGUMENT;

  kfd::KfdFence* target_fence = q_it->second->sync_fence.get();
  if (completion_event != 0U) {
    const auto e_it = inst->events.find(completion_event);
    if (e_it == inst->events.end() || e_it->second->context_id != q_it->second->context_id)
      return MF_BACKEND_INVALID_ARGUMENT;
    target_fence = e_it->second->fence.get();
    e_it->second->armed = true;
  }

  std::vector<std::uint8_t> packed_kargs;
  const std::size_t arg_count = static_cast<std::size_t>(launch->argument_size / kPackedArgRecordSize);
  for (std::size_t i = 0U; i < arg_count; ++i) {
    const std::uint8_t* rec = launch->argument_bytes + i * kPackedArgRecordSize;
    std::uint32_t kind = 0U;
    std::uint32_t size_bytes = 0U;
    std::uint64_t val = 0U;
    std::memcpy(&kind, rec, sizeof(kind));
    std::memcpy(&size_bytes, rec + kPackedArgSizeOffset, sizeof(size_bytes));
    std::memcpy(&val, rec + kPackedArgValueOffset, sizeof(val));
    if (kind == kPackedArgKindBuffer) {
      const auto mem_it = inst->memories.find(val);
      if (mem_it == inst->memories.end())
        return MF_BACKEND_INVALID_ARGUMENT;
      const std::uint64_t gpu_va = mem_it->second.buffer->gpu_va();
      align_vec(packed_kargs, 8U);
      append_raw(packed_kargs, &gpu_va, sizeof(gpu_va));
    } else {
      const std::size_t sz = (size_bytes == 8U) ? 8U : 4U;
      align_vec(packed_kargs, sz);
      if (sz == 8U) {
        append_raw(packed_kargs, &val, sizeof(val));
      } else {
        const auto v32 = static_cast<std::uint32_t>(val);
        append_raw(packed_kargs, &v32, sizeof(v32));
      }
    }
  }

  const auto& kernel = *m_it->second.kernel;
  const std::size_t alloc_size =
      std::max<std::size_t>(packed_kargs.size(), kernel.kernarg_segment_size());
  std::uint64_t karg_gpu_va = 0U;
  if (alloc_size > 0U) {
    const auto alloc = c_it->second->pool->allocate_kernarg_raw(alloc_size);
    if (!alloc.is_valid())
      return MF_BACKEND_OUT_OF_MEMORY;
    std::memset(alloc.cpu_ptr, 0, alloc_size);
    if (!packed_kargs.empty())
      std::memcpy(alloc.cpu_ptr, packed_kargs.data(), packed_kargs.size());
    karg_gpu_va = alloc.gpu_va;
  }

  target_fence->reset(1);
  const std::uint32_t aql_gx = launch->grid[0] * launch->block[0];
  const std::uint32_t aql_gy = launch->grid[1] * launch->block[1];
  const std::uint32_t aql_gz = launch->grid[2] * launch->block[2];
  const auto dispatch_id = q_it->second->queue->submit_kernel(
      kernel, karg_gpu_va, aql_gx, aql_gy, aql_gz,
      static_cast<std::uint16_t>(launch->block[0]), static_cast<std::uint16_t>(launch->block[1]),
      static_cast<std::uint16_t>(launch->block[2]), target_fence, kfd::AqlCoherenceScope::System,
      true, true);
  if (dispatch_id == 0U)
    return MF_BACKEND_DEVICE_LOST;

  q_it->second->last_fence = target_fence;
  q_it->second->armed = true;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 amd_kfd_create_event(mf_backend_instance_v1 instance,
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
  auto erec = std::make_unique<EventRecord>();
  erec->context_id = context;
  erec->fence = std::make_unique<kfd::KfdFence>(*c_it->second->pool);
  erec->fence->reset(0);
  const mf_backend_event_v1 id = inst->next_handle++;
  inst->events.emplace(id, std::move(erec));
  *out_event = id;
  return MF_BACKEND_SUCCESS;
}

void amd_kfd_destroy_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event) {
  auto inst = lookup_instance(instance);
  if (!inst || event == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  const auto it = inst->events.find(event);
  if (it == inst->events.end())
    return;
  for (auto& [qid, qrec] : inst->queues) {
    if (qrec && qrec->last_fence == it->second->fence.get()) {
      qrec->last_fence = nullptr;
      qrec->armed = false;
    }
  }
  inst->events.erase(it);
}

mf_backend_status_v1 amd_kfd_query_event(mf_backend_instance_v1 instance,
                                         mf_backend_event_v1 event, std::uint32_t* out_complete) {
  auto inst = lookup_instance(instance);
  if (!inst || out_complete == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::lock_guard lock(inst->mutex);
  const auto it = inst->events.find(event);
  if (it == inst->events.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_complete = (it->second->fence->read_value() == 0) ? 1U : 0U;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 amd_kfd_wait_event(mf_backend_instance_v1 instance,
                                        mf_backend_event_v1 event, std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::lock_guard lock(inst->mutex);
  const auto it = inst->events.find(event);
  if (it == inst->events.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto timeout = std::chrono::nanoseconds(timeout_ns > 0U ? timeout_ns : kDefaultTimeoutNs);
  return it->second->fence->wait_equal(0, timeout) ? MF_BACKEND_SUCCESS : MF_BACKEND_TIMEOUT;
}

mf_backend_status_v1 amd_kfd_synchronize_queue(mf_backend_instance_v1 instance,
                                               mf_backend_queue_v1 queue,
                                               std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::lock_guard lock(inst->mutex);
  const auto it = inst->queues.find(queue);
  if (it == inst->queues.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  if (!it->second->armed || it->second->last_fence == nullptr)
    return MF_BACKEND_SUCCESS;
  const auto timeout = std::chrono::nanoseconds(timeout_ns > 0U ? timeout_ns : kDefaultTimeoutNs);
  const bool ok = it->second->last_fence->wait_equal(0, timeout);
  if (ok)
    it->second->armed = false;
  return ok ? MF_BACKEND_SUCCESS : MF_BACKEND_TIMEOUT;
}

const mf_backend_api_v1* mf_backend_get_api_v1(void) {
  static const mf_backend_descriptor_ext_v1 kDescriptor = [] {
    mf_backend_descriptor_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_DESCRIPTOR_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_descriptor_ext_v1));
    ext.header.next = nullptr;
    ext.backend_class = MF_BACKEND_CLASS_NATIVE_HARDWARE;
    ext.argument_format = MF_BACKEND_ARG_FORMAT_PACKED_48B;
    ext.artifact_formats = MF_BACKEND_ARTIFACT_AMD_HSACO;
    ext.device_kind = MF_BACKEND_DEVICE_KIND_GPU;
    ext.target_arch = MF_BACKEND_ARCH_AMD_RDNA3;
    constexpr char kId[] = "amd-kfd";
    std::memcpy(ext.backend_id, kId, sizeof(kId) - 1U);
    return ext;
  }();
  static const mf_backend_api_v1 kApi = [] {
    mf_backend_api_v1 table = {};
    table.header.abi_version = MF_BACKEND_ABI_VERSION_1;
    table.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_api_v1));
    table.header.capabilities = kCapabilities;
    table.header.extensions = &kDescriptor;
    table.create_instance = &amd_kfd_create_instance;
    table.destroy_instance = &amd_kfd_destroy_instance;
    table.enumerate_devices = &amd_kfd_enumerate_devices;
    table.load_module = &amd_kfd_load_module;
    table.unload_module = &amd_kfd_unload_module;
    table.create_context = &amd_kfd_create_context;
    table.destroy_context = &amd_kfd_destroy_context;
    table.create_queue = &amd_kfd_create_queue;
    table.destroy_queue = &amd_kfd_destroy_queue;
    table.allocate_memory = &amd_kfd_allocate_memory;
    table.free_memory = &amd_kfd_free_memory;
    table.submit = &amd_kfd_submit;
    table.copy = &amd_kfd_copy;
    table.create_event = &amd_kfd_create_event;
    table.destroy_event = &amd_kfd_destroy_event;
    table.query_event = &amd_kfd_query_event;
    table.wait_event = &amd_kfd_wait_event;
    table.synchronize_queue = &amd_kfd_synchronize_queue;
    return table;
  }();
  return &kApi;
}

} // extern "C"

} // namespace
