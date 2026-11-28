#include "metaflux/platform/vulkan_uni.h"

#include "uni_device.hpp"
#include "uni_memory.hpp"
#include "uni_pipeline.hpp"
#include "uni_queue.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace {

namespace vu = metaflux::platform::vulkan_uni;

constexpr std::uint64_t kCapabilities = MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY |
                                        MF_BACKEND_CAP_EVENTS | MF_BACKEND_CAP_METRICS;
constexpr std::size_t kPackedArgRecordSize = 48U;
constexpr std::uint64_t kDefaultTimeoutNs = UINT64_C(10000000000);
// For large D2H reads from non-cached write-combining ReBAR VRAM, DMA via
// HOST_CACHED staging avoids slow WC scalar CPU reads (~0.4 GB/s -> 15+ GB/s).
constexpr VkDeviceSize kCachedReadbackThreshold = 256ULL * 1024ULL;

struct ContextRecord {
  std::uint32_t device_index = 0U;
  std::unique_ptr<vu::UniDevice> device;
  std::unique_ptr<vu::UniMemoryPool> memory_pool;

  ~ContextRecord() {
    if (memory_pool) {
      memory_pool->destroy_all();
      memory_pool.reset();
    }
    device.reset();
  }
};

struct QueueRecord {
  mf_backend_context_v1 context_id = 0U;
  std::unique_ptr<vu::UniQueue> queue;
};

struct MemoryRecord {
  mf_backend_context_v1 context_id = 0U;
  vu::UniAllocation alloc{};
  std::uint64_t byte_count = 0U;
};

struct EventRecord {
  mf_backend_context_v1 context_id = 0U;
  mf_backend_queue_v1 queue_id = 0U;
  std::uint64_t timeline = 0U;
};

struct ModuleRecord {
  mf_backend_context_v1 context_id = 0U;
  std::uint32_t device_index = 0U;
  std::unique_ptr<vu::UniPipeline> pipeline;
};

struct VulkanUniInstance {
  std::mutex mutex;
  std::shared_ptr<vu::UniInstance> uni;
  std::uint64_t next_handle = 1U;
  std::unordered_map<mf_backend_context_v1, std::unique_ptr<ContextRecord>> contexts;
  std::unordered_map<mf_backend_queue_v1, std::unique_ptr<QueueRecord>> queues;
  std::unordered_map<mf_backend_memory_v1, MemoryRecord> memories;
  std::unordered_map<mf_backend_event_v1, std::unique_ptr<EventRecord>> events;
  std::unordered_map<mf_backend_module_v1, std::unique_ptr<ModuleRecord>> modules;

  ~VulkanUniInstance() {
    std::lock_guard lock(mutex);
    events.clear();
    queues.clear();
    modules.clear();
    for (auto& [mid, mrec] : memories) {
      const auto c_it = contexts.find(mrec.context_id);
      if (c_it != contexts.end() && c_it->second && c_it->second->memory_pool) {
        c_it->second->memory_pool->free(mrec.alloc);
      }
    }
    memories.clear();
    contexts.clear();
    uni.reset();
  }
};

std::mutex g_registry_mutex;
std::uint64_t g_next_instance_id = 1U;
std::unordered_map<mf_backend_instance_v1, std::shared_ptr<VulkanUniInstance>> g_instances;

std::shared_ptr<VulkanUniInstance> lookup_instance(mf_backend_instance_v1 id) {
  std::lock_guard lock(g_registry_mutex);
  const auto it = g_instances.find(id);
  return it != g_instances.end() ? it->second : nullptr;
}

mf_backend_status_v1 copy_via_staging_h2d(vu::UniQueue& queue, vu::UniMemoryPool& pool,
                                          const std::uint8_t* host_src, const vu::UniAllocation& dst,
                                          VkDeviceSize dst_off, VkDeviceSize total_bytes) noexcept {
  vu::StagingBuffer staging{};
  const VkDeviceSize chunk_cap = std::min<VkDeviceSize>(total_bytes, 16ULL * 1024ULL * 1024ULL);
  const auto st = pool.ensure_staging(chunk_cap, staging);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }

  VkDeviceSize copied = 0U;
  while (copied < total_bytes) {
    const VkDeviceSize chunk = std::min(total_bytes - copied, staging.size);
    std::memcpy(staging.mapped, host_src + copied, static_cast<std::size_t>(chunk));
    std::uint64_t tl = 0U;
    const auto rec_st = queue.record_buffer_copy(staging.buffer, 0U, dst.buffer,
                                                 dst.offset + dst_off + copied, chunk, &tl);
    if (rec_st != MF_BACKEND_SUCCESS) {
      return rec_st;
    }
    const auto wait_st = queue.wait_timeline(tl, kDefaultTimeoutNs);
    if (wait_st != MF_BACKEND_SUCCESS) {
      return wait_st;
    }
    copied += chunk;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 copy_via_staging_d2h(vu::UniQueue& queue, vu::UniMemoryPool& pool,
                                          const vu::UniAllocation& src, VkDeviceSize src_off,
                                          std::uint8_t* host_dst,
                                          VkDeviceSize total_bytes) noexcept {
  vu::StagingBuffer staging{};
  const VkDeviceSize chunk_cap = std::min<VkDeviceSize>(total_bytes, 16ULL * 1024ULL * 1024ULL);
  const auto st = pool.ensure_staging(chunk_cap, staging);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }

  VkDeviceSize copied = 0U;
  while (copied < total_bytes) {
    const VkDeviceSize chunk = std::min(total_bytes - copied, staging.size);
    std::uint64_t tl = 0U;
    const auto rec_st = queue.record_buffer_copy(src.buffer, src.offset + src_off + copied,
                                                 staging.buffer, 0U, chunk, &tl);
    if (rec_st != MF_BACKEND_SUCCESS) {
      return rec_st;
    }
    const auto wait_st = queue.wait_timeline(tl, kDefaultTimeoutNs);
    if (wait_st != MF_BACKEND_SUCCESS) {
      return wait_st;
    }
    std::memcpy(host_dst + copied, staging.mapped, static_cast<std::size_t>(chunk));
    copied += chunk;
  }
  return MF_BACKEND_SUCCESS;
}

extern "C" {

mf_backend_status_v1 vuni_create_instance(const mf_backend_host_api_v1* host_api,
                                          mf_backend_instance_v1* out_instance) {
  if (host_api == nullptr || out_instance == nullptr ||
      host_api->abi_version != MF_BACKEND_ABI_VERSION_1 ||
      host_api->struct_size < sizeof(mf_backend_host_api_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_instance = 0U;
  try {
    auto inst = std::make_shared<VulkanUniInstance>();
    auto uni = std::make_shared<vu::UniInstance>();
    if (uni->initialize(nullptr)) {
      inst->uni = std::move(uni);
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

void vuni_destroy_instance(mf_backend_instance_v1 instance) {
  std::shared_ptr<VulkanUniInstance> owned;
  {
    std::lock_guard lock(g_registry_mutex);
    const auto it = g_instances.find(instance);
    if (it == g_instances.end()) {
      return;
    }
    owned = std::move(it->second);
    g_instances.erase(it);
  }
}

mf_backend_status_v1 vuni_enumerate_devices(mf_backend_instance_v1 instance,
                                            std::uint32_t* inout_count,
                                            mf_backend_device_info_v1* devices) {
  auto inst = lookup_instance(instance);
  if (!inst || inout_count == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  const std::uint32_t total =
      inst->uni ? static_cast<std::uint32_t>(inst->uni->devices().size()) : 0U;
  if (devices == nullptr) {
    *inout_count = total;
    return MF_BACKEND_SUCCESS;
  }
  const std::uint32_t to_write = std::min(total, *inout_count);
  for (std::uint32_t i = 0U; i < to_write; ++i) {
    const auto& src = inst->uni->devices()[i];
    auto& dst = devices[i];
    std::memset(&dst, 0, sizeof(dst));
    dst.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_device_info_v1));
    dst.backend_device_index = i;
    dst.capability_bits = kCapabilities;
    dst.memory_capacity_bytes = src.caps.device_local_bytes;
    const std::uint32_t api_maj = VK_API_VERSION_MAJOR(src.caps.api_version);
    const std::uint32_t api_min = VK_API_VERSION_MINOR(src.caps.api_version);
    dst.virtual_compute_capability = api_maj * 100U + api_min * 10U;
    std::memcpy(dst.backend_uuid, src.device_uuid.data(), sizeof(dst.backend_uuid));
    const std::size_t n = std::min(src.name.size(), sizeof(dst.display_name) - 1U);
    std::memcpy(dst.display_name, src.name.data(), n);
  }
  *inout_count = to_write;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_query_device_caps(mf_backend_instance_v1 instance,
                                            std::uint32_t device_index,
                                            mf_backend_vulkan_uni_device_caps_v1* out_caps) {
  auto inst = lookup_instance(instance);
  if (!inst || out_caps == nullptr ||
      out_caps->struct_size < sizeof(mf_backend_vulkan_uni_device_caps_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  if (!inst->uni || inst->uni->devices().empty()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (device_index >= inst->uni->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_caps = inst->uni->devices()[device_index].caps;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_create_context(mf_backend_instance_v1 instance, std::uint32_t device_index,
                                         mf_backend_context_v1* out_context) {
  auto inst = lookup_instance(instance);
  if (!inst || out_context == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_context = 0U;
  std::lock_guard lock(inst->mutex);
  if (!inst->uni || inst->uni->devices().empty()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (device_index >= inst->uni->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  auto crec = std::make_unique<ContextRecord>();
  crec->device_index = device_index;
  crec->device = std::make_unique<vu::UniDevice>(inst->uni, device_index);
  const auto st = crec->device->initialize();
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  crec->memory_pool = std::make_unique<vu::UniMemoryPool>(*crec->device);

  const mf_backend_context_v1 id = inst->next_handle++;
  inst->contexts.emplace(id, std::move(crec));
  *out_context = id;
  return MF_BACKEND_SUCCESS;
}

void vuni_destroy_context(mf_backend_instance_v1 instance, mf_backend_context_v1 context) {
  auto inst = lookup_instance(instance);
  if (!inst || context == 0U) {
    return;
  }
  std::lock_guard lock(inst->mutex);
  const auto c_it = inst->contexts.find(context);
  if (c_it == inst->contexts.end()) {
    return;
  }
  for (auto it = inst->events.begin(); it != inst->events.end();) {
    if (it->second->context_id == context) {
      it = inst->events.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = inst->queues.begin(); it != inst->queues.end();) {
    if (it->second->context_id == context) {
      it = inst->queues.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = inst->modules.begin(); it != inst->modules.end();) {
    if (it->second->context_id == context) {
      it = inst->modules.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = inst->memories.begin(); it != inst->memories.end();) {
    if (it->second.context_id == context) {
      if (c_it->second && c_it->second->memory_pool) {
        c_it->second->memory_pool->free(it->second.alloc);
      }
      it = inst->memories.erase(it);
    } else {
      ++it;
    }
  }
  inst->contexts.erase(c_it);
}

mf_backend_status_v1 vuni_create_queue(mf_backend_instance_v1 instance,
                                       mf_backend_context_v1 context,
                                       mf_backend_queue_v1* out_queue) {
  auto inst = lookup_instance(instance);
  if (!inst || out_queue == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_queue = 0U;
  std::lock_guard lock(inst->mutex);
  const auto c_it = inst->contexts.find(context);
  if (c_it == inst->contexts.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  auto qrec = std::make_unique<QueueRecord>();
  qrec->context_id = context;
  qrec->queue = std::make_unique<vu::UniQueue>(*c_it->second->device);
  const auto st = qrec->queue->initialize();
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }

  const mf_backend_queue_v1 id = inst->next_handle++;
  inst->queues.emplace(id, std::move(qrec));
  *out_queue = id;
  return MF_BACKEND_SUCCESS;
}

void vuni_destroy_queue(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U) {
    return;
  }
  std::lock_guard lock(inst->mutex);
  inst->queues.erase(queue);
}

mf_backend_status_v1 vuni_allocate_memory(mf_backend_instance_v1 instance,
                                          mf_backend_context_v1 context, std::uint64_t byte_count,
                                          std::uint64_t alignment,
                                          mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (alignment != 0ULL && (alignment & (alignment - 1ULL)) != 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_memory = 0U;
  std::lock_guard lock(inst->mutex);
  const auto c_it = inst->contexts.find(context);
  if (c_it == inst->contexts.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  vu::UniAllocation alloc{};
  const auto st = c_it->second->memory_pool->allocate(byte_count, alignment, alloc);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  const mf_backend_memory_v1 id = inst->next_handle++;
  inst->memories.emplace(id, MemoryRecord{context, alloc, byte_count});
  *out_memory = id;
  return MF_BACKEND_SUCCESS;
}

void vuni_free_memory(mf_backend_instance_v1 instance, mf_backend_memory_v1 memory) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U) {
    return;
  }
  std::lock_guard lock(inst->mutex);
  const auto it = inst->memories.find(memory);
  if (it == inst->memories.end()) {
    return;
  }
  const auto c_it = inst->contexts.find(it->second.context_id);
  for (auto& [qid, qrec] : inst->queues) {
    if (qrec && qrec->context_id == it->second.context_id && qrec->queue &&
        qrec->queue->has_pending_work()) {
      (void)qrec->queue->synchronize(kDefaultTimeoutNs);
    }
  }
  if (c_it != inst->contexts.end() && c_it->second && c_it->second->memory_pool) {
    c_it->second->memory_pool->free(it->second.alloc);
  }
  inst->memories.erase(it);
}

mf_backend_status_v1 vuni_load_module(mf_backend_instance_v1 instance, std::uint32_t device_index,
                                      const std::uint8_t* artifact_bytes,
                                      std::uint64_t artifact_size,
                                      mf_backend_module_v1* out_module) {
  auto inst = lookup_instance(instance);
  if (!inst || out_module == nullptr || artifact_bytes == nullptr || artifact_size < 4ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_module = 0U;

  vu::ParsedSpirvModule parsed{};
  if (!vu::parse_spirv_artifact(artifact_bytes, artifact_size, parsed)) {
    return MF_BACKEND_COMPILATION_FAILED;
  }

  std::lock_guard lock(inst->mutex);
  if (!inst->uni || inst->uni->devices().empty()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (device_index >= inst->uni->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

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

  auto mrec = std::make_unique<ModuleRecord>();
  mrec->context_id = ctx_id;
  mrec->device_index = device_index;
  mrec->pipeline = std::make_unique<vu::UniPipeline>(*crec->device);
  const auto st = mrec->pipeline->create(parsed);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }

  const mf_backend_module_v1 id = inst->next_handle++;
  inst->modules.emplace(id, std::move(mrec));
  *out_module = id;
  return MF_BACKEND_SUCCESS;
}

void vuni_unload_module(mf_backend_instance_v1 instance, mf_backend_module_v1 module) {
  auto inst = lookup_instance(instance);
  if (!inst || module == 0U) {
    return;
  }
  std::lock_guard lock(inst->mutex);
  const auto it = inst->modules.find(module);
  if (it == inst->modules.end()) {
    return;
  }
  // Ensure queues referencing this context have drained before destroying pipeline.
  for (auto& [qid, qrec] : inst->queues) {
    if (qrec && qrec->context_id == it->second->context_id && qrec->queue &&
        qrec->queue->has_pending_work()) {
      (void)qrec->queue->synchronize(kDefaultTimeoutNs);
    }
  }
  inst->modules.erase(it);
}

mf_backend_status_v1 vuni_copy(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                               const mf_backend_copy_v1* copy,
                               mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || copy == nullptr || copy->struct_size < sizeof(mf_backend_copy_v1) ||
      copy->byte_count == 0ULL || copy->destination == 0U || copy->source == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  constexpr std::uint32_t kKnownFlags =
      MF_BACKEND_COPY_FLAG_HOST_SOURCE | MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  if ((copy->flags & ~kKnownFlags) != 0U || copy->flags == kKnownFlags) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  std::lock_guard lock(inst->mutex);
  const auto q_it = inst->queues.find(queue);
  if (q_it == inst->queues.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto c_it = inst->contexts.find(q_it->second->context_id);
  if (c_it == inst->contexts.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  EventRecord* ev = nullptr;
  if (completion_event != 0U) {
    const auto e_it = inst->events.find(completion_event);
    if (e_it == inst->events.end() || e_it->second->context_id != q_it->second->context_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    ev = e_it->second.get();
  }

  const bool host_src = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_SOURCE) != 0U;
  const bool host_dst = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_DESTINATION) != 0U;
  const auto dst_it = host_dst ? inst->memories.end() : inst->memories.find(copy->destination);
  const auto src_it = host_src ? inst->memories.end() : inst->memories.find(copy->source);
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

  auto& uni_q = *q_it->second->queue;
  auto& pool = *c_it->second->memory_pool;

  // Case 1: Device-to-Device (100% async on GPU command buffer!)
  if (src_is_dev && dst_is_dev) {
    std::uint64_t tl = 0U;
    const auto st = uni_q.record_buffer_copy(
        src_it->second.alloc.buffer, src_it->second.alloc.offset + copy->source_offset,
        dst_it->second.alloc.buffer, dst_it->second.alloc.offset + copy->destination_offset,
        copy->byte_count, &tl);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    if (ev != nullptr) {
      ev->queue_id = queue;
      ev->timeline = tl;
    }
    return MF_BACKEND_SUCCESS;
  }

  // Case 2: Host-to-Device
  if (host_src && dst_is_dev) {
    const auto* src_ptr =
        reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(copy->source)) +
        copy->source_offset;
    const auto& dst_alloc = dst_it->second.alloc;
    if (dst_alloc.mapped != nullptr) {
      // Drain only if work is currently recorded or in-flight to prevent WAW/WAR hazard.
      if (uni_q.has_pending_work()) {
        const auto sync_st = uni_q.synchronize(kDefaultTimeoutNs);
        if (sync_st != MF_BACKEND_SUCCESS) {
          return sync_st;
        }
      }
      std::memcpy(dst_alloc.mapped + copy->destination_offset, src_ptr,
                  static_cast<std::size_t>(copy->byte_count));
      pool.flush_host_range(dst_alloc, copy->destination_offset, copy->byte_count);
    } else {
      const auto st = copy_via_staging_h2d(uni_q, pool, src_ptr, dst_alloc,
                                           copy->destination_offset, copy->byte_count);
      if (st != MF_BACKEND_SUCCESS) {
        return st;
      }
    }
    if (ev != nullptr) {
      ev->queue_id = queue;
      ev->timeline = uni_q.completed_timeline();
    }
    return MF_BACKEND_SUCCESS;
  }

  // Case 3: Device-to-Host
  if (src_is_dev && host_dst) {
    auto* dst_ptr =
        reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(copy->destination)) +
        copy->destination_offset;
    const auto& src_alloc = src_it->second.alloc;
    const bool use_cached_staging =
        (src_alloc.mapped == nullptr) ||
        (!src_alloc.is_host_cached && copy->byte_count >= kCachedReadbackThreshold);
    if (use_cached_staging) {
      const auto st = copy_via_staging_d2h(uni_q, pool, src_alloc, copy->source_offset, dst_ptr,
                                           copy->byte_count);
      if (st != MF_BACKEND_SUCCESS) {
        return st;
      }
    } else {
      if (uni_q.has_pending_work()) {
        const auto sync_st = uni_q.synchronize(kDefaultTimeoutNs);
        if (sync_st != MF_BACKEND_SUCCESS) {
          return sync_st;
        }
      }
      pool.invalidate_host_range(src_alloc, copy->source_offset, copy->byte_count);
      std::memcpy(dst_ptr, src_alloc.mapped + copy->source_offset,
                  static_cast<std::size_t>(copy->byte_count));
    }
    if (ev != nullptr) {
      ev->queue_id = queue;
      ev->timeline = uni_q.completed_timeline();
    }
    return MF_BACKEND_SUCCESS;
  }

  return MF_BACKEND_INVALID_ARGUMENT;
}

mf_backend_status_v1 vuni_submit(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                 const mf_backend_launch_v1* launch,
                                 mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || launch == nullptr || launch->struct_size < sizeof(mf_backend_launch_v1) ||
      launch->module == 0U || launch->grid[0] == 0U || launch->grid[1] == 0U ||
      launch->grid[2] == 0U) {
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
      q_it->second->context_id != m_it->second->context_id) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  EventRecord* ev = nullptr;
  if (completion_event != 0U) {
    const auto e_it = inst->events.find(completion_event);
    if (e_it == inst->events.end() || e_it->second->context_id != q_it->second->context_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    ev = e_it->second.get();
  }

  std::uint64_t timeline = 0U;
  const auto resolver = [&inst](mf_backend_memory_v1 handle, vu::UniAllocation& out_alloc) -> bool {
    const auto it = inst->memories.find(handle);
    if (it == inst->memories.end()) {
      return false;
    }
    out_alloc = it->second.alloc;
    return true;
  };

  const auto st =
      q_it->second->queue->record_dispatch(*m_it->second->pipeline, *launch, resolver, &timeline);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  if (ev != nullptr) {
    ev->queue_id = queue;
    ev->timeline = timeline;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_flush_queue(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  const auto q_it = inst->queues.find(queue);
  if (q_it == inst->queues.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return q_it->second->queue->flush();
}

mf_backend_status_v1 vuni_create_event(mf_backend_instance_v1 instance,
                                       mf_backend_context_v1 context,
                                       mf_backend_event_v1* out_event) {
  auto inst = lookup_instance(instance);
  if (!inst || out_event == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_event = 0U;
  std::lock_guard lock(inst->mutex);
  if (inst->contexts.find(context) == inst->contexts.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const mf_backend_event_v1 id = inst->next_handle++;
  inst->events.emplace(id, std::make_unique<EventRecord>(EventRecord{context, 0U, 0U}));
  *out_event = id;
  return MF_BACKEND_SUCCESS;
}

void vuni_destroy_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event) {
  auto inst = lookup_instance(instance);
  if (!inst || event == 0U) {
    return;
  }
  std::lock_guard lock(inst->mutex);
  inst->events.erase(event);
}

mf_backend_status_v1 vuni_query_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                      std::uint32_t* out_complete) {
  auto inst = lookup_instance(instance);
  if (!inst || out_complete == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  const auto e_it = inst->events.find(event);
  if (e_it == inst->events.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (e_it->second->timeline == 0U || e_it->second->queue_id == 0U) {
    *out_complete = 1U;
    return MF_BACKEND_SUCCESS;
  }
  const auto q_it = inst->queues.find(e_it->second->queue_id);
  if (q_it == inst->queues.end()) {
    *out_complete = 1U;
    return MF_BACKEND_SUCCESS;
  }
  return q_it->second->queue->poll_timeline(e_it->second->timeline, out_complete);
}

mf_backend_status_v1 vuni_wait_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                     std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  const auto e_it = inst->events.find(event);
  if (e_it == inst->events.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (e_it->second->timeline == 0U || e_it->second->queue_id == 0U) {
    return MF_BACKEND_SUCCESS;
  }
  const auto q_it = inst->queues.find(e_it->second->queue_id);
  if (q_it == inst->queues.end()) {
    return MF_BACKEND_SUCCESS;
  }
  return q_it->second->queue->wait_timeline(e_it->second->timeline, timeout_ns);
}

mf_backend_status_v1 vuni_synchronize_queue(mf_backend_instance_v1 instance,
                                            mf_backend_queue_v1 queue, std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  const auto q_it = inst->queues.find(queue);
  if (q_it == inst->queues.end()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return q_it->second->queue->synchronize(timeout_ns);
}

mf_backend_status_v1 vuni_read_metrics(mf_backend_instance_v1 instance, std::uint32_t device_index,
                                       mf_backend_metrics_v1* metrics) {
  auto inst = lookup_instance(instance);
  if (!inst || metrics == nullptr || metrics->struct_size < sizeof(mf_backend_metrics_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(inst->mutex);
  if (!inst->uni || device_index >= inst->uni->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::uint64_t committed = 0U;
  std::uint64_t completed = 0U;
  std::uint64_t mem_used = 0U;
  for (const auto& [cid, crec] : inst->contexts) {
    if (crec && crec->device_index == device_index && crec->device) {
      committed += crec->device->committed_work_items.load(std::memory_order_relaxed);
      completed += crec->device->completed_work_items.load(std::memory_order_relaxed);
      mem_used += crec->device->active_memory_bytes.load(std::memory_order_relaxed);
    }
  }
  metrics->state = 1U;
  metrics->committed_work_items = committed;
  metrics->completed_work_items = completed;
  metrics->active_time_ns = 0U;
  metrics->memory_used_bytes = mem_used;
  metrics->sample_time_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
  return MF_BACKEND_SUCCESS;
}

} // extern "C"

} // namespace

extern "C" const mf_backend_api_v1* mf_platform_vulkan_uni_get_api_v1(void) {
  static const mf_backend_vulkan_uni_ext_v1 kVulkanUniExt = [] {
    mf_backend_vulkan_uni_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_VULKAN_UNI_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_vulkan_uni_ext_v1));
    ext.header.next = nullptr;
    ext.query_device_caps = &vuni_query_device_caps;
    ext.flush_queue = &vuni_flush_queue;
    return ext;
  }();

  static const mf_backend_descriptor_ext_v1 kDescriptor = [] {
    mf_backend_descriptor_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_DESCRIPTOR_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_descriptor_ext_v1));
    ext.header.next = &kVulkanUniExt;
    ext.backend_class = MF_BACKEND_CLASS_PORTABLE_API;
    ext.argument_format = MF_BACKEND_ARG_FORMAT_PACKED_48B;
    ext.artifact_formats = MF_BACKEND_ARTIFACT_SPIRV;
    ext.device_kind = MF_BACKEND_DEVICE_KIND_GPU;
    ext.target_arch = MF_BACKEND_ARCH_VULKAN_SPIRV;
    constexpr char kId[] = "vulkan-uni";
    std::memcpy(ext.backend_id, kId, sizeof(kId) - 1U);
    return ext;
  }();

  static const mf_backend_api_v1 kApi = [] {
    mf_backend_api_v1 table = {};
    table.header.abi_version = MF_BACKEND_ABI_VERSION_1;
    table.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_api_v1));
    table.header.capabilities = kCapabilities;
    table.header.extensions = &kDescriptor;
    table.create_instance = &vuni_create_instance;
    table.destroy_instance = &vuni_destroy_instance;
    table.enumerate_devices = &vuni_enumerate_devices;
    table.load_module = &vuni_load_module;
    table.unload_module = &vuni_unload_module;
    table.create_context = &vuni_create_context;
    table.destroy_context = &vuni_destroy_context;
    table.create_queue = &vuni_create_queue;
    table.destroy_queue = &vuni_destroy_queue;
    table.allocate_memory = &vuni_allocate_memory;
    table.free_memory = &vuni_free_memory;
    table.submit = &vuni_submit;
    table.copy = &vuni_copy;
    table.create_event = &vuni_create_event;
    table.destroy_event = &vuni_destroy_event;
    table.query_event = &vuni_query_event;
    table.wait_event = &vuni_wait_event;
    table.synchronize_queue = &vuni_synchronize_queue;
    table.read_metrics = &vuni_read_metrics;
    return table;
  }();

  return &kApi;
}
