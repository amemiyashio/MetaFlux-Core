#include "metaflux/platform/vulkan_uni.h"

#include "slot_table.hpp"
#include "uni_device.hpp"
#include "uni_memory.hpp"
#include "uni_pipeline.hpp"
#include "uni_queue.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <utility>

namespace {

namespace vu = metaflux::platform::vulkan_uni;

constexpr std::uint64_t kCapabilities = MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY |
                                        MF_BACKEND_CAP_EVENTS | MF_BACKEND_CAP_METRICS;
constexpr std::size_t kPackedArgRecordSize = 48U;
constexpr std::uint64_t kDefaultTimeoutNs = UINT64_C(10000000000);
constexpr VkDeviceSize kStagingChunkBytes = 4ULL * 1024ULL * 1024ULL;
// For large D2H reads from non-cached write-combining ReBAR VRAM, DMA via
// HOST_CACHED staging avoids slow WC scalar CPU reads (~0.4 GB/s -> 15+ GB/s).
constexpr VkDeviceSize kCachedReadbackThreshold = 256ULL * 1024ULL;

struct ContextRecord {
  std::uint32_t device_index = 0U;
  std::unique_ptr<vu::UniDevice> device;
  std::unique_ptr<vu::UniMemoryPool> memory_pool;
  std::mutex staging_copy_mutex;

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
  std::atomic<mf_backend_queue_v1> queue_id{0U};
  std::atomic<std::uint64_t> timeline{0U};

  explicit EventRecord(mf_backend_context_v1 ctx) noexcept : context_id(ctx) {}
};

struct ModuleRecord {
  mf_backend_context_v1 context_id = 0U;
  std::uint32_t device_index = 0U;
  std::unique_ptr<vu::UniPipeline> pipeline;
};

struct GraphRecord {
  mf_backend_context_v1 context_id = 0U;
  std::unique_ptr<vu::UniGraph> graph;
};

struct VulkanUniInstance {
  std::shared_mutex table_mutex;
  std::shared_ptr<vu::UniInstance> uni;
  vu::SlotTable<std::unique_ptr<ContextRecord>> contexts;
  vu::SlotTable<std::unique_ptr<QueueRecord>> queues;
  vu::SlotTable<MemoryRecord> memories;
  vu::SlotTable<std::unique_ptr<EventRecord>> events;
  vu::SlotTable<std::unique_ptr<ModuleRecord>> modules;
  vu::SlotTable<std::unique_ptr<GraphRecord>> graphs;

  ~VulkanUniInstance() {
    std::unique_lock lock(table_mutex);
    // Drain all queues first so cross-queue timeline semaphore waits retire before any queue teardown.
    queues.for_each([](std::uint64_t, std::unique_ptr<QueueRecord>& qrec) {
      if (qrec && qrec->queue) {
        (void)qrec->queue->wait_idle_for_destroy(kDefaultTimeoutNs);
      }
    });
    events.clear();
    queues.clear();  // Destroys all queues before graphs/modules/memories.
    graphs.clear();  // Safe: all queues drained.
    modules.clear();
    memories.for_each([this](std::uint64_t, MemoryRecord& mrec) {
      auto* crec = contexts.find(mrec.context_id);
      if (crec != nullptr && *crec && (*crec)->memory_pool) {
        (*crec)->memory_pool->free(mrec.alloc);
      }
    });
    memories.clear();
    contexts.clear();
    uni.reset();
  }
};

struct MemoryResolveContext {
  const vu::SlotTable<MemoryRecord>* memories = nullptr;
  mf_backend_context_v1 context_id = 0U;
};

bool resolve_memory_slot(const void* ctx, mf_backend_memory_v1 handle,
                         vu::UniAllocation& out_alloc) noexcept {
  const auto* rctx = static_cast<const MemoryResolveContext*>(ctx);
  const MemoryRecord* rec = rctx->memories->find(handle);
  if (rec == nullptr || rec->context_id != rctx->context_id) {
    return false;
  }
  out_alloc = rec->alloc;
  return true;
}

struct InstanceRegistry {
  std::shared_mutex mutex;
  vu::SlotTable<std::shared_ptr<VulkanUniInstance>> instances;
};

InstanceRegistry& instance_registry() {
  // Immortal registry avoids invoking Vulkan destroy APIs during C++ static teardown
  // (after validation layer static dispatch tables are destroyed). Callers that own an
  // explicit lifecycle call vuni_destroy_instance() to release all Vulkan handles.
  static auto* reg = new InstanceRegistry();
  return *reg;
}

std::shared_ptr<VulkanUniInstance> lookup_instance(mf_backend_instance_v1 id) {
  auto& reg = instance_registry();
  std::shared_lock lock(reg.mutex);
  const auto* found = reg.instances.find(id);
  return found != nullptr ? *found : nullptr;
}

void flush_non_coherent_staging(const vu::UniDevice& dev, const vu::StagingRing& ring,
                                VkDeviceSize offset, VkDeviceSize size, bool invalidate) noexcept {
  if (ring.is_coherent || ring.memory == VK_NULL_HANDLE || size == 0U) {
    return;
  }
  const VkDeviceSize atom = std::max<VkDeviceSize>(1U, dev.info().non_coherent_atom_size);
  const VkDeviceSize aligned_off = (offset / atom) * atom;
  const VkDeviceSize end = offset + size;
  const VkDeviceSize aligned_end =
      std::min(((end + atom - 1U) / atom) * atom, ring.total_size);
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = ring.memory;
  range.offset = aligned_off;
  range.size = aligned_end - aligned_off;
  if (invalidate) {
    (void)dev.ddisp().invalidate_mapped_memory_ranges(dev.handle(), 1U, &range);
  } else {
    (void)dev.ddisp().flush_mapped_memory_ranges(dev.handle(), 1U, &range);
  }
}

mf_backend_status_v1 copy_via_staging_h2d(vu::UniQueue& queue, ContextRecord& crec,
                                          const std::uint8_t* host_src,
                                          mf_backend_memory_v1 dst_handle,
                                          const vu::UniAllocation& dst, VkDeviceSize dst_off,
                                          VkDeviceSize total_bytes) noexcept {
  std::lock_guard staging_lock(crec.staging_copy_mutex);
  vu::StagingRing ring{};
  const VkDeviceSize want_slot = std::min<VkDeviceSize>(total_bytes, kStagingChunkBytes);
  const auto st = crec.memory_pool->ensure_staging_ring(want_slot, ring);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }

  std::array<std::uint64_t, vu::kStagingRingSlots> slot_timelines{};
  std::uint32_t chunk_index = 0U;
  std::uint64_t last_tl = 0U;
  VkDeviceSize copied = 0U;

  while (copied < total_bytes) {
    const std::uint32_t s = chunk_index % vu::kStagingRingSlots;
    if (slot_timelines[s] != 0U) {
      const auto wait_st = queue.wait_timeline(slot_timelines[s], kDefaultTimeoutNs);
      if (wait_st != MF_BACKEND_SUCCESS) {
        return wait_st;
      }
      slot_timelines[s] = 0U;
    }

    const VkDeviceSize chunk = std::min(total_bytes - copied, ring.slot_size);
    const VkDeviceSize slot_off = ring.slot_offset(s);
    std::memcpy(ring.slot_mapped(s), host_src + copied, static_cast<std::size_t>(chunk));
    flush_non_coherent_staging(*crec.device, ring, slot_off, chunk, false);

    std::uint64_t tl = 0U;
    const auto rec_st = queue.record_buffer_copy(ring.buffer, slot_off, dst.buffer,
                                                 dst.offset + dst_off + copied, chunk, 0U,
                                                 dst_handle, &tl);
    if (rec_st != MF_BACKEND_SUCCESS) {
      return rec_st;
    }
    const auto fl_st = queue.flush();
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }

    slot_timelines[s] = tl;
    last_tl = tl;
    copied += chunk;
    ++chunk_index;
  }

  if (last_tl != 0U) {
    return queue.wait_timeline(last_tl, kDefaultTimeoutNs);
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 copy_via_staging_d2h(vu::UniQueue& queue, ContextRecord& crec,
                                          mf_backend_memory_v1 src_handle,
                                          const vu::UniAllocation& src, VkDeviceSize src_off,
                                          std::uint8_t* host_dst,
                                          VkDeviceSize total_bytes) noexcept {
  std::lock_guard staging_lock(crec.staging_copy_mutex);
  vu::StagingRing ring{};
  const VkDeviceSize want_slot = std::min<VkDeviceSize>(total_bytes, kStagingChunkBytes);
  const auto st = crec.memory_pool->ensure_staging_ring(want_slot, ring);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }

  struct PendingSlot {
    std::uint32_t slot = 0U;
    VkDeviceSize host_off = 0U;
    VkDeviceSize bytes = 0U;
    std::uint64_t timeline = 0U;
  };
  std::array<PendingSlot, vu::kStagingRingSlots> pending{};
  std::uint32_t head = 0U;
  std::uint32_t tail = 0U;
  std::uint32_t inflight = 0U;
  std::uint32_t next_slot = 0U;
  VkDeviceSize issued = 0U;

  while (issued < total_bytes || inflight > 0U) {
    while (issued < total_bytes && inflight < vu::kStagingRingSlots) {
      const std::uint32_t s = next_slot % vu::kStagingRingSlots;
      const VkDeviceSize chunk = std::min(total_bytes - issued, ring.slot_size);
      const VkDeviceSize slot_off = ring.slot_offset(s);
      std::uint64_t tl = 0U;
      const auto rec_st = queue.record_buffer_copy(src.buffer, src.offset + src_off + issued,
                                                   ring.buffer, slot_off, chunk, src_handle, 0U,
                                                   &tl);
      if (rec_st != MF_BACKEND_SUCCESS) {
        return rec_st;
      }
      const auto fl_st = queue.flush();
      if (fl_st != MF_BACKEND_SUCCESS) {
        return fl_st;
      }
      pending[tail] = PendingSlot{s, issued, chunk, tl};
      tail = (tail + 1U) % vu::kStagingRingSlots;
      ++inflight;
      ++next_slot;
      issued += chunk;
    }

    const PendingSlot item = pending[head];
    head = (head + 1U) % vu::kStagingRingSlots;
    --inflight;

    const auto wait_st = queue.wait_timeline(item.timeline, kDefaultTimeoutNs);
    if (wait_st != MF_BACKEND_SUCCESS) {
      return wait_st;
    }
    flush_non_coherent_staging(*crec.device, ring, ring.slot_offset(item.slot), item.bytes, true);
    std::memcpy(host_dst + item.host_off, ring.slot_mapped(item.slot),
                static_cast<std::size_t>(item.bytes));
  }
  return MF_BACKEND_SUCCESS;
}

void drain_context_queues_locked(VulkanUniInstance& inst, mf_backend_context_v1 context_id) noexcept {
  inst.queues.for_each([context_id](std::uint64_t, std::unique_ptr<QueueRecord>& qrec) {
    if (qrec && qrec->context_id == context_id && qrec->queue) {
      (void)qrec->queue->wait_idle_for_destroy(kDefaultTimeoutNs);
    }
  });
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
    auto& reg = instance_registry();
    std::unique_lock lock(reg.mutex);
    const mf_backend_instance_v1 id = reg.instances.emplace(std::move(inst));
    *out_instance = id;
    return MF_BACKEND_SUCCESS;
  } catch (...) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }
}

void vuni_destroy_instance(mf_backend_instance_v1 instance) {
  std::shared_ptr<VulkanUniInstance> owned;
  {
    auto& reg = instance_registry();
    std::unique_lock lock(reg.mutex);
    auto* found = reg.instances.find(instance);
    if (found == nullptr) {
      return;
    }
    owned = std::move(*found);
    reg.instances.erase(instance);
  }
}

mf_backend_status_v1 vuni_enumerate_devices(mf_backend_instance_v1 instance,
                                            std::uint32_t* inout_count,
                                            mf_backend_device_info_v1* devices) {
  auto inst = lookup_instance(instance);
  if (!inst || inout_count == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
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
  std::shared_lock lock(inst->table_mutex);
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
  std::unique_lock lock(inst->table_mutex);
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

  *out_context = inst->contexts.emplace(std::move(crec));
  return MF_BACKEND_SUCCESS;
}

void vuni_destroy_context(mf_backend_instance_v1 instance, mf_backend_context_v1 context) {
  auto inst = lookup_instance(instance);
  if (!inst || context == 0U) {
    return;
  }
  std::unique_lock lock(inst->table_mutex);
  auto* crec_ptr = inst->contexts.find(context);
  if (crec_ptr == nullptr) {
    return;
  }

  drain_context_queues_locked(*inst, context);
  inst->events.erase_if([context](std::uint64_t, const std::unique_ptr<EventRecord>& e) {
    return e && e->context_id == context;
  });
  inst->queues.erase_if([context](std::uint64_t, const std::unique_ptr<QueueRecord>& q) {
    return q && q->context_id == context;
  });
  inst->graphs.erase_if([context](std::uint64_t, const std::unique_ptr<GraphRecord>& g) {
    return g && g->context_id == context;
  });
  inst->modules.erase_if([context](std::uint64_t, const std::unique_ptr<ModuleRecord>& m) {
    return m && m->context_id == context;
  });
  inst->memories.erase_if([context, crec_ptr](std::uint64_t, MemoryRecord& mrec) {
    if (mrec.context_id != context) {
      return false;
    }
    if (*crec_ptr && (*crec_ptr)->memory_pool) {
      (*crec_ptr)->memory_pool->free(mrec.alloc);
    }
    return true;
  });
  inst->contexts.erase(context);
}

mf_backend_status_v1 vuni_create_queue(mf_backend_instance_v1 instance,
                                       mf_backend_context_v1 context,
                                       mf_backend_queue_v1* out_queue) {
  auto inst = lookup_instance(instance);
  if (!inst || out_queue == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_queue = 0U;
  std::unique_lock lock(inst->table_mutex);
  auto* crec = inst->contexts.find(context);
  if (crec == nullptr || !(*crec)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  auto qrec = std::make_unique<QueueRecord>();
  qrec->context_id = context;
  qrec->queue = std::make_unique<vu::UniQueue>(*(*crec)->device);
  const auto st = qrec->queue->initialize();
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }

  *out_queue = inst->queues.emplace(std::move(qrec));
  return MF_BACKEND_SUCCESS;
}

void vuni_destroy_queue(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U) {
    return;
  }
  std::unique_lock lock(inst->table_mutex);
  auto* qrec = inst->queues.find(queue);
  if (qrec == nullptr || !(*qrec)) {
    return;
  }
  // Drain sibling queues in case another queue holds a cross-queue wait on this semaphore.
  drain_context_queues_locked(*inst, (*qrec)->context_id);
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
  std::unique_lock lock(inst->table_mutex);
  auto* crec = inst->contexts.find(context);
  if (crec == nullptr || !(*crec)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  vu::UniAllocation alloc{};
  const auto st = (*crec)->memory_pool->allocate(byte_count, alignment, alloc);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  *out_memory = inst->memories.emplace(MemoryRecord{context, alloc, byte_count});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_import_host_memory(mf_backend_instance_v1 instance,
                                             mf_backend_context_v1 context, void* host_ptr,
                                             std::uint64_t byte_count,
                                             mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || host_ptr == nullptr || byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  auto* crec = inst->contexts.find(context);
  if (crec == nullptr || !(*crec)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  vu::UniAllocation alloc{};
  const auto st = (*crec)->memory_pool->import_host_memory(host_ptr, byte_count, alloc);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  *out_memory = inst->memories.emplace(MemoryRecord{context, alloc, byte_count});
  return MF_BACKEND_SUCCESS;
}

void vuni_free_memory(mf_backend_instance_v1 instance, mf_backend_memory_v1 memory) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U) {
    return;
  }
  std::unique_lock lock(inst->table_mutex);
  auto* mrec = inst->memories.find(memory);
  if (mrec == nullptr) {
    return;
  }
  const mf_backend_context_v1 ctx_id = mrec->context_id;
  drain_context_queues_locked(*inst, ctx_id);
  auto* crec = inst->contexts.find(ctx_id);
  if (crec != nullptr && *crec && (*crec)->memory_pool) {
    (*crec)->memory_pool->free(mrec->alloc);
  }
  inst->memories.erase(memory);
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

  std::unique_lock lock(inst->table_mutex);
  if (!inst->uni || inst->uni->devices().empty()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (device_index >= inst->uni->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  mf_backend_context_v1 ctx_id = 0U;
  ContextRecord* crec = nullptr;
  inst->contexts.for_each(
      [&](std::uint64_t cid, std::unique_ptr<ContextRecord>& rec) {
        if (crec == nullptr && rec && rec->device_index == device_index) {
          ctx_id = cid;
          crec = rec.get();
        }
      });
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

  *out_module = inst->modules.emplace(std::move(mrec));
  return MF_BACKEND_SUCCESS;
}

void vuni_unload_module(mf_backend_instance_v1 instance, mf_backend_module_v1 module) {
  auto inst = lookup_instance(instance);
  if (!inst || module == 0U) {
    return;
  }
  std::unique_lock lock(inst->table_mutex);
  auto* mrec = inst->modules.find(module);
  if (mrec == nullptr || !(*mrec)) {
    return;
  }
  drain_context_queues_locked(*inst, (*mrec)->context_id);
  inst->modules.erase(module);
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

  std::shared_lock lock(inst->table_mutex);
  auto* qrec_ptr = inst->queues.find(queue);
  if (qrec_ptr == nullptr || !(*qrec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  auto* crec_ptr = inst->contexts.find((*qrec_ptr)->context_id);
  if (crec_ptr == nullptr || !(*crec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  EventRecord* ev = nullptr;
  if (completion_event != 0U) {
    auto* e_ptr = inst->events.find(completion_event);
    if (e_ptr == nullptr || !(*e_ptr) || (*e_ptr)->context_id != (*qrec_ptr)->context_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    ev = e_ptr->get();
  }

  const bool host_src = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_SOURCE) != 0U;
  const bool host_dst = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_DESTINATION) != 0U;
  const MemoryRecord* dst_rec = host_dst ? nullptr : inst->memories.find(copy->destination);
  const MemoryRecord* src_rec = host_src ? nullptr : inst->memories.find(copy->source);
  const bool dst_is_dev = (dst_rec != nullptr);
  const bool src_is_dev = (src_rec != nullptr);
  if (!dst_is_dev && !src_is_dev) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (dst_is_dev && (dst_rec->context_id != (*qrec_ptr)->context_id ||
                     copy->destination_offset > dst_rec->byte_count ||
                     copy->byte_count > dst_rec->byte_count - copy->destination_offset)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (src_is_dev && (src_rec->context_id != (*qrec_ptr)->context_id ||
                     copy->source_offset > src_rec->byte_count ||
                     copy->byte_count > src_rec->byte_count - copy->source_offset)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  auto& uni_q = *(*qrec_ptr)->queue;
  auto& crec = *(*crec_ptr);
  auto& pool = *crec.memory_pool;

  // Case 1: Device-to-Device (100% async on GPU command buffer, also capture-compatible!)
  if (src_is_dev && dst_is_dev) {
    std::uint64_t tl = 0U;
    const auto st = uni_q.record_buffer_copy(
        src_rec->alloc.buffer, src_rec->alloc.offset + copy->source_offset, dst_rec->alloc.buffer,
        dst_rec->alloc.offset + copy->destination_offset, copy->byte_count, copy->source,
        copy->destination, &tl);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    if (ev != nullptr) {
      ev->queue_id.store(queue, std::memory_order_relaxed);
      ev->timeline.store(tl, std::memory_order_release);
    }
    return MF_BACKEND_SUCCESS;
  }

  // Host-pointer copies cannot be recorded inside a reusable command graph capture.
  if (uni_q.is_capturing()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  // Case 2: Host-to-Device
  if (host_src && dst_is_dev) {
    const auto* src_ptr =
        reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(copy->source)) +
        copy->source_offset;
    const auto& dst_alloc = dst_rec->alloc;
    if (dst_alloc.mapped != nullptr) {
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
      const auto st = copy_via_staging_h2d(uni_q, crec, src_ptr, copy->destination, dst_alloc,
                                           copy->destination_offset, copy->byte_count);
      if (st != MF_BACKEND_SUCCESS) {
        return st;
      }
    }
    if (ev != nullptr) {
      ev->queue_id.store(queue, std::memory_order_relaxed);
      ev->timeline.store(uni_q.completed_timeline(), std::memory_order_release);
    }
    return MF_BACKEND_SUCCESS;
  }

  // Case 3: Device-to-Host
  if (src_is_dev && host_dst) {
    auto* dst_ptr =
        reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(copy->destination)) +
        copy->destination_offset;
    const auto& src_alloc = src_rec->alloc;
    const bool use_cached_staging =
        (src_alloc.mapped == nullptr) ||
        (!src_alloc.is_host_cached && copy->byte_count >= kCachedReadbackThreshold);
    if (use_cached_staging) {
      const auto st = copy_via_staging_d2h(uni_q, crec, copy->source, src_alloc,
                                           copy->source_offset, dst_ptr, copy->byte_count);
      if (st != MF_BACKEND_SUCCESS) {
        return st;
      }
    } else {
      const auto sync_st = uni_q.synchronize(kDefaultTimeoutNs);
      if (sync_st != MF_BACKEND_SUCCESS) {
        return sync_st;
      }
      pool.invalidate_host_range(src_alloc, copy->source_offset, copy->byte_count);
      std::memcpy(dst_ptr, src_alloc.mapped + copy->source_offset,
                  static_cast<std::size_t>(copy->byte_count));
    }
    if (ev != nullptr) {
      ev->queue_id.store(queue, std::memory_order_relaxed);
      ev->timeline.store(uni_q.completed_timeline(), std::memory_order_release);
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

  // Concurrent multi-queue submission: reader lock only!
  std::shared_lock lock(inst->table_mutex);
  auto* qrec_ptr = inst->queues.find(queue);
  auto* mrec_ptr = inst->modules.find(launch->module);
  if (qrec_ptr == nullptr || !(*qrec_ptr) || mrec_ptr == nullptr || !(*mrec_ptr) ||
      (*qrec_ptr)->context_id != (*mrec_ptr)->context_id) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  EventRecord* ev = nullptr;
  if (completion_event != 0U) {
    auto* e_ptr = inst->events.find(completion_event);
    if (e_ptr == nullptr || !(*e_ptr) || (*e_ptr)->context_id != (*qrec_ptr)->context_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    ev = e_ptr->get();
  }

  const MemoryResolveContext resolve_ctx{&inst->memories, (*qrec_ptr)->context_id};
  std::uint64_t timeline = 0U;
  const auto st = (*qrec_ptr)->queue->record_dispatch(*(*mrec_ptr)->pipeline, *launch,
                                                      &resolve_memory_slot, &resolve_ctx,
                                                      &timeline);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  if (ev != nullptr) {
    ev->queue_id.store(queue, std::memory_order_relaxed);
    ev->timeline.store(timeline, std::memory_order_release);
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_begin_capture(mf_backend_instance_v1 instance,
                                        mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* qrec_ptr = inst->queues.find(queue);
  if (qrec_ptr == nullptr || !(*qrec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return (*qrec_ptr)->queue->begin_capture();
}

mf_backend_status_v1 vuni_end_capture(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                      mf_backend_graph_v1* out_graph) {
  auto inst = lookup_instance(instance);
  if (!inst || out_graph == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_graph = 0U;
  std::unique_lock lock(inst->table_mutex);
  auto* qrec_ptr = inst->queues.find(queue);
  if (qrec_ptr == nullptr || !(*qrec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  std::unique_ptr<vu::UniGraph> uni_graph;
  const auto st = (*qrec_ptr)->queue->end_capture(uni_graph);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  auto grec = std::make_unique<GraphRecord>();
  grec->context_id = (*qrec_ptr)->context_id;
  grec->graph = std::move(uni_graph);
  *out_graph = inst->graphs.emplace(std::move(grec));
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_replay_graph(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                       mf_backend_graph_v1 graph,
                                       mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || graph == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* qrec_ptr = inst->queues.find(queue);
  auto* grec_ptr = inst->graphs.find(graph);
  if (qrec_ptr == nullptr || !(*qrec_ptr) || grec_ptr == nullptr || !(*grec_ptr) ||
      (*qrec_ptr)->context_id != (*grec_ptr)->context_id) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  EventRecord* ev = nullptr;
  if (completion_event != 0U) {
    auto* e_ptr = inst->events.find(completion_event);
    if (e_ptr == nullptr || !(*e_ptr) || (*e_ptr)->context_id != (*qrec_ptr)->context_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    ev = e_ptr->get();
  }

  std::uint64_t timeline = 0U;
  const auto st = (*qrec_ptr)->queue->replay_graph(*(*grec_ptr)->graph, &timeline);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  if (ev != nullptr) {
    ev->queue_id.store(queue, std::memory_order_relaxed);
    ev->timeline.store(timeline, std::memory_order_release);
  }
  return MF_BACKEND_SUCCESS;
}

void vuni_destroy_graph(mf_backend_instance_v1 instance, mf_backend_graph_v1 graph) {
  auto inst = lookup_instance(instance);
  if (!inst || graph == 0U) {
    return;
  }
  std::unique_lock lock(inst->table_mutex);
  auto* grec_ptr = inst->graphs.find(graph);
  if (grec_ptr == nullptr || !(*grec_ptr)) {
    return;
  }
  drain_context_queues_locked(*inst, (*grec_ptr)->context_id);
  inst->graphs.erase(graph);
}

mf_backend_status_v1 vuni_flush_queue(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* qrec_ptr = inst->queues.find(queue);
  if (qrec_ptr == nullptr || !(*qrec_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return (*qrec_ptr)->queue->flush();
}

mf_backend_status_v1 vuni_queue_wait_event(mf_backend_instance_v1 instance,
                                           mf_backend_queue_v1 queue, mf_backend_event_v1 event) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || event == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* q_ptr = inst->queues.find(queue);
  auto* e_ptr = inst->events.find(event);
  if (q_ptr == nullptr || !(*q_ptr) || e_ptr == nullptr || !(*e_ptr) ||
      (*q_ptr)->context_id != (*e_ptr)->context_id) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::uint64_t tl = (*e_ptr)->timeline.load(std::memory_order_acquire);
  const mf_backend_queue_v1 prod_qid = (*e_ptr)->queue_id.load(std::memory_order_relaxed);
  if (tl == 0U || prod_qid == 0U || prod_qid == queue) {
    return MF_BACKEND_SUCCESS;
  }
  auto* prod_q_ptr = inst->queues.find(prod_qid);
  if (prod_q_ptr == nullptr || !(*prod_q_ptr)) {
    return MF_BACKEND_SUCCESS;
  }
  // Ensure producer batch signaling tl is already submitted to avoid timeline deadlock.
  const auto sub_st = (*prod_q_ptr)->queue->ensure_submitted_for_cross_queue(tl);
  if (sub_st != MF_BACKEND_SUCCESS) {
    return sub_st;
  }
  return (*q_ptr)->queue->enqueue_gpu_wait((*prod_q_ptr)->queue->timeline_semaphore(), tl);
}

mf_backend_status_v1 vuni_get_memory_info(mf_backend_instance_v1 instance,
                                          mf_backend_memory_v1 memory, void** out_mapped_ptr,
                                          std::uint64_t* out_device_address) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  const auto* mrec = inst->memories.find(memory);
  if (mrec == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (out_mapped_ptr != nullptr) {
    *out_mapped_ptr = mrec->alloc.mapped;
  }
  if (out_device_address != nullptr) {
    *out_device_address = mrec->alloc.bda;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_allocate_host_cached(mf_backend_instance_v1 instance,
                                               mf_backend_context_v1 context,
                                               std::uint64_t byte_count, std::uint64_t alignment,
                                               mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (alignment != 0ULL && (alignment & (alignment - 1ULL)) != 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  auto* crec = inst->contexts.find(context);
  if (crec == nullptr || !(*crec)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  vu::UniAllocation alloc{};
  const auto st =
      (*crec)->memory_pool->allocate_in_tier(byte_count, alignment, vu::MemoryTier::HostCached, alloc);
  if (st != MF_BACKEND_SUCCESS) {
    return st;
  }
  *out_memory = inst->memories.emplace(MemoryRecord{context, alloc, byte_count});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vuni_submit_raw_bda(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                         mf_backend_module_v1 module, const void* push_bytes,
                                         std::uint32_t push_size, std::uint32_t grid_x,
                                         std::uint32_t grid_y, std::uint32_t grid_z,
                                         std::uint32_t flags) {
  auto inst = lookup_instance(instance);
  if (!inst || module == 0U || grid_x == 0U || grid_y == 0U || grid_z == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* qrec_ptr = inst->queues.find(queue);
  auto* mrec_ptr = inst->modules.find(module);
  if (qrec_ptr == nullptr || !(*qrec_ptr) || mrec_ptr == nullptr || !(*mrec_ptr) ||
      (*qrec_ptr)->context_id != (*mrec_ptr)->context_id) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return (*qrec_ptr)->queue->record_raw_bda_dispatch(*(*mrec_ptr)->pipeline, push_bytes, push_size,
                                                     grid_x, grid_y, grid_z, flags);
}

mf_backend_status_v1 vuni_create_event(mf_backend_instance_v1 instance,
                                       mf_backend_context_v1 context,
                                       mf_backend_event_v1* out_event) {
  auto inst = lookup_instance(instance);
  if (!inst || out_event == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_event = 0U;
  std::unique_lock lock(inst->table_mutex);
  if (inst->contexts.find(context) == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_event = inst->events.emplace(std::make_unique<EventRecord>(context));
  return MF_BACKEND_SUCCESS;
}

void vuni_destroy_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event) {
  auto inst = lookup_instance(instance);
  if (!inst || event == 0U) {
    return;
  }
  std::unique_lock lock(inst->table_mutex);
  inst->events.erase(event);
}

mf_backend_status_v1 vuni_query_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                      std::uint32_t* out_complete) {
  auto inst = lookup_instance(instance);
  if (!inst || out_complete == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* e_ptr = inst->events.find(event);
  if (e_ptr == nullptr || !(*e_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::uint64_t tl = (*e_ptr)->timeline.load(std::memory_order_acquire);
  const mf_backend_queue_v1 qid = (*e_ptr)->queue_id.load(std::memory_order_relaxed);
  if (tl == 0U || qid == 0U) {
    *out_complete = 1U;
    return MF_BACKEND_SUCCESS;
  }
  auto* q_ptr = inst->queues.find(qid);
  if (q_ptr == nullptr || !(*q_ptr)) {
    *out_complete = 1U;
    return MF_BACKEND_SUCCESS;
  }
  return (*q_ptr)->queue->poll_timeline(tl, out_complete);
}

mf_backend_status_v1 vuni_wait_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event,
                                     std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* e_ptr = inst->events.find(event);
  if (e_ptr == nullptr || !(*e_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::uint64_t tl = (*e_ptr)->timeline.load(std::memory_order_acquire);
  const mf_backend_queue_v1 qid = (*e_ptr)->queue_id.load(std::memory_order_relaxed);
  if (tl == 0U || qid == 0U) {
    return MF_BACKEND_SUCCESS;
  }
  auto* q_ptr = inst->queues.find(qid);
  if (q_ptr == nullptr || !(*q_ptr)) {
    return MF_BACKEND_SUCCESS;
  }
  return (*q_ptr)->queue->wait_timeline(tl, timeout_ns);
}

mf_backend_status_v1 vuni_synchronize_queue(mf_backend_instance_v1 instance,
                                            mf_backend_queue_v1 queue, std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  auto* q_ptr = inst->queues.find(queue);
  if (q_ptr == nullptr || !(*q_ptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return (*q_ptr)->queue->synchronize(timeout_ns);
}

mf_backend_status_v1 vuni_read_metrics(mf_backend_instance_v1 instance, std::uint32_t device_index,
                                       mf_backend_metrics_v1* metrics) {
  auto inst = lookup_instance(instance);
  if (!inst || metrics == nullptr || metrics->struct_size < sizeof(mf_backend_metrics_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::shared_lock lock(inst->table_mutex);
  if (!inst->uni || device_index >= inst->uni->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::uint64_t committed = 0U;
  std::uint64_t completed = 0U;
  std::uint64_t mem_used = 0U;
  inst->contexts.for_each(
      [&](std::uint64_t, const std::unique_ptr<ContextRecord>& crec) {
        if (crec && crec->device_index == device_index && crec->device) {
          committed += crec->device->committed_work_items.load(std::memory_order_relaxed);
          completed += crec->device->completed_work_items.load(std::memory_order_relaxed);
          mem_used += crec->device->active_memory_bytes.load(std::memory_order_relaxed);
        }
      });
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
    ext.begin_capture = &vuni_begin_capture;
    ext.end_capture = &vuni_end_capture;
    ext.replay_graph = &vuni_replay_graph;
    ext.destroy_graph = &vuni_destroy_graph;
    ext.import_host_memory = &vuni_import_host_memory;
    ext.queue_wait_event = &vuni_queue_wait_event;
    ext.get_memory_info = &vuni_get_memory_info;
    ext.allocate_host_cached = &vuni_allocate_host_cached;
    ext.submit_raw_bda = &vuni_submit_raw_bda;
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
