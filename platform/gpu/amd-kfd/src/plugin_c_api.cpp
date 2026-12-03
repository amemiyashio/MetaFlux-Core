/* Pure-hardware AMD KFD dynamic backend plugin exporting mf_backend_api_v1 +
 * MF_BACKEND_EXT_FASTPATH_V1. Depends strictly on MetaFlux::ExecutionAmdKfd
 * and MetaFlux::BackendPluginApi (zero compute.* or runtime.* coupling). */
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/queue.hpp"
#include "metaflux/backend/api.h"
#include "metaflux/backend/slot_table.hpp"
#include "metaflux/backend/execution.h"
#include "metaflux/platform/amd_power.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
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

template <typename T>
using FlatSlotTable = metaflux::backend::SlotTable<T>;

struct ContextRecord {
  std::uint32_t device_index = 0U;
  std::unique_ptr<kfd::KfdDevice> device;
  std::unique_ptr<kfd::KfdMemoryPool> pool;
};

struct QueueRecord {
  static constexpr std::size_t kFenceRingSize = 16U;

  mf_backend_context_v1 context_id = 0U;
  std::unique_ptr<kfd::KfdQueue> queue;
  std::mutex submit_mutex;
  std::array<std::shared_ptr<kfd::KfdFence>, kFenceRingSize> sync_fences{};
  std::size_t fence_cursor = 0U;
  std::shared_ptr<kfd::KfdFence> last_fence;
  bool has_deferred_doorbell = false;
  bool has_untracked_work = false;
};

struct MemoryRecord {
  mf_backend_context_v1 context_id = 0U;
  std::shared_ptr<kfd::KfdBuffer> buffer;
  std::uint64_t byte_count = 0U;
  bool cpu_accessible = true;
};

struct EventRecord {
  mf_backend_context_v1 context_id = 0U;
  std::shared_ptr<kfd::KfdFence> fence;
  std::atomic<bool> armed{false};
};

struct ModuleRecord {
  std::uint32_t device_index = 0U;
  mf_backend_context_v1 context_id = 0U;
  std::shared_ptr<kfd::KfdKernel> kernel;
};

mf_backend_status_v1 sync_queue_record(QueueRecord& qrec, std::uint64_t timeout_ns) {
  std::shared_ptr<kfd::KfdFence> wait_fence;
  {
    std::lock_guard qlock(qrec.submit_mutex);
    if (qrec.has_deferred_doorbell && qrec.queue) {
      qrec.queue->flush_doorbell();
      qrec.has_deferred_doorbell = false;
    }
    if (qrec.has_untracked_work && qrec.queue) {
      auto& ring_fence = qrec.sync_fences[qrec.fence_cursor % QueueRecord::kFenceRingSize];
      qrec.fence_cursor = (qrec.fence_cursor + 1U) % QueueRecord::kFenceRingSize;
      if (ring_fence->read_value() != 0) {
        (void)ring_fence->wait_equal(0, std::chrono::nanoseconds(kDefaultTimeoutNs));
      }
      ring_fence->reset(1);
      const auto id =
          qrec.queue->submit_barrier(ring_fence.get(), nullptr, 0U, kfd::AqlCoherenceScope::System,
                                     true);
      if (id == 0U) {
        ring_fence->reset(0);
        return MF_BACKEND_DEVICE_LOST;
      }
      qrec.last_fence = ring_fence;
      qrec.has_untracked_work = false;
    }
    wait_fence = qrec.last_fence;
  }
  if (!wait_fence) {
    return MF_BACKEND_SUCCESS;
  }
  const auto timeout = std::chrono::nanoseconds(timeout_ns > 0U ? timeout_ns : kDefaultTimeoutNs);
  if (!wait_fence->wait_equal(0, timeout)) {
    return MF_BACKEND_TIMEOUT;
  }
  {
    std::lock_guard qlock(qrec.submit_mutex);
    if (qrec.last_fence == wait_fence) {
      qrec.last_fence.reset();
    }
  }
  return MF_BACKEND_SUCCESS;
}

struct PowerControllerDeleter {
  void operator()(mf_amd_power_controller_t* ctrl) const noexcept {
    mf_amd_power_destroy(ctrl);
  }
};

struct AmdKfdInstance {
  std::shared_mutex table_mutex;
  std::vector<kfd::GpuDeviceInfo> devices;
  std::vector<std::unique_ptr<mf_amd_power_controller_t, PowerControllerDeleter>> power_controllers;
  FlatSlotTable<std::shared_ptr<ContextRecord>> contexts;
  FlatSlotTable<std::shared_ptr<QueueRecord>> queues;
  FlatSlotTable<MemoryRecord> memories;
  FlatSlotTable<std::shared_ptr<EventRecord>> events;
  FlatSlotTable<ModuleRecord> modules;

  ~AmdKfdInstance() {
    std::unique_lock lock(table_mutex);
    queues.for_each([](std::uint64_t, const std::shared_ptr<QueueRecord>& qrec) {
      if (qrec) {
        (void)sync_queue_record(*qrec, kDefaultTimeoutNs);
      }
    });
    events.clear();
    queues.clear();
    modules.clear();
    memories.clear();
    contexts.for_each([](std::uint64_t, const std::shared_ptr<ContextRecord>& crec) {
      if (crec && crec->pool)
        crec->pool->shutdown();
      if (crec && crec->device)
        crec->device->shutdown();
    });
    contexts.clear();
    power_controllers.clear(); // RAII restore any mutated AMD power/DPM/ACPI states.
  }
};

std::shared_mutex g_registry_mutex;
FlatSlotTable<std::shared_ptr<AmdKfdInstance>> g_instances;

std::shared_ptr<AmdKfdInstance> lookup_instance(mf_backend_instance_v1 id) {
  std::shared_lock lock(g_registry_mutex);
  const auto* found = g_instances.find(id);
  return found != nullptr ? *found : nullptr;
}

class KernargPacker final {
public:
  static constexpr std::size_t kStackCap = 256U;

  void align(std::size_t a) {
    const std::size_t rem = size_ % a;
    if (rem != 0U) {
      const std::size_t pad = a - rem;
      append_zeros(pad);
    }
  }

  void append(const void* src, std::size_t len) {
    if (len == 0U)
      return;
    if (!using_heap_ && size_ + len <= kStackCap) {
      std::memcpy(stack_buf_.data() + size_, src, len);
      size_ += len;
      return;
    }
    spill_to_heap(size_ + len);
    const auto* bytes = static_cast<const std::uint8_t*>(src);
    heap_buf_.insert(heap_buf_.end(), bytes, bytes + len);
    size_ = heap_buf_.size();
  }

  [[nodiscard]] const std::uint8_t* data() const noexcept {
    return using_heap_ ? heap_buf_.data() : stack_buf_.data();
  }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] bool empty() const noexcept { return size_ == 0U; }

private:
  void append_zeros(std::size_t n) {
    if (!using_heap_ && size_ + n <= kStackCap) {
      std::memset(stack_buf_.data() + size_, 0, n);
      size_ += n;
      return;
    }
    spill_to_heap(size_ + n);
    heap_buf_.resize(heap_buf_.size() + n, 0U);
    size_ = heap_buf_.size();
  }

  void spill_to_heap(std::size_t reserve_bytes) {
    if (!using_heap_) {
      heap_buf_.reserve(std::max<std::size_t>(reserve_bytes, kStackCap * 2U));
      heap_buf_.assign(stack_buf_.data(), stack_buf_.data() + size_);
      using_heap_ = true;
    }
  }

  alignas(8) std::array<std::uint8_t, kStackCap> stack_buf_{};
  std::vector<std::uint8_t> heap_buf_;
  std::size_t size_ = 0U;
  bool using_heap_ = false;
};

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
    inst->power_controllers.reserve(inst->devices.size());
    for (const auto& dinfo : inst->devices) {
      mf_amd_power_device_selector_t sel{};
      sel.vendor_id = dinfo.vendor_id != 0U ? dinfo.vendor_id : MF_AMD_PCI_VENDOR_ID;
      sel.device_id = dinfo.device_id;
      sel.gfx_ip = dinfo.gfx_ip;
      sel.is_integrated_apu = (dinfo.gfx_ip == 1103U) ? 1U : 0U;
      sel.cu_count = dinfo.cu_count;
      sel.drm_render_minor = dinfo.drm_render_minor;
      sel.drm_card_index = -1;
      sel.is_kfd_backend = 1U;
      std::unique_ptr<mf_amd_power_controller_t, PowerControllerDeleter> ctrl(
          mf_amd_power_create(&sel));
      if (ctrl) {
        mf_power_caps_v1 pcaps{};
        pcaps.struct_size = static_cast<std::uint32_t>(sizeof(pcaps));
        if (mf_amd_power_query_caps(ctrl.get(), &pcaps) == MF_BACKEND_SUCCESS) {
          mf_power_policy_v1 env_pol{};
          if (mf_amd_power_resolve_from_environment(&pcaps, 1U, nullptr, nullptr, &env_pol) ==
                  MF_BACKEND_SUCCESS &&
              (env_pol.mode != MF_POWER_MODE_AUTO ||
               env_pol.wait_policy != MF_POWER_WAIT_AUTO ||
               (env_pol.flags & MF_POWER_FLAG_EXPLICIT_SPIN_US) != 0U)) {
            (void)mf_amd_power_apply_policy(ctrl.get(), &env_pol, nullptr);
            kfd::KfdFence::set_wait_policy(env_pol.wait_policy, env_pol.spin_threshold_us);
          }
        }
      }
      inst->power_controllers.push_back(std::move(ctrl));
    }
    std::unique_lock lock(g_registry_mutex);
    *out_instance = g_instances.emplace(std::move(inst));
    return MF_BACKEND_SUCCESS;
  } catch (...) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }
}

void amd_kfd_destroy_instance(mf_backend_instance_v1 instance) {
  std::shared_ptr<AmdKfdInstance> owned;
  {
    std::unique_lock lock(g_registry_mutex);
    auto* found = g_instances.find(instance);
    if (found == nullptr)
      return;
    owned = std::move(*found);
    g_instances.erase(instance);
  }
}

mf_backend_status_v1 amd_kfd_enumerate_devices(mf_backend_instance_v1 instance,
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
  std::unique_lock lock(inst->table_mutex);
  if (inst->devices.empty())
    return MF_BACKEND_UNSUPPORTED;
  if (device_index >= inst->devices.size())
    return MF_BACKEND_INVALID_ARGUMENT;

  auto crec = std::make_shared<ContextRecord>();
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
  *out_context = inst->contexts.emplace(std::move(crec));
  return MF_BACKEND_SUCCESS;
}

void amd_kfd_destroy_context(mf_backend_instance_v1 instance, mf_backend_context_v1 context) {
  auto inst = lookup_instance(instance);
  if (!inst || context == 0U)
    return;
  std::unique_lock lock(inst->table_mutex);
  auto* ctx_ptr = inst->contexts.find(context);
  if (ctx_ptr == nullptr || !(*ctx_ptr))
    return;
  inst->queues.for_each([context](std::uint64_t, const std::shared_ptr<QueueRecord>& q) {
    if (q && q->context_id == context) {
      (void)sync_queue_record(*q, kDefaultTimeoutNs);
    }
  });
  inst->events.erase_if([context](std::uint64_t, const std::shared_ptr<EventRecord>& e) {
    return e && e->context_id == context;
  });
  inst->queues.erase_if([context](std::uint64_t, const std::shared_ptr<QueueRecord>& q) {
    return q && q->context_id == context;
  });
  inst->modules.erase_if([context](std::uint64_t, const ModuleRecord& m) {
    return m.context_id == context;
  });
  inst->memories.erase_if([context](std::uint64_t, const MemoryRecord& mem) {
    return mem.context_id == context;
  });
  if ((*ctx_ptr)->pool)
    (*ctx_ptr)->pool->shutdown();
  if ((*ctx_ptr)->device)
    (*ctx_ptr)->device->shutdown();
  inst->contexts.erase(context);
}

mf_backend_status_v1 amd_kfd_create_queue(mf_backend_instance_v1 instance,
                                          mf_backend_context_v1 context,
                                          mf_backend_queue_v1* out_queue) {
  auto inst = lookup_instance(instance);
  if (!inst || out_queue == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_queue = 0U;
  std::unique_lock lock(inst->table_mutex);
  const auto* c_ptr = inst->contexts.find(context);
  if (c_ptr == nullptr || !(*c_ptr))
    return MF_BACKEND_INVALID_ARGUMENT;
  auto qrec = std::make_shared<QueueRecord>();
  qrec->context_id = context;
  qrec->queue = std::make_unique<kfd::KfdQueue>();
  if (qrec->queue->initialize(*(*c_ptr)->device, *(*c_ptr)->pool) != kfd::AmdgpuStatus::Success) {
    return MF_BACKEND_INTERNAL_ERROR;
  }
  for (std::size_t i = 0U; i < QueueRecord::kFenceRingSize; ++i) {
    qrec->sync_fences[i] = std::make_shared<kfd::KfdFence>(*(*c_ptr)->pool);
    qrec->sync_fences[i]->reset(0);
  }
  *out_queue = inst->queues.emplace(std::move(qrec));
  return MF_BACKEND_SUCCESS;
}

void amd_kfd_destroy_queue(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U)
    return;
  std::shared_ptr<QueueRecord> owned;
  {
    std::unique_lock lock(inst->table_mutex);
    auto* q_ptr = inst->queues.find(queue);
    if (q_ptr == nullptr)
      return;
    owned = std::move(*q_ptr);
    inst->queues.erase(queue);
  }
  if (owned) {
    (void)sync_queue_record(*owned, kDefaultTimeoutNs);
  }
}

mf_backend_status_v1 amd_kfd_allocate_memory_ex(mf_backend_instance_v1 instance,
                                                mf_backend_context_v1 context,
                                                std::uint64_t byte_count, std::uint64_t alignment,
                                                std::uint32_t memory_flags,
                                                mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || byte_count == 0ULL)
    return MF_BACKEND_INVALID_ARGUMENT;
  if (alignment != 0U && (alignment & (alignment - 1U)) != 0U)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_memory = 0U;
  std::unique_lock lock(inst->table_mutex);
  const auto* c_ptr = inst->contexts.find(context);
  if (c_ptr == nullptr || !(*c_ptr))
    return MF_BACKEND_INVALID_ARGUMENT;

  const bool request_device_local =
      (memory_flags & MF_BACKEND_MEM_DEVICE_LOCAL) != 0U &&
      (memory_flags & (MF_BACKEND_MEM_HOST_CACHED | MF_BACKEND_MEM_HOST_PINNED |
                       MF_BACKEND_MEM_REBAR_UNIFIED)) == 0U;
  std::shared_ptr<kfd::KfdBuffer> buf;
  if (request_device_local) {
    buf = (*c_ptr)->pool->allocate_gpu_local(static_cast<std::size_t>(byte_count));
  }
  if (!buf || !buf->is_valid()) {
    buf = (*c_ptr)->pool->allocate_shared_host(static_cast<std::size_t>(byte_count));
  }
  if (!buf || !buf->is_valid() || buf->cpu_ptr() == nullptr)
    return MF_BACKEND_OUT_OF_MEMORY;
  *out_memory = inst->memories.emplace(MemoryRecord{context, std::move(buf), byte_count, true});
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 amd_kfd_allocate_memory(mf_backend_instance_v1 instance,
                                             mf_backend_context_v1 context,
                                             std::uint64_t byte_count, std::uint64_t alignment,
                                             mf_backend_memory_v1* out_memory) {
  return amd_kfd_allocate_memory_ex(instance, context, byte_count, alignment, MF_BACKEND_MEM_DEFAULT,
                                    out_memory);
}

void amd_kfd_free_memory(mf_backend_instance_v1 instance, mf_backend_memory_v1 memory) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U)
    return;
  std::unique_lock lock(inst->table_mutex);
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

  std::unique_lock lock(inst->table_mutex);
  if (inst->devices.empty())
    return MF_BACKEND_UNSUPPORTED;
  if (device_index >= inst->devices.size())
    return MF_BACKEND_INVALID_ARGUMENT;

  mf_backend_context_v1 ctx_id = 0U;
  std::shared_ptr<ContextRecord> crec;
  inst->contexts.for_each([&](std::uint64_t cid, const std::shared_ptr<ContextRecord>& rec) {
    if (!crec && rec && rec->device_index == device_index) {
      ctx_id = cid;
      crec = rec;
    }
  });
  if (!crec) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  auto kernel = std::make_shared<kfd::KfdKernel>();
  if (kernel->load_from_memory(*crec->device, elf_bytes, elf_size, symbol_name) !=
          kfd::AmdgpuStatus::Success ||
      !kernel->is_valid()) {
    return MF_BACKEND_COMPILATION_FAILED;
  }
  *out_module = inst->modules.emplace(ModuleRecord{device_index, ctx_id, std::move(kernel)});
  return MF_BACKEND_SUCCESS;
}

void amd_kfd_unload_module(mf_backend_instance_v1 instance, mf_backend_module_v1 module) {
  auto inst = lookup_instance(instance);
  if (!inst || module == 0U)
    return;
  std::unique_lock lock(inst->table_mutex);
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

  std::shared_ptr<QueueRecord> qrec;
  std::shared_ptr<EventRecord> ev;
  std::shared_ptr<kfd::KfdBuffer> dst_buf;
  std::shared_ptr<kfd::KfdBuffer> src_buf;
  const bool host_src = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_SOURCE) != 0U;
  const bool host_dst = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_DESTINATION) != 0U;

  {
    std::shared_lock lock(inst->table_mutex);
    const auto* q_ptr = inst->queues.find(queue);
    if (q_ptr == nullptr || !(*q_ptr))
      return MF_BACKEND_INVALID_ARGUMENT;
    qrec = *q_ptr;

    if (completion_event != 0U) {
      const auto* e_ptr = inst->events.find(completion_event);
      if (e_ptr == nullptr || !(*e_ptr) || (*e_ptr)->context_id != qrec->context_id)
        return MF_BACKEND_INVALID_ARGUMENT;
      ev = *e_ptr;
    }

    const MemoryRecord* dst_rec = host_dst ? nullptr : inst->memories.find(copy->destination);
    const MemoryRecord* src_rec = host_src ? nullptr : inst->memories.find(copy->source);
    if ((!host_dst && dst_rec == nullptr) || (!host_src && src_rec == nullptr))
      return MF_BACKEND_INVALID_ARGUMENT;
    if (dst_rec != nullptr) {
      if (dst_rec->context_id != qrec->context_id || !dst_rec->cpu_accessible ||
          dst_rec->buffer->cpu_ptr() == nullptr || copy->destination_offset > dst_rec->byte_count ||
          copy->byte_count > dst_rec->byte_count - copy->destination_offset) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      dst_buf = dst_rec->buffer;
    }
    if (src_rec != nullptr) {
      if (src_rec->context_id != qrec->context_id || !src_rec->cpu_accessible ||
          src_rec->buffer->cpu_ptr() == nullptr || copy->source_offset > src_rec->byte_count ||
          copy->byte_count > src_rec->byte_count - copy->source_offset) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      src_buf = src_rec->buffer;
    }
  }

  // Drain any pending async GPU work on this queue before host-side memmove (no table_mutex held).
  const auto sync_st = sync_queue_record(*qrec, kDefaultTimeoutNs);
  if (sync_st != MF_BACKEND_SUCCESS)
    return sync_st;

  auto* dst_ptr = dst_buf
                      ? (static_cast<std::uint8_t*>(dst_buf->cpu_ptr()) + copy->destination_offset)
                      : (reinterpret_cast<std::uint8_t*>(
                             static_cast<std::uintptr_t>(copy->destination)) +
                         copy->destination_offset);
  const auto* src_ptr =
      src_buf
          ? (static_cast<const std::uint8_t*>(src_buf->cpu_ptr()) + copy->source_offset)
          : (reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(copy->source)) +
             copy->source_offset);
  std::memmove(dst_ptr, src_ptr, static_cast<std::size_t>(copy->byte_count));
  if (ev && ev->fence) {
    ev->fence->reset(0);
    ev->armed.store(true, std::memory_order_release);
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

  std::shared_ptr<QueueRecord> qrec;
  std::shared_ptr<ContextRecord> crec;
  std::shared_ptr<kfd::KfdKernel> kernel_ptr;
  std::shared_ptr<EventRecord> ev;
  KernargPacker packed_kargs;

  {
    std::shared_lock lock(inst->table_mutex);
    const auto* q_ptr = inst->queues.find(queue);
    const auto* m_ptr = inst->modules.find(launch->module);
    if (q_ptr == nullptr || !(*q_ptr) || m_ptr == nullptr || !m_ptr->kernel ||
        m_ptr->context_id != (*q_ptr)->context_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    qrec = *q_ptr;
    kernel_ptr = m_ptr->kernel;

    const auto* c_ptr = inst->contexts.find(qrec->context_id);
    if (c_ptr == nullptr || !(*c_ptr))
      return MF_BACKEND_INVALID_ARGUMENT;
    crec = *c_ptr;

    if (completion_event != 0U) {
      const auto* e_ptr = inst->events.find(completion_event);
      if (e_ptr == nullptr || !(*e_ptr) || (*e_ptr)->context_id != qrec->context_id)
        return MF_BACKEND_INVALID_ARGUMENT;
      ev = *e_ptr;
    }

    const std::size_t arg_count =
        static_cast<std::size_t>(launch->argument_size / kPackedArgRecordSize);
    for (std::size_t i = 0U; i < arg_count; ++i) {
      const std::uint8_t* rec = launch->argument_bytes + i * kPackedArgRecordSize;
      std::uint32_t kind = 0U;
      std::uint32_t size_bytes = 0U;
      std::uint64_t val = 0U;
      std::memcpy(&kind, rec, sizeof(kind));
      std::memcpy(&size_bytes, rec + kPackedArgSizeOffset, sizeof(size_bytes));
      std::memcpy(&val, rec + kPackedArgValueOffset, sizeof(val));
      if (kind == kPackedArgKindBuffer) {
        const auto* mem = inst->memories.find(val);
        if (mem == nullptr || mem->context_id != qrec->context_id)
          return MF_BACKEND_INVALID_ARGUMENT;
        const std::uint64_t gpu_va = mem->buffer->gpu_va();
        packed_kargs.align(8U);
        packed_kargs.append(&gpu_va, sizeof(gpu_va));
      } else {
        const std::size_t sz = (size_bytes == 8U) ? 8U : 4U;
        packed_kargs.align(sz);
        if (sz == 8U) {
          packed_kargs.append(&val, sizeof(val));
        } else {
          const auto v32 = static_cast<std::uint32_t>(val);
          packed_kargs.append(&v32, sizeof(v32));
        }
      }
    }
  }

  const auto& kernel = *kernel_ptr;
  const std::size_t alloc_size =
      std::max<std::size_t>(packed_kargs.size(), kernel.kernarg_segment_size());
  std::uint64_t karg_gpu_va = 0U;
  if (alloc_size > 0U) {
    const auto alloc = crec->pool->allocate_kernarg_raw(alloc_size);
    if (!alloc.is_valid())
      return MF_BACKEND_OUT_OF_MEMORY;
    std::memset(alloc.cpu_ptr, 0, alloc_size);
    if (!packed_kargs.empty())
      std::memcpy(alloc.cpu_ptr, packed_kargs.data(), packed_kargs.size());
    karg_gpu_va = alloc.gpu_va;
  }

  const bool no_completion =
      ((launch->flags & MF_BACKEND_LAUNCH_NO_COMPLETION) != 0U) && !ev;
  const bool defer_doorbell = (launch->flags & MF_BACKEND_LAUNCH_DEFER_DOORBELL) != 0U;
  const kfd::AqlCoherenceScope scope =
      ((launch->flags & MF_BACKEND_LAUNCH_AGENT_COHERENCE) != 0U)
          ? kfd::AqlCoherenceScope::Agent
          : kfd::AqlCoherenceScope::System;
  const bool barrier = (launch->flags & MF_BACKEND_LAUNCH_NO_BARRIER) == 0U;
  const std::uint32_t group_segment_size =
      std::max<std::uint32_t>(kernel.group_segment_size(), launch->dynamic_shared_bytes);

  const std::uint32_t aql_gx = launch->grid[0] * launch->block[0];
  const std::uint32_t aql_gy = launch->grid[1] * launch->block[1];
  const std::uint32_t aql_gz = launch->grid[2] * launch->block[2];

  std::lock_guard qlock(qrec->submit_mutex);
  std::shared_ptr<kfd::KfdFence> target_fence;
  if (ev) {
    target_fence = ev->fence;
    target_fence->reset(1);
    ev->armed.store(true, std::memory_order_release);
  } else if (!no_completion) {
    target_fence = qrec->sync_fences[qrec->fence_cursor % QueueRecord::kFenceRingSize];
    qrec->fence_cursor = (qrec->fence_cursor + 1U) % QueueRecord::kFenceRingSize;
    if (target_fence->read_value() != 0) {
      if (!target_fence->wait_equal(0, std::chrono::nanoseconds(kDefaultTimeoutNs))) {
        return MF_BACKEND_TIMEOUT;
      }
    }
    target_fence->reset(1);
  }

  const auto dispatch_id = qrec->queue->submit_kernel(
      kernel.kernel_object(), karg_gpu_va, aql_gx, aql_gy, aql_gz,
      static_cast<std::uint16_t>(launch->block[0]), static_cast<std::uint16_t>(launch->block[1]),
      static_cast<std::uint16_t>(launch->block[2]), target_fence.get(), group_segment_size, scope,
      !defer_doorbell, barrier);
  if (dispatch_id == 0U) {
    if (target_fence)
      target_fence->reset(0);
    return MF_BACKEND_DEVICE_LOST;
  }

  if (target_fence) {
    qrec->last_fence = target_fence;
    qrec->has_untracked_work = false;
  } else {
    qrec->has_untracked_work = true;
  }
  if (defer_doorbell) {
    qrec->has_deferred_doorbell = true;
  } else {
    qrec->has_deferred_doorbell = false;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 amd_kfd_create_event(mf_backend_instance_v1 instance,
                                          mf_backend_context_v1 context,
                                          mf_backend_event_v1* out_event) {
  auto inst = lookup_instance(instance);
  if (!inst || out_event == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_event = 0U;
  std::unique_lock lock(inst->table_mutex);
  const auto* c_ptr = inst->contexts.find(context);
  if (c_ptr == nullptr || !(*c_ptr))
    return MF_BACKEND_INVALID_ARGUMENT;
  auto erec = std::make_shared<EventRecord>();
  erec->context_id = context;
  erec->fence = std::make_shared<kfd::KfdFence>(*(*c_ptr)->pool);
  erec->fence->reset(0);
  *out_event = inst->events.emplace(std::move(erec));
  return MF_BACKEND_SUCCESS;
}

void amd_kfd_destroy_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event) {
  auto inst = lookup_instance(instance);
  if (!inst || event == 0U)
    return;
  std::unique_lock lock(inst->table_mutex);
  inst->events.erase(event);
}

mf_backend_status_v1 amd_kfd_query_event(mf_backend_instance_v1 instance,
                                         mf_backend_event_v1 event, std::uint32_t* out_complete) {
  auto inst = lookup_instance(instance);
  if (!inst || out_complete == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_ptr<kfd::KfdFence> fence;
  {
    std::shared_lock lock(inst->table_mutex);
    const auto* e_ptr = inst->events.find(event);
    if (e_ptr == nullptr || !(*e_ptr))
      return MF_BACKEND_INVALID_ARGUMENT;
    fence = (*e_ptr)->fence;
  }
  *out_complete = (!fence || fence->read_value() == 0) ? 1U : 0U;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 amd_kfd_wait_event(mf_backend_instance_v1 instance,
                                        mf_backend_event_v1 event, std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_ptr<kfd::KfdFence> fence;
  {
    std::shared_lock lock(inst->table_mutex);
    const auto* e_ptr = inst->events.find(event);
    if (e_ptr == nullptr || !(*e_ptr))
      return MF_BACKEND_INVALID_ARGUMENT;
    fence = (*e_ptr)->fence;
  }
  if (!fence)
    return MF_BACKEND_SUCCESS;
  const auto timeout = std::chrono::nanoseconds(timeout_ns > 0U ? timeout_ns : kDefaultTimeoutNs);
  return fence->wait_equal(0, timeout) ? MF_BACKEND_SUCCESS : MF_BACKEND_TIMEOUT;
}

mf_backend_status_v1 amd_kfd_synchronize_queue(mf_backend_instance_v1 instance,
                                               mf_backend_queue_v1 queue,
                                               std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_ptr<QueueRecord> qrec;
  {
    std::shared_lock lock(inst->table_mutex);
    const auto* q_ptr = inst->queues.find(queue);
    if (q_ptr == nullptr || !(*q_ptr))
      return MF_BACKEND_INVALID_ARGUMENT;
    qrec = *q_ptr;
  }
  return sync_queue_record(*qrec, timeout_ns);
}

mf_backend_status_v1 amd_kfd_query_fastpath_caps(mf_backend_instance_v1 instance,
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
  const auto& src = inst->devices[device_index];
  std::memset(out_caps, 0, sizeof(*out_caps));
  out_caps->struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_fastpath_caps_v1));
  out_caps->preferred_subgroup_size = 32U;
  out_caps->max_push_constants_bytes = 256U;
  out_caps->max_shared_memory_bytes = 65536U;
  out_caps->capability_flags = MF_FASTPATH_CAP_HOST_MAPPED | MF_FASTPATH_CAP_DEVICE_LOCAL |
                               MF_FASTPATH_CAP_QUEUE_WAIT_EVENT | MF_FASTPATH_CAP_BATCH_COPY;
  out_caps->min_buffer_alignment = 256ULL;
  out_caps->min_host_import_alignment = 4096ULL;
  out_caps->device_local_bytes = src.vram_size_bytes;
  out_caps->host_visible_bytes = src.sys_mem_size_bytes;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 amd_kfd_get_memory_info(mf_backend_instance_v1 instance,
                                             mf_backend_memory_v1 memory, void** out_mapped_ptr,
                                             std::uint64_t* out_device_address) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  const auto* m = inst->memories.find(memory);
  if (m == nullptr || !m->buffer)
    return MF_BACKEND_INVALID_ARGUMENT;
  if (out_mapped_ptr != nullptr)
    *out_mapped_ptr = m->cpu_accessible ? m->buffer->cpu_ptr() : nullptr;
  if (out_device_address != nullptr)
    *out_device_address = m->buffer->gpu_va();
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 amd_kfd_create_queue_ex(mf_backend_instance_v1 instance,
                                             mf_backend_context_v1 context,
                                             std::uint32_t queue_kind, std::uint32_t flags,
                                             mf_backend_queue_v1* out_queue) {
  if (flags != 0U ||
      (queue_kind != MF_BACKEND_QUEUE_COMPUTE && queue_kind != MF_BACKEND_QUEUE_TRANSFER)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return amd_kfd_create_queue(instance, context, out_queue);
}

mf_backend_status_v1 amd_kfd_flush_queue(mf_backend_instance_v1 instance,
                                         mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_ptr<QueueRecord> qrec;
  {
    std::shared_lock lock(inst->table_mutex);
    const auto* q_ptr = inst->queues.find(queue);
    if (q_ptr == nullptr || !(*q_ptr))
      return MF_BACKEND_INVALID_ARGUMENT;
    qrec = *q_ptr;
  }
  std::lock_guard qlock(qrec->submit_mutex);
  if (qrec->has_deferred_doorbell && qrec->queue) {
    qrec->queue->flush_doorbell();
    qrec->has_deferred_doorbell = false;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 amd_kfd_queue_wait_event(mf_backend_instance_v1 instance,
                                              mf_backend_queue_v1 queue,
                                              mf_backend_event_v1 event) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U || event == 0U)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_ptr<QueueRecord> qrec;
  std::shared_ptr<kfd::KfdFence> dep_fence;
  {
    std::shared_lock lock(inst->table_mutex);
    const auto* q_ptr = inst->queues.find(queue);
    const auto* e_ptr = inst->events.find(event);
    if (q_ptr == nullptr || !(*q_ptr) || e_ptr == nullptr || !(*e_ptr) ||
        (*q_ptr)->context_id != (*e_ptr)->context_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    qrec = *q_ptr;
    dep_fence = (*e_ptr)->fence;
  }
  if (!dep_fence || dep_fence->read_value() == 0)
    return MF_BACKEND_SUCCESS;
  const kfd::KfdFence* deps[1] = {dep_fence.get()};
  std::lock_guard qlock(qrec->submit_mutex);
  const auto id =
      qrec->queue->submit_barrier(nullptr, deps, 1U, kfd::AqlCoherenceScope::System, true);
  if (id == 0U)
    return MF_BACKEND_DEVICE_LOST;
  qrec->has_deferred_doorbell = false;
  qrec->has_untracked_work = true;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 amd_kfd_copy_batch(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                        const mf_backend_copy_v1* copies, std::uint32_t copy_count,
                                        mf_backend_event_v1 completion_event) {
  if (copy_count == 0U)
    return MF_BACKEND_SUCCESS;
  if (copies == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  for (std::uint32_t i = 0U; i < copy_count; ++i) {
    const mf_backend_event_v1 ev = (i + 1U == copy_count) ? completion_event : 0U;
    const auto st = amd_kfd_copy(instance, queue, &copies[i], ev);
    if (st != MF_BACKEND_SUCCESS)
      return st;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 amd_kfd_import_host_unsupported(mf_backend_instance_v1, mf_backend_context_v1,
                                                     void*, std::uint64_t, mf_backend_memory_v1*) {
  return MF_BACKEND_UNSUPPORTED;
}

mf_backend_status_v1 amd_kfd_capture_unsupported(mf_backend_instance_v1, mf_backend_queue_v1) {
  return MF_BACKEND_UNSUPPORTED;
}

mf_backend_status_v1 amd_kfd_end_capture_unsupported(mf_backend_instance_v1, mf_backend_queue_v1,
                                                     mf_backend_graph_v1*) {
  return MF_BACKEND_UNSUPPORTED;
}

mf_backend_status_v1 amd_kfd_replay_unsupported(mf_backend_instance_v1, mf_backend_queue_v1,
                                                mf_backend_graph_v1, mf_backend_event_v1) {
  return MF_BACKEND_UNSUPPORTED;
}

void amd_kfd_destroy_graph_noop(mf_backend_instance_v1, mf_backend_graph_v1) {}

mf_backend_status_v1 amd_kfd_submit_raw_unsupported(mf_backend_instance_v1, mf_backend_queue_v1,
                                                    mf_backend_module_v1, const void*,
                                                    std::uint32_t, std::uint32_t, std::uint32_t,
                                                    std::uint32_t, std::uint32_t) {
  return MF_BACKEND_UNSUPPORTED;
}

mf_backend_status_v1 amd_kfd_query_power_caps(mf_backend_instance_v1 instance,
                                              std::uint32_t device_index,
                                              mf_power_caps_v1* out_caps) {
  auto inst = lookup_instance(instance);
  if (!inst || out_caps == nullptr || out_caps->struct_size < sizeof(mf_power_caps_v1))
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  if (device_index >= inst->power_controllers.size() || !inst->power_controllers[device_index])
    return MF_BACKEND_INVALID_ARGUMENT;
  return mf_amd_power_query_caps(inst->power_controllers[device_index].get(), out_caps);
}

mf_backend_status_v1 amd_kfd_get_power_policy(mf_backend_instance_v1 instance,
                                              std::uint32_t device_index,
                                              mf_power_policy_v1* out_policy) {
  auto inst = lookup_instance(instance);
  if (!inst || out_policy == nullptr || out_policy->struct_size < sizeof(mf_power_policy_v1))
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  if (device_index >= inst->power_controllers.size() || !inst->power_controllers[device_index])
    return MF_BACKEND_INVALID_ARGUMENT;
  return mf_amd_power_get_policy(inst->power_controllers[device_index].get(), out_policy);
}

mf_backend_status_v1 amd_kfd_set_power_policy(mf_backend_instance_v1 instance,
                                              std::uint32_t device_index,
                                              const mf_power_policy_v1* policy,
                                              mf_power_telemetry_v1* out_telemetry) {
  auto inst = lookup_instance(instance);
  if (!inst || policy == nullptr || policy->struct_size < sizeof(mf_power_policy_v1))
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  if (device_index >= inst->power_controllers.size() || !inst->power_controllers[device_index])
    return MF_BACKEND_INVALID_ARGUMENT;
  auto* ctrl = inst->power_controllers[device_index].get();
  const auto st = mf_amd_power_apply_policy(ctrl, policy, out_telemetry);
  mf_power_policy_v1 active{};
  active.struct_size = static_cast<std::uint32_t>(sizeof(active));
  if (mf_amd_power_get_policy(ctrl, &active) == MF_BACKEND_SUCCESS) {
    kfd::KfdFence::set_wait_policy(active.wait_policy, active.spin_threshold_us);
  }
  return st;
}

mf_backend_status_v1 amd_kfd_read_power_telemetry(mf_backend_instance_v1 instance,
                                                  std::uint32_t device_index,
                                                  mf_power_telemetry_v1* out_telemetry) {
  auto inst = lookup_instance(instance);
  if (!inst || out_telemetry == nullptr ||
      out_telemetry->struct_size < sizeof(mf_power_telemetry_v1))
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  if (device_index >= inst->power_controllers.size() || !inst->power_controllers[device_index])
    return MF_BACKEND_INVALID_ARGUMENT;
  return mf_amd_power_read_telemetry(inst->power_controllers[device_index].get(), out_telemetry);
}

mf_backend_status_v1 amd_kfd_restore_power_defaults(mf_backend_instance_v1 instance,
                                                    std::uint32_t device_index) {
  auto inst = lookup_instance(instance);
  if (!inst)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::shared_lock lock(inst->table_mutex);
  if (device_index >= inst->power_controllers.size() || !inst->power_controllers[device_index])
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto st = mf_amd_power_restore(inst->power_controllers[device_index].get());
  kfd::KfdFence::set_wait_policy(MF_POWER_WAIT_AUTO, 200U);
  return st;
}

const mf_backend_api_v1* mf_backend_get_api_v1(void) {
  static const mf_backend_power_ext_v1 kPowerExt = [] {
    mf_backend_power_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_POWER_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_power_ext_v1));
    ext.header.next = nullptr;
    ext.query_power_caps = &amd_kfd_query_power_caps;
    ext.get_power_policy = &amd_kfd_get_power_policy;
    ext.set_power_policy = &amd_kfd_set_power_policy;
    ext.read_power_telemetry = &amd_kfd_read_power_telemetry;
    ext.restore_power_defaults = &amd_kfd_restore_power_defaults;
    return ext;
  }();

  static const mf_backend_fastpath_ext_v1 kFastpathExt = [] {
    mf_backend_fastpath_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_FASTPATH_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_fastpath_ext_v1));
    ext.header.next = &kPowerExt;
    ext.query_fastpath_caps = &amd_kfd_query_fastpath_caps;
    ext.allocate_memory_ex = &amd_kfd_allocate_memory_ex;
    ext.import_host_memory = &amd_kfd_import_host_unsupported;
    ext.get_memory_info = &amd_kfd_get_memory_info;
    ext.create_queue_ex = &amd_kfd_create_queue_ex;
    ext.flush_queue = &amd_kfd_flush_queue;
    ext.queue_wait_event = &amd_kfd_queue_wait_event;
    ext.copy_batch = &amd_kfd_copy_batch;
    ext.begin_capture = &amd_kfd_capture_unsupported;
    ext.end_capture = &amd_kfd_end_capture_unsupported;
    ext.replay_graph = &amd_kfd_replay_unsupported;
    ext.destroy_graph = &amd_kfd_destroy_graph_noop;
    ext.submit_raw = &amd_kfd_submit_raw_unsupported;
    return ext;
  }();

  static const mf_backend_descriptor_ext_v1 kDescriptor = [] {
    mf_backend_descriptor_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_DESCRIPTOR_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_descriptor_ext_v1));
    ext.header.next = &kFastpathExt;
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
