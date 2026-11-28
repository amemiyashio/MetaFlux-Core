#include "uni_queue.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace metaflux::platform::vulkan_uni {
namespace {

constexpr std::size_t kPackedArgRecordSize = 48U;
constexpr std::size_t kPackedArgSizeOffset = 8U;
constexpr std::size_t kPackedArgValueOffset = 24U;
constexpr std::uint32_t kPackedArgKindBuffer = 1U;
constexpr std::uint64_t kDefaultTimeoutNs = UINT64_C(10000000000);
constexpr std::uint32_t kFallbackMaxSetsPerSlot = 64U;

std::uint32_t read_env_u32(const char* name, std::uint32_t fallback, std::uint32_t min_val,
                           std::uint32_t max_val) noexcept {
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') {
    return fallback;
  }
  char* end = nullptr;
  const unsigned long parsed = std::strtoul(raw, &end, 10);
  if (end == raw || *end != '\0') {
    return fallback;
  }
  return static_cast<std::uint32_t>(
      std::clamp<unsigned long>(parsed, min_val, max_val));
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#elif defined(__aarch64__)
  __asm__ volatile("yield" ::: "memory");
#endif
}

std::size_t align_up_sz(std::size_t v, std::size_t a) noexcept {
  return (v + (a - 1U)) & ~(a - 1U);
}

} // namespace

UniQueue::UniQueue(UniDevice& device) : device_(device) {
  batch_limit_ = read_env_u32("METAFLUX_VULKAN_UNI_BATCH_SIZE", 32U, 1U, 256U);
  spin_us_ = read_env_u32("METAFLUX_VULKAN_UNI_SPIN_US", 20U, 0U, 5000U);
}

UniQueue::~UniQueue() noexcept { destroy_handles(); }

void UniQueue::destroy_handles() noexcept {
  std::lock_guard lock(mutex_);
  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  if (dev != VK_NULL_HANDLE) {
    (void)flush_locked();
    if (submitted_timeline_ > completed_timeline_ && timeline_sem_ != VK_NULL_HANDLE) {
      (void)wait_timeline_locked(submitted_timeline_, kDefaultTimeoutNs);
    } else if (queue_ != VK_NULL_HANDLE && d.queue_wait_idle != nullptr) {
      std::lock_guard qlock(device_.queue_submit_mutex(queue_index_));
      (void)d.queue_wait_idle(queue_);
    }

    for (auto& slot : slots_) {
      if (slot.fallback_pool != VK_NULL_HANDLE && d.destroy_descriptor_pool != nullptr) {
        d.destroy_descriptor_pool(dev, slot.fallback_pool, nullptr);
        slot.fallback_pool = VK_NULL_HANDLE;
      }
      slot.cmd = VK_NULL_HANDLE;
      slot.recording = false;
    }
    if (command_pool_ != VK_NULL_HANDLE && d.destroy_command_pool != nullptr) {
      d.destroy_command_pool(dev, command_pool_, nullptr);
      command_pool_ = VK_NULL_HANDLE;
    }
    if (timeline_sem_ != VK_NULL_HANDLE && d.destroy_semaphore != nullptr) {
      d.destroy_semaphore(dev, timeline_sem_, nullptr);
      timeline_sem_ = VK_NULL_HANDLE;
    }
  }
  queue_ = VK_NULL_HANDLE;
}

mf_backend_status_v1 UniQueue::initialize() noexcept {
  std::lock_guard lock(mutex_);
  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  if (dev == VK_NULL_HANDLE) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  queue_ = device_.acquire_compute_queue(&queue_index_);
  if (queue_ == VK_NULL_HANDLE) {
    return MF_BACKEND_INTERNAL_ERROR;
  }

  VkSemaphoreTypeCreateInfo sem_type{};
  sem_type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
  sem_type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  sem_type.initialValue = 0U;

  VkSemaphoreCreateInfo sem_info{};
  sem_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  sem_info.pNext = &sem_type;
  if (d.create_semaphore(dev, &sem_info, nullptr, &timeline_sem_) != VK_SUCCESS) {
    return MF_BACKEND_INTERNAL_ERROR;
  }

  VkCommandPoolCreateInfo pool_info{};
  pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pool_info.flags =
      VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
  pool_info.queueFamilyIndex = device_.info().compute_family_index;
  if (d.create_command_pool(dev, &pool_info, nullptr, &command_pool_) != VK_SUCCESS) {
    return MF_BACKEND_INTERNAL_ERROR;
  }

  std::array<VkCommandBuffer, kCommandRingSlots> cbs{};
  VkCommandBufferAllocateInfo cb_alloc{};
  cb_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cb_alloc.commandPool = command_pool_;
  cb_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cb_alloc.commandBufferCount = kCommandRingSlots;
  if (d.allocate_command_buffers(dev, &cb_alloc, cbs.data()) != VK_SUCCESS) {
    return MF_BACKEND_INTERNAL_ERROR;
  }

  const bool need_fallback_pool = !device_.uses_push_descriptor();
  for (std::uint32_t i = 0U; i < kCommandRingSlots; ++i) {
    slots_[i].cmd = cbs[i];
    if (need_fallback_pool) {
      VkDescriptorPoolSize psz{};
      psz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      psz.descriptorCount = kFallbackMaxSetsPerSlot * kMaxSsboBindings;
      VkDescriptorPoolCreateInfo dp_info{};
      dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
      dp_info.maxSets = kFallbackMaxSetsPerSlot;
      dp_info.poolSizeCount = 1U;
      dp_info.pPoolSizes = &psz;
      if (d.create_descriptor_pool(dev, &dp_info, nullptr, &slots_[i].fallback_pool) !=
          VK_SUCCESS) {
        return MF_BACKEND_INTERNAL_ERROR;
      }
    }
  }
  return MF_BACKEND_SUCCESS;
}

bool UniQueue::has_pending_work() const noexcept {
  std::lock_guard lock(mutex_);
  return slots_[active_slot_].recording || (submitted_timeline_ > completed_timeline_);
}

mf_backend_status_v1 UniQueue::ensure_recording_locked() noexcept {
  auto& slot = slots_[active_slot_];
  if (slot.recording) {
    return MF_BACKEND_SUCCESS;
  }

  // Wait if this ring slot is still in flight on the GPU.
  if (slot.pending_timeline > completed_timeline_) {
    const auto wait_st = wait_timeline_locked(slot.pending_timeline, kDefaultTimeoutNs);
    if (wait_st != MF_BACKEND_SUCCESS) {
      return wait_st;
    }
  }

  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  if (slot.fallback_pool != VK_NULL_HANDLE) {
    if (d.reset_descriptor_pool(dev, slot.fallback_pool, 0U) != VK_SUCCESS) {
      return MF_BACKEND_INTERNAL_ERROR;
    }
  }
  if (d.reset_command_buffer(slot.cmd, 0U) != VK_SUCCESS) {
    return MF_BACKEND_INTERNAL_ERROR;
  }

  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (d.begin_command_buffer(slot.cmd, &begin) != VK_SUCCESS) {
    return MF_BACKEND_INTERNAL_ERROR;
  }

  slot.pending_timeline = next_timeline_++;
  slot.dispatch_count = 0U;
  slot.last_pipeline = VK_NULL_HANDLE;
  slot.recording = true;
  return MF_BACKEND_SUCCESS;
}

void UniQueue::emit_intra_batch_barrier_locked(VkCommandBuffer cmd) noexcept {
  VkMemoryBarrier2 barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
  barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
  barrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
  barrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                          VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;

  VkDependencyInfo dep{};
  dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
  dep.memoryBarrierCount = 1U;
  dep.pMemoryBarriers = &barrier;
  device_.ddisp().cmd_pipeline_barrier2(cmd, &dep);
}

void UniQueue::emit_flush_barrier_locked(VkCommandBuffer cmd) noexcept {
  VkMemoryBarrier2 barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
  barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
  barrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                         VK_PIPELINE_STAGE_2_COPY_BIT;
  barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT |
                          VK_ACCESS_2_TRANSFER_READ_BIT;

  VkDependencyInfo dep{};
  dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
  dep.memoryBarrierCount = 1U;
  dep.pMemoryBarriers = &barrier;
  device_.ddisp().cmd_pipeline_barrier2(cmd, &dep);
}

mf_backend_status_v1 UniQueue::flush_locked() noexcept {
  auto& slot = slots_[active_slot_];
  if (!slot.recording) {
    return MF_BACKEND_SUCCESS;
  }

  const auto& d = device_.ddisp();
  emit_flush_barrier_locked(slot.cmd);
  if (d.end_command_buffer(slot.cmd) != VK_SUCCESS) {
    slot.recording = false;
    return MF_BACKEND_INTERNAL_ERROR;
  }

  VkCommandBufferSubmitInfo cb_info{};
  cb_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
  cb_info.commandBuffer = slot.cmd;

  VkSemaphoreSubmitInfo sig_info{};
  sig_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
  sig_info.semaphore = timeline_sem_;
  sig_info.value = slot.pending_timeline;
  sig_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

  VkSubmitInfo2 sub_info{};
  sub_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
  sub_info.commandBufferInfoCount = 1U;
  sub_info.pCommandBufferInfos = &cb_info;
  sub_info.signalSemaphoreInfoCount = 1U;
  sub_info.pSignalSemaphoreInfos = &sig_info;

  VkResult res = VK_SUCCESS;
  {
    std::lock_guard qlock(device_.queue_submit_mutex(queue_index_));
    res = d.queue_submit2(queue_, 1U, &sub_info, VK_NULL_HANDLE);
  }
  slot.recording = false;
  if (res != VK_SUCCESS) {
    return res == VK_ERROR_DEVICE_LOST ? MF_BACKEND_DEVICE_LOST : MF_BACKEND_INTERNAL_ERROR;
  }

  submitted_timeline_ = slot.pending_timeline;
  active_slot_ = (active_slot_ + 1U) % kCommandRingSlots;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::record_dispatch(const UniPipeline& pipeline,
                                               const mf_backend_launch_v1& launch,
                                               const MemoryResolverFn& resolve_memory,
                                               std::uint64_t* out_timeline) noexcept {
  std::lock_guard lock(mutex_);
  const std::size_t arg_count =
      static_cast<std::size_t>(launch.argument_size / kPackedArgRecordSize);

  // Stack-only zero-heap-allocation staging for push constants and SSBO bindings.
  alignas(8) std::array<std::uint8_t, kMaxPushConstantBytes> push_buf{};
  std::size_t push_cursor = 0U;
  std::array<VkDescriptorBufferInfo, kMaxSsboBindings> ssbo_infos{};
  std::array<VkWriteDescriptorSet, kMaxSsboBindings> ssbo_writes{};
  std::uint32_t ssbo_count = 0U;

  const bool is_bda = (pipeline.mode() == MF_VULKAN_UNI_MODE_BDA_PUSH_CONST);
  const std::uint32_t pc_limit = device_.push_constant_limit();

  for (std::size_t i = 0U; i < arg_count; ++i) {
    const std::uint8_t* rec = launch.argument_bytes + i * kPackedArgRecordSize;
    std::uint32_t kind = 0U;
    std::uint32_t size_bytes = 0U;
    std::uint64_t val = 0U;
    std::memcpy(&kind, rec, sizeof(kind));
    std::memcpy(&size_bytes, rec + kPackedArgSizeOffset, sizeof(size_bytes));
    std::memcpy(&val, rec + kPackedArgValueOffset, sizeof(val));

    if (kind == kPackedArgKindBuffer) {
      UniAllocation alloc{};
      if (!resolve_memory(val, alloc)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      if (is_bda) {
        push_cursor = align_up_sz(push_cursor, 8U);
        if (push_cursor + sizeof(std::uint64_t) > pc_limit) {
          return MF_BACKEND_INVALID_ARGUMENT;
        }
        std::memcpy(push_buf.data() + push_cursor, &alloc.bda, sizeof(alloc.bda));
        push_cursor += sizeof(alloc.bda);
      } else {
        if (ssbo_count >= kMaxSsboBindings) {
          return MF_BACKEND_INVALID_ARGUMENT;
        }
        ssbo_infos[ssbo_count] = VkDescriptorBufferInfo{alloc.buffer, alloc.offset,
                                                        alloc.requested_size};
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstBinding = ssbo_count;
        w.descriptorCount = 1U;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &ssbo_infos[ssbo_count];
        ssbo_writes[ssbo_count] = w;
        ++ssbo_count;
      }
    } else {
      const std::size_t sz = (size_bytes == 8U) ? 8U : 4U;
      push_cursor = align_up_sz(push_cursor, sz);
      if (push_cursor + sz > pc_limit) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      if (sz == 8U) {
        std::memcpy(push_buf.data() + push_cursor, &val, sizeof(val));
      } else {
        const auto v32 = static_cast<std::uint32_t>(val);
        std::memcpy(push_buf.data() + push_cursor, &v32, sizeof(v32));
      }
      push_cursor += sz;
    }
  }

  const auto rec_st = ensure_recording_locked();
  if (rec_st != MF_BACKEND_SUCCESS) {
    return rec_st;
  }

  auto& slot = slots_[active_slot_];
  const auto& d = device_.ddisp();

  if (slot.dispatch_count > 0U) {
    emit_intra_batch_barrier_locked(slot.cmd);
  }

  if (slot.last_pipeline != pipeline.handle()) {
    d.cmd_bind_pipeline(slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle());
    slot.last_pipeline = pipeline.handle();
  }

  if (!is_bda && ssbo_count > 0U) {
    if (device_.uses_push_descriptor()) {
      d.cmd_push_descriptor_set_khr(slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout(), 0U,
                                    ssbo_count, ssbo_writes.data());
    } else {
      VkDescriptorSet set = VK_NULL_HANDLE;
      const VkDescriptorSetLayout dsl = device_.ssbo_descriptor_layout();
      VkDescriptorSetAllocateInfo ds_alloc{};
      ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      ds_alloc.descriptorPool = slot.fallback_pool;
      ds_alloc.descriptorSetCount = 1U;
      ds_alloc.pSetLayouts = &dsl;
      if (d.allocate_descriptor_sets(device_.handle(), &ds_alloc, &set) != VK_SUCCESS) {
        // Flush current batch and retry on next slot if fallback descriptor pool filled up
        const auto fl_st = flush_locked();
        if (fl_st != MF_BACKEND_SUCCESS) {
          return fl_st;
        }
        const auto re_st = ensure_recording_locked();
        if (re_st != MF_BACKEND_SUCCESS) {
          return re_st;
        }
        auto& next_slot = slots_[active_slot_];
        d.cmd_bind_pipeline(next_slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle());
        next_slot.last_pipeline = pipeline.handle();
        ds_alloc.descriptorPool = next_slot.fallback_pool;
        if (d.allocate_descriptor_sets(device_.handle(), &ds_alloc, &set) != VK_SUCCESS) {
          return MF_BACKEND_INTERNAL_ERROR;
        }
      }
      auto& cur_slot = slots_[active_slot_];
      for (std::uint32_t j = 0U; j < ssbo_count; ++j) {
        ssbo_writes[j].dstSet = set;
      }
      d.update_descriptor_sets(device_.handle(), ssbo_count, ssbo_writes.data(), 0U, nullptr);
      d.cmd_bind_descriptor_sets(cur_slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout(),
                                 0U, 1U, &set, 0U, nullptr);
    }
  }

  auto& cur_slot = slots_[active_slot_];
  const std::uint32_t push_bytes = static_cast<std::uint32_t>(align_up_sz(push_cursor, 4U));
  if (push_bytes > 0U && (is_bda || pipeline.push_constant_bytes() > 0U)) {
    const std::uint32_t send_bytes =
        std::min(std::max(push_bytes, pipeline.push_constant_bytes()), pc_limit);
    d.cmd_push_constants(cur_slot.cmd, pipeline.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                         send_bytes, push_buf.data());
  }

  d.cmd_dispatch(cur_slot.cmd, launch.grid[0], launch.grid[1], launch.grid[2]);
  ++cur_slot.dispatch_count;
  last_recorded_timeline_ = cur_slot.pending_timeline;
  if (out_timeline != nullptr) {
    *out_timeline = cur_slot.pending_timeline;
  }
  device_.committed_work_items.fetch_add(1U, std::memory_order_relaxed);

  if (cur_slot.dispatch_count >= batch_limit_) {
    return flush_locked();
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::record_buffer_copy(VkBuffer src_buffer, VkDeviceSize src_off,
                                                  VkBuffer dst_buffer, VkDeviceSize dst_off,
                                                  VkDeviceSize bytes,
                                                  std::uint64_t* out_timeline) noexcept {
  std::lock_guard lock(mutex_);
  const auto rec_st = ensure_recording_locked();
  if (rec_st != MF_BACKEND_SUCCESS) {
    return rec_st;
  }

  auto& slot = slots_[active_slot_];
  if (slot.dispatch_count > 0U) {
    emit_intra_batch_barrier_locked(slot.cmd);
  }

  VkBufferCopy region{};
  region.srcOffset = src_off;
  region.dstOffset = dst_off;
  region.size = bytes;
  device_.ddisp().cmd_copy_buffer(slot.cmd, src_buffer, dst_buffer, 1U, &region);
  ++slot.dispatch_count;
  last_recorded_timeline_ = slot.pending_timeline;
  if (out_timeline != nullptr) {
    *out_timeline = slot.pending_timeline;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::flush() noexcept {
  std::lock_guard lock(mutex_);
  return flush_locked();
}

mf_backend_status_v1 UniQueue::poll_timeline(std::uint64_t target_timeline,
                                             std::uint32_t* out_complete) noexcept {
  if (out_complete == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(mutex_);
  if (target_timeline == 0U || target_timeline <= completed_timeline_) {
    *out_complete = 1U;
    return MF_BACKEND_SUCCESS;
  }
  // Ensure batch containing target_timeline is submitted before polling.
  if (slots_[active_slot_].recording && target_timeline >= slots_[active_slot_].pending_timeline) {
    const auto fl_st = flush_locked();
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }
  std::uint64_t observed = 0U;
  const VkResult res =
      device_.ddisp().get_semaphore_counter_value(device_.handle(), timeline_sem_, &observed);
  if (res != VK_SUCCESS) {
    return res == VK_ERROR_DEVICE_LOST ? MF_BACKEND_DEVICE_LOST : MF_BACKEND_INTERNAL_ERROR;
  }
  if (observed > completed_timeline_) {
    completed_timeline_ = observed;
  }
  *out_complete = (completed_timeline_ >= target_timeline) ? 1U : 0U;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::wait_timeline_locked(std::uint64_t target_timeline,
                                                    std::uint64_t timeout_ns) noexcept {
  if (target_timeline == 0U || target_timeline <= completed_timeline_) {
    return MF_BACKEND_SUCCESS;
  }
  if (slots_[active_slot_].recording && target_timeline >= slots_[active_slot_].pending_timeline) {
    const auto fl_st = flush_locked();
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }
  if (target_timeline > submitted_timeline_) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  const std::uint64_t eff_timeout = timeout_ns > 0U ? timeout_ns : kDefaultTimeoutNs;

  // Phase 1: Ultra-low-latency adaptive user-space spin on timeline counter.
  if (spin_us_ > 0U) {
    const std::uint64_t spin_ns =
        std::min<std::uint64_t>(static_cast<std::uint64_t>(spin_us_) * 1000ULL, eff_timeout);
    const auto start = std::chrono::steady_clock::now();
    const auto spin_deadline = start + std::chrono::nanoseconds(spin_ns);
    for (;;) {
      std::uint64_t observed = 0U;
      const VkResult res = d.get_semaphore_counter_value(dev, timeline_sem_, &observed);
      if (res != VK_SUCCESS) {
        return res == VK_ERROR_DEVICE_LOST ? MF_BACKEND_DEVICE_LOST : MF_BACKEND_INTERNAL_ERROR;
      }
      if (observed > completed_timeline_) {
        completed_timeline_ = observed;
      }
      if (completed_timeline_ >= target_timeline) {
        device_.completed_work_items.store(
            device_.committed_work_items.load(std::memory_order_relaxed),
            std::memory_order_relaxed);
        return MF_BACKEND_SUCCESS;
      }
      if (std::chrono::steady_clock::now() >= spin_deadline) {
        break;
      }
      cpu_relax();
    }
  }

  // Phase 2: Blocking kernel wait via vkWaitSemaphores (zero busy-wait CPU burn).
  VkSemaphoreWaitInfo wait_info{};
  wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
  wait_info.semaphoreCount = 1U;
  wait_info.pSemaphores = &timeline_sem_;
  wait_info.pValues = &target_timeline;

  const VkResult res = d.wait_semaphores(dev, &wait_info, eff_timeout);
  if (res == VK_SUCCESS) {
    if (target_timeline > completed_timeline_) {
      completed_timeline_ = target_timeline;
    }
    device_.completed_work_items.store(
        device_.committed_work_items.load(std::memory_order_relaxed), std::memory_order_relaxed);
    return MF_BACKEND_SUCCESS;
  }
  if (res == VK_TIMEOUT) {
    return MF_BACKEND_TIMEOUT;
  }
  return res == VK_ERROR_DEVICE_LOST ? MF_BACKEND_DEVICE_LOST : MF_BACKEND_INTERNAL_ERROR;
}

mf_backend_status_v1 UniQueue::wait_timeline(std::uint64_t target_timeline,
                                             std::uint64_t timeout_ns) noexcept {
  std::lock_guard lock(mutex_);
  return wait_timeline_locked(target_timeline, timeout_ns);
}

mf_backend_status_v1 UniQueue::synchronize(std::uint64_t timeout_ns) noexcept {
  std::lock_guard lock(mutex_);
  const auto fl_st = flush_locked();
  if (fl_st != MF_BACKEND_SUCCESS) {
    return fl_st;
  }
  if (submitted_timeline_ <= completed_timeline_) {
    return MF_BACKEND_SUCCESS;
  }
  return wait_timeline_locked(submitted_timeline_, timeout_ns);
}

} // namespace metaflux::platform::vulkan_uni
