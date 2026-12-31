#include "uni_queue.hpp"

#include "metaflux/contracts/hal/execution.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#if defined(__linux__)
#include <time.h>
#endif

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace metaflux::platform::vulkan_uni {
namespace {

constexpr std::size_t kPackedArgRecordSize = 48U;
constexpr std::size_t kPackedArgSubkindOffset = 4U;
constexpr std::size_t kPackedArgSizeOffset = 8U;
constexpr std::size_t kPackedArgValueOffset = 24U;
constexpr std::size_t kPackedArgByteOffsetOffset = 32U;
constexpr std::size_t kPackedArgByteRangeOffset = 40U;
constexpr std::uint32_t kPackedArgKindBuffer = 1U;
constexpr std::uint64_t kDefaultTimeoutNs = UINT64_C(10000000000);
constexpr std::uint32_t kFallbackMaxSetsPerSlot = 128U;
constexpr std::uint32_t kGraphFallbackMaxSets = 1024U;
constexpr VkDeviceSize kHostFenceBufferBytes = 256U;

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
  return static_cast<std::uint32_t>(std::clamp<unsigned long>(parsed, min_val, max_val));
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

[[gnu::always_inline]] inline void push_ssbo_descriptors_cached_impl(
    const VkDeviceDispatch& d, VkCommandBuffer cmd, VkCommandBuffer pingpong_cmd,
    VkPipelineLayout layout, std::uint32_t ssbo_count,
    const std::array<VkDescriptorBufferInfo, kMaxSsboBindings>& ssbo_infos,
    VkPipelineLayout& cached_layout, std::uint32_t& cached_mask,
    std::array<VkDescriptorBufferInfo, kMaxSsboBindings>& cached_infos) noexcept {
  static_assert(sizeof(VkDescriptorBufferInfo) == 24U);
  const std::uint32_t want_mask = (UINT32_C(1) << ssbo_count) - 1U;
  if (__builtin_expect(cached_layout == layout && (cached_mask & want_mask) == want_mask, 1)) {
    if (__builtin_expect(
            std::memcmp(cached_infos.data(), ssbo_infos.data(),
                        static_cast<std::size_t>(ssbo_count) * sizeof(VkDescriptorBufferInfo)) == 0,
            1)) {
      return;
    }
  }
  if (cached_layout != layout) {
    cached_layout = layout;
    cached_mask = 0U;
  }
  std::array<VkWriteDescriptorSet, kMaxSsboBindings> changed_writes;
  std::uint32_t changed_count = 0U;
  for (std::uint32_t j = 0U; j < ssbo_count; ++j) {
    const VkDescriptorBufferInfo& info = ssbo_infos[j];
    const std::uint32_t bit = UINT32_C(1) << j;
    if ((cached_mask & bit) != 0U) {
      const VkDescriptorBufferInfo& prev = cached_infos[j];
      if (prev.buffer == info.buffer && prev.offset == info.offset && prev.range == info.range) {
        continue;
      }
    }
    cached_infos[j] = info;
    cached_mask |= bit;
    changed_writes[changed_count++] = VkWriteDescriptorSet{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, j, 0U, 1U,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ssbo_infos[j], nullptr};
  }
  if (changed_count > 0U) {
    d.cmd_push_descriptor_set_khr(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0U, changed_count,
                                  changed_writes.data());
    if (pingpong_cmd != VK_NULL_HANDLE) {
      d.cmd_push_descriptor_set_khr(pingpong_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0U,
                                    changed_count, changed_writes.data());
    }
  }
}

inline void mark_bloom_u64(std::array<std::uint64_t, 4>& bloom, std::uint64_t buf_u64) noexcept {
  std::uint64_t h = buf_u64 ^ (buf_u64 >> 30U);
  h *= UINT64_C(0xBF58476D1CE4E5B9);
  h ^= h >> 27U;
  const std::uint32_t b1 = static_cast<std::uint32_t>(h & 255U);
  const std::uint32_t b2 = static_cast<std::uint32_t>((h >> 8U) & 255U);
  bloom[b1 >> 6U] |= (UINT64_C(1) << (b1 & 63U));
  bloom[b2 >> 6U] |= (UINT64_C(1) << (b2 & 63U));
}

[[gnu::noinline]] void push_ssbo_descriptors_cached_fast_slow(
    const VkDeviceDispatch& d, VkCommandBuffer cmd, VkPipelineLayout layout,
    std::uint32_t ssbo_count, const mf_vulkan_uni_ssbo_binding_v1* ssbo_bindings,
    VkPipelineLayout& cached_layout, std::uint32_t& cached_mask,
    std::array<VkDescriptorBufferInfo, kMaxSsboBindings>& cached_infos,
    std::array<std::uint64_t, 4>& used_buf_bloom) noexcept {
  if (cached_layout != layout) {
    cached_layout = layout;
    cached_mask = 0U;
  }
  std::array<VkWriteDescriptorSet, kMaxSsboBindings> changed_writes;
  std::uint32_t changed_count = 0U;
  for (std::uint32_t j = 0U; j < ssbo_count; ++j) {
    VkBuffer buf_h = VK_NULL_HANDLE;
    std::memcpy(&buf_h, &ssbo_bindings[j].vk_buffer, sizeof(buf_h));
    const VkDescriptorBufferInfo info{buf_h, ssbo_bindings[j].offset, ssbo_bindings[j].range};
    const std::uint32_t bit = UINT32_C(1) << j;
    if ((cached_mask & bit) != 0U) {
      const VkDescriptorBufferInfo& prev = cached_infos[j];
      if (prev.buffer == info.buffer && prev.offset == info.offset && prev.range == info.range) {
        continue;
      }
    }
    mark_bloom_u64(used_buf_bloom, ssbo_bindings[j].vk_buffer);
    cached_infos[j] = info;
    cached_mask |= bit;
    changed_writes[changed_count++] = VkWriteDescriptorSet{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, j, 0U, 1U,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &cached_infos[j], nullptr};
  }
  if (changed_count > 0U) {
    d.cmd_push_descriptor_set_khr(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0U, changed_count,
                                  changed_writes.data());
  }
}

[[gnu::always_inline]] inline void push_ssbo_descriptors_cached_fast_impl(
    const VkDeviceDispatch& d, VkCommandBuffer cmd, VkPipelineLayout layout,
    std::uint32_t ssbo_count, const mf_vulkan_uni_ssbo_binding_v1* ssbo_bindings,
    VkPipelineLayout& cached_layout, std::uint32_t& cached_mask,
    std::array<VkDescriptorBufferInfo, kMaxSsboBindings>& cached_infos,
    std::array<std::uint64_t, 4>& used_buf_bloom) noexcept {
  static_assert(sizeof(VkDescriptorBufferInfo) == sizeof(mf_vulkan_uni_ssbo_binding_v1));
  static_assert(sizeof(VkBuffer) == sizeof(std::uint64_t));
  static_assert(offsetof(VkDescriptorBufferInfo, buffer) ==
                offsetof(mf_vulkan_uni_ssbo_binding_v1, vk_buffer));
  static_assert(offsetof(VkDescriptorBufferInfo, offset) ==
                offsetof(mf_vulkan_uni_ssbo_binding_v1, offset));
  static_assert(offsetof(VkDescriptorBufferInfo, range) ==
                offsetof(mf_vulkan_uni_ssbo_binding_v1, range));
  const std::uint32_t want_mask = (UINT32_C(1) << ssbo_count) - 1U;
  if (__builtin_expect(cached_layout == layout && (cached_mask & want_mask) == want_mask, 1)) {
    std::uint64_t diff = 0U;
    for (std::uint32_t j = 0U; j < ssbo_count; ++j) {
      std::uint64_t prev_buf = 0U;
      std::memcpy(&prev_buf, &cached_infos[j].buffer, sizeof(prev_buf));
      diff |= (prev_buf ^ ssbo_bindings[j].vk_buffer) |
              (cached_infos[j].offset ^ ssbo_bindings[j].offset) |
              (cached_infos[j].range ^ ssbo_bindings[j].range);
    }
    if (__builtin_expect(diff == 0U, 1)) {
      return;
    }
  }
  push_ssbo_descriptors_cached_fast_slow(d, cmd, layout, ssbo_count, ssbo_bindings, cached_layout,
                                         cached_mask, cached_infos, used_buf_bloom);
}

} // namespace

UniGraph::~UniGraph() noexcept {
  if (device == nullptr || device->handle() == VK_NULL_HANDLE) {
    return;
  }
  const VkDevice dev = device->handle();
  const auto& d = device->ddisp();
  for (auto& qp : query_pools) {
    if (qp != VK_NULL_HANDLE && d.destroy_query_pool != nullptr) {
      d.destroy_query_pool(dev, qp, nullptr);
      qp = VK_NULL_HANDLE;
    }
  }
  if (fallback_pool != VK_NULL_HANDLE && d.destroy_descriptor_pool != nullptr) {
    d.destroy_descriptor_pool(dev, fallback_pool, nullptr);
    fallback_pool = VK_NULL_HANDLE;
  }
  if (command_pool != VK_NULL_HANDLE && d.destroy_command_pool != nullptr) {
    d.destroy_command_pool(dev, command_pool, nullptr);
    command_pool = VK_NULL_HANDLE;
  }
  cmd = VK_NULL_HANDLE;
  pingpong_cmd = VK_NULL_HANDLE;
}

mf_backend_status_v1 UniGraph::read_timestamps(mf_backend_timestamp_record_v1* out_records,
                                               std::uint32_t capacity,
                                               std::uint32_t* out_count) const noexcept {
  if (out_count == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_count = 0U;
  if (device == nullptr || device->handle() == VK_NULL_HANDLE || scope_ids.empty() ||
      query_pools[0] == VK_NULL_HANDLE) {
    return MF_BACKEND_SUCCESS;
  }
  const auto& info = device->info();
  if (info.timestamp_period <= 0.0F || info.compute_timestamp_valid_bits == 0U) {
    return MF_BACKEND_UNSUPPORTED;
  }
  const auto& d = device->ddisp();
  const VkDevice dev = device->handle();
  const std::uint32_t num_scopes = static_cast<std::uint32_t>(scope_ids.size());
  const std::uint32_t num_queries = num_scopes * 2U;
  const std::uint64_t mask = (info.compute_timestamp_valid_bits >= 64U)
                                 ? ~std::uint64_t(0U)
                                 : ((std::uint64_t(1U) << info.compute_timestamp_valid_bits) - 1U);

  // Prefer the most recently submitted half; if still in flight (2-deep ZOS overlap),
  // seamlessly fall back to the completed alternate ping-pong half.
  const std::array<std::uint32_t, 2> order = {next_half ^ 1U, next_half};
  std::vector<std::uint64_t> raw(static_cast<std::size_t>(num_queries) * 2U, 0U);
  for (std::uint32_t h : order) {
    if (!half_submitted[h] || half_read[h] || query_pools[h] == VK_NULL_HANDLE) {
      continue;
    }
    const VkResult res = d.get_query_pool_results(
        dev, query_pools[h], 0U, num_queries, raw.size() * sizeof(std::uint64_t), raw.data(),
        2U * sizeof(std::uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (res != VK_SUCCESS) {
      continue;
    }
    bool all_avail = true;
    for (std::uint32_t q = 0U; q < num_queries; ++q) {
      if (raw[static_cast<std::size_t>(q) * 2U + 1U] == 0U) {
        all_avail = false;
        break;
      }
    }
    if (!all_avail) {
      continue;
    }
    const std::uint32_t emit =
        (out_records != nullptr) ? std::min(num_scopes, capacity) : 0U;
    std::uint64_t total_ns = 0U;
    for (std::uint32_t i = 0U; i < num_scopes; ++i) {
      const std::uint64_t t0 = raw[static_cast<std::size_t>(i) * 4U + 0U];
      const std::uint64_t t1 = raw[static_cast<std::size_t>(i) * 4U + 2U];
      const std::uint64_t delta = (t1 - t0) & mask;
      const std::uint64_t ns =
          static_cast<std::uint64_t>(static_cast<double>(delta) * static_cast<double>(info.timestamp_period));
      total_ns += ns;
      if (i < emit) {
        out_records[i].scope_id = scope_ids[i];
        out_records[i].flags = MF_BACKEND_TS_FLAG_FROM_GRAPH;
        out_records[i].start_ticks = t0;
        out_records[i].end_ticks = t1;
        out_records[i].duration_ns = ns;
      }
    }
    device->accumulated_active_ns.fetch_add(total_ns, std::memory_order_relaxed);
    half_read[h] = true;
    *out_count = emit;
    return MF_BACKEND_SUCCESS;
  }
  return MF_BACKEND_SUCCESS;
}

UniQueue::UniQueue(UniDevice& device) : device_(device) {
  batch_limit_.store(read_env_u32("METAFLUX_VULKAN_UNI_BATCH_SIZE", 512U, 1U, 2048U),
                     std::memory_order_relaxed);
  spin_us_.store(read_env_u32("METAFLUX_VULKAN_UNI_SPIN_US", 200U, 0U, 5000U),
                 std::memory_order_relaxed);
  force_barrier_ = read_env_u32("METAFLUX_VULKAN_UNI_FORCE_BARRIER", 0U, 0U, 1U) != 0U;
  adaptive_wait_ = read_env_u32("METAFLUX_VULKAN_UNI_ADAPTIVE_WAIT", 1U, 0U, 1U) != 0U;
  ssbo_offset_align_ = std::max<VkDeviceSize>(1U, device_.info().min_storage_buffer_offset_alignment);
  ssbo_offset_align_pow2_ = (ssbo_offset_align_ & (ssbo_offset_align_ - 1U)) == 0U;
  ssbo_offset_align_mask_ = ssbo_offset_align_ - 1U;
  max_wg_count_ = device_.info().max_compute_workgroup_count;
}

void UniQueue::apply_power_runtime_hints(std::uint32_t wait_policy, std::uint32_t spin_us,
                                         std::uint32_t batch_limit,
                                         std::uint32_t pace_us) noexcept {
  std::uint32_t eff_spin = std::clamp(spin_us, 0U, 5000U);
  if (wait_policy == MF_POWER_WAIT_INTERRUPT_C6 && spin_us == 0U) {
    eff_spin = 0U;
  } else if (wait_policy == MF_POWER_WAIT_ACTIVE_POLL) {
    eff_spin = std::clamp(std::max(eff_spin, 1000U), 0U, 5000U);
  }
  spin_us_.store(eff_spin, std::memory_order_relaxed);
  if (batch_limit > 0U) {
    batch_limit_.store(std::clamp(batch_limit, 1U, 2048U), std::memory_order_relaxed);
  }
  inter_batch_pace_us_.store(std::min(pace_us, 50000U), std::memory_order_relaxed);
}

UniQueue::~UniQueue() noexcept { destroy_handles(); }

void UniQueue::abort_capture_locked() noexcept {
  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  if (dev != VK_NULL_HANDLE) {
    for (auto& qp : capture_query_pools_) {
      if (qp != VK_NULL_HANDLE && d.destroy_query_pool != nullptr) {
        d.destroy_query_pool(dev, qp, nullptr);
      }
      qp = VK_NULL_HANDLE;
    }
    if (capture_fallback_pool_ != VK_NULL_HANDLE && d.destroy_descriptor_pool != nullptr) {
      d.destroy_descriptor_pool(dev, capture_fallback_pool_, nullptr);
    }
    if (capture_pool_ != VK_NULL_HANDLE && d.destroy_command_pool != nullptr) {
      d.destroy_command_pool(dev, capture_pool_, nullptr);
    }
  }
  capture_fallback_pool_ = VK_NULL_HANDLE;
  capture_pool_ = VK_NULL_HANDLE;
  capture_cmd_ = VK_NULL_HANDLE;
  capture_pingpong_cmd_ = VK_NULL_HANDLE;
  capture_query_capacity_ = 0U;
  capture_scope_ids_.clear();
  capture_open_scope_idx_ = -1;
  capture_last_pipeline_ = VK_NULL_HANDLE;
  capture_last_ssbo_layout_ = VK_NULL_HANDLE;
  capture_last_ssbo_valid_mask_ = 0U;
  capture_push_cache_.reset();
  capture_dispatch_count_ = 0U;
  capture_has_pending_transfer_ = false;
  capture_any_transfer_ = false;
  capture_hazard_.reset();
  capturing_ = false;
}

std::mutex& UniQueue::submit_mutex() noexcept {
  return is_transfer_only_ ? device_.transfer_submit_mutex()
                           : device_.queue_submit_mutex(queue_index_);
}

void UniQueue::destroy_handles() noexcept {
  std::lock_guard lock(mutex_);
  abort_capture_locked();
  flush_committed_to_device_locked();
  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  if (dev != VK_NULL_HANDLE) {
    (void)flush_locked(true);
    if (submitted_timeline_ > retired_timeline_ && timeline_sem_ != VK_NULL_HANDLE) {
      (void)ensure_retired_locked(submitted_timeline_, kDefaultTimeoutNs);
    } else if (queue_ != VK_NULL_HANDLE && d.queue_wait_idle != nullptr) {
      std::lock_guard qlock(submit_mutex());
      (void)d.queue_wait_idle(queue_);
    }

    for (auto& slot : slots_) {
      if (slot.query_pool != VK_NULL_HANDLE && d.destroy_query_pool != nullptr) {
        d.destroy_query_pool(dev, slot.query_pool, nullptr);
        slot.query_pool = VK_NULL_HANDLE;
        slot.query_capacity = 0U;
      }
      slot.scope_ids.clear();
      slot.open_scope_idx = -1;
      slot.timestamps_harvested = true;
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
    if (fence_mapped_ != nullptr && fence_memory_ != VK_NULL_HANDLE && d.unmap_memory != nullptr) {
      d.unmap_memory(dev, fence_memory_);
      fence_mapped_ = nullptr;
    }
    if (fence_buffer_ != VK_NULL_HANDLE && d.destroy_buffer != nullptr) {
      d.destroy_buffer(dev, fence_buffer_, nullptr);
      fence_buffer_ = VK_NULL_HANDLE;
    }
    if (fence_memory_ != VK_NULL_HANDLE && d.free_memory != nullptr) {
      d.free_memory(dev, fence_memory_, nullptr);
      fence_memory_ = VK_NULL_HANDLE;
    }
    if (timeline_sem_ != VK_NULL_HANDLE && d.destroy_semaphore != nullptr) {
      d.destroy_semaphore(dev, timeline_sem_, nullptr);
      timeline_sem_ = VK_NULL_HANDLE;
    }
  }
  pending_wait_count_ = 0U;
  pending_graph_count_ = 0U;
  pending_graph_has_transfer_ = false;
  fence_slot_submitted_.fill(0U);
  queue_ = VK_NULL_HANDLE;
}

mf_backend_status_v1 UniQueue::init_host_fence_buffer_locked() noexcept {
  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  const auto& info = device_.info();
  if (d.cmd_fill_buffer == nullptr && !device_.uses_buffer_marker()) {
    return MF_BACKEND_SUCCESS;
  }

  VkBufferCreateInfo bci{};
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = kHostFenceBufferBytes;
  bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (d.create_buffer(dev, &bci, nullptr, &fence_buffer_) != VK_SUCCESS) {
    fence_buffer_ = VK_NULL_HANDLE;
    return MF_BACKEND_SUCCESS;
  }

  VkMemoryRequirements req{};
  d.get_buffer_memory_requirements(dev, fence_buffer_, &req);

  const auto& mp = info.memory_properties;
  std::uint32_t chosen_type = UINT32_MAX;
  constexpr VkMemoryPropertyFlags kPreferred = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                               VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
  constexpr VkMemoryPropertyFlags kRequired =
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

  if (info.staging_readback_mem_type != UINT32_MAX &&
      (req.memoryTypeBits & (1U << info.staging_readback_mem_type)) != 0U &&
      (mp.memoryTypes[info.staging_readback_mem_type].propertyFlags & kPreferred) == kPreferred) {
    chosen_type = info.staging_readback_mem_type;
  }
  if (chosen_type == UINT32_MAX) {
    for (std::uint32_t i = 0U; i < mp.memoryTypeCount; ++i) {
      if ((req.memoryTypeBits & (1U << i)) != 0U &&
          (mp.memoryTypes[i].propertyFlags & kPreferred) == kPreferred) {
        chosen_type = i;
        break;
      }
    }
  }
  if (chosen_type == UINT32_MAX) {
    for (std::uint32_t i = 0U; i < mp.memoryTypeCount; ++i) {
      if ((req.memoryTypeBits & (1U << i)) != 0U &&
          (mp.memoryTypes[i].propertyFlags & kRequired) == kRequired) {
        chosen_type = i;
        break;
      }
    }
  }

  if (chosen_type == UINT32_MAX) {
    d.destroy_buffer(dev, fence_buffer_, nullptr);
    fence_buffer_ = VK_NULL_HANDLE;
    return MF_BACKEND_SUCCESS;
  }

  VkMemoryAllocateInfo mai{};
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = chosen_type;
  if (d.allocate_memory(dev, &mai, nullptr, &fence_memory_) != VK_SUCCESS) {
    d.destroy_buffer(dev, fence_buffer_, nullptr);
    fence_buffer_ = VK_NULL_HANDLE;
    return MF_BACKEND_SUCCESS;
  }
  if (d.bind_buffer_memory(dev, fence_buffer_, fence_memory_, 0U) != VK_SUCCESS) {
    d.free_memory(dev, fence_memory_, nullptr);
    d.destroy_buffer(dev, fence_buffer_, nullptr);
    fence_memory_ = VK_NULL_HANDLE;
    fence_buffer_ = VK_NULL_HANDLE;
    return MF_BACKEND_SUCCESS;
  }
  void* mapped = nullptr;
  if (d.map_memory(dev, fence_memory_, 0U, kHostFenceBufferBytes, 0U, &mapped) != VK_SUCCESS ||
      mapped == nullptr) {
    d.free_memory(dev, fence_memory_, nullptr);
    d.destroy_buffer(dev, fence_buffer_, nullptr);
    fence_memory_ = VK_NULL_HANDLE;
    fence_buffer_ = VK_NULL_HANDLE;
    return MF_BACKEND_SUCCESS;
  }
  std::memset(mapped, 0, static_cast<std::size_t>(kHostFenceBufferBytes));
  fence_mapped_ = static_cast<std::uint32_t*>(mapped);
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::initialize(QueueKind kind) noexcept {
  std::lock_guard lock(mutex_);
  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  if (dev == VK_NULL_HANDLE) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  ddisp_ = &device_.ddisp();
  uses_push_descriptor_ = device_.uses_push_descriptor();
  uses_buffer_marker_ = device_.uses_buffer_marker();
  push_constant_limit_ = device_.push_constant_limit();
  if (kind == QueueKind::Transfer && device_.has_dedicated_transfer_queue()) {
    queue_ = device_.transfer_queue();
    queue_index_ = 0U;
    queue_family_index_ = device_.info().transfer_family_index;
    is_transfer_only_ = true;
  } else {
    queue_ = device_.acquire_compute_queue(&queue_index_);
    queue_family_index_ = device_.info().compute_family_index;
    is_transfer_only_ = false;
  }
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
  pool_info.queueFamilyIndex = queue_family_index_;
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

  const bool need_fallback_pool = !is_transfer_only_ && !device_.uses_push_descriptor();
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

  (void)init_host_fence_buffer_locked();
  return MF_BACKEND_SUCCESS;
}

bool UniQueue::has_pending_work() const noexcept {
  std::lock_guard lock(mutex_);
  return slots_[active_slot_].recording || (pending_graph_count_ > 0U) ||
         (submitted_timeline_ > completed_timeline_);
}

bool UniQueue::is_capturing() const noexcept {
  std::lock_guard lock(mutex_);
  return capturing_;
}

void UniQueue::flush_committed_to_device_locked() noexcept {
  if (pending_committed_ != 0U) {
    device_.committed_work_items.fetch_add(pending_committed_, std::memory_order_relaxed);
    pending_committed_ = 0U;
  }
}

void UniQueue::update_completed_from_host_fence_locked() noexcept {
  if (fence_mapped_ == nullptr || fence_submitted_timeline_ <= completed_timeline_) {
    return;
  }
  if (uses_buffer_marker_) {
    const std::uint32_t newest_slot =
        (active_slot_ + kCommandRingSlots - 1U) & (kCommandRingSlots - 1U);
    const std::uint64_t newest_sub = fence_slot_submitted_[newest_slot];
    if (newest_sub > completed_timeline_) {
      const std::uint32_t obs = std::atomic_ref<std::uint32_t>(fence_mapped_[newest_slot])
                                    .load(std::memory_order_acquire);
      if (obs == static_cast<std::uint32_t>(newest_sub)) {
        completed_timeline_ = newest_sub;
        return;
      }
    }
    std::uint64_t max_done = completed_timeline_;
    for (std::uint32_t s = 0U; s < kCommandRingSlots; ++s) {
      if (s == newest_slot) {
        continue;
      }
      const std::uint64_t sub = fence_slot_submitted_[s];
      if (sub > max_done) {
        const std::uint32_t obs =
            std::atomic_ref<std::uint32_t>(fence_mapped_[s]).load(std::memory_order_acquire);
        if (obs == static_cast<std::uint32_t>(sub)) {
          max_done = sub;
        }
      }
    }
    completed_timeline_ = max_done;
    return;
  }
  const std::uint32_t observed32 =
      std::atomic_ref<std::uint32_t>(*fence_mapped_).load(std::memory_order_acquire);
  const auto delta =
      static_cast<std::int32_t>(observed32 - static_cast<std::uint32_t>(completed_timeline_));
  if (delta > 0) {
    completed_timeline_ += static_cast<std::uint64_t>(delta);
  }
}

void UniQueue::note_retired_timeline_locked(std::uint64_t observed) noexcept {
  if (observed > retired_timeline_) {
    retired_timeline_ = observed;
  }
  if (observed > completed_timeline_) {
    completed_timeline_ = observed;
  }
  if (dirty_host_timeline_ != 0U && retired_timeline_ >= dirty_host_timeline_) {
    dirty_host_timeline_ = 0U;
  }
}

mf_backend_status_v1 UniQueue::ensure_retired_locked(std::uint64_t target_timeline,
                                                     std::uint64_t timeout_ns) noexcept {
  if (target_timeline == 0U || target_timeline <= retired_timeline_) {
    return MF_BACKEND_SUCCESS;
  }
  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  if (dev == VK_NULL_HANDLE || timeline_sem_ == VK_NULL_HANDLE) {
    return MF_BACKEND_SUCCESS;
  }

  std::uint64_t observed = 0U;
  const VkResult qres = d.get_semaphore_counter_value(dev, timeline_sem_, &observed);
  if (qres != VK_SUCCESS) {
    std::fprintf(stderr,
                 "vulkan-uni: ensure_retired get_semaphore_counter_value failed vk=%d target=%llu retired=%llu submitted=%llu\n",
                 static_cast<int>(qres), static_cast<unsigned long long>(target_timeline),
                 static_cast<unsigned long long>(retired_timeline_),
                 static_cast<unsigned long long>(submitted_timeline_));
    return qres == VK_ERROR_DEVICE_LOST ? MF_BACKEND_DEVICE_LOST : MF_BACKEND_INTERNAL_ERROR;
  }
  note_retired_timeline_locked(observed);
  if (retired_timeline_ >= target_timeline) {
    return MF_BACKEND_SUCCESS;
  }

  VkSemaphoreWaitInfo wait_info{};
  wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
  wait_info.semaphoreCount = 1U;
  wait_info.pSemaphores = &timeline_sem_;
  wait_info.pValues = &target_timeline;
  const std::uint64_t eff_timeout = timeout_ns > 0U ? timeout_ns : kDefaultTimeoutNs;
  const VkResult wres = d.wait_semaphores(dev, &wait_info, eff_timeout);
  if (wres == VK_SUCCESS) {
    note_retired_timeline_locked(target_timeline);
    device_.completed_work_items.store(
        device_.committed_work_items.load(std::memory_order_relaxed), std::memory_order_relaxed);
    return MF_BACKEND_SUCCESS;
  }
  if (wres == VK_TIMEOUT) {
    std::fprintf(stderr,
                 "vulkan-uni: ensure_retired wait_semaphores timeout vk=%d target=%llu retired=%llu submitted=%llu\n",
                 static_cast<int>(wres), static_cast<unsigned long long>(target_timeline),
                 static_cast<unsigned long long>(retired_timeline_),
                 static_cast<unsigned long long>(submitted_timeline_));
    return MF_BACKEND_TIMEOUT;
  }
  std::fprintf(stderr,
               "vulkan-uni: ensure_retired wait_semaphores failed vk=%d target=%llu retired=%llu submitted=%llu\n",
               static_cast<int>(wres), static_cast<unsigned long long>(target_timeline),
               static_cast<unsigned long long>(retired_timeline_),
               static_cast<unsigned long long>(submitted_timeline_));
  return wres == VK_ERROR_DEVICE_LOST ? MF_BACKEND_DEVICE_LOST : MF_BACKEND_INTERNAL_ERROR;
}

void UniQueue::harvest_slot_timestamps_locked(CommandSlot& slot) noexcept {
  if (slot.timestamps_harvested || slot.query_pool == VK_NULL_HANDLE || slot.scope_ids.empty()) {
    slot.timestamps_harvested = true;
    return;
  }
  const auto& info = device_.info();
  const std::uint32_t valid_bits =
      is_transfer_only_ ? info.transfer_timestamp_valid_bits : info.compute_timestamp_valid_bits;
  if (info.timestamp_period <= 0.0F || valid_bits == 0U) {
    slot.timestamps_harvested = true;
    return;
  }
  const std::uint32_t num_scopes = static_cast<std::uint32_t>(slot.scope_ids.size());
  const std::uint32_t num_queries = num_scopes * 2U;
  std::vector<std::uint64_t> raw(static_cast<std::size_t>(num_queries) * 2U, 0U);
  const VkResult res = device_.ddisp().get_query_pool_results(
      device_.handle(), slot.query_pool, 0U, num_queries, raw.size() * sizeof(std::uint64_t),
      raw.data(), 2U * sizeof(std::uint64_t),
      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
  if (res != VK_SUCCESS) {
    return;
  }
  for (std::uint32_t q = 0U; q < num_queries; ++q) {
    if (raw[static_cast<std::size_t>(q) * 2U + 1U] == 0U) {
      return;
    }
  }
  const std::uint64_t mask = (valid_bits >= 64U) ? ~std::uint64_t(0U)
                                                 : ((std::uint64_t(1U) << valid_bits) - 1U);
  std::uint64_t total_ns = 0U;
  constexpr std::size_t kMaxBufferedRecords = 4096U;
  for (std::uint32_t i = 0U; i < num_scopes; ++i) {
    const std::uint64_t t0 = raw[static_cast<std::size_t>(i) * 4U + 0U];
    const std::uint64_t t1 = raw[static_cast<std::size_t>(i) * 4U + 2U];
    const std::uint64_t delta = (t1 - t0) & mask;
    const std::uint64_t ns = static_cast<std::uint64_t>(
        static_cast<double>(delta) * static_cast<double>(info.timestamp_period));
    total_ns += ns;
    mf_backend_timestamp_record_v1 rec{};
    rec.scope_id = slot.scope_ids[i];
    rec.flags = 0U;
    rec.start_ticks = t0;
    rec.end_ticks = t1;
    rec.duration_ns = ns;
    if (completed_timestamps_.size() >= kMaxBufferedRecords) {
      completed_timestamps_.pop_front();
    }
    completed_timestamps_.push_back(rec);
  }
  device_.accumulated_active_ns.fetch_add(total_ns, std::memory_order_relaxed);
  slot.timestamps_harvested = true;
}

mf_backend_status_v1 UniQueue::prepare_active_slot_locked(std::uint64_t timeline_value) noexcept {
  auto& slot = slots_[active_slot_];
  if (__builtin_expect(slot.pre_opened, 0)) {
    slot.pre_opened = false;
    if (__builtin_expect(!timestamps_enabled_, 1)) {
      slot.pending_timeline = timeline_value;
      slot.recording = true;
      return MF_BACKEND_SUCCESS;
    }
  }
  if (slot.pending_timeline > retired_timeline_) {
    // Retire ring-wrap slot directly via timeline semaphore without disturbing
    // wait_tracker_ state belonging to the active batch.
    const auto ret_st = ensure_retired_locked(slot.pending_timeline, kDefaultTimeoutNs);
    if (ret_st != MF_BACKEND_SUCCESS) {
      return ret_st;
    }
  }
  harvest_slot_timestamps_locked(slot);

  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  if (timestamps_enabled_) {
    const std::uint32_t want_queries = timestamp_max_scopes_ * 2U;
    if (slot.query_pool != VK_NULL_HANDLE && slot.query_capacity < want_queries) {
      d.destroy_query_pool(dev, slot.query_pool, nullptr);
      slot.query_pool = VK_NULL_HANDLE;
      slot.query_capacity = 0U;
    }
    if (slot.query_pool == VK_NULL_HANDLE) {
      VkQueryPoolCreateInfo qpci{};
      qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
      qpci.queryCount = want_queries;
      if (d.create_query_pool(dev, &qpci, nullptr, &slot.query_pool) != VK_SUCCESS) {
        return MF_BACKEND_OUT_OF_MEMORY;
      }
      slot.query_capacity = want_queries;
    }
  }
  if (slot.fallback_pool != VK_NULL_HANDLE) {
    const VkResult rp_res = d.reset_descriptor_pool(dev, slot.fallback_pool, 0U);
    if (rp_res != VK_SUCCESS) {
      std::fprintf(stderr,
                   "vulkan-uni: prepare_active_slot reset_descriptor_pool failed vk=%d slot=%u tl=%llu\n",
                   static_cast<int>(rp_res), active_slot_,
                   static_cast<unsigned long long>(timeline_value));
      return MF_BACKEND_INTERNAL_ERROR;
    }
  }
  // command_pool_ is created with VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, so
  // vkBeginCommandBuffer implicitly resets slot.cmd in a single driver call.
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  const VkResult bcb_res = d.begin_command_buffer(slot.cmd, &begin);
  if (bcb_res != VK_SUCCESS) {
    std::fprintf(stderr,
                 "vulkan-uni: prepare_active_slot begin_command_buffer failed vk=%d slot=%u tl=%llu\n",
                 static_cast<int>(bcb_res), active_slot_,
                 static_cast<unsigned long long>(timeline_value));
    return MF_BACKEND_INTERNAL_ERROR;
  }

  slot.scope_ids.clear();
  slot.open_scope_idx = -1;
  slot.timestamps_harvested = true;
  if (timestamps_enabled_ && slot.query_pool != VK_NULL_HANDLE) {
    d.cmd_reset_query_pool(slot.cmd, slot.query_pool, 0U, slot.query_capacity);
  }
  slot.pending_timeline = timeline_value;
  slot.dispatch_count = 0U;
  slot.last_pipeline = VK_NULL_HANDLE;
  slot.last_ssbo_layout = VK_NULL_HANDLE;
  slot.last_ssbo_valid_mask = 0U;
  slot.push_cache.reset();
  slot.hazard.reset();
  slot.has_pending_transfer = false;
  slot.clear_used_buffers();
  slot.recording = true;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::ensure_recording_locked() noexcept {
  auto& slot = slots_[active_slot_];
  if (slot.recording) {
    return MF_BACKEND_SUCCESS;
  }
  return prepare_active_slot_locked(next_timeline_++);
}

void UniQueue::emit_intra_batch_barrier_locked(VkCommandBuffer cmd,
                                               bool include_transfer) noexcept {
  static constexpr VkMemoryBarrier2 kTransferBarrier{
      VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      nullptr,
      VK_PIPELINE_STAGE_2_COPY_BIT,
      VK_ACCESS_2_TRANSFER_WRITE_BIT,
      VK_PIPELINE_STAGE_2_COPY_BIT,
      VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT};
  static constexpr VkMemoryBarrier2 kComputeOnlyBarrier{
      VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      nullptr,
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      VK_ACCESS_2_SHADER_WRITE_BIT,
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT};
  static constexpr VkMemoryBarrier2 kComputeBarrier{
      VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      nullptr,
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
          VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT};
  static constexpr VkDependencyInfo kTransferDep{
      VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0U, 1U, &kTransferBarrier, 0U, nullptr, 0U,
      nullptr};
  static constexpr VkDependencyInfo kComputeOnlyDep{
      VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0U, 1U, &kComputeOnlyBarrier, 0U, nullptr, 0U,
      nullptr};
  static constexpr VkDependencyInfo kComputeDep{
      VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0U, 1U, &kComputeBarrier, 0U, nullptr, 0U,
      nullptr};
  ddisp_->cmd_pipeline_barrier2(
      cmd, is_transfer_only_ ? &kTransferDep : (include_transfer ? &kComputeDep : &kComputeOnlyDep));
}

bool UniQueue::emit_batch_epilogue_locked(VkCommandBuffer cmd, std::uint64_t timeline_value,
                                          bool need_host_visibility, bool has_pending_transfer,
                                          std::uint32_t fence_slot) noexcept {
  const auto& d = device_.ddisp();
  const bool flush_to_host = need_host_visibility;
  const std::uint32_t marker_val = static_cast<std::uint32_t>(timeline_value);
  const bool has_marker_fence =
      flush_to_host && uses_buffer_marker_ && marker_val != 0U &&
      (fence_buffer_ != VK_NULL_HANDLE && fence_mapped_ != nullptr &&
       d.cmd_write_buffer_marker2_amd != nullptr);
  const bool has_fill_fence =
      !has_marker_fence && !uses_buffer_marker_ && flush_to_host &&
      (fence_buffer_ != VK_NULL_HANDLE && fence_mapped_ != nullptr &&
       d.cmd_fill_buffer != nullptr);

  VkMemoryBarrier2 barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
  if (is_transfer_only_) {
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  } else if (!has_pending_transfer) {
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                            VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  } else {
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                            VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  }
  if (flush_to_host) {
    barrier.dstStageMask |= VK_PIPELINE_STAGE_2_HOST_BIT;
    barrier.dstAccessMask |= VK_ACCESS_2_HOST_READ_BIT;
  }
  if (has_fill_fence) {
    barrier.dstStageMask |= VK_PIPELINE_STAGE_2_CLEAR_BIT;
    barrier.dstAccessMask |= VK_ACCESS_2_TRANSFER_WRITE_BIT;
  }

  VkDependencyInfo dep{};
  dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
  dep.memoryBarrierCount = 1U;
  dep.pMemoryBarriers = &barrier;
  d.cmd_pipeline_barrier2(cmd, &dep);

  if (has_marker_fence) {
    // Hardware EOP RELEASE_MEM marker write on AMD RADV into a per-command-slot disjoint 4-byte
    // offset (kCommandRingSlots * 4 = 64 B = 1 cache line). Slot reuse waits on timeline_sem_
    // in prepare_active_slot_locked(), guaranteeing zero WAW hazards with zero extra barriers.
    const VkPipelineStageFlags2 marker_stage =
        is_transfer_only_
            ? VK_PIPELINE_STAGE_2_COPY_BIT
            : (has_pending_transfer ? (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                       VK_PIPELINE_STAGE_2_COPY_BIT)
                                    : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
    const VkDeviceSize slot_offset =
        static_cast<VkDeviceSize>(fence_slot % kCommandRingSlots) * sizeof(std::uint32_t);
    d.cmd_write_buffer_marker2_amd(cmd, marker_stage, fence_buffer_, slot_offset, marker_val);
    return true;
  }

  if (has_fill_fence) {
    d.cmd_fill_buffer(cmd, fence_buffer_, 0U, 4U, static_cast<std::uint32_t>(timeline_value));

    VkBufferMemoryBarrier2 fence_bar{};
    fence_bar.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    fence_bar.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
    fence_bar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    // Order subsequent vkCmdFillBuffer writes on fence_buffer_ across submissions to avoid WAW.
    fence_bar.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT;
    fence_bar.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    fence_bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    fence_bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    fence_bar.buffer = fence_buffer_;
    fence_bar.offset = 0U;
    fence_bar.size = 4U;

    VkDependencyInfo fence_dep{};
    fence_dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    fence_dep.bufferMemoryBarrierCount = 1U;
    fence_dep.pBufferMemoryBarriers = &fence_bar;
    d.cmd_pipeline_barrier2(cmd, &fence_dep);
  }
  return has_fill_fence;
}

mf_backend_status_v1 UniQueue::flush_pending_graphs_locked(bool need_host_visibility) noexcept {
  if (pending_graph_count_ == 0U) {
    return MF_BACKEND_SUCCESS;
  }

  // Snapshot coalesced graphs before preparing the epilogue slot (which may wait on old slots).
  const std::uint32_t count = pending_graph_count_;
  const std::uint32_t dispatches = pending_graph_dispatches_;
  const std::uint64_t seq = pending_graph_timeline_;
  const bool graphs_had_transfer = pending_graph_has_transfer_;
  std::array<VkCommandBuffer, kMaxCoalescedGraphs> local_graphs;
  for (std::uint32_t i = 0U; i < count; ++i) {
    local_graphs[i] = pending_graphs_[i];
  }
  pending_graph_count_ = 0U;
  pending_graph_dispatches_ = 0U;
  pending_graph_timeline_ = 0U;
  pending_graph_has_transfer_ = false;

  const auto prep_st = prepare_active_slot_locked(seq);
  if (prep_st != MF_BACKEND_SUCCESS) {
    return prep_st;
  }

  auto& slot = slots_[active_slot_];
  const auto& d = device_.ddisp();
  const bool wrote_host_fence = emit_batch_epilogue_locked(
      slot.cmd, seq, need_host_visibility, graphs_had_transfer, active_slot_);
  const VkResult end_res = d.end_command_buffer(slot.cmd);
  if (end_res != VK_SUCCESS) {
    std::fprintf(stderr,
                 "vulkan-uni: flush_pending_graphs end_command_buffer failed vk=%d slot=%u count=%u seq=%llu\n",
                 static_cast<int>(end_res), active_slot_, count,
                 static_cast<unsigned long long>(seq));
    slot.recording = false;
    return MF_BACKEND_INTERNAL_ERROR;
  }

  std::array<VkCommandBufferSubmitInfo, kMaxCoalescedGraphs + 1U> cb_infos;
  for (std::uint32_t i = 0U; i < count; ++i) {
    cb_infos[i] = VkCommandBufferSubmitInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr,
                                            local_graphs[i], 0U};
  }
  cb_infos[count] = VkCommandBufferSubmitInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr,
                                              slot.cmd, 0U};

  std::array<VkSemaphoreSubmitInfo, kMaxPendingQueueWaits> wait_infos;
  const std::uint32_t wait_count = pending_wait_count_;
  const VkPipelineStageFlags2 wait_stage =
      is_transfer_only_ ? VK_PIPELINE_STAGE_2_COPY_BIT
                        : (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT);
  for (std::uint32_t w = 0U; w < wait_count; ++w) {
    wait_infos[w] = VkSemaphoreSubmitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                                          pending_waits_[w].semaphore, pending_waits_[w].value,
                                          wait_stage, 0U};
  }
  pending_wait_count_ = 0U;

  VkSemaphoreSubmitInfo sig_info{};
  sig_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
  sig_info.semaphore = timeline_sem_;
  sig_info.value = seq;
  sig_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

  VkSubmitInfo2 sub_info{};
  sub_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
  sub_info.waitSemaphoreInfoCount = wait_count;
  sub_info.pWaitSemaphoreInfos = wait_count > 0U ? wait_infos.data() : nullptr;
  sub_info.commandBufferInfoCount = count + 1U;
  sub_info.pCommandBufferInfos = cb_infos.data();
  sub_info.signalSemaphoreInfoCount = 1U;
  sub_info.pSignalSemaphoreInfos = &sig_info;

  VkResult res = VK_SUCCESS;
  {
    std::lock_guard qlock(submit_mutex());
    res = d.queue_submit2(queue_, 1U, &sub_info, VK_NULL_HANDLE);
  }
  slot.recording = false;
  if (res != VK_SUCCESS) {
    std::fprintf(stderr,
                 "vulkan-uni: flush_pending_graphs queue_submit2 failed vk=%d slot=%u count=%u dispatches=%u waits=%u seq=%llu submitted=%llu completed=%llu retired=%llu\n",
                 static_cast<int>(res), active_slot_, count, dispatches, wait_count,
                 static_cast<unsigned long long>(seq),
                 static_cast<unsigned long long>(submitted_timeline_),
                 static_cast<unsigned long long>(completed_timeline_),
                 static_cast<unsigned long long>(retired_timeline_));
    return res == VK_ERROR_DEVICE_LOST ? MF_BACKEND_DEVICE_LOST : MF_BACKEND_INTERNAL_ERROR;
  }

  submitted_timeline_ = seq;
  if (need_host_visibility) {
    dirty_host_timeline_ = 0U;
    if (wrote_host_fence) {
      fence_submitted_timeline_ = seq;
      fence_slot_submitted_[active_slot_] = seq;
    }
  } else {
    dirty_host_timeline_ = seq;
  }
  pending_committed_ += dispatches;
  flush_committed_to_device_locked();
  active_slot_ = (active_slot_ + 1U) % kCommandRingSlots;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::flush_locked(bool need_host_visibility) noexcept {
  if (pending_graph_count_ > 0U) {
    return flush_pending_graphs_locked(need_host_visibility);
  }
  flush_committed_to_device_locked();
  auto& slot = slots_[active_slot_];
  if (!slot.recording) {
    return MF_BACKEND_SUCCESS;
  }

  if (slot.open_scope_idx >= 0 && !slot.scope_ids.empty()) {
    slot.scope_ids.pop_back();
    slot.open_scope_idx = -1;
  }
  const auto& d = device_.ddisp();
  const bool wrote_host_fence = emit_batch_epilogue_locked(
      slot.cmd, slot.pending_timeline, need_host_visibility, slot.has_pending_transfer,
      active_slot_);
  const VkResult end_res = d.end_command_buffer(slot.cmd);
  if (end_res != VK_SUCCESS) {
    std::fprintf(stderr,
                 "vulkan-uni: flush_locked end_command_buffer failed vk=%d slot=%u dispatches=%u tl=%llu\n",
                 static_cast<int>(end_res), active_slot_, slot.dispatch_count,
                 static_cast<unsigned long long>(slot.pending_timeline));
    slot.recording = false;
    return MF_BACKEND_INTERNAL_ERROR;
  }

  VkCommandBufferSubmitInfo cb_info{};
  cb_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
  cb_info.commandBuffer = slot.cmd;

  std::array<VkSemaphoreSubmitInfo, kMaxPendingQueueWaits> wait_infos;
  const std::uint32_t wait_count = pending_wait_count_;
  const VkPipelineStageFlags2 wait_stage =
      is_transfer_only_ ? VK_PIPELINE_STAGE_2_COPY_BIT
                        : (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT);
  for (std::uint32_t w = 0U; w < wait_count; ++w) {
    wait_infos[w] = VkSemaphoreSubmitInfo{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                                          pending_waits_[w].semaphore, pending_waits_[w].value,
                                          wait_stage, 0U};
  }
  pending_wait_count_ = 0U;

  VkSemaphoreSubmitInfo sig_info{};
  sig_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
  sig_info.semaphore = timeline_sem_;
  sig_info.value = slot.pending_timeline;
  sig_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

  VkSubmitInfo2 sub_info{};
  sub_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
  sub_info.waitSemaphoreInfoCount = wait_count;
  sub_info.pWaitSemaphoreInfos = wait_count > 0U ? wait_infos.data() : nullptr;
  sub_info.commandBufferInfoCount = 1U;
  sub_info.pCommandBufferInfos = &cb_info;
  sub_info.signalSemaphoreInfoCount = 1U;
  sub_info.pSignalSemaphoreInfos = &sig_info;

  VkResult res = VK_SUCCESS;
  {
    std::lock_guard qlock(submit_mutex());
    res = d.queue_submit2(queue_, 1U, &sub_info, VK_NULL_HANDLE);
  }
  slot.recording = false;
  if (res != VK_SUCCESS) {
    std::fprintf(stderr,
                 "vulkan-uni: flush_locked queue_submit2 failed vk=%d slot=%u dispatches=%u waits=%u tl=%llu submitted=%llu completed=%llu retired=%llu\n",
                 static_cast<int>(res), active_slot_, slot.dispatch_count, wait_count,
                 static_cast<unsigned long long>(slot.pending_timeline),
                 static_cast<unsigned long long>(submitted_timeline_),
                 static_cast<unsigned long long>(completed_timeline_),
                 static_cast<unsigned long long>(retired_timeline_));
    return res == VK_ERROR_DEVICE_LOST ? MF_BACKEND_DEVICE_LOST : MF_BACKEND_INTERNAL_ERROR;
  }

  submitted_timeline_ = slot.pending_timeline;
  if (need_host_visibility) {
    dirty_host_timeline_ = 0U;
    if (wrote_host_fence) {
      fence_submitted_timeline_ = slot.pending_timeline;
      fence_slot_submitted_[active_slot_] = slot.pending_timeline;
    }
  } else {
    dirty_host_timeline_ = slot.pending_timeline;
  }
  active_slot_ = (active_slot_ + 1U) % kCommandRingSlots;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::enqueue_gpu_wait(VkSemaphore producer_sem,
                                                std::uint64_t wait_value) noexcept {
  if (producer_sem == VK_NULL_HANDLE || wait_value == 0U) {
    return MF_BACKEND_SUCCESS;
  }
  std::lock_guard lock(mutex_);
  if (capturing_) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  // If we already recorded commands or queued graphs BEFORE this wait, flush them first
  // so this cross-queue wait only gates work enqueued AFTER queue_wait_event!
  if (slots_[active_slot_].recording || pending_graph_count_ > 0U) {
    const auto fl_st = flush_locked(false);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }
  // Same-queue wait: intra-queue FIFO order already holds; no semaphore self-wait needed.
  if (producer_sem == timeline_sem_) {
    return MF_BACKEND_SUCCESS;
  }
  // Coalesce duplicate waits on the same producer semaphore (keep highest value).
  for (std::uint32_t i = 0U; i < pending_wait_count_; ++i) {
    if (pending_waits_[i].semaphore == producer_sem) {
      pending_waits_[i].value = std::max(pending_waits_[i].value, wait_value);
      return MF_BACKEND_SUCCESS;
    }
  }
  if (pending_wait_count_ >= kMaxPendingQueueWaits) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }
  pending_waits_[pending_wait_count_++] = PendingWait{producer_sem, wait_value};
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::ensure_submitted_for_cross_queue(
    std::uint64_t target_timeline) noexcept {
  if (target_timeline == 0U) {
    return MF_BACKEND_SUCCESS;
  }
  std::lock_guard lock(mutex_);
  if (target_timeline > submitted_timeline_) {
    if (slots_[active_slot_].recording || pending_graph_count_ > 0U) {
      return flush_locked(false);
    }
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::record_dispatch_capturing_locked(
    const UniPipeline& pipeline, const mf_backend_launch_v1& launch, bool is_bda, bool barrier_all,
    bool no_barrier, const HazardRange* op_reads, std::uint32_t op_read_count,
    const HazardRange* op_writes, std::uint32_t op_write_count, bool op_hazard_overflow,
    const std::array<VkDescriptorBufferInfo, kMaxSsboBindings>& ssbo_infos,
    std::uint32_t ssbo_count, const std::uint8_t* push_data, std::size_t push_cursor,
    std::uint32_t pc_limit, std::uint64_t* out_timeline) noexcept {
  const auto& d = device_.ddisp();
  const bool did_cap_bar = capture_hazard_.evaluate_dispatch(
      capture_dispatch_count_, force_barrier_, barrier_all, no_barrier, op_reads, op_read_count,
      op_writes, op_write_count, op_hazard_overflow);
  if (did_cap_bar) {
    emit_intra_batch_barrier_locked(capture_cmd_, capture_has_pending_transfer_);
    if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
      emit_intra_batch_barrier_locked(capture_pingpong_cmd_, capture_has_pending_transfer_);
    }
    capture_has_pending_transfer_ = false;
  }
  if (capture_last_pipeline_ != pipeline.handle()) {
    d.cmd_bind_pipeline(capture_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle());
    if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
      d.cmd_bind_pipeline(capture_pingpong_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle());
    }
    capture_last_pipeline_ = pipeline.handle();
    if (capture_push_cache_.layout != pipeline.layout()) {
      capture_push_cache_.reset();
    }
    if (is_bda) {
      capture_last_ssbo_layout_ = VK_NULL_HANDLE;
      capture_last_ssbo_valid_mask_ = 0U;
    }
  }
  if (!is_bda && ssbo_count > 0U) {
    if (device_.uses_push_descriptor()) {
      push_ssbo_descriptors_cached_impl(d, capture_cmd_, capture_pingpong_cmd_, pipeline.layout(),
                                        ssbo_count, ssbo_infos, capture_last_ssbo_layout_,
                                        capture_last_ssbo_valid_mask_, capture_last_ssbo_infos_);
    } else {
      VkDescriptorSet set = VK_NULL_HANDLE;
      const VkDescriptorSetLayout dsl = device_.ssbo_descriptor_layout();
      VkDescriptorSetAllocateInfo ds_alloc{};
      ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      ds_alloc.descriptorPool = capture_fallback_pool_;
      ds_alloc.descriptorSetCount = 1U;
      ds_alloc.pSetLayouts = &dsl;
      if (d.allocate_descriptor_sets(device_.handle(), &ds_alloc, &set) != VK_SUCCESS) {
        return MF_BACKEND_OUT_OF_MEMORY;
      }
      std::array<VkWriteDescriptorSet, kMaxSsboBindings> ssbo_writes;
      for (std::uint32_t j = 0U; j < ssbo_count; ++j) {
        ssbo_writes[j] = VkWriteDescriptorSet{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, j, 0U, 1U,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ssbo_infos[j], nullptr};
      }
      d.update_descriptor_sets(device_.handle(), ssbo_count, ssbo_writes.data(), 0U, nullptr);
      d.cmd_bind_descriptor_sets(capture_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout(),
                                 0U, 1U, &set, 0U, nullptr);
      if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
        d.cmd_bind_descriptor_sets(capture_pingpong_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   pipeline.layout(), 0U, 1U, &set, 0U, nullptr);
      }
      capture_last_ssbo_layout_ = VK_NULL_HANDLE;
      capture_last_ssbo_valid_mask_ = 0U;
    }
  }
  const std::uint32_t push_bytes = static_cast<std::uint32_t>(align_up_sz(push_cursor, 4U));
  if (push_bytes > 0U && (is_bda || pipeline.push_constant_bytes() > 0U)) {
    alignas(8) std::array<std::uint8_t, kMaxPushConstantBytes> send_buf;
    const std::uint32_t send_bytes =
        std::min(std::max(push_bytes, pipeline.push_constant_bytes()), pc_limit);
    std::memcpy(send_buf.data(), push_data, push_cursor);
    if (send_bytes > push_cursor) {
      std::memset(send_buf.data() + push_cursor, 0, send_bytes - push_cursor);
    }
    if (capture_push_cache_.needs_push(pipeline.layout(), send_buf.data(), send_bytes)) {
      d.cmd_push_constants(capture_cmd_, pipeline.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                           send_bytes, send_buf.data());
      if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
        d.cmd_push_constants(capture_pingpong_cmd_, pipeline.layout(), VK_SHADER_STAGE_COMPUTE_BIT,
                             0U, send_bytes, send_buf.data());
      }
    }
  }
  d.cmd_dispatch(capture_cmd_, launch.grid[0], launch.grid[1], launch.grid[2]);
  if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
    d.cmd_dispatch(capture_pingpong_cmd_, launch.grid[0], launch.grid[1], launch.grid[2]);
  }
  ++capture_dispatch_count_;
  if (out_timeline != nullptr) {
    *out_timeline = 0U;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::bind_ssbo_fallback_locked(
    const UniPipeline& pipeline,
    const std::array<VkDescriptorBufferInfo, kMaxSsboBindings>& ssbo_infos,
    std::uint32_t ssbo_count) noexcept {
  const auto& d = device_.ddisp();
  VkDescriptorSet set = VK_NULL_HANDLE;
  const VkDescriptorSetLayout dsl = device_.ssbo_descriptor_layout();
  VkDescriptorSetAllocateInfo ds_alloc{};
  ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  ds_alloc.descriptorPool = slots_[active_slot_].fallback_pool;
  ds_alloc.descriptorSetCount = 1U;
  ds_alloc.pSetLayouts = &dsl;
  const VkResult ds_res = d.allocate_descriptor_sets(device_.handle(), &ds_alloc, &set);
  if (ds_res != VK_SUCCESS) {
    const auto fl_st = flush_locked(false);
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
    const VkResult ds_res2 = d.allocate_descriptor_sets(device_.handle(), &ds_alloc, &set);
    if (ds_res2 != VK_SUCCESS) {
      std::fprintf(stderr,
                   "vulkan-uni: record_dispatch allocate_descriptor_sets failed vk=%d vk2=%d slot=%u\n",
                   static_cast<int>(ds_res), static_cast<int>(ds_res2), active_slot_);
      return MF_BACKEND_INTERNAL_ERROR;
    }
  }
  auto& cur_slot = slots_[active_slot_];
  std::array<VkWriteDescriptorSet, kMaxSsboBindings> ssbo_writes;
  for (std::uint32_t j = 0U; j < ssbo_count; ++j) {
    ssbo_writes[j] = VkWriteDescriptorSet{
        VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, j, 0U, 1U,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ssbo_infos[j], nullptr};
  }
  d.update_descriptor_sets(device_.handle(), ssbo_count, ssbo_writes.data(), 0U, nullptr);
  d.cmd_bind_descriptor_sets(cur_slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.layout(), 0U,
                             1U, &set, 0U, nullptr);
  cur_slot.last_ssbo_layout = VK_NULL_HANDLE;
  cur_slot.last_ssbo_valid_mask = 0U;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::record_dispatch(
    const UniPipeline& pipeline, const mf_backend_launch_v1& launch,
    const SlotTable<UniMemoryRecord>::Entry* mem_entries, std::size_t mem_count,
    mf_backend_context_v1 context_id, std::uint64_t* out_timeline) noexcept {
  if (__builtin_expect(is_transfer_only_, 0)) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (__builtin_expect(launch.grid[0] == 0U || launch.grid[1] == 0U || launch.grid[2] == 0U ||
                           launch.grid[0] > max_wg_count_[0] || launch.grid[1] > max_wg_count_[1] ||
                           launch.grid[2] > max_wg_count_[2],
                       0)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(mutex_);
  const std::size_t arg_count =
      static_cast<std::size_t>(launch.argument_size / kPackedArgRecordSize);

  alignas(8) std::array<std::uint8_t, kMaxPushConstantBytes> push_buf;
  std::size_t push_cursor = 0U;
  std::array<VkDescriptorBufferInfo, kMaxSsboBindings> ssbo_infos;
  std::uint32_t ssbo_count = 0U;

  const bool barrier_all = (launch.flags & MF_BACKEND_LAUNCH_BARRIER_ALL) != 0U;
  const bool no_barrier = (launch.flags & MF_BACKEND_LAUNCH_NO_BARRIER) != 0U;

  // Raw storage avoids zero-initializing 768 B (2 * 16 * 24 B) on every dispatch.
  alignas(HazardRange) std::byte op_reads_raw[kMaxSsboBindings * sizeof(HazardRange)];
  alignas(HazardRange) std::byte op_writes_raw[kMaxSsboBindings * sizeof(HazardRange)];
  auto* op_reads = reinterpret_cast<HazardRange*>(op_reads_raw);
  auto* op_writes = reinterpret_cast<HazardRange*>(op_writes_raw);
  std::uint32_t op_read_count = 0U;
  std::uint32_t op_write_count = 0U;
  bool op_hazard_overflow = false;

  const bool is_bda = (pipeline.mode() == MF_VULKAN_UNI_MODE_BDA_PUSH_CONST);
  const std::uint32_t pc_limit = device_.push_constant_limit();

  for (std::size_t i = 0U; i < arg_count; ++i) {
    const std::uint8_t* rec = launch.argument_bytes + i * kPackedArgRecordSize;
    std::uint32_t kind = 0U;
    std::uint64_t val = 0U;
    std::memcpy(&kind, rec, sizeof(kind));
    std::memcpy(&val, rec + kPackedArgValueOffset, sizeof(val));

    if (kind == kPackedArgKindBuffer) {
      const std::uint32_t idx_plus_1 = static_cast<std::uint32_t>(val);
      const std::uint32_t gen = static_cast<std::uint32_t>(val >> 32U);
      if (__builtin_expect(mem_entries == nullptr || idx_plus_1 == 0U || idx_plus_1 > mem_count,
                           0)) {
        std::fprintf(stderr,
                     "vulkan-uni: record_dispatch invalid buffer handle arg=%zu handle=%llu\n", i,
                     static_cast<unsigned long long>(val));
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      const auto& entry = mem_entries[idx_plus_1 - 1U];
      if (__builtin_expect(!entry.occupied || entry.generation != gen ||
                               entry.value.context_id != context_id,
                           0)) {
        std::fprintf(stderr,
                     "vulkan-uni: record_dispatch stale/context mismatch arg=%zu handle=%llu\n", i,
                     static_cast<unsigned long long>(val));
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      const UniAllocation& alloc = entry.value.alloc;
      std::uint64_t arg_offset = 0U;
      std::uint64_t arg_range = 0U;
      std::memcpy(&arg_offset, rec + kPackedArgByteOffsetOffset, sizeof(arg_offset));
      std::memcpy(&arg_range, rec + kPackedArgByteRangeOffset, sizeof(arg_range));
      std::uint64_t hazard_size = 0U;
      if (__builtin_expect(arg_offset != 0U, 0)) {
        if (arg_offset >= alloc.requested_size) {
          std::fprintf(stderr,
                       "vulkan-uni: record_dispatch arg_offset OOB arg=%zu handle=%llu off=%llu req=%llu\n",
                       i, static_cast<unsigned long long>(val),
                       static_cast<unsigned long long>(arg_offset),
                       static_cast<unsigned long long>(alloc.requested_size));
          return MF_BACKEND_INVALID_ARGUMENT;
        }
        if (!is_bda) {
          const VkDeviceSize eff_off = alloc.offset + arg_offset;
          const bool aligned_ok = ssbo_offset_align_pow2_
                                      ? ((eff_off & ssbo_offset_align_mask_) == 0U)
                                      : ((eff_off % ssbo_offset_align_) == 0U);
          if (!aligned_ok) {
            std::fprintf(stderr,
                         "vulkan-uni: record_dispatch unaligned ssbo arg=%zu handle=%llu off=%llu align=%llu\n",
                         i, static_cast<unsigned long long>(val),
                         static_cast<unsigned long long>(eff_off),
                         static_cast<unsigned long long>(ssbo_offset_align_));
            return MF_BACKEND_INVALID_ARGUMENT;
          }
        }
        const std::uint64_t remaining = static_cast<std::uint64_t>(alloc.requested_size - arg_offset);
        hazard_size = (arg_range > 0U) ? std::min<std::uint64_t>(arg_range, remaining) : remaining;
      } else if (arg_range > 0U && arg_range < alloc.requested_size) {
        hazard_size = arg_range;
      }

      if (!barrier_all) {
        std::uint32_t subkind = 0U;
        std::memcpy(&subkind, rec + kPackedArgSubkindOffset, sizeof(subkind));
        const bool is_ro = (subkind == MF_BACKEND_ARG_BUFFER_ACCESS_RO);
        const bool is_wo = (subkind == MF_BACKEND_ARG_BUFFER_ACCESS_WO);
        if (!is_wo) {
          if (op_read_count < kMaxSsboBindings) {
            std::construct_at(op_reads + op_read_count++, val, arg_offset, hazard_size);
          } else {
            op_hazard_overflow = true;
          }
        }
        if (!is_ro) {
          if (op_write_count < kMaxSsboBindings) {
            std::construct_at(op_writes + op_write_count++, val, arg_offset, hazard_size);
          } else {
            op_hazard_overflow = true;
          }
        }
      }

      if (is_bda) {
        const std::size_t aligned = align_up_sz(push_cursor, 8U);
        if (__builtin_expect(aligned + sizeof(std::uint64_t) > pc_limit, 0)) {
          return MF_BACKEND_INVALID_ARGUMENT;
        }
        if (aligned > push_cursor) {
          if (aligned - push_cursor == 4U) {
            const std::uint32_t zero = 0U;
            std::memcpy(push_buf.data() + push_cursor, &zero, 4U);
          } else {
            std::memset(push_buf.data() + push_cursor, 0, aligned - push_cursor);
          }
        }
        push_cursor = aligned;
        const std::uint64_t effective_bda = alloc.bda + arg_offset;
        std::memcpy(push_buf.data() + push_cursor, &effective_bda, sizeof(effective_bda));
        push_cursor += sizeof(effective_bda);
      } else {
        if (__builtin_expect(ssbo_count >= kMaxSsboBindings, 0)) {
          return MF_BACKEND_INVALID_ARGUMENT;
        }
        ssbo_infos[ssbo_count] = VkDescriptorBufferInfo{alloc.buffer, alloc.offset + arg_offset,
                                                        alloc.requested_size - arg_offset};
        ++ssbo_count;
      }
    } else {
      std::uint32_t size_bytes = 0U;
      std::memcpy(&size_bytes, rec + kPackedArgSizeOffset, sizeof(size_bytes));
      const std::size_t sz = (size_bytes == 8U) ? 8U : 4U;
      const std::size_t aligned = align_up_sz(push_cursor, sz);
      if (__builtin_expect(aligned + sz > pc_limit, 0)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      if (aligned > push_cursor) {
        if (aligned - push_cursor == 4U) {
          const std::uint32_t zero = 0U;
          std::memcpy(push_buf.data() + push_cursor, &zero, 4U);
        } else {
          std::memset(push_buf.data() + push_cursor, 0, aligned - push_cursor);
        }
      }
      push_cursor = aligned;
      if (sz == 8U) {
        std::memcpy(push_buf.data() + push_cursor, &val, sizeof(val));
      } else {
        const auto v32 = static_cast<std::uint32_t>(val);
        std::memcpy(push_buf.data() + push_cursor, &v32, sizeof(v32));
      }
      push_cursor += sz;
    }
  }

  if (__builtin_expect(capturing_, 0)) {
    return record_dispatch_capturing_locked(
        pipeline, launch, is_bda, barrier_all, no_barrier, op_reads, op_read_count, op_writes,
        op_write_count, op_hazard_overflow, ssbo_infos, ssbo_count, push_buf.data(), push_cursor,
        pc_limit, out_timeline);
  }

  // Preserve strict FIFO ordering if graphs were queued before this regular dispatch.
  if (__builtin_expect(pending_graph_count_ > 0U, 0)) {
    const auto fl_st = flush_pending_graphs_locked(false);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }

  const auto rec_st = ensure_recording_locked();
  if (__builtin_expect(rec_st != MF_BACKEND_SUCCESS, 0)) {
    return rec_st;
  }

  const auto& d = *ddisp_;
  auto& slot = slots_[active_slot_];
  if (__builtin_expect(barrier_all, 0)) {
    if (slot.dispatch_count > 0U) {
      emit_intra_batch_barrier_locked(slot.cmd, slot.has_pending_transfer);
      slot.has_pending_transfer = false;
      slot.hazard.reset();
    }
    slot.hazard.overflow = true;
  } else if (slot.hazard.evaluate_dispatch(slot.dispatch_count, force_barrier_, false, no_barrier,
                                           op_reads, op_read_count, op_writes, op_write_count,
                                           op_hazard_overflow)) {
    emit_intra_batch_barrier_locked(slot.cmd, slot.has_pending_transfer);
    slot.has_pending_transfer = false;
  }

  if (__builtin_expect(slot.last_pipeline != pipeline.handle(), 0)) {
    d.cmd_bind_pipeline(slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle());
    slot.last_pipeline = pipeline.handle();
    if (slot.push_cache.layout != pipeline.layout()) {
      slot.push_cache.reset();
    }
    if (is_bda) {
      slot.last_ssbo_layout = VK_NULL_HANDLE;
      slot.last_ssbo_valid_mask = 0U;
    }
  }

  if (!is_bda && ssbo_count > 0U) {
    if (__builtin_expect(uses_push_descriptor_, 1)) {
      push_ssbo_descriptors_cached_impl(d, slot.cmd, VK_NULL_HANDLE, pipeline.layout(), ssbo_count,
                                        ssbo_infos, slot.last_ssbo_layout,
                                        slot.last_ssbo_valid_mask, slot.last_ssbo_infos);
    } else {
      const auto fb_st = bind_ssbo_fallback_locked(pipeline, ssbo_infos, ssbo_count);
      if (fb_st != MF_BACKEND_SUCCESS) {
        return fb_st;
      }
    }
  }

  auto& cur_slot = slots_[active_slot_];
  cur_slot.all_buffers_used = true;
  const std::uint32_t push_bytes = static_cast<std::uint32_t>(align_up_sz(push_cursor, 4U));
  if (push_bytes > 0U && (is_bda || pipeline.push_constant_bytes() > 0U)) {
    const std::uint32_t send_bytes =
        std::min(std::max(push_bytes, pipeline.push_constant_bytes()), pc_limit);
    if (send_bytes > push_cursor) {
      std::memset(push_buf.data() + push_cursor, 0, send_bytes - push_cursor);
    }
    if (cur_slot.push_cache.needs_push(pipeline.layout(), push_buf.data(), send_bytes)) {
      d.cmd_push_constants(cur_slot.cmd, pipeline.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                           send_bytes, push_buf.data());
    }
  }

  d.cmd_dispatch(cur_slot.cmd, launch.grid[0], launch.grid[1], launch.grid[2]);
  ++cur_slot.dispatch_count;
  wait_tracker_.record_dispatch(reinterpret_cast<std::uintptr_t>(pipeline.handle()),
                                launch.grid[0], launch.grid[1], launch.grid[2]);
  last_recorded_timeline_ = cur_slot.pending_timeline;
  if (out_timeline != nullptr) {
    *out_timeline = cur_slot.pending_timeline;
  }
  ++pending_committed_;

  if (__builtin_expect(cur_slot.dispatch_count >= batch_limit_.load(std::memory_order_relaxed),
                       0)) {
    return flush_locked(false);
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::record_dispatch_fast_capturing_locked(
    const UniPipeline& pipeline, const mf_vulkan_uni_fast_dispatch_v1& dispatch, bool is_bda,
    bool barrier_all, bool no_barrier, std::uint64_t* out_timeline) noexcept {
  const std::uint32_t ssbo_count = dispatch.ssbo_count;
  const std::uint32_t push_size = dispatch.push_size;
  std::array<VkDescriptorBufferInfo, kMaxSsboBindings> ssbo_infos{};
  for (std::uint32_t i = 0U; i < ssbo_count; ++i) {
    VkBuffer buf_h = VK_NULL_HANDLE;
    std::memcpy(&buf_h, &dispatch.ssbo_bindings[i].vk_buffer, sizeof(buf_h));
    ssbo_infos[i] = VkDescriptorBufferInfo{buf_h, dispatch.ssbo_bindings[i].offset,
                                           dispatch.ssbo_bindings[i].range};
  }
  std::array<HazardRange, kMaxSsboBindings> op_reads{};
  std::array<HazardRange, kMaxSsboBindings> op_writes{};
  const std::uint32_t rc = std::min<std::uint32_t>(dispatch.read_hazard_count, kMaxSsboBindings);
  const std::uint32_t wc = std::min<std::uint32_t>(dispatch.write_hazard_count, kMaxSsboBindings);
  const bool ovf = (dispatch.read_hazard_count > kMaxSsboBindings ||
                    dispatch.write_hazard_count > kMaxSsboBindings);
  for (std::uint32_t i = 0U; i < rc; ++i) {
    op_reads[i] = HazardRange{dispatch.read_hazards[i].handle, dispatch.read_hazards[i].offset,
                              dispatch.read_hazards[i].size};
  }
  for (std::uint32_t i = 0U; i < wc; ++i) {
    op_writes[i] = HazardRange{dispatch.write_hazards[i].handle, dispatch.write_hazards[i].offset,
                               dispatch.write_hazards[i].size};
  }
  mf_backend_launch_v1 launch{};
  launch.grid[0] = dispatch.grid[0];
  launch.grid[1] = dispatch.grid[1];
  launch.grid[2] = dispatch.grid[2];
  launch.flags = dispatch.flags;
  return record_dispatch_capturing_locked(
      pipeline, launch, is_bda, barrier_all, no_barrier, op_reads.data(), rc, op_writes.data(), wc,
      ovf, ssbo_infos, ssbo_count, static_cast<const std::uint8_t*>(dispatch.push_bytes), push_size,
      push_constant_limit_, out_timeline);
}

mf_backend_status_v1 UniQueue::bind_ssbo_fast_fallback_locked(
    const UniPipeline& pipeline, const mf_vulkan_uni_ssbo_binding_v1* ssbo_bindings,
    std::uint32_t ssbo_count) noexcept {
  std::array<VkDescriptorBufferInfo, kMaxSsboBindings> ssbo_infos{};
  for (std::uint32_t i = 0U; i < ssbo_count; ++i) {
    VkBuffer buf_h = VK_NULL_HANDLE;
    std::memcpy(&buf_h, &ssbo_bindings[i].vk_buffer, sizeof(buf_h));
    ssbo_infos[i] =
        VkDescriptorBufferInfo{buf_h, ssbo_bindings[i].offset, ssbo_bindings[i].range};
  }
  return bind_ssbo_fallback_locked(pipeline, ssbo_infos, ssbo_count);
}

void UniQueue::begin_batch_fast() noexcept { mutex_.lock(); }

void UniQueue::end_batch_fast() noexcept { mutex_.unlock(); }

mf_backend_status_v1 UniQueue::record_dispatch_fast_locked(
    const UniPipeline& pipeline, const mf_vulkan_uni_fast_dispatch_v1& dispatch,
    std::uint64_t* out_timeline, const std::uint64_t* extra_vk_buffers,
    std::uint32_t extra_vk_buffer_count) noexcept {
  if (__builtin_expect(is_transfer_only_, 0)) {
    return MF_BACKEND_UNSUPPORTED;
  }
  const std::uint32_t ssbo_count = dispatch.ssbo_count;
  const std::uint32_t push_size = dispatch.push_size;
  if (__builtin_expect(ssbo_count > kMaxSsboBindings || push_size > push_constant_limit_ ||
                           dispatch.grid[0] == 0U || dispatch.grid[1] == 0U ||
                           dispatch.grid[2] == 0U || dispatch.grid[0] > max_wg_count_[0] ||
                           dispatch.grid[1] > max_wg_count_[1] ||
                           dispatch.grid[2] > max_wg_count_[2],
                       0)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const bool is_bda = (pipeline.mode() == MF_VULKAN_UNI_MODE_BDA_PUSH_CONST);
  const bool barrier_all = (dispatch.flags & MF_BACKEND_LAUNCH_BARRIER_ALL) != 0U;
  const bool no_barrier = (dispatch.flags & MF_BACKEND_LAUNCH_NO_BARRIER) != 0U;

  if (__builtin_expect(capturing_, 0)) {
    return record_dispatch_fast_capturing_locked(pipeline, dispatch, is_bda, barrier_all,
                                                 no_barrier, out_timeline);
  }

  if (__builtin_expect(pending_graph_count_ > 0U, 0)) {
    const auto fl_st = flush_pending_graphs_locked(false);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }

  const auto rec_st = ensure_recording_locked();
  if (__builtin_expect(rec_st != MF_BACKEND_SUCCESS, 0)) {
    return rec_st;
  }

  const auto& d = *ddisp_;
  auto& slot = slots_[active_slot_];
  if (__builtin_expect(barrier_all, 0)) {
    if (slot.dispatch_count > 0U) {
      emit_intra_batch_barrier_locked(slot.cmd, slot.has_pending_transfer);
      slot.has_pending_transfer = false;
      slot.hazard.reset();
    }
    slot.hazard.overflow = true;
  } else if (slot.hazard.evaluate_dispatch(slot.dispatch_count, force_barrier_, false, no_barrier,
                                           dispatch.read_hazards, dispatch.read_hazard_count,
                                           dispatch.write_hazards, dispatch.write_hazard_count,
                                           false)) {
    emit_intra_batch_barrier_locked(slot.cmd, slot.has_pending_transfer);
    slot.has_pending_transfer = false;
  }

  if (__builtin_expect(slot.last_pipeline != pipeline.handle(), 0)) {
    d.cmd_bind_pipeline(slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle());
    slot.last_pipeline = pipeline.handle();
    if (slot.push_cache.layout != pipeline.layout()) {
      slot.push_cache.reset();
    }
    if (is_bda) {
      slot.last_ssbo_layout = VK_NULL_HANDLE;
      slot.last_ssbo_valid_mask = 0U;
    }
  }

  if (is_bda) {
    slot.all_buffers_used = true;
  } else if (ssbo_count > 0U) {
    if (__builtin_expect(uses_push_descriptor_, 1)) {
      push_ssbo_descriptors_cached_fast_impl(d, slot.cmd, pipeline.layout(), ssbo_count,
                                             dispatch.ssbo_bindings, slot.last_ssbo_layout,
                                             slot.last_ssbo_valid_mask, slot.last_ssbo_infos,
                                             slot.used_buf_bloom);
    } else {
      const auto fb_st = bind_ssbo_fast_fallback_locked(pipeline, dispatch.ssbo_bindings, ssbo_count);
      if (fb_st != MF_BACKEND_SUCCESS) {
        return fb_st;
      }
      auto& fb_slot = slots_[active_slot_];
      for (std::uint32_t j = 0U; j < ssbo_count; ++j) {
        fb_slot.mark_buffer_used_u64(dispatch.ssbo_bindings[j].vk_buffer);
      }
    }
  }

  auto& cur_slot = slots_[active_slot_];
  if (!is_bda) {
    if (__builtin_expect(extra_vk_buffer_count == std::numeric_limits<std::uint32_t>::max(), 0)) {
      cur_slot.all_buffers_used = true;
    } else if (extra_vk_buffer_count > 0U && extra_vk_buffers != nullptr) {
      for (std::uint32_t j = 0U; j < extra_vk_buffer_count; ++j) {
        if (extra_vk_buffers[j] != 0U) {
          cur_slot.mark_buffer_used_u64(extra_vk_buffers[j]);
        }
      }
    }
  }
  if (push_size > 0U && (is_bda || pipeline.push_constant_bytes() > 0U)) {
    const std::uint32_t aligned_push = static_cast<std::uint32_t>(align_up_sz(push_size, 4U));
    const std::uint32_t send_bytes =
        std::min(std::max(aligned_push, pipeline.push_constant_bytes()), push_constant_limit_);
    if (__builtin_expect(send_bytes == push_size, 1)) {
      if (cur_slot.push_cache.needs_push(pipeline.layout(), dispatch.push_bytes, send_bytes)) {
        d.cmd_push_constants(cur_slot.cmd, pipeline.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                             send_bytes, dispatch.push_bytes);
      }
    } else {
      alignas(8) std::array<std::uint8_t, kMaxPushConstantBytes> send_buf;
      std::memcpy(send_buf.data(), dispatch.push_bytes, push_size);
      std::memset(send_buf.data() + push_size, 0, send_bytes - push_size);
      if (cur_slot.push_cache.needs_push(pipeline.layout(), send_buf.data(), send_bytes)) {
        d.cmd_push_constants(cur_slot.cmd, pipeline.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                             send_bytes, send_buf.data());
      }
    }
  }

  d.cmd_dispatch(cur_slot.cmd, dispatch.grid[0], dispatch.grid[1], dispatch.grid[2]);
  ++cur_slot.dispatch_count;
  wait_tracker_.record_dispatch(reinterpret_cast<std::uintptr_t>(pipeline.handle()),
                                dispatch.grid[0], dispatch.grid[1], dispatch.grid[2]);
  last_recorded_timeline_ = cur_slot.pending_timeline;
  if (out_timeline != nullptr) {
    *out_timeline = cur_slot.pending_timeline;
  }
  ++pending_committed_;

  if (__builtin_expect(cur_slot.dispatch_count >= batch_limit_.load(std::memory_order_relaxed),
                       0)) {
    return flush_locked(false);
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::record_dispatch_fast(
    const UniPipeline& pipeline, const mf_vulkan_uni_fast_dispatch_v1& dispatch,
    std::uint64_t* out_timeline) noexcept {
  if (__builtin_expect(is_transfer_only_, 0)) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (__builtin_expect(
          dispatch.ssbo_count > kMaxSsboBindings || dispatch.push_size > push_constant_limit_, 0)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(mutex_);
  return record_dispatch_fast_locked(pipeline, dispatch, out_timeline);
}

mf_backend_status_v1 UniQueue::record_dispatch_fast_and_flush(
    const UniPipeline& pipeline, const mf_vulkan_uni_fast_dispatch_v1& dispatch,
    std::uint64_t* out_timeline) noexcept {
  if (__builtin_expect(is_transfer_only_, 0)) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (__builtin_expect(
          dispatch.ssbo_count > kMaxSsboBindings || dispatch.push_size > push_constant_limit_, 0)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(mutex_);
  const mf_backend_status_v1 st = record_dispatch_fast_locked(pipeline, dispatch, out_timeline);
  if (__builtin_expect(st != MF_BACKEND_SUCCESS, 0)) {
    return st;
  }
  if (__builtin_expect(!capturing_ && slots_[active_slot_].recording, 1)) {
    return flush_locked(true);
  }
  return MF_BACKEND_SUCCESS;
}

void UniQueue::preopen_next_slot() noexcept {
  std::lock_guard lock(mutex_);
  if (fence_mapped_ != nullptr) {
    update_completed_from_host_fence_locked();
  }
  if (completed_timeline_ >= submitted_timeline_ && !slots_[active_slot_].recording &&
      pending_graph_count_ == 0U) {
    wait_tracker_.reset_pending();
  }
  if (capturing_ || timestamps_enabled_ || pending_graph_count_ > 0U) {
    return;
  }
  auto& slot = slots_[active_slot_];
  if (slot.recording || slot.pre_opened || slot.cmd == VK_NULL_HANDLE) {
    return;
  }
  if (slot.pending_timeline > retired_timeline_) {
    if (ensure_retired_locked(slot.pending_timeline, kDefaultTimeoutNs) != MF_BACKEND_SUCCESS) {
      return;
    }
  }
  harvest_slot_timestamps_locked(slot);
  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  if (slot.fallback_pool != VK_NULL_HANDLE) {
    if (d.reset_descriptor_pool(dev, slot.fallback_pool, 0U) != VK_SUCCESS) {
      return;
    }
  }
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (d.begin_command_buffer(slot.cmd, &begin) != VK_SUCCESS) {
    return;
  }
  slot.scope_ids.clear();
  slot.open_scope_idx = -1;
  slot.timestamps_harvested = true;
  slot.pending_timeline = 0U;
  slot.dispatch_count = 0U;
  slot.last_pipeline = VK_NULL_HANDLE;
  slot.last_ssbo_layout = VK_NULL_HANDLE;
  slot.last_ssbo_valid_mask = 0U;
  slot.push_cache.reset();
  slot.hazard.reset();
  slot.has_pending_transfer = false;
  slot.clear_used_buffers();
  slot.pre_opened = true;
}

mf_backend_status_v1 UniQueue::record_dispatch_fast_extra_buffers(
    const UniPipeline& pipeline, const mf_vulkan_uni_fast_dispatch_v1& dispatch,
    const std::uint64_t* extra_vk_buffers, std::uint32_t extra_vk_buffer_count,
    std::uint64_t* out_timeline) noexcept {
  if (__builtin_expect(is_transfer_only_, 0)) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (__builtin_expect(
          dispatch.ssbo_count > kMaxSsboBindings || dispatch.push_size > push_constant_limit_, 0)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(mutex_);
  return record_dispatch_fast_locked(pipeline, dispatch, out_timeline, extra_vk_buffers,
                                     extra_vk_buffer_count);
}

mf_backend_status_v1 UniQueue::record_dispatch_batch_fast(
    const mf_vulkan_uni_fast_batch_item_v1* items, std::uint32_t item_count,
    std::uint64_t* out_timelines) noexcept {
  if (__builtin_expect(is_transfer_only_, 0)) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (__builtin_expect(item_count == 0U, 0)) {
    return MF_BACKEND_SUCCESS;
  }
  std::lock_guard lock(mutex_);
  if (__builtin_expect(capturing_, 0)) {
    for (std::uint32_t i = 0U; i < item_count; ++i) {
      const auto* pl = static_cast<const UniPipeline*>(items[i].resolved_pipeline);
      const auto& disp = items[i].dispatch;
      if (__builtin_expect(pl == nullptr || disp.grid[0] == 0U || disp.grid[1] == 0U ||
                               disp.grid[2] == 0U || disp.grid[0] > max_wg_count_[0] ||
                               disp.grid[1] > max_wg_count_[1] || disp.grid[2] > max_wg_count_[2] ||
                               disp.ssbo_count > kMaxSsboBindings ||
                               disp.push_size > push_constant_limit_,
                           0)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      const bool is_bda = (pl->mode() == MF_VULKAN_UNI_MODE_BDA_PUSH_CONST);
      const bool barrier_all = (disp.flags & MF_BACKEND_LAUNCH_BARRIER_ALL) != 0U;
      const bool no_barrier = (disp.flags & MF_BACKEND_LAUNCH_NO_BARRIER) != 0U;
      const auto st = record_dispatch_fast_capturing_locked(
          *pl, disp, is_bda, barrier_all, no_barrier,
          out_timelines != nullptr ? &out_timelines[i] : nullptr);
      if (__builtin_expect(st != MF_BACKEND_SUCCESS, 0)) {
        return st;
      }
    }
    return MF_BACKEND_SUCCESS;
  }

  if (__builtin_expect(pending_graph_count_ > 0U, 0)) {
    const auto fl_st = flush_pending_graphs_locked(false);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }

  const auto& d = *ddisp_;
  const std::uint32_t pc_limit = push_constant_limit_;
  const std::uint32_t blim = batch_limit_.load(std::memory_order_relaxed);
  const bool use_push_desc = uses_push_descriptor_;
  const bool force_bar = force_barrier_;

  CommandSlot* slot = &slots_[active_slot_];
  if (__builtin_expect(!slot->recording, 0)) {
    const auto rec_st = prepare_active_slot_locked(next_timeline_++);
    if (__builtin_expect(rec_st != MF_BACKEND_SUCCESS, 0)) {
      return rec_st;
    }
    slot = &slots_[active_slot_];
  }

  std::uint64_t batch_committed = 0U;
  std::uint64_t last_tl = slot->pending_timeline;

  for (std::uint32_t i = 0U; i < item_count; ++i) {
    const auto* pl = static_cast<const UniPipeline*>(items[i].resolved_pipeline);
    const auto& disp = items[i].dispatch;
    const std::uint32_t ssbo_count = disp.ssbo_count;
    const std::uint32_t push_size = disp.push_size;
    if (__builtin_expect(pl == nullptr || disp.grid[0] == 0U || disp.grid[1] == 0U ||
                             disp.grid[2] == 0U || disp.grid[0] > max_wg_count_[0] ||
                             disp.grid[1] > max_wg_count_[1] || disp.grid[2] > max_wg_count_[2] ||
                             ssbo_count > kMaxSsboBindings ||
                             push_size > pc_limit,
                         0)) {
      if (batch_committed > 0U) {
        last_recorded_timeline_ = last_tl;
        pending_committed_ += batch_committed;
      }
      return MF_BACKEND_INVALID_ARGUMENT;
    }

    if (__builtin_expect(!slot->recording, 0)) {
      const auto rec_st = prepare_active_slot_locked(next_timeline_++);
      if (__builtin_expect(rec_st != MF_BACKEND_SUCCESS, 0)) {
        if (batch_committed > 0U) {
          last_recorded_timeline_ = last_tl;
          pending_committed_ += batch_committed;
        }
        return rec_st;
      }
      slot = &slots_[active_slot_];
    }

    const bool is_bda = (pl->mode() == MF_VULKAN_UNI_MODE_BDA_PUSH_CONST);
    const bool barrier_all = (disp.flags & MF_BACKEND_LAUNCH_BARRIER_ALL) != 0U;
    const bool no_barrier = (disp.flags & MF_BACKEND_LAUNCH_NO_BARRIER) != 0U;
    const VkCommandBuffer cmd = slot->cmd;

    if (__builtin_expect(barrier_all, 0)) {
      if (slot->dispatch_count > 0U) {
        emit_intra_batch_barrier_locked(cmd, slot->has_pending_transfer);
        slot->has_pending_transfer = false;
        slot->hazard.reset();
      }
      slot->hazard.overflow = true;
    } else if (slot->hazard.evaluate_dispatch(slot->dispatch_count, force_bar, false, no_barrier,
                                              disp.read_hazards, disp.read_hazard_count,
                                              disp.write_hazards, disp.write_hazard_count, false)) {
      emit_intra_batch_barrier_locked(cmd, slot->has_pending_transfer);
      slot->has_pending_transfer = false;
    }

    const VkPipeline pl_handle = pl->handle();
    const VkPipelineLayout pl_layout = pl->layout();
    if (__builtin_expect(slot->last_pipeline != pl_handle, 0)) {
      d.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_handle);
      slot->last_pipeline = pl_handle;
      if (slot->push_cache.layout != pl_layout) {
        slot->push_cache.reset();
      }
      if (is_bda) {
        slot->last_ssbo_layout = VK_NULL_HANDLE;
        slot->last_ssbo_valid_mask = 0U;
      }
    }

    if (is_bda) {
      slot->all_buffers_used = true;
    } else if (ssbo_count > 0U) {
      if (__builtin_expect(use_push_desc, 1)) {
        push_ssbo_descriptors_cached_fast_impl(d, cmd, pl_layout, ssbo_count, disp.ssbo_bindings,
                                               slot->last_ssbo_layout, slot->last_ssbo_valid_mask,
                                               slot->last_ssbo_infos, slot->used_buf_bloom);
      } else {
        const auto fb_st = bind_ssbo_fast_fallback_locked(*pl, disp.ssbo_bindings, ssbo_count);
        if (__builtin_expect(fb_st != MF_BACKEND_SUCCESS, 0)) {
          if (batch_committed > 0U) {
            last_recorded_timeline_ = last_tl;
            pending_committed_ += batch_committed;
          }
          return fb_st;
        }
        slot = &slots_[active_slot_];
        for (std::uint32_t j = 0U; j < ssbo_count; ++j) {
          slot->mark_buffer_used_u64(disp.ssbo_bindings[j].vk_buffer);
        }
      }
    }

    const VkCommandBuffer cur_cmd = slot->cmd;
    if (push_size > 0U && (is_bda || pl->push_constant_bytes() > 0U)) {
      const std::uint32_t aligned_push = static_cast<std::uint32_t>(align_up_sz(push_size, 4U));
      const std::uint32_t send_bytes =
          std::min(std::max(aligned_push, pl->push_constant_bytes()), pc_limit);
      if (__builtin_expect(send_bytes == push_size, 1)) {
        if (slot->push_cache.needs_push(pl_layout, disp.push_bytes, send_bytes)) {
          d.cmd_push_constants(cur_cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0U, send_bytes,
                               disp.push_bytes);
        }
      } else {
        alignas(8) std::array<std::uint8_t, kMaxPushConstantBytes> send_buf;
        std::memcpy(send_buf.data(), disp.push_bytes, push_size);
        std::memset(send_buf.data() + push_size, 0, send_bytes - push_size);
        if (slot->push_cache.needs_push(pl_layout, send_buf.data(), send_bytes)) {
          d.cmd_push_constants(cur_cmd, pl_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0U, send_bytes,
                               send_buf.data());
        }
      }
    }

    d.cmd_dispatch(cur_cmd, disp.grid[0], disp.grid[1], disp.grid[2]);
    ++slot->dispatch_count;
    wait_tracker_.record_dispatch(reinterpret_cast<std::uintptr_t>(pl_handle), disp.grid[0],
                                  disp.grid[1], disp.grid[2]);
    last_tl = slot->pending_timeline;
    if (out_timelines != nullptr) {
      out_timelines[i] = last_tl;
    }
    ++batch_committed;

    if (__builtin_expect(slot->dispatch_count >= blim, 0)) {
      last_recorded_timeline_ = last_tl;
      pending_committed_ += batch_committed;
      batch_committed = 0U;
      const auto fl_st = flush_locked(false);
      if (__builtin_expect(fl_st != MF_BACKEND_SUCCESS, 0)) {
        return fl_st;
      }
      slot = &slots_[active_slot_];
    }
  }

  if (batch_committed > 0U) {
    last_recorded_timeline_ = last_tl;
    pending_committed_ += batch_committed;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::record_raw_bda_dispatch(const UniPipeline& pipeline,
                                                       const void* push_bytes,
                                                       std::uint32_t push_size, std::uint32_t gx,
                                                       std::uint32_t gy, std::uint32_t gz,
                                                       std::uint32_t flags) noexcept {
  if (is_transfer_only_) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (pipeline.mode() != MF_VULKAN_UNI_MODE_BDA_PUSH_CONST || gx == 0U || gy == 0U || gz == 0U ||
      gx > max_wg_count_[0] || gy > max_wg_count_[1] || gz > max_wg_count_[2]) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const std::uint32_t pc_limit = device_.push_constant_limit();
  if (push_size > pc_limit || (push_size > 0U && push_bytes == nullptr)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(mutex_);
  const auto& d = device_.ddisp();

  alignas(8) std::array<std::uint8_t, kMaxPushConstantBytes> push_buf;
  const std::uint32_t send_bytes = std::min(
      std::max(static_cast<std::uint32_t>(align_up_sz(push_size, 4U)), pipeline.push_constant_bytes()),
      pc_limit);
  if (push_size > 0U) {
    std::memcpy(push_buf.data(), push_bytes, push_size);
  }
  if (send_bytes > push_size) {
    std::memset(push_buf.data() + push_size, 0, send_bytes - push_size);
  }
  const bool skip_barrier = !force_barrier_ && ((flags & MF_VULKAN_UNI_DISPATCH_NO_BARRIER) != 0U);
  const bool flush_now = (flags & MF_VULKAN_UNI_DISPATCH_FLUSH_NOW) != 0U;
  const bool flush_async = (flags & MF_VULKAN_UNI_DISPATCH_FLUSH_ASYNC) != 0U;

  if (capturing_) {
    if (capture_dispatch_count_ > 0U && !skip_barrier) {
      emit_intra_batch_barrier_locked(capture_cmd_, capture_has_pending_transfer_);
      if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
        emit_intra_batch_barrier_locked(capture_pingpong_cmd_, capture_has_pending_transfer_);
      }
      capture_has_pending_transfer_ = false;
    }
    capture_hazard_.overflow = true;
    if (capture_last_pipeline_ != pipeline.handle()) {
      d.cmd_bind_pipeline(capture_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle());
      if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
        d.cmd_bind_pipeline(capture_pingpong_cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle());
      }
      capture_last_pipeline_ = pipeline.handle();
      capture_last_ssbo_layout_ = VK_NULL_HANDLE;
      capture_last_ssbo_valid_mask_ = 0U;
      if (capture_push_cache_.layout != pipeline.layout()) {
        capture_push_cache_.reset();
      }
    }
    if (send_bytes > 0U &&
        capture_push_cache_.needs_push(pipeline.layout(), push_buf.data(), send_bytes)) {
      d.cmd_push_constants(capture_cmd_, pipeline.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                           send_bytes, push_buf.data());
      if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
        d.cmd_push_constants(capture_pingpong_cmd_, pipeline.layout(), VK_SHADER_STAGE_COMPUTE_BIT,
                             0U, send_bytes, push_buf.data());
      }
    }
    d.cmd_dispatch(capture_cmd_, gx, gy, gz);
    if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
      d.cmd_dispatch(capture_pingpong_cmd_, gx, gy, gz);
    }
    ++capture_dispatch_count_;
    return MF_BACKEND_SUCCESS;
  }

  if (pending_graph_count_ > 0U) {
    const auto fl_st = flush_pending_graphs_locked(false);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }

  const auto rec_st = ensure_recording_locked();
  if (rec_st != MF_BACKEND_SUCCESS) {
    return rec_st;
  }

  auto& slot = slots_[active_slot_];
  if (slot.dispatch_count > 0U && !skip_barrier) {
    emit_intra_batch_barrier_locked(slot.cmd, slot.has_pending_transfer);
    slot.has_pending_transfer = false;
  }
  slot.hazard.overflow = true;
  slot.all_buffers_used = true;

  if (slot.last_pipeline != pipeline.handle()) {
    d.cmd_bind_pipeline(slot.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.handle());
    slot.last_pipeline = pipeline.handle();
    slot.last_ssbo_layout = VK_NULL_HANDLE;
    slot.last_ssbo_valid_mask = 0U;
    if (slot.push_cache.layout != pipeline.layout()) {
      slot.push_cache.reset();
    }
  }
  if (send_bytes > 0U &&
      slot.push_cache.needs_push(pipeline.layout(), push_buf.data(), send_bytes)) {
    d.cmd_push_constants(slot.cmd, pipeline.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0U, send_bytes,
                         push_buf.data());
  }
  d.cmd_dispatch(slot.cmd, gx, gy, gz);
  ++slot.dispatch_count;
  wait_tracker_.record_dispatch(reinterpret_cast<std::uintptr_t>(pipeline.handle()), gx, gy, gz);
  last_recorded_timeline_ = slot.pending_timeline;
  ++pending_committed_;

  if (flush_now) {
    return flush_locked(true);
  }
  if (flush_async || slot.dispatch_count >= batch_limit_.load(std::memory_order_relaxed)) {
    return flush_locked(false);
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::record_buffer_copy(VkBuffer src_buffer, VkDeviceSize src_off,
                                                  VkBuffer dst_buffer, VkDeviceSize dst_off,
                                                  VkDeviceSize bytes,
                                                  mf_backend_memory_v1 src_handle,
                                                  mf_backend_memory_v1 dst_handle,
                                                  std::uint64_t* out_timeline) noexcept {
  std::lock_guard lock(mutex_);

  auto check_copy_hazard = [&](VkCommandBuffer cmd, HazardTracker& tracker,
                               std::uint32_t prior_ops) noexcept -> bool {
    const bool need_barrier =
        tracker.evaluate_copy(prior_ops, force_barrier_, src_handle, dst_handle);
    if (need_barrier) {
      emit_intra_batch_barrier_locked(cmd);
    }
    return need_barrier;
  };

  VkBufferCopy region{};
  region.srcOffset = src_off;
  region.dstOffset = dst_off;
  region.size = bytes;

  if (capturing_) {
    const bool did_copy_bar =
        check_copy_hazard(capture_cmd_, capture_hazard_, capture_dispatch_count_);
    if (capture_pingpong_cmd_ != VK_NULL_HANDLE && did_copy_bar) {
      emit_intra_batch_barrier_locked(capture_pingpong_cmd_, true);
    }
    device_.ddisp().cmd_copy_buffer(capture_cmd_, src_buffer, dst_buffer, 1U, &region);
    if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
      device_.ddisp().cmd_copy_buffer(capture_pingpong_cmd_, src_buffer, dst_buffer, 1U, &region);
    }
    capture_has_pending_transfer_ = true;
    capture_any_transfer_ = true;
    ++capture_dispatch_count_;
    if (out_timeline != nullptr) {
      *out_timeline = 0U;
    }
    return MF_BACKEND_SUCCESS;
  }

  if (pending_graph_count_ > 0U) {
    const auto fl_st = flush_pending_graphs_locked(false);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }

  const auto rec_st = ensure_recording_locked();
  if (rec_st != MF_BACKEND_SUCCESS) {
    return rec_st;
  }

  auto& slot = slots_[active_slot_];
  check_copy_hazard(slot.cmd, slot.hazard, slot.dispatch_count);
  slot.mark_buffer_used(src_buffer);
  slot.mark_buffer_used(dst_buffer);
  device_.ddisp().cmd_copy_buffer(slot.cmd, src_buffer, dst_buffer, 1U, &region);
  slot.has_pending_transfer = true;
  ++slot.dispatch_count;
  wait_tracker_.record_copy(static_cast<std::uint64_t>(bytes));
  last_recorded_timeline_ = slot.pending_timeline;
  if (out_timeline != nullptr) {
    *out_timeline = slot.pending_timeline;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::begin_capture() noexcept {
  std::lock_guard lock(mutex_);
  if (capturing_) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto fl_st = flush_locked(false);
  if (fl_st != MF_BACKEND_SUCCESS) {
    return fl_st;
  }

  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();

  VkCommandPoolCreateInfo pool_info{};
  pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pool_info.queueFamilyIndex = queue_family_index_;
  if (d.create_command_pool(dev, &pool_info, nullptr, &capture_pool_) != VK_SUCCESS) {
    return MF_BACKEND_INTERNAL_ERROR;
  }

  const auto& info = device_.info();
  const std::uint32_t valid_bits =
      is_transfer_only_ ? info.transfer_timestamp_valid_bits : info.compute_timestamp_valid_bits;
  const bool with_pingpong_ts =
      timestamps_enabled_ && info.timestamp_period > 0.0F && valid_bits > 0U;

  VkCommandBufferAllocateInfo cb_alloc{};
  cb_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cb_alloc.commandPool = capture_pool_;
  cb_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cb_alloc.commandBufferCount = with_pingpong_ts ? 2U : 1U;
  std::array<VkCommandBuffer, 2> cbs{VK_NULL_HANDLE, VK_NULL_HANDLE};
  if (d.allocate_command_buffers(dev, &cb_alloc, cbs.data()) != VK_SUCCESS) {
    abort_capture_locked();
    return MF_BACKEND_INTERNAL_ERROR;
  }
  capture_cmd_ = cbs[0];
  capture_pingpong_cmd_ = with_pingpong_ts ? cbs[1] : VK_NULL_HANDLE;

  if (with_pingpong_ts) {
    const std::uint32_t qcount = timestamp_max_scopes_ * 2U;
    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = qcount;
    for (std::uint32_t h = 0U; h < 2U; ++h) {
      if (d.create_query_pool(dev, &qpci, nullptr, &capture_query_pools_[h]) != VK_SUCCESS) {
        abort_capture_locked();
        return MF_BACKEND_OUT_OF_MEMORY;
      }
    }
    capture_query_capacity_ = qcount;
  }

  if (!is_transfer_only_ && !device_.uses_push_descriptor()) {
    VkDescriptorPoolSize psz{};
    psz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    psz.descriptorCount = kGraphFallbackMaxSets * kMaxSsboBindings;
    VkDescriptorPoolCreateInfo dp_info{};
    dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_info.maxSets = kGraphFallbackMaxSets;
    dp_info.poolSizeCount = 1U;
    dp_info.pPoolSizes = &psz;
    if (d.create_descriptor_pool(dev, &dp_info, nullptr, &capture_fallback_pool_) != VK_SUCCESS) {
      abort_capture_locked();
      return MF_BACKEND_INTERNAL_ERROR;
    }
  }

  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin.flags = with_pingpong_ts ? 0U : VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
  if (d.begin_command_buffer(capture_cmd_, &begin) != VK_SUCCESS) {
    abort_capture_locked();
    return MF_BACKEND_INTERNAL_ERROR;
  }
  if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
    if (d.begin_command_buffer(capture_pingpong_cmd_, &begin) != VK_SUCCESS) {
      abort_capture_locked();
      return MF_BACKEND_INTERNAL_ERROR;
    }
    d.cmd_reset_query_pool(capture_cmd_, capture_query_pools_[0], 0U, capture_query_capacity_);
    d.cmd_reset_query_pool(capture_pingpong_cmd_, capture_query_pools_[1], 0U,
                           capture_query_capacity_);
  }

  capture_scope_ids_.clear();
  capture_open_scope_idx_ = -1;
  capture_last_pipeline_ = VK_NULL_HANDLE;
  capture_last_ssbo_layout_ = VK_NULL_HANDLE;
  capture_last_ssbo_valid_mask_ = 0U;
  capture_push_cache_.reset();
  capture_dispatch_count_ = 0U;
  capture_has_pending_transfer_ = false;
  capture_any_transfer_ = false;
  capture_hazard_.reset();
  capturing_ = true;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::end_capture(std::unique_ptr<UniGraph>& out_graph) noexcept {
  out_graph.reset();
  std::lock_guard lock(mutex_);
  if (!capturing_) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  if (capture_open_scope_idx_ >= 0 && !capture_scope_ids_.empty()) {
    capture_scope_ids_.pop_back();
    capture_open_scope_idx_ = -1;
  }
  const auto& d = device_.ddisp();
  if (capture_dispatch_count_ > 0U) {
    if (is_transfer_only_ || capture_has_pending_transfer_) {
      emit_intra_batch_barrier_locked(capture_cmd_, true);
      if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
        emit_intra_batch_barrier_locked(capture_pingpong_cmd_, true);
      }
    } else {
      // Pure-compute trailing edge: avoid source-side COPY_BIT wait while keeping dstStage
      // covering both COMPUTE and COPY so a subsequent coalesced transfer graph stays SyncVal-clean.
      static constexpr VkMemoryBarrier2 kGraphComputeEndBarrier{
          VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
          nullptr,
          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
          VK_ACCESS_2_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT,
          VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
              VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT};
      static constexpr VkDependencyInfo kGraphComputeEndDep{
          VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0U, 1U, &kGraphComputeEndBarrier, 0U,
          nullptr, 0U, nullptr};
      d.cmd_pipeline_barrier2(capture_cmd_, &kGraphComputeEndDep);
      if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
        d.cmd_pipeline_barrier2(capture_pingpong_cmd_, &kGraphComputeEndDep);
      }
    }
  }
  if (d.end_command_buffer(capture_cmd_) != VK_SUCCESS) {
    abort_capture_locked();
    return MF_BACKEND_INTERNAL_ERROR;
  }
  if (capture_pingpong_cmd_ != VK_NULL_HANDLE &&
      d.end_command_buffer(capture_pingpong_cmd_) != VK_SUCCESS) {
    abort_capture_locked();
    return MF_BACKEND_INTERNAL_ERROR;
  }

  try {
    auto g = std::make_unique<UniGraph>();
    g->device = &device_;
    g->command_pool = capture_pool_;
    g->cmd = capture_cmd_;
    g->pingpong_cmd = capture_pingpong_cmd_;
    g->query_pools = capture_query_pools_;
    g->query_capacity = capture_query_capacity_;
    g->scope_ids = std::move(capture_scope_ids_);
    g->fallback_pool = capture_fallback_pool_;
    g->dispatch_count = capture_dispatch_count_;
    g->queue_family_index = queue_family_index_;
    g->has_transfer = capture_any_transfer_;
    out_graph = std::move(g);
  } catch (...) {
    abort_capture_locked();
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  capture_pool_ = VK_NULL_HANDLE;
  capture_cmd_ = VK_NULL_HANDLE;
  capture_pingpong_cmd_ = VK_NULL_HANDLE;
  capture_query_pools_ = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  capture_query_capacity_ = 0U;
  capture_scope_ids_.clear();
  capture_open_scope_idx_ = -1;
  capture_fallback_pool_ = VK_NULL_HANDLE;
  capture_last_pipeline_ = VK_NULL_HANDLE;
  capture_last_ssbo_layout_ = VK_NULL_HANDLE;
  capture_last_ssbo_valid_mask_ = 0U;
  capture_push_cache_.reset();
  capture_dispatch_count_ = 0U;
  capture_has_pending_transfer_ = false;
  capture_any_transfer_ = false;
  capture_hazard_.reset();
  capturing_ = false;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::replay_graph(const UniGraph& graph,
                                            std::uint64_t* out_timeline) noexcept {
  std::lock_guard lock(mutex_);
  if (capturing_ || graph.cmd == VK_NULL_HANDLE || graph.device != &device_ ||
      graph.queue_family_index != queue_family_index_) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  // Flush any prior open regular batch before appending coalesced graph replays.
  if (slots_[active_slot_].recording) {
    const auto fl_st = flush_locked(false);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }

  VkCommandBuffer chosen_cmd = graph.cmd;
  if (graph.pingpong_cmd != VK_NULL_HANDLE) {
    const std::uint32_t h = graph.next_half;
    // Never enqueue the same ping-pong half twice in one unsubmitted batch.
    if (pending_graph_count_ > 0U && graph.half_submitted[h] &&
        graph.half_timeline[h] == pending_graph_timeline_) {
      const auto fl_st = flush_pending_graphs_locked(false);
      if (fl_st != MF_BACKEND_SUCCESS) {
        return fl_st;
      }
    }
    // Under 2-deep ZOS overlap, half h finished on step t-2; wait only if still in flight.
    if (graph.half_submitted[h] && graph.half_timeline[h] > retired_timeline_) {
      update_completed_from_host_fence_locked();
      if (graph.half_timeline[h] > completed_timeline_) {
        const auto wst = wait_timeline_locked(graph.half_timeline[h], kDefaultTimeoutNs);
        if (wst != MF_BACKEND_SUCCESS) {
          return wst;
        }
      }
      const auto rst = ensure_retired_locked(graph.half_timeline[h], kDefaultTimeoutNs);
      if (rst != MF_BACKEND_SUCCESS) {
        return rst;
      }
    }
    chosen_cmd = (h == 0U) ? graph.cmd : graph.pingpong_cmd;
    if (pending_graph_count_ == 0U) {
      pending_graph_timeline_ = next_timeline_++;
    }
    graph.half_timeline[h] = pending_graph_timeline_;
    graph.half_submitted[h] = true;
    graph.half_read[h] = false;
    graph.next_half = h ^ 1U;
  } else if (pending_graph_count_ == 0U) {
    pending_graph_timeline_ = next_timeline_++;
  }

  pending_graphs_[pending_graph_count_++] = chosen_cmd;
  pending_graph_dispatches_ += graph.dispatch_count;
  pending_graph_has_transfer_ = pending_graph_has_transfer_ || graph.has_transfer;
  untracked_use_timeline_ = std::max(untracked_use_timeline_, pending_graph_timeline_);
  // Fold graph.cmd (not chosen_cmd) so ping-pong halves share the same wait profile.
  wait_tracker_.record_graph(reinterpret_cast<std::uintptr_t>(graph.cmd), graph.dispatch_count);
  last_recorded_timeline_ = pending_graph_timeline_;
  if (out_timeline != nullptr) {
    *out_timeline = pending_graph_timeline_;
  }

  if (pending_graph_count_ >= kMaxCoalescedGraphs) {
    return flush_pending_graphs_locked(false);
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::set_timestamps(bool enable, std::uint32_t max_scopes) noexcept {
  std::lock_guard lock(mutex_);
  if (capturing_) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto& info = device_.info();
  const std::uint32_t valid_bits =
      is_transfer_only_ ? info.transfer_timestamp_valid_bits : info.compute_timestamp_valid_bits;
  if (enable && (info.timestamp_period <= 0.0F || valid_bits == 0U)) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (slots_[active_slot_].recording) {
    const auto fl_st = flush_locked(false);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }
  timestamps_enabled_ = enable;
  if (enable) {
    const std::uint32_t clamped = std::clamp(max_scopes == 0U ? 64U : max_scopes, 1U, 1024U);
    timestamp_max_scopes_ = clamped;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::begin_scope(std::uint32_t scope_id) noexcept {
  std::lock_guard lock(mutex_);
  if (!timestamps_enabled_) {
    return MF_BACKEND_SUCCESS;
  }
  const auto& d = device_.ddisp();
  if (capturing_) {
    if (capture_query_pools_[0] == VK_NULL_HANDLE || capture_open_scope_idx_ >= 0 ||
        capture_scope_ids_.size() * 2U + 2U > capture_query_capacity_) {
      return MF_BACKEND_SUCCESS;
    }
    const std::uint32_t idx = static_cast<std::uint32_t>(capture_scope_ids_.size());
    capture_scope_ids_.push_back(scope_id);
    capture_open_scope_idx_ = static_cast<std::int32_t>(idx);
    d.cmd_write_timestamp2(capture_cmd_, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                           capture_query_pools_[0], idx * 2U);
    if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
      d.cmd_write_timestamp2(capture_pingpong_cmd_, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                             capture_query_pools_[1], idx * 2U);
    }
    return MF_BACKEND_SUCCESS;
  }

  if (pending_graph_count_ > 0U) {
    const auto fl_st = flush_pending_graphs_locked(false);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }
  const auto rec_st = ensure_recording_locked();
  if (rec_st != MF_BACKEND_SUCCESS) {
    return rec_st;
  }
  auto& slot = slots_[active_slot_];
  if (slot.query_pool == VK_NULL_HANDLE || slot.open_scope_idx >= 0 ||
      slot.scope_ids.size() * 2U + 2U > slot.query_capacity) {
    return MF_BACKEND_SUCCESS;
  }
  const std::uint32_t idx = static_cast<std::uint32_t>(slot.scope_ids.size());
  slot.scope_ids.push_back(scope_id);
  slot.open_scope_idx = static_cast<std::int32_t>(idx);
  slot.timestamps_harvested = false;
  d.cmd_write_timestamp2(slot.cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, slot.query_pool, idx * 2U);
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::end_scope(std::uint32_t scope_id) noexcept {
  std::lock_guard lock(mutex_);
  if (!timestamps_enabled_) {
    return MF_BACKEND_SUCCESS;
  }
  const auto& d = device_.ddisp();
  if (capturing_) {
    if (capture_open_scope_idx_ < 0 || capture_query_pools_[0] == VK_NULL_HANDLE) {
      return MF_BACKEND_SUCCESS;
    }
    const std::uint32_t idx = static_cast<std::uint32_t>(capture_open_scope_idx_);
    if (idx < capture_scope_ids_.size() && capture_scope_ids_[idx] != scope_id) {
      return MF_BACKEND_INVALID_ARGUMENT;
    }
    d.cmd_write_timestamp2(capture_cmd_, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                           capture_query_pools_[0], idx * 2U + 1U);
    if (capture_pingpong_cmd_ != VK_NULL_HANDLE) {
      d.cmd_write_timestamp2(capture_pingpong_cmd_, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,
                             capture_query_pools_[1], idx * 2U + 1U);
    }
    capture_open_scope_idx_ = -1;
    return MF_BACKEND_SUCCESS;
  }

  auto& slot = slots_[active_slot_];
  if (!slot.recording || slot.open_scope_idx < 0 || slot.query_pool == VK_NULL_HANDLE) {
    return MF_BACKEND_SUCCESS;
  }
  const std::uint32_t idx = static_cast<std::uint32_t>(slot.open_scope_idx);
  if (idx < slot.scope_ids.size() && slot.scope_ids[idx] != scope_id) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  d.cmd_write_timestamp2(slot.cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, slot.query_pool,
                         idx * 2U + 1U);
  slot.open_scope_idx = -1;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::read_timestamps(mf_backend_timestamp_record_v1* out_records,
                                               std::uint32_t capacity,
                                               std::uint32_t* out_count) noexcept {
  if (out_count == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_count = 0U;
  std::lock_guard lock(mutex_);
  update_completed_from_host_fence_locked();
  if (completed_timeline_ < submitted_timeline_ && timeline_sem_ != VK_NULL_HANDLE) {
    std::uint64_t val = 0U;
    if (device_.ddisp().get_semaphore_counter_value(device_.handle(), timeline_sem_, &val) ==
        VK_SUCCESS) {
      note_retired_timeline_locked(val);
    }
  }
  for (auto& slot : slots_) {
    if (!slot.recording && !slot.timestamps_harvested && slot.pending_timeline > 0U &&
        slot.pending_timeline <= completed_timeline_) {
      harvest_slot_timestamps_locked(slot);
    }
  }
  const std::uint32_t avail = static_cast<std::uint32_t>(completed_timestamps_.size());
  const std::uint32_t emit = (out_records != nullptr) ? std::min(avail, capacity) : 0U;
  for (std::uint32_t i = 0U; i < emit; ++i) {
    out_records[i] = completed_timestamps_.front();
    completed_timestamps_.pop_front();
  }
  *out_count = emit;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::flush() noexcept {
  std::lock_guard lock(mutex_);
  if (capturing_) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return flush_locked(true);
}

mf_backend_status_v1 UniQueue::flush_for_gpu_overlap() noexcept {
  std::lock_guard lock(mutex_);
  if (capturing_) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  return flush_locked(false);
}

mf_backend_status_v1 UniQueue::poll_timeline(std::uint64_t target_timeline,
                                             std::uint32_t* out_complete) noexcept {
  if (out_complete == nullptr) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  std::lock_guard lock(mutex_);
  auto maybe_reset_wait_tracker = [&]() noexcept {
    if (target_timeline != 0U && completed_timeline_ >= submitted_timeline_ &&
        !slots_[active_slot_].recording && pending_graph_count_ == 0U) {
      wait_tracker_.reset_pending();
    }
  };
  if (target_timeline == 0U || target_timeline <= completed_timeline_) {
    maybe_reset_wait_tracker();
    *out_complete = 1U;
    return MF_BACKEND_SUCCESS;
  }
  if ((slots_[active_slot_].recording && target_timeline >= slots_[active_slot_].pending_timeline) ||
      (pending_graph_count_ > 0U && target_timeline >= pending_graph_timeline_)) {
    const auto fl_st = flush_locked(true);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }

  if (fence_mapped_ != nullptr && target_timeline <= fence_submitted_timeline_) {
    update_completed_from_host_fence_locked();
    if (completed_timeline_ >= target_timeline) {
      maybe_reset_wait_tracker();
      *out_complete = 1U;
      return MF_BACKEND_SUCCESS;
    }
    *out_complete = 0U;
    return MF_BACKEND_SUCCESS;
  }

  std::uint64_t observed = 0U;
  const VkResult res =
      device_.ddisp().get_semaphore_counter_value(device_.handle(), timeline_sem_, &observed);
  if (res != VK_SUCCESS) {
    return res == VK_ERROR_DEVICE_LOST ? MF_BACKEND_DEVICE_LOST : MF_BACKEND_INTERNAL_ERROR;
  }
  note_retired_timeline_locked(observed);
  const bool done = (completed_timeline_ >= target_timeline);
  if (done) {
    maybe_reset_wait_tracker();
  }
  *out_complete = done ? 1U : 0U;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniQueue::wait_timeline_locked(std::uint64_t target_timeline,
                                                    std::uint64_t timeout_ns) noexcept {
  if (target_timeline == 0U) {
    return MF_BACKEND_SUCCESS;
  }
  if ((slots_[active_slot_].recording && target_timeline >= slots_[active_slot_].pending_timeline) ||
      (pending_graph_count_ > 0U && target_timeline >= pending_graph_timeline_)) {
    const auto fl_st = flush_locked(true);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }
  if (target_timeline > submitted_timeline_) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  const std::uint64_t batch_key = wait_tracker_.consume_batch_key();

  const bool can_use_host_fence =
      (fence_mapped_ != nullptr && target_timeline <= fence_submitted_timeline_);
  if (can_use_host_fence) {
    update_completed_from_host_fence_locked();
  }
  if (target_timeline <= completed_timeline_) {
    return MF_BACKEND_SUCCESS;
  }

  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  const std::uint64_t eff_timeout = timeout_ns > 0U ? timeout_ns : kDefaultTimeoutNs;
  const std::uint32_t cur_spin_us = spin_us_.load(std::memory_order_relaxed);
  const bool use_adaptive = adaptive_wait_ && can_use_host_fence && cur_spin_us > 0U &&
                            cur_spin_us < 1500U && eff_timeout >= 1000000ULL && batch_key != 0ULL;

  // Per-batch-shape EWMA lookup (e.g. Layer 0 ~0.35ms, Layers 1..27 ~1.6ms, lm_head ~6.3ms,
  // fused_adamw ~6ms vs step_add ~0.3ms, logits D2H ~0.1ms, UniGraph ~50ms) so heterogenous
  // sync points with matching dispatch counts never clobber each other!
  WaitProfile* prof = use_adaptive ? &wait_tracker_.lookup_or_insert(batch_key) : nullptr;

  auto update_wait_ema = [&](std::uint64_t dt_ns, bool overslept, bool after_presleep_wait) {
    if (prof != nullptr) {
      WaitProfileTracker::record_sample(*prof, dt_ns, overslept, after_presleep_wait);
    }
  };

  // For proven ultra-fast (<140 us) steady shapes (e.g. single-op pingpong), skip pre/post
  // HPET CLOCK_MONOTONIC (~1.48 us/call) on 15/16 waits while sampling every 16th wait (or
  // immediately if the pause-bounded fast spin expires) to keep ema_ns calibrated.
  const bool fast_unsampled =
      (prof != nullptr && prof->streak >= 4U && prof->ema_ns < 140000ULL &&
       static_cast<std::uint64_t>(cur_spin_us) * 1000ULL >= 150000ULL &&
       ((prof->last_use & 15U) != 0U));
  std::chrono::steady_clock::time_point wait_t0{};
  bool have_wait_t0 = false;
  if (!fast_unsampled && (use_adaptive || cur_spin_us > 0U)) {
    // CLOCK_MONOTONIC falls back to ~1.4 us HPET on hosts with cross-core TSC skew,
    // so read it once and reuse as spin_start whenever presleep is skipped.
    wait_t0 = std::chrono::steady_clock::now();
    have_wait_t0 = true;
  }

  bool did_presleep = false;
  if (cur_spin_us > 0U && can_use_host_fence) {
    bool skip_spin = false;
    std::uint64_t spin_ns =
        std::min<std::uint64_t>(static_cast<std::uint64_t>(cur_spin_us) * 1000ULL, eff_timeout);
    if (fast_unsampled) {
      for (std::uint32_t fast_iter = 0U; fast_iter < 4096U; ++fast_iter) {
        update_completed_from_host_fence_locked();
        if (completed_timeline_ >= target_timeline) {
          device_.completed_work_items.store(
              device_.committed_work_items.load(std::memory_order_relaxed),
              std::memory_order_relaxed);
          return MF_BACKEND_SUCCESS;
        }
        cpu_relax();
      }
      wait_t0 = std::chrono::steady_clock::now();
      have_wait_t0 = true;
    } else if (prof != nullptr && prof->streak >= 2U && prof->ema_ns >= 180000ULL &&
               prof->ema_ns < 500000ULL) {
      // Bridge the [200 us, 500 us) dead zone where default 200 us spin misses completion
      // right before the presleep threshold and pays ~100 us DRM syncobj IRQ wake latency.
      const std::uint64_t bridge_spin_ns =
          std::min<std::uint64_t>(prof->ema_ns + 150000ULL, 650000ULL);
      spin_ns = std::min<std::uint64_t>(std::max<std::uint64_t>(spin_ns, bridge_spin_ns),
                                        eff_timeout);
    } else if (prof != nullptr && prof->streak >= 3U) {
      const bool is_steady_graph = ((batch_key & 2ULL) != 0ULL);
      const std::uint64_t presleep_max_ns = is_steady_graph ? 100000000ULL : 16000000ULL;
      if (prof->ema_ns >= 500000ULL && prof->ema_ns <= presleep_max_ns) {
        // Adaptive sleep-then-spin for steady 0.5-16 ms GPU batches (NVMe-Paged layers ~1.6 ms,
        // lm_head ~6.3 ms, CE ~10.5 ms) AND steady 10-100 ms UniGraph decode batches: yield CPU
        // during bulk GPU compute (preserving APU STAPM power for iGPU), then wake early and
        // zero-syscall poll fence_mapped_ (eliminating DRM IRQ / futex / C-state exit latency).
        const std::uint64_t lead_ns =
            !is_steady_graph
                ? std::clamp<std::uint64_t>(prof->ema_ns >> 4U, 200000ULL, 500000ULL)
                : std::clamp<std::uint64_t>(prof->ema_ns >> 5U, 400000ULL, 1200000ULL);
        const std::uint64_t sleep_ns =
            std::min<std::uint64_t>(prof->ema_ns - lead_ns, eff_timeout >> 1U);
        if (sleep_ns >= 150000ULL) {
#if defined(__linux__)
          struct timespec req {};
          req.tv_sec = static_cast<time_t>(sleep_ns / 1000000000ULL);
          req.tv_nsec = static_cast<long>(sleep_ns % 1000000000ULL);
          (void)::clock_nanosleep(CLOCK_MONOTONIC, 0, &req, nullptr);
#else
          std::this_thread::sleep_for(std::chrono::nanoseconds(sleep_ns));
#endif
          did_presleep = true;
          // Scale jitter spin margin above lead_ns so burst jitter on steady 0.5-16 ms batches
          // (e.g. 1.5->2.2 ms layers, 6.3->7.5 ms lm_head, 10->11 ms CE) avoids vkWaitSemaphores
          // latency without adding spin on steady hits or spinning forever on long (>16 ms) batches.
          const std::uint64_t min_spin_ns =
              !is_steady_graph
                  ? (lead_ns +
                     std::clamp<std::uint64_t>(prof->ema_ns >> 1U, 700000ULL, 1500000ULL))
                  : (lead_ns << 1U);
          spin_ns = std::min<std::uint64_t>(std::max<std::uint64_t>(spin_ns, min_spin_ns),
                                            eff_timeout);
        }
      } else if (prof->ema_ns > presleep_max_ns) {
        // Long variable GPU batch (e.g. >16 ms prefill chunk or >100 ms graph): skip early spin
        // and sleep directly in vkWaitSemaphores so zero APU power is wasted.
        skip_spin = true;
      }
    }
    if (!skip_spin) {
      const auto spin_start = did_presleep ? std::chrono::steady_clock::now() : wait_t0;
      const auto spin_deadline = spin_start + std::chrono::nanoseconds(spin_ns);
      const std::uint32_t clock_check_mask = (spin_ns >= 100000ULL) ? 1023U : 255U;
      std::uint32_t iter = 0U;
      for (;;) {
        update_completed_from_host_fence_locked();
        if (completed_timeline_ >= target_timeline) {
          if (prof != nullptr && have_wait_t0) {
            const auto done_t = std::chrono::steady_clock::now();
            const std::uint64_t dt_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(done_t - wait_t0).count());
            update_wait_ema(dt_ns, did_presleep && iter == 0U, false);
          }
          device_.completed_work_items.store(
              device_.committed_work_items.load(std::memory_order_relaxed),
              std::memory_order_relaxed);
          return MF_BACKEND_SUCCESS;
        }
        if ((++iter & clock_check_mask) == 0U && std::chrono::steady_clock::now() >= spin_deadline) {
          break;
        }
        cpu_relax();
      }
    }
  } else if (cur_spin_us > 0U && fence_mapped_ == nullptr) {
    const std::uint64_t spin_ns =
        std::min<std::uint64_t>(static_cast<std::uint64_t>(cur_spin_us) * 1000ULL, eff_timeout);
    const auto spin_deadline = wait_t0 + std::chrono::nanoseconds(spin_ns);
    std::uint32_t iter = 0U;
    for (;;) {
      std::uint64_t observed = 0U;
      const VkResult res = d.get_semaphore_counter_value(dev, timeline_sem_, &observed);
      if (res != VK_SUCCESS) {
        return res == VK_ERROR_DEVICE_LOST ? MF_BACKEND_DEVICE_LOST : MF_BACKEND_INTERNAL_ERROR;
      }
      note_retired_timeline_locked(observed);
      if (completed_timeline_ >= target_timeline) {
        device_.completed_work_items.store(
            device_.committed_work_items.load(std::memory_order_relaxed),
            std::memory_order_relaxed);
        return MF_BACKEND_SUCCESS;
      }
      if ((++iter & 31U) == 0U && std::chrono::steady_clock::now() >= spin_deadline) {
        break;
      }
      cpu_relax();
    }
  }

  VkSemaphoreWaitInfo wait_info{};
  wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
  wait_info.semaphoreCount = 1U;
  wait_info.pSemaphores = &timeline_sem_;
  wait_info.pValues = &target_timeline;

  const VkResult res = d.wait_semaphores(dev, &wait_info, eff_timeout);
  if (res == VK_SUCCESS) {
    if (prof != nullptr) {
      const auto done_t = std::chrono::steady_clock::now();
      const std::uint64_t dt_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(done_t - wait_t0).count());
      update_wait_ema(dt_ns, false, did_presleep);
    }
    note_retired_timeline_locked(target_timeline);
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

mf_backend_status_v1 UniQueue::ensure_retired(std::uint64_t target_timeline,
                                              std::uint64_t timeout_ns) noexcept {
  std::lock_guard lock(mutex_);
  return ensure_retired_locked(target_timeline, timeout_ns);
}

mf_backend_status_v1 UniQueue::synchronize(std::uint64_t timeout_ns) noexcept {
  std::lock_guard lock(mutex_);
  if (capturing_) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const auto fl_st = flush_locked(true);
  if (fl_st != MF_BACKEND_SUCCESS) {
    return fl_st;
  }
  if (submitted_timeline_ <= completed_timeline_) {
    return MF_BACKEND_SUCCESS;
  }
  const auto st = wait_timeline_locked(submitted_timeline_, timeout_ns);
  const std::uint32_t pace_us = inter_batch_pace_us_.load(std::memory_order_relaxed);
  if (st == MF_BACKEND_SUCCESS && pace_us > 0U) {
    std::this_thread::sleep_for(std::chrono::microseconds(pace_us));
  }
  return st;
}

mf_backend_status_v1 UniQueue::wait_idle_for_destroy(std::uint64_t timeout_ns) noexcept {
  std::lock_guard lock(mutex_);
  if (capturing_) {
    abort_capture_locked();
  }
  const auto fl_st = flush_locked(true);
  if (fl_st != MF_BACKEND_SUCCESS) {
    return fl_st;
  }
  return ensure_retired_locked(submitted_timeline_, timeout_ns);
}

mf_backend_status_v1 UniQueue::wait_buffer_idle_for_free(VkBuffer buffer,
                                                         std::uint64_t timeout_ns) noexcept {
  std::lock_guard lock(mutex_);
  if (capturing_) {
    abort_capture_locked();
    const auto fl_st = flush_locked(true);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
    return ensure_retired_locked(submitted_timeline_, timeout_ns);
  }
  if (pending_graph_count_ > 0U) {
    const auto fl_st = flush_pending_graphs_locked(true);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
  }
  std::uint64_t need_tl =
      (untracked_use_timeline_ > retired_timeline_) ? untracked_use_timeline_ : 0U;
  bool need_flush_active = false;
  for (const auto& slot : slots_) {
    if (slot.recording) {
      if (slot.may_use_buffer(buffer)) {
        need_flush_active = true;
        need_tl = std::max(need_tl, slot.pending_timeline);
      }
    } else if (slot.pending_timeline > retired_timeline_) {
      if (slot.may_use_buffer(buffer)) {
        need_tl = std::max(need_tl, slot.pending_timeline);
      }
    }
  }
  if (need_flush_active) {
    const auto fl_st = flush_locked(true);
    if (fl_st != MF_BACKEND_SUCCESS) {
      return fl_st;
    }
    need_tl = std::max(need_tl, submitted_timeline_);
  }
  if (need_tl <= retired_timeline_) {
    return MF_BACKEND_SUCCESS;
  }
  return ensure_retired_locked(need_tl, timeout_ns);
}

} // namespace metaflux::platform::vulkan_uni
