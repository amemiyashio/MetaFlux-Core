#include "metaflux/backend/amdgpu_rdna3_kfd_direct/queue.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"

#include <hsa/hsa.h>
#include <hsa/amd_hsa_queue.h>
#include <hsa/amd_hsa_signal.h>

#include <cstring>
#include <utility>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {

struct KfdQueue::Impl {
  hsa_queue_t* hsa_queue = nullptr;
  AmdQueueHw* queue_hw = nullptr;
  AqlKernelDispatchPacket* ring_packets = nullptr;
  std::uint32_t ring_packet_count = 1024;
  std::uint32_t queue_id = 0;

  ~Impl() {
    cleanup();
  }

  void cleanup() {
    if (hsa_queue) {
      hsa_queue_destroy(hsa_queue);
      hsa_queue = nullptr;
      queue_hw = nullptr;
      ring_packets = nullptr;
      queue_id = 0;
    }
  }
};

KfdQueue::KfdQueue() : impl_(std::make_unique<Impl>()) {}

KfdQueue::~KfdQueue() = default;

KfdQueue::KfdQueue(KfdQueue&& other) noexcept = default;
KfdQueue& KfdQueue::operator=(KfdQueue&& other) noexcept = default;

bool KfdQueue::is_valid() const noexcept {
  return impl_ && impl_->hsa_queue != nullptr;
}

std::uint32_t KfdQueue::queue_id() const noexcept {
  return impl_ ? impl_->queue_id : 0;
}

std::uint64_t KfdQueue::read_dispatch_id() const noexcept {
  if (!impl_ || !impl_->queue_hw) return 0;
  return impl_->queue_hw->read_dispatch_id;
}

std::uint64_t KfdQueue::write_dispatch_id() const noexcept {
  if (!impl_ || !impl_->queue_hw) return 0;
  return impl_->queue_hw->write_dispatch_id;
}

std::uint16_t KfdQueue::packet_header(std::uint32_t slot) const noexcept {
  if (!impl_ || !impl_->ring_packets || slot >= impl_->ring_packet_count) return 0;
  return __atomic_load_n(&impl_->ring_packets[slot].header, __ATOMIC_ACQUIRE);
}

AmdgpuStatus KfdQueue::initialize(
    KfdDevice& device, KfdMemoryPool& pool, std::uint32_t ring_packet_count) {
  (void)pool;
  shutdown();

  if (!device.is_valid()) {
    return AmdgpuStatus::ErrorInvalidArg;
  }

  hsa_agent_t gpu_agent{device.agent_handle()};
  std::uint32_t q_size = (ring_packet_count > 0) ? ring_packet_count : 1024;

  hsa_queue_t* queue = nullptr;
  hsa_status_t s = hsa_queue_create(
      gpu_agent, q_size, HSA_QUEUE_TYPE_MULTI, nullptr, nullptr, UINT32_MAX, UINT32_MAX, &queue);

  if (s != HSA_STATUS_SUCCESS || queue == nullptr) {
    return AmdgpuStatus::ErrorCreateQueue;
  }

  impl_->hsa_queue = queue;
  impl_->queue_id = static_cast<std::uint32_t>(queue->id);
  impl_->ring_packet_count = queue->size;
  impl_->ring_packets = static_cast<AqlKernelDispatchPacket*>(queue->base_address);
  impl_->queue_hw = reinterpret_cast<AmdQueueHw*>(queue);

  return AmdgpuStatus::Success;
}

void KfdQueue::shutdown() noexcept {
  if (impl_) {
    impl_->cleanup();
  }
}

std::uint64_t KfdQueue::submit_barrier(
    KfdFence* completion_fence,
    const KfdFence* const* dep_fences,
    std::size_t num_dep_fences,
    AqlCoherenceScope coherence,
    bool ring_doorbell) {
  if (!is_valid()) return 0;

  // Atomic CAS backpressure loop: atomically reserve slot in queue ring buffer
  std::uint64_t current_write = __atomic_load_n(&impl_->queue_hw->write_dispatch_id, __ATOMIC_ACQUIRE);
  std::uint32_t spins = 0;
  std::uint64_t index = 0;
  while (true) {
    std::uint64_t read_id = __atomic_load_n(&impl_->queue_hw->read_dispatch_id, __ATOMIC_ACQUIRE);
    if (current_write - read_id >= impl_->ring_packet_count) {
      if (++spins > 50000000) {
        return 0; // Queue stalled
      }
      __builtin_ia32_pause();
      current_write = __atomic_load_n(&impl_->queue_hw->write_dispatch_id, __ATOMIC_ACQUIRE);
      continue;
    }
    if (__atomic_compare_exchange_n(&impl_->queue_hw->write_dispatch_id,
                                    &current_write,
                                    current_write + 1U,
                                    false,
                                    __ATOMIC_RELEASE,
                                    __ATOMIC_ACQUIRE)) {
      index = current_write;
      break;
    }
  }

  auto slot = static_cast<std::uint32_t>(index % impl_->ring_packet_count);

  const std::uint16_t acquire = (coherence == AqlCoherenceScope::Agent)
                                    ? AQL_HEADER_SCACQUIRE_AGENT
                                    : AQL_HEADER_SCACQUIRE_SYSTEM;
  const std::uint16_t release = (coherence == AqlCoherenceScope::Agent)
                                    ? AQL_HEADER_SCRELEASE_AGENT
                                    : AQL_HEADER_SCRELEASE_SYSTEM;

  const std::uint16_t header = (AQL_PACKET_TYPE_BARRIER_AND & AQL_HEADER_TYPE_MASK) |
                               AQL_HEADER_BARRIER_BIT | acquire | release;

  // In-place packet write directly into ring buffer without stack copy or memcpy
  auto* dest = reinterpret_cast<AqlBarrierPacket*>(&impl_->ring_packets[slot]);
  // Invalidate header first so hardware CP ignores partially written packet
  __atomic_store_n(&dest->header, AQL_PACKET_TYPE_INVALID, __ATOMIC_RELEASE);

  dest->reserved0 = 0;
  dest->reserved1 = 0;
  for (std::size_t i = 0; i < 5; ++i) {
    if (i < num_dep_fences && dep_fences != nullptr && dep_fences[i] != nullptr) {
      dest->dep_signal[i] = dep_fences[i]->signal_handle();
    } else {
      dest->dep_signal[i] = 0;
    }
  }
  dest->reserved2 = 0;
  dest->completion_signal = completion_fence ? completion_fence->signal_handle() : 0;

  __atomic_store_n(&dest->header, header, __ATOMIC_RELEASE);

  if (completion_fence) {
    completion_fence->mark_dispatch_time();
  }

  if (ring_doorbell) {
    // Zero-syscall hot-path: direct 64-bit MMIO doorbell write
    hsa_signal_store_screlease(impl_->hsa_queue->doorbell_signal, static_cast<std::int64_t>(index));
  }

  return index + 1;
}

std::uint64_t KfdQueue::submit_kernel(
    std::uint64_t kernel_object,
    std::uint64_t kernarg_address,
    std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t grid_z,
    std::uint16_t block_x, std::uint16_t block_y, std::uint16_t block_z,
    KfdFence* completion_fence,
    std::uint32_t group_segment_size,
    AqlCoherenceScope coherence,
    bool ring_doorbell) {
  if (!is_valid() || kernel_object == 0) return 0;

  // Atomic CAS backpressure loop: atomically reserve slot in queue ring buffer
  std::uint64_t current_write = __atomic_load_n(&impl_->queue_hw->write_dispatch_id, __ATOMIC_ACQUIRE);
  std::uint32_t spins = 0;
  std::uint64_t index = 0;
  while (true) {
    std::uint64_t read_id = __atomic_load_n(&impl_->queue_hw->read_dispatch_id, __ATOMIC_ACQUIRE);
    if (current_write - read_id >= impl_->ring_packet_count) {
      if (++spins > 50000000) {
        return 0; // Queue stalled
      }
      __builtin_ia32_pause();
      current_write = __atomic_load_n(&impl_->queue_hw->write_dispatch_id, __ATOMIC_ACQUIRE);
      continue;
    }
    if (__atomic_compare_exchange_n(&impl_->queue_hw->write_dispatch_id,
                                    &current_write,
                                    current_write + 1U,
                                    false,
                                    __ATOMIC_RELEASE,
                                    __ATOMIC_ACQUIRE)) {
      index = current_write;
      break;
    }
  }

  auto slot = static_cast<std::uint32_t>(index % impl_->ring_packet_count);

  const std::uint16_t acquire = (coherence == AqlCoherenceScope::Agent)
                                    ? AQL_HEADER_SCACQUIRE_AGENT
                                    : AQL_HEADER_SCACQUIRE_SYSTEM;
  const std::uint16_t release = (coherence == AqlCoherenceScope::Agent)
                                    ? AQL_HEADER_SCRELEASE_AGENT
                                    : AQL_HEADER_SCRELEASE_SYSTEM;

  const std::uint16_t header = (AQL_PACKET_TYPE_KERNEL_DISPATCH & AQL_HEADER_TYPE_MASK) |
                               AQL_HEADER_BARRIER_BIT | acquire | release;

  std::uint16_t dimensions = 1;
  if (grid_z > 1) dimensions = 3;
  else if (grid_y > 1) dimensions = 2;

  // In-place zero-copy packet setup directly into mapped AQL ring buffer
  auto* dest = &impl_->ring_packets[slot];
  // Invalidate header first so hardware CP ignores partially written packet
  __atomic_store_n(&dest->header, AQL_PACKET_TYPE_INVALID, __ATOMIC_RELEASE);
  dest->setup = dimensions;
  dest->workgroup_size_x = block_x;
  dest->workgroup_size_y = block_y;
  dest->workgroup_size_z = block_z;
  dest->reserved0 = 0;
  dest->grid_size_x = grid_x;
  dest->grid_size_y = grid_y;
  dest->grid_size_z = grid_z;
  dest->private_segment_size = 0;
  dest->group_segment_size = group_segment_size;
  dest->kernel_object = kernel_object;
  dest->kernarg_address = kernarg_address;
  dest->reserved2 = 0;
  dest->completion_signal = completion_fence ? completion_fence->signal_handle() : 0;

  __atomic_store_n(&dest->header, header, __ATOMIC_RELEASE);

  if (completion_fence) {
    completion_fence->mark_dispatch_time();
  }

  if (ring_doorbell) {
    // Zero-syscall hot-path: direct 64-bit MMIO doorbell write
    hsa_signal_store_screlease(impl_->hsa_queue->doorbell_signal, static_cast<std::int64_t>(index));
  }

  return index + 1;
}

std::uint64_t KfdQueue::submit_kernel(
    const KfdKernel& kernel,
    std::uint64_t kernarg_address,
    std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t grid_z,
    std::uint16_t block_x, std::uint16_t block_y, std::uint16_t block_z,
    KfdFence* completion_fence,
    AqlCoherenceScope coherence,
    bool ring_doorbell) {
  if (!kernel.is_valid()) return 0;
  return submit_kernel(
      kernel.kernel_object(),
      kernarg_address,
      grid_x, grid_y, grid_z,
      block_x, block_y, block_z,
      completion_fence,
      kernel.group_segment_size(),
      coherence,
      ring_doorbell);
}

void KfdQueue::flush_doorbell() noexcept {
  if (!is_valid() || !impl_->queue_hw || !impl_->hsa_queue) return;
  std::uint64_t current_index = impl_->queue_hw->write_dispatch_id;
  if (current_index > 0) {
    hsa_signal_store_screlease(
        impl_->hsa_queue->doorbell_signal, static_cast<std::int64_t>(current_index - 1));
  }
}

} // namespace metaflux::backend::amdgpu_rdna3_kfd_direct
