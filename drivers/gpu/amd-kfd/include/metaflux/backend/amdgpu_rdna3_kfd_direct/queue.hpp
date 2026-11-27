#ifndef METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_QUEUE_HPP
#define METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_QUEUE_HPP

#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {

class KfdQueue final {
public:
  KfdQueue();
  ~KfdQueue();

  KfdQueue(KfdQueue&& other) noexcept;
  KfdQueue& operator=(KfdQueue&& other) noexcept;
  KfdQueue(const KfdQueue&) = delete;
  KfdQueue& operator=(const KfdQueue&) = delete;

  [[nodiscard]] AmdgpuStatus initialize(
      KfdDevice& device, KfdMemoryPool& pool, std::uint32_t ring_packet_count = 1024);
  void shutdown() noexcept;

  [[nodiscard]] bool is_valid() const noexcept;
  [[nodiscard]] std::uint32_t queue_id() const noexcept;
  [[nodiscard]] std::uint64_t read_dispatch_id() const noexcept;
  [[nodiscard]] std::uint64_t write_dispatch_id() const noexcept;
  [[nodiscard]] std::uint16_t packet_header(std::uint32_t slot = 0) const noexcept;


  // Zero-syscall hot-path dispatch via direct MMIO doorbell write
  [[nodiscard]] std::uint64_t submit_barrier(
      KfdFence* completion_fence = nullptr,
      const KfdFence* const* dep_fences = nullptr,
      std::size_t num_dep_fences = 0,
      AqlCoherenceScope coherence = AqlCoherenceScope::System,
      bool ring_doorbell = true);

  [[nodiscard]] std::uint64_t submit_kernel(
      std::uint64_t kernel_object,
      std::uint64_t kernarg_address,
      std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t grid_z,
      std::uint16_t block_x, std::uint16_t block_y, std::uint16_t block_z,
      KfdFence* completion_fence = nullptr,
      std::uint32_t group_segment_size = 0,
      AqlCoherenceScope coherence = AqlCoherenceScope::System,
      bool ring_doorbell = true,
      bool barrier = true);

  [[nodiscard]] std::uint64_t submit_kernel(
      const class KfdKernel& kernel,
      std::uint64_t kernarg_address,
      std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t grid_z,
      std::uint16_t block_x, std::uint16_t block_y, std::uint16_t block_z,
      KfdFence* completion_fence = nullptr,
      AqlCoherenceScope coherence = AqlCoherenceScope::System,
      bool ring_doorbell = true,
      bool barrier = true);

  void flush_doorbell() noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace metaflux::backend::amdgpu_rdna3_kfd_direct

#endif // METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_QUEUE_HPP
