#ifndef METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_MEMORY_HPP
#define METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_MEMORY_HPP

#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {

class KfdBuffer final {
public:
  KfdBuffer(std::uint64_t handle_id, std::uint64_t gpu_va, void* cpu_ptr,
            std::size_t size, std::uint32_t flags, int kfd_fd, std::uint32_t gpu_id);
  ~KfdBuffer();

  KfdBuffer(KfdBuffer&& other) noexcept;
  KfdBuffer& operator=(KfdBuffer&& other) noexcept;
  KfdBuffer(const KfdBuffer&) = delete;
  KfdBuffer& operator=(const KfdBuffer&) = delete;

  [[nodiscard]] std::uint64_t gpu_va() const noexcept { return gpu_va_; }
  [[nodiscard]] void* cpu_ptr() const noexcept { return cpu_ptr_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] std::uint64_t handle_id() const noexcept { return handle_id_; }
  [[nodiscard]] std::uint32_t flags() const noexcept { return flags_; }
  [[nodiscard]] bool is_valid() const noexcept { return handle_id_ != 0; }

private:
  std::uint64_t handle_id_ = 0;
  std::uint64_t gpu_va_ = 0;
  void* cpu_ptr_ = nullptr;
  std::size_t size_ = 0;
  std::uint32_t flags_ = 0;
  int kfd_fd_ = -1;
  std::uint32_t gpu_id_ = 0;
};

struct KernargAllocation final {
  void* cpu_ptr = nullptr;
  std::uint64_t gpu_va = 0;
  std::size_t size = 0;

  [[nodiscard]] constexpr bool is_valid() const noexcept {
    return cpu_ptr != nullptr && gpu_va != 0;
  }
};

class KfdMemoryPool final {
public:
  KfdMemoryPool();
  ~KfdMemoryPool();

  KfdMemoryPool(KfdMemoryPool&& other) noexcept;
  KfdMemoryPool& operator=(KfdMemoryPool&& other) noexcept;
  KfdMemoryPool(const KfdMemoryPool&) = delete;
  KfdMemoryPool& operator=(const KfdMemoryPool&) = delete;

  [[nodiscard]] AmdgpuStatus initialize(KfdDevice& device);
  void shutdown() noexcept;

  [[nodiscard]] std::shared_ptr<KfdBuffer> allocate_buffer(
      std::size_t size, std::uint32_t flags, bool map_cpu = true);

  [[nodiscard]] std::shared_ptr<KfdBuffer> allocate_shared_host(std::size_t size);
  [[nodiscard]] std::shared_ptr<KfdBuffer> allocate_gpu_local(std::size_t size);
  [[nodiscard]] std::shared_ptr<KfdBuffer> allocate_executable(std::size_t size);
  [[nodiscard]] std::shared_ptr<KfdBuffer> allocate_kernarg(std::size_t size);
  [[nodiscard]] KernargAllocation allocate_kernarg_raw(std::size_t size) noexcept;
  [[nodiscard]] static bool copy_memory(void* dst, const void* src, std::size_t size) noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace metaflux::backend::amdgpu_rdna3_kfd_direct

#endif // METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_MEMORY_HPP
