#ifndef METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_KERNEL_HPP
#define METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_KERNEL_HPP

#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {

class KfdKernel final {
public:
  KfdKernel();
  ~KfdKernel();

  KfdKernel(KfdKernel&& other) noexcept;
  KfdKernel& operator=(KfdKernel&& other) noexcept;
  KfdKernel(const KfdKernel&) = delete;
  KfdKernel& operator=(const KfdKernel&) = delete;

  [[nodiscard]] AmdgpuStatus load_from_memory(
      KfdDevice& device, const void* code_object_data, std::size_t size, std::string_view symbol_name);

  [[nodiscard]] AmdgpuStatus load_from_file(
      KfdDevice& device, const std::string& file_path, std::string_view symbol_name);

  void unload() noexcept;

  [[nodiscard]] bool is_valid() const noexcept;
  [[nodiscard]] std::uint64_t kernel_object() const noexcept;
  [[nodiscard]] std::uint32_t group_segment_size() const noexcept;
  [[nodiscard]] std::uint32_t private_segment_size() const noexcept;
  [[nodiscard]] std::uint32_t kernarg_segment_size() const noexcept;
  [[nodiscard]] const std::string& symbol_name() const noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace metaflux::backend::amdgpu_rdna3_kfd_direct

#endif // METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_KERNEL_HPP
