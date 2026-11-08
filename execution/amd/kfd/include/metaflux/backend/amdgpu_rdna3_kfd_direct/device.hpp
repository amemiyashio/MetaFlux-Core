#ifndef METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_DEVICE_HPP
#define METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_DEVICE_HPP

#include "metaflux/backend/amdgpu_rdna3_kfd_direct/types.hpp"

#include <memory>
#include <string>
#include <vector>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {

class KfdDevice final {
public:
  KfdDevice();
  ~KfdDevice();

  KfdDevice(KfdDevice&& other) noexcept;
  KfdDevice& operator=(KfdDevice&& other) noexcept;
  KfdDevice(const KfdDevice&) = delete;
  KfdDevice& operator=(const KfdDevice&) = delete;

  [[nodiscard]] AmdgpuStatus initialize(std::uint32_t target_gpu_id = 0);
  void shutdown() noexcept;

  [[nodiscard]] bool is_valid() const noexcept;
  [[nodiscard]] int kfd_fd() const noexcept;
  [[nodiscard]] int dri_fd() const noexcept;
  [[nodiscard]] const GpuDeviceInfo& info() const noexcept;
  [[nodiscard]] std::uint64_t agent_handle() const noexcept;

  [[nodiscard]] static std::vector<GpuDeviceInfo> enumerate_devices();


private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace metaflux::backend::amdgpu_rdna3_kfd_direct

#endif // METAFLUX_BACKEND_AMDGPU_RDNA3_KFD_DIRECT_DEVICE_HPP
