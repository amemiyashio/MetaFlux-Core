#include "hsa_api.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"

#include <hsa/hsa.h>

#include <fcntl.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {

struct KfdDevice::Impl {
  int kfd_fd = -1;
  int dri_fd = -1;
  GpuDeviceInfo info;
  bool vm_acquired = false;
  bool hsa_initialized = false;
  hsa_agent_t gpu_agent{0};

  ~Impl() {
    shutdown();
  }

  void shutdown() noexcept {
    if (dri_fd >= 0) {
      ::close(dri_fd);
      dri_fd = -1;
    }
    if (kfd_fd >= 0) {
      ::close(kfd_fd);
      kfd_fd = -1;
    }
    if (hsa_initialized) {
      if (const auto& hsa = hsa_dispatch(); hsa.shut_down != nullptr) {
        hsa.shut_down();
      }
      hsa_initialized = false;
    }
    gpu_agent = {0};
    vm_acquired = false;
  }
};

KfdDevice::KfdDevice() : impl_(std::make_unique<Impl>()) {}

KfdDevice::~KfdDevice() = default;

KfdDevice::KfdDevice(KfdDevice&& other) noexcept = default;
KfdDevice& KfdDevice::operator=(KfdDevice&& other) noexcept = default;

bool KfdDevice::is_valid() const noexcept {
  return impl_ && impl_->gpu_agent.handle != 0;
}

int KfdDevice::kfd_fd() const noexcept {
  return impl_ ? impl_->kfd_fd : -1;
}

int KfdDevice::dri_fd() const noexcept {
  return impl_ ? impl_->dri_fd : -1;
}

const GpuDeviceInfo& KfdDevice::info() const noexcept {
  static const GpuDeviceInfo empty_info{};
  return impl_ ? impl_->info : empty_info;
}

std::uint64_t KfdDevice::agent_handle() const noexcept {
  return impl_ ? impl_->gpu_agent.handle : 0;
}

std::vector<GpuDeviceInfo> KfdDevice::enumerate_devices() {
  std::vector<GpuDeviceInfo> devices;
  namespace fs = std::filesystem;
  const fs::path topology_path("/sys/class/kfd/kfd/topology/nodes");

  if (!fs::exists(topology_path)) {
    return devices;
  }

  for (const auto& entry : fs::directory_iterator(topology_path)) {
    if (!entry.is_directory()) continue;

    fs::path gpu_id_file = entry.path() / "gpu_id";
    fs::path props_file = entry.path() / "properties";

    if (!fs::exists(gpu_id_file) || !fs::exists(props_file)) continue;

    std::uint32_t gpu_id = 0;
    {
      std::ifstream f(gpu_id_file);
      f >> gpu_id;
    }

    if (gpu_id == 0) {
      continue;
    }

    GpuDeviceInfo dev;
    dev.gpu_id = gpu_id;
    try {
      dev.node_id = static_cast<std::uint32_t>(std::stoul(entry.path().filename().string()));
    } catch (...) {
      dev.node_id = 0;
    }

    std::ifstream props(props_file);
    std::string key;
    std::string val;
    std::uint32_t drm_render_minor = 128;

    while (props >> key >> val) {
      if (key == "simd_count") {
        dev.simd_count = static_cast<std::uint32_t>(std::stoul(val));
      } else if (key == "cu_per_simd_array") {
        dev.cu_count = static_cast<std::uint32_t>(std::stoul(val) * 2);
      } else if (key == "wave_front_size") {
        dev.wave_size = static_cast<std::uint32_t>(std::stoul(val));
      } else if (key == "vendor_id") {
        dev.vendor_id = static_cast<std::uint32_t>(std::stoul(val));
      } else if (key == "device_id") {
        dev.device_id = static_cast<std::uint32_t>(std::stoul(val));
      } else if (key == "drm_render_minor") {
        drm_render_minor = static_cast<std::uint32_t>(std::stoul(val));
      } else if (key == "gfx_target_version") {
        const auto ver = static_cast<std::uint32_t>(std::stoul(val));
        if (ver >= 10000U) {
          dev.gfx_ip = (ver / 10000U) * 100U + (ver % 100U);
        } else {
          dev.gfx_ip = ver;
        }
      } else if (key == "max_engine_clk_fcompute") {
        dev.max_engine_clk_mhz = static_cast<std::uint32_t>(std::stoul(val));
      } else if (key == "name") {
        dev.name = val;
      }
    }

    if (dev.name.empty()) {
      dev.name = "AMD Radeon GFX11 GPU (Node " + std::to_string(dev.node_id) + ")";
    }
    dev.drm_render_minor = static_cast<std::int32_t>(drm_render_minor);
    dev.render_node_path = "/dev/dri/renderD" + std::to_string(drm_render_minor);

    devices.push_back(std::move(dev));
  }

  return devices;
}

AmdgpuStatus KfdDevice::initialize(std::uint32_t target_gpu_id) {
  shutdown();

  // 1. Dynamically load and initialize HSA runtime (zero link-time libhsa-runtime64 dependency)
  if (!ensure_hsa_loaded()) {
    return AmdgpuStatus::ErrorOpenKfd;
  }
  const auto& hsa = hsa_dispatch();
  hsa_status_t hsa_status = hsa.init();
  if (hsa_status != HSA_STATUS_SUCCESS) {
    return AmdgpuStatus::ErrorOpenKfd;
  }
  impl_->hsa_initialized = true;

  // 2. Discover GPU Agent
  hsa_agent_t found_agent{0};
  (void)mf_kfd_find_gpu(&native_hsa_core_api(), &found_agent);

  if (found_agent.handle == 0) {
    shutdown();
    return AmdgpuStatus::ErrorDeviceNotFound;
  }
  impl_->gpu_agent = found_agent;

  // 3. Topology info and direct descriptor fds
  auto devices = enumerate_devices();
  if (!devices.empty()) {
    const GpuDeviceInfo* selected = nullptr;
    if (target_gpu_id != 0) {
      for (const auto& dev : devices) {
        if (dev.gpu_id == target_gpu_id) {
          selected = &dev;
          break;
        }
      }
    }
    if (!selected) {
      selected = &devices.front();
    }
    impl_->info = *selected;
  } else {
    char name[64] = {0};
    hsa.agent_get_info(impl_->gpu_agent, HSA_AGENT_INFO_NAME, name);
    impl_->info.name = name;
    impl_->info.gpu_id = 1;
    impl_->info.wave_size = 32;
    impl_->info.render_node_path = "/dev/dri/renderD128";
  }

  // Open /dev/kfd and render node for direct inspection and fd checks
  impl_->kfd_fd = ::open("/dev/kfd", O_RDWR | O_CLOEXEC);
  if (impl_->kfd_fd < 0) {
    shutdown();
    return AmdgpuStatus::ErrorOpenKfd;
  }

  impl_->dri_fd = ::open(impl_->info.render_node_path.c_str(), O_RDWR | O_CLOEXEC);
  if (impl_->dri_fd < 0) {
    // Fallback to renderD128
    impl_->dri_fd = ::open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
  }

  impl_->vm_acquired = true;
  return AmdgpuStatus::Success;
}

void KfdDevice::shutdown() noexcept {
  if (impl_) {
    impl_->shutdown();
  }
}

} // namespace metaflux::backend::amdgpu_rdna3_kfd_direct
