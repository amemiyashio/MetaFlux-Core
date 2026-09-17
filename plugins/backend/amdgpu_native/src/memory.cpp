#include "metaflux/backend/amdgpu_native/memory.hpp"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <mutex>
#include <utility>

namespace metaflux::backend::amdgpu_native {

KfdBuffer::KfdBuffer(std::uint64_t handle_id, std::uint64_t gpu_va, void* cpu_ptr,
                     std::size_t size, std::uint32_t flags, int kfd_fd, std::uint32_t gpu_id)
    : handle_id_(handle_id),
      gpu_va_(gpu_va),
      cpu_ptr_(cpu_ptr),
      size_(size),
      flags_(flags),
      kfd_fd_(kfd_fd),
      gpu_id_(gpu_id) {}

KfdBuffer::~KfdBuffer() {
  if (handle_id_ != 0) {
    if (kfd_fd_ >= 0) {
      if (cpu_ptr_ != nullptr && cpu_ptr_ != MAP_FAILED) {
        ::munmap(cpu_ptr_, size_);
        cpu_ptr_ = nullptr;
      }

      struct kfd_ioctl_unmap_memory_from_gpu_args unmap_args {};
      unmap_args.handle = handle_id_;
      unmap_args.device_ids_array_ptr = reinterpret_cast<std::uint64_t>(&gpu_id_);
      unmap_args.n_devices = 1;
      ::ioctl(kfd_fd_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap_args);

      struct kfd_ioctl_free_memory_of_gpu_args free_args {};
      free_args.handle = handle_id_;
      ::ioctl(kfd_fd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args);
    } else if (cpu_ptr_ != nullptr) {
      hsa_memory_free(cpu_ptr_);
      cpu_ptr_ = nullptr;
    }
    handle_id_ = 0;
  }
}

KfdBuffer::KfdBuffer(KfdBuffer&& other) noexcept
    : handle_id_(other.handle_id_),
      gpu_va_(other.gpu_va_),
      cpu_ptr_(other.cpu_ptr_),
      size_(other.size_),
      flags_(other.flags_),
      kfd_fd_(other.kfd_fd_),
      gpu_id_(other.gpu_id_) {
  other.handle_id_ = 0;
  other.cpu_ptr_ = nullptr;
}

KfdBuffer& KfdBuffer::operator=(KfdBuffer&& other) noexcept {
  if (this != &other) {
    if (handle_id_ != 0) {
      if (kfd_fd_ >= 0) {
        if (cpu_ptr_ != nullptr && cpu_ptr_ != MAP_FAILED) {
          ::munmap(cpu_ptr_, size_);
        }
        struct kfd_ioctl_unmap_memory_from_gpu_args unmap_args {};
        unmap_args.handle = handle_id_;
        unmap_args.device_ids_array_ptr = reinterpret_cast<std::uint64_t>(&gpu_id_);
        unmap_args.n_devices = 1;
        ::ioctl(kfd_fd_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &unmap_args);

        struct kfd_ioctl_free_memory_of_gpu_args free_args {};
        free_args.handle = handle_id_;
        ::ioctl(kfd_fd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &free_args);
      } else if (cpu_ptr_ != nullptr) {
        hsa_memory_free(cpu_ptr_);
      }
    }

    handle_id_ = other.handle_id_;
    gpu_va_ = other.gpu_va_;
    cpu_ptr_ = other.cpu_ptr_;
    size_ = other.size_;
    flags_ = other.flags_;
    kfd_fd_ = other.kfd_fd_;
    gpu_id_ = other.gpu_id_;

    other.handle_id_ = 0;
    other.cpu_ptr_ = nullptr;
  }
  return *this;
}

struct KfdMemoryPool::Impl {
  hsa_agent_t gpu_agent{0};
  hsa_region_t host_region{0};
  hsa_region_t gpu_region{0};
  hsa_region_t kernarg_region{0};
  std::uint32_t gpu_id = 0;
  std::mutex mutex;
};

KfdMemoryPool::KfdMemoryPool() : impl_(std::make_unique<Impl>()) {}

KfdMemoryPool::~KfdMemoryPool() = default;

KfdMemoryPool::KfdMemoryPool(KfdMemoryPool&& other) noexcept = default;
KfdMemoryPool& KfdMemoryPool::operator=(KfdMemoryPool&& other) noexcept = default;

AmdgpuStatus KfdMemoryPool::initialize(KfdDevice& device) {
  if (!device.is_valid()) {
    return AmdgpuStatus::ErrorInvalidArg;
  }
  impl_->gpu_agent = hsa_agent_t{device.agent_handle()};
  impl_->gpu_id = device.info().gpu_id;

  // Discover host (fine-grained), gpu (coarse-grained), and kernarg memory regions
  hsa_agent_iterate_regions(impl_->gpu_agent, [](hsa_region_t region, void* data) -> hsa_status_t {
    auto* self = static_cast<KfdMemoryPool::Impl*>(data);
    hsa_region_segment_t segment;
    hsa_region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment);
    bool alloc_allowed = false;
    hsa_region_get_info(region, HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_allowed);
    uint32_t flags = 0;
    hsa_region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags);

    if (alloc_allowed && segment == HSA_REGION_SEGMENT_GLOBAL) {
      if ((flags & HSA_REGION_GLOBAL_FLAG_KERNARG) && self->kernarg_region.handle == 0) {
        self->kernarg_region = region;
      }
      if (flags & HSA_REGION_GLOBAL_FLAG_FINE_GRAINED) {
        if (self->host_region.handle == 0) {
          self->host_region = region;
        }
      }
      if (flags & HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED) {
        if (self->gpu_region.handle == 0) {
          self->gpu_region = region;
        }
      }
    }
    return HSA_STATUS_SUCCESS;
  }, impl_.get());

  if (impl_->gpu_region.handle == 0) {
    impl_->gpu_region = impl_->host_region;
  }
  if (impl_->host_region.handle == 0) {
    impl_->host_region = impl_->gpu_region;
  }

  if (impl_->host_region.handle == 0 && impl_->gpu_region.handle == 0) {
    return AmdgpuStatus::ErrorAllocMemory;
  }

  return AmdgpuStatus::Success;
}

void KfdMemoryPool::shutdown() noexcept {
  if (impl_) {
    impl_->gpu_agent = {0};
    impl_->host_region = {0};
    impl_->gpu_region = {0};
    impl_->kernarg_region = {0};
    impl_->gpu_id = 0;
  }
}

std::shared_ptr<KfdBuffer> KfdMemoryPool::allocate_buffer(
    std::size_t size, std::uint32_t flags, bool map_cpu) {
  if (size == 0 || (impl_->host_region.handle == 0 && impl_->gpu_region.handle == 0)) {
    return nullptr;
  }

  hsa_region_t target_region = map_cpu ? impl_->host_region : impl_->gpu_region;
  if (target_region.handle == 0) {
    target_region = impl_->host_region;
  }

  void* ptr = nullptr;
  hsa_status_t status = hsa_memory_allocate(target_region, size, &ptr);
  if (status != HSA_STATUS_SUCCESS || ptr == nullptr) {
    return nullptr;
  }

  auto gpu_va = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr));
  // kfd_fd = -1 signifies HSA-managed allocation
  return std::make_shared<KfdBuffer>(
      1, gpu_va, ptr, size, flags, -1, impl_->gpu_id);
}

std::shared_ptr<KfdBuffer> KfdMemoryPool::allocate_shared_host(std::size_t size) {
  return allocate_buffer(size, 0, true);
}

std::shared_ptr<KfdBuffer> KfdMemoryPool::allocate_gpu_local(std::size_t size) {
  return allocate_buffer(size, 0, false);
}

std::shared_ptr<KfdBuffer> KfdMemoryPool::allocate_executable(std::size_t size) {
  return allocate_buffer(size, 0, true);
}

std::shared_ptr<KfdBuffer> KfdMemoryPool::allocate_kernarg(std::size_t size) {
  if (size == 0) return nullptr;
  hsa_region_t target_region = impl_->kernarg_region.handle != 0 ? impl_->kernarg_region : impl_->host_region;
  if (target_region.handle == 0) return nullptr;

  void* ptr = nullptr;
  hsa_status_t status = hsa_memory_allocate(target_region, size, &ptr);
  if (status != HSA_STATUS_SUCCESS || ptr == nullptr) {
    return nullptr;
  }

  auto gpu_va = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr));
  return std::make_shared<KfdBuffer>(1, gpu_va, ptr, size, 0, -1, impl_->gpu_id);
}

} // namespace metaflux::backend::amdgpu_native
