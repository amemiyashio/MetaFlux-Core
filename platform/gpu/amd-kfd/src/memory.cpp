#include "hsa_api.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace metaflux::backend::amdgpu_rdna3_kfd_direct {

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
    } else if (kfd_fd_ == -1 && cpu_ptr_ != nullptr) {
      if (const auto& hsa = hsa_dispatch(); hsa.memory_free != nullptr) {
        hsa.memory_free(cpu_ptr_);
      }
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
      } else if (kfd_fd_ == -1 && cpu_ptr_ != nullptr) {
        if (const auto& hsa = hsa_dispatch(); hsa.memory_free != nullptr) {
          hsa.memory_free(cpu_ptr_);
        }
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
  ~Impl() {
    const auto& hsa = hsa_dispatch();
    for (void* p : oversized_kernargs) {
      if (p != nullptr && hsa.memory_free != nullptr) {
        hsa.memory_free(p);
      }
    }
    oversized_kernargs.clear();
    if (kernarg_ring_base != nullptr && hsa.memory_free != nullptr) {
      hsa.memory_free(kernarg_ring_base);
    }
  }
  static constexpr std::size_t KERNARG_RING_SIZE = 4 * 1024 * 1024; // 4 MB ring buffer
  hsa_agent_t gpu_agent{0};
  hsa_region_t host_region{0};
  hsa_region_t host_coarse_region{0};
  hsa_region_t sys_coarse_region{0};
  hsa_region_t gpu_region{0};
  hsa_region_t kernarg_region{0};
  std::uint32_t gpu_id = 0;
  void* kernarg_ring_base = nullptr;
  std::uint64_t kernarg_ring_gpu_va = 0;
  std::atomic<std::size_t> kernarg_ring_head{0};
  std::vector<void*> oversized_kernargs;
  std::mutex mutex;
};

namespace {
struct CpuAgentFindCtx {
  hsa_agent_t cpu_agent{0};
};

hsa_status_t find_cpu_agent_cb(hsa_agent_t agent, void* data) {
  auto* ctx = static_cast<CpuAgentFindCtx*>(data);
  if (ctx->cpu_agent.handle != 0) return HSA_STATUS_SUCCESS;
  hsa_device_type_t dev_type{};
  if (hsa_dispatch().agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &dev_type) ==
          HSA_STATUS_SUCCESS &&
      dev_type == HSA_DEVICE_TYPE_CPU) {
    ctx->cpu_agent = agent;
  }
  return HSA_STATUS_SUCCESS;
}

struct SysCoarseFindCtx {
  hsa_agent_t gpu_agent{0};
  hsa_region_t sys_coarse{0};
};

hsa_status_t find_sys_coarse_cb(hsa_region_t region, void* data) {
  auto* ctx = static_cast<SysCoarseFindCtx*>(data);
  if (ctx->sys_coarse.handle != 0) return HSA_STATUS_SUCCESS;
  const auto& hsa = hsa_dispatch();
  hsa_region_segment_t seg{};
  uint32_t flags = 0;
  bool alloc_allowed = false;
  if (hsa.region_get_info(region, HSA_REGION_INFO_SEGMENT, &seg) != HSA_STATUS_SUCCESS ||
      seg != HSA_REGION_SEGMENT_GLOBAL) {
    return HSA_STATUS_SUCCESS;
  }
  if (hsa.region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS ||
      !(flags & HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED)) {
    return HSA_STATUS_SUCCESS;
  }
  if (hsa.region_get_info(region, HSA_REGION_INFO_RUNTIME_ALLOC_ALLOWED, &alloc_allowed) !=
          HSA_STATUS_SUCCESS ||
      !alloc_allowed) {
    return HSA_STATUS_SUCCESS;
  }
  if (hsa.amd_agent_memory_pool_get_info == nullptr) {
    return HSA_STATUS_SUCCESS;
  }
  hsa_amd_memory_pool_t pool = {region.handle};
  hsa_amd_memory_pool_access_t access = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
  if (hsa.amd_agent_memory_pool_get_info(ctx->gpu_agent, pool,
                                         HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access) ==
          HSA_STATUS_SUCCESS &&
      access != HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) {
    ctx->sys_coarse = region;
  }
  return HSA_STATUS_SUCCESS;
}
} // namespace

KfdMemoryPool::KfdMemoryPool() : impl_(std::make_unique<Impl>()) {}

KfdMemoryPool::~KfdMemoryPool() = default;

KfdMemoryPool::KfdMemoryPool(KfdMemoryPool&& other) noexcept = default;
KfdMemoryPool& KfdMemoryPool::operator=(KfdMemoryPool&& other) noexcept = default;

AmdgpuStatus KfdMemoryPool::initialize(KfdDevice& device) {
  if (!device.is_valid() || !ensure_hsa_loaded()) {
    return AmdgpuStatus::ErrorInvalidArg;
  }
  const auto& hsa = hsa_dispatch();
  impl_->gpu_agent = hsa_agent_t{device.agent_handle()};
  impl_->gpu_id = device.info().gpu_id;

  // Discover host (fine-grained), gpu (coarse-grained), and kernarg memory regions
  mf_kfd_regions regions{};
  if (mf_kfd_find_regions(&native_hsa_core_api(), impl_->gpu_agent, &regions) !=
      HSA_STATUS_SUCCESS) {
    return AmdgpuStatus::ErrorAllocMemory;
  }
  impl_->host_region = regions.fine;
  impl_->gpu_region = regions.coarse;
  impl_->kernarg_region = regions.kernarg;
  impl_->host_coarse_region = {0};
  impl_->sys_coarse_region = {0};

  // Probe host-accessible COARSE_GRAINED pools so large shared host buffers can use
  // GPU L2 caching (synchronized at System-scope AQL boundaries) with portable fallback.
  const char* region_env = std::getenv("MF_METAFLUX_MEM_REGION");
  const bool force_fine = (region_env != nullptr && std::strcmp(region_env, "fine") == 0);
  if (!force_fine) {
    CpuAgentFindCtx cpu_ctx{};
    (void)hsa.iterate_agents(find_cpu_agent_cb, &cpu_ctx);
    if (cpu_ctx.cpu_agent.handle != 0) {
      if (regions.coarse.handle != 0 && hsa.amd_agent_memory_pool_get_info != nullptr) {
        hsa_amd_memory_pool_t gpool = {regions.coarse.handle};
        hsa_amd_memory_pool_access_t access = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
        if (hsa.amd_agent_memory_pool_get_info(
                cpu_ctx.cpu_agent, gpool, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access) ==
                HSA_STATUS_SUCCESS &&
            access != HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) {
          impl_->host_coarse_region = regions.coarse;
        }
      }
      SysCoarseFindCtx sys_ctx{impl_->gpu_agent, {0}};
      (void)hsa.agent_iterate_regions(cpu_ctx.cpu_agent, find_sys_coarse_cb, &sys_ctx);
      impl_->sys_coarse_region = sys_ctx.sys_coarse;
    }
  }

  if (impl_->gpu_region.handle == 0) {
    impl_->gpu_region = impl_->host_region;
  }
  if (impl_->host_region.handle == 0) {
    impl_->host_region = impl_->gpu_region;
  }

  if (impl_->host_region.handle == 0 && impl_->gpu_region.handle == 0) {
    return AmdgpuStatus::ErrorAllocMemory;
  }

  // Pre-allocate persistent 1MB host-coherent kernarg ring buffer
  hsa_region_t k_region = impl_->kernarg_region.handle != 0 ? impl_->kernarg_region : impl_->host_region;
  if (k_region.handle != 0) {
    void* ring_ptr = nullptr;
    if (mf_kfd_allocate(&native_hsa_core_api(), k_region, Impl::KERNARG_RING_SIZE, 0, &ring_ptr) ==
            HSA_STATUS_SUCCESS &&
        ring_ptr) {
      impl_->kernarg_ring_base = ring_ptr;
      impl_->kernarg_ring_gpu_va = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ring_ptr));
      impl_->kernarg_ring_head.store(0, std::memory_order_relaxed);
    }
  }

  return AmdgpuStatus::Success;
}

void KfdMemoryPool::shutdown() noexcept {
  if (impl_) {
    const auto& hsa = hsa_dispatch();
    {
      std::lock_guard<std::mutex> lock(impl_->mutex);
      for (void* p : impl_->oversized_kernargs) {
        if (p != nullptr && hsa.memory_free != nullptr) {
          hsa.memory_free(p);
        }
      }
      impl_->oversized_kernargs.clear();
    }
    if (impl_->kernarg_ring_base != nullptr) {
      if (hsa.memory_free != nullptr) {
        hsa.memory_free(impl_->kernarg_ring_base);
      }
      impl_->kernarg_ring_base = nullptr;
      impl_->kernarg_ring_gpu_va = 0;
    }
    impl_->gpu_agent = {0};
    impl_->host_region = {0};
    impl_->host_coarse_region = {0};
    impl_->sys_coarse_region = {0};
    impl_->gpu_region = {0};
    impl_->kernarg_region = {0};
    impl_->gpu_id = 0;
  }
}

std::shared_ptr<KfdBuffer> KfdMemoryPool::allocate_buffer(
    std::size_t size, std::uint32_t flags, bool map_cpu) {
  if (size == 0 || !hsa_dispatch().loaded ||
      (impl_->host_region.handle == 0 && impl_->gpu_region.handle == 0)) {
    return nullptr;
  }
  const auto& hsa = hsa_dispatch();

  hsa_region_t target_region = map_cpu ? impl_->host_region : impl_->gpu_region;
  if (map_cpu && size >= 4096) {
    if (impl_->host_coarse_region.handle != 0) {
      target_region = impl_->host_coarse_region;
    } else if (impl_->sys_coarse_region.handle != 0) {
      target_region = impl_->sys_coarse_region;
    }
  }
  if (target_region.handle == 0) {
    target_region = impl_->host_region;
  }
  uint32_t region_flags = 0;
  if (hsa.region_get_info(target_region, HSA_REGION_INFO_GLOBAL_FLAGS, &region_flags) !=
          HSA_STATUS_SUCCESS ||
      (!map_cpu && !(region_flags & HSA_REGION_GLOBAL_FLAG_COARSE_GRAINED))) {
    return nullptr;  // A requested coarse placement must never fall back.
  }

  void* ptr = nullptr;
  hsa_status_t status = mf_kfd_allocate(&native_hsa_core_api(), target_region, size, 0, &ptr);
  if (map_cpu && (status != HSA_STATUS_SUCCESS || ptr == nullptr)) {
    if (impl_->sys_coarse_region.handle != 0 && impl_->sys_coarse_region.handle != target_region.handle) {
      target_region = impl_->sys_coarse_region;
      status = mf_kfd_allocate(&native_hsa_core_api(), target_region, size, 0, &ptr);
    }
    if ((status != HSA_STATUS_SUCCESS || ptr == nullptr) &&
        impl_->host_region.handle != 0 && impl_->host_region.handle != target_region.handle) {
      target_region = impl_->host_region;
      status = mf_kfd_allocate(&native_hsa_core_api(), target_region, size, 0, &ptr);
    }
    if (status == HSA_STATUS_SUCCESS && ptr != nullptr) {
      (void)hsa.region_get_info(target_region, HSA_REGION_INFO_GLOBAL_FLAGS, &region_flags);
    }
  }
  if (status != HSA_STATUS_SUCCESS || ptr == nullptr) {
    return nullptr;
  }
#ifdef MADV_HUGEPAGE
  if (map_cpu && size >= (2U * 1024U * 1024U)) {
    (void)::madvise(ptr, size, MADV_HUGEPAGE);
  }
#endif

  auto gpu_va = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr));
  // kfd_fd = -1 signifies HSA-managed allocation
  return std::make_shared<KfdBuffer>(
      1, gpu_va, ptr, size, flags | region_flags, -1, impl_->gpu_id);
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

KernargAllocation KfdMemoryPool::allocate_kernarg_raw(std::size_t size) noexcept {
  if (size == 0 || !impl_) return {};

  constexpr std::size_t ALIGNMENT = 64;
  const std::size_t aligned_size = (size + (ALIGNMENT - 1)) & ~(ALIGNMENT - 1);

  if (impl_->kernarg_ring_base != nullptr && aligned_size <= Impl::KERNARG_RING_SIZE) {
    // Lock-free CAS wrap guarantees [offset, offset + aligned_size) stays strictly in-bounds
    // under arbitrary multi-threaded contention.
    std::size_t cur = impl_->kernarg_ring_head.load(std::memory_order_relaxed);
    std::size_t offset = 0;
    std::size_t next = 0;
    do {
      if (cur + aligned_size > Impl::KERNARG_RING_SIZE) {
        offset = 0;
        next = aligned_size;
      } else {
        offset = cur;
        next = cur + aligned_size;
      }
    } while (!impl_->kernarg_ring_head.compare_exchange_weak(
        cur, next, std::memory_order_acq_rel, std::memory_order_relaxed));

    void* cpu_ptr = static_cast<char*>(impl_->kernarg_ring_base) + offset;
    std::uint64_t gpu_va = impl_->kernarg_ring_gpu_va + offset;
    return {cpu_ptr, gpu_va, size};
  }

  // Fallback for oversized kernargs (> 4 MB), tracked for cleanup on pool shutdown.
  hsa_region_t target_region = impl_->kernarg_region.handle != 0 ? impl_->kernarg_region : impl_->host_region;
  if (target_region.handle == 0) return {};

  void* ptr = nullptr;
  hsa_status_t status = mf_kfd_allocate(&native_hsa_core_api(), target_region, size, 0, &ptr);
  if (status != HSA_STATUS_SUCCESS || ptr == nullptr) {
    return {};
  }
  {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->oversized_kernargs.push_back(ptr);
  }

  auto gpu_va = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr));
  return {ptr, gpu_va, size};
}

std::shared_ptr<KfdBuffer> KfdMemoryPool::allocate_kernarg(std::size_t size) {
  if (size == 0) return nullptr;

  constexpr std::size_t ALIGNMENT = 64;
  const std::size_t aligned_size = (size + (ALIGNMENT - 1)) & ~(ALIGNMENT - 1);

  if (impl_->kernarg_ring_base != nullptr && aligned_size <= Impl::KERNARG_RING_SIZE) {
    auto raw = allocate_kernarg_raw(size);
    if (!raw.is_valid()) return nullptr;
    // kfd_fd = -2 signifies pool-owned ring slice (zero free overhead)
    return std::make_shared<KfdBuffer>(1, raw.gpu_va, raw.cpu_ptr, size, 0, -2, impl_->gpu_id);
  }

  // Fallback for oversized kernargs (> 1 MB)
  hsa_region_t target_region = impl_->kernarg_region.handle != 0 ? impl_->kernarg_region : impl_->host_region;
  if (target_region.handle == 0 || !hsa_dispatch().loaded) return nullptr;

  void* ptr = nullptr;
  hsa_status_t status = mf_kfd_allocate(&native_hsa_core_api(), target_region, size, 0, &ptr);
  if (status != HSA_STATUS_SUCCESS || ptr == nullptr) {
    return nullptr;
  }

  auto gpu_va = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr));
  return std::make_shared<KfdBuffer>(1, gpu_va, ptr, size, 0, -1, impl_->gpu_id);
}

bool KfdMemoryPool::copy_memory(void* dst, const void* src, std::size_t size) noexcept {
  if (size == 0U) {
    return true;
  }
  if (dst == nullptr || src == nullptr || !ensure_hsa_loaded() ||
      hsa_dispatch().memory_copy == nullptr) {
    return false;
  }
  return hsa_dispatch().memory_copy(dst, src, size) == HSA_STATUS_SUCCESS;
}

} // namespace metaflux::backend::amdgpu_rdna3_kfd_direct
