#include "uni_memory.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>

namespace metaflux::platform::vulkan_uni {
namespace {

constexpr VkDeviceSize kDefaultSlabBytes = static_cast<VkDeviceSize>(64ULL * 1024ULL * 1024ULL);
constexpr VkDeviceSize kDedicatedThresholdBytes =
    static_cast<VkDeviceSize>(32ULL * 1024ULL * 1024ULL);
constexpr VkDeviceSize kDefaultStagingSlotBytes = static_cast<VkDeviceSize>(4ULL * 1024ULL * 1024ULL);
constexpr VkDeviceSize kMinSubAllocAlign = 256U;

VkDeviceSize align_up_u64(VkDeviceSize val, VkDeviceSize align) noexcept {
  const VkDeviceSize mask = align - 1U;
  return (val + mask) & ~mask;
}

VkDeviceSize next_pow2(VkDeviceSize val) noexcept {
  if (val <= 1U) {
    return 1U;
  }
  VkDeviceSize p = 1U;
  while (p < val && p < (static_cast<VkDeviceSize>(1U) << 62U)) {
    p <<= 1U;
  }
  return p;
}

} // namespace

std::uint32_t UniMemoryPool::size_to_bin(VkDeviceSize sz) noexcept {
  if (sz <= 256U) {
    return 0U;
  }
  const unsigned bit_w = static_cast<unsigned>(std::bit_width(static_cast<std::uint64_t>(sz)));
  const unsigned bin = (bit_w > 9U) ? (bit_w - 9U) : 0U;
  return std::min<std::uint32_t>(bin, kNumSizeBins - 1U);
}

void UniMemoryPool::rebuild_slab_summary(MemorySlab& slab) noexcept {
  std::uint32_t mask = 0U;
  VkDeviceSize max_blk = 0U;
  for (const auto& blk : slab.free_list) {
    mask |= (UINT32_C(1) << size_to_bin(blk.size));
    if (blk.size > max_blk) {
      max_blk = blk.size;
    }
  }
  slab.bin_mask = mask;
  slab.max_free_block = max_blk;
}

UniMemoryPool::UniMemoryPool(UniDevice& device) : device_(device) {
  const auto& info = device_.info();
  const bool has_rebar = (info.rebar_mem_type != UINT32_MAX);
  preferred_tier_ = has_rebar ? MemoryTier::RebarUnified : MemoryTier::DeviceLocal;

  const char* env = std::getenv("METAFLUX_VULKAN_UNI_MEMORY_TIER");
  if (env != nullptr) {
    if (std::strcmp(env, "device_local") == 0) {
      preferred_tier_ = MemoryTier::DeviceLocal;
    } else if (std::strcmp(env, "rebar") == 0 && has_rebar) {
      preferred_tier_ = MemoryTier::RebarUnified;
    }
  }
}

UniMemoryPool::~UniMemoryPool() noexcept { destroy_all(); }

void UniMemoryPool::destroy_slab_locked(MemorySlab& slab) noexcept {
  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  if (dev == VK_NULL_HANDLE || !slab.alive) {
    slab = {};
    return;
  }
  // Imported host memory was never vkMapMemory'd — only destroy buffer + memory handle.
  if (!slab.imported_host && slab.mapped != nullptr && slab.memory != VK_NULL_HANDLE) {
    d.unmap_memory(dev, slab.memory);
  }
  if (slab.buffer != VK_NULL_HANDLE) {
    d.destroy_buffer(dev, slab.buffer, nullptr);
  }
  if (slab.memory != VK_NULL_HANDLE) {
    d.free_memory(dev, slab.memory, nullptr);
  }
  slab = {};
}

void UniMemoryPool::destroy_all() noexcept {
  std::lock_guard lock(mutex_);
  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();
  if (dev != VK_NULL_HANDLE) {
    if (staging_ring_.mapped != nullptr && staging_ring_.memory != VK_NULL_HANDLE) {
      d.unmap_memory(dev, staging_ring_.memory);
    }
    if (staging_ring_.buffer != VK_NULL_HANDLE) {
      d.destroy_buffer(dev, staging_ring_.buffer, nullptr);
    }
    if (staging_ring_.memory != VK_NULL_HANDLE) {
      d.free_memory(dev, staging_ring_.memory, nullptr);
    }
  }
  staging_ring_ = {};
  for (auto& slab : slabs_) {
    destroy_slab_locked(slab);
  }
  slabs_.clear();
}

std::uint32_t UniMemoryPool::resolve_mem_type(std::uint32_t type_bits, MemoryTier tier,
                                              VkMemoryPropertyFlags* out_flags) const noexcept {
  const auto& info = device_.info();
  const auto& props = info.memory_properties;

  auto try_idx = [&](std::uint32_t idx) -> bool {
    if (idx < props.memoryTypeCount && (type_bits & (UINT32_C(1) << idx)) != 0U) {
      if (out_flags != nullptr) {
        *out_flags = props.memoryTypes[idx].propertyFlags;
      }
      return true;
    }
    return false;
  };

  if (tier == MemoryTier::HostCached) {
    if (try_idx(info.staging_readback_mem_type)) {
      return info.staging_readback_mem_type;
    }
    const VkMemoryPropertyFlags cached_req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                             VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    for (std::uint32_t i = 0U; i < props.memoryTypeCount; ++i) {
      if ((type_bits & (UINT32_C(1) << i)) != 0U &&
          (props.memoryTypes[i].propertyFlags & cached_req) == cached_req) {
        if (out_flags != nullptr) {
          *out_flags = props.memoryTypes[i].propertyFlags;
        }
        return i;
      }
    }
    if (try_idx(info.rebar_mem_type)) {
      return info.rebar_mem_type;
    }
  }
  if (tier == MemoryTier::RebarUnified && try_idx(info.rebar_mem_type)) {
    return info.rebar_mem_type;
  }
  if (tier == MemoryTier::DeviceLocal && try_idx(info.device_local_mem_type)) {
    return info.device_local_mem_type;
  }
  const VkMemoryPropertyFlags required =
      (tier == MemoryTier::RebarUnified)
          ? (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
          : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
  for (std::uint32_t i = 0U; i < props.memoryTypeCount; ++i) {
    if ((type_bits & (UINT32_C(1) << i)) != 0U &&
        (props.memoryTypes[i].propertyFlags & required) == required) {
      if (out_flags != nullptr) {
        *out_flags = props.memoryTypes[i].propertyFlags;
      }
      return i;
    }
  }
  for (std::uint32_t i = 0U; i < props.memoryTypeCount; ++i) {
    if ((type_bits & (UINT32_C(1) << i)) != 0U &&
        (props.memoryTypes[i].propertyFlags &
         (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
      if (out_flags != nullptr) {
        *out_flags = props.memoryTypes[i].propertyFlags;
      }
      return i;
    }
  }
  return UINT32_MAX;
}

mf_backend_status_v1 UniMemoryPool::create_slab(VkDeviceSize slab_bytes, MemoryTier tier,
                                                bool dedicated, std::uint32_t* out_idx) noexcept {
  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();

  std::array<std::uint32_t, 2> queue_families{};
  VkBufferCreateInfo b_info{};
  b_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  b_info.size = slab_bytes;
  b_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  if (device_.has_dedicated_transfer_queue()) {
    queue_families[0] = device_.info().compute_family_index;
    queue_families[1] = device_.info().transfer_family_index;
    b_info.sharingMode = VK_SHARING_MODE_CONCURRENT;
    b_info.queueFamilyIndexCount = 2U;
    b_info.pQueueFamilyIndices = queue_families.data();
  } else {
    b_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  }

  VkBuffer buffer = VK_NULL_HANDLE;
  if (d.create_buffer(dev, &b_info, nullptr, &buffer) != VK_SUCCESS) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  VkMemoryRequirements req{};
  d.get_buffer_memory_requirements(dev, buffer, &req);

  VkMemoryPropertyFlags mem_flags = 0U;
  std::uint32_t mem_type = resolve_mem_type(req.memoryTypeBits, tier, &mem_flags);
  MemoryTier actual_tier = tier;
  if (mem_type == UINT32_MAX && tier == MemoryTier::RebarUnified) {
    actual_tier = MemoryTier::DeviceLocal;
    mem_type = resolve_mem_type(req.memoryTypeBits, actual_tier, &mem_flags);
  }
  if (mem_type == UINT32_MAX) {
    d.destroy_buffer(dev, buffer, nullptr);
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  VkMemoryAllocateFlagsInfo flags_info{};
  flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

  VkMemoryAllocateInfo alloc_info{};
  alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc_info.pNext = &flags_info;
  alloc_info.allocationSize = req.size;
  alloc_info.memoryTypeIndex = mem_type;

  VkDeviceMemory memory = VK_NULL_HANDLE;
  if (d.allocate_memory(dev, &alloc_info, nullptr, &memory) != VK_SUCCESS) {
    // Overflow fallback between ReBAR and HostCached/GTT heaps so large multi-GiB models
    // (e.g. 7B weights + KV cache on APUs) spill cleanly instead of failing OOM early.
    const MemoryTier fallback_tier =
        (actual_tier == MemoryTier::RebarUnified) ? MemoryTier::HostCached : MemoryTier::RebarUnified;
    VkMemoryPropertyFlags fb_flags = 0U;
    const std::uint32_t fb_type = resolve_mem_type(req.memoryTypeBits, fallback_tier, &fb_flags);
    if (fb_type != UINT32_MAX && fb_type != mem_type) {
      alloc_info.memoryTypeIndex = fb_type;
      if (d.allocate_memory(dev, &alloc_info, nullptr, &memory) == VK_SUCCESS) {
        mem_type = fb_type;
        mem_flags = fb_flags;
        actual_tier = fallback_tier;
      }
    }
    if (memory == VK_NULL_HANDLE) {
      d.destroy_buffer(dev, buffer, nullptr);
      return MF_BACKEND_OUT_OF_MEMORY;
    }
  }
  if (d.bind_buffer_memory(dev, buffer, memory, 0U) != VK_SUCCESS) {
    d.free_memory(dev, memory, nullptr);
    d.destroy_buffer(dev, buffer, nullptr);
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  VkBufferDeviceAddressInfo bda_info{};
  bda_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
  bda_info.buffer = buffer;
  const std::uint64_t base_bda = d.get_buffer_device_address(dev, &bda_info);

  std::uint8_t* mapped = nullptr;
  const bool is_host_visible = (mem_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0U;
  if (is_host_visible) {
    void* ptr = nullptr;
    if (d.map_memory(dev, memory, 0U, slab_bytes, 0U, &ptr) != VK_SUCCESS || ptr == nullptr) {
      d.free_memory(dev, memory, nullptr);
      d.destroy_buffer(dev, buffer, nullptr);
      return MF_BACKEND_OUT_OF_MEMORY;
    }
    mapped = static_cast<std::uint8_t*>(ptr);
  }

  MemorySlab slab{};
  slab.buffer = buffer;
  slab.memory = memory;
  slab.total_size = slab_bytes;
  slab.base_bda = base_bda;
  slab.mapped = mapped;
  slab.is_coherent = (mem_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;
  slab.is_host_cached = (mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0U;
  slab.tier = !is_host_visible
                  ? MemoryTier::DeviceLocal
                  : (slab.is_host_cached && (mem_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0U
                         ? MemoryTier::HostCached
                         : MemoryTier::RebarUnified);
  slab.dedicated = dedicated;
  slab.imported_host = false;
  slab.alive = true;
  slab.free_list.push_back(FreeBlock{0U, slab_bytes});
  rebuild_slab_summary(slab);

  for (std::uint32_t i = 0U; i < static_cast<std::uint32_t>(slabs_.size()); ++i) {
    if (!slabs_[i].alive) {
      slabs_[i] = std::move(slab);
      *out_idx = i;
      return MF_BACKEND_SUCCESS;
    }
  }
  *out_idx = static_cast<std::uint32_t>(slabs_.size());
  slabs_.push_back(std::move(slab));
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniMemoryPool::import_host_memory(void* host_ptr, std::uint64_t byte_count,
                                                       UniAllocation& out_alloc) noexcept {
  out_alloc = {};
  if (!device_.uses_ext_host_memory()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (host_ptr == nullptr || byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const VkDeviceSize min_align = device_.info().min_imported_host_pointer_alignment;
  const auto addr = reinterpret_cast<std::uintptr_t>(host_ptr);
  if ((addr % min_align) != 0U || (byte_count % min_align) != 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();

  VkExternalMemoryBufferCreateInfo ext_buf{};
  ext_buf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
  ext_buf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

  std::array<std::uint32_t, 2> queue_families{};
  VkBufferCreateInfo b_info{};
  b_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  b_info.pNext = &ext_buf;
  b_info.size = static_cast<VkDeviceSize>(byte_count);
  b_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  if (device_.has_dedicated_transfer_queue()) {
    queue_families[0] = device_.info().compute_family_index;
    queue_families[1] = device_.info().transfer_family_index;
    b_info.sharingMode = VK_SHARING_MODE_CONCURRENT;
    b_info.queueFamilyIndexCount = 2U;
    b_info.pQueueFamilyIndices = queue_families.data();
  } else {
    b_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  }

  VkBuffer buffer = VK_NULL_HANDLE;
  if (d.create_buffer(dev, &b_info, nullptr, &buffer) != VK_SUCCESS) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  VkMemoryRequirements req{};
  d.get_buffer_memory_requirements(dev, buffer, &req);
  if (req.size > byte_count) {
    d.destroy_buffer(dev, buffer, nullptr);
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  VkMemoryHostPointerPropertiesEXT host_props{};
  host_props.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
  if (d.get_memory_host_pointer_properties_ext(
          dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host_ptr, &host_props) !=
      VK_SUCCESS) {
    d.destroy_buffer(dev, buffer, nullptr);
    return MF_BACKEND_UNSUPPORTED;
  }

  const std::uint32_t valid_bits = req.memoryTypeBits & host_props.memoryTypeBits;
  const auto& props = device_.info().memory_properties;
  std::uint32_t mem_type = UINT32_MAX;
  VkMemoryPropertyFlags mem_flags = 0U;
  // Prefer HOST_COHERENT | HOST_CACHED among host-importable memory types.
  for (std::uint32_t i = 0U; i < props.memoryTypeCount; ++i) {
    if ((valid_bits & (UINT32_C(1) << i)) != 0U &&
        (props.memoryTypes[i].propertyFlags &
         (VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) ==
            (VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
      mem_type = i;
      mem_flags = props.memoryTypes[i].propertyFlags;
      break;
    }
  }
  if (mem_type == UINT32_MAX) {
    for (std::uint32_t i = 0U; i < props.memoryTypeCount; ++i) {
      if ((valid_bits & (UINT32_C(1) << i)) != 0U) {
        mem_type = i;
        mem_flags = props.memoryTypes[i].propertyFlags;
        break;
      }
    }
  }
  if (mem_type == UINT32_MAX) {
    d.destroy_buffer(dev, buffer, nullptr);
    return MF_BACKEND_UNSUPPORTED;
  }

  VkMemoryAllocateFlagsInfo flags_info{};
  flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

  VkImportMemoryHostPointerInfoEXT import_info{};
  import_info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
  import_info.pNext = &flags_info;
  import_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
  import_info.pHostPointer = host_ptr;

  VkMemoryAllocateInfo alloc_info{};
  alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc_info.pNext = &import_info;
  alloc_info.allocationSize = static_cast<VkDeviceSize>(byte_count);
  alloc_info.memoryTypeIndex = mem_type;

  VkDeviceMemory memory = VK_NULL_HANDLE;
  if (d.allocate_memory(dev, &alloc_info, nullptr, &memory) != VK_SUCCESS) {
    d.destroy_buffer(dev, buffer, nullptr);
    return MF_BACKEND_OUT_OF_MEMORY;
  }
  if (d.bind_buffer_memory(dev, buffer, memory, 0U) != VK_SUCCESS) {
    d.free_memory(dev, memory, nullptr);
    d.destroy_buffer(dev, buffer, nullptr);
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  VkBufferDeviceAddressInfo bda_info{};
  bda_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
  bda_info.buffer = buffer;
  const std::uint64_t bda = d.get_buffer_device_address(dev, &bda_info);

  MemorySlab slab{};
  slab.buffer = buffer;
  slab.memory = memory;
  slab.total_size = static_cast<VkDeviceSize>(byte_count);
  slab.base_bda = bda;
  slab.mapped = static_cast<std::uint8_t*>(host_ptr);
  slab.tier = MemoryTier::ImportedHost;
  slab.is_coherent = (mem_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;
  slab.is_host_cached = (mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0U;
  slab.dedicated = true;
  slab.imported_host = true;
  slab.alive = true;

  std::lock_guard lock(mutex_);
  std::uint32_t slab_idx = UINT32_MAX;
  for (std::uint32_t i = 0U; i < static_cast<std::uint32_t>(slabs_.size()); ++i) {
    if (!slabs_[i].alive) {
      slabs_[i] = std::move(slab);
      slab_idx = i;
      break;
    }
  }
  if (slab_idx == UINT32_MAX) {
    slab_idx = static_cast<std::uint32_t>(slabs_.size());
    slabs_.push_back(std::move(slab));
  }

  out_alloc.slab_index = slab_idx;
  out_alloc.buffer = buffer;
  out_alloc.offset = 0U;
  out_alloc.requested_size = static_cast<VkDeviceSize>(byte_count);
  out_alloc.aligned_size = static_cast<VkDeviceSize>(byte_count);
  out_alloc.bda = bda;
  out_alloc.mapped = static_cast<std::uint8_t*>(host_ptr);
  out_alloc.tier = MemoryTier::ImportedHost;
  out_alloc.is_coherent = slabs_[slab_idx].is_coherent;
  out_alloc.is_host_cached = slabs_[slab_idx].is_host_cached;
  out_alloc.dedicated_slab = true;
  device_.active_memory_bytes.fetch_add(byte_count, std::memory_order_relaxed);
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniMemoryPool::allocate_exportable(std::uint64_t byte_count,
                                                        std::uint64_t alignment,
                                                        UniAllocation& out_alloc) noexcept {
  out_alloc = {};
  if (!device_.uses_ext_memory_fd()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const VkDeviceSize eff_align = std::max<VkDeviceSize>(4096U, alignment);
  const VkDeviceSize buf_size = align_up_u64(static_cast<VkDeviceSize>(byte_count), eff_align);

  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();

  VkExternalMemoryBufferCreateInfo ext_buf{};
  ext_buf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
  ext_buf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

  std::array<std::uint32_t, 2> queue_families{};
  VkBufferCreateInfo b_info{};
  b_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  b_info.pNext = &ext_buf;
  b_info.size = buf_size;
  b_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  if (device_.has_dedicated_transfer_queue()) {
    queue_families[0] = device_.info().compute_family_index;
    queue_families[1] = device_.info().transfer_family_index;
    b_info.sharingMode = VK_SHARING_MODE_CONCURRENT;
    b_info.queueFamilyIndexCount = 2U;
    b_info.pQueueFamilyIndices = queue_families.data();
  } else {
    b_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  }

  VkBuffer buffer = VK_NULL_HANDLE;
  if (d.create_buffer(dev, &b_info, nullptr, &buffer) != VK_SUCCESS) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  VkMemoryRequirements req{};
  d.get_buffer_memory_requirements(dev, buffer, &req);
  VkMemoryPropertyFlags mem_flags = 0U;
  std::uint32_t mem_type = resolve_mem_type(req.memoryTypeBits, MemoryTier::HostCached, &mem_flags);
  if (mem_type == UINT32_MAX) {
    mem_type = resolve_mem_type(req.memoryTypeBits, MemoryTier::RebarUnified, &mem_flags);
  }
  if (mem_type == UINT32_MAX) {
    d.destroy_buffer(dev, buffer, nullptr);
    return MF_BACKEND_UNSUPPORTED;
  }

  VkExportMemoryAllocateInfo export_info{};
  export_info.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
  export_info.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

  VkMemoryDedicatedAllocateInfo dedicated_info{};
  dedicated_info.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
  dedicated_info.pNext = &export_info;
  dedicated_info.buffer = buffer;

  VkMemoryAllocateFlagsInfo flags_info{};
  flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  flags_info.pNext = &dedicated_info;
  flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

  VkMemoryAllocateInfo alloc_info{};
  alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc_info.pNext = &flags_info;
  alloc_info.allocationSize = req.size;
  alloc_info.memoryTypeIndex = mem_type;

  VkDeviceMemory memory = VK_NULL_HANDLE;
  if (d.allocate_memory(dev, &alloc_info, nullptr, &memory) != VK_SUCCESS) {
    d.destroy_buffer(dev, buffer, nullptr);
    return MF_BACKEND_OUT_OF_MEMORY;
  }
  if (d.bind_buffer_memory(dev, buffer, memory, 0U) != VK_SUCCESS) {
    d.free_memory(dev, memory, nullptr);
    d.destroy_buffer(dev, buffer, nullptr);
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  void* mapped_ptr = nullptr;
  if ((mem_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0U) {
    if (d.map_memory(dev, memory, 0U, req.size, 0U, &mapped_ptr) != VK_SUCCESS) {
      d.free_memory(dev, memory, nullptr);
      d.destroy_buffer(dev, buffer, nullptr);
      return MF_BACKEND_OUT_OF_MEMORY;
    }
  }

  VkBufferDeviceAddressInfo bda_info{};
  bda_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
  bda_info.buffer = buffer;
  const std::uint64_t bda = d.get_buffer_device_address(dev, &bda_info);

  MemorySlab slab{};
  slab.buffer = buffer;
  slab.memory = memory;
  slab.total_size = req.size;
  slab.base_bda = bda;
  slab.mapped = static_cast<std::uint8_t*>(mapped_ptr);
  slab.tier = (mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0U ? MemoryTier::HostCached
                                                                     : MemoryTier::RebarUnified;
  slab.is_coherent = (mem_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;
  slab.is_host_cached = (mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0U;
  slab.dedicated = true;
  slab.exportable_fd = true;
  slab.memory_type_index = mem_type;
  slab.alive = true;

  std::lock_guard lock(mutex_);
  std::uint32_t slab_idx = UINT32_MAX;
  for (std::uint32_t i = 0U; i < static_cast<std::uint32_t>(slabs_.size()); ++i) {
    if (!slabs_[i].alive) {
      slabs_[i] = std::move(slab);
      slab_idx = i;
      break;
    }
  }
  if (slab_idx == UINT32_MAX) {
    slab_idx = static_cast<std::uint32_t>(slabs_.size());
    slabs_.push_back(std::move(slab));
  }

  out_alloc.slab_index = slab_idx;
  out_alloc.buffer = buffer;
  out_alloc.offset = 0U;
  out_alloc.requested_size = static_cast<VkDeviceSize>(byte_count);
  out_alloc.aligned_size = req.size;
  out_alloc.bda = bda;
  out_alloc.mapped = slabs_[slab_idx].mapped;
  out_alloc.tier = slabs_[slab_idx].tier;
  out_alloc.is_coherent = slabs_[slab_idx].is_coherent;
  out_alloc.is_host_cached = slabs_[slab_idx].is_host_cached;
  out_alloc.dedicated_slab = true;
  device_.active_memory_bytes.fetch_add(req.size, std::memory_order_relaxed);
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniMemoryPool::export_memory_fd(const UniAllocation& alloc, int* out_fd,
                                                     std::uint64_t* out_alloc_size,
                                                     std::uint32_t* out_mem_type) noexcept {
  if (!device_.uses_ext_memory_fd() || out_fd == nullptr) {
    return MF_BACKEND_UNSUPPORTED;
  }
  *out_fd = -1;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  VkDeviceSize total_sz = 0U;
  std::uint32_t mem_type = UINT32_MAX;
  {
    std::lock_guard lock(mutex_);
    if (alloc.slab_index >= slabs_.size() || !slabs_[alloc.slab_index].alive ||
        !slabs_[alloc.slab_index].exportable_fd) {
      return MF_BACKEND_UNSUPPORTED;
    }
    mem = slabs_[alloc.slab_index].memory;
    total_sz = slabs_[alloc.slab_index].total_size;
    mem_type = slabs_[alloc.slab_index].memory_type_index;
  }

  VkMemoryGetFdInfoKHR get_info{};
  get_info.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
  get_info.memory = mem;
  get_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  int fd = -1;
  if (device_.ddisp().get_memory_fd_khr(device_.handle(), &get_info, &fd) != VK_SUCCESS ||
      fd < 0) {
    return MF_BACKEND_INTERNAL_ERROR;
  }
  *out_fd = fd;
  if (out_alloc_size != nullptr) {
    *out_alloc_size = static_cast<std::uint64_t>(total_sz);
  }
  if (out_mem_type != nullptr) {
    *out_mem_type = mem_type;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniMemoryPool::import_memory_fd(int fd, std::uint64_t byte_count,
                                                     std::uint64_t alloc_size,
                                                     std::uint32_t preferred_mem_type,
                                                     UniAllocation& out_alloc) noexcept {
  out_alloc = {};
  if (!device_.uses_ext_memory_fd()) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (fd < 0 || byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const int dup_fd = ::fcntl(fd, F_DUPFD_CLOEXEC, 0);
  if (dup_fd < 0) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  const VkDeviceSize buf_size = align_up_u64(static_cast<VkDeviceSize>(byte_count), 4096U);
  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();

  VkExternalMemoryBufferCreateInfo ext_buf{};
  ext_buf.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
  ext_buf.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;

  std::array<std::uint32_t, 2> queue_families{};
  VkBufferCreateInfo b_info{};
  b_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  b_info.pNext = &ext_buf;
  b_info.size = buf_size;
  b_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  if (device_.has_dedicated_transfer_queue()) {
    queue_families[0] = device_.info().compute_family_index;
    queue_families[1] = device_.info().transfer_family_index;
    b_info.sharingMode = VK_SHARING_MODE_CONCURRENT;
    b_info.queueFamilyIndexCount = 2U;
    b_info.pQueueFamilyIndices = queue_families.data();
  } else {
    b_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  }

  VkBuffer buffer = VK_NULL_HANDLE;
  if (d.create_buffer(dev, &b_info, nullptr, &buffer) != VK_SUCCESS) {
    (void)::close(dup_fd);
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  VkMemoryRequirements req{};
  d.get_buffer_memory_requirements(dev, buffer, &req);
  const auto& props = device_.info().memory_properties;
  std::uint32_t mem_type = UINT32_MAX;
  VkMemoryPropertyFlags mem_flags = 0U;
  if (preferred_mem_type < props.memoryTypeCount &&
      (req.memoryTypeBits & (UINT32_C(1) << preferred_mem_type)) != 0U) {
    mem_type = preferred_mem_type;
    mem_flags = props.memoryTypes[mem_type].propertyFlags;
  } else {
    mem_type = resolve_mem_type(req.memoryTypeBits, MemoryTier::HostCached, &mem_flags);
    if (mem_type == UINT32_MAX) {
      mem_type = resolve_mem_type(req.memoryTypeBits, MemoryTier::RebarUnified, &mem_flags);
    }
  }
  if (mem_type == UINT32_MAX) {
    d.destroy_buffer(dev, buffer, nullptr);
    (void)::close(dup_fd);
    return MF_BACKEND_UNSUPPORTED;
  }

  const VkDeviceSize final_alloc_size =
      alloc_size > static_cast<std::uint64_t>(req.size) ? static_cast<VkDeviceSize>(alloc_size)
                                                        : req.size;

  VkImportMemoryFdInfoKHR import_info{};
  import_info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR;
  import_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  import_info.fd = dup_fd;

  VkMemoryDedicatedAllocateInfo dedicated_info{};
  dedicated_info.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
  dedicated_info.pNext = &import_info;
  dedicated_info.buffer = buffer;

  VkMemoryAllocateFlagsInfo flags_info{};
  flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  flags_info.pNext = &dedicated_info;
  flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

  VkMemoryAllocateInfo alloc_info{};
  alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  alloc_info.pNext = &flags_info;
  alloc_info.allocationSize = final_alloc_size;
  alloc_info.memoryTypeIndex = mem_type;

  VkDeviceMemory memory = VK_NULL_HANDLE;
  if (d.allocate_memory(dev, &alloc_info, nullptr, &memory) != VK_SUCCESS) {
    d.destroy_buffer(dev, buffer, nullptr);
    (void)::close(dup_fd);
    return MF_BACKEND_OUT_OF_MEMORY;
  }
  // On success, Vulkan takes ownership of dup_fd; do not close it.
  if (d.bind_buffer_memory(dev, buffer, memory, 0U) != VK_SUCCESS) {
    d.free_memory(dev, memory, nullptr);
    d.destroy_buffer(dev, buffer, nullptr);
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  void* mapped_ptr = nullptr;
  if ((mem_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0U) {
    if (d.map_memory(dev, memory, 0U, final_alloc_size, 0U, &mapped_ptr) != VK_SUCCESS) {
      d.free_memory(dev, memory, nullptr);
      d.destroy_buffer(dev, buffer, nullptr);
      return MF_BACKEND_OUT_OF_MEMORY;
    }
  }

  VkBufferDeviceAddressInfo bda_info{};
  bda_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
  bda_info.buffer = buffer;
  const std::uint64_t bda = d.get_buffer_device_address(dev, &bda_info);

  MemorySlab slab{};
  slab.buffer = buffer;
  slab.memory = memory;
  slab.total_size = final_alloc_size;
  slab.base_bda = bda;
  slab.mapped = static_cast<std::uint8_t*>(mapped_ptr);
  slab.tier = (mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0U ? MemoryTier::HostCached
                                                                     : MemoryTier::RebarUnified;
  slab.is_coherent = (mem_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;
  slab.is_host_cached = (mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0U;
  slab.dedicated = true;
  slab.exportable_fd = false;
  slab.memory_type_index = mem_type;
  slab.alive = true;

  std::lock_guard lock(mutex_);
  std::uint32_t slab_idx = UINT32_MAX;
  for (std::uint32_t i = 0U; i < static_cast<std::uint32_t>(slabs_.size()); ++i) {
    if (!slabs_[i].alive) {
      slabs_[i] = std::move(slab);
      slab_idx = i;
      break;
    }
  }
  if (slab_idx == UINT32_MAX) {
    slab_idx = static_cast<std::uint32_t>(slabs_.size());
    slabs_.push_back(std::move(slab));
  }

  out_alloc.slab_index = slab_idx;
  out_alloc.buffer = buffer;
  out_alloc.offset = 0U;
  out_alloc.requested_size = static_cast<VkDeviceSize>(byte_count);
  out_alloc.aligned_size = final_alloc_size;
  out_alloc.bda = bda;
  out_alloc.mapped = slabs_[slab_idx].mapped;
  out_alloc.tier = slabs_[slab_idx].tier;
  out_alloc.is_coherent = slabs_[slab_idx].is_coherent;
  out_alloc.is_host_cached = slabs_[slab_idx].is_host_cached;
  out_alloc.dedicated_slab = true;
  device_.active_memory_bytes.fetch_add(final_alloc_size, std::memory_order_relaxed);
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 UniMemoryPool::allocate(std::uint64_t byte_count, std::uint64_t alignment,
                                             UniAllocation& out_alloc) noexcept {
  return allocate_in_tier(byte_count, alignment, preferred_tier_, out_alloc);
}

mf_backend_status_v1 UniMemoryPool::allocate_in_tier(std::uint64_t byte_count,
                                                     std::uint64_t alignment, MemoryTier tier,
                                                     UniAllocation& out_alloc) noexcept {
  out_alloc = {};
  if (byte_count == 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (alignment != 0ULL && (alignment & (alignment - 1ULL)) != 0ULL) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  const VkDeviceSize base_align = next_pow2(std::max<VkDeviceSize>(
      {kMinSubAllocAlign, static_cast<VkDeviceSize>(alignment),
       device_.info().min_storage_buffer_offset_alignment, device_.info().non_coherent_atom_size}));
  const VkDeviceSize aligned_sz = align_up_u64(static_cast<VkDeviceSize>(byte_count), base_align);
  const std::uint32_t min_bin = size_to_bin(aligned_sz);
  const std::uint32_t eligible_bin_mask = ~((UINT32_C(1) << min_bin) - 1U);

  std::lock_guard lock(mutex_);
  try {
    if (aligned_sz > kDedicatedThresholdBytes) {
      std::uint32_t slab_idx = UINT32_MAX;
      const auto st = create_slab(aligned_sz, tier, true, &slab_idx);
      if (st != MF_BACKEND_SUCCESS) {
        return st;
      }
      auto& slab = slabs_[slab_idx];
      slab.free_list.clear();
      slab.bin_mask = 0U;
      slab.max_free_block = 0U;
      out_alloc.slab_index = slab_idx;
      out_alloc.buffer = slab.buffer;
      out_alloc.offset = 0U;
      out_alloc.requested_size = static_cast<VkDeviceSize>(byte_count);
      out_alloc.aligned_size = aligned_sz;
      out_alloc.bda = slab.base_bda;
      out_alloc.mapped = slab.mapped;
      out_alloc.tier = slab.tier;
      out_alloc.is_coherent = slab.is_coherent;
      out_alloc.is_host_cached = slab.is_host_cached;
      out_alloc.dedicated_slab = true;
      device_.active_memory_bytes.fetch_add(aligned_sz, std::memory_order_relaxed);
      return MF_BACKEND_SUCCESS;
    }

    auto try_fit = [&](std::uint32_t slab_idx, bool exact_tier) -> bool {
      auto& slab = slabs_[slab_idx];
      if (!slab.alive || slab.dedicated || slab.max_free_block < aligned_sz ||
          (slab.bin_mask & eligible_bin_mask) == 0U) {
        return false;
      }
      if (exact_tier && slab.tier != tier) {
        return false;
      }
      for (std::size_t b = 0U; b < slab.free_list.size(); ++b) {
        const FreeBlock blk = slab.free_list[b];
        if (blk.size < aligned_sz) {
          continue;
        }
        const VkDeviceSize aligned_off = align_up_u64(blk.offset, base_align);
        const VkDeviceSize prefix = aligned_off - blk.offset;
        if (prefix > blk.size || blk.size - prefix < aligned_sz) {
          continue;
        }
        const VkDeviceSize suffix_off = aligned_off + aligned_sz;
        const VkDeviceSize blk_end = blk.offset + blk.size;
        const VkDeviceSize suffix_sz = blk_end - suffix_off;

        slab.free_list.erase(slab.free_list.begin() + static_cast<std::ptrdiff_t>(b));
        if (suffix_sz > 0U) {
          slab.free_list.insert(slab.free_list.begin() + static_cast<std::ptrdiff_t>(b),
                                FreeBlock{suffix_off, suffix_sz});
        }
        if (prefix > 0U) {
          slab.free_list.insert(slab.free_list.begin() + static_cast<std::ptrdiff_t>(b),
                                FreeBlock{blk.offset, prefix});
        }
        rebuild_slab_summary(slab);

        out_alloc.slab_index = slab_idx;
        out_alloc.buffer = slab.buffer;
        out_alloc.offset = aligned_off;
        out_alloc.requested_size = static_cast<VkDeviceSize>(byte_count);
        out_alloc.aligned_size = aligned_sz;
        out_alloc.bda = slab.base_bda + aligned_off;
        out_alloc.mapped = slab.mapped != nullptr ? (slab.mapped + aligned_off) : nullptr;
        out_alloc.tier = slab.tier;
        out_alloc.is_coherent = slab.is_coherent;
        out_alloc.is_host_cached = slab.is_host_cached;
        out_alloc.dedicated_slab = false;
        device_.active_memory_bytes.fetch_add(aligned_sz, std::memory_order_relaxed);
        return true;
      }
      return false;
    };

    for (std::uint32_t i = 0U; i < static_cast<std::uint32_t>(slabs_.size()); ++i) {
      if (try_fit(i, true)) {
        return MF_BACKEND_SUCCESS;
      }
    }

    std::uint32_t new_idx = UINT32_MAX;
    const auto st = create_slab(std::max(kDefaultSlabBytes, aligned_sz), tier, false, &new_idx);
    if (st != MF_BACKEND_SUCCESS) {
      return st;
    }
    if (!try_fit(new_idx, false)) {
      return MF_BACKEND_OUT_OF_MEMORY;
    }
    return MF_BACKEND_SUCCESS;
  } catch (...) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }
}

void UniMemoryPool::free(const UniAllocation& alloc) noexcept {
  std::lock_guard lock(mutex_);
  if (alloc.slab_index >= slabs_.size()) {
    return;
  }
  auto& slab = slabs_[alloc.slab_index];
  if (!slab.alive) {
    return;
  }
  const std::uint64_t prev = device_.active_memory_bytes.load(std::memory_order_relaxed);
  device_.active_memory_bytes.store(prev >= alloc.aligned_size ? (prev - alloc.aligned_size) : 0U,
                                    std::memory_order_relaxed);

  if (slab.dedicated) {
    destroy_slab_locked(slab);
    return;
  }

  const FreeBlock returned{alloc.offset, alloc.aligned_size};
  auto it = std::lower_bound(slab.free_list.begin(), slab.free_list.end(), returned.offset,
                             [](const FreeBlock& lhs, VkDeviceSize off) { return lhs.offset < off; });
  it = slab.free_list.insert(it, returned);
  if (it + 1 != slab.free_list.end() && (it->offset + it->size) == (it + 1)->offset) {
    it->size += (it + 1)->size;
    slab.free_list.erase(it + 1);
  }
  if (it != slab.free_list.begin() && ((it - 1)->offset + (it - 1)->size) == it->offset) {
    (it - 1)->size += it->size;
    slab.free_list.erase(it);
  }
  rebuild_slab_summary(slab);
}

mf_backend_status_v1 UniMemoryPool::ensure_staging_ring(VkDeviceSize min_slot_bytes,
                                                        StagingRing& out_ring) noexcept {
  std::lock_guard lock(mutex_);
  const VkDeviceSize slot_sz =
      std::max(kDefaultStagingSlotBytes, align_up_u64(min_slot_bytes, 4096U));
  if (staging_ring_.buffer != VK_NULL_HANDLE && staging_ring_.slot_size >= min_slot_bytes) {
    out_ring = staging_ring_;
    return MF_BACKEND_SUCCESS;
  }

  const VkDevice dev = device_.handle();
  const auto& d = device_.ddisp();

  if (staging_ring_.mapped != nullptr && staging_ring_.memory != VK_NULL_HANDLE) {
    d.unmap_memory(dev, staging_ring_.memory);
  }
  if (staging_ring_.buffer != VK_NULL_HANDLE) {
    d.destroy_buffer(dev, staging_ring_.buffer, nullptr);
  }
  if (staging_ring_.memory != VK_NULL_HANDLE) {
    d.free_memory(dev, staging_ring_.memory, nullptr);
  }
  staging_ring_ = {};

  const VkDeviceSize total_sz = slot_sz * kStagingRingSlots;
  std::array<std::uint32_t, 2> queue_families{};
  VkBufferCreateInfo b_info{};
  b_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  b_info.size = total_sz;
  b_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  if (device_.has_dedicated_transfer_queue()) {
    queue_families[0] = device_.info().compute_family_index;
    queue_families[1] = device_.info().transfer_family_index;
    b_info.sharingMode = VK_SHARING_MODE_CONCURRENT;
    b_info.queueFamilyIndexCount = 2U;
    b_info.pQueueFamilyIndices = queue_families.data();
  } else {
    b_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  }

  VkBuffer buf = VK_NULL_HANDLE;
  if (d.create_buffer(dev, &b_info, nullptr, &buf) != VK_SUCCESS) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  VkMemoryRequirements req{};
  d.get_buffer_memory_requirements(dev, buf, &req);

  const auto& info = device_.info();
  const auto& props = info.memory_properties;
  std::uint32_t mem_type = UINT32_MAX;
  VkMemoryPropertyFlags mem_flags = 0U;

  auto try_staging = [&](std::uint32_t candidate) -> bool {
    if (candidate < props.memoryTypeCount &&
        (req.memoryTypeBits & (UINT32_C(1) << candidate)) != 0U) {
      mem_type = candidate;
      mem_flags = props.memoryTypes[candidate].propertyFlags;
      return true;
    }
    return false;
  };

  if (!try_staging(info.staging_readback_mem_type) && !try_staging(info.staging_upload_mem_type)) {
    for (std::uint32_t i = 0U; i < props.memoryTypeCount; ++i) {
      if ((req.memoryTypeBits & (UINT32_C(1) << i)) != 0U &&
          (props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0U) {
        mem_type = i;
        mem_flags = props.memoryTypes[i].propertyFlags;
        break;
      }
    }
  }
  if (mem_type == UINT32_MAX) {
    d.destroy_buffer(dev, buf, nullptr);
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  VkMemoryAllocateInfo a_info{};
  a_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  a_info.allocationSize = req.size;
  a_info.memoryTypeIndex = mem_type;

  VkDeviceMemory mem = VK_NULL_HANDLE;
  if (d.allocate_memory(dev, &a_info, nullptr, &mem) != VK_SUCCESS) {
    d.destroy_buffer(dev, buf, nullptr);
    return MF_BACKEND_OUT_OF_MEMORY;
  }
  if (d.bind_buffer_memory(dev, buf, mem, 0U) != VK_SUCCESS) {
    d.free_memory(dev, mem, nullptr);
    d.destroy_buffer(dev, buf, nullptr);
    return MF_BACKEND_OUT_OF_MEMORY;
  }
  void* ptr = nullptr;
  if (d.map_memory(dev, mem, 0U, total_sz, 0U, &ptr) != VK_SUCCESS || ptr == nullptr) {
    d.free_memory(dev, mem, nullptr);
    d.destroy_buffer(dev, buf, nullptr);
    return MF_BACKEND_OUT_OF_MEMORY;
  }

  staging_ring_.buffer = buf;
  staging_ring_.memory = mem;
  staging_ring_.slot_size = slot_sz;
  staging_ring_.total_size = total_sz;
  staging_ring_.mapped = static_cast<std::uint8_t*>(ptr);
  staging_ring_.is_coherent = (mem_flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U;
  staging_ring_.is_cached = (mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0U;
  out_ring = staging_ring_;
  return MF_BACKEND_SUCCESS;
}

void UniMemoryPool::flush_host_range(const UniAllocation& alloc, VkDeviceSize offset,
                                     VkDeviceSize size) noexcept {
  if (alloc.is_coherent || size == 0U || alloc.tier == MemoryTier::ImportedHost) {
    return;
  }
  std::lock_guard lock(mutex_);
  if (alloc.slab_index >= slabs_.size() || !slabs_[alloc.slab_index].alive) {
    return;
  }
  const auto& slab = slabs_[alloc.slab_index];
  const VkDeviceSize atom = std::max<VkDeviceSize>(device_.info().non_coherent_atom_size, 1U);
  const VkDeviceSize abs_off = alloc.offset + offset;
  const VkDeviceSize aligned_off = abs_off - (abs_off % atom);
  const VkDeviceSize end = std::min(align_up_u64(abs_off + size, atom), slab.total_size);
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = slab.memory;
  range.offset = aligned_off;
  range.size = end - aligned_off;
  (void)device_.ddisp().flush_mapped_memory_ranges(device_.handle(), 1U, &range);
}

void UniMemoryPool::invalidate_host_range(const UniAllocation& alloc, VkDeviceSize offset,
                                          VkDeviceSize size) noexcept {
  if (alloc.is_coherent || size == 0U || alloc.tier == MemoryTier::ImportedHost) {
    return;
  }
  std::lock_guard lock(mutex_);
  if (alloc.slab_index >= slabs_.size() || !slabs_[alloc.slab_index].alive) {
    return;
  }
  const auto& slab = slabs_[alloc.slab_index];
  const VkDeviceSize atom = std::max<VkDeviceSize>(device_.info().non_coherent_atom_size, 1U);
  const VkDeviceSize abs_off = alloc.offset + offset;
  const VkDeviceSize aligned_off = abs_off - (abs_off % atom);
  const VkDeviceSize end = std::min(align_up_u64(abs_off + size, atom), slab.total_size);
  VkMappedMemoryRange range{};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = slab.memory;
  range.offset = aligned_off;
  range.size = end - aligned_off;
  (void)device_.ddisp().invalidate_mapped_memory_ranges(device_.handle(), 1U, &range);
}

} // namespace metaflux::platform::vulkan_uni
