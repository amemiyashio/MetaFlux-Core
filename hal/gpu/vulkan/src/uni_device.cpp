#include "uni_device.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iomanip>
#if defined(__linux__)
#include <unistd.h>
#endif

namespace metaflux::platform::vulkan_uni {
namespace {

constexpr std::uint64_t kMinRebarHeapBytes = UINT64_C(256) * 1024U * 1024U;

bool env_flag_enabled(const char* name) noexcept {
  const char* val = std::getenv(name);
  return val != nullptr && (val[0] == '1' || val[0] == 'y' || val[0] == 'Y');
}

int device_type_rank(VkPhysicalDeviceType type) noexcept {
  switch (type) {
  case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
    return 4;
  case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
    return 3;
  case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
    return 2;
  case VK_PHYSICAL_DEVICE_TYPE_OTHER:
    return 1;
  case VK_PHYSICAL_DEVICE_TYPE_CPU:
  default:
    return 0;
  }
}

std::uint32_t pick_memory_type(const VkPhysicalDeviceMemoryProperties& props,
                               VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred,
                               VkMemoryPropertyFlags forbidden, std::uint64_t min_heap_bytes,
                               VkMemoryPropertyFlags* out_flags) noexcept {
  // Pass 1: required + preferred, without forbidden
  for (std::uint32_t i = 0U; i < props.memoryTypeCount; ++i) {
    const auto flags = props.memoryTypes[i].propertyFlags;
    const auto heap_idx = props.memoryTypes[i].heapIndex;
    if (heap_idx >= props.memoryHeapCount || props.memoryHeaps[heap_idx].size < min_heap_bytes) {
      continue;
    }
    if ((flags & required) == required && (flags & preferred) == preferred &&
        (flags & forbidden) == 0U) {
      if (out_flags != nullptr) {
        *out_flags = flags;
      }
      return i;
    }
  }
  // Pass 2: required without forbidden
  for (std::uint32_t i = 0U; i < props.memoryTypeCount; ++i) {
    const auto flags = props.memoryTypes[i].propertyFlags;
    const auto heap_idx = props.memoryTypes[i].heapIndex;
    if (heap_idx >= props.memoryHeapCount || props.memoryHeaps[heap_idx].size < min_heap_bytes) {
      continue;
    }
    if ((flags & required) == required && (flags & forbidden) == 0U) {
      if (out_flags != nullptr) {
        *out_flags = flags;
      }
      return i;
    }
  }
  return UINT32_MAX;
}

bool has_extension(const std::vector<VkExtensionProperties>& exts, const char* name) noexcept {
  return std::any_of(exts.begin(), exts.end(), [name](const VkExtensionProperties& e) {
    return std::strcmp(e.extensionName, name) == 0;
  });
}

} // namespace

UniInstance::~UniInstance() noexcept {
  devices_.clear();
  if (instance_ != VK_NULL_HANDLE && idisp_.destroy_instance != nullptr) {
    idisp_.destroy_instance(instance_, nullptr);
    instance_ = VK_NULL_HANDLE;
  }
  loader_.reset();
}

bool UniInstance::initialize(std::string* out_error) noexcept {
  if (instance_ != VK_NULL_HANDLE) {
    return true;
  }
  try {
    loader_ = std::make_shared<VkLoader>();
    if (!loader_->open(out_error)) {
      loader_.reset();
      return false;
    }

    std::uint32_t loader_version = VK_API_VERSION_1_0;
    if (loader_->enumerate_instance_version(&loader_version) != VK_SUCCESS ||
        loader_version < VK_API_VERSION_1_3) {
      if (out_error != nullptr) {
        *out_error = "Vulkan loader version < 1.3";
      }
      loader_.reset();
      return false;
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "MetaFlux Vulkan-Uni Platform";
    app.applicationVersion = 1U;
    app.pEngineName = "MetaFlux";
    app.engineVersion = 1U;
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo inst_info{};
    inst_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_info.pApplicationInfo = &app;

    if (loader_->create_instance(&inst_info, nullptr, &instance_) != VK_SUCCESS ||
        instance_ == VK_NULL_HANDLE) {
      if (out_error != nullptr) {
        *out_error = "vkCreateInstance failed";
      }
      loader_.reset();
      return false;
    }

    if (!loader_->load_instance_dispatch(instance_, idisp_)) {
      if (out_error != nullptr) {
        *out_error = "failed to load Vulkan instance dispatch table";
      }
      if (idisp_.destroy_instance != nullptr) {
        idisp_.destroy_instance(instance_, nullptr);
      }
      instance_ = VK_NULL_HANDLE;
      loader_.reset();
      return false;
    }

    enumerate_and_rank_devices();
    return true;
  } catch (...) {
    if (instance_ != VK_NULL_HANDLE && idisp_.destroy_instance != nullptr) {
      idisp_.destroy_instance(instance_, nullptr);
    }
    instance_ = VK_NULL_HANDLE;
    loader_.reset();
    return false;
  }
}

void UniInstance::enumerate_and_rank_devices() noexcept {
  devices_.clear();
  std::uint32_t raw_count = 0U;
  if (idisp_.enumerate_physical_devices(instance_, &raw_count, nullptr) != VK_SUCCESS ||
      raw_count == 0U) {
    return;
  }
  std::vector<VkPhysicalDevice> phys(raw_count);
  if (idisp_.enumerate_physical_devices(instance_, &raw_count, phys.data()) != VK_SUCCESS) {
    return;
  }

  const bool allow_software = env_flag_enabled("METAFLUX_VULKAN_UNI_ALLOW_SOFTWARE");

  for (VkPhysicalDevice pd : phys) {
    VkPhysicalDeviceIDProperties id_props{};
    id_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;

    VkPhysicalDeviceSubgroupProperties sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sg_props.pNext = &id_props;

    VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl_props{};
    sg_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    sg_ctrl_props.pNext = &sg_props;

    VkPhysicalDeviceExternalMemoryHostPropertiesEXT ext_host_props{};
    ext_host_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    ext_host_props.pNext = &sg_ctrl_props;

    // Enumerate extensions first so we only chain EXT property structs if supported.
    std::uint32_t ext_count = 0U;
    std::vector<VkExtensionProperties> exts;
    if (idisp_.enumerate_device_extension_properties(pd, nullptr, &ext_count, nullptr) ==
            VK_SUCCESS &&
        ext_count > 0U) {
      exts.resize(ext_count);
      if (idisp_.enumerate_device_extension_properties(pd, nullptr, &ext_count, exts.data()) !=
          VK_SUCCESS) {
        exts.clear();
      }
    }

    const bool has_coopmat_ext = has_extension(exts, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool has_push_desc_ext = has_extension(exts, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    const bool has_ext_host_mem = has_extension(exts, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    const bool has_ext_mem_fd = has_extension(exts, VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    const bool has_buffer_marker_ext = has_extension(exts, VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
    const bool has_drm_ext = has_extension(exts, VK_EXT_PHYSICAL_DEVICE_DRM_EXTENSION_NAME);
    const bool has_pci_bus_ext = has_extension(exts, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);

    VkPhysicalDeviceDrmPropertiesEXT drm_props{};
    drm_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT;
    VkPhysicalDevicePCIBusInfoPropertiesEXT pci_props{};
    pci_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;

    void* props_chain = static_cast<void*>(&sg_ctrl_props);
    if (has_ext_host_mem) {
      ext_host_props.pNext = props_chain;
      props_chain = static_cast<void*>(&ext_host_props);
    }
    if (has_drm_ext) {
      drm_props.pNext = props_chain;
      props_chain = static_cast<void*>(&drm_props);
    }
    if (has_pci_bus_ext) {
      pci_props.pNext = props_chain;
      props_chain = static_cast<void*>(&pci_props);
    }

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = props_chain;
    idisp_.get_physical_device_properties2(pd, &props2);

    const auto& p = props2.properties;
    if (p.apiVersion < VK_API_VERSION_1_3) {
      continue;
    }
    if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && !allow_software) {
      continue;
    }

    // Query consolidated Vulkan 1.1/1.2/1.3 features (spec-clean pNext chain)
    VkPhysicalDeviceVulkan11Features f11{};
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR f_coopmat{};
    f_coopmat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

    f11.pNext = &f12;
    f12.pNext = &f13;
    if (has_coopmat_ext) {
      f13.pNext = &f_coopmat;
    }

    VkPhysicalDeviceFeatures2 f2{};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = &f11;
    idisp_.get_physical_device_features2(pd, &f2);

    // Minimum required Vulkan 1.3 compute capabilities
    if (f12.timelineSemaphore == VK_FALSE || f13.synchronization2 == VK_FALSE ||
        f12.bufferDeviceAddress == VK_FALSE) {
      continue;
    }

    // Queue family discovery: prefer dedicated Async Compute (COMPUTE && !GRAPHICS)
    std::uint32_t qf_count = 0U;
    idisp_.get_physical_device_queue_family_properties(pd, &qf_count, nullptr);
    if (qf_count == 0U) {
      continue;
    }
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    idisp_.get_physical_device_queue_family_properties(pd, &qf_count, qfs.data());

    std::uint32_t async_compute_idx = UINT32_MAX;
    std::uint32_t fallback_compute_idx = UINT32_MAX;
    std::uint32_t transfer_idx = UINT32_MAX;
    for (std::uint32_t i = 0U; i < qf_count; ++i) {
      const auto flags = qfs[i].queueFlags;
      if (qfs[i].queueCount == 0U) {
        continue;
      }
      if ((flags & VK_QUEUE_COMPUTE_BIT) != 0U) {
        if ((flags & VK_QUEUE_GRAPHICS_BIT) == 0U && async_compute_idx == UINT32_MAX) {
          async_compute_idx = i;
        }
        if (fallback_compute_idx == UINT32_MAX) {
          fallback_compute_idx = i;
        }
      }
      if ((flags & VK_QUEUE_TRANSFER_BIT) != 0U && (flags & VK_QUEUE_GRAPHICS_BIT) == 0U &&
          (flags & VK_QUEUE_COMPUTE_BIT) == 0U && transfer_idx == UINT32_MAX) {
        transfer_idx = i;
      }
    }
    const std::uint32_t chosen_compute =
        (async_compute_idx != UINT32_MAX) ? async_compute_idx : fallback_compute_idx;
    if (chosen_compute == UINT32_MAX) {
      continue;
    }

    PhysicalDeviceInfo info{};
    info.handle = pd;
    info.name = p.deviceName;
    std::memcpy(info.device_uuid.data(), id_props.deviceUUID, VK_UUID_SIZE);
    std::memcpy(info.pipeline_cache_uuid.data(), p.pipelineCacheUUID, VK_UUID_SIZE);
    info.compute_family_index = chosen_compute;
    info.compute_queue_count = qfs[chosen_compute].queueCount;
    info.timestamp_period = p.limits.timestampPeriod;
    info.compute_timestamp_valid_bits = qfs[chosen_compute].timestampValidBits;
    if (transfer_idx != UINT32_MAX) {
      info.transfer_family_index = transfer_idx;
      info.transfer_queue_count = qfs[transfer_idx].queueCount;
      info.transfer_timestamp_valid_bits = qfs[transfer_idx].timestampValidBits;
    }
    info.non_coherent_atom_size = std::max<VkDeviceSize>(p.limits.nonCoherentAtomSize, 1U);
    info.min_storage_buffer_offset_alignment =
        std::max<VkDeviceSize>(p.limits.minStorageBufferOffsetAlignment, 1U);
    info.max_compute_workgroup_count = {
        std::max<std::uint32_t>(p.limits.maxComputeWorkGroupCount[0], 1U),
        std::max<std::uint32_t>(p.limits.maxComputeWorkGroupCount[1], 1U),
        std::max<std::uint32_t>(p.limits.maxComputeWorkGroupCount[2], 1U)};
    if (has_ext_host_mem && ext_host_props.minImportedHostPointerAlignment > 0U) {
      info.min_imported_host_pointer_alignment = ext_host_props.minImportedHostPointerAlignment;
    }

    idisp_.get_physical_device_memory_properties(pd, &info.memory_properties);

    std::uint64_t device_local_total = 0U;
    for (std::uint32_t h = 0U; h < info.memory_properties.memoryHeapCount; ++h) {
      if ((info.memory_properties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0U) {
        device_local_total += info.memory_properties.memoryHeaps[h].size;
      }
    }

    info.rebar_mem_type = pick_memory_type(
        info.memory_properties,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0U, 0U, kMinRebarHeapBytes, &info.rebar_mem_flags);
    info.device_local_mem_type =
        pick_memory_type(info.memory_properties, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0U, &info.device_local_mem_flags);
    if (info.device_local_mem_type == UINT32_MAX) {
      info.device_local_mem_type = pick_memory_type(
          info.memory_properties, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U, 0U, 0U,
          &info.device_local_mem_flags);
    }
    info.staging_upload_mem_type =
        pick_memory_type(info.memory_properties,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         0U, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0U,
                         &info.staging_upload_mem_flags);
    if (info.staging_upload_mem_type == UINT32_MAX) {
      info.staging_upload_mem_type =
          pick_memory_type(info.memory_properties,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                           0U, 0U, 0U, &info.staging_upload_mem_flags);
    }
    info.staging_readback_mem_type =
        pick_memory_type(info.memory_properties,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                         0U, &info.staging_readback_mem_flags);
    if (info.staging_readback_mem_type == UINT32_MAX) {
      info.staging_readback_mem_type = pick_memory_type(
          info.memory_properties,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
          VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0U, 0U, &info.staging_readback_mem_flags);
    }

    std::uint64_t rebar_bytes = 0U;
    if (info.rebar_mem_type != UINT32_MAX) {
      const auto h_idx = info.memory_properties.memoryTypes[info.rebar_mem_type].heapIndex;
      if (h_idx < info.memory_properties.memoryHeapCount) {
        rebar_bytes = info.memory_properties.memoryHeaps[h_idx].size;
      }
    }

    info.feat_shader_int16 = (f2.features.shaderInt16 == VK_TRUE);
    info.feat_shader_int64 = (f2.features.shaderInt64 == VK_TRUE);
    info.feat_shader_float64 = (f2.features.shaderFloat64 == VK_TRUE);
    info.feat_storage_16bit = (f11.storageBuffer16BitAccess == VK_TRUE);
    info.feat_uniform_storage_16bit = (f11.uniformAndStorageBuffer16BitAccess == VK_TRUE);
    info.feat_storage_8bit = (f12.storageBuffer8BitAccess == VK_TRUE);
    info.feat_uniform_storage_8bit = (f12.uniformAndStorageBuffer8BitAccess == VK_TRUE);
    info.feat_shader_float16 = (f12.shaderFloat16 == VK_TRUE);
    info.feat_shader_int8 = (f12.shaderInt8 == VK_TRUE);
    info.feat_scalar_block_layout = (f12.scalarBlockLayout == VK_TRUE);
    info.feat_vulkan_memory_model = (f12.vulkanMemoryModel == VK_TRUE);
    info.feat_vulkan_memory_model_device_scope = (f12.vulkanMemoryModelDeviceScope == VK_TRUE);
    info.feat_subgroup_size_control =
        (f13.subgroupSizeControl == VK_TRUE) &&
        ((sg_ctrl_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0U);
    info.feat_compute_full_subgroups = (f13.computeFullSubgroups == VK_TRUE);
    info.feat_integer_dot_product = (f13.shaderIntegerDotProduct == VK_TRUE);
    info.feat_coopmat = has_coopmat_ext && (f_coopmat.cooperativeMatrix == VK_TRUE);
    info.feat_push_descriptor = has_push_desc_ext;
    info.feat_ext_host_memory = has_ext_host_mem;
    info.feat_ext_memory_fd = has_ext_mem_fd;
    info.feat_buffer_marker = has_buffer_marker_ext;
    if (has_drm_ext) {
      info.has_drm_props = true;
      if (drm_props.hasRender == VK_TRUE) {
        info.drm_render_minor = static_cast<std::int32_t>(drm_props.renderMinor);
      }
      if (drm_props.hasPrimary == VK_TRUE) {
        info.drm_primary_minor = static_cast<std::int32_t>(drm_props.primaryMinor);
      }
    }
    if (has_pci_bus_ext) {
      info.has_pci_bus_info = true;
      info.pci_domain = pci_props.pciDomain;
      info.pci_bus = pci_props.pciBus;
      info.pci_device = pci_props.pciDevice;
      info.pci_function = pci_props.pciFunction;
    }

    // Populate mf_backend_vulkan_uni_device_caps_v1
    auto& caps = info.caps;
    caps.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_vulkan_uni_device_caps_v1));
    caps.vendor_id = p.vendorID;
    caps.device_id = p.deviceID;
    caps.device_type = static_cast<std::uint32_t>(p.deviceType);
    caps.api_version = p.apiVersion;
    caps.driver_version = p.driverVersion;
    caps.subgroup_size_min =
        sg_ctrl_props.minSubgroupSize > 0U ? sg_ctrl_props.minSubgroupSize : sg_props.subgroupSize;
    caps.subgroup_size_max =
        sg_ctrl_props.maxSubgroupSize > 0U ? sg_ctrl_props.maxSubgroupSize : sg_props.subgroupSize;
    if (info.feat_subgroup_size_control && caps.subgroup_size_min <= 32U &&
        caps.subgroup_size_max >= 32U) {
      caps.preferred_subgroup_size = 32U;
    } else {
      caps.preferred_subgroup_size = sg_props.subgroupSize > 0U ? sg_props.subgroupSize : 32U;
    }
    caps.max_push_constants_bytes = p.limits.maxPushConstantsSize;
    caps.max_shared_memory_bytes = p.limits.maxComputeSharedMemorySize;
    caps.max_workgroup_invocations = p.limits.maxComputeWorkGroupInvocations;
    caps.compute_queue_count = info.compute_queue_count;
    caps.device_local_bytes = device_local_total;
    caps.rebar_direct_bytes = rebar_bytes;

    std::uint64_t cap_flags = MF_VULKAN_UNI_CAP_SHADER_BDA;
    if (info.timestamp_period > 0.0F && info.compute_timestamp_valid_bits > 0U) {
      cap_flags |= MF_VULKAN_UNI_CAP_TIMESTAMPS;
    }
    if (async_compute_idx != UINT32_MAX) {
      cap_flags |= MF_VULKAN_UNI_CAP_ASYNC_COMPUTE;
    }
    if (transfer_idx != UINT32_MAX) {
      cap_flags |= MF_VULKAN_UNI_CAP_TRANSFER_QUEUE;
    }
    if (rebar_bytes >= kMinRebarHeapBytes) {
      cap_flags |= MF_VULKAN_UNI_CAP_REBAR_UNIFIED;
    }
    if (info.feat_storage_8bit) {
      cap_flags |= MF_VULKAN_UNI_CAP_STORAGE_8BIT;
    }
    if (info.feat_storage_16bit) {
      cap_flags |= MF_VULKAN_UNI_CAP_STORAGE_16BIT;
    }
    if (info.feat_shader_float16) {
      cap_flags |= MF_VULKAN_UNI_CAP_FLOAT16;
    }
    if (info.feat_shader_int8) {
      cap_flags |= MF_VULKAN_UNI_CAP_INT8;
    }
    if (info.feat_integer_dot_product) {
      cap_flags |= MF_VULKAN_UNI_CAP_INT8_DOT;
    }
    if (info.feat_push_descriptor) {
      cap_flags |= MF_VULKAN_UNI_CAP_PUSH_DESCRIPTOR;
    }
    if (has_ext_host_mem) {
      cap_flags |= MF_VULKAN_UNI_CAP_EXT_HOST_MEMORY;
    }
    if (info.feat_subgroup_size_control) {
      cap_flags |= MF_VULKAN_UNI_CAP_SUBGROUP_SIZE_CONTROL;
    }

    // Probe cooperative matrix shapes (16x16x16 FP16 / BF16 / SINT8)
    if (info.feat_coopmat && idisp_.get_physical_device_coopmat_properties_khr != nullptr) {
      std::uint32_t cm_count = 0U;
      if (idisp_.get_physical_device_coopmat_properties_khr(pd, &cm_count, nullptr) == VK_SUCCESS &&
          cm_count > 0U) {
        std::vector<VkCooperativeMatrixPropertiesKHR> cm_props(cm_count);
        for (auto& cm : cm_props) {
          cm.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        }
        if (idisp_.get_physical_device_coopmat_properties_khr(pd, &cm_count, cm_props.data()) ==
            VK_SUCCESS) {
          for (const auto& cm : cm_props) {
            if (cm.scope != VK_SCOPE_SUBGROUP_KHR) {
              continue;
            }
            if (cm.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                cm.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                (cm.CType == VK_COMPONENT_TYPE_FLOAT32_KHR ||
                 cm.CType == VK_COMPONENT_TYPE_FLOAT16_KHR) &&
                cm.MSize == 16U && cm.NSize == 16U && cm.KSize == 16U) {
              cap_flags |= MF_VULKAN_UNI_CAP_COOPMAT_FP16;
              caps.coopmat_m = cm.MSize;
              caps.coopmat_n = cm.NSize;
              caps.coopmat_k = cm.KSize;
            }
#ifdef VK_COMPONENT_TYPE_BFLOAT16_KHR
            if (cm.AType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                cm.BType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                cm.MSize == 16U && cm.NSize == 16U && cm.KSize == 16U) {
              cap_flags |= MF_VULKAN_UNI_CAP_COOPMAT_BF16;
              cap_flags |= MF_VULKAN_UNI_CAP_BFLOAT16;
            }
#endif
            if (cm.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                cm.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                cm.ResultType == VK_COMPONENT_TYPE_SINT32_KHR &&
                cm.MSize == 16U && cm.NSize == 16U && cm.KSize == 16U) {
              cap_flags |= MF_VULKAN_UNI_CAP_COOPMAT_I8;
            }
          }
        }
      }
    }

    caps.capability_flags = cap_flags;
    devices_.push_back(std::move(info));
  }

  // Sort: DISCRETE > INTEGRATED > VIRTUAL > OTHER > CPU, tie-break by VRAM size.
  std::stable_sort(devices_.begin(), devices_.end(),
                   [](const PhysicalDeviceInfo& a, const PhysicalDeviceInfo& b) {
                     const int ra =
                         device_type_rank(static_cast<VkPhysicalDeviceType>(a.caps.device_type));
                     const int rb =
                         device_type_rank(static_cast<VkPhysicalDeviceType>(b.caps.device_type));
                     if (ra != rb) {
                       return ra > rb;
                     }
                     return a.caps.device_local_bytes > b.caps.device_local_bytes;
                   });
}

UniDevice::UniDevice(std::shared_ptr<UniInstance> instance, std::uint32_t device_index)
    : instance_(std::move(instance)), device_index_(device_index) {}

UniDevice::~UniDevice() noexcept {
  save_pipeline_cache();
  destroy_handles();
}

void UniDevice::destroy_handles() noexcept {
  if (device_ != VK_NULL_HANDLE) {
    if (ddisp_.device_wait_idle != nullptr) {
      (void)ddisp_.device_wait_idle(device_);
    }
    if (bda_layout_ != VK_NULL_HANDLE && ddisp_.destroy_pipeline_layout != nullptr) {
      ddisp_.destroy_pipeline_layout(device_, bda_layout_, nullptr);
      bda_layout_ = VK_NULL_HANDLE;
    }
    if (ssbo_layout_ != VK_NULL_HANDLE && ddisp_.destroy_pipeline_layout != nullptr) {
      ddisp_.destroy_pipeline_layout(device_, ssbo_layout_, nullptr);
      ssbo_layout_ = VK_NULL_HANDLE;
    }
    if (ssbo_set_layout_ != VK_NULL_HANDLE && ddisp_.destroy_descriptor_set_layout != nullptr) {
      ddisp_.destroy_descriptor_set_layout(device_, ssbo_set_layout_, nullptr);
      ssbo_set_layout_ = VK_NULL_HANDLE;
    }
    if (pipeline_cache_ != VK_NULL_HANDLE && ddisp_.destroy_pipeline_cache != nullptr) {
      ddisp_.destroy_pipeline_cache(device_, pipeline_cache_, nullptr);
      pipeline_cache_ = VK_NULL_HANDLE;
    }
    if (ddisp_.destroy_device != nullptr) {
      ddisp_.destroy_device(device_, nullptr);
    }
    device_ = VK_NULL_HANDLE;
  }
  compute_queues_.fill(VK_NULL_HANDLE);
  compute_queue_count_ = 0U;
  transfer_queue_ = VK_NULL_HANDLE;
}

mf_backend_status_v1 UniDevice::initialize() noexcept {
  if (!instance_ || device_index_ >= instance_->devices().size()) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  info_ = instance_->devices()[device_index_];

  try {
    compute_queue_count_ = std::min(info_.compute_queue_count, kMaxDeviceQueues);
    std::array<float, kMaxDeviceQueues> priorities{};
    priorities.fill(1.0F);
    const float transfer_prio = 1.0F;

    std::vector<VkDeviceQueueCreateInfo> queue_infos;
    VkDeviceQueueCreateInfo q_info{};
    q_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    q_info.queueFamilyIndex = info_.compute_family_index;
    q_info.queueCount = compute_queue_count_;
    q_info.pQueuePriorities = priorities.data();
    queue_infos.push_back(q_info);

    const bool create_transfer_q = (info_.transfer_family_index != UINT32_MAX) &&
                                   (info_.transfer_family_index != info_.compute_family_index);
    if (create_transfer_q) {
      VkDeviceQueueCreateInfo tq_info{};
      tq_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
      tq_info.queueFamilyIndex = info_.transfer_family_index;
      tq_info.queueCount = 1U;
      tq_info.pQueuePriorities = &transfer_prio;
      queue_infos.push_back(tq_info);
    }

    VkPhysicalDeviceFeatures core_feat{};
    core_feat.shaderInt16 = info_.feat_shader_int16 ? VK_TRUE : VK_FALSE;
    core_feat.shaderInt64 = info_.feat_shader_int64 ? VK_TRUE : VK_FALSE;
    core_feat.shaderFloat64 = info_.feat_shader_float64 ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceVulkan11Features f11{};
    f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    f11.storageBuffer16BitAccess = info_.feat_storage_16bit ? VK_TRUE : VK_FALSE;
    f11.uniformAndStorageBuffer16BitAccess = info_.feat_uniform_storage_16bit ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12.timelineSemaphore = VK_TRUE;
    f12.bufferDeviceAddress = VK_TRUE;
    f12.storageBuffer8BitAccess = info_.feat_storage_8bit ? VK_TRUE : VK_FALSE;
    f12.uniformAndStorageBuffer8BitAccess = info_.feat_uniform_storage_8bit ? VK_TRUE : VK_FALSE;
    f12.shaderFloat16 = info_.feat_shader_float16 ? VK_TRUE : VK_FALSE;
    f12.shaderInt8 = info_.feat_shader_int8 ? VK_TRUE : VK_FALSE;
    f12.scalarBlockLayout = info_.feat_scalar_block_layout ? VK_TRUE : VK_FALSE;
    f12.vulkanMemoryModel = info_.feat_vulkan_memory_model ? VK_TRUE : VK_FALSE;
    f12.vulkanMemoryModelDeviceScope =
        info_.feat_vulkan_memory_model_device_scope ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    f13.synchronization2 = VK_TRUE;
    f13.subgroupSizeControl = info_.feat_subgroup_size_control ? VK_TRUE : VK_FALSE;
    f13.computeFullSubgroups = info_.feat_compute_full_subgroups ? VK_TRUE : VK_FALSE;
    f13.shaderIntegerDotProduct = info_.feat_integer_dot_product ? VK_TRUE : VK_FALSE;

    f11.pNext = &f12;
    f12.pNext = &f13;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR f_coopmat{};
    f_coopmat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

    std::vector<const char*> enabled_exts;
    if (info_.feat_coopmat) {
      f_coopmat.cooperativeMatrix = VK_TRUE;
      f13.pNext = &f_coopmat;
      enabled_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
    if (info_.feat_push_descriptor) {
      enabled_exts.push_back(VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME);
    }
    if (info_.feat_ext_host_memory) {
      enabled_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    }
    if (info_.feat_ext_memory_fd) {
      enabled_exts.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    }
    const char* marker_env = std::getenv("METAFLUX_VULKAN_UNI_BUFFER_MARKER");
    const bool allow_buffer_marker =
        info_.feat_buffer_marker && (marker_env == nullptr || marker_env[0] != '0');
    if (allow_buffer_marker) {
      enabled_exts.push_back(VK_AMD_BUFFER_MARKER_EXTENSION_NAME);
    }

    VkDeviceCreateInfo dev_info{};
    dev_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_info.pNext = &f11;
    dev_info.queueCreateInfoCount = static_cast<std::uint32_t>(queue_infos.size());
    dev_info.pQueueCreateInfos = queue_infos.data();
    dev_info.enabledExtensionCount = static_cast<std::uint32_t>(enabled_exts.size());
    dev_info.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();
    dev_info.pEnabledFeatures = &core_feat;

    const VkResult res =
        instance_->idisp().create_device(info_.handle, &dev_info, nullptr, &device_);
    if (res != VK_SUCCESS || device_ == VK_NULL_HANDLE) {
      destroy_handles();
      return (res == VK_ERROR_OUT_OF_HOST_MEMORY || res == VK_ERROR_OUT_OF_DEVICE_MEMORY)
                 ? MF_BACKEND_OUT_OF_MEMORY
                 : MF_BACKEND_DEVICE_LOST;
    }

    if (!instance_->loader().load_device_dispatch(instance_->idisp(), device_,
                                                  info_.feat_push_descriptor,
                                                  info_.feat_ext_host_memory,
                                                  info_.feat_ext_memory_fd, allow_buffer_marker,
                                                  ddisp_)) {
      destroy_handles();
      return MF_BACKEND_INTERNAL_ERROR;
    }

    uses_push_descriptor_ =
        info_.feat_push_descriptor && (ddisp_.cmd_push_descriptor_set_khr != nullptr);
    uses_ext_host_memory_ =
        info_.feat_ext_host_memory && (ddisp_.get_memory_host_pointer_properties_ext != nullptr);
    uses_ext_memory_fd_ = info_.feat_ext_memory_fd && (ddisp_.get_memory_fd_khr != nullptr);
    uses_buffer_marker_ = allow_buffer_marker && (ddisp_.cmd_write_buffer_marker2_amd != nullptr);

    for (std::uint32_t q = 0U; q < compute_queue_count_; ++q) {
      ddisp_.get_device_queue(device_, info_.compute_family_index, q, &compute_queues_[q]);
      if (compute_queues_[q] == VK_NULL_HANDLE) {
        destroy_handles();
        return MF_BACKEND_INTERNAL_ERROR;
      }
    }
    if (create_transfer_q) {
      ddisp_.get_device_queue(device_, info_.transfer_family_index, 0U, &transfer_queue_);
    }

    // Push constant limit: cap at 256B and align down to 4 bytes
    push_constant_limit_ =
        std::min(info_.caps.max_push_constants_bytes, kMaxPushConstantBytes) & ~UINT32_C(3);

    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset = 0U;
    pc_range.size = push_constant_limit_;

    // Shared BDA pipeline layout (zero descriptor sets, push constants only)
    VkPipelineLayoutCreateInfo bda_pl_info{};
    bda_pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    bda_pl_info.setLayoutCount = 0U;
    bda_pl_info.pushConstantRangeCount = push_constant_limit_ > 0U ? 1U : 0U;
    bda_pl_info.pPushConstantRanges = push_constant_limit_ > 0U ? &pc_range : nullptr;
    if (ddisp_.create_pipeline_layout(device_, &bda_pl_info, nullptr, &bda_layout_) != VK_SUCCESS) {
      destroy_handles();
      return MF_BACKEND_INTERNAL_ERROR;
    }

    // Shared SSBO descriptor set layout + pipeline layout
    std::array<VkDescriptorSetLayoutBinding, kMaxSsboBindings> bindings{};
    for (std::uint32_t i = 0U; i < kMaxSsboBindings; ++i) {
      bindings[i].binding = i;
      bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      bindings[i].descriptorCount = 1U;
      bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dsl_info{};
    dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_info.flags = uses_push_descriptor_
                         ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR
                         : 0U;
    dsl_info.bindingCount = kMaxSsboBindings;
    dsl_info.pBindings = bindings.data();
    if (ddisp_.create_descriptor_set_layout(device_, &dsl_info, nullptr, &ssbo_set_layout_) !=
        VK_SUCCESS) {
      destroy_handles();
      return MF_BACKEND_INTERNAL_ERROR;
    }

    VkPipelineLayoutCreateInfo ssbo_pl_info{};
    ssbo_pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    ssbo_pl_info.setLayoutCount = 1U;
    ssbo_pl_info.pSetLayouts = &ssbo_set_layout_;
    ssbo_pl_info.pushConstantRangeCount = push_constant_limit_ > 0U ? 1U : 0U;
    ssbo_pl_info.pPushConstantRanges = push_constant_limit_ > 0U ? &pc_range : nullptr;
    if (ddisp_.create_pipeline_layout(device_, &ssbo_pl_info, nullptr, &ssbo_layout_) !=
        VK_SUCCESS) {
      destroy_handles();
      return MF_BACKEND_INTERNAL_ERROR;
    }

    load_pipeline_cache();
    return MF_BACKEND_SUCCESS;
  } catch (...) {
    destroy_handles();
    return MF_BACKEND_INTERNAL_ERROR;
  }
}

VkQueue UniDevice::acquire_compute_queue(std::uint32_t* out_queue_index) noexcept {
  const std::uint32_t idx =
      next_queue_rr_.fetch_add(1U, std::memory_order_relaxed) % compute_queue_count_;
  if (out_queue_index != nullptr) {
    *out_queue_index = idx;
  }
  return compute_queues_[idx];
}

std::mutex& UniDevice::queue_submit_mutex(std::uint32_t queue_index) noexcept {
  return queue_mutexes_[queue_index % compute_queue_count_];
}

std::string UniDevice::pipeline_cache_path() const {
  const char* cache_root = std::getenv("XDG_CACHE_HOME");
  std::filesystem::path dir;
  if (cache_root != nullptr && cache_root[0] != '\0') {
    dir = std::filesystem::path(cache_root) / "metaflux" / "vulkan-uni";
  } else {
    const char* tmp_root = std::getenv("TMPDIR");
    if (tmp_root != nullptr && tmp_root[0] != '\0') {
      dir = std::filesystem::path(tmp_root) / "metaflux-vulkan-uni-cache";
    } else {
      return {};
    }
  }
  std::ostringstream oss;
  oss << "pc_" << std::hex << info_.caps.vendor_id << "_" << info_.caps.device_id << "_"
      << info_.caps.driver_version << "_";
  for (std::uint8_t byte : info_.pipeline_cache_uuid) {
    oss << std::setw(2) << std::setfill('0') << static_cast<unsigned>(byte);
  }
  oss << ".bin";
  return (dir / oss.str()).string();
}

void UniDevice::load_pipeline_cache() noexcept {
  initial_pipeline_cache_size_ = 0U;
  try {
    std::vector<std::uint8_t> initial_data;
    const std::string path = pipeline_cache_path();
    if (!path.empty()) {
      std::ifstream in(path, std::ios::binary | std::ios::ate);
      if (in.is_open()) {
        const auto sz = in.tellg();
        if (sz > 0 && sz < static_cast<std::streamoff>(64 * 1024 * 1024)) {
          initial_data.resize(static_cast<std::size_t>(sz));
          in.seekg(0, std::ios::beg);
          if (!in.read(reinterpret_cast<char*>(initial_data.data()), sz)) {
            initial_data.clear();
          }
        }
      }
    }

    VkPipelineCacheCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    info.initialDataSize = initial_data.size();
    info.pInitialData = initial_data.empty() ? nullptr : initial_data.data();
    if (ddisp_.create_pipeline_cache(device_, &info, nullptr, &pipeline_cache_) != VK_SUCCESS) {
      // Retry empty if corrupted cache file
      info.initialDataSize = 0U;
      info.pInitialData = nullptr;
      (void)ddisp_.create_pipeline_cache(device_, &info, nullptr, &pipeline_cache_);
      initial_data.clear();
    }
    if (pipeline_cache_ != VK_NULL_HANDLE && !initial_data.empty() &&
        ddisp_.get_pipeline_cache_data != nullptr) {
      std::size_t loaded_size = 0U;
      if (ddisp_.get_pipeline_cache_data(device_, pipeline_cache_, &loaded_size, nullptr) ==
          VK_SUCCESS) {
        initial_pipeline_cache_size_ = loaded_size;
      }
    }
  } catch (...) {
    VkPipelineCacheCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    (void)ddisp_.create_pipeline_cache(device_, &info, nullptr, &pipeline_cache_);
  }
}

void UniDevice::save_pipeline_cache() noexcept {
  if (device_ == VK_NULL_HANDLE || pipeline_cache_ == VK_NULL_HANDLE ||
      !pipeline_cache_dirty_.load(std::memory_order_relaxed) ||
      ddisp_.get_pipeline_cache_data == nullptr) {
    return;
  }
  try {
    const std::string path = pipeline_cache_path();
    if (path.empty()) {
      return;
    }
    std::size_t data_size = 0U;
    if (ddisp_.get_pipeline_cache_data(device_, pipeline_cache_, &data_size, nullptr) !=
            VK_SUCCESS ||
        data_size == 0U || data_size > static_cast<std::size_t>(64 * 1024 * 1024)) {
      return;
    }
    // Skip re-serializing and rewriting the multi-MB cache blob when no new shader
    // binaries were added beyond the already-persisted cache snapshot.
    if (initial_pipeline_cache_size_ > 0U && data_size <= initial_pipeline_cache_size_) {
      return;
    }
    std::vector<std::uint8_t> data(data_size);
    if (ddisp_.get_pipeline_cache_data(device_, pipeline_cache_, &data_size, data.data()) !=
        VK_SUCCESS) {
      return;
    }
    const std::filesystem::path target(path);
    std::error_code ec;
    std::filesystem::create_directories(target.parent_path(), ec);
    if (ec) {
      return;
    }
    static std::atomic<std::uint64_t> save_seq{1U};
    const std::uint64_t seq = save_seq.fetch_add(1U, std::memory_order_relaxed);
#if defined(__linux__)
    const auto pid_tag = static_cast<unsigned long long>(::getpid());
#else
    const unsigned long long pid_tag = 0ULL;
#endif
    const std::filesystem::path tmp =
        target.string() + ".tmp." + std::to_string(pid_tag) + "." + std::to_string(seq);
    {
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      if (!out.is_open()) {
        return;
      }
      out.write(reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data_size));
      if (!out.good()) {
        std::filesystem::remove(tmp, ec);
        return;
      }
    }
    std::filesystem::rename(tmp, target, ec);
    if (ec) {
      std::filesystem::remove(tmp, ec);
    }
  } catch (...) {
    // Best-effort cache persistence; never fail teardown.
  }
}

} // namespace metaflux::platform::vulkan_uni
