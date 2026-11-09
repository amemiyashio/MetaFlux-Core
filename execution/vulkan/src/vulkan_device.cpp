#include "vulkan_admission.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace metaflux::backend::vulkan {

namespace {

bool nonzero_uuid(const std::uint8_t* uuid) noexcept {
  return std::any_of(uuid, uuid + VK_UUID_SIZE, [](std::uint8_t byte) { return byte != 0U; });
}

bool compute_queue_matches(VkPhysicalDevice device, std::uint32_t family_index,
                           std::uint32_t expected_count) {
  std::uint32_t count = 0U;
  vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
  if (family_index >= count) {
    return false;
  }
  std::vector<VkQueueFamilyProperties> families(count);
  vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
  const auto& family = families[family_index];
  return (family.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0U && family.queueCount != 0U &&
         family.queueCount == expected_count;
}

bool add_memory_bytes(std::uint64_t* total, VkDeviceSize size) noexcept {
  if (total == nullptr || size > std::numeric_limits<std::uint64_t>::max() - *total) {
    return false;
  }
  *total += size;
  return true;
}

bool memory_totals(VkPhysicalDevice device, std::uint32_t* out_heap_count,
                  std::uint32_t* out_type_count, std::uint64_t* out_device_local,
                  std::uint64_t* out_host_visible) noexcept {
  if (out_heap_count == nullptr || out_type_count == nullptr || out_device_local == nullptr ||
      out_host_visible == nullptr) {
    return false;
  }
  VkPhysicalDeviceMemoryProperties memory{};
  vkGetPhysicalDeviceMemoryProperties(device, &memory);
  if (memory.memoryHeapCount > VK_MAX_MEMORY_HEAPS || memory.memoryTypeCount > VK_MAX_MEMORY_TYPES) {
    return false;
  }
  std::array<bool, VK_MAX_MEMORY_HEAPS> host_visible{};
  for (std::uint32_t index = 0U; index < memory.memoryTypeCount; ++index) {
    const auto& type = memory.memoryTypes[index];
    if (type.heapIndex < VK_MAX_MEMORY_HEAPS &&
        (type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0U) {
      host_visible[type.heapIndex] = true;
    }
  }
  *out_heap_count = memory.memoryHeapCount;
  *out_type_count = memory.memoryTypeCount;
  *out_device_local = 0U;
  *out_host_visible = 0U;
  for (std::uint32_t index = 0U; index < memory.memoryHeapCount; ++index) {
    const auto& heap = memory.memoryHeaps[index];
    if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0U) {
      if (!add_memory_bytes(out_device_local, heap.size)) {
        return false;
      }
    }
    if (host_visible[index]) {
      if (!add_memory_bytes(out_host_visible, heap.size)) {
        return false;
      }
    }
  }
  return true;
}

enum class SelectionResult : std::uint32_t {
  success = 0,
  no_device = 1,
  unsupported = 2,
};

SelectionResult select_profile_device(VkInstance instance,
                                      const mf_vulkan_capability_profile_v1& profile,
                                      VkPhysicalDevice* out_device) {
  std::uint32_t device_count = 0U;
  const auto enumerate_result = vkEnumeratePhysicalDevices(instance, &device_count, nullptr);
  if (enumerate_result != VK_SUCCESS || device_count == 0U) {
    return SelectionResult::no_device;
  }

  std::vector<VkPhysicalDevice> devices(device_count);
  if (vkEnumeratePhysicalDevices(instance, &device_count, devices.data()) != VK_SUCCESS) {
    return SelectionResult::no_device;
  }

  bool identity_match = false;
  for (const auto device : devices) {
    VkPhysicalDeviceIDProperties ids{};
    ids.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    VkPhysicalDeviceSubgroupProperties subgroup{};
    subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    subgroup.pNext = &ids;
    VkPhysicalDeviceProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties.pNext = &subgroup;
    vkGetPhysicalDeviceProperties2(device, &properties);

    if (properties.properties.vendorID != profile.vendor_id ||
        properties.properties.deviceID != profile.device_id || !nonzero_uuid(profile.device_uuid) ||
        std::memcmp(ids.deviceUUID, profile.device_uuid, VK_UUID_SIZE) != 0) {
      continue;
    }
    identity_match = true;

    VkPhysicalDeviceVulkan12Features features12{};
    features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features features13{};
    features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    features12.pNext = &features13;
    VkPhysicalDeviceFeatures2 features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features.pNext = &features12;
    vkGetPhysicalDeviceFeatures2(device, &features);

    if (properties.properties.apiVersion != profile.api_version ||
        properties.properties.driverVersion != profile.driver_version ||
        features12.timelineSemaphore == VK_FALSE || features13.synchronization2 == VK_FALSE ||
        features12.bufferDeviceAddress == VK_FALSE ||
        !compute_queue_matches(device, profile.queue_family_index, profile.queue_count) ||
        subgroup.subgroupSize != profile.subgroup_size_min ||
        subgroup.subgroupSize != profile.subgroup_size_max ||
        properties.properties.limits.maxComputeWorkGroupInvocations !=
            profile.max_compute_workgroup_invocations ||
        properties.properties.limits.maxComputeWorkGroupSize[0] !=
            profile.max_compute_workgroup_size[0] ||
        properties.properties.limits.maxComputeWorkGroupSize[1] !=
            profile.max_compute_workgroup_size[1] ||
        properties.properties.limits.maxComputeWorkGroupSize[2] !=
            profile.max_compute_workgroup_size[2] ||
        properties.properties.limits.maxStorageBufferRange != profile.max_storage_buffer_range ||
        properties.properties.limits.maxUniformBufferRange != profile.max_uniform_buffer_range) {
      continue;
    }

    std::uint32_t heap_count = 0U;
    std::uint32_t type_count = 0U;
    std::uint64_t device_local_bytes = 0U;
    std::uint64_t host_visible_bytes = 0U;
    if (!memory_totals(device, &heap_count, &type_count, &device_local_bytes,
                       &host_visible_bytes)) {
      continue;
    }
    const auto staging = device_local_bytes != 0U && host_visible_bytes != 0U
                             ? MF_VULKAN_MEMORY_TIER_STAGING
                             : UINT32_C(0);
    if (heap_count != profile.memory_heap_count || type_count != profile.memory_type_count ||
        device_local_bytes != profile.device_local_heap_bytes ||
        host_visible_bytes != profile.host_visible_heap_bytes ||
        (profile.memory_tier_flags & MF_VULKAN_MEMORY_TIER_STAGING) != staging) {
      continue;
    }
    *out_device = device;
    return SelectionResult::success;
  }

  return identity_match ? SelectionResult::unsupported : SelectionResult::no_device;
}

} // namespace

VulkanDeviceContext::~VulkanDeviceContext() noexcept { destroy_handles(); }

void VulkanDeviceContext::destroy_handles() noexcept {
  if (device_ != VK_NULL_HANDLE) {
    // All source-local buffers, pipelines, and command resources are owned by
    // callers, so context teardown must not invalidate them while the queue is
    // still executing. Device loss makes this wait return immediately.
    (void)vkDeviceWaitIdle(device_);
  }
  if (timeline_ != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) {
    vkDestroySemaphore(device_, timeline_, nullptr);
  }
  timeline_ = VK_NULL_HANDLE;
  if (device_ != VK_NULL_HANDLE) {
    vkDestroyDevice(device_, nullptr);
  }
  device_ = VK_NULL_HANDLE;
  queue_ = VK_NULL_HANDLE;
  physical_device_ = VK_NULL_HANDLE;
  queue_family_index_ = UINT32_MAX;
  queue_count_ = 0U;
  non_coherent_atom_size_ = 1U;
  if (instance_ != VK_NULL_HANDLE) {
    vkDestroyInstance(instance_, nullptr);
  }
  instance_ = VK_NULL_HANDLE;
  last_submitted_ = 0U;
  last_completed_ = 0U;
}

void VulkanDeviceContext::reset() noexcept {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  destroy_handles();
}

DeviceStatus VulkanDeviceContext::map_initialization_result(VkResult result) noexcept {
  switch (result) {
  case VK_SUCCESS:
    return DeviceStatus::success;
  case VK_ERROR_INCOMPATIBLE_DRIVER:
  case VK_ERROR_INITIALIZATION_FAILED:
    return DeviceStatus::no_device;
  case VK_ERROR_FEATURE_NOT_PRESENT:
    return DeviceStatus::unsupported_features;
  case VK_ERROR_OUT_OF_HOST_MEMORY:
  case VK_ERROR_OUT_OF_DEVICE_MEMORY:
    return DeviceStatus::busy;
  default:
    return DeviceStatus::initialization_failed;
  }
}

DeviceStatus VulkanDeviceContext::map_runtime_result(VkResult result) noexcept {
  switch (result) {
  case VK_SUCCESS:
    return DeviceStatus::success;
  case VK_TIMEOUT:
    return DeviceStatus::busy;
  case VK_ERROR_DEVICE_LOST:
    lost_ = true;
    return DeviceStatus::device_lost;
  case VK_ERROR_OUT_OF_HOST_MEMORY:
  case VK_ERROR_OUT_OF_DEVICE_MEMORY:
    return DeviceStatus::busy;
  default:
    return DeviceStatus::initialization_failed;
  }
}

DeviceStatus
VulkanDeviceContext::initialize(const mf_vulkan_capability_profile_v1& profile) noexcept {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (generation_ == 0U || !valid_capability_profile(profile)) {
    return DeviceStatus::invalid_argument;
  }
  if (lost_) {
    return DeviceStatus::device_lost;
  }
  if (ready()) {
    return DeviceStatus::busy;
  }
  destroy_handles();

  try {
    std::uint32_t loader_api_version = VK_API_VERSION_1_0;
    const auto loader_result = vkEnumerateInstanceVersion(&loader_api_version);
    if (loader_result != VK_SUCCESS) {
      const auto status = map_initialization_result(loader_result);
      return status == DeviceStatus::success ? DeviceStatus::initialization_failed : status;
    }
    if (loader_api_version < VK_API_VERSION_1_3) {
      return DeviceStatus::unsupported_features;
    }

    VkApplicationInfo application{};
    application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application.pApplicationName = "MetaFlux Vulkan backend";
    application.applicationVersion = 1U;
    application.pEngineName = "MetaFlux";
    application.engineVersion = 1U;
    application.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo instance_info{};
    instance_info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance_info.pApplicationInfo = &application;
    const auto instance_result = vkCreateInstance(&instance_info, nullptr, &instance_);
    const auto instance_status = map_initialization_result(instance_result);
    if (instance_status != DeviceStatus::success) {
      destroy_handles();
      return instance_status;
    }

    const auto selection = select_profile_device(instance_, profile, &physical_device_);
    if (selection != SelectionResult::success) {
      const auto status = selection == SelectionResult::no_device
                              ? DeviceStatus::no_device
                              : DeviceStatus::unsupported_features;
      destroy_handles();
      return status;
    }
    queue_family_index_ = profile.queue_family_index;
    VkPhysicalDeviceProperties selected_properties{};
    vkGetPhysicalDeviceProperties(physical_device_, &selected_properties);
    non_coherent_atom_size_ =
        std::max<VkDeviceSize>(selected_properties.limits.nonCoherentAtomSize, 1U);

    std::vector<float> queue_priorities(profile.queue_count, 1.0F);
    VkDeviceQueueCreateInfo queue_info{};
    queue_info.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue_info.queueFamilyIndex = queue_family_index_;
    queue_info.queueCount = profile.queue_count;
    queue_info.pQueuePriorities = queue_priorities.data();

    VkPhysicalDeviceVulkan13Features enabled13{};
    enabled13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    enabled13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceVulkan12Features enabled12{};
    enabled12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    enabled12.pNext = &enabled13;
    enabled12.timelineSemaphore = VK_TRUE;
    enabled12.bufferDeviceAddress = VK_TRUE;
    // Lowered kernels reach for wider arithmetic (f64 divide/sqrt double
    // paths, the expf double algorithm, and 16-bit storage for half/short
    // buffers), so every required feature is queried and enabled up front
    // where the adapter provides it.
    VkPhysicalDevice16BitStorageFeatures enabled16{};
    enabled16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDeviceShaderFloat16Int8Features enabled_float16{};
    enabled_float16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    enabled12.pNext = &enabled16;
    enabled16.pNext = &enabled_float16;
    enabled_float16.pNext = &enabled13;
    VkPhysicalDeviceVulkan12Features queried12{};
    queried12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features queried13{};
    queried13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    queried12.pNext = &queried13;
    VkPhysicalDevice16BitStorageFeatures queried16{};
    queried16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    VkPhysicalDeviceShaderFloat16Int8Features queried_float16{};
    queried_float16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES;
    queried12.pNext = &queried16;
    queried16.pNext = &queried_float16;
    queried_float16.pNext = &queried13;
    // Cooperative matrix (RDNA3 WMMA) is opt-in through its device extension;
    // enable it only when the adapter exposes both the extension and the
    // feature so unsupported drivers see an unchanged device definition.
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR queried_coopmat{};
    queried_coopmat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    bool coopmat_available = false;
    {
      std::uint32_t extension_count = 0U;
      if (vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &extension_count,
                                               nullptr) == VK_SUCCESS &&
          extension_count > 0U) {
        std::vector<VkExtensionProperties> extensions(extension_count);
        if (vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &extension_count,
                                                 extensions.data()) == VK_SUCCESS) {
          coopmat_available =
              std::any_of(extensions.begin(), extensions.end(),
                          [](const VkExtensionProperties& entry) {
                            return std::strcmp(entry.extensionName,
                                               "VK_KHR_cooperative_matrix") == 0;
                          });
        }
      }
    }
    queried_float16.pNext = &queried_coopmat;
    queried_coopmat.pNext = &queried13;
    VkPhysicalDeviceFeatures2 queried{};
    queried.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    queried.pNext = &queried12;
    vkGetPhysicalDeviceFeatures2(physical_device_, &queried);
    const bool enable_coopmat = coopmat_available && queried_coopmat.cooperativeMatrix == VK_TRUE;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR enabled_coopmat{};
    enabled_coopmat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    if (enable_coopmat) {
      enabled_coopmat.cooperativeMatrix = VK_TRUE;
      enabled_float16.pNext = &enabled_coopmat;
      enabled_coopmat.pNext = &enabled13;
    }
    enabled12.bufferDeviceAddress = queried12.bufferDeviceAddress;
    enabled16.storageBuffer16BitAccess = queried16.storageBuffer16BitAccess;
    enabled_float16.shaderFloat16 = queried_float16.shaderFloat16;
    VkPhysicalDeviceFeatures enabled_core{};
    enabled_core.shaderInt16 = queried.features.shaderInt16;
    enabled_core.shaderInt64 = queried.features.shaderInt64;
    enabled_core.shaderFloat64 = queried.features.shaderFloat64;

    VkDeviceCreateInfo device_info{};
    device_info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    device_info.pNext = &enabled12;
    device_info.pEnabledFeatures = &enabled_core;
    device_info.queueCreateInfoCount = 1U;
    device_info.pQueueCreateInfos = &queue_info;
    static const char* const kEnabledCooperativeMatrixExtension[] = {"VK_KHR_cooperative_matrix"};
    if (enable_coopmat) {
      device_info.enabledExtensionCount = 1U;
      device_info.ppEnabledExtensionNames = kEnabledCooperativeMatrixExtension;
    }
    const auto device_result = vkCreateDevice(physical_device_, &device_info, nullptr, &device_);
    const auto device_status = map_initialization_result(device_result);
    if (device_status != DeviceStatus::success) {
      destroy_handles();
      return device_status;
    }
    vkGetDeviceQueue(device_, queue_family_index_, 0U, &queue_);
    if (queue_ == VK_NULL_HANDLE) {
      destroy_handles();
      return DeviceStatus::initialization_failed;
    }
    queue_count_ = profile.queue_count;

    VkSemaphoreTypeCreateInfo type_info{};
    type_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type_info.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type_info.initialValue = 0U;
    VkSemaphoreCreateInfo semaphore_info{};
    semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    semaphore_info.pNext = &type_info;
    const auto semaphore_result = vkCreateSemaphore(device_, &semaphore_info, nullptr, &timeline_);
    const auto semaphore_status = map_initialization_result(semaphore_result);
    if (semaphore_status != DeviceStatus::success) {
      destroy_handles();
      return semaphore_status;
    }
    return DeviceStatus::success;
  } catch (...) {
    destroy_handles();
    return DeviceStatus::initialization_failed;
  }
}

DeviceStatus VulkanDeviceContext::submit_signal(std::uint64_t generation,
                                                std::uint64_t value) noexcept {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (generation == 0U) {
    return DeviceStatus::invalid_argument;
  }
  if (generation != generation_) {
    return DeviceStatus::stale_generation;
  }
  if (lost_) {
    return DeviceStatus::device_lost;
  }
  if (!ready()) {
    return DeviceStatus::not_ready;
  }
  if (value == 0U || value == std::numeric_limits<std::uint64_t>::max() ||
      value <= last_submitted_ || value <= last_completed_) {
    return DeviceStatus::invalid_timeline;
  }

  VkSemaphoreSubmitInfo signal_info{};
  signal_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
  signal_info.semaphore = timeline_;
  signal_info.value = value;
  signal_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkSubmitInfo2 submit_info{};
  submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
  submit_info.signalSemaphoreInfoCount = 1U;
  submit_info.pSignalSemaphoreInfos = &signal_info;
  const auto result = vkQueueSubmit2(queue_, 1U, &submit_info, VK_NULL_HANDLE);
  const auto status = map_runtime_result(result);
  if (status == DeviceStatus::success) {
    last_submitted_ = value;
  }
  return status;
}

DeviceStatus VulkanDeviceContext::submit_commands(std::uint64_t generation,
                                                  VkCommandBuffer command_buffer,
                                                  std::uint64_t wait_value,
                                                  std::uint64_t signal_value) noexcept {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (generation == 0U || command_buffer == VK_NULL_HANDLE) {
    return DeviceStatus::invalid_argument;
  }
  if (generation != generation_) {
    return DeviceStatus::stale_generation;
  }
  if (lost_) {
    return DeviceStatus::device_lost;
  }
  if (!ready()) {
    return DeviceStatus::not_ready;
  }
  if (signal_value == 0U || signal_value == std::numeric_limits<std::uint64_t>::max() ||
      signal_value <= last_submitted_ || signal_value <= last_completed_ ||
      wait_value >= signal_value || wait_value > last_submitted_) {
    return DeviceStatus::invalid_timeline;
  }

  VkCommandBufferSubmitInfo command_info{};
  command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
  command_info.commandBuffer = command_buffer;
  VkSemaphoreSubmitInfo wait_info{};
  wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
  wait_info.semaphore = timeline_;
  wait_info.value = wait_value;
  wait_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkSemaphoreSubmitInfo signal_info{};
  signal_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
  signal_info.semaphore = timeline_;
  signal_info.value = signal_value;
  signal_info.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkSubmitInfo2 submit_info{};
  submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
  submit_info.waitSemaphoreInfoCount = wait_value == 0U ? 0U : 1U;
  submit_info.pWaitSemaphoreInfos = wait_value == 0U ? nullptr : &wait_info;
  submit_info.commandBufferInfoCount = 1U;
  submit_info.pCommandBufferInfos = &command_info;
  submit_info.signalSemaphoreInfoCount = 1U;
  submit_info.pSignalSemaphoreInfos = &signal_info;
  const auto status = map_runtime_result(vkQueueSubmit2(queue_, 1U, &submit_info, VK_NULL_HANDLE));
  if (status == DeviceStatus::success) {
    last_submitted_ = signal_value;
  }
  return status;
}

DeviceStatus VulkanDeviceContext::wait(std::uint64_t generation, std::uint64_t value,
                                       std::uint64_t timeout_ns) noexcept {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (generation == 0U) {
    return DeviceStatus::invalid_argument;
  }
  if (generation != generation_) {
    return DeviceStatus::stale_generation;
  }
  if (lost_) {
    return DeviceStatus::device_lost;
  }
  if (!ready()) {
    return DeviceStatus::not_ready;
  }
  if (value == 0U || value > last_submitted_) {
    return DeviceStatus::invalid_timeline;
  }
  if (value <= last_completed_) {
    return DeviceStatus::success;
  }

  VkSemaphoreWaitInfo wait_info{};
  wait_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
  wait_info.semaphoreCount = 1U;
  wait_info.pSemaphores = &timeline_;
  wait_info.pValues = &value;
  const auto status = map_runtime_result(vkWaitSemaphores(device_, &wait_info, timeout_ns));
  if (status == DeviceStatus::success) {
    last_completed_ = std::max(last_completed_, value);
  }
  return status;
}

DeviceStatus VulkanDeviceContext::poll(std::uint64_t generation,
                                       std::uint64_t* out_value) noexcept {
  std::lock_guard<std::recursive_mutex> lock(mutex_);
  if (out_value == nullptr || generation == 0U) {
    return DeviceStatus::invalid_argument;
  }
  if (generation != generation_) {
    return DeviceStatus::stale_generation;
  }
  if (lost_) {
    return DeviceStatus::device_lost;
  }
  if (!ready()) {
    return DeviceStatus::not_ready;
  }

  std::uint64_t observed = 0U;
  const auto status = map_runtime_result(vkGetSemaphoreCounterValue(device_, timeline_, &observed));
  if (status != DeviceStatus::success) {
    return status;
  }
  if (observed > last_submitted_) {
    return DeviceStatus::invalid_timeline;
  }
  last_completed_ = std::max(last_completed_, observed);
  *out_value = last_completed_;
  return DeviceStatus::success;
}

const char* device_status_string(DeviceStatus status) noexcept {
  switch (status) {
  case DeviceStatus::success:
    return "success";
  case DeviceStatus::invalid_argument:
    return "invalid-argument";
  case DeviceStatus::stale_generation:
    return "stale-generation";
  case DeviceStatus::no_device:
    return "no-device";
  case DeviceStatus::unsupported_features:
    return "unsupported-features";
  case DeviceStatus::initialization_failed:
    return "initialization-failed";
  case DeviceStatus::not_ready:
    return "not-ready";
  case DeviceStatus::busy:
    return "busy";
  case DeviceStatus::invalid_timeline:
    return "invalid-timeline";
  case DeviceStatus::device_lost:
    return "device-lost";
  }
  return "unknown";
}

} // namespace metaflux::backend::vulkan
