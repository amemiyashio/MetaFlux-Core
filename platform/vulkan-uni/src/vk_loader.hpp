#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <memory>
#include <string>

namespace metaflux::platform::vulkan_uni {

struct VkInstanceDispatch {
  PFN_vkDestroyInstance destroy_instance = nullptr;
  PFN_vkEnumeratePhysicalDevices enumerate_physical_devices = nullptr;
  PFN_vkGetPhysicalDeviceProperties get_physical_device_properties = nullptr;
  PFN_vkGetPhysicalDeviceProperties2 get_physical_device_properties2 = nullptr;
  PFN_vkGetPhysicalDeviceFeatures2 get_physical_device_features2 = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties get_physical_device_memory_properties = nullptr;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties get_physical_device_queue_family_properties =
      nullptr;
  PFN_vkEnumerateDeviceExtensionProperties enumerate_device_extension_properties = nullptr;
  PFN_vkCreateDevice create_device = nullptr;
  PFN_vkGetDeviceProcAddr get_device_proc_addr = nullptr;
  PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR
      get_physical_device_coopmat_properties_khr = nullptr;
};

struct VkDeviceDispatch {
  PFN_vkDestroyDevice destroy_device = nullptr;
  PFN_vkDeviceWaitIdle device_wait_idle = nullptr;
  PFN_vkGetDeviceQueue get_device_queue = nullptr;
  PFN_vkQueueSubmit2 queue_submit2 = nullptr;
  PFN_vkQueueWaitIdle queue_wait_idle = nullptr;

  PFN_vkCreateBuffer create_buffer = nullptr;
  PFN_vkDestroyBuffer destroy_buffer = nullptr;
  PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements = nullptr;
  PFN_vkGetBufferDeviceAddress get_buffer_device_address = nullptr;
  PFN_vkAllocateMemory allocate_memory = nullptr;
  PFN_vkFreeMemory free_memory = nullptr;
  PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
  PFN_vkMapMemory map_memory = nullptr;
  PFN_vkUnmapMemory unmap_memory = nullptr;
  PFN_vkFlushMappedMemoryRanges flush_mapped_memory_ranges = nullptr;
  PFN_vkInvalidateMappedMemoryRanges invalidate_mapped_memory_ranges = nullptr;

  PFN_vkCreateCommandPool create_command_pool = nullptr;
  PFN_vkDestroyCommandPool destroy_command_pool = nullptr;
  PFN_vkAllocateCommandBuffers allocate_command_buffers = nullptr;
  PFN_vkFreeCommandBuffers free_command_buffers = nullptr;
  PFN_vkResetCommandBuffer reset_command_buffer = nullptr;
  PFN_vkBeginCommandBuffer begin_command_buffer = nullptr;
  PFN_vkEndCommandBuffer end_command_buffer = nullptr;

  PFN_vkCreateSemaphore create_semaphore = nullptr;
  PFN_vkDestroySemaphore destroy_semaphore = nullptr;
  PFN_vkGetSemaphoreCounterValue get_semaphore_counter_value = nullptr;
  PFN_vkWaitSemaphores wait_semaphores = nullptr;

  PFN_vkCreateShaderModule create_shader_module = nullptr;
  PFN_vkDestroyShaderModule destroy_shader_module = nullptr;
  PFN_vkCreateDescriptorSetLayout create_descriptor_set_layout = nullptr;
  PFN_vkDestroyDescriptorSetLayout destroy_descriptor_set_layout = nullptr;
  PFN_vkCreatePipelineLayout create_pipeline_layout = nullptr;
  PFN_vkDestroyPipelineLayout destroy_pipeline_layout = nullptr;
  PFN_vkCreatePipelineCache create_pipeline_cache = nullptr;
  PFN_vkDestroyPipelineCache destroy_pipeline_cache = nullptr;
  PFN_vkGetPipelineCacheData get_pipeline_cache_data = nullptr;
  PFN_vkCreateComputePipelines create_compute_pipelines = nullptr;
  PFN_vkDestroyPipeline destroy_pipeline = nullptr;

  PFN_vkCreateDescriptorPool create_descriptor_pool = nullptr;
  PFN_vkDestroyDescriptorPool destroy_descriptor_pool = nullptr;
  PFN_vkResetDescriptorPool reset_descriptor_pool = nullptr;
  PFN_vkAllocateDescriptorSets allocate_descriptor_sets = nullptr;
  PFN_vkUpdateDescriptorSets update_descriptor_sets = nullptr;

  PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
  PFN_vkCmdBindDescriptorSets cmd_bind_descriptor_sets = nullptr;
  PFN_vkCmdPushConstants cmd_push_constants = nullptr;
  PFN_vkCmdDispatch cmd_dispatch = nullptr;
  PFN_vkCmdCopyBuffer cmd_copy_buffer = nullptr;
  PFN_vkCmdFillBuffer cmd_fill_buffer = nullptr;
  PFN_vkCmdPipelineBarrier2 cmd_pipeline_barrier2 = nullptr;

  // Core Vulkan 1.0/1.3 hardware timestamp query pool functions
  PFN_vkCreateQueryPool create_query_pool = nullptr;
  PFN_vkDestroyQueryPool destroy_query_pool = nullptr;
  PFN_vkCmdResetQueryPool cmd_reset_query_pool = nullptr;
  PFN_vkCmdWriteTimestamp2 cmd_write_timestamp2 = nullptr;
  PFN_vkGetQueryPoolResults get_query_pool_results = nullptr;

  // Optional VK_KHR_push_descriptor
  PFN_vkCmdPushDescriptorSetKHR cmd_push_descriptor_set_khr = nullptr;
  // Optional VK_EXT_external_memory_host
  PFN_vkGetMemoryHostPointerPropertiesEXT get_memory_host_pointer_properties_ext = nullptr;
  // Optional VK_KHR_external_memory_fd
  PFN_vkGetMemoryFdKHR get_memory_fd_khr = nullptr;
  // Optional VK_AMD_buffer_marker (Synchronization2 EOP hardware marker write)
  PFN_vkCmdWriteBufferMarker2AMD cmd_write_buffer_marker2_amd = nullptr;
};

class VkLoader final {
public:
  VkLoader() = default;
  ~VkLoader() noexcept;

  VkLoader(const VkLoader&) = delete;
  VkLoader& operator=(const VkLoader&) = delete;

  [[nodiscard]] bool open(std::string* out_error = nullptr) noexcept;
  [[nodiscard]] bool is_open() const noexcept { return dl_handle_ != nullptr; }

  PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
  PFN_vkEnumerateInstanceVersion enumerate_instance_version = nullptr;
  PFN_vkCreateInstance create_instance = nullptr;
  PFN_vkEnumerateInstanceLayerProperties enumerate_instance_layer_properties = nullptr;
  PFN_vkEnumerateInstanceExtensionProperties enumerate_instance_extension_properties = nullptr;

  [[nodiscard]] bool load_instance_dispatch(VkInstance instance,
                                            VkInstanceDispatch& out) const noexcept;
  [[nodiscard]] bool load_device_dispatch(const VkInstanceDispatch& idisp, VkDevice device,
                                          bool has_push_descriptor, bool has_ext_host_memory,
                                          bool has_ext_memory_fd, bool has_buffer_marker,
                                          VkDeviceDispatch& out) const noexcept;

private:
  void* dl_handle_ = nullptr;
};

} // namespace metaflux::platform::vulkan_uni
