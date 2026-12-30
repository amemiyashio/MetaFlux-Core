#include "vk_loader.hpp"

#include <dlfcn.h>

#include <cstdlib>

namespace metaflux::platform::vulkan_uni {
namespace {

template <typename Fn>
bool load_global(PFN_vkGetInstanceProcAddr gpa, const char* name, Fn& out) noexcept {
  out = reinterpret_cast<Fn>(gpa(VK_NULL_HANDLE, name));
  return out != nullptr;
}

template <typename Fn>
bool load_inst(PFN_vkGetInstanceProcAddr gpa, VkInstance inst, const char* name, Fn& out) noexcept {
  out = reinterpret_cast<Fn>(gpa(inst, name));
  return out != nullptr;
}

template <typename Fn>
bool load_dev(PFN_vkGetDeviceProcAddr gdpa, VkDevice dev, const char* name, Fn& out) noexcept {
  out = reinterpret_cast<Fn>(gdpa(dev, name));
  return out != nullptr;
}

} // namespace

VkLoader::~VkLoader() noexcept {
  if (dl_handle_ != nullptr) {
    dlclose(dl_handle_);
    dl_handle_ = nullptr;
  }
}

bool VkLoader::open(std::string* out_error) noexcept {
  if (dl_handle_ != nullptr) {
    return true;
  }

  const char* override_path = std::getenv("METAFLUX_VULKAN_UNI_LOADER");
  if (override_path != nullptr && override_path[0] != '\0') {
    dl_handle_ = dlopen(override_path, RTLD_NOW | RTLD_LOCAL);
  } else {
    dl_handle_ = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (dl_handle_ == nullptr) {
      dl_handle_ = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    }
  }
  if (dl_handle_ == nullptr) {
    if (out_error != nullptr) {
      const char* err = dlerror();
      *out_error = err != nullptr ? err : "failed to dlopen libvulkan.so.1";
    }
    return false;
  }

  get_instance_proc_addr =
      reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(dl_handle_, "vkGetInstanceProcAddr"));
  if (get_instance_proc_addr == nullptr) {
    if (out_error != nullptr) {
      *out_error = "vkGetInstanceProcAddr symbol missing from Vulkan loader";
    }
    dlclose(dl_handle_);
    dl_handle_ = nullptr;
    return false;
  }

  // vkEnumerateInstanceVersion is Vulkan 1.1+ (required for 1.3+).
  if (!load_global(get_instance_proc_addr, "vkEnumerateInstanceVersion",
                   enumerate_instance_version) ||
      !load_global(get_instance_proc_addr, "vkCreateInstance", create_instance)) {
    if (out_error != nullptr) {
      *out_error = "Vulkan 1.1+ global entry points unavailable";
    }
    dlclose(dl_handle_);
    dl_handle_ = nullptr;
    return false;
  }
  (void)load_global(get_instance_proc_addr, "vkEnumerateInstanceLayerProperties",
                    enumerate_instance_layer_properties);
  (void)load_global(get_instance_proc_addr, "vkEnumerateInstanceExtensionProperties",
                    enumerate_instance_extension_properties);
  return true;
}

bool VkLoader::load_instance_dispatch(VkInstance instance, VkInstanceDispatch& out) const noexcept {
  if (get_instance_proc_addr == nullptr || instance == VK_NULL_HANDLE) {
    return false;
  }
  out = {};
  const bool ok =
      load_inst(get_instance_proc_addr, instance, "vkDestroyInstance", out.destroy_instance) &&
      load_inst(get_instance_proc_addr, instance, "vkEnumeratePhysicalDevices",
                out.enumerate_physical_devices) &&
      load_inst(get_instance_proc_addr, instance, "vkGetPhysicalDeviceProperties",
                out.get_physical_device_properties) &&
      load_inst(get_instance_proc_addr, instance, "vkGetPhysicalDeviceProperties2",
                out.get_physical_device_properties2) &&
      load_inst(get_instance_proc_addr, instance, "vkGetPhysicalDeviceFeatures2",
                out.get_physical_device_features2) &&
      load_inst(get_instance_proc_addr, instance, "vkGetPhysicalDeviceMemoryProperties",
                out.get_physical_device_memory_properties) &&
      load_inst(get_instance_proc_addr, instance, "vkGetPhysicalDeviceQueueFamilyProperties",
                out.get_physical_device_queue_family_properties) &&
      load_inst(get_instance_proc_addr, instance, "vkEnumerateDeviceExtensionProperties",
                out.enumerate_device_extension_properties) &&
      load_inst(get_instance_proc_addr, instance, "vkCreateDevice", out.create_device) &&
      load_inst(get_instance_proc_addr, instance, "vkGetDeviceProcAddr", out.get_device_proc_addr);

  // Optional KHR cooperative matrix query.
  (void)load_inst(get_instance_proc_addr, instance,
                  "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR",
                  out.get_physical_device_coopmat_properties_khr);
  return ok;
}

bool VkLoader::load_device_dispatch(const VkInstanceDispatch& idisp, VkDevice device,
                                    bool has_push_descriptor, bool has_ext_host_memory,
                                    bool has_ext_memory_fd, bool has_buffer_marker,
                                    VkDeviceDispatch& out) const noexcept {
  if (idisp.get_device_proc_addr == nullptr || device == VK_NULL_HANDLE) {
    return false;
  }
  out = {};
  auto gdpa = idisp.get_device_proc_addr;
  const bool ok =
      load_dev(gdpa, device, "vkDestroyDevice", out.destroy_device) &&
      load_dev(gdpa, device, "vkDeviceWaitIdle", out.device_wait_idle) &&
      load_dev(gdpa, device, "vkGetDeviceQueue", out.get_device_queue) &&
      load_dev(gdpa, device, "vkQueueSubmit2", out.queue_submit2) &&
      load_dev(gdpa, device, "vkQueueWaitIdle", out.queue_wait_idle) &&
      load_dev(gdpa, device, "vkCreateBuffer", out.create_buffer) &&
      load_dev(gdpa, device, "vkDestroyBuffer", out.destroy_buffer) &&
      load_dev(gdpa, device, "vkGetBufferMemoryRequirements", out.get_buffer_memory_requirements) &&
      load_dev(gdpa, device, "vkGetBufferDeviceAddress", out.get_buffer_device_address) &&
      load_dev(gdpa, device, "vkAllocateMemory", out.allocate_memory) &&
      load_dev(gdpa, device, "vkFreeMemory", out.free_memory) &&
      load_dev(gdpa, device, "vkBindBufferMemory", out.bind_buffer_memory) &&
      load_dev(gdpa, device, "vkMapMemory", out.map_memory) &&
      load_dev(gdpa, device, "vkUnmapMemory", out.unmap_memory) &&
      load_dev(gdpa, device, "vkFlushMappedMemoryRanges", out.flush_mapped_memory_ranges) &&
      load_dev(gdpa, device, "vkInvalidateMappedMemoryRanges",
               out.invalidate_mapped_memory_ranges) &&
      load_dev(gdpa, device, "vkCreateCommandPool", out.create_command_pool) &&
      load_dev(gdpa, device, "vkDestroyCommandPool", out.destroy_command_pool) &&
      load_dev(gdpa, device, "vkAllocateCommandBuffers", out.allocate_command_buffers) &&
      load_dev(gdpa, device, "vkFreeCommandBuffers", out.free_command_buffers) &&
      load_dev(gdpa, device, "vkResetCommandBuffer", out.reset_command_buffer) &&
      load_dev(gdpa, device, "vkBeginCommandBuffer", out.begin_command_buffer) &&
      load_dev(gdpa, device, "vkEndCommandBuffer", out.end_command_buffer) &&
      load_dev(gdpa, device, "vkCreateSemaphore", out.create_semaphore) &&
      load_dev(gdpa, device, "vkDestroySemaphore", out.destroy_semaphore) &&
      load_dev(gdpa, device, "vkGetSemaphoreCounterValue", out.get_semaphore_counter_value) &&
      load_dev(gdpa, device, "vkWaitSemaphores", out.wait_semaphores) &&
      load_dev(gdpa, device, "vkCreateShaderModule", out.create_shader_module) &&
      load_dev(gdpa, device, "vkDestroyShaderModule", out.destroy_shader_module) &&
      load_dev(gdpa, device, "vkCreateDescriptorSetLayout", out.create_descriptor_set_layout) &&
      load_dev(gdpa, device, "vkDestroyDescriptorSetLayout", out.destroy_descriptor_set_layout) &&
      load_dev(gdpa, device, "vkCreatePipelineLayout", out.create_pipeline_layout) &&
      load_dev(gdpa, device, "vkDestroyPipelineLayout", out.destroy_pipeline_layout) &&
      load_dev(gdpa, device, "vkCreatePipelineCache", out.create_pipeline_cache) &&
      load_dev(gdpa, device, "vkDestroyPipelineCache", out.destroy_pipeline_cache) &&
      load_dev(gdpa, device, "vkGetPipelineCacheData", out.get_pipeline_cache_data) &&
      load_dev(gdpa, device, "vkCreateComputePipelines", out.create_compute_pipelines) &&
      load_dev(gdpa, device, "vkDestroyPipeline", out.destroy_pipeline) &&
      load_dev(gdpa, device, "vkCreateDescriptorPool", out.create_descriptor_pool) &&
      load_dev(gdpa, device, "vkDestroyDescriptorPool", out.destroy_descriptor_pool) &&
      load_dev(gdpa, device, "vkResetDescriptorPool", out.reset_descriptor_pool) &&
      load_dev(gdpa, device, "vkAllocateDescriptorSets", out.allocate_descriptor_sets) &&
      load_dev(gdpa, device, "vkUpdateDescriptorSets", out.update_descriptor_sets) &&
      load_dev(gdpa, device, "vkCmdBindPipeline", out.cmd_bind_pipeline) &&
      load_dev(gdpa, device, "vkCmdBindDescriptorSets", out.cmd_bind_descriptor_sets) &&
      load_dev(gdpa, device, "vkCmdPushConstants", out.cmd_push_constants) &&
      load_dev(gdpa, device, "vkCmdDispatch", out.cmd_dispatch) &&
      load_dev(gdpa, device, "vkCmdCopyBuffer", out.cmd_copy_buffer) &&
      load_dev(gdpa, device, "vkCmdFillBuffer", out.cmd_fill_buffer) &&
      load_dev(gdpa, device, "vkCmdPipelineBarrier2", out.cmd_pipeline_barrier2) &&
      load_dev(gdpa, device, "vkCreateQueryPool", out.create_query_pool) &&
      load_dev(gdpa, device, "vkDestroyQueryPool", out.destroy_query_pool) &&
      load_dev(gdpa, device, "vkCmdResetQueryPool", out.cmd_reset_query_pool) &&
      load_dev(gdpa, device, "vkCmdWriteTimestamp2", out.cmd_write_timestamp2) &&
      load_dev(gdpa, device, "vkGetQueryPoolResults", out.get_query_pool_results);

  if (ok && has_push_descriptor) {
    (void)load_dev(gdpa, device, "vkCmdPushDescriptorSetKHR", out.cmd_push_descriptor_set_khr);
  }
  if (ok && has_ext_host_memory) {
    (void)load_dev(gdpa, device, "vkGetMemoryHostPointerPropertiesEXT",
                   out.get_memory_host_pointer_properties_ext);
  }
  if (ok && has_ext_memory_fd) {
    (void)load_dev(gdpa, device, "vkGetMemoryFdKHR", out.get_memory_fd_khr);
  }
  if (ok && has_buffer_marker) {
    (void)load_dev(gdpa, device, "vkCmdWriteBufferMarker2AMD", out.cmd_write_buffer_marker2_amd);
  }
  return ok;
}

} // namespace metaflux::platform::vulkan_uni
