#pragma once

#include "metaflux/contracts/hal/api.h"
#include "vk_loader.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace metaflux::platform::vulkan_uni {

constexpr std::uint32_t kMaxSsboBindings = 16U;
constexpr std::uint32_t kMaxPushConstantBytes = 256U;
constexpr std::uint32_t kMaxDeviceQueues = 4U;

struct PhysicalDeviceInfo {
  VkPhysicalDevice handle = VK_NULL_HANDLE;
  std::string name;
  std::array<std::uint8_t, VK_UUID_SIZE> device_uuid{};
  std::array<std::uint8_t, VK_UUID_SIZE> pipeline_cache_uuid{};
  mf_backend_vulkan_uni_device_caps_v1 caps{};

  std::uint32_t compute_family_index = UINT32_MAX;
  std::uint32_t compute_queue_count = 0U;
  std::uint32_t transfer_family_index = UINT32_MAX;
  std::uint32_t transfer_queue_count = 0U;
  float timestamp_period = 0.0F;
  std::uint32_t compute_timestamp_valid_bits = 0U;
  std::uint32_t transfer_timestamp_valid_bits = 0U;

  VkDeviceSize non_coherent_atom_size = 1U;
  VkDeviceSize min_storage_buffer_offset_alignment = 256U;
  VkDeviceSize min_imported_host_pointer_alignment = 4096U;
  std::array<std::uint32_t, 3> max_compute_workgroup_count{65535U, 65535U, 65535U};
  VkPhysicalDeviceMemoryProperties memory_properties{};

  std::uint32_t rebar_mem_type = UINT32_MAX;
  VkMemoryPropertyFlags rebar_mem_flags = 0U;
  std::uint32_t device_local_mem_type = UINT32_MAX;
  VkMemoryPropertyFlags device_local_mem_flags = 0U;
  std::uint32_t staging_upload_mem_type = UINT32_MAX;
  VkMemoryPropertyFlags staging_upload_mem_flags = 0U;
  std::uint32_t staging_readback_mem_type = UINT32_MAX;
  VkMemoryPropertyFlags staging_readback_mem_flags = 0U;

  // Feature flags queried from physical device
  bool feat_shader_int16 = false;
  bool feat_shader_int64 = false;
  bool feat_shader_float64 = false;
  bool feat_storage_16bit = false;
  bool feat_uniform_storage_16bit = false;
  bool feat_storage_8bit = false;
  bool feat_uniform_storage_8bit = false;
  bool feat_shader_float16 = false;
  bool feat_shader_int8 = false;
  bool feat_scalar_block_layout = false;
  bool feat_vulkan_memory_model = false;
  bool feat_vulkan_memory_model_device_scope = false;
  bool feat_subgroup_size_control = false;
  bool feat_compute_full_subgroups = false;
  bool feat_integer_dot_product = false;
  bool feat_coopmat = false;
  bool feat_push_descriptor = false;
  bool feat_ext_host_memory = false;
  bool feat_ext_memory_fd = false;
  bool feat_buffer_marker = false;

  // Optional Linux DRM / PCI bus identity for exact model-scoped power control
  bool has_drm_props = false;
  std::int32_t drm_render_minor = -1;
  std::int32_t drm_primary_minor = -1;
  bool has_pci_bus_info = false;
  std::uint32_t pci_domain = 0U;
  std::uint32_t pci_bus = 0U;
  std::uint32_t pci_device = 0U;
  std::uint32_t pci_function = 0U;
};

class UniInstance final {
public:
  UniInstance() = default;
  ~UniInstance() noexcept;

  UniInstance(const UniInstance&) = delete;
  UniInstance& operator=(const UniInstance&) = delete;

  [[nodiscard]] bool initialize(std::string* out_error = nullptr) noexcept;

  [[nodiscard]] const VkLoader& loader() const noexcept { return *loader_; }
  [[nodiscard]] const VkInstanceDispatch& idisp() const noexcept { return idisp_; }
  [[nodiscard]] VkInstance handle() const noexcept { return instance_; }
  [[nodiscard]] const std::vector<PhysicalDeviceInfo>& devices() const noexcept { return devices_; }

private:
  void enumerate_and_rank_devices() noexcept;

  std::shared_ptr<VkLoader> loader_;
  VkInstance instance_ = VK_NULL_HANDLE;
  VkInstanceDispatch idisp_{};
  std::vector<PhysicalDeviceInfo> devices_;
};

class UniDevice final {
public:
  UniDevice(std::shared_ptr<UniInstance> instance, std::uint32_t device_index);
  ~UniDevice() noexcept;

  UniDevice(const UniDevice&) = delete;
  UniDevice& operator=(const UniDevice&) = delete;

  [[nodiscard]] mf_backend_status_v1 initialize() noexcept;

  [[nodiscard]] const PhysicalDeviceInfo& info() const noexcept { return info_; }
  [[nodiscard]] std::uint32_t device_index() const noexcept { return device_index_; }
  [[nodiscard]] VkDevice handle() const noexcept { return device_; }
  [[nodiscard]] const VkDeviceDispatch& ddisp() const noexcept { return ddisp_; }

  [[nodiscard]] VkQueue acquire_compute_queue(std::uint32_t* out_queue_index) noexcept;
  [[nodiscard]] std::mutex& queue_submit_mutex(std::uint32_t queue_index) noexcept;
  [[nodiscard]] VkQueue transfer_queue() const noexcept { return transfer_queue_; }
  [[nodiscard]] std::mutex& transfer_submit_mutex() noexcept { return transfer_mutex_; }
  [[nodiscard]] bool has_dedicated_transfer_queue() const noexcept {
    return transfer_queue_ != VK_NULL_HANDLE;
  }

  [[nodiscard]] VkPipelineCache pipeline_cache() const noexcept { return pipeline_cache_; }
  [[nodiscard]] VkPipelineLayout bda_pipeline_layout() const noexcept { return bda_layout_; }
  [[nodiscard]] VkDescriptorSetLayout ssbo_descriptor_layout() const noexcept {
    return ssbo_set_layout_;
  }
  [[nodiscard]] VkPipelineLayout ssbo_pipeline_layout() const noexcept { return ssbo_layout_; }
  [[nodiscard]] std::uint32_t push_constant_limit() const noexcept { return push_constant_limit_; }
  [[nodiscard]] bool uses_push_descriptor() const noexcept { return uses_push_descriptor_; }
  [[nodiscard]] bool uses_ext_host_memory() const noexcept { return uses_ext_host_memory_; }
  [[nodiscard]] bool uses_ext_memory_fd() const noexcept { return uses_ext_memory_fd_; }
  [[nodiscard]] bool uses_buffer_marker() const noexcept { return uses_buffer_marker_; }

  void mark_pipeline_cache_dirty() noexcept {
    pipeline_cache_dirty_.store(true, std::memory_order_relaxed);
  }

  // Metrics counters
  std::atomic<std::uint64_t> committed_work_items{0U};
  std::atomic<std::uint64_t> completed_work_items{0U};
  std::atomic<std::uint64_t> active_memory_bytes{0U};
  std::atomic<std::uint64_t> accumulated_active_ns{0U};

private:
  void load_pipeline_cache() noexcept;
  void save_pipeline_cache() noexcept;
  [[nodiscard]] std::string pipeline_cache_path() const;
  void destroy_handles() noexcept;

  std::shared_ptr<UniInstance> instance_;
  std::uint32_t device_index_ = 0U;
  PhysicalDeviceInfo info_{};
  VkDevice device_ = VK_NULL_HANDLE;
  VkDeviceDispatch ddisp_{};

  std::uint32_t compute_queue_count_ = 0U;
  std::array<VkQueue, kMaxDeviceQueues> compute_queues_{};
  std::array<std::mutex, kMaxDeviceQueues> queue_mutexes_{};
  std::atomic<std::uint32_t> next_queue_rr_{0U};
  VkQueue transfer_queue_ = VK_NULL_HANDLE;
  std::mutex transfer_mutex_;

  VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
  std::size_t initial_pipeline_cache_size_ = 0U;
  std::atomic<bool> pipeline_cache_dirty_{false};

  VkPipelineLayout bda_layout_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout ssbo_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout ssbo_layout_ = VK_NULL_HANDLE;
  std::uint32_t push_constant_limit_ = 128U;
  bool uses_push_descriptor_ = false;
  bool uses_ext_host_memory_ = false;
  bool uses_ext_memory_fd_ = false;
  bool uses_buffer_marker_ = false;
};

} // namespace metaflux::platform::vulkan_uni
