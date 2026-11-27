/* Portable Vulkan Compute dynamic backend plugin exporting mf_backend_api_v1.
 * Depends strictly on execution/vulkan internals and MetaFlux::BackendPluginApi
 * (zero compute.* or runtime.* coupling). */
#include "metaflux/backend/api.h"
#include "metaflux/backend/vulkan_capability.hpp"
#include "vulkan_device.hpp"
#include "vulkan_pipeline.hpp"
#include "vulkan_staging.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

namespace vk = metaflux::backend::vulkan;

constexpr std::uint64_t kCapabilities =
    MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS;
constexpr std::size_t kPackedArgRecordSize = 48U;
constexpr std::size_t kPackedArgValueOffset = 24U;
constexpr std::uint32_t kPackedArgKindBuffer = 1U;
constexpr std::uint32_t kMaxStorageBindings = 16U;
constexpr std::uint32_t kSpirvMagic = UINT32_C(0x07230203);
constexpr std::uint64_t kDefaultTimeoutNs = UINT64_C(5000000000);
constexpr char kSpirvEnvelopeMagic[8] = {'M', 'F', 'S', 'P', 'V', '\0', '\0', '\0'};

struct ContextRecord {
  std::unique_ptr<vk::VulkanDeviceContext> device;
  VkCommandPool command_pool = VK_NULL_HANDLE;
  std::atomic<std::uint64_t> next_timeline{1U};

  ~ContextRecord() {
    if (device && device->device_handle() != VK_NULL_HANDLE) {
      if (command_pool != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device->device_handle());
        vkDestroyCommandPool(device->device_handle(), command_pool, nullptr);
        command_pool = VK_NULL_HANDLE;
      }
      device->reset();
    }
  }
};

struct QueueRecord {
  mf_backend_context_v1 context_id = 0U;
  std::uint64_t last_timeline = 0U;
};

struct MemoryRecord {
  mf_backend_context_v1 context_id = 0U;
  std::unique_ptr<vk::VulkanStagingBuffer> staging;
  std::uint64_t byte_count = 0U;
};

struct EventRecord {
  mf_backend_context_v1 context_id = 0U;
  std::uint64_t timeline = 0U;
};

struct ModuleRecord {
  mf_backend_context_v1 context_id = 0U;
  VkDevice vk_device = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
  VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  VkCommandPool command_pool = VK_NULL_HANDLE;
  std::unique_ptr<vk::VulkanComputePipeline> pipeline;

  ~ModuleRecord() {
    if (vk_device != VK_NULL_HANDLE) {
      vkDeviceWaitIdle(vk_device);
    }
    if (pipeline) {
      pipeline->destroy();
      pipeline.reset();
    }
    if (vk_device != VK_NULL_HANDLE) {
      if (command_buffer != VK_NULL_HANDLE && command_pool != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(vk_device, command_pool, 1U, &command_buffer);
      }
      if (descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(vk_device, descriptor_pool, nullptr);
      }
      if (pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(vk_device, pipeline_layout, nullptr);
      }
      if (set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(vk_device, set_layout, nullptr);
      }
    }
  }
};

struct VulkanPluginInstance {
  std::mutex mutex;
  bool has_device = false;
  mf_vulkan_capability_profile_v1 profile{};
  std::uint64_t next_handle = 1U;
  std::unordered_map<mf_backend_context_v1, std::unique_ptr<ContextRecord>> contexts;
  std::unordered_map<mf_backend_queue_v1, std::unique_ptr<QueueRecord>> queues;
  std::unordered_map<mf_backend_memory_v1, MemoryRecord> memories;
  std::unordered_map<mf_backend_event_v1, std::unique_ptr<EventRecord>> events;
  std::unordered_map<mf_backend_module_v1, std::unique_ptr<ModuleRecord>> modules;

  ~VulkanPluginInstance() {
    std::lock_guard lock(mutex);
    events.clear();
    queues.clear();
    modules.clear();
    memories.clear();
    contexts.clear();
  }
};

std::mutex g_registry_mutex;
std::uint64_t g_next_instance_id = 1U;
std::unordered_map<mf_backend_instance_v1, std::shared_ptr<VulkanPluginInstance>> g_instances;

std::shared_ptr<VulkanPluginInstance> lookup_instance(mf_backend_instance_v1 id) {
  std::lock_guard lock(g_registry_mutex);
  const auto it = g_instances.find(id);
  return it != g_instances.end() ? it->second : nullptr;
}

extern "C" {

mf_backend_status_v1 vk_plugin_create_instance(const mf_backend_host_api_v1* host_api,
                                               mf_backend_instance_v1* out_instance) {
  if (host_api == nullptr || out_instance == nullptr ||
      host_api->abi_version != MF_BACKEND_ABI_VERSION_1 ||
      host_api->struct_size < sizeof(mf_backend_host_api_v1)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  *out_instance = 0U;
  try {
    auto inst = std::make_shared<VulkanPluginInstance>();
    inst->profile.struct_size = static_cast<std::uint32_t>(sizeof(inst->profile));
    inst->profile.abi_version = MF_VULKAN_CAPABILITY_ABI_VERSION_1;
    inst->has_device = (vk::probe(&inst->profile) == MF_VULKAN_PROBE_SUCCESS);
    std::lock_guard lock(g_registry_mutex);
    const mf_backend_instance_v1 id = g_next_instance_id++;
    g_instances.emplace(id, std::move(inst));
    *out_instance = id;
    return MF_BACKEND_SUCCESS;
  } catch (...) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }
}

void vk_plugin_destroy_instance(mf_backend_instance_v1 instance) {
  std::shared_ptr<VulkanPluginInstance> owned;
  {
    std::lock_guard lock(g_registry_mutex);
    const auto it = g_instances.find(instance);
    if (it == g_instances.end())
      return;
    owned = std::move(it->second);
    g_instances.erase(it);
  }
}

mf_backend_status_v1 vk_plugin_enumerate_devices(mf_backend_instance_v1 instance,
                                                 std::uint32_t* inout_count,
                                                 mf_backend_device_info_v1* devices) {
  auto inst = lookup_instance(instance);
  if (!inst || inout_count == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::lock_guard lock(inst->mutex);
  const std::uint32_t total = inst->has_device ? 1U : 0U;
  if (devices == nullptr) {
    *inout_count = total;
    return MF_BACKEND_SUCCESS;
  }
  const std::uint32_t to_write = std::min(total, *inout_count);
  if (to_write == 1U) {
    auto& dst = devices[0];
    std::memset(&dst, 0, sizeof(dst));
    dst.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_device_info_v1));
    dst.backend_device_index = 0U;
    dst.capability_bits = kCapabilities;
    dst.memory_capacity_bytes =
        inst->profile.device_local_heap_bytes + inst->profile.host_visible_heap_bytes;
    dst.virtual_compute_capability = 130U;
    std::memcpy(dst.backend_uuid, inst->profile.device_uuid, sizeof(dst.backend_uuid));
    const std::size_t n = std::min(std::strlen(inst->profile.device_name),
                                   sizeof(dst.display_name) - 1U);
    std::memcpy(dst.display_name, inst->profile.device_name, n);
  }
  *inout_count = to_write;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vk_plugin_create_context(mf_backend_instance_v1 instance,
                                              std::uint32_t device_index,
                                              mf_backend_context_v1* out_context) {
  auto inst = lookup_instance(instance);
  if (!inst || out_context == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_context = 0U;
  std::lock_guard lock(inst->mutex);
  if (!inst->has_device)
    return MF_BACKEND_UNSUPPORTED;
  if (device_index != 0U)
    return MF_BACKEND_INVALID_ARGUMENT;

  auto crec = std::make_unique<ContextRecord>();
  crec->device = std::make_unique<vk::VulkanDeviceContext>(1U);
  if (crec->device->initialize(inst->profile) != vk::DeviceStatus::success)
    return MF_BACKEND_DEVICE_LOST;

  VkCommandPoolCreateInfo pool_info{};
  pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pool_info.queueFamilyIndex = crec->device->queue_family_index();
  if (vkCreateCommandPool(crec->device->device_handle(), &pool_info, nullptr,
                          &crec->command_pool) != VK_SUCCESS) {
    return MF_BACKEND_INTERNAL_ERROR;
  }

  const mf_backend_context_v1 id = inst->next_handle++;
  inst->contexts.emplace(id, std::move(crec));
  *out_context = id;
  return MF_BACKEND_SUCCESS;
}

void vk_plugin_destroy_context(mf_backend_instance_v1 instance, mf_backend_context_v1 context) {
  auto inst = lookup_instance(instance);
  if (!inst || context == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  if (inst->contexts.find(context) == inst->contexts.end())
    return;
  for (auto it = inst->events.begin(); it != inst->events.end();) {
    if (it->second->context_id == context)
      it = inst->events.erase(it);
    else
      ++it;
  }
  for (auto it = inst->queues.begin(); it != inst->queues.end();) {
    if (it->second->context_id == context)
      it = inst->queues.erase(it);
    else
      ++it;
  }
  for (auto it = inst->modules.begin(); it != inst->modules.end();) {
    if (it->second->context_id == context)
      it = inst->modules.erase(it);
    else
      ++it;
  }
  for (auto it = inst->memories.begin(); it != inst->memories.end();) {
    if (it->second.context_id == context)
      it = inst->memories.erase(it);
    else
      ++it;
  }
  inst->contexts.erase(context);
}

mf_backend_status_v1 vk_plugin_create_queue(mf_backend_instance_v1 instance,
                                            mf_backend_context_v1 context,
                                            mf_backend_queue_v1* out_queue) {
  auto inst = lookup_instance(instance);
  if (!inst || out_queue == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_queue = 0U;
  std::lock_guard lock(inst->mutex);
  if (inst->contexts.find(context) == inst->contexts.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  const mf_backend_queue_v1 id = inst->next_handle++;
  inst->queues.emplace(id, std::make_unique<QueueRecord>(QueueRecord{context, 0U}));
  *out_queue = id;
  return MF_BACKEND_SUCCESS;
}

void vk_plugin_destroy_queue(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue) {
  auto inst = lookup_instance(instance);
  if (!inst || queue == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  inst->queues.erase(queue);
}

mf_backend_status_v1 vk_plugin_allocate_memory(mf_backend_instance_v1 instance,
                                               mf_backend_context_v1 context,
                                               std::uint64_t byte_count, std::uint64_t alignment,
                                               mf_backend_memory_v1* out_memory) {
  auto inst = lookup_instance(instance);
  if (!inst || out_memory == nullptr || byte_count == 0ULL)
    return MF_BACKEND_INVALID_ARGUMENT;
  if (alignment != 0U && (alignment & (alignment - 1U)) != 0U)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_memory = 0U;
  std::lock_guard lock(inst->mutex);
  const auto c_it = inst->contexts.find(context);
  if (c_it == inst->contexts.end())
    return MF_BACKEND_INVALID_ARGUMENT;

  auto staging = std::make_unique<vk::VulkanStagingBuffer>(*c_it->second->device);
  const VkDeviceSize eff_align = alignment > 0U ? static_cast<VkDeviceSize>(alignment) : 64U;
  if (staging->allocate(static_cast<VkDeviceSize>(byte_count), eff_align) !=
          vk::AllocationStatus::success ||
      staging->map() != vk::AllocationStatus::success ||
      staging->allocation().mapped == nullptr) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }
  const mf_backend_memory_v1 id = inst->next_handle++;
  inst->memories.emplace(id, MemoryRecord{context, std::move(staging), byte_count});
  *out_memory = id;
  return MF_BACKEND_SUCCESS;
}

void vk_plugin_free_memory(mf_backend_instance_v1 instance, mf_backend_memory_v1 memory) {
  auto inst = lookup_instance(instance);
  if (!inst || memory == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  inst->memories.erase(memory);
}

mf_backend_status_v1 vk_plugin_load_module(mf_backend_instance_v1 instance,
                                           std::uint32_t device_index,
                                           const std::uint8_t* artifact_bytes,
                                           std::uint64_t artifact_size,
                                           mf_backend_module_v1* out_module) {
  auto inst = lookup_instance(instance);
  if (!inst || out_module == nullptr || artifact_bytes == nullptr || artifact_size < 4ULL)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_module = 0U;
  if (device_index != 0U)
    return MF_BACKEND_INVALID_ARGUMENT;

  std::string entry = "main";
  const std::uint8_t* spv_bytes = artifact_bytes;
  std::uint64_t spv_size = artifact_size;
  if (artifact_size >= 12ULL &&
      std::memcmp(artifact_bytes, kSpirvEnvelopeMagic, sizeof(kSpirvEnvelopeMagic)) == 0) {
    std::uint32_t name_len = 0U;
    std::memcpy(&name_len, artifact_bytes + 8U, sizeof(name_len));
    if (name_len == 0U || name_len > 256U || 12ULL + name_len >= artifact_size)
      return MF_BACKEND_COMPILATION_FAILED;
    entry.assign(reinterpret_cast<const char*>(artifact_bytes + 12U), name_len);
    spv_bytes = artifact_bytes + 12U + name_len;
    spv_size = artifact_size - 12U - name_len;
  }
  if (spv_size < 4ULL || (spv_size % 4ULL) != 0ULL)
    return MF_BACKEND_COMPILATION_FAILED;
  std::vector<std::uint32_t> words(static_cast<std::size_t>(spv_size / 4ULL));
  std::memcpy(words.data(), spv_bytes, static_cast<std::size_t>(spv_size));
  if (words[0] != kSpirvMagic)
    return MF_BACKEND_COMPILATION_FAILED;

  std::lock_guard lock(inst->mutex);
  if (!inst->has_device)
    return MF_BACKEND_UNSUPPORTED;
  if (inst->contexts.empty())
    return MF_BACKEND_INVALID_ARGUMENT;

  const auto c_it = inst->contexts.begin();
  ContextRecord& crec = *c_it->second;
  VkDevice vk_dev = crec.device->device_handle();

  auto mrec = std::make_unique<ModuleRecord>();
  mrec->context_id = c_it->first;
  mrec->vk_device = vk_dev;
  mrec->command_pool = crec.command_pool;

  std::vector<VkDescriptorSetLayoutBinding> bindings(kMaxStorageBindings);
  for (std::uint32_t i = 0U; i < kMaxStorageBindings; ++i) {
    bindings[i].binding = i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1U;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dsl_info{};
  dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dsl_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
  dsl_info.pBindings = bindings.data();
  if (vkCreateDescriptorSetLayout(vk_dev, &dsl_info, nullptr, &mrec->set_layout) != VK_SUCCESS)
    return MF_BACKEND_INTERNAL_ERROR;

  VkPipelineLayoutCreateInfo pl_info{};
  pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pl_info.setLayoutCount = 1U;
  pl_info.pSetLayouts = &mrec->set_layout;
  if (vkCreatePipelineLayout(vk_dev, &pl_info, nullptr, &mrec->pipeline_layout) != VK_SUCCESS)
    return MF_BACKEND_INTERNAL_ERROR;

  VkDescriptorPoolSize pool_size{};
  pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  pool_size.descriptorCount = kMaxStorageBindings;
  VkDescriptorPoolCreateInfo dp_info{};
  dp_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dp_info.maxSets = 1U;
  dp_info.poolSizeCount = 1U;
  dp_info.pPoolSizes = &pool_size;
  if (vkCreateDescriptorPool(vk_dev, &dp_info, nullptr, &mrec->descriptor_pool) != VK_SUCCESS)
    return MF_BACKEND_INTERNAL_ERROR;

  VkDescriptorSetAllocateInfo ds_alloc{};
  ds_alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  ds_alloc.descriptorPool = mrec->descriptor_pool;
  ds_alloc.descriptorSetCount = 1U;
  ds_alloc.pSetLayouts = &mrec->set_layout;
  if (vkAllocateDescriptorSets(vk_dev, &ds_alloc, &mrec->descriptor_set) != VK_SUCCESS)
    return MF_BACKEND_INTERNAL_ERROR;

  VkCommandBufferAllocateInfo cb_alloc{};
  cb_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cb_alloc.commandPool = crec.command_pool;
  cb_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cb_alloc.commandBufferCount = 1U;
  if (vkAllocateCommandBuffers(vk_dev, &cb_alloc, &mrec->command_buffer) != VK_SUCCESS)
    return MF_BACKEND_INTERNAL_ERROR;

  mrec->pipeline = std::make_unique<vk::VulkanComputePipeline>(*crec.device);
  if (mrec->pipeline->create(words, entry, mrec->pipeline_layout) != vk::PipelineStatus::success)
    return MF_BACKEND_COMPILATION_FAILED;

  const mf_backend_module_v1 id = inst->next_handle++;
  inst->modules.emplace(id, std::move(mrec));
  *out_module = id;
  return MF_BACKEND_SUCCESS;
}

void vk_plugin_unload_module(mf_backend_instance_v1 instance, mf_backend_module_v1 module) {
  auto inst = lookup_instance(instance);
  if (!inst || module == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  inst->modules.erase(module);
}

mf_backend_status_v1 vk_plugin_copy(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                    const mf_backend_copy_v1* copy,
                                    mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || copy == nullptr || copy->struct_size < sizeof(mf_backend_copy_v1) ||
      copy->byte_count == 0ULL || copy->destination == 0U || copy->source == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  constexpr std::uint32_t kKnownFlags =
      MF_BACKEND_COPY_FLAG_HOST_SOURCE | MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  if ((copy->flags & ~kKnownFlags) != 0U || copy->flags == kKnownFlags)
    return MF_BACKEND_INVALID_ARGUMENT;

  std::lock_guard lock(inst->mutex);
  const auto q_it = inst->queues.find(queue);
  if (q_it == inst->queues.end())
    return MF_BACKEND_INVALID_ARGUMENT;

  const bool host_src = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_SOURCE) != 0U;
  const bool host_dst = (copy->flags & MF_BACKEND_COPY_FLAG_HOST_DESTINATION) != 0U;
  const auto dst_it = host_dst ? inst->memories.end() : inst->memories.find(copy->destination);
  const auto src_it = host_src ? inst->memories.end() : inst->memories.find(copy->source);
  const bool dst_is_dev = dst_it != inst->memories.end();
  const bool src_is_dev = src_it != inst->memories.end();
  if (!dst_is_dev && !src_is_dev)
    return MF_BACKEND_INVALID_ARGUMENT;
  if (dst_is_dev && (copy->destination_offset > dst_it->second.byte_count ||
                     copy->byte_count > dst_it->second.byte_count - copy->destination_offset)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (src_is_dev && (copy->source_offset > src_it->second.byte_count ||
                     copy->byte_count > src_it->second.byte_count - copy->source_offset)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  if (src_is_dev) {
    (void)src_it->second.staging->invalidate(static_cast<VkDeviceSize>(copy->source_offset),
                                             static_cast<VkDeviceSize>(copy->byte_count));
  }
  auto* dst_ptr = dst_is_dev
                      ? (static_cast<std::uint8_t*>(dst_it->second.staging->allocation().mapped) +
                         copy->destination_offset)
                      : (reinterpret_cast<std::uint8_t*>(
                             static_cast<std::uintptr_t>(copy->destination)) +
                         copy->destination_offset);
  const auto* src_ptr =
      src_is_dev
          ? (static_cast<const std::uint8_t*>(src_it->second.staging->allocation().mapped) +
             copy->source_offset)
          : (reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(copy->source)) +
             copy->source_offset);
  std::memmove(dst_ptr, src_ptr, static_cast<std::size_t>(copy->byte_count));
  if (dst_is_dev) {
    (void)dst_it->second.staging->flush(static_cast<VkDeviceSize>(copy->destination_offset),
                                        static_cast<VkDeviceSize>(copy->byte_count));
  }
  if (completion_event != 0U) {
    const auto e_it = inst->events.find(completion_event);
    if (e_it == inst->events.end())
      return MF_BACKEND_INVALID_ARGUMENT;
    e_it->second->timeline = q_it->second->last_timeline;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vk_plugin_submit(mf_backend_instance_v1 instance, mf_backend_queue_v1 queue,
                                      const mf_backend_launch_v1* launch,
                                      mf_backend_event_v1 completion_event) {
  auto inst = lookup_instance(instance);
  if (!inst || launch == nullptr || launch->struct_size < sizeof(mf_backend_launch_v1) ||
      launch->module == 0U || launch->grid[0] == 0U || launch->grid[1] == 0U ||
      launch->grid[2] == 0U) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  if (launch->argument_size > 0U &&
      (launch->argument_bytes == nullptr || (launch->argument_size % kPackedArgRecordSize) != 0U)) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }

  std::lock_guard lock(inst->mutex);
  const auto q_it = inst->queues.find(queue);
  const auto m_it = inst->modules.find(launch->module);
  if (q_it == inst->queues.end() || m_it == inst->modules.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  const auto c_it = inst->contexts.find(q_it->second->context_id);
  if (c_it == inst->contexts.end())
    return MF_BACKEND_INVALID_ARGUMENT;

  ContextRecord& crec = *c_it->second;
  ModuleRecord& mrec = *m_it->second;
  VkDevice vk_dev = crec.device->device_handle();

  std::vector<VkDescriptorBufferInfo> buf_infos;
  std::vector<VkWriteDescriptorSet> writes;
  const std::size_t arg_count = static_cast<std::size_t>(launch->argument_size / kPackedArgRecordSize);
  buf_infos.reserve(arg_count);
  writes.reserve(arg_count);
  std::uint32_t binding_idx = 0U;
  for (std::size_t i = 0U; i < arg_count; ++i) {
    const std::uint8_t* rec = launch->argument_bytes + i * kPackedArgRecordSize;
    std::uint32_t kind = 0U;
    std::uint64_t val = 0U;
    std::memcpy(&kind, rec, sizeof(kind));
    std::memcpy(&val, rec + kPackedArgValueOffset, sizeof(val));
    if (kind == kPackedArgKindBuffer) {
      if (binding_idx >= kMaxStorageBindings)
        return MF_BACKEND_INVALID_ARGUMENT;
      const auto mem_it = inst->memories.find(val);
      if (mem_it == inst->memories.end())
        return MF_BACKEND_INVALID_ARGUMENT;
      buf_infos.push_back(VkDescriptorBufferInfo{
          mem_it->second.staging->allocation().buffer, 0U, mem_it->second.byte_count});
      VkWriteDescriptorSet w{};
      w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w.dstSet = mrec.descriptor_set;
      w.dstBinding = binding_idx++;
      w.descriptorCount = 1U;
      w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      w.pBufferInfo = &buf_infos.back();
      writes.push_back(w);
    }
  }
  if (!writes.empty()) {
    vkUpdateDescriptorSets(vk_dev, static_cast<std::uint32_t>(writes.size()), writes.data(), 0U,
                           nullptr);
  }

  vkResetCommandBuffer(mrec.command_buffer, 0U);
  VkCommandBufferBeginInfo begin_info{};
  begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vkBeginCommandBuffer(mrec.command_buffer, &begin_info) != VK_SUCCESS)
    return MF_BACKEND_INTERNAL_ERROR;

  (void)mrec.pipeline->bind(mrec.command_buffer);
  vkCmdBindDescriptorSets(mrec.command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, mrec.pipeline_layout,
                          0U, 1U, &mrec.descriptor_set, 0U, nullptr);
  (void)mrec.pipeline->dispatch(mrec.command_buffer, launch->grid[0], launch->grid[1],
                                launch->grid[2]);

  VkMemoryBarrier barrier{};
  barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
  vkCmdPipelineBarrier(mrec.command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0U, 1U,
                       &barrier, 0U, nullptr, 0U, nullptr);
  if (vkEndCommandBuffer(mrec.command_buffer) != VK_SUCCESS)
    return MF_BACKEND_INTERNAL_ERROR;

  const std::uint64_t signal_value = crec.next_timeline.fetch_add(1U, std::memory_order_relaxed);
  if (crec.device->submit_commands(1U, mrec.command_buffer, 0U, signal_value) !=
      vk::DeviceStatus::success) {
    return MF_BACKEND_DEVICE_LOST;
  }
  q_it->second->last_timeline = signal_value;
  if (completion_event != 0U) {
    const auto e_it = inst->events.find(completion_event);
    if (e_it == inst->events.end())
      return MF_BACKEND_INVALID_ARGUMENT;
    e_it->second->timeline = signal_value;
  }
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vk_plugin_create_event(mf_backend_instance_v1 instance,
                                            mf_backend_context_v1 context,
                                            mf_backend_event_v1* out_event) {
  auto inst = lookup_instance(instance);
  if (!inst || out_event == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  *out_event = 0U;
  std::lock_guard lock(inst->mutex);
  if (inst->contexts.find(context) == inst->contexts.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  const mf_backend_event_v1 id = inst->next_handle++;
  inst->events.emplace(id, std::make_unique<EventRecord>(EventRecord{context, 0U}));
  *out_event = id;
  return MF_BACKEND_SUCCESS;
}

void vk_plugin_destroy_event(mf_backend_instance_v1 instance, mf_backend_event_v1 event) {
  auto inst = lookup_instance(instance);
  if (!inst || event == 0U)
    return;
  std::lock_guard lock(inst->mutex);
  inst->events.erase(event);
}

mf_backend_status_v1 vk_plugin_query_event(mf_backend_instance_v1 instance,
                                           mf_backend_event_v1 event, std::uint32_t* out_complete) {
  auto inst = lookup_instance(instance);
  if (!inst || out_complete == nullptr)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::lock_guard lock(inst->mutex);
  const auto e_it = inst->events.find(event);
  if (e_it == inst->events.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  if (e_it->second->timeline == 0U) {
    *out_complete = 1U;
    return MF_BACKEND_SUCCESS;
  }
  const auto c_it = inst->contexts.find(e_it->second->context_id);
  if (c_it == inst->contexts.end())
    return MF_BACKEND_DEVICE_LOST;
  std::uint64_t completed = 0U;
  if (c_it->second->device->poll(1U, &completed) != vk::DeviceStatus::success)
    return MF_BACKEND_DEVICE_LOST;
  *out_complete = (completed >= e_it->second->timeline) ? 1U : 0U;
  return MF_BACKEND_SUCCESS;
}

mf_backend_status_v1 vk_plugin_wait_event(mf_backend_instance_v1 instance,
                                          mf_backend_event_v1 event, std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::lock_guard lock(inst->mutex);
  const auto e_it = inst->events.find(event);
  if (e_it == inst->events.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  if (e_it->second->timeline == 0U)
    return MF_BACKEND_SUCCESS;
  const auto c_it = inst->contexts.find(e_it->second->context_id);
  if (c_it == inst->contexts.end())
    return MF_BACKEND_DEVICE_LOST;
  const auto st = c_it->second->device->wait(1U, e_it->second->timeline,
                                             timeout_ns > 0U ? timeout_ns : kDefaultTimeoutNs);
  if (st == vk::DeviceStatus::success)
    return MF_BACKEND_SUCCESS;
  return st == vk::DeviceStatus::not_ready ? MF_BACKEND_TIMEOUT : MF_BACKEND_DEVICE_LOST;
}

mf_backend_status_v1 vk_plugin_synchronize_queue(mf_backend_instance_v1 instance,
                                                 mf_backend_queue_v1 queue,
                                                 std::uint64_t timeout_ns) {
  auto inst = lookup_instance(instance);
  if (!inst)
    return MF_BACKEND_INVALID_ARGUMENT;
  std::lock_guard lock(inst->mutex);
  const auto q_it = inst->queues.find(queue);
  if (q_it == inst->queues.end())
    return MF_BACKEND_INVALID_ARGUMENT;
  if (q_it->second->last_timeline == 0U)
    return MF_BACKEND_SUCCESS;
  const auto c_it = inst->contexts.find(q_it->second->context_id);
  if (c_it == inst->contexts.end())
    return MF_BACKEND_DEVICE_LOST;
  const auto st = c_it->second->device->wait(1U, q_it->second->last_timeline,
                                             timeout_ns > 0U ? timeout_ns : kDefaultTimeoutNs);
  if (st == vk::DeviceStatus::success)
    return MF_BACKEND_SUCCESS;
  return st == vk::DeviceStatus::not_ready ? MF_BACKEND_TIMEOUT : MF_BACKEND_DEVICE_LOST;
}

const mf_backend_api_v1* mf_backend_get_api_v1(void) {
  static const mf_backend_descriptor_ext_v1 kDescriptor = [] {
    mf_backend_descriptor_ext_v1 ext = {};
    ext.header.extension_id = MF_BACKEND_EXT_DESCRIPTOR_V1;
    ext.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_descriptor_ext_v1));
    ext.header.next = nullptr;
    ext.backend_class = MF_BACKEND_CLASS_PORTABLE_API;
    ext.argument_format = MF_BACKEND_ARG_FORMAT_PACKED_48B;
    ext.artifact_formats = MF_BACKEND_ARTIFACT_SPIRV;
    ext.device_kind = MF_BACKEND_DEVICE_KIND_GPU;
    ext.target_arch = MF_BACKEND_ARCH_VULKAN_SPIRV;
    constexpr char kId[] = "vulkan-portable";
    std::memcpy(ext.backend_id, kId, sizeof(kId) - 1U);
    return ext;
  }();
  static const mf_backend_api_v1 kApi = [] {
    mf_backend_api_v1 table = {};
    table.header.abi_version = MF_BACKEND_ABI_VERSION_1;
    table.header.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_api_v1));
    table.header.capabilities = kCapabilities;
    table.header.extensions = &kDescriptor;
    table.create_instance = &vk_plugin_create_instance;
    table.destroy_instance = &vk_plugin_destroy_instance;
    table.enumerate_devices = &vk_plugin_enumerate_devices;
    table.load_module = &vk_plugin_load_module;
    table.unload_module = &vk_plugin_unload_module;
    table.create_context = &vk_plugin_create_context;
    table.destroy_context = &vk_plugin_destroy_context;
    table.create_queue = &vk_plugin_create_queue;
    table.destroy_queue = &vk_plugin_destroy_queue;
    table.allocate_memory = &vk_plugin_allocate_memory;
    table.free_memory = &vk_plugin_free_memory;
    table.submit = &vk_plugin_submit;
    table.copy = &vk_plugin_copy;
    table.create_event = &vk_plugin_create_event;
    table.destroy_event = &vk_plugin_destroy_event;
    table.query_event = &vk_plugin_query_event;
    table.wait_event = &vk_plugin_wait_event;
    table.synchronize_queue = &vk_plugin_synchronize_queue;
    return table;
  }();
  return &kApi;
}

} // extern "C"

} // namespace
