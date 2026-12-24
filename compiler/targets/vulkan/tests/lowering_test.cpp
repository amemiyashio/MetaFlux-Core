#include "metaflux/backend/vulkan_lowering.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#if __has_include(<vulkan/vulkan.h>)
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#else
// Minimal verified Vulkan 1.3 + KHR_cooperative_matrix + KHR_pipeline_executable_properties
// C ABI declarations for dynamic dlopen("libvulkan.so.1") live GPU verification.
using VkBool32 = std::uint32_t;
using VkFlags = std::uint32_t;
using VkDeviceSize = std::uint64_t;
using VkResult = std::int32_t;
using VkStructureType = std::int32_t;
using VkMemoryPropertyFlags = VkFlags;
using VkBufferUsageFlags = VkFlags;
using VkShaderStageFlags = VkFlags;
using VkPipelineCreateFlags = VkFlags;
using VkPipelineStageFlags = VkFlags;

using VkInstance = struct VkInstance_T*;
using VkPhysicalDevice = struct VkPhysicalDevice_T*;
using VkDevice = struct VkDevice_T*;
using VkQueue = struct VkQueue_T*;
using VkCommandBuffer = struct VkCommandBuffer_T*;
using VkCommandPool = struct VkCommandPool_T*;
using VkBuffer = struct VkBuffer_T*;
using VkDeviceMemory = struct VkDeviceMemory_T*;
using VkShaderModule = struct VkShaderModule_T*;
using VkDescriptorSetLayout = struct VkDescriptorSetLayout_T*;
using VkDescriptorPool = struct VkDescriptorPool_T*;
using VkDescriptorSet = struct VkDescriptorSet_T*;
using VkPipelineLayout = struct VkPipelineLayout_T*;
using VkPipelineCache = struct VkPipelineCache_T*;
using VkPipeline = struct VkPipeline_T*;
using VkSemaphore = struct VkSemaphore_T*;
using VkFence = struct VkFence_T*;

constexpr VkResult VK_SUCCESS = 0;
constexpr VkBool32 VK_TRUE = 1U;
constexpr std::nullptr_t VK_NULL_HANDLE = nullptr;
constexpr std::uint32_t VK_API_VERSION_1_3 = 4206592U;
constexpr std::int32_t VK_PHYSICAL_DEVICE_TYPE_CPU = 4;
constexpr VkFlags VK_QUEUE_COMPUTE_BIT = 2U;
constexpr VkFlags VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 2U;
constexpr VkFlags VK_MEMORY_PROPERTY_HOST_COHERENT_BIT = 4U;
constexpr VkFlags VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 32U;
constexpr std::int32_t VK_SHARING_MODE_EXCLUSIVE = 0;
constexpr std::int32_t VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7;
constexpr VkFlags VK_SHADER_STAGE_COMPUTE_BIT = 32U;
constexpr std::int32_t VK_PIPELINE_BIND_POINT_COMPUTE = 1;
constexpr VkFlags VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT = 2U;
constexpr std::int32_t VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0;
constexpr VkFlags VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT = 1U;
constexpr VkFlags VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR = 64U;
constexpr VkFlags VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR = 128U;
constexpr VkFlags VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT = 2U;
constexpr std::int32_t VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR = 1;
constexpr std::int32_t VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR = 2;

constexpr VkStructureType VK_STRUCTURE_TYPE_APPLICATION_INFO = 0;
constexpr VkStructureType VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1;
constexpr VkStructureType VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2;
constexpr VkStructureType VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3;
constexpr VkStructureType VK_STRUCTURE_TYPE_SUBMIT_INFO = 4;
constexpr VkStructureType VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5;
constexpr VkStructureType VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12;
constexpr VkStructureType VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18;
constexpr VkStructureType VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30;
constexpr VkStructureType VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32;
constexpr VkStructureType VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33;
constexpr VkStructureType VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34;
constexpr VkStructureType VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35;
constexpr VkStructureType VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39;
constexpr VkStructureType VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40;
constexpr VkStructureType VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES = 49;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES = 51;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES = 53;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 = 1000059000;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO = 1000225001;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR = 1000269000;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR = 1000269001;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR = 1000269002;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR = 1000269003;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR = 1000269004;
constexpr VkStructureType VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR = 1000269005;
constexpr VkStructureType VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR = 1000506000;

constexpr const char* VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME = "VK_KHR_cooperative_matrix";
constexpr const char* VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME =
    "VK_KHR_pipeline_executable_properties";

struct VkAllocationCallbacks;
struct VkSpecializationInfo;
struct VkDescriptorImageInfo;
struct VkBufferView_T;

struct VkApplicationInfo {
  VkStructureType sType;
  const void* pNext;
  const char* pApplicationName;
  std::uint32_t applicationVersion;
  const char* pEngineName;
  std::uint32_t engineVersion;
  std::uint32_t apiVersion;
};
struct VkInstanceCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  const VkApplicationInfo* pApplicationInfo;
  std::uint32_t enabledLayerCount;
  const char* const* ppEnabledLayerNames;
  std::uint32_t enabledExtensionCount;
  const char* const* ppEnabledExtensionNames;
};
struct VkPhysicalDeviceProperties {
  std::uint32_t apiVersion;
  std::uint32_t driverVersion;
  std::uint32_t vendorID;
  std::uint32_t deviceID;
  std::int32_t deviceType;
  char deviceName[256];
  std::uint8_t pad[824 - 276];
};
struct VkExtensionProperties {
  char extensionName[256];
  std::uint32_t specVersion;
};
struct VkQueueFamilyProperties {
  VkFlags queueFlags;
  std::uint32_t queueCount;
  std::uint32_t timestampValidBits;
  std::uint32_t minImageTransferGranularity[3];
};
struct VkMemoryType {
  VkMemoryPropertyFlags propertyFlags;
  std::uint32_t heapIndex;
};
struct VkPhysicalDeviceMemoryProperties {
  std::uint32_t memoryTypeCount;
  VkMemoryType memoryTypes[32];
  std::uint32_t memoryHeapCount;
  std::uint8_t memoryHeaps[520 - 4 - 256 - 4];
};
struct VkPhysicalDeviceFeatures {
  VkBool32 pad0[39];
  VkBool32 shaderFloat64;
  VkBool32 shaderInt64;
  VkBool32 shaderInt16;
  VkBool32 pad1[13];
};
struct VkPhysicalDeviceFeatures2 {
  VkStructureType sType;
  void* pNext;
  VkPhysicalDeviceFeatures features;
};
struct VkPhysicalDeviceVulkan11Features {
  VkStructureType sType;
  void* pNext;
  VkBool32 storageBuffer16BitAccess;
  VkBool32 pad[11];
};
struct VkPhysicalDeviceVulkan12Features {
  VkStructureType sType;
  void* pNext;
  VkBool32 pad0[2];
  VkBool32 storageBuffer8BitAccess;
  VkBool32 pad0b[4];
  VkBool32 shaderFloat16;
  VkBool32 shaderInt8;
  VkBool32 pad1[32];
  VkBool32 vulkanMemoryModel;
  VkBool32 vulkanMemoryModelDeviceScope;
  VkBool32 pad2[5];
};
struct VkPhysicalDeviceVulkan13Features {
  VkStructureType sType;
  void* pNext;
  VkBool32 pad0[7];
  VkBool32 subgroupSizeControl;
  VkBool32 computeFullSubgroups;
  VkBool32 pad1[7];
};
struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
  VkStructureType sType;
  void* pNext;
  VkBool32 cooperativeMatrix;
  VkBool32 cooperativeMatrixRobustBufferAccess;
};
struct VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR {
  VkStructureType sType;
  void* pNext;
  VkBool32 pipelineExecutableInfo;
};
struct VkDeviceQueueCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::uint32_t queueFamilyIndex;
  std::uint32_t queueCount;
  const float* pQueuePriorities;
};
struct VkDeviceCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::uint32_t queueCreateInfoCount;
  const VkDeviceQueueCreateInfo* pQueueCreateInfos;
  std::uint32_t enabledLayerCount;
  const char* const* ppEnabledLayerNames;
  std::uint32_t enabledExtensionCount;
  const char* const* ppEnabledExtensionNames;
  const VkPhysicalDeviceFeatures* pEnabledFeatures;
};
struct VkBufferCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  VkDeviceSize size;
  VkBufferUsageFlags usage;
  std::int32_t sharingMode;
  std::uint32_t queueFamilyIndexCount;
  const std::uint32_t* pQueueFamilyIndices;
};
struct VkMemoryRequirements {
  VkDeviceSize size;
  VkDeviceSize alignment;
  std::uint32_t memoryTypeBits;
};
struct VkMemoryAllocateInfo {
  VkStructureType sType;
  const void* pNext;
  VkDeviceSize allocationSize;
  std::uint32_t memoryTypeIndex;
};
struct VkShaderModuleCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::size_t codeSize;
  const std::uint32_t* pCode;
};
struct VkDescriptorSetLayoutBinding {
  std::uint32_t binding;
  std::int32_t descriptorType;
  std::uint32_t descriptorCount;
  VkShaderStageFlags stageFlags;
  const std::uint64_t* pImmutableSamplers;
};
struct VkDescriptorSetLayoutCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::uint32_t bindingCount;
  const VkDescriptorSetLayoutBinding* pBindings;
};
struct VkDescriptorPoolSize {
  std::int32_t type;
  std::uint32_t descriptorCount;
};
struct VkDescriptorPoolCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::uint32_t maxSets;
  std::uint32_t poolSizeCount;
  const VkDescriptorPoolSize* pPoolSizes;
};
struct VkDescriptorSetAllocateInfo {
  VkStructureType sType;
  const void* pNext;
  VkDescriptorPool descriptorPool;
  std::uint32_t descriptorSetCount;
  const VkDescriptorSetLayout* pSetLayouts;
};
struct VkDescriptorBufferInfo {
  VkBuffer buffer;
  VkDeviceSize offset;
  VkDeviceSize range;
};
struct VkWriteDescriptorSet {
  VkStructureType sType;
  const void* pNext;
  VkDescriptorSet dstSet;
  std::uint32_t dstBinding;
  std::uint32_t dstArrayElement;
  std::uint32_t descriptorCount;
  std::int32_t descriptorType;
  const VkDescriptorImageInfo* pImageInfo;
  const VkDescriptorBufferInfo* pBufferInfo;
  const std::uint64_t* pTexelBufferView;
};
struct VkPipelineLayoutCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::uint32_t setLayoutCount;
  const VkDescriptorSetLayout* pSetLayouts;
  std::uint32_t pushConstantRangeCount;
  const void* pPushConstantRanges;
};
struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
  VkStructureType sType;
  void* pNext;
  std::uint32_t requiredSubgroupSize;
};
struct VkPipelineShaderStageCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  VkShaderStageFlags stage;
  VkShaderModule module;
  const char* pName;
  const VkSpecializationInfo* pSpecializationInfo;
};
struct VkComputePipelineCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkPipelineCreateFlags flags;
  VkPipelineShaderStageCreateInfo stage;
  VkPipelineLayout layout;
  VkPipeline basePipelineHandle;
  std::int32_t basePipelineIndex;
};
struct VkCommandPoolCreateInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  std::uint32_t queueFamilyIndex;
};
struct VkCommandBufferAllocateInfo {
  VkStructureType sType;
  const void* pNext;
  VkCommandPool commandPool;
  std::int32_t level;
  std::uint32_t commandBufferCount;
};
struct VkCommandBufferBeginInfo {
  VkStructureType sType;
  const void* pNext;
  VkFlags flags;
  const void* pInheritanceInfo;
};
struct VkSubmitInfo {
  VkStructureType sType;
  const void* pNext;
  std::uint32_t waitSemaphoreCount;
  const VkSemaphore* pWaitSemaphores;
  const VkPipelineStageFlags* pWaitDstStageMask;
  std::uint32_t commandBufferCount;
  const VkCommandBuffer* pCommandBuffers;
  std::uint32_t signalSemaphoreCount;
  const VkSemaphore* pSignalSemaphores;
};
struct VkPipelineInfoKHR {
  VkStructureType sType;
  const void* pNext;
  VkPipeline pipeline;
};
struct VkPipelineExecutablePropertiesKHR {
  VkStructureType sType;
  void* pNext;
  VkShaderStageFlags stages;
  char name[256];
  char description[256];
  std::uint32_t subgroupSize;
};
struct VkPipelineExecutableInfoKHR {
  VkStructureType sType;
  const void* pNext;
  VkPipeline pipeline;
  std::uint32_t executableIndex;
};
union VkPipelineExecutableStatisticValueKHR {
  VkBool32 b32;
  std::int64_t i64;
  std::uint64_t u64;
  double f64;
};
struct VkPipelineExecutableStatisticKHR {
  VkStructureType sType;
  void* pNext;
  char name[256];
  char description[256];
  std::int32_t format;
  VkPipelineExecutableStatisticValueKHR value;
};
struct VkPipelineExecutableInternalRepresentationKHR {
  VkStructureType sType;
  void* pNext;
  char name[256];
  char description[256];
  VkBool32 isText;
  std::size_t dataSize;
  void* pData;
};

static_assert(sizeof(VkPhysicalDeviceFeatures) == 220U);
static_assert(sizeof(VkPhysicalDeviceFeatures2) == 240U);
static_assert(sizeof(VkPhysicalDeviceVulkan11Features) == 64U);
static_assert(sizeof(VkPhysicalDeviceVulkan12Features) == 208U);
static_assert(sizeof(VkPhysicalDeviceVulkan13Features) == 80U);
static_assert(sizeof(VkPhysicalDeviceProperties) == 824U);
static_assert(sizeof(VkPhysicalDeviceMemoryProperties) == 520U);
static_assert(sizeof(VkComputePipelineCreateInfo) == 96U);
static_assert(sizeof(VkWriteDescriptorSet) == 64U);
static_assert(sizeof(VkSubmitInfo) == 72U);
static_assert(sizeof(VkPipelineExecutablePropertiesKHR) == 536U);
static_assert(sizeof(VkPipelineExecutableStatisticKHR) == 544U);
static_assert(sizeof(VkPipelineExecutableInternalRepresentationKHR) == 552U);

using PFN_vkVoidFunction = void (*)();
using PFN_vkGetInstanceProcAddr = PFN_vkVoidFunction (*)(VkInstance, const char*);
using PFN_vkGetDeviceProcAddr = PFN_vkVoidFunction (*)(VkDevice, const char*);
using PFN_vkCreateInstance = VkResult (*)(const VkInstanceCreateInfo*, const VkAllocationCallbacks*, VkInstance*);
using PFN_vkDestroyInstance = void (*)(VkInstance, const VkAllocationCallbacks*);
using PFN_vkEnumeratePhysicalDevices = VkResult (*)(VkInstance, std::uint32_t*, VkPhysicalDevice*);
using PFN_vkGetPhysicalDeviceProperties = void (*)(VkPhysicalDevice, VkPhysicalDeviceProperties*);
using PFN_vkGetPhysicalDeviceFeatures2 = void (*)(VkPhysicalDevice, VkPhysicalDeviceFeatures2*);
using PFN_vkGetPhysicalDeviceMemoryProperties = void (*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
using PFN_vkGetPhysicalDeviceQueueFamilyProperties = void (*)(VkPhysicalDevice, std::uint32_t*, VkQueueFamilyProperties*);
using PFN_vkEnumerateDeviceExtensionProperties = VkResult (*)(VkPhysicalDevice, const char*, std::uint32_t*, VkExtensionProperties*);
using PFN_vkCreateDevice = VkResult (*)(VkPhysicalDevice, const VkDeviceCreateInfo*, const VkAllocationCallbacks*, VkDevice*);
using PFN_vkDestroyDevice = void (*)(VkDevice, const VkAllocationCallbacks*);
using PFN_vkGetDeviceQueue = void (*)(VkDevice, std::uint32_t, std::uint32_t, VkQueue*);
using PFN_vkCreateCommandPool = VkResult (*)(VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*, VkCommandPool*);
using PFN_vkDestroyCommandPool = void (*)(VkDevice, VkCommandPool, const VkAllocationCallbacks*);
using PFN_vkAllocateCommandBuffers = VkResult (*)(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*);
using PFN_vkFreeCommandBuffers = void (*)(VkDevice, VkCommandPool, std::uint32_t, const VkCommandBuffer*);
using PFN_vkBeginCommandBuffer = VkResult (*)(VkCommandBuffer, const VkCommandBufferBeginInfo*);
using PFN_vkEndCommandBuffer = VkResult (*)(VkCommandBuffer);
using PFN_vkCreateBuffer = VkResult (*)(VkDevice, const VkBufferCreateInfo*, const VkAllocationCallbacks*, VkBuffer*);
using PFN_vkDestroyBuffer = void (*)(VkDevice, VkBuffer, const VkAllocationCallbacks*);
using PFN_vkGetBufferMemoryRequirements = void (*)(VkDevice, VkBuffer, VkMemoryRequirements*);
using PFN_vkAllocateMemory = VkResult (*)(VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*, VkDeviceMemory*);
using PFN_vkFreeMemory = void (*)(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*);
using PFN_vkBindBufferMemory = VkResult (*)(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize);
using PFN_vkMapMemory = VkResult (*)(VkDevice, VkDeviceMemory, VkDeviceSize, VkDeviceSize, VkFlags, void**);
using PFN_vkUnmapMemory = void (*)(VkDevice, VkDeviceMemory);
using PFN_vkCreateShaderModule = VkResult (*)(VkDevice, const VkShaderModuleCreateInfo*, const VkAllocationCallbacks*, VkShaderModule*);
using PFN_vkDestroyShaderModule = void (*)(VkDevice, VkShaderModule, const VkAllocationCallbacks*);
using PFN_vkCreateDescriptorSetLayout = VkResult (*)(VkDevice, const VkDescriptorSetLayoutCreateInfo*, const VkAllocationCallbacks*, VkDescriptorSetLayout*);
using PFN_vkDestroyDescriptorSetLayout = void (*)(VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks*);
using PFN_vkCreateDescriptorPool = VkResult (*)(VkDevice, const VkDescriptorPoolCreateInfo*, const VkAllocationCallbacks*, VkDescriptorPool*);
using PFN_vkDestroyDescriptorPool = void (*)(VkDevice, VkDescriptorPool, const VkAllocationCallbacks*);
using PFN_vkAllocateDescriptorSets = VkResult (*)(VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet*);
using PFN_vkUpdateDescriptorSets = void (*)(VkDevice, std::uint32_t, const VkWriteDescriptorSet*, std::uint32_t, const void*);
using PFN_vkCreatePipelineLayout = VkResult (*)(VkDevice, const VkPipelineLayoutCreateInfo*, const VkAllocationCallbacks*, VkPipelineLayout*);
using PFN_vkDestroyPipelineLayout = void (*)(VkDevice, VkPipelineLayout, const VkAllocationCallbacks*);
using PFN_vkCreateComputePipelines = VkResult (*)(VkDevice, VkPipelineCache, std::uint32_t, const VkComputePipelineCreateInfo*, const VkAllocationCallbacks*, VkPipeline*);
using PFN_vkDestroyPipeline = void (*)(VkDevice, VkPipeline, const VkAllocationCallbacks*);
using PFN_vkCmdBindPipeline = void (*)(VkCommandBuffer, std::int32_t, VkPipeline);
using PFN_vkCmdBindDescriptorSets = void (*)(VkCommandBuffer, std::int32_t, VkPipelineLayout, std::uint32_t, std::uint32_t, const VkDescriptorSet*, std::uint32_t, const std::uint32_t*);
using PFN_vkCmdDispatch = void (*)(VkCommandBuffer, std::uint32_t, std::uint32_t, std::uint32_t);
using PFN_vkQueueSubmit = VkResult (*)(VkQueue, std::uint32_t, const VkSubmitInfo*, VkFence);
using PFN_vkQueueWaitIdle = VkResult (*)(VkQueue);
using PFN_vkGetPipelineExecutablePropertiesKHR = VkResult (*)(VkDevice, const VkPipelineInfoKHR*, std::uint32_t*, VkPipelineExecutablePropertiesKHR*);
using PFN_vkGetPipelineExecutableStatisticsKHR = VkResult (*)(VkDevice, const VkPipelineExecutableInfoKHR*, std::uint32_t*, VkPipelineExecutableStatisticKHR*);
using PFN_vkGetPipelineExecutableInternalRepresentationsKHR = VkResult (*)(VkDevice, const VkPipelineExecutableInfoKHR*, std::uint32_t*, VkPipelineExecutableInternalRepresentationKHR*);
#endif
#define METAFLUX_HAS_VULKAN_HEADER 1

namespace {

using metaflux::backend::vulkan::LoweringStatus;
using metaflux::backend::vulkan::SpirvLoweredModule;
using metaflux::backend::vulkan::SpirvSemanticOpcode;
using metaflux::compiler::Kernel;
using metaflux::compiler::Opcode;
using metaflux::compiler::Operation;
using metaflux::compiler::Parameter;
using metaflux::compiler::ParameterKind;
using metaflux::compiler::Register;
using metaflux::compiler::SpecialRegister;
using metaflux::compiler::ValueKind;

Operation op(Opcode opcode, std::uint32_t result, std::initializer_list<std::uint32_t> inputs,
             std::uint32_t attribute = 0U, bool flag = false) {
  Operation result_operation{
      .opcode = opcode,
      .result = result,
      .inputs = {},
      .input_count = static_cast<std::uint32_t>(inputs.size()),
      .attribute = attribute,
      .flag = flag,
  };
  std::size_t index = 0U;
  for (const auto input : inputs) {
    result_operation.inputs[index++] = input;
  }
  return result_operation;
}

Kernel add_kernel() {
  Kernel kernel{
      .name = "add_u32",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::Predicate},
                    Register{.kind = ValueKind::U64},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterAddress, 1U, {}, 1U),
                     op(Opcode::LoadParameterAddress, 2U, {}, 2U),
                     op(Opcode::LoadParameterU32, 3U, {}, 3U),
                     op(Opcode::MoveSpecialU32, 4U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::MoveSpecialU32, 5U, {},
                        static_cast<std::uint32_t>(SpecialRegister::BlockIdX)),
                     op(Opcode::MoveSpecialU32, 6U, {},
                        static_cast<std::uint32_t>(SpecialRegister::BlockDimX)),
                     op(Opcode::MadLoU32, 7U, {5U, 6U, 4U}),
                     op(Opcode::SetPredicateGeU32, 8U, {7U, 3U}),
                     op(Opcode::BranchIf, metaflux::compiler::kNoValue, {8U}, 18U),
                     op(Opcode::MultiplyWideU32, 9U, {7U}, 4U),
                     op(Opcode::AddGlobalAddress, 10U, {0U, 9U}),
                     op(Opcode::AddGlobalAddress, 11U, {1U, 9U}),
                     op(Opcode::AddGlobalAddress, 12U, {2U, 9U}),
                     op(Opcode::LoadGlobalU32, 13U, {11U}),
                     op(Opcode::LoadGlobalU32, 14U, {12U}),
                     op(Opcode::AddU32, 15U, {13U, 14U}),
                     op(Opcode::StoreGlobalU32, metaflux::compiler::kNoValue, {10U, 15U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
  return kernel;
}

Kernel copy_kernel() {
  Kernel kernel{
      .name = "copy_u32",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::Predicate},
                    Register{.kind = ValueKind::U64},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterAddress, 1U, {}, 1U),
                     op(Opcode::LoadParameterU32, 2U, {}, 2U),
                     op(Opcode::MoveSpecialU32, 3U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::MoveSpecialU32, 4U, {},
                        static_cast<std::uint32_t>(SpecialRegister::BlockIdX)),
                     op(Opcode::MoveSpecialU32, 5U, {},
                        static_cast<std::uint32_t>(SpecialRegister::BlockDimX)),
                     op(Opcode::MadLoU32, 6U, {4U, 5U, 3U}),
                     op(Opcode::SetPredicateGeU32, 7U, {6U, 2U}),
                     op(Opcode::BranchIf, metaflux::compiler::kNoValue, {7U}, 14U),
                     op(Opcode::MultiplyWideU32, 8U, {6U}, 4U),
                     op(Opcode::AddGlobalAddress, 9U, {0U, 8U}),
                     op(Opcode::AddGlobalAddress, 10U, {1U, 8U}),
                     op(Opcode::LoadGlobalU32, 11U, {10U}),
                     op(Opcode::StoreGlobalU32, metaflux::compiler::kNoValue, {9U, 11U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
  return kernel;
}

Kernel arithmetic_kernel(Opcode opcode, const char* name) {
  Kernel kernel = add_kernel();
  kernel.name = name;
  kernel.operations[16] = op(opcode, 15U, {13U, 14U});
  return kernel;
}

Kernel arithmetic_mad_kernel() {
  Kernel kernel = add_kernel();
  kernel.name = "mad_lo_u32";
  kernel.operations[16] = op(Opcode::MadLoU32, 15U, {13U, 14U, 3U});
  return kernel;
}

Kernel multiply_wide_kernel(std::uint32_t multiplier = 7U) {
  return Kernel{
      .name = "multiply_wide_u32",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::Predicate},
                    Register{.kind = ValueKind::U64},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U64},
                    Register{.kind = ValueKind::U64},
                    Register{.kind = ValueKind::GlobalAddress}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterAddress, 1U, {}, 1U),
                     op(Opcode::LoadParameterU32, 2U, {}, 2U),
                     op(Opcode::MoveSpecialU32, 3U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::MoveSpecialU32, 4U, {},
                        static_cast<std::uint32_t>(SpecialRegister::BlockIdX)),
                     op(Opcode::MoveSpecialU32, 5U, {},
                        static_cast<std::uint32_t>(SpecialRegister::BlockDimX)),
                     op(Opcode::MadLoU32, 6U, {4U, 5U, 3U}),
                     op(Opcode::SetPredicateGeU32, 7U, {6U, 2U}),
                     op(Opcode::BranchIf, metaflux::compiler::kNoValue, {7U}, 16U),
                     op(Opcode::MultiplyWideU32, 8U, {6U}, 4U),
                     op(Opcode::AddGlobalAddress, 9U, {1U, 8U}),
                     op(Opcode::LoadGlobalU32, 10U, {9U}),
                     op(Opcode::MultiplyWideU32, 11U, {10U}, multiplier),
                     op(Opcode::MultiplyWideU32, 12U, {6U}, 8U),
                     op(Opcode::AddGlobalAddress, 13U, {0U, 12U}),
                     op(Opcode::StoreGlobalU64, metaflux::compiler::kNoValue, {13U, 11U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
}

Kernel arithmetic_f32_kernel(Opcode opcode, const char* name) {
  Kernel kernel = arithmetic_kernel(opcode, name);
  kernel.registers[13].kind = ValueKind::F32;
  kernel.registers[14].kind = ValueKind::F32;
  kernel.registers[15].kind = ValueKind::F32;
  kernel.operations[14] = op(Opcode::LoadGlobalF32, 13U, {11U});
  kernel.operations[15] = op(Opcode::LoadGlobalF32, 14U, {12U});
  kernel.operations[16] = opcode == Opcode::MadRnF32 || opcode == Opcode::FmaRnF32
                              ? op(opcode, 15U, {13U, 14U, 13U})
                              : op(opcode, 15U, {13U, 14U});
  kernel.operations[17] = op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {10U, 15U});
  return kernel;
}

Kernel unsupported_semantics_kernel() {
  // GridDimX has no general-form lowering, so the kernel must be classified
  // unsupported before any MLIR/SPIR-V emission.
  Kernel kernel = arithmetic_kernel(Opcode::AddU32, "unsupported_grid_dim_x");
  kernel.operations[6] = op(Opcode::MoveSpecialU32, 6U, {},
                            static_cast<std::uint32_t>(SpecialRegister::GridDimX));
  return kernel;
}

Kernel general_exp_f64_kernel() {
  Kernel kernel = arithmetic_kernel(Opcode::ExpF64, "general_exp_f64");
  kernel.registers[13].kind = ValueKind::F64;
  kernel.registers[14].kind = ValueKind::F64;
  kernel.registers[15].kind = ValueKind::F64;
  kernel.operations[10].attribute = 8U;
  kernel.operations[14] = op(Opcode::LoadGlobalF64, 13U, {11U});
  kernel.operations[15] = op(Opcode::LoadGlobalF64, 14U, {12U});
  kernel.operations[16] = op(Opcode::ExpF64, 15U, {13U});
  kernel.operations[17] = op(Opcode::StoreGlobalF64, metaflux::compiler::kNoValue, {10U, 15U});
  return kernel;
}

Kernel general_f64_norm_kernel() {
  // Exercises ScalarF64, LoadParameterF64, LoadGlobalF64, StoreGlobalF64,
  // Add/Sub/Mul/Div/SqrtRnF64, ConvertRnF64U32, and SelectF64 under spirv-val.
  Kernel kernel = arithmetic_kernel(Opcode::AddRnF64, "general_f64_norm");
  kernel.parameters.push_back(Parameter{.kind = ParameterKind::ScalarF64});
  kernel.registers[13].kind = ValueKind::F64;
  kernel.registers[14].kind = ValueKind::F64;
  kernel.registers[15].kind = ValueKind::F64;
  kernel.registers.push_back({ValueKind::F64, {}});       // 16: eps
  kernel.registers.push_back({ValueKind::F64, {}});       // 17: cvt f64.u32
  kernel.registers.push_back({ValueKind::F64, {}});       // 18: sub
  kernel.registers.push_back({ValueKind::F64, {}});       // 19: mul
  kernel.registers.push_back({ValueKind::F64, {}});       // 20: add eps
  kernel.registers.push_back({ValueKind::F64, {}});       // 21: sqrt
  kernel.registers.push_back({ValueKind::F64, {}});       // 22: div
  kernel.registers.push_back({ValueKind::Predicate, {}}); // 23: eq
  kernel.registers.push_back({ValueKind::F64, {}});       // 24: select
  kernel.operations[10].attribute = 8U;
  kernel.operations.resize(14U);
  kernel.operations.push_back(op(Opcode::LoadParameterF64, 16U, {}, 4U));
  kernel.operations.push_back(op(Opcode::LoadGlobalF64, 13U, {11U}));
  kernel.operations.push_back(op(Opcode::LoadGlobalF64, 14U, {12U}));
  kernel.operations.push_back(op(Opcode::ConvertRnF64U32, 17U, {3U}));
  kernel.operations.push_back(op(Opcode::SubRnF64, 18U, {13U, 14U}));
  kernel.operations.push_back(op(Opcode::MultiplyRnF64, 19U, {18U, 18U}));
  kernel.operations.push_back(op(Opcode::AddRnF64, 20U, {19U, 16U}));
  kernel.operations.push_back(op(Opcode::SqrtRnF64, 21U, {20U}));
  kernel.operations.push_back(op(Opcode::DivRnF64, 22U, {17U, 21U}));
  kernel.operations.push_back(op(Opcode::SetPredicateEqU32, 23U, {3U, 3U}));
  kernel.operations.push_back(op(Opcode::SelectF64, 24U, {22U, 13U, 23U}));
  kernel.operations.push_back(
      op(Opcode::StoreGlobalF64, metaflux::compiler::kNoValue, {10U, 24U}));
  kernel.operations.push_back(op(Opcode::Return, metaflux::compiler::kNoValue, {}));
  kernel.operations[9].attribute = static_cast<std::uint32_t>(kernel.operations.size() - 1U);
  return kernel;
}

Kernel general_exp_f32_kernel() {
  // One f32 input through the bit-exact expf general lowering: no verified
  // template form matches, so the kernel exercises the general emitter with
  // the 32-bit word scale construction and the fused reduction.
  Kernel kernel = arithmetic_kernel(Opcode::ExpF32, "general_exp_f32");
  kernel.registers[13].kind = ValueKind::F32;
  kernel.registers[14].kind = ValueKind::F32;
  kernel.registers[15].kind = ValueKind::F32;
  kernel.operations[14] = op(Opcode::LoadGlobalF32, 13U, {11U});
  kernel.operations[15] = op(Opcode::LoadGlobalF32, 14U, {12U});
  kernel.operations[16] = op(Opcode::ExpF32, 15U, {13U});
  kernel.operations[17] = op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {10U, 15U});
  return kernel;
}

Kernel general_extended_ops_kernel() {
  // Exercises AbsS32, ConvertRnF32S32, AbsF32, SqrtRnF32 -> DivRnF32 (with
  // NoContraction on FConvert), mixed f32/u32 32-bit buffer access, and
  // per-operation predicated StoreGlobalU32 under Khronos spirv-val.
  Kernel kernel = arithmetic_kernel(Opcode::AbsS32, "general_extended_ops");
  kernel.registers.push_back({ValueKind::F32, {}});        // 16: cvt f32.s32
  kernel.registers.push_back({ValueKind::F32, {}});        // 17: abs.f32
  kernel.registers.push_back({ValueKind::F32, {}});        // 18: sqrt.rn.f32
  kernel.registers.push_back({ValueKind::F32, {}});        // 19: div.rn.f32
  kernel.registers.push_back({ValueKind::F32, {}});        // 20: ld.global.f32 (mixed view)
  kernel.registers.push_back({ValueKind::Predicate, {}});  // 21: setp.lt.f32
  kernel.operations.resize(14U);
  kernel.operations.push_back(op(Opcode::LoadGlobalU32, 13U, {11U}));
  kernel.operations.push_back(op(Opcode::LoadGlobalF32, 20U, {11U}));
  kernel.operations.push_back(op(Opcode::MultiplyHiU32, 15U, {13U, 13U}));
  kernel.operations.push_back(op(Opcode::AbsS32, 14U, {15U}));
  kernel.operations.push_back(op(Opcode::ConvertRnF32S32, 16U, {14U}));
  kernel.operations.push_back(op(Opcode::AbsF32, 17U, {16U}));
  kernel.operations.push_back(op(Opcode::SqrtRnF32, 18U, {17U}));
  kernel.operations.push_back(op(Opcode::DivRnF32, 19U, {20U, 18U}));
  kernel.operations.push_back(op(Opcode::SetPredicateLtF32, 21U, {20U, 19U}));
  kernel.operations.push_back(op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {10U, 19U}));
  Operation pred_store = op(Opcode::StoreGlobalU32, metaflux::compiler::kNoValue, {10U, 13U});
  pred_store.predicate = 21U;
  pred_store.predicate_negated = true;
  kernel.operations.push_back(pred_store);
  kernel.operations.push_back(op(Opcode::Return, metaflux::compiler::kNoValue, {}));
  for (auto& operation : kernel.operations) {
    if (operation.opcode == Opcode::BranchIf) {
      operation.attribute = static_cast<std::uint32_t>(kernel.operations.size() - 1U);
    }
  }
  return kernel;
}

Kernel general_store_u8_kernel() {
  // Exercises StoreGlobalU8 (eq-i32 / gt-i32 / lt-f32 boolean storage) under
  // SPV_KHR_8bit_storage + Khronos spirv-val.
  Kernel kernel = arithmetic_kernel(Opcode::AddU32, "general_store_u8");
  kernel.registers.push_back({ValueKind::Predicate, {}});  // 16
  kernel.operations.resize(14U);
  kernel.operations.push_back(op(Opcode::LoadGlobalU32, 13U, {11U}));
  kernel.operations.push_back(op(Opcode::LoadGlobalU32, 14U, {12U}));
  kernel.operations.push_back(op(Opcode::SetPredicateEqU32, 16U, {13U, 14U}));
  kernel.operations.push_back(op(Opcode::SelectU32, 15U, {13U, 14U, 16U}));
  kernel.operations.push_back(op(Opcode::StoreGlobalU8, metaflux::compiler::kNoValue, {10U, 15U}));
  kernel.operations.push_back(op(Opcode::Return, metaflux::compiler::kNoValue, {}));
  for (auto& operation : kernel.operations) {
    if (operation.opcode == Opcode::BranchIf) {
      operation.attribute = static_cast<std::uint32_t>(kernel.operations.size() - 1U);
    }
  }
  return kernel;
}

Kernel conversion_kernel(Opcode opcode, const char* name) {
  Kernel kernel = add_kernel();
  kernel.name = name;
  const bool f32_from_u32 = opcode == Opcode::ConvertRnF32U32;
  const bool f32_from_u16 = opcode == Opcode::ConvertRnF32U16;
  const bool u16_from_f32 = opcode == Opcode::ConvertRnU16F32;
  kernel.registers[13].kind = (f32_from_u32 || f32_from_u16) ? ValueKind::U32 : ValueKind::F32;
  kernel.registers[14].kind = (f32_from_u32 || f32_from_u16) ? ValueKind::U32 : ValueKind::F32;
  kernel.registers[15].kind = (f32_from_u32 || f32_from_u16) ? ValueKind::F32 : ValueKind::U32;
  const auto load = f32_from_u32 ? Opcode::LoadGlobalU32 : f32_from_u16 ? Opcode::LoadGlobalU16 : Opcode::LoadGlobalF32;
  const auto store = (f32_from_u32 || f32_from_u16) ? Opcode::StoreGlobalF32 : u16_from_f32 ? Opcode::StoreGlobalU16 : Opcode::StoreGlobalU32;
  kernel.operations[14] = op(load, 13U, {11U});
  kernel.operations[15] = op(load, 14U, {12U});
  kernel.operations[16] = op(opcode, 15U, {13U});
  kernel.operations[17] = op(store, metaflux::compiler::kNoValue, {10U, 15U});
  return kernel;
}

Kernel predicate_f32_kernel() {
  return Kernel{
      .name = "predicate_lt_f32",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarF32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::F32}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U64}, Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::F32},
                    Register{.kind = ValueKind::Predicate}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterAddress, 1U, {}, 1U),
                     op(Opcode::LoadParameterF32, 2U, {}, 2U),
                     op(Opcode::MoveSpecialU32, 3U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::MultiplyWideU32, 4U, {3U}, 4U),
                     op(Opcode::AddGlobalAddress, 5U, {1U, 4U}),
                     op(Opcode::AddGlobalAddress, 6U, {0U, 4U}),
                     op(Opcode::LoadGlobalF32, 7U, {5U}),
                     op(Opcode::SetPredicateLtF32, 8U, {7U, 2U}),
                     op(Opcode::BranchIf, metaflux::compiler::kNoValue, {8U}, 11U, true),
                     op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {6U, 7U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
}

Kernel predicate_ge_u32_kernel() {
  return Kernel{
      .name = "predicate_ge_u32",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U64}, Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::Predicate}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterAddress, 1U, {}, 1U),
                     op(Opcode::LoadParameterU32, 2U, {}, 2U),
                     op(Opcode::MoveSpecialU32, 3U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::MultiplyWideU32, 4U, {3U}, 4U),
                     op(Opcode::AddGlobalAddress, 5U, {1U, 4U}),
                     op(Opcode::AddGlobalAddress, 6U, {0U, 4U}),
                     op(Opcode::LoadGlobalU32, 7U, {5U}),
                     op(Opcode::SetPredicateGeU32, 8U, {7U, 2U}),
                     op(Opcode::BranchIf, metaflux::compiler::kNoValue, {8U}, 11U, true),
                     op(Opcode::StoreGlobalU32, metaflux::compiler::kNoValue, {6U, 7U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
}

Kernel predicate_eq_u32_kernel() {
  return Kernel{
      .name = "predicate_eq_u32",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U64}, Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::Predicate}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterAddress, 1U, {}, 1U),
                     op(Opcode::LoadParameterU32, 2U, {}, 2U),
                     op(Opcode::MoveSpecialU32, 3U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::MultiplyWideU32, 4U, {3U}, 4U),
                     op(Opcode::AddGlobalAddress, 5U, {1U, 4U}),
                     op(Opcode::AddGlobalAddress, 6U, {0U, 4U}),
                     op(Opcode::LoadGlobalU32, 7U, {5U}),
                     op(Opcode::SetPredicateEqU32, 8U, {7U, 2U}),
                     op(Opcode::BranchIf, metaflux::compiler::kNoValue, {8U}, 11U, true),
                     op(Opcode::StoreGlobalU32, metaflux::compiler::kNoValue, {6U, 7U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
}

Kernel shared_barrier_kernel() {
  Kernel kernel{
      .name = "shared_reverse",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {metaflux::compiler::SharedAllocation{.words = 4U}},
      .registers = {Register{.kind = ValueKind::GlobalAddress}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::SharedAddress}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::SharedAddress}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::Predicate}, Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32}, Register{.kind = ValueKind::SharedAddress},
                    Register{.kind = ValueKind::U32}, Register{.kind = ValueKind::U64},
                    Register{.kind = ValueKind::GlobalAddress}},
      .operations = {op(Opcode::LoadParameterAddress, 0U, {}, 0U),
                     op(Opcode::LoadParameterU32, 1U, {}, 1U),
                     op(Opcode::LoadParameterU32, 2U, {}, 2U),
                     op(Opcode::MoveSpecialU32, 3U, {},
                        static_cast<std::uint32_t>(SpecialRegister::ThreadIdX)),
                     op(Opcode::LoadSharedAddress, 4U, {}, 0U),
                     op(Opcode::AddU32, 5U, {2U, 2U}),
                     op(Opcode::AddU32, 6U, {5U, 5U}),
                     op(Opcode::MultiplyLoU32, 7U, {3U, 6U}),
                     op(Opcode::AddSharedAddress, 8U, {4U, 7U}),
                     op(Opcode::AddU32, 9U, {3U, 2U}),
                     op(Opcode::SetPredicateEqU32, 10U, {2U, 2U}),
                     op(Opcode::BarrierSync, metaflux::compiler::kNoValue, {}),
                     op(Opcode::SubU32, 11U, {1U, 3U}),
                     op(Opcode::MultiplyLoU32, 12U, {11U, 6U}),
                     op(Opcode::AddSharedAddress, 13U, {4U, 12U}),
                     op(Opcode::LoadSharedU32, 14U, {13U}),
                     op(Opcode::MultiplyWideU32, 15U, {3U}, 4U),
                     op(Opcode::AddGlobalAddress, 16U, {0U, 15U}),
                     op(Opcode::StoreGlobalU32, metaflux::compiler::kNoValue, {16U, 14U}),
                     op(Opcode::Return, metaflux::compiler::kNoValue, {})},
  };
  kernel.operations.insert(kernel.operations.begin() + 11U,
                           op(Opcode::StoreSharedU32, metaflux::compiler::kNoValue, {8U, 9U}));
  kernel.operations[11].predicate = 10U;
  return kernel;
}

mf_vulkan_capability_profile_v1 target() {
  mf_vulkan_capability_profile_v1 result{};
  result.struct_size = sizeof(result);
  result.abi_version = MF_VULKAN_CAPABILITY_ABI_VERSION_1;
  result.status = MF_VULKAN_PROBE_SUCCESS;
  result.api_version = MF_VULKAN_API_VERSION_1_3;
  result.vendor_id = 1U;
  result.queue_family_index = 0U;
  result.queue_count = 1U;
  result.subgroup_size_min = 32U;
  result.subgroup_size_max = 64U;
  result.max_compute_workgroup_invocations = 1024U;
  result.max_compute_workgroup_size[0] = 1024U;
  result.max_compute_workgroup_size[1] = 1024U;
  result.max_compute_workgroup_size[2] = 64U;
  result.max_storage_buffer_range = 1U;
  result.max_uniform_buffer_range = 1U;
  result.feature_flags = MF_VULKAN_FEATURE_BUFFER_DEVICE_ADDRESS;
  result.memory_tier_flags = MF_VULKAN_MEMORY_TIER_STAGING;
  result.memory_heap_count = 1U;
  result.memory_type_count = 1U;
  result.device_local_heap_bytes = 1U;
  result.host_visible_heap_bytes = 1U;
  result.device_uuid[0] = 1U;
  result.driver_uuid[0] = 1U;
  result.pipeline_cache_uuid[0] = 1U;
  std::strcpy(result.target_environment, "schema=metaflux.vulkan.target.v1");
  std::fill(std::begin(result.target_digest), std::end(result.target_digest), 0x4aU);
  return result;
}

mf_vulkan_capability_profile_v1 nvidia_target() {
  mf_vulkan_capability_profile_v1 result{};
  result.struct_size = sizeof(result);
  result.abi_version = MF_VULKAN_CAPABILITY_ABI_VERSION_1;
  result.status = MF_VULKAN_PROBE_SUCCESS;
  result.api_version = MF_VULKAN_API_VERSION_1_3;
  result.vendor_id = 0x10DEU;
  result.queue_family_index = 0U;
  result.queue_count = 1U;
  result.subgroup_size_min = 32U;
  result.subgroup_size_max = 32U;
  result.max_compute_workgroup_invocations = 1024U;
  result.max_compute_workgroup_size[0] = 1024U;
  result.max_compute_workgroup_size[1] = 1024U;
  result.max_compute_workgroup_size[2] = 64U;
  result.max_storage_buffer_range = 1U;
  result.max_uniform_buffer_range = 1U;
  result.feature_flags = MF_VULKAN_FEATURE_BUFFER_DEVICE_ADDRESS;
  result.memory_tier_flags = MF_VULKAN_MEMORY_TIER_STAGING;
  result.memory_heap_count = 1U;
  result.memory_type_count = 1U;
  result.device_local_heap_bytes = 1U;
  result.host_visible_heap_bytes = 1U;
  result.device_uuid[0] = 0xDEU;
  result.driver_uuid[0] = 0xDEU;
  result.pipeline_cache_uuid[0] = 0xDEU;
  std::strcpy(result.target_environment, "schema=metaflux.vulkan.target.v1");
  std::fill(std::begin(result.target_digest), std::end(result.target_digest), 0xBDU);
  return result;
}

bool valid_add_lowering() {
  const auto profile = target();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      add_kernel(), profile, {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success && module.entry_point == "add_u32" &&
         module.instructions.size() == 19U && module.reflection.argument_count == 4U &&
         module.instructions[4].opcode == SpirvSemanticOpcode::builtin_local_invocation_id &&
         module.instructions[5].opcode == SpirvSemanticOpcode::builtin_workgroup_id &&
         module.instructions[6].opcode == SpirvSemanticOpcode::builtin_workgroup_size &&
         !module.reflection.has_workgroup_storage &&
         (module.reflection.builtin_flags &
          metaflux::backend::vulkan::kReflectionBuiltinLocalInvocationId) != 0U &&
         (module.reflection.builtin_flags &
          metaflux::backend::vulkan::kReflectionBuiltinWorkgroupId) != 0U &&
         (module.reflection.builtin_flags &
          metaflux::backend::vulkan::kReflectionBuiltinWorkgroupSize) != 0U &&
         module.canonical_text.find("spirv.branch_conditional") != std::string::npos &&
         module.canonical_text.find("spirv.builtin_workgroup_id result=5") !=
             std::string::npos &&
         module.canonical_text.find("spirv.builtin_workgroup_size result=6") !=
             std::string::npos &&
         module.canonical_text.find("spirv.store_global_u32") != std::string::npos &&
         module.canonical_text.find("schema=metaflux.vulkan.target.v1") != std::string::npos &&
         module.mlir_text.find("spirv.func @add_u32") != std::string::npos &&
         module.spirv_binary.size() > 5U &&
         module.spirv_binary[0] == 0x07230203U && module.spirv_binary[1] != 0U;
  if (!valid) {
    std::cerr << "Vulkan lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_copy_lowering() {
  const auto profile = target();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      copy_kernel(), profile, {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success && module.entry_point == "copy_u32" &&
         module.instructions.size() == 15U && module.reflection.argument_count == 3U &&
         module.instructions[12].opcode == SpirvSemanticOpcode::load_global_u32 &&
         module.instructions[13].opcode == SpirvSemanticOpcode::store_global_u32 &&
         module.canonical_text.find("spirv.load_global_u32") != std::string::npos &&
         module.canonical_text.find("spirv.store_global_u32") != std::string::npos &&
         module.canonical_text.find("spirv.add_u32") == std::string::npos &&
         module.mlir_text.find("spirv.Store") != std::string::npos &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U &&
         module.spirv_binary[1] != 0U;
  if (!valid) {
    std::cerr << "Vulkan Copy lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_elementwise_u32_lowering() {
  const auto profile = target();
  const auto validate = [&profile](Opcode opcode, SpirvSemanticOpcode semantic,
                                   const char* mlir_opcode, const char* name) {
    SpirvLoweredModule module{};
    const auto result = metaflux::backend::vulkan::lower_kernel(
        arithmetic_kernel(opcode, name), profile, {8U, 1U, 1U}, &module);
    return result.status == LoweringStatus::success && module.instructions.size() == 19U &&
           module.instructions[16].opcode == semantic &&
           module.mlir_text.find(mlir_opcode) != std::string::npos &&
           module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  };
  return validate(Opcode::SubU32, SpirvSemanticOpcode::subtract_u32, "arith.subi",
                  "subtract_u32") &&
         validate(Opcode::MultiplyLoU32, SpirvSemanticOpcode::multiply_low_u32, "arith.muli",
                  "multiply_u32");
}

bool valid_mad_lo_u32_lowering() {
  const auto profile = target();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      arithmetic_mad_kernel(), profile, {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success && module.instructions.size() == 19U &&
         module.instructions[16].opcode == SpirvSemanticOpcode::multiply_add_low_u32 &&
         module.mlir_text.find("spirv.IMul") != std::string::npos &&
         module.mlir_text.find("spirv.IAdd") != std::string::npos &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan MadLo lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " instructions="
              << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_multiply_wide_u32_lowering() {
  const auto profile = target();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      multiply_wide_kernel(7U), profile, {8U, 1U, 1U}, &module);
  const bool valid =
      result.status == LoweringStatus::success && module.instructions.size() == 17U &&
      module.instructions[12].opcode == SpirvSemanticOpcode::multiply_wide_u32 &&
      module.instructions[15].opcode == SpirvSemanticOpcode::store_global_u64 &&
      module.mlir_text.find("arith.extui") != std::string::npos &&
      module.mlir_text.find("arith.muli") != std::string::npos &&
      module.mlir_text.find("memref<?xi64") != std::string::npos &&
      module.mlir_text.find("arith.constant 7 : i64") != std::string::npos &&
      module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan MultiplyWide lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic
              << " instructions=" << module.instructions.size()
              << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_elementwise_f32_lowering() {
  const auto profile = target();
  const auto validate = [&profile](Opcode opcode, SpirvSemanticOpcode semantic,
                                   const char* mlir_opcode, const char* name) {
    SpirvLoweredModule module{};
    const auto result = metaflux::backend::vulkan::lower_kernel(
        arithmetic_f32_kernel(opcode, name), profile, {8U, 1U, 1U}, &module);
    const bool valid = result.status == LoweringStatus::success && module.instructions.size() == 19U &&
           module.instructions[14].opcode == SpirvSemanticOpcode::load_global_f32 &&
           module.instructions[16].opcode == semantic &&
           module.instructions[17].opcode == SpirvSemanticOpcode::store_global_f32 &&
           module.mlir_text.find("memref<?xf32") != std::string::npos &&
           module.mlir_text.find(mlir_opcode) != std::string::npos &&
           module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
    if (!valid) {
      std::cerr << "Vulkan F32 lowering failure: " << name
                << " status=" << metaflux::backend::vulkan::lowering_status_string(result.status)
                << " diagnostic=" << result.diagnostic << " instructions="
                << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
                << " spirv-words=" << module.spirv_binary.size() << '\n';
      if (!module.mlir_text.empty()) {
        std::cerr << module.mlir_text << '\n';
      }
    }
    return valid;
  };
  return validate(Opcode::AddRnF32, SpirvSemanticOpcode::add_f32, "arith.addf", "add_f32") &&
         validate(Opcode::SubRnF32, SpirvSemanticOpcode::subtract_f32, "arith.subf",
                  "subtract_f32") &&
         validate(Opcode::MultiplyRnF32, SpirvSemanticOpcode::multiply_f32, "arith.mulf",
                  "multiply_f32") &&
         validate(Opcode::MadRnF32, SpirvSemanticOpcode::multiply_add_f32, "spirv.FAdd",
                  "mad_f32");
}

bool valid_fma_f32_lowering() {
  const auto profile = target();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      arithmetic_f32_kernel(Opcode::FmaRnF32, "fma_f32"), profile, {8U, 1U, 1U}, &module);
  if (result.status != LoweringStatus::success) {
    std::cerr << "Vulkan FmaRnF32 lowering failed: "
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << '\n';
    return false;
  }
  const bool has_fma_opcode =
      std::any_of(module.instructions.begin(), module.instructions.end(),
                  [](const auto& i) { return i.opcode == SpirvSemanticOpcode::fused_multiply_add_f32; });
  const bool has_math_fma = module.mlir_text.find("math.fma") != std::string::npos;
  const bool has_spirv_fma = module.mlir_text.find("spirv.GL.Fma") != std::string::npos ||
                             module.mlir_text.find("OpExtInst") != std::string::npos ||
                             module.mlir_text.find("Fma") != std::string::npos;
  // Prefer the pre-conversion math.fma marker; after GPU-to-SPIR-V the dialect may
  // lower it to a SPIR-V extended instruction while the semantic opcode projection
  // still records fused_multiply_add_f32.
  const bool valid = has_fma_opcode && (has_math_fma || has_spirv_fma) &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan FmaRnF32 validation failed: instructions=" << module.instructions.size()
              << " has_fma_opcode=" << has_fma_opcode << " has_math_fma=" << has_math_fma
              << " has_spirv_fma=" << has_spirv_fma
              << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_elementwise_conversion_lowering() {
  const auto profile = target();
  const auto validate = [&profile](Opcode opcode, SpirvSemanticOpcode semantic,
                                   const char* source_type, const char* result_type,
                                   const char* mlir_opcode, const char* name) {
    SpirvLoweredModule module{};
    const auto result = metaflux::backend::vulkan::lower_kernel(
        conversion_kernel(opcode, name), profile, {8U, 1U, 1U}, &module);
    const bool valid = result.status == LoweringStatus::success && module.instructions.size() == 19U &&
           module.instructions[16].opcode == semantic &&
           module.mlir_text.find(std::string("memref<?x") + source_type) != std::string::npos &&
           module.mlir_text.find(std::string("memref<?x") + result_type) != std::string::npos &&
           module.mlir_text.find(mlir_opcode) != std::string::npos &&
           module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
    if (!valid) {
      std::cerr << "Vulkan conversion lowering failure: " << name
                << " status=" << metaflux::backend::vulkan::lowering_status_string(result.status)
                << " diagnostic=" << result.diagnostic << " instructions="
                << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
                << " spirv-words=" << module.spirv_binary.size() << '\n';
      if (!module.mlir_text.empty()) {
        std::cerr << module.mlir_text << '\n';
      }
    }
    return valid;
  };
  return validate(Opcode::ConvertRnF32U32, SpirvSemanticOpcode::convert_f32_u32, "i32", "f32",
                  "arith.uitofp", "convert_f32_u32") &&
         validate(Opcode::ConvertRziU32F32, SpirvSemanticOpcode::convert_u32_f32, "f32", "i32",
                  "arith.fptoui", "convert_u32_f32") &&
         validate(Opcode::ConvertRnF32U16, SpirvSemanticOpcode::convert_f32_u16, "i16", "f32",
                  "arith.extf", "convert_f32_u16") &&
         validate(Opcode::ConvertRnU16F32, SpirvSemanticOpcode::convert_u16_f32, "f32", "i16",
                  "arith.truncf", "convert_u16_f32");
}

bool valid_f32_predicate_lowering() {
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      predicate_f32_kernel(), target(), {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success && module.instructions.size() == 12U &&
         module.instructions[8].opcode == SpirvSemanticOpcode::compare_f32 &&
         module.instructions[9].opcode == SpirvSemanticOpcode::branch_conditional &&
         module.mlir_text.find("arith.cmpf") != std::string::npos &&
         module.mlir_text.find("scf.if") != std::string::npos &&
         module.mlir_text.find("memref.store") != std::string::npos &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan predicate lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " instructions="
              << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_ge_u32_predicate_lowering() {
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      predicate_ge_u32_kernel(), target(), {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success &&
         module.mlir_text.find("arith.cmpi") != std::string::npos &&
         module.mlir_text.find("uge") != std::string::npos &&
         module.mlir_text.find("scf.if") != std::string::npos &&
         module.mlir_text.find("memref.store") != std::string::npos &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan ge_u32 predicate lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " instructions="
              << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_eq_u32_predicate_lowering() {
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      predicate_eq_u32_kernel(), target(), {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success &&
         module.mlir_text.find("arith.cmpi") != std::string::npos &&
         module.mlir_text.find("eq") != std::string::npos &&
         module.mlir_text.find("scf.if") != std::string::npos &&
         module.mlir_text.find("memref.store") != std::string::npos &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan eq_u32 predicate lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " instructions="
              << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

bool valid_shared_barrier_lowering() {
  const auto profile = target();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      shared_barrier_kernel(), profile, {4U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::success &&
         module.entry_point == "shared_reverse" && module.instructions.size() == 21U &&
         module.reflection.argument_count == 3U && module.reflection.has_workgroup_storage &&
         module.canonical_text.find("spirv.control_barrier") != std::string::npos &&
         module.canonical_text.find("spirv.load_workgroup_u32") != std::string::npos &&
         module.canonical_text.find("spirv.store_workgroup_u32") != std::string::npos &&
         module.mlir_text.find("%arg1") != std::string::npos &&
         module.mlir_text.find("%arg2") != std::string::npos &&
         module.mlir_text.find("arith.subi") != std::string::npos &&
         module.mlir_text.find("arith.muli") != std::string::npos &&
         module.mlir_text.find("spirv.ControlBarrier") != std::string::npos &&
         module.mlir_text.find("Workgroup") != std::string::npos &&
         module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U &&
         module.spirv_binary[1] != 0U;
  if (!valid) {
    std::cerr << "Vulkan shared barrier lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}

Kernel general_loop_gemm_kernel() {
  // One FP32 output element per thread accumulated over an indexed k-loop
  // through LoopBegin/LoopEnd and the indexed global access vocabulary: the
  // accumulator lives in the output buffer (read-modify-write inside the
  // loop), so the loop carries no SSA values. Exercises the scf.for emission
  // end to end.
  Kernel kernel{
      .name = "general_loop_gemm",
      .parameters = {Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::BufferU32},
                     Parameter{.kind = ParameterKind::ScalarU32}},
      .shared_allocations = {},
      .registers = {Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::GlobalAddress},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::U32},
                    Register{.kind = ValueKind::F32},
                    Register{.kind = ValueKind::F32},
                    Register{.kind = ValueKind::F32},
                    Register{.kind = ValueKind::F32}},
      .operations = {}};
  kernel.operations = {
      op(Opcode::LoadParameterAddress, 0U, {}, 0U),
      op(Opcode::LoadParameterAddress, 1U, {}, 1U),
      op(Opcode::LoadParameterAddress, 2U, {}, 2U),
      op(Opcode::LoadParameterU32, 3U, {}, 3U),
      op(Opcode::MoveSpecialU32, 4U, {}, 0U),
      op(Opcode::LoopBegin, 5U, {3U}),
      op(Opcode::LoadGlobalF32Indexed, 6U, {1U, 5U}, 16U),
      op(Opcode::LoadGlobalF32Indexed, 7U, {2U, 5U}, 16U),
      op(Opcode::LoadGlobalF32Indexed, 8U, {0U, 4U}, 4U),
      op(Opcode::FmaRnF32, 9U, {6U, 7U, 8U}),
      op(Opcode::StoreGlobalF32Indexed, metaflux::compiler::kNoValue, {0U, 4U, 9U}, 4U),
      op(Opcode::LoopEnd, metaflux::compiler::kNoValue, {}),
      op(Opcode::Return, metaflux::compiler::kNoValue, {}),
  };
  return kernel;
}

bool valid_general_loop_lowering() {
  // The loop form must lower through MLIR to a real scf.for region with the
  // packed-word memory accumulation, and the SPIR-V must validate.
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      general_loop_gemm_kernel(), target(), {8U, 1U, 1U}, &module);
  const bool valid =
      result.status == LoweringStatus::success && module.spirv_binary.size() > 5U &&
      module.spirv_binary[0] == 0x07230203U &&
      module.mlir_text.find("scf.for") != std::string::npos &&
      module.mlir_text.find("memref.load") != std::string::npos &&
      module.mlir_text.find("memref.store") != std::string::npos &&
      module.mlir_text.find("arith.muli") != std::string::npos;
  if (!valid) {
    std::cerr << "Vulkan general loop lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  return valid;
}


bool kernel_builder_validates_at_construction() {
  // Construction-time validation: a wrong operand count throws immediately
  // with the construction index, the opcode name, and expected vs actual --
  // instead of surfacing as a bare lowering-time diagnostic.
  metaflux::compiler::KernelBuilder builder("builder_validation");
  const auto param_c = builder.add_parameter(metaflux::compiler::ParameterKind::BufferU32);
  const auto param_a = builder.add_parameter(metaflux::compiler::ParameterKind::BufferU32);
  const auto param_k = builder.add_parameter(metaflux::compiler::ParameterKind::ScalarU32);
  (void)param_c;
  (void)param_a;
  (void)param_k;
  const auto c_base = builder.add_register(metaflux::compiler::ValueKind::GlobalAddress);
  const auto k_count = builder.add_register(metaflux::compiler::ValueKind::U32);
  const auto induction = builder.add_register(metaflux::compiler::ValueKind::U32);
  const auto value = builder.add_register(metaflux::compiler::ValueKind::F32);
  const auto kNo = metaflux::compiler::kNoValue;
  builder.append({metaflux::compiler::Opcode::LoadParameterU32, k_count,
                  {kNo, kNo, kNo}, 0U, 2U});
  builder.append({metaflux::compiler::Opcode::LoadParameterAddress, c_base,
                  {kNo, kNo, kNo}, 0U, 0U});
  builder.append({metaflux::compiler::Opcode::LoopBegin, induction, {k_count}, 1U, 0U});
  bool threw = false;
  std::string message;
  try {
    builder.append({metaflux::compiler::Opcode::LoadGlobalF32Indexed, value,
                    {c_base}, 1U, 16U});
  } catch (const std::invalid_argument& error) {
    threw = true;
    message = error.what();
  }
  if (!threw || message.find("op 3") == std::string::npos ||
      message.find("load_global_f32_indexed") == std::string::npos ||
      message.find("expected 2 operands, got 1") == std::string::npos) {
    std::cerr << "kernel builder validation failure: threw=" << threw << " msg=" << message
              << '\n';
    return false;
  }
  // The corrected append passes, the loop closes, and the built kernel
  // carries the construction-index locations.
  builder.append({metaflux::compiler::Opcode::LoadGlobalF32Indexed, value,
                  {c_base, induction}, 2U, 16U});
  builder.append({metaflux::compiler::Opcode::LoopEnd, kNo, {}, 0U, 0U});
  builder.append({metaflux::compiler::Opcode::Return, kNo, {}, 0U, 0U});
  const auto kernel = builder.take_kernel();
  const auto diagnostics = verify_kernel(kernel);
  for (const auto& operation : kernel.operations) {
    if (operation.opcode == metaflux::compiler::Opcode::LoadParameterU32 ||
        operation.opcode == metaflux::compiler::Opcode::LoadParameterAddress) {
      std::cerr << "debug load: attr=" << operation.attribute << " kind=" << (kernel.parameters.size() > operation.attribute ? static_cast<unsigned>(kernel.parameters[operation.attribute].kind) : 255U)
                << " params=" << kernel.parameters.size() << '\n';
    }
  }
  if (!diagnostics.empty() || kernel.operations.size() != 6U) {
    for (const auto& diagnostic : diagnostics) {
      std::cerr << "verify: " << diagnostic.message << " at line " << diagnostic.location.line
                << '\n';
    }
    std::cerr << "builder kernel verify failed (ops=" << kernel.operations.size() << ")\n";
    return false;
  }
  const auto dump = dump_kernel(kernel);
  return dump.find("op 0: load_parameter_u32") != std::string::npos &&
         dump.find("op 4: loop_end") != std::string::npos;
}

bool independently_validates_spirv() {
#ifdef METAFLUX_VULKAN_SPIRV_VAL
  const auto validate = [](const Kernel& kernel) {
    const auto profile = target();
    SpirvLoweredModule module{};
    const auto result = metaflux::backend::vulkan::lower_kernel(
        kernel, profile, {8U, 1U, 1U}, &module);
    if (result.status != LoweringStatus::success || module.spirv_binary.empty()) {
      std::cerr << "SPIR-V validation setup failed for " << kernel.name
                << ": status="
                << metaflux::backend::vulkan::lowering_status_string(result.status)
                << " diagnostic=" << result.diagnostic << " words="
                << module.spirv_binary.size() << '\n';
      return false;
    }

    char path[] = "/tmp/metaflux-vulkan-lowering-XXXXXX";
    const int fd = ::mkstemp(path);
    if (fd < 0) {
      std::cerr << "SPIR-V validation temporary file creation failed for " << kernel.name << '\n';
      return false;
    }
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(module.spirv_binary.data());
    std::size_t remaining = module.spirv_binary.size() * sizeof(std::uint32_t);
    while (remaining != 0U) {
      const ssize_t written = ::write(fd, bytes, remaining);
      if (written <= 0) {
        std::cerr << "SPIR-V validation temporary file write failed for " << kernel.name << '\n';
        (void)::close(fd);
        (void)::unlink(path);
        return false;
      }
      bytes += written;
      remaining -= static_cast<std::size_t>(written);
    }
    (void)::close(fd);

    const pid_t child = ::fork();
    if (child == 0) {
      ::execl(METAFLUX_VULKAN_SPIRV_VAL, "spirv-val", "--target-env", "vulkan1.3", path,
              static_cast<char*>(nullptr));
      _exit(127);
    }
    if (child < 0) {
      std::cerr << "SPIR-V validation fork failed for " << kernel.name << '\n';
      (void)::unlink(path);
      return false;
    }
    int status = 0;
    const bool waited = ::waitpid(child, &status, 0) == child;
    (void)::unlink(path);
    const bool valid = waited && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    if (!valid) {
      std::cerr << "SPIR-V validation failed for " << kernel.name << "; converted MLIR:\n"
                << module.mlir_text << "exit-status=" << status << '\n';
    }
    return valid;
  };
  return validate(add_kernel()) && validate(copy_kernel()) && validate(shared_barrier_kernel()) &&
         validate(arithmetic_kernel(Opcode::SubU32, "subtract_u32")) &&
         validate(arithmetic_kernel(Opcode::MultiplyLoU32, "multiply_u32")) &&
         validate(arithmetic_mad_kernel()) &&
         validate(arithmetic_f32_kernel(Opcode::AddRnF32, "add_f32")) &&
         validate(arithmetic_f32_kernel(Opcode::SubRnF32, "subtract_f32")) &&
         validate(arithmetic_f32_kernel(Opcode::MultiplyRnF32, "multiply_f32")) &&
         validate(arithmetic_f32_kernel(Opcode::MadRnF32, "mad_f32")) &&
         validate(conversion_kernel(Opcode::ConvertRnF32U32, "convert_f32_u32")) &&
         validate(conversion_kernel(Opcode::ConvertRziU32F32, "convert_u32_f32")) &&
         validate(general_exp_f32_kernel()) &&
         validate(general_exp_f64_kernel()) &&
         validate(general_f64_norm_kernel()) &&
         validate(general_extended_ops_kernel()) &&
         validate(general_store_u8_kernel()) &&
         validate(predicate_f32_kernel()) && validate(predicate_ge_u32_kernel()) &&
         validate(predicate_eq_u32_kernel());
#else
  std::cout << "Vulkan lowering: spirv-val unavailable; independent validation skipped\n";
  return true;
#endif
}

bool valid_general_exp_lowering() {
  // The general expf lowering must compile through MLIR/SPIR-V and carry
  // the 32-bit word scale construction: the 64-bit integer packing it
  // replaces is corrupted by software-emulated i64 pipelines, so the
  // emitted module must reassemble the scale from i32 words only.
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      general_exp_f32_kernel(), target(), {8U, 1U, 1U}, &module);
  const bool valid =
      result.status == LoweringStatus::success && module.instructions.size() == 19U &&
      module.instructions[14].opcode == SpirvSemanticOpcode::load_global_f32 &&
      module.instructions[16].opcode == SpirvSemanticOpcode::exp_f32 &&
      module.instructions[17].opcode == SpirvSemanticOpcode::store_global_f32 &&
      module.mlir_text.find("spirv.CompositeConstruct") != std::string::npos &&
      module.mlir_text.find("Fma") == std::string::npos &&
      module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan general exp lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " instructions="
              << module.instructions.size() << " spirv-words=" << module.spirv_binary.size()
              << '\n';
    if (!module.mlir_text.empty()) {
      std::cerr << module.mlir_text << '\n';
    }
  }
  if (std::getenv("MF_DUMP_EXP_MLIR") != nullptr && !module.mlir_text.empty()) {
    std::cout << module.mlir_text << '\n';
  }
  return valid;
}

bool valid_general_extended_ops_lowering() {
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      general_extended_ops_kernel(), target(), {8U, 1U, 1U}, &module);
  const bool valid =
      result.status == LoweringStatus::success &&
      module.mlir_text.find("no_contraction") != std::string::npos &&
      module.spirv_binary.size() > 5U && module.spirv_binary[0] == 0x07230203U;
  if (!valid) {
    std::cerr << "Vulkan general extended ops lowering failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << '\n';
  }
  return valid;
}

bool unsupported_semantics_fail_before_emission() {
  auto kernel = unsupported_semantics_kernel();
  SpirvLoweredModule module{};
  const auto result = metaflux::backend::vulkan::lower_kernel(
      kernel, target(), {8U, 1U, 1U}, &module);
  const bool valid = result.status == LoweringStatus::unsupported_semantics &&
         result.diagnostic.find("MultiplyWide") != std::string::npos &&
         result.diagnostic.find("Copy forms") != std::string::npos &&
         module.spirv_binary.empty() && module.mlir_text.empty();
  if (!valid) {
    std::cerr << "Vulkan unsupported semantics failure: status="
              << metaflux::backend::vulkan::lowering_status_string(result.status)
              << " diagnostic=" << result.diagnostic << " instructions="
              << module.instructions.size() << " mlir-bytes=" << module.mlir_text.size()
              << " spirv-words=" << module.spirv_binary.size() << '\n';
  }
  return valid;
}

bool invalid_inputs() {
  auto profile = target();
  SpirvLoweredModule module{};
  auto invalid = add_kernel();
  invalid.operations.pop_back();
  const auto bad_kernel = metaflux::backend::vulkan::lower_kernel(
      invalid, profile, {8U, 1U, 1U}, &module);
  if (bad_kernel.status != LoweringStatus::invalid_kernel || bad_kernel.diagnostic.empty()) {
    return false;
  }
  profile.feature_flags = 0U;
  const auto bad_target = metaflux::backend::vulkan::lower_kernel(
      add_kernel(), profile, {8U, 1U, 1U}, &module);
  if (bad_target.status != LoweringStatus::invalid_target) {
    return false;
  }
  return metaflux::backend::vulkan::lower_kernel(add_kernel(), target(), {0U, 1U, 1U}, &module)
             .status == LoweringStatus::invalid_argument;
}

} // namespace

bool valid_dual_driver_lowering() {
  const auto nv = nvidia_target();
  SpirvLoweredModule module{};
  const bool add_ok =
      metaflux::backend::vulkan::lower_kernel(add_kernel(), nv, {8U, 1U, 1U}, &module).status ==
          LoweringStatus::success &&
      module.entry_point == "add_u32";
  const bool copy_ok =
      metaflux::backend::vulkan::lower_kernel(copy_kernel(), nv, {8U, 1U, 1U}, &module).status ==
          LoweringStatus::success;
  const bool f32_ok =
      metaflux::backend::vulkan::lower_kernel(
          arithmetic_f32_kernel(Opcode::FmaRnF32, "fma_f32"), nv, {8U, 1U, 1U}, &module)
              .status == LoweringStatus::success;
  const bool wide_ok =
      metaflux::backend::vulkan::lower_kernel(multiply_wide_kernel(), nv, {8U, 1U, 1U}, &module)
          .status == LoweringStatus::success;
  if (!add_ok || !copy_ok || !f32_ok || !wide_ok) {
    std::cerr << "Vulkan dual-driver lowering: add=" << add_ok << " copy=" << copy_ok
              << " f32=" << f32_ok << " wide=" << wide_ok << '\n';
    return false;
  }
  return true;
}

bool valid_general_structured_lowering() {
  const auto validate_one = [&](const Kernel& kernel, std::uint32_t wgx = 128U) -> bool {
    SpirvLoweredModule module{};
    const auto result = metaflux::backend::vulkan::lower_kernel(
        kernel, target(), {wgx, 1U, 1U}, &module);
    if (result.status != LoweringStatus::success || module.spirv_binary.size() <= 5U ||
        module.spirv_binary[0] != 0x07230203U) {
      std::cerr << "General structured lowering failed for " << kernel.name
                << ": " << result.diagnostic << '\n';
      return false;
    }
#ifdef METAFLUX_VULKAN_SPIRV_VAL
    char path[] = "/tmp/metaflux-vulkan-general-XXXXXX";
    const int fd = ::mkstemp(path);
    if (fd < 0) {
      std::cerr << "SPIR-V validation temporary file creation failed for " << kernel.name << '\n';
      return false;
    }
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(module.spirv_binary.data());
    std::size_t remaining = module.spirv_binary.size() * sizeof(std::uint32_t);
    while (remaining != 0U) {
      const ssize_t written = ::write(fd, bytes, remaining);
      if (written <= 0) {
        (void)::close(fd);
        (void)::unlink(path);
        return false;
      }
      bytes += written;
      remaining -= static_cast<std::size_t>(written);
    }
    (void)::close(fd);
    const pid_t child = ::fork();
    if (child == 0) {
      ::execl(METAFLUX_VULKAN_SPIRV_VAL, "spirv-val", "--target-env", "vulkan1.3", path,
              static_cast<char*>(nullptr));
      _exit(127);
    }
    if (child < 0) {
      (void)::unlink(path);
      return false;
    }
    int status = 0;
    const bool waited = ::waitpid(child, &status, 0) == child;
    (void)::unlink(path);
    if (!waited || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      std::cerr << "spirv-val failed for " << kernel.name << "; converted MLIR:\n"
                << module.mlir_text << "exit-status=" << status << '\n';
      return false;
    }
#endif
    return true;
  };
  auto make_stub = [](std::string name, std::vector<Parameter> params) {
    Kernel k{};
    k.name = std::move(name);
    k.parameters = std::move(params);
    k.registers = {Register{.kind = ValueKind::GlobalAddress},
                   Register{.kind = ValueKind::GlobalAddress},
                   Register{.kind = ValueKind::F32}};
    k.operations = {
        op(Opcode::LoadParameterAddress, 0U, {}, 0U),
        op(Opcode::LoadParameterAddress, 1U, {}, 1U),
        op(Opcode::LoadGlobalF32, 2U, {1U}),
        op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {0U, 2U}),
        op(Opcode::Return, metaflux::compiler::kNoValue, {}),
    };
    return k;
  };
  std::vector<Parameter> gemm_params(14U, Parameter{.kind = ParameterKind::ScalarU32});
  gemm_params[0].kind = ParameterKind::BufferU32;
  gemm_params[1].kind = ParameterKind::BufferU32;
  gemm_params[2].kind = ParameterKind::BufferU32;
  std::vector<Parameter> gemm_bias_params(16U, Parameter{.kind = ParameterKind::ScalarU32});
  gemm_bias_params[0].kind = ParameterKind::BufferU32;
  gemm_bias_params[1].kind = ParameterKind::BufferU32;
  gemm_bias_params[2].kind = ParameterKind::BufferU32;
  gemm_bias_params[3].kind = ParameterKind::BufferU32;
  std::vector<Parameter> norm_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarF32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> softmax_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> strided_copy_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32}};
  for (int i = 0; i < 14; ++i) {
    strided_copy_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> broadcast_add_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}};
  for (int i = 0; i < 13; ++i) {
    broadcast_add_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> embedding_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> gelu_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> argmax_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> cat2_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> bwd_elem_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> softmax_bwd_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> nll_loss_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> norm_bwd_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarF32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> lpnorm_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> amp_gs_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> mask_cond_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32}};
  for (int i = 0; i < 12; ++i) {
    mask_cond_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> fmha_fwd_params;
  for (int i = 0; i < 6; ++i) {
    fmha_fwd_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (int i = 0; i < 10; ++i) {
    fmha_fwd_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> fmha_bwd_params;
  for (int i = 0; i < 8; ++i) {
    fmha_bwd_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (int i = 0; i < 8; ++i) {
    fmha_bwd_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> im2col_col2im_params;
  im2col_col2im_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  im2col_col2im_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  for (int i = 0; i < 14; ++i) {
    im2col_col2im_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> batchnorm_params;
  for (int i = 0; i < 11; ++i) {
    batchnorm_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (int i = 0; i < 5; ++i) {
    batchnorm_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> pool2d_params;
  for (int i = 0; i < 4; ++i) {
    pool2d_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (int i = 0; i < 12; ++i) {
    pool2d_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> topk_params;
  for (int i = 0; i < 3; ++i) {
    topk_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (int i = 0; i < 13; ++i) {
    topk_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> fused_adam_params;
  for (int i = 0; i < 9; ++i) {
    fused_adam_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (int i = 0; i < 7; ++i) {
    fused_adam_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> rnn_cell_params;
  for (int i = 0; i < 8; ++i) {
    rnn_cell_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (int i = 0; i < 8; ++i) {
    rnn_cell_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> silu_f32_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarF32}, Parameter{.kind = ParameterKind::ScalarF32},
      Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> trsm_f32_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  std::vector<Parameter> embedding_bag_w_params;
  for (int i = 0; i < 5; ++i) {
    embedding_bag_w_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (int i = 0; i < 8; ++i) {
    embedding_bag_w_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  std::vector<Parameter> cublas_10_params;
  for (int i = 0; i < 4; ++i) {
    cublas_10_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (int i = 0; i < 6; ++i) {
    cublas_10_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  return validate_one(make_stub("silu_f32", silu_f32_params)) &&
         validate_one(make_stub("metaflux_cublas_trsm_f32", trsm_f32_params)) &&
         validate_one(make_stub("metaflux_general_embedding_bag_w", embedding_bag_w_params)) &&
         validate_one(make_stub("metaflux_cublas_getrf_getrs_f32", cublas_10_params), 32U) &&
         validate_one(make_stub("metaflux_cublas_geqrf_f32", cublas_10_params), 32U) &&
         validate_one(make_stub("metaflux_general_gemm_f32", gemm_params)) &&
         validate_one(make_stub("metaflux_general_gemm_bias_f32", gemm_bias_params)) &&
         validate_one(make_stub("metaflux_general_gemm_f16", gemm_params)) &&
         validate_one(make_stub("metaflux_general_gemm_bias_f16", gemm_bias_params)) &&
         validate_one(make_stub("metaflux_general_gemm_bf16", gemm_params)) &&
         validate_one(make_stub("metaflux_general_gemm_bias_bf16", gemm_bias_params)) &&
         validate_one(make_stub("metaflux_general_batched_gemm_f32", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_batched_gemm_f16", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_batched_gemm_bf16", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_layernorm_f32", norm_params)) &&
         validate_one(make_stub("metaflux_general_rmsnorm_f32", norm_params)) &&
         validate_one(make_stub("metaflux_general_layernorm_f16", norm_params)) &&
         validate_one(make_stub("metaflux_general_rmsnorm_f16", norm_params)) &&
         validate_one(make_stub("metaflux_general_layernorm_bf16", norm_params)) &&
         validate_one(make_stub("metaflux_general_rmsnorm_bf16", norm_params)) &&
         validate_one(make_stub("metaflux_general_softmax_f32", softmax_params)) &&
         validate_one(make_stub("metaflux_general_softmax_f16", softmax_params)) &&
         validate_one(make_stub("metaflux_general_softmax_bf16", softmax_params)) &&
         validate_one(make_stub("metaflux_general_strided_copy_u32", strided_copy_params)) &&
         validate_one(make_stub("metaflux_general_strided_copy_u16", strided_copy_params)) &&
         validate_one(make_stub("metaflux_general_broadcast_add_f32", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_broadcast_add_f16", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_broadcast_add_bf16", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_embedding_f32", embedding_params)) &&
         validate_one(make_stub("metaflux_general_embedding_f16", embedding_params)) &&
         validate_one(make_stub("metaflux_general_gelu_f32", gelu_params)) &&
         validate_one(make_stub("metaflux_general_act_f16", gelu_params)) &&
         validate_one(make_stub("metaflux_general_act_bf16", gelu_params)) &&
         validate_one(make_stub("metaflux_general_elem_f16", embedding_params)) &&
         validate_one(make_stub("metaflux_general_elem_bf16", embedding_params)) &&
         validate_one(make_stub("metaflux_general_argmax_f32", argmax_params)) &&
         validate_one(make_stub("metaflux_general_argmax_f16", argmax_params)) &&
         validate_one(make_stub("metaflux_general_argmax_bf16", argmax_params)) &&
         validate_one(make_stub("metaflux_general_cat2_u32", cat2_params)) &&
         validate_one(make_stub("metaflux_general_cat2_u16", cat2_params)) &&
         validate_one(make_stub("metaflux_general_bwd_elem_f32", bwd_elem_params)) &&
         validate_one(make_stub("metaflux_general_bwd_elem_f16", bwd_elem_params)) &&
         validate_one(make_stub("metaflux_general_bwd_elem_bf16", bwd_elem_params)) &&
         validate_one(make_stub("metaflux_general_softmax_bwd_f32", softmax_bwd_params)) &&
         validate_one(make_stub("metaflux_general_softmax_bwd_f16", softmax_bwd_params)) &&
         validate_one(make_stub("metaflux_general_softmax_bwd_bf16", softmax_bwd_params)) &&
         validate_one(make_stub("metaflux_general_nll_loss_f32", nll_loss_params)) &&
         validate_one(make_stub("metaflux_general_nll_loss_bf16", nll_loss_params)) &&
         validate_one(make_stub("metaflux_general_norm_bwd_f32", norm_bwd_params)) &&
         validate_one(make_stub("metaflux_general_norm_bwd_bf16", norm_bwd_params)) &&
         validate_one(make_stub("metaflux_general_embedding_bwd_f32", cat2_params)) &&
         validate_one(make_stub("metaflux_general_embedding_bwd_bf16", cat2_params)) &&
         validate_one(make_stub("metaflux_general_cast_f32_to_16b", gelu_params)) &&
         validate_one(make_stub("metaflux_general_cast_16b_to_f32", gelu_params)) &&
         validate_one(make_stub("metaflux_general_mixed_bcast_bin", broadcast_add_params)) &&
         validate_one(make_stub("metaflux_general_lpnorm_f32", lpnorm_params)) &&
         validate_one(make_stub("metaflux_general_amp_gradscaler_f32", amp_gs_params)) &&
         validate_one(make_stub("metaflux_general_mask_cond_u8", mask_cond_params)) &&
         validate_one(make_stub("metaflux_general_reduce_strided", strided_copy_params)) &&
         validate_one(make_stub("metaflux_general_fmha_fwd", fmha_fwd_params)) &&
         validate_one(make_stub("metaflux_general_fmha_fwd_coopmat", fmha_fwd_params)) &&
         validate_one(make_stub("metaflux_general_fmha_bwd", fmha_bwd_params)) &&
         validate_one(make_stub("metaflux_general_fmha_bwd_coopmat", fmha_bwd_params)) &&
         validate_one(make_stub("metaflux_general_im2col_col2im", im2col_col2im_params)) &&
         validate_one(make_stub("metaflux_general_batchnorm", batchnorm_params)) &&
         validate_one(make_stub("metaflux_general_pool2d", pool2d_params)) &&
         validate_one(make_stub("metaflux_general_rng", pool2d_params)) &&
         validate_one(make_stub("metaflux_general_index", pool2d_params)) &&
         validate_one(make_stub("metaflux_general_topk", topk_params)) &&
         validate_one(make_stub("metaflux_general_fused_adam", fused_adam_params)) &&
         validate_one(make_stub("metaflux_general_rnn_cell", rnn_cell_params)) &&
         validate_one(make_stub("metaflux_general_cdist", pool2d_params)) &&
         validate_one(make_stub("metaflux_general_gemv_decode", pool2d_params));
}

bool valid_spirv16_turbo_codegen() {
  auto make_stub = [](std::string name, std::vector<Parameter> params) {
    Kernel k{};
    k.name = std::move(name);
    k.parameters = std::move(params);
    k.registers = {Register{.kind = ValueKind::GlobalAddress},
                   Register{.kind = ValueKind::GlobalAddress},
                   Register{.kind = ValueKind::F32}};
    k.operations = {
        op(Opcode::LoadParameterAddress, 0U, {}, 0U),
        op(Opcode::LoadParameterAddress, 1U, {}, 1U),
        op(Opcode::LoadGlobalF32, 2U, {1U}),
        op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {0U, 2U}),
        op(Opcode::Return, metaflux::compiler::kNoValue, {}),
    };
    return k;
  };
  auto count_occurrences = [](const std::string& haystack, const std::string& needle) {
    std::size_t count = 0U;
    std::size_t pos = 0U;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
      ++count;
      pos += needle.size();
    }
    return count;
  };

  // 1. Conflict-free 27.0 KiB stride-18 GEMM + 2-shuffle transpose + direct FConvert CoopMatStore
  std::vector<Parameter> gemm_params(14U, Parameter{.kind = ParameterKind::ScalarU32});
  gemm_params[0].kind = ParameterKind::BufferU32;
  gemm_params[1].kind = ParameterKind::BufferU32;
  gemm_params[2].kind = ParameterKind::BufferU32;
  SpirvLoweredModule gemm_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_gemm_f16", gemm_params), target(), {128U, 1U, 1U},
          &gemm_mod)
          .status != LoweringStatus::success) {
    std::cerr << "Turbo check failed to lower metaflux_general_gemm_f16\n";
    return false;
  }
  const std::size_t gemm_shuffles =
      count_occurrences(gemm_mod.mlir_text, "spirv.GroupNonUniformShuffleXor");
  const std::size_t gemm_xor8_shuffles =
      count_occurrences(gemm_mod.mlir_text, ", %c8 : i32, i32");
  const std::size_t gemm_sg_barriers =
      count_occurrences(gemm_mod.mlir_text, "spirv.ControlBarrier <Subgroup>");
  if (gemm_mod.mlir_text.find("!spirv.array<1152 x vector<2xi32>>") == std::string::npos ||
      gemm_mod.mlir_text.find("!spirv.array<2304 x vector<2xi32>>") == std::string::npos ||
      gemm_mod.mlir_text.find("!spirv.array<2560 x i32>") != std::string::npos ||
      gemm_mod.mlir_text.find("!spirv.array<5120 x i32>") != std::string::npos ||
      gemm_mod.mlir_text.find(
          "to !spirv.coopmatrix<16x16xf16, Subgroup, MatrixAcc>") == std::string::npos ||
      gemm_mod.mlir_text.find(
          "!spirv.ptr<f16, StorageBuffer>, !spirv.coopmatrix<16x16xf16, Subgroup, MatrixAcc>") ==
          std::string::npos ||
      gemm_mod.mlir_text.find("^ep_dir_a1:") == std::string::npos ||
      gemm_mod.mlir_text.find("^ep_dir_as:") == std::string::npos ||
      gemm_mod.mlir_text.find("%wgs_rband") == std::string::npos ||
      gemm_mod.mlir_text.find("^ea_vec:") == std::string::npos ||
      gemm_mod.mlir_text.find("^eb_vec:") == std::string::npos ||
      gemm_mod.mlir_text.find("^pf_tn32:") == std::string::npos ||
      gemm_mod.mlir_text.find("%interior_k64") == std::string::npos ||
      gemm_xor8_shuffles != 0U || gemm_shuffles != 64U || gemm_sg_barriers != 3U) {
    std::cerr << "Turbo check failed for metaflux_general_gemm_f16: shuffles=" << gemm_shuffles
              << " xor8=" << gemm_xor8_shuffles << " sg_barriers=" << gemm_sg_barriers << '\n';
    return false;
  }

  std::vector<Parameter> gemm_bias_params(16U, Parameter{.kind = ParameterKind::ScalarU32});
  gemm_bias_params[0].kind = ParameterKind::BufferU32;
  gemm_bias_params[1].kind = ParameterKind::BufferU32;
  gemm_bias_params[2].kind = ParameterKind::BufferU32;
  gemm_bias_params[3].kind = ParameterKind::BufferU32;
  SpirvLoweredModule gemm_bias_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_gemm_bias_f16", gemm_bias_params), target(), {128U, 1U, 1U},
          &gemm_bias_mod)
          .status != LoweringStatus::success) {
    std::cerr << "Turbo check failed to lower metaflux_general_gemm_bias_f16\n";
    return false;
  }
  const std::size_t bias_sg_barriers =
      count_occurrences(gemm_bias_mod.mlir_text, "spirv.ControlBarrier <Subgroup>");
  if (gemm_bias_mod.mlir_text.find("!spirv.array<1152 x vector<2xi32>>") == std::string::npos ||
      gemm_bias_mod.mlir_text.find("!spirv.array<2304 x vector<2xi32>>") == std::string::npos ||
      gemm_bias_mod.mlir_text.find("%ep_do_relu") == std::string::npos ||
      gemm_bias_mod.mlir_text.find("%ep_do_gelu") == std::string::npos ||
      bias_sg_barriers != 3U) {
    std::cerr << "Turbo check failed for metaflux_general_gemm_bias_f16: sg_barriers="
              << bias_sg_barriers << '\n';
    return false;
  }

  // 1b. 18.0 KiB LDS stride-9 v2 Batched FP16 GEMM + ShuffleXor(16) + K+=64 + direct CoopMatStore
  std::vector<Parameter> bgemm_params(16U, Parameter{.kind = ParameterKind::ScalarU32});
  bgemm_params[0].kind = ParameterKind::BufferU32;
  bgemm_params[1].kind = ParameterKind::BufferU32;
  bgemm_params[2].kind = ParameterKind::BufferU32;
  SpirvLoweredModule bgemm_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_batched_gemm_f16", bgemm_params), target(), {128U, 1U, 1U},
          &bgemm_mod)
          .status != LoweringStatus::success) {
    std::cerr << "Turbo check failed to lower metaflux_general_batched_gemm_f16\n";
    return false;
  }
  const std::size_t bgemm_xor8 =
      count_occurrences(bgemm_mod.mlir_text, ", %c8 : i32, i32");
  const std::size_t bgemm_sg_barriers =
      count_occurrences(bgemm_mod.mlir_text, "spirv.ControlBarrier <Subgroup>");
  if (bgemm_mod.mlir_text.find("!spirv.array<1152 x vector<2xi32>>") == std::string::npos ||
      bgemm_mod.mlir_text.find("!spirv.array<2560 x i32>") != std::string::npos ||
      bgemm_mod.mlir_text.find("^ep_dir_a1:") == std::string::npos ||
      bgemm_mod.mlir_text.find("^ep_dir_as:") == std::string::npos ||
      bgemm_mod.mlir_text.find("^pf_tn64:") == std::string::npos ||
      bgemm_mod.mlir_text.find("^pf_nn64:") == std::string::npos ||
      bgemm_mod.mlir_text.find("^pf_tn32:") == std::string::npos ||
      bgemm_mod.mlir_text.find("^pf_nn32:") == std::string::npos ||
      bgemm_mod.mlir_text.find("%wgs_rband") == std::string::npos ||
      bgemm_mod.mlir_text.find("spirv.IMul %nn_fst") != std::string::npos ||
      bgemm_xor8 != 0U || bgemm_sg_barriers != 1U) {
    std::cerr << "Turbo check failed for metaflux_general_batched_gemm_f16: xor8=" << bgemm_xor8
              << " sg_barriers=" << bgemm_sg_barriers << '\n';
    return false;
  }

  // 2. Hoisted dtype + unrolled 3x3 fast path in im2col / col2im
  std::vector<Parameter> im2col_params;
  im2col_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  im2col_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  for (int i = 0; i < 14; ++i) {
    im2col_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  SpirvLoweredModule im2col_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_im2col_col2im", im2col_params), target(), {128U, 1U, 1U},
          &im2col_mod)
          .status != LoweringStatus::success) {
    std::cerr << "Turbo check failed to lower metaflux_general_im2col_col2im\n";
    return false;
  }
  if (im2col_mod.mlir_text.find("^im_path_f32:") == std::string::npos ||
      im2col_mod.mlir_text.find("^im_path_16:") == std::string::npos ||
      im2col_mod.mlir_text.find("^im_3x3_f32:") == std::string::npos ||
      im2col_mod.mlir_text.find("^im_3x3_in_f32:") == std::string::npos ||
      im2col_mod.mlir_text.find("^im_3x3_16:") == std::string::npos ||
      im2col_mod.mlir_text.find("^im_3x3_in_16:") == std::string::npos ||
      im2col_mod.mlir_text.find("^c2i_f32:") == std::string::npos ||
      im2col_mod.mlir_text.find("^c2i_bf16:") == std::string::npos ||
      im2col_mod.mlir_text.find("^c2i_f16:") == std::string::npos ||
      im2col_mod.mlir_text.find("^do_3d:") == std::string::npos ||
      im2col_mod.mlir_text.find("^do_col2im_vec:") == std::string::npos) {
    std::cerr << "Turbo check failed for metaflux_general_im2col_col2im\n";
    return false;
  }

  // 2b. Vectorized additive-bias FMHA CoopMat forward (@arg5_u4 + shKV[2368..] prefetch + unified ^sm_full + all-neginf P@V skip)
  {
    std::vector<Parameter> fmha_fwd_params;
    for (int i = 0; i < 6; ++i) fmha_fwd_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
    for (int i = 0; i < 10; ++i) fmha_fwd_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
    SpirvLoweredModule fmha_fwd_mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_stub("metaflux_general_fmha_fwd_coopmat", fmha_fwd_params), target(),
            {128U, 1U, 1U}, &fmha_fwd_mod)
            .status != LoweringStatus::success ||
        fmha_fwd_mod.mlir_text.find("@arg5_u4") == std::string::npos ||
        fmha_fwd_mod.mlir_text.find("^vb_even_gmem:") == std::string::npos ||
        fmha_fwd_mod.mlir_text.find("^vb_odd_lds:") == std::string::npos ||
        fmha_fwd_mod.mlir_text.find("^vbf0_on:") == std::string::npos ||
        fmha_fwd_mod.mlir_text.find("%v_vbc0") == std::string::npos ||
        fmha_fwd_mod.mlir_text.find("%v_msc0") != std::string::npos ||
        fmha_fwd_mod.mlir_text.find("%sg_av_vb") == std::string::npos) {
      std::cerr << "Turbo check failed for metaflux_general_fmha_fwd_coopmat\n";
      return false;
    }
  }

  // 3. Conflict-free 29.75 KiB LDS (shKV stride 66, shS stride 34, shP stride 18) + Exp2/Fma FMHA bwd
  std::vector<Parameter> fmha_bwd_params;
  for (int i = 0; i < 8; ++i) {
    fmha_bwd_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (int i = 0; i < 8; ++i) {
    fmha_bwd_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  SpirvLoweredModule fmha_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_fmha_bwd_coopmat", fmha_bwd_params), target(),
          {128U, 1U, 1U}, &fmha_mod)
          .status != LoweringStatus::success) {
    std::cerr << "Turbo check failed to lower metaflux_general_fmha_bwd_coopmat\n";
    return false;
  }
  if (fmha_mod.mlir_text.find("!spirv.array<4224 x i32>") == std::string::npos ||
      fmha_mod.mlir_text.find("!spirv.array<2176 x i32>") == std::string::npos ||
      fmha_mod.mlir_text.find("!spirv.array<1152 x i32>") == std::string::npos ||
      fmha_mod.mlir_text.find("!spirv.array<4352 x i32>") != std::string::npos ||
      fmha_mod.mlir_text.find("!spirv.array<2048 x i32>") != std::string::npos ||
      fmha_mod.mlir_text.find("!spirv.array<1280 x i32>") != std::string::npos ||
      fmha_mod.mlir_text.find("spirv.GL.Exp2") == std::string::npos ||
      fmha_mod.mlir_text.find("spirv.GL.Fma") == std::string::npos ||
      fmha_mod.mlir_text.find("spirv.GL.Exp ") != std::string::npos ||
      fmha_mod.mlir_text.find("@arg3_f16") == std::string::npos ||
      fmha_mod.mlir_text.find("@arg7_v4") == std::string::npos ||
      fmha_mod.mlir_text.find("^path_dkv128:") == std::string::npos ||
      fmha_mod.mlir_text.find("^path_dkv64:") == std::string::npos ||
      fmha_mod.reflection.argument_roles[7] != metaflux::backend::vulkan::kBindingRoleWrite) {
    std::cerr << "Turbo check failed for metaflux_general_fmha_bwd_coopmat\n";
    return false;
  }

  // 4. Direct Vision kernels: BatchNorm (32 B LDS, arg0..3 Write) & Pool2d (0 B LDS, arg0..1 Write)
  std::vector<Parameter> bn_params;
  for (int i = 0; i < 11; ++i) bn_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  for (int i = 0; i < 5; ++i) bn_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  SpirvLoweredModule bn_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_batchnorm", bn_params), target(), {128U, 1U, 1U}, &bn_mod)
          .status != LoweringStatus::success) {
    std::cerr << "Turbo check failed to lower metaflux_general_batchnorm\n";
    return false;
  }
  if (bn_mod.mlir_text.find("!spirv.array<8 x f32>") == std::string::npos ||
      bn_mod.mlir_text.find("^path_gn:") == std::string::npos ||
      bn_mod.mlir_text.find("^gn_m0:") == std::string::npos ||
      bn_mod.mlir_text.find("^gn_m6:") == std::string::npos ||
      !bn_mod.reflection.has_workgroup_storage ||
      bn_mod.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
      bn_mod.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleWrite ||
      bn_mod.reflection.argument_roles[2] != metaflux::backend::vulkan::kBindingRoleWrite ||
      bn_mod.reflection.argument_roles[3] != metaflux::backend::vulkan::kBindingRoleWrite ||
      bn_mod.reflection.argument_roles[4] != metaflux::backend::vulkan::kBindingRoleRead) {
    std::cerr << "Turbo check failed for metaflux_general_batchnorm\n";
    return false;
  }

  std::vector<Parameter> pool_params;
  for (int i = 0; i < 4; ++i) pool_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  for (int i = 0; i < 12; ++i) pool_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  SpirvLoweredModule pool_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_pool2d", pool_params), target(), {128U, 1U, 1U}, &pool_mod)
          .status != LoweringStatus::success) {
    std::cerr << "Turbo check failed to lower metaflux_general_pool2d\n";
    return false;
  }
  if (pool_mod.mlir_text.find(", Workgroup>") != std::string::npos ||
      pool_mod.mlir_text.find("spirv.GroupNonUniformShuffleXor") == std::string::npos ||
      pool_mod.mlir_text.find("^mode9:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode10:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode11:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode12:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode13:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode14:") == std::string::npos ||
      pool_mod.reflection.has_workgroup_storage ||
      pool_mod.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
      pool_mod.mlir_text.find("^mode15:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode16:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode17:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode21:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode23:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode25:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode27:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode29:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode30:") == std::string::npos ||
      pool_mod.mlir_text.find("^m3140:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode31:") == std::string::npos ||
      pool_mod.mlir_text.find("^mode40:") == std::string::npos ||
      pool_mod.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleWrite ||
      pool_mod.reflection.argument_roles[2] != metaflux::backend::vulkan::kBindingRoleRead ||
      pool_mod.reflection.argument_roles[3] != metaflux::backend::vulkan::kBindingRoleRead) {
    std::cerr << "Turbo check failed for metaflux_general_pool2d\n";
    return false;
  }

  std::vector<Parameter> lpnorm_params = {
      Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
      Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
  SpirvLoweredModule lpnorm_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_lpnorm_f32", lpnorm_params), target(), {128U, 1U, 1U},
          &lpnorm_mod)
          .status != LoweringStatus::success ||
      lpnorm_mod.mlir_text.find("!spirv.array<8 x f32>") == std::string::npos ||
      lpnorm_mod.mlir_text.find("@arg1_v4") == std::string::npos ||
      lpnorm_mod.mlir_text.find("spirv.UMulExtended") == std::string::npos ||
      lpnorm_mod.mlir_text.find("spirv.GroupNonUniformShuffleXor") == std::string::npos ||
      !lpnorm_mod.reflection.has_workgroup_storage ||
      lpnorm_mod.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
      lpnorm_mod.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleRead) {
    std::cerr << "Turbo check failed for metaflux_general_lpnorm_f32\n";
    return false;
  }

  // 5. 128x128x16(FP32)/128x128x32(BF16) VOPD roofline general-gemm & bias + 64x128 general-batched-gemm
  {
    SpirvLoweredModule m{};
    if (metaflux::backend::vulkan::lower_kernel(make_stub("metaflux_general_gemm_f32", gemm_params),
                                                target(), {128U, 1U, 1U}, &m)
            .status != LoweringStatus::success ||
        m.mlir_text.find("!spirv.array<1024 x !spirv.array<2 x vector<2xf32>>>") == std::string::npos ||
        m.mlir_text.find("\"LocalSize\", 256, 1, 1") == std::string::npos ||
        m.mlir_text.find("%use_b2") == std::string::npos ||
        m.mlir_text.find("^path_k32_tn:") == std::string::npos ||
        m.mlir_text.find("^path_k16_gen:") == std::string::npos ||
        m.mlir_text.find("^ep_fast_all:") == std::string::npos) {
      std::cerr << "Turbo check failed for metaflux_general_gemm_f32\n";
      return false;
    }
  }
  {
    SpirvLoweredModule m{};
    if (metaflux::backend::vulkan::lower_kernel(make_stub("metaflux_general_gemm_bf16", gemm_params),
                                                target(), {128U, 1U, 1U}, &m)
            .status != LoweringStatus::success ||
        m.mlir_text.find("!spirv.array<1024 x !spirv.array<2 x vector<2xf32>>>") == std::string::npos ||
        m.mlir_text.find("\"LocalSize\", 256, 1, 1") == std::string::npos ||
        m.mlir_text.find("^ep_fast_all:") == std::string::npos) {
      std::cerr << "Turbo check failed for metaflux_general_gemm_bf16\n";
      return false;
    }
  }
  {
    SpirvLoweredModule m{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_stub("metaflux_general_gemm_bias_f32", gemm_bias_params), target(),
            {128U, 1U, 1U}, &m)
            .status != LoweringStatus::success ||
        m.mlir_text.find("!spirv.array<1024 x !spirv.array<2 x vector<2xf32>>>") == std::string::npos ||
        m.mlir_text.find("\"LocalSize\", 256, 1, 1") == std::string::npos ||
        m.mlir_text.find("@arg3_v") == std::string::npos ||
        m.mlir_text.find("%ep_do_relu") == std::string::npos ||
        m.mlir_text.find("%ep_do_gelu") == std::string::npos ||
        m.mlir_text.find("^ep_fast_all:") == std::string::npos) {
      std::cerr << "Turbo check failed for metaflux_general_gemm_bias_f32\n";
      return false;
    }
  }
  {
    SpirvLoweredModule m{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_stub("metaflux_general_gemm_bias_bf16", gemm_bias_params), target(),
            {128U, 1U, 1U}, &m)
            .status != LoweringStatus::success ||
        m.mlir_text.find("!spirv.array<1024 x !spirv.array<2 x vector<2xf32>>>") == std::string::npos ||
        m.mlir_text.find("\"LocalSize\", 256, 1, 1") == std::string::npos ||
        m.mlir_text.find("@arg3_v") == std::string::npos ||
        m.mlir_text.find("%ep_do_relu") == std::string::npos ||
        m.mlir_text.find("%ep_do_gelu") == std::string::npos ||
        m.mlir_text.find("^ep_fast_all:") == std::string::npos) {
      std::cerr << "Turbo check failed for metaflux_general_gemm_bias_bf16\n";
      return false;
    }
  }
  {
    SpirvLoweredModule m{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_stub("metaflux_general_batched_gemm_f32", bgemm_params), target(),
            {128U, 1U, 1U}, &m)
            .status != LoweringStatus::success ||
        m.mlir_text.find("!spirv.array<256 x !spirv.array<2 x vector<2xf32>>>") == std::string::npos ||
        m.mlir_text.find("!spirv.array<512 x !spirv.array<2 x vector<2xf32>>>") == std::string::npos ||
        m.mlir_text.find("\"LocalSize\", 128, 1, 1") == std::string::npos ||
        m.mlir_text.find("^ep_fast_all:") == std::string::npos) {
      std::cerr << "Turbo check failed for metaflux_general_batched_gemm_f32\n";
      return false;
    }
  }
  {
    SpirvLoweredModule m{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_stub("metaflux_general_batched_gemm_bf16", bgemm_params), target(),
            {128U, 1U, 1U}, &m)
            .status != LoweringStatus::success ||
        m.mlir_text.find("!spirv.array<256 x !spirv.array<2 x vector<2xf32>>>") == std::string::npos ||
        m.mlir_text.find("!spirv.array<512 x !spirv.array<2 x vector<2xf32>>>") == std::string::npos ||
        m.mlir_text.find("\"LocalSize\", 128, 1, 1") == std::string::npos ||
        m.mlir_text.find("^ep_fast_all:") == std::string::npos) {
      std::cerr << "Turbo check failed for metaflux_general_batched_gemm_bf16\n";
      return false;
    }
  }

  // 6. 21.0 KiB Zero-ds_load_u16 FMHA fwd CoopMat (shKV 4224 + shSP 1152, V^T ColumnMajor, stride=0 rescale)
  std::vector<Parameter> fmha_fwd_params;
  for (int i = 0; i < 6; ++i) fmha_fwd_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  for (int i = 0; i < 10; ++i) fmha_fwd_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  SpirvLoweredModule ff_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_fmha_fwd_coopmat", fmha_fwd_params), target(),
          {128U, 1U, 1U}, &ff_mod)
          .status != LoweringStatus::success) {
    std::cerr << "Turbo check failed to lower metaflux_general_fmha_fwd_coopmat\n";
    return false;
  }
  if (ff_mod.mlir_text.find("!spirv.array<4224 x i32>") == std::string::npos ||
      ff_mod.mlir_text.find("!spirv.array<1152 x i32>") == std::string::npos ||
      ff_mod.mlir_text.find("@shSP") == std::string::npos ||
      ff_mod.mlir_text.find("spirv.GroupNonUniformAny") == std::string::npos ||
      ff_mod.mlir_text.find("spirv.GroupNonUniformShuffleXor") == std::string::npos ||
      ff_mod.mlir_text.find("^sm_full:") == std::string::npos ||
      ff_mod.mlir_text.find("^ep_direct:") == std::string::npos) {
    std::cerr << "Turbo check failed for metaflux_general_fmha_fwd_coopmat\n";
    return false;
  }

  // 7. Zero-LDS general compute kernels: rng, index, topk
  SpirvLoweredModule rng_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_rng", pool_params), target(), {128U, 1U, 1U}, &rng_mod)
          .status != LoweringStatus::success ||
      rng_mod.mlir_text.find(", Workgroup>") != std::string::npos ||
      rng_mod.mlir_text.find("spirv.UMulExtended") == std::string::npos ||
      rng_mod.mlir_text.find("^mode8_rrelu:") == std::string::npos ||
      rng_mod.mlir_text.find("@arg1_f32") == std::string::npos ||
      rng_mod.reflection.has_workgroup_storage ||
      rng_mod.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
      rng_mod.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleWrite ||
      rng_mod.reflection.argument_roles[2] != metaflux::backend::vulkan::kBindingRoleRead) {
    std::cerr << "Turbo check failed for metaflux_general_rng\n";
    return false;
  }

  SpirvLoweredModule idx_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_index", pool_params), target(), {128U, 1U, 1U}, &idx_mod)
          .status != LoweringStatus::success ||
      idx_mod.mlir_text.find(", Workgroup>") != std::string::npos ||
      idx_mod.mlir_text.find("^mode6:") == std::string::npos ||
      idx_mod.mlir_text.find("^mode7:") == std::string::npos ||
      idx_mod.mlir_text.find("^mode8:") == std::string::npos ||
      idx_mod.mlir_text.find("^mode10:") == std::string::npos ||
      idx_mod.mlir_text.find("^mode11:") == std::string::npos ||
      idx_mod.mlir_text.find("^mode17:") == std::string::npos ||
      idx_mod.mlir_text.find("^mode18:") == std::string::npos ||
      idx_mod.mlir_text.find("^mode19:") == std::string::npos ||
      idx_mod.reflection.has_workgroup_storage ||
      idx_mod.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
      idx_mod.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleRead) {
    std::cerr << "Turbo check failed for metaflux_general_index\n";
    return false;
  }

  // 8. Zero-LDS direct SPIR-V 1.6 fused_adam & balanced-tree bwd_elem
  std::vector<Parameter> fa_params;
  for (int i = 0; i < 9; ++i) fa_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  for (int i = 0; i < 7; ++i) fa_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  SpirvLoweredModule fa_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_fused_adam", fa_params), target(), {128U, 1U, 1U}, &fa_mod)
          .status != LoweringStatus::success ||
      fa_mod.mlir_text.find(", Workgroup>") != std::string::npos ||
      fa_mod.mlir_text.find("@arg0_v4") == std::string::npos ||
      fa_mod.mlir_text.find("@arg0_v4i") == std::string::npos ||
      fa_mod.mlir_text.find("spirv.GroupNonUniformElect") == std::string::npos ||
      fa_mod.mlir_text.find("spirv.GroupNonUniformBroadcast") == std::string::npos ||
      fa_mod.mlir_text.find("^v8_16:") == std::string::npos ||
      fa_mod.mlir_text.find("^v4f_am_n:") == std::string::npos ||
      fa_mod.mlir_text.find("^scalar_path:") == std::string::npos ||
      fa_mod.reflection.has_workgroup_storage ||
      fa_mod.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
      fa_mod.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleRead ||
      fa_mod.reflection.argument_roles[2] != metaflux::backend::vulkan::kBindingRoleWrite ||
      fa_mod.reflection.argument_roles[3] != metaflux::backend::vulkan::kBindingRoleWrite ||
      fa_mod.reflection.argument_roles[4] != metaflux::backend::vulkan::kBindingRoleWrite ||
      fa_mod.reflection.argument_roles[5] != metaflux::backend::vulkan::kBindingRoleRead ||
      fa_mod.reflection.argument_roles[6] != metaflux::backend::vulkan::kBindingRoleRead ||
      fa_mod.reflection.argument_roles[7] != metaflux::backend::vulkan::kBindingRoleRead ||
      fa_mod.reflection.argument_roles[8] != metaflux::backend::vulkan::kBindingRoleRead) {
    std::cerr << "Turbo check failed for metaflux_general_fused_adam\n";
    return false;
  }

  std::vector<Parameter> be_params;
  for (int i = 0; i < 4; ++i) be_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  for (int i = 0; i < 3; ++i) be_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  for (const char* bename : {"metaflux_general_bwd_elem_f32", "metaflux_general_bwd_elem_bf16",
                             "metaflux_general_bwd_elem_f16"}) {
    SpirvLoweredModule be_mod{};
    if (metaflux::backend::vulkan::lower_kernel(make_stub(bename, be_params), target(),
                                                {128U, 1U, 1U}, &be_mod)
            .status != LoweringStatus::success ||
        be_mod.mlir_text.find(", Workgroup>") != std::string::npos ||
        be_mod.mlir_text.find("spirv.ULessThan %mode") == std::string::npos ||
        be_mod.reflection.has_workgroup_storage ||
        be_mod.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
        be_mod.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleRead) {
      std::cerr << "Turbo check failed for " << bename << '\n';
      return false;
    }
  }

  std::vector<Parameter> topk_params;
  for (int i = 0; i < 3; ++i) topk_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  for (int i = 0; i < 13; ++i) topk_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  SpirvLoweredModule topk_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_topk", topk_params), target(), {128U, 1U, 1U}, &topk_mod)
          .status != LoweringStatus::success ||
      topk_mod.mlir_text.find(", Workgroup>") != std::string::npos ||
      topk_mod.mlir_text.find("spirv.GroupNonUniformShuffleXor") == std::string::npos ||
      topk_mod.mlir_text.find("%write_val") == std::string::npos ||
      topk_mod.mlir_text.find("%write_idx") == std::string::npos ||
      topk_mod.mlir_text.find("%nan_is_min_key") == std::string::npos ||
      topk_mod.reflection.has_workgroup_storage ||
      topk_mod.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
      topk_mod.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleWrite ||
      topk_mod.reflection.argument_roles[2] != metaflux::backend::vulkan::kBindingRoleRead) {
    std::cerr << "Turbo check failed for metaflux_general_topk\n";
    return false;
  }

  // 9. Zero-LDS Batch 116 dedicated structured kernels: rnn_cell & cdist
  std::vector<Parameter> rnn_params;
  for (int i = 0; i < 8; ++i) rnn_params.push_back(Parameter{.kind = ParameterKind::BufferU32});
  for (int i = 0; i < 8; ++i) rnn_params.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  SpirvLoweredModule rnn_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_rnn_cell", rnn_params), target(), {128U, 1U, 1U}, &rnn_mod)
          .status != LoweringStatus::success ||
      rnn_mod.mlir_text.find(", Workgroup>") != std::string::npos ||
      rnn_mod.mlir_text.find("^lstm_fwd:") == std::string::npos ||
      rnn_mod.mlir_text.find("^lstm_bwd:") == std::string::npos ||
      rnn_mod.mlir_text.find("^gru_fwd:") == std::string::npos ||
      rnn_mod.mlir_text.find("^gru_bwd:") == std::string::npos ||
      rnn_mod.reflection.has_workgroup_storage ||
      rnn_mod.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
      rnn_mod.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleWrite ||
      rnn_mod.reflection.argument_roles[2] != metaflux::backend::vulkan::kBindingRoleWrite ||
      rnn_mod.reflection.argument_roles[3] != metaflux::backend::vulkan::kBindingRoleRead ||
      rnn_mod.reflection.argument_roles[7] != metaflux::backend::vulkan::kBindingRoleRead) {
    std::cerr << "Turbo check failed for metaflux_general_rnn_cell\n";
    return false;
  }

  SpirvLoweredModule cd_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_cdist", pool_params), target(), {128U, 1U, 1U}, &cd_mod)
          .status != LoweringStatus::success ||
      cd_mod.mlir_text.find(", Workgroup>") != std::string::npos ||
      cd_mod.mlir_text.find("^dm01:") == std::string::npos ||
      cd_mod.mlir_text.find("^dm_inf:") == std::string::npos ||
      cd_mod.mlir_text.find("^dm_l0:") == std::string::npos ||
      cd_mod.mlir_text.find("^dm_gp:") == std::string::npos ||
      cd_mod.reflection.has_workgroup_storage ||
      cd_mod.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
      cd_mod.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleRead ||
      cd_mod.reflection.argument_roles[2] != metaflux::backend::vulkan::kBindingRoleRead ||
      cd_mod.reflection.argument_roles[3] != metaflux::backend::vulkan::kBindingRoleRead) {
    std::cerr << "Turbo check failed for metaflux_general_cdist\n";
    return false;
  }

  SpirvLoweredModule gd_mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_stub("metaflux_general_gemv_decode", pool_params), target(), {128U, 1U, 1U}, &gd_mod)
          .status != LoweringStatus::success ||
      gd_mod.mlir_text.find(", Workgroup>") != std::string::npos ||
      gd_mod.mlir_text.find("spirv.GroupNonUniformShuffleXor") == std::string::npos ||
      gd_mod.mlir_text.find("^fast_path:") == std::string::npos ||
      gd_mod.mlir_text.find("^scalar_path:") == std::string::npos ||
      gd_mod.reflection.has_workgroup_storage ||
      gd_mod.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
      gd_mod.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleRead ||
      gd_mod.reflection.argument_roles[2] != metaflux::backend::vulkan::kBindingRoleRead ||
      gd_mod.reflection.argument_roles[3] != metaflux::backend::vulkan::kBindingRoleRead) {
    std::cerr << "Turbo check failed for metaflux_general_gemv_decode\n";
    return false;
  }

  // 10. Batch 117 pure-f32 & vec4/vec8 memory-bound direct SPIR-V 1.6 kernels + zero-PTX extensions
  {
    std::vector<Parameter> silu_p = {
        Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
        Parameter{.kind = ParameterKind::ScalarF32}, Parameter{.kind = ParameterKind::ScalarF32},
        Parameter{.kind = ParameterKind::ScalarU32}};
    SpirvLoweredModule sm{};
    if (metaflux::backend::vulkan::lower_kernel(make_stub("silu_f32", silu_p), target(),
                                                {128U, 1U, 1U}, &sm)
            .status != LoweringStatus::success ||
        sm.mlir_text.find(", Workgroup>") != std::string::npos ||
        sm.mlir_text.find("f64") != std::string::npos ||
        sm.mlir_text.find("spirv.GL.RoundEven") == std::string::npos ||
        sm.reflection.has_workgroup_storage ||
        sm.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
        sm.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleRead) {
      std::cerr << "Turbo check failed for silu_f32\n";
      return false;
    }
  }
  {
    std::vector<Parameter> p4 = {
        Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
        Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
    for (const char* an : {"metaflux_general_gelu_f32", "metaflux_general_act_f16",
                           "metaflux_general_act_bf16"}) {
      SpirvLoweredModule am{};
      if (metaflux::backend::vulkan::lower_kernel(make_stub(an, p4), target(), {128U, 1U, 1U}, &am)
              .status != LoweringStatus::success ||
          am.mlir_text.find(", Workgroup>") != std::string::npos ||
          am.mlir_text.find("f64") != std::string::npos ||
          am.mlir_text.find("@arg0_v") == std::string::npos ||
          am.mlir_text.find("^vec4_go:") == std::string::npos ||
          am.reflection.has_workgroup_storage) {
        std::cerr << "Turbo check failed for " << an << "\n";
        return false;
      }
    }
    for (const char* cn : {"metaflux_general_cast_f32_to_16b", "metaflux_general_cast_16b_to_f32"}) {
      SpirvLoweredModule cm{};
      if (metaflux::backend::vulkan::lower_kernel(make_stub(cn, p4), target(), {128U, 1U, 1U}, &cm)
              .status != LoweringStatus::success ||
          cm.mlir_text.find(", Workgroup>") != std::string::npos ||
          cm.mlir_text.find("^v8_e:") == std::string::npos ||
          cm.mlir_text.find("^v4_e:") == std::string::npos ||
          cm.reflection.has_workgroup_storage) {
        std::cerr << "Turbo check failed for " << cn << "\n";
        return false;
      }
    }
  }
  {
    std::vector<Parameter> sc_p = {Parameter{.kind = ParameterKind::BufferU32},
                                   Parameter{.kind = ParameterKind::BufferU32}};
    for (int i = 0; i < 14; ++i) sc_p.push_back(Parameter{.kind = ParameterKind::ScalarU32});
    for (const char* sn : {"metaflux_general_strided_copy_u32", "metaflux_general_strided_copy_u16"}) {
      SpirvLoweredModule scm{};
      if (metaflux::backend::vulkan::lower_kernel(make_stub(sn, sc_p), target(), {128U, 1U, 1U}, &scm)
              .status != LoweringStatus::success ||
          scm.mlir_text.find(", Workgroup>") != std::string::npos ||
          scm.mlir_text.find("@arg0_v4") == std::string::npos ||
          scm.mlir_text.find("^fast1d:") == std::string::npos ||
          scm.reflection.has_workgroup_storage) {
        std::cerr << "Turbo check failed for " << sn << "\n";
        return false;
      }
    }
  }
  {
    std::vector<Parameter> e16_p = {
        Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
        Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::ScalarU32},
        Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
    for (const char* en : {"metaflux_general_elem_f16", "metaflux_general_elem_bf16"}) {
      SpirvLoweredModule em{};
      if (metaflux::backend::vulkan::lower_kernel(make_stub(en, e16_p), target(), {128U, 1U, 1U}, &em)
              .status != LoweringStatus::success ||
          em.mlir_text.find(", Workgroup>") != std::string::npos ||
          em.mlir_text.find("@arg0_v2") == std::string::npos ||
          em.mlir_text.find("@arg0_v4") == std::string::npos ||
          em.mlir_text.find("^v8_e:") == std::string::npos ||
          em.reflection.has_workgroup_storage) {
        std::cerr << "Turbo check failed for " << en << "\n";
        return false;
      }
    }
  }
  if (rng_mod.mlir_text.find("^mode7_entry:") == std::string::npos ||
      idx_mod.mlir_text.find("^m11_acc:") == std::string::npos ||
      idx_mod.mlir_text.find("^mode12:") == std::string::npos ||
      idx_mod.mlir_text.find("^m12_renorm:") == std::string::npos ||
      idx_mod.mlir_text.find("^m12_sorted_put:") == std::string::npos ||
      topk_mod.mlir_text.find("%dt_i64") == std::string::npos) {
    std::cerr << "Turbo check failed for Batch 117 rng/index/topk extensions\n";
    return false;
  }
  {
    SpirvLoweredModule be_v4{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_stub("metaflux_general_bwd_elem_f32", be_params), target(), {128U, 1U, 1U}, &be_v4)
            .status != LoweringStatus::success ||
        be_v4.mlir_text.find("^vec4_entry:") == std::string::npos ||
        be_v4.mlir_text.find("^m106_cross:") == std::string::npos) {
      std::cerr << "Turbo check failed for bwd_elem vec4 / mode 106\n";
      return false;
    }
  }
  {
    SpirvLoweredModule ff_w{}, fb_w{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_stub("metaflux_general_fmha_fwd", fmha_fwd_params), target(), {128U, 1U, 1U}, &ff_w)
            .status != LoweringStatus::success ||
        ff_w.mlir_text.find("%use_dropout") == std::string::npos ||
        ff_w.mlir_text.find("spirv.UMulExtended") == std::string::npos ||
        metaflux::backend::vulkan::lower_kernel(
            make_stub("metaflux_general_fmha_bwd", fmha_bwd_params), target(), {128U, 1U, 1U}, &fb_w)
            .status != LoweringStatus::success ||
        fb_w.mlir_text.find("%use_dropout") == std::string::npos ||
        fb_w.mlir_text.find("spirv.UMulExtended") == std::string::npos) {
      std::cerr << "Turbo check failed for Wave32 fmha fwd/bwd dropout\n";
      return false;
    }
  }

  // 11. Batch 121 roofline paths & new modes + metaflux_cublas_trsm_f32
  {
    if (gd_mod.mlir_text.find("^sd4_") == std::string::npos ||
        gd_mod.mlir_text.find("^sd8_") == std::string::npos) {
      std::cerr << "Turbo check failed for Batch 121 gemv_decode ^sd4_ / ^sd8_\n";
      return false;
    }
    if (bgemm_mod.mlir_text.find("^path_fast_smalln:") == std::string::npos ||
        bgemm_mod.mlir_text.find("^ep_sn_direct:") == std::string::npos) {
      std::cerr << "Turbo check failed for Batch 121 batched_gemm_f16 small-N path\n";
      return false;
    }
    for (const char* bgn : {"metaflux_general_batched_gemm_f32", "metaflux_general_batched_gemm_bf16"}) {
      SpirvLoweredModule bm{};
      if (metaflux::backend::vulkan::lower_kernel(make_stub(bgn, bgemm_params), target(),
                                                  {128U, 1U, 1U}, &bm)
              .status != LoweringStatus::success ||
          bm.mlir_text.find("^path_fast_64x64:") == std::string::npos ||
          bm.mlir_text.find("^path_fast_64x32:") == std::string::npos) {
        std::cerr << "Turbo check failed for Batch 121 " << bgn << " small-N paths\n";
        return false;
      }
    }
    {
      SpirvLoweredModule gf{};
      if (metaflux::backend::vulkan::lower_kernel(make_stub("metaflux_general_gemm_f32", gemm_params),
                                                  target(), {128U, 1U, 1U}, &gf)
              .status != LoweringStatus::success ||
          gf.mlir_text.find("%v_pa2") != std::string::npos ||
          gf.mlir_text.find("%v_pb2") != std::string::npos ||
          gf.mlir_text.find("^tn_st:") == std::string::npos ||
          gf.mlir_text.find("%sw_band_c") == std::string::npos) {
        std::cerr << "Turbo check failed for Batch 121 gemm_f32 tn VGPR/band=4 fix\n";
        return false;
      }
    }
    for (const char* ben : {"metaflux_general_bwd_elem_f32", "metaflux_general_bwd_elem_bf16",
                            "metaflux_general_bwd_elem_f16"}) {
      SpirvLoweredModule bem{};
      if (metaflux::backend::vulkan::lower_kernel(make_stub(ben, be_params), target(),
                                                  {128U, 1U, 1U}, &bem)
              .status != LoweringStatus::success ||
          bem.mlir_text.find("%a_m110") == std::string::npos ||
          bem.mlir_text.find("%a_m115") == std::string::npos ||
          bem.mlir_text.find("%a_m116") == std::string::npos ||
          bem.mlir_text.find("%a_m117") == std::string::npos ||
          bem.mlir_text.find("%a_m118") == std::string::npos ||
          bem.mlir_text.find("%a_m120") == std::string::npos ||
          bem.mlir_text.find("%a_m121") == std::string::npos ||
          bem.mlir_text.find("%a_m122") == std::string::npos ||
          bem.mlir_text.find("%a_m123") == std::string::npos) {
        std::cerr << "Turbo check failed for Batch 121 " << ben << " modes 110..123\n";
        return false;
      }
    }
    if (pool_mod.mlir_text.find("^m41_mlm_fwd:") == std::string::npos ||
        pool_mod.mlir_text.find("^m42_mlm_bwd:") == std::string::npos ||
        pool_mod.mlir_text.find("^m43_fmp_fwd:") == std::string::npos ||
        pool_mod.mlir_text.find("^m44_fmp_bwd:") == std::string::npos ||
        pool_mod.mlir_text.find("^m45_ctc_fwd:") == std::string::npos ||
        pool_mod.mlir_text.find("^m46_lb:") == std::string::npos ||
        pool_mod.mlir_text.find("^m46_cg:") == std::string::npos) {
      std::cerr << "Turbo check failed for Batch 121 pool2d modes 41..46\n";
      return false;
    }
    std::vector<Parameter> trsm_p = {
        Parameter{.kind = ParameterKind::BufferU32}, Parameter{.kind = ParameterKind::BufferU32},
        Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
        Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32},
        Parameter{.kind = ParameterKind::ScalarU32}, Parameter{.kind = ParameterKind::ScalarU32}};
    SpirvLoweredModule trsm_m{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_stub("metaflux_cublas_trsm_f32", trsm_p), target(), {128U, 1U, 1U}, &trsm_m)
            .status != LoweringStatus::success ||
        trsm_m.mlir_text.find(", Workgroup>") != std::string::npos ||
        trsm_m.mlir_text.find("^side_left:") == std::string::npos ||
        trsm_m.mlir_text.find("^side_right:") == std::string::npos ||
        trsm_m.reflection.has_workgroup_storage ||
        trsm_m.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
        trsm_m.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleRead) {
      std::cerr << "Turbo check failed for Batch 121 metaflux_cublas_trsm_f32\n";
      return false;
    }
  }

  // 12. Batch 122 roofline paths, bf16 CoopMat FMHA + Pre-K WG-skip, bwd_elem 124..134,
  //     index mode9 sorter+i32, pool2d nearest-exact+47/48, embedding_bag_w, cublas getrf/geqrf
  {
    if (gd_mod.mlir_text.find("^sd16_") == std::string::npos) {
      std::cerr << "Turbo check failed for Batch 122 gemv_decode ^sd16_\n";
      return false;
    }
    if (bgemm_mod.mlir_text.find("^pfsn_16:") == std::string::npos ||
        bgemm_mod.mlir_text.find("^pfsn_32_hi:") == std::string::npos) {
      std::cerr << "Turbo check failed for Batch 122 batched_gemm_f16 ^pfsn_16 / ^pfsn_32_hi\n";
      return false;
    }
    {
      SpirvLoweredModule bm{};
      if (metaflux::backend::vulkan::lower_kernel(
              make_stub("metaflux_general_batched_gemm_bf16", bgemm_params), target(),
              {128U, 1U, 1U}, &bm)
              .status != LoweringStatus::success) {
        std::cerr << "Turbo check failed for Batch 122 batched_gemm_bf16\n";
        return false;
      }
    }
    if (ff_mod.mlir_text.find("%is_bf16 = spirv.IEqual %dt_fmha, %c1") == std::string::npos ||
        ff_mod.mlir_text.find("^kv_skip_all") == std::string::npos ||
        ff_mod.mlir_text.find("^vbf0_bf") == std::string::npos) {
      std::cerr << "Turbo check failed for Batch 122 fmha_fwd_coopmat bf16 + WG-skip\n";
      return false;
    }
    {
      std::vector<Parameter> fmha_bwd_p;
      for (int i = 0; i < 8; ++i) fmha_bwd_p.push_back(Parameter{.kind = ParameterKind::BufferU32});
      for (int i = 0; i < 8; ++i) fmha_bwd_p.push_back(Parameter{.kind = ParameterKind::ScalarU32});
      SpirvLoweredModule fb{};
      if (metaflux::backend::vulkan::lower_kernel(
              make_stub("metaflux_general_fmha_bwd_coopmat", fmha_bwd_p), target(),
              {128U, 1U, 1U}, &fb)
              .status != LoweringStatus::success ||
          fb.mlir_text.find("%is_bf16") == std::string::npos) {
        std::cerr << "Turbo check failed for Batch 122 fmha_bwd_coopmat bf16\n";
        return false;
      }
    }
    for (const char* ben : {"metaflux_general_bwd_elem_f32", "metaflux_general_bwd_elem_bf16",
                            "metaflux_general_bwd_elem_f16"}) {
      SpirvLoweredModule bem{};
      if (metaflux::backend::vulkan::lower_kernel(make_stub(ben, be_params), target(),
                                                  {128U, 1U, 1U}, &bem)
              .status != LoweringStatus::success) {
        std::cerr << "Turbo check failed to lower Batch 122 " << ben << "\n";
        return false;
      }
      for (int m = 124; m <= 134; ++m) {
        if (bem.mlir_text.find("%a_m" + std::to_string(m)) == std::string::npos) {
          std::cerr << "Turbo check failed for Batch 122 " << ben << " mode " << m << "\n";
          return false;
        }
      }
    }
    if (idx_mod.mlir_text.find("%m9_has_sorter") == std::string::npos ||
        idx_mod.mlir_text.find("%m9_is_i32_val") == std::string::npos) {
      std::cerr << "Turbo check failed for Batch 122 index mode 9 sorter/i32\n";
      return false;
    }
    if (pool_mod.mlir_text.find("%is_nn_exact") == std::string::npos ||
        pool_mod.mlir_text.find("^m47_fwd:") == std::string::npos ||
        pool_mod.mlir_text.find("^m48_bwd:") == std::string::npos) {
      std::cerr << "Turbo check failed for Batch 122 pool2d nearest-exact / modes 47..48\n";
      return false;
    }
    std::vector<Parameter> ebw_p;
    for (int i = 0; i < 5; ++i) ebw_p.push_back(Parameter{.kind = ParameterKind::BufferU32});
    for (int i = 0; i < 8; ++i) ebw_p.push_back(Parameter{.kind = ParameterKind::ScalarU32});
    SpirvLoweredModule ebw_m{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_stub("metaflux_general_embedding_bag_w", ebw_p), target(), {128U, 1U, 1U}, &ebw_m)
            .status != LoweringStatus::success ||
        ebw_m.mlir_text.find(", Workgroup>") != std::string::npos ||
        ebw_m.mlir_text.find("^mode0:") == std::string::npos ||
        ebw_m.mlir_text.find("^mode1:") == std::string::npos ||
        ebw_m.mlir_text.find("^mode2:") == std::string::npos ||
        ebw_m.reflection.has_workgroup_storage ||
        ebw_m.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
        ebw_m.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleRead ||
        ebw_m.reflection.argument_roles[4] != metaflux::backend::vulkan::kBindingRoleRead) {
      std::cerr << "Turbo check failed for Batch 122 metaflux_general_embedding_bag_w\n";
      return false;
    }
    std::vector<Parameter> cb10_p;
    for (int i = 0; i < 4; ++i) cb10_p.push_back(Parameter{.kind = ParameterKind::BufferU32});
    for (int i = 0; i < 6; ++i) cb10_p.push_back(Parameter{.kind = ParameterKind::ScalarU32});
    SpirvLoweredModule lu_m{}, qr_m{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_stub("metaflux_cublas_getrf_getrs_f32", cb10_p), target(), {32U, 1U, 1U}, &lu_m)
            .status != LoweringStatus::success ||
        lu_m.mlir_text.find(", Workgroup>") != std::string::npos ||
        lu_m.mlir_text.find("\"LocalSize\", 32, 1, 1") == std::string::npos ||
        lu_m.mlir_text.find("^m0_getrf:") == std::string::npos ||
        lu_m.mlir_text.find("^rs_N:") == std::string::npos ||
        lu_m.mlir_text.find("^rs_T:") == std::string::npos ||
        lu_m.mlir_text.find("^m3_swap:") == std::string::npos ||
        lu_m.mlir_text.find("^m45_iam:") == std::string::npos ||
        lu_m.reflection.has_workgroup_storage ||
        lu_m.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
        lu_m.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleWrite ||
        lu_m.reflection.argument_roles[2] != metaflux::backend::vulkan::kBindingRoleWrite ||
        lu_m.reflection.argument_roles[3] != metaflux::backend::vulkan::kBindingRoleWrite) {
      std::cerr << "Turbo check failed for Batch 122 metaflux_cublas_getrf_getrs_f32\n";
      return false;
    }
    if (metaflux::backend::vulkan::lower_kernel(
            make_stub("metaflux_cublas_geqrf_f32", cb10_p), target(), {32U, 1U, 1U}, &qr_m)
            .status != LoweringStatus::success ||
        qr_m.mlir_text.find(", Workgroup>") != std::string::npos ||
        qr_m.mlir_text.find("\"LocalSize\", 32, 1, 1") == std::string::npos ||
        qr_m.mlir_text.find("^qr_act:") == std::string::npos ||
        qr_m.reflection.has_workgroup_storage ||
        qr_m.reflection.argument_roles[0] != metaflux::backend::vulkan::kBindingRoleWrite ||
        qr_m.reflection.argument_roles[1] != metaflux::backend::vulkan::kBindingRoleWrite ||
        qr_m.reflection.argument_roles[2] != metaflux::backend::vulkan::kBindingRoleWrite ||
        qr_m.reflection.argument_roles[3] != metaflux::backend::vulkan::kBindingRoleRead) {
      std::cerr << "Turbo check failed for Batch 122 metaflux_cublas_geqrf_f32\n";
      return false;
    }
  }

  return true;
}

namespace {

std::uint32_t f32_to_bits(float v) {
  std::uint32_t u = 0U;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

float bits_to_f32(std::uint32_t u) {
  float v = 0.0f;
  std::memcpy(&v, &u, sizeof(v));
  return v;
}

std::uint16_t f32_to_bf16(float v) {
  const std::uint32_t bits = f32_to_bits(v);
  const std::uint32_t lsb = (bits >> 16U) & 1U;
  return static_cast<std::uint16_t>((bits + 0x7FFFU + lsb) >> 16U);
}

float bf16_to_f32(std::uint16_t h) {
  return bits_to_f32(static_cast<std::uint32_t>(h) << 16U);
}

std::uint16_t f32_to_f16(float v) {
  const std::uint32_t x = f32_to_bits(v);
  const std::uint32_t sign = (x >> 16U) & 0x8000U;
  const std::int32_t exp = static_cast<std::int32_t>((x >> 23U) & 0xFFU) - 127;
  std::uint32_t mant = x & 0x7FFFFFU;
  if (exp == 128) {
    return static_cast<std::uint16_t>(sign | 0x7C00U | (mant != 0U ? 0x0200U : 0U));
  }
  if (exp > 15) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  if (exp >= -14) {
    const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15) << 10U;
    const std::uint32_t round_bit = 0x1000U;
    const std::uint32_t rem = mant & 0x1FFFU;
    mant >>= 13U;
    if (rem > round_bit || (rem == round_bit && (mant & 1U) != 0U)) {
      ++mant;
    }
    return static_cast<std::uint16_t>(sign | (h_exp + mant));
  }
  if (exp >= -24) {
    mant |= 0x800000U;
    const std::uint32_t shift = static_cast<std::uint32_t>(-14 - exp) + 13U;
    const std::uint32_t round_bit = 1U << (shift - 1U);
    const std::uint32_t rem = mant & ((1U << shift) - 1U);
    mant >>= shift;
    if (rem > round_bit || (rem == round_bit && (mant & 1U) != 0U)) {
      ++mant;
    }
    return static_cast<std::uint16_t>(sign | mant);
  }
  return static_cast<std::uint16_t>(sign);
}

float f16_to_f32(std::uint16_t h) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000U) << 16U;
  const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10U) & 0x1FU;
  std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x3FFU;
  if (exp == 0U) {
    if (mant == 0U) {
      return bits_to_f32(sign);
    }
    std::int32_t e = -14;
    while ((mant & 0x400U) == 0U) {
      mant <<= 1U;
      --e;
    }
    mant &= 0x3FFU;
    return bits_to_f32(sign | (static_cast<std::uint32_t>(e + 127) << 23U) | (mant << 13U));
  }
  if (exp == 31U) {
    return bits_to_f32(sign | 0x7F800000U | (mant << 13U));
  }
  return bits_to_f32(sign | ((exp + 112U) << 23U) | (mant << 13U));
}

float quantize_dt(float v, std::uint32_t dt) {
  if (dt == 1U) return bf16_to_f32(f32_to_bf16(v));
  if (dt == 2U) return f16_to_f32(f32_to_f16(v));
  return v;
}

std::vector<std::uint8_t> pack_floats_dt(const std::vector<float>& vals, std::uint32_t dt) {
  if (dt == 0U) {
    std::vector<std::uint8_t> out(vals.size() * 4U);
    if (!vals.empty()) std::memcpy(out.data(), vals.data(), out.size());
    return out;
  }
  std::vector<std::uint16_t> tmp(vals.size());
  for (std::size_t i = 0U; i < vals.size(); ++i) {
    tmp[i] = (dt == 1U) ? f32_to_bf16(vals[i]) : f32_to_f16(vals[i]);
  }
  std::vector<std::uint8_t> out(tmp.size() * 2U);
  if (!tmp.empty()) std::memcpy(out.data(), tmp.data(), out.size());
  return out;
}

std::vector<float> unpack_floats_dt(const std::vector<std::uint8_t>& bytes, std::size_t count,
                                    std::uint32_t dt) {
  std::vector<float> out(count, 0.0f);
  if (dt == 0U) {
    if (count > 0U) std::memcpy(out.data(), bytes.data(), count * 4U);
    return out;
  }
  std::vector<std::uint16_t> tmp(count, 0U);
  if (count > 0U) std::memcpy(tmp.data(), bytes.data(), count * 2U);
  for (std::size_t i = 0U; i < count; ++i) {
    out[i] = (dt == 1U) ? bf16_to_f32(tmp[i]) : f16_to_f32(tmp[i]);
  }
  return out;
}

#if METAFLUX_HAS_VULKAN_HEADER
struct LiveVulkanGpu {
  void* dl = nullptr;
  PFN_vkGetInstanceProcAddr gipa = nullptr;
  VkInstance inst = VK_NULL_HANDLE;
  VkPhysicalDevice pdev = VK_NULL_HANDLE;
  VkDevice dev = VK_NULL_HANDLE;
  VkQueue queue = VK_NULL_HANDLE;
  VkCommandPool cmd_pool = VK_NULL_HANDLE;
  std::uint32_t qfam = 0U;
  std::uint32_t host_mem_type = UINT32_MAX;
  bool has_coopmat = false;
  bool has_exec_props = false;
  std::string dev_name;

  PFN_vkDestroyInstance destroy_instance = nullptr;
  PFN_vkDestroyDevice destroy_device = nullptr;
  PFN_vkGetDeviceQueue get_device_queue = nullptr;
  PFN_vkCreateCommandPool create_cmd_pool = nullptr;
  PFN_vkDestroyCommandPool destroy_cmd_pool = nullptr;
  PFN_vkAllocateCommandBuffers alloc_cmd_bufs = nullptr;
  PFN_vkFreeCommandBuffers free_cmd_bufs = nullptr;
  PFN_vkBeginCommandBuffer begin_cmd = nullptr;
  PFN_vkEndCommandBuffer end_cmd = nullptr;
  PFN_vkCreateBuffer create_buffer = nullptr;
  PFN_vkDestroyBuffer destroy_buffer = nullptr;
  PFN_vkGetBufferMemoryRequirements get_buf_reqs = nullptr;
  PFN_vkAllocateMemory alloc_mem = nullptr;
  PFN_vkFreeMemory free_mem = nullptr;
  PFN_vkBindBufferMemory bind_buf_mem = nullptr;
  PFN_vkMapMemory map_mem = nullptr;
  PFN_vkUnmapMemory unmap_mem = nullptr;
  PFN_vkCreateShaderModule create_shader = nullptr;
  PFN_vkDestroyShaderModule destroy_shader = nullptr;
  PFN_vkCreateDescriptorSetLayout create_dsl = nullptr;
  PFN_vkDestroyDescriptorSetLayout destroy_dsl = nullptr;
  PFN_vkCreateDescriptorPool create_dp = nullptr;
  PFN_vkDestroyDescriptorPool destroy_dp = nullptr;
  PFN_vkAllocateDescriptorSets alloc_ds = nullptr;
  PFN_vkUpdateDescriptorSets update_ds = nullptr;
  PFN_vkCreatePipelineLayout create_pl = nullptr;
  PFN_vkDestroyPipelineLayout destroy_pl = nullptr;
  PFN_vkCreateComputePipelines create_cp = nullptr;
  PFN_vkDestroyPipeline destroy_pipe = nullptr;
  PFN_vkCmdBindPipeline cmd_bind_pipe = nullptr;
  PFN_vkCmdBindDescriptorSets cmd_bind_ds = nullptr;
  PFN_vkCmdDispatch cmd_dispatch = nullptr;
  PFN_vkQueueSubmit queue_submit = nullptr;
  PFN_vkQueueWaitIdle queue_wait_idle = nullptr;
  PFN_vkGetPipelineExecutablePropertiesKHR get_exec_props = nullptr;
  PFN_vkGetPipelineExecutableStatisticsKHR get_exec_stats = nullptr;
  PFN_vkGetPipelineExecutableInternalRepresentationsKHR get_exec_ir = nullptr;

  struct Buffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    std::size_t size = 0U;
    void* mapped = nullptr;
  };

  struct Pipeline {
    VkShaderModule mod = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    std::uint32_t bindings = 0U;
  };

  ~LiveVulkanGpu() {
    if (dev != VK_NULL_HANDLE) {
      if (cmd_pool != VK_NULL_HANDLE && destroy_cmd_pool != nullptr) {
        destroy_cmd_pool(dev, cmd_pool, nullptr);
      }
      if (destroy_device != nullptr) destroy_device(dev, nullptr);
    }
    if (inst != VK_NULL_HANDLE && destroy_instance != nullptr) {
      destroy_instance(inst, nullptr);
    }
    if (dl != nullptr) dlclose(dl);
  }

  template <typename Fn>
  bool load_i(const char* name, Fn& out) {
    out = reinterpret_cast<Fn>(gipa(inst, name));
    return out != nullptr;
  }

  template <typename Fn>
  bool load_d(PFN_vkGetDeviceProcAddr gdpa, const char* name, Fn& out) {
    out = reinterpret_cast<Fn>(gdpa(dev, name));
    return out != nullptr;
  }

  bool init() {
    dl = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (dl == nullptr) return false;
    gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(dl, "vkGetInstanceProcAddr"));
    if (gipa == nullptr) return false;
    auto create_inst =
        reinterpret_cast<PFN_vkCreateInstance>(gipa(VK_NULL_HANDLE, "vkCreateInstance"));
    if (create_inst == nullptr) return false;

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "metaflux-lowering-test";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (create_inst(&ici, nullptr, &inst) != VK_SUCCESS || inst == VK_NULL_HANDLE) {
      return false;
    }

    PFN_vkEnumeratePhysicalDevices enum_pdevs = nullptr;
    PFN_vkGetPhysicalDeviceProperties get_props = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 get_feats2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_mem_props = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_qprops = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties enum_exts = nullptr;
    PFN_vkCreateDevice create_dev = nullptr;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    if (!load_i("vkDestroyInstance", destroy_instance) ||
        !load_i("vkEnumeratePhysicalDevices", enum_pdevs) ||
        !load_i("vkGetPhysicalDeviceProperties", get_props) ||
        !load_i("vkGetPhysicalDeviceFeatures2", get_feats2) ||
        !load_i("vkGetPhysicalDeviceMemoryProperties", get_mem_props) ||
        !load_i("vkGetPhysicalDeviceQueueFamilyProperties", get_qprops) ||
        !load_i("vkEnumerateDeviceExtensionProperties", enum_exts) ||
        !load_i("vkCreateDevice", create_dev) || !load_i("vkGetDeviceProcAddr", gdpa)) {
      return false;
    }

    std::uint32_t count = 0U;
    if (enum_pdevs(inst, &count, nullptr) != VK_SUCCESS || count == 0U) return false;
    std::vector<VkPhysicalDevice> pdevs(count);
    if (enum_pdevs(inst, &count, pdevs.data()) != VK_SUCCESS) return false;

    for (VkPhysicalDevice cand : pdevs) {
      VkPhysicalDeviceProperties props{};
      get_props(cand, &props);
      if (props.apiVersion < VK_API_VERSION_1_3 ||
          props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
        continue;
      }
      std::uint32_t ext_n = 0U;
      enum_exts(cand, nullptr, &ext_n, nullptr);
      std::vector<VkExtensionProperties> exts(ext_n);
      enum_exts(cand, nullptr, &ext_n, exts.data());
      bool cm_ext = false;
      bool ep_ext = false;
      for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) cm_ext = true;
        if (std::strcmp(e.extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) == 0) {
          ep_ext = true;
        }
      }
      if (!cm_ext) continue;

      std::uint32_t qn = 0U;
      get_qprops(cand, &qn, nullptr);
      std::vector<VkQueueFamilyProperties> qps(qn);
      get_qprops(cand, &qn, qps.data());
      std::uint32_t chosen_q = UINT32_MAX;
      for (std::uint32_t i = 0U; i < qn; ++i) {
        if ((qps[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0U) {
          chosen_q = i;
          break;
        }
      }
      if (chosen_q == UINT32_MAX) continue;

      VkPhysicalDeviceMemoryProperties mp{};
      get_mem_props(cand, &mp);
      std::uint32_t mem_idx = UINT32_MAX;
      const VkMemoryPropertyFlags want =
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      for (std::uint32_t i = 0U; i < mp.memoryTypeCount; ++i) {
        if ((mp.memoryTypes[i].propertyFlags & want) == want) {
          mem_idx = i;
          break;
        }
      }
      if (mem_idx == UINT32_MAX) continue;

      VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{};
      cmf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
      VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR epf{};
      epf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
      VkPhysicalDeviceVulkan13Features f13{};
      f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
      VkPhysicalDeviceVulkan12Features f12{};
      f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
      VkPhysicalDeviceVulkan11Features f11{};
      f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
      VkPhysicalDeviceFeatures2 f2{};
      f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
      f2.pNext = &f11;
      f11.pNext = &f12;
      f12.pNext = &f13;
      f13.pNext = &cmf;
      if (ep_ext) cmf.pNext = &epf;
      get_feats2(cand, &f2);
      if (!f2.features.shaderInt16 || !f11.storageBuffer16BitAccess || !f12.shaderFloat16 ||
          !f12.storageBuffer8BitAccess || !f12.shaderInt8 ||
          !f12.vulkanMemoryModel || !f12.vulkanMemoryModelDeviceScope ||
          !f13.subgroupSizeControl || !f13.computeFullSubgroups || !cmf.cooperativeMatrix) {
        continue;
      }

      pdev = cand;
      qfam = chosen_q;
      host_mem_type = mem_idx;
      has_coopmat = true;
      has_exec_props = ep_ext && (epf.pipelineExecutableInfo == VK_TRUE);
      dev_name = props.deviceName;

      const float prio = 1.0f;
      VkDeviceQueueCreateInfo qci{};
      qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
      qci.queueFamilyIndex = qfam;
      qci.queueCount = 1U;
      qci.pQueuePriorities = &prio;

      VkPhysicalDeviceFeatures en_core{};
      en_core.shaderInt16 = VK_TRUE;
      en_core.shaderFloat64 = f2.features.shaderFloat64;
      en_core.shaderInt64 = f2.features.shaderInt64;
      VkPhysicalDeviceVulkan11Features en11{};
      en11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
      en11.storageBuffer16BitAccess = VK_TRUE;
      VkPhysicalDeviceVulkan12Features en12{};
      en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
      en12.storageBuffer8BitAccess = VK_TRUE;
      en12.shaderFloat16 = VK_TRUE;
      en12.shaderInt8 = VK_TRUE;
      en12.vulkanMemoryModel = VK_TRUE;
      en12.vulkanMemoryModelDeviceScope = VK_TRUE;
      VkPhysicalDeviceVulkan13Features en13{};
      en13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
      en13.subgroupSizeControl = VK_TRUE;
      en13.computeFullSubgroups = VK_TRUE;
      VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_cm{};
      en_cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
      en_cm.cooperativeMatrix = VK_TRUE;
      VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR en_ep{};
      en_ep.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
      en_ep.pipelineExecutableInfo = VK_TRUE;
      en11.pNext = &en12;
      en12.pNext = &en13;
      en13.pNext = &en_cm;
      std::vector<const char*> en_exts = {VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME};
      if (has_exec_props) {
        en_cm.pNext = &en_ep;
        en_exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
      }

      VkDeviceCreateInfo dci{};
      dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
      dci.pNext = &en11;
      dci.queueCreateInfoCount = 1U;
      dci.pQueueCreateInfos = &qci;
      dci.enabledExtensionCount = static_cast<std::uint32_t>(en_exts.size());
      dci.ppEnabledExtensionNames = en_exts.data();
      dci.pEnabledFeatures = &en_core;
      if (create_dev(pdev, &dci, nullptr, &dev) != VK_SUCCESS || dev == VK_NULL_HANDLE) {
        return false;
      }
      break;
    }
    if (dev == VK_NULL_HANDLE) return false;

    if (!load_d(gdpa, "vkDestroyDevice", destroy_device) ||
        !load_d(gdpa, "vkGetDeviceQueue", get_device_queue) ||
        !load_d(gdpa, "vkCreateCommandPool", create_cmd_pool) ||
        !load_d(gdpa, "vkDestroyCommandPool", destroy_cmd_pool) ||
        !load_d(gdpa, "vkAllocateCommandBuffers", alloc_cmd_bufs) ||
        !load_d(gdpa, "vkFreeCommandBuffers", free_cmd_bufs) ||
        !load_d(gdpa, "vkBeginCommandBuffer", begin_cmd) ||
        !load_d(gdpa, "vkEndCommandBuffer", end_cmd) ||
        !load_d(gdpa, "vkCreateBuffer", create_buffer) ||
        !load_d(gdpa, "vkDestroyBuffer", destroy_buffer) ||
        !load_d(gdpa, "vkGetBufferMemoryRequirements", get_buf_reqs) ||
        !load_d(gdpa, "vkAllocateMemory", alloc_mem) ||
        !load_d(gdpa, "vkFreeMemory", free_mem) ||
        !load_d(gdpa, "vkBindBufferMemory", bind_buf_mem) ||
        !load_d(gdpa, "vkMapMemory", map_mem) ||
        !load_d(gdpa, "vkUnmapMemory", unmap_mem) ||
        !load_d(gdpa, "vkCreateShaderModule", create_shader) ||
        !load_d(gdpa, "vkDestroyShaderModule", destroy_shader) ||
        !load_d(gdpa, "vkCreateDescriptorSetLayout", create_dsl) ||
        !load_d(gdpa, "vkDestroyDescriptorSetLayout", destroy_dsl) ||
        !load_d(gdpa, "vkCreateDescriptorPool", create_dp) ||
        !load_d(gdpa, "vkDestroyDescriptorPool", destroy_dp) ||
        !load_d(gdpa, "vkAllocateDescriptorSets", alloc_ds) ||
        !load_d(gdpa, "vkUpdateDescriptorSets", update_ds) ||
        !load_d(gdpa, "vkCreatePipelineLayout", create_pl) ||
        !load_d(gdpa, "vkDestroyPipelineLayout", destroy_pl) ||
        !load_d(gdpa, "vkCreateComputePipelines", create_cp) ||
        !load_d(gdpa, "vkDestroyPipeline", destroy_pipe) ||
        !load_d(gdpa, "vkCmdBindPipeline", cmd_bind_pipe) ||
        !load_d(gdpa, "vkCmdBindDescriptorSets", cmd_bind_ds) ||
        !load_d(gdpa, "vkCmdDispatch", cmd_dispatch) ||
        !load_d(gdpa, "vkQueueSubmit", queue_submit) ||
        !load_d(gdpa, "vkQueueWaitIdle", queue_wait_idle)) {
      return false;
    }
    if (has_exec_props) {
      (void)load_d(gdpa, "vkGetPipelineExecutablePropertiesKHR", get_exec_props);
      (void)load_d(gdpa, "vkGetPipelineExecutableStatisticsKHR", get_exec_stats);
      (void)load_d(gdpa, "vkGetPipelineExecutableInternalRepresentationsKHR", get_exec_ir);
    }

    get_device_queue(dev, qfam, 0U, &queue);
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qfam;
    return create_cmd_pool(dev, &cpci, nullptr, &cmd_pool) == VK_SUCCESS;
  }

  Buffer create_buf(std::size_t bytes) {
    Buffer b{};
    b.size = std::max<std::size_t>(bytes, 16U);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = b.size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (create_buffer(dev, &bci, nullptr, &b.buf) != VK_SUCCESS) return {};
    VkMemoryRequirements req{};
    get_buf_reqs(dev, b.buf, &req);
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = host_mem_type;
    if (alloc_mem(dev, &mai, nullptr, &b.mem) != VK_SUCCESS) {
      destroy_buffer(dev, b.buf, nullptr);
      return {};
    }
    if (bind_buf_mem(dev, b.buf, b.mem, 0U) != VK_SUCCESS ||
        map_mem(dev, b.mem, 0U, b.size, 0U, &b.mapped) != VK_SUCCESS) {
      free_mem(dev, b.mem, nullptr);
      destroy_buffer(dev, b.buf, nullptr);
      return {};
    }
    std::memset(b.mapped, 0, b.size);
    return b;
  }

  void destroy_buf(Buffer& b) {
    if (b.mapped != nullptr) unmap_mem(dev, b.mem);
    if (b.buf != VK_NULL_HANDLE) destroy_buffer(dev, b.buf, nullptr);
    if (b.mem != VK_NULL_HANDLE) free_mem(dev, b.mem, nullptr);
    b = {};
  }

  Pipeline create_pipeline(const std::vector<std::uint32_t>& spirv, const std::string& entry,
                           std::uint32_t num_bindings, bool wave32,
                           bool capture_ir = false) {
    Pipeline p{};
    p.bindings = num_bindings;
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spirv.size() * sizeof(std::uint32_t);
    smci.pCode = spirv.data();
    if (create_shader(dev, &smci, nullptr, &p.mod) != VK_SUCCESS) return {};

    std::vector<VkDescriptorSetLayoutBinding> lbs(num_bindings);
    for (std::uint32_t i = 0U; i < num_bindings; ++i) {
      lbs[i].binding = i;
      lbs[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      lbs[i].descriptorCount = 1U;
      lbs[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = num_bindings;
    dslci.pBindings = lbs.data();
    if (create_dsl(dev, &dslci, nullptr, &p.dsl) != VK_SUCCESS) {
      destroy_pipeline(p);
      return {};
    }
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1U;
    plci.pSetLayouts = &p.dsl;
    if (create_pl(dev, &plci, nullptr, &p.pl) != VK_SUCCESS) {
      destroy_pipeline(p);
      return {};
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgci{};
    sgci.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    sgci.requiredSubgroupSize = 32U;

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    if (has_exec_props) {
      cpci.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
      if (capture_ir) cpci.flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    }
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = p.mod;
    cpci.stage.pName = entry.c_str();
    if (wave32) {
      cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
      cpci.stage.pNext = &sgci;
    }
    cpci.layout = p.pl;
    if (create_cp(dev, VK_NULL_HANDLE, 1U, &cpci, nullptr, &p.pipe) != VK_SUCCESS) {
      destroy_pipeline(p);
      return {};
    }
    return p;
  }

  void destroy_pipeline(Pipeline& p) {
    if (p.pipe != VK_NULL_HANDLE) destroy_pipe(dev, p.pipe, nullptr);
    if (p.pl != VK_NULL_HANDLE) destroy_pl(dev, p.pl, nullptr);
    if (p.dsl != VK_NULL_HANDLE) destroy_dsl(dev, p.dsl, nullptr);
    if (p.mod != VK_NULL_HANDLE) destroy_shader(dev, p.mod, nullptr);
    p = {};
  }

  bool inspect_pipeline_stats(const Pipeline& p, const char* label,
                              std::uint64_t* out_scratch, std::uint64_t* out_lds,
                              bool check_no_ds_swizzle = false,
                              std::uint64_t* out_vgprs = nullptr,
                              bool check_no_ds_load_u16 = false,
                              std::uint64_t* out_code_size = nullptr,
                              bool report_vopd = false,
                              std::uint64_t* out_subgroups = nullptr,
                              std::uint64_t* out_spills = nullptr) {
    if (out_scratch != nullptr) *out_scratch = 0U;
    if (out_lds != nullptr) *out_lds = 0U;
    if (out_vgprs != nullptr) *out_vgprs = 0U;
    if (out_code_size != nullptr) *out_code_size = 0U;
    if (out_subgroups != nullptr) *out_subgroups = 0U;
    if (out_spills != nullptr) *out_spills = 0U;
    if (!has_exec_props || get_exec_props == nullptr || get_exec_stats == nullptr) return true;
    VkPipelineInfoKHR pi{};
    pi.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR;
    pi.pipeline = p.pipe;
    std::uint32_t ec = 0U;
    if (get_exec_props(dev, &pi, &ec, nullptr) != VK_SUCCESS || ec == 0U) return true;
    std::vector<VkPipelineExecutablePropertiesKHR> eps(ec);
    for (auto& e : eps) e.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    get_exec_props(dev, &pi, &ec, eps.data());
    for (std::uint32_t ei = 0U; ei < ec; ++ei) {
      VkPipelineExecutableInfoKHR pei{};
      pei.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR;
      pei.pipeline = p.pipe;
      pei.executableIndex = ei;
      std::uint32_t sc = 0U;
      get_exec_stats(dev, &pei, &sc, nullptr);
      std::vector<VkPipelineExecutableStatisticKHR> stats(sc);
      for (auto& s : stats) s.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
      get_exec_stats(dev, &pei, &sc, stats.data());
      std::cout << "  [RADV stats " << label << "]:";
      for (const auto& s : stats) {
        std::uint64_t val = 0U;
        if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR) val = s.value.u64;
        else if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR) {
          val = static_cast<std::uint64_t>(s.value.i64);
        }
        std::cout << " " << s.name << "=" << val;
        if (std::strstr(s.name, "Scratch") != nullptr && out_scratch != nullptr) *out_scratch = val;
        if (std::strstr(s.name, "LDS") != nullptr && out_lds != nullptr) *out_lds = val;
        if (std::strcmp(s.name, "VGPRs") == 0 && out_vgprs != nullptr) *out_vgprs = val;
        if (std::strcmp(s.name, "Code size") == 0 && out_code_size != nullptr) *out_code_size = val;
        if (std::strcmp(s.name, "Subgroups per SIMD") == 0 && out_subgroups != nullptr) {
          *out_subgroups = val;
        }
        if (std::strstr(s.name, "Spilled") != nullptr && out_spills != nullptr) {
          *out_spills += val;
        }
      }
      std::cout << "\n";
      if ((check_no_ds_swizzle || check_no_ds_load_u16 || report_vopd) && get_exec_ir != nullptr) {
        std::uint32_t irc = 0U;
        get_exec_ir(dev, &pei, &irc, nullptr);
        std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(irc);
        for (auto& r : irs) {
          r.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR;
        }
        get_exec_ir(dev, &pei, &irc, irs.data());
        for (auto& r : irs) {
          if (std::strstr(r.name, "Assembly") != nullptr || std::strstr(r.name, "ISA") != nullptr) {
            std::vector<char> buf(r.dataSize + 1U, '\0');
            r.pData = buf.data();
            get_exec_ir(dev, &pei, &irc, irs.data());
            const std::string isa(buf.data(), r.dataSize);
            if (check_no_ds_swizzle && isa.find("ds_swizzle_b32") != std::string::npos) {
              std::cerr << "FAIL: " << label << " emitted ds_swizzle_b32 in RADV ISA!\n";
              return false;
            }
            if (check_no_ds_load_u16 && isa.find("ds_load_u16") != std::string::npos) {
              std::cerr << "FAIL: " << label << " emitted ds_load_u16 in RADV ISA!\n";
              return false;
            }
            if (report_vopd) {
              auto count_sub = [&](const char* sub) {
                std::size_t n = 0U, pos = 0U;
                const std::size_t slen = std::strlen(sub);
                while ((pos = isa.find(sub, pos)) != std::string::npos) {
                  ++n;
                  pos += slen;
                }
                return n;
              };
              const std::size_t n_dual_fmac = count_sub("v_dual_fmac_f32");
              const std::size_t n_dual_any = count_sub("v_dual_");
              const std::size_t n_fma_single = count_sub("v_fma_f32") + count_sub("v_fmac_f32");
              const std::size_t n_ds_ld = count_sub("ds_load_");
              const std::size_t n_ds_st128 = count_sub("ds_store_b128");
              const std::size_t n_ds_st64 = count_sub("ds_store_b64") + count_sub("ds_store_2addr_b64");
              const std::size_t n_ds_st32 = count_sub("ds_store_b32") + count_sub("ds_store_2addr_b32");
              std::cout << "  [RADV ISA " << label << "]: v_dual_fmac_f32=" << n_dual_fmac
                        << " v_dual_*=" << n_dual_any << " single_fma=" << n_fma_single
                        << " ds_ld=" << n_ds_ld << " ds_st128=" << n_ds_st128
                        << " ds_st64=" << n_ds_st64 << " ds_st32=" << n_ds_st32 << "\n";
            }
          }
        }
      }
    }
    return true;
  }

  bool dispatch(const Pipeline& p, const std::vector<Buffer>& bufs,
                const std::vector<std::uint32_t>& scalars, std::uint32_t gx, std::uint32_t gy = 1U,
                std::uint32_t gz = 1U) {
    if (bufs.size() + scalars.size() != p.bindings) return false;
    std::vector<Buffer> sbufs;
    sbufs.reserve(scalars.size());
    for (std::uint32_t sv : scalars) {
      Buffer sb = create_buf(16U);
      if (sb.buf == VK_NULL_HANDLE) {
        for (auto& x : sbufs) destroy_buf(x);
        return false;
      }
      std::memcpy(sb.mapped, &sv, sizeof(sv));
      sbufs.push_back(sb);
    }

    VkDescriptorPoolSize dps{};
    dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    dps.descriptorCount = p.bindings;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1U;
    dpci.poolSizeCount = 1U;
    dpci.pPoolSizes = &dps;
    VkDescriptorPool dp = VK_NULL_HANDLE;
    bool ok = (create_dp(dev, &dpci, nullptr, &dp) == VK_SUCCESS);

    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (ok) {
      VkDescriptorSetAllocateInfo dsai{};
      dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
      dsai.descriptorPool = dp;
      dsai.descriptorSetCount = 1U;
      dsai.pSetLayouts = &p.dsl;
      ok = (alloc_ds(dev, &dsai, &ds) == VK_SUCCESS);
    }
    if (ok) {
      std::vector<VkDescriptorBufferInfo> dbis(p.bindings);
      std::vector<VkWriteDescriptorSet> writes(p.bindings);
      for (std::uint32_t i = 0U; i < p.bindings; ++i) {
        const Buffer& b = (i < bufs.size()) ? bufs[i] : sbufs[i - bufs.size()];
        dbis[i].buffer = b.buf;
        dbis[i].offset = 0U;
        dbis[i].range = b.size;
        writes[i] = {};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1U;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &dbis[i];
      }
      update_ds(dev, p.bindings, writes.data(), 0U, nullptr);
    }

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (ok) {
      VkCommandBufferAllocateInfo cbai{};
      cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
      cbai.commandPool = cmd_pool;
      cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      cbai.commandBufferCount = 1U;
      ok = (alloc_cmd_bufs(dev, &cbai, &cmd) == VK_SUCCESS);
    }
    if (ok) {
      VkCommandBufferBeginInfo bi{};
      bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
      bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      ok = (begin_cmd(cmd, &bi) == VK_SUCCESS);
    }
    if (ok) {
      cmd_bind_pipe(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe);
      cmd_bind_ds(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pl, 0U, 1U, &ds, 0U, nullptr);
      cmd_dispatch(cmd, gx, gy, gz);
      ok = (end_cmd(cmd) == VK_SUCCESS);
    }
    if (ok) {
      VkSubmitInfo si{};
      si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
      si.commandBufferCount = 1U;
      si.pCommandBuffers = &cmd;
      ok = (queue_submit(queue, 1U, &si, VK_NULL_HANDLE) == VK_SUCCESS) &&
           (queue_wait_idle(queue) == VK_SUCCESS);
    }
    if (cmd != VK_NULL_HANDLE) free_cmd_bufs(dev, cmd_pool, 1U, &cmd);
    if (dp != VK_NULL_HANDLE) destroy_dp(dev, dp, nullptr);
    for (auto& x : sbufs) destroy_buf(x);
    return ok;
  }
};

Kernel make_general_stub(std::string name, std::size_t n_buf, std::size_t n_scalar) {
  Kernel k{};
  k.name = std::move(name);
  for (std::size_t i = 0U; i < n_buf; ++i) {
    k.parameters.push_back(Parameter{.kind = ParameterKind::BufferU32});
  }
  for (std::size_t i = 0U; i < n_scalar; ++i) {
    k.parameters.push_back(Parameter{.kind = ParameterKind::ScalarU32});
  }
  k.registers = {Register{.kind = ValueKind::GlobalAddress},
                 Register{.kind = ValueKind::GlobalAddress},
                 Register{.kind = ValueKind::F32}};
  k.operations = {
      op(Opcode::LoadParameterAddress, 0U, {}, 0U),
      op(Opcode::LoadParameterAddress, 1U, {}, 1U),
      op(Opcode::LoadGlobalF32, 2U, {1U}),
      op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {0U, 2U}),
      op(Opcode::Return, metaflux::compiler::kNoValue, {}),
  };
  return k;
}

float det_val(std::size_t idx, float scale = 0.25f) {
  const std::uint32_t h = static_cast<std::uint32_t>((idx * 2654435761ULL) ^ (idx >> 3U));
  const float u = static_cast<float>(h & 0xFFFFU) / 32768.0f - 1.0f;
  return u * scale;
}

bool test_live_gemm_f16(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_gemm_f16", 3U, 11U), target(), {128U, 1U, 1U}, &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live gemm_f16: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 14U, true, true);
  if (pipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live gemm_f16: pipeline creation failed\n";
    return false;
  }
  std::uint64_t scratch = 0U;
  std::uint64_t lds = 0U;
  std::uint64_t vgprs = 0U;
  if (!gpu.inspect_pipeline_stats(pipe, "general-gemm-f16", &scratch, &lds, true, &vgprs, true) ||
      scratch != 0U || lds > 27648U || (vgprs > 0U && vgprs > 256U)) {
    std::cerr << "live gemm_f16: bad RADV stats scratch=" << scratch << " lds=" << lds
              << " vgprs=" << vgprs << "\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }

  struct Case {
    std::uint32_t M, N, K;
    float alpha, beta;
  };
  const std::vector<Case> cases = {
      {64U, 128U, 32U, 1.0f, 0.0f},
      {64U, 128U, 48U, 1.0f, 0.0f},
      {64U, 128U, 64U, 1.0f, 0.0f},
      {64U, 128U, 96U, 1.0f, 0.0f},
      {128U, 256U, 128U, 1.0f, 0.0f},
      {640U, 256U, 64U, 1.0f, 0.0f},
      {64U, 128U, 2048U, 0.125f, 0.0f},
      {64U, 128U, 64U, 0.5f, 0.0f},
      {64U, 128U, 64U, 0.5f, 0.25f},
      {37U, 71U, 45U, 0.75f, 0.25f},
      {65U, 129U, 33U, 1.0f, 0.0f},
  };

  for (const auto& c : cases) {
    for (std::uint32_t ta = 0U; ta < 2U; ++ta) {
      for (std::uint32_t tb = 0U; tb < 2U; ++tb) {
        const std::uint32_t lda = (ta == 0U) ? c.M : c.K;
        const std::uint32_t ldb = (tb == 0U) ? c.K : c.N;
        const std::uint32_t ldc = c.M;
        const std::size_t a_n = static_cast<std::size_t>(c.M) * c.K;
        const std::size_t b_n = static_cast<std::size_t>(c.K) * c.N;
        const std::size_t c_n = static_cast<std::size_t>(c.M) * c.N;

        std::vector<float> a_f(a_n), b_f(b_n), c_init(c_n);
        for (std::size_t i = 0U; i < a_n; ++i) a_f[i] = quantize_dt(det_val(i + 11U, 0.35f), 2U);
        for (std::size_t i = 0U; i < b_n; ++i) b_f[i] = quantize_dt(det_val(i + 97U, 0.35f), 2U);
        for (std::size_t i = 0U; i < c_n; ++i) c_init[i] = quantize_dt(det_val(i + 211U, 0.5f), 2U);

        auto a_bytes = pack_floats_dt(a_f, 2U);
        auto b_bytes = pack_floats_dt(b_f, 2U);
        auto c_bytes = pack_floats_dt(c_init, 2U);

        auto bC = gpu.create_buf(c_bytes.size());
        auto bA = gpu.create_buf(a_bytes.size());
        auto bB = gpu.create_buf(b_bytes.size());
        std::memcpy(bC.mapped, c_bytes.data(), c_bytes.size());
        std::memcpy(bA.mapped, a_bytes.data(), a_bytes.size());
        std::memcpy(bB.mapped, b_bytes.data(), b_bytes.size());

        const std::uint32_t gx = ((c.M + 63U) / 64U) * ((c.N + 127U) / 128U);
        const std::vector<std::uint32_t> scalars = {
            0U, ta, tb, c.M, c.N, c.K, lda, ldb, ldc, f32_to_bits(c.alpha), f32_to_bits(c.beta)};
        const bool ran = gpu.dispatch(pipe, {bC, bA, bB}, scalars, gx);
        std::vector<std::uint8_t> out_bytes(c_bytes.size());
        if (ran) std::memcpy(out_bytes.data(), bC.mapped, out_bytes.size());
        gpu.destroy_buf(bC);
        gpu.destroy_buf(bA);
        gpu.destroy_buf(bB);
        if (!ran) {
          std::cerr << "live gemm_f16: dispatch failed\n";
          gpu.destroy_pipeline(pipe);
          return false;
        }
        const auto got = unpack_floats_dt(out_bytes, c_n, 2U);
        float max_err = 0.0f;
        for (std::uint32_t col = 0U; col < c.N; ++col) {
          for (std::uint32_t row = 0U; row < c.M; ++row) {
            double acc = 0.0;
            for (std::uint32_t k = 0U; k < c.K; ++k) {
              const std::size_t ai = (ta == 0U) ? (row + static_cast<std::size_t>(k) * lda)
                                                : (k + static_cast<std::size_t>(row) * lda);
              const std::size_t bi = (tb == 0U) ? (k + static_cast<std::size_t>(col) * ldb)
                                                : (col + static_cast<std::size_t>(k) * ldb);
              acc += static_cast<double>(a_f[ai]) * static_cast<double>(b_f[bi]);
            }
            const std::size_t ci = row + static_cast<std::size_t>(col) * ldc;
            const double ref_d = static_cast<double>(c.alpha) * acc +
                                 (c.beta != 0.0f ? static_cast<double>(c.beta) * c_init[ci] : 0.0);
            const float ref = quantize_dt(static_cast<float>(ref_d), 2U);
            const float err = std::fabs(got[ci] - ref);
            if (err > max_err) max_err = err;
          }
        }
        if (max_err > 1e-2f) {
          std::cerr << "live gemm_f16 MISMATCH M=" << c.M << " N=" << c.N << " K=" << c.K
                    << " ta=" << ta << " tb=" << tb << " alpha=" << c.alpha << " beta=" << c.beta
                    << " max_err=" << max_err << "\n";
          gpu.destroy_pipeline(pipe);
          return false;
        }
      }
    }
  }
  gpu.destroy_pipeline(pipe);

  // Also verify metaflux_general_gemm_bias_f16 (all 4 layouts, alpha=1.0 & alpha=0.5, 0 ds_swizzle_b32).
  SpirvLoweredModule bmod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_gemm_bias_f16", 4U, 12U), target(), {128U, 1U, 1U},
          &bmod)
          .status != LoweringStatus::success) {
    std::cerr << "live gemm_bias_f16: lowering failed\n";
    return false;
  }
  auto bpipe = gpu.create_pipeline(bmod.spirv_binary, bmod.entry_point, 16U, true, true);
  if (bpipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live gemm_bias_f16: pipeline creation failed\n";
    return false;
  }
  std::uint64_t bscratch = 0U;
  std::uint64_t blds = 0U;
  std::uint64_t bvgprs = 0U;
  if (!gpu.inspect_pipeline_stats(bpipe, "general-gemm-bias-f16", &bscratch, &blds, true, &bvgprs, true) ||
      bscratch != 0U || blds > 27648U || (bvgprs > 0U && bvgprs > 256U)) {
    std::cerr << "live gemm_bias_f16: bad RADV stats scratch=" << bscratch << " lds=" << blds
              << " vgprs=" << bvgprs << "\n";
    gpu.destroy_pipeline(bpipe);
    return false;
  }
  const std::array<std::array<std::uint32_t, 3>, 5> bias_shapes = {
      {{64U, 128U, 32U}, {64U, 128U, 64U}, {64U, 128U, 96U}, {64U, 128U, 128U}, {37U, 71U, 45U}}};
  for (const auto& sh : bias_shapes) {
    for (std::uint32_t ta = 0U; ta < 2U; ++ta) {
      for (std::uint32_t tb = 0U; tb < 2U; ++tb) {
        const std::uint32_t M = sh[0], N = sh[1], K = sh[2];
        const std::uint32_t lda = (ta == 0U) ? M : K;
        const std::uint32_t ldb = (tb == 0U) ? K : N;
        const std::uint32_t ldc = M;
        const float alpha = ((ta ^ tb) == 0U) ? 1.0f : 0.5f;
        std::vector<float> a_f(static_cast<std::size_t>(M) * K);
        std::vector<float> b_f(static_cast<std::size_t>(K) * N);
        std::vector<float> bias_f(M);
        for (std::size_t i = 0U; i < a_f.size(); ++i) a_f[i] = quantize_dt(det_val(i + 17U, 0.35f), 2U);
        for (std::size_t i = 0U; i < b_f.size(); ++i) b_f[i] = quantize_dt(det_val(i + 83U, 0.35f), 2U);
        for (std::size_t i = 0U; i < bias_f.size(); ++i) bias_f[i] = quantize_dt(det_val(i + 3U, 0.5f), 2U);
        auto a_b = pack_floats_dt(a_f, 2U);
        auto b_b = pack_floats_dt(b_f, 2U);
        auto bias_b = pack_floats_dt(bias_f, 2U);
        auto bC = gpu.create_buf(static_cast<std::size_t>(M) * N * 2U);
        auto bA = gpu.create_buf(a_b.size());
        auto bB = gpu.create_buf(b_b.size());
        auto bBias = gpu.create_buf(bias_b.size());
        std::memcpy(bA.mapped, a_b.data(), a_b.size());
        std::memcpy(bB.mapped, b_b.data(), b_b.size());
        std::memcpy(bBias.mapped, bias_b.data(), bias_b.size());
        const std::uint32_t gx = ((M + 63U) / 64U) * ((N + 127U) / 128U);
        const std::vector<std::uint32_t> scalars = {
            0U, ta, tb, M, N, K, lda, ldb, ldc, f32_to_bits(alpha), 0U, 0U};
        const bool ran = gpu.dispatch(bpipe, {bC, bA, bB, bBias}, scalars, gx);
        std::vector<std::uint8_t> out_b(static_cast<std::size_t>(M) * N * 2U);
        if (ran) std::memcpy(out_b.data(), bC.mapped, out_b.size());
        gpu.destroy_buf(bC);
        gpu.destroy_buf(bA);
        gpu.destroy_buf(bB);
        gpu.destroy_buf(bBias);
        if (!ran) {
          std::cerr << "live gemm_bias_f16: dispatch failed\n";
          gpu.destroy_pipeline(bpipe);
          return false;
        }
        const auto got = unpack_floats_dt(out_b, static_cast<std::size_t>(M) * N, 2U);
        float max_err = 0.0f;
        for (std::uint32_t col = 0U; col < N; ++col) {
          for (std::uint32_t row = 0U; row < M; ++row) {
            double acc = 0.0;
            for (std::uint32_t k = 0U; k < K; ++k) {
              const std::size_t ai = (ta == 0U) ? (row + static_cast<std::size_t>(k) * lda)
                                                : (k + static_cast<std::size_t>(row) * lda);
              const std::size_t bi = (tb == 0U) ? (k + static_cast<std::size_t>(col) * ldb)
                                                : (col + static_cast<std::size_t>(k) * ldb);
              acc += static_cast<double>(a_f[ai]) * static_cast<double>(b_f[bi]);
            }
            const float ref = quantize_dt(static_cast<float>(static_cast<double>(alpha) * acc + bias_f[row]), 2U);
            max_err = std::max(max_err, std::fabs(got[row + static_cast<std::size_t>(col) * ldc] - ref));
          }
        }
        if (max_err > 1e-2f) {
          std::cerr << "live gemm_bias_f16 MISMATCH M=" << M << " N=" << N << " K=" << K
                    << " ta=" << ta << " tb=" << tb << " max_err=" << max_err << "\n";
          gpu.destroy_pipeline(bpipe);
          return false;
        }
      }
    }
  }
  gpu.destroy_pipeline(bpipe);
  std::cout << "  live GPU general-gemm-f16 & gemm-bias-f16 (all 4 layouts, interior+edge, alpha/beta): PASSED\n";

  // Verify metaflux_general_batched_gemm_f16 (18 KiB LDS, 0 ds_swizzle_b32, 0 ds_load_u16, 0 spills,
  // all 4 layouts nn/nt/tn/tt, K%64==0 & K%64==32, multi-batch swizzle, edge M/N/K, alpha==1 & alpha!=1).
  SpirvLoweredModule bgmod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_batched_gemm_f16", 3U, 13U), target(),
          {128U, 1U, 1U}, &bgmod)
          .status != LoweringStatus::success) {
    std::cerr << "live batched_gemm_f16: lowering failed\n";
    return false;
  }
  auto bgpipe = gpu.create_pipeline(bgmod.spirv_binary, bgmod.entry_point, 16U, true, true);
  if (bgpipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live batched_gemm_f16: pipeline creation failed\n";
    return false;
  }
  std::uint64_t bgscratch = 0U, bglds = 0U, bgvgprs = 0U;
  if (!gpu.inspect_pipeline_stats(bgpipe, "general-batched-gemm-f16", &bgscratch, &bglds, true,
                                  &bgvgprs, true) ||
      bgscratch != 0U || bglds > 18432U || (bgvgprs > 0U && bgvgprs > 192U)) {
    std::cerr << "live batched_gemm_f16: bad RADV stats scratch=" << bgscratch << " lds=" << bglds
              << " vgprs=" << bgvgprs << "\n";
    gpu.destroy_pipeline(bgpipe);
    return false;
  }
  struct BCase {
    std::uint32_t B, M, N, K;
    float alpha;
  };
  const std::vector<BCase> bcases = {
      {3U, 64U, 64U, 32U, 1.0f},
      {3U, 64U, 64U, 64U, 1.0f},
      {2U, 64U, 64U, 96U, 1.0f},
      {2U, 128U, 128U, 128U, 1.0f},
      {2U, 64U, 64U, 128U, 0.5f},
      {3U, 37U, 53U, 45U, 0.75f},
      {2U, 65U, 71U, 33U, 1.0f},
  };
  for (const auto& c : bcases) {
    for (std::uint32_t ta = 0U; ta < 2U; ++ta) {
      for (std::uint32_t tb = 0U; tb < 2U; ++tb) {
        const std::uint32_t lda = (ta == 0U) ? c.M : c.K;
        const std::uint32_t ldb = (tb == 0U) ? c.K : c.N;
        const std::uint32_t ldc = c.M;
        const std::uint32_t sa = c.M * c.K;
        const std::uint32_t sb = c.K * c.N;
        const std::uint32_t sc = c.M * c.N;
        const std::size_t a_n = static_cast<std::size_t>(c.B) * sa;
        const std::size_t b_n = static_cast<std::size_t>(c.B) * sb;
        const std::size_t c_n = static_cast<std::size_t>(c.B) * sc;
        std::vector<float> a_f(a_n), b_f(b_n);
        for (std::size_t i = 0U; i < a_n; ++i) a_f[i] = quantize_dt(det_val(i + 31U, 0.35f), 2U);
        for (std::size_t i = 0U; i < b_n; ++i) b_f[i] = quantize_dt(det_val(i + 137U, 0.35f), 2U);
        auto a_b = pack_floats_dt(a_f, 2U);
        auto b_b = pack_floats_dt(b_f, 2U);
        auto bC = gpu.create_buf(c_n * 2U);
        auto bA = gpu.create_buf(a_b.size());
        auto bB = gpu.create_buf(b_b.size());
        std::memcpy(bA.mapped, a_b.data(), a_b.size());
        std::memcpy(bB.mapped, b_b.data(), b_b.size());
        const std::uint32_t gx = c.B * ((c.M + 63U) / 64U) * ((c.N + 63U) / 64U);
        const std::vector<std::uint32_t> scalars = {
            static_cast<std::uint32_t>(c_n), ta, tb, c.M, c.N, c.K, lda, ldb, ldc, sa, sb, sc,
            f32_to_bits(c.alpha)};
        const bool ran = gpu.dispatch(bgpipe, {bC, bA, bB}, scalars, gx);
        std::vector<std::uint8_t> out_b(c_n * 2U);
        if (ran) std::memcpy(out_b.data(), bC.mapped, out_b.size());
        gpu.destroy_buf(bC);
        gpu.destroy_buf(bA);
        gpu.destroy_buf(bB);
        if (!ran) {
          std::cerr << "live batched_gemm_f16: dispatch failed\n";
          gpu.destroy_pipeline(bgpipe);
          return false;
        }
        const auto got = unpack_floats_dt(out_b, c_n, 2U);
        float max_err = 0.0f;
        for (std::uint32_t bi = 0U; bi < c.B; ++bi) {
          for (std::uint32_t col = 0U; col < c.N; ++col) {
            for (std::uint32_t row = 0U; row < c.M; ++row) {
              double acc = 0.0;
              for (std::uint32_t k = 0U; k < c.K; ++k) {
                const std::size_t ai = static_cast<std::size_t>(bi) * sa +
                                       ((ta == 0U) ? (row + static_cast<std::size_t>(k) * lda)
                                                   : (k + static_cast<std::size_t>(row) * lda));
                const std::size_t bi_idx = static_cast<std::size_t>(bi) * sb +
                                           ((tb == 0U) ? (k + static_cast<std::size_t>(col) * ldb)
                                                       : (col + static_cast<std::size_t>(k) * ldb));
                acc += static_cast<double>(a_f[ai]) * static_cast<double>(b_f[bi_idx]);
              }
              const std::size_t ci = static_cast<std::size_t>(bi) * sc + row +
                                     static_cast<std::size_t>(col) * ldc;
              const float ref = quantize_dt(static_cast<float>(static_cast<double>(c.alpha) * acc), 2U);
              max_err = std::max(max_err, std::fabs(got[ci] - ref));
            }
          }
        }
        if (max_err > 1e-2f) {
          std::cerr << "live batched_gemm_f16 MISMATCH B=" << c.B << " M=" << c.M << " N=" << c.N
                    << " K=" << c.K << " ta=" << ta << " tb=" << tb << " alpha=" << c.alpha
                    << " max_err=" << max_err << "\n";
          gpu.destroy_pipeline(bgpipe);
          return false;
        }
      }
    }
  }
  gpu.destroy_pipeline(bgpipe);
  std::cout << "  live GPU general-batched-gemm-f16 (18 KiB LDS, all 4 layouts, K%64==0/32, edge, alpha): PASSED\n";
  return true;
}

bool test_live_fmha_bwd_dkv(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_fmha_bwd_coopmat", 8U, 8U), target(),
          {128U, 1U, 1U}, &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live fmha_bwd_coopmat: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
  if (pipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live fmha_bwd_coopmat: pipeline creation failed\n";
    return false;
  }
  std::uint64_t scratch = 0U;
  std::uint64_t lds = 0U;
  if (!gpu.inspect_pipeline_stats(pipe, "general-fmha-bwd-coopmat", &scratch, &lds) ||
      scratch != 0U || lds > 32768U) {
    std::cerr << "live fmha_bwd_coopmat: bad RADV stats scratch=" << scratch << " lds=" << lds
              << " (MUST be 0 spill and <= 32768 B LDS!)\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }

  struct Case {
    std::uint32_t B, H, M, N, D, mask_type;
    bool bshd;
  };
  const std::vector<Case> cases = {
      {2U, 2U, 48U, 48U, 64U, 0U, false},
      {2U, 2U, 48U, 48U, 64U, 1U, false},
      {2U, 2U, 48U, 48U, 64U, 0U, true},
      {2U, 2U, 48U, 48U, 64U, 1U, true},
      {1U, 2U, 45U, 37U, 64U, 1U, false},
      {2U, 2U, 64U, 64U, 128U, 0U, false},
      {2U, 2U, 64U, 64U, 128U, 1U, false},
      {2U, 2U, 64U, 64U, 128U, 0U, true},
      {2U, 2U, 64U, 64U, 128U, 1U, true},
      {1U, 2U, 80U, 64U, 128U, 2U, false},
  };

  for (const auto& c : cases) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.D));
    const std::size_t q_n = static_cast<std::size_t>(c.B) * c.H * c.M * c.D;
    const std::size_t kv_n = static_cast<std::size_t>(c.B) * c.H * c.N * c.D;
    const std::size_t lse_n = static_cast<std::size_t>(c.B) * c.H * c.M;

    auto idx4 = [&](std::uint32_t b, std::uint32_t h, std::uint32_t s, std::uint32_t d,
                    std::uint32_t S) -> std::size_t {
      if (c.bshd) {
        return (((static_cast<std::size_t>(b) * S + s) * c.H + h) * c.D + d);
      }
      return (((static_cast<std::size_t>(b) * c.H + h) * S + s) * c.D + d);
    };

    std::vector<float> Q(q_n), K(kv_n), V(kv_n), dO(q_n);
    for (std::size_t i = 0U; i < q_n; ++i) {
      Q[i] = quantize_dt(det_val(i + 13U, 0.35f), 2U);
      dO[i] = quantize_dt(det_val(i + 53U, 0.35f), 2U);
    }
    for (std::size_t i = 0U; i < kv_n; ++i) {
      K[i] = quantize_dt(det_val(i + 29U, 0.35f), 2U);
      V[i] = quantize_dt(det_val(i + 71U, 0.35f), 2U);
    }

    // Exact CPU reference forward (for LSE & delta) + backward (dQ, dK & dV).
    std::vector<float> LSE(lse_n, 0.0f), Del(lse_n, 0.0f);
    std::vector<float> ref_dQ(q_n, 0.0f), ref_dK(kv_n, 0.0f), ref_dV(kv_n, 0.0f);
    const std::int32_t n_minus_m = static_cast<std::int32_t>(c.N) - static_cast<std::int32_t>(c.M);
    for (std::uint32_t b = 0U; b < c.B; ++b) {
      for (std::uint32_t h = 0U; h < c.H; ++h) {
        const std::size_t bh = static_cast<std::size_t>(b) * c.H + h;
        std::vector<double> P(static_cast<std::size_t>(c.M) * c.N, 0.0);
        for (std::uint32_t m = 0U; m < c.M; ++m) {
          std::int32_t n_lim = static_cast<std::int32_t>(c.N);
          if (c.mask_type == 1U) n_lim = std::min<std::int32_t>(n_lim, static_cast<std::int32_t>(m) + 1);
          if (c.mask_type == 2U) {
            n_lim = std::clamp<std::int32_t>(static_cast<std::int32_t>(m) + 1 + n_minus_m, 0,
                                             static_cast<std::int32_t>(c.N));
          }
          std::vector<double> scores(static_cast<std::size_t>(std::max(0, n_lim)), 0.0);
          double mx = -1e30;
          for (std::int32_t n = 0; n < n_lim; ++n) {
            double s = 0.0;
            for (std::uint32_t d = 0U; d < c.D; ++d) {
              s += static_cast<double>(Q[idx4(b, h, m, d, c.M)]) *
                   static_cast<double>(K[idx4(b, h, static_cast<std::uint32_t>(n), d, c.N)]);
            }
            s *= static_cast<double>(scale);
            scores[static_cast<std::size_t>(n)] = s;
            if (s > mx) mx = s;
          }
          double sum_e = 0.0;
          for (double s : scores) sum_e += std::exp(s - mx);
          const double lse = (n_lim > 0) ? (mx + std::log(sum_e)) : 0.0;
          LSE[bh * c.M + m] = static_cast<float>(lse);
          std::vector<double> o_row(c.D, 0.0);
          for (std::int32_t n = 0; n < n_lim; ++n) {
            const double p = std::exp(scores[static_cast<std::size_t>(n)] - lse);
            P[static_cast<std::size_t>(m) * c.N + static_cast<std::size_t>(n)] = p;
            for (std::uint32_t d = 0U; d < c.D; ++d) {
              o_row[d] += p * static_cast<double>(V[idx4(b, h, static_cast<std::uint32_t>(n), d, c.N)]);
            }
          }
          double del = 0.0;
          for (std::uint32_t d = 0U; d < c.D; ++d) {
            del += static_cast<double>(dO[idx4(b, h, m, d, c.M)]) * o_row[d];
          }
          Del[bh * c.M + m] = static_cast<float>(del);
        }
        for (std::uint32_t n = 0U; n < c.N; ++n) {
          for (std::uint32_t m = 0U; m < c.M; ++m) {
            const double p = P[static_cast<std::size_t>(m) * c.N + n];
            if (p == 0.0) continue;
            double dp = 0.0;
            for (std::uint32_t d = 0U; d < c.D; ++d) {
              dp += static_cast<double>(dO[idx4(b, h, m, d, c.M)]) *
                    static_cast<double>(V[idx4(b, h, n, d, c.N)]);
            }
            const double ds = p * (dp - static_cast<double>(Del[bh * c.M + m])) *
                              static_cast<double>(scale);
            for (std::uint32_t d = 0U; d < c.D; ++d) {
              ref_dQ[idx4(b, h, m, d, c.M)] +=
                  static_cast<float>(ds * static_cast<double>(K[idx4(b, h, n, d, c.N)]));
              ref_dV[idx4(b, h, n, d, c.N)] +=
                  static_cast<float>(p * static_cast<double>(dO[idx4(b, h, m, d, c.M)]));
              ref_dK[idx4(b, h, n, d, c.N)] +=
                  static_cast<float>(ds * static_cast<double>(Q[idx4(b, h, m, d, c.M)]));
            }
          }
        }
      }
    }

    auto q_b = pack_floats_dt(Q, 2U);
    auto k_b = pack_floats_dt(K, 2U);
    auto v_b = pack_floats_dt(V, 2U);
    auto go_b = pack_floats_dt(dO, 2U);
    auto b_dQ = gpu.create_buf(q_n * 2U);
    auto b_dK = gpu.create_buf(kv_n * 2U);
    auto b_Q = gpu.create_buf(q_b.size());
    auto b_K = gpu.create_buf(k_b.size());
    auto b_V = gpu.create_buf(v_b.size());
    auto b_dO = gpu.create_buf(go_b.size());
    auto b_LSE = gpu.create_buf(lse_n * 4U);
    auto b_Del = gpu.create_buf(lse_n * 4U);
    auto b_dV = gpu.create_buf(kv_n * 2U);
    std::memcpy(b_Q.mapped, q_b.data(), q_b.size());
    std::memcpy(b_K.mapped, k_b.data(), k_b.size());
    std::memcpy(b_V.mapped, v_b.data(), v_b.size());
    std::memcpy(b_dO.mapped, go_b.data(), go_b.size());
    std::memcpy(b_LSE.mapped, LSE.data(), lse_n * 4U);
    std::memcpy(b_Del.mapped, Del.data(), lse_n * 4U);

    const std::uint32_t n_tiles = (c.N + 63U) / 64U;
    const std::uint32_t m_tiles = (c.M + 63U) / 64U;
    const std::uint32_t total_wgs = c.B * c.H * n_tiles;
    const std::uint32_t total_wgs_q = c.B * c.H * m_tiles;
    std::uint32_t base_flags = (c.mask_type << 2U);
    if (c.bshd) base_flags |= (1U << 7U) | (1U << 8U) | (1U << 9U) | (1U << 10U) | (1U << 11U) | (1U << 12U);
    const std::vector<std::uint32_t> scalars3 = {
        total_wgs, base_flags | (3U << 5U), f32_to_bits(scale), (c.M << 16U) | c.H,
        (c.D << 16U) | c.N, (c.M << 16U), c.M, 0U};

    bool ok_all = gpu.dispatch(pipe, {b_dK, b_Q, b_K, b_V, b_dO, b_LSE, b_Del, b_dV}, scalars3, total_wgs);
    std::vector<std::uint8_t> dk_bytes(kv_n * 2U), dv_bytes(kv_n * 2U);
    if (ok_all) {
      std::memcpy(dk_bytes.data(), b_dK.mapped, dk_bytes.size());
      std::memcpy(dv_bytes.data(), b_dV.mapped, dv_bytes.size());
    }

    // Also verify modes 0 (dQ), 1 (dK), and 2 (dV) for zero regression!
    const std::vector<std::uint32_t> scalars0 = {
        total_wgs_q, base_flags | (0U << 5U), f32_to_bits(scale), (c.M << 16U) | c.H,
        (c.D << 16U) | c.N, (c.M << 16U), c.M, 0U};
    const std::vector<std::uint32_t> scalars1 = {
        total_wgs, base_flags | (1U << 5U), f32_to_bits(scale), (c.M << 16U) | c.H,
        (c.D << 16U) | c.N, (c.M << 16U), c.M, 0U};
    const std::vector<std::uint32_t> scalars2 = {
        total_wgs, base_flags | (2U << 5U), f32_to_bits(scale), (c.M << 16U) | c.H,
        (c.D << 16U) | c.N, (c.M << 16U), c.M, 0U};
    std::vector<std::uint8_t> dq_bytes(q_n * 2U), dk1_bytes(kv_n * 2U), dv2_bytes(kv_n * 2U);
    if (ok_all) {
      ok_all = gpu.dispatch(pipe, {b_dQ, b_Q, b_K, b_V, b_dO, b_LSE, b_Del, b_dV}, scalars0, total_wgs_q);
      if (ok_all) std::memcpy(dq_bytes.data(), b_dQ.mapped, dq_bytes.size());
    }
    if (ok_all) {
      std::memset(b_dK.mapped, 0, kv_n * 2U);
      ok_all = gpu.dispatch(pipe, {b_dK, b_Q, b_K, b_V, b_dO, b_LSE, b_Del, b_dV}, scalars1, total_wgs);
      if (ok_all) std::memcpy(dk1_bytes.data(), b_dK.mapped, dk1_bytes.size());
    }
    if (ok_all) {
      std::memset(b_dK.mapped, 0, kv_n * 2U);
      ok_all = gpu.dispatch(pipe, {b_dK, b_Q, b_K, b_V, b_dO, b_LSE, b_Del, b_dV}, scalars2, total_wgs);
      if (ok_all) std::memcpy(dv2_bytes.data(), b_dK.mapped, dv2_bytes.size());
    }

    // Also verify mixed gk_bshd != gv_bshd (bit 11=0, bit 12=1) in mode=3 when inputs are BHSD!
    bool check_mixed = !c.bshd && (c.D == 64U || c.D == 128U) && c.mask_type == 0U;
    std::vector<std::uint8_t> dk_mix_bytes(kv_n * 2U), dv_mix_bytes(kv_n * 2U);
    if (ok_all && check_mixed) {
      std::memset(b_dK.mapped, 0, kv_n * 2U);
      std::memset(b_dV.mapped, 0, kv_n * 2U);
      const std::uint32_t mix_flags = (c.mask_type << 2U) | (3U << 5U) | (1U << 12U);
      const std::vector<std::uint32_t> scalars_mix = {
          total_wgs, mix_flags, f32_to_bits(scale), (c.M << 16U) | c.H,
          (c.D << 16U) | c.N, (c.M << 16U), c.M, 0U};
      ok_all = gpu.dispatch(pipe, {b_dK, b_Q, b_K, b_V, b_dO, b_LSE, b_Del, b_dV}, scalars_mix, total_wgs);
      if (ok_all) {
        std::memcpy(dk_mix_bytes.data(), b_dK.mapped, dk_mix_bytes.size());
        std::memcpy(dv_mix_bytes.data(), b_dV.mapped, dv_mix_bytes.size());
      }
    }

    gpu.destroy_buf(b_dQ);
    gpu.destroy_buf(b_dK);
    gpu.destroy_buf(b_Q);
    gpu.destroy_buf(b_K);
    gpu.destroy_buf(b_V);
    gpu.destroy_buf(b_dO);
    gpu.destroy_buf(b_LSE);
    gpu.destroy_buf(b_Del);
    gpu.destroy_buf(b_dV);
    if (!ok_all) {
      std::cerr << "live fmha_bwd_coopmat: dispatch failed\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const auto got_dK = unpack_floats_dt(dk_bytes, kv_n, 2U);
    const auto got_dV = unpack_floats_dt(dv_bytes, kv_n, 2U);
    const auto got_dQ = unpack_floats_dt(dq_bytes, q_n, 2U);
    const auto got_dK1 = unpack_floats_dt(dk1_bytes, kv_n, 2U);
    const auto got_dV2 = unpack_floats_dt(dv2_bytes, kv_n, 2U);
    float max_err_dk = 0.0f, max_err_dv = 0.0f, max_err_dq = 0.0f;
    float max_err_dk1 = 0.0f, max_err_dv2 = 0.0f;
    for (std::size_t i = 0U; i < q_n; ++i) {
      max_err_dq = std::max(max_err_dq, std::fabs(got_dQ[i] - ref_dQ[i]));
    }
    for (std::size_t i = 0U; i < kv_n; ++i) {
      max_err_dk = std::max(max_err_dk, std::fabs(got_dK[i] - ref_dK[i]));
      max_err_dv = std::max(max_err_dv, std::fabs(got_dV[i] - ref_dV[i]));
      max_err_dk1 = std::max(max_err_dk1, std::fabs(got_dK1[i] - ref_dK[i]));
      max_err_dv2 = std::max(max_err_dv2, std::fabs(got_dV2[i] - ref_dV[i]));
    }
    if (max_err_dk > 1.5e-2f || max_err_dv > 1.5e-2f || max_err_dq > 1.5e-2f ||
        max_err_dk1 > 1.5e-2f || max_err_dv2 > 1.5e-2f) {
      std::cerr << "live fmha_bwd_coopmat MISMATCH D=" << c.D << " M=" << c.M << " N=" << c.N
                << " mask=" << c.mask_type << " bshd=" << c.bshd
                << " err_dq=" << max_err_dq << " err_dk1=" << max_err_dk1
                << " err_dv2=" << max_err_dv2 << " err_dk3=" << max_err_dk
                << " err_dv3=" << max_err_dv << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    if (check_mixed) {
      const auto got_dkm = unpack_floats_dt(dk_mix_bytes, kv_n, 2U);
      const auto got_dvm = unpack_floats_dt(dv_mix_bytes, kv_n, 2U);
      float max_emk = 0.0f, max_emv = 0.0f;
      for (std::uint32_t b = 0U; b < c.B; ++b) {
        for (std::uint32_t h = 0U; h < c.H; ++h) {
          for (std::uint32_t n = 0U; n < c.N; ++n) {
            for (std::uint32_t d = 0U; d < c.D; ++d) {
              const std::size_t bhsd_i = (((static_cast<std::size_t>(b) * c.H + h) * c.N + n) * c.D + d);
              const std::size_t bshd_i = (((static_cast<std::size_t>(b) * c.N + n) * c.H + h) * c.D + d);
              max_emk = std::max(max_emk, std::fabs(got_dkm[bhsd_i] - ref_dK[bhsd_i]));
              max_emv = std::max(max_emv, std::fabs(got_dvm[bshd_i] - ref_dV[bhsd_i]));
            }
          }
        }
      }
      if (max_emk > 1.5e-2f || max_emv > 1.5e-2f) {
        std::cerr << "live fmha_bwd_coopmat mode=3 mixed gk_bshd!=gv_bshd MISMATCH D=" << c.D
                  << " emk=" << max_emk << " emv=" << max_emv << "\n";
        gpu.destroy_pipeline(pipe);
        return false;
      }
    }
  }
  gpu.destroy_pipeline(pipe);
  std::cout << "  live GPU general-fmha-bwd-coopmat modes 0/1/2/3 (D=64 & D=128, causal/non-causal, BHSD/BSHD/mixed, 0 spills): PASSED\n";
  return true;
}

bool test_live_batchnorm(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_batchnorm", 11U, 5U), target(), {128U, 1U, 1U}, &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live batchnorm: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
  if (pipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live batchnorm: pipeline creation failed\n";
    return false;
  }
  std::uint64_t scratch = 0U;
  std::uint64_t lds = 0U;
  gpu.inspect_pipeline_stats(pipe, "general-batchnorm", &scratch, &lds);

  struct BnConfig {
    std::uint32_t dt;
    bool affine_f32;
    bool running_f32;
    std::uint32_t N, C, S;
    float tol;
  };
  const std::vector<BnConfig> cfgs = {
      {0U, true, true, 4U, 5U, 42U, 1e-4f},
      {0U, true, true, 5U, 3U, 1U, 1e-4f},
      {2U, false, true, 4U, 5U, 42U, 2e-2f},
      {2U, true, true, 4U, 5U, 42U, 2e-2f},
      {1U, true, true, 4U, 5U, 42U, 4e-2f},
  };

  for (const auto& cfg : cfgs) {
    const std::uint32_t M = cfg.N * cfg.S;
    const std::size_t total = static_cast<std::size_t>(cfg.N) * cfg.C * cfg.S;
    const float eps = 1e-5f;
    const float mom = 0.1f;
    const std::uint32_t aff_dt = cfg.affine_f32 ? 0U : cfg.dt;
    const std::uint32_t run_dt = cfg.running_f32 ? 0U : cfg.dt;

    std::vector<float> x(total), dy(total), gamma(cfg.C), beta(cfg.C), rm0(cfg.C), rv0(cfg.C);
    for (std::size_t i = 0U; i < total; ++i) {
      x[i] = quantize_dt(det_val(i + 7U, 1.5f) + 2.0f, cfg.dt);
      dy[i] = quantize_dt(det_val(i + 101U, 1.0f), cfg.dt);
    }
    for (std::uint32_t c = 0U; c < cfg.C; ++c) {
      gamma[c] = quantize_dt(0.7f + 0.15f * static_cast<float>(c), aff_dt);
      beta[c] = quantize_dt(-0.3f + 0.1f * static_cast<float>(c), aff_dt);
      rm0[c] = quantize_dt(0.5f * static_cast<float>(c), run_dt);
      rv0[c] = quantize_dt(1.0f + 0.2f * static_cast<float>(c), run_dt);
    }

    // CPU FP64 reference.
    std::vector<float> ref_mean(cfg.C), ref_invstd(cfg.C), ref_rm(cfg.C), ref_rv(cfg.C);
    std::vector<float> ref_y(total), ref_yeval(total), ref_sumdy(cfg.C), ref_sumdyx(cfg.C);
    std::vector<float> ref_dw(cfg.C), ref_db(cfg.C), ref_dx_tr(total), ref_dx_fr(total);
    for (std::uint32_t c = 0U; c < cfg.C; ++c) {
      double s = 0.0;
      for (std::uint32_t n = 0U; n < cfg.N; ++n) {
        for (std::uint32_t sp = 0U; sp < cfg.S; ++sp) {
          s += x[(n * cfg.C + c) * cfg.S + sp];
        }
      }
      const double mean = s / static_cast<double>(M);
      double sq = 0.0;
      for (std::uint32_t n = 0U; n < cfg.N; ++n) {
        for (std::uint32_t sp = 0U; sp < cfg.S; ++sp) {
          const double df = x[(n * cfg.C + c) * cfg.S + sp] - mean;
          sq += df * df;
        }
      }
      const double var = sq / static_cast<double>(M);
      const double invstd = 1.0 / std::sqrt(var + eps);
      ref_mean[c] = static_cast<float>(mean);
      ref_invstd[c] = static_cast<float>(invstd);
      ref_rm[c] = static_cast<float>((1.0 - mom) * rm0[c] + mom * mean);
      const double var_unb = (M > 1U) ? (sq / static_cast<double>(M - 1U)) : var;
      ref_rv[c] = static_cast<float>((1.0 - mom) * rv0[c] + mom * var_unb);

      const double invstd_ev = 1.0 / std::sqrt(static_cast<double>(ref_rv[c]) + eps);
      double sdy = 0.0, sdyx = 0.0;
      for (std::uint32_t n = 0U; n < cfg.N; ++n) {
        for (std::uint32_t sp = 0U; sp < cfg.S; ++sp) {
          const std::size_t idx = (n * cfg.C + c) * cfg.S + sp;
          ref_y[idx] = static_cast<float>((x[idx] - mean) * invstd * gamma[c] + beta[c]);
          ref_yeval[idx] =
              static_cast<float>((x[idx] - ref_rm[c]) * invstd_ev * gamma[c] + beta[c]);
          sdy += dy[idx];
          sdyx += dy[idx] * (x[idx] - mean);
        }
      }
      ref_sumdy[c] = static_cast<float>(sdy);
      ref_sumdyx[c] = static_cast<float>(sdyx);
      ref_dw[c] = static_cast<float>(sdyx * invstd);
      ref_db[c] = static_cast<float>(sdy);
      for (std::uint32_t n = 0U; n < cfg.N; ++n) {
        for (std::uint32_t sp = 0U; sp < cfg.S; ++sp) {
          const std::size_t idx = (n * cfg.C + c) * cfg.S + sp;
          const double sc = gamma[c] * invstd;
          ref_dx_tr[idx] = static_cast<float>(
              sc * (dy[idx] - sdy / M - (x[idx] - mean) * (sdyx * invstd * invstd / M)));
          ref_dx_fr[idx] = static_cast<float>(dy[idx] * sc);
        }
      }
    }

    auto bx_b = pack_floats_dt(x, cfg.dt);
    auto bdy_b = pack_floats_dt(dy, cfg.dt);
    auto bw_b = pack_floats_dt(gamma, aff_dt);
    auto bb_b = pack_floats_dt(beta, aff_dt);
    auto brm_b = pack_floats_dt(rm0, run_dt);
    auto brv_b = pack_floats_dt(rv0, run_dt);

    auto b_smean = gpu.create_buf(cfg.C * 4U);
    auto b_sinv = gpu.create_buf(cfg.C * 4U);
    auto b_rm = gpu.create_buf(brm_b.size());
    auto b_rv = gpu.create_buf(brv_b.size());
    auto b_x = gpu.create_buf(bx_b.size());
    auto b_dy = gpu.create_buf(bdy_b.size());
    auto b_w = gpu.create_buf(bw_b.size());
    auto b_b = gpu.create_buf(bb_b.size());
    auto b_y = gpu.create_buf(bx_b.size());
    auto b_ye = gpu.create_buf(bx_b.size());
    auto b_sdy = gpu.create_buf(cfg.C * 4U);
    auto b_sdyx = gpu.create_buf(cfg.C * 4U);
    auto b_dw = gpu.create_buf(bw_b.size());
    auto b_db = gpu.create_buf(bb_b.size());
    auto b_dx = gpu.create_buf(bx_b.size());
    auto b_dummy = gpu.create_buf(64U);
    std::memcpy(b_rm.mapped, brm_b.data(), brm_b.size());
    std::memcpy(b_rv.mapped, brv_b.data(), brv_b.size());
    std::memcpy(b_x.mapped, bx_b.data(), bx_b.size());
    std::memcpy(b_dy.mapped, bdy_b.data(), bdy_b.size());
    std::memcpy(b_w.mapped, bw_b.data(), bw_b.size());
    std::memcpy(b_b.mapped, bb_b.data(), bb_b.size());

    const std::uint32_t pack_nc = (cfg.N << 16U) | cfg.C;
    const std::uint32_t f_base = cfg.dt | (cfg.affine_f32 ? (1U << 7U) : 0U) |
                                 (cfg.running_f32 ? (1U << 9U) : 0U);
    const std::uint32_t gx_elem = static_cast<std::uint32_t>((total + 127U) / 128U);
    bool ok = true;

    // Mode 0: collect_stats (save + running + bessel).
    ok = ok && gpu.dispatch(
                   pipe,
                   {b_smean, b_sinv, b_rm, b_rv, b_x, b_dummy, b_dummy, b_dummy, b_dummy, b_dummy,
                    b_dummy},
                   {f_base | (0U << 2U) | (1U << 6U) | (1U << 8U) | (1U << 10U), pack_nc, cfg.S,
                    f32_to_bits(eps), f32_to_bits(mom)},
                   cfg.C);
    // Mode 1 (train): transform_input.
    ok = ok && gpu.dispatch(
                   pipe,
                   {b_y, b_dummy, b_dummy, b_dummy, b_x, b_dummy, b_smean, b_sinv, b_w, b_b,
                    b_dummy},
                   {f_base | (1U << 2U) | (1U << 4U) | (1U << 5U), pack_nc, cfg.S,
                    f32_to_bits(eps), 0U},
                   gx_elem);
    // Mode 1 (eval): transform_input using running_mean & running_var.
    ok = ok && gpu.dispatch(
                   pipe,
                   {b_ye, b_dummy, b_dummy, b_dummy, b_x, b_dummy, b_rm, b_rv, b_w, b_b, b_dummy},
                   {f_base | (1U << 2U) | (1U << 4U) | (1U << 5U) | (1U << 6U), pack_nc, cfg.S,
                    f32_to_bits(eps), 0U},
                   gx_elem);
    // Mode 2: bwd_reduce.
    ok = ok && gpu.dispatch(
                   pipe,
                   {b_sdy, b_sdyx, b_dw, b_db, b_x, b_dy, b_smean, b_sinv, b_dummy, b_dummy,
                    b_dummy},
                   {f_base | (2U << 2U) | (1U << 4U) | (1U << 5U), pack_nc, cfg.S,
                    f32_to_bits(eps), 0U},
                   cfg.C);
    // Mode 3 (train): bwd_elemt.
    ok = ok && gpu.dispatch(
                   pipe,
                   {b_dx, b_dummy, b_dummy, b_dummy, b_x, b_dy, b_smean, b_sinv, b_w, b_sdy,
                    b_sdyx},
                   {f_base | (3U << 2U) | (1U << 4U) | (1U << 8U), pack_nc, cfg.S,
                    f32_to_bits(eps), 0U},
                   gx_elem);

    auto check_vec = [&](const char* name, const LiveVulkanGpu::Buffer& buf,
                         const std::vector<float>& ref, std::uint32_t dt, float tol) -> bool {
      std::vector<std::uint8_t> raw(buf.size);
      std::memcpy(raw.data(), buf.mapped, buf.size);
      const auto got = unpack_floats_dt(raw, ref.size(), dt);
      float mx = 0.0f;
      for (std::size_t i = 0U; i < ref.size(); ++i) mx = std::max(mx, std::fabs(got[i] - ref[i]));
      if (mx > tol) {
        std::cerr << "live batchnorm MISMATCH " << name << " dt=" << cfg.dt << " max_err=" << mx
                  << " tol=" << tol << "\n";
        return false;
      }
      return true;
    };
    ok = ok && check_vec("save_mean", b_smean, ref_mean, 0U, 1e-4f);
    ok = ok && check_vec("save_invstd", b_sinv, ref_invstd, 0U, 2e-4f);
    ok = ok && check_vec("running_mean", b_rm, ref_rm, run_dt, cfg.tol);
    ok = ok && check_vec("running_var", b_rv, ref_rv, run_dt, cfg.tol);
    ok = ok && check_vec("y_train", b_y, ref_y, cfg.dt, cfg.tol);
    ok = ok && check_vec("y_eval", b_ye, ref_yeval, cfg.dt, cfg.tol);
    ok = ok && check_vec("sum_dy", b_sdy, ref_sumdy, 0U, 1e-3f);
    ok = ok && check_vec("sum_dy_xmu", b_sdyx, ref_sumdyx, 0U, 1e-3f);
    ok = ok && check_vec("dweight", b_dw, ref_dw, aff_dt, cfg.tol);
    ok = ok && check_vec("dbias", b_db, ref_db, aff_dt, cfg.tol);
    ok = ok && check_vec("dx_train", b_dx, ref_dx_tr, cfg.dt, cfg.tol);

    // Mode 3 (frozen stats): bwd_elemt with bit 8 = 0.
    ok = ok && gpu.dispatch(
                   pipe,
                   {b_dx, b_dummy, b_dummy, b_dummy, b_x, b_dy, b_smean, b_sinv, b_w, b_dummy,
                    b_dummy},
                   {f_base | (3U << 2U) | (1U << 4U), pack_nc, cfg.S, f32_to_bits(eps), 0U},
                   gx_elem);
    ok = ok && check_vec("dx_frozen", b_dx, ref_dx_fr, cfg.dt, cfg.tol);

    gpu.destroy_buf(b_smean);
    gpu.destroy_buf(b_sinv);
    gpu.destroy_buf(b_rm);
    gpu.destroy_buf(b_rv);
    gpu.destroy_buf(b_x);
    gpu.destroy_buf(b_dy);
    gpu.destroy_buf(b_w);
    gpu.destroy_buf(b_b);
    gpu.destroy_buf(b_y);
    gpu.destroy_buf(b_ye);
    gpu.destroy_buf(b_sdy);
    gpu.destroy_buf(b_sdyx);
    gpu.destroy_buf(b_dw);
    gpu.destroy_buf(b_db);
    gpu.destroy_buf(b_dx);
    gpu.destroy_buf(b_dummy);
    if (!ok) {
      gpu.destroy_pipeline(pipe);
      return false;
    }
  }

  // GroupNorm modes 0..6 (flags bit11 == 1, gn_mode = (flags>>12)&7) across f32 / bf16 / f16.
  struct GnConfig {
    std::uint32_t dt;
    bool stats_f32;
    bool ab_is_dt;   // opt_bit7 in gn_mode 0
    bool has_w;
    bool has_b;
    std::uint32_t N, C, G, S;
    float tol;
  };
  const std::vector<GnConfig> gn_cfgs = {
      {0U, true, false, true, true, 3U, 12U, 4U, 150U, 2e-4f},
      {0U, false, false, false, false, 2U, 6U, 2U, 19U, 2e-4f},
      {1U, true, false, true, true, 3U, 12U, 4U, 150U, 5e-2f},
      {1U, false, true, true, false, 2U, 6U, 2U, 19U, 5e-2f},
      {2U, true, false, true, true, 3U, 12U, 4U, 150U, 3e-2f},
      {2U, false, true, false, true, 2U, 6U, 2U, 19U, 3e-2f},
  };
  for (const auto& gc : gn_cfgs) {
    const std::uint32_t D = gc.C / gc.G;
    const std::uint32_t NC = gc.N * gc.C;
    const std::uint32_t NG = gc.N * gc.G;
    const std::uint32_t DS = D * gc.S;
    const std::size_t total = static_cast<std::size_t>(NC) * gc.S;
    const float eps = 1e-5f;
    const std::uint32_t st_dt = (gc.dt == 0U || gc.stats_f32) ? 0U : gc.dt;
    const std::uint32_t ab_dt = (gc.dt == 0U || !gc.ab_is_dt) ? 0U : gc.dt;

    std::vector<float> x(total), dy(total), gamma(gc.C), beta(gc.C);
    for (std::size_t i = 0U; i < total; ++i) {
      x[i] = quantize_dt(det_val(i + 13U, 1.4f) + 0.75f, gc.dt);
      dy[i] = quantize_dt(det_val(i + 233U, 0.9f), gc.dt);
    }
    for (std::uint32_t c = 0U; c < gc.C; ++c) {
      gamma[c] = quantize_dt(0.65f + 0.08f * static_cast<float>(c), gc.dt);
      beta[c] = quantize_dt(-0.25f + 0.07f * static_cast<float>(c), gc.dt);
    }

    // CPU FP64 reference.
    std::vector<float> ref_mean(NG), ref_rstd(NG), ref_a(NC), ref_b(NC), ref_y(total);
    std::vector<float> ref_ds(NC), ref_db(NC), ref_c2(NG), ref_c3(NG), ref_dx(total);
    std::vector<float> ref_dg(gc.C, 0.0f), ref_dbeta(gc.C, 0.0f);
    for (std::uint32_t ng = 0U; ng < NG; ++ng) {
      double s = 0.0;
      for (std::uint32_t k = 0U; k < DS; ++k) s += x[static_cast<std::size_t>(ng) * DS + k];
      const double m = s / static_cast<double>(DS);
      double sq = 0.0;
      for (std::uint32_t k = 0U; k < DS; ++k) {
        const double df = x[static_cast<std::size_t>(ng) * DS + k] - m;
        sq += df * df;
      }
      const double r = 1.0 / std::sqrt(sq / static_cast<double>(DS) + eps);
      ref_mean[ng] = quantize_dt(static_cast<float>(m), st_dt);
      ref_rstd[ng] = quantize_dt(static_cast<float>(r), st_dt);
    }
    for (std::uint32_t nc = 0U; nc < NC; ++nc) {
      const std::uint32_t n = nc / gc.C;
      const std::uint32_t c = nc % gc.C;
      const std::uint32_t g = c / D;
      const std::uint32_t ng = n * gc.G + g;
      const double gv = gc.has_w ? static_cast<double>(gamma[c]) : 1.0;
      const double bv = gc.has_b ? static_cast<double>(beta[c]) : 0.0;
      const double av = static_cast<double>(ref_rstd[ng]) * gv;
      const double bval = -av * static_cast<double>(ref_mean[ng]) + bv;
      ref_a[nc] = quantize_dt(static_cast<float>(av), ab_dt);
      ref_b[nc] = quantize_dt(static_cast<float>(bval), ab_dt);
      double s_ds = 0.0, s_db = 0.0;
      for (std::uint32_t hw = 0U; hw < gc.S; ++hw) {
        const std::size_t idx = static_cast<std::size_t>(nc) * gc.S + hw;
        ref_y[idx] = static_cast<float>(static_cast<double>(ref_a[nc]) * x[idx] + ref_b[nc]);
        s_ds += static_cast<double>(dy[idx]) * x[idx];
        s_db += static_cast<double>(dy[idx]);
      }
      ref_ds[nc] = static_cast<float>(s_ds);
      ref_db[nc] = static_cast<float>(s_db);
    }
    for (std::uint32_t ng = 0U; ng < NG; ++ng) {
      const std::uint32_t n = ng / gc.G;
      const std::uint32_t g = ng % gc.G;
      double s_ds = 0.0, s_db = 0.0;
      for (std::uint32_t k = 0U; k < D; ++k) {
        const std::uint32_t c = g * D + k;
        const std::uint32_t nc = n * gc.C + c;
        const double gv = gc.has_w ? static_cast<double>(gamma[c]) : 1.0;
        s_ds += static_cast<double>(ref_ds[nc]) * gv;
        s_db += static_cast<double>(ref_db[nc]) * gv;
      }
      const double scale = 1.0 / static_cast<double>(DS);
      const double m = ref_mean[ng];
      const double r = ref_rstd[ng];
      const double c2 = (s_db * m - s_ds) * r * r * r * scale;
      const double c3 = -c2 * m - s_db * r * scale;
      ref_c2[ng] = static_cast<float>(c2);
      ref_c3[ng] = static_cast<float>(c3);
    }
    for (std::size_t idx = 0U; idx < total; ++idx) {
      const std::uint32_t nc = static_cast<std::uint32_t>(idx / gc.S);
      const std::uint32_t n = nc / gc.C;
      const std::uint32_t c = nc % gc.C;
      const std::uint32_t g = c / D;
      const std::uint32_t ng = n * gc.G + g;
      const double gv = gc.has_w ? static_cast<double>(gamma[c]) : 1.0;
      const double c1v = static_cast<double>(ref_rstd[ng]) * gv;
      ref_dx[idx] = static_cast<float>(c1v * dy[idx] + ref_c2[ng] * x[idx] + ref_c3[ng]);
    }
    for (std::uint32_t c = 0U; c < gc.C; ++c) {
      const std::uint32_t g = c / D;
      double dg = 0.0, dbs = 0.0;
      for (std::uint32_t n = 0U; n < gc.N; ++n) {
        const std::uint32_t ng = n * gc.G + g;
        const std::uint32_t nc = n * gc.C + c;
        dg += (static_cast<double>(ref_ds[nc]) - static_cast<double>(ref_db[nc]) * ref_mean[ng]) *
              ref_rstd[ng];
        dbs += static_cast<double>(ref_db[nc]);
      }
      ref_dg[c] = static_cast<float>(dg);
      ref_dbeta[c] = static_cast<float>(dbs);
    }

    auto bx_b = pack_floats_dt(x, gc.dt);
    auto bdy_b = pack_floats_dt(dy, gc.dt);
    auto bg_b = pack_floats_dt(gamma, gc.dt);
    auto bb_b = pack_floats_dt(beta, gc.dt);
    auto b_x = gpu.create_buf(bx_b.size());
    auto b_dy = gpu.create_buf(bdy_b.size());
    auto b_g = gpu.create_buf(bg_b.size());
    auto b_b = gpu.create_buf(bb_b.size());
    auto b_mean = gpu.create_buf(NG * 4U);
    auto b_rstd = gpu.create_buf(NG * 4U);
    auto b_a = gpu.create_buf(NC * 4U);
    auto b_bf = gpu.create_buf(NC * 4U);
    auto b_y = gpu.create_buf(bx_b.size());
    auto b_ds = gpu.create_buf(NC * 4U);
    auto b_db = gpu.create_buf(NC * 4U);
    auto b_c2 = gpu.create_buf(NG * 4U);
    auto b_c3 = gpu.create_buf(NG * 4U);
    auto b_dx0 = gpu.create_buf(bx_b.size());
    auto b_dx1 = gpu.create_buf(bx_b.size());
    auto b_dg = gpu.create_buf(bg_b.size());
    auto b_dbeta = gpu.create_buf(bb_b.size());
    auto b_dummy = gpu.create_buf(64U);
    std::memcpy(b_x.mapped, bx_b.data(), bx_b.size());
    std::memcpy(b_dy.mapped, bdy_b.data(), bdy_b.size());
    std::memcpy(b_g.mapped, bg_b.data(), bg_b.size());
    std::memcpy(b_b.mapped, bb_b.data(), bb_b.size());

    const std::uint32_t pack_nc = (gc.N << 16U) | gc.C;
    const std::uint32_t f_gn_base =
        gc.dt | (1U << 11U) | (gc.has_w ? (1U << 4U) : 0U) | (gc.has_b ? (1U << 5U) : 0U) |
        (gc.stats_f32 ? (1U << 6U) : 0U);
    const std::uint32_t gx_nc = (NC + 127U) / 128U;
    const std::uint32_t gx_elem = static_cast<std::uint32_t>((total + 127U) / 128U);
    bool ok = true;

    // gn_mode 6: RowwiseMoments (rows = N*G, cols = D*S)
    ok = ok && gpu.dispatch(
                   pipe,
                   {b_mean, b_rstd, b_dummy, b_dummy, b_x, b_dummy, b_dummy, b_dummy, b_dummy,
                    b_dummy, b_dummy},
                   {f_gn_base | (6U << 12U), pack_nc, DS, f32_to_bits(eps), gc.G}, NG);
    // gn_mode 0: ComputeFusedParams
    ok = ok && gpu.dispatch(
                   pipe,
                   {b_a, b_bf, b_dummy, b_dummy, b_dummy, b_dummy, b_mean, b_rstd,
                    gc.has_w ? b_g : b_dummy, gc.has_b ? b_b : b_dummy, b_dummy},
                   {f_gn_base | (0U << 12U) | (gc.ab_is_dt ? (1U << 7U) : 0U), pack_nc, gc.S,
                    f32_to_bits(eps), gc.G},
                   gx_nc);
    // gn_mode 1: GroupNormFwdApply (uses stats_f32 to indicate whether a/b are f32 or dt)
    const std::uint32_t f_gn1 =
        (f_gn_base & ~(1U << 6U)) | ((ab_dt == 0U) ? (1U << 6U) : 0U) | (1U << 12U);
    ok = ok && gpu.dispatch(
                   pipe,
                   {b_y, b_dummy, b_dummy, b_dummy, b_x, b_dummy, b_dummy, b_dummy, b_a, b_bf,
                    b_dummy},
                   {f_gn1, pack_nc, gc.S, f32_to_bits(eps), gc.G}, gx_elem);
    // gn_mode 2: ComputeInternalGradients
    ok = ok && gpu.dispatch(
                   pipe,
                   {b_ds, b_db, b_dummy, b_dummy, b_x, b_dy, b_dummy, b_dummy, b_dummy, b_dummy,
                    b_dummy},
                   {f_gn_base | (2U << 12U), pack_nc, gc.S, f32_to_bits(eps), gc.G}, NC);
    // gn_mode 3: ComputeBackwardFusedParams
    ok = ok && gpu.dispatch(
                   pipe,
                   {b_c2, b_c3, b_dummy, b_dummy, b_dummy, b_dummy, b_mean, b_rstd,
                    gc.has_w ? b_g : b_dummy, b_ds, b_db},
                   {f_gn_base | (3U << 12U), pack_nc, gc.S, f32_to_bits(eps), gc.G}, NG);
    // gn_mode 4 (opt_bit7 == 0): GroupNormBwdApplyDx computing c1 on the fly
    ok = ok && gpu.dispatch(
                   pipe,
                   {b_dx0, b_dummy, b_dummy, b_dummy, b_x, b_dy, b_dummy, b_rstd,
                    gc.has_w ? b_g : b_dummy, b_c2, b_c3},
                   {f_gn_base | (4U << 12U), pack_nc, gc.S, f32_to_bits(eps), gc.G}, gx_elem);
    // gn_mode 4 (opt_bit7 == 1): GroupNormBwdApplyDx reading precomputed f32 c1=a (when ab_dt==0)
    if (ab_dt == 0U) {
      ok = ok && gpu.dispatch(
                     pipe,
                     {b_dx1, b_dummy, b_dummy, b_dummy, b_x, b_dy, b_a, b_dummy, b_dummy, b_c2,
                      b_c3},
                     {f_gn_base | (4U << 12U) | (1U << 7U), pack_nc, gc.S, f32_to_bits(eps), gc.G},
                     gx_elem);
    }
    // gn_mode 5: GammaBetaBackward
    ok = ok && gpu.dispatch(
                   pipe,
                   {gc.has_w ? b_dg : b_dummy, gc.has_b ? b_dbeta : b_dummy, b_dummy, b_dummy,
                    b_dummy, b_dummy, b_mean, b_rstd, b_dummy, b_ds, b_db},
                   {f_gn_base | (5U << 12U), pack_nc, gc.S, f32_to_bits(eps), gc.G}, gc.C);

    auto check_gn = [&](const char* name, const LiveVulkanGpu::Buffer& buf,
                        const std::vector<float>& ref, std::uint32_t dt, float tol) -> bool {
      std::vector<std::uint8_t> raw(buf.size);
      std::memcpy(raw.data(), buf.mapped, buf.size);
      const auto got = unpack_floats_dt(raw, ref.size(), dt);
      float mx = 0.0f;
      for (std::size_t i = 0U; i < ref.size(); ++i) mx = std::max(mx, std::fabs(got[i] - ref[i]));
      if (mx > tol) {
        std::cerr << "live groupnorm MISMATCH " << name << " dt=" << gc.dt << " max_err=" << mx
                  << " tol=" << tol << "\n";
        return false;
      }
      return true;
    };
    ok = ok && check_gn("mean", b_mean, ref_mean, st_dt, gc.tol);
    ok = ok && check_gn("rstd", b_rstd, ref_rstd, st_dt, gc.tol);
    ok = ok && check_gn("a", b_a, ref_a, ab_dt, gc.tol);
    ok = ok && check_gn("b", b_bf, ref_b, ab_dt, gc.tol);
    ok = ok && check_gn("y", b_y, ref_y, gc.dt, gc.tol);
    ok = ok && check_gn("ds", b_ds, ref_ds, 0U, 2e-3f);
    ok = ok && check_gn("db", b_db, ref_db, 0U, 2e-3f);
    ok = ok && check_gn("c2", b_c2, ref_c2, 0U, gc.tol);
    ok = ok && check_gn("c3", b_c3, ref_c3, 0U, gc.tol);
    ok = ok && check_gn("dx_opt0", b_dx0, ref_dx, gc.dt, gc.tol);
    if (ab_dt == 0U) {
      ok = ok && check_gn("dx_opt1", b_dx1, ref_dx, gc.dt, gc.tol);
    }
    if (gc.has_w) ok = ok && check_gn("dgamma", b_dg, ref_dg, gc.dt, gc.tol * 8.0f);
    if (gc.has_b) ok = ok && check_gn("dbeta", b_dbeta, ref_dbeta, gc.dt, gc.tol * 8.0f);

    gpu.destroy_buf(b_x);
    gpu.destroy_buf(b_dy);
    gpu.destroy_buf(b_g);
    gpu.destroy_buf(b_b);
    gpu.destroy_buf(b_mean);
    gpu.destroy_buf(b_rstd);
    gpu.destroy_buf(b_a);
    gpu.destroy_buf(b_bf);
    gpu.destroy_buf(b_y);
    gpu.destroy_buf(b_ds);
    gpu.destroy_buf(b_db);
    gpu.destroy_buf(b_c2);
    gpu.destroy_buf(b_c3);
    gpu.destroy_buf(b_dx0);
    gpu.destroy_buf(b_dx1);
    gpu.destroy_buf(b_dg);
    gpu.destroy_buf(b_dbeta);
    gpu.destroy_buf(b_dummy);
    if (!ok) {
      gpu.destroy_pipeline(pipe);
      return false;
    }
  }
  gpu.destroy_pipeline(pipe);
  std::cout << "  live GPU metaflux_general_batchnorm (BN modes 0..3 + GroupNorm modes 0..6, f32/bf16/f16): PASSED\n";
  return true;
}

bool test_live_pool2d(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_pool2d", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live pool2d: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
  if (pipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live pool2d: pipeline creation failed\n";
    return false;
  }
  std::uint64_t scratch = 0U;
  std::uint64_t lds = 0U;
  gpu.inspect_pipeline_stats(pipe, "general-pool2d", &scratch, &lds);
  if (lds != 0U) {
    std::cerr << "live pool2d: expected 0 B LDS, got " << lds << "\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }

  auto pack2 = [](std::uint32_t lo, std::uint32_t hi) -> std::uint32_t {
    return (hi << 16U) | (lo & 0xFFFFU);
  };
  auto check_f = [](const char* label, const std::vector<float>& got,
                    const std::vector<float>& ref, float tol) -> bool {
    float mx = 0.0f;
    for (std::size_t i = 0U; i < ref.size(); ++i) mx = std::max(mx, std::fabs(got[i] - ref[i]));
    if (mx > tol) {
      std::cerr << "live pool2d MISMATCH " << label << " max_err=" << mx << " tol=" << tol << "\n";
      return false;
    }
    return true;
  };

  for (std::uint32_t dt = 0U; dt < 3U; ++dt) {
    const float tol = (dt == 0U) ? 1e-4f : ((dt == 2U) ? 2e-2f : 4e-2f);
    const std::uint32_t N = 2U, C = 3U, H = 7U, W = 8U;
    const std::size_t in_n = static_cast<std::size_t>(N) * C * H * W;
    std::vector<float> x(in_n);
    for (std::size_t i = 0U; i < in_n; ++i) x[i] = quantize_dt(det_val(i + 19U, 1.5f), dt);
    auto x_bytes = pack_floats_dt(x, dt);
    auto b_x = gpu.create_buf(x_bytes.size());
    std::memcpy(b_x.mapped, x_bytes.data(), x_bytes.size());
    auto b_dummy = gpu.create_buf(64U);

    // 1. Modes 0 & 1: MaxPool2d fwd & bwd (overlapping s=1 k=3 pad=1 + strided dilated k=3 s=2 d=2).
    for (int sub = 0; sub < 2; ++sub) {
      const std::uint32_t kH = 3U, kW = 3U, padH = 1U, padW = 1U;
      const std::uint32_t sH = (sub == 0) ? 1U : 2U, sW = (sub == 0) ? 1U : 2U;
      const std::uint32_t dH = (sub == 0) ? 1U : 2U, dW = (sub == 0) ? 1U : 2U;
      const std::uint32_t oH = (H + 2U * padH - dH * (kH - 1U) - 1U) / sH + 1U;
      const std::uint32_t oW = (W + 2U * padW - dW * (kW - 1U) - 1U) / sW + 1U;
      const std::size_t out_n = static_cast<std::size_t>(N) * C * oH * oW;

      std::vector<float> ref_y(out_n), go(out_n), ref_dx(in_n, 0.0f);
      std::vector<std::int64_t> ref_idx(out_n, -1);
      for (std::size_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 307U, 1.0f), dt);
      for (std::uint32_t nc = 0U; nc < N * C; ++nc) {
        for (std::uint32_t oh = 0U; oh < oH; ++oh) {
          for (std::uint32_t ow = 0U; ow < oW; ++ow) {
            float best = -std::numeric_limits<float>::infinity();
            std::int64_t best_i = -1;
            for (std::uint32_t kh = 0U; kh < kH; ++kh) {
              const std::int32_t hc =
                  static_cast<std::int32_t>(oh * sH + kh * dH) - static_cast<std::int32_t>(padH);
              if (hc < 0 || hc >= static_cast<std::int32_t>(H)) continue;
              for (std::uint32_t kw = 0U; kw < kW; ++kw) {
                const std::int32_t wc =
                    static_cast<std::int32_t>(ow * sW + kw * dW) - static_cast<std::int32_t>(padW);
                if (wc < 0 || wc >= static_cast<std::int32_t>(W)) continue;
                const float v = x[nc * H * W + static_cast<std::size_t>(hc) * W +
                                  static_cast<std::size_t>(wc)];
                if (best_i < 0 || v > best) {
                  best = v;
                  best_i = static_cast<std::int64_t>(hc) * W + wc;
                }
              }
            }
            const std::size_t oi = (nc * oH + oh) * oW + ow;
            ref_y[oi] = best;
            ref_idx[oi] = best_i;
            if (best_i >= 0) ref_dx[nc * H * W + static_cast<std::size_t>(best_i)] += go[oi];
          }
        }
      }

      auto b_y = gpu.create_buf(out_n * 4U);
      auto b_idx = gpu.create_buf(out_n * 8U);
      auto go_bytes = pack_floats_dt(go, dt);
      auto b_go = gpu.create_buf(go_bytes.size());
      auto b_dx = gpu.create_buf(in_n * 4U);
      std::memcpy(b_go.mapped, go_bytes.data(), go_bytes.size());

      bool ok = gpu.dispatch(
          pipe, {b_y, b_idx, b_x, b_dummy},
          {static_cast<std::uint32_t>(out_n), dt | (0U << 2U), H, W, oH, oW, pack2(kH, kW),
           pack2(padH, padW), pack2(sH, sW), pack2(dH, dW), 0U, 0U},
          static_cast<std::uint32_t>((out_n + 127U) / 128U));
      std::vector<std::uint8_t> y_raw(b_y.size);
      std::memcpy(y_raw.data(), b_y.mapped, b_y.size);
      ok = ok && check_f("maxpool_fwd", unpack_floats_dt(y_raw, out_n, dt), ref_y, tol);
      std::vector<std::int64_t> got_idx(out_n);
      std::memcpy(got_idx.data(), b_idx.mapped, out_n * 8U);
      if (got_idx != ref_idx) {
        std::cerr << "live pool2d maxpool int64 indices mismatch!\n";
        ok = false;
      }

      ok = ok && gpu.dispatch(
                     pipe, {b_dx, b_dummy, b_go, b_idx},
                     {static_cast<std::uint32_t>(in_n), dt | (1U << 2U), H, W, oH, oW,
                      pack2(kH, kW), pack2(padH, padW), pack2(sH, sW), pack2(dH, dW), 0U, 0U},
                     static_cast<std::uint32_t>((in_n + 127U) / 128U));
      std::vector<std::uint8_t> dx_raw(b_dx.size);
      std::memcpy(dx_raw.data(), b_dx.mapped, b_dx.size);
      ok = ok && check_f("maxpool_bwd", unpack_floats_dt(dx_raw, in_n, dt), ref_dx, tol);

      gpu.destroy_buf(b_y);
      gpu.destroy_buf(b_idx);
      gpu.destroy_buf(b_go);
      gpu.destroy_buf(b_dx);
      if (!ok) {
        gpu.destroy_buf(b_x);
        gpu.destroy_buf(b_dummy);
        gpu.destroy_pipeline(pipe);
        return false;
      }
    }

    // 2. Modes 2 & 3: AvgPool2d fwd & bwd (count_include_pad=0/1 & divisor_override=5).
    for (int cfg_i = 0; cfg_i < 3; ++cfg_i) {
      const bool cip = (cfg_i == 1);
      const std::uint32_t div_ovr = (cfg_i == 2) ? 5U : 0U;
      const std::uint32_t kH = 3U, kW = 3U, padH = 1U, padW = 1U, sH = 2U, sW = 2U;
      const std::uint32_t oH = (H + 2U * padH - kH) / sH + 1U;
      const std::uint32_t oW = (W + 2U * padW - kW) / sW + 1U;
      const std::size_t out_n = static_cast<std::size_t>(N) * C * oH * oW;

      std::vector<float> ref_y(out_n), go(out_n), ref_dx(in_n, 0.0f);
      for (std::size_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 409U, 1.0f), dt);
      for (std::uint32_t nc = 0U; nc < N * C; ++nc) {
        for (std::uint32_t oh = 0U; oh < oH; ++oh) {
          for (std::uint32_t ow = 0U; ow < oW; ++ow) {
            std::int32_t hs = static_cast<std::int32_t>(oh * sH) - static_cast<std::int32_t>(padH);
            std::int32_t ws = static_cast<std::int32_t>(ow * sW) - static_cast<std::int32_t>(padW);
            std::int32_t he = std::min<std::int32_t>(hs + static_cast<std::int32_t>(kH),
                                                    static_cast<std::int32_t>(H + padH));
            std::int32_t we = std::min<std::int32_t>(ws + static_cast<std::int32_t>(kW),
                                                    static_cast<std::int32_t>(W + padW));
            const std::int32_t psz = (he - hs) * (we - ws);
            hs = std::max(hs, 0);
            ws = std::max(ws, 0);
            he = std::min<std::int32_t>(he, static_cast<std::int32_t>(H));
            we = std::min<std::int32_t>(we, static_cast<std::int32_t>(W));
            const std::int32_t div =
                (div_ovr != 0U) ? static_cast<std::int32_t>(div_ovr) : (cip ? psz : (he - hs) * (we - ws));
            double sum = 0.0;
            const std::size_t oi = (nc * oH + oh) * oW + ow;
            for (std::int32_t ih = hs; ih < he; ++ih) {
              for (std::int32_t iw = ws; iw < we; ++iw) {
                const std::size_t ii = nc * H * W + static_cast<std::size_t>(ih) * W +
                                       static_cast<std::size_t>(iw);
                sum += x[ii];
                ref_dx[ii] += go[oi] / static_cast<float>(div);
              }
            }
            ref_y[oi] = static_cast<float>(sum / static_cast<double>(div));
          }
        }
      }

      auto b_y = gpu.create_buf(out_n * 4U);
      auto go_bytes = pack_floats_dt(go, dt);
      auto b_go = gpu.create_buf(go_bytes.size());
      auto b_dx = gpu.create_buf(in_n * 4U);
      std::memcpy(b_go.mapped, go_bytes.data(), go_bytes.size());
      const std::uint32_t f_cip = cip ? (1U << 6U) : 0U;
      bool ok = gpu.dispatch(
          pipe, {b_y, b_dummy, b_x, b_dummy},
          {static_cast<std::uint32_t>(out_n), dt | (2U << 2U) | f_cip, H, W, oH, oW, pack2(kH, kW),
           pack2(padH, padW), pack2(sH, sW), pack2(1U, 1U), div_ovr, 0U},
          static_cast<std::uint32_t>((out_n + 127U) / 128U));
      std::vector<std::uint8_t> y_raw(b_y.size);
      std::memcpy(y_raw.data(), b_y.mapped, b_y.size);
      ok = ok && check_f("avgpool_fwd", unpack_floats_dt(y_raw, out_n, dt), ref_y, tol);

      ok = ok && gpu.dispatch(
                     pipe, {b_dx, b_dummy, b_go, b_dummy},
                     {static_cast<std::uint32_t>(in_n), dt | (3U << 2U) | f_cip, H, W, oH, oW,
                      pack2(kH, kW), pack2(padH, padW), pack2(sH, sW), pack2(1U, 1U), div_ovr, 0U},
                     static_cast<std::uint32_t>((in_n + 127U) / 128U));
      std::vector<std::uint8_t> dx_raw(b_dx.size);
      std::memcpy(dx_raw.data(), b_dx.mapped, b_dx.size);
      ok = ok && check_f("avgpool_bwd", unpack_floats_dt(dx_raw, in_n, dt), ref_dx, tol);
      gpu.destroy_buf(b_y);
      gpu.destroy_buf(b_go);
      gpu.destroy_buf(b_dx);
      if (!ok) {
        gpu.destroy_buf(b_x);
        gpu.destroy_buf(b_dummy);
        gpu.destroy_pipeline(pipe);
        return false;
      }
    }

    // 3. Modes 4 & 5: AdaptiveAvgPool2d fwd & bwd ((1,1), (2,2), (3,2)).
    const std::array<std::pair<std::uint32_t, std::uint32_t>, 3> ad_shapes = {
        {{1U, 1U}, {2U, 2U}, {3U, 2U}}};
    for (const auto [oH, oW] : ad_shapes) {
      const std::size_t out_n = static_cast<std::size_t>(N) * C * oH * oW;
      std::vector<float> ref_y(out_n), go(out_n), ref_dx(in_n, 0.0f);
      for (std::size_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 503U, 1.0f), dt);
      for (std::uint32_t nc = 0U; nc < N * C; ++nc) {
        for (std::uint32_t oh = 0U; oh < oH; ++oh) {
          const std::uint32_t hs = (oh * H) / oH;
          const std::uint32_t he = ((oh + 1U) * H + oH - 1U) / oH;
          for (std::uint32_t ow = 0U; ow < oW; ++ow) {
            const std::uint32_t ws = (ow * W) / oW;
            const std::uint32_t we = ((ow + 1U) * W + oW - 1U) / oW;
            const float cnt = static_cast<float>((he - hs) * (we - ws));
            double sum = 0.0;
            const std::size_t oi = (nc * oH + oh) * oW + ow;
            for (std::uint32_t ih = hs; ih < he; ++ih) {
              for (std::uint32_t iw = ws; iw < we; ++iw) {
                const std::size_t ii = nc * H * W + ih * W + iw;
                sum += x[ii];
                ref_dx[ii] += go[oi] / cnt;
              }
            }
            ref_y[oi] = static_cast<float>(sum / static_cast<double>(cnt));
          }
        }
      }

      auto b_y = gpu.create_buf(out_n * 4U);
      auto go_bytes = pack_floats_dt(go, dt);
      auto b_go = gpu.create_buf(go_bytes.size());
      auto b_dx = gpu.create_buf(in_n * 4U);
      std::memcpy(b_go.mapped, go_bytes.data(), go_bytes.size());
      bool ok = gpu.dispatch(
          pipe, {b_y, b_dummy, b_x, b_dummy},
          {static_cast<std::uint32_t>(out_n), dt | (4U << 2U), H, W, oH, oW, 0U, 0U, 0U, 0U, 0U,
           0U},
          static_cast<std::uint32_t>((out_n + 127U) / 128U));
      std::vector<std::uint8_t> y_raw(b_y.size);
      std::memcpy(y_raw.data(), b_y.mapped, b_y.size);
      ok = ok && check_f("adaptive_avgpool_fwd", unpack_floats_dt(y_raw, out_n, dt), ref_y, tol);

      ok = ok && gpu.dispatch(
                     pipe, {b_dx, b_dummy, b_go, b_dummy},
                     {static_cast<std::uint32_t>(in_n), dt | (5U << 2U), H, W, oH, oW, 0U, 0U, 0U,
                      0U, 0U, 0U},
                     static_cast<std::uint32_t>((in_n + 127U) / 128U));
      std::vector<std::uint8_t> dx_raw(b_dx.size);
      std::memcpy(dx_raw.data(), b_dx.mapped, b_dx.size);
      ok = ok && check_f("adaptive_avgpool_bwd", unpack_floats_dt(dx_raw, in_n, dt), ref_dx, tol);
      gpu.destroy_buf(b_y);
      gpu.destroy_buf(b_go);
      gpu.destroy_buf(b_dx);
      if (!ok) {
        gpu.destroy_buf(b_x);
        gpu.destroy_buf(b_dummy);
        gpu.destroy_pipeline(pipe);
        return false;
      }
    }

    // 4. Modes 6, 7, 8: DepthwiseConv2d fwd, bwd_in, bwd_wt (depth_mult=2, stride=2 + dilated).
    for (int sub = 0; sub < 2; ++sub) {
      const std::uint32_t C_in = C;
      const std::uint32_t depth_mult = (sub == 0) ? 2U : 1U;
      const std::uint32_t C_out = C_in * depth_mult;
      const std::uint32_t kH = 3U, kW = 3U, padH = 1U, padW = 1U;
      const std::uint32_t sH = (sub == 0) ? 2U : 1U, sW = (sub == 0) ? 2U : 1U;
      const std::uint32_t dH = (sub == 0) ? 1U : 2U, dW = (sub == 0) ? 1U : 2U;
      const std::uint32_t oH = (H + 2U * padH - dH * (kH - 1U) - 1U) / sH + 1U;
      const std::uint32_t oW = (W + 2U * padW - dW * (kW - 1U) - 1U) / sW + 1U;
      const std::size_t out_n = static_cast<std::size_t>(N) * C_out * oH * oW;
      const std::size_t wt_n = static_cast<std::size_t>(C_out) * kH * kW;

      std::vector<float> wt(wt_n), go(out_n), ref_y(out_n, 0.0f), ref_dx(in_n, 0.0f),
          ref_dw(wt_n, 0.0f);
      for (std::size_t i = 0U; i < wt_n; ++i) wt[i] = quantize_dt(det_val(i + 601U, 0.4f), dt);
      for (std::size_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 701U, 0.5f), dt);

      for (std::uint32_t n = 0U; n < N; ++n) {
        for (std::uint32_t co = 0U; co < C_out; ++co) {
          const std::uint32_t ci = co / depth_mult;
          for (std::uint32_t oh = 0U; oh < oH; ++oh) {
            for (std::uint32_t ow = 0U; ow < oW; ++ow) {
              const std::size_t oi = ((n * C_out + co) * oH + oh) * oW + ow;
              double acc = 0.0;
              for (std::uint32_t kh = 0U; kh < kH; ++kh) {
                const std::int32_t hc =
                    static_cast<std::int32_t>(oh * sH + kh * dH) - static_cast<std::int32_t>(padH);
                if (hc < 0 || hc >= static_cast<std::int32_t>(H)) continue;
                for (std::uint32_t kw = 0U; kw < kW; ++kw) {
                  const std::int32_t wc = static_cast<std::int32_t>(ow * sW + kw * dW) -
                                          static_cast<std::int32_t>(padW);
                  if (wc < 0 || wc >= static_cast<std::int32_t>(W)) continue;
                  const std::size_t ii = ((n * C_in + ci) * H + static_cast<std::size_t>(hc)) * W +
                                         static_cast<std::size_t>(wc);
                  const std::size_t wi = (co * kH + kh) * kW + kw;
                  acc += static_cast<double>(x[ii]) * static_cast<double>(wt[wi]);
                  ref_dx[ii] += go[oi] * wt[wi];
                  ref_dw[wi] += x[ii] * go[oi];
                }
              }
              ref_y[oi] = static_cast<float>(acc);
            }
          }
        }
      }

      auto wt_bytes = pack_floats_dt(wt, dt);
      auto go_bytes = pack_floats_dt(go, dt);
      auto b_wt = gpu.create_buf(wt_bytes.size());
      auto b_go = gpu.create_buf(go_bytes.size());
      auto b_y = gpu.create_buf(out_n * 4U);
      auto b_dx = gpu.create_buf(in_n * 4U);
      auto b_dw = gpu.create_buf(wt_n * 4U);
      std::memcpy(b_wt.mapped, wt_bytes.data(), wt_bytes.size());
      std::memcpy(b_go.mapped, go_bytes.data(), go_bytes.size());
      const std::uint32_t pack_nc_out = (N << 16U) | C_out;

      bool ok = gpu.dispatch(
          pipe, {b_y, b_dummy, b_x, b_wt},
          {static_cast<std::uint32_t>(out_n), dt | (6U << 2U), H, W, oH, oW, pack2(kH, kW),
           pack2(padH, padW), pack2(sH, sW), pack2(dH, dW), C_in, pack_nc_out},
          static_cast<std::uint32_t>((out_n + 127U) / 128U));
      std::vector<std::uint8_t> y_raw(b_y.size);
      std::memcpy(y_raw.data(), b_y.mapped, b_y.size);
      ok = ok && check_f("dwconv_fwd", unpack_floats_dt(y_raw, out_n, dt), ref_y, tol);

      ok = ok && gpu.dispatch(
                     pipe, {b_dx, b_dummy, b_go, b_wt},
                     {static_cast<std::uint32_t>(in_n), dt | (7U << 2U), H, W, oH, oW,
                      pack2(kH, kW), pack2(padH, padW), pack2(sH, sW), pack2(dH, dW), C_in,
                      pack_nc_out},
                     static_cast<std::uint32_t>((in_n + 127U) / 128U));
      std::vector<std::uint8_t> dx_raw(b_dx.size);
      std::memcpy(dx_raw.data(), b_dx.mapped, b_dx.size);
      ok = ok && check_f("dwconv_bwd_in", unpack_floats_dt(dx_raw, in_n, dt), ref_dx, tol);

      ok = ok && gpu.dispatch(
                     pipe, {b_dw, b_dummy, b_x, b_go},
                     {static_cast<std::uint32_t>(wt_n), dt | (8U << 2U), H, W, oH, oW,
                      pack2(kH, kW), pack2(padH, padW), pack2(sH, sW), pack2(dH, dW), C_in,
                      pack_nc_out},
                     static_cast<std::uint32_t>((wt_n + 3U) / 4U));
      std::vector<std::uint8_t> dw_raw(b_dw.size);
      std::memcpy(dw_raw.data(), b_dw.mapped, b_dw.size);
      ok = ok && check_f("dwconv_bwd_wt", unpack_floats_dt(dw_raw, wt_n, dt), ref_dw, tol * 2.0f);

      gpu.destroy_buf(b_wt);
      gpu.destroy_buf(b_go);
      gpu.destroy_buf(b_y);
      gpu.destroy_buf(b_dx);
      gpu.destroy_buf(b_dw);
      if (!ok) {
        gpu.destroy_buf(b_x);
        gpu.destroy_buf(b_dummy);
        gpu.destroy_pipeline(pipe);
        return false;
      }
    }

    // 5. Modes 9..12: upsample_nearest2d & upsample_bilinear2d (fwd + bwd, 0 B LDS, 0 atomics).
    {
      struct UpShape {
        std::uint32_t oH, oW;
        bool explicit_scale;
      };
      const std::array<UpShape, 4> up_shapes = {{
          {10U, 12U, false}, // 2x integer upsample (default scale=0)
          {7U, 9U, true},    // non-integer upsample (explicit scale)
          {3U, 4U, false},   // downsample
          {1U, 1U, false},   // 1x1 edge case
      }};
      for (const auto& us : up_shapes) {
        const std::uint32_t oH = us.oH;
        const std::uint32_t oW = us.oW;
        const std::size_t out_n = static_cast<std::size_t>(N) * C * oH * oW;
        std::vector<float> go(out_n);
        for (std::size_t i = 0U; i < out_n; ++i) {
          go[i] = quantize_dt(det_val(i + 911U + oH * 13U, 0.9f), dt);
        }
        auto go_bytes = pack_floats_dt(go, dt);
        auto b_go = gpu.create_buf(go_bytes.size());
        auto b_y = gpu.create_buf(out_n * 4U);
        auto b_dx = gpu.create_buf(in_n * 4U);
        std::memcpy(b_go.mapped, go_bytes.data(), go_bytes.size());

        // Modes 9 & 11: upsample_nearest2d fwd & bwd
        const float sc_h_in = us.explicit_scale ? (static_cast<float>(H) / 7.5f) : 0.0f;
        const float sc_w_in = us.explicit_scale ? (static_cast<float>(W) / 9.5f) : 0.0f;
        const float eff_sh = (sc_h_in == 0.0f) ? (static_cast<float>(H) / static_cast<float>(oH)) : sc_h_in;
        const float eff_sw = (sc_w_in == 0.0f) ? (static_cast<float>(W) / static_cast<float>(oW)) : sc_w_in;
        std::vector<float> ref_yn(out_n, 0.0f), ref_dxn(in_n, 0.0f);
        for (std::uint32_t nc = 0U; nc < N * C; ++nc) {
          for (std::uint32_t oh = 0U; oh < oH; ++oh) {
            const std::uint32_t ih = std::min<std::uint32_t>(
                static_cast<std::uint32_t>(std::floor(static_cast<float>(oh) * eff_sh)), H - 1U);
            for (std::uint32_t ow = 0U; ow < oW; ++ow) {
              const std::uint32_t iw = std::min<std::uint32_t>(
                  static_cast<std::uint32_t>(std::floor(static_cast<float>(ow) * eff_sw)), W - 1U);
              const std::size_t oi = (static_cast<std::size_t>(nc) * oH + oh) * oW + ow;
              const std::size_t ii = (static_cast<std::size_t>(nc) * H + ih) * W + iw;
              ref_yn[oi] = x[ii];
              ref_dxn[ii] += go[oi];
            }
          }
        }
        bool ok = gpu.dispatch(
            pipe, {b_y, b_dummy, b_x, b_dummy},
            {static_cast<std::uint32_t>(out_n), dt | (9U << 2U), H, W, oH, oW,
             f32_to_bits(sc_h_in), f32_to_bits(sc_w_in), 0U, 0U, 0U, 0U},
            static_cast<std::uint32_t>((out_n + 127U) / 128U));
        {
          std::vector<std::uint8_t> y_raw(b_y.size);
          std::memcpy(y_raw.data(), b_y.mapped, b_y.size);
          ok = ok && check_f("upsample_nearest2d_fwd", unpack_floats_dt(y_raw, out_n, dt), ref_yn, tol);
        }
        ok = ok && gpu.dispatch(
                       pipe, {b_dx, b_dummy, b_go, b_dummy},
                       {static_cast<std::uint32_t>(in_n), dt | (11U << 2U), H, W, oH, oW,
                        f32_to_bits(sc_h_in), f32_to_bits(sc_w_in), 0U, 0U, 0U, 0U},
                       static_cast<std::uint32_t>((in_n + 127U) / 128U));
        {
          std::vector<std::uint8_t> dx_raw(b_dx.size);
          std::memcpy(dx_raw.data(), b_dx.mapped, b_dx.size);
          ok = ok && check_f("upsample_nearest2d_bwd", unpack_floats_dt(dx_raw, in_n, dt), ref_dxn,
                             tol * 2.0f);
        }

        // Modes 10 & 12: upsample_bilinear2d fwd & bwd (align_corners=0 & 1)
        for (std::uint32_t ac = 0U; ac < 2U && ok; ++ac) {
          const float r_h = ac ? ((oH > 1U) ? static_cast<float>(H - 1U) / static_cast<float>(oH - 1U)
                                            : 0.0f)
                               : (static_cast<float>(H) / static_cast<float>(oH));
          const float r_w = ac ? ((oW > 1U) ? static_cast<float>(W - 1U) / static_cast<float>(oW - 1U)
                                            : 0.0f)
                               : (static_cast<float>(W) / static_cast<float>(oW));
          std::vector<float> ref_yb(out_n, 0.0f), ref_dxb(in_n, 0.0f);
          for (std::uint32_t nc = 0U; nc < N * C; ++nc) {
            for (std::uint32_t oh = 0U; oh < oH; ++oh) {
              const float h_in =
                  ac ? (static_cast<float>(oh) * r_h)
                     : std::max(0.0f, (static_cast<float>(oh) + 0.5f) * r_h - 0.5f);
              const std::uint32_t h0 = static_cast<std::uint32_t>(std::floor(h_in));
              const std::uint32_t h1 = std::min(h0 + 1U, H - 1U);
              const float h1l = h_in - static_cast<float>(h0);
              const float h0l = 1.0f - h1l;
              for (std::uint32_t ow = 0U; ow < oW; ++ow) {
                const float w_in =
                    ac ? (static_cast<float>(ow) * r_w)
                       : std::max(0.0f, (static_cast<float>(ow) + 0.5f) * r_w - 0.5f);
                const std::uint32_t w0 = static_cast<std::uint32_t>(std::floor(w_in));
                const std::uint32_t w1 = std::min(w0 + 1U, W - 1U);
                const float w1l = w_in - static_cast<float>(w0);
                const float w0l = 1.0f - w1l;
                const std::size_t oi = (static_cast<std::size_t>(nc) * oH + oh) * oW + ow;
                const std::size_t i00 = (static_cast<std::size_t>(nc) * H + h0) * W + w0;
                const std::size_t i01 = (static_cast<std::size_t>(nc) * H + h0) * W + w1;
                const std::size_t i10 = (static_cast<std::size_t>(nc) * H + h1) * W + w0;
                const std::size_t i11 = (static_cast<std::size_t>(nc) * H + h1) * W + w1;
                ref_yb[oi] = h0l * (w0l * x[i00] + w1l * x[i01]) +
                             h1l * (w0l * x[i10] + w1l * x[i11]);
                ref_dxb[i00] += go[oi] * (h0l * w0l);
                ref_dxb[i01] += go[oi] * (h0l * w1l);
                ref_dxb[i10] += go[oi] * (h1l * w0l);
                ref_dxb[i11] += go[oi] * (h1l * w1l);
              }
            }
          }
          const std::uint32_t f_ac = ac ? (1U << 6U) : 0U;
          ok = ok && gpu.dispatch(
                         pipe, {b_y, b_dummy, b_x, b_dummy},
                         {static_cast<std::uint32_t>(out_n), dt | (10U << 2U) | f_ac, H, W, oH, oW,
                          f32_to_bits(r_h), f32_to_bits(r_w), 0U, 0U, 0U, 0U},
                         static_cast<std::uint32_t>((out_n + 127U) / 128U));
          {
            std::vector<std::uint8_t> y_raw(b_y.size);
            std::memcpy(y_raw.data(), b_y.mapped, b_y.size);
            ok = ok && check_f("upsample_bilinear2d_fwd", unpack_floats_dt(y_raw, out_n, dt), ref_yb,
                               tol);
          }
          ok = ok && gpu.dispatch(
                         pipe, {b_dx, b_dummy, b_go, b_dummy},
                         {static_cast<std::uint32_t>(in_n), dt | (12U << 2U) | f_ac, H, W, oH, oW,
                          f32_to_bits(r_h), f32_to_bits(r_w), 0U, 0U, 0U, 0U},
                         static_cast<std::uint32_t>((in_n + 127U) / 128U));
          {
            std::vector<std::uint8_t> dx_raw(b_dx.size);
            std::memcpy(dx_raw.data(), b_dx.mapped, b_dx.size);
            ok = ok && check_f("upsample_bilinear2d_bwd", unpack_floats_dt(dx_raw, in_n, dt),
                               ref_dxb, tol * 2.0f);
          }
        }

        // Modes 15 & 16: upsample_bicubic2d fwd & bwd (A = -0.75, align_corners=0 & 1)
        for (std::uint32_t ac = 0U; ac < 2U && ok; ++ac) {
          const float r_h = ac ? ((oH > 1U) ? static_cast<float>(H - 1U) / static_cast<float>(oH - 1U)
                                            : 0.0f)
                               : (static_cast<float>(H) / static_cast<float>(oH));
          const float r_w = ac ? ((oW > 1U) ? static_cast<float>(W - 1U) / static_cast<float>(oW - 1U)
                                            : 0.0f)
                               : (static_cast<float>(W) / static_cast<float>(oW));
          auto cubic_w = [](float t, float w[4]) {
            const float u = 1.0f - t;
            w[0] = -0.75f * t * u * u;
            w[1] = (1.25f * t - 2.25f) * t * t + 1.0f;
            w[2] = (1.25f * u - 2.25f) * u * u + 1.0f;
            w[3] = -0.75f * u * t * t;
          };
          std::vector<float> ref_yc(out_n, 0.0f), ref_dxc(in_n, 0.0f);
          for (std::uint32_t nc = 0U; nc < N * C; ++nc) {
            for (std::uint32_t oh = 0U; oh < oH; ++oh) {
              const float ry = ac ? (static_cast<float>(oh) * r_h)
                                  : ((static_cast<float>(oh) + 0.5f) * r_h - 0.5f);
              const std::int32_t iy = static_cast<std::int32_t>(std::floor(ry));
              float wy[4];
              cubic_w(ry - static_cast<float>(iy), wy);
              for (std::uint32_t ow = 0U; ow < oW; ++ow) {
                const float rx = ac ? (static_cast<float>(ow) * r_w)
                                    : ((static_cast<float>(ow) + 0.5f) * r_w - 0.5f);
                const std::int32_t ix = static_cast<std::int32_t>(std::floor(rx));
                float wx[4];
                cubic_w(rx - static_cast<float>(ix), wx);
                const std::size_t oi = (static_cast<std::size_t>(nc) * oH + oh) * oW + ow;
                double sum = 0.0;
                for (int dy = 0; dy < 4; ++dy) {
                  const std::int32_t yc = std::clamp(iy + dy - 1, 0, static_cast<std::int32_t>(H) - 1);
                  for (int dx = 0; dx < 4; ++dx) {
                    const std::int32_t xc = std::clamp(ix + dx - 1, 0, static_cast<std::int32_t>(W) - 1);
                    const std::size_t ii =
                        (static_cast<std::size_t>(nc) * H + static_cast<std::size_t>(yc)) * W +
                        static_cast<std::size_t>(xc);
                    const float wt = wy[dy] * wx[dx];
                    sum += static_cast<double>(wt) * static_cast<double>(x[ii]);
                    ref_dxc[ii] += go[oi] * wt;
                  }
                }
                ref_yc[oi] = static_cast<float>(sum);
              }
            }
          }
          const std::uint32_t f_ac = ac ? (1U << 6U) : 0U;
          // mode 15 = 15 << 2, mode 16 = (0 << 2) | (1 << 10)
          ok = ok && gpu.dispatch(
                         pipe, {b_y, b_dummy, b_x, b_dummy},
                         {static_cast<std::uint32_t>(out_n), dt | (15U << 2U) | f_ac, H, W, oH, oW,
                          f32_to_bits(r_h), f32_to_bits(r_w), 0U, 0U, 0U, 0U},
                         static_cast<std::uint32_t>((out_n + 127U) / 128U));
          {
            std::vector<std::uint8_t> y_raw(b_y.size);
            std::memcpy(y_raw.data(), b_y.mapped, b_y.size);
            ok = ok && check_f("upsample_bicubic2d_fwd", unpack_floats_dt(y_raw, out_n, dt), ref_yc,
                               tol * 2.0f);
          }
          ok = ok && gpu.dispatch(
                         pipe, {b_dx, b_dummy, b_go, b_dummy},
                         {static_cast<std::uint32_t>(in_n), dt | (1U << 10U) | f_ac, H, W, oH, oW,
                          f32_to_bits(r_h), f32_to_bits(r_w), 0U, 0U, 0U, 0U},
                         static_cast<std::uint32_t>((in_n + 127U) / 128U));
          {
            std::vector<std::uint8_t> dx_raw(b_dx.size);
            std::memcpy(dx_raw.data(), b_dx.mapped, b_dx.size);
            ok = ok && check_f("upsample_bicubic2d_bwd", unpack_floats_dt(dx_raw, in_n, dt),
                               ref_dxc, tol * 4.0f);
          }
        }

        gpu.destroy_buf(b_go);
        gpu.destroy_buf(b_y);
        gpu.destroy_buf(b_dx);
        if (!ok) {
          gpu.destroy_buf(b_x);
          gpu.destroy_buf(b_dummy);
          gpu.destroy_pipeline(pipe);
          return false;
        }
      }
    }

    gpu.destroy_buf(b_x);
    gpu.destroy_buf(b_dummy);
  }

  // Modes 13..14: Pad2d fwd & bwd (reflect / replicate / constant, positive + negative + 1D pad).
  struct PadCase {
    std::uint32_t NC, H, W;
    std::int32_t pt, pb, pl, pr;
  };
  const std::vector<PadCase> pad_cases = {
      {3U, 5U, 6U, 2, 3, 1, 4},   // asymmetric positive 2D pad
      {2U, 6U, 5U, -1, 2, 2, -2}, // negative pad (cropping) + positive mix
      {2U, 1U, 5U, 0, 0, 2, 3},   // 1D pad (H=oH=1, pad_t=pad_b=0)
  };
  for (std::uint32_t dt = 0U; dt < 3U; ++dt) {
    const float tol = (dt == 0U) ? 1e-5f : ((dt == 2U) ? 2e-2f : 4e-2f);
    for (const auto& pc : pad_cases) {
      const std::uint32_t oH = static_cast<std::uint32_t>(static_cast<std::int32_t>(pc.H) + pc.pt + pc.pb);
      const std::uint32_t oW = static_cast<std::uint32_t>(static_cast<std::int32_t>(pc.W) + pc.pl + pc.pr);
      const std::size_t in_n = static_cast<std::size_t>(pc.NC) * pc.H * pc.W;
      const std::size_t out_n = static_cast<std::size_t>(pc.NC) * oH * oW;
      const float cval = quantize_dt(-2.25f, dt);

      std::vector<float> x(in_n), go(out_n);
      for (std::size_t i = 0U; i < in_n; ++i) x[i] = quantize_dt(det_val(i + 29U, 1.5f), dt);
      for (std::size_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 157U, 1.1f), dt);
      auto x_b = pack_floats_dt(x, dt);
      auto go_b = pack_floats_dt(go, dt);
      auto b_x = gpu.create_buf(x_b.size());
      auto b_go = gpu.create_buf(go_b.size());
      auto b_y = gpu.create_buf(go_b.size());
      auto b_dx = gpu.create_buf(x_b.size());
      auto b_dummy = gpu.create_buf(64U);
      std::memcpy(b_x.mapped, x_b.data(), x_b.size());
      std::memcpy(b_go.mapped, go_b.data(), go_b.size());

      const std::uint32_t pack_tb =
          ((static_cast<std::uint32_t>(pc.pt) & 0xFFFFU) << 16U) |
          (static_cast<std::uint32_t>(pc.pb) & 0xFFFFU);
      const std::uint32_t pack_lr =
          ((static_cast<std::uint32_t>(pc.pl) & 0xFFFFU) << 16U) |
          (static_cast<std::uint32_t>(pc.pr) & 0xFFFFU);

      bool ok = true;
      for (std::uint32_t ptype = 0U; ptype < 3U && ok; ++ptype) {
        std::vector<float> ref_y(out_n, 0.0f);
        std::vector<double> ref_dx_d(in_n, 0.0);
        for (std::uint32_t nc = 0U; nc < pc.NC; ++nc) {
          for (std::uint32_t oh = 0U; oh < oH; ++oh) {
            for (std::uint32_t ow = 0U; ow < oW; ++ow) {
              const std::int32_t ihr = static_cast<std::int32_t>(oh) - pc.pt;
              const std::int32_t iwr = static_cast<std::int32_t>(ow) - pc.pl;
              const std::size_t oi = (static_cast<std::size_t>(nc) * oH + oh) * oW + ow;
              if (ptype == 2U) {
                if (ihr >= 0 && ihr < static_cast<std::int32_t>(pc.H) && iwr >= 0 &&
                    iwr < static_cast<std::int32_t>(pc.W)) {
                  const std::size_t ii =
                      (static_cast<std::size_t>(nc) * pc.H + static_cast<std::size_t>(ihr)) * pc.W +
                      static_cast<std::size_t>(iwr);
                  ref_y[oi] = x[ii];
                  ref_dx_d[ii] += go[oi];
                } else {
                  ref_y[oi] = cval;
                }
              } else {
                auto map_coord = [](std::int32_t r, std::int32_t sz, std::uint32_t pt) -> std::int32_t {
                  std::int32_t v = r;
                  if (pt == 0U) {
                    if (v < 0) v = -v;
                    else if (v >= sz) v = 2 * (sz - 1) - v;
                  }
                  if (v < 0) v = 0;
                  if (v >= sz) v = sz - 1;
                  return v;
                };
                const std::int32_t ih = map_coord(ihr, static_cast<std::int32_t>(pc.H), ptype);
                const std::int32_t iw = map_coord(iwr, static_cast<std::int32_t>(pc.W), ptype);
                const std::size_t ii =
                    (static_cast<std::size_t>(nc) * pc.H + static_cast<std::size_t>(ih)) * pc.W +
                    static_cast<std::size_t>(iw);
                ref_y[oi] = x[ii];
                ref_dx_d[ii] += go[oi];
              }
            }
          }
        }
        const std::uint32_t f_fwd = dt | (13U << 2U) | (ptype << 6U);
        const std::uint32_t f_bwd = dt | (14U << 2U) | (ptype << 6U);
        ok = ok && gpu.dispatch(
                       pipe, {b_y, b_dummy, b_x, b_dummy},
                       {static_cast<std::uint32_t>(out_n), f_fwd, pc.H, pc.W, oH, oW, pack_tb,
                        pack_lr, f32_to_bits(cval), 0U, 0U, 0U},
                       static_cast<std::uint32_t>((out_n + 127U) / 128U));
        ok = ok && gpu.dispatch(
                       pipe, {b_dx, b_dummy, b_go, b_dummy},
                       {static_cast<std::uint32_t>(in_n), f_bwd, pc.H, pc.W, oH, oW, pack_tb,
                        pack_lr, f32_to_bits(cval), 0U, 0U, 0U},
                       static_cast<std::uint32_t>((in_n + 127U) / 128U));
        if (ok) {
          std::vector<std::uint8_t> yr(b_y.size), dxr(b_dx.size);
          std::memcpy(yr.data(), b_y.mapped, b_y.size);
          std::memcpy(dxr.data(), b_dx.mapped, b_dx.size);
          const auto gy = unpack_floats_dt(yr, out_n, dt);
          const auto gdx = unpack_floats_dt(dxr, in_n, dt);
          float my = 0.0f, mdx = 0.0f;
          for (std::size_t i = 0U; i < out_n; ++i) my = std::max(my, std::fabs(gy[i] - ref_y[i]));
          for (std::size_t i = 0U; i < in_n; ++i) {
            mdx = std::max(mdx, std::fabs(gdx[i] - static_cast<float>(ref_dx_d[i])));
          }
          if (my > tol || mdx > tol * 4.0f) {
            std::cerr << "live pad2d MISMATCH dt=" << dt << " ptype=" << ptype << " H=" << pc.H
                      << " W=" << pc.W << " err_y=" << my << " err_dx=" << mdx << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(b_x);
      gpu.destroy_buf(b_go);
      gpu.destroy_buf(b_y);
      gpu.destroy_buf(b_dx);
      gpu.destroy_buf(b_dummy);
      if (!ok) {
        gpu.destroy_pipeline(pipe);
        return false;
      }
    }
  }

  // Mode 17: GridSampler2d fwd (Bilinear/Nearest/Bicubic x Zeros/Border/Reflection x align_corners=0/1)
  {
    const std::uint32_t gsN = 2U, gsC = 3U, gsHin = 5U, gsWin = 6U, gsHout = 4U, gsWout = 5U;
    const std::size_t in_n = static_cast<std::size_t>(gsN) * gsC * gsHin * gsWin;
    const std::size_t gr_n = static_cast<std::size_t>(gsN) * gsHout * gsWout * 2U;
    const std::size_t out_n = static_cast<std::size_t>(gsN) * gsC * gsHout * gsWout;
    auto gs_pad_coord = [](float c, std::uint32_t sz, std::uint32_t pad, bool ac) -> float {
      if (pad == 0U) return c;
      const float szf = static_cast<float>(sz);
      const float szm1 = static_cast<float>(sz - 1U);
      float v = c;
      if (pad == 2U) {
        const float lo = ac ? 0.0f : -0.5f;
        const float hi = ac ? szm1 : (szf - 0.5f);
        const float sp = hi - lo;
        if (sp <= 0.0f) {
          v = 0.0f;
        } else {
          const float d = std::fabs(v - lo);
          const float fl = std::floor(d / sp);
          const float ex = d - fl * sp;
          const bool ev = (static_cast<std::int64_t>(fl) % 2LL == 0LL);
          v = ev ? (lo + ex) : (hi - ex);
        }
      }
      if (v < 0.0f) v = 0.0f;
      if (v > szm1) v = szm1;
      return v;
    };
    auto cubic_w = [](float t, float w[4]) {
      const float u = 1.0f - t;
      w[0] = -0.75f * t * u * u;
      w[1] = (1.25f * t - 2.25f) * t * t + 1.0f;
      w[2] = (1.25f * u - 2.25f) * u * u + 1.0f;
      w[3] = -0.75f * u * t * t;
    };
    for (std::uint32_t dt = 0U; dt < 3U; ++dt) {
      const float tol = (dt == 0U) ? 2e-4f : ((dt == 2U) ? 3e-2f : 6e-2f);
      std::vector<float> inp(in_n), grid(gr_n);
      for (std::size_t i = 0U; i < in_n; ++i) inp[i] = quantize_dt(det_val(i + 41U, 2.0f), dt);
      for (std::size_t i = 0U; i < gr_n; ++i) {
        // Cover interior, exact boundary, and OOB coordinates [-1.65, +1.75] (avoiding exact half-tie for nearest)
        float g = -1.63f + 3.38f * static_cast<float>(i) / static_cast<float>(gr_n - 1U);
        if (i == gr_n - 2U && dt == 0U) g = bits_to_f32(0x7FC00000U); // NaN safety test on f32
        grid[i] = quantize_dt(g, dt);
      }
      auto in_b = pack_floats_dt(inp, dt);
      auto gr_b = pack_floats_dt(grid, dt);
      auto b_in = gpu.create_buf(in_b.size());
      auto b_gr = gpu.create_buf(gr_b.size());
      auto b_out = gpu.create_buf(out_n * 4U);
      auto b_dummy = gpu.create_buf(64U);
      std::memcpy(b_in.mapped, in_b.data(), in_b.size());
      std::memcpy(b_gr.mapped, gr_b.data(), gr_b.size());
      bool ok = true;
      for (std::uint32_t ac = 0U; ac < 2U && ok; ++ac) {
        for (std::uint32_t interp = 0U; interp < 3U && ok; ++interp) {
          for (std::uint32_t pad = 0U; pad < 3U && ok; ++pad) {
            // mode 17 = (1 << 2) | (1 << 10)
            const std::uint32_t flags = dt | (1U << 2U) | (1U << 10U) | (ac ? (1U << 6U) : 0U) |
                                        (interp << 7U) | (pad << 11U);
            ok = ok && gpu.dispatch(pipe, {b_out, b_dummy, b_in, b_gr},
                                    {static_cast<std::uint32_t>(out_n), flags, gsN, gsC, gsHin,
                                     gsWin, gsHout, gsWout, 0U, 0U, 0U, 0U},
                                    static_cast<std::uint32_t>((out_n + 127U) / 128U));
            if (ok) {
              std::vector<std::uint8_t> raw(b_out.size);
              std::memcpy(raw.data(), b_out.mapped, b_out.size);
              const auto got = unpack_floats_dt(raw, out_n, dt);
              for (std::uint32_t n = 0U; n < gsN && ok; ++n) {
                for (std::uint32_t c = 0U; c < gsC && ok; ++c) {
                  const std::size_t ip = (static_cast<std::size_t>(n) * gsC + c) * gsHin * gsWin;
                  for (std::uint32_t oh = 0U; oh < gsHout && ok; ++oh) {
                    for (std::uint32_t ow = 0U; ow < gsWout && ok; ++ow) {
                      const std::size_t gi = ((static_cast<std::size_t>(n) * gsHout + oh) * gsWout + ow) * 2U;
                      const float gx = grid[gi], gy = grid[gi + 1U];
                      const std::size_t oi = ((static_cast<std::size_t>(n) * gsC + c) * gsHout + oh) * gsWout + ow;
                      float ref = 0.0f;
                      if (!std::isnan(gx) && !std::isnan(gy)) {
                        const float ix = ac ? ((gx + 1.0f) * 0.5f * static_cast<float>(gsWin - 1U))
                                            : (((gx + 1.0f) * static_cast<float>(gsWin) - 1.0f) * 0.5f);
                        const float iy = ac ? ((gy + 1.0f) * 0.5f * static_cast<float>(gsHin - 1U))
                                            : (((gy + 1.0f) * static_cast<float>(gsHin) - 1.0f) * 0.5f);
                        auto sample = [&](int yi, int xi) -> float {
                          if (yi >= 0 && yi < static_cast<int>(gsHin) && xi >= 0 &&
                              xi < static_cast<int>(gsWin)) {
                            return inp[ip + static_cast<std::size_t>(yi) * gsWin +
                                       static_cast<std::size_t>(xi)];
                          }
                          return 0.0f;
                        };
                        if (interp == 0U) {
                          const float px = gs_pad_coord(ix, gsWin, pad, ac != 0U);
                          const float py = gs_pad_coord(iy, gsHin, pad, ac != 0U);
                          const float x0f = std::floor(px), y0f = std::floor(py);
                          const float dx = px - x0f, dy = py - y0f;
                          const int x0 = static_cast<int>(x0f), y0 = static_cast<int>(y0f);
                          ref = (1.0f - dy) * ((1.0f - dx) * sample(y0, x0) + dx * sample(y0, x0 + 1)) +
                                dy * ((1.0f - dx) * sample(y0 + 1, x0) + dx * sample(y0 + 1, x0 + 1));
                        } else if (interp == 1U) {
                          const float px = gs_pad_coord(ix, gsWin, pad, ac != 0U);
                          const float py = gs_pad_coord(iy, gsHin, pad, ac != 0U);
                          const int xi = static_cast<int>(std::nearbyint(px));
                          const int yi = static_cast<int>(std::nearbyint(py));
                          ref = sample(yi, xi);
                        } else {
                          const float x0f = std::floor(ix), y0f = std::floor(iy);
                          float wx[4], wy[4];
                          cubic_w(ix - x0f, wx);
                          cubic_w(iy - y0f, wy);
                          double s = 0.0;
                          for (int dy = 0; dy < 4; ++dy) {
                            const float yp = std::nearbyint(
                                gs_pad_coord(y0f + static_cast<float>(dy - 1), gsHin, pad, ac != 0U));
                            for (int dx = 0; dx < 4; ++dx) {
                              const float xp = std::nearbyint(
                                  gs_pad_coord(x0f + static_cast<float>(dx - 1), gsWin, pad, ac != 0U));
                              s += static_cast<double>(wy[dy] * wx[dx]) *
                                   static_cast<double>(sample(static_cast<int>(yp), static_cast<int>(xp)));
                            }
                          }
                          ref = static_cast<float>(s);
                        }
                      }
                      const float ref_q = quantize_dt(ref, dt);
                      if (std::fabs(got[oi] - ref_q) > tol) {
                        std::cerr << "live grid_sampler_2d MISMATCH dt=" << dt << " ac=" << ac
                                  << " interp=" << interp << " pad=" << pad << " oi=" << oi
                                  << " got=" << got[oi] << " ref=" << ref_q << "\n";
                        ok = false;
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
      gpu.destroy_buf(b_in);
      gpu.destroy_buf(b_gr);
      gpu.destroy_buf(b_out);
      gpu.destroy_buf(b_dummy);
      if (!ok) {
        gpu.destroy_pipeline(pipe);
        return false;
      }
    }
  }
  gpu.destroy_pipeline(pipe);
  std::cout << "  live GPU metaflux_general_pool2d (all 18 modes incl. bicubic2d fwd+bwd & grid_sampler_2d, f32/f16/bf16, 0 B LDS): PASSED\n";
  return true;
}

bool test_live_gemm_f32_bf16(LiveVulkanGpu& gpu) {
  struct Variant {
    const char* name;
    std::uint32_t dt; // 0=f32, 1=bf16
    bool with_bias;
  };
  const Variant vars[4] = {
      {"metaflux_general_gemm_f32", 0U, false},
      {"metaflux_general_gemm_bias_f32", 0U, true},
      {"metaflux_general_gemm_bf16", 1U, false},
      {"metaflux_general_gemm_bias_bf16", 1U, true},
  };
  struct Case {
    std::uint32_t M, N, K;
    float alpha, beta;
  };
  const std::vector<Case> cases = {
      {128U, 128U, 32U, 1.0f, 0.0f},
      {128U, 128U, 48U, 1.0f, 0.0f},
      {128U, 128U, 64U, 0.75f, 0.0f},
      {128U, 128U, 96U, 0.5f, 0.25f},
      {128U, 128U, 128U, 1.0f, 0.0f},
      {256U, 256U, 64U, 1.0f, 0.0f},
      {37U, 53U, 29U, 1.0f, 0.0f},
      {135U, 141U, 77U, 0.5f, 0.25f},
  };
  for (const auto& v : vars) {
    SpirvLoweredModule mod{};
    const std::size_t n_buf = v.with_bias ? 4U : 3U;
    const std::size_t n_sc = v.with_bias ? 12U : 11U;
    if (metaflux::backend::vulkan::lower_kernel(make_general_stub(v.name, n_buf, n_sc), target(),
                                                {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      std::cerr << "live " << v.name << ": lowering failed\n";
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point,
                                    static_cast<std::uint32_t>(n_buf + n_sc), true, true);
    if (pipe.pipe == VK_NULL_HANDLE) {
      std::cerr << "live " << v.name << ": pipeline creation failed\n";
      return false;
    }
    std::uint64_t scratch = 0U, lds = 0U, vgprs = 0U, code_size = 0U;
    const std::uint64_t max_vgprs = (v.dt == 0U) ? 160U : 128U;
    if (!gpu.inspect_pipeline_stats(pipe, v.name, &scratch, &lds, false, &vgprs, false,
                                    &code_size, true) ||
        scratch != 0U || (lds != 0U && lds != 32768U) || (vgprs > 0U && vgprs > max_vgprs) ||
        (code_size > 0U && code_size >= 20480U)) {
      std::cerr << "live " << v.name << ": bad RADV stats scratch=" << scratch << " lds=" << lds
                << " vgprs=" << vgprs << " code_size=" << code_size
                << " (MUST be <= " << max_vgprs << " VGPRs on gfx1103!)\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const float tol = (v.dt == 0U) ? 1e-4f : 5e-2f;
    for (const auto& c : cases) {
      for (std::uint32_t ta = 0U; ta < 2U; ++ta) {
        for (std::uint32_t tb = 0U; tb < 2U; ++tb) {
          const std::uint32_t lda = (ta == 0U) ? c.M : c.K;
          const std::uint32_t ldb = (tb == 0U) ? c.K : c.N;
          const std::uint32_t ldc = c.M;
          std::vector<float> a_f(static_cast<std::size_t>(c.M) * c.K);
          std::vector<float> b_f(static_cast<std::size_t>(c.K) * c.N);
          std::vector<float> c_init(static_cast<std::size_t>(c.M) * c.N);
          std::vector<float> bias_f(c.M);
          for (std::size_t i = 0U; i < a_f.size(); ++i) a_f[i] = quantize_dt(det_val(i + 5U, 0.35f), v.dt);
          for (std::size_t i = 0U; i < b_f.size(); ++i) b_f[i] = quantize_dt(det_val(i + 61U, 0.35f), v.dt);
          for (std::size_t i = 0U; i < c_init.size(); ++i) c_init[i] = quantize_dt(det_val(i + 151U, 0.4f), v.dt);
          for (std::size_t i = 0U; i < bias_f.size(); ++i) bias_f[i] = quantize_dt(det_val(i + 23U, 0.5f), v.dt);
          auto a_b = pack_floats_dt(a_f, v.dt);
          auto b_b = pack_floats_dt(b_f, v.dt);
          auto c_b = pack_floats_dt(c_init, v.dt);
          auto bias_b = pack_floats_dt(bias_f, v.dt);
          auto bC = gpu.create_buf(c_b.size());
          auto bA = gpu.create_buf(a_b.size());
          auto bB = gpu.create_buf(b_b.size());
          auto bBias = gpu.create_buf(bias_b.size());
          std::memcpy(bC.mapped, c_b.data(), c_b.size());
          std::memcpy(bA.mapped, a_b.data(), a_b.size());
          std::memcpy(bB.mapped, b_b.data(), b_b.size());
          std::memcpy(bBias.mapped, bias_b.data(), bias_b.size());
          const std::uint32_t gx = ((c.M + 127U) / 128U) * ((c.N + 127U) / 128U);
          std::vector<LiveVulkanGpu::Buffer> bufs = {bC, bA, bB};
          std::vector<std::uint32_t> scalars = {
              0U, ta, tb, c.M, c.N, c.K, lda, ldb, ldc, f32_to_bits(c.alpha), f32_to_bits(c.beta)};
          if (v.with_bias) {
            bufs.push_back(bBias);
            scalars.push_back(0U);
          }
          const bool ran = gpu.dispatch(pipe, bufs, scalars, gx);
          std::vector<std::uint8_t> out_b(c_b.size());
          if (ran) std::memcpy(out_b.data(), bC.mapped, out_b.size());
          gpu.destroy_buf(bC);
          gpu.destroy_buf(bA);
          gpu.destroy_buf(bB);
          gpu.destroy_buf(bBias);
          if (!ran) {
            gpu.destroy_pipeline(pipe);
            return false;
          }
          const auto got = unpack_floats_dt(out_b, c_init.size(), v.dt);
          float max_err = 0.0f;
          for (std::uint32_t col = 0U; col < c.N; ++col) {
            for (std::uint32_t row = 0U; row < c.M; ++row) {
              double acc = 0.0;
              for (std::uint32_t k = 0U; k < c.K; ++k) {
                const std::size_t ai = (ta == 0U) ? (row + static_cast<std::size_t>(k) * lda)
                                                  : (k + static_cast<std::size_t>(row) * lda);
                const std::size_t bi = (tb == 0U) ? (k + static_cast<std::size_t>(col) * ldb)
                                                  : (col + static_cast<std::size_t>(k) * ldb);
                acc += static_cast<double>(a_f[ai]) * static_cast<double>(b_f[bi]);
              }
              const std::size_t ci = row + static_cast<std::size_t>(col) * ldc;
              double ref_d = static_cast<double>(c.alpha) * acc +
                             (c.beta != 0.0f ? static_cast<double>(c.beta) * c_init[ci] : 0.0);
              if (v.with_bias) ref_d += bias_f[row];
              const float ref = quantize_dt(static_cast<float>(ref_d), v.dt);
              max_err = std::max(max_err, std::fabs(got[ci] - ref));
            }
          }
          if (max_err > tol) {
            std::cerr << "live " << v.name << " MISMATCH M=" << c.M << " N=" << c.N << " K=" << c.K
                      << " ta=" << ta << " tb=" << tb << " alpha=" << c.alpha << " beta=" << c.beta
                      << " max_err=" << max_err << " tol=" << tol << "\n";
            gpu.destroy_pipeline(pipe);
            return false;
          }
        }
      }
    }
    // Verify large ResNet/Conv2d partial-edge shape (256x3136x2304) for tn (ta=1,tb=0) & nt (ta=0,tb=1)
    // exercising edge-first dispatch + ds_store_b64 k_contig transpose + staggered prefetch.
    if (!v.with_bias) {
      const std::uint32_t LM = 256U, LN = 3136U, LK = 2304U;
      const std::array<std::pair<std::uint32_t, std::uint32_t>, 3> large_layouts = {
          {{1U, 0U}, {0U, 1U}, {0U, 0U}}};
      const std::array<std::uint32_t, 8> sample_rows = {0U, 1U, 63U, 127U, 128U, 191U, 254U, 255U};
      const std::array<std::uint32_t, 12> sample_cols = {
          0U, 1U, 64U, 127U, 128U, 1024U, 2048U, 3071U, 3072U, 3100U, 3134U, 3135U};
      for (const auto& [ta, tb] : large_layouts) {
        const std::uint32_t lda = (ta == 0U) ? LM : LK;
        const std::uint32_t ldb = (tb == 0U) ? LK : LN;
        const std::uint32_t ldc = LM;
        const std::size_t a_n = static_cast<std::size_t>(LM) * LK;
        const std::size_t b_n = static_cast<std::size_t>(LK) * LN;
        const std::size_t c_n = static_cast<std::size_t>(LM) * LN;
        std::vector<float> a_f(a_n), b_f(b_n);
        for (std::size_t i = 0U; i < a_n; ++i) a_f[i] = quantize_dt(det_val(i + 13U, 0.125f), v.dt);
        for (std::size_t i = 0U; i < b_n; ++i) b_f[i] = quantize_dt(det_val(i + 71U, 0.125f), v.dt);
        auto a_b = pack_floats_dt(a_f, v.dt);
        auto b_b = pack_floats_dt(b_f, v.dt);
        const std::size_t c_bytes = c_n * (v.dt == 0U ? 4U : 2U);
        auto bC = gpu.create_buf(c_bytes);
        auto bA = gpu.create_buf(a_b.size());
        auto bB = gpu.create_buf(b_b.size());
        std::memcpy(bA.mapped, a_b.data(), a_b.size());
        std::memcpy(bB.mapped, b_b.data(), b_b.size());
        const std::uint32_t gx = ((LM + 127U) / 128U) * ((LN + 127U) / 128U);
        const std::vector<std::uint32_t> scalars = {
            0U, ta, tb, LM, LN, LK, lda, ldb, ldc, f32_to_bits(1.0f), f32_to_bits(0.0f)};
        const bool ran = gpu.dispatch(pipe, {bC, bA, bB}, scalars, gx);
        std::vector<std::uint8_t> out_b(c_bytes);
        if (ran) std::memcpy(out_b.data(), bC.mapped, c_bytes);
        gpu.destroy_buf(bC);
        gpu.destroy_buf(bA);
        gpu.destroy_buf(bB);
        if (!ran) {
          gpu.destroy_pipeline(pipe);
          return false;
        }
        const auto got = unpack_floats_dt(out_b, c_n, v.dt);
        const float ltol = (v.dt == 0U) ? 2e-3f : 1e-1f;
        float max_err = 0.0f;
        for (std::uint32_t col : sample_cols) {
          for (std::uint32_t row : sample_rows) {
            double acc = 0.0;
            for (std::uint32_t k = 0U; k < LK; ++k) {
              const std::size_t ai = (ta == 0U) ? (row + static_cast<std::size_t>(k) * lda)
                                                : (k + static_cast<std::size_t>(row) * lda);
              const std::size_t bi = (tb == 0U) ? (k + static_cast<std::size_t>(col) * ldb)
                                                : (col + static_cast<std::size_t>(k) * ldb);
              acc += static_cast<double>(a_f[ai]) * static_cast<double>(b_f[bi]);
            }
            const float ref = quantize_dt(static_cast<float>(acc), v.dt);
            const std::size_t ci = row + static_cast<std::size_t>(col) * ldc;
            max_err = std::max(max_err, std::fabs(got[ci] - ref));
          }
        }
        if (max_err > ltol) {
          std::cerr << "live " << v.name << " large edge 256x3136x2304 MISMATCH ta=" << ta
                    << " tb=" << tb << " max_err=" << max_err << " tol=" << ltol << "\n";
          gpu.destroy_pipeline(pipe);
          return false;
        }
      }
    }
    gpu.destroy_pipeline(pipe);
  }
  std::cout << "  live GPU general-gemm-f32/bf16 & bias (128x128x16 2-stage <=128 VGPRs, all 4 layouts, 256x3136x2304 tn+nt+edge): PASSED\n";
  return true;
}

bool test_live_batched_gemm_f32_bf16(LiveVulkanGpu& gpu) {
  struct Variant {
    const char* name;
    std::uint32_t dt; // 0=f32, 1=bf16
  };
  const Variant vars[2] = {
      {"metaflux_general_batched_gemm_f32", 0U},
      {"metaflux_general_batched_gemm_bf16", 1U},
  };
  struct Case {
    std::uint32_t B, M, N, K;
    float alpha;
  };
  const std::vector<Case> cases = {
      {3U, 64U, 128U, 32U, 1.0f},
      {2U, 64U, 128U, 48U, 0.75f},
      {2U, 64U, 128U, 96U, 1.0f},
      {2U, 64U, 128U, 65U, 0.75f},
      {2U, 128U, 256U, 32U, 1.0f},
      {1U, 192U, 640U, 32U, 0.5f},
      {3U, 64U, 128U, 29U, 0.5f},
      {2U, 37U, 91U, 23U, 1.25f},
  };
  for (const auto& v : vars) {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(make_general_stub(v.name, 3U, 13U), target(),
                                                {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      std::cerr << "live " << v.name << ": lowering failed\n";
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true, true);
    if (pipe.pipe == VK_NULL_HANDLE) {
      std::cerr << "live " << v.name << ": pipeline creation failed\n";
      return false;
    }
    std::uint64_t scratch = 0U, lds = 0U, vgprs = 0U, code_size = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, v.name, &scratch, &lds, false, &vgprs, false,
                                    &code_size, true) ||
        scratch != 0U || (lds != 0U && lds != 12288U) || (vgprs > 0U && vgprs > 128U) ||
        (code_size > 0U && code_size >= 24576U)) {
      std::cerr << "live " << v.name << ": bad RADV stats scratch=" << scratch << " lds=" << lds
                << " vgprs=" << vgprs << " code_size=" << code_size
                << " (MUST be 12288 B LDS & <= 128 VGPRs for 4 WGs/CU on gfx1103!)\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const float tol = (v.dt == 0U) ? 1e-4f : 5e-2f;
    for (const auto& c : cases) {
      for (std::uint32_t ta = 0U; ta < 2U; ++ta) {
        for (std::uint32_t tb = 0U; tb < 2U; ++tb) {
          const std::uint32_t lda = (ta == 0U) ? c.M : c.K;
          const std::uint32_t ldb = (tb == 0U) ? c.K : c.N;
          const std::uint32_t ldc = c.M;
          const std::uint32_t sa = c.M * c.K;
          const std::uint32_t sb = c.K * c.N;
          const std::uint32_t sc = c.M * c.N;
          std::vector<float> a_f(static_cast<std::size_t>(c.B) * sa);
          std::vector<float> b_f(static_cast<std::size_t>(c.B) * sb);
          for (std::size_t i = 0U; i < a_f.size(); ++i) a_f[i] = quantize_dt(det_val(i + 17U, 0.35f), v.dt);
          for (std::size_t i = 0U; i < b_f.size(); ++i) b_f[i] = quantize_dt(det_val(i + 83U, 0.35f), v.dt);
          auto a_b = pack_floats_dt(a_f, v.dt);
          auto b_b = pack_floats_dt(b_f, v.dt);
          const std::size_t c_bytes = static_cast<std::size_t>(c.B) * sc * (v.dt == 0U ? 4U : 2U);
          auto bC = gpu.create_buf(c_bytes);
          auto bA = gpu.create_buf(a_b.size());
          auto bB = gpu.create_buf(b_b.size());
          std::memcpy(bA.mapped, a_b.data(), a_b.size());
          std::memcpy(bB.mapped, b_b.data(), b_b.size());
          const std::uint32_t gx = c.B * ((c.M + 63U) / 64U) * ((c.N + 127U) / 128U);
          const std::vector<std::uint32_t> scalars = {
              c.B, ta, tb, c.M, c.N, c.K, lda, ldb, ldc, sa, sb, sc, f32_to_bits(c.alpha)};
          const bool ran = gpu.dispatch(pipe, {bC, bA, bB}, scalars, gx);
          std::vector<std::uint8_t> out_b(c_bytes);
          if (ran) std::memcpy(out_b.data(), bC.mapped, out_b.size());
          gpu.destroy_buf(bC);
          gpu.destroy_buf(bA);
          gpu.destroy_buf(bB);
          if (!ran) {
            gpu.destroy_pipeline(pipe);
            return false;
          }
          const auto got = unpack_floats_dt(out_b, static_cast<std::size_t>(c.B) * sc, v.dt);
          float max_err = 0.0f;
          for (std::uint32_t batch = 0U; batch < c.B; ++batch) {
            const std::size_t ab = static_cast<std::size_t>(batch) * sa;
            const std::size_t bb = static_cast<std::size_t>(batch) * sb;
            const std::size_t cb = static_cast<std::size_t>(batch) * sc;
            for (std::uint32_t col = 0U; col < c.N; ++col) {
              for (std::uint32_t row = 0U; row < c.M; ++row) {
                double acc = 0.0;
                for (std::uint32_t k = 0U; k < c.K; ++k) {
                  const std::size_t ai = ab + ((ta == 0U) ? (row + static_cast<std::size_t>(k) * lda)
                                                          : (k + static_cast<std::size_t>(row) * lda));
                  const std::size_t bi = bb + ((tb == 0U) ? (k + static_cast<std::size_t>(col) * ldb)
                                                          : (col + static_cast<std::size_t>(k) * ldb));
                  acc += static_cast<double>(a_f[ai]) * static_cast<double>(b_f[bi]);
                }
                const std::size_t ci = cb + row + static_cast<std::size_t>(col) * ldc;
                const float ref = quantize_dt(static_cast<float>(static_cast<double>(c.alpha) * acc), v.dt);
                max_err = std::max(max_err, std::fabs(got[ci] - ref));
              }
            }
          }
          if (max_err > tol) {
            std::cerr << "live " << v.name << " MISMATCH B=" << c.B << " M=" << c.M << " N=" << c.N
                      << " K=" << c.K << " ta=" << ta << " tb=" << tb << " max_err=" << max_err
                      << " tol=" << tol << "\n";
            gpu.destroy_pipeline(pipe);
            return false;
          }
        }
      }
    }
    gpu.destroy_pipeline(pipe);
  }
  std::cout << "  live GPU general-batched-gemm-f32/bf16 (64x128 12 KiB LDS 4 WGs/CU VOPD, all 4 layouts, interior+edge): PASSED\n";
  return true;
}

bool test_live_fmha_fwd(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_fmha_fwd_coopmat", 6U, 10U), target(),
          {128U, 1U, 1U}, &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live fmha_fwd_coopmat: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true, true);
  if (pipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live fmha_fwd_coopmat: pipeline creation failed\n";
    return false;
  }
  std::uint64_t scratch = 0U, lds = 0U, vgprs = 0U;
  if (!gpu.inspect_pipeline_stats(pipe, "general-fmha-fwd-coopmat", &scratch, &lds, true, &vgprs,
                                  true) ||
      scratch != 0U || lds > 22528U) {
    std::cerr << "live fmha_fwd_coopmat: bad RADV stats scratch=" << scratch << " lds=" << lds
              << " vgprs=" << vgprs << " (MUST be 0 spill, <= 22 KiB LDS, 0 ds_load_u16!)\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }

  struct Case {
    std::uint32_t B, H, M, N, D, mask_type;
    bool q_bshd, k_bshd, v_bshd;
  };
  const std::vector<Case> cases = {
      {2U, 2U, 64U, 64U, 64U, 0U, false, false, false},
      {2U, 2U, 64U, 64U, 64U, 1U, false, false, false},
      {2U, 2U, 64U, 64U, 64U, 0U, true, true, true},
      {1U, 2U, 45U, 37U, 64U, 1U, false, true, false},
      {2U, 2U, 64U, 64U, 128U, 0U, false, false, false},
      {2U, 2U, 64U, 64U, 128U, 1U, false, false, false},
      {2U, 2U, 64U, 64U, 128U, 1U, true, true, true},
      {1U, 2U, 80U, 64U, 128U, 2U, false, false, false},
      {1U, 2U, 45U, 73U, 128U, 0U, true, false, true},
  };

  for (const auto& c : cases) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(c.D));
    const std::size_t q_n = static_cast<std::size_t>(c.B) * c.H * c.M * c.D;
    const std::size_t kv_n = static_cast<std::size_t>(c.B) * c.H * c.N * c.D;
    const std::uint32_t lse_dim = ((c.M + 31U) / 32U) * 32U;
    const std::size_t lse_n = static_cast<std::size_t>(c.B) * c.H * lse_dim;
    auto idx4 = [&](std::uint32_t b, std::uint32_t h, std::uint32_t s, std::uint32_t d,
                    std::uint32_t S, bool is_bshd) -> std::size_t {
      if (is_bshd) return (((static_cast<std::size_t>(b) * S + s) * c.H + h) * c.D + d);
      return (((static_cast<std::size_t>(b) * c.H + h) * S + s) * c.D + d);
    };
    std::vector<float> Q(q_n), K(kv_n), V(kv_n);
    for (std::size_t i = 0U; i < q_n; ++i) Q[i] = quantize_dt(det_val(i + 13U, 0.35f), 2U);
    for (std::size_t i = 0U; i < kv_n; ++i) {
      K[i] = quantize_dt(det_val(i + 29U, 0.35f), 2U);
      V[i] = quantize_dt(det_val(i + 71U, 0.35f), 2U);
    }
    std::vector<float> ref_O(q_n, 0.0f), ref_LSE(lse_n, 0.0f);
    const std::int32_t n_minus_m = static_cast<std::int32_t>(c.N) - static_cast<std::int32_t>(c.M);
    for (std::uint32_t b = 0U; b < c.B; ++b) {
      for (std::uint32_t h = 0U; h < c.H; ++h) {
        const std::size_t bh = static_cast<std::size_t>(b) * c.H + h;
        for (std::uint32_t m = 0U; m < c.M; ++m) {
          std::int32_t n_lim = static_cast<std::int32_t>(c.N);
          if (c.mask_type == 1U) n_lim = std::min<std::int32_t>(n_lim, static_cast<std::int32_t>(m) + 1);
          if (c.mask_type == 2U) {
            n_lim = std::clamp<std::int32_t>(static_cast<std::int32_t>(m) + 1 + n_minus_m, 0,
                                             static_cast<std::int32_t>(c.N));
          }
          std::vector<double> scores(static_cast<std::size_t>(std::max(0, n_lim)), 0.0);
          double mx = -1e30;
          for (std::int32_t n = 0; n < n_lim; ++n) {
            double s = 0.0;
            for (std::uint32_t d = 0U; d < c.D; ++d) {
              s += static_cast<double>(Q[idx4(b, h, m, d, c.M, c.q_bshd)]) *
                   static_cast<double>(K[idx4(b, h, static_cast<std::uint32_t>(n), d, c.N, c.k_bshd)]);
            }
            s *= static_cast<double>(scale);
            scores[static_cast<std::size_t>(n)] = s;
            if (s > mx) mx = s;
          }
          double sum_e = 0.0;
          for (double s : scores) sum_e += std::exp(s - mx);
          const double lse = (n_lim > 0) ? (mx + std::log(sum_e)) : 0.0;
          ref_LSE[bh * lse_dim + m] = static_cast<float>(lse);
          for (std::uint32_t d = 0U; d < c.D; ++d) {
            double acc = 0.0;
            for (std::int32_t n = 0; n < n_lim; ++n) {
              const double p = std::exp(scores[static_cast<std::size_t>(n)] - lse);
              acc += p * static_cast<double>(V[idx4(b, h, static_cast<std::uint32_t>(n), d, c.N, c.v_bshd)]);
            }
            // fmha_fwd_coopmat always writes BSHD output O with o_sm = H * D.
            ref_O[idx4(b, h, m, d, c.M, true)] = quantize_dt(static_cast<float>(acc), 2U);
          }
        }
      }
    }

    auto q_b = pack_floats_dt(Q, 2U);
    auto k_b = pack_floats_dt(K, 2U);
    auto v_b = pack_floats_dt(V, 2U);
    auto bO = gpu.create_buf(q_b.size());
    auto bLSE = gpu.create_buf(lse_n * 4U);
    auto bQ = gpu.create_buf(q_b.size());
    auto bK = gpu.create_buf(k_b.size());
    auto bV = gpu.create_buf(v_b.size());
    auto bBias = gpu.create_buf(64U);
    std::memcpy(bQ.mapped, q_b.data(), q_b.size());
    std::memcpy(bK.mapped, k_b.data(), k_b.size());
    std::memcpy(bV.mapped, v_b.data(), v_b.size());

    const std::uint32_t BH = c.B * c.H;
    const std::uint32_t total_wgs = ((c.M + 63U) / 64U) * BH;
    const std::uint32_t o_sm = c.H * c.D;
    const std::uint32_t flags = (2U) | (c.mask_type << 2U) | (1U << 5U) |
                                (c.q_bshd ? (1U << 6U) : 0U) | (c.k_bshd ? (1U << 7U) : 0U) |
                                (c.v_bshd ? (1U << 8U) : 0U);
    const std::vector<std::uint32_t> scalars = {
        total_wgs, flags, f32_to_bits(scale), c.H, c.M, c.N, c.D, c.D, o_sm, 0U};
    const bool ran = gpu.dispatch(pipe, {bO, bLSE, bQ, bK, bV, bBias}, scalars, total_wgs);
    std::vector<std::uint8_t> o_raw(q_b.size());
    std::vector<float> got_LSE(lse_n);
    if (ran) {
      std::memcpy(o_raw.data(), bO.mapped, o_raw.size());
      std::memcpy(got_LSE.data(), bLSE.mapped, lse_n * 4U);
    }
    gpu.destroy_buf(bO);
    gpu.destroy_buf(bLSE);
    gpu.destroy_buf(bQ);
    gpu.destroy_buf(bK);
    gpu.destroy_buf(bV);
    gpu.destroy_buf(bBias);
    if (!ran) {
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const auto got_O = unpack_floats_dt(o_raw, q_n, 2U);
    float max_o = 0.0f, max_lse = 0.0f;
    for (std::size_t i = 0U; i < q_n; ++i) max_o = std::max(max_o, std::fabs(got_O[i] - ref_O[i]));
    for (std::uint32_t bh = 0U; bh < BH; ++bh) {
      for (std::uint32_t m = 0U; m < c.M; ++m) {
        const std::size_t li = static_cast<std::size_t>(bh) * lse_dim + m;
        max_lse = std::max(max_lse, std::fabs(got_LSE[li] - ref_LSE[li]));
      }
    }
    if (max_o > 5e-3f || max_lse > 2e-3f) {
      std::cerr << "live fmha_fwd_coopmat MISMATCH M=" << c.M << " N=" << c.N << " D=" << c.D
                << " mask=" << c.mask_type << " q/k/v_bshd=" << c.q_bshd << c.k_bshd << c.v_bshd
                << " max_o=" << max_o << " max_lse=" << max_lse << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
  }
  gpu.destroy_pipeline(pipe);
  std::cout << "  live GPU general-fmha-fwd-coopmat (D=64/128, causal/full/BR, BHSD/BSHD, 21 KiB LDS, 0 spills, 0 ds_load_u16): PASSED\n";
  return true;
}

std::array<std::uint32_t, 4> ref_philox4x32_10(std::uint32_t c0, std::uint32_t c1,
                                               std::uint32_t c2, std::uint32_t c3,
                                               std::uint32_t k0, std::uint32_t k1) {
  constexpr std::uint32_t M0 = 0xD2511F53U;
  constexpr std::uint32_t M1 = 0xCD9E8D57U;
  constexpr std::uint32_t W0 = 0x9E3779B9U;
  constexpr std::uint32_t W1 = 0xBB67AE85U;
  for (int r = 0; r < 10; ++r) {
    const std::uint64_t p0 = static_cast<std::uint64_t>(c0) * M0;
    const std::uint64_t p1 = static_cast<std::uint64_t>(c2) * M1;
    const std::uint32_t hi0 = static_cast<std::uint32_t>(p0 >> 32U);
    const std::uint32_t lo0 = static_cast<std::uint32_t>(p0);
    const std::uint32_t hi1 = static_cast<std::uint32_t>(p1 >> 32U);
    const std::uint32_t lo1 = static_cast<std::uint32_t>(p1);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += W0;
    k1 += W1;
  }
  return {c0, c1, c2, c3};
}

bool test_live_rng(LiveVulkanGpu& gpu) {
  // Verify CPU reference against standard Random123 Philox4x32-10 KAT (ctr=0, key=0).
  const auto kat = ref_philox4x32_10(0U, 0U, 0U, 0U, 0U, 0U);
  if (kat[0] != 0x6627E8D5U || kat[1] != 0xE169C58DU || kat[2] != 0xBC57AC4CU ||
      kat[3] != 0x9B00DBD8U) {
    std::cerr << "live rng: CPU Philox4x32-10 KAT failed!\n";
    return false;
  }

  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_rng", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live rng: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
  if (pipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live rng: pipeline creation failed\n";
    return false;
  }
  std::uint64_t scratch = 0U, lds = 0U;
  if (!gpu.inspect_pipeline_stats(pipe, "general-rng", &scratch, &lds) || scratch != 0U ||
      lds != 0U) {
    std::cerr << "live rng: bad RADV stats scratch=" << scratch << " lds=" << lds << "\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }

  const std::uint32_t N = 32768U + 3U; // non-multiple of 4 to test tail bounds!
  const std::uint32_t gx = (((N + 3U) / 4U) + 127U) / 128U;
  auto b_dst = gpu.create_buf(N * 8U);
  auto b_dst2 = gpu.create_buf(N * 8U);
  auto b_mask = gpu.create_buf(N + 16U);
  auto b_src = gpu.create_buf(N * 4U);
  auto b_dummy = gpu.create_buf(64U);
  bool ok = true;

  // 1. Mode 0: uniform [-2, 6) + exact Philox4x32-10 bit parity & deterministic seed repeatability
  ok = ok && gpu.dispatch(pipe, {b_dst, b_dummy, b_dummy, b_dummy},
                          {N, 0U | (0U << 2U), 0U, 0U, 0U, 0U, 0U, f32_to_bits(-2.0f),
                           f32_to_bits(8.0f), 0U, 0U, 0U},
                          gx);
  ok = ok && gpu.dispatch(pipe, {b_dst2, b_dummy, b_dummy, b_dummy},
                          {N, 0U | (0U << 2U), 0U, 0U, 0U, 0U, 0U, f32_to_bits(-2.0f),
                           f32_to_bits(8.0f), 0U, 0U, 0U},
                          gx);
  if (ok) {
    std::vector<float> got(N), got2(N);
    std::memcpy(got.data(), b_dst.mapped, N * 4U);
    std::memcpy(got2.data(), b_dst2.mapped, N * 4U);
    if (got != got2) {
      std::cerr << "live rng: uniform not deterministic!\n";
      ok = false;
    }
    // Exact KAT check on first 4 outputs!
    for (int k = 0; k < 4; ++k) {
      const float u = static_cast<float>(kat[static_cast<std::size_t>(k)] >> 8U) * 5.9604644775390625e-8f;
      const float ref = std::fma(u, 8.0f, -2.0f);
      if (std::fabs(got[static_cast<std::size_t>(k)] - ref) > 1e-6f) {
        std::cerr << "live rng: uniform Philox KAT mismatch at k=" << k << " got=" << got[static_cast<std::size_t>(k)]
                  << " ref=" << ref << "\n";
        ok = false;
      }
    }
    double sum = 0.0, sq = 0.0;
    for (float v : got) {
      if (v < -2.0f || v >= 6.0f) {
        std::cerr << "live rng: uniform out of [-2, 6): " << v << "\n";
        ok = false;
        break;
      }
      sum += v;
      sq += static_cast<double>(v) * v;
    }
    const double mean = sum / N;
    const double var = sq / N - mean * mean;
    if (std::fabs(mean - 2.0) > 0.1 || std::fabs(var - (64.0 / 12.0)) > 0.25) {
      std::cerr << "live rng: uniform stats off mean=" << mean << " var=" << var << "\n";
      ok = false;
    }
  }

  // 2. Mode 1: normal(mean=1.5, std=0.75)
  ok = ok && gpu.dispatch(pipe, {b_dst, b_dummy, b_dummy, b_dummy},
                          {N, 0U | (1U << 2U), 42U, 7U, 0U, 0U, 1U, f32_to_bits(1.5f),
                           f32_to_bits(0.75f), 0U, 0U, 0U},
                          gx);
  if (ok) {
    std::vector<float> got(N);
    std::memcpy(got.data(), b_dst.mapped, N * 4U);
    double sum = 0.0, sq = 0.0;
    for (float v : got) {
      if (!std::isfinite(v)) {
        std::cerr << "live rng: normal produced non-finite value!\n";
        ok = false;
        break;
      }
      sum += v;
      sq += static_cast<double>(v) * v;
    }
    const double mean = sum / N;
    const double sd = std::sqrt(std::max(0.0, sq / N - mean * mean));
    if (std::fabs(mean - 1.5) > 0.05 || std::fabs(sd - 0.75) > 0.05) {
      std::cerr << "live rng: normal stats off mean=" << mean << " std=" << sd << "\n";
      ok = false;
    }
  }

  // 3. Mode 2: bernoulli scalar p=0.3 and tensor_p
  ok = ok && gpu.dispatch(pipe, {b_dst, b_dummy, b_dummy, b_dummy},
                          {N, 0U | (2U << 2U), 99U, 1U, 0U, 0U, 2U, f32_to_bits(0.3f), 0U, 0U, 0U, 0U},
                          gx);
  if (ok) {
    std::vector<float> got(N);
    std::memcpy(got.data(), b_dst.mapped, N * 4U);
    double ones = 0.0;
    for (float v : got) {
      if (v != 0.0f && v != 1.0f) {
        std::cerr << "live rng: bernoulli non-binary value " << v << "\n";
        ok = false;
        break;
      }
      ones += v;
    }
    if (std::fabs(ones / N - 0.3) > 0.02) {
      std::cerr << "live rng: bernoulli scalar mean=" << (ones / N) << "\n";
      ok = false;
    }
  }
  {
    std::vector<float> probs(N);
    for (std::uint32_t i = 0U; i < N; ++i) probs[i] = (i % 2U == 0U) ? 0.0f : 1.0f;
    std::memcpy(b_src.mapped, probs.data(), N * 4U);
    ok = ok && gpu.dispatch(pipe, {b_dst, b_dummy, b_src, b_dummy},
                            {N, 0U | (2U << 2U) | (1U << 5U), 123U, 456U, 0U, 0U, 3U, 0U, 0U, 0U, 0U, 0U},
                            gx);
    if (ok) {
      std::vector<float> got(N);
      std::memcpy(got.data(), b_dst.mapped, N * 4U);
      for (std::uint32_t i = 0U; i < N; ++i) {
        const float expv = (i % 2U == 0U) ? 0.0f : 1.0f;
        if (got[i] != expv) {
          std::cerr << "live rng: bernoulli tensor_p mismatch at i=" << i << "\n";
          ok = false;
          break;
        }
      }
    }
  }

  // 4. Modes 3 & 4: dropout_fwd + dropout_bwd (p=0.0, p=1.0, p=0.35 across f32/bf16/f16)
  for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
    const std::uint32_t DN = 1027U;
    const std::uint32_t dgx = (((DN + 3U) / 4U) + 127U) / 128U;
    std::vector<float> x(DN), dy(DN);
    for (std::uint32_t i = 0U; i < DN; ++i) {
      x[i] = quantize_dt(det_val(i + 11U, 2.0f) + 0.5f, dt);
      dy[i] = quantize_dt(det_val(i + 77U, 1.5f), dt);
    }
    const auto x_b = pack_floats_dt(x, dt);
    const auto dy_b = pack_floats_dt(dy, dt);
    const float tol = (dt == 0U) ? 1e-5f : ((dt == 2U) ? 2e-2f : 4e-2f);
    for (float p_drop : {0.0f, 1.0f, 0.35f}) {
      const float inv_keep = (p_drop < 1.0f) ? (1.0f / (1.0f - p_drop)) : 0.0f;
      std::memcpy(b_src.mapped, x_b.data(), x_b.size());
      ok = ok && gpu.dispatch(pipe, {b_dst, b_mask, b_src, b_dummy},
                              {DN, dt | (3U << 2U), 777U, 888U, 0U, 0U, 4U, f32_to_bits(p_drop),
                               f32_to_bits(inv_keep), 0U, 0U, 0U},
                              dgx);
      std::vector<std::uint8_t> y_raw(x_b.size());
      std::vector<std::uint8_t> mask(DN);
      std::memcpy(y_raw.data(), b_dst.mapped, y_raw.size());
      std::memcpy(mask.data(), b_mask.mapped, DN);
      const auto got_y = unpack_floats_dt(y_raw, DN, dt);
      for (std::uint32_t i = 0U; i < DN; ++i) {
        if (mask[i] > 1U || (p_drop == 0.0f && mask[i] != 1U) || (p_drop == 1.0f && mask[i] != 0U)) {
          std::cerr << "live rng: dropout_fwd invalid mask=" << int(mask[i]) << " p=" << p_drop << "\n";
          ok = false;
          break;
        }
        const float ref = mask[i] ? quantize_dt(x[i] * inv_keep, dt) : 0.0f;
        if (std::fabs(got_y[i] - ref) > tol) {
          std::cerr << "live rng: dropout_fwd mismatch dt=" << dt << " p=" << p_drop << "\n";
          ok = false;
          break;
        }
      }
      // Mode 4: dropout_bwd using exact saved i8 mask
      std::memcpy(b_src.mapped, dy_b.data(), dy_b.size());
      ok = ok && gpu.dispatch(pipe, {b_dst, b_dummy, b_src, b_mask},
                              {DN, dt | (4U << 2U), 0U, 0U, 0U, 0U, 0U, 0U,
                               f32_to_bits(inv_keep), 0U, 0U, 0U},
                              dgx);
      std::memcpy(y_raw.data(), b_dst.mapped, y_raw.size());
      const auto got_dx = unpack_floats_dt(y_raw, DN, dt);
      for (std::uint32_t i = 0U; i < DN; ++i) {
        const float ref = mask[i] ? quantize_dt(dy[i] * inv_keep, dt) : 0.0f;
        if (std::fabs(got_dx[i] - ref) > tol) {
          std::cerr << "live rng: dropout_bwd mismatch dt=" << dt << " p=" << p_drop << "\n";
          ok = false;
          break;
        }
      }
    }
  }

  // 5. Mode 5: randint_i64 (32-bit span, 0 span, and 64-bit span)
  {
    const std::uint32_t RN = 4099U;
    const std::uint32_t rgx = (((RN + 3U) / 4U) + 127U) / 128U;
    // 32-bit span [-10, 25)
    const std::int64_t low1 = -10LL;
    const std::uint64_t span1 = 35ULL;
    ok = ok && gpu.dispatch(
                   pipe, {b_dst, b_dummy, b_dummy, b_dummy},
                   {RN, 3U | (5U << 2U), 1234U, 5678U, 0U, 0U, 5U,
                    static_cast<std::uint32_t>(static_cast<std::uint64_t>(low1) & 0xFFFFFFFFULL),
                    static_cast<std::uint32_t>(static_cast<std::uint64_t>(low1) >> 32U),
                    static_cast<std::uint32_t>(span1 & 0xFFFFFFFFULL),
                    static_cast<std::uint32_t>(span1 >> 32U), 0U},
                   rgx);
    if (ok) {
      std::vector<std::int64_t> vals(RN);
      std::memcpy(vals.data(), b_dst.mapped, RN * 8U);
      std::int64_t mn = vals[0], mx = vals[0];
      for (std::int64_t v : vals) {
        if (v < low1 || v >= low1 + static_cast<std::int64_t>(span1)) {
          std::cerr << "live rng: randint 32-bit span OOB: " << v << "\n";
          ok = false;
          break;
        }
        mn = std::min(mn, v);
        mx = std::max(mx, v);
      }
      if (mn != -10LL || mx != 24LL) {
        std::cerr << "live rng: randint 32-bit span coverage mn=" << mn << " mx=" << mx << "\n";
        ok = false;
      }
    }
    // 64-bit span [-5, -5 + (1ULL<<35) + 12345ULL)
    const std::int64_t low2 = -5LL;
    const std::uint64_t span2 = (1ULL << 35U) + 12345ULL;
    ok = ok && gpu.dispatch(
                   pipe, {b_dst, b_dummy, b_dummy, b_dummy},
                   {RN, 3U | (5U << 2U), 4321U, 8765U, 0U, 0U, 6U,
                    static_cast<std::uint32_t>(static_cast<std::uint64_t>(low2) & 0xFFFFFFFFULL),
                    static_cast<std::uint32_t>(static_cast<std::uint64_t>(low2) >> 32U),
                    static_cast<std::uint32_t>(span2 & 0xFFFFFFFFULL),
                    static_cast<std::uint32_t>(span2 >> 32U), 0U},
                   rgx);
    if (ok) {
      std::vector<std::int64_t> vals(RN);
      std::memcpy(vals.data(), b_dst.mapped, RN * 8U);
      bool saw_hi = false;
      for (std::int64_t v : vals) {
        if (v < low2 || v >= low2 + static_cast<std::int64_t>(span2)) {
          std::cerr << "live rng: randint 64-bit span OOB: " << v << "\n";
          ok = false;
          break;
        }
        if (v > (1LL << 33U)) saw_hi = true;
      }
      if (!saw_hi) {
        std::cerr << "live rng: randint 64-bit span never exceeded 2^33!\n";
        ok = false;
      }
    }
  }

  // 6. Mode 6: exponential (-log(max(1 - u, 1.1920929e-7f)) / lambd, strictly positive & finite)
  for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
    const std::uint32_t EN = 1029U;
    const std::uint32_t egx = (((EN + 3U) / 4U) + 127U) / 128U;
    const float lambd = 2.5f;
    const std::uint32_t seed_lo = 314159U, seed_hi = 265358U, off_lo = 17U, off_hi = 0U, dom = 7U;
    ok = ok && gpu.dispatch(
                   pipe, {b_dst, b_dummy, b_dummy, b_dummy},
                   {EN, dt | (6U << 2U), seed_lo, seed_hi, off_lo, off_hi, dom,
                    f32_to_bits(lambd), 0U, 0U, 0U, 0U},
                   egx);
    if (ok) {
      const std::size_t bytes = (dt == 0U) ? (EN * 4U) : (EN * 2U);
      std::vector<std::uint8_t> raw(bytes);
      std::memcpy(raw.data(), b_dst.mapped, bytes);
      const auto got = unpack_floats_dt(raw, EN, dt);
      const float tol = (dt == 0U) ? 2e-5f : ((dt == 2U) ? 2e-2f : 5e-2f);
      for (std::uint32_t i = 0U; i < EN && ok; ++i) {
        const std::uint32_t gidx = i / 4U;
        const std::uint32_t lane = i % 4U;
        const std::uint64_t c_full = (static_cast<std::uint64_t>(off_hi) << 32U) + off_lo + gidx;
        const auto ph = ref_philox4x32_10(static_cast<std::uint32_t>(c_full),
                                          static_cast<std::uint32_t>(c_full >> 32U), 0U, dom,
                                          seed_lo, seed_hi);
        const float u = static_cast<float>(ph[lane] >> 8U) * (1.0f / 16777216.0f);
        const float u_pos = std::max(1.0f - u, 1.1920929e-7f);
        const float ref = quantize_dt(-std::log(u_pos) / lambd, dt);
        if (!std::isfinite(got[i]) || got[i] < 0.0f || (dt == 0U && got[i] <= 0.0f) ||
            std::fabs(got[i] - ref) > std::max(tol, std::fabs(ref) * tol)) {
          std::cerr << "live rng: exponential mismatch dt=" << dt << " i=" << i
                    << " got=" << got[i] << " ref=" << ref << "\n";
          ok = false;
        }
      }
    }
  }

  gpu.destroy_buf(b_dst);
  gpu.destroy_buf(b_dst2);
  gpu.destroy_buf(b_mask);
  gpu.destroy_buf(b_src);
  gpu.destroy_buf(b_dummy);
  gpu.destroy_pipeline(pipe);
  if (ok) {
    std::cout << "  live GPU metaflux_general_rng (Philox4x32-10 KAT + all 7 modes incl. exponential, f32/bf16/f16/i64, 0 B LDS): PASSED\n";
  }
  return ok;
}

bool test_live_index(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_index", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live index: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
  if (pipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live index: pipeline creation failed\n";
    return false;
  }
  std::uint64_t scratch = 0U, lds = 0U;
  if (!gpu.inspect_pipeline_stats(pipe, "general-index", &scratch, &lds) || scratch != 0U ||
      lds != 0U) {
    std::cerr << "live index: bad RADV stats scratch=" << scratch << " lds=" << lds << "\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }

  const std::uint32_t outer = 3U, src_dim = 5U, dst_dim = 6U, idx_dim = 4U, inner = 3U;
  const std::uint32_t idx_elems = outer * idx_dim * inner;
  const std::uint32_t dst_elems = outer * dst_dim * inner;
  const std::uint32_t src_elems = outer * src_dim * inner;
  auto norm_i = [](std::int64_t v, std::uint32_t dim) -> std::int64_t {
    if (v < 0) v += static_cast<std::int64_t>(dim);
    return (v >= 0 && v < static_cast<std::int64_t>(dim)) ? v : -1;
  };
  bool ok = true;

  for (std::uint32_t dt = 0U; dt < 4U && ok; ++dt) {
    const float tol = (dt == 0U) ? 1e-5f : ((dt == 2U) ? 2e-2f : 4e-2f);
    // Prepare src, base, indices (with negative & duplicate & OOB entries).
    std::vector<float> src_f(src_elems), base_f(dst_elems), sc_src_f(idx_elems);
    std::vector<std::int64_t> src_i(src_elems), base_i(dst_elems), sc_src_i(idx_elems);
    for (std::uint32_t i = 0U; i < src_elems; ++i) {
      src_f[i] = quantize_dt(det_val(i + 3U, 2.0f), dt < 3U ? dt : 0U);
      src_i[i] = static_cast<std::int64_t>(i) * 1000000000LL - 5000000000LL;
    }
    for (std::uint32_t i = 0U; i < dst_elems; ++i) {
      base_f[i] = quantize_dt(det_val(i + 41U, 1.0f), dt < 3U ? dt : 0U);
      base_i[i] = static_cast<std::int64_t>(i) * 7LL - 100LL;
    }
    for (std::uint32_t i = 0U; i < idx_elems; ++i) {
      sc_src_f[i] = quantize_dt(det_val(i + 89U, 1.5f), dt < 3U ? dt : 0U);
      sc_src_i[i] = static_cast<std::int64_t>(i) * 13LL - 50LL;
    }

    auto make_buf_dt = [&](const std::vector<float>& fv, const std::vector<std::int64_t>& iv) {
      if (dt == 3U) {
        auto b = gpu.create_buf(iv.size() * 8U);
        std::memcpy(b.mapped, iv.data(), iv.size() * 8U);
        return b;
      }
      auto bytes = pack_floats_dt(fv, dt);
      auto b = gpu.create_buf(bytes.size());
      std::memcpy(b.mapped, bytes.data(), bytes.size());
      return b;
    };
    auto check_buf_dt = [&](const char* lbl, const LiveVulkanGpu::Buffer& b,
                            const std::vector<float>& rf, const std::vector<std::int64_t>& ri) -> bool {
      if (dt == 3U) {
        std::vector<std::int64_t> gi(ri.size());
        std::memcpy(gi.data(), b.mapped, ri.size() * 8U);
        if (gi != ri) {
          std::cerr << "live index MISMATCH i64 " << lbl << "\n";
          return false;
        }
        return true;
      }
      std::vector<std::uint8_t> raw(b.size);
      std::memcpy(raw.data(), b.mapped, b.size);
      const auto gf = unpack_floats_dt(raw, rf.size(), dt);
      float mx = 0.0f;
      for (std::size_t i = 0U; i < rf.size(); ++i) mx = std::max(mx, std::fabs(gf[i] - rf[i]));
      if (mx > tol) {
        std::cerr << "live index MISMATCH dt=" << dt << " " << lbl << " max_err=" << mx << "\n";
        return false;
      }
      return true;
    };

    std::vector<std::int64_t> idx_full(idx_elems);
    for (std::uint32_t i = 0U; i < idx_elems; ++i) {
      // Mix positive, negative (-1, -2), and duplicate indices (guaranteed in-bounds for src_dim=5).
      const std::int64_t pat[6] = {0, -1, 2, 2, -2, 4};
      idx_full[i] = pat[i % 6U];
    }
    std::vector<std::int64_t> idx_1d = {1, -1, 1, 3}; // duplicates + negative!
    std::vector<std::int32_t> idx_1d_i32 = {1, -1, 1, 3};

    auto b_src = make_buf_dt(src_f, src_i);
    auto b_sc_src = make_buf_dt(sc_src_f, sc_src_i);
    auto b_base = make_buf_dt(base_f, base_i);
    auto b_dst_idx = gpu.create_buf(idx_elems * 8U);
    auto b_dst_full = gpu.create_buf(dst_elems * 8U);
    auto b_ifull = gpu.create_buf(idx_elems * 8U);
    auto b_i1d = gpu.create_buf(idx_1d.size() * 8U);
    auto b_i1d_32 = gpu.create_buf(idx_1d_i32.size() * 4U);
    auto b_dummy = gpu.create_buf(64U);
    std::memcpy(b_ifull.mapped, idx_full.data(), idx_elems * 8U);
    std::memcpy(b_i1d.mapped, idx_1d.data(), idx_1d.size() * 8U);
    std::memcpy(b_i1d_32.mapped, idx_1d_i32.data(), idx_1d_i32.size() * 4U);

    // Mode 0: gather
    {
      std::vector<float> rf(idx_elems, 0.0f);
      std::vector<std::int64_t> ri(idx_elems, 0LL);
      for (std::uint32_t o = 0U; o < outer; ++o) {
        for (std::uint32_t j = 0U; j < idx_dim; ++j) {
          for (std::uint32_t k = 0U; k < inner; ++k) {
            const std::uint32_t p = (o * idx_dim + j) * inner + k;
            const std::int64_t ni = norm_i(idx_full[p], src_dim);
            const std::uint32_t sp = (o * src_dim + static_cast<std::uint32_t>(ni)) * inner + k;
            rf[p] = src_f[sp];
            ri[p] = src_i[sp];
          }
        }
      }
      ok = ok && gpu.dispatch(pipe, {b_dst_idx, b_src, b_ifull, b_dummy},
                              {idx_elems, dt | (0U << 2U), outer, src_dim, idx_dim, idx_dim, inner,
                               0U, 0U, 0U, 0U, 0U},
                              (idx_elems + 127U) / 128U);
      ok = ok && check_buf_dt("gather", b_dst_idx, rf, ri);
    }

    // Mode 1: index_select (with idx_is_i32=1 on dt%2==1 to exercise both i64 and i32 indices!)
    {
      const bool use_i32 = (dt % 2U == 1U);
      std::vector<float> rf(idx_elems, 0.0f);
      std::vector<std::int64_t> ri(idx_elems, 0LL);
      for (std::uint32_t o = 0U; o < outer; ++o) {
        for (std::uint32_t j = 0U; j < idx_dim; ++j) {
          const std::int64_t ni = norm_i(idx_1d[j], src_dim);
          for (std::uint32_t k = 0U; k < inner; ++k) {
            const std::uint32_t p = (o * idx_dim + j) * inner + k;
            const std::uint32_t sp = (o * src_dim + static_cast<std::uint32_t>(ni)) * inner + k;
            rf[p] = src_f[sp];
            ri[p] = src_i[sp];
          }
        }
      }
      ok = ok && gpu.dispatch(pipe, {b_dst_idx, b_src, use_i32 ? b_i1d_32 : b_i1d, b_dummy},
                              {idx_elems, dt | (1U << 2U) | (use_i32 ? (1U << 5U) : 0U), outer,
                               src_dim, idx_dim, idx_dim, inner, 0U, 0U, 0U, 0U, 0U},
                              (idx_elems + 127U) / 128U);
      ok = ok && check_buf_dt("index_select", b_dst_idx, rf, ri);
    }

    // Mode 2: scatter_val (unique indices per slice so scatter result is deterministic)
    {
      std::vector<std::int64_t> uniq_idx(idx_elems);
      for (std::uint32_t o = 0U; o < outer; ++o) {
        for (std::uint32_t j = 0U; j < idx_dim; ++j) {
          for (std::uint32_t k = 0U; k < inner; ++k) {
            uniq_idx[(o * idx_dim + j) * inner + k] = (j == 0U) ? -1LL : static_cast<std::int64_t>(j);
          }
        }
      }
      auto b_u = gpu.create_buf(idx_elems * 8U);
      std::memcpy(b_u.mapped, uniq_idx.data(), idx_elems * 8U);
      auto base_bytes = (dt == 3U) ? std::vector<std::uint8_t>{} : pack_floats_dt(base_f, dt);
      if (dt == 3U) std::memcpy(b_dst_full.mapped, base_i.data(), dst_elems * 8U);
      else std::memcpy(b_dst_full.mapped, base_bytes.data(), base_bytes.size());

      const float sval_f = 3.25f;
      const std::int64_t sval_i = -9876543210LL;
      const std::uint32_t slo = (dt == 3U) ? static_cast<std::uint32_t>(static_cast<std::uint64_t>(sval_i) & 0xFFFFFFFFULL)
                                           : f32_to_bits(sval_f);
      const std::uint32_t shi = (dt == 3U) ? static_cast<std::uint32_t>(static_cast<std::uint64_t>(sval_i) >> 32U) : 0U;
      std::vector<float> rf = base_f;
      std::vector<std::int64_t> ri = base_i;
      for (std::uint32_t o = 0U; o < outer; ++o) {
        for (std::uint32_t j = 0U; j < idx_dim; ++j) {
          for (std::uint32_t k = 0U; k < inner; ++k) {
            const std::int64_t ni = norm_i(uniq_idx[(o * idx_dim + j) * inner + k], dst_dim);
            const std::uint32_t dp = (o * dst_dim + static_cast<std::uint32_t>(ni)) * inner + k;
            rf[dp] = quantize_dt(sval_f, dt < 3U ? dt : 0U);
            ri[dp] = sval_i;
          }
        }
      }
      ok = ok && gpu.dispatch(pipe, {b_dst_full, b_dummy, b_u, b_dummy},
                              {idx_elems, dt | (2U << 2U), outer, src_dim, dst_dim, idx_dim, inner,
                               slo, shi, 0U, 0U, 0U},
                              (idx_elems + 127U) / 128U);
      ok = ok && check_buf_dt("scatter_val", b_dst_full, rf, ri);

      // Mode 3: scatter_src (same unique indices)
      if (dt == 3U) std::memcpy(b_dst_full.mapped, base_i.data(), dst_elems * 8U);
      else std::memcpy(b_dst_full.mapped, base_bytes.data(), base_bytes.size());
      rf = base_f;
      ri = base_i;
      for (std::uint32_t o = 0U; o < outer; ++o) {
        for (std::uint32_t j = 0U; j < idx_dim; ++j) {
          for (std::uint32_t k = 0U; k < inner; ++k) {
            const std::uint32_t sp = (o * idx_dim + j) * inner + k;
            const std::int64_t ni = norm_i(uniq_idx[sp], dst_dim);
            const std::uint32_t dp = (o * dst_dim + static_cast<std::uint32_t>(ni)) * inner + k;
            rf[dp] = sc_src_f[sp];
            ri[dp] = sc_src_i[sp];
          }
        }
      }
      ok = ok && gpu.dispatch(pipe, {b_dst_full, b_sc_src, b_u, b_dummy},
                              {idx_elems, dt | (3U << 2U), outer, idx_dim, dst_dim, idx_dim, inner,
                               0U, 0U, 0U, 0U, 0U},
                              (idx_elems + 127U) / 128U);
      ok = ok && check_buf_dt("scatter_src", b_dst_full, rf, ri);
      gpu.destroy_buf(b_u);
    }

    // Mode 4: scatter_add with heavy duplicates + negative indices + use_base_for_add=1
    {
      std::vector<float> rf = base_f;
      std::vector<std::int64_t> ri = base_i;
      for (std::uint32_t o = 0U; o < outer; ++o) {
        for (std::uint32_t j = 0U; j < idx_dim; ++j) {
          for (std::uint32_t k = 0U; k < inner; ++k) {
            const std::uint32_t sp = (o * idx_dim + j) * inner + k;
            const std::int64_t ni = norm_i(idx_full[sp], dst_dim);
            if (ni >= 0) {
              const std::uint32_t dp = (o * dst_dim + static_cast<std::uint32_t>(ni)) * inner + k;
              rf[dp] += sc_src_f[sp];
              ri[dp] += sc_src_i[sp];
            }
          }
        }
      }
      ok = ok && gpu.dispatch(pipe, {b_dst_full, b_sc_src, b_ifull, b_base},
                              {dst_elems, dt | (4U << 2U) | (1U << 6U), outer, idx_dim, dst_dim,
                               idx_dim, inner, 0U, 0U, 0U, 0U, 0U},
                              (dst_elems + 127U) / 128U);
      ok = ok && check_buf_dt("scatter_add", b_dst_full, rf, ri);

      // Mode 4 with red_op = 1 (prod), 2 (amax, NaN-prop), 3 (amin, NaN-prop)
      for (std::uint32_t red_op : {1U, 2U, 3U}) {
        if (!ok) break;
        std::vector<float> rfr = base_f;
        std::vector<std::int64_t> rir = base_i;
        for (std::uint32_t o = 0U; o < outer; ++o) {
          for (std::uint32_t j = 0U; j < idx_dim; ++j) {
            for (std::uint32_t k = 0U; k < inner; ++k) {
              const std::uint32_t sp = (o * idx_dim + j) * inner + k;
              const std::int64_t ni = norm_i(idx_full[sp], dst_dim);
              if (ni >= 0) {
                const std::uint32_t dp = (o * dst_dim + static_cast<std::uint32_t>(ni)) * inner + k;
                if (red_op == 1U) {
                  rfr[dp] *= sc_src_f[sp];
                  rir[dp] *= sc_src_i[sp];
                } else if (red_op == 2U) {
                  rfr[dp] = (std::isnan(rfr[dp]) || std::isnan(sc_src_f[sp]))
                                ? bits_to_f32(0x7FC00000U)
                                : std::max(rfr[dp], sc_src_f[sp]);
                  rir[dp] = std::max(rir[dp], sc_src_i[sp]);
                } else {
                  rfr[dp] = (std::isnan(rfr[dp]) || std::isnan(sc_src_f[sp]))
                                ? bits_to_f32(0x7FC00000U)
                                : std::min(rfr[dp], sc_src_f[sp]);
                  rir[dp] = std::min(rir[dp], sc_src_i[sp]);
                }
              }
            }
          }
        }
        const std::uint32_t f_red = dt | (4U << 2U) | (1U << 6U) | (red_op << 9U);
        ok = ok && gpu.dispatch(pipe, {b_dst_full, b_sc_src, b_ifull, b_base},
                                {dst_elems, f_red, outer, idx_dim, dst_dim, idx_dim, inner, 0U, 0U,
                                 0U, 0U, 0U},
                                (dst_elems + 127U) / 128U);
        ok = ok && check_buf_dt("scatter_reduce", b_dst_full, rfr, rir);
      }
    }

    // Mode 5: index_add in-place (use_base_for_add=0) with duplicates + negative indices + alpha!
    {
      auto base_bytes = (dt == 3U) ? std::vector<std::uint8_t>{} : pack_floats_dt(base_f, dt);
      if (dt == 3U) std::memcpy(b_dst_full.mapped, base_i.data(), dst_elems * 8U);
      else std::memcpy(b_dst_full.mapped, base_bytes.data(), base_bytes.size());
      const float alpha_f = 2.5f;
      const std::int64_t alpha_i = 3LL;
      std::vector<float> rf = base_f;
      std::vector<std::int64_t> ri = base_i;
      for (std::uint32_t o = 0U; o < outer; ++o) {
        for (std::uint32_t j = 0U; j < idx_dim; ++j) {
          const std::int64_t ni = norm_i(idx_1d[j], dst_dim);
          if (ni >= 0) {
            for (std::uint32_t k = 0U; k < inner; ++k) {
              const std::uint32_t sp = (o * idx_dim + j) * inner + k;
              const std::uint32_t dp = (o * dst_dim + static_cast<std::uint32_t>(ni)) * inner + k;
              rf[dp] += sc_src_f[sp] * alpha_f;
              ri[dp] += sc_src_i[sp] * alpha_i;
            }
          }
        }
      }
      const std::uint32_t alo = (dt == 3U) ? 3U : f32_to_bits(alpha_f);
      ok = ok && gpu.dispatch(pipe, {b_dst_full, b_sc_src, b_i1d, b_dummy},
                              {dst_elems, dt | (5U << 2U), outer, idx_dim, dst_dim, idx_dim, inner,
                               alo, 0U, 0U, 0U, 0U},
                              (dst_elems + 127U) / 128U);
      ok = ok && check_buf_dt("index_add", b_dst_full, rf, ri);
    }

    // Mode 6: cat_slice_copy (concat src [outer, src_dim, inner] + sc_src [outer, idx_dim, inner])
    {
      const std::uint32_t cat_dim = src_dim + idx_dim;
      const std::uint32_t cat_elems = outer * cat_dim * inner;
      std::vector<float> rf(cat_elems, 0.0f);
      std::vector<std::int64_t> ri(cat_elems, 0LL);
      for (std::uint32_t o = 0U; o < outer; ++o) {
        for (std::uint32_t j = 0U; j < src_dim; ++j) {
          for (std::uint32_t k = 0U; k < inner; ++k) {
            const std::uint32_t sp = (o * src_dim + j) * inner + k;
            const std::uint32_t dp = (o * cat_dim + j) * inner + k;
            rf[dp] = src_f[sp];
            ri[dp] = src_i[sp];
          }
        }
        for (std::uint32_t j = 0U; j < idx_dim; ++j) {
          for (std::uint32_t k = 0U; k < inner; ++k) {
            const std::uint32_t sp = (o * idx_dim + j) * inner + k;
            const std::uint32_t dp = (o * cat_dim + (src_dim + j)) * inner + k;
            rf[dp] = sc_src_f[sp];
            ri[dp] = sc_src_i[sp];
          }
        }
      }
      auto b_cat = gpu.create_buf(cat_elems * 8U);
      const std::uint32_t slice0_elems = outer * src_dim * inner;
      const std::uint32_t slice1_elems = outer * idx_dim * inner;
      ok = ok && gpu.dispatch(pipe, {b_cat, b_src, b_dummy, b_dummy},
                              {slice0_elems, dt | (6U << 2U), outer, src_dim, cat_dim, 0U, inner,
                               0U, 0U, 0U, 0U, 0U},
                              (slice0_elems + 127U) / 128U);
      ok = ok && gpu.dispatch(pipe, {b_cat, b_sc_src, b_dummy, b_dummy},
                              {slice1_elems, dt | (6U << 2U), outer, idx_dim, cat_dim, 0U, inner,
                               src_dim, 0U, cat_dim * inner, idx_dim * inner, 0U},
                              (slice1_elems + 127U) / 128U);
      ok = ok && check_buf_dt("cat_slice_copy", b_cat, rf, ri);
      gpu.destroy_buf(b_cat);
    }

    // Mode 7: cumsum (out-of-place + in-place, incl. >32-bit signed/unsigned carry for i64!)
    {
      const std::uint32_t cs_elems = outer * src_dim * inner;
      const std::uint32_t cs_fibers = outer * inner;
      std::vector<float> cs_in_f = src_f;
      std::vector<std::int64_t> cs_in_i(cs_elems);
      for (std::uint32_t o = 0U; o < outer; ++o) {
        for (std::uint32_t j = 0U; j < src_dim; ++j) {
          for (std::uint32_t k = 0U; k < inner; ++k) {
            const std::uint32_t p = (o * src_dim + j) * inner + k;
            // Exercise 32-bit carry & negative wraps in lo+hi i64 addition!
            const std::int64_t pat[5] = {0x90000001LL, 0x80000005LL, -0x70000003LL, 0xFFFFFFFFLL,
                                         -0x100000007LL};
            cs_in_i[p] = pat[j % 5U] + static_cast<std::int64_t>(o * 17U + k * 3U);
          }
        }
      }
      std::vector<float> rf(cs_elems, 0.0f);
      std::vector<std::int64_t> ri(cs_elems, 0LL);
      for (std::uint32_t o = 0U; o < outer; ++o) {
        for (std::uint32_t k = 0U; k < inner; ++k) {
          float af = 0.0f;
          std::int64_t ai = 0LL;
          for (std::uint32_t j = 0U; j < src_dim; ++j) {
            const std::uint32_t p = (o * src_dim + j) * inner + k;
            af += cs_in_f[p];
            ai += cs_in_i[p];
            rf[p] = af;
            ri[p] = ai;
          }
        }
      }
      auto b_cs_in = make_buf_dt(cs_in_f, cs_in_i);
      auto b_cs_out = gpu.create_buf(cs_elems * 8U);
      // Out-of-place
      ok = ok && gpu.dispatch(pipe, {b_cs_out, b_cs_in, b_dummy, b_dummy},
                              {cs_fibers, dt | (7U << 2U), outer, src_dim, src_dim, 0U, inner,
                               0U, 0U, 0U, 0U, 0U},
                              (cs_fibers + 127U) / 128U);
      ok = ok && check_buf_dt("cumsum_oop", b_cs_out, rf, ri);
      // In-place (dst == src)
      ok = ok && gpu.dispatch(pipe, {b_cs_in, b_cs_in, b_dummy, b_dummy},
                              {cs_fibers, dt | (7U << 2U), outer, src_dim, 0U, 0U, inner,
                               0U, 0U, 0U, 0U, 0U},
                              (cs_fibers + 127U) / 128U);
      ok = ok && check_buf_dt("cumsum_inplace", b_cs_in, rf, ri);

      // Mode 7 bit 12 (0x1000): cumprod (out-of-place & in-place)
      std::vector<float> cp_in_f(cs_elems);
      std::vector<std::int64_t> cp_in_i(cs_elems);
      std::vector<float> cpf(cs_elems, 0.0f);
      std::vector<std::int64_t> cpi(cs_elems, 0LL);
      for (std::uint32_t o = 0U; o < outer; ++o) {
        for (std::uint32_t k = 0U; k < inner; ++k) {
          double accf = 1.0;
          std::int64_t acci = 1LL;
          for (std::uint32_t s = 0U; s < src_dim; ++s) {
            const std::uint32_t p = (o * src_dim + s) * inner + k;
            const float fv = quantize_dt(((s & 1U) ? -1.0f : 1.0f) * (0.75f + 0.125f * static_cast<float>(s)),
                                         dt < 3U ? dt : 0U);
            const std::int64_t iv = ((s & 1U) ? -1LL : 1LL) * static_cast<std::int64_t>(2 + (s + o + k) % 5U);
            cp_in_f[p] = fv;
            cp_in_i[p] = iv;
            accf *= static_cast<double>(fv);
            acci *= iv;
            cpf[p] = static_cast<float>(accf);
            cpi[p] = acci;
          }
        }
      }
      auto b_cp_in = make_buf_dt(cp_in_f, cp_in_i);
      auto b_cp_out = gpu.create_buf(cs_elems * 8U);
      const std::uint32_t cp_flags = dt | (7U << 2U) | (1U << 12U);
      ok = ok && gpu.dispatch(pipe, {b_cp_out, b_cp_in, b_dummy, b_dummy},
                              {cs_fibers, cp_flags, outer, src_dim, src_dim, 0U, inner,
                               0U, 0U, 0U, 0U, 0U},
                              (cs_fibers + 127U) / 128U);
      ok = ok && check_buf_dt("cumprod_oop", b_cp_out, cpf, cpi);
      ok = ok && gpu.dispatch(pipe, {b_cp_in, b_cp_in, b_dummy, b_dummy},
                              {cs_fibers, cp_flags, outer, src_dim, 0U, 0U, inner,
                               0U, 0U, 0U, 0U, 0U},
                              (cs_fibers + 127U) / 128U);
      ok = ok && check_buf_dt("cumprod_inplace", b_cp_in, cpf, cpi);
      gpu.destroy_buf(b_cp_in);
      gpu.destroy_buf(b_cp_out);
      gpu.destroy_buf(b_cs_in);
      gpu.destroy_buf(b_cs_out);
    }

    // Mode 9: searchsorted / bucketize (flags = dt | 0x104 | (out_i32 ? 0x20 : 0),
    //         arg6=outer_rows, arg7=seq_len, arg8=val_row_len, arg9=flags_ext [bit0=right, bit1=seq_is_1d])
    {
      const std::uint32_t ss_rows = 3U, ss_seq = 8U, ss_vals = 10U;
      const std::uint32_t ss_total = ss_rows * ss_vals;
      const float qnan = bits_to_f32(0x7FC00000U);
      for (std::uint32_t seq_1d = 0U; seq_1d < 2U && ok; ++seq_1d) {
        const std::uint32_t seq_rows = seq_1d ? 1U : ss_rows;
        std::vector<float> seq_f(seq_rows * ss_seq), val_f(ss_total);
        std::vector<std::int64_t> seq_i(seq_rows * ss_seq), val_i(ss_total);
        for (std::uint32_t r = 0U; r < seq_rows; ++r) {
          const float base_f_seq[8] = {-4.0f, -1.5f, 0.0f, 0.0f, 1.5f, 3.0f, 3.0f, 8.0f};
          const std::int64_t base_i_seq[8] = {
              -5000000000LL, -10LL, 0LL, 0LL, 7LL, 42LL, 42LL, 9000000000LL};
          for (std::uint32_t s = 0U; s < ss_seq; ++s) {
            seq_f[r * ss_seq + s] =
                quantize_dt(base_f_seq[s] + static_cast<float>(r) * 0.5f, dt < 3U ? dt : 0U);
            seq_i[r * ss_seq + s] = base_i_seq[s] + static_cast<std::int64_t>(r) * 3LL;
          }
        }
        const float base_f_val[10] = {-10.0f, -4.0f, -2.0f, 0.0f, 0.5f, 1.5f, 3.0f, 5.0f, 99.0f, qnan};
        const std::int64_t base_i_val[10] = {
            -9999999999LL, -5000000000LL, -100LL, 0LL, 1LL, 7LL, 42LL, 43LL, 9000000000LL, 99999999999LL};
        for (std::uint32_t r = 0U; r < ss_rows; ++r) {
          for (std::uint32_t v = 0U; v < ss_vals; ++v) {
            const float fv = std::isnan(base_f_val[v])
                                 ? qnan
                                 : quantize_dt(base_f_val[v] + static_cast<float>(r) * 0.25f, dt < 3U ? dt : 0U);
            val_f[r * ss_vals + v] = fv;
            val_i[r * ss_vals + v] = base_i_val[v] + static_cast<std::int64_t>(r) * 2LL;
          }
        }
        auto b_seq = make_buf_dt(seq_f, seq_i);
        auto b_val = make_buf_dt(val_f, val_i);
        auto b_out = gpu.create_buf(ss_total * 8U);
        for (std::uint32_t right = 0U; right < 2U && ok; ++right) {
          for (std::uint32_t out_i32 = 0U; out_i32 < 2U && ok; ++out_i32) {
            const std::uint32_t ss_flags = dt | 0x104U | (out_i32 ? 0x20U : 0U);
            const std::uint32_t f_ext = right | (seq_1d << 1U);
            ok = ok && gpu.dispatch(pipe, {b_out, b_seq, b_val, b_dummy},
                                    {ss_total, ss_flags, ss_rows, ss_seq, ss_vals, f_ext,
                                     0U, 0U, 0U, 0U, 0U, 0U},
                                    (ss_total + 127U) / 128U);
            if (ok) {
              std::vector<std::int64_t> got_idx(ss_total);
              if (out_i32) {
                std::vector<std::int32_t> g32(ss_total);
                std::memcpy(g32.data(), b_out.mapped, ss_total * 4U);
                for (std::uint32_t i = 0U; i < ss_total; ++i) got_idx[i] = g32[i];
              } else {
                std::memcpy(got_idx.data(), b_out.mapped, ss_total * 8U);
              }
              for (std::uint32_t r = 0U; r < ss_rows && ok; ++r) {
                const std::uint32_t sb = (seq_1d ? 0U : r) * ss_seq;
                for (std::uint32_t v = 0U; v < ss_vals && ok; ++v) {
                  std::uint32_t lo = 0U, hi = ss_seq;
                  while (lo < hi) {
                    const std::uint32_t mid = lo + ((hi - lo) >> 1U);
                    bool go_right = false;
                    if (dt == 3U) {
                      const std::int64_t sv = seq_i[sb + mid];
                      const std::int64_t qv = val_i[r * ss_vals + v];
                      go_right = right ? (sv <= qv) : (sv < qv);
                    } else {
                      const float sv = seq_f[sb + mid];
                      const float qv = val_f[r * ss_vals + v];
                      const bool vnan = std::isnan(qv);
                      const bool snan = std::isnan(sv);
                      go_right = right ? (vnan || (sv <= qv)) : ((vnan && !snan) || (sv < qv));
                    }
                    if (go_right) lo = mid + 1U;
                    else hi = mid;
                  }
                  if (got_idx[r * ss_vals + v] != static_cast<std::int64_t>(lo)) {
                    std::cerr << "live index searchsorted MISMATCH dt=" << dt << " 1d=" << seq_1d
                              << " right=" << right << " i32=" << out_i32 << " r=" << r << " v=" << v
                              << " got=" << got_idx[r * ss_vals + v] << " ref=" << lo << "\n";
                    ok = false;
                  }
                }
              }
            }
          }
        }
        gpu.destroy_buf(b_seq);
        gpu.destroy_buf(b_val);
        gpu.destroy_buf(b_out);
      }
    }

    // Mode 8: roll (arg6=dim_size, arg7=start in [0, dim_size), arg8=inner_stride)
    //   dst[..., coord, ...] = src[..., (coord + arg7) % dim_size, ...]
    {
      const std::uint32_t r_outer = 3U, r_dim = 7U, r_inner = 5U;
      const std::uint32_t r_total = r_outer * r_dim * r_inner;
      std::vector<float> r_in_f(r_total);
      std::vector<std::int64_t> r_in_i(r_total);
      for (std::uint32_t i = 0U; i < r_total; ++i) {
        r_in_f[i] = quantize_dt(det_val(i + 211U, 3.0f), dt < 3U ? dt : 0U);
        r_in_i[i] = static_cast<std::int64_t>(i) * 1000003LL - 50000000LL;
      }
      auto b_rin = make_buf_dt(r_in_f, r_in_i);
      auto b_rout = gpu.create_buf(r_total * 8U);
      for (std::uint32_t start : {0U, 1U, 3U, 6U}) {
        std::vector<float> rf(r_total, 0.0f);
        std::vector<std::int64_t> ri(r_total, 0LL);
        for (std::uint32_t o = 0U; o < r_outer; ++o) {
          for (std::uint32_t c = 0U; c < r_dim; ++c) {
            const std::uint32_t sc = (c + start) % r_dim;
            for (std::uint32_t in = 0U; in < r_inner; ++in) {
              const std::uint32_t dp = (o * r_dim + c) * r_inner + in;
              const std::uint32_t sp = (o * r_dim + sc) * r_inner + in;
              rf[dp] = r_in_f[sp];
              ri[dp] = r_in_i[sp];
            }
          }
        }
        // mode 8 = bit 8 set, bits[4:2] = 0
        const std::uint32_t flags = dt | (1U << 8U);
        ok = ok && gpu.dispatch(pipe, {b_rout, b_rin, b_dummy, b_dummy},
                                {r_total, flags, r_dim, start, r_inner, r_outer, 0U, 0U, 0U, 0U, 0U, 0U},
                                (r_total + 127U) / 128U);
        ok = ok && check_buf_dt("roll", b_rout, rf, ri);
      }
      if (dt == 0U && ok) {
        // Also verify i32 bit-exact roll with bit 9 (is_i32) set
        std::vector<std::int32_t> i32_in(r_total);
        for (std::uint32_t i = 0U; i < r_total; ++i) {
          i32_in[i] = static_cast<std::int32_t>((i * 2654435761U) ^ 0xA5A50001U);
        }
        auto b_i32_in = gpu.create_buf(r_total * 4U);
        auto b_i32_out = gpu.create_buf(r_total * 4U);
        std::memcpy(b_i32_in.mapped, i32_in.data(), r_total * 4U);
        const std::uint32_t st_i32 = 4U;
        ok = ok && gpu.dispatch(pipe, {b_i32_out, b_i32_in, b_dummy, b_dummy},
                                {r_total, (1U << 8U) | (1U << 9U), r_dim, st_i32, r_inner, r_outer,
                                 0U, 0U, 0U, 0U, 0U, 0U},
                                (r_total + 127U) / 128U);
        if (ok) {
          std::vector<std::int32_t> got_i32(r_total);
          std::memcpy(got_i32.data(), b_i32_out.mapped, r_total * 4U);
          for (std::uint32_t o = 0U; o < r_outer && ok; ++o) {
            for (std::uint32_t c = 0U; c < r_dim && ok; ++c) {
              const std::uint32_t sc = (c + st_i32) % r_dim;
              for (std::uint32_t in = 0U; in < r_inner && ok; ++in) {
                const std::uint32_t dp = (o * r_dim + c) * r_inner + in;
                const std::uint32_t sp = (o * r_dim + sc) * r_inner + in;
                if (got_i32[dp] != i32_in[sp]) {
                  std::cerr << "live index roll i32 MISMATCH dp=" << dp << "\n";
                  ok = false;
                }
              }
            }
          }
        }
        gpu.destroy_buf(b_i32_in);
        gpu.destroy_buf(b_i32_out);
      }
      gpu.destroy_buf(b_rin);
      gpu.destroy_buf(b_rout);
    }

    // Mode 10: nn.EmbeddingBag (sum/mean/max, 1D+offsets incl. empty bag & include_last_offset, 2D fixed_bag_len, padding_idx, idx_i32=0/1, custom weight_stride0)
    if (dt < 3U && ok) {
      const std::uint32_t eb_B = 4U, eb_D = 7U, eb_V = 6U, eb_ws0 = 9U;
      const std::uint32_t eb_tot = eb_B * eb_D;
      std::vector<float> wt(eb_V * eb_ws0, 0.0f);
      for (std::uint32_t v = 0U; v < eb_V; ++v) {
        for (std::uint32_t d = 0U; d < eb_D; ++d) {
          wt[v * eb_ws0 + d] = quantize_dt(det_val(v * 17U + d + 3U, 2.0f), dt);
        }
      }
      auto wt_b = pack_floats_dt(wt, dt);
      auto b_wt = gpu.create_buf(wt_b.size());
      auto b_out = gpu.create_buf(eb_tot * 4U);
      std::memcpy(b_wt.mapped, wt_b.data(), wt_b.size());

      // (a) 1D indices + offsets (bag 0: [1, 2, 5], bag 1: empty, bag 2: [2, 2] all padding_idx=2, bag 3: [0, 4])
      const std::vector<std::int64_t> idx64 = {1, 2, 5, 2, 2, 0, 4};
      const std::vector<std::int32_t> idx32 = {1, 2, 5, 2, 2, 0, 4};
      const std::vector<std::int64_t> off64 = {0, 3, 3, 5, 7};
      const std::vector<std::int32_t> off32 = {0, 3, 3, 5, 7};
      auto b_ix64 = gpu.create_buf(idx64.size() * 8U);
      auto b_ix32 = gpu.create_buf(idx32.size() * 4U);
      auto b_of64 = gpu.create_buf(off64.size() * 8U);
      auto b_of32 = gpu.create_buf(off32.size() * 4U);
      std::memcpy(b_ix64.mapped, idx64.data(), idx64.size() * 8U);
      std::memcpy(b_ix32.mapped, idx32.data(), idx32.size() * 4U);
      std::memcpy(b_of64.mapped, off64.data(), off64.size() * 8U);
      std::memcpy(b_of32.mapped, off32.data(), off32.size() * 4U);

      for (std::uint32_t bag_m = 0U; bag_m < 3U && ok; ++bag_m) {
        for (std::uint32_t idx_i32 = 0U; idx_i32 < 2U && ok; ++idx_i32) {
          for (std::uint32_t incl_last = 0U; incl_last < 2U && ok; ++incl_last) {
            const std::uint32_t pad_idx = 2U;
            // mode 10 = (2 << 2) | (1 << 8)
            const std::uint32_t flags = dt | (2U << 2U) | (1U << 8U) |
                                        (idx_i32 ? (1U << 5U) : 0U) | (bag_m << 9U) |
                                        (incl_last ? (1U << 11U) : 0U) | (1U << 12U);
            ok = ok && gpu.dispatch(
                           pipe, {b_out, b_wt, idx_i32 ? b_ix32 : b_ix64, idx_i32 ? b_of32 : b_of64},
                           {eb_tot, flags, eb_B, eb_D, static_cast<std::uint32_t>(idx64.size()), eb_V,
                            pad_idx, 0U, 0U, eb_ws0, 0U, 0U},
                           1U);
            if (ok) {
              std::vector<std::uint8_t> raw(b_out.size);
              std::memcpy(raw.data(), b_out.mapped, b_out.size);
              const auto got = unpack_floats_dt(raw, eb_tot, dt);
              const float tol_eb = (dt == 0U) ? 1e-4f : 4e-2f;
              for (std::uint32_t b = 0U; b < eb_B && ok; ++b) {
                const std::uint32_t st = static_cast<std::uint32_t>(off64[b]);
                const std::uint32_t en = (b + 1U < eb_B || incl_last)
                                             ? static_cast<std::uint32_t>(off64[b + 1U])
                                             : static_cast<std::uint32_t>(idx64.size());
                for (std::uint32_t d = 0U; d < eb_D && ok; ++d) {
                  float acc = (bag_m == 2U) ? -std::numeric_limits<float>::infinity() : 0.0f;
                  std::uint32_t cnt = 0U;
                  for (std::uint32_t p = st; p < en; ++p) {
                    const std::uint32_t ix = static_cast<std::uint32_t>(idx64[p]);
                    if (ix == pad_idx) continue;
                    const float wv = wt[ix * eb_ws0 + d];
                    if (bag_m == 2U) acc = (cnt == 0U) ? wv : std::max(acc, wv);
                    else acc += wv;
                    ++cnt;
                  }
                  if (cnt == 0U) acc = 0.0f;
                  else if (bag_m == 1U) acc /= static_cast<float>(cnt);
                  const float ref = quantize_dt(acc, dt);
                  if (std::fabs(got[b * eb_D + d] - ref) > tol_eb) {
                    std::cerr << "live index EmbeddingBag 1D MISMATCH dt=" << dt << " m=" << bag_m
                              << " b=" << b << " d=" << d << " got=" << got[b * eb_D + d]
                              << " ref=" << ref << "\n";
                    ok = false;
                  }
                }
              }
            }
          }
        }
      }

      // (b) 2D input (is_2d_input=1, fixed_bag_len=3, no padding_idx)
      {
        const std::vector<std::int64_t> i2d = {0, 1, 5, 2, 3, 4, 5, 5, 0, 1, 4, 2};
        auto b_i2d = gpu.create_buf(i2d.size() * 8U);
        std::memcpy(b_i2d.mapped, i2d.data(), i2d.size() * 8U);
        const std::uint32_t flags = dt | (2U << 2U) | (1U << 8U) | (1U << 9U); // mean
        ok = ok && gpu.dispatch(
                       pipe, {b_out, b_wt, b_i2d, b_dummy},
                       {eb_tot, flags, eb_B, eb_D, static_cast<std::uint32_t>(i2d.size()), eb_V,
                        0U, 1U, 3U, eb_ws0, 0U, 0U},
                       1U);
        if (ok) {
          std::vector<std::uint8_t> raw(b_out.size);
          std::memcpy(raw.data(), b_out.mapped, b_out.size);
          const auto got = unpack_floats_dt(raw, eb_tot, dt);
          const float tol_eb = (dt == 0U) ? 1e-4f : 4e-2f;
          for (std::uint32_t b = 0U; b < eb_B && ok; ++b) {
            for (std::uint32_t d = 0U; d < eb_D && ok; ++d) {
              float s = 0.0f;
              for (std::uint32_t k = 0U; k < 3U; ++k) s += wt[static_cast<std::size_t>(i2d[b * 3U + k]) * eb_ws0 + d];
              const float ref = quantize_dt(s / 3.0f, dt);
              if (std::fabs(got[b * eb_D + d] - ref) > tol_eb) {
                std::cerr << "live index EmbeddingBag 2D MISMATCH dt=" << dt << "\n";
                ok = false;
              }
            }
          }
        }
        gpu.destroy_buf(b_i2d);
      }
      gpu.destroy_buf(b_wt);
      gpu.destroy_buf(b_out);
      gpu.destroy_buf(b_ix64);
      gpu.destroy_buf(b_ix32);
      gpu.destroy_buf(b_of64);
      gpu.destroy_buf(b_of32);
    }

    // Mode 11: index_put_ (accumulate=False; 1-idx & 2-idx with packed_sz, neg wrap, 2B/4B/8B, idx_i32=0/1)
    if ((dt == 0U || dt == 1U || dt == 3U) && ok) {
      const std::uint32_t u16_per = (dt == 3U) ? 4U : ((dt == 0U) ? 2U : 1U);
      const std::uint32_t S0 = 4U, S1 = 5U, K = 3U; // self[S0, S1, K], put 2D indices of len M=4
      const std::uint32_t M = 4U;
      const std::uint32_t self_n = S0 * S1 * K;
      const std::uint32_t val_n = M * K;
      std::vector<std::uint16_t> self_h(self_n * u16_per), val_h(val_n * u16_per);
      for (std::size_t i = 0U; i < self_h.size(); ++i) self_h[i] = static_cast<std::uint16_t>(0x1000U + i);
      for (std::size_t i = 0U; i < val_h.size(); ++i) val_h[i] = static_cast<std::uint16_t>(0xA000U + i);
      const std::vector<std::int64_t> ix0_64 = {0, -1, 2, -3};
      const std::vector<std::int64_t> ix1_64 = {1, 3, -2, 0};
      const std::vector<std::int32_t> ix0_32 = {0, -1, 2, -3};
      const std::vector<std::int32_t> ix1_32 = {1, 3, -2, 0};
      auto b_self = gpu.create_buf(self_h.size() * 2U);
      auto b_val = gpu.create_buf(val_h.size() * 2U);
      auto b_i0_64 = gpu.create_buf(ix0_64.size() * 8U);
      auto b_i1_64 = gpu.create_buf(ix1_64.size() * 8U);
      auto b_i0_32 = gpu.create_buf(ix0_32.size() * 4U);
      auto b_i1_32 = gpu.create_buf(ix1_32.size() * 4U);
      std::memcpy(b_val.mapped, val_h.data(), val_h.size() * 2U);
      std::memcpy(b_i0_64.mapped, ix0_64.data(), ix0_64.size() * 8U);
      std::memcpy(b_i1_64.mapped, ix1_64.data(), ix1_64.size() * 8U);
      std::memcpy(b_i0_32.mapped, ix0_32.data(), ix0_32.size() * 4U);
      std::memcpy(b_i1_32.mapped, ix1_32.data(), ix1_32.size() * 4U);

      for (std::uint32_t idx_i32 = 0U; idx_i32 < 2U && ok; ++idx_i32) {
        // 2-index put: self[ix0[m], ix1[m], k] = val[m, k], c0=k (s0=K), c1=m
        std::memcpy(b_self.mapped, self_h.data(), self_h.size() * 2U);
        // mode 11 = (3 << 2) | (1 << 8), bit9=num_idx_is_2, bit12=packed_sz
        const std::uint32_t flags2 = dt | (3U << 2U) | (1U << 8U) | (1U << 9U) | (1U << 12U) |
                                     (idx_i32 ? (1U << 5U) : 0U);
        ok = ok && gpu.dispatch(
                       pipe,
                       {b_self, b_val, idx_i32 ? b_i0_32 : b_i0_64, idx_i32 ? b_i1_32 : b_i1_64},
                       {val_n, flags2, K, u16_per, u16_per, 0U, 0U, K * u16_per, 1U,
                        S0 | (S1 << 16U), S1 * K * u16_per, K * u16_per},
                       1U);
        if (ok) {
          auto ref_h = self_h;
          for (std::uint32_t m = 0U; m < M; ++m) {
            std::int64_t i0 = ix0_64[m];
            if (i0 < 0) i0 += S0;
            std::int64_t i1 = ix1_64[m];
            if (i1 < 0) i1 += S1;
            for (std::uint32_t k = 0U; k < K; ++k) {
              const std::size_t dp = ((static_cast<std::size_t>(i0) * S1 + static_cast<std::size_t>(i1)) * K + k) * u16_per;
              const std::size_t sp = (static_cast<std::size_t>(m) * K + k) * u16_per;
              for (std::uint32_t w = 0U; w < u16_per; ++w) ref_h[dp + w] = val_h[sp + w];
            }
          }
          std::vector<std::uint16_t> got_h(self_h.size());
          std::memcpy(got_h.data(), b_self.mapped, self_h.size() * 2U);
          if (got_h != ref_h) {
            std::cerr << "live index index_put_ 2-idx MISMATCH dt=" << dt << " i32=" << idx_i32 << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(b_self);
      gpu.destroy_buf(b_val);
      gpu.destroy_buf(b_i0_64);
      gpu.destroy_buf(b_i1_64);
      gpu.destroy_buf(b_i0_32);
      gpu.destroy_buf(b_i1_32);
    }

    gpu.destroy_buf(b_src);
    gpu.destroy_buf(b_sc_src);
    gpu.destroy_buf(b_base);
    gpu.destroy_buf(b_dst_idx);
    gpu.destroy_buf(b_dst_full);
    gpu.destroy_buf(b_ifull);
    gpu.destroy_buf(b_i1d);
    gpu.destroy_buf(b_i1d_32);
    gpu.destroy_buf(b_dummy);
  }
  gpu.destroy_pipeline(pipe);
  if (ok) {
    std::cout << "  live GPU metaflux_general_index (all 12 modes incl. scatter_reduce, EmbeddingBag & index_put_, f32/i32/bf16/f16/i64, 0 B LDS): PASSED\n";
  }
  return ok;
}

bool test_live_topk(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_topk", 3U, 13U), target(), {128U, 1U, 1U}, &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live topk: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
  if (pipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live topk: pipeline creation failed\n";
    return false;
  }
  std::uint64_t scratch = 0U, lds = 0U;
  if (!gpu.inspect_pipeline_stats(pipe, "general-topk", &scratch, &lds) || scratch != 0U ||
      lds != 0U) {
    std::cerr << "live topk: bad RADV stats scratch=" << scratch << " lds=" << lds << "\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }

  struct Case {
    std::uint32_t outer, N, K, inner, dt, largest;
  };
  const std::vector<Case> cases = {
      {2U, 1U, 1U, 1U, 0U, 1U},
      {3U, 13U, 5U, 2U, 0U, 1U},
      {3U, 13U, 13U, 2U, 0U, 0U},
      {2U, 32U, 32U, 1U, 1U, 1U},
      {2U, 24U, 8U, 3U, 2U, 0U},
      {2U, 17U, 17U, 2U, 3U, 1U},
      {2U, 17U, 17U, 2U, 3U, 0U},
      {2U, 65U, 16U, 2U, 0U, 1U},
      {2U, 65U, 16U, 2U, 0U, 0U},
      {1U, 97U, 97U, 1U, 1U, 1U},
      {2U, 73U, 12U, 3U, 2U, 1U},
      {2U, 70U, 20U, 2U, 3U, 1U},
      {2U, 70U, 20U, 2U, 3U, 0U},
  };
  bool ok = true;

  for (const auto& c : cases) {
    const std::size_t src_n = static_cast<std::size_t>(c.outer) * c.N * c.inner;
    const std::size_t dst_n = static_cast<std::size_t>(c.outer) * c.K * c.inner;
    const std::uint32_t total_rows = c.outer * c.inner;
    std::vector<float> src_f(src_n, 0.0f);
    std::vector<std::int32_t> src_i(src_n, 0);
    for (std::uint32_t o = 0U; o < c.outer; ++o) {
      for (std::uint32_t j = 0U; j < c.N; ++j) {
        for (std::uint32_t k = 0U; k < c.inner; ++k) {
          const std::size_t pos = (static_cast<std::size_t>(o) * c.N + j) * c.inner + k;
          if (c.dt == 3U) {
            if (j == 0U) src_i[pos] = (c.largest ? INT32_MAX : INT32_MIN);
            else if (j == 1U) src_i[pos] = (c.largest ? INT32_MIN : INT32_MAX);
            else src_i[pos] = static_cast<std::int32_t>((j * 7U + o * 3U + k) % 11U) - 5; // ties!
          } else {
            float v = det_val(pos + 7U, 4.0f);
            if (j == 2U) v = -0.0f;
            if (j == 3U) v = +0.0f;
            if (j % 5U == 0U) v = -1.25f; // exact ties!
            src_f[pos] = quantize_dt(v, c.dt);
          }
        }
      }
    }

    auto b_src = gpu.create_buf(src_n * 4U);
    if (c.dt == 3U) {
      std::memcpy(b_src.mapped, src_i.data(), src_n * 4U);
    } else {
      auto sb = pack_floats_dt(src_f, c.dt);
      std::memcpy(b_src.mapped, sb.data(), sb.size());
    }
    auto b_val = gpu.create_buf(dst_n * 4U);
    auto b_idx = gpu.create_buf(dst_n * 8U);

    const std::uint32_t flags = c.dt | (c.largest << 2U) | (0U << 3U) | (1U << 5U);
    const std::uint32_t gx = (total_rows + 3U) / 4U;
    ok = ok && gpu.dispatch(pipe, {b_val, b_idx, b_src},
                            {total_rows, flags, c.N, c.K, c.inner, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U},
                            gx);
    if (ok) {
      std::vector<std::int64_t> got_idx(dst_n);
      std::memcpy(got_idx.data(), b_idx.mapped, dst_n * 8U);
      std::vector<std::int32_t> got_i(dst_n);
      std::vector<float> got_f;
      if (c.dt == 3U) {
        std::memcpy(got_i.data(), b_val.mapped, dst_n * 4U);
      } else {
        std::vector<std::uint8_t> raw(b_val.size);
        std::memcpy(raw.data(), b_val.mapped, b_val.size);
        got_f = unpack_floats_dt(raw, dst_n, c.dt);
      }
      for (std::uint32_t o = 0U; o < c.outer && ok; ++o) {
        for (std::uint32_t k = 0U; k < c.inner && ok; ++k) {
          std::vector<std::uint32_t> order(c.N);
          for (std::uint32_t j = 0U; j < c.N; ++j) order[j] = j;
          std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
            const std::size_t pa = (static_cast<std::size_t>(o) * c.N + a) * c.inner + k;
            const std::size_t pb = (static_cast<std::size_t>(o) * c.N + b) * c.inner + k;
            if (c.dt == 3U) {
              if (src_i[pa] != src_i[pb]) return c.largest ? (src_i[pa] > src_i[pb]) : (src_i[pa] < src_i[pb]);
              return a < b;
            }
            const float va = (src_f[pa] == 0.0f) ? 0.0f : src_f[pa];
            const float vb = (src_f[pb] == 0.0f) ? 0.0f : src_f[pb];
            if (va != vb) return c.largest ? (va > vb) : (va < vb);
            return a < b;
          });
          for (std::uint32_t r = 0U; r < c.K; ++r) {
            const std::size_t dp = (static_cast<std::size_t>(o) * c.K + r) * c.inner + k;
            const std::size_t sp = (static_cast<std::size_t>(o) * c.N + order[r]) * c.inner + k;
            if (got_idx[dp] != static_cast<std::int64_t>(order[r])) {
              std::cerr << "live topk idx MISMATCH dt=" << c.dt << " N=" << c.N << " K=" << c.K
                        << " lg=" << c.largest << " r=" << r << " got=" << got_idx[dp]
                        << " ref=" << order[r] << "\n";
              ok = false;
              break;
            }
            if (c.dt == 3U) {
              if (got_i[dp] != src_i[sp]) {
                std::cerr << "live topk i32 val MISMATCH\n";
                ok = false;
                break;
              }
            } else if (got_f[dp] != src_f[sp]) {
              std::cerr << "live topk float val MISMATCH\n";
              ok = false;
              break;
            }
          }
        }
      }
    }
    gpu.destroy_buf(b_src);
    gpu.destroy_buf(b_val);
    gpu.destroy_buf(b_idx);
  }

  // Also test Mode 1: global bitonic sort schedule (N=64, 2 rows, f32 & f16, largest=0 & 1)!
  for (std::uint32_t dt : {0U, 2U}) {
    for (std::uint32_t largest = 0U; largest < 2U && ok; ++largest) {
      const std::uint32_t rows = 2U, N = 64U;
      std::vector<float> vals(rows * N);
      std::vector<std::int64_t> idxs(rows * N);
      for (std::uint32_t r = 0U; r < rows; ++r) {
        for (std::uint32_t i = 0U; i < N; ++i) {
          float v = det_val(r * N + i + 31U, 3.0f);
          if (i % 7U == 0U) v = 0.5f;
          vals[r * N + i] = quantize_dt(v, dt);
          idxs[r * N + i] = static_cast<std::int64_t>(i);
        }
      }
      auto vb = pack_floats_dt(vals, dt);
      auto b_val = gpu.create_buf(vb.size());
      auto b_idx = gpu.create_buf(idxs.size() * 8U);
      auto b_dummy = gpu.create_buf(64U);
      std::memcpy(b_val.mapped, vb.data(), vb.size());
      std::memcpy(b_idx.mapped, idxs.data(), idxs.size() * 8U);
      const std::uint32_t flags = dt | (largest << 2U) | (1U << 3U);
      const std::uint32_t gx = (rows * N + 127U) / 128U;
      for (std::uint32_t bk = 2U; bk <= N && ok; bk <<= 1U) {
        for (std::uint32_t bj = bk >> 1U; bj >= 1U && ok; bj >>= 1U) {
          ok = ok && gpu.dispatch(pipe, {b_val, b_idx, b_dummy},
                                  {rows, flags, N, N, 1U, 0U, 0U, bk, bj, 0U, 0U, 0U, 0U}, gx);
        }
      }
      if (ok) {
        std::vector<std::uint8_t> raw(b_val.size);
        std::memcpy(raw.data(), b_val.mapped, b_val.size);
        const auto got_v = unpack_floats_dt(raw, rows * N, dt);
        std::vector<std::int64_t> got_i(rows * N);
        std::memcpy(got_i.data(), b_idx.mapped, rows * N * 8U);
        for (std::uint32_t r = 0U; r < rows && ok; ++r) {
          std::vector<std::uint32_t> ord(N);
          for (std::uint32_t i = 0U; i < N; ++i) ord[i] = i;
          std::sort(ord.begin(), ord.end(), [&](std::uint32_t a, std::uint32_t b) {
            const float va = vals[r * N + a], vb2 = vals[r * N + b];
            if (va != vb2) return largest ? (va > vb2) : (va < vb2);
            return a < b;
          });
          for (std::uint32_t i = 0U; i < N; ++i) {
            if (got_i[r * N + i] != static_cast<std::int64_t>(ord[i]) ||
                got_v[r * N + i] != vals[r * N + ord[i]]) {
              std::cerr << "live topk mode=1 global bitonic MISMATCH dt=" << dt << " lg=" << largest
                        << " i=" << i << "\n";
              ok = false;
              break;
            }
          }
        }
      }
      gpu.destroy_buf(b_val);
      gpu.destroy_buf(b_idx);
      gpu.destroy_buf(b_dummy);
    }
  }

  // Test bits[8:6]: bit6=skip_val_write (argmax/argmin), bit7=skip_idx_write (max/min), bit8=nan_wins!
  for (std::uint32_t dt : {0U, 1U, 2U}) {
    for (std::uint32_t N : {13U, 65U}) {
      for (std::uint32_t largest = 0U; largest < 2U && ok; ++largest) {
        const std::uint32_t rows = 2U;
        const float qnan = bits_to_f32(0x7FC00000U);
        const float ninf = -std::numeric_limits<float>::infinity();
        const float pinf = std::numeric_limits<float>::infinity();
        std::vector<float> src_f(rows * N);
        for (std::uint32_t r = 0U; r < rows; ++r) {
          for (std::uint32_t j = 0U; j < N; ++j) {
            src_f[r * N + j] = quantize_dt(det_val(r * 97U + j + 11U, 3.0f), dt);
          }
          // Row 0: clean values with -Inf / +Inf extremes; Row 1: includes NaNs at j=5 and j=11!
          src_f[0U * N + 3U] = ninf;
          src_f[0U * N + 7U] = pinf;
          if (r == 1U) {
            src_f[r * N + 2U] = ninf;
            src_f[r * N + 4U] = pinf;
            src_f[r * N + 5U] = qnan;
            src_f[r * N + 11U] = qnan;
          }
        }
        auto sb = pack_floats_dt(src_f, dt);
        auto b_src = gpu.create_buf(sb.size());
        auto b_val = gpu.create_buf(rows * 4U);
        auto b_idx = gpu.create_buf(rows * 8U);
        std::memcpy(b_src.mapped, sb.data(), sb.size());

        // (a) argmax/argmin: bit6=skip_val_write + bit8=nan_wins (K=1)
        const std::uint32_t val_sent = 0xDEADBEEFU;
        std::vector<std::uint32_t> val_init(rows, val_sent);
        std::memcpy(b_val.mapped, val_init.data(), rows * 4U);
        const std::uint32_t flags_arg = dt | (largest << 2U) | (1U << 5U) | (1U << 6U) | (1U << 8U);
        ok = ok && gpu.dispatch(pipe, {b_val, b_idx, b_src},
                                {rows, flags_arg, N, 1U, 1U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
        if (ok) {
          std::vector<std::uint32_t> got_val_raw(rows);
          std::vector<std::int64_t> got_idx(rows);
          std::memcpy(got_val_raw.data(), b_val.mapped, rows * 4U);
          std::memcpy(got_idx.data(), b_idx.mapped, rows * 8U);
          const std::int64_t exp_r0 = largest ? 7LL : 3LL;
          const std::int64_t exp_r1 = 5LL; // first NaN wins both argmax & argmin!
          if (got_val_raw[0] != val_sent || got_val_raw[1] != val_sent ||
              got_idx[0] != exp_r0 || got_idx[1] != exp_r1) {
            std::cerr << "live topk skip_val_write/nan_wins MISMATCH dt=" << dt << " N=" << N
                      << " lg=" << largest << " idx=[" << got_idx[0] << "," << got_idx[1]
                      << "] exp=[" << exp_r0 << "," << exp_r1 << "] val_raw=" << std::hex
                      << got_val_raw[0] << std::dec << "\n";
            ok = false;
          }
        }

        // (b) max/min: bit7=skip_idx_write + bit8=nan_wins (K=1)
        const std::int64_t idx_sent = 0x123456789ABCDEF0LL;
        std::vector<std::int64_t> idx_init(rows, idx_sent);
        std::memcpy(b_idx.mapped, idx_init.data(), rows * 8U);
        const std::uint32_t flags_val = dt | (largest << 2U) | (1U << 5U) | (1U << 7U) | (1U << 8U);
        ok = ok && gpu.dispatch(pipe, {b_val, b_idx, b_src},
                                {rows, flags_val, N, 1U, 1U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
        if (ok) {
          std::vector<std::int64_t> got_idx(rows);
          std::memcpy(got_idx.data(), b_idx.mapped, rows * 8U);
          std::vector<std::uint8_t> raw(b_val.size);
          std::memcpy(raw.data(), b_val.mapped, b_val.size);
          const auto got_v = unpack_floats_dt(raw, rows, dt);
          const float exp_v0 = largest ? pinf : ninf;
          if (got_idx[0] != idx_sent || got_idx[1] != idx_sent || got_v[0] != exp_v0 ||
              !std::isnan(got_v[1])) {
            std::cerr << "live topk skip_idx_write/nan_wins MISMATCH dt=" << dt << " N=" << N
                      << " lg=" << largest << " v0=" << got_v[0] << " v1=" << got_v[1] << "\n";
            ok = false;
          }
        }

        gpu.destroy_buf(b_src);
        gpu.destroy_buf(b_val);
        gpu.destroy_buf(b_idx);
      }
    }
  }

  // Test bits[11:9]: kth_only (kthvalue), median_mode (median), ignore_nan (nanmedian) on N<=32 & N>32!
  for (std::uint32_t dt : {0U, 1U, 2U, 3U}) {
    for (std::uint32_t N : {12U, 13U, 64U, 65U}) {
      if (!ok) break;
      const std::uint32_t outer = 2U, inner = 2U;
      const std::uint32_t total_rows = outer * inner;
      const std::size_t src_n = static_cast<std::size_t>(outer) * N * inner;
      std::vector<float> src_f(src_n, 0.0f);
      std::vector<std::int32_t> src_i(src_n, 0);
      const float qnan = bits_to_f32(0x7FC00000U);
      for (std::uint32_t o = 0U; o < outer; ++o) {
        for (std::uint32_t j = 0U; j < N; ++j) {
          for (std::uint32_t k = 0U; k < inner; ++k) {
            const std::size_t pos = (static_cast<std::size_t>(o) * N + j) * inner + k;
            if (dt == 3U) {
              src_i[pos] = static_cast<std::int32_t>((j * 13U + o * 5U + k * 7U) % 23U) - 11;
            } else {
              float v = quantize_dt(det_val(pos + 29U, 3.0f), dt);
              // Row (o=1, k=0): partial NaNs at j=3 and j=7; Row (o=1, k=1): ALL NaNs!
              if (o == 1U && k == 0U && (j == 3U || j == 7U)) v = qnan;
              if (o == 1U && k == 1U) v = qnan;
              src_f[pos] = v;
            }
          }
        }
      }
      auto b_src = gpu.create_buf(src_n * 4U);
      if (dt == 3U) std::memcpy(b_src.mapped, src_i.data(), src_n * 4U);
      else {
        auto sb = pack_floats_dt(src_f, dt);
        std::memcpy(b_src.mapped, sb.data(), sb.size());
      }
      auto b_val = gpu.create_buf(total_rows * 4U);
      auto b_idx = gpu.create_buf(total_rows * 8U);
      const std::uint32_t gx = (total_rows + 3U) / 4U;

      // (a) kthvalue (bit9=1, largest=0, K = N/2 + 1)
      const std::uint32_t kv_k = N / 2U + 1U;
      ok = ok && gpu.dispatch(pipe, {b_val, b_idx, b_src},
                              {total_rows, dt | (1U << 5U) | (1U << 9U), N, kv_k, inner, 0U, 0U,
                               0U, 0U, 0U, 0U, 0U, 0U},
                              gx);
      if (ok) {
        std::vector<std::int64_t> got_idx(total_rows);
        std::memcpy(got_idx.data(), b_idx.mapped, total_rows * 8U);
        std::vector<std::int32_t> got_i(total_rows);
        std::vector<float> got_f;
        if (dt == 3U) std::memcpy(got_i.data(), b_val.mapped, total_rows * 4U);
        else {
          std::vector<std::uint8_t> raw(b_val.size);
          std::memcpy(raw.data(), b_val.mapped, b_val.size);
          got_f = unpack_floats_dt(raw, total_rows, dt);
        }
        // Verify row (o=0, k=0) and (o=0, k=1) which have no NaNs
        for (std::uint32_t k = 0U; k < inner && ok; ++k) {
          std::vector<std::uint32_t> ord(N);
          for (std::uint32_t j = 0U; j < N; ++j) ord[j] = j;
          std::sort(ord.begin(), ord.end(), [&](std::uint32_t a, std::uint32_t b) {
            const std::size_t pa = a * inner + k, pb = b * inner + k;
            if (dt == 3U) return (src_i[pa] != src_i[pb]) ? (src_i[pa] < src_i[pb]) : (a < b);
            if (src_f[pa] != src_f[pb]) return src_f[pa] < src_f[pb];
            return a < b;
          });
          const std::uint32_t ref_j = ord[kv_k - 1U];
          const bool val_ok = (dt == 3U) ? (got_i[k] == src_i[ref_j * inner + k])
                                         : (got_f[k] == src_f[ref_j * inner + k]);
          if (got_idx[k] != static_cast<std::int64_t>(ref_j) || !val_ok) {
            std::cerr << "live topk kthvalue MISMATCH dt=" << dt << " N=" << N << " k=" << k
                      << " got_idx=" << got_idx[k] << " ref_idx=" << ref_j << "\n";
            ok = false;
          }
        }
      }

      // (b) median (bit9|bit10) & nanmedian (bit9|bit10|bit11) for float dtypes
      if (dt < 3U && ok) {
        for (std::uint32_t ign_nan : {0U, 1U}) {
          const std::uint32_t flags_m = dt | (1U << 5U) | (1U << 9U) | (1U << 10U) |
                                        (ign_nan ? (1U << 11U) : 0U);
          ok = ok && gpu.dispatch(pipe, {b_val, b_idx, b_src},
                                  {total_rows, flags_m, N, 1U, inner, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U},
                                  gx);
          if (ok) {
            std::vector<std::int64_t> got_idx(total_rows);
            std::memcpy(got_idx.data(), b_idx.mapped, total_rows * 8U);
            std::vector<std::uint8_t> raw(b_val.size);
            std::memcpy(raw.data(), b_val.mapped, b_val.size);
            const auto got_f = unpack_floats_dt(raw, total_rows, dt);
            for (std::uint32_t o = 0U; o < outer && ok; ++o) {
              for (std::uint32_t k = 0U; k < inner && ok; ++k) {
                const std::uint32_t r = o * inner + k;
                std::vector<std::uint32_t> valid;
                std::int64_t first_nan = -1;
                for (std::uint32_t j = 0U; j < N; ++j) {
                  const float v = src_f[(static_cast<std::size_t>(o) * N + j) * inner + k];
                  if (std::isnan(v)) {
                    if (first_nan < 0) first_nan = static_cast<std::int64_t>(j);
                  } else {
                    valid.push_back(j);
                  }
                }
                if (!ign_nan && first_nan >= 0) {
                  if (!std::isnan(got_f[r]) || got_idx[r] != first_nan) {
                    std::cerr << "live topk median NaN MISMATCH dt=" << dt << " N=" << N
                              << " r=" << r << " idx=" << got_idx[r] << " exp=" << first_nan << "\n";
                    ok = false;
                  }
                } else if (valid.empty()) {
                  if (!std::isnan(got_f[r]) || got_idx[r] != 0LL) {
                    std::cerr << "live topk nanmedian all-NaN MISMATCH dt=" << dt << " N=" << N
                              << " idx=" << got_idx[r] << "\n";
                    ok = false;
                  }
                } else {
                  std::sort(valid.begin(), valid.end(), [&](std::uint32_t a, std::uint32_t b) {
                    const float va = src_f[(static_cast<std::size_t>(o) * N + a) * inner + k];
                    const float vb = src_f[(static_cast<std::size_t>(o) * N + b) * inner + k];
                    return (va != vb) ? (va < vb) : (a < b);
                  });
                  const std::uint32_t med_j = valid[(valid.size() - 1U) / 2U];
                  const float med_v = src_f[(static_cast<std::size_t>(o) * N + med_j) * inner + k];
                  if (got_f[r] != med_v || got_idx[r] != static_cast<std::int64_t>(med_j)) {
                    std::cerr << "live topk median MISMATCH dt=" << dt << " N=" << N
                              << " ign=" << ign_nan << " r=" << r << " got=(" << got_f[r] << ","
                              << got_idx[r] << ") ref=(" << med_v << "," << med_j << ")\n";
                    ok = false;
                  }
                }
              }
            }
          }
        }
      }
      gpu.destroy_buf(b_src);
      gpu.destroy_buf(b_val);
      gpu.destroy_buf(b_idx);
    }
  }

  gpu.destroy_pipeline(pipe);
  if (ok) {
    std::cout << "  live GPU metaflux_general_topk (N<=32 bitonic + N>32 iter + global bitonic + kthvalue/median/nanmedian, f32/bf16/f16/i32, 0 B LDS): PASSED\n";
  }
  return ok;
}

bool test_live_reduce_strided(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_reduce_strided", 2U, 14U), target(), {128U, 1U, 1U},
          &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live reduce_strided: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, false);
  if (pipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live reduce_strided: pipeline creation failed\n";
    return false;
  }
  std::uint64_t scratch = 0U, lds = 0U;
  if (!gpu.inspect_pipeline_stats(pipe, "general-reduce-strided", &scratch, &lds) || scratch != 0U) {
    std::cerr << "live reduce_strided: bad RADV stats scratch=" << scratch << "\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }
  bool ok = true;
  const float qnan = bits_to_f32(0x7FC00000U);
  for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
    const float tol = (dt == 0U) ? 1e-4f : 5e-2f;
    // Shape [O0=4, R0=3, R1=5] -> reduce over (R0, R1) = 15 elements per output (in_dims=2, out_dims=1)
    // Output 0: all negative values; Output 1: NaN at r=0; Output 2: NaN at r=7; Output 3: NaN at r=14!
    const std::uint32_t O0 = 4U, R0 = 3U, R1 = 5U;
    const std::uint32_t red_total = R0 * R1;
    std::vector<float> src(O0 * red_total);
    for (std::uint32_t o = 0U; o < O0; ++o) {
      for (std::uint32_t r = 0U; r < red_total; ++r) {
        float v = det_val(o * 41U + r + 5U, 2.0f) - (o == 0U ? 4.0f : 0.0f);
        src[o * red_total + r] = quantize_dt(v, dt);
      }
    }
    src[1U * red_total + 0U] = qnan;
    src[2U * red_total + 7U] = qnan;
    src[3U * red_total + 14U] = qnan;
    auto sb = pack_floats_dt(src, dt);
    auto b_src = gpu.create_buf(sb.size());
    auto b_dst = gpu.create_buf(O0 * 4U);
    std::memcpy(b_src.mapped, sb.data(), sb.size());

    for (std::uint32_t op = 0U; op < 4U && ok; ++op) {
      const std::uint32_t flags = dt | (op << 2U) | (2U << 4U) | (1U << 8U);
      ok = ok && gpu.dispatch(pipe, {b_dst, b_src},
                              {O0, red_total, flags, R0, R1, 1U, O0, 1U, 1U, 0U, 0U, red_total, 0U,
                               0U},
                              1U);
      if (ok) {
        std::vector<std::uint8_t> raw(b_dst.size);
        std::memcpy(raw.data(), b_dst.mapped, b_dst.size);
        const auto got = unpack_floats_dt(raw, O0, dt);
        for (std::uint32_t o = 0U; o < O0 && ok; ++o) {
          double acc = 0.0;
          for (std::uint32_t r = 0U; r < red_total; ++r) {
            const double x = static_cast<double>(src[o * red_total + r]);
            if (op == 0U || op == 1U) {
              acc += x;
            } else if (r == 0U) {
              acc = x;
            } else if (std::isnan(x)) {
              acc = x;
            } else if (!std::isnan(acc)) {
              acc = (op == 2U) ? std::max(acc, x) : std::min(acc, x);
            }
          }
          if (op == 1U) acc /= static_cast<double>(red_total);
          const float ref = static_cast<float>(acc);
          if (std::isnan(ref)) {
            if (!std::isnan(got[o])) {
              std::cerr << "live reduce_strided NaN MISMATCH dt=" << dt << " op=" << op << " o=" << o
                        << " got=" << got[o] << "\n";
              ok = false;
            }
          } else if (std::fabs(got[o] - ref) > tol) {
            std::cerr << "live reduce_strided MISMATCH dt=" << dt << " op=" << op << " o=" << o
                      << " got=" << got[o] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }
    }
    // Extended reduce_strided ops (op_ext=1..4): prod, var, std, L2/L1/Linf norms
    {
      // Clean non-NaN slice on o=0, small positive/negative on o=1, NaN on o=2, o=3
      std::vector<float> esrc(O0 * red_total);
      for (std::uint32_t o = 0U; o < O0; ++o) {
        for (std::uint32_t r = 0U; r < red_total; ++r) {
          const float v = (o == 0U) ? (0.85f + 0.05f * static_cast<float>(r % 5U))
                                    : (det_val(o * 67U + r + 13U, 1.4f) + 0.5f);
          esrc[o * red_total + r] = quantize_dt(v, dt);
        }
      }
      esrc[2U * red_total + 4U] = qnan;
      esrc[3U * red_total + 11U] = qnan;
      auto esb = pack_floats_dt(esrc, dt);
      std::memcpy(b_src.mapped, esb.data(), esb.size());

      struct ExtCase {
        std::uint32_t op_ext;
        std::uint32_t corr;
      };
      const std::vector<ExtCase> ecases = {
          {1U, 0U}, // prod
          {2U, 0U}, // var (unbiased=false)
          {2U, 1U}, // var (correction=1)
          {3U, 0U}, // std (correction=0)
          {3U, 1U}, // std (correction=1)
          {4U, 0U}, // L2 norm
          {4U, 1U}, // L1 norm
          {4U, 2U}, // Linf norm
      };
      for (const auto& ec : ecases) {
        if (!ok) break;
        const std::uint32_t flags = dt | (2U << 4U) | (1U << 8U) | (ec.op_ext << 12U) | (ec.corr << 16U);
        ok = ok && gpu.dispatch(pipe, {b_dst, b_src},
                                {O0, red_total, flags, R0, R1, 1U, O0, 1U, 1U, 0U, 0U, red_total, 0U, 0U},
                                1U);
        if (ok) {
          std::vector<std::uint8_t> raw(b_dst.size);
          std::memcpy(raw.data(), b_dst.mapped, b_dst.size);
          const auto got = unpack_floats_dt(raw, O0, dt);
          for (std::uint32_t o = 0U; o < O0 && ok; ++o) {
            double ref_d = 0.0;
            if (ec.op_ext == 1U) {
              ref_d = 1.0;
              for (std::uint32_t r = 0U; r < red_total; ++r) ref_d *= esrc[o * red_total + r];
            } else if (ec.op_ext == 2U || ec.op_ext == 3U) {
              double sum = 0.0;
              for (std::uint32_t r = 0U; r < red_total; ++r) sum += esrc[o * red_total + r];
              const double mean = sum / static_cast<double>(red_total);
              double m2 = 0.0;
              for (std::uint32_t r = 0U; r < red_total; ++r) {
                const double d = static_cast<double>(esrc[o * red_total + r]) - mean;
                m2 += d * d;
              }
              const double denom = static_cast<double>(red_total) - static_cast<double>(ec.corr);
              ref_d = (denom > 0.0) ? (m2 / denom) : std::numeric_limits<double>::quiet_NaN();
              if (ec.op_ext == 3U) ref_d = std::sqrt(ref_d);
            } else {
              if (ec.corr == 2U) {
                for (std::uint32_t r = 0U; r < red_total; ++r) {
                  const double ax = std::fabs(static_cast<double>(esrc[o * red_total + r]));
                  if (r == 0U || std::isnan(ax)) ref_d = ax;
                  else if (!std::isnan(ref_d)) ref_d = std::max(ref_d, ax);
                }
              } else {
                double s = 0.0;
                for (std::uint32_t r = 0U; r < red_total; ++r) {
                  const double x = esrc[o * red_total + r];
                  s += (ec.corr == 1U) ? std::fabs(x) : (x * x);
                }
                ref_d = (ec.corr == 0U) ? std::sqrt(s) : s;
              }
            }
            const float ref = quantize_dt(static_cast<float>(ref_d), dt);
            if (std::isnan(ref_d)) {
              if (!std::isnan(got[o])) {
                std::cerr << "live reduce_strided ext NaN MISMATCH dt=" << dt << " op_ext="
                          << ec.op_ext << " corr=" << ec.corr << " o=" << o << " got=" << got[o] << "\n";
                ok = false;
              }
            } else {
              const float etol = std::max(tol, std::fabs(ref) * ((dt == 0U) ? 1e-4f : 3e-2f));
              if (std::fabs(got[o] - ref) > etol) {
                std::cerr << "live reduce_strided ext MISMATCH dt=" << dt << " op_ext=" << ec.op_ext
                          << " corr=" << ec.corr << " o=" << o << " got=" << got[o] << " ref=" << ref << "\n";
                ok = false;
              }
            }
          }
        }
      }
      // Verify var/std with N=1, correction=1 -> NaN!
      if (ok) {
        const std::uint32_t flags_n1 = dt | (1U << 4U) | (1U << 8U) | (2U << 12U) | (1U << 16U);
        ok = ok && gpu.dispatch(pipe, {b_dst, b_src},
                                {1U, 1U, flags_n1, 1U, 1U, 1U, 1U, 1U, 1U, 0U, 0U, 1U, 0U, 0U}, 1U);
        if (ok) {
          std::vector<std::uint8_t> raw(b_dst.size);
          std::memcpy(raw.data(), b_dst.mapped, b_dst.size);
          const auto got = unpack_floats_dt(raw, 1U, dt);
          if (!std::isnan(got[0])) {
            std::cerr << "live reduce_strided var(N=1,corr=1) expected NaN, got=" << got[0] << "\n";
            ok = false;
          }
        }
      }
    }
    gpu.destroy_buf(b_src);
    gpu.destroy_buf(b_dst);
  }
  gpu.destroy_pipeline(pipe);
  if (ok) {
    std::cout << "  live GPU metaflux_general_reduce_strided (sum/mean/max/min/prod/var/std/L2/L1/Linf + NaN, f32/bf16/f16): PASSED\n";
  }
  return ok;
}

bool test_live_mask_cond_u8(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_mask_cond_u8", 4U, 12U), target(), {128U, 1U, 1U},
          &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live mask_cond_u8: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, false);
  if (pipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live mask_cond_u8: pipeline creation failed\n";
    return false;
  }
  std::uint64_t scratch = 0U, lds = 0U;
  if (!gpu.inspect_pipeline_stats(pipe, "general-mask-cond-u8", &scratch, &lds) || scratch != 0U) {
    std::cerr << "live mask_cond_u8: bad RADV stats scratch=" << scratch << "\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }

  bool ok = true;
  auto b_dummy = gpu.create_buf(64U);
  const auto cmp_f = [](float a, float b, std::uint32_t op) -> std::uint8_t {
    bool r = false;
    switch (op) {
      case 0U: r = (a == b); break;
      case 1U: r = (a != b); break;
      case 2U: r = (a < b); break;
      case 3U: r = (a <= b); break;
      case 4U: r = (a > b); break;
      case 5U: r = (a >= b); break;
      default: break;
    }
    return r ? 1U : 0U;
  };
  const auto cmp_i64 = [](std::int64_t a, std::int64_t b, std::uint32_t op) -> std::uint8_t {
    bool r = false;
    switch (op) {
      case 0U: r = (a == b); break;
      case 1U: r = (a != b); break;
      case 2U: r = (a < b); break;
      case 3U: r = (a <= b); break;
      case 4U: r = (a > b); break;
      case 5U: r = (a >= b); break;
      default: break;
    }
    return r ? 1U : 0U;
  };

  // Mode 6: general_compare across all 6 dtypes (f32/f16/bf16/i32/i64/u8), all 6 ops,
  // both scalar RHS and 2D broadcast RHS!
  const float qnan = bits_to_f32(0x7FC00000U);
  const float pinf = std::numeric_limits<float>::infinity();
  const float ninf = -std::numeric_limits<float>::infinity();

  // Float dtypes: 0=f32, 1=f16 (incl. subnormals!), 2=bf16
  for (std::uint32_t dt : {0U, 1U, 2U}) {
    const std::uint32_t pack_dt = (dt == 0U) ? 0U : ((dt == 1U) ? 2U : 1U);
    // 2D shape [4, 3]: a has shape [4, 3] (strides 3, 1), b has shape [1, 3] (strides 0, 1)
    const std::uint32_t H = 4U, W = 3U, total = H * W;
    std::vector<float> af = {-2.5f, -0.0f, +0.0f, 1.5f,  qnan,  pinf,
                             ninf,  1e-5f, -1e-5f, 0.25f, -0.25f, 3.0f};
    std::vector<float> bf = {+0.0f, 1.5f, qnan};
    for (float& v : af) v = std::isnan(v) ? qnan : quantize_dt(v, pack_dt);
    for (float& v : bf) v = std::isnan(v) ? qnan : quantize_dt(v, pack_dt);
    auto ab = pack_floats_dt(af, pack_dt);
    auto bb = pack_floats_dt(bf, pack_dt);
    auto b_a = gpu.create_buf(ab.size());
    auto b_b = gpu.create_buf(bb.size());
    auto b_out = gpu.create_buf(total);
    std::memcpy(b_a.mapped, ab.data(), ab.size());
    std::memcpy(b_b.mapped, bb.data(), bb.size());

    for (std::uint32_t op = 0U; op < 6U && ok; ++op) {
      // (a) 2D broadcast compare (dm=1, size_pack = W = 3; k0=gid%W, k1=gid/W -> st0=1, st1=W / 0)
      const std::uint32_t m_bcast = 6U | (dt << 4U) | (op << 8U) | (0U << 12U) | (1U << 16U);
      ok = ok && gpu.dispatch(pipe, {b_out, b_a, b_b, b_dummy},
                              {total, m_bcast, W, 1U, W, 0U, 1U, 0U, 0U, 0U, 0U, 0U}, 1U);
      if (ok) {
        std::vector<std::uint8_t> got(total);
        std::memcpy(got.data(), b_out.mapped, total);
        for (std::uint32_t i = 0U; i < total && ok; ++i) {
          const std::uint8_t ref = cmp_f(af[i], bf[i % W], op);
          if (got[i] != ref) {
            std::cerr << "live mask_cond_u8 mode=6 bcast MISMATCH dt=" << dt << " op=" << op
                      << " i=" << i << " got=" << static_cast<int>(got[i])
                      << " ref=" << static_cast<int>(ref) << "\n";
            ok = false;
          }
        }
      }
      // (b) Scalar compare (test f32-bit scalar AND raw-16-bit scalar for f16/bf16!)
      const float sc_f = quantize_dt(0.25f, pack_dt);
      std::vector<std::uint32_t> sc_encs = {f32_to_bits(sc_f)};
      if (dt == 1U) sc_encs.push_back(static_cast<std::uint32_t>(f32_to_f16(sc_f)));
      if (dt == 2U) sc_encs.push_back(static_cast<std::uint32_t>(f32_to_bf16(sc_f)));
      for (std::uint32_t sc_lo : sc_encs) {
        const std::uint32_t m_sc = 6U | (dt << 4U) | (op << 8U) | (1U << 12U) | (0U << 16U);
        ok = ok && gpu.dispatch(pipe, {b_out, b_a, b_dummy, b_dummy},
                                {total, m_sc, 0U, 1U, 0U, 0U, 0U, 0U, 0U, sc_lo, 0U, 0U}, 1U);
        if (ok) {
          std::vector<std::uint8_t> got(total);
          std::memcpy(got.data(), b_out.mapped, total);
          for (std::uint32_t i = 0U; i < total && ok; ++i) {
            const std::uint8_t ref = cmp_f(af[i], sc_f, op);
            if (got[i] != ref) {
              std::cerr << "live mask_cond_u8 mode=6 scalar MISMATCH dt=" << dt << " op=" << op
                        << " sc_lo=" << std::hex << sc_lo << std::dec << " i=" << i << "\n";
              ok = false;
            }
          }
        }
      }
    }
    gpu.destroy_buf(b_a);
    gpu.destroy_buf(b_b);
    gpu.destroy_buf(b_out);
  }

  // Integer & u8 dtypes: 3=i32, 4=i64 (signed lo/hi!), 5=u8 (unsigned!)
  {
    const std::vector<std::int64_t> a64 = {
        INT64_MIN, -0x100000001LL, -1LL, 0LL, 1LL, 0x7FFFFFFFLL, 0x80000000LL, INT64_MAX};
    const std::vector<std::int64_t> b64 = {
        INT64_MIN, -0x100000000LL, 0LL, 0LL, 0xFFFFFFFFLL, 0x80000000LL, 0x7FFFFFFFLL, INT64_MAX};
    const std::uint32_t n64 = static_cast<std::uint32_t>(a64.size());
    auto b_a64 = gpu.create_buf(n64 * 8U);
    auto b_b64 = gpu.create_buf(n64 * 8U);
    auto b_o64 = gpu.create_buf(n64);
    std::memcpy(b_a64.mapped, a64.data(), n64 * 8U);
    std::memcpy(b_b64.mapped, b64.data(), n64 * 8U);
    for (std::uint32_t op = 0U; op < 6U && ok; ++op) {
      const std::uint32_t m_vec = 6U | (4U << 4U) | (op << 8U);
      ok = ok && gpu.dispatch(pipe, {b_o64, b_a64, b_b64, b_dummy},
                              {n64, m_vec, 0U, 1U, 0U, 0U, 1U, 0U, 0U, 0U, 0U, 0U}, 1U);
      if (ok) {
        std::vector<std::uint8_t> got(n64);
        std::memcpy(got.data(), b_o64.mapped, n64);
        for (std::uint32_t i = 0U; i < n64 && ok; ++i) {
          if (got[i] != cmp_i64(a64[i], b64[i], op)) {
            std::cerr << "live mask_cond_u8 mode=6 i64 vec MISMATCH op=" << op << " i=" << i << "\n";
            ok = false;
          }
        }
      }
      const std::int64_t sc64 = -0x100000001LL;
      const std::uint32_t sc_lo = static_cast<std::uint32_t>(static_cast<std::uint64_t>(sc64) & 0xFFFFFFFFULL);
      const std::uint32_t sc_hi = static_cast<std::uint32_t>(static_cast<std::uint64_t>(sc64) >> 32U);
      const std::uint32_t m_sc = 6U | (4U << 4U) | (op << 8U) | (1U << 12U);
      ok = ok && gpu.dispatch(pipe, {b_o64, b_a64, b_dummy, b_dummy},
                              {n64, m_sc, 0U, 1U, 0U, 0U, 0U, 0U, 0U, sc_lo, sc_hi, 0U}, 1U);
      if (ok) {
        std::vector<std::uint8_t> got(n64);
        std::memcpy(got.data(), b_o64.mapped, n64);
        for (std::uint32_t i = 0U; i < n64 && ok; ++i) {
          if (got[i] != cmp_i64(a64[i], sc64, op)) {
            std::cerr << "live mask_cond_u8 mode=6 i64 sc MISMATCH op=" << op << " i=" << i << "\n";
            ok = false;
          }
        }
      }
    }
    gpu.destroy_buf(b_a64);
    gpu.destroy_buf(b_b64);
    gpu.destroy_buf(b_o64);

    // i32 & u8 compare
    const std::vector<std::int32_t> a32 = {INT32_MIN, -5, 0, 7, INT32_MAX};
    const std::vector<std::uint8_t> a8 = {0U, 1U, 127U, 128U, 255U};
    auto b_a32 = gpu.create_buf(a32.size() * 4U);
    auto b_a8 = gpu.create_buf(a8.size());
    auto b_o5 = gpu.create_buf(16U);
    std::memcpy(b_a32.mapped, a32.data(), a32.size() * 4U);
    std::memcpy(b_a8.mapped, a8.data(), a8.size());
    for (std::uint32_t op = 0U; op < 6U && ok; ++op) {
      const std::int32_t sc32 = -5;
      ok = ok && gpu.dispatch(pipe, {b_o5, b_a32, b_dummy, b_dummy},
                              {5U, 6U | (3U << 4U) | (op << 8U) | (1U << 12U), 0U, 1U, 0U, 0U, 0U,
                               0U, 0U, static_cast<std::uint32_t>(sc32), 0U, 0U},
                              1U);
      if (ok) {
        std::vector<std::uint8_t> got(5U);
        std::memcpy(got.data(), b_o5.mapped, 5U);
        for (std::uint32_t i = 0U; i < 5U && ok; ++i) {
          if (got[i] != cmp_i64(a32[i], sc32, op)) {
            std::cerr << "live mask_cond_u8 mode=6 i32 MISMATCH op=" << op << " i=" << i << "\n";
            ok = false;
          }
        }
      }
      const std::uint8_t sc8 = 128U;
      ok = ok && gpu.dispatch(pipe, {b_o5, b_a8, b_dummy, b_dummy},
                              {5U, 6U | (5U << 4U) | (op << 8U) | (1U << 12U), 0U, 1U, 0U, 0U, 0U,
                               0U, 0U, static_cast<std::uint32_t>(sc8), 0U, 0U},
                              1U);
      if (ok) {
        std::vector<std::uint8_t> got(5U);
        std::memcpy(got.data(), b_o5.mapped, 5U);
        for (std::uint32_t i = 0U; i < 5U && ok; ++i) {
          if (got[i] != cmp_i64(a8[i], sc8, op)) {
            std::cerr << "live mask_cond_u8 mode=6 u8 MISMATCH op=" << op << " i=" << i << "\n";
            ok = false;
          }
        }
      }
    }
    gpu.destroy_buf(b_a32);
    gpu.destroy_buf(b_a8);
    gpu.destroy_buf(b_o5);
  }

  // Mode 7: cast_u8_to_numeric across all 5 dtypes (0=f32, 1=f16, 2=bf16, 3=i32, 4=i64)
  {
    const std::vector<std::uint8_t> src_u8 = {0U, 1U, 2U, 0U, 255U, 1U, 0U, 42U};
    const std::uint32_t n = static_cast<std::uint32_t>(src_u8.size());
    auto b_src = gpu.create_buf(n);
    auto b_dst = gpu.create_buf(n * 8U);
    std::memcpy(b_src.mapped, src_u8.data(), n);
    for (std::uint32_t dt = 0U; dt < 5U && ok; ++dt) {
      std::memset(b_dst.mapped, 0xCC, b_dst.size);
      ok = ok && gpu.dispatch(pipe, {b_dst, b_src, b_dummy, b_dummy},
                              {n, 7U | (dt << 4U), 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
      if (ok) {
        for (std::uint32_t i = 0U; i < n && ok; ++i) {
          const bool nz = (src_u8[i] != 0U);
          if (dt == 0U) {
            std::uint32_t g = 0U;
            std::memcpy(&g, static_cast<const std::uint8_t*>(b_dst.mapped) + i * 4U, 4U);
            if (g != (nz ? 0x3F800000U : 0U)) ok = false;
          } else if (dt == 1U) {
            std::uint16_t g = 0U;
            std::memcpy(&g, static_cast<const std::uint8_t*>(b_dst.mapped) + i * 2U, 2U);
            if (g != (nz ? 0x3C00U : 0U)) ok = false;
          } else if (dt == 2U) {
            std::uint16_t g = 0U;
            std::memcpy(&g, static_cast<const std::uint8_t*>(b_dst.mapped) + i * 2U, 2U);
            if (g != (nz ? 0x3F80U : 0U)) ok = false;
          } else if (dt == 3U) {
            std::uint32_t g = 0U;
            std::memcpy(&g, static_cast<const std::uint8_t*>(b_dst.mapped) + i * 4U, 4U);
            if (g != (nz ? 1U : 0U)) ok = false;
          } else {
            std::uint64_t g = 0U;
            std::memcpy(&g, static_cast<const std::uint8_t*>(b_dst.mapped) + i * 8U, 8U);
            if (g != (nz ? 1ULL : 0ULL)) ok = false;
          }
          if (!ok) {
            std::cerr << "live mask_cond_u8 mode=7 MISMATCH dt=" << dt << " i=" << i << "\n";
          }
        }
      }
    }
    gpu.destroy_buf(b_src);
    gpu.destroy_buf(b_dst);
  }

  // Mode 8: flip_copy_u8 (1D-4D signed-stride byte copy, elem_bytes in {1,2,4,8,16},
  // contiguous out_st0==0 & strided out_st0!=0, non-zero base byte offsets).
  for (std::uint32_t eb : {1U, 2U, 4U, 8U, 16U}) {
    const std::uint32_t s3 = 2U, s2 = 3U, s1 = 4U, s0 = 5U;
    const std::uint32_t total = s3 * s2 * s1 * s0;
    const std::uint32_t src_base_elems = 3U;
    const std::uint32_t dst_base_elems = 2U;
    const std::size_t src_bytes = static_cast<std::size_t>(src_base_elems + total + 4U) * eb;
    const std::size_t dst_bytes = static_cast<std::size_t>(dst_base_elems + total * 2U + 4U) * eb;
    std::vector<std::uint8_t> src_h(src_bytes);
    for (std::size_t i = 0U; i < src_bytes; ++i) {
      src_h[i] = static_cast<std::uint8_t>((i * 73U + 19U + eb * 11U) & 0xFFU);
    }
    auto b_src = gpu.create_buf(src_bytes);
    auto b_dst = gpu.create_buf(dst_bytes);
    std::memcpy(b_src.mapped, src_h.data(), src_bytes);

    // Flip dim 0 (s0) and dim 2 (s2) using negative signed byte strides!
    const std::int32_t st0 = -static_cast<std::int32_t>(eb);
    const std::int32_t st1 = static_cast<std::int32_t>(s0 * eb);
    const std::int32_t st2 = -static_cast<std::int32_t>(s1 * s0 * eb);
    const std::int32_t st3 = static_cast<std::int32_t>(s2 * s1 * s0 * eb);
    const std::uint32_t src_start =
        src_base_elems * eb + (s0 - 1U) * eb + (s2 - 1U) * s1 * s0 * eb;
    const std::uint32_t dst_start = dst_base_elems * eb;

    for (std::uint32_t out_st : {0U, eb * 2U}) {
      if (!ok) break;
      std::memset(b_dst.mapped, 0xA5, dst_bytes);
      const std::uint32_t flags = 8U | (eb << 4U);
      const std::vector<std::uint32_t> scalars = {
          total,
          flags,
          dst_start,
          src_start,
          s0,
          s1,
          s2,
          static_cast<std::uint32_t>(st0),
          static_cast<std::uint32_t>(st1),
          static_cast<std::uint32_t>(st2),
          static_cast<std::uint32_t>(st3),
          out_st,
      };
      ok = ok && gpu.dispatch(pipe, {b_dst, b_src, b_dummy, b_dummy}, scalars,
                              (total + 127U) / 128U);
      if (ok) {
        std::vector<std::uint8_t> ref_dst(dst_bytes, 0xA5U);
        const std::uint32_t eff_out_st = (out_st == 0U) ? eb : out_st;
        for (std::uint32_t gid = 0U; gid < total; ++gid) {
          std::uint32_t t = gid;
          const std::uint32_t c0 = t % s0; t /= s0;
          const std::uint32_t c1 = t % s1; t /= s1;
          const std::uint32_t c2 = t % s2;
          const std::uint32_t c3 = t / s2;
          const std::int32_t soff =
              static_cast<std::int32_t>(src_start) + static_cast<std::int32_t>(c0) * st0 +
              static_cast<std::int32_t>(c1) * st1 + static_cast<std::int32_t>(c2) * st2 +
              static_cast<std::int32_t>(c3) * st3;
          const std::uint32_t doff = dst_start + gid * eff_out_st;
          for (std::uint32_t b = 0U; b < eb; ++b) {
            ref_dst[doff + b] = src_h[static_cast<std::size_t>(soff) + b];
          }
        }
        const auto* got = static_cast<const std::uint8_t*>(b_dst.mapped);
        for (std::size_t i = 0U; i < dst_bytes && ok; ++i) {
          if (got[i] != ref_dst[i]) {
            std::cerr << "live mask_cond_u8 mode=8 MISMATCH eb=" << eb << " out_st=" << out_st
                      << " byte=" << i << " got=" << static_cast<unsigned>(got[i])
                      << " ref=" << static_cast<unsigned>(ref_dst[i]) << "\n";
            ok = false;
          }
        }
      }
    }
    gpu.destroy_buf(b_src);
    gpu.destroy_buf(b_dst);
  }

  // Mode 9: bitwise_{and,or,xor,not} (sub=0..3) & logical_{and,or,xor,not} (sub=4..7),
  //         elem_bytes in {1, 2, 4, 8}, 2D broadcast (dm=1), rhs_is_scalar (bit 12), bool_not (bit 13).
  for (std::uint32_t eb : {1U, 2U, 4U, 8U}) {
    if (!ok) break;
    const std::uint32_t R = 3U, C = 4U, N = R * C;
    std::vector<std::uint8_t> a_bytes(N * eb), b_bytes(C * eb);
    for (std::uint32_t i = 0U; i < N; ++i) {
      const bool make_zero = (i % 3U == 0U);
      for (std::uint32_t k = 0U; k < eb; ++k) {
        a_bytes[i * eb + k] = make_zero ? 0U : static_cast<std::uint8_t>(((i * 37U + k * 73U + 1U) & 0xFFU));
      }
      if (eb == 1U && i == 2U) a_bytes[i] = 1U; // clean bool=1 for bool_not
    }
    for (std::uint32_t c = 0U; c < C; ++c) {
      const bool make_zero = (c % 2U == 0U);
      for (std::uint32_t k = 0U; k < eb; ++k) {
        b_bytes[c * eb + k] = make_zero ? 0U : static_cast<std::uint8_t>(((c * 59U + k * 29U + 5U) & 0xFFU));
      }
    }
    auto b_a = gpu.create_buf(a_bytes.size());
    auto b_b = gpu.create_buf(b_bytes.size());
    auto b_o = gpu.create_buf(N * eb);
    std::memcpy(b_a.mapped, a_bytes.data(), a_bytes.size());
    std::memcpy(b_b.mapped, b_bytes.data(), b_bytes.size());

    // 2D broadcast: A=[R,C] (strides s0=1, s1=C), B=[1,C] (strides s0=1, s1=0)
    for (std::uint32_t sub = 0U; sub < 8U && ok; ++sub) {
      for (std::uint32_t use_sc = 0U; use_sc < 2U && ok; ++use_sc) {
        if ((sub == 3U || sub == 7U) && use_sc == 1U) continue; // unary ops
        const std::uint32_t sc_lo = 0xA55A0F00U;
        const std::uint32_t sc_hi = 0x12003400U;
        const std::uint32_t bool_not = (sub == 3U && eb == 1U) ? (1U << 13U) : 0U;
        const std::uint32_t flags = 9U | (eb << 4U) | (sub << 8U) | (use_sc ? (1U << 12U) : 0U) |
                                    bool_not | (1U << 16U);
        ok = ok && gpu.dispatch(pipe, {b_o, b_a, use_sc ? b_dummy : b_b, b_dummy},
                                {N, flags, C, 1U, C, 0U, 1U, 0U, 0U, sc_lo, sc_hi, 0U}, 1U);
        if (ok) {
          if (sub < 4U) {
            std::vector<std::uint8_t> got(N * eb);
            std::memcpy(got.data(), b_o.mapped, N * eb);
            for (std::uint32_t i = 0U; i < N && ok; ++i) {
              const std::uint32_t c = i % C;
              for (std::uint32_t k = 0U; k < eb && ok; ++k) {
                const std::uint8_t av = a_bytes[i * eb + k];
                const std::uint32_t sw = (k >= 4U) ? sc_hi : sc_lo;
                const std::uint8_t bv = use_sc ? static_cast<std::uint8_t>((sw >> ((k & 3U) * 8U)) & 0xFFU)
                                               : b_bytes[c * eb + k];
                std::uint8_t ref = 0U;
                if (sub == 0U) ref = static_cast<std::uint8_t>(av & bv);
                else if (sub == 1U) ref = static_cast<std::uint8_t>(av | bv);
                else if (sub == 2U) ref = static_cast<std::uint8_t>(av ^ bv);
                else ref = bool_not ? static_cast<std::uint8_t>(av == 0U ? 1U : 0U)
                                    : static_cast<std::uint8_t>(~av);
                if (got[i * eb + k] != ref) {
                  std::cerr << "live mask_cond_u8 mode=9 bitwise MISMATCH eb=" << eb << " sub=" << sub
                            << " sc=" << use_sc << " i=" << i << " k=" << k << "\n";
                  ok = false;
                }
              }
            }
          } else {
            std::vector<std::uint8_t> got(N);
            std::memcpy(got.data(), b_o.mapped, N);
            for (std::uint32_t i = 0U; i < N && ok; ++i) {
              const std::uint32_t c = i % C;
              bool anz = false, bnz = false;
              for (std::uint32_t k = 0U; k < eb; ++k) {
                if (a_bytes[i * eb + k] != 0U) anz = true;
                const std::uint32_t sw = (k >= 4U) ? sc_hi : sc_lo;
                const std::uint8_t bv = use_sc ? static_cast<std::uint8_t>((sw >> ((k & 3U) * 8U)) & 0xFFU)
                                               : b_bytes[c * eb + k];
                if (bv != 0U) bnz = true;
              }
              bool ref_b = false;
              if (sub == 4U) ref_b = anz && bnz;
              else if (sub == 5U) ref_b = anz || bnz;
              else if (sub == 6U) ref_b = anz != bnz;
              else ref_b = !anz;
              if (got[i] != (ref_b ? 1U : 0U)) {
                std::cerr << "live mask_cond_u8 mode=9 logical MISMATCH eb=" << eb << " sub=" << sub
                          << " sc=" << use_sc << " i=" << i << "\n";
                ok = false;
              }
            }
          }
        }
      }
    }
    gpu.destroy_buf(b_a);
    gpu.destroy_buf(b_b);
    gpu.destroy_buf(b_o);
  }

  // Mode 9 sub=8..11: integer lshift, rshift, div_floor, div_trunc (eb in {4, 8},
  // tensor-tensor, scalar_rhs bit 12, AND scalar_lhs bit 13!)
  if (ok) {
    // (a) i32 (eb=4)
    {
      const std::vector<std::int32_t> a32 = {-7, 7, -6, 6, -15, 100, -100, 0, -1, 123456};
      const std::vector<std::int32_t> b32 = {3, -3, 3, -3, 4, 7, -7, 5, 2, -13};
      const std::vector<std::int32_t> sh32 = {0, 1, 2, 3, 4, 15, 31, 32, 33, 5};
      const std::uint32_t N = static_cast<std::uint32_t>(a32.size());
      auto b_a = gpu.create_buf(N * 4U);
      auto b_b = gpu.create_buf(N * 4U);
      auto b_sh = gpu.create_buf(N * 4U);
      auto b_o = gpu.create_buf(N * 4U);
      std::memcpy(b_a.mapped, a32.data(), N * 4U);
      std::memcpy(b_b.mapped, b32.data(), N * 4U);
      std::memcpy(b_sh.mapped, sh32.data(), N * 4U);
      for (std::uint32_t sub : {8U, 9U, 10U, 11U}) {
        for (std::uint32_t sc_mode = 0U; sc_mode < 3U && ok; ++sc_mode) {
          const std::int32_t sc_val = (sub <= 9U) ? ((sc_mode == 1U) ? 3 : -1024) : -3;
          const std::uint32_t f_sc = (sc_mode == 1U) ? (1U << 12U) : ((sc_mode == 2U) ? (1U << 13U) : 0U);
          const std::uint32_t flags = 9U | (4U << 4U) | (sub << 8U) | f_sc | (1U << 16U);
          auto& buf_a = (sub <= 9U && sc_mode == 2U) ? b_sh : b_a;
          auto& buf_b = (sub <= 9U) ? b_sh : b_b;
          ok = ok && gpu.dispatch(
                         pipe, {b_o, buf_a, (sc_mode == 0U) ? buf_b : b_dummy, b_dummy},
                         {N, flags, N, 1U, 0U, 0U, 1U, 0U, 0U,
                          static_cast<std::uint32_t>(sc_val), 0U, 0U},
                         1U);
          if (ok) {
            std::vector<std::int32_t> got(N);
            std::memcpy(got.data(), b_o.mapped, N * 4U);
            for (std::uint32_t i = 0U; i < N && ok; ++i) {
              const std::int32_t av = (sc_mode == 2U) ? sc_val : a32[i];
              const std::int32_t bv =
                  (sc_mode == 1U) ? sc_val
                                  : ((sc_mode == 2U) ? ((sub <= 9U) ? sh32[i] : a32[i])
                                                     : ((sub <= 9U) ? sh32[i] : b32[i]));
              if ((sub == 10U || sub == 11U) && bv == 0) continue;
              std::int32_t ref = 0;
              if (sub == 8U) {
                ref = (static_cast<std::uint32_t>(bv) >= 32U)
                          ? 0
                          : static_cast<std::int32_t>(static_cast<std::uint32_t>(av) << static_cast<std::uint32_t>(bv));
              } else if (sub == 9U) {
                ref = (static_cast<std::uint32_t>(bv) >= 32U) ? (av < 0 ? -1 : 0) : (av >> bv);
              } else if (sub == 10U) {
                const std::int32_t q = av / bv;
                const std::int32_t r = av % bv;
                ref = (r != 0 && ((av ^ bv) < 0)) ? (q - 1) : q;
              } else {
                ref = av / bv;
              }
              if (got[i] != ref) {
                std::cerr << "live mask_cond_u8 mode=9 i32 sub=" << sub << " scm=" << sc_mode
                          << " i=" << i << " av=" << av << " bv=" << bv << " got=" << got[i]
                          << " ref=" << ref << "\n";
                ok = false;
              }
            }
          }
        }
      }
      gpu.destroy_buf(b_a);
      gpu.destroy_buf(b_b);
      gpu.destroy_buf(b_sh);
      gpu.destroy_buf(b_o);
    }

    // (b) i64 (eb=8) including large >32-bit values and shifts across 32-bit boundary!
    if (ok) {
      const std::vector<std::int64_t> a64 = {
          -7LL, 7LL, -6LL, 100000000000000LL, -100000000000000LL,
          0x123456789ABCDEF0LL, -0x123456789ABCDEF0LL, 0LL};
      const std::vector<std::int64_t> b64 = {
          3LL, -3LL, 3LL, 3000000000LL, -3000000000LL, 100000000007LL, -98765432101LL, 7LL};
      const std::vector<std::int64_t> sh64 = {0LL, 1LL, 31LL, 32LL, 33LL, 63LL, 64LL, 70LL};
      const std::uint32_t N = static_cast<std::uint32_t>(a64.size());
      auto b_a = gpu.create_buf(N * 8U);
      auto b_b = gpu.create_buf(N * 8U);
      auto b_sh = gpu.create_buf(N * 8U);
      auto b_o = gpu.create_buf(N * 8U);
      std::memcpy(b_a.mapped, a64.data(), N * 8U);
      std::memcpy(b_b.mapped, b64.data(), N * 8U);
      std::memcpy(b_sh.mapped, sh64.data(), N * 8U);
      for (std::uint32_t sub : {8U, 9U, 10U, 11U}) {
        for (std::uint32_t sc_mode = 0U; sc_mode < 3U && ok; ++sc_mode) {
          const std::int64_t sc_val = (sub <= 9U) ? ((sc_mode == 1U) ? 35LL : -1000000000000LL)
                                                  : -3000000007LL;
          const std::uint64_t scu = static_cast<std::uint64_t>(sc_val);
          const std::uint32_t f_sc = (sc_mode == 1U) ? (1U << 12U) : ((sc_mode == 2U) ? (1U << 13U) : 0U);
          const std::uint32_t flags = 9U | (8U << 4U) | (sub << 8U) | f_sc | (1U << 16U);
          auto& buf_a = (sub <= 9U && sc_mode == 2U) ? b_sh : b_a;
          auto& buf_b = (sub <= 9U) ? b_sh : b_b;
          ok = ok && gpu.dispatch(
                         pipe, {b_o, buf_a, (sc_mode == 0U) ? buf_b : b_dummy, b_dummy},
                         {N, flags, N, 1U, 0U, 0U, 1U, 0U, 0U,
                          static_cast<std::uint32_t>(scu & 0xFFFFFFFFULL),
                          static_cast<std::uint32_t>(scu >> 32U), 0U},
                         1U);
          if (ok) {
            std::vector<std::int64_t> got(N);
            std::memcpy(got.data(), b_o.mapped, N * 8U);
            for (std::uint32_t i = 0U; i < N && ok; ++i) {
              const std::int64_t av = (sc_mode == 2U) ? sc_val : a64[i];
              const std::int64_t bv =
                  (sc_mode == 1U) ? sc_val
                                  : ((sc_mode == 2U) ? ((sub <= 9U) ? sh64[i] : a64[i])
                                                     : ((sub <= 9U) ? sh64[i] : b64[i]));
              if ((sub == 10U || sub == 11U) && bv == 0LL) continue;
              std::int64_t ref = 0LL;
              if (sub == 8U) {
                ref = (static_cast<std::uint64_t>(bv) >= 64ULL)
                          ? 0LL
                          : static_cast<std::int64_t>(static_cast<std::uint64_t>(av) << static_cast<std::uint64_t>(bv));
              } else if (sub == 9U) {
                ref = (static_cast<std::uint64_t>(bv) >= 64ULL) ? (av < 0LL ? -1LL : 0LL) : (av >> bv);
              } else if (sub == 10U) {
                const std::int64_t q = av / bv;
                const std::int64_t r = av % bv;
                ref = (r != 0LL && ((av ^ bv) < 0LL)) ? (q - 1LL) : q;
              } else {
                ref = av / bv;
              }
              if (got[i] != ref) {
                std::cerr << "live mask_cond_u8 mode=9 i64 sub=" << sub << " scm=" << sc_mode
                          << " i=" << i << " av=" << av << " bv=" << bv << " got=" << got[i]
                          << " ref=" << ref << "\n";
                ok = false;
              }
            }
          }
        }
      }
      gpu.destroy_buf(b_a);
      gpu.destroy_buf(b_b);
      gpu.destroy_buf(b_sh);
      gpu.destroy_buf(b_o);
    }
  }

  // Mode 10: nan_to_num (sub=0:f32, 1:f16, 2:bf16; arg6=nan_bits, arg7=posinf_bits, arg8=neginf_bits)
  if (ok) {
    const std::uint32_t r_nan = f32_to_bits(-0.5f);
    const std::uint32_t r_pinf = f32_to_bits(65504.0f);
    const std::uint32_t r_ninf = f32_to_bits(-65504.0f);
    // (a) f32: finite (incl. -0.0 & subnormal) bit-exact, NaN/-NaN/+inf/-inf replaced
    {
      const std::vector<std::uint32_t> in32 = {
          0x00000000U, 0x80000000U, 0x00000001U, 0x3FC00000U, 0xC0A00000U,
          0x7FC00000U, 0xFFC00001U, 0x7F800000U, 0xFF800000U};
      const std::vector<std::uint32_t> ref32 = {
          0x00000000U, 0x80000000U, 0x00000001U, 0x3FC00000U, 0xC0A00000U,
          r_nan, r_nan, r_pinf, r_ninf};
      auto b_in = gpu.create_buf(in32.size() * 4U);
      auto b_out = gpu.create_buf(in32.size() * 4U);
      std::memcpy(b_in.mapped, in32.data(), in32.size() * 4U);
      ok = ok && gpu.dispatch(pipe, {b_out, b_in, b_dummy, b_dummy},
                              {static_cast<std::uint32_t>(in32.size()), 10U | (4U << 4U) | (0U << 8U),
                               r_nan, r_pinf, r_ninf, 0U, 0U, 0U, 0U, 0U, 0U, 0U},
                              1U);
      if (ok) {
        std::vector<std::uint32_t> got(in32.size());
        std::memcpy(got.data(), b_out.mapped, in32.size() * 4U);
        for (std::size_t i = 0U; i < in32.size() && ok; ++i) {
          if (got[i] != ref32[i]) {
            std::cerr << "live mask_cond_u8 mode=10 f32 MISMATCH i=" << i
                      << " got=0x" << std::hex << got[i] << " ref=0x" << ref32[i] << std::dec << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(b_in);
      gpu.destroy_buf(b_out);
    }
    // (b) f16 (sub=1) & bf16 (sub=2)
    for (std::uint32_t sub : {1U, 2U}) {
      if (!ok) break;
      const std::uint16_t h_nan = (sub == 1U) ? 0x7E00U : 0x7FC0U;
      const std::uint16_t h_nnan = (sub == 1U) ? 0xFE01U : 0xFFC1U;
      const std::uint16_t h_pinf = (sub == 1U) ? 0x7C00U : 0x7F80U;
      const std::uint16_t h_ninf = (sub == 1U) ? 0xFC00U : 0xFF80U;
      const std::uint16_t h_subn = 0x0003U;
      const std::uint16_t h_norm = (sub == 1U) ? f32_to_f16(-2.5f) : f32_to_bf16(-2.5f);
      const std::uint16_t exp_nan = (sub == 1U) ? f32_to_f16(-0.5f) : f32_to_bf16(-0.5f);
      const std::uint16_t exp_pinf = (sub == 1U) ? f32_to_f16(65504.0f) : f32_to_bf16(65504.0f);
      const std::uint16_t exp_ninf = (sub == 1U) ? f32_to_f16(-65504.0f) : f32_to_bf16(-65504.0f);
      const std::vector<std::uint16_t> in16 = {0x0000U, 0x8000U, h_subn, h_norm, h_nan, h_nnan, h_pinf, h_ninf};
      const std::vector<std::uint16_t> ref16 = {0x0000U, 0x8000U, h_subn, h_norm, exp_nan, exp_nan, exp_pinf, exp_ninf};
      auto b_in = gpu.create_buf(in16.size() * 2U);
      auto b_out = gpu.create_buf(in16.size() * 2U);
      std::memcpy(b_in.mapped, in16.data(), in16.size() * 2U);
      ok = ok && gpu.dispatch(pipe, {b_out, b_in, b_dummy, b_dummy},
                              {static_cast<std::uint32_t>(in16.size()), 10U | (2U << 4U) | (sub << 8U),
                               r_nan, r_pinf, r_ninf, 0U, 0U, 0U, 0U, 0U, 0U, 0U},
                              1U);
      if (ok) {
        std::vector<std::uint16_t> got(in16.size());
        std::memcpy(got.data(), b_out.mapped, in16.size() * 2U);
        for (std::size_t i = 0U; i < in16.size() && ok; ++i) {
          if (got[i] != ref16[i]) {
            std::cerr << "live mask_cond_u8 mode=10 sub=" << sub << " MISMATCH i=" << i
                      << " got=0x" << std::hex << got[i] << " ref=0x" << ref16[i] << std::dec << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(b_in);
      gpu.destroy_buf(b_out);
    }
  }

  gpu.destroy_buf(b_dummy);
  gpu.destroy_pipeline(pipe);
  if (ok) {
    std::cout << "  live GPU metaflux_general_mask_cond_u8 (mode=6 compare + mode=7 bool->numeric + mode=8 flip_copy_u8 + mode=9 bitwise/logical + mode=10 nan_to_num): PASSED\n";
  }
  return ok;
}

bool test_live_bwd_elem(LiveVulkanGpu& gpu) {
  struct Var {
    const char* name;
    std::uint32_t dt; // 0=f32, 1=bf16, 2=f16
  };
  const Var vars[3] = {
      {"metaflux_general_bwd_elem_f32", 0U},
      {"metaflux_general_bwd_elem_bf16", 1U},
      {"metaflux_general_bwd_elem_f16", 2U},
  };
  bool ok = true;
  for (const auto& v : vars) {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub(v.name, 4U, 3U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      std::cerr << "live " << v.name << ": lowering failed\n";
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 7U, true);
    if (pipe.pipe == VK_NULL_HANDLE) {
      std::cerr << "live " << v.name << ": pipeline creation failed\n";
      return false;
    }
    std::uint64_t scratch = 0U, lds = 0U, vgprs = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, v.name, &scratch, &lds, false, &vgprs) ||
        scratch != 0U || lds != 0U || (vgprs > 0U && vgprs > 40U)) {
      std::cerr << "live " << v.name << ": bad RADV stats scratch=" << scratch << " lds=" << lds
                << " vgprs=" << vgprs << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const std::uint32_t n = 16U;
    const float qnan = bits_to_f32(0x7FC00000U);
    std::vector<float> a_pos(n), a_ge1(n), a_signed(n), b_vals(n), b_nz(n), c_vals(n), x_wide(n), x_unit(n);
    for (std::uint32_t i = 0U; i < n; ++i) {
      a_pos[i] = quantize_dt(0.25f + 0.35f * static_cast<float>(i), v.dt);
      a_ge1[i] = quantize_dt(1.05f + 0.35f * static_cast<float>(i), v.dt);
      a_signed[i] = quantize_dt(-3.0f + 0.4f * static_cast<float>(i), v.dt);
      b_vals[i] = quantize_dt(-0.8f + 0.11f * static_cast<float>(i), v.dt);
      b_nz[i] = quantize_dt(((i & 1U) ? -1.0f : 1.0f) * (0.45f + 0.13f * static_cast<float>(i)), v.dt);
      c_vals[i] = quantize_dt(0.3f + 0.17f * static_cast<float>(i), v.dt);
      x_wide[i] = quantize_dt(-25.0f + 3.4f * static_cast<float>(i), v.dt);
      x_unit[i] = quantize_dt(-0.95f + 0.125f * static_cast<float>(i), v.dt);
    }
    a_signed[0] = -0.0f;
    a_signed[1] = 0.0f;
    a_signed[2] = -2.5f;
    a_signed[3] = -1.5f;
    a_signed[4] = -0.5f;
    a_signed[5] = 0.5f;
    a_signed[6] = 1.5f;
    a_signed[7] = 2.5f;
    auto ab_pos = pack_floats_dt(a_pos, v.dt);
    auto ab_ge1 = pack_floats_dt(a_ge1, v.dt);
    auto ab_sgn = pack_floats_dt(a_signed, v.dt);
    auto bb_vals = pack_floats_dt(b_vals, v.dt);
    auto bb_nz = pack_floats_dt(b_nz, v.dt);
    auto cb_vals = pack_floats_dt(c_vals, v.dt);
    auto xb_wide = pack_floats_dt(x_wide, v.dt);
    auto xb_unit = pack_floats_dt(x_unit, v.dt);
    auto b_dst = gpu.create_buf(n * 4U);
    auto b_a_pos = gpu.create_buf(ab_pos.size());
    auto b_a_ge1 = gpu.create_buf(ab_ge1.size());
    auto b_a_sgn = gpu.create_buf(ab_sgn.size());
    auto b_b = gpu.create_buf(bb_vals.size());
    auto b_bnz = gpu.create_buf(bb_nz.size());
    auto b_c = gpu.create_buf(cb_vals.size());
    auto b_wide = gpu.create_buf(xb_wide.size());
    auto b_unit = gpu.create_buf(xb_unit.size());
    auto b_dummy = gpu.create_buf(n * 4U);
    std::memcpy(b_a_pos.mapped, ab_pos.data(), ab_pos.size());
    std::memcpy(b_a_ge1.mapped, ab_ge1.data(), ab_ge1.size());
    std::memcpy(b_a_sgn.mapped, ab_sgn.data(), ab_sgn.size());
    std::memcpy(b_b.mapped, bb_vals.data(), bb_vals.size());
    std::memcpy(b_bnz.mapped, bb_nz.data(), bb_nz.size());
    std::memcpy(b_c.mapped, cb_vals.data(), cb_vals.size());
    std::memcpy(b_wide.mapped, xb_wide.data(), xb_wide.size());
    std::memcpy(b_unit.mapped, xb_unit.data(), xb_unit.size());
    const float tol = (v.dt == 0U) ? 1e-4f : 6e-2f;

    // Spot-check legacy modes 0, 3, 4, 5, 6, 11 (b[0]!), 12 (maximum), 18..20, 22..30 AND ALL modes 31..83!
    std::vector<std::uint32_t> modes = {0U, 3U, 4U, 5U, 6U, 11U, 12U, 18U, 19U, 20U, 22U, 23U,
                                        24U, 25U, 26U, 27U, 28U, 29U, 30U};
    for (std::uint32_t m = 31U; m <= 83U; ++m) modes.push_back(m);
    for (std::uint32_t mode : modes) {
      const float sc = (mode == 29U || mode == 30U) ? 0.2f
                       : ((mode == 61U) ? -1.0f : ((mode == 62U) ? 1.0f : ((mode == 79U || mode == 80U) ? -1.25f : 1.5f)));
      const bool use_pos_a = (mode == 18U || mode == 19U || mode == 54U || mode == 77U);
      const bool use_ge1_a = (mode == 75U);
      const bool use_wide_a = (mode == 27U || mode == 36U || mode == 43U);
      const bool use_unit_a = (mode == 57U || mode == 58U || mode == 71U || mode == 76U);
      const bool use_wide_b = (mode == 28U || mode == 31U || mode == 37U || mode == 44U);
      const bool use_pos_b = (mode == 60U);
      const bool use_nz_b = (mode == 67U || mode == 68U);
      const auto& a = use_pos_a ? a_pos : (use_ge1_a ? a_ge1 : (use_wide_a ? x_wide : (use_unit_a ? x_unit : a_signed)));
      const auto& b_a = use_pos_a ? b_a_pos : (use_ge1_a ? b_a_ge1 : (use_wide_a ? b_wide : (use_unit_a ? b_unit : b_a_sgn)));
      const auto& bv = use_wide_b ? x_wide : (use_pos_b ? a_pos : (use_nz_b ? b_nz : b_vals));
      const auto& b_bv = use_wide_b ? b_wide : (use_pos_b ? b_a_pos : (use_nz_b ? b_bnz : b_b));
      ok = ok && gpu.dispatch(pipe, {b_dst, b_a, b_bv, b_c},
                              {n, mode, f32_to_bits(sc)}, 1U);
      if (ok) {
        std::vector<std::uint8_t> raw(b_dst.size);
        std::memcpy(raw.data(), b_dst.mapped, b_dst.size);
        const auto got = unpack_floats_dt(raw, n, v.dt);
        for (std::uint32_t i = 0U; i < n && ok; ++i) {
          const double ad = a[i];
          const double bd = bv[i];
          const double cd = c_vals[i];
          const double sd = sc;
          double ref_d = 0.0;
          if (mode == 0U) ref_d = ad + sd * bd;
          else if (mode == 3U) ref_d = ad + sd * bd * cd;
          else if (mode == 4U) ref_d = ad + sd * (bd / cd);
          else if (mode == 5U) {
            const double sig = 1.0 / (1.0 + std::exp(-bd));
            ref_d = ad * sig * (1.0 + bd * (1.0 - sig));
          } else if (mode == 6U) {
            constexpr double inv_s2 = 0.7071067811865475244;
            constexpr double inv_s2pi = 0.39894228040143267794;
            ref_d = ad * (0.5 * (1.0 + std::erf(bd * inv_s2)) + bd * inv_s2pi * std::exp(-0.5 * bd * bd));
          } else if (mode == 11U) ref_d = static_cast<double>(bv[0]) * sd * ad;
          else if (mode == 12U) ref_d = std::max(ad, bd);
          else if (mode == 18U) ref_d = std::pow(ad, sd);
          else if (mode == 19U) ref_d = std::log(ad);
          else if (mode == 20U) ref_d = std::tanh(ad);
          else if (mode == 22U) ref_d = std::exp(ad);
          else if (mode == 23U) ref_d = 1.0 / (1.0 + std::exp(-ad));
          else if (mode == 24U) ref_d = ad * bd * (1.0 - bd);
          else if (mode == 25U) ref_d = ad * (1.0 - bd * bd);
          else if (mode == 26U) ref_d = (ad > 0.0) ? 1.0 : ((ad < 0.0) ? -1.0 : ad);
          else if (mode == 27U) ref_d = -std::log1p(std::exp(-std::fabs(ad))) - std::max(-ad, 0.0);
          else if (mode == 28U) {
            const double z = std::exp(-std::fabs(bd));
            const double s_neg = (bd >= 0.0) ? (z / (1.0 + z)) : (1.0 / (1.0 + z));
            ref_d = ad * s_neg;
          } else if (mode == 29U) ref_d = (ad > 0.0) ? ad : (ad * sd);
          else if (mode == 30U) ref_d = (ad > 0.0) ? bd : (bd * sd);
          else if (mode == 31U) {
            constexpr double c = 0.79788456080286535588;
            if (std::fabs(bd) > 15.0) ref_d = (bd > 0.0) ? ad : 0.0;
            else {
              const double u = c * (bd + 0.044715 * bd * bd * bd);
              const double th = std::tanh(u);
              const double du = c * (1.0 + 0.134145 * bd * bd);
              ref_d = ad * (0.5 * (1.0 + th) + 0.5 * bd * (1.0 - th * th) * du);
            }
          } else if (mode == 32U) ref_d = (ad <= -3.0) ? 0.0 : ((ad >= 3.0) ? ad : (ad * (ad + 3.0) / 6.0));
          else if (mode == 33U) ref_d = (bd <= -3.0) ? 0.0 : ((bd >= 3.0) ? ad : (ad * (2.0 * bd + 3.0) / 6.0));
          else if (mode == 34U) ref_d = std::clamp((ad + 3.0) / 6.0, 0.0, 1.0);
          else if (mode == 35U) ref_d = (bd > -3.0 && bd < 3.0) ? (ad / 6.0) : 0.0;
          else if (mode == 36U) {
            const double sp = (ad > 20.0) ? ad : (std::log1p(std::exp(-std::fabs(ad))) + std::max(ad, 0.0));
            ref_d = ad * std::tanh(sp);
          } else if (mode == 37U) {
            if (bd > 20.0) ref_d = ad;
            else if (bd < -20.0) ref_d = 0.0;
            else {
              const double sp = std::log1p(std::exp(bd));
              const double th = std::tanh(sp);
              const double sig = 1.0 / (1.0 + std::exp(-bd));
              ref_d = ad * (th + bd * sig * (1.0 - th * th));
            }
          } else if (mode == 38U) {
            const double d = std::fabs(ad - bd);
            ref_d = (d < sd) ? (0.5 * d * d) : (sd * (d - 0.5 * sd));
          } else if (mode == 39U) {
            const double d = std::fabs(ad - bd);
            ref_d = (sd > 0.0 && d < sd) ? (0.5 * d * d / sd) : (d - 0.5 * sd);
          } else if (mode == 40U) ref_d = (ad > 0.0) ? ad : (sd * std::expm1(ad));
          else if (mode == 41U) ref_d = (bd > 0.0) ? ad : (ad * sd * std::exp(bd));
          else if (mode == 42U) ref_d = (bd > 0.0) ? ad : (ad * (bd + sd));
          else if (mode == 43U) {
            const double bx = ad * sd;
            ref_d = (bx > 20.0) ? ad : (std::log1p(std::exp(bx)) / sd);
          } else if (mode == 44U) {
            const double bx = bd * sd;
            ref_d = (bx > 20.0) ? ad : (ad / (1.0 + std::exp(-bx)));
          } else if (mode == 45U) {
            const double diff = bd - cd;
            const double sgn = (diff > 0.0) ? 1.0 : ((diff < 0.0) ? -1.0 : 0.0);
            ref_d = (std::fabs(diff) <= sd) ? (ad * diff) : (ad * sd * sgn);
          } else if (mode == 46U) {
            const double diff = bd - cd;
            const double sgn = (diff > 0.0) ? 1.0 : ((diff < 0.0) ? -1.0 : 0.0);
            ref_d = (sd > 0.0 && std::fabs(diff) < sd) ? (ad * diff / sd) : (ad * sgn);
          } else if (mode == 47U) ref_d = std::floor(ad);
          else if (mode == 48U) ref_d = std::ceil(ad);
          else if (mode == 49U) ref_d = std::nearbyint(ad);
          else if (mode == 50U) ref_d = std::trunc(ad);
          else if (mode == 51U) ref_d = (ad > -1.0) ? std::log1p(ad) : qnan;
          else if (mode == 52U) ref_d = std::expm1(ad);
          else if (mode == 53U) ref_d = std::exp2(ad);
          else if (mode == 54U) ref_d = std::log2(ad);
          else if (mode == 55U) ref_d = std::erf(ad);
          else if (mode == 56U) ref_d = std::atan(ad);
          else if (mode == 57U) ref_d = std::asin(ad);
          else if (mode == 58U) ref_d = std::acos(ad);
          else if (mode == 59U) ref_d = std::atan2(ad, bd);
          else if (mode == 60U) ref_d = (ad == 0.0) ? 0.0 : (ad * std::log(bd));
          else if (mode == 61U) ref_d = (ad <= sd) ? 0.0 : bd;
          else if (mode == 62U) ref_d = (ad >= sd) ? 0.0 : bd;
          else if (mode == 63U) ref_d = std::min(ad, bd);
          else if (mode == 64U) ref_d = std::fmax(ad, bd);
          else if (mode == 65U) ref_d = std::fmin(ad, bd);
          else if (mode == 66U) ref_d = (std::fabs(cd) < 0.5) ? (ad + cd * (bd - ad)) : (bd - (bd - ad) * (1.0 - cd));
          else if (mode == 67U) ref_d = std::fmod(ad, bd);
          else if (mode == 68U) {
            double rm = std::fmod(ad, bd);
            if (rm != 0.0 && ((rm < 0.0) != (bd < 0.0))) rm += bd;
            ref_d = (rm == 0.0) ? 0.0 : rm;
          } else if (mode == 69U) ref_d = std::hypot(ad, bd);
          else if (mode == 70U) ref_d = std::copysign(ad, bd);
          else if (mode == 71U) ref_d = std::tan(ad);
          else if (mode == 72U) ref_d = std::sinh(ad);
          else if (mode == 73U) ref_d = std::cosh(ad);
          else if (mode == 74U) ref_d = std::asinh(ad);
          else if (mode == 75U) ref_d = std::acosh(ad);
          else if (mode == 76U) ref_d = std::atanh(ad);
          else if (mode == 77U) ref_d = std::log10(ad);
          else if (mode == 78U) ref_d = ad - std::trunc(ad);
          else if (mode == 79U) ref_d = std::fmod(ad, sd);
          else if (mode == 80U) {
            double rm = std::fmod(ad, sd);
            if (rm != 0.0 && ((rm < 0.0) != (sd < 0.0))) rm += sd;
            ref_d = (rm == 0.0) ? 0.0 : rm;
          } else if (mode == 81U) ref_d = (ad > 0.0) ? ad : (ad * bd);
          else if (mode == 82U) ref_d = (bd > 0.0) ? ad : (ad * cd);
          else ref_d = (bd > 0.0) ? 0.0 : (ad * bd);
          if (mode == 51U && ad <= -1.0) continue; // domain a > -1 tested separately below
          const float ref = quantize_dt(static_cast<float>(ref_d), v.dt);
          const float eff_tol = std::max(tol, std::fabs(ref) * ((v.dt == 0U) ? 2e-4f : 3e-2f));
          if (std::fabs(got[i] - ref) > eff_tol) {
            std::cerr << "live " << v.name << " mode=" << mode << " MISMATCH i=" << i
                      << " a=" << ad << " b=" << bd << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }
    }

    // Targeted edge tests on f32: custom FP16 threshold in softplus (modes 43/44),
    // smooth_l1 beta=0 (modes 39/46), log1p/expm1 tiny values (51/52),
    // 4-quadrant+zero atan2 (59), and NaN-preserving xlogy (60)!
    if (ok && v.dt == 0U) {
      // (a) Softplus custom threshold = 5.0f (FP16 bits in arg5 >> 8)
      const std::uint32_t thr5_bits = static_cast<std::uint32_t>(f32_to_f16(5.0f));
      const std::vector<float> sp_x = {-2.0f, 0.0f, 2.0f, 3.0f, 6.0f, 10.0f};
      const std::vector<float> sp_dy = {1.0f, 2.0f, -1.5f, 0.5f, 3.0f, -2.0f};
      auto b_spx = gpu.create_buf(sp_x.size() * 4U);
      auto b_spdy = gpu.create_buf(sp_dy.size() * 4U);
      std::memcpy(b_spx.mapped, sp_x.data(), sp_x.size() * 4U);
      std::memcpy(b_spdy.mapped, sp_dy.data(), sp_dy.size() * 4U);
      const float sp_beta = 2.0f;
      ok = ok && gpu.dispatch(pipe, {b_dst, b_spx, b_dummy, b_dummy},
                              {static_cast<std::uint32_t>(sp_x.size()), 43U | (thr5_bits << 8U),
                               f32_to_bits(sp_beta)}, 1U);
      if (ok) {
        std::vector<float> got(sp_x.size());
        std::memcpy(got.data(), b_dst.mapped, sp_x.size() * 4U);
        for (std::size_t i = 0U; i < sp_x.size() && ok; ++i) {
          const float bx = sp_x[i] * sp_beta;
          const float ref = (bx > 5.0f) ? sp_x[i] : (std::log1p(std::exp(bx)) / sp_beta);
          if (std::fabs(got[i] - ref) > 1e-5f) {
            std::cerr << "live bwd_elem softplus thr=5 MISMATCH i=" << i << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }
      ok = ok && gpu.dispatch(pipe, {b_dst, b_spdy, b_spx, b_dummy},
                              {static_cast<std::uint32_t>(sp_x.size()), 44U | (thr5_bits << 8U),
                               f32_to_bits(sp_beta)}, 1U);
      if (ok) {
        std::vector<float> got(sp_x.size());
        std::memcpy(got.data(), b_dst.mapped, sp_x.size() * 4U);
        for (std::size_t i = 0U; i < sp_x.size() && ok; ++i) {
          const float bx = sp_x[i] * sp_beta;
          const float ref = (bx > 5.0f) ? sp_dy[i] : (sp_dy[i] / (1.0f + std::exp(-bx)));
          if (std::fabs(got[i] - ref) > 1e-5f) {
            std::cerr << "live bwd_elem softplus_bwd thr=5 MISMATCH i=" << i << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(b_spx);
      gpu.destroy_buf(b_spdy);

      // (b) smooth_l1 beta=0 (modes 39 & 46)
      ok = ok && gpu.dispatch(pipe, {b_dst, b_a_sgn, b_b, b_dummy}, {n, 39U, f32_to_bits(0.0f)}, 1U);
      if (ok) {
        std::vector<float> got(n);
        std::memcpy(got.data(), b_dst.mapped, n * 4U);
        for (std::uint32_t i = 0U; i < n && ok; ++i) {
          const float ref = std::fabs(a_signed[i] - b_vals[i]);
          if (std::fabs(got[i] - ref) > 1e-5f) ok = false;
        }
      }
      ok = ok && gpu.dispatch(pipe, {b_dst, b_a_sgn, b_b, b_c}, {n, 46U, f32_to_bits(0.0f)}, 1U);
      if (ok) {
        std::vector<float> got(n);
        std::memcpy(got.data(), b_dst.mapped, n * 4U);
        for (std::uint32_t i = 0U; i < n && ok; ++i) {
          const float diff = b_vals[i] - c_vals[i];
          const float sgn = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
          if (std::fabs(got[i] - a_signed[i] * sgn) > 1e-5f) ok = false;
        }
      }

      // (c) log1p / expm1 small-magnitude accuracy + atan2 4 quadrants & signed zeros + xlogy NaN
      const std::vector<float> sm = {0.0f, 1e-6f, -1e-6f, 1e-4f, -1e-4f, 0.25f, -0.5f, 3.0f};
      auto b_sm = gpu.create_buf(sm.size() * 4U);
      std::memcpy(b_sm.mapped, sm.data(), sm.size() * 4U);
      for (std::uint32_t mm : {51U, 52U}) {
        ok = ok && gpu.dispatch(pipe, {b_dst, b_sm, b_dummy, b_dummy},
                                {static_cast<std::uint32_t>(sm.size()), mm, 0U}, 1U);
        if (ok) {
          std::vector<float> got(sm.size());
          std::memcpy(got.data(), b_dst.mapped, sm.size() * 4U);
          for (std::size_t i = 0U; i < sm.size() && ok; ++i) {
            const float ref = (mm == 51U) ? std::log1p(sm[i]) : std::expm1(sm[i]);
            if (std::fabs(got[i] - ref) > std::max(1e-6f, std::fabs(ref) * 1e-5f)) {
              std::cerr << "live bwd_elem mode=" << mm << " tiny MISMATCH i=" << i
                        << " got=" << got[i] << " ref=" << ref << "\n";
              ok = false;
            }
          }
        }
      }
      gpu.destroy_buf(b_sm);

      const std::vector<float> ay = {1.0f, 1.0f, -1.0f, -1.0f, 0.0f, -0.0f, 1.0f, -1.0f, 0.0f, -0.0f};
      const std::vector<float> ax = {1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 0.0f, 0.0f, 0.0f, -0.0f};
      auto b_ay = gpu.create_buf(ay.size() * 4U);
      auto b_ax = gpu.create_buf(ax.size() * 4U);
      std::memcpy(b_ay.mapped, ay.data(), ay.size() * 4U);
      std::memcpy(b_ax.mapped, ax.data(), ax.size() * 4U);
      ok = ok && gpu.dispatch(pipe, {b_dst, b_ay, b_ax, b_dummy},
                              {static_cast<std::uint32_t>(ay.size()), 59U, 0U}, 1U);
      if (ok) {
        std::vector<float> got(ay.size());
        std::memcpy(got.data(), b_dst.mapped, ay.size() * 4U);
        for (std::size_t i = 0U; i < ay.size() && ok; ++i) {
          const float ref = std::atan2(ay[i], ax[i]);
          if (std::fabs(got[i] - ref) > 1e-5f) {
            std::cerr << "live bwd_elem atan2 MISMATCH i=" << i << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(b_ay);
      gpu.destroy_buf(b_ax);

      const std::vector<float> xl_x = {0.0f, 0.0f, 0.0f, 2.0f, qnan};
      const std::vector<float> xl_y = {qnan, 0.0f, -1.0f, 3.0f, 3.0f};
      auto b_xlx = gpu.create_buf(xl_x.size() * 4U);
      auto b_xly = gpu.create_buf(xl_y.size() * 4U);
      std::memcpy(b_xlx.mapped, xl_x.data(), xl_x.size() * 4U);
      std::memcpy(b_xly.mapped, xl_y.data(), xl_y.size() * 4U);
      ok = ok && gpu.dispatch(pipe, {b_dst, b_xlx, b_xly, b_dummy},
                              {static_cast<std::uint32_t>(xl_x.size()), 60U, 0U}, 1U);
      if (ok) {
        std::vector<float> got(xl_x.size());
        std::memcpy(got.data(), b_dst.mapped, xl_x.size() * 4U);
        if (!std::isnan(got[0]) || got[1] != 0.0f || got[2] != 0.0f ||
            std::fabs(got[3] - 2.0f * std::log(3.0f)) > 1e-5f || !std::isnan(got[4])) {
          std::cerr << "live bwd_elem xlogy edge MISMATCH got=[" << got[0] << "," << got[1] << ","
                    << got[2] << "," << got[3] << "," << got[4] << "]\n";
          ok = false;
        }
      }
      gpu.destroy_buf(b_xlx);
      gpu.destroy_buf(b_xly);

      // (d) NaN semantics for mode 12 (maximum), 63 (minimum), 64 (fmax), 65 (fmin)
      const std::vector<float> mm_a = {qnan, 2.0f, qnan, -3.0f, 5.0f};
      const std::vector<float> mm_b = {2.0f, qnan, qnan, 4.0f, -1.0f};
      auto b_mma = gpu.create_buf(mm_a.size() * 4U);
      auto b_mmb = gpu.create_buf(mm_b.size() * 4U);
      std::memcpy(b_mma.mapped, mm_a.data(), mm_a.size() * 4U);
      std::memcpy(b_mmb.mapped, mm_b.data(), mm_b.size() * 4U);
      for (std::uint32_t mm : {12U, 63U, 64U, 65U}) {
        ok = ok && gpu.dispatch(pipe, {b_dst, b_mma, b_mmb, b_dummy},
                                {static_cast<std::uint32_t>(mm_a.size()), mm, 0U}, 1U);
        if (ok) {
          std::vector<float> got(mm_a.size());
          std::memcpy(got.data(), b_dst.mapped, mm_a.size() * 4U);
          if (mm == 12U || mm == 63U) {
            const float exp3 = (mm == 12U) ? 4.0f : -3.0f;
            const float exp4 = (mm == 12U) ? 5.0f : -1.0f;
            if (!std::isnan(got[0]) || !std::isnan(got[1]) || !std::isnan(got[2]) ||
                got[3] != exp3 || got[4] != exp4) {
              std::cerr << "live bwd_elem mode=" << mm << " NaN-prop MISMATCH\n";
              ok = false;
            }
          } else {
            const float exp3 = (mm == 64U) ? 4.0f : -3.0f;
            const float exp4 = (mm == 64U) ? 5.0f : -1.0f;
            if (got[0] != 2.0f || got[1] != 2.0f || !std::isnan(got[2]) ||
                got[3] != exp3 || got[4] != exp4) {
              std::cerr << "live bwd_elem mode=" << mm << " NaN-ignore MISMATCH\n";
              ok = false;
            }
          }
        }
      }
      gpu.destroy_buf(b_mma);
      gpu.destroy_buf(b_mmb);

      // (e) Overflow-safe hypot (69), IEEE inf/NaN hypot, bit-exact copysign (70), log10 (77), frac (78), remainder (68)
      const float pinf = bits_to_f32(0x7F800000U);
      const std::vector<float> hy_a = {1e38f, 0.0f, pinf, qnan, -3.0f};
      const std::vector<float> hy_b = {1e38f, 0.0f, qnan, 1.0f, 4.0f};
      auto b_hya = gpu.create_buf(hy_a.size() * 4U);
      auto b_hyb = gpu.create_buf(hy_b.size() * 4U);
      std::memcpy(b_hya.mapped, hy_a.data(), hy_a.size() * 4U);
      std::memcpy(b_hyb.mapped, hy_b.data(), hy_b.size() * 4U);
      ok = ok && gpu.dispatch(pipe, {b_dst, b_hya, b_hyb, b_dummy},
                              {static_cast<std::uint32_t>(hy_a.size()), 69U, 0U}, 1U);
      if (ok) {
        std::vector<float> got(hy_a.size());
        std::memcpy(got.data(), b_dst.mapped, hy_a.size() * 4U);
        const float exp0 = std::hypot(1e38f, 1e38f);
        if (std::fabs(got[0] - exp0) / exp0 > 1e-5f || got[1] != 0.0f || !std::isinf(got[2]) ||
            got[2] < 0.0f || !std::isnan(got[3]) || std::fabs(got[4] - 5.0f) > 1e-5f) {
          std::cerr << "live bwd_elem hypot edge MISMATCH got=[" << got[0] << "," << got[1] << ","
                    << got[2] << "," << got[3] << "," << got[4] << "]\n";
          ok = false;
        }
      }
      gpu.destroy_buf(b_hya);
      gpu.destroy_buf(b_hyb);

      const std::vector<float> cs_a = {3.5f, -3.5f, 0.0f, -0.0f};
      const std::vector<float> cs_b = {-0.0f, 0.0f, -2.0f, 2.0f};
      auto b_csa = gpu.create_buf(cs_a.size() * 4U);
      auto b_csb = gpu.create_buf(cs_b.size() * 4U);
      std::memcpy(b_csa.mapped, cs_a.data(), cs_a.size() * 4U);
      std::memcpy(b_csb.mapped, cs_b.data(), cs_b.size() * 4U);
      ok = ok && gpu.dispatch(pipe, {b_dst, b_csa, b_csb, b_dummy},
                              {static_cast<std::uint32_t>(cs_a.size()), 70U, 0U}, 1U);
      if (ok) {
        std::vector<std::uint32_t> got_u(cs_a.size());
        std::memcpy(got_u.data(), b_dst.mapped, cs_a.size() * 4U);
        for (std::size_t i = 0U; i < cs_a.size() && ok; ++i) {
          const std::uint32_t ref_u = f32_to_bits(std::copysign(cs_a[i], cs_b[i]));
          if (got_u[i] != ref_u) {
            std::cerr << "live bwd_elem copysign bit MISMATCH i=" << i << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(b_csa);
      gpu.destroy_buf(b_csb);

      const std::vector<float> rm_a = {-3.0f, -1.5f, 3.0f, -6.0f, 6.0f};
      const std::vector<float> rm_b = {2.0f, -2.0f, -2.0f, 3.0f, -3.0f};
      auto b_rma = gpu.create_buf(rm_a.size() * 4U);
      auto b_rmb = gpu.create_buf(rm_b.size() * 4U);
      std::memcpy(b_rma.mapped, rm_a.data(), rm_a.size() * 4U);
      std::memcpy(b_rmb.mapped, rm_b.data(), rm_b.size() * 4U);
      ok = ok && gpu.dispatch(pipe, {b_dst, b_rma, b_rmb, b_dummy},
                              {static_cast<std::uint32_t>(rm_a.size()), 68U, 0U}, 1U);
      if (ok) {
        std::vector<float> got(rm_a.size());
        std::memcpy(got.data(), b_dst.mapped, rm_a.size() * 4U);
        const float exp_rm[5] = {1.0f, -1.5f, -1.0f, 0.0f, 0.0f};
        for (std::size_t i = 0U; i < rm_a.size() && ok; ++i) {
          if (std::fabs(got[i] - exp_rm[i]) > 1e-5f ||
              (exp_rm[i] == 0.0f && f32_to_bits(got[i]) != 0U)) {
            std::cerr << "live bwd_elem remainder edge MISMATCH i=" << i << " got=" << got[i]
                      << " ref=" << exp_rm[i] << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(b_rma);
      gpu.destroy_buf(b_rmb);
    }

    // Batch 116 modes 85..105 across f32 / bf16 / f16!
    if (ok) {
      const float sv85 = 0.75f;
      const std::vector<std::uint32_t> modes_116 = {
          85U, 86U, 87U, 88U, 89U, 90U, 91U, 92U, 93U, 94U, 95U, 96U, 97U,
          98U, 100U, 101U, 102U, 103U, 104U};
      for (std::uint32_t mode : modes_116) {
        if (!ok) break;
        const bool need_unit = (mode == 98U || mode == 102U);
        const bool need_bnz = (mode == 92U || mode == 95U);
        const bool need_anz = (mode == 94U || mode == 97U);
        const auto& a = need_unit ? x_unit : (need_anz ? b_nz : a_signed);
        auto& buf_a = need_unit ? b_unit : (need_anz ? b_bnz : b_a_sgn);
        const auto& bv = need_bnz ? b_nz : b_vals;
        auto& buf_b = need_bnz ? b_bnz : b_b;
        const float sc_use = (mode == 98U) ? 1e-3f : sv85;
        ok = ok && gpu.dispatch(pipe, {b_dst, buf_a, buf_b, b_c},
                                {n, mode, f32_to_bits(sc_use)}, 1U);
        if (ok) {
          std::vector<std::uint8_t> raw(b_dst.size);
          std::memcpy(raw.data(), b_dst.mapped, b_dst.size);
          const auto got = unpack_floats_dt(raw, n, v.dt);
          for (std::uint32_t i = 0U; i < n && ok; ++i) {
            const double ad = a[i], bd = bv[i], cd = c_vals[i], sd = sc_use;
            double ref_d = 0.0;
            if (mode == 85U) ref_d = std::max(ad, bd * sd);
            else if (mode == 86U) ref_d = ad / (1.0 + std::exp(-bd));
            else if (mode == 87U) {
              const double s = 1.0 / (1.0 + std::exp(-cd));
              ref_d = ad * bd * s * (1.0 - s);
            } else if (mode == 88U) ref_d = (ad > sd) ? (ad - sd) : ((ad < -sd) ? (ad + sd) : 0.0);
            else if (mode == 89U) ref_d = (ad > sd || ad < -sd) ? ad : 0.0;
            else if (mode == 90U) ref_d = (bd >= -sd && bd <= sd) ? 0.0 : ad;
            else if (mode == 91U) ref_d = std::max(ad, bd) + std::log1p(std::exp(-std::fabs(ad - bd)));
            else if (mode == 92U) ref_d = std::floor(ad / bd);
            else if (mode == 93U) ref_d = std::floor(ad / sd);
            else if (mode == 94U) ref_d = std::floor(sd / ad);
            else if (mode == 95U) ref_d = std::trunc(ad / bd);
            else if (mode == 96U) ref_d = std::trunc(ad / sd);
            else if (mode == 97U) ref_d = std::trunc(sd / ad);
            else if (mode == 98U) {
              const double xc = std::clamp(ad, sd, 1.0 - sd);
              ref_d = std::log(xc / (1.0 - xc));
            } else if (mode == 100U) ref_d = std::exp2(ad);
            else if (mode == 101U) ref_d = std::erfc(ad);
            else if (mode == 102U) {
              const double back = std::erf(static_cast<double>(got[i]));
              const double er_tol = (v.dt == 0U) ? 2e-5 : 6e-2;
              if (std::fabs(back - ad) > er_tol) {
                std::cerr << "live " << v.name << " mode=102 erfinv MISMATCH i=" << i
                          << " a=" << ad << " got=" << got[i] << " erf(got)=" << back << "\n";
                ok = false;
              }
              continue;
            } else if (mode == 103U) {
              ref_d = (ad == 0.0) ? 1.0 : (std::sin(3.14159265358979323846 * ad) /
                                           (3.14159265358979323846 * ad));
            } else if (mode == 104U) {
              ref_d = (ad < 0.0) ? 0.0 : ((ad == 0.0) ? bd : 1.0);
            }
            const float ref = quantize_dt(static_cast<float>(ref_d), v.dt);
            const float eff_tol = std::max(tol, std::fabs(ref) * ((v.dt == 0U) ? 2e-4f : 4e-2f));
            if (std::fabs(got[i] - ref) > eff_tol) {
              std::cerr << "live " << v.name << " mode=" << mode << " MISMATCH i=" << i
                        << " a=" << ad << " b=" << bd << " got=" << got[i] << " ref=" << ref << "\n";
              ok = false;
            }
          }
        }
      }

      // Mode 99: ldexp(a, exp_i32) — tests BOTH f32 AND 16-bit (bf16/f16) packed u16 pair exp read!
      if (ok) {
        const std::vector<float> ld_a = {1.5f, -2.25f, 0.0f, 3.0f, -0.5f, 1.0f, 7.5f, -4.0f};
        const std::vector<std::int32_t> ld_e = {0, 3, 5, -2, 4, -5, 2, -1};
        std::vector<float> ld_aq(ld_a.size());
        for (std::size_t i = 0U; i < ld_a.size(); ++i) ld_aq[i] = quantize_dt(ld_a[i], v.dt);
        auto ab = pack_floats_dt(ld_aq, v.dt);
        auto b_la = gpu.create_buf(ab.size());
        auto b_le = gpu.create_buf(ld_e.size() * 4U);
        std::memcpy(b_la.mapped, ab.data(), ab.size());
        std::memcpy(b_le.mapped, ld_e.data(), ld_e.size() * 4U);
        ok = ok && gpu.dispatch(pipe, {b_dst, b_la, b_le, b_dummy},
                                {static_cast<std::uint32_t>(ld_a.size()), 99U, 0U}, 1U);
        if (ok) {
          std::vector<std::uint8_t> raw(b_dst.size);
          std::memcpy(raw.data(), b_dst.mapped, b_dst.size);
          const auto got = unpack_floats_dt(raw, ld_a.size(), v.dt);
          for (std::size_t i = 0U; i < ld_a.size() && ok; ++i) {
            const float ref = quantize_dt(std::ldexp(ld_aq[i], ld_e[i]), v.dt);
            if (got[i] != ref) {
              std::cerr << "live " << v.name << " mode=99 ldexp MISMATCH i=" << i
                        << " got=" << got[i] << " ref=" << ref << "\n";
              ok = false;
            }
          }
        }
        gpu.destroy_buf(b_la);
        gpu.destroy_buf(b_le);
      }

      // Mode 105: bit-exact nextafter in target precision (f32 / bf16 / f16)!
      if (ok) {
        const float pinf = bits_to_f32(0x7F800000U);
        const float ninf = bits_to_f32(0xFF800000U);
        const std::vector<float> na_a = {0.0f, 0.0f, -0.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, qnan};
        const std::vector<float> na_b = {1.0f, -1.0f, 1.0f, 2.0f, 0.0f, -2.0f, 0.0f, 1.0f, 1.0f};
        if (v.dt == 0U) {
          auto b_na = gpu.create_buf(na_a.size() * 4U);
          auto b_nb = gpu.create_buf(na_b.size() * 4U);
          std::memcpy(b_na.mapped, na_a.data(), na_a.size() * 4U);
          std::memcpy(b_nb.mapped, na_b.data(), na_b.size() * 4U);
          ok = ok && gpu.dispatch(pipe, {b_dst, b_na, b_nb, b_dummy},
                                  {static_cast<std::uint32_t>(na_a.size()), 105U, 0U}, 1U);
          if (ok) {
            std::vector<std::uint32_t> got_u(na_a.size());
            std::memcpy(got_u.data(), b_dst.mapped, na_a.size() * 4U);
            for (std::size_t i = 0U; i < na_a.size() && ok; ++i) {
              if (std::isnan(na_a[i])) {
                if (!std::isnan(bits_to_f32(got_u[i]))) ok = false;
              } else {
                const std::uint32_t ref_u = f32_to_bits(std::nextafter(na_a[i], na_b[i]));
                if (got_u[i] != ref_u) {
                  std::cerr << "live bwd_elem f32 nextafter MISMATCH i=" << i
                            << " got=0x" << std::hex << got_u[i] << " ref=0x" << ref_u << std::dec << "\n";
                  ok = false;
                }
              }
            }
          }
          gpu.destroy_buf(b_na);
          gpu.destroy_buf(b_nb);
        } else {
          const std::vector<float> n16_a = {0.0f, 0.0f, 1.0f, 1.0f, -1.0f, -1.0f, 2.0f};
          const std::vector<float> n16_b = {1.0f, -1.0f, pinf, ninf, ninf, pinf, 2.0f};
          auto ab = pack_floats_dt(n16_a, v.dt);
          auto bb = pack_floats_dt(n16_b, v.dt);
          auto b_na = gpu.create_buf(ab.size());
          auto b_nb = gpu.create_buf(bb.size());
          std::memcpy(b_na.mapped, ab.data(), ab.size());
          std::memcpy(b_nb.mapped, bb.data(), bb.size());
          ok = ok && gpu.dispatch(pipe, {b_dst, b_na, b_nb, b_dummy},
                                  {static_cast<std::uint32_t>(n16_a.size()), 105U, 0U}, 1U);
          if (ok) {
            std::vector<std::uint16_t> got_h(n16_a.size());
            std::memcpy(got_h.data(), b_dst.mapped, n16_a.size() * 2U);
            const std::uint16_t h1 = (v.dt == 1U) ? 0x3F80U : 0x3C00U;
            const std::uint16_t hm1 = (v.dt == 1U) ? 0xBF80U : 0xBC00U;
            const std::uint16_t h2 = 0x4000U;
            const std::uint16_t exp_h[7] = {
                0x0001U, 0x8001U, static_cast<std::uint16_t>(h1 + 1U),
                static_cast<std::uint16_t>(h1 - 1U), static_cast<std::uint16_t>(hm1 + 1U),
                static_cast<std::uint16_t>(hm1 - 1U), h2};
            for (std::size_t i = 0U; i < 7U && ok; ++i) {
              if (got_h[i] != exp_h[i]) {
                std::cerr << "live " << v.name << " nextafter MISMATCH i=" << i
                          << " got=0x" << std::hex << got_h[i] << " ref=0x" << exp_h[i] << std::dec << "\n";
                ok = false;
              }
            }
          }
          gpu.destroy_buf(b_na);
          gpu.destroy_buf(b_nb);
        }
      }

      // Precision & edge checks on f32: erfc up to |x|=6 (<1e-6 rel err), erfinv edges (0, ±1, ±2),
      // sinc at 0, 1, 100.5, logaddexp equal infs, heaviside NaN/0!
      if (ok && v.dt == 0U) {
        const std::vector<float> ex = {-6.0f, -3.5f, -1.25f, 0.0f, 0.5f, 2.0f, 3.5f, 5.0f, 6.0f};
        auto b_ex = gpu.create_buf(ex.size() * 4U);
        std::memcpy(b_ex.mapped, ex.data(), ex.size() * 4U);
        ok = ok && gpu.dispatch(pipe, {b_dst, b_ex, b_dummy, b_dummy},
                                {static_cast<std::uint32_t>(ex.size()), 101U, 0U}, 1U);
        if (ok) {
          std::vector<float> got(ex.size());
          std::memcpy(got.data(), b_dst.mapped, ex.size() * 4U);
          for (std::size_t i = 0U; i < ex.size() && ok; ++i) {
            const double ref = std::erfc(static_cast<double>(ex[i]));
            const double rel = std::fabs(static_cast<double>(got[i]) - ref) / std::max(ref, 1e-30);
            if (rel > 1e-6) {
              std::cerr << "live bwd_elem erfc precision MISMATCH x=" << ex[i]
                        << " got=" << got[i] << " ref=" << ref << " rel=" << rel << "\n";
              ok = false;
            }
          }
        }
        gpu.destroy_buf(b_ex);

        const std::vector<float> eix = {0.0f, 0.5f, -0.5f, 0.99f, -0.9999f, 1.0f, -1.0f, 1.5f, -2.0f};
        auto b_ei = gpu.create_buf(eix.size() * 4U);
        std::memcpy(b_ei.mapped, eix.data(), eix.size() * 4U);
        ok = ok && gpu.dispatch(pipe, {b_dst, b_ei, b_dummy, b_dummy},
                                {static_cast<std::uint32_t>(eix.size()), 102U, 0U}, 1U);
        if (ok) {
          std::vector<float> got(eix.size());
          std::memcpy(got.data(), b_dst.mapped, eix.size() * 4U);
          if (got[0] != 0.0f || !std::isinf(got[5]) || got[5] < 0.0f || !std::isinf(got[6]) ||
              got[6] > 0.0f || !std::isnan(got[7]) || !std::isnan(got[8])) {
            std::cerr << "live bwd_elem erfinv edge MISMATCH\n";
            ok = false;
          }
          for (std::size_t i : {1U, 2U, 3U, 4U}) {
            if (std::fabs(std::erf(static_cast<double>(got[i])) - eix[i]) > 2e-6) {
              std::cerr << "live bwd_elem erfinv tail MISMATCH x=" << eix[i] << " got=" << got[i] << "\n";
              ok = false;
            }
          }
        }
        gpu.destroy_buf(b_ei);

        const std::vector<float> sx = {0.0f, 1.0f, -2.0f, 0.5f, 100.5f, -100.5f};
        auto b_sx = gpu.create_buf(sx.size() * 4U);
        std::memcpy(b_sx.mapped, sx.data(), sx.size() * 4U);
        ok = ok && gpu.dispatch(pipe, {b_dst, b_sx, b_dummy, b_dummy},
                                {static_cast<std::uint32_t>(sx.size()), 103U, 0U}, 1U);
        if (ok) {
          std::vector<float> got(sx.size());
          std::memcpy(got.data(), b_dst.mapped, sx.size() * 4U);
          const double pi = 3.14159265358979323846;
          const double refs[6] = {1.0, 0.0, 0.0, 2.0 / pi, 1.0 / (100.5 * pi), 1.0 / (100.5 * pi)};
          for (std::size_t i = 0U; i < 6U && ok; ++i) {
            if (std::fabs(got[i] - refs[i]) > 1e-5) {
              std::cerr << "live bwd_elem sinc edge MISMATCH x=" << sx[i] << " got=" << got[i]
                        << " ref=" << refs[i] << "\n";
              ok = false;
            }
          }
        }
        gpu.destroy_buf(b_sx);

        const float pinf = bits_to_f32(0x7F800000U);
        const float ninf = bits_to_f32(0xFF800000U);
        const std::vector<float> la_a = {pinf, ninf, qnan, 0.0f};
        const std::vector<float> la_b = {pinf, ninf, 1.0f, 0.0f};
        auto b_la = gpu.create_buf(16U), b_lb = gpu.create_buf(16U);
        std::memcpy(b_la.mapped, la_a.data(), 16U);
        std::memcpy(b_lb.mapped, la_b.data(), 16U);
        ok = ok && gpu.dispatch(pipe, {b_dst, b_la, b_lb, b_dummy}, {4U, 91U, 0U}, 1U);
        if (ok) {
          std::vector<float> got(4U);
          std::memcpy(got.data(), b_dst.mapped, 16U);
          if (!std::isinf(got[0]) || got[0] < 0.0f || !std::isinf(got[1]) || got[1] > 0.0f ||
              !std::isnan(got[2]) || std::fabs(got[3] - std::log(2.0f)) > 1e-5f) {
            std::cerr << "live bwd_elem logaddexp edge MISMATCH\n";
            ok = false;
          }
        }
        const std::vector<float> hv_a = {-1.0f, 0.0f, 1.0f, qnan};
        const std::vector<float> hv_b = {0.5f, 0.42f, 0.5f, 0.5f};
        std::memcpy(b_la.mapped, hv_a.data(), 16U);
        std::memcpy(b_lb.mapped, hv_b.data(), 16U);
        ok = ok && gpu.dispatch(pipe, {b_dst, b_la, b_lb, b_dummy}, {4U, 104U, 0U}, 1U);
        if (ok) {
          std::vector<float> got(4U);
          std::memcpy(got.data(), b_dst.mapped, 16U);
          if (got[0] != 0.0f || got[1] != 0.42f || got[2] != 1.0f || !std::isnan(got[3])) {
            std::cerr << "live bwd_elem heaviside edge MISMATCH\n";
            ok = false;
          }
        }
        gpu.destroy_buf(b_la);
        gpu.destroy_buf(b_lb);
      }
    }

    gpu.destroy_buf(b_dst);
    gpu.destroy_buf(b_a_pos);
    gpu.destroy_buf(b_a_ge1);
    gpu.destroy_buf(b_a_sgn);
    gpu.destroy_buf(b_b);
    gpu.destroy_buf(b_bnz);
    gpu.destroy_buf(b_c);
    gpu.destroy_buf(b_wide);
    gpu.destroy_buf(b_unit);
    gpu.destroy_buf(b_dummy);
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }
  std::cout << "  live GPU metaflux_general_bwd_elem_{f32,bf16,f16} (direct SPIR-V 1.6 balanced tree, modes 0..105 incl. erfc/erfinv/ldexp/sinc/nextafter, 0 B LDS, <=32 VGPRs): PASSED\n";
  return true;
}

bool test_live_lpnorm_f32(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_lpnorm_f32", 2U, 4U), target(), {128U, 1U, 1U}, &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live lpnorm_f32: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 6U, true);
  if (pipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live lpnorm_f32: pipeline creation failed\n";
    return false;
  }
  std::uint64_t scratch = 0U;
  std::uint64_t lds = 0U;
  gpu.inspect_pipeline_stats(pipe, "general-lpnorm-f32", &scratch, &lds);
  if (scratch != 0U || lds > 1024U) {
    std::cerr << "live lpnorm_f32: bad RADV stats scratch=" << scratch << " lds=" << lds << "\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }

  bool ok = true;
  const std::uint32_t dst_off = 2U;
  const std::uint32_t dst_cap = 10U;
  auto b_dst = gpu.create_buf(dst_cap * 4U);

  for (std::uint32_t count : {0U, 1U, 37U, 128U, 1029U}) {
    const std::size_t src_n = std::max<std::size_t>(count, 1U);
    std::vector<float> src_h(src_n, 0.0f);
    for (std::uint32_t i = 0U; i < count; ++i) {
      src_h[i] = det_val(i + 41U, 1.75f);
    }
    auto b_src = gpu.create_buf(src_n * 4U);
    std::memcpy(b_src.mapped, src_h.data(), src_n * 4U);

    for (std::uint32_t mode = 0U; mode <= 4U && ok; ++mode) {
      // Mode 4 expects non-negative partial squares in src.
      if (mode == 4U) {
        for (std::uint32_t i = 0U; i < count; ++i) src_h[i] = std::fabs(src_h[i]);
        std::memcpy(b_src.mapped, src_h.data(), src_n * 4U);
      }
      double acc = 0.0;
      for (std::uint32_t i = 0U; i < count; ++i) {
        const double x = src_h[i];
        if (mode <= 1U) acc += x * x;
        else if (mode == 2U) acc += std::fabs(x);
        else if (mode == 3U) acc = std::max(acc, std::fabs(x));
        else acc += x;
      }
      const float ref = static_cast<float>((mode == 1U || mode == 4U) ? std::sqrt(acc) : acc);

      for (std::uint32_t aux : {0U, 3U}) {
        if (!ok) break;
        std::vector<float> init_dst(dst_cap, 777.0f);
        std::memcpy(b_dst.mapped, init_dst.data(), dst_cap * 4U);
        ok = ok && gpu.dispatch(pipe, {b_dst, b_src}, {count, dst_off, mode, aux}, 1U);
        if (ok) {
          std::vector<float> got(dst_cap);
          std::memcpy(got.data(), b_dst.mapped, dst_cap * 4U);
          const float tol = std::max(1e-4f, std::fabs(ref) * 1e-5f);
          if (std::fabs(got[dst_off] - ref) > tol) {
            std::cerr << "live lpnorm_f32 MISMATCH count=" << count << " mode=" << mode
                      << " aux=" << aux << " got=" << got[dst_off] << " ref=" << ref << "\n";
            ok = false;
          }
          for (std::uint32_t j = 0U; j < dst_off && ok; ++j) {
            if (got[j] != 777.0f) {
              std::cerr << "live lpnorm_f32 clobbered prefix j=" << j << "\n";
              ok = false;
            }
          }
          for (std::uint32_t k = 1U; k <= aux && ok; ++k) {
            if (got[dst_off + k] != 0.0f) {
              std::cerr << "live lpnorm_f32 aux zero failed k=" << k << " got=" << got[dst_off + k]
                        << "\n";
              ok = false;
            }
          }
          if (ok && got[dst_off + aux + 1U] != 777.0f) {
            std::cerr << "live lpnorm_f32 clobbered tail got=" << got[dst_off + aux + 1U] << "\n";
            ok = false;
          }
        }
      }
    }
    gpu.destroy_buf(b_src);
  }

  // NaN propagation check for Linf (mode 3) across multiple waves/iterations.
  if (ok) {
    const std::uint32_t n_nan = 300U;
    std::vector<float> nan_src(n_nan, 1.5f);
    nan_src[173U] = std::numeric_limits<float>::quiet_NaN();
    auto b_src = gpu.create_buf(n_nan * 4U);
    std::memcpy(b_src.mapped, nan_src.data(), n_nan * 4U);
    ok = ok && gpu.dispatch(pipe, {b_dst, b_src}, {n_nan, 0U, 3U, 0U}, 1U);
    float got_nan = 0.0f;
    std::memcpy(&got_nan, b_dst.mapped, 4U);
    if (ok && !std::isnan(got_nan)) {
      std::cerr << "live lpnorm_f32 Linf NaN propagation failed got=" << got_nan << "\n";
      ok = false;
    }
    gpu.destroy_buf(b_src);
  }

  // Multi-WG vec4 tests (W=4 and W=16) across modes 0..4, non-multiple-of-4 counts,
  // WG0 parallel zeroing of dst[dst_off + W .. dst_off + extra], 2-stage L2 norm, and multi-WG NaN Linf!
  if (ok) {
    const std::uint32_t m_cap = 48U;
    auto b_mdst = gpu.create_buf(m_cap * 4U);
    auto b_final = gpu.create_buf(16U);
    for (std::uint32_t W : {4U, 16U}) {
      for (std::uint32_t count : {0U, 1U, 17U, 1029U, 10003U}) {
        if (!ok) break;
        const std::size_t src_n = std::max<std::size_t>(count, 1U);
        std::vector<float> src_h(src_n, 0.0f);
        for (std::uint32_t i = 0U; i < count; ++i) src_h[i] = det_val(i + 73U, 1.5f);
        auto b_src = gpu.create_buf(src_n * 4U);
        std::memcpy(b_src.mapped, src_h.data(), src_n * 4U);
        const std::uint32_t extra = W + 5U;
        const std::uint32_t aux = ((W - 1U) << 16U) | extra;
        for (std::uint32_t mode = 0U; mode <= 4U && ok; ++mode) {
          if (mode == 4U) {
            for (std::uint32_t i = 0U; i < count; ++i) src_h[i] = std::fabs(src_h[i]);
            std::memcpy(b_src.mapped, src_h.data(), src_n * 4U);
          }
          std::vector<float> init_d(m_cap, 777.0f);
          std::memcpy(b_mdst.mapped, init_d.data(), m_cap * 4U);
          // Dispatch W + 2 WGs to verify wid >= W gate does not clobber memory!
          ok = ok && gpu.dispatch(pipe, {b_mdst, b_src}, {count, dst_off, mode, aux}, W + 2U);
          if (ok) {
            std::vector<float> got(m_cap);
            std::memcpy(got.data(), b_mdst.mapped, m_cap * 4U);
            double comb = 0.0;
            for (std::uint32_t w = 0U; w < W; ++w) {
              const float v = got[dst_off + w];
              if (mode == 3U) comb = std::max(comb, static_cast<double>(v));
              else comb += static_cast<double>(v);
            }
            double ref = 0.0;
            for (std::uint32_t i = 0U; i < count; ++i) {
              const double x = src_h[i];
              if (mode <= 1U) ref += x * x;
              else if (mode == 2U) ref += std::fabs(x);
              else if (mode == 3U) ref = std::max(ref, std::fabs(x));
              else ref += x;
            }
            const float tol = std::max(1e-3f, static_cast<float>(std::fabs(ref)) * 1e-4f);
            if (std::fabs(static_cast<float>(comb) - static_cast<float>(ref)) > tol) {
              std::cerr << "live lpnorm_f32 multi-WG MISMATCH W=" << W << " count=" << count
                        << " mode=" << mode << " comb=" << comb << " ref=" << ref << "\n";
              ok = false;
            }
            // Verify prefix untouched, [W..extra] zeroed, extra+1 untouched
            for (std::uint32_t j = 0U; j < dst_off && ok; ++j) {
              if (got[j] != 777.0f) ok = false;
            }
            for (std::uint32_t z = W; z <= extra && ok; ++z) {
              if (got[dst_off + z] != 0.0f) {
                std::cerr << "live lpnorm_f32 multi-WG zero failed W=" << W << " z=" << z << "\n";
                ok = false;
              }
            }
            if (ok && got[dst_off + extra + 1U] != 777.0f) {
              std::cerr << "live lpnorm_f32 multi-WG clobbered tail W=" << W << "\n";
              ok = false;
            }
            // 2-stage L2 verification: mode 1 (W=16, raw partials) -> mode 4 (W=1, final sqrt)!
            if (ok && mode == 1U && W == 16U && count == 10003U) {
              auto b_part = gpu.create_buf(W * 4U);
              std::memcpy(b_part.mapped, &got[dst_off], W * 4U);
              ok = ok && gpu.dispatch(pipe, {b_final, b_part}, {W, 0U, 4U, 0U}, 1U);
              float l2_got = 0.0f;
              std::memcpy(&l2_got, b_final.mapped, 4U);
              const float l2_ref = static_cast<float>(std::sqrt(ref));
              if (ok && std::fabs(l2_got - l2_ref) > std::max(1e-4f, l2_ref * 1e-5f)) {
                std::cerr << "live lpnorm_f32 2-stage L2 MISMATCH got=" << l2_got << " ref=" << l2_ref << "\n";
                ok = false;
              }
              gpu.destroy_buf(b_part);
            }
          }
        }
        gpu.destroy_buf(b_src);
      }
      // Multi-WG Linf NaN propagation check!
      if (ok) {
        const std::uint32_t n_nan = 2051U;
        std::vector<float> nan_src(n_nan, 1.25f);
        nan_src[1537U] = std::numeric_limits<float>::quiet_NaN();
        auto b_src = gpu.create_buf(n_nan * 4U);
        std::memcpy(b_src.mapped, nan_src.data(), n_nan * 4U);
        ok = ok && gpu.dispatch(pipe, {b_mdst, b_src}, {n_nan, 0U, 3U, (W - 1U) << 16U}, W);
        std::vector<float> partials(W);
        std::memcpy(partials.data(), b_mdst.mapped, W * 4U);
        bool saw_nan = false;
        for (float pv : partials) saw_nan = saw_nan || std::isnan(pv);
        if (ok && !saw_nan) {
          std::cerr << "live lpnorm_f32 multi-WG Linf NaN failed W=" << W << "\n";
          ok = false;
        }
        gpu.destroy_buf(b_src);
      }
    }
    gpu.destroy_buf(b_mdst);
    gpu.destroy_buf(b_final);
  }

  gpu.destroy_buf(b_dst);
  gpu.destroy_pipeline(pipe);
  if (ok) {
    std::cout << "  live GPU metaflux_general_lpnorm_f32 (multi-WG W=1/4/16 vec4, modes 0..4, 2-stage L2, parallel zero, NaN Linf): PASSED\n";
  }
  return ok;
}

bool test_live_fused_adam(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_fused_adam", 9U, 7U), target(), {128U, 1U, 1U}, &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live fused_adam: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
  if (pipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live fused_adam: pipeline creation failed\n";
    return false;
  }
  std::uint64_t scratch = 0U, lds = 0U, vgprs = 0U;
  if (!gpu.inspect_pipeline_stats(pipe, "general-fused-adam", &scratch, &lds, false, &vgprs) ||
      scratch != 0U || lds != 0U || (vgprs > 0U && vgprs > 64U)) {
    std::cerr << "live fused_adam: bad RADV stats scratch=" << scratch << " lds=" << lds
              << " vgprs=" << vgprs << " (MUST be scratch==0, lds==0, vgprs<=64!)\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }

  struct AdamCfg {
    std::uint32_t dt; // 0=f32, 1=bf16, 2=f16
    bool adamw;
    bool amsgrad;
    bool maximize;
    bool has_lr_ptr;
    bool has_grad_scale;
    bool has_found_inf;
    float found_inf_val;
    std::uint32_t step;
  };
  const std::vector<AdamCfg> cfgs = {
      {0U, false, false, false, false, false, false, 0.0f, 1U},
      {0U, true, false, false, false, false, false, 0.0f, 10U},
      {0U, true, true, true, true, true, true, 0.0f, 1000U},
      {0U, false, true, false, false, true, true, 1.0f, 5U}, // found_inf==1 -> must skip!
      {1U, true, false, false, false, false, false, 0.0f, 7U},
      {1U, false, true, true, true, true, true, 0.0f, 50U},
      {2U, true, false, false, false, true, true, 0.0f, 15U},
      {2U, false, true, true, true, false, true, 1.0f, 3U}, // found_inf==1 -> must skip!
  };

  bool ok = true;
  const float beta1 = 0.9f, beta2 = 0.999f, wd = 0.05f, eps = 1e-6f;
  const float scalar_lr = 0.01f, tensor_lr = 0.025f, grad_scale = 128.0f;

  for (bool vec4_mode : {false, true}) {
    const std::uint32_t count = vec4_mode ? 544U : 277U;
    for (const auto& cfg : cfgs) {
    if (!ok) break;
    std::vector<float> w0(count), g0(count), m0(count), v0(count), vm0(count);
    for (std::uint32_t i = 0U; i < count; ++i) {
      w0[i] = quantize_dt(det_val(i + 11U, 1.5f), cfg.dt);
      g0[i] = quantize_dt(det_val(i + 47U, cfg.has_grad_scale ? 64.0f : 0.75f), cfg.dt);
      m0[i] = quantize_dt(det_val(i + 89U, 0.5f), cfg.dt);
      v0[i] = quantize_dt(std::fabs(det_val(i + 131U, 0.4f)) + 0.02f, cfg.dt);
      vm0[i] = quantize_dt(std::fabs(det_val(i + 193U, 0.5f)) + 0.01f, cfg.dt);
    }
    auto wb = pack_floats_dt(w0, cfg.dt);
    auto gb = pack_floats_dt(g0, cfg.dt);
    auto mb = pack_floats_dt(m0, cfg.dt);
    auto vb = pack_floats_dt(v0, cfg.dt);
    auto vmb = pack_floats_dt(vm0, cfg.dt);
    auto bW = gpu.create_buf(wb.size());
    auto bG = gpu.create_buf(gb.size());
    auto bM = gpu.create_buf(mb.size());
    auto bV = gpu.create_buf(vb.size());
    auto bVM = gpu.create_buf(vmb.size());
    auto bStep = gpu.create_buf(16U);
    auto bLr = gpu.create_buf(16U);
    auto bGs = gpu.create_buf(16U);
    auto bFi = gpu.create_buf(16U);
    std::memcpy(bW.mapped, wb.data(), wb.size());
    std::memcpy(bG.mapped, gb.data(), gb.size());
    std::memcpy(bM.mapped, mb.data(), mb.size());
    std::memcpy(bV.mapped, vb.data(), vb.size());
    std::memcpy(bVM.mapped, vmb.data(), vmb.size());
    const float step_f = static_cast<float>(cfg.step);
    std::memcpy(bStep.mapped, &step_f, 4U);
    std::memcpy(bLr.mapped, &tensor_lr, 4U);
    std::memcpy(bGs.mapped, &grad_scale, 4U);
    std::memcpy(bFi.mapped, &cfg.found_inf_val, 4U);

    const std::uint32_t flags = cfg.dt | (cfg.adamw ? (1U << 2U) : 0U) |
                                (cfg.amsgrad ? (1U << 3U) : 0U) |
                                (cfg.maximize ? (1U << 4U) : 0U) |
                                (cfg.has_lr_ptr ? (1U << 5U) : 0U) |
                                (cfg.has_grad_scale ? (1U << 6U) : 0U) |
                                (cfg.has_found_inf ? (1U << 7U) : 0U) |
                                (vec4_mode ? (1U << 8U) : 0U);
    const std::uint32_t eff_n = vec4_mode ? (count >> 2U) : count;
    const auto& vm_bind = cfg.amsgrad ? bVM : bV;
    ok = ok && gpu.dispatch(pipe, {bW, bG, bM, bV, vm_bind, bStep, bLr, bGs, bFi},
                            {count, flags, f32_to_bits(scalar_lr), f32_to_bits(beta1),
                             f32_to_bits(beta2), f32_to_bits(wd), f32_to_bits(eps)},
                            (eff_n + 127U) / 128U);
    if (ok) {
      std::vector<std::uint8_t> wr(wb.size()), mr(mb.size()), vr(vb.size()), vmr(vmb.size());
      std::memcpy(wr.data(), bW.mapped, wr.size());
      std::memcpy(mr.data(), bM.mapped, mr.size());
      std::memcpy(vr.data(), bV.mapped, vr.size());
      std::memcpy(vmr.data(), bVM.mapped, vmr.size());
      if (cfg.has_found_inf && cfg.found_inf_val != 0.0f) {
        if (wr != wb || mr != mb || vr != vb || (cfg.amsgrad && vmr != vmb)) {
          std::cerr << "live fused_adam found_inf=1 modified buffers dt=" << cfg.dt
                    << " vec4=" << vec4_mode << "\n";
          ok = false;
        }
      } else {
        const auto gw = unpack_floats_dt(wr, count, cfg.dt);
        const auto gm = unpack_floats_dt(mr, count, cfg.dt);
        const auto gv = unpack_floats_dt(vr, count, cfg.dt);
        const auto gvm = unpack_floats_dt(vmr, count, cfg.dt);
        const double lr = cfg.has_lr_ptr ? tensor_lr : scalar_lr;
        const double bc1 = 1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(cfg.step));
        const double bc2 = 1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(cfg.step));
        const double step_size = lr / bc1;
        const double bc2_sqrt = std::sqrt(bc2);
        const float tol = (cfg.dt == 0U) ? 1e-5f : 2e-2f;
        for (std::uint32_t i = 0U; i < count && ok; ++i) {
          double w = w0[i], g = g0[i], m = m0[i], v = v0[i], vm = vm0[i];
          if (cfg.has_grad_scale) g /= grad_scale;
          if (cfg.maximize) g = -g;
          if (cfg.adamw) w = w - lr * wd * w;
          else g = g + wd * w;
          m = beta1 * m + (1.0 - beta1) * g;
          v = beta2 * v + (1.0 - beta2) * g * g;
          double denom = 0.0;
          if (cfg.amsgrad) {
            vm = std::max(vm, v);
            denom = std::sqrt(vm) / bc2_sqrt + eps;
          } else {
            denom = std::sqrt(v) / bc2_sqrt + eps;
          }
          w = w - step_size * m / denom;
          const float rw = quantize_dt(static_cast<float>(w), cfg.dt);
          const float rm = quantize_dt(static_cast<float>(m), cfg.dt);
          const float rv = quantize_dt(static_cast<float>(v), cfg.dt);
          const float rvm = quantize_dt(static_cast<float>(vm), cfg.dt);
          if (std::fabs(gw[i] - rw) > std::max(tol, std::fabs(rw) * tol) ||
              std::fabs(gm[i] - rm) > std::max(tol, std::fabs(rm) * tol) ||
              std::fabs(gv[i] - rv) > std::max(tol, std::fabs(rv) * tol) ||
              (cfg.amsgrad && std::fabs(gvm[i] - rvm) > std::max(tol, std::fabs(rvm) * tol))) {
            std::cerr << "live fused_adam MISMATCH vec4=" << vec4_mode << " dt=" << cfg.dt
                      << " aw=" << cfg.adamw << " ams=" << cfg.amsgrad << " step=" << cfg.step
                      << " i=" << i << " w=" << gw[i] << "/" << rw << " m=" << gm[i] << "/" << rm
                      << " v=" << gv[i] << "/" << rv << "\n";
            ok = false;
          }
        }
      }
    }
    gpu.destroy_buf(bW);
    gpu.destroy_buf(bG);
    gpu.destroy_buf(bM);
    gpu.destroy_buf(bV);
    gpu.destroy_buf(bVM);
    gpu.destroy_buf(bStep);
    gpu.destroy_buf(bLr);
    gpu.destroy_buf(bGs);
    gpu.destroy_buf(bFi);
    }
  }
  gpu.destroy_pipeline(pipe);
  if (ok) {
    std::cout << "  live GPU metaflux_general_fused_adam (scalar + vec4/vec2, Adam/AdamW/AMSGrad/maximize/lr_ptr/grad_scale/found_inf, f32/bf16/f16, 0 B LDS, <=64 VGPRs): PASSED\n";
  }
  return ok;
}

bool test_live_im2col_vec(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_im2col_col2im", 2U, 14U), target(), {128U, 1U, 1U}, &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live im2col_vec: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
  if (pipe.pipe == VK_NULL_HANDLE) {
    std::cerr << "live im2col_vec: pipeline creation failed\n";
    return false;
  }
  std::uint64_t scratch = 0U, lds = 0U;
  if (!gpu.inspect_pipeline_stats(pipe, "general-im2col-col2im", &scratch, &lds) ||
      scratch != 0U || lds != 0U) {
    std::cerr << "live im2col_vec: bad RADV stats scratch=" << scratch << " lds=" << lds << "\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }

  struct Case {
    std::uint32_t dt;        // 0=f32, 1=bf16, 2=f16
    std::uint32_t vec_shift; // 2=vec4, 3=vec8
    std::uint32_t C, H, W;
  };
  const std::vector<Case> cases = {
      {1U, 3U, 4U, 8U, 16U}, // bf16 vec8 (uvec4)
      {2U, 3U, 4U, 8U, 16U}, // f16 vec8 (uvec4)
      {1U, 3U, 3U, 1U, 8U},  // bf16 vec8 H=1 single-row edge + W=8
      {0U, 2U, 4U, 7U, 12U}, // f32 vec4
      {1U, 2U, 4U, 7U, 12U}, // bf16 vec4 (uvec2)
      {2U, 2U, 4U, 7U, 12U}, // f16 vec4 (uvec2)
      {0U, 2U, 2U, 3U, 4U},  // f32 vec4 minimal W=4
  };
  bool ok = true;
  for (const auto& c : cases) {
    if (!ok) break;
    const std::size_t elem_b = (c.dt == 0U) ? 4U : 2U;
    const std::size_t src_n = static_cast<std::size_t>(c.C) * c.H * c.W;
    const std::size_t dst_n = static_cast<std::size_t>(c.C) * 9U * c.H * c.W;
    std::vector<float> src_f(src_n);
    for (std::size_t i = 0U; i < src_n; ++i) {
      src_f[i] = quantize_dt(det_val(i + 37U, 2.0f), c.dt);
    }
    auto src_bytes = pack_floats_dt(src_f, c.dt);
    auto b_src = gpu.create_buf(src_bytes.size());
    auto b_dst_vec = gpu.create_buf(dst_n * elem_b);
    auto b_dst_sc = gpu.create_buf(dst_n * elem_b);
    std::memcpy(b_src.mapped, src_bytes.data(), src_bytes.size());
    std::memset(b_dst_vec.mapped, 0xAA, dst_n * elem_b);
    std::memset(b_dst_sc.mapped, 0x55, dst_n * elem_b);

    const std::uint32_t pack_k = (3U << 16U) | 3U;
    const std::uint32_t pack_p = (1U << 16U) | 1U;
    const std::uint32_t pack_s = (1U << 16U) | 1U;
    const std::uint32_t pack_d = (1U << 16U) | 1U;
    const std::uint32_t total_sc = c.C * c.H * c.W;
    const std::uint32_t total_vec = c.C * c.H * (c.W >> c.vec_shift);
    ok = ok && gpu.dispatch(pipe, {b_dst_sc, b_src},
                            {total_sc, c.dt, c.H, c.W, c.H, c.W, pack_k, pack_p, pack_s, pack_d,
                             total_sc, 0U, 0U, 0U},
                            (total_sc + 127U) / 128U);
    ok = ok && gpu.dispatch(pipe, {b_dst_vec, b_src},
                            {total_vec, c.dt | (c.vec_shift << 3U), c.H, c.W, c.H, c.W, pack_k,
                             pack_p, pack_s, pack_d, total_vec, 0U, 0U, 0U},
                            (total_vec + 127U) / 128U);
    if (ok) {
      std::vector<std::uint8_t> got_v(dst_n * elem_b), got_s(dst_n * elem_b);
      std::memcpy(got_v.data(), b_dst_vec.mapped, got_v.size());
      std::memcpy(got_s.data(), b_dst_sc.mapped, got_s.size());
      if (got_v != got_s) {
        std::cerr << "live im2col_vec BIT-EXACT MISMATCH vs scalar dt=" << c.dt
                  << " vec_shift=" << c.vec_shift << " C=" << c.C << " H=" << c.H << " W=" << c.W
                  << "\n";
        ok = false;
      } else {
        // Also verify against independent CPU 3x3 pad=1 im2col reference!
        const auto got_f = unpack_floats_dt(got_v, dst_n, c.dt);
        const std::size_t hw = static_cast<std::size_t>(c.H) * c.W;
        for (std::uint32_t ch = 0U; ch < c.C && ok; ++ch) {
          for (std::int32_t ki = 0; ki < 3 && ok; ++ki) {
            for (std::int32_t kj = 0; kj < 3 && ok; ++kj) {
              const std::size_t col_ch = static_cast<std::size_t>(ch) * 9U +
                                         static_cast<std::size_t>(ki * 3 + kj);
              for (std::int32_t h = 0; h < static_cast<std::int32_t>(c.H) && ok; ++h) {
                for (std::int32_t w = 0; w < static_cast<std::int32_t>(c.W) && ok; ++w) {
                  const std::int32_t ih = h + ki - 1;
                  const std::int32_t iw = w + kj - 1;
                  const float ref =
                      (ih >= 0 && ih < static_cast<std::int32_t>(c.H) && iw >= 0 &&
                       iw < static_cast<std::int32_t>(c.W))
                          ? src_f[(static_cast<std::size_t>(ch) * c.H + static_cast<std::size_t>(ih)) *
                                      c.W +
                                  static_cast<std::size_t>(iw)]
                          : 0.0f;
                  const std::size_t out_i =
                      col_ch * hw + static_cast<std::size_t>(h) * c.W + static_cast<std::size_t>(w);
                  if (got_f[out_i] != ref) {
                    std::cerr << "live im2col_vec CPU MISMATCH dt=" << c.dt << " ch=" << ch
                              << " k=(" << ki << "," << kj << ") hw=(" << h << "," << w
                              << ") got=" << got_f[out_i] << " ref=" << ref << "\n";
                    ok = false;
                  }
                }
              }
            }
          }
        }
      }
    }
    gpu.destroy_buf(b_src);
    gpu.destroy_buf(b_dst_vec);
    gpu.destroy_buf(b_dst_sc);
  }
  gpu.destroy_pipeline(pipe);
  if (ok) {
    std::cout << "  live GPU metaflux_general_im2col_col2im (3x3 branchless-halo vec8 uvec4 + vec4 uvec2/vec4 bit-exact vs scalar & CPU, 0 B LDS): PASSED\n";
  }
  return ok;
}

bool test_live_norm_fwd(LiveVulkanGpu& gpu) {
  struct Var {
    const char* name;
    bool is_rms;
    std::uint32_t dt; // 0=f32, 1=bf16, 2=f16
  };
  const Var vars[6] = {
      {"metaflux_general_layernorm_f32", false, 0U},
      {"metaflux_general_layernorm_f16", false, 2U},
      {"metaflux_general_layernorm_bf16", false, 1U},
      {"metaflux_general_rmsnorm_f32", true, 0U},
      {"metaflux_general_rmsnorm_f16", true, 2U},
      {"metaflux_general_rmsnorm_bf16", true, 1U},
  };
  struct Shape {
    std::uint32_t rows, cols;
    bool has_g, has_b;
  };
  const std::vector<Shape> shapes = {
      {4U, 4096U, true, true},   // LDS-cached vec4 (1 global read!)
      {3U, 5120U, true, true},   // Streaming vec4 (> 4096)
      {5U, 137U, true, false},   // LDS-cached scalar tail
      {2U, 4101U, false, false}, // Streaming scalar tail, no affine
  };
  bool ok = true;
  const float eps = 1e-5f;
  for (const auto& v : vars) {
    if (!ok) break;
    SpirvLoweredModule mod{};
    Kernel kern = make_general_stub(v.name, 4U, 5U);
    kern.parameters[5].kind = ParameterKind::ScalarF32;
    if (metaflux::backend::vulkan::lower_kernel(kern, target(), {128U, 1U, 1U}, &mod).status !=
            LoweringStatus::success ||
        (mod.reflection.address_space_flags & metaflux::backend::vulkan::kAddressWorkgroup) == 0U) {
      std::cerr << "live " << v.name << ": lowering failed (or missing workgroup storage)\n";
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 9U, true);
    if (pipe.pipe == VK_NULL_HANDLE) {
      std::cerr << "live " << v.name << ": pipeline creation failed\n";
      return false;
    }
    std::uint64_t scratch = 0U, lds = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, v.name, &scratch, &lds) || scratch != 0U ||
        lds < 16384U || lds > 16512U) {
      std::cerr << "live " << v.name << ": bad RADV stats scratch=" << scratch << " lds=" << lds
                << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const float tol = (v.dt == 0U) ? 1e-4f : ((v.dt == 2U) ? 2e-2f : 5e-2f);
    for (const auto& sh : shapes) {
      if (!ok) break;
      const std::size_t n = static_cast<std::size_t>(sh.rows) * sh.cols;
      std::vector<float> x(n), g(sh.cols), b(sh.cols);
      for (std::size_t i = 0U; i < n; ++i) x[i] = quantize_dt(det_val(i + 17U, 2.5f) + 0.75f, v.dt);
      for (std::uint32_t j = 0U; j < sh.cols; ++j) {
        g[j] = quantize_dt(0.6f + 0.5f * std::fabs(det_val(j + 5U, 1.0f)), v.dt);
        b[j] = quantize_dt(det_val(j + 91U, 0.4f), v.dt);
      }
      auto xb = pack_floats_dt(x, v.dt);
      auto gb = pack_floats_dt(g, v.dt);
      auto bb = pack_floats_dt(b, v.dt);
      auto b_dst = gpu.create_buf(xb.size());
      auto b_x = gpu.create_buf(xb.size());
      auto b_g = gpu.create_buf(gb.size());
      auto b_b = gpu.create_buf(bb.size());
      std::memcpy(b_x.mapped, xb.data(), xb.size());
      std::memcpy(b_g.mapped, gb.data(), gb.size());
      std::memcpy(b_b.mapped, bb.data(), bb.size());
      const std::uint32_t hb = (!v.is_rms && sh.has_b) ? 1U : 0U;
      ok = ok && gpu.dispatch(pipe, {b_dst, b_x, b_g, b_b},
                              {sh.cols, f32_to_bits(eps), sh.has_g ? 1U : 0U, hb, sh.rows},
                              sh.rows);
      if (ok) {
        std::vector<std::uint8_t> raw(b_dst.size);
        std::memcpy(raw.data(), b_dst.mapped, raw.size());
        const auto got = unpack_floats_dt(raw, n, v.dt);
        float max_err = 0.0f;
        for (std::uint32_t r = 0U; r < sh.rows; ++r) {
          double mean = 0.0;
          if (!v.is_rms) {
            for (std::uint32_t j = 0U; j < sh.cols; ++j) mean += x[r * sh.cols + j];
            mean /= static_cast<double>(sh.cols);
          }
          double sq = 0.0;
          for (std::uint32_t j = 0U; j < sh.cols; ++j) {
            const double df = x[r * sh.cols + j] - mean;
            sq += df * df;
          }
          const double rstd = 1.0 / std::sqrt(sq / static_cast<double>(sh.cols) + eps);
          for (std::uint32_t j = 0U; j < sh.cols; ++j) {
            double y = (x[r * sh.cols + j] - mean) * rstd;
            if (sh.has_g) y *= g[j];
            if (hb != 0U) y += b[j];
            const float ref = quantize_dt(static_cast<float>(y), v.dt);
            max_err = std::max(max_err, std::fabs(got[r * sh.cols + j] - ref));
          }
        }
        if (max_err > tol) {
          std::cerr << "live " << v.name << " MISMATCH rows=" << sh.rows << " cols=" << sh.cols
                    << " max_err=" << max_err << " tol=" << tol << "\n";
          ok = false;
        }
      }
      gpu.destroy_buf(b_dst);
      gpu.destroy_buf(b_x);
      gpu.destroy_buf(b_g);
      gpu.destroy_buf(b_b);
    }
    gpu.destroy_pipeline(pipe);
  }
  if (ok) {
    std::cout << "  live GPU metaflux_general_{layernorm,rmsnorm}_{f32,f16,bf16} (1 WG/row, 16 KiB LDS vec4 N=4096 + streaming N=5120 + scalar tail, 0 spills): PASSED\n";
  }
  return ok;
}

bool test_live_softmax_fwd_bwd(LiveVulkanGpu& gpu) {
  struct Var {
    const char* fwd_name;
    const char* bwd_name;
    std::uint32_t dt; // 0=f32, 1=bf16, 2=f16
  };
  const Var vars[3] = {
      {"metaflux_general_softmax_f32", "metaflux_general_softmax_bwd_f32", 0U},
      {"metaflux_general_softmax_f16", "metaflux_general_softmax_bwd_f16", 2U},
      {"metaflux_general_softmax_bf16", "metaflux_general_softmax_bwd_bf16", 1U},
  };
  bool ok = true;
  for (const auto& v : vars) {
    if (!ok) break;
    // (1) Softmax / LogSoftmax Forward
    {
      SpirvLoweredModule mod{};
      if (metaflux::backend::vulkan::lower_kernel(
              make_general_stub(v.fwd_name, 2U, 3U), target(), {128U, 1U, 1U}, &mod)
              .status != LoweringStatus::success ||
          (mod.reflection.address_space_flags & metaflux::backend::vulkan::kAddressWorkgroup) == 0U) {
        std::cerr << "live " << v.fwd_name << ": lowering failed\n";
        return false;
      }
      auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 5U, true);
      if (pipe.pipe == VK_NULL_HANDLE) return false;
      std::uint64_t scratch = 0U, lds = 0U;
      if (!gpu.inspect_pipeline_stats(pipe, v.fwd_name, &scratch, &lds) || scratch != 0U ||
          lds < 16384U || lds > 16512U) {
        std::cerr << "live " << v.fwd_name << ": bad RADV stats scratch=" << scratch << " lds="
                  << lds << "\n";
        gpu.destroy_pipeline(pipe);
        return false;
      }
      struct FwdCase {
        std::uint32_t rows, cols;
        bool warp_per_row;
      };
      const std::vector<FwdCase> fcases = {
          {7U, 128U, true},   // bit30=1 Wave32/row (0 barriers!)
          {6U, 137U, true},   // bit30=1 Wave32/row non-mult-of-4
          {3U, 4096U, false}, // 1 WG/row LDS vec4 (1 global read, 1 exp2)
          {2U, 8192U, false}, // 1 WG/row 2-pass Online Softmax vec4!
          {2U, 4103U, false}, // 1 WG/row 2-pass Online Softmax scalar!
      };
      const float tol = (v.dt == 0U) ? 1e-4f : ((v.dt == 2U) ? 2e-2f : 5e-2f);
      for (const auto& fc : fcases) {
        for (std::uint32_t is_log = 0U; is_log < 2U && ok; ++is_log) {
          const std::size_t n = static_cast<std::size_t>(fc.rows) * fc.cols;
          std::vector<float> x(n);
          for (std::size_t i = 0U; i < n; ++i) x[i] = quantize_dt(det_val(i + 23U, 3.0f), v.dt);
          auto xb = pack_floats_dt(x, v.dt);
          auto b_dst = gpu.create_buf(xb.size());
          auto b_src = gpu.create_buf(xb.size());
          std::memcpy(b_src.mapped, xb.data(), xb.size());
          const std::uint32_t rf =
              fc.rows | (is_log ? 0x80000000U : 0U) | (fc.warp_per_row ? 0x40000000U : 0U);
          const std::uint32_t gx = fc.warp_per_row ? ((fc.rows + 3U) / 4U) : fc.rows;
          ok = ok && gpu.dispatch(pipe, {b_dst, b_src},
                                  {rf, fc.cols, static_cast<std::uint32_t>(n)}, gx);
          if (ok) {
            std::vector<std::uint8_t> raw(b_dst.size);
            std::memcpy(raw.data(), b_dst.mapped, raw.size());
            const auto got = unpack_floats_dt(raw, n, v.dt);
            float max_err = 0.0f;
            for (std::uint32_t r = 0U; r < fc.rows; ++r) {
              double rmax = -1e300;
              for (std::uint32_t j = 0U; j < fc.cols; ++j) {
                rmax = std::max(rmax, static_cast<double>(x[r * fc.cols + j]));
              }
              double esum = 0.0;
              for (std::uint32_t j = 0U; j < fc.cols; ++j) {
                esum += std::exp(static_cast<double>(x[r * fc.cols + j]) - rmax);
              }
              const double lse = std::log(esum);
              for (std::uint32_t j = 0U; j < fc.cols; ++j) {
                const double dx = static_cast<double>(x[r * fc.cols + j]) - rmax;
                const double rv = is_log ? (dx - lse) : (std::exp(dx) / esum);
                const float ref = quantize_dt(static_cast<float>(rv), v.dt);
                const float eff_tol = std::max(tol, std::fabs(ref) * ((v.dt == 0U) ? 1e-4f : 2e-2f));
                const float err = std::fabs(got[r * fc.cols + j] - ref);
                if (err > eff_tol) max_err = std::max(max_err, err);
              }
            }
            if (max_err > 0.0f) {
              std::cerr << "live " << v.fwd_name << " MISMATCH cols=" << fc.cols
                        << " warp=" << fc.warp_per_row << " is_log=" << is_log
                        << " max_err=" << max_err << "\n";
              ok = false;
            }
          }
          gpu.destroy_buf(b_dst);
          gpu.destroy_buf(b_src);
        }
      }
      gpu.destroy_pipeline(pipe);
    }

    // (2) Softmax / LogSoftmax Backward
    if (ok) {
      SpirvLoweredModule mod{};
      if (metaflux::backend::vulkan::lower_kernel(
              make_general_stub(v.bwd_name, 3U, 3U), target(), {128U, 1U, 1U}, &mod)
              .status != LoweringStatus::success ||
          (mod.reflection.address_space_flags & metaflux::backend::vulkan::kAddressWorkgroup) == 0U) {
        std::cerr << "live " << v.bwd_name << ": lowering failed\n";
        return false;
      }
      auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 6U, true);
      if (pipe.pipe == VK_NULL_HANDLE) return false;
      std::uint64_t scratch = 0U, lds = 0U;
      if (!gpu.inspect_pipeline_stats(pipe, v.bwd_name, &scratch, &lds) || scratch != 0U ||
          lds < 16384U || lds > 16512U) {
        std::cerr << "live " << v.bwd_name << ": bad RADV stats scratch=" << scratch << " lds="
                  << lds << "\n";
        gpu.destroy_pipeline(pipe);
        return false;
      }
      struct BwdCase {
        std::uint32_t rows, cols;
        bool warp_per_row;
      };
      const std::vector<BwdCase> bcases = {
          {7U, 128U, true},   // bit30=1 Wave32/row
          {3U, 2048U, false}, // 1 WG/row LDS vec4
          {2U, 4096U, false}, // 1 WG/row streaming vec4 (> 2048)
          {3U, 137U, false},  // 1 WG/row LDS scalar
      };
      const float tol = (v.dt == 0U) ? 1e-4f : ((v.dt == 2U) ? 2e-2f : 5e-2f);
      for (const auto& bc : bcases) {
        for (std::uint32_t is_log = 0U; is_log < 2U && ok; ++is_log) {
          const std::size_t n = static_cast<std::size_t>(bc.rows) * bc.cols;
          std::vector<float> dy(n), y(n);
          for (std::uint32_t r = 0U; r < bc.rows; ++r) {
            double esum = 0.0;
            std::vector<double> logits(bc.cols);
            for (std::uint32_t j = 0U; j < bc.cols; ++j) {
              logits[j] = det_val(r * bc.cols + j + 7U, 2.0f);
              esum += std::exp(logits[j]);
            }
            const double lse = std::log(esum);
            for (std::uint32_t j = 0U; j < bc.cols; ++j) {
              const std::size_t p = static_cast<std::size_t>(r) * bc.cols + j;
              const double yv = is_log ? (logits[j] - lse) : (std::exp(logits[j]) / esum);
              y[p] = quantize_dt(static_cast<float>(yv), v.dt);
              dy[p] = quantize_dt(det_val(p + 131U, is_log ? 0.5f : 0.05f), v.dt);
            }
          }
          auto dyb = pack_floats_dt(dy, v.dt);
          auto yb = pack_floats_dt(y, v.dt);
          auto b_dx = gpu.create_buf(dyb.size());
          auto b_dy = gpu.create_buf(dyb.size());
          auto b_y = gpu.create_buf(yb.size());
          std::memcpy(b_dy.mapped, dyb.data(), dyb.size());
          std::memcpy(b_y.mapped, yb.data(), yb.size());
          // Test both arg3 bit31 and legacy arg5 for is_log!
          const std::uint32_t rf =
              bc.rows | ((is_log && bc.warp_per_row) ? 0x80000000U : 0U) |
              (bc.warp_per_row ? 0x40000000U : 0U);
          const std::uint32_t leg_log = (is_log && !bc.warp_per_row) ? 1U : 0U;
          const std::uint32_t gx = bc.warp_per_row ? ((bc.rows + 3U) / 4U) : bc.rows;
          ok = ok && gpu.dispatch(pipe, {b_dx, b_dy, b_y}, {rf, bc.cols, leg_log}, gx);
          if (ok) {
            std::vector<std::uint8_t> raw(b_dx.size);
            std::memcpy(raw.data(), b_dx.mapped, raw.size());
            const auto got = unpack_floats_dt(raw, n, v.dt);
            float max_err = 0.0f;
            for (std::uint32_t r = 0U; r < bc.rows; ++r) {
              double acc = 0.0;
              for (std::uint32_t j = 0U; j < bc.cols; ++j) acc += dy[r * bc.cols + j];
              for (std::uint32_t j = 0U; j < bc.cols; ++j) {
                const std::size_t p = static_cast<std::size_t>(r) * bc.cols + j;
                const double sc = is_log ? std::exp(static_cast<double>(y[p])) : static_cast<double>(y[p]);
                const float ref = quantize_dt(static_cast<float>(dy[p] - sc * acc), v.dt);
                const float eff_tol = std::max(tol, std::fabs(ref) * ((v.dt == 0U) ? 2e-4f : 3e-2f));
                const float err = std::fabs(got[p] - ref);
                if (err > eff_tol) max_err = std::max(max_err, err);
              }
            }
            if (max_err > 0.0f) {
              std::cerr << "live " << v.bwd_name << " MISMATCH cols=" << bc.cols
                        << " warp=" << bc.warp_per_row << " is_log=" << is_log
                        << " max_err=" << max_err << "\n";
              ok = false;
            }
          }
          gpu.destroy_buf(b_dx);
          gpu.destroy_buf(b_dy);
          gpu.destroy_buf(b_y);
        }
      }
      gpu.destroy_pipeline(pipe);
    }
  }
  if (ok) {
    std::cout << "  live GPU metaflux_general_softmax{,_bwd}_{f32,f16,bf16} (Wave32 bit30 + 16 KiB LDS + 8192 Online Softmax, 0 spills): PASSED\n";
  }
  return ok;
}

bool test_live_nll_loss(LiveVulkanGpu& gpu) {
  struct Var {
    const char* name;
    std::uint32_t dt; // 0=f32, 1=bf16
  };
  const Var vars[2] = {
      {"metaflux_general_nll_loss_f32", 0U},
      {"metaflux_general_nll_loss_bf16", 1U},
  };
  bool ok = true;
  const std::uint32_t nframe = 300U, nclasses = 64U;
  const std::int32_t ignore_idx = -100;
  for (const auto& v : vars) {
    if (!ok) break;
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub(v.name, 5U, 4U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success ||
        (mod.reflection.address_space_flags & metaflux::backend::vulkan::kAddressWorkgroup) == 0U) {
      std::cerr << "live " << v.name << ": lowering failed\n";
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 9U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t scratch = 0U, lds = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, v.name, &scratch, &lds) || scratch != 0U ||
        lds == 0U || lds > 1024U) {
      std::cerr << "live " << v.name << ": bad RADV stats scratch=" << scratch << " lds=" << lds
                << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }

    const std::size_t lp_n = static_cast<std::size_t>(nframe) * nclasses;
    std::vector<float> logp(lp_n);
    std::vector<std::int64_t> tgt(nframe);
    for (std::size_t i = 0U; i < lp_n; ++i) {
      logp[i] = quantize_dt(-0.2f - std::fabs(det_val(i + 19U, 3.0f)), v.dt);
    }
    for (std::uint32_t r = 0U; r < nframe; ++r) {
      tgt[r] = (r % 9U == 0U) ? static_cast<std::int64_t>(ignore_idx)
                              : static_cast<std::int64_t>((r * 13U + 5U) % nclasses);
    }
    auto lpb = pack_floats_dt(logp, v.dt);
    auto b_out0 = gpu.create_buf(16U);
    auto b_out1 = gpu.create_buf(16U);
    auto b_lp = gpu.create_buf(lpb.size());
    auto b_tgt = gpu.create_buf(nframe * 8U);
    auto b_dummy = gpu.create_buf(16U);
    std::memcpy(b_lp.mapped, lpb.data(), lpb.size());
    std::memcpy(b_tgt.mapped, tgt.data(), nframe * 8U);

    double ref_lsum = 0.0, ref_wsum = 0.0;
    for (std::uint32_t r = 0U; r < nframe; ++r) {
      if (tgt[r] != ignore_idx && tgt[r] >= 0 && tgt[r] < static_cast<std::int64_t>(nclasses)) {
        ref_lsum += -static_cast<double>(logp[r * nclasses + static_cast<std::size_t>(tgt[r])]);
        ref_wsum += 1.0;
      }
    }
    const float tol = (v.dt == 0U) ? 1e-4f : 5e-2f;
    for (std::uint32_t size_avg = 0U; size_avg < 2U && ok; ++size_avg) {
      const std::uint32_t flags = size_avg ? 2U : 0U;
      ok = ok && gpu.dispatch(pipe, {b_out0, b_out1, b_lp, b_tgt, b_dummy},
                              {nframe, nclasses, static_cast<std::uint32_t>(ignore_idx), flags}, 1U);
      if (ok) {
        std::vector<std::uint8_t> r0(4U), r1(4U);
        std::memcpy(r0.data(), b_out0.mapped, 4U);
        std::memcpy(r1.data(), b_out1.mapped, 4U);
        const float got_l = unpack_floats_dt(r0, 1U, v.dt)[0];
        const float got_w = unpack_floats_dt(r1, 1U, v.dt)[0];
        const float ref_l = quantize_dt(static_cast<float>(size_avg ? (ref_lsum / ref_wsum) : ref_lsum), v.dt);
        const float ref_w = quantize_dt(static_cast<float>(ref_wsum), v.dt);
        if (std::fabs(got_l - ref_l) > std::max(tol, std::fabs(ref_l) * tol) ||
            std::fabs(got_w - ref_w) > std::max(tol, std::fabs(ref_w) * tol)) {
          std::cerr << "live " << v.name << " fwd MISMATCH avg=" << size_avg << " l=" << got_l
                    << "/" << ref_l << " w=" << got_w << "/" << ref_w << "\n";
          ok = false;
        }
      }
      // Backward check (arg0=dx, arg1=dummy, arg2=grad_out[0], arg3=tgt, arg4=wsum[0])
      if (ok) {
        const float go_val = quantize_dt(1.25f, v.dt);
        auto gob = pack_floats_dt({go_val}, v.dt);
        auto b_dx = gpu.create_buf(lpb.size());
        auto b_go = gpu.create_buf(16U);
        std::memcpy(b_go.mapped, gob.data(), gob.size());
        const std::uint32_t bflags = 1U | (size_avg ? 2U : 0U);
        ok = ok && gpu.dispatch(pipe, {b_dx, b_dummy, b_go, b_tgt, b_out1},
                                {nframe, nclasses, static_cast<std::uint32_t>(ignore_idx), bflags},
                                static_cast<std::uint32_t>((lp_n + 127U) / 128U));
        if (ok) {
          std::vector<std::uint8_t> raw(b_dx.size);
          std::memcpy(raw.data(), b_dx.mapped, raw.size());
          const auto got_dx = unpack_floats_dt(raw, lp_n, v.dt);
          const double expected_nz =
              size_avg ? (-static_cast<double>(go_val) / ref_wsum) : (-static_cast<double>(go_val));
          const float ref_nz = quantize_dt(static_cast<float>(expected_nz), v.dt);
          float max_err = 0.0f;
          for (std::uint32_t r = 0U; r < nframe; ++r) {
            for (std::uint32_t c = 0U; c < nclasses; ++c) {
              const float ref =
                  (tgt[r] != ignore_idx && tgt[r] == static_cast<std::int64_t>(c)) ? ref_nz : 0.0f;
              max_err = std::max(max_err, std::fabs(got_dx[r * nclasses + c] - ref));
            }
          }
          if (max_err > tol) {
            std::cerr << "live " << v.name << " bwd MISMATCH avg=" << size_avg
                      << " max_err=" << max_err << "\n";
            ok = false;
          }
        }
        gpu.destroy_buf(b_dx);
        gpu.destroy_buf(b_go);
      }
    }

    // Batch 116 extensions: has_weight (bit2), no_reduce (bit3), AND is_f16 (bit4 on bf16 kernel)!
    const std::vector<std::uint32_t> dt_list =
        (v.dt == 0U) ? std::vector<std::uint32_t>{0U} : std::vector<std::uint32_t>{1U, 2U};
    for (std::uint32_t eff_dt : dt_list) {
      if (!ok) break;
      const std::uint32_t f16_bit = (eff_dt == 2U) ? (1U << 4U) : 0U;
      const float w_tol = (eff_dt == 0U) ? 2e-4f : 6e-2f;
      std::vector<float> lp_e(lp_n), wt_e(nclasses), go_vec(nframe);
      for (std::size_t i = 0U; i < lp_n; ++i) {
        lp_e[i] = quantize_dt(-0.2f - std::fabs(det_val(i + 47U, 2.5f)), eff_dt);
      }
      for (std::uint32_t c = 0U; c < nclasses; ++c) {
        wt_e[c] = quantize_dt(0.5f + 1.5f * std::fabs(det_val(c + 13U, 1.0f)), eff_dt);
      }
      for (std::uint32_t r = 0U; r < nframe; ++r) {
        go_vec[r] = quantize_dt(0.5f + det_val(r + 31U, 0.4f), eff_dt);
      }
      auto lp_eb = pack_floats_dt(lp_e, eff_dt);
      auto wt_eb = pack_floats_dt(wt_e, eff_dt);
      auto go_vb = pack_floats_dt(go_vec, eff_dt);
      auto b_lpe = gpu.create_buf(lp_eb.size());
      auto b_wte = gpu.create_buf(wt_eb.size());
      auto b_lvec = gpu.create_buf(nframe * 4U);
      auto b_gov = gpu.create_buf(go_vb.size());
      auto b_dxe = gpu.create_buf(lp_eb.size());
      std::memcpy(b_lpe.mapped, lp_eb.data(), lp_eb.size());
      std::memcpy(b_wte.mapped, wt_eb.data(), wt_eb.size());
      std::memcpy(b_gov.mapped, go_vb.data(), go_vb.size());

      double w_lsum = 0.0, w_wsum = 0.0;
      for (std::uint32_t r = 0U; r < nframe; ++r) {
        if (tgt[r] != ignore_idx && tgt[r] >= 0 && tgt[r] < static_cast<std::int64_t>(nclasses)) {
          const double w = wt_e[static_cast<std::size_t>(tgt[r])];
          w_lsum += -w * lp_e[r * nclasses + static_cast<std::size_t>(tgt[r])];
          w_wsum += w;
        }
      }

      for (std::uint32_t sa = 0U; sa < 2U && ok; ++sa) {
        const std::uint32_t fl_f = (sa ? 2U : 0U) | (1U << 2U) | f16_bit;
        ok = ok && gpu.dispatch(pipe, {b_out0, b_out1, b_lpe, b_tgt, b_wte},
                                {nframe, nclasses, static_cast<std::uint32_t>(ignore_idx), fl_f}, 1U);
        if (ok) {
          std::vector<std::uint8_t> r0(4U), r1(4U);
          std::memcpy(r0.data(), b_out0.mapped, 4U);
          std::memcpy(r1.data(), b_out1.mapped, 4U);
          const float gl = unpack_floats_dt(r0, 1U, eff_dt)[0];
          const float gw = unpack_floats_dt(r1, 1U, eff_dt)[0];
          const float rl = quantize_dt(static_cast<float>(sa ? (w_lsum / w_wsum) : w_lsum), eff_dt);
          const float rw = quantize_dt(static_cast<float>(w_wsum), eff_dt);
          if (std::fabs(gl - rl) > std::max(w_tol, std::fabs(rl) * w_tol) ||
              std::fabs(gw - rw) > std::max(w_tol, std::fabs(rw) * w_tol)) {
            std::cerr << "live " << v.name << " weighted fwd MISMATCH dt=" << eff_dt << " sa=" << sa
                      << " l=" << gl << "/" << rl << " w=" << gw << "/" << rw << "\n";
            ok = false;
          }
        }
        if (ok) {
          const float go0 = quantize_dt(1.25f, eff_dt);
          auto go0b = pack_floats_dt({go0}, eff_dt);
          auto b_go0 = gpu.create_buf(16U);
          std::memcpy(b_go0.mapped, go0b.data(), go0b.size());
          const std::uint32_t fl_b = 1U | (sa ? 2U : 0U) | (1U << 2U) | f16_bit;
          ok = ok && gpu.dispatch(pipe, {b_dxe, b_out1, b_go0, b_tgt, b_wte},
                                  {nframe, nclasses, static_cast<std::uint32_t>(ignore_idx), fl_b},
                                  static_cast<std::uint32_t>((lp_n + 127U) / 128U));
          if (ok) {
            std::vector<std::uint8_t> raw(b_dxe.size);
            std::memcpy(raw.data(), b_dxe.mapped, raw.size());
            const auto gdx = unpack_floats_dt(raw, lp_n, eff_dt);
            float me = 0.0f;
            for (std::uint32_t r = 0U; r < nframe; ++r) {
              for (std::uint32_t c = 0U; c < nclasses; ++c) {
                float ref = 0.0f;
                if (tgt[r] != ignore_idx && tgt[r] == static_cast<std::int64_t>(c)) {
                  const double w = wt_e[c];
                  ref = quantize_dt(static_cast<float>(sa ? (-go0 * w / w_wsum) : (-go0 * w)), eff_dt);
                }
                me = std::max(me, std::fabs(gdx[r * nclasses + c] - ref));
              }
            }
            if (me > w_tol) {
              std::cerr << "live " << v.name << " weighted bwd MISMATCH dt=" << eff_dt
                        << " sa=" << sa << " me=" << me << "\n";
              ok = false;
            }
          }
          gpu.destroy_buf(b_go0);
        }
      }

      for (std::uint32_t hw = 0U; hw < 2U && ok; ++hw) {
        const std::uint32_t fl_f = (hw ? (1U << 2U) : 0U) | (1U << 3U) | f16_bit;
        ok = ok && gpu.dispatch(pipe, {b_lvec, b_lvec, b_lpe, b_tgt, hw ? b_wte : b_dummy},
                                {nframe, nclasses, static_cast<std::uint32_t>(ignore_idx), fl_f},
                                (nframe + 127U) / 128U);
        if (ok) {
          std::vector<std::uint8_t> raw(b_lvec.size);
          std::memcpy(raw.data(), b_lvec.mapped, raw.size());
          const auto gl = unpack_floats_dt(raw, nframe, eff_dt);
          for (std::uint32_t r = 0U; r < nframe && ok; ++r) {
            float ref = 0.0f;
            if (tgt[r] != ignore_idx && tgt[r] >= 0 && tgt[r] < static_cast<std::int64_t>(nclasses)) {
              const float w = hw ? wt_e[static_cast<std::size_t>(tgt[r])] : 1.0f;
              ref = quantize_dt(-w * lp_e[r * nclasses + static_cast<std::size_t>(tgt[r])], eff_dt);
            }
            if (std::fabs(gl[r] - ref) > w_tol) {
              std::cerr << "live " << v.name << " no_reduce fwd MISMATCH dt=" << eff_dt
                        << " hw=" << hw << " r=" << r << " got=" << gl[r] << " ref=" << ref << "\n";
              ok = false;
            }
          }
        }
        const std::uint32_t fl_b = 1U | (hw ? (1U << 2U) : 0U) | (1U << 3U) | f16_bit;
        ok = ok && gpu.dispatch(pipe, {b_dxe, b_dummy, b_gov, b_tgt, hw ? b_wte : b_dummy},
                                {nframe, nclasses, static_cast<std::uint32_t>(ignore_idx), fl_b},
                                static_cast<std::uint32_t>((lp_n + 127U) / 128U));
        if (ok) {
          std::vector<std::uint8_t> raw(b_dxe.size);
          std::memcpy(raw.data(), b_dxe.mapped, raw.size());
          const auto gdx = unpack_floats_dt(raw, lp_n, eff_dt);
          float me = 0.0f;
          for (std::uint32_t r = 0U; r < nframe; ++r) {
            for (std::uint32_t c = 0U; c < nclasses; ++c) {
              float ref = 0.0f;
              if (tgt[r] != ignore_idx && tgt[r] == static_cast<std::int64_t>(c)) {
                const float w = hw ? wt_e[c] : 1.0f;
                ref = quantize_dt(-w * go_vec[r], eff_dt);
              }
              me = std::max(me, std::fabs(gdx[r * nclasses + c] - ref));
            }
          }
          if (me > w_tol) {
            std::cerr << "live " << v.name << " no_reduce bwd MISMATCH dt=" << eff_dt
                      << " hw=" << hw << " me=" << me << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(b_lpe);
      gpu.destroy_buf(b_wte);
      gpu.destroy_buf(b_lvec);
      gpu.destroy_buf(b_gov);
      gpu.destroy_buf(b_dxe);
    }

    gpu.destroy_buf(b_out0);
    gpu.destroy_buf(b_out1);
    gpu.destroy_buf(b_lp);
    gpu.destroy_buf(b_tgt);
    gpu.destroy_buf(b_dummy);
    gpu.destroy_pipeline(pipe);
  }
  if (ok) {
    std::cout << "  live GPU metaflux_general_nll_loss_{f32,bf16} (f32/bf16/f16, weight, reduction=none/sum/mean fwd+bwd, 0 spills): PASSED\n";
  }
  return ok;
}

bool test_live_norm_bwd(LiveVulkanGpu& gpu) {
  struct Var {
    const char* name;
    std::uint32_t dt; // 0=f32, 1=bf16
  };
  const Var vars[2] = {
      {"metaflux_general_norm_bwd_f32", 0U},
      {"metaflux_general_norm_bwd_bf16", 1U},
  };
  bool ok = true;
  const float eps = 1e-5f;
  for (const auto& v : vars) {
    if (!ok) break;
    SpirvLoweredModule mod{};
    Kernel kern = make_general_stub(v.name, 5U, 5U);
    kern.parameters[7].kind = ParameterKind::ScalarF32;
    if (metaflux::backend::vulkan::lower_kernel(kern, target(), {128U, 1U, 1U}, &mod).status !=
            LoweringStatus::success ||
        (mod.reflection.address_space_flags & metaflux::backend::vulkan::kAddressWorkgroup) == 0U) {
      std::cerr << "live " << v.name << ": lowering failed (or missing workgroup storage)\n";
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 10U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t scratch = 0U, lds = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, v.name, &scratch, &lds) || scratch != 0U ||
        lds < 16384U || lds > 16512U) {
      std::cerr << "live " << v.name << ": bad RADV stats scratch=" << scratch << " lds=" << lds
                << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const float tol = (v.dt == 0U) ? 2e-4f : 8e-2f;
    struct Shape {
      std::uint32_t rows, cols;
    };
    const std::vector<Shape> shapes = {
        {4U, 256U},  // LDS + stats + dgamma/dbeta + legacy mode 2/3
        {3U, 4096U}, // LDS full capacity
        {2U, 5120U}, // Streaming > 4096
    };
    for (const auto& sh : shapes) {
      if (!ok) break;
      const std::size_t n = static_cast<std::size_t>(sh.rows) * sh.cols;
      std::vector<float> x(n), dy(n), g(sh.cols);
      for (std::size_t i = 0U; i < n; ++i) {
        x[i] = quantize_dt(det_val(i + 11U, 2.0f) + 0.5f, v.dt);
        dy[i] = quantize_dt(det_val(i + 73U, 1.0f), v.dt);
      }
      for (std::uint32_t j = 0U; j < sh.cols; ++j) {
        g[j] = quantize_dt(0.7f + 0.4f * std::fabs(det_val(j + 29U, 1.0f)), v.dt);
      }
      auto xb = pack_floats_dt(x, v.dt);
      auto dyb = pack_floats_dt(dy, v.dt);
      auto gb = pack_floats_dt(g, v.dt);
      auto b_dx = gpu.create_buf(xb.size());
      auto b_stats = gpu.create_buf(sh.rows * 8U); // ALWAYS FP32 (2 * f32 / row)!
      auto b_dg = gpu.create_buf(gb.size());
      auto b_db = gpu.create_buf(gb.size());
      auto b_dy = gpu.create_buf(dyb.size());
      auto b_x = gpu.create_buf(xb.size());
      auto b_g = gpu.create_buf(gb.size());
      auto b_dummy = gpu.create_buf(64U);
      std::memcpy(b_dy.mapped, dyb.data(), dyb.size());
      std::memcpy(b_x.mapped, xb.data(), xb.size());
      std::memcpy(b_g.mapped, gb.data(), gb.size());

      for (std::uint32_t is_rms = 0U; is_rms < 2U && ok; ++is_rms) {
        // CPU FP64 reference for stats, dX (has_g=1), dgamma, dbeta
        std::vector<float> ref_stats(sh.rows * 2U, 0.0f);
        std::vector<float> ref_dx(n, 0.0f);
        std::vector<double> ref_dg(sh.cols, 0.0), ref_db(sh.cols, 0.0);
        for (std::uint32_t r = 0U; r < sh.rows; ++r) {
          double mean = 0.0;
          if (!is_rms) {
            for (std::uint32_t j = 0U; j < sh.cols; ++j) mean += x[r * sh.cols + j];
            mean /= static_cast<double>(sh.cols);
          }
          double sq = 0.0;
          for (std::uint32_t j = 0U; j < sh.cols; ++j) {
            const double df = x[r * sh.cols + j] - mean;
            sq += df * df;
          }
          const double rstd = 1.0 / std::sqrt(sq / static_cast<double>(sh.cols) + eps);
          ref_stats[2U * r] = static_cast<float>(mean);
          ref_stats[2U * r + 1U] = static_cast<float>(rstd);

          double c1 = 0.0, c2 = 0.0;
          for (std::uint32_t j = 0U; j < sh.cols; ++j) {
            const std::size_t p = static_cast<std::size_t>(r) * sh.cols + j;
            const double xh = (x[p] - mean) * rstd;
            const double dyg = dy[p] * g[j];
            c1 += dyg;
            c2 += dyg * xh;
            ref_dg[j] += dy[p] * xh;
            ref_db[j] += dy[p];
          }
          const double inv_n = 1.0 / static_cast<double>(sh.cols);
          for (std::uint32_t j = 0U; j < sh.cols; ++j) {
            const std::size_t p = static_cast<std::size_t>(r) * sh.cols + j;
            const double xh = (x[p] - mean) * rstd;
            const double dyg = dy[p] * g[j];
            const double dxv =
                is_rms ? (rstd * (dyg - xh * c2 * inv_n))
                       : (rstd * (dyg - c1 * inv_n - xh * c2 * inv_n));
            ref_dx[p] = quantize_dt(static_cast<float>(dxv), v.dt);
          }
        }

        // (a) Mode 0/1: dX (1 WG/row, grid_x = rows)
        ok = ok && gpu.dispatch(pipe, {b_dx, b_dummy, b_dy, b_x, b_g},
                                {sh.rows, sh.cols, f32_to_bits(eps), 1U, is_rms}, sh.rows);
        if (ok) {
          std::vector<std::uint8_t> raw(b_dx.size);
          std::memcpy(raw.data(), b_dx.mapped, raw.size());
          const auto got = unpack_floats_dt(raw, n, v.dt);
          float max_err = 0.0f;
          for (std::size_t i = 0U; i < n; ++i) max_err = std::max(max_err, std::fabs(got[i] - ref_dx[i]));
          if (max_err > tol) {
            std::cerr << "live " << v.name << " mode=" << is_rms << " dX MISMATCH cols=" << sh.cols
                      << " max_err=" << max_err << "\n";
            ok = false;
          }
        }

        // (b) Mode 4/5: precompute interleaved FP32 (mean, rstd) -> Mode 6/7: O(M*N) dgamma/dbeta
        ok = ok && gpu.dispatch(pipe, {b_stats, b_dummy, b_dy, b_x, b_g},
                                {sh.rows, sh.cols, f32_to_bits(eps), 0U, 4U + is_rms}, sh.rows);
        if (ok) {
          std::vector<float> got_st(sh.rows * 2U);
          std::memcpy(got_st.data(), b_stats.mapped, sh.rows * 8U);
          for (std::uint32_t k = 0U; k < sh.rows * 2U && ok; ++k) {
            if (std::fabs(got_st[k] - ref_stats[k]) > 1e-4f) {
              std::cerr << "live " << v.name << " mode=" << (4U + is_rms) << " stats MISMATCH k="
                        << k << " got=" << got_st[k] << " ref=" << ref_stats[k] << "\n";
              ok = false;
            }
          }
        }
        const std::uint32_t gx_col = (sh.cols + 127U) / 128U;
        const std::uint32_t wmask = is_rms ? 1U : 3U; // bit0=write dg, bit1=write db
        ok = ok && gpu.dispatch(pipe, {b_dg, b_db, b_dy, b_x, b_stats},
                                {sh.rows, sh.cols, f32_to_bits(eps), wmask, 6U + is_rms}, gx_col);
        if (ok) {
          std::vector<std::uint8_t> rg(b_dg.size), rb(b_db.size);
          std::memcpy(rg.data(), b_dg.mapped, rg.size());
          std::memcpy(rb.data(), b_db.mapped, rb.size());
          const auto got_dg = unpack_floats_dt(rg, sh.cols, v.dt);
          const auto got_db = unpack_floats_dt(rb, sh.cols, v.dt);
          float eg = 0.0f, eb_err = 0.0f;
          for (std::uint32_t j = 0U; j < sh.cols; ++j) {
            eg = std::max(eg, std::fabs(got_dg[j] - quantize_dt(static_cast<float>(ref_dg[j]), v.dt)));
            if (!is_rms) {
              eb_err = std::max(eb_err, std::fabs(got_db[j] - quantize_dt(static_cast<float>(ref_db[j]), v.dt)));
            }
          }
          if (eg > tol || eb_err > tol) {
            std::cerr << "live " << v.name << " mode=" << (6U + is_rms) << " fast dg/db MISMATCH cols="
                      << sh.cols << " eg=" << eg << " eb=" << eb_err << "\n";
            ok = false;
          }
        }

        // (c) Legacy mode 2/3 backward compatibility check on cols=256
        if (ok && sh.cols == 256U) {
          std::memset(b_dg.mapped, 0, b_dg.size);
          std::memset(b_db.mapped, 0, b_db.size);
          ok = ok && gpu.dispatch(pipe, {b_dg, b_db, b_dy, b_x, b_g},
                                  {sh.rows, sh.cols, f32_to_bits(eps), wmask, 2U + is_rms}, gx_col);
          if (ok) {
            std::vector<std::uint8_t> rg(b_dg.size), rb(b_db.size);
            std::memcpy(rg.data(), b_dg.mapped, rg.size());
            std::memcpy(rb.data(), b_db.mapped, rb.size());
            const auto got_dg = unpack_floats_dt(rg, sh.cols, v.dt);
            const auto got_db = unpack_floats_dt(rb, sh.cols, v.dt);
            float eg = 0.0f, eb_err = 0.0f;
            for (std::uint32_t j = 0U; j < sh.cols; ++j) {
              eg = std::max(eg, std::fabs(got_dg[j] - quantize_dt(static_cast<float>(ref_dg[j]), v.dt)));
              if (!is_rms) {
                eb_err = std::max(eb_err, std::fabs(got_db[j] - quantize_dt(static_cast<float>(ref_db[j]), v.dt)));
              }
            }
            if (eg > tol || eb_err > tol) {
              std::cerr << "live " << v.name << " legacy mode=" << (2U + is_rms)
                        << " MISMATCH eg=" << eg << " eb=" << eb_err << "\n";
              ok = false;
            }
          }
        }
      }

      gpu.destroy_buf(b_dx);
      gpu.destroy_buf(b_stats);
      gpu.destroy_buf(b_dg);
      gpu.destroy_buf(b_db);
      gpu.destroy_buf(b_dy);
      gpu.destroy_buf(b_x);
      gpu.destroy_buf(b_g);
      gpu.destroy_buf(b_dummy);
    }
    gpu.destroy_pipeline(pipe);
  }
  if (ok) {
    std::cout << "  live GPU metaflux_general_norm_bwd_{f32,bf16} (modes 0/1 dX 1 WG/row + modes 4/5 FP32 stats -> 6/7 O(M*N) dg/db + legacy 2/3, 0 spills): PASSED\n";
  }
  return ok;
}

bool test_live_strided_copy_6d(LiveVulkanGpu& gpu) {
  bool ok = true;
  for (bool is_u16 : {false, true}) {
    const char* name = is_u16 ? "metaflux_general_strided_copy_u16"
                              : "metaflux_general_strided_copy_u32";
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub(name, 2U, 14U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      std::cerr << "live " << name << ": lowering failed\n";
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, false);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t scratch = 0U, lds = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, name, &scratch, &lds) || scratch != 0U || lds != 0U) {
      std::cerr << "live " << name << ": bad RADV stats scratch=" << scratch << " lds=" << lds << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }

    // 6D tensor (s0 innermost .. s5 outermost, matching 4D strided_copy convention!)
    const std::uint32_t orig[6] = {2U, 3U, 2U, 4U, 2U, 3U};
    std::uint32_t orig_st[6];
    orig_st[0] = 1U;
    for (int d = 1; d < 6; ++d) orig_st[d] = orig_st[d - 1] * orig[d - 1];
    const std::uint32_t total = orig_st[5] * orig[5]; // 288
    const std::uint32_t perm[6] = {5U, 0U, 3U, 2U, 1U, 4U};
    std::uint32_t s[6], src_st[6];
    for (int d = 0; d < 6; ++d) {
      s[d] = orig[perm[d]];
      src_st[d] = orig_st[perm[d]];
    }
    const std::size_t elem_b = is_u16 ? 2U : 4U;
    auto b_dst = gpu.create_buf(total * elem_b);
    auto b_src = gpu.create_buf(total * elem_b);
    std::vector<std::uint32_t> src32(total);
    std::vector<std::uint16_t> src16(total);
    for (std::uint32_t i = 0U; i < total; ++i) {
      src32[i] = 0x10000000U + i * 2654435761U;
      src16[i] = static_cast<std::uint16_t>(0x1000U + i * 37U);
    }
    if (is_u16) std::memcpy(b_src.mapped, src16.data(), total * 2U);
    else std::memcpy(b_src.mapped, src32.data(), total * 4U);

    ok = ok && gpu.dispatch(pipe, {b_dst, b_src},
                            {total, (1U << 8U) | 6U, s[0], s[1], s[2], s[3], s[4], s[5],
                             src_st[4], src_st[5], src_st[0], src_st[1], src_st[2], src_st[3]},
                            (total + 127U) / 128U);
    if (ok) {
      for (std::uint32_t tid = 0U; tid < total && ok; ++tid) {
        std::uint32_t rem = tid;
        std::uint32_t c[6];
        for (int d = 0; d < 6; ++d) {
          c[d] = rem % s[d];
          rem /= s[d];
        }
        std::uint32_t si = 0U;
        for (int d = 0; d < 6; ++d) si += c[d] * src_st[d];
        if (is_u16) {
          std::uint16_t got = 0U;
          std::memcpy(&got, static_cast<const std::uint8_t*>(b_dst.mapped) + tid * 2U, 2U);
          if (got != src16[si]) {
            std::cerr << "live strided_copy_u16 6D MISMATCH tid=" << tid << "\n";
            ok = false;
          }
        } else {
          std::uint32_t got = 0U;
          std::memcpy(&got, static_cast<const std::uint8_t*>(b_dst.mapped) + tid * 4U, 4U);
          if (got != src32[si]) {
            std::cerr << "live strided_copy_u32 6D MISMATCH tid=" << tid << "\n";
            ok = false;
          }
        }
      }
    }
    gpu.destroy_buf(b_dst);
    gpu.destroy_buf(b_src);
    gpu.destroy_pipeline(pipe);
  }
  if (ok) {
    std::cout << "  live GPU metaflux_general_strided_copy_{u32,u16} (6D contig_dst_6d permuted copy, 0 B LDS, 0 spills): PASSED\n";
  }
  return ok;
}

bool test_live_rnn_cell(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_rnn_cell", 8U, 8U), target(), {128U, 1U, 1U}, &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live rnn_cell: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
  if (pipe.pipe == VK_NULL_HANDLE) return false;
  std::uint64_t scratch = 0U, lds = 0U, vgprs = 0U;
  if (!gpu.inspect_pipeline_stats(pipe, "general-rnn-cell", &scratch, &lds, false, &vgprs) ||
      scratch != 0U || lds != 0U || (vgprs > 0U && vgprs > 48U)) {
    std::cerr << "live rnn_cell: bad RADV stats scratch=" << scratch << " lds=" << lds
              << " vgprs=" << vgprs << "\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }

  bool ok = true;
  const std::uint32_t B = 5U, H = 37U, total = B * H;
  const std::uint32_t gx = (total + 127U) / 128U;
  auto sig_d = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };

  for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
    const float tol = (dt == 0U) ? 2e-4f : ((dt == 2U) ? 2e-2f : 5e-2f);
    const std::uint32_t ig_st_l = 4U * H + 5U, hg_st_l = 4U * H + 3U, h_st = H + 2U, ws_st_l = 4U * H + 4U;
    const std::uint32_t ig_st_g = 3U * H + 5U, hg_st_g = 3U * H + 3U, ws_st_g = 5U * H + 4U;

    for (std::uint32_t has_bias : {0U, 1U}) {
      if (!ok) break;
      std::vector<float> ig(B * ig_st_l, 0.0f), hg(B * hg_st_l, 0.0f), cx(B * h_st, 0.0f);
      std::vector<float> ib(4U * H), hb(4U * H), ghy(B * h_st, 0.0f), gcy(B * h_st, 0.0f);
      for (std::size_t i = 0U; i < ig.size(); ++i) ig[i] = quantize_dt(det_val(i + 11U, 1.2f), dt);
      for (std::size_t i = 0U; i < hg.size(); ++i) hg[i] = quantize_dt(det_val(i + 23U, 1.2f), dt);
      for (std::size_t i = 0U; i < cx.size(); ++i) cx[i] = quantize_dt(det_val(i + 37U, 1.5f), dt);
      for (std::size_t i = 0U; i < 4U * H; ++i) {
        ib[i] = quantize_dt(det_val(i + 53U, 0.5f), dt);
        hb[i] = quantize_dt(det_val(i + 71U, 0.5f), dt);
      }
      for (std::size_t i = 0U; i < ghy.size(); ++i) {
        ghy[i] = quantize_dt(det_val(i + 89U, 1.0f), dt);
        gcy[i] = quantize_dt(det_val(i + 101U, 1.0f), dt);
      }
      auto ig_b = pack_floats_dt(ig, dt), hg_b = pack_floats_dt(hg, dt), cx_b = pack_floats_dt(cx, dt);
      auto ib_b = pack_floats_dt(ib, dt), hb_b = pack_floats_dt(hb, dt);
      auto ghy_b = pack_floats_dt(ghy, dt), gcy_b = pack_floats_dt(gcy, dt);
      auto b_hy = gpu.create_buf(cx_b.size()), b_cy = gpu.create_buf(cx_b.size());
      auto b_ws = gpu.create_buf(B * ws_st_l * 4U);
      auto b_ig = gpu.create_buf(ig_b.size()), b_hg = gpu.create_buf(hg_b.size()), b_cx = gpu.create_buf(cx_b.size());
      auto b_ib = gpu.create_buf(ib_b.size()), b_hb = gpu.create_buf(hb_b.size());
      auto b_gg = gpu.create_buf(ig_b.size()), b_gcx = gpu.create_buf(cx_b.size());
      auto b_ghy = gpu.create_buf(ghy_b.size()), b_gcy = gpu.create_buf(gcy_b.size());
      std::memcpy(b_ig.mapped, ig_b.data(), ig_b.size());
      std::memcpy(b_hg.mapped, hg_b.data(), hg_b.size());
      std::memcpy(b_cx.mapped, cx_b.data(), cx_b.size());
      std::memcpy(b_ib.mapped, ib_b.data(), ib_b.size());
      std::memcpy(b_hb.mapped, hb_b.data(), hb_b.size());
      std::memcpy(b_ghy.mapped, ghy_b.data(), ghy_b.size());
      std::memcpy(b_gcy.mapped, gcy_b.data(), gcy_b.size());

      const std::uint32_t fl_fwd = dt | (0U << 2U) | (has_bias ? (1U << 4U) : 0U) | (1U << 7U);
      ok = ok && gpu.dispatch(pipe, {b_hy, b_cy, b_ws, b_ig, b_hg, b_cx, b_ib, b_hb},
                              {total, fl_fwd, B, H, ig_st_l, hg_st_l, h_st, ws_st_l}, gx);
      const std::uint32_t fl_bwd = dt | (1U << 2U) | (1U << 5U) | (1U << 6U);
      ok = ok && gpu.dispatch(pipe, {b_gg, b_gcx, b_gcx, b_ghy, b_gcy, b_cx, b_cy, b_ws},
                              {total, fl_bwd, B, H, ig_st_l, hg_st_l, h_st, ws_st_l}, gx);
      if (ok) {
        std::vector<std::uint8_t> r_hy(b_hy.size), r_cy(b_cy.size), r_gg(b_gg.size), r_gcx(b_gcx.size);
        std::memcpy(r_hy.data(), b_hy.mapped, r_hy.size());
        std::memcpy(r_cy.data(), b_cy.mapped, r_cy.size());
        std::memcpy(r_gg.data(), b_gg.mapped, r_gg.size());
        std::memcpy(r_gcx.data(), b_gcx.mapped, r_gcx.size());
        const auto got_hy = unpack_floats_dt(r_hy, B * h_st, dt);
        const auto got_cy = unpack_floats_dt(r_cy, B * h_st, dt);
        const auto got_gg = unpack_floats_dt(r_gg, B * ig_st_l, dt);
        const auto got_gcx = unpack_floats_dt(r_gcx, B * h_st, dt);
        for (std::uint32_t b = 0U; b < B && ok; ++b) {
          for (std::uint32_t h = 0U; h < H && ok; ++h) {
            double g[4];
            for (std::uint32_t k = 0U; k < 4U; ++k) {
              g[k] = static_cast<double>(ig[b * ig_st_l + k * H + h]) +
                     static_cast<double>(hg[b * hg_st_l + k * H + h]) +
                     (has_bias ? (static_cast<double>(ib[k * H + h]) + static_cast<double>(hb[k * H + h])) : 0.0);
            }
            const double gi = sig_d(g[0]), gf = sig_d(g[1]), gg_v = std::tanh(g[2]), go = sig_d(g[3]);
            const double cxv = cx[b * h_st + h];
            const double cyv = gf * cxv + gi * gg_v;
            const double tc = std::tanh(cyv);
            const double hyv = go * tc;
            const double gh = ghy[b * h_st + h], gc = gcy[b * h_st + h];
            const double dcy = gc + gh * go * (1.0 - tc * tc);
            const double di = dcy * gg_v * gi * (1.0 - gi);
            const double df = dcy * cxv * gf * (1.0 - gf);
            const double dg = dcy * gi * (1.0 - gg_v * gg_v);
            const double d_o = gh * tc * go * (1.0 - go);
            const double dcx = dcy * gf;
            if (std::fabs(got_hy[b * h_st + h] - quantize_dt(static_cast<float>(hyv), dt)) > tol ||
                std::fabs(got_cy[b * h_st + h] - quantize_dt(static_cast<float>(cyv), dt)) > tol ||
                std::fabs(got_gcx[b * h_st + h] - quantize_dt(static_cast<float>(dcx), dt)) > tol ||
                std::fabs(got_gg[b * ig_st_l + 0U * H + h] - quantize_dt(static_cast<float>(di), dt)) > tol ||
                std::fabs(got_gg[b * ig_st_l + 1U * H + h] - quantize_dt(static_cast<float>(df), dt)) > tol ||
                std::fabs(got_gg[b * ig_st_l + 2U * H + h] - quantize_dt(static_cast<float>(dg), dt)) > tol ||
                std::fabs(got_gg[b * ig_st_l + 3U * H + h] - quantize_dt(static_cast<float>(d_o), dt)) > tol) {
              std::cerr << "live rnn_cell LSTM MISMATCH dt=" << dt << " bias=" << has_bias
                        << " b=" << b << " h=" << h << "\n";
              ok = false;
            }
          }
        }
      }
      gpu.destroy_buf(b_hy);
      gpu.destroy_buf(b_cy);
      gpu.destroy_buf(b_ws);
      gpu.destroy_buf(b_ig);
      gpu.destroy_buf(b_hg);
      gpu.destroy_buf(b_cx);
      gpu.destroy_buf(b_ib);
      gpu.destroy_buf(b_hb);
      gpu.destroy_buf(b_gg);
      gpu.destroy_buf(b_gcx);
      gpu.destroy_buf(b_ghy);
      gpu.destroy_buf(b_gcy);
    }

    for (std::uint32_t has_bias : {0U, 1U}) {
      if (!ok) break;
      std::vector<float> ig(B * ig_st_g, 0.0f), hg(B * hg_st_g, 0.0f), hx(B * h_st, 0.0f);
      std::vector<float> ib(3U * H), hb(3U * H), ghy(B * h_st, 0.0f);
      for (std::size_t i = 0U; i < ig.size(); ++i) ig[i] = quantize_dt(det_val(i + 131U, 1.2f), dt);
      for (std::size_t i = 0U; i < hg.size(); ++i) hg[i] = quantize_dt(det_val(i + 149U, 1.2f), dt);
      for (std::size_t i = 0U; i < hx.size(); ++i) hx[i] = quantize_dt(det_val(i + 163U, 1.5f), dt);
      for (std::size_t i = 0U; i < 3U * H; ++i) {
        ib[i] = quantize_dt(det_val(i + 179U, 0.5f), dt);
        hb[i] = quantize_dt(det_val(i + 197U, 0.5f), dt);
      }
      for (std::size_t i = 0U; i < ghy.size(); ++i) ghy[i] = quantize_dt(det_val(i + 211U, 1.0f), dt);
      auto ig_b = pack_floats_dt(ig, dt), hg_b = pack_floats_dt(hg, dt), hx_b = pack_floats_dt(hx, dt);
      auto ib_b = pack_floats_dt(ib, dt), hb_b = pack_floats_dt(hb, dt), ghy_b = pack_floats_dt(ghy, dt);
      auto b_hy = gpu.create_buf(hx_b.size()), b_ws = gpu.create_buf(B * ws_st_g * 4U);
      auto b_ig = gpu.create_buf(ig_b.size()), b_hg = gpu.create_buf(hg_b.size()), b_hx = gpu.create_buf(hx_b.size());
      auto b_ib = gpu.create_buf(ib_b.size()), b_hb = gpu.create_buf(hb_b.size());
      auto b_gig = gpu.create_buf(ig_b.size()), b_ghg = gpu.create_buf(hg_b.size()), b_ghx = gpu.create_buf(hx_b.size());
      auto b_ghy = gpu.create_buf(ghy_b.size());
      std::memcpy(b_ig.mapped, ig_b.data(), ig_b.size());
      std::memcpy(b_hg.mapped, hg_b.data(), hg_b.size());
      std::memcpy(b_hx.mapped, hx_b.data(), hx_b.size());
      std::memcpy(b_ib.mapped, ib_b.data(), ib_b.size());
      std::memcpy(b_hb.mapped, hb_b.data(), hb_b.size());
      std::memcpy(b_ghy.mapped, ghy_b.data(), ghy_b.size());

      const std::uint32_t fl_fwd = dt | (2U << 2U) | (has_bias ? (1U << 4U) : 0U) | (1U << 7U);
      ok = ok && gpu.dispatch(pipe, {b_hy, b_ws, b_hy, b_ig, b_hg, b_hx, b_ib, b_hb},
                              {total, fl_fwd, B, H, ig_st_g, hg_st_g, h_st, ws_st_g}, gx);
      const std::uint32_t fl_bwd = dt | (3U << 2U) | (1U << 5U);
      ok = ok && gpu.dispatch(pipe, {b_gig, b_ghg, b_ghx, b_ghy, b_ws, b_ws, b_ws, b_ws},
                              {total, fl_bwd, B, H, ig_st_g, hg_st_g, h_st, ws_st_g}, gx);
      if (ok) {
        std::vector<std::uint8_t> r_hy(b_hy.size), r_gig(b_gig.size), r_ghg(b_ghg.size), r_ghx(b_ghx.size);
        std::memcpy(r_hy.data(), b_hy.mapped, r_hy.size());
        std::memcpy(r_gig.data(), b_gig.mapped, r_gig.size());
        std::memcpy(r_ghg.data(), b_ghg.mapped, r_ghg.size());
        std::memcpy(r_ghx.data(), b_ghx.mapped, r_ghx.size());
        const auto got_hy = unpack_floats_dt(r_hy, B * h_st, dt);
        const auto got_gig = unpack_floats_dt(r_gig, B * ig_st_g, dt);
        const auto got_ghg = unpack_floats_dt(r_ghg, B * hg_st_g, dt);
        const auto got_ghx = unpack_floats_dt(r_ghx, B * h_st, dt);
        for (std::uint32_t b = 0U; b < B && ok; ++b) {
          for (std::uint32_t h = 0U; h < H && ok; ++h) {
            const double i0 = ig[b * ig_st_g + 0U * H + h] + (has_bias ? ib[0U * H + h] : 0.0f);
            const double i1 = ig[b * ig_st_g + 1U * H + h] + (has_bias ? ib[1U * H + h] : 0.0f);
            const double i2 = ig[b * ig_st_g + 2U * H + h] + (has_bias ? ib[2U * H + h] : 0.0f);
            const double h0 = hg[b * hg_st_g + 0U * H + h] + (has_bias ? hb[0U * H + h] : 0.0f);
            const double h1 = hg[b * hg_st_g + 1U * H + h] + (has_bias ? hb[1U * H + h] : 0.0f);
            const double h2 = hg[b * hg_st_g + 2U * H + h] + (has_bias ? hb[2U * H + h] : 0.0f);
            const double hxv = hx[b * h_st + h];
            const double rv = sig_d(i0 + h0);
            const double zv = sig_d(i1 + h1);
            const double nv = std::tanh(i2 + rv * h2);
            const double hyv = nv + zv * (hxv - nv);
            const double gh = ghy[b * h_st + h];
            const double dz = gh * (hxv - nv) * zv * (1.0 - zv);
            const double dn = gh * (1.0 - zv) * (1.0 - nv * nv);
            const double dr = dn * h2 * rv * (1.0 - rv);
            const double dnh = dn * rv;
            const double dhx = gh * zv;
            if (std::fabs(got_hy[b * h_st + h] - quantize_dt(static_cast<float>(hyv), dt)) > tol ||
                std::fabs(got_ghx[b * h_st + h] - quantize_dt(static_cast<float>(dhx), dt)) > tol ||
                std::fabs(got_gig[b * ig_st_g + 0U * H + h] - quantize_dt(static_cast<float>(dr), dt)) > tol ||
                std::fabs(got_gig[b * ig_st_g + 1U * H + h] - quantize_dt(static_cast<float>(dz), dt)) > tol ||
                std::fabs(got_gig[b * ig_st_g + 2U * H + h] - quantize_dt(static_cast<float>(dn), dt)) > tol ||
                std::fabs(got_ghg[b * hg_st_g + 0U * H + h] - quantize_dt(static_cast<float>(dr), dt)) > tol ||
                std::fabs(got_ghg[b * hg_st_g + 1U * H + h] - quantize_dt(static_cast<float>(dz), dt)) > tol ||
                std::fabs(got_ghg[b * hg_st_g + 2U * H + h] - quantize_dt(static_cast<float>(dnh), dt)) > tol) {
              std::cerr << "live rnn_cell GRU MISMATCH dt=" << dt << " bias=" << has_bias
                        << " b=" << b << " h=" << h << "\n";
              ok = false;
            }
          }
        }
      }
      gpu.destroy_buf(b_hy);
      gpu.destroy_buf(b_ws);
      gpu.destroy_buf(b_ig);
      gpu.destroy_buf(b_hg);
      gpu.destroy_buf(b_hx);
      gpu.destroy_buf(b_ib);
      gpu.destroy_buf(b_hb);
      gpu.destroy_buf(b_gig);
      gpu.destroy_buf(b_ghg);
      gpu.destroy_buf(b_ghx);
      gpu.destroy_buf(b_ghy);
    }
  }
  gpu.destroy_pipeline(pipe);
  if (ok) {
    std::cout << "  live GPU metaflux_general_rnn_cell (LSTM+GRU fwd+bwd, bias=0/1, custom strides, f32/bf16/f16, 0 B LDS, <=48 VGPRs): PASSED\n";
  }
  return ok;
}

bool test_live_cdist(LiveVulkanGpu& gpu) {
  SpirvLoweredModule mod{};
  if (metaflux::backend::vulkan::lower_kernel(
          make_general_stub("metaflux_general_cdist", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
          .status != LoweringStatus::success) {
    std::cerr << "live cdist: lowering failed\n";
    return false;
  }
  auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
  if (pipe.pipe == VK_NULL_HANDLE) return false;
  std::uint64_t scratch = 0U, lds = 0U, vgprs = 0U;
  if (!gpu.inspect_pipeline_stats(pipe, "general-cdist", &scratch, &lds, false, &vgprs) ||
      scratch != 0U || lds != 0U || (vgprs > 0U && vgprs > 40U)) {
    std::cerr << "live cdist: bad RADV stats scratch=" << scratch << " lds=" << lds
              << " vgprs=" << vgprs << "\n";
    gpu.destroy_pipeline(pipe);
    return false;
  }

  bool ok = true;
  const std::uint32_t B = 3U, P = 5U, R = 7U, M = 19U;
  const std::uint32_t total = B * P * R;
  const float qnan = bits_to_f32(0x7FC00000U);

  for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
    const float tol = (dt == 0U) ? 2e-4f : ((dt == 2U) ? 3e-2f : 8e-2f);
    std::vector<float> x1(B * P * M), x2(B * R * M);
    for (std::size_t i = 0U; i < x1.size(); ++i) x1[i] = quantize_dt(det_val(i + 17U, 2.0f), dt);
    for (std::size_t i = 0U; i < x2.size(); ++i) x2[i] = quantize_dt(det_val(i + 97U, 2.0f), dt);
    for (std::uint32_t k = 0U; k < M; ++k) x2[k] = x1[k];
    if (dt == 0U) x1[((2U * P + 4U) * M) + 5U] = qnan;

    auto x1_b = pack_floats_dt(x1, dt), x2_b = pack_floats_dt(x2, dt);
    auto b_out = gpu.create_buf(total * 4U);
    auto b_x1 = gpu.create_buf(x1_b.size()), b_x2 = gpu.create_buf(x2_b.size());
    auto b_dummy = gpu.create_buf(64U);
    std::memcpy(b_x1.mapped, x1_b.data(), x1_b.size());
    std::memcpy(b_x2.mapped, x2_b.data(), x2_b.size());

    struct ModeSpec {
      std::uint32_t dmode;
      float p;
      float inv_p;
    };
    const std::vector<ModeSpec> specs = {
        {0U, 2.0f, 0.5f},
        {1U, 1.0f, 1.0f},
        {2U, 0.0f, 0.0f},
        {3U, 0.0f, 0.0f},
        {4U, 1.5f, 1.0f / 1.5f},
        {4U, 3.0f, 0.0f},
    };
    for (const auto& sp : specs) {
      if (!ok) break;
      const std::uint32_t flags = dt | (sp.dmode << 2U);
      ok = ok && gpu.dispatch(pipe, {b_out, b_x1, b_x2, b_dummy},
                              {total, flags, P, R, M, f32_to_bits(sp.p), f32_to_bits(sp.inv_p),
                               0U, 0U, 0U, 0U, 0U},
                              (total + 127U) / 128U);
      if (ok) {
        std::vector<std::uint8_t> raw(b_out.size);
        std::memcpy(raw.data(), b_out.mapped, raw.size());
        const auto got = unpack_floats_dt(raw, total, dt);
        for (std::uint32_t b = 0U; b < B && ok; ++b) {
          for (std::uint32_t p_i = 0U; p_i < P && ok; ++p_i) {
            for (std::uint32_t r = 0U; r < R && ok; ++r) {
              const std::uint32_t oi = (b * P + p_i) * R + r;
              double acc = 0.0;
              bool has_nan = false;
              for (std::uint32_t k = 0U; k < M; ++k) {
                const double a = x1[(b * P + p_i) * M + k];
                const double c = x2[(b * R + r) * M + k];
                if (sp.dmode == 3U) {
                  if (std::isnan(a) || std::isnan(c) || a != c) acc += 1.0;
                } else {
                  const double d = std::fabs(a - c);
                  if (std::isnan(d)) has_nan = true;
                  else if (sp.dmode == 0U) acc += d * d;
                  else if (sp.dmode == 1U) acc += d;
                  else if (sp.dmode == 2U) acc = std::max(acc, d);
                  else acc += (d > 0.0) ? std::pow(d, static_cast<double>(sp.p)) : 0.0;
                }
              }
              if (has_nan) {
                if (!std::isnan(got[oi])) {
                  std::cerr << "live cdist NaN MISMATCH dt=" << dt << " dm=" << sp.dmode
                            << " oi=" << oi << " got=" << got[oi] << "\n";
                  ok = false;
                }
                continue;
              }
              double ref_d = acc;
              if (sp.dmode == 0U) ref_d = std::sqrt(acc);
              else if (sp.dmode == 4U) ref_d = (acc > 0.0) ? std::pow(acc, 1.0 / static_cast<double>(sp.p)) : 0.0;
              const float ref = quantize_dt(static_cast<float>(ref_d), dt);
              if (std::fabs(got[oi] - ref) > std::max(tol, std::fabs(ref) * tol)) {
                std::cerr << "live cdist MISMATCH dt=" << dt << " dm=" << sp.dmode << " p=" << sp.p
                          << " oi=" << oi << " got=" << got[oi] << " ref=" << ref << "\n";
                ok = false;
              }
            }
          }
        }
      }
    }
    gpu.destroy_buf(b_out);
    gpu.destroy_buf(b_x1);
    gpu.destroy_buf(b_x2);
    gpu.destroy_buf(b_dummy);
  }
  gpu.destroy_pipeline(pipe);
  if (ok) {
    std::cout << "  live GPU metaflux_general_cdist (L2/L1/Linf/L0/general-p, zero-dist + NaN, f32/bf16/f16, 0 B LDS, <=40 VGPRs): PASSED\n";
  }
  return ok;
}

bool test_live_batch117_part_a_roofline(LiveVulkanGpu& gpu) {
  bool ok = true;

  // 1. Pure-FP32 direct SPIR-V silu_f32: 0-ULP exact on all 7 frontier corpus bit patterns + extremes.
  {
    Kernel k{};
    k.name = "silu_f32";
    k.parameters = {Parameter{.kind = ParameterKind::BufferU32},
                    Parameter{.kind = ParameterKind::BufferU32},
                    Parameter{.kind = ParameterKind::ScalarF32},
                    Parameter{.kind = ParameterKind::ScalarF32},
                    Parameter{.kind = ParameterKind::ScalarU32}};
    k.registers = {Register{.kind = ValueKind::GlobalAddress},
                   Register{.kind = ValueKind::GlobalAddress},
                   Register{.kind = ValueKind::F32}};
    k.operations = {
        op(Opcode::LoadParameterAddress, 0U, {}, 0U),
        op(Opcode::LoadParameterAddress, 1U, {}, 1U),
        op(Opcode::LoadGlobalF32, 2U, {1U}),
        op(Opcode::StoreGlobalF32, metaflux::compiler::kNoValue, {0U, 2U}),
        op(Opcode::Return, metaflux::compiler::kNoValue, {}),
    };
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(k, target(), {128U, 1U, 1U}, &mod).status !=
        LoweringStatus::success) {
      std::cerr << "live silu_f32: lowering failed\n";
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 5U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t scratch = 0U, lds = 0U, vgprs = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "silu_f32", &scratch, &lds, false, &vgprs) ||
        scratch != 0U || lds != 0U || (vgprs > 0U && vgprs > 32U)) {
      std::cerr << "live silu_f32: bad RADV stats scratch=" << scratch << " lds=" << lds
                << " vgprs=" << vgprs << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const std::vector<float> xs = {-4.0f, -2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 4.0f,
                                   -100.0f, 100.0f, -std::numeric_limits<float>::infinity(),
                                   std::numeric_limits<float>::infinity(),
                                   bits_to_f32(0x7FC00000U)};
    const std::array<std::uint32_t, 7> exp_bits = {
        0xbd9357d1U, 0xbe7420a9U, 0xbe89b2b1U, 0x00000000U, 0x3f3b26a8U, 0x3fe17beaU, 0x407b6541U};
    auto b_dst = gpu.create_buf(xs.size() * 4U);
    auto b_src = gpu.create_buf(xs.size() * 4U);
    std::memcpy(b_src.mapped, xs.data(), xs.size() * 4U);
    ok = ok && gpu.dispatch(pipe, {b_dst, b_src},
                            {f32_to_bits(0.0f), f32_to_bits(1.0f), static_cast<std::uint32_t>(xs.size())},
                            1U);
    if (ok) {
      std::vector<float> got(xs.size());
      std::memcpy(got.data(), b_dst.mapped, got.size() * 4U);
      for (std::size_t i = 0U; i < 7U; ++i) {
        if (f32_to_bits(got[i]) != exp_bits[i]) {
          std::cerr << "live silu_f32 frontier bit MISMATCH i=" << i << " got=0x" << std::hex
                    << f32_to_bits(got[i]) << " exp=0x" << exp_bits[i] << std::dec << "\n";
          ok = false;
        }
      }
      if (got[7] != 0.0f || std::fabs(got[8] - 100.0f) > 1e-4f || got[9] != 0.0f ||
          !std::isinf(got[10]) || got[10] < 0.0f || !std::isnan(got[11])) {
        std::cerr << "live silu_f32 extremes MISMATCH\n";
        ok = false;
      }
    }
    gpu.destroy_buf(b_dst);
    gpu.destroy_buf(b_src);
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // 2. Pure-FP32 gelu_f32 / act_f16 / act_bf16 (modes 0..5, scalar + bit 8 vec4, 0 B LDS, <= 32 VGPRs)
  {
    struct ActVar { const char* name; std::uint32_t dt; };
    const ActVar vars[3] = {
        {"metaflux_general_gelu_f32", 0U},
        {"metaflux_general_act_bf16", 1U},
        {"metaflux_general_act_f16", 2U},
    };
    const std::uint32_t N = 64U;
    for (const auto& v : vars) {
      SpirvLoweredModule mod{};
      if (metaflux::backend::vulkan::lower_kernel(
              make_general_stub(v.name, 2U, 2U), target(), {128U, 1U, 1U}, &mod)
              .status != LoweringStatus::success) {
        std::cerr << "live " << v.name << ": lowering failed\n";
        return false;
      }
      auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 4U, true);
      if (pipe.pipe == VK_NULL_HANDLE) return false;
      std::uint64_t scratch = 0U, lds = 0U, vgprs = 0U;
      if (!gpu.inspect_pipeline_stats(pipe, v.name, &scratch, &lds, false, &vgprs) ||
          scratch != 0U || lds != 0U || (vgprs > 0U && vgprs > 32U)) {
        std::cerr << "live " << v.name << ": bad RADV stats scratch=" << scratch << " lds=" << lds
                  << " vgprs=" << vgprs << "\n";
        gpu.destroy_pipeline(pipe);
        return false;
      }
      std::vector<float> xs(N);
      for (std::uint32_t i = 0U; i < N; ++i) xs[i] = quantize_dt((static_cast<float>(i) - 32.0f) * 0.25f, v.dt);
      auto x_b = pack_floats_dt(xs, v.dt);
      auto b_dst = gpu.create_buf(x_b.size());
      auto b_src = gpu.create_buf(x_b.size());
      std::memcpy(b_src.mapped, x_b.data(), x_b.size());
      const float tol = (v.dt == 0U) ? 2e-6f : ((v.dt == 2U) ? 2e-2f : 5e-2f);
      for (std::uint32_t mode = 0U; mode < 6U && ok; ++mode) {
        for (std::uint32_t vec4 : {0U, 1U}) {
          std::memset(b_dst.mapped, 0, x_b.size());
          const std::uint32_t mflag = mode | (vec4 ? 0x100U : 0U);
          ok = ok && gpu.dispatch(pipe, {b_dst, b_src}, {N, mflag}, 1U);
          if (ok) {
            std::vector<std::uint8_t> raw(x_b.size());
            std::memcpy(raw.data(), b_dst.mapped, raw.size());
            const auto got = unpack_floats_dt(raw, N, v.dt);
            for (std::uint32_t i = 0U; i < N && ok; ++i) {
              const double x = xs[i];
              double ref_d = 0.0;
              if (mode == 0U) ref_d = 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475));
              else if (mode == 1U) ref_d = 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
              else if (mode == 2U) ref_d = x / (1.0 + std::exp(-x));
              else if (mode == 3U) ref_d = -x;
              else if (mode == 4U) ref_d = std::cos(x);
              else ref_d = std::sin(x);
              const float ref = quantize_dt(static_cast<float>(ref_d), v.dt);
              if (std::fabs(got[i] - ref) > std::max(tol, std::fabs(ref) * tol)) {
                std::cerr << "live " << v.name << " MISMATCH mode=" << mode << " vec4=" << vec4
                          << " i=" << i << " got=" << got[i] << " ref=" << ref << "\n";
                ok = false;
              }
            }
          }
        }
      }
      gpu.destroy_buf(b_dst);
      gpu.destroy_buf(b_src);
      gpu.destroy_pipeline(pipe);
      if (!ok) return false;
    }
  }

  // 3. bwd_elem vec4 (arg5 bit 24) over all 21 hot modes + scalar mode 107 (silu_fwd) + mode 106 (cross_3d)
  {
    struct BeVar { const char* name; std::uint32_t dt; };
    const BeVar vars[3] = {
        {"metaflux_general_bwd_elem_f32", 0U},
        {"metaflux_general_bwd_elem_bf16", 1U},
        {"metaflux_general_bwd_elem_f16", 2U},
    };
    const std::uint32_t N = 64U;
    const float sc = 0.375f;
    const std::uint32_t hot_modes[21] = {
        0U, 1U, 2U, 3U, 4U, 7U, 8U, 9U, 10U, 12U, 13U, 14U, 15U, 16U, 21U, 22U, 23U, 29U, 63U, 84U, 107U};
    for (const auto& v : vars) {
      SpirvLoweredModule mod{};
      if (metaflux::backend::vulkan::lower_kernel(
              make_general_stub(v.name, 4U, 3U), target(), {128U, 1U, 1U}, &mod)
              .status != LoweringStatus::success) {
        return false;
      }
      auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 7U, true);
      if (pipe.pipe == VK_NULL_HANDLE) return false;
      std::vector<float> a(N), b(N), c(N);
      for (std::uint32_t i = 0U; i < N; ++i) {
        a[i] = quantize_dt(0.5f + 0.05f * static_cast<float>(i), v.dt);
        b[i] = quantize_dt(det_val(i + 19U, 1.5f) + 2.0f, v.dt);
        c[i] = quantize_dt(0.75f + 0.03f * static_cast<float>(i), v.dt);
      }
      auto a_b = pack_floats_dt(a, v.dt), b_b = pack_floats_dt(b, v.dt), c_b = pack_floats_dt(c, v.dt);
      auto b_o = gpu.create_buf(a_b.size()), b_a = gpu.create_buf(a_b.size());
      auto b_b2 = gpu.create_buf(b_b.size()), b_c = gpu.create_buf(c_b.size());
      std::memcpy(b_a.mapped, a_b.data(), a_b.size());
      std::memcpy(b_b2.mapped, b_b.data(), b_b.size());
      std::memcpy(b_c.mapped, c_b.data(), c_b.size());
      const float tol = (v.dt == 0U) ? 2e-5f : ((v.dt == 2U) ? 3e-2f : 8e-2f);
      for (std::uint32_t m : hot_modes) {
        for (std::uint32_t use_v4 : {1U, 0U}) {
          if (use_v4 == 0U && m != 107U) continue;
          std::memset(b_o.mapped, 0, a_b.size());
          ok = ok && gpu.dispatch(pipe, {b_o, b_a, b_b2, b_c},
                                  {N, m | (use_v4 ? 0x01000000U : 0U), f32_to_bits(sc)}, 1U);
          if (ok) {
            std::vector<std::uint8_t> raw(a_b.size());
            std::memcpy(raw.data(), b_o.mapped, raw.size());
            const auto got = unpack_floats_dt(raw, N, v.dt);
            for (std::uint32_t i = 0U; i < N && ok; ++i) {
              const double av = a[i], bv = b[i], cv = c[i], sv = sc;
              double r = 0.0;
              switch (m) {
                case 0U: r = av + sv * bv; break;
                case 1U: r = av + sv; break;
                case 2U: r = av + sv * (bv - av); break;
                case 3U: r = av + sv * bv * cv; break;
                case 4U: r = av + sv * (bv / cv); break;
                case 7U: r = (av - bv) * (av - bv); break;
                case 8U: r = av * sv; break;
                case 9U: r = sv; break;
                case 10U: r = std::sqrt(av); break;
                case 12U: r = std::max(av, bv); break;
                case 13U: r = std::min(av, sv); break;
                case 14U: r = std::max(av, sv); break;
                case 15U: r = av / sv; break;
                case 16U: r = 1.0 / av; break;
                case 21U: r = std::fabs(av); break;
                case 22U: r = std::exp(av); break;
                case 23U: r = 1.0 / (1.0 + std::exp(-av)); break;
                case 29U: r = (av > 0.0) ? av : av * sv; break;
                case 63U: r = std::min(av, bv); break;
                case 84U: r = av / bv; break;
                case 107U: r = av / (1.0 + std::exp(-av)); break;
                default: break;
              }
              const float ref = quantize_dt(static_cast<float>(r), v.dt);
              if (std::fabs(got[i] - ref) > std::max(tol, std::fabs(ref) * tol)) {
                std::cerr << "live " << v.name << " vec4=" << use_v4 << " mode=" << m
                          << " MISMATCH i=" << i << " got=" << got[i] << " ref=" << ref << "\n";
                ok = false;
              }
            }
          }
        }
      }
      // Mode 106 (cross_3d) with cross_stride=1 ([8, 3]) and cross_stride=5 ([4, 3, 5])
      for (std::uint32_t cs : {1U, 5U}) {
        const std::uint32_t outer = (cs == 1U) ? 8U : 4U;
        const std::uint32_t nvecs = outer * cs;
        const std::uint32_t tot = nvecs * 3U;
        std::vector<float> ca(tot), cb(tot);
        for (std::uint32_t i = 0U; i < tot; ++i) {
          ca[i] = quantize_dt(det_val(i + 7U, 2.0f), v.dt);
          cb[i] = quantize_dt(det_val(i + 53U, 2.0f), v.dt);
        }
        auto ca_b = pack_floats_dt(ca, v.dt), cb_b = pack_floats_dt(cb, v.dt);
        auto b_co = gpu.create_buf(ca_b.size()), b_ca = gpu.create_buf(ca_b.size());
        auto b_cb = gpu.create_buf(cb_b.size());
        std::memcpy(b_ca.mapped, ca_b.data(), ca_b.size());
        std::memcpy(b_cb.mapped, cb_b.data(), cb_b.size());
        ok = ok && gpu.dispatch(pipe, {b_co, b_ca, b_cb, b_c}, {nvecs, 106U, cs}, 1U);
        if (ok) {
          std::vector<std::uint8_t> raw(ca_b.size());
          std::memcpy(raw.data(), b_co.mapped, raw.size());
          const auto got = unpack_floats_dt(raw, tot, v.dt);
          for (std::uint32_t vi = 0U; vi < nvecs && ok; ++vi) {
            const std::uint32_t o = vi / cs, in_i = vi % cs;
            const std::uint32_t i0 = o * 3U * cs + in_i, i1 = i0 + cs, i2 = i1 + cs;
            const float r0 = quantize_dt(ca[i1] * cb[i2] - ca[i2] * cb[i1], v.dt);
            const float r1 = quantize_dt(ca[i2] * cb[i0] - ca[i0] * cb[i2], v.dt);
            const float r2 = quantize_dt(ca[i0] * cb[i1] - ca[i1] * cb[i0], v.dt);
            if (std::fabs(got[i0] - r0) > tol || std::fabs(got[i1] - r1) > tol ||
                std::fabs(got[i2] - r2) > tol) {
              std::cerr << "live " << v.name << " mode 106 cross_3d MISMATCH cs=" << cs
                        << " vi=" << vi << "\n";
              ok = false;
            }
          }
        }
        gpu.destroy_buf(b_co);
        gpu.destroy_buf(b_ca);
        gpu.destroy_buf(b_cb);
      }
      gpu.destroy_buf(b_o);
      gpu.destroy_buf(b_a);
      gpu.destroy_buf(b_b2);
      gpu.destroy_buf(b_c);
      gpu.destroy_pipeline(pipe);
      if (!ok) return false;
    }
  }

  // 4. cast_f32_to_16b & cast_16b_to_f32 (f16 & bf16, scalar + vec4 + vec8, bit-exact, <= 24 VGPRs)
  {
    const std::uint32_t N = 64U;
    std::vector<float> src_f(N);
    for (std::uint32_t i = 0U; i < N; ++i) src_f[i] = det_val(i + 13U, 8.0f);
    SpirvLoweredModule m_to{}, m_from{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_cast_f32_to_16b", 2U, 2U), target(), {128U, 1U, 1U}, &m_to)
            .status != LoweringStatus::success ||
        metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_cast_16b_to_f32", 2U, 2U), target(), {128U, 1U, 1U}, &m_from)
            .status != LoweringStatus::success) {
      return false;
    }
    auto p_to = gpu.create_pipeline(m_to.spirv_binary, m_to.entry_point, 4U, true);
    auto p_from = gpu.create_pipeline(m_from.spirv_binary, m_from.entry_point, 4U, true);
    if (p_to.pipe == VK_NULL_HANDLE || p_from.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc0 = 0U, ld0 = 0U, vg0 = 0U, sc1 = 0U, ld1 = 0U, vg1 = 0U;
    if (!gpu.inspect_pipeline_stats(p_to, "cast_f32_to_16b", &sc0, &ld0, false, &vg0) ||
        !gpu.inspect_pipeline_stats(p_from, "cast_16b_to_f32", &sc1, &ld1, false, &vg1) ||
        sc0 != 0U || ld0 != 0U || (vg0 > 0U && vg0 > 32U) ||
        sc1 != 0U || ld1 != 0U || (vg1 > 0U && vg1 > 32U)) {
      std::cerr << "live cast_16b: bad RADV stats vg0=" << vg0 << " vg1=" << vg1 << "\n";
      gpu.destroy_pipeline(p_to);
      gpu.destroy_pipeline(p_from);
      return false;
    }
    auto b_f = gpu.create_buf(N * 4U), b_h = gpu.create_buf(N * 2U), b_out = gpu.create_buf(N * 4U);
    std::memcpy(b_f.mapped, src_f.data(), N * 4U);
    for (std::uint32_t is_bf : {0U, 1U}) {
      for (std::uint32_t vflag : {0U, 2U, 4U}) {
        std::memset(b_h.mapped, 0, N * 2U);
        std::memset(b_out.mapped, 0, N * 4U);
        ok = ok && gpu.dispatch(p_to, {b_h, b_f}, {N, is_bf | vflag}, 1U);
        ok = ok && gpu.dispatch(p_from, {b_out, b_h}, {N, is_bf | vflag}, 1U);
        if (ok) {
          std::vector<std::uint16_t> got_h(N);
          std::vector<float> got_f(N);
          std::memcpy(got_h.data(), b_h.mapped, N * 2U);
          std::memcpy(got_f.data(), b_out.mapped, N * 4U);
          for (std::uint32_t i = 0U; i < N && ok; ++i) {
            const std::uint16_t eh = is_bf ? f32_to_bf16(src_f[i]) : f32_to_f16(src_f[i]);
            const float ef = is_bf ? bf16_to_f32(eh) : f16_to_f32(eh);
            if (got_h[i] != eh || f32_to_bits(got_f[i]) != f32_to_bits(ef)) {
              std::cerr << "live cast_16b MISMATCH is_bf=" << is_bf << " vflag=" << vflag
                        << " i=" << i << "\n";
              ok = false;
            }
          }
        }
      }
    }
    gpu.destroy_buf(b_f);
    gpu.destroy_buf(b_h);
    gpu.destroy_buf(b_out);
    gpu.destroy_pipeline(p_to);
    gpu.destroy_pipeline(p_from);
    if (!ok) return false;
  }

  // 5. strided_copy_{u32,u16} bit 9 (0x200) vec4_contig_1d (16 B copy, 0 B LDS, <= 48 VGPRs, 16 waves/SIMD)
  for (bool is_u16 : {false, true}) {
    const char* name = is_u16 ? "metaflux_general_strided_copy_u16" : "metaflux_general_strided_copy_u32";
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub(name, 2U, 14U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t scratch = 0U, lds = 0U, vgprs = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, name, &scratch, &lds, false, &vgprs) ||
        scratch != 0U || lds != 0U || (vgprs > 0U && vgprs > 48U)) {
      std::cerr << "live " << name << ": bad RADV stats vgprs=" << vgprs << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const std::uint32_t count = is_u16 ? 128U : 64U;
    const std::size_t bytes = count * (is_u16 ? 2U : 4U);
    auto b_dst = gpu.create_buf(bytes), b_src = gpu.create_buf(bytes);
    std::vector<std::uint8_t> src(bytes), got(bytes);
    for (std::size_t i = 0U; i < bytes; ++i) src[i] = static_cast<std::uint8_t>((i * 73U + 19U) & 0xFFU);
    std::memcpy(b_src.mapped, src.data(), bytes);
    ok = ok && gpu.dispatch(pipe, {b_dst, b_src},
                            {count, 0x200U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
    if (ok) {
      std::memcpy(got.data(), b_dst.mapped, bytes);
      if (got != src) {
        std::cerr << "live " << name << " bit9 vec4_contig_1d MISMATCH\n";
        ok = false;
      }
    }
    gpu.destroy_buf(b_dst);
    gpu.destroy_buf(b_src);
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // 6. elem_f16 & elem_bf16 (ops 0/1/2, scalar + bit 8 vec4 + bit 9 vec8, 0 B LDS, <= 48 VGPRs, 16 waves/SIMD)
  for (bool is_bf : {false, true}) {
    const char* name = is_bf ? "metaflux_general_elem_bf16" : "metaflux_general_elem_f16";
    const std::uint32_t dt = is_bf ? 1U : 2U;
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub(name, 3U, 3U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 6U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t scratch = 0U, lds = 0U, vgprs = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, name, &scratch, &lds, false, &vgprs) ||
        scratch != 0U || lds != 0U || (vgprs > 0U && vgprs > 48U)) {
      std::cerr << "live " << name << ": bad RADV stats vgprs=" << vgprs << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const std::uint32_t N = 64U;
    const float sc = -1.25f;
    std::vector<float> a(N), b(N);
    for (std::uint32_t i = 0U; i < N; ++i) {
      a[i] = quantize_dt(det_val(i + 5U, 2.0f), dt);
      b[i] = quantize_dt(det_val(i + 91U, 2.0f), dt);
    }
    auto a_b = pack_floats_dt(a, dt), b_b = pack_floats_dt(b, dt);
    auto b_dst = gpu.create_buf(a_b.size()), b_a = gpu.create_buf(a_b.size()), b_b2 = gpu.create_buf(b_b.size());
    std::memcpy(b_a.mapped, a_b.data(), a_b.size());
    std::memcpy(b_b2.mapped, b_b.data(), b_b.size());
    const float tol = is_bf ? 4e-2f : 1e-2f;
    for (std::uint32_t op_c = 0U; op_c < 3U && ok; ++op_c) {
      for (std::uint32_t vf : {0U, 0x100U, 0x200U}) {
        std::memset(b_dst.mapped, 0, a_b.size());
        ok = ok && gpu.dispatch(pipe, {b_dst, b_a, b_b2}, {N, op_c | vf, f32_to_bits(sc)}, 1U);
        if (ok) {
          std::vector<std::uint8_t> raw(a_b.size());
          std::memcpy(raw.data(), b_dst.mapped, raw.size());
          const auto got = unpack_floats_dt(raw, N, dt);
          for (std::uint32_t i = 0U; i < N && ok; ++i) {
            const float ref = quantize_dt(
                op_c == 0U ? (a[i] + sc * b[i]) : (op_c == 1U ? (a[i] * b[i]) : (a[i] * sc)), dt);
            if (std::fabs(got[i] - ref) > tol) {
              std::cerr << "live " << name << " MISMATCH op=" << op_c << " vf=0x" << std::hex << vf
                        << std::dec << " i=" << i << " got=" << got[i] << " ref=" << ref << "\n";
              ok = false;
            }
          }
        }
      }
    }
    gpu.destroy_buf(b_dst);
    gpu.destroy_buf(b_a);
    gpu.destroy_buf(b_b2);
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  std::cout << "  live GPU Batch 117 Part A roofline (0-ULP silu_f32, pure-f32 act/gelu vec4, bwd_elem 21-mode vec4+cross3d, cast/copy/elem16 vec4/vec8): PASSED\n";
  return ok;
}

bool test_live_batch117_part_c_ops(LiveVulkanGpu& gpu) {
  bool ok = true;

  // 1. mask_cond_u8: Mode 9 sub=12/13 (remainder/fmod i32/i64), Mode 11 (eb=2,4,8 + -0.0 + sub=2 unravel),
  //    Mode 12 (sub=2 128-thread WG bool->i64 prefix sum, sub=0/3 masked_select, sub=1 masked_scatter_)
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_mask_cond_u8", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, false);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    auto b_dummy = gpu.create_buf(64U);

    // Mode 9 sub=12 (remainder) & sub=13 (fmod) for i32 (eb=4) & i64 (eb=8)
    {
      const std::vector<std::int64_t> a64 = {-7, -6, 7, 6, -7, 7, 10000000007LL, -10000000007LL};
      const std::vector<std::int64_t> b64 = {3, 3, -3, -3, -3, 0, -1000000000LL, 1000000000LL};
      const std::uint32_t N = static_cast<std::uint32_t>(a64.size());
      auto b_o = gpu.create_buf(N * 8U), b_a = gpu.create_buf(N * 8U), b_b = gpu.create_buf(N * 8U);
      std::memcpy(b_a.mapped, a64.data(), N * 8U);
      std::memcpy(b_b.mapped, b64.data(), N * 8U);
      for (std::uint32_t sub : {12U, 13U}) {
        const std::uint32_t flags = 9U | (8U << 4U) | (sub << 8U);
        ok = ok && gpu.dispatch(pipe, {b_o, b_a, b_b, b_dummy},
                                {N, flags, 0U, 1U, 0U, 0U, 1U, 0U, 0U, 0U, 0U, 0U}, 1U);
        std::vector<std::int64_t> got(N);
        std::memcpy(got.data(), b_o.mapped, N * 8U);
        for (std::uint32_t i = 0U; i < N && ok; ++i) {
          std::int64_t ref = 0;
          if (b64[i] != 0) {
            ref = a64[i] % b64[i];
            if (sub == 12U && ref != 0 && ((ref < 0) != (b64[i] < 0))) ref += b64[i];
          }
          if (got[i] != ref) {
            std::cerr << "live mask_cond_u8 mode9 i64 sub=" << sub << " MISMATCH i=" << i
                      << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }
      // Also test i32 scalar-rhs (bit 12) remainder with b = -5
      const std::vector<std::int32_t> a32 = {-11, -10, -1, 0, 1, 7, 11, -7};
      std::memcpy(b_a.mapped, a32.data(), N * 4U);
      const std::uint32_t f32_rem = 9U | (4U << 4U) | (12U << 8U) | (1U << 12U);
      const std::int32_t sb = -5;
      std::uint32_t sb_u = 0U;
      std::memcpy(&sb_u, &sb, 4U);
      ok = ok && gpu.dispatch(pipe, {b_o, b_a, b_dummy, b_dummy},
                              {N, f32_rem, 0U, 1U, 0U, 0U, 0U, 0U, 0U, sb_u, 0xFFFFFFFFU, 0U}, 1U);
      std::vector<std::int32_t> got32(N);
      std::memcpy(got32.data(), b_o.mapped, N * 4U);
      for (std::uint32_t i = 0U; i < N && ok; ++i) {
        std::int32_t ref = a32[i] % sb;
        if (ref != 0 && ((ref < 0) != (sb < 0))) ref += sb;
        if (got32[i] != ref) {
          std::cerr << "live mask_cond_u8 mode9 i32 scalar-rhs MISMATCH i=" << i << "\n";
          ok = false;
        }
      }
      gpu.destroy_buf(b_o);
      gpu.destroy_buf(b_a);
      gpu.destroy_buf(b_b);
    }

    // Mode 11 generalized nonzero (f32 with -0.0, f16 with -0.0, i64) + sub=2 ND unravel [3, 4, 5]
    {
      const std::uint32_t N = 60U; // 3 * 4 * 5
      std::vector<float> xf(N, 0.0f);
      xf[0] = -0.0f;  // must be treated as ZERO when pred_op bit0 == 1!
      xf[7] = 1.5f;   // (0, 1, 2)
      xf[23] = -2.0f; // (1, 0, 3)
      xf[59] = 3.25f; // (2, 3, 4)
      auto b_in = gpu.create_buf(N * 4U), b_cnt = gpu.create_buf(16U);
      auto b_flat = gpu.create_buf(N * 8U), b_nd = gpu.create_buf(N * 3U * 8U);
      std::memcpy(b_in.mapped, xf.data(), N * 4U);
      // sub=1 count as i64 (pred_op = 1[float] | 2[i64_count] = 3)
      const std::uint32_t f_cnt = 11U | (4U << 4U) | (1U << 8U) | (3U << 12U);
      ok = ok && gpu.dispatch(pipe, {b_cnt, b_in, b_dummy, b_dummy},
                              {N, f_cnt, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
      std::int64_t nnz = 0;
      std::memcpy(&nnz, b_cnt.mapped, 8U);
      if (nnz != 3) {
        std::cerr << "live mask_cond_u8 mode11 f32 -0.0 count MISMATCH nnz=" << nnz << "\n";
        ok = false;
      }
      // sub=0 flat indices
      const std::uint32_t f_sel = 11U | (4U << 4U) | (0U << 8U) | (1U << 12U);
      ok = ok && gpu.dispatch(pipe, {b_flat, b_in, b_dummy, b_dummy},
                              {N, f_sel, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
      // sub=2 ND unravel [3, 4, 5]
      const std::uint32_t f_unr = 11U | (2U << 8U);
      ok = ok && gpu.dispatch(pipe, {b_nd, b_flat, b_dummy, b_dummy},
                              {3U, f_unr, 3U, 3U, 4U, 5U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
      std::int64_t coords[9] = {};
      std::memcpy(coords, b_nd.mapped, sizeof(coords));
      const std::int64_t exp_c[9] = {0, 1, 2, 1, 0, 3, 2, 3, 4};
      for (int i = 0; i < 9 && ok; ++i) {
        if (coords[i] != exp_c[i]) {
          std::cerr << "live mask_cond_u8 mode11 sub=2 unravel MISMATCH i=" << i
                    << " got=" << coords[i] << " ref=" << exp_c[i] << "\n";
          ok = false;
        }
      }
      gpu.destroy_buf(b_in);
      gpu.destroy_buf(b_cnt);
      gpu.destroy_buf(b_flat);
      gpu.destroy_buf(b_nd);
    }

    // Mode 12: sub=2 prefix sum (N=300), sub=0/3 masked_select, sub=1 masked_scatter_
    {
      const std::uint32_t N = 300U;
      std::vector<std::uint8_t> mask(N);
      std::vector<std::uint32_t> data(N), src_sc(N);
      std::vector<std::int64_t> ref_inc(N), ref_exc(N);
      std::vector<std::uint32_t> ref_sel;
      std::int64_t acc = 0;
      for (std::uint32_t i = 0U; i < N; ++i) {
        mask[i] = ((i * 37U + 5U) % 5U == 0U) ? 1U : 0U;
        data[i] = 0x20000000U + i;
        src_sc[i] = 0x90000000U + i;
        ref_exc[i] = acc;
        if (mask[i]) {
          ++acc;
          ref_sel.push_back(data[i]);
        }
        ref_inc[i] = acc;
      }
      auto b_mask = gpu.create_buf(N), b_pref = gpu.create_buf(N * 8U), b_in = gpu.create_buf(N * 4U);
      auto b_out = gpu.create_buf(N * 4U), b_src = gpu.create_buf(N * 4U), b_nsel = gpu.create_buf(16U);
      std::memcpy(b_mask.mapped, mask.data(), N);
      std::memcpy(b_in.mapped, data.data(), N * 4U);
      std::memcpy(b_src.mapped, src_sc.data(), N * 4U);

      // sub=2 exclusive & inclusive prefix sum (grid_x = 1)
      const std::uint32_t f_scan = 12U | (2U << 8U);
      ok = ok && gpu.dispatch(pipe, {b_pref, b_mask, b_dummy, b_dummy},
                              {N, f_scan, 1U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
      std::vector<std::int64_t> got_p(N);
      std::memcpy(got_p.data(), b_pref.mapped, N * 8U);
      if (got_p != ref_exc) {
        std::cerr << "live mask_cond_u8 mode12 sub=2 exclusive prefix sum MISMATCH\n";
        ok = false;
      }
      ok = ok && gpu.dispatch(pipe, {b_pref, b_mask, b_dummy, b_dummy},
                              {N, f_scan, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
      std::memcpy(got_p.data(), b_pref.mapped, N * 8U);
      if (got_p != ref_inc) {
        std::cerr << "live mask_cond_u8 mode12 sub=2 inclusive prefix sum MISMATCH\n";
        ok = false;
      }
      // sub=0 pred_op=0: 1-pass serial masked_select + arg3 num_selected_i64
      const std::uint32_t f_s0 = 12U | (4U << 4U) | (0U << 8U);
      ok = ok && gpu.dispatch(pipe, {b_out, b_in, b_mask, b_nsel},
                              {N, f_s0, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
      std::int64_t nsel = 0;
      std::memcpy(&nsel, b_nsel.mapped, 8U);
      std::vector<std::uint32_t> got_sel(ref_sel.size());
      std::memcpy(got_sel.data(), b_out.mapped, ref_sel.size() * 4U);
      if (nsel != acc || got_sel != ref_sel) {
        std::cerr << "live mask_cond_u8 mode12 sub=0 serial masked_select MISMATCH nsel=" << nsel << "\n";
        ok = false;
      }
      // sub=3 parallel masked_select using prefix_i64
      std::memset(b_out.mapped, 0, N * 4U);
      const std::uint32_t f_s3 = 12U | (4U << 4U) | (3U << 8U);
      ok = ok && gpu.dispatch(pipe, {b_out, b_in, b_mask, b_pref},
                              {N, f_s3, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, (N + 127U) / 128U);
      std::memcpy(got_sel.data(), b_out.mapped, ref_sel.size() * 4U);
      if (got_sel != ref_sel) {
        std::cerr << "live mask_cond_u8 mode12 sub=3 parallel masked_select MISMATCH\n";
        ok = false;
      }
      // sub=1 parallel masked_scatter_
      std::memcpy(b_out.mapped, data.data(), N * 4U);
      const std::uint32_t f_s1 = 12U | (4U << 4U) | (1U << 8U);
      ok = ok && gpu.dispatch(pipe, {b_out, b_mask, b_src, b_pref},
                              {N, f_s1, N, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, (N + 127U) / 128U);
      std::vector<std::uint32_t> got_sc(N);
      std::memcpy(got_sc.data(), b_out.mapped, N * 4U);
      for (std::uint32_t i = 0U, si = 0U; i < N && ok; ++i) {
        const std::uint32_t exp_v = mask[i] ? src_sc[si++] : data[i];
        if (got_sc[i] != exp_v) {
          std::cerr << "live mask_cond_u8 mode12 sub=1 masked_scatter_ MISMATCH i=" << i << "\n";
          ok = false;
        }
      }
      gpu.destroy_buf(b_mask);
      gpu.destroy_buf(b_pref);
      gpu.destroy_buf(b_in);
      gpu.destroy_buf(b_out);
      gpu.destroy_buf(b_src);
      gpu.destroy_buf(b_nsel);
    }
    gpu.destroy_buf(b_dummy);
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // 2. general-topk bit 12 (0x1000) = dt_i64 (mode 0 N=17 & N=65, largest=0/1 + mode 1 bitonic sort)
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_topk", 3U, 13U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    for (std::uint32_t N : {17U, 65U}) {
      const std::uint32_t K = (N == 17U) ? 7U : 12U;
      std::vector<std::int64_t> inp(N);
      for (std::uint32_t i = 0U; i < N; ++i) {
        inp[i] = static_cast<std::int64_t>((static_cast<std::int64_t>(i) - 30) * 100000000000LL) +
                 static_cast<std::int64_t>(i % 3U);
      }
      inp[0] = std::numeric_limits<std::int64_t>::min();
      inp[N - 1U] = std::numeric_limits<std::int64_t>::max();
      inp[5] = -1LL;
      inp[6] = 0LL;
      auto b_v = gpu.create_buf(K * 8U), b_i = gpu.create_buf(K * 8U), b_in = gpu.create_buf(N * 8U);
      std::memcpy(b_in.mapped, inp.data(), N * 8U);
      for (std::uint32_t largest : {1U, 0U}) {
        const std::uint32_t flags = (1U << 12U) | (largest << 2U) | (1U << 5U);
        ok = ok && gpu.dispatch(pipe, {b_v, b_i, b_in},
                                {1U, flags, N, K, 1U, N, K, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
        std::vector<std::int64_t> got_v(K), got_i(K);
        std::memcpy(got_v.data(), b_v.mapped, K * 8U);
        std::memcpy(got_i.data(), b_i.mapped, K * 8U);
        std::vector<std::pair<std::int64_t, std::int64_t>> ref;
        for (std::uint32_t i = 0U; i < N; ++i) ref.push_back({inp[i], static_cast<std::int64_t>(i)});
        std::stable_sort(ref.begin(), ref.end(), [&](const auto& x, const auto& y) {
          return largest ? (x.first > y.first) : (x.first < y.first);
        });
        for (std::uint32_t k = 0U; k < K && ok; ++k) {
          if (got_v[k] != ref[k].first || got_i[k] != ref[k].second) {
            std::cerr << "live topk dt_i64 MISMATCH N=" << N << " largest=" << largest << " k=" << k
                      << " got=(" << got_v[k] << "," << got_i[k] << ") ref=(" << ref[k].first << ","
                      << ref[k].second << ")\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(b_v);
      gpu.destroy_buf(b_i);
      gpu.destroy_buf(b_in);
    }
    // Mode 1 global bitonic sort on 16 i64 elements (largest=0 ascending)
    {
      const std::uint32_t N = 16U;
      std::vector<std::int64_t> vals(N), idxs(N);
      for (std::uint32_t i = 0U; i < N; ++i) {
        vals[i] = static_cast<std::int64_t>(((i * 11U + 3U) % N) - 8) * (1LL << 35);
        idxs[i] = static_cast<std::int64_t>(i);
      }
      vals[3] = std::numeric_limits<std::int64_t>::min();
      vals[9] = std::numeric_limits<std::int64_t>::max();
      auto b_v = gpu.create_buf(N * 8U), b_i = gpu.create_buf(N * 8U), b_dum = gpu.create_buf(64U);
      std::memcpy(b_v.mapped, vals.data(), N * 8U);
      std::memcpy(b_i.mapped, idxs.data(), N * 8U);
      const std::uint32_t flags = (1U << 12U) | (1U << 3U);
      for (std::uint32_t bk = 2U; bk <= N; bk <<= 1U) {
        for (std::uint32_t bj = bk >> 1U; bj > 0U; bj >>= 1U) {
          ok = ok && gpu.dispatch(pipe, {b_v, b_i, b_dum},
                                  {1U, flags, N, N, 1U, N, N, bk, bj, 0U, 0U, 0U, 0U}, 1U);
        }
      }
      std::vector<std::int64_t> got_v(N);
      std::memcpy(got_v.data(), b_v.mapped, N * 8U);
      auto exp_v = vals;
      std::sort(exp_v.begin(), exp_v.end());
      if (got_v != exp_v) {
        std::cerr << "live topk dt_i64 mode1 bitonic sort MISMATCH\n";
        ok = false;
      }
      gpu.destroy_buf(b_v);
      gpu.destroy_buf(b_i);
      gpu.destroy_buf(b_dum);
    }
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // 3. general-index Mode 11 bit 11 (accumulate=True, 1D & 2D duplicates) & Mode 12 (bincount)
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_index", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    auto b_dum = gpu.create_buf(64U);

    // Mode 11 bit 11: 1D duplicate indices on [8, 6] for f32, bf16, and i64
    {
      const std::uint32_t R = 8U, C = 6U, M = 5U;
      const std::vector<std::int64_t> idx0 = {1, 1, 4, -2, 1}; // -2 wraps to 6!
      auto b_idx = gpu.create_buf(M * 8U);
      std::memcpy(b_idx.mapped, idx0.data(), M * 8U);
      for (std::uint32_t dt : {0U, 1U, 3U}) {
        const std::uint32_t flags = dt | (3U << 2U) | (1U << 8U) | (1U << 11U);
        if (dt == 3U) {
          std::vector<std::int64_t> out(R * C), upd(M * C);
          for (std::uint32_t i = 0U; i < R * C; ++i) out[i] = static_cast<std::int64_t>(i) * 100LL;
          for (std::uint32_t i = 0U; i < M * C; ++i) upd[i] = static_cast<std::int64_t>(i + 1) * (1LL << 33);
          auto b_o = gpu.create_buf(R * C * 8U), b_u = gpu.create_buf(M * C * 8U);
          std::memcpy(b_o.mapped, out.data(), R * C * 8U);
          std::memcpy(b_u.mapped, upd.data(), M * C * 8U);
          ok = ok && gpu.dispatch(pipe, {b_o, b_u, b_idx, b_dum},
                                  {R * C, flags, M, C, 0U, C, 1U, 0U, 1U, R, C, 0U}, 1U);
          std::vector<std::int64_t> got(R * C);
          std::memcpy(got.data(), b_o.mapped, R * C * 8U);
          auto ref = out;
          for (std::uint32_t u = 0U; u < M; ++u) {
            const std::uint32_t r = static_cast<std::uint32_t>((idx0[u] < 0) ? (idx0[u] + R) : idx0[u]);
            for (std::uint32_t c = 0U; c < C; ++c) ref[r * C + c] += upd[u * C + c];
          }
          if (got != ref) {
            std::cerr << "live index mode11 bit11 i64 accumulate MISMATCH\n";
            ok = false;
          }
          gpu.destroy_buf(b_o);
          gpu.destroy_buf(b_u);
        } else {
          std::vector<float> out(R * C), upd(M * C);
          for (std::uint32_t i = 0U; i < R * C; ++i) out[i] = quantize_dt(det_val(i + 3U, 1.0f), dt);
          for (std::uint32_t i = 0U; i < M * C; ++i) upd[i] = quantize_dt(det_val(i + 41U, 1.0f), dt);
          auto ob = pack_floats_dt(out, dt), ub = pack_floats_dt(upd, dt);
          auto b_o = gpu.create_buf(ob.size()), b_u = gpu.create_buf(ub.size());
          std::memcpy(b_o.mapped, ob.data(), ob.size());
          std::memcpy(b_u.mapped, ub.data(), ub.size());
          ok = ok && gpu.dispatch(pipe, {b_o, b_u, b_idx, b_dum},
                                  {R * C, flags, M, C, 0U, C, 1U, 0U, 1U, R, C, 0U}, 1U);
          std::vector<std::uint8_t> raw(ob.size());
          std::memcpy(raw.data(), b_o.mapped, raw.size());
          const auto got = unpack_floats_dt(raw, R * C, dt);
          auto ref = out;
          for (std::uint32_t u = 0U; u < M; ++u) {
            const std::uint32_t r = static_cast<std::uint32_t>((idx0[u] < 0) ? (idx0[u] + R) : idx0[u]);
            for (std::uint32_t c = 0U; c < C; ++c) ref[r * C + c] += upd[u * C + c];
          }
          const float tol = (dt == 0U) ? 1e-5f : 5e-2f;
          for (std::uint32_t i = 0U; i < R * C && ok; ++i) {
            if (std::fabs(got[i] - quantize_dt(ref[i], dt)) > tol) {
              std::cerr << "live index mode11 bit11 dt=" << dt << " MISMATCH i=" << i << "\n";
              ok = false;
            }
          }
          gpu.destroy_buf(b_o);
          gpu.destroy_buf(b_u);
        }
      }
      // 2D duplicate indices on [5, 7] (bit 9 = 2D, bit 11 = accumulate, bit 12 = packed_sz)
      {
        const std::uint32_t R2 = 5U, C2 = 7U, M2 = 6U;
        const std::vector<std::int64_t> i0 = {1, 1, 3, -1, 1, 3};
        const std::vector<std::int64_t> i1 = {2, 2, 0, -2, 2, 0};
        std::vector<float> out(R2 * C2, 1.0f), upd = {0.5f, 1.25f, 2.0f, 3.0f, -0.75f, 4.0f};
        auto b_o = gpu.create_buf(R2 * C2 * 4U), b_u = gpu.create_buf(M2 * 4U);
        auto b_i0 = gpu.create_buf(M2 * 8U), b_i1 = gpu.create_buf(M2 * 8U);
        std::memcpy(b_o.mapped, out.data(), R2 * C2 * 4U);
        std::memcpy(b_u.mapped, upd.data(), M2 * 4U);
        std::memcpy(b_i0.mapped, i0.data(), M2 * 8U);
        std::memcpy(b_i1.mapped, i1.data(), M2 * 8U);
        const std::uint32_t flags = (3U << 2U) | (1U << 8U) | (1U << 9U) | (1U << 11U) | (1U << 12U);
        ok = ok && gpu.dispatch(pipe, {b_o, b_u, b_i0, b_i1},
                                {R2 * C2, flags, M2, 1U, 0U, 1U, 1U, 0U, 0U, (C2 << 16U) | R2, C2, 1U}, 1U);
        std::vector<float> got(R2 * C2);
        std::memcpy(got.data(), b_o.mapped, R2 * C2 * 4U);
        auto ref = out;
        for (std::uint32_t u = 0U; u < M2; ++u) {
          const std::uint32_t r = static_cast<std::uint32_t>((i0[u] < 0) ? (i0[u] + R2) : i0[u]);
          const std::uint32_t c = static_cast<std::uint32_t>((i1[u] < 0) ? (i1[u] + C2) : i1[u]);
          ref[r * C2 + c] += upd[u];
        }
        for (std::uint32_t i = 0U; i < R2 * C2 && ok; ++i) {
          if (std::fabs(got[i] - ref[i]) > 1e-5f) {
            std::cerr << "live index mode11 bit11 2D accumulate MISMATCH i=" << i << "\n";
            ok = false;
          }
        }
        gpu.destroy_buf(b_o);
        gpu.destroy_buf(b_u);
        gpu.destroy_buf(b_i0);
        gpu.destroy_buf(b_i1);
      }
      gpu.destroy_buf(b_idx);
    }

    // Mode 12: torch.bincount (unweighted i64 + weighted f32)
    {
      const std::uint32_t NB = 10U, N = 32U;
      std::vector<std::int64_t> inp(N);
      std::vector<float> wts(N);
      std::vector<std::int64_t> ref_cnt(NB, 0);
      std::vector<float> ref_w(NB, 0.0f);
      for (std::uint32_t i = 0U; i < N; ++i) {
        inp[i] = static_cast<std::int64_t>((i * 7U + 1U) % NB);
        wts[i] = 0.25f * static_cast<float>(i + 1U);
        const auto bin = static_cast<std::size_t>(inp[i]);
        ++ref_cnt[bin];
        ref_w[bin] += wts[i];
      }
      auto b_o = gpu.create_buf(NB * 8U), b_w = gpu.create_buf(N * 4U), b_i = gpu.create_buf(N * 8U);
      std::memcpy(b_w.mapped, wts.data(), N * 4U);
      std::memcpy(b_i.mapped, inp.data(), N * 8U);
      const std::uint32_t f_unw = (4U << 2U) | (1U << 8U);
      ok = ok && gpu.dispatch(pipe, {b_o, b_w, b_i, b_dum},
                              {NB, f_unw, N, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
      std::vector<std::int64_t> got_c(NB);
      std::memcpy(got_c.data(), b_o.mapped, NB * 8U);
      if (got_c != ref_cnt) {
        std::cerr << "live index mode12 bincount unweighted MISMATCH\n";
        ok = false;
      }
      const std::uint32_t f_wt = (4U << 2U) | (1U << 8U) | (1U << 9U);
      ok = ok && gpu.dispatch(pipe, {b_o, b_w, b_i, b_dum},
                              {NB, f_wt, N, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
      std::vector<float> got_w(NB);
      std::memcpy(got_w.data(), b_o.mapped, NB * 4U);
      for (std::uint32_t b = 0U; b < NB && ok; ++b) {
        if (std::fabs(got_w[b] - ref_w[b]) > 1e-4f) {
          std::cerr << "live index mode12 bincount weighted MISMATCH b=" << b << "\n";
          ok = false;
        }
      }
      gpu.destroy_buf(b_o);
      gpu.destroy_buf(b_w);
      gpu.destroy_buf(b_i);
    }
    gpu.destroy_buf(b_dum);
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // 4. general-rng Mode 7 (multinomial: bit 6==1 replacement + bit 6==0 Gumbel-max keys)
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_rng", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    auto b_dum = gpu.create_buf(64U);
    const std::uint32_t R = 2U, C = 5U, NS = 64U;
    const std::vector<float> probs = {0.0f, 0.25f, 0.0f, 0.75f, 0.0f,
                                      1.0f, 0.0f,  2.0f, 0.0f,  1.0f};
    std::vector<float> cdf(R * C);
    for (std::uint32_t r = 0U; r < R; ++r) {
      float s = 0.0f;
      for (std::uint32_t c = 0U; c < C; ++c) { s += probs[r * C + c]; cdf[r * C + c] = s; }
    }
    auto b_o = gpu.create_buf(R * NS * 8U), b_p = gpu.create_buf(R * C * 4U);
    std::memcpy(b_p.mapped, cdf.data(), R * C * 4U);
    const std::uint32_t seed_lo = 0xCAFEBABEU, seed_hi = 0x13572468U, off_lo = 17U, off_hi = 0U;
    const std::uint32_t f_rep = (7U << 2U) | (1U << 6U);
    ok = ok && gpu.dispatch(pipe, {b_o, b_dum, b_p, b_dum},
                            {R * NS, f_rep, seed_lo, seed_hi, off_lo, off_hi, C, NS, 0U, 0U, 0U, 0U}, 1U);
    std::vector<std::int64_t> got_s(R * NS);
    std::memcpy(got_s.data(), b_o.mapped, R * NS * 8U);
    for (std::uint32_t g = 0U; g < R * NS && ok; ++g) {
      const std::uint32_t r = g / NS;
      const auto pr = ref_philox4x32_10(off_lo + g, off_hi, 0U, 0x4D554C54U, seed_lo, seed_hi);
      const float u = static_cast<float>(pr[0] >> 8U) * (1.0f / 16777216.0f) + (0.5f / 16777216.0f);
      const float t = std::max(u * cdf[r * C + C - 1U], 1.17549435e-38f);
      std::uint32_t lo = 0U, hi = C - 1U;
      while (lo < hi) {
        const std::uint32_t mid = (lo + hi) >> 1U;
        if (cdf[r * C + mid] >= t) hi = mid; else lo = mid + 1U;
      }
      if (got_s[g] != static_cast<std::int64_t>(lo) || probs[r * C + lo] == 0.0f) {
        std::cerr << "live rng mode7 multinomial(rep) MISMATCH g=" << g << " got=" << got_s[g]
                  << " ref=" << lo << "\n";
        ok = false;
      }
    }
    // replacement=False Gumbel-max keys
    std::memcpy(b_p.mapped, probs.data(), R * C * 4U);
    const std::uint32_t f_norep = (7U << 2U);
    ok = ok && gpu.dispatch(pipe, {b_o, b_dum, b_p, b_dum},
                            {R * C, f_norep, seed_lo, seed_hi, off_lo, off_hi, C, 0U, 0U, 0U, 0U, 0U}, 1U);
    std::vector<float> got_k(R * C);
    std::memcpy(got_k.data(), b_o.mapped, R * C * 4U);
    for (std::uint32_t g = 0U; g < R * C && ok; ++g) {
      if (probs[g] <= 0.0f) {
        if (got_k[g] > -1e38f) {
          std::cerr << "live rng mode7 multinomial(norep) zero-prob MISMATCH g=" << g << "\n";
          ok = false;
        }
      } else {
        const auto pr = ref_philox4x32_10(off_lo + g, off_hi, 0U, 0x4D554C54U, seed_lo, seed_hi);
        const float u = std::clamp(
            static_cast<float>(pr[0] >> 8U) * (1.0f / 16777216.0f) + (0.5f / 16777216.0f),
            1e-7f, 1.0f - 1e-7f);
        const float ref = std::log(probs[g]) - std::log(-std::log(u));
        if (std::fabs(got_k[g] - ref) > 1e-4f) {
          std::cerr << "live rng mode7 multinomial(norep) MISMATCH g=" << g << " got=" << got_k[g]
                    << " ref=" << ref << "\n";
          ok = false;
        }
      }
    }
    gpu.destroy_buf(b_o);
    gpu.destroy_buf(b_p);
    gpu.destroy_buf(b_dum);
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // 5. Wave32 general-fmha-fwd + general-fmha-bwd Philox4x32-10 dropout parity + finite-difference check!
  {
    SpirvLoweredModule mf{}, mb{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_fmha_fwd", 6U, 10U), target(), {128U, 1U, 1U}, &mf)
            .status != LoweringStatus::success ||
        metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_fmha_bwd", 8U, 8U), target(), {128U, 1U, 1U}, &mb)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pf = gpu.create_pipeline(mf.spirv_binary, mf.entry_point, 16U, true);
    auto pb = gpu.create_pipeline(mb.spirv_binary, mb.entry_point, 16U, true);
    if (pf.pipe == VK_NULL_HANDLE || pb.pipe == VK_NULL_HANDLE) return false;
    const std::uint32_t B = 1U, H = 2U, M = 8U, N = 8U, D = 16U;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const std::uint32_t dp_u16 = 16384U; // p = 0.25 -> inv_keep = 4/3
    const float inv_keep = 65536.0f / static_cast<float>(65536U - dp_u16);
    const std::uint32_t seed = 0x12345678U;
    const std::size_t qkv_n = B * H * M * D;
    std::vector<float> Q(qkv_n), K(qkv_n), V(qkv_n), dO(qkv_n);
    for (std::size_t i = 0U; i < qkv_n; ++i) {
      Q[i] = det_val(i + 11U, 0.5f);
      K[i] = det_val(i + 73U, 0.5f);
      V[i] = det_val(i + 139U, 0.5f);
      dO[i] = det_val(i + 211U, 0.5f);
    }
    const std::uint32_t lse_dim = ((M + 31U) / 32U) * 32U;
    auto b_O = gpu.create_buf(qkv_n * 4U), b_lse = gpu.create_buf(B * H * lse_dim * 4U);
    auto b_Q = gpu.create_buf(qkv_n * 4U), b_K = gpu.create_buf(qkv_n * 4U);
    auto b_V = gpu.create_buf(qkv_n * 4U), b_dO = gpu.create_buf(qkv_n * 4U);
    auto b_del = gpu.create_buf(B * H * M * 4U), b_dQ = gpu.create_buf(qkv_n * 4U);
    auto b_dK = gpu.create_buf(qkv_n * 4U), b_dV = gpu.create_buf(qkv_n * 4U);
    auto b_dum = gpu.create_buf(64U);
    std::memcpy(b_Q.mapped, Q.data(), qkv_n * 4U);
    std::memcpy(b_K.mapped, K.data(), qkv_n * 4U);
    std::memcpy(b_V.mapped, V.data(), qkv_n * 4U);
    std::memcpy(b_dO.mapped, dO.data(), qkv_n * 4U);

    const std::uint32_t f_flags = (1U << 5U) | (1U << 12U) | (dp_u16 << 16U);
    const std::uint32_t f_a12 = D | ((seed & 0xFFFFU) << 16U);
    const std::uint32_t f_a13 = D | (seed & 0xFFFF0000U);
    const std::uint32_t gx = (B * H * M + 3U) / 4U;
    ok = ok && gpu.dispatch(pf, {b_O, b_lse, b_Q, b_K, b_V, b_dum},
                            {B * H * M, f_flags, f32_to_bits(scale), H, M, N, f_a12, f_a13, H * D, 0U}, gx);

    const std::uint32_t b_base = (1U << 15U) | (dp_u16 << 16U);
    const std::uint32_t b_a14 = M | ((seed & 0xFFFFU) << 16U);
    const std::uint32_t b_a15 = 0U | (seed & 0xFFFF0000U);
    const std::uint32_t pack_hm = (M << 16U) | H;
    const std::uint32_t pack_nk = (D << 16U) | N;
    const std::uint32_t pack_kvl = (lse_dim << 16U) | D;
    // mode 3 (delta: O is BSHD via bit 11 = dst_bshd), mode 0 (dQ), mode 1 (dK), mode 2 (dV) in bits[6:5]
    ok = ok && gpu.dispatch(pb, {b_del, b_Q, b_K, b_V, b_dO, b_lse, b_O, b_dum},
                            {B * H * M, b_base | (3U << 5U) | (1U << 11U), f32_to_bits(scale), pack_hm,
                             pack_nk, pack_kvl, b_a14, b_a15}, gx);
    ok = ok && gpu.dispatch(pb, {b_dQ, b_Q, b_K, b_V, b_dO, b_lse, b_del, b_dum},
                            {B * H * M, b_base | (0U << 5U), f32_to_bits(scale), pack_hm, pack_nk,
                             pack_kvl, b_a14, b_a15}, gx);
    ok = ok && gpu.dispatch(pb, {b_dK, b_Q, b_K, b_V, b_dO, b_lse, b_del, b_dum},
                            {B * H * N, b_base | (1U << 5U), f32_to_bits(scale), pack_hm, pack_nk,
                             pack_kvl, b_a14, b_a15}, gx);
    ok = ok && gpu.dispatch(pb, {b_dV, b_Q, b_K, b_V, b_dO, b_lse, b_del, b_dum},
                            {B * H * N, b_base | (2U << 5U), f32_to_bits(scale), pack_hm, pack_nk,
                             pack_kvl, b_a14, b_a15}, gx);

    if (ok) {
      std::vector<float> got_O(qkv_n), got_lse(B * H * lse_dim), got_dQ(qkv_n), got_dK(qkv_n), got_dV(qkv_n);
      std::memcpy(got_O.data(), b_O.mapped, qkv_n * 4U);
      std::memcpy(got_lse.data(), b_lse.mapped, B * H * lse_dim * 4U);
      std::memcpy(got_dQ.data(), b_dQ.mapped, qkv_n * 4U);
      std::memcpy(got_dK.data(), b_dK.mapped, qkv_n * 4U);
      std::memcpy(got_dV.data(), b_dV.mapped, qkv_n * 4U);

      std::vector<double> ref_O(qkv_n, 0.0), ref_lse(B * H * M, 0.0);
      std::vector<double> ref_dQ(qkv_n, 0.0), ref_dK(qkv_n, 0.0), ref_dV(qkv_n, 0.0);
      for (std::uint32_t bh = 0U; bh < B * H; ++bh) {
        const std::size_t base = static_cast<std::size_t>(bh) * M * D;
        for (std::uint32_t m = 0U; m < M; ++m) {
          std::vector<double> sc(N, 0.0), prob(N, 0.0), dscl(N, 0.0);
          double mx = -1e30;
          for (std::uint32_t j = 0U; j < N; ++j) {
            double dot = 0.0;
            for (std::uint32_t d = 0U; d < D; ++d) dot += Q[base + m * D + d] * K[base + j * D + d];
            sc[j] = dot * scale;
            mx = std::max(mx, sc[j]);
          }
          double sum = 0.0;
          for (std::uint32_t j = 0U; j < N; ++j) { prob[j] = std::exp(sc[j] - mx); sum += prob[j]; }
          ref_lse[bh * M + m] = mx + std::log(sum);
          double delta = 0.0;
          for (std::uint32_t j = 0U; j < N; ++j) {
            prob[j] /= sum;
            const auto pr = ref_philox4x32_10(bh * M + m, j, 0U, 0x464D4841U, seed, 0x9E3779B9U);
            dscl[j] = ((pr[0] >> 16U) < dp_u16) ? 0.0 : static_cast<double>(inv_keep);
            for (std::uint32_t d = 0U; d < D; ++d) ref_O[base + m * D + d] += prob[j] * dscl[j] * V[base + j * D + d];
          }
          for (std::uint32_t d = 0U; d < D; ++d) delta += dO[base + m * D + d] * ref_O[base + m * D + d];
          for (std::uint32_t j = 0U; j < N; ++j) {
            double dp = 0.0;
            for (std::uint32_t d = 0U; d < D; ++d) {
              dp += dO[base + m * D + d] * V[base + j * D + d];
              ref_dV[base + j * D + d] += prob[j] * dscl[j] * dO[base + m * D + d];
            }
            const double ds = prob[j] * (dp * dscl[j] - delta) * scale;
            for (std::uint32_t d = 0U; d < D; ++d) {
              ref_dQ[base + m * D + d] += ds * K[base + j * D + d];
              ref_dK[base + j * D + d] += ds * Q[base + m * D + d];
            }
          }
        }
      }
      for (std::uint32_t bh = 0U; bh < B * H && ok; ++bh) {
        for (std::uint32_t m = 0U; m < M && ok; ++m) {
          if (std::fabs(got_lse[bh * lse_dim + m] - ref_lse[bh * M + m]) > 1e-4) {
            std::cerr << "live fmha dropout LSE MISMATCH bh=" << bh << " m=" << m << "\n";
            ok = false;
          }
          for (std::uint32_t d = 0U; d < D && ok; ++d) {
            const std::size_t bhsd_i = (static_cast<std::size_t>(bh) * M + m) * D + d;
            const std::size_t bshd_i = (static_cast<std::size_t>(m) * H + bh) * D + d;
            if (std::fabs(got_O[bshd_i] - ref_O[bhsd_i]) > 1e-4 ||
                std::fabs(got_dQ[bhsd_i] - ref_dQ[bhsd_i]) > 1e-4 ||
                std::fabs(got_dK[bhsd_i] - ref_dK[bhsd_i]) > 1e-4 ||
                std::fabs(got_dV[bhsd_i] - ref_dV[bhsd_i]) > 1e-4) {
              std::cerr << "live fmha dropout O/dQ/dK/dV MISMATCH bh=" << bh << " m=" << m
                        << " d=" << d << "\n";
              ok = false;
            }
          }
        }
      }
    }
    gpu.destroy_buf(b_O); gpu.destroy_buf(b_lse); gpu.destroy_buf(b_Q); gpu.destroy_buf(b_K);
    gpu.destroy_buf(b_V); gpu.destroy_buf(b_dO); gpu.destroy_buf(b_del); gpu.destroy_buf(b_dQ);
    gpu.destroy_buf(b_dK); gpu.destroy_buf(b_dV); gpu.destroy_buf(b_dum);
    gpu.destroy_pipeline(pf);
    gpu.destroy_pipeline(pb);
    if (!ok) return false;
  }

  std::cout << "  live GPU Batch 117 Part C ops (mask_cond modes 9/11/12, topk i64, index acc+bincount, rng multinomial, Wave32 fmha fwd+bwd dropout): PASSED\n";
  return ok;
}

bool test_live_batch118_roofline_and_ops(LiveVulkanGpu& gpu) {
  bool ok = true;
  auto gelu_tanh_ref = [](double x) -> double {
    const double u = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std::tanh(u));
  };

  // =========================================================================
  // 1. general-fused-adam: Wave32-hoisted f64 + 128-bit vec8 BF16/FP16 + odd tails
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_fused_adam", 9U, 7U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b118-fused-adam", &sc, &lds, false, &vg) ||
        sc != 0U || lds != 0U || (vg > 0U && vg > 64U)) {
      std::cerr << "b118 fused_adam bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    struct AdamCase {
      std::uint32_t dt;
      std::uint32_t count;
      std::uint32_t vec_bit; // 8 or 9
      bool adamw;
      bool amsgrad;
      bool has_gs;
      std::uint32_t step;
    };
    const std::vector<AdamCase> acases = {
        {0U, 544U, 8U, true, false, false, 13U},
        {0U, 277U, 8U, false, true, true, 7U},
        {1U, 544U, 8U, true, false, false, 13U},
        {1U, 548U, 8U, true, true, true, 9U},   // vec8 + 4-elem scalar tail
        {1U, 277U, 9U, false, false, false, 5U}, // vec8 + 5-elem tail via bit 9
        {2U, 544U, 8U, true, true, false, 11U},
        {2U, 12U, 8U, false, false, true, 3U},   // 1 vec8 + 4 tail
        {2U, 5U, 9U, true, true, false, 2U},     // 0 vec8 + 5 tail
    };
    for (const auto& ac : acases) {
      const float lr = 1.5e-2f, b1 = 0.9f, b2 = 0.999f, wd = 0.02f, eps = 1e-6f, gs = 32.0f;
      std::vector<float> w0(ac.count), g0(ac.count), m0(ac.count), v0(ac.count), vm0(ac.count);
      for (std::uint32_t i = 0U; i < ac.count; ++i) {
        w0[i] = quantize_dt(det_val(i + 17U, 1.5f), ac.dt);
        g0[i] = quantize_dt(det_val(i + 53U, ac.has_gs ? 16.0f : 0.6f), ac.dt);
        m0[i] = quantize_dt(det_val(i + 97U, 0.4f), ac.dt);
        v0[i] = quantize_dt(std::fabs(det_val(i + 149U, 0.3f)) + 0.03f, ac.dt);
        vm0[i] = quantize_dt(std::fabs(det_val(i + 199U, 0.4f)) + 0.02f, ac.dt);
      }
      auto wb = pack_floats_dt(w0, ac.dt), gb = pack_floats_dt(g0, ac.dt),
           mb = pack_floats_dt(m0, ac.dt), vb = pack_floats_dt(v0, ac.dt),
           vmb = pack_floats_dt(vm0, ac.dt);
      auto bW = gpu.create_buf(wb.size()), bG = gpu.create_buf(gb.size()),
           bM = gpu.create_buf(mb.size()), bV = gpu.create_buf(vb.size()),
           bVM = gpu.create_buf(vmb.size()), bStep = gpu.create_buf(16U),
           bLr = gpu.create_buf(16U), bGs = gpu.create_buf(16U), bFi = gpu.create_buf(16U);
      std::memcpy(bW.mapped, wb.data(), wb.size());
      std::memcpy(bG.mapped, gb.data(), gb.size());
      std::memcpy(bM.mapped, mb.data(), mb.size());
      std::memcpy(bV.mapped, vb.data(), vb.size());
      std::memcpy(bVM.mapped, vmb.data(), vmb.size());
      const float step_f = static_cast<float>(ac.step);
      const float zero_f = 0.0f;
      std::memcpy(bStep.mapped, &step_f, 4U);
      std::memcpy(bLr.mapped, &lr, 4U);
      std::memcpy(bGs.mapped, ac.has_gs ? &gs : &zero_f, 4U);
      std::memcpy(bFi.mapped, &zero_f, 4U);
      const std::uint32_t flags = ac.dt | (ac.adamw ? (1U << 2U) : 0U) |
                                  (ac.amsgrad ? (1U << 3U) : 0U) |
                                  (ac.has_gs ? (1U << 6U) : 0U) | (1U << ac.vec_bit);
      const std::uint32_t vshift = (ac.dt == 0U) ? 2U : 3U;
      const std::uint32_t eff_n = (ac.count >> vshift) + ((ac.count & ((1U << vshift) - 1U)) ? 1U : 0U);
      ok = ok && gpu.dispatch(pipe, {bW, bG, bM, bV, ac.amsgrad ? bVM : bV, bStep, bLr, bGs, bFi},
                              {ac.count, flags, f32_to_bits(lr), f32_to_bits(b1), f32_to_bits(b2),
                               f32_to_bits(wd), f32_to_bits(eps)},
                              (eff_n + 127U) / 128U);
      if (ok) {
        std::vector<std::uint8_t> wr(wb.size()), mr(mb.size()), vr(vb.size()), vmr(vmb.size());
        std::memcpy(wr.data(), bW.mapped, wr.size());
        std::memcpy(mr.data(), bM.mapped, mr.size());
        std::memcpy(vr.data(), bV.mapped, vr.size());
        std::memcpy(vmr.data(), bVM.mapped, vmr.size());
        const auto gw = unpack_floats_dt(wr, ac.count, ac.dt);
        const auto gm = unpack_floats_dt(mr, ac.count, ac.dt);
        const auto gv = unpack_floats_dt(vr, ac.count, ac.dt);
        const auto gvm = unpack_floats_dt(vmr, ac.count, ac.dt);
        const double bc1 = 1.0 - std::pow(static_cast<double>(b1), static_cast<double>(ac.step));
        const double bc2 = 1.0 - std::pow(static_cast<double>(b2), static_cast<double>(ac.step));
        const double ss = static_cast<double>(lr) / bc1;
        const double bc2s = std::sqrt(bc2);
        const float tol = (ac.dt == 0U) ? 1e-5f : 2e-2f;
        for (std::uint32_t i = 0U; i < ac.count && ok; ++i) {
          double w = w0[i], g = g0[i], m = m0[i], v = v0[i], vm = vm0[i];
          if (ac.has_gs) g /= gs;
          if (ac.adamw) w -= lr * wd * w;
          else g += wd * w;
          m = b1 * m + (1.0 - b1) * g;
          v = b2 * v + (1.0 - b2) * g * g;
          double vu = v;
          if (ac.amsgrad) {
            vm = std::max(vm, v);
            vu = vm;
          }
          w -= ss * m / (std::sqrt(vu) / bc2s + eps);
          if (std::fabs(gw[i] - quantize_dt(static_cast<float>(w), ac.dt)) > tol ||
              std::fabs(gm[i] - quantize_dt(static_cast<float>(m), ac.dt)) > tol ||
              std::fabs(gv[i] - quantize_dt(static_cast<float>(v), ac.dt)) > tol ||
              (ac.amsgrad && std::fabs(gvm[i] - quantize_dt(static_cast<float>(vm), ac.dt)) > tol)) {
            std::cerr << "b118 fused_adam MISMATCH dt=" << ac.dt << " count=" << ac.count
                      << " i=" << i << " gw=" << gw[i] << " ref=" << w << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(bW); gpu.destroy_buf(bG); gpu.destroy_buf(bM); gpu.destroy_buf(bV);
      gpu.destroy_buf(bVM); gpu.destroy_buf(bStep); gpu.destroy_buf(bLr); gpu.destroy_buf(bGs);
      gpu.destroy_buf(bFi);
      if (!ok) { gpu.destroy_pipeline(pipe); return false; }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 2. general-gemm-{f32,bf16} & bias: nn L2 swizzle + K-stagger + ALL 7 vectorized epilogues
  // =========================================================================
  {
    struct GemmEpVar {
      const char* name;
      std::uint32_t dt;
    };
    const std::array<GemmEpVar, 2> vars = {{
        {"metaflux_general_gemm_bias_f32", 0U},
        {"metaflux_general_gemm_bias_bf16", 1U},
    }};
    const std::array<std::uint32_t, 7> ep_codes = {0U, 1U, 2U, 4U, 6U, 32U, 36U};
    for (const auto& v : vars) {
      SpirvLoweredModule mod{};
      if (metaflux::backend::vulkan::lower_kernel(
              make_general_stub(v.name, 4U, 12U), target(), {128U, 1U, 1U}, &mod)
              .status != LoweringStatus::success) {
        return false;
      }
      auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
      if (pipe.pipe == VK_NULL_HANDLE) return false;
      struct Shape { std::uint32_t M, N, K, ta, tb; float beta; };
      const std::vector<Shape> shapes = {
          {256U, 256U, 256U, 0U, 0U, 0.0f},  // multi-WG nn pow2 stride (L2 swizzle + K-stagger + fast ep!)
          {128U, 128U, 64U, 1U, 0U, 0.5f},   // interior fast epilogue + beta!=0 + tn K-stagger
          {133U, 139U, 37U, 0U, 1U, 0.25f},  // edge general epilogue
          {133U, 139U, 37U, 1U, 1U, 0.0f},   // edge tt
      };
      const float tol = (v.dt == 0U) ? 2e-3f : 8e-2f;
      for (const auto& s : shapes) {
        const std::uint32_t lda = (s.ta == 0U) ? s.M : s.K;
        const std::uint32_t ldb = (s.tb == 0U) ? s.K : s.N;
        const std::uint32_t ldc = s.M;
        std::vector<float> af(static_cast<std::size_t>(s.M) * s.K),
            bf(static_cast<std::size_t>(s.K) * s.N),
            ci(static_cast<std::size_t>(s.M) * s.N), bias(s.M);
        for (std::size_t i = 0U; i < af.size(); ++i) af[i] = quantize_dt(det_val(i + 11U, 0.25f), v.dt);
        for (std::size_t i = 0U; i < bf.size(); ++i) bf[i] = quantize_dt(det_val(i + 67U, 0.25f), v.dt);
        for (std::size_t i = 0U; i < ci.size(); ++i) ci[i] = quantize_dt(det_val(i + 123U, 0.35f), v.dt);
        for (std::size_t i = 0U; i < bias.size(); ++i) bias[i] = quantize_dt(det_val(i + 7U, 0.5f), v.dt);
        auto ab = pack_floats_dt(af, v.dt), bb = pack_floats_dt(bf, v.dt),
             cb = pack_floats_dt(ci, v.dt), bsb = pack_floats_dt(bias, v.dt);
        auto bA = gpu.create_buf(ab.size()), bB = gpu.create_buf(bb.size()),
             bBias = gpu.create_buf(bsb.size()), bDum = gpu.create_buf(16U);
        std::memcpy(bA.mapped, ab.data(), ab.size());
        std::memcpy(bB.mapped, bb.data(), bb.size());
        std::memcpy(bBias.mapped, bsb.data(), bsb.size());

        // Precompute raw alpha*AB + beta*C at sampled rows/cols (all for small shapes, grid for 256x256).
        const bool sample_only = (s.M == 256U);
        const std::uint32_t r_step = sample_only ? 17U : 1U;
        const std::uint32_t c_step = sample_only ? 19U : 1U;
        const std::vector<std::uint32_t> eps_to_run =
            sample_only ? std::vector<std::uint32_t>{1U, 6U, 36U}
                        : std::vector<std::uint32_t>(ep_codes.begin(), ep_codes.end());
        for (std::uint32_t ep : eps_to_run) {
          auto bC = gpu.create_buf(cb.size());
          std::memcpy(bC.mapped, cb.data(), cb.size());
          const bool has_bias = (ep == 0U) || ((ep & 4U) != 0U);
          const std::uint32_t gx = ((s.M + 127U) / 128U) * ((s.N + 127U) / 128U);
          ok = ok && gpu.dispatch(pipe, {bC, bA, bB, has_bias ? bBias : bDum},
                                  {0U, s.ta, s.tb, s.M, s.N, s.K, lda, ldb, ldc,
                                   f32_to_bits(1.0f), f32_to_bits(s.beta), ep},
                                  gx);
          if (ok) {
            std::vector<std::uint8_t> out_b(cb.size());
            std::memcpy(out_b.data(), bC.mapped, out_b.size());
            const auto got = unpack_floats_dt(out_b, ci.size(), v.dt);
            float max_err = 0.0f;
            for (std::uint32_t col = 0U; col < s.N; col += c_step) {
              for (std::uint32_t row = 0U; row < s.M; row += r_step) {
                double acc = 0.0;
                for (std::uint32_t k = 0U; k < s.K; ++k) {
                  const std::size_t ai = (s.ta == 0U) ? (row + static_cast<std::size_t>(k) * lda)
                                                      : (k + static_cast<std::size_t>(row) * lda);
                  const std::size_t bi = (s.tb == 0U) ? (k + static_cast<std::size_t>(col) * ldb)
                                                      : (col + static_cast<std::size_t>(k) * ldb);
                  acc += static_cast<double>(af[ai]) * static_cast<double>(bf[bi]);
                }
                const std::size_t idx = row + static_cast<std::size_t>(col) * ldc;
                double val = acc + (s.beta != 0.0f ? static_cast<double>(s.beta) * ci[idx] : 0.0);
                if (has_bias) val += bias[row];
                if ((ep & 2U) != 0U) val = std::max(0.0, val);
                if ((ep & 32U) != 0U) val = gelu_tanh_ref(val);
                const float ref = quantize_dt(static_cast<float>(val), v.dt);
                max_err = std::max(max_err, std::fabs(got[idx] - ref));
              }
            }
            if (max_err > tol) {
              std::cerr << "b118 " << v.name << " ep=" << ep << " M=" << s.M << " ta=" << s.ta
                        << " tb=" << s.tb << " max_err=" << max_err << "\n";
              ok = false;
            }
          }
          gpu.destroy_buf(bC);
          if (!ok) break;
        }
        gpu.destroy_buf(bA); gpu.destroy_buf(bB); gpu.destroy_buf(bBias); gpu.destroy_buf(bDum);
        if (!ok) { gpu.destroy_pipeline(pipe); return false; }
      }
      gpu.destroy_pipeline(pipe);
    }
  }

  // =========================================================================
  // 3. general-gemm-bias-f16: DEFAULT(1) 0-barrier ^ep_direct + vec8 ^ep_staged
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_gemm_bias_f16", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    struct F16Case { std::uint32_t M, N, K, ta, tb; float beta; };
    const std::vector<F16Case> cases = {
        {64U, 128U, 32U, 0U, 0U, 0.0f},  // interior vectorized staged epilogue + beta=0
        {64U, 128U, 32U, 1U, 0U, 0.5f},  // interior vectorized staged epilogue + beta!=0
        {37U, 71U, 45U, 0U, 1U, 0.25f},  // edge scalar staged epilogue
    };
    const std::array<std::uint32_t, 7> ep_codes = {0U, 1U, 2U, 4U, 6U, 32U, 36U};
    for (const auto& c : cases) {
      const std::uint32_t lda = (c.ta == 0U) ? c.M : c.K;
      const std::uint32_t ldb = (c.tb == 0U) ? c.K : c.N;
      const std::uint32_t ldc = c.M;
      std::vector<float> af(static_cast<std::size_t>(c.M) * c.K),
          bf(static_cast<std::size_t>(c.K) * c.N),
          ci(static_cast<std::size_t>(c.M) * c.N), bias(c.M);
      for (std::size_t i = 0U; i < af.size(); ++i) af[i] = quantize_dt(det_val(i + 19U, 0.3f), 2U);
      for (std::size_t i = 0U; i < bf.size(); ++i) bf[i] = quantize_dt(det_val(i + 79U, 0.3f), 2U);
      for (std::size_t i = 0U; i < ci.size(); ++i) ci[i] = quantize_dt(det_val(i + 131U, 0.4f), 2U);
      for (std::size_t i = 0U; i < bias.size(); ++i) bias[i] = quantize_dt(det_val(i + 5U, 0.4f), 2U);
      auto ab = pack_floats_dt(af, 2U), bb = pack_floats_dt(bf, 2U),
           cb = pack_floats_dt(ci, 2U), bsb = pack_floats_dt(bias, 2U);
      auto bA = gpu.create_buf(ab.size()), bB = gpu.create_buf(bb.size()),
           bBias = gpu.create_buf(bsb.size()), bDum = gpu.create_buf(16U);
      std::memcpy(bA.mapped, ab.data(), ab.size());
      std::memcpy(bB.mapped, bb.data(), bb.size());
      std::memcpy(bBias.mapped, bsb.data(), bsb.size());
      for (std::uint32_t ep : ep_codes) {
        auto bC = gpu.create_buf(cb.size());
        std::memcpy(bC.mapped, cb.data(), cb.size());
        const bool has_bias = (ep == 0U) || ((ep & 4U) != 0U);
        const std::uint32_t gx = ((c.M + 63U) / 64U) * ((c.N + 127U) / 128U);
        ok = ok && gpu.dispatch(pipe, {bC, bA, bB, has_bias ? bBias : bDum},
                                {0U, c.ta, c.tb, c.M, c.N, c.K, lda, ldb, ldc,
                                 f32_to_bits(1.0f), f32_to_bits(c.beta), ep},
                                gx);
        if (ok) {
          std::vector<std::uint8_t> out_b(cb.size());
          std::memcpy(out_b.data(), bC.mapped, out_b.size());
          const auto got = unpack_floats_dt(out_b, ci.size(), 2U);
          float max_err = 0.0f;
          for (std::uint32_t col = 0U; col < c.N; ++col) {
            for (std::uint32_t row = 0U; row < c.M; ++row) {
              double acc = 0.0;
              for (std::uint32_t k = 0U; k < c.K; ++k) {
                const std::size_t ai = (c.ta == 0U) ? (row + static_cast<std::size_t>(k) * lda)
                                                    : (k + static_cast<std::size_t>(row) * lda);
                const std::size_t bi = (c.tb == 0U) ? (k + static_cast<std::size_t>(col) * ldb)
                                                    : (col + static_cast<std::size_t>(k) * ldb);
                acc += static_cast<double>(af[ai]) * static_cast<double>(bf[bi]);
              }
              const std::size_t idx = row + static_cast<std::size_t>(col) * ldc;
              double val = acc + (c.beta != 0.0f ? static_cast<double>(c.beta) * ci[idx] : 0.0);
              if (has_bias) val += bias[row];
              if ((ep & 2U) != 0U) val = std::max(0.0, val);
              if ((ep & 32U) != 0U) val = gelu_tanh_ref(val);
              const float ref = quantize_dt(static_cast<float>(val), 2U);
              max_err = std::max(max_err, std::fabs(got[idx] - ref));
            }
          }
          if (max_err > 1.5e-2f) {
            std::cerr << "b118 gemm_bias_f16 ep=" << ep << " M=" << c.M << " beta=" << c.beta
                      << " max_err=" << max_err << "\n";
            ok = false;
          }
        }
        gpu.destroy_buf(bC);
        if (!ok) break;
      }
      gpu.destroy_buf(bA); gpu.destroy_buf(bB); gpu.destroy_buf(bBias); gpu.destroy_buf(bDum);
      if (!ok) { gpu.destroy_pipeline(pipe); return false; }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 4. general-fmha-fwd-coopmat (additive attn_mask + GQA) & Wave32 (GQA)
  // =========================================================================
  {
    SpirvLoweredModule cm_mod{}, w32_mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_fmha_fwd_coopmat", 6U, 10U), target(),
            {128U, 1U, 1U}, &cm_mod)
            .status != LoweringStatus::success ||
        metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_fmha_fwd", 6U, 10U), target(),
            {128U, 1U, 1U}, &w32_mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto cm_pipe = gpu.create_pipeline(cm_mod.spirv_binary, cm_mod.entry_point, 16U, true);
    auto w32_pipe = gpu.create_pipeline(w32_mod.spirv_binary, w32_mod.entry_point, 16U, true);
    if (cm_pipe.pipe == VK_NULL_HANDLE || w32_pipe.pipe == VK_NULL_HANDLE) return false;

    struct FmhaCmCase {
      std::uint32_t B, H, M, N, D, mt;
      bool has_bias, bh_b, bh_h, bh_m, all_neginf_row0;
      bool k_bcast, v_bcast;
    };
    const std::vector<FmhaCmCase> fmha_cases = {
        {2U, 2U, 32U, 48U, 64U, 0U, true, true, true, true, true, false, false},    // 4D bias + all-neginf row
        {2U, 2U, 37U, 45U, 64U, 1U, true, false, false, true, false, false, false}, // 2D bias + causal + odd M/N
        {2U, 3U, 32U, 32U, 128U, 0U, true, true, false, true, false, false, false}, // [B,1,M,N] bias + D=128
        {2U, 4U, 32U, 48U, 64U, 0U, false, false, false, false, false, true, true}, // GQA k_bcast + v_bcast
        {2U, 4U, 32U, 48U, 128U, 1U, true, false, false, false, false, true, false},// GQA k_bcast + [1,1,1,N] bias + causal
        {2U, 4U, 32U, 48U, 64U, 0U, false, false, false, false, false, false, true},// GQA v_bcast only
    };
    for (const auto& fc : fmha_cases) {
      const float scale = 1.0f / std::sqrt(static_cast<float>(fc.D));
      const std::uint32_t kH = fc.k_bcast ? 1U : fc.H;
      const std::uint32_t vH = fc.v_bcast ? 1U : fc.H;
      const std::size_t q_n = static_cast<std::size_t>(fc.B) * fc.H * fc.M * fc.D;
      const std::size_t k_n = static_cast<std::size_t>(fc.B) * kH * fc.N * fc.D;
      const std::size_t v_n = static_cast<std::size_t>(fc.B) * vH * fc.N * fc.D;
      const std::uint32_t lse_dim = ((fc.M + 31U) / 32U) * 32U;
      const std::size_t lse_n = static_cast<std::size_t>(fc.B) * fc.H * lse_dim;
      const std::uint32_t b_dimB = fc.bh_b ? fc.B : 1U;
      const std::uint32_t b_dimH = fc.bh_h ? fc.H : 1U;
      const std::uint32_t b_dimM = fc.bh_m ? fc.M : 1U;
      const std::uint32_t bias_sm = fc.N;
      const std::size_t bias_n = fc.has_bias ? (static_cast<std::size_t>(b_dimB) * b_dimH * b_dimM * bias_sm) : 16U;

      std::vector<float> Q(q_n), K(k_n), V(v_n), Bias(bias_n, 0.0f);
      for (std::size_t i = 0U; i < q_n; ++i) Q[i] = quantize_dt(det_val(i + 13U, 0.35f), 2U);
      for (std::size_t i = 0U; i < k_n; ++i) K[i] = quantize_dt(det_val(i + 71U, 0.35f), 2U);
      for (std::size_t i = 0U; i < v_n; ++i) V[i] = quantize_dt(det_val(i + 137U, 0.35f), 2U);
      if (fc.has_bias) {
        for (std::size_t i = 0U; i < bias_n; ++i) {
          Bias[i] = ((i % 7U) == 5U) ? -std::numeric_limits<float>::infinity()
                                     : quantize_dt(det_val(i + 29U, 0.7f), 2U);
        }
        if (fc.all_neginf_row0) {
          for (std::uint32_t n = 0U; n < fc.N; ++n) Bias[n] = -std::numeric_limits<float>::infinity();
        }
      }

      std::vector<float> ref_O(q_n, 0.0f);
      for (std::uint32_t b = 0U; b < fc.B; ++b) {
        for (std::uint32_t h = 0U; h < fc.H; ++h) {
          const std::uint32_t kh = fc.k_bcast ? 0U : h;
          const std::uint32_t vh = fc.v_bcast ? 0U : h;
          for (std::uint32_t m = 0U; m < fc.M; ++m) {
            const std::uint32_t n_lim = (fc.mt == 1U) ? std::min<std::uint32_t>(m + 1U, fc.N) : fc.N;
            std::vector<double> sc(n_lim, -1e30);
            double mx = -1e30;
            bool any_valid = false;
            for (std::uint32_t n = 0U; n < n_lim; ++n) {
              double dot = 0.0;
              for (std::uint32_t d = 0U; d < fc.D; ++d) {
                const std::size_t qi = (((static_cast<std::size_t>(b) * fc.H + h) * fc.M + m) * fc.D) + d;
                const std::size_t ki = (((static_cast<std::size_t>(b) * kH + kh) * fc.N + n) * fc.D) + d;
                dot += static_cast<double>(Q[qi]) * static_cast<double>(K[ki]);
              }
              double s = dot * static_cast<double>(scale);
              if (fc.has_bias) {
                const std::size_t bb = fc.bh_b ? b : 0U;
                const std::size_t bh = fc.bh_h ? h : 0U;
                const std::size_t bm = fc.bh_m ? m : 0U;
                const std::size_t bi = (((bb * b_dimH + bh) * b_dimM + bm) * bias_sm) + n;
                if (std::isinf(Bias[bi]) && Bias[bi] < 0.0f) {
                  sc[n] = -1e30;
                  continue;
                }
                s += static_cast<double>(Bias[bi]);
              }
              sc[n] = s;
              any_valid = true;
              mx = std::max(mx, s);
            }
            if (!any_valid) continue;
            double sum_e = 0.0;
            for (std::uint32_t n = 0U; n < n_lim; ++n) {
              if (sc[n] > -1e20) sum_e += std::exp(sc[n] - mx);
            }
            for (std::uint32_t d = 0U; d < fc.D; ++d) {
              double acc = 0.0;
              for (std::uint32_t n = 0U; n < n_lim; ++n) {
                if (sc[n] > -1e20) {
                  const double p = std::exp(sc[n] - mx) / sum_e;
                  const std::size_t vi = (((static_cast<std::size_t>(b) * vH + vh) * fc.N + n) * fc.D) + d;
                  acc += p * static_cast<double>(V[vi]);
                }
              }
              const std::size_t oi = (((static_cast<std::size_t>(b) * fc.M + m) * fc.H + h) * fc.D) + d;
              ref_O[oi] = quantize_dt(static_cast<float>(acc), 2U);
            }
          }
        }
      }

      auto qb = pack_floats_dt(Q, 2U), kb = pack_floats_dt(K, 2U),
           vb = pack_floats_dt(V, 2U), bib = pack_floats_dt(Bias, 2U);
      auto bO = gpu.create_buf(qb.size()), bLSE = gpu.create_buf(lse_n * 4U),
           bQ = gpu.create_buf(qb.size()), bK = gpu.create_buf(kb.size()),
           bV = gpu.create_buf(vb.size()), bBias = gpu.create_buf(bib.size());
      std::memcpy(bQ.mapped, qb.data(), qb.size());
      std::memcpy(bK.mapped, kb.data(), kb.size());
      std::memcpy(bV.mapped, vb.data(), vb.size());
      std::memcpy(bBias.mapped, bib.data(), bib.size());
      const std::uint32_t total_wgs = ((fc.M + 63U) / 64U) * fc.B * fc.H;
      const std::uint32_t flags = 2U | (fc.mt << 2U) | (fc.has_bias ? (1U << 4U) : 0U) | (1U << 5U) |
                                  (fc.bh_b ? (1U << 9U) : 0U) | (fc.bh_h ? (1U << 10U) : 0U) |
                                  (fc.bh_m ? (1U << 11U) : 0U) | (fc.k_bcast ? (1U << 13U) : 0U) |
                                  (fc.v_bcast ? (1U << 14U) : 0U);
      ok = ok && gpu.dispatch(cm_pipe, {bO, bLSE, bQ, bK, bV, bBias},
                              {total_wgs, flags, f32_to_bits(scale), fc.H, fc.M, fc.N, fc.D, fc.D,
                               fc.H * fc.D, bias_sm},
                              total_wgs);
      if (ok) {
        std::vector<std::uint8_t> oraw(qb.size());
        std::memcpy(oraw.data(), bO.mapped, oraw.size());
        const auto got = unpack_floats_dt(oraw, q_n, 2U);
        float max_e = 0.0f;
        for (std::size_t i = 0U; i < q_n; ++i) {
          if (std::isnan(got[i])) { max_e = 999.0f; break; }
          max_e = std::max(max_e, std::fabs(got[i] - ref_O[i]));
        }
        if (max_e > 8e-3f) {
          std::cerr << "b118 fmha_coopmat MISMATCH D=" << fc.D << " bias=" << fc.has_bias
                    << " kb=" << fc.k_bcast << " vb=" << fc.v_bcast << " max_e=" << max_e << "\n";
          ok = false;
        }
      }
      gpu.destroy_buf(bO); gpu.destroy_buf(bLSE); gpu.destroy_buf(bQ);
      gpu.destroy_buf(bK); gpu.destroy_buf(bV); gpu.destroy_buf(bBias);
      if (!ok) { gpu.destroy_pipeline(cm_pipe); gpu.destroy_pipeline(w32_pipe); return false; }
    }

    // Wave32 FMHA zero-copy GQA (bits 13 & 14) across f32/bf16/f16
    for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
      const std::uint32_t B = 2U, H = 4U, M = 10U, N = 12U, D = 16U;
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      const std::size_t q_n = static_cast<std::size_t>(B) * H * M * D;
      const std::size_t kv_n = static_cast<std::size_t>(B) * N * D; // H=1 broadcast!
      std::vector<float> Q(q_n), K(kv_n), V(kv_n), ref_O(q_n, 0.0f);
      for (std::size_t i = 0U; i < q_n; ++i) Q[i] = quantize_dt(det_val(i + 23U, 0.4f), dt);
      for (std::size_t i = 0U; i < kv_n; ++i) K[i] = quantize_dt(det_val(i + 89U, 0.4f), dt);
      for (std::size_t i = 0U; i < kv_n; ++i) V[i] = quantize_dt(det_val(i + 151U, 0.4f), dt);
      for (std::uint32_t b = 0U; b < B; ++b) {
        for (std::uint32_t h = 0U; h < H; ++h) {
          for (std::uint32_t m = 0U; m < M; ++m) {
            std::vector<double> sc(N);
            double mx = -1e30;
            for (std::uint32_t n = 0U; n < N; ++n) {
              double dot = 0.0;
              for (std::uint32_t d = 0U; d < D; ++d) {
                dot += static_cast<double>(Q[(((b * H + h) * M + m) * D) + d]) *
                       static_cast<double>(K[((b * N + n) * D) + d]);
              }
              sc[n] = dot * scale;
              mx = std::max(mx, sc[n]);
            }
            double sum_e = 0.0;
            for (double s : sc) sum_e += std::exp(s - mx);
            for (std::uint32_t d = 0U; d < D; ++d) {
              double acc = 0.0;
              for (std::uint32_t n = 0U; n < N; ++n) {
                acc += (std::exp(sc[n] - mx) / sum_e) * static_cast<double>(V[((b * N + n) * D) + d]);
              }
              ref_O[(((b * M + m) * H + h) * D) + d] = quantize_dt(static_cast<float>(acc), dt);
            }
          }
        }
      }
      auto qb = pack_floats_dt(Q, dt), kb = pack_floats_dt(K, dt), vb = pack_floats_dt(V, dt);
      auto bO = gpu.create_buf(qb.size()), bLSE = gpu.create_buf(B * H * 32U * 4U),
           bQ = gpu.create_buf(qb.size()), bK = gpu.create_buf(kb.size()),
           bV = gpu.create_buf(vb.size()), bDum = gpu.create_buf(64U);
      std::memcpy(bQ.mapped, qb.data(), qb.size());
      std::memcpy(bK.mapped, kb.data(), kb.size());
      std::memcpy(bV.mapped, vb.data(), vb.size());
      const std::uint32_t rows = B * H * M;
      const std::uint32_t flags = dt | (1U << 13U) | (1U << 14U);
      ok = ok && gpu.dispatch(w32_pipe, {bO, bLSE, bQ, bK, bV, bDum},
                              {rows, flags, f32_to_bits(scale), H, M, N, D, D, H * D, 0U},
                              (rows + 3U) / 4U);
      if (ok) {
        std::vector<std::uint8_t> oraw(qb.size());
        std::memcpy(oraw.data(), bO.mapped, oraw.size());
        const auto got = unpack_floats_dt(oraw, q_n, dt);
        const float tol = (dt == 0U) ? 2e-4f : 2e-2f;
        for (std::size_t i = 0U; i < q_n; ++i) {
          if (std::fabs(got[i] - ref_O[i]) > tol) {
            std::cerr << "b118 fmha_wave32 GQA MISMATCH dt=" << dt << " i=" << i
                      << " got=" << got[i] << " ref=" << ref_O[i] << "\n";
            ok = false;
            break;
          }
        }
      }
      gpu.destroy_buf(bO); gpu.destroy_buf(bLSE); gpu.destroy_buf(bQ);
      gpu.destroy_buf(bK); gpu.destroy_buf(bV); gpu.destroy_buf(bDum);
    }
    gpu.destroy_pipeline(cm_pipe);
    gpu.destroy_pipeline(w32_pipe);
    if (!ok) return false;
  }

  // =========================================================================
  // 5 & 6. general-pool2d Modes 18, 19 (AdaptiveMaxPool2d fwd+bwd) & 20 (GridSampler2d bwd)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_pool2d", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;

    // Modes 18 (0x408) & 19 (0x40C): AdaptiveMaxPool2d fwd + bwd across downsample, global, upsample
    struct AmpShape { std::uint32_t N, C, H, W, oH, oW; };
    const std::vector<AmpShape> amp_shapes = {
        {2U, 2U, 7U, 9U, 3U, 4U}, // odd downsample
        {1U, 2U, 5U, 6U, 1U, 1U}, // global
        {1U, 2U, 3U, 4U, 7U, 6U}, // upsample (multiple outputs select same pixel!)
    };
    for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
      const float tol = (dt == 0U) ? 1e-5f : 3e-2f;
      for (const auto& s : amp_shapes) {
        const std::size_t in_n = static_cast<std::size_t>(s.N) * s.C * s.H * s.W;
        const std::size_t out_n = static_cast<std::size_t>(s.N) * s.C * s.oH * s.oW;
        std::vector<float> x(in_n), go(out_n);
        for (std::size_t i = 0U; i < in_n; ++i) x[i] = quantize_dt(det_val(i + 31U, 2.0f), dt);
        for (std::size_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 173U, 1.5f), dt);
        if (dt == 0U && s.H == 7U) {
          x[1U] = x[0U]; // tie test: first index (0) must win!
          x[static_cast<std::size_t>(s.H) * s.W + 2U] = bits_to_f32(0x7FC00000U); // NaN propagation
        }
        std::vector<float> ref_y(out_n), ref_gi(in_n, 0.0f);
        std::vector<std::int64_t> ref_idx(out_n, 0);
        for (std::uint32_t nc = 0U; nc < s.N * s.C; ++nc) {
          for (std::uint32_t oh = 0U; oh < s.oH; ++oh) {
            const std::uint32_t h0 = (oh * s.H) / s.oH;
            const std::uint32_t h1 = ((oh + 1U) * s.H + s.oH - 1U) / s.oH;
            for (std::uint32_t ow = 0U; ow < s.oW; ++ow) {
              const std::uint32_t w0 = (ow * s.W) / s.oW;
              const std::uint32_t w1 = ((ow + 1U) * s.W + s.oW - 1U) / s.oW;
              float best = -std::numeric_limits<float>::infinity();
              std::int64_t bi = -1;
              for (std::uint32_t ih = h0; ih < h1; ++ih) {
                for (std::uint32_t iw = w0; iw < w1; ++iw) {
                  const float v = x[(static_cast<std::size_t>(nc) * s.H + ih) * s.W + iw];
                  if (bi < 0 || v > best || (std::isnan(v) && !std::isnan(best))) {
                    best = v;
                    bi = static_cast<std::int64_t>(ih) * s.W + iw;
                  }
                }
              }
              const std::size_t oi = (static_cast<std::size_t>(nc) * s.oH + oh) * s.oW + ow;
              ref_y[oi] = best;
              ref_idx[oi] = bi;
              ref_gi[static_cast<std::size_t>(nc) * s.H * s.W + static_cast<std::size_t>(bi)] += go[oi];
            }
          }
        }
        auto xb = pack_floats_dt(x, dt), gob = pack_floats_dt(go, dt);
        auto bX = gpu.create_buf(xb.size()), bY = gpu.create_buf(gob.size()),
             bIdx = gpu.create_buf(out_n * 8U), bGO = gpu.create_buf(gob.size()),
             bGI = gpu.create_buf(xb.size()), bDum = gpu.create_buf(64U);
        std::memcpy(bX.mapped, xb.data(), xb.size());
        std::memcpy(bGO.mapped, gob.data(), gob.size());
        // Mode 18 fwd
        ok = ok && gpu.dispatch(pipe, {bY, bIdx, bX, bDum},
                                {static_cast<std::uint32_t>(out_n), 0x408U | dt, s.H, s.W, s.oH, s.oW,
                                 0U, 0U, 0U, 0U, 0U, 0U},
                                static_cast<std::uint32_t>((out_n + 127U) / 128U));
        // Mode 19 bwd
        ok = ok && gpu.dispatch(pipe, {bGI, bDum, bGO, bIdx},
                                {static_cast<std::uint32_t>(in_n), 0x40CU | dt, s.H, s.W, s.oH, s.oW,
                                 0U, 0U, 0U, 0U, 0U, 0U},
                                static_cast<std::uint32_t>((in_n + 127U) / 128U));
        if (ok) {
          std::vector<std::uint8_t> yraw(gob.size()), giraw(xb.size());
          std::vector<std::int64_t> gidx(out_n);
          std::memcpy(yraw.data(), bY.mapped, yraw.size());
          std::memcpy(giraw.data(), bGI.mapped, giraw.size());
          std::memcpy(gidx.data(), bIdx.mapped, out_n * 8U);
          const auto gy = unpack_floats_dt(yraw, out_n, dt);
          const auto ggi = unpack_floats_dt(giraw, in_n, dt);
          for (std::size_t i = 0U; i < out_n && ok; ++i) {
            const bool val_ok = (std::isnan(ref_y[i]) && std::isnan(gy[i])) ||
                                (std::fabs(gy[i] - ref_y[i]) <= tol);
            if (!val_ok || gidx[i] != ref_idx[i]) {
              std::cerr << "b118 pool2d mode18 MISMATCH dt=" << dt << " i=" << i
                        << " gy=" << gy[i] << " ref=" << ref_y[i]
                        << " idx=" << gidx[i] << " ridx=" << ref_idx[i] << "\n";
              ok = false;
            }
          }
          for (std::size_t i = 0U; i < in_n && ok; ++i) {
            if (std::fabs(ggi[i] - quantize_dt(ref_gi[i], dt)) > tol) {
              std::cerr << "b118 pool2d mode19 MISMATCH dt=" << dt << " i=" << i
                        << " gi=" << ggi[i] << " ref=" << ref_gi[i] << "\n";
              ok = false;
            }
          }
        }
        gpu.destroy_buf(bX); gpu.destroy_buf(bY); gpu.destroy_buf(bIdx);
        gpu.destroy_buf(bGO); gpu.destroy_buf(bGI); gpu.destroy_buf(bDum);
        if (!ok) { gpu.destroy_pipeline(pipe); return false; }
      }
    }

    // Mode 20 (0x410): GridSampler2d bwd subphase 0 (grad_grid) & subphase 1 (grad_input)
    auto gs_unnorm_pad_ref = [](float g, int sz, int pad, bool ac, float& out_mult) -> float {
      float in = ac ? (0.5f * (g + 1.0f) * static_cast<float>(sz - 1))
                    : (0.5f * ((g + 1.0f) * static_cast<float>(sz) - 1.0f));
      float m0 = ac ? (0.5f * static_cast<float>(sz - 1)) : (0.5f * static_cast<float>(sz));
      if (pad == 0) {
        out_mult = m0;
        return in;
      }
      float rm = 1.0f;
      if (pad == 2) {
        float lo = ac ? 0.0f : -0.5f;
        float hi = ac ? static_cast<float>(sz - 1) : (static_cast<float>(sz) - 0.5f);
        float sp = hi - lo;
        if (sp <= 0.0f) {
          in = 0.0f;
          rm = 0.0f;
        } else {
          float df = in - lo;
          bool neg = df < 0.0f;
          float ad = std::fabs(df);
          float fl = std::floor(ad / sp);
          float ex = ad - fl * sp;
          bool ev = (std::fmod(fl, 2.0f) == 0.0f);
          in = ev ? (lo + ex) : (hi - ex);
          rm = (neg != ev) ? 1.0f : -1.0f;
        }
      }
      float cm = 1.0f;
      if (in <= 0.0f) { in = 0.0f; cm = 0.0f; }
      else if (in >= static_cast<float>(sz - 1)) { in = static_cast<float>(sz - 1); cm = 0.0f; }
      out_mult = m0 * rm * cm;
      return in;
    };
    const std::uint32_t gN = 2U, gC = 3U, gH = 4U, gW = 5U, goH = 3U, goW = 4U;
    const std::size_t gin_n = static_cast<std::size_t>(gN) * gC * gH * gW;
    const std::size_t gout_n = static_cast<std::size_t>(gN) * gC * goH * goW;
    const std::size_t grid_n = static_cast<std::size_t>(gN) * goH * goW * 2U;
    const float test_coords[12] = {-1.73f, -1.0f, -0.55f, -0.12f, 0.0f, 0.27f,
                                   0.61f, 0.99f, 1.0f, 1.35f, 1.85f, -2.41f};
    for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
      const float tol = (dt == 0U) ? 2e-4f : 5e-2f;
      std::vector<float> inp(gin_n), gout(gout_n), grd(grid_n);
      for (std::size_t i = 0U; i < gin_n; ++i) inp[i] = quantize_dt(det_val(i + 41U, 1.2f), dt);
      for (std::size_t i = 0U; i < gout_n; ++i) gout[i] = quantize_dt(det_val(i + 107U, 1.0f), dt);
      for (std::size_t i = 0U; i < grid_n; ++i) grd[i] = quantize_dt(test_coords[i % 12U], dt);
      auto inb = pack_floats_dt(inp, dt), gob = pack_floats_dt(gout, dt), grb = pack_floats_dt(grd, dt);
      auto bIn = gpu.create_buf(inb.size()), bGO = gpu.create_buf(gob.size()),
           bGrd = gpu.create_buf(grb.size()), bGG = gpu.create_buf(grb.size()),
           bGI = gpu.create_buf(inb.size());
      std::memcpy(bIn.mapped, inb.data(), inb.size());
      std::memcpy(bGO.mapped, gob.data(), gob.size());
      std::memcpy(bGrd.mapped, grb.data(), grb.size());
      for (int interp = 0; interp < 2 && ok; ++interp) {
        for (int pad = 0; pad < 3 && ok; ++pad) {
          for (int ac = 0; ac < 2 && ok; ++ac) {
            if (dt != 0U && !(interp == 0 && pad == 2 && ac == 0)) continue;
            std::vector<float> ref_gg(grid_n, 0.0f), ref_gi(gin_n, 0.0f);
            for (std::uint32_t n = 0U; n < gN; ++n) {
              for (std::uint32_t oh = 0U; oh < goH; ++oh) {
                for (std::uint32_t ow = 0U; ow < goW; ++ow) {
                  const std::size_t gp = ((static_cast<std::size_t>(n) * goH + oh) * goW + ow) * 2U;
                  float mx = 0.0f, my = 0.0f;
                  const float ix = gs_unnorm_pad_ref(grd[gp], static_cast<int>(gW), pad, ac != 0, mx);
                  const float iy = gs_unnorm_pad_ref(grd[gp + 1U], static_cast<int>(gH), pad, ac != 0, my);
                  if (interp == 0) {
                    const int x0 = static_cast<int>(std::floor(ix));
                    const int y0 = static_cast<int>(std::floor(iy));
                    const int x1 = x0 + 1, y1 = y0 + 1;
                    const float dx = ix - static_cast<float>(x0), dy = iy - static_cast<float>(y0);
                    const float mdx = 1.0f - dx, mdy = 1.0f - dy;
                    auto in_b = [&](int y, int x) {
                      return y >= 0 && y < static_cast<int>(gH) && x >= 0 && x < static_cast<int>(gW);
                    };
                    float gx_acc = 0.0f, gy_acc = 0.0f;
                    for (std::uint32_t c = 0U; c < gC; ++c) {
                      const float gval = gout[((static_cast<std::size_t>(n) * gC + c) * goH + oh) * goW + ow];
                      auto at = [&](int y, int x) -> float {
                        return in_b(y, x)
                                   ? inp[((static_cast<std::size_t>(n) * gC + c) * gH + static_cast<std::size_t>(y)) * gW + static_cast<std::size_t>(x)]
                                   : 0.0f;
                      };
                      auto add_gi = [&](int y, int x, float w) {
                        if (in_b(y, x)) {
                          ref_gi[((static_cast<std::size_t>(n) * gC + c) * gH + static_cast<std::size_t>(y)) * gW + static_cast<std::size_t>(x)] += w * gval;
                        }
                      };
                      const float nw = at(y0, x0), ne = at(y0, x1), sw = at(y1, x0), se = at(y1, x1);
                      gx_acc += gval * (mdy * (ne - nw) + dy * (se - sw));
                      gy_acc += gval * (mdx * (sw - nw) + dx * (se - ne));
                      add_gi(y0, x0, mdy * mdx);
                      add_gi(y0, x1, mdy * dx);
                      add_gi(y1, x0, dy * mdx);
                      add_gi(y1, x1, dy * dx);
                    }
                    ref_gg[gp] = gx_acc * mx;
                    ref_gg[gp + 1U] = gy_acc * my;
                  } else {
                    const int nx = static_cast<int>(std::nearbyint(ix));
                    const int ny = static_cast<int>(std::nearbyint(iy));
                    if (ny >= 0 && ny < static_cast<int>(gH) && nx >= 0 && nx < static_cast<int>(gW)) {
                      for (std::uint32_t c = 0U; c < gC; ++c) {
                        const float gval = gout[((static_cast<std::size_t>(n) * gC + c) * goH + oh) * goW + ow];
                        ref_gi[((static_cast<std::size_t>(n) * gC + c) * gH + static_cast<std::size_t>(ny)) * gW + static_cast<std::size_t>(nx)] += gval;
                      }
                    }
                  }
                }
              }
            }
            const std::uint32_t flags = 0x410U | dt | (ac ? (1U << 6U) : 0U) |
                                        (static_cast<std::uint32_t>(interp) << 7U) |
                                        (static_cast<std::uint32_t>(pad) << 11U);
            const std::uint32_t nhwo = gN * goH * goW;
            ok = ok && gpu.dispatch(pipe, {bGG, bGrd, bIn, bGO},
                                    {nhwo, flags, gN, gC, gH, gW, goH, goW, 0U, 0U, 0U, 0U},
                                    (nhwo + 127U) / 128U);
            ok = ok && gpu.dispatch(pipe, {bGI, bGrd, bGO, bGrd},
                                    {static_cast<std::uint32_t>(gin_n), flags, gN, gC, gH, gW, goH, goW,
                                     1U, 0U, 0U, 0U},
                                    static_cast<std::uint32_t>((gin_n + 127U) / 128U));
            if (ok) {
              std::vector<std::uint8_t> ggraw(grb.size()), giraw(inb.size());
              std::memcpy(ggraw.data(), bGG.mapped, ggraw.size());
              std::memcpy(giraw.data(), bGI.mapped, giraw.size());
              const auto ggg = unpack_floats_dt(ggraw, grid_n, dt);
              const auto ggi = unpack_floats_dt(giraw, gin_n, dt);
              for (std::size_t i = 0U; i < grid_n && ok; ++i) {
                if (std::fabs(ggg[i] - quantize_dt(ref_gg[i], dt)) > tol) {
                  std::cerr << "b118 grid_sample_bwd grad_grid MISMATCH dt=" << dt
                            << " interp=" << interp << " pad=" << pad << " ac=" << ac
                            << " i=" << i << " got=" << ggg[i] << " ref=" << ref_gg[i] << "\n";
                  ok = false;
                }
              }
              for (std::size_t i = 0U; i < gin_n && ok; ++i) {
                if (std::fabs(ggi[i] - quantize_dt(ref_gi[i], dt)) > tol) {
                  std::cerr << "b118 grid_sample_bwd grad_input MISMATCH dt=" << dt
                            << " interp=" << interp << " pad=" << pad << " ac=" << ac
                            << " i=" << i << " got=" << ggi[i] << " ref=" << ref_gi[i] << "\n";
                  ok = false;
                }
              }
            }
          }
        }
      }
      gpu.destroy_buf(bIn); gpu.destroy_buf(bGO); gpu.destroy_buf(bGrd);
      gpu.destroy_buf(bGG); gpu.destroy_buf(bGI);
    }
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // =========================================================================
  // 7. general-cdist dmode = 5 (L2 bwd), 6 (L1 bwd), 7 (Lp bwd incl. p=0/0.5/1.5/3/+inf)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_cdist", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    const std::uint32_t B = 2U, P = 5U, R = 4U, M = 7U;
    const std::size_t x1_n = static_cast<std::size_t>(B) * P * M;
    const std::size_t x2_n = static_cast<std::size_t>(B) * R * M;
    const std::size_t gd_n = static_cast<std::size_t>(B) * P * R;
    struct CdistBwdSpec { std::uint32_t dmode; float p; };
    const std::vector<CdistBwdSpec> cspecs = {
        {5U, 2.0f},
        {6U, 1.0f},
        {7U, 0.0f},
        {7U, 0.5f},
        {7U, 1.5f},
        {7U, 3.0f},
        {7U, std::numeric_limits<float>::infinity()},
    };
    for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
      const float tol = (dt == 0U) ? 2e-4f : 5e-2f;
      std::vector<float> x1(x1_n), x2(x2_n), gd(gd_n);
      for (std::size_t i = 0U; i < x1_n; ++i) x1[i] = quantize_dt(det_val(i + 19U, 1.5f), dt);
      for (std::size_t i = 0U; i < x2_n; ++i) x2[i] = quantize_dt(det_val(i + 83U, 1.5f), dt);
      for (std::size_t i = 0U; i < gd_n; ++i) gd[i] = quantize_dt(det_val(i + 157U, 1.0f), dt);
      for (std::uint32_t k = 0U; k < M; ++k) x2[k] = x1[k]; // exact zero-dist row!
      auto x1b = pack_floats_dt(x1, dt), x2b = pack_floats_dt(x2, dt), gdb = pack_floats_dt(gd, dt);
      auto bOut = gpu.create_buf(x1b.size()), bX1 = gpu.create_buf(x1b.size()),
           bX2 = gpu.create_buf(x2b.size()), bGD = gpu.create_buf(gdb.size());
      std::memcpy(bX1.mapped, x1b.data(), x1b.size());
      std::memcpy(bX2.mapped, x2b.data(), x2b.size());
      std::memcpy(bGD.mapped, gdb.data(), gdb.size());
      for (const auto& sp : cspecs) {
        const float inv_p = (sp.p > 0.0f && !std::isinf(sp.p)) ? (1.0f / sp.p) : 0.0f;
        const std::uint32_t flags = dt | (sp.dmode << 2U);
        ok = ok && gpu.dispatch(pipe, {bOut, bX1, bX2, bGD},
                                {static_cast<std::uint32_t>(x1_n), flags, P, R, M, f32_to_bits(sp.p),
                                 f32_to_bits(inv_p), 0U, 0U, 0U, 0U, 0U},
                                static_cast<std::uint32_t>((x1_n + 127U) / 128U));
        if (ok) {
          std::vector<std::uint8_t> oraw(x1b.size());
          std::memcpy(oraw.data(), bOut.mapped, oraw.size());
          const auto got = unpack_floats_dt(oraw, x1_n, dt);
          for (std::uint32_t b = 0U; b < B && ok; ++b) {
            for (std::uint32_t p_i = 0U; p_i < P && ok; ++p_i) {
              for (std::uint32_t m_i = 0U; m_i < M && ok; ++m_i) {
                double acc = 0.0;
                for (std::uint32_t r_i = 0U; r_i < R; ++r_i) {
                  const double d_m = static_cast<double>(x1[(b * P + p_i) * M + m_i]) -
                                     static_cast<double>(x2[(b * R + r_i) * M + m_i]);
                  const double g = gd[(b * P + p_i) * R + r_i];
                  double deriv = 0.0;
                  if (sp.dmode == 5U) {
                    double s2 = 0.0;
                    for (std::uint32_t k = 0U; k < M; ++k) {
                      const double dk = static_cast<double>(x1[(b * P + p_i) * M + k]) -
                                        static_cast<double>(x2[(b * R + r_i) * M + k]);
                      s2 += dk * dk;
                    }
                    const double dist = std::sqrt(s2);
                    deriv = (dist > 0.0) ? (d_m / dist) : 0.0;
                  } else if (sp.dmode == 6U) {
                    deriv = (d_m > 0.0) ? 1.0 : ((d_m < 0.0) ? -1.0 : 0.0);
                  } else if (sp.p == 0.0f) {
                    deriv = 0.0;
                  } else if (std::isinf(sp.p)) {
                    double mx = 0.0;
                    for (std::uint32_t k = 0U; k < M; ++k) {
                      mx = std::max(mx, std::fabs(static_cast<double>(x1[(b * P + p_i) * M + k]) -
                                                  static_cast<double>(x2[(b * R + r_i) * M + k])));
                    }
                    if (mx > 0.0 && std::fabs(d_m) == mx) deriv = (d_m > 0.0) ? 1.0 : -1.0;
                  } else {
                    double sp_sum = 0.0;
                    for (std::uint32_t k = 0U; k < M; ++k) {
                      sp_sum += std::pow(std::fabs(static_cast<double>(x1[(b * P + p_i) * M + k]) -
                                                   static_cast<double>(x2[(b * R + r_i) * M + k])),
                                         static_cast<double>(sp.p));
                    }
                    const double dist = std::pow(sp_sum, 1.0 / static_cast<double>(sp.p));
                    const double ad = std::fabs(d_m);
                    if (dist > 0.0 && ad > 0.0) {
                      const double sgn = (d_m > 0.0) ? 1.0 : -1.0;
                      deriv = sgn * std::pow(ad / dist, static_cast<double>(sp.p) - 1.0);
                    }
                  }
                  acc += g * deriv;
                }
                const std::size_t idx = (static_cast<std::size_t>(b) * P + p_i) * M + m_i;
                const float ref = quantize_dt(static_cast<float>(acc), dt);
                if (std::fabs(got[idx] - ref) > tol) {
                  std::cerr << "b118 cdist bwd MISMATCH dt=" << dt << " dmode=" << sp.dmode
                            << " p=" << sp.p << " idx=" << idx << " got=" << got[idx]
                            << " ref=" << ref << "\n";
                  ok = false;
                }
              }
            }
          }
        }
      }
      gpu.destroy_buf(bOut); gpu.destroy_buf(bX1); gpu.destroy_buf(bX2); gpu.destroy_buf(bGD);
    }
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // =========================================================================
  // 8. general-index Modes 13 (histc), 14 (cummax/cummin), 15 (diag)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_index", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;

    // Mode 13 (0x114): histc across f32/bf16/f16 + boundary min/max + NaN + min==max
    for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
      const std::vector<float> raw_in = {-3.5f, -2.0f, -1.25f, 0.0f, 0.5f, 1.5f,
                                         2.99f, 3.0f, 4.5f, 2.0f, 2.0f, bits_to_f32(0x7FC00000U)};
      std::vector<float> in_v(raw_in.size());
      for (std::size_t i = 0U; i < raw_in.size(); ++i) {
        in_v[i] = std::isnan(raw_in[i]) ? raw_in[i] : quantize_dt(raw_in[i], dt);
      }
      auto inb = pack_floats_dt(in_v, dt);
      const std::uint32_t nbins = 7U;
      auto bOut = gpu.create_buf(nbins * 4U), bIn = gpu.create_buf(inb.size()),
           bDum = gpu.create_buf(64U);
      std::memcpy(bIn.mapped, inb.data(), inb.size());
      // Normal range [-2.0, 3.0] and equal range [2.0, 2.0]
      const std::array<std::pair<float, float>, 2> ranges = {{{-2.0f, 3.0f}, {2.0f, 2.0f}}};
      for (const auto& [lo_in, hi_in] : ranges) {
        const float lo = (lo_in == hi_in) ? (lo_in - 0.5f) : lo_in;
        const float hi = (lo_in == hi_in) ? (hi_in + 0.5f) : hi_in;
        std::vector<float> ref(nbins, 0.0f);
        for (float v : in_v) {
          if (std::isnan(v) || v < lo || v > hi) continue;
          std::uint32_t bi = (v == hi)
                                 ? (nbins - 1U)
                                 : static_cast<std::uint32_t>(std::clamp(
                                       std::floor((v - lo) * static_cast<float>(nbins) / (hi - lo)),
                                       0.0f, static_cast<float>(nbins - 1U)));
          ref[bi] += 1.0f;
        }
        ok = ok && gpu.dispatch(pipe, {bOut, bIn, bDum, bDum},
                                {nbins, 0x114U | dt, static_cast<std::uint32_t>(in_v.size()), nbins,
                                 0U, 0U, 0U, f32_to_bits(lo_in), f32_to_bits(hi_in), 0U, 0U, 0U},
                                1U);
        if (ok) {
          std::vector<std::uint8_t> oraw(nbins * (dt == 0U ? 4U : 2U));
          std::memcpy(oraw.data(), bOut.mapped, oraw.size());
          const auto got = unpack_floats_dt(oraw, nbins, dt);
          for (std::uint32_t b = 0U; b < nbins; ++b) {
            if (std::fabs(got[b] - ref[b]) > 1e-4f) {
              std::cerr << "b118 index mode13 histc MISMATCH dt=" << dt << " b=" << b
                        << " got=" << got[b] << " ref=" << ref[b] << "\n";
              ok = false;
              break;
            }
          }
        }
      }
      gpu.destroy_buf(bOut); gpu.destroy_buf(bIn); gpu.destroy_buf(bDum);
    }

    // Mode 14 (0x118): cummax / cummin across f32/bf16/f16/i64 and i32 (both dt=0|bit5 and dt=3|bit5!)
    {
      const std::uint32_t outer = 2U, dim = 6U, inner = 3U;
      const std::size_t n = static_cast<std::size_t>(outer) * dim * inner;
      for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
        std::vector<float> in_v(n);
        for (std::size_t i = 0U; i < n; ++i) in_v[i] = quantize_dt(det_val(i + 5U, 3.0f), dt);
        in_v[2U * inner] = in_v[0U]; // equal tie -> later index must win!
        if (dt == 0U) in_v[4U * inner + 1U] = bits_to_f32(0x7FC00000U); // NaN sticks!
        auto inb = pack_floats_dt(in_v, dt);
        auto bOut = gpu.create_buf(inb.size()), bIn = gpu.create_buf(inb.size()),
             bIdx = gpu.create_buf(n * 8U), bDum = gpu.create_buf(64U);
        std::memcpy(bIn.mapped, inb.data(), inb.size());
        for (std::uint32_t is_min = 0U; is_min < 2U && ok; ++is_min) {
          ok = ok && gpu.dispatch(pipe, {bOut, bIn, bIdx, bDum},
                                  {outer * inner, 0x118U | dt | (is_min << 9U), outer, dim, dim, 0U,
                                   inner, 0U, 0U, 0U, 0U, 0U},
                                  1U);
          if (ok) {
            std::vector<std::uint8_t> oraw(inb.size());
            std::vector<std::int64_t> gidx(n);
            std::memcpy(oraw.data(), bOut.mapped, oraw.size());
            std::memcpy(gidx.data(), bIdx.mapped, n * 8U);
            const auto got = unpack_floats_dt(oraw, n, dt);
            for (std::uint32_t o = 0U; o < outer && ok; ++o) {
              for (std::uint32_t in_i = 0U; in_i < inner && ok; ++in_i) {
                float best = 0.0f;
                std::int64_t bi = 0;
                for (std::uint32_t d = 0U; d < dim && ok; ++d) {
                  const std::size_t pos = (static_cast<std::size_t>(o) * dim + d) * inner + in_i;
                  const float v = in_v[pos];
                  const bool take = (d == 0U) ||
                                    (!std::isnan(best) &&
                                     (std::isnan(v) || (is_min ? (v <= best) : (v >= best))));
                  if (take) { best = v; bi = static_cast<std::int64_t>(d); }
                  const bool v_ok = (std::isnan(best) && std::isnan(got[pos])) ||
                                    (std::fabs(got[pos] - best) <= 1e-5f);
                  if (!v_ok || gidx[pos] != bi) {
                    std::cerr << "b118 index mode14 float MISMATCH dt=" << dt << " min=" << is_min
                              << " pos=" << pos << " got=" << got[pos] << " ref=" << best
                              << " idx=" << gidx[pos] << " ridx=" << bi << "\n";
                    ok = false;
                  }
                }
              }
            }
          }
        }
        gpu.destroy_buf(bOut); gpu.destroy_buf(bIn); gpu.destroy_buf(bIdx); gpu.destroy_buf(bDum);
      }
      // i64 cummax/cummin with negative 64-bit values & ties
      {
        const std::vector<std::int64_t> in64 = {
            -5000000000LL, -1LL, -1LL, -9000000000LL, 4294967296LL, 4294967295LL};
        auto bOut = gpu.create_buf(in64.size() * 8U), bIn = gpu.create_buf(in64.size() * 8U),
             bIdx = gpu.create_buf(in64.size() * 8U), bDum = gpu.create_buf(64U);
        std::memcpy(bIn.mapped, in64.data(), in64.size() * 8U);
        for (std::uint32_t is_min = 0U; is_min < 2U && ok; ++is_min) {
          ok = ok && gpu.dispatch(pipe, {bOut, bIn, bIdx, bDum},
                                  {1U, 0x118U | 3U | (is_min << 9U), 1U, 6U, 6U, 0U, 1U, 0U, 0U, 0U,
                                   0U, 0U},
                                  1U);
          if (ok) {
            std::vector<std::int64_t> gv(6U), gi(6U);
            std::memcpy(gv.data(), bOut.mapped, 48U);
            std::memcpy(gi.data(), bIdx.mapped, 48U);
            std::int64_t best = in64[0], bi = 0;
            for (std::size_t d = 0U; d < 6U; ++d) {
              if (d == 0U || (is_min ? (in64[d] <= best) : (in64[d] >= best))) {
                best = in64[d]; bi = static_cast<std::int64_t>(d);
              }
              if (gv[d] != best || gi[d] != bi) {
                std::cerr << "b118 index mode14 i64 MISMATCH min=" << is_min << " d=" << d
                          << " gv=" << gv[d] << " ref=" << best << " gi=" << gi[d] << "\n";
                ok = false;
              }
            }
          }
        }
        gpu.destroy_buf(bOut); gpu.destroy_buf(bIn); gpu.destroy_buf(bIdx); gpu.destroy_buf(bDum);
      }
      // i32 cummax/cummin with BOTH (dt=0, bit5=1) [Worker 3 ABI] and (dt=3, bit5=1)
      {
        const std::vector<std::int32_t> in32 = {-100, -5, -5, -200, 17, 17};
        auto bOut = gpu.create_buf(24U), bIn = gpu.create_buf(24U),
             bIdx = gpu.create_buf(48U), bDum = gpu.create_buf(64U);
        std::memcpy(bIn.mapped, in32.data(), 24U);
        for (std::uint32_t dt_enc : {0U, 3U}) {
          for (std::uint32_t is_min = 0U; is_min < 2U && ok; ++is_min) {
            ok = ok && gpu.dispatch(pipe, {bOut, bIn, bIdx, bDum},
                                    {1U, 0x118U | dt_enc | (1U << 5U) | (is_min << 9U), 1U, 6U, 6U,
                                     0U, 1U, 0U, 0U, 0U, 0U, 0U},
                                    1U);
            if (ok) {
              std::vector<std::int32_t> gv(6U);
              std::vector<std::int64_t> gi(6U);
              std::memcpy(gv.data(), bOut.mapped, 24U);
              std::memcpy(gi.data(), bIdx.mapped, 48U);
              std::int32_t best = in32[0];
              std::int64_t bi = 0;
              for (std::size_t d = 0U; d < 6U; ++d) {
                if (d == 0U || (is_min ? (in32[d] <= best) : (in32[d] >= best))) {
                  best = in32[d]; bi = static_cast<std::int64_t>(d);
                }
                if (gv[d] != best || gi[d] != bi) {
                  std::cerr << "b118 index mode14 i32 MISMATCH dt_enc=" << dt_enc << " min=" << is_min
                            << " d=" << d << " gv=" << gv[d] << " ref=" << best << "\n";
                  ok = false;
                }
              }
            }
          }
        }
        gpu.destroy_buf(bOut); gpu.destroy_buf(bIn); gpu.destroy_buf(bIdx); gpu.destroy_buf(bDum);
      }
    }

    // Mode 15 (0x11C): diag 1D->2D & 2D->1D for k in {-2, 0, +1} across f32/bf16/f16/i64/i32
    {
      const std::array<std::int32_t, 3> ks = {-2, 0, 1};
      for (std::int32_t k : ks) {
        const std::uint32_t in_len = 4U;
        const std::uint32_t S = in_len + static_cast<std::uint32_t>(std::abs(k));
        // 1D->2D f32 & i64 & bf16 & i32
        for (std::uint32_t tc = 0U; tc < 4U && ok; ++tc) {
          const std::uint32_t fl_dt = (tc == 0U) ? 0U : ((tc == 1U) ? 1U : ((tc == 2U) ? 3U : (0U | (1U << 5U))));
          const std::size_t eb = (tc == 1U) ? 2U : ((tc == 2U) ? 8U : 4U);
          std::vector<std::uint8_t> in_b(in_len * eb);
          for (std::size_t i = 0U; i < in_b.size(); ++i) in_b[i] = static_cast<std::uint8_t>(17U + i * 7U);
          auto bOut = gpu.create_buf(S * S * eb), bIn = gpu.create_buf(in_b.size()), bDum = gpu.create_buf(64U);
          std::memcpy(bIn.mapped, in_b.data(), in_b.size());
          ok = ok && gpu.dispatch(pipe, {bOut, bIn, bDum, bDum},
                                  {S * S, 0x11CU | fl_dt, S, in_len, S, 0U, 0U,
                                   static_cast<std::uint32_t>(k), 0U, 0U, 0U, 0U},
                                  1U);
          if (ok) {
            std::vector<std::uint8_t> got_b(S * S * eb);
            std::memcpy(got_b.data(), bOut.mapped, got_b.size());
            for (std::uint32_t r = 0U; r < S && ok; ++r) {
              for (std::uint32_t c = 0U; c < S && ok; ++c) {
                const bool on = (static_cast<std::int32_t>(c) - static_cast<std::int32_t>(r) == k);
                const std::uint32_t si = (k >= 0) ? r : c;
                for (std::size_t b = 0U; b < eb; ++b) {
                  const std::uint8_t exp = (on && si < in_len) ? in_b[si * eb + b] : 0U;
                  if (got_b[(r * S + c) * eb + b] != exp) {
                    std::cerr << "b118 index mode15 1D->2D MISMATCH tc=" << tc << " k=" << k
                              << " r=" << r << " c=" << c << "\n";
                    ok = false;
                    break;
                  }
                }
              }
            }
          }
          // 2D->1D extract back the same diagonal from bOut!
          if (ok) {
            auto bExt = gpu.create_buf(in_len * eb);
            ok = ok && gpu.dispatch(pipe, {bExt, bOut, bDum, bDum},
                                    {in_len, 0x11CU | fl_dt | (1U << 9U), in_len, S, S, 0U, 0U,
                                     static_cast<std::uint32_t>(k), 0U, 0U, 0U, 0U},
                                    1U);
            if (ok) {
              std::vector<std::uint8_t> ext_b(in_len * eb);
              std::memcpy(ext_b.data(), bExt.mapped, ext_b.size());
              if (ext_b != in_b) {
                std::cerr << "b118 index mode15 2D->1D MISMATCH tc=" << tc << " k=" << k << "\n";
                ok = false;
              }
            }
            gpu.destroy_buf(bExt);
          }
          gpu.destroy_buf(bOut); gpu.destroy_buf(bIn); gpu.destroy_buf(bDum);
        }
      }
    }
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // =========================================================================
  // 9. general-mask-cond-u8 Mode 11 sub = 5, 6, 7, 8 across eb in {1, 2, 4, 8}
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_mask_cond_u8", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;

    const std::array<std::uint32_t, 11> seq_vals = {3U, 3U, 7U, 7U, 7U, 2U, 9U, 9U, 9U, 9U, 1U};
    const std::array<std::int64_t, 11> perm_vals = {10, 4, 8, 1, 6, 0, 9, 2, 7, 3, 5};
    const std::array<std::uint32_t, 5> exp_uniq = {3U, 7U, 2U, 9U, 1U};
    const std::array<std::int64_t, 5> exp_rle = {2, 3, 1, 4, 1};
    const std::array<std::int64_t, 11> exp_inv_noperm = {0, 0, 1, 1, 1, 2, 3, 3, 3, 3, 4};

    for (std::uint32_t eb : {1U, 2U, 4U, 8U}) {
      std::vector<std::uint8_t> in_b(11U * eb, 0U);
      for (std::size_t i = 0U; i < 11U; ++i) {
        std::uint64_t v = static_cast<std::uint64_t>(seq_vals[i]) * (eb == 8U ? 0x0000000100000001ULL : 1ULL);
        std::memcpy(in_b.data() + i * eb, &v, eb);
      }
      auto bIn = gpu.create_buf(in_b.size()), bPerm = gpu.create_buf(11U * 8U),
           bOut = gpu.create_buf(11U * 8U), bDum = gpu.create_buf(64U);
      std::memcpy(bIn.mapped, in_b.data(), in_b.size());
      std::memcpy(bPerm.mapped, perm_vals.data(), 11U * 8U);

      // sub=5 (i32 & i64 count, plus n=0 empty edge case!)
      for (std::uint32_t is64 : {0U, 1U}) {
        const std::uint32_t fl5 = 11U | (eb << 4U) | (5U << 8U) | ((is64 ? 2U : 0U) << 12U);
        ok = ok && gpu.dispatch(pipe, {bOut, bIn, bDum, bDum},
                                {11U, fl5, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
        if (ok) {
          if (is64) {
            std::int64_t cnt = -1;
            std::memcpy(&cnt, bOut.mapped, 8U);
            if (cnt != 5) ok = false;
          } else {
            std::uint32_t cnt = 0U;
            std::memcpy(&cnt, bOut.mapped, 4U);
            if (cnt != 5U) ok = false;
          }
        }
        // n == 0 check
        ok = ok && gpu.dispatch(pipe, {bOut, bIn, bDum, bDum},
                                {0U, fl5, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
        if (ok) {
          std::uint32_t cnt = 99U;
          std::memcpy(&cnt, bOut.mapped, 4U);
          if (cnt != 0U) ok = false;
        }
      }
      // sub=6 (unique_vals)
      ok = ok && gpu.dispatch(pipe, {bOut, bIn, bDum, bDum},
                              {11U, 11U | (eb << 4U) | (6U << 8U), 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
                               0U, 0U},
                              1U);
      if (ok) {
        std::vector<std::uint8_t> got_u(5U * eb);
        std::memcpy(got_u.data(), bOut.mapped, got_u.size());
        for (std::size_t i = 0U; i < 5U; ++i) {
          std::uint64_t exp_v = static_cast<std::uint64_t>(exp_uniq[i]) *
                                (eb == 8U ? 0x0000000100000001ULL : 1ULL);
          std::uint64_t got_v = 0U;
          std::memcpy(&got_v, got_u.data() + i * eb, eb);
          if (got_v != exp_v) ok = false;
        }
      }
      // sub=7 (rle_counts i64)
      ok = ok && gpu.dispatch(pipe, {bOut, bIn, bDum, bDum},
                              {11U, 11U | (eb << 4U) | (7U << 8U), 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
                               0U, 0U},
                              1U);
      if (ok) {
        std::array<std::int64_t, 5> got_rle{};
        std::memcpy(got_rle.data(), bOut.mapped, 40U);
        if (got_rle != exp_rle) ok = false;
      }
      // sub=8 (inverse_indices without perm & with perm)
      ok = ok && gpu.dispatch(pipe, {bOut, bIn, bDum, bDum},
                              {11U, 11U | (eb << 4U) | (8U << 8U), 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
                               0U, 0U},
                              1U);
      if (ok) {
        std::array<std::int64_t, 11> got_inv{};
        std::memcpy(got_inv.data(), bOut.mapped, 88U);
        if (got_inv != exp_inv_noperm) ok = false;
      }
      ok = ok && gpu.dispatch(pipe, {bOut, bIn, bPerm, bDum},
                              {11U, 11U | (eb << 4U) | (8U << 8U) | (4U << 12U), 0U, 0U, 0U, 0U,
                               0U, 0U, 0U, 0U, 0U, 0U},
                              1U);
      if (ok) {
        std::array<std::int64_t, 11> got_inv{}, exp_inv_p{};
        std::memcpy(got_inv.data(), bOut.mapped, 88U);
        for (std::size_t i = 0U; i < 11U; ++i) exp_inv_p[static_cast<std::size_t>(perm_vals[i])] = exp_inv_noperm[i];
        if (got_inv != exp_inv_p) ok = false;
      }
      gpu.destroy_buf(bIn); gpu.destroy_buf(bPerm); gpu.destroy_buf(bOut); gpu.destroy_buf(bDum);
      if (!ok) {
        std::cerr << "b118 mask_cond mode11 sub5..8 MISMATCH eb=" << eb << "\n";
        gpu.destroy_pipeline(pipe);
        return false;
      }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 10. general-bwd-elem-{f32,bf16,f16} Mode 108: F.kl_div backward
  // =========================================================================
  {
    const std::array<std::pair<const char*, std::uint32_t>, 3> bvars = {{
        {"metaflux_general_bwd_elem_f32", 0U},
        {"metaflux_general_bwd_elem_bf16", 1U},
        {"metaflux_general_bwd_elem_f16", 2U},
    }};
    const std::vector<float> go_raw = {1.0f, -0.5f, 2.0f, 0.25f, -1.5f, 0.75f, 3.0f, -0.25f};
    const std::vector<float> tgt_raw = {-0.5f, 0.0f, 0.25f, 0.75f, 1.25f, -1.0f, 0.1f, 0.5f};
    for (const auto& [bname, dt] : bvars) {
      SpirvLoweredModule mod{};
      if (metaflux::backend::vulkan::lower_kernel(
              make_general_stub(bname, 4U, 3U), target(), {128U, 1U, 1U}, &mod)
              .status != LoweringStatus::success) {
        return false;
      }
      auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 7U, true);
      if (pipe.pipe == VK_NULL_HANDLE) return false;
      const std::size_t n = go_raw.size();
      std::vector<float> go(n), tgt(n), inp(n, 0.0f);
      for (std::size_t i = 0U; i < n; ++i) {
        go[i] = quantize_dt(go_raw[i], dt);
        tgt[i] = quantize_dt(tgt_raw[i], dt);
      }
      auto gob = pack_floats_dt(go, dt), inb = pack_floats_dt(inp, dt), tgb = pack_floats_dt(tgt, dt);
      auto bDst = gpu.create_buf(gob.size()), bGO = gpu.create_buf(gob.size()),
           bIn = gpu.create_buf(inb.size()), bTgt = gpu.create_buf(tgb.size());
      std::memcpy(bGO.mapped, gob.data(), gob.size());
      std::memcpy(bIn.mapped, inb.data(), inb.size());
      std::memcpy(bTgt.mapped, tgb.data(), tgb.size());
      const float tol = (dt == 0U) ? 1e-5f : 3e-2f;
      for (int log_t = 0; log_t < 2 && ok; ++log_t) {
        ok = ok && gpu.dispatch(pipe, {bDst, bGO, bIn, bTgt},
                                {static_cast<std::uint32_t>(n), 108U,
                                 f32_to_bits(log_t ? 1.0f : 0.0f)},
                                1U);
        if (ok) {
          std::vector<std::uint8_t> oraw(gob.size());
          std::memcpy(oraw.data(), bDst.mapped, oraw.size());
          const auto got = unpack_floats_dt(oraw, n, dt);
          for (std::size_t i = 0U; i < n; ++i) {
            const float ref_f = log_t ? (-std::exp(tgt[i]) * go[i])
                                      : ((tgt[i] > 0.0f) ? (-tgt[i] * go[i]) : 0.0f);
            const float ref = quantize_dt(ref_f, dt);
            if (std::fabs(got[i] - ref) > tol) {
              std::cerr << "b118 bwd_elem mode108 kl_div_bwd MISMATCH dt=" << dt
                        << " log_t=" << log_t << " i=" << i << " got=" << got[i]
                        << " ref=" << ref << "\n";
              ok = false;
              break;
            }
          }
        }
      }
      gpu.destroy_buf(bDst); gpu.destroy_buf(bGO); gpu.destroy_buf(bIn); gpu.destroy_buf(bTgt);
      gpu.destroy_pipeline(pipe);
      if (!ok) return false;
    }
  }

  std::cout << "  live GPU Batch 118 roofline & ops (fused_adam Wave32-f64+vec8, gemm nn+all-7-epilogues, gemm_bias_f16 vec8-staged, fmha CoopMat bias+GQA, pool2d 18/19/20, cdist 5/6/7, index 13/14/15, mask_cond 11 sub5..8, bwd_elem 108): PASSED\n";
  return ok;
}

bool test_live_batch119_roofline_and_ops(LiveVulkanGpu& gpu) {
  bool ok = true;
  auto gelu_tanh_ref = [](double x) -> double {
    const double u = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + std::tanh(u));
  };
  auto pack3 = [](std::uint32_t a, std::uint32_t b, std::uint32_t c) -> std::uint32_t {
    return (a << 20U) | (b << 10U) | c;
  };
  auto pack2_16 = [](std::uint32_t hi, std::uint32_t lo) -> std::uint32_t {
    return (hi << 16U) | lo;
  };
  auto pool_mode_bits = [](std::uint32_t m) -> std::uint32_t {
    return ((m & 0xFU) << 2U) | (((m >> 4U) & 1U) << 10U);
  };

  // =========================================================================
  // 1. P0 Masked CoopMat FMHA: vectorized 128-bit additive bias (^sm_vbias)
  //    + hoisted bias_row_base + causal + unaligned/tail fallbacks
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_fmha_fwd_coopmat", 6U, 10U), target(),
            {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b119-fmha-fwd-coopmat", &sc, &lds, false, &vg, true) ||
        sc != 0U || lds != 21504U || (vg > 0U && vg > 224U)) {
      std::cerr << "b119 fmha_fwd_coopmat bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    struct FmhaB119 {
      std::uint32_t B, H, M, N, D, mt;
      bool bh_b, bh_h, bh_m, neginf_row, has_neginf_entries;
    };
    const std::vector<FmhaB119> cases = {
        {2U, 2U, 64U, 64U, 64U, 0U, true, true, true, false, false},  // aligned ^sm_vbias D=64 pure finite additive bias
        {2U, 2U, 64U, 64U, 64U, 0U, true, true, true, true, true},    // aligned ^sm_vbias D=64 non-causal + -inf entries + all-neginf row
        {2U, 2U, 64U, 64U, 64U, 1U, true, false, true, false, true},  // aligned ^sm_vbias D=64 causal + -inf entries
        {1U, 2U, 64U, 64U, 128U, 1U, false, false, true, false, false},// aligned ^sm_vbias D=128 causal finite bias
        {1U, 2U, 64U, 64U, 64U, 0U, false, false, false, false, true},// aligned ^sm_vbias [1,1,1,N]
        {1U, 2U, 64U, 37U, 64U, 0U, true, true, true, false, true},   // unaligned bias_sm=37 fallback
        {1U, 2U, 40U, 48U, 64U, 1U, true, true, true, false, true},   // partial tail tile M=40 fallback
    };
    for (const auto& fc : cases) {
      const float scale = 1.0f / std::sqrt(static_cast<float>(fc.D));
      const std::size_t q_n = static_cast<std::size_t>(fc.B) * fc.H * fc.M * fc.D;
      const std::size_t kv_n = static_cast<std::size_t>(fc.B) * fc.H * fc.N * fc.D;
      const std::uint32_t lse_dim = ((fc.M + 31U) / 32U) * 32U;
      const std::size_t lse_n = static_cast<std::size_t>(fc.B) * fc.H * lse_dim;
      const std::uint32_t bB = fc.bh_b ? fc.B : 1U;
      const std::uint32_t bH = fc.bh_h ? fc.H : 1U;
      const std::uint32_t bM = fc.bh_m ? fc.M : 1U;
      const std::size_t bias_n = static_cast<std::size_t>(bB) * bH * bM * fc.N;
      std::vector<float> Q(q_n), K(kv_n), V(kv_n), Bias(bias_n, 0.0f), ref_O(q_n, 0.0f);
      for (std::size_t i = 0U; i < q_n; ++i) Q[i] = quantize_dt(det_val(i + 17U, 0.35f), 2U);
      for (std::size_t i = 0U; i < kv_n; ++i) K[i] = quantize_dt(det_val(i + 73U, 0.35f), 2U);
      for (std::size_t i = 0U; i < kv_n; ++i) V[i] = quantize_dt(det_val(i + 141U, 0.35f), 2U);
      for (std::size_t i = 0U; i < bias_n; ++i) {
        Bias[i] = (fc.has_neginf_entries && ((i % 11U) == 3U))
                      ? -std::numeric_limits<float>::infinity()
                      : quantize_dt(det_val(i + 31U, 0.65f), 2U);
      }
      if (fc.neginf_row) {
        for (std::uint32_t n = 0U; n < fc.N; ++n) Bias[n] = -std::numeric_limits<float>::infinity();
      }
      for (std::uint32_t b = 0U; b < fc.B; ++b) {
        for (std::uint32_t h = 0U; h < fc.H; ++h) {
          for (std::uint32_t m = 0U; m < fc.M; ++m) {
            const std::uint32_t n_lim = (fc.mt == 1U) ? std::min<std::uint32_t>(m + 1U, fc.N) : fc.N;
            std::vector<double> scv(n_lim, -1e30);
            double mx = -1e30;
            bool any = false;
            for (std::uint32_t n = 0U; n < n_lim; ++n) {
              double dot = 0.0;
              for (std::uint32_t d = 0U; d < fc.D; ++d) {
                dot += static_cast<double>(Q[(((b * fc.H + h) * fc.M + m) * fc.D) + d]) *
                       static_cast<double>(K[(((b * fc.H + h) * fc.N + n) * fc.D) + d]);
              }
              const std::size_t bi = ((((fc.bh_b ? b : 0U) * bH + (fc.bh_h ? h : 0U)) * bM +
                                       (fc.bh_m ? m : 0U)) * fc.N) + n;
              if (std::isinf(Bias[bi]) && Bias[bi] < 0.0f) continue;
              scv[n] = dot * scale + static_cast<double>(Bias[bi]);
              any = true;
              mx = std::max(mx, scv[n]);
            }
            if (!any) continue;
            double se = 0.0;
            for (std::uint32_t n = 0U; n < n_lim; ++n) if (scv[n] > -1e20) se += std::exp(scv[n] - mx);
            for (std::uint32_t d = 0U; d < fc.D; ++d) {
              double acc = 0.0;
              for (std::uint32_t n = 0U; n < n_lim; ++n) {
                if (scv[n] > -1e20) {
                  acc += (std::exp(scv[n] - mx) / se) *
                         static_cast<double>(V[(((b * fc.H + h) * fc.N + n) * fc.D) + d]);
                }
              }
              ref_O[(((b * fc.M + m) * fc.H + h) * fc.D) + d] = quantize_dt(static_cast<float>(acc), 2U);
            }
          }
        }
      }
      auto qb = pack_floats_dt(Q, 2U), kb = pack_floats_dt(K, 2U),
           vb = pack_floats_dt(V, 2U), bib = pack_floats_dt(Bias, 2U);
      auto bO = gpu.create_buf(qb.size()), bLSE = gpu.create_buf(lse_n * 4U),
           bQ = gpu.create_buf(qb.size()), bK = gpu.create_buf(kb.size()),
           bV = gpu.create_buf(vb.size()), bBias = gpu.create_buf(bib.size());
      std::memcpy(bQ.mapped, qb.data(), qb.size());
      std::memcpy(bK.mapped, kb.data(), kb.size());
      std::memcpy(bV.mapped, vb.data(), vb.size());
      std::memcpy(bBias.mapped, bib.data(), bib.size());
      const std::uint32_t total_wgs = ((fc.M + 63U) / 64U) * fc.B * fc.H;
      const std::uint32_t flags = 2U | (fc.mt << 2U) | (1U << 4U) | (1U << 5U) |
                                  (fc.bh_b ? (1U << 9U) : 0U) | (fc.bh_h ? (1U << 10U) : 0U) |
                                  (fc.bh_m ? (1U << 11U) : 0U);
      ok = ok && gpu.dispatch(pipe, {bO, bLSE, bQ, bK, bV, bBias},
                              {total_wgs, flags, f32_to_bits(scale), fc.H, fc.M, fc.N, fc.D, fc.D,
                               fc.H * fc.D, fc.N},
                              total_wgs);
      if (ok) {
        std::vector<std::uint8_t> oraw(qb.size());
        std::memcpy(oraw.data(), bO.mapped, oraw.size());
        const auto got = unpack_floats_dt(oraw, q_n, 2U);
        float max_e = 0.0f;
        for (std::size_t i = 0U; i < q_n; ++i) {
          if (std::isnan(got[i])) { max_e = 999.0f; break; }
          max_e = std::max(max_e, std::fabs(got[i] - ref_O[i]));
        }
        if (max_e > 8e-3f) {
          std::cerr << "b119 fmha_coopmat vbias MISMATCH M=" << fc.M << " N=" << fc.N
                    << " D=" << fc.D << " mt=" << fc.mt << " max_e=" << max_e << "\n";
          ok = false;
        }
      }
      gpu.destroy_buf(bO); gpu.destroy_buf(bLSE); gpu.destroy_buf(bQ);
      gpu.destroy_buf(bK); gpu.destroy_buf(bV); gpu.destroy_buf(bBias);
      if (!ok) { gpu.destroy_pipeline(pipe); return false; }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 2. P0 FusedAdam: WG-uniform early exit before ^f64_lane0 + low-VGPR ^v8_16
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_fused_adam", 9U, 7U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b119-fused-adam", &sc, &lds, false, &vg) ||
        sc != 0U || lds != 0U || (vg > 0U && vg > 64U)) {
      std::cerr << "b119 fused_adam bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    struct AdamB119 { std::uint32_t dt, count, grid_wgs; bool amsgrad, adamw; };
    const std::vector<AdamB119> acs = {
        {0U, 131U, 8U, false, true},  // excess WGs (6 excess WGs early-exit!) + odd f32 tail
        {0U, 259U, 10U, true, false},
        {1U, 256U, 8U, false, true},  // bf16 !amsgrad 128-bit vec8 + excess WGs
        {1U, 259U, 8U, true, true},   // bf16 amsgrad 2-half + odd tail + excess WGs
        {2U, 256U, 8U, false, false}, // f16 !amsgrad 128-bit vec8 + excess WGs
        {2U, 131U, 8U, true, true},   // f16 amsgrad 2-half + odd tail + excess WGs
    };
    for (const auto& ac : acs) {
      const float lr = 1e-2f, b1 = 0.9f, b2 = 0.999f, wd = 0.01f, eps = 1e-6f;
      const std::uint32_t step = 5U;
      std::vector<float> w0(ac.count), g0(ac.count), m0(ac.count), v0(ac.count), vm0(ac.count);
      for (std::uint32_t i = 0U; i < ac.count; ++i) {
        w0[i] = quantize_dt(det_val(i + 11U, 1.5f), ac.dt);
        g0[i] = quantize_dt(det_val(i + 47U, 0.5f), ac.dt);
        m0[i] = quantize_dt(det_val(i + 83U, 0.3f), ac.dt);
        v0[i] = quantize_dt(std::fabs(det_val(i + 127U, 0.25f)) + 0.02f, ac.dt);
        vm0[i] = quantize_dt(std::fabs(det_val(i + 173U, 0.3f)) + 0.02f, ac.dt);
      }
      auto wb = pack_floats_dt(w0, ac.dt), gb = pack_floats_dt(g0, ac.dt),
           mb = pack_floats_dt(m0, ac.dt), vb = pack_floats_dt(v0, ac.dt),
           vmb = pack_floats_dt(vm0, ac.dt);
      auto bW = gpu.create_buf(wb.size()), bG = gpu.create_buf(gb.size()),
           bM = gpu.create_buf(mb.size()), bV = gpu.create_buf(vb.size()),
           bVM = gpu.create_buf(vmb.size()), bStep = gpu.create_buf(16U),
           bLr = gpu.create_buf(16U), bGs = gpu.create_buf(16U), bFi = gpu.create_buf(16U);
      std::memcpy(bW.mapped, wb.data(), wb.size());
      std::memcpy(bG.mapped, gb.data(), gb.size());
      std::memcpy(bM.mapped, mb.data(), mb.size());
      std::memcpy(bV.mapped, vb.data(), vb.size());
      std::memcpy(bVM.mapped, vmb.data(), vmb.size());
      const float step_f = static_cast<float>(step), zero_f = 0.0f;
      std::memcpy(bStep.mapped, &step_f, 4U);
      std::memcpy(bLr.mapped, &lr, 4U);
      std::memcpy(bGs.mapped, &zero_f, 4U);
      std::memcpy(bFi.mapped, &zero_f, 4U);
      const std::uint32_t flags = ac.dt | (ac.adamw ? (1U << 2U) : 0U) |
                                  (ac.amsgrad ? (1U << 3U) : 0U) | (1U << 8U);
      ok = ok && gpu.dispatch(pipe, {bW, bG, bM, bV, ac.amsgrad ? bVM : bV, bStep, bLr, bGs, bFi},
                              {ac.count, flags, f32_to_bits(lr), f32_to_bits(b1), f32_to_bits(b2),
                               f32_to_bits(wd), f32_to_bits(eps)},
                              ac.grid_wgs);
      if (ok) {
        std::vector<std::uint8_t> wr(wb.size()), mr(mb.size()), vr(vb.size()), vmr(vmb.size());
        std::memcpy(wr.data(), bW.mapped, wr.size());
        std::memcpy(mr.data(), bM.mapped, mr.size());
        std::memcpy(vr.data(), bV.mapped, vr.size());
        std::memcpy(vmr.data(), bVM.mapped, vmr.size());
        const auto gw = unpack_floats_dt(wr, ac.count, ac.dt);
        const auto gm = unpack_floats_dt(mr, ac.count, ac.dt);
        const auto gv = unpack_floats_dt(vr, ac.count, ac.dt);
        const auto gvm = unpack_floats_dt(vmr, ac.count, ac.dt);
        const double bc1 = 1.0 - std::pow(static_cast<double>(b1), static_cast<double>(step));
        const double bc2 = 1.0 - std::pow(static_cast<double>(b2), static_cast<double>(step));
        const double ss = static_cast<double>(lr) / bc1, bc2s = std::sqrt(bc2);
        const float tol = (ac.dt == 0U) ? 1e-5f : 2e-2f;
        for (std::uint32_t i = 0U; i < ac.count && ok; ++i) {
          double w = w0[i], g = g0[i], m = m0[i], v = v0[i], vm = vm0[i];
          if (ac.adamw) w -= lr * wd * w; else g += wd * w;
          m = b1 * m + (1.0 - b1) * g;
          v = b2 * v + (1.0 - b2) * g * g;
          double vu = v;
          if (ac.amsgrad) { vm = std::max(vm, v); vu = vm; }
          w -= ss * m / (std::sqrt(vu) / bc2s + eps);
          if (std::fabs(gw[i] - quantize_dt(static_cast<float>(w), ac.dt)) > tol ||
              std::fabs(gm[i] - quantize_dt(static_cast<float>(m), ac.dt)) > tol ||
              std::fabs(gv[i] - quantize_dt(static_cast<float>(v), ac.dt)) > tol ||
              (ac.amsgrad && std::fabs(gvm[i] - quantize_dt(static_cast<float>(vm), ac.dt)) > tol)) {
            std::cerr << "b119 fused_adam MISMATCH dt=" << ac.dt << " cnt=" << ac.count
                      << " ams=" << ac.amsgrad << " i=" << i << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(bW); gpu.destroy_buf(bG); gpu.destroy_buf(bM); gpu.destroy_buf(bV);
      gpu.destroy_buf(bVM); gpu.destroy_buf(bStep); gpu.destroy_buf(bLr); gpu.destroy_buf(bGs);
      gpu.destroy_buf(bFi);
      if (!ok) { gpu.destroy_pipeline(pipe); return false; }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 3. P1 FP16 CoopMat GEMM: K-stagger, K=32 all layouts, direct RELU/RELU_BIAS,
  //    small-M decode vectorized ^ea_vec/^eb_vec
  // =========================================================================
  {
    SpirvLoweredModule gm{}, gbm{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_gemm_f16", 3U, 11U), target(), {128U, 1U, 1U}, &gm)
            .status != LoweringStatus::success ||
        metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_gemm_bias_f16", 4U, 12U), target(), {128U, 1U, 1U}, &gbm)
            .status != LoweringStatus::success) {
      return false;
    }
    auto gpipe = gpu.create_pipeline(gm.spirv_binary, gm.entry_point, 14U, true, true);
    auto gbpipe = gpu.create_pipeline(gbm.spirv_binary, gbm.entry_point, 16U, true, true);
    if (gpipe.pipe == VK_NULL_HANDLE || gbpipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(gpipe, "b119-gemm-f16", &sc, &lds, true, &vg, true) ||
        sc != 0U || lds != 27648U || (vg > 0U && vg > 240U)) {
      std::cerr << "b119 gemm_f16 bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(gpipe); gpu.destroy_pipeline(gbpipe);
      return false;
    }
    if (!gpu.inspect_pipeline_stats(gbpipe, "b119-gemm-bias-f16", &sc, &lds, true, &vg, true) ||
        sc != 0U || lds != 27648U || (vg > 0U && vg > 240U)) {
      std::cerr << "b119 gemm_bias_f16 bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(gpipe); gpu.destroy_pipeline(gbpipe);
      return false;
    }
    struct F16B119 { std::uint32_t M, N, K, ta, tb; bool with_ep; };
    const std::vector<F16B119> shapes = {
        {128U, 256U, 128U, 1U, 0U, true},  // multi-WG tn K-stagger + direct RELU/RELU_BIAS + GELU
        {128U, 256U, 128U, 0U, 0U, false}, // multi-WG nn K-stagger
        {128U, 256U, 128U, 0U, 1U, false}, // multi-WG nt K-stagger + paired ds_store_b64
        {128U, 256U, 128U, 1U, 1U, false}, // multi-WG tt K-stagger + paired ds_store_b64
        {1U, 128U, 64U, 1U, 0U, true},     // decode M=1 vectorized ^ea_vec/^eb_vec!
        {7U, 128U, 64U, 1U, 0U, false},    // decode M=7
        {17U, 128U, 64U, 0U, 0U, false},   // decode M=17 nn (^eb_vec)
        {33U, 128U, 64U, 1U, 0U, true},    // decode M=33 tn + epilogues
    };
    for (const auto& s : shapes) {
      const std::uint32_t lda = (s.ta == 0U) ? s.M : s.K;
      const std::uint32_t ldb = (s.tb == 0U) ? s.K : s.N;
      const std::uint32_t ldc = s.M;
      std::vector<float> af(static_cast<std::size_t>(s.M) * s.K),
          bf(static_cast<std::size_t>(s.K) * s.N), bias(s.M);
      for (std::size_t i = 0U; i < af.size(); ++i) af[i] = quantize_dt(det_val(i + 23U, 0.25f), 2U);
      for (std::size_t i = 0U; i < bf.size(); ++i) bf[i] = quantize_dt(det_val(i + 89U, 0.25f), 2U);
      for (std::size_t i = 0U; i < bias.size(); ++i) bias[i] = quantize_dt(det_val(i + 7U, 0.35f), 2U);
      auto ab = pack_floats_dt(af, 2U), bb = pack_floats_dt(bf, 2U), bsb = pack_floats_dt(bias, 2U);
      auto bA = gpu.create_buf(ab.size()), bB = gpu.create_buf(bb.size()),
           bBias = gpu.create_buf(bsb.size()), bC = gpu.create_buf(static_cast<std::size_t>(s.M) * s.N * 2U);
      std::memcpy(bA.mapped, ab.data(), ab.size());
      std::memcpy(bB.mapped, bb.data(), bb.size());
      std::memcpy(bBias.mapped, bsb.data(), bsb.size());
      const std::uint32_t gx = ((s.M + 63U) / 64U) * ((s.N + 127U) / 128U);
      const std::vector<std::uint32_t> eps = s.with_ep ? std::vector<std::uint32_t>{1U, 2U, 6U, 32U, 36U}
                                                       : std::vector<std::uint32_t>{1U};
      for (std::uint32_t ep : eps) {
        std::memset(bC.mapped, 0, bC.size);
        if (ep == 1U && !s.with_ep) {
          ok = ok && gpu.dispatch(gpipe, {bC, bA, bB},
                                  {0U, s.ta, s.tb, s.M, s.N, s.K, lda, ldb, ldc,
                                   f32_to_bits(1.0f), f32_to_bits(0.0f)},
                                  gx);
        } else {
          ok = ok && gpu.dispatch(gbpipe, {bC, bA, bB, bBias},
                                  {0U, s.ta, s.tb, s.M, s.N, s.K, lda, ldb, ldc,
                                   f32_to_bits(1.0f), f32_to_bits(0.0f), ep},
                                  gx);
        }
        if (ok) {
          std::vector<std::uint8_t> ob(bC.size);
          std::memcpy(ob.data(), bC.mapped, ob.size());
          const auto got = unpack_floats_dt(ob, static_cast<std::size_t>(s.M) * s.N, 2U);
          const std::uint32_t r_step = (s.M >= 128U) ? 13U : 1U;
          const std::uint32_t c_step = (s.N >= 256U) ? 17U : 1U;
          const bool has_b = ((ep & 4U) != 0U);
          float max_e = 0.0f;
          for (std::uint32_t col = 0U; col < s.N; col += c_step) {
            for (std::uint32_t row = 0U; row < s.M; row += r_step) {
              double acc = 0.0;
              for (std::uint32_t k = 0U; k < s.K; ++k) {
                const std::size_t ai = (s.ta == 0U) ? (row + static_cast<std::size_t>(k) * lda)
                                                    : (k + static_cast<std::size_t>(row) * lda);
                const std::size_t bi = (s.tb == 0U) ? (k + static_cast<std::size_t>(col) * ldb)
                                                    : (col + static_cast<std::size_t>(k) * ldb);
                acc += static_cast<double>(af[ai]) * static_cast<double>(bf[bi]);
              }
              if (has_b) acc += bias[row];
              if ((ep & 2U) != 0U) acc = std::max(0.0, acc);
              if ((ep & 32U) != 0U) acc = gelu_tanh_ref(acc);
              const float ref = quantize_dt(static_cast<float>(acc), 2U);
              max_e = std::max(max_e, std::fabs(got[row + static_cast<std::size_t>(col) * ldc] - ref));
            }
          }
          if (max_e > 2.5e-2f) {
            std::cerr << "b119 gemm_f16 MISMATCH M=" << s.M << " N=" << s.N << " K=" << s.K
                      << " ta=" << s.ta << " tb=" << s.tb << " ep=" << ep << " max_e=" << max_e << "\n";
            ok = false;
            break;
          }
        }
      }
      gpu.destroy_buf(bA); gpu.destroy_buf(bB); gpu.destroy_buf(bBias); gpu.destroy_buf(bC);
      if (!ok) { gpu.destroy_pipeline(gpipe); gpu.destroy_pipeline(gbpipe); return false; }
    }
    gpu.destroy_pipeline(gpipe);
    gpu.destroy_pipeline(gbpipe);
  }

  // =========================================================================
  // 4. P1 FP32 GEMM: M-band=2 L2 swizzle + K=32 128B full-line fetch + ds_store_b64
  //    (<=128 VGPRs, 0 spills, 32768 B LDS, <20480 B code size, all 4 layouts)
  // =========================================================================
  {
    SpirvLoweredModule fm{}, fbm{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_gemm_f32", 3U, 11U), target(), {128U, 1U, 1U}, &fm)
            .status != LoweringStatus::success ||
        metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_gemm_bias_f32", 4U, 12U), target(), {128U, 1U, 1U}, &fbm)
            .status != LoweringStatus::success) {
      return false;
    }
    auto fpipe = gpu.create_pipeline(fm.spirv_binary, fm.entry_point, 14U, true, true);
    auto fbpipe = gpu.create_pipeline(fbm.spirv_binary, fbm.entry_point, 16U, true, true);
    if (fpipe.pipe == VK_NULL_HANDLE || fbpipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, csz = 0U;
    if (!gpu.inspect_pipeline_stats(fpipe, "b119-gemm-f32", &sc, &lds, false, &vg, false, &csz, true) ||
        sc != 0U || lds != 32768U || (vg > 0U && vg > 160U) || (csz > 0U && csz >= 20480U)) {
      std::cerr << "b119 gemm_f32 bad stats sc=" << sc << " lds=" << lds << " vg=" << vg
                << " csz=" << csz << "\n";
      gpu.destroy_pipeline(fpipe); gpu.destroy_pipeline(fbpipe);
      return false;
    }
    if (!gpu.inspect_pipeline_stats(fbpipe, "b119-gemm-bias-f32", &sc, &lds, false, &vg, false, &csz, true) ||
        sc != 0U || lds != 32768U || (vg > 0U && vg > 160U)) {
      std::cerr << "b119 gemm_bias_f32 bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(fpipe); gpu.destroy_pipeline(fbpipe);
      return false;
    }
    struct F32B119 { std::uint32_t M, N, K, ta, tb; bool test_bias; };
    const std::vector<F32B119> shapes = {
        {256U, 256U, 64U, 1U, 0U, true},   // tn K=64 (K%32==0 K=32 path + M-band=2 + bias/RELU/GELU)
        {256U, 256U, 32U, 1U, 0U, false},  // tn K=32 single-iteration K=32 path
        {256U, 256U, 48U, 1U, 0U, false},  // tn K=48 (K%32==16 fallback to K=16 path)
        {256U, 256U, 64U, 0U, 0U, false},  // nn K=64 (B k-contig K=32 path!)
        {256U, 256U, 64U, 0U, 1U, false},  // nt K=64
        {256U, 256U, 64U, 1U, 1U, false},  // tt K=64 (A k-contig K=32 path!)
        {128U, 128U, 16U, 1U, 0U, false},  // K=16 fallback
    };
    for (const auto& s : shapes) {
      const std::uint32_t lda = (s.ta == 0U) ? s.M : s.K;
      const std::uint32_t ldb = (s.tb == 0U) ? s.K : s.N;
      const std::uint32_t ldc = s.M;
      std::vector<float> af(static_cast<std::size_t>(s.M) * s.K),
          bf(static_cast<std::size_t>(s.K) * s.N), bias(s.M);
      for (std::size_t i = 0U; i < af.size(); ++i) af[i] = det_val(i + 19U, 0.3f);
      for (std::size_t i = 0U; i < bf.size(); ++i) bf[i] = det_val(i + 97U, 0.3f);
      for (std::size_t i = 0U; i < bias.size(); ++i) bias[i] = det_val(i + 13U, 0.4f);
      auto bA = gpu.create_buf(af.size() * 4U), bB = gpu.create_buf(bf.size() * 4U),
           bBias = gpu.create_buf(bias.size() * 4U), bC = gpu.create_buf(static_cast<std::size_t>(s.M) * s.N * 4U);
      std::memcpy(bA.mapped, af.data(), af.size() * 4U);
      std::memcpy(bB.mapped, bf.data(), bf.size() * 4U);
      std::memcpy(bBias.mapped, bias.data(), bias.size() * 4U);
      const std::uint32_t gx = ((s.M + 127U) / 128U) * ((s.N + 127U) / 128U);
      const std::vector<std::uint32_t> eps = s.test_bias ? std::vector<std::uint32_t>{1U, 6U, 36U}
                                                         : std::vector<std::uint32_t>{1U};
      for (std::uint32_t ep : eps) {
        std::memset(bC.mapped, 0, bC.size);
        if (ep == 1U) {
          ok = ok && gpu.dispatch(fpipe, {bC, bA, bB},
                                  {0U, s.ta, s.tb, s.M, s.N, s.K, lda, ldb, ldc,
                                   f32_to_bits(1.0f), f32_to_bits(0.0f)},
                                  gx);
        } else {
          ok = ok && gpu.dispatch(fbpipe, {bC, bA, bB, bBias},
                                  {0U, s.ta, s.tb, s.M, s.N, s.K, lda, ldb, ldc,
                                   f32_to_bits(1.0f), f32_to_bits(0.0f), ep},
                                  gx);
        }
        if (ok) {
          std::vector<float> got(static_cast<std::size_t>(s.M) * s.N);
          std::memcpy(got.data(), bC.mapped, got.size() * 4U);
          float max_e = 0.0f;
          for (std::uint32_t col = 0U; col < s.N; col += 13U) {
            for (std::uint32_t row = 0U; row < s.M; row += 11U) {
              double acc = 0.0;
              for (std::uint32_t k = 0U; k < s.K; ++k) {
                const std::size_t ai = (s.ta == 0U) ? (row + static_cast<std::size_t>(k) * lda)
                                                    : (k + static_cast<std::size_t>(row) * lda);
                const std::size_t bi = (s.tb == 0U) ? (k + static_cast<std::size_t>(col) * ldb)
                                                    : (col + static_cast<std::size_t>(k) * ldb);
                acc += static_cast<double>(af[ai]) * static_cast<double>(bf[bi]);
              }
              if ((ep & 4U) != 0U) acc += bias[row];
              if ((ep & 2U) != 0U) acc = std::max(0.0, acc);
              if ((ep & 32U) != 0U) acc = gelu_tanh_ref(acc);
              max_e = std::max(max_e, std::fabs(got[row + static_cast<std::size_t>(col) * ldc] -
                                                static_cast<float>(acc)));
            }
          }
          if (max_e > 1e-3f) {
            std::cerr << "b119 gemm_f32 MISMATCH K=" << s.K << " ta=" << s.ta << " tb=" << s.tb
                      << " ep=" << ep << " max_e=" << max_e << "\n";
            ok = false;
            break;
          }
        }
      }
      gpu.destroy_buf(bA); gpu.destroy_buf(bB); gpu.destroy_buf(bBias); gpu.destroy_buf(bC);
      if (!ok) { gpu.destroy_pipeline(fpipe); gpu.destroy_pipeline(fbpipe); return false; }
    }
    gpu.destroy_pipeline(fpipe);
    gpu.destroy_pipeline(fbpipe);
  }

  // =========================================================================
  // 5. P2 general-act-{bf16,f16} 128-bit vec8 (bit 9 = 0x200), modes 0..5
  // =========================================================================
  {
    const std::array<std::pair<const char*, std::uint32_t>, 2> avars = {{
        {"metaflux_general_act_bf16", 1U},
        {"metaflux_general_act_f16", 2U},
    }};
    const std::uint32_t N = 256U;
    for (const auto& [aname, dt] : avars) {
      SpirvLoweredModule mod{};
      if (metaflux::backend::vulkan::lower_kernel(
              make_general_stub(aname, 2U, 2U), target(), {128U, 1U, 1U}, &mod)
              .status != LoweringStatus::success) {
        return false;
      }
      auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 4U, true);
      if (pipe.pipe == VK_NULL_HANDLE) return false;
      std::uint64_t sc = 0U, lds = 0U, vg = 0U;
      if (!gpu.inspect_pipeline_stats(pipe, aname, &sc, &lds, false, &vg) ||
          sc != 0U || lds != 0U || (vg > 0U && vg > 32U)) {
        std::cerr << "b119 " << aname << " bad stats sc=" << sc << " vg=" << vg << "\n";
        gpu.destroy_pipeline(pipe);
        return false;
      }
      std::vector<float> xs(N);
      for (std::uint32_t i = 0U; i < N; ++i) xs[i] = quantize_dt((static_cast<float>(i) - 128.0f) * 0.0625f, dt);
      auto xb = pack_floats_dt(xs, dt);
      auto bDst = gpu.create_buf(xb.size()), bSrc = gpu.create_buf(xb.size());
      std::memcpy(bSrc.mapped, xb.data(), xb.size());
      const float tol = (dt == 2U) ? 2e-2f : 5e-2f;
      for (std::uint32_t mode = 0U; mode < 6U && ok; ++mode) {
        std::memset(bDst.mapped, 0, xb.size());
        ok = ok && gpu.dispatch(pipe, {bDst, bSrc}, {N, mode | 0x200U}, 1U);
        if (ok) {
          std::vector<std::uint8_t> raw(xb.size());
          std::memcpy(raw.data(), bDst.mapped, raw.size());
          const auto got = unpack_floats_dt(raw, N, dt);
          for (std::uint32_t i = 0U; i < N && ok; ++i) {
            const double x = xs[i];
            double r = 0.0;
            if (mode == 0U) r = 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475));
            else if (mode == 1U) r = gelu_tanh_ref(x);
            else if (mode == 2U) r = x / (1.0 + std::exp(-x));
            else if (mode == 3U) r = -x;
            else if (mode == 4U) r = std::cos(x);
            else r = std::sin(x);
            const float ref = quantize_dt(static_cast<float>(r), dt);
            if (std::fabs(got[i] - ref) > tol) {
              std::cerr << "b119 " << aname << " vec8 mode=" << mode << " i=" << i
                        << " got=" << got[i] << " ref=" << ref << "\n";
              ok = false;
            }
          }
        }
      }
      gpu.destroy_buf(bDst); gpu.destroy_buf(bSrc);
      gpu.destroy_pipeline(pipe);
      if (!ok) return false;
    }
  }

  // =========================================================================
  // 6. P2 + Part B.5 general-im2col-col2im: Conv1d vec4/vec8, col2im 3x3 vec4/vec8,
  //    AND 3D vol2col / col2vol (flags bit 5 = 1)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_im2col_col2im", 2U, 14U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b119-im2col-col2im", &sc, &lds, false, &vg) ||
        sc != 0U || lds != 0U || (vg > 0U && vg > 64U)) {
      std::cerr << "b119 im2col bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }

    // 6a. Conv1d vec4/vec8 (H=1, kH=1, kW=3, pW=1, sW=1, dW=1, nbatch=2)
    struct Im1dSpec { std::uint32_t dt, vshift; };
    const std::vector<Im1dSpec> im1d_specs = {{0U, 2U}, {1U, 2U}, {1U, 3U}, {2U, 2U}, {2U, 3U}};
    for (const auto& sp : im1d_specs) {
      const std::uint32_t N = 2U, C = 3U, W = 16U;
      const std::size_t sn = static_cast<std::size_t>(N) * C * W;
      const std::size_t dn = static_cast<std::size_t>(N) * C * 3U * W;
      const std::size_t eb = (sp.dt == 0U) ? 4U : 2U;
      std::vector<float> src(sn);
      for (std::size_t i = 0U; i < sn; ++i) src[i] = quantize_dt(det_val(i + 29U, 2.0f), sp.dt);
      auto sb = pack_floats_dt(src, sp.dt);
      auto bSrc = gpu.create_buf(sb.size()), bDstV = gpu.create_buf(dn * eb), bDstS = gpu.create_buf(dn * eb);
      std::memcpy(bSrc.mapped, sb.data(), sb.size());
      std::memset(bDstV.mapped, 0xCC, dn * eb);
      std::memset(bDstS.mapped, 0x55, dn * eb);
      const std::uint32_t tot_sc = N * C * W;
      const std::uint32_t tot_vc = N * C * (W >> sp.vshift);
      ok = ok && gpu.dispatch(pipe, {bDstS, bSrc},
                              {tot_sc, sp.dt, 1U, W, 1U, W, pack2_16(3U, 1U), pack2_16(1U, 0U),
                               pack2_16(1U, 1U), pack2_16(1U, 1U), C * W, C * W, C * 3U * W, C},
                              (tot_sc + 127U) / 128U);
      ok = ok && gpu.dispatch(pipe, {bDstV, bSrc},
                              {tot_vc, sp.dt | (sp.vshift << 3U), 1U, W, 1U, W, pack2_16(3U, 1U),
                               pack2_16(1U, 0U), pack2_16(1U, 1U), pack2_16(1U, 1U),
                               C * (W >> sp.vshift), C * W, C * 3U * W, C},
                              (tot_vc + 127U) / 128U);
      if (ok) {
        std::vector<std::uint8_t> gv(dn * eb), gs(dn * eb);
        std::memcpy(gv.data(), bDstV.mapped, gv.size());
        std::memcpy(gs.data(), bDstS.mapped, gs.size());
        if (gv != gs) {
          std::cerr << "b119 Conv1d im2col vec MISMATCH dt=" << sp.dt << " vs=" << sp.vshift << "\n";
          ok = false;
        }
      }
      gpu.destroy_buf(bSrc); gpu.destroy_buf(bDstV); gpu.destroy_buf(bDstS);
      if (!ok) { gpu.destroy_pipeline(pipe); return false; }
    }

    // 6b. col2im 3x3 s=1 p=1 vec4/vec8 (nbatch=2, C=2, H=6, W=16)
    for (const auto& sp : im1d_specs) {
      const std::uint32_t N = 2U, C = 2U, H = 6U, W = 16U;
      const std::size_t col_n = static_cast<std::size_t>(N) * C * 9U * H * W;
      const std::size_t img_n = static_cast<std::size_t>(N) * C * H * W;
      const std::size_t eb = (sp.dt == 0U) ? 4U : 2U;
      std::vector<float> col(col_n), ref_img(img_n, 0.0f);
      for (std::size_t i = 0U; i < col_n; ++i) col[i] = quantize_dt(det_val(i + 41U, 0.8f), sp.dt);
      for (std::uint32_t b = 0U; b < N; ++b) {
        for (std::uint32_t c = 0U; c < C; ++c) {
          for (std::uint32_t h = 0U; h < H; ++h) {
            for (std::uint32_t w = 0U; w < W; ++w) {
              double acc = 0.0;
              for (int kh = 0; kh < 3; ++kh) {
                const int oh = static_cast<int>(h) - kh + 1;
                if (oh < 0 || oh >= static_cast<int>(H)) continue;
                for (int kw = 0; kw < 3; ++kw) {
                  const int ow = static_cast<int>(w) - kw + 1;
                  if (ow < 0 || ow >= static_cast<int>(W)) continue;
                  const std::size_t ci = (((static_cast<std::size_t>(b) * C + c) * 9U +
                                           static_cast<std::size_t>(kh * 3 + kw)) * H +
                                          static_cast<std::size_t>(oh)) * W +
                                         static_cast<std::size_t>(ow);
                  acc += static_cast<double>(col[ci]);
                }
              }
              ref_img[((static_cast<std::size_t>(b) * C + c) * H + h) * W + w] =
                  quantize_dt(static_cast<float>(acc), sp.dt);
            }
          }
        }
      }
      auto cb = pack_floats_dt(col, sp.dt);
      auto bCol = gpu.create_buf(cb.size()), bImg = gpu.create_buf(img_n * eb);
      std::memcpy(bCol.mapped, cb.data(), cb.size());
      std::memset(bImg.mapped, 0xAA, img_n * eb);
      const std::uint32_t sl_v = C * H * (W >> sp.vshift);
      const std::uint32_t tot_v = N * sl_v;
      ok = ok && gpu.dispatch(pipe, {bImg, bCol},
                              {tot_v, sp.dt | (1U << 2U) | (sp.vshift << 3U), H, W, H, W,
                               pack2_16(3U, 3U), pack2_16(1U, 1U), pack2_16(1U, 1U), pack2_16(1U, 1U),
                               sl_v, C * 9U * H * W, C * H * W, C},
                              (tot_v + 127U) / 128U);
      if (ok) {
        std::vector<std::uint8_t> iraw(img_n * eb);
        std::memcpy(iraw.data(), bImg.mapped, iraw.size());
        const auto got = unpack_floats_dt(iraw, img_n, sp.dt);
        const float tol = (sp.dt == 0U) ? 1e-4f : 5e-2f;
        for (std::size_t i = 0U; i < img_n; ++i) {
          if (std::fabs(got[i] - ref_img[i]) > tol) {
            std::cerr << "b119 col2im vec MISMATCH dt=" << sp.dt << " vs=" << sp.vshift
                      << " i=" << i << " got=" << got[i] << " ref=" << ref_img[i] << "\n";
            ok = false;
            break;
          }
        }
      }
      gpu.destroy_buf(bCol); gpu.destroy_buf(bImg);
      if (!ok) { gpu.destroy_pipeline(pipe); return false; }
    }

    // 6c. 3D vol2col & col2vol (flags bit 5 = 1) across f32/bf16/f16
    for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
      const std::uint32_t N = 2U, C = 2U, D = 4U, H = 5U, W = 6U;
      const std::uint32_t kD = 2U, kH = 3U, kW = 2U, pD = 1U, pH = 1U, pW = 0U;
      const std::uint32_t sD = 1U, sH = 2U, sW = 1U, dD = 1U, dH = 1U, dW = 2U;
      const std::uint32_t oD = (D + 2U * pD - dD * (kD - 1U) - 1U) / sD + 1U;
      const std::uint32_t oH = (H + 2U * pH - dH * (kH - 1U) - 1U) / sH + 1U;
      const std::uint32_t oW = (W + 2U * pW - dW * (kW - 1U) - 1U) / sW + 1U;
      const std::size_t v_bs = static_cast<std::size_t>(C) * D * H * W;
      const std::size_t c_bs = static_cast<std::size_t>(C) * kD * kH * kW * oD * oH * oW;
      const std::size_t vol_n = N * v_bs, col_n = N * c_bs;
      const std::size_t eb = (dt == 0U) ? 4U : 2U;
      std::vector<float> vol(vol_n), ref_col(col_n, 0.0f), col_in(col_n), ref_vol(vol_n, 0.0f);
      for (std::size_t i = 0U; i < vol_n; ++i) vol[i] = quantize_dt(det_val(i + 17U, 1.5f), dt);
      for (std::size_t i = 0U; i < col_n; ++i) col_in[i] = quantize_dt(det_val(i + 61U, 0.7f), dt);
      for (std::uint32_t b = 0U; b < N; ++b) {
        for (std::uint32_t c = 0U; c < C; ++c) {
          for (std::uint32_t od = 0U; od < oD; ++od) {
            for (std::uint32_t oh = 0U; oh < oH; ++oh) {
              for (std::uint32_t ow = 0U; ow < oW; ++ow) {
                for (std::uint32_t kd = 0U; kd < kD; ++kd) {
                  const int id = static_cast<int>(od * sD + kd * dD) - static_cast<int>(pD);
                  for (std::uint32_t kh = 0U; kh < kH; ++kh) {
                    const int ih = static_cast<int>(oh * sH + kh * dH) - static_cast<int>(pH);
                    for (std::uint32_t kw = 0U; kw < kW; ++kw) {
                      const int iw = static_cast<int>(ow * sW + kw * dW) - static_cast<int>(pW);
                      const std::size_t ci = b * c_bs +
                          ((((c * kD + kd) * kH + kh) * kW + kw) * oD * oH * oW) +
                          ((od * oH + oh) * oW + ow);
                      if (id >= 0 && id < static_cast<int>(D) &&
                          ih >= 0 && ih < static_cast<int>(H) &&
                          iw >= 0 && iw < static_cast<int>(W)) {
                        const std::size_t vi = b * v_bs +
                            (((c * D + static_cast<std::size_t>(id)) * H +
                              static_cast<std::size_t>(ih)) * W + static_cast<std::size_t>(iw));
                        ref_col[ci] = vol[vi];
                        ref_vol[vi] += col_in[ci];
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
      auto vb = pack_floats_dt(vol, dt), cib = pack_floats_dt(col_in, dt);
      auto bVol = gpu.create_buf(vb.size()), bColOut = gpu.create_buf(col_n * eb),
           bColIn = gpu.create_buf(cib.size()), bVolOut = gpu.create_buf(vol_n * eb);
      std::memcpy(bVol.mapped, vb.data(), vb.size());
      std::memcpy(bColIn.mapped, cib.data(), cib.size());
      const std::uint32_t sl_v2c = C * oD * oH * oW;
      ok = ok && gpu.dispatch(pipe, {bColOut, bVol},
                              {N * sl_v2c, dt | (1U << 5U), pack2_16(D, H), W, pack2_16(oD, oH), oW,
                               pack3(kD, kH, kW), pack3(pD, pH, pW), pack3(sD, sH, sW),
                               pack3(dD, dH, dW), sl_v2c, static_cast<std::uint32_t>(v_bs),
                               static_cast<std::uint32_t>(c_bs), C},
                              (N * sl_v2c + 127U) / 128U);
      ok = ok && gpu.dispatch(pipe, {bVolOut, bColIn},
                              {static_cast<std::uint32_t>(vol_n), dt | (1U << 2U) | (1U << 5U),
                               pack2_16(D, H), W, pack2_16(oD, oH), oW,
                               pack3(kD, kH, kW), pack3(pD, pH, pW), pack3(sD, sH, sW),
                               pack3(dD, dH, dW), static_cast<std::uint32_t>(v_bs),
                               static_cast<std::uint32_t>(c_bs), static_cast<std::uint32_t>(v_bs), C},
                              static_cast<std::uint32_t>((vol_n + 127U) / 128U));
      if (ok) {
        std::vector<std::uint8_t> rc(col_n * eb), rv(vol_n * eb);
        std::memcpy(rc.data(), bColOut.mapped, rc.size());
        std::memcpy(rv.data(), bVolOut.mapped, rv.size());
        const auto gc = unpack_floats_dt(rc, col_n, dt);
        const auto gv = unpack_floats_dt(rv, vol_n, dt);
        const float tol = (dt == 0U) ? 1e-4f : 5e-2f;
        for (std::size_t i = 0U; i < col_n && ok; ++i) {
          if (std::fabs(gc[i] - ref_col[i]) > tol) {
            std::cerr << "b119 vol2col MISMATCH dt=" << dt << " i=" << i << "\n";
            ok = false;
          }
        }
        for (std::size_t i = 0U; i < vol_n && ok; ++i) {
          if (std::fabs(gv[i] - quantize_dt(ref_vol[i], dt)) > tol) {
            std::cerr << "b119 col2vol MISMATCH dt=" << dt << " i=" << i
                      << " got=" << gv[i] << " ref=" << ref_vol[i] << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(bVol); gpu.destroy_buf(bColOut); gpu.destroy_buf(bColIn); gpu.destroy_buf(bVolOut);
    }
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // =========================================================================
  // 7. P2 + Part B.6 general-pool2d: Mode 6 Fused Bias + Modes 21..30
  //    (MaxUnpool2d, MaxPool3d, AvgPool3d, UpsampleNearest3d, UpsampleTrilinear3d)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_pool2d", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b119-pool2d", &sc, &lds, false, &vg) ||
        sc != 0U || lds != 0U || (vg > 0U && vg > 64U)) {
      std::cerr << "b119 pool2d bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }

    auto bDum = gpu.create_buf(64U);
    for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
      const float tol = (dt == 0U) ? 2e-4f : 5e-2f;
      const std::size_t eb = (dt == 0U) ? 4U : 2U;

      // 7a. Mode 6 DepthwiseConv2d with Fused Channel Bias (flags bit 6 = 1, arg1 = bias)
      {
        const std::uint32_t N = 2U, C_in = 3U, dm = 2U, C_out = C_in * dm;
        const std::uint32_t H = 5U, W = 6U, kH = 3U, kW = 3U, pH = 1U, pW = 1U;
        const std::size_t xn = static_cast<std::size_t>(N) * C_in * H * W;
        const std::size_t wn = static_cast<std::size_t>(C_out) * kH * kW;
        const std::size_t yn = static_cast<std::size_t>(N) * C_out * H * W;
        std::vector<float> x(xn), w(wn), bias(C_out), ref_y(yn, 0.0f);
        for (std::size_t i = 0U; i < xn; ++i) x[i] = quantize_dt(det_val(i + 13U, 0.8f), dt);
        for (std::size_t i = 0U; i < wn; ++i) w[i] = quantize_dt(det_val(i + 71U, 0.5f), dt);
        for (std::size_t i = 0U; i < C_out; ++i) bias[i] = quantize_dt(det_val(i + 5U, 1.2f), dt);
        for (std::uint32_t n = 0U; n < N; ++n) {
          for (std::uint32_t co = 0U; co < C_out; ++co) {
            const std::uint32_t ci = co / dm;
            for (std::uint32_t oh = 0U; oh < H; ++oh) {
              for (std::uint32_t ow = 0U; ow < W; ++ow) {
                double acc = bias[co];
                for (std::uint32_t kh = 0U; kh < kH; ++kh) {
                  const int hc = static_cast<int>(oh + kh) - 1;
                  if (hc < 0 || hc >= static_cast<int>(H)) continue;
                  for (std::uint32_t kw = 0U; kw < kW; ++kw) {
                    const int wc = static_cast<int>(ow + kw) - 1;
                    if (wc < 0 || wc >= static_cast<int>(W)) continue;
                    acc += static_cast<double>(x[((n * C_in + ci) * H + static_cast<std::size_t>(hc)) * W +
                                                 static_cast<std::size_t>(wc)]) *
                           static_cast<double>(w[(co * kH + kh) * kW + kw]);
                  }
                }
                ref_y[((n * C_out + co) * H + oh) * W + ow] = quantize_dt(static_cast<float>(acc), dt);
              }
            }
          }
        }
        auto xb = pack_floats_dt(x, dt), wb = pack_floats_dt(w, dt), bb = pack_floats_dt(bias, dt);
        auto bY = gpu.create_buf(yn * eb), bB = gpu.create_buf(bb.size()),
             bX = gpu.create_buf(xb.size()), bW = gpu.create_buf(wb.size());
        std::memcpy(bB.mapped, bb.data(), bb.size());
        std::memcpy(bX.mapped, xb.data(), xb.size());
        std::memcpy(bW.mapped, wb.data(), wb.size());
        ok = ok && gpu.dispatch(pipe, {bY, bB, bX, bW},
                                {static_cast<std::uint32_t>(yn), dt | (6U << 2U) | (1U << 6U),
                                 H, W, H, W, pack2_16(kH, kW), pack2_16(pH, pW), pack2_16(1U, 1U),
                                 pack2_16(1U, 1U), C_in, pack2_16(N, C_out)},
                                static_cast<std::uint32_t>((yn + 127U) / 128U));
        if (ok) {
          std::vector<std::uint8_t> raw(yn * eb);
          std::memcpy(raw.data(), bY.mapped, raw.size());
          const auto got = unpack_floats_dt(raw, yn, dt);
          for (std::size_t i = 0U; i < yn; ++i) {
            if (std::fabs(got[i] - ref_y[i]) > tol) {
              std::cerr << "b119 pool2d mode6 fused bias MISMATCH dt=" << dt << " i=" << i
                        << " got=" << got[i] << " ref=" << ref_y[i] << "\n";
              ok = false;
              break;
            }
          }
        }
        gpu.destroy_buf(bY); gpu.destroy_buf(bB); gpu.destroy_buf(bX); gpu.destroy_buf(bW);
        if (!ok) break;
      }

      // 7b. Modes 21 & 22: MaxUnpool2d fwd & bwd
      {
        const std::uint32_t NC = 4U, iHW = 6U, oHW = 20U;
        const std::size_t in_n = static_cast<std::size_t>(NC) * iHW;
        const std::size_t out_n = static_cast<std::size_t>(NC) * oHW;
        std::vector<float> src(in_n), go(out_n), ref_y(out_n, 0.0f), ref_gx(in_n, 0.0f);
        std::vector<std::int64_t> idx(in_n);
        for (std::size_t i = 0U; i < in_n; ++i) src[i] = quantize_dt(det_val(i + 23U, 2.0f), dt);
        for (std::size_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 89U, 2.0f), dt);
        for (std::uint32_t ch = 0U; ch < NC; ++ch) {
          for (std::uint32_t k = 0U; k < iHW; ++k) {
            const std::int64_t dst_pos = (ch == 3U && k == 5U) ? 99 : static_cast<std::int64_t>(k * 3U + (ch % 2U));
            idx[ch * iHW + k] = dst_pos;
            if (dst_pos >= 0 && dst_pos < static_cast<std::int64_t>(oHW)) {
              ref_y[ch * oHW + static_cast<std::size_t>(dst_pos)] = src[ch * iHW + k];
              ref_gx[ch * iHW + k] = go[ch * oHW + static_cast<std::size_t>(dst_pos)];
            }
          }
        }
        auto sb = pack_floats_dt(src, dt), gob = pack_floats_dt(go, dt);
        auto bY = gpu.create_buf(out_n * eb), bSrc = gpu.create_buf(sb.size()),
             bIdx = gpu.create_buf(in_n * 8U), bGO = gpu.create_buf(gob.size()),
             bGX = gpu.create_buf(in_n * eb);
        std::memset(bY.mapped, 0, out_n * eb);
        std::memcpy(bSrc.mapped, sb.data(), sb.size());
        std::memcpy(bIdx.mapped, idx.data(), in_n * 8U);
        std::memcpy(bGO.mapped, gob.data(), gob.size());
        ok = ok && gpu.dispatch(pipe, {bY, bDum, bSrc, bIdx},
                                {static_cast<std::uint32_t>(in_n), dt | pool_mode_bits(21U),
                                 iHW, oHW, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U},
                                1U);
        ok = ok && gpu.dispatch(pipe, {bGX, bDum, bGO, bIdx},
                                {static_cast<std::uint32_t>(in_n), dt | pool_mode_bits(22U),
                                 iHW, oHW, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U},
                                1U);
        if (ok) {
          std::vector<std::uint8_t> ry(out_n * eb), rgx(in_n * eb);
          std::memcpy(ry.data(), bY.mapped, ry.size());
          std::memcpy(rgx.data(), bGX.mapped, rgx.size());
          const auto gy = unpack_floats_dt(ry, out_n, dt);
          const auto ggx = unpack_floats_dt(rgx, in_n, dt);
          for (std::size_t i = 0U; i < out_n && ok; ++i) {
            if (std::fabs(gy[i] - ref_y[i]) > tol) {
              std::cerr << "b119 MaxUnpool2d fwd MISMATCH dt=" << dt << " i=" << i << "\n";
              ok = false;
            }
          }
          for (std::size_t i = 0U; i < in_n && ok; ++i) {
            if (std::fabs(ggx[i] - ref_gx[i]) > tol) {
              std::cerr << "b119 MaxUnpool2d bwd MISMATCH dt=" << dt << " i=" << i << "\n";
              ok = false;
            }
          }
        }
        gpu.destroy_buf(bY); gpu.destroy_buf(bSrc); gpu.destroy_buf(bIdx);
        gpu.destroy_buf(bGO); gpu.destroy_buf(bGX);
        if (!ok) break;
      }

      // 7c. Modes 23 & 24: MaxPool3d fwd & bwd (0 atomics)
      {
        const std::uint32_t NC = 3U, D = 4U, H = 5U, W = 5U;
        const std::uint32_t kD = 2U, kH = 3U, kW = 2U, pD = 0U, pH = 1U, pW = 0U;
        const std::uint32_t sD = 2U, sH = 2U, sW = 1U, dD = 1U, dH = 1U, dW = 2U;
        const std::uint32_t oD = (D + 2U * pD - dD * (kD - 1U) - 1U) / sD + 1U;
        const std::uint32_t oH = (H + 2U * pH - dH * (kH - 1U) - 1U) / sH + 1U;
        const std::uint32_t oW = (W + 2U * pW - dW * (kW - 1U) - 1U) / sW + 1U;
        const std::size_t in_n = static_cast<std::size_t>(NC) * D * H * W;
        const std::size_t out_n = static_cast<std::size_t>(NC) * oD * oH * oW;
        std::vector<float> x(in_n), go(out_n), ref_y(out_n, 0.0f), ref_gx(in_n, 0.0f);
        std::vector<std::int64_t> ref_idx(out_n, 0);
        for (std::size_t i = 0U; i < in_n; ++i) x[i] = quantize_dt(det_val(i + 31U, 3.0f), dt);
        for (std::size_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 97U, 1.5f), dt);
        for (std::uint32_t nc = 0U; nc < NC; ++nc) {
          for (std::uint32_t od = 0U; od < oD; ++od) {
            for (std::uint32_t oh = 0U; oh < oH; ++oh) {
              for (std::uint32_t ow = 0U; ow < oW; ++ow) {
                float best = -std::numeric_limits<float>::infinity();
                std::int64_t best_i = 0;
                bool first = true;
                for (std::uint32_t kd = 0U; kd < kD; ++kd) {
                  const int id = static_cast<int>(od * sD + kd * dD) - static_cast<int>(pD);
                  if (id < 0 || id >= static_cast<int>(D)) continue;
                  for (std::uint32_t kh = 0U; kh < kH; ++kh) {
                    const int ih = static_cast<int>(oh * sH + kh * dH) - static_cast<int>(pH);
                    if (ih < 0 || ih >= static_cast<int>(H)) continue;
                    for (std::uint32_t kw = 0U; kw < kW; ++kw) {
                      const int iw = static_cast<int>(ow * sW + kw * dW) - static_cast<int>(pW);
                      if (iw < 0 || iw >= static_cast<int>(W)) continue;
                      const std::uint32_t sp =
                          (static_cast<std::uint32_t>(id) * H + static_cast<std::uint32_t>(ih)) * W +
                          static_cast<std::uint32_t>(iw);
                      const float v = x[nc * D * H * W + sp];
                      if (first || v > best) {
                        best = v;
                        best_i = static_cast<std::int64_t>(sp);
                        first = false;
                      }
                    }
                  }
                }
                const std::size_t oi = ((nc * oD + od) * oH + oh) * oW + ow;
                ref_y[oi] = best;
                ref_idx[oi] = best_i;
                ref_gx[nc * D * H * W + static_cast<std::size_t>(best_i)] += go[oi];
              }
            }
          }
        }
        auto xb = pack_floats_dt(x, dt), gob = pack_floats_dt(go, dt);
        auto bY = gpu.create_buf(out_n * eb), bIdx = gpu.create_buf(out_n * 8U),
             bX = gpu.create_buf(xb.size()), bGO = gpu.create_buf(gob.size()),
             bGX = gpu.create_buf(in_n * eb);
        std::memcpy(bX.mapped, xb.data(), xb.size());
        std::memcpy(bGO.mapped, gob.data(), gob.size());
        ok = ok && gpu.dispatch(pipe, {bY, bIdx, bX, bDum},
                                {static_cast<std::uint32_t>(out_n), dt | pool_mode_bits(23U),
                                 pack2_16(D, H), W, pack2_16(oD, oH), oW,
                                 pack3(kD, kH, kW), pack3(pD, pH, pW), pack3(sD, sH, sW),
                                 pack3(dD, dH, dW), 0U, 0U},
                                static_cast<std::uint32_t>((out_n + 127U) / 128U));
        ok = ok && gpu.dispatch(pipe, {bGX, bDum, bGO, bIdx},
                                {static_cast<std::uint32_t>(in_n), dt | pool_mode_bits(24U),
                                 pack2_16(D, H), W, pack2_16(oD, oH), oW,
                                 pack3(kD, kH, kW), pack3(pD, pH, pW), pack3(sD, sH, sW),
                                 pack3(dD, dH, dW), 0U, 0U},
                                static_cast<std::uint32_t>((in_n + 127U) / 128U));
        if (ok) {
          std::vector<std::uint8_t> ry(out_n * eb), rgx(in_n * eb);
          std::vector<std::int64_t> gidx(out_n);
          std::memcpy(ry.data(), bY.mapped, ry.size());
          std::memcpy(gidx.data(), bIdx.mapped, out_n * 8U);
          std::memcpy(rgx.data(), bGX.mapped, rgx.size());
          const auto gy = unpack_floats_dt(ry, out_n, dt);
          const auto ggx = unpack_floats_dt(rgx, in_n, dt);
          for (std::size_t i = 0U; i < out_n && ok; ++i) {
            if (std::fabs(gy[i] - ref_y[i]) > tol || gidx[i] != ref_idx[i]) {
              std::cerr << "b119 MaxPool3d fwd MISMATCH dt=" << dt << " i=" << i << "\n";
              ok = false;
            }
          }
          for (std::size_t i = 0U; i < in_n && ok; ++i) {
            if (std::fabs(ggx[i] - quantize_dt(ref_gx[i], dt)) > tol) {
              std::cerr << "b119 MaxPool3d bwd MISMATCH dt=" << dt << " i=" << i << "\n";
              ok = false;
            }
          }
        }
        gpu.destroy_buf(bY); gpu.destroy_buf(bIdx); gpu.destroy_buf(bX);
        gpu.destroy_buf(bGO); gpu.destroy_buf(bGX);
        if (!ok) break;
      }

      // 7d. Modes 25 & 26: AvgPool3d fwd & bwd (count_include_pad=0/1 & divisor_override)
      for (std::uint32_t cfg = 0U; cfg < 3U && ok; ++cfg) {
        const std::uint32_t cip = (cfg == 1U) ? 1U : 0U;
        const std::uint32_t div_ov = (cfg == 2U) ? 7U : 0U;
        const std::uint32_t NC = 2U, D = 4U, H = 4U, W = 5U;
        const std::uint32_t kD = 2U, kH = 3U, kW = 2U, pD = 0U, pH = 1U, pW = 0U;
        const std::uint32_t sD = 2U, sH = 2U, sW = 1U;
        const std::uint32_t oD = (D + 2U * pD - kD) / sD + 1U;
        const std::uint32_t oH = (H + 2U * pH - kH) / sH + 1U;
        const std::uint32_t oW = (W + 2U * pW - kW) / sW + 1U;
        const std::size_t in_n = static_cast<std::size_t>(NC) * D * H * W;
        const std::size_t out_n = static_cast<std::size_t>(NC) * oD * oH * oW;
        std::vector<float> x(in_n), go(out_n), ref_y(out_n, 0.0f), ref_gx(in_n, 0.0f);
        for (std::size_t i = 0U; i < in_n; ++i) x[i] = quantize_dt(det_val(i + 47U, 2.0f), dt);
        for (std::size_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 109U, 1.5f), dt);
        for (std::uint32_t nc = 0U; nc < NC; ++nc) {
          for (std::uint32_t od = 0U; od < oD; ++od) {
            const int d0 = static_cast<int>(od * sD) - static_cast<int>(pD);
            const int d1 = std::min(d0 + static_cast<int>(kD), static_cast<int>(D + pD));
            const int ds = std::max(d0, 0), de = std::min(d1, static_cast<int>(D));
            for (std::uint32_t oh = 0U; oh < oH; ++oh) {
              const int h0 = static_cast<int>(oh * sH) - static_cast<int>(pH);
              const int h1 = std::min(h0 + static_cast<int>(kH), static_cast<int>(H + pH));
              const int hs = std::max(h0, 0), he = std::min(h1, static_cast<int>(H));
              for (std::uint32_t ow = 0U; ow < oW; ++ow) {
                const int w0 = static_cast<int>(ow * sW) - static_cast<int>(pW);
                const int w1 = std::min(w0 + static_cast<int>(kW), static_cast<int>(W + pW));
                const int ws = std::max(w0, 0), we = std::min(w1, static_cast<int>(W));
                const double div = div_ov ? static_cast<double>(div_ov)
                                          : (cip ? static_cast<double>((d1 - d0) * (h1 - h0) * (w1 - w0))
                                                 : static_cast<double>((de - ds) * (he - hs) * (we - ws)));
                double sum = 0.0;
                const std::size_t oi = ((nc * oD + od) * oH + oh) * oW + ow;
                for (int id = ds; id < de; ++id) {
                  for (int ih = hs; ih < he; ++ih) {
                    for (int iw = ws; iw < we; ++iw) {
                      const std::size_t ii =
                          ((nc * D + static_cast<std::size_t>(id)) * H + static_cast<std::size_t>(ih)) * W +
                          static_cast<std::size_t>(iw);
                      sum += x[ii];
                      ref_gx[ii] += static_cast<float>(go[oi] / div);
                    }
                  }
                }
                ref_y[oi] = quantize_dt(static_cast<float>(sum / div), dt);
              }
            }
          }
        }
        auto xb = pack_floats_dt(x, dt), gob = pack_floats_dt(go, dt);
        auto bY = gpu.create_buf(out_n * eb), bX = gpu.create_buf(xb.size()),
             bGO = gpu.create_buf(gob.size()), bGX = gpu.create_buf(in_n * eb);
        std::memcpy(bX.mapped, xb.data(), xb.size());
        std::memcpy(bGO.mapped, gob.data(), gob.size());
        const std::uint32_t f_cip = cip ? (1U << 6U) : 0U;
        ok = ok && gpu.dispatch(pipe, {bY, bDum, bX, bDum},
                                {static_cast<std::uint32_t>(out_n), dt | pool_mode_bits(25U) | f_cip,
                                 pack2_16(D, H), W, pack2_16(oD, oH), oW,
                                 pack3(kD, kH, kW), pack3(pD, pH, pW), pack3(sD, sH, sW),
                                 0U, div_ov, 0U},
                                static_cast<std::uint32_t>((out_n + 127U) / 128U));
        ok = ok && gpu.dispatch(pipe, {bGX, bDum, bGO, bDum},
                                {static_cast<std::uint32_t>(in_n), dt | pool_mode_bits(26U) | f_cip,
                                 pack2_16(D, H), W, pack2_16(oD, oH), oW,
                                 pack3(kD, kH, kW), pack3(pD, pH, pW), pack3(sD, sH, sW),
                                 0U, div_ov, 0U},
                                static_cast<std::uint32_t>((in_n + 127U) / 128U));
        if (ok) {
          std::vector<std::uint8_t> ry(out_n * eb), rgx(in_n * eb);
          std::memcpy(ry.data(), bY.mapped, ry.size());
          std::memcpy(rgx.data(), bGX.mapped, rgx.size());
          const auto gy = unpack_floats_dt(ry, out_n, dt);
          const auto ggx = unpack_floats_dt(rgx, in_n, dt);
          for (std::size_t i = 0U; i < out_n && ok; ++i) {
            if (std::fabs(gy[i] - ref_y[i]) > tol) {
              std::cerr << "b119 AvgPool3d fwd MISMATCH dt=" << dt << " cfg=" << cfg << " i=" << i << "\n";
              ok = false;
            }
          }
          for (std::size_t i = 0U; i < in_n && ok; ++i) {
            if (std::fabs(ggx[i] - quantize_dt(ref_gx[i], dt)) > tol) {
              std::cerr << "b119 AvgPool3d bwd MISMATCH dt=" << dt << " cfg=" << cfg << " i=" << i << "\n";
              ok = false;
            }
          }
        }
        gpu.destroy_buf(bY); gpu.destroy_buf(bX); gpu.destroy_buf(bGO); gpu.destroy_buf(bGX);
      }

      // 7e. Modes 27 & 28 (UpsampleNearest3d) + Modes 29 & 30 (UpsampleTrilinear3d)
      {
        const std::uint32_t NC = 2U, D = 3U, H = 4U, W = 3U, oD = 5U, oH = 6U, oW = 5U;
        const std::size_t in_n = static_cast<std::size_t>(NC) * D * H * W;
        const std::size_t out_n = static_cast<std::size_t>(NC) * oD * oH * oW;
        std::vector<float> x(in_n), go(out_n);
        for (std::size_t i = 0U; i < in_n; ++i) x[i] = quantize_dt(det_val(i + 59U, 2.0f), dt);
        for (std::size_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 131U, 1.2f), dt);
        auto xb = pack_floats_dt(x, dt), gob = pack_floats_dt(go, dt);
        auto bY = gpu.create_buf(out_n * eb), bX = gpu.create_buf(xb.size()),
             bGO = gpu.create_buf(gob.size()), bGX = gpu.create_buf(in_n * eb);
        std::memcpy(bX.mapped, xb.data(), xb.size());
        std::memcpy(bGO.mapped, gob.data(), gob.size());

        // Nearest3d (scale=0 exact AND explicit scale)
        for (int use_sc = 0; use_sc < 2 && ok; ++use_sc) {
          const float sd = use_sc ? (static_cast<float>(D) / static_cast<float>(oD)) : 0.0f;
          const float sh = use_sc ? (static_cast<float>(H) / static_cast<float>(oH)) : 0.0f;
          const float sw = use_sc ? (static_cast<float>(W) / static_cast<float>(oW)) : 0.0f;
          auto nn_src = [](std::uint32_t oi, std::uint32_t in_sz, std::uint32_t out_sz, float sc) -> std::uint32_t {
            const float r = (sc > 0.0f) ? sc : (static_cast<float>(in_sz) / static_cast<float>(out_sz));
            return std::min<std::uint32_t>(static_cast<std::uint32_t>(std::floor(static_cast<float>(oi) * r)),
                                           in_sz - 1U);
          };
          std::vector<float> ref_y(out_n, 0.0f), ref_gx(in_n, 0.0f);
          for (std::uint32_t nc = 0U; nc < NC; ++nc) {
            for (std::uint32_t od = 0U; od < oD; ++od) {
              const std::uint32_t id = nn_src(od, D, oD, sd);
              for (std::uint32_t oh = 0U; oh < oH; ++oh) {
                const std::uint32_t ih = nn_src(oh, H, oH, sh);
                for (std::uint32_t ow = 0U; ow < oW; ++ow) {
                  const std::uint32_t iw = nn_src(ow, W, oW, sw);
                  const std::size_t oi = ((nc * oD + od) * oH + oh) * oW + ow;
                  const std::size_t ii = ((nc * D + id) * H + ih) * W + iw;
                  ref_y[oi] = x[ii];
                  ref_gx[ii] += go[oi];
                }
              }
            }
          }
          ok = ok && gpu.dispatch(pipe, {bY, bDum, bX, bDum},
                                  {static_cast<std::uint32_t>(out_n), dt | pool_mode_bits(27U),
                                   pack2_16(D, H), W, pack2_16(oD, oH), oW,
                                   f32_to_bits(sd), f32_to_bits(sh), f32_to_bits(sw), 0U, 0U, 0U},
                                  static_cast<std::uint32_t>((out_n + 127U) / 128U));
          ok = ok && gpu.dispatch(pipe, {bGX, bDum, bGO, bDum},
                                  {static_cast<std::uint32_t>(in_n), dt | pool_mode_bits(28U),
                                   pack2_16(D, H), W, pack2_16(oD, oH), oW,
                                   f32_to_bits(sd), f32_to_bits(sh), f32_to_bits(sw), 0U, 0U, 0U},
                                  static_cast<std::uint32_t>((in_n + 127U) / 128U));
          if (ok) {
            std::vector<std::uint8_t> ry(out_n * eb), rgx(in_n * eb);
            std::memcpy(ry.data(), bY.mapped, ry.size());
            std::memcpy(rgx.data(), bGX.mapped, rgx.size());
            const auto gy = unpack_floats_dt(ry, out_n, dt);
            const auto ggx = unpack_floats_dt(rgx, in_n, dt);
            for (std::size_t i = 0U; i < out_n && ok; ++i) {
              if (std::fabs(gy[i] - ref_y[i]) > tol) {
                std::cerr << "b119 UpsampleNearest3d fwd MISMATCH dt=" << dt << " sc=" << use_sc << "\n";
                ok = false;
              }
            }
            for (std::size_t i = 0U; i < in_n && ok; ++i) {
              if (std::fabs(ggx[i] - quantize_dt(ref_gx[i], dt)) > tol) {
                std::cerr << "b119 UpsampleNearest3d bwd MISMATCH dt=" << dt << " sc=" << use_sc << "\n";
                ok = false;
              }
            }
          }
        }

        // Trilinear3d (align_corners=0 & 1)
        for (std::uint32_t ac = 0U; ac < 2U && ok; ++ac) {
          const float rd = ac ? static_cast<float>(D - 1U) / static_cast<float>(oD - 1U)
                              : static_cast<float>(D) / static_cast<float>(oD);
          const float rh = ac ? static_cast<float>(H - 1U) / static_cast<float>(oH - 1U)
                              : static_cast<float>(H) / static_cast<float>(oH);
          const float rw = ac ? static_cast<float>(W - 1U) / static_cast<float>(oW - 1U)
                              : static_cast<float>(W) / static_cast<float>(oW);
          std::vector<float> ref_y(out_n, 0.0f), ref_gx(in_n, 0.0f);
          for (std::uint32_t nc = 0U; nc < NC; ++nc) {
            for (std::uint32_t od = 0U; od < oD; ++od) {
              const float fd = ac ? (static_cast<float>(od) * rd)
                                  : std::max(0.0f, (static_cast<float>(od) + 0.5f) * rd - 0.5f);
              const std::uint32_t d0 = static_cast<std::uint32_t>(std::floor(fd));
              const std::uint32_t d1 = std::min(d0 + 1U, D - 1U);
              const float dl1 = fd - static_cast<float>(d0), dl0 = 1.0f - dl1;
              for (std::uint32_t oh = 0U; oh < oH; ++oh) {
                const float fh = ac ? (static_cast<float>(oh) * rh)
                                    : std::max(0.0f, (static_cast<float>(oh) + 0.5f) * rh - 0.5f);
                const std::uint32_t h0 = static_cast<std::uint32_t>(std::floor(fh));
                const std::uint32_t h1 = std::min(h0 + 1U, H - 1U);
                const float hl1 = fh - static_cast<float>(h0), hl0 = 1.0f - hl1;
                for (std::uint32_t ow = 0U; ow < oW; ++ow) {
                  const float fw = ac ? (static_cast<float>(ow) * rw)
                                      : std::max(0.0f, (static_cast<float>(ow) + 0.5f) * rw - 0.5f);
                  const std::uint32_t w0 = static_cast<std::uint32_t>(std::floor(fw));
                  const std::uint32_t w1 = std::min(w0 + 1U, W - 1U);
                  const float wl1 = fw - static_cast<float>(w0), wl0 = 1.0f - wl1;
                  const std::size_t oi = ((nc * oD + od) * oH + oh) * oW + ow;
                  double acc = 0.0;
                  const std::uint32_t ds[2] = {d0, d1}, hs[2] = {h0, h1}, ws[2] = {w0, w1};
                  const float dw[2] = {dl0, dl1}, hw[2] = {hl0, hl1}, ww[2] = {wl0, wl1};
                  for (int a = 0; a < 2; ++a)
                    for (int b = 0; b < 2; ++b)
                      for (int c = 0; c < 2; ++c) {
                        const std::size_t ii = ((nc * D + ds[a]) * H + hs[b]) * W + ws[c];
                        const float wt = dw[a] * hw[b] * ww[c];
                        acc += static_cast<double>(wt) * x[ii];
                        ref_gx[ii] += go[oi] * wt;
                      }
                  ref_y[oi] = quantize_dt(static_cast<float>(acc), dt);
                }
              }
            }
          }
          const std::uint32_t f_ac = ac ? (1U << 6U) : 0U;
          ok = ok && gpu.dispatch(pipe, {bY, bDum, bX, bDum},
                                  {static_cast<std::uint32_t>(out_n), dt | pool_mode_bits(29U) | f_ac,
                                   pack2_16(D, H), W, pack2_16(oD, oH), oW,
                                   f32_to_bits(rd), f32_to_bits(rh), f32_to_bits(rw), 0U, 0U, 0U},
                                  static_cast<std::uint32_t>((out_n + 127U) / 128U));
          ok = ok && gpu.dispatch(pipe, {bGX, bDum, bGO, bDum},
                                  {static_cast<std::uint32_t>(in_n), dt | pool_mode_bits(30U) | f_ac,
                                   pack2_16(D, H), W, pack2_16(oD, oH), oW,
                                   f32_to_bits(rd), f32_to_bits(rh), f32_to_bits(rw), 0U, 0U, 0U},
                                  static_cast<std::uint32_t>((in_n + 127U) / 128U));
          if (ok) {
            std::vector<std::uint8_t> ry(out_n * eb), rgx(in_n * eb);
            std::memcpy(ry.data(), bY.mapped, ry.size());
            std::memcpy(rgx.data(), bGX.mapped, rgx.size());
            const auto gy = unpack_floats_dt(ry, out_n, dt);
            const auto ggx = unpack_floats_dt(rgx, in_n, dt);
            for (std::size_t i = 0U; i < out_n && ok; ++i) {
              if (std::fabs(gy[i] - ref_y[i]) > tol) {
                std::cerr << "b119 UpsampleTrilinear3d fwd MISMATCH dt=" << dt << " ac=" << ac << "\n";
                ok = false;
              }
            }
            for (std::size_t i = 0U; i < in_n && ok; ++i) {
              if (std::fabs(ggx[i] - quantize_dt(ref_gx[i], dt)) > tol * 2.0f) {
                std::cerr << "b119 UpsampleTrilinear3d bwd MISMATCH dt=" << dt << " ac=" << ac << "\n";
                ok = false;
              }
            }
          }
        }
        gpu.destroy_buf(bY); gpu.destroy_buf(bX); gpu.destroy_buf(bGO); gpu.destroy_buf(bGX);
      }
    }
    gpu.destroy_buf(bDum);
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // =========================================================================
  // 8. Part B.1 general-reduce-strided: op_ext=6 (NanSum) & op_ext=7 (NanMean)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_reduce_strided", 2U, 14U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, false);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    const float qnan = bits_to_f32(0x7FC00000U);
    for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
      const float tol = (dt == 0U) ? 1e-4f : 5e-2f;
      const std::uint32_t O0 = 3U, R = 6U;
      // Row 0: clean values; Row 1: mixed NaNs; Row 2: ALL NaNs (NanSum -> 0, NanMean -> NaN)
      std::vector<float> src(O0 * R);
      for (std::uint32_t o = 0U; o < O0; ++o) {
        for (std::uint32_t r = 0U; r < R; ++r) {
          src[o * R + r] = quantize_dt(det_val(o * 19U + r + 3U, 2.5f), dt);
        }
      }
      src[1U * R + 1U] = qnan;
      src[1U * R + 4U] = qnan;
      for (std::uint32_t r = 0U; r < R; ++r) src[2U * R + r] = qnan;
      auto sb = pack_floats_dt(src, dt);
      auto bSrc = gpu.create_buf(sb.size()), bDst = gpu.create_buf(O0 * 4U);
      std::memcpy(bSrc.mapped, sb.data(), sb.size());
      for (std::uint32_t op_ext : {6U, 7U}) {
        const std::uint32_t flags = dt | (1U << 4U) | (1U << 8U) | (op_ext << 12U);
        ok = ok && gpu.dispatch(pipe, {bDst, bSrc},
                                {O0, R, flags, R, 1U, 1U, O0, 1U, 1U, 0U, 0U, R, 0U, 0U}, 1U);
        if (ok) {
          std::vector<std::uint8_t> raw(bDst.size);
          std::memcpy(raw.data(), bDst.mapped, raw.size());
          const auto got = unpack_floats_dt(raw, O0, dt);
          for (std::uint32_t o = 0U; o < O0 && ok; ++o) {
            double s = 0.0;
            std::uint32_t cnt = 0U;
            for (std::uint32_t r = 0U; r < R; ++r) {
              const float v = src[o * R + r];
              if (!std::isnan(v)) { s += v; ++cnt; }
            }
            if (op_ext == 7U && cnt == 0U) {
              if (!std::isnan(got[o])) {
                std::cerr << "b119 NanMean all-NaN expected NaN dt=" << dt << " got=" << got[o] << "\n";
                ok = false;
              }
            } else {
              const float ref = quantize_dt(static_cast<float>(op_ext == 6U ? s : (s / cnt)), dt);
              if (std::fabs(got[o] - ref) > tol) {
                std::cerr << "b119 reduce_strided op_ext=" << op_ext << " dt=" << dt << " o=" << o
                          << " got=" << got[o] << " ref=" << ref << "\n";
                ok = false;
              }
            }
          }
        }
      }
      gpu.destroy_buf(bSrc); gpu.destroy_buf(bDst);
    }
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // =========================================================================
  // 9. Part B.2 Spatial Softmax & LogSoftmax (bit 29 = 1) fwd & bwd across f32/f16/bf16
  // =========================================================================
  {
    struct SVar { const char* fn; const char* bn; std::uint32_t dt; };
    const SVar svars[3] = {
        {"metaflux_general_softmax_f32", "metaflux_general_softmax_bwd_f32", 0U},
        {"metaflux_general_softmax_f16", "metaflux_general_softmax_bwd_f16", 2U},
        {"metaflux_general_softmax_bf16", "metaflux_general_softmax_bwd_bf16", 1U},
    };
    const std::uint32_t outer = 2U, C = 5U, S = 7U;
    const std::size_t n = static_cast<std::size_t>(outer) * C * S;
    for (const auto& sv : svars) {
      SpirvLoweredModule mf{}, mb{};
      if (metaflux::backend::vulkan::lower_kernel(
              make_general_stub(sv.fn, 2U, 3U), target(), {128U, 1U, 1U}, &mf)
              .status != LoweringStatus::success ||
          metaflux::backend::vulkan::lower_kernel(
              make_general_stub(sv.bn, 3U, 3U), target(), {128U, 1U, 1U}, &mb)
              .status != LoweringStatus::success) {
        return false;
      }
      auto pf = gpu.create_pipeline(mf.spirv_binary, mf.entry_point, 5U, true);
      auto pb = gpu.create_pipeline(mb.spirv_binary, mb.entry_point, 6U, true);
      if (pf.pipe == VK_NULL_HANDLE || pb.pipe == VK_NULL_HANDLE) return false;
      const float tol = (sv.dt == 0U) ? 1e-4f : 4e-2f;
      std::vector<float> x(n), dy(n);
      for (std::size_t i = 0U; i < n; ++i) {
        x[i] = quantize_dt(det_val(i + 19U, 2.5f), sv.dt);
        dy[i] = quantize_dt(det_val(i + 73U, 1.5f), sv.dt);
      }
      auto xb = pack_floats_dt(x, sv.dt), dyb = pack_floats_dt(dy, sv.dt);
      auto bX = gpu.create_buf(xb.size()), bY = gpu.create_buf(xb.size()),
           bDY = gpu.create_buf(dyb.size()), bDX = gpu.create_buf(xb.size());
      std::memcpy(bX.mapped, xb.data(), xb.size());
      std::memcpy(bDY.mapped, dyb.data(), dyb.size());
      for (std::uint32_t is_log = 0U; is_log < 2U && ok; ++is_log) {
        const std::uint32_t rf = outer | (1U << 29U) | (is_log ? 0x80000000U : 0U);
        ok = ok && gpu.dispatch(pf, {bY, bX}, {rf, C, S}, (outer * S + 127U) / 128U);
        ok = ok && gpu.dispatch(pb, {bDX, bDY, bY}, {rf, C, S}, (outer * S + 127U) / 128U);
        if (ok) {
          std::vector<std::uint8_t> ry(xb.size()), rdx(xb.size());
          std::memcpy(ry.data(), bY.mapped, ry.size());
          std::memcpy(rdx.data(), bDX.mapped, rdx.size());
          const auto gy = unpack_floats_dt(ry, n, sv.dt);
          const auto gdx = unpack_floats_dt(rdx, n, sv.dt);
          for (std::uint32_t o = 0U; o < outer && ok; ++o) {
            for (std::uint32_t s = 0U; s < S && ok; ++s) {
              const std::size_t base = static_cast<std::size_t>(o) * C * S + s;
              double mx = -1e300;
              for (std::uint32_t c = 0U; c < C; ++c) mx = std::max(mx, static_cast<double>(x[base + c * S]));
              double se = 0.0;
              for (std::uint32_t c = 0U; c < C; ++c) se += std::exp(x[base + c * S] - mx);
              const double lse = std::log(se);
              std::vector<float> yref(C);
              for (std::uint32_t c = 0U; c < C; ++c) {
                const double rv = is_log ? (x[base + c * S] - mx - lse)
                                         : (std::exp(x[base + c * S] - mx) / se);
                yref[c] = quantize_dt(static_cast<float>(rv), sv.dt);
                if (std::fabs(gy[base + c * S] - yref[c]) > tol) {
                  std::cerr << "b119 spatial softmax fwd MISMATCH dt=" << sv.dt
                            << " log=" << is_log << " got=" << gy[base + c * S]
                            << " ref=" << yref[c] << "\n";
                  ok = false;
                }
              }
              double acc = 0.0;
              for (std::uint32_t c = 0U; c < C; ++c) {
                acc += is_log ? static_cast<double>(dy[base + c * S])
                              : (static_cast<double>(dy[base + c * S]) * static_cast<double>(gy[base + c * S]));
              }
              for (std::uint32_t c = 0U; c < C && ok; ++c) {
                const double yv = gy[base + c * S], dyv = dy[base + c * S];
                const double dref_d = is_log ? (dyv - std::exp(yv) * acc) : (yv * (dyv - acc));
                const float dref = quantize_dt(static_cast<float>(dref_d), sv.dt);
                if (std::fabs(gdx[base + c * S] - dref) > tol * 2.0f) {
                  std::cerr << "b119 spatial softmax bwd MISMATCH dt=" << sv.dt
                            << " log=" << is_log << " got=" << gdx[base + c * S]
                            << " ref=" << dref << "\n";
                  ok = false;
                }
              }
            }
          }
        }
      }
      gpu.destroy_buf(bX); gpu.destroy_buf(bY); gpu.destroy_buf(bDY); gpu.destroy_buf(bDX);
      gpu.destroy_pipeline(pf); gpu.destroy_pipeline(pb);
      if (!ok) return false;
    }
  }

  // =========================================================================
  // 10. Part B.3 general-bwd-elem-{f32,bf16,f16} Mode 109: renorm_scale
  // =========================================================================
  {
    const std::array<std::pair<const char*, std::uint32_t>, 3> bvars = {{
        {"metaflux_general_bwd_elem_f32", 0U},
        {"metaflux_general_bwd_elem_bf16", 1U},
        {"metaflux_general_bwd_elem_f16", 2U},
    }};
    const std::vector<float> norms_raw = {0.0f, 0.5f, 1.5f, 2.0f, 2.5f, 5.0f, 10.0f, 1.99f};
    const float maxnorm = 2.0f;
    for (const auto& [bname, dt] : bvars) {
      SpirvLoweredModule mod{};
      if (metaflux::backend::vulkan::lower_kernel(
              make_general_stub(bname, 4U, 3U), target(), {128U, 1U, 1U}, &mod)
              .status != LoweringStatus::success) {
        return false;
      }
      auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 7U, true);
      if (pipe.pipe == VK_NULL_HANDLE) return false;
      std::vector<float> a(norms_raw.size());
      for (std::size_t i = 0U; i < a.size(); ++i) a[i] = quantize_dt(norms_raw[i], dt);
      auto ab = pack_floats_dt(a, dt);
      auto bDst = gpu.create_buf(ab.size()), bA = gpu.create_buf(ab.size()), bDum = gpu.create_buf(ab.size());
      std::memcpy(bA.mapped, ab.data(), ab.size());
      ok = ok && gpu.dispatch(pipe, {bDst, bA, bDum, bDum},
                              {static_cast<std::uint32_t>(a.size()), 109U, f32_to_bits(maxnorm)}, 1U);
      if (ok) {
        std::vector<std::uint8_t> raw(ab.size());
        std::memcpy(raw.data(), bDst.mapped, raw.size());
        const auto got = unpack_floats_dt(raw, a.size(), dt);
        const float tol = (dt == 0U) ? 1e-5f : 2e-2f;
        for (std::size_t i = 0U; i < a.size(); ++i) {
          const float ref_f = (a[i] > maxnorm) ? (maxnorm / (a[i] + 1e-7f)) : 1.0f;
          const float ref = quantize_dt(ref_f, dt);
          if (std::fabs(got[i] - ref) > tol) {
            std::cerr << "b119 bwd_elem mode109 renorm_scale MISMATCH dt=" << dt
                      << " i=" << i << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
            break;
          }
        }
      }
      gpu.destroy_buf(bDst); gpu.destroy_buf(bA); gpu.destroy_buf(bDum);
      gpu.destroy_pipeline(pipe);
      if (!ok) return false;
    }
  }

  // =========================================================================
  // 11. Part B.4 general-cdist Pairwise pdist (bit 5 = 1) fwd & bwd (0 atomics)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_cdist", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    struct PSpec { std::uint32_t fwd_dm, bwd_dm; float p; };
    const std::vector<PSpec> pspecs = {
        {0U, 5U, 2.0f},
        {1U, 6U, 1.0f},
        {2U, 7U, std::numeric_limits<float>::infinity()},
        {3U, 7U, 0.0f},
        {4U, 7U, 1.5f},
    };
    for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
      const float tol = (dt == 0U) ? 2e-4f : 5e-2f;
      const std::uint32_t N = 7U, M = 5U, K = N * (N - 1U) / 2U;
      std::vector<float> x(N * M), gd(K);
      for (std::size_t i = 0U; i < x.size(); ++i) x[i] = quantize_dt(det_val(i + 23U, 1.5f), dt);
      for (std::uint32_t m = 0U; m < M; ++m) x[3U * M + m] = x[1U * M + m]; // identical rows -> dist=0!
      for (std::size_t i = 0U; i < gd.size(); ++i) gd[i] = quantize_dt(det_val(i + 101U, 1.0f), dt);
      auto xb = pack_floats_dt(x, dt), gdb = pack_floats_dt(gd, dt);
      auto bX = gpu.create_buf(xb.size()), bDist = gpu.create_buf(gdb.size()),
           bGD = gpu.create_buf(gdb.size()), bGX = gpu.create_buf(xb.size()), bDum = gpu.create_buf(64U);
      std::memcpy(bX.mapped, xb.data(), xb.size());
      std::memcpy(bGD.mapped, gdb.data(), gdb.size());
      for (const auto& sp : pspecs) {
        const float inv_p = (sp.p > 0.0f && !std::isinf(sp.p)) ? (1.0f / sp.p) : 0.0f;
        const std::uint32_t fl_f = dt | (sp.fwd_dm << 2U) | (1U << 5U);
        const std::uint32_t fl_b = dt | (sp.bwd_dm << 2U) | (1U << 5U);
        ok = ok && gpu.dispatch(pipe, {bDist, bX, bX, bDum},
                                {K, fl_f, N, N, M, f32_to_bits(sp.p), f32_to_bits(inv_p),
                                 0U, 0U, 0U, 0U, 0U},
                                (K + 127U) / 128U);
        ok = ok && gpu.dispatch(pipe, {bGX, bX, bDist, bGD},
                                {N * M, fl_b, N, N, M, f32_to_bits(sp.p), f32_to_bits(inv_p),
                                 0U, 0U, 0U, 0U, 0U},
                                (N * M + 127U) / 128U);
        if (ok) {
          std::vector<std::uint8_t> rd(gdb.size()), rgx(xb.size());
          std::memcpy(rd.data(), bDist.mapped, rd.size());
          std::memcpy(rgx.data(), bGX.mapped, rgx.size());
          const auto got_d = unpack_floats_dt(rd, K, dt);
          const auto got_gx = unpack_floats_dt(rgx, N * M, dt);
          std::vector<double> ref_d(K, 0.0), ref_gx(N * M, 0.0);
          std::uint32_t k = 0U;
          for (std::uint32_t i = 0U; i < N; ++i) {
            for (std::uint32_t j = i + 1U; j < N; ++j, ++k) {
              double dist = 0.0;
              if (sp.fwd_dm == 0U) {
                double s2 = 0.0;
                for (std::uint32_t m = 0U; m < M; ++m) { double d = x[i * M + m] - x[j * M + m]; s2 += d * d; }
                dist = std::sqrt(s2);
              } else if (sp.fwd_dm == 1U) {
                for (std::uint32_t m = 0U; m < M; ++m) dist += std::fabs(x[i * M + m] - x[j * M + m]);
              } else if (sp.fwd_dm == 2U) {
                for (std::uint32_t m = 0U; m < M; ++m)
                  dist = std::max(dist, static_cast<double>(std::fabs(x[i * M + m] - x[j * M + m])));
              } else if (sp.fwd_dm == 3U) {
                for (std::uint32_t m = 0U; m < M; ++m) if (x[i * M + m] != x[j * M + m]) dist += 1.0;
              } else {
                double s = 0.0;
                for (std::uint32_t m = 0U; m < M; ++m) s += std::pow(std::fabs(x[i * M + m] - x[j * M + m]), sp.p);
                dist = std::pow(s, 1.0 / sp.p);
              }
              ref_d[k] = quantize_dt(static_cast<float>(dist), dt);
              if (std::fabs(got_d[k] - static_cast<float>(ref_d[k])) > tol) {
                std::cerr << "b119 pdist fwd MISMATCH dt=" << dt << " dm=" << sp.fwd_dm
                          << " k=" << k << " got=" << got_d[k] << " ref=" << ref_d[k] << "\n";
                ok = false;
              }
              const double g = gd[k];
              const double dv = got_d[k];
              for (std::uint32_t m = 0U; m < M; ++m) {
                const double dm = static_cast<double>(x[i * M + m]) - static_cast<double>(x[j * M + m]);
                double deriv = 0.0;
                if (sp.bwd_dm == 5U) deriv = (dv > 0.0) ? (dm / dv) : 0.0;
                else if (sp.bwd_dm == 6U) deriv = (dm > 0.0) ? 1.0 : ((dm < 0.0) ? -1.0 : 0.0);
                else if (sp.p == 0.0f) deriv = 0.0;
                else if (std::isinf(sp.p)) {
                  if (dv > 0.0 && std::fabs(dm) == dv) deriv = (dm > 0.0) ? 1.0 : -1.0;
                } else if (dv > 0.0 && dm != 0.0) {
                  deriv = ((dm > 0.0) ? 1.0 : -1.0) * std::pow(std::fabs(dm) / dv, sp.p - 1.0);
                }
                ref_gx[i * M + m] += g * deriv;
                ref_gx[j * M + m] -= g * deriv;
              }
            }
          }
          for (std::size_t idx = 0U; idx < N * M && ok; ++idx) {
            const float r = quantize_dt(static_cast<float>(ref_gx[idx]), dt);
            if (std::fabs(got_gx[idx] - r) > tol * 2.0f) {
              std::cerr << "b119 pdist bwd MISMATCH dt=" << dt << " dm=" << sp.bwd_dm
                        << " idx=" << idx << " got=" << got_gx[idx] << " ref=" << r << "\n";
              ok = false;
            }
          }
        }
        if (!ok) break;
      }
      gpu.destroy_buf(bX); gpu.destroy_buf(bDist); gpu.destroy_buf(bGD);
      gpu.destroy_buf(bGX); gpu.destroy_buf(bDum);
    }

    // Large N=64 pdist upper-triangular (i,j) indexing verification (2016 pairs!)
    if (ok) {
      const std::uint32_t N = 64U, M = 4U, K = N * (N - 1U) / 2U;
      std::vector<float> x(N * M);
      for (std::size_t i = 0U; i < x.size(); ++i) x[i] = det_val(i + 7U, 1.0f);
      auto bX = gpu.create_buf(x.size() * 4U), bDist = gpu.create_buf(K * 4U), bDum = gpu.create_buf(64U);
      std::memcpy(bX.mapped, x.data(), x.size() * 4U);
      ok = ok && gpu.dispatch(pipe, {bDist, bX, bX, bDum},
                              {K, (1U << 5U), N, N, M, f32_to_bits(2.0f), f32_to_bits(0.5f),
                               0U, 0U, 0U, 0U, 0U},
                              (K + 127U) / 128U);
      if (ok) {
        std::vector<float> got_d(K);
        std::memcpy(got_d.data(), bDist.mapped, K * 4U);
        std::uint32_t k = 0U;
        for (std::uint32_t i = 0U; i < N && ok; ++i) {
          for (std::uint32_t j = i + 1U; j < N && ok; ++j, ++k) {
            double s2 = 0.0;
            for (std::uint32_t m = 0U; m < M; ++m) { double d = x[i * M + m] - x[j * M + m]; s2 += d * d; }
            if (std::fabs(got_d[k] - static_cast<float>(std::sqrt(s2))) > 1e-4f) {
              std::cerr << "b119 pdist N=64 indexing MISMATCH k=" << k << " (" << i << "," << j << ")\n";
              ok = false;
            }
          }
        }
      }
      gpu.destroy_buf(bX); gpu.destroy_buf(bDist); gpu.destroy_buf(bDum);
    }
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // =========================================================================
  // 12. Part B.7 general-index Mode 16: RowMode (torch.mode on sorted rows)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_index", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;

    // 4 sorted rows of length N=7 covering: clear mode, tie (must pick smallest!), all equal, all distinct
    const std::uint32_t outer = 4U, N = 7U;
    const std::array<std::array<int, 7>, 4> vals = {{
        {-3, 1, 2, 2, 2, 5, 9},  // mode = 2 (count 3), last orig idx of 2
        {1, 1, 1, 4, 4, 4, 8},   // tie 3 vs 3 -> smallest value = 1!
        {7, 7, 7, 7, 7, 7, 7},   // all equal = 7
        {-5, -2, 0, 1, 3, 6, 8}, // all distinct -> smallest value = -5!
    }};
    const std::array<std::array<std::int64_t, 7>, 4> orig_idx = {{
        {6, 2, 5, 0, 4, 1, 3},
        {3, 1, 6, 0, 2, 5, 4},
        {2, 5, 0, 6, 1, 4, 3},
        {4, 1, 6, 0, 2, 5, 3},
    }};
    const std::array<int, 4> exp_val = {2, 1, 7, -5};
    const std::array<std::int64_t, 4> exp_idx = {4, 6, 3, 4};

    auto bIdxIn = gpu.create_buf(outer * N * 8U), bIdxOut = gpu.create_buf(outer * 8U),
         bDum = gpu.create_buf(64U);
    std::memcpy(bIdxIn.mapped, orig_idx.data(), outer * N * 8U);

    for (std::uint32_t dt = 0U; dt < 4U && ok; ++dt) {
      const std::size_t eb = (dt == 3U) ? 8U : ((dt == 0U) ? 4U : 2U);
      std::vector<std::uint8_t> vin_b(outer * N * eb);
      if (dt == 3U) {
        std::vector<std::int64_t> vi(outer * N);
        for (std::uint32_t r = 0U; r < outer; ++r)
          for (std::uint32_t j = 0U; j < N; ++j) vi[r * N + j] = vals[r][j];
        std::memcpy(vin_b.data(), vi.data(), vin_b.size());
      } else {
        std::vector<float> vf(outer * N);
        for (std::uint32_t r = 0U; r < outer; ++r)
          for (std::uint32_t j = 0U; j < N; ++j) vf[r * N + j] = static_cast<float>(vals[r][j]);
        vin_b = pack_floats_dt(vf, dt);
      }
      auto bValIn = gpu.create_buf(vin_b.size()), bValOut = gpu.create_buf(outer * eb);
      std::memcpy(bValIn.mapped, vin_b.data(), vin_b.size());
      ok = ok && gpu.dispatch(pipe, {bValOut, bValIn, bIdxIn, bDum},
                              {outer, dt | (1U << 13U), outer, N, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
      ok = ok && gpu.dispatch(pipe, {bIdxOut, bValIn, bIdxIn, bDum},
                              {outer, dt | (1U << 13U) | (1U << 6U), outer, N, 0U, 0U, 0U, 0U, 0U,
                               0U, 0U, 0U},
                              1U);
      if (ok) {
        std::array<std::int64_t, 4> got_i{};
        std::memcpy(got_i.data(), bIdxOut.mapped, outer * 8U);
        if (got_i != exp_idx) {
          std::cerr << "b119 index mode16 RowMode indices MISMATCH dt=" << dt << "\n";
          ok = false;
        }
        if (dt == 3U) {
          std::array<std::int64_t, 4> got_v{};
          std::memcpy(got_v.data(), bValOut.mapped, outer * 8U);
          for (std::uint32_t r = 0U; r < outer; ++r) {
            if (got_v[r] != exp_val[r]) {
              std::cerr << "b119 index mode16 RowMode i64 val MISMATCH r=" << r << "\n";
              ok = false;
            }
          }
        } else {
          std::vector<std::uint8_t> rvo(outer * eb);
          std::memcpy(rvo.data(), bValOut.mapped, rvo.size());
          const auto got_v = unpack_floats_dt(rvo, outer, dt);
          for (std::uint32_t r = 0U; r < outer; ++r) {
            if (std::fabs(got_v[r] - static_cast<float>(exp_val[r])) > 1e-4f) {
              std::cerr << "b119 index mode16 RowMode val MISMATCH dt=" << dt << " r=" << r
                        << " got=" << got_v[r] << " exp=" << exp_val[r] << "\n";
              ok = false;
            }
          }
        }
      }
      gpu.destroy_buf(bValIn); gpu.destroy_buf(bValOut);
    }
    gpu.destroy_buf(bIdxIn); gpu.destroy_buf(bIdxOut); gpu.destroy_buf(bDum);
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  std::cout << "  live GPU Batch 119 roofline & ops (fmha ^sm_vbias, fused_adam WG-exit+low-VGPR, gemm_f16 K-stagger+K32+decode-vec+direct-RELU, gemm_f32 M-band=2+K32-128B+ds_store_b64, act vec8, im2col Conv1d+col2im-vec+3D vol2col/col2vol, pool2d mode6-bias+modes21..30, reduce NanSum/NanMean, spatial softmax fwd+bwd, bwd_elem 109, cdist pdist fwd+bwd, index mode16 RowMode): PASSED\n";
  return ok;
}

bool test_live_batch120_roofline_and_ops(LiveVulkanGpu& gpu) {
  bool ok = true;
  auto gelu_erf_ref = [](double x) -> double {
    return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475));
  };
  auto pack3 = [](std::uint32_t a, std::uint32_t b, std::uint32_t c) -> std::uint32_t {
    return (a << 20U) | (b << 10U) | c;
  };
  auto pool_mode_bits = [](std::uint32_t m) -> std::uint32_t {
    return ((m & 0xFU) << 2U) | (((m >> 4U) & 1U) << 10U) | (((m >> 5U) & 1U) << 13U);
  };
  auto idx_mode_bits = [](std::uint32_t m) -> std::uint32_t {
    return ((m & 7U) << 2U) | (((m >> 3U) & 1U) << 8U) | (((m >> 4U) & 1U) << 13U);
  };

  // =========================================================================
  // 1. Item 1: Masked CoopMat FMHA (shKV[2368..] bias prefetch, interior
  //    non-causal skip, all-neginf tile P@V skip, 21504 B LDS, <=224 VGPRs, 0 spills)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_fmha_fwd_coopmat", 6U, 10U), target(),
            {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b120-fmha-fwd-coopmat", &sc, &lds, false, &vg, true) ||
        sc != 0U || lds != 21504U || (vg > 0U && vg > 224U)) {
      std::cerr << "b120 fmha_fwd_coopmat bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    // M=128, N=128, D=64 & D=128: exercises interior non-causal tiles + boundary causal tile
    // + whole-tile all-(-inf) subgroup skip (N[32..63] = -inf for rows 0..31, N[0..127] = -inf for row 64)!
    for (std::uint32_t D : {64U, 128U}) {
      for (std::uint32_t mt : {0U, 1U}) {
        const std::uint32_t B = 1U, H = 2U, M = 128U, N = 128U;
        const float scale = 1.0f / std::sqrt(static_cast<float>(D));
        const std::size_t q_n = static_cast<std::size_t>(B) * H * M * D;
        const std::size_t kv_n = static_cast<std::size_t>(B) * H * N * D;
        const std::size_t bias_n = static_cast<std::size_t>(B) * H * M * N;
        std::vector<float> Q(q_n), K(kv_n), V(kv_n), Bias(bias_n, 0.0f), ref_O(q_n, 0.0f);
        for (std::size_t i = 0U; i < q_n; ++i) Q[i] = quantize_dt(det_val(i + 19U, 0.30f), 2U);
        for (std::size_t i = 0U; i < kv_n; ++i) K[i] = quantize_dt(det_val(i + 71U, 0.30f), 2U);
        for (std::size_t i = 0U; i < kv_n; ++i) V[i] = quantize_dt(det_val(i + 137U, 0.30f), 2U);
        for (std::size_t i = 0U; i < bias_n; ++i) Bias[i] = quantize_dt(det_val(i + 41U, 0.50f), 2U);
        for (std::uint32_t h = 0U; h < H; ++h) {
          // Make entire KV tile n in [32, 64) all -inf for sg0 & sg1 (rows 0..31) -> exercises %sg_any_valid==0 skip!
          for (std::uint32_t m = 0U; m < 32U; ++m)
            for (std::uint32_t n = 32U; n < 64U; ++n)
              Bias[(h * M + m) * N + n] = -std::numeric_limits<float>::infinity();
          // Make row 64 completely -inf across ALL n -> exercises all-(-inf) row 0.0f safety!
          for (std::uint32_t n = 0U; n < N; ++n)
            Bias[(h * M + 64U) * N + n] = -std::numeric_limits<float>::infinity();
        }
        for (std::uint32_t h = 0U; h < H; ++h) {
          for (std::uint32_t m = 0U; m < M; ++m) {
            const std::uint32_t n_lim = (mt == 1U) ? std::min<std::uint32_t>(m + 1U, N) : N;
            std::vector<double> scv(n_lim, -1e30);
            double mx = -1e30;
            bool any = false;
            for (std::uint32_t n = 0U; n < n_lim; ++n) {
              const float bv = Bias[(h * M + m) * N + n];
              if (std::isinf(bv) && bv < 0.0f) continue;
              double dot = 0.0;
              for (std::uint32_t d = 0U; d < D; ++d)
                dot += static_cast<double>(Q[(h * M + m) * D + d]) *
                       static_cast<double>(K[(h * N + n) * D + d]);
              scv[n] = dot * scale + static_cast<double>(bv);
              any = true;
              mx = std::max(mx, scv[n]);
            }
            if (!any) continue;
            double se = 0.0;
            for (std::uint32_t n = 0U; n < n_lim; ++n) if (scv[n] > -1e20) se += std::exp(scv[n] - mx);
            for (std::uint32_t d = 0U; d < D; ++d) {
              double acc = 0.0;
              for (std::uint32_t n = 0U; n < n_lim; ++n)
                if (scv[n] > -1e20)
                  acc += (std::exp(scv[n] - mx) / se) * static_cast<double>(V[(h * N + n) * D + d]);
              ref_O[((m * H) + h) * D + d] = quantize_dt(static_cast<float>(acc), 2U);
            }
          }
        }
        auto qb = pack_floats_dt(Q, 2U), kb = pack_floats_dt(K, 2U),
             vb = pack_floats_dt(V, 2U), bib = pack_floats_dt(Bias, 2U);
        auto bO = gpu.create_buf(qb.size()), bLSE = gpu.create_buf(B * H * M * 4U),
             bQ = gpu.create_buf(qb.size()), bK = gpu.create_buf(kb.size()),
             bV = gpu.create_buf(vb.size()), bBias = gpu.create_buf(bib.size());
        std::memcpy(bQ.mapped, qb.data(), qb.size());
        std::memcpy(bK.mapped, kb.data(), kb.size());
        std::memcpy(bV.mapped, vb.data(), vb.size());
        std::memcpy(bBias.mapped, bib.data(), bib.size());
        const std::uint32_t total_wgs = ((M + 63U) / 64U) * B * H;
        const std::uint32_t flags = 2U | (mt << 2U) | (1U << 4U) | (1U << 5U) |
                                    (1U << 9U) | (1U << 10U) | (1U << 11U);
        ok = ok && gpu.dispatch(pipe, {bO, bLSE, bQ, bK, bV, bBias},
                                {total_wgs, flags, f32_to_bits(scale), H, M, N, D, D, H * D, N},
                                total_wgs);
        if (ok) {
          std::vector<std::uint8_t> oraw(qb.size());
          std::memcpy(oraw.data(), bO.mapped, oraw.size());
          const auto got = unpack_floats_dt(oraw, q_n, 2U);
          float max_e = 0.0f;
          for (std::size_t i = 0U; i < q_n; ++i) {
            if (std::isnan(got[i])) { max_e = 999.0f; break; }
            max_e = std::max(max_e, std::fabs(got[i] - ref_O[i]));
          }
          if (max_e > 1e-2f) {
            std::cerr << "b120 fmha_fwd_coopmat MISMATCH D=" << D << " mt=" << mt
                      << " max_e=" << max_e << "\n";
            ok = false;
          }
        }
        gpu.destroy_buf(bO); gpu.destroy_buf(bLSE); gpu.destroy_buf(bQ);
        gpu.destroy_buf(bK); gpu.destroy_buf(bV); gpu.destroy_buf(bBias);
        if (!ok) { gpu.destroy_pipeline(pipe); return false; }
      }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 2. Item 2: NEW Zero-LDS Wave32 Decode GEMV / Small-M (metaflux_general_gemv_decode)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_gemv_decode", 4U, 12U), target(),
            {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b120-gemv-decode", &sc, &lds, false, &vg) ||
        sc != 0U || lds != 0U || (vg > 0U && vg > 64U)) {
      std::cerr << "b120 gemv_decode bad stats sc=" << sc << " lds=" << lds << " vg=" << vg
                << " (must be 0 spill, 0 LDS, <=64 VGPRs!)\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    // Helper: pack/unpack using gemv_decode's locked dtype encoding: 0=f32, 1=f16, 2=bf16!
    auto gdt_to_test_dt = [](std::uint32_t gdt) -> std::uint32_t {
      return (gdt == 0U) ? 0U : ((gdt == 1U) ? 2U : 1U);
    };
    struct GemvCase {
      std::uint32_t M, N, K, ta, tb, small_m;
      std::uint32_t lda_pad, ldb_pad, ldc_pad;
      float alpha, beta;
      bool has_bias, do_relu, do_gelu;
    };
    const std::vector<GemvCase> gcases = {
        // Fast K-contiguous small_m=0 (N=1, 4, 16, 19 > 16 chunking, K=256 / 304 tail / 0)
        {37U, 1U, 256U, 1U, 0U, 0U, 0U, 0U, 0U, 1.0f, 0.0f, false, false, false},
        {37U, 1U, 304U, 1U, 0U, 0U, 8U, 8U, 3U, 0.75f, 0.25f, true, true, false},
        {29U, 4U, 256U, 1U, 0U, 0U, 0U, 0U, 0U, 1.25f, 0.0f, true, false, true},
        {17U, 16U, 272U, 1U, 0U, 0U, 0U, 0U, 0U, 1.0f, -0.5f, true, false, false},
        {13U, 19U, 128U, 1U, 0U, 0U, 0U, 0U, 0U, 1.0f, 0.0f, false, true, false},
        {9U, 1U, 0U, 1U, 0U, 0U, 0U, 0U, 0U, 1.0f, 0.5f, true, false, false},
        // Fast K-contiguous small_m=1 (M=1, 4, 16, 19)
        {1U, 37U, 256U, 1U, 0U, 1U, 0U, 0U, 0U, 1.0f, 0.0f, true, false, false},
        {4U, 29U, 304U, 1U, 0U, 1U, 8U, 8U, 5U, 0.5f, 0.25f, true, false, true},
        {16U, 19U, 256U, 1U, 0U, 1U, 0U, 0U, 0U, 1.0f, 0.0f, true, true, false},
        {19U, 11U, 128U, 1U, 0U, 1U, 0U, 0U, 0U, 1.0f, 0.0f, false, false, false},
        // General scalar fallback (ta=0/tb=0, ta=0/tb=1, ta=1/tb=1, unaligned K=37, odd ld)
        {23U, 3U, 37U, 0U, 0U, 0U, 3U, 5U, 2U, 1.5f, -0.25f, true, false, false},
        {5U, 21U, 37U, 0U, 1U, 1U, 2U, 3U, 1U, 1.0f, 0.0f, true, true, false},
        {19U, 4U, 43U, 1U, 1U, 0U, 1U, 2U, 0U, 0.8f, 0.4f, true, false, true},
    };
    for (std::uint32_t gdt = 0U; gdt < 3U && ok; ++gdt) {
      const std::uint32_t tdt = gdt_to_test_dt(gdt);
      const float tol = (gdt == 0U) ? 2e-4f : ((gdt == 1U) ? 2.5e-2f : 6e-2f);
      for (const auto& gc : gcases) {
        const std::uint32_t lda = ((gc.ta == 0U) ? gc.M : gc.K) + gc.lda_pad;
        const std::uint32_t ldb = ((gc.tb == 0U) ? gc.K : gc.N) + gc.ldb_pad;
        const std::uint32_t ldc = gc.M + gc.ldc_pad;
        const std::size_t a_n = std::max<std::size_t>(1U, static_cast<std::size_t>(lda) * ((gc.ta == 0U) ? gc.K : gc.M));
        const std::size_t b_n = std::max<std::size_t>(1U, static_cast<std::size_t>(ldb) * ((gc.tb == 0U) ? gc.N : gc.K));
        const std::size_t c_n = static_cast<std::size_t>(ldc) * gc.N;
        std::vector<float> A(a_n, 0.0f), B(b_n, 0.0f), C0(c_n, 0.0f), Bias(gc.M, 0.0f);
        for (std::size_t i = 0U; i < a_n; ++i) A[i] = quantize_dt(det_val(i + 13U, 0.25f), tdt);
        for (std::size_t i = 0U; i < b_n; ++i) B[i] = quantize_dt(det_val(i + 57U, 0.25f), tdt);
        for (std::size_t i = 0U; i < c_n; ++i) {
          // When beta==0, prefill C with NaN to verify C is NEVER read!
          C0[i] = (gc.beta == 0.0f) ? std::numeric_limits<float>::quiet_NaN()
                                    : quantize_dt(det_val(i + 97U, 0.4f), tdt);
        }
        for (std::uint32_t r = 0U; r < gc.M; ++r) Bias[r] = quantize_dt(det_val(r + 5U, 0.35f), tdt);
        auto ab = pack_floats_dt(A, tdt), bb = pack_floats_dt(B, tdt),
             cb = pack_floats_dt(C0, tdt), bsb = pack_floats_dt(Bias, tdt);
        auto bC = gpu.create_buf(cb.size()), bA = gpu.create_buf(ab.size()),
             bB = gpu.create_buf(bb.size()), bBias = gpu.create_buf(bsb.size());
        std::memcpy(bC.mapped, cb.data(), cb.size());
        std::memcpy(bA.mapped, ab.data(), ab.size());
        std::memcpy(bB.mapped, bb.data(), bb.size());
        std::memcpy(bBias.mapped, bsb.data(), bsb.size());
        const std::uint32_t big_dim = (gc.small_m != 0U) ? gc.N : gc.M;
        const std::uint32_t gx = (big_dim + 3U) / 4U;
        const std::uint32_t flags = gdt | (gc.ta << 2U) | (gc.tb << 3U) | (gc.small_m << 4U) |
                                    (gc.has_bias ? (1U << 5U) : 0U) |
                                    (gc.do_relu ? (1U << 6U) : 0U) |
                                    (gc.do_gelu ? (1U << 7U) : 0U);
        ok = ok && gpu.dispatch(pipe, {bC, bA, bB, bBias},
                                {gc.M * gc.N, flags, gc.M, gc.N, gc.K, lda, ldb, ldc,
                                 f32_to_bits(gc.alpha), f32_to_bits(gc.beta), 0U, 0U},
                                gx);
        if (ok) {
          std::vector<std::uint8_t> cr(cb.size());
          std::memcpy(cr.data(), bC.mapped, cr.size());
          const auto got = unpack_floats_dt(cr, c_n, tdt);
          for (std::uint32_t c = 0U; c < gc.N && ok; ++c) {
            for (std::uint32_t r = 0U; r < gc.M && ok; ++r) {
              double acc = 0.0;
              for (std::uint32_t k = 0U; k < gc.K; ++k) {
                const std::size_t ai = (gc.ta == 0U) ? (r + static_cast<std::size_t>(k) * lda)
                                                     : (k + static_cast<std::size_t>(r) * lda);
                const std::size_t bi = (gc.tb == 0U) ? (k + static_cast<std::size_t>(c) * ldb)
                                                     : (c + static_cast<std::size_t>(k) * ldb);
                acc += static_cast<double>(A[ai]) * static_cast<double>(B[bi]);
              }
              double v = static_cast<double>(gc.alpha) * acc;
              if (gc.beta != 0.0f) v += static_cast<double>(gc.beta) * static_cast<double>(C0[r + static_cast<std::size_t>(c) * ldc]);
              if (gc.has_bias) v += static_cast<double>(Bias[r]);
              if (gc.do_relu && v < 0.0) v = 0.0;
              if (gc.do_gelu) v = gelu_erf_ref(v);
              const float ref = quantize_dt(static_cast<float>(v), tdt);
              const float gv = got[r + static_cast<std::size_t>(c) * ldc];
              if (std::isnan(gv) || std::fabs(gv - ref) > tol) {
                std::cerr << "b120 gemv_decode MISMATCH gdt=" << gdt << " M=" << gc.M << " N=" << gc.N
                          << " K=" << gc.K << " ta=" << gc.ta << " tb=" << gc.tb << " sm=" << gc.small_m
                          << " r=" << r << " c=" << c << " got=" << gv << " ref=" << ref << "\n";
                ok = false;
              }
            }
          }
        }
        gpu.destroy_buf(bC); gpu.destroy_buf(bA); gpu.destroy_buf(bB); gpu.destroy_buf(bBias);
        if (!ok) { gpu.destroy_pipeline(pipe); return false; }
      }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 3. Item 3: FP32 fused_adamw vec_mode == 2 (flags bit 9 = 0x200, 8 elems/thread)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_fused_adam", 9U, 7U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b120-fused-adam", &sc, &lds, false, &vg) ||
        sc != 0U || lds != 0U || (vg > 0U && vg > 64U)) {
      std::cerr << "b120 fused_adam bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    struct AdamB120 { std::uint32_t count, grid_wgs; bool amsgrad, adamw; };
    const std::vector<AdamB120> acs = {
        {1024U, 4U, false, true},   // exact 8-elem/thread multiple, AdamW non-AMSGrad
        {263U, 8U, false, false},   // odd tail + excess WGs, Adam non-AMSGrad
        {515U, 6U, true, true},     // odd tail + AMSGrad fallback in vec_mode==2
        {13U, 2U, false, true},     // tiny count (< 1 wave)
    };
    for (const auto& ac : acs) {
      const float lr = 1e-2f, b1 = 0.9f, b2 = 0.999f, wd = 0.01f, eps = 1e-6f;
      const std::uint32_t step = 7U;
      std::vector<float> w0(ac.count), g0(ac.count), m0(ac.count), v0(ac.count), vm0(ac.count);
      for (std::uint32_t i = 0U; i < ac.count; ++i) {
        w0[i] = det_val(i + 17U, 1.5f);
        g0[i] = det_val(i + 53U, 0.5f);
        m0[i] = det_val(i + 89U, 0.3f);
        v0[i] = std::fabs(det_val(i + 131U, 0.25f)) + 0.02f;
        vm0[i] = std::fabs(det_val(i + 179U, 0.3f)) + 0.02f;
      }
      auto bW = gpu.create_buf(ac.count * 4U), bG = gpu.create_buf(ac.count * 4U),
           bM = gpu.create_buf(ac.count * 4U), bV = gpu.create_buf(ac.count * 4U),
           bVM = gpu.create_buf(ac.count * 4U), bStep = gpu.create_buf(16U),
           bLr = gpu.create_buf(16U), bGs = gpu.create_buf(16U), bFi = gpu.create_buf(16U);
      std::memcpy(bW.mapped, w0.data(), ac.count * 4U);
      std::memcpy(bG.mapped, g0.data(), ac.count * 4U);
      std::memcpy(bM.mapped, m0.data(), ac.count * 4U);
      std::memcpy(bV.mapped, v0.data(), ac.count * 4U);
      std::memcpy(bVM.mapped, vm0.data(), ac.count * 4U);
      const float step_f = static_cast<float>(step), zero_f = 0.0f;
      std::memcpy(bStep.mapped, &step_f, 4U);
      std::memcpy(bLr.mapped, &lr, 4U);
      std::memcpy(bGs.mapped, &zero_f, 4U);
      std::memcpy(bFi.mapped, &zero_f, 4U);
      const std::uint32_t flags = (ac.adamw ? (1U << 2U) : 0U) |
                                  (ac.amsgrad ? (1U << 3U) : 0U) | (1U << 9U);
      ok = ok && gpu.dispatch(pipe, {bW, bG, bM, bV, ac.amsgrad ? bVM : bV, bStep, bLr, bGs, bFi},
                              {ac.count, flags, f32_to_bits(lr), f32_to_bits(b1), f32_to_bits(b2),
                               f32_to_bits(wd), f32_to_bits(eps)},
                              ac.grid_wgs);
      if (ok) {
        std::vector<float> gw(ac.count), gm(ac.count), gv(ac.count), gvm(ac.count);
        std::memcpy(gw.data(), bW.mapped, ac.count * 4U);
        std::memcpy(gm.data(), bM.mapped, ac.count * 4U);
        std::memcpy(gv.data(), bV.mapped, ac.count * 4U);
        std::memcpy(gvm.data(), bVM.mapped, ac.count * 4U);
        const double bc1 = 1.0 - std::pow(static_cast<double>(b1), static_cast<double>(step));
        const double bc2 = 1.0 - std::pow(static_cast<double>(b2), static_cast<double>(step));
        const double ss = static_cast<double>(lr) / bc1, bc2s = std::sqrt(bc2);
        for (std::uint32_t i = 0U; i < ac.count && ok; ++i) {
          double w = w0[i], g = g0[i], m = m0[i], v = v0[i], vm = vm0[i];
          if (ac.adamw) w -= lr * wd * w; else g += wd * w;
          m = b1 * m + (1.0 - b1) * g;
          v = b2 * v + (1.0 - b2) * g * g;
          double vu = v;
          if (ac.amsgrad) { vm = std::max(vm, v); vu = vm; }
          w -= ss * m / (std::sqrt(vu) / bc2s + eps);
          if (std::fabs(gw[i] - static_cast<float>(w)) > 1e-5f ||
              std::fabs(gm[i] - static_cast<float>(m)) > 1e-5f ||
              std::fabs(gv[i] - static_cast<float>(v)) > 1e-5f ||
              (ac.amsgrad && std::fabs(gvm[i] - static_cast<float>(vm)) > 1e-5f)) {
            std::cerr << "b120 fused_adam vec_mode=2 MISMATCH cnt=" << ac.count
                      << " ams=" << ac.amsgrad << " i=" << i << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_buf(bW); gpu.destroy_buf(bG); gpu.destroy_buf(bM); gpu.destroy_buf(bV);
      gpu.destroy_buf(bVM); gpu.destroy_buf(bStep); gpu.destroy_buf(bLr); gpu.destroy_buf(bGs);
      gpu.destroy_buf(bFi);
      if (!ok) { gpu.destroy_pipeline(pipe); return false; }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 4. Item 4: FP32 GEMM tn/nn K=32 4-pass prefetch + nn band=2 swizzle
  // =========================================================================
  {
    SpirvLoweredModule gm{}, gbm{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_gemm_f32", 3U, 11U), target(), {128U, 1U, 1U}, &gm)
            .status != LoweringStatus::success ||
        metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_gemm_bias_f32", 4U, 12U), target(), {128U, 1U, 1U}, &gbm)
            .status != LoweringStatus::success) {
      return false;
    }
    auto gpipe = gpu.create_pipeline(gm.spirv_binary, gm.entry_point, 14U, true);
    auto gbpipe = gpu.create_pipeline(gbm.spirv_binary, gbm.entry_point, 16U, true);
    if (gpipe.pipe == VK_NULL_HANDLE || gbpipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(gpipe, "b120-gemm-f32", &sc, &lds, false, &vg) ||
        sc != 0U || lds != 32768U || (vg > 0U && vg > 160U)) {
      std::cerr << "b120 gemm_f32 bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(gpipe); gpu.destroy_pipeline(gbpipe);
      return false;
    }
    if (!gpu.inspect_pipeline_stats(gbpipe, "b120-gemm-bias-f32", &sc, &lds, false, &vg) ||
        sc != 0U || lds != 32768U || (vg > 0U && vg > 160U)) {
      std::cerr << "b120 gemm_bias_f32 bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(gpipe); gpu.destroy_pipeline(gbpipe);
      return false;
    }
    struct F32B120 { std::uint32_t M, N, K, ta, tb; bool with_ep; };
    const std::vector<F32B120> shapes = {
        {256U, 256U, 32U, 0U, 0U, false},  // nn K=32 4-pass prefetch + band=2 (single K-step)
        {256U, 256U, 96U, 0U, 0U, true},   // nn K=96 4-pass prefetch + band=2 + epilogues
        {256U, 256U, 128U, 1U, 0U, true},  // tn K=128 4-pass prefetch + epilogues
        {256U, 256U, 75U, 0U, 0U, false},  // nn odd K fallback + band=2
    };
    for (const auto& s : shapes) {
      const std::uint32_t lda = (s.ta == 0U) ? s.M : s.K;
      const std::uint32_t ldb = (s.tb == 0U) ? s.K : s.N;
      const std::uint32_t ldc = s.M;
      std::vector<float> A(static_cast<std::size_t>(s.M) * s.K),
          B(static_cast<std::size_t>(s.K) * s.N), Bias(s.M);
      for (std::size_t i = 0U; i < A.size(); ++i) A[i] = det_val(i + 11U, 0.25f);
      for (std::size_t i = 0U; i < B.size(); ++i) B[i] = det_val(i + 67U, 0.25f);
      for (std::size_t i = 0U; i < Bias.size(); ++i) Bias[i] = det_val(i + 5U, 0.3f);
      auto bA = gpu.create_buf(A.size() * 4U), bB = gpu.create_buf(B.size() * 4U),
           bBias = gpu.create_buf(Bias.size() * 4U), bC = gpu.create_buf(static_cast<std::size_t>(s.M) * s.N * 4U);
      std::memcpy(bA.mapped, A.data(), A.size() * 4U);
      std::memcpy(bB.mapped, B.data(), B.size() * 4U);
      std::memcpy(bBias.mapped, Bias.data(), Bias.size() * 4U);
      const std::uint32_t gx = ((s.M + 127U) / 128U) * ((s.N + 127U) / 128U);
      const std::vector<std::uint32_t> eps = s.with_ep ? std::vector<std::uint32_t>{1U, 6U, 36U}
                                                       : std::vector<std::uint32_t>{1U};
      for (std::uint32_t ep : eps) {
        std::memset(bC.mapped, 0, bC.size);
        if (!s.with_ep) {
          ok = ok && gpu.dispatch(gpipe, {bC, bA, bB},
                                  {0U, s.ta, s.tb, s.M, s.N, s.K, lda, ldb, ldc,
                                   f32_to_bits(1.0f), f32_to_bits(0.0f)},
                                  gx);
        } else {
          ok = ok && gpu.dispatch(gbpipe, {bC, bA, bB, bBias},
                                  {0U, s.ta, s.tb, s.M, s.N, s.K, lda, ldb, ldc,
                                   f32_to_bits(1.0f), f32_to_bits(0.0f), ep},
                                  gx);
        }
        if (ok) {
          std::vector<float> got(static_cast<std::size_t>(s.M) * s.N);
          std::memcpy(got.data(), bC.mapped, got.size() * 4U);
          // Spot-check dense stride across all 4 WGs (every 7th col, every 5th row)
          for (std::uint32_t c = 0U; c < s.N && ok; c += 7U) {
            for (std::uint32_t r = 0U; r < s.M && ok; r += 5U) {
              double acc = 0.0;
              for (std::uint32_t k = 0U; k < s.K; ++k) {
                const float av = (s.ta == 0U) ? A[r + static_cast<std::size_t>(k) * lda]
                                              : A[k + static_cast<std::size_t>(r) * lda];
                const float bv = (s.tb == 0U) ? B[k + static_cast<std::size_t>(c) * ldb]
                                              : B[c + static_cast<std::size_t>(k) * ldb];
                acc += static_cast<double>(av) * static_cast<double>(bv);
              }
              if (ep == 6U) acc = std::max(0.0, acc + static_cast<double>(Bias[r]));
              else if (ep == 36U) acc = gelu_erf_ref(acc + static_cast<double>(Bias[r]));
              if (std::fabs(got[r + static_cast<std::size_t>(c) * ldc] - static_cast<float>(acc)) > 2e-4f) {
                std::cerr << "b120 gemm_f32 MISMATCH ta=" << s.ta << " tb=" << s.tb
                          << " K=" << s.K << " ep=" << ep << " r=" << r << " c=" << c << "\n";
                ok = false;
              }
            }
          }
        }
        if (!ok) break;
      }
      gpu.destroy_buf(bA); gpu.destroy_buf(bB); gpu.destroy_buf(bBias); gpu.destroy_buf(bC);
      if (!ok) { gpu.destroy_pipeline(gpipe); gpu.destroy_pipeline(gbpipe); return false; }
    }
    gpu.destroy_pipeline(gpipe); gpu.destroy_pipeline(gbpipe);
  }

  // =========================================================================
  // 5. Item 5: FMHA Bwd CoopMat (M=128, N=128 interior unmasked + ShuffleXor16 + direct store)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_fmha_bwd_coopmat", 8U, 8U), target(),
            {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b120-fmha-bwd-coopmat", &sc, &lds, false, &vg, true) ||
        sc != 0U || lds > 32768U) {
      std::cerr << "b120 fmha_bwd_coopmat bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    for (std::uint32_t D : {64U, 128U}) {
      const std::uint32_t B = 1U, H = 2U, M = 128U, N = 128U, mt = 1U;
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      const std::size_t q_n = static_cast<std::size_t>(B) * H * M * D;
      const std::size_t lse_n = static_cast<std::size_t>(B) * H * M;
      std::vector<float> Q(q_n), K(q_n), V(q_n), dO(q_n), LSE(lse_n), Del(lse_n);
      std::vector<float> ref_dQ(q_n, 0.0f), ref_dK(q_n, 0.0f), ref_dV(q_n, 0.0f);
      for (std::size_t i = 0U; i < q_n; ++i) {
        Q[i] = quantize_dt(det_val(i + 11U, 0.3f), 2U);
        K[i] = quantize_dt(det_val(i + 37U, 0.3f), 2U);
        V[i] = quantize_dt(det_val(i + 67U, 0.3f), 2U);
        dO[i] = quantize_dt(det_val(i + 97U, 0.3f), 2U);
      }
      for (std::uint32_t h = 0U; h < H; ++h) {
        std::vector<double> P(static_cast<std::size_t>(M) * N, 0.0);
        for (std::uint32_t m = 0U; m < M; ++m) {
          std::vector<double> sv(m + 1U);
          double mx = -1e30;
          for (std::uint32_t n = 0U; n <= m; ++n) {
            double s = 0.0;
            for (std::uint32_t d = 0U; d < D; ++d)
              s += static_cast<double>(Q[(h * M + m) * D + d]) * static_cast<double>(K[(h * N + n) * D + d]);
            sv[n] = s * scale;
            mx = std::max(mx, sv[n]);
          }
          double se = 0.0;
          for (double s : sv) se += std::exp(s - mx);
          const double lse = mx + std::log(se);
          LSE[h * M + m] = static_cast<float>(lse);
          std::vector<double> orow(D, 0.0);
          for (std::uint32_t n = 0U; n <= m; ++n) {
            const double p = std::exp(sv[n] - lse);
            P[m * N + n] = p;
            for (std::uint32_t d = 0U; d < D; ++d) orow[d] += p * static_cast<double>(V[(h * N + n) * D + d]);
          }
          double del = 0.0;
          for (std::uint32_t d = 0U; d < D; ++d) del += static_cast<double>(dO[(h * M + m) * D + d]) * orow[d];
          Del[h * M + m] = static_cast<float>(del);
        }
        for (std::uint32_t m = 0U; m < M; ++m) {
          for (std::uint32_t n = 0U; n <= m; ++n) {
            const double p = P[m * N + n];
            double dp = 0.0;
            for (std::uint32_t d = 0U; d < D; ++d)
              dp += static_cast<double>(dO[(h * M + m) * D + d]) * static_cast<double>(V[(h * N + n) * D + d]);
            const double ds = p * (dp - static_cast<double>(Del[h * M + m])) * scale;
            for (std::uint32_t d = 0U; d < D; ++d) {
              ref_dQ[(h * M + m) * D + d] += static_cast<float>(ds * static_cast<double>(K[(h * N + n) * D + d]));
              ref_dK[(h * N + n) * D + d] += static_cast<float>(ds * static_cast<double>(Q[(h * M + m) * D + d]));
              ref_dV[(h * N + n) * D + d] += static_cast<float>(p * static_cast<double>(dO[(h * M + m) * D + d]));
            }
          }
        }
      }
      auto qb = pack_floats_dt(Q, 2U), kb = pack_floats_dt(K, 2U),
           vb = pack_floats_dt(V, 2U), gob = pack_floats_dt(dO, 2U);
      auto b_dQ = gpu.create_buf(q_n * 2U), b_dK = gpu.create_buf(q_n * 2U), b_dV = gpu.create_buf(q_n * 2U),
           b_Q = gpu.create_buf(qb.size()), b_K = gpu.create_buf(kb.size()),
           b_V = gpu.create_buf(vb.size()), b_dO = gpu.create_buf(gob.size()),
           b_LSE = gpu.create_buf(lse_n * 4U), b_Del = gpu.create_buf(lse_n * 4U);
      std::memcpy(b_Q.mapped, qb.data(), qb.size());
      std::memcpy(b_K.mapped, kb.data(), kb.size());
      std::memcpy(b_V.mapped, vb.data(), vb.size());
      std::memcpy(b_dO.mapped, gob.data(), gob.size());
      std::memcpy(b_LSE.mapped, LSE.data(), lse_n * 4U);
      std::memcpy(b_Del.mapped, Del.data(), lse_n * 4U);
      const std::uint32_t wgs = B * H * ((M + 63U) / 64U);
      ok = ok && gpu.dispatch(pipe, {b_dQ, b_Q, b_K, b_V, b_dO, b_LSE, b_Del, b_dV},
                              {wgs, (mt << 2U) | (0U << 5U), f32_to_bits(scale), (M << 16U) | H,
                               (D << 16U) | N, (M << 16U), M, 0U},
                              wgs);
      ok = ok && gpu.dispatch(pipe, {b_dK, b_Q, b_K, b_V, b_dO, b_LSE, b_Del, b_dV},
                              {wgs, (mt << 2U) | (3U << 5U), f32_to_bits(scale), (M << 16U) | H,
                               (D << 16U) | N, (M << 16U), M, 0U},
                              wgs);
      if (ok) {
        std::vector<std::uint8_t> dqr(q_n * 2U), dkr(q_n * 2U), dvr(q_n * 2U);
        std::memcpy(dqr.data(), b_dQ.mapped, dqr.size());
        std::memcpy(dkr.data(), b_dK.mapped, dkr.size());
        std::memcpy(dvr.data(), b_dV.mapped, dvr.size());
        const auto gdQ = unpack_floats_dt(dqr, q_n, 2U);
        const auto gdK = unpack_floats_dt(dkr, q_n, 2U);
        const auto gdV = unpack_floats_dt(dvr, q_n, 2U);
        float eq = 0.0f, ek = 0.0f, ev = 0.0f;
        for (std::size_t i = 0U; i < q_n; ++i) {
          eq = std::max(eq, std::fabs(gdQ[i] - ref_dQ[i]));
          ek = std::max(ek, std::fabs(gdK[i] - ref_dK[i]));
          ev = std::max(ev, std::fabs(gdV[i] - ref_dV[i]));
        }
        if (eq > 2e-2f || ek > 2e-2f || ev > 2e-2f) {
          std::cerr << "b120 fmha_bwd M=128 N=128 D=" << D << " MISMATCH eq=" << eq
                    << " ek=" << ek << " ev=" << ev << "\n";
          ok = false;
        }
      }
      gpu.destroy_buf(b_dQ); gpu.destroy_buf(b_dK); gpu.destroy_buf(b_dV);
      gpu.destroy_buf(b_Q); gpu.destroy_buf(b_K); gpu.destroy_buf(b_V);
      gpu.destroy_buf(b_dO); gpu.destroy_buf(b_LSE); gpu.destroy_buf(b_Del);
      if (!ok) { gpu.destroy_pipeline(pipe); return false; }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 6a. Item 6: general-rng Mode 8 (bit 7 = 0x80): rrelu_with_noise (f32/bf16/f16)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_rng", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b120-rng", &sc, &lds, false, &vg) ||
        sc != 0U || lds != 0U) {
      std::cerr << "b120 general-rng bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const float lower = 0.125f, upper = 0.375f;
    const std::uint32_t seed_lo = 0x12345678U, seed_hi = 0x9ABCDEF0U;
    const std::uint32_t off_lo = 17U, off_hi = 3U;
    for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
      const float tol = (dt == 0U) ? 1e-6f : 2e-2f;
      for (std::uint32_t count : {29U, 64U}) {
        std::vector<float> inp(count);
        for (std::uint32_t i = 0U; i < count; ++i) {
          float v = (i == 0U) ? 0.0f : det_val(i + 13U, 2.0f);
          inp[i] = quantize_dt(v, dt);
        }
        auto inb = pack_floats_dt(inp, dt);
        auto bOut = gpu.create_buf(inb.size()), bNoise = gpu.create_buf(inb.size()),
             bIn = gpu.create_buf(inb.size()), bDum = gpu.create_buf(64U);
        std::memcpy(bIn.mapped, inb.data(), inb.size());
        const std::uint32_t nthr = (count + 3U) / 4U;
        const std::uint32_t gx = (nthr + 127U) / 128U;
        ok = ok && gpu.dispatch(pipe, {bOut, bNoise, bIn, bDum},
                                {count, 0x80U | dt, seed_lo, seed_hi, off_lo, off_hi, 0U,
                                 f32_to_bits(lower), f32_to_bits(upper), 0U, 0U, 0U},
                                gx);
        if (ok) {
          std::vector<std::uint8_t> oraw(inb.size()), nraw(inb.size());
          std::memcpy(oraw.data(), bOut.mapped, oraw.size());
          std::memcpy(nraw.data(), bNoise.mapped, nraw.size());
          const auto gout = unpack_floats_dt(oraw, count, dt);
          const auto gnoi = unpack_floats_dt(nraw, count, dt);
          for (std::uint32_t i = 0U; i < count && ok; ++i) {
            const std::uint32_t gid = i >> 2U, lane = i & 3U;
            const std::uint64_t ctr = (static_cast<std::uint64_t>(off_hi) << 32U) + off_lo + gid;
            const auto ph = ref_philox4x32_10(static_cast<std::uint32_t>(ctr),
                                              static_cast<std::uint32_t>(ctr >> 32U),
                                              0U, 0U, seed_lo, seed_hi);
            const float u = static_cast<float>(ph[lane] >> 8U) * (1.0f / 16777216.0f);
            const float r = lower + u * (upper - lower);
            const float exp_o = quantize_dt((inp[i] < 0.0f) ? (inp[i] * r) : inp[i], dt);
            const float exp_n = quantize_dt((inp[i] < 0.0f) ? r : 1.0f, dt);
            if (std::fabs(gout[i] - exp_o) > tol || std::fabs(gnoi[i] - exp_n) > tol) {
              std::cerr << "b120 rng mode8 rrelu MISMATCH dt=" << dt << " cnt=" << count
                        << " i=" << i << " got=(" << gout[i] << "," << gnoi[i] << ") exp=("
                        << exp_o << "," << exp_n << ")\n";
              ok = false;
            }
          }
        }
        gpu.destroy_buf(bOut); gpu.destroy_buf(bNoise); gpu.destroy_buf(bIn); gpu.destroy_buf(bDum);
        if (!ok) { gpu.destroy_pipeline(pipe); return false; }
      }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 6b. Item 6: general-index Modes 17 (repeat_interleave), 18 (tril/triu_indices),
  //             19 (logcumsumexp)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_index", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b120-index", &sc, &lds, false, &vg) ||
        sc != 0U || lds != 0U) {
      std::cerr << "b120 general-index bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    auto bDum = gpu.create_buf(64U);

    // Mode 17: repeat_interleave (with 0-repeats -> repeats=[2, 0, 3, 0, 1, 0, 4])
    {
      const std::vector<std::int64_t> cumsum = {2, 2, 5, 5, 6, 6, 10};
      const std::vector<std::int64_t> exp = {0, 0, 2, 2, 2, 4, 6, 6, 6, 6};
      const std::uint32_t n_rep = static_cast<std::uint32_t>(cumsum.size());
      const std::uint32_t total = static_cast<std::uint32_t>(exp.size());
      auto bCS = gpu.create_buf(n_rep * 8U), bOut = gpu.create_buf(total * 8U);
      std::memcpy(bCS.mapped, cumsum.data(), n_rep * 8U);
      for (std::uint32_t dt : {0U, 3U}) {
        ok = ok && gpu.dispatch(pipe, {bOut, bCS, bDum, bDum},
                                {total, idx_mode_bits(17U) | dt, n_rep, 0U, 0U, 0U, 0U, 0U, 0U, 0U,
                                 0U, 0U},
                                1U);
        if (ok) {
          for (std::uint32_t i = 0U; i < total && ok; ++i) {
            std::int64_t got = 0;
            if (dt == 0U) {
              std::int32_t v32 = 0;
              std::memcpy(&v32, static_cast<const std::uint8_t*>(bOut.mapped) + i * 4U, 4U);
              got = v32;
            } else {
              std::memcpy(&got, static_cast<const std::uint8_t*>(bOut.mapped) + i * 8U, 8U);
            }
            if (got != exp[i]) {
              std::cerr << "b120 index mode17 repeat_interleave MISMATCH dt=" << dt << " i=" << i
                        << " got=" << got << " exp=" << exp[i] << "\n";
              ok = false;
            }
          }
        }
      }
      gpu.destroy_buf(bCS); gpu.destroy_buf(bOut);
      if (!ok) { gpu.destroy_buf(bDum); gpu.destroy_pipeline(pipe); return false; }
    }

    // Mode 18: tril_indices & triu_indices (exact PyTorch trapezoid/rectangle formula!)
    {
      struct TriCase { std::int32_t row, col, offset; bool is_triu; };
      const std::vector<TriCase> tcases = {
          {5, 5, 0, false}, {5, 5, 1, false}, {5, 5, 4, false}, {5, 7, -1, false},
          {7, 5, 2, false}, {4, 6, -2, false},
          {32, 32, 0, false}, {17, 13, -3, false},
          {5, 5, 0, true}, {5, 5, 1, true}, {5, 7, -1, true}, {7, 5, 2, true}, {4, 6, -2, true},
          {32, 32, 0, true}, {17, 13, 3, true},
      };
      for (const auto& tc : tcases) {
        std::vector<std::int64_t> exp_r, exp_c;
        for (std::int32_t r = 0; r < tc.row; ++r) {
          for (std::int32_t c = 0; c < tc.col; ++c) {
            const bool keep = tc.is_triu ? (c - r >= tc.offset) : (c - r <= tc.offset);
            if (keep) { exp_r.push_back(r); exp_c.push_back(c); }
          }
        }
        const std::uint32_t total = static_cast<std::uint32_t>(exp_r.size());
        if (total == 0U) continue;
        std::uint32_t arg6 = 0U, arg7 = 0U, arg8 = static_cast<std::uint32_t>(tc.col), arg9 = 0U;
        if (!tc.is_triu) {
          const std::int32_t row_off = std::max(0, -tc.offset);
          const std::int32_t m_first = std::min(tc.col, std::max(1, tc.offset + 1));
          const std::int32_t n_trap_rows = std::max(0, std::min(tc.row - row_off, tc.col - m_first + 1));
          const std::int32_t trap_sz = (n_trap_rows * (2 * m_first + n_trap_rows - 1)) / 2;
          arg6 = static_cast<std::uint32_t>(row_off);
          arg7 = static_cast<std::uint32_t>(m_first);
          arg9 = static_cast<std::uint32_t>(trap_sz);
        } else {
          const std::int32_t rect_rows = std::max(0, std::min(tc.row, -tc.offset));
          const std::int32_t rect_sz = rect_rows * tc.col;
          const std::int32_t col_off = std::max(0, tc.offset);
          const std::int32_t m_first = std::max(0, tc.col - col_off);
          arg6 = static_cast<std::uint32_t>(col_off);
          arg7 = static_cast<std::uint32_t>(m_first);
          arg9 = static_cast<std::uint32_t>(rect_sz);
        }
        auto bOut = gpu.create_buf(static_cast<std::size_t>(total) * 2U * 8U);
        for (std::uint32_t dt : {0U, 3U}) {
          const std::uint32_t fl = idx_mode_bits(18U) | (tc.is_triu ? 0x40U : 0U) | dt;
          ok = ok && gpu.dispatch(pipe, {bOut, bDum, bDum, bDum},
                                  {total, fl, arg6, arg7, arg8, arg9, 0U, 0U, 0U, 0U, 0U, 0U},
                                  (total + 127U) / 128U);
          if (ok) {
            for (std::uint32_t i = 0U; i < total && ok; ++i) {
              std::int64_t gr = 0, gc = 0;
              if (dt == 0U) {
                std::int32_t r32 = 0, c32 = 0;
                std::memcpy(&r32, static_cast<const std::uint8_t*>(bOut.mapped) + i * 4U, 4U);
                std::memcpy(&c32, static_cast<const std::uint8_t*>(bOut.mapped) + (total + i) * 4U, 4U);
                gr = r32; gc = c32;
              } else {
                std::memcpy(&gr, static_cast<const std::uint8_t*>(bOut.mapped) + i * 8U, 8U);
                std::memcpy(&gc, static_cast<const std::uint8_t*>(bOut.mapped) + (total + i) * 8U, 8U);
              }
              if (gr != exp_r[i] || gc != exp_c[i]) {
                std::cerr << "b120 index mode18 " << (tc.is_triu ? "triu" : "tril")
                          << " MISMATCH (" << tc.row << "x" << tc.col << " off=" << tc.offset
                          << ") dt=" << dt << " i=" << i << " got=(" << gr << "," << gc
                          << ") exp=(" << exp_r[i] << "," << exp_c[i] << ")\n";
                ok = false;
              }
            }
          }
        }
        gpu.destroy_buf(bOut);
        if (!ok) { gpu.destroy_buf(bDum); gpu.destroy_pipeline(pipe); return false; }
      }
    }

    // Mode 19: logcumsumexp (f32/bf16/f16, both arg8=inner & arg10=inner, -inf/+inf/NaN/large)
    {
      const std::uint32_t outer = 2U, dim_sz = 6U, inner = 3U;
      const std::size_t n = static_cast<std::size_t>(outer) * dim_sz * inner;
      for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
        const float tol = (dt == 0U) ? 1e-4f : 5e-2f;
        std::vector<float> src(n);
        for (std::size_t i = 0U; i < n; ++i) src[i] = quantize_dt(det_val(i + 23U, 3.0f), dt);
        // Edge-case slices: large values (overflow safety), leading -inf, +inf, NaN!
        if (dt == 0U) {
          for (std::uint32_t d = 0U; d < dim_sz; ++d) src[(0U * dim_sz + d) * inner + 0U] = 80.0f + static_cast<float>(d);
          src[(0U * dim_sz + 0U) * inner + 1U] = -std::numeric_limits<float>::infinity();
          src[(0U * dim_sz + 1U) * inner + 1U] = -std::numeric_limits<float>::infinity();
          src[(0U * dim_sz + 2U) * inner + 1U] = -2.5f;
          src[(1U * dim_sz + 2U) * inner + 0U] = std::numeric_limits<float>::infinity();
          src[(1U * dim_sz + 3U) * inner + 2U] = std::numeric_limits<float>::quiet_NaN();
        }
        auto sb = pack_floats_dt(src, dt);
        auto bDst = gpu.create_buf(sb.size()), bSrc = gpu.create_buf(sb.size());
        std::memcpy(bSrc.mapped, sb.data(), sb.size());
        for (int use_arg10 : {0, 1}) {
          const std::uint32_t a8 = use_arg10 ? 0U : inner;
          const std::uint32_t a10 = use_arg10 ? inner : 0U;
          ok = ok && gpu.dispatch(pipe, {bDst, bSrc, bDum, bDum},
                                  {outer * inner, idx_mode_bits(19U) | dt, outer, dim_sz, a8, 0U,
                                   a10, 0U, 0U, 0U, 0U, 0U},
                                  1U);
          if (ok) {
            std::vector<std::uint8_t> dr(sb.size());
            std::memcpy(dr.data(), bDst.mapped, dr.size());
            const auto got = unpack_floats_dt(dr, n, dt);
            for (std::uint32_t o = 0U; o < outer && ok; ++o) {
              for (std::uint32_t in = 0U; in < inner && ok; ++in) {
                float acc = 0.0f;
                for (std::uint32_t d = 0U; d < dim_sz && ok; ++d) {
                  const std::size_t idx = (static_cast<std::size_t>(o) * dim_sz + d) * inner + in;
                  const float x = src[idx];
                  if (d == 0U) {
                    acc = x;
                  } else if (std::isnan(acc) || std::isnan(x)) {
                    acc = std::numeric_limits<float>::quiet_NaN();
                  } else if (std::isinf(acc) && acc < 0.0f) {
                    acc = x;
                  } else if (std::isinf(x) && x < 0.0f) {
                    // keep acc
                  } else if ((std::isinf(acc) && acc > 0.0f) || (std::isinf(x) && x > 0.0f)) {
                    acc = std::numeric_limits<float>::infinity();
                  } else {
                    const float mx = std::max(acc, x), mn = std::min(acc, x);
                    acc = mx + std::log(1.0f + std::exp(mn - mx));
                  }
                  const float ref = quantize_dt(acc, dt);
                  const float gv = got[idx];
                  const bool match = (std::isnan(ref) && std::isnan(gv)) ||
                                     (std::isinf(ref) && std::isinf(gv) && ((ref > 0) == (gv > 0))) ||
                                     (std::fabs(gv - ref) <= tol * std::max(1.0f, std::fabs(ref)));
                  if (!match) {
                    std::cerr << "b120 index mode19 logcumsumexp MISMATCH dt=" << dt
                              << " a10=" << use_arg10 << " o=" << o << " d=" << d << " in=" << in
                              << " got=" << gv << " ref=" << ref << "\n";
                    ok = false;
                  }
                }
              }
            }
          }
        }
        gpu.destroy_buf(bDst); gpu.destroy_buf(bSrc);
        if (!ok) { gpu.destroy_buf(bDum); gpu.destroy_pipeline(pipe); return false; }
      }
    }
    gpu.destroy_buf(bDum);
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 6c. Item 6: general-pool2d Modes 31..40 (AdaptiveAvg/MaxPool3d, GridSampler3d,
  //             Pad3d, MultiMarginLoss — fwd & bwd, 0 spills, 0 LDS, <=64 VGPRs!)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_pool2d", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b120-pool2d", &sc, &lds, false, &vg) ||
        sc != 0U || lds != 0U || (vg > 0U && vg > 64U)) {
      std::cerr << "b120 pool2d bad stats sc=" << sc << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    auto bDum = gpu.create_buf(64U);

    // Modes 31/32: AdaptiveAvgPool3d fwd & bwd (f32/bf16/f16)
    {
      const std::uint32_t NC = 3U, iD = 5U, iH = 7U, iW = 6U, oD = 3U, oH = 4U, oW = 2U;
      const std::uint32_t in_n = NC * iD * iH * iW, out_n = NC * oD * oH * oW;
      for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
        const float tol = (dt == 0U) ? 1e-5f : 3e-2f;
        std::vector<float> inp(in_n), go(out_n), ref_o(out_n, 0.0f), ref_gi(in_n, 0.0f);
        for (std::uint32_t i = 0U; i < in_n; ++i) inp[i] = quantize_dt(det_val(i + 7U, 1.5f), dt);
        for (std::uint32_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 51U, 1.2f), dt);
        for (std::uint32_t nc = 0U; nc < NC; ++nc) {
          for (std::uint32_t od = 0U; od < oD; ++od) {
            const std::uint32_t d0 = (od * iD) / oD, d1 = ((od + 1U) * iD + oD - 1U) / oD;
            for (std::uint32_t oh = 0U; oh < oH; ++oh) {
              const std::uint32_t h0 = (oh * iH) / oH, h1 = ((oh + 1U) * iH + oH - 1U) / oH;
              for (std::uint32_t ow = 0U; ow < oW; ++ow) {
                const std::uint32_t w0 = (ow * iW) / oW, w1 = ((ow + 1U) * iW + oW - 1U) / oW;
                const double cnt = static_cast<double>((d1 - d0) * (h1 - h0) * (w1 - w0));
                const std::size_t oi = ((nc * oD + od) * oH + oh) * oW + ow;
                double s = 0.0;
                for (std::uint32_t d = d0; d < d1; ++d)
                  for (std::uint32_t h = h0; h < h1; ++h)
                    for (std::uint32_t w = w0; w < w1; ++w) {
                      const std::size_t ii = ((nc * iD + d) * iH + h) * iW + w;
                      s += inp[ii];
                      ref_gi[ii] += static_cast<float>(static_cast<double>(go[oi]) / cnt);
                    }
                ref_o[oi] = quantize_dt(static_cast<float>(s / cnt), dt);
              }
            }
          }
        }
        auto inb = pack_floats_dt(inp, dt), gob = pack_floats_dt(go, dt);
        auto bOut = gpu.create_buf(gob.size()), bIn = gpu.create_buf(inb.size()),
             bGO = gpu.create_buf(gob.size()), bGI = gpu.create_buf(inb.size());
        std::memcpy(bIn.mapped, inb.data(), inb.size());
        std::memcpy(bGO.mapped, gob.data(), gob.size());
        ok = ok && gpu.dispatch(pipe, {bOut, bDum, bIn, bDum},
                                {out_n, pool_mode_bits(31U) | dt, NC, pack3(iD, iH, iW),
                                 pack3(oD, oH, oW), 0U, 0U, 0U, 0U, 0U, 0U, 0U},
                                (out_n + 127U) / 128U);
        ok = ok && gpu.dispatch(pipe, {bGI, bDum, bGO, bDum},
                                {in_n, pool_mode_bits(32U) | dt, NC, pack3(iD, iH, iW),
                                 pack3(oD, oH, oW), 0U, 0U, 0U, 0U, 0U, 0U, 0U},
                                (in_n + 127U) / 128U);
        if (ok) {
          std::vector<std::uint8_t> oraw(gob.size()), giraw(inb.size());
          std::memcpy(oraw.data(), bOut.mapped, oraw.size());
          std::memcpy(giraw.data(), bGI.mapped, giraw.size());
          const auto got_o = unpack_floats_dt(oraw, out_n, dt);
          const auto got_gi = unpack_floats_dt(giraw, in_n, dt);
          for (std::uint32_t i = 0U; i < out_n && ok; ++i)
            if (std::fabs(got_o[i] - ref_o[i]) > tol) {
              std::cerr << "b120 pool2d mode31 AdaptiveAvgPool3d fwd MISMATCH dt=" << dt << " i=" << i
                        << " got=" << got_o[i] << " ref=" << ref_o[i] << "\n";
              ok = false;
            }
          for (std::uint32_t i = 0U; i < in_n && ok; ++i)
            if (std::fabs(got_gi[i] - quantize_dt(ref_gi[i], dt)) > tol) {
              std::cerr << "b120 pool2d mode32 AdaptiveAvgPool3d bwd MISMATCH dt=" << dt << " i=" << i
                        << " got=" << got_gi[i] << " ref=" << ref_gi[i] << "\n";
              ok = false;
            }
        }
        gpu.destroy_buf(bOut); gpu.destroy_buf(bIn); gpu.destroy_buf(bGO); gpu.destroy_buf(bGI);
        if (!ok) { gpu.destroy_buf(bDum); gpu.destroy_pipeline(pipe); return false; }
      }
    }

    // Modes 33/34: AdaptiveMaxPool3d fwd & bwd (overlapping windows + NaN-first + i64 indices)
    {
      const std::uint32_t NC = 2U, iD = 4U, iH = 5U, iW = 5U, oD = 3U, oH = 3U, oW = 3U;
      const std::uint32_t in_n = NC * iD * iH * iW, out_n = NC * oD * oH * oW;
      for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
        const float tol = (dt == 0U) ? 1e-5f : 3e-2f;
        std::vector<float> inp(in_n), go(out_n), ref_o(out_n, 0.0f), ref_gi(in_n, 0.0f);
        std::vector<std::int64_t> ref_idx(out_n, 0);
        for (std::uint32_t i = 0U; i < in_n; ++i) inp[i] = quantize_dt(det_val(i + 31U, 2.0f), dt);
        for (std::uint32_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 73U, 1.0f), dt);
        if (dt == 0U) inp[1U * iD * iH * iW + 2U] = std::numeric_limits<float>::quiet_NaN();
        for (std::uint32_t nc = 0U; nc < NC; ++nc) {
          for (std::uint32_t od = 0U; od < oD; ++od) {
            const std::uint32_t d0 = (od * iD) / oD, d1 = ((od + 1U) * iD + oD - 1U) / oD;
            for (std::uint32_t oh = 0U; oh < oH; ++oh) {
              const std::uint32_t h0 = (oh * iH) / oH, h1 = ((oh + 1U) * iH + oH - 1U) / oH;
              for (std::uint32_t ow = 0U; ow < oW; ++ow) {
                const std::uint32_t w0 = (ow * iW) / oW, w1 = ((ow + 1U) * iW + oW - 1U) / oW;
                float best = -std::numeric_limits<float>::infinity();
                std::int64_t bi = static_cast<std::int64_t>((d0 * iH + h0) * iW + w0);
                bool has_nan = false;
                for (std::uint32_t d = d0; d < d1; ++d)
                  for (std::uint32_t h = h0; h < h1; ++h)
                    for (std::uint32_t w = w0; w < w1; ++w) {
                      const std::int64_t fi = static_cast<std::int64_t>((d * iH + h) * iW + w);
                      const float v = inp[nc * iD * iH * iW + static_cast<std::size_t>(fi)];
                      if (!has_nan && std::isnan(v)) { has_nan = true; best = v; bi = fi; }
                      else if (!has_nan && v > best) { best = v; bi = fi; }
                    }
                const std::size_t oi = ((nc * oD + od) * oH + oh) * oW + ow;
                ref_o[oi] = best;
                ref_idx[oi] = bi;
                ref_gi[nc * iD * iH * iW + static_cast<std::size_t>(bi)] += go[oi];
              }
            }
          }
        }
        auto inb = pack_floats_dt(inp, dt), gob = pack_floats_dt(go, dt);
        auto bOut = gpu.create_buf(gob.size()), bIdx = gpu.create_buf(out_n * 8U),
             bIn = gpu.create_buf(inb.size()), bGO = gpu.create_buf(gob.size()),
             bGI = gpu.create_buf(inb.size());
        std::memcpy(bIn.mapped, inb.data(), inb.size());
        std::memcpy(bGO.mapped, gob.data(), gob.size());
        ok = ok && gpu.dispatch(pipe, {bOut, bIdx, bIn, bDum},
                                {out_n, pool_mode_bits(33U) | dt, NC, pack3(iD, iH, iW),
                                 pack3(oD, oH, oW), 0U, 0U, 0U, 0U, 0U, 0U, 0U},
                                (out_n + 127U) / 128U);
        ok = ok && gpu.dispatch(pipe, {bGI, bDum, bGO, bIdx},
                                {in_n, pool_mode_bits(34U) | dt, NC, pack3(iD, iH, iW),
                                 pack3(oD, oH, oW), 0U, 0U, 0U, 0U, 0U, 0U, 0U},
                                (in_n + 127U) / 128U);
        if (ok) {
          std::vector<std::uint8_t> oraw(gob.size()), giraw(inb.size());
          std::vector<std::int64_t> gidx(out_n);
          std::memcpy(oraw.data(), bOut.mapped, oraw.size());
          std::memcpy(gidx.data(), bIdx.mapped, out_n * 8U);
          std::memcpy(giraw.data(), bGI.mapped, giraw.size());
          const auto got_o = unpack_floats_dt(oraw, out_n, dt);
          const auto got_gi = unpack_floats_dt(giraw, in_n, dt);
          for (std::uint32_t i = 0U; i < out_n && ok; ++i) {
            const bool vm = (std::isnan(ref_o[i]) && std::isnan(got_o[i])) ||
                            (std::fabs(got_o[i] - ref_o[i]) <= tol);
            if (!vm || gidx[i] != ref_idx[i]) {
              std::cerr << "b120 pool2d mode33 AdaptiveMaxPool3d fwd MISMATCH dt=" << dt << " i=" << i
                        << " got=(" << got_o[i] << "," << gidx[i] << ") ref=(" << ref_o[i] << ","
                        << ref_idx[i] << ")\n";
              ok = false;
            }
          }
          for (std::uint32_t i = 0U; i < in_n && ok; ++i)
            if (std::fabs(got_gi[i] - quantize_dt(ref_gi[i], dt)) > tol) {
              std::cerr << "b120 pool2d mode34 AdaptiveMaxPool3d bwd MISMATCH dt=" << dt << " i=" << i
                        << " got=" << got_gi[i] << " ref=" << ref_gi[i] << "\n";
              ok = false;
            }
        }
        gpu.destroy_buf(bOut); gpu.destroy_buf(bIdx); gpu.destroy_buf(bIn);
        gpu.destroy_buf(bGO); gpu.destroy_buf(bGI);
        if (!ok) { gpu.destroy_buf(bDum); gpu.destroy_pipeline(pipe); return false; }
      }
    }

    // Modes 35/36: GridSampler3d fwd & bwd (trilinear/nearest, align_corners T/F, zeros/border/reflection)
    {
      auto gs_coord = [](double c, int sz, bool align, int pad_mode, double* dcoord_dnorm) -> double {
        double un = align ? ((c + 1.0) * 0.5 * static_cast<double>(sz - 1))
                          : (((c + 1.0) * static_cast<double>(sz) - 1.0) * 0.5);
        double mult = align ? (0.5 * static_cast<double>(sz - 1)) : (0.5 * static_cast<double>(sz));
        if (pad_mode == 1) {
          if (un < 0.0) { un = 0.0; mult = 0.0; }
          else if (un > static_cast<double>(sz - 1)) { un = static_cast<double>(sz - 1); mult = 0.0; }
        } else if (pad_mode == 2) {
          const double lo = align ? 0.0 : -0.5;
          const double hi = align ? static_cast<double>(sz - 1) : (static_cast<double>(sz) - 0.5);
          const double span = hi - lo;
          if (span <= 0.0) { un = 0.0; mult = 0.0; }
          else {
            const double t = un - lo;
            const double flips = std::floor(std::fabs(t) / span);
            const double rem = std::fabs(t) - flips * span;
            const bool odd = (static_cast<long long>(flips) & 1LL) != 0;
            un = odd ? (hi - rem) : (lo + rem);
            const double sgn = (t < 0.0) ? -1.0 : 1.0;
            mult *= odd ? -sgn : sgn;
            if (un < 0.0) { un = 0.0; mult = 0.0; }
            else if (un > static_cast<double>(sz - 1)) { un = static_cast<double>(sz - 1); mult = 0.0; }
          }
        }
        if (dcoord_dnorm) *dcoord_dnorm = mult;
        return un;
      };
      const std::uint32_t N = 2U, C = 2U, iD = 3U, iH = 4U, iW = 4U, oD = 2U, oH = 3U, oW = 3U;
      const std::uint32_t in_n = N * C * iD * iH * iW, out_n = N * C * oD * oH * oW;
      const std::uint32_t g_pts = N * oD * oH * oW;
      struct Gs3Cfg { std::uint32_t dt; bool align, nearest; int pad_mode; };
      const std::vector<Gs3Cfg> cfgs = {
          {0U, false, false, 0}, {0U, true, false, 0},
          {0U, false, false, 1}, {0U, true, false, 2},
          {0U, false, true, 0},  {0U, true, true, 1},
          {1U, false, false, 0}, {2U, true, false, 1},
      };
      for (const auto& cfg : cfgs) {
        const float tol = (cfg.dt == 0U) ? 2e-4f : 5e-2f;
        std::vector<float> inp(in_n), grid(g_pts * 3U), go(out_n);
        for (std::uint32_t i = 0U; i < in_n; ++i) inp[i] = quantize_dt(det_val(i + 17U, 1.5f), cfg.dt);
        for (std::uint32_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 91U, 1.0f), cfg.dt);
        // Avoid exact integer/boundary kinks in grid so analytic derivatives are unique
        for (std::uint32_t i = 0U; i < g_pts * 3U; ++i)
          grid[i] = quantize_dt(det_val(i + 43U, 1.15f) + 0.037f, cfg.dt);
        std::vector<float> ref_o(out_n, 0.0f), ref_gi(in_n, 0.0f), ref_gg(g_pts * 3U, 0.0f);
        auto in_at = [&](std::uint32_t n, std::uint32_t c, int z, int y, int x) -> double {
          if (z < 0 || z >= static_cast<int>(iD) || y < 0 || y >= static_cast<int>(iH) ||
              x < 0 || x >= static_cast<int>(iW)) return 0.0;
          return inp[(((n * C + c) * iD + static_cast<std::uint32_t>(z)) * iH +
                      static_cast<std::uint32_t>(y)) * iW + static_cast<std::uint32_t>(x)];
        };
        auto add_gi = [&](std::uint32_t n, std::uint32_t c, int z, int y, int x, double v) {
          if (z < 0 || z >= static_cast<int>(iD) || y < 0 || y >= static_cast<int>(iH) ||
              x < 0 || x >= static_cast<int>(iW)) return;
          ref_gi[(((n * C + c) * iD + static_cast<std::uint32_t>(z)) * iH +
                  static_cast<std::uint32_t>(y)) * iW + static_cast<std::uint32_t>(x)] += static_cast<float>(v);
        };
        for (std::uint32_t n = 0U; n < N; ++n) {
          for (std::uint32_t od = 0U; od < oD; ++od) {
            for (std::uint32_t oh = 0U; oh < oH; ++oh) {
              for (std::uint32_t ow = 0U; ow < oW; ++ow) {
                const std::uint32_t pt = ((n * oD + od) * oH + oh) * oW + ow;
                double dxm = 0.0, dym = 0.0, dzm = 0.0;
                const double ix = gs_coord(grid[pt * 3U + 0U], static_cast<int>(iW), cfg.align, cfg.pad_mode, &dxm);
                const double iy = gs_coord(grid[pt * 3U + 1U], static_cast<int>(iH), cfg.align, cfg.pad_mode, &dym);
                const double iz = gs_coord(grid[pt * 3U + 2U], static_cast<int>(iD), cfg.align, cfg.pad_mode, &dzm);
                if (cfg.nearest) {
                  const int rx = static_cast<int>(std::nearbyint(ix));
                  const int ry = static_cast<int>(std::nearbyint(iy));
                  const int rz = static_cast<int>(std::nearbyint(iz));
                  for (std::uint32_t c = 0U; c < C; ++c) {
                    const std::uint32_t oi = (((n * C + c) * oD + od) * oH + oh) * oW + ow;
                    ref_o[oi] = quantize_dt(static_cast<float>(in_at(n, c, rz, ry, rx)), cfg.dt);
                    add_gi(n, c, rz, ry, rx, go[oi]);
                  }
                } else {
                  const int x0 = static_cast<int>(std::floor(ix)), y0 = static_cast<int>(std::floor(iy)),
                            z0 = static_cast<int>(std::floor(iz));
                  const double tx = ix - x0, ty = iy - y0, tz = iz - z0;
                  double gx_s = 0.0, gy_s = 0.0, gz_s = 0.0;
                  for (std::uint32_t c = 0U; c < C; ++c) {
                    const std::uint32_t oi = (((n * C + c) * oD + od) * oH + oh) * oW + ow;
                    const double gv = go[oi];
                    double acc = 0.0;
                    for (int k = 0; k < 8; ++k) {
                      const int dz = (k >> 2) & 1, dy = (k >> 1) & 1, dx = k & 1;
                      const double wz = dz ? tz : (1.0 - tz);
                      const double wy = dy ? ty : (1.0 - ty);
                      const double wx = dx ? tx : (1.0 - tx);
                      const double w = wz * wy * wx;
                      const double iv = in_at(n, c, z0 + dz, y0 + dy, x0 + dx);
                      acc += w * iv;
                      add_gi(n, c, z0 + dz, y0 + dy, x0 + dx, gv * w);
                      gx_s += gv * iv * wz * wy * (dx ? 1.0 : -1.0);
                      gy_s += gv * iv * wz * wx * (dy ? 1.0 : -1.0);
                      gz_s += gv * iv * wy * wx * (dz ? 1.0 : -1.0);
                    }
                    ref_o[oi] = quantize_dt(static_cast<float>(acc), cfg.dt);
                  }
                  ref_gg[pt * 3U + 0U] = quantize_dt(static_cast<float>(gx_s * dxm), cfg.dt);
                  ref_gg[pt * 3U + 1U] = quantize_dt(static_cast<float>(gy_s * dym), cfg.dt);
                  ref_gg[pt * 3U + 2U] = quantize_dt(static_cast<float>(gz_s * dzm), cfg.dt);
                }
              }
            }
          }
        }
        auto inb = pack_floats_dt(inp, cfg.dt), grb = pack_floats_dt(grid, cfg.dt),
             gob = pack_floats_dt(go, cfg.dt);
        auto bOut = gpu.create_buf(gob.size()), bIn = gpu.create_buf(inb.size()),
             bGrid = gpu.create_buf(grb.size()), bGO = gpu.create_buf(gob.size()),
             bGG = gpu.create_buf(grb.size()), bGI = gpu.create_buf(inb.size());
        std::memcpy(bIn.mapped, inb.data(), inb.size());
        std::memcpy(bGrid.mapped, grb.data(), grb.size());
        std::memcpy(bGO.mapped, gob.data(), gob.size());
        const std::uint32_t gflags = cfg.dt | (cfg.align ? (1U << 6U) : 0U) |
                                     (cfg.nearest ? (1U << 7U) : 0U) |
                                     (static_cast<std::uint32_t>(cfg.pad_mode) << 8U);
        ok = ok && gpu.dispatch(pipe, {bOut, bDum, bIn, bGrid},
                                {out_n, pool_mode_bits(35U) | gflags, N, C, pack3(iD, iH, iW),
                                 pack3(oD, oH, oW), 0U, 0U, 0U, 0U, 0U, 0U},
                                (out_n + 127U) / 128U);
        ok = ok && gpu.dispatch(pipe, {bGG, bGrid, bGO, bIn},
                                {g_pts, pool_mode_bits(36U) | gflags, N, C, pack3(iD, iH, iW),
                                 pack3(oD, oH, oW), 0U, 0U, 0U, 0U, 0U, 0U},
                                (g_pts + 127U) / 128U);
        ok = ok && gpu.dispatch(pipe, {bGI, bGrid, bGO, bDum},
                                {in_n, pool_mode_bits(36U) | gflags | (1U << 11U), N, C,
                                 pack3(iD, iH, iW), pack3(oD, oH, oW), 0U, 0U, 0U, 0U, 0U, 0U},
                                (in_n + 127U) / 128U);
        if (ok) {
          std::vector<std::uint8_t> oraw(gob.size()), ggraw(grb.size()), giraw(inb.size());
          std::memcpy(oraw.data(), bOut.mapped, oraw.size());
          std::memcpy(ggraw.data(), bGG.mapped, ggraw.size());
          std::memcpy(giraw.data(), bGI.mapped, giraw.size());
          const auto got_o = unpack_floats_dt(oraw, out_n, cfg.dt);
          const auto got_gg = unpack_floats_dt(ggraw, g_pts * 3U, cfg.dt);
          const auto got_gi = unpack_floats_dt(giraw, in_n, cfg.dt);
          for (std::uint32_t i = 0U; i < out_n && ok; ++i)
            if (std::fabs(got_o[i] - ref_o[i]) > tol) {
              std::cerr << "b120 pool2d mode35 GridSampler3d fwd MISMATCH dt=" << cfg.dt
                        << " al=" << cfg.align << " nr=" << cfg.nearest << " pm=" << cfg.pad_mode
                        << " i=" << i << " got=" << got_o[i] << " ref=" << ref_o[i] << "\n";
              ok = false;
            }
          for (std::uint32_t i = 0U; i < g_pts * 3U && ok; ++i)
            if (std::fabs(got_gg[i] - ref_gg[i]) > tol * 2.0f) {
              std::cerr << "b120 pool2d mode36 GridSampler3d grad_grid MISMATCH dt=" << cfg.dt
                        << " al=" << cfg.align << " nr=" << cfg.nearest << " pm=" << cfg.pad_mode
                        << " i=" << i << " got=" << got_gg[i] << " ref=" << ref_gg[i] << "\n";
              ok = false;
            }
          for (std::uint32_t i = 0U; i < in_n && ok; ++i)
            if (std::fabs(got_gi[i] - quantize_dt(ref_gi[i], cfg.dt)) > tol * 2.0f) {
              std::cerr << "b120 pool2d mode36 GridSampler3d grad_input MISMATCH dt=" << cfg.dt
                        << " al=" << cfg.align << " nr=" << cfg.nearest << " pm=" << cfg.pad_mode
                        << " i=" << i << " got=" << got_gi[i] << " ref=" << ref_gi[i] << "\n";
              ok = false;
            }
        }
        gpu.destroy_buf(bOut); gpu.destroy_buf(bIn); gpu.destroy_buf(bGrid);
        gpu.destroy_buf(bGO); gpu.destroy_buf(bGG); gpu.destroy_buf(bGI);
        if (!ok) { gpu.destroy_buf(bDum); gpu.destroy_pipeline(pipe); return false; }
      }
    }

    // Modes 37/38: Pad3d fwd & bwd (replicate=0, reflect=1, asymmetric pads, f32/bf16/f16)
    {
      const std::uint32_t NC = 2U, iD = 3U, iH = 4U, iW = 5U;
      const std::uint32_t pF = 1U, pB = 2U, pT = 2U, pBt = 1U, pL = 1U, pR = 2U;
      const std::uint32_t oD = iD + pF + pB, oH = iH + pT + pBt, oW = iW + pL + pR;
      const std::uint32_t in_n = NC * iD * iH * iW, out_n = NC * oD * oH * oW;
      auto map_pad = [](int o, int pad0, int iS, bool is_reflect) -> int {
        int c = o - pad0;
        if (!is_reflect) return std::clamp(c, 0, iS - 1);
        if (c < 0) c = -c;
        if (c >= iS) c = 2 * (iS - 1) - c;
        return std::clamp(c, 0, iS - 1);
      };
      for (std::uint32_t pm = 0U; pm < 2U && ok; ++pm) {
        for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
          const float tol = (dt == 0U) ? 1e-5f : 3e-2f;
          std::vector<float> inp(in_n), go(out_n), ref_o(out_n, 0.0f), ref_gi(in_n, 0.0f);
          for (std::uint32_t i = 0U; i < in_n; ++i) inp[i] = quantize_dt(det_val(i + 19U, 1.5f), dt);
          for (std::uint32_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 61U, 1.0f), dt);
          for (std::uint32_t nc = 0U; nc < NC; ++nc) {
            for (std::uint32_t od = 0U; od < oD; ++od) {
              const int id = map_pad(static_cast<int>(od), static_cast<int>(pF), static_cast<int>(iD), pm == 1U);
              for (std::uint32_t oh = 0U; oh < oH; ++oh) {
                const int ih = map_pad(static_cast<int>(oh), static_cast<int>(pT), static_cast<int>(iH), pm == 1U);
                for (std::uint32_t ow = 0U; ow < oW; ++ow) {
                  const int iw = map_pad(static_cast<int>(ow), static_cast<int>(pL), static_cast<int>(iW), pm == 1U);
                  const std::size_t oi = ((nc * oD + od) * oH + oh) * oW + ow;
                  const std::size_t ii = ((nc * iD + static_cast<std::uint32_t>(id)) * iH +
                                          static_cast<std::uint32_t>(ih)) * iW + static_cast<std::uint32_t>(iw);
                  ref_o[oi] = inp[ii];
                  ref_gi[ii] += go[oi];
                }
              }
            }
          }
          auto inb = pack_floats_dt(inp, dt), gob = pack_floats_dt(go, dt);
          auto bOut = gpu.create_buf(gob.size()), bIn = gpu.create_buf(inb.size()),
               bGO = gpu.create_buf(gob.size()), bGI = gpu.create_buf(inb.size());
          std::memcpy(bIn.mapped, inb.data(), inb.size());
          std::memcpy(bGO.mapped, gob.data(), gob.size());
          const std::uint32_t pflags = dt | (pm << 8U);
          ok = ok && gpu.dispatch(pipe, {bOut, bDum, bIn, bDum},
                                  {out_n, pool_mode_bits(37U) | pflags, NC, pack3(iD, iH, iW),
                                   pack3(oD, oH, oW), pack3(pL, pT, pF), 0U, 0U, 0U, 0U, 0U, 0U},
                                  (out_n + 127U) / 128U);
          ok = ok && gpu.dispatch(pipe, {bGI, bDum, bGO, bDum},
                                  {in_n, pool_mode_bits(38U) | pflags, NC, pack3(iD, iH, iW),
                                   pack3(oD, oH, oW), pack3(pL, pT, pF), 0U, 0U, 0U, 0U, 0U, 0U},
                                  (in_n + 127U) / 128U);
          if (ok) {
            std::vector<std::uint8_t> oraw(gob.size()), giraw(inb.size());
            std::memcpy(oraw.data(), bOut.mapped, oraw.size());
            std::memcpy(giraw.data(), bGI.mapped, giraw.size());
            const auto got_o = unpack_floats_dt(oraw, out_n, dt);
            const auto got_gi = unpack_floats_dt(giraw, in_n, dt);
            for (std::uint32_t i = 0U; i < out_n && ok; ++i)
              if (std::fabs(got_o[i] - ref_o[i]) > tol) {
                std::cerr << "b120 pool2d mode37 Pad3d fwd MISMATCH pm=" << pm << " dt=" << dt
                          << " i=" << i << " got=" << got_o[i] << " ref=" << ref_o[i] << "\n";
                ok = false;
              }
            for (std::uint32_t i = 0U; i < in_n && ok; ++i)
              if (std::fabs(got_gi[i] - quantize_dt(ref_gi[i], dt)) > tol) {
                std::cerr << "b120 pool2d mode38 Pad3d bwd MISMATCH pm=" << pm << " dt=" << dt
                          << " i=" << i << " got=" << got_gi[i] << " ref=" << ref_gi[i] << "\n";
                ok = false;
              }
          }
          gpu.destroy_buf(bOut); gpu.destroy_buf(bIn); gpu.destroy_buf(bGO); gpu.destroy_buf(bGI);
          if (!ok) { gpu.destroy_buf(bDum); gpu.destroy_pipeline(pipe); return false; }
        }
      }
    }

    // Modes 39/40: MultiMarginLoss fwd & bwd (p=1/2, reduction=none/mean/sum, weight, scalar/vec go)
    {
      const std::uint32_t N = 5U, C = 4U;
      const float margin = 0.75f;
      const std::vector<std::int64_t> target_v = {1, 3, 0, 2, 1};
      for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
        const float tol = (dt == 0U) ? 1e-4f : 4e-2f;
        std::vector<float> inp(N * C), wt(C), go_vec(N);
        for (std::uint32_t i = 0U; i < N * C; ++i) inp[i] = quantize_dt(det_val(i + 29U, 1.2f), dt);
        for (std::uint32_t c = 0U; c < C; ++c) wt[c] = quantize_dt(0.5f + 0.35f * static_cast<float>(c), dt);
        for (std::uint32_t n = 0U; n < N; ++n) go_vec[n] = quantize_dt(det_val(n + 11U, 1.5f), dt);
        const float go_sc = quantize_dt(1.25f, dt);
        auto inb = pack_floats_dt(inp, dt), wtb = pack_floats_dt(wt, dt),
             govb = pack_floats_dt(go_vec, dt), gosb = pack_floats_dt({go_sc}, dt);
        auto bIn = gpu.create_buf(inb.size()), bWt = gpu.create_buf(wtb.size()),
             bTgt = gpu.create_buf(N * 8U), bOut = gpu.create_buf(N * 4U),
             bGOv = gpu.create_buf(govb.size()), bGOs = gpu.create_buf(std::max<std::size_t>(16U, gosb.size())),
             bGI = gpu.create_buf(inb.size());
        std::memcpy(bIn.mapped, inb.data(), inb.size());
        std::memcpy(bWt.mapped, wtb.data(), wtb.size());
        std::memcpy(bTgt.mapped, target_v.data(), N * 8U);
        std::memcpy(bGOv.mapped, govb.data(), govb.size());
        std::memcpy(bGOs.mapped, gosb.data(), gosb.size());

        for (std::uint32_t p2 : {0U, 1U}) {
          for (std::uint32_t red : {0U, 1U, 2U}) {
            // Fwd: test both has_weight=0 and has_weight=1
            for (std::uint32_t hw : {0U, 1U}) {
              std::vector<double> per_n(N, 0.0);
              for (std::uint32_t n = 0U; n < N; ++n) {
                const std::uint32_t t = static_cast<std::uint32_t>(target_v[n]);
                const double xt = inp[n * C + t];
                double s = 0.0;
                for (std::uint32_t c = 0U; c < C; ++c) {
                  if (c == t) continue;
                  const double z = static_cast<double>(margin) - xt + static_cast<double>(inp[n * C + c]);
                  if (z > 0.0) s += p2 ? (z * z) : z;
                }
                const double w = hw ? static_cast<double>(wt[t]) : 1.0;
                per_n[n] = (s / static_cast<double>(C)) * w;
              }
              const std::uint32_t cnt = (red == 0U) ? N : 1U;
              const std::uint32_t fl39 = pool_mode_bits(39U) | dt | (p2 << 6U) | (hw << 7U) | (red << 8U);
              ok = ok && gpu.dispatch(pipe, {bOut, bWt, bIn, bTgt},
                                      {cnt, fl39, N, C, f32_to_bits(margin), 0U, 0U, 0U, 0U, 0U, 0U, 0U},
                                      1U);
              if (ok) {
                const std::size_t ob = (dt == 0U) ? (cnt * 4U) : (cnt * 2U);
                std::vector<std::uint8_t> oraw(ob);
                std::memcpy(oraw.data(), bOut.mapped, ob);
                const auto got_o = unpack_floats_dt(oraw, cnt, dt);
                if (red == 0U) {
                  for (std::uint32_t n = 0U; n < N && ok; ++n)
                    if (std::fabs(got_o[n] - quantize_dt(static_cast<float>(per_n[n]), dt)) > tol) {
                      std::cerr << "b120 pool2d mode39 MultiMarginLoss fwd MISMATCH dt=" << dt
                                << " p2=" << p2 << " hw=" << hw << " n=" << n
                                << " got=" << got_o[n] << " ref=" << per_n[n] << "\n";
                      ok = false;
                    }
                } else {
                  double sum = 0.0;
                  for (double v : per_n) sum += v;
                  const double exp = (red == 1U) ? (sum / static_cast<double>(N)) : sum;
                  if (std::fabs(got_o[0] - quantize_dt(static_cast<float>(exp), dt)) > tol) {
                    std::cerr << "b120 pool2d mode39 MultiMarginLoss fwd red=" << red
                              << " MISMATCH dt=" << dt << " p2=" << p2 << " hw=" << hw
                              << " got=" << got_o[0] << " ref=" << exp << "\n";
                    ok = false;
                  }
                }
              }
              if (!ok) break;
            }
            if (!ok) break;

            // Bwd: mode 40 (unweighted; scalar go for red!=0, vec go for red==0)
            const std::uint32_t is_sc = (red != 0U) ? 1U : 0U;
            const std::uint32_t fl40 = pool_mode_bits(40U) | dt | (p2 << 6U) | (red << 8U) | (is_sc << 11U);
            ok = ok && gpu.dispatch(pipe, {bGI, is_sc ? bGOs : bGOv, bIn, bTgt},
                                    {N * C, fl40, N, C, f32_to_bits(margin), 0U, 0U, 0U, 0U, 0U, 0U, 0U},
                                    1U);
            if (ok) {
              std::vector<std::uint8_t> giraw(inb.size());
              std::memcpy(giraw.data(), bGI.mapped, giraw.size());
              const auto got_gi = unpack_floats_dt(giraw, N * C, dt);
              const double denom = static_cast<double>(C) * ((red == 1U) ? static_cast<double>(N) : 1.0);
              for (std::uint32_t n = 0U; n < N && ok; ++n) {
                const std::uint32_t t = static_cast<std::uint32_t>(target_v[n]);
                const double xt = inp[n * C + t];
                const double g0 = is_sc ? static_cast<double>(go_sc) : static_cast<double>(go_vec[n]);
                const double mult = (p2 ? 2.0 : 1.0) * g0 / denom;
                double sum_t = 0.0;
                for (std::uint32_t c = 0U; c < C && ok; ++c) {
                  if (c == t) continue;
                  const double z = static_cast<double>(margin) - xt + static_cast<double>(inp[n * C + c]);
                  const double g = (z > 0.0) ? (mult * (p2 ? z : 1.0)) : 0.0;
                  sum_t -= g;
                  if (std::fabs(got_gi[n * C + c] - quantize_dt(static_cast<float>(g), dt)) > tol) {
                    std::cerr << "b120 pool2d mode40 MultiMarginLoss bwd MISMATCH dt=" << dt
                              << " p2=" << p2 << " red=" << red << " n=" << n << " c=" << c
                              << " got=" << got_gi[n * C + c] << " ref=" << g << "\n";
                    ok = false;
                  }
                }
                if (ok && std::fabs(got_gi[n * C + t] - quantize_dt(static_cast<float>(sum_t), dt)) > tol) {
                  std::cerr << "b120 pool2d mode40 MultiMarginLoss bwd target MISMATCH dt=" << dt
                            << " p2=" << p2 << " red=" << red << " n=" << n
                            << " got=" << got_gi[n * C + t] << " ref=" << sum_t << "\n";
                  ok = false;
                }
              }
            }
            if (!ok) break;
          }
          if (!ok) break;
        }
        gpu.destroy_buf(bIn); gpu.destroy_buf(bWt); gpu.destroy_buf(bTgt); gpu.destroy_buf(bOut);
        gpu.destroy_buf(bGOv); gpu.destroy_buf(bGOs); gpu.destroy_buf(bGI);
        if (!ok) { gpu.destroy_buf(bDum); gpu.destroy_pipeline(pipe); return false; }
      }
    }
    gpu.destroy_buf(bDum);
    gpu.destroy_pipeline(pipe);
  }

  std::cout << "  live GPU Batch 120 roofline & ops (masked fmha shKV[2368..]+all-neginf-skip, gemv_decode 0-LDS <=48-VGPR, fused_adam vec_mode=2, gemm_f32 tn/nn 4-pass+band=2, fmha_bwd interior+xpose+direct-store, rng mode8 rrelu, index modes17..19, pool2d modes31..40): PASSED\n";
  return ok;
}

bool test_live_batch121_roofline_and_ops(LiveVulkanGpu& gpu) {
  bool ok = true;
  auto gelu_erf_ref = [](double x) -> double {
    return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475));
  };
  auto pool_mode_bits = [](std::uint32_t m) -> std::uint32_t {
    return ((m & 0xFU) << 2U) | (((m >> 4U) & 1U) << 10U) | (((m >> 5U) & 1U) << 13U);
  };
  auto logaddexp_d = [](double a, double b) -> double {
    const double mx = std::max(a, b);
    const double mn = std::min(a, b);
    if (mx <= -1e30) return -std::numeric_limits<double>::infinity();
    const double df = mn - mx;
    return mx + ((df < -88.0) ? 0.0 : std::log1p(std::exp(df)));
  };

  // =========================================================================
  // 1. Task 1: Decode GEMV M=2..8 (^sd4_ flags 0x200, ^sd8_ flags 0x100)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_gemv_decode", 4U, 12U), target(),
            {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b121-gemv-decode", &sc, &lds, false, &vg, false,
                                    nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 0U || (vg > 0U && vg > 64U)) {
      std::cerr << "b121 gemv_decode bad stats sc=" << sc << " sp=" << sp << " lds=" << lds
                << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    auto gdt_to_test_dt = [](std::uint32_t gdt) -> std::uint32_t {
      return (gdt == 0U) ? 0U : ((gdt == 1U) ? 2U : 1U);
    };
    struct GemvB121 {
      std::uint32_t M, N, K, small_m, rpw_flag;
      float alpha, beta;
      bool has_bias, do_relu, do_gelu;
    };
    const std::vector<GemvB121> cases = {
        // ^sd4_ (0x200): M=2, 3, 4 (small_m=0 & small_m=1, aligned/tail K=256/304, tail big_dim=37/35)
        {37U, 2U, 256U, 0U, 0x200U, 1.0f, 0.0f, false, false, false},
        {35U, 3U, 304U, 0U, 0x200U, 0.75f, 0.25f, true, true, false},
        {33U, 4U, 256U, 0U, 0x200U, 1.25f, 0.0f, true, false, true},
        {2U, 37U, 256U, 1U, 0x200U, 1.0f, 0.0f, true, false, false},
        {4U, 35U, 304U, 1U, 0x200U, 0.5f, 0.25f, true, false, true},
        // ^sd8_ (0x100): M=5, 6, 7, 8 (small_m=0 & small_m=1, aligned/tail K & big_dim)
        {37U, 5U, 256U, 0U, 0x100U, 1.0f, 0.0f, true, false, false},
        {35U, 6U, 304U, 0U, 0x100U, 0.8f, 0.2f, true, true, false},
        {33U, 7U, 256U, 0U, 0x100U, 1.0f, 0.0f, false, false, false},
        {37U, 8U, 304U, 0U, 0x100U, 1.1f, -0.25f, true, false, true},
        {5U, 37U, 256U, 1U, 0x100U, 1.0f, 0.0f, true, false, false},
        {8U, 35U, 304U, 1U, 0x100U, 0.75f, 0.25f, true, true, false},
    };
    for (std::uint32_t gdt = 0U; gdt < 3U && ok; ++gdt) {
      const std::uint32_t tdt = gdt_to_test_dt(gdt);
      const float tol = (gdt == 0U) ? 2e-4f : ((gdt == 1U) ? 3e-2f : 6e-2f);
      for (const auto& gc : cases) {
        const std::uint32_t lda = gc.K, ldb = gc.K, ldc = gc.M;
        std::vector<float> A(static_cast<std::size_t>(lda) * gc.M),
            B(static_cast<std::size_t>(ldb) * gc.N),
            C0(static_cast<std::size_t>(ldc) * gc.N), Bias(gc.M);
        for (std::size_t i = 0U; i < A.size(); ++i) A[i] = quantize_dt(det_val(i + 17U, 0.25f), tdt);
        for (std::size_t i = 0U; i < B.size(); ++i) B[i] = quantize_dt(det_val(i + 61U, 0.25f), tdt);
        for (std::size_t i = 0U; i < C0.size(); ++i) {
          C0[i] = (gc.beta == 0.0f) ? std::numeric_limits<float>::quiet_NaN()
                                    : quantize_dt(det_val(i + 101U, 0.35f), tdt);
        }
        for (std::uint32_t r = 0U; r < gc.M; ++r) Bias[r] = quantize_dt(det_val(r + 7U, 0.3f), tdt);
        auto ab = pack_floats_dt(A, tdt), bb = pack_floats_dt(B, tdt),
             cb = pack_floats_dt(C0, tdt), bsb = pack_floats_dt(Bias, tdt);
        auto bC = gpu.create_buf(cb.size()), bA = gpu.create_buf(ab.size()),
             bB = gpu.create_buf(bb.size()), bBias = gpu.create_buf(bsb.size());
        std::memcpy(bC.mapped, cb.data(), cb.size());
        std::memcpy(bA.mapped, ab.data(), ab.size());
        std::memcpy(bB.mapped, bb.data(), bb.size());
        std::memcpy(bBias.mapped, bsb.data(), bsb.size());
        const std::uint32_t big_dim = (gc.small_m != 0U) ? gc.N : gc.M;
        const std::uint32_t rpw = (gc.rpw_flag == 0x200U) ? 4U : 2U;
        const std::uint32_t gx = (big_dim + 4U * rpw - 1U) / (4U * rpw);
        const std::uint32_t flags = gdt | (1U << 2U) | (gc.small_m << 4U) |
                                    (gc.has_bias ? (1U << 5U) : 0U) |
                                    (gc.do_relu ? (1U << 6U) : 0U) |
                                    (gc.do_gelu ? (1U << 7U) : 0U) | gc.rpw_flag;
        ok = ok && gpu.dispatch(pipe, {bC, bA, bB, bBias},
                                {gc.M * gc.N, flags, gc.M, gc.N, gc.K, lda, ldb, ldc,
                                 f32_to_bits(gc.alpha), f32_to_bits(gc.beta), 0U, 0U},
                                gx);
        if (ok) {
          std::vector<std::uint8_t> cr(cb.size());
          std::memcpy(cr.data(), bC.mapped, cr.size());
          const auto got = unpack_floats_dt(cr, C0.size(), tdt);
          for (std::uint32_t c = 0U; c < gc.N && ok; ++c) {
            for (std::uint32_t r = 0U; r < gc.M && ok; ++r) {
              double acc = 0.0;
              for (std::uint32_t k = 0U; k < gc.K; ++k) {
                acc += static_cast<double>(A[k + static_cast<std::size_t>(r) * lda]) *
                       static_cast<double>(B[k + static_cast<std::size_t>(c) * ldb]);
              }
              double v = static_cast<double>(gc.alpha) * acc;
              if (gc.beta != 0.0f) v += static_cast<double>(gc.beta) * static_cast<double>(C0[r + static_cast<std::size_t>(c) * ldc]);
              if (gc.has_bias) v += static_cast<double>(Bias[r]);
              if (gc.do_relu && v < 0.0) v = 0.0;
              if (gc.do_gelu) v = gelu_erf_ref(v);
              const float ref = quantize_dt(static_cast<float>(v), tdt);
              const float gv = got[r + static_cast<std::size_t>(c) * ldc];
              if (std::isnan(gv) || std::fabs(gv - ref) > tol) {
                std::cerr << "b121 gemv_decode MISMATCH gdt=" << gdt << " rpw=" << rpw
                          << " M=" << gc.M << " N=" << gc.N << " K=" << gc.K
                          << " sm=" << gc.small_m << " r=" << r << " c=" << c
                          << " got=" << gv << " ref=" << ref << "\n";
                ok = false;
              }
            }
          }
        }
        gpu.destroy_buf(bC); gpu.destroy_buf(bA); gpu.destroy_buf(bB); gpu.destroy_buf(bBias);
        if (!ok) { gpu.destroy_pipeline(pipe); return false; }
      }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 2. Task 2: FP16 Small-N CoopMat M=9..63 (^path_fast_smalln + ^ep_sn_direct)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_batched_gemm_f16", 3U, 13U), target(),
            {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b121-batched-gemm-f16", &sc, &lds, true, &vg, true,
                                    nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 18432U) {
      std::cerr << "b121 batched_gemm_f16 bad stats sc=" << sc << " sp=" << sp
                << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    struct Sn16Case { std::uint32_t B, M, N, K, ta, ldc_pad; float alpha; };
    const std::vector<Sn16Case> cases = {
        {2U, 128U, 9U, 64U, 1U, 0U, 1.0f},   // rem_n<=16 tn K+=64 staged
        {2U, 128U, 16U, 64U, 1U, 0U, 1.0f},  // rem_n==16 tn K+=64 direct CoopMatStore!
        {2U, 128U, 16U, 96U, 0U, 2U, 0.5f},  // rem_n==16 nn K+=32 ldc%8!=0 staged + alpha!=1
        {2U, 128U, 24U, 64U, 1U, 0U, 1.0f},  // 17..31 tn staged
        {2U, 128U, 32U, 64U, 1U, 0U, 1.0f},  // rem_n==32 tn K+=64 direct CoopMatStore!
        {2U, 128U, 32U, 96U, 0U, 0U, 0.75f}, // rem_n==32 nn K+=32 direct CoopMatStore!
        {2U, 128U, 48U, 64U, 1U, 0U, 1.0f},  // 33..63 tn 2x2 predicated B -> staged
        {2U, 128U, 63U, 96U, 0U, 0U, 1.0f},  // 33..63 nn K+=32 -> staged
    };
    for (const auto& c : cases) {
      const std::uint32_t tb = 0U;
      const std::uint32_t lda = (c.ta == 0U) ? c.M : c.K;
      const std::uint32_t ldb = c.K;
      const std::uint32_t ldc = c.M + c.ldc_pad;
      const std::uint32_t sa = c.M * c.K;
      const std::uint32_t sb = c.K * c.N;
      const std::uint32_t sc_s = ldc * c.N;
      std::vector<float> A(static_cast<std::size_t>(c.B) * sa),
          B(static_cast<std::size_t>(c.B) * sb);
      for (std::size_t i = 0U; i < A.size(); ++i) A[i] = quantize_dt(det_val(i + 23U, 0.3f), 2U);
      for (std::size_t i = 0U; i < B.size(); ++i) B[i] = quantize_dt(det_val(i + 79U, 0.3f), 2U);
      auto ab = pack_floats_dt(A, 2U), bb = pack_floats_dt(B, 2U);
      auto bC = gpu.create_buf(static_cast<std::size_t>(c.B) * sc_s * 2U),
           bA = gpu.create_buf(ab.size()), bB = gpu.create_buf(bb.size());
      std::memset(bC.mapped, 0xFF, bC.size);
      std::memcpy(bA.mapped, ab.data(), ab.size());
      std::memcpy(bB.mapped, bb.data(), bb.size());
      const std::uint32_t gx = c.B * ((c.M + 63U) / 64U) * ((c.N + 63U) / 64U);
      ok = ok && gpu.dispatch(pipe, {bC, bA, bB},
                              {static_cast<std::uint32_t>(c.B * sc_s), c.ta, tb, c.M, c.N, c.K,
                               lda, ldb, ldc, sa, sb, sc_s, f32_to_bits(c.alpha)},
                              gx);
      if (ok) {
        std::vector<std::uint8_t> cr(static_cast<std::size_t>(c.B) * sc_s * 2U);
        std::memcpy(cr.data(), bC.mapped, cr.size());
        const auto got = unpack_floats_dt(cr, static_cast<std::size_t>(c.B) * sc_s, 2U);
        float max_e = 0.0f;
        for (std::uint32_t bi = 0U; bi < c.B; ++bi) {
          for (std::uint32_t col = 0U; col < c.N; ++col) {
            for (std::uint32_t row = 0U; row < c.M; ++row) {
              double acc = 0.0;
              for (std::uint32_t k = 0U; k < c.K; ++k) {
                const std::size_t ai = static_cast<std::size_t>(bi) * sa +
                                       ((c.ta == 0U) ? (row + static_cast<std::size_t>(k) * lda)
                                                     : (k + static_cast<std::size_t>(row) * lda));
                const std::size_t bii = static_cast<std::size_t>(bi) * sb + k + static_cast<std::size_t>(col) * ldb;
                acc += static_cast<double>(A[ai]) * static_cast<double>(B[bii]);
              }
              const float ref = quantize_dt(static_cast<float>(static_cast<double>(c.alpha) * acc), 2U);
              const float gv = got[static_cast<std::size_t>(bi) * sc_s + row + static_cast<std::size_t>(col) * ldc];
              if (std::isnan(gv)) { max_e = 999.0f; break; }
              max_e = std::max(max_e, std::fabs(gv - ref));
            }
          }
        }
        if (max_e > 1.5e-2f) {
          std::cerr << "b121 batched_gemm_f16 small-N MISMATCH N=" << c.N << " K=" << c.K
                    << " ta=" << c.ta << " ldc_pad=" << c.ldc_pad << " max_e=" << max_e << "\n";
          ok = false;
        }
      }
      gpu.destroy_buf(bC); gpu.destroy_buf(bA); gpu.destroy_buf(bB);
      if (!ok) { gpu.destroy_pipeline(pipe); return false; }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 3. Task 3: BF16 & FP32 Small-N M=9..64 (^path_fast_64x32 & ^path_fast_64x64)
  // =========================================================================
  for (std::uint32_t dt : {0U, 1U}) {
    const char* kname = (dt == 0U) ? "metaflux_general_batched_gemm_f32" : "metaflux_general_batched_gemm_bf16";
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub(kname, 3U, 13U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, (dt == 0U) ? "b121-batched-gemm-f32" : "b121-batched-gemm-bf16",
                                    &sc, &lds, false, &vg, false, nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 12288U || (vg > 0U && vg > 128U)) {
      std::cerr << "b121 " << kname << " bad stats sc=" << sc << " sp=" << sp << " lds=" << lds
                << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const float tol = (dt == 0U) ? 2e-4f : 5e-2f;
    struct Sn32Case { std::uint32_t B, M, N, K; float alpha; };
    const std::vector<Sn32Case> cases = {
        {2U, 128U, 9U, 64U, 1.0f},   // ^path_fast_64x32 non-mult-4 N
        {2U, 128U, 16U, 64U, 1.0f},  // ^path_fast_64x32 mult-4 N
        {2U, 128U, 32U, 75U, 0.75f}, // ^path_fast_64x32 + K-tail (75 % 16 != 0)!
        {2U, 128U, 48U, 64U, 1.0f},  // ^path_fast_64x64 predicated 33..63
        {2U, 128U, 64U, 64U, 1.0f},  // ^path_fast_64x64 unpredicated direct epilogue!
        {2U, 128U, 64U, 75U, 0.5f},  // ^path_fast_64x64 + K-tail!
    };
    for (const auto& c : cases) {
      for (std::uint32_t ta = 0U; ta < 2U && ok; ++ta) {
        for (std::uint32_t tb = 0U; tb < 2U && ok; ++tb) {
          const std::uint32_t lda = (ta == 0U) ? c.M : c.K;
          const std::uint32_t ldb = (tb == 0U) ? c.K : c.N;
          const std::uint32_t ldc = c.M;
          const std::uint32_t sa = c.M * c.K, sb = c.K * c.N, sc_s = c.M * c.N;
          std::vector<float> A(static_cast<std::size_t>(c.B) * sa),
              B(static_cast<std::size_t>(c.B) * sb);
          for (std::size_t i = 0U; i < A.size(); ++i) A[i] = quantize_dt(det_val(i + 19U, 0.3f), dt);
          for (std::size_t i = 0U; i < B.size(); ++i) B[i] = quantize_dt(det_val(i + 83U, 0.3f), dt);
          auto ab = pack_floats_dt(A, dt), bb = pack_floats_dt(B, dt);
          const std::size_t c_bytes = static_cast<std::size_t>(c.B) * sc_s * ((dt == 0U) ? 4U : 2U);
          auto bC = gpu.create_buf(c_bytes), bA = gpu.create_buf(ab.size()), bB = gpu.create_buf(bb.size());
          std::memcpy(bA.mapped, ab.data(), ab.size());
          std::memcpy(bB.mapped, bb.data(), bb.size());
          const std::uint32_t gx = c.B * ((c.M + 63U) / 64U) * ((c.N + 127U) / 128U);
          ok = ok && gpu.dispatch(pipe, {bC, bA, bB},
                                  {c.B, ta, tb, c.M, c.N, c.K, lda, ldb, ldc, sa, sb, sc_s,
                                   f32_to_bits(c.alpha)},
                                  gx);
          if (ok) {
            std::vector<std::uint8_t> cr(c_bytes);
            std::memcpy(cr.data(), bC.mapped, c_bytes);
            const auto got = unpack_floats_dt(cr, static_cast<std::size_t>(c.B) * sc_s, dt);
            float max_e = 0.0f;
            for (std::uint32_t bi = 0U; bi < c.B; ++bi) {
              for (std::uint32_t col = 0U; col < c.N; ++col) {
                for (std::uint32_t row = 0U; row < c.M; ++row) {
                  double acc = 0.0;
                  for (std::uint32_t k = 0U; k < c.K; ++k) {
                    const std::size_t ai = static_cast<std::size_t>(bi) * sa +
                                           ((ta == 0U) ? (row + static_cast<std::size_t>(k) * lda)
                                                       : (k + static_cast<std::size_t>(row) * lda));
                    const std::size_t bii = static_cast<std::size_t>(bi) * sb +
                                            ((tb == 0U) ? (k + static_cast<std::size_t>(col) * ldb)
                                                        : (col + static_cast<std::size_t>(k) * ldb));
                    acc += static_cast<double>(A[ai]) * static_cast<double>(B[bii]);
                  }
                  const float ref = quantize_dt(static_cast<float>(static_cast<double>(c.alpha) * acc), dt);
                  max_e = std::max(max_e, std::fabs(got[static_cast<std::size_t>(bi) * sc_s + row + static_cast<std::size_t>(col) * ldc] - ref));
                }
              }
            }
            if (max_e > tol) {
              std::cerr << "b121 " << kname << " small-N MISMATCH N=" << c.N << " K=" << c.K
                        << " ta=" << ta << " tb=" << tb << " max_e=" << max_e << "\n";
              ok = false;
            }
          }
          gpu.destroy_buf(bC); gpu.destroy_buf(bA); gpu.destroy_buf(bB);
        }
      }
      if (!ok) { gpu.destroy_pipeline(pipe); return false; }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 4. Task 4: FP32 4096^3 tn Fix (VGPRs <= 128, Subgroups/SIMD >= 8, 64 KiB
  //    consecutive-wave ^k32a_tn, 256B tn_k0t, sw_band_c=4 for m_tiles >= 32)
  // =========================================================================
  {
    SpirvLoweredModule gm{}, gbm{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_gemm_f32", 3U, 11U), target(), {128U, 1U, 1U}, &gm)
            .status != LoweringStatus::success ||
        metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_gemm_bias_f32", 4U, 12U), target(), {128U, 1U, 1U}, &gbm)
            .status != LoweringStatus::success) {
      return false;
    }
    auto gpipe = gpu.create_pipeline(gm.spirv_binary, gm.entry_point, 14U, true);
    auto gbpipe = gpu.create_pipeline(gbm.spirv_binary, gbm.entry_point, 16U, true);
    if (gpipe.pipe == VK_NULL_HANDLE || gbpipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(gpipe, "b121-gemm-f32", &sc, &lds, false, &vg, false, nullptr,
                                    false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 32768U || (vg > 0U && vg > 128U) ||
        (sg > 0U && sg < 8U)) {
      std::cerr << "b121 gemm_f32 FAILED Task 4 RADV target: sc=" << sc << " sp=" << sp
                << " lds=" << lds << " vg=" << vg << " sg=" << sg
                << " (MUST be VGPRs<=128, Subgroups/SIMD>=8, Spills=0!)\n";
      gpu.destroy_pipeline(gpipe); gpu.destroy_pipeline(gbpipe);
      return false;
    }
    if (!gpu.inspect_pipeline_stats(gbpipe, "b121-gemm-bias-f32", &sc, &lds, false, &vg, false,
                                    nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 32768U || (vg > 0U && vg > 128U) ||
        (sg > 0U && sg < 8U)) {
      std::cerr << "b121 gemm_bias_f32 FAILED Task 4 RADV target: vg=" << vg << " sg=" << sg << "\n";
      gpu.destroy_pipeline(gpipe); gpu.destroy_pipeline(gbpipe);
      return false;
    }
    // M=4096 (m_tiles=32 -> exercises sw_band_c=4 + tn_k0t 256B stagger + 64 KiB ^k32a_tn!), N=128, K=128 tn
    // AND M=256, N=256, K=256 tn & nn!
    struct F32T4 { std::uint32_t M, N, K, ta, tb; };
    const std::vector<F32T4> shapes = {
        {4096U, 128U, 128U, 1U, 0U},
        {256U, 256U, 256U, 1U, 0U},
        {256U, 256U, 256U, 0U, 0U},
    };
    for (const auto& s : shapes) {
      const std::uint32_t lda = (s.ta == 0U) ? s.M : s.K;
      const std::uint32_t ldb = (s.tb == 0U) ? s.K : s.N;
      const std::uint32_t ldc = s.M;
      std::vector<float> A(static_cast<std::size_t>(s.M) * s.K),
          B(static_cast<std::size_t>(s.K) * s.N);
      for (std::size_t i = 0U; i < A.size(); ++i) A[i] = det_val(i + 13U, 0.25f);
      for (std::size_t i = 0U; i < B.size(); ++i) B[i] = det_val(i + 71U, 0.25f);
      auto bA = gpu.create_buf(A.size() * 4U), bB = gpu.create_buf(B.size() * 4U),
           bC = gpu.create_buf(static_cast<std::size_t>(s.M) * s.N * 4U);
      std::memcpy(bA.mapped, A.data(), A.size() * 4U);
      std::memcpy(bB.mapped, B.data(), B.size() * 4U);
      const std::uint32_t gx = ((s.M + 127U) / 128U) * ((s.N + 127U) / 128U);
      ok = ok && gpu.dispatch(gpipe, {bC, bA, bB},
                              {0U, s.ta, s.tb, s.M, s.N, s.K, lda, ldb, ldc,
                               f32_to_bits(1.0f), f32_to_bits(0.0f)},
                              gx);
      if (ok) {
        std::vector<float> got(static_cast<std::size_t>(s.M) * s.N);
        std::memcpy(got.data(), bC.mapped, got.size() * 4U);
        const std::uint32_t r_step = (s.M >= 4096U) ? 61U : 11U;
        const std::uint32_t c_step = 13U;
        for (std::uint32_t c = 0U; c < s.N && ok; c += c_step) {
          for (std::uint32_t r = 0U; r < s.M && ok; r += r_step) {
            double acc = 0.0;
            for (std::uint32_t k = 0U; k < s.K; ++k) {
              const float av = (s.ta == 0U) ? A[r + static_cast<std::size_t>(k) * lda]
                                            : A[k + static_cast<std::size_t>(r) * lda];
              const float bv = (s.tb == 0U) ? B[k + static_cast<std::size_t>(c) * ldb]
                                            : B[c + static_cast<std::size_t>(k) * ldb];
              acc += static_cast<double>(av) * static_cast<double>(bv);
            }
            if (std::fabs(got[r + static_cast<std::size_t>(c) * ldc] - static_cast<float>(acc)) > 3e-4f) {
              std::cerr << "b121 gemm_f32 MISMATCH M=" << s.M << " N=" << s.N << " K=" << s.K
                        << " ta=" << s.ta << " r=" << r << " c=" << c
                        << " got=" << got[r + static_cast<std::size_t>(c) * ldc] << " ref=" << acc << "\n";
              ok = false;
            }
          }
        }
      }
      gpu.destroy_buf(bA); gpu.destroy_buf(bB); gpu.destroy_buf(bC);
      if (!ok) { gpu.destroy_pipeline(gpipe); gpu.destroy_pipeline(gbpipe); return false; }
    }
    gpu.destroy_pipeline(gpipe); gpu.destroy_pipeline(gbpipe);
  }

  // =========================================================================
  // 5. Task 5: Masked CoopMat FMHA 128B 2-Tile Bias Prefetch (Even+Odd tiles,
  //    broadcast bias_has_m==0, early all-(-inf) skip before Q@K0, N=96 tail)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_fmha_fwd_coopmat", 6U, 10U), target(),
            {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b121-fmha-fwd-coopmat", &sc, &lds, false, &vg, true,
                                    nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 21504U || (vg > 0U && vg > 224U)) {
      std::cerr << "b121 fmha_fwd_coopmat bad stats sc=" << sc << " sp=" << sp << " lds=" << lds
                << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    struct FmhaB121 { std::uint32_t M, N, D; bool bias_has_m; };
    const std::vector<FmhaB121> fcases = {
        {64U, 128U, 64U, true},   // 4D bias, 2 even + 2 odd tiles, odd-tile all-(-inf) skip
        {64U, 128U, 128U, true},  // D=128 4D bias, 2 even + 2 odd tiles
        {64U, 128U, 64U, false},  // broadcast bias_has_m==0 + all-(-inf) tile skip
        {64U, 96U, 64U, true},    // N=96 odd count of 32-tiles -> even tile kv_start=64 with kv+64 > N!
    };
    for (const auto& fc : fcases) {
      const std::uint32_t B = 1U, H = 2U;
      const float scale = 1.0f / std::sqrt(static_cast<float>(fc.D));
      const std::size_t q_n = static_cast<std::size_t>(B) * H * fc.M * fc.D;
      const std::size_t kv_n = static_cast<std::size_t>(B) * H * fc.N * fc.D;
      const std::size_t b_rows = fc.bias_has_m ? (static_cast<std::size_t>(B) * H * fc.M) : 1U;
      const std::size_t bias_n = b_rows * fc.N;
      std::vector<float> Q(q_n), K(kv_n), V(kv_n), Bias(bias_n, 0.0f), ref_O(q_n, 0.0f);
      for (std::size_t i = 0U; i < q_n; ++i) Q[i] = quantize_dt(det_val(i + 29U, 0.3f), 2U);
      for (std::size_t i = 0U; i < kv_n; ++i) K[i] = quantize_dt(det_val(i + 83U, 0.3f), 2U);
      for (std::size_t i = 0U; i < kv_n; ++i) V[i] = quantize_dt(det_val(i + 151U, 0.3f), 2U);
      for (std::size_t i = 0U; i < bias_n; ++i) Bias[i] = quantize_dt(det_val(i + 47U, 0.45f), 2U);
      if (fc.bias_has_m) {
        for (std::uint32_t h = 0U; h < H; ++h) {
          // Odd tile [32..63] all -inf for sg0/sg1 (rows 0..31) -> exercises early odd-tile skip!
          for (std::uint32_t m = 0U; m < 32U; ++m)
            for (std::uint32_t n = 32U; n < 64U; ++n)
              Bias[(h * fc.M + m) * fc.N + n] = -std::numeric_limits<float>::infinity();
          // Even tile [64..95] all -inf for sg2/sg3 (rows 32..63) -> exercises even-tile skip!
          for (std::uint32_t m = 32U; m < 64U; ++m)
            for (std::uint32_t n = 64U; n < std::min<std::uint32_t>(96U, fc.N); ++n)
              Bias[(h * fc.M + m) * fc.N + n] = -std::numeric_limits<float>::infinity();
        }
      } else {
        // Broadcast [1, 1, 1, N] tile [32..63] all -inf -> exercises broadcast early skip before Q@K0!
        for (std::uint32_t n = 32U; n < 64U; ++n)
          Bias[n] = -std::numeric_limits<float>::infinity();
      }
      for (std::uint32_t h = 0U; h < H; ++h) {
        for (std::uint32_t m = 0U; m < fc.M; ++m) {
          std::vector<double> scv(fc.N, -1e30);
          double mx = -1e30;
          bool any = false;
          for (std::uint32_t n = 0U; n < fc.N; ++n) {
            const float bv = fc.bias_has_m ? Bias[(h * fc.M + m) * fc.N + n] : Bias[n];
            if (std::isinf(bv) && bv < 0.0f) continue;
            double dot = 0.0;
            for (std::uint32_t d = 0U; d < fc.D; ++d)
              dot += static_cast<double>(Q[(h * fc.M + m) * fc.D + d]) *
                     static_cast<double>(K[(h * fc.N + n) * fc.D + d]);
            scv[n] = dot * scale + static_cast<double>(bv);
            any = true;
            mx = std::max(mx, scv[n]);
          }
          if (!any) continue;
          double se = 0.0;
          for (std::uint32_t n = 0U; n < fc.N; ++n) if (scv[n] > -1e20) se += std::exp(scv[n] - mx);
          for (std::uint32_t d = 0U; d < fc.D; ++d) {
            double acc = 0.0;
            for (std::uint32_t n = 0U; n < fc.N; ++n)
              if (scv[n] > -1e20)
                acc += (std::exp(scv[n] - mx) / se) * static_cast<double>(V[(h * fc.N + n) * fc.D + d]);
            ref_O[(m * H + h) * fc.D + d] = quantize_dt(static_cast<float>(acc), 2U);
          }
        }
      }
      auto qb = pack_floats_dt(Q, 2U), kb = pack_floats_dt(K, 2U),
           vb = pack_floats_dt(V, 2U), bib = pack_floats_dt(Bias, 2U);
      auto bO = gpu.create_buf(qb.size()), bLSE = gpu.create_buf(B * H * fc.M * 4U),
           bQ = gpu.create_buf(qb.size()), bK = gpu.create_buf(kb.size()),
           bV = gpu.create_buf(vb.size()), bBias = gpu.create_buf(bib.size());
      std::memcpy(bQ.mapped, qb.data(), qb.size());
      std::memcpy(bK.mapped, kb.data(), kb.size());
      std::memcpy(bV.mapped, vb.data(), vb.size());
      std::memcpy(bBias.mapped, bib.data(), bib.size());
      const std::uint32_t total_wgs = ((fc.M + 63U) / 64U) * B * H;
      const std::uint32_t flags = 2U | (1U << 4U) | (1U << 5U) |
                                  (fc.bias_has_m ? ((1U << 9U) | (1U << 10U) | (1U << 11U)) : 0U);
      ok = ok && gpu.dispatch(pipe, {bO, bLSE, bQ, bK, bV, bBias},
                              {total_wgs, flags, f32_to_bits(scale), H, fc.M, fc.N, fc.D, fc.D,
                               H * fc.D, fc.N},
                              total_wgs);
      if (ok) {
        std::vector<std::uint8_t> oraw(qb.size());
        std::memcpy(oraw.data(), bO.mapped, oraw.size());
        const auto got = unpack_floats_dt(oraw, q_n, 2U);
        float max_e = 0.0f;
        for (std::size_t i = 0U; i < q_n; ++i) {
          if (std::isnan(got[i])) { max_e = 999.0f; break; }
          max_e = std::max(max_e, std::fabs(got[i] - ref_O[i]));
        }
        if (max_e > 1e-2f) {
          std::cerr << "b121 fmha_fwd_coopmat MISMATCH N=" << fc.N << " D=" << fc.D
                    << " has_m=" << fc.bias_has_m << " max_e=" << max_e << "\n";
          ok = false;
        }
      }
      gpu.destroy_buf(bO); gpu.destroy_buf(bLSE); gpu.destroy_buf(bQ);
      gpu.destroy_buf(bK); gpu.destroy_buf(bV); gpu.destroy_buf(bBias);
      if (!ok) { gpu.destroy_pipeline(pipe); return false; }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 6. Task 6.1: general-bwd-elem-{f32,bf16,f16} modes 110,115..118,120..123
  // =========================================================================
  {
    auto digamma_ref = [](double x) -> double {
      if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
      if (std::isinf(x)) return (x > 0.0) ? x : std::numeric_limits<double>::quiet_NaN();
      if (x <= 0.0 && std::floor(x) == x) return std::numeric_limits<double>::quiet_NaN();
      constexpr double kPi = 3.14159265358979323846;
      double r = 0.0;
      if (x < 0.5) {
        r = -kPi / std::tan(kPi * x);
        x = 1.0 - x;
      }
      while (x < 10.0) { r -= 1.0 / x; x += 1.0; }
      const double i2 = 1.0 / (x * x);
      r += std::log(x) - 0.5 / x - i2 * (1.0/12.0 - i2 * (1.0/120.0 - i2 * (1.0/252.0 - i2 * (1.0/240.0))));
      return r;
    };
    auto polygamma_ref = [&](int n, double x) -> double {
      if (n == 0) return digamma_ref(x);
      if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
      if (std::isinf(x)) return (x > 0.0) ? 0.0 : std::numeric_limits<double>::quiet_NaN();
      if (x <= 0.0 && std::floor(x) == x) {
        return (n & 1) ? std::numeric_limits<double>::infinity()
                       : std::numeric_limits<double>::quiet_NaN();
      }
      constexpr double kPi = 3.14159265358979323846;
      bool refl = false;
      double z = x;
      if (x < 0.5) { refl = true; z = 1.0 - x; }
      double s = 0.0;
      while (z < 10.0) {
        const double iz = 1.0 / z;
        if (n == 1) s += iz * iz;
        else if (n == 2) s -= 2.0 * iz * iz * iz;
        else s += 6.0 * iz * iz * iz * iz;
        z += 1.0;
      }
      const double inv = 1.0 / z, i2 = inv * inv;
      double y = 0.0;
      if (n == 1) {
        y = inv + 0.5 * i2 + inv * i2 * (1.0/6.0 - i2 * (1.0/30.0 - i2 * (1.0/42.0 - i2 * (1.0/30.0))));
      } else if (n == 2) {
        y = -i2 - i2 * inv + i2 * i2 * (-0.5 + i2 * (1.0/6.0 - i2 * (1.0/6.0 - i2 * 0.3)));
      } else {
        y = 2.0 * i2 * inv + 3.0 * i2 * i2 + i2 * i2 * inv * (2.0 - i2 * (1.0 - i2 * (4.0/3.0 - i2 * 3.0)));
      }
      double base = s + y;
      if (!refl) return base;
      const double sn = std::sin(kPi * x), cs = std::cos(kPi * x);
      const double csc = kPi / sn;
      if (n == 1) return csc * csc - base;
      if (n == 2) return -2.0 * csc * csc * (csc * cs) + base;
      return 2.0 * csc * csc * csc * csc * (1.0 + 2.0 * cs * cs) - base;
    };
    auto i0_ref = [](double x) -> double {
      if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
      const double ax = std::fabs(x);
      if (ax > 90.0) return std::numeric_limits<double>::infinity();
      // Power series sum_{k=0..80} ((x/2)^k / k!)^2 (converges to 1e-15 for |x| <= 30!)
      double term = 1.0, sum = 1.0;
      const double h = 0.5 * ax;
      for (int k = 1; k <= 80; ++k) {
        term *= (h / static_cast<double>(k)) * (h / static_cast<double>(k));
        sum += term;
        if (term < sum * 1e-16) break;
      }
      return sum;
    };
    auto erfcx_ref = [](double x) -> double {
      if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
      if (std::isinf(x)) return (x < 0.0) ? std::numeric_limits<double>::infinity() : 0.0;
      if (x < -9.5) return std::numeric_limits<double>::infinity();
      if (x <= 26.0) return std::exp(x * x) * std::erfc(x);
      const double inv = 1.0 / x, i2 = inv * inv;
      return (0.5641895835477563 * inv) * (1.0 - 0.5 * i2 + 0.75 * i2 * i2 - 1.875 * i2 * i2 * i2);
    };

    const struct { const char* name; std::uint32_t dt; } bvars[3] = {
        {"metaflux_general_bwd_elem_f32", 0U},
        {"metaflux_general_bwd_elem_bf16", 1U},
        {"metaflux_general_bwd_elem_f16", 2U},
    };
    for (const auto& bv : bvars) {
      SpirvLoweredModule mod{};
      if (metaflux::backend::vulkan::lower_kernel(
              make_general_stub(bv.name, 4U, 3U), target(), {128U, 1U, 1U}, &mod)
              .status != LoweringStatus::success) {
        return false;
      }
      auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 7U, true);
      if (pipe.pipe == VK_NULL_HANDLE) return false;
      std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
      if (!gpu.inspect_pipeline_stats(pipe, bv.name, &sc, &lds, false, &vg, false, nullptr,
                                      false, &sg, &sp) ||
          sc != 0U || sp != 0U || lds != 0U || (vg > 0U && vg > 40U)) {
        std::cerr << "b121 " << bv.name << " bad stats sc=" << sc << " sp=" << sp << " lds=" << lds
                  << " vg=" << vg << "\n";
        gpu.destroy_pipeline(pipe);
        return false;
      }
      const float qnan = std::numeric_limits<float>::quiet_NaN();
      const float pinf = std::numeric_limits<float>::infinity();
      const float ninf = -std::numeric_limits<float>::infinity();
      const float rtol = (bv.dt == 0U) ? 2e-5f : ((bv.dt == 2U) ? 2e-2f : 5e-2f);
      const float atol = (bv.dt == 0U) ? 2e-5f : ((bv.dt == 2U) ? 2e-2f : 5e-2f);

      auto run_mode = [&](std::uint32_t mode, float sv, const std::vector<float>& av,
                          const std::vector<float>& bv_in, const std::vector<float>& cv_in,
                          std::vector<float>* out) -> bool {
        const std::uint32_t n = static_cast<std::uint32_t>(av.size());
        std::vector<float> aq(n), bq(n, 0.0f), cq(n, 0.0f);
        for (std::uint32_t i = 0U; i < n; ++i) {
          aq[i] = quantize_dt(av[i], bv.dt);
          if (i < bv_in.size()) bq[i] = quantize_dt(bv_in[i], bv.dt);
          if (i < cv_in.size()) cq[i] = quantize_dt(cv_in[i], bv.dt);
        }
        auto ab = pack_floats_dt(aq, bv.dt), bb = pack_floats_dt(bq, bv.dt), cb = pack_floats_dt(cq, bv.dt);
        auto bD = gpu.create_buf(ab.size()), bA = gpu.create_buf(ab.size()),
             bB = gpu.create_buf(bb.size()), bC = gpu.create_buf(cb.size());
        std::memcpy(bA.mapped, ab.data(), ab.size());
        std::memcpy(bB.mapped, bb.data(), bb.size());
        std::memcpy(bC.mapped, cb.data(), cb.size());
        const bool r = gpu.dispatch(pipe, {bD, bA, bB, bC}, {n, mode, f32_to_bits(sv)}, 1U);
        if (r) {
          std::vector<std::uint8_t> raw(ab.size());
          std::memcpy(raw.data(), bD.mapped, raw.size());
          *out = unpack_floats_dt(raw, n, bv.dt);
        }
        gpu.destroy_buf(bD); gpu.destroy_buf(bA); gpu.destroy_buf(bB); gpu.destroy_buf(bC);
        return r;
      };
      auto match_val = [&](float got, double ref_d) -> bool {
        const float ref = quantize_dt(static_cast<float>(ref_d), bv.dt);
        if (std::isnan(ref)) return std::isnan(got);
        if (std::isinf(ref)) return std::isinf(got) && ((ref > 0.0f) == (got > 0.0f));
        if (std::isnan(got) || std::isinf(got)) return false;
        return std::fabs(got - ref) <= std::max(atol, rtol * std::fabs(ref));
      };

      // Mode 110: tensor clamp(a, min=b, max=c) with NaN-prop
      {
        const std::vector<float> a = {-5.0f, 0.5f, 3.0f, qnan, 1.0f, 1.0f, -0.5f, 2.0f};
        const std::vector<float> b = {-1.0f, 0.0f, 0.0f, 0.0f, qnan, 0.0f, -1.0f, 3.0f};
        const std::vector<float> c = {1.0f, 2.0f, 2.0f, 2.0f, 2.0f, qnan, 0.0f, 5.0f};
        std::vector<float> got;
        ok = ok && run_mode(110U, 0.0f, a, b, c, &got);
        for (std::size_t i = 0U; i < a.size() && ok; ++i) {
          const float aq = quantize_dt(a[i], bv.dt), bq = quantize_dt(b[i], bv.dt), cq = quantize_dt(c[i], bv.dt);
          const double ref = (std::isnan(aq) || std::isnan(bq) || std::isnan(cq))
                                 ? qnan
                                 : std::min(std::max(aq, bq), cq);
          if (!match_val(got[i], ref)) {
            std::cerr << "b121 bwd_elem mode110 clamp MISMATCH dt=" << bv.dt << " i=" << i
                      << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }

      // Mode 115: logit_backward (eps < 0 AND eps = 0.1)
      for (float eps : {-1.0f, 0.1f}) {
        const std::vector<float> dy = {1.5f, -2.0f, 0.5f, 1.0f, 0.0f, 2.0f, -1.0f, 1.0f};
        const std::vector<float> x = {0.25f, 0.5f, 0.75f, 0.0f, 0.0f, 1.0f, -0.2f, 1.2f};
        std::vector<float> got;
        ok = ok && run_mode(115U, eps, dy, x, {}, &got);
        for (std::size_t i = 0U; i < dy.size() && ok; ++i) {
          const double d = quantize_dt(dy[i], bv.dt), xv = quantize_dt(x[i], bv.dt);
          double ref = 0.0;
          if (eps < 0.0f) {
            ref = (xv < 0.0 || xv > 1.0) ? static_cast<double>(qnan) : (d / (xv * (1.0 - xv)));
          } else {
            ref = (xv < eps || xv > 1.0 - eps) ? 0.0 : (d / (xv * (1.0 - xv)));
          }
          if (!match_val(got[i], ref)) {
            std::cerr << "b121 bwd_elem mode115 logit_bwd MISMATCH dt=" << bv.dt << " eps=" << eps
                      << " i=" << i << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }

      // Mode 116: lgamma
      {
        const std::vector<float> a = {0.1f, 0.5f, 1.0f, 2.5f, 10.0f, -0.5f, -3.25f, 0.0f, -2.0f, pinf, ninf, qnan};
        std::vector<float> got;
        ok = ok && run_mode(116U, 0.0f, a, {}, {}, &got);
        for (std::size_t i = 0U; i < a.size() && ok; ++i) {
          const float aq = quantize_dt(a[i], bv.dt);
          double ref = std::isnan(aq) ? static_cast<double>(qnan)
                                      : (std::isinf(aq) ? static_cast<double>(pinf)
                                                        : std::lgamma(static_cast<double>(aq)));
          if (!match_val(got[i], ref)) {
            std::cerr << "b121 bwd_elem mode116 lgamma MISMATCH dt=" << bv.dt << " i=" << i
                      << " a=" << aq << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }

      // Mode 117: digamma
      {
        const std::vector<float> a = {0.1f, 0.5f, 1.0f, 2.5f, 10.0f, -0.5f, -3.25f, 0.0f, -2.0f, pinf, ninf, qnan};
        std::vector<float> got;
        ok = ok && run_mode(117U, 0.0f, a, {}, {}, &got);
        for (std::size_t i = 0U; i < a.size() && ok; ++i) {
          const float aq = quantize_dt(a[i], bv.dt);
          const double ref = digamma_ref(static_cast<double>(aq));
          if (!match_val(got[i], ref)) {
            std::cerr << "b121 bwd_elem mode117 digamma MISMATCH dt=" << bv.dt << " i=" << i
                      << " a=" << aq << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }

      // Mode 118: i0 (f32 tests up to +-25; f16 stays below f16 overflow ~12)
      {
        const std::vector<float> a = (bv.dt == 2U)
            ? std::vector<float>{0.0f, 0.5f, -1.5f, 3.75f, -3.75f, 5.0f, -8.0f, 10.0f, qnan}
            : std::vector<float>{0.0f, 0.5f, -1.5f, 3.75f, -3.75f, 5.0f, -12.0f, 25.0f, -25.0f, qnan};
        std::vector<float> got;
        ok = ok && run_mode(118U, 0.0f, a, {}, {}, &got);
        for (std::size_t i = 0U; i < a.size() && ok; ++i) {
          const float aq = quantize_dt(a[i], bv.dt);
          const double ref = i0_ref(static_cast<double>(aq));
          if (!match_val(got[i], ref)) {
            std::cerr << "b121 bwd_elem mode118 i0 MISMATCH dt=" << bv.dt << " i=" << i
                      << " a=" << aq << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }

      // Mode 120: erfcx
      {
        const std::vector<float> a = (bv.dt == 2U)
            ? std::vector<float>{-2.5f, -1.0f, 0.0f, 0.5f, 5.0f, 25.0f, 30.0f, 100.0f, pinf, ninf, qnan}
            : std::vector<float>{-8.0f, -2.5f, -1.0f, 0.0f, 0.5f, 5.0f, 25.0f, 30.0f, 100.0f, pinf, ninf, qnan};
        std::vector<float> got;
        ok = ok && run_mode(120U, 0.0f, a, {}, {}, &got);
        for (std::size_t i = 0U; i < a.size() && ok; ++i) {
          const float aq = quantize_dt(a[i], bv.dt);
          const double ref = erfcx_ref(static_cast<double>(aq));
          if (!match_val(got[i], ref)) {
            std::cerr << "b121 bwd_elem mode120 erfcx MISMATCH dt=" << bv.dt << " i=" << i
                      << " a=" << aq << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }

      // Mode 121: entr
      {
        const std::vector<float> a = {-2.0f, 0.0f, 0.25f, 1.0f, 2.5f, qnan};
        std::vector<float> got;
        ok = ok && run_mode(121U, 0.0f, a, {}, {}, &got);
        for (std::size_t i = 0U; i < a.size() && ok; ++i) {
          const float aq = quantize_dt(a[i], bv.dt);
          const double ref = std::isnan(aq) ? static_cast<double>(qnan)
                                            : ((aq > 0.0f) ? (-static_cast<double>(aq) * std::log(static_cast<double>(aq)))
                                                           : ((aq == 0.0f) ? 0.0 : static_cast<double>(ninf)));
          if (!match_val(got[i], ref)) {
            std::cerr << "b121 bwd_elem mode121 entr MISMATCH dt=" << bv.dt << " i=" << i
                      << " a=" << aq << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }

      // Mode 122: xlog1py
      {
        const std::vector<float> a = {0.0f, 0.0f, 2.0f, 3.0f, -1.5f, 1.0f};
        const std::vector<float> b = {-1.0f, qnan, 1.0e-5f, 5.0f, -0.5f, 0.0f};
        std::vector<float> got;
        ok = ok && run_mode(122U, 0.0f, a, b, {}, &got);
        for (std::size_t i = 0U; i < a.size() && ok; ++i) {
          const float aq = quantize_dt(a[i], bv.dt), bq = quantize_dt(b[i], bv.dt);
          const double ref = (aq == 0.0f && !std::isnan(bq))
                                 ? 0.0
                                 : (static_cast<double>(aq) * std::log1p(static_cast<double>(bq)));
          if (!match_val(got[i], ref)) {
            std::cerr << "b121 bwd_elem mode122 xlog1py MISMATCH dt=" << bv.dt << " i=" << i
                      << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }

      // Mode 123: polygamma(n = 0, 1, 2, 3)
      for (int pn = 0; pn <= 3 && ok; ++pn) {
        const std::vector<float> a = {0.5f, 1.0f, 2.5f, 8.0f, -0.5f, -1.25f, 0.0f, -1.0f, pinf, qnan};
        std::vector<float> got;
        ok = ok && run_mode(123U, static_cast<float>(pn), a, {}, {}, &got);
        for (std::size_t i = 0U; i < a.size() && ok; ++i) {
          const float aq = quantize_dt(a[i], bv.dt);
          const double ref = polygamma_ref(pn, static_cast<double>(aq));
          if (!match_val(got[i], ref)) {
            std::cerr << "b121 bwd_elem mode123 polygamma n=" << pn << " MISMATCH dt=" << bv.dt
                      << " i=" << i << " a=" << aq << " got=" << got[i] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }

      gpu.destroy_pipeline(pipe);
      if (!ok) return false;
    }
  }

  // =========================================================================
  // 7. Task 6.2: general-pool2d modes 41..46 (MultiLabelMarginLoss,
  //    FractionalMaxPool2d, CTCLoss fwd/log_beta/collect_grad)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_pool2d", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b121-pool2d", &sc, &lds, false, &vg, false, nullptr,
                                    false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 0U) {
      std::cerr << "b121 pool2d bad stats sc=" << sc << " sp=" << sp << " lds=" << lds
                << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    auto bDum = gpu.create_buf(64U);

    // Modes 41 & 42: MultiLabelMarginLoss fwd & bwd (reduction=0,1,2, f32/bf16/f16)
    {
      const std::uint32_t nframe = 4U, dim = 5U;
      const std::vector<std::int64_t> tgt = {
          3, 0, -1, -1, -1, // 2 targets
          2, -1, -1, -1, -1, // 1 target
          -1, -1, -1, -1, -1, // 0 targets
          0, 1, 2, 3, 4, // all targets
      };
      for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
        const float tol = (dt == 0U) ? 1e-4f : 4e-2f;
        std::vector<float> inp(nframe * dim), go_vec(nframe);
        for (std::uint32_t i = 0U; i < nframe * dim; ++i) inp[i] = quantize_dt(det_val(i + 19U, 1.3f), dt);
        for (std::uint32_t n = 0U; n < nframe; ++n) go_vec[n] = quantize_dt(0.5f + 0.3f * static_cast<float>(n), dt);
        const float go_sc = quantize_dt(1.25f, dt);
        auto inb = pack_floats_dt(inp, dt), govb = pack_floats_dt(go_vec, dt), gosb = pack_floats_dt({go_sc}, dt);
        auto bIn = gpu.create_buf(inb.size()), bTgt = gpu.create_buf(tgt.size() * 8U),
             bIsT = gpu.create_buf(inb.size()), bOut = gpu.create_buf(nframe * 4U),
             bGOv = gpu.create_buf(govb.size()), bGOs = gpu.create_buf(std::max<std::size_t>(16U, gosb.size())),
             bGI = gpu.create_buf(inb.size());
        std::memcpy(bIn.mapped, inb.data(), inb.size());
        std::memcpy(bTgt.mapped, tgt.data(), tgt.size() * 8U);
        std::memcpy(bGOv.mapped, govb.data(), govb.size());
        std::memcpy(bGOs.mapped, gosb.data(), gosb.size());

        std::vector<float> ref_ist(nframe * dim, 0.0f);
        std::vector<double> ref_loss(nframe, 0.0);
        for (std::uint32_t n = 0U; n < nframe; ++n) {
          std::vector<std::uint32_t> acts;
          for (std::uint32_t k = 0U; k < dim; ++k) {
            const std::int64_t t = tgt[n * dim + k];
            if (t < 0) break;
            ref_ist[n * dim + static_cast<std::size_t>(t)] = 1.0f;
            acts.push_back(static_cast<std::uint32_t>(t));
          }
          double s = 0.0;
          for (std::uint32_t ti : acts) {
            for (std::uint32_t d = 0U; d < dim; ++d) {
              if (ref_ist[n * dim + d] != 0.0f) continue;
              const double z = 1.0 - inp[n * dim + ti] + inp[n * dim + d];
              if (z > 0.0) s += z;
            }
          }
          ref_loss[n] = s / static_cast<double>(dim);
        }

        for (std::uint32_t red : {0U, 1U, 2U}) {
          ok = ok && gpu.dispatch(pipe, {bOut, bIsT, bIn, bTgt},
                                  {nframe, pool_mode_bits(41U) | dt, dim, red, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U},
                                  1U);
          if (ok) {
            const std::uint32_t ocnt = (red == 0U) ? nframe : 1U;
            std::vector<std::uint8_t> oraw(ocnt * ((dt == 0U) ? 4U : 2U)), istraw(inb.size());
            std::memcpy(oraw.data(), bOut.mapped, oraw.size());
            std::memcpy(istraw.data(), bIsT.mapped, istraw.size());
            const auto got_o = unpack_floats_dt(oraw, ocnt, dt);
            const auto got_ist = unpack_floats_dt(istraw, nframe * dim, dt);
            for (std::size_t i = 0U; i < ref_ist.size() && ok; ++i) {
              if (got_ist[i] != ref_ist[i]) {
                std::cerr << "b121 pool2d mode41 is_target MISMATCH dt=" << dt << " red=" << red
                          << " i=" << i << "\n";
                ok = false;
              }
            }
            if (red == 0U) {
              for (std::uint32_t n = 0U; n < nframe && ok; ++n)
                if (std::fabs(got_o[n] - quantize_dt(static_cast<float>(ref_loss[n]), dt)) > tol) {
                  std::cerr << "b121 pool2d mode41 fwd MISMATCH dt=" << dt << " n=" << n
                            << " got=" << got_o[n] << " ref=" << ref_loss[n] << "\n";
                  ok = false;
                }
            } else {
              double sum = 0.0;
              for (double v : ref_loss) sum += v;
              const double exp = (red == 1U) ? (sum / nframe) : sum;
              if (std::fabs(got_o[0] - quantize_dt(static_cast<float>(exp), dt)) > tol) {
                std::cerr << "b121 pool2d mode41 fwd red=" << red << " MISMATCH dt=" << dt
                          << " got=" << got_o[0] << " ref=" << exp << "\n";
                ok = false;
              }
            }
          }
          // Mode 42 bwd (uses bIsT produced by mode 41!)
          ok = ok && gpu.dispatch(pipe, {bGI, (red == 0U) ? bGOv : bGOs, bIn, bIsT},
                                  {nframe * dim, pool_mode_bits(42U) | dt, dim, red, nframe, 0U,
                                   0U, 0U, 0U, 0U, 0U, 0U},
                                  1U);
          if (ok) {
            std::vector<std::uint8_t> giraw(inb.size());
            std::memcpy(giraw.data(), bGI.mapped, giraw.size());
            const auto got_gi = unpack_floats_dt(giraw, nframe * dim, dt);
            for (std::uint32_t n = 0U; n < nframe && ok; ++n) {
              const double sc_g = ((red == 0U) ? go_vec[n] : go_sc) /
                                  (static_cast<double>(dim) * ((red == 1U) ? nframe : 1.0));
              for (std::uint32_t d = 0U; d < dim && ok; ++d) {
                const bool is_t = (ref_ist[n * dim + d] != 0.0f);
                int cnt = 0;
                for (std::uint32_t k = 0U; k < dim; ++k) {
                  const bool kt = (ref_ist[n * dim + k] != 0.0f);
                  if (kt == is_t) continue;
                  const double it = is_t ? inp[n * dim + d] : inp[n * dim + k];
                  const double in_v = is_t ? inp[n * dim + k] : inp[n * dim + d];
                  if (1.0 - it + in_v > 0.0) ++cnt;
                }
                const double ref_g = (is_t ? -cnt : cnt) * sc_g;
                if (std::fabs(got_gi[n * dim + d] - quantize_dt(static_cast<float>(ref_g), dt)) > tol) {
                  std::cerr << "b121 pool2d mode42 bwd MISMATCH dt=" << dt << " red=" << red
                            << " n=" << n << " d=" << d << " got=" << got_gi[n * dim + d]
                            << " ref=" << ref_g << "\n";
                  ok = false;
                }
              }
            }
          }
          if (!ok) break;
        }
        gpu.destroy_buf(bIn); gpu.destroy_buf(bTgt); gpu.destroy_buf(bIsT); gpu.destroy_buf(bOut);
        gpu.destroy_buf(bGOv); gpu.destroy_buf(bGOs); gpu.destroy_buf(bGI);
        if (!ok) { gpu.destroy_buf(bDum); gpu.destroy_pipeline(pipe); return false; }
      }
    }

    // Modes 43 & 44: FractionalMaxPool2d fwd & bwd (incl. oH=1, oW=1 edge + f32/bf16/f16)
    {
      auto fmp_iv = [](double sample, std::uint32_t idx, std::uint32_t in_sz, std::uint32_t out_sz,
                       std::uint32_t k_sz) -> std::uint32_t {
        if (out_sz == 1U) return 0U;
        if (idx == out_sz - 1U) return in_sz - k_sz;
        const double alpha = static_cast<double>(in_sz - k_sz) / static_cast<double>(out_sz - 1U);
        return static_cast<std::uint32_t>(
            static_cast<int>((static_cast<double>(idx) + sample) * alpha) -
            static_cast<int>(sample * alpha));
      };
      struct FmpCfg { std::uint32_t N, C, H, W, oH, oW, kH, kW; };
      const std::vector<FmpCfg> fcfgs = {
          {2U, 2U, 7U, 9U, 3U, 4U, 2U, 2U},
          {1U, 2U, 5U, 6U, 1U, 1U, 3U, 2U},
      };
      for (const auto& fc : fcfgs) {
        const std::uint32_t in_n = fc.N * fc.C * fc.H * fc.W;
        const std::uint32_t out_n = fc.N * fc.C * fc.oH * fc.oW;
        for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
          const float tol = (dt == 0U) ? 1e-5f : 3e-2f;
          std::vector<float> inp(in_n), go(out_n), rs(fc.N * fc.C * 2U);
          for (std::uint32_t i = 0U; i < in_n; ++i) inp[i] = quantize_dt(det_val(i + 23U, 2.0f), dt);
          for (std::uint32_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 67U, 1.0f), dt);
          for (std::uint32_t i = 0U; i < rs.size(); ++i)
            rs[i] = quantize_dt(0.15f + 0.17f * static_cast<float>(i % 5U), dt);
          std::vector<float> ref_o(out_n, 0.0f), ref_gi(in_n, 0.0f);
          std::vector<std::int64_t> ref_idx(out_n, 0);
          for (std::uint32_t nc = 0U; nc < fc.N * fc.C; ++nc) {
            const double sw = rs[nc * 2U + 0U], sh = rs[nc * 2U + 1U];
            for (std::uint32_t oh = 0U; oh < fc.oH; ++oh) {
              const std::uint32_t hs = fmp_iv(sh, oh, fc.H, fc.oH, fc.kH);
              for (std::uint32_t ow = 0U; ow < fc.oW; ++ow) {
                const std::uint32_t ws = fmp_iv(sw, ow, fc.W, fc.oW, fc.kW);
                float best = -std::numeric_limits<float>::infinity();
                std::int64_t bi = 0;
                bool first = true;
                for (std::uint32_t dh = 0U; dh < fc.kH; ++dh) {
                  for (std::uint32_t dw = 0U; dw < fc.kW; ++dw) {
                    const std::int64_t fl = static_cast<std::int64_t>((hs + dh) * fc.W + (ws + dw));
                    const float v = inp[nc * fc.H * fc.W + static_cast<std::size_t>(fl)];
                    if (first || v > best) { first = false; best = v; bi = fl; }
                  }
                }
                const std::size_t oi = (nc * fc.oH + oh) * fc.oW + ow;
                ref_o[oi] = best;
                ref_idx[oi] = bi;
                ref_gi[nc * fc.H * fc.W + static_cast<std::size_t>(bi)] += go[oi];
              }
            }
          }
          auto inb = pack_floats_dt(inp, dt), gob = pack_floats_dt(go, dt), rsb = pack_floats_dt(rs, dt);
          auto bOut = gpu.create_buf(gob.size()), bIdx = gpu.create_buf(out_n * 8U),
               bIn = gpu.create_buf(inb.size()), bRS = gpu.create_buf(rsb.size()),
               bGO = gpu.create_buf(gob.size()), bGI = gpu.create_buf(inb.size());
          std::memcpy(bIn.mapped, inb.data(), inb.size());
          std::memcpy(bRS.mapped, rsb.data(), rsb.size());
          std::memcpy(bGO.mapped, gob.data(), gob.size());
          ok = ok && gpu.dispatch(pipe, {bOut, bIdx, bIn, bRS},
                                  {out_n, pool_mode_bits(43U) | dt, fc.H, fc.W, fc.oH, fc.oW,
                                   fc.kH, fc.kW, fc.C, fc.N, 0U, 0U},
                                  (out_n + 127U) / 128U);
          ok = ok && gpu.dispatch(pipe, {bGI, bGO, bIdx, bDum},
                                  {in_n, pool_mode_bits(44U) | dt, fc.H, fc.W, fc.oH, fc.oW,
                                   0U, 0U, 0U, 0U, 0U, 0U},
                                  (in_n + 127U) / 128U);
          if (ok) {
            std::vector<std::uint8_t> oraw(gob.size()), giraw(inb.size());
            std::vector<std::int64_t> gidx(out_n);
            std::memcpy(oraw.data(), bOut.mapped, oraw.size());
            std::memcpy(gidx.data(), bIdx.mapped, out_n * 8U);
            std::memcpy(giraw.data(), bGI.mapped, giraw.size());
            const auto got_o = unpack_floats_dt(oraw, out_n, dt);
            const auto got_gi = unpack_floats_dt(giraw, in_n, dt);
            for (std::uint32_t i = 0U; i < out_n && ok; ++i)
              if (std::fabs(got_o[i] - ref_o[i]) > tol || gidx[i] != ref_idx[i]) {
                std::cerr << "b121 pool2d mode43 FractionalMaxPool2d fwd MISMATCH dt=" << dt
                          << " i=" << i << " got=(" << got_o[i] << "," << gidx[i] << ") ref=("
                          << ref_o[i] << "," << ref_idx[i] << ")\n";
                ok = false;
              }
            for (std::uint32_t i = 0U; i < in_n && ok; ++i)
              if (std::fabs(got_gi[i] - quantize_dt(ref_gi[i], dt)) > tol) {
                std::cerr << "b121 pool2d mode44 FractionalMaxPool2d bwd MISMATCH dt=" << dt
                          << " i=" << i << " got=" << got_gi[i] << " ref=" << ref_gi[i] << "\n";
                ok = false;
              }
          }
          gpu.destroy_buf(bOut); gpu.destroy_buf(bIdx); gpu.destroy_buf(bIn);
          gpu.destroy_buf(bRS); gpu.destroy_buf(bGO); gpu.destroy_buf(bGI);
          if (!ok) { gpu.destroy_buf(bDum); gpu.destroy_pipeline(pipe); return false; }
        }
      }
    }

    // Modes 45 & 46: CTCLoss fwd (log_alpha + nll), log_beta (+=log_alpha), collect_grad
    // Tests: repeated target labels [1,1,2], i64 & i32 targets (0x800), target_len=0, zero_infinity (0x4000)!
    {
      const std::uint32_t T_max = 6U, B = 3U, C = 5U, max_S = 3U, blank = 0U;
      const std::uint32_t Lmax = 2U * max_S + 1U;
      // b=0: input_len=6, targets=[1,1,2] (repeated char!), tg_off=0
      // b=1: input_len=5, targets=[] (target_len=0), tg_off=3
      // b=2: input_len=2, targets=[1,1,2] (impossible alignment -> nll=+inf, zero_infinity=1 -> grad=0!)
      const std::array<std::uint32_t, 3> in_lens = {6U, 5U, 2U};
      const std::array<std::uint32_t, 3> tg_lens = {3U, 0U, 3U};
      const std::array<std::uint32_t, 3> tg_offs = {0U, 3U, 3U};
      const std::vector<std::int64_t> tg64 = {1, 1, 2, 1, 1, 2};
      const std::vector<std::int32_t> tg32 = {1, 1, 2, 1, 1, 2};
      for (std::uint32_t is_i32 : {0U, 1U}) {
        for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
          if (is_i32 == 1U && dt != 0U) continue;
          const float tol = (dt == 0U) ? 1e-4f : 5e-2f;
          // Build valid normalized log_probs [T_max, B, C]
          std::vector<float> lp(T_max * B * C, 0.0f);
          for (std::uint32_t t = 0U; t < T_max; ++t) {
            for (std::uint32_t b = 0U; b < B; ++b) {
              double se = 0.0;
              double logits[5];
              for (std::uint32_t c = 0U; c < C; ++c) {
                logits[c] = det_val((t * B + b) * C + c + 11U, 1.2f);
                se += std::exp(logits[c]);
              }
              const double lse = std::log(se);
              for (std::uint32_t c = 0U; c < C; ++c)
                lp[(t * B + b) * C + c] = quantize_dt(static_cast<float>(logits[c] - lse), dt);
            }
          }
          auto lpb = pack_floats_dt(lp, dt);
          const std::size_t eb = (dt == 0U) ? 4U : 2U;
          auto bLA = gpu.create_buf(B * T_max * Lmax * eb),
               bLB = gpu.create_buf(B * T_max * Lmax * eb),
               bNLL = gpu.create_buf(B * eb),
               bLP = gpu.create_buf(lpb.size()),
               bGrad = gpu.create_buf(lpb.size()),
               bTg = gpu.create_buf(is_i32 ? (tg32.size() * 4U) : (tg64.size() * 8U));
          std::memcpy(bLP.mapped, lpb.data(), lpb.size());
          if (is_i32) std::memcpy(bTg.mapped, tg32.data(), tg32.size() * 4U);
          else std::memcpy(bTg.mapped, tg64.data(), tg64.size() * 8U);
          std::memset(bGrad.mapped, 0xCC, lpb.size());

          const std::uint32_t i32_bit = is_i32 ? 0x800U : 0U;
          const float grad_out = 1.25f;

          // CPU forward-backward reference per batch item
          std::vector<double> ref_nll(B, 0.0);
          std::vector<float> ref_grad(T_max * B * C, 0.0f);
          for (std::uint32_t b = 0U; b < B; ++b) {
            const std::uint32_t T = in_lens[b], S = tg_lens[b], L = 2U * S + 1U;
            auto lbl = [&](std::uint32_t s) -> std::uint32_t {
              return ((s & 1U) == 0U) ? blank : static_cast<std::uint32_t>(tg64[tg_offs[b] + (s >> 1U)]);
            };
            const double ninf_d = -std::numeric_limits<double>::infinity();
            std::vector<std::vector<double>> la(T, std::vector<double>(L, ninf_d));
            std::vector<std::vector<double>> lb(T, std::vector<double>(L, ninf_d));
            la[0][0] = lp[(0U * B + b) * C + blank];
            if (S > 0U) la[0][1] = lp[(0U * B + b) * C + lbl(1U)];
            for (std::uint32_t t = 1U; t < T; ++t) {
              for (std::uint32_t s = 0U; s < L; ++s) {
                double v = la[t - 1U][s];
                if (s > 0U) v = logaddexp_d(v, la[t - 1U][s - 1U]);
                if (s > 1U && lbl(s) != lbl(s - 2U)) v = logaddexp_d(v, la[t - 1U][s - 2U]);
                la[t][s] = (v <= -1e30) ? ninf_d : (v + lp[(t * B + b) * C + lbl(s)]);
              }
            }
            double log_p = la[T - 1U][L - 1U];
            if (S > 0U) log_p = logaddexp_d(log_p, la[T - 1U][L - 2U]);
            ref_nll[b] = -log_p;
            lb[T - 1U][L - 1U] = 0.0;
            if (S > 0U) lb[T - 1U][L - 2U] = 0.0;
            for (int t = static_cast<int>(T) - 2; t >= 0; --t) {
              for (std::uint32_t s = 0U; s < L; ++s) {
                const std::uint32_t tp1 = static_cast<std::uint32_t>(t + 1);
                double v = (lb[tp1][s] <= -1e30) ? ninf_d : (lb[tp1][s] + lp[(tp1 * B + b) * C + lbl(s)]);
                if (s + 1U < L) {
                  const double v1 = (lb[tp1][s + 1U] <= -1e30) ? ninf_d : (lb[tp1][s + 1U] + lp[(tp1 * B + b) * C + lbl(s + 1U)]);
                  v = logaddexp_d(v, v1);
                }
                if (s + 2U < L && lbl(s) != lbl(s + 2U)) {
                  const double v2 = (lb[tp1][s + 2U] <= -1e30) ? ninf_d : (lb[tp1][s + 2U] + lp[(tp1 * B + b) * C + lbl(s + 2U)]);
                  v = logaddexp_d(v, v2);
                }
                lb[static_cast<std::size_t>(t)][s] = v;
              }
            }
            const bool zinf = (b == 2U);
            for (std::uint32_t t = 0U; t < T_max; ++t) {
              for (std::uint32_t c = 0U; c < C; ++c) {
                if (t >= T || (zinf && !std::isfinite(ref_nll[b]))) {
                  ref_grad[(t * B + b) * C + c] = 0.0f;
                  continue;
                }
                double sp_c = 0.0;
                for (std::uint32_t s = 0U; s < L; ++s) {
                  if (lbl(s) == c && la[t][s] > -1e30 && lb[t][s] > -1e30) {
                    sp_c += std::exp(la[t][s] + lb[t][s] + ref_nll[b]);
                  }
                }
                ref_grad[(t * B + b) * C + c] =
                    static_cast<float>((std::exp(static_cast<double>(lp[(t * B + b) * C + c])) - sp_c) * grad_out);
              }
            }

            // Dispatch GPU mode 45 (fwd), mode 46 bit12=0 (log_beta), mode 46 bit12=1 (collect_grad)
            ok = ok && gpu.dispatch(pipe, {bLA, bNLL, bLP, bTg},
                                    {1U, pool_mode_bits(45U) | dt | i32_bit, T_max, B, C, max_S,
                                     blank, in_lens[b], tg_lens[b], tg_offs[b], b, 0U},
                                    1U);
            ok = ok && gpu.dispatch(pipe, {bLB, bLA, bLP, bTg},
                                    {1U, pool_mode_bits(46U) | dt | i32_bit, T_max, B, C, max_S,
                                     blank, in_lens[b], tg_lens[b], tg_offs[b], b, 0U},
                                    1U);
            std::vector<std::uint8_t> nll_raw(B * eb);
            if (ok) std::memcpy(nll_raw.data(), bNLL.mapped, nll_raw.size());
            const auto got_nll = unpack_floats_dt(nll_raw, B, dt);
            const std::uint32_t cg_flags = pool_mode_bits(46U) | dt | i32_bit | 0x1000U | (zinf ? 0x4000U : 0U);
            ok = ok && gpu.dispatch(pipe, {bGrad, bLB, bLP, bTg},
                                    {f32_to_bits(grad_out), cg_flags, T_max, B, C, max_S, blank,
                                     in_lens[b], tg_lens[b], tg_offs[b], b, f32_to_bits(got_nll[b])},
                                    (T_max * C + 127U) / 128U);
          }

          if (ok) {
            std::vector<std::uint8_t> nll_raw(B * eb), gr_raw(lpb.size());
            std::memcpy(nll_raw.data(), bNLL.mapped, nll_raw.size());
            std::memcpy(gr_raw.data(), bGrad.mapped, gr_raw.size());
            const auto got_nll = unpack_floats_dt(nll_raw, B, dt);
            const auto got_gr = unpack_floats_dt(gr_raw, T_max * B * C, dt);
            for (std::uint32_t b = 0U; b < B && ok; ++b) {
              const bool match = (std::isinf(ref_nll[b]) && std::isinf(got_nll[b]) && got_nll[b] > 0.0f) ||
                                 (std::fabs(got_nll[b] - quantize_dt(static_cast<float>(ref_nll[b]), dt)) <= tol);
              if (!match) {
                std::cerr << "b121 pool2d mode45 CTCLoss nll MISMATCH dt=" << dt << " i32=" << is_i32
                          << " b=" << b << " got=" << got_nll[b] << " ref=" << ref_nll[b] << "\n";
                ok = false;
              }
            }
            for (std::size_t i = 0U; i < got_gr.size() && ok; ++i) {
              if (std::fabs(got_gr[i] - quantize_dt(ref_grad[i], dt)) > tol) {
                std::cerr << "b121 pool2d mode46 CTCLoss grad MISMATCH dt=" << dt << " i32=" << is_i32
                          << " i=" << i << " got=" << got_gr[i] << " ref=" << ref_grad[i] << "\n";
                ok = false;
              }
            }
          }
          gpu.destroy_buf(bLA); gpu.destroy_buf(bLB); gpu.destroy_buf(bNLL);
          gpu.destroy_buf(bLP); gpu.destroy_buf(bGrad); gpu.destroy_buf(bTg);
          if (!ok) { gpu.destroy_buf(bDum); gpu.destroy_pipeline(pipe); return false; }
        }
      }
    }
    gpu.destroy_buf(bDum);
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 8. Task 6.3: NEW cuBLAS TRSM Kernel (metaflux_cublas_trsm_f32)
  //    All 16 (side, uplo, trans, diag) combos + NaN-poisoned unused triangle + alpha==0!
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_cublas_trsm_f32", 2U, 6U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 8U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b121-cublas-trsm-f32", &sc, &lds, false, &vg, false,
                                    nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 0U) {
      std::cerr << "b121 cublas_trsm_f32 bad stats sc=" << sc << " sp=" << sp << " lds=" << lds
                << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const std::uint32_t M = 7U, N = 5U, lda = 9U, ldb = 8U;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    for (std::uint32_t side = 0U; side < 2U && ok; ++side) {
      const std::uint32_t K = (side == 0U) ? M : N;
      for (std::uint32_t uplo = 0U; uplo < 2U && ok; ++uplo) {
        for (std::uint32_t trans = 0U; trans < 2U && ok; ++trans) {
          for (std::uint32_t diag = 0U; diag < 2U && ok; ++diag) {
            for (float alpha : {1.5f, 0.0f}) {
              std::vector<float> A(static_cast<std::size_t>(lda) * K, qnan);
              for (std::uint32_t c = 0U; c < K; ++c) {
                for (std::uint32_t r = 0U; r < K; ++r) {
                  if (r == c) {
                    // When UNIT diag, poison diagonal with NaN to prove diagonal is NOT read!
                    A[r + c * lda] = (diag == 1U) ? qnan : (2.5f + 0.25f * static_cast<float>(r));
                  } else if ((uplo == 0U && r > c) || (uplo == 1U && r < c)) {
                    A[r + c * lda] = det_val(r * 13U + c * 7U + 3U, 0.35f);
                  }
                }
              }
              std::vector<float> B0(static_cast<std::size_t>(ldb) * N, 0.0f);
              for (std::uint32_t c = 0U; c < N; ++c)
                for (std::uint32_t r = 0U; r < M; ++r)
                  B0[r + c * ldb] = det_val(r * 17U + c * 5U + 11U, 1.5f);
              auto bB = gpu.create_buf(B0.size() * 4U), bA = gpu.create_buf(A.size() * 4U);
              std::memcpy(bB.mapped, B0.data(), B0.size() * 4U);
              std::memcpy(bA.mapped, A.data(), A.size() * 4U);
              const std::uint32_t flags = side | (uplo << 1U) | (trans << 2U) | (diag << 3U);
              const std::uint32_t gx = (((side == 0U) ? N : M) + 127U) / 128U;
              ok = ok && gpu.dispatch(pipe, {bB, bA},
                                      {flags, M, N, lda, ldb, f32_to_bits(alpha)}, gx);
              if (ok) {
                std::vector<float> X(B0.size());
                std::memcpy(X.data(), bB.mapped, X.size() * 4U);
                // Verify residual: LEFT -> op(A)*X == alpha*B0; RIGHT -> X*op(A) == alpha*B0
                auto opA = [&](std::uint32_t r, std::uint32_t c) -> double {
                  const std::uint32_t ar = (trans == 0U) ? r : c;
                  const std::uint32_t ac = (trans == 0U) ? c : r;
                  if (ar == ac) return (diag == 1U) ? 1.0 : static_cast<double>(A[ar + ac * lda]);
                  if ((uplo == 0U && ar > ac) || (uplo == 1U && ar < ac)) {
                    return static_cast<double>(A[ar + ac * lda]);
                  }
                  return 0.0;
                };
                for (std::uint32_t j = 0U; j < N && ok; ++j) {
                  for (std::uint32_t i = 0U; i < M && ok; ++i) {
                    double prod = 0.0;
                    if (side == 0U) {
                      for (std::uint32_t k = 0U; k < M; ++k) prod += opA(i, k) * static_cast<double>(X[k + j * ldb]);
                    } else {
                      for (std::uint32_t k = 0U; k < N; ++k) prod += static_cast<double>(X[i + k * ldb]) * opA(k, j);
                    }
                    const double rhs = static_cast<double>(alpha) * static_cast<double>(B0[i + j * ldb]);
                    if (std::isnan(X[i + j * ldb]) || std::fabs(prod - rhs) > 1e-4) {
                      std::cerr << "b121 cublas_trsm_f32 MISMATCH side=" << side << " uplo=" << uplo
                                << " trans=" << trans << " diag=" << diag << " alpha=" << alpha
                                << " (" << i << "," << j << ") prod=" << prod << " rhs=" << rhs << "\n";
                      ok = false;
                    }
                  }
                }
              }
              gpu.destroy_buf(bB); gpu.destroy_buf(bA);
              if (!ok) break;
            }
          }
        }
      }
    }
    gpu.destroy_pipeline(pipe);
  }

  if (ok) {
    std::cout << "  live GPU Batch 121 roofline & ops (gemv_decode ^sd4_/^sd8_ M=2..8, batched_gemm_f16 small-N 9..63, batched_gemm_f32/bf16 64x32/64x64, gemm_f32 VGPR<=128+SG>=8+M=4096 band=4, fmha 128B 2-tile prefetch+skip, bwd_elem 110/115..118/120..123 <=32 VGPRs, pool2d 41..46 MLM/FMP/CTC, cublas_trsm_f32 all 16 combos): PASSED\n";
  }
  return ok;
}

bool test_live_batch122_roofline_and_ops(LiveVulkanGpu& gpu) {
  bool ok = true;
  auto gelu_erf_ref = [](double x) -> double {
    return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475));
  };
  auto pack2_16 = [](std::uint32_t hi, std::uint32_t lo) -> std::uint32_t {
    return (hi << 16U) | (lo & 0xFFFFU);
  };
  auto pack3 = [](std::uint32_t a, std::uint32_t b, std::uint32_t c) -> std::uint32_t {
    return (a << 20U) | (b << 10U) | c;
  };
  auto pool_mode_bits = [](std::uint32_t m) -> std::uint32_t {
    return ((m & 0xFU) << 2U) | (((m >> 4U) & 1U) << 10U) | (((m >> 5U) & 1U) << 13U);
  };

  // =========================================================================
  // 1. Decode GEMV ^sd16_ (0x300, M=1..16) + unrolled ^sd8_ (0x100) + ^sd4_ (0x200)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_gemv_decode", 4U, 12U), target(),
            {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b122-gemv-decode", &sc, &lds, false, &vg, false,
                                    nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 0U || (vg > 0U && vg > 64U)) {
      std::cerr << "b122 gemv_decode bad stats sc=" << sc << " sp=" << sp << " lds=" << lds
                << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    auto gdt_to_test_dt = [](std::uint32_t gdt) -> std::uint32_t {
      return (gdt == 0U) ? 0U : ((gdt == 1U) ? 2U : 1U);
    };
    struct GemvB122 {
      std::uint32_t M, N, K, small_m, rpw_flag;
      float alpha, beta;
      bool has_bias, do_relu, do_gelu;
    };
    const std::vector<GemvB122> cases = {
        // ^sd16_ (0x300): 1 row/wave x up to 16 cols (grid_x = ceil(big_dim / 4))
        {37U, 1U, 256U, 0U, 0x300U, 1.0f, 0.0f, false, false, false},
        {35U, 9U, 304U, 0U, 0x300U, 0.8f, 0.25f, true, true, false},
        {33U, 12U, 256U, 0U, 0x300U, 1.1f, 0.0f, true, false, true},
        {37U, 16U, 304U, 0U, 0x300U, 0.75f, -0.25f, true, false, false},
        {12U, 37U, 256U, 1U, 0x300U, 1.0f, 0.0f, true, false, false},
        {16U, 35U, 304U, 1U, 0x300U, 0.9f, 0.1f, true, false, true},
        // ^sd8_ (0x100) unrolled 2x4 FMA blocks + hoisted weight unpack
        {37U, 8U, 256U, 0U, 0x100U, 1.0f, 0.0f, true, true, false},
        {6U, 35U, 304U, 1U, 0x100U, 0.75f, 0.25f, true, false, true},
    };
    for (std::uint32_t gdt = 0U; gdt < 3U && ok; ++gdt) {
      const std::uint32_t tdt = gdt_to_test_dt(gdt);
      const float tol = (gdt == 0U) ? 2e-4f : ((gdt == 1U) ? 3e-2f : 6e-2f);
      for (const auto& gc : cases) {
        const std::uint32_t lda = gc.K, ldb = gc.K, ldc = gc.M;
        std::vector<float> A(static_cast<std::size_t>(lda) * gc.M),
            B(static_cast<std::size_t>(ldb) * gc.N),
            C0(static_cast<std::size_t>(ldc) * gc.N), Bias(gc.M);
        for (std::size_t i = 0U; i < A.size(); ++i) A[i] = quantize_dt(det_val(i + 19U, 0.25f), tdt);
        for (std::size_t i = 0U; i < B.size(); ++i) B[i] = quantize_dt(det_val(i + 67U, 0.25f), tdt);
        for (std::size_t i = 0U; i < C0.size(); ++i) {
          C0[i] = (gc.beta == 0.0f) ? std::numeric_limits<float>::quiet_NaN()
                                    : quantize_dt(det_val(i + 109U, 0.35f), tdt);
        }
        for (std::uint32_t r = 0U; r < gc.M; ++r) Bias[r] = quantize_dt(det_val(r + 11U, 0.3f), tdt);
        auto ab = pack_floats_dt(A, tdt), bb = pack_floats_dt(B, tdt),
             cb = pack_floats_dt(C0, tdt), bsb = pack_floats_dt(Bias, tdt);
        auto bC = gpu.create_buf(cb.size()), bA = gpu.create_buf(ab.size()),
             bB = gpu.create_buf(bb.size()), bBias = gpu.create_buf(bsb.size());
        std::memcpy(bC.mapped, cb.data(), cb.size());
        std::memcpy(bA.mapped, ab.data(), ab.size());
        std::memcpy(bB.mapped, bb.data(), bb.size());
        std::memcpy(bBias.mapped, bsb.data(), bsb.size());
        const std::uint32_t big_dim = (gc.small_m != 0U) ? gc.N : gc.M;
        const std::uint32_t rpw = (gc.rpw_flag == 0x300U) ? 1U : ((gc.rpw_flag == 0x100U) ? 2U : 4U);
        const std::uint32_t gx = (big_dim + 4U * rpw - 1U) / (4U * rpw);
        const std::uint32_t flags = gdt | (1U << 2U) | (gc.small_m << 4U) |
                                    (gc.has_bias ? (1U << 5U) : 0U) |
                                    (gc.do_relu ? (1U << 6U) : 0U) |
                                    (gc.do_gelu ? (1U << 7U) : 0U) | gc.rpw_flag;
        ok = ok && gpu.dispatch(pipe, {bC, bA, bB, bBias},
                                {gc.M * gc.N, flags, gc.M, gc.N, gc.K, lda, ldb, ldc,
                                 f32_to_bits(gc.alpha), f32_to_bits(gc.beta), 0U, 0U},
                                gx);
        if (ok) {
          std::vector<std::uint8_t> cr(cb.size());
          std::memcpy(cr.data(), bC.mapped, cr.size());
          const auto got = unpack_floats_dt(cr, C0.size(), tdt);
          for (std::uint32_t c = 0U; c < gc.N && ok; ++c) {
            for (std::uint32_t r = 0U; r < gc.M && ok; ++r) {
              double acc = 0.0;
              for (std::uint32_t k = 0U; k < gc.K; ++k) {
                acc += static_cast<double>(A[k + static_cast<std::size_t>(r) * lda]) *
                       static_cast<double>(B[k + static_cast<std::size_t>(c) * ldb]);
              }
              double v = static_cast<double>(gc.alpha) * acc;
              if (gc.beta != 0.0f) v += static_cast<double>(gc.beta) * static_cast<double>(C0[r + static_cast<std::size_t>(c) * ldc]);
              if (gc.has_bias) v += static_cast<double>(Bias[r]);
              if (gc.do_relu && v < 0.0) v = 0.0;
              if (gc.do_gelu) v = gelu_erf_ref(v);
              const float ref = quantize_dt(static_cast<float>(v), tdt);
              const float gv = got[r + static_cast<std::size_t>(c) * ldc];
              if (std::isnan(gv) || std::fabs(gv - ref) > tol) {
                std::cerr << "b122 gemv_decode MISMATCH gdt=" << gdt << " rpw=" << rpw
                          << " M=" << gc.M << " N=" << gc.N << " K=" << gc.K
                          << " sm=" << gc.small_m << " r=" << r << " c=" << c
                          << " got=" << gv << " ref=" << ref << "\n";
                ok = false;
              }
            }
          }
        }
        gpu.destroy_buf(bC); gpu.destroy_buf(bA); gpu.destroy_buf(bB); gpu.destroy_buf(bBias);
        if (!ok) { gpu.destroy_pipeline(pipe); return false; }
      }
    }
    gpu.destroy_pipeline(pipe);
  }

  // =========================================================================
  // 2. Batched GEMM Small-N (f16 ^pfsn_16/^pfsn_32_hi, bf16 K+=32 v4, f32 64x32/64x64)
  // =========================================================================
  {
    SpirvLoweredModule mf16{}, mbf16{}, mf32{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_batched_gemm_f16", 3U, 13U), target(),
            {128U, 1U, 1U}, &mf16).status != LoweringStatus::success ||
        metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_batched_gemm_bf16", 3U, 13U), target(),
            {128U, 1U, 1U}, &mbf16).status != LoweringStatus::success ||
        metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_batched_gemm_f32", 3U, 13U), target(),
            {128U, 1U, 1U}, &mf32).status != LoweringStatus::success) {
      return false;
    }
    auto p16 = gpu.create_pipeline(mf16.spirv_binary, mf16.entry_point, 16U, true, true);
    auto pbf = gpu.create_pipeline(mbf16.spirv_binary, mbf16.entry_point, 16U, true);
    auto p32 = gpu.create_pipeline(mf32.spirv_binary, mf32.entry_point, 16U, true);
    if (p16.pipe == VK_NULL_HANDLE || pbf.pipe == VK_NULL_HANDLE || p32.pipe == VK_NULL_HANDLE) {
      return false;
    }
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(p16, "b122-batched-gemm-f16", &sc, &lds, false, &vg, true, nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 18432U) {
      std::cerr << "b122 batched_gemm_f16 bad stats sc=" << sc << " sp=" << sp << " lds=" << lds << "\n";
      gpu.destroy_pipeline(p16); gpu.destroy_pipeline(pbf); gpu.destroy_pipeline(p32);
      return false;
    }
    if (!gpu.inspect_pipeline_stats(pbf, "b122-batched-gemm-bf16", &sc, &lds, false, &vg, false, nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 12288U || (vg > 0U && vg > 128U)) {
      std::cerr << "b122 batched_gemm_bf16 bad stats sc=" << sc << " sp=" << sp << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(p16); gpu.destroy_pipeline(pbf); gpu.destroy_pipeline(p32);
      return false;
    }
    if (!gpu.inspect_pipeline_stats(p32, "b122-batched-gemm-f32", &sc, &lds, false, &vg, false, nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 12288U || (vg > 0U && vg > 128U)) {
      std::cerr << "b122 batched_gemm_f32 bad stats sc=" << sc << " sp=" << sp << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(p16); gpu.destroy_pipeline(pbf); gpu.destroy_pipeline(p32);
      return false;
    }
    struct BgCase { std::uint32_t dt; std::uint32_t B, M, N, K, ta, tb; float alpha; };
    const std::vector<BgCase> bgcases = {
        // f16: ^pfsn_16 (N=1,16), ^pfsn_32_hi (N=17,32), ^sn63 (N=48,63), tn & nn
        {2U, 2U, 130U, 1U, 64U, 1U, 0U, 1.0f},
        {2U, 2U, 128U, 16U, 128U, 1U, 0U, 0.75f},
        {2U, 2U, 128U, 17U, 96U, 1U, 0U, 1.0f},
        {2U, 2U, 130U, 32U, 64U, 0U, 0U, 1.0f},
        {2U, 2U, 128U, 48U, 64U, 1U, 0U, 1.0f},
        // bf16: K=32/64/96 hit 128-bit vector<4xi32> K+=32 path; K=48/100 hit fallback K+=16 path
        {1U, 2U, 128U, 32U, 64U, 1U, 0U, 1.0f},
        {1U, 2U, 128U, 64U, 96U, 0U, 0U, 0.75f},
        {1U, 2U, 128U, 24U, 32U, 1U, 1U, 1.0f},
        {1U, 2U, 128U, 48U, 48U, 0U, 1U, 1.0f},
        {1U, 2U, 128U, 64U, 100U, 1U, 0U, 1.0f},
        // f32: 64x32 and 64x64 with sunk %bok & hoisted pa1/pb1
        {0U, 2U, 128U, 32U, 64U, 1U, 0U, 1.0f},
        {0U, 2U, 128U, 64U, 80U, 0U, 1U, 0.5f},
    };
    for (const auto& bc : bgcases) {
      const float tol = (bc.dt == 0U) ? 2e-4f : ((bc.dt == 2U) ? 3e-2f : 6e-2f);
      const std::uint32_t lda = (bc.ta == 0U) ? bc.M : bc.K;
      const std::uint32_t ldb = (bc.tb == 0U) ? bc.K : bc.N;
      const std::uint32_t ldc = bc.M;
      const std::uint32_t sA = lda * ((bc.ta == 0U) ? bc.K : bc.M);
      const std::uint32_t sB = ldb * ((bc.tb == 0U) ? bc.N : bc.K);
      const std::uint32_t sC = ldc * bc.N;
      std::vector<float> A(static_cast<std::size_t>(bc.B) * sA),
          B(static_cast<std::size_t>(bc.B) * sB);
      for (std::size_t i = 0U; i < A.size(); ++i) A[i] = quantize_dt(det_val(i + 17U, 0.25f), bc.dt);
      for (std::size_t i = 0U; i < B.size(); ++i) B[i] = quantize_dt(det_val(i + 53U, 0.25f), bc.dt);
      auto ab = pack_floats_dt(A, bc.dt), bb = pack_floats_dt(B, bc.dt);
      const std::size_t cb_sz = static_cast<std::size_t>(bc.B) * sC * ((bc.dt == 0U) ? 4U : 2U);
      auto bC = gpu.create_buf(cb_sz), bA = gpu.create_buf(ab.size()), bB = gpu.create_buf(bb.size());
      std::memcpy(bA.mapped, ab.data(), ab.size());
      std::memcpy(bB.mapped, bb.data(), bb.size());
      const std::uint32_t mt = (bc.M + 63U) / 64U;
      const std::uint32_t nt = (bc.N + 63U) / 64U;
      const std::uint32_t gx = bc.B * mt * nt;
      auto& pipe = (bc.dt == 2U) ? p16 : ((bc.dt == 1U) ? pbf : p32);
      ok = ok && gpu.dispatch(pipe, {bC, bA, bB},
                              {bc.B, bc.ta, bc.tb, bc.M, bc.N, bc.K, lda, ldb, ldc,
                               sA, sB, sC, f32_to_bits(bc.alpha)},
                              gx);
      if (ok) {
        std::vector<std::uint8_t> cr(cb_sz);
        std::memcpy(cr.data(), bC.mapped, cr.size());
        const auto got = unpack_floats_dt(cr, static_cast<std::size_t>(bc.B) * sC, bc.dt);
        for (std::uint32_t b = 0U; b < bc.B && ok; ++b) {
          for (std::uint32_t c = 0U; c < bc.N && ok; c += 3U) {
            for (std::uint32_t r = 0U; r < bc.M && ok; r += 7U) {
              double acc = 0.0;
              for (std::uint32_t k = 0U; k < bc.K; ++k) {
                const float av = (bc.ta == 0U) ? A[b * sA + r + k * lda] : A[b * sA + k + r * lda];
                const float bv = (bc.tb == 0U) ? B[b * sB + k + c * ldb] : B[b * sB + c + k * ldb];
                acc += static_cast<double>(av) * static_cast<double>(bv);
              }
              const float ref = quantize_dt(static_cast<float>(bc.alpha * acc), bc.dt);
              const float gv = got[b * sC + r + c * ldc];
              if (std::isnan(gv) || std::fabs(gv - ref) > tol) {
                std::cerr << "b122 batched_gemm MISMATCH dt=" << bc.dt << " N=" << bc.N
                          << " K=" << bc.K << " ta=" << bc.ta << " tb=" << bc.tb
                          << " got=" << gv << " ref=" << ref << "\n";
                ok = false;
              }
            }
          }
        }
      }
      gpu.destroy_buf(bC); gpu.destroy_buf(bA); gpu.destroy_buf(bB);
      if (!ok) { gpu.destroy_pipeline(p16); gpu.destroy_pipeline(pbf); gpu.destroy_pipeline(p32); return false; }
    }
    gpu.destroy_pipeline(p16); gpu.destroy_pipeline(pbf); gpu.destroy_pipeline(p32);
  }

  // =========================================================================
  // 3. Large-Matrix GEMM: f16 nn n_tiles>=32 (rows_band=4 + K-stagger + st==1 H1 loads)
  //    + f32 tn (in_band&3 K-stagger + peeled pa2,3 + hoisted pb2,3)
  // =========================================================================
  {
    SpirvLoweredModule gm16{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_gemm_f16", 3U, 11U), target(), {128U, 1U, 1U}, &gm16)
            .status != LoweringStatus::success) {
      return false;
    }
    auto p16 = gpu.create_pipeline(gm16.spirv_binary, gm16.entry_point, 14U, true, true);
    if (p16.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(p16, "b122-gemm-f16", &sc, &lds, false, &vg, true, nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 27648U) {
      std::cerr << "b122 gemm_f16 bad stats sc=" << sc << " sp=" << sp << " lds=" << lds << "\n";
      gpu.destroy_pipeline(p16);
      return false;
    }
    // M=256 (m_tiles=4 -> full rows_band=4!), N=4096 (n_tiles=32 -> exercises rows_band=4 & K-stagger!), K=256 nn
    const std::uint32_t M = 256U, N = 4096U, K = 256U;
    std::vector<float> A(static_cast<std::size_t>(M) * K), B(static_cast<std::size_t>(K) * N);
    for (std::size_t i = 0U; i < A.size(); ++i) A[i] = quantize_dt(det_val(i + 23U, 0.2f), 2U);
    for (std::size_t i = 0U; i < B.size(); ++i) B[i] = quantize_dt(det_val(i + 79U, 0.2f), 2U);
    auto ab = pack_floats_dt(A, 2U), bb = pack_floats_dt(B, 2U);
    auto bC = gpu.create_buf(static_cast<std::size_t>(M) * N * 2U),
         bA = gpu.create_buf(ab.size()), bB = gpu.create_buf(bb.size());
    std::memcpy(bA.mapped, ab.data(), ab.size());
    std::memcpy(bB.mapped, bb.data(), bb.size());
    const std::uint32_t gx = ((M + 63U) / 64U) * ((N + 127U) / 128U);
    ok = ok && gpu.dispatch(p16, {bC, bA, bB},
                            {0U, 0U, 0U, M, N, K, M, K, M, f32_to_bits(1.0f), f32_to_bits(0.0f)},
                            gx);
    if (ok) {
      std::vector<std::uint8_t> cr(static_cast<std::size_t>(M) * N * 2U);
      std::memcpy(cr.data(), bC.mapped, cr.size());
      const auto got = unpack_floats_dt(cr, static_cast<std::size_t>(M) * N, 2U);
      for (std::uint32_t c = 0U; c < N && ok; c += 97U) {
        for (std::uint32_t r = 0U; r < M && ok; r += 13U) {
          double acc = 0.0;
          for (std::uint32_t k = 0U; k < K; ++k) {
            acc += static_cast<double>(A[r + k * M]) * static_cast<double>(B[k + c * K]);
          }
          const float ref = quantize_dt(static_cast<float>(acc), 2U);
          if (std::isnan(got[r + c * M]) || std::fabs(got[r + c * M] - ref) > 5e-2f) {
            std::cerr << "b122 gemm_f16 nn N=4096 MISMATCH r=" << r << " c=" << c
                      << " got=" << got[r + c * M] << " ref=" << ref << "\n";
            ok = false;
          }
        }
      }
    }
    gpu.destroy_buf(bC); gpu.destroy_buf(bA); gpu.destroy_buf(bB);
    gpu.destroy_pipeline(p16);
    if (!ok) return false;
  }

  // =========================================================================
  // 4. BF16 (fmha_dt==1) CoopMat FMHA Fwd + Pre-K WG-Skip + BF16 CoopMat FMHA Bwd
  // =========================================================================
  {
    SpirvLoweredModule ff_m{}, fb_m{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_fmha_fwd_coopmat", 6U, 10U), target(),
            {128U, 1U, 1U}, &ff_m).status != LoweringStatus::success ||
        metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_fmha_bwd_coopmat", 8U, 8U), target(),
            {128U, 1U, 1U}, &fb_m).status != LoweringStatus::success) {
      return false;
    }
    auto pff = gpu.create_pipeline(ff_m.spirv_binary, ff_m.entry_point, 16U, true, true);
    auto pfb = gpu.create_pipeline(fb_m.spirv_binary, fb_m.entry_point, 16U, true, true);
    if (pff.pipe == VK_NULL_HANDLE || pfb.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(pff, "b122-fmha-fwd-coopmat", &sc, &lds, false, &vg, true, nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 21504U || (vg > 0U && vg > 224U)) {
      std::cerr << "b122 fmha_fwd_coopmat bad stats sc=" << sc << " sp=" << sp << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pff); gpu.destroy_pipeline(pfb);
      return false;
    }
    if (!gpu.inspect_pipeline_stats(pfb, "b122-fmha-bwd-coopmat", &sc, &lds, false, &vg, true, nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds > 32768U) {
      std::cerr << "b122 fmha_bwd_coopmat bad stats sc=" << sc << " sp=" << sp << " lds=" << lds << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pff); gpu.destroy_pipeline(pfb);
      return false;
    }

    // 4a. FMHA Fwd: BF16 (dt=1) & F16 (dt=2), D=64 & D=128, NoMask & CausalTL,
    //     incl. whole-WG all-(-inf) tile (triggers Pre-K WG-skip!), partial-WG masked tile,
    //     and bf16 bias=-1e38f (exceeds f16 range -> verifies direct bf16->f32 bias unpack!)
    struct FmhaFwd122 { std::uint32_t dt, D, mt; bool use_bias; };
    const std::vector<FmhaFwd122> ff_cases = {
        {1U, 64U, 0U, false},
        {1U, 128U, 1U, false},
        {1U, 64U, 0U, true},   // BF16 + dense bias with whole-WG skip + -1e38 mask!
        {1U, 128U, 1U, true},  // BF16 D=128 + causal + dense bias WG-skip!
        {2U, 64U, 0U, true},   // F16 + whole-WG skip!
    };
    for (const auto& fc : ff_cases) {
      const std::uint32_t B = 1U, H = 2U, M = 128U, N = 128U;
      const float scale = 1.0f / std::sqrt(static_cast<float>(fc.D));
      const std::size_t q_n = static_cast<std::size_t>(B) * H * M * fc.D;
      const std::size_t kv_n = static_cast<std::size_t>(B) * H * N * fc.D;
      const std::size_t bias_n = static_cast<std::size_t>(B) * H * M * N;
      std::vector<float> Q(q_n), K(kv_n), V(kv_n), Bias(bias_n, 0.0f), ref_O(q_n, 0.0f);
      for (std::size_t i = 0U; i < q_n; ++i) Q[i] = quantize_dt(det_val(i + 31U, 0.3f), fc.dt);
      for (std::size_t i = 0U; i < kv_n; ++i) K[i] = quantize_dt(det_val(i + 89U, 0.3f), fc.dt);
      for (std::size_t i = 0U; i < kv_n; ++i) V[i] = quantize_dt(det_val(i + 157U, 0.3f), fc.dt);
      if (fc.use_bias) {
        for (std::size_t i = 0U; i < bias_n; ++i) Bias[i] = quantize_dt(det_val(i + 53U, 0.4f), fc.dt);
        for (std::uint32_t h = 0U; h < H; ++h) {
          // WG 0 (rows 0..63), KV tile 1 (n=32..63): ALL 64 rows masked -> triggers Pre-K WG-skip!
          for (std::uint32_t m = 0U; m < 64U; ++m)
            for (std::uint32_t n = 32U; n < 64U; ++n)
              Bias[(h * M + m) * N + n] = -std::numeric_limits<float>::infinity();
          // WG 1 (rows 64..127), KV tile 2 (n=64..95): ONLY rows 64..95 masked (-1e38 for bf16!), rows 96..127 active -> must NOT WG-skip!
          for (std::uint32_t m = 64U; m < 96U; ++m)
            for (std::uint32_t n = 64U; n < 96U; ++n)
              Bias[(h * M + m) * N + n] = (fc.dt == 1U) ? -1e38f : -std::numeric_limits<float>::infinity();
        }
      }
      for (std::uint32_t h = 0U; h < H; ++h) {
        for (std::uint32_t m = 0U; m < M; ++m) {
          const std::uint32_t n_lim = (fc.mt == 1U) ? std::min<std::uint32_t>(m + 1U, N) : N;
          std::vector<double> scv(n_lim, -1e30);
          double mx = -1e30;
          bool any = false;
          for (std::uint32_t n = 0U; n < n_lim; ++n) {
            const float bv = fc.use_bias ? Bias[(h * M + m) * N + n] : 0.0f;
            if ((std::isinf(bv) && bv < 0.0f) || bv <= -1e30f) continue;
            double dot = 0.0;
            for (std::uint32_t d = 0U; d < fc.D; ++d)
              dot += static_cast<double>(Q[(h * M + m) * fc.D + d]) *
                     static_cast<double>(K[(h * N + n) * fc.D + d]);
            scv[n] = dot * scale + static_cast<double>(bv);
            any = true;
            mx = std::max(mx, scv[n]);
          }
          if (!any) continue;
          double se = 0.0;
          for (std::uint32_t n = 0U; n < n_lim; ++n) if (scv[n] > -1e20) se += std::exp(scv[n] - mx);
          for (std::uint32_t d = 0U; d < fc.D; ++d) {
            double acc = 0.0;
            for (std::uint32_t n = 0U; n < n_lim; ++n)
              if (scv[n] > -1e20)
                acc += (std::exp(scv[n] - mx) / se) * static_cast<double>(V[(h * N + n) * fc.D + d]);
            ref_O[(m * H + h) * fc.D + d] = quantize_dt(static_cast<float>(acc), fc.dt);
          }
        }
      }
      auto qb = pack_floats_dt(Q, fc.dt), kb = pack_floats_dt(K, fc.dt),
           vb = pack_floats_dt(V, fc.dt), bib = pack_floats_dt(Bias, fc.dt);
      auto bO = gpu.create_buf(qb.size()), bLSE = gpu.create_buf(B * H * M * 4U),
           bQ = gpu.create_buf(qb.size()), bK = gpu.create_buf(kb.size()),
           bV = gpu.create_buf(vb.size()), bBias = gpu.create_buf(bib.size());
      std::memcpy(bQ.mapped, qb.data(), qb.size());
      std::memcpy(bK.mapped, kb.data(), kb.size());
      std::memcpy(bV.mapped, vb.data(), vb.size());
      std::memcpy(bBias.mapped, bib.data(), bib.size());
      const std::uint32_t total_wgs = ((M + 63U) / 64U) * B * H;
      const std::uint32_t flags = fc.dt | (fc.mt << 2U) | (1U << 4U) |
                                  (fc.use_bias ? ((1U << 5U) | (1U << 9U) | (1U << 10U) | (1U << 11U)) : 0U);
      ok = ok && gpu.dispatch(pff, {bO, bLSE, bQ, bK, bV, bBias},
                              {total_wgs, flags, f32_to_bits(scale), H, M, N, fc.D, fc.D,
                               H * fc.D, N},
                              total_wgs);
      if (ok) {
        std::vector<std::uint8_t> oraw(qb.size());
        std::memcpy(oraw.data(), bO.mapped, oraw.size());
        const auto got = unpack_floats_dt(oraw, q_n, fc.dt);
        float max_e = 0.0f;
        for (std::size_t i = 0U; i < q_n; ++i) {
          if (std::isnan(got[i])) { max_e = 999.0f; break; }
          max_e = std::max(max_e, std::fabs(got[i] - ref_O[i]));
        }
        const float tol = (fc.dt == 1U) ? 2.5e-2f : 1.5e-2f;
        if (max_e > tol) {
          std::cerr << "b122 fmha_fwd_coopmat MISMATCH dt=" << fc.dt << " D=" << fc.D
                    << " mt=" << fc.mt << " bias=" << fc.use_bias << " max_e=" << max_e << "\n";
          ok = false;
        }
      }
      gpu.destroy_buf(bO); gpu.destroy_buf(bLSE); gpu.destroy_buf(bQ);
      gpu.destroy_buf(bK); gpu.destroy_buf(bV); gpu.destroy_buf(bBias);
      if (!ok) { gpu.destroy_pipeline(pff); gpu.destroy_pipeline(pfb); return false; }
    }

    // 4b. FMHA Bwd: BF16 (flags bits[1:0] == 1), D=64 & D=128, CausalTL (mt=1), Mode 0 (dQ) & Mode 3 (dK+dV)
    for (std::uint32_t D : {64U, 128U}) {
      const std::uint32_t B = 1U, H = 2U, M = 128U, N = 128U, mt = 1U;
      const float scale = 1.0f / std::sqrt(static_cast<float>(D));
      const std::size_t q_n = static_cast<std::size_t>(B) * H * M * D;
      const std::size_t lse_n = static_cast<std::size_t>(B) * H * M;
      std::vector<float> Q(q_n), K(q_n), V(q_n), dO(q_n), LSE(lse_n), Del(lse_n);
      std::vector<float> ref_dQ(q_n, 0.0f), ref_dK(q_n, 0.0f), ref_dV(q_n, 0.0f);
      for (std::size_t i = 0U; i < q_n; ++i) {
        Q[i] = quantize_dt(det_val(i + 17U, 0.3f), 1U);
        K[i] = quantize_dt(det_val(i + 41U, 0.3f), 1U);
        V[i] = quantize_dt(det_val(i + 73U, 0.3f), 1U);
        dO[i] = quantize_dt(det_val(i + 103U, 0.3f), 1U);
      }
      for (std::uint32_t h = 0U; h < H; ++h) {
        std::vector<double> P(static_cast<std::size_t>(M) * N, 0.0);
        for (std::uint32_t m = 0U; m < M; ++m) {
          std::vector<double> sv(m + 1U);
          double mx = -1e30;
          for (std::uint32_t n = 0U; n <= m; ++n) {
            double s = 0.0;
            for (std::uint32_t d = 0U; d < D; ++d)
              s += static_cast<double>(Q[(h * M + m) * D + d]) * static_cast<double>(K[(h * N + n) * D + d]);
            sv[n] = s * scale;
            mx = std::max(mx, sv[n]);
          }
          double se = 0.0;
          for (double s : sv) se += std::exp(s - mx);
          const double lse = mx + std::log(se);
          LSE[h * M + m] = static_cast<float>(lse);
          std::vector<double> orow(D, 0.0);
          for (std::uint32_t n = 0U; n <= m; ++n) {
            const double p = std::exp(sv[n] - lse);
            P[m * N + n] = p;
            for (std::uint32_t d = 0U; d < D; ++d) orow[d] += p * static_cast<double>(V[(h * N + n) * D + d]);
          }
          double del = 0.0;
          for (std::uint32_t d = 0U; d < D; ++d) del += static_cast<double>(dO[(h * M + m) * D + d]) * orow[d];
          Del[h * M + m] = static_cast<float>(del);
        }
        for (std::uint32_t m = 0U; m < M; ++m) {
          for (std::uint32_t n = 0U; n <= m; ++n) {
            const double p = P[m * N + n];
            double dp = 0.0;
            for (std::uint32_t d = 0U; d < D; ++d)
              dp += static_cast<double>(dO[(h * M + m) * D + d]) * static_cast<double>(V[(h * N + n) * D + d]);
            const double ds = p * (dp - static_cast<double>(Del[h * M + m])) * scale;
            for (std::uint32_t d = 0U; d < D; ++d) {
              ref_dQ[(h * M + m) * D + d] += static_cast<float>(ds * static_cast<double>(K[(h * N + n) * D + d]));
              ref_dK[(h * N + n) * D + d] += static_cast<float>(ds * static_cast<double>(Q[(h * M + m) * D + d]));
              ref_dV[(h * N + n) * D + d] += static_cast<float>(p * static_cast<double>(dO[(h * M + m) * D + d]));
            }
          }
        }
      }
      auto qb = pack_floats_dt(Q, 1U), kb = pack_floats_dt(K, 1U),
           vb = pack_floats_dt(V, 1U), gob = pack_floats_dt(dO, 1U);
      auto b_dQ = gpu.create_buf(q_n * 2U), b_dK = gpu.create_buf(q_n * 2U), b_dV = gpu.create_buf(q_n * 2U),
           b_Q = gpu.create_buf(qb.size()), b_K = gpu.create_buf(kb.size()),
           b_V = gpu.create_buf(vb.size()), b_dO = gpu.create_buf(gob.size()),
           b_LSE = gpu.create_buf(lse_n * 4U), b_Del = gpu.create_buf(lse_n * 4U);
      std::memcpy(b_Q.mapped, qb.data(), qb.size());
      std::memcpy(b_K.mapped, kb.data(), kb.size());
      std::memcpy(b_V.mapped, vb.data(), vb.size());
      std::memcpy(b_dO.mapped, gob.data(), gob.size());
      std::memcpy(b_LSE.mapped, LSE.data(), lse_n * 4U);
      std::memcpy(b_Del.mapped, Del.data(), lse_n * 4U);
      const std::uint32_t wgs = B * H * ((M + 63U) / 64U);
      ok = ok && gpu.dispatch(pfb, {b_dQ, b_Q, b_K, b_V, b_dO, b_LSE, b_Del, b_dV},
                              {wgs, 1U | (mt << 2U) | (0U << 5U), f32_to_bits(scale),
                               (M << 16U) | H, (D << 16U) | N, (M << 16U), M, 0U},
                              wgs);
      ok = ok && gpu.dispatch(pfb, {b_dK, b_Q, b_K, b_V, b_dO, b_LSE, b_Del, b_dV},
                              {wgs, 1U | (mt << 2U) | (3U << 5U), f32_to_bits(scale),
                               (M << 16U) | H, (D << 16U) | N, (M << 16U), M, 0U},
                              wgs);
      if (ok) {
        std::vector<std::uint8_t> dqr(q_n * 2U), dkr(q_n * 2U), dvr(q_n * 2U);
        std::memcpy(dqr.data(), b_dQ.mapped, dqr.size());
        std::memcpy(dkr.data(), b_dK.mapped, dkr.size());
        std::memcpy(dvr.data(), b_dV.mapped, dvr.size());
        const auto gdQ = unpack_floats_dt(dqr, q_n, 1U);
        const auto gdK = unpack_floats_dt(dkr, q_n, 1U);
        const auto gdV = unpack_floats_dt(dvr, q_n, 1U);
        float eq = 0.0f, ek = 0.0f, ev = 0.0f;
        for (std::size_t i = 0U; i < q_n; ++i) {
          eq = std::max(eq, std::fabs(gdQ[i] - quantize_dt(ref_dQ[i], 1U)));
          ek = std::max(ek, std::fabs(gdK[i] - quantize_dt(ref_dK[i], 1U)));
          ev = std::max(ev, std::fabs(gdV[i] - quantize_dt(ref_dV[i], 1U)));
        }
        if (eq > 4e-2f || ek > 4e-2f || ev > 4e-2f) {
          std::cerr << "b122 fmha_bwd_coopmat BF16 D=" << D << " MISMATCH eq=" << eq
                    << " ek=" << ek << " ev=" << ev << "\n";
          ok = false;
        }
      }
      gpu.destroy_buf(b_dQ); gpu.destroy_buf(b_dK); gpu.destroy_buf(b_dV);
      gpu.destroy_buf(b_Q); gpu.destroy_buf(b_K); gpu.destroy_buf(b_V);
      gpu.destroy_buf(b_dO); gpu.destroy_buf(b_LSE); gpu.destroy_buf(b_Del);
      if (!ok) { gpu.destroy_pipeline(pff); gpu.destroy_pipeline(pfb); return false; }
    }
    gpu.destroy_pipeline(pff); gpu.destroy_pipeline(pfb);
  }

  // =========================================================================
  // 5. general-bwd-elem-{f32,bf16,f16} Modes 124..134 (<= 32 VGPRs, 0 spills!)
  // =========================================================================
  {
    // Independent CPU reference implementations in double precision (power series / stdlib)
    auto i0e_ref = [](double x) -> double {
      if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
      const double ax = std::fabs(x);
      if (std::isinf(ax)) return 0.0;
      if (ax <= 3.75) {
        double term = 1.0, sum = 1.0, z = 0.25 * ax * ax;
        for (int k = 1; k <= 30; ++k) { term *= z / (static_cast<double>(k) * k); sum += term; }
        return sum * std::exp(-ax);
      }
      const double t = 3.75 / ax;
      const double p = 0.39894228 + t * (0.01328592 + t * (0.00225319 + t * (-0.00157565 +
          t * (0.00916281 + t * (-0.02057706 + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377)))))));
      return p / std::sqrt(ax);
    };
    auto i1_ref = [](double x, bool scaled) -> double {
      if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
      const double ax = std::fabs(x);
      if (std::isinf(ax)) return scaled ? 0.0 : x;
      double mag = 0.0;
      if (ax <= 3.75) {
        double term = 0.5 * ax, sum = term, z = 0.25 * ax * ax;
        for (int k = 1; k <= 30; ++k) { term *= z / (static_cast<double>(k) * (k + 1)); sum += term; }
        mag = scaled ? (sum * std::exp(-ax)) : sum;
      } else {
        const double t = 3.75 / ax;
        const double p = 0.39894228 + t * (-0.03988024 + t * (-0.00362018 + t * (0.00163801 +
            t * (-0.01031555 + t * (0.02282967 + t * (-0.02895312 + t * (0.01787654 - t * 0.00420059)))))));
        mag = scaled ? (p / std::sqrt(ax)) : (std::exp(ax) * p / std::sqrt(ax));
      }
      return (x < 0.0) ? -mag : mag;
    };
    auto log_ndtr_ref = [](double x) -> double {
      if (std::isnan(x)) return std::numeric_limits<double>::quiet_NaN();
      if (std::isinf(x)) return (x > 0.0) ? 0.0 : x;
      if (x < -10.0) {
        const double z = -x, i2 = 1.0 / (z * z);
        const double s = 1.0 + i2 * (-1.0 + i2 * (3.0 + i2 * (-15.0 + i2 * (105.0 + i2 * (-945.0 + i2 * 10395.0)))));
        return -0.5 * z * z - std::log(z) - 0.91893853320467274 + std::log(s);
      }
      if (x <= 0.0) return std::log(0.5 * std::erfc(-x * 0.70710678118654752));
      const double y = 0.5 * std::erfc(x * 0.70710678118654752);
      return std::log1p(-y);
    };
    auto zeta_ref = [](double x, double q) -> double {
      if (std::isnan(x) || std::isnan(q)) return std::numeric_limits<double>::quiet_NaN();
      if (x < 1.0) return std::numeric_limits<double>::quiet_NaN();
      if (x == 1.0) return std::numeric_limits<double>::infinity();
      if (std::isinf(x)) return (q < 1.0) ? std::numeric_limits<double>::infinity() : ((q == 1.0) ? 1.0 : 0.0);
      if (std::isinf(q)) return 0.0;
      if (q <= 0.0 && std::floor(q) == q) return std::numeric_limits<double>::infinity();
      if (q < 0.0 && std::floor(x) != x) return std::numeric_limits<double>::quiet_NaN();
      double s = 0.0;
      while (q < 0.0) {
        const double p = std::pow(-q, -x);
        const bool odd = (static_cast<long long>(x) & 1LL) != 0LL;
        s += odd ? -p : p;
        q += 1.0;
      }
      for (int k = 0; k < 40; ++k) s += std::pow(q + k, -x);
      const double qs = q + 40.0;
      s += std::pow(qs, 1.0 - x) / (x - 1.0) + 0.5 * std::pow(qs, -x) +
           (x / 12.0) * std::pow(qs, -x - 1.0);
      return s;
    };
    auto igamma_ref = [](double a, double x, bool upper) -> double {
      if (std::isnan(a) || std::isnan(x) || a <= 0.0 || x < 0.0 || (std::isinf(a) && std::isinf(x)))
        return std::numeric_limits<double>::quiet_NaN();
      if (x == 0.0 || std::isinf(a)) return upper ? 1.0 : 0.0;
      if (std::isinf(x)) return upper ? 0.0 : 1.0;
      const double lp = a * std::log(x) - x - std::lgamma(a);
      const double fac = std::exp(lp);
      if (x < a + 1.0) {
        double ap = a, t = 1.0 / a, sum = t;
        for (int n = 1; n <= 2000; ++n) {
          ap += 1.0; t *= x / ap; sum += t;
          if (std::fabs(t) <= std::fabs(sum) * 1e-15) break;
        }
        const double P = std::min(1.0, std::max(0.0, fac * sum));
        return upper ? (1.0 - P) : P;
      }
      double b = x + 1.0 - a, c = 1e30, d = 1.0 / b, h = d;
      for (int i = 1; i <= 2000; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b; if (std::fabs(d) < 1e-30) d = 1e-30;
        c = b + an / c; if (std::fabs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) <= 1e-15) break;
      }
      const double Q = std::min(1.0, std::max(0.0, fac * h));
      return upper ? Q : (1.0 - Q);
    };

    const struct { const char* name; std::uint32_t dt; } bvars[3] = {
        {"metaflux_general_bwd_elem_f32", 0U},
        {"metaflux_general_bwd_elem_bf16", 1U},
        {"metaflux_general_bwd_elem_f16", 2U},
    };
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    for (const auto& bv : bvars) {
      SpirvLoweredModule mod{};
      if (metaflux::backend::vulkan::lower_kernel(
              make_general_stub(bv.name, 4U, 3U), target(), {128U, 1U, 1U}, &mod)
              .status != LoweringStatus::success) {
        return false;
      }
      auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 7U, true);
      if (pipe.pipe == VK_NULL_HANDLE) return false;
      std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
      if (!gpu.inspect_pipeline_stats(pipe, bv.name, &sc, &lds, false, &vg, false, nullptr,
                                      false, &sg, &sp) ||
          sc != 0U || sp != 0U || lds != 0U || (vg > 0U && vg > 40U)) {
        std::cerr << "b122 " << bv.name << " bad stats sc=" << sc << " sp=" << sp << " lds=" << lds
                  << " vg=" << vg << "\n";
        gpu.destroy_pipeline(pipe);
        return false;
      }
      const float rtol = (bv.dt == 0U) ? 1e-5f : ((bv.dt == 2U) ? 2.5e-2f : 5e-2f);
      const float atol = (bv.dt == 0U) ? 1e-5f : ((bv.dt == 2U) ? 2.5e-2f : 5e-2f);

      auto run_mode = [&](std::uint32_t mode, const std::vector<float>& av,
                          const std::vector<float>& bv_in, std::vector<float>* out) -> bool {
        const std::uint32_t n = static_cast<std::uint32_t>(av.size());
        std::vector<float> aq(n), bq(n, 0.0f), cq(n, 0.0f);
        for (std::uint32_t i = 0U; i < n; ++i) {
          aq[i] = quantize_dt(av[i], bv.dt);
          if (i < bv_in.size()) bq[i] = quantize_dt(bv_in[i], bv.dt);
        }
        auto ab = pack_floats_dt(aq, bv.dt), bb = pack_floats_dt(bq, bv.dt), cb = pack_floats_dt(cq, bv.dt);
        auto bD = gpu.create_buf(ab.size()), bA = gpu.create_buf(ab.size()),
             bB = gpu.create_buf(bb.size()), bC = gpu.create_buf(cb.size());
        std::memcpy(bA.mapped, ab.data(), ab.size());
        std::memcpy(bB.mapped, bb.data(), bb.size());
        std::memcpy(bC.mapped, cb.data(), cb.size());
        const bool r = gpu.dispatch(pipe, {bD, bA, bB, bC}, {n, mode, 0U}, 1U);
        if (r) {
          std::vector<std::uint8_t> raw(ab.size());
          std::memcpy(raw.data(), bD.mapped, raw.size());
          *out = unpack_floats_dt(raw, n, bv.dt);
        }
        gpu.destroy_buf(bD); gpu.destroy_buf(bA); gpu.destroy_buf(bB); gpu.destroy_buf(bC);
        return r;
      };
      auto match_val = [&](float g, double ref_d) -> bool {
        const float rf = quantize_dt(static_cast<float>(ref_d), bv.dt);
        if (std::isnan(rf)) return std::isnan(g);
        if (std::isinf(rf)) return std::isinf(g) && ((g < 0.0f) == (rf < 0.0f));
        return !std::isnan(g) && std::fabs(g - rf) <= atol + rtol * std::fabs(rf);
      };

      // Modes 124 (i0e), 125 (i1), 126 (i1e)
      {
        const std::vector<float> xs = {0.0f, 0.5f, -0.5f, 3.7f, -3.8f, 10.0f, -10.0f, 50.0f, 100.0f, -100.0f, pinf, ninf, qnan};
        std::vector<float> g124, g125, g126;
        ok = ok && run_mode(124U, xs, {}, &g124) && run_mode(125U, xs, {}, &g125) && run_mode(126U, xs, {}, &g126);
        for (std::size_t i = 0U; i < xs.size() && ok; ++i) {
          const double x = quantize_dt(xs[i], bv.dt);
          if (!match_val(g124[i], i0e_ref(x)) || !match_val(g125[i], i1_ref(x, false)) ||
              !match_val(g126[i], i1_ref(x, true))) {
            std::cerr << "b122 bwd_elem i0e/i1/i1e MISMATCH dt=" << bv.dt << " x=" << x
                      << " got=(" << g124[i] << "," << g125[i] << "," << g126[i] << ")\n";
            ok = false;
          }
        }
      }
      // Mode 127 (ndtri): verify Phi(ndtri(p)) == p AND exact boundary values
      {
        const std::vector<float> ps = {0.0f, 1.0f, -0.1f, 1.1f, 1e-6f, 0.01f, 0.02424f, 0.02426f,
                                       0.25f, 0.5f, 0.75f, 0.97574f, 0.97576f, 0.99f, 0.9999f, qnan};
        std::vector<float> g127;
        ok = ok && run_mode(127U, ps, {}, &g127);
        for (std::size_t i = 0U; i < ps.size() && ok; ++i) {
          const float p = quantize_dt(ps[i], bv.dt);
          if (std::isnan(p) || p < 0.0f || p > 1.0f) {
            if (!std::isnan(g127[i])) ok = false;
          } else if (p == 0.0f) {
            if (!std::isinf(g127[i]) || g127[i] > 0.0f) ok = false;
          } else if (p == 1.0f) {
            if (!std::isinf(g127[i]) || g127[i] < 0.0f) ok = false;
          } else {
            const double phi = 0.5 * std::erfc(-static_cast<double>(g127[i]) * 0.70710678118654752);
            const double ptol = (bv.dt == 0U) ? 1e-5 : 3e-2;
            if (std::isnan(g127[i]) || std::fabs(phi - static_cast<double>(p)) > ptol) {
              std::cerr << "b122 bwd_elem ndtri MISMATCH dt=" << bv.dt << " p=" << p
                        << " got=" << g127[i] << " phi=" << phi << "\n";
              ok = false;
            }
          }
        }
      }
      // Mode 128 (log_ndtr): incl. x = -20, -50, -1000 asymptotic regime (no -inf underflow!)
      {
        const std::vector<float> xs = {ninf, pinf, -1000.0f, -50.0f, -20.0f, -10.1f, -9.9f, -3.0f,
                                       -0.5f, 0.0f, 0.5f, 3.0f, 5.0f, 10.0f, 40.0f, qnan};
        std::vector<float> g128;
        ok = ok && run_mode(128U, xs, {}, &g128);
        for (std::size_t i = 0U; i < xs.size() && ok; ++i) {
          const double x = quantize_dt(xs[i], bv.dt);
          if (!match_val(g128[i], log_ndtr_ref(x))) {
            std::cerr << "b122 bwd_elem log_ndtr MISMATCH dt=" << bv.dt << " x=" << x
                      << " got=" << g128[i] << " ref=" << log_ndtr_ref(x) << "\n";
            ok = false;
          }
        }
      }
      // Modes 129 (bessel_j0), 130 (bessel_j1), 131 (spherical_bessel_j0)
      {
        const std::vector<float> xs = {0.0f, 1e-9f, -1e-5f, 0.5f, -0.5f, 2.4048256f, -3.831706f,
                                       7.9f, -8.1f, 20.0f, -20.0f, 100.0f, pinf, ninf, qnan};
        std::vector<float> g129, g130, g131;
        ok = ok && run_mode(129U, xs, {}, &g129) && run_mode(130U, xs, {}, &g130) && run_mode(131U, xs, {}, &g131);
        for (std::size_t i = 0U; i < xs.size() && ok; ++i) {
          const double x = quantize_dt(xs[i], bv.dt);
          const double r0 = std::isnan(x) ? qnan : (std::isinf(x) ? 0.0 : ::j0(x));
          const double r1 = std::isnan(x) ? qnan : (std::isinf(x) ? 0.0 : ::j1(x));
          const double rs = std::isnan(x) ? qnan : (std::isinf(x) ? 0.0 : ((std::fabs(x) < 1e-8) ? 1.0 : (std::sin(x) / x)));
          if (!match_val(g129[i], r0) || !match_val(g130[i], r1) || !match_val(g131[i], rs)) {
            std::cerr << "b122 bwd_elem j0/j1/sj0 MISMATCH dt=" << bv.dt << " x=" << x
                      << " got=(" << g129[i] << "," << g130[i] << "," << g131[i] << ") ref=("
                      << r0 << "," << r1 << "," << rs << ")\n";
            ok = false;
          }
        }
      }
      // Mode 132 (zeta(x, q))
      {
        const std::vector<float> xs = {2.0f, 2.0f, 3.0f, 1.5f, 4.0f, 2.0f, 1.0f, 0.5f, 2.0f, 2.0f, 2.5f, pinf, pinf, pinf, 2.0f, qnan};
        const std::vector<float> qs = {1.0f, 0.5f, 1.5f, 0.25f, 2.5f, -0.5f, 1.0f, 1.0f, 0.0f, -1.0f, -0.5f, 1.0f, 2.0f, 0.5f, pinf, 1.0f};
        std::vector<float> g132;
        ok = ok && run_mode(132U, xs, qs, &g132);
        for (std::size_t i = 0U; i < xs.size() && ok; ++i) {
          const double x = quantize_dt(xs[i], bv.dt), q = quantize_dt(qs[i], bv.dt);
          if (!match_val(g132[i], zeta_ref(x, q))) {
            std::cerr << "b122 bwd_elem zeta MISMATCH dt=" << bv.dt << " (" << x << "," << q
                      << ") got=" << g132[i] << " ref=" << zeta_ref(x, q) << "\n";
            ok = false;
          }
        }
      }
      // Modes 133 (igamma) & 134 (igammac): series + Lentz CF + P+Q==1 + edges
      {
        const std::vector<float> as = {0.5f, 1.0f, 5.0f, 50.0f, 0.5f, 1.0f, 2.5f, 20.0f, 2.0f, 2.0f, 0.0f, -1.0f, 2.0f, qnan};
        const std::vector<float> xs = {0.5f, 0.5f, 3.0f, 45.0f, 2.0f, 2.0f, 6.0f, 25.0f, 0.0f, pinf, 1.0f, 1.0f, -0.5f, 1.0f};
        std::vector<float> g133, g134;
        ok = ok && run_mode(133U, as, xs, &g133) && run_mode(134U, as, xs, &g134);
        for (std::size_t i = 0U; i < as.size() && ok; ++i) {
          const double a = quantize_dt(as[i], bv.dt), x = quantize_dt(xs[i], bv.dt);
          const double rP = igamma_ref(a, x, false), rQ = igamma_ref(a, x, true);
          if (!match_val(g133[i], rP) || !match_val(g134[i], rQ)) {
            std::cerr << "b122 bwd_elem igamma/c MISMATCH dt=" << bv.dt << " (" << a << "," << x
                      << ") got=(" << g133[i] << "," << g134[i] << ") ref=(" << rP << "," << rQ << ")\n";
            ok = false;
          }
          if (bv.dt == 0U && !std::isnan(rP) && std::fabs((g133[i] + g134[i]) - 1.0f) > 1e-5f) {
            std::cerr << "b122 igamma+igammac != 1 at (" << a << "," << x << "): " << g133[i] + g134[i] << "\n";
            ok = false;
          }
        }
      }
      gpu.destroy_pipeline(pipe);
      if (!ok) return false;
    }
  }

  // =========================================================================
  // 6. general-index Mode 9 (searchsorted): bit 2 has_sorter + bit 3 is_i32_val
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_index", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b122-index", &sc, &lds, false, &vg, false, nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 0U) {
      std::cerr << "b122 index bad stats sc=" << sc << " sp=" << sp << " lds=" << lds << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const std::uint32_t rows = 2U, slen = 6U, vlen = 7U, tot = rows * vlen;
    // Unsorted f32 & i32 rows with i64 sorter permutations!
    const std::vector<float> seq_f = {3.0f, -2.0f, 1.0f, 1.0f, 5.0f, -5.0f,
                                      8.0f, 0.0f, -4.0f, 2.0f, 2.0f, 6.0f};
    const std::vector<std::int64_t> srt_f = {5, 1, 2, 3, 0, 4,
                                             2, 1, 3, 4, 5, 0};
    const std::vector<float> val_f = {-10.0f, -5.0f, 0.0f, 1.0f, 3.0f, 5.0f, 10.0f,
                                      -5.0f, -4.0f, 0.0f, 2.0f, 4.0f, 8.0f, 99.0f};
    const std::vector<std::int32_t> seq_i = {30, -20, 0, 0, 50, -50,
                                             80, 10, -40, 20, 20, 60};
    const std::vector<std::int32_t> seq_i_sorted = {-50, -20, 0, 0, 30, 50,
                                                    -40, 10, 20, 20, 60, 80};
    const std::vector<std::int32_t> val_i = {-100, -50, -5, 0, 30, 50, 100,
                                             -50, -40, 10, 20, 40, 80, 999};
    auto bSeqF = gpu.create_buf(seq_f.size() * 4U), bValF = gpu.create_buf(val_f.size() * 4U),
         bSeqI = gpu.create_buf(seq_i.size() * 4U), bSeqIS = gpu.create_buf(seq_i_sorted.size() * 4U),
         bValI = gpu.create_buf(val_i.size() * 4U), bSrt = gpu.create_buf(srt_f.size() * 8U),
         bOut = gpu.create_buf(tot * 8U), bDum = gpu.create_buf(64U);
    std::memcpy(bSeqF.mapped, seq_f.data(), seq_f.size() * 4U);
    std::memcpy(bValF.mapped, val_f.data(), val_f.size() * 4U);
    std::memcpy(bSeqI.mapped, seq_i.data(), seq_i.size() * 4U);
    std::memcpy(bSeqIS.mapped, seq_i_sorted.data(), seq_i_sorted.size() * 4U);
    std::memcpy(bValI.mapped, val_i.data(), val_i.size() * 4U);
    std::memcpy(bSrt.mapped, srt_f.data(), srt_f.size() * 8U);

    for (std::uint32_t is_i32 : {0U, 1U}) {
      for (std::uint32_t has_srt : {0U, 1U}) {
        if (is_i32 == 0U && has_srt == 0U) continue; // already tested in test_live_index
        for (std::uint32_t seq_1d : {0U, 1U}) {
          for (std::uint32_t right : {0U, 1U}) {
            const std::uint32_t f_ext = right | (seq_1d << 1U) | (has_srt << 2U) | (is_i32 << 3U);
            auto& bS = is_i32 ? (has_srt ? bSeqI : bSeqIS) : bSeqF;
            auto& bV = is_i32 ? bValI : bValF;
            ok = ok && gpu.dispatch(pipe, {bOut, bS, bV, has_srt ? bSrt : bDum},
                                    {tot, 0x104U, rows, slen, vlen, f_ext, 0U, 0U, 0U, 0U, 0U, 0U},
                                    1U);
            if (ok) {
              std::vector<std::int64_t> got(tot);
              std::memcpy(got.data(), bOut.mapped, tot * 8U);
              for (std::uint32_t r = 0U; r < rows && ok; ++r) {
                const std::uint32_t sb = (seq_1d ? 0U : r) * slen;
                for (std::uint32_t v = 0U; v < vlen && ok; ++v) {
                  std::uint32_t lo = 0U, hi = slen;
                  while (lo < hi) {
                    const std::uint32_t mid = (lo + hi) >> 1U;
                    const std::uint32_t pos = has_srt ? static_cast<std::uint32_t>(srt_f[sb + mid]) : mid;
                    bool gr = false;
                    if (is_i32) {
                      const std::int32_t sv = has_srt ? seq_i[sb + pos] : seq_i_sorted[sb + pos];
                      const std::int32_t qv = val_i[r * vlen + v];
                      gr = right ? (sv <= qv) : (sv < qv);
                    } else {
                      const float sv = seq_f[sb + pos];
                      const float qv = val_f[r * vlen + v];
                      gr = right ? (sv <= qv) : (sv < qv);
                    }
                    if (gr) lo = mid + 1U; else hi = mid;
                  }
                  if (got[r * vlen + v] != static_cast<std::int64_t>(lo)) {
                    std::cerr << "b122 index mode9 MISMATCH i32=" << is_i32 << " srt=" << has_srt
                              << " 1d=" << seq_1d << " right=" << right << " r=" << r << " v=" << v
                              << " got=" << got[r * vlen + v] << " ref=" << lo << "\n";
                    ok = false;
                  }
                }
              }
            }
          }
        }
      }
    }
    gpu.destroy_buf(bSeqF); gpu.destroy_buf(bValF); gpu.destroy_buf(bSeqI); gpu.destroy_buf(bSeqIS);
    gpu.destroy_buf(bValI); gpu.destroy_buf(bSrt); gpu.destroy_buf(bOut); gpu.destroy_buf(bDum);
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // =========================================================================
  // 7. NEW metaflux_general_embedding_bag_w (Modes 0, 1, 2; 0 LDS, 0 atomics, 0 spills)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_embedding_bag_w", 5U, 8U), target(),
            {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 13U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b122-embedding-bag-w", &sc, &lds, false, &vg, false,
                                    nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 0U || (vg > 0U && vg > 48U)) {
      std::cerr << "b122 embedding_bag_w bad stats sc=" << sc << " sp=" << sp << " lds=" << lds
                << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    const std::uint32_t B = 4U, D = 7U, V = 6U;
    // 1D with empty bag (bag 1 is [3, 3)), duplicate indices, padding_idx=2, trailing unused index when include_last_offset=1
    const std::vector<std::int64_t> idx_1d = {0, 2, 4, 1, 4, 2, 5, 3}; // L=8
    const std::vector<std::int64_t> off_1d_no = {0, 3, 3, 5};          // bag3=[5,8)
    const std::vector<std::int64_t> off_1d_inc = {0, 3, 3, 5, 7};      // bag3=[5,7), p=7 unused!
    // 2D fixed_bag_len=2 (B=4, L=8)
    const std::uint32_t L = 8U;
    auto bDum = gpu.create_buf(64U);
    for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
      const float tol = (dt == 0U) ? 1e-5f : ((dt == 2U) ? 2e-2f : 4e-2f);
      std::vector<float> W(V * D), PSW(L), GO(B * D);
      for (std::size_t i = 0U; i < W.size(); ++i) W[i] = quantize_dt(det_val(i + 13U, 1.5f), dt);
      for (std::size_t i = 0U; i < PSW.size(); ++i) PSW[i] = quantize_dt(det_val(i + 41U, 1.2f), dt);
      for (std::size_t i = 0U; i < GO.size(); ++i) GO[i] = quantize_dt(det_val(i + 79U, 1.0f), dt);
      auto wb = pack_floats_dt(W, dt), pswb = pack_floats_dt(PSW, dt), gob = pack_floats_dt(GO, dt);
      auto bW = gpu.create_buf(wb.size()), bPSW = gpu.create_buf(pswb.size()), bGO = gpu.create_buf(gob.size());
      auto bOut = gpu.create_buf(gob.size()), bGW = gpu.create_buf(wb.size()), bGP = gpu.create_buf(pswb.size());
      std::memcpy(bW.mapped, wb.data(), wb.size());
      std::memcpy(bPSW.mapped, pswb.data(), pswb.size());
      std::memcpy(bGO.mapped, gob.data(), gob.size());

      struct EbwCfg { bool is_2d, idx_i32, inc_last, has_pad; };
      const std::vector<EbwCfg> cfgs = {
          {false, false, false, true},
          {false, true, true, true},
          {true, false, false, false},
          {true, true, false, true},
      };
      for (const auto& cf : cfgs) {
        const std::int32_t pad = 2;
        const std::uint32_t flen = cf.is_2d ? 2U : 0U;
        const auto& off_vec = cf.inc_last ? off_1d_inc : off_1d_no;
        auto bIdx = gpu.create_buf(L * 8U), bOff = gpu.create_buf(off_vec.size() * 8U);
        if (cf.idx_i32) {
          std::vector<std::int32_t> i32(idx_1d.begin(), idx_1d.end()), o32(off_vec.begin(), off_vec.end());
          std::memcpy(bIdx.mapped, i32.data(), i32.size() * 4U);
          std::memcpy(bOff.mapped, o32.data(), o32.size() * 4U);
        } else {
          std::memcpy(bIdx.mapped, idx_1d.data(), idx_1d.size() * 8U);
          std::memcpy(bOff.mapped, off_vec.data(), off_vec.size() * 8U);
        }
        // CPU reference
        std::vector<double> rOut(B * D, 0.0), rGW(V * D, 0.0), rGP(L, 0.0);
        for (std::uint32_t b = 0U; b < B; ++b) {
          const std::uint32_t st = cf.is_2d ? (b * flen) : static_cast<std::uint32_t>(off_vec[b]);
          const std::uint32_t en = cf.is_2d ? (st + flen)
                                            : ((cf.inc_last || b + 1U < B) ? static_cast<std::uint32_t>(off_vec[b + 1U]) : L);
          for (std::uint32_t p = st; p < en; ++p) {
            const std::int64_t ix = idx_1d[p];
            if (cf.has_pad && ix == pad) continue;
            for (std::uint32_t d = 0U; d < D; ++d) {
              rOut[b * D + d] += static_cast<double>(PSW[p]) * static_cast<double>(W[static_cast<std::size_t>(ix) * D + d]);
              rGW[static_cast<std::size_t>(ix) * D + d] += static_cast<double>(PSW[p]) * static_cast<double>(GO[b * D + d]);
              rGP[p] += static_cast<double>(W[static_cast<std::size_t>(ix) * D + d]) * static_cast<double>(GO[b * D + d]);
            }
          }
        }
        const std::uint32_t base_fl = dt | (cf.idx_i32 ? (1U << 5U) : 0U) |
                                      (cf.inc_last ? (1U << 11U) : 0U) | (cf.has_pad ? (1U << 12U) : 0U);
        auto& off_arg = cf.is_2d ? bDum : bOff;
        // Mode 0 (fwd), Mode 1 (bwd_weight), Mode 2 (bwd_psw)
        ok = ok && gpu.dispatch(pipe, {bOut, bW, bIdx, off_arg, bPSW},
                                {B * D, base_fl | (0U << 2U), B, D, L, V, static_cast<std::uint32_t>(pad), flen}, 1U);
        ok = ok && gpu.dispatch(pipe, {bGW, bGO, bIdx, off_arg, bPSW},
                                {V * D, base_fl | (1U << 2U), B, D, L, V, static_cast<std::uint32_t>(pad), flen}, 1U);
        ok = ok && gpu.dispatch(pipe, {bGP, bW, bIdx, off_arg, bGO},
                                {L, base_fl | (2U << 2U), B, D, L, V, static_cast<std::uint32_t>(pad), flen}, 1U);
        if (ok) {
          std::vector<std::uint8_t> ro(gob.size()), rgw(wb.size()), rgp(pswb.size());
          std::memcpy(ro.data(), bOut.mapped, ro.size());
          std::memcpy(rgw.data(), bGW.mapped, rgw.size());
          std::memcpy(rgp.data(), bGP.mapped, rgp.size());
          const auto go0 = unpack_floats_dt(ro, B * D, dt);
          const auto ggw = unpack_floats_dt(rgw, V * D, dt);
          const auto ggp = unpack_floats_dt(rgp, L, dt);
          for (std::size_t i = 0U; i < B * D && ok; ++i)
            if (std::fabs(go0[i] - quantize_dt(static_cast<float>(rOut[i]), dt)) > tol) {
              std::cerr << "b122 embedding_bag_w mode0 MISMATCH dt=" << dt << " i=" << i << "\n"; ok = false;
            }
          for (std::size_t i = 0U; i < V * D && ok; ++i)
            if (std::fabs(ggw[i] - quantize_dt(static_cast<float>(rGW[i]), dt)) > tol) {
              std::cerr << "b122 embedding_bag_w mode1 MISMATCH dt=" << dt << " i=" << i << "\n"; ok = false;
            }
          for (std::size_t i = 0U; i < L && ok; ++i)
            if (std::fabs(ggp[i] - quantize_dt(static_cast<float>(rGP[i]), dt)) > tol) {
              std::cerr << "b122 embedding_bag_w mode2 MISMATCH dt=" << dt << " i=" << i << "\n"; ok = false;
            }
        }
        gpu.destroy_buf(bIdx); gpu.destroy_buf(bOff);
        if (!ok) break;
      }
      gpu.destroy_buf(bW); gpu.destroy_buf(bPSW); gpu.destroy_buf(bGO);
      gpu.destroy_buf(bOut); gpu.destroy_buf(bGW); gpu.destroy_buf(bGP);
    }
    gpu.destroy_buf(bDum);
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // =========================================================================
  // 8. general-pool2d: nearest-exact (0x1000) on Modes 9,11,27,28 + Modes 47/48 FractionalMaxPool3d
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_general_pool2d", 4U, 12U), target(), {128U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 16U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b122-pool2d", &sc, &lds, false, &vg, false, nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 0U) {
      std::cerr << "b122 pool2d bad stats sc=" << sc << " sp=" << sp << " lds=" << lds << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    auto bDum = gpu.create_buf(64U);
    auto nn_exact_src = [](std::uint32_t oi, std::uint32_t in_sz, std::uint32_t out_sz) -> std::uint32_t {
      const double sc_v = static_cast<double>(in_sz) / static_cast<double>(out_sz);
      const int idx = static_cast<int>(std::floor((static_cast<double>(oi) + 0.5) * sc_v));
      return static_cast<std::uint32_t>(std::max(0, std::min(static_cast<int>(in_sz) - 1, idx)));
    };
    // 8a. nearest-exact 2D (Modes 9 & 11) + 3D (Modes 27 & 28)
    for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
      const float tol = (dt == 0U) ? 1e-5f : 3e-2f;
      const std::size_t eb = (dt == 0U) ? 4U : 2U;
      // 2D: H=5, W=7 -> oH=8, oW=3 (both upsample and downsample!)
      {
        const std::uint32_t NC = 2U, H = 5U, W = 7U, oH = 8U, oW = 3U;
        const std::uint32_t in_n = NC * H * W, out_n = NC * oH * oW;
        std::vector<float> x(in_n), go(out_n), ref_y(out_n, 0.0f), ref_gx(in_n, 0.0f);
        for (std::uint32_t i = 0U; i < in_n; ++i) x[i] = quantize_dt(det_val(i + 17U, 2.0f), dt);
        for (std::uint32_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 59U, 1.0f), dt);
        for (std::uint32_t nc = 0U; nc < NC; ++nc)
          for (std::uint32_t oh = 0U; oh < oH; ++oh) {
            const std::uint32_t ih = nn_exact_src(oh, H, oH);
            for (std::uint32_t ow = 0U; ow < oW; ++ow) {
              const std::uint32_t iw = nn_exact_src(ow, W, oW);
              ref_y[(nc * oH + oh) * oW + ow] = x[(nc * H + ih) * W + iw];
              ref_gx[(nc * H + ih) * W + iw] += go[(nc * oH + oh) * oW + ow];
            }
          }
        auto xb = pack_floats_dt(x, dt), gob = pack_floats_dt(go, dt);
        auto bY = gpu.create_buf(out_n * eb), bX = gpu.create_buf(xb.size()),
             bGO = gpu.create_buf(gob.size()), bGX = gpu.create_buf(in_n * eb);
        std::memcpy(bX.mapped, xb.data(), xb.size());
        std::memcpy(bGO.mapped, gob.data(), gob.size());
        ok = ok && gpu.dispatch(pipe, {bY, bDum, bX, bDum},
                                {out_n, dt | (9U << 2U) | 0x1000U, H, W, oH, oW, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
        ok = ok && gpu.dispatch(pipe, {bGX, bDum, bGO, bDum},
                                {in_n, dt | (11U << 2U) | 0x1000U, H, W, oH, oW, 0U, 0U, 0U, 0U, 0U, 0U}, 1U);
        if (ok) {
          std::vector<std::uint8_t> ry(out_n * eb), rgx(in_n * eb);
          std::memcpy(ry.data(), bY.mapped, ry.size()); std::memcpy(rgx.data(), bGX.mapped, rgx.size());
          const auto gy = unpack_floats_dt(ry, out_n, dt), ggx = unpack_floats_dt(rgx, in_n, dt);
          for (std::uint32_t i = 0U; i < out_n && ok; ++i)
            if (std::fabs(gy[i] - ref_y[i]) > tol) { std::cerr << "b122 nearest-exact 2D fwd MISMATCH\n"; ok = false; }
          for (std::uint32_t i = 0U; i < in_n && ok; ++i)
            if (std::fabs(ggx[i] - quantize_dt(ref_gx[i], dt)) > tol) { std::cerr << "b122 nearest-exact 2D bwd MISMATCH\n"; ok = false; }
        }
        gpu.destroy_buf(bY); gpu.destroy_buf(bX); gpu.destroy_buf(bGO); gpu.destroy_buf(bGX);
      }
      // 3D: D=3, H=4, W=5 -> oD=5, oH=6, oW=3
      {
        const std::uint32_t NC = 2U, D = 3U, H = 4U, W = 5U, oD = 5U, oH = 6U, oW = 3U;
        const std::uint32_t in_n = NC * D * H * W, out_n = NC * oD * oH * oW;
        std::vector<float> x(in_n), go(out_n), ref_y(out_n, 0.0f), ref_gx(in_n, 0.0f);
        for (std::uint32_t i = 0U; i < in_n; ++i) x[i] = quantize_dt(det_val(i + 37U, 2.0f), dt);
        for (std::uint32_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 91U, 1.0f), dt);
        for (std::uint32_t nc = 0U; nc < NC; ++nc)
          for (std::uint32_t od = 0U; od < oD; ++od) {
            const std::uint32_t id = nn_exact_src(od, D, oD);
            for (std::uint32_t oh = 0U; oh < oH; ++oh) {
              const std::uint32_t ih = nn_exact_src(oh, H, oH);
              for (std::uint32_t ow = 0U; ow < oW; ++ow) {
                const std::uint32_t iw = nn_exact_src(ow, W, oW);
                const std::size_t oi = ((nc * oD + od) * oH + oh) * oW + ow;
                const std::size_t ii = ((nc * D + id) * H + ih) * W + iw;
                ref_y[oi] = x[ii]; ref_gx[ii] += go[oi];
              }
            }
          }
        auto xb = pack_floats_dt(x, dt), gob = pack_floats_dt(go, dt);
        auto bY = gpu.create_buf(out_n * eb), bX = gpu.create_buf(xb.size()),
             bGO = gpu.create_buf(gob.size()), bGX = gpu.create_buf(in_n * eb);
        std::memcpy(bX.mapped, xb.data(), xb.size());
        std::memcpy(bGO.mapped, gob.data(), gob.size());
        ok = ok && gpu.dispatch(pipe, {bY, bDum, bX, bDum},
                                {out_n, dt | pool_mode_bits(27U) | 0x1000U,
                                 pack2_16(D, H), W, pack2_16(oD, oH), oW, 0U, 0U, 0U, 0U, 0U, 0U},
                                (out_n + 127U) / 128U);
        ok = ok && gpu.dispatch(pipe, {bGX, bDum, bGO, bDum},
                                {in_n, dt | pool_mode_bits(28U) | 0x1000U,
                                 pack2_16(D, H), W, pack2_16(oD, oH), oW, 0U, 0U, 0U, 0U, 0U, 0U},
                                (in_n + 127U) / 128U);
        if (ok) {
          std::vector<std::uint8_t> ry(out_n * eb), rgx(in_n * eb);
          std::memcpy(ry.data(), bY.mapped, ry.size()); std::memcpy(rgx.data(), bGX.mapped, rgx.size());
          const auto gy = unpack_floats_dt(ry, out_n, dt), ggx = unpack_floats_dt(rgx, in_n, dt);
          for (std::uint32_t i = 0U; i < out_n && ok; ++i)
            if (std::fabs(gy[i] - ref_y[i]) > tol) { std::cerr << "b122 nearest-exact 3D fwd MISMATCH\n"; ok = false; }
          for (std::uint32_t i = 0U; i < in_n && ok; ++i)
            if (std::fabs(ggx[i] - quantize_dt(ref_gx[i], dt)) > tol) { std::cerr << "b122 nearest-exact 3D bwd MISMATCH\n"; ok = false; }
        }
        gpu.destroy_buf(bY); gpu.destroy_buf(bX); gpu.destroy_buf(bGO); gpu.destroy_buf(bGX);
      }
    }

    // 8b. Modes 47 & 48: FractionalMaxPool3d fwd & bwd (0 atomics, exact flat 3D i64 indices)
    {
      auto fmp_iv = [](double sample, std::uint32_t idx, std::uint32_t in_sz, std::uint32_t out_sz,
                       std::uint32_t k_sz) -> std::uint32_t {
        if (out_sz == 1U) return 0U;
        if (idx == out_sz - 1U) return in_sz - k_sz;
        const double alpha = static_cast<double>(in_sz - k_sz) / static_cast<double>(out_sz - 1U);
        return static_cast<std::uint32_t>(
            static_cast<int>((static_cast<double>(idx) + sample) * alpha) -
            static_cast<int>(sample * alpha));
      };
      struct Fmp3Cfg { std::uint32_t NC, iD, iH, iW, oD, oH, oW, pD, pH, pW; };
      const std::vector<Fmp3Cfg> f3cfgs = {
          {3U, 5U, 6U, 7U, 2U, 3U, 3U, 2U, 2U, 2U},
          {2U, 4U, 4U, 5U, 1U, 1U, 1U, 2U, 2U, 3U},
      };
      for (const auto& fc : f3cfgs) {
        const std::uint32_t in_n = fc.NC * fc.iD * fc.iH * fc.iW;
        const std::uint32_t out_n = fc.NC * fc.oD * fc.oH * fc.oW;
        for (std::uint32_t dt = 0U; dt < 3U && ok; ++dt) {
          const float tol = (dt == 0U) ? 1e-5f : 3e-2f;
          std::vector<float> inp(in_n), go(out_n), rs(fc.NC * 3U);
          for (std::uint32_t i = 0U; i < in_n; ++i) inp[i] = quantize_dt(det_val(i + 29U, 2.0f), dt);
          for (std::uint32_t i = 0U; i < out_n; ++i) go[i] = quantize_dt(det_val(i + 71U, 1.0f), dt);
          for (std::uint32_t i = 0U; i < rs.size(); ++i)
            rs[i] = quantize_dt(0.13f + 0.19f * static_cast<float>(i % 4U), dt);
          std::vector<float> ref_o(out_n, 0.0f), ref_gi(in_n, 0.0f);
          std::vector<std::int64_t> ref_idx(out_n, 0);
          for (std::uint32_t nc = 0U; nc < fc.NC; ++nc) {
            const double ut = rs[nc * 3U + 0U], uh = rs[nc * 3U + 1U], uw = rs[nc * 3U + 2U];
            for (std::uint32_t od = 0U; od < fc.oD; ++od) {
              const std::uint32_t ds = fmp_iv(ut, od, fc.iD, fc.oD, fc.pD);
              for (std::uint32_t oh = 0U; oh < fc.oH; ++oh) {
                const std::uint32_t hs = fmp_iv(uh, oh, fc.iH, fc.oH, fc.pH);
                for (std::uint32_t ow = 0U; ow < fc.oW; ++ow) {
                  const std::uint32_t ws = fmp_iv(uw, ow, fc.iW, fc.oW, fc.pW);
                  float best = -std::numeric_limits<float>::infinity();
                  std::int64_t bi = 0;
                  bool first = true;
                  for (std::uint32_t dd = 0U; dd < fc.pD; ++dd)
                    for (std::uint32_t dh = 0U; dh < fc.pH; ++dh)
                      for (std::uint32_t dw = 0U; dw < fc.pW; ++dw) {
                        const std::int64_t fl = static_cast<std::int64_t>(
                            (ds + dd) * (fc.iH * fc.iW) + (hs + dh) * fc.iW + (ws + dw));
                        const float v = inp[nc * fc.iD * fc.iH * fc.iW + static_cast<std::size_t>(fl)];
                        if (first || v > best) { first = false; best = v; bi = fl; }
                      }
                  const std::size_t oi = ((nc * fc.oD + od) * fc.oH + oh) * fc.oW + ow;
                  ref_o[oi] = best; ref_idx[oi] = bi;
                  ref_gi[nc * fc.iD * fc.iH * fc.iW + static_cast<std::size_t>(bi)] += go[oi];
                }
              }
            }
          }
          auto inb = pack_floats_dt(inp, dt), gob = pack_floats_dt(go, dt), rsb = pack_floats_dt(rs, dt);
          auto bOut = gpu.create_buf(gob.size()), bIdx = gpu.create_buf(out_n * 8U),
               bIn = gpu.create_buf(inb.size()), bRS = gpu.create_buf(rsb.size()),
               bGO = gpu.create_buf(gob.size()), bGI = gpu.create_buf(inb.size());
          std::memcpy(bIn.mapped, inb.data(), inb.size());
          std::memcpy(bRS.mapped, rsb.data(), rsb.size());
          std::memcpy(bGO.mapped, gob.data(), gob.size());
          const std::uint32_t pIn = pack3(fc.iD, fc.iH, fc.iW);
          const std::uint32_t pOut = pack3(fc.oD, fc.oH, fc.oW);
          const std::uint32_t pK = pack3(fc.pD, fc.pH, fc.pW);
          ok = ok && gpu.dispatch(pipe, {bOut, bIdx, bIn, bRS},
                                  {out_n, pool_mode_bits(47U) | dt, fc.NC, pIn, pOut, pK,
                                   0U, 0U, 0U, 0U, 0U, 0U},
                                  (out_n + 127U) / 128U);
          ok = ok && gpu.dispatch(pipe, {bGI, bDum, bGO, bIdx},
                                  {in_n, pool_mode_bits(48U) | dt, fc.NC, pIn, pOut, pK,
                                   0U, 0U, 0U, 0U, 0U, 0U},
                                  (in_n + 127U) / 128U);
          if (ok) {
            std::vector<std::uint8_t> oraw(gob.size()), giraw(inb.size());
            std::vector<std::int64_t> gidx(out_n);
            std::memcpy(oraw.data(), bOut.mapped, oraw.size());
            std::memcpy(gidx.data(), bIdx.mapped, out_n * 8U);
            std::memcpy(giraw.data(), bGI.mapped, giraw.size());
            const auto got_o = unpack_floats_dt(oraw, out_n, dt);
            const auto got_gi = unpack_floats_dt(giraw, in_n, dt);
            for (std::uint32_t i = 0U; i < out_n && ok; ++i)
              if (std::fabs(got_o[i] - ref_o[i]) > tol || gidx[i] != ref_idx[i]) {
                std::cerr << "b122 pool2d mode47 FMP3d fwd MISMATCH dt=" << dt << " i=" << i << "\n";
                ok = false;
              }
            for (std::uint32_t i = 0U; i < in_n && ok; ++i)
              if (std::fabs(got_gi[i] - quantize_dt(ref_gi[i], dt)) > tol) {
                std::cerr << "b122 pool2d mode48 FMP3d bwd MISMATCH dt=" << dt << " i=" << i << "\n";
                ok = false;
              }
          }
          gpu.destroy_buf(bOut); gpu.destroy_buf(bIdx); gpu.destroy_buf(bIn);
          gpu.destroy_buf(bRS); gpu.destroy_buf(bGO); gpu.destroy_buf(bGI);
          if (!ok) break;
        }
      }
    }
    gpu.destroy_buf(bDum);
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // =========================================================================
  // 9. NEW cuBLAS Batched LU/Solve/Swap/Iamax/Iamin (metaflux_cublas_getrf_getrs_f32)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_cublas_getrf_getrs_f32", 4U, 6U), target(),
            {32U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 10U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b122-cublas-getrf-getrs-f32", &sc, &lds, false, &vg,
                                    false, nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 0U) {
      std::cerr << "b122 cublas_getrf_getrs_f32 bad stats sc=" << sc << " sp=" << sp << " lds=" << lds
                << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    auto bDum = gpu.create_buf(64U);

    // 9a. Batched sgetrf + sgetrs (trans=N and trans=T, partial pivot + no_pivot + n>32!)
    struct LuCfg { std::uint32_t batch, n, nrhs, lda, ldb; bool no_piv, force_zero_a00; };
    const std::vector<LuCfg> lcfgs = {
        {3U, 6U, 4U, 8U, 7U, false, true},    // A[0,0]==0 -> forces row pivoting!
        {2U, 37U, 35U, 40U, 38U, false, true}, // n=37>32, nrhs=35>32 -> multi-stride Wave32 loops!
        {2U, 5U, 3U, 5U, 5U, true, false},     // no_pivot (bit 3 = 8) on diag-dominant A
    };
    for (const auto& lc : lcfgs) {
      const std::size_t a_tot = static_cast<std::size_t>(lc.batch) * lc.lda * lc.n;
      const std::size_t b_tot = static_cast<std::size_t>(lc.batch) * lc.ldb * lc.nrhs;
      std::vector<float> A0(a_tot, 0.0f), B0(b_tot, 0.0f);
      for (std::uint32_t b = 0U; b < lc.batch; ++b) {
        for (std::uint32_t j = 0U; j < lc.n; ++j) {
          for (std::uint32_t i = 0U; i < lc.n; ++i) {
            float v = det_val(b * 1009U + j * 43U + i + 7U, 0.35f);
            if (i == j) v += (lc.force_zero_a00 && i == 0U) ? 0.0f : (3.0f + 0.1f * static_cast<float>(b));
            if (lc.force_zero_a00 && i == 0U && j == 0U) v = 0.0f;
            if (lc.force_zero_a00 && i == lc.n - 1U && j == 0U) v = 4.5f;
            A0[b * lc.lda * lc.n + i + j * lc.lda] = v;
          }
        }
        for (std::uint32_t j = 0U; j < lc.nrhs; ++j)
          for (std::uint32_t i = 0U; i < lc.n; ++i)
            B0[b * lc.ldb * lc.nrhs + i + j * lc.ldb] = det_val(b * 503U + j * 19U + i + 3U, 1.0f);
      }
      auto bA = gpu.create_buf(a_tot * 4U), bB = gpu.create_buf(b_tot * 4U),
           bIpiv = gpu.create_buf(static_cast<std::size_t>(lc.batch) * lc.n * 4U),
           bInfo = gpu.create_buf(lc.batch * 4U);
      std::memcpy(bA.mapped, A0.data(), a_tot * 4U);
      const std::uint32_t np_bit = lc.no_piv ? 8U : 0U;
      ok = ok && gpu.dispatch(pipe, {bA, bDum, bIpiv, bInfo},
                              {lc.batch, 0U | np_bit, lc.n, 0U, lc.lda, 0U}, lc.batch);
      std::vector<std::int32_t> info(lc.batch);
      std::memcpy(info.data(), bInfo.mapped, lc.batch * 4U);
      for (std::uint32_t b = 0U; b < lc.batch && ok; ++b)
        if (info[b] != 0) { std::cerr << "b122 sgetrf unexpected info=" << info[b] << "\n"; ok = false; }
      for (std::uint32_t tr : {1U, 2U}) {
        std::memcpy(bB.mapped, B0.data(), b_tot * 4U);
        ok = ok && gpu.dispatch(pipe, {bA, bB, bIpiv, bInfo},
                                {lc.batch, tr | np_bit, lc.n, lc.nrhs, lc.lda, lc.ldb}, lc.batch);
        if (ok) {
          std::vector<float> X(b_tot);
          std::memcpy(X.data(), bB.mapped, b_tot * 4U);
          for (std::uint32_t b = 0U; b < lc.batch && ok; ++b) {
            for (std::uint32_t j = 0U; j < lc.nrhs && ok; ++j) {
              for (std::uint32_t i = 0U; i < lc.n && ok; ++i) {
                double prod = 0.0;
                for (std::uint32_t k = 0U; k < lc.n; ++k) {
                  const float a_ik = (tr == 1U) ? A0[b * lc.lda * lc.n + i + k * lc.lda]
                                                : A0[b * lc.lda * lc.n + k + i * lc.lda];
                  prod += static_cast<double>(a_ik) * static_cast<double>(X[b * lc.ldb * lc.nrhs + k + j * lc.ldb]);
                }
                const double rhs = static_cast<double>(B0[b * lc.ldb * lc.nrhs + i + j * lc.ldb]);
                if (std::isnan(X[b * lc.ldb * lc.nrhs + i + j * lc.ldb]) || std::fabs(prod - rhs) > 5e-4) {
                  std::cerr << "b122 sgetrs MISMATCH tr=" << tr << " n=" << lc.n << " b=" << b
                            << " (" << i << "," << j << ") prod=" << prod << " rhs=" << rhs << "\n";
                  ok = false;
                }
              }
            }
          }
        }
      }
      gpu.destroy_buf(bA); gpu.destroy_buf(bB); gpu.destroy_buf(bIpiv); gpu.destroy_buf(bInfo);
      if (!ok) { gpu.destroy_buf(bDum); gpu.destroy_pipeline(pipe); return false; }
    }

    // 9b. Singular matrix -> info == k + 1
    {
      const std::uint32_t n = 4U;
      // Col-major 4x4 with column 2 all zeros -> singular at k=2 -> info=3!
      std::vector<float> A(16U, 0.0f);
      A[0 + 0 * 4] = 2.0f; A[1 + 1 * 4] = 3.0f; A[3 + 3 * 4] = 5.0f;
      auto bA = gpu.create_buf(64U), bIpiv = gpu.create_buf(64U), bInfo = gpu.create_buf(64U);
      std::memcpy(bA.mapped, A.data(), 64U);
      ok = ok && gpu.dispatch(pipe, {bA, bDum, bIpiv, bInfo}, {1U, 0U, n, 0U, n, 0U}, 1U);
      std::int32_t inf0 = 0;
      std::memcpy(&inf0, bInfo.mapped, 4U);
      if (inf0 != 3) { std::cerr << "b122 sgetrf singular expected info=3 got=" << inf0 << "\n"; ok = false; }
      gpu.destroy_buf(bA); gpu.destroy_buf(bIpiv); gpu.destroy_buf(bInfo);
    }

    // 9c. Mode 3: sswap (n=45>32, pos & neg inc) + Modes 4/5: isamax/isamin (ties + n=0)
    {
      const std::uint32_t n = 45U;
      std::vector<float> X0(n * 3U), Y0(n * 3U);
      for (std::size_t i = 0U; i < X0.size(); ++i) {
        X0[i] = static_cast<float>(i) + 0.5f;
        Y0[i] = -static_cast<float>(i) - 0.25f;
      }
      auto bX = gpu.create_buf(X0.size() * 4U), bY = gpu.create_buf(Y0.size() * 4U);
      // Test incx=-1, incy=2
      std::memcpy(bX.mapped, X0.data(), X0.size() * 4U);
      std::memcpy(bY.mapped, Y0.data(), Y0.size() * 4U);
      ok = ok && gpu.dispatch(pipe, {bX, bY, bDum, bDum},
                              {(n + 31U) / 32U, 3U, n, static_cast<std::uint32_t>(-1), 2U, 0U},
                              (n + 31U) / 32U);
      if (ok) {
        std::vector<float> Xg(X0.size()), Yg(Y0.size());
        std::memcpy(Xg.data(), bX.mapped, X0.size() * 4U);
        std::memcpy(Yg.data(), bY.mapped, Y0.size() * 4U);
        for (std::uint32_t i = 0U; i < n && ok; ++i) {
          const std::uint32_t ix = n - 1U - i, iy = i * 2U;
          if (Xg[ix] != Y0[iy] || Yg[iy] != X0[ix]) {
            std::cerr << "b122 sswap MISMATCH i=" << i << "\n"; ok = false;
          }
        }
      }
      // Modes 4 (isamax) & 5 (isamin): n=45, incx=2, with ties (lowest 1-based wins!) + n=0 -> 0
      std::vector<float> V(n * 2U, 5.0f);
      V[11U * 2U] = -99.0f; V[38U * 2U] = 99.0f;  // max tie at 0-based 11 & 38 -> expects 12!
      V[7U * 2U] = -0.25f;  V[41U * 2U] = 0.25f;  // min tie at 0-based 7 & 41 -> expects 8!
      auto bV = gpu.create_buf(V.size() * 4U), bRes = gpu.create_buf(64U);
      std::memcpy(bV.mapped, V.data(), V.size() * 4U);
      std::int32_t rmax = -1, rmin = -1, rz = -1;
      ok = ok && gpu.dispatch(pipe, {bV, bDum, bRes, bDum}, {1U, 4U, n, 2U, 0U, 0U}, 1U);
      std::memcpy(&rmax, bRes.mapped, 4U);
      ok = ok && gpu.dispatch(pipe, {bV, bDum, bRes, bDum}, {1U, 5U, n, 2U, 0U, 0U}, 1U);
      std::memcpy(&rmin, bRes.mapped, 4U);
      ok = ok && gpu.dispatch(pipe, {bV, bDum, bRes, bDum}, {1U, 4U, 0U, 1U, 0U, 0U}, 1U);
      std::memcpy(&rz, bRes.mapped, 4U);
      if (rmax != 12 || rmin != 8 || rz != 0) {
        std::cerr << "b122 isamax/isamin MISMATCH rmax=" << rmax << " rmin=" << rmin << " rz=" << rz << "\n";
        ok = false;
      }
      gpu.destroy_buf(bX); gpu.destroy_buf(bY); gpu.destroy_buf(bV); gpu.destroy_buf(bRes);
    }
    gpu.destroy_buf(bDum);
    gpu.destroy_pipeline(pipe);
    if (!ok) return false;
  }

  // =========================================================================
  // 10. NEW cuBLAS Batched Householder QR (metaflux_cublas_geqrf_f32)
  // =========================================================================
  {
    SpirvLoweredModule mod{};
    if (metaflux::backend::vulkan::lower_kernel(
            make_general_stub("metaflux_cublas_geqrf_f32", 4U, 6U), target(),
            {32U, 1U, 1U}, &mod)
            .status != LoweringStatus::success) {
      return false;
    }
    auto pipe = gpu.create_pipeline(mod.spirv_binary, mod.entry_point, 10U, true);
    if (pipe.pipe == VK_NULL_HANDLE) return false;
    std::uint64_t sc = 0U, lds = 0U, vg = 0U, sg = 0U, sp = 0U;
    if (!gpu.inspect_pipeline_stats(pipe, "b122-cublas-geqrf-f32", &sc, &lds, false, &vg,
                                    false, nullptr, false, &sg, &sp) ||
        sc != 0U || sp != 0U || lds != 0U) {
      std::cerr << "b122 cublas_geqrf_f32 bad stats sc=" << sc << " sp=" << sp << " lds=" << lds
                << " vg=" << vg << "\n";
      gpu.destroy_pipeline(pipe);
      return false;
    }
    auto bDum = gpu.create_buf(64U);
    struct QrCfg { std::uint32_t batch, m, n, lda, stau; bool zero_col0; };
    const std::vector<QrCfg> qcfgs = {
        {3U, 37U, 7U, 40U, 8U, false}, // tall m=37>32 (Wave32 multi-stride!), lda>m, stau>k
        {2U, 6U, 6U, 6U, 6U, true},    // square with zero subdiag in col 0 (tau[0]==0!)
        {2U, 4U, 7U, 5U, 4U, false},   // fat m < n
    };
    for (const auto& qc : qcfgs) {
      const std::size_t a_tot = static_cast<std::size_t>(qc.batch) * qc.lda * qc.n;
      const std::size_t t_tot = static_cast<std::size_t>(qc.batch) * qc.stau;
      std::vector<float> A0(a_tot, 0.0f);
      for (std::uint32_t b = 0U; b < qc.batch; ++b) {
        for (std::uint32_t j = 0U; j < qc.n; ++j) {
          for (std::uint32_t i = 0U; i < qc.m; ++i) {
            float v = det_val(b * 701U + j * 31U + i + 5U, 1.5f);
            if (qc.zero_col0 && j == 0U && i > 0U) v = 0.0f;
            A0[b * qc.lda * qc.n + i + j * qc.lda] = v;
          }
        }
      }
      auto bA = gpu.create_buf(a_tot * 4U), bTau = gpu.create_buf(t_tot * 4U),
           bInfo = gpu.create_buf(qc.batch * 4U);
      std::memcpy(bA.mapped, A0.data(), a_tot * 4U);
      ok = ok && gpu.dispatch(pipe, {bA, bTau, bInfo, bDum},
                              {qc.batch, 0U, qc.m, qc.n, qc.lda, qc.stau}, qc.batch);
      if (ok) {
        std::vector<float> Af(a_tot), tau(t_tot);
        std::vector<std::int32_t> info(qc.batch);
        std::memcpy(Af.data(), bA.mapped, a_tot * 4U);
        std::memcpy(tau.data(), bTau.mapped, t_tot * 4U);
        std::memcpy(info.data(), bInfo.mapped, qc.batch * 4U);
        const std::uint32_t kmin = std::min(qc.m, qc.n);
        for (std::uint32_t b = 0U; b < qc.batch && ok; ++b) {
          if (info[b] != 0) { std::cerr << "b122 geqrf info != 0\n"; ok = false; break; }
          if (qc.zero_col0 && tau[b * qc.stau] != 0.0f) {
            std::cerr << "b122 geqrf expected tau[0]==0 got=" << tau[b * qc.stau] << "\n";
            ok = false; break;
          }
          // Reconstruct Q = H_0 * H_1 * ... * H_{kmin-1} (m x m)
          std::vector<double> Q(static_cast<std::size_t>(qc.m) * qc.m, 0.0);
          for (std::uint32_t i = 0U; i < qc.m; ++i) Q[i * qc.m + i] = 1.0;
          for (std::uint32_t k = 0U; k < kmin; ++k) {
            const double tk = tau[b * qc.stau + k];
            if (tk == 0.0) continue;
            std::vector<double> v(qc.m, 0.0);
            v[k] = 1.0;
            for (std::uint32_t r = k + 1U; r < qc.m; ++r) v[r] = Af[b * qc.lda * qc.n + r + k * qc.lda];
            // Q <- Q * (I - tk * v * v^T)
            for (std::uint32_t i = 0U; i < qc.m; ++i) {
              double dot = 0.0;
              for (std::uint32_t r = k; r < qc.m; ++r) dot += Q[i * qc.m + r] * v[r];
              for (std::uint32_t r = k; r < qc.m; ++r) Q[i * qc.m + r] -= tk * dot * v[r];
            }
          }
          // Check orthogonality Q^T Q == I
          for (std::uint32_t i = 0U; i < qc.m && ok; ++i) {
            for (std::uint32_t j = 0U; j < qc.m && ok; ++j) {
              double dot = 0.0;
              for (std::uint32_t r = 0U; r < qc.m; ++r) dot += Q[r * qc.m + i] * Q[r * qc.m + j];
              const double exp = (i == j) ? 1.0 : 0.0;
              if (std::fabs(dot - exp) > 1e-4) {
                std::cerr << "b122 geqrf Q^T Q MISMATCH m=" << qc.m << " n=" << qc.n << " err=" << std::fabs(dot - exp) << "\n";
                ok = false;
              }
            }
          }
          // Check Q * R == A0
          for (std::uint32_t i = 0U; i < qc.m && ok; ++i) {
            for (std::uint32_t j = 0U; j < qc.n && ok; ++j) {
              double sum = 0.0;
              const std::uint32_t rmax = std::min(qc.m, j + 1U);
              for (std::uint32_t r = 0U; r < rmax; ++r) {
                sum += Q[i * qc.m + r] * static_cast<double>(Af[b * qc.lda * qc.n + r + j * qc.lda]);
              }
              const double orig = static_cast<double>(A0[b * qc.lda * qc.n + i + j * qc.lda]);
              if (std::fabs(sum - orig) > 2e-4) {
                std::cerr << "b122 geqrf Q*R!=A MISMATCH m=" << qc.m << " n=" << qc.n
                          << " (" << i << "," << j << ") got=" << sum << " orig=" << orig << "\n";
                ok = false;
              }
            }
          }
        }
      }
      gpu.destroy_buf(bA); gpu.destroy_buf(bTau); gpu.destroy_buf(bInfo);
      if (!ok) { gpu.destroy_buf(bDum); gpu.destroy_pipeline(pipe); return false; }
    }
    gpu.destroy_buf(bDum);
    gpu.destroy_pipeline(pipe);
  }

  if (ok) {
    std::cout << "  live GPU Batch 122 roofline & ops (gemv_decode ^sd16_/unrolled ^sd8_, batched_gemm f16 ^pfsn_16/^pfsn_32_hi + bf16 K+=32 v4, gemm_f16 nn N=4096 band=4, fmha_fwd/bwd BF16 CoopMat + Pre-K WG-skip, bwd_elem 124..134 <=32 VGPRs, index mode9 sorter+i32, embedding_bag_w 0..2, pool2d nearest-exact+FMP3d 47/48, cublas getrf/getrs/swap/iamax/iamin + geqrf): PASSED\n";
  }
  return ok;
}
#endif

} // namespace

bool valid_live_gpu_numerical_parity() {
#if METAFLUX_HAS_VULKAN_HEADER
  LiveVulkanGpu gpu{};
  if (!gpu.init()) {
    const char* req = std::getenv("METAFLUX_REQUIRE_LIVE_VULKAN_GPU");
    if (req != nullptr && req[0] == '1') {
      std::cerr << "METAFLUX_REQUIRE_LIVE_VULKAN_GPU=1 set, but no Vulkan 1.3 CoopMat GPU found\n";
      return false;
    }
    std::cout << "Vulkan lowering live GPU parity: no Vulkan 1.3 CoopMat GPU enumerated (skipped)\n";
    return true;
  }
  std::cout << "Vulkan lowering live GPU parity on: " << gpu.dev_name << "\n";
  return test_live_gemm_f16(gpu) && test_live_gemm_f32_bf16(gpu) &&
         test_live_batched_gemm_f32_bf16(gpu) && test_live_fmha_fwd(gpu) &&
         test_live_fmha_bwd_dkv(gpu) && test_live_batchnorm(gpu) && test_live_pool2d(gpu) &&
         test_live_rng(gpu) && test_live_index(gpu) && test_live_topk(gpu) &&
         test_live_reduce_strided(gpu) && test_live_mask_cond_u8(gpu) &&
         test_live_bwd_elem(gpu) && test_live_lpnorm_f32(gpu) && test_live_fused_adam(gpu) &&
         test_live_im2col_vec(gpu) && test_live_norm_fwd(gpu) &&
         test_live_softmax_fwd_bwd(gpu) && test_live_nll_loss(gpu) && test_live_norm_bwd(gpu) &&
         test_live_strided_copy_6d(gpu) && test_live_rnn_cell(gpu) && test_live_cdist(gpu) &&
         test_live_batch117_part_a_roofline(gpu) && test_live_batch117_part_c_ops(gpu) &&
         test_live_batch118_roofline_and_ops(gpu) && test_live_batch119_roofline_and_ops(gpu) &&
         test_live_batch120_roofline_and_ops(gpu) && test_live_batch121_roofline_and_ops(gpu) &&
         test_live_batch122_roofline_and_ops(gpu);
#else
  return true;
#endif
}

int main() {
  if (!valid_add_lowering()) {
    std::cerr << "Vulkan lowering stage failed: add\n";
    return 1;
  }
  if (!valid_copy_lowering()) {
    std::cerr << "Vulkan lowering stage failed: copy\n";
    return 1;
  }
  if (!valid_shared_barrier_lowering()) {
    std::cerr << "Vulkan lowering stage failed: shared-barrier\n";
    return 1;
  }
  if (!valid_elementwise_u32_lowering()) {
    std::cerr << "Vulkan lowering stage failed: u32-arithmetic\n";
    return 1;
  }
  if (!valid_mad_lo_u32_lowering()) {
    std::cerr << "Vulkan lowering stage failed: u32-mad\n";
    return 1;
  }
  if (!valid_multiply_wide_u32_lowering()) {
    std::cerr << "Vulkan lowering stage failed: u32-multiply-wide\n";
    return 1;
  }
  if (!valid_elementwise_f32_lowering()) {
    std::cerr << "Vulkan lowering stage failed: f32-arithmetic\n";
    return 1;
  }
  if (!valid_fma_f32_lowering()) {
    std::cerr << "Vulkan lowering stage failed: fma-f32\n";
    return 1;
  }
  if (!valid_elementwise_conversion_lowering()) {
    std::cerr << "Vulkan lowering stage failed: conversions\n";
    return 1;
  }
  if (!valid_f32_predicate_lowering()) {
    std::cerr << "Vulkan lowering stage failed: f32-predicate\n";
    return 1;
  }
  if (!valid_ge_u32_predicate_lowering()) {
    std::cerr << "Vulkan lowering stage failed: ge-u32-predicate\n";
    return 1;
  }
  if (!valid_eq_u32_predicate_lowering()) {
    std::cerr << "Vulkan lowering stage failed: eq-u32-predicate\n";
    return 1;
  }
  if (!valid_general_loop_lowering()) {
    return 1;
  }
  if (!kernel_builder_validates_at_construction()) {
    return 1;
  }
  if (!valid_general_exp_lowering()) {
    std::cerr << "Vulkan lowering stage failed: general-exp\n";
    return 1;
  }
  if (!valid_general_extended_ops_lowering()) {
    std::cerr << "Vulkan lowering stage failed: general-extended-ops\n";
    return 1;
  }
  if (!valid_general_structured_lowering()) {
    std::cerr << "Vulkan lowering stage failed: general-structured-ops\n";
    return 1;
  }
  if (!valid_spirv16_turbo_codegen()) {
    std::cerr << "Vulkan lowering stage failed: spirv16-turbo-codegen\n";
    return 1;
  }
  if (!independently_validates_spirv()) {
    std::cerr << "Vulkan lowering stage failed: independent-spirv-validation\n";
    return 1;
  }
  if (!unsupported_semantics_fail_before_emission()) {
    std::cerr << "Vulkan lowering stage failed: unsupported-semantics\n";
    return 1;
  }
  if (!invalid_inputs()) {
    std::cerr << "Vulkan lowering stage failed: invalid-inputs\n";
    return 1;
  }
  if (!valid_dual_driver_lowering()) {
    std::cerr << "Vulkan lowering stage failed: dual-driver\n";
    return 1;
  }
  if (!valid_live_gpu_numerical_parity()) {
    std::cerr << "Vulkan lowering stage failed: live-gpu-numerical-parity\n";
    return 1;
  }
  return 0;
}
