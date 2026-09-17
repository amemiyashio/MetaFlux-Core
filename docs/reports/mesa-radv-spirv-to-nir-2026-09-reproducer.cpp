// Probe: regenerate the MLIR-pipeline GEMM module that crashed
// radv_shader_spirv_to_nir, dump the SPIR-V, and retry pipeline creation.
// Buildable outside the CMake tree against the bench build's static libs.
#include "metaflux/backend/vulkan_lowering.hpp"
#include "vulkan_admission.hpp"

#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using metaflux::compiler::Kernel;
using metaflux::compiler::Operation;
using metaflux::compiler::Opcode;
using metaflux::compiler::Parameter;
using metaflux::compiler::ParameterKind;
using metaflux::compiler::Register;
using metaflux::compiler::ValueKind;

namespace {

Operation mk_op(Opcode opcode, std::uint32_t result, std::array<std::uint32_t, 3> inputs,
                std::uint32_t input_count, std::uint32_t attribute) {
  return Operation{.opcode = opcode,
                   .result = result,
                   .inputs = inputs,
                   .input_count = input_count,
                   .attribute = attribute};
}

Kernel loop_gemm_ir() {
  constexpr std::uint32_t kBytesPerRow = 4096U * 4U;
  Kernel kernel;
  kernel.name = "mlir_gemm_f32";
  kernel.parameters = {Parameter{.kind = ParameterKind::BufferU32},
                       Parameter{.kind = ParameterKind::BufferU32},
                       Parameter{.kind = ParameterKind::BufferU32},
                       Parameter{.kind = ParameterKind::ScalarU32},
                       Parameter{.kind = ParameterKind::ScalarU32},
                       Parameter{.kind = ParameterKind::ScalarU32}};
  kernel.registers = {
      Register{.kind = ValueKind::GlobalAddress},  // 0  C base
      Register{.kind = ValueKind::GlobalAddress},  // 1  A base
      Register{.kind = ValueKind::GlobalAddress},  // 2  B base
      Register{.kind = ValueKind::U32},            // 3  M
      Register{.kind = ValueKind::U32},            // 4  N
      Register{.kind = ValueKind::U32},            // 5  K
      Register{.kind = ValueKind::U32},            // 6  tid x
      Register{.kind = ValueKind::U32},            // 7  tid y
      Register{.kind = ValueKind::U32},            // 8  constant 0
      Register{.kind = ValueKind::U64},            // 9  m*4
      Register{.kind = ValueKind::U64},            // 10 n*4
      Register{.kind = ValueKind::U32},            // 11 m*N+n
      Register{.kind = ValueKind::GlobalAddress},  // 12 C row base
      Register{.kind = ValueKind::GlobalAddress},  // 13 A base
      Register{.kind = ValueKind::GlobalAddress},  // 14 B base
      Register{.kind = ValueKind::U32},            // 15 induction
      Register{.kind = ValueKind::F32},            // 16 a
      Register{.kind = ValueKind::F32},            // 17 b
      Register{.kind = ValueKind::F32},            // 18 c
      Register{.kind = ValueKind::F32},            // 19 prod
      Register{.kind = ValueKind::F32},            // 20 sum
  };
  const std::uint32_t no = metaflux::compiler::kNoValue;
  kernel.operations = {
      mk_op(Opcode::LoadParameterAddress, 0U, {no, no, no}, 0U, 0U),
      mk_op(Opcode::LoadParameterAddress, 1U, {no, no, no}, 0U, 1U),
      mk_op(Opcode::LoadParameterAddress, 2U, {no, no, no}, 0U, 2U),
      mk_op(Opcode::LoadParameterU32, 3U, {no, no, no}, 0U, 3U),
      mk_op(Opcode::LoadParameterU32, 4U, {no, no, no}, 0U, 4U),
      mk_op(Opcode::LoadParameterU32, 5U, {no, no, no}, 0U, 5U),
      mk_op(Opcode::MoveSpecialU32, 6U, {no, no, no}, 0U, 0U),
      mk_op(Opcode::MoveSpecialU32, 7U, {no, no, no}, 0U, 1U),
      mk_op(Opcode::MoveImmediateU32, 8U, {no, no, no}, 0U, 0U),
      mk_op(Opcode::MultiplyWideU32, 9U, {6U}, 1U, 4U),
      mk_op(Opcode::MultiplyWideU32, 10U, {7U}, 1U, 4U),
      mk_op(Opcode::MadLoU32, 11U, {6U, 4U, 7U}, 3U, 0U),
      mk_op(Opcode::AddGlobalAddress, 13U, {1U, 9U}, 2U, 0U),
      mk_op(Opcode::AddGlobalAddress, 14U, {2U, 10U}, 2U, 0U),
      mk_op(Opcode::AddGlobalAddress, 12U, {0U, 9U}, 2U, 0U),
      mk_op(Opcode::LoopBegin, 15U, {5U}, 1U, 0U),
      mk_op(Opcode::LoadGlobalF32Indexed, 16U, {13U, 15U}, 2U, kBytesPerRow),
      mk_op(Opcode::LoadGlobalF32Indexed, 17U, {14U, 15U}, 2U, kBytesPerRow),
      mk_op(Opcode::LoadGlobalF32Indexed, 18U, {12U, 11U}, 2U, 4U),
      mk_op(Opcode::MultiplyRnF32, 19U, {16U, 17U}, 2U, 0U),
      mk_op(Opcode::AddRnF32, 20U, {18U, 19U}, 2U, 0U),
      mk_op(Opcode::StoreGlobalF32Indexed, no, {12U, 11U, 20U}, 3U, 4U),
      mk_op(Opcode::LoopEnd, no, {no, no, no}, 0U, 0U),
      mk_op(Opcode::Return, no, {no, no, no}, 0U, 0U),
  };
  return kernel;
}

}  // namespace

int main(int argc, char** argv) {
  const char* spv_path = nullptr;
  bool create_pipeline = false;
  bool lower_first = false;
  bool run_dispatch = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--pipeline") == 0) {
      create_pipeline = true;
    } else if (std::strcmp(argv[i], "--run") == 0) {
      create_pipeline = true;
      run_dispatch = true;
    } else if (std::strcmp(argv[i], "--lower-dummy") == 0) {
      lower_first = true;
    } else if (std::strcmp(argv[i], "--spv") == 0 && i + 1 < argc) {
      spv_path = argv[++i];
    }
  }

  mf_vulkan_capability_profile_v1 profile{};
  profile.struct_size = static_cast<std::uint32_t>(sizeof(profile));
  if (mf_vulkan_probe_capabilities_v1(&profile) != mf_vulkan_probe_status_v1(0)) {
    std::printf("probe failed\n");
    return 1;
  }
  std::vector<std::uint32_t> spirv;
  if (lower_first) {
    // Run the full MLIR lowering and discard the result, to test whether
    // executing the compiler in-process (rather than the module bytes) is
    // what precedes the RADV crash.
    Kernel kernel = loop_gemm_ir();
    metaflux::backend::vulkan::SpirvLoweredModule dummy{};
    const auto lowered =
        metaflux::backend::vulkan::lower_kernel(kernel, profile, {32U, 32U, 1U}, &dummy);
    std::printf("dummy lowering status %u, %zu words discarded\n",
                static_cast<unsigned>(lowered.status), dummy.spirv_binary.size());
  }
  if (spv_path != nullptr) {
    FILE* in = std::fopen(spv_path, "rb");
    if (in == nullptr) {
      std::printf("cannot open %s\n", spv_path);
      return 1;
    }
    std::fseek(in, 0, SEEK_END);
    const long size = std::ftell(in);
    std::fseek(in, 0, SEEK_SET);
    spirv.resize(static_cast<size_t>(size) / sizeof(std::uint32_t));
    const size_t read = std::fread(spirv.data(), sizeof(std::uint32_t), spirv.size(), in);
    std::fclose(in);
    if (read != spirv.size()) {
      std::printf("short read\n");
      return 1;
    }
    std::printf("loaded %s: %zu words\n", spv_path, spirv.size());
  } else {
    Kernel kernel = loop_gemm_ir();
    metaflux::backend::vulkan::SpirvLoweredModule module{};
    const auto lowered = metaflux::backend::vulkan::lower_kernel(
        kernel, profile, {32U, 32U, 1U}, &module);
    if (lowered.status != metaflux::backend::vulkan::LoweringStatus::success ||
        module.spirv_binary.empty()) {
      std::printf("lowering failed: %s\n", lowered.diagnostic.c_str());
      return 1;
    }
    spirv = std::move(module.spirv_binary);
    std::printf("lowered: %zu spirv words\n", spirv.size());
    FILE* out = std::fopen("/tmp/crash_module.spv", "wb");
    if (out != nullptr) {
      std::fwrite(spirv.data(), sizeof(std::uint32_t), spirv.size(), out);
      std::fclose(out);
      std::printf("dumped /tmp/crash_module.spv\n");
    }
    if (argc > 3 && std::strcmp(argv[3], "--copy") == 0) {
      // Same bytes, fresh heap allocation: distinguishes buffer provenance
      // from module content for the RADV crash.
      std::vector<std::uint32_t> copy(spirv.begin(), spirv.end());
      spirv = std::move(copy);
      std::printf("copied to fresh buffer\n");
    }
  }
  if (!create_pipeline) {
    return 0;
  }

  metaflux::backend::vulkan::VulkanDeviceContext context(1U);
  if (context.initialize(profile) != metaflux::backend::vulkan::DeviceStatus::success) {
    std::printf("device init failed\n");
    return 1;
  }
  const VkDevice device = context.device_handle();
  VkShaderModuleCreateInfo module_info{};
  module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  module_info.codeSize = spirv.size() * sizeof(std::uint32_t);
  module_info.pCode = spirv.data();
  VkShaderModule shader = VK_NULL_HANDLE;
  std::printf("creating shader module\n");
  std::fflush(stdout);
  if (vkCreateShaderModule(device, &module_info, nullptr, &shader) != VK_SUCCESS) {
    std::printf("shader module failed\n");
    return 1;
  }
  VkDescriptorSetLayoutBinding binding{};
  binding.binding = 0U;
  binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  binding.descriptorCount = 1U;
  binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  VkDescriptorSetLayoutCreateInfo set_layout{};
  set_layout.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_layout.bindingCount = 1U;
  set_layout.pBindings = &binding;
  VkDescriptorSetLayout layout = VK_NULL_HANDLE;
  vkCreateDescriptorSetLayout(device, &set_layout, nullptr, &layout);
  VkPushConstantRange range{};
  range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  range.size = 16U;
  VkPipelineLayoutCreateInfo layout_info{};
  layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layout_info.setLayoutCount = 1U;
  layout_info.pSetLayouts = &layout;
  layout_info.pushConstantRangeCount = 1U;
  layout_info.pPushConstantRanges = &range;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  vkCreatePipelineLayout(device, &layout_info, nullptr, &pipeline_layout);
  VkComputePipelineCreateInfo pipeline_info{};
  pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  pipeline_info.stage.module = shader;
  pipeline_info.stage.pName = "main";
  pipeline_info.layout = pipeline_layout;
  std::printf("creating compute pipeline\n");
  std::fflush(stdout);
  VkPipeline pipeline = VK_NULL_HANDLE;
  const VkResult result =
      vkCreateComputePipelines(device, VK_NULL_HANDLE, 1U, &pipeline_info, nullptr, &pipeline);
  std::printf("pipeline result %d\n", static_cast<int>(result));
  if (result != VK_SUCCESS || !run_dispatch) {
    return result == VK_SUCCESS ? 0 : 1;
  }

  // End-to-end dispatch of the file-loaded loop kernel on a 64x64x64 GEMM:
  // C[m][n] = sum_k A[k][m] * B[k][n], verified against the host reference.
  // Scalar parameters M/N/K are storage-buffer backed (bindings 3-5).
  constexpr std::uint32_t D = 64U;
  auto make_buffer = [&](VkDeviceSize bytes, VkBuffer* buffer, VkDeviceMemory* memory,
                         void** mapped) {
    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = bytes;
    buffer_info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (vkCreateBuffer(device, &buffer_info, nullptr, buffer) != VK_SUCCESS) {
      return false;
    }
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, *buffer, &requirements);
    VkMemoryAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocate.allocationSize = requirements.size;
    VkPhysicalDeviceMemoryProperties memory_properties{};
    vkGetPhysicalDeviceMemoryProperties(context.physical_device_handle(), &memory_properties);
    for (std::uint32_t type = 0U; type < memory_properties.memoryTypeCount; ++type) {
      const auto flags = memory_properties.memoryTypes[type].propertyFlags;
      if ((requirements.memoryTypeBits & (1U << type)) != 0U &&
          (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0U &&
          (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0U) {
        allocate.memoryTypeIndex = type;
        break;
      }
    }
    if (vkAllocateMemory(device, &allocate, nullptr, memory) != VK_SUCCESS) {
      return false;
    }
    if (vkBindBufferMemory(device, *buffer, *memory, 0U) != VK_SUCCESS) {
      return false;
    }
    return vkMapMemory(device, *memory, 0U, bytes, 0U, mapped) == VK_SUCCESS;
  };
  VkBuffer buffers[6]{};
  VkDeviceMemory memories[6]{};
  void* maps[6]{};
  const VkDeviceSize fbytes = VkDeviceSize(D) * D * sizeof(float);
  const VkDeviceSize ubytes = sizeof(std::uint32_t);
  if (!make_buffer(fbytes, &buffers[0], &memories[0], &maps[0]) ||
      !make_buffer(fbytes, &buffers[1], &memories[1], &maps[1]) ||
      !make_buffer(fbytes, &buffers[2], &memories[2], &maps[2]) ||
      !make_buffer(ubytes, &buffers[3], &memories[3], &maps[3]) ||
      !make_buffer(ubytes, &buffers[4], &memories[4], &maps[4]) ||
      !make_buffer(ubytes, &buffers[5], &memories[5], &maps[5])) {
    std::printf("buffer setup failed\n");
    return 1;
  }
  auto* a_host = static_cast<float*>(maps[1]);
  auto* b_host = static_cast<float*>(maps[2]);
  for (std::uint32_t k = 0U; k < D; ++k) {
    for (std::uint32_t row = 0U; row < D; ++row) {
      a_host[k * D + row] = static_cast<float>((k + row) % 7U) + 1.0F;
    }
  }
  for (std::uint32_t k = 0U; k < D; ++k) {
    for (std::uint32_t col = 0U; col < D; ++col) {
      b_host[k * D + col] = static_cast<float>((k + 3U * col) % 5U) + 1.0F;
    }
  }
  static_cast<std::uint32_t*>(maps[3])[0] = D;
  static_cast<std::uint32_t*>(maps[4])[0] = D;
  static_cast<std::uint32_t*>(maps[5])[0] = D;

  VkDescriptorPoolSize pool_size{};
  pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  pool_size.descriptorCount = 6U;
  VkDescriptorPoolCreateInfo pool_info{};
  pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool_info.maxSets = 1U;
  pool_info.poolSizeCount = 1U;
  pool_info.pPoolSizes = &pool_size;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  if (vkCreateDescriptorPool(device, &pool_info, nullptr, &pool) != VK_SUCCESS) {
    std::printf("descriptor pool failed\n");
    return 1;
  }
  VkDescriptorSetLayoutBinding bindings[6]{};
  for (std::uint32_t index = 0U; index < 6U; ++index) {
    bindings[index] = {index, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1U,
                       VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  }
  VkDescriptorSetLayoutCreateInfo set_layout6{};
  set_layout6.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_layout6.bindingCount = 6U;
  set_layout6.pBindings = bindings;
  VkDescriptorSetLayout layout6 = VK_NULL_HANDLE;
  vkCreateDescriptorSetLayout(device, &set_layout6, nullptr, &layout6);
  VkPipelineLayoutCreateInfo layout6_info{};
  layout6_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layout6_info.setLayoutCount = 1U;
  layout6_info.pSetLayouts = &layout6;
  VkPipelineLayout pipeline_layout6 = VK_NULL_HANDLE;
  vkCreatePipelineLayout(device, &layout6_info, nullptr, &pipeline_layout6);
  vkDestroyPipeline(device, pipeline, nullptr);
  pipeline_info.layout = pipeline_layout6;
  if (vkCreateComputePipelines(device, VK_NULL_HANDLE, 1U, &pipeline_info, nullptr,
                               &pipeline) != VK_SUCCESS) {
    std::printf("6-binding pipeline failed\n");
    return 1;
  }
  VkDescriptorSetAllocateInfo set_allocate{};
  set_allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  set_allocate.descriptorPool = pool;
  set_allocate.descriptorSetCount = 1U;
  set_allocate.pSetLayouts = &layout6;
  VkDescriptorSet set = VK_NULL_HANDLE;
  vkAllocateDescriptorSets(device, &set_allocate, &set);
  VkWriteDescriptorSet writes[6]{};
  for (std::uint32_t index = 0U; index < 6U; ++index) {
    writes[index] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, index, 0U, 1U,
                     VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, nullptr,
                     nullptr};
    VkDescriptorBufferInfo* info = new VkDescriptorBufferInfo{buffers[index], 0U, VK_WHOLE_SIZE};
    writes[index].pBufferInfo = info;
  }
  vkUpdateDescriptorSets(device, 6U, writes, 0U, nullptr);

  VkCommandPoolCreateInfo pool_create{};
  pool_create.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  pool_create.queueFamilyIndex = context.queue_family_index();
  VkCommandPool command_pool = VK_NULL_HANDLE;
  vkCreateCommandPool(device, &pool_create, nullptr, &command_pool);
  VkCommandBufferAllocateInfo command_allocate{};
  command_allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  command_allocate.commandPool = command_pool;
  command_allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  command_allocate.commandBufferCount = 1U;
  VkCommandBuffer command = VK_NULL_HANDLE;
  vkAllocateCommandBuffers(device, &command_allocate, &command);
  VkCommandBufferBeginInfo begin{};
  begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  vkBeginCommandBuffer(command, &begin);
  vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
  vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout6, 0U, 1U,
                          &set, 0U, nullptr);
  const std::uint32_t push[4] = {D, D, D, 0U};
  vkCmdPushConstants(command, pipeline_layout6, VK_SHADER_STAGE_COMPUTE_BIT, 0U, 16U, push);
  vkCmdDispatch(command, D / 32U, D / 32U, 1U);
  vkEndCommandBuffer(command);
  VkQueue queue = VK_NULL_HANDLE;
  vkGetDeviceQueue(device, context.queue_family_index(), 0U, &queue);
  VkFenceCreateInfo fence_info{};
  fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  VkFence fence = VK_NULL_HANDLE;
  vkCreateFence(device, &fence_info, nullptr, &fence);
  VkSubmitInfo submit{};
  submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  vkQueueSubmit(queue, 1U, &submit, fence);
  vkWaitForFences(device, 1U, &fence, VK_TRUE, UINT64_MAX);

  std::uint32_t failures = 0U;
  const auto* c_host = static_cast<const float*>(maps[0]);
  for (std::uint32_t row = 0U; row < D && failures < 3U; ++row) {
    for (std::uint32_t col = 0U; col < D && failures < 3U; ++col) {
      double reference = 0.0;
      for (std::uint32_t k = 0U; k < D; ++k) {
        reference += static_cast<double>(a_host[k * D + row]) *
                     static_cast<double>(b_host[k * D + col]);
      }
      const double got = static_cast<double>(c_host[row * D + col]);
      if (std::fabs(got - reference) > 1.0e-3 * (reference + 1.0)) {
        std::printf("MISMATCH (%u,%u): gpu %.6g ref %.6g\n", row, col, got, reference);
        ++failures;
      }
    }
  }
  std::printf(failures == 0U ? "DISPATCH VERIFIED: all 4096 elements correct\n"
                             : "dispatch verification FAILED\n");
  return failures == 0U ? 0 : 1;
}
