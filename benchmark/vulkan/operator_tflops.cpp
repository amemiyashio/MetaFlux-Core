// LLM-shaped operator throughput probe for the physical Vulkan device: runs
// tiled SGEMM, single-head flash-style SDPA, RMSNorm, and RoPE compute kernels
// over host-visible staging buffers, times every dispatch with device
// timestamps (top-of-pipe to bottom-of-pipe window, no host submit overhead),
// and verifies each operator against a double-precision host reference before
// its measurement is reported. Ten device executions per shape: the first two
// are warmup, the remaining eight produce the p50/p95 window samples. Emitted
// as METAFLUX_SAMPLE/METRIC_SUMMARY rows via benchmark_common.h plus human
// readable TFLOP/s and GB/s lines. Baseline measurement only: no
// performance-threshold assertion.
//
// Scope note: these numbers are the hardware operator capability of native
// Vulkan compute kernels, the same execution substrate as the MetaFlux Vulkan
// backend. The Kernel IR route would need loop-emission support for LLM
// shapes, which is separate engineering and is not measured here.

#include "vulkan_device.hpp"
#include "vulkan_staging.hpp"

#include "benchmark_common.h"

#include <vulkan/vulkan.h>

#include "metaflux/contracts/hal/vulkan.h"

#include "metaflux/compiler/targets/vulkan/lowering.hpp"
#include "metaflux/compiler/ir/kernel_ir.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using metaflux::backend::vulkan::AllocationStatus;
using metaflux::backend::vulkan::DeviceStatus;
using metaflux::backend::vulkan::VulkanDeviceContext;
using metaflux::backend::vulkan::VulkanStagingBuffer;

constexpr std::uint32_t kWarmupRuns = 2U;
constexpr std::uint32_t kMeasuredRuns = 8U;
constexpr std::uint32_t kPushConstantBytes = 16U;
constexpr double kRelativeTolerance = 1.0e-4;

// GEMM: M = N = K, C row-major. kGemmTile must match the BM/BN workgroup
// tile in shaders/gemm.comp. kGemmATransposed must match AMJOR there: A is
// staged k-major (a[k][m]) so the kernel's k-tile A reads are long contiguous
// DRAM bursts, and the host reference indexes A the same way.
constexpr std::uint32_t kGemmShapes[] = {2048U, 4096U};
constexpr std::uint32_t kGemmMaxDim = 4096U;
// The binary16 GEMM keeps the full-load 8192 shape (its operands are half
// the bytes); the FP32 shape list stops at 4096 to bound staging memory.
constexpr std::uint32_t kGemmF16Shapes[] = {2048U, 4096U, 8192U};
constexpr std::uint32_t kGemmF16MaxDim = 8192U;
constexpr std::uint32_t kGemmTile = 128U;
constexpr bool kGemmATransposed = true;

// Single-head flash-style SDPA.
constexpr std::uint32_t kSdpaSeqs[] = {512U, 1024U};
constexpr std::uint32_t kSdpaMaxSeq = 1024U;
constexpr std::uint32_t kSdpaHeadDim = 64U;
constexpr std::uint32_t kSdpaBlockM = 8U;  // must match sdpa.comp

// Memory-bound shapes.
constexpr std::uint32_t kRmsNormRows = 2048U;
constexpr std::uint32_t kRmsNormHidden = 4096U;
constexpr double kRmsNormEps = 1.0e-5;
constexpr std::uint32_t kRoPESeq = 1024U;
constexpr std::uint32_t kRoPEDim = 4096U;

// Deterministic xorshift32 source producing values in [-0.5, 0.5).
class RandomSource final {
public:
  explicit RandomSource(std::uint32_t seed) noexcept : state_(seed != 0U ? seed : 1U) {}

  [[nodiscard]] float next() noexcept {
    std::uint32_t state = state_;
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    state_ = state;
    const auto scaled =
        static_cast<std::int32_t>(state >> 8U) - static_cast<std::int32_t>(1U << 23U);
    return static_cast<float>(scaled) / static_cast<float>(1U << 24U);
  }

private:
  std::uint32_t state_;
};

void fill_random(VulkanStagingBuffer& buffer, std::uint64_t elements, std::uint32_t seed) {
  RandomSource source(seed);
  auto* data = static_cast<float*>(buffer.allocation().mapped);
  for (std::uint64_t index = 0U; index < elements; ++index) {
    data[index] = source.next();
  }
  const auto byte_length = static_cast<VkDeviceSize>(elements * sizeof(float));
  (void)buffer.flush(0U, byte_length);
}

[[nodiscard]] std::vector<std::uint32_t> load_spirv(const std::string& path) {
  std::vector<std::uint32_t> words;
  if (std::FILE* file = std::fopen(path.c_str(), "rb")) {
    (void)std::fseek(file, 0L, SEEK_END);
    const long bytes = std::ftell(file);
    (void)std::fseek(file, 0L, SEEK_SET);
    if (bytes > 0 && bytes % 4 == 0) {
      words.resize(static_cast<std::size_t>(bytes) / sizeof(std::uint32_t));
      if (std::fread(words.data(), sizeof(std::uint32_t), words.size(), file) != words.size()) {
        words.clear();
      }
    }
    (void)std::fclose(file);
  }
  return words;
}

struct Verification final {
  bool ok = true;
  double max_abs_err = 0.0;
  double max_rel_err = 0.0;
  std::uint64_t checked = 0U;
};

// Tolerance: |gpu - ref| <= 1e-4 * max(1, |ref|). The unit floor keeps
// near-zero reference values (cancellation) from producing false failures
// while still bounding the relative error of every element.
void check_element(Verification& verification, double gpu_value, double reference) {
  const double scale = std::max(1.0, std::fabs(reference));
  const double abs_err = std::fabs(gpu_value - reference);
  verification.max_abs_err = std::max(verification.max_abs_err, abs_err);
  verification.max_rel_err = std::max(verification.max_rel_err, abs_err / scale);
  if (abs_err > kRelativeTolerance * scale) {
    verification.ok = false;
  }
  verification.checked += 1U;
}

// Owns one compute pipeline, its descriptors, the timestamp query pool, and
// the command buffer used to time repeated dispatches of one operator shader.
class OperatorKernel final {
public:
  OperatorKernel(VulkanDeviceContext& context, std::string metric)
      : context_(context), metric_(std::move(metric)) {}
  ~OperatorKernel() { destroy(); }
  OperatorKernel(const OperatorKernel&) = delete;
  OperatorKernel& operator=(const OperatorKernel&) = delete;

  [[nodiscard]] bool initialize(const std::vector<std::uint32_t>& spirv,
                                const std::vector<VkBuffer>& buffers,
                                std::uint32_t required_subgroup_size = 0U) {
    device_ = context_.device_handle();
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(context_.physical_device_handle(), &properties);
    period_ns_ = static_cast<double>(properties.limits.timestampPeriod);

    VkShaderModuleCreateInfo module_info{};
    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module_info.codeSize = spirv.size() * sizeof(std::uint32_t);
    module_info.pCode = spirv.data();
    if (vkCreateShaderModule(device_, &module_info, nullptr, &shader_) != VK_SUCCESS) {
      return false;
    }

    std::vector<VkDescriptorSetLayoutBinding> bindings(buffers.size());
    for (std::size_t index = 0U; index < bindings.size(); ++index) {
      bindings[index] = {static_cast<std::uint32_t>(index), VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1U,
                         VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo set_layout_info{};
    set_layout_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_layout_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
    set_layout_info.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(device_, &set_layout_info, nullptr, &set_layout_) !=
        VK_SUCCESS) {
      return false;
    }

    VkPushConstantRange push_range{};
    push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    push_range.offset = 0U;
    push_range.size = kPushConstantBytes;
    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1U;
    layout_info.pSetLayouts = &set_layout_;
    layout_info.pushConstantRangeCount = 1U;
    layout_info.pPushConstantRanges = &push_range;
    if (vkCreatePipelineLayout(device_, &layout_info, nullptr, &layout_) != VK_SUCCESS) {
      return false;
    }

    VkComputePipelineCreateInfo pipeline_info{};
    pipeline_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline_info.stage.module = shader_;
    pipeline_info.stage.pName = "main";
    pipeline_info.layout = layout_;
    // Cooperative-matrix fragments map onto 32-lane V_WMMA subgroups; a
    // nonzero request pins the dispatch wave size so the shader's subgroup
    // layout holds regardless of the driver's default wave selection.
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup_size{};
    if (required_subgroup_size != 0U) {
      subgroup_size.sType =
          VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
      subgroup_size.requiredSubgroupSize = required_subgroup_size;
      pipeline_info.stage.pNext = &subgroup_size;
    }
    if (vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1U, &pipeline_info, nullptr,
                                 &pipeline_) != VK_SUCCESS) {
      return false;
    }

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = static_cast<std::uint32_t>(buffers.size());
    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1U;
    pool_info.poolSizeCount = 1U;
    pool_info.pPoolSizes = &pool_size;
    if (vkCreateDescriptorPool(device_, &pool_info, nullptr, &descriptor_pool_) != VK_SUCCESS) {
      return false;
    }
    VkDescriptorSetAllocateInfo set_allocate{};
    set_allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    set_allocate.descriptorPool = descriptor_pool_;
    set_allocate.descriptorSetCount = 1U;
    set_allocate.pSetLayouts = &set_layout_;
    if (vkAllocateDescriptorSets(device_, &set_allocate, &descriptor_set_) != VK_SUCCESS) {
      return false;
    }
    std::vector<VkDescriptorBufferInfo> buffer_infos(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (std::size_t index = 0U; index < buffers.size(); ++index) {
      buffer_infos[index] = {buffers[index], 0U, VK_WHOLE_SIZE};
      writes[index] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                       nullptr,
                       descriptor_set_,
                       static_cast<std::uint32_t>(index),
                       0U,
                       1U,
                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                       nullptr,
                       &buffer_infos[index],
                       nullptr};
    }
    vkUpdateDescriptorSets(device_, static_cast<std::uint32_t>(writes.size()), writes.data(), 0U,
                           nullptr);

    VkQueryPoolCreateInfo query_info{};
    query_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    query_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    query_info.queryCount = 2U;
    if (vkCreateQueryPool(device_, &query_info, nullptr, &query_pool_) != VK_SUCCESS) {
      return false;
    }
    VkCommandPoolCreateInfo pool_create_info{};
    pool_create_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_create_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_create_info.queueFamilyIndex = context_.queue_family_index();
    if (vkCreateCommandPool(device_, &pool_create_info, nullptr, &command_pool_) != VK_SUCCESS) {
      return false;
    }
    VkCommandBufferAllocateInfo allocate_info{};
    allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate_info.commandPool = command_pool_;
    allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate_info.commandBufferCount = 1U;
    return vkAllocateCommandBuffers(device_, &allocate_info, &command_buffer_) == VK_SUCCESS;
  }

  // Records one dispatch bracketed by device timestamps, submits it on the
  // context timeline, waits, and converts the timestamp window to nanoseconds.
  [[nodiscard]] bool run(std::uint32_t groups_x, std::uint32_t groups_y, std::uint32_t groups_z,
                         const std::array<std::uint32_t, 4>& push_constants,
                         std::uint64_t timeline_value, std::uint64_t* window_ns) {
    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(command_buffer_, &begin_info) != VK_SUCCESS) {
      return false;
    }
    vkCmdResetQueryPool(command_buffer_, query_pool_, 0U, 2U);
    vkCmdWriteTimestamp(command_buffer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, 0U);
    vkCmdBindPipeline(command_buffer_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdBindDescriptorSets(command_buffer_, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0U, 1U,
                            &descriptor_set_, 0U, nullptr);
    vkCmdPushConstants(command_buffer_, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0U,
                       kPushConstantBytes, push_constants.data());
    vkCmdDispatch(command_buffer_, groups_x, groups_y, groups_z);
    vkCmdWriteTimestamp(command_buffer_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, 1U);
    if (vkEndCommandBuffer(command_buffer_) != VK_SUCCESS) {
      return false;
    }
    if (context_.submit_commands(1U, command_buffer_, 0U, timeline_value) !=
        DeviceStatus::success) {
      return false;
    }
    if (context_.wait(1U, timeline_value, UINT64_C(10000000000)) != DeviceStatus::success) {
      return false;
    }
    std::uint64_t stamps[2] = {0U, 0U};
    if (vkGetQueryPoolResults(device_, query_pool_, 0U, 2U, sizeof(stamps), stamps,
                              sizeof(std::uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) {
      return false;
    }
    *window_ns =
        static_cast<std::uint64_t>(static_cast<double>(stamps[1] - stamps[0]) * period_ns_);
    return true;
  }

  [[nodiscard]] const std::string& metric() const noexcept { return metric_; }

private:
  void destroy() noexcept {
    if (device_ == VK_NULL_HANDLE) {
      return;
    }
    if (command_buffer_ != VK_NULL_HANDLE) {
      vkFreeCommandBuffers(device_, command_pool_, 1U, &command_buffer_);
    }
    if (command_pool_ != VK_NULL_HANDLE) {
      vkDestroyCommandPool(device_, command_pool_, nullptr);
    }
    if (query_pool_ != VK_NULL_HANDLE) {
      vkDestroyQueryPool(device_, query_pool_, nullptr);
    }
    if (descriptor_set_ != VK_NULL_HANDLE && descriptor_pool_ != VK_NULL_HANDLE) {
      vkFreeDescriptorSets(device_, descriptor_pool_, 1U, &descriptor_set_);
    }
    if (descriptor_pool_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorPool(device_, descriptor_pool_, nullptr);
    }
    if (set_layout_ != VK_NULL_HANDLE) {
      vkDestroyDescriptorSetLayout(device_, set_layout_, nullptr);
    }
    if (pipeline_ != VK_NULL_HANDLE) {
      vkDestroyPipeline(device_, pipeline_, nullptr);
    }
    if (layout_ != VK_NULL_HANDLE) {
      vkDestroyPipelineLayout(device_, layout_, nullptr);
    }
    if (shader_ != VK_NULL_HANDLE) {
      vkDestroyShaderModule(device_, shader_, nullptr);
    }
  }

  VulkanDeviceContext& context_;
  std::string metric_;
  VkDevice device_ = VK_NULL_HANDLE;
  double period_ns_ = 1.0;
  VkShaderModule shader_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
  VkDescriptorSet descriptor_set_ = VK_NULL_HANDLE;
  VkQueryPool query_pool_ = VK_NULL_HANDLE;
  VkCommandPool command_pool_ = VK_NULL_HANDLE;
  VkCommandBuffer command_buffer_ = VK_NULL_HANDLE;
};

struct Measurement final {
  std::vector<std::uint64_t> windows;
  std::uint64_t p50 = 0U;
  std::uint64_t p95 = 0U;
};

// Two warmup dispatches followed by the measured dispatches (ten device
// executions per shape in total). Returns false on any launch failure.
[[nodiscard]] bool measure_shape(OperatorKernel& kernel, std::uint32_t groups_x,
                                 std::uint32_t groups_y, std::uint32_t groups_z,
                                 const std::array<std::uint32_t, 4>& push_constants,
                                 std::uint64_t* timeline, Measurement* out) {
  std::uint64_t window = 0U;
  for (std::uint32_t index = 0U; index < kWarmupRuns; ++index) {
    if (!kernel.run(groups_x, groups_y, groups_z, push_constants, (*timeline)++, &window)) {
      return false;
    }
  }
  out->windows.clear();
  for (std::uint32_t index = 0U; index < kMeasuredRuns; ++index) {
    if (!kernel.run(groups_x, groups_y, groups_z, push_constants, (*timeline)++, &window)) {
      return false;
    }
    out->windows.push_back(window);
  }
  std::vector<std::uint64_t> sorted = out->windows;
  std::sort(sorted.begin(), sorted.end());
  out->p50 = sorted[(sorted.size() * 50U) / 100U];
  out->p95 = sorted[(sorted.size() * 95U) / 100U];
  return true;
}

void emit_samples(const std::string& metric, const char* sample_suffix, const char* unit,
                  const std::vector<std::uint64_t>& values) {
  const std::string name = metric + sample_suffix;
  for (std::size_t index = 0U; index < values.size(); ++index) {
    mf_benchmark_emit_sample(name.c_str(), static_cast<std::uint32_t>(index), values[index],
                             unit);
  }
  std::vector<std::uint64_t> sorted = values;
  mf_benchmark_emit_summary_u64(name.c_str(), sorted.data(),
                                static_cast<std::uint32_t>(sorted.size()));
}

// Compute-bound reporting: window plus flop/s samples and a TFLOP/s line.
void emit_flops_result(const std::string& metric, double flops_per_launch,
                       const Measurement& measurement, const Verification& verification,
                       bool launch_ok) {
  mf_benchmark_emit_metadata_u64((metric + ".flops_per_launch").c_str(),
                                 static_cast<std::uint64_t>(flops_per_launch));
  if (!launch_ok) {
    (void)std::printf("[%s] LAUNCH FAILED: no measurement reported\n", metric.c_str());
    return;
  }
  emit_samples(metric, ".window_ns", "ns", measurement.windows);
  std::vector<std::uint64_t> throughput;
  throughput.reserve(measurement.windows.size());
  for (const std::uint64_t window : measurement.windows) {
    throughput.push_back(static_cast<std::uint64_t>(flops_per_launch * 1.0e9 /
                                                    static_cast<double>(window)));
  }
  emit_samples(metric, ".throughput", "flop/s", throughput);
  const double tflops_p50 =
      flops_per_launch / static_cast<double>(measurement.p50) / 1000.0;
  (void)std::printf(
      "[%s] window p50=%.1f us p95=%.1f us | %.3f TFLOP/s (p50, flops=2*M*N*K or 4*S*S*D) | "
      "%u measured samples | verified %llu elements, max_abs_err=%.3e max_rel_err=%.3e "
      "(tol 1e-4)\n",
      metric.c_str(), static_cast<double>(measurement.p50) / 1000.0,
      static_cast<double>(measurement.p95) / 1000.0, tflops_p50,
      static_cast<unsigned>(measurement.windows.size()),
      static_cast<unsigned long long>(verification.checked), verification.max_abs_err,
      verification.max_rel_err);
  if (!verification.ok) {
    (void)std::printf("[%s] VERIFICATION FAILED\n", metric.c_str());
  }
}

// Memory-bound reporting: window plus byte/s samples and a GB/s line.
void emit_bytes_result(const std::string& metric, double bytes_per_launch,
                       const Measurement& measurement, const Verification& verification,
                       bool launch_ok) {
  mf_benchmark_emit_metadata_u64((metric + ".bytes_per_launch").c_str(),
                                 static_cast<std::uint64_t>(bytes_per_launch));
  if (!launch_ok) {
    (void)std::printf("[%s] LAUNCH FAILED: no measurement reported\n", metric.c_str());
    return;
  }
  emit_samples(metric, ".window_ns", "ns", measurement.windows);
  std::vector<std::uint64_t> throughput;
  throughput.reserve(measurement.windows.size());
  for (const std::uint64_t window : measurement.windows) {
    throughput.push_back(
        static_cast<std::uint64_t>(bytes_per_launch * 1.0e9 / static_cast<double>(window)));
  }
  emit_samples(metric, ".throughput", "byte/s", throughput);
  const double gb_s_p50 = bytes_per_launch / static_cast<double>(measurement.p50);
  (void)std::printf(
      "[%s] window p50=%.1f us p95=%.1f us | %.2f GB/s (p50, declared byte traffic) | %u "
      "measured samples | verified %llu elements, max_abs_err=%.3e max_rel_err=%.3e (tol "
      "1e-4)\n",
      metric.c_str(), static_cast<double>(measurement.p50) / 1000.0,
      static_cast<double>(measurement.p95) / 1000.0, gb_s_p50,
      static_cast<unsigned>(measurement.windows.size()),
      static_cast<unsigned long long>(verification.checked), verification.max_abs_err,
      verification.max_rel_err);
  if (!verification.ok) {
    (void)std::printf("[%s] VERIFICATION FAILED\n", metric.c_str());
  }
}

[[nodiscard]] bool allocate_staging(VulkanStagingBuffer& buffer, VkDeviceSize bytes,
                                    const char* what) {
  if (buffer.allocate(bytes, 256U) != AllocationStatus::success ||
      buffer.map() != AllocationStatus::success) {
    (void)std::printf("staging allocation failed for %s (%.1f MiB)\n", what,
                      static_cast<double>(bytes) / (1024.0 * 1024.0));
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// GEMM: C = A * B, square M = N = K, one 16x16 tile per workgroup. Buffers are
// allocated at the largest shape once; smaller shapes reuse the leading
// sub-region through the push-constant extents.
// ---------------------------------------------------------------------------
bool run_gemm(VulkanDeviceContext& context, const std::vector<std::uint32_t>& spirv,
              std::uint64_t* timeline) {
  const VkDeviceSize elements =
      static_cast<VkDeviceSize>(kGemmMaxDim) * static_cast<VkDeviceSize>(kGemmMaxDim);
  const VkDeviceSize bytes = elements * static_cast<VkDeviceSize>(sizeof(float));
  VulkanStagingBuffer a_buffer(context);
  VulkanStagingBuffer b_buffer(context);
  VulkanStagingBuffer c_buffer(context);
  if (!allocate_staging(a_buffer, bytes, "gemm A") ||
      !allocate_staging(b_buffer, bytes, "gemm B") ||
      !allocate_staging(c_buffer, bytes, "gemm C")) {
    return false;
  }
  fill_random(a_buffer, static_cast<std::uint64_t>(elements), UINT32_C(0x5EED00A1));
  fill_random(b_buffer, static_cast<std::uint64_t>(elements), UINT32_C(0x5EED00B2));
  const float* host_a = static_cast<const float*>(a_buffer.allocation().mapped);
  const float* host_b = static_cast<const float*>(b_buffer.allocation().mapped);
  float* host_c = static_cast<float*>(c_buffer.allocation().mapped);

  OperatorKernel kernel(context, "gemm");
  if (!kernel.initialize(spirv, {a_buffer.allocation().buffer, b_buffer.allocation().buffer,
                                 c_buffer.allocation().buffer})) {
    (void)std::printf("gemm pipeline initialization failed\n");
    return false;
  }

  bool all_ok = true;
  for (const std::uint32_t dim : kGemmShapes) {
    const std::array<std::uint32_t, 4> push = {dim, dim, dim, 0U};
    const std::string metric = "gemm_" + std::to_string(dim);
    std::uint64_t window = 0U;
    bool launch_ok = true;
    for (std::uint32_t index = 0U; index < kWarmupRuns && launch_ok; ++index) {
      launch_ok = kernel.run(dim / kGemmTile, dim / kGemmTile, 1U, push, (*timeline)++, &window);
    }
    if (!launch_ok) {
      (void)std::printf("gemm %u warmup launch failed\n", dim);
      all_ok = false;
      continue;
    }
    const auto out_bytes = static_cast<VkDeviceSize>(dim) * static_cast<VkDeviceSize>(dim) *
                           static_cast<VkDeviceSize>(sizeof(float));
    (void)c_buffer.invalidate(0U, out_bytes);
    Verification verification;
    // Sampled output check: 64 deterministic scattered positions plus the two
    // corners; each position recomputes the full K dot product in double.
    for (std::uint32_t sample = 0U; sample < 66U; ++sample) {
      std::uint32_t row = 0U;
      std::uint32_t col = 0U;
      if (sample == 0U) {
        row = 0U;
        col = 0U;
      } else if (sample == 1U) {
        row = dim - 1U;
        col = dim - 1U;
      } else {
        const std::uint32_t pick = sample - 2U;
        row = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(pick) * UINT64_C(2654435761)) % dim);
        col = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(pick) * UINT64_C(40503)) % dim);
      }
      double reference = 0.0;
      for (std::uint32_t k = 0U; k < dim; ++k) {
        const std::uint64_t a_index = kGemmATransposed
                                          ? static_cast<std::uint64_t>(k) * dim + row
                                          : static_cast<std::uint64_t>(row) * dim + k;
        reference += static_cast<double>(host_a[a_index]) *
                     static_cast<double>(host_b[static_cast<std::uint64_t>(k) * dim + col]);
      }
      check_element(
          verification,
          static_cast<double>(host_c[static_cast<std::uint64_t>(row) * dim + col]), reference);
    }
    if (!verification.ok) {
      (void)std::printf("gemm %u host reference verification failed\n", dim);
      all_ok = false;
      continue;
    }
    Measurement measurement;
    launch_ok =
        measure_shape(kernel, dim / kGemmTile, dim / kGemmTile, 1U, push, timeline, &measurement);
    if (!launch_ok) {
      (void)std::printf("gemm %u measured launch failed\n", dim);
      all_ok = false;
      continue;
    }
    const double flops =
        2.0 * static_cast<double>(dim) * static_cast<double>(dim) * static_cast<double>(dim);
    emit_flops_result(metric, flops, measurement, verification, true);
  }
  return all_ok;
}

// ---------------------------------------------------------------------------
// FP32-accumulate GEMM over binary16-stored operands: C = A * B with A and B
// staged as packed binary16 pairs (two values per 32-bit word), halving the
// launch traffic relative to the FP32 kernel. Operands are dyadic values
// (multiples of 0.25 in [-0.75, 0.75]), so every operand is exactly
// representable in binary16 and the host double reference over the same k
// order bounds the GPU FP32 accumulation to the standard tolerance.
// ---------------------------------------------------------------------------

uint16_t float_to_half_bits(float value) {
  std::uint32_t bits = 0U;
  std::memcpy(&bits, &value, sizeof(bits));
  const auto sign = static_cast<std::uint16_t>((bits >> 16U) & 0x8000U);
  const auto exponent = static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
  const auto mantissa = static_cast<std::uint16_t>((bits >> 13U) & 0x3FFU);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exponent) << 10U) |
                                    mantissa);
}

float half_bits_to_float(std::uint16_t bits) {
  const std::uint32_t sign = (std::uint32_t(bits) & 0x8000U) << 16U;
  const auto exponent = static_cast<std::int32_t>(bits & 0x7C00U);
  std::uint32_t out_bits = 0U;
  if (exponent != 0U) {
    out_bits = sign | (static_cast<std::uint32_t>((exponent >> 10) - 15 + 127) << 23U) |
               ((std::uint32_t(bits) & 0x3FFU) << 13U);
  }
  float out = 0.0F;
  std::memcpy(&out, &out_bits, sizeof(out));
  return out;
}

bool run_gemm_f16(VulkanDeviceContext& context, const std::vector<std::uint32_t>& spirv,
                  std::uint64_t* timeline, const char* metric_prefix = "gemm_f16") {
  const VkDeviceSize packed_elements =
      static_cast<VkDeviceSize>(kGemmF16MaxDim) * static_cast<VkDeviceSize>(kGemmF16MaxDim) / 2U;
  const VkDeviceSize packed_bytes = packed_elements * 4U;
  const VkDeviceSize out_bytes = static_cast<VkDeviceSize>(kGemmF16MaxDim) *
                                 static_cast<VkDeviceSize>(kGemmF16MaxDim) *
                                 static_cast<VkDeviceSize>(sizeof(float));
  VulkanStagingBuffer a_buffer(context);
  VulkanStagingBuffer b_buffer(context);
  VulkanStagingBuffer c_buffer(context);
  if (!allocate_staging(a_buffer, packed_bytes, "gemm f16 A") ||
      !allocate_staging(b_buffer, packed_bytes, "gemm f16 B") ||
      !allocate_staging(c_buffer, out_bytes, "gemm f16 C")) {
    return false;
  }
  auto* a_packed = static_cast<std::uint32_t*>(a_buffer.allocation().mapped);
  auto* b_packed = static_cast<std::uint32_t*>(b_buffer.allocation().mapped);
  // A is staged k-major (a[k][m], pairs packed over adjacent m); B stays
  // row-major (pairs packed over adjacent n) -- matching the shader indices.
  // Positive dyadic operands (multiples of 0.25) keep every dot-product
  // reference large and well-conditioned under FP32 accumulation over the
  // full k extent.
  for (std::uint64_t index = 0U; index < packed_elements; ++index) {
    const float lo = static_cast<float>(static_cast<std::int32_t>(index % 3U) + 1) * 0.25F;
    const float hi = static_cast<float>(static_cast<std::int32_t>((index * 3U + 1U) % 3U) + 1) * 0.25F;
    a_packed[index] = static_cast<std::uint32_t>(float_to_half_bits(lo)) |
                      (static_cast<std::uint32_t>(float_to_half_bits(hi)) << 16U);
    const float lo_b = static_cast<float>(static_cast<std::int32_t>((index * 5U + 2U) % 3U) + 1) * 0.25F;
    const float hi_b = static_cast<float>(static_cast<std::int32_t>((index * 2U + 5U) % 3U) + 1) * 0.25F;
    b_packed[index] = static_cast<std::uint32_t>(float_to_half_bits(lo_b)) |
                      (static_cast<std::uint32_t>(float_to_half_bits(hi_b)) << 16U);
  }
  (void)a_buffer.flush(0U, packed_bytes);
  (void)b_buffer.flush(0U, packed_bytes);
  float* host_c = static_cast<float*>(c_buffer.allocation().mapped);

  OperatorKernel kernel(context, metric_prefix);
  if (!kernel.initialize(spirv, {a_buffer.allocation().buffer, b_buffer.allocation().buffer,
                                 c_buffer.allocation().buffer},
                         strcmp(metric_prefix, "gemm_f16_wmma") == 0 ? 32U : 0U)) {
    (void)std::printf("%s pipeline initialization failed\n", metric_prefix);
    return false;
  }

  bool all_ok = true;
  for (const std::uint32_t dim : kGemmF16Shapes) {
    const std::array<std::uint32_t, 4> push = {dim, dim, dim, 0U};
    const std::string metric = std::string(metric_prefix) + "_" + std::to_string(dim);
    std::uint64_t window = 0U;
    bool launch_ok = true;
    for (std::uint32_t index = 0U; index < kWarmupRuns && launch_ok; ++index) {
      launch_ok = kernel.run(dim / kGemmTile, dim / kGemmTile, 1U, push, (*timeline)++, &window);
    }
    if (!launch_ok) {
      (void)std::printf("%s %u warmup launch failed\n", metric_prefix, dim);
      all_ok = false;
      continue;
    }
    (void)c_buffer.invalidate(0U, out_bytes);
    Verification verification;
    for (std::uint32_t sample = 0U; sample < 66U; ++sample) {
      std::uint32_t row = 0U;
      std::uint32_t col = 0U;
      if (sample == 0U) {
        row = 0U;
        col = 0U;
      } else if (sample == 1U) {
        row = dim - 1U;
        col = dim - 1U;
      } else {
        const std::uint32_t pick = sample - 2U;
        row = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(pick) * UINT64_C(2654435761)) % dim);
        col = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(pick) * UINT64_C(40503)) % dim);
      }
      double reference = 0.0;
      for (std::uint32_t k = 0U; k < dim; ++k) {
        // A k-major packed: a[(k * dim + row) / 2], low half = even m.
        const std::uint32_t a_word =
            a_packed[(static_cast<std::uint64_t>(k) * dim + row) >> 1U];
        const std::uint32_t b_word =
            b_packed[(static_cast<std::uint64_t>(k) * dim + col) >> 1U];
        const float a_value = half_bits_to_float(
            static_cast<std::uint16_t>((row % 2U) != 0U ? (a_word >> 16U) : (a_word & 0xFFFFU)));
        const float b_value = half_bits_to_float(
            static_cast<std::uint16_t>((col % 2U) != 0U ? (b_word >> 16U) : (b_word & 0xFFFFU)));
        reference += static_cast<double>(a_value) * static_cast<double>(b_value);
      }
      check_element(
          verification,
          static_cast<double>(host_c[static_cast<std::uint64_t>(row) * dim + col]), reference);
      if (!verification.ok) {
        (void)std::printf("%s %u FAIL (row %u, col %u) wg(%u,%u): gpu %.6g ref %.6g\n",
                          metric_prefix, dim, row, col, col / kGemmTile, row / kGemmTile,
                          host_c[static_cast<std::uint64_t>(row) * dim + col], reference);
        verification.ok = false;
      }
    }
    if (!verification.ok) {
      (void)std::printf("%s %u host reference verification failed\n", metric_prefix, dim);
      all_ok = false;
      continue;
    }
    Measurement measurement;
    launch_ok =
        measure_shape(kernel, dim / kGemmTile, dim / kGemmTile, 1U, push, timeline, &measurement);
    if (!launch_ok) {
      (void)std::printf("%s %u measured launch failed\n", metric_prefix, dim);
      all_ok = false;
      continue;
    }
    const double flops =
        2.0 * static_cast<double>(dim) * static_cast<double>(dim) * static_cast<double>(dim);
    emit_flops_result(metric, flops, measurement, verification, true);
  }
  return all_ok;
}

// ---------------------------------------------------------------------------
// MLIR-pipeline GEMM: the Kernel IR program is constructed directly and
// lowered through the Vulkan general lowering (Kernel IR -> MLIR -> SPIR-V),
// then dispatched on the physical device. The k loop is a real scf.for
// region; accumulation flows through read-modify-write on C.
// ---------------------------------------------------------------------------
bool run_gemm_mlir(VulkanDeviceContext& context,
                   const mf_vulkan_capability_profile_v1& profile,
                   std::uint64_t* timeline) {
  using enum metaflux::compiler::Opcode;
  constexpr std::uint32_t kDim = 4096U;
  constexpr std::uint32_t kBytesPerRow = kDim * 4U;   // A k-major / B row-major stride
  constexpr std::uint32_t kLocalX = 32U;
  constexpr std::uint32_t kLocalY = 32U;

  const auto mk_op = [](metaflux::compiler::Opcode opcode, std::uint32_t result,
                        std::array<std::uint32_t, 3> inputs, std::uint32_t input_count,
                        std::uint32_t attribute) {
    return metaflux::compiler::Operation{.opcode = opcode,
                                         .result = result,
                                         .inputs = inputs,
                                         .input_count = input_count,
                                         .attribute = attribute};
  };
  metaflux::compiler::Kernel kernel;
  kernel.name = "mlir_gemm_f32";
  kernel.parameters = {metaflux::compiler::Parameter{.kind = metaflux::compiler::ParameterKind::BufferU32},
                       metaflux::compiler::Parameter{.kind = metaflux::compiler::ParameterKind::BufferU32},
                       metaflux::compiler::Parameter{.kind = metaflux::compiler::ParameterKind::BufferU32},
                       metaflux::compiler::Parameter{.kind = metaflux::compiler::ParameterKind::ScalarU32},
                       metaflux::compiler::Parameter{.kind = metaflux::compiler::ParameterKind::ScalarU32},
                       metaflux::compiler::Parameter{.kind = metaflux::compiler::ParameterKind::ScalarU32}};
  kernel.registers = {
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::GlobalAddress},  // 0  C base
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::GlobalAddress},            // 1  A base
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::GlobalAddress},            // 2  B base
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::U32},                      // 3  M
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::U32},                      // 4  N
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::U32},                      // 5  K
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::U32},                      // 6  tid x (m)
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::U32},                      // 7  tid y (n)
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::U32},                      // 8  constant 4
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::U64},                      // 9  m*4 (i64 byte offset)
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::U64},                      // 10 n*4 (i64 byte offset)
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::U32},                      // 11 m*N+n
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::GlobalAddress},            // 12 C row base
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::GlobalAddress},            // 13 A base
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::GlobalAddress},            // 14 B base
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::U32},                      // 15 induction
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::F32},                      // 16 a
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::F32},                      // 17 b
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::F32},                      // 18 c
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::F32},                      // 19 prod
      metaflux::compiler::Register{.kind = metaflux::compiler::ValueKind::F32},                      // 20 sum
  };
  kernel.operations = {
      mk_op(metaflux::compiler::Opcode::LoadParameterAddress, 0U, {metaflux::compiler::kNoValue, metaflux::compiler::kNoValue, metaflux::compiler::kNoValue}, 0U, 0U),
      mk_op(metaflux::compiler::Opcode::LoadParameterAddress, 1U, {metaflux::compiler::kNoValue, metaflux::compiler::kNoValue, metaflux::compiler::kNoValue}, 0U, 1U),
      mk_op(metaflux::compiler::Opcode::LoadParameterAddress, 2U, {metaflux::compiler::kNoValue, metaflux::compiler::kNoValue, metaflux::compiler::kNoValue}, 0U, 2U),
      mk_op(metaflux::compiler::Opcode::LoadParameterU32, 3U, {metaflux::compiler::kNoValue, metaflux::compiler::kNoValue, metaflux::compiler::kNoValue}, 0U, 3U),
      mk_op(metaflux::compiler::Opcode::LoadParameterU32, 4U, {metaflux::compiler::kNoValue, metaflux::compiler::kNoValue, metaflux::compiler::kNoValue}, 0U, 4U),
      mk_op(metaflux::compiler::Opcode::LoadParameterU32, 5U, {metaflux::compiler::kNoValue, metaflux::compiler::kNoValue, metaflux::compiler::kNoValue}, 0U, 5U),
      mk_op(metaflux::compiler::Opcode::MoveSpecialU32, 6U, {metaflux::compiler::kNoValue, metaflux::compiler::kNoValue, metaflux::compiler::kNoValue}, 0U, 0U),
      mk_op(metaflux::compiler::Opcode::MoveSpecialU32, 7U, {metaflux::compiler::kNoValue, metaflux::compiler::kNoValue, metaflux::compiler::kNoValue}, 0U, 1U),
      mk_op(metaflux::compiler::Opcode::MoveImmediateU32, 8U, {metaflux::compiler::kNoValue, metaflux::compiler::kNoValue, metaflux::compiler::kNoValue}, 0U, 0U),
      mk_op(metaflux::compiler::Opcode::MultiplyWideU32, 9U, {6U}, 1U, 4U),
      mk_op(metaflux::compiler::Opcode::MultiplyWideU32, 10U, {7U}, 1U, 4U),
      mk_op(metaflux::compiler::Opcode::MadLoU32, 11U, {6U, 4U, 7U}, 3U, 0U),
      mk_op(metaflux::compiler::Opcode::AddGlobalAddress, 13U, {1U, 9U}, 2U, 0U),
      mk_op(metaflux::compiler::Opcode::AddGlobalAddress, 14U, {2U, 10U}, 2U, 0U),
      mk_op(metaflux::compiler::Opcode::AddGlobalAddress, 12U, {0U, 9U}, 2U, 0U),
      mk_op(metaflux::compiler::Opcode::LoopBegin, 15U, {5U}, 1U, 0U),
      mk_op(metaflux::compiler::Opcode::LoadGlobalF32Indexed, 16U, {13U, 15U}, 2U, kBytesPerRow),
      mk_op(metaflux::compiler::Opcode::LoadGlobalF32Indexed, 17U, {14U, 15U}, 2U, kBytesPerRow),
      mk_op(metaflux::compiler::Opcode::LoadGlobalF32Indexed, 18U, {12U, 11U}, 2U, 4U),
      mk_op(metaflux::compiler::Opcode::MultiplyRnF32, 19U, {16U, 17U}, 2U, 0U),
      mk_op(metaflux::compiler::Opcode::AddRnF32, 20U, {18U, 19U}, 2U, 0U),
      mk_op(metaflux::compiler::Opcode::StoreGlobalF32Indexed, metaflux::compiler::kNoValue,
            {12U, 11U, 20U}, 3U, 4U),
      mk_op(metaflux::compiler::Opcode::LoopEnd, metaflux::compiler::kNoValue, {}, 0U, 0U),
      mk_op(metaflux::compiler::Opcode::Return, metaflux::compiler::kNoValue, {}, 0U, 0U),
  };

  for (std::uint32_t pi = 0U; pi < kernel.parameters.size(); ++pi) {
    (void)std::printf("  param %u: kind %u\n", pi,
                      static_cast<unsigned>(kernel.parameters[pi].kind));
  }
  (void)std::printf("[mlir] constructing kernel IR\n");
  (void)std::fflush(stdout);
  metaflux::backend::vulkan::SpirvLoweredModule module{};
  (void)std::printf("[mlir] lowering\n");
  (void)std::fflush(stdout);
  const auto lowered = metaflux::backend::vulkan::lower_kernel(
      kernel, profile, {kLocalX, kLocalY, 1U}, &module);
  if (lowered.status != metaflux::backend::vulkan::LoweringStatus::success || module.spirv_binary.empty()) {
    (void)std::printf("mlir gemm lowering failed: %s\n", lowered.diagnostic.c_str());
    return false;
  }

  const VkDeviceSize elements =
      static_cast<VkDeviceSize>(kDim) * static_cast<VkDeviceSize>(kDim);
  const VkDeviceSize bytes = elements * static_cast<VkDeviceSize>(sizeof(float));
  VulkanStagingBuffer a_buffer(context);
  VulkanStagingBuffer b_buffer(context);
  VulkanStagingBuffer c_buffer(context);
  (void)std::printf("[mlir] lowering done\n");
  (void)std::fflush(stdout);
  if (!allocate_staging(a_buffer, bytes, "mlir gemm A") ||
      !allocate_staging(b_buffer, bytes, "mlir gemm B") ||
      !allocate_staging(c_buffer, bytes, "mlir gemm C")) {
    return false;
  }
  fill_random(a_buffer, static_cast<std::uint64_t>(elements), UINT32_C(0x11AA11AA));
  fill_random(b_buffer, static_cast<std::uint64_t>(elements), UINT32_C(0x22BB22BB));
  const float* host_a = static_cast<const float*>(a_buffer.allocation().mapped);
  const float* host_b = static_cast<const float*>(b_buffer.allocation().mapped);
  float* host_c = static_cast<float*>(c_buffer.allocation().mapped);

  (void)std::printf("[mlir] staging done\n");
  (void)std::fflush(stdout);
  // The lowered words are re-homed into a freshly allocated buffer before
  // pipeline creation. With the serializer's own allocation handed to RADV,
  // vkCreateComputePipelines segfaults inside radv_shader_spirv_to_nir
  // (Mesa 26.1.8, gfx1103) while byte-identical words from any other buffer
  // compile cleanly, so the module content is not the trigger.
  const std::vector<std::uint32_t> spirv_words(module.spirv_binary.begin(),
                                               module.spirv_binary.end());
  OperatorKernel op_kernel(context, "mlir_gemm");
  if (!op_kernel.initialize(spirv_words, {c_buffer.allocation().buffer,
                                          a_buffer.allocation().buffer,
                                          b_buffer.allocation().buffer})) {
    (void)std::printf("mlir gemm pipeline initialization failed\n");
    return false;
  }

  (void)std::printf("[mlir] pipeline done\n");
  (void)std::fflush(stdout);
  bool all_ok = true;
  const std::array<std::uint32_t, 4> push = {kDim, kDim, kDim, 0U};
  const std::string metric = "gemm_mlir_" + std::to_string(kDim);
  std::uint64_t window = 0U;
  bool launch_ok = true;
  for (std::uint32_t index = 0U; index < kWarmupRuns && launch_ok; ++index) {
    launch_ok = op_kernel.run(kDim / kLocalX, kDim / kLocalY, 1U, push, (*timeline)++, &window);
  }
  if (!launch_ok) {
    (void)std::printf("mlir gemm %u warmup launch failed\n", kDim);
    return false;
  }
  (void)c_buffer.invalidate(0U, bytes);
  Verification verification;
  for (std::uint32_t sample = 0U; sample < 66U; ++sample) {
    std::uint32_t row = 0U;
    std::uint32_t col = 0U;
    if (sample == 0U) {
      row = 0U;
      col = 0U;
    } else if (sample == 1U) {
      row = kDim - 1U;
      col = kDim - 1U;
    } else {
      const std::uint32_t pick = sample - 2U;
      row = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(pick) * UINT64_C(2654435761)) % kDim);
      col = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(pick) * UINT64_C(40503)) % kDim);
    }
    double reference = 0.0;
    for (std::uint32_t k = 0U; k < kDim; ++k) {
      reference += static_cast<double>(host_a[static_cast<std::uint64_t>(k) * kDim + row]) *
                   static_cast<double>(host_b[static_cast<std::uint64_t>(k) * kDim + col]);
    }
    check_element(
        verification,
        static_cast<double>(host_c[static_cast<std::uint64_t>(row) * kDim + col]), reference);
    if (!verification.ok) {
      (void)std::printf("mlir gemm first failure at (row %u, col %u)\n", row, col);
    }
  }
  if (!verification.ok) {
    (void)std::printf("mlir gemm %u host reference verification failed\n", kDim);
    return false;
  }
  Measurement measurement;
  launch_ok = measure_shape(op_kernel, kDim / kLocalX, kDim / kLocalY, 1U, push, timeline,
                            &measurement);
  if (!launch_ok) {
    (void)std::printf("mlir gemm %u measured launch failed\n", kDim);
    return false;
  }
  const double flops = 2.0 * static_cast<double>(kDim) * static_cast<double>(kDim) *
                       static_cast<double>(kDim);
  emit_flops_result(metric, flops, measurement, verification, true);
  return all_ok;
}

// Single-head flash-style SDPA with online softmax (streamed key/value tiles).
// ---------------------------------------------------------------------------
bool run_sdpa(VulkanDeviceContext& context, const std::vector<std::uint32_t>& spirv,
              std::uint64_t* timeline) {
  const auto elements = static_cast<VkDeviceSize>(kSdpaMaxSeq) *
                        static_cast<VkDeviceSize>(kSdpaHeadDim);
  const VkDeviceSize bytes = elements * static_cast<VkDeviceSize>(sizeof(float));
  VulkanStagingBuffer q_buffer(context);
  VulkanStagingBuffer k_buffer(context);
  VulkanStagingBuffer v_buffer(context);
  VulkanStagingBuffer o_buffer(context);
  if (!allocate_staging(q_buffer, bytes, "sdpa Q") ||
      !allocate_staging(k_buffer, bytes, "sdpa K") ||
      !allocate_staging(v_buffer, bytes, "sdpa V") ||
      !allocate_staging(o_buffer, bytes, "sdpa O")) {
    return false;
  }
  fill_random(q_buffer, static_cast<std::uint64_t>(elements), UINT32_C(0x5EED00C3));
  fill_random(k_buffer, static_cast<std::uint64_t>(elements), UINT32_C(0x5EED00D4));
  fill_random(v_buffer, static_cast<std::uint64_t>(elements), UINT32_C(0x5EED00E5));
  const float* host_q = static_cast<const float*>(q_buffer.allocation().mapped);
  const float* host_k = static_cast<const float*>(k_buffer.allocation().mapped);
  const float* host_v = static_cast<const float*>(v_buffer.allocation().mapped);
  float* host_o = static_cast<float*>(o_buffer.allocation().mapped);

  OperatorKernel kernel(context, "sdpa");
  if (!kernel.initialize(spirv, {q_buffer.allocation().buffer, k_buffer.allocation().buffer,
                                 v_buffer.allocation().buffer, o_buffer.allocation().buffer})) {
    (void)std::printf("sdpa pipeline initialization failed\n");
    return false;
  }

  bool all_ok = true;
  const double scale = 1.0 / std::sqrt(static_cast<double>(kSdpaHeadDim));
  for (const std::uint32_t seq : kSdpaSeqs) {
    const auto scale_bits = std::bit_cast<std::uint32_t>(static_cast<float>(scale));
    const std::array<std::uint32_t, 4> push = {seq, kSdpaHeadDim, scale_bits, 0U};
    const std::string metric = "sdpa_" + std::to_string(seq);
    std::uint64_t window = 0U;
    bool launch_ok = true;
    for (std::uint32_t index = 0U; index < kWarmupRuns && launch_ok; ++index) {
      launch_ok = kernel.run(seq / kSdpaBlockM, 1U, 1U, push, (*timeline)++, &window);
    }
    if (!launch_ok) {
      (void)std::printf("sdpa %u warmup launch failed\n", seq);
      all_ok = false;
      continue;
    }
    const auto out_bytes = static_cast<VkDeviceSize>(seq) *
                           static_cast<VkDeviceSize>(kSdpaHeadDim) *
                           static_cast<VkDeviceSize>(sizeof(float));
    (void)o_buffer.invalidate(0U, out_bytes);
    // Full double-precision reference: softmax(Q K^T * scale) V per row.
    Verification verification;
    std::vector<double> scores(seq);
    std::vector<double> accum(kSdpaHeadDim);
    for (std::uint32_t row = 0U; row < seq; ++row) {
      double max_score = -1.0e300;
      for (std::uint32_t j = 0U; j < seq; ++j) {
        double dot = 0.0;
        for (std::uint32_t d = 0U; d < kSdpaHeadDim; ++d) {
          dot += static_cast<double>(host_q[static_cast<std::uint64_t>(row) * kSdpaHeadDim + d]) *
                 static_cast<double>(host_k[static_cast<std::uint64_t>(j) * kSdpaHeadDim + d]);
        }
        scores[j] = dot * scale;
        max_score = std::max(max_score, scores[j]);
      }
      double denominator = 0.0;
      for (std::uint32_t d = 0U; d < kSdpaHeadDim; ++d) {
        accum[d] = 0.0;
      }
      for (std::uint32_t j = 0U; j < seq; ++j) {
        const double weight = std::exp(scores[j] - max_score);
        denominator += weight;
        for (std::uint32_t d = 0U; d < kSdpaHeadDim; ++d) {
          accum[d] += weight * static_cast<double>(
                                     host_v[static_cast<std::uint64_t>(j) * kSdpaHeadDim + d]);
        }
      }
      for (std::uint32_t d = 0U; d < kSdpaHeadDim; ++d) {
        check_element(verification,
                      static_cast<double>(host_o[static_cast<std::uint64_t>(row) * kSdpaHeadDim +
                                                 d]),
                      accum[d] / denominator);
      }
    }
    if (!verification.ok) {
      (void)std::printf("sdpa %u host reference verification failed\n", seq);
      all_ok = false;
      continue;
    }
    Measurement measurement;
    launch_ok = measure_shape(kernel, seq / kSdpaBlockM, 1U, 1U, push, timeline, &measurement);
    if (!launch_ok) {
      (void)std::printf("sdpa %u measured launch failed\n", seq);
      all_ok = false;
      continue;
    }
    const double flops =
        4.0 * static_cast<double>(seq) * static_cast<double>(seq) *
        static_cast<double>(kSdpaHeadDim);
    emit_flops_result(metric, flops, measurement, verification, true);
  }
  return all_ok;
}

// ---------------------------------------------------------------------------
// RMSNorm: y = x * rsqrt(mean(x^2) + eps), one workgroup per row.
// ---------------------------------------------------------------------------
bool run_rmsnorm(VulkanDeviceContext& context, const std::vector<std::uint32_t>& spirv,
                 std::uint64_t* timeline) {
  const auto elements =
      static_cast<VkDeviceSize>(kRmsNormRows) * static_cast<VkDeviceSize>(kRmsNormHidden);
  const VkDeviceSize bytes = elements * static_cast<VkDeviceSize>(sizeof(float));
  VulkanStagingBuffer x_buffer(context);
  VulkanStagingBuffer y_buffer(context);
  if (!allocate_staging(x_buffer, bytes, "rmsnorm X") ||
      !allocate_staging(y_buffer, bytes, "rmsnorm Y")) {
    return false;
  }
  fill_random(x_buffer, static_cast<std::uint64_t>(elements), UINT32_C(0x5EED00F6));
  const float* host_x = static_cast<const float*>(x_buffer.allocation().mapped);
  float* host_y = static_cast<float*>(y_buffer.allocation().mapped);

  OperatorKernel kernel(context, "rmsnorm");
  if (!kernel.initialize(spirv,
                         {x_buffer.allocation().buffer, y_buffer.allocation().buffer})) {
    (void)std::printf("rmsnorm pipeline initialization failed\n");
    return false;
  }

  const auto eps_bits = std::bit_cast<std::uint32_t>(static_cast<float>(kRmsNormEps));
  const std::array<std::uint32_t, 4> push = {kRmsNormRows, kRmsNormHidden, eps_bits, 0U};
  std::uint64_t window = 0U;
  bool launch_ok = true;
  for (std::uint32_t index = 0U; index < kWarmupRuns && launch_ok; ++index) {
    launch_ok = kernel.run(kRmsNormRows, 1U, 1U, push, (*timeline)++, &window);
  }
  if (!launch_ok) {
    (void)std::printf("rmsnorm warmup launch failed\n");
    return false;
  }
  (void)y_buffer.invalidate(0U, bytes);
  Verification verification;
  for (std::uint32_t row = 0U; row < kRmsNormRows; ++row) {
    const std::uint64_t base = static_cast<std::uint64_t>(row) * kRmsNormHidden;
    double sum_squares = 0.0;
    for (std::uint32_t e = 0U; e < kRmsNormHidden; ++e) {
      const double value = static_cast<double>(host_x[base + e]);
      sum_squares += value * value;
    }
    const double scale = 1.0 / std::sqrt(sum_squares / static_cast<double>(kRmsNormHidden) +
                                         kRmsNormEps);
    for (std::uint32_t e = 0U; e < kRmsNormHidden; ++e) {
      check_element(verification, static_cast<double>(host_y[base + e]),
                    static_cast<double>(host_x[base + e]) * scale);
    }
  }
  if (!verification.ok) {
    (void)std::printf("rmsnorm host reference verification failed\n");
    emit_bytes_result("rmsnorm_2048x4096", 0.0, Measurement{}, verification, false);
    return false;
  }
  Measurement measurement;
  if (!measure_shape(kernel, kRmsNormRows, 1U, 1U, push, timeline, &measurement)) {
    (void)std::printf("rmsnorm measured launch failed\n");
    return false;
  }
  // Declared byte traffic: one read plus one write of every row element.
  const double traffic_bytes =
      2.0 * static_cast<double>(kRmsNormRows) * static_cast<double>(kRmsNormHidden) *
      static_cast<double>(sizeof(float));
  emit_bytes_result("rmsnorm_2048x4096", traffic_bytes, measurement, verification, true);
  return true;
}

// ---------------------------------------------------------------------------
// RoPE with precomputed cos/sin tables held in device buffers.
// ---------------------------------------------------------------------------
bool run_rope(VulkanDeviceContext& context, const std::vector<std::uint32_t>& spirv,
              std::uint64_t* timeline) {
  const std::uint32_t half_dim = kRoPEDim / 2U;
  const auto elements =
      static_cast<VkDeviceSize>(kRoPESeq) * static_cast<VkDeviceSize>(kRoPEDim);
  const VkDeviceSize x_bytes = elements * static_cast<VkDeviceSize>(sizeof(float));
  const VkDeviceSize table_bytes = static_cast<VkDeviceSize>(kRoPESeq) *
                                   static_cast<VkDeviceSize>(half_dim) *
                                   static_cast<VkDeviceSize>(sizeof(float));
  VulkanStagingBuffer x_buffer(context);
  VulkanStagingBuffer cos_buffer(context);
  VulkanStagingBuffer sin_buffer(context);
  VulkanStagingBuffer y_buffer(context);
  if (!allocate_staging(x_buffer, x_bytes, "rope X") ||
      !allocate_staging(cos_buffer, table_bytes, "rope cos") ||
      !allocate_staging(sin_buffer, table_bytes, "rope sin") ||
      !allocate_staging(y_buffer, x_bytes, "rope Y")) {
    return false;
  }
  fill_random(x_buffer, static_cast<std::uint64_t>(elements), UINT32_C(0x5EED0107));
  // Precompute the rotation tables on the host: cos/sin of pos * inv_freq(f),
  // inv_freq(f) = 10000^(-2f/dim).
  {
    auto* cos_table = static_cast<float*>(cos_buffer.allocation().mapped);
    auto* sin_table = static_cast<float*>(sin_buffer.allocation().mapped);
    for (std::uint32_t pos = 0U; pos < kRoPESeq; ++pos) {
      for (std::uint32_t f = 0U; f < half_dim; ++f) {
        const double inv_freq = std::pow(
            10000.0,
            -2.0 * static_cast<double>(f) / static_cast<double>(kRoPEDim));
        const double angle = static_cast<double>(pos) * inv_freq;
        cos_table[static_cast<std::uint64_t>(pos) * half_dim + f] = static_cast<float>(std::cos(angle));
        sin_table[static_cast<std::uint64_t>(pos) * half_dim + f] = static_cast<float>(std::sin(angle));
      }
    }
    (void)cos_buffer.flush(0U, table_bytes);
    (void)sin_buffer.flush(0U, table_bytes);
  }
  const float* host_x = static_cast<const float*>(x_buffer.allocation().mapped);
  const float* host_cos = static_cast<const float*>(cos_buffer.allocation().mapped);
  const float* host_sin = static_cast<const float*>(sin_buffer.allocation().mapped);
  float* host_y = static_cast<float*>(y_buffer.allocation().mapped);

  OperatorKernel kernel(context, "rope");
  if (!kernel.initialize(spirv, {x_buffer.allocation().buffer, cos_buffer.allocation().buffer,
                                 sin_buffer.allocation().buffer,
                                 y_buffer.allocation().buffer})) {
    (void)std::printf("rope pipeline initialization failed\n");
    return false;
  }

  const std::array<std::uint32_t, 4> push = {half_dim, kRoPESeq, 0U, 0U};
  std::uint64_t window = 0U;
  bool launch_ok = true;
  for (std::uint32_t index = 0U; index < kWarmupRuns && launch_ok; ++index) {
    launch_ok = kernel.run(half_dim / 256U, kRoPESeq, 1U, push, (*timeline)++, &window);
  }
  if (!launch_ok) {
    (void)std::printf("rope warmup launch failed\n");
    return false;
  }
  (void)y_buffer.invalidate(0U, x_bytes);
  Verification verification;
  for (std::uint32_t pos = 0U; pos < kRoPESeq; ++pos) {
    const std::uint64_t row = static_cast<std::uint64_t>(pos) * kRoPEDim;
    const std::uint64_t table_row = static_cast<std::uint64_t>(pos) * half_dim;
    for (std::uint32_t f = 0U; f < half_dim; ++f) {
      const double x0 = static_cast<double>(host_x[row + 2U * f]);
      const double x1 = static_cast<double>(host_x[row + 2U * f + 1U]);
      const double c = static_cast<double>(host_cos[table_row + f]);
      const double s = static_cast<double>(host_sin[table_row + f]);
      check_element(verification, static_cast<double>(host_y[row + 2U * f]), x0 * c - x1 * s);
      check_element(verification, static_cast<double>(host_y[row + 2U * f + 1U]),
                    x0 * s + x1 * c);
    }
  }
  if (!verification.ok) {
    (void)std::printf("rope host reference verification failed\n");
    emit_bytes_result("rope_1024x4096", 0.0, Measurement{}, verification, false);
    return false;
  }
  Measurement measurement;
  if (!measure_shape(kernel, half_dim / 256U, kRoPESeq, 1U, push, timeline, &measurement)) {
    (void)std::printf("rope measured launch failed\n");
    return false;
  }
  // Declared byte traffic: read x, write y, read cos, read sin:
  // seq * dim * 4 * 3 bytes.
  const double traffic_bytes = 3.0 * static_cast<double>(kRoPESeq) *
                               static_cast<double>(kRoPEDim) *
                               static_cast<double>(sizeof(float));
  emit_bytes_result("rope_1024x4096", traffic_bytes, measurement, verification, true);
  return true;
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    (void)std::fprintf(stderr, "usage: %s SPIR-V_DIRECTORY\n", argv[0]);
    return 2;
  }
  const std::string directory = argv[1];
  const std::vector<std::uint32_t> gemm_spirv = load_spirv(directory + "/metaflux-op-gemm.spv");
  const std::vector<std::uint32_t> gemm_f16_spirv =
      load_spirv(directory + "/metaflux-op-gemm_f16.spv");
  const std::vector<std::uint32_t> gemm_f16_wmma_spirv =
      load_spirv(directory + "/metaflux-op-gemm_f16_wmma.spv");
  const std::vector<std::uint32_t> sdpa_spirv = load_spirv(directory + "/metaflux-op-sdpa.spv");
  const std::vector<std::uint32_t> rmsnorm_spirv =
      load_spirv(directory + "/metaflux-op-rmsnorm.spv");
  const std::vector<std::uint32_t> rope_spirv = load_spirv(directory + "/metaflux-op-rope.spv");
  if (gemm_spirv.empty() || gemm_f16_spirv.empty() || gemm_f16_wmma_spirv.empty() ||
      sdpa_spirv.empty() || rmsnorm_spirv.empty() || rope_spirv.empty()) {
    (void)std::fprintf(stderr, "cannot read SPIR-V shaders from %s\n", directory.c_str());
    return 1;
  }

  mf_vulkan_capability_profile_v1 profile{};
  profile.struct_size = static_cast<std::uint32_t>(sizeof(profile));
  if (mf_vulkan_probe_capabilities_v1(&profile) != MF_VULKAN_PROBE_SUCCESS) {
    (void)std::fprintf(stderr, "no qualified physical Vulkan device\n");
    return 1;
  }

  VulkanDeviceContext context(1U);
  if (context.initialize(profile) != DeviceStatus::success) {
    (void)std::fprintf(stderr, "device context initialization failed\n");
    return 1;
  }

  VkPhysicalDeviceProperties properties{};
  vkGetPhysicalDeviceProperties(context.physical_device_handle(), &properties);
  (void)std::printf("operator TFLOPS probe on %s (timestamp period %u fs, limit shared %.1f KiB, "
                    "max invocations %u)\n",
                    profile.device_name,
                    static_cast<unsigned>(properties.limits.timestampPeriod),
                    static_cast<double>(properties.limits.maxComputeSharedMemorySize) / 1024.0,
                    static_cast<unsigned>(properties.limits.maxComputeWorkGroupInvocations));
  mf_benchmark_emit_metadata_text("device_name", profile.device_name);
  mf_benchmark_emit_metadata_u64(
      "timestamp_period_fs", static_cast<std::uint64_t>(properties.limits.timestampPeriod));

  std::uint64_t timeline = 1U;
  bool all_ok = true;
  if (!run_gemm(context, gemm_spirv, &timeline)) {
    all_ok = false;
  }
  if (!run_gemm_f16(context, gemm_f16_spirv, &timeline)) {
    all_ok = false;
  }
  if (!run_gemm_f16(context, gemm_f16_wmma_spirv, &timeline, "gemm_f16_wmma")) {
    all_ok = false;
  }
  // Opt-in: the MLIR-pipeline GEMM dispatch triggers a heap-state-dependent
  // segfault inside radv_shader_spirv_to_nir (Mesa 26.1.8, gfx1103); set
  // METAFLUX_BENCH_MLIR_GEMM=1 to run the in-process case.
  if (std::getenv("METAFLUX_BENCH_MLIR_GEMM") != nullptr) {
    if (!run_gemm_mlir(context, profile, &timeline)) {
      all_ok = false;
    }
  }
  if (!run_sdpa(context, sdpa_spirv, &timeline)) {
    all_ok = false;
  }
  if (!run_rmsnorm(context, rmsnorm_spirv, &timeline)) {
    all_ok = false;
  }
  if (!run_rope(context, rope_spirv, &timeline)) {
    all_ok = false;
  }
  return all_ok ? 0 : 1;
}
