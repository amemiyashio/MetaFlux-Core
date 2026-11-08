#include "metaflux/compute/amd/rdna3/worker.hpp"

#include "metaflux/backend/execution.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <unordered_map>
#include <vector>

#if METAFLUX_COMPUTE_AMD_KFD_WORKER

#include "metaflux/execution/amd/kfd/session.hpp"
#include "metaflux/runtime/execution.h"

#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/native_kernels_blob.hpp"
#include "metaflux/client/protocol.h"

namespace metaflux::compute::amd_rdna3 {

namespace {

inline uint16_t float_to_f16(float f) noexcept {
  uint32_t x;
  std::memcpy(&x, &f, sizeof(float));
  uint32_t sign = (x >> 31) & 1U;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
  uint32_t frac = x & 0x7FFFFFU;
  if (exp <= 0) return static_cast<uint16_t>(sign << 15);
  if (exp >= 31) return static_cast<uint16_t>((sign << 15) | 0x7C00U);
  return static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(exp) << 10) | (frac >> 13));
}

inline float f16_to_float(uint16_t h) noexcept {
  uint32_t sign = (h >> 15) & 1;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t frac = h & 0x3FF;
  if (exp == 0) return sign ? -0.0f : 0.0f;
  if (exp == 31) return sign ? -INFINITY : INFINITY;
  exp = exp - 15 + 127;
  uint32_t x = (sign << 31) | (exp << 23) | (frac << 13);
  float f;
  std::memcpy(&f, &x, sizeof(float));
  return f;
}


struct ArgumentBlock {
  std::vector<std::byte> storage;
  explicit ArgumentBlock(std::size_t size=0) : storage(size) {}
  [[nodiscard]] bool is_valid() const noexcept { return !storage.empty(); }
};
std::uint64_t submit_kernel(mf_runtime_execution& context,
    const backend::amdgpu_rdna3_kfd_direct::KfdKernel& kernel,const ArgumentBlock& arguments,
    std::uint32_t gx,std::uint32_t gy,std::uint32_t gz,
    std::uint16_t bx,std::uint16_t by,std::uint16_t bz,bool completion=true,
    backend::amdgpu_rdna3_kfd_direct::AqlCoherenceScope coherence=backend::amdgpu_rdna3_kfd_direct::AqlCoherenceScope::System,
    bool ring=true) {
  mf_backend_launch_v1 request{};
  request.struct_size=sizeof(request);request.module=reinterpret_cast<std::uintptr_t>(&kernel);request.kernel_id=kernel.kernel_object();
  request.argument_bytes=reinterpret_cast<const std::uint8_t*>(arguments.storage.data());
  request.argument_size=arguments.storage.size();
  request.grid[0]=gx;request.grid[1]=gy;request.grid[2]=gz;
  request.block[0]=bx;request.block[1]=by;request.block[2]=bz;
  request.dynamic_shared_bytes=kernel.group_segment_size();
  request.flags=(completion ? 0U : MF_BACKEND_LAUNCH_NO_COMPLETION) |
      (ring ? 0U : MF_BACKEND_LAUNCH_DEFER_DOORBELL) |
      (coherence==backend::amdgpu_rdna3_kfd_direct::AqlCoherenceScope::Agent ? MF_BACKEND_LAUNCH_AGENT_COHERENCE : 0U);
  return mf_runtime_submit(&context,&request,1)==MF_BACKEND_SUCCESS ? 1 : 0;
}
bool complete_launch(mf_runtime_execution& context,execution::amd_kfd::Launch& launch,
    std::chrono::milliseconds timeout,std::string& diagnostic) {
  const auto status=mf_runtime_wait(&context,1,static_cast<std::uint64_t>(timeout.count())*1000000U);
  if (status!=MF_BACKEND_SUCCESS) {
    diagnostic="amdgpu_rdna3_kfd_direct launch: fence wait timed out or execution context lost";return false;
  }
  return launch.complete(diagnostic);
}
} // namespace

struct KernelModule::State final {
  std::shared_ptr<backend::amdgpu_rdna3_kfd_direct::KfdKernel> kernel;
  std::shared_ptr<backend::amdgpu_rdna3_kfd_direct::KfdKernel> kernel_128;
  std::shared_ptr<backend::amdgpu_rdna3_kfd_direct::KfdKernel> kernel_gemv;
  std::uint64_t generation=0;
  std::string entry_point;
  std::uint32_t kernel_operation = 0U;
  enum class OperationKind {
    Unknown,
    GemmWmma,
    GemmWmmaBias,
    GemmWmmaBiasRelu,
    GemmWmmaBiasSilu,
    GemmWmmaBiasGelu,
    RmsNormF32,
    RmsNormF16,
    RmsNormBf16,
    GemvSplitK,
    GemvW4A16SplitK,
    GemvW8A16SplitK,
    GemmWmmaW4A16,
    GemmWmmaW8A16,
    GemmWmmaSplitK,
    SplitKReduce,
    ElementwiseAddI32,
    ElementwiseAddF32,
    ElementwiseAddF16,
    ElementwiseAddBf16,
    ElementwiseMulF32,
    ElementwiseMulF16,
    ElementwiseMulBf16,
    RopeF32,
    RopeF16,
    RopeBf16,
    FlashAttention2F16,
    FlashAttention2F16Hd128,
    PagedAttentionGqaF16,
    PagedAttentionGqaF16Hd128,
    SwiGLUGemvF16,
    SwiGLUGemvBf16,
    SwiGLUFfnMacroF16,
    GemvRopeF16,
    FillU32,
  } kind = OperationKind::Unknown;
};

struct ExecutionRoute::State final {
  execution::amd_kfd::Session session;
};

KernelModule::KernelModule() : state_(std::make_unique<State>()) {}
KernelModule::~KernelModule() = default;
KernelModule::KernelModule(KernelModule&&) noexcept = default;
KernelModule& KernelModule::operator=(KernelModule&&) noexcept = default;

bool KernelModule::dispatchable() const noexcept {
  return state_ != nullptr && state_->kernel != nullptr && state_->kernel->is_valid();
}

std::string_view KernelModule::entry_point() const noexcept {
  return state_ != nullptr ? state_->entry_point : std::string_view{};
}

std::uint32_t KernelModule::kernel_operation() const noexcept {
  return state_ != nullptr ? state_->kernel_operation : 0U;
}

ExecutionRoute::ExecutionRoute() : state_(std::make_unique<State>()) {}
ExecutionRoute::~ExecutionRoute() = default;
bool ExecutionRoute::ready() const noexcept { return state_ && state_->session.ready(); }
std::size_t ExecutionRoute::test_deferred_route_count() noexcept { return execution::amd_kfd::Session::test_deferred_route_count(); }
bool ExecutionRoute::drain_deferred_reclamation() noexcept { return execution::amd_kfd::Session::drain_deferred_reclamation(); }
void ExecutionRoute::set_test_pre_launch_hook(PreLaunchHook hook, void* data) noexcept { state_->session.set_test_pre_launch_hook(hook,data); }
void ExecutionRoute::set_test_fence_timeout_override(std::optional<std::chrono::milliseconds> value) noexcept { state_->session.set_test_fence_timeout_override(value); }
void ExecutionRoute::set_test_forced_queue_idx(std::optional<std::size_t> value) noexcept { state_->session.set_test_forced_queue_idx(value); }
void ExecutionRoute::set_test_gate_fence(backend::amdgpu_rdna3_kfd_direct::KfdFence* value) noexcept { state_->session.set_test_gate_fence(value); }
backend::amdgpu_rdna3_kfd_direct::KfdMemoryPool& ExecutionRoute::test_pool() noexcept { return state_->session.test_pool(); }
std::size_t ExecutionRoute::test_pinned_cache_size() const noexcept { return state_->session.test_pinned_cache_size(); }
std::uint32_t ExecutionRoute::test_pin_count(void* value) const noexcept { return state_->session.test_pin_count(value); }
std::size_t ExecutionRoute::test_pending_timeout_pins_count(std::size_t value) const noexcept { return state_->session.test_pending_timeout_pins_count(value); }
bool ExecutionRoute::test_queue_timed_out_in_flight(std::size_t value) const noexcept { return state_->session.test_queue_timed_out_in_flight(value); }
backend::amdgpu_rdna3_kfd_direct::KfdFence* ExecutionRoute::test_queue_launch_fence(std::size_t value) noexcept { return state_->session.test_queue_launch_fence(value); }
void* ExecutionRoute::test_queue_staging_ptr(std::size_t queue, std::size_t buffer) noexcept { return state_->session.test_queue_staging_ptr(queue,buffer); }
std::unique_ptr<KernelModule>
ExecutionRoute::prepare(std::string_view entry_point,
                                    std::uint32_t kernel_operation,
                                    std::string& diagnostic) {
  if (!ready()) {
    diagnostic = "amdgpu_rdna3_kfd_direct: route is not ready";
    return nullptr;
  }

  KernelModule::State::OperationKind kind =
      KernelModule::State::OperationKind::Unknown;
  const char* symbol = nullptr;
  const char* symbol_128 = nullptr;

  if (entry_point.find("bias_silu") != std::string::npos ||
      (entry_point.find("silu") != std::string::npos && entry_point.find("bias") != std::string::npos)) {
    kind = KernelModule::State::OperationKind::GemmWmmaBiasSilu;
    symbol = "gemm_wmma_bias_silu.kd";
    symbol_128 = "gemm_wmma_128_bias_silu.kd";
  } else if (entry_point.find("bias_relu") != std::string::npos ||
             (entry_point.find("relu") != std::string::npos && entry_point.find("bias") != std::string::npos)) {
    kind = KernelModule::State::OperationKind::GemmWmmaBiasRelu;
    symbol = "gemm_wmma_bias_relu.kd";
    symbol_128 = "gemm_wmma_128_bias_relu.kd";
  } else if (entry_point.find("bias_gelu") != std::string::npos ||
             (entry_point.find("gelu") != std::string::npos && entry_point.find("bias") != std::string::npos)) {
    kind = KernelModule::State::OperationKind::GemmWmmaBiasGelu;
    symbol = "gemm_wmma_bias_gelu.kd";
    symbol_128 = "gemm_wmma_128_bias_gelu.kd";
  } else if (entry_point.find("bias") != std::string::npos ||
             entry_point == "linear-bias-f16" || entry_point == "linear-bias-bf16") {
    kind = KernelModule::State::OperationKind::GemmWmmaBias;
    symbol = "gemm_wmma_bias.kd";
    symbol_128 = "gemm_wmma_128_bias.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1 ||
             entry_point.find("gemm_wmma") != std::string::npos) {
    kind = KernelModule::State::OperationKind::GemmWmma;
    symbol = "gemm_wmma.kd";
    symbol_128 = "gemm_wmma_128.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F32_V1 ||
             entry_point == "rmsnorm_f32") {
    kind = KernelModule::State::OperationKind::RmsNormF32;
    symbol = "rmsnorm_f32.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F16_V1 ||
             entry_point == "rmsnorm_f16") {
    kind = KernelModule::State::OperationKind::RmsNormF16;
    symbol = "rmsnorm_f16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_BF16_V1 ||
             entry_point == "rmsnorm_bf16") {
    kind = KernelModule::State::OperationKind::RmsNormBf16;
    symbol = "rmsnorm_bf16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F32_V1 ||
             entry_point == "rope_f32" || entry_point == "rope") {
    kind = KernelModule::State::OperationKind::RopeF32;
    symbol = "rope_f32.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F16_V1 ||
             entry_point == "rope_f16") {
    kind = KernelModule::State::OperationKind::RopeF16;
    symbol = "rope_f16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_BF16_V1 ||
             entry_point == "rope_bf16") {
    kind = KernelModule::State::OperationKind::RopeBf16;
    symbol = "rope_bf16.kd";
  } else if (entry_point.find("gemv_w4a16") != std::string::npos ||
             entry_point.find("gemv_int4") != std::string::npos) {
    kind = KernelModule::State::OperationKind::GemvW4A16SplitK;
    symbol = "gemv_w4a16_split_k.kd";
  } else if (entry_point.find("gemv_w8a16") != std::string::npos ||
             entry_point.find("gemv_int8") != std::string::npos) {
    kind = KernelModule::State::OperationKind::GemvW8A16SplitK;
    symbol = "gemv_w8a16_split_k.kd";
  } else if (entry_point.find("gemm_wmma_w4a16") != std::string::npos ||
             entry_point.find("gemm_w4a16") != std::string::npos) {
    kind = KernelModule::State::OperationKind::GemmWmmaW4A16;
    symbol = "gemm_wmma_w4a16.kd";
  } else if (entry_point.find("gemm_wmma_w8a16") != std::string::npos ||
             entry_point.find("gemm_w8a16") != std::string::npos) {
    kind = KernelModule::State::OperationKind::GemmWmmaW8A16;
    symbol = "gemm_wmma_w8a16.kd";
  } else if (entry_point.find("gemv_split_k") != std::string::npos) {
    kind = KernelModule::State::OperationKind::GemvSplitK;
    symbol = "gemv_split_k.kd";
  } else if (entry_point.find("gemm_wmma_128_split_k") != std::string::npos ||
             entry_point.find("gemm_split_k") != std::string::npos) {
    kind = KernelModule::State::OperationKind::GemmWmmaSplitK;
    symbol = "gemm_wmma_128_split_k.kd";
  } else if (entry_point.find("split_k_reduce") != std::string::npos) {
    kind = KernelModule::State::OperationKind::SplitKReduce;
    symbol = "split_k_reduce.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_I32_V1 ||
             entry_point == "elementwise_add_i32" ||
             entry_point.find("positive_add_copy") != std::string::npos) {
    kind = KernelModule::State::OperationKind::ElementwiseAddI32;
    symbol = "elementwise_add_i32.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1 ||
             entry_point == "elementwise_add_f32") {
    kind = KernelModule::State::OperationKind::ElementwiseAddF32;
    symbol = "elementwise_add_f32.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F16_V1 ||
             entry_point == "elementwise_add_f16") {
    kind = KernelModule::State::OperationKind::ElementwiseAddF16;
    symbol = "elementwise_add_f16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_BF16_V1 ||
             entry_point == "elementwise_add_bf16") {
    kind = KernelModule::State::OperationKind::ElementwiseAddBf16;
    symbol = "elementwise_add_bf16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_F32_V1 ||
             entry_point == "elementwise_mul_f32") {
    kind = KernelModule::State::OperationKind::ElementwiseMulF32;
    symbol = "elementwise_mul_f32.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_F16_V1 ||
             entry_point == "elementwise_mul_f16") {
    kind = KernelModule::State::OperationKind::ElementwiseMulF16;
    symbol = "elementwise_mul_f16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_BF16_V1 ||
             entry_point == "elementwise_mul_bf16") {
    kind = KernelModule::State::OperationKind::ElementwiseMulBf16;
    symbol = "elementwise_mul_bf16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F16_V1 ||
             entry_point.find("flash_attention") != std::string::npos ||
             entry_point.find("sdpa") != std::string::npos) {
    if (entry_point.find("128") != std::string::npos) {
      kind = KernelModule::State::OperationKind::FlashAttention2F16Hd128;
      symbol = "flash_attention_2_f16_hd128.kd";
    } else {
      kind = KernelModule::State::OperationKind::FlashAttention2F16;
      symbol = "flash_attention_2_f16.kd";
    }
  } else if (entry_point.find("paged_attention") != std::string::npos) {
    if (entry_point.find("128") != std::string::npos) {
      kind = KernelModule::State::OperationKind::PagedAttentionGqaF16Hd128;
      symbol = "paged_attention_gqa_f16_hd128.kd";
    } else {
      kind = KernelModule::State::OperationKind::PagedAttentionGqaF16;
      symbol = "paged_attention_gqa_f16.kd";
    }
  } else if (entry_point.find("swiglu") != std::string::npos) {
    if (entry_point.find("bf16") != std::string::npos) {
      kind = KernelModule::State::OperationKind::SwiGLUGemvBf16;
      symbol = "swiglu_gemv_bf16.kd";
    } else if (entry_point.find("ffn") != std::string::npos ||
               entry_point.find("macro") != std::string::npos) {
      kind = KernelModule::State::OperationKind::SwiGLUFfnMacroF16;
      symbol = "swiglu_ffn_macro_f16.kd";
    } else {
      kind = KernelModule::State::OperationKind::SwiGLUGemvF16;
      symbol = "swiglu_gemv_f16.kd";
    }
  } else if (entry_point.find("gemv_rope") != std::string::npos) {
    kind = KernelModule::State::OperationKind::GemvRopeF16;
    symbol = "gemv_rope_f16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_FILL_I32_V1 ||
             entry_point == "fill_u32") {
    kind = KernelModule::State::OperationKind::FillU32;
    symbol = "fill_u32.kd";
  } else {
    diagnostic = "amdgpu_rdna3_kfd_direct: unsupported kernel operation " + std::to_string(kernel_operation);
    return nullptr;
  }

  auto module = std::make_unique<KernelModule>();
  const auto status = state_->session.load(module->state()->kernel,
      g_amdgpu_rdna3_kfd_direct_kernels_hsaco,
      g_amdgpu_rdna3_kfd_direct_kernels_hsaco_size,
      symbol);
  if (status != backend::amdgpu_rdna3_kfd_direct::AmdgpuStatus::Success) {
    diagnostic = std::string("amdgpu_rdna3_kfd_direct: failed to load kernel ") + symbol;
    return nullptr;
  }

  if (symbol_128 != nullptr) {
    const auto status_128 = state_->session.load(module->state()->kernel_128,
         g_amdgpu_rdna3_kfd_direct_kernels_hsaco,
        g_amdgpu_rdna3_kfd_direct_kernels_hsaco_size,
        symbol_128);
    if (status_128 != backend::amdgpu_rdna3_kfd_direct::AmdgpuStatus::Success) {
      module->state()->kernel_128.reset();
    }
  }

  if (kind == KernelModule::State::OperationKind::GemmWmma ||
      kind == KernelModule::State::OperationKind::GemmWmmaBias ||
      kind == KernelModule::State::OperationKind::GemmWmmaBiasRelu ||
      kind == KernelModule::State::OperationKind::GemmWmmaBiasSilu ||
      kind == KernelModule::State::OperationKind::GemmWmmaBiasGelu) {
    const auto status_gemv = state_->session.load(module->state()->kernel_gemv,
         g_amdgpu_rdna3_kfd_direct_kernels_hsaco,
        g_amdgpu_rdna3_kfd_direct_kernels_hsaco_size,
        "gemv_split_k.kd");
    if (status_gemv != backend::amdgpu_rdna3_kfd_direct::AmdgpuStatus::Success) {
      module->state()->kernel_gemv.reset();
    }
  }

  module->state()->generation=state_->session.generation();
  module->state()->entry_point = symbol;
  module->state()->kernel_operation = kernel_operation;
  module->state()->kind = kind;
  return module;
}

bool ExecutionRoute::execute(KernelModule& module,
                                        std::span<const LaunchBuffer> buffers,
                                        std::uint32_t element_count,
                                        std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t grid_z,
                                        std::uint32_t block_x, std::uint32_t block_y, std::uint32_t block_z,
                                        std::string& diagnostic) {
  static_cast<void>(grid_z);
  static_cast<void>(block_x);
  static_cast<void>(block_y);
  static_cast<void>(block_z);
  if (!ready() || !module.dispatchable() || module.state()->generation!=state_->session.generation()) {
    diagnostic = "amdgpu_rdna3_kfd_direct: launch attempted with invalid route or module";
    return false;
  }

  // 1. Check GEMM operations for dimensions and micro-matrix fastpath
  const auto kind = module.state()->kind;
  const bool is_gemm = (kind == KernelModule::State::OperationKind::GemmWmma ||
                         kind == KernelModule::State::OperationKind::GemmWmmaBias ||
                         kind == KernelModule::State::OperationKind::GemmWmmaBiasRelu ||
                         kind == KernelModule::State::OperationKind::GemmWmmaBiasSilu ||
                         kind == KernelModule::State::OperationKind::GemmWmmaBiasGelu);
  const bool is_fused_gemm = is_gemm && (kind != KernelModule::State::OperationKind::GemmWmma);

  std::uint32_t gemm_M = 0;
  std::uint32_t gemm_N = 0;
  std::uint32_t gemm_K = 0;
  bool gemm_is_f16 = false;
  if (is_gemm) {
    if (is_fused_gemm && buffers.size() < 4) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: Fused GEMM requires at least 4 buffer arguments";
      return false;
    } else if (!is_fused_gemm && buffers.size() < 3) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMM requires at least 3 buffer arguments";
      return false;
    }
    const std::size_t desc_start = is_fused_gemm ? 4U : 3U;
    if (buffers.size() >= desc_start + 6 && buffers[desc_start + 3].bytes != nullptr) {
      gemm_M = *reinterpret_cast<const std::uint32_t*>(buffers[desc_start + 3].bytes);
      gemm_N = *reinterpret_cast<const std::uint32_t*>(buffers[desc_start + 4].bytes);
      gemm_K = *reinterpret_cast<const std::uint32_t*>(buffers[desc_start + 5].bytes);
    }
    if (gemm_M == 0U && element_count > 0) {
      const auto side = static_cast<std::uint32_t>(std::sqrt(element_count));
      if (side * side == element_count) {
        gemm_M = side; gemm_N = side; gemm_K = side;
      }
    }
    if (gemm_M == 0U) {
      gemm_M = grid_y > 0 ? grid_y * 256U : 256U;
      gemm_N = grid_x > 0 ? grid_x * 256U : 256U;
      gemm_K = gemm_N;
    }
    gemm_is_f16 = (buffers[0].size_bytes < static_cast<std::size_t>(gemm_M) * static_cast<std::size_t>(gemm_N) * sizeof(float)) ||
                  (module.state()->kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1);

    if (!state_->session.device_valid() && (gemm_M < 128 || gemm_N < 128 || gemm_K < 32)) {
      const float* bias_ptr = is_fused_gemm && buffers[3].bytes != nullptr
                                  ? reinterpret_cast<const float*>(buffers[3].bytes)
                                  : nullptr;
      const uint32_t trans_a = buffers.size() > desc_start + 1 && buffers[desc_start + 1].bytes
                                   ? *reinterpret_cast<const uint32_t*>(buffers[desc_start + 1].bytes)
                                   : 0U;
      const uint32_t trans_b = buffers.size() > desc_start + 2 && buffers[desc_start + 2].bytes
                                   ? *reinterpret_cast<const uint32_t*>(buffers[desc_start + 2].bytes)
                                   : 0U;
      const uint32_t lda = buffers.size() > desc_start + 6 && buffers[desc_start + 6].bytes
                               ? *reinterpret_cast<const uint32_t*>(buffers[desc_start + 6].bytes)
                               : gemm_M;
      const uint32_t ldb = buffers.size() > desc_start + 7 && buffers[desc_start + 7].bytes
                               ? *reinterpret_cast<const uint32_t*>(buffers[desc_start + 7].bytes)
                               : gemm_K;
      const uint32_t ldc = buffers.size() > desc_start + 8 && buffers[desc_start + 8].bytes
                               ? *reinterpret_cast<const uint32_t*>(buffers[desc_start + 8].bytes)
                               : gemm_M;

      if (gemm_is_f16 && buffers[0].bytes != nullptr && buffers[1].bytes != nullptr && buffers[2].bytes != nullptr) {
        const auto* a_ptr = reinterpret_cast<const uint16_t*>(buffers[1].bytes);
        const auto* b_ptr = reinterpret_cast<const uint16_t*>(buffers[2].bytes);
        auto* c_ptr = reinterpret_cast<uint16_t*>(buffers[0].bytes);
        for (std::uint32_t j = 0; j < gemm_N; ++j) {
          for (std::uint32_t i = 0; i < gemm_M; ++i) {
            float sum = 0.0f;
            for (std::uint32_t ki = 0; ki < gemm_K; ++ki) {
              const uint16_t a_raw = (trans_a == 0) ? a_ptr[i + ki * lda] : a_ptr[ki + i * lda];
              const uint16_t b_raw = (trans_b == 0) ? b_ptr[ki + j * ldb] : b_ptr[j + ki * ldb];
              sum += f16_to_float(a_raw) * f16_to_float(b_raw);
            }
            if (bias_ptr != nullptr) {
              sum += bias_ptr[j];
            }
            if (kind == KernelModule::State::OperationKind::GemmWmmaBiasRelu) {
              sum = std::max(0.0f, sum);
            } else if (kind == KernelModule::State::OperationKind::GemmWmmaBiasSilu) {
              sum = sum / (1.0f + std::exp(-sum));
            }
            c_ptr[i + j * ldc] = float_to_f16(sum);
          }
        }
      } else if (buffers[0].bytes != nullptr && buffers[1].bytes != nullptr && buffers[2].bytes != nullptr) {
        const auto* a_ptr = reinterpret_cast<const float*>(buffers[1].bytes);
        const auto* b_ptr = reinterpret_cast<const float*>(buffers[2].bytes);
        auto* c_ptr = reinterpret_cast<float*>(buffers[0].bytes);
        for (std::uint32_t j = 0; j < gemm_N; ++j) {
          for (std::uint32_t i = 0; i < gemm_M; ++i) {
            float sum = 0.0f;
            for (std::uint32_t ki = 0; ki < gemm_K; ++ki) {
              const float a_raw = (trans_a == 0) ? a_ptr[i + ki * lda] : a_ptr[ki + i * lda];
              const float b_raw = (trans_b == 0) ? b_ptr[ki + j * ldb] : b_ptr[j + ki * ldb];
              sum += a_raw * b_raw;
            }
            if (bias_ptr != nullptr) {
              sum += bias_ptr[j];
            }
            if (kind == KernelModule::State::OperationKind::GemmWmmaBiasRelu) {
              sum = std::max(0.0f, sum);
            } else if (kind == KernelModule::State::OperationKind::GemmWmmaBiasSilu) {
              sum = sum / (1.0f + std::exp(-sum));
            }
            c_ptr[i + j * ldc] = sum;
          }
        }
      }
      return true;
    }
  }

  const auto launch_kind = module.state()->kind;
  const bool reuse_operand_ops =
      (launch_kind == KernelModule::State::OperationKind::GemmWmma ||
       launch_kind == KernelModule::State::OperationKind::GemmWmmaBias ||
       launch_kind == KernelModule::State::OperationKind::GemmWmmaBiasRelu ||
       launch_kind == KernelModule::State::OperationKind::GemmWmmaBiasSilu ||
       launch_kind == KernelModule::State::OperationKind::GemmWmmaBiasGelu ||
       launch_kind == KernelModule::State::OperationKind::SwiGLUFfnMacroF16);
  static const bool operand_placement_enabled = [] {
    const char* e = std::getenv("MF_AMD_OPERAND_PLACEMENT");
    return e == nullptr || std::string_view(e) != "host";
  }();
  constexpr std::size_t kOperandCarveoutCap = 256ULL << 20;

  std::vector<execution::amd_kfd::Buffer> views;
  std::vector<execution::amd_kfd::Placement> placements(buffers.size());
  for (std::size_t i=0;i<buffers.size();++i) {
    const auto& buffer=buffers[i];views.push_back({buffer.bytes,buffer.size_bytes,buffer.writable,buffer.gpu_va});
    auto& placement=placements[i];
    placement.allow_pin=!(i==0 && is_gemm && gemm_is_f16);
    placement.prefer_local=operand_placement_enabled && reuse_operand_ops && i>=1 &&
        buffer.size_bytes<=kOperandCarveoutCap;
    if (i==0 && is_gemm) {
      placement.minimum_bytes=static_cast<std::size_t>(gemm_M)*gemm_N*sizeof(float);
      if (gemm_is_f16) {
        placement.decoded_bytes=static_cast<std::size_t>(gemm_M)*gemm_N*sizeof(std::uint16_t);
        placement.decode_shared=[](std::byte* dst,const std::byte* src,std::size_t bytes) {
          auto* output=reinterpret_cast<std::uint16_t*>(dst);
          const auto* input=reinterpret_cast<const float*>(src);
          for (std::size_t j=0;j<bytes/sizeof(std::uint16_t);++j) output[j]=float_to_f16(input[j]);
        };
      }
    }
    if (is_gemm && (i==1 || i==2) &&
        module.state()->kernel_operation==MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1) {
      placement.encode_shared=[](std::byte* dst,const std::byte* src,std::size_t bytes) {
        auto* output=reinterpret_cast<std::uint16_t*>(dst);
        const auto* input=reinterpret_cast<const float*>(src);
        for (std::size_t j=0;j<bytes/sizeof(float);++j) output[j]=float_to_f16(input[j]);
      };
    }
  }
  auto launch=state_->session.begin(views,placements,diagnostic);
  if (!launch) return false;
  const auto effective_gpu_vas=launch->addresses();
  mf_runtime_execution context{};
  const auto binding=launch->binding();
  if (mf_runtime_execution_bind(&context,&binding)!=MF_BACKEND_SUCCESS) {
    diagnostic="amdgpu_rdna3_kfd_direct: invalid execution binding";return false;
  }

  ArgumentBlock kernarg_alloc;

  if (is_gemm) {
    struct GemmArgs {
      std::uint64_t c;
      std::uint64_t a;
      std::uint64_t b;
      std::uint32_t m;
      std::uint32_t n;
      std::uint32_t k;
    };
    struct FusedGemmArgs {
      std::uint64_t c;
      std::uint64_t a;
      std::uint64_t b;
      std::uint64_t bias;
      std::uint32_t m;
      std::uint32_t n;
      std::uint32_t k;
    };

    if (gemm_M <= 4U && module.state()->kernel_gemv != nullptr && module.state()->kernel_gemv->is_valid()) {
      struct GemvArgs {
        std::uint64_t c_partial;
        std::uint64_t a;
        std::uint64_t b;
        std::uint32_t n;
        std::uint32_t k;
        std::uint32_t split_k;
      };
      const std::size_t kernarg_size = std::max<std::size_t>(
          module.state()->kernel_gemv->kernarg_segment_size(), sizeof(GemvArgs));
      kernarg_alloc = ArgumentBlock(kernarg_size);
      if (!kernarg_alloc.is_valid()) {
        diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
        return false;
      }
      std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

      auto* kargs = reinterpret_cast<GemvArgs*>(kernarg_alloc.storage.data());
      kargs->c_partial = effective_gpu_vas[0];
      kargs->a = effective_gpu_vas[1];
      kargs->b = effective_gpu_vas[2];
      kargs->n = gemm_N;
      kargs->k = gemm_K;
      kargs->split_k = 1U;

      const auto dispatch_id = submit_kernel(context,
          *module.state()->kernel_gemv,
          kernarg_alloc,
          ((gemm_N + 255U) / 256U) * 256U, 1U, 1U,
          256U, 1U, 1U,
          true);

      if (dispatch_id == 0) {
        diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMV Split-K decode queue submission failed";
        return false;
      }
    } else {
      // Adaptive Multi-Tile Geometry Selection:
      // When M <= 1024 or N <= 1024 (or when dimensions are multiples of 128 but not 256),
      // dispatch the 128x128 tile kernel to provide 4x more workgroups and prevent CU starvation.
      const bool use_tile_128 = (module.state()->kernel_128 != nullptr) &&
                                ((gemm_M <= 1024U || gemm_N <= 1024U) || (gemm_M % 256U != 0U || gemm_N % 256U != 0U));

      const backend::amdgpu_rdna3_kfd_direct::KfdKernel& exec_kernel =
          use_tile_128 ? *module.state()->kernel_128 : *module.state()->kernel;

    const std::size_t kernarg_size = std::max<std::size_t>(
        exec_kernel.kernarg_segment_size(), is_fused_gemm ? sizeof(FusedGemmArgs) : sizeof(GemmArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    if (is_fused_gemm) {
      auto* kargs = reinterpret_cast<FusedGemmArgs*>(kernarg_alloc.storage.data());
      kargs->c = effective_gpu_vas[0];
      kargs->a = effective_gpu_vas[2];
      kargs->b = effective_gpu_vas[1];
      kargs->bias = effective_gpu_vas[3];
      kargs->m = gemm_N;
      kargs->n = gemm_M;
      kargs->k = gemm_K;
    } else {
      auto* kargs = reinterpret_cast<GemmArgs*>(kernarg_alloc.storage.data());
      kargs->c = effective_gpu_vas[0];
      kargs->a = effective_gpu_vas[2];
      kargs->b = effective_gpu_vas[1];
      kargs->m = gemm_N;
      kargs->n = gemm_M;
      kargs->k = gemm_K;
    }

    const std::uint32_t tile_size = use_tile_128 ? 128U : 256U;
    const std::uint16_t block_threads = use_tile_128 ? 256U : 512U;
    const std::uint32_t gx = (gemm_M + tile_size - 1U) / tile_size;
    const std::uint32_t gy = (gemm_N + tile_size - 1U) / tile_size;

    const auto dispatch_id = submit_kernel(context,
        exec_kernel,
        kernarg_alloc,
        gx * block_threads, gy, 1U,
        block_threads, 1U, 1U,
        true);

    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMM queue submission failed";
      return false;
    }
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::RmsNormF32 ||
             module.state()->kind == KernelModule::State::OperationKind::RmsNormF16 ||
             module.state()->kind == KernelModule::State::OperationKind::RmsNormBf16) {
    if (buffers.size() < 2) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: RMSNorm requires at least 2 buffer arguments";
      return false;
    }
    struct RmsNormArgs {
      std::uint64_t y;
      std::uint64_t x;
      std::uint64_t gamma;
      std::uint32_t rows;
      std::uint32_t hidden;
      float eps;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(RmsNormArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    std::uint32_t rows = grid_y > 0 ? grid_y : 1U;
    std::uint32_t hidden = grid_x > 0 ? grid_x : 4096U;
    if (element_count > 0 && rows == 1U) {
      hidden = element_count;
    }

    auto* kargs = reinterpret_cast<RmsNormArgs*>(kernarg_alloc.storage.data());
    kargs->y = effective_gpu_vas[0];
    kargs->x = effective_gpu_vas[1];
    kargs->gamma = buffers.size() >= 3 ? effective_gpu_vas[2] : 0U;
    kargs->rows = rows;
    kargs->hidden = hidden;
    kargs->eps = 1e-5f;

    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        rows * 256U, 1U, 1U,
        256U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: RMSNorm queue submission failed";
      return false;
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::GemvSplitK) {
    if (buffers.size() < 3) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMV Split-K requires at least 3 buffers";
      return false;
    }
    struct GemvArgs {
      std::uint64_t c_partial;
      std::uint64_t a;
      std::uint64_t b;
      std::uint32_t n;
      std::uint32_t k;
      std::uint32_t split_k;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(GemvArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    std::uint32_t N = grid_x > 0 ? grid_x : 4096U;
    std::uint32_t K = grid_y > 0 ? grid_y : 4096U;
    std::uint32_t split_k = grid_z > 0 ? grid_z : 16U;

    auto* kargs = reinterpret_cast<GemvArgs*>(kernarg_alloc.storage.data());
    kargs->c_partial = effective_gpu_vas[0];
    kargs->a = effective_gpu_vas[1];
    kargs->b = effective_gpu_vas[2];
    kargs->n = N;
    kargs->k = K;
    kargs->split_k = split_k;

    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        N, split_k, 1U,
        256U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMV Split-K queue submission failed";
      return false;
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::GemvW4A16SplitK) {
    if (buffers.size() < 4) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMV W4A16 Split-K requires at least 4 buffers (c_partial, a, b_packed, scales)";
      return false;
    }
    struct GemvW4A16Args {
      std::uint64_t c_partial;
      std::uint64_t a;
      std::uint64_t b_packed;
      std::uint64_t scales;
      std::uint64_t zeros;
      std::uint32_t n;
      std::uint32_t k;
      std::uint32_t split_k;
      std::uint32_t group_size;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(GemvW4A16Args));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    std::uint32_t N = grid_x > 0 ? grid_x : 4096U;
    std::uint32_t K = grid_y > 0 ? grid_y : 4096U;
    std::uint32_t split_k = grid_z > 0 ? grid_z : 16U;
    std::uint32_t group_size = element_count > 0 ? element_count : 128U;

    auto* kargs = reinterpret_cast<GemvW4A16Args*>(kernarg_alloc.storage.data());
    kargs->c_partial = effective_gpu_vas[0];
    kargs->a = effective_gpu_vas[1];
    kargs->b_packed = effective_gpu_vas[2];
    kargs->scales = effective_gpu_vas[3];
    kargs->zeros = buffers.size() >= 5 ? effective_gpu_vas[4] : 0U;
    kargs->n = N;
    kargs->k = K;
    kargs->split_k = split_k;
    kargs->group_size = group_size;

    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        N, split_k, 1U,
        256U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMV W4A16 Split-K queue submission failed";
      return false;
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::GemvW8A16SplitK) {
    if (buffers.size() < 4) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMV W8A16 Split-K requires at least 4 buffers (c_partial, a, b_packed, scales)";
      return false;
    }
    struct GemvW8A16Args {
      std::uint64_t c_partial;
      std::uint64_t a;
      std::uint64_t b_packed;
      std::uint64_t scales;
      std::uint32_t n;
      std::uint32_t k;
      std::uint32_t split_k;
      std::uint32_t group_size;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(GemvW8A16Args));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    std::uint32_t N = grid_x > 0 ? grid_x : 4096U;
    std::uint32_t K = grid_y > 0 ? grid_y : 4096U;
    std::uint32_t split_k = grid_z > 0 ? grid_z : 16U;
    std::uint32_t group_size = element_count > 0 ? element_count : 128U;

    auto* kargs = reinterpret_cast<GemvW8A16Args*>(kernarg_alloc.storage.data());
    kargs->c_partial = effective_gpu_vas[0];
    kargs->a = effective_gpu_vas[1];
    kargs->b_packed = effective_gpu_vas[2];
    kargs->scales = effective_gpu_vas[3];
    kargs->n = N;
    kargs->k = K;
    kargs->split_k = split_k;
    kargs->group_size = group_size;

    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        N, split_k, 1U,
        256U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMV W8A16 Split-K queue submission failed";
      return false;
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::GemmWmmaW4A16 ||
             module.state()->kind == KernelModule::State::OperationKind::GemmWmmaW8A16) {
    if (buffers.size() < 4) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: WMMA Quantized GEMM requires at least 4 buffers (c, a, b_packed, scales)";
      return false;
    }
    struct GemmWmmaQuantArgs {
      std::uint64_t c;
      std::uint64_t a;
      std::uint64_t b_packed;
      std::uint64_t scales;
      std::uint32_t m;
      std::uint32_t n;
      std::uint32_t k;
      std::uint32_t group_size;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(GemmWmmaQuantArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    std::uint32_t M = grid_y > 0 ? grid_y : 128U;
    std::uint32_t N = grid_x > 0 ? grid_x : 128U;
    std::uint32_t K = grid_z > 0 ? grid_z : 128U;
    std::uint32_t group_size = element_count > 0 ? element_count : 0U;

    auto* kargs = reinterpret_cast<GemmWmmaQuantArgs*>(kernarg_alloc.storage.data());
    kargs->c = effective_gpu_vas[0];
    kargs->a = effective_gpu_vas[1];
    kargs->b_packed = effective_gpu_vas[2];
    kargs->scales = effective_gpu_vas[3];
    kargs->m = M;
    kargs->n = N;
    kargs->k = K;
    kargs->group_size = group_size;

    const std::uint32_t gx = ((N + 127U) / 128U) * 256U;
    const std::uint32_t gy = (M + 127U) / 128U;

    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        gx, gy, 1U,
        256U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: WMMA Quantized GEMM queue submission failed";
      return false;
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::GemmWmmaSplitK) {
    if (buffers.size() < 3) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMM Split-K requires at least 3 buffers";
      return false;
    }
    struct GemmSplitArgs {
      std::uint64_t c_partial;
      std::uint64_t a;
      std::uint64_t b;
      std::uint32_t m;
      std::uint32_t n;
      std::uint32_t k;
      std::uint32_t split_k;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(GemmSplitArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    std::uint32_t M = grid_y > 0 ? grid_y : 128U;
    std::uint32_t N = grid_x > 0 ? grid_x : 4096U;
    std::uint32_t K = element_count > 0 ? element_count : 4096U;
    std::uint32_t split_k = grid_z > 0 ? grid_z : 4U;

    auto* kargs = reinterpret_cast<GemmSplitArgs*>(kernarg_alloc.storage.data());
    kargs->c_partial = effective_gpu_vas[0];
    kargs->a = effective_gpu_vas[1];
    kargs->b = effective_gpu_vas[2];
    kargs->m = M;
    kargs->n = N;
    kargs->k = K;
    kargs->split_k = split_k;

    const std::uint32_t gx = ((N + 127U) / 128U) * 256U;
    const std::uint32_t gy = (M + 127U) / 128U;

    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        gx, gy, split_k,
        256U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMM Split-K queue submission failed";
      return false;
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::SplitKReduce) {
    if (buffers.size() < 2) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: Split-K Reduce requires at least 2 buffers";
      return false;
    }
    struct ReduceArgs {
      std::uint64_t c;
      std::uint64_t c_partial;
      std::uint64_t bias;
      std::uint32_t total_elements;
      std::uint32_t n;
      std::uint32_t split_k;
      std::uint32_t epilogue_mode;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(ReduceArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    std::uint32_t total_elements = grid_x > 0 ? grid_x : 4096U;
    std::uint32_t N = grid_y > 0 ? grid_y : total_elements;
    std::uint32_t split_k = grid_z > 0 ? grid_z : 16U;
    std::uint32_t epilogue_mode = element_count;

    auto* kargs = reinterpret_cast<ReduceArgs*>(kernarg_alloc.storage.data());
    kargs->c = effective_gpu_vas[0];
    kargs->c_partial = effective_gpu_vas[1];
    kargs->bias = buffers.size() >= 3 ? effective_gpu_vas[2] : 0U;
    kargs->total_elements = total_elements;
    kargs->n = N;
    kargs->split_k = split_k;
    kargs->epilogue_mode = epilogue_mode;

    const std::uint32_t num_threads = (total_elements + 3U) / 4U;
    const std::uint32_t gx = ((num_threads + 255U) / 256U) * 256U;

    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        gx, 1U, 1U,
        256U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: Split-K Reduce queue submission failed";
      return false;
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::FlashAttention2F16 ||
             module.state()->kind == KernelModule::State::OperationKind::FlashAttention2F16Hd128) {
    if (buffers.size() < 4) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: FlashAttention-2 requires at least 4 buffer arguments";
      return false;
    }
    struct FlashAttentionArgs {
      std::uint64_t out;
      std::uint64_t q;
      std::uint64_t k;
      std::uint64_t v;
      std::uint32_t seq_len_q;
      std::uint32_t seq_len_kv;
      float scale;
      std::uint32_t is_causal;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(FlashAttentionArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    const std::uint32_t seq_len_q = grid_x > 0 ? grid_x : 128U;
    const std::uint32_t num_heads = grid_y > 0 ? grid_y : 4U;
    const std::uint32_t seq_len_kv = grid_z > 0 ? grid_z : seq_len_q;
    const std::uint32_t is_causal = element_count;
    const float scale = 0.125f;

    auto* kargs = reinterpret_cast<FlashAttentionArgs*>(kernarg_alloc.storage.data());
    kargs->out = effective_gpu_vas[0];
    kargs->q = effective_gpu_vas[1];
    kargs->k = effective_gpu_vas[2];
    kargs->v = effective_gpu_vas[3];
    kargs->seq_len_q = seq_len_q;
    kargs->seq_len_kv = seq_len_kv;
    kargs->scale = scale;
    kargs->is_causal = is_causal;

    const std::uint32_t num_q_blocks = (seq_len_q + 31U) / 32U;
    const std::uint32_t gx = num_q_blocks * 32U;
    const std::uint32_t gy = num_heads;

    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        gx, gy, 1U,
        32U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: FlashAttention-2 queue submission failed";
      return false;
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::PagedAttentionGqaF16 ||
             module.state()->kind == KernelModule::State::OperationKind::PagedAttentionGqaF16Hd128) {
    if (buffers.size() < 6) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: PagedAttention requires at least 6 buffer arguments (out, q, k_cache, v_cache, block_tables, seq_lens)";
      return false;
    }
    struct PagedAttentionArgs {
      std::uint64_t out;
      std::uint64_t q;
      std::uint64_t k_cache;
      std::uint64_t v_cache;
      std::uint64_t block_tables;
      std::uint64_t seq_lens;
      std::uint32_t max_num_blocks_per_seq;
      std::uint32_t num_q_heads;
      std::uint32_t num_kv_heads;
      std::uint32_t block_size;
      float scale;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(PagedAttentionArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    const std::uint32_t num_q_heads = grid_x > 0 ? grid_x : 32U;
    const std::uint32_t num_kv_heads = grid_y > 0 ? grid_y : 8U;
    const std::uint32_t batch_size = grid_z > 0 ? grid_z : 1U;
    const std::uint32_t gqa_ratio = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1U;
    const std::uint32_t block_size = (element_count >> 16) > 0 ? (element_count >> 16) : 16U;
    const std::uint32_t max_blocks = (element_count & 0xFFFFU) > 0 ? (element_count & 0xFFFFU) : 64U;
    const bool is_hd128 = (module.state()->kind == KernelModule::State::OperationKind::PagedAttentionGqaF16Hd128);
    const float scale = is_hd128 ? 0.0883883476f : 0.125f;

    auto* kargs = reinterpret_cast<PagedAttentionArgs*>(kernarg_alloc.storage.data());
    kargs->out = effective_gpu_vas[0];
    kargs->q = effective_gpu_vas[1];
    kargs->k_cache = effective_gpu_vas[2];
    kargs->v_cache = effective_gpu_vas[3];
    kargs->block_tables = effective_gpu_vas[4];
    kargs->seq_lens = effective_gpu_vas[5];
    kargs->max_num_blocks_per_seq = max_blocks;
    kargs->num_q_heads = num_q_heads;
    kargs->num_kv_heads = num_kv_heads;
    kargs->block_size = block_size;
    kargs->scale = scale;

    const std::uint16_t lx = 32U;
    const std::uint16_t ly = static_cast<std::uint16_t>(gqa_ratio);
    const std::uint16_t lz = 1U;
    const std::uint32_t gx = 32U;
    const std::uint32_t gy = num_kv_heads * gqa_ratio;
    const std::uint32_t gz = batch_size;

    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        gx, gy, gz,
        lx, ly, lz,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: PagedAttention queue submission failed";
      return false;
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::RopeF32 ||
             module.state()->kind == KernelModule::State::OperationKind::RopeF16 ||
             module.state()->kind == KernelModule::State::OperationKind::RopeBf16) {
    if (buffers.size() < 4) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: RoPE requires at least 4 buffer arguments";
      return false;
    }
    struct RopeArgs {
      std::uint64_t destination;
      std::uint64_t source;
      std::uint64_t cos_table;
      std::uint64_t sin_table;
      std::uint32_t seq_len;
      std::uint32_t head_dim;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(RopeArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    std::uint32_t seq_len = grid_x > 0 ? grid_x : 1U;
    std::uint32_t head_dim = grid_y > 0 ? grid_y : (element_count > 0 ? element_count : 64U);

    auto* kargs = reinterpret_cast<RopeArgs*>(kernarg_alloc.storage.data());
    kargs->destination = effective_gpu_vas[0];
    kargs->source = effective_gpu_vas[1];
    kargs->cos_table = effective_gpu_vas[2];
    kargs->sin_table = effective_gpu_vas[3];
    kargs->seq_len = seq_len;
    kargs->head_dim = head_dim;

    const std::uint32_t gx = ((seq_len + 255U) / 256U) * 256U;
    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        gx, 1U, 1U,
        256U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: RoPE queue submission failed";
      return false;
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::SwiGLUGemvF16 ||
             module.state()->kind == KernelModule::State::OperationKind::SwiGLUGemvBf16) {
    if (buffers.size() < 4) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: SwiGLU requires 4 buffer arguments (out, a, w_gate, w_up)";
      return false;
    }
    struct SwiGLUGemvArgs {
      std::uint64_t out;
      std::uint64_t a;
      std::uint64_t w_gate;
      std::uint64_t w_up;
      std::uint32_t n;
      std::uint32_t k;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(SwiGLUGemvArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    const std::uint32_t N = grid_x > 0 ? grid_x : 11008U;
    const std::uint32_t K = grid_y > 0 ? grid_y : 4096U;

    auto* kargs = reinterpret_cast<SwiGLUGemvArgs*>(kernarg_alloc.storage.data());
    kargs->out = effective_gpu_vas[0];
    kargs->a = effective_gpu_vas[1];
    kargs->w_gate = effective_gpu_vas[2];
    kargs->w_up = effective_gpu_vas[3];
    kargs->n = N;
    kargs->k = K;

    const std::uint32_t gx = ((N + 255U) / 256U) * 256U;
    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        gx, 1U, 1U,
        256U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: SwiGLU GEMV queue submission failed";
      return false;
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::SwiGLUFfnMacroF16) {
    if (buffers.size() < 5) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: SwiGLU FFN Macro requires 5 buffer arguments (y, x, w_gate, w_up, w_down)";
      return false;
    }
    struct SwiGLUFfnMacroArgs {
      std::uint64_t y;
      std::uint64_t x;
      std::uint64_t w_gate;
      std::uint64_t w_up;
      std::uint64_t w_down;
      std::uint32_t n;
      std::uint32_t k;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(SwiGLUFfnMacroArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    const std::uint32_t N = grid_x > 0 ? grid_x : 2048U;
    const std::uint32_t K = grid_y > 0 ? grid_y : 4096U;

    auto* kargs = reinterpret_cast<SwiGLUFfnMacroArgs*>(kernarg_alloc.storage.data());
    kargs->y = effective_gpu_vas[0];
    kargs->x = effective_gpu_vas[1];
    kargs->w_gate = effective_gpu_vas[2];
    kargs->w_up = effective_gpu_vas[3];
    kargs->w_down = effective_gpu_vas[4];
    kargs->n = N;
    kargs->k = K;

    const std::uint32_t gx = ((K + 255U) / 256U) * 256U;
    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        gx, 1U, 1U,
        256U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: SwiGLU FFN Macro queue submission failed";
      return false;
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::GemvRopeF16) {
    if (buffers.size() < 5) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: Fused GEMV+RoPE requires 5 buffer arguments (out, a, w, cos_table, sin_table)";
      return false;
    }
    struct GemvRopeArgs {
      std::uint64_t out;
      std::uint64_t a;
      std::uint64_t w;
      std::uint64_t cos_table;
      std::uint64_t sin_table;
      std::uint32_t n;
      std::uint32_t k;
      std::uint32_t head_dim;
      std::uint32_t pos;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(GemvRopeArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);

    const std::uint32_t N = grid_x > 0 ? grid_x : 4096U;
    const std::uint32_t K = grid_y > 0 ? grid_y : 4096U;
    const std::uint32_t head_dim = (element_count >> 16) > 0 ? (element_count >> 16) : 64U;
    const std::uint32_t pos = element_count & 0xFFFFU;

    auto* kargs = reinterpret_cast<GemvRopeArgs*>(kernarg_alloc.storage.data());
    kargs->out = effective_gpu_vas[0];
    kargs->a = effective_gpu_vas[1];
    kargs->w = effective_gpu_vas[2];
    kargs->cos_table = effective_gpu_vas[3];
    kargs->sin_table = effective_gpu_vas[4];
    kargs->n = N;
    kargs->k = K;
    kargs->head_dim = head_dim;
    kargs->pos = pos;

    const std::uint32_t num_pairs = (N + 1U) / 2U;
    const std::uint32_t gx = ((num_pairs + 255U) / 256U) * 256U;
    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        gx, 1U, 1U,
        256U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: Fused GEMV+RoPE queue submission failed";
      return false;
    }
  } else if (module.state()->kind == KernelModule::State::OperationKind::FillU32) {
    if (buffers.empty()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: fill requires at least 1 buffer argument";
      return false;
    }
    struct FillArgs {
      std::uint64_t out;
      std::uint32_t val;
      std::uint32_t n;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(FillArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);
    const auto count = static_cast<std::uint32_t>(buffers[0].size_bytes / sizeof(std::uint32_t));
    auto* kargs = reinterpret_cast<FillArgs*>(kernarg_alloc.storage.data());
    kargs->out = effective_gpu_vas[0];
    kargs->val = (buffers.size() > 2 && buffers[2].bytes != nullptr)
                     ? *reinterpret_cast<const std::uint32_t*>(buffers[2].bytes)
                     : element_count;
    kargs->n = count;

    // 128-bit vectorization: 4 x uint per workitem (1024 elements per workgroup)
    const std::uint32_t num_wgs = (count + 1023U) / 1024U;
    const std::uint32_t gx = (num_wgs > 0 ? num_wgs : 1U) * 256U;
    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        gx, 1U, 1U,
        256U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: fill queue submission failed";
      return false;
    }
  } else {
    // Generic elementwise Add / Mul
    if (buffers.size() < 3) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: elementwise op requires at least 3 buffer arguments";
      return false;
    }
    struct ElemArgs {
      std::uint64_t c;
      std::uint64_t a;
      std::uint64_t b;
      std::uint32_t n;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(ElemArgs));
    kernarg_alloc = ArgumentBlock(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.storage.data(), 0, kernarg_size);
    const bool is_half = (module.state()->kind == KernelModule::State::OperationKind::ElementwiseAddF16 ||
                          module.state()->kind == KernelModule::State::OperationKind::ElementwiseAddBf16 ||
                          module.state()->kind == KernelModule::State::OperationKind::ElementwiseMulF16 ||
                          module.state()->kind == KernelModule::State::OperationKind::ElementwiseMulBf16);
    const auto elem_size = is_half ? sizeof(std::uint16_t) : sizeof(float);
    const auto count = element_count > 0 ? element_count : static_cast<std::uint32_t>(buffers[0].size_bytes / elem_size);
    auto* kargs = reinterpret_cast<ElemArgs*>(kernarg_alloc.storage.data());
    kargs->c = effective_gpu_vas[0];
    kargs->a = effective_gpu_vas[1];
    kargs->b = effective_gpu_vas[2];
    kargs->n = count;

    // 128-bit vectorization:
    // FP16 / BF16: 8 elements per workitem (2048 per workgroup)
    // FP32 / I32: 4 elements per workitem (1024 per workgroup)
    const std::uint32_t elements_per_wg = is_half ? 2048U : 1024U;
    const std::uint32_t num_wgs = (count + elements_per_wg - 1U) / elements_per_wg;
    const std::uint32_t gx = (num_wgs > 0 ? num_wgs : 1U) * 256U;
    const auto dispatch_id = submit_kernel(context,
        *module.state()->kernel,
        kernarg_alloc,
        gx, 1U, 1U,
        256U, 1U, 1U,
        true);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: elementwise queue submission failed";
      return false;
    }
  }

  return complete_launch(context,*launch,std::chrono::seconds(5),diagnostic);
}


std::shared_ptr<ExecutionRoute> global_execution_route() {
  static std::mutex mutex;
  static std::weak_ptr<ExecutionRoute> route;
  std::lock_guard<std::mutex> lock(mutex);
  if (auto existing = route.lock()) {
    return existing;
  }

  const char* env = std::getenv("METAFLUX_AMDGPU_NATIVE_EXECUTION");
  if (env != nullptr && (env[0] == '0' || env[0] == 'N' || env[0] == 'n')) {
    return nullptr;
  }

  auto candidate = std::make_shared<ExecutionRoute>();
  if (!candidate->ready()) {
    return nullptr;
  }

  route = candidate;
  return candidate;
}

bool ExecutionRoute::execute_pipeline(
    KernelModule& swiglu_module,
    KernelModule& down_module,
    std::span<const LaunchBuffer> buffers,
    std::uint32_t n, std::uint32_t k,
    std::string& diagnostic) {
  if (!ready()) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: route not ready";
    return false;
  }
  if (!swiglu_module.dispatchable() || !down_module.dispatchable() ||
      swiglu_module.state()->generation!=state_->session.generation() ||
      down_module.state()->generation!=state_->session.generation()) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: invalid kernel module";
    return false;
  }
  if (buffers.size() < 6) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: requires at least 6 buffer arguments (y, x, w_gate, w_up, w_down, act_scratch)";
    return false;
  }

  std::vector<execution::amd_kfd::Buffer> views;
  std::vector<execution::amd_kfd::Placement> placements(buffers.size());
  for (const auto& buffer:buffers) views.push_back({buffer.bytes,buffer.size_bytes,buffer.writable,buffer.gpu_va});
  auto launch=state_->session.begin(views,placements,diagnostic);
  if (!launch) return false;
  const auto effective_gpu_vas=launch->addresses();
  mf_runtime_execution context{};
  const auto binding=launch->binding();
  if (mf_runtime_execution_bind(&context,&binding)!=MF_BACKEND_SUCCESS) {
    diagnostic="amdgpu_rdna3_kfd_direct: invalid execution binding";return false;
  }

  // 1. Packet 1: Fused Gate+Up SwiGLU GEMV (x, w_gate, w_up -> act_scratch)
  struct SwiGLUGemvArgs {
    std::uint64_t out;
    std::uint64_t a;
    std::uint64_t w_gate;
    std::uint64_t w_up;
    std::uint32_t n;
    std::uint32_t k;
  };
  const std::size_t karg1_size = std::max<std::size_t>(
      swiglu_module.state()->kernel->kernarg_segment_size(), sizeof(SwiGLUGemvArgs));
  auto karg1_alloc = ArgumentBlock(karg1_size);
  if (!karg1_alloc.is_valid()) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: kernarg 1 allocation failed";
    return false;
  }
  std::memset(karg1_alloc.storage.data(), 0, karg1_size);
  auto* kargs1 = reinterpret_cast<SwiGLUGemvArgs*>(karg1_alloc.storage.data());
  kargs1->out = effective_gpu_vas[5]; // act_scratch
  kargs1->a = effective_gpu_vas[1];   // x
  kargs1->w_gate = effective_gpu_vas[2]; // w_gate
  kargs1->w_up = effective_gpu_vas[3];   // w_up
  kargs1->n = n;
  kargs1->k = k;

  // 2. Packet 2: Down GEMV (act_scratch, w_down -> y)
  struct GemvArgs {
    std::uint64_t c_partial;
    std::uint64_t a;
    std::uint64_t b;
    std::uint32_t n;
    std::uint32_t k;
    std::uint32_t split_k;
  };
  const std::size_t karg2_size = std::max<std::size_t>(
      down_module.state()->kernel->kernarg_segment_size(), sizeof(GemvArgs));
  auto karg2_alloc = ArgumentBlock(karg2_size);
  if (!karg2_alloc.is_valid()) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: kernarg 2 allocation failed";
    return false;
  }
  std::memset(karg2_alloc.storage.data(), 0, karg2_size);
  auto* kargs2 = reinterpret_cast<GemvArgs*>(karg2_alloc.storage.data());
  kargs2->c_partial = effective_gpu_vas[0]; // y
  kargs2->a = effective_gpu_vas[5];         // act_scratch
  kargs2->b = effective_gpu_vas[4];         // w_down
  kargs2->n = k;                            // Down GEMV output dimension is K
  kargs2->k = n;                            // Down GEMV input dimension is N
  kargs2->split_k = 1U;


  // Submit Packet 1 with deferred doorbell (ring_doorbell = false)
  const std::uint32_t gx1 = ((n + 255U) / 256U) * 256U;
  const auto dispatch_id1 = submit_kernel(context,
      *swiglu_module.state()->kernel,
      karg1_alloc,
      gx1, 1U, 1U,
      256U, 1U, 1U,
      false, // completion is attached to the final packet
      backend::amdgpu_rdna3_kfd_direct::AqlCoherenceScope::Agent,
      false); // ring_doorbell = false (coalesced!)
  if (dispatch_id1 == 0) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: packet 1 queue submission failed";
    return false;
  }

  // Submit Packet 2 with completion fence and ring doorbell (ring_doorbell = true)
  const std::uint32_t gx2 = ((k + 255U) / 256U) * 256U;
  const auto dispatch_id2 = submit_kernel(context,
      *down_module.state()->kernel,
      karg2_alloc,
      gx2, 1U, 1U,
      256U, 1U, 1U,
      true,
      backend::amdgpu_rdna3_kfd_direct::AqlCoherenceScope::Agent,
      true); // ring_doorbell = true: single MMIO trigger flushes both packets!

  if (dispatch_id2 == 0) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: queue submission failed";
    return false;
  }

  return complete_launch(context,*launch,std::chrono::milliseconds(500),diagnostic);
}


} // namespace metaflux::compute::amd_rdna3

#else // !METAFLUX_COMPUTE_AMD_KFD_WORKER

namespace metaflux::compute::amd_rdna3 {

struct KernelModule::State final {};
KernelModule::KernelModule() : state_(std::make_unique<State>()) {}
KernelModule::~KernelModule() = default;
KernelModule::KernelModule(KernelModule&&) noexcept = default;
KernelModule& KernelModule::operator=(KernelModule&&) noexcept = default;
bool KernelModule::dispatchable() const noexcept { return false; }
std::string_view KernelModule::entry_point() const noexcept { return {}; }
std::uint32_t KernelModule::kernel_operation() const noexcept { return 0U; }

struct ExecutionRoute::State final {};
ExecutionRoute::ExecutionRoute() = default;
ExecutionRoute::~ExecutionRoute() = default;
bool ExecutionRoute::ready() const noexcept { return false; }
std::unique_ptr<KernelModule>
ExecutionRoute::prepare(std::string_view entry_point,
                                    std::uint32_t kernel_operation,
                                    std::string& diagnostic) {
  static_cast<void>(entry_point);
  static_cast<void>(kernel_operation);
  diagnostic = "amdgpu_rdna3_kfd_direct execution route is not built into this daemon";
  return nullptr;
}

bool ExecutionRoute::execute(KernelModule& module,
                                        std::span<const LaunchBuffer> buffers,
                                        std::uint32_t element_count,
                                        std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t grid_z,
                                        std::uint32_t block_x, std::uint32_t block_y, std::uint32_t block_z,
                                        std::string& diagnostic) {
  static_cast<void>(module);
  static_cast<void>(buffers);
  static_cast<void>(element_count);
  static_cast<void>(grid_x);
  static_cast<void>(grid_y);
  static_cast<void>(grid_z);
  static_cast<void>(block_x);
  static_cast<void>(block_y);
  static_cast<void>(block_z);
  diagnostic = "amdgpu_rdna3_kfd_direct execution route is not built into this daemon";
  return false;
}

bool ExecutionRoute::execute_pipeline(
    KernelModule& swiglu_module,
    KernelModule& down_module,
    std::span<const LaunchBuffer> buffers,
    std::uint32_t n, std::uint32_t k,
    std::string& diagnostic) {
  static_cast<void>(swiglu_module);
  static_cast<void>(down_module);
  static_cast<void>(buffers);
  static_cast<void>(n);
  static_cast<void>(k);
  diagnostic = "amdgpu_rdna3_kfd_direct execution route is not built into this daemon";
  return false;
}

void ExecutionRoute::set_test_pre_launch_hook(PreLaunchHook, void*) noexcept {}
void ExecutionRoute::set_test_fence_timeout_override(std::optional<std::chrono::milliseconds>) noexcept {}
void ExecutionRoute::set_test_forced_queue_idx(std::optional<std::size_t>) noexcept {}
std::size_t ExecutionRoute::test_pinned_cache_size() const noexcept { return 0; }
std::uint32_t ExecutionRoute::test_pin_count(void*) const noexcept { return 0; }
std::size_t ExecutionRoute::test_pending_timeout_pins_count(std::size_t) const noexcept { return 0; }
bool ExecutionRoute::test_queue_timed_out_in_flight(std::size_t) const noexcept { return false; }
backend::amdgpu_rdna3_kfd_direct::KfdFence* ExecutionRoute::test_queue_launch_fence(std::size_t) noexcept { return nullptr; }
void* ExecutionRoute::test_queue_staging_ptr(std::size_t, std::size_t) noexcept { return nullptr; }
std::size_t ExecutionRoute::test_deferred_route_count() noexcept { return 0; }
bool ExecutionRoute::drain_deferred_reclamation() noexcept { return true; }

std::shared_ptr<ExecutionRoute> global_execution_route() { return nullptr; }

} // namespace metaflux::compute::amd_rdna3

#endif


namespace metaflux::compute::amd_rdna3 {
mf_compute_context ExecutionRoute::compute_context() noexcept {
  std::uint64_t generation=0;
#if METAFLUX_COMPUTE_AMD_KFD_WORKER
  generation=state_->session.generation();
#endif
  return {sizeof(mf_compute_context),MF_BACKEND_TARGET_AMD_RDNA3,generation,this,&ExecutionRoute::execute_request};
}
std::unique_ptr<KernelModule> ExecutionRoute::prepare(const mf_compute_semantic_v1& semantic,
    std::string& diagnostic) {
  if (semantic.struct_size!=sizeof(semantic) || semantic.version!=MF_COMPUTE_SEMANTIC_VERSION_V1 ||
      semantic.operation!=MF_COMPUTE_SEMANTIC_ADD_U32 || semantic.reserved ||
      semantic.count_parameter!=3 || semantic.buffer_parameters[0]!=0 ||
      semantic.buffer_parameters[1]!=1 || semantic.buffer_parameters[2]!=2) {
    diagnostic="compute: unsupported compiler semantic";return nullptr;
  }
  // A target symbol is selected only after the compiler has proved the math.
  return prepare("elementwise_add_i32",0,diagnostic);
}
mf_backend_status_v1 ExecutionRoute::execute_request(mf_compute_context* context,const mf_compute_call* call) {
  void* owner=context->state;
  if (call->operation!=MF_COMPUTE_WORKER && call->operation!=MF_COMPUTE_WORKER_PIPELINE)
    return MF_BACKEND_UNSUPPORTED;
  if (call->argument_size!=sizeof(mf_compute_worker_request)) return MF_BACKEND_INVALID_ARGUMENT;
  const auto& request=*static_cast<const mf_compute_worker_request*>(call->arguments);
  if (!owner || !request.module || (request.buffer_count && !request.buffers))
    return MF_BACKEND_INVALID_ARGUMENT;
  auto& route=*static_cast<ExecutionRoute*>(owner);
#if METAFLUX_COMPUTE_AMD_KFD_WORKER
  if (!context->generation || context->generation!=route.state_->session.generation()) return MF_BACKEND_DEVICE_LOST;
#endif
  auto& module=*static_cast<KernelModule*>(request.module);
  const std::span<const LaunchBuffer> buffers{request.buffers,request.buffer_count};
  std::string diagnostic;
  bool success=false;
  if (call->operation==MF_COMPUTE_WORKER_PIPELINE) {
    if (!request.auxiliary_module) return MF_BACKEND_INVALID_ARGUMENT;
    success=route.execute_pipeline(module,*static_cast<KernelModule*>(request.auxiliary_module),
        buffers,request.n,request.k,diagnostic);
  } else {
    success=route.execute(module,buffers,request.elements,
        request.grid[0],request.grid[1],request.grid[2],
        request.block[0],request.block[1],request.block[2],diagnostic);
  }
  if (request.diagnostic && request.diagnostic_capacity) {
    const auto count=std::min(diagnostic.size(),request.diagnostic_capacity-1);
    std::memcpy(request.diagnostic,diagnostic.data(),count);request.diagnostic[count]='\0';
  }
  return success ? MF_BACKEND_SUCCESS : MF_BACKEND_INTERNAL_ERROR;
}
bool ExecutionRoute::launch(KernelModule& module,std::span<const LaunchBuffer> buffers,
    std::uint32_t elements,std::uint32_t gx,std::uint32_t gy,std::uint32_t gz,
    std::uint32_t bx,std::uint32_t by,std::uint32_t bz,std::string& diagnostic) {
  char message[1024]{};
  mf_compute_worker_request request{};
  request.module=&module;request.buffers=buffers.data();request.buffer_count=buffers.size();
  request.elements=elements;request.grid[0]=gx;request.grid[1]=gy;request.grid[2]=gz;
  request.block[0]=bx;request.block[1]=by;request.block[2]=bz;
  request.diagnostic=message;request.diagnostic_capacity=sizeof(message);
  auto context=compute_context();
  const auto status=mf_compute_invoke(&context,MF_COMPUTE_WORKER,&request,sizeof(request),nullptr,0);
  diagnostic=message;
  return status==MF_BACKEND_SUCCESS;
}
bool ExecutionRoute::launch_swiglu_pipeline(KernelModule& module,KernelModule& down,
    std::span<const LaunchBuffer> buffers,std::uint32_t n,std::uint32_t k,std::string& diagnostic) {
  char message[1024]{};
  mf_compute_worker_request request{};
  request.module=&module;request.auxiliary_module=&down;
  request.buffers=buffers.data();request.buffer_count=buffers.size();request.n=n;request.k=k;
  request.diagnostic=message;request.diagnostic_capacity=sizeof(message);
  auto context=compute_context();
  const auto status=mf_compute_invoke(&context,MF_COMPUTE_WORKER_PIPELINE,&request,sizeof(request),nullptr,0);
  diagnostic=message;
  return status==MF_BACKEND_SUCCESS;
}
} // namespace metaflux::compute::amd_rdna3
