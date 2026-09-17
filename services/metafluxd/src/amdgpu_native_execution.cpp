#include "amdgpu_native_execution.hpp"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <vector>

#if METAFLUX_DAEMON_AMDGPU_NATIVE_EXECUTION

#include "metaflux/backend/amdgpu_native/device.hpp"
#include "metaflux/backend/amdgpu_native/fence.hpp"
#include "metaflux/backend/amdgpu_native/kernel.hpp"
#include "metaflux/backend/amdgpu_native/memory.hpp"
#include "metaflux/backend/amdgpu_native/native_kernels_blob.hpp"
#include "metaflux/backend/amdgpu_native/queue.hpp"
#include "metaflux/client/protocol.h"

namespace metaflux::service {

struct AmdgpuNativeKernelModule::State final {
  std::unique_ptr<backend::amdgpu_native::KfdKernel> kernel;
  std::string entry_point;
  std::uint32_t kernel_operation = 0U;
  enum class OperationKind {
    Unknown,
    GemmWmma,
    ElementwiseAddI32,
    ElementwiseAddF32,
    ElementwiseAddF16,
    ElementwiseMulF32,
    ElementwiseMulF16,
    FillU32,
  } kind = OperationKind::Unknown;
};

struct AmdgpuNativeExecutionRoute::State final {
  backend::amdgpu_native::KfdDevice device;
  std::unique_ptr<backend::amdgpu_native::KfdMemoryPool> pool;
  std::unique_ptr<backend::amdgpu_native::KfdQueue> queue;
  std::mutex launch_mutex;
  std::vector<std::shared_ptr<backend::amdgpu_native::KfdBuffer>> staging_buffers;
  bool initialized = false;
};

AmdgpuNativeKernelModule::AmdgpuNativeKernelModule() : state_(std::make_unique<State>()) {}
AmdgpuNativeKernelModule::~AmdgpuNativeKernelModule() = default;
AmdgpuNativeKernelModule::AmdgpuNativeKernelModule(AmdgpuNativeKernelModule&&) noexcept = default;
AmdgpuNativeKernelModule& AmdgpuNativeKernelModule::operator=(AmdgpuNativeKernelModule&&) noexcept = default;

bool AmdgpuNativeKernelModule::dispatchable() const noexcept {
  return state_ != nullptr && state_->kernel != nullptr && state_->kernel->is_valid();
}

std::string_view AmdgpuNativeKernelModule::entry_point() const noexcept {
  return state_ != nullptr ? state_->entry_point : std::string_view{};
}

std::uint32_t AmdgpuNativeKernelModule::kernel_operation() const noexcept {
  return state_ != nullptr ? state_->kernel_operation : 0U;
}

AmdgpuNativeExecutionRoute::AmdgpuNativeExecutionRoute() : state_(std::make_unique<State>()) {
  if (state_->device.initialize() != backend::amdgpu_native::AmdgpuStatus::Success) {
    return;
  }
  state_->pool = std::make_unique<backend::amdgpu_native::KfdMemoryPool>();
  if (state_->pool->initialize(state_->device) != backend::amdgpu_native::AmdgpuStatus::Success) {
    return;
  }
  state_->queue = std::make_unique<backend::amdgpu_native::KfdQueue>();
  if (state_->queue->initialize(state_->device, *state_->pool) != backend::amdgpu_native::AmdgpuStatus::Success) {
    return;
  }
  state_->initialized = true;
}

AmdgpuNativeExecutionRoute::~AmdgpuNativeExecutionRoute() {
  if (state_ != nullptr) {
    state_->staging_buffers.clear();
    if (state_->queue) {
      state_->queue->shutdown();
    }
    if (state_->pool) {
      state_->pool->shutdown();
    }
    state_->device.shutdown();
  }
}

bool AmdgpuNativeExecutionRoute::ready() const noexcept {
  return state_ != nullptr && state_->initialized && state_->device.is_valid() &&
         state_->queue != nullptr && state_->queue->is_valid();
}

std::unique_ptr<AmdgpuNativeKernelModule>
AmdgpuNativeExecutionRoute::prepare(const compiler::Kernel& kernel,
                                    std::uint32_t kernel_operation,
                                    std::string& diagnostic) {
  if (!ready()) {
    diagnostic = "amdgpu_native: route is not ready";
    return nullptr;
  }

  AmdgpuNativeKernelModule::State::OperationKind kind =
      AmdgpuNativeKernelModule::State::OperationKind::Unknown;
  const char* symbol = nullptr;

  if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1 ||
      kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 ||
      kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1 ||
      kernel.name.find("gemm") != std::string::npos ||
      kernel.name.find("matmul") != std::string::npos) {
    kind = AmdgpuNativeKernelModule::State::OperationKind::GemmWmma;
    symbol = "gemm_wmma.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_I32_V1 ||
             kernel.name.find("positive_add_copy") != std::string::npos) {
    kind = AmdgpuNativeKernelModule::State::OperationKind::ElementwiseAddI32;
    symbol = "elementwise_add_i32.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1 ||
             kernel.name.find("add") != std::string::npos) {
    kind = AmdgpuNativeKernelModule::State::OperationKind::ElementwiseAddF32;
    symbol = "elementwise_add_f32.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_BF16_V1) {
    kind = AmdgpuNativeKernelModule::State::OperationKind::ElementwiseAddF16;
    symbol = "elementwise_add_f16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_F32_V1 ||
             kernel.name.find("mul") != std::string::npos) {
    kind = AmdgpuNativeKernelModule::State::OperationKind::ElementwiseMulF32;
    symbol = "elementwise_mul_f32.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_F16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_BF16_V1) {
    kind = AmdgpuNativeKernelModule::State::OperationKind::ElementwiseMulF16;
    symbol = "elementwise_mul_f16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_FILL_I32_V1 ||
             kernel.name.find("fill") != std::string::npos) {
    kind = AmdgpuNativeKernelModule::State::OperationKind::FillU32;
    symbol = "fill_u32.kd";
  } else {
    diagnostic = "amdgpu_native: unsupported kernel operation " + std::to_string(kernel_operation);
    return nullptr;
  }

  auto module = std::make_unique<AmdgpuNativeKernelModule>();
  module->state()->kernel = std::make_unique<backend::amdgpu_native::KfdKernel>();
  const auto status = module->state()->kernel->load_from_memory(
      state_->device,
      g_amdgpu_native_kernels_hsaco,
      g_amdgpu_native_kernels_hsaco_size,
      symbol);
  if (status != backend::amdgpu_native::AmdgpuStatus::Success) {
    diagnostic = std::string("amdgpu_native: failed to load kernel ") + symbol;
    return nullptr;
  }

  module->state()->entry_point = symbol;
  module->state()->kernel_operation = kernel_operation;
  module->state()->kind = kind;
  return module;
}

bool AmdgpuNativeExecutionRoute::launch(AmdgpuNativeKernelModule& module,
                                        std::span<const AmdgpuNativeLaunchBuffer> buffers,
                                        std::uint32_t element_count,
                                        std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t grid_z,
                                        std::uint32_t block_x, std::uint32_t block_y, std::uint32_t block_z,
                                        std::string& diagnostic) {
  static_cast<void>(grid_z);
  static_cast<void>(block_x);
  static_cast<void>(block_y);
  static_cast<void>(block_z);
  if (!ready() || !module.dispatchable()) {
    diagnostic = "amdgpu_native: launch attempted with invalid route or module";
    return false;
  }

  std::lock_guard<std::mutex> lock(state_->launch_mutex);

  if (state_->staging_buffers.size() < buffers.size()) {
    state_->staging_buffers.resize(buffers.size());
  }

  for (std::size_t i = 0; i < buffers.size(); ++i) {
    const std::size_t req_bytes = buffers[i].size_bytes > 0 ? buffers[i].size_bytes : 64U;
    if (state_->staging_buffers[i] == nullptr || state_->staging_buffers[i]->size() < req_bytes) {
      state_->staging_buffers[i] = state_->pool->allocate_shared_host(req_bytes);
      if (state_->staging_buffers[i] == nullptr || !state_->staging_buffers[i]->is_valid()) {
        diagnostic = "amdgpu_native launch: device memory allocation failed";
        return false;
      }
    }
    if (buffers[i].bytes != nullptr && buffers[i].size_bytes > 0) {
      std::memcpy(state_->staging_buffers[i]->cpu_ptr(), buffers[i].bytes, buffers[i].size_bytes);
    }
  }

  backend::amdgpu_native::KfdFence fence(*state_->pool);
  std::shared_ptr<backend::amdgpu_native::KfdBuffer> kernarg_buf;

  if (module.state()->kind == AmdgpuNativeKernelModule::State::OperationKind::GemmWmma) {
    if (buffers.size() < 3) {
      diagnostic = "amdgpu_native launch: GEMM requires at least 3 buffer arguments";
      return false;
    }
    struct GemmArgs {
      std::uint64_t c;
      std::uint64_t a;
      std::uint64_t b;
      std::uint32_t m;
      std::uint32_t n;
      std::uint32_t k;
    };

    std::uint32_t M = 0U;
    std::uint32_t N = 0U;
    std::uint32_t K = 0U;
    if (buffers[0].size_bytes > 0) {
      const auto total = static_cast<std::uint32_t>(buffers[0].size_bytes / sizeof(float));
      const auto dim = static_cast<std::uint32_t>(std::sqrt(total));
      if (dim * dim == total) {
        M = N = K = dim;
      }
    }
    if (M == 0U) {
      M = grid_y > 0 ? grid_y * 128U : 128U;
      N = grid_x > 0 ? grid_x * 128U : 128U;
      K = N;
    }

    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(GemmArgs));
    kernarg_buf = state_->pool->allocate_kernarg(kernarg_size);
    if (kernarg_buf == nullptr || !kernarg_buf->is_valid()) {
      diagnostic = "amdgpu_native launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_buf->cpu_ptr(), 0, kernarg_size);

    auto* kargs = static_cast<GemmArgs*>(kernarg_buf->cpu_ptr());
    kargs->c = state_->staging_buffers[0]->gpu_va();
    kargs->a = state_->staging_buffers[1]->gpu_va();
    kargs->b = state_->staging_buffers[2]->gpu_va();
    kargs->m = M;
    kargs->n = N;
    kargs->k = K;

    const std::uint32_t gx = (N + 127U) / 128U;
    const std::uint32_t gy = (M + 127U) / 128U;

    const auto dispatch_id = state_->queue->submit_kernel(
        *module.state()->kernel,
        kernarg_buf->gpu_va(),
        gx * 256U, gy, 1U,
        256U, 1U, 1U,
        &fence);

    if (dispatch_id == 0) {
      diagnostic = "amdgpu_native launch: GEMM queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuNativeKernelModule::State::OperationKind::FillU32) {
    if (buffers.empty()) {
      diagnostic = "amdgpu_native launch: fill requires at least 1 buffer argument";
      return false;
    }
    struct FillArgs {
      std::uint64_t out;
      std::uint32_t val;
      std::uint32_t n;
    };
    const std::size_t kernarg_size = std::max<std::size_t>(
        module.state()->kernel->kernarg_segment_size(), sizeof(FillArgs));
    kernarg_buf = state_->pool->allocate_kernarg(kernarg_size);
    if (kernarg_buf == nullptr || !kernarg_buf->is_valid()) {
      diagnostic = "amdgpu_native launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_buf->cpu_ptr(), 0, kernarg_size);
    const auto count = static_cast<std::uint32_t>(buffers[0].size_bytes / sizeof(std::uint32_t));
    auto* kargs = static_cast<FillArgs*>(kernarg_buf->cpu_ptr());
    kargs->out = state_->staging_buffers[0]->gpu_va();
    kargs->val = element_count;
    kargs->n = count;

    const std::uint32_t num_wgs = (count + 255U) / 256U;
    const std::uint32_t gx = (num_wgs > 0 ? num_wgs : 1U) * 256U;
    const auto dispatch_id = state_->queue->submit_kernel(
        *module.state()->kernel,
        kernarg_buf->gpu_va(),
        gx, 1U, 1U,
        256U, 1U, 1U,
        &fence);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_native launch: fill queue submission failed";
      return false;
    }
  } else {
    // Generic elementwise Add / Mul
    if (buffers.size() < 3) {
      diagnostic = "amdgpu_native launch: elementwise op requires at least 3 buffer arguments";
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
    kernarg_buf = state_->pool->allocate_kernarg(kernarg_size);
    if (kernarg_buf == nullptr || !kernarg_buf->is_valid()) {
      diagnostic = "amdgpu_native launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_buf->cpu_ptr(), 0, kernarg_size);
    const auto count = element_count > 0 ? element_count : static_cast<std::uint32_t>(buffers[0].size_bytes / sizeof(float));
    auto* kargs = static_cast<ElemArgs*>(kernarg_buf->cpu_ptr());
    kargs->c = state_->staging_buffers[0]->gpu_va();
    kargs->a = state_->staging_buffers[1]->gpu_va();
    kargs->b = state_->staging_buffers[2]->gpu_va();
    kargs->n = count;

    const std::uint32_t num_wgs = (count + 255U) / 256U;
    const std::uint32_t gx = (num_wgs > 0 ? num_wgs : 1U) * 256U;
    const auto dispatch_id = state_->queue->submit_kernel(
        *module.state()->kernel,
        kernarg_buf->gpu_va(),
        gx, 1U, 1U,
        256U, 1U, 1U,
        &fence);
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_native launch: elementwise queue submission failed";
      return false;
    }
  }

  // Hot-path hardware completion wait via lock-free signal polling
  if (!fence.wait_equal(0, std::chrono::seconds(5))) {
    diagnostic = "amdgpu_native launch: fence wait timed out";
    return false;
  }

  // Copy-back for writable output buffers
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    if (buffers[i].writable && buffers[i].bytes != nullptr && buffers[i].size_bytes > 0) {
      std::memcpy(buffers[i].bytes, state_->staging_buffers[i]->cpu_ptr(), buffers[i].size_bytes);
    }
  }

  return true;
}

std::shared_ptr<AmdgpuNativeExecutionRoute> global_amdgpu_native_execution_route() {
  static std::mutex mutex;
  static std::weak_ptr<AmdgpuNativeExecutionRoute> route;
  std::lock_guard<std::mutex> lock(mutex);
  if (auto existing = route.lock()) {
    return existing;
  }

  const char* env = std::getenv("METAFLUX_AMDGPU_NATIVE_EXECUTION");
  if (env != nullptr && (env[0] == '0' || env[0] == 'N' || env[0] == 'n')) {
    return nullptr;
  }

  auto candidate = std::make_shared<AmdgpuNativeExecutionRoute>();
  if (!candidate->ready()) {
    return nullptr;
  }

  route = candidate;
  return candidate;
}

} // namespace metaflux::service

#else // !METAFLUX_DAEMON_AMDGPU_NATIVE_EXECUTION

namespace metaflux::service {

struct AmdgpuNativeKernelModule::State final {};
AmdgpuNativeKernelModule::AmdgpuNativeKernelModule() : state_(std::make_unique<State>()) {}
AmdgpuNativeKernelModule::~AmdgpuNativeKernelModule() = default;
AmdgpuNativeKernelModule::AmdgpuNativeKernelModule(AmdgpuNativeKernelModule&&) noexcept = default;
AmdgpuNativeKernelModule& AmdgpuNativeKernelModule::operator=(AmdgpuNativeKernelModule&&) noexcept = default;
bool AmdgpuNativeKernelModule::dispatchable() const noexcept { return false; }
std::string_view AmdgpuNativeKernelModule::entry_point() const noexcept { return {}; }
std::uint32_t AmdgpuNativeKernelModule::kernel_operation() const noexcept { return 0U; }

struct AmdgpuNativeExecutionRoute::State final {};
AmdgpuNativeExecutionRoute::AmdgpuNativeExecutionRoute() = default;
AmdgpuNativeExecutionRoute::~AmdgpuNativeExecutionRoute() = default;
bool AmdgpuNativeExecutionRoute::ready() const noexcept { return false; }
std::unique_ptr<AmdgpuNativeKernelModule>
AmdgpuNativeExecutionRoute::prepare(const compiler::Kernel& kernel,
                                    std::uint32_t kernel_operation,
                                    std::string& diagnostic) {
  static_cast<void>(kernel);
  static_cast<void>(kernel_operation);
  diagnostic = "amdgpu_native execution route is not built into this daemon";
  return nullptr;
}

bool AmdgpuNativeExecutionRoute::launch(AmdgpuNativeKernelModule& module,
                                        std::span<const AmdgpuNativeLaunchBuffer> buffers,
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
  diagnostic = "amdgpu_native execution route is not built into this daemon";
  return false;
}

std::shared_ptr<AmdgpuNativeExecutionRoute> global_amdgpu_native_execution_route() { return nullptr; }

} // namespace metaflux::service

#endif
