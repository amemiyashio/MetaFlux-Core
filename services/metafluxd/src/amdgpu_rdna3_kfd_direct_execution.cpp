#include "amdgpu_rdna3_kfd_direct_execution.hpp"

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

#if METAFLUX_DAEMON_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION

#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/native_kernels_blob.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/queue.hpp"
#include "metaflux/client/protocol.h"

namespace metaflux::service {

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

} // namespace

struct AmdgpuRdna3KfdDirectKernelModule::State final {
  std::unique_ptr<backend::amdgpu_rdna3_kfd_direct::KfdKernel> kernel;
  std::unique_ptr<backend::amdgpu_rdna3_kfd_direct::KfdKernel> kernel_128;
  std::unique_ptr<backend::amdgpu_rdna3_kfd_direct::KfdKernel> kernel_gemv;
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

struct PinnedBufferEntry final {
  void* host_ptr = nullptr;
  std::size_t size_bytes = 0;
  std::uint64_t gpu_va = 0;
  std::uint32_t pin_count = 0;
};

struct QueueSlot final {
  std::unique_ptr<backend::amdgpu_rdna3_kfd_direct::KfdQueue> queue;
  std::unique_ptr<backend::amdgpu_rdna3_kfd_direct::KfdFence> launch_fence;
  std::vector<std::shared_ptr<backend::amdgpu_rdna3_kfd_direct::KfdBuffer>> staging_buffers;
  std::vector<bool> staging_local;  // staging_buffers[i] is carveout-backed
  std::vector<std::vector<void*>> pending_timeout_pins;
  bool timed_out_in_flight = false;
  std::mutex mutex;
};

struct AmdgpuRdna3KfdDirectExecutionRoute::State final {
  static constexpr std::size_t QUEUE_POOL_SIZE = 4;
  static constexpr std::size_t MAX_PINNED_CACHE_ENTRIES = 64;

  backend::amdgpu_rdna3_kfd_direct::KfdDevice device;
  std::unique_ptr<backend::amdgpu_rdna3_kfd_direct::KfdMemoryPool> pool;
  std::array<QueueSlot, QUEUE_POOL_SIZE> queues;
  std::atomic<std::size_t> round_robin_counter{0};

  std::mutex pinned_cache_mutex;
  std::unordered_map<void*, PinnedBufferEntry> pinned_cache;

  PreLaunchHook pre_launch_hook = nullptr;
  void* pre_launch_hook_user_data = nullptr;

  std::optional<std::chrono::milliseconds> test_fence_timeout_override;
  std::optional<std::size_t> test_forced_queue_idx;
  backend::amdgpu_rdna3_kfd_direct::KfdFence* test_gate_fence = nullptr;

  bool initialized = false;
};

static void drain_pending_timeout_pins_locked(
    AmdgpuRdna3KfdDirectExecutionRoute::State* state, QueueSlot& slot, bool force) {
  if (slot.pending_timeout_pins.empty()) {
    return;
  }
  // Kernargs, staging, and pinned mappings remain valid until verified device completion.
  // Never unpin if launch fence is still non-zero.
  const bool fence_drained = (slot.launch_fence && slot.launch_fence->read_value() == 0);
  if (fence_drained || (force && slot.launch_fence == nullptr)) {
    std::lock_guard<std::mutex> pin_lock(state->pinned_cache_mutex);
    for (const auto& ptrs : slot.pending_timeout_pins) {
      for (void* ptr : ptrs) {
        auto it = state->pinned_cache.find(ptr);
        if (it != state->pinned_cache.end() && it->second.pin_count > 0) {
          it->second.pin_count--;
        }
      }
    }
    slot.pending_timeout_pins.clear();
  }
}

struct PinScopeGuard final {
  AmdgpuRdna3KfdDirectExecutionRoute::State* state = nullptr;
  std::vector<void*> pinned_ptrs;
  bool active = true;

  void dismiss() noexcept { active = false; }

  ~PinScopeGuard() {
    if (active && state != nullptr && !pinned_ptrs.empty()) {
      std::lock_guard<std::mutex> lock(state->pinned_cache_mutex);
      for (void* ptr : pinned_ptrs) {
        auto it = state->pinned_cache.find(ptr);
        if (it != state->pinned_cache.end() && it->second.pin_count > 0) {
          it->second.pin_count--;
        }
      }
    }
  }
};

AmdgpuRdna3KfdDirectKernelModule::AmdgpuRdna3KfdDirectKernelModule() : state_(std::make_unique<State>()) {}
AmdgpuRdna3KfdDirectKernelModule::~AmdgpuRdna3KfdDirectKernelModule() = default;
AmdgpuRdna3KfdDirectKernelModule::AmdgpuRdna3KfdDirectKernelModule(AmdgpuRdna3KfdDirectKernelModule&&) noexcept = default;
AmdgpuRdna3KfdDirectKernelModule& AmdgpuRdna3KfdDirectKernelModule::operator=(AmdgpuRdna3KfdDirectKernelModule&&) noexcept = default;

bool AmdgpuRdna3KfdDirectKernelModule::dispatchable() const noexcept {
  return state_ != nullptr && state_->kernel != nullptr && state_->kernel->is_valid();
}

std::string_view AmdgpuRdna3KfdDirectKernelModule::entry_point() const noexcept {
  return state_ != nullptr ? state_->entry_point : std::string_view{};
}

std::uint32_t AmdgpuRdna3KfdDirectKernelModule::kernel_operation() const noexcept {
  return state_ != nullptr ? state_->kernel_operation : 0U;
}

namespace {
std::mutex g_deferred_mutex;
std::vector<std::unique_ptr<AmdgpuRdna3KfdDirectExecutionRoute::State>> g_deferred_states;
}

std::size_t AmdgpuRdna3KfdDirectExecutionRoute::test_deferred_route_count() noexcept {
  std::lock_guard<std::mutex> lock(g_deferred_mutex);
  return g_deferred_states.size();
}

bool AmdgpuRdna3KfdDirectExecutionRoute::drain_deferred_reclamation() noexcept {
  std::lock_guard<std::mutex> lock(g_deferred_mutex);
  for (auto it = g_deferred_states.begin(); it != g_deferred_states.end();) {
    auto& def_state = *it;
    bool all_drained = true;
    for (std::size_t i = 0; i < State::QUEUE_POOL_SIZE; ++i) {
      if (def_state->queues[i].launch_fence) {
        if (def_state->queues[i].launch_fence->read_value() != 0) {
          all_drained = false;
          break;
        }
      }
    }
    if (all_drained) {
      auto state_to_drain = std::move(*it);
      it = g_deferred_states.erase(it);

      for (std::size_t i = 0; i < State::QUEUE_POOL_SIZE; ++i) {
        if (state_to_drain->queues[i].queue) {
          state_to_drain->queues[i].queue->shutdown();
        }
        drain_pending_timeout_pins_locked(state_to_drain.get(), state_to_drain->queues[i], false);
        state_to_drain->queues[i].launch_fence.reset();
        state_to_drain->queues[i].staging_buffers.clear();
      }
      {
        std::lock_guard<std::mutex> pin_lock(state_to_drain->pinned_cache_mutex);
        for (auto& [ptr, entry] : state_to_drain->pinned_cache) {
          if (entry.host_ptr != nullptr) {
            hsa_amd_memory_unlock(entry.host_ptr);
          }
        }
        state_to_drain->pinned_cache.clear();
      }
      if (state_to_drain->pool) {
        state_to_drain->pool->shutdown();
      }
      state_to_drain->device.shutdown();
    } else {
      ++it;
    }
  }
  return g_deferred_states.empty();
}

AmdgpuRdna3KfdDirectExecutionRoute::AmdgpuRdna3KfdDirectExecutionRoute() : state_(std::make_unique<State>()) {
  drain_deferred_reclamation();
  if (state_->device.initialize() != backend::amdgpu_rdna3_kfd_direct::AmdgpuStatus::Success) {
    return;
  }
  state_->pool = std::make_unique<backend::amdgpu_rdna3_kfd_direct::KfdMemoryPool>();
  if (state_->pool->initialize(state_->device) != backend::amdgpu_rdna3_kfd_direct::AmdgpuStatus::Success) {
    return;
  }

  for (std::size_t i = 0; i < State::QUEUE_POOL_SIZE; ++i) {
    state_->queues[i].queue = std::make_unique<backend::amdgpu_rdna3_kfd_direct::KfdQueue>();
    if (state_->queues[i].queue->initialize(state_->device, *state_->pool) !=
        backend::amdgpu_rdna3_kfd_direct::AmdgpuStatus::Success) {
      return;
    }
    state_->queues[i].launch_fence =
        std::make_unique<backend::amdgpu_rdna3_kfd_direct::KfdFence>(*state_->pool);
    state_->queues[i].launch_fence->reset(0);
  }
  state_->initialized = true;
}

AmdgpuRdna3KfdDirectExecutionRoute::~AmdgpuRdna3KfdDirectExecutionRoute() {
  if (state_ != nullptr) {
    bool has_inflight_work = false;
    for (std::size_t i = 0; i < State::QUEUE_POOL_SIZE; ++i) {
      std::lock_guard<std::mutex> q_lock(state_->queues[i].mutex);
      if (state_->queues[i].timed_out_in_flight ||
          (state_->queues[i].launch_fence && state_->queues[i].launch_fence->read_value() != 0)) {
        if (state_->queues[i].launch_fence) {
          (void)state_->queues[i].launch_fence->wait_equal(0, std::chrono::milliseconds(20));
        }
        if (state_->queues[i].launch_fence && state_->queues[i].launch_fence->read_value() != 0) {
          has_inflight_work = true;
          break;
        }
      }
    }

    if (has_inflight_work) {
      std::fprintf(stderr,
          "AmdgpuRdna3KfdDirectExecutionRoute destructor: active GPU gate / non-zero fence detected; "
          "deferring destruction of route state to prevent premature reclamation\n");
      std::lock_guard<std::mutex> def_lock(g_deferred_mutex);
      g_deferred_states.push_back(std::move(state_));
      return;
    }

    // Quiescent teardown: shutdown queues and reclaim memory safely
    for (std::size_t i = 0; i < State::QUEUE_POOL_SIZE; ++i) {
      std::lock_guard<std::mutex> q_lock(state_->queues[i].mutex);
      if (state_->queues[i].queue) {
        state_->queues[i].queue->shutdown();
      }
      drain_pending_timeout_pins_locked(state_.get(), state_->queues[i], false);
      state_->queues[i].launch_fence.reset();
      state_->queues[i].staging_buffers.clear();
    }

    std::lock_guard<std::mutex> pin_lock(state_->pinned_cache_mutex);
    for (auto& [ptr, entry] : state_->pinned_cache) {
      if (entry.host_ptr != nullptr) {
        hsa_amd_memory_unlock(entry.host_ptr);
      }
    }
    state_->pinned_cache.clear();

    if (state_->pool) {
      state_->pool->shutdown();
    }
    state_->device.shutdown();
  }
}

bool AmdgpuRdna3KfdDirectExecutionRoute::ready() const noexcept {
  return state_ != nullptr && state_->initialized && state_->device.is_valid() &&
         state_->queues[0].queue != nullptr && state_->queues[0].queue->is_valid();
}

void AmdgpuRdna3KfdDirectExecutionRoute::set_test_pre_launch_hook(PreLaunchHook hook, void* user_data) noexcept {
  if (state_) {
    state_->pre_launch_hook = hook;
    state_->pre_launch_hook_user_data = user_data;
  }
}

void AmdgpuRdna3KfdDirectExecutionRoute::set_test_fence_timeout_override(
    std::optional<std::chrono::milliseconds> timeout) noexcept {
  if (state_) {
    state_->test_fence_timeout_override = timeout;
  }
}

void AmdgpuRdna3KfdDirectExecutionRoute::set_test_forced_queue_idx(
    std::optional<std::size_t> queue_idx) noexcept {
  if (state_) {
    state_->test_forced_queue_idx = queue_idx;
  }
}

void AmdgpuRdna3KfdDirectExecutionRoute::set_test_gate_fence(
    backend::amdgpu_rdna3_kfd_direct::KfdFence* fence) noexcept {
  if (state_) {
    state_->test_gate_fence = fence;
  }
}

backend::amdgpu_rdna3_kfd_direct::KfdMemoryPool& AmdgpuRdna3KfdDirectExecutionRoute::test_pool() noexcept {
  return *state_->pool;
}

std::size_t AmdgpuRdna3KfdDirectExecutionRoute::test_pinned_cache_size() const noexcept {
  if (!state_) return 0;
  std::lock_guard<std::mutex> lock(state_->pinned_cache_mutex);
  return state_->pinned_cache.size();
}

std::uint32_t AmdgpuRdna3KfdDirectExecutionRoute::test_pin_count(void* host_ptr) const noexcept {
  if (!state_) return 0;
  std::lock_guard<std::mutex> lock(state_->pinned_cache_mutex);
  auto it = state_->pinned_cache.find(host_ptr);
  return it != state_->pinned_cache.end() ? it->second.pin_count : 0U;
}

std::size_t AmdgpuRdna3KfdDirectExecutionRoute::test_pending_timeout_pins_count(std::size_t queue_idx) const noexcept {
  if (!state_ || queue_idx >= State::QUEUE_POOL_SIZE) return 0;
  std::lock_guard<std::mutex> lock(state_->queues[queue_idx].mutex);
  return state_->queues[queue_idx].pending_timeout_pins.size();
}

bool AmdgpuRdna3KfdDirectExecutionRoute::test_queue_timed_out_in_flight(std::size_t queue_idx) const noexcept {
  if (!state_ || queue_idx >= State::QUEUE_POOL_SIZE) return false;
  std::lock_guard<std::mutex> lock(state_->queues[queue_idx].mutex);
  return state_->queues[queue_idx].timed_out_in_flight;
}

backend::amdgpu_rdna3_kfd_direct::KfdFence*
AmdgpuRdna3KfdDirectExecutionRoute::test_queue_launch_fence(std::size_t queue_idx) noexcept {
  if (!state_ || queue_idx >= State::QUEUE_POOL_SIZE) return nullptr;
  std::lock_guard<std::mutex> lock(state_->queues[queue_idx].mutex);
  return state_->queues[queue_idx].launch_fence.get();
}

void* AmdgpuRdna3KfdDirectExecutionRoute::test_queue_staging_ptr(
    std::size_t queue_idx, std::size_t buffer_idx) noexcept {
  if (!state_ || queue_idx >= State::QUEUE_POOL_SIZE) return nullptr;
  auto& slot = state_->queues[queue_idx];
  std::lock_guard<std::mutex> lock(slot.mutex);
  if (buffer_idx >= slot.staging_buffers.size() || slot.staging_buffers[buffer_idx] == nullptr) {
    if (state_->pool != nullptr) {
      if (slot.staging_buffers.size() <= buffer_idx) {
        slot.staging_buffers.resize(buffer_idx + 1);
        slot.staging_local.resize(buffer_idx + 1, false);
      }
      slot.staging_buffers[buffer_idx] = state_->pool->allocate_shared_host(4096);
    }
  }
  return (buffer_idx < slot.staging_buffers.size() && slot.staging_buffers[buffer_idx] != nullptr)
      ? slot.staging_buffers[buffer_idx]->cpu_ptr()
      : nullptr;
}

std::unique_ptr<AmdgpuRdna3KfdDirectKernelModule>
AmdgpuRdna3KfdDirectExecutionRoute::prepare(const compiler::Kernel& kernel,
                                    std::uint32_t kernel_operation,
                                    std::string& diagnostic) {
  if (!ready()) {
    diagnostic = "amdgpu_rdna3_kfd_direct: route is not ready";
    return nullptr;
  }

  AmdgpuRdna3KfdDirectKernelModule::State::OperationKind kind =
      AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::Unknown;
  const char* symbol = nullptr;
  const char* symbol_128 = nullptr;

  if (kernel.name.find("bias_silu") != std::string::npos ||
      (kernel.name.find("silu") != std::string::npos && kernel.name.find("bias") != std::string::npos)) {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasSilu;
    symbol = "gemm_wmma_bias_silu.kd";
    symbol_128 = "gemm_wmma_128_bias_silu.kd";
  } else if (kernel.name.find("bias_relu") != std::string::npos ||
             (kernel.name.find("relu") != std::string::npos && kernel.name.find("bias") != std::string::npos)) {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasRelu;
    symbol = "gemm_wmma_bias_relu.kd";
    symbol_128 = "gemm_wmma_128_bias_relu.kd";
  } else if (kernel.name.find("bias_gelu") != std::string::npos ||
             (kernel.name.find("gelu") != std::string::npos && kernel.name.find("bias") != std::string::npos)) {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasGelu;
    symbol = "gemm_wmma_bias_gelu.kd";
    symbol_128 = "gemm_wmma_128_bias_gelu.kd";
  } else if (kernel.name.find("bias") != std::string::npos ||
             kernel.name == "linear-bias-f16" || kernel.name == "linear-bias-bf16") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBias;
    symbol = "gemm_wmma_bias.kd";
    symbol_128 = "gemm_wmma_128_bias.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_BF16_V1 ||
             kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1 ||
             kernel.name.find("gemm_wmma") != std::string::npos) {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmma;
    symbol = "gemm_wmma.kd";
    symbol_128 = "gemm_wmma_128.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F32_V1 ||
             kernel.name == "rmsnorm_f32") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::RmsNormF32;
    symbol = "rmsnorm_f32.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_F16_V1 ||
             kernel.name == "rmsnorm_f16") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::RmsNormF16;
    symbol = "rmsnorm_f16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_RMSNORM_BF16_V1 ||
             kernel.name == "rmsnorm_bf16") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::RmsNormBf16;
    symbol = "rmsnorm_bf16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F32_V1 ||
             kernel.name == "rope_f32" || kernel.name == "rope") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::RopeF32;
    symbol = "rope_f32.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_F16_V1 ||
             kernel.name == "rope_f16") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::RopeF16;
    symbol = "rope_f16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ROPE_BF16_V1 ||
             kernel.name == "rope_bf16") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::RopeBf16;
    symbol = "rope_bf16.kd";
  } else if (kernel.name.find("gemv_w4a16") != std::string::npos ||
             kernel.name.find("gemv_int4") != std::string::npos) {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemvW4A16SplitK;
    symbol = "gemv_w4a16_split_k.kd";
  } else if (kernel.name.find("gemv_w8a16") != std::string::npos ||
             kernel.name.find("gemv_int8") != std::string::npos) {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemvW8A16SplitK;
    symbol = "gemv_w8a16_split_k.kd";
  } else if (kernel.name.find("gemm_wmma_w4a16") != std::string::npos ||
             kernel.name.find("gemm_w4a16") != std::string::npos) {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaW4A16;
    symbol = "gemm_wmma_w4a16.kd";
  } else if (kernel.name.find("gemm_wmma_w8a16") != std::string::npos ||
             kernel.name.find("gemm_w8a16") != std::string::npos) {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaW8A16;
    symbol = "gemm_wmma_w8a16.kd";
  } else if (kernel.name.find("gemv_split_k") != std::string::npos) {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemvSplitK;
    symbol = "gemv_split_k.kd";
  } else if (kernel.name.find("gemm_wmma_128_split_k") != std::string::npos ||
             kernel.name.find("gemm_split_k") != std::string::npos) {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaSplitK;
    symbol = "gemm_wmma_128_split_k.kd";
  } else if (kernel.name.find("split_k_reduce") != std::string::npos) {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::SplitKReduce;
    symbol = "split_k_reduce.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_I32_V1 ||
             kernel.name == "elementwise_add_i32" ||
             kernel.name.find("positive_add_copy") != std::string::npos) {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::ElementwiseAddI32;
    symbol = "elementwise_add_i32.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F32_V1 ||
             kernel.name == "elementwise_add_f32") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::ElementwiseAddF32;
    symbol = "elementwise_add_f32.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_F16_V1 ||
             kernel.name == "elementwise_add_f16") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::ElementwiseAddF16;
    symbol = "elementwise_add_f16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_ADD_BF16_V1 ||
             kernel.name == "elementwise_add_bf16") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::ElementwiseAddBf16;
    symbol = "elementwise_add_bf16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_F32_V1 ||
             kernel.name == "elementwise_mul_f32") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::ElementwiseMulF32;
    symbol = "elementwise_mul_f32.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_F16_V1 ||
             kernel.name == "elementwise_mul_f16") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::ElementwiseMulF16;
    symbol = "elementwise_mul_f16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_ELEMENTWISE_MUL_BF16_V1 ||
             kernel.name == "elementwise_mul_bf16") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::ElementwiseMulBf16;
    symbol = "elementwise_mul_bf16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_SDPA_F16_V1 ||
             kernel.name.find("flash_attention") != std::string::npos ||
             kernel.name.find("sdpa") != std::string::npos) {
    if (kernel.name.find("128") != std::string::npos) {
      kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::FlashAttention2F16Hd128;
      symbol = "flash_attention_2_f16_hd128.kd";
    } else {
      kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::FlashAttention2F16;
      symbol = "flash_attention_2_f16.kd";
    }
  } else if (kernel.name.find("paged_attention") != std::string::npos) {
    if (kernel.name.find("128") != std::string::npos) {
      kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::PagedAttentionGqaF16Hd128;
      symbol = "paged_attention_gqa_f16_hd128.kd";
    } else {
      kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::PagedAttentionGqaF16;
      symbol = "paged_attention_gqa_f16.kd";
    }
  } else if (kernel.name.find("swiglu") != std::string::npos) {
    if (kernel.name.find("bf16") != std::string::npos) {
      kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::SwiGLUGemvBf16;
      symbol = "swiglu_gemv_bf16.kd";
    } else if (kernel.name.find("ffn") != std::string::npos ||
               kernel.name.find("macro") != std::string::npos) {
      kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::SwiGLUFfnMacroF16;
      symbol = "swiglu_ffn_macro_f16.kd";
    } else {
      kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::SwiGLUGemvF16;
      symbol = "swiglu_gemv_f16.kd";
    }
  } else if (kernel.name.find("gemv_rope") != std::string::npos) {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemvRopeF16;
    symbol = "gemv_rope_f16.kd";
  } else if (kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_FILL_I32_V1 ||
             kernel.name == "fill_u32") {
    kind = AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::FillU32;
    symbol = "fill_u32.kd";
  } else {
    diagnostic = "amdgpu_rdna3_kfd_direct: unsupported kernel operation " + std::to_string(kernel_operation);
    return nullptr;
  }

  auto module = std::make_unique<AmdgpuRdna3KfdDirectKernelModule>();
  module->state()->kernel = std::make_unique<backend::amdgpu_rdna3_kfd_direct::KfdKernel>();
  const auto status = module->state()->kernel->load_from_memory(
      state_->device,
      g_amdgpu_rdna3_kfd_direct_kernels_hsaco,
      g_amdgpu_rdna3_kfd_direct_kernels_hsaco_size,
      symbol);
  if (status != backend::amdgpu_rdna3_kfd_direct::AmdgpuStatus::Success) {
    diagnostic = std::string("amdgpu_rdna3_kfd_direct: failed to load kernel ") + symbol;
    return nullptr;
  }

  if (symbol_128 != nullptr) {
    module->state()->kernel_128 = std::make_unique<backend::amdgpu_rdna3_kfd_direct::KfdKernel>();
    const auto status_128 = module->state()->kernel_128->load_from_memory(
        state_->device,
        g_amdgpu_rdna3_kfd_direct_kernels_hsaco,
        g_amdgpu_rdna3_kfd_direct_kernels_hsaco_size,
        symbol_128);
    if (status_128 != backend::amdgpu_rdna3_kfd_direct::AmdgpuStatus::Success) {
      module->state()->kernel_128.reset();
    }
  }

  if (kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmma ||
      kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBias ||
      kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasRelu ||
      kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasSilu ||
      kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasGelu) {
    module->state()->kernel_gemv = std::make_unique<backend::amdgpu_rdna3_kfd_direct::KfdKernel>();
    const auto status_gemv = module->state()->kernel_gemv->load_from_memory(
        state_->device,
        g_amdgpu_rdna3_kfd_direct_kernels_hsaco,
        g_amdgpu_rdna3_kfd_direct_kernels_hsaco_size,
        "gemv_split_k.kd");
    if (status_gemv != backend::amdgpu_rdna3_kfd_direct::AmdgpuStatus::Success) {
      module->state()->kernel_gemv.reset();
    }
  }

  module->state()->entry_point = symbol;
  module->state()->kernel_operation = kernel_operation;
  module->state()->kind = kind;
  return module;
}

bool AmdgpuRdna3KfdDirectExecutionRoute::launch(AmdgpuRdna3KfdDirectKernelModule& module,
                                        std::span<const AmdgpuRdna3KfdDirectLaunchBuffer> buffers,
                                        std::uint32_t element_count,
                                        std::uint32_t grid_x, std::uint32_t grid_y, std::uint32_t grid_z,
                                        std::uint32_t block_x, std::uint32_t block_y, std::uint32_t block_z,
                                        std::string& diagnostic) {
  static_cast<void>(grid_z);
  static_cast<void>(block_x);
  static_cast<void>(block_y);
  static_cast<void>(block_z);
  if (!ready() || !module.dispatchable()) {
    diagnostic = "amdgpu_rdna3_kfd_direct: launch attempted with invalid route or module";
    return false;
  }

  // 1. Check GEMM operations for dimensions and micro-matrix fastpath
  const auto kind = module.state()->kind;
  const bool is_gemm = (kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmma ||
                         kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBias ||
                         kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasRelu ||
                         kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasSilu ||
                         kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasGelu);
  const bool is_fused_gemm = is_gemm && (kind != AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmma);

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

    if (!state_->device.is_valid() && (gemm_M < 128 || gemm_N < 128 || gemm_K < 32)) {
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
            if (kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasRelu) {
              sum = std::max(0.0f, sum);
            } else if (kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasSilu) {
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
            if (kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasRelu) {
              sum = std::max(0.0f, sum);
            } else if (kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasSilu) {
              sum = sum / (1.0f + std::exp(-sum));
            }
            c_ptr[i + j * ldc] = sum;
          }
        }
      }
      return true;
    }
  }

  // Phase 1: Resolve and register/pin input buffers without holding any queue locks.
  // This establishes a strict lock hierarchy: pinned_cache_mutex (Level 1) is never
  // acquired while holding any queue mutex (Level 2), completely eliminating AB-BA deadlocks.
  PinScopeGuard pin_guard{state_.get(), {}};
  std::vector<std::uint64_t> pinned_gpu_vas(buffers.size(), 0U);
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    if (buffers[i].gpu_va != 0U) {
      pinned_gpu_vas[i] = buffers[i].gpu_va;
      continue;
    }

    if (!(i == 0 && is_gemm && gemm_is_f16) && buffers[i].bytes != nullptr && buffers[i].size_bytes > 0) {
      // Step A: Check pinned memory cache (zero-syscall hot path for reused host pointers)
      {
        std::lock_guard<std::mutex> pin_lock(state_->pinned_cache_mutex);
        auto it = state_->pinned_cache.find(buffers[i].bytes);
        if (it != state_->pinned_cache.end()) {
          if (it->second.size_bytes >= buffers[i].size_bytes) {
            it->second.pin_count++;
            pin_guard.pinned_ptrs.push_back(buffers[i].bytes);
            pinned_gpu_vas[i] = it->second.gpu_va;
            continue;
          } else {
            // Buffer expanded: unpin previous registration only if not in use
            if (it->second.pin_count == 0) {
              hsa_amd_memory_unlock(it->second.host_ptr);
              state_->pinned_cache.erase(it);
            }
          }
        }
      }

      // Step B: Check if pointer is already registered in HSA runtime
      hsa_amd_pointer_info_t ptr_info{};
      ptr_info.size = sizeof(ptr_info);
      if (hsa_amd_pointer_info(buffers[i].bytes, &ptr_info, nullptr, nullptr, nullptr) == HSA_STATUS_SUCCESS &&
          ptr_info.type != HSA_EXT_POINTER_TYPE_UNKNOWN && ptr_info.agentBaseAddress != nullptr) {
        pinned_gpu_vas[i] = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr_info.agentBaseAddress));
        continue;
      }

      // Step C: Pin host memory into GPUVM page tables and persist in cache
      hsa_agent_t agent{state_->device.agent_handle()};
      void* locked_gpu_ptr = nullptr;
      if (hsa_amd_memory_lock(buffers[i].bytes, buffers[i].size_bytes, &agent, 1, &locked_gpu_ptr) == HSA_STATUS_SUCCESS &&
          locked_gpu_ptr != nullptr) {
        const auto gpu_va = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(locked_gpu_ptr));
        pinned_gpu_vas[i] = gpu_va;

        std::lock_guard<std::mutex> pin_lock(state_->pinned_cache_mutex);
        if (state_->pinned_cache.size() >= State::MAX_PINNED_CACHE_ENTRIES) {
          // Evict only an entry that has pin_count == 0 (not in use by any in-flight launch)
          auto evict_it = state_->pinned_cache.end();
          for (auto it = state_->pinned_cache.begin(); it != state_->pinned_cache.end(); ++it) {
            if (it->second.pin_count == 0) {
              evict_it = it;
              break;
            }
          }
          if (evict_it != state_->pinned_cache.end()) {
            hsa_amd_memory_unlock(evict_it->second.host_ptr);
            state_->pinned_cache.erase(evict_it);
          }
        }
        state_->pinned_cache[buffers[i].bytes] = PinnedBufferEntry{
            buffers[i].bytes, buffers[i].size_bytes, gpu_va, 1};
        pin_guard.pinned_ptrs.push_back(buffers[i].bytes);
      }
    }
  }

  // Pre-launch test hook between Phase 1 and Phase 2
  if (state_->pre_launch_hook != nullptr) {
    state_->pre_launch_hook(state_->pre_launch_hook_user_data);
  }

  // Phase 2: Acquire an available hardware queue slot (Level 2 lock).
  // Notice: pinned_cache_mutex is NOT held here, ensuring strict lock hierarchy.
  std::size_t chosen_idx = 0;
  std::unique_lock<std::mutex> slot_lock;
  if (state_->test_forced_queue_idx.has_value()) {
    chosen_idx = *state_->test_forced_queue_idx % State::QUEUE_POOL_SIZE;
    slot_lock = std::unique_lock<std::mutex>(state_->queues[chosen_idx].mutex);
  } else {
    for (std::size_t attempt = 0; attempt < State::QUEUE_POOL_SIZE; ++attempt) {
      const std::size_t idx =
          (state_->round_robin_counter.fetch_add(1, std::memory_order_relaxed)) % State::QUEUE_POOL_SIZE;
      if (state_->queues[idx].mutex.try_lock()) {
        if (state_->queues[idx].timed_out_in_flight &&
            state_->queues[idx].launch_fence &&
            state_->queues[idx].launch_fence->read_value() != 0) {
          state_->queues[idx].mutex.unlock();
          continue;
        }
        slot_lock = std::unique_lock<std::mutex>(state_->queues[idx].mutex, std::adopt_lock);
        chosen_idx = idx;
        break;
      }
    }
    if (!slot_lock.owns_lock()) {
      chosen_idx =
          (state_->round_robin_counter.fetch_add(1, std::memory_order_relaxed)) % State::QUEUE_POOL_SIZE;
      slot_lock = std::unique_lock<std::mutex>(state_->queues[chosen_idx].mutex);
    }
  }
  auto& slot = state_->queues[chosen_idx];
  if (slot.timed_out_in_flight) {
    if (slot.launch_fence && slot.launch_fence->read_value() != 0) {
      // Prior task timed out and is still in flight on GPU!
      // Pause/wait for prior task to settle before reusing the slot.
      const auto in_flight_timeout = state_->test_fence_timeout_override.value_or(std::chrono::milliseconds(500));
      const bool drained = slot.launch_fence->wait_equal(0, in_flight_timeout);
      if (!drained || slot.launch_fence->read_value() != 0) {
        diagnostic = "amdgpu_rdna3_kfd_direct: queue slot busy with in-flight timed-out task";
        return false;
      }
    }
    drain_pending_timeout_pins_locked(state_.get(), slot, false);
    slot.timed_out_in_flight = false;
    slot.launch_fence = std::make_unique<backend::amdgpu_rdna3_kfd_direct::KfdFence>(*state_->pool);
  } else {
    drain_pending_timeout_pins_locked(state_.get(), slot, false);
  }

  std::vector<std::uint64_t> effective_gpu_vas = pinned_gpu_vas;

  if (slot.staging_buffers.size() < buffers.size()) {
    slot.staging_buffers.resize(buffers.size());
  }
  if (slot.staging_local.size() < buffers.size()) {
    slot.staging_local.resize(buffers.size(), false);
  }

  // L2 operand-placement law (measured on gfx1103: the L2 caches only the
  // coarse carveout): reuse-bearing GEMM/SwiGLU operands gain +12-28 percent
  // when they execute from the carveout instead of pinned GTT, while
  // stream-once buffers (KV cache, GEMV weights, outputs) gain nothing and
  // stay on the host pool. Input operands here are copied fresh every
  // launch, so client-side mutation between launches stays correct.
  const auto launch_kind = module.state()->kind;
  const bool reuse_operand_ops =
      (launch_kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmma ||
       launch_kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBias ||
       launch_kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasRelu ||
       launch_kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasSilu ||
       launch_kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaBiasGelu ||
       launch_kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::SwiGLUFfnMacroF16);
  static const bool operand_placement_enabled = [] {
    const char* e = std::getenv("MF_AMD_OPERAND_PLACEMENT");
    return e == nullptr || std::string_view(e) != "host";
  }();
  constexpr std::size_t kOperandCarveoutCap = 256ULL << 20;

  for (std::size_t i = 0; i < buffers.size(); ++i) {
    if (slot.staging_local.size() < buffers.size()) {
      slot.staging_local.resize(buffers.size(), false);
    }
    slot.staging_local[i] = false;

    // L2 placement path: reuse-bearing input operands execute from the
    // carveout. Fresh copy per launch keeps client mutations correct; on
    // any carveout failure fall through to the standard pin path.
    if (operand_placement_enabled && reuse_operand_ops && i >= 1 &&
        buffers[i].bytes != nullptr && buffers[i].size_bytes > 0 &&
        buffers[i].size_bytes <= kOperandCarveoutCap) {
      auto& staged = slot.staging_buffers[i];
      if (staged == nullptr || !slot.staging_local[i] || staged->size() < buffers[i].size_bytes) {
        staged = state_->pool->allocate_gpu_local(buffers[i].size_bytes);
        slot.staging_local[i] = staged != nullptr;
      }
      if (staged != nullptr && staged->is_valid() && staged->cpu_ptr() != nullptr) {
        std::memcpy(staged->cpu_ptr(), buffers[i].bytes, buffers[i].size_bytes);
        effective_gpu_vas[i] = staged->gpu_va();
        continue;
      }
      staged = nullptr;
      slot.staging_local[i] = false;
    }

    if (effective_gpu_vas[i] != 0U) {
      continue;
    }

    // Fallback: staging buffer
    std::size_t req_bytes = buffers[i].size_bytes > 0 ? buffers[i].size_bytes : 64U;
    if (i == 0 && is_gemm) {
      req_bytes = std::max(req_bytes, static_cast<std::size_t>(gemm_M) * static_cast<std::size_t>(gemm_N) * sizeof(float));
    }
    if (slot.staging_buffers[i] == nullptr || slot.staging_local[i] ||
        slot.staging_buffers[i]->size() < req_bytes) {
      slot.staging_buffers[i] = state_->pool->allocate_shared_host(req_bytes);
      slot.staging_local[i] = false;
      if (slot.staging_buffers[i] == nullptr || !slot.staging_buffers[i]->is_valid()) {
        diagnostic = "amdgpu_rdna3_kfd_direct launch: device memory allocation failed";
        return false;
      }
    }
    if (buffers[i].bytes != nullptr && buffers[i].size_bytes > 0) {
      if (is_gemm && (i == 1 || i == 2) && module.state()->kernel_operation == MF_CLIENT_KERNEL_REQUEST_OPERATION_MATMUL_F32_V1) {
        const std::size_t count = buffers[i].size_bytes / sizeof(float);
        const float* src = reinterpret_cast<const float*>(buffers[i].bytes);
        uint16_t* dst = reinterpret_cast<uint16_t*>(slot.staging_buffers[i]->cpu_ptr());
        for (std::size_t idx = 0; idx < count; ++idx) {
          dst[idx] = float_to_f16(src[idx]);
        }
      } else {
        std::memcpy(slot.staging_buffers[i]->cpu_ptr(), buffers[i].bytes, buffers[i].size_bytes);
      }
    }
    effective_gpu_vas[i] = slot.staging_buffers[i]->gpu_va();
  }

  if (!slot.launch_fence) {
    slot.launch_fence = std::make_unique<backend::amdgpu_rdna3_kfd_direct::KfdFence>(*state_->pool);
  }
  slot.launch_fence->reset(1);

  if (state_->test_gate_fence != nullptr) {
    const backend::amdgpu_rdna3_kfd_direct::KfdFence* deps[1] = {state_->test_gate_fence};
    static_cast<void>(slot.queue->submit_barrier(
        nullptr, deps, 1, backend::amdgpu_rdna3_kfd_direct::AqlCoherenceScope::System, true));
  }

  backend::amdgpu_rdna3_kfd_direct::KernargAllocation kernarg_alloc{};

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
      kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
      if (!kernarg_alloc.is_valid()) {
        diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
        return false;
      }
      std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

      auto* kargs = static_cast<GemvArgs*>(kernarg_alloc.cpu_ptr);
      kargs->c_partial = effective_gpu_vas[0];
      kargs->a = effective_gpu_vas[1];
      kargs->b = effective_gpu_vas[2];
      kargs->n = gemm_N;
      kargs->k = gemm_K;
      kargs->split_k = 1U;

      const auto dispatch_id = slot.queue->submit_kernel(
          *module.state()->kernel_gemv,
          kernarg_alloc.gpu_va,
          ((gemm_N + 255U) / 256U) * 256U, 1U, 1U,
          256U, 1U, 1U,
          slot.launch_fence.get());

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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    if (is_fused_gemm) {
      auto* kargs = static_cast<FusedGemmArgs*>(kernarg_alloc.cpu_ptr);
      kargs->c = effective_gpu_vas[0];
      kargs->a = effective_gpu_vas[2];
      kargs->b = effective_gpu_vas[1];
      kargs->bias = effective_gpu_vas[3];
      kargs->m = gemm_N;
      kargs->n = gemm_M;
      kargs->k = gemm_K;
    } else {
      auto* kargs = static_cast<GemmArgs*>(kernarg_alloc.cpu_ptr);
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

    const auto dispatch_id = slot.queue->submit_kernel(
        exec_kernel,
        kernarg_alloc.gpu_va,
        gx * block_threads, gy, 1U,
        block_threads, 1U, 1U,
        slot.launch_fence.get());

    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMM queue submission failed";
      return false;
    }
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::RmsNormF32 ||
             module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::RmsNormF16 ||
             module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::RmsNormBf16) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    std::uint32_t rows = grid_y > 0 ? grid_y : 1U;
    std::uint32_t hidden = grid_x > 0 ? grid_x : 4096U;
    if (element_count > 0 && rows == 1U) {
      hidden = element_count;
    }

    auto* kargs = static_cast<RmsNormArgs*>(kernarg_alloc.cpu_ptr);
    kargs->y = effective_gpu_vas[0];
    kargs->x = effective_gpu_vas[1];
    kargs->gamma = buffers.size() >= 3 ? effective_gpu_vas[2] : 0U;
    kargs->rows = rows;
    kargs->hidden = hidden;
    kargs->eps = 1e-5f;

    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        rows * 256U, 1U, 1U,
        256U, 1U, 1U,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: RMSNorm queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemvSplitK) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    std::uint32_t N = grid_x > 0 ? grid_x : 4096U;
    std::uint32_t K = grid_y > 0 ? grid_y : 4096U;
    std::uint32_t split_k = grid_z > 0 ? grid_z : 16U;

    auto* kargs = static_cast<GemvArgs*>(kernarg_alloc.cpu_ptr);
    kargs->c_partial = effective_gpu_vas[0];
    kargs->a = effective_gpu_vas[1];
    kargs->b = effective_gpu_vas[2];
    kargs->n = N;
    kargs->k = K;
    kargs->split_k = split_k;

    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        N, split_k, 1U,
        256U, 1U, 1U,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMV Split-K queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemvW4A16SplitK) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    std::uint32_t N = grid_x > 0 ? grid_x : 4096U;
    std::uint32_t K = grid_y > 0 ? grid_y : 4096U;
    std::uint32_t split_k = grid_z > 0 ? grid_z : 16U;
    std::uint32_t group_size = element_count > 0 ? element_count : 128U;

    auto* kargs = static_cast<GemvW4A16Args*>(kernarg_alloc.cpu_ptr);
    kargs->c_partial = effective_gpu_vas[0];
    kargs->a = effective_gpu_vas[1];
    kargs->b_packed = effective_gpu_vas[2];
    kargs->scales = effective_gpu_vas[3];
    kargs->zeros = buffers.size() >= 5 ? effective_gpu_vas[4] : 0U;
    kargs->n = N;
    kargs->k = K;
    kargs->split_k = split_k;
    kargs->group_size = group_size;

    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        N, split_k, 1U,
        256U, 1U, 1U,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMV W4A16 Split-K queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemvW8A16SplitK) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    std::uint32_t N = grid_x > 0 ? grid_x : 4096U;
    std::uint32_t K = grid_y > 0 ? grid_y : 4096U;
    std::uint32_t split_k = grid_z > 0 ? grid_z : 16U;
    std::uint32_t group_size = element_count > 0 ? element_count : 128U;

    auto* kargs = static_cast<GemvW8A16Args*>(kernarg_alloc.cpu_ptr);
    kargs->c_partial = effective_gpu_vas[0];
    kargs->a = effective_gpu_vas[1];
    kargs->b_packed = effective_gpu_vas[2];
    kargs->scales = effective_gpu_vas[3];
    kargs->n = N;
    kargs->k = K;
    kargs->split_k = split_k;
    kargs->group_size = group_size;

    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        N, split_k, 1U,
        256U, 1U, 1U,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMV W8A16 Split-K queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaW4A16 ||
             module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaW8A16) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    std::uint32_t M = grid_y > 0 ? grid_y : 128U;
    std::uint32_t N = grid_x > 0 ? grid_x : 128U;
    std::uint32_t K = grid_z > 0 ? grid_z : 128U;
    std::uint32_t group_size = element_count > 0 ? element_count : 0U;

    auto* kargs = static_cast<GemmWmmaQuantArgs*>(kernarg_alloc.cpu_ptr);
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

    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        gx, gy, 1U,
        256U, 1U, 1U,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: WMMA Quantized GEMM queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemmWmmaSplitK) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    std::uint32_t M = grid_y > 0 ? grid_y : 128U;
    std::uint32_t N = grid_x > 0 ? grid_x : 4096U;
    std::uint32_t K = element_count > 0 ? element_count : 4096U;
    std::uint32_t split_k = grid_z > 0 ? grid_z : 4U;

    auto* kargs = static_cast<GemmSplitArgs*>(kernarg_alloc.cpu_ptr);
    kargs->c_partial = effective_gpu_vas[0];
    kargs->a = effective_gpu_vas[1];
    kargs->b = effective_gpu_vas[2];
    kargs->m = M;
    kargs->n = N;
    kargs->k = K;
    kargs->split_k = split_k;

    const std::uint32_t gx = ((N + 127U) / 128U) * 256U;
    const std::uint32_t gy = (M + 127U) / 128U;

    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        gx, gy, split_k,
        256U, 1U, 1U,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: GEMM Split-K queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::SplitKReduce) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    std::uint32_t total_elements = grid_x > 0 ? grid_x : 4096U;
    std::uint32_t N = grid_y > 0 ? grid_y : total_elements;
    std::uint32_t split_k = grid_z > 0 ? grid_z : 16U;
    std::uint32_t epilogue_mode = element_count;

    auto* kargs = static_cast<ReduceArgs*>(kernarg_alloc.cpu_ptr);
    kargs->c = effective_gpu_vas[0];
    kargs->c_partial = effective_gpu_vas[1];
    kargs->bias = buffers.size() >= 3 ? effective_gpu_vas[2] : 0U;
    kargs->total_elements = total_elements;
    kargs->n = N;
    kargs->split_k = split_k;
    kargs->epilogue_mode = epilogue_mode;

    const std::uint32_t num_threads = (total_elements + 3U) / 4U;
    const std::uint32_t gx = ((num_threads + 255U) / 256U) * 256U;

    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        gx, 1U, 1U,
        256U, 1U, 1U,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: Split-K Reduce queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::FlashAttention2F16 ||
             module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::FlashAttention2F16Hd128) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    const std::uint32_t seq_len_q = grid_x > 0 ? grid_x : 128U;
    const std::uint32_t num_heads = grid_y > 0 ? grid_y : 4U;
    const std::uint32_t seq_len_kv = grid_z > 0 ? grid_z : seq_len_q;
    const std::uint32_t is_causal = element_count;
    const float scale = 0.125f;

    auto* kargs = static_cast<FlashAttentionArgs*>(kernarg_alloc.cpu_ptr);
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

    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        gx, gy, 1U,
        32U, 1U, 1U,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: FlashAttention-2 queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::PagedAttentionGqaF16 ||
             module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::PagedAttentionGqaF16Hd128) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    const std::uint32_t num_q_heads = grid_x > 0 ? grid_x : 32U;
    const std::uint32_t num_kv_heads = grid_y > 0 ? grid_y : 8U;
    const std::uint32_t batch_size = grid_z > 0 ? grid_z : 1U;
    const std::uint32_t gqa_ratio = (num_kv_heads > 0) ? (num_q_heads / num_kv_heads) : 1U;
    const std::uint32_t block_size = (element_count >> 16) > 0 ? (element_count >> 16) : 16U;
    const std::uint32_t max_blocks = (element_count & 0xFFFFU) > 0 ? (element_count & 0xFFFFU) : 64U;
    const bool is_hd128 = (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::PagedAttentionGqaF16Hd128);
    const float scale = is_hd128 ? 0.0883883476f : 0.125f;

    auto* kargs = static_cast<PagedAttentionArgs*>(kernarg_alloc.cpu_ptr);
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

    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        gx, gy, gz,
        lx, ly, lz,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: PagedAttention queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::RopeF32 ||
             module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::RopeF16 ||
             module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::RopeBf16) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    std::uint32_t seq_len = grid_x > 0 ? grid_x : 1U;
    std::uint32_t head_dim = grid_y > 0 ? grid_y : (element_count > 0 ? element_count : 64U);

    auto* kargs = static_cast<RopeArgs*>(kernarg_alloc.cpu_ptr);
    kargs->destination = effective_gpu_vas[0];
    kargs->source = effective_gpu_vas[1];
    kargs->cos_table = effective_gpu_vas[2];
    kargs->sin_table = effective_gpu_vas[3];
    kargs->seq_len = seq_len;
    kargs->head_dim = head_dim;

    const std::uint32_t gx = ((seq_len + 255U) / 256U) * 256U;
    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        gx, 1U, 1U,
        256U, 1U, 1U,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: RoPE queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::SwiGLUGemvF16 ||
             module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::SwiGLUGemvBf16) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    const std::uint32_t N = grid_x > 0 ? grid_x : 11008U;
    const std::uint32_t K = grid_y > 0 ? grid_y : 4096U;

    auto* kargs = static_cast<SwiGLUGemvArgs*>(kernarg_alloc.cpu_ptr);
    kargs->out = effective_gpu_vas[0];
    kargs->a = effective_gpu_vas[1];
    kargs->w_gate = effective_gpu_vas[2];
    kargs->w_up = effective_gpu_vas[3];
    kargs->n = N;
    kargs->k = K;

    const std::uint32_t gx = ((N + 255U) / 256U) * 256U;
    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        gx, 1U, 1U,
        256U, 1U, 1U,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: SwiGLU GEMV queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::SwiGLUFfnMacroF16) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    const std::uint32_t N = grid_x > 0 ? grid_x : 2048U;
    const std::uint32_t K = grid_y > 0 ? grid_y : 4096U;

    auto* kargs = static_cast<SwiGLUFfnMacroArgs*>(kernarg_alloc.cpu_ptr);
    kargs->y = effective_gpu_vas[0];
    kargs->x = effective_gpu_vas[1];
    kargs->w_gate = effective_gpu_vas[2];
    kargs->w_up = effective_gpu_vas[3];
    kargs->w_down = effective_gpu_vas[4];
    kargs->n = N;
    kargs->k = K;

    const std::uint32_t gx = ((K + 255U) / 256U) * 256U;
    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        gx, 1U, 1U,
        256U, 1U, 1U,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: SwiGLU FFN Macro queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::GemvRopeF16) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);

    const std::uint32_t N = grid_x > 0 ? grid_x : 4096U;
    const std::uint32_t K = grid_y > 0 ? grid_y : 4096U;
    const std::uint32_t head_dim = (element_count >> 16) > 0 ? (element_count >> 16) : 64U;
    const std::uint32_t pos = element_count & 0xFFFFU;

    auto* kargs = static_cast<GemvRopeArgs*>(kernarg_alloc.cpu_ptr);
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
    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        gx, 1U, 1U,
        256U, 1U, 1U,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: Fused GEMV+RoPE queue submission failed";
      return false;
    }
  } else if (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::FillU32) {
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);
    const auto count = static_cast<std::uint32_t>(buffers[0].size_bytes / sizeof(std::uint32_t));
    auto* kargs = static_cast<FillArgs*>(kernarg_alloc.cpu_ptr);
    kargs->out = effective_gpu_vas[0];
    kargs->val = (buffers.size() > 2 && buffers[2].bytes != nullptr)
                     ? *reinterpret_cast<const std::uint32_t*>(buffers[2].bytes)
                     : element_count;
    kargs->n = count;

    // 128-bit vectorization: 4 x uint per workitem (1024 elements per workgroup)
    const std::uint32_t num_wgs = (count + 1023U) / 1024U;
    const std::uint32_t gx = (num_wgs > 0 ? num_wgs : 1U) * 256U;
    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        gx, 1U, 1U,
        256U, 1U, 1U,
        slot.launch_fence.get());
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
    kernarg_alloc = state_->pool->allocate_kernarg_raw(kernarg_size);
    if (!kernarg_alloc.is_valid()) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: kernarg allocation failed";
      return false;
    }
    std::memset(kernarg_alloc.cpu_ptr, 0, kernarg_size);
    const bool is_half = (module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::ElementwiseAddF16 ||
                          module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::ElementwiseAddBf16 ||
                          module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::ElementwiseMulF16 ||
                          module.state()->kind == AmdgpuRdna3KfdDirectKernelModule::State::OperationKind::ElementwiseMulBf16);
    const auto elem_size = is_half ? sizeof(std::uint16_t) : sizeof(float);
    const auto count = element_count > 0 ? element_count : static_cast<std::uint32_t>(buffers[0].size_bytes / elem_size);
    auto* kargs = static_cast<ElemArgs*>(kernarg_alloc.cpu_ptr);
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
    const auto dispatch_id = slot.queue->submit_kernel(
        *module.state()->kernel,
        kernarg_alloc.gpu_va,
        gx, 1U, 1U,
        256U, 1U, 1U,
        slot.launch_fence.get());
    if (dispatch_id == 0) {
      diagnostic = "amdgpu_rdna3_kfd_direct launch: elementwise queue submission failed";
      return false;
    }
  }

  // Hot-path hardware completion wait via lock-free signal polling
  const auto wait_timeout = state_->test_fence_timeout_override.value_or(std::chrono::seconds(5));
  const bool wait_ok = slot.launch_fence->wait_equal(0, wait_timeout);
  if (!wait_ok) {
    if (!pin_guard.pinned_ptrs.empty()) {
      slot.pending_timeout_pins.push_back(std::move(pin_guard.pinned_ptrs));
    }
    pin_guard.dismiss();
    slot.timed_out_in_flight = true;
    diagnostic = "amdgpu_rdna3_kfd_direct launch: fence wait timed out";
    return false;
  }

  // Zero-copy copy-back: ONLY copy if fallback staging buffer was used
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    if (buffers[i].writable && buffers[i].bytes != nullptr && buffers[i].size_bytes > 0) {
      if (slot.staging_buffers[i] != nullptr && effective_gpu_vas[i] == slot.staging_buffers[i]->gpu_va()) {
        if (i == 0 && is_gemm && gemm_is_f16) {
          const float* src_f32 = reinterpret_cast<const float*>(slot.staging_buffers[0]->cpu_ptr());
          uint16_t* dst_f16 = reinterpret_cast<uint16_t*>(buffers[0].bytes);
          const std::size_t count = static_cast<std::size_t>(gemm_M) * static_cast<std::size_t>(gemm_N);
          for (std::size_t idx = 0; idx < count; ++idx) {
            dst_f16[idx] = float_to_f16(src_f32[idx]);
          }
        } else {
          std::memcpy(buffers[i].bytes, slot.staging_buffers[i]->cpu_ptr(), buffers[i].size_bytes);
        }
      }
    }
  }

  return true;

}

std::shared_ptr<AmdgpuRdna3KfdDirectExecutionRoute> global_amdgpu_rdna3_kfd_direct_execution_route() {
  static std::mutex mutex;
  static std::weak_ptr<AmdgpuRdna3KfdDirectExecutionRoute> route;
  std::lock_guard<std::mutex> lock(mutex);
  if (auto existing = route.lock()) {
    return existing;
  }

  const char* env = std::getenv("METAFLUX_AMDGPU_NATIVE_EXECUTION");
  if (env != nullptr && (env[0] == '0' || env[0] == 'N' || env[0] == 'n')) {
    return nullptr;
  }

  auto candidate = std::make_shared<AmdgpuRdna3KfdDirectExecutionRoute>();
  if (!candidate->ready()) {
    return nullptr;
  }

  route = candidate;
  return candidate;
}

bool AmdgpuRdna3KfdDirectExecutionRoute::launch_swiglu_pipeline(
    AmdgpuRdna3KfdDirectKernelModule& swiglu_module,
    AmdgpuRdna3KfdDirectKernelModule& down_module,
    std::span<const AmdgpuRdna3KfdDirectLaunchBuffer> buffers,
    std::uint32_t n, std::uint32_t k,
    std::string& diagnostic) {
  if (!ready()) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: route not ready";
    return false;
  }
  if (!swiglu_module.dispatchable() || !down_module.dispatchable()) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: invalid kernel module";
    return false;
  }
  if (buffers.size() < 6) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: requires at least 6 buffer arguments (y, x, w_gate, w_up, w_down, act_scratch)";
    return false;
  }

  PinScopeGuard pin_guard{state_.get(), {}};
  std::vector<std::uint64_t> effective_gpu_vas;
  effective_gpu_vas.reserve(buffers.size());
  for (const auto& buf : buffers) {
    std::uint64_t va = buf.gpu_va;
    if (va == 0 && buf.bytes != nullptr && buf.size_bytes > 0) {
      std::lock_guard<std::mutex> pin_lock(state_->pinned_cache_mutex);
      auto it = state_->pinned_cache.find(buf.bytes);
      if (it != state_->pinned_cache.end()) {
        it->second.pin_count++;
        pin_guard.pinned_ptrs.push_back(buf.bytes);
        va = it->second.gpu_va;
      } else {
        void* agent_ptr = nullptr;
        hsa_agent_t agent{state_->device.agent_handle()};
        hsa_status_t s = hsa_amd_memory_lock(buf.bytes, buf.size_bytes, &agent, 1, &agent_ptr);
        if (s == HSA_STATUS_SUCCESS && agent_ptr != nullptr) {
          va = reinterpret_cast<std::uint64_t>(agent_ptr);
          if (state_->pinned_cache.size() >= State::MAX_PINNED_CACHE_ENTRIES) {
            auto evict_it = state_->pinned_cache.end();
            for (auto eit = state_->pinned_cache.begin(); eit != state_->pinned_cache.end(); ++eit) {
              if (eit->second.pin_count == 0) {
                evict_it = eit;
                break;
              }
            }
            if (evict_it != state_->pinned_cache.end()) {
              hsa_amd_memory_unlock(evict_it->second.host_ptr);
              state_->pinned_cache.erase(evict_it);
            }
          }
          state_->pinned_cache[buf.bytes] = PinnedBufferEntry{buf.bytes, buf.size_bytes, va, 1};
          pin_guard.pinned_ptrs.push_back(buf.bytes);
        }
      }
    }
    effective_gpu_vas.push_back(va);
  }

  // Phase 2: Acquire hardware queue slot (Level 2 lock) after Level 1 locks are released
  std::size_t queue_idx = 0;
  std::unique_lock<std::mutex> slot_lock;
  if (state_->test_forced_queue_idx.has_value()) {
    queue_idx = *state_->test_forced_queue_idx % State::QUEUE_POOL_SIZE;
    slot_lock = std::unique_lock<std::mutex>(state_->queues[queue_idx].mutex);
  } else {
    for (std::size_t attempt = 0; attempt < State::QUEUE_POOL_SIZE; ++attempt) {
      const std::size_t idx =
          (state_->round_robin_counter.fetch_add(1, std::memory_order_relaxed)) % State::QUEUE_POOL_SIZE;
      if (state_->queues[idx].mutex.try_lock()) {
        if (state_->queues[idx].timed_out_in_flight &&
            state_->queues[idx].launch_fence &&
            state_->queues[idx].launch_fence->read_value() != 0) {
          state_->queues[idx].mutex.unlock();
          continue;
        }
        slot_lock = std::unique_lock<std::mutex>(state_->queues[idx].mutex, std::adopt_lock);
        queue_idx = idx;
        break;
      }
    }
    if (!slot_lock.owns_lock()) {
      queue_idx =
          (state_->round_robin_counter.fetch_add(1, std::memory_order_relaxed)) % State::QUEUE_POOL_SIZE;
      slot_lock = std::unique_lock<std::mutex>(state_->queues[queue_idx].mutex);
    }
  }
  auto& slot = state_->queues[queue_idx];
  if (slot.timed_out_in_flight) {
    if (slot.launch_fence && slot.launch_fence->read_value() != 0) {
      const auto in_flight_timeout = state_->test_fence_timeout_override.value_or(std::chrono::milliseconds(500));
      const bool drained = slot.launch_fence->wait_equal(0, in_flight_timeout);
      if (!drained || slot.launch_fence->read_value() != 0) {
        diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: queue slot busy with in-flight timed-out task";
        return false;
      }
    }
    drain_pending_timeout_pins_locked(state_.get(), slot, false);
    slot.timed_out_in_flight = false;
    slot.launch_fence = std::make_unique<backend::amdgpu_rdna3_kfd_direct::KfdFence>(*state_->pool);
  } else {
    drain_pending_timeout_pins_locked(state_.get(), slot, false);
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
  auto karg1_alloc = state_->pool->allocate_kernarg_raw(karg1_size);
  if (!karg1_alloc.is_valid()) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: kernarg 1 allocation failed";
    return false;
  }
  std::memset(karg1_alloc.cpu_ptr, 0, karg1_size);
  auto* kargs1 = static_cast<SwiGLUGemvArgs*>(karg1_alloc.cpu_ptr);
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
  auto karg2_alloc = state_->pool->allocate_kernarg_raw(karg2_size);
  if (!karg2_alloc.is_valid()) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: kernarg 2 allocation failed";
    return false;
  }
  std::memset(karg2_alloc.cpu_ptr, 0, karg2_size);
  auto* kargs2 = static_cast<GemvArgs*>(karg2_alloc.cpu_ptr);
  kargs2->c_partial = effective_gpu_vas[0]; // y
  kargs2->a = effective_gpu_vas[5];         // act_scratch
  kargs2->b = effective_gpu_vas[4];         // w_down
  kargs2->n = k;                            // Down GEMV output dimension is K
  kargs2->k = n;                            // Down GEMV input dimension is N
  kargs2->split_k = 1U;

  slot.launch_fence->reset(1);

  // Submit Packet 1 with deferred doorbell (ring_doorbell = false)
  const std::uint32_t gx1 = ((n + 255U) / 256U) * 256U;
  const auto dispatch_id1 = slot.queue->submit_kernel(
      *swiglu_module.state()->kernel,
      karg1_alloc.gpu_va,
      gx1, 1U, 1U,
      256U, 1U, 1U,
      nullptr, // no completion fence on packet 1
      backend::amdgpu_rdna3_kfd_direct::AqlCoherenceScope::Agent,
      false); // ring_doorbell = false (coalesced!)
  if (dispatch_id1 == 0) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: packet 1 queue submission failed";
    return false;
  }

  // Submit Packet 2 with completion fence and ring doorbell (ring_doorbell = true)
  const std::uint32_t gx2 = ((k + 255U) / 256U) * 256U;
  const auto dispatch_id2 = slot.queue->submit_kernel(
      *down_module.state()->kernel,
      karg2_alloc.gpu_va,
      gx2, 1U, 1U,
      256U, 1U, 1U,
      slot.launch_fence.get(),
      backend::amdgpu_rdna3_kfd_direct::AqlCoherenceScope::Agent,
      true); // ring_doorbell = true: single MMIO trigger flushes both packets!

  if (dispatch_id2 == 0) {
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: queue submission failed";
    return false;
  }

  // Active spin-wait on launch fence
  const auto wait_timeout = state_->test_fence_timeout_override.value_or(std::chrono::milliseconds(500));
  if (!slot.launch_fence->wait_equal(0, wait_timeout)) {
    if (!pin_guard.pinned_ptrs.empty()) {
      slot.pending_timeout_pins.push_back(std::move(pin_guard.pinned_ptrs));
    }
    pin_guard.dismiss();
    slot.timed_out_in_flight = true;
    diagnostic = "amdgpu_rdna3_kfd_direct launch_swiglu_pipeline: execution timeout";
    return false;
  }
  return true;
}

} // namespace metaflux::service

#else // !METAFLUX_DAEMON_AMDGPU_RDNA3_KFD_DIRECT_EXECUTION

namespace metaflux::service {

struct AmdgpuRdna3KfdDirectKernelModule::State final {};
AmdgpuRdna3KfdDirectKernelModule::AmdgpuRdna3KfdDirectKernelModule() : state_(std::make_unique<State>()) {}
AmdgpuRdna3KfdDirectKernelModule::~AmdgpuRdna3KfdDirectKernelModule() = default;
AmdgpuRdna3KfdDirectKernelModule::AmdgpuRdna3KfdDirectKernelModule(AmdgpuRdna3KfdDirectKernelModule&&) noexcept = default;
AmdgpuRdna3KfdDirectKernelModule& AmdgpuRdna3KfdDirectKernelModule::operator=(AmdgpuRdna3KfdDirectKernelModule&&) noexcept = default;
bool AmdgpuRdna3KfdDirectKernelModule::dispatchable() const noexcept { return false; }
std::string_view AmdgpuRdna3KfdDirectKernelModule::entry_point() const noexcept { return {}; }
std::uint32_t AmdgpuRdna3KfdDirectKernelModule::kernel_operation() const noexcept { return 0U; }

struct AmdgpuRdna3KfdDirectExecutionRoute::State final {};
AmdgpuRdna3KfdDirectExecutionRoute::AmdgpuRdna3KfdDirectExecutionRoute() = default;
AmdgpuRdna3KfdDirectExecutionRoute::~AmdgpuRdna3KfdDirectExecutionRoute() = default;
bool AmdgpuRdna3KfdDirectExecutionRoute::ready() const noexcept { return false; }
std::unique_ptr<AmdgpuRdna3KfdDirectKernelModule>
AmdgpuRdna3KfdDirectExecutionRoute::prepare(const compiler::Kernel& kernel,
                                    std::uint32_t kernel_operation,
                                    std::string& diagnostic) {
  static_cast<void>(kernel);
  static_cast<void>(kernel_operation);
  diagnostic = "amdgpu_rdna3_kfd_direct execution route is not built into this daemon";
  return nullptr;
}

bool AmdgpuRdna3KfdDirectExecutionRoute::launch(AmdgpuRdna3KfdDirectKernelModule& module,
                                        std::span<const AmdgpuRdna3KfdDirectLaunchBuffer> buffers,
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

bool AmdgpuRdna3KfdDirectExecutionRoute::launch_swiglu_pipeline(
    AmdgpuRdna3KfdDirectKernelModule& swiglu_module,
    AmdgpuRdna3KfdDirectKernelModule& down_module,
    std::span<const AmdgpuRdna3KfdDirectLaunchBuffer> buffers,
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

void AmdgpuRdna3KfdDirectExecutionRoute::set_test_pre_launch_hook(PreLaunchHook, void*) noexcept {}
void AmdgpuRdna3KfdDirectExecutionRoute::set_test_fence_timeout_override(std::optional<std::chrono::milliseconds>) noexcept {}
void AmdgpuRdna3KfdDirectExecutionRoute::set_test_forced_queue_idx(std::optional<std::size_t>) noexcept {}
std::size_t AmdgpuRdna3KfdDirectExecutionRoute::test_pinned_cache_size() const noexcept { return 0; }
std::uint32_t AmdgpuRdna3KfdDirectExecutionRoute::test_pin_count(void*) const noexcept { return 0; }
std::size_t AmdgpuRdna3KfdDirectExecutionRoute::test_pending_timeout_pins_count(std::size_t) const noexcept { return 0; }
bool AmdgpuRdna3KfdDirectExecutionRoute::test_queue_timed_out_in_flight(std::size_t) const noexcept { return false; }
backend::amdgpu_rdna3_kfd_direct::KfdFence* AmdgpuRdna3KfdDirectExecutionRoute::test_queue_launch_fence(std::size_t) noexcept { return nullptr; }
void* AmdgpuRdna3KfdDirectExecutionRoute::test_queue_staging_ptr(std::size_t, std::size_t) noexcept { return nullptr; }
std::size_t AmdgpuRdna3KfdDirectExecutionRoute::test_deferred_route_count() noexcept { return 0; }
bool AmdgpuRdna3KfdDirectExecutionRoute::drain_deferred_reclamation() noexcept { return true; }

std::shared_ptr<AmdgpuRdna3KfdDirectExecutionRoute> global_amdgpu_rdna3_kfd_direct_execution_route() { return nullptr; }

} // namespace metaflux::service

#endif
