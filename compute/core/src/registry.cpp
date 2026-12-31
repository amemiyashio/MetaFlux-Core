#include "metaflux/compute/core/registry.hpp"
#include "metaflux/compute/dispatch.h"
#include "metaflux/contracts/hal/execution.h"

namespace metaflux::operators {

OperatorStatus execute_context(TargetBackend backend,uint32_t operation,const void* descriptor,
    std::size_t size,mf_compute_context* context) {
  if (!context) return OperatorStatus::Unsupported;
  const uint32_t target=backend==TargetBackend::AmdRdna3 ? MF_BACKEND_TARGET_AMD_RDNA3 :
      (backend==TargetBackend::Cpu ? MF_BACKEND_TARGET_CPU :
      (backend==TargetBackend::Vulkan ? MF_BACKEND_TARGET_VULKAN : 0));
  if (!target || context->target!=target) return OperatorStatus::Unsupported;
  const auto status=mf_compute_invoke_format(context,operation,MF_COMPUTE_ARGUMENTS_DESCRIPTOR,descriptor,size,nullptr,0);
  if (status==MF_BACKEND_SUCCESS) return OperatorStatus::Success;
  if (status==MF_BACKEND_UNSUPPORTED) return OperatorStatus::Unsupported;
  if (status==MF_BACKEND_INVALID_ARGUMENT) return OperatorStatus::InvalidArgs;
  return OperatorStatus::ExecutionFailed;
}

OperatorRegistry& OperatorRegistry::instance() {
  static OperatorRegistry registry;
  return registry;
}

void OperatorRegistry::register_gemm(TargetBackend backend, std::shared_ptr<GemmExecutor> executor) {
  gemm_executors_[static_cast<uint32_t>(backend)] = std::move(executor);
}

void OperatorRegistry::register_attention(TargetBackend backend, std::shared_ptr<AttentionExecutor> executor) {
  attention_executors_[static_cast<uint32_t>(backend)] = std::move(executor);
}

void OperatorRegistry::register_flash_attention(TargetBackend backend, std::shared_ptr<FlashAttentionExecutor> executor) {
  flash_attention_executors_[static_cast<uint32_t>(backend)] = std::move(executor);
}

void OperatorRegistry::register_flash_decoding(TargetBackend backend, std::shared_ptr<FlashDecodingExecutor> executor) {
  flash_decoding_executors_[static_cast<uint32_t>(backend)] = std::move(executor);
}

void OperatorRegistry::register_speculative_verifier(TargetBackend backend, std::shared_ptr<SpeculativeVerifierExecutor> executor) {
  speculative_executors_[static_cast<uint32_t>(backend)] = std::move(executor);
}

void OperatorRegistry::register_dequant(TargetBackend backend, std::shared_ptr<DequantExecutor> executor) {
  dequant_executors_[static_cast<uint32_t>(backend)] = std::move(executor);
}

std::shared_ptr<GemmExecutor> OperatorRegistry::get_gemm(TargetBackend backend) const {
  auto it = gemm_executors_.find(static_cast<uint32_t>(backend));
  if (it != gemm_executors_.end()) {
    return it->second;
  }
  return nullptr;
}

std::shared_ptr<AttentionExecutor> OperatorRegistry::get_attention(TargetBackend backend) const {
  auto it = attention_executors_.find(static_cast<uint32_t>(backend));
  if (it != attention_executors_.end()) {
    return it->second;
  }
  return nullptr;
}

std::shared_ptr<FlashAttentionExecutor> OperatorRegistry::get_flash_attention(TargetBackend backend) const {
  auto it = flash_attention_executors_.find(static_cast<uint32_t>(backend));
  if (it != flash_attention_executors_.end()) {
    return it->second;
  }
  return nullptr;
}

std::shared_ptr<FlashDecodingExecutor> OperatorRegistry::get_flash_decoding(TargetBackend backend) const {
  auto it = flash_decoding_executors_.find(static_cast<uint32_t>(backend));
  if (it != flash_decoding_executors_.end()) {
    return it->second;
  }
  return nullptr;
}

std::shared_ptr<SpeculativeVerifierExecutor> OperatorRegistry::get_speculative_verifier(TargetBackend backend) const {
  auto it = speculative_executors_.find(static_cast<uint32_t>(backend));
  if (it != speculative_executors_.end()) {
    return it->second;
  }
  return nullptr;
}

void OperatorRegistry::register_direct_to_kv(TargetBackend backend, std::shared_ptr<DirectToKvExecutor> executor) {
  direct_to_kv_executors_[static_cast<uint32_t>(backend)] = std::move(executor);
}

void OperatorRegistry::register_power_steering(TargetBackend backend, std::shared_ptr<PowerSteeringExecutor> executor) {
  power_steering_executors_[static_cast<uint32_t>(backend)] = std::move(executor);
}

std::shared_ptr<DirectToKvExecutor> OperatorRegistry::get_direct_to_kv(TargetBackend backend) const {
  auto it = direct_to_kv_executors_.find(static_cast<uint32_t>(backend));
  if (it != direct_to_kv_executors_.end()) {
    return it->second;
  }
  return nullptr;
}

std::shared_ptr<PowerSteeringExecutor> OperatorRegistry::get_power_steering(TargetBackend backend) const {
  auto it = power_steering_executors_.find(static_cast<uint32_t>(backend));
  if (it != power_steering_executors_.end()) {
    return it->second;
  }
  return nullptr;
}

std::shared_ptr<DequantExecutor> OperatorRegistry::get_dequant(TargetBackend backend) const {
  auto it = dequant_executors_.find(static_cast<uint32_t>(backend));
  if (it != dequant_executors_.end()) {
    return it->second;
  }
  return nullptr;
}

} // namespace metaflux::operators
