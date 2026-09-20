#include "metaflux/operators/registry.hpp"

namespace metaflux::operators {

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

std::shared_ptr<DequantExecutor> OperatorRegistry::get_dequant(TargetBackend backend) const {
  auto it = dequant_executors_.find(static_cast<uint32_t>(backend));
  if (it != dequant_executors_.end()) {
    return it->second;
  }
  return nullptr;
}

} // namespace metaflux::operators
