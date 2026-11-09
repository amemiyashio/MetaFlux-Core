#ifndef METAFLUX_OPERATORS_REGISTRY_HPP
#define METAFLUX_OPERATORS_REGISTRY_HPP

#include "metaflux/contracts/operator/compute.h"
#include "metaflux/contracts/operator/operator.h"
#include "metaflux/compute/dispatch.h"

#include <cstdint>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>

namespace metaflux::operators {

enum class TargetBackend : uint32_t {
  Unknown = 0,
  AmdRdna3 = 1,
  Cpu = 2,
  Vulkan = 3,
};

enum class OperatorStatus : uint32_t {
  Success = 0,
  Unsupported = 1,
  InvalidArgs = 2,
  ExecutionFailed = 3,
};
// Typed C++ entry points consume the same target context as production C17
// callers. A missing context retains explicit Unsupported behavior.
OperatorStatus execute_context(TargetBackend,uint32_t operation,const void*,std::size_t,mf_compute_context* context);

class GemmExecutor {
public:
  virtual ~GemmExecutor() = default;
  virtual OperatorStatus execute(const mf_gemm_descriptor_t& desc, mf_compute_context* context) = 0;
};

class AttentionExecutor {
public:
  virtual ~AttentionExecutor() = default;
  virtual OperatorStatus execute(const mf_paged_attention_descriptor_t& desc, mf_compute_context* context) = 0;
};

class DequantExecutor {
public:
  virtual ~DequantExecutor() = default;
  virtual OperatorStatus execute(const mf_dequant_descriptor_t& desc, mf_compute_context* context) = 0;
};

class FlashAttentionExecutor {
public:
  virtual ~FlashAttentionExecutor() = default;
  virtual OperatorStatus execute(const mf_flash_attention_descriptor_t& desc, mf_compute_context* context) = 0;
};

class FlashDecodingExecutor {
public:
  virtual ~FlashDecodingExecutor() = default;
  virtual OperatorStatus execute(const mf_flash_decoding_descriptor_t& desc, mf_compute_context* context) = 0;
};

class SpeculativeVerifierExecutor {
public:
  virtual ~SpeculativeVerifierExecutor() = default;
  virtual OperatorStatus execute(const mf_speculative_verify_descriptor_t& desc, mf_compute_context* context) = 0;
};

class DirectToKvExecutor {
public:
  virtual ~DirectToKvExecutor() = default;
  virtual OperatorStatus execute(const mf_direct_to_kv_descriptor_t& desc, mf_compute_context* context) = 0;
};

class PowerSteeringExecutor {
public:
  virtual ~PowerSteeringExecutor() = default;
  virtual OperatorStatus execute(const mf_power_steering_descriptor_t& desc, mf_compute_context* context) = 0;
};

class OperatorRegistry {
public:
  static OperatorRegistry& instance();

  void register_gemm(TargetBackend backend, std::shared_ptr<GemmExecutor> executor);
  void register_attention(TargetBackend backend, std::shared_ptr<AttentionExecutor> executor);
  void register_flash_attention(TargetBackend backend, std::shared_ptr<FlashAttentionExecutor> executor);
  void register_flash_decoding(TargetBackend backend, std::shared_ptr<FlashDecodingExecutor> executor);
  void register_speculative_verifier(TargetBackend backend, std::shared_ptr<SpeculativeVerifierExecutor> executor);
  void register_direct_to_kv(TargetBackend backend, std::shared_ptr<DirectToKvExecutor> executor);
  void register_power_steering(TargetBackend backend, std::shared_ptr<PowerSteeringExecutor> executor);
  void register_dequant(TargetBackend backend, std::shared_ptr<DequantExecutor> executor);

  std::shared_ptr<GemmExecutor> get_gemm(TargetBackend backend) const;
  std::shared_ptr<AttentionExecutor> get_attention(TargetBackend backend) const;
  std::shared_ptr<FlashAttentionExecutor> get_flash_attention(TargetBackend backend) const;
  std::shared_ptr<FlashDecodingExecutor> get_flash_decoding(TargetBackend backend) const;
  std::shared_ptr<SpeculativeVerifierExecutor> get_speculative_verifier(TargetBackend backend) const;
  std::shared_ptr<DirectToKvExecutor> get_direct_to_kv(TargetBackend backend) const;
  std::shared_ptr<PowerSteeringExecutor> get_power_steering(TargetBackend backend) const;
  std::shared_ptr<DequantExecutor> get_dequant(TargetBackend backend) const;

private:
  OperatorRegistry() = default;
  std::unordered_map<uint32_t, std::shared_ptr<GemmExecutor>> gemm_executors_;
  std::unordered_map<uint32_t, std::shared_ptr<AttentionExecutor>> attention_executors_;
  std::unordered_map<uint32_t, std::shared_ptr<FlashAttentionExecutor>> flash_attention_executors_;
  std::unordered_map<uint32_t, std::shared_ptr<FlashDecodingExecutor>> flash_decoding_executors_;
  std::unordered_map<uint32_t, std::shared_ptr<SpeculativeVerifierExecutor>> speculative_executors_;
  std::unordered_map<uint32_t, std::shared_ptr<DirectToKvExecutor>> direct_to_kv_executors_;
  std::unordered_map<uint32_t, std::shared_ptr<PowerSteeringExecutor>> power_steering_executors_;
  std::unordered_map<uint32_t, std::shared_ptr<DequantExecutor>> dequant_executors_;
};

} // namespace metaflux::operators

#endif // METAFLUX_OPERATORS_REGISTRY_HPP
