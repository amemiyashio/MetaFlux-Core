#include "metaflux/operators/targets/cpu/gemm_cpu.hpp"
#include "metaflux/operators/targets/cpu/attention_cpu.hpp"
#include "metaflux/operators/targets/cpu/flash_attention_cpu.hpp"
#include "metaflux/operators/targets/cpu/flash_decoding_cpu.hpp"
#include "metaflux/operators/targets/cpu/speculative_cpu.hpp"
#include "metaflux/operators/targets/cpu/direct_to_kv_cpu.hpp"
#include "metaflux/operators/targets/cpu/power_steering_cpu.hpp"
#include "metaflux/operators/targets/cpu/dequant_cpu.hpp"
#include "metaflux/operators/tiling.hpp"

namespace metaflux::operators::cpu {

CpuGemmExecutor::CpuGemmExecutor() = default;

OperatorStatus CpuGemmExecutor::execute(const mf_gemm_descriptor_t& desc, mf_compute_context* context) {
  if (context) return execute_context(TargetBackend::Cpu,MF_COMPUTE_GEMM,&desc,sizeof(desc),context);
  if (desc.m == 0 || desc.n == 0 || desc.k == 0) {
    return OperatorStatus::InvalidArgs;
  }
  if (desc.a.device_address == 0 || desc.b.device_address == 0 || desc.d.device_address == 0) {
    return OperatorStatus::InvalidArgs;
  }

  if ((desc.epilogue_op_id == MF_EPILOGUE_KIND_SWIGLU ||
       desc.epilogue_op_id == MF_EPILOGUE_KIND_DIRECT_TO_KV) &&
      desc.epilogue_aux_address == 0) {
    return OperatorStatus::InvalidArgs;
  }

  if ((desc.algorithm_hint == MF_GEMM_ALGO_W4A16_QUANTIZED ||
       desc.algorithm_hint == MF_GEMM_ALGO_W8A8_INT8_WMMA ||
       desc.algorithm_hint == MF_GEMM_ALGO_W2A16_QUANTIZED ||
       desc.algorithm_hint == MF_GEMM_ALGO_W3A16_QUANTIZED) &&
      desc.quant_scale_address == 0) {
    return OperatorStatus::InvalidArgs;
  }

  // CPU cache-friendly chunking using Balanced Stripe planner
  auto config = TilingPlanner::plan_balanced_stripes(desc.m, desc.n, desc.k, 8, 4);
  if (config.num_stripes == 0) {
    return OperatorStatus::InvalidArgs;
  }

  return OperatorStatus::Unsupported;
}

void register_cpu_operators() {
  auto& registry = OperatorRegistry::instance();
  registry.register_gemm(TargetBackend::Cpu, std::make_shared<CpuGemmExecutor>());
  registry.register_attention(TargetBackend::Cpu, std::make_shared<CpuAttentionExecutor>());
  registry.register_flash_attention(TargetBackend::Cpu, std::make_shared<CpuFlashAttentionExecutor>());
  registry.register_flash_decoding(TargetBackend::Cpu, std::make_shared<CpuFlashDecodingExecutor>());
  registry.register_speculative_verifier(TargetBackend::Cpu, std::make_shared<CpuSpeculativeVerifier>());
  registry.register_direct_to_kv(TargetBackend::Cpu, std::make_shared<CpuDirectToKvExecutor>());
  registry.register_power_steering(TargetBackend::Cpu, std::make_shared<CpuPowerSteeringExecutor>());
  registry.register_dequant(TargetBackend::Cpu, std::make_shared<CpuDequantExecutor>());
}

} // namespace metaflux::operators::cpu
