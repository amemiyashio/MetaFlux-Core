#include "metaflux/operators/registry.hpp"
#include "metaflux/operators/tiling.hpp"
#include "metaflux/operators/targets/amd_rdna3/gemm_wmma.hpp"
#include "metaflux/operators/targets/cpu/gemm_cpu.hpp"

#include <cassert>
#include <iostream>

using namespace metaflux::operators;

void test_tiling_planner() {
  // Test 8192 shape with 32 workgroups along N dimension
  auto config = TilingPlanner::plan_balanced_stripes(8192, 8192, 8192, 32, 5);
  assert(config.num_stripes == 5);
  assert(config.base_stripe_width == 6);
  assert(config.extra_stripes == 2);
  // Stripes: 2 stripes with (6+1)=7, 3 stripes with 6: 7 + 7 + 6 + 6 + 6 = 32!
  assert(config.extra_stripes * (config.base_stripe_width + 1) +
         (config.num_stripes - config.extra_stripes) * config.base_stripe_width == 32);

  std::cout << "[PASS] test_tiling_planner (Balanced Stripe: [7, 7, 6, 6, 6])\n";
}

void test_operator_registry() {
  amd_rdna3::register_amd_rdna3_operators();
  cpu::register_cpu_operators();

  auto& registry = OperatorRegistry::instance();
  auto gemm = registry.get_gemm(TargetBackend::AmdRdna3);
  assert(gemm != nullptr);

  // Test execution with valid descriptor
  mf_gemm_descriptor_t desc{};
  desc.m = 8192;
  desc.n = 8192;
  desc.k = 8192;
  desc.a.device_address = 0x1000;
  desc.b.device_address = 0x2000;
  desc.c.device_address = 0x3000;
  desc.d.device_address = 0x4000;

  auto status = gemm->execute(desc, nullptr);
  assert(status == OperatorStatus::Success);

  // Test execution with invalid args
  mf_gemm_descriptor_t invalid_desc{};
  status = gemm->execute(invalid_desc, nullptr);
  assert(status == OperatorStatus::InvalidArgs);

  std::cout << "[PASS] test_operator_registry (RDNA3 GEMM Dispatch)\n";

  // Test Attention executor
  auto attn = registry.get_attention(TargetBackend::AmdRdna3);
  assert(attn != nullptr);
  mf_paged_attention_descriptor_t attn_desc{};
  attn_desc.batch_size = 1;
  attn_desc.num_heads_q = 32;
  attn_desc.num_heads_kv = 8;
  attn_desc.head_dim = 64;
  attn_desc.block_size = 16;
  attn_desc.q_ptr = 0x1000;
  attn_desc.k_cache_ptr = 0x2000;
  attn_desc.v_cache_ptr = 0x3000;
  attn_desc.block_tables_ptr = 0x4000;
  attn_desc.out_ptr = 0x5000;
  assert(attn->execute(attn_desc, nullptr) == OperatorStatus::Success);
  std::cout << "[PASS] test_operator_registry (RDNA3 PagedAttention GQA Dispatch)\n";

  // Test Dequant executor
  auto dequant = registry.get_dequant(TargetBackend::AmdRdna3);
  assert(dequant != nullptr);
  mf_dequant_descriptor_t dequant_desc{};
  dequant_desc.m = 1;
  dequant_desc.n = 4096;
  dequant_desc.k = 4096;
  dequant_desc.mode = MF_DEQUANT_MODE_W4A16_SYMMETRIC;
  dequant_desc.group_size = 128;
  dequant_desc.packed_weights_ptr = 0x1000;
  dequant_desc.scales_ptr = 0x2000;
  dequant_desc.activation_ptr = 0x3000;
  dequant_desc.out_ptr = 0x4000;
  assert(dequant->execute(dequant_desc, nullptr) == OperatorStatus::Success);
  std::cout << "[PASS] test_operator_registry (RDNA3 W4A16 Dequant Dispatch)\n";

  // Test CPU Target Executors
  auto cpu_gemm = registry.get_gemm(TargetBackend::Cpu);
  assert(cpu_gemm != nullptr);
  assert(cpu_gemm->execute(desc, nullptr) == OperatorStatus::Success);
  std::cout << "[PASS] test_operator_registry (CPU GEMM Dispatch)\n";

  auto cpu_attn = registry.get_attention(TargetBackend::Cpu);
  assert(cpu_attn != nullptr);
  assert(cpu_attn->execute(attn_desc, nullptr) == OperatorStatus::Success);
  std::cout << "[PASS] test_operator_registry (CPU PagedAttention Dispatch)\n";

  auto cpu_dequant = registry.get_dequant(TargetBackend::Cpu);
  assert(cpu_dequant != nullptr);
  assert(cpu_dequant->execute(dequant_desc, nullptr) == OperatorStatus::Success);
  std::cout << "[PASS] test_operator_registry (CPU Dequant Dispatch)\n";
}

int main() {
  test_tiling_planner();
  test_operator_registry();
  std::cout << "All operator core tests passed.\n";
  return 0;
}
