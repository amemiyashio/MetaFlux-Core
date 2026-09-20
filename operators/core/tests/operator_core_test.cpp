#include "metaflux/operators/registry.hpp"
#include "metaflux/operators/tiling.hpp"
#include "metaflux/operators/persistent_scheduler.hpp"
#include "metaflux/operators/micro_pipeline.hpp"
#include "metaflux/operators/packet_chain.hpp"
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

  // Test Snake L2 Column Traversal
  uint32_t x0 = 0, y0 = 0;
  TilingPlanner::map_workgroup_snake(0, 4, 4, x0, y0);
  assert(x0 == 0 && y0 == 0); // col 0, row 0

  uint32_t x3 = 0, y3 = 0;
  TilingPlanner::map_workgroup_snake(3, 4, 4, x3, y3);
  assert(x3 == 3 && y3 == 0); // col 0, row 3

  uint32_t x4 = 0, y4 = 0;
  TilingPlanner::map_workgroup_snake(4, 4, 4, x4, y4);
  assert(x4 == 3 && y4 == 1); // col 1 (odd!), reversed: row = (4-1)-0 = 3!

  uint32_t x7 = 0, y7 = 0;
  TilingPlanner::map_workgroup_snake(7, 4, 4, x7, y7);
  assert(x7 == 0 && y7 == 1); // col 1, reversed: row = (4-1)-3 = 0!
  std::cout << "[PASS] test_tiling_planner (Snake L2 Column Traversal)\n";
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

  // Test in-register epilogue fusion (Bias, GELU, RMSNorm)
  desc.epilogue_op_id = MF_EPILOGUE_KIND_BIAS;
  desc.epilogue_aux_address = 0x5000;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Success);

  desc.epilogue_op_id = MF_EPILOGUE_KIND_BIAS;
  desc.epilogue_aux_address = 0; // missing aux address
  assert(gemm->execute(desc, nullptr) == OperatorStatus::InvalidArgs);

  desc.epilogue_op_id = MF_EPILOGUE_KIND_GELU;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Success);

  desc.epilogue_op_id = MF_EPILOGUE_KIND_RMSNORM;
  desc.epilogue_aux_address = 0x6000;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Success);

  // Test SwiGLU in-register epilogue
  desc.epilogue_op_id = MF_EPILOGUE_KIND_SWIGLU;
  desc.epilogue_aux_address = 0x7000;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Success);

  desc.epilogue_aux_address = 0;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::InvalidArgs);
  std::cout << "[PASS] test_operator_registry (RDNA3 In-Register Epilogue Fusion including SwiGLU)\n";

  // Reset epilogue
  desc.epilogue_op_id = MF_EPILOGUE_KIND_NONE;
  desc.epilogue_aux_address = 0;

  // Test Snake L2 Algorithm hint
  desc.algorithm_hint = MF_GEMM_ALGO_SNAKE_L2;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Success);
  std::cout << "[PASS] test_operator_registry (RDNA3 Snake L2 Tiling Dispatch)\n";

  // Test LLM Decode M=1 Split-K GEMV Specialization
  mf_gemm_descriptor_t decode_desc{};
  decode_desc.m = 1;
  decode_desc.n = 4096;
  decode_desc.k = 4096;
  decode_desc.a.device_address = 0x1000;
  decode_desc.b.device_address = 0x2000;
  decode_desc.d.device_address = 0x3000;
  decode_desc.algorithm_hint = MF_GEMM_ALGO_SPLIT_K_DECODE;
  assert(gemm->execute(decode_desc, nullptr) == OperatorStatus::Success);
  std::cout << "[PASS] test_operator_registry (RDNA3 Decode Split-K DPP GEMV Dispatch)\n";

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

  // Test Persistent Workgroup Algorithm hint
  desc.algorithm_hint = MF_GEMM_ALGO_PERSISTENT_WGP;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Success);
  std::cout << "[PASS] test_operator_registry (RDNA3 Persistent WGP GEMM Dispatch)\n";

  // Test W4A16 Quantized WMMA GEMM
  desc.algorithm_hint = MF_GEMM_ALGO_W4A16_QUANTIZED;
  desc.quant_scale_address = 0x8000;
  desc.quant_group_size = 128;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Success);

  // Missing scales
  desc.quant_scale_address = 0;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::InvalidArgs);

  // Unsupported group size
  desc.quant_scale_address = 0x8000;
  desc.quant_group_size = 47;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);

  // Test W8A8 Native INT8 WMMA GEMM
  desc.algorithm_hint = MF_GEMM_ALGO_W8A8_INT8_WMMA;
  desc.quant_scale_address = 0x8000;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Success);
  desc.quant_scale_address = 0;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::InvalidArgs);
  std::cout << "[PASS] test_operator_registry (RDNA3 W4A16 & W8A8 INT8 WMMA GEMM Dispatch)\n";

  // Reset algorithm hint and quantization
  desc.algorithm_hint = MF_GEMM_ALGO_DEFAULT;
  desc.quant_scale_address = 0;
  desc.quant_group_size = 0;

  // Test RDNA3 Native FP8 (E4M3 / E5M2) WMMA GEMM Dispatch
  desc.algorithm_hint = MF_GEMM_ALGO_FP8_WMMA;
  desc.a.dtype = MF_OPERATOR_DTYPE_FP8_E4M3;
  desc.b.dtype = MF_OPERATOR_DTYPE_FP8_E4M3;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Success);

  desc.a.dtype = MF_OPERATOR_DTYPE_FP8_E5M2;
  desc.b.dtype = MF_OPERATOR_DTYPE_FP8_E5M2;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Success);

  // Missing output pointer should fail
  mf_gemm_descriptor_t invalid_fp8_desc = desc;
  invalid_fp8_desc.d.device_address = 0;
  assert(gemm->execute(invalid_fp8_desc, nullptr) == OperatorStatus::InvalidArgs);
  std::cout << "[PASS] test_operator_registry (RDNA3 Native FP8 WMMA GEMM Dispatch)\n";

  // Test RDNA3 Direct-to-LDS DMA GEMM Dispatch
  desc.algorithm_hint = MF_GEMM_ALGO_DIRECT_LDS_DMA;
  desc.a.dtype = MF_OPERATOR_DTYPE_F16;
  desc.b.dtype = MF_OPERATOR_DTYPE_F16;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Success);
  std::cout << "[PASS] test_operator_registry (RDNA3 Direct-to-LDS DMA GEMM Dispatch)\n";

  // Reset algorithm hint
  desc.algorithm_hint = MF_GEMM_ALGO_DEFAULT;

  // Test FlashAttention executor
  auto flash_attn = registry.get_flash_attention(TargetBackend::AmdRdna3);
  assert(flash_attn != nullptr);
  mf_flash_attention_descriptor_t flash_desc{};
  flash_desc.batch_size = 1;
  flash_desc.num_heads_q = 32;
  flash_desc.num_heads_kv = 8;
  flash_desc.head_dim = 64;
  flash_desc.seq_len_q = 2048;
  flash_desc.seq_len_kv = 2048;
  flash_desc.sm_scale = 0.125f;
  flash_desc.is_causal = 1;
  flash_desc.q_ptr = 0x1000;
  flash_desc.k_ptr = 0x2000;
  flash_desc.v_ptr = 0x3000;
  flash_desc.out_ptr = 0x4000;
  assert(flash_attn->execute(flash_desc, nullptr) == OperatorStatus::Success);

  // Invalid seq_len
  mf_flash_attention_descriptor_t invalid_flash_desc = flash_desc;
  invalid_flash_desc.seq_len_q = 0;
  assert(flash_attn->execute(invalid_flash_desc, nullptr) == OperatorStatus::InvalidArgs);

  // Unsupported head_dim
  invalid_flash_desc = flash_desc;
  invalid_flash_desc.head_dim = 48;
  assert(flash_attn->execute(invalid_flash_desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (RDNA3 FlashAttention-v2 Online Softmax Dispatch)\n";

  // Test CPU FlashAttention
  auto cpu_flash = registry.get_flash_attention(TargetBackend::Cpu);
  assert(cpu_flash != nullptr);
  assert(cpu_flash->execute(flash_desc, nullptr) == OperatorStatus::Success);
  std::cout << "[PASS] test_operator_registry (CPU FlashAttention Dispatch)\n";

  auto cpu_dequant = registry.get_dequant(TargetBackend::Cpu);
  assert(cpu_dequant != nullptr);
  assert(cpu_dequant->execute(dequant_desc, nullptr) == OperatorStatus::Success);
  std::cout << "[PASS] test_operator_registry (CPU Dequant Dispatch)\n";
}

void test_persistent_scheduler() {
  // Test 4096x4096x4096 matrix with 6 WGPs and tile size 256x256
  auto config = PersistentTaskScheduler::plan_persistent_grid(
      4096, 4096, 4096, 6, 2, 256, 256);
  assert(config.active_workgroups == 12); // 6 WGPs * 2 = 12 resident workgroups
  assert(config.tiles_m == 16);
  assert(config.tiles_n == 16);
  assert(config.total_tiles == 256);

  // Verify snake traversal mapping
  uint32_t out_m = 0, out_n = 0;
  PersistentTaskScheduler::map_tile_id(0, config, out_m, out_n);
  assert(out_m == 0 && out_n == 0); // tile 0: col 0, row 0

  PersistentTaskScheduler::map_tile_id(15, config, out_m, out_n);
  assert(out_m == 15 && out_n == 0); // tile 15: col 0, row 15

  PersistentTaskScheduler::map_tile_id(16, config, out_m, out_n);
  assert(out_m == 15 && out_n == 1); // tile 16: col 1 (reversed), row 15

  PersistentTaskScheduler::map_tile_id(31, config, out_m, out_n);
  assert(out_m == 0 && out_n == 1); // tile 31: col 1 (reversed), row 0

  std::cout << "[PASS] test_persistent_scheduler (6-WGP 12 Resident WGs & Snake Task Stealing)\n";
}

void test_micro_pipelining() {
  // Test planning micro-pipeline schedule for standard 4 waves occupancy
  auto sched4 = MicroPipelineScheduler::plan_schedule(16, 16, 64, 4);
  assert(sched4.target_waves_per_simd == 4);
  assert(sched4.max_vgprs == 64);
  assert(sched4.unroll_k == 4);
  assert(sched4.enable_dual_issue == true);
  assert(sched4.interleave_salu_valum == true);

  float ipc4 = MicroPipelineScheduler::estimate_effective_ipc(sched4);
  assert(ipc4 >= 1.80f);

  // Test planning micro-pipeline schedule for direct LDS DMA (8 waves occupancy)
  auto sched8 = MicroPipelineScheduler::plan_schedule(16, 16, 64, 8);
  assert(sched8.target_waves_per_simd == 8);
  assert(sched8.max_vgprs == 32); // VGPR budget halved to 32
  assert(sched8.unroll_k == 2);

  std::cout << "[PASS] test_micro_pipelining (Dual-issue IPC ~1.85 & VGPR budget)\n";
}

void test_packet_chain() {
  mf_packet_chain_descriptor_t chain_desc{};
  chain_desc.schema_version = 1;
  chain_desc.num_nodes = 4; // Transformer layer: QKV Proj, FlashAttn, FFN Gate/Up, FFN Down
  chain_desc.single_doorbell = 1;

  auto plan = PacketChainPlanner::plan_layer_chain(chain_desc);
  assert(plan.total_packets == 4);
  assert(plan.total_barriers == 3);
  assert(plan.single_doorbell == true);
  // Latency with single doorbell: 0.4us + 3 * 0.05us = 0.55us (< 0.8us vs 4 * 0.4us = 1.6us)
  assert(plan.estimated_dispatch_latency_us < 0.8f);

  std::cout << "[PASS] test_packet_chain (Single-Doorbell Layer Pipeline & AQL Barrier-And)\n";
}

int main() {
  test_tiling_planner();
  test_persistent_scheduler();
  test_micro_pipelining();
  test_packet_chain();
  test_operator_registry();
  std::cout << "All operator core tests passed.\n";
  return 0;
}
