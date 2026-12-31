#include "metaflux/compute/core/registry.hpp"
#include "metaflux/compute/core/tiling.hpp"
#include "metaflux/compute/core/persistent_scheduler.hpp"
#include "metaflux/compute/core/micro_pipeline.hpp"
#include "metaflux/compute/core/packet_chain.hpp"
#include "metaflux/compute/core/flash_decoding.hpp"
#include "metaflux/compute/core/speculative_verifier.hpp"
#include "metaflux/compute/core/sub_byte_quant.hpp"
#include "metaflux/compute/core/direct_to_kv.hpp"
#include "metaflux/compute/core/kv_block_allocator.hpp"
#include "metaflux/compute/core/power_steering.hpp"
#include "metaflux/contracts/operator/power_steering.h"
#include "metaflux/compute/kernels/amd_rdna3/gemm_wmma.hpp"
#include "metaflux/compute/kernels/cpu/gemm_cpu.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cmath>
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
  assert(status == OperatorStatus::Unsupported);

  // Test execution with invalid args
  mf_gemm_descriptor_t invalid_desc{};
  status = gemm->execute(invalid_desc, nullptr);
  assert(status == OperatorStatus::InvalidArgs);

  std::cout << "[PASS] test_operator_registry (RDNA3 GEMM Dispatch)\n";

  // Test in-register epilogue fusion (Bias, GELU, RMSNorm)
  desc.epilogue_op_id = MF_EPILOGUE_KIND_BIAS;
  desc.epilogue_aux_address = 0x5000;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);

  desc.epilogue_op_id = MF_EPILOGUE_KIND_BIAS;
  desc.epilogue_aux_address = 0; // missing aux address
  assert(gemm->execute(desc, nullptr) == OperatorStatus::InvalidArgs);

  desc.epilogue_op_id = MF_EPILOGUE_KIND_GELU;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);

  desc.epilogue_op_id = MF_EPILOGUE_KIND_RMSNORM;
  desc.epilogue_aux_address = 0x6000;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);

  // Test SwiGLU in-register epilogue
  desc.epilogue_op_id = MF_EPILOGUE_KIND_SWIGLU;
  desc.epilogue_aux_address = 0x7000;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);

  desc.epilogue_aux_address = 0;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::InvalidArgs);
  std::cout << "[PASS] test_operator_registry (RDNA3 In-Register Epilogue Fusion including SwiGLU)\n";

  // Reset epilogue
  desc.epilogue_op_id = MF_EPILOGUE_KIND_NONE;
  desc.epilogue_aux_address = 0;

  // Test Snake L2 Algorithm hint
  desc.algorithm_hint = MF_GEMM_ALGO_SNAKE_L2;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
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
  assert(gemm->execute(decode_desc, nullptr) == OperatorStatus::Unsupported);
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
  assert(attn->execute(attn_desc, nullptr) == OperatorStatus::Unsupported);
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
  assert(dequant->execute(dequant_desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (RDNA3 W4A16 Dequant Dispatch)\n";

  // Test CPU Target Executors
  auto cpu_gemm = registry.get_gemm(TargetBackend::Cpu);
  assert(cpu_gemm != nullptr);
  assert(cpu_gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (CPU GEMM Dispatch)\n";

  auto cpu_attn = registry.get_attention(TargetBackend::Cpu);
  assert(cpu_attn != nullptr);
  assert(cpu_attn->execute(attn_desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (CPU PagedAttention Dispatch)\n";

  // Test Persistent Workgroup Algorithm hint
  desc.algorithm_hint = MF_GEMM_ALGO_PERSISTENT_WGP;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (RDNA3 Persistent WGP GEMM Dispatch)\n";

  // Test W4A16 Quantized WMMA GEMM
  desc.algorithm_hint = MF_GEMM_ALGO_W4A16_QUANTIZED;
  desc.quant_scale_address = 0x8000;
  desc.quant_group_size = 128;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);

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
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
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
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);

  desc.a.dtype = MF_OPERATOR_DTYPE_FP8_E5M2;
  desc.b.dtype = MF_OPERATOR_DTYPE_FP8_E5M2;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);

  // Missing output pointer should fail
  mf_gemm_descriptor_t invalid_fp8_desc = desc;
  invalid_fp8_desc.d.device_address = 0;
  assert(gemm->execute(invalid_fp8_desc, nullptr) == OperatorStatus::InvalidArgs);
  std::cout << "[PASS] test_operator_registry (RDNA3 Native FP8 WMMA GEMM Dispatch)\n";

  // Test RDNA3 Direct-to-LDS DMA GEMM Dispatch
  desc.algorithm_hint = MF_GEMM_ALGO_DIRECT_LDS_DMA;
  desc.a.dtype = MF_OPERATOR_DTYPE_F16;
  desc.b.dtype = MF_OPERATOR_DTYPE_F16;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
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
  assert(flash_attn->execute(flash_desc, nullptr) == OperatorStatus::Unsupported);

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
  assert(cpu_flash->execute(flash_desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (CPU FlashAttention Dispatch)\n";

  auto cpu_dequant = registry.get_dequant(TargetBackend::Cpu);
  assert(cpu_dequant != nullptr);
  assert(cpu_dequant->execute(dequant_desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (CPU Dequant Dispatch)\n";

  // Test RDNA3 Cluster WGP GEMM Dispatch
  desc.algorithm_hint = MF_GEMM_ALGO_CLUSTER_WGP;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
  desc.algorithm_hint = MF_GEMM_ALGO_DEFAULT;
  std::cout << "[PASS] test_operator_registry (RDNA3 Cluster 2x3 WGP GEMM Dispatch)\n";

  // Test FlashDecoding on RDNA3
  auto flash_decoding = registry.get_flash_decoding(TargetBackend::AmdRdna3);
  assert(flash_decoding != nullptr);
  mf_flash_decoding_descriptor_t fd_desc{};
  fd_desc.batch_size = 1;
  fd_desc.num_heads_q = 32;
  fd_desc.num_heads_kv = 8;
  fd_desc.head_dim = 128;
  fd_desc.seq_len_kv = 2048;
  fd_desc.chunk_size = 256;
  fd_desc.kv_dtype = MF_OPERATOR_DTYPE_F16;
  fd_desc.q_ptr = 0x1000;
  fd_desc.k_cache_ptr = 0x2000;
  fd_desc.v_cache_ptr = 0x3000;
  fd_desc.mid_out_ptr = 0x4000;
  fd_desc.mid_lse_ptr = 0x5000;
  fd_desc.out_ptr = 0x6000;
  assert(flash_decoding->execute(fd_desc, nullptr) == OperatorStatus::Unsupported);

  // Test FlashDecoding with FP8 compressed KV Cache
  fd_desc.kv_dtype = MF_OPERATOR_DTYPE_FP8_E4M3;
  fd_desc.kv_scale_ptr = 0x7000;
  assert(flash_decoding->execute(fd_desc, nullptr) == OperatorStatus::Unsupported);

  // Missing scales for compressed KV
  fd_desc.kv_scale_ptr = 0;
  assert(flash_decoding->execute(fd_desc, nullptr) == OperatorStatus::InvalidArgs);

  // Test FlashDecoding with INT4 compressed KV Cache
  fd_desc.kv_dtype = MF_OPERATOR_DTYPE_I4;
  fd_desc.kv_scale_ptr = 0x7000;
  assert(flash_decoding->execute(fd_desc, nullptr) == OperatorStatus::Unsupported);

  // Test FlashDecoding on CPU
  auto cpu_fd = registry.get_flash_decoding(TargetBackend::Cpu);
  assert(cpu_fd != nullptr);
  assert(cpu_fd->execute(fd_desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (RDNA3 & CPU FlashDecoding Dispatch)\n";

  // Test Speculative Verifier on RDNA3
  auto spec_verifier = registry.get_speculative_verifier(TargetBackend::AmdRdna3);
  assert(spec_verifier != nullptr);
  mf_speculative_verify_descriptor_t spec_desc{};
  spec_desc.batch_size = 1;
  spec_desc.num_candidates = 4;
  spec_desc.vocab_size = 32000;
  spec_desc.mode = MF_SPECULATIVE_MODE_GREEDY;
  spec_desc.draft_tokens_ptr = 0x1000;
  spec_desc.target_logits_ptr = 0x2000;
  spec_desc.accepted_tokens_out_ptr = 0x3000;
  spec_desc.num_accepted_out_ptr = 0x4000;
  spec_desc.bonus_token_out_ptr = 0x5000;
  assert(spec_verifier->execute(spec_desc, nullptr) == OperatorStatus::Unsupported);

  // Rejection sampling mode with probabilities
  spec_desc.mode = MF_SPECULATIVE_MODE_REJECTION_SAMPLING;
  spec_desc.draft_probs_ptr = 0x6000;
  assert(spec_verifier->execute(spec_desc, nullptr) == OperatorStatus::Unsupported);

  // Missing draft probs in rejection sampling
  spec_desc.draft_probs_ptr = 0;
  assert(spec_verifier->execute(spec_desc, nullptr) == OperatorStatus::InvalidArgs);

  // Tree speculative mode
  spec_desc.mode = MF_SPECULATIVE_MODE_TREE;
  spec_desc.tree_mask_ptr = 0x7000;
  assert(spec_verifier->execute(spec_desc, nullptr) == OperatorStatus::Unsupported);

  // Test Speculative Verifier on CPU
  auto cpu_spec = registry.get_speculative_verifier(TargetBackend::Cpu);
  assert(cpu_spec != nullptr);
  assert(cpu_spec->execute(spec_desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (RDNA3 & CPU Speculative Verification Engine Dispatch)\n";

  // Test SLC L2 Streaming Bypass algorithm hint
  desc.algorithm_hint = MF_GEMM_ALGO_SLC_BYPASS_A;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (RDNA3 SLC L2 Streaming Bypass GEMM Dispatch)\n";

  // Test 2.5D Register-Level Micro-Tiling algorithm hint
  desc.algorithm_hint = MF_GEMM_ALGO_2_5D_REG_TILING;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (RDNA3 2.5D Register Micro-Tiling GEMM Dispatch)\n";

  // Test deprecated scalar vectorized algorithm hint (explicitly rejected on RDNA3)
  desc.algorithm_hint = MF_GEMM_ALGO_VECTORIZED;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (RDNA3 Deprecated Vectorized Path Rejection)\n";

  // Test W2A16 Sub-4-bit Quantized GEMM
  desc.algorithm_hint = MF_GEMM_ALGO_W2A16_QUANTIZED;
  desc.quant_scale_address = 0;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::InvalidArgs);
  desc.quant_scale_address = 0x8000;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
  assert(cpu_gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);

  // Test W3A16 Sub-4-bit Quantized GEMM
  desc.algorithm_hint = MF_GEMM_ALGO_W3A16_QUANTIZED;
  desc.quant_scale_address = 0;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::InvalidArgs);
  desc.quant_scale_address = 0x8000;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
  assert(cpu_gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (RDNA3 & CPU Sub-4-bit W2A16 / W3A16 GEMM Dispatch)\n";

  // Reset algorithm hint and quantization
  desc.algorithm_hint = MF_GEMM_ALGO_DEFAULT;
  desc.quant_scale_address = 0;

  // Test Direct-to-KV in-register epilogue
  desc.epilogue_op_id = MF_EPILOGUE_KIND_DIRECT_TO_KV;
  desc.epilogue_aux_address = 0;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::InvalidArgs);
  desc.epilogue_aux_address = 0x9000;
  assert(gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
  assert(cpu_gemm->execute(desc, nullptr) == OperatorStatus::Unsupported);
  desc.epilogue_op_id = MF_EPILOGUE_KIND_NONE;
  desc.epilogue_aux_address = 0;
  std::cout << "[PASS] test_operator_registry (RDNA3 & CPU Direct-to-KV Epilogue Fusion Dispatch)\n";

  // Test Direct-to-KV Executor on RDNA3 and CPU
  auto direct_to_kv = registry.get_direct_to_kv(TargetBackend::AmdRdna3);
  assert(direct_to_kv != nullptr);
  mf_direct_to_kv_descriptor_t d2kv_desc{};
  d2kv_desc.batch_size = 1;
  d2kv_desc.seq_len = 16;
  d2kv_desc.head_dim = 128;
  d2kv_desc.rotary_dim = 64;
  d2kv_desc.num_heads_q = 32;
  d2kv_desc.num_heads_kv = 8;
  d2kv_desc.qkv_in_ptr = 0x1000;
  d2kv_desc.rope_cos_sin_ptr = 0x2000;
  d2kv_desc.k_cache_dest_ptr = 0x3000;
  d2kv_desc.v_cache_dest_ptr = 0x4000;
  d2kv_desc.paged_block_tables_ptr = 0x5000;
  assert(direct_to_kv->execute(d2kv_desc, nullptr) == OperatorStatus::Unsupported);

  // Invalid args for Direct-to-KV
  d2kv_desc.qkv_in_ptr = 0;
  assert(direct_to_kv->execute(d2kv_desc, nullptr) == OperatorStatus::InvalidArgs);
  d2kv_desc.qkv_in_ptr = 0x1000;

  auto cpu_d2kv = registry.get_direct_to_kv(TargetBackend::Cpu);
  assert(cpu_d2kv != nullptr);
  assert(cpu_d2kv->execute(d2kv_desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (RDNA3 & CPU Direct-to-KV Dispatch)\n";

  // Test Power Steering Executor on RDNA3 and CPU
  auto power_steering = registry.get_power_steering(TargetBackend::AmdRdna3);
  assert(power_steering != nullptr);
  mf_power_steering_descriptor_t ps_desc{};
  ps_desc.target_package_power_watts = 45.0f;
  ps_desc.mode = MF_POWER_STEERING_MODE_C6_INTERRUPT_WAIT;
  assert(power_steering->execute(ps_desc, nullptr) == OperatorStatus::Unsupported);

  // Invalid args for Power Steering
  ps_desc.target_package_power_watts = 0.0f;
  assert(power_steering->execute(ps_desc, nullptr) == OperatorStatus::InvalidArgs);
  ps_desc.target_package_power_watts = 45.0f;

  auto cpu_ps = registry.get_power_steering(TargetBackend::Cpu);
  assert(cpu_ps != nullptr);
  assert(cpu_ps->execute(ps_desc, nullptr) == OperatorStatus::Unsupported);
  std::cout << "[PASS] test_operator_registry (RDNA3 & CPU APU Power Steering Dispatch)\n";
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

void test_cluster_wgp_scheduling() {
  // Test 6 WGPs with 2 workgroups per WGP -> 12 resident workgroups
  auto config = PersistentTaskScheduler::plan_cluster_wgp_grid(
      4096, 4096, 4096, 6, 2, 256, 256);
  assert(config.active_workgroups == 12);

  // Test physical WGP cluster pairing:
  // Logical WG 0 and 1 -> WGP 0, CU 0 and 1, partner each other
  uint32_t wgp_id = 0, cu_id = 0, partner = 0;
  PersistentTaskScheduler::map_wgp_cluster_affinity(0, config, wgp_id, cu_id, partner);
  assert(wgp_id == 0 && cu_id == 0 && partner == 1);

  PersistentTaskScheduler::map_wgp_cluster_affinity(1, config, wgp_id, cu_id, partner);
  assert(wgp_id == 0 && cu_id == 1 && partner == 0);

  // Logical WG 2 and 3 -> WGP 1, CU 0 and 1, partner each other
  PersistentTaskScheduler::map_wgp_cluster_affinity(2, config, wgp_id, cu_id, partner);
  assert(wgp_id == 1 && cu_id == 0 && partner == 3);

  PersistentTaskScheduler::map_wgp_cluster_affinity(3, config, wgp_id, cu_id, partner);
  assert(wgp_id == 1 && cu_id == 1 && partner == 2);

  std::cout << "[PASS] test_cluster_wgp_scheduling (Dual-CU Cluster 2x3 WGP Binding & LDS Sharing)\n";
}

void test_flash_decoding() {
  // Test planning for long KV context (seq_len_kv = 2048, chunk_size = 256)
  mf_flash_decoding_descriptor_t desc{};
  desc.batch_size = 1;
  desc.num_heads_q = 32;
  desc.num_heads_kv = 8;
  desc.head_dim = 128;
  desc.seq_len_kv = 2048;
  desc.chunk_size = 256;
  desc.kv_dtype = MF_OPERATOR_DTYPE_F16;

  auto plan = FlashDecodingPlanner::plan(desc, 24);
  assert(plan.num_chunks == 8); // 2048 / 256 = 8 chunks
  assert(plan.total_workgroups == 256); // 1 * 32 heads * 8 chunks = 256
  assert(plan.requires_reduction == true);
  assert(plan.is_compressed_kv == false);

  // Test planning with FP8 compressed KV Cache
  desc.kv_dtype = MF_OPERATOR_DTYPE_FP8_E4M3;
  auto plan_fp8 = FlashDecodingPlanner::plan(desc, 24);
  assert(plan_fp8.is_compressed_kv == true);

  // Test mathematical exactness of FlashDecoding chunk reduction
  // 2 chunks for head_dim = 2
  // Chunk 0: max m0 = 2.0, sum l0 = 4.0, out = [8.0, 12.0]
  // Chunk 1: max m1 = 3.0, sum l1 = 6.0, out = [18.0, 24.0]
  float mid_lse[4] = { 2.0f, 4.0f, 3.0f, 6.0f };
  float mid_out[4] = { 8.0f, 12.0f, 18.0f, 24.0f };
  float reduced_out[2] = { 0.0f, 0.0f };

  FlashDecodingPlanner::reduce_chunks(mid_out, mid_lse, reduced_out, 2, 2);

  // Analytical reference:
  // m_global = 3.0
  // rescale0 = exp(2.0 - 3.0) = exp(-1)
  // rescale1 = exp(3.0 - 3.0) = 1.0
  // l_global = 4.0 * exp(-1) + 6.0 * 1.0
  // out[0] = (8.0 * exp(-1) + 18.0 * 1.0) / l_global
  // out[1] = (12.0 * exp(-1) + 24.0 * 1.0) / l_global
  float rescale0 = std::exp(-1.0f);
  float l_global = 4.0f * rescale0 + 6.0f;
  float expected_0 = (8.0f * rescale0 + 18.0f) / l_global;
  float expected_1 = (12.0f * rescale0 + 24.0f) / l_global;

  assert(std::abs(reduced_out[0] - expected_0) < 1e-5f);
  assert(std::abs(reduced_out[1] - expected_1) < 1e-5f);

  std::cout << "[PASS] test_flash_decoding (Chunked Attention & Hierarchical Reduction Exactness)\n";
}

void test_speculative_verifier() {
  mf_speculative_verify_descriptor_t desc{};
  desc.batch_size = 1;
  desc.num_candidates = 4; // gamma = 4 draft tokens
  desc.vocab_size = 32000;
  desc.mode = MF_SPECULATIVE_MODE_GREEDY;

  auto plan = SpeculativeVerifier::plan(desc, 24);
  assert(plan.vocab_chunks == 16); // 32000 / 2048 = 16 chunks
  assert(plan.total_workgroups == 1 * 5 * 16); // 5 positions * 16 chunks = 80 workgroups
  assert(plan.estimated_speedup > 2.5f);

  // Test full acceptance: all 3 draft tokens match argmax
  // Vocab size = 4, gamma = 3
  uint32_t draft_tokens[3] = { 2, 1, 3 };
  float target_logits[4 * 4] = {
    // pos 0: argmax is 2
    0.1f, 0.2f, 5.0f, 0.4f,
    // pos 1: argmax is 1
    0.1f, 8.0f, 0.3f, 0.4f,
    // pos 2: argmax is 3
    0.1f, 0.2f, 0.3f, 9.0f,
    // pos 3 (bonus position): argmax is 0
    7.0f, 0.2f, 0.3f, 0.4f
  };
  uint32_t accepted_tokens[4] = { 0 };
  uint32_t bonus_token = 999;

  uint32_t accepted_count = SpeculativeVerifier::verify_greedy(
      draft_tokens, target_logits, 3, 4, accepted_tokens, bonus_token);

  assert(accepted_count == 3);
  assert(accepted_tokens[0] == 2);
  assert(accepted_tokens[1] == 1);
  assert(accepted_tokens[2] == 3);
  assert(bonus_token == 0); // Bonus token from position 3

  // Test partial acceptance / rejection at position 1
  uint32_t divergent_draft[3] = { 2, 0, 3 }; // pos 1 is 0 instead of 1
  bonus_token = 999;
  accepted_count = SpeculativeVerifier::verify_greedy(
      divergent_draft, target_logits, 3, 4, accepted_tokens, bonus_token);

  assert(accepted_count == 1);
  assert(accepted_tokens[0] == 2);
  assert(bonus_token == 1); // Corrected token from position 1!

  std::cout << "[PASS] test_speculative_verifier (Greedy Verification & Rejection Recovery)\n";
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

void test_slc_bypass_and_2_5d_tiling() {
  auto slc = TilingPlanner::plan_slc_l2_cache_residence(4096, 4096, 4096, 2097152);
  assert(slc.enable_slc_bypass_a == true);
  assert(slc.l2_capacity_bytes == 2097152);
  assert(slc.matrix_b_cache_bytes == 64 * 256 * 2 * 12);
  assert(slc.l2_occupancy_ratio < 1.0f);

  auto micro = TilingPlanner::plan_2_5d_register_micro_tile(32);
  assert(micro.micro_tile_m == 32);
  assert(micro.micro_tile_n == 32);
  assert(micro.wmma_count_per_step == 4);
  assert(micro.lds_traffic_reduction_ratio == 0.5f);
  std::cout << "[PASS] test_slc_bypass_and_2_5d_tiling (SLC L2 Bypass & 2.5D Register Tiling)\n";
}

void test_sub_byte_quant() {
  auto plan_w2 = SubByteQuant::plan_w2(1024);
  assert(plan_w2.num_weights == 1024);
  assert(plan_w2.weights_per_dword == 16);
  assert(plan_w2.lut_entries == 4);
  assert(plan_w2.packed_bytes == 64 * 4); // 64 dwords = 256 bytes
  assert(std::abs(plan_w2.compression_ratio_vs_fp16 - 8.0f) < 1e-4f);

  auto plan_w3 = SubByteQuant::plan_w3(1000);
  assert(plan_w3.num_weights == 1000);
  assert(plan_w3.weights_per_dword == 10);
  assert(plan_w3.lut_entries == 8);
  assert(plan_w3.packed_bytes == 100 * 4); // 100 dwords = 400 bytes

  // Test W2 unpack reference
  // Pack 16 2-bit weights: pattern 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3
  uint32_t packed_w2 = 0;
  for (uint32_t i = 0; i < 16; ++i) {
    packed_w2 |= ((i % 4) << (i * 2));
  }
  float lut_w2[4] = { -1.5f, -0.5f, 0.5f, 1.5f };
  float unpacked_w2[16] = { 0 };
  SubByteQuant::unpack_w2_reference(&packed_w2, lut_w2, unpacked_w2, 16);
  for (uint32_t i = 0; i < 16; ++i) {
    assert(unpacked_w2[i] == lut_w2[i % 4]);
  }

  // Test W3 unpack reference
  // Pack 10 3-bit weights: pattern 0, 1, 2, 3, 4, 5, 6, 7, 0, 1
  uint32_t packed_w3 = 0;
  for (uint32_t i = 0; i < 10; ++i) {
    packed_w3 |= ((i % 8) << (i * 3));
  }
  float lut_w3[8] = { -3.5f, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 3.5f };
  float unpacked_w3[10] = { 0 };
  SubByteQuant::unpack_w3_reference(&packed_w3, lut_w3, unpacked_w3, 10);
  for (uint32_t i = 0; i < 10; ++i) {
    assert(unpacked_w3[i] == lut_w3[i % 8]);
  }

  std::cout << "[PASS] test_sub_byte_quant (W2A16 / W3A16 Planning & Reference Bitfield Unpacking)\n";
}

void test_direct_to_kv_pipeline() {
  mf_direct_to_kv_descriptor_t desc{};
  desc.batch_size = 2;
  desc.seq_len = 128;
  desc.num_heads_q = 32;
  desc.num_heads_kv = 8;
  desc.head_dim = 128;
  desc.rotary_dim = 64;
  desc.quant_mode = 1; // compressed KV

  auto plan = DirectToKvPipeline::plan(desc);
  assert(plan.total_tokens == 256);
  assert(plan.is_compressed_kv == true);
  assert(plan.dram_intermediate_traffic_eliminated_bytes > 0);
  assert(plan.active_waves > 0);

  // Test in-register RoPE reference
  // Vector with 2 elements: (1.0, 0.0), rotate by 90 deg: cos=0.0, sin=1.0
  float in_v[2] = { 1.0f, 0.0f };
  float cos_sin[2] = { 0.0f, 1.0f };
  float out_v[2] = { 0.0f, 0.0f };
  DirectToKvPipeline::apply_rope_reference(in_v, cos_sin, out_v, 2);
  assert(std::abs(out_v[0] - 0.0f) < 1e-5f);
  assert(std::abs(out_v[1] - 1.0f) < 1e-5f);

  std::cout << "[PASS] test_direct_to_kv_pipeline (Direct-to-KV Epilogue RoPE & PagedKV Plan)\n";
}

void test_power_steering_coordinator() {
  mf_power_steering_descriptor_t desc{};
  desc.target_package_power_watts = 45.0f;
  desc.mode = MF_POWER_STEERING_MODE_ACTIVE_POLL;

  auto active_plan = PowerSteeringCoordinator::plan(desc);
  assert(active_plan.cpu_idle_power_watts == 22.0f);
  assert(active_plan.gpu_budget_watts == 23.0f);
  assert(active_plan.power_diverted_to_gpu_watts == 0.0f);
  assert(active_plan.sustained_gpu_clock_mhz < 2200);

  desc.mode = MF_POWER_STEERING_MODE_C6_INTERRUPT_WAIT;
  auto c6_plan = PowerSteeringCoordinator::plan(desc);
  assert(c6_plan.cpu_idle_power_watts == 1.5f);
  assert(c6_plan.gpu_budget_watts == 43.5f);
  assert(c6_plan.power_diverted_to_gpu_watts == 20.5f);
  assert(c6_plan.sustained_gpu_clock_mhz >= 2650);

  float tflops_active = PowerSteeringCoordinator::estimate_gpu_tflops(
      45.0f, MF_POWER_STEERING_MODE_ACTIVE_POLL, 15.42f);
  float tflops_c6 = PowerSteeringCoordinator::estimate_gpu_tflops(
      45.0f, MF_POWER_STEERING_MODE_C6_INTERRUPT_WAIT, 15.42f);
  assert(tflops_c6 > tflops_active);

  std::cout << "[PASS] test_power_steering_coordinator (APU SoC Power Shifting & C6 Clocks)\n";
}

void test_hw_cost_model() {
  const mf_hw_desc_t apu = TilingPlanner::default_rdna3_hw(12U);
  assert(apu.cu_count == 12U && apu.subgroup_size == 32U && apu.l2_size_bytes == 2U * 1024U * 1024U);

  mf_backend_vulkan_uni_device_caps_v1 nv_caps{};
  nv_caps.vendor_id = 0x10DEU;
  nv_caps.device_type = 2U; /* DISCRETE_GPU */
  nv_caps.preferred_subgroup_size = 32U;
  nv_caps.max_shared_memory_bytes = 98304U;
  nv_caps.coopmat_m = 16U;
  nv_caps.coopmat_n = 16U;
  nv_caps.coopmat_k = 16U;
  nv_caps.capability_flags = MF_VULKAN_UNI_CAP_COOPMAT_FP16;
  const mf_hw_desc_t nv_hw = mf_hw_desc_from_vulkan_caps(&nv_caps, 0U);
  assert(nv_hw.cu_count >= 48U && nv_hw.dram_bw_gbps >= 500U && nv_hw.has_coopmat_fp16 == 1U);

  const mf_gemm_tile_candidate_t w4_tiles[] = {
      {16U, 64U, 32U, 2U, 0U, 128U, 15616U, 8U, 0U},
      {16U, 128U, 32U, 1U, 0U, 128U, 12416U, 8U, 1U},
      {32U, 64U, 32U, 1U, 0U, 128U, 11520U, 8U, 2U},
      {32U, 128U, 32U, 1U, 4U, 128U, 14592U, 8U, 3U},
      {64U, 64U, 32U, 1U, 0U, 128U, 11264U, 8U, 4U},
      {64U, 128U, 32U, 1U, 4U, 128U, 15872U, 8U, 5U},
  };

  // Small M=12 should prefer BM=16 over padded BM=64.
  const auto p_m12 = TilingPlanner::select_gemm_plan(apu, MF_GEMM_KIND_W4A16, 12U, 3584U, 3584U,
                                                     32U, w4_tiles, 1U);
  assert(p_m12.valid == 1U && p_m12.tile_m == 16U);

  // Medium M=24 should prefer BM=32 (zero waste vs 2x BM=16 or padded BM=64).
  const auto p_m24 = TilingPlanner::select_gemm_plan(apu, MF_GEMM_KIND_W4A16, 24U, 3584U, 3584U,
                                                     32U, w4_tiles, 1U);
  assert(p_m24.valid == 1U && p_m24.tile_m <= 32U);

  // Large prefill M=256, N=18944, K=3584 should pick BM=64, BN=128, split_k=1.
  const auto p_prefill = TilingPlanner::select_gemm_plan(apu, MF_GEMM_KIND_W4A16, 256U, 18944U,
                                                         3584U, 32U, w4_tiles, 1U);
  assert(p_prefill.valid == 1U && p_prefill.tile_m == 64U && p_prefill.tile_n == 128U &&
         p_prefill.split_k == 1U);

  // Regression guard: M=64 and M=128 FFN-SwiGLU on 2 MiB APU L2 must choose BM=64 (1x weight read),
  // never BM=32 (which doubles DRAM weight reads and VALU dequant work).
  const mf_gemm_tile_candidate_t ffn_tiles[] = {
      {64U, 128U, 32U, 1U, 4U, 256U, 25088U, 1U, 0U},
      {32U, 128U, 32U, 1U, 4U, 256U, 22784U, 1U, 1U},
      {16U, 128U, 32U, 1U, 0U, 256U, 21632U, 1U, 2U},
  };
  const auto p_ffn64 = TilingPlanner::select_gemm_plan(apu, MF_GEMM_KIND_FFN_SWIGLU_W4, 64U, 18944U,
                                                       3584U, 32U, ffn_tiles, 2U);
  assert(p_ffn64.valid == 1U && p_ffn64.tile_m == 64U && p_ffn64.split_k == 1U);
  const auto p_ffn128 = TilingPlanner::select_gemm_plan(apu, MF_GEMM_KIND_FFN_SWIGLU_W4, 128U, 18944U,
                                                        3584U, 32U, ffn_tiles, 2U);
  assert(p_ffn128.valid == 1U && p_ffn128.tile_m == 64U && p_ffn128.split_k == 1U);

  // Regression guard: deep-K Down-proj (M=16, N=3584, K=18944) must stay on BN=128 (uvec4 loads)
  // rather than dropping to BN=64 (uvec2 loads), and Q/O M=64 must pick BM=64 BN=64 split_k=1.
  const auto p_down16 = TilingPlanner::select_gemm_plan(apu, MF_GEMM_KIND_W4A16, 16U, 3584U, 18944U,
                                                        32U, w4_tiles, 1U);
  assert(p_down16.valid == 1U && p_down16.tile_m == 16U && p_down16.tile_n == 128U);
  const auto p_qo64 = TilingPlanner::select_gemm_plan(apu, MF_GEMM_KIND_W4A16, 64U, 3584U, 3584U,
                                                      32U, w4_tiles, 1U);
  assert(p_qo64.valid == 1U && p_qo64.tile_m == 64U && p_qo64.tile_n == 64U && p_qo64.split_k == 1U);

  // Narrow-N deep-K M=16, N=512, K=3584 should use split_k > 1 to saturate 12 CUs.
  const auto p_narrow = TilingPlanner::select_gemm_plan(apu, MF_GEMM_KIND_W4A16, 16U, 512U, 3584U,
                                                        32U, w4_tiles, 1U);
  assert(p_narrow.valid == 1U && p_narrow.split_k > 1U);

  // TLS cache determinism check.
  const auto p_narrow_cached = TilingPlanner::select_gemm_plan(apu, MF_GEMM_KIND_W4A16, 16U, 512U,
                                                               3584U, 32U, w4_tiles, 1U);
  assert(p_narrow_cached.tile_m == p_narrow.tile_m && p_narrow_cached.tile_n == p_narrow.tile_n &&
         p_narrow_cached.split_k == p_narrow.split_k &&
         p_narrow_cached.total_cost_ns == p_narrow.total_cost_ns);

  // Batch-invariant mode strictly forces split_k == 1 on BOTH GEMM and GEMV.
  mf_hw_desc_t bi_hw = apu;
  bi_hw.batch_invariant = 1U;
  const auto p_bi = TilingPlanner::select_gemm_plan(bi_hw, MF_GEMM_KIND_W4A16, 16U, 512U, 3584U,
                                                    32U, w4_tiles, 1U);
  assert(p_bi.valid == 1U && p_bi.split_k == 1U);
  assert(TilingPlanner::select_gemv_split_k(bi_hw, 1U, 512U, 3584U) == 1U);
  assert(TilingPlanner::select_gemv_split_k(apu, 1U, 512U, 3584U) >= 4U);
  assert(TilingPlanner::select_gemv_split_k(apu, 1U, 152064U, 3584U) == 1U);
  // Regression guard: vec4 GEMV (1024 cols/WG) on Gate/Up (N=18944, 19 WGs) must pick split_k=2.
  assert(TilingPlanner::select_gemv_split_k(apu, 1U, 18944U, 3584U, 32U, 1024U) == 2U);
  assert(TilingPlanner::select_gemv_split_k(apu, 1U, 3584U, 3584U, 32U, 1024U) == 8U);

  // Radeon 780M Hawk Point (0x1002:0x1900) exact 2600 MHz peak & energy-aware planning checks.
  mf_backend_vulkan_uni_device_caps_v1 hp780m_caps{};
  hp780m_caps.vendor_id = 0x1002U;
  hp780m_caps.device_id = 0x1900U;
  hp780m_caps.device_type = 1U; /* INTEGRATED_GPU */
  hp780m_caps.preferred_subgroup_size = 32U;
  hp780m_caps.capability_flags = MF_VULKAN_UNI_CAP_COOPMAT_FP16;
  mf_hw_desc_t hp_hw = mf_hw_desc_from_vulkan_caps(&hp780m_caps, 0U);
  assert(hp_hw.cu_count == 12U && hp_hw.clock_mhz == 2600U && hp_hw.energy_weight_q8 == 0U);

  mf_power_policy_v1 eff_pol{};
  eff_pol.struct_size = sizeof(eff_pol);
  eff_pol.mode = MF_POWER_MODE_EFFICIENCY;
  eff_pol.effective_clock_mhz = 1850U;
  eff_pol.cost_model_energy_weight_q8 = 96U;
  mf_hw_desc_t eff_hw = hp_hw;
  mf_hw_desc_apply_power_policy(&eff_hw, &eff_pol);
  assert(eff_hw.clock_mhz == 1850U && eff_hw.energy_weight_q8 == 96U);

  // Efficiency mode must not choose MORE splits than performance mode, and must preserve BI=1.
  const uint32_t sk_perf = TilingPlanner::select_gemv_split_k(hp_hw, 1U, 18944U, 3584U, 32U, 1024U);
  const uint32_t sk_eff = TilingPlanner::select_gemv_split_k(eff_hw, 1U, 18944U, 3584U, 32U, 1024U);
  assert(sk_eff <= sk_perf);
  mf_hw_desc_t eff_bi = eff_hw;
  eff_bi.batch_invariant = 1U;
  assert(TilingPlanner::select_gemv_split_k(eff_bi, 1U, 3584U, 3584U, 32U, 1024U) == 1U);

  // PowerSteeringCoordinator -> mf_power_policy_v1 translation check.
  mf_power_steering_descriptor_t ps_desc{};
  ps_desc.mode = MF_POWER_STEERING_MODE_C6_INTERRUPT_WAIT;
  ps_desc.target_package_power_watts = 33.0f;
  ps_desc.target_gpu_clock_mhz = 1900U;
  const mf_power_policy_v1 translated = PowerSteeringCoordinator::to_backend_power_policy(ps_desc);
  assert(translated.mode == MF_POWER_MODE_EFFICIENCY &&
         translated.wait_policy == MF_POWER_WAIT_INTERRUPT_C6 &&
         translated.spin_threshold_us == 0U && translated.target_ppt_mw == 33000U);

  std::cout << "[PASS] test_hw_cost_model (HWDesc Roofline Tile & Split-K Planner)\n";
}

void test_kv_block_allocator_and_nextgen_contracts() {
  // 1. Verify next-gen operator contracts (FP4_E2M1, UE8M0, Grouped GEMM, MLA)
  static_assert(MF_OPERATOR_DTYPE_FP4_E2M1 == 15);
  static_assert(MF_OPERATOR_DTYPE_UE8M0 == 16);
  static_assert(MF_GEMM_QUANT_FP8_E4M3_GROUP32 == 6);
  static_assert(MF_GEMM_QUANT_FP8_E5M2_GROUP32 == 7);
  static_assert(MF_GEMM_QUANT_MXFP4_UE8M0_GROUP32 == 8);
  mf_grouped_gemm_descriptor_t gg{};
  gg.num_experts = 8U;
  gg.a_dtype = MF_OPERATOR_DTYPE_F16;
  gg.b_dtype = MF_OPERATOR_DTYPE_FP4_E2M1;
  gg.quant_flags = MF_GEMM_QUANT_MXFP4_UE8M0_GROUP32;
  assert(gg.num_experts == 8U && gg.b_dtype == MF_OPERATOR_DTYPE_FP4_E2M1);
  mf_mla_attention_descriptor_t mla{};
  mla.kv_lora_rank = 512U;
  mla.qk_rope_head_dim = 64U;
  assert(mla.kv_lora_rank == 512U && mla.qk_rope_head_dim == 64U);

  // 2. BuddyBlockAllocator contiguous-preference sequential allocation
  BuddyBlockAllocator alloc(64U, 16U);
  assert(alloc.stats().largest_free_order == 6U); // 2^6 == 64
  std::vector<std::uint32_t> seq;
  std::optional<std::uint32_t> last;
  for (std::uint32_t i = 0U; i < 16U; ++i) {
    auto b = alloc.allocate_next(last);
    assert(b.has_value());
    if (last.has_value()) {
      assert(*b == *last + 1U); // 100% physically contiguous!
    }
    seq.push_back(*b);
    last = b;
  }
  assert(alloc.stats().contiguous_alloc_hits == 15U);
  assert(alloc.stats().allocated_blocks == 16U && alloc.stats().free_blocks == 48U);

  // 3. Prefix COW refcounting + LRU prefix cache reuse + automatic eviction on pressure
  assert(alloc.register_prefix(0xABCD0001ULL, seq[0]));
  assert(alloc.register_prefix(0xABCD0002ULL, seq[1]));
  auto hit = alloc.acquire_prefix(0xABCD0001ULL);
  assert(hit.has_value() && *hit == seq[0] && alloc.is_shared(seq[0]) && alloc.ref_count(seq[0]) == 2U);
  // Release first user -> still refcount 1
  alloc.release(seq[0], true);
  assert(alloc.ref_count(seq[0]) == 1U && !alloc.is_shared(seq[0]));
  // Release second user with keep_cached_prefix=true -> moves into evictable prefix cache
  alloc.release(seq[0], true);
  assert(alloc.ref_count(seq[0]) == 0U && alloc.stats().cached_prefix_blocks == 1U);
  // Re-acquire from prefix cache -> instant zero-copy hit!
  auto cache_hit = alloc.acquire_prefix(0xABCD0001ULL);
  assert(cache_hit.has_value() && *cache_hit == seq[0] && alloc.stats().cached_prefix_blocks == 0U);
  assert(alloc.stats().prefix_cache_hits == 2U);

  // Release everything except seq[0] kept in cache, then release all and verify full O(log N) coalescing!
  alloc.release(seq[0], true);
  alloc.release(seq[1], true);
  for (std::uint32_t i = 2U; i < 16U; ++i) {
    alloc.release(seq[i], false);
  }
  assert(alloc.stats().cached_prefix_blocks == 2U && alloc.stats().allocated_blocks == 0U);

  // Requesting a 64-block contiguous allocation must auto-evict the 2 cached prefixes and coalesce to order 6!
  auto full = alloc.allocate_contiguous(64U);
  assert(full.size() == 64U && alloc.stats().prefix_evictions == 2U);
  for (std::uint32_t i = 0U; i < 64U; ++i) {
    assert(full[i] == i);
  }
  assert(!alloc.allocate_next().has_value()); // pool exhausted cleanly

  // Free in shuffled order -> must coalesce 100% back to a single order-6 block!
  for (std::uint32_t i = 0U; i < 64U; i += 2U) {
    alloc.release(full[i]);
  }
  for (std::uint32_t i = 1U; i < 64U; i += 2U) {
    alloc.release(full[i]);
  }
  const auto st = alloc.stats();
  assert(st.free_blocks == 64U && st.allocated_blocks == 0U && st.largest_free_order == 6U);

  // 4. Contiguous non-power-of-two allocation (e.g. 5 blocks) returns tail 3 blocks immediately
  auto run5 = alloc.allocate_contiguous(5U);
  assert(run5.size() == 5U && alloc.stats().allocated_blocks == 5U && alloc.stats().free_blocks == 59U);
  alloc.release_batch(run5);
  assert(alloc.stats().free_blocks == 64U && alloc.stats().largest_free_order == 6U);

  // 5. StateKvSlotAllocator (hybrid SWA/SSM recurrent state pool)
  StateKvSlotAllocator swa(4U);
  auto s0 = swa.allocate_slot(1001ULL, 128U);
  assert(s0.has_value() && swa.active_slots() == 1U);
  assert(swa.advance_tokens(*s0, 100U));
  assert(swa.inspect(*s0)->valid_tokens == 100U && swa.inspect(*s0)->ring_write_pos == 100U);
  assert(swa.advance_tokens(*s0, 50U));
  assert(swa.inspect(*s0)->valid_tokens == 128U && swa.inspect(*s0)->ring_write_pos == 22U);
  swa.free_slot(*s0);
  assert(swa.active_slots() == 0U && swa.inspect(*s0) == nullptr);

  std::cout << "[PASS] test_kv_block_allocator_and_nextgen_contracts (Buddy COW + Coalescing + SWA Pool)\n";
}

int main() {
  test_tiling_planner();
  test_slc_bypass_and_2_5d_tiling();
  test_sub_byte_quant();
  test_direct_to_kv_pipeline();
  test_power_steering_coordinator();
  test_hw_cost_model();
  test_kv_block_allocator_and_nextgen_contracts();
  test_persistent_scheduler();
  test_cluster_wgp_scheduling();
  test_flash_decoding();
  test_speculative_verifier();
  test_micro_pipelining();
  test_packet_chain();
  test_operator_registry();
  std::cout << "All operator core tests passed.\n";
  return 0;
}
