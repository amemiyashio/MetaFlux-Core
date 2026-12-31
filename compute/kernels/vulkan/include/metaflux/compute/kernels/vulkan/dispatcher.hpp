#pragma once

#include "metaflux/contracts/hal/api.h"
#include "metaflux/compute/kernels/vulkan/mfspv2_spec.hpp"
#include "metaflux/compute/core/registry.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

namespace metaflux::compute::vulkan_uni {

// High-performance Layer 4 operator dispatcher driving any MF_BACKEND_ARTIFACT_SPIRV
// backend (platform/vulkan-uni, execution/vulkan, or execution/native) through the
// pure contracts/plugin/backend/v1 C ABI.
class VulkanUniDispatcher final {
public:
  VulkanUniDispatcher(const mf_backend_api_v1* api, mf_backend_instance_v1 instance,
                      std::uint32_t device_index, mf_backend_context_v1 context,
                      mf_backend_queue_v1 queue) noexcept;
  ~VulkanUniDispatcher() noexcept;

  VulkanUniDispatcher(const VulkanUniDispatcher&) = delete;
  VulkanUniDispatcher& operator=(const VulkanUniDispatcher&) = delete;

  [[nodiscard]] const mf_backend_vulkan_uni_device_caps_v1& device_caps() const noexcept {
    return caps_;
  }
  [[nodiscard]] mf_backend_context_v1 context() const noexcept { return context_; }
  [[nodiscard]] bool supports_coopmat_fp16() const noexcept {
    return (caps_.capability_flags & MF_VULKAN_UNI_CAP_COOPMAT_FP16) != 0U;
  }

  [[nodiscard]] mf_backend_status_v1 elementwise_add_i32(mf_backend_memory_v1 dst,
                                                         mf_backend_memory_v1 lhs,
                                                         mf_backend_memory_v1 rhs,
                                                         std::uint32_t n,
                                                         mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1 silu_mul_f32(mf_backend_memory_v1 dst,
                                                  mf_backend_memory_v1 gate,
                                                  mf_backend_memory_v1 up, std::uint32_t n,
                                                  mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1 rmsnorm_f32(mf_backend_memory_v1 dst, mf_backend_memory_v1 x,
                                                 mf_backend_memory_v1 weight, std::uint32_t rows,
                                                 std::uint32_t cols, float eps,
                                                 mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1 rope_f32(mf_backend_memory_v1 dst, mf_backend_memory_v1 src,
                                              std::uint32_t seq_len, std::uint32_t num_heads,
                                              std::uint32_t head_dim, std::uint32_t pos_offset,
                                              float theta_base,
                                              mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1 gemm_coopmat_fp16(mf_backend_memory_v1 a_f16,
                                                       mf_backend_memory_v1 b_f16,
                                                       mf_backend_memory_v1 d_f32, std::uint32_t m,
                                                       std::uint32_t n, std::uint32_t k,
                                                       float alpha = 1.0F,
                                                       mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1 gemm_tiled_f32(mf_backend_memory_v1 a_f32,
                                                    mf_backend_memory_v1 b_f32,
                                                    mf_backend_memory_v1 d_f32, std::uint32_t m,
                                                    std::uint32_t n, std::uint32_t k,
                                                    float alpha = 1.0F,
                                                    mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1 gemv_w4_f32(mf_backend_memory_v1 w_q4,
                                                 mf_backend_memory_v1 scales,
                                                 mf_backend_memory_v1 x, mf_backend_memory_v1 y,
                                                 std::uint32_t n, std::uint32_t k,
                                                 mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1 gemv_w4_f16s(mf_backend_memory_v1 w_q4,
                                                  mf_backend_memory_v1 scales_f16,
                                                  mf_backend_memory_v1 x, mf_backend_memory_v1 y,
                                                  std::uint32_t n, std::uint32_t k,
                                                  mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1
  flash_attention_v2(mf_backend_memory_v1 q, mf_backend_memory_v1 k, mf_backend_memory_v1 v,
                     mf_backend_memory_v1 o, std::uint32_t batch, std::uint32_t num_q_heads,
                     std::uint32_t num_kv_heads, std::uint32_t seq_q, std::uint32_t seq_kv,
                     std::uint32_t head_dim, float scale, bool is_causal,
                     mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1
  flash_attention_v2_coopmat_fp16(mf_backend_memory_v1 q_f16, mf_backend_memory_v1 k_f16,
                                  mf_backend_memory_v1 v_f16, mf_backend_memory_v1 o_f32,
                                  std::uint32_t batch, std::uint32_t num_q_heads,
                                  std::uint32_t num_kv_heads, std::uint32_t seq_q,
                                  std::uint32_t seq_kv, std::uint32_t head_dim, float scale,
                                  bool is_causal, mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1 stream_triad_f32(mf_backend_memory_v1 dst,
                                                      mf_backend_memory_v1 a,
                                                      mf_backend_memory_v1 b,
                                                      std::uint32_t n_vec4, float scalar,
                                                      mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1 fma_ilp16_f32(mf_backend_memory_v1 out_buf,
                                                   std::uint32_t workgroups, std::uint32_t iters,
                                                   float alpha, float beta,
                                                   mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1
  sample_fixed_f32(mf_backend_memory_v1 out_tokens, mf_backend_memory_v1 out_logprobs,
                   mf_backend_memory_v1 probs, mf_backend_memory_v1 seeds,
                   mf_backend_memory_v1 positions, std::uint64_t probs_stride, std::uint32_t vocab,
                   std::uint32_t rows, std::uint32_t stream_kind = 0U,
                   mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1
  rejection_sample_f32(mf_backend_memory_v1 out_tokens, mf_backend_memory_v1 out_accepted,
                       mf_backend_memory_v1 target_probs, mf_backend_memory_v1 draft_probs,
                       mf_backend_memory_v1 draft_tokens, mf_backend_memory_v1 seeds,
                       mf_backend_memory_v1 positions, std::uint64_t probs_stride,
                       std::uint32_t vocab, std::uint32_t rows,
                       mf_backend_event_v1 ev = 0U) noexcept;

  // P2.3b Next-Gen LLM Operators:
  // 1) Paged Block-Table GQA FlashAttention (FP16 Q/K/V -> FP32 Out, optional epilogue sinks)
  [[nodiscard]] mf_backend_status_v1
  paged_attention_f16(mf_backend_memory_v1 q_f16, mf_backend_memory_v1 k_cache_f16,
                      mf_backend_memory_v1 v_cache_f16, mf_backend_memory_v1 block_tables_u32,
                      mf_backend_memory_v1 context_lens_u32, mf_backend_memory_v1 out_f32,
                      std::uint32_t batch_size, std::uint32_t num_q_heads,
                      std::uint32_t num_kv_heads, std::uint32_t head_dim, std::uint32_t block_size,
                      std::uint32_t block_table_stride, float sm_scale,
                      mf_backend_event_v1 ev = 0U,
                      mf_backend_memory_v1 sinks_f32 = 0U) noexcept;

  // 2) SpecConst-Unified FP8 (E4M3FN=0, E5M2=1) & MXFP4 (E2M1+UE8M0=2) Group-32 Wave32 CoopMat GEMM
  static constexpr std::uint32_t kQuantFormatFp8E4M3 = 0U;
  static constexpr std::uint32_t kQuantFormatFp8E5M2 = 1U;
  static constexpr std::uint32_t kQuantFormatMxfp4Ue8M0 = 2U;

  [[nodiscard]] mf_backend_status_v1
  gemm_fp8_mxfp4_group32(mf_backend_memory_v1 a_f16, mf_backend_memory_v1 b_quant,
                         mf_backend_memory_v1 scales, mf_backend_memory_v1 d_f32, std::uint32_t m,
                         std::uint32_t n, std::uint32_t k, std::uint32_t quant_format,
                         float alpha = 1.0F, mf_backend_event_v1 ev = 0U) noexcept;

  // 3) MoE Grouped Wave32 CoopMat FP16->FP32 GEMM (variable tokens/expert, optional router weights)
  [[nodiscard]] mf_backend_status_v1
  moe_grouped_gemm_f16(mf_backend_memory_v1 a_f16, mf_backend_memory_v1 b_experts_f16,
                       mf_backend_memory_v1 out_f32, mf_backend_memory_v1 expert_offsets_u32,
                       mf_backend_memory_v1 token_indices_u32, mf_backend_memory_v1 token_weights_f32,
                       std::uint32_t num_experts, std::uint32_t max_tokens_per_expert,
                       std::uint32_t n, std::uint32_t k, mf_backend_event_v1 ev = 0U) noexcept;

  // Route B Next-Gen DeepSeek-Inspired Operators:
  // 4) Token-Adjacent Micro-Scaled MLA KV Cache Quantize (V41_FP8=528B/tok, V41_FP4=288B/tok)
  static constexpr std::uint32_t kKvFormatV41Fp8 = 0U;
  static constexpr std::uint32_t kKvFormatV41Fp4 = 1U;

  [[nodiscard]] mf_backend_status_v1
  kv_quant_v41(mf_backend_memory_v1 src_ckv_f32, mf_backend_memory_v1 src_kpe_f32,
               mf_backend_memory_v1 dst_kv_bytes, mf_backend_memory_v1 slot_mapping_i32,
               std::uint32_t n_tokens, std::uint32_t token_stride_bytes,
               std::uint32_t kpe_offset_bytes, std::uint32_t kv_format,
               mf_backend_event_v1 ev = 0U) noexcept;

  // 5) Absorbed DeepSeek MLA Compressed-Latent Decode Attention (d_nope=512, optional d_rope=64)
  [[nodiscard]] mf_backend_status_v1
  mla_decode_v41(mf_backend_memory_v1 q_nope_f32, mf_backend_memory_v1 q_pe_f32,
                 mf_backend_memory_v1 kv_cache_bytes, mf_backend_memory_v1 block_tables_i32,
                 mf_backend_memory_v1 context_lens_i32, mf_backend_memory_v1 out_f32,
                 mf_backend_memory_v1 sinks_f32, std::uint32_t batch_size,
                 std::uint32_t num_heads, std::uint32_t default_seq_kv, std::uint32_t block_size,
                 std::uint32_t block_table_stride, std::uint32_t token_stride_bytes,
                 std::uint32_t kpe_offset_bytes, float sm_scale, std::uint32_t kv_format,
                 mf_backend_event_v1 ev = 0U) noexcept;

  // 6) DeepSelect Single-Pass Exact Multi-Radix Sparse Top-K (arbitrary N & k, zero-sort SORT_BY_INDEX)
  [[nodiscard]] mf_backend_status_v1
  deep_select_topk_f32(mf_backend_memory_v1 src_f32, mf_backend_memory_v1 dst_idx_i32,
                       mf_backend_memory_v1 dst_vals_f32, std::uint32_t rows, std::uint32_t cols,
                       std::uint32_t k, std::uint32_t src_stride_elems,
                       std::uint32_t dst_stride_elems, std::uint32_t flags = 1U,
                       mf_backend_event_v1 ev = 0U) noexcept;

  // 7) Complete MoE Pipeline: Top-K Router, Token Permute, Quantized Balanced GEMM, Unpermute Combine
  static constexpr std::uint32_t kMoeQuantFp8E4M3 = 0U;
  static constexpr std::uint32_t kMoeQuantMxfp4 = 1U;

  [[nodiscard]] mf_backend_status_v1
  moe_topk_router_f32(mf_backend_memory_v1 logits_f32, mf_backend_memory_v1 correction_bias_f32,
                      mf_backend_memory_v1 topk_ids_i32, mf_backend_memory_v1 topk_weights_f32,
                      mf_backend_memory_v1 expert_counts_u32, std::uint32_t num_tokens,
                      std::uint32_t num_experts, std::uint32_t top_k, std::uint32_t flags,
                      float routed_scaling_factor = 1.0F, mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1
  moe_permute_tokens(mf_backend_memory_v1 topk_ids_i32, mf_backend_memory_v1 topk_weights_f32,
                     mf_backend_memory_v1 expert_offsets_u32,
                     mf_backend_memory_v1 token_indices_u32, mf_backend_memory_v1 perm_weights_f32,
                     mf_backend_memory_v1 scatter_map_u32, std::uint32_t num_tokens,
                     std::uint32_t num_experts, std::uint32_t top_k,
                     mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1
  moe_grouped_gemm_quant(mf_backend_memory_v1 a_f16, mf_backend_memory_v1 b_experts_quant,
                         mf_backend_memory_v1 b_scales, mf_backend_memory_v1 out_f32,
                         mf_backend_memory_v1 expert_offsets_u32,
                         mf_backend_memory_v1 token_indices_u32,
                         mf_backend_memory_v1 token_weights_f32,
                         mf_backend_memory_v1 task_table_uvec2, std::uint32_t num_experts,
                         std::uint32_t max_tokens_per_expert, std::uint32_t num_tasks,
                         std::uint32_t n, std::uint32_t k, std::uint32_t quant_format,
                         mf_backend_event_v1 ev = 0U) noexcept;

  [[nodiscard]] mf_backend_status_v1
  moe_unpermute_combine_f32(mf_backend_memory_v1 expert_out_f32,
                            mf_backend_memory_v1 scatter_map_u32,
                            mf_backend_memory_v1 weights_f32,
                            mf_backend_memory_v1 shared_out_f32, mf_backend_memory_v1 dst_f32,
                            std::uint32_t num_tokens, std::uint32_t hidden, std::uint32_t top_k,
                            mf_backend_event_v1 ev = 0U) noexcept;

  // 8) Certified Fast FP8 E4M3FN SwiGLU Activation & Quantization (with tie-boundary IEEE guard)
  [[nodiscard]] mf_backend_status_v1
  swiglu_to_fp8_certified(mf_backend_memory_v1 gate_f32, mf_backend_memory_v1 up_f32,
                          mf_backend_memory_v1 dst_fp8_u8, mf_backend_memory_v1 dst_scales,
                          mf_backend_memory_v1 cert_fallback_count_u32, std::uint32_t rows,
                          std::uint32_t cols, std::uint32_t flags = 0U,
                          mf_backend_event_v1 ev = 0U) noexcept;

  // Route C: Zero-Copy Bitmask Structured Output, GPU-Native Resilient AllReduce, & Engram Prefetch
  [[nodiscard]] mf_backend_status_v1
  apply_vocab_bitmask_f32(mf_backend_memory_v1 logits_f32, mf_backend_memory_v1 bitmask_u32,
                          mf_backend_memory_v1 row_mask_u32, std::uint32_t batch_size,
                          std::uint32_t vocab_size, std::uint32_t logits_stride_elems,
                          std::uint32_t bitmask_stride_words,
                          mf_backend_event_v1 ev = 0U) noexcept;

  static constexpr std::uint32_t kAllReduceSum = 0U;
  static constexpr std::uint32_t kAllReduceMax = 1U;
  static constexpr std::uint32_t kAllReduceMin = 2U;
  static constexpr std::uint32_t kAllReduceAvg = 3U;

  [[nodiscard]] mf_backend_status_v1
  collective_allreduce_f32(mf_backend_memory_v1 peer_ptrs_u64, mf_backend_memory_v1 dst_f32,
                           mf_backend_memory_v1 sync_word_u32,
                           mf_backend_memory_v1 error_status_u32, std::uint32_t n_elems,
                           std::uint32_t num_ranks, std::uint32_t op_kind = kAllReduceSum,
                           std::uint32_t epoch_tag = 1U, mf_backend_event_v1 ev = 0U) noexcept;

  // Engram / Offloaded-KV Async Transfer-Queue Prefetch:
  // Schedules a non-blocking DMA copy on `transfer_queue` signalling `ready_event`, then enqueues
  // a GPU-side queue wait on this dispatcher's compute queue so compute overlaps with PCIe/DMA!
  [[nodiscard]] mf_backend_status_v1
  prefetch_async(mf_backend_queue_v1 transfer_queue, mf_backend_memory_v1 dst_dev,
                 std::uint64_t dst_offset, mf_backend_memory_v1 src_host_or_dev,
                 std::uint64_t src_offset, std::uint64_t size_bytes,
                 mf_backend_event_v1 ready_event) noexcept;

  [[nodiscard]] mf_backend_status_v1 flush() noexcept;
  [[nodiscard]] mf_backend_status_v1
  synchronize(std::uint64_t timeout_ns = UINT64_C(10000000000)) noexcept;

private:
  [[nodiscard]] mf_backend_status_v1 get_or_load_module(std::string_view kernel_name,
                                                        mf_backend_module_v1& out_mod) noexcept;
  [[nodiscard]] mf_backend_status_v1
  get_or_load_module_spec(std::string_view kernel_name,
                          std::span<const SpecConstEntry> spec_consts,
                          mf_backend_module_v1& out_mod) noexcept;

  const mf_backend_api_v1* api_ = nullptr;
  const mf_backend_vulkan_uni_ext_v1* uni_ext_ = nullptr;
  mf_backend_instance_v1 instance_ = 0U;
  std::uint32_t device_index_ = 0U;
  mf_backend_context_v1 context_ = 0U;
  mf_backend_queue_v1 queue_ = 0U;
  mf_backend_vulkan_uni_device_caps_v1 caps_{};
  std::unordered_map<std::string, mf_backend_module_v1> modules_;
};

// Registers TargetBackend::Vulkan GEMM and FlashAttention executors into OperatorRegistry.
void register_vulkan_uni_operators();

} // namespace metaflux::compute::vulkan_uni
