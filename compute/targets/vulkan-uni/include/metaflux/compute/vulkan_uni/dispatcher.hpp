#pragma once

#include "metaflux/backend/api.h"
#include "metaflux/operators/registry.hpp"

#include <cstdint>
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

  [[nodiscard]] mf_backend_status_v1 flush() noexcept;
  [[nodiscard]] mf_backend_status_v1
  synchronize(std::uint64_t timeout_ns = UINT64_C(10000000000)) noexcept;

private:
  [[nodiscard]] mf_backend_status_v1 get_or_load_module(std::string_view kernel_name,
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
