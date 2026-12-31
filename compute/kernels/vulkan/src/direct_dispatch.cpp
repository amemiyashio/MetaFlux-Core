#include "metaflux/compute/kernels/vulkan/direct_dispatch.h"

#include "metaflux/contracts/hal/api.h"
#include "metaflux/compute/hw_cost_model.h"
#include "metaflux/compute/kernels/vulkan/mfspv2_spec.hpp"
#include "metaflux/compute/kernels/vulkan/spirv_kernels_blob.hpp"
#include "metaflux/contracts/operator/attention.h"
#include "metaflux/contracts/operator/compute.h"
#include "metaflux/hal/gpu/vulkan.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <pthread.h>
#include <shared_mutex>
#include <string_view>
#include <thread>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace {

constexpr std::uint64_t kSyncTimeoutNs = UINT64_C(30000000000);
constexpr std::size_t kHostCachedThresholdBytes = 512ULL * 1024ULL * 1024ULL;
constexpr std::size_t kMaxSingleBufferBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kHostImportAlign = 4096ULL;

enum ShaderId : std::uint32_t {
  SH_CAST_F32_TO_F16 = 0,
  SH_RMSNORM_F32,
  SH_ELEMENTWISE_F32,
  SH_ROPE_TABLE_F32,
  SH_ROPE_NEOX_F32,
  SH_ROPE_NEOX_KV,
  SH_KV_SET_ROWS,
  SH_GET_ROWS,
  SH_GEMM_W4A16_COOPMAT128_N128,
  SH_GEMM_W4A16_COOPMAT64_N128,
  SH_GEMM_W4A16_COOPMAT64_N64,
  SH_GEMM_W4A16_COOPMAT32_N128,
  SH_GEMM_W4A16_COOPMAT32_N64,
  SH_GEMM_W4A16_COOPMAT16_N128,
  SH_GEMM_W4A16_COOPMAT16_N64,
  SH_GEMM_W4A16_COOPMAT128_QKV,
  SH_GEMM_W4A16_COOPMAT64_QKV,
  SH_GEMM_W4A16_COOPMAT32_QKV,
  SH_GEMM_W4A16_COOPMAT16_QKV,
  SH_FFN_W4A16_COOPMAT128_128_SWIGLU,
  SH_FFN_W4A16_COOPMAT128_64_SWIGLU,
  SH_FFN_W4A16_COOPMAT64_SWIGLU,
  SH_FFN_W4A16_COOPMAT32_SWIGLU,
  SH_FFN_W4A16_COOPMAT16_SWIGLU,
  SH_FFN_W4A16_COOPMAT16_64_SWIGLU,
  SH_FFN_W4A16_GEMV_M1_F16,
  SH_FFN_W4A16_GEMV_M1_F32,
  SH_FFN_W4A16_GEMV_R2_F16,
  SH_FFN_W4A16_GEMV_R2_F32,
  SH_FFN_W4A16_GEMV_R4_F16,
  SH_FFN_W4A16_GEMV_R4_F32,
  SH_GEMV_W4A16_QKV_M1_F16,
  SH_GEMV_W4A16_QKV_M1_F32,
  SH_GEMV_W4A16_QKV_R2_F16,
  SH_GEMV_W4A16_QKV_R2_F32,
  SH_GEMV_W4A16_QKV_R4_F16,
  SH_GEMV_W4A16_QKV_R4_F32,
  SH_GEMV_W4A16_M1_W4_F16,
  SH_GEMV_W4A16_M1_W4_F32,
  SH_GEMV_W4A16_M1_WG64_W4_F16,
  SH_GEMV_W4A16_M1_WG64_W4_F32,
  SH_GEMV_W4A16_M1_W8_F16,
  SH_GEMV_W4A16_M1_W8_F32,
  SH_GEMV_W4A16_ROWS2_W4_F16,
  SH_GEMV_W4A16_ROWS2_W4_F32,
  SH_GEMV_W4A16_ROWS4_W4_F16,
  SH_GEMV_W4A16_ROWS4_W4_F32,
  SH_GEMV_W4A16_ROWS2_WG128_W4_F16,
  SH_GEMV_W4A16_ROWS2_WG128_W4_F32,
  SH_GEMV_W4A16_ROWS4_WG128_W4_F16,
  SH_GEMV_W4A16_ROWS4_WG128_W4_F32,
  SH_GEMV_W4A16_ROWS_W4,
  SH_GEMV_W4A16_ROWS_W8,
  SH_SPLIT_K_REDUCE_F4,
  SH_SPLIT_K_REDUCE_SWIGLU,
  SH_SPLIT_K_REDUCE_RES_RMSNORM,
  SH_GEMM_AFFINE_U4_COOPMAT64,
  SH_GEMM_AFFINE_U4_COOPMAT32,
  SH_GEMM_AFFINE_U4_COOPMAT16,
  SH_GEMM_AFFINE_U4_COOPMAT128_F16,
  SH_GEMM_AFFINE_U4_COOPMAT64_F16,
  SH_GEMM_AFFINE_U4_COOPMAT32_F16,
  SH_GEMM_AFFINE_U4_COOPMAT16_F16,
  SH_GEMM_AFFINE_I6B_COOPMAT64,
  SH_GEMM_AFFINE_I6B_COOPMAT32,
  SH_GEMM_AFFINE_I6B_COOPMAT16,
  SH_GEMM_AFFINE_I6B_COOPMAT128_F16,
  SH_GEMM_AFFINE_I6B_COOPMAT64_F16,
  SH_GEMM_AFFINE_I6B_COOPMAT32_F16,
  SH_GEMM_AFFINE_I6B_COOPMAT16_F16,
  SH_FFN_AFFINE_U4_COOPMAT128_SWIGLU,
  SH_FFN_AFFINE_U4_COOPMAT64_SWIGLU,
  SH_FFN_AFFINE_U4_COOPMAT32_SWIGLU,
  SH_FFN_AFFINE_U4_COOPMAT16_SWIGLU,
  SH_FFN_AFFINE_U4_COOPMAT16_64_SWIGLU,
  SH_GEMV_AFFINE_M1_I8,
  SH_GEMV_AFFINE_M1_U4_OFF,
  SH_GEMV_AFFINE_M1_U4_NOOFF,
  SH_GEMV_AFFINE_M1_I6,
  SH_GEMV_AFFINE_M1_I6B,
  SH_GEMV_AFFINE_ROWS2_U4_OFF,
  SH_GEMV_AFFINE_ROWS2_U4_NOOFF,
  SH_GEMV_AFFINE_ROWS2_I6B,
  SH_GEMV_AFFINE_ROWS4_U4_OFF,
  SH_GEMV_AFFINE_ROWS4_U4_NOOFF,
  SH_GEMV_AFFINE_ROWS4_I6B,
  SH_GEMV_AFFINE_ROWS_I8,
  SH_GEMV_AFFINE_ROWS_U4_OFF,
  SH_GEMV_AFFINE_ROWS_U4_NOOFF,
  SH_GEMV_AFFINE_ROWS_I6,
  SH_GEMV_AFFINE_ROWS_I6B,
  SH_GEMV_AFFINE_ROWS16_U4_OFF,
  SH_GEMV_AFFINE_ROWS16_U4_NOOFF,
  SH_GEMV_AFFINE_ROWS16_I6B,
  SH_ATTN_MASK_RANGES_F16,
  SH_FLASH_ATTN_GQA128,
  SH_FLASH_ATTN_GQA64,
  SH_FLASH_ATTN_GQA128_COOPMAT,
  SH_FLASH_ATTN_GQA128_COOPMAT_Q8K_Q4V,
  SH_FLASH_ATTN_GQA128_COOPMAT_Q8K_Q4V_FWHT64,
  SH_FLASH_ATTN_GQA128_COOPMAT_SPARSE_Q8K_Q4V_FWHT64,
  SH_FLASH_ATTN_GQA128_COOPMAT_SPARSE_Q8K_Q4V_FWHT64_SINGLE,
  SH_FLASH_ATTN_GQA128_COOPMAT128,
  SH_FLASH_ATTN_GQA128_COOPMAT128_Q8K_Q4V,
  SH_FLASH_ATTN_GQA128_COOPMAT128_Q8K_Q4V_FWHT64,
  SH_FLASH_ATTN_GQA128_COOPMAT128_SPARSE_Q8K_Q4V_FWHT64,
  SH_FLASH_ATTN_GQA128_SPLIT,
  SH_FLASH_ATTN_GQA128_SPARSE,
  SH_FLASH_ATTN_GQA128_SPARSE_WMMA,
  SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V,
  SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V_DIRECT_FWHT64,
  SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V_DIRECT,
  SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V_PAGED,
  SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V_PAGED_DIRECT,
  SH_FLASH_ATTN_GQA128_SPARSE_WMMA_F16_PAGED,
  SH_KV_SPARSE_SCORE_F16,
  SH_KV_SPARSE_SCORE_TOPK,
  SH_KV_SPARSE_SCORE_TOPK_2048,
  SH_DEEP_SELECT_TOPK_F32,
  SH_FLASH_ATTN_GQA128_COMBINE,
  SH_FLASH_ATTN_GENERIC,
  SH_TOP_K_F32,
  SH_ARGSORT_F32,
  SH_ARGMAX_F32,
  SH_FILL_F32,
  SH_PAD_F32_2D,
  SH_GEMM_F32_SMALL,
  SH_GEMM_F32_SMALL_T32,
  SH_GEMM_F16_WMMA_64,
  SH_GEMM_F16_WMMA_128,
  SH_GEMM_F16_WMMA_KV_64,
  SH_GEMM_F16_WMMA_KV_128,
  SH_GEMM_F32_SMALL_KV,
  SH_ROPE_GEMM_F32_SMALL_32,
  SH_ROPE_GEMM_F32_SMALL_128,
  SH_ROPE_GEMM_F32_SMALL_128_BM8,
  SH_ROPE_GEMM_F16_WMMA,
  SH_ROPE_GEMM_F16_WMMA_BM16,
  SH_ROPE_GEMM_F16_WMMA_KV,
  SH_ROPE_FWHT128,
  SH_ROPE_FWHT128_KV,
  SH_FWHT64,
  SH_FWHT128,
  SH_FWHT64_KV,
  SH_FWHT128_KV,
  SH_MUL_MAT_ID_F16,
  SH_MUL_MAT_ID_F32,
  SH_MUL_MAT_ID_Q8_0,
  SH_MUL_MAT_ID_Q4_0,
  SH_MUL_MAT_ID_Q4_K,
  SH_MUL_MAT_ID_Q6_K,
  SH_SAMPLE_FIXED_F32,
  SH_REJECTION_SAMPLE_F32,
  SH_PACK_Q4K_W4,
  SH_PACK_Q6K_W4,
  SH_PACK_Q4K_AFFINE_U4,
  SH_PACK_Q6K_AFFINE_I6B,
  SH_GEMM_COOPMAT_FP16,
  SH_COUNT
};

struct ShaderSpec {
  const char* name;
  const char* template_name;
  std::uint32_t push_bytes;
  std::uint32_t spec_count;
  std::array<metaflux::compute::vulkan_uni::SpecConstEntry, 4> spec_consts;
};

constexpr ShaderSpec make_shader_spec(const char* name, std::uint32_t push_bytes) noexcept {
  return ShaderSpec{name, name, push_bytes, 0U, {}};
}

constexpr ShaderSpec
make_spec_shader(const char* label, const char* tmpl, std::uint32_t push_bytes,
                 std::uint32_t spec_count,
                 std::array<metaflux::compute::vulkan_uni::SpecConstEntry, 4> specs) noexcept {
  return ShaderSpec{label, tmpl, push_bytes, spec_count, specs};
}

constexpr std::array<ShaderSpec, SH_COUNT> kShaderSpecs = {{
    make_shader_spec("ggml_cast_f32_to_f16", 24U),
    make_shader_spec("ggml_rmsnorm_f32", 60U),
    make_shader_spec("ggml_elementwise_f32", 40U),
    make_shader_spec("ggml_rope_table_f32", 48U),
    make_shader_spec("ggml_rope_neox_f32", 40U),
    make_shader_spec("ggml_rope_neox_kv", 64U),
    make_shader_spec("ggml_kv_set_rows", 56U),
    make_shader_spec("ggml_get_rows", 56U),
    // W4A16 CoopMat: single SPIR-V template specialized over BM in {16,32,64,128} x BN in {64,128}.
    make_spec_shader("ggml_gemm_w4a16_coopmat_128x128", "ggml_gemm_w4a16_coopmat", 56U, 4U,
                     {{{0U, 128U}, {1U, 128U}, {2U, 1U}, {3U, 0U}}}),
    make_spec_shader("ggml_gemm_w4a16_coopmat_64x128", "ggml_gemm_w4a16_coopmat", 56U, 4U,
                     {{{0U, 64U}, {1U, 128U}, {2U, 1U}, {3U, 0U}}}),
    make_spec_shader("ggml_gemm_w4a16_coopmat_64x64", "ggml_gemm_w4a16_coopmat", 56U, 4U,
                     {{{0U, 64U}, {1U, 64U}, {2U, 1U}, {3U, 0U}}}),
    make_spec_shader("ggml_gemm_w4a16_coopmat_32x128", "ggml_gemm_w4a16_coopmat", 56U, 4U,
                     {{{0U, 32U}, {1U, 128U}, {2U, 1U}, {3U, 0U}}}),
    make_spec_shader("ggml_gemm_w4a16_coopmat_32x64", "ggml_gemm_w4a16_coopmat", 56U, 4U,
                     {{{0U, 32U}, {1U, 64U}, {2U, 1U}, {3U, 0U}}}),
    make_spec_shader("ggml_gemm_w4a16_coopmat_16x128", "ggml_gemm_w4a16_coopmat", 56U, 4U,
                     {{{0U, 16U}, {1U, 128U}, {2U, 1U}, {3U, 0U}}}),
    make_spec_shader("ggml_gemm_w4a16_coopmat_16x64", "ggml_gemm_w4a16_coopmat", 56U, 4U,
                     {{{0U, 16U}, {1U, 64U}, {2U, 2U}, {3U, 0U}}}),
    // Fused Multi-Projection Q+K+V W4A16 CoopMat (BN=128, split_k=1, direct bias fusion).
    make_spec_shader("ggml_gemm_w4a16_coopmat128_qkv", "ggml_gemm_w4a16_coopmat_qkv", 128U, 3U,
                     {{{0U, 128U}, {1U, 0U}, {2U, 256U}, {}}}),
    make_spec_shader("ggml_gemm_w4a16_coopmat64_qkv", "ggml_gemm_w4a16_coopmat_qkv", 128U, 3U,
                     {{{0U, 64U}, {1U, 0U}, {2U, 128U}, {}}}),
    make_spec_shader("ggml_gemm_w4a16_coopmat32_qkv", "ggml_gemm_w4a16_coopmat_qkv", 128U, 3U,
                     {{{0U, 32U}, {1U, 0U}, {2U, 128U}, {}}}),
    make_spec_shader("ggml_gemm_w4a16_coopmat16_qkv", "ggml_gemm_w4a16_coopmat_qkv", 128U, 3U,
                     {{{0U, 16U}, {1U, 0U}, {2U, 128U}, {}}}),
    // Fused FFN SwiGLU CoopMat: single template specialized over BM in {16,32,64,128} x BN in {64,128}.
    make_spec_shader("ggml_ffn_w4a16_coopmat128x128_swiglu", "ggml_ffn_w4a16_coopmat_swiglu", 64U, 4U,
                     {{{0U, 128U}, {1U, 4U}, {2U, 128U}, {3U, 512U}}}),
    make_spec_shader("ggml_ffn_w4a16_coopmat128x64_swiglu", "ggml_ffn_w4a16_coopmat_swiglu", 64U, 4U,
                     {{{0U, 128U}, {1U, 0U}, {2U, 64U}, {3U, 256U}}}),
    make_spec_shader("ggml_ffn_w4a16_coopmat64_swiglu", "ggml_ffn_w4a16_coopmat_swiglu", 64U, 4U,
                     {{{0U, 64U}, {1U, 0U}, {2U, 128U}, {3U, 256U}}}),
    make_spec_shader("ggml_ffn_w4a16_coopmat32_swiglu", "ggml_ffn_w4a16_coopmat_swiglu", 64U, 4U,
                     {{{0U, 32U}, {1U, 0U}, {2U, 128U}, {3U, 256U}}}),
    make_spec_shader("ggml_ffn_w4a16_coopmat16_swiglu", "ggml_ffn_w4a16_coopmat_swiglu", 64U, 4U,
                     {{{0U, 16U}, {1U, 0U}, {2U, 128U}, {3U, 256U}}}),
    make_spec_shader("ggml_ffn_w4a16_coopmat16x64_swiglu", "ggml_ffn_w4a16_coopmat_swiglu", 64U, 4U,
                     {{{0U, 16U}, {1U, 0U}, {2U, 64U}, {3U, 128U}}}),
    // Fused M in [1, 4] zero-split-K FFN Gate+Up+SwiGLU & QKV GEMVs (specialized on rows x F16/F32 A).
    make_spec_shader("ggml_ffn_w4a16_gemv_m1_f16", "ggml_ffn_w4a16_gemv_swiglu", 64U, 2U,
                     {{{0U, 1U}, {1U, 0U}, {}, {}}}),
    make_spec_shader("ggml_ffn_w4a16_gemv_m1_f32", "ggml_ffn_w4a16_gemv_swiglu", 64U, 2U,
                     {{{0U, 1U}, {1U, 1U}, {}, {}}}),
    make_spec_shader("ggml_ffn_w4a16_gemv_r2_f16", "ggml_ffn_w4a16_gemv_swiglu", 64U, 2U,
                     {{{0U, 2U}, {1U, 0U}, {}, {}}}),
    make_spec_shader("ggml_ffn_w4a16_gemv_r2_f32", "ggml_ffn_w4a16_gemv_swiglu", 64U, 2U,
                     {{{0U, 2U}, {1U, 1U}, {}, {}}}),
    make_spec_shader("ggml_ffn_w4a16_gemv_r4_f16", "ggml_ffn_w4a16_gemv_swiglu", 64U, 2U,
                     {{{0U, 4U}, {1U, 0U}, {}, {}}}),
    make_spec_shader("ggml_ffn_w4a16_gemv_r4_f32", "ggml_ffn_w4a16_gemv_swiglu", 64U, 2U,
                     {{{0U, 4U}, {1U, 1U}, {}, {}}}),
    make_spec_shader("ggml_gemv_w4a16_qkv_m1_f16", "ggml_gemv_w4a16_qkv", 128U, 2U,
                     {{{0U, 1U}, {1U, 0U}, {}, {}}}),
    make_spec_shader("ggml_gemv_w4a16_qkv_m1_f32", "ggml_gemv_w4a16_qkv", 128U, 2U,
                     {{{0U, 1U}, {1U, 1U}, {}, {}}}),
    make_spec_shader("ggml_gemv_w4a16_qkv_r2_f16", "ggml_gemv_w4a16_qkv", 128U, 2U,
                     {{{0U, 2U}, {1U, 0U}, {}, {}}}),
    make_spec_shader("ggml_gemv_w4a16_qkv_r2_f32", "ggml_gemv_w4a16_qkv", 128U, 2U,
                     {{{0U, 2U}, {1U, 1U}, {}, {}}}),
    make_spec_shader("ggml_gemv_w4a16_qkv_r4_f16", "ggml_gemv_w4a16_qkv", 128U, 2U,
                     {{{0U, 4U}, {1U, 0U}, {}, {}}}),
    make_spec_shader("ggml_gemv_w4a16_qkv_r4_f32", "ggml_gemv_w4a16_qkv", 128U, 2U,
                     {{{0U, 4U}, {1U, 1U}, {}, {}}}),
    // W4/W8 GEMV specialized on quant width, workgroup size (64/256), & fused F32 activation cast.
    make_spec_shader("ggml_gemv_w4a16_m1_w4_f16", "ggml_gemv_w4a16_m1", 60U, 2U,
                     {{{0U, 1U}, {1U, 256U}, {}, {}}}),
    make_spec_shader("ggml_gemv_w4a16_m1_w4_f32", "ggml_gemv_w4a16_m1", 60U, 2U,
                     {{{0U, 3U}, {1U, 256U}, {}, {}}}),
    make_spec_shader("ggml_gemv_w4a16_m1_wg64_w4_f16", "ggml_gemv_w4a16_m1", 60U, 2U,
                     {{{0U, 1U}, {1U, 64U}, {}, {}}}),
    make_spec_shader("ggml_gemv_w4a16_m1_wg64_w4_f32", "ggml_gemv_w4a16_m1", 60U, 2U,
                     {{{0U, 3U}, {1U, 64U}, {}, {}}}),
    make_spec_shader("ggml_gemv_w4a16_m1_w8_f16", "ggml_gemv_w4a16_m1", 60U, 2U,
                     {{{0U, 0U}, {1U, 256U}, {}, {}}}),
    make_spec_shader("ggml_gemv_w4a16_m1_w8_f32", "ggml_gemv_w4a16_m1", 60U, 2U,
                     {{{0U, 2U}, {1U, 256U}, {}, {}}}),
    make_spec_shader("ggml_gemv_w4a16_rows2_w4_f16", "ggml_gemv_w4a16_rows", 60U, 4U,
                     {{{0U, 1U}, {1U, 2U}, {2U, 0U}, {3U, 256U}}}),
    make_spec_shader("ggml_gemv_w4a16_rows2_w4_f32", "ggml_gemv_w4a16_rows", 60U, 4U,
                     {{{0U, 1U}, {1U, 2U}, {2U, 1U}, {3U, 256U}}}),
    make_spec_shader("ggml_gemv_w4a16_rows4_w4_f16", "ggml_gemv_w4a16_rows", 60U, 4U,
                     {{{0U, 1U}, {1U, 4U}, {2U, 0U}, {3U, 256U}}}),
    make_spec_shader("ggml_gemv_w4a16_rows4_w4_f32", "ggml_gemv_w4a16_rows", 60U, 4U,
                     {{{0U, 1U}, {1U, 4U}, {2U, 1U}, {3U, 256U}}}),
    make_spec_shader("ggml_gemv_w4a16_rows2_wg128_w4_f16", "ggml_gemv_w4a16_rows", 60U, 4U,
                     {{{0U, 1U}, {1U, 2U}, {2U, 0U}, {3U, 128U}}}),
    make_spec_shader("ggml_gemv_w4a16_rows2_wg128_w4_f32", "ggml_gemv_w4a16_rows", 60U, 4U,
                     {{{0U, 1U}, {1U, 2U}, {2U, 1U}, {3U, 128U}}}),
    make_spec_shader("ggml_gemv_w4a16_rows4_wg128_w4_f16", "ggml_gemv_w4a16_rows", 60U, 4U,
                     {{{0U, 1U}, {1U, 4U}, {2U, 0U}, {3U, 128U}}}),
    make_spec_shader("ggml_gemv_w4a16_rows4_wg128_w4_f32", "ggml_gemv_w4a16_rows", 60U, 4U,
                     {{{0U, 1U}, {1U, 4U}, {2U, 1U}, {3U, 128U}}}),
    make_spec_shader("ggml_gemv_w4a16_rows_w4", "ggml_gemv_w4a16_rows", 60U, 3U,
                     {{{0U, 1U}, {1U, 8U}, {2U, 0U}, {}}}),
    make_spec_shader("ggml_gemv_w4a16_rows_w8", "ggml_gemv_w4a16_rows", 60U, 3U,
                     {{{0U, 0U}, {1U, 8U}, {2U, 0U}, {}}}),
    make_shader_spec("ggml_split_k_reduce_f4", 40U),
    make_shader_spec("ggml_split_k_reduce_swiglu", 40U),
    make_shader_spec("ggml_split_k_reduce_res_rmsnorm", 60U),
    // Affine CoopMat: single template specialized over {U4, I6B} x BM in {16,32,64} x A in {F32,F16}.
    make_spec_shader("ggml_gemm_affine_u4_coopmat64", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 1U}, {1U, 64U}, {2U, 0U}, {3U, 0U}}}),
    make_spec_shader("ggml_gemm_affine_u4_coopmat32", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 1U}, {1U, 32U}, {2U, 0U}, {3U, 0U}}}),
    make_spec_shader("ggml_gemm_affine_u4_coopmat16", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 1U}, {1U, 16U}, {2U, 0U}, {3U, 0U}}}),
    make_spec_shader("ggml_gemm_affine_u4_coopmat128_f16", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 1U}, {1U, 128U}, {2U, 0U}, {3U, 1U}}}),
    make_spec_shader("ggml_gemm_affine_u4_coopmat64_f16", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 1U}, {1U, 64U}, {2U, 0U}, {3U, 1U}}}),
    make_spec_shader("ggml_gemm_affine_u4_coopmat32_f16", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 1U}, {1U, 32U}, {2U, 0U}, {3U, 1U}}}),
    make_spec_shader("ggml_gemm_affine_u4_coopmat16_f16", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 1U}, {1U, 16U}, {2U, 0U}, {3U, 1U}}}),
    make_spec_shader("ggml_gemm_affine_i6b_coopmat64", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 3U}, {1U, 64U}, {2U, 0U}, {3U, 0U}}}),
    make_spec_shader("ggml_gemm_affine_i6b_coopmat32", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 3U}, {1U, 32U}, {2U, 0U}, {3U, 0U}}}),
    make_spec_shader("ggml_gemm_affine_i6b_coopmat16", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 3U}, {1U, 16U}, {2U, 0U}, {3U, 0U}}}),
    make_spec_shader("ggml_gemm_affine_i6b_coopmat128_f16", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 3U}, {1U, 128U}, {2U, 0U}, {3U, 1U}}}),
    make_spec_shader("ggml_gemm_affine_i6b_coopmat64_f16", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 3U}, {1U, 64U}, {2U, 0U}, {3U, 1U}}}),
    make_spec_shader("ggml_gemm_affine_i6b_coopmat32_f16", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 3U}, {1U, 32U}, {2U, 0U}, {3U, 1U}}}),
    make_spec_shader("ggml_gemm_affine_i6b_coopmat16_f16", "ggml_gemm_affine_coopmat", 56U, 4U,
                     {{{0U, 3U}, {1U, 16U}, {2U, 0U}, {3U, 1U}}}),
    // Fused Precision-Preserving Affine U4 (Q4_K) FFN Gate+Up+SwiGLU -> Direct FP16 Output.
    make_spec_shader("ggml_ffn_affine_u4_coopmat128_swiglu", "ggml_ffn_affine_u4_coopmat_swiglu", 80U, 4U,
                     {{{0U, 128U}, {1U, 4U}, {2U, 512U}, {3U, 128U}}}),
    make_spec_shader("ggml_ffn_affine_u4_coopmat64_swiglu", "ggml_ffn_affine_u4_coopmat_swiglu", 80U, 4U,
                     {{{0U, 64U}, {1U, 0U}, {2U, 256U}, {3U, 128U}}}),
    make_spec_shader("ggml_ffn_affine_u4_coopmat32_swiglu", "ggml_ffn_affine_u4_coopmat_swiglu", 80U, 4U,
                     {{{0U, 32U}, {1U, 0U}, {2U, 256U}, {3U, 128U}}}),
    make_spec_shader("ggml_ffn_affine_u4_coopmat16_swiglu", "ggml_ffn_affine_u4_coopmat_swiglu", 80U, 4U,
                     {{{0U, 16U}, {1U, 0U}, {2U, 256U}, {3U, 128U}}}),
    make_spec_shader("ggml_ffn_affine_u4_coopmat16x64_swiglu", "ggml_ffn_affine_u4_coopmat_swiglu", 80U, 4U,
                     {{{0U, 16U}, {1U, 0U}, {2U, 128U}, {3U, 64U}}}),
    // Affine GEMV specialized on quant mode & offset presence.
    make_spec_shader("ggml_gemv_affine_m1_i8", "ggml_gemv_affine_m1", 60U, 2U,
                     {{{0U, 0U}, {1U, 2U}, {}, {}}}),
    make_spec_shader("ggml_gemv_affine_m1_u4_off", "ggml_gemv_affine_m1", 60U, 2U,
                     {{{0U, 1U}, {1U, 1U}, {}, {}}}),
    make_spec_shader("ggml_gemv_affine_m1_u4_nooff", "ggml_gemv_affine_m1", 60U, 2U,
                     {{{0U, 1U}, {1U, 0U}, {}, {}}}),
    make_spec_shader("ggml_gemv_affine_m1_i6", "ggml_gemv_affine_m1", 60U, 2U,
                     {{{0U, 2U}, {1U, 0U}, {}, {}}}),
    make_spec_shader("ggml_gemv_affine_m1_i6b", "ggml_gemv_affine_m1", 60U, 2U,
                     {{{0U, 3U}, {1U, 0U}, {}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows2_u4_off", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 1U}, {1U, 1U}, {2U, 2U}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows2_u4_nooff", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 1U}, {1U, 0U}, {2U, 2U}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows2_i6b", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 3U}, {1U, 0U}, {2U, 2U}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows4_u4_off", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 1U}, {1U, 1U}, {2U, 4U}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows4_u4_nooff", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 1U}, {1U, 0U}, {2U, 4U}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows4_i6b", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 3U}, {1U, 0U}, {2U, 4U}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows_i8", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 0U}, {1U, 2U}, {2U, 8U}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows_u4_off", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 1U}, {1U, 1U}, {2U, 8U}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows_u4_nooff", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 1U}, {1U, 0U}, {2U, 8U}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows_i6", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 2U}, {1U, 0U}, {2U, 8U}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows_i6b", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 3U}, {1U, 0U}, {2U, 8U}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows16_u4_off", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 1U}, {1U, 1U}, {2U, 16U}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows16_u4_nooff", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 1U}, {1U, 0U}, {2U, 16U}, {}}}),
    make_spec_shader("ggml_gemv_affine_rows16_i6b", "ggml_gemv_affine", 60U, 3U,
                     {{{0U, 3U}, {1U, 0U}, {2U, 16U}, {}}}),
    make_shader_spec("ggml_attn_mask_ranges_f16", 40U),
    make_spec_shader("ggml_flash_attn_gqa128", "ggml_flash_attn_gqa128", 116U, 1U,
                     {{{0U, 128U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa64", "ggml_flash_attn_gqa128", 116U, 1U,
                     {{{0U, 64U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_coopmat", "ggml_flash_attn_gqa128_coopmat", 116U, 1U,
                     {{{0U, 0U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_coopmat_q8k_q4v", "ggml_flash_attn_gqa128_coopmat", 116U, 1U,
                     {{{0U, 1U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_coopmat_q8k_q4v_fwht64", "ggml_flash_attn_gqa128_coopmat", 116U, 1U,
                     {{{0U, 2U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_coopmat_sparse_q8k_q4v_fwht64", "ggml_flash_attn_gqa128_coopmat", 116U, 1U,
                     {{{0U, 3U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_coopmat_sparse_q8k_q4v_fwht64_s1", "ggml_flash_attn_gqa128_coopmat", 116U, 1U,
                     {{{0U, 4U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_coopmat128", "ggml_flash_attn_gqa128_coopmat128", 116U, 1U,
                     {{{0U, 0U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_coopmat128_q8k_q4v", "ggml_flash_attn_gqa128_coopmat128", 116U, 1U,
                     {{{0U, 1U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_coopmat128_q8k_q4v_fwht64", "ggml_flash_attn_gqa128_coopmat128", 116U, 1U,
                     {{{0U, 2U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_coopmat128_sparse_q8k_q4v_fwht64", "ggml_flash_attn_gqa128_coopmat128", 116U, 1U,
                     {{{0U, 3U}, {}, {}, {}}}),
    make_shader_spec("ggml_flash_attn_gqa128_split", 116U),
    make_shader_spec("ggml_flash_attn_gqa128_sparse", 116U),
    make_spec_shader("ggml_flash_attn_gqa128_sparse_wmma", "ggml_flash_attn_gqa128_sparse_wmma", 116U, 1U,
                     {{{0U, 0U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_sparse_wmma_q8k_q4v", "ggml_flash_attn_gqa128_sparse_wmma", 116U, 1U,
                     {{{0U, 1U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_sparse_wmma_q8k_q4v_direct_fwht64", "ggml_flash_attn_gqa128_sparse_wmma", 116U, 1U,
                     {{{0U, 2U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_sparse_wmma_q8k_q4v_direct", "ggml_flash_attn_gqa128_sparse_wmma", 116U, 1U,
                     {{{0U, 3U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_sparse_wmma_q8k_q4v_paged", "ggml_flash_attn_gqa128_sparse_wmma", 116U, 1U,
                     {{{0U, 4U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_sparse_wmma_q8k_q4v_paged_direct", "ggml_flash_attn_gqa128_sparse_wmma", 116U, 1U,
                     {{{0U, 6U}, {}, {}, {}}}),
    make_spec_shader("ggml_flash_attn_gqa128_sparse_wmma_f16_paged", "ggml_flash_attn_gqa128_sparse_wmma", 116U, 1U,
                     {{{0U, 5U}, {}, {}, {}}}),
    make_shader_spec("ggml_kv_sparse_score_f16", 104U),
    make_shader_spec("ggml_kv_sparse_score_topk", 104U),
    make_spec_shader("ggml_kv_sparse_score_topk_2048", "ggml_kv_sparse_score_topk", 104U, 1U,
                     {{{0U, 2048U}, {}, {}, {}}}),
    make_shader_spec("deep_select_topk_f32", 48U),
    make_shader_spec("ggml_flash_attn_gqa128_combine", 56U),
    make_shader_spec("ggml_flash_attn_generic", 112U),
    make_shader_spec("ggml_top_k_f32", 88U),
    make_shader_spec("ggml_argsort_f32", 48U),
    make_shader_spec("ggml_argmax_f32", 32U),
    make_shader_spec("ggml_fill_f32", 16U),
    make_shader_spec("ggml_pad_f32_2d", 56U),
    make_shader_spec("ggml_gemm_f32_small", 40U),
    make_shader_spec("ggml_gemm_f32_small_t32", 40U),
    make_spec_shader("ggml_gemm_f16_wmma_64", "ggml_gemm_f16_wmma", 64U, 2U,
                     {{{0U, 64U}, {1U, 0U}, {}, {}}}),
    make_spec_shader("ggml_gemm_f16_wmma_128", "ggml_gemm_f16_wmma", 64U, 2U,
                     {{{0U, 128U}, {1U, 0U}, {}, {}}}),
    make_spec_shader("ggml_gemm_f16_wmma_kv_64", "ggml_gemm_f16_wmma", 64U, 2U,
                     {{{0U, 64U}, {1U, 1U}, {}, {}}}),
    make_spec_shader("ggml_gemm_f16_wmma_kv_128", "ggml_gemm_f16_wmma", 64U, 2U,
                     {{{0U, 128U}, {1U, 1U}, {}, {}}}),
    make_shader_spec("ggml_gemm_f32_small_kv", 64U),
    make_spec_shader("ggml_rope_gemm_f32_small_32", "ggml_rope_gemm_f32_small", 80U, 2U,
                     {{{0U, 1U}, {1U, 4U}, {}, {}}}),
    make_spec_shader("ggml_rope_gemm_f32_small_128", "ggml_rope_gemm_f32_small", 80U, 2U,
                     {{{0U, 4U}, {1U, 4U}, {}, {}}}),
    make_spec_shader("ggml_rope_gemm_f32_small_128_bm8", "ggml_rope_gemm_f32_small", 80U, 2U,
                     {{{0U, 4U}, {1U, 2U}, {}, {}}}),
    make_spec_shader("ggml_rope_gemm_f16_wmma", "ggml_rope_gemm_f16_wmma", 80U, 2U,
                     {{{0U, 0U}, {1U, 32U}, {}, {}}}),
    make_spec_shader("ggml_rope_gemm_f16_wmma_bm16", "ggml_rope_gemm_f16_wmma", 80U, 2U,
                     {{{0U, 0U}, {1U, 16U}, {}, {}}}),
    make_spec_shader("ggml_rope_gemm_f16_wmma_kv", "ggml_rope_gemm_f16_wmma", 80U, 2U,
                     {{{0U, 1U}, {1U, 32U}, {}, {}}}),
    make_spec_shader("ggml_rope_fwht128", "ggml_rope_fwht128", 80U, 1U,
                     {{{0U, 0U}, {}, {}, {}}}),
    make_spec_shader("ggml_rope_fwht128_kv", "ggml_rope_fwht128", 80U, 1U,
                     {{{0U, 1U}, {}, {}, {}}}),
    make_spec_shader("ggml_fwht64", "ggml_fwht_kv", 64U, 2U,
                     {{{0U, 64U}, {1U, 0U}, {}, {}}}),
    make_spec_shader("ggml_fwht128", "ggml_fwht_kv", 64U, 2U,
                     {{{0U, 128U}, {1U, 0U}, {}, {}}}),
    make_spec_shader("ggml_fwht64_kv", "ggml_fwht_kv", 64U, 2U,
                     {{{0U, 64U}, {1U, 1U}, {}, {}}}),
    make_spec_shader("ggml_fwht128_kv", "ggml_fwht_kv", 64U, 2U,
                     {{{0U, 128U}, {1U, 1U}, {}, {}}}),
    make_spec_shader("ggml_mul_mat_id_f16", "ggml_mul_mat_id_f16", 128U, 1U,
                     {{{0U, 0U}, {}, {}, {}}}),
    make_spec_shader("ggml_mul_mat_id_f32", "ggml_mul_mat_id_f16", 128U, 1U,
                     {{{0U, 1U}, {}, {}, {}}}),
    make_spec_shader("ggml_mul_mat_id_q8_0", "ggml_mul_mat_id_f16", 128U, 1U,
                     {{{0U, 2U}, {}, {}, {}}}),
    make_spec_shader("ggml_mul_mat_id_q4_0", "ggml_mul_mat_id_f16", 128U, 1U,
                     {{{0U, 3U}, {}, {}, {}}}),
    make_spec_shader("ggml_mul_mat_id_q4_k", "ggml_mul_mat_id_f16", 128U, 1U,
                     {{{0U, 4U}, {}, {}, {}}}),
    make_spec_shader("ggml_mul_mat_id_q6_k", "ggml_mul_mat_id_f16", 128U, 1U,
                     {{{0U, 5U}, {}, {}, {}}}),
    make_shader_spec("ggml_sample_fixed_f32", 64U),
    make_shader_spec("ggml_rejection_sample_f32", 72U),
    make_spec_shader("ggml_pack_q4k_w4", "ggml_pack_weights", 48U, 1U,
                     {{{0U, 0U}, {}, {}, {}}}),
    make_spec_shader("ggml_pack_q6k_w4", "ggml_pack_weights", 48U, 1U,
                     {{{0U, 1U}, {}, {}, {}}}),
    make_spec_shader("ggml_pack_q4k_affine_u4", "ggml_pack_weights", 48U, 1U,
                     {{{0U, 2U}, {}, {}, {}}}),
    make_spec_shader("ggml_pack_q6k_affine_i6b", "ggml_pack_weights", 48U, 1U,
                     {{{0U, 3U}, {}, {}, {}}}),
    make_shader_spec("gemm_coopmat_fp16", 56U),
}};

// Exact std430 push-constant layouts matching the validated SPIR-V shaders.
struct alignas(8) PcCastF32ToF16 {
  std::uint64_t dst, src;
  std::uint32_t n, pad;
};
struct alignas(8) PcPackWeights {
  std::uint64_t packed_addr, scales_addr, offsets_addr, src_addr, row_stride;
  std::uint32_t k, n;
};
struct alignas(8) PcRmsNormF32 {
  std::uint64_t y_addr, res_out_addr, x_addr, res_in_addr, gamma_addr;
  std::uint32_t rows, hidden;
  float eps;
  std::uint32_t flags, pad;
};
struct alignas(8) PcElementwiseF32 {
  std::uint64_t c_addr, a_addr, b_addr;
  std::uint32_t n, bn, rows, mode;
};
struct alignas(8) PcRopeTableF32 {
  std::uint64_t table_addr, positions_addr;
  std::uint32_t tokens, dims;
  float freq_base, freq_scale, attn_factor, ext_factor;
  float corr_low, corr_high;
};
struct alignas(8) PcRopeNeoxF32 {
  std::uint64_t dst_addr, src_addr, table_addr;
  std::uint32_t n_tokens, n_head, head_dim, n_dims;
};
struct alignas(8) PcRopeNeoxKv {
  std::uint64_t dst_kv_addr, src_addr, table_addr, indices_addr, dst_stride;
  std::uint32_t n_tokens, n_head, head_dim, n_dims, dst_rows, kv_fmt;
};
struct alignas(8) PcKvSetRows {
  std::uint64_t dst_addr, src_addr, indices_addr, src_stride, dst_stride;
  std::uint32_t columns, rows, dst_rows, flags;
};
struct alignas(8) PcGetRows {
  std::uint64_t dst_addr, src_addr, indices_addr, src_stride, dst_stride;
  std::uint32_t columns, rows, src_rows, src_fmt;
};
struct alignas(8) PcGemmW4CoopMat {
  std::uint64_t c_addr, a_addr, b_addr, scales_addr, bias_addr;
  std::uint32_t M, N, K, split_k;
};
struct alignas(8) PcGemmW4CoopMatQkv {
  std::uint64_t a_addr;
  std::uint64_t c0_addr, b0_addr, s0_addr, bias0_addr;
  std::uint64_t c1_addr, b1_addr, s1_addr, bias1_addr;
  std::uint64_t c2_addr, b2_addr, s2_addr, bias2_addr;
  std::uint32_t M, K, N0, N1, N2, pad;
};
static_assert(sizeof(PcGemmW4CoopMatQkv) == 128U, "PcGemmW4CoopMatQkv must be 128 bytes");
static_assert(sizeof(mf_compute_matmul_qkv_request) != sizeof(mf_compute_ffn_swiglu_request),
              "mf_compute_matmul_qkv_request size collision on MF_COMPUTE_FFN");
static_assert(sizeof(mf_compute_ffn_affine_swiglu_request) != sizeof(mf_compute_ffn_swiglu_request),
              "mf_compute_ffn_affine_swiglu_request size collision with ffn_swiglu on MF_COMPUTE_FFN");
static_assert(sizeof(mf_compute_ffn_affine_swiglu_request) != sizeof(mf_compute_matmul_qkv_request),
              "mf_compute_ffn_affine_swiglu_request size collision with qkv on MF_COMPUTE_FFN");
struct alignas(8) PcFfnW4CoopMat {
  std::uint64_t c_f16_addr, a_addr, bg_addr, sg_addr, bu_addr, su_addr;
  std::uint32_t M, N, K, pad;
};
struct alignas(8) PcFfnAffineU4CoopMat {
  std::uint64_t c_f16_addr, a_addr;
  std::uint64_t bg_addr, sg_addr, og_addr;
  std::uint64_t bu_addr, su_addr, ou_addr;
  std::uint32_t M, N, K, pad;
};
static_assert(sizeof(PcFfnAffineU4CoopMat) == 80U, "PcFfnAffineU4CoopMat must be 80 bytes");
struct alignas(8) PcGemvW4Rows {
  std::uint64_t out_addr, a_addr, b_addr, scales_addr, bias_addr;
  std::uint32_t M, N, K, split_k, is_w4;
};
struct alignas(8) PcSplitKReduceF4 {
  std::uint64_t out_addr, partials_addr, bias_addr;
  std::uint32_t M, N, split_k, pad;
};
struct alignas(8) PcSplitKReduceSwiglu {
  std::uint64_t out_addr, p_gate_addr, p_up_addr;
  std::uint32_t M, N, split_k, out_f16;
};
struct alignas(8) PcSplitKReduceResRmsNorm {
  std::uint64_t y_out_addr, res_out_addr, partials_addr, res_in_addr, gamma_addr;
  std::uint32_t M, N, split_k;
  float eps;
  std::uint32_t out_f16;
};
struct alignas(8) PcGemmAffineCoopMat {
  std::uint64_t out_addr, a_addr, q_addr, scales_addr, offsets_addr;
  std::uint32_t M, N, K, split_k;
};
struct alignas(8) PcGemvAffine {
  std::uint64_t out_addr, a_addr, q_addr, scales_addr, offsets_addr;
  std::uint32_t M, N, K, split_k, mode;
};
struct alignas(8) PcAttnMaskRanges {
  std::uint64_t out_ranges_addr, mask_addr, step_params_addr;
  std::uint32_t n_q, n_kv, mask_st_t, pad;
};
struct alignas(8) PcFlashAttnGqa128 {
  std::uint64_t out_addr, q_addr, k_addr, v_addr, mask_addr, ranges_addr, step_params_addr,
      sinks_addr;
  std::uint32_t n_kv, n_head, n_head_kv, n_q;
  float scale;
  std::uint32_t q_st_t, q_st_h, kv_st_k, kv_st_g, mask_st_t, out_st_h, out_st_t, mask_pass;
};
struct alignas(8) PcFlashAttnCombine {
  std::uint64_t out_addr, scratch_addr, sinks_addr, had_addr;
  std::uint32_t n_head, n_q, num_splits, out_st_h, out_st_t, flags;
};
struct alignas(8) PcKvSparseScoreF16 {
  std::uint64_t q_addr, k_addr, ranges_addr, step_params_addr;
  std::uint64_t landmarks_addr, meta_fp_addr, scores_addr;
  std::uint32_t n_kv, n_head, n_head_kv, q_st_h, kv_st_k, kv_st_g;
  std::uint32_t max_pages, sink_pages, recent_pages, flags, n_q, q_st_t;
};
struct alignas(8) PcDeepSelectTopkF32 {
  std::uint64_t src_addr, dst_idx_addr, dst_vals_addr;
  std::uint32_t rows, cols, k, src_stride_elems, dst_stride_elems, flags;
};
struct alignas(8) PcFlashAttnGeneric {
  std::uint64_t out_addr, q_addr, k_addr, v_addr, mask_addr, step_params_addr, sinks_addr;
  std::uint32_t dv, n_kv, n_head, n_head_kv, n_q;
  float scale;
  std::uint32_t q_st_t, q_st_h, kv_st_k, kv_st_g, mask_st_t, out_st_h, out_st_t, mask_pass;
};
struct alignas(8) PcTopKF32 {
  std::uint64_t dst_idx_addr, dst_vals_addr, src_addr, bias_vals_addr, bias_idxs_addr;
  std::uint64_t src_stride, dst_idx_stride, dst_vals_stride;
  std::uint32_t cols, rows, k, n_bias, flags, pad;
};
struct alignas(8) PcArgsortF32 {
  std::uint64_t dst_idx_addr, src_addr, src_stride, dst_stride;
  std::uint32_t cols, rows, order, flags;
};
struct alignas(8) PcArgmaxF32 {
  std::uint64_t dst_addr, src_addr, src_stride;
  std::uint32_t cols, rows;
};
struct alignas(8) PcFillF32 {
  std::uint64_t dst_addr;
  std::uint32_t n;
  float value;
};
struct alignas(8) PcPadF322D {
  std::uint64_t dst_addr, src_addr, src_stride, dst_stride;
  std::uint32_t dst_ne0, dst_ne1, src_ne0, src_ne1, lp0, lp1;
};
struct alignas(8) PcGemmF32Small {
  std::uint64_t c_addr, a_addr, b_addr;
  std::uint32_t M, N, K, pad;
};
struct alignas(8) PcGemmF32SmallKv {
  std::uint64_t dst_kv_addr, a_addr, b_addr, indices_addr, dst_stride;
  std::uint32_t M, N, K, columns, dst_rows, flags;
};
struct alignas(8) PcSampleFixedF32 {
  std::uint64_t out_tokens_addr, out_logprobs_addr, probs_addr, seeds_addr, positions_addr,
      probs_stride;
  std::uint32_t vocab, rows, stream_kind, pad;
};
struct alignas(8) PcRejectionSampleF32 {
  std::uint64_t out_tokens_addr, out_accepted_addr, target_probs_addr, draft_probs_addr,
      draft_tokens_addr, seeds_addr, positions_addr, probs_stride;
  std::uint32_t vocab, rows;
};

static_assert(sizeof(PcCastF32ToF16) >= 24U);
static_assert(sizeof(PcRmsNormF32) >= 60U);
static_assert(sizeof(PcElementwiseF32) >= 40U);
static_assert(sizeof(PcRopeTableF32) >= 48U);
static_assert(sizeof(PcRopeNeoxF32) >= 40U);
static_assert(sizeof(PcRopeNeoxKv) >= 64U);
static_assert(sizeof(PcKvSetRows) >= 56U);
static_assert(sizeof(PcGetRows) >= 56U);
static_assert(sizeof(PcGemmW4CoopMat) >= 56U);
static_assert(sizeof(PcFfnW4CoopMat) >= 64U);
static_assert(sizeof(PcGemvW4Rows) >= 60U);
static_assert(sizeof(PcSplitKReduceF4) >= 40U);
static_assert(sizeof(PcSplitKReduceSwiglu) >= 40U);
static_assert(sizeof(PcSplitKReduceResRmsNorm) >= 60U);
static_assert(sizeof(PcGemmAffineCoopMat) >= 56U);
static_assert(sizeof(PcGemvAffine) >= 60U);
static_assert(sizeof(PcAttnMaskRanges) >= 40U);
static_assert(sizeof(PcFlashAttnGqa128) >= 116U);
static_assert(sizeof(PcFlashAttnCombine) >= 56U);
static_assert(sizeof(PcFlashAttnGeneric) >= 112U);
static_assert(sizeof(PcTopKF32) >= 88U);
static_assert(sizeof(PcArgsortF32) >= 48U);
static_assert(sizeof(PcArgmaxF32) >= 32U);
static_assert(sizeof(PcFillF32) >= 16U);
static_assert(sizeof(PcPadF322D) >= 56U);
static_assert(sizeof(PcGemmF32Small) >= 40U);
static_assert(sizeof(PcGemmF32SmallKv) >= 64U);

struct AllocRecord {
  std::uintptr_t host_begin = 0U;
  std::uintptr_t host_end = 0U;
  std::uint64_t va_begin = 0U;
  std::uint64_t va_end = 0U;
  mf_backend_memory_v1 mem = 0U;
  std::size_t bytes = 0U;
  bool host_cached = false;
  bool is_imported = false;
  bool sparse_tracked = false;
};

struct MruEntry {
  std::uintptr_t host_begin = 0U;
  std::uintptr_t host_end = 0U;
  std::uint64_t va_begin = 0U;
  std::uint64_t map_epoch = 0U;
};

struct VkDirectState {
  std::mutex init_mu;
  std::atomic<bool> initialized{false};
  std::atomic<bool> wedged{false};
  std::atomic<std::uint64_t> generation{0U};
  std::atomic<std::uint64_t> map_epoch{1U};

  const mf_backend_api_v1* api = nullptr;
  const mf_backend_vulkan_uni_ext_v1* uni_ext = nullptr;
  const mf_backend_power_ext_v1* power_ext = nullptr;
  mf_backend_instance_v1 instance = 0U;
  mf_backend_context_v1 context = 0U;
  mf_backend_queue_v1 queue = 0U;
  mf_backend_vulkan_uni_device_caps_v1 caps{};
  mf_hw_desc_t hw_desc{};
  std::uint32_t cu_count = 12U;
  bool coopmat_fp16 = false;
  bool supports_host_import = false;

  std::mutex module_mu;
  std::array<std::atomic<mf_backend_module_v1>, SH_COUNT> modules{};

  std::shared_mutex alloc_mu;
  std::vector<AllocRecord> allocs;
  std::vector<AllocRecord> imported;

  std::mutex d2h_mu;
  mf_backend_memory_v1 d2h_staging_mem = 0U;
  void* d2h_staging_ptr = nullptr;
  std::size_t d2h_staging_cap = 0U;

  static constexpr std::uint32_t kMaxStepParamSlots = 512U;
  static constexpr std::uint32_t kStepParamRingSlots = 16U;
  static constexpr std::uint32_t kAsyncH2dRingSlots = 16U;
  static constexpr std::size_t kAsyncH2dSlotBytes = 65536U;
  struct alignas(8) StepParamEntry {
    std::uint32_t n_kv = 0U;
    std::uint32_t mask_st_t = 0U;
  };
  std::mutex step_params_mu;
  mf_backend_memory_v1 step_params_mem = 0U;
  StepParamEntry* step_params_cpu = nullptr;
  std::uint64_t step_params_va = 0U;
  mf_backend_memory_v1 step_params_ring_mem = 0U;
  StepParamEntry* step_params_ring_cpu = nullptr;
  std::array<mf_backend_event_v1, kStepParamRingSlots> step_params_ring_events{};
  std::uint32_t step_params_ring_cursor = 0U;
  std::atomic<std::uint64_t> step_params_ring_copy_count{0U};
  std::array<StepParamEntry, kMaxStepParamSlots> last_step_params{};
  std::uint32_t last_step_params_count = 0U;

  std::mutex async_h2d_mu;
  mf_backend_memory_v1 async_h2d_ring_mem = 0U;
  std::uint8_t* async_h2d_ring_cpu = nullptr;
  std::array<mf_backend_event_v1, kAsyncH2dRingSlots> async_h2d_ring_events{};
  std::uint32_t async_h2d_ring_cursor = 0U;

  std::mutex event_marker_mu;
  mf_backend_memory_v1 event_marker_mem = 0U;

  std::atomic<std::uint64_t> queued_count{0U};
  std::atomic<std::uint64_t> flush_count{0U};
  std::atomic<bool> has_pending{false};
  std::atomic<std::uint64_t> graph_epoch{0U};
  std::atomic<std::uint64_t> wait_ns{0U};
  std::atomic<std::uint64_t> transfer_ns{0U};
  bool profile_enabled = false;
  const mf_backend_profiling_ext_v1* prof_ext = nullptr;
  bool gpu_profile_enabled = false;
  std::uint32_t gpu_profile_stride = 1U;
  std::atomic<std::uint64_t> gpu_profile_seq{0U};
  std::array<std::atomic<std::uint64_t>, SH_COUNT> prof_calls{};
  std::array<std::atomic<std::uint64_t>, SH_COUNT> prof_ns{};
  std::array<std::atomic<std::uint64_t>, SH_COUNT> gpu_prof_calls{};
  std::array<std::atomic<std::uint64_t>, SH_COUNT> gpu_prof_ns{};

  VkDirectState() {
    for (auto& m : modules) {
      m.store(0U, std::memory_order_relaxed);
    }
  }

  ~VkDirectState() {
    if (!initialized.load(std::memory_order_acquire) || api == nullptr || instance == 0U) {
      return;
    }
    if (queue != 0U && api->synchronize_queue != nullptr) {
      (void)api->synchronize_queue(instance, queue, kSyncTimeoutNs);
    }
    if (d2h_staging_mem != 0U && api->free_memory != nullptr) {
      api->free_memory(instance, d2h_staging_mem);
      d2h_staging_mem = 0U;
    }
    if (step_params_mem != 0U && api->free_memory != nullptr) {
      api->free_memory(instance, step_params_mem);
      step_params_mem = 0U;
      step_params_cpu = nullptr;
      step_params_va = 0U;
    }
    if (step_params_ring_mem != 0U && api->free_memory != nullptr) {
      api->free_memory(instance, step_params_ring_mem);
      step_params_ring_mem = 0U;
      step_params_ring_cpu = nullptr;
    }
    if (async_h2d_ring_mem != 0U && api->free_memory != nullptr) {
      api->free_memory(instance, async_h2d_ring_mem);
      async_h2d_ring_mem = 0U;
      async_h2d_ring_cpu = nullptr;
    }
    if (event_marker_mem != 0U && api->free_memory != nullptr) {
      api->free_memory(instance, event_marker_mem);
      event_marker_mem = 0U;
    }
    if (api->destroy_event != nullptr) {
      for (auto& ev : step_params_ring_events) {
        if (ev != 0U) {
          api->destroy_event(instance, ev);
          ev = 0U;
        }
      }
      for (auto& ev : async_h2d_ring_events) {
        if (ev != 0U) {
          api->destroy_event(instance, ev);
          ev = 0U;
        }
      }
    }
    if (api->free_memory != nullptr) {
      for (const auto& r : imported) {
        if (r.mem != 0U) {
          api->free_memory(instance, r.mem);
        }
      }
      for (const auto& r : allocs) {
        if (r.mem != 0U) {
          api->free_memory(instance, r.mem);
        }
      }
    }
    imported.clear();
    allocs.clear();
    if (api->unload_module != nullptr) {
      for (auto& m : modules) {
        const mf_backend_module_v1 mod = m.exchange(0U, std::memory_order_relaxed);
        if (mod != 0U) {
          api->unload_module(instance, mod);
        }
      }
    }
    if (queue != 0U && api->destroy_queue != nullptr) {
      api->destroy_queue(instance, queue);
    }
    if (context != 0U && api->destroy_context != nullptr) {
      api->destroy_context(instance, context);
    }
    if (api->destroy_instance != nullptr) {
      api->destroy_instance(instance);
    }
    instance = 0U;
    context = 0U;
    queue = 0U;
  }
};

VkDirectState& state() {
  static auto* g_state = new VkDirectState();
  return *g_state;
}

thread_local bool g_tls_graph_async = false;
thread_local bool g_tls_graph_final = false;
thread_local std::uint32_t g_tls_pending_async_kick = 0U;
thread_local bool g_tls_capturing = false;
thread_local bool g_tls_capture_aborted = false;
thread_local std::uint32_t g_tls_capture_slot = 0U;
thread_local std::uint32_t g_tls_capture_attn_idx = 0U;
thread_local std::uint32_t g_tls_capture_topk_idx = 0U;
thread_local std::uint32_t g_tls_capture_desc_cursor = 0U;
thread_local bool g_tls_forbid_sync = false;
thread_local std::array<MruEntry, 4> g_tls_mru{};
thread_local std::uint32_t g_tls_mru_cursor = 0U;

struct AttnRangesSlot {
  std::uint64_t epoch = 0U;
  std::uint64_t mask = 0U;
  std::uint32_t nq = 0U;
  std::uint32_t nkv = 0U;
  std::uint32_t st = 0U;
  bool valid = false;
};

struct AttnRangesTlsState {
  static constexpr std::uint32_t kMaxSlots = 16U;
  void* cpu = nullptr;
  std::uint64_t va = 0U;
  std::size_t slot_stride = 0U;
  std::size_t cap = 0U;
  std::uint64_t gen = 0U;
  std::uint32_t next_slot = 0U;
  std::array<AttnRangesSlot, kMaxSlots> slots{};
};

thread_local AttnRangesTlsState g_attn_ranges_tls{};

struct AttnSplitScratchTlsState {
  void* cpu = nullptr;
  std::uint64_t va = 0U;
  std::size_t cap = 0U;
  std::uint64_t gen = 0U;
};

thread_local AttnSplitScratchTlsState g_attn_split_scratch_tls{};

struct MatmulTlsState {
  void* a_cpu = nullptr;
  std::uint64_t a_va = 0U;
  std::size_t a_cap = 0U;
  void* a_alt_cpu = nullptr;
  std::uint64_t a_alt_va = 0U;
  std::size_t a_alt_cap = 0U;
  void* partials_cpu = nullptr;
  std::uint64_t partials_va = 0U;
  std::size_t partials_cap = 0U;

  std::uint64_t scratch_gen = 0U;
  std::uint64_t saved_version = 0U;
  std::uint64_t saved_gen = 0U;
  std::uint64_t saved_source = 0U;
  std::uint32_t saved_m = 0U;
  std::uint32_t saved_k = 0U;
  bool saved_cast_valid = false;
  std::uint64_t saved_out_va[4] = {};
  std::size_t saved_out_bytes[4] = {};
  std::uint32_t saved_out_count = 0U;
  std::uint32_t partials_slot = 0U;
  std::size_t partials_slot_stride = 0U;
};

thread_local MatmulTlsState g_mm_tls{};

inline std::uint32_t div_ceil(std::uint32_t n, std::uint32_t d) noexcept {
  return (n + d - 1U) / d;
}

inline std::uint64_t now_ns() noexcept {
  using Clock = std::chrono::steady_clock;
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
          .count());
}

inline double now_seconds() noexcept {
  return static_cast<double>(now_ns()) * 1e-9;
}

inline float f16_bits_to_f32(std::uint16_t bits) noexcept {
  _Float16 h;
  std::memcpy(&h, &bits, sizeof(h));
  return static_cast<float>(h);
}

inline std::uint16_t f32_to_f16_bits(float v) noexcept {
  const _Float16 h = static_cast<_Float16>(v);
  std::uint16_t bits = 0U;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

inline bool w4_scale(const float* values, std::size_t count, float* scale) noexcept {
  float maximum = 0.0f;
  for (std::size_t i = 0U; i < count; ++i) {
    if (!std::isfinite(values[i])) {
      return false;
    }
    maximum = std::fmax(maximum, std::fabs(values[i]));
  }
  *scale = (maximum == 0.0f) ? 1.0f : std::fmin(std::fmax(maximum / 7.0f, 6e-8f), 65504.0f);
  return true;
}

inline long w4_quantize(float value, float scale) noexcept {
  return static_cast<long>(std::rintf(std::fmin(std::fmax(value / scale, -8.0f), 7.0f)));
}

bool ensure_initialized() noexcept {
  auto& s = state();
  if (s.initialized.load(std::memory_order_acquire)) {
    return !s.wedged.load(std::memory_order_acquire);
  }
  return mf_vk_direct_init() == 0;
}

mf_backend_module_v1 get_shader_module(ShaderId id) noexcept {
  auto& s = state();
  if (id >= SH_COUNT || !ensure_initialized()) {
    return 0U;
  }
  mf_backend_module_v1 mod = s.modules[id].load(std::memory_order_acquire);
  if (mod != 0U) {
    return mod;
  }
  std::lock_guard lock(s.module_mu);
  mod = s.modules[id].load(std::memory_order_relaxed);
  if (mod != 0U) {
    return mod;
  }
  const auto& spec = kShaderSpecs[id];
  const auto blob = metaflux::compute::vulkan_uni::find_embedded_kernel(spec.template_name);
  if (blob.empty()) {
    std::fprintf(stderr, "MetaFlux Vulkan-Uni: missing embedded kernel '%s' (template '%s')\n",
                 spec.name, spec.template_name);
    return 0U;
  }
  const std::uint8_t* load_ptr = blob.data();
  std::size_t load_size = blob.size();
  std::vector<std::uint8_t> stamped;
  if (spec.spec_count > 0U) {
    if (!metaflux::compute::vulkan_uni::stamp_mfspv2_spec_consts(
            blob, std::span(spec.spec_consts.data(), spec.spec_count), stamped)) {
      std::fprintf(stderr, "MetaFlux Vulkan-Uni: failed to stamp SpecConsts for '%s'\n", spec.name);
      return 0U;
    }
    load_ptr = stamped.data();
    load_size = stamped.size();
  }
  const mf_backend_status_v1 st = s.api->load_module(s.instance, 0U, load_ptr, load_size, &mod);
  if (st != MF_BACKEND_SUCCESS || mod == 0U) {
    std::fprintf(stderr, "MetaFlux Vulkan-Uni: failed to load kernel '%s' (status=%d)\n",
                 spec.name, static_cast<int>(st));
    return 0U;
  }
  s.modules[id].store(mod, std::memory_order_release);
  return mod;
}

bool submit_shader(ShaderId id, const void* push_bytes, std::uint32_t push_size,
                   std::uint32_t gx, std::uint32_t gy, std::uint32_t gz,
                   bool no_barrier = false, bool is_tail_op = true,
                   bool kick_async = false) noexcept {
  auto& s = state();
  if (gx == 0U || gy == 0U || gz == 0U) {
    return true;
  }
  const mf_backend_module_v1 mod = get_shader_module(id);
  if (mod == 0U) {
    return false;
  }
  const std::uint32_t exact_push = kShaderSpecs[id].push_bytes;
  if (push_size < exact_push) {
    return false;
  }
  if (g_tls_capturing && g_tls_capture_aborted) {
    return false;
  }
  std::uint32_t flags = 0U;
  if (no_barrier && g_tls_graph_async) {
    flags |= MF_VULKAN_UNI_DISPATCH_NO_BARRIER;
  }
  const bool flush_host = !g_tls_capturing && is_tail_op && (!g_tls_graph_async || g_tls_graph_final);
  bool flush_gpu_only = false;
  if (!g_tls_capturing && is_tail_op && !flush_host) {
    if (kick_async) {
      // Defer the GPU-only async kick by one tail op (so Layer L's Attention + Combine +
      // O_proj/res_rmsnorm ~170 us submit together in one CS instead of kicking a 30 us
      // Attention-only CS that starves the GPU while CPU records O_proj + FFN + Layer L+1 QKV).
      g_tls_pending_async_kick = 1U;
    } else if (g_tls_pending_async_kick > 0U) {
      if (--g_tls_pending_async_kick == 0U) {
        flush_gpu_only = true;
      }
    }
  }
  if (flush_host) {
    flags |= MF_VULKAN_UNI_DISPATCH_FLUSH_NOW;
    g_tls_graph_final = false;
    g_tls_pending_async_kick = 0U;
  } else if (flush_gpu_only) {
    flags |= MF_VULKAN_UNI_DISPATCH_FLUSH_ASYNC;
  }
  const bool prof = !g_tls_capturing && s.profile_enabled;
  if (prof) {
    flags |= MF_VULKAN_UNI_DISPATCH_FLUSH_NOW;
  }
  const bool gpu_prof = s.gpu_profile_enabled && s.prof_ext != nullptr &&
                        ((s.gpu_profile_stride <= 1U) ||
                         ((s.gpu_profile_seq.fetch_add(1U, std::memory_order_relaxed) %
                           s.gpu_profile_stride) == 0U));
  if (gpu_prof) {
    (void)s.prof_ext->queue_begin_scope(s.instance, s.queue, static_cast<std::uint32_t>(id));
  }
  const std::uint64_t pt0 = prof ? now_ns() : 0U;
  const mf_backend_status_v1 st =
      s.uni_ext->submit_raw_bda(s.instance, s.queue, mod, push_bytes, exact_push, gx, gy, gz, flags);
  if (gpu_prof && st == MF_BACKEND_SUCCESS) {
    (void)s.prof_ext->queue_end_scope(s.instance, s.queue, static_cast<std::uint32_t>(id));
  }
  if (st != MF_BACKEND_SUCCESS) {
    if (g_tls_capturing) {
      g_tls_capture_aborted = true;
    } else {
      s.wedged.store(true, std::memory_order_release);
    }
    return false;
  }
  if (g_tls_capturing) {
    return true;
  }
  if (prof) {
    (void)s.api->synchronize_queue(s.instance, s.queue, kSyncTimeoutNs);
    s.prof_calls[id].fetch_add(1U, std::memory_order_relaxed);
    s.prof_ns[id].fetch_add(now_ns() - pt0, std::memory_order_relaxed);
  }
  s.queued_count.fetch_add(1U, std::memory_order_relaxed);
  s.has_pending.store(true, std::memory_order_release);
  if (is_tail_op && !g_tls_graph_async) {
    return mf_vk_queue_flush();
  }
  return true;
}

int alloc_internal(std::size_t bytes, bool host_cached, void** out_host,
                   std::uint64_t* out_va) noexcept {
  if (bytes == 0U || out_host == nullptr || out_va == nullptr || !ensure_initialized()) {
    return -1;
  }
  auto& s = state();
  mf_backend_memory_v1 mem = 0U;
  mf_backend_status_v1 st = MF_BACKEND_UNSUPPORTED;
  bool actual_cached = false;
  if (host_cached && s.uni_ext->allocate_host_cached != nullptr) {
    st = s.uni_ext->allocate_host_cached(s.instance, s.context, bytes, 4096ULL, &mem);
    if (st == MF_BACKEND_SUCCESS && mem != 0U) {
      actual_cached = true;
    }
  }
  if (st != MF_BACKEND_SUCCESS || mem == 0U) {
    st = s.api->allocate_memory(s.instance, s.context, bytes, 4096ULL, &mem);
    actual_cached = false;
  }
  if (st != MF_BACKEND_SUCCESS || mem == 0U) {
    return -1;
  }
  void* mapped = nullptr;
  std::uint64_t bda = 0U;
  if (s.uni_ext->get_memory_info(s.instance, mem, &mapped, &bda) != MF_BACKEND_SUCCESS ||
      mapped == nullptr || bda == 0U) {
    s.api->free_memory(s.instance, mem);
    return -1;
  }

  AllocRecord rec{};
  rec.host_begin = reinterpret_cast<std::uintptr_t>(mapped);
  rec.host_end = rec.host_begin + bytes;
  rec.va_begin = bda;
  rec.va_end = bda + bytes;
  rec.mem = mem;
  rec.bytes = bytes;
  rec.host_cached = actual_cached;
  rec.is_imported = false;

  {
    std::unique_lock lock(s.alloc_mu);
    const auto it = std::lower_bound(
        s.allocs.begin(), s.allocs.end(), rec.host_begin,
        [](const AllocRecord& r, std::uintptr_t addr) { return r.host_begin < addr; });
    s.allocs.insert(it, rec);
    s.map_epoch.fetch_add(1U, std::memory_order_release);
  }
  *out_host = mapped;
  *out_va = bda;
  return 0;
}

bool ensure_scratch(void** cpu, std::uint64_t* va, std::size_t* cap, std::size_t bytes) noexcept {
  if (*cpu != nullptr && *cap >= bytes) {
    return true;
  }
  if (g_tls_capturing) {
    g_tls_capture_aborted = true;
    return false;
  }
  std::size_t alloc_bytes = bytes;
  constexpr std::size_t kMinScratch = 16ULL * 1024ULL * 1024ULL;
  if (alloc_bytes < kMinScratch) {
    alloc_bytes = kMinScratch;
  }
  if (*cpu != nullptr) {
    if (!mf_vk_queue_flush()) {
      return false;
    }
    (void)mf_vk_direct_free(*cpu, *cap);
    *cpu = nullptr;
    *va = 0U;
    *cap = 0U;
  }
  if (mf_vk_direct_alloc_host_cached(alloc_bytes, cpu, va) != 0) {
    return false;
  }
  *cap = alloc_bytes;
  return true;
}

void bind_matmul_scratch_gen(std::uint64_t gen) noexcept {
  if (g_mm_tls.scratch_gen == gen) {
    return;
  }
  g_mm_tls = MatmulTlsState{};
  g_mm_tls.scratch_gen = gen;
}

std::uint32_t choose_split_k_gemv(std::uint32_t n, std::uint32_t k) noexcept {
  const auto& s = state();
  // Each 256-thread vec4 GEMV workgroup covers 256 * 4 = 1024 output columns.
  return mf_select_gemv_split_k(&s.hw_desc, 1U, n, k, 32U, 1024U);
}

struct SelectedCoopPlan {
  ShaderId shader = SH_GEMM_W4A16_COOPMAT64_N128;
  std::uint32_t tile_m = 64U;
  std::uint32_t tile_n = 128U;
  std::uint32_t split_k = 1U;
};

SelectedCoopPlan select_w4_coopmat_plan(std::uint32_t m, std::uint32_t n, std::uint32_t k) noexcept {
  const auto& s = state();
  if (s.hw_desc.batch_invariant != 0U) {
    return SelectedCoopPlan{SH_GEMM_W4A16_COOPMAT16_N128, 16U, 128U, 1U};
  }
  static int bm128_cached = -1;
  if (bm128_cached < 0) {
    const char* env = std::getenv("MF_METAFLUX_W4_BM128");
    bm128_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
  }
  if (bm128_cached != 0 && m >= 192U && (n % 128U) == 0U &&
      div_ceil(m, 128U) * (n / 128U) >= s.cu_count * 3U) {
    return SelectedCoopPlan{SH_GEMM_W4A16_COOPMAT128_N128, 128U, 128U, 1U};
  }
  static constexpr mf_gemm_tile_candidate_t kCands[6] = {
      {64U, 128U, 32U, 1U, 4U, 128U, 13824U, 8U, SH_GEMM_W4A16_COOPMAT64_N128},
      {64U, 64U, 32U, 1U, 0U, 128U, 9216U, 8U, SH_GEMM_W4A16_COOPMAT64_N64},
      {32U, 128U, 32U, 1U, 4U, 128U, 11520U, 8U, SH_GEMM_W4A16_COOPMAT32_N128},
      {32U, 64U, 32U, 1U, 0U, 128U, 6912U, 8U, SH_GEMM_W4A16_COOPMAT32_N64},
      {16U, 128U, 32U, 1U, 0U, 128U, 10368U, 8U, SH_GEMM_W4A16_COOPMAT16_N128},
      {16U, 64U, 32U, 2U, 0U, 128U, 11520U, 8U, SH_GEMM_W4A16_COOPMAT16_N64},
  };
  mf_gemm_cost_plan_t plan{};
  if (mf_select_gemm_plan_cached(&s.hw_desc, MF_GEMM_KIND_W4A16, m, n, k, 32U, kCands, 6U,
                                 0x564B5734U, &plan) &&
      plan.valid != 0U && plan.template_index < SH_COUNT) {
    return SelectedCoopPlan{static_cast<ShaderId>(plan.template_index), plan.tile_m, plan.tile_n,
                            plan.split_k};
  }
  const bool use16 = (m <= 16U);
  const bool use32 = (!use16 && m <= 32U);
  return SelectedCoopPlan{use16 ? SH_GEMM_W4A16_COOPMAT16_N128
                                : (use32 ? SH_GEMM_W4A16_COOPMAT32_N128 : SH_GEMM_W4A16_COOPMAT64_N128),
                          use16 ? 16U : (use32 ? 32U : 64U), 128U, 1U};
}

SelectedCoopPlan select_ffn_swiglu_plan(std::uint32_t m, std::uint32_t n, std::uint32_t k) noexcept {
  const auto& s = state();
  if (s.hw_desc.batch_invariant != 0U) {
    return SelectedCoopPlan{SH_FFN_W4A16_COOPMAT16_SWIGLU, 16U, 128U, 1U};
  }
  static int swiglu16_64_cached = -1;
  if (swiglu16_64_cached < 0) {
    const char* env = std::getenv("MF_METAFLUX_SWIGLU_16X64");
    swiglu16_64_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
  }
  if (swiglu16_64_cached != 0 && m <= 16U && (n % 64U) == 0U) {
    return SelectedCoopPlan{SH_FFN_W4A16_COOPMAT16_64_SWIGLU, 16U, 64U, 1U};
  }
  static int swiglu128_128_cached = -1;
  if (swiglu128_128_cached < 0) {
    const char* env = std::getenv("MF_METAFLUX_SWIGLU_128X128");
    swiglu128_128_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
  }
  if (swiglu128_128_cached != 0 && m >= 192U && (n % 128U) == 0U && (k % 64U) == 0U &&
      div_ceil(m, 128U) * (n / 128U) >= s.cu_count * 3U) {
    return SelectedCoopPlan{SH_FFN_W4A16_COOPMAT128_128_SWIGLU, 128U, 128U, 1U};
  }
  static int swiglu128_cached = -1;
  if (swiglu128_cached < 0) {
    const char* env = std::getenv("MF_METAFLUX_SWIGLU_128X64");
    swiglu128_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
  }
  if (swiglu128_cached != 0 && m >= 192U && (n % 64U) == 0U &&
      div_ceil(m, 128U) * (n / 64U) >= s.cu_count * 3U) {
    return SelectedCoopPlan{SH_FFN_W4A16_COOPMAT128_64_SWIGLU, 128U, 64U, 1U};
  }
  static constexpr mf_gemm_tile_candidate_t kCands[3] = {
      {64U, 128U, 32U, 1U, 4U, 256U, 23040U, 1U, SH_FFN_W4A16_COOPMAT64_SWIGLU},
      {32U, 128U, 32U, 1U, 4U, 256U, 20736U, 1U, SH_FFN_W4A16_COOPMAT32_SWIGLU},
      {16U, 128U, 32U, 1U, 0U, 256U, 19584U, 1U, SH_FFN_W4A16_COOPMAT16_SWIGLU},
  };
  mf_gemm_cost_plan_t plan{};
  if (mf_select_gemm_plan_cached(&s.hw_desc, MF_GEMM_KIND_FFN_SWIGLU_W4, m, n, k, 32U, kCands, 3U,
                                 0x564B4646U, &plan) &&
      plan.valid != 0U && plan.template_index < SH_COUNT) {
    return SelectedCoopPlan{static_cast<ShaderId>(plan.template_index), plan.tile_m, 128U, 1U};
  }
  const bool use16 = (m <= 16U);
  const bool use32 = (!use16 && m <= 32U);
  return SelectedCoopPlan{
      use16 ? SH_FFN_W4A16_COOPMAT16_SWIGLU
            : (use32 ? SH_FFN_W4A16_COOPMAT32_SWIGLU : SH_FFN_W4A16_COOPMAT64_SWIGLU),
      use16 ? 16U : (use32 ? 32U : 64U), 128U, 1U};
}

SelectedCoopPlan select_affine_coopmat_plan(bool is_u4, bool a_is_f16, std::uint32_t m,
                                            std::uint32_t n, std::uint32_t k) noexcept {
  const auto& s = state();
  const ShaderId sh64 =
      is_u4 ? (a_is_f16 ? SH_GEMM_AFFINE_U4_COOPMAT64_F16 : SH_GEMM_AFFINE_U4_COOPMAT64)
            : (a_is_f16 ? SH_GEMM_AFFINE_I6B_COOPMAT64_F16 : SH_GEMM_AFFINE_I6B_COOPMAT64);
  const ShaderId sh32 =
      is_u4 ? (a_is_f16 ? SH_GEMM_AFFINE_U4_COOPMAT32_F16 : SH_GEMM_AFFINE_U4_COOPMAT32)
            : (a_is_f16 ? SH_GEMM_AFFINE_I6B_COOPMAT32_F16 : SH_GEMM_AFFINE_I6B_COOPMAT32);
  const ShaderId sh16 =
      is_u4 ? (a_is_f16 ? SH_GEMM_AFFINE_U4_COOPMAT16_F16 : SH_GEMM_AFFINE_U4_COOPMAT16)
            : (a_is_f16 ? SH_GEMM_AFFINE_I6B_COOPMAT16_F16 : SH_GEMM_AFFINE_I6B_COOPMAT16);
  if (s.hw_desc.batch_invariant != 0U) {
    return SelectedCoopPlan{sh16, 16U, 128U, 1U};
  }
  if (a_is_f16 && m >= 192U && (n % 128U) == 0U &&
      div_ceil(m, 128U) * (n / 128U) >= s.cu_count * 3U) {
    return SelectedCoopPlan{
        is_u4 ? SH_GEMM_AFFINE_U4_COOPMAT128_F16 : SH_GEMM_AFFINE_I6B_COOPMAT128_F16,
        128U, 128U, 1U};
  }
  const std::uint32_t lds64 = a_is_f16 ? 13844U : 20224U;
  const std::uint32_t lds32 = a_is_f16 ? 11540U : 15488U;
  const std::uint32_t lds16 = a_is_f16 ? 10388U : 13120U;
  const mf_gemm_tile_candidate_t cands[3] = {
      {64U, 128U, 32U, 1U, 4U, 256U, lds64, 8U, static_cast<std::uint32_t>(sh64)},
      {32U, 128U, 32U, 1U, 4U, 256U, lds32, 8U, static_cast<std::uint32_t>(sh32)},
      {16U, 128U, 32U, 1U, 0U, 256U, lds16, 8U, static_cast<std::uint32_t>(sh16)},
  };
  const std::uint32_t cache_tag =
      is_u4 ? (a_is_f16 ? 0x564B4634U : 0x564B4134U) : (a_is_f16 ? 0x564B4636U : 0x564B4136U);
  mf_gemm_cost_plan_t plan{};
  if (mf_select_gemm_plan_cached(&s.hw_desc, is_u4 ? MF_GEMM_KIND_AFFINE_U4 : MF_GEMM_KIND_AFFINE_I6B,
                                 m, n, k, 32U, cands, 3U, cache_tag, &plan) &&
      plan.valid != 0U && plan.template_index < SH_COUNT) {
    return SelectedCoopPlan{static_cast<ShaderId>(plan.template_index), plan.tile_m, 128U,
                            plan.split_k};
  }
  const bool use16 = (m <= 16U);
  const bool use32 = (!use16 && m <= 32U);
  return SelectedCoopPlan{use16 ? sh16 : (use32 ? sh32 : sh64),
                          use16 ? 16U : (use32 ? 32U : 64U), 128U, 1U};
}

ShaderId select_w4_gemv_shader(std::uint32_t m, bool is_w4, bool fused_cast,
                               std::uint32_t* out_rows_cap = nullptr,
                               bool wg128 = false) noexcept {
  if (m == 1U) {
    if (out_rows_cap != nullptr) *out_rows_cap = 1U;
    if (is_w4) {
      return fused_cast ? SH_GEMV_W4A16_M1_W4_F32 : SH_GEMV_W4A16_M1_W4_F16;
    }
    return fused_cast ? SH_GEMV_W4A16_M1_W8_F32 : SH_GEMV_W4A16_M1_W8_F16;
  }
  if (is_w4 && m == 2U) {
    if (out_rows_cap != nullptr) *out_rows_cap = 2U;
    if (wg128) {
      return fused_cast ? SH_GEMV_W4A16_ROWS2_WG128_W4_F32 : SH_GEMV_W4A16_ROWS2_WG128_W4_F16;
    }
    return fused_cast ? SH_GEMV_W4A16_ROWS2_W4_F32 : SH_GEMV_W4A16_ROWS2_W4_F16;
  }
  if (is_w4 && m <= 4U) {
    if (out_rows_cap != nullptr) *out_rows_cap = 4U;
    if (wg128) {
      return fused_cast ? SH_GEMV_W4A16_ROWS4_WG128_W4_F32 : SH_GEMV_W4A16_ROWS4_WG128_W4_F16;
    }
    return fused_cast ? SH_GEMV_W4A16_ROWS4_W4_F32 : SH_GEMV_W4A16_ROWS4_W4_F16;
  }
  if (out_rows_cap != nullptr) *out_rows_cap = 8U;
  return is_w4 ? SH_GEMV_W4A16_ROWS_W4 : SH_GEMV_W4A16_ROWS_W8;
}

ShaderId select_affine_gemv_shader(std::uint32_t m, std::uint32_t mode, bool has_off,
                                   std::uint32_t* out_rows_cap = nullptr) noexcept {
  if (m == 1U) {
    if (out_rows_cap != nullptr) *out_rows_cap = 1U;
    switch (mode) {
      case 0U:
        return SH_GEMV_AFFINE_M1_I8;
      case 1U:
        return has_off ? SH_GEMV_AFFINE_M1_U4_OFF : SH_GEMV_AFFINE_M1_U4_NOOFF;
      case 2U:
        return SH_GEMV_AFFINE_M1_I6;
      default:
        return SH_GEMV_AFFINE_M1_I6B;
    }
  }
  if (m == 2U && (mode == 1U || mode == 3U)) {
    if (out_rows_cap != nullptr) *out_rows_cap = 2U;
    if (mode == 1U) {
      return has_off ? SH_GEMV_AFFINE_ROWS2_U4_OFF : SH_GEMV_AFFINE_ROWS2_U4_NOOFF;
    }
    return SH_GEMV_AFFINE_ROWS2_I6B;
  }
  if (m <= 4U && (mode == 1U || mode == 3U)) {
    if (out_rows_cap != nullptr) *out_rows_cap = 4U;
    if (mode == 1U) {
      return has_off ? SH_GEMV_AFFINE_ROWS4_U4_OFF : SH_GEMV_AFFINE_ROWS4_U4_NOOFF;
    }
    return SH_GEMV_AFFINE_ROWS4_I6B;
  }
  if (m > 8U && (mode == 1U || mode == 3U)) {
    if (out_rows_cap != nullptr) *out_rows_cap = 16U;
    if (mode == 1U) {
      return has_off ? SH_GEMV_AFFINE_ROWS16_U4_OFF : SH_GEMV_AFFINE_ROWS16_U4_NOOFF;
    }
    return SH_GEMV_AFFINE_ROWS16_I6B;
  }
  if (out_rows_cap != nullptr) *out_rows_cap = 8U;
  switch (mode) {
    case 0U:
      return SH_GEMV_AFFINE_ROWS_I8;
    case 1U:
      return has_off ? SH_GEMV_AFFINE_ROWS_U4_OFF : SH_GEMV_AFFINE_ROWS_U4_NOOFF;
    case 2U:
      return SH_GEMV_AFFINE_ROWS_I6;
    default:
      return SH_GEMV_AFFINE_ROWS_I6B;
  }
}

// ---------------------------------------------------------------------------
// Weight packing (W4 / W8 & Affine I8 / U4 / I6 / I6_BLOCK256)
// ---------------------------------------------------------------------------

void pack_column_w8(const float* values, std::uint32_t k, std::uint32_t n, std::uint32_t col,
                    std::uint32_t* packed, std::uint16_t* scales) noexcept {
  for (std::uint32_t g = 0U; g < k / 32U; ++g) {
    const std::uint32_t base = g * 32U;
    float max_abs = 0.0f;
    for (std::uint32_t i = 0U; i < 32U; ++i) {
      const float mag = std::fabs(values[base + i]);
      if (mag > max_abs) {
        max_abs = mag;
      }
    }
    const float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
    scales[static_cast<std::size_t>(g) * n + col] = f32_to_f16_bits(scale);
    for (std::uint32_t i = 0U; i < 32U; i += 4U) {
      std::uint32_t word = 0U;
      for (std::uint32_t p = 0U; p < 4U; ++p) {
        long q = std::lroundf(values[base + i + p] / scale);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        word |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)))
                << (8U * p);
      }
      packed[static_cast<std::size_t>((base + i) / 4U) * n + col] = word;
    }
  }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((always_inline, target("avx2,f16c")))
inline std::uint32_t pack8_nibbles_avx2(__m256 v, __m256 v_sc, __m256 v_lo, __m256 v_hi,
                                        __m256i v_bias) noexcept {
  const __m256 qf = _mm256_min_ps(_mm256_max_ps(_mm256_div_ps(v, v_sc), v_lo), v_hi);
  const __m256i qi = _mm256_add_epi32(_mm256_cvtps_epi32(qf), v_bias);
  const __m128i lo = _mm256_castsi256_si128(qi);
  const __m128i hi = _mm256_extracti128_si256(qi, 1);
  const __m128i m = _mm_or_si128(lo, _mm_slli_epi32(hi, 8));
  const __m128i m2 = _mm_or_si128(m, _mm_slli_epi32(_mm_srli_si128(m, 8), 4));
  const std::uint32_t w_lo = static_cast<std::uint32_t>(_mm_cvtsi128_si32(m2));
  const std::uint32_t w_hi = static_cast<std::uint32_t>(_mm_extract_epi32(m2, 1));
  return w_lo | (w_hi << 16U);
}

__attribute__((target("avx2,f16c")))
bool pack_column_w4_avx2(const float* values, std::uint32_t k, std::uint32_t n, std::uint32_t col,
                         std::uint32_t* packed, std::uint16_t* scales) noexcept {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256i flt_max_i = _mm256_set1_epi32(0x7F7FFFFF);
  const __m256 v_lo = _mm256_set1_ps(-8.0f);
  const __m256 v_hi = _mm256_set1_ps(7.0f);
  const __m256i v_bias = _mm256_set1_epi32(8);

  for (std::uint32_t g = 0U; g < k / 32U; ++g) {
    const float* gp = values + static_cast<std::size_t>(g) * 32U;
    const __m256 v0 = _mm256_loadu_ps(gp + 0U);
    const __m256 v1 = _mm256_loadu_ps(gp + 8U);
    const __m256 v2 = _mm256_loadu_ps(gp + 16U);
    const __m256 v3 = _mm256_loadu_ps(gp + 24U);
    const __m256 a0 = _mm256_and_ps(v0, abs_mask);
    const __m256 a1 = _mm256_and_ps(v1, abs_mask);
    const __m256 a2 = _mm256_and_ps(v2, abs_mask);
    const __m256 a3 = _mm256_and_ps(v3, abs_mask);
    const __m256i bad = _mm256_or_si256(
        _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_castps_si256(a0), flt_max_i),
                        _mm256_cmpgt_epi32(_mm256_castps_si256(a1), flt_max_i)),
        _mm256_or_si256(_mm256_cmpgt_epi32(_mm256_castps_si256(a2), flt_max_i),
                        _mm256_cmpgt_epi32(_mm256_castps_si256(a3), flt_max_i)));
    if (!_mm256_testz_si256(bad, bad)) {
      return false;
    }
    const __m256 mx = _mm256_max_ps(_mm256_max_ps(a0, a1), _mm256_max_ps(a2, a3));
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
    m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
    const float maximum = _mm_cvtss_f32(m4);
    const float scale =
        (maximum == 0.0f) ? 1.0f : std::fmin(std::fmax(maximum / 7.0f, 6e-8f), 65504.0f);
    const __m128i sh = _mm_cvtps_ph(_mm_set_ss(scale), _MM_FROUND_TO_NEAREST_INT);
    const std::uint16_t sc_bits = static_cast<std::uint16_t>(_mm_extract_epi16(sh, 0));
    scales[static_cast<std::size_t>(g) * n + col] = sc_bits;
    const float sc_f16 = _mm_cvtss_f32(_mm_cvtph_ps(sh));
    const __m256 v_sc = _mm256_set1_ps(sc_f16);
    const std::size_t wbase = static_cast<std::size_t>(g) * 4U;
    packed[(wbase + 0U) * n + col] = pack8_nibbles_avx2(v0, v_sc, v_lo, v_hi, v_bias);
    packed[(wbase + 1U) * n + col] = pack8_nibbles_avx2(v1, v_sc, v_lo, v_hi, v_bias);
    packed[(wbase + 2U) * n + col] = pack8_nibbles_avx2(v2, v_sc, v_lo, v_hi, v_bias);
    packed[(wbase + 3U) * n + col] = pack8_nibbles_avx2(v3, v_sc, v_lo, v_hi, v_bias);
  }
  return true;
}

bool pack_w4_avx2_supported() noexcept {
  static const bool supported = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
  }();
  return supported;
}
#endif

bool pack_column_w4(const float* values, std::uint32_t k, std::uint32_t n, std::uint32_t col,
                    std::uint32_t* packed, std::uint16_t* scales) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (pack_w4_avx2_supported()) {
    return pack_column_w4_avx2(values, k, n, col, packed, scales);
  }
#endif
  for (std::uint32_t g = 0U; g < k / 32U; ++g) {
    const std::uint32_t base = g * 32U;
    float scale = 0.0f;
    if (!w4_scale(values + base, 32U, &scale)) {
      return false;
    }
    const std::uint16_t sc_bits = f32_to_f16_bits(scale);
    scales[static_cast<std::size_t>(g) * n + col] = sc_bits;
    const float sc_f16 = f16_bits_to_f32(sc_bits);
    for (std::uint32_t i = 0U; i < 32U; i += 8U) {
      std::uint32_t word = 0U;
      for (std::uint32_t p = 0U; p < 8U; ++p) {
        const long q = w4_quantize(values[base + i + p], sc_f16);
        const std::uint32_t sh = ((p & 1U) ? 16U : 0U) + ((p >> 1U) * 4U);
        word |= (static_cast<std::uint32_t>(q + 8) & 0x0FU) << sh;
      }
      packed[static_cast<std::size_t>((base + i) / 8U) * n + col] = word;
    }
  }
  return true;
}

// Persistent weight-packing worker pool (up to 16 threads, lazy-started): eliminates
// ~1,323 pthread_create/pthread_join roundtrips across 189 tensors on model startup!
class PackThreadPool {
 public:
  static constexpr std::uint32_t kMaxThreads = 16U;

  ~PackThreadPool() {
    std::unique_lock lock(mu_);
    stop_ = true;
    cv_work_.notify_all();
    lock.unlock();
    for (auto& th : workers_) {
      if (th.joinable()) th.join();
    }
  }

  std::uint32_t max_threads() const noexcept { return max_threads_; }

  void dispatch(std::uint32_t active, void* (*fn)(void*), void** args) {
    if (active <= 1U) {
      if (active == 1U) fn(args[0]);
      return;
    }
    std::unique_lock call_lk(call_mu_);
    ensure_started();
    if (workers_.empty()) {
      for (std::uint32_t i = 0U; i < active; ++i) fn(args[i]);
      return;
    }
    {
      std::lock_guard lock(mu_);
      job_fn_ = fn;
      job_args_ = args;
      job_count_ = active;
      next_idx_.store(1U, std::memory_order_relaxed);
      remaining_ = static_cast<int>(workers_.size());
      ++epoch_;
      cv_work_.notify_all();
    }
    fn(args[0]);
    for (;;) {
      const std::uint32_t idx = next_idx_.fetch_add(1U, std::memory_order_relaxed);
      if (idx >= active) break;
      fn(args[idx]);
    }
    std::unique_lock lock(mu_);
    cv_done_.wait(lock, [&]() { return remaining_ == 0; });
  }

 private:
  void ensure_started() {
    if (started_) return;
    started_ = true;
    const std::uint32_t n_workers = (max_threads_ > 1U) ? (max_threads_ - 1U) : 0U;
    workers_.reserve(n_workers);
    for (std::uint32_t i = 0U; i < n_workers; ++i) {
      workers_.emplace_back([this]() { worker_loop(); });
    }
  }

  void worker_loop() {
    std::uint64_t seen = 0U;
    std::unique_lock lock(mu_);
    for (;;) {
      cv_work_.wait(lock, [&]() { return stop_ || epoch_ != seen; });
      if (stop_) return;
      seen = epoch_;
      auto fn = job_fn_;
      auto args = job_args_;
      const std::uint32_t count = job_count_;
      lock.unlock();
      for (;;) {
        const std::uint32_t idx = next_idx_.fetch_add(1U, std::memory_order_relaxed);
        if (idx >= count) break;
        fn(args[idx]);
      }
      lock.lock();
      if (--remaining_ == 0) {
        cv_done_.notify_one();
      }
    }
  }

  const std::uint32_t max_threads_ =
      std::min<std::uint32_t>(kMaxThreads, std::max<std::uint32_t>(1U, std::thread::hardware_concurrency()));
  std::mutex call_mu_;
  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::vector<std::thread> workers_;
  bool started_ = false;
  bool stop_ = false;
  std::uint64_t epoch_ = 0U;
  int remaining_ = 0;
  void* (*job_fn_)(void*) = nullptr;
  void** job_args_ = nullptr;
  std::uint32_t job_count_ = 0U;
  std::atomic<std::uint32_t> next_idx_{0U};
};

PackThreadPool& weight_pack_pool() {
  static PackThreadPool pool;
  return pool;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
void nt_copy_bytes_avx2(void* dst, const void* src, std::size_t bytes) noexcept {
  auto* d = static_cast<char*>(dst);
  const auto* s = static_cast<const char*>(src);
  for (std::size_t off = 0U; off < bytes; off += 32U) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + off));
    _mm256_stream_si256(reinterpret_cast<__m256i*>(d + off), v);
  }
}

__attribute__((target("sse2")))
void nt_sfence_x86() noexcept {
  _mm_sfence();
}
#endif

inline void copy_tile_nt(void* dst, const void* src, std::size_t bytes, bool use_nt) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (use_nt && bytes >= 32U && ((reinterpret_cast<std::uintptr_t>(dst) & 31U) == 0U) &&
      ((bytes & 31U) == 0U)) {
    nt_copy_bytes_avx2(dst, src, bytes);
    return;
  }
#else
  (void)use_nt;
#endif
  std::memcpy(dst, src, bytes);
}

inline void finish_tile_nt(bool use_nt) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  if (use_nt) {
    nt_sfence_x86();
  }
#else
  (void)use_nt;
#endif
}

inline bool pack16_i6_words(const std::int8_t* qg, std::uint32_t& w0, std::uint32_t& w1,
                            std::uint32_t& w2) noexcept {
  const auto u0 = static_cast<std::uint32_t>(static_cast<int>(qg[0]) + 32);
  const auto u1 = static_cast<std::uint32_t>(static_cast<int>(qg[1]) + 32);
  const auto u2 = static_cast<std::uint32_t>(static_cast<int>(qg[2]) + 32);
  const auto u3 = static_cast<std::uint32_t>(static_cast<int>(qg[3]) + 32);
  const auto u4 = static_cast<std::uint32_t>(static_cast<int>(qg[4]) + 32);
  const auto u5 = static_cast<std::uint32_t>(static_cast<int>(qg[5]) + 32);
  const auto u6 = static_cast<std::uint32_t>(static_cast<int>(qg[6]) + 32);
  const auto u7 = static_cast<std::uint32_t>(static_cast<int>(qg[7]) + 32);
  const auto u8 = static_cast<std::uint32_t>(static_cast<int>(qg[8]) + 32);
  const auto u9 = static_cast<std::uint32_t>(static_cast<int>(qg[9]) + 32);
  const auto u10 = static_cast<std::uint32_t>(static_cast<int>(qg[10]) + 32);
  const auto u11 = static_cast<std::uint32_t>(static_cast<int>(qg[11]) + 32);
  const auto u12 = static_cast<std::uint32_t>(static_cast<int>(qg[12]) + 32);
  const auto u13 = static_cast<std::uint32_t>(static_cast<int>(qg[13]) + 32);
  const auto u14 = static_cast<std::uint32_t>(static_cast<int>(qg[14]) + 32);
  const auto u15 = static_cast<std::uint32_t>(static_cast<int>(qg[15]) + 32);
  const std::uint32_t bad =
      (u0 | u1 | u2 | u3 | u4 | u5 | u6 | u7 | u8 | u9 | u10 | u11 | u12 | u13 | u14 | u15) &
      ~63U;
  if (bad != 0U) {
    return false;
  }
  w0 = (u0 & 15U) | ((u2 & 15U) << 4U) | ((u4 & 15U) << 8U) | ((u6 & 15U) << 12U) |
       ((u1 & 15U) << 16U) | ((u3 & 15U) << 20U) | ((u5 & 15U) << 24U) | ((u7 & 15U) << 28U);
  w1 = (u8 & 15U) | ((u10 & 15U) << 4U) | ((u12 & 15U) << 8U) | ((u14 & 15U) << 12U) |
       ((u9 & 15U) << 16U) | ((u11 & 15U) << 20U) | ((u13 & 15U) << 24U) | ((u15 & 15U) << 28U);
  w2 = (u0 >> 4U) | ((u2 >> 4U) << 2U) | ((u4 >> 4U) << 4U) | ((u6 >> 4U) << 6U) |
       ((u1 >> 4U) << 8U) | ((u3 >> 4U) << 10U) | ((u5 >> 4U) << 12U) | ((u7 >> 4U) << 14U) |
       ((u8 >> 4U) << 16U) | ((u10 >> 4U) << 18U) | ((u12 >> 4U) << 20U) | ((u14 >> 4U) << 22U) |
       ((u9 >> 4U) << 24U) | ((u11 >> 4U) << 26U) | ((u13 >> 4U) << 28U) | ((u15 >> 4U) << 30U);
  return true;
}

inline bool pack8_u4_word(const std::int8_t* qp, std::uint32_t& word) noexcept {
  const auto u0 = static_cast<std::uint32_t>(static_cast<int>(qp[0]));
  const auto u1 = static_cast<std::uint32_t>(static_cast<int>(qp[1]));
  const auto u2 = static_cast<std::uint32_t>(static_cast<int>(qp[2]));
  const auto u3 = static_cast<std::uint32_t>(static_cast<int>(qp[3]));
  const auto u4 = static_cast<std::uint32_t>(static_cast<int>(qp[4]));
  const auto u5 = static_cast<std::uint32_t>(static_cast<int>(qp[5]));
  const auto u6 = static_cast<std::uint32_t>(static_cast<int>(qp[6]));
  const auto u7 = static_cast<std::uint32_t>(static_cast<int>(qp[7]));
  if (((u0 | u1 | u2 | u3 | u4 | u5 | u6 | u7) & ~15U) != 0U) {
    return false;
  }
  word = u0 | (u2 << 4U) | (u4 << 8U) | (u6 << 12U) | (u1 << 16U) | (u3 << 20U) | (u5 << 24U) |
         (u7 << 28U);
  return true;
}

// Per-worker reusable scratch eliminating mmap/munmap TLB shootdowns across 196 packed tensors.
struct PackWorkerScratch {
  std::vector<float> row_f32;
  std::vector<std::uint32_t> tp_u32;
  std::vector<std::uint16_t> ts_u16;
  std::vector<std::int8_t> q_i8;
  std::vector<std::int8_t> sub_s;
  std::vector<std::int8_t> ts_i8;
  std::vector<std::uint16_t> sup_d;
  std::vector<float> sc_f32;
  std::vector<float> off_f32;
  std::vector<float> ts_f32;
  std::vector<float> to_f32;
};

PackWorkerScratch& pack_worker_scratch() {
  static thread_local PackWorkerScratch scratch;
  return scratch;
}

struct PackWeightTask {
  const char* source;
  std::size_t row_stride;
  std::uint32_t k, n, col_begin, col_end;
  bool w4;
  mf_compute_decode_row decode;
  std::uint32_t* packed;
  std::uint16_t* scales;
  bool ok;
};

void* pack_weight_worker(void* arg) {
  auto* t = static_cast<PackWeightTask*>(arg);
  const std::uint32_t k = t->k, n = t->n;
  const std::uint32_t groups = k / 32U;
  const std::uint32_t words_per_col = k / (t->w4 ? 8U : 4U);
  constexpr std::uint32_t kTileC = 32U;
  auto& sc = pack_worker_scratch();
  if (sc.row_f32.size() < k) sc.row_f32.resize(k);
  const std::size_t tp_need = static_cast<std::size_t>(words_per_col) * kTileC;
  const std::size_t ts_need = static_cast<std::size_t>(groups) * kTileC;
  if (sc.tp_u32.size() < tp_need) sc.tp_u32.resize(tp_need);
  if (sc.ts_u16.size() < ts_need) sc.ts_u16.resize(ts_need);
  float* const row = sc.row_f32.data();
  std::uint32_t* const tile_packed = sc.tp_u32.data();
  std::uint16_t* const tile_scales = sc.ts_u16.data();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  const bool use_nt = pack_w4_avx2_supported();
#else
  const bool use_nt = false;
#endif
  bool ok = true;
  for (std::uint32_t cb = t->col_begin; ok && cb < t->col_end; cb += kTileC) {
    const std::uint32_t cnt = std::min(kTileC, t->col_end - cb);
    if (t->w4) {
      for (std::uint32_t c = 0U; ok && c < cnt; ++c) {
        t->decode(t->source + static_cast<std::size_t>(cb + c) * t->row_stride, row, k);
        ok = pack_column_w4(row, k, cnt, c, tile_packed, tile_scales);
      }
    } else {
      for (std::uint32_t c = 0U; c < cnt; ++c) {
        t->decode(t->source + static_cast<std::size_t>(cb + c) * t->row_stride, row, k);
        pack_column_w8(row, k, cnt, c, tile_packed, tile_scales);
      }
    }
    if (!ok) {
      break;
    }
    const std::size_t sc_bytes = static_cast<std::size_t>(cnt) * sizeof(std::uint16_t);
    for (std::uint32_t g = 0U; g < groups; ++g) {
      copy_tile_nt(t->scales + static_cast<std::size_t>(g) * n + cb,
                   tile_scales + static_cast<std::size_t>(g) * cnt, sc_bytes, use_nt);
    }
    const std::size_t pk_bytes = static_cast<std::size_t>(cnt) * sizeof(std::uint32_t);
    for (std::uint32_t w = 0U; w < words_per_col; ++w) {
      copy_tile_nt(t->packed + static_cast<std::size_t>(w) * n + cb,
                   tile_packed + static_cast<std::size_t>(w) * cnt, pk_bytes, use_nt);
    }
  }
  finish_tile_nt(use_nt);
  t->ok = ok;
  return nullptr;
}

enum AffinePackKind : std::uint32_t {
  APACK_I8 = 0,
  APACK_U4 = 1,
  APACK_I6 = 2,
  APACK_I6_BLOCK256 = 3
};

struct AffinePackTask {
  AffinePackKind kind;
  const char* src;
  std::size_t stride;
  std::uint32_t k, n, col_begin, col_end;
  bool offsets;
  mf_compute_decode_affine_row decode;
  mf_compute_decode_i6_block256_row decode_b256;
  std::uint32_t* packed;
  void* scales;
  void* offsets_dst;
  bool ok;
};

void* affine_pack_worker(void* arg) {
  auto* t = static_cast<AffinePackTask*>(arg);
  constexpr std::uint32_t kTileCols = 32U;
  const std::uint32_t k = t->k, n = t->n;
  auto& ws = pack_worker_scratch();
  if (ws.q_i8.size() < k) ws.q_i8.resize(k);
  std::int8_t* const q = ws.q_i8.data();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
  const bool use_nt = pack_w4_avx2_supported();
#else
  const bool use_nt = false;
#endif
  bool ok = true;
  if (t->kind == APACK_I6_BLOCK256) {
    const std::uint32_t groups = k / 16U;
    const std::uint32_t super_groups = k / 256U;
    const std::uint32_t words_per_col = groups * 3U;
    if (ws.sub_s.size() < groups) ws.sub_s.resize(groups);
    if (ws.sup_d.size() < super_groups) ws.sup_d.resize(super_groups);
    const std::size_t tp_need = static_cast<std::size_t>(words_per_col) * kTileCols;
    const std::size_t ts_need = static_cast<std::size_t>(groups) * kTileCols;
    const std::size_t td_need = static_cast<std::size_t>(super_groups) * kTileCols;
    if (ws.tp_u32.size() < tp_need) ws.tp_u32.resize(tp_need);
    if (ws.ts_i8.size() < ts_need) ws.ts_i8.resize(ts_need);
    if (ws.ts_u16.size() < td_need) ws.ts_u16.resize(td_need);
    std::int8_t* const sub_s = ws.sub_s.data();
    std::uint16_t* const sup_d = ws.sup_d.data();
    std::uint32_t* const tp = ws.tp_u32.data();
    std::int8_t* const ts = ws.ts_i8.data();
    std::uint16_t* const td = ws.ts_u16.data();
    auto* scales_out = static_cast<std::int8_t*>(t->scales);
    auto* super_out = static_cast<std::uint16_t*>(t->offsets_dst);
    for (std::uint32_t cb = t->col_begin; ok && cb < t->col_end; cb += kTileCols) {
      const std::uint32_t cnt = std::min(kTileCols, t->col_end - cb);
      for (std::uint32_t j = 0U; ok && j < cnt; ++j) {
        ok = t->decode_b256(t->src + static_cast<std::size_t>(cb + j) * t->stride, q, sub_s, sup_d,
                            k);
        if (!ok) break;
        for (std::uint32_t sg = 0U; sg < super_groups; ++sg) {
          td[static_cast<std::size_t>(sg) * cnt + j] = sup_d[sg];
        }
        for (std::uint32_t g = 0U; g < groups; ++g) {
          std::uint32_t w0 = 0U, w1 = 0U, w2 = 0U;
          if (!pack16_i6_words(q + static_cast<std::size_t>(g) * 16U, w0, w1, w2)) {
            ok = false;
            break;
          }
          tp[static_cast<std::size_t>(g * 3U + 0U) * cnt + j] = w0;
          tp[static_cast<std::size_t>(g * 3U + 1U) * cnt + j] = w1;
          tp[static_cast<std::size_t>(g * 3U + 2U) * cnt + j] = w2;
          ts[static_cast<std::size_t>(g) * cnt + j] = sub_s[g];
        }
      }
      if (!ok) break;
      const std::size_t td_bytes = static_cast<std::size_t>(cnt) * sizeof(std::uint16_t);
      for (std::uint32_t sg = 0U; sg < super_groups; ++sg) {
        copy_tile_nt(super_out + static_cast<std::size_t>(sg) * n + cb,
                     td + static_cast<std::size_t>(sg) * cnt, td_bytes, use_nt);
      }
      for (std::uint32_t g = 0U; g < groups; ++g) {
        copy_tile_nt(scales_out + static_cast<std::size_t>(g) * n + cb,
                     ts + static_cast<std::size_t>(g) * cnt, cnt, use_nt);
      }
      const std::size_t tp_bytes = static_cast<std::size_t>(cnt) * sizeof(std::uint32_t);
      for (std::uint32_t w = 0U; w < words_per_col; ++w) {
        copy_tile_nt(t->packed + static_cast<std::size_t>(w) * n + cb,
                     tp + static_cast<std::size_t>(w) * cnt, tp_bytes, use_nt);
      }
    }
  } else {
    const std::uint32_t dec_groups = k / 16U;
    const std::uint32_t out_groups = (t->kind == APACK_U4) ? (k / 32U) : dec_groups;
    const std::uint32_t words_per_col =
        (t->kind == APACK_I8) ? (k / 4U) : ((t->kind == APACK_U4) ? (k / 8U) : (dec_groups * 3U));
    if (ws.sc_f32.size() < dec_groups) ws.sc_f32.resize(dec_groups);
    if (ws.off_f32.size() < dec_groups) ws.off_f32.resize(dec_groups);
    const std::size_t tp_need = static_cast<std::size_t>(words_per_col) * kTileCols;
    const std::size_t ts_need = static_cast<std::size_t>(out_groups) * kTileCols;
    if (ws.tp_u32.size() < tp_need) ws.tp_u32.resize(tp_need);
    if (ws.ts_f32.size() < ts_need) ws.ts_f32.resize(ts_need);
    if (t->offsets && ws.to_f32.size() < ts_need) ws.to_f32.resize(ts_need);
    float* const sc = ws.sc_f32.data();
    float* const off = ws.off_f32.data();
    std::memset(off, 0, static_cast<std::size_t>(dec_groups) * sizeof(float));
    std::uint32_t* const tp = ws.tp_u32.data();
    float* const ts = ws.ts_f32.data();
    float* const to = t->offsets ? ws.to_f32.data() : nullptr;
    auto* scales_out = static_cast<float*>(t->scales);
    auto* offsets_out = static_cast<float*>(t->offsets_dst);
    for (std::uint32_t cb = t->col_begin; ok && cb < t->col_end; cb += kTileCols) {
      const std::uint32_t cnt = std::min(kTileCols, t->col_end - cb);
      for (std::uint32_t j = 0U; ok && j < cnt; ++j) {
        ok = t->decode(t->src + static_cast<std::size_t>(cb + j) * t->stride, q, sc, off, k);
        if (!ok) break;
        if (t->kind == APACK_I8) {
          for (std::uint32_t i = 0U; i < k; i += 4U) {
            std::uint32_t word = 0U;
            std::memcpy(&word, q + i, sizeof(word));
            tp[static_cast<std::size_t>(i / 4U) * cnt + j] = word;
          }
          for (std::uint32_t g = 0U; g < out_groups; ++g) {
            ts[static_cast<std::size_t>(g) * cnt + j] = sc[g];
            if (t->offsets) to[static_cast<std::size_t>(g) * cnt + j] = off[g];
          }
        } else if (t->kind == APACK_U4) {
          for (std::uint32_t i = 0U; i < k; i += 8U) {
            std::uint32_t word = 0U;
            if (!pack8_u4_word(q + i, word)) {
              ok = false;
              break;
            }
            tp[static_cast<std::size_t>(i / 8U) * cnt + j] = word;
          }
          for (std::uint32_t g = 0U; ok && g < out_groups; ++g) {
            if (sc[g * 2U] != sc[g * 2U + 1U] ||
                (t->offsets && off[g * 2U] != off[g * 2U + 1U])) {
              ok = false;
              break;
            }
            ts[static_cast<std::size_t>(g) * cnt + j] = sc[g * 2U];
            if (t->offsets) to[static_cast<std::size_t>(g) * cnt + j] = off[g * 2U];
          }
        } else {
          for (std::uint32_t g = 0U; g < dec_groups; ++g) {
            std::uint32_t w0 = 0U, w1 = 0U, w2 = 0U;
            if (!pack16_i6_words(q + static_cast<std::size_t>(g) * 16U, w0, w1, w2)) {
              ok = false;
              break;
            }
            tp[static_cast<std::size_t>(g * 3U + 0U) * cnt + j] = w0;
            tp[static_cast<std::size_t>(g * 3U + 1U) * cnt + j] = w1;
            tp[static_cast<std::size_t>(g * 3U + 2U) * cnt + j] = w2;
            ts[static_cast<std::size_t>(g) * cnt + j] = sc[g];
          }
        }
      }
      if (!ok) break;
      const std::size_t flt_bytes = static_cast<std::size_t>(cnt) * sizeof(float);
      for (std::uint32_t g = 0U; g < out_groups; ++g) {
        copy_tile_nt(scales_out + static_cast<std::size_t>(g) * n + cb,
                     ts + static_cast<std::size_t>(g) * cnt, flt_bytes, use_nt);
        if (t->offsets) {
          copy_tile_nt(offsets_out + static_cast<std::size_t>(g) * n + cb,
                       to + static_cast<std::size_t>(g) * cnt, flt_bytes, use_nt);
        }
      }
      const std::size_t tp_bytes = static_cast<std::size_t>(cnt) * sizeof(std::uint32_t);
      for (std::uint32_t w = 0U; w < words_per_col; ++w) {
        copy_tile_nt(t->packed + static_cast<std::size_t>(w) * n + cb,
                     tp + static_cast<std::size_t>(w) * cnt, tp_bytes, use_nt);
      }
    }
  }
  finish_tile_nt(use_nt);
  t->ok = ok;
  return nullptr;
}

bool run_affine_pack(AffinePackKind kind, const void* src, std::size_t stride, std::uint32_t k,
                     std::uint32_t n, bool offsets, mf_compute_decode_affine_row decode,
                     mf_compute_decode_i6_block256_row decode_b256,
                     mf_compute_affine_weight* w) {
  auto& pool = weight_pack_pool();
  std::uint32_t n_threads = (n >= 512U && k >= 256U) ? pool.max_threads() : 1U;
  const std::uint32_t cols_per = ((n / n_threads) + 31U) & ~31U;
  if (cols_per == 0U) {
    n_threads = 1U;
  }
  std::array<AffinePackTask, PackThreadPool::kMaxThreads> tasks{};
  std::array<void*, PackThreadPool::kMaxThreads> arg_ptrs{};
  std::uint32_t active = 0U;
  for (std::uint32_t ti = 0U; ti < n_threads; ++ti) {
    const std::uint32_t cb = ti * cols_per;
    if (cb >= n) break;
    const std::uint32_t ce = (ti + 1U == n_threads || cb + cols_per > n) ? n : (cb + cols_per);
    tasks[active] = AffinePackTask{
        kind, static_cast<const char*>(src), stride, k, n, cb, ce, offsets, decode, decode_b256,
        static_cast<std::uint32_t*>(w->packed_host), w->scales_host, w->offsets_host, false};
    arg_ptrs[active] = &tasks[active];
    ++active;
  }
  pool.dispatch(active, affine_pack_worker, arg_ptrs.data());
  for (std::uint32_t ti = 0U; ti < active; ++ti) {
    if (!tasks[ti].ok) {
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Operator dispatch implementations
// ---------------------------------------------------------------------------

bool dispatch_norm(const mf_compute_norm_request* req, std::uint64_t y_f16,
                   std::uint64_t res_in, std::uint64_t res_out) noexcept {
  if (!req || !req->rows || !req->hidden || !req->x || (!y_f16 && !req->y) ||
      !std::isfinite(req->eps) || req->eps < 0.0f) {
    return false;
  }
  const bool has_res = (res_in != 0U && res_out != 0U);
  const bool out_f16 = (y_f16 != 0U);
  PcRmsNormF32 pc{};
  pc.y_addr = out_f16 ? y_f16 : req->y;
  pc.res_out_addr = res_out;
  pc.x_addr = req->x;
  pc.res_in_addr = res_in;
  pc.gamma_addr = req->gamma;
  pc.rows = req->rows;
  pc.hidden = req->hidden;
  pc.eps = req->eps;
  pc.flags = (has_res ? 1U : 0U) | (out_f16 ? 2U : 0U);
  return submit_shader(SH_RMSNORM_F32, &pc, sizeof(pc), req->rows, 1U, 1U);
}

bool dispatch_binary(mf_compute_binary_kind kind, const mf_compute_binary_request* req,
                     std::uint64_t c_f16) noexcept {
  if (!req || !req->n || !req->a || !req->b || (!c_f16 && !req->c)) {
    return false;
  }
  PcElementwiseF32 pc{};
  pc.c_addr = c_f16 ? c_f16 : req->c;
  pc.a_addr = req->a;
  pc.b_addr = req->b;
  pc.n = req->n;
  if (c_f16 != 0U) {
    pc.bn = req->n;
    pc.rows = 1U;
    pc.mode = 3U;
    const std::uint32_t gx = div_ceil(div_ceil(req->n, 4U), 256U);
    return submit_shader(SH_ELEMENTWISE_F32, &pc, sizeof(pc), gx, 1U, 1U);
  }
  if (req->b_elements != 0U && req->b_elements != req->n) {
    if (req->b_elements > req->n || (req->n % req->b_elements) != 0U ||
        (kind != MF_COMPUTE_ADD_F32 && kind != MF_COMPUTE_MUL_F32)) {
      return false;
    }
    const std::uint32_t bn = req->b_elements;
    const std::uint32_t rows = req->n / bn;
    const bool vec4_ok = ((bn & 3U) == 0U) && (((req->a | req->b | req->c) & 15ULL) == 0ULL);
    pc.bn = bn;
    pc.rows = rows;
    pc.mode = (kind == MF_COMPUTE_MUL_F32) ? 1U : 0U;
    const std::uint32_t gx = vec4_ok ? div_ceil(bn >> 2U, 256U) : div_ceil(bn, 256U);
    return submit_shader(SH_ELEMENTWISE_F32, &pc, sizeof(pc), gx, rows, 1U);
  }
  pc.bn = req->n;
  pc.rows = 1U;
  pc.mode = (kind == MF_COMPUTE_ADD_F32) ? 0U : ((kind == MF_COMPUTE_MUL_F32) ? 1U : 2U);
  const std::uint32_t gx = div_ceil(div_ceil(req->n, 4U), 256U);
  return submit_shader(SH_ELEMENTWISE_F32, &pc, sizeof(pc), gx, 1U, 1U);
}

// RoPE table cache (TLS)
struct RopeTlsState {
  std::uint64_t saved_version = 0U;
  mf_compute_rope_request saved{};
  float saved_ext_factor = 0.0f;
  float saved_corr_low = 0.0f;
  float saved_corr_high = 0.0f;
  float* table_cpu = nullptr;
  std::uint64_t table_va = 0U;
  std::size_t table_cap = 0U;
  std::uint64_t table_gen = 0U;
};
thread_local RopeTlsState g_rope_tls{};

bool rope_prepare_table(const mf_compute_rope_request* req, std::uint64_t version,
                        float ext_factor, float corr_low, float corr_high,
                        bool* out_reused) noexcept {
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return false;
  if (g_rope_tls.table_gen != gen) {
    g_rope_tls = RopeTlsState{};
    g_rope_tls.table_gen = gen;
  }
  const std::size_t needed =
      static_cast<std::size_t>(req->n_tokens) * req->n_dims * sizeof(float);
  if (!g_rope_tls.table_cpu || g_rope_tls.table_cap < needed) {
    if (g_tls_capturing) {
      g_tls_capture_aborted = true;
      return false;
    }
    g_rope_tls.saved_version = 0U;
    if (g_rope_tls.table_cpu) {
      if (!mf_vk_queue_flush()) return false;
      (void)mf_vk_direct_free(g_rope_tls.table_cpu, g_rope_tls.table_cap);
      g_rope_tls.table_cpu = nullptr;
      g_rope_tls.table_cap = 0U;
    }
    const std::size_t bytes = std::max(needed, static_cast<std::size_t>(512U * 128U * sizeof(float)));
    void* host = nullptr;
    std::uint64_t va = 0U;
    if (mf_vk_direct_alloc_host_cached(bytes, &host, &va) != 0) return false;
    g_rope_tls.table_cpu = static_cast<float*>(host);
    g_rope_tls.table_va = va;
    g_rope_tls.table_cap = bytes;
  }
  const std::uint32_t pairs = req->n_dims / 2U;
  const bool reuse =
      version != 0U && version == g_rope_tls.saved_version && req->positions_va != 0U &&
      req->positions_va == g_rope_tls.saved.positions_va &&
      req->n_tokens == g_rope_tls.saved.n_tokens && req->n_dims == g_rope_tls.saved.n_dims &&
      std::memcmp(&req->freq_base, &g_rope_tls.saved.freq_base, sizeof(float)) == 0 &&
      std::memcmp(&req->freq_scale, &g_rope_tls.saved.freq_scale, sizeof(float)) == 0 &&
      std::memcmp(&req->attn_factor, &g_rope_tls.saved.attn_factor, sizeof(float)) == 0 &&
      std::memcmp(&ext_factor, &g_rope_tls.saved_ext_factor, sizeof(float)) == 0 &&
      std::memcmp(&corr_low, &g_rope_tls.saved_corr_low, sizeof(float)) == 0 &&
      std::memcmp(&corr_high, &g_rope_tls.saved_corr_high, sizeof(float)) == 0;
  if (!reuse) {
    g_rope_tls.saved_version = 0U;
  }
  if (!reuse && req->positions_va != 0U) {
    PcRopeTableF32 pc{};
    pc.table_addr = g_rope_tls.table_va;
    pc.positions_addr = req->positions_va;
    pc.tokens = req->n_tokens;
    pc.dims = req->n_dims;
    pc.freq_base = req->freq_base;
    pc.freq_scale = req->freq_scale;
    pc.attn_factor = req->attn_factor;
    pc.ext_factor = ext_factor;
    pc.corr_low = corr_low;
    pc.corr_high = corr_high;
    if (!submit_shader(SH_ROPE_TABLE_F32, &pc, sizeof(pc), div_ceil(pairs, 64U), req->n_tokens, 1U,
                       false, false)) {
      return false;
    }
    if (version != 0U) {
      g_rope_tls.saved = *req;
      g_rope_tls.saved_ext_factor = ext_factor;
      g_rope_tls.saved_corr_low = corr_low;
      g_rope_tls.saved_corr_high = corr_high;
      g_rope_tls.saved_version = version;
    }
  } else if (!reuse) {
    if (g_tls_capturing) {
      g_tls_capture_aborted = true;
      return false;
    }
    if (!mf_vk_queue_flush()) return false;
    const float theta_scale = std::pow(req->freq_base, -2.0f / static_cast<float>(req->n_dims));
    for (std::uint32_t token = 0U; token < req->n_tokens; ++token) {
      float theta = static_cast<float>(req->positions[token]);
      for (std::uint32_t j = 0U; j < pairs; ++j) {
        const float theta_interp = req->freq_scale * theta;
        float ti = theta_interp;
        if (ext_factor != 0.0f) {
          const float span = std::max(0.001f, corr_high - corr_low);
          const float y = (static_cast<float>(j) - corr_low) / span;
          const float ramp_mix = (1.0f - std::min(1.0f, std::max(0.0f, y))) * ext_factor;
          ti = theta_interp * (1.0f - ramp_mix) + theta * ramp_mix;
        }
        g_rope_tls.table_cpu[static_cast<std::size_t>(token) * req->n_dims + 2U * j] =
            std::cos(ti) * req->attn_factor;
        g_rope_tls.table_cpu[static_cast<std::size_t>(token) * req->n_dims + 2U * j + 1U] =
            std::sin(ti) * req->attn_factor;
        theta *= theta_scale;
      }
    }
  }
  if (out_reused) *out_reused = reuse;
  return true;
}

bool dispatch_rope(const mf_compute_rope_request* req, std::uint64_t version,
                   float ext_factor = 0.0f, float corr_low = 0.0f,
                   float corr_high = 0.0f) noexcept {
  if (!req || !req->dst || !req->src || !req->positions || !req->rows || !req->n_dims ||
      (req->n_dims & 1U) != 0U || !req->n_tokens || !req->head_dim || req->n_dims > req->head_dim ||
      !req->n_head || req->rows != req->n_tokens * req->n_head ||
      !std::isfinite(req->freq_base) || req->freq_base <= 0.0f ||
      !std::isfinite(req->freq_scale) || !std::isfinite(req->attn_factor) ||
      !std::isfinite(ext_factor) || !std::isfinite(corr_low) || !std::isfinite(corr_high)) {
    return false;
  }
  if (!rope_prepare_table(req, version, ext_factor, corr_low, corr_high, nullptr)) {
    return false;
  }
  const std::uint32_t pairs = req->n_dims / 2U;
  PcRopeNeoxF32 pc{};
  pc.dst_addr = req->dst;
  pc.src_addr = req->src;
  pc.table_addr = g_rope_tls.table_va;
  pc.n_tokens = req->n_tokens;
  pc.n_head = req->n_head;
  pc.head_dim = req->head_dim;
  pc.n_dims = req->n_dims;
  const bool ok = submit_shader(SH_ROPE_NEOX_F32, &pc, sizeof(pc), div_ceil(pairs, 64U),
                                req->n_head, req->n_tokens);
  if (!ok) {
    g_rope_tls.saved_version = 0U;
  }
  return ok;
}

std::uint64_t find_sparse_fp_va_for_k_scatter(std::uint64_t dst_va, std::uint32_t kv_dst_rows,
                                              std::uint64_t dst_stride) noexcept;
void disable_sparse_fast_fp_for_k_range(std::uint64_t dst_va, std::uint64_t bytes) noexcept;

bool dispatch_rope_kv(const mf_compute_rope_kv_request* req,
                      float ext_factor = 0.0f, float corr_low = 0.0f,
                      float corr_high = 0.0f) noexcept {
  if (!req || !req->kv_dst || !req->kv_indices || !req->kv_dst_rows) return false;
  const mf_compute_rope_request* r = &req->rope;
  const bool kv_q8 = (req->flags & 2U) != 0U;
  const bool kv_q4 = (req->flags & 4U) != 0U;
  const bool kv_quant = kv_q8 || kv_q4;
  if (kv_q8 && kv_q4) return false;
  if (!r->src || !r->positions || !r->rows || !r->n_dims || (r->n_dims & 1U) != 0U ||
      (kv_quant && (r->n_dims % 64U) != 0U) || !r->n_tokens || !r->head_dim ||
      r->n_dims != r->head_dim || !r->n_head || r->rows != r->n_tokens * r->n_head ||
      !std::isfinite(r->freq_base) || r->freq_base <= 0.0f ||
      !std::isfinite(r->freq_scale) || !std::isfinite(r->attn_factor) ||
      !std::isfinite(ext_factor) || !std::isfinite(corr_low) || !std::isfinite(corr_high)) {
    return false;
  }
  bool reused = false;
  if (!rope_prepare_table(r, req->input_version, ext_factor, corr_low, corr_high, &reused)) {
    return false;
  }
  const std::uint32_t pairs = r->n_dims / 2U;
  const bool no_barrier = reused && ((req->flags & 1U) != 0U);
  PcRopeNeoxKv pc{};
  pc.dst_kv_addr = req->kv_dst;
  pc.src_addr = r->src;
  pc.table_addr = g_rope_tls.table_va;
  pc.indices_addr = req->kv_indices;
  pc.dst_stride = req->kv_dst_stride;
  pc.n_tokens = r->n_tokens;
  pc.n_head = r->n_head;
  pc.head_dim = r->head_dim;
  pc.n_dims = r->n_dims;
  pc.dst_rows = req->kv_dst_rows;
  pc.kv_fmt = kv_q4 ? 2U : (kv_q8 ? 1U : 0U);
  disable_sparse_fast_fp_for_k_range(
      req->kv_dst, static_cast<std::uint64_t>(req->kv_dst_rows) * req->kv_dst_stride);
  const bool ok = submit_shader(SH_ROPE_NEOX_KV, &pc, sizeof(pc), div_ceil(pairs, 64U),
                                r->n_head, r->n_tokens, no_barrier, true);
  if (!ok) {
    g_rope_tls.saved_version = 0U;
  }
  return ok;
}

struct alignas(8) PcRopeGemmF32Small {
  std::uint64_t dst_addr;
  std::uint64_t a_addr;
  std::uint64_t b_addr;
  std::uint64_t table_addr;
  std::uint64_t indices_addr;
  std::uint64_t dst_stride;
  std::uint32_t M, N, K, n_head, n_dims, kv_columns, kv_dst_rows, flags;
};
static_assert(sizeof(PcRopeGemmF32Small) == 80U, "PcRopeGemmF32Small size mismatch");
static_assert(sizeof(mf_compute_rope_gemm_f32_request) != sizeof(mf_compute_rope_request) &&
                  sizeof(mf_compute_rope_gemm_f32_request) != sizeof(mf_compute_versioned_rope) &&
                  sizeof(mf_compute_rope_gemm_f32_request) != sizeof(mf_compute_rope_yarn_request) &&
                  sizeof(mf_compute_rope_gemm_f32_request) != sizeof(mf_compute_rope_kv_request) &&
                  sizeof(mf_compute_rope_gemm_f32_request) != sizeof(mf_compute_rope_kv_yarn_request),
              "mf_compute_rope_gemm_f32_request size collision on MF_COMPUTE_ROPE");

struct HadamardDetectEntry {
  std::uint64_t gen = 0U;
  std::uint64_t map_epoch = 0U;
  std::uint64_t b_va = 0U;
  std::uint32_t dim = 0U;
  std::uint32_t kind = 0U; // 0 = general, 1 = pure Sylvester, 2 = signed Sylvester (sr*H*sc)
  float scale = 0.0f;
  const float* host_cached_ptr = nullptr;
  float fp[4] = {};
  std::uint32_t sr_mask[4] = {}; // bit r = 1 if row r sign is -1
  std::uint32_t sc_mask[4] = {}; // bit c = 1 if col c sign is -1
};
thread_local std::array<HadamardDetectEntry, 8> g_had_cache{};
thread_local std::uint32_t g_had_cache_next = 0U;

const HadamardDetectEntry* detect_sylvester_hadamard(std::uint64_t b_va,
                                                     std::uint32_t dim) noexcept {
  if (!b_va || (dim != 64U && dim != 128U)) return nullptr;
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return nullptr;
  const std::uint64_t cur_epoch = state().map_epoch.load(std::memory_order_acquire);
  const std::size_t last_idx = static_cast<std::size_t>(dim) * dim - 1U;
  for (const auto& e : g_had_cache) {
    if (e.gen == gen && e.map_epoch == cur_epoch && e.b_va == b_va && e.dim == dim) {
      if (e.host_cached_ptr != nullptr &&
          (e.host_cached_ptr[0] != e.fp[0] || e.host_cached_ptr[1] != e.fp[1] ||
           e.host_cached_ptr[dim] != e.fp[2] || e.host_cached_ptr[last_idx] != e.fp[3])) {
        break; // host buffer overwritten in place; re-classify
      }
      return (e.kind != 0U) ? &e : nullptr;
    }
  }
  HadamardDetectEntry ent{};
  ent.gen = gen;
  ent.map_epoch = cur_epoch;
  ent.b_va = b_va;
  ent.dim = dim;
  void* host = nullptr;
  const std::size_t bytes = static_cast<std::size_t>(dim) * dim * sizeof(float);
  std::vector<float> tmp;
  const float* mat = nullptr;
  if (mf_vk_direct_resolve_host(gen, b_va, bytes, &host) == 0 && host != nullptr) {
    if (mf_vk_direct_is_host_cached(host)) {
      mat = static_cast<const float*>(host);
      ent.host_cached_ptr = mat;
      ent.fp[0] = mat[0];
      ent.fp[1] = mat[1];
      ent.fp[2] = mat[dim];
      ent.fp[3] = mat[last_idx];
    } else {
      tmp.resize(static_cast<std::size_t>(dim) * dim);
      if (mf_vk_direct_copy_d2h(tmp.data(), host, bytes)) {
        mat = tmp.data();
      }
    }
  }
  if (mat != nullptr) {
    const float sc0 = std::fabs(mat[0]);
    if (std::isfinite(sc0) && sc0 > 1e-6f) {
      const float sr0 = (mat[0] < 0.0f) ? -1.0f : 1.0f;
      bool signed_ok = true;
      bool pure_ok = (sr0 > 0.0f);
      float sr[128];
      float sc[128];
      for (std::uint32_t i = 0U; i < dim; ++i) {
        sr[i] = (mat[static_cast<std::size_t>(i) * dim] < 0.0f) ? -1.0f : 1.0f;
        sc[i] = ((mat[i] * sr0) < 0.0f) ? -1.0f : 1.0f;
        if (sr[i] < 0.0f) {
          ent.sr_mask[i >> 5U] |= (1U << (i & 31U));
          pure_ok = false;
        }
        if (sc[i] < 0.0f) {
          ent.sc_mask[i >> 5U] |= (1U << (i & 31U));
          pure_ok = false;
        }
      }
      const float tol = sc0 * 1e-5f;
      for (std::uint32_t r = 0U; r < dim && signed_ok; ++r) {
        const float* row = mat + static_cast<std::size_t>(r) * dim;
        for (std::uint32_t c = 0U; c < dim; ++c) {
          const float h = (__builtin_popcount(r & c) & 1) ? -1.0f : 1.0f;
          const float want = sc0 * sr[r] * sc[c] * h;
          if (std::fabs(row[c] - want) > tol) {
            signed_ok = false;
            break;
          }
        }
      }
      if (signed_ok) {
        ent.kind = pure_ok ? 1U : 2U;
        ent.scale = sc0;
      }
    }
  }
  HadamardDetectEntry& slot = g_had_cache[g_had_cache_next & 7U];
  g_had_cache_next = (g_had_cache_next + 1U) & 7U;
  slot = ent;
  return (slot.kind != 0U) ? &slot : nullptr;
}

void resolve_attn_hadamard(std::uint64_t had_addr, std::uint32_t had_flags,
                           std::uint64_t* out_had_field, std::uint32_t* out_had_flags,
                           std::uint64_t* out_coopmat_sinks) noexcept {
  *out_had_field = had_addr;
  *out_had_flags = had_flags;
  *out_coopmat_sinks = (had_addr != 0U && had_flags == 4096U) ? had_addr : 0U;
  if (had_addr == 0U || (had_flags != 4096U && had_flags != 8192U)) {
    return;
  }
  const std::uint32_t dim = (had_flags == 4096U) ? 64U : 128U;
  const HadamardDetectEntry* had = detect_sylvester_hadamard(had_addr, dim);
  if (had != nullptr && had->kind == 1U) {
    std::uint32_t scale_bits = 0U;
    std::memcpy(&scale_bits, &had->scale, sizeof(scale_bits));
    *out_had_field = static_cast<std::uint64_t>(scale_bits);
    *out_had_flags = (dim == 64U) ? 16384U : 32768U;
    if (dim == 64U) {
      *out_coopmat_sinks = (static_cast<std::uint64_t>(scale_bits) << 32ULL) | 1ULL;
    }
  }
}

bool dispatch_rope_gemm_f32_small(const mf_compute_rope_gemm_f32_request* req) noexcept {
  if (!req || !req->dst || !req->b || !req->n || (req->n & 31U) != 0U) return false;
  const mf_compute_rope_request* r = &req->rope;
  const bool dense_f32 = (req->flags & 8U) != 0U;
  const bool dst_q8 = (req->flags & 2U) != 0U;
  const bool dst_q4 = (req->flags & 4U) != 0U;
  if (dst_q8 && dst_q4) return false;
  if (dense_f32 && (dst_q8 || dst_q4)) return false;
  if (!r->src || !r->positions || !r->rows || !r->n_dims || !r->n_tokens || !r->head_dim ||
      !r->n_head || r->rows != r->n_tokens * r->n_head || r->n_dims != r->head_dim ||
      r->head_dim > 128U || (r->head_dim & 15U) != 0U || ((r->src | req->b) & 15ULL) != 0ULL ||
      !std::isfinite(r->freq_base) || r->freq_base <= 0.0f ||
      !std::isfinite(r->freq_scale) || !std::isfinite(r->attn_factor) ||
      !std::isfinite(req->ext_factor) || !std::isfinite(req->corr_low) ||
      !std::isfinite(req->corr_high)) {
    return false;
  }
  if (!dense_f32) {
    if (!req->kv_indices || !req->kv_dst_rows || !req->kv_columns ||
        (req->kv_columns % req->n) != 0U) {
      return false;
    }
    const std::uint32_t sub_per_tok = req->kv_columns / req->n;
    if (!sub_per_tok || (r->rows % sub_per_tok) != 0U) return false;
  }
  bool reused = false;
  if (!rope_prepare_table(r, req->input_version, req->ext_factor, req->corr_low, req->corr_high,
                          &reused)) {
    return false;
  }
  const bool in_place = dense_f32 && (req->dst == r->src);
  if (in_place && (req->n != 128U || r->head_dim != 128U)) {
    return false;
  }
  const bool no_barrier = reused && ((req->flags & 1U) != 0U);
  const bool allow_wmma = (req->flags & 32U) != 0U;
  const HadamardDetectEntry* had =
      (req->n == 128U && r->head_dim == 128U) ? detect_sylvester_hadamard(req->b, 128U) : nullptr;
  const bool out_f16_fwht = (req->flags & 64U) != 0U;
  const bool dst_ok_fwht =
      dense_f32 ? ((req->dst & (out_f16_fwht ? 7ULL : 15ULL)) == 0ULL)
                : ((dst_q8 || dst_q4) || ((req->dst & 7ULL) == 0ULL && (req->kv_dst_stride & 7ULL) == 0ULL));
  if (had != nullptr && had->kind == 1U && dst_ok_fwht) {
    if (out_f16_fwht && (!dense_f32 || in_place)) {
      return false;
    }
    std::uint32_t scale_bits = 0U;
    std::memcpy(&scale_bits, &had->scale, sizeof(scale_bits));
    const std::uint32_t n_tok = (r->n_head > 0U) ? (r->rows / r->n_head) : 0U;
    const bool tok_batched =
        dense_f32 && (r->n_head >= 4U) && (n_tok >= 16U) && (n_tok * r->n_head == r->rows);
    const std::uint64_t kv_fp_va =
        dense_f32 ? 0ULL
                  : find_sparse_fp_va_for_k_scatter(req->dst, req->kv_dst_rows, req->kv_dst_stride);
    PcRopeGemmF32Small pc{req->dst,
                          r->src,
                          static_cast<std::uint64_t>(scale_bits),
                          g_rope_tls.table_va,
                          req->kv_indices,
                          req->kv_dst_stride,
                          r->rows,
                          dense_f32 ? req->n : static_cast<std::uint32_t>(kv_fp_va & 0xFFFFFFFFULL),
                          dense_f32 ? r->head_dim
                                    : static_cast<std::uint32_t>(kv_fp_va >> 32ULL),
                          r->n_head,
                          r->n_dims,
                          req->kv_columns,
                          req->kv_dst_rows,
                          (req->flags & ~1U) | (tok_batched ? 256U : 0U)};
    const ShaderId fsh = dense_f32 ? SH_ROPE_FWHT128 : SH_ROPE_FWHT128_KV;
    const std::uint32_t gy = tok_batched ? n_tok : div_ceil(r->rows, 4U);
    const bool ok = submit_shader(fsh, &pc, sizeof(pc), 1U, gy, 1U, no_barrier, true);
    if (!ok) {
      g_rope_tls.saved_version = 0U;
    }
    return ok;
  }
  const bool out_f16 = (req->flags & 64U) != 0U;
  const bool src_f16 = (req->flags & 128U) != 0U;
  const bool use_wmma_dense = allow_wmma && dense_f32 && state().coopmat_fp16 &&
                              req->n == 128U && r->head_dim == 128U && r->rows >= 128U;
  if (out_f16 && (!use_wmma_dense || in_place || (req->dst & 15ULL) != 0ULL)) {
    return false;
  }
  const bool use_wmma_bm16 = use_wmma_dense && (r->rows <= 512U);
  const bool use_wmma_kv = allow_wmma && !dense_f32 && state().coopmat_fp16 &&
                           req->n == 128U && r->head_dim == 128U && r->rows >= 256U;
  const bool use_wmma = use_wmma_dense || use_wmma_kv;
  if (src_f16 && (!use_wmma || in_place)) {
    return false;
  }
  const bool use_bn128 = in_place || ((req->n & 127U) == 0U && r->rows >= 384U);
  const bool use_bm8 = use_bn128 && (r->rows <= 256U);
  const ShaderId sh =
      use_wmma_dense
          ? (use_wmma_bm16 ? SH_ROPE_GEMM_F16_WMMA_BM16 : SH_ROPE_GEMM_F16_WMMA)
          : (use_wmma_kv
                 ? SH_ROPE_GEMM_F16_WMMA_KV
                 : (use_bn128
                        ? (use_bm8 ? SH_ROPE_GEMM_F32_SMALL_128_BM8 : SH_ROPE_GEMM_F32_SMALL_128)
                        : SH_ROPE_GEMM_F32_SMALL_32));
  const std::uint32_t gx = use_wmma ? 1U : (use_bn128 ? (req->n >> 7U) : (req->n >> 5U));
  const std::uint32_t bm = use_wmma ? (use_wmma_bm16 ? 16U : 32U) : (use_bm8 ? 8U : 16U);
  PcRopeGemmF32Small pc{req->dst,        r->src,          req->b,          g_rope_tls.table_va,
                        req->kv_indices, req->kv_dst_stride, r->rows,      req->n,
                        r->head_dim,     r->n_head,       r->n_dims,       req->kv_columns,
                        req->kv_dst_rows, req->flags & ~1U};
  if (!dense_f32) {
    disable_sparse_fast_fp_for_k_range(
        req->dst, static_cast<std::uint64_t>(req->kv_dst_rows) * req->kv_dst_stride);
  }
  const bool ok = submit_shader(sh, &pc, sizeof(pc), gx, div_ceil(r->rows, bm), 1U,
                                no_barrier, true);
  if (!ok) {
    g_rope_tls.saved_version = 0U;
  }
  return ok;
}

bool dispatch_kv_rows(const mf_compute_kv_rows_request* r) noexcept {
  if (!r || !r->dst || !r->src || !r->indices || !r->columns || !r->rows || !r->dst_rows ||
      r->rows > (UINT32_MAX - 255U) / r->columns ||
      r->src_stride < static_cast<std::uint64_t>(r->columns) * 4ULL) {
    return false;
  }
  const bool kv_q8 = (r->pad & 2U) != 0U;
  const bool kv_q4 = (r->pad & 4U) != 0U;
  const bool dst_f32 = (r->pad & 8U) != 0U;
  const bool idx_i32 = (r->pad & 16U) != 0U;
  const bool kv_quant = kv_q8 || kv_q4;
  if ((kv_q8 && kv_q4) || (dst_f32 && kv_quant) || (!dst_f32 && idx_i32)) return false;
  if (kv_quant && (r->columns & 31U) != 0U) return false;

  std::uint32_t gx = 1U;
  if (dst_f32) {
    gx = div_ceil(r->columns, 256U);
  } else if (kv_quant) {
    const std::uint32_t blocks = r->columns >> 5U;
    gx = div_ceil(blocks, 8U);
  } else {
    const bool all_v4 = ((r->columns & 3U) == 0U) && (((r->src | r->src_stride) & 15ULL) == 0ULL) &&
                        (((r->dst | r->dst_stride) & 7ULL) == 0ULL);
    gx = all_v4 ? div_ceil(r->columns >> 2U, 256U) : div_ceil(r->columns, 256U);
  }
  PcKvSetRows pc{};
  pc.dst_addr = r->dst;
  pc.src_addr = r->src;
  pc.indices_addr = r->indices;
  pc.src_stride = r->src_stride;
  pc.dst_stride = r->dst_stride;
  pc.columns = r->columns;
  pc.rows = r->rows;
  pc.dst_rows = r->dst_rows;
  pc.flags = r->pad;
  disable_sparse_fast_fp_for_k_range(
      r->dst, static_cast<std::uint64_t>(r->dst_rows) * r->dst_stride);
  const bool no_barrier = (r->pad & 1U) != 0U;
  return submit_shader(SH_KV_SET_ROWS, &pc, sizeof(pc), gx, r->rows, 1U, no_barrier, true);
}

bool dispatch_get_rows(const mf_compute_get_rows_request* r) noexcept {
  if (!r || !r->dst || !r->src || !r->indices || !r->columns || !r->rows || !r->src_rows ||
      r->rows > (UINT32_MAX - 255U) / r->columns ||
      r->dst_stride < static_cast<std::uint64_t>(r->columns) * 4ULL) {
    return false;
  }
  const std::uint32_t src_fmt = (r->flags >> 1U) & 7U;
  if (src_fmt > 6U) return false;
  if ((src_fmt == 2U || src_fmt == 3U || src_fmt == 6U) && (r->columns & 31U) != 0U) return false;
  if ((src_fmt == 4U || src_fmt == 5U) && (r->columns & 255U) != 0U) return false;
  PcGetRows pc{};
  pc.dst_addr = r->dst;
  pc.src_addr = r->src;
  pc.indices_addr = r->indices;
  pc.src_stride = r->src_stride;
  pc.dst_stride = r->dst_stride;
  pc.columns = r->columns;
  pc.rows = r->rows;
  pc.src_rows = r->src_rows;
  pc.src_fmt = src_fmt;
  const bool no_barrier = (r->flags & 1U) != 0U;
  return submit_shader(SH_GET_ROWS, &pc, sizeof(pc), div_ceil(r->columns, 256U), r->rows, 1U,
                       no_barrier, true);
}

// Attention mask-range & prefill detector caches (TLS)
bool attn_mask_prefers_prefill_coopmat(const mf_compute_attention_request* req) noexcept {
  if ((req->mask_pass & 1U) == 0U || req->mask == 0U || req->n_q < 2U || req->n_kv < 64U) {
    return true;
  }
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return true;
  static thread_local std::uint64_t mp_gen = 0U, mp_epoch = 0U, mp_mask = 0U;
  static thread_local std::uint32_t mp_nq = 0U, mp_nkv = 0U, mp_st = 0U;
  static thread_local bool mp_valid = false, mp_result = true;
  const std::uint64_t epoch =
      mf_vk_queue_flushes() ^ (mf_vk_queue_graph_epoch() * UINT64_C(0x9e3779b97f4a7c15));
  if (g_tls_graph_async && mp_valid && mp_gen == gen && mp_epoch == epoch && mp_mask == req->mask &&
      mp_nq == req->n_q && mp_nkv == req->n_kv && mp_st == req->mask_st_t) {
    return mp_result;
  }
  const std::size_t mask_bytes =
      static_cast<std::size_t>(req->n_q) * req->mask_st_t * sizeof(std::uint16_t);
  void* mask_host = nullptr;
  if (mf_vk_direct_resolve_host(gen, req->mask, mask_bytes, &mask_host) != 0 || !mask_host) {
    return true;
  }
  const auto* m = static_cast<const std::uint16_t*>(mask_host);
  const std::uint32_t step = (req->n_kv >= 1024U) ? 8U : 1U;
  std::uint32_t pairs_checked = 0U, pairs_disjoint = 0U;
  const std::uint32_t bases[2] = {0U, 16U};
  for (std::uint32_t bi = 0U; bi < 2U; ++bi) {
    const std::uint32_t r0 = bases[bi];
    if (r0 + 1U >= req->n_q) break;
    const std::uint16_t* p0 = m + static_cast<std::size_t>(r0) * req->mask_st_t;
    const std::uint16_t* p1 = m + static_cast<std::size_t>(r0 + 1U) * req->mask_st_t;
    std::uint32_t a0 = 0U, a1 = 0U, both = 0U;
    for (std::uint32_t c = 0U; c < req->n_kv; c += step) {
      const bool v0 = (p0[c] != 0xFC00U);
      const bool v1 = (p1[c] != 0xFC00U);
      a0 += v0 ? 1U : 0U;
      a1 += v1 ? 1U : 0U;
      both += (v0 && v1) ? 1U : 0U;
    }
    const std::uint32_t min_a = std::min(a0, a1);
    if (min_a > 0U) {
      ++pairs_checked;
      if (both * 2U < min_a) ++pairs_disjoint;
    }
  }
  const bool pref = !(pairs_checked > 0U && pairs_disjoint == pairs_checked);
  mp_gen = gen;
  mp_epoch = epoch;
  mp_mask = req->mask;
  mp_nq = req->n_q;
  mp_nkv = req->n_kv;
  mp_st = req->mask_st_t;
  mp_result = pref;
  mp_valid = g_tls_graph_async;
  return pref;
}

bool ensure_attn_mask_ranges_buf(std::size_t needed_per_slot) noexcept {
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return false;
  auto& mr = g_attn_ranges_tls;
  if (mr.gen != gen) {
    mr = AttnRangesTlsState{};
    mr.gen = gen;
  }
  const std::size_t stride = std::max<std::size_t>((needed_per_slot + 255ULL) & ~255ULL, 256ULL);
  const std::size_t total = std::max<std::size_t>(stride * AttnRangesTlsState::kMaxSlots, 4096ULL);
  if (mr.cpu != nullptr && mr.slot_stride >= needed_per_slot &&
      mr.cap >= mr.slot_stride * AttnRangesTlsState::kMaxSlots) {
    return true;
  }
  if (g_tls_capturing) {
    g_tls_capture_aborted = true;
    return false;
  }
  for (auto& sl : mr.slots) sl.valid = false;
  mr.next_slot = 0U;
  if (mr.cpu != nullptr) {
    if (!mf_vk_queue_flush()) return false;
    (void)mf_vk_direct_free(mr.cpu, mr.cap);
    mr.cpu = nullptr;
    mr.va = 0U;
    mr.slot_stride = 0U;
    mr.cap = 0U;
  }
  if (mf_vk_direct_alloc_host_cached(total, &mr.cpu, &mr.va) != 0) return false;
  mr.slot_stride = stride;
  mr.cap = total;
  return true;
}

bool attn_get_mask_ranges(const mf_compute_attention_request* req, std::uint64_t step_params_va,
                          std::uint64_t* out_va, bool no_barrier = false,
                          bool* out_launched = nullptr) noexcept {
  *out_va = 0U;
  if (out_launched) *out_launched = false;
  if ((req->mask_pass & 1U) == 0U || req->mask == 0U || (!g_tls_capturing && req->n_kv < 128U)) {
    return true;
  }
  const std::size_t needed = static_cast<std::size_t>(req->n_q) * 4U * sizeof(std::uint32_t);
  if (!ensure_attn_mask_ranges_buf(needed)) {
    return false;
  }
  auto& mr = g_attn_ranges_tls;
  const std::uint64_t epoch =
      mf_vk_queue_flushes() ^ (mf_vk_queue_graph_epoch() * UINT64_C(0x9e3779b97f4a7c15));
  if (g_tls_graph_async) {
    for (std::uint32_t i = 0U; i < AttnRangesTlsState::kMaxSlots; ++i) {
      const auto& sl = mr.slots[i];
      if (sl.valid && sl.epoch == epoch && sl.mask == req->mask && sl.nq == req->n_q &&
          sl.nkv == req->n_kv && sl.st == req->mask_st_t) {
        *out_va = mr.va + static_cast<std::uint64_t>(i) * mr.slot_stride;
        return true;
      }
    }
  }
  const std::uint32_t slot_idx = mr.next_slot % AttnRangesTlsState::kMaxSlots;
  mr.next_slot = (slot_idx + 1U) % AttnRangesTlsState::kMaxSlots;
  const std::uint64_t slot_va = mr.va + static_cast<std::uint64_t>(slot_idx) * mr.slot_stride;
  PcAttnMaskRanges pc{};
  pc.out_ranges_addr = slot_va;
  pc.mask_addr = req->mask;
  pc.step_params_addr = step_params_va;
  pc.n_q = req->n_q;
  pc.n_kv = req->n_kv;
  pc.mask_st_t = req->mask_st_t;
  if (!submit_shader(SH_ATTN_MASK_RANGES_F16, &pc, sizeof(pc), 1U, req->n_q, 1U, no_barrier,
                     false)) {
    return false;
  }
  auto& sl = mr.slots[slot_idx];
  sl.epoch = epoch;
  sl.mask = req->mask;
  sl.nq = req->n_q;
  sl.nkv = req->n_kv;
  sl.st = req->mask_st_t;
  sl.valid = g_tls_graph_async;
  if (out_launched) *out_launched = true;
  *out_va = slot_va;
  return true;
}

bool ensure_attn_split_scratch_buf(std::size_t needed) noexcept {
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return false;
  auto& sc = g_attn_split_scratch_tls;
  if (sc.gen != gen) {
    sc = AttnSplitScratchTlsState{};
    sc.gen = gen;
  }
  if (sc.cpu != nullptr && sc.cap >= needed) {
    return true;
  }
  if (g_tls_capturing) {
    // Do not abort graph capture; caller cleanly falls back to single-pass GQA-128.
    return false;
  }
  if (sc.cpu != nullptr) {
    if (!mf_vk_queue_flush()) return false;
    (void)mf_vk_direct_free(sc.cpu, sc.cap);
    sc.cpu = nullptr;
    sc.va = 0U;
    sc.cap = 0U;
  }
  const std::size_t bytes = std::max(needed, static_cast<std::size_t>(512U * 1024U));
  if (alloc_internal(bytes, false, &sc.cpu, &sc.va) != 0) return false;
  sc.cap = bytes;
  return true;
}

struct GpuSparseLayerEntry {
  std::uint64_t k_va = 0U;
  std::uint64_t k_span_bytes = 0U;
  void* lm_cpu = nullptr;
  std::uint64_t lm_va = 0U;
  std::size_t lm_bytes = 0U;
  void* fp_cpu = nullptr;
  std::uint64_t fp_va = 0U;
  std::size_t fp_bytes = 0U;
  std::uint32_t max_pages = 0U;
  std::uint32_t warm_pages = 0U;
  std::uint64_t fp_bound_capture_seq = 0U;
  bool tracked_k = false;
  bool fast_fp_disabled = false;
};

struct GpuSparseGraphMeta {
  std::uint64_t graph_handle = 0U;
  std::uint64_t dispatches = 0U;
  std::uint64_t tokens_eval = 0U;
  std::uint64_t tokens_sel = 0U;
};

struct GpuSparseState {
  static constexpr std::size_t kMaxLayers = 512U;
  static constexpr std::size_t kMaxGraphs = 32U;
  static constexpr std::uint32_t kMaxBatchStreams = 16U;
  static constexpr std::uint32_t kDescRingSlots = 2048U;
  static constexpr std::uint32_t kCaptureGraphSlots = 32U;
  static constexpr std::uint32_t kCaptureDescPerGraph = 192U;
  static constexpr std::size_t kDescSlotBytes = kMaxBatchStreams * 8U * sizeof(std::uint64_t);
  std::uint64_t gen = 0U;
  std::array<GpuSparseLayerEntry, kMaxLayers> layers{};
  std::uint32_t num_layers = 0U;
  void* scores_cpu = nullptr;
  std::uint64_t scores_va = 0U;
  std::size_t scores_bytes = 0U;
  std::size_t scores_stride = 0U;
  void* sel_cpu = nullptr;
  std::uint64_t sel_va = 0U;
  std::size_t sel_bytes = 0U;
  std::size_t sel_stride = 0U;
  void* qproj_cpu = nullptr;
  std::uint64_t qproj_va = 0U;
  std::size_t qproj_bytes = 0U;
  std::size_t qproj_stride = 0U;
  void* unified_pids_cpu = nullptr;
  std::uint64_t unified_pids_va = 0U;
  std::size_t unified_pids_bytes = 0U;
  void* desc_cpu = nullptr;
  std::uint64_t desc_va = 0U;
  std::size_t desc_bytes = 0U;
  std::uint32_t desc_cursor = 0U;
  void* cap_desc_cpu = nullptr;
  std::uint64_t cap_desc_va = 0U;
  std::size_t cap_desc_bytes = 0U;
  std::uint32_t cap_slot_used_mask = 0U;
  std::uint32_t scratch_max_pages = 0U;
  std::uint32_t scratch_max_streams = 0U;

  struct KvCapHint {
    std::uint64_t dst_va = 0U;
    std::uint32_t pages = 0U;
  };
  std::array<KvCapHint, 128U> kv_cap_hints{};
  std::uint32_t kv_cap_hint_count = 0U;

  std::array<GpuSparseGraphMeta, kMaxGraphs> graphs{};
  std::uint32_t next_graph_slot = 0U;

  std::atomic<std::uint64_t> dispatches{0U};
  std::atomic<std::uint64_t> tokens_eval{0U};
  std::atomic<std::uint64_t> tokens_sel{0U};
  std::atomic<std::uint64_t> pages_allocated{0U};
  std::atomic<std::uint64_t> first_lm_va{0U};
};

GpuSparseState g_gpu_sparse{};
thread_local std::uint64_t g_tls_cap_sparse_dispatches = 0U;
thread_local std::uint64_t g_tls_cap_sparse_eval = 0U;
thread_local std::uint64_t g_tls_cap_sparse_sel = 0U;
thread_local std::uint64_t g_tls_capture_seq = 0U;

struct GpuSparseConfig {
  bool enabled = false;
  bool paged_suffix_enabled = false;
  bool top_k_explicit = false;
  std::uint32_t top_k_cold = 24U;
  std::uint32_t min_ctx_tokens = 8192U;
  std::uint32_t sink_pages = 2U;
  std::uint32_t recent_pages = 6U;
};

const GpuSparseConfig& gpu_sparse_config() noexcept {
  static GpuSparseConfig cfg{};
  static bool inited = false;
  if (!inited) {
    const char* env = std::getenv("METAFLUX_NVME_SPARSE_EXEC");
    cfg.enabled = (env != nullptr && std::strcmp(env, "1") == 0);
    const char* penv = std::getenv("METAFLUX_NVME_PAGED_EXEC");
    cfg.paged_suffix_enabled = (penv != nullptr && std::strcmp(penv, "1") == 0);
    const char* tk = std::getenv("METAFLUX_NVME_SPARSE_TOPK");
    if (tk != nullptr && tk[0] != '\0') {
      unsigned long v = std::strtoul(tk, nullptr, 10);
      if (v >= 4UL && v <= 240UL) {
        cfg.top_k_cold = static_cast<std::uint32_t>(v);
        cfg.top_k_explicit = true;
      }
    }
    const char* mc = std::getenv("METAFLUX_NVME_SPARSE_MIN_CTX");
    if (mc != nullptr && mc[0] != '\0') {
      unsigned long v = std::strtoul(mc, nullptr, 10);
      if (v >= 256UL) cfg.min_ctx_tokens = static_cast<std::uint32_t>(v);
    }
    inited = true;
  }
  return cfg;
}

void reset_gpu_sparse_on_gen(std::uint64_t gen) noexcept {
  auto& sp = g_gpu_sparse;
  if (sp.gen == gen) return;
  sp.layers = {};
  sp.num_layers = 0U;
  sp.kv_cap_hints = {};
  sp.kv_cap_hint_count = 0U;
  sp.scores_cpu = nullptr;
  sp.scores_va = 0U;
  sp.scores_bytes = 0U;
  sp.scores_stride = 0U;
  sp.sel_cpu = nullptr;
  sp.sel_va = 0U;
  sp.sel_bytes = 0U;
  sp.sel_stride = 0U;
  sp.qproj_cpu = nullptr;
  sp.qproj_va = 0U;
  sp.qproj_bytes = 0U;
  sp.qproj_stride = 0U;
  sp.unified_pids_cpu = nullptr;
  sp.unified_pids_va = 0U;
  sp.unified_pids_bytes = 0U;
  sp.desc_cpu = nullptr;
  sp.desc_va = 0U;
  sp.desc_bytes = 0U;
  sp.desc_cursor = 0U;
  sp.cap_desc_cpu = nullptr;
  sp.cap_desc_va = 0U;
  sp.cap_desc_bytes = 0U;
  sp.cap_slot_used_mask = 0U;
  sp.scratch_max_pages = 0U;
  sp.scratch_max_streams = 0U;
  sp.graphs = {};
  sp.pages_allocated.store(0U, std::memory_order_relaxed);
  sp.first_lm_va.store(0U, std::memory_order_relaxed);
  sp.gen = gen;
}

bool ensure_gpu_sparse_scratch(std::uint32_t need_pages, std::uint32_t need_streams) noexcept {
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen || need_pages == 0U || need_pages > 4096U || need_streams == 0U ||
      need_streams > GpuSparseState::kMaxBatchStreams) {
    return false;
  }
  reset_gpu_sparse_on_gen(gen);
  auto& sp = g_gpu_sparse;

  std::uint32_t alloc_pages = std::max<std::uint32_t>(256U, sp.scratch_max_pages);
  while (alloc_pages < need_pages && alloc_pages < 4096U) alloc_pages <<= 1U;
  if (alloc_pages < need_pages) alloc_pages = need_pages;
  const std::uint32_t alloc_streams = std::max(need_streams, sp.scratch_max_streams);

  if (sp.scores_cpu == nullptr || sp.scratch_max_pages < need_pages ||
      sp.scratch_max_streams < need_streams) {
    if (g_tls_capturing) return false;
    if (sp.scores_cpu != nullptr) {
      if (!mf_vk_queue_flush()) return false;
      (void)mf_vk_direct_free(sp.scores_cpu, sp.scores_bytes);
      (void)mf_vk_direct_free(sp.sel_cpu, sp.sel_bytes);
      sp.scores_cpu = nullptr;
      sp.sel_cpu = nullptr;
    }
    if (sp.qproj_cpu != nullptr && sp.scratch_max_streams < alloc_streams) {
      if (!mf_vk_queue_flush()) return false;
      (void)mf_vk_direct_free(sp.qproj_cpu, sp.qproj_bytes);
      sp.qproj_cpu = nullptr;
      sp.qproj_va = 0U;
      sp.qproj_bytes = 0U;
    }
    const std::size_t s_stride =
        std::max<std::size_t>(((static_cast<std::size_t>(alloc_pages) * sizeof(float)) + 255ULL) & ~255ULL, 256ULL);
    const std::size_t i_stride =
        std::max<std::size_t>(((static_cast<std::size_t>(alloc_pages) * sizeof(std::int32_t)) + 255ULL) & ~255ULL, 256ULL);
    const std::size_t sb = std::max<std::size_t>(s_stride * alloc_streams, 4096ULL);
    const std::size_t ib = std::max<std::size_t>(i_stride * alloc_streams, 4096ULL);
    if (alloc_internal(sb, false, &sp.scores_cpu, &sp.scores_va) != 0 ||
        alloc_internal(ib, false, &sp.sel_cpu, &sp.sel_va) != 0) {
      return false;
    }
    if (sp.qproj_cpu == nullptr) {
      constexpr std::size_t kQprojStride = 64U * 128U * sizeof(float);
      const std::size_t qb = kQprojStride * alloc_streams;
      if (alloc_internal(qb, false, &sp.qproj_cpu, &sp.qproj_va) != 0) {
        return false;
      }
      sp.qproj_bytes = qb;
      sp.qproj_stride = kQprojStride;
    }
    if (sp.unified_pids_cpu == nullptr) {
      constexpr std::size_t kUnifiedPidsBytes =
          static_cast<std::size_t>(GpuSparseState::kMaxBatchStreams) * 16384ULL;
      if (alloc_internal(kUnifiedPidsBytes, false, &sp.unified_pids_cpu, &sp.unified_pids_va) != 0) {
        return false;
      }
      sp.unified_pids_bytes = kUnifiedPidsBytes;
    }
    sp.scores_bytes = sb;
    sp.scores_stride = s_stride;
    sp.sel_bytes = ib;
    sp.sel_stride = i_stride;
    sp.scratch_max_pages = alloc_pages;
    sp.scratch_max_streams = alloc_streams;
  }
  return true;
}

bool ensure_gpu_sparse_capture_desc_slab() noexcept {
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return false;
  reset_gpu_sparse_on_gen(gen);
  auto& sp = g_gpu_sparse;
  if (sp.cap_desc_cpu != nullptr && sp.cap_desc_va != 0U) {
    return true;
  }
  const std::size_t total_bytes = static_cast<std::size_t>(GpuSparseState::kCaptureGraphSlots) *
                                  GpuSparseState::kCaptureDescPerGraph *
                                  GpuSparseState::kDescSlotBytes;
  if (alloc_internal(total_bytes, true, &sp.cap_desc_cpu, &sp.cap_desc_va) != 0) {
    return false;
  }
  sp.cap_desc_bytes = total_bytes;
  return true;
}

bool alloc_gpu_sparse_desc_slot(std::uint64_t** out_cpu, std::uint64_t* out_va) noexcept {
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return false;
  reset_gpu_sparse_on_gen(gen);
  auto& sp = g_gpu_sparse;
  if (g_tls_capturing) {
    if (sp.cap_desc_cpu == nullptr || sp.cap_desc_va == 0U ||
        g_tls_capture_desc_cursor >= GpuSparseState::kCaptureDescPerGraph) {
      return false;
    }
    const std::uint32_t gslot = g_tls_capture_slot % GpuSparseState::kCaptureGraphSlots;
    const std::uint32_t slot =
        gslot * GpuSparseState::kCaptureDescPerGraph + g_tls_capture_desc_cursor++;
    const std::size_t byte_off = static_cast<std::size_t>(slot) * GpuSparseState::kDescSlotBytes;
    *out_cpu =
        reinterpret_cast<std::uint64_t*>(static_cast<std::uint8_t*>(sp.cap_desc_cpu) + byte_off);
    *out_va = sp.cap_desc_va + byte_off;
    return true;
  }
  if (sp.desc_cpu == nullptr || sp.desc_va == 0U) {
    const std::size_t total_bytes =
        static_cast<std::size_t>(GpuSparseState::kDescRingSlots) * GpuSparseState::kDescSlotBytes;
    if (alloc_internal(total_bytes, true, &sp.desc_cpu, &sp.desc_va) != 0) {
      return false;
    }
    sp.desc_bytes = total_bytes;
    sp.desc_cursor = 0U;
  }
  const std::uint32_t slot = sp.desc_cursor;
  sp.desc_cursor = (slot + 1U) % GpuSparseState::kDescRingSlots;
  const std::size_t byte_off = static_cast<std::size_t>(slot) * GpuSparseState::kDescSlotBytes;
  *out_cpu = reinterpret_cast<std::uint64_t*>(static_cast<std::uint8_t*>(sp.desc_cpu) + byte_off);
  *out_va = sp.desc_va + byte_off;
  return true;
}

GpuSparseLayerEntry* ensure_gpu_sparse_layer(std::uint64_t k_va, std::uint32_t need_pages,
                                             std::uint32_t need_streams = 1U) noexcept {
  auto& sp = g_gpu_sparse;
  for (std::uint32_t i = 0U; i < sp.kv_cap_hint_count; ++i) {
    if (sp.kv_cap_hints[i].dst_va == k_va) {
      if (sp.kv_cap_hints[i].pages > need_pages && sp.kv_cap_hints[i].pages <= 16384U) {
        need_pages = sp.kv_cap_hints[i].pages;
      }
      break;
    }
  }
  if (!ensure_gpu_sparse_scratch(need_pages, need_streams)) return nullptr;
  std::uint32_t alloc_pages = 256U;
  while (alloc_pages < need_pages && alloc_pages < 4096U) alloc_pages <<= 1U;
  if (alloc_pages < need_pages) alloc_pages = need_pages;

  GpuSparseLayerEntry* slot = nullptr;
  for (std::uint32_t i = 0U; i < sp.num_layers; ++i) {
    if (sp.layers[i].k_va == k_va) {
      slot = &sp.layers[i];
      break;
    }
  }
  if (slot == nullptr) {
    if (g_tls_capturing || sp.num_layers >= GpuSparseState::kMaxLayers) return nullptr;
    slot = &sp.layers[sp.num_layers++];
    slot->k_va = k_va;
    slot->k_span_bytes = 0U;
    slot->fp_bound_capture_seq = 0U;
    slot->tracked_k = false;
    slot->fast_fp_disabled = false;
    auto& s = state();
    std::shared_lock lock(s.alloc_mu);
    for (const auto& r : s.allocs) {
      if (k_va >= r.va_begin && k_va < r.va_end) {
        slot->tracked_k = r.sparse_tracked;
        break;
      }
    }
  }

  if (slot->lm_cpu == nullptr || slot->max_pages < need_pages) {
    if (g_tls_capturing) return nullptr;
    if (slot->lm_cpu != nullptr) {
      if (!mf_vk_queue_flush()) return nullptr;
      sp.pages_allocated.fetch_sub(slot->max_pages, std::memory_order_relaxed);
      (void)mf_vk_direct_free(slot->lm_cpu, slot->lm_bytes);
      (void)mf_vk_direct_free(slot->fp_cpu, slot->fp_bytes);
      slot->lm_cpu = nullptr;
      slot->fp_cpu = nullptr;
      slot->max_pages = 0U;
    }
    const std::size_t lmb = static_cast<std::size_t>(alloc_pages) * 128U * sizeof(std::uint16_t);
    const std::size_t fpb = std::max<std::size_t>(alloc_pages * sizeof(std::uint32_t), 4096U);
    if (alloc_internal(lmb, false, &slot->lm_cpu, &slot->lm_va) != 0 ||
        alloc_internal(fpb, false, &slot->fp_cpu, &slot->fp_va) != 0) {
      return nullptr;
    }
    std::memset(slot->fp_cpu, 0, fpb);
    slot->lm_bytes = lmb;
    slot->fp_bytes = fpb;
    slot->max_pages = alloc_pages;
    slot->warm_pages = 0U;
    slot->fp_bound_capture_seq = 0U;
    sp.pages_allocated.fetch_add(alloc_pages, std::memory_order_relaxed);
    if (sp.first_lm_va.load(std::memory_order_relaxed) == 0U) {
      sp.first_lm_va.store(slot->lm_va, std::memory_order_relaxed);
    }
  }
  return slot;
}

inline std::uint64_t sparse_k_span_bytes_for_req(const mf_compute_attention_request* req,
                                                 std::uint32_t eff_mask_pass) noexcept {
  const bool split_kv = (eff_mask_pass & 512U) != 0U;
  const bool k_q8 = (eff_mask_pass & 4U) != 0U;
  const bool k_q4 = (eff_mask_pass & 8U) != 0U;
  const std::uint64_t elem_b =
      split_kv ? (k_q8 ? 136ULL : (k_q4 ? 72ULL : 256ULL)) : ((k_q8 || k_q4) ? 1ULL : 2ULL);
  const std::uint64_t rows_span = static_cast<std::uint64_t>(req->n_kv) * req->kv_st_k * elem_b;
  const std::uint64_t heads_span =
      static_cast<std::uint64_t>(req->n_head_kv) * req->kv_st_g * elem_b;
  return std::max(rows_span, heads_span);
}

inline std::uint32_t resolve_sparse_fast_fp_bit(const GpuSparseLayerEntry* ly) noexcept {
  static int fast_fp_cached = -1;
  if (fast_fp_cached < 0) {
    const char* env = std::getenv("MF_METAFLUX_SPARSE_FAST_FP");
    fast_fp_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
  }
  if (fast_fp_cached == 0 || ly == nullptr || !ly->tracked_k || ly->fast_fp_disabled) {
    return 0U;
  }
  if (g_tls_capturing && ly->fp_bound_capture_seq != g_tls_capture_seq) {
    return 0U;
  }
  return 1048576U;
}

std::uint64_t find_sparse_fp_va_for_k_scatter(std::uint64_t dst_va, std::uint32_t kv_dst_rows,
                                              std::uint64_t dst_stride) noexcept {
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen || dst_va == 0U || kv_dst_rows == 0U || dst_stride == 0U) {
    return 0U;
  }
  reset_gpu_sparse_on_gen(gen);
  const std::uint32_t need_kv_pages = div_ceil(kv_dst_rows, 64U);
  if (need_kv_pages <= 16384U) {
    bool found_hint = false;
    for (std::uint32_t i = 0U; i < g_gpu_sparse.kv_cap_hint_count; ++i) {
      if (g_gpu_sparse.kv_cap_hints[i].dst_va == dst_va) {
        if (need_kv_pages > g_gpu_sparse.kv_cap_hints[i].pages) {
          g_gpu_sparse.kv_cap_hints[i].pages = need_kv_pages;
        }
        found_hint = true;
        break;
      }
    }
    if (!found_hint && g_gpu_sparse.kv_cap_hint_count < g_gpu_sparse.kv_cap_hints.size()) {
      g_gpu_sparse.kv_cap_hints[g_gpu_sparse.kv_cap_hint_count++] = {dst_va, need_kv_pages};
    }
  }
  if (g_gpu_sparse.num_layers == 0U) {
    return 0U;
  }
  const std::uint64_t write_end = dst_va + static_cast<std::uint64_t>(kv_dst_rows) * dst_stride;
  GpuSparseLayerEntry* unique_match = nullptr;
  std::uint32_t overlap_count = 0U;
  for (std::uint32_t i = 0U; i < g_gpu_sparse.num_layers; ++i) {
    auto& ly = g_gpu_sparse.layers[i];
    if (ly.k_va == 0U) continue;
    const std::uint64_t ly_end = ly.k_va + std::max<std::uint64_t>(ly.k_span_bytes, 1ULL);
    if (ly.k_va < write_end && dst_va < ly_end) {
      ++overlap_count;
      unique_match = &ly;
    }
  }
  if (overlap_count == 0U) {
    return 0U;
  }
  if (overlap_count == 1U && unique_match->k_va == dst_va && !unique_match->fast_fp_disabled) {
    if (need_kv_pages > unique_match->max_pages && need_kv_pages <= 16384U && !g_tls_capturing) {
      unique_match = ensure_gpu_sparse_layer(dst_va, need_kv_pages);
    }
    if (unique_match != nullptr && unique_match->fp_va != 0U &&
        need_kv_pages <= unique_match->max_pages) {
      unique_match->k_span_bytes = std::max(
          unique_match->k_span_bytes, static_cast<std::uint64_t>(kv_dst_rows) * dst_stride);
      if (g_tls_capturing) {
        unique_match->fp_bound_capture_seq = g_tls_capture_seq;
      }
      return unique_match->fp_va;
    }
  }
  for (std::uint32_t i = 0U; i < g_gpu_sparse.num_layers; ++i) {
    auto& ly = g_gpu_sparse.layers[i];
    if (ly.k_va == 0U) continue;
    const std::uint64_t ly_end = ly.k_va + std::max<std::uint64_t>(ly.k_span_bytes, 1ULL);
    if (ly.k_va < write_end && dst_va < ly_end) {
      ly.fast_fp_disabled = true;
      ly.warm_pages = 0U;
    }
  }
  return 0U;
}

void disable_sparse_fast_fp_for_k_range(std::uint64_t dst_va, std::uint64_t bytes) noexcept {
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen || g_gpu_sparse.gen != gen || g_gpu_sparse.num_layers == 0U || dst_va == 0U ||
      bytes == 0U) {
    return;
  }
  const std::uint64_t write_end = dst_va + bytes;
  for (std::uint32_t i = 0U; i < g_gpu_sparse.num_layers; ++i) {
    auto& ly = g_gpu_sparse.layers[i];
    if (ly.k_va == 0U) continue;
    const std::uint64_t ly_end = ly.k_va + std::max<std::uint64_t>(ly.k_span_bytes, 1ULL);
    if (ly.k_va < write_end && dst_va < ly_end) {
      ly.fast_fp_disabled = true;
      ly.warm_pages = 0U;
    }
  }
}

inline std::uint32_t select_coopmat_pack_heads(std::uint32_t n_q, std::uint32_t group) noexcept {
  if (n_q <= 16U && group >= 4U) {
    return 4U;
  }
  if (n_q <= 32U && group >= 2U) {
    return 2U;
  }
  return 1U;
}

inline std::uint32_t select_coopmat128_pack_heads(std::uint32_t n_q, std::uint32_t group) noexcept {
  if (n_q <= 16U && group >= 5U) {
    return 8U;
  }
  if (n_q <= 32U && group >= 3U) {
    return 4U;
  }
  if (n_q <= 64U && group >= 2U) {
    return 2U;
  }
  return 1U;
}

bool try_dispatch_gpu_sparse_attention(const mf_compute_attention_request* req,
                                       std::uint64_t sinks_va, std::uint64_t ranges_va,
                                       std::uint64_t step_params_va,
                                       std::uint32_t eff_mask_pass,
                                       const PcFlashAttnGqa128& base_pc,
                                       std::uint32_t q_chunks,
                                       std::uint64_t had_addr = 0U,
                                       std::uint32_t had_flags = 0U) noexcept {
  const auto& cfg = gpu_sparse_config();
  const bool active_for_nq = cfg.enabled || (cfg.paged_suffix_enabled && req->n_q > 1U);
  if (!active_for_nq || req->n_q == 0U || req->n_q > 64U || req->n_kv < cfg.min_ctx_tokens) {
    return false;
  }
  if (req->n_q > 1U && req->n_kv < req->n_q * 16U) {
    return false;
  }
  const std::uint32_t launch_pages = div_ceil(req->n_kv, 64U);
  const std::uint32_t eff_top_k_cold =
      (req->n_q > 1U && !cfg.top_k_explicit) ? std::max<std::uint32_t>(cfg.top_k_cold, 40U)
                                             : cfg.top_k_cold;
  const std::uint32_t total_k = cfg.sink_pages + eff_top_k_cold + cfg.recent_pages;
  if (launch_pages <= total_k || total_k == 0U || total_k > 1024U) {
    return false;
  }
  GpuSparseLayerEntry* layer = ensure_gpu_sparse_layer(req->k, launch_pages);
  if (layer == nullptr) {
    return false;
  }
  layer->k_span_bytes =
      std::max(layer->k_span_bytes, sparse_k_span_bytes_for_req(req, eff_mask_pass));

  const std::uint32_t group = req->n_head / req->n_head_kv;
  const std::uint32_t pack_heads = select_coopmat_pack_heads(req->n_q, group);
  const std::uint32_t min_sparse_coopmat_nq = (pack_heads >= 4U) ? 4U : 8U;
  std::uint64_t coopmat_had_sinks = 0U;
  const bool sparse_cm_fast_q8k_q4v =
      ((eff_mask_pass & (2U | 4U | 8U | 32U | 128U | 256U | 512U | 32768U)) ==
       (2U | 4U | 256U | 512U));
  bool sparse_cm_fwht64 = false;
  if (had_addr != 0U && req->n_q != 1U) {
    if (had_flags == 4096U && sinks_va == 0U &&
        (step_params_va == 0U || (step_params_va & 1ULL) == 0ULL) &&
        req->n_q >= min_sparse_coopmat_nq && state().coopmat_fp16 &&
        sparse_cm_fast_q8k_q4v && attn_mask_prefers_prefill_coopmat(req)) {
      std::uint64_t comb_had_unused = 0U;
      std::uint32_t comb_flags_unused = 0U;
      resolve_attn_hadamard(had_addr, had_flags, &comb_had_unused, &comb_flags_unused,
                            &coopmat_had_sinks);
      if ((coopmat_had_sinks & 1ULL) != 0ULL) {
        sparse_cm_fwht64 = true;
      }
    }
    if (!sparse_cm_fwht64) {
      return false;
    }
  }
  const bool use_sparse_coopmat =
      (had_addr == 0U || sparse_cm_fwht64) && (req->n_q >= min_sparse_coopmat_nq) &&
      (sinks_va == 0U) && state().coopmat_fp16 &&
      attn_mask_prefers_prefill_coopmat(req);

  const bool use_sparse_wmma_decode =
      !use_sparse_coopmat && state().coopmat_fp16 && req->n_q == 1U && group >= 2U &&
      group <= 16U && (eff_mask_pass & 64U) == 0U;
  std::uint32_t num_splits = 1U;
  if (!use_sparse_coopmat) {
    const std::uint32_t base_wgs = req->n_head_kv * q_chunks * req->n_q;
    /* Match exact 2-WGs/CU single-wave occupancy for WMMA sparse decode (e.g. 24 WGs =
     * 4 KV heads x 6 splits on 12-CU RDNA3, avoiding the unbalanced 32-WG 3rd tail wave
     * and cutting split scratch & combine traffic by 25%). */
    const std::uint32_t wanted_splits =
        use_sparse_wmma_decode
            ? std::clamp<std::uint32_t>((state().cu_count * 2U) / req->n_head_kv, 1U, 8U)
            : ((req->n_q == 1U)
                   ? 8U
                   : std::max<std::uint32_t>(
                         1U, std::min<std::uint32_t>(
                                 8U, div_ceil(48U, std::max<std::uint32_t>(1U, base_wgs)))));
    num_splits = std::min<std::uint32_t>(wanted_splits, total_k);
    const std::size_t scratch_needed =
        static_cast<std::size_t>(req->n_q) * static_cast<std::size_t>(req->n_head) *
        static_cast<std::size_t>(num_splits) * 132U * sizeof(float);
    if (!ensure_attn_split_scratch_buf(scratch_needed)) {
      return false;
    }
  }

  // Stage 1+2: Fused single-pass Stream-Per-WG landmark scorer + in-LDS radix Top-K for n_q == 1
  // (up to 131,072 tokens / 2048 pages): reads Q 1x, eliminates deep_select_topk_f32 + barrier!
  // On cold Turn-1 after slot restore (warm_pages + 16 < launch_pages), fan out across all
  // launch_pages WGs via SH_KV_SPARSE_SCORE_F16 so all 12 CUs rebuild landmarks in parallel!
  const bool warm_single_slot = g_tls_capturing || (layer->warm_pages + 16U >= launch_pages);
  if (req->n_q == 1U && launch_pages <= 2048U && warm_single_slot) {
    PcKvSparseScoreF16 fpc{};
    fpc.q_addr = req->q;
    fpc.k_addr = req->k;
    fpc.ranges_addr = ranges_va;
    fpc.step_params_addr = step_params_va;
    fpc.landmarks_addr = layer->lm_va;
    fpc.meta_fp_addr = layer->fp_va;
    fpc.scores_addr = g_gpu_sparse.sel_va;
    fpc.n_kv = req->n_kv;
    fpc.n_head = req->n_head;
    fpc.n_head_kv = req->n_head_kv;
    fpc.q_st_h = req->q_st_h;
    fpc.kv_st_k = req->kv_st_k;
    fpc.kv_st_g = req->kv_st_g;
    fpc.max_pages = launch_pages;
    fpc.sink_pages = cfg.sink_pages;
    fpc.recent_pages = cfg.recent_pages;
    fpc.flags =
        (eff_mask_pass & (1U | 4U | 8U | 512U)) | resolve_sparse_fast_fp_bit(layer);
    fpc.n_q = total_k;
    fpc.q_st_t = req->q_st_t;
    const ShaderId topk_sh =
        (launch_pages > 1024U) ? SH_KV_SPARSE_SCORE_TOPK_2048 : SH_KV_SPARSE_SCORE_TOPK;
    if (!submit_shader(topk_sh, &fpc, sizeof(fpc), 1U, 1U, 1U, false, false)) {
      return false;
    }
    if (!g_tls_capturing) {
      layer->warm_pages = std::max(layer->warm_pages, launch_pages);
    }
  } else {
    // Stage 1: GPU-resident landmark cache update + GQA subspace-isolated page scoring.
    // For multi-query suffixes (n_q > 1), pre-project & L2-normalize all n_q queries ONCE into
    // L1/L2-hot qproj_va (32 KiB) so all page workgroups do coalesced 4-token-batched dot products.
    const bool use_qproj = (req->n_q > 1U && g_gpu_sparse.qproj_va != 0U);
    if (use_qproj) {
      PcKvSparseScoreF16 qp_pc{};
      qp_pc.q_addr = req->q;
      qp_pc.scores_addr = g_gpu_sparse.qproj_va;
      qp_pc.n_kv = req->n_kv;
      qp_pc.n_head = req->n_head;
      qp_pc.n_head_kv = req->n_head_kv;
      qp_pc.q_st_h = req->q_st_h;
      qp_pc.max_pages = req->n_q;
      qp_pc.flags = 2048U;
      qp_pc.n_q = req->n_q;
      qp_pc.q_st_t = req->q_st_t;
      if (!submit_shader(SH_KV_SPARSE_SCORE_F16, &qp_pc, sizeof(qp_pc), req->n_q, 1U, 1U, false,
                         false)) {
        return false;
      }
    }

    PcKvSparseScoreF16 sc_pc{};
    sc_pc.q_addr = use_qproj ? g_gpu_sparse.qproj_va : req->q;
    sc_pc.k_addr = req->k;
    sc_pc.ranges_addr = ranges_va;
    sc_pc.step_params_addr = step_params_va;
    sc_pc.landmarks_addr = layer->lm_va;
    sc_pc.meta_fp_addr = layer->fp_va;
    sc_pc.scores_addr = g_gpu_sparse.scores_va;
    sc_pc.n_kv = req->n_kv;
    sc_pc.n_head = req->n_head;
    sc_pc.n_head_kv = req->n_head_kv;
    sc_pc.q_st_h = req->q_st_h;
    sc_pc.kv_st_k = req->kv_st_k;
    sc_pc.kv_st_g = req->kv_st_g;
    sc_pc.max_pages = launch_pages;
    sc_pc.sink_pages = cfg.sink_pages;
    sc_pc.recent_pages = cfg.recent_pages;
    sc_pc.flags = (eff_mask_pass & (1U | 4U | 8U | 512U)) | (use_qproj ? 4096U : 0U);
    sc_pc.n_q = req->n_q;
    sc_pc.q_st_t = req->q_st_t;
    if (!submit_shader(SH_KV_SPARSE_SCORE_F16, &sc_pc, sizeof(sc_pc), launch_pages, 1U, 1U, false,
                       false)) {
      return false;
    }

    // Stage 2: Exact single-pass DeepSelect radix Top-K emitting ascending page IDs.
    PcDeepSelectTopkF32 tk_pc{};
    tk_pc.src_addr = g_gpu_sparse.scores_va;
    tk_pc.dst_idx_addr = g_gpu_sparse.sel_va;
    tk_pc.dst_vals_addr = 0U;
    tk_pc.rows = 1U;
    tk_pc.cols = launch_pages;
    tk_pc.k = total_k;
    tk_pc.src_stride_elems = launch_pages;
    tk_pc.dst_stride_elems = total_k;
    tk_pc.flags = 1U;
    if (!submit_shader(SH_DEEP_SELECT_TOPK_F32, &tk_pc, sizeof(tk_pc), 1U, 1U, 1U, false, false)) {
      return false;
    }
    if (!g_tls_capturing) {
      layer->warm_pages = std::max(layer->warm_pages, launch_pages);
    }
  }

  if (use_sparse_coopmat) {
    // Stage 3 (Fast Path, n_q >= 4 with GQA-grouped pack_heads=2/4): Indirect page-table Sparse
    // WMMA CoopMat FlashAttention-2 — packs 2..4 GQA query heads per WG so all subgroups stay
    // active and share 1 cooperative K/V load+dequant per tile with zero combine pass!
    const std::uint32_t br_eff = 64U / pack_heads;
    const std::uint32_t pack_bit =
        (pack_heads == 4U) ? 8192U : ((pack_heads == 2U) ? 4096U : 0U);
    const std::uint32_t gy =
        (pack_heads > 1U) ? (req->n_head_kv * div_ceil(group, pack_heads)) : req->n_head;
    PcFlashAttnGqa128 spc = base_pc;
    spc.sinks_addr = g_gpu_sparse.sel_va; // repurposed as selected_pages_addr
    if (sparse_cm_fwht64) {
      if (step_params_va != 0U) {
        // UniGraph capture/replay: step_params_va is 8-byte aligned (bit0 == 0), so pass live
        // dynamic step_params_addr and carry floatBitsToUint(fwht_sc) in the otherwise-ignored pc.n_kv.
        spc.step_params_addr = step_params_va;
        spc.n_kv = static_cast<std::uint32_t>(coopmat_had_sinks >> 32ULL);
      } else {
        spc.step_params_addr = coopmat_had_sinks; // carries (fwht_sc << 32) | 1 for SPEC=4u
      }
    }
    spc.mask_pass = (eff_mask_pass & 0xFFFFU) | 1024U | pack_bit |
                    (sparse_cm_fwht64 ? 16384U : 0U) | (total_k << 16U);
    const ShaderId sparse_cm_sh = sparse_cm_fwht64
                                      ? SH_FLASH_ATTN_GQA128_COOPMAT_SPARSE_Q8K_Q4V_FWHT64_SINGLE
                                      : SH_FLASH_ATTN_GQA128_COOPMAT;
    if (!submit_shader(sparse_cm_sh, &spc, sizeof(spc), div_ceil(req->n_q, br_eff),
                       gy, 1U, false, true)) {
      return false;
    }
  } else {
    // Stage 3: Indirect page-table Sparse Split-KV FlashDecoding directly over live K/V/Mask.
    const bool sparse_fast_q8k_q4v =
        ((eff_mask_pass & (4U | 8U | 128U | 256U | 512U)) == (4U | 256U | 512U));
    const ShaderId sparse_sh = use_sparse_wmma_decode
        ? (sparse_fast_q8k_q4v ? SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V
                               : SH_FLASH_ATTN_GQA128_SPARSE_WMMA)
        : SH_FLASH_ATTN_GQA128_SPARSE;
    const std::uint32_t sparse_gx =
        use_sparse_wmma_decode ? req->n_head_kv : (req->n_head_kv * q_chunks);
    PcFlashAttnGqa128 spc = base_pc;
    spc.out_addr = g_attn_split_scratch_tls.va;
    spc.sinks_addr = g_gpu_sparse.sel_va; // repurposed as selected_pages_addr
    spc.mask_pass = (eff_mask_pass & 0xFFFFU) | (total_k << 16U);
    if (!submit_shader(sparse_sh, &spc, sizeof(spc), sparse_gx, req->n_q, num_splits, false,
                       false)) {
      return false;
    }

    // Stage 4: Standard Split-KV combine (supports F32/F16 out + sinks + optional fused O_had/FWHT).
    std::uint64_t comb_had_field = had_addr;
    std::uint32_t comb_had_flags = had_flags;
    std::uint64_t coopmat_sinks_unused = 0U;
    resolve_attn_hadamard(had_addr, had_flags, &comb_had_field, &comb_had_flags,
                          &coopmat_sinks_unused);
    PcFlashAttnCombine cpc{};
    cpc.out_addr = req->out;
    cpc.scratch_addr = g_attn_split_scratch_tls.va;
    cpc.sinks_addr = sinks_va;
    cpc.had_addr = comb_had_field;
    cpc.n_head = req->n_head;
    cpc.n_q = req->n_q;
    cpc.num_splits = num_splits;
    cpc.out_st_h = req->out_st_h;
    cpc.out_st_t = req->out_st_t;
    cpc.flags = eff_mask_pass | comb_had_flags;
    if (!submit_shader(SH_FLASH_ATTN_GQA128_COMBINE, &cpc, sizeof(cpc), req->n_head, req->n_q, 1U,
                       false, true)) {
      return false;
    }
  }

  const std::uint64_t sel_tokens = static_cast<std::uint64_t>(total_k) * 64ULL;
  if (g_tls_capturing) {
    g_tls_cap_sparse_dispatches += 1U;
    g_tls_cap_sparse_eval += req->n_kv;
    g_tls_cap_sparse_sel += sel_tokens;
  } else {
    g_gpu_sparse.dispatches.fetch_add(1U, std::memory_order_relaxed);
    g_gpu_sparse.tokens_eval.fetch_add(req->n_kv, std::memory_order_relaxed);
    g_gpu_sparse.tokens_sel.fetch_add(sel_tokens, std::memory_order_relaxed);
  }
  return true;
}

struct UnifiedPidsTlsCache {
  std::uint64_t gen = 0U;
  std::uint64_t epoch = 0U;
  std::uint64_t mask = 0U;
  std::uint32_t n_q = 0U;
  std::uint32_t n_kv = 0U;
  std::uint32_t st = 0U;
  std::uint32_t mode = 0U;
  std::uint32_t entries = 0U;
  std::uint32_t cap_slot = 0U;
  bool capturing = false;
  bool valid = false;
};
thread_local UnifiedPidsTlsCache g_unified_pids_tls{};

std::uint32_t resolve_unified_pids_cache_flags(const mf_compute_attention_request* req,
                                               std::uint32_t mode, std::uint32_t num_entries,
                                               std::uint64_t* out_va) noexcept {
  *out_va = 0U;
  static int pids_cache_cached = -1;
  if (pids_cache_cached < 0) {
    const char* env = std::getenv("MF_METAFLUX_UNIFIED_PIDS_CACHE");
    pids_cache_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
  }
  if (pids_cache_cached == 0 || g_gpu_sparse.unified_pids_va == 0U ||
      (!g_tls_graph_async && !g_tls_capturing) || req == nullptr || num_entries == 0U ||
      num_entries > GpuSparseState::kMaxBatchStreams) {
    return 0U;
  }
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return 0U;
  const std::uint64_t epoch =
      mf_vk_queue_flushes() ^ (mf_vk_queue_graph_epoch() * UINT64_C(0x9e3779b97f4a7c15));
  const std::uint32_t cap_slot = g_tls_capturing ? g_tls_capture_slot : 0U;
  auto& pc = g_unified_pids_tls;
  *out_va = g_gpu_sparse.unified_pids_va;
  if (pc.valid && pc.gen == gen && pc.epoch == epoch && pc.mask == req->mask &&
      pc.n_q == req->n_q && pc.n_kv == req->n_kv && pc.st == req->mask_st_t &&
      pc.mode == mode && pc.entries == num_entries && pc.capturing == g_tls_capturing &&
      pc.cap_slot == cap_slot) {
    return 262144U; // bit 18: cache_pids_read (Layers 1..27 skip mask scan & compaction!)
  }
  pc.gen = gen;
  pc.epoch = epoch;
  pc.mask = req->mask;
  pc.n_q = req->n_q;
  pc.n_kv = req->n_kv;
  pc.st = req->mask_st_t;
  pc.mode = mode;
  pc.entries = num_entries;
  pc.capturing = g_tls_capturing;
  pc.cap_slot = cap_slot;
  pc.valid = true;
  return 131072U; // bit 17: cache_pids_write (Layer 0 compacts mask once & caches for Layers 1..27)
}

bool try_dispatch_gpu_sparse_attention_unified(
    const mf_compute_attention_request* req, std::uint64_t sinks_va, std::uint64_t ranges_va,
    std::uint64_t step_params_va, std::uint32_t eff_mask_pass,
    std::uint64_t had_addr = 0U, std::uint32_t had_flags = 0U) noexcept {
  static int unified_wmma_cached = -1;
  if (unified_wmma_cached < 0) {
    const char* env = std::getenv("MF_METAFLUX_UNIFIED_SPARSE_WMMA");
    unified_wmma_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
  }
  if (unified_wmma_cached == 0 || !state().coopmat_fp16 || req == nullptr || sinks_va != 0U ||
      req->mask == 0U || (req->mask & 3ULL) != 0ULL || (req->mask_st_t & 1U) != 0U ||
      req->n_q == 0U || req->n_q > GpuSparseState::kMaxBatchStreams || req->n_kv == 0U) {
    return false;
  }
  const std::uint32_t group = req->n_head / req->n_head_kv;
  const bool sparse_fast_q8k_q4v =
      ((eff_mask_pass & (4U | 8U | 128U | 256U | 512U)) == (4U | 256U | 512U));
  if (group < 2U || group > 16U || !sparse_fast_q8k_q4v || (eff_mask_pass & 64U) != 0U) {
    return false;
  }
  const auto& cfg = gpu_sparse_config();
  const std::uint32_t launch_pages = div_ceil(req->n_kv, 64U);
  if (launch_pages == 0U || launch_pages > 4096U) {
    return false;
  }
  const bool use_sparse_budget = cfg.enabled && (req->n_kv >= cfg.min_ctx_tokens);
  const std::uint32_t n_q = req->n_q;
  const std::uint32_t wmma_direct_min_wgs = std::max<std::uint32_t>(1U, state().cu_count);
  const bool direct_preferred = (req->n_head_kv * n_q) >= wmma_direct_min_wgs;
  if (!use_sparse_budget && (!direct_preferred || launch_pages > 1024U)) {
    return false;
  }
  const std::uint32_t total_k =
      use_sparse_budget
          ? std::min<std::uint32_t>(launch_pages, cfg.sink_pages + cfg.top_k_cold + cfg.recent_pages)
          : std::min<std::uint32_t>(launch_pages, 1024U);
  if (total_k == 0U || total_k > 1024U) {
    return false;
  }

  std::uint64_t comb_had_field = had_addr;
  std::uint32_t comb_had_flags = had_flags;
  std::uint64_t direct_had_sinks = 0U;
  if (had_addr != 0U) {
    resolve_attn_hadamard(had_addr, had_flags, &comb_had_field, &comb_had_flags,
                          &direct_had_sinks);
  }
  const bool wmma_direct_had_ok =
      (had_addr == 0U) || (had_flags == 4096U && (direct_had_sinks & 1ULL) != 0ULL);
  const bool direct_sparse_out = direct_preferred && wmma_direct_had_ok;
  if (!direct_sparse_out && !use_sparse_budget) {
    return false;
  }

  GpuSparseLayerEntry* layer = ensure_gpu_sparse_layer(req->k, launch_pages, n_q);
  if (layer == nullptr) {
    return false;
  }
  layer->k_span_bytes =
      std::max(layer->k_span_bytes, sparse_k_span_bytes_for_req(req, eff_mask_pass));
  const std::uint32_t max_pages_cap = std::min<std::uint32_t>(layer->max_pages, 4096U);

  std::uint32_t num_splits = 1U;
  std::size_t split_stride = 0U;
  if (!direct_sparse_out) {
    const std::uint32_t total_base_wgs = std::max<std::uint32_t>(1U, req->n_head_kv * n_q);
    const std::uint32_t wanted_splits =
        std::clamp<std::uint32_t>(div_ceil(state().cu_count * 2U, total_base_wgs), 1U, 8U);
    num_splits = std::min<std::uint32_t>(wanted_splits, total_k);
    const std::size_t one_scratch =
        static_cast<std::size_t>(req->n_head) * static_cast<std::size_t>(num_splits) *
        132U * sizeof(float);
    split_stride = (one_scratch + 255ULL) & ~255ULL;
    if (!ensure_attn_split_scratch_buf(split_stride * n_q)) {
      return false;
    }
  }

  const std::uint64_t out_elem_b = ((eff_mask_pass & 2U) != 0U) ? 2ULL : 4ULL;
  const std::uint64_t out_stride_q = static_cast<std::uint64_t>(req->out_st_t) * out_elem_b;
  const std::uint64_t q_stride_q = static_cast<std::uint64_t>(req->q_st_t) * sizeof(float);

  // Stage 1+2: Single-dispatch mask-aware unified-KV page compaction + DeepSelect Top-K.
  std::uint64_t* t_cpu = nullptr;
  std::uint64_t t_va = 0U;
  if (!alloc_gpu_sparse_desc_slot(&t_cpu, &t_va)) {
    return false;
  }
  for (std::uint32_t st = 0U; st < n_q; ++st) {
    std::uint64_t* e = t_cpu + static_cast<std::size_t>(st) * 8U;
    e[0] = req->q + static_cast<std::uint64_t>(st) * q_stride_q;
    e[1] = req->k;
    e[2] = (ranges_va != 0U) ? (ranges_va + static_cast<std::uint64_t>(st) * 8ULL) : 0U;
    e[3] = step_params_va;
    e[4] = layer->lm_va;
    e[5] = layer->fp_va;
    e[6] = g_gpu_sparse.sel_va + static_cast<std::uint64_t>(st) * g_gpu_sparse.sel_stride;
    e[7] = req->mask;
  }
  static int page_az_cached = -1;
  if (page_az_cached < 0) {
    const char* env = std::getenv("MF_METAFLUX_UNIFIED_PAGE_AZ");
    page_az_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
  }
  const std::uint32_t page_az_bit = (page_az_cached != 0) ? 524288U : 0U;
  const std::uint32_t fast_fp_bit = resolve_sparse_fast_fp_bit(layer);
  std::uint64_t pids_cache_va = 0U;
  const std::uint32_t pids_cache_bit =
      resolve_unified_pids_cache_flags(req, 1U, n_q, &pids_cache_va);
  PcKvSparseScoreF16 fpc{};
  fpc.q_addr = t_va;
  fpc.k_addr = pids_cache_va;
  fpc.n_kv = req->n_kv;
  fpc.n_head = req->n_head;
  fpc.n_head_kv = req->n_head_kv;
  fpc.q_st_h = req->q_st_h;
  fpc.kv_st_k = req->kv_st_k;
  fpc.kv_st_g = req->kv_st_g;
  fpc.max_pages = max_pages_cap;
  fpc.sink_pages = cfg.sink_pages;
  fpc.recent_pages = cfg.recent_pages;
  fpc.flags = (eff_mask_pass & (1U | 4U | 8U | 512U)) | 8192U | 16384U | pids_cache_bit |
              page_az_bit | fast_fp_bit;
  fpc.n_q = total_k;
  fpc.q_st_t = req->mask_st_t;
  const ShaderId disj_topk_sh =
      (max_pages_cap > 1024U && n_q == 1U) ? SH_KV_SPARSE_SCORE_TOPK_2048 : SH_KV_SPARSE_SCORE_TOPK;
  if (!submit_shader(disj_topk_sh, &fpc, sizeof(fpc), n_q, 1U, 1U, false, false)) {
    return false;
  }

  // Stage 3: Single-dispatch multi-query Sparse WMMA across all active unified-KV queries.
  std::uint64_t* d_cpu = nullptr;
  std::uint64_t d_va = 0U;
  if (!alloc_gpu_sparse_desc_slot(&d_cpu, &d_va)) {
    return false;
  }
  for (std::uint32_t st = 0U; st < n_q; ++st) {
    std::uint64_t* e = d_cpu + static_cast<std::size_t>(st) * 8U;
    e[0] = direct_sparse_out
               ? (req->out + static_cast<std::uint64_t>(st) * out_stride_q)
               : (g_attn_split_scratch_tls.va + static_cast<std::uint64_t>(st) * split_stride);
    e[1] = req->q + static_cast<std::uint64_t>(st) * q_stride_q;
    e[2] = req->k;
    e[3] = req->v;
    e[4] = req->mask;
    e[5] = (ranges_va != 0U) ? (ranges_va + static_cast<std::uint64_t>(st) * 8ULL) : 0U;
    e[6] = step_params_va;
    e[7] = g_gpu_sparse.sel_va + static_cast<std::uint64_t>(st) * g_gpu_sparse.sel_stride;
  }
  const std::uint32_t wmma_direct_had_bit =
      (direct_sparse_out && had_addr != 0U && had_flags == 4096U &&
       (direct_had_sinks & 1ULL) != 0ULL)
          ? 16384U
          : 0U;
  const ShaderId sparse_sh =
      direct_sparse_out
          ? ((wmma_direct_had_bit != 0U) ? SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V_DIRECT_FWHT64
                                         : SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V_DIRECT)
          : SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V;
  PcFlashAttnGqa128 spc{};
  spc.out_addr = d_va;
  spc.q_addr = static_cast<std::uint64_t>(num_splits);
  spc.sinks_addr = (wmma_direct_had_bit != 0U) ? direct_had_sinks : 0U;
  spc.n_kv = req->n_kv;
  spc.n_head = req->n_head;
  spc.n_head_kv = req->n_head_kv;
  spc.n_q = n_q;
  spc.scale = req->scale;
  spc.q_st_t = req->q_st_t;
  spc.q_st_h = req->q_st_h;
  spc.kv_st_k = req->kv_st_k;
  spc.kv_st_g = req->kv_st_g;
  spc.mask_st_t = req->mask_st_t;
  spc.out_st_h = req->out_st_h;
  spc.out_st_t = req->out_st_t;
  spc.mask_pass = (eff_mask_pass & 0xFFFFU) | (direct_sparse_out ? 1024U : 0U) | 2048U |
                  wmma_direct_had_bit | (total_k << 16U);
  if (!submit_shader(sparse_sh, &spc, sizeof(spc), req->n_head_kv, 1U, n_q * num_splits, false,
                     direct_sparse_out)) {
    return false;
  }

  // Stage 4: Split-KV combine (only for M=1..2 when num_splits > 1).
  if (!direct_sparse_out) {
    std::uint64_t* c_cpu = nullptr;
    std::uint64_t c_va = 0U;
    if (!alloc_gpu_sparse_desc_slot(&c_cpu, &c_va)) {
      return false;
    }
    for (std::uint32_t st = 0U; st < n_q; ++st) {
      c_cpu[static_cast<std::size_t>(st) * 2U + 0U] =
          req->out + static_cast<std::uint64_t>(st) * out_stride_q;
      c_cpu[static_cast<std::size_t>(st) * 2U + 1U] =
          g_attn_split_scratch_tls.va + static_cast<std::uint64_t>(st) * split_stride;
    }
    PcFlashAttnCombine cpc{};
    cpc.out_addr = c_va;
    cpc.scratch_addr = 0U;
    cpc.sinks_addr = 0U;
    cpc.had_addr = comb_had_field;
    cpc.n_head = req->n_head;
    cpc.n_q = 1U;
    cpc.num_splits = num_splits;
    cpc.out_st_h = req->out_st_h;
    cpc.out_st_t = req->out_st_t;
    cpc.flags = eff_mask_pass | 2048U | comb_had_flags;
    if (!submit_shader(SH_FLASH_ATTN_GQA128_COMBINE, &cpc, sizeof(cpc), req->n_head, 1U, n_q,
                       false, true)) {
      return false;
    }
  }

  const std::uint64_t sel_tokens = static_cast<std::uint64_t>(total_k) * 64ULL;
  if (g_tls_capturing) {
    g_tls_cap_sparse_dispatches += n_q;
    g_tls_cap_sparse_eval += static_cast<std::uint64_t>(req->n_kv) * n_q;
    g_tls_cap_sparse_sel += sel_tokens * n_q;
  } else {
    g_gpu_sparse.dispatches.fetch_add(n_q, std::memory_order_relaxed);
    g_gpu_sparse.tokens_eval.fetch_add(static_cast<std::uint64_t>(req->n_kv) * n_q,
                                       std::memory_order_relaxed);
    g_gpu_sparse.tokens_sel.fetch_add(sel_tokens * n_q, std::memory_order_relaxed);
  }
  return true;
}

struct UnifiedSuffixSegment {
  std::uint32_t q_start = 0U;
  std::uint32_t q_len = 0U;
};

bool attn_detect_unified_segments(const mf_compute_attention_request* req,
                                  UnifiedSuffixSegment* out_segs,
                                  std::uint32_t* out_num_segs,
                                  std::uint32_t* out_max_seg_len) noexcept {
  *out_num_segs = 0U;
  *out_max_seg_len = 0U;
  if (req == nullptr || (req->mask_pass & 1U) == 0U || req->mask == 0U ||
      req->n_q < 2U || req->n_q > 1024U || req->n_kv < 64U) {
    return false;
  }
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return false;
  struct SegCache {
    std::uint64_t gen = 0U;
    std::uint64_t epoch = 0U;
    std::uint64_t mask = 0U;
    std::uint32_t n_q = 0U;
    std::uint32_t n_kv = 0U;
    std::uint32_t st = 0U;
    bool valid = false;
    bool ok = false;
    std::uint32_t num_segs = 0U;
    std::uint32_t max_seg_len = 0U;
    UnifiedSuffixSegment segs[GpuSparseState::kMaxBatchStreams]{};
  };
  static thread_local SegCache sc{};
  const std::uint64_t epoch =
      mf_vk_queue_flushes() ^ (mf_vk_queue_graph_epoch() * UINT64_C(0x9e3779b97f4a7c15));
  if (g_tls_graph_async && sc.valid && sc.gen == gen && sc.epoch == epoch &&
      sc.mask == req->mask && sc.n_q == req->n_q && sc.n_kv == req->n_kv &&
      sc.st == req->mask_st_t) {
    if (!sc.ok) return false;
    std::memcpy(out_segs, sc.segs, sc.num_segs * sizeof(UnifiedSuffixSegment));
    *out_num_segs = sc.num_segs;
    *out_max_seg_len = sc.max_seg_len;
    return true;
  }

  auto finish_cache = [&](bool ok_val, std::uint32_t nseg, std::uint32_t max_len) noexcept -> bool {
    sc.gen = gen;
    sc.epoch = epoch;
    sc.mask = req->mask;
    sc.n_q = req->n_q;
    sc.n_kv = req->n_kv;
    sc.st = req->mask_st_t;
    sc.ok = ok_val;
    sc.num_segs = nseg;
    sc.max_seg_len = max_len;
    sc.valid = g_tls_graph_async;
    if (ok_val) {
      std::memcpy(out_segs, sc.segs, nseg * sizeof(UnifiedSuffixSegment));
      *out_num_segs = nseg;
      *out_max_seg_len = max_len;
    }
    return ok_val;
  };

  const std::size_t mask_bytes =
      static_cast<std::size_t>(req->n_q) * req->mask_st_t * sizeof(std::uint16_t);
  void* mask_host = nullptr;
  if (mf_vk_direct_resolve_host(gen, req->mask, mask_bytes, &mask_host) != 0 || !mask_host) {
    return finish_cache(false, 0U, 0U);
  }
  const auto* m = static_cast<const std::uint16_t*>(mask_host);
  const std::uint32_t n_q = req->n_q;
  const std::uint32_t n_kv = req->n_kv;
  const std::size_t st = req->mask_st_t;

  auto find_first_active = [&](const std::uint16_t* row) noexcept -> std::uint32_t {
    std::uint32_t c = 0U;
    if ((reinterpret_cast<std::uintptr_t>(row) & 7U) == 0U) {
      const auto* row64 = reinterpret_cast<const std::uint64_t*>(row);
      const std::uint32_t n4 = n_kv >> 2U;
      for (std::uint32_t i = 0U; i < n4; ++i) {
        if (row64[i] != UINT64_C(0xFC00FC00FC00FC00)) {
          c = i << 2U;
          for (std::uint32_t k = 0U; k < 4U; ++k) {
            if (row[c + k] != 0xFC00U) return c + k;
          }
        }
      }
      c = n4 << 2U;
    }
    for (; c < n_kv; ++c) {
      if (row[c] != 0xFC00U) return c;
    }
    return UINT32_MAX;
  };

  auto find_last_active = [&](const std::uint16_t* row) noexcept -> std::uint32_t {
    std::uint32_t c = n_kv;
    while (c > 0U && (c & 3U) != 0U) {
      --c;
      if (row[c] != 0xFC00U) return c;
    }
    if ((reinterpret_cast<std::uintptr_t>(row) & 7U) == 0U) {
      const auto* row64 = reinterpret_cast<const std::uint64_t*>(row);
      for (std::uint32_t i = c >> 2U; i > 0U; --i) {
        if (row64[i - 1U] != UINT64_C(0xFC00FC00FC00FC00)) {
          const std::uint32_t base = (i - 1U) << 2U;
          for (std::uint32_t k = 4U; k > 0U; --k) {
            if (row[base + k - 1U] != 0xFC00U) return base + k - 1U;
          }
        }
      }
      return UINT32_MAX;
    }
    while (c > 0U) {
      --c;
      if (row[c] != 0xFC00U) return c;
    }
    return UINT32_MAX;
  };

  std::uint32_t num_segs = 0U;
  std::uint32_t cur_first = 0U;
  std::uint32_t cur_mid = 0U;
  std::uint32_t cur_last = 0U;

  for (std::uint32_t qr = 0U; qr < n_q; ++qr) {
    const std::uint16_t* row = m + static_cast<std::size_t>(qr) * st;
    if (qr == 0U) {
      cur_first = find_first_active(row);
      if (cur_first == UINT32_MAX) return finish_cache(false, 0U, 0U);
      cur_last = find_last_active(row);
      cur_mid = (cur_first + cur_last) >> 1U;
      if (row[cur_mid] == 0xFC00U) cur_mid = cur_first;
      sc.segs[0] = UnifiedSuffixSegment{0U, 1U};
      num_segs = 1U;
      continue;
    }
    const bool same =
        (row[cur_first] != 0xFC00U) && (row[cur_mid] != 0xFC00U) && (row[cur_last] != 0xFC00U);
    if (same) {
      auto& cur = sc.segs[num_segs - 1U];
      if (cur.q_len >= 64U) {
        return finish_cache(false, 0U, 0U);
      }
      ++cur.q_len;
      if (cur_last + 1U < n_kv && row[cur_last + 1U] != 0xFC00U) {
        ++cur_last;
      }
    } else {
      if (num_segs >= GpuSparseState::kMaxBatchStreams) {
        return finish_cache(false, 0U, 0U);
      }
      cur_first = find_first_active(row);
      if (cur_first == UINT32_MAX) return finish_cache(false, 0U, 0U);
      cur_last = find_last_active(row);
      cur_mid = (cur_first + cur_last) >> 1U;
      if (row[cur_mid] == 0xFC00U) cur_mid = cur_first;
      sc.segs[num_segs++] = UnifiedSuffixSegment{qr, 1U};
    }
  }

  std::uint32_t max_len = 0U;
  for (std::uint32_t s = 0U; s < num_segs; ++s) {
    max_len = std::max(max_len, sc.segs[s].q_len);
  }
  if (max_len < 2U || max_len > 64U) {
    return finish_cache(false, 0U, 0U);
  }
  return finish_cache(true, num_segs, max_len);
}

bool try_dispatch_gpu_sparse_attention_unified_suffix(
    const mf_compute_attention_request* req, std::uint64_t sinks_va, std::uint64_t ranges_va,
    std::uint32_t eff_mask_pass, std::uint64_t had_addr = 0U,
    std::uint32_t had_flags = 0U) noexcept {
  static int unified_suffix_cached = -1;
  if (unified_suffix_cached < 0) {
    const char* env = std::getenv("MF_METAFLUX_UNIFIED_SPARSE_SUFFIX");
    unified_suffix_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
  }
  const auto& cfg = gpu_sparse_config();
  const bool active_for_suffix = cfg.enabled || cfg.paged_suffix_enabled;
  if (unified_suffix_cached == 0 || !active_for_suffix || g_tls_capturing ||
      !state().coopmat_fp16 || req == nullptr || sinks_va != 0U || req->mask == 0U ||
      (eff_mask_pass & 1U) == 0U || (eff_mask_pass & 64U) != 0U ||
      (req->mask & 3ULL) != 0ULL || (req->mask_st_t & 1U) != 0U ||
      req->n_q < 2U || req->n_q > 1024U || req->n_kv < cfg.min_ctx_tokens) {
    return false;
  }
  if (had_addr != 0U && had_flags != 4096U) {
    return false;
  }
  const std::uint32_t group = req->n_head / req->n_head_kv;
  if (group < 2U || group > 16U) {
    return false;
  }
  const std::uint32_t launch_pages = div_ceil(req->n_kv, 64U);
  if (launch_pages == 0U || launch_pages > 4096U) {
    return false;
  }
  const bool out_f16 = (eff_mask_pass & 2U) != 0U;
  const bool q_is_f16 = (eff_mask_pass & 32768U) != 0U;
  const std::uint64_t out_elem_b = out_f16 ? 2ULL : 4ULL;
  const std::uint64_t q_elem_b = q_is_f16 ? 2ULL : 4ULL;
  const std::uint64_t out_stride_q = static_cast<std::uint64_t>(req->out_st_t) * out_elem_b;
  const std::uint64_t q_stride_q = static_cast<std::uint64_t>(req->q_st_t) * q_elem_b;
  const std::uint64_t mask_stride_q = static_cast<std::uint64_t>(req->mask_st_t) * 2ULL;
  if ((q_stride_q & 15ULL) != 0ULL || (out_stride_q & (out_f16 ? 7ULL : 15ULL)) != 0ULL ||
      (mask_stride_q & 3ULL) != 0ULL) {
    return false;
  }

  UnifiedSuffixSegment segs[GpuSparseState::kMaxBatchStreams]{};
  std::uint32_t num_segs = 0U;
  std::uint32_t max_seg_len = 0U;
  if (!attn_detect_unified_segments(req, segs, &num_segs, &max_seg_len) ||
      num_segs == 0U || num_segs > GpuSparseState::kMaxBatchStreams) {
    return false;
  }
  if (req->n_kv < max_seg_len * 16U) {
    return false;
  }

  const std::uint32_t eff_top_k_cold =
      !cfg.top_k_explicit ? std::max<std::uint32_t>(cfg.top_k_cold, 40U) : cfg.top_k_cold;
  const std::uint32_t total_k =
      std::min<std::uint32_t>(launch_pages, cfg.sink_pages + eff_top_k_cold + cfg.recent_pages);
  if (total_k == 0U || total_k > 1024U) {
    return false;
  }

  GpuSparseLayerEntry* layer = ensure_gpu_sparse_layer(req->k, launch_pages, num_segs);
  if (layer == nullptr) {
    return false;
  }
  layer->k_span_bytes =
      std::max(layer->k_span_bytes, sparse_k_span_bytes_for_req(req, eff_mask_pass));
  const std::uint32_t max_pages_cap = std::min<std::uint32_t>(layer->max_pages, 4096U);

  // Stage 1+2: When a single-slot suffix hits cold landmarks (e.g. first turn after slot restore),
  // fan out across all launch_pages WGs via SH_KV_SPARSE_SCORE_F16 so all 12 CUs rebuild landmarks
  // in parallel (~290 us vs ~6,000 us on 1 WG!), then switch to single-dispatch SH_KV_SPARSE_SCORE_TOPK
  // (~55 us with pids_cache + fast_fp + Bit-30 PAGE_ALL_ZERO_MASK) on every subsequent warm turn!
  const bool cold_single_slot =
      (num_segs == 1U) && !q_is_f16 && (launch_pages <= 2048U) && (launch_pages > total_k) &&
      (layer->warm_pages + 16U < launch_pages);
  if (cold_single_slot) {
    const std::uint32_t seg_nq = segs[0].q_len;
    const bool use_qproj = (seg_nq > 1U && g_gpu_sparse.qproj_va != 0U);
    if (use_qproj) {
      PcKvSparseScoreF16 qp_pc{};
      qp_pc.q_addr = req->q;
      qp_pc.scores_addr = g_gpu_sparse.qproj_va;
      qp_pc.n_kv = req->n_kv;
      qp_pc.n_head = req->n_head;
      qp_pc.n_head_kv = req->n_head_kv;
      qp_pc.q_st_h = req->q_st_h;
      qp_pc.max_pages = seg_nq;
      qp_pc.flags = 2048U;
      qp_pc.n_q = seg_nq;
      qp_pc.q_st_t = req->q_st_t;
      if (!submit_shader(SH_KV_SPARSE_SCORE_F16, &qp_pc, sizeof(qp_pc), seg_nq, 1U, 1U, false,
                         false)) {
        return false;
      }
    }
    PcKvSparseScoreF16 sc_pc{};
    sc_pc.q_addr = use_qproj ? g_gpu_sparse.qproj_va : req->q;
    sc_pc.k_addr = req->k;
    sc_pc.ranges_addr = ranges_va;
    sc_pc.step_params_addr = 0U;
    sc_pc.landmarks_addr = layer->lm_va;
    sc_pc.meta_fp_addr = layer->fp_va;
    sc_pc.scores_addr = g_gpu_sparse.scores_va;
    sc_pc.n_kv = req->n_kv;
    sc_pc.n_head = req->n_head;
    sc_pc.n_head_kv = req->n_head_kv;
    sc_pc.q_st_h = req->q_st_h;
    sc_pc.kv_st_k = req->kv_st_k;
    sc_pc.kv_st_g = req->kv_st_g;
    sc_pc.max_pages = launch_pages;
    sc_pc.sink_pages = cfg.sink_pages;
    sc_pc.recent_pages = cfg.recent_pages;
    sc_pc.flags = (eff_mask_pass & (1U | 4U | 8U | 512U)) | (use_qproj ? 4096U : 0U);
    sc_pc.n_q = seg_nq;
    sc_pc.q_st_t = req->q_st_t;
    if (!submit_shader(SH_KV_SPARSE_SCORE_F16, &sc_pc, sizeof(sc_pc), launch_pages, 1U, 1U, false,
                       false)) {
      return false;
    }
    PcDeepSelectTopkF32 tk_pc{};
    tk_pc.src_addr = g_gpu_sparse.scores_va;
    tk_pc.dst_idx_addr = g_gpu_sparse.sel_va;
    tk_pc.dst_vals_addr = 0U;
    tk_pc.rows = 1U;
    tk_pc.cols = launch_pages;
    tk_pc.k = total_k;
    tk_pc.src_stride_elems = launch_pages;
    tk_pc.dst_stride_elems = total_k;
    tk_pc.flags = 1U;
    if (!submit_shader(SH_DEEP_SELECT_TOPK_F32, &tk_pc, sizeof(tk_pc), 1U, 1U, 1U, false, false)) {
      return false;
    }
    layer->warm_pages = std::max(layer->warm_pages, launch_pages);
  } else {
    // Stage 1+2: Single-dispatch per-segment mask compaction + dual-anchor (q_last + q_mid)
    // DeepSelect Top-K across all homogeneous slot segments (zero cross-slot leakage!).
    std::uint64_t* t_cpu = nullptr;
    std::uint64_t t_va = 0U;
    if (!alloc_gpu_sparse_desc_slot(&t_cpu, &t_va)) {
      return false;
    }
    for (std::uint32_t s = 0U; s < num_segs; ++s) {
      const std::uint32_t q_start = segs[s].q_start;
      const std::uint32_t q_len = segs[s].q_len;
      const std::uint32_t q_last = q_start + q_len - 1U;
      const std::uint32_t q_mid = q_start + (q_len >> 1U);
      std::uint64_t* e = t_cpu + static_cast<std::size_t>(s) * 8U;
      e[0] = req->q + static_cast<std::uint64_t>(q_last) * q_stride_q;
      e[1] = req->k;
      e[2] = (ranges_va != 0U) ? (ranges_va + static_cast<std::uint64_t>(q_last) * 8ULL) : 0U;
      e[3] = (q_len >= 4U) ? (req->q + static_cast<std::uint64_t>(q_mid) * q_stride_q) : 0U;
      e[4] = layer->lm_va;
      e[5] = layer->fp_va;
      e[6] = g_gpu_sparse.sel_va + static_cast<std::uint64_t>(s) * g_gpu_sparse.sel_stride;
      e[7] = req->mask + static_cast<std::uint64_t>(q_last) * mask_stride_q;
    }
    std::uint64_t pids_cache_va = 0U;
    const std::uint32_t pids_cache_bit =
        resolve_unified_pids_cache_flags(req, 2U, num_segs, &pids_cache_va);
    std::uint64_t mask_first_table_va = 0U;
    std::uint32_t emit_az_bit = 0U;
    if ((pids_cache_bit & 262144U) == 0U) {
      std::uint64_t* mf_cpu = nullptr;
      if (alloc_gpu_sparse_desc_slot(&mf_cpu, &mask_first_table_va)) {
        for (std::uint32_t s = 0U; s < num_segs; ++s) {
          mf_cpu[s] = req->mask + static_cast<std::uint64_t>(segs[s].q_start) * mask_stride_q;
        }
        emit_az_bit = 524288U;
      }
    } else {
      emit_az_bit = 524288U;
    }
    PcKvSparseScoreF16 fpc{};
    fpc.q_addr = t_va;
    fpc.k_addr = pids_cache_va;
    fpc.step_params_addr = mask_first_table_va;
    fpc.n_kv = req->n_kv;
    fpc.n_head = req->n_head;
    fpc.n_head_kv = req->n_head_kv;
    fpc.q_st_h = req->q_st_h;
    fpc.kv_st_k = req->kv_st_k;
    fpc.kv_st_g = req->kv_st_g;
    fpc.max_pages = max_pages_cap;
    fpc.sink_pages = cfg.sink_pages;
    fpc.recent_pages = cfg.recent_pages;
    fpc.flags = (eff_mask_pass & (1U | 4U | 8U | 512U)) | 8192U | 16384U |
                (q_is_f16 ? 32768U : 0U) | 65536U | emit_az_bit | pids_cache_bit |
                resolve_sparse_fast_fp_bit(layer);
    fpc.n_q = total_k;
    fpc.q_st_t = req->mask_st_t;
    const ShaderId suf_topk_sh =
        (num_segs == 1U && max_pages_cap > 1024U) ? SH_KV_SPARSE_SCORE_TOPK_2048
                                                  : SH_KV_SPARSE_SCORE_TOPK;
    if (!submit_shader(suf_topk_sh, &fpc, sizeof(fpc), num_segs, 1U, 1U, false, false)) {
      return false;
    }
    layer->warm_pages = std::max(layer->warm_pages, launch_pages);
  }

  // Stage 3: Single-dispatch GQA-packed Sparse WMMA CoopMat across all num_segs segments,
  // with per-segment exact eff_n_q carried in D[s].data[6] = (seg_len << 32) | 1.
  std::uint64_t* d_cpu = nullptr;
  std::uint64_t d_va = 0U;
  if (!alloc_gpu_sparse_desc_slot(&d_cpu, &d_va)) {
    return false;
  }
  for (std::uint32_t s = 0U; s < num_segs; ++s) {
    const std::uint32_t q_start = segs[s].q_start;
    const std::uint32_t q_len = segs[s].q_len;
    std::uint64_t* e = d_cpu + static_cast<std::size_t>(s) * 8U;
    e[0] = req->out + static_cast<std::uint64_t>(q_start) * out_stride_q;
    e[1] = req->q + static_cast<std::uint64_t>(q_start) * q_stride_q;
    e[2] = req->k;
    e[3] = req->v;
    e[4] = req->mask + static_cast<std::uint64_t>(q_start) * mask_stride_q;
    e[5] = (num_segs == 1U) ? ranges_va : 0U; // exact-zero mask fast path for single-slot; avoid stale offset on multi-seg
    e[6] = (static_cast<std::uint64_t>(q_len) << 32ULL) | 1ULL;
    e[7] = g_gpu_sparse.sel_va + static_cast<std::uint64_t>(s) * g_gpu_sparse.sel_stride;
  }
  std::uint64_t comb_had_unused = 0U;
  std::uint32_t comb_flags_unused = 0U;
  std::uint64_t coopmat_had_sinks = 0U;
  if (had_addr != 0U) {
    resolve_attn_hadamard(had_addr, had_flags, &comb_had_unused, &comb_flags_unused,
                          &coopmat_had_sinks);
  }
  const std::uint32_t had_bit = (had_addr != 0U && had_flags == 4096U) ? 16384U : 0U;
  const bool sparse_fast_q8k_q4v_fwht64 =
      (had_bit != 0U) && ((coopmat_had_sinks & 1ULL) != 0ULL) &&
      ((eff_mask_pass & (2U | 4U | 8U | 32U | 128U | 256U | 512U)) ==
       (2U | 4U | 256U | 512U));
  const std::uint32_t pack128 = select_coopmat128_pack_heads(max_seg_len, group);
  const std::uint32_t br128 = 128U / pack128;
  const std::uint32_t gy128 =
      (pack128 > 1U) ? (req->n_head_kv * div_ceil(group, pack128)) : req->n_head;
  const std::uint32_t gx128 = div_ceil(max_seg_len, br128);
  const bool use_cm128 =
      sparse_fast_q8k_q4v_fwht64 && (pack128 >= 2U) &&
      (gx128 * gy128 * num_segs >= std::min<std::uint32_t>(state().cu_count, 8U));

  const std::uint32_t pack_heads = use_cm128 ? pack128 : select_coopmat_pack_heads(max_seg_len, group);
  const std::uint32_t br_eff = use_cm128 ? br128 : (64U / pack_heads);
  const std::uint32_t pack_bit =
      (pack_heads == 8U) ? 12288U : ((pack_heads == 4U) ? 8192U : ((pack_heads == 2U) ? 4096U : 0U));
  const std::uint32_t gy =
      use_cm128 ? gy128
                : ((pack_heads > 1U) ? (req->n_head_kv * div_ceil(group, pack_heads)) : req->n_head);
  PcFlashAttnGqa128 spc{};
  spc.out_addr = d_va;
  spc.sinks_addr = coopmat_had_sinks;
  spc.n_kv = req->n_kv;
  spc.n_head = req->n_head;
  spc.n_head_kv = req->n_head_kv;
  spc.n_q = max_seg_len;
  spc.scale = req->scale;
  spc.q_st_t = req->q_st_t;
  spc.q_st_h = req->q_st_h;
  spc.kv_st_k = req->kv_st_k;
  spc.kv_st_g = req->kv_st_g;
  spc.mask_st_t = req->mask_st_t;
  spc.out_st_h = req->out_st_h;
  spc.out_st_t = req->out_st_t;
  spc.mask_pass =
      (eff_mask_pass & 0xFFFFU) | 1024U | 2048U | pack_bit | had_bit | (total_k << 16U);
  const ShaderId batch_cm_sh =
      use_cm128
          ? SH_FLASH_ATTN_GQA128_COOPMAT128_SPARSE_Q8K_Q4V_FWHT64
          : (sparse_fast_q8k_q4v_fwht64 ? SH_FLASH_ATTN_GQA128_COOPMAT_SPARSE_Q8K_Q4V_FWHT64
                                        : SH_FLASH_ATTN_GQA128_COOPMAT);
  if (!submit_shader(batch_cm_sh, &spc, sizeof(spc), div_ceil(max_seg_len, br_eff), gy, num_segs,
                     false, true)) {
    return false;
  }

  const std::uint64_t sel_tokens = static_cast<std::uint64_t>(total_k) * 64ULL;
  g_gpu_sparse.dispatches.fetch_add(num_segs, std::memory_order_relaxed);
  g_gpu_sparse.tokens_eval.fetch_add(static_cast<std::uint64_t>(req->n_kv) * num_segs,
                                     std::memory_order_relaxed);
  g_gpu_sparse.tokens_sel.fetch_add(sel_tokens * num_segs, std::memory_order_relaxed);
  return true;
}

bool dispatch_attention_impl(const mf_compute_attention_request* req,
                             std::uint64_t sinks_va, std::uint64_t had_addr,
                             std::uint32_t had_flags) noexcept {
  if (!req || !req->out || !req->q || !req->k || !req->v || !req->dv || !req->n_head ||
      !req->n_head_kv || !req->n_q || !req->n_kv || !std::isfinite(req->scale)) {
    return false;
  }
  const bool out_f16 = (req->mask_pass & 2U) != 0U;
  const bool split_kv = (req->mask_pass & 512U) != 0U;
  const bool k_q8 = (req->mask_pass & 4U) != 0U;
  const bool k_q4 = (req->mask_pass & 8U) != 0U;
  const bool v_q8 = split_kv ? ((req->mask_pass & 128U) != 0U) : k_q8;
  const bool v_q4 = split_kv ? ((req->mask_pass & 256U) != 0U) : k_q4;
  if ((k_q8 && k_q4) || (v_q8 && v_q4)) return false;
  const bool k_quant = k_q8 || k_q4;
  const bool v_quant = v_q8 || v_q4;
  const bool kv_quant = k_quant || v_quant;

  const bool disjoint_batch = (req->mask_pass & 2048U) != 0U;
  const std::uint32_t clean_mask_pass = req->mask_pass & ~2048U;
  const std::uint32_t eff_mask_pass =
      (sinks_va != 0U) ? (clean_mask_pass | 32U) : (clean_mask_pass & ~32U);

  std::uint64_t step_params_va = 0U;
  if (g_tls_capturing) {
    auto& s = state();
    if (s.step_params_va == 0U || g_tls_capture_attn_idx >= VkDirectState::kMaxStepParamSlots) {
      g_tls_capture_aborted = true;
      return false;
    }
    step_params_va = s.step_params_va +
                     static_cast<std::uint64_t>(g_tls_capture_attn_idx) *
                         sizeof(VkDirectState::StepParamEntry);
    ++g_tls_capture_attn_idx;
  }

  const bool gqa_eligible =
      req->dv == 128U && (req->n_head % req->n_head_kv) == 0U &&
      (req->n_head / req->n_head_kv) >= 2U && (req->q & 15ULL) == 0ULL &&
      ((req->out & (out_f16 ? 7ULL : 15ULL)) == 0ULL) &&
      ((req->k & (k_quant ? 1ULL : 15ULL)) == 0ULL) &&
      ((req->v & (v_quant ? 1ULL : 15ULL)) == 0ULL) &&
      (req->q_st_t & 3U) == 0U && (req->q_st_h & 3U) == 0U &&
      (req->out_st_t & 3U) == 0U && (req->out_st_h & 3U) == 0U &&
      (!out_f16 || (req->out_st_h == 128U && req->out_st_t == req->n_head * 128U)) &&
      (split_kv ? (req->kv_st_k > 0U && req->kv_st_g > 0U)
                : (kv_quant ? ((req->kv_st_k & 1U) == 0U && (req->kv_st_g & 1U) == 0U)
                            : ((req->kv_st_k & 7U) == 0U && (req->kv_st_g & 7U) == 0U)));
  const bool gqa64_eligible =
      req->dv == 64U && had_addr == 0U && (req->n_head % req->n_head_kv) == 0U &&
      (req->q & 7ULL) == 0ULL &&
      ((req->out & (out_f16 ? 3ULL : 7ULL)) == 0ULL) &&
      ((req->k & (k_quant ? 1ULL : 15ULL)) == 0ULL) &&
      ((req->v & (v_quant ? 1ULL : 15ULL)) == 0ULL) &&
      (req->q_st_t & 1U) == 0U && (req->q_st_h & 1U) == 0U &&
      (req->out_st_t & 1U) == 0U && (req->out_st_h & 1U) == 0U &&
      (!out_f16 || (req->out_st_h == 64U && req->out_st_t == req->n_head * 64U)) &&
      (split_kv ? (req->kv_st_k > 0U && req->kv_st_g > 0U)
                : (kv_quant ? ((req->kv_st_k & 1U) == 0U && (req->kv_st_g & 1U) == 0U)
                            : ((req->kv_st_k & 7U) == 0U && (req->kv_st_g & 7U) == 0U)));
  const bool q_is_f16 = (req->mask_pass & 32768U) != 0U;
  if ((out_f16 || kv_quant || split_kv || q_is_f16) && !gqa_eligible &&
      !(gqa64_eligible && !q_is_f16)) {
    return false;
  }

  if (gqa_eligible) {
    std::uint64_t ranges_va = 0U;
    if (!attn_get_mask_ranges(req, step_params_va, &ranges_va)) return false;

    PcFlashAttnGqa128 pc{};
    pc.out_addr = req->out;
    pc.q_addr = req->q;
    pc.k_addr = req->k;
    pc.v_addr = req->v;
    pc.mask_addr = req->mask;
    pc.ranges_addr = ranges_va;
    pc.step_params_addr = step_params_va;
    pc.sinks_addr = sinks_va;
    pc.n_kv = req->n_kv;
    pc.n_head = req->n_head;
    pc.n_head_kv = req->n_head_kv;
    pc.n_q = req->n_q;
    pc.scale = req->scale;
    pc.q_st_t = req->q_st_t;
    pc.q_st_h = req->q_st_h;
    pc.kv_st_k = req->kv_st_k;
    pc.kv_st_g = req->kv_st_g;
    pc.mask_st_t = req->mask_st_t;
    pc.out_st_h = req->out_st_h;
    pc.out_st_t = req->out_st_t;
    pc.mask_pass = eff_mask_pass;

    static int coop_attn_cached = -1;
    static int split_kv_cached = -1;
    if (coop_attn_cached < 0) {
      const char* env = std::getenv("MF_METAFLUX_ATTN_WMMA");
      coop_attn_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
      const char* senv = std::getenv("MF_METAFLUX_ATTN_SPLIT_KV");
      split_kv_cached = (!senv || std::strcmp(senv, "0") != 0) ? 1 : 0;
    }
    const std::uint32_t group = req->n_head / req->n_head_kv;
    const std::uint32_t q_chunks = (group + 7U) >> 3U;

    // GPU-resident 4-stage DeepSelect Sparse FlashDecoding (0 CPU flushes, 0 CPU gather,
    // 100% UniGraph replayable for n_q=1, plus multi-query 2..64 token suffix acceleration
    // over long restored KV contexts) — supports F16, Q8_0, Q4_0, and asymmetric K/V caches.
    if (try_dispatch_gpu_sparse_attention_unified_suffix(req, sinks_va, ranges_va, eff_mask_pass,
                                                         had_addr, had_flags)) {
      return true;
    }
    if (!disjoint_batch && !q_is_f16 &&
        try_dispatch_gpu_sparse_attention(req, sinks_va, ranges_va, step_params_va, eff_mask_pass,
                                          pc, q_chunks, had_addr, had_flags)) {
      return true;
    }
    if (disjoint_batch && !q_is_f16 &&
        try_dispatch_gpu_sparse_attention_unified(req, sinks_va, ranges_va, step_params_va,
                                                  eff_mask_pass, had_addr, had_flags)) {
      return true;
    }

    /* Route dense n_q >= 16 directly to RDNA3 WMMA CoopMat FlashAttention-2 so common
     * 16..31-token multi-turn / RAG follow-up suffixes never fall into the
     * un-split scalar dead zone between Split-KV (n_q <= 15) and CoopMat (>= 32).
     * For n_q <= 32, pack 2..4 GQA query heads sharing kv_head into one WG to cut
     * K/V loads & Q8_0/Q4_0 dequantizations by 2x-4x!
     * Supports fused 64x64 Hadamard epilogue (bit14 = 16384U) when sinks_va == 0. */
    const bool dense_had64_ok =
        (had_addr == 0U) ||
        (had_flags == 4096U && sinks_va == 0U &&
         !(req->n_q <= 64U && req->n_kv >= gpu_sparse_config().min_ctx_tokens &&
           (gpu_sparse_config().enabled || gpu_sparse_config().paged_suffix_enabled)));
    if (dense_had64_ok && coop_attn_cached != 0 && state().coopmat_fp16 && req->n_q >= 16U &&
        attn_mask_prefers_prefill_coopmat(req)) {
      const std::uint32_t pack_heads = select_coopmat_pack_heads(req->n_q, group);
      const std::uint32_t br_eff = 64U / pack_heads;
      const std::uint32_t pack_bit =
          (pack_heads == 4U) ? 8192U : ((pack_heads == 2U) ? 4096U : 0U);
      const std::uint32_t gy =
          (pack_heads > 1U) ? (req->n_head_kv * div_ceil(group, pack_heads)) : req->n_head;
      PcFlashAttnGqa128 dpc = pc;
      if (had_addr != 0U) {
        std::uint64_t comb_had_unused = 0U;
        std::uint32_t comb_flags_unused = 0U;
        std::uint64_t coopmat_had_sinks = had_addr;
        resolve_attn_hadamard(had_addr, had_flags, &comb_had_unused, &comb_flags_unused,
                              &coopmat_had_sinks);
        dpc.sinks_addr = coopmat_had_sinks;
        dpc.mask_pass = eff_mask_pass | pack_bit | 16384U;
      } else {
        dpc.mask_pass = eff_mask_pass | pack_bit;
      }
      static int fa2_br128_cached = -1;
      static std::uint32_t fa2_br128_min_kv = 512U;
      if (fa2_br128_cached < 0) {
        const char* env = std::getenv("MF_VK_FA2_BR128");
        fa2_br128_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
        if (const char* min_kv_env = std::getenv("MF_VK_FA2_BR128_MIN_KV")) {
          const unsigned long parsed = std::strtoul(min_kv_env, nullptr, 10);
          if (parsed >= 256UL && parsed <= 131072UL) {
            fa2_br128_min_kv = static_cast<std::uint32_t>(parsed);
          }
        }
      }
      const bool has_had64 = (dpc.mask_pass & 16384U) != 0U;
      const bool do_fwht64 = has_had64 && ((dpc.sinks_addr & 1ULL) != 0ULL);
      const bool do_had64_mat =
          has_had64 && (dpc.sinks_addr != 0U) && ((dpc.sinks_addr & 1ULL) == 0ULL);
      const bool fast_q8k_q4v =
          (pack_heads == 1U) && !do_had64_mat &&
          ((dpc.mask_pass &
            (2U | 4U | 8U | 32U | 128U | 256U | 512U | 1024U | 2048U | 32768U)) ==
           (2U | 4U | 256U | 512U | 32768U));
      const bool use_br128 =
          (fa2_br128_cached != 0) && (pack_heads == 1U) && (req->n_q >= 256U) &&
          (req->n_kv >= fa2_br128_min_kv) && (state().caps.max_shared_memory_bytes >= 53248U);
      const ShaderId attn_sh = use_br128
          ? (fast_q8k_q4v ? (do_fwht64 ? SH_FLASH_ATTN_GQA128_COOPMAT128_Q8K_Q4V_FWHT64
                                       : SH_FLASH_ATTN_GQA128_COOPMAT128_Q8K_Q4V)
                          : SH_FLASH_ATTN_GQA128_COOPMAT128)
          : (fast_q8k_q4v ? (do_fwht64 ? SH_FLASH_ATTN_GQA128_COOPMAT_Q8K_Q4V_FWHT64
                                       : SH_FLASH_ATTN_GQA128_COOPMAT_Q8K_Q4V)
                          : SH_FLASH_ATTN_GQA128_COOPMAT);
      const std::uint32_t eff_br = use_br128 ? 128U : br_eff;
      const bool ok = submit_shader(attn_sh, &dpc, sizeof(dpc),
                                    div_ceil(req->n_q, eff_br), gy, 1U);
      // Non-blocking async queue submit after heavy prefill attention (n_q >= 256):
      // prevents 28-layer large-ubatch prefills from coalescing into a single >2.0s
      // Vulkan command buffer that trips Linux AMDGPU TDR under sustained thermal load,
      // while letting the GPU begin executing Layer L immediately with zero CPU stall.
      if (ok && !g_tls_capturing && req->n_q >= 256U) {
        auto& s = state();
        if (s.uni_ext != nullptr && s.uni_ext->flush_queue != nullptr) {
          (void)s.uni_ext->flush_queue(s.instance, s.queue);
        }
      }
      return ok;
    }

    if (q_is_f16) {
      return false;
    }
    // FlashMLA-inspired overhead-aware Split-KV FlashDecoding (< 1 us CPU planner).
    if (split_kv_cached != 0 && req->n_q <= 16U) {
      const mf_attn_split_kv_plan_t split_plan = mf_select_attn_split_kv(
          &state().hw_desc, req->n_q, req->n_head_kv, group, req->n_kv, 64U, 16U);
      if (split_plan.num_splits > 1U) {
        const std::size_t scratch_needed = static_cast<std::size_t>(req->n_q) *
                                           static_cast<std::size_t>(req->n_head) *
                                           static_cast<std::size_t>(split_plan.num_splits) *
                                           132U * sizeof(float);
        if (ensure_attn_split_scratch_buf(scratch_needed)) {
          PcFlashAttnGqa128 spc = pc;
          spc.out_addr = g_attn_split_scratch_tls.va;
          if (!submit_shader(SH_FLASH_ATTN_GQA128_SPLIT, &spc, sizeof(spc),
                             req->n_head_kv * q_chunks, req->n_q, split_plan.num_splits, false,
                             false)) {
            return false;
          }
          std::uint64_t comb_had_field = had_addr;
          std::uint32_t comb_had_flags = had_flags;
          std::uint64_t coopmat_sinks_unused = 0U;
          resolve_attn_hadamard(had_addr, had_flags, &comb_had_field, &comb_had_flags,
                                &coopmat_sinks_unused);
          PcFlashAttnCombine cpc{};
          cpc.out_addr = req->out;
          cpc.scratch_addr = g_attn_split_scratch_tls.va;
          cpc.sinks_addr = sinks_va;
          cpc.had_addr = comb_had_field;
          cpc.n_head = req->n_head;
          cpc.n_q = req->n_q;
          cpc.num_splits = split_plan.num_splits;
          cpc.out_st_h = req->out_st_h;
          cpc.out_st_t = req->out_st_t;
          cpc.flags = eff_mask_pass | comb_had_flags;
          return submit_shader(SH_FLASH_ATTN_GQA128_COMBINE, &cpc, sizeof(cpc), req->n_head,
                               req->n_q, 1U, false, true);
        }
      }
    }

    if (had_addr != 0U) {
      if (sinks_va != 0U || req->n_q >= 16U ||
          (!disjoint_batch && req->n_q <= 64U &&
           req->n_kv >= gpu_sparse_config().min_ctx_tokens &&
           (gpu_sparse_config().enabled || gpu_sparse_config().paged_suffix_enabled))) {
        return false;
      }
      std::uint64_t fwht_field = 0U;
      std::uint32_t fwht_flags = 0U;
      std::uint64_t coopmat_unused = 0U;
      resolve_attn_hadamard(had_addr, had_flags, &fwht_field, &fwht_flags, &coopmat_unused);
      if (fwht_flags != 16384U && fwht_flags != 32768U) {
        return false;
      }
      pc.sinks_addr = fwht_field;
      pc.mask_pass = eff_mask_pass | fwht_flags;
    }
    return submit_shader(SH_FLASH_ATTN_GQA128, &pc, sizeof(pc), req->n_head_kv * q_chunks, req->n_q,
                         1U);
  }

  if (gqa64_eligible && !q_is_f16 && (eff_mask_pass & (16384U | 32768U)) == 0U) {
    const std::uint32_t group = req->n_head / req->n_head_kv;
    const std::uint32_t q_chunks = (group + 7U) >> 3U;
    std::uint64_t ranges_va = 0U;
    if (!attn_get_mask_ranges(req, step_params_va, &ranges_va)) return false;
    PcFlashAttnGqa128 pc{};
    pc.out_addr = req->out;
    pc.q_addr = req->q;
    pc.k_addr = req->k;
    pc.v_addr = req->v;
    pc.mask_addr = req->mask;
    pc.ranges_addr = ranges_va;
    pc.step_params_addr = step_params_va;
    pc.sinks_addr = sinks_va;
    pc.n_kv = req->n_kv;
    pc.n_head = req->n_head;
    pc.n_head_kv = req->n_head_kv;
    pc.n_q = req->n_q;
    pc.scale = req->scale;
    pc.q_st_t = req->q_st_t;
    pc.q_st_h = req->q_st_h;
    pc.kv_st_k = req->kv_st_k;
    pc.kv_st_g = req->kv_st_g;
    pc.mask_st_t = req->mask_st_t;
    pc.out_st_h = req->out_st_h;
    pc.out_st_t = req->out_st_t;
    pc.mask_pass = eff_mask_pass;
    return submit_shader(SH_FLASH_ATTN_GQA64, &pc, sizeof(pc), req->n_head_kv * q_chunks, req->n_q,
                         1U);
  }

  if (had_addr != 0U || req->dv > 256U) return false;
  PcFlashAttnGeneric pc{};
  pc.out_addr = req->out;
  pc.q_addr = req->q;
  pc.k_addr = req->k;
  pc.v_addr = req->v;
  pc.mask_addr = req->mask;
  pc.step_params_addr = step_params_va;
  pc.sinks_addr = sinks_va;
  pc.dv = req->dv;
  pc.n_kv = req->n_kv;
  pc.n_head = req->n_head;
  pc.n_head_kv = req->n_head_kv;
  pc.n_q = req->n_q;
  pc.scale = req->scale;
  pc.q_st_t = req->q_st_t;
  pc.q_st_h = req->q_st_h;
  pc.kv_st_k = req->kv_st_k;
  pc.kv_st_g = req->kv_st_g;
  pc.mask_st_t = req->mask_st_t;
  pc.out_st_h = req->out_st_h;
  pc.out_st_t = req->out_st_t;
  pc.mask_pass = eff_mask_pass;
  return submit_shader(SH_FLASH_ATTN_GENERIC, &pc, sizeof(pc), req->n_head, req->n_q, 1U);
}

bool dispatch_attention(const mf_compute_attention_request* req,
                        std::uint64_t sinks_va = 0U, std::uint64_t had_addr = 0U,
                        std::uint32_t had_flags = 0U) noexcept {
  const std::uint32_t saved_attn_idx = g_tls_capture_attn_idx;
  const bool ok = dispatch_attention_impl(req, sinks_va, had_addr, had_flags);
  if (!ok && g_tls_capturing) {
    // Roll back step_params slot consumption when a speculative fused attempt (e.g. had_addr != 0
    // on single-pass GQA128) declines and the caller retries unfused attention for the same node.
    g_tls_capture_attn_idx = saved_attn_idx;
  }
  return ok;
}

bool try_dispatch_gpu_sparse_attention_batch(
    const mf_compute_attention_batch_request* breq, std::uint32_t n_streams,
    const std::uint64_t* ranges_va, const std::uint64_t* step_params_va,
    std::uint32_t eff_mask_pass, std::uint32_t q_chunks,
    std::uint64_t had_addr = 0U, std::uint32_t had_flags = 0U) noexcept {
  const bool had_batch_ok =
      (had_addr == 0U) || (breq->base.n_q == 1U) || (had_flags == 4096U && n_streams > 1U);
  if (n_streams == 0U || n_streams > GpuSparseState::kMaxBatchStreams ||
      breq->disjoint_mask_bits != 0U || !had_batch_ok) {
    return false;
  }
  const mf_compute_attention_request* req = &breq->base;
  const auto& cfg = gpu_sparse_config();
  const bool active_for_nq = cfg.enabled || (cfg.paged_suffix_enabled && req->n_q > 1U);
  if (!active_for_nq || req->n_q == 0U || req->n_q > 64U || req->n_kv < cfg.min_ctx_tokens) {
    return false;
  }
  if (req->n_q > 1U && req->n_kv < req->n_q * 16U) {
    return false;
  }
  const std::uint32_t launch_pages = div_ceil(req->n_kv, 64U);
  const std::uint32_t eff_top_k_cold =
      (req->n_q > 1U && !cfg.top_k_explicit) ? std::max<std::uint32_t>(cfg.top_k_cold, 40U)
                                             : cfg.top_k_cold;
  const std::uint32_t total_k = cfg.sink_pages + eff_top_k_cold + cfg.recent_pages;
  if (launch_pages <= total_k || total_k == 0U || total_k > 1024U) {
    return false;
  }
  if (!ensure_gpu_sparse_scratch(launch_pages, n_streams)) {
    return false;
  }
  std::array<GpuSparseLayerEntry*, GpuSparseState::kMaxBatchStreams> layers{};
  for (std::uint32_t st = 0U; st < n_streams; ++st) {
    const std::uint64_t k_va_st = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
    layers[st] = ensure_gpu_sparse_layer(k_va_st, launch_pages, n_streams);
    if (layers[st] == nullptr) {
      return false;
    }
  }

  const std::uint32_t group = req->n_head / req->n_head_kv;
  const std::uint32_t pack_heads = select_coopmat_pack_heads(req->n_q, group);
  const std::uint32_t min_sparse_coopmat_nq = (pack_heads >= 4U) ? 4U : 8U;
  bool use_sparse_coopmat = (req->n_q >= min_sparse_coopmat_nq) && (breq->sinks == 0U) &&
                            state().coopmat_fp16;
  if (use_sparse_coopmat) {
    for (std::uint32_t st = 0U; st < n_streams; ++st) {
      mf_compute_attention_request st_req = *req;
      st_req.mask = (req->mask != 0U) ? (req->mask + static_cast<std::uint64_t>(st) * breq->mask_stride_s) : 0U;
      if (!attn_mask_prefers_prefill_coopmat(&st_req)) {
        use_sparse_coopmat = false;
        break;
      }
    }
  }
  if (had_addr != 0U && req->n_q > 1U && (!use_sparse_coopmat || had_flags != 4096U)) {
    return false;
  }

  const bool use_batched_desc = (n_streams > 1U);
  const bool wmma_decode_eligible =
      state().coopmat_fp16 && req->n_q == 1U && group >= 2U && group <= 16U &&
      (eff_mask_pass & 64U) == 0U;
  std::uint64_t comb_had_field = had_addr;
  std::uint32_t comb_had_flags = had_flags;
  std::uint64_t direct_had_sinks = 0U;
  if (!use_sparse_coopmat && had_addr != 0U) {
    resolve_attn_hadamard(had_addr, had_flags, &comb_had_field, &comb_had_flags,
                          &direct_had_sinks);
  }
  const bool wmma_direct_had_ok =
      (had_addr == 0U) ||
      (use_batched_desc && had_flags == 4096U && (direct_had_sinks & 1ULL) != 0ULL);

  const bool sparse_fast_q8k_q4v =
      ((eff_mask_pass & (4U | 8U | 128U | 256U | 512U)) == (4U | 256U | 512U));
  std::uint32_t num_splits = 1U;
  std::size_t split_stride = 0U;
  bool direct_sparse_out = false;
  if (!use_sparse_coopmat) {
    // Enable single-pass direct-out (splits=1, 0 combine, 0 scratch, fused FWHT64+F16/F32) once
    // base WGs >= cu_count (>= 12 WGs on 12-CU RDNA3 -> -np 3/4/6/8/12/16): at -np 4 (16 WGs),
    // split=2 overflows 2 WGs/CU (24 WGs) into a 2nd 8-WG wave + combine, whereas direct fits in
    // ONE single wave and eliminates 28 combine dispatches + barriers + split scratch traffic.
    // Below cu_count (-np 1/2: 4/8 WGs), keep split-KV (24 WGs = 2x CUs) to saturate all 12 CUs.
    const std::uint32_t wmma_direct_min_wgs = std::max<std::uint32_t>(1U, state().cu_count);
    const bool use_wmma_direct =
        wmma_decode_eligible && use_batched_desc && sparse_fast_q8k_q4v && breq->sinks == 0U &&
        wmma_direct_had_ok && (req->n_head_kv * n_streams) >= wmma_direct_min_wgs;
    if (use_wmma_direct) {
      num_splits = 1U;
      direct_sparse_out = true;
    } else {
      const std::uint32_t base_wgs =
          (wmma_decode_eligible ? req->n_head_kv : (req->n_head_kv * q_chunks)) * req->n_q;
      const std::uint32_t total_base_wgs = std::max<std::uint32_t>(1U, base_wgs * n_streams);
      // For WMMA decode (-np 2/-np 4), target exact single-wave 2*cu_count WGs (24 WGs =
      // 3 splits on -np 2, 32 WGs = 2 splits on -np 4), slashing split scratch & combine
      // traffic by 62.5%-66.7% while saturating all 12 CUs in 1 wave!
      const std::uint32_t wanted_splits =
          wmma_decode_eligible
              ? std::clamp<std::uint32_t>(
                    div_ceil(state().cu_count * 2U, total_base_wgs), 1U, 8U)
              : ((req->n_q == 1U)
                     ? std::max<std::uint32_t>(
                           3U, std::min<std::uint32_t>(8U, div_ceil(96U, total_base_wgs)))
                     : std::max<std::uint32_t>(
                           1U, std::min<std::uint32_t>(8U, div_ceil(48U, total_base_wgs))));
      num_splits = std::min<std::uint32_t>(wanted_splits, total_k);
      if (breq->sinks == 0U && had_addr == 0U && num_splits == 1U) {
        direct_sparse_out = true;
      } else {
        const std::size_t one_scratch =
            static_cast<std::size_t>(req->n_q) * static_cast<std::size_t>(req->n_head) *
            static_cast<std::size_t>(num_splits) * 132U * sizeof(float);
        split_stride = (one_scratch + 255ULL) & ~255ULL;
        if (!ensure_attn_split_scratch_buf(split_stride * n_streams)) {
          return false;
        }
      }
    }
  }

  // Stage 1+2 Fast Path (launch_pages <= 1024): single-dispatch fused Stream-Per-WG
  // landmark scorer + exact in-LDS radix Top-K across all streams (1 WG/stream, 0 scores[] DRAM,
  // 0 deep_select_topk_f32 dispatches). Covers both n_q == 1 decode AND warm multi-query masked
  // suffixes (q_last + q_mid + Bit-30 PAGE_ALL_ZERO_MASK + fast_fp)!
  bool fused_score_topk_done = false;
  bool all_streams_warm = true;
  bool all_streams_fast_fp = true;
  for (std::uint32_t st = 0U; st < n_streams; ++st) {
    if (layers[st]->warm_pages + 16U < launch_pages) {
      all_streams_warm = false;
    }
    if (resolve_sparse_fast_fp_bit(layers[st]) == 0U) {
      all_streams_fast_fp = false;
    }
  }
  const std::uint32_t batch_fast_fp_bit = all_streams_fast_fp ? 1048576U : 0U;
  const bool batch_cold_underfilled =
      !g_tls_capturing && !all_streams_warm && n_streams < state().cu_count;
  if (req->n_q == 1U && launch_pages <= 2048U && use_batched_desc && !batch_cold_underfilled) {
    std::uint64_t* d_cpu = nullptr;
    std::uint64_t d_va = 0U;
    if (alloc_gpu_sparse_desc_slot(&d_cpu, &d_va)) {
      for (std::uint32_t st = 0U; st < n_streams; ++st) {
        std::uint64_t* e = d_cpu + static_cast<std::size_t>(st) * 8U;
        e[0] = req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s;
        e[1] = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
        e[2] = ranges_va[st];
        e[3] = step_params_va[st];
        e[4] = layers[st]->lm_va;
        e[5] = layers[st]->fp_va;
        e[6] = g_gpu_sparse.sel_va + static_cast<std::uint64_t>(st) * g_gpu_sparse.sel_stride;
        e[7] = 0U;
      }
      PcKvSparseScoreF16 fpc{};
      fpc.q_addr = d_va;
      fpc.n_kv = req->n_kv;
      fpc.n_head = req->n_head;
      fpc.n_head_kv = req->n_head_kv;
      fpc.q_st_h = req->q_st_h;
      fpc.kv_st_k = req->kv_st_k;
      fpc.kv_st_g = req->kv_st_g;
      fpc.max_pages = launch_pages;
      fpc.sink_pages = cfg.sink_pages;
      fpc.recent_pages = cfg.recent_pages;
      fpc.flags = (eff_mask_pass & (1U | 4U | 8U | 512U)) | 8192U | batch_fast_fp_bit;
      fpc.n_q = total_k;
      fpc.q_st_t = req->q_st_t;
      const ShaderId btopk_sh =
          (launch_pages > 1024U) ? SH_KV_SPARSE_SCORE_TOPK_2048 : SH_KV_SPARSE_SCORE_TOPK;
      if (!submit_shader(btopk_sh, &fpc, sizeof(fpc), n_streams, 1U, 1U, false, false)) {
        return false;
      }
      fused_score_topk_done = true;
    }
  } else if (req->n_q > 1U && launch_pages <= 2048U && use_batched_desc && !g_tls_capturing &&
             all_streams_warm && req->mask != 0U && (eff_mask_pass & 1U) != 0U &&
             (req->mask & 3ULL) == 0ULL && (req->mask_st_t & 1U) == 0U &&
             (breq->mask_stride_s & 3ULL) == 0ULL) {
    const bool q_is_f16_b = (eff_mask_pass & 32768U) != 0U;
    const std::uint64_t q_stride_q =
        static_cast<std::uint64_t>(req->q_st_t) * (q_is_f16_b ? 2ULL : 4ULL);
    const std::uint64_t mask_stride_q = static_cast<std::uint64_t>(req->mask_st_t) * 2ULL;
    const std::uint32_t q_last = req->n_q - 1U;
    const std::uint32_t q_mid = req->n_q >> 1U;
    std::uint64_t* d_cpu = nullptr;
    std::uint64_t d_va = 0U;
    std::uint64_t* mf_cpu = nullptr;
    std::uint64_t mf_va = 0U;
    if ((q_stride_q & 15ULL) == 0ULL && (mask_stride_q & 3ULL) == 0ULL &&
        alloc_gpu_sparse_desc_slot(&d_cpu, &d_va) &&
        alloc_gpu_sparse_desc_slot(&mf_cpu, &mf_va)) {
      for (std::uint32_t st = 0U; st < n_streams; ++st) {
        const std::uint64_t q_st_base = req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s;
        const std::uint64_t m_st_base =
            req->mask + static_cast<std::uint64_t>(st) * breq->mask_stride_s;
        std::uint64_t* e = d_cpu + static_cast<std::size_t>(st) * 8U;
        e[0] = q_st_base + static_cast<std::uint64_t>(q_last) * q_stride_q;
        e[1] = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
        e[2] = (ranges_va[st] != 0U) ? (ranges_va[st] + static_cast<std::uint64_t>(q_last) * 8ULL)
                                     : 0U;
        e[3] = (req->n_q >= 4U) ? (q_st_base + static_cast<std::uint64_t>(q_mid) * q_stride_q) : 0U;
        e[4] = layers[st]->lm_va;
        e[5] = layers[st]->fp_va;
        e[6] = g_gpu_sparse.sel_va + static_cast<std::uint64_t>(st) * g_gpu_sparse.sel_stride;
        e[7] = m_st_base + static_cast<std::uint64_t>(q_last) * mask_stride_q;
        mf_cpu[st] = m_st_base;
      }
      PcKvSparseScoreF16 fpc{};
      fpc.q_addr = d_va;
      fpc.step_params_addr = mf_va;
      fpc.n_kv = req->n_kv;
      fpc.n_head = req->n_head;
      fpc.n_head_kv = req->n_head_kv;
      fpc.q_st_h = req->q_st_h;
      fpc.kv_st_k = req->kv_st_k;
      fpc.kv_st_g = req->kv_st_g;
      fpc.max_pages = launch_pages;
      fpc.sink_pages = cfg.sink_pages;
      fpc.recent_pages = cfg.recent_pages;
      fpc.flags = (eff_mask_pass & (1U | 4U | 8U | 512U)) | 8192U | 16384U |
                  (q_is_f16_b ? 32768U : 0U) | 65536U | 524288U | batch_fast_fp_bit;
      fpc.n_q = total_k;
      fpc.q_st_t = req->mask_st_t;
      const ShaderId btopk_sh2 =
          (launch_pages > 1024U) ? SH_KV_SPARSE_SCORE_TOPK_2048 : SH_KV_SPARSE_SCORE_TOPK;
      if (!submit_shader(btopk_sh2, &fpc, sizeof(fpc), n_streams, 1U, 1U, false, false)) {
        return false;
      }
      fused_score_topk_done = true;
    }
  }

  // Stage 1a (multi-query suffix n_q > 1): single-dispatch multi-stream qproj when outside capture.
  const bool use_qproj = (!fused_score_topk_done && req->n_q > 1U && g_gpu_sparse.qproj_va != 0U);
  if (use_qproj) {
    std::uint64_t* d_cpu = nullptr;
    std::uint64_t d_va = 0U;
    if (use_batched_desc && alloc_gpu_sparse_desc_slot(&d_cpu, &d_va)) {
      for (std::uint32_t st = 0U; st < n_streams; ++st) {
        std::uint64_t* e = d_cpu + static_cast<std::size_t>(st) * 8U;
        e[0] = req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s;
        e[1] = 0U;
        e[2] = 0U;
        e[3] = 0U;
        e[4] = 0U;
        e[5] = 0U;
        e[6] = g_gpu_sparse.qproj_va + static_cast<std::uint64_t>(st) * g_gpu_sparse.qproj_stride;
        e[7] = 0U;
      }
      PcKvSparseScoreF16 qp_pc{};
      qp_pc.q_addr = d_va;
      qp_pc.n_kv = req->n_kv;
      qp_pc.n_head = req->n_head;
      qp_pc.n_head_kv = req->n_head_kv;
      qp_pc.q_st_h = req->q_st_h;
      qp_pc.max_pages = req->n_q;
      qp_pc.flags = 2048U | 8192U;
      qp_pc.n_q = req->n_q;
      qp_pc.q_st_t = req->q_st_t;
      if (!submit_shader(SH_KV_SPARSE_SCORE_F16, &qp_pc, sizeof(qp_pc), req->n_q, n_streams, 1U,
                         false, false)) {
        return false;
      }
    } else {
      for (std::uint32_t st = 0U; st < n_streams; ++st) {
        PcKvSparseScoreF16 qp_pc{};
        qp_pc.q_addr = req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s;
        qp_pc.scores_addr =
            g_gpu_sparse.qproj_va + static_cast<std::uint64_t>(st) * g_gpu_sparse.qproj_stride;
        qp_pc.n_kv = req->n_kv;
        qp_pc.n_head = req->n_head;
        qp_pc.n_head_kv = req->n_head_kv;
        qp_pc.q_st_h = req->q_st_h;
        qp_pc.max_pages = req->n_q;
        qp_pc.flags = 2048U;
        qp_pc.n_q = req->n_q;
        qp_pc.q_st_t = req->q_st_t;
        if (!submit_shader(SH_KV_SPARSE_SCORE_F16, &qp_pc, sizeof(qp_pc), req->n_q, 1U, 1U,
                           st > 0U, false)) {
          return false;
        }
      }
    }
  }

  // Stage 1b: single-dispatch multi-stream landmark update + page scoring (1 dispatch for all streams!).
  if (!fused_score_topk_done) {
    std::uint64_t* d_cpu = nullptr;
    std::uint64_t d_va = 0U;
    if (use_batched_desc && alloc_gpu_sparse_desc_slot(&d_cpu, &d_va)) {
      for (std::uint32_t st = 0U; st < n_streams; ++st) {
        std::uint64_t* e = d_cpu + static_cast<std::size_t>(st) * 8U;
        e[0] = use_qproj
                   ? (g_gpu_sparse.qproj_va +
                      static_cast<std::uint64_t>(st) * g_gpu_sparse.qproj_stride)
                   : (req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s);
        e[1] = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
        e[2] = ranges_va[st];
        e[3] = step_params_va[st];
        e[4] = layers[st]->lm_va;
        e[5] = layers[st]->fp_va;
        e[6] = g_gpu_sparse.scores_va + static_cast<std::uint64_t>(st) * g_gpu_sparse.scores_stride;
        e[7] = 0U;
      }
      PcKvSparseScoreF16 sc_pc{};
      sc_pc.q_addr = d_va;
      sc_pc.n_kv = req->n_kv;
      sc_pc.n_head = req->n_head;
      sc_pc.n_head_kv = req->n_head_kv;
      sc_pc.q_st_h = req->q_st_h;
      sc_pc.kv_st_k = req->kv_st_k;
      sc_pc.kv_st_g = req->kv_st_g;
      sc_pc.max_pages = launch_pages;
      sc_pc.sink_pages = cfg.sink_pages;
      sc_pc.recent_pages = cfg.recent_pages;
      sc_pc.flags =
          (eff_mask_pass & (1U | 4U | 8U | 512U)) | (use_qproj ? 4096U : 0U) | 8192U;
      sc_pc.n_q = req->n_q;
      sc_pc.q_st_t = req->q_st_t;
      if (!submit_shader(SH_KV_SPARSE_SCORE_F16, &sc_pc, sizeof(sc_pc), launch_pages, n_streams, 1U,
                         false, false)) {
        return false;
      }
    } else {
      for (std::uint32_t st = 0U; st < n_streams; ++st) {
        PcKvSparseScoreF16 sc_pc{};
        sc_pc.q_addr = use_qproj
                           ? (g_gpu_sparse.qproj_va +
                              static_cast<std::uint64_t>(st) * g_gpu_sparse.qproj_stride)
                           : (req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s);
        sc_pc.k_addr = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
        sc_pc.ranges_addr = ranges_va[st];
        sc_pc.step_params_addr = step_params_va[st];
        sc_pc.landmarks_addr = layers[st]->lm_va;
        sc_pc.meta_fp_addr = layers[st]->fp_va;
        sc_pc.scores_addr =
            g_gpu_sparse.scores_va + static_cast<std::uint64_t>(st) * g_gpu_sparse.scores_stride;
        sc_pc.n_kv = req->n_kv;
        sc_pc.n_head = req->n_head;
        sc_pc.n_head_kv = req->n_head_kv;
        sc_pc.q_st_h = req->q_st_h;
        sc_pc.kv_st_k = req->kv_st_k;
        sc_pc.kv_st_g = req->kv_st_g;
        sc_pc.max_pages = launch_pages;
        sc_pc.sink_pages = cfg.sink_pages;
        sc_pc.recent_pages = cfg.recent_pages;
        sc_pc.flags = (eff_mask_pass & (1U | 4U | 8U | 512U)) | (use_qproj ? 4096U : 0U);
        sc_pc.n_q = req->n_q;
        sc_pc.q_st_t = req->q_st_t;
        if (!submit_shader(SH_KV_SPARSE_SCORE_F16, &sc_pc, sizeof(sc_pc), launch_pages, 1U, 1U,
                           st > 0U, false)) {
          return false;
        }
      }
    }
  }

  // Stage 2: Single-dispatch multi-row DeepSelect radix Top-K across all streams (rows = n_streams).
  if (!fused_score_topk_done) {
    PcDeepSelectTopkF32 tk_pc{};
    tk_pc.src_addr = g_gpu_sparse.scores_va;
    tk_pc.dst_idx_addr = g_gpu_sparse.sel_va;
    tk_pc.dst_vals_addr = 0U;
    tk_pc.rows = n_streams;
    tk_pc.cols = launch_pages;
    tk_pc.k = total_k;
    tk_pc.src_stride_elems = static_cast<std::uint32_t>(g_gpu_sparse.scores_stride / sizeof(float));
    tk_pc.dst_stride_elems =
        static_cast<std::uint32_t>(g_gpu_sparse.sel_stride / sizeof(std::int32_t));
    tk_pc.flags = 1U;
    if (!submit_shader(SH_DEEP_SELECT_TOPK_F32, &tk_pc, sizeof(tk_pc), n_streams, 1U, 1U,
                       false, false)) {
      return false;
    }
  }
  if (!g_tls_capturing) {
    for (std::uint32_t st = 0U; st < n_streams; ++st) {
      layers[st]->warm_pages = std::max(layers[st]->warm_pages, launch_pages);
    }
  }

  if (use_sparse_coopmat) {
    const std::uint32_t br_eff = 64U / pack_heads;
    const std::uint32_t pack_bit =
        (pack_heads == 4U) ? 8192U : ((pack_heads == 2U) ? 4096U : 0U);
    const std::uint32_t gy =
        (pack_heads > 1U) ? (req->n_head_kv * div_ceil(group, pack_heads)) : req->n_head;
    std::uint64_t* d_cpu = nullptr;
    std::uint64_t d_va = 0U;
    if (use_batched_desc && alloc_gpu_sparse_desc_slot(&d_cpu, &d_va)) {
      for (std::uint32_t st = 0U; st < n_streams; ++st) {
        std::uint64_t* e = d_cpu + static_cast<std::size_t>(st) * 8U;
        e[0] = req->out + static_cast<std::uint64_t>(st) * breq->out_stride_s;
        e[1] = req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s;
        e[2] = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
        e[3] = req->v + static_cast<std::uint64_t>(st) * breq->v_stride_s;
        e[4] = (req->mask != 0U)
                   ? (req->mask + static_cast<std::uint64_t>(st) * breq->mask_stride_s)
                   : 0U;
        e[5] = ranges_va[st];
        e[6] = step_params_va[st];
        e[7] = g_gpu_sparse.sel_va + static_cast<std::uint64_t>(st) * g_gpu_sparse.sel_stride;
      }
      std::uint64_t comb_had_unused = 0U;
      std::uint32_t comb_flags_unused = 0U;
      std::uint64_t coopmat_had_sinks = 0U;
      resolve_attn_hadamard(had_addr, had_flags, &comb_had_unused, &comb_flags_unused,
                            &coopmat_had_sinks);
      PcFlashAttnGqa128 spc{};
      spc.out_addr = d_va;
      spc.sinks_addr = coopmat_had_sinks;
      spc.n_kv = req->n_kv;
      spc.n_head = req->n_head;
      spc.n_head_kv = req->n_head_kv;
      spc.n_q = req->n_q;
      spc.scale = req->scale;
      spc.q_st_t = req->q_st_t;
      spc.q_st_h = req->q_st_h;
      spc.kv_st_k = req->kv_st_k;
      spc.kv_st_g = req->kv_st_g;
      spc.mask_st_t = req->mask_st_t;
      spc.out_st_h = req->out_st_h;
      spc.out_st_t = req->out_st_t;
      const std::uint32_t had_bit = (had_addr != 0U && had_flags == 4096U) ? 16384U : 0U;
      const bool sparse_fast_q8k_q4v_fwht64 =
          (had_bit != 0U) && ((coopmat_had_sinks & 1ULL) != 0ULL) &&
          ((eff_mask_pass & (2U | 4U | 8U | 32U | 128U | 256U | 512U)) ==
           (2U | 4U | 256U | 512U));
      const std::uint32_t pack128_b = select_coopmat128_pack_heads(req->n_q, group);
      const std::uint32_t br128_b = 128U / pack128_b;
      const std::uint32_t gy128_b =
          (pack128_b > 1U) ? (req->n_head_kv * div_ceil(group, pack128_b)) : req->n_head;
      const std::uint32_t gx128_b = div_ceil(req->n_q, br128_b);
      const bool use_cm128_b =
          sparse_fast_q8k_q4v_fwht64 && (pack128_b >= 2U) &&
          (gx128_b * gy128_b * n_streams >= std::min<std::uint32_t>(state().cu_count, 8U));
      const std::uint32_t eff_pack_b = use_cm128_b ? pack128_b : pack_heads;
      const std::uint32_t eff_br_b = use_cm128_b ? br128_b : br_eff;
      const std::uint32_t eff_pack_bit_b =
          (eff_pack_b == 8U) ? 12288U : ((eff_pack_b == 4U) ? 8192U : ((eff_pack_b == 2U) ? 4096U : 0U));
      const std::uint32_t eff_gy_b = use_cm128_b ? gy128_b : gy;
      spc.mask_pass =
          (eff_mask_pass & 0xFFFFU) | 1024U | 2048U | eff_pack_bit_b | had_bit | (total_k << 16U);
      const ShaderId batch_cm_sh =
          use_cm128_b
              ? SH_FLASH_ATTN_GQA128_COOPMAT128_SPARSE_Q8K_Q4V_FWHT64
              : (sparse_fast_q8k_q4v_fwht64 ? SH_FLASH_ATTN_GQA128_COOPMAT_SPARSE_Q8K_Q4V_FWHT64
                                            : SH_FLASH_ATTN_GQA128_COOPMAT);
      if (!submit_shader(batch_cm_sh, &spc, sizeof(spc),
                         div_ceil(req->n_q, eff_br_b), eff_gy_b, n_streams, false, true)) {
        return false;
      }
    } else {
      if (had_addr != 0U) return false;
      for (std::uint32_t st = 0U; st < n_streams; ++st) {
        PcFlashAttnGqa128 spc{};
        spc.out_addr = req->out + static_cast<std::uint64_t>(st) * breq->out_stride_s;
        spc.q_addr = req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s;
        spc.k_addr = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
        spc.v_addr = req->v + static_cast<std::uint64_t>(st) * breq->v_stride_s;
        spc.mask_addr = (req->mask != 0U)
                            ? (req->mask + static_cast<std::uint64_t>(st) * breq->mask_stride_s)
                            : 0U;
        spc.ranges_addr = ranges_va[st];
        spc.step_params_addr = step_params_va[st];
        spc.sinks_addr =
            g_gpu_sparse.sel_va + static_cast<std::uint64_t>(st) * g_gpu_sparse.sel_stride;
        spc.n_kv = req->n_kv;
        spc.n_head = req->n_head;
        spc.n_head_kv = req->n_head_kv;
        spc.n_q = req->n_q;
        spc.scale = req->scale;
        spc.q_st_t = req->q_st_t;
        spc.q_st_h = req->q_st_h;
        spc.kv_st_k = req->kv_st_k;
        spc.kv_st_g = req->kv_st_g;
        spc.mask_st_t = req->mask_st_t;
        spc.out_st_h = req->out_st_h;
        spc.out_st_t = req->out_st_t;
        spc.mask_pass = (eff_mask_pass & 0xFFFFU) | 1024U | pack_bit | (total_k << 16U);
        if (!submit_shader(SH_FLASH_ATTN_GQA128_COOPMAT, &spc, sizeof(spc),
                           div_ceil(req->n_q, br_eff), gy, 1U, st > 0U, st + 1U == n_streams)) {
          return false;
        }
      }
    }
  } else {
    // Stage 3: Single-dispatch multi-stream Sparse FlashDecoding across ALL streams simultaneously.
    // On n_q==1 decode with GQA group in [2..16], pack all GQA query heads into 16x16x16 WMMA rows
    // (1 full 64-token sparse page per iteration, 4 waves x 16 tokens, 0 compaction, 4x fewer barriers).
    const bool use_sparse_wmma_decode =
        wmma_decode_eligible && (!direct_sparse_out || wmma_direct_had_ok);
    const std::uint32_t wmma_direct_had_bit =
        (use_sparse_wmma_decode && direct_sparse_out && had_addr != 0U && had_flags == 4096U &&
         (direct_had_sinks & 1ULL) != 0ULL)
            ? 16384U
            : 0U;
    const bool sparse_fast_q8k_q4v_direct_fwht64 =
        use_sparse_wmma_decode && direct_sparse_out && use_batched_desc &&
        (wmma_direct_had_bit != 0U) && sparse_fast_q8k_q4v;
    const bool sparse_fast_q8k_q4v_direct_nohad =
        use_sparse_wmma_decode && direct_sparse_out && use_batched_desc &&
        (wmma_direct_had_bit == 0U) && sparse_fast_q8k_q4v;
    const ShaderId sparse_sh = use_sparse_wmma_decode
        ? (sparse_fast_q8k_q4v_direct_fwht64
               ? SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V_DIRECT_FWHT64
               : (sparse_fast_q8k_q4v_direct_nohad
                      ? SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V_DIRECT
                      : ((!direct_sparse_out && sparse_fast_q8k_q4v)
                             ? SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V
                             : SH_FLASH_ATTN_GQA128_SPARSE_WMMA)))
        : SH_FLASH_ATTN_GQA128_SPARSE;
    const std::uint32_t sparse_gx =
        use_sparse_wmma_decode ? req->n_head_kv : (req->n_head_kv * q_chunks);
    std::uint64_t* d_cpu = nullptr;
    std::uint64_t d_va = 0U;
    if (use_batched_desc && alloc_gpu_sparse_desc_slot(&d_cpu, &d_va)) {
      for (std::uint32_t st = 0U; st < n_streams; ++st) {
        std::uint64_t* e = d_cpu + static_cast<std::size_t>(st) * 8U;
        e[0] = direct_sparse_out
                   ? (req->out + static_cast<std::uint64_t>(st) * breq->out_stride_s)
                   : (g_attn_split_scratch_tls.va + static_cast<std::uint64_t>(st) * split_stride);
        e[1] = req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s;
        e[2] = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
        e[3] = req->v + static_cast<std::uint64_t>(st) * breq->v_stride_s;
        e[4] = (req->mask != 0U)
                   ? (req->mask + static_cast<std::uint64_t>(st) * breq->mask_stride_s)
                   : 0U;
        e[5] = ranges_va[st];
        e[6] = step_params_va[st];
        e[7] = g_gpu_sparse.sel_va + static_cast<std::uint64_t>(st) * g_gpu_sparse.sel_stride;
      }
      PcFlashAttnGqa128 spc{};
      spc.out_addr = d_va;
      spc.q_addr = static_cast<std::uint64_t>(num_splits);
      spc.sinks_addr = (wmma_direct_had_bit != 0U) ? direct_had_sinks : 0U;
      spc.n_kv = req->n_kv;
      spc.n_head = req->n_head;
      spc.n_head_kv = req->n_head_kv;
      spc.n_q = req->n_q;
      spc.scale = req->scale;
      spc.q_st_t = req->q_st_t;
      spc.q_st_h = req->q_st_h;
      spc.kv_st_k = req->kv_st_k;
      spc.kv_st_g = req->kv_st_g;
      spc.mask_st_t = req->mask_st_t;
      spc.out_st_h = req->out_st_h;
      spc.out_st_t = req->out_st_t;
      spc.mask_pass = (eff_mask_pass & 0xFFFFU) | (direct_sparse_out ? 1024U : 0U) | 2048U |
                      wmma_direct_had_bit | (total_k << 16U);
      if (!submit_shader(sparse_sh, &spc, sizeof(spc), sparse_gx, req->n_q,
                         n_streams * num_splits, false, direct_sparse_out)) {
        return false;
      }
    } else {
      if (wmma_direct_had_bit != 0U) return false;
      for (std::uint32_t st = 0U; st < n_streams; ++st) {
        PcFlashAttnGqa128 spc{};
        spc.out_addr =
            direct_sparse_out
                ? (req->out + static_cast<std::uint64_t>(st) * breq->out_stride_s)
                : (g_attn_split_scratch_tls.va + static_cast<std::uint64_t>(st) * split_stride);
        spc.q_addr = req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s;
        spc.k_addr = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
        spc.v_addr = req->v + static_cast<std::uint64_t>(st) * breq->v_stride_s;
        spc.mask_addr = (req->mask != 0U)
                            ? (req->mask + static_cast<std::uint64_t>(st) * breq->mask_stride_s)
                            : 0U;
        spc.ranges_addr = ranges_va[st];
        spc.step_params_addr = step_params_va[st];
        spc.sinks_addr =
            g_gpu_sparse.sel_va + static_cast<std::uint64_t>(st) * g_gpu_sparse.sel_stride;
        spc.n_kv = req->n_kv;
        spc.n_head = req->n_head;
        spc.n_head_kv = req->n_head_kv;
        spc.n_q = req->n_q;
        spc.scale = req->scale;
        spc.q_st_t = req->q_st_t;
        spc.q_st_h = req->q_st_h;
        spc.kv_st_k = req->kv_st_k;
        spc.kv_st_g = req->kv_st_g;
        spc.mask_st_t = req->mask_st_t;
        spc.out_st_h = req->out_st_h;
        spc.out_st_t = req->out_st_t;
        spc.mask_pass = (eff_mask_pass & 0xFFFFU) | (direct_sparse_out ? 1024U : 0U) |
                        (total_k << 16U);
        const bool is_last_stage = direct_sparse_out && (st + 1U == n_streams);
        if (!submit_shader(sparse_sh, &spc, sizeof(spc), sparse_gx, req->n_q, num_splits,
                           st > 0U, is_last_stage)) {
          return false;
        }
      }
    }

    // Stage 4: single-dispatch multi-stream Split-KV combine (skipped when direct_sparse_out is active!).
    if (!direct_sparse_out) {
      std::uint64_t* c_cpu = nullptr;
      std::uint64_t c_va = 0U;
      if (use_batched_desc && alloc_gpu_sparse_desc_slot(&c_cpu, &c_va)) {
        for (std::uint32_t st = 0U; st < n_streams; ++st) {
          c_cpu[static_cast<std::size_t>(st) * 2U + 0U] =
              req->out + static_cast<std::uint64_t>(st) * breq->out_stride_s;
          c_cpu[static_cast<std::size_t>(st) * 2U + 1U] =
              g_attn_split_scratch_tls.va + static_cast<std::uint64_t>(st) * split_stride;
        }
        PcFlashAttnCombine cpc{};
        cpc.out_addr = c_va;
        cpc.scratch_addr = 0U;
        cpc.sinks_addr = breq->sinks;
        cpc.had_addr = comb_had_field;
        cpc.n_head = req->n_head;
        cpc.n_q = req->n_q;
        cpc.num_splits = num_splits;
        cpc.out_st_h = req->out_st_h;
        cpc.out_st_t = req->out_st_t;
        cpc.flags = eff_mask_pass | 2048U | comb_had_flags;
        if (!submit_shader(SH_FLASH_ATTN_GQA128_COMBINE, &cpc, sizeof(cpc), req->n_head, req->n_q,
                           n_streams, false, true)) {
          return false;
        }
      } else {
        for (std::uint32_t st = 0U; st < n_streams; ++st) {
          PcFlashAttnCombine cpc{};
          cpc.out_addr = req->out + static_cast<std::uint64_t>(st) * breq->out_stride_s;
          cpc.scratch_addr =
              g_attn_split_scratch_tls.va + static_cast<std::uint64_t>(st) * split_stride;
          cpc.sinks_addr = breq->sinks;
          cpc.had_addr = comb_had_field;
          cpc.n_head = req->n_head;
          cpc.n_q = req->n_q;
          cpc.num_splits = num_splits;
          cpc.out_st_h = req->out_st_h;
          cpc.out_st_t = req->out_st_t;
          cpc.flags = eff_mask_pass | comb_had_flags;
          if (!submit_shader(SH_FLASH_ATTN_GQA128_COMBINE, &cpc, sizeof(cpc), req->n_head, req->n_q,
                             1U, st > 0U, st + 1U == n_streams)) {
            return false;
          }
        }
      }
    }
  }

  const std::uint64_t sel_tokens = static_cast<std::uint64_t>(total_k) * 64ULL;
  if (g_tls_capturing) {
    g_tls_cap_sparse_dispatches += n_streams;
    g_tls_cap_sparse_eval += static_cast<std::uint64_t>(req->n_kv) * n_streams;
    g_tls_cap_sparse_sel += sel_tokens * n_streams;
  } else {
    g_gpu_sparse.dispatches.fetch_add(n_streams, std::memory_order_relaxed);
    g_gpu_sparse.tokens_eval.fetch_add(static_cast<std::uint64_t>(req->n_kv) * n_streams,
                                       std::memory_order_relaxed);
    g_gpu_sparse.tokens_sel.fetch_add(sel_tokens * n_streams, std::memory_order_relaxed);
  }
  return true;
}

bool dispatch_attention_batch_impl(const mf_compute_attention_batch_request* breq,
                                   std::uint64_t had_addr,
                                   std::uint32_t had_flags) noexcept {
  if (!breq || breq->n_streams == 0U || breq->n_streams > 32U) return false;
  const std::uint32_t n_streams = breq->n_streams;
  if (n_streams == 1U) {
    mf_compute_attention_request r = breq->base;
    if ((breq->disjoint_mask_bits & 1U) != 0U) r.mask_pass |= 2048U;
    return dispatch_attention(&r, breq->sinks, had_addr, had_flags);
  }
  const mf_compute_attention_request* req = &breq->base;
  if (!req->out || !req->q || !req->k || !req->v || !req->dv || !req->n_head ||
      !req->n_head_kv || !req->n_q || !req->n_kv || !std::isfinite(req->scale)) {
    return false;
  }
  const bool out_f16 = (req->mask_pass & 2U) != 0U;
  const bool split_kv = (req->mask_pass & 512U) != 0U;
  const bool k_q8 = (req->mask_pass & 4U) != 0U;
  const bool k_q4 = (req->mask_pass & 8U) != 0U;
  const bool v_q8 = split_kv ? ((req->mask_pass & 128U) != 0U) : k_q8;
  const bool v_q4 = split_kv ? ((req->mask_pass & 256U) != 0U) : k_q4;
  if ((k_q8 && k_q4) || (v_q8 && v_q4)) return false;
  const bool k_quant = k_q8 || k_q4;
  const bool v_quant = v_q8 || v_q4;
  const bool kv_quant = k_quant || v_quant;
  const std::uint32_t clean_mask_pass = req->mask_pass & ~2048U;
  const std::uint32_t eff_mask_pass =
      (breq->sinks != 0U) ? (clean_mask_pass | 32U) : (clean_mask_pass & ~32U);

  const std::uint64_t out_align = out_f16 ? 7ULL : 15ULL;
  const std::uint64_t k_align = k_quant ? 1ULL : 15ULL;
  const std::uint64_t v_align = v_quant ? 1ULL : 15ULL;
  bool gqa_eligible =
      req->dv == 128U && (req->n_head % req->n_head_kv) == 0U &&
      (req->n_head / req->n_head_kv) >= 2U && (req->q & 15ULL) == 0ULL &&
      (breq->q_stride_s & 15ULL) == 0ULL &&
      ((req->out & out_align) == 0ULL) && ((breq->out_stride_s & out_align) == 0ULL) &&
      ((req->k & k_align) == 0ULL) && ((breq->k_stride_s & k_align) == 0ULL) &&
      ((req->v & v_align) == 0ULL) && ((breq->v_stride_s & v_align) == 0ULL) &&
      (req->q_st_t & 3U) == 0U && (req->q_st_h & 3U) == 0U &&
      (req->out_st_t & 3U) == 0U && (req->out_st_h & 3U) == 0U &&
      (!out_f16 || (req->out_st_h == 128U && req->out_st_t == req->n_head * 128U)) &&
      (split_kv ? (req->kv_st_k > 0U && req->kv_st_g > 0U)
                : (kv_quant ? ((req->kv_st_k & 1U) == 0U && (req->kv_st_g & 1U) == 0U)
                            : ((req->kv_st_k & 7U) == 0U && (req->kv_st_g & 7U) == 0U)));
  if (!gqa_eligible || n_streams > GpuSparseState::kMaxBatchStreams) {
    // Fallback to per-stream dispatch for generic dv != 128 or >16 streams.
    for (std::uint32_t st = 0U; st < n_streams; ++st) {
      mf_compute_attention_request r = *req;
      r.out = req->out + static_cast<std::uint64_t>(st) * breq->out_stride_s;
      r.q = req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s;
      r.k = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
      r.v = req->v + static_cast<std::uint64_t>(st) * breq->v_stride_s;
      r.mask = (req->mask != 0U) ? (req->mask + static_cast<std::uint64_t>(st) * breq->mask_stride_s) : 0U;
      r.mask_pass = clean_mask_pass | (((breq->disjoint_mask_bits >> st) & 1U) ? 2048U : 0U);
      if (!dispatch_attention(&r, breq->sinks, had_addr, had_flags)) return false;
    }
    return true;
  }

  std::array<std::uint64_t, GpuSparseState::kMaxBatchStreams> step_params_va{};
  if (g_tls_capturing) {
    auto& s = state();
    if (s.step_params_va == 0U ||
        g_tls_capture_attn_idx + n_streams > VkDirectState::kMaxStepParamSlots) {
      g_tls_capture_aborted = true;
      return false;
    }
    for (std::uint32_t st = 0U; st < n_streams; ++st) {
      step_params_va[st] = s.step_params_va +
                           static_cast<std::uint64_t>(g_tls_capture_attn_idx++) *
                               sizeof(VkDirectState::StepParamEntry);
    }
  }

  // Pass 0: Multi-stream cached mask ranges (16-slot cache -> Layer 0 only, single batched dispatch!).
  std::array<std::uint64_t, GpuSparseState::kMaxBatchStreams> ranges_va{};
  if ((req->mask_pass & 1U) != 0U && req->mask != 0U && (g_tls_capturing || req->n_kv >= 128U)) {
    const std::size_t needed = static_cast<std::size_t>(req->n_q) * 4U * sizeof(std::uint32_t);
    if (!ensure_attn_mask_ranges_buf(needed)) {
      return false;
    }
    auto& mr = g_attn_ranges_tls;
    const std::uint64_t epoch =
        mf_vk_queue_flushes() ^ (mf_vk_queue_graph_epoch() * UINT64_C(0x9e3779b97f4a7c15));
    std::array<std::uint32_t, GpuSparseState::kMaxBatchStreams> miss_st{};
    std::array<std::uint64_t, GpuSparseState::kMaxBatchStreams> miss_slot_va{};
    std::array<std::uint64_t, GpuSparseState::kMaxBatchStreams> miss_mask_va{};
    std::uint32_t n_miss = 0U;
    for (std::uint32_t st = 0U; st < n_streams; ++st) {
      const std::uint64_t mask_va = req->mask + static_cast<std::uint64_t>(st) * breq->mask_stride_s;
      bool hit = false;
      if (g_tls_graph_async) {
        for (std::uint32_t i = 0U; i < AttnRangesTlsState::kMaxSlots; ++i) {
          const auto& sl = mr.slots[i];
          if (sl.valid && sl.epoch == epoch && sl.mask == mask_va && sl.nq == req->n_q &&
              sl.nkv == req->n_kv && sl.st == req->mask_st_t) {
            ranges_va[st] = mr.va + static_cast<std::uint64_t>(i) * mr.slot_stride;
            hit = true;
            break;
          }
        }
      }
      if (!hit) {
        const std::uint32_t slot_idx = mr.next_slot % AttnRangesTlsState::kMaxSlots;
        mr.next_slot = (slot_idx + 1U) % AttnRangesTlsState::kMaxSlots;
        const std::uint64_t slot_va = mr.va + static_cast<std::uint64_t>(slot_idx) * mr.slot_stride;
        auto& sl = mr.slots[slot_idx];
        sl.epoch = epoch;
        sl.mask = mask_va;
        sl.nq = req->n_q;
        sl.nkv = req->n_kv;
        sl.st = req->mask_st_t;
        sl.valid = g_tls_graph_async;
        ranges_va[st] = slot_va;
        miss_st[n_miss] = st;
        miss_slot_va[n_miss] = slot_va;
        miss_mask_va[n_miss] = mask_va;
        ++n_miss;
      }
    }
    if (n_miss > 0U) {
      std::uint64_t* d_cpu = nullptr;
      std::uint64_t d_va = 0U;
      if (n_miss > 1U && alloc_gpu_sparse_desc_slot(&d_cpu, &d_va)) {
        for (std::uint32_t k = 0U; k < n_miss; ++k) {
          std::uint64_t* e = d_cpu + static_cast<std::size_t>(k) * 8U;
          e[0] = miss_slot_va[k];
          e[1] = miss_mask_va[k];
          e[2] = step_params_va[miss_st[k]];
          e[3] = 0U;
          e[4] = 0U;
          e[5] = 0U;
          e[6] = 0U;
          e[7] = 0U;
        }
        PcAttnMaskRanges pc{};
        pc.out_ranges_addr = d_va;
        pc.mask_addr = 0U;
        pc.step_params_addr = 0U;
        pc.n_q = req->n_q;
        pc.n_kv = req->n_kv;
        pc.mask_st_t = req->mask_st_t;
        pc.pad = 1U;
        if (!submit_shader(SH_ATTN_MASK_RANGES_F16, &pc, sizeof(pc), 1U, req->n_q, n_miss, false,
                           false)) {
          return false;
        }
      } else {
        for (std::uint32_t k = 0U; k < n_miss; ++k) {
          PcAttnMaskRanges pc{};
          pc.out_ranges_addr = miss_slot_va[k];
          pc.mask_addr = miss_mask_va[k];
          pc.step_params_addr = step_params_va[miss_st[k]];
          pc.n_q = req->n_q;
          pc.n_kv = req->n_kv;
          pc.mask_st_t = req->mask_st_t;
          if (!submit_shader(SH_ATTN_MASK_RANGES_F16, &pc, sizeof(pc), 1U, req->n_q, 1U, k > 0U,
                             false)) {
            return false;
          }
        }
      }
    }
  }

  static int coop_attn_cached = -1;
  static int split_kv_cached = -1;
  if (coop_attn_cached < 0) {
    const char* env = std::getenv("MF_METAFLUX_ATTN_WMMA");
    coop_attn_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
    const char* senv = std::getenv("MF_METAFLUX_ATTN_SPLIT_KV");
    split_kv_cached = (!senv || std::strcmp(senv, "0") != 0) ? 1 : 0;
  }
  const std::uint32_t group = req->n_head / req->n_head_kv;
  const std::uint32_t q_chunks = (group + 7U) >> 3U;

  // Fast Path A: Multi-stream parallel 4-stage GPU-Sparse DeepSelect attention.
  if (try_dispatch_gpu_sparse_attention_batch(breq, n_streams, ranges_va.data(),
                                              step_params_va.data(), eff_mask_pass, q_chunks,
                                              had_addr, had_flags)) {
    return true;
  }

  // Fast Path B: Multi-stream parallel Dense CoopMat (n_q >= 16, supports fused 64x64 Hadamard!).
  const bool batch_dense_had_ok =
      (had_addr == 0U) || (had_flags == 4096U && n_streams > 1U);
  if (batch_dense_had_ok && coop_attn_cached != 0 && state().coopmat_fp16 && req->n_q >= 16U) {
    bool all_pref = true;
    for (std::uint32_t st = 0U; st < n_streams; ++st) {
      mf_compute_attention_request st_req = *req;
      st_req.mask = (req->mask != 0U)
                        ? (req->mask + static_cast<std::uint64_t>(st) * breq->mask_stride_s)
                        : 0U;
      if (!attn_mask_prefers_prefill_coopmat(&st_req)) {
        all_pref = false;
        break;
      }
    }
    if (all_pref) {
      const std::uint32_t pack_heads = select_coopmat_pack_heads(req->n_q, group);
      const std::uint32_t br_eff = 64U / pack_heads;
      const std::uint32_t pack_bit =
          (pack_heads == 4U) ? 8192U : ((pack_heads == 2U) ? 4096U : 0U);
      const std::uint32_t gy =
          (pack_heads > 1U) ? (req->n_head_kv * div_ceil(group, pack_heads)) : req->n_head;
      std::uint64_t* d_cpu = nullptr;
      std::uint64_t d_va = 0U;
      if (n_streams > 1U && alloc_gpu_sparse_desc_slot(&d_cpu, &d_va)) {
        for (std::uint32_t st = 0U; st < n_streams; ++st) {
          std::uint64_t* e = d_cpu + static_cast<std::size_t>(st) * 8U;
          e[0] = req->out + static_cast<std::uint64_t>(st) * breq->out_stride_s;
          e[1] = req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s;
          e[2] = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
          e[3] = req->v + static_cast<std::uint64_t>(st) * breq->v_stride_s;
          e[4] = (req->mask != 0U)
                     ? (req->mask + static_cast<std::uint64_t>(st) * breq->mask_stride_s)
                     : 0U;
          e[5] = ranges_va[st];
          e[6] = step_params_va[st];
          e[7] = breq->sinks;
        }
        std::uint64_t comb_had_unused = 0U;
        std::uint32_t comb_flags_unused = 0U;
        std::uint64_t coopmat_had_sinks = 0U;
        resolve_attn_hadamard(had_addr, had_flags, &comb_had_unused, &comb_flags_unused,
                              &coopmat_had_sinks);
        PcFlashAttnGqa128 dpc{};
        dpc.out_addr = d_va;
        dpc.sinks_addr = coopmat_had_sinks;
        dpc.n_kv = req->n_kv;
        dpc.n_head = req->n_head;
        dpc.n_head_kv = req->n_head_kv;
        dpc.n_q = req->n_q;
        dpc.scale = req->scale;
        dpc.q_st_t = req->q_st_t;
        dpc.q_st_h = req->q_st_h;
        dpc.kv_st_k = req->kv_st_k;
        dpc.kv_st_g = req->kv_st_g;
        dpc.mask_st_t = req->mask_st_t;
        dpc.out_st_h = req->out_st_h;
        dpc.out_st_t = req->out_st_t;
        const std::uint32_t had_bit = (had_addr != 0U && had_flags == 4096U) ? 16384U : 0U;
        dpc.mask_pass = eff_mask_pass | 2048U | pack_bit | had_bit;
        if (!submit_shader(SH_FLASH_ATTN_GQA128_COOPMAT, &dpc, sizeof(dpc),
                           div_ceil(req->n_q, br_eff), gy, n_streams, false, true)) {
          return false;
        }
      } else {
        if (had_addr != 0U) return false;
        for (std::uint32_t st = 0U; st < n_streams; ++st) {
          PcFlashAttnGqa128 dpc{};
          dpc.out_addr = req->out + static_cast<std::uint64_t>(st) * breq->out_stride_s;
          dpc.q_addr = req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s;
          dpc.k_addr = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
          dpc.v_addr = req->v + static_cast<std::uint64_t>(st) * breq->v_stride_s;
          dpc.mask_addr = (req->mask != 0U)
                              ? (req->mask + static_cast<std::uint64_t>(st) * breq->mask_stride_s)
                              : 0U;
          dpc.ranges_addr = ranges_va[st];
          dpc.step_params_addr = step_params_va[st];
          dpc.sinks_addr = breq->sinks;
          dpc.n_kv = req->n_kv;
          dpc.n_head = req->n_head;
          dpc.n_head_kv = req->n_head_kv;
          dpc.n_q = req->n_q;
          dpc.scale = req->scale;
          dpc.q_st_t = req->q_st_t;
          dpc.q_st_h = req->q_st_h;
          dpc.kv_st_k = req->kv_st_k;
          dpc.kv_st_g = req->kv_st_g;
          dpc.mask_st_t = req->mask_st_t;
          dpc.out_st_h = req->out_st_h;
          dpc.out_st_t = req->out_st_t;
          dpc.mask_pass = eff_mask_pass | pack_bit;
          if (!submit_shader(SH_FLASH_ATTN_GQA128_COOPMAT, &dpc, sizeof(dpc),
                             div_ceil(req->n_q, br_eff), gy, 1U, st > 0U, st + 1U == n_streams)) {
            return false;
          }
        }
      }
      if (!g_tls_capturing && req->n_q >= 256U) {
        auto& s = state();
        if (s.uni_ext != nullptr && s.uni_ext->flush_queue != nullptr) {
          (void)s.uni_ext->flush_queue(s.instance, s.queue);
        }
      }
      return true;
    }
  }

  // Fast Path C: Multi-stream parallel Dense Split-KV FlashDecoding (n_q <= 16).
  if (split_kv_cached != 0 && req->n_q <= 16U) {
    const mf_attn_split_kv_plan_t split_plan = mf_select_attn_split_kv(
        &state().hw_desc, req->n_q, req->n_head_kv, group, req->n_kv, 64U, 16U);
    if (split_plan.num_splits > 1U) {
      const std::size_t one_scratch = static_cast<std::size_t>(req->n_q) *
                                      static_cast<std::size_t>(req->n_head) *
                                      static_cast<std::size_t>(split_plan.num_splits) *
                                      132U * sizeof(float);
      const std::size_t split_stride = (one_scratch + 255ULL) & ~255ULL;
      if (ensure_attn_split_scratch_buf(split_stride * n_streams)) {
        for (std::uint32_t st = 0U; st < n_streams; ++st) {
          PcFlashAttnGqa128 spc{};
          spc.out_addr = g_attn_split_scratch_tls.va + static_cast<std::uint64_t>(st) * split_stride;
          spc.q_addr = req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s;
          spc.k_addr = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
          spc.v_addr = req->v + static_cast<std::uint64_t>(st) * breq->v_stride_s;
          spc.mask_addr = (req->mask != 0U)
                              ? (req->mask + static_cast<std::uint64_t>(st) * breq->mask_stride_s)
                              : 0U;
          spc.ranges_addr = ranges_va[st];
          spc.step_params_addr = step_params_va[st];
          spc.sinks_addr = breq->sinks;
          spc.n_kv = req->n_kv;
          spc.n_head = req->n_head;
          spc.n_head_kv = req->n_head_kv;
          spc.n_q = req->n_q;
          spc.scale = req->scale;
          spc.q_st_t = req->q_st_t;
          spc.q_st_h = req->q_st_h;
          spc.kv_st_k = req->kv_st_k;
          spc.kv_st_g = req->kv_st_g;
          spc.mask_st_t = req->mask_st_t;
          spc.out_st_h = req->out_st_h;
          spc.out_st_t = req->out_st_t;
          spc.mask_pass = eff_mask_pass;
          if (!submit_shader(SH_FLASH_ATTN_GQA128_SPLIT, &spc, sizeof(spc),
                             req->n_head_kv * q_chunks, req->n_q, split_plan.num_splits,
                             st > 0U, false)) {
            return false;
          }
        }
        std::uint64_t comb_had_field = had_addr;
        std::uint32_t comb_had_flags = had_flags;
        std::uint64_t coopmat_sinks_unused = 0U;
        resolve_attn_hadamard(had_addr, had_flags, &comb_had_field, &comb_had_flags,
                              &coopmat_sinks_unused);
        for (std::uint32_t st = 0U; st < n_streams; ++st) {
          PcFlashAttnCombine cpc{};
          cpc.out_addr = req->out + static_cast<std::uint64_t>(st) * breq->out_stride_s;
          cpc.scratch_addr = g_attn_split_scratch_tls.va + static_cast<std::uint64_t>(st) * split_stride;
          cpc.sinks_addr = breq->sinks;
          cpc.had_addr = comb_had_field;
          cpc.n_head = req->n_head;
          cpc.n_q = req->n_q;
          cpc.num_splits = split_plan.num_splits;
          cpc.out_st_h = req->out_st_h;
          cpc.out_st_t = req->out_st_t;
          cpc.flags = eff_mask_pass | comb_had_flags;
          if (!submit_shader(SH_FLASH_ATTN_GQA128_COMBINE, &cpc, sizeof(cpc), req->n_head,
                             req->n_q, 1U, st > 0U, st + 1U == n_streams)) {
            return false;
          }
        }
        return true;
      }
    }
  }

  std::uint64_t single_sinks = breq->sinks;
  std::uint32_t single_mask_pass = eff_mask_pass;
  if (had_addr != 0U) {
    if (breq->sinks != 0U || req->n_q >= 16U ||
        (req->n_q <= 64U && req->n_kv >= gpu_sparse_config().min_ctx_tokens &&
         (gpu_sparse_config().enabled || gpu_sparse_config().paged_suffix_enabled))) {
      return false;
    }
    std::uint64_t fwht_field = 0U;
    std::uint32_t fwht_flags = 0U;
    std::uint64_t coopmat_unused = 0U;
    resolve_attn_hadamard(had_addr, had_flags, &fwht_field, &fwht_flags, &coopmat_unused);
    if (fwht_flags != 16384U && fwht_flags != 32768U) {
      return false;
    }
    single_sinks = fwht_field;
    single_mask_pass = eff_mask_pass | fwht_flags;
  }

  // Fast Path D: Multi-stream parallel single-pass GQA128 (supports fused in-register FWHT64/128!).
  for (std::uint32_t st = 0U; st < n_streams; ++st) {
    PcFlashAttnGqa128 pc{};
    pc.out_addr = req->out + static_cast<std::uint64_t>(st) * breq->out_stride_s;
    pc.q_addr = req->q + static_cast<std::uint64_t>(st) * breq->q_stride_s;
    pc.k_addr = req->k + static_cast<std::uint64_t>(st) * breq->k_stride_s;
    pc.v_addr = req->v + static_cast<std::uint64_t>(st) * breq->v_stride_s;
    pc.mask_addr = (req->mask != 0U)
                       ? (req->mask + static_cast<std::uint64_t>(st) * breq->mask_stride_s)
                       : 0U;
    pc.ranges_addr = ranges_va[st];
    pc.step_params_addr = step_params_va[st];
    pc.sinks_addr = single_sinks;
    pc.n_kv = req->n_kv;
    pc.n_head = req->n_head;
    pc.n_head_kv = req->n_head_kv;
    pc.n_q = req->n_q;
    pc.scale = req->scale;
    pc.q_st_t = req->q_st_t;
    pc.q_st_h = req->q_st_h;
    pc.kv_st_k = req->kv_st_k;
    pc.kv_st_g = req->kv_st_g;
    pc.mask_st_t = req->mask_st_t;
    pc.out_st_h = req->out_st_h;
    pc.out_st_t = req->out_st_t;
    pc.mask_pass = single_mask_pass;
    if (!submit_shader(SH_FLASH_ATTN_GQA128, &pc, sizeof(pc), req->n_head_kv * q_chunks,
                       req->n_q, 1U, st > 0U, st + 1U == n_streams)) {
      return false;
    }
  }
  return true;
}

bool dispatch_attention_batch(const mf_compute_attention_batch_request* breq,
                              std::uint64_t had_addr = 0U,
                              std::uint32_t had_flags = 0U) noexcept {
  const std::uint32_t saved_attn_idx = g_tls_capture_attn_idx;
  const bool ok = dispatch_attention_batch_impl(breq, had_addr, had_flags);
  if (!ok && g_tls_capturing) {
    g_tls_capture_attn_idx = saved_attn_idx;
  }
  return ok;
}

bool dispatch_matmul_fused(const mf_compute_matmul_request* req, mf_compute_matmul_result* res,
                           std::uint64_t version, std::uint64_t bias_va) noexcept {
  if (!req || !res || !req->weight || !req->m || !req->activation_va || !req->output_va ||
      !req->output_cpu) {
    return false;
  }
  const mf_compute_weight* w = req->weight;
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen || w->generation != gen) return false;
  const std::uint32_t k = w->k, n = w->n, m = req->m;
  if (!k || (k % 64U) != 0U || !n || (n % 128U) != 0U || n > 262144U ||
      m > (UINT32_MAX - 1023U) / k || !w->packed_va || !w->scales_va ||
      req->output_row_stride != static_cast<std::size_t>(n) * sizeof(float)) {
    return false;
  }
  std::memset(res, 0, sizeof(*res));
  bind_matmul_scratch_gen(gen);
  auto& tls = g_mm_tls;

  const std::size_t act_bytes = static_cast<std::size_t>(m) * k * sizeof(std::uint16_t);
  const bool same_input = version != 0U && version == tls.saved_version && gen == tls.saved_gen &&
                          req->activation_va == tls.saved_source && m == tls.saved_m &&
                          k == tls.saved_k;
  const bool reuse = tls.saved_cast_valid && tls.a_cap >= act_bytes && same_input;
  if (!same_input || !g_tls_graph_async) {
    tls.saved_out_count = 0U;
    tls.partials_slot = 0U;
    tls.partials_slot_stride = 0U;
  }
  tls.saved_version = 0U;
  tls.saved_cast_valid = false;

  static int wmma16_env_cached = -1;
  if (wmma16_env_cached < 0) {
    const char* w16 = std::getenv("MF_METAFLUX_W4_WMMA16");
    wmma16_env_cached = !w16 ? 2 : (std::strcmp(w16, "0") == 0 ? 0 : (std::strcmp(w16, "m9") == 0 ? 1 : 2));
  }
  const bool allow_small_coop =
      (wmma16_env_cached == 2 && m >= 5U) || (wmma16_env_cached == 1 && m >= 9U) || m >= 32U;
  const bool bi_coop = (state().hw_desc.batch_invariant != 0U) && (wmma16_env_cached != 0);
  const bool use_coop = w->w4 && state().coopmat_fp16 && (allow_small_coop || bi_coop);
  const SelectedCoopPlan coop_plan =
      use_coop ? select_w4_coopmat_plan(m, n, k) : SelectedCoopPlan{};
  const std::uint32_t tile_m = coop_plan.tile_m;
  const std::uint32_t tile_n = coop_plan.tile_n;
  const bool use_m1_wg64_sk2 =
      (!use_coop && w->w4 && m == 1U && state().hw_desc.batch_invariant == 0U &&
       (((n % 256U) == 0U && n >= 2048U && n <= 4096U && (k / 32U) >= 2U) ||
        (n >= 512U && n < 2048U && (k / 32U) >= 4U)));
  // On M=2..4 W4 GEMV where N is an exact multiple of 512 (e.g. O_proj/down_proj N=3584 -> 7 exact
  // WGs, FFN N=18944 -> 37 exact WGs), 128-thread uvec4 WGs (512 cols/WG, 4 waves/WG) eliminate
  // half-empty 256-thread tail WGs and cut N<=4096 split-K partials from 8 -> 6 (42 WGs / 168 waves).
  const bool use_rows_wg128 =
      (!use_coop && w->w4 && m >= 2U && m <= 4U && state().hw_desc.batch_invariant == 0U &&
       (n % 512U) == 0U && n >= 1024U);
  std::uint32_t split_k =
      use_m1_wg64_sk2
          ? ((n < 2048U) ? ((k >= 2048U) ? 4U : 3U) : 2U)
          : (use_coop ? coop_plan.split_k : choose_split_k_gemv(n, k));
  if (use_rows_wg128 && n <= 4096U && split_k == 8U && (k / 32U) >= 6U) {
    split_k = 6U;
  }
  // On standalone W4 CoopMat where output tiles already fill >= 2x 12 CUs (e.g. Q_proj N=3584,
  // 28 WGs at BN=128) and K <= 4096, split-K > 1 adds a full SH_SPLIT_K_REDUCE_F4 barrier (~39 us)
  // and blocks bias fusion for zero speedup. Keep split-K on small-N K/V_proj (8 WGs) & res_rmsnorm.
  if (use_coop && split_k > 1U && k <= 4096U && m <= 32U && (n / tile_n) >= 24U) {
    split_k = 1U;
  }
  const bool fused_cast = (!use_coop && !reuse && (m == 1U || (w->w4 && m <= 4U)));

  const std::size_t out_bytes = static_cast<std::size_t>(m) * n * sizeof(float);
  const std::size_t partials_bytes =
      ((static_cast<std::size_t>(split_k) * n * m * sizeof(float)) + 255ULL) & ~255ULL;
  const std::size_t partials_alloc =
      (split_k > 1U && partials_bytes <= (8ULL * 1024ULL * 1024ULL)) ? (partials_bytes * 3ULL)
                                                                     : partials_bytes;
  if (!fused_cast && !ensure_scratch(&tls.a_cpu, &tls.a_va, &tls.a_cap, act_bytes)) return false;
  if (split_k > 1U &&
      !ensure_scratch(&tls.partials_cpu, &tls.partials_va, &tls.partials_cap, partials_alloc)) {
    return false;
  }

  const std::size_t slot_stride =
      (tls.partials_slot_stride >= partials_bytes) ? tls.partials_slot_stride : partials_bytes;
  bool sibling_disjoint = g_tls_graph_async && same_input && (reuse || fused_cast) &&
                          tls.saved_out_count > 0U &&
                          (split_k == 1U ||
                           (tls.partials_slot_stride >= partials_bytes &&
                            slot_stride * 3ULL <= tls.partials_cap));
  if (sibling_disjoint) {
    for (std::uint32_t si = 0U; si < tls.saved_out_count; ++si) {
      if (!(req->output_va + out_bytes <= tls.saved_out_va[si] ||
            tls.saved_out_va[si] + tls.saved_out_bytes[si] <= req->output_va)) {
        sibling_disjoint = false;
        break;
      }
    }
  }
  if (sibling_disjoint && split_k > 1U) {
    tls.partials_slot = (tls.partials_slot + 1U) % 3U;
  } else {
    tls.partials_slot = 0U;
    tls.partials_slot_stride = (split_k > 1U) ? partials_bytes : 0U;
  }
  const std::uint64_t active_partials_va =
      tls.partials_va + static_cast<std::uint64_t>(tls.partials_slot) *
                            (sibling_disjoint ? tls.partials_slot_stride : partials_bytes);
  const double started = now_seconds();

  if (!reuse && !fused_cast) {
    PcCastF32ToF16 cpc{tls.a_va, req->activation_va, m * k, 0U};
    const std::uint32_t gx = div_ceil(div_ceil(m * k, 4U), 256U);
    if (!submit_shader(SH_CAST_F32_TO_F16, &cpc, sizeof(cpc), gx, 1U, 1U, false, false)) {
      return false;
    }
  }

  const bool is_tail = (split_k == 1U);
  if (use_coop) {
    PcGemmW4CoopMat pc{};
    pc.c_addr = (split_k > 1U) ? active_partials_va : req->output_va;
    pc.a_addr = tls.a_va;
    pc.b_addr = w->packed_va;
    pc.scales_addr = w->scales_va;
    pc.bias_addr = (split_k == 1U) ? bias_va : 0U;
    pc.M = m;
    pc.N = n;
    pc.K = k;
    pc.split_k = split_k;
    if (!submit_shader(coop_plan.shader, &pc, sizeof(pc), n / tile_n, div_ceil(m, tile_m), split_k,
                       sibling_disjoint, is_tail)) {
      return false;
    }
  } else {
    PcGemvW4Rows pc{};
    pc.out_addr = (split_k > 1U) ? active_partials_va : req->output_va;
    pc.a_addr = fused_cast ? req->activation_va : tls.a_va;
    pc.b_addr = w->packed_va;
    pc.scales_addr = w->scales_va;
    pc.bias_addr = (split_k == 1U) ? bias_va : 0U;
    pc.M = m;
    pc.N = n;
    pc.K = k;
    pc.split_k = split_k;
    pc.is_w4 = (w->w4 ? 1U : 0U) | (fused_cast ? 2U : 0U);
    std::uint32_t rows_cap = 8U;
    const ShaderId gemv_sh =
        use_m1_wg64_sk2
            ? (rows_cap = 1U,
               fused_cast ? SH_GEMV_W4A16_M1_WG64_W4_F32 : SH_GEMV_W4A16_M1_WG64_W4_F16)
            : select_w4_gemv_shader(m, w->w4, fused_cast, &rows_cap, use_rows_wg128);
    const std::uint32_t gx_gemv =
        use_m1_wg64_sk2 ? div_ceil(n >> 2U, 64U)
                        : div_ceil(n >> 2U, use_rows_wg128 ? 128U : 256U);
    if (!submit_shader(gemv_sh, &pc, sizeof(pc), gx_gemv, split_k,
                       div_ceil(m, rows_cap), sibling_disjoint, is_tail)) {
      return false;
    }
  }

  if (split_k > 1U) {
    PcSplitKReduceF4 rpc{};
    rpc.out_addr = req->output_va;
    rpc.partials_addr = active_partials_va;
    rpc.bias_addr = bias_va;
    rpc.M = m;
    rpc.N = n;
    rpc.split_k = split_k;
    if (!submit_shader(SH_SPLIT_K_REDUCE_F4, &rpc, sizeof(rpc), div_ceil(n >> 2U, 256U), m, 1U,
                       false, true)) {
      return false;
    }
  }

  if (version != 0U) {
    tls.saved_version = version;
    tls.saved_gen = gen;
    tls.saved_source = req->activation_va;
    tls.saved_m = m;
    tls.saved_k = k;
    tls.saved_cast_valid = !fused_cast;
    if (g_tls_graph_async && tls.saved_out_count < 4U) {
      tls.saved_out_va[tls.saved_out_count] = req->output_va;
      tls.saved_out_bytes[tls.saved_out_count] = out_bytes;
      ++tls.saved_out_count;
    }
  }
  res->batched = use_coop;
  res->gpu_seconds = now_seconds() - started;
  return true;
}

bool dispatch_matmul_qkv(const mf_compute_matmul_qkv_request* req,
                         mf_compute_matmul_result* res) noexcept {
  const std::uint32_t proj_count = req ? (req->proj_count & 0xFFU) : 0U;
  const std::uint32_t f16_mask = req ? ((req->proj_count >> 8U) & 7U) : 0U;
  if (!req || !res || !req->m || !req->activation_va ||
      (proj_count != 2U && proj_count != 3U) || !state().coopmat_fp16) {
    return false;
  }
  const std::uint32_t m = req->m;
  if (m == 0U || m > 2048U) {
    return false;
  }
  static int fused_qkv_gemv_cached = -1;
  if (fused_qkv_gemv_cached < 0) {
    const char* env = std::getenv("MF_METAFLUX_FUSED_QKV_GEMV");
    fused_qkv_gemv_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
  }
  const bool use_qkv_gemv = (m <= 4U && state().hw_desc.batch_invariant == 0U);
  if (use_qkv_gemv && fused_qkv_gemv_cached == 0) {
    return false;
  }
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return false;
  std::uint32_t k = 0U;
  std::uint32_t total_tiles = 0U;
  for (std::uint32_t p = 0U; p < proj_count; ++p) {
    const mf_compute_weight* w = req->weights[p];
    if (!w || w->generation != gen || !w->w4 || !w->packed_va || !w->scales_va ||
        !req->output_va[p] || !w->n || (w->n % 128U) != 0U || w->n > 262144U) {
      return false;
    }
    if (p == 0U) {
      k = w->k;
      if (!k || (k % 64U) != 0U || m > (UINT32_MAX - 1023U) / k) return false;
    } else if (w->k != k) {
      return false;
    }
    total_tiles += (w->n >> 7U);
  }
  if (total_tiles == 0U) return false;

  std::memset(res, 0, sizeof(*res));
  bind_matmul_scratch_gen(gen);
  auto& tls = g_mm_tls;

  const std::size_t act_bytes = static_cast<std::size_t>(m) * k * sizeof(std::uint16_t);
  const bool same_input = req->input_version != 0U && req->input_version == tls.saved_version &&
                          gen == tls.saved_gen && req->activation_va == tls.saved_source &&
                          m == tls.saved_m && k == tls.saved_k;
  const bool reuse = tls.saved_cast_valid && tls.a_cap >= act_bytes && same_input;
  const double started = now_seconds();

  if (use_qkv_gemv) {
    const bool fused_f32 = !reuse;
    PcGemmW4CoopMatQkv pc{};
    pc.a_addr = fused_f32 ? req->activation_va : tls.a_va;
    pc.c0_addr = req->output_va[0];
    pc.b0_addr = req->weights[0]->packed_va;
    pc.s0_addr = req->weights[0]->scales_va;
    pc.bias0_addr = req->bias_va[0];
    pc.c1_addr = req->output_va[1];
    pc.b1_addr = req->weights[1]->packed_va;
    pc.s1_addr = req->weights[1]->scales_va;
    pc.bias1_addr = req->bias_va[1];
    if (proj_count == 3U) {
      pc.c2_addr = req->output_va[2];
      pc.b2_addr = req->weights[2]->packed_va;
      pc.s2_addr = req->weights[2]->scales_va;
      pc.bias2_addr = req->bias_va[2];
      pc.N2 = req->weights[2]->n;
    }
    pc.M = m;
    pc.K = k;
    pc.N0 = req->weights[0]->n;
    pc.N1 = req->weights[1]->n;
    pc.pad = f16_mask;
    const ShaderId sh =
        (m == 1U) ? (fused_f32 ? SH_GEMV_W4A16_QKV_M1_F32 : SH_GEMV_W4A16_QKV_M1_F16)
                  : ((m <= 2U)
                         ? (fused_f32 ? SH_GEMV_W4A16_QKV_R2_F32 : SH_GEMV_W4A16_QKV_R2_F16)
                         : (fused_f32 ? SH_GEMV_W4A16_QKV_R4_F32 : SH_GEMV_W4A16_QKV_R4_F16));
    const std::uint32_t total_wgs = total_tiles; // 128 cols/WG (uvec2 x 64 threads = exact 36 WGs)
    if (!submit_shader(sh, &pc, sizeof(pc), total_wgs, 1U, 1U, false, true)) {
      return false;
    }
    if (!reuse) {
      tls.saved_version = 0U;
      tls.saved_cast_valid = false;
    }
    tls.saved_out_count = 0U;
    tls.partials_slot = 0U;
    tls.partials_slot_stride = 0U;
    res->batched = false;
    res->gpu_seconds = now_seconds() - started;
    return true;
  }

  if (!reuse && !ensure_scratch(&tls.a_cpu, &tls.a_va, &tls.a_cap, act_bytes)) {
    return false;
  }
  if (!reuse) {
    PcCastF32ToF16 cpc{tls.a_va, req->activation_va, m * k, 0U};
    if (!submit_shader(SH_CAST_F32_TO_F16, &cpc, sizeof(cpc), div_ceil(div_ceil(m * k, 4U), 256U),
                       1U, 1U, false, false)) {
      return false;
    }
  }

  const bool use16 = (m <= 16U) || (state().hw_desc.batch_invariant != 0U);
  const bool use32 = (!use16 && m <= 32U);
  const bool use128 =
      (!use16 && !use32 && m >= 192U && div_ceil(m, 128U) * total_tiles >= state().cu_count * 3U);
  const ShaderId sh =
      use16 ? SH_GEMM_W4A16_COOPMAT16_QKV
            : (use32 ? SH_GEMM_W4A16_COOPMAT32_QKV
                     : (use128 ? SH_GEMM_W4A16_COOPMAT128_QKV : SH_GEMM_W4A16_COOPMAT64_QKV));
  const std::uint32_t tile_m = use16 ? 16U : (use32 ? 32U : (use128 ? 128U : 64U));

  PcGemmW4CoopMatQkv pc{};
  pc.a_addr = tls.a_va;
  pc.c0_addr = req->output_va[0];
  pc.b0_addr = req->weights[0]->packed_va;
  pc.s0_addr = req->weights[0]->scales_va;
  pc.bias0_addr = req->bias_va[0];
  pc.c1_addr = req->output_va[1];
  pc.b1_addr = req->weights[1]->packed_va;
  pc.s1_addr = req->weights[1]->scales_va;
  pc.bias1_addr = req->bias_va[1];
  if (proj_count == 3U) {
    pc.c2_addr = req->output_va[2];
    pc.b2_addr = req->weights[2]->packed_va;
    pc.s2_addr = req->weights[2]->scales_va;
    pc.bias2_addr = req->bias_va[2];
    pc.N2 = req->weights[2]->n;
  }
  pc.M = m;
  pc.K = k;
  pc.N0 = req->weights[0]->n;
  pc.N1 = req->weights[1]->n;
  pc.pad = f16_mask;
  if (!submit_shader(sh, &pc, sizeof(pc), total_tiles, div_ceil(m, tile_m), 1U, false, true)) {
    return false;
  }

  if (req->input_version != 0U) {
    tls.saved_version = req->input_version;
    tls.saved_gen = gen;
    tls.saved_source = req->activation_va;
    tls.saved_m = m;
    tls.saved_k = k;
    tls.saved_cast_valid = true;
    tls.saved_out_count = 0U;
    for (std::uint32_t p = 0U; p < proj_count; ++p) {
      tls.saved_out_va[p] = req->output_va[p];
      const std::size_t elem_b = ((f16_mask >> p) & 1U) ? sizeof(std::uint16_t) : sizeof(float);
      tls.saved_out_bytes[p] = static_cast<std::size_t>(m) * req->weights[p]->n * elem_b;
      ++tls.saved_out_count;
    }
  }
  res->batched = true;
  res->gpu_seconds = now_seconds() - started;
  return true;
}

bool dispatch_ffn_affine_swiglu(const mf_compute_ffn_affine_swiglu_request* req,
                                mf_compute_matmul_result* res) noexcept {
  if (!req || !res || !req->gate_weight || !req->up_weight || !req->m || !req->output_f16 ||
      !req->activation_va || !req->output_va || !g_tls_graph_async || !state().coopmat_fp16) {
    return false;
  }
  if (req->quant_flags != MF_GEMM_QUANT_U4_AFFINE_GROUP32 || req->quant_group_size != 32U) {
    return false;
  }
  const mf_compute_affine_weight* wg = req->gate_weight;
  const mf_compute_affine_weight* wu = req->up_weight;
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen || wg->generation != gen || wu->generation != gen || wg->k != wu->k || wg->n != wu->n) {
    return false;
  }
  const std::uint32_t m = req->m, n = wg->n, k = wg->k;
  if (m < 8U || m > 2048U || !k || (k % 256U) != 0U || !n || (n % 128U) != 0U || n > 262144U ||
      m > (UINT32_MAX - 1023U) / k || !wg->packed_va || !wg->scales_va || !wu->packed_va ||
      !wu->scales_va) {
    return false;
  }
  std::memset(res, 0, sizeof(*res));
  bind_matmul_scratch_gen(gen);
  auto& tls = g_mm_tls;

  const std::size_t act_bytes = static_cast<std::size_t>(m) * k * sizeof(std::uint16_t);
  const std::size_t out_f16_bytes = static_cast<std::size_t>(m) * n * sizeof(std::uint16_t);
  const bool same_input = req->input_version != 0U && req->input_version == tls.saved_version &&
                          gen == tls.saved_gen && req->activation_va == tls.saved_source &&
                          m == tls.saved_m && k == tls.saved_k;
  const bool reuse = tls.saved_cast_valid && tls.a_cap >= act_bytes && same_input;
  const double started = now_seconds();

  if ((!reuse && !ensure_scratch(&tls.a_cpu, &tls.a_va, &tls.a_cap, act_bytes)) ||
      !ensure_scratch(&tls.a_alt_cpu, &tls.a_alt_va, &tls.a_alt_cap, out_f16_bytes)) {
    return false;
  }
  if (!reuse) {
    PcCastF32ToF16 cpc{tls.a_va, req->activation_va, m * k, 0U};
    if (!submit_shader(SH_CAST_F32_TO_F16, &cpc, sizeof(cpc), div_ceil(div_ceil(m * k, 4U), 256U),
                       1U, 1U, false, false)) {
      return false;
    }
  }

  const auto& s = state();
  ShaderId sh = SH_FFN_AFFINE_U4_COOPMAT64_SWIGLU;
  std::uint32_t tile_m = 64U;
  std::uint32_t tile_n = 128U;
  if (s.hw_desc.batch_invariant != 0U) {
    sh = SH_FFN_AFFINE_U4_COOPMAT16_SWIGLU;
    tile_m = 16U;
  } else if (m <= 16U) {
    if ((n % 64U) == 0U) {
      sh = SH_FFN_AFFINE_U4_COOPMAT16_64_SWIGLU;
      tile_n = 64U;
    } else {
      sh = SH_FFN_AFFINE_U4_COOPMAT16_SWIGLU;
    }
    tile_m = 16U;
  } else if (m <= 32U) {
    sh = SH_FFN_AFFINE_U4_COOPMAT32_SWIGLU;
    tile_m = 32U;
  } else if (m >= 192U && (k % 64U) == 0U && div_ceil(m, 128U) * (n / 128U) >= s.cu_count * 3U) {
    sh = SH_FFN_AFFINE_U4_COOPMAT128_SWIGLU;
    tile_m = 128U;
  }

  PcFfnAffineU4CoopMat fpc{};
  fpc.c_f16_addr = tls.a_alt_va;
  fpc.a_addr = tls.a_va;
  fpc.bg_addr = wg->packed_va;
  fpc.sg_addr = wg->scales_va;
  fpc.og_addr = wg->offsets_va;
  fpc.bu_addr = wu->packed_va;
  fpc.su_addr = wu->scales_va;
  fpc.ou_addr = wu->offsets_va;
  fpc.M = m;
  fpc.N = n;
  fpc.K = k;
  if (!submit_shader(sh, &fpc, sizeof(fpc), n / tile_n, div_ceil(m, tile_m), 1U, false, true)) {
    return false;
  }
  std::swap(tls.a_cpu, tls.a_alt_cpu);
  std::swap(tls.a_va, tls.a_alt_va);
  std::swap(tls.a_cap, tls.a_alt_cap);
  tls.saved_version = req->output_version;
  tls.saved_gen = gen;
  tls.saved_source = req->output_va;
  tls.saved_m = m;
  tls.saved_k = n;
  tls.saved_cast_valid = (req->output_version != 0U);
  tls.saved_out_count = 0U;
  tls.partials_slot = 0U;
  tls.partials_slot_stride = 0U;
  res->batched = true;
  res->gpu_seconds = now_seconds() - started;
  return true;
}

bool dispatch_ffn_swiglu(const mf_compute_ffn_swiglu_request* req,
                         mf_compute_matmul_result* res) noexcept {
  if (!req || !res || !req->gate_weight || !req->up_weight || !req->m || !req->activation_va ||
      !req->output_va || !g_tls_graph_async) {
    return false;
  }
  const mf_compute_weight* wg = req->gate_weight;
  const mf_compute_weight* wu = req->up_weight;
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen || wg->generation != gen || wu->generation != gen || !wg->w4 || !wu->w4 ||
      wg->k != wu->k || wg->n != wu->n) {
    return false;
  }
  const std::uint32_t m = req->m, n = wg->n, k = wg->k;
  if (!k || (k % 64U) != 0U || !n || (n % 128U) != 0U || n > 262144U ||
      m > (UINT32_MAX - 1023U) / k || !wg->packed_va || !wg->scales_va || !wu->packed_va ||
      !wu->scales_va) {
    return false;
  }
  std::memset(res, 0, sizeof(*res));
  bind_matmul_scratch_gen(gen);
  auto& tls = g_mm_tls;

  const bool out_f16 = (req->output_f16 != 0U);
  const std::size_t act_bytes = static_cast<std::size_t>(m) * k * sizeof(std::uint16_t);
  const std::size_t out_f16_bytes = static_cast<std::size_t>(m) * n * sizeof(std::uint16_t);
  const bool same_input = req->input_version != 0U && req->input_version == tls.saved_version &&
                          gen == tls.saved_gen && req->activation_va == tls.saved_source &&
                          m == tls.saved_m && k == tls.saved_k;
  const bool reuse = tls.saved_cast_valid && tls.a_cap >= act_bytes && same_input;
  const double started = now_seconds();

  const bool bi_ffn = (state().hw_desc.batch_invariant != 0U) && out_f16 && state().coopmat_fp16 && m <= 2048U;
  const bool use_ffn_coop = (out_f16 && state().coopmat_fp16 && m >= 5U && m <= 2048U) || bi_ffn;
  if (use_ffn_coop) {
    const SelectedCoopPlan ffn_plan = select_ffn_swiglu_plan(m, n, k);
    if ((!reuse && !ensure_scratch(&tls.a_cpu, &tls.a_va, &tls.a_cap, act_bytes)) ||
        !ensure_scratch(&tls.a_alt_cpu, &tls.a_alt_va, &tls.a_alt_cap, out_f16_bytes)) {
      return false;
    }
    if (!reuse) {
      PcCastF32ToF16 cpc{tls.a_va, req->activation_va, m * k, 0U};
      if (!submit_shader(SH_CAST_F32_TO_F16, &cpc, sizeof(cpc), div_ceil(div_ceil(m * k, 4U), 256U),
                         1U, 1U, false, false)) {
        return false;
      }
    }
    PcFfnW4CoopMat fpc{};
    fpc.c_f16_addr = tls.a_alt_va;
    fpc.a_addr = tls.a_va;
    fpc.bg_addr = wg->packed_va;
    fpc.sg_addr = wg->scales_va;
    fpc.bu_addr = wu->packed_va;
    fpc.su_addr = wu->scales_va;
    fpc.M = m;
    fpc.N = n;
    fpc.K = k;
    if (!submit_shader(ffn_plan.shader, &fpc, sizeof(fpc), n / ffn_plan.tile_n,
                       div_ceil(m, ffn_plan.tile_m), 1U, false, true)) {
      return false;
    }
    std::swap(tls.a_cpu, tls.a_alt_cpu);
    std::swap(tls.a_va, tls.a_alt_va);
    std::swap(tls.a_cap, tls.a_alt_cap);
    tls.saved_version = req->output_version;
    tls.saved_gen = gen;
    tls.saved_source = req->output_va;
    tls.saved_m = m;
    tls.saved_k = n;
    tls.saved_cast_valid = (req->output_version != 0U);
    tls.saved_out_count = 0U;
    tls.partials_slot = 0U;
    tls.partials_slot_stride = 0U;
    res->batched = true;
    res->gpu_seconds = now_seconds() - started;
    return true;
  }

  if (m > 8U) {
    return false;
  }
  static int fused_ffn_gemv_cached = -1;
  if (fused_ffn_gemv_cached < 0) {
    const char* env = std::getenv("MF_METAFLUX_FUSED_FFN_GEMV");
    fused_ffn_gemv_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
  }
  // Fused uvec4 FFN SwiGLU GEMV hits VGPR=64 (Subg=16) at M=1 (20.87 tok/s at 60.5K!), whereas
  // M=2..4 spills past the 64-VGPR cliff (Subg=12/9) and loses to 8-wave rows2/rows4 + reduce.
  if (m == 1U && fused_ffn_gemv_cached != 0 && state().hw_desc.batch_invariant == 0U) {
    const bool fused_f32 = !reuse;
    if (out_f16 && !ensure_scratch(&tls.a_alt_cpu, &tls.a_alt_va, &tls.a_alt_cap, out_f16_bytes)) {
      return false;
    }
    PcFfnW4CoopMat fpc{};
    fpc.c_f16_addr = out_f16 ? tls.a_alt_va : req->output_va;
    fpc.a_addr = fused_f32 ? req->activation_va : tls.a_va;
    fpc.bg_addr = wg->packed_va;
    fpc.sg_addr = wg->scales_va;
    fpc.bu_addr = wu->packed_va;
    fpc.su_addr = wu->scales_va;
    fpc.M = m;
    fpc.N = n;
    fpc.K = k;
    fpc.pad = out_f16 ? 1U : 0U;
    const ShaderId sh = fused_f32 ? SH_FFN_W4A16_GEMV_M1_F32 : SH_FFN_W4A16_GEMV_M1_F16;
    const std::uint32_t gx = div_ceil(n >> 2U, 64U);
    if (!submit_shader(sh, &fpc, sizeof(fpc), gx, 1U, 1U, false, true)) {
      return false;
    }
    if (out_f16) {
      std::swap(tls.a_cpu, tls.a_alt_cpu);
      std::swap(tls.a_va, tls.a_alt_va);
      std::swap(tls.a_cap, tls.a_alt_cap);
      tls.saved_version = req->output_version;
      tls.saved_gen = gen;
      tls.saved_source = req->output_va;
      tls.saved_m = m;
      tls.saved_k = n;
      tls.saved_cast_valid = (req->output_version != 0U);
    } else {
      tls.saved_version = 0U;
      tls.saved_cast_valid = false;
    }
    tls.saved_out_count = 0U;
    tls.partials_slot = 0U;
    tls.partials_slot_stride = 0U;
    res->batched = false;
    res->gpu_seconds = now_seconds() - started;
    return true;
  }
  const std::uint32_t split_k = choose_split_k_gemv(n, k);
  const bool fused_cast = (!reuse && m <= 4U);
  const std::size_t partials_bytes =
      ((static_cast<std::size_t>(split_k) * m * n * sizeof(float)) + 255ULL) & ~255ULL;
  if ((!reuse && !fused_cast && !ensure_scratch(&tls.a_cpu, &tls.a_va, &tls.a_cap, act_bytes)) ||
      !ensure_scratch(&tls.partials_cpu, &tls.partials_va, &tls.partials_cap,
                      partials_bytes * 2ULL) ||
      (out_f16 && !ensure_scratch(&tls.a_alt_cpu, &tls.a_alt_va, &tls.a_alt_cap, out_f16_bytes))) {
    return false;
  }
  if (!reuse && !fused_cast) {
    PcCastF32ToF16 cpc{tls.a_va, req->activation_va, m * k, 0U};
    if (!submit_shader(SH_CAST_F32_TO_F16, &cpc, sizeof(cpc), div_ceil(div_ceil(m * k, 4U), 256U),
                       1U, 1U, false, false)) {
      return false;
    }
  }
  const std::uint64_t p_gate = tls.partials_va;
  const std::uint64_t p_up = tls.partials_va + partials_bytes;
  const std::uint64_t act_va = fused_cast ? req->activation_va : tls.a_va;
  const std::uint32_t gemv_flags = 1U | (fused_cast ? 2U : 0U);
  PcGemvW4Rows gpc{p_gate, act_va, wg->packed_va, wg->scales_va, 0U, m, n, k, split_k, gemv_flags};
  PcGemvW4Rows upc{p_up, act_va, wu->packed_va, wu->scales_va, 0U, m, n, k, split_k, gemv_flags};
  const bool use_ffn_wg128 =
      (m >= 2U && m <= 4U && state().hw_desc.batch_invariant == 0U &&
       (n % 512U) == 0U && n >= 1024U);
  const std::uint32_t gx_gemv = div_ceil(n >> 2U, use_ffn_wg128 ? 128U : 256U);
  const std::uint32_t gx_red = div_ceil(n >> 2U, 256U);
  std::uint32_t rows_cap = 8U;
  const ShaderId gemv_sh = select_w4_gemv_shader(m, true, fused_cast, &rows_cap, use_ffn_wg128);
  const std::uint32_t gz = div_ceil(m, rows_cap);
  if (!submit_shader(gemv_sh, &gpc, sizeof(gpc), gx_gemv, split_k, gz, false, false) ||
      !submit_shader(gemv_sh, &upc, sizeof(upc), gx_gemv, split_k, gz, true, false)) {
    return false;
  }
  PcSplitKReduceSwiglu rpc{
      out_f16 ? tls.a_alt_va : req->output_va, p_gate, p_up, m, n, split_k, out_f16 ? 1U : 0U};
  if (!submit_shader(SH_SPLIT_K_REDUCE_SWIGLU, &rpc, sizeof(rpc), gx_red, m, 1U, false, true)) {
    return false;
  }
  if (out_f16) {
    std::swap(tls.a_cpu, tls.a_alt_cpu);
    std::swap(tls.a_va, tls.a_alt_va);
    std::swap(tls.a_cap, tls.a_alt_cap);
    tls.saved_version = req->output_version;
    tls.saved_gen = gen;
    tls.saved_source = req->output_va;
    tls.saved_m = m;
    tls.saved_k = n;
    tls.saved_cast_valid = (req->output_version != 0U);
  } else {
    tls.saved_version = 0U;
    tls.saved_cast_valid = false;
  }
  tls.saved_out_count = 0U;
  tls.partials_slot = 0U;
  tls.partials_slot_stride = 0U;
  res->batched = false;
  res->gpu_seconds = now_seconds() - started;
  return true;
}

bool dispatch_matmul_residual_norm(const mf_compute_matmul_residual_norm_request* req,
                                   mf_compute_matmul_result* res) noexcept {
  if (!req || !res || !req->request.weight || !req->request.m || !req->request.activation_va ||
      !req->residual_in || !req->residual_out || !std::isfinite(req->eps) || req->eps < 0.0f ||
      !g_tls_graph_async) {
    return false;
  }
  const mf_compute_weight* w = req->request.weight;
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen || w->generation != gen || !w->w4) return false;
  const std::uint32_t k = w->k, n = w->n, m = req->request.m;
  const bool out_f16 = (req->output_f16 != 0U);
  if (!k || (k % 64U) != 0U || !n || (n % 128U) != 0U || n > 4096U || (n & 3U) != 0U ||
      m > 2048U || m > (UINT32_MAX - 1023U) / k || !w->packed_va || !w->scales_va ||
      (!out_f16 && !req->norm_out)) {
    return false;
  }
  if (((req->residual_in | req->residual_out | req->gamma | (out_f16 ? 0ULL : req->norm_out)) &
       15ULL) != 0ULL) {
    return false;
  }
  std::memset(res, 0, sizeof(*res));
  bind_matmul_scratch_gen(gen);
  auto& tls = g_mm_tls;

  const bool use_coop =
      state().coopmat_fp16 && (m >= 5U || state().hw_desc.batch_invariant != 0U);
  const SelectedCoopPlan coop_plan =
      use_coop ? select_w4_coopmat_plan(m, n, k) : SelectedCoopPlan{};
  const std::uint32_t tile_m = coop_plan.tile_m;
  const std::uint32_t tile_n = coop_plan.tile_n;
  // On M=1 W4 res_rmsnorm GEMV where N is an exact multiple of 256 (e.g. O_proj/down_proj N=3584),
  // 64-thread uvec4 WGs (256 cols/WG -> 14 exact WGs x split_k=2 = 28 WGs / 56 waves) eliminate
  // half-empty 256-thread tail WGs and slash split_k partial traffic 4x (8 -> 2 partials)!
  const bool use_m1_wg64_sk2 =
      (!use_coop && m == 1U && state().hw_desc.batch_invariant == 0U &&
       (((n % 256U) == 0U && n >= 2048U && n <= 4096U && (k / 32U) >= 2U) ||
        (n >= 512U && n < 2048U && (k / 32U) >= 4U)));
  const bool use_rows_wg128 =
      (!use_coop && m >= 2U && m <= 4U && state().hw_desc.batch_invariant == 0U &&
       (n % 512U) == 0U && n >= 1024U);
  std::uint32_t split_k =
      use_m1_wg64_sk2
          ? ((n < 2048U) ? ((k >= 2048U) ? 4U : 3U) : 2U)
          : (use_coop ? coop_plan.split_k : choose_split_k_gemv(n, k));
  if (use_rows_wg128 && n <= 4096U && split_k == 8U && (k / 32U) >= 6U) {
    split_k = 6U;
  }
  // On W4 CoopMat res_rmsnorm where output tiles already fill >= 2x 12 CUs (e.g. O_proj N=3584,
  // 28 WGs at BN=128) and K <= 4096, collapse split_k to 1 and fuse "+ residual_in" directly
  // into the GEMM epilogue -> standalone RMSNorm (eliminating 2x split_k*M*N*4B partial traffic!).
  if (use_coop && split_k > 1U && k <= 4096U && m <= 32U && (n / tile_n) >= 24U) {
    split_k = 1U;
  }

  // Direct residual epilogue path: whenever W4A16 CoopMat runs with split_k == 1
  // (including M in [33, 128] multi-slot suffix prefills as well as M > 128 prefill
  // and O_proj M <= 32), fuse "+ residual_in" directly into the GEMM epilogue
  // -> write residual_out directly (eliminating 2x M*N*4B intermediate partial traffic),
  // then run standalone RMSNorm(+gamma+F16) over residual_out.
  if (m > 128U && (!use_coop || split_k != 1U)) {
    return false;
  }
  const bool prefill_res_epilogue = (use_coop && split_k == 1U);

  const std::size_t act_bytes = static_cast<std::size_t>(m) * k * sizeof(std::uint16_t);
  const std::size_t out_f16_bytes = static_cast<std::size_t>(m) * n * sizeof(std::uint16_t);
  const std::size_t partials_bytes =
      prefill_res_epilogue
          ? 0U
          : (((static_cast<std::size_t>(split_k) * m * n * sizeof(float)) + 255ULL) & ~255ULL);
  const bool same_input = req->input_version != 0U && req->input_version == tls.saved_version &&
                          gen == tls.saved_gen && req->request.activation_va == tls.saved_source &&
                          m == tls.saved_m && k == tls.saved_k;
  const bool reuse = tls.saved_cast_valid && tls.a_cap >= act_bytes && same_input;
  const bool fused_cast = (!use_coop && m <= 4U && !reuse);
  if ((!reuse && !fused_cast && !ensure_scratch(&tls.a_cpu, &tls.a_va, &tls.a_cap, act_bytes)) ||
      (!prefill_res_epilogue &&
       !ensure_scratch(&tls.partials_cpu, &tls.partials_va, &tls.partials_cap, partials_bytes)) ||
      (out_f16 && !ensure_scratch(&tls.a_alt_cpu, &tls.a_alt_va, &tls.a_alt_cap, out_f16_bytes))) {
    return false;
  }
  const double started = now_seconds();
  if (!reuse && !fused_cast) {
    PcCastF32ToF16 cpc{tls.a_va, req->request.activation_va, m * k, 0U};
    if (!submit_shader(SH_CAST_F32_TO_F16, &cpc, sizeof(cpc), div_ceil(div_ceil(m * k, 4U), 256U),
                       1U, 1U, false, false)) {
      return false;
    }
  }
  if (prefill_res_epilogue) {
    PcGemmW4CoopMat pc{req->residual_out,
                       tls.a_va,
                       w->packed_va,
                       w->scales_va,
                       req->residual_in,
                       m,
                       n,
                       k,
                       1U | 0x80000000U};
    if (!submit_shader(coop_plan.shader, &pc, sizeof(pc), n / tile_n, div_ceil(m, tile_m), 1U,
                       false, false)) {
      return false;
    }
    PcRmsNormF32 npc{};
    npc.y_addr = out_f16 ? tls.a_alt_va : req->norm_out;
    npc.res_out_addr = 0U;
    npc.x_addr = req->residual_out;
    npc.res_in_addr = 0U;
    npc.gamma_addr = req->gamma;
    npc.rows = m;
    npc.hidden = n;
    npc.eps = req->eps;
    npc.flags = out_f16 ? 2U : 0U;
    if (!submit_shader(SH_RMSNORM_F32, &npc, sizeof(npc), m, 1U, 1U, false, true)) {
      return false;
    }
  } else {
    if (use_coop) {
      PcGemmW4CoopMat pc{
          tls.partials_va, tls.a_va, w->packed_va, w->scales_va, 0U, m, n, k, split_k};
      if (!submit_shader(coop_plan.shader, &pc, sizeof(pc), n / tile_n, div_ceil(m, tile_m),
                         split_k, false, false)) {
        return false;
      }
    } else if (use_m1_wg64_sk2) {
      PcGemvW4Rows pc{tls.partials_va,
                      fused_cast ? req->request.activation_va : tls.a_va,
                      w->packed_va,
                      w->scales_va,
                      0U,
                      1U,
                      n,
                      k,
                      split_k,
                      1U | (fused_cast ? 2U : 0U)};
      const ShaderId sh =
          fused_cast ? SH_GEMV_W4A16_M1_WG64_W4_F32 : SH_GEMV_W4A16_M1_WG64_W4_F16;
      if (!submit_shader(sh, &pc, sizeof(pc), div_ceil(n >> 2U, 64U), split_k, 1U, false, false)) {
        return false;
      }
    } else {
      PcGemvW4Rows pc{tls.partials_va,
                      fused_cast ? req->request.activation_va : tls.a_va,
                      w->packed_va,
                      w->scales_va,
                      0U,
                      m,
                      n,
                      k,
                      split_k,
                      1U | (fused_cast ? 2U : 0U)};
      std::uint32_t rows_cap = 8U;
      const ShaderId gemv_sh = select_w4_gemv_shader(m, true, fused_cast, &rows_cap, use_rows_wg128);
      if (!submit_shader(gemv_sh, &pc, sizeof(pc), div_ceil(n >> 2U, use_rows_wg128 ? 128U : 256U),
                         split_k, div_ceil(m, rows_cap), false, false)) {
        return false;
      }
    }
    PcSplitKReduceResRmsNorm rpc{};
    rpc.y_out_addr = out_f16 ? tls.a_alt_va : req->norm_out;
    rpc.res_out_addr = req->residual_out;
    rpc.partials_addr = tls.partials_va;
    rpc.res_in_addr = req->residual_in;
    rpc.gamma_addr = req->gamma;
    rpc.M = m;
    rpc.N = n;
    rpc.split_k = split_k;
    rpc.eps = req->eps;
    rpc.out_f16 = out_f16 ? 1U : 0U;
    if (!submit_shader(SH_SPLIT_K_REDUCE_RES_RMSNORM, &rpc, sizeof(rpc), 1U, m, 1U, false, true)) {
      return false;
    }
  }
  if (out_f16) {
    std::swap(tls.a_cpu, tls.a_alt_cpu);
    std::swap(tls.a_va, tls.a_alt_va);
    std::swap(tls.a_cap, tls.a_alt_cap);
    tls.saved_version = req->output_version;
    tls.saved_gen = gen;
    tls.saved_source = req->norm_out;
    tls.saved_m = m;
    tls.saved_k = n;
    tls.saved_cast_valid = (req->output_version != 0U);
  } else {
    tls.saved_version = 0U;
    tls.saved_cast_valid = false;
  }
  tls.saved_out_count = 0U;
  tls.partials_slot = 0U;
  tls.partials_slot_stride = 0U;
  res->batched = use_coop;
  res->gpu_seconds = now_seconds() - started;
  return true;
}

mf_backend_status_v1 dispatch_affine_gemm(mf_compute_context* ctx,
                                          const mf_gemm_descriptor_t* d) noexcept {
  if (!ctx || !d || !d->m || !d->n || !d->k || !d->a.device_address || !d->b.device_address ||
      !d->d.device_address || !d->quant_scale_address) {
    return MF_BACKEND_INVALID_ARGUMENT;
  }
  const bool is_i8 = d->quant_flags == MF_GEMM_QUANT_I8_AFFINE_GROUP16 && d->quant_group_size == 16;
  const bool is_u4 = d->quant_flags == MF_GEMM_QUANT_U4_AFFINE_GROUP32 && d->quant_group_size == 32;
  const bool is_i6 = d->quant_flags == MF_GEMM_QUANT_I6_AFFINE_GROUP16 &&
                     d->quant_group_size == 16 && d->quant_zero_address == 0U;
  const bool is_i6b = d->quant_flags == MF_GEMM_QUANT_I6_BLOCK256_GROUP16 &&
                      d->quant_group_size == 16 && d->quant_zero_address != 0U;
  const bool a_is_f16 = (d->a.dtype == MF_OPERATOR_DTYPE_F16);
  if (d->schema_version != 1U || d->algorithm_hint != MF_GEMM_ALGO_DEFAULT ||
      !(is_i8 || is_u4 || is_i6 || is_i6b) || d->alpha != 1.0f || d->beta != 0.0f || d->trans_a ||
      d->trans_b || d->epilogue_op_id || d->epilogue_aux_address || d->c.device_address ||
      d->reserved || d->m > 4096U || d->n > 262144U || d->k > 65536U || (d->k % 256U) != 0U ||
      (d->n % 4U) != 0U || (!a_is_f16 && d->a.dtype != MF_OPERATOR_DTYPE_F32) ||
      d->b.dtype != MF_OPERATOR_DTYPE_I8 || d->d.dtype != MF_OPERATOR_DTYPE_F32) {
    return MF_BACKEND_UNSUPPORTED;
  }
  const auto m = static_cast<std::uint32_t>(d->m);
  const auto n = static_cast<std::uint32_t>(d->n);
  const auto k = static_cast<std::uint32_t>(d->k);
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return MF_BACKEND_DEVICE_LOST;
  bind_matmul_scratch_gen(gen);
  auto& tls = g_mm_tls;

  static int affine_coop_cached = -1;
  if (affine_coop_cached < 0) {
    const char* env = std::getenv("MF_METAFLUX_AFFINE_WMMA");
    affine_coop_cached = (!env || std::strcmp(env, "0") != 0) ? 1 : 0;
  }
  const bool bi_affine = (state().hw_desc.batch_invariant != 0U) && affine_coop_cached != 0;
  // I6B (Q6_K, 6.56 bpw): 128-col 1x-qh deferred-ALU CoopMat16 saturates all 12 CUs via split-K on
  // small-N V_proj at M>=8 (-np 8/-np 16) and beats scalar ROWS16 on huge-N lm_head at M>=16.
  // U4 (Q4_K, 4.5 bpw): CoopMat16 + Fused FFN SwiGLU beats scalar gemv_affine_rows at M>=8 (-np 8).
  const std::uint32_t coop_min_m = 8U;
  const bool use_coop = affine_coop_cached != 0 && state().coopmat_fp16 &&
                        (m >= coop_min_m || bi_affine) && (n % 128U) == 0U && (is_u4 || is_i6b);
  if (a_is_f16 && !use_coop) {
    return MF_BACKEND_UNSUPPORTED;
  }

  const SelectedCoopPlan aff_plan =
      use_coop ? select_affine_coopmat_plan(is_u4, a_is_f16, m, n, k) : SelectedCoopPlan{};
  const std::uint32_t gemv_wg = (m == 1U) ? 256U : 64U;
  const std::uint32_t col_groups = use_coop ? (n / 128U) : div_ceil(n >> 2U, gemv_wg);
  const std::uint32_t row_groups = use_coop ? div_ceil(m, aff_plan.tile_m) : div_ceil(m, 8U);
  std::uint32_t split =
      use_coop ? aff_plan.split_k
               : mf_select_gemv_split_k(&state().hw_desc, m, n, k, 32U, gemv_wg * 4U);
  if (use_coop && split > 1U && k <= 4096U && m <= 32U && col_groups >= 24U) {
    split = 1U;
  }

  const std::size_t partials_bytes =
      ((static_cast<std::size_t>(m) * split * n * sizeof(float)) + 255ULL) & ~255ULL;
  if (split > 1U &&
      !ensure_scratch(&tls.partials_cpu, &tls.partials_va, &tls.partials_cap, partials_bytes)) {
    return MF_BACKEND_OUT_OF_MEMORY;
  }
  if (split > 1U) {
    tls.partials_slot = 0U;
    tls.partials_slot_stride = 0U;
  }
  const std::uint64_t dst_va = (split > 1U) ? tls.partials_va : d->d.device_address;
  const bool is_tail = (split == 1U);

  if (use_coop) {
    PcGemmAffineCoopMat pc{};
    pc.out_addr = dst_va;
    pc.a_addr = d->a.device_address;
    pc.q_addr = d->b.device_address;
    pc.scales_addr = d->quant_scale_address;
    pc.offsets_addr = d->quant_zero_address;
    pc.M = m;
    pc.N = n;
    pc.K = k;
    pc.split_k = split;
    if (!submit_shader(aff_plan.shader, &pc, sizeof(pc), col_groups, row_groups, split, false,
                       is_tail)) {
      return MF_BACKEND_INTERNAL_ERROR;
    }
  } else {
    PcGemvAffine pc{};
    pc.out_addr = dst_va;
    pc.a_addr = d->a.device_address;
    pc.q_addr = d->b.device_address;
    pc.scales_addr = d->quant_scale_address;
    pc.offsets_addr = d->quant_zero_address;
    pc.M = m;
    pc.N = n;
    pc.K = k;
    pc.split_k = split;
    pc.mode = is_i8 ? 0U : (is_u4 ? 1U : (is_i6 ? 2U : 3U));
    std::uint32_t rows_cap = 8U;
    const ShaderId aff_sh =
        select_affine_gemv_shader(m, pc.mode, d->quant_zero_address != 0U, &rows_cap);
    if (!submit_shader(aff_sh, &pc, sizeof(pc), col_groups, div_ceil(m, rows_cap), split,
                       false, is_tail)) {
      return MF_BACKEND_INTERNAL_ERROR;
    }
  }
  if (split > 1U) {
    PcSplitKReduceF4 rpc{};
    rpc.out_addr = d->d.device_address;
    rpc.partials_addr = tls.partials_va;
    rpc.bias_addr = 0U;
    rpc.M = m;
    rpc.N = n;
    rpc.split_k = split;
    if (!submit_shader(SH_SPLIT_K_REDUCE_F4, &rpc, sizeof(rpc), div_ceil(n >> 2U, 256U), m, 1U,
                       false, true)) {
      return MF_BACKEND_INTERNAL_ERROR;
    }
  }
  return MF_BACKEND_SUCCESS;
}

bool dispatch_dense_f32_matmul(const mf_compute_dense_f32_matmul_request* r) noexcept {
  if (!r || !r->c || !r->a || !r->b || !r->m || !r->n || !r->k || r->k > 256U ||
      (r->k & 3U) != 0U || r->n > 256U) {
    return false;
  }
  const bool no_barrier = (r->pad & 1U) != 0U;
  const bool out_f16 = (r->pad & 2U) != 0U;
  const bool allow_wmma = (r->pad & 8U) != 0U;
  const HadamardDetectEntry* had =
      ((r->n == 64U && r->k == 64U) || (r->n == 128U && r->k == 128U))
          ? detect_sylvester_hadamard(r->b, r->n)
          : nullptr;
  const bool ab_aligned16 = (((r->a | r->b) & 15ULL) == 0ULL);
  const bool c_aligned_tiled = out_f16 ? ((r->c & 7ULL) == 0ULL) : ((r->c & 15ULL) == 0ULL);
  if (had != nullptr && had->kind == 1U && ab_aligned16 && c_aligned_tiled) {
    std::uint32_t scale_bits = 0U;
    std::memcpy(&scale_bits, &had->scale, sizeof(scale_bits));
    PcGemmF32SmallKv pc{r->c,
                        r->a,
                        static_cast<std::uint64_t>(scale_bits),
                        0ULL,
                        0ULL,
                        r->m,
                        r->n,
                        r->k,
                        0U,
                        0U,
                        out_f16 ? 2U : 0U};
    const ShaderId fsh = (r->n == 64U) ? SH_FWHT64 : SH_FWHT128;
    const std::uint32_t rows_per_wg = (r->n == 64U) ? 8U : 4U;
    return submit_shader(fsh, &pc, sizeof(pc), 1U, div_ceil(r->m, rows_per_wg), 1U, no_barrier, true);
  }
  if (out_f16 && allow_wmma && state().coopmat_fp16 && ab_aligned16 && c_aligned_tiled &&
      r->m >= 64U && ((r->n == 64U && r->k == 64U) || (r->n == 128U && r->k == 128U))) {
    PcGemmF32SmallKv pc{r->c, r->a, r->b, 0ULL, 0ULL, r->m, r->n, r->k, 0U, 0U, 2U};
    const ShaderId wsh = (r->n == 64U) ? SH_GEMM_F16_WMMA_64 : SH_GEMM_F16_WMMA_128;
    return submit_shader(wsh, &pc, sizeof(pc), 1U, div_ceil(r->m, 32U), 1U, no_barrier, true);
  }
  const bool can_tile = ((r->k & 15U) == 0U) && ((r->n & 3U) == 0U) && ab_aligned16 && c_aligned_tiled;
  const bool use_tiled64 = (r->m >= 512U) && can_tile;
  const bool use_tiled32 = !use_tiled64 && (r->m >= 32U) && can_tile;
  const bool vec4_small_m = !use_tiled64 && !use_tiled32 && ab_aligned16 && ((r->k & 3U) == 0U);
  const std::uint32_t shader_flags =
      (use_tiled64 ? 1U : 0U) | (out_f16 ? 2U : 0U) | (vec4_small_m ? 4U : 0U);
  PcGemmF32Small pc{r->c, r->a, r->b, r->m, r->n, r->k, shader_flags};
  if (use_tiled64) {
    return submit_shader(SH_GEMM_F32_SMALL, &pc, sizeof(pc), div_ceil(r->n, 64U),
                         div_ceil(r->m, 64U), 1U, no_barrier, true);
  }
  if (use_tiled32) {
    return submit_shader(SH_GEMM_F32_SMALL_T32, &pc, sizeof(pc), div_ceil(r->n, 32U),
                         div_ceil(r->m, 32U), 1U, no_barrier, true);
  }
  return submit_shader(SH_GEMM_F32_SMALL, &pc, sizeof(pc), div_ceil(r->n, 32U), div_ceil(r->m, 4U),
                       1U, no_barrier, true);
}

bool dispatch_dense_f32_matmul_kv(const mf_compute_dense_f32_matmul_kv_request* r) noexcept {
  if (!r || !r->dst_kv || !r->a || !r->b || !r->indices || !r->dst_stride || !r->m || !r->n ||
      !r->k || !r->columns || !r->dst_rows || r->k > 256U || (r->k & 15U) != 0U ||
      r->n > 256U || (r->n & 31U) != 0U || (r->columns % r->n) != 0U ||
      ((r->a | r->b) & 15ULL) != 0ULL) {
    return false;
  }
  const bool no_barrier = (r->flags & 1U) != 0U;
  const bool dst_q8 = (r->flags & 2U) != 0U;
  const bool dst_q4 = (r->flags & 4U) != 0U;
  if (dst_q8 && dst_q4) {
    return false;
  }
  const bool allow_wmma = (r->flags & 32U) != 0U;
  disable_sparse_fast_fp_for_k_range(
      r->dst_kv, static_cast<std::uint64_t>(r->dst_rows) * r->dst_stride);
  const HadamardDetectEntry* had =
      ((r->n == 64U && r->k == 64U) || (r->n == 128U && r->k == 128U))
          ? detect_sylvester_hadamard(r->b, r->n)
          : nullptr;
  const bool dst_ok_fwht_kv =
      (dst_q8 || dst_q4) || ((r->dst_kv & 7ULL) == 0ULL && (r->dst_stride & 7ULL) == 0ULL);
  if (had != nullptr && had->kind == 1U && dst_ok_fwht_kv) {
    std::uint32_t scale_bits = 0U;
    std::memcpy(&scale_bits, &had->scale, sizeof(scale_bits));
    PcGemmF32SmallKv pc{r->dst_kv,
                        r->a,
                        static_cast<std::uint64_t>(scale_bits),
                        r->indices,
                        r->dst_stride,
                        r->m,
                        r->n,
                        r->k,
                        r->columns,
                        r->dst_rows,
                        r->flags & ~1U};
    const ShaderId fsh = (r->n == 64U) ? SH_FWHT64_KV : SH_FWHT128_KV;
    const std::uint32_t rows_per_wg = (r->n == 64U) ? 8U : 4U;
    return submit_shader(fsh, &pc, sizeof(pc), 1U, div_ceil(r->m, rows_per_wg), 1U, no_barrier, true);
  }
  const bool src_f16 = (r->flags & 64U) != 0U;
  const bool use_wmma = allow_wmma && state().coopmat_fp16 && r->m >= 256U &&
                        ((r->n == 64U && r->k == 64U) || (r->n == 128U && r->k == 128U));
  if (src_f16 && !use_wmma) {
    return false;
  }
  PcGemmF32SmallKv pc{r->dst_kv, r->a, r->b, r->indices, r->dst_stride,
                      r->m, r->n, r->k, r->columns, r->dst_rows, r->flags & ~1U};
  if (use_wmma) {
    const ShaderId wsh = (r->n == 64U) ? SH_GEMM_F16_WMMA_KV_64 : SH_GEMM_F16_WMMA_KV_128;
    return submit_shader(wsh, &pc, sizeof(pc), 1U, div_ceil(r->m, 32U), 1U, no_barrier, true);
  }
  return submit_shader(SH_GEMM_F32_SMALL_KV, &pc, sizeof(pc), r->n >> 5U, div_ceil(r->m, 16U),
                       1U, no_barrier, true);
}

struct alignas(8) PcMulMatIdF16 {
  std::uint64_t dst_addr, as_addr, b_addr, ids_addr;
  std::uint64_t as_nb1, as_nb2, b_nb1, b_nb2, ids_nb1, dst_nb1, dst_nb2;
  std::uint32_t K, N, n_experts, n_used, b_ne1, n_tokens, flags, n_l2_experts;
  std::uint64_t as_l2_addr;
};
static_assert(sizeof(PcMulMatIdF16) == 128U, "PcMulMatIdF16 must be 128 bytes");
static_assert(sizeof(mf_compute_mul_mat_id_l2_request) != sizeof(mf_compute_mul_mat_id_request),
              "mf_compute_mul_mat_id_l2_request size collision on MF_COMPUTE_GEMM");
static_assert(sizeof(mf_compute_mul_mat_id_l2_request) !=
                  sizeof(mf_compute_dense_f32_matmul_request),
              "mf_compute_mul_mat_id_l2_request size collision with dense_f32_matmul");
static_assert(sizeof(mf_compute_mul_mat_id_l2_request) !=
                  sizeof(mf_compute_dense_f32_matmul_kv_request),
              "mf_compute_mul_mat_id_l2_request size collision with dense_f32_matmul_kv");

bool dispatch_mul_mat_id_l2(const mf_compute_mul_mat_id_request* r, std::uint64_t as_l2,
                            std::uint32_t n_l2_experts) noexcept {
  if (!r || !r->dst || (!r->as && !as_l2) || !r->b || !r->ids || !r->k || !r->n ||
      (!r->n_experts && !n_l2_experts) || !r->n_used || !r->b_ne1 || !r->n_tokens ||
      (r->n_used % r->b_ne1) != 0U) {
    return false;
  }
  const std::uint32_t fmt = r->flags & 7U;
  if (fmt > 5U) return false;
  if ((fmt == 2U || fmt == 3U) && (r->k % 32U) != 0U) return false;
  if ((fmt == 4U || fmt == 5U) && (r->k % 256U) != 0U) return false;
  static constexpr ShaderId kFmtShaders[6] = {
      SH_MUL_MAT_ID_F16,  SH_MUL_MAT_ID_F32,  SH_MUL_MAT_ID_Q8_0,
      SH_MUL_MAT_ID_Q4_0, SH_MUL_MAT_ID_Q4_K, SH_MUL_MAT_ID_Q6_K,
  };
  const bool async_kick = (r->flags & 16U) != 0U;
  const bool no_barrier = (r->flags & 32U) != 0U;
  PcMulMatIdF16 pc{r->dst,       r->as,      r->b,         r->ids,     r->as_nb1,
                   r->as_nb2,    r->b_nb1,   r->b_nb2,     r->ids_nb1, r->dst_nb1,
                   r->dst_nb2,   r->k,       r->n,         r->n_experts,
                   r->n_used,    r->b_ne1,   r->n_tokens,  r->flags,   n_l2_experts,
                   as_l2};
  return submit_shader(kFmtShaders[fmt], &pc, sizeof(pc), div_ceil(r->n, 16U), r->n_used,
                       r->n_tokens, no_barrier, true, async_kick);
}

bool dispatch_mul_mat_id(const mf_compute_mul_mat_id_request* r) noexcept {
  return dispatch_mul_mat_id_l2(r, 0ULL, 0U);
}

bool dispatch_argmax(const mf_compute_argmax_request* r) noexcept {
  if (!r || !r->dst || !r->src || !r->cols || !r->rows ||
      r->src_stride < static_cast<std::uint64_t>(r->cols) * 4ULL || (r->src_stride & 3ULL) != 0U) {
    return false;
  }
  PcArgmaxF32 pc{r->dst, r->src, r->src_stride, r->cols, r->rows};
  return submit_shader(SH_ARGMAX_F32, &pc, sizeof(pc), 1U, r->rows, 1U);
}

bool dispatch_fill(const mf_compute_fill_request* r) noexcept {
  if (!r || !r->dst || !r->n) return false;
  PcFillF32 pc{r->dst, r->n, r->value};
  const bool no_barrier = (r->flags & 1U) != 0U;
  return submit_shader(SH_FILL_F32, &pc, sizeof(pc), div_ceil(div_ceil(r->n, 4U), 256U), 1U, 1U,
                       no_barrier, true);
}

bool dispatch_pad(const mf_compute_pad_request* r) noexcept {
  if (!r || !r->dst || !r->src || !r->dst_ne0 || !r->dst_ne1 || !r->src_ne0 || !r->src_ne1 ||
      r->lp0 + r->src_ne0 > r->dst_ne0 || r->lp1 + r->src_ne1 > r->dst_ne1 ||
      r->src_stride < static_cast<std::uint64_t>(r->src_ne0) * 4ULL ||
      r->dst_stride < static_cast<std::uint64_t>(r->dst_ne0) * 4ULL) {
    return false;
  }
  PcPadF322D pc{r->dst,     r->src,     r->src_stride, r->dst_stride, r->dst_ne0,
                r->dst_ne1, r->src_ne0, r->src_ne1,    r->lp0,        r->lp1};
  return submit_shader(SH_PAD_F32_2D, &pc, sizeof(pc), div_ceil(div_ceil(r->dst_ne0, 4U), 256U),
                       r->dst_ne1, 1U);
}

bool dispatch_top_k(const mf_compute_top_k_request* r) noexcept {
  if (!r || !r->src || !r->cols || !r->rows || !r->k || r->k > 256U || r->k > r->cols) {
    return false;
  }
  const bool is_batch = (r->flags & 2U) != 0U;
  if (!is_batch) {
    if (!r->dst_idx || r->n_bias > 64U || (r->n_bias > 0U && (!r->bias_vals || !r->bias_idxs)) ||
        r->src_stride < static_cast<std::uint64_t>(r->cols) * 4ULL ||
        (r->src_stride & 3ULL) != 0ULL ||
        r->dst_idx_stride < static_cast<std::uint64_t>(r->k) * 4ULL ||
        (r->dst_vals != 0U && r->dst_vals_stride < static_cast<std::uint64_t>(r->k) * 4ULL)) {
      return false;
    }
  }
  PcTopKF32 pc{};
  pc.dst_idx_addr = r->dst_idx;
  pc.dst_vals_addr = r->dst_vals;
  pc.src_addr = r->src;
  pc.bias_vals_addr = r->bias_vals;
  pc.bias_idxs_addr = r->bias_idxs;
  pc.src_stride = r->src_stride;
  pc.dst_idx_stride = r->dst_idx_stride;
  pc.dst_vals_stride = r->dst_vals_stride;
  pc.cols = r->cols;
  pc.rows = r->rows;
  pc.k = r->k;
  pc.n_bias = r->n_bias;
  pc.flags = r->flags;
  const bool no_barrier = !is_batch && ((r->flags & 1U) != 0U);
  return submit_shader(SH_TOP_K_F32, &pc, sizeof(pc), 1U, r->rows, 1U, no_barrier, true);
}

bool dispatch_argsort(const mf_compute_argsort_request* r) noexcept {
  if (!r || !r->dst_idx || !r->src || !r->cols || r->cols > 2048U || !r->rows || r->order > 1U ||
      r->src_stride < static_cast<std::uint64_t>(r->cols) * 4ULL ||
      (r->src_stride & 3ULL) != 0ULL ||
      r->dst_stride < static_cast<std::uint64_t>(r->cols) * 4ULL ||
      (r->dst_stride & 3ULL) != 0ULL) {
    return false;
  }
  PcArgsortF32 pc{r->dst_idx, r->src, r->src_stride, r->dst_stride,
                  r->cols,    r->rows, r->order,      r->flags};
  const bool no_barrier = (r->flags & 1U) != 0U;
  return submit_shader(SH_ARGSORT_F32, &pc, sizeof(pc), 1U, r->rows, 1U, no_barrier, true);
}

} // namespace

// ---------------------------------------------------------------------------
// C API exports
// ---------------------------------------------------------------------------

extern "C" {

int mf_vk_direct_init(void) {
  auto& s = state();
  if (s.initialized.load(std::memory_order_acquire)) {
    return s.wedged.load(std::memory_order_acquire) ? -1 : 0;
  }
  std::lock_guard lock(s.init_mu);
  if (s.initialized.load(std::memory_order_relaxed)) {
    return s.wedged.load(std::memory_order_relaxed) ? -1 : 0;
  }
  const mf_backend_api_v1* api = mf_platform_vulkan_uni_get_api_v1();
  if (api == nullptr) {
    return -1;
  }
  const mf_backend_vulkan_uni_ext_v1* ext = mf_backend_find_vulkan_uni_ext_v1(api);
  if (ext == nullptr || ext->get_memory_info == nullptr || ext->submit_raw_bda == nullptr ||
      ext->query_device_caps == nullptr) {
    return -1;
  }
  static const mf_backend_host_api_v1 kHostApi = {
      MF_BACKEND_ABI_VERSION_1, static_cast<std::uint32_t>(sizeof(mf_backend_host_api_v1)),
      nullptr, nullptr, nullptr};
  mf_backend_instance_v1 inst = 0U;
  if (api->create_instance(&kHostApi, &inst) != MF_BACKEND_SUCCESS || inst == 0U) {
    return -1;
  }
  std::uint32_t dev_count = 0U;
  if (api->enumerate_devices(inst, &dev_count, nullptr) != MF_BACKEND_SUCCESS || dev_count == 0U) {
    api->destroy_instance(inst);
    return -1;
  }
  mf_backend_vulkan_uni_device_caps_v1 caps{};
  caps.struct_size = static_cast<std::uint32_t>(sizeof(caps));
  if (ext->query_device_caps(inst, 0U, &caps) != MF_BACKEND_SUCCESS) {
    api->destroy_instance(inst);
    return -1;
  }
  if ((caps.capability_flags & MF_VULKAN_UNI_CAP_SHADER_BDA) == 0U) {
    std::fprintf(stderr, "MetaFlux Vulkan-Uni: device lacks VK_KHR_buffer_device_address\n");
    api->destroy_instance(inst);
    return -1;
  }
  mf_backend_context_v1 ctx = 0U;
  if (api->create_context(inst, 0U, &ctx) != MF_BACKEND_SUCCESS || ctx == 0U) {
    api->destroy_instance(inst);
    return -1;
  }
  mf_backend_queue_v1 q = 0U;
  if (api->create_queue(inst, ctx, &q) != MF_BACKEND_SUCCESS || q == 0U) {
    api->destroy_context(inst, ctx);
    api->destroy_instance(inst);
    return -1;
  }

  s.api = api;
  s.uni_ext = ext;
  s.prof_ext = mf_backend_find_profiling_ext_v1(api);
  s.power_ext = mf_backend_find_power_ext_v1(api);
  s.instance = inst;
  s.context = ctx;
  s.queue = q;
  s.caps = caps;
  s.coopmat_fp16 = ((caps.capability_flags & MF_VULKAN_UNI_CAP_COOPMAT_FP16) != 0U) &&
                   caps.coopmat_m == 16U && caps.coopmat_n == 16U && caps.coopmat_k == 16U;
  s.supports_host_import = ((caps.capability_flags & MF_VULKAN_UNI_CAP_EXT_HOST_MEMORY) != 0U) &&
                           (ext->import_host_memory != nullptr);
  std::uint32_t cu_override = 0U;
  if (const char* cu_env = std::getenv("MF_VULKAN_UNI_CU_COUNT"); cu_env && std::atoi(cu_env) > 0) {
    cu_override = static_cast<std::uint32_t>(std::atoi(cu_env));
  }
  s.hw_desc = mf_hw_desc_from_vulkan_caps(&caps, cu_override);
  if (s.power_ext != nullptr && s.power_ext->get_power_policy != nullptr) {
    mf_power_policy_v1 cur_pol{};
    cur_pol.struct_size = static_cast<std::uint32_t>(sizeof(cur_pol));
    if (s.power_ext->get_power_policy(inst, 0U, &cur_pol) == MF_BACKEND_SUCCESS) {
      mf_hw_desc_apply_power_policy(&s.hw_desc, &cur_pol);
    }
    std::atexit([]() {
      auto& st = state();
      if (st.power_ext == nullptr || st.instance == 0U ||
          st.power_ext->restore_power_defaults == nullptr) {
        return;
      }
      mf_power_policy_v1 active{};
      active.struct_size = static_cast<std::uint32_t>(sizeof(active));
      if (st.power_ext->get_power_policy != nullptr &&
          st.power_ext->get_power_policy(st.instance, 0U, &active) == MF_BACKEND_SUCCESS &&
          (active.flags & MF_POWER_FLAG_PRESERVE_ON_EXIT) != 0U) {
        return;
      }
      (void)st.power_ext->restore_power_defaults(st.instance, 0U);
    });
  }
  s.cu_count = s.hw_desc.cu_count;
  if (const char* gp_env = std::getenv("MF_VK_GPU_PROFILE");
      gp_env && std::strcmp(gp_env, "1") == 0 && s.prof_ext != nullptr &&
      (caps.capability_flags & MF_VULKAN_UNI_CAP_TIMESTAMPS) != 0U) {
    std::uint32_t stride = 1U;
    if (const char* s_env = std::getenv("MF_VK_PROFILE_REP_STRIDE"); s_env && std::atoi(s_env) > 1) {
      stride = static_cast<std::uint32_t>(std::atoi(s_env));
    }
    if (s.prof_ext->queue_set_timestamps(inst, q, 1U, 1024U) == MF_BACKEND_SUCCESS) {
      s.gpu_profile_enabled = true;
      s.gpu_profile_stride = stride;
      std::atexit([]() {
        auto& st = state();
        if (st.gpu_profile_enabled && st.prof_ext != nullptr && st.instance != 0U && st.queue != 0U) {
          std::array<mf_backend_timestamp_record_v1, 1024> recs{};
          std::uint32_t cnt = 0U;
          if (st.prof_ext->queue_read_timestamps(st.instance, st.queue, recs.data(),
                                                 static_cast<std::uint32_t>(recs.size()),
                                                 &cnt) == MF_BACKEND_SUCCESS) {
            for (std::uint32_t i = 0U; i < cnt; ++i) {
              if (recs[i].scope_id < SH_COUNT) {
                st.gpu_prof_calls[recs[i].scope_id].fetch_add(1U, std::memory_order_relaxed);
                st.gpu_prof_ns[recs[i].scope_id].fetch_add(recs[i].duration_ns,
                                                           std::memory_order_relaxed);
              }
            }
          }
        }
        std::uint64_t total = 0U;
        for (std::size_t i = 0U; i < SH_COUNT; ++i) {
          total += st.gpu_prof_ns[i].load(std::memory_order_relaxed);
        }
        if (total == 0U) return;
        const double scale = static_cast<double>(st.gpu_profile_stride);
        std::fprintf(stderr, "=== MF_VK_GPU_PROFILE (VkQueryPool hw, rep_scale=%.0fx, est %.2f ms) ===\n",
                     scale, static_cast<double>(total) * scale * 1e-6);
        for (std::size_t i = 0U; i < SH_COUNT; ++i) {
          const std::uint64_t calls = st.gpu_prof_calls[i].load(std::memory_order_relaxed);
          const std::uint64_t ns = st.gpu_prof_ns[i].load(std::memory_order_relaxed);
          if (calls > 0U) {
            std::fprintf(stderr, "  %-34s samples=%6llu  est=%8.2f ms (%5.1f%%)  avg=%7.1f us\n",
                         kShaderSpecs[i].name, static_cast<unsigned long long>(calls),
                         static_cast<double>(ns) * scale * 1e-6,
                         100.0 * static_cast<double>(ns) / static_cast<double>(total),
                         static_cast<double>(ns) * 1e-3 / static_cast<double>(calls));
          }
        }
      });
    }
  }
  if (const char* prof_env = std::getenv("MF_VK_PROFILE"); prof_env && std::strcmp(prof_env, "1") == 0) {
    s.profile_enabled = true;
    std::atexit([]() {
      const auto& st = state();
      std::uint64_t total = 0U;
      for (std::size_t i = 0U; i < SH_COUNT; ++i) {
        total += st.prof_ns[i].load(std::memory_order_relaxed);
      }
      if (total == 0U) return;
      std::fprintf(stderr, "=== MF_VK_PROFILE (total %.2f ms) ===\n",
                   static_cast<double>(total) * 1e-6);
      for (std::size_t i = 0U; i < SH_COUNT; ++i) {
        const std::uint64_t calls = st.prof_calls[i].load(std::memory_order_relaxed);
        const std::uint64_t ns = st.prof_ns[i].load(std::memory_order_relaxed);
        if (calls > 0U) {
          std::fprintf(stderr, "  %-34s calls=%6llu  total=%8.2f ms (%5.1f%%)  avg=%7.1f us\n",
                       kShaderSpecs[i].name, static_cast<unsigned long long>(calls),
                       static_cast<double>(ns) * 1e-6,
                       100.0 * static_cast<double>(ns) / static_cast<double>(total),
                       static_cast<double>(ns) * 1e-3 / static_cast<double>(calls));
        }
      }
    });
  }
  s.generation.store(1U, std::memory_order_release);
  s.wedged.store(false, std::memory_order_release);
  s.initialized.store(true, std::memory_order_release);
  return 0;
}

mf_compute_context mf_vk_direct_context(void) {
  mf_compute_context ctx{};
  ctx.struct_size = static_cast<std::uint32_t>(sizeof(ctx));
  ctx.target = MF_BACKEND_CLASS_PORTABLE_API;
  ctx.generation = mf_vk_direct_generation();
  ctx.state = nullptr;
  ctx.execute = mf_compute_vk_execute;
  return ctx;
}

uint64_t mf_vk_direct_generation(void) {
  auto& s = state();
  if (!s.initialized.load(std::memory_order_acquire) && mf_vk_direct_init() != 0) {
    return 0U;
  }
  return s.wedged.load(std::memory_order_acquire) ? 0U : s.generation.load(std::memory_order_acquire);
}

bool mf_vk_direct_is_wedged(void) {
  return state().wedged.load(std::memory_order_acquire);
}

size_t mf_vk_direct_max_buffer_size(void) {
  return kMaxSingleBufferBytes;
}

uint32_t mf_vk_direct_cu_count(void) {
  return state().cu_count;
}

mf_backend_status_v1 mf_vk_query_power_caps(mf_power_caps_v1* out_caps) {
  auto& s = state();
  if (!s.initialized.load(std::memory_order_acquire) && mf_vk_direct_init() != 0) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (s.power_ext == nullptr || s.power_ext->query_power_caps == nullptr) {
    return MF_BACKEND_UNSUPPORTED;
  }
  return s.power_ext->query_power_caps(s.instance, 0U, out_caps);
}

mf_backend_status_v1 mf_vk_get_power_policy(mf_power_policy_v1* out_policy) {
  auto& s = state();
  if (!s.initialized.load(std::memory_order_acquire) && mf_vk_direct_init() != 0) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (s.power_ext == nullptr || s.power_ext->get_power_policy == nullptr) {
    return MF_BACKEND_UNSUPPORTED;
  }
  return s.power_ext->get_power_policy(s.instance, 0U, out_policy);
}

mf_backend_status_v1 mf_vk_set_power_policy(const mf_power_policy_v1* policy,
                                            mf_power_telemetry_v1* out_telemetry) {
  auto& s = state();
  if (!s.initialized.load(std::memory_order_acquire) && mf_vk_direct_init() != 0) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (s.power_ext == nullptr || s.power_ext->set_power_policy == nullptr) {
    return MF_BACKEND_UNSUPPORTED;
  }
  const mf_backend_status_v1 st = s.power_ext->set_power_policy(s.instance, 0U, policy, out_telemetry);
  mf_power_policy_v1 active{};
  active.struct_size = static_cast<std::uint32_t>(sizeof(active));
  if (s.power_ext->get_power_policy != nullptr &&
      s.power_ext->get_power_policy(s.instance, 0U, &active) == MF_BACKEND_SUCCESS) {
    std::lock_guard lock(s.init_mu);
    mf_hw_desc_t fresh = mf_hw_desc_from_vulkan_caps(&s.caps, s.cu_count);
    mf_hw_desc_apply_power_policy(&fresh, &active);
    s.hw_desc = fresh;
  }
  return st;
}

mf_backend_status_v1 mf_vk_read_power_telemetry(mf_power_telemetry_v1* out_telemetry) {
  auto& s = state();
  if (!s.initialized.load(std::memory_order_acquire) && mf_vk_direct_init() != 0) {
    return MF_BACKEND_UNSUPPORTED;
  }
  if (s.power_ext == nullptr || s.power_ext->read_power_telemetry == nullptr) {
    return MF_BACKEND_UNSUPPORTED;
  }
  return s.power_ext->read_power_telemetry(s.instance, 0U, out_telemetry);
}

mf_backend_status_v1 mf_vk_restore_power(void) {
  auto& s = state();
  if (!s.initialized.load(std::memory_order_acquire) || s.power_ext == nullptr ||
      s.power_ext->restore_power_defaults == nullptr) {
    return MF_BACKEND_UNSUPPORTED;
  }
  const mf_backend_status_v1 st = s.power_ext->restore_power_defaults(s.instance, 0U);
  {
    std::lock_guard lock(s.init_mu);
    s.hw_desc = mf_hw_desc_from_vulkan_caps(&s.caps, s.cu_count);
  }
  return st;
}

int mf_vk_direct_alloc(size_t bytes, void** out_host, uint64_t* out_va) {
  // Allocations <= threshold live in HOST_CACHED GPU-accessible memory for 30+ GB/s CPU readback
  // and full DDR5 UMA GPU bandwidth (packed W4/affine weights still allocate via
  // mf_vk_direct_alloc_device() into ReBAR DEVICE_LOCAL). On integrated UMA APUs (device_type == 1),
  // default to 4 GiB so multi-slot KV caches (1-4 GiB) avoid synchronous D2H staging bounces
  // (3.0x faster slot save + zero VRAM carveout pressure); discrete GPUs remain at 512 MiB.
  if (!ensure_initialized()) {
    return -1;
  }
  static constexpr std::size_t kUmaHostCachedThresholdBytes = 4096ULL * 1024ULL * 1024ULL;
  std::size_t cached_thresh =
      (state().caps.device_type == 1U) ? kUmaHostCachedThresholdBytes : kHostCachedThresholdBytes;
  static int env_parsed = -1;
  static std::size_t env_thresh = 0U;
  if (env_parsed < 0) {
    const char* env = std::getenv("MF_VK_HOST_CACHED_MB");
    if (env && env[0] != '\0') {
      env_thresh = static_cast<std::size_t>(std::strtoul(env, nullptr, 10)) * 1024ULL * 1024ULL;
      env_parsed = 1;
    } else {
      env_parsed = 0;
    }
  }
  if (env_parsed == 1) {
    cached_thresh = env_thresh;
  }
  const bool prefer_cached = (bytes <= cached_thresh);
  return alloc_internal(bytes, prefer_cached, out_host, out_va);
}

int mf_vk_direct_alloc_device(size_t bytes, void** out_host, uint64_t* out_va) {
  return alloc_internal(bytes, false, out_host, out_va);
}

int mf_vk_direct_alloc_host_cached(size_t bytes, void** out_host, uint64_t* out_va) {
  return alloc_internal(bytes, true, out_host, out_va);
}

int mf_vk_direct_free(void* host, size_t bytes) {
  (void)bytes;
  if (host == nullptr || !ensure_initialized()) {
    return -1;
  }
  auto& s = state();
  const auto addr = reinterpret_cast<std::uintptr_t>(host);
  mf_backend_memory_v1 mem = 0U;
  std::uint64_t va_begin = 0U;
  std::uint64_t va_end = 0U;
  {
    std::unique_lock lock(s.alloc_mu);
    const auto it = std::lower_bound(
        s.allocs.begin(), s.allocs.end(), addr,
        [](const AllocRecord& r, std::uintptr_t a) { return r.host_begin < a; });
    if (it == s.allocs.end() || it->host_begin != addr) {
      return -1;
    }
    mem = it->mem;
    va_begin = it->va_begin;
    va_end = it->va_end;
    s.allocs.erase(it);
    s.map_epoch.fetch_add(1U, std::memory_order_release);
  }
  if (va_begin != 0U && va_end > va_begin && g_gpu_sparse.gen == s.generation.load(std::memory_order_acquire)) {
    for (std::uint32_t i = 0U; i < g_gpu_sparse.num_layers; ++i) {
      auto& ly = g_gpu_sparse.layers[i];
      if (ly.k_va >= va_begin && ly.k_va < va_end) {
        if (ly.fp_cpu != nullptr && ly.fp_bytes > 0U) {
          std::memset(ly.fp_cpu, 0, ly.fp_bytes);
        }
        ly.tracked_k = false;
        ly.fast_fp_disabled = false;
        ly.fp_bound_capture_seq = 0U;
      }
    }
    for (std::uint32_t i = 0U; i < g_gpu_sparse.kv_cap_hint_count; ++i) {
      if (g_gpu_sparse.kv_cap_hints[i].dst_va >= va_begin &&
          g_gpu_sparse.kv_cap_hints[i].dst_va < va_end) {
        g_gpu_sparse.kv_cap_hints[i].dst_va = 0U;
        g_gpu_sparse.kv_cap_hints[i].pages = 0U;
      }
    }
  }
  s.api->free_memory(s.instance, mem);
  return 0;
}

int mf_vk_direct_register_host_range(const void* ptr, size_t bytes, uint64_t* out_va) {
  if (ptr == nullptr || bytes == 0U || out_va == nullptr || !ensure_initialized()) {
    return -1;
  }
  auto& s = state();
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  const auto end = addr + bytes;
  const std::uint64_t cur_epoch = s.map_epoch.load(std::memory_order_acquire);

  // Lock-free 4-slot thread-local MRU cache (99.9%+ hit rate during inference).
  for (const auto& e : g_tls_mru) {
    if (e.map_epoch == cur_epoch && addr >= e.host_begin && end <= e.host_end) {
      *out_va = e.va_begin + static_cast<std::uint64_t>(addr - e.host_begin);
      return 0;
    }
  }

  auto cache_mru = [&](std::uintptr_t hb, std::uintptr_t he, std::uint64_t vb,
                       std::uint64_t ep) noexcept {
    g_tls_mru[g_tls_mru_cursor & 3U] = MruEntry{hb, he, vb, ep};
    ++g_tls_mru_cursor;
  };

  {
    std::shared_lock lock(s.alloc_mu);
    const auto it = std::upper_bound(
        s.allocs.begin(), s.allocs.end(), addr,
        [](std::uintptr_t a, const AllocRecord& r) { return a < r.host_begin; });
    if (it != s.allocs.begin()) {
      const auto& r = *(it - 1);
      if (addr >= r.host_begin && end <= r.host_end) {
        *out_va = r.va_begin + static_cast<std::uint64_t>(addr - r.host_begin);
        cache_mru(r.host_begin, r.host_end, r.va_begin, cur_epoch);
        return 0;
      }
    }
    for (const auto& r : s.imported) {
      if (addr >= r.host_begin && end <= r.host_end) {
        *out_va = r.va_begin + static_cast<std::uint64_t>(addr - r.host_begin);
        cache_mru(r.host_begin, r.host_end, r.va_begin, cur_epoch);
        return 0;
      }
    }
  }

  if (!s.supports_host_import) {
    return -1;
  }

  // Page-align outward to 4 KiB OS page boundary and zero-copy import via
  // VK_EXT_external_memory_host.
  const std::uintptr_t aligned_begin = addr & ~static_cast<std::uintptr_t>(kHostImportAlign - 1U);
  const std::uintptr_t aligned_end =
      (end + static_cast<std::uintptr_t>(kHostImportAlign - 1U)) &
      ~static_cast<std::uintptr_t>(kHostImportAlign - 1U);
  const std::size_t aligned_len = aligned_end - aligned_begin;

  std::unique_lock lock(s.alloc_mu);
  for (const auto& r : s.imported) {
    if (addr >= r.host_begin && end <= r.host_end) {
      const std::uint64_t ep = s.map_epoch.load(std::memory_order_acquire);
      *out_va = r.va_begin + static_cast<std::uint64_t>(addr - r.host_begin);
      cache_mru(r.host_begin, r.host_end, r.va_begin, ep);
      return 0;
    }
  }
  mf_backend_memory_v1 mem = 0U;
  if (s.uni_ext->import_host_memory(s.instance, s.context,
                                    reinterpret_cast<void*>(aligned_begin), aligned_len,
                                    &mem) != MF_BACKEND_SUCCESS ||
      mem == 0U) {
    return -1;
  }
  void* mapped = nullptr;
  std::uint64_t bda = 0U;
  if (s.uni_ext->get_memory_info(s.instance, mem, &mapped, &bda) != MF_BACKEND_SUCCESS ||
      bda == 0U) {
    s.api->free_memory(s.instance, mem);
    return -1;
  }
  AllocRecord rec{};
  rec.host_begin = aligned_begin;
  rec.host_end = aligned_end;
  rec.va_begin = bda;
  rec.va_end = bda + aligned_len;
  rec.mem = mem;
  rec.bytes = aligned_len;
  rec.host_cached = true;
  rec.is_imported = true;
  s.imported.push_back(rec);
  const std::uint64_t new_ep = s.map_epoch.fetch_add(1U, std::memory_order_acq_rel) + 1U;
  *out_va = bda + static_cast<std::uint64_t>(addr - aligned_begin);
  cache_mru(rec.host_begin, rec.host_end, rec.va_begin, new_ep);
  return 0;
}

int mf_vk_direct_unregister_host_range(const void* ptr, size_t bytes) {
  if (ptr == nullptr || bytes == 0U || !ensure_initialized()) {
    return -1;
  }
  (void)mf_vk_queue_flush();
  auto& s = state();
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  const std::uintptr_t aligned_begin = addr & ~static_cast<std::uintptr_t>(kHostImportAlign - 1U);
  const std::uintptr_t aligned_end =
      ((addr + bytes) + static_cast<std::uintptr_t>(kHostImportAlign - 1U)) &
      ~static_cast<std::uintptr_t>(kHostImportAlign - 1U);

  mf_backend_memory_v1 mem = 0U;
  {
    std::unique_lock lock(s.alloc_mu);
    for (auto it = s.imported.begin(); it != s.imported.end(); ++it) {
      if (it->host_begin == aligned_begin && it->host_end == aligned_end) {
        mem = it->mem;
        s.imported.erase(it);
        s.map_epoch.fetch_add(1U, std::memory_order_acq_rel);
        break;
      }
    }
  }
  if (mem == 0U) {
    return -1;
  }
  s.api->free_memory(s.instance, mem);
  return 0;
}

int mf_vk_direct_resolve_host(uint64_t generation, uint64_t va, size_t bytes, void** out_host) {
  if (!generation || generation != mf_vk_direct_generation() || !va || !bytes || !out_host) {
    return -1;
  }
  auto& s = state();
  const std::uint64_t va_end = va + bytes;
  std::shared_lock lock(s.alloc_mu);
  for (const auto& r : s.allocs) {
    if (va >= r.va_begin && va_end <= r.va_end) {
      *out_host = reinterpret_cast<void*>(r.host_begin + static_cast<std::uintptr_t>(va - r.va_begin));
      return 0;
    }
  }
  for (const auto& r : s.imported) {
    if (va >= r.va_begin && va_end <= r.va_end) {
      *out_host = reinterpret_cast<void*>(r.host_begin + static_cast<std::uintptr_t>(va - r.va_begin));
      return 0;
    }
  }
  return -1;
}

bool mf_vk_direct_is_host_cached(const void* ptr) {
  if (ptr == nullptr || !ensure_initialized()) return true;
  auto& s = state();
  const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
  std::shared_lock lock(s.alloc_mu);
  const auto it = std::upper_bound(
      s.allocs.begin(), s.allocs.end(), addr,
      [](std::uintptr_t a, const AllocRecord& r) { return a < r.host_begin; });
  if (it != s.allocs.begin()) {
    const auto& r = *(it - 1);
    if (addr >= r.host_begin && addr < r.host_end) {
      return r.host_cached;
    }
  }
  return true;
}

bool mf_vk_direct_copy_d2h(void* dst_host, const void* src_mapped, size_t bytes) {
  if (!dst_host || !src_mapped || !bytes || !ensure_initialized()) return false;
  auto& s = state();
  const auto addr = reinterpret_cast<std::uintptr_t>(src_mapped);
  mf_backend_memory_v1 src_mem = 0U;
  std::uint64_t src_off = 0U;
  {
    std::shared_lock lock(s.alloc_mu);
    const auto it = std::upper_bound(
        s.allocs.begin(), s.allocs.end(), addr,
        [](std::uintptr_t a, const AllocRecord& r) { return a < r.host_begin; });
    if (it == s.allocs.begin()) return false;
    const auto& r = *(it - 1);
    if (addr < r.host_begin || addr + bytes > r.host_end) return false;
    src_mem = r.mem;
    src_off = static_cast<std::uint64_t>(addr - r.host_begin);
  }
  std::lock_guard lock(s.d2h_mu);
  constexpr std::size_t kChunk = 8ULL * 1024ULL * 1024ULL;
  const std::size_t need = std::min(bytes, kChunk);
  if (s.d2h_staging_mem == 0U || s.d2h_staging_cap < need) {
    if (s.d2h_staging_mem != 0U) {
      s.api->free_memory(s.instance, s.d2h_staging_mem);
      s.d2h_staging_mem = 0U;
      s.d2h_staging_ptr = nullptr;
      s.d2h_staging_cap = 0U;
    }
    const std::size_t cap = std::max(need, static_cast<std::size_t>(4ULL * 1024ULL * 1024ULL));
    if (s.uni_ext->allocate_host_cached(s.instance, s.context, cap, 4096ULL, &s.d2h_staging_mem) !=
        MF_BACKEND_SUCCESS) {
      return false;
    }
    std::uint64_t dummy_va = 0U;
    if (s.uni_ext->get_memory_info(s.instance, s.d2h_staging_mem, &s.d2h_staging_ptr, &dummy_va) !=
            MF_BACKEND_SUCCESS ||
        !s.d2h_staging_ptr) {
      s.api->free_memory(s.instance, s.d2h_staging_mem);
      s.d2h_staging_mem = 0U;
      return false;
    }
    s.d2h_staging_cap = cap;
  }
  auto* dst_bytes = static_cast<std::uint8_t*>(dst_host);
  std::size_t done = 0U;
  while (done < bytes) {
    const std::size_t chunk = std::min(bytes - done, s.d2h_staging_cap);
    mf_backend_copy_v1 cpy{};
    cpy.struct_size = sizeof(cpy);
    cpy.destination = s.d2h_staging_mem;
    cpy.destination_offset = 0U;
    cpy.source = src_mem;
    cpy.source_offset = src_off + done;
    cpy.byte_count = chunk;
    if (s.api->copy(s.instance, s.queue, &cpy, 0U) != MF_BACKEND_SUCCESS ||
        s.api->synchronize_queue(s.instance, s.queue, kSyncTimeoutNs) != MF_BACKEND_SUCCESS) {
      return false;
    }
    std::memcpy(dst_bytes + done, s.d2h_staging_ptr, chunk);
    done += chunk;
  }
  return true;
}

void mf_vk_queue_begin_graph(void) {
  state().graph_epoch.fetch_add(1U, std::memory_order_relaxed);
  g_tls_graph_final = false;
  g_tls_pending_async_kick = 0U;
}

uint64_t mf_vk_queue_graph_epoch(void) {
  return state().graph_epoch.load(std::memory_order_relaxed);
}

void mf_vk_queue_set_graph_async(bool enabled) {
  const bool was_async = g_tls_graph_async;
  g_tls_graph_async = enabled;
  if (!enabled) {
    g_tls_graph_final = false;
    g_tls_pending_async_kick = 0U;
    if (was_async && !g_tls_capturing) {
      auto& s = state();
      if (s.initialized.load(std::memory_order_acquire) && s.uni_ext->flush_queue != nullptr) {
        (void)s.uni_ext->flush_queue(s.instance, s.queue);
      }
    }
  }
}

void mf_vk_queue_set_graph_final(bool enabled) {
  g_tls_graph_final = enabled;
}

bool mf_vk_queue_is_graph_async(void) {
  return g_tls_graph_async;
}

void mf_vk_queue_submit_async(void) {
  if (g_tls_capturing) {
    return;
  }
  auto& s = state();
  if (s.initialized.load(std::memory_order_acquire) && s.uni_ext != nullptr &&
      s.uni_ext->flush_queue != nullptr) {
    (void)s.uni_ext->flush_queue(s.instance, s.queue);
  }
}

void mf_vk_set_forbid_sync(bool forbid) {
  g_tls_forbid_sync = forbid;
}

void mf_vk_direct_sparse_attn_stats(mf_vk_sparse_attn_stats_t* out_stats) {
  if (out_stats == nullptr) return;
  std::memset(out_stats, 0, sizeof(*out_stats));
  const auto& cfg = gpu_sparse_config();
  out_stats->enabled = cfg.enabled ? 1U : 0U;
  out_stats->top_k_cold = cfg.top_k_cold;
  out_stats->min_ctx_tokens = cfg.min_ctx_tokens;
  out_stats->active_layers = g_gpu_sparse.num_layers;
  out_stats->pages_allocated = g_gpu_sparse.pages_allocated.load(std::memory_order_relaxed);
  out_stats->dispatches = g_gpu_sparse.dispatches.load(std::memory_order_relaxed);
  out_stats->tokens_evaluated = g_gpu_sparse.tokens_eval.load(std::memory_order_relaxed);
  out_stats->tokens_selected = g_gpu_sparse.tokens_sel.load(std::memory_order_relaxed);
  out_stats->landmark_gpu_va = g_gpu_sparse.first_lm_va.load(std::memory_order_relaxed);
}

void mf_vk_direct_mark_sparse_tracked(const void* host_base) {
  if (host_base == nullptr || !ensure_initialized()) return;
  auto& s = state();
  const auto addr = reinterpret_cast<std::uintptr_t>(host_base);
  std::uint64_t va_begin = 0U;
  std::uint64_t va_end = 0U;
  {
    std::unique_lock lock(s.alloc_mu);
    const auto it = std::lower_bound(
        s.allocs.begin(), s.allocs.end(), addr,
        [](const AllocRecord& r, std::uintptr_t a) { return r.host_begin < a; });
    if (it != s.allocs.end() && it->host_begin == addr) {
      it->sparse_tracked = true;
      va_begin = it->va_begin;
      va_end = it->va_end;
    }
  }
  if (va_begin != 0U && va_end > va_begin &&
      g_gpu_sparse.gen == s.generation.load(std::memory_order_acquire)) {
    for (std::uint32_t i = 0U; i < g_gpu_sparse.num_layers; ++i) {
      auto& ly = g_gpu_sparse.layers[i];
      if (ly.k_va >= va_begin && ly.k_va < va_end) {
        ly.tracked_k = true;
      }
    }
  }
}

void mf_vk_direct_invalidate_sparse_host_range(const void* host_ptr, size_t bytes) {
  if (host_ptr == nullptr || bytes == 0U || g_gpu_sparse.num_layers == 0U || !ensure_initialized()) {
    return;
  }
  auto& s = state();
  const std::uint64_t gen = s.generation.load(std::memory_order_acquire);
  if (g_gpu_sparse.gen != gen) return;
  const auto addr = reinterpret_cast<std::uintptr_t>(host_ptr);
  const auto end = addr + bytes;
  std::uint64_t va0 = 0U;
  std::uint64_t va1 = 0U;
  {
    std::shared_lock lock(s.alloc_mu);
    const auto it = std::upper_bound(
        s.allocs.begin(), s.allocs.end(), addr,
        [](std::uintptr_t a, const AllocRecord& r) { return a < r.host_begin; });
    if (it != s.allocs.begin()) {
      const auto& r = *(it - 1);
      if (addr >= r.host_begin && addr < r.host_end) {
        const std::uintptr_t clamped_end = std::min(end, r.host_end);
        va0 = r.va_begin + static_cast<std::uint64_t>(addr - r.host_begin);
        va1 = r.va_begin + static_cast<std::uint64_t>(clamped_end - r.host_begin);
      }
    }
  }
  if (va0 == 0U || va1 <= va0) return;
  for (std::uint32_t i = 0U; i < g_gpu_sparse.num_layers; ++i) {
    auto& ly = g_gpu_sparse.layers[i];
    if (ly.k_va == 0U || ly.fp_cpu == nullptr || ly.fp_bytes == 0U) continue;
    const std::uint64_t ly_end = ly.k_va + std::max<std::uint64_t>(ly.k_span_bytes, 1ULL);
    if (ly.k_va < va1 && va0 < ly_end) {
      std::memset(ly.fp_cpu, 0, ly.fp_bytes);
      ly.fast_fp_disabled = false;
      ly.warm_pages = 0U;
    }
  }
}

bool mf_vk_direct_nvme_paged_flash_attn_l2(uint64_t out_va, uint64_t q_va,
                                           uint64_t pager_slab_va,
                                           uint64_t l2_slab_va,
                                           uint64_t hot_slot_ids_va,
                                           uint64_t slab_mask_va,
                                           uint64_t sinks_va,
                                           uint64_t had_va, uint32_t had_dim,
                                           uint32_t num_selected_slots,
                                           uint32_t total_hot_slots,
                                           uint32_t n_head, uint32_t n_head_kv,
                                           uint32_t n_q,
                                           uint32_t q_st_t, uint32_t q_st_h,
                                           uint32_t out_st_h, uint32_t out_st_t,
                                           uint32_t out_is_f16, float scale,
                                           uint32_t kv_flags, uint32_t page_bytes) {
  if (!ensure_initialized() || out_va == 0U || q_va == 0U || pager_slab_va == 0U ||
      hot_slot_ids_va == 0U || num_selected_slots == 0U || num_selected_slots > 1024U ||
      total_hot_slots == 0U || n_head == 0U || n_head_kv == 0U || n_q == 0U || n_q > 16U ||
      (n_head % n_head_kv) != 0U || (n_head / n_head_kv) < 2U || !std::isfinite(scale)) {
    return false;
  }
  if (had_va != 0U && had_dim != 64U && had_dim != 128U) {
    return false;
  }
  const std::uint32_t group = n_head / n_head_kv;
  const bool use_wmma = (state().coopmat_fp16 && group >= 2U && group <= 16U);
  if (l2_slab_va != 0ULL && !use_wmma) {
    return false;
  }
  const bool want_direct_batched = (kv_flags & 16384U) != 0U;
  const bool no_barrier = (kv_flags & 32768U) != 0U;
  const bool use_direct_out =
      want_direct_batched && use_wmma && n_q == 1U && sinks_va == 0U && had_va == 0U;
  const std::uint32_t q_chunks = (group + 7U) >> 3U;
  /* Match 3-WGs/CU occupancy of the 20.875 KiB LDS Wave32 WMMA kernel (32 WGs = 8 balanced
   * splits x 4 KV heads for 32 selected pages -> exact 4 pages/WG vs unbalanced 6/6/6/6/6/2!). */
  const std::uint32_t target_wgs = state().cu_count * 3U;
  const std::uint32_t max_splits =
      use_wmma ? std::clamp<std::uint32_t>(target_wgs / (n_head_kv * n_q), 1U, 8U) : 8U;
  const std::uint32_t num_splits =
      use_direct_out ? 1U : std::min<std::uint32_t>(max_splits, num_selected_slots);
  if (!use_direct_out) {
    const std::size_t scratch_needed = static_cast<std::size_t>(n_q) *
                                       static_cast<std::size_t>(n_head) *
                                       static_cast<std::size_t>(num_splits) * 132U * sizeof(float);
    if (!ensure_attn_split_scratch_buf(scratch_needed)) {
      return false;
    }
  }
  const bool k_q8 = (kv_flags & 4U) != 0U;
  const bool k_q4 = (kv_flags & 8U) != 0U;
  const bool has_split = (kv_flags & 512U) != 0U;
  const bool v_q8 = has_split ? ((kv_flags & 128U) != 0U) : k_q8;
  const bool v_q4 = has_split ? ((kv_flags & 256U) != 0U) : k_q4;
  if ((k_q8 && k_q4) || (v_q8 && v_q4)) {
    return false;
  }
  const bool use_quant_layout = k_q8 || k_q4 || v_q8 || v_q4;
  const std::uint64_t k_row_b = k_q8 ? 136ULL : (k_q4 ? 72ULL : 256ULL);
  const std::uint64_t v_row_b = v_q8 ? 136ULL : (v_q4 ? 72ULL : 256ULL);
  const std::uint64_t k_page_bytes = static_cast<std::uint64_t>(n_head_kv) * 64ULL * k_row_b;
  const std::uint64_t v_page_bytes = static_cast<std::uint64_t>(n_head_kv) * 64ULL * v_row_b;
  const std::uint32_t eff_slot_bytes =
      (page_bytes > 0U)
          ? page_bytes
          : static_cast<std::uint32_t>((k_page_bytes + v_page_bytes + 4095ULL) & ~4095ULL);

  PcFlashAttnGqa128 spc{};
  spc.out_addr = use_direct_out ? out_va : g_attn_split_scratch_tls.va;
  spc.q_addr = q_va;
  spc.k_addr = pager_slab_va;
  spc.v_addr = pager_slab_va + k_page_bytes;
  spc.mask_addr = slab_mask_va;
  spc.ranges_addr = l2_slab_va;
  spc.step_params_addr = (l2_slab_va != 0ULL) ? (l2_slab_va + k_page_bytes) : 0ULL;
  spc.sinks_addr = hot_slot_ids_va; // selected hot_slot_id[0..num_selected_slots-1] (bit29=L2, bit30=zeroMask)
  spc.n_kv = total_hot_slots * 64U;
  spc.n_head = n_head;
  spc.n_head_kv = n_head_kv;
  spc.n_q = n_q;
  spc.scale = scale;
  spc.q_st_t = q_st_t;
  spc.q_st_h = q_st_h;
  spc.kv_st_k = use_quant_layout ? 1U : 128U;
  spc.kv_st_g = use_quant_layout ? 64U : (64U * 128U);
  spc.mask_st_t = (slab_mask_va != 0U)
                      ? ((l2_slab_va != 0ULL ? (total_hot_slots + 64U) : total_hot_slots) * 64U)
                      : 0U;
  spc.out_st_h = out_st_h;
  spc.out_st_t = use_quant_layout ? eff_slot_bytes : out_st_t;
  const std::uint32_t qbits =
      use_quant_layout
          ? (512U | (k_q8 ? 4U : 0U) | (k_q4 ? 8U : 0U) | (v_q8 ? 128U : 0U) | (v_q4 ? 256U : 0U))
          : 0U;
  spc.mask_pass = (slab_mask_va != 0U ? 1U : 0U) |
                  ((use_direct_out && out_is_f16 != 0U) ? 2U : 0U) | 64U |
                  (use_direct_out ? 1024U : 0U) | qbits |
                  (num_selected_slots << 16U); // bit6 = IS_NVME_PAGED_SLAB, bit10 = DIRECT_OUT
  if (use_direct_out) {
    const ShaderId direct_sh =
        (k_q8 && v_q4 && slab_mask_va == 0U && out_is_f16 == 0U)
            ? SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V_PAGED_DIRECT
            : SH_FLASH_ATTN_GQA128_SPARSE_WMMA;
    return submit_shader(direct_sh, &spc, sizeof(spc), n_head_kv, 1U, 1U, no_barrier, true, false);
  }
  const ShaderId attn_sh =
      use_wmma
          ? ((k_q8 && v_q4)
                 ? SH_FLASH_ATTN_GQA128_SPARSE_WMMA_Q8K_Q4V_PAGED
                 : (!use_quant_layout ? SH_FLASH_ATTN_GQA128_SPARSE_WMMA_F16_PAGED
                                      : SH_FLASH_ATTN_GQA128_SPARSE_WMMA))
          : SH_FLASH_ATTN_GQA128_SPARSE;
  const std::uint32_t grid_x = use_wmma ? n_head_kv : (n_head_kv * q_chunks);
  if (!submit_shader(attn_sh, &spc, sizeof(spc), grid_x, n_q, num_splits, no_barrier, false)) {
    return false;
  }

  std::uint64_t comb_had = 0U;
  std::uint32_t comb_had_flags = 0U;
  std::uint64_t unused_sinks = 0U;
  if (had_va != 0U && (had_dim == 64U || had_dim == 128U)) {
    const std::uint32_t raw_flags = (had_dim == 64U) ? 4096U : 8192U;
    resolve_attn_hadamard(had_va, raw_flags, &comb_had, &comb_had_flags, &unused_sinks);
  }

  PcFlashAttnCombine cpc{};
  cpc.out_addr = out_va;
  cpc.scratch_addr = g_attn_split_scratch_tls.va;
  cpc.sinks_addr = sinks_va;
  cpc.had_addr = comb_had;
  cpc.n_head = n_head;
  cpc.n_q = n_q;
  cpc.num_splits = num_splits;
  cpc.out_st_h = out_st_h;
  cpc.out_st_t = out_st_t;
  cpc.flags = (out_is_f16 != 0U ? 2U : 0U) | (sinks_va != 0U ? 32U : 0U) | comb_had_flags;
  /* Kick the GPU command buffer asynchronously immediately after FlashAttention
   * combine so the Radeon GPU executes Layer L Attention in hardware parallel
   * with CPU recording of Layer L O_proj+FFN+Layer L+1 QKV (A/B proven +0.27 tok/s
   * & -84 us/layer flush on 60.5K / 6.5 MiB NVMe-Paged). */
  return submit_shader(SH_FLASH_ATTN_GQA128_COMBINE, &cpc, sizeof(cpc), n_head, n_q, 1U, false,
                       true, !want_direct_batched);
}

bool mf_vk_direct_nvme_paged_flash_attn_quant_had_nq(uint64_t out_va, uint64_t q_va,
                                                     uint64_t pager_slab_va,
                                                     uint64_t hot_slot_ids_va,
                                                     uint64_t slab_mask_va,
                                                     uint64_t sinks_va,
                                                     uint64_t had_va, uint32_t had_dim,
                                                     uint32_t num_selected_slots,
                                                     uint32_t total_hot_slots,
                                                     uint32_t n_head, uint32_t n_head_kv,
                                                     uint32_t n_q,
                                                     uint32_t q_st_t, uint32_t q_st_h,
                                                     uint32_t out_st_h, uint32_t out_st_t,
                                                     uint32_t out_is_f16, float scale,
                                                     uint32_t kv_flags, uint32_t page_bytes) {
  return mf_vk_direct_nvme_paged_flash_attn_l2(
      out_va, q_va, pager_slab_va, 0ULL, hot_slot_ids_va, slab_mask_va, sinks_va, had_va, had_dim,
      num_selected_slots, total_hot_slots, n_head, n_head_kv, n_q, q_st_t, q_st_h, out_st_h,
      out_st_t, out_is_f16, scale, kv_flags, page_bytes);
}

bool mf_vk_direct_nvme_paged_flash_attn_quant_had(uint64_t out_va, uint64_t q_va,
                                                  uint64_t pager_slab_va,
                                                  uint64_t hot_slot_ids_va,
                                                  uint64_t slab_mask_va,
                                                  uint64_t sinks_va,
                                                  uint64_t had_va, uint32_t had_dim,
                                                  uint32_t num_selected_slots,
                                                  uint32_t total_hot_slots,
                                                  uint32_t n_head, uint32_t n_head_kv,
                                                  uint32_t q_st_t, uint32_t q_st_h,
                                                  uint32_t out_st_h, uint32_t out_st_t,
                                                  uint32_t out_is_f16, float scale,
                                                  uint32_t kv_flags, uint32_t page_bytes) {
  return mf_vk_direct_nvme_paged_flash_attn_quant_had_nq(
      out_va, q_va, pager_slab_va, hot_slot_ids_va, slab_mask_va, sinks_va, had_va, had_dim,
      num_selected_slots, total_hot_slots, n_head, n_head_kv, 1U, q_st_t, q_st_h, out_st_h,
      out_st_t, out_is_f16, scale, kv_flags, page_bytes);
}

bool mf_vk_direct_nvme_paged_flash_attn_quant(uint64_t out_va, uint64_t q_va,
                                              uint64_t pager_slab_va,
                                              uint64_t hot_slot_ids_va,
                                              uint64_t slab_mask_va,
                                              uint64_t sinks_va,
                                              uint32_t num_selected_slots,
                                              uint32_t total_hot_slots,
                                              uint32_t n_head, uint32_t n_head_kv,
                                              uint32_t q_st_t, uint32_t q_st_h,
                                              uint32_t out_st_h, uint32_t out_st_t,
                                              uint32_t out_is_f16, float scale,
                                              uint32_t kv_flags, uint32_t page_bytes) {
  return mf_vk_direct_nvme_paged_flash_attn_quant_had(
      out_va, q_va, pager_slab_va, hot_slot_ids_va, slab_mask_va, sinks_va, 0ULL, 0U,
      num_selected_slots, total_hot_slots, n_head, n_head_kv, q_st_t, q_st_h, out_st_h, out_st_t,
      out_is_f16, scale, kv_flags, page_bytes);
}

bool mf_vk_direct_nvme_paged_flash_attn_ex(uint64_t out_va, uint64_t q_va,
                                           uint64_t pager_slab_va,
                                           uint64_t hot_slot_ids_va,
                                           uint64_t slab_mask_va,
                                           uint64_t sinks_va,
                                           uint32_t num_selected_slots,
                                           uint32_t total_hot_slots,
                                           uint32_t n_head, uint32_t n_head_kv,
                                           uint32_t q_st_t, uint32_t q_st_h,
                                           uint32_t out_st_h, uint32_t out_st_t,
                                           uint32_t out_is_f16, float scale) {
  return mf_vk_direct_nvme_paged_flash_attn_quant(
      out_va, q_va, pager_slab_va, hot_slot_ids_va, slab_mask_va, sinks_va, num_selected_slots,
      total_hot_slots, n_head, n_head_kv, q_st_t, q_st_h, out_st_h, out_st_t, out_is_f16, scale,
      0U, 0U);
}

bool mf_vk_direct_nvme_paged_flash_attn(uint64_t out_va, uint64_t q_va,
                                        uint64_t pager_slab_va,
                                        uint64_t hot_slot_ids_va,
                                        uint32_t num_selected_slots,
                                        uint32_t total_hot_slots,
                                        uint32_t n_head, uint32_t n_head_kv,
                                        float scale) {
  return mf_vk_direct_nvme_paged_flash_attn_ex(
      out_va, q_va, pager_slab_va, hot_slot_ids_va, 0ULL, 0ULL, num_selected_slots,
      total_hot_slots, n_head, n_head_kv, n_head * 128U, 128U, 128U, n_head * 128U, 0U, scale);
}

bool mf_vk_queue_flush(void) {
  auto& s = state();
  if (!s.initialized.load(std::memory_order_acquire)) {
    return true;
  }
  if (s.wedged.load(std::memory_order_acquire)) {
    return false;
  }
  if (g_tls_capturing) {
    g_tls_capture_aborted = true;
    return false;
  }
  if (g_tls_forbid_sync && s.has_pending.load(std::memory_order_acquire)) {
    static int forbid_mode = -1;
    if (forbid_mode < 0) {
      const char* env = std::getenv("METAFLUX_FORBID_DEVICE_SYNC");
      if (env && std::strcmp(env, "abort") == 0) {
        forbid_mode = 2;
      } else if (env && std::strcmp(env, "1") == 0) {
        forbid_mode = 1;
      } else {
        forbid_mode = 0;
      }
    }
    if (forbid_mode > 0) {
      std::fprintf(stderr,
                   "MetaFlux guard: METAFLUX_FORBID_DEVICE_SYNC triggered inside hot dispatch!\n");
      std::fflush(stderr);
      if (forbid_mode == 2) {
        std::abort();
      }
      return false;
    }
  }
  if (!s.has_pending.exchange(false, std::memory_order_acq_rel)) {
    return true;
  }
  const std::uint64_t t0 = now_ns();
  const mf_backend_status_v1 st = s.api->synchronize_queue(s.instance, s.queue, kSyncTimeoutNs);
  s.wait_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
  s.flush_count.fetch_add(1U, std::memory_order_relaxed);
  if (st != MF_BACKEND_SUCCESS) {
    s.wedged.store(true, std::memory_order_release);
    return false;
  }
  return true;
}

uint64_t mf_vk_direct_map_epoch(void) {
  return state().map_epoch.load(std::memory_order_acquire);
}

bool mf_vk_graph_capture_supported(void) {
  if (!ensure_initialized()) {
    return false;
  }
  auto& s = state();
  return s.uni_ext != nullptr && s.uni_ext->begin_capture != nullptr &&
         s.uni_ext->end_capture != nullptr && s.uni_ext->replay_graph != nullptr &&
         s.uni_ext->destroy_graph != nullptr;
}

bool mf_vk_graph_is_capturing(void) {
  return g_tls_capturing;
}

uint32_t mf_vk_graph_capture_slot(void) {
  return g_tls_capture_slot;
}

uint32_t mf_vk_graph_capture_next_topk_subslot(void) {
  return g_tls_capture_topk_idx++;
}

static bool ensure_step_params_buffer_locked(VkDirectState& s) noexcept {
  if (s.step_params_mem != 0U && s.step_params_cpu != nullptr && s.step_params_va != 0U) {
    return true;
  }
  const std::size_t slot_bytes =
      VkDirectState::kMaxStepParamSlots * sizeof(VkDirectState::StepParamEntry);
  mf_backend_memory_v1 mem = 0U;
  mf_backend_status_v1 st = MF_BACKEND_UNSUPPORTED;
  if (s.uni_ext->allocate_host_cached != nullptr) {
    st = s.uni_ext->allocate_host_cached(s.instance, s.context, slot_bytes, 4096ULL, &mem);
  }
  if (st != MF_BACKEND_SUCCESS || mem == 0U) {
    st = s.api->allocate_memory(s.instance, s.context, slot_bytes, 4096ULL, &mem);
  }
  if (st != MF_BACKEND_SUCCESS || mem == 0U) {
    return false;
  }
  void* ptr = nullptr;
  std::uint64_t bda = 0U;
  if (s.uni_ext->get_memory_info(s.instance, mem, &ptr, &bda) != MF_BACKEND_SUCCESS ||
      ptr == nullptr || bda == 0U) {
    s.api->free_memory(s.instance, mem);
    return false;
  }
  std::memset(ptr, 0, slot_bytes);
  s.step_params_mem = mem;
  s.step_params_cpu = static_cast<VkDirectState::StepParamEntry*>(ptr);
  s.step_params_va = bda;
  s.last_step_params_count = 0U;

  // Allocate 16-slot HostCached staging ring for zero-sync ZOS UniGraph step-param patching.
  const std::size_t ring_bytes = slot_bytes * VkDirectState::kStepParamRingSlots;
  mf_backend_memory_v1 ring_mem = 0U;
  mf_backend_status_v1 rst = MF_BACKEND_UNSUPPORTED;
  if (s.uni_ext->allocate_host_cached != nullptr) {
    rst = s.uni_ext->allocate_host_cached(s.instance, s.context, ring_bytes, 4096ULL, &ring_mem);
  }
  if (rst != MF_BACKEND_SUCCESS || ring_mem == 0U) {
    rst = s.api->allocate_memory(s.instance, s.context, ring_bytes, 4096ULL, &ring_mem);
  }
  if (rst == MF_BACKEND_SUCCESS && ring_mem != 0U) {
    void* ring_ptr = nullptr;
    std::uint64_t ring_va = 0U;
    if (s.uni_ext->get_memory_info(s.instance, ring_mem, &ring_ptr, &ring_va) ==
            MF_BACKEND_SUCCESS &&
        ring_ptr != nullptr) {
      std::memset(ring_ptr, 0, ring_bytes);
      s.step_params_ring_mem = ring_mem;
      s.step_params_ring_cpu = static_cast<VkDirectState::StepParamEntry*>(ring_ptr);
      s.step_params_ring_cursor = 0U;
      if (s.api->create_event != nullptr) {
        for (auto& ev : s.step_params_ring_events) {
          (void)s.api->create_event(s.instance, s.context, &ev);
        }
      }
    } else {
      s.api->free_memory(s.instance, ring_mem);
    }
  }
  return true;
}

bool mf_vk_graph_begin_capture(uint32_t slot_index) {
  if (!mf_vk_graph_capture_supported() || g_tls_capturing) {
    return false;
  }
  const std::uint64_t cur_gen = mf_vk_direct_generation();
  if (cur_gen != 0U) {
    reset_gpu_sparse_on_gen(cur_gen);
  }
  const std::uint32_t gslot = slot_index % GpuSparseState::kCaptureGraphSlots;
  const std::uint32_t slot_bit = (1U << gslot);
  // Only flush when reusing a slot whose static descriptor/top-k slab may still be
  // referenced by an in-flight replay of an evicted graph; brand-new slots need no stall.
  if ((g_gpu_sparse.cap_slot_used_mask & slot_bit) != 0U) {
    (void)mf_vk_queue_flush();
  }
  g_gpu_sparse.cap_slot_used_mask |= slot_bit;
  auto& s = state();
  {
    std::lock_guard lock(s.step_params_mu);
    if (!ensure_step_params_buffer_locked(s)) {
      return false;
    }
  }
  // Pre-warm the mask-ranges and Split-KV scratch buffers BEFORE entering capture so
  // small-n_kv graphs still have stable BDAs ready when replayed at larger n_kv!
  if (!ensure_attn_mask_ranges_buf(4096U)) {
    return false;
  }
  (void)ensure_attn_split_scratch_buf(1024U * 1024U);
  (void)ensure_gpu_sparse_capture_desc_slab();
  // Reset per-graph TLS caches so Layer 0 always emits RoPE table & mask ranges inside the graph.
  g_rope_tls.saved_version = 0U;
  g_mm_tls.saved_version = 0U;
  g_mm_tls.saved_cast_valid = false;
  g_mm_tls.saved_out_count = 0U;
  g_mm_tls.partials_slot = 0U;
  g_mm_tls.partials_slot_stride = 0U;
  for (auto& sl : g_attn_ranges_tls.slots) sl.valid = false;
  g_attn_ranges_tls.next_slot = 0U;
  g_unified_pids_tls.valid = false;
  ++g_tls_capture_seq;

  if (s.uni_ext->begin_capture(s.instance, s.queue) != MF_BACKEND_SUCCESS) {
    return false;
  }
  g_tls_capturing = true;
  g_tls_capture_aborted = false;
  g_tls_capture_slot = slot_index;
  g_tls_capture_attn_idx = 0U;
  g_tls_capture_topk_idx = 0U;
  g_tls_capture_desc_cursor = 0U;
  g_tls_cap_sparse_dispatches = 0U;
  g_tls_cap_sparse_eval = 0U;
  g_tls_cap_sparse_sel = 0U;
  return true;
}

uint64_t mf_vk_graph_end_capture(bool commit) {
  if (!g_tls_capturing) {
    return 0U;
  }
  auto& s = state();
  bool step_params_overflow = false;
  {
    std::lock_guard lock(s.step_params_mu);
    step_params_overflow = (g_tls_capture_attn_idx > s.last_step_params_count);
  }
  const bool aborted = g_tls_capture_aborted || step_params_overflow;
  const std::uint64_t cap_sp_d = g_tls_cap_sparse_dispatches;
  const std::uint64_t cap_sp_e = g_tls_cap_sparse_eval;
  const std::uint64_t cap_sp_s = g_tls_cap_sparse_sel;
  g_tls_capturing = false;
  g_tls_capture_aborted = false;
  mf_backend_graph_v1 graph = 0U;
  const mf_backend_status_v1 st = s.uni_ext->end_capture(s.instance, s.queue, &graph);
  if (st != MF_BACKEND_SUCCESS || graph == 0U) {
    return 0U;
  }
  if (!commit || aborted) {
    s.uni_ext->destroy_graph(s.instance, graph);
    return 0U;
  }
  if (cap_sp_d > 0U) {
    auto& gmeta = g_gpu_sparse.graphs[g_gpu_sparse.next_graph_slot % GpuSparseState::kMaxGraphs];
    g_gpu_sparse.next_graph_slot++;
    gmeta.graph_handle = graph;
    gmeta.dispatches = cap_sp_d;
    gmeta.tokens_eval = cap_sp_e;
    gmeta.tokens_sel = cap_sp_s;
    g_gpu_sparse.dispatches.fetch_add(cap_sp_d, std::memory_order_relaxed);
    g_gpu_sparse.tokens_eval.fetch_add(cap_sp_e, std::memory_order_relaxed);
    g_gpu_sparse.tokens_sel.fetch_add(cap_sp_s, std::memory_order_relaxed);
  }
  return graph;
}

bool mf_vk_graph_replay(uint64_t graph_handle, bool flush_now) {
  if (graph_handle == 0U || !ensure_initialized() || g_tls_capturing) {
    return false;
  }
  auto& s = state();
  const mf_backend_status_v1 st = s.uni_ext->replay_graph(s.instance, s.queue, graph_handle, 0U);
  if (st != MF_BACKEND_SUCCESS) {
    s.wedged.store(true, std::memory_order_release);
    return false;
  }
  for (const auto& gm : g_gpu_sparse.graphs) {
    if (gm.graph_handle == graph_handle && gm.dispatches > 0U) {
      g_gpu_sparse.dispatches.fetch_add(gm.dispatches, std::memory_order_relaxed);
      g_gpu_sparse.tokens_eval.fetch_add(gm.tokens_eval, std::memory_order_relaxed);
      g_gpu_sparse.tokens_sel.fetch_add(gm.tokens_sel, std::memory_order_relaxed);
      break;
    }
  }
  if (flush_now && s.uni_ext->flush_queue != nullptr) {
    const mf_backend_status_v1 fst = s.uni_ext->flush_queue(s.instance, s.queue);
    if (fst != MF_BACKEND_SUCCESS) {
      s.wedged.store(true, std::memory_order_release);
      return false;
    }
  }
  if (s.gpu_profile_enabled && s.prof_ext != nullptr) {
    std::array<mf_backend_timestamp_record_v1, 1024> recs{};
    std::uint32_t cnt = 0U;
    if (s.prof_ext->graph_read_timestamps(s.instance, graph_handle, recs.data(),
                                          static_cast<std::uint32_t>(recs.size()),
                                          &cnt) == MF_BACKEND_SUCCESS) {
      for (std::uint32_t i = 0U; i < cnt; ++i) {
        if (recs[i].scope_id < SH_COUNT) {
          s.gpu_prof_calls[recs[i].scope_id].fetch_add(1U, std::memory_order_relaxed);
          s.gpu_prof_ns[recs[i].scope_id].fetch_add(recs[i].duration_ns,
                                                    std::memory_order_relaxed);
        }
      }
    }
  }
  s.queued_count.fetch_add(1U, std::memory_order_relaxed);
  s.has_pending.store(true, std::memory_order_release);
  return true;
}

void mf_vk_graph_destroy(uint64_t graph_handle) {
  if (graph_handle == 0U) {
    return;
  }
  auto& s = state();
  if (s.initialized.load(std::memory_order_acquire) && s.uni_ext != nullptr &&
      s.uni_ext->destroy_graph != nullptr) {
    s.uni_ext->destroy_graph(s.instance, graph_handle);
  }
}

bool mf_vk_step_params_update(const uint32_t* n_kv_arr, const uint32_t* mask_st_t_arr,
                              uint32_t count) {
  if (count == 0U) {
    return true;
  }
  if (n_kv_arr == nullptr || mask_st_t_arr == nullptr ||
      count > VkDirectState::kMaxStepParamSlots || !ensure_initialized()) {
    return false;
  }
  auto& s = state();
  std::lock_guard lock(s.step_params_mu);
  if (!ensure_step_params_buffer_locked(s)) {
    return false;
  }
  bool changed = (count != s.last_step_params_count);
  if (!changed) {
    for (std::uint32_t i = 0U; i < count; ++i) {
      if (s.last_step_params[i].n_kv != n_kv_arr[i] ||
          s.last_step_params[i].mask_st_t != mask_st_t_arr[i]) {
        changed = true;
        break;
      }
    }
  }
  if (!changed) {
    return true;
  }

  // ZOS zero-sync path: when a previous async UniGraph is still running on GPU, stage the new
  // step params into the 16-slot HostCached ring and enqueue a GPU-side D2D vkCmdCopyBuffer
  // ordered strictly after the previous graph and before the next graph replay!
  if (s.has_pending.load(std::memory_order_acquire)) {
    if (s.step_params_ring_mem != 0U && s.step_params_ring_cpu != nullptr &&
        s.api->copy != nullptr) {
      const std::uint32_t slot = s.step_params_ring_cursor;
      s.step_params_ring_cursor = (slot + 1U) % VkDirectState::kStepParamRingSlots;
      const mf_backend_event_v1 slot_ev = s.step_params_ring_events[slot];
      if (slot_ev != 0U && s.api->query_event != nullptr && s.api->wait_event != nullptr) {
        std::uint32_t complete = 1U;
        if (s.api->query_event(s.instance, slot_ev, &complete) == MF_BACKEND_SUCCESS &&
            complete == 0U) {
          (void)s.api->wait_event(s.instance, slot_ev, kSyncTimeoutNs);
        }
      }
      auto* dst_slot = s.step_params_ring_cpu +
                       static_cast<std::size_t>(slot) * VkDirectState::kMaxStepParamSlots;
      for (std::uint32_t i = 0U; i < count; ++i) {
        dst_slot[i].n_kv = n_kv_arr[i];
        dst_slot[i].mask_st_t = mask_st_t_arr[i];
        s.last_step_params[i].n_kv = n_kv_arr[i];
        s.last_step_params[i].mask_st_t = mask_st_t_arr[i];
      }
      s.last_step_params_count = count;

      mf_backend_copy_v1 cp{};
      cp.struct_size = sizeof(cp);
      cp.source = s.step_params_ring_mem;
      cp.destination = s.step_params_mem;
      cp.source_offset = static_cast<std::uint64_t>(slot) * VkDirectState::kMaxStepParamSlots *
                         sizeof(VkDirectState::StepParamEntry);
      cp.destination_offset = 0U;
      cp.byte_count = static_cast<std::uint64_t>(count) * sizeof(VkDirectState::StepParamEntry);
      cp.flags = 0U;
      if (s.api->copy(s.instance, s.queue, &cp, slot_ev) == MF_BACKEND_SUCCESS) {
        s.step_params_ring_copy_count.fetch_add(1U, std::memory_order_relaxed);
        s.has_pending.store(true, std::memory_order_release);
        return true;
      }
    }
    // Fallback if ring unavailable: drain prior GPU work before direct CPU write.
    const bool prev_forbid = g_tls_forbid_sync;
    g_tls_forbid_sync = false;
    const bool ok = mf_vk_queue_flush();
    g_tls_forbid_sync = prev_forbid;
    if (!ok) {
      return false;
    }
  }
  for (std::uint32_t i = 0U; i < count; ++i) {
    s.step_params_cpu[i].n_kv = n_kv_arr[i];
    s.step_params_cpu[i].mask_st_t = mask_st_t_arr[i];
    s.last_step_params[i].n_kv = n_kv_arr[i];
    s.last_step_params[i].mask_st_t = mask_st_t_arr[i];
  }
  s.last_step_params_count = count;
  return true;
}

uint64_t mf_vk_step_params_ring_copies(void) {
  return state().step_params_ring_copy_count.load(std::memory_order_relaxed);
}

bool mf_vk_sample_fixed_f32(uint64_t out_tokens_va, uint64_t out_logprobs_va, uint64_t probs_va,
                            uint64_t seeds_va, uint64_t positions_va, uint64_t probs_stride,
                            uint32_t vocab, uint32_t rows, uint32_t stream_kind) {
  if (!out_tokens_va || !probs_va || !seeds_va || !positions_va || !vocab || !rows ||
      probs_stride < static_cast<std::uint64_t>(vocab) * 4ULL) {
    return false;
  }
  PcSampleFixedF32 pc{out_tokens_va, out_logprobs_va, probs_va, seeds_va, positions_va,
                      probs_stride,  vocab,           rows,     stream_kind, 0U};
  return submit_shader(SH_SAMPLE_FIXED_F32, &pc, sizeof(pc), 1U, rows, 1U);
}

bool mf_vk_rejection_sample_f32(uint64_t out_tokens_va, uint64_t out_accepted_va,
                                uint64_t target_probs_va, uint64_t draft_probs_va,
                                uint64_t draft_tokens_va, uint64_t seeds_va, uint64_t positions_va,
                                uint64_t probs_stride, uint32_t vocab, uint32_t rows) {
  if (!out_tokens_va || !target_probs_va || !draft_probs_va || !draft_tokens_va || !seeds_va ||
      !positions_va || !vocab || !rows ||
      probs_stride < static_cast<std::uint64_t>(vocab) * 4ULL) {
    return false;
  }
  PcRejectionSampleF32 pc{out_tokens_va, out_accepted_va, target_probs_va, draft_probs_va,
                          draft_tokens_va, seeds_va, positions_va, probs_stride, vocab, rows};
  return submit_shader(SH_REJECTION_SAMPLE_F32, &pc, sizeof(pc), 1U, rows, 1U);
}

bool mf_vk_direct_copy_h2d_async(void* dst_mapped, const void* src_host, size_t bytes) {
  if (dst_mapped == nullptr || src_host == nullptr || bytes == 0U ||
      bytes > VkDirectState::kAsyncH2dSlotBytes || !ensure_initialized() || g_tls_capturing) {
    return false;
  }
  auto& s = state();
  if (!s.has_pending.load(std::memory_order_acquire) || s.api->copy == nullptr) {
    return false;
  }

  // Resolve target Vulkan memory handle and byte offset inside s.allocs.
  const auto dst_addr = reinterpret_cast<std::uintptr_t>(dst_mapped);
  const auto dst_end = dst_addr + bytes;
  mf_backend_memory_v1 dst_mem = 0U;
  std::uint64_t dst_off = 0U;
  {
    std::shared_lock lock(s.alloc_mu);
    const auto it = std::upper_bound(
        s.allocs.begin(), s.allocs.end(), dst_addr,
        [](std::uintptr_t a, const AllocRecord& r) { return a < r.host_begin; });
    if (it != s.allocs.begin()) {
      const auto& r = *(it - 1);
      if (dst_addr >= r.host_begin && dst_end <= r.host_end && r.mem != 0U) {
        dst_mem = r.mem;
        dst_off = static_cast<std::uint64_t>(dst_addr - r.host_begin);
      }
    }
  }
  if (dst_mem == 0U) {
    return false;
  }

  std::lock_guard lock(s.async_h2d_mu);
  if (s.async_h2d_ring_mem == 0U || s.async_h2d_ring_cpu == nullptr) {
    const std::size_t ring_bytes =
        VkDirectState::kAsyncH2dRingSlots * VkDirectState::kAsyncH2dSlotBytes;
    mf_backend_memory_v1 ring_mem = 0U;
    mf_backend_status_v1 rst = MF_BACKEND_UNSUPPORTED;
    if (s.uni_ext->allocate_host_cached != nullptr) {
      rst = s.uni_ext->allocate_host_cached(s.instance, s.context, ring_bytes, 4096ULL, &ring_mem);
    }
    if (rst != MF_BACKEND_SUCCESS || ring_mem == 0U) {
      rst = s.api->allocate_memory(s.instance, s.context, ring_bytes, 4096ULL, &ring_mem);
    }
    if (rst != MF_BACKEND_SUCCESS || ring_mem == 0U) {
      return false;
    }
    void* ring_ptr = nullptr;
    std::uint64_t ring_va = 0U;
    if (s.uni_ext->get_memory_info(s.instance, ring_mem, &ring_ptr, &ring_va) !=
            MF_BACKEND_SUCCESS ||
        ring_ptr == nullptr) {
      s.api->free_memory(s.instance, ring_mem);
      return false;
    }
    s.async_h2d_ring_mem = ring_mem;
    s.async_h2d_ring_cpu = static_cast<std::uint8_t*>(ring_ptr);
    s.async_h2d_ring_cursor = 0U;
    if (s.api->create_event != nullptr) {
      for (auto& ev : s.async_h2d_ring_events) {
        (void)s.api->create_event(s.instance, s.context, &ev);
      }
    }
  }

  const std::uint32_t slot = s.async_h2d_ring_cursor;
  s.async_h2d_ring_cursor = (slot + 1U) % VkDirectState::kAsyncH2dRingSlots;
  const mf_backend_event_v1 slot_ev = s.async_h2d_ring_events[slot];
  if (slot_ev != 0U && s.api->query_event != nullptr && s.api->wait_event != nullptr) {
    std::uint32_t complete = 1U;
    if (s.api->query_event(s.instance, slot_ev, &complete) == MF_BACKEND_SUCCESS &&
        complete == 0U) {
      (void)s.api->wait_event(s.instance, slot_ev, kSyncTimeoutNs);
    }
  }

  const std::size_t slot_off = static_cast<std::size_t>(slot) * VkDirectState::kAsyncH2dSlotBytes;
  std::memcpy(s.async_h2d_ring_cpu + slot_off, src_host, bytes);

  mf_backend_copy_v1 cp{};
  cp.struct_size = sizeof(cp);
  cp.source = s.async_h2d_ring_mem;
  cp.destination = dst_mem;
  cp.source_offset = slot_off;
  cp.destination_offset = dst_off;
  cp.byte_count = bytes;
  cp.flags = 0U;
  if (s.api->copy(s.instance, s.queue, &cp, slot_ev) != MF_BACKEND_SUCCESS) {
    return false;
  }
  s.has_pending.store(true, std::memory_order_release);
  return true;
}

uint64_t mf_vk_event_create(void) {
  if (!ensure_initialized()) {
    return 0U;
  }
  auto& s = state();
  if (s.api->create_event == nullptr) {
    return 0U;
  }
  mf_backend_event_v1 ev = 0U;
  if (s.api->create_event(s.instance, s.context, &ev) != MF_BACKEND_SUCCESS) {
    return 0U;
  }
  return ev;
}

void mf_vk_event_destroy(uint64_t event_handle) {
  if (event_handle == 0U) {
    return;
  }
  auto& s = state();
  if (s.initialized.load(std::memory_order_acquire) && s.api != nullptr &&
      s.api->destroy_event != nullptr) {
    s.api->destroy_event(s.instance, event_handle);
  }
}

bool mf_vk_event_record(uint64_t event_handle) {
  if (event_handle == 0U || !ensure_initialized()) {
    return false;
  }
  auto& s = state();
  if (s.api->copy == nullptr) {
    return false;
  }
  {
    std::lock_guard lock(s.event_marker_mu);
    if (s.event_marker_mem == 0U) {
      mf_backend_memory_v1 mem = 0U;
      if (s.api->allocate_memory(s.instance, s.context, 64U, 64U, &mem) != MF_BACKEND_SUCCESS ||
          mem == 0U) {
        return false;
      }
      s.event_marker_mem = mem;
    }
  }
  // Record an ordered 4-byte non-overlapping copy on the active queue to bind event_handle
  // to the exact current timeline point without stalling the CPU.
  mf_backend_copy_v1 cp{};
  cp.struct_size = sizeof(cp);
  cp.source = s.event_marker_mem;
  cp.destination = s.event_marker_mem;
  cp.source_offset = 0U;
  cp.destination_offset = 4U;
  cp.byte_count = 4U;
  cp.flags = 0U;
  if (s.api->copy(s.instance, s.queue, &cp, event_handle) != MF_BACKEND_SUCCESS) {
    return false;
  }
  if (s.uni_ext != nullptr && s.uni_ext->flush_queue != nullptr && !g_tls_capturing) {
    (void)s.uni_ext->flush_queue(s.instance, s.queue);
  }
  s.has_pending.store(true, std::memory_order_release);
  return true;
}

bool mf_vk_direct_gemm_f16_coopmat_strided(uint64_t a_va, uint64_t b_va, uint64_t d_va,
                                           uint32_t m, uint32_t n, uint32_t k,
                                           uint32_t ld_a, uint32_t ld_d, uint32_t col_offset,
                                           float alpha, uint32_t flags) {
  if (!a_va || !b_va || !d_va || !m || !n || !k || !ensure_initialized() || !state().coopmat_fp16) {
    return false;
  }
  struct alignas(8) PcGemmCoopMatFp16 {
    std::uint64_t a_addr, b_addr, d_addr;
    std::uint32_t M, N, K;
    float alpha;
    std::uint32_t ld_d, col_offset, ld_a, mode_flags;
  };
  static_assert(sizeof(PcGemmCoopMatFp16) == 56U);
  PcGemmCoopMatFp16 pc{};
  pc.a_addr = a_va;
  pc.b_addr = b_va;
  pc.d_addr = d_va;
  pc.M = m;
  pc.N = n;
  pc.K = k;
  pc.alpha = alpha;
  pc.ld_d = (ld_d != 0U) ? ld_d : n;
  pc.col_offset = col_offset;
  pc.ld_a = (ld_a != 0U) ? ld_a : k;
  pc.mode_flags = ((flags & 2U) != 0U) ? 1U : 0U;
  const bool no_barrier = (flags & 1U) != 0U;
  return submit_shader(SH_GEMM_COOPMAT_FP16, &pc, sizeof(pc), div_ceil(n, 128U), div_ceil(m, 64U),
                       1U, no_barrier, false);
}

bool mf_vk_direct_gemm_f16_coopmat_ex(uint64_t a_va, uint64_t b_va, uint64_t d_va,
                                      uint32_t m, uint32_t n, uint32_t k,
                                      uint32_t ld_d, uint32_t col_offset,
                                      float alpha, uint32_t flags) {
  return mf_vk_direct_gemm_f16_coopmat_strided(a_va, b_va, d_va, m, n, k, k, ld_d, col_offset,
                                               alpha, flags);
}

bool mf_vk_event_wait_queue(uint64_t event_handle) {
  if (event_handle == 0U || !ensure_initialized()) {
    return false;
  }
  auto& s = state();
  if (s.uni_ext != nullptr && s.uni_ext->queue_wait_event != nullptr) {
    return s.uni_ext->queue_wait_event(s.instance, s.queue, event_handle) == MF_BACKEND_SUCCESS;
  }
  return mf_vk_event_synchronize(event_handle);
}

bool mf_vk_event_synchronize(uint64_t event_handle) {
  if (event_handle == 0U || !ensure_initialized()) {
    return false;
  }
  auto& s = state();
  if (s.api->wait_event == nullptr) {
    return mf_vk_queue_flush();
  }
  if (s.uni_ext != nullptr && s.uni_ext->flush_queue != nullptr && !g_tls_capturing) {
    (void)s.uni_ext->flush_queue(s.instance, s.queue);
  }
  const std::uint64_t t0 = now_ns();
  const mf_backend_status_v1 st = s.api->wait_event(s.instance, event_handle, kSyncTimeoutNs);
  s.wait_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
  return st == MF_BACKEND_SUCCESS;
}

uint64_t mf_vk_queue_queued(void) {
  return state().queued_count.load(std::memory_order_relaxed);
}

uint64_t mf_vk_queue_flushes(void) {
  return state().flush_count.load(std::memory_order_relaxed);
}

double mf_vk_queue_wait_seconds(void) {
  return static_cast<double>(state().wait_ns.load(std::memory_order_relaxed)) * 1e-9;
}

uint64_t mf_vk_measurement_start(void) {
  return now_ns();
}

void mf_vk_measurement_transfer(uint64_t started) {
  state().transfer_ns.fetch_add(now_ns() - started, std::memory_order_relaxed);
}

bool mf_compute_vk_weights_are_w4(void) {
  static int cached = -1;
  if (cached < 0) {
    const char* value = std::getenv("MF_METAFLUX_WEIGHTS");
    cached = (value != nullptr && std::strcmp(value, "w8") == 0) ? 0 : 1;
  }
  return cached == 1;
}

static inline std::size_t align_up_4k(std::size_t n) noexcept {
  return (n + 4095U) & ~std::size_t(4095U);
}

// 256 MiB DEVICE_LOCAL weight arena slab sub-allocator: collapses 197 per-tensor
// vkAllocateMemory/vkMapMemory ioctls & DRM GEM BO handles down to ~16 slabs
// (-92% BOs, contiguous 2 MiB GPUVM hugepage TLB residence, refcounted zero-leak free).
struct WeightSlab {
  void* host = nullptr;
  std::uint64_t va = 0U;
  std::size_t capacity = 0U;
  std::size_t used = 0U;
  std::uint64_t generation = 0U;
  std::uint32_t live_count = 0U;
};

struct WeightSlabPool {
  static constexpr std::size_t kSmallSlabBytes = 16ULL * 1024ULL * 1024ULL;
  static constexpr std::size_t kLargeSlabBytes = 256ULL * 1024ULL * 1024ULL;
  static constexpr std::size_t kMaxSuballocBytes = 128ULL * 1024ULL * 1024ULL;

  std::mutex mu;
  std::vector<WeightSlab> slabs;

  static bool enabled() noexcept {
    static const bool on = []() {
      const char* env = std::getenv("MF_METAFLUX_WEIGHT_SLAB");
      return !env || std::strcmp(env, "0") != 0;
    }();
    return on;
  }

  bool alloc(std::size_t bytes, std::uint64_t gen, void** out_host,
             std::uint64_t* out_va) noexcept {
    const std::size_t aligned = align_up_4k(bytes);
    if (!enabled() || aligned == 0U || aligned > kMaxSuballocBytes) {
      return mf_vk_direct_alloc_device(bytes, out_host, out_va) == 0;
    }
    std::lock_guard<std::mutex> lock(mu);
    // Drop stale slabs from an earlier Vulkan generation.
    for (std::size_t i = slabs.size(); i > 0U; --i) {
      if (slabs[i - 1U].generation != gen) {
        slabs.erase(slabs.begin() + static_cast<std::ptrdiff_t>(i - 1U));
      }
    }
    // Try bump-allocating from any existing slab with sufficient tail space (prefer newest).
    for (std::size_t i = slabs.size(); i > 0U; --i) {
      auto& sb = slabs[i - 1U];
      if (sb.capacity - sb.used >= aligned) {
        const std::size_t off = sb.used;
        sb.used += aligned;
        ++sb.live_count;
        *out_host = static_cast<char*>(sb.host) + off;
        *out_va = sb.va + static_cast<std::uint64_t>(off);
        return true;
      }
    }
    // Allocate a new backing slab (16 MiB for tiny unit tests, 256 MiB for LLM weights).
    const std::size_t cap =
        (aligned < (1ULL * 1024ULL * 1024ULL) && slabs.empty()) ? kSmallSlabBytes : kLargeSlabBytes;
    WeightSlab sb{};
    if (mf_vk_direct_alloc_device(cap, &sb.host, &sb.va) != 0) {
      // Fallback to an exact-sized dedicated BO if contiguous slab allocation fails.
      return mf_vk_direct_alloc_device(bytes, out_host, out_va) == 0;
    }
    sb.capacity = cap;
    sb.used = aligned;
    sb.generation = gen;
    sb.live_count = 1U;
    *out_host = sb.host;
    *out_va = sb.va;
    slabs.push_back(sb);
    return true;
  }

  bool release(void* ptr, std::uint64_t gen) noexcept {
    if (!ptr) return false;
    void* free_host = nullptr;
    std::size_t free_cap = 0U;
    bool owned = false;
    {
      std::lock_guard<std::mutex> lock(mu);
      const auto addr = reinterpret_cast<std::uintptr_t>(ptr);
      for (std::size_t i = 0U; i < slabs.size(); ++i) {
        auto& sb = slabs[i];
        if (sb.generation != gen) continue;
        const auto base = reinterpret_cast<std::uintptr_t>(sb.host);
        if (addr >= base && addr < base + sb.capacity) {
          owned = true;
          if (sb.live_count > 0U) {
            --sb.live_count;
          }
          if (sb.live_count == 0U) {
            free_host = sb.host;
            free_cap = sb.capacity;
            slabs.erase(slabs.begin() + static_cast<std::ptrdiff_t>(i));
          }
          break;
        }
      }
    }
    if (free_host != nullptr) {
      (void)mf_vk_direct_free(free_host, free_cap);
    }
    return owned;
  }
};

static WeightSlabPool& weight_slab_pool() noexcept {
  static WeightSlabPool pool;
  return pool;
}

// Coalesce packed + scales (+ offsets) into ONE 4 KiB-aligned sub-allocation inside
// a 256 MiB WeightSlab (falls back to dedicated BO for > 128 MiB weights like lm_head).
static bool alloc_w4_coalesced(mf_compute_weight* w) noexcept {
  const std::size_t scales_off = align_up_4k(w->packed_bytes);
  const std::size_t total_bytes = scales_off + w->scales_bytes;
  if (!weight_slab_pool().alloc(total_bytes, w->generation, &w->packed_host, &w->packed_va)) {
    return false;
  }
  w->scales_host = static_cast<char*>(w->packed_host) + scales_off;
  w->scales_va = w->packed_va + static_cast<std::uint64_t>(scales_off);
  return true;
}

static bool alloc_affine_coalesced(mf_compute_affine_weight* w, bool has_offsets) noexcept {
  const std::size_t scales_off = align_up_4k(w->packed_bytes);
  const std::size_t offsets_off =
      has_offsets ? align_up_4k(scales_off + w->group_bytes) : 0U;
  const std::size_t total_bytes =
      has_offsets ? (offsets_off + w->offset_bytes) : (scales_off + w->group_bytes);
  if (!weight_slab_pool().alloc(total_bytes, w->generation, &w->packed_host, &w->packed_va)) {
    return false;
  }
  w->scales_host = static_cast<char*>(w->packed_host) + scales_off;
  w->scales_va = w->packed_va + static_cast<std::uint64_t>(scales_off);
  if (has_offsets) {
    w->offsets_host = static_cast<char*>(w->packed_host) + offsets_off;
    w->offsets_va = w->packed_va + static_cast<std::uint64_t>(offsets_off);
  }
  return true;
}

bool mf_compute_vk_pack_weight(const void* source, size_t row_stride, uint32_t k, uint32_t n,
                               mf_compute_decode_row decode, mf_compute_weight* weight) {
  if (!weight || !source || !decode || !k || (k % 64U) != 0U || !n || (n % 128U) != 0U ||
      n > 262144U) {
    return false;
  }
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return false;
  std::memset(weight, 0, sizeof(*weight));
  weight->generation = gen;
  weight->k = k;
  weight->n = n;
  weight->w4 = mf_compute_vk_weights_are_w4();
  weight->packed_bytes = static_cast<std::size_t>(k / (weight->w4 ? 8U : 4U)) * n * sizeof(std::uint32_t);
  weight->scales_bytes = static_cast<std::size_t>(k / 32U) * n * sizeof(std::uint16_t);
  if (!alloc_w4_coalesced(weight)) {
    return false;
  }

  auto& pool = weight_pack_pool();
  std::uint32_t n_threads = (n >= 512U && k >= 512U) ? pool.max_threads() : 1U;
  const std::uint32_t cols_per = ((n / n_threads) + 31U) & ~31U;
  if (cols_per == 0U) n_threads = 1U;
  std::array<PackWeightTask, PackThreadPool::kMaxThreads> tasks{};
  std::array<void*, PackThreadPool::kMaxThreads> arg_ptrs{};
  std::uint32_t active = 0U;
  for (std::uint32_t t = 0U; t < n_threads; ++t) {
    const std::uint32_t cb = t * cols_per;
    if (cb >= n) break;
    const std::uint32_t ce = (t + 1U == n_threads || cb + cols_per > n) ? n : (cb + cols_per);
    tasks[active] = PackWeightTask{
        static_cast<const char*>(source), row_stride, k, n, cb, ce, weight->w4, decode,
        static_cast<std::uint32_t*>(weight->packed_host),
        static_cast<std::uint16_t*>(weight->scales_host), false};
    arg_ptrs[active] = &tasks[active];
    ++active;
  }
  pool.dispatch(active, pack_weight_worker, arg_ptrs.data());
  for (std::uint32_t t = 0U; t < active; ++t) {
    if (!tasks[t].ok) {
      mf_compute_vk_release_weight(weight);
      return false;
    }
  }
  return true;
}

static bool gpu_pack_enabled() noexcept {
  static const bool enabled = []() {
    const char* env = std::getenv("MF_METAFLUX_GPU_PACK");
    return !env || std::strcmp(env, "0") != 0;
  }();
  return enabled;
}

bool mf_compute_vk_pack_weight_gpu(uint32_t src_format, uint64_t src_va, size_t row_stride,
                                   uint32_t k, uint32_t n, mf_compute_weight* weight) {
  if (!gpu_pack_enabled() || g_tls_capturing || !weight || !src_va || !k || (k % 256U) != 0U ||
      !n || (n % 128U) != 0U || n > 262144U || !mf_compute_vk_weights_are_w4()) {
    return false;
  }
  ShaderId sh = SH_COUNT;
  std::size_t min_stride = 0U;
  if (src_format == MF_VK_PACK_SRC_Q4_K) {
    if (((src_va | row_stride) & 3ULL) != 0ULL) return false;
    min_stride = static_cast<std::size_t>(k / 256U) * 144U;
    sh = SH_PACK_Q4K_W4;
  } else if (src_format == MF_VK_PACK_SRC_Q6_K) {
    if (((src_va | row_stride) & 1ULL) != 0ULL) return false;
    min_stride = static_cast<std::size_t>(k / 256U) * 210U;
    sh = SH_PACK_Q6K_W4;
  } else {
    return false;
  }
  if (row_stride < min_stride) return false;
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return false;
  std::memset(weight, 0, sizeof(*weight));
  weight->generation = gen;
  weight->k = k;
  weight->n = n;
  weight->w4 = true;
  weight->packed_bytes = static_cast<std::size_t>(k / 8U) * n * sizeof(std::uint32_t);
  weight->scales_bytes = static_cast<std::size_t>(k / 32U) * n * sizeof(std::uint16_t);
  if (!alloc_w4_coalesced(weight)) {
    return false;
  }
  PcPackWeights pc{};
  pc.packed_addr = weight->packed_va;
  pc.scales_addr = weight->scales_va;
  pc.offsets_addr = 0U;
  pc.src_addr = src_va;
  pc.row_stride = static_cast<std::uint64_t>(row_stride);
  pc.k = k;
  pc.n = n;
  const bool ok = submit_shader(sh, &pc, sizeof(pc), div_ceil(n, 32U), k / 256U, 1U, false,
                                !g_tls_graph_async);
  if (!ok) {
    mf_compute_vk_release_weight(weight);
    return false;
  }
  return true;
}

void mf_compute_vk_release_weight(mf_compute_weight* weight) {
  if (!weight) return;
  const std::uint64_t gen = mf_vk_direct_generation();
  if (weight->generation == gen) {
    const auto base = reinterpret_cast<std::uintptr_t>(weight->packed_host);
    const std::size_t scales_off = align_up_4k(weight->packed_bytes);
    const bool coalesced =
        weight->packed_host != nullptr &&
        reinterpret_cast<std::uintptr_t>(weight->scales_host) == base + scales_off;
    if (weight->packed_host && !weight_slab_pool().release(weight->packed_host, gen)) {
      (void)mf_vk_direct_free(weight->packed_host, weight->packed_bytes);
    }
    if (!coalesced && weight->scales_host) {
      (void)mf_vk_direct_free(weight->scales_host, weight->scales_bytes);
    }
  }
  std::memset(weight, 0, sizeof(*weight));
}

void mf_compute_vk_release_affine(mf_compute_affine_weight* w) {
  if (!w) return;
  const std::uint64_t gen = mf_vk_direct_generation();
  if (w->generation == gen) {
    const auto base = reinterpret_cast<std::uintptr_t>(w->packed_host);
    const std::size_t scales_off = align_up_4k(w->packed_bytes);
    const std::size_t offsets_off = align_up_4k(scales_off + w->group_bytes);
    const bool scales_inline =
        w->packed_host != nullptr &&
        reinterpret_cast<std::uintptr_t>(w->scales_host) == base + scales_off;
    const bool offsets_inline =
        w->packed_host != nullptr &&
        reinterpret_cast<std::uintptr_t>(w->offsets_host) == base + offsets_off;
    if (w->packed_host && !weight_slab_pool().release(w->packed_host, gen)) {
      (void)mf_vk_direct_free(w->packed_host, w->packed_bytes);
    }
    if (!scales_inline && w->scales_host) (void)mf_vk_direct_free(w->scales_host, w->group_bytes);
    if (!offsets_inline && w->offsets_host) {
      (void)mf_vk_direct_free(w->offsets_host, w->offset_bytes ? w->offset_bytes : w->group_bytes);
    }
  }
  std::memset(w, 0, sizeof(*w));
}

bool mf_compute_vk_pack_affine(const void* src, size_t stride, uint32_t k, uint32_t n, bool offsets,
                               mf_compute_decode_affine_row decode, mf_compute_affine_weight* w) {
  if (!src || !w || !decode || !k || (k % 256U) != 0U || !n || (n % 4U) != 0U || n > 262144U) {
    return false;
  }
  std::memset(w, 0, sizeof(*w));
  w->generation = mf_vk_direct_generation();
  if (!w->generation) return false;
  w->k = k;
  w->n = n;
  w->packed_bytes = static_cast<std::size_t>(k) * n;
  w->group_bytes = static_cast<std::size_t>(k / 16U) * n * sizeof(float);
  w->offset_bytes = offsets ? w->group_bytes : 0U;
  if (!alloc_affine_coalesced(w, offsets)) {
    return false;
  }
  if (!run_affine_pack(APACK_I8, src, stride, k, n, offsets, decode, nullptr, w)) {
    mf_compute_vk_release_affine(w);
    return false;
  }
  return true;
}

bool mf_compute_vk_pack_affine_u4(const void* src, size_t stride, uint32_t k, uint32_t n,
                                  bool offsets, mf_compute_decode_affine_row decode,
                                  mf_compute_affine_weight* w) {
  if (!src || !w || !decode || !k || (k % 256U) != 0U || !n || (n % 4U) != 0U || n > 262144U) {
    return false;
  }
  std::memset(w, 0, sizeof(*w));
  w->generation = mf_vk_direct_generation();
  if (!w->generation) return false;
  w->k = k;
  w->n = n;
  w->packed_bytes = static_cast<std::size_t>(k / 8U) * n * sizeof(std::uint32_t);
  w->group_bytes = static_cast<std::size_t>(k / 32U) * n * sizeof(float);
  w->offset_bytes = offsets ? w->group_bytes : 0U;
  if (!alloc_affine_coalesced(w, offsets)) {
    return false;
  }
  if (!run_affine_pack(APACK_U4, src, stride, k, n, offsets, decode, nullptr, w)) {
    mf_compute_vk_release_affine(w);
    return false;
  }
  return true;
}

bool mf_compute_vk_pack_affine_i6(const void* src, size_t stride, uint32_t k, uint32_t n,
                                  mf_compute_decode_affine_row decode,
                                  mf_compute_affine_weight* w) {
  if (!src || !w || !decode || !k || (k % 256U) != 0U || !n || (n % 4U) != 0U || n > 262144U) {
    return false;
  }
  std::memset(w, 0, sizeof(*w));
  w->generation = mf_vk_direct_generation();
  if (!w->generation) return false;
  w->k = k;
  w->n = n;
  w->packed_bytes = static_cast<std::size_t>(k / 16U) * 3U * n * sizeof(std::uint32_t);
  w->group_bytes = static_cast<std::size_t>(k / 16U) * n * sizeof(float);
  if (!alloc_affine_coalesced(w, false)) {
    return false;
  }
  if (!run_affine_pack(APACK_I6, src, stride, k, n, false, decode, nullptr, w)) {
    mf_compute_vk_release_affine(w);
    return false;
  }
  return true;
}

bool mf_compute_vk_pack_affine_i6_block256(const void* src, size_t stride, uint32_t k, uint32_t n,
                                           mf_compute_decode_i6_block256_row decode,
                                           mf_compute_affine_weight* w) {
  if (!src || !w || !decode || !k || (k % 256U) != 0U || !n || (n % 4U) != 0U || n > 262144U) {
    return false;
  }
  std::memset(w, 0, sizeof(*w));
  w->generation = mf_vk_direct_generation();
  if (!w->generation) return false;
  w->k = k;
  w->n = n;
  w->packed_bytes = static_cast<std::size_t>(k / 16U) * 3U * n * sizeof(std::uint32_t);
  w->group_bytes = static_cast<std::size_t>(k / 16U) * n;
  w->offset_bytes = static_cast<std::size_t>(k / 256U) * n * sizeof(std::uint16_t);
  if (!alloc_affine_coalesced(w, true)) {
    return false;
  }
  if (!run_affine_pack(APACK_I6_BLOCK256, src, stride, k, n, true, nullptr, decode, w)) {
    mf_compute_vk_release_affine(w);
    return false;
  }
  return true;
}

bool mf_compute_vk_pack_affine_u4_gpu(uint64_t src_va, size_t stride, uint32_t k, uint32_t n,
                                      mf_compute_affine_weight* w) {
  if (!gpu_pack_enabled() || g_tls_capturing || !src_va || !w || !k || (k % 256U) != 0U ||
      !n || (n % 4U) != 0U || n > 262144U) {
    return false;
  }
  if (((src_va | stride) & 3ULL) != 0ULL || stride < static_cast<std::size_t>(k / 256U) * 144U) {
    return false;
  }
  std::memset(w, 0, sizeof(*w));
  w->generation = mf_vk_direct_generation();
  if (!w->generation) return false;
  w->k = k;
  w->n = n;
  w->packed_bytes = static_cast<std::size_t>(k / 8U) * n * sizeof(std::uint32_t);
  w->group_bytes = static_cast<std::size_t>(k / 32U) * n * sizeof(float);
  w->offset_bytes = w->group_bytes;
  if (!alloc_affine_coalesced(w, true)) {
    return false;
  }
  PcPackWeights pc{};
  pc.packed_addr = w->packed_va;
  pc.scales_addr = w->scales_va;
  pc.offsets_addr = w->offsets_va;
  pc.src_addr = src_va;
  pc.row_stride = static_cast<std::uint64_t>(stride);
  pc.k = k;
  pc.n = n;
  const bool ok = submit_shader(SH_PACK_Q4K_AFFINE_U4, &pc, sizeof(pc), div_ceil(n, 32U), k / 256U,
                                1U, false, !g_tls_graph_async);
  if (!ok) {
    mf_compute_vk_release_affine(w);
    return false;
  }
  return true;
}

bool mf_compute_vk_pack_affine_i6_block256_gpu(uint64_t src_va, size_t stride, uint32_t k,
                                               uint32_t n, mf_compute_affine_weight* w) {
  if (!gpu_pack_enabled() || g_tls_capturing || !src_va || !w || !k || (k % 256U) != 0U ||
      !n || (n % 4U) != 0U || n > 262144U) {
    return false;
  }
  if (((src_va | stride) & 1ULL) != 0ULL || stride < static_cast<std::size_t>(k / 256U) * 210U) {
    return false;
  }
  std::memset(w, 0, sizeof(*w));
  w->generation = mf_vk_direct_generation();
  if (!w->generation) return false;
  w->k = k;
  w->n = n;
  w->packed_bytes = static_cast<std::size_t>(k / 16U) * 3U * n * sizeof(std::uint32_t);
  w->group_bytes = static_cast<std::size_t>(k / 16U) * n;
  w->offset_bytes = static_cast<std::size_t>(k / 256U) * n * sizeof(std::uint16_t);
  if (!alloc_affine_coalesced(w, true)) {
    return false;
  }
  PcPackWeights pc{};
  pc.packed_addr = w->packed_va;
  pc.scales_addr = w->scales_va;
  pc.offsets_addr = w->offsets_va;
  pc.src_addr = src_va;
  pc.row_stride = static_cast<std::uint64_t>(stride);
  pc.k = k;
  pc.n = n;
  const bool ok = submit_shader(SH_PACK_Q6K_AFFINE_I6B, &pc, sizeof(pc), div_ceil(n, 32U), k / 256U,
                                1U, false, !g_tls_graph_async);
  if (!ok) {
    mf_compute_vk_release_affine(w);
    return false;
  }
  return true;
}

const void* mf_compute_vk_activation_scratch(size_t* capacity) {
  if (capacity != nullptr) {
    *capacity = g_mm_tls.a_cap;
  }
  return g_mm_tls.a_cpu;
}

uint64_t mf_compute_vk_activation_scratch_va(void) {
  return g_mm_tls.a_va;
}

bool mf_compute_vk_reserve_activation_f16(uint32_t m, uint32_t k, uint64_t* out_f16_va) {
  if (!m || !k || !out_f16_va || m > (UINT32_MAX - 1023U) / k) return false;
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen) return false;
  bind_matmul_scratch_gen(gen);
  const std::size_t bytes = static_cast<std::size_t>(m) * k * sizeof(std::uint16_t);
  if (!ensure_scratch(&g_mm_tls.a_cpu, &g_mm_tls.a_va, &g_mm_tls.a_cap, bytes)) return false;
  g_mm_tls.saved_version = 0U;
  g_mm_tls.saved_cast_valid = false;
  g_mm_tls.saved_out_count = 0U;
  g_mm_tls.partials_slot = 0U;
  g_mm_tls.partials_slot_stride = 0U;
  *out_f16_va = g_mm_tls.a_va;
  return true;
}

void mf_compute_vk_commit_activation_f16(uint64_t source_va, uint64_t version, uint32_t m,
                                         uint32_t k) {
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen || !version || !source_va) return;
  g_mm_tls.saved_version = version;
  g_mm_tls.saved_gen = gen;
  g_mm_tls.saved_source = source_va;
  g_mm_tls.saved_m = m;
  g_mm_tls.saved_k = k;
  g_mm_tls.saved_cast_valid = true;
  g_mm_tls.saved_out_count = 0U;
  g_mm_tls.partials_slot = 0U;
  g_mm_tls.partials_slot_stride = 0U;
}

bool mf_compute_vk_lookup_activation_f16(uint64_t source_va, uint64_t version, uint32_t m,
                                         uint32_t k, uint64_t* out_f16_va) {
  if (!out_f16_va || source_va == 0U || version == 0U) {
    return false;
  }
  const std::uint64_t gen = mf_vk_direct_generation();
  if (!gen || g_mm_tls.scratch_gen != gen || !g_mm_tls.saved_cast_valid ||
      g_mm_tls.saved_gen != gen || g_mm_tls.saved_source != source_va ||
      g_mm_tls.saved_version != version || g_mm_tls.saved_m != m || g_mm_tls.saved_k != k ||
      g_mm_tls.a_va == 0U) {
    return false;
  }
  *out_f16_va = g_mm_tls.a_va;
  return true;
}

mf_backend_status_v1 mf_compute_vk_execute(mf_compute_context* context,
                                           const mf_compute_call* call) {
  if (!context || !call || !context->generation ||
      context->generation != mf_vk_direct_generation()) {
    return MF_BACKEND_DEVICE_LOST;
  }
  if (call->argument_format == MF_COMPUTE_ARGUMENTS_DESCRIPTOR) {
    if (call->operation == MF_COMPUTE_GEMM) {
      if (call->argument_size != sizeof(mf_gemm_descriptor_t)) return MF_BACKEND_INVALID_ARGUMENT;
      const auto* desc = static_cast<const mf_gemm_descriptor_t*>(call->arguments);
      if (desc->quant_flags == MF_GEMM_QUANT_I8_AFFINE_GROUP16 ||
          desc->quant_flags == MF_GEMM_QUANT_U4_AFFINE_GROUP32 ||
          desc->quant_flags == MF_GEMM_QUANT_I6_AFFINE_GROUP16 ||
          desc->quant_flags == MF_GEMM_QUANT_I6_BLOCK256_GROUP16) {
        return dispatch_affine_gemm(context, desc);
      }
      return MF_BACKEND_UNSUPPORTED;
    }
    return MF_BACKEND_UNSUPPORTED;
  }
  if (call->argument_format != MF_COMPUTE_ARGUMENTS_NATIVE) {
    return MF_BACKEND_UNSUPPORTED;
  }

  bool ok = false;
  switch (call->operation) {
    case MF_COMPUTE_GEMM:
      if (call->argument_size == sizeof(mf_compute_dense_f32_matmul_request) &&
          call->result_size == 0U) {
        ok = dispatch_dense_f32_matmul(
            static_cast<const mf_compute_dense_f32_matmul_request*>(call->arguments));
        break;
      }
      if (call->argument_size == sizeof(mf_compute_dense_f32_matmul_kv_request) &&
          call->result_size == 0U) {
        ok = dispatch_dense_f32_matmul_kv(
            static_cast<const mf_compute_dense_f32_matmul_kv_request*>(call->arguments));
        break;
      }
      if (call->argument_size == sizeof(mf_compute_mul_mat_id_request) &&
          call->result_size == 0U) {
        ok = dispatch_mul_mat_id(
            static_cast<const mf_compute_mul_mat_id_request*>(call->arguments));
        break;
      }
      if (call->argument_size == sizeof(mf_compute_mul_mat_id_l2_request) &&
          call->result_size == 0U) {
        const auto* a = static_cast<const mf_compute_mul_mat_id_l2_request*>(call->arguments);
        ok = dispatch_mul_mat_id_l2(&a->base, a->as_l2, a->n_l2_experts);
        break;
      }
      if (call->result_size != sizeof(mf_compute_matmul_result)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      if (call->argument_size == sizeof(mf_compute_matmul_residual_norm_request)) {
        ok = dispatch_matmul_residual_norm(
            static_cast<const mf_compute_matmul_residual_norm_request*>(call->arguments),
            static_cast<mf_compute_matmul_result*>(call->result));
        break;
      }
      if (call->argument_size == sizeof(mf_compute_fused_matmul)) {
        const auto* a = static_cast<const mf_compute_fused_matmul*>(call->arguments);
        ok = dispatch_matmul_fused(&a->request, static_cast<mf_compute_matmul_result*>(call->result),
                                   a->input_version, a->bias_va);
        break;
      }
      if (call->argument_size == sizeof(mf_compute_versioned_matmul)) {
        const auto* a = static_cast<const mf_compute_versioned_matmul*>(call->arguments);
        ok = dispatch_matmul_fused(&a->request, static_cast<mf_compute_matmul_result*>(call->result),
                                   a->input_version, 0U);
        break;
      }
      if (call->argument_size != sizeof(mf_compute_matmul_request)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      ok = dispatch_matmul_fused(static_cast<const mf_compute_matmul_request*>(call->arguments),
                                 static_cast<mf_compute_matmul_result*>(call->result), 0U, 0U);
      break;

    case MF_COMPUTE_NORM:
      if (call->argument_size == sizeof(mf_compute_residual_norm_f16_request)) {
        const auto* r = static_cast<const mf_compute_residual_norm_f16_request*>(call->arguments);
        ok = dispatch_norm(&r->res.norm, r->y_f16, r->res.residual_in, r->res.residual_out);
        break;
      }
      if (call->argument_size == sizeof(mf_compute_residual_norm_request)) {
        const auto* r = static_cast<const mf_compute_residual_norm_request*>(call->arguments);
        ok = dispatch_norm(&r->norm, 0U, r->residual_in, r->residual_out);
        break;
      }
      if (call->argument_size == sizeof(mf_compute_norm_f16_request)) {
        const auto* r = static_cast<const mf_compute_norm_f16_request*>(call->arguments);
        ok = dispatch_norm(&r->norm, r->y_f16, 0U, 0U);
        break;
      }
      if (call->argument_size != sizeof(mf_compute_norm_request)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      ok = dispatch_norm(static_cast<const mf_compute_norm_request*>(call->arguments), 0U, 0U, 0U);
      break;

    case MF_COMPUTE_ADD:
    case MF_COMPUTE_MUL:
    case MF_COMPUTE_GLU: {
      if (call->operation == MF_COMPUTE_GLU &&
          call->argument_size == sizeof(mf_compute_glu_f16_request)) {
        const auto* r = static_cast<const mf_compute_glu_f16_request*>(call->arguments);
        ok = dispatch_binary(MF_COMPUTE_GLU_F32, &r->binary, r->c_f16);
        break;
      }
      if (call->argument_size != sizeof(mf_compute_binary_request)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      const mf_compute_binary_kind kind =
          (call->operation == MF_COMPUTE_ADD)
              ? MF_COMPUTE_ADD_F32
              : ((call->operation == MF_COMPUTE_MUL) ? MF_COMPUTE_MUL_F32 : MF_COMPUTE_GLU_F32);
      ok = dispatch_binary(kind, static_cast<const mf_compute_binary_request*>(call->arguments), 0U);
      break;
    }

    case MF_COMPUTE_ROPE:
      if (call->argument_size == sizeof(mf_compute_rope_gemm_f32_request)) {
        ok = dispatch_rope_gemm_f32_small(
            static_cast<const mf_compute_rope_gemm_f32_request*>(call->arguments));
        break;
      }
      if (call->argument_size == sizeof(mf_compute_rope_kv_yarn_request)) {
        const auto* y = static_cast<const mf_compute_rope_kv_yarn_request*>(call->arguments);
        ok = dispatch_rope_kv(&y->base, y->ext_factor, y->corr_low, y->corr_high);
        break;
      }
      if (call->argument_size == sizeof(mf_compute_rope_kv_request)) {
        ok = dispatch_rope_kv(static_cast<const mf_compute_rope_kv_request*>(call->arguments));
        break;
      }
      if (call->argument_size == sizeof(mf_compute_rope_yarn_request)) {
        const auto* y = static_cast<const mf_compute_rope_yarn_request*>(call->arguments);
        ok = dispatch_rope(&y->base, y->input_version, y->ext_factor, y->corr_low, y->corr_high);
        break;
      }
      if (call->argument_size == sizeof(mf_compute_versioned_rope)) {
        const auto* a = static_cast<const mf_compute_versioned_rope*>(call->arguments);
        ok = dispatch_rope(&a->request, a->input_version);
        break;
      }
      if (call->argument_size != sizeof(mf_compute_rope_request)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      ok = dispatch_rope(static_cast<const mf_compute_rope_request*>(call->arguments), 0U);
      break;

    case MF_COMPUTE_ATTENTION:
      if (call->argument_size == sizeof(mf_compute_attention_hadamard_request)) {
        const auto* hreq =
            static_cast<const mf_compute_attention_hadamard_request*>(call->arguments);
        if (!hreq || !hreq->had_addr || (hreq->had_addr & 15ULL) != 0ULL ||
            (hreq->had_dim != 64U && hreq->had_dim != 128U) ||
            hreq->batch.base.dv != 128U || hreq->batch.base.n_q == 0U ||
            (hreq->batch.base.n_q > 1U && hreq->had_dim != 64U) ||
            hreq->batch.n_streams == 0U) {
          ok = false;
          break;
        }
        const std::uint32_t had_flags = (hreq->had_dim == 64U) ? 4096U : 8192U;
        if (hreq->batch.n_streams > 1U) {
          ok = dispatch_attention_batch(&hreq->batch, hreq->had_addr, had_flags);
        } else {
          ok = dispatch_attention(&hreq->batch.base, hreq->batch.sinks, hreq->had_addr, had_flags);
        }
        break;
      }
      if (call->argument_size == sizeof(mf_compute_attention_batch_request)) {
        ok = dispatch_attention_batch(
            static_cast<const mf_compute_attention_batch_request*>(call->arguments));
        break;
      }
      if (call->argument_size == sizeof(mf_compute_attention_sinks_request)) {
        const auto* sreq = static_cast<const mf_compute_attention_sinks_request*>(call->arguments);
        ok = dispatch_attention(&sreq->base, sreq->sinks);
        break;
      }
      if (call->argument_size != sizeof(mf_compute_attention_request)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      ok = dispatch_attention(static_cast<const mf_compute_attention_request*>(call->arguments));
      break;

    case MF_COMPUTE_DIRECT_KV:
      if (call->argument_size == sizeof(mf_compute_get_rows_request)) {
        ok = dispatch_get_rows(static_cast<const mf_compute_get_rows_request*>(call->arguments));
        break;
      }
      if (call->argument_size != sizeof(mf_compute_kv_rows_request)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      ok = dispatch_kv_rows(static_cast<const mf_compute_kv_rows_request*>(call->arguments));
      break;

    case MF_COMPUTE_FFN:
      if (call->argument_size == sizeof(mf_compute_matmul_qkv_request) &&
          call->result_size == sizeof(mf_compute_matmul_result)) {
        ok = dispatch_matmul_qkv(
            static_cast<const mf_compute_matmul_qkv_request*>(call->arguments),
            static_cast<mf_compute_matmul_result*>(call->result));
        break;
      }
      if (call->argument_size == sizeof(mf_compute_ffn_affine_swiglu_request) &&
          call->result_size == sizeof(mf_compute_matmul_result)) {
        ok = dispatch_ffn_affine_swiglu(
            static_cast<const mf_compute_ffn_affine_swiglu_request*>(call->arguments),
            static_cast<mf_compute_matmul_result*>(call->result));
        break;
      }
      if (call->argument_size != sizeof(mf_compute_ffn_swiglu_request) ||
          call->result_size != sizeof(mf_compute_matmul_result)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      ok = dispatch_ffn_swiglu(static_cast<const mf_compute_ffn_swiglu_request*>(call->arguments),
                               static_cast<mf_compute_matmul_result*>(call->result));
      break;

    case MF_COMPUTE_FILL:
      if (call->argument_size == sizeof(mf_compute_pad_request)) {
        ok = dispatch_pad(static_cast<const mf_compute_pad_request*>(call->arguments));
        break;
      }
      if (call->argument_size != sizeof(mf_compute_fill_request)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      ok = dispatch_fill(static_cast<const mf_compute_fill_request*>(call->arguments));
      break;

    case MF_COMPUTE_REDUCE:
      if (call->argument_size == sizeof(mf_compute_top_k_request)) {
        ok = dispatch_top_k(static_cast<const mf_compute_top_k_request*>(call->arguments));
        break;
      }
      if (call->argument_size == sizeof(mf_compute_argsort_request)) {
        ok = dispatch_argsort(static_cast<const mf_compute_argsort_request*>(call->arguments));
        break;
      }
      if (call->argument_size != sizeof(mf_compute_argmax_request)) {
        return MF_BACKEND_INVALID_ARGUMENT;
      }
      ok = dispatch_argmax(static_cast<const mf_compute_argmax_request*>(call->arguments));
      break;

    default:
      return MF_BACKEND_UNSUPPORTED;
  }
  return ok ? MF_BACKEND_SUCCESS : MF_BACKEND_INTERNAL_ERROR;
}

mf_backend_status_v1 mf_compute_vk_invoke(mf_compute_context* context, uint32_t operation,
                                          const void* arguments, size_t argument_size,
                                          void* result, size_t result_size) {
  return mf_compute_vk_invoke_format(context, operation, MF_COMPUTE_ARGUMENTS_NATIVE, arguments,
                                     argument_size, result, result_size);
}

mf_backend_status_v1 mf_compute_vk_invoke_format(mf_compute_context* context, uint32_t operation,
                                                 uint32_t format, const void* arguments,
                                                 size_t argument_size, void* result,
                                                 size_t result_size) {
  mf_compute_call call{};
  call.struct_size = static_cast<std::uint32_t>(sizeof(call));
  call.operation = operation;
  call.argument_format = format;
  call.arguments = arguments;
  call.argument_size = argument_size;
  call.result = result;
  call.result_size = result_size;
  return mf_compute_vk_execute(context, &call);
}

} // extern "C"
