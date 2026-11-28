#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/backend/api.h"
#include "metaflux/compute/vulkan_uni/dispatcher.hpp"
#include "metaflux/operators/registry.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

void test_log(void*, std::uint32_t, const char*, std::uint64_t) {}

std::uint16_t float_to_fp16(float f) noexcept {
  std::uint32_t x = 0U;
  std::memcpy(&x, &f, sizeof(x));
  const std::uint32_t sign = (x >> 16U) & 0x8000U;
  const std::int32_t exp = static_cast<std::int32_t>((x >> 23U) & 0xFFU) - 127 + 15;
  std::uint32_t mant = x & 0x007FFFFFU;
  if (exp <= 0) {
    return static_cast<std::uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) |
                                    (mant >> 13U));
}

float fp16_to_float(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000U)) << 16U;
  const std::uint32_t exp = (h >> 10U) & 0x1FU;
  const std::uint32_t mant = h & 0x03FFU;
  std::uint32_t bits = 0U;
  if (exp == 0U) {
    bits = sign;
  } else if (exp == 31U) {
    bits = sign | 0x7F800000U | (mant << 13U);
  } else {
    bits = sign | ((exp + 127U - 15U) << 23U) | (mant << 13U);
  }
  float out = 0.0F;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

template <typename T>
mf_backend_memory_v1 upload_vec(const mf_backend_api_v1* api, mf_backend_instance_v1 inst,
                                mf_backend_context_v1 ctx, mf_backend_queue_v1 q,
                                const std::vector<T>& v) {
  mf_backend_memory_v1 mem = 0U;
  const std::uint64_t bytes = v.size() * sizeof(T);
  assert(api->allocate_memory(inst, ctx, bytes, 256U, &mem) == MF_BACKEND_SUCCESS);
  mf_backend_copy_v1 c{};
  c.struct_size = sizeof(c);
  c.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
  c.destination = mem;
  c.source = reinterpret_cast<std::uintptr_t>(v.data());
  c.byte_count = bytes;
  assert(api->copy(inst, q, &c, 0U) == MF_BACKEND_SUCCESS);
  return mem;
}

template <typename T>
std::vector<T> download_vec(const mf_backend_api_v1* api, mf_backend_instance_v1 inst,
                            mf_backend_queue_v1 q, mf_backend_memory_v1 mem, std::size_t count) {
  std::vector<T> out(count);
  mf_backend_copy_v1 c{};
  c.struct_size = sizeof(c);
  c.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  c.destination = reinterpret_cast<std::uintptr_t>(out.data());
  c.source = mem;
  c.byte_count = count * sizeof(T);
  assert(api->copy(inst, q, &c, 0U) == MF_BACKEND_SUCCESS);
  return out;
}

} // namespace

int main(int argc, char** argv) {
  assert(argc == 2);
  const char* plugin_path = argv[1];

  // Verify OperatorRegistry wiring
  metaflux::compute::vulkan_uni::register_vulkan_uni_operators();
  auto& reg = metaflux::operators::OperatorRegistry::instance();
  assert(reg.get_gemm(metaflux::operators::TargetBackend::Vulkan) != nullptr);
  assert(reg.get_flash_attention(metaflux::operators::TargetBackend::Vulkan) != nullptr);

  void* dl = dlopen(plugin_path, RTLD_NOW | RTLD_LOCAL);
  assert(dl != nullptr);
  auto entry = reinterpret_cast<mf_backend_get_api_v1_fn>(dlsym(dl, "mf_backend_get_api_v1"));
  assert(entry != nullptr);
  const mf_backend_api_v1* api = entry();
  assert(api != nullptr);

  mf_backend_host_api_v1 host{};
  host.abi_version = MF_BACKEND_ABI_VERSION_1;
  host.struct_size = sizeof(host);
  host.log = test_log;

  mf_backend_instance_v1 inst = 0U;
  assert(api->create_instance(&host, &inst) == MF_BACKEND_SUCCESS);

  std::uint32_t dev_count = 0U;
  assert(api->enumerate_devices(inst, &dev_count, nullptr) == MF_BACKEND_SUCCESS);
  if (dev_count == 0U) {
    std::printf("compute/targets/vulkan-uni operators: no Vulkan 1.3 HW GPU on host\n");
    api->destroy_instance(inst);
    dlclose(dl);
    return 0;
  }

  mf_backend_context_v1 ctx = 0U;
  mf_backend_queue_v1 q = 0U;
  assert(api->create_context(inst, 0U, &ctx) == MF_BACKEND_SUCCESS);
  assert(api->create_queue(inst, ctx, &q) == MF_BACKEND_SUCCESS);

  {
    metaflux::compute::vulkan_uni::VulkanUniDispatcher disp(api, inst, 0U, ctx, q);
    std::mt19937 rng(20261128U);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);

    // 1. elementwise_add_i32
    {
      constexpr std::uint32_t N = 4096U;
      std::vector<std::uint32_t> lhs(N), rhs(N), dst(N, 0U);
      for (std::uint32_t i = 0U; i < N; ++i) {
        lhs[i] = i * 3U + 11U;
        rhs[i] = i * 7U + 5U;
      }
      auto d_lhs = upload_vec(api, inst, ctx, q, lhs);
      auto d_rhs = upload_vec(api, inst, ctx, q, rhs);
      auto d_dst = upload_vec(api, inst, ctx, q, dst);
      assert(disp.elementwise_add_i32(d_dst, d_lhs, d_rhs, N) == MF_BACKEND_SUCCESS);
      assert(disp.synchronize() == MF_BACKEND_SUCCESS);
      auto out = download_vec<std::uint32_t>(api, inst, q, d_dst, N);
      for (std::uint32_t i = 0U; i < N; ++i) {
        assert(out[i] == lhs[i] + rhs[i]);
      }
      api->free_memory(inst, d_dst);
      api->free_memory(inst, d_rhs);
      api->free_memory(inst, d_lhs);
    }

    // 2. silu_mul_f32 (SwiGLU)
    {
      constexpr std::uint32_t N = 2048U;
      std::vector<float> gate(N), up(N), dst(N, 0.0F);
      for (std::uint32_t i = 0U; i < N; ++i) {
        gate[i] = dist(rng) * 3.0F;
        up[i] = dist(rng) * 2.0F;
      }
      auto d_g = upload_vec(api, inst, ctx, q, gate);
      auto d_u = upload_vec(api, inst, ctx, q, up);
      auto d_o = upload_vec(api, inst, ctx, q, dst);
      assert(disp.silu_mul_f32(d_o, d_g, d_u, N) == MF_BACKEND_SUCCESS);
      assert(disp.synchronize() == MF_BACKEND_SUCCESS);
      auto out = download_vec<float>(api, inst, q, d_o, N);
      float max_err = 0.0F;
      for (std::uint32_t i = 0U; i < N; ++i) {
        const float ref = (gate[i] / (1.0F + std::exp(-gate[i]))) * up[i];
        max_err = std::max(max_err, std::fabs(out[i] - ref));
      }
      assert(max_err < 1e-5F);
      api->free_memory(inst, d_o);
      api->free_memory(inst, d_u);
      api->free_memory(inst, d_g);
    }

    // 3. rmsnorm_f32
    {
      constexpr std::uint32_t rows = 8U, cols = 512U;
      constexpr float eps = 1e-5F;
      std::vector<float> x(rows * cols), w(cols), dst(rows * cols, 0.0F);
      for (auto& v : x) {
        v = dist(rng);
      }
      for (auto& v : w) {
        v = 0.5F + std::fabs(dist(rng));
      }
      auto d_x = upload_vec(api, inst, ctx, q, x);
      auto d_w = upload_vec(api, inst, ctx, q, w);
      auto d_o = upload_vec(api, inst, ctx, q, dst);
      assert(disp.rmsnorm_f32(d_o, d_x, d_w, rows, cols, eps) == MF_BACKEND_SUCCESS);
      assert(disp.synchronize() == MF_BACKEND_SUCCESS);
      auto out = download_vec<float>(api, inst, q, d_o, rows * cols);
      float max_err = 0.0F;
      for (std::uint32_t r = 0U; r < rows; ++r) {
        double ss = 0.0;
        for (std::uint32_t c = 0U; c < cols; ++c) {
          const double v = x[r * cols + c];
          ss += v * v;
        }
        const float inv = 1.0F / std::sqrt(static_cast<float>(ss / cols) + eps);
        for (std::uint32_t c = 0U; c < cols; ++c) {
          const float ref = x[r * cols + c] * inv * w[c];
          max_err = std::max(max_err, std::fabs(out[r * cols + c] - ref));
        }
      }
      assert(max_err < 1e-5F);
      api->free_memory(inst, d_o);
      api->free_memory(inst, d_w);
      api->free_memory(inst, d_x);
    }

    // 4. rope_f32
    {
      constexpr std::uint32_t seq = 8U, heads = 4U, hd = 64U, pos_off = 5U;
      constexpr float theta = 10000.0F;
      std::vector<float> src(seq * heads * hd), dst(seq * heads * hd, 0.0F);
      for (auto& v : src) {
        v = dist(rng);
      }
      auto d_s = upload_vec(api, inst, ctx, q, src);
      auto d_o = upload_vec(api, inst, ctx, q, dst);
      assert(disp.rope_f32(d_o, d_s, seq, heads, hd, pos_off, theta) == MF_BACKEND_SUCCESS);
      assert(disp.synchronize() == MF_BACKEND_SUCCESS);
      auto out = download_vec<float>(api, inst, q, d_o, src.size());
      float max_err = 0.0F;
      const std::uint32_t half = hd / 2U;
      for (std::uint32_t t = 0U; t < seq; ++t) {
        for (std::uint32_t h = 0U; h < heads; ++h) {
          const std::uint32_t base = (t * heads + h) * hd;
          for (std::uint32_t p = 0U; p < half; ++p) {
            const float angle =
                static_cast<float>(pos_off + t) *
                std::pow(theta, -2.0F * static_cast<float>(p) / static_cast<float>(hd));
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            const float r0 = src[base + p] * c - src[base + p + half] * s;
            const float r1 = src[base + p] * s + src[base + p + half] * c;
            max_err = std::max(max_err, std::fabs(out[base + p] - r0));
            max_err = std::max(max_err, std::fabs(out[base + p + half] - r1));
          }
        }
      }
      assert(max_err < 1e-4F);
      api->free_memory(inst, d_o);
      api->free_memory(inst, d_s);
    }

    // 5. gemm_tiled_f32 (both aligned 128x128x128 and unaligned 77x93x65)
    for (const auto [M, N, K] :
         std::vector<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>>{
             {128U, 128U, 128U}, {77U, 93U, 65U}}) {
      std::vector<float> A(M * K), B(K * N), D(M * N, 0.0F);
      for (auto& v : A) {
        v = dist(rng) * 0.5F;
      }
      for (auto& v : B) {
        v = dist(rng) * 0.5F;
      }
      const float alpha = 1.25F;
      auto d_a = upload_vec(api, inst, ctx, q, A);
      auto d_b = upload_vec(api, inst, ctx, q, B);
      auto d_d = upload_vec(api, inst, ctx, q, D);
      assert(disp.gemm_tiled_f32(d_a, d_b, d_d, M, N, K, alpha) == MF_BACKEND_SUCCESS);
      assert(disp.synchronize() == MF_BACKEND_SUCCESS);
      auto out = download_vec<float>(api, inst, q, d_d, M * N);
      float max_err = 0.0F;
      for (std::uint32_t i = 0U; i < M; ++i) {
        for (std::uint32_t j = 0U; j < N; ++j) {
          double acc = 0.0;
          for (std::uint32_t k = 0U; k < K; ++k) {
            acc += static_cast<double>(A[i * K + k]) * static_cast<double>(B[k * N + j]);
          }
          const float ref = static_cast<float>(acc * alpha);
          max_err = std::max(max_err, std::fabs(out[i * N + j] - ref));
        }
      }
      assert(max_err < 1e-3F);
      api->free_memory(inst, d_d);
      api->free_memory(inst, d_b);
      api->free_memory(inst, d_a);
    }

    // 6. gemm_coopmat_fp16 (hardware Wave32 WMMA / Tensor Cores!)
    if (disp.supports_coopmat_fp16()) {
      for (const auto [M, N, K] :
           std::vector<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>>{
               {128U, 128U, 128U}, {77U, 93U, 64U}}) {
        std::vector<std::uint16_t> A(M * K), B(K * N);
        std::vector<float> D(M * N, 0.0F);
        for (auto& v : A) {
          v = float_to_fp16(dist(rng) * 0.5F);
        }
        for (auto& v : B) {
          v = float_to_fp16(dist(rng) * 0.5F);
        }
        const float alpha = 1.0F;
        auto d_a = upload_vec(api, inst, ctx, q, A);
        auto d_b = upload_vec(api, inst, ctx, q, B);
        auto d_d = upload_vec(api, inst, ctx, q, D);
        assert(disp.gemm_coopmat_fp16(d_a, d_b, d_d, M, N, K, alpha) == MF_BACKEND_SUCCESS);
        assert(disp.synchronize() == MF_BACKEND_SUCCESS);
        auto out = download_vec<float>(api, inst, q, d_d, M * N);
        float max_err = 0.0F;
        for (std::uint32_t i = 0U; i < M; ++i) {
          for (std::uint32_t j = 0U; j < N; ++j) {
            double acc = 0.0;
            for (std::uint32_t k = 0U; k < K; ++k) {
              acc += static_cast<double>(fp16_to_float(A[i * K + k])) *
                     static_cast<double>(fp16_to_float(B[k * N + j]));
            }
            max_err = std::max(max_err, std::fabs(out[i * N + j] - static_cast<float>(acc)));
          }
        }
        std::printf("gemm_coopmat_fp16 (%ux%ux%u): max_abs_err=%.6f\n", M, N, K, max_err);
        assert(max_err < 1e-2F);
        api->free_memory(inst, d_d);
        api->free_memory(inst, d_b);
        api->free_memory(inst, d_a);
      }
    }

    // 7. gemv_w4_f32 (Wave32 LDS-shared quantized LLM decode GEMV)
    {
      constexpr std::uint32_t N = 256U, K = 1024U;
      const std::uint32_t num_groups = K / 32U;
      std::vector<std::uint32_t> W_q4(N * (K / 8U), 0U);
      std::vector<float> scales(N * num_groups), x(K), y(N, 0.0F);
      std::uniform_int_distribution<std::uint32_t> qdist(0U, 15U);
      for (auto& word : W_q4) {
        std::uint32_t packed = 0U;
        for (std::uint32_t b = 0U; b < 8U; ++b) {
          packed |= (qdist(rng) & 0xFU) << (b * 4U);
        }
        word = packed;
      }
      for (auto& s : scales) {
        s = 0.02F + std::fabs(dist(rng)) * 0.05F;
      }
      for (auto& v : x) {
        v = dist(rng);
      }
      auto d_w = upload_vec(api, inst, ctx, q, W_q4);
      auto d_s = upload_vec(api, inst, ctx, q, scales);
      auto d_x = upload_vec(api, inst, ctx, q, x);
      auto d_y = upload_vec(api, inst, ctx, q, y);
      assert(disp.gemv_w4_f32(d_w, d_s, d_x, d_y, N, K) == MF_BACKEND_SUCCESS);
      assert(disp.synchronize() == MF_BACKEND_SUCCESS);
      auto out = download_vec<float>(api, inst, q, d_y, N);
      float max_err = 0.0F;
      for (std::uint32_t r = 0U; r < N; ++r) {
        double acc = 0.0;
        for (std::uint32_t g = 0U; g < num_groups; ++g) {
          double gsum = 0.0;
          for (std::uint32_t widx = 0U; widx < 4U; ++widx) {
            const std::uint32_t word = W_q4[r * (K / 8U) + g * 4U + widx];
            for (std::uint32_t b = 0U; b < 8U; ++b) {
              const int qv = static_cast<int>((word >> (b * 4U)) & 0xFU) - 8;
              gsum += static_cast<double>(qv) * static_cast<double>(x[g * 32U + widx * 8U + b]);
            }
          }
          acc += gsum * static_cast<double>(scales[r * num_groups + g]);
        }
        max_err = std::max(max_err, std::fabs(out[r] - static_cast<float>(acc)));
      }
      std::printf("gemv_w4_f32 (%ux%u): max_abs_err=%.6f\n", N, K, max_err);
      assert(max_err < 1e-3F);

      // 7b. gemv_w4_f16s (FP16-scale 4.5-bit LLM decode GEMV)
      if ((disp.device_caps().capability_flags &
           (MF_VULKAN_UNI_CAP_STORAGE_16BIT | MF_VULKAN_UNI_CAP_FLOAT16)) ==
          (MF_VULKAN_UNI_CAP_STORAGE_16BIT | MF_VULKAN_UNI_CAP_FLOAT16)) {
        std::vector<std::uint16_t> scales16(scales.size());
        for (std::size_t i = 0U; i < scales.size(); ++i) {
          scales16[i] = float_to_fp16(scales[i]);
        }
        auto d_s16 = upload_vec(api, inst, ctx, q, scales16);
        assert(disp.gemv_w4_f16s(d_w, d_s16, d_x, d_y, N, K) == MF_BACKEND_SUCCESS);
        assert(disp.synchronize() == MF_BACKEND_SUCCESS);
        auto out16 = download_vec<float>(api, inst, q, d_y, N);
        float max_err16 = 0.0F;
        for (std::uint32_t r = 0U; r < N; ++r) {
          double acc = 0.0;
          for (std::uint32_t g = 0U; g < num_groups; ++g) {
            double gsum = 0.0;
            for (std::uint32_t widx = 0U; widx < 4U; ++widx) {
              const std::uint32_t word = W_q4[r * (K / 8U) + g * 4U + widx];
              for (std::uint32_t b = 0U; b < 8U; ++b) {
                const int qv = static_cast<int>((word >> (b * 4U)) & 0xFU) - 8;
                gsum += static_cast<double>(qv) * static_cast<double>(x[g * 32U + widx * 8U + b]);
              }
            }
            acc += gsum * static_cast<double>(fp16_to_float(scales16[r * num_groups + g]));
          }
          max_err16 = std::max(max_err16, std::fabs(out16[r] - static_cast<float>(acc)));
        }
        std::printf("gemv_w4_f16s (%ux%u): max_abs_err=%.6f\n", N, K, max_err16);
        assert(max_err16 < 1e-3F);
        api->free_memory(inst, d_s16);
      }

      api->free_memory(inst, d_y);
      api->free_memory(inst, d_x);
      api->free_memory(inst, d_s);
      api->free_memory(inst, d_w);
    }

    // 8. flash_attention_v2 (Causal GQA, D=64 and D=128)
    for (const std::uint32_t hd : {64U, 128U}) {
      constexpr std::uint32_t B = 2U, Hq = 8U, Hkv = 2U, Sq = 48U, Skv = 48U;
      const float scale = 1.0F / std::sqrt(static_cast<float>(hd));
      std::vector<float> Q(B * Hq * Sq * hd), K(B * Hkv * Skv * hd), V(B * Hkv * Skv * hd),
          O(B * Hq * Sq * hd, 0.0F);
      for (auto& v : Q) {
        v = dist(rng) * 0.5F;
      }
      for (auto& v : K) {
        v = dist(rng) * 0.5F;
      }
      for (auto& v : V) {
        v = dist(rng) * 0.5F;
      }
      auto d_q = upload_vec(api, inst, ctx, q, Q);
      auto d_k = upload_vec(api, inst, ctx, q, K);
      auto d_v = upload_vec(api, inst, ctx, q, V);
      auto d_o = upload_vec(api, inst, ctx, q, O);
      assert(disp.flash_attention_v2(d_q, d_k, d_v, d_o, B, Hq, Hkv, Sq, Skv, hd, scale, true) ==
             MF_BACKEND_SUCCESS);
      assert(disp.synchronize() == MF_BACKEND_SUCCESS);
      auto out = download_vec<float>(api, inst, q, d_o, O.size());

      float max_err = 0.0F;
      const std::uint32_t gqa = Hq / Hkv;
      for (std::uint32_t b = 0U; b < B; ++b) {
        for (std::uint32_t h = 0U; h < Hq; ++h) {
          const std::uint32_t kvh = h / gqa;
          for (std::uint32_t qi = 0U; qi < Sq; ++qi) {
            std::vector<double> scores(qi + 1U, 0.0);
            double mmax = -1e30;
            for (std::uint32_t ki = 0U; ki <= qi; ++ki) {
              double dot = 0.0;
              for (std::uint32_t d = 0U; d < hd; ++d) {
                const std::size_t q_off = ((b * Hq + h) * Sq + qi) * hd + d;
                const std::size_t k_off = ((b * Hkv + kvh) * Skv + ki) * hd + d;
                dot += static_cast<double>(Q[q_off]) * static_cast<double>(K[k_off]);
              }
              scores[ki] = dot * scale;
              mmax = std::max(mmax, scores[ki]);
            }
            double lsum = 0.0;
            for (auto& s : scores) {
              s = std::exp(s - mmax);
              lsum += s;
            }
            for (std::uint32_t d = 0U; d < hd; ++d) {
              double ref = 0.0;
              for (std::uint32_t ki = 0U; ki <= qi; ++ki) {
                const std::size_t v_off = ((b * Hkv + kvh) * Skv + ki) * hd + d;
                ref += (scores[ki] / lsum) * static_cast<double>(V[v_off]);
              }
              const std::size_t o_off = ((b * Hq + h) * Sq + qi) * hd + d;
              max_err = std::max(max_err, std::fabs(out[o_off] - static_cast<float>(ref)));
            }
          }
        }
      }
      std::printf("flash_attention_v2 (GQA %u/%u, S=%u, D=%u): max_abs_err=%.6f\n", Hq, Hkv, Sq, hd,
                  max_err);
      assert(max_err < 1e-4F);
      api->free_memory(inst, d_o);
      api->free_memory(inst, d_v);
      api->free_memory(inst, d_k);
      api->free_memory(inst, d_q);
    }

    // 9. flash_attention_v2_coopmat_fp16 (Hardware Matrix-Core Causal GQA, D=64 and D=128, aligned & unaligned!)
    if (disp.supports_coopmat_fp16()) {
      for (const auto [Sq, hd] :
           std::vector<std::pair<std::uint32_t, std::uint32_t>>{
               {48U, 64U}, {48U, 128U}, {96U, 128U}}) {
        constexpr std::uint32_t B = 2U, Hq = 8U, Hkv = 2U;
        const std::uint32_t Skv = Sq;
        const float scale = 1.0F / std::sqrt(static_cast<float>(hd));
        std::vector<std::uint16_t> Qf16(B * Hq * Sq * hd), Kf16(B * Hkv * Skv * hd),
            Vf16(B * Hkv * Skv * hd);
        std::vector<float> O(B * Hq * Sq * hd, 0.0F);
        for (auto& v : Qf16) {
          v = float_to_fp16(dist(rng) * 0.5F);
        }
        for (auto& v : Kf16) {
          v = float_to_fp16(dist(rng) * 0.5F);
        }
        for (auto& v : Vf16) {
          v = float_to_fp16(dist(rng) * 0.5F);
        }
        auto d_q = upload_vec(api, inst, ctx, q, Qf16);
        auto d_k = upload_vec(api, inst, ctx, q, Kf16);
        auto d_v = upload_vec(api, inst, ctx, q, Vf16);
        auto d_o = upload_vec(api, inst, ctx, q, O);
        assert(disp.flash_attention_v2_coopmat_fp16(d_q, d_k, d_v, d_o, B, Hq, Hkv, Sq, Skv, hd,
                                                    scale, true) == MF_BACKEND_SUCCESS);
        assert(disp.synchronize() == MF_BACKEND_SUCCESS);
        auto out = download_vec<float>(api, inst, q, d_o, O.size());

        float max_err = 0.0F;
        const std::uint32_t gqa = Hq / Hkv;
        for (std::uint32_t b = 0U; b < B; ++b) {
          for (std::uint32_t h = 0U; h < Hq; ++h) {
            const std::uint32_t kvh = h / gqa;
            for (std::uint32_t qi = 0U; qi < Sq; ++qi) {
              std::vector<double> scores(qi + 1U, 0.0);
              double mmax = -1e30;
              for (std::uint32_t ki = 0U; ki <= qi; ++ki) {
                double dot = 0.0;
                for (std::uint32_t d = 0U; d < hd; ++d) {
                  const std::size_t q_off = ((b * Hq + h) * Sq + qi) * hd + d;
                  const std::size_t k_off = ((b * Hkv + kvh) * Skv + ki) * hd + d;
                  dot += static_cast<double>(fp16_to_float(Qf16[q_off])) *
                         static_cast<double>(fp16_to_float(Kf16[k_off]));
                }
                scores[ki] = dot * scale;
                mmax = std::max(mmax, scores[ki]);
              }
              double lsum = 0.0;
              for (auto& s : scores) {
                s = std::exp(s - mmax);
                lsum += s;
              }
              for (std::uint32_t d = 0U; d < hd; ++d) {
                double ref = 0.0;
                for (std::uint32_t ki = 0U; ki <= qi; ++ki) {
                  const std::size_t v_off = ((b * Hkv + kvh) * Skv + ki) * hd + d;
                  ref += (scores[ki] / lsum) * static_cast<double>(fp16_to_float(Vf16[v_off]));
                }
                const std::size_t o_off = ((b * Hq + h) * Sq + qi) * hd + d;
                max_err = std::max(max_err, std::fabs(out[o_off] - static_cast<float>(ref)));
              }
            }
          }
        }
        std::printf("flash_attention_v2_coopmat_fp16 (GQA %u/%u, S=%u, D=%u): max_abs_err=%.6f\n",
                    Hq, Hkv, Sq, hd, max_err);
        assert(max_err < 3e-3F);
        api->free_memory(inst, d_o);
        api->free_memory(inst, d_v);
        api->free_memory(inst, d_k);
        api->free_memory(inst, d_q);
      }
    }
  }

  api->destroy_queue(inst, q);
  api->destroy_context(inst, ctx);
  api->destroy_instance(inst);
  dlclose(dl);
  std::printf("metaflux.compute.vulkan-uni.operators: ALL 9 OPERATORS PASSED\n");
  return 0;
}
