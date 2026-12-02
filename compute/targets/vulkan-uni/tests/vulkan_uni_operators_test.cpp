#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/backend/api.h"
#include "metaflux/compute/vulkan_uni/dispatcher.hpp"
#include "metaflux/operators/kv_block_allocator.hpp"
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

std::uint32_t ref_prob_to_fixed_u32(float p) noexcept {
  if (!(p > 0.0F)) return 0U;
  if (p >= 1.0F) return 0x7FFFFFFFU;
  return static_cast<std::uint32_t>(p * 2147483648.0F);
}

std::uint32_t ref_prob_to_fixed_u30(float p) noexcept {
  if (!(p > 0.0F)) return 0U;
  if (p >= 1.0F) return 0x3FFFFFFFU;
  return static_cast<std::uint32_t>(p * 1073741824.0F);
}

struct Uvec4Ref {
  std::uint32_t x, y, z, w;
};

Uvec4Ref ref_philox4x32_10(std::uint64_t seed, std::uint64_t seq, std::uint32_t ctr_hi,
                           std::uint32_t domain) noexcept {
  std::uint32_t k0 = static_cast<std::uint32_t>(seed & 0xFFFFFFFFULL);
  std::uint32_t k1 = static_cast<std::uint32_t>(seed >> 32U);
  std::uint32_t c0 = static_cast<std::uint32_t>(seq & 0xFFFFFFFFULL);
  std::uint32_t c1 = static_cast<std::uint32_t>(seq >> 32U);
  std::uint32_t c2 = ctr_hi;
  std::uint32_t c3 = domain;
  constexpr std::uint32_t kM0 = 0xD2511F53U;
  constexpr std::uint32_t kM1 = 0xCD9E8D57U;
  constexpr std::uint32_t kW0 = 0x9E3779B9U;
  constexpr std::uint32_t kW1 = 0xBB67AE85U;
  for (std::uint32_t r = 0U; r < 10U; ++r) {
    const std::uint64_t p0 = static_cast<std::uint64_t>(kM0) * static_cast<std::uint64_t>(c0);
    const std::uint64_t p1 = static_cast<std::uint64_t>(kM1) * static_cast<std::uint64_t>(c2);
    const std::uint32_t hi0 = static_cast<std::uint32_t>(p0 >> 32U);
    const std::uint32_t lo0 = static_cast<std::uint32_t>(p0 & 0xFFFFFFFFULL);
    const std::uint32_t hi1 = static_cast<std::uint32_t>(p1 >> 32U);
    const std::uint32_t lo1 = static_cast<std::uint32_t>(p1 & 0xFFFFFFFFULL);
    c0 = hi1 ^ c1 ^ k0;
    c1 = lo1;
    c2 = hi0 ^ c3 ^ k1;
    c3 = lo0;
    k0 += kW0;
    k1 += kW1;
  }
  return Uvec4Ref{c0, c1, c2, c3};
}

std::uint64_t ref_philox_randint_u64(std::uint64_t seed, std::uint64_t seq, std::uint32_t domain,
                                     std::uint64_t limit) noexcept {
  if (limit <= 1ULL) return 0ULL;
  const std::uint64_t cutoff = (0xFFFFFFFFFFFFFFFFULL / limit) * limit;
  for (std::uint32_t ctr = 0U; ctr < 64U; ++ctr) {
    const Uvec4Ref v = ref_philox4x32_10(seed, seq, ctr, domain);
    const std::uint64_t u0 = (static_cast<std::uint64_t>(v.y) << 32U) | static_cast<std::uint64_t>(v.x);
    if (u0 < cutoff) return u0 % limit;
    const std::uint64_t u1 = (static_cast<std::uint64_t>(v.w) << 32U) | static_cast<std::uint64_t>(v.z);
    if (u1 < cutoff) return u1 % limit;
  }
  const Uvec4Ref v = ref_philox4x32_10(seed, seq, 64U, domain);
  return ((static_cast<std::uint64_t>(v.y) << 32U) | static_cast<std::uint64_t>(v.x)) % limit;
}

std::int32_t ref_sample_fixed_row(const float* probs, std::uint32_t vocab, std::uint64_t seed,
                                  std::uint32_t pos, std::uint32_t stream_kind) noexcept {
  std::uint64_t total = 0ULL;
  for (std::uint32_t i = 0U; i < vocab; ++i) {
    total += static_cast<std::uint64_t>(ref_prob_to_fixed_u32(probs[i]));
  }
  if (total == 0ULL) return 0;
  const std::uint64_t seq = static_cast<std::uint64_t>(pos) * 3ULL + static_cast<std::uint64_t>(stream_kind);
  const std::uint64_t u = ref_philox_randint_u64(seed, seq, 0U, total);
  std::uint64_t cdf = 0ULL;
  for (std::uint32_t i = 0U; i < vocab; ++i) {
    cdf += static_cast<std::uint64_t>(ref_prob_to_fixed_u32(probs[i]));
    if (u < cdf) return static_cast<std::int32_t>(i);
  }
  return static_cast<std::int32_t>(vocab - 1U);
}

void ref_rejection_sample_row(const float* target_p, const float* draft_q, std::uint32_t vocab,
                              std::int32_t draft_x, std::uint64_t seed, std::uint32_t pos,
                              std::int32_t& out_tok, std::int32_t& out_acc) noexcept {
  std::uint64_t Zp = 0ULL;
  std::uint64_t Zq = 0ULL;
  for (std::uint32_t i = 0U; i < vocab; ++i) {
    Zp += static_cast<std::uint64_t>(ref_prob_to_fixed_u30(target_p[i]));
    Zq += static_cast<std::uint64_t>(ref_prob_to_fixed_u30(draft_q[i]));
  }
  const std::uint32_t x_idx =
      (draft_x >= 0 && static_cast<std::uint32_t>(draft_x) < vocab) ? static_cast<std::uint32_t>(draft_x) : 0U;
  const std::uint64_t px = Zq * static_cast<std::uint64_t>(ref_prob_to_fixed_u30(target_p[x_idx]));
  const std::uint64_t qx = Zp * static_cast<std::uint64_t>(ref_prob_to_fixed_u30(draft_q[x_idx]));
  const std::uint64_t seq = static_cast<std::uint64_t>(pos) * 3ULL + 2ULL;
  bool accepted = false;
  if (qx > 0ULL) {
    if (px >= qx) {
      accepted = true;
    } else if (px > 0ULL) {
      accepted = (ref_philox_randint_u64(seed, seq, 0U, qx) < px);
    }
  }
  if (accepted) {
    out_tok = static_cast<std::int32_t>(x_idx);
    out_acc = 1;
    return;
  }
  std::uint64_t total_res = 0ULL;
  for (std::uint32_t i = 0U; i < vocab; ++i) {
    const std::uint64_t pt = Zq * static_cast<std::uint64_t>(ref_prob_to_fixed_u30(target_p[i]));
    const std::uint64_t qt = Zp * static_cast<std::uint64_t>(ref_prob_to_fixed_u30(draft_q[i]));
    total_res += (pt > qt) ? (pt - qt) : 0ULL;
  }
  out_acc = 0;
  if (total_res == 0ULL) {
    out_tok = 0;
    return;
  }
  const std::uint64_t u = ref_philox_randint_u64(seed, seq, 1U, total_res);
  std::uint64_t cdf = 0ULL;
  for (std::uint32_t i = 0U; i < vocab; ++i) {
    const std::uint64_t pt = Zq * static_cast<std::uint64_t>(ref_prob_to_fixed_u30(target_p[i]));
    const std::uint64_t qt = Zp * static_cast<std::uint64_t>(ref_prob_to_fixed_u30(draft_q[i]));
    const std::uint64_t w = (pt > qt) ? (pt - qt) : 0ULL;
    cdf += w;
    if (u < cdf) {
      out_tok = static_cast<std::int32_t>(i);
      return;
    }
  }
  out_tok = 0;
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

  // ---------------------------------------------------------------------------
  // 10. sample_fixed_f32: Batch-invariant (1/7/16/64/reversed) & bit-exact CPU parity
  // ---------------------------------------------------------------------------
  {
    for (const std::uint32_t vocab : {1024U, 32000U}) {
      constexpr std::uint32_t kMaxRows = 64U;
      std::vector<float> all_probs(static_cast<std::size_t>(kMaxRows) * vocab);
      std::vector<std::uint64_t> all_seeds(kMaxRows);
      std::vector<std::uint32_t> all_pos(kMaxRows);
      std::vector<std::int32_t> ref_tokens(kMaxRows);
      for (std::uint32_t r = 0U; r < kMaxRows; ++r) {
        all_seeds[r] = 0x9E3779B97F4A7C15ULL ^ (static_cast<std::uint64_t>(r) * 0xBF58476D1CE4E5B9ULL);
        all_pos[r] = 17U + r * 31U;
        double sum = 0.0;
        for (std::uint32_t v = 0U; v < vocab; ++v) {
          const float raw = 0.5F + 0.45F * std::sin(0.013F * static_cast<float>(v) + 0.37F * static_cast<float>(r));
          const float p = (raw > 0.0F) ? (raw * raw * raw) : 0.0F;
          all_probs[static_cast<std::size_t>(r) * vocab + v] = p;
          sum += static_cast<double>(p);
        }
        const float inv = static_cast<float>(1.0 / sum);
        for (std::uint32_t v = 0U; v < vocab; ++v) {
          all_probs[static_cast<std::size_t>(r) * vocab + v] *= inv;
        }
        ref_tokens[r] = ref_sample_fixed_row(
            all_probs.data() + static_cast<std::size_t>(r) * vocab, vocab, all_seeds[r], all_pos[r], 0U);
      }

      auto run_sample_batch = [&](const std::vector<std::uint32_t>& row_ids, bool with_logprob) {
        const std::uint32_t B = static_cast<std::uint32_t>(row_ids.size());
        std::vector<float> probs(static_cast<std::size_t>(B) * vocab);
        std::vector<std::uint64_t> seeds(B);
        std::vector<std::uint32_t> pos(B);
        for (std::uint32_t i = 0U; i < B; ++i) {
          const std::uint32_t r = row_ids[i];
          std::memcpy(probs.data() + static_cast<std::size_t>(i) * vocab,
                      all_probs.data() + static_cast<std::size_t>(r) * vocab,
                      vocab * sizeof(float));
          seeds[i] = all_seeds[r];
          pos[i] = all_pos[r];
        }
        const auto d_probs = upload_vec(api, inst, ctx, q, probs);
        const auto d_seeds = upload_vec(api, inst, ctx, q, seeds);
        const auto d_pos = upload_vec(api, inst, ctx, q, pos);
        mf_backend_memory_v1 d_tok = 0U;
        mf_backend_memory_v1 d_lp = 0U;
        assert(api->allocate_memory(inst, ctx, B * sizeof(std::int32_t), 256U, &d_tok) == MF_BACKEND_SUCCESS);
        if (with_logprob) {
          assert(api->allocate_memory(inst, ctx, B * sizeof(float), 256U, &d_lp) == MF_BACKEND_SUCCESS);
        }
        assert(disp.sample_fixed_f32(d_tok, d_lp, d_probs, d_seeds, d_pos,
                                     static_cast<std::uint64_t>(vocab) * sizeof(float), vocab, B, 0U) ==
               MF_BACKEND_SUCCESS);
        assert(disp.synchronize() == MF_BACKEND_SUCCESS);
        auto out_tok = download_vec<std::int32_t>(api, inst, q, d_tok, B);
        std::vector<float> out_lp;
        if (with_logprob) {
          out_lp = download_vec<float>(api, inst, q, d_lp, B);
          api->free_memory(inst, d_lp);
        }
        api->free_memory(inst, d_tok);
        api->free_memory(inst, d_pos);
        api->free_memory(inst, d_seeds);
        api->free_memory(inst, d_probs);
        return std::pair<std::vector<std::int32_t>, std::vector<float>>(std::move(out_tok), std::move(out_lp));
      };

      // 64-way baseline
      std::vector<std::uint32_t> id64(kMaxRows);
      for (std::uint32_t i = 0U; i < kMaxRows; ++i) id64[i] = i;
      auto [tok64, lp64] = run_sample_batch(id64, true);
      assert(std::memcmp(tok64.data(), ref_tokens.data(), kMaxRows * sizeof(std::int32_t)) == 0);

      // Reversed 64-way permutation invariance
      std::vector<std::uint32_t> rev64(kMaxRows);
      for (std::uint32_t i = 0U; i < kMaxRows; ++i) rev64[i] = kMaxRows - 1U - i;
      auto [tok_rev, lp_rev] = run_sample_batch(rev64, true);
      for (std::uint32_t i = 0U; i < kMaxRows; ++i) {
        const std::uint32_t r = rev64[i];
        assert(tok_rev[i] == tok64[r]);
        assert(std::memcmp(&lp_rev[i], &lp64[r], sizeof(float)) == 0);
      }

      // 1-way, 7-way, 16-way batch invariance (including out_logprobs == 0 path)
      for (const std::uint32_t B : {1U, 7U, 16U}) {
        std::vector<std::uint32_t> sub(B);
        for (std::uint32_t i = 0U; i < B; ++i) sub[i] = (i * 3U + 5U) % kMaxRows;
        auto [tok_b, lp_b] = run_sample_batch(sub, B != 7U);
        for (std::uint32_t i = 0U; i < B; ++i) {
          const std::uint32_t r = sub[i];
          assert(tok_b[i] == tok64[r]);
          if (B != 7U) {
            assert(std::memcmp(&lp_b[i], &lp64[r], sizeof(float)) == 0);
          }
        }
      }
    }
    std::printf("[PASS] sample_fixed_f32 (V=1024 & V=32000; 1/7/16/64/reversed bit-exact == CPU Philox)\n");
  }

  // ---------------------------------------------------------------------------
  // 11. rejection_sample_f32: Exact int64 batch-invariance + marginal distribution proof
  // ---------------------------------------------------------------------------
  {
    constexpr std::uint32_t V = 1024U;
    constexpr std::uint32_t B64 = 64U;
    std::vector<float> all_p(static_cast<std::size_t>(B64) * V);
    std::vector<float> all_q(static_cast<std::size_t>(B64) * V);
    std::vector<std::int32_t> all_dx(B64);
    std::vector<std::uint64_t> all_seeds(B64);
    std::vector<std::uint32_t> all_pos(B64);
    std::vector<std::int32_t> ref_tok(B64), ref_acc(B64);
    for (std::uint32_t r = 0U; r < B64; ++r) {
      all_seeds[r] = 0x123456789ABCDEF0ULL + r * 997ULL;
      all_pos[r] = 100U + r;
      double sp = 0.0, sq = 0.0;
      for (std::uint32_t v = 0U; v < V; ++v) {
        const float pv = std::max(0.0F, 0.5F + 0.5F * std::sin(0.031F * static_cast<float>(v + r)));
        const float qv = std::max(0.0F, 0.5F + 0.5F * std::cos(0.029F * static_cast<float>(v + 2U * r)));
        all_p[static_cast<std::size_t>(r) * V + v] = pv;
        all_q[static_cast<std::size_t>(r) * V + v] = qv;
        sp += pv;
        sq += qv;
      }
      for (std::uint32_t v = 0U; v < V; ++v) {
        all_p[static_cast<std::size_t>(r) * V + v] /= static_cast<float>(sp);
        all_q[static_cast<std::size_t>(r) * V + v] /= static_cast<float>(sq);
      }
      all_dx[r] = ref_sample_fixed_row(all_q.data() + static_cast<std::size_t>(r) * V, V,
                                       all_seeds[r], all_pos[r], 1U);
      ref_rejection_sample_row(all_p.data() + static_cast<std::size_t>(r) * V,
                               all_q.data() + static_cast<std::size_t>(r) * V, V, all_dx[r],
                               all_seeds[r], all_pos[r], ref_tok[r], ref_acc[r]);
    }

    auto run_rej = [&](const std::vector<std::uint32_t>& ids) {
      const std::uint32_t B = static_cast<std::uint32_t>(ids.size());
      std::vector<float> p(static_cast<std::size_t>(B) * V), qv(static_cast<std::size_t>(B) * V);
      std::vector<std::int32_t> dx(B);
      std::vector<std::uint64_t> seeds(B);
      std::vector<std::uint32_t> pos(B);
      for (std::uint32_t i = 0U; i < B; ++i) {
        const std::uint32_t r = ids[i];
        std::memcpy(p.data() + static_cast<std::size_t>(i) * V,
                    all_p.data() + static_cast<std::size_t>(r) * V, V * sizeof(float));
        std::memcpy(qv.data() + static_cast<std::size_t>(i) * V,
                    all_q.data() + static_cast<std::size_t>(r) * V, V * sizeof(float));
        dx[i] = all_dx[r];
        seeds[i] = all_seeds[r];
        pos[i] = all_pos[r];
      }
      const auto d_p = upload_vec(api, inst, ctx, q, p);
      const auto d_q = upload_vec(api, inst, ctx, q, qv);
      const auto d_dx = upload_vec(api, inst, ctx, q, dx);
      const auto d_seeds = upload_vec(api, inst, ctx, q, seeds);
      const auto d_pos = upload_vec(api, inst, ctx, q, pos);
      mf_backend_memory_v1 d_tok = 0U, d_acc = 0U;
      assert(api->allocate_memory(inst, ctx, B * sizeof(std::int32_t), 256U, &d_tok) == MF_BACKEND_SUCCESS);
      assert(api->allocate_memory(inst, ctx, B * sizeof(std::int32_t), 256U, &d_acc) == MF_BACKEND_SUCCESS);
      assert(disp.rejection_sample_f32(d_tok, d_acc, d_p, d_q, d_dx, d_seeds, d_pos,
                                       static_cast<std::uint64_t>(V) * sizeof(float), V, B) ==
             MF_BACKEND_SUCCESS);
      assert(disp.synchronize() == MF_BACKEND_SUCCESS);
      auto out_tok = download_vec<std::int32_t>(api, inst, q, d_tok, B);
      auto out_acc = download_vec<std::int32_t>(api, inst, q, d_acc, B);
      api->free_memory(inst, d_acc);
      api->free_memory(inst, d_tok);
      api->free_memory(inst, d_pos);
      api->free_memory(inst, d_seeds);
      api->free_memory(inst, d_dx);
      api->free_memory(inst, d_q);
      api->free_memory(inst, d_p);
      return std::pair<std::vector<std::int32_t>, std::vector<std::int32_t>>(std::move(out_tok), std::move(out_acc));
    };

    std::vector<std::uint32_t> id64(B64);
    for (std::uint32_t i = 0U; i < B64; ++i) id64[i] = i;
    auto [tok64, acc64] = run_rej(id64);
    assert(std::memcmp(tok64.data(), ref_tok.data(), B64 * sizeof(std::int32_t)) == 0);
    assert(std::memcmp(acc64.data(), ref_acc.data(), B64 * sizeof(std::int32_t)) == 0);

    for (const std::uint32_t B : {1U, 7U, 16U, 64U}) {
      std::vector<std::uint32_t> sub(B);
      for (std::uint32_t i = 0U; i < B; ++i) sub[i] = (B == 64U) ? (B64 - 1U - i) : ((i * 5U + 3U) % B64);
      auto [tok_b, acc_b] = run_rej(sub);
      for (std::uint32_t i = 0U; i < B; ++i) {
        assert(tok_b[i] == tok64[sub[i]]);
        assert(acc_b[i] == acc64[sub[i]]);
      }
    }

    // Marginal invariance proof over 4096 positions: target p vs mismatched draft q
    constexpr std::uint32_t kTrials = 4096U;
    constexpr std::uint32_t kSmallV = 8U;
    const float target_p[kSmallV] = {0.35F, 0.25F, 0.15F, 0.10F, 0.06F, 0.04F, 0.03F, 0.02F};
    const float draft_q[kSmallV] = {0.10F, 0.40F, 0.05F, 0.20F, 0.10F, 0.02F, 0.08F, 0.05F};
    std::vector<float> mp(static_cast<std::size_t>(kTrials) * kSmallV);
    std::vector<float> mq(static_cast<std::size_t>(kTrials) * kSmallV);
    std::vector<std::uint64_t> mseeds(kTrials, 0xCAFEBABE12345678ULL);
    std::vector<std::uint32_t> mpos(kTrials);
    for (std::uint32_t i = 0U; i < kTrials; ++i) {
      std::memcpy(mp.data() + static_cast<std::size_t>(i) * kSmallV, target_p, sizeof(target_p));
      std::memcpy(mq.data() + static_cast<std::size_t>(i) * kSmallV, draft_q, sizeof(draft_q));
      mpos[i] = i;
    }
    const auto dm_p = upload_vec(api, inst, ctx, q, mp);
    const auto dm_q = upload_vec(api, inst, ctx, q, mq);
    const auto dm_seeds = upload_vec(api, inst, ctx, q, mseeds);
    const auto dm_pos = upload_vec(api, inst, ctx, q, mpos);
    mf_backend_memory_v1 dm_draft = 0U, dm_out = 0U, dm_acc = 0U;
    assert(api->allocate_memory(inst, ctx, kTrials * sizeof(std::int32_t), 256U, &dm_draft) == MF_BACKEND_SUCCESS);
    assert(api->allocate_memory(inst, ctx, kTrials * sizeof(std::int32_t), 256U, &dm_out) == MF_BACKEND_SUCCESS);
    assert(api->allocate_memory(inst, ctx, kTrials * sizeof(std::int32_t), 256U, &dm_acc) == MF_BACKEND_SUCCESS);
    // 1) Draw draft tokens from q on GPU, 2) Exact int64 rejection sample against p on GPU
    assert(disp.sample_fixed_f32(dm_draft, 0U, dm_q, dm_seeds, dm_pos, kSmallV * sizeof(float),
                                 kSmallV, kTrials, 1U) == MF_BACKEND_SUCCESS);
    assert(disp.rejection_sample_f32(dm_out, dm_acc, dm_p, dm_q, dm_draft, dm_seeds, dm_pos,
                                     kSmallV * sizeof(float), kSmallV, kTrials) == MF_BACKEND_SUCCESS);
    assert(disp.synchronize() == MF_BACKEND_SUCCESS);
    const auto final_toks = download_vec<std::int32_t>(api, inst, q, dm_out, kTrials);
    const auto final_accs = download_vec<std::int32_t>(api, inst, q, dm_acc, kTrials);
    std::uint32_t counts[kSmallV] = {};
    std::uint32_t accepted_sum = 0U;
    for (std::uint32_t i = 0U; i < kTrials; ++i) {
      assert(final_toks[i] >= 0 && static_cast<std::uint32_t>(final_toks[i]) < kSmallV);
      ++counts[final_toks[i]];
      accepted_sum += static_cast<std::uint32_t>(final_accs[i]);
    }
    float max_marginal_err = 0.0F;
    for (std::uint32_t v = 0U; v < kSmallV; ++v) {
      const float emp = static_cast<float>(counts[v]) / static_cast<float>(kTrials);
      max_marginal_err = std::max(max_marginal_err, std::fabs(emp - target_p[v]));
    }
    const float emp_accept = static_cast<float>(accepted_sum) / static_cast<float>(kTrials);
    assert(std::fabs(emp_accept - 0.65F) < 0.03F);
    assert(max_marginal_err < 0.025F);

    // Also verify p == q gives 100% acceptance
    assert(disp.rejection_sample_f32(dm_out, dm_acc, dm_p, dm_p, dm_draft, dm_seeds, dm_pos,
                                     kSmallV * sizeof(float), kSmallV, 64U) == MF_BACKEND_SUCCESS);
    assert(disp.synchronize() == MF_BACKEND_SUCCESS);
    const auto eq_acc = download_vec<std::int32_t>(api, inst, q, dm_acc, 64U);
    for (std::uint32_t i = 0U; i < 64U; ++i) {
      assert(eq_acc[i] == 1);
    }
    api->free_memory(inst, dm_acc);
    api->free_memory(inst, dm_out);
    api->free_memory(inst, dm_draft);
    api->free_memory(inst, dm_pos);
    api->free_memory(inst, dm_seeds);
    api->free_memory(inst, dm_q);
    api->free_memory(inst, dm_p);
    std::printf("[PASS] rejection_sample_f32 (bit-exact == CPU int64; accept=%.4f vs 0.6500, max_marginal_err=%.4f)\n",
                emp_accept, max_marginal_err);
  }

  // 12. P2.3b: paged_attention_f16 (GQA + live BuddyBlockAllocator fragmented physical KV blocks + prefix COW!)
  {
    auto run_paged_attn = [&](std::uint32_t head_dim) {
      constexpr std::uint32_t kBatch = 4U;
      constexpr std::uint32_t kHq = 8U;
      constexpr std::uint32_t kHkv = 2U;
      constexpr std::uint32_t kBlockSize = 16U;
      constexpr std::uint32_t kTotalBlocks = 64U;
      constexpr std::uint32_t kMaxBlocksPerSeq = 16U;
      const std::uint32_t ctx_lens[kBatch] = {19U, 64U, 113U, 200U};
      const float sm_scale = 1.0F / std::sqrt(static_cast<float>(head_dim));

      // Allocate fragmented physical blocks across 4 sequences using BuddyBlockAllocator + shared prefix block!
      metaflux::operators::BuddyBlockAllocator buddy(kTotalBlocks, kBlockSize);
      std::vector<std::uint32_t> block_tables(kBatch * kMaxBlocksPerSeq, 0U);
      std::vector<std::vector<std::uint32_t>> seq_blocks(kBatch);
      auto shared_prefix = buddy.allocate_next();
      assert(shared_prefix.has_value());
      assert(buddy.register_prefix(0x11223344ULL, *shared_prefix));

      // Interleave allocations round-robin so physical block IDs are deliberately non-contiguous!
      std::uint32_t needed[kBatch]{};
      std::uint32_t max_need = 0U;
      for (std::uint32_t b = 0U; b < kBatch; ++b) {
        needed[b] = (ctx_lens[b] + kBlockSize - 1U) / kBlockSize;
        max_need = std::max(max_need, needed[b]);
      }
      // Seq 0 and Seq 3 share logical block 0 via prefix COW refcounting!
      seq_blocks[0].push_back(*shared_prefix);
      auto shared_hit = buddy.acquire_prefix(0x11223344ULL);
      assert(shared_hit.has_value() && *shared_hit == *shared_prefix &&
             buddy.is_shared(*shared_prefix));
      seq_blocks[3].push_back(*shared_hit);
      for (std::uint32_t lb = 0U; lb < max_need; ++lb) {
        for (std::uint32_t b = 0U; b < kBatch; ++b) {
          if (seq_blocks[b].size() <= lb && lb < needed[b]) {
            auto blk = buddy.allocate_next(); // intentionally unhinted for fragmentation stress
            assert(blk.has_value());
            seq_blocks[b].push_back(*blk);
          }
        }
      }
      for (std::uint32_t b = 0U; b < kBatch; ++b) {
        for (std::uint32_t lb = 0U; lb < needed[b]; ++lb) {
          block_tables[b * kMaxBlocksPerSeq + lb] = seq_blocks[b][lb];
        }
      }

      std::mt19937 rng(20261202U + head_dim);
      std::uniform_real_distribution<float> dist(-0.6F, 0.6F);
      std::vector<std::uint16_t> h_q(kBatch * kHq * head_dim);
      std::vector<std::uint16_t> h_k(kTotalBlocks * kHkv * kBlockSize * head_dim);
      std::vector<std::uint16_t> h_v(kTotalBlocks * kHkv * kBlockSize * head_dim);
      for (auto& x : h_q) {
        x = float_to_fp16(dist(rng));
      }
      for (auto& x : h_k) {
        x = float_to_fp16(dist(rng));
      }
      for (auto& x : h_v) {
        x = float_to_fp16(dist(rng));
      }
      std::vector<std::uint32_t> h_lens(ctx_lens, ctx_lens + kBatch);

      auto dm_q = upload_vec(api, inst, ctx, q, h_q);
      auto dm_k = upload_vec(api, inst, ctx, q, h_k);
      auto dm_v = upload_vec(api, inst, ctx, q, h_v);
      auto dm_bt = upload_vec(api, inst, ctx, q, block_tables);
      auto dm_cl = upload_vec(api, inst, ctx, q, h_lens);
      mf_backend_memory_v1 dm_out = 0U;
      assert(api->allocate_memory(inst, ctx, kBatch * kHq * head_dim * sizeof(float), 256U,
                                  &dm_out) == MF_BACKEND_SUCCESS);

      assert(disp.paged_attention_f16(dm_q, dm_k, dm_v, dm_bt, dm_cl, dm_out, kBatch, kHq, kHkv,
                                      head_dim, kBlockSize, kMaxBlocksPerSeq, sm_scale) ==
             MF_BACKEND_SUCCESS);
      assert(disp.synchronize() == MF_BACKEND_SUCCESS);
      const auto gpu_out = download_vec<float>(api, inst, q, dm_out, kBatch * kHq * head_dim);

      // Independent FP64 CPU reference
      double max_err = 0.0;
      const std::uint32_t gqa = kHq / kHkv;
      for (std::uint32_t b = 0U; b < kBatch; ++b) {
        for (std::uint32_t h = 0U; h < kHq; ++h) {
          const std::uint32_t kvh = h / gqa;
          const std::uint32_t len = ctx_lens[b];
          std::vector<double> scores(len, 0.0);
          double mmax = -1e300;
          for (std::uint32_t pos = 0U; pos < len; ++pos) {
            const std::uint32_t lb = pos / kBlockSize;
            const std::uint32_t tok = pos % kBlockSize;
            const std::uint32_t pb = block_tables[b * kMaxBlocksPerSeq + lb];
            double dot = 0.0;
            const std::size_t q_base = (b * kHq + h) * head_dim;
            const std::size_t kv_base = ((pb * kHkv + kvh) * kBlockSize + tok) * head_dim;
            for (std::uint32_t d = 0U; d < head_dim; ++d) {
              dot += static_cast<double>(fp16_to_float(h_q[q_base + d])) *
                     static_cast<double>(fp16_to_float(h_k[kv_base + d]));
            }
            scores[pos] = dot * static_cast<double>(sm_scale);
            mmax = std::max(mmax, scores[pos]);
          }
          double lsum = 0.0;
          for (double& s : scores) {
            s = std::exp(s - mmax);
            lsum += s;
          }
          for (std::uint32_t d = 0U; d < head_dim; ++d) {
            double acc = 0.0;
            for (std::uint32_t pos = 0U; pos < len; ++pos) {
              const std::uint32_t lb = pos / kBlockSize;
              const std::uint32_t tok = pos % kBlockSize;
              const std::uint32_t pb = block_tables[b * kMaxBlocksPerSeq + lb];
              const std::size_t kv_base = ((pb * kHkv + kvh) * kBlockSize + tok) * head_dim;
              acc += (scores[pos] / lsum) * static_cast<double>(fp16_to_float(h_v[kv_base + d]));
            }
            const double err = std::fabs(static_cast<double>(gpu_out[(b * kHq + h) * head_dim + d]) - acc);
            max_err = std::max(max_err, err);
          }
        }
      }
      assert(max_err < 2e-3);

      // Release all blocks back into BuddyBlockAllocator and verify full O(log N) coalescing!
      for (std::uint32_t b = 0U; b < kBatch; ++b) {
        buddy.release_batch(seq_blocks[b]);
      }
      assert(buddy.stats().free_blocks == kTotalBlocks && buddy.stats().largest_free_order == 6U);

      api->free_memory(inst, dm_out);
      api->free_memory(inst, dm_cl);
      api->free_memory(inst, dm_bt);
      api->free_memory(inst, dm_v);
      api->free_memory(inst, dm_k);
      api->free_memory(inst, dm_q);
      return max_err;
    };

    const double err64 = run_paged_attn(64U);
    const double err128 = run_paged_attn(128U);
    std::printf("[PASS] paged_attention_f16 (BuddyBlockAllocator GQA 4:1; D=64 err=%.2e, D=128 err=%.2e)\n",
                err64, err128);
  }

  // 13. P2.3b: gemm_fp8_mxfp4_group32 (SpecConst FP8 E4M3 / FP8 E5M2 / MXFP4 E2M1+UE8M0 Wave32 CoopMat)
  if (disp.supports_coopmat_fp16()) {
    auto decode_e4m3_cpu = [](std::uint8_t b) -> float {
      const float sign = ((b & 0x80U) != 0U) ? -1.0F : 1.0F;
      const std::uint32_t exp = (b >> 3U) & 0x0FU;
      const std::uint32_t mant = b & 0x07U;
      if (exp == 0U) {
        return sign * static_cast<float>(mant) / 512.0F;
      }
      if (exp == 15U && mant == 7U) {
        return 0.0F;
      }
      return sign * (1.0F + static_cast<float>(mant) * 0.125F) *
             std::ldexp(1.0F, static_cast<int>(exp) - 7);
    };
    auto decode_e5m2_cpu = [](std::uint8_t b) -> float {
      const float sign = ((b & 0x80U) != 0U) ? -1.0F : 1.0F;
      const std::uint32_t exp = (b >> 2U) & 0x1FU;
      const std::uint32_t mant = b & 0x03U;
      if (exp == 0U) {
        return sign * static_cast<float>(mant) / 65536.0F;
      }
      if (exp == 31U) {
        return 0.0F;
      }
      return sign * (1.0F + static_cast<float>(mant) * 0.25F) *
             std::ldexp(1.0F, static_cast<int>(exp) - 15);
    };
    auto decode_mxfp4_cpu = [](std::uint8_t q) -> float {
      static constexpr float kTbl[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
      const float sign = ((q & 8U) != 0U) ? -1.0F : 1.0F;
      return sign * kTbl[q & 7U];
    };
    auto decode_ue8m0_cpu = [](std::uint8_t u) -> float {
      if (u == 255U) {
        return 0.0F;
      }
      return std::ldexp(1.0F, static_cast<int>(u) - 127);
    };

    auto run_quant_gemm = [&](std::uint32_t fmt, std::uint32_t M, std::uint32_t N, std::uint32_t K,
                              float alpha) -> double {
      std::mt19937 rng(9001U + fmt * 100U + M);
      std::uniform_real_distribution<float> adist(-0.5F, 0.5F);
      const std::uint32_t groups = K / 32U;

      std::vector<std::uint16_t> h_a(M * K);
      for (auto& x : h_a) {
        x = float_to_fp16(adist(rng));
      }

      std::vector<float> b_deq(N * K, 0.0F);
      mf_backend_memory_v1 dm_b = 0U;
      mf_backend_memory_v1 dm_sc = 0U;

      if (fmt == metaflux::compute::vulkan_uni::VulkanUniDispatcher::kQuantFormatFp8E4M3 ||
          fmt == metaflux::compute::vulkan_uni::VulkanUniDispatcher::kQuantFormatFp8E5M2) {
        std::vector<std::uint8_t> h_b(N * K);
        std::vector<std::uint16_t> h_sc(N * groups);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_real_distribution<float> sc_dist(0.02F, 0.12F);
        for (std::uint32_t n = 0U; n < N; ++n) {
          for (std::uint32_t g = 0U; g < groups; ++g) {
            const std::uint16_t sc16 = float_to_fp16(sc_dist(rng));
            h_sc[n * groups + g] = sc16;
            const float sc = fp16_to_float(sc16);
            for (std::uint32_t kk = 0U; kk < 32U; ++kk) {
              std::uint8_t code = static_cast<std::uint8_t>(byte_dist(rng));
              if (fmt == metaflux::compute::vulkan_uni::VulkanUniDispatcher::kQuantFormatFp8E4M3) {
                // Keep exponent moderate (<= 10) so scaled value stays well inside FP16 range.
                code = static_cast<std::uint8_t>((code & 0x87U) | ((code & 0x38U)));
                h_b[n * K + g * 32U + kk] = code;
                b_deq[n * K + g * 32U + kk] = fp16_to_float(float_to_fp16(decode_e4m3_cpu(code) * sc));
              } else {
                // Keep E5M2 exponent in [11..18] (modest values) for clean FP16 comparison.
                const std::uint32_t exp = 11U + static_cast<std::uint32_t>(code % 8U);
                code = static_cast<std::uint8_t>((static_cast<std::uint32_t>(code) & 0x83U) |
                                                 (exp << 2U));
                h_b[n * K + g * 32U + kk] = code;
                b_deq[n * K + g * 32U + kk] = fp16_to_float(float_to_fp16(decode_e5m2_cpu(code) * sc));
              }
            }
          }
        }
        dm_b = upload_vec(api, inst, ctx, q, h_b);
        dm_sc = upload_vec(api, inst, ctx, q, h_sc);
      } else {
        // MXFP4 E2M1 packed nibbles [N, K/2] + UE8M0 uint8 scales [N, K/32]
        std::vector<std::uint8_t> h_b(N * (K / 2U));
        std::vector<std::uint8_t> h_sc(N * groups);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> ue_dist(121, 127); // 2^-6 .. 2^0
        for (std::uint32_t n = 0U; n < N; ++n) {
          for (std::uint32_t g = 0U; g < groups; ++g) {
            const std::uint8_t u = static_cast<std::uint8_t>(ue_dist(rng));
            h_sc[n * groups + g] = u;
            const float sc = decode_ue8m0_cpu(u);
            for (std::uint32_t p = 0U; p < 16U; ++p) {
              const std::uint8_t packed = static_cast<std::uint8_t>(byte_dist(rng));
              h_b[n * (K / 2U) + g * 16U + p] = packed;
              const std::uint32_t k0 = g * 32U + p * 2U;
              b_deq[n * K + k0 + 0U] =
                  fp16_to_float(float_to_fp16(decode_mxfp4_cpu(packed & 0x0FU) * sc));
              b_deq[n * K + k0 + 1U] =
                  fp16_to_float(float_to_fp16(decode_mxfp4_cpu(packed >> 4U) * sc));
            }
          }
        }
        dm_b = upload_vec(api, inst, ctx, q, h_b);
        dm_sc = upload_vec(api, inst, ctx, q, h_sc);
      }

      auto dm_a = upload_vec(api, inst, ctx, q, h_a);
      mf_backend_memory_v1 dm_d = 0U;
      assert(api->allocate_memory(inst, ctx, M * N * sizeof(float), 256U, &dm_d) ==
             MF_BACKEND_SUCCESS);
      assert(disp.gemm_fp8_mxfp4_group32(dm_a, dm_b, dm_sc, dm_d, M, N, K, fmt, alpha) ==
             MF_BACKEND_SUCCESS);
      assert(disp.synchronize() == MF_BACKEND_SUCCESS);
      const auto gpu_d = download_vec<float>(api, inst, q, dm_d, M * N);

      double max_err = 0.0;
      for (std::uint32_t m = 0U; m < M; ++m) {
        for (std::uint32_t n = 0U; n < N; ++n) {
          double acc = 0.0;
          for (std::uint32_t k = 0U; k < K; ++k) {
            acc += static_cast<double>(fp16_to_float(h_a[m * K + k])) *
                   static_cast<double>(b_deq[n * K + k]);
          }
          acc *= static_cast<double>(alpha);
          max_err = std::max(max_err, std::fabs(static_cast<double>(gpu_d[m * N + n]) - acc));
        }
      }
      assert(max_err < 2e-2);
      api->free_memory(inst, dm_d);
      api->free_memory(inst, dm_a);
      api->free_memory(inst, dm_sc);
      api->free_memory(inst, dm_b);
      return max_err;
    };

    using Disp = metaflux::compute::vulkan_uni::VulkanUniDispatcher;
    const double err_e4m3 = run_quant_gemm(Disp::kQuantFormatFp8E4M3, 64U, 128U, 256U, 1.0F);
    const double err_e5m2 = run_quant_gemm(Disp::kQuantFormatFp8E5M2, 37U, 99U, 128U, 0.75F);
    const double err_mxfp4 = run_quant_gemm(Disp::kQuantFormatMxfp4Ue8M0, 64U, 128U, 256U, 1.0F);
    const double err_mxfp4_edge = run_quant_gemm(Disp::kQuantFormatMxfp4Ue8M0, 37U, 99U, 128U, 1.25F);
    std::printf("[PASS] gemm_fp8_mxfp4_group32 (SpecConst CoopMat; E4M3=%.2e, E5M2=%.2e, MXFP4=%.2e, MXFP4_edge=%.2e)\n",
                err_e4m3, err_e5m2, err_mxfp4, err_mxfp4_edge);
  }

  // 14. P2.3b: moe_grouped_gemm_f16 (8 experts, empty expert + uneven loads + weighted/unweighted routing)
  if (disp.supports_coopmat_fp16()) {
    constexpr std::uint32_t kExperts = 8U;
    constexpr std::uint32_t kNumInputTokens = 48U;
    constexpr std::uint32_t kN = 128U;
    constexpr std::uint32_t kK = 192U;
    // Deliberately uneven expert counts: expert 3 has 0 tokens, expert 5 has 37 tokens (> BM=32)!
    const std::uint32_t counts[kExperts] = {7U, 16U, 5U, 0U, 12U, 37U, 11U, 8U};
    std::vector<std::uint32_t> offsets(kExperts + 1U, 0U);
    std::uint32_t max_toks = 0U;
    for (std::uint32_t e = 0U; e < kExperts; ++e) {
      offsets[e + 1U] = offsets[e] + counts[e];
      max_toks = std::max(max_toks, counts[e]);
    }
    const std::uint32_t total_toks = offsets[kExperts];

    std::mt19937 moe_rng(77777U);
    std::uniform_real_distribution<float> moe_dist(-0.4F, 0.4F);
    std::uniform_real_distribution<float> wdist(0.15F, 0.85F);
    std::uniform_int_distribution<std::uint32_t> tdist(0U, kNumInputTokens - 1U);

    std::vector<std::uint16_t> h_a(kNumInputTokens * kK);
    std::vector<std::uint16_t> h_b(kExperts * kN * kK);
    std::vector<std::uint32_t> h_tidx(total_toks);
    std::vector<float> h_tw(total_toks);
    for (auto& x : h_a) {
      x = float_to_fp16(moe_dist(moe_rng));
    }
    for (auto& x : h_b) {
      x = float_to_fp16(moe_dist(moe_rng));
    }
    for (std::uint32_t p = 0U; p < total_toks; ++p) {
      h_tidx[p] = tdist(moe_rng);
      h_tw[p] = wdist(moe_rng);
    }

    auto dm_a = upload_vec(api, inst, ctx, q, h_a);
    auto dm_b = upload_vec(api, inst, ctx, q, h_b);
    auto dm_off = upload_vec(api, inst, ctx, q, offsets);
    auto dm_tidx = upload_vec(api, inst, ctx, q, h_tidx);
    auto dm_tw = upload_vec(api, inst, ctx, q, h_tw);
    mf_backend_memory_v1 dm_out = 0U;
    assert(api->allocate_memory(inst, ctx, total_toks * kN * sizeof(float), 256U, &dm_out) ==
           MF_BACKEND_SUCCESS);

    // Weighted pass
    assert(disp.moe_grouped_gemm_f16(dm_a, dm_b, dm_out, dm_off, dm_tidx, dm_tw, kExperts,
                                     max_toks, kN, kK) == MF_BACKEND_SUCCESS);
    assert(disp.synchronize() == MF_BACKEND_SUCCESS);
    const auto gpu_w = download_vec<float>(api, inst, q, dm_out, total_toks * kN);

    double max_err_w = 0.0;
    for (std::uint32_t e = 0U; e < kExperts; ++e) {
      for (std::uint32_t p = offsets[e]; p < offsets[e + 1U]; ++p) {
        const std::uint32_t src = h_tidx[p];
        for (std::uint32_t n = 0U; n < kN; ++n) {
          double acc = 0.0;
          for (std::uint32_t k = 0U; k < kK; ++k) {
            acc += static_cast<double>(fp16_to_float(h_a[src * kK + k])) *
                   static_cast<double>(fp16_to_float(h_b[(e * kN + n) * kK + k]));
          }
          acc *= static_cast<double>(h_tw[p]);
          max_err_w = std::max(max_err_w, std::fabs(static_cast<double>(gpu_w[p * kN + n]) - acc));
        }
      }
    }
    assert(max_err_w < 5e-3);

    // Unweighted pass (token_weights == 0)
    assert(disp.moe_grouped_gemm_f16(dm_a, dm_b, dm_out, dm_off, dm_tidx, 0U, kExperts, max_toks,
                                     kN, kK) == MF_BACKEND_SUCCESS);
    assert(disp.synchronize() == MF_BACKEND_SUCCESS);
    const auto gpu_u = download_vec<float>(api, inst, q, dm_out, total_toks * kN);
    double max_err_u = 0.0;
    for (std::uint32_t e = 0U; e < kExperts; ++e) {
      for (std::uint32_t p = offsets[e]; p < offsets[e + 1U]; ++p) {
        const std::uint32_t src = h_tidx[p];
        for (std::uint32_t n = 0U; n < kN; ++n) {
          double acc = 0.0;
          for (std::uint32_t k = 0U; k < kK; ++k) {
            acc += static_cast<double>(fp16_to_float(h_a[src * kK + k])) *
                   static_cast<double>(fp16_to_float(h_b[(e * kN + n) * kK + k]));
          }
          max_err_u = std::max(max_err_u, std::fabs(static_cast<double>(gpu_u[p * kN + n]) - acc));
        }
      }
    }
    assert(max_err_u < 5e-3);

    api->free_memory(inst, dm_out);
    api->free_memory(inst, dm_tw);
    api->free_memory(inst, dm_tidx);
    api->free_memory(inst, dm_off);
    api->free_memory(inst, dm_b);
    api->free_memory(inst, dm_a);
    std::printf("[PASS] moe_grouped_gemm_f16 (8 experts w/ empty+37tok; weighted=%.2e, unweighted=%.2e)\n",
                max_err_w, max_err_u);
  }
  }

  api->destroy_queue(inst, q);
  api->destroy_context(inst, ctx);
  api->destroy_instance(inst);
  dlclose(dl);
  std::printf("metaflux.compute.vulkan-uni.operators: ALL 14 OPERATORS PASSED\n");
  return 0;
}
