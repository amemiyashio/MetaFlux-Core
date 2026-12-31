#ifdef NDEBUG
#undef NDEBUG
#endif
#include "metaflux/compute/kernels/amd_rdna3/gemm_wmma.hpp"
#include "metaflux/compute/kernels/amd_rdna3/flash_attention.hpp"
#include "metaflux/compute/kernels/amd_rdna3/dispatch.h"
#include "metaflux/hal/gpu/amd_kfd/bridge.h"
#include "metaflux/runtime/client/amd_direct.h"
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

static void decode(const void* source, float* target, int64_t count) {
  std::memcpy(target, source, static_cast<std::size_t>(count) * sizeof(float));
}

static bool decode_u4_const(const void* source, int8_t* q, float* scales, float* offsets,
                            uint32_t k) {
  (void)source;
  for (uint32_t i = 0; i < k; ++i) q[i] = 3;
  for (uint32_t g = 0; g < k / 16U; ++g) {
    scales[g] = 0.5f;
    offsets[g] = -1.0f;
  }
  return true;
}

static uint16_t f32_to_f16_bits(float value) {
  _Float16 h = static_cast<_Float16>(value);
  uint16_t bits = 0U;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

static float f16_bits_to_f32(uint16_t bits) {
  _Float16 h;
  std::memcpy(&h, &bits, sizeof(h));
  return static_cast<float>(h);
}

int main() {
  using namespace metaflux::operators;
  assert(mf_kfd_bridge_init(nullptr, 1) == -1 && !mf_kfd_bridge_is_active());
  assert(mf_kfd_bridge_init(nullptr, 0) == 0);
  assert(mf_kfd_bridge_get_kernel_object("elementwise_add_f32") == 0);
  assert(mf_kfd_bridge_shutdown() == 0);
  assert(mf_kfd_bridge_init("bad", 3) == -1 && !mf_kfd_bridge_is_active());
  if (mf_runtime_amd_init()) {
    std::cerr << "mandatory registered compute device unavailable\n";
    return 1;
  }

  constexpr std::uint32_t k = 256, n = 128;
  std::vector<float> source(static_cast<std::size_t>(k) * n);
  for (std::uint32_t col = 0; col < n; ++col)
    for (std::uint32_t row = 0; row < k; ++row)
      source[static_cast<std::size_t>(col) * k + row] =
          static_cast<float>(static_cast<int>(row % 8U) - 7);
  mf_compute_weight weight{};
  assert(mf_compute_pack_weight(source.data(), k * sizeof(float), k, n, decode, &weight));
  assert(weight.w4);

  amd_rdna3::register_amd_rdna3_operators();
  auto executor = OperatorRegistry::instance().get_gemm(TargetBackend::AmdRdna3);
  assert(executor);
  auto context = mf_runtime_amd_context();

  /* 1. W4 offset-binary GEMM descriptor across M=1, 40, 128. */
  for (const std::uint32_t m : {1U, 40U, 128U}) {
    void* input = nullptr;
    void* output = nullptr;
    std::uint64_t input_va = 0, output_va = 0;
    const std::size_t input_bytes = static_cast<std::size_t>(m) * k * sizeof(float);
    const std::size_t output_bytes = static_cast<std::size_t>(m) * n * sizeof(float);
    assert(!mf_kfd_bridge_alloc(input_bytes, &input, &input_va));
    assert(!mf_kfd_bridge_alloc(output_bytes, &output, &output_va));
    auto* input_values = static_cast<float*>(input);
    auto* output_values = static_cast<float*>(output);
    for (std::size_t i = 0; i < input_bytes / sizeof(float); ++i) input_values[i] = 0.25f;
    for (std::size_t i = 0; i < output_bytes / sizeof(float); ++i) output_values[i] = 777.0f;
    mf_gemm_descriptor_t request{};
    request.m = m;
    request.n = n;
    request.k = k;
    request.alpha = 1.0f;
    request.algorithm_hint = MF_GEMM_ALGO_W4A16_QUANTIZED;
    request.quant_group_size = 32;
    request.quant_flags = MF_GEMM_QUANT_W4_OFFSET_BINARY_GROUP32;
    request.quant_scale_address = weight.scales_va;
    request.a.device_address = input_va;
    request.b.device_address = weight.packed_va;
    request.d.device_address = output_va;
    request.a.dtype = request.d.dtype = MF_OPERATOR_DTYPE_F32;
    request.b.dtype = MF_OPERATOR_DTYPE_I4;
    request.a.rank = request.b.rank = request.d.rank = 2;
    request.a.shape[0] = m;
    request.a.shape[1] = k;
    request.b.shape[0] = k;
    request.b.shape[1] = n;
    request.d.shape[0] = m;
    request.d.shape[1] = n;
    auto wrong = request;
    wrong.algorithm_hint = MF_GEMM_ALGO_FP8_WMMA;
    assert(executor->execute(wrong, &context) == OperatorStatus::Unsupported);
    assert(output_values[0] == 777.0f);
    const auto generation = context.generation;
    ++context.generation;
    assert(executor->execute(request, &context) == OperatorStatus::ExecutionFailed);
    assert(output_values[0] == 777.0f);
    context.generation = generation;
    assert(executor->execute(request, &context) == OperatorStatus::Success);
    for (std::size_t i = 0; i < output_bytes / sizeof(float); ++i)
      assert(output_values[i] == -224.0f);
    assert(!mf_kfd_bridge_free(input, input_bytes));
    assert(!mf_kfd_bridge_free(output, output_bytes));
  }
  mf_compute_release_weight(&weight);

  /* 2. Affine U4 GEMM descriptor through the same registered C++ GEMM executor. */
  {
    char dummy[16] = {};
    mf_compute_affine_weight aw{};
    assert(mf_compute_pack_affine_u4(dummy, 0, k, n, true, decode_u4_const, &aw));
    void* input = nullptr;
    void* output = nullptr;
    std::uint64_t input_va = 0, output_va = 0;
    constexpr std::uint32_t m = 16U;
    const std::size_t input_bytes = static_cast<std::size_t>(m) * k * sizeof(float);
    const std::size_t output_bytes = static_cast<std::size_t>(m) * n * sizeof(float);
    assert(!mf_kfd_bridge_alloc(input_bytes, &input, &input_va));
    assert(!mf_kfd_bridge_alloc(output_bytes, &output, &output_va));
    auto* in_f = static_cast<float*>(input);
    auto* out_f = static_cast<float*>(output);
    for (std::size_t i = 0; i < input_bytes / sizeof(float); ++i) in_f[i] = 2.0f;
    for (std::size_t i = 0; i < output_bytes / sizeof(float); ++i) out_f[i] = 0.0f;
    mf_gemm_descriptor_t req{};
    req.schema_version = 1U;
    req.m = m;
    req.n = n;
    req.k = k;
    req.alpha = 1.0f;
    req.algorithm_hint = MF_GEMM_ALGO_DEFAULT;
    req.quant_flags = MF_GEMM_QUANT_U4_AFFINE_GROUP32;
    req.quant_group_size = 32U;
    req.quant_scale_address = aw.scales_va;
    req.quant_zero_address = aw.offsets_va;
    req.a.device_address = input_va;
    req.b.device_address = aw.packed_va;
    req.d.device_address = output_va;
    req.a.dtype = req.d.dtype = MF_OPERATOR_DTYPE_F32;
    req.b.dtype = MF_OPERATOR_DTYPE_I8;
    req.a.rank = req.b.rank = req.d.rank = 2;
    req.a.shape[0] = m;
    req.a.shape[1] = k;
    req.b.shape[0] = k;
    req.b.shape[1] = n;
    req.d.shape[0] = m;
    req.d.shape[1] = n;
    assert(executor->execute(req, &context) == OperatorStatus::Success);
    /* Each weight = 3 * 0.5 + (-1.0) = 0.5; dot(2.0, 0.5) over k=256 => 256.0. */
    for (std::size_t i = 0; i < output_bytes / sizeof(float); ++i) {
      assert(std::fabs(out_f[i] - 256.0f) < 1e-2f);
    }
    assert(!mf_kfd_bridge_free(input, input_bytes));
    assert(!mf_kfd_bridge_free(output, output_bytes));
    mf_compute_release_affine(&aw);
  }

  /* 3. FlashAttention descriptor (GQA128, causal + multi-batch) via registered C++ executor. */
  {
    auto flash = OperatorRegistry::instance().get_flash_attention(TargetBackend::AmdRdna3);
    assert(flash != nullptr);
    constexpr std::uint32_t batch = 2U, hq = 8U, hkv = 2U, d = 128U, sq = 4U, skv = 6U;
    const float scale = 1.0f / std::sqrt(static_cast<float>(d));
    const std::size_t q_elems = static_cast<std::size_t>(batch) * sq * hq * d;
    const std::size_t kv_elems = static_cast<std::size_t>(batch) * skv * hkv * d;
    void* q_cpu = nullptr;
    void* k_cpu = nullptr;
    void* v_cpu = nullptr;
    void* o_cpu = nullptr;
    std::uint64_t q_va = 0, k_va = 0, v_va = 0, o_va = 0;
    assert(!mf_kfd_bridge_alloc(q_elems * sizeof(float), &q_cpu, &q_va));
    assert(!mf_kfd_bridge_alloc(kv_elems * sizeof(uint16_t), &k_cpu, &k_va));
    assert(!mf_kfd_bridge_alloc(kv_elems * sizeof(uint16_t), &v_cpu, &v_va));
    assert(!mf_kfd_bridge_alloc(q_elems * sizeof(float), &o_cpu, &o_va));

    auto* qf = static_cast<float*>(q_cpu);
    auto* kh = static_cast<uint16_t*>(k_cpu);
    auto* vh = static_cast<uint16_t*>(v_cpu);
    auto* of = static_cast<float*>(o_cpu);
    for (std::size_t i = 0; i < q_elems; ++i) {
      qf[i] = static_cast<float>(static_cast<int>((i * 17U) % 19U) - 9) * 0.05f;
      of[i] = -999.0f;
    }
    for (std::size_t i = 0; i < kv_elems; ++i) {
      kh[i] = f32_to_f16_bits(static_cast<float>(static_cast<int>((i * 13U) % 17U) - 8) * 0.05f);
      vh[i] = f32_to_f16_bits(static_cast<float>(static_cast<int>((i * 7U) % 23U) - 11) * 0.04f);
    }

    mf_flash_attention_descriptor_t fdesc{};
    fdesc.schema_version = 1U;
    fdesc.batch_size = batch;
    fdesc.num_heads_q = hq;
    fdesc.num_heads_kv = hkv;
    fdesc.head_dim = d;
    fdesc.seq_len_q = sq;
    fdesc.seq_len_kv = skv;
    fdesc.sm_scale = scale;
    fdesc.is_causal = 1U;
    fdesc.q_ptr = q_va;
    fdesc.k_ptr = k_va;
    fdesc.v_ptr = v_va;
    fdesc.out_ptr = o_va;

    /* Invalid stride and stale generation must be rejected cleanly. */
    auto bad_stride = fdesc;
    bad_stride.q_stride_head = 17U;
    assert(flash->execute(bad_stride, &context) == OperatorStatus::Unsupported);
    const auto saved_gen = context.generation;
    ++context.generation;
    assert(flash->execute(fdesc, &context) == OperatorStatus::ExecutionFailed);
    context.generation = saved_gen;

    assert(flash->execute(fdesc, &context) == OperatorStatus::Success);

    /* Independent FP64 causal GQA reference verification. */
    const std::uint32_t group = hq / hkv;
    const std::uint32_t offset = skv - sq;
    double max_err = 0.0;
    for (std::uint32_t b = 0; b < batch; ++b) {
      for (std::uint32_t tq = 0; tq < sq; ++tq) {
        const std::uint32_t max_k = tq + offset;
        for (std::uint32_t h = 0; h < hq; ++h) {
          const std::uint32_t g = h / group;
          const float* qrow = qf + ((static_cast<std::size_t>(b) * sq + tq) * hq + h) * d;
          std::vector<double> scores(skv, -1e30);
          double mval = -1e30;
          for (std::uint32_t tk = 0; tk <= max_k; ++tk) {
            const uint16_t* krow = kh + ((static_cast<std::size_t>(b) * skv + tk) * hkv + g) * d;
            double dot = 0.0;
            for (std::uint32_t j = 0; j < d; ++j) dot += static_cast<double>(qrow[j]) * f16_bits_to_f32(krow[j]);
            scores[tk] = dot * scale;
            if (scores[tk] > mval) mval = scores[tk];
          }
          double denom = 0.0;
          for (std::uint32_t tk = 0; tk <= max_k; ++tk) {
            scores[tk] = std::exp(scores[tk] - mval);
            denom += scores[tk];
          }
          const float* orow = of + ((static_cast<std::size_t>(b) * sq + tq) * hq + h) * d;
          for (std::uint32_t j = 0; j < d; ++j) {
            double ref = 0.0;
            for (std::uint32_t tk = 0; tk <= max_k; ++tk) {
              const uint16_t* vrow = vh + ((static_cast<std::size_t>(b) * skv + tk) * hkv + g) * d;
              ref += (scores[tk] / denom) * f16_bits_to_f32(vrow[j]);
            }
            const double err = std::fabs(static_cast<double>(orow[j]) - ref);
            if (err > max_err) max_err = err;
          }
        }
      }
    }
    assert(max_err < 1e-3);
    assert(!mf_kfd_bridge_free(q_cpu, q_elems * sizeof(float)));
    assert(!mf_kfd_bridge_free(k_cpu, kv_elems * sizeof(uint16_t)));
    assert(!mf_kfd_bridge_free(v_cpu, kv_elems * sizeof(uint16_t)));
    assert(!mf_kfd_bridge_free(o_cpu, q_elems * sizeof(float)));
  }

  assert(!mf_kfd_bridge_shutdown());
  std::cout << "Registered C++ GEMM (W4 + Affine U4) and FlashAttention (causal GQA128) executed "
               "native outputs through common compute and runtime contracts\n";
}
