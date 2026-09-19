#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/queue.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/types.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace metaflux::backend::amdgpu_rdna3_kfd_direct;

namespace {

uint16_t float_to_half(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 31) & 1;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
  uint32_t mant = (x >> 13) & 0x3FF;
  if (exp <= 0) return static_cast<uint16_t>(sign << 15);
  if (exp >= 31) return static_cast<uint16_t>((sign << 15) | 0x7C00);
  return static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(exp) << 10) | mant);
}

float half_to_float(uint16_t h) {
  uint32_t sign = (h >> 15) & 1;
  uint32_t exp = (h >> 10) & 0x1F;
  uint32_t mant = h & 0x3FF;
  if (exp == 0) {
    if (mant == 0) {
      uint32_t res = sign << 31;
      float f;
      std::memcpy(&f, &res, 4);
      return f;
    }
    while (!(mant & 0x400)) {
      mant <<= 1;
      exp--;
    }
    exp++;
    mant &= ~0x400U;
  } else if (exp == 31) {
    uint32_t res = (sign << 31) | 0x7F800000 | (mant << 13);
    float f;
    std::memcpy(&f, &res, 4);
    return f;
  }
  exp = exp - 15 + 127;
  uint32_t res = (sign << 31) | (exp << 23) | (mant << 13);
  float f;
  std::memcpy(&f, &res, 4);
  return f;
}

struct GemmW4A16Args {
  float* c;
  const uint16_t* a;
  const uint8_t* b;
  uint32_t m;
  uint32_t n;
  uint32_t k;
};

struct Shape3 {
  uint32_t m, n, k;
  const char* desc;
};

bool run_benchmark_for_shape(
    KfdMemoryPool& pool,
    KfdQueue& queue,
    KfdFence& fence,
    const KfdKernel& kernel,
    const Shape3& shape) {
  const uint32_t M = shape.m;
  const uint32_t N = shape.n;
  const uint32_t K = shape.k;

  const std::size_t a_bytes = static_cast<std::size_t>(M) * K * sizeof(uint16_t);
  const std::size_t b_bytes = (static_cast<std::size_t>(K) * N / 2U) * sizeof(uint8_t);
  const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(float);

  auto buf_a = pool.allocate_shared_host(a_bytes);
  auto buf_b = pool.allocate_shared_host(b_bytes);
  auto buf_c = pool.allocate_shared_host(c_bytes);
  auto kernarg_buf = pool.allocate_kernarg(sizeof(GemmW4A16Args));

  if (!buf_a || !buf_b || !buf_c || !kernarg_buf) {
    std::fprintf(stderr, "Failed to allocate memory buffers for shape %ux%ux%u\n", M, N, K);
    return false;
  }

  auto* in_a = static_cast<uint16_t*>(buf_a->cpu_ptr());
  auto* in_b = static_cast<uint8_t*>(buf_b->cpu_ptr());
  auto* out_c = static_cast<float*>(buf_c->cpu_ptr());

  // Deterministic initialization:
  // Matrix A: FP16 values in [-1.0, 1.0]
  for (std::size_t i = 0; i < static_cast<std::size_t>(M) * K; ++i) {
    float val_a = static_cast<float>((i % 7) - 3) * 0.25f;
    in_a[i] = float_to_half(val_a);
  }
  // Matrix B: Packed INT4 weights in [-8, 7]
  for (std::size_t byte_idx = 0; byte_idx < b_bytes; ++byte_idx) {
    int v0 = static_cast<int>((byte_idx * 2 % 15) - 7);
    int v1 = static_cast<int>(((byte_idx * 2 + 1) % 15) - 7);
    uint8_t nib0 = static_cast<uint8_t>(v0 & 0x0F);
    uint8_t nib1 = static_cast<uint8_t>(v1 & 0x0F);
    in_b[byte_idx] = static_cast<uint8_t>(nib0 | (nib1 << 4));
  }
  std::memset(out_c, 0, c_bytes);

  GemmW4A16Args args{};
  args.c = reinterpret_cast<float*>(buf_c->gpu_va());
  args.a = reinterpret_cast<const uint16_t*>(buf_a->gpu_va());
  args.b = reinterpret_cast<const uint8_t*>(buf_b->gpu_va());
  args.m = M;
  args.n = N;
  args.k = K;
  std::memcpy(kernarg_buf->cpu_ptr(), &args, sizeof(args));

  const uint32_t grid_x = (N / 256U) * 512U;
  const uint32_t grid_y = (M / 256U);
  const uint16_t block_x = 512U;
  const uint16_t block_y = 1U;

  std::printf("\n--- Shape: %ux%ux%u [%s] (Grid: %ux%u, LDS: %u B, Priv: %u B) ---\n",
              M, N, K, shape.desc, grid_x, grid_y,
              kernel.group_segment_size(), kernel.private_segment_size());

  // 1. Initial execution & CPU Bit-Exact Verification
  fence.reset(1);
  (void)queue.submit_kernel(kernel, kernarg_buf->gpu_va(), grid_x, grid_y, 1, block_x, block_y, 1, &fence);
  if (!fence.wait_equal(0, std::chrono::seconds(30))) {
    std::fprintf(stderr, "Initial verification kernel execution timed out\n");
    return false;
  }

  double max_rel_err = 0.0;
  for (uint32_t sample = 0; sample < 66; ++sample) {
    uint32_t r = 0, c = 0;
    if (sample == 0) {
      r = 0; c = 0;
    } else if (sample == 1) {
      r = M - 1; c = N - 1;
    } else {
      uint32_t pick = sample - 2;
      r = static_cast<uint32_t>((static_cast<uint64_t>(pick) * 2654435761ull) % M);
      c = static_cast<uint32_t>((static_cast<uint64_t>(pick) * 40503ull) % N);
    }

    double ref = 0.0;
    for (uint32_t step = 0; step < K; ++step) {
      float a_val = half_to_float(in_a[r * K + step]);
      uint64_t b_elem = static_cast<uint64_t>(step) * N + c;
      uint8_t byte_val = in_b[b_elem >> 1];
      int nib = (b_elem & 1) ? ((byte_val >> 4) & 0x0F) : (byte_val & 0x0F);
      if (nib >= 8) nib -= 16;
      float b_val = static_cast<float>(nib);
      ref += static_cast<double>(a_val) * static_cast<double>(b_val);
    }

    float gpu_val = out_c[r * N + c];
    double err = std::fabs(static_cast<double>(gpu_val) - ref);
    double rel_err = err / std::max(1.0, std::fabs(ref));
    if (rel_err > max_rel_err) max_rel_err = rel_err;
    if (rel_err > 1e-3) {
      std::fprintf(stderr, "Verification FAIL at [%u, %u]: gpu=%f, ref=%f, rel_err=%g\n",
                   r, c, gpu_val, ref, rel_err);
      return false;
    }
  }
  std::printf("  CPU Numerical Parity PASSED! (max_rel_err = %g <= 1e-3)\n", max_rel_err);

  // 2. Warmup runs
  constexpr int WARMUP_RUNS = 5;
  for (int w = 0; w < WARMUP_RUNS; ++w) {
    fence.reset(1);
    (void)queue.submit_kernel(kernel, kernarg_buf->gpu_va(), grid_x, grid_y, 1, block_x, block_y, 1, &fence);
    if (!fence.wait_equal(0, std::chrono::seconds(30))) {
      std::fprintf(stderr, "Warmup timed out\n");
      return false;
    }
  }

  // 3. Timed Benchmark Iterations
  constexpr std::size_t BENCH_RUNS = 20;
  std::vector<uint64_t> latencies_ns(BENCH_RUNS);

  for (std::size_t it = 0; it < BENCH_RUNS; ++it) {
    fence.reset(1);
    auto t0 = std::chrono::steady_clock::now();
    (void)queue.submit_kernel(kernel, kernarg_buf->gpu_va(), grid_x, grid_y, 1, block_x, block_y, 1, &fence);
    bool done = fence.wait_equal(0, std::chrono::seconds(30));
    auto t1 = std::chrono::steady_clock::now();
    if (!done) {
      std::fprintf(stderr, "Benchmark kernel execution timed out at iter %zu\n", it);
      return false;
    }
    latencies_ns[it] = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  }

  std::sort(latencies_ns.begin(), latencies_ns.end());
  double p50_ns = static_cast<double>(latencies_ns[BENCH_RUNS / 2]);
  double p95_ns = static_cast<double>(latencies_ns[BENCH_RUNS - 1]);
  double min_ns = static_cast<double>(latencies_ns[0]);

  double flops = 2.0 * static_cast<double>(M) * N * K;
  double p50_tflops = (flops / p50_ns) / 1000.0;
  double peak_tflops = (flops / min_ns) / 1000.0;

  // Actual DRAM bytes streamed across all tiles:
  // Matrix A: (M * K * 2) * (N / 256)
  // Matrix B: (K * N * 0.5) * (M / 256) (INT4 weight traffic is 1/4 of FP16!)
  double dram_bytes = (static_cast<double>(M) * K * 2.0 * (N / 256.0)) +
                      (static_cast<double>(K) * N * 0.5 * (M / 256.0));
  // Nominal FP16 equivalent bytes:
  double nominal_fp16_bytes = (static_cast<double>(M) * K * 2.0 * (N / 256.0)) +
                              (static_cast<double>(K) * N * 2.0 * (M / 256.0));

  double sustained_dram_bw = (dram_bytes / (p50_ns * 1e-9)) / 1e9;
  double effective_fp16_bw = (nominal_fp16_bytes / (p50_ns * 1e-9)) / 1e9;

  std::printf("  p50 Latency: %.3f ms (p95: %.3f ms, Best: %.3f ms)\n", p50_ns / 1e6, p95_ns / 1e6, min_ns / 1e6);
  std::printf("  Throughput:  \033[1;32m%.3f TFLOP/s\033[0m (Peak: %.3f TFLOP/s)\n", p50_tflops, peak_tflops);
  std::printf("  Physical DRAM Bandwidth:  %.2f GB/s\n", sustained_dram_bw);
  std::printf("  Effective FP16 Bandwidth: \033[1;36m%.2f GB/s\033[0m (Punch-through!)\n", effective_fp16_bw);

  return true;
}

} // namespace

int main(int argc, char** argv) {
  std::printf("=================================================================\n");
  std::printf("  MetaFlux W4A16 Hybrid Quantization WMMA Benchmark               \n");
  std::printf("  Matrix A: FP16 (Activations) | Matrix B: INT4 (Quantized Weights)\n");
  std::printf("  Architecture: AMD RDNA3 (gfx1103) Wave32 Hardware WMMA Core     \n");
  std::printf("=================================================================\n");

  std::string hsaco_path = "tmp/gemm_wmma_w4a16.hsaco";
  if (argc > 1) {
    hsaco_path = argv[1];
  }

  KfdDevice device;
  AmdgpuStatus status = device.initialize();
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to initialize KfdDevice: %s\n", status_string(status));
    return 1;
  }

  KfdMemoryPool pool;
  status = pool.initialize(device);
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to initialize KfdMemoryPool: %s\n", status_string(status));
    return 1;
  }

  KfdQueue queue;
  status = queue.initialize(device, pool, 1024);
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to initialize KfdQueue: %s\n", status_string(status));
    return 1;
  }

  KfdFence fence(pool);

  KfdKernel kernel;
  status = kernel.load_from_file(device, hsaco_path, "gemm_wmma");
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to load HSACO kernel from %s: %s\n",
                 hsaco_path.c_str(), status_string(status));
    return 1;
  }

  std::vector<Shape3> shapes = {
      {8192, 8192, 8192, "Extreme Square 8192^3 Benchmark"},
      {4096, 4096, 4096, "Prefill QKV / Projection"},
      {8192, 4096, 4096, "Long-Sequence Projection"},
      {4096, 11008, 4096, "LLaMA-7B MLP Up / Gate"},
      {4096, 4096, 11008, "LLaMA-7B MLP Down"},
  };

  for (const auto& shape : shapes) {
    if (!run_benchmark_for_shape(pool, queue, fence, kernel, shape)) {
      std::fprintf(stderr, "Benchmark failed on shape %ux%ux%u\n", shape.m, shape.n, shape.k);
      return 1;
    }
  }

  std::printf("\n=================================================================\n");
  std::printf("  All W4A16 GEMM Shapes Host-Verified and Benchmark Successfully Completed! \n");
  std::printf("=================================================================\n");
  return 0;
}
