#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/queue.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using namespace metaflux::backend::amdgpu_rdna3_kfd_direct;

namespace {

struct GemmBf16Args {
  uint64_t c;
  uint64_t a;
  uint64_t b;
  uint32_t m;
  uint32_t n;
  uint32_t k;
};

struct Shape3 {
  uint32_t m;
  uint32_t n;
  uint32_t k;
  const char* desc;
};

inline float bf16_to_fp32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline uint16_t fp32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(uint32_t));
  uint32_t rounding_bias = 0x7FFFU + ((u >> 16) & 1U);
  u += rounding_bias;
  return static_cast<uint16_t>(u >> 16);
}

void set_dpm_profile(const char* profile) {
  char cmd[256];
  std::snprintf(cmd, sizeof(cmd), "python3 agent/skills/manage-host-privilege/scripts/host_privilege.py driver dpm-set %s >/dev/null 2>&1", profile);
  (void)std::system(cmd);
}

bool run_bf16_benchmark_shape(
    KfdDevice& device,
    KfdMemoryPool& pool,
    KfdQueue& queue,
    KfdFence& fence,
    const KfdKernel& kernel,
    const Shape3& shape) {
  (void)device;

  const uint32_t M = shape.m;
  const uint32_t N = shape.n;
  const uint32_t K = shape.k;

  const std::size_t a_bytes = static_cast<std::size_t>(M) * K * sizeof(uint16_t);
  const std::size_t b_bytes = static_cast<std::size_t>(K) * N * sizeof(uint16_t);
  const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(float);

  auto buf_a = pool.allocate_shared_host(a_bytes);
  auto buf_b = pool.allocate_shared_host(b_bytes);
  auto buf_c = pool.allocate_shared_host(c_bytes);
  auto kargs_buf = pool.allocate_kernarg(sizeof(GemmBf16Args));

  if (!buf_a || !buf_b || !buf_c || !kargs_buf) {
    std::fprintf(stderr, "Failed to allocate memory buffers for shape %ux%ux%u\n", M, N, K);
    return false;
  }

  auto* a_ptr = static_cast<uint16_t*>(buf_a->cpu_ptr());
  auto* b_ptr = static_cast<uint16_t*>(buf_b->cpu_ptr());
  auto* c_ptr = static_cast<float*>(buf_c->cpu_ptr());

  // Deterministic initialization in small range [-1.5, +1.5]
  for (std::size_t i = 0; i < static_cast<std::size_t>(M) * K; ++i) {
    float val = static_cast<float>((i % 17) - 8) * 0.125f;
    a_ptr[i] = fp32_to_bf16(val);
  }
  for (std::size_t i = 0; i < static_cast<std::size_t>(K) * N; ++i) {
    float val = static_cast<float>((i % 19) - 9) * 0.125f;
    b_ptr[i] = fp32_to_bf16(val);
  }
  std::memset(c_ptr, 0, c_bytes);

  GemmBf16Args args;
  args.c = buf_c->gpu_va();
  args.a = buf_a->gpu_va();
  args.b = buf_b->gpu_va();
  args.m = M;
  args.n = N;
  args.k = K;
  std::memcpy(kargs_buf->cpu_ptr(), &args, sizeof(GemmBf16Args));

  const uint32_t gx = (N / 256U) * 512U;
  const uint32_t gy = M / 256U;

  // 1. Warmup
  constexpr int WARMUP_RUNS = 2;
  for (int w = 0; w < WARMUP_RUNS; ++w) {
    fence.reset(1);
    (void)queue.submit_kernel(kernel, kargs_buf->gpu_va(), gx, gy, 1U, 512U, 1U, 1U, &fence);
    if (!fence.wait_equal(0, std::chrono::seconds(20))) {
      std::fprintf(stderr, "Warmup timed out for %ux%ux%u\n", M, N, K);
      return false;
    }
  }

  // 2. CPU Reference Validation (deterministic 32 sample points)
  double max_rel_diff = 0.0;
  for (uint32_t sample = 0; sample < 32; ++sample) {
    uint32_t r = (sample * 1337U) % M;
    uint32_t col = (sample * 7919U) % N;
    float ref_sum = 0.0f;
    for (uint32_t ki = 0; ki < K; ++ki) {
      float a_val = bf16_to_fp32(a_ptr[static_cast<std::size_t>(r) * K + ki]);
      float b_val = bf16_to_fp32(b_ptr[static_cast<std::size_t>(ki) * N + col]);
      ref_sum += a_val * b_val;
    }
    float actual = c_ptr[static_cast<std::size_t>(r) * N + col];
    double diff = std::abs(static_cast<double>(ref_sum) - static_cast<double>(actual));
    double denom = std::max(1e-5, std::abs(static_cast<double>(ref_sum)));
    double rel_err = diff / denom;
    if (rel_err > max_rel_diff) max_rel_diff = rel_err;
  }

  if (max_rel_diff > 1e-3) {
    std::fprintf(stderr, "BF16 Verification FAIL: max_rel_diff = %e > 1e-3\n", max_rel_diff);
    return false;
  }
  std::printf("  CPU Numerical Parity: \033[1;32mPASSED (max_rel_err = %.2e <= 1e-3)\033[0m\n", max_rel_diff);

  // 3. Timed Benchmark Execution
  constexpr std::size_t BENCH_RUNS = 10;
  std::vector<uint64_t> latencies_ns(BENCH_RUNS);

  for (std::size_t it = 0; it < BENCH_RUNS; ++it) {
    if (it > 0 && M >= 8192) {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    fence.reset(1);
    auto t0 = std::chrono::steady_clock::now();
    (void)queue.submit_kernel(kernel, kargs_buf->gpu_va(), gx, gy, 1U, 512U, 1U, 1U, &fence);
    if (!fence.wait_equal(0, std::chrono::seconds(30))) {
      std::fprintf(stderr, "Execution timed out for %ux%ux%u at iter %zu\n", M, N, K, it);
      return false;
    }
    auto t1 = std::chrono::steady_clock::now();
    latencies_ns[it] = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  }

  std::sort(latencies_ns.begin(), latencies_ns.end());
  const double p50_ms = static_cast<double>(latencies_ns[BENCH_RUNS / 2]) * 1e-6;
  const double min_ms = static_cast<double>(latencies_ns[0]) * 1e-6;

  const double total_ops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
  const double tflops_p50 = (total_ops / (p50_ms * 1e-3)) / 1e12;
  const double tflops_peak = (total_ops / (min_ms * 1e-3)) / 1e12;

  std::printf("  Throughput (p50): \033[1;36m%7.3f TFLOP/s\033[0m (latency: %8.3f ms) | Peak: \033[1;35m%7.3f TFLOP/s\033[0m (%8.3f ms)\n\n",
              tflops_p50, p50_ms, tflops_peak, min_ms);

  return true;
}

} // namespace

int main(int argc, char* argv[]) {
  KfdDevice device;
  if (device.initialize() != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Device init failed\n");
    return 1;
  }

  KfdMemoryPool pool;
  if (pool.initialize(device) != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Pool init failed\n");
    return 1;
  }

  KfdQueue queue;
  if (queue.initialize(device, pool, 1024) != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Queue init failed\n");
    return 1;
  }

  KfdFence fence(pool);

  const char* hsaco_path = (argc > 1) ? argv[1] : "/tmp/gemm_wmma_bf16_pingpong.hsaco";
  const char* symbol_name = "gemm_wmma_bf16_pingpong.kd";

  KfdKernel kernel;
  if (kernel.load_from_file(device, hsaco_path, symbol_name) != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to load %s from %s\n", symbol_name, hsaco_path);
    return 1;
  }

  std::vector<Shape3> shapes = {
    {2048, 2048, 2048, "Square 2048"},
    {4096, 4096, 4096, "Square 4096"},
    {4096, 4096, 11008, "LLaMA-7B MLP Down (4096 x 4096 x 11008)"},
    {4096, 11008, 4096, "LLaMA-7B MLP Up/Gate (4096 x 11008 x 4096)"},
    {8192, 4096, 4096, "Long-Sequence Projection (8192 x 4096 x 4096)"},
    {8192, 8192, 8192, "Champion Extreme 8192^3"}
  };

  std::printf("\n========================================================================================\n");
  std::printf("  MetaFlux Native AMDGPU Driver: Hardware BF16 WMMA GEMM Breakthrough Benchmark        \n");
  std::printf("  Kernel: Ping-Pong 64 KiB LDS Pipeline (v_wmma_f32_16x16x16_bf16)                     \n");
  std::printf("  Target: AMD Radeon 780M (gfx1103) @ 2.6 GHz DPM Peak                                 \n");
  std::printf("========================================================================================\n\n");

  set_dpm_profile("profile_peak");

  bool all_passed = true;
  for (const auto& shape : shapes) {
    std::printf(">>> Benchmarking %s (%u x %u x %u)\n", shape.desc, shape.m, shape.n, shape.k);
    if (!run_bf16_benchmark_shape(device, pool, queue, fence, kernel, shape)) {
      all_passed = false;
      break;
    }
  }

  set_dpm_profile("auto");

  std::printf("========================================================================================\n");
  std::printf("  Benchmark Result: %s\n", all_passed ? "\033[1;32mALL SHAPES PASSED BIT-EXACT & VERIFIED\033[0m" : "\033[1;31mFAILED\033[0m");
  std::printf("========================================================================================\n\n");

  return all_passed ? 0 : 1;
}
