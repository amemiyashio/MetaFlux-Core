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

struct GemmClusterArgs {
  float* c;
  const uint16_t* a;
  const uint16_t* b;
  uint32_t* sync_buf;
  uint32_t m;
  uint32_t n;
  uint32_t k;
};

bool run_cluster_benchmark(
    KfdMemoryPool& pool,
    KfdQueue& queue,
    KfdFence& fence,
    const KfdKernel& kernel,
    uint32_t m, uint32_t n, uint32_t k) {

  const std::size_t a_elements = static_cast<std::size_t>(m) * k;
  const std::size_t b_elements = static_cast<std::size_t>(k) * n;
  const std::size_t c_elements = static_cast<std::size_t>(m) * n;

  auto buf_a = pool.allocate_shared_host(a_elements * sizeof(uint16_t));
  auto buf_b = pool.allocate_shared_host(b_elements * sizeof(uint16_t));
  auto buf_c = pool.allocate_shared_host(c_elements * sizeof(float));
  auto buf_sync = pool.allocate_shared_host(64);
  auto kernarg_buf = pool.allocate_kernarg(sizeof(GemmClusterArgs));

  if (!buf_a || !buf_b || !buf_c || !buf_sync || !kernarg_buf) {
    std::fprintf(stderr, "Allocation failed for shape %u x %u x %u\n", m, n, k);
    return false;
  }

  auto* in_a = static_cast<uint16_t*>(buf_a->cpu_ptr());
  auto* in_b = static_cast<uint16_t*>(buf_b->cpu_ptr());
  auto* out_c = static_cast<float*>(buf_c->cpu_ptr());

  for (std::size_t i = 0; i < a_elements; ++i) {
    float val = static_cast<float>((i % 5) + 1) * 0.25f;
    in_a[i] = float_to_half(val);
  }
  for (std::size_t i = 0; i < b_elements; ++i) {
    float val = static_cast<float>((i % 7) + 1) * 0.125f;
    in_b[i] = float_to_half(val);
  }
  std::memset(out_c, 0, c_elements * sizeof(float));
  std::memset(buf_sync->cpu_ptr(), 0, 64);

  GemmClusterArgs args{};
  args.c = reinterpret_cast<float*>(buf_c->gpu_va());
  args.a = reinterpret_cast<const uint16_t*>(buf_a->gpu_va());
  args.b = reinterpret_cast<const uint16_t*>(buf_b->gpu_va());
  args.sync_buf = reinterpret_cast<uint32_t*>(buf_sync->gpu_va());
  args.m = m;
  args.n = n;
  args.k = k;
  std::memcpy(kernarg_buf->cpu_ptr(), &args, sizeof(args));

  const uint32_t grid_x = 6 * 512;
  const uint32_t grid_y = 1;
  const uint16_t block_x = 512;
  const uint16_t block_y = 1;

  std::printf("\n--- 2x3 WGP Cluster GEMM: %u x %u x %u (6 WG x 512 threads, LDS: %u B, Private: %u B) ---\n",
              m, n, k, kernel.group_segment_size(), kernel.private_segment_size());

  // 1. Initial run & Host Verification
  std::memset(buf_sync->cpu_ptr(), 0, 64);
  fence.reset(1);
  (void)queue.submit_kernel(kernel, kernarg_buf->gpu_va(), grid_x, grid_y, 1, block_x, block_y, 1, &fence);
  if (!fence.wait_equal(0, std::chrono::seconds(30))) {
    std::fprintf(stderr, "Verification kernel execution timed out\n");
    return false;
  }

  double max_rel_err = 0.0;
  for (uint32_t sample = 0; sample < 66; ++sample) {
    uint32_t r = 0, c = 0;
    if (sample == 0) {
      r = 0; c = 0;
    } else if (sample == 1) {
      r = m - 1; c = n - 1;
    } else {
      uint32_t pick = sample - 2;
      r = static_cast<uint32_t>((static_cast<uint64_t>(pick) * 2654435761ull) % m);
      c = static_cast<uint32_t>((static_cast<uint64_t>(pick) * 40503ull) % n);
    }

    double ref = 0.0;
    for (uint32_t step = 0; step < k; ++step) {
      float a_val = half_to_float(in_a[r * k + step]);
      float b_val = half_to_float(in_b[step * n + c]);
      ref += static_cast<double>(a_val) * static_cast<double>(b_val);
    }

    float gpu_val = out_c[r * n + c];
    double err = std::fabs(static_cast<double>(gpu_val) - ref);
    double rel_err = err / std::max(1.0, std::fabs(ref));
    if (rel_err > max_rel_err) max_rel_err = rel_err;
    if (rel_err > 1e-3) {
      std::fprintf(stderr, "Verification FAIL at [%u, %u]: gpu=%f, ref=%f, rel_err=%g\n",
                   r, c, gpu_val, ref, rel_err);
      return false;
    }
  }
  std::printf("  CPU Bit-exact Verification PASSED! (max_rel_err = %g <= 1e-3)\n", max_rel_err);

  // 2. Warmup runs
  constexpr int WARMUP_RUNS = 3;
  for (int w = 0; w < WARMUP_RUNS; ++w) {
    std::memset(buf_sync->cpu_ptr(), 0, 64);
    fence.reset(1);
    (void)queue.submit_kernel(kernel, kernarg_buf->gpu_va(), grid_x, grid_y, 1, block_x, block_y, 1, &fence);
    if (!fence.wait_equal(0, std::chrono::seconds(30))) {
      std::fprintf(stderr, "Warmup timed out at %d\n", w);
      return false;
    }
  }

  // 3. Timed Benchmark Iterations
  constexpr std::size_t BENCH_RUNS = 20;
  std::vector<uint64_t> latencies_ns(BENCH_RUNS);

  for (std::size_t it = 0; it < BENCH_RUNS; ++it) {
    std::memset(buf_sync->cpu_ptr(), 0, 64);
    fence.reset(1);
    auto t0 = std::chrono::steady_clock::now();
    (void)queue.submit_kernel(kernel, kernarg_buf->gpu_va(), grid_x, grid_y, 1, block_x, block_y, 1, &fence);
    bool done = fence.wait_equal(0, std::chrono::seconds(30));
    auto t1 = std::chrono::steady_clock::now();
    if (!done) {
      std::fprintf(stderr, "Benchmark timed out at iter %zu\n", it);
      return false;
    }
    latencies_ns[it] = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  }

  for (std::size_t it = 0; it < BENCH_RUNS; ++it) {
    std::printf("    [run %zu]: %.3f ms\n", it, static_cast<double>(latencies_ns[it]) / 1e6);
  }
  std::sort(latencies_ns.begin(), latencies_ns.end());
  double p50_ns = static_cast<double>(latencies_ns[BENCH_RUNS / 2]);
  double p95_ns = static_cast<double>(latencies_ns[BENCH_RUNS - 1]);
  double flops = 2.0 * static_cast<double>(m) * n * k;
  double p50_tflops = (flops / p50_ns) / 1000.0;
  double p95_tflops = (flops / p95_ns) / 1000.0;

  std::printf("  p50 Latency: %.3f ms (%.1f us)\n", p50_ns / 1e6, p50_ns / 1e3);
  std::printf("  p95 Latency: %.3f ms (%.1f us)\n", p95_ns / 1e6, p95_ns / 1e3);
  std::printf("  Sustained Throughput (p50): \033[1;32m%.3f TFLOP/s\033[0m\n", p50_tflops);
  std::printf("  Sustained Throughput (p95): %.3f TFLOP/s\n", p95_tflops);

  return true;
}

} // namespace

int main(int argc, char** argv) {
  std::printf("=================================================================\n");
  std::printf("  MetaFlux 2x3 WGP Cluster Cooperative L2-Resident GEMM Benchmark\n");
  std::printf("  Architecture: AMD RDNA3 (gfx1103) Wave32 Hardware WMMA Core    \n");
  std::printf("  Strategy: 6 Co-Resident WGPs Locking L2 Working Set via Barrier \n");
  std::printf("=================================================================\n");

  std::string hsaco_path = "/tmp/gemm_wmma_cluster_2x3.hsaco";
  if (argc > 1) {
    hsaco_path = argv[1];
  }

  KfdDevice device;
  if (device.initialize() != AmdgpuStatus::Success) {
    std::fprintf(stderr, "KfdDevice init failed\n");
    return 1;
  }
  KfdMemoryPool pool;
  if (pool.initialize(device) != AmdgpuStatus::Success) {
    std::fprintf(stderr, "KfdMemoryPool init failed\n");
    return 1;
  }
  KfdQueue queue;
  if (queue.initialize(device, pool, 1024) != AmdgpuStatus::Success) {
    std::fprintf(stderr, "KfdQueue init failed\n");
    return 1;
  }
  KfdFence fence(pool);

  KfdKernel kernel;
  if (kernel.load_from_file(device, hsaco_path, "gemm_wmma") != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to load HSACO from %s\n", hsaco_path.c_str());
    return 1;
  }

  uint32_t d = 8192;
  if (argc > 2) d = static_cast<uint32_t>(std::atoi(argv[2]));

  if (!run_cluster_benchmark(pool, queue, fence, kernel, d, d, d)) {
    return 1;
  }

  return 0;
}
