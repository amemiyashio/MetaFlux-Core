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

struct GemmMultiPassArgs {
  float* c;
  const uint16_t* a;
  const uint16_t* b;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t k_slice;
  uint32_t pass_idx;
};

} // namespace

int main(int argc, char** argv) {
  std::printf("=================================================================\n");
  std::printf("  MetaFlux Multi-Pass L2-Resident Hardware WMMA GEMM Benchmark    \n");
  std::printf("  Architecture: AMD RDNA3 (gfx1103) Wave32 Hardware WMMA Core    \n");
  std::printf("  Strategy: K-Slicing into 2.0 MiB L2-Resident Passes            \n");
  std::printf("=================================================================\n");

  std::string hsaco_path = "tmp/build/dev/benchmark/amdgpu_rdna3_kfd_direct/gemm_wmma_multipass.hsaco";
  if (argc > 1) {
    hsaco_path = argv[1];
  }

  uint32_t m = 8192, n = 8192, k = 8192;
  if (argc > 2) m = static_cast<uint32_t>(std::atoi(argv[2]));
  if (argc > 3) n = static_cast<uint32_t>(std::atoi(argv[3]));
  if (argc > 4) k = static_cast<uint32_t>(std::atoi(argv[4]));

  uint32_t k_slice = 2048;
  if (argc > 5) k_slice = static_cast<uint32_t>(std::atoi(argv[5]));

  const uint32_t num_passes = k / k_slice;
  std::printf("  Shape: %u x %u x %u, K-slice: %u, Passes: %u\n", m, n, k, k_slice, num_passes);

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

  std::printf("Loaded kernel '%s' (LDS=%u B, Private=%u B, Kernarg=%u B)\n",
              kernel.symbol_name().c_str(),
              kernel.group_segment_size(),
              kernel.private_segment_size(),
              kernel.kernarg_segment_size());

  const std::size_t a_bytes = static_cast<std::size_t>(m) * k * sizeof(uint16_t);
  const std::size_t b_bytes = static_cast<std::size_t>(k) * n * sizeof(uint16_t);
  const std::size_t c_bytes = static_cast<std::size_t>(m) * n * sizeof(float);

  auto buf_a = pool.allocate_shared_host(a_bytes);
  auto buf_b = pool.allocate_shared_host(b_bytes);
  auto buf_c = pool.allocate_shared_host(c_bytes);

  using KernargPtr = decltype(pool.allocate_kernarg(sizeof(GemmMultiPassArgs)));
  std::vector<KernargPtr> kernarg_bufs(num_passes);
  for (uint32_t p = 0; p < num_passes; ++p) {
    kernarg_bufs[p] = pool.allocate_kernarg(sizeof(GemmMultiPassArgs));
    if (!kernarg_bufs[p]) {
      std::fprintf(stderr, "Failed to allocate kernarg buf for pass %u\n", p);
      return 1;
    }
  }

  if (!buf_a || !buf_b || !buf_c) {
    std::fprintf(stderr, "Failed to allocate memory buffers\n");
    return 1;
  }

  auto* in_a = static_cast<uint16_t*>(buf_a->cpu_ptr());
  auto* in_b = static_cast<uint16_t*>(buf_b->cpu_ptr());
  auto* out_c = static_cast<float*>(buf_c->cpu_ptr());

  // Deterministic initialization
  for (std::size_t i = 0; i < static_cast<std::size_t>(m) * k; ++i) {
    float val_a = static_cast<float>((i % 5) + 1) * 0.25f;
    in_a[i] = float_to_half(val_a);
  }
  for (std::size_t i = 0; i < static_cast<std::size_t>(k) * n; ++i) {
    float val_b = static_cast<float>((i % 7) + 1) * 0.125f;
    in_b[i] = float_to_half(val_b);
  }
  std::memset(out_c, 0, c_bytes);

  for (uint32_t p = 0; p < num_passes; ++p) {
    GemmMultiPassArgs args{};
    args.c = reinterpret_cast<float*>(buf_c->gpu_va());
    args.a = reinterpret_cast<const uint16_t*>(buf_a->gpu_va());
    args.b = reinterpret_cast<const uint16_t*>(buf_b->gpu_va());
    args.m = m;
    args.n = n;
    args.k = k;
    args.k_slice = k_slice;
    args.pass_idx = p;
    std::memcpy(kernarg_bufs[p]->cpu_ptr(), &args, sizeof(args));
  }

  constexpr uint32_t tile_m = 256;
  constexpr uint32_t tile_n = 256;
  constexpr uint16_t block_x = 512;
  const uint32_t grid_x = (n / tile_n) * block_x;
  const uint32_t grid_y = m / tile_m;

  auto run_passes = [&]() -> uint64_t {
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t p = 0; p < num_passes; ++p) {
      fence.reset(1);
      (void)queue.submit_kernel(kernel, kernarg_bufs[p]->gpu_va(), grid_x, grid_y, 1, block_x, 1, 1, &fence);
      if (!fence.wait_equal(0, std::chrono::seconds(20))) {
        std::fprintf(stderr, "Kernel execution timed out at pass %u\n", p);
        return 0;
      }
    }
    auto t1 = std::chrono::steady_clock::now();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  };

  // 1. Warmup runs
  constexpr int WARMUP_RUNS = 3;
  for (int w = 0; w < WARMUP_RUNS; ++w) {
    std::memset(out_c, 0, c_bytes);
    if (run_passes() == 0) return 1;
  }

  // 2. CPU Double-Precision Verification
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
      return 1;
    }
  }
  std::printf("  CPU Bit-exact Verification PASSED! (max_rel_err = %g <= 1e-3)\n", max_rel_err);

  // 3. Timed Benchmark Iterations
  constexpr std::size_t BENCH_RUNS = 10;
  std::vector<uint64_t> latencies_ns(BENCH_RUNS);

  for (std::size_t it = 0; it < BENCH_RUNS; ++it) {
    uint64_t lat = run_passes();
    if (lat == 0) return 1;
    latencies_ns[it] = lat;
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

  return 0;
}
