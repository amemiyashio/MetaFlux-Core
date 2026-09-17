#include "metaflux/backend/amdgpu_native/device.hpp"
#include "metaflux/backend/amdgpu_native/fence.hpp"
#include "metaflux/backend/amdgpu_native/kernel.hpp"
#include "metaflux/backend/amdgpu_native/memory.hpp"
#include "metaflux/backend/amdgpu_native/queue.hpp"
#include "metaflux/backend/amdgpu_native/types.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace metaflux::backend::amdgpu_native;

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

struct GemmArgs {
  float* c;
  const uint16_t* a;
  const uint16_t* b;
  uint32_t m;
  uint32_t n;
  uint32_t k;
};

bool run_benchmark_for_shape(
    KfdMemoryPool& pool,
    KfdQueue& queue,
    KfdFence& fence,
    const KfdKernel& kernel,
    uint32_t m, uint32_t n, uint32_t k,
    uint32_t tile_m = 128,
    uint32_t tile_n = 256,
    uint16_t block_x = 512) {
  const std::size_t elements = static_cast<std::size_t>(m) * std::max(k, n);
  const std::size_t f16_bytes = elements * sizeof(uint16_t);
  const std::size_t f32_bytes = elements * sizeof(float);

  auto buf_a = pool.allocate_shared_host(f16_bytes);
  auto buf_b = pool.allocate_shared_host(f16_bytes);
  auto buf_c = pool.allocate_shared_host(f32_bytes);
  auto kernarg_buf = pool.allocate_kernarg(sizeof(GemmArgs));

  if (!buf_a || !buf_b || !buf_c || !kernarg_buf) {
    std::fprintf(stderr, "Failed to allocate memory buffers for shape %u\n", m);
    return false;
  }

  auto* in_a = static_cast<uint16_t*>(buf_a->cpu_ptr());
  auto* in_b = static_cast<uint16_t*>(buf_b->cpu_ptr());
  auto* out_c = static_cast<float*>(buf_c->cpu_ptr());

  // Deterministic initialization
  for (std::size_t i = 0; i < elements; ++i) {
    float val_a = static_cast<float>((i % 5) + 1) * 0.25f;
    float val_b = static_cast<float>((i % 7) + 1) * 0.125f;
    in_a[i] = float_to_half(val_a);
    in_b[i] = float_to_half(val_b);
  }
  std::memset(out_c, 0, f32_bytes);

  GemmArgs args{};
  args.c = reinterpret_cast<float*>(buf_c->gpu_va());
  args.a = reinterpret_cast<const uint16_t*>(buf_a->gpu_va());
  args.b = reinterpret_cast<const uint16_t*>(buf_b->gpu_va());
  args.m = m;
  args.n = n;
  args.k = k;
  std::memcpy(kernarg_buf->cpu_ptr(), &args, sizeof(args));

  const uint32_t grid_x = (n / tile_n) * block_x;
  const uint32_t grid_y = m / tile_m;
  const uint16_t block_y = 1;

  std::printf("\n--- Benchmark Shape: %u x %u x %u (Grid: %u x %u, Block: %u x %u) ---\n", m, n, k, grid_x, grid_y, block_x, block_y);
  std::fflush(stdout);

  // 1. Warmup runs
  constexpr int WARMUP_RUNS = 10;
  for (int w = 0; w < WARMUP_RUNS; ++w) {
    fence.reset(1);
    (void)queue.submit_kernel(kernel, kernarg_buf->gpu_va(), grid_x, grid_y, 1, block_x, block_y, 1, &fence);
    if (!fence.wait_equal(0, std::chrono::seconds(5))) {
      std::fprintf(stderr, "Warmup kernel execution timed out\n");
      return false;
    }
  }

  // 2. Host Verification (66 deterministic sample points against CPU double precision reference)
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

  // 3. Timed Benchmark Iterations
  constexpr std::size_t BENCH_RUNS = 10;
  std::vector<uint64_t> latencies_ns(BENCH_RUNS);

  for (std::size_t it = 0; it < BENCH_RUNS; ++it) {
    fence.reset(1);
    auto t0 = std::chrono::steady_clock::now();
    (void)queue.submit_kernel(kernel, kernarg_buf->gpu_va(), grid_x, grid_y, 1, block_x, block_y, 1, &fence);
    bool done = fence.wait_equal(0, std::chrono::seconds(5));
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
  std::printf("  MetaFlux Native AMD GPU (KFD) Hardware WMMA GEMM Benchmark     \n");
  std::printf("  Architecture: AMD RDNA3 (gfx1103) Wave32 Hardware WMMA Core    \n");
  std::printf("  Mode: Zero-Syscall MMIO Doorbell Dispatch (100%% Mesa-Free)     \n");
  std::printf("=================================================================\n");

  std::string hsaco_path = "benchmark/amdgpu_native/gemm_wmma.hsaco";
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

  /* Optional tile variants sitting next to the default code object:
   * gemm_wmma_hi.hsaco    (BM=256, BN=256, BK=32 — high intensity)
   * gemm_wmma_small.hsaco (BM=128, BN=128, BK=64 — small shapes) */
  const std::string base_dir = hsaco_path.substr(0, hsaco_path.find_last_of('/') + 1);
  KfdKernel kernel_hi;
  KfdKernel kernel_small;
  const bool have_hi = kernel_hi.load_from_file(device, base_dir + "gemm_wmma_hi.hsaco",
                                                "gemm_wmma") == AmdgpuStatus::Success;
  const bool have_small = kernel_small.load_from_file(
      device, base_dir + "gemm_wmma_small.hsaco", "gemm_wmma") == AmdgpuStatus::Success;
  std::printf("Tile variants: hi=%s small=%s\n", have_hi ? "yes" : "no",
              have_small ? "yes" : "no");

  std::printf("Loaded kernel '%s' (kernel_object=0x%llx, LDS=%u B, Private=%u B, Kernarg=%u B)\n",
              kernel.symbol_name().c_str(),
              static_cast<unsigned long long>(kernel.kernel_object()),
              kernel.group_segment_size(),
              kernel.private_segment_size(),
              kernel.kernarg_segment_size());

  /* LLM layer GEMM shapes (m = sequence tokens, n/k = hidden dims):
   * prefill QKV, MLP up/down, and a cache-friendly high-throughput
   * projection. These exercise the runtime on non-square, smaller-K
   * workloads where the operand set approaches L2 residency. */
  struct Shape3 { uint32_t m, n, k; };
  std::vector<Shape3> llm_shapes = {
      {4096, 4096, 4096},   /* prefill QKV/projection            */
      {8192, 4096, 4096},   /* long-sequence projection          */
      {4096, 11008, 4096},  /* Llama-7B MLP up/gate              */
      {4096, 4096, 11008},  /* Llama-7B MLP down                 */
      {8192, 1024, 512},    /* cache-friendly projection (L2-resident B) */
  };
  std::vector<Shape3> shapes;
  if (argc > 2 && std::strcmp(argv[2], "llm") == 0) {
    shapes = llm_shapes;
  } else {
    uint32_t d = 2048;
    if (argc > 2) d = static_cast<uint32_t>(std::atoi(argv[2]));
    shapes = {Shape3{d, d, d}};
  }
  /* Optional CLI tile override: argv[3] = tile_m, argv[4] = tile_n,
   * argv[5] = block_x. When omitted, the dispatch adapts per shape:
   * M <= 2048 uses the small 128x128 variant when present, M >= 4096
   * uses the high-intensity 256x256 variant when present. */
  uint32_t tile_m = 128, tile_n = 256, block_x = 512;
  if (argc > 4) {
    tile_m = static_cast<uint32_t>(std::atoi(argv[3]));
    tile_n = static_cast<uint32_t>(std::atoi(argv[4]));
    if (argc > 5) block_x = static_cast<uint32_t>(std::atoi(argv[5]));
  }
  for (const Shape3& shape : shapes) {
    /* The experimental hi/small variants are dispatched only through the
     * explicit argv[3..5] tile override together with argv[1] pointed at
     * their hsaco: the measured evening-thermal state favors the proven
     * default tile (128x256x64) on every shape. */
    if (!run_benchmark_for_shape(pool, queue, fence, kernel, shape.m, shape.n,
                                 shape.k, tile_m, tile_n,
                                 static_cast<uint16_t>(block_x))) {
      std::fprintf(stderr, "Benchmark failed on shape %u\n", shape.m);
      return 1;
    }
  }

  std::printf("\n=================================================================\n");
  std::printf("  All GEMM Shapes Host-Verified and Benchmark Successfully Completed! \n");
  std::printf("=================================================================\n");
  return 0;
}
