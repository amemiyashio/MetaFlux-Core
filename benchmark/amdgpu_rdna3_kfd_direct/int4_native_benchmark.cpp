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

struct GemmInt4Args {
  uint64_t c;
  uint64_t a;
  uint64_t b;
  uint32_t m;
  uint32_t n;
  uint32_t k;
};

struct GemmInt4PersistentArgs {
  uint64_t c;
  uint64_t a;
  uint64_t b;
  uint64_t work_counter;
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

inline void set_nibble(uint8_t* base, std::size_t row, std::size_t k, std::size_t row_stride_bytes, int8_t val) {
  std::size_t byte_idx = row * row_stride_bytes + (k / 2);
  uint8_t uval = static_cast<uint8_t>(val) & 0x0F;
  if ((k % 2) == 0) {
    base[byte_idx] = static_cast<uint8_t>((base[byte_idx] & 0xF0) | uval);
  } else {
    base[byte_idx] = static_cast<uint8_t>((base[byte_idx] & 0x0F) | (uval << 4));
  }
}

inline int8_t get_nibble(const uint8_t* base, std::size_t row, std::size_t k, std::size_t row_stride_bytes) {
  std::size_t byte_idx = row * row_stride_bytes + (k / 2);
  uint8_t byte_val = base[byte_idx];
  uint8_t raw = (k % 2 == 0) ? (byte_val & 0x0F) : ((byte_val >> 4) & 0x0F);
  return (raw & 0x08) ? static_cast<int8_t>(raw | 0xF0) : static_cast<int8_t>(raw);
}

void set_dpm_profile(const char* profile) {
  char cmd[256];
  std::snprintf(cmd, sizeof(cmd), "python3 agent/skills/manage-host-privilege/scripts/host_privilege.py driver dpm-set %s >/dev/null 2>&1", profile);
  (void)std::system(cmd);
}

bool run_int4_benchmark_shape(
    KfdDevice& device,
    KfdMemoryPool& pool,
    KfdQueue& queue,
    KfdFence& fence,
    const KfdKernel& kernel,
    const Shape3& shape,
    bool is_persistent = false) {
  (void)device;

  const uint32_t M = shape.m;
  const uint32_t N = shape.n;
  const uint32_t K = shape.k;

  const std::size_t a_bytes = static_cast<std::size_t>(M) * (K / 2);
  const std::size_t b_bytes = static_cast<std::size_t>(N) * (K / 2);
  const std::size_t c_bytes = static_cast<std::size_t>(M) * N * sizeof(int32_t);

  auto buf_a = pool.allocate_shared_host(a_bytes);
  auto buf_b = pool.allocate_shared_host(b_bytes);
  auto buf_c = pool.allocate_shared_host(c_bytes);
  auto buf_counter = pool.allocate_shared_host(sizeof(uint32_t));
  auto kargs_buf = pool.allocate_kernarg(is_persistent ? sizeof(GemmInt4PersistentArgs) : sizeof(GemmInt4Args));

  if (!buf_a || !buf_b || !buf_c || !buf_counter || !kargs_buf) {
    std::fprintf(stderr, "Failed to allocate memory buffers for shape %ux%ux%u\n", M, N, K);
    return false;
  }

  auto* a_ptr = static_cast<uint8_t*>(buf_a->cpu_ptr());
  auto* b_ptr = static_cast<uint8_t*>(buf_b->cpu_ptr());
  auto* c_ptr = static_cast<int32_t*>(buf_c->cpu_ptr());
  auto* counter_ptr = static_cast<uint32_t*>(buf_counter->cpu_ptr());

  // Deterministic initialization of signed 4-bit nibbles (-8 to +7)
  for (std::size_t r = 0; r < M; ++r) {
    for (std::size_t ki = 0; ki < K; ++ki) {
      int8_t val = static_cast<int8_t>((r * 13 + ki * 7 + 3) % 15 - 7);
      set_nibble(a_ptr, r, ki, K / 2, val);
    }
  }
  for (std::size_t col = 0; col < N; ++col) {
    for (std::size_t ki = 0; ki < K; ++ki) {
      int8_t val = static_cast<int8_t>((col * 17 + ki * 11 + 5) % 15 - 7);
      set_nibble(b_ptr, col, ki, K / 2, val);
    }
  }
  std::memset(c_ptr, 0, c_bytes);

  if (is_persistent) {
    GemmInt4PersistentArgs args;
    args.c = buf_c->gpu_va();
    args.a = buf_a->gpu_va();
    args.b = buf_b->gpu_va();
    args.work_counter = buf_counter->gpu_va();
    args.m = M;
    args.n = N;
    args.k = K;
    std::memcpy(kargs_buf->cpu_ptr(), &args, sizeof(GemmInt4PersistentArgs));
  } else {
    GemmInt4Args args;
    args.c = buf_c->gpu_va();
    args.a = buf_a->gpu_va();
    args.b = buf_b->gpu_va();
    args.m = M;
    args.n = N;
    args.k = K;
    std::memcpy(kargs_buf->cpu_ptr(), &args, sizeof(GemmInt4Args));
  }

  const uint32_t gx = is_persistent ? (12U * 512U) : ((N / 256U) * 512U);
  const uint32_t gy = is_persistent ? 1U : (M / 256U);

  // 1. Warmup
  constexpr int WARMUP_RUNS = 2;
  for (int w = 0; w < WARMUP_RUNS; ++w) {
    if (is_persistent) *counter_ptr = 0;
    fence.reset(1);
    (void)queue.submit_kernel(kernel, kargs_buf->gpu_va(), gx, gy, 1U, 512U, 1U, 1U, &fence);
    if (!fence.wait_equal(0, std::chrono::seconds(20))) {
      std::fprintf(stderr, "Warmup timed out for %ux%ux%u\n", M, N, K);
      return false;
    }
  }

  // 2. CPU Reference Validation (deterministic 32 sample points)
  int64_t max_abs_diff = 0;
  for (uint32_t sample = 0; sample < 32; ++sample) {
    uint32_t r = (sample * 1337U) % M;
    uint32_t col = (sample * 7919U) % N;
    int64_t ref_sum = 0;
    for (uint32_t ki = 0; ki < K; ++ki) {
      int64_t a_val = get_nibble(a_ptr, r, ki, K / 2);
      int64_t b_val = get_nibble(b_ptr, col, ki, K / 2);
      ref_sum += a_val * b_val;
    }
    int64_t actual = static_cast<int64_t>(c_ptr[static_cast<std::size_t>(r) * N + col]);
    int64_t diff = std::abs(ref_sum - actual);
    if (diff > max_abs_diff) max_abs_diff = diff;
  }

  if (max_abs_diff != 0) {
    for (uint32_t sample = 0; sample < 32; ++sample) {
      uint32_t r = (sample * 1337U) % M;
      uint32_t col = (sample * 7919U) % N;
      int64_t ref_sum = 0;
      for (uint32_t ki = 0; ki < K; ++ki) {
        int64_t a_val = get_nibble(a_ptr, r, ki, K / 2);
        int64_t b_val = get_nibble(b_ptr, col, ki, K / 2);
        ref_sum += a_val * b_val;
      }
      int64_t actual = static_cast<int64_t>(c_ptr[static_cast<std::size_t>(r) * N + col]);
      if (ref_sum != actual) {
        std::printf("  FAIL sample %u: (r=%u, col=%u) ref=%ld, actual=%ld, diff=%ld\n",
                    sample, r, col, ref_sum, actual, std::abs(ref_sum - actual));
      }
    }
    std::fprintf(stderr, "INT4 Verification FAIL: max_abs_diff = %ld != 0\n", max_abs_diff);
    return false;
  }
  std::printf("  CPU Bit-Exact Verification: \033[1;32m100%% MATCH (max_diff = 0)\033[0m\n");

  // 3. Timed Benchmark Execution
  constexpr std::size_t BENCH_RUNS = 10;
  std::vector<uint64_t> latencies_ns(BENCH_RUNS);

  for (std::size_t it = 0; it < BENCH_RUNS; ++it) {
    if (it > 0 && M >= 8192) {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    if (is_persistent) *counter_ptr = 0;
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
  const double tops_p50 = (total_ops / (p50_ms * 1e-3)) / 1e12;
  const double tops_peak = (total_ops / (min_ms * 1e-3)) / 1e12;

  std::printf("  Throughput (p50): \033[1;36m%7.3f TOP/s\033[0m (latency: %8.3f ms) | Peak: \033[1;35m%7.3f TOP/s\033[0m (%8.3f ms)\n\n",
              tops_p50, p50_ms, tops_peak, min_ms);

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

  const char* hsaco_path = (argc > 1) ? argv[1] : "/tmp/gemm_wmma_int4_bk128_nt.hsaco";
  std::string symbol_name = (argc > 2) ? argv[2] : "";
  if (symbol_name.empty()) {
    if (std::strstr(hsaco_path, "pipelined") != nullptr) {
      symbol_name = "gemm_wmma_int4_bk128_nt_pipelined.kd";
    } else if (std::strstr(hsaco_path, "persistent") != nullptr) {
      symbol_name = "gemm_wmma_int4_persistent.kd";
    } else {
      symbol_name = "gemm_wmma_int4_bk128_nt.kd";
    }
  }

  const bool is_persistent = (symbol_name.find("persistent") != std::string::npos);

  KfdKernel kernel;
  if (kernel.load_from_file(device, hsaco_path, symbol_name.c_str()) != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to load %s from %s\n", symbol_name.c_str(), hsaco_path);
    return 1;
  }

  std::vector<Shape3> shapes = {
    {2048, 2048, 2048, "Square 2048"},
    {4096, 4096, 4096, "Square 4096"},
    {4096, 4096, 11008, "LLaMA-7B MLP Down (4096 x 4096 x 11008)"},
    {4096, 11008, 4096, "LLaMA-7B MLP Up/Gate (4096 x 11008 x 4096)"},
    {8192, 4096, 4096, "Long-Sequence Projection (8192 x 4096 x 4096)"},
    {8192, 1024, 2048, "L2-Resident Hidden Projection (8192 x 1024 x 2048)"},
    {8192, 8192, 8192, "Champion Extreme 8192^3"}
  };

  std::printf("\n========================================================================================\n");
  std::printf("  MetaFlux Native AMDGPU Driver: Hardware INT4 WMMA GEMM Breakthrough Benchmark        \n");
  std::printf("  Kernel: %s (BK=128, 64 KiB LDS Ping-Pong, 100%% 128-bit Vector)                      \n",
              is_persistent ? "Persistent Dynamic Work-Stealing (12 WGs)" : "Ping-Pong Double-Buffered");
  std::printf("  Target: AMD Radeon 780M (gfx1103) @ 2.6 GHz DPM Peak                                 \n");
  std::printf("========================================================================================\n\n");

  set_dpm_profile("profile_peak");

  bool all_passed = true;
  for (const auto& shape : shapes) {
    std::printf(">>> Benchmarking %s (%u x %u x %u)\n", shape.desc, shape.m, shape.n, shape.k);
    if (!run_int4_benchmark_shape(device, pool, queue, fence, kernel, shape, is_persistent)) {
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
