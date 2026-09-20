#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/queue.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/types.hpp"
#include "../common/power_telemetry.hpp"

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

using namespace metaflux::backend::amdgpu_rdna3_kfd_direct;

struct SolArgs {
  uint64_t out;
  uint32_t iters;
};

struct BenchmarkTarget {
  std::string name;
  std::string symbol;
  std::string unit;
  double ops_multiplier; // 1.0 for 8192 ops
};

int main(int argc, char* argv[]) {
  KfdDevice device;
  if (device.initialize() != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to initialize KFD device\n");
    return 1;
  }

  KfdMemoryPool pool;
  if (pool.initialize(device) != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to initialize memory pool\n");
    return 1;
  }

  KfdQueue queue;
  if (queue.initialize(device, pool, 1024) != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to initialize queue\n");
    return 1;
  }

  KfdFence fence(pool);

  const char* hsaco_path = (argc > 1) ? argv[1] : "/tmp/all_wmma_sol.hsaco";

  std::vector<BenchmarkTarget> targets = {
    {"FP16 WMMA (FP32 Accum)", "pure_wmma_f32_f16_sol.kd", "TFLOP/s", 1.0},
    {"FP16 WMMA (FP16 Accum)", "pure_wmma_f16_f16_sol.kd", "TFLOP/s", 1.0},
    {"BF16 WMMA (FP32 Accum)", "pure_wmma_f32_bf16_sol.kd", "TFLOP/s", 1.0},
    {"BF16 WMMA (BF16 Accum)", "pure_wmma_bf16_bf16_sol.kd", "TFLOP/s", 1.0},
    {"INT8 WMMA (INT32 Accum)", "pure_wmma_i32_iu8_sol.kd",  "TOP/s",   1.0},
    {"INT4 WMMA (INT32 Accum)", "pure_wmma_i32_iu4_sol.kd",  "TOP/s",   1.0},
  };

  auto out_buf = pool.allocate_shared_host(512 * sizeof(int));
  auto kargs_buf = pool.allocate_kernarg(sizeof(SolArgs));

  const uint32_t iters = 10000;
  SolArgs args;
  args.out = out_buf->gpu_va();
  args.iters = iters;
  std::memcpy(kargs_buf->cpu_ptr(), &args, sizeof(SolArgs));

  // Dispatch across 48 workgroups of 512 threads = 768 waves (saturating all 24 SIMD32s)
  const uint32_t num_wgs = 48;
  const uint32_t gx = num_wgs * 512U;
  constexpr std::size_t RUNS = 7;

  std::printf("\n====================================================================================\n");
  std::printf("  AMD Radeon 780M (gfx1103) Silicon Speed of Light (Zero DRAM / 100%% Register ALU)  \n");
  std::printf("====================================================================================\n");
  std::printf("  Workgroups: %u (Total Waves: %u) | In-Register Loop Iterations: %u\n\n",
              num_wgs, num_wgs * 16, iters);
  std::printf("  %-25s | %-12s | %-12s | %-18s | %-22s\n",
              "Precision / Instruction", "p50 Latency", "Min Latency", "Silicon Peak ALU", "CPU+GPU Power (Eff)");
  std::printf("  ------------------------------------------------------------------------------------------------------------------\n");

  for (const auto& target : targets) {
    KfdKernel kernel;
    if (kernel.load_from_file(device, hsaco_path, target.symbol.c_str()) != AmdgpuStatus::Success) {
      std::printf("  %-25s | \033[1;31mLOAD FAILED\033[0m\n", target.name.c_str());
      continue;
    }

    // Warmup
    fence.reset(1);
    (void)queue.submit_kernel(kernel, kargs_buf->gpu_va(), gx, 1U, 1U, 512U, 1U, 1U, &fence);
    (void)fence.wait_equal(0, std::chrono::seconds(10));

    // Timed runs with Power Telemetry
    metaflux::benchmark::PowerTelemetryScope power_scope(metaflux::benchmark::WorkloadTarget::GpuOnly);
    std::vector<double> latencies_ms(RUNS);
    for (std::size_t r = 0; r < RUNS; ++r) {
      fence.reset(1);
      auto t0 = std::chrono::steady_clock::now();
      (void)queue.submit_kernel(kernel, kargs_buf->gpu_va(), gx, 1U, 1U, 512U, 1U, 1U, &fence);
      (void)fence.wait_equal(0, std::chrono::seconds(10));
      auto t1 = std::chrono::steady_clock::now();
      latencies_ms[r] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    auto power_report = power_scope.stop();

    std::sort(latencies_ms.begin(), latencies_ms.end());
    double p50_ms = latencies_ms[RUNS / 2];
    double min_ms = latencies_ms[0];

    // Total operations:
    // 768 waves * iters * 64 wmma instructions * 8192 ops
    double total_waves = static_cast<double>(num_wgs) * 16.0;
    double total_wmma_insts = total_waves * static_cast<double>(iters) * 64.0;
    double total_ops = total_wmma_insts * 8192.0 * target.ops_multiplier;

    double sustained_rate = (total_ops / (p50_ms * 1e-3)) / 1e12;
    double peak_rate = (total_ops / (min_ms * 1e-3)) / 1e12;

    if (power_report.available && power_report.sample_count > 0 && power_report.avg_watts > 0.0) {
      double gflops_w = (sustained_rate * 1000.0) / power_report.avg_watts;
      std::printf("  %-25s | %8.3f ms  | %8.3f ms  | \033[1;32m%7.3f %-7s\033[0m (peak %7.3f) | %5.1f W (%5.0f GFLOP/s/W)\n",
                  target.name.c_str(), p50_ms, min_ms, sustained_rate, target.unit.c_str(), peak_rate,
                  power_report.avg_watts, gflops_w);
    } else {
      std::printf("  %-25s | %8.3f ms  | %8.3f ms  | \033[1;32m%7.3f %-7s\033[0m (peak %7.3f) |       --\n",
                  target.name.c_str(), p50_ms, min_ms, sustained_rate, target.unit.c_str(), peak_rate);
    }
  }

  std::printf("==================================================================================================================\n\n");
  return 0;
}
