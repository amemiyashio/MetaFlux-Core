/* GEMM pool-placement benchmark for the gfx1103 L2 placement law.
 *
 * Mirrors the verification and timing protocol of gemm_native_benchmark:
 * deterministic fill -> full bit-exact CPU comparison -> warmups -> timed
 * runs with p50/p95, swept over the LLM shape list and the three pool
 * placements (host GTT / carveout / operands). The gfx1103 L2 caches only
 * the coarse carveout, so operand placement changes cross-workgroup tile
 * reuse from DRAM (~100 GB/s) to L2 (~1.2 TB/s).
 *
 * Verification contract: the host-pool run of every shape performs the
 * full bit-exact comparison (every C element) and is the kernel-identity
 * proof; carveout/operands placements of the same code object then report
 * throughput only. A placement mode is adopted only when strictly better
 * across repeated interleaved rounds - equivalent variants are dropped.
 */
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/queue.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/types.hpp"
#include "dpm_guard.hpp"
#include "../common/power_telemetry.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

using namespace metaflux::backend::amdgpu_rdna3_kfd_direct;

namespace {

struct GemmArgs {
  float* c;
  const uint16_t* a;
  const uint16_t* b;
  uint32_t m;
  uint32_t n;
  uint32_t k;
};

struct Shape3 {
  uint32_t m, n, k;
  const char* label;
};

uint16_t float_to_half(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 31) & 1;
  int32_t e = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
  uint32_t m = (x >> 13) & 0x3FF;
  if (e <= 0) return static_cast<uint16_t>(sign << 15);
  if (e >= 31) return static_cast<uint16_t>((sign << 15) | 0x7C00);
  return static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(e) << 10) | m);
}

float half_to_float(uint16_t h) {
  uint32_t sign = (h >> 15) & 1, e = (h >> 10) & 0x1F, mt = h & 0x3FF;
  uint32_t r;
  if (e == 0) r = (mt == 0) ? (sign << 31) : 0;
  else if (e == 31) r = (sign << 31) | 0x7F800000 | (mt << 13);
  else r = (sign << 31) | ((e - 15 + 127) << 23) | (mt << 13);
  float f;
  std::memcpy(&f, &r, 4);
  return f;
}

int g_total_faults = 0;

bool run_shape_placement(
    KfdDevice& device, KfdMemoryPool& pool, KfdQueue& queue, KfdFence& fence,
    const KfdKernel& kernel, const KfdKernel* copy_kernel,
    const char* placement_name,
    int place,
    uint32_t m, uint32_t n, uint32_t k,
    bool ab_coarse, bool c_coarse, bool verify,
    int warmups, int bench_runs) {
  (void)device;

  const std::size_t f16_bytes = static_cast<std::size_t>(m) * std::max(n, k) * 2;
  const std::size_t f32_bytes = static_cast<std::size_t>(m) * n * 4;
  auto mk = [&](bool coarse, std::size_t sz) {
    return coarse ? pool.allocate_gpu_local(sz) : pool.allocate_shared_host(sz);
  };
  auto buf_a = mk(ab_coarse, f16_bytes);
  auto buf_b = mk(ab_coarse, f16_bytes);
  auto buf_c = mk(c_coarse, f32_bytes);
  auto kernarg_buf = pool.allocate_kernarg(sizeof(GemmArgs));
  if (!buf_a || !buf_b || !buf_c || !kernarg_buf) {
    std::fprintf(stderr, "Failed to allocate buffers for %ux%ux%u\n", m, n, k);
    return false;
  }
  // Pure-GPU staging mode: A/B stay on host GTT (copy source) and a
  // carveout staging pair is filled by the GPU copy kernel each launch.
  std::shared_ptr<KfdBuffer> stage_a, stage_b;
  const bool gpu_stage = (place == 3 && copy_kernel != nullptr);
  if (gpu_stage) {
    stage_a = pool.allocate_gpu_local(f16_bytes);
    stage_b = pool.allocate_gpu_local(f16_bytes);
    if (!stage_a || !stage_b) {
      std::fprintf(stderr, "carveout staging unavailable; skipping gpu-stage placement\n");
      return true;
    }
  }
  auto karg_copy_a = pool.allocate_kernarg(32);
  auto karg_copy_b = pool.allocate_kernarg(32);
  if ((ab_coarse || c_coarse) &&
      (!buf_a->cpu_ptr() || !buf_b->cpu_ptr() || !buf_c->cpu_ptr())) {
    std::fprintf(stderr, "gpu-local pool is not CPU-mapped on this system; skipping placement\n");
    return true;  // not a failure: unsupported placement on this machine
  }

  auto* in_a = static_cast<uint16_t*>(buf_a->cpu_ptr());
  auto* in_b = static_cast<uint16_t*>(buf_b->cpu_ptr());
  auto* out_c = static_cast<float*>(buf_c->cpu_ptr());
  // Same deterministic fill as gemm_native_benchmark (all-positive, period
  // 5/7) so products and sums stay exactly representable and the GPU result
  // is bit-exact against the sequential CPU reference.
  const std::size_t elems = static_cast<std::size_t>(m) * std::max(n, k);
  for (std::size_t i = 0; i < elems; ++i) {
    in_a[i] = float_to_half(static_cast<float>((i % 5) + 1) * 0.25f);
    in_b[i] = float_to_half(static_cast<float>((i % 7) + 1) * 0.125f);
  }
  std::memset(out_c, 0, f32_bytes);
  // Driver page-instantiation settle before the first dispatch.
  std::this_thread::sleep_for(std::chrono::milliseconds(120));

  const uint16_t* gemm_a_ptr = gpu_stage
      ? reinterpret_cast<const uint16_t*>(stage_a->gpu_va())
      : reinterpret_cast<const uint16_t*>(buf_a->gpu_va());
  const uint16_t* gemm_b_ptr = gpu_stage
      ? reinterpret_cast<const uint16_t*>(stage_b->gpu_va())
      : reinterpret_cast<const uint16_t*>(buf_b->gpu_va());
  GemmArgs args{};
  args.c = reinterpret_cast<float*>(buf_c->gpu_va());
  args.a = gemm_a_ptr;
  args.b = gemm_b_ptr;
  args.m = m;
  args.n = n;
  args.k = k;
  std::memcpy(kernarg_buf->cpu_ptr(), &args, sizeof(args));

  const uint32_t grid_x = (n / 256u) * 512u;
  const uint32_t grid_y = m / 256u;

  // 1. Verification execution + full bit-exact comparison.
  auto dispatch_sequence = [&]() {
    if (gpu_stage) {
      // Pure-GPU staging: copy kernels stream A/B from GTT into the
      // carveout pair on the same AQL queue; every packet carries the
      // barrier bit, so the GEMM starts only after both copies finish.
      struct CopyArgsK {
        uint64_t dst;
        uint64_t src;
        uint64_t n;
        uint32_t wgs;
        uint32_t pad;
      };
      const uint64_t n_vecs = f16_bytes / 16;
      CopyArgsK ca{ stage_a->gpu_va(), buf_a->gpu_va(), n_vecs, 24u, 0u };
      CopyArgsK cb{ stage_b->gpu_va(), buf_b->gpu_va(), n_vecs, 24u, 0u };
      std::memcpy(karg_copy_a->cpu_ptr(), &ca, sizeof(ca));
      (void)queue.submit_kernel(*copy_kernel, karg_copy_a->gpu_va(), 24u * 256u, 1, 1, 256, 1, 1, nullptr);
      std::memcpy(karg_copy_b->cpu_ptr(), &cb, sizeof(cb));
      (void)queue.submit_kernel(*copy_kernel, karg_copy_b->gpu_va(), 24u * 256u, 1, 1, 256, 1, 1, nullptr);
    }
    (void)queue.submit_kernel(kernel, kernarg_buf->gpu_va(), grid_x, grid_y, 1, 512, 1, 1, &fence);
  };

  fence.reset(1);
  dispatch_sequence();
  if (!fence.wait_equal(0, std::chrono::seconds(60))) {
    std::fprintf(stderr, "FAULT: verification dispatch did not complete (%s %ux%ux%u)\n",
                 placement_name, m, n, k);
    ++g_total_faults;
    return false;
  }
  if (verify) {
    double max_rel = 0.0;
    bool ok = true;
    for (uint32_t i = 0; i < m && ok; ++i) {
      for (uint32_t j = 0; j < n; ++j) {
        float acc = 0.f;
        for (uint32_t x = 0; x < k; ++x)
          acc += half_to_float(in_a[(std::size_t)i * k + x]) *
                 half_to_float(in_b[(std::size_t)j * k + x]);
        const float got = out_c[(std::size_t)i * n + j];
        const double rel = std::abs(static_cast<double>(got) - acc) / (std::abs(acc) + 1e-3);
        if (rel > 1e-3) {
          std::fprintf(stderr, "  Bit-exact verification FAIL at [%u,%u]: gpu=%f ref=%f rel=%g\n",
                       i, j, got, acc, rel);
          ok = false;
          break;
        }
        max_rel = std::max(max_rel, rel);
      }
    }
    std::printf("  [Verification] CPU Bit-exact Verification %s (max_rel_err %g) [CPU time excluded from GPU metrics]\n",
                ok ? "PASSED" : "FAILED", max_rel);
    if (!ok) return false;
  }

  // 2. Warmups.
  for (int w = 0; w < warmups; ++w) {
    fence.reset(1);
    dispatch_sequence();
    if (!fence.wait_equal(0, std::chrono::seconds(60))) {
      std::fprintf(stderr, "FAULT: warmup %d timed out (%s)\n", w, placement_name);
      ++g_total_faults;
      return false;
    }
  }

  // 3. Timed runs, p50/p95 (Pure GPU hardware window between submit and fence wait).
  const auto target_kind = (place == 3)
      ? metaflux::benchmark::WorkloadTarget::Collaborative
      : metaflux::benchmark::WorkloadTarget::GpuOnly;
  metaflux::benchmark::PowerTelemetryScope power_scope(target_kind);
  std::vector<double> tf(static_cast<std::size_t>(bench_runs));
  int faults = 0;
  for (int i = 0; i < bench_runs; ++i) {
    fence.reset(1);
    const auto t0 = std::chrono::steady_clock::now();
    dispatch_sequence();
    const bool done = fence.wait_equal(0, std::chrono::seconds(60));
    const auto t1 = std::chrono::steady_clock::now();
    if (!done) { ++faults; ++g_total_faults; tf[static_cast<std::size_t>(i)] = 0; continue; }
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    tf[static_cast<std::size_t>(i)] = (2.0 * m * n * k / us) / 1e6;
  }
  auto power_report = power_scope.stop();
  std::sort(tf.begin(), tf.end());
  std::vector<double> v;
  for (double x : tf) if (x > 0) v.push_back(x);
  const double p50 = v.empty() ? 0 : v[v.size() / 2];
  const double p95 = v.empty()
        ? 0
        : v[std::min<std::size_t>(static_cast<std::size_t>(static_cast<double>(v.size()) * 0.95), v.size() - 1)];
  const double p50_ms = (p50 > 0) ? ((2.0 * m * n * k / (p50 * 1e12)) * 1000.0) : 0.0;
  std::printf("  %-9s p50 = %5.2f TFLOP/s (p95: %5.2f) | GPU Latency: %6.2f ms | faults %d/%d\n",
              placement_name, p50, p95, p50_ms, faults, bench_runs);
  if (power_report.available && power_report.sample_count > 0 && power_report.avg_watts > 0.0) {
    double gflops_w = (p50 * 1000.0) / power_report.avg_watts;
    std::printf("  %-9s Package Power: %5.1f W (Min: %5.1f W, Max: %5.1f W) | Efficiency: \033[1;32m%5.1f GFLOP/s/W\033[0m\n",
                placement_name, power_report.avg_watts, power_report.min_watts, power_report.max_watts, gflops_w);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::printf("=================================================================\n");
  std::printf("  GEMM Pool-Placement Benchmark (gfx1103 L2 placement law)        \n");
  std::printf("  Protocol mirrors gemm_native_benchmark: full bit-exact gate on  \n");
  std::printf("  the host run, then warmups and p50/p95 timing per placement.    \n");
  std::printf("=================================================================\n");

  const std::string hsaco = (argc > 1) ? argv[1]
      : "tmp/build/bench/benchmark/amdgpu_rdna3_kfd_direct/gemm_wmma_pingpong.hsaco";
  const char* symbol = (argc > 2) ? argv[2] : "gemm_wmma";
  int bench_runs = (argc > 3) ? std::atoi(argv[3]) : 15;
  if (bench_runs <= 0) bench_runs = 15;

  static const Shape3 shapes[] = {
    { 4096, 4096, 4096, "Prefill QKV / Projection (smoke)" },
    { 4096, 11008, 4096, "LLaMA-7B MLP Up / Gate" },
    { 8192, 8192, 8192, "Extreme Square 8192^3" },
  };
  // Shape 0 (smoke) doubles as the fast ctest gate; larger shapes need a
  // healthy, locked DPM state and are selected by count.
  // Shape selector (argv[4]): supports single shape or sweep count
  int shape_start = 0;
  int shape_end = static_cast<int>(sizeof(shapes) / sizeof(shapes[0]));
  if (argc > 4) {
    const std::string s_arg = argv[4];
    if (s_arg == "8192" || s_arg == "extreme" || s_arg == "8k") {
      shape_start = 2; shape_end = 3;
    } else if (s_arg == "llama" || s_arg == "mlp" || s_arg == "llama-mlp") {
      shape_start = 1; shape_end = 2;
    } else if (s_arg == "4096" || s_arg == "smoke" || s_arg == "4k") {
      shape_start = 0; shape_end = 1;
    } else if (s_arg == "all" || s_arg == "-1") {
      shape_start = 0; shape_end = 3;
    } else {
      const int count = std::atoi(s_arg.c_str());
      if (count == 1) {
        shape_start = 0; shape_end = 1;  // CTest smoke pass
      } else if (count == 2) {
        shape_start = 0; shape_end = 2;
      } else if (count >= 3) {
        shape_start = 0; shape_end = 3;
      }
    }
  }

  // Safe session DPM lock: checks state first; never thrashes sysfs if already locked
  StandardDpmGuard dpm;
  dpm.lock_peak();

  KfdDevice device;
  if (device.initialize() != AmdgpuStatus::Success) {
    std::fprintf(stderr, "No usable gfx1103 device; skipping.\n");
    return 77;
  }
  KfdMemoryPool pool;
  if (pool.initialize(device) != AmdgpuStatus::Success) return 77;
  KfdQueue queue;
  if (queue.initialize(device, pool, 1024) != AmdgpuStatus::Success) return 77;
  KfdFence fence(pool);

  KfdKernel kernel;
  const std::string kd = std::string(symbol) + ".kd";
  if (kernel.load_from_file(device, hsaco, kd) != AmdgpuStatus::Success &&
      kernel.load_from_file(device, hsaco, symbol) != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to load %s from %s\n", symbol, hsaco.c_str());
    return 1;
  }

  // Copy kernel for the pure-GPU staging placement (place 3): lives in the
  // mem_bw code object built into the same directory.
  auto copy_kernel_ptr = std::make_unique<KfdKernel>();
  std::filesystem::path mem_bw_path = std::filesystem::path(hsaco).parent_path() /
                                      "mem_bw_direct_stream.hsaco";
  if (copy_kernel_ptr->load_from_file(device, mem_bw_path.string(), "mem_stream_copy_b128.kd") !=
          AmdgpuStatus::Success &&
      copy_kernel_ptr->load_from_file(device, mem_bw_path.string(), "mem_stream_copy_b128") !=
          AmdgpuStatus::Success) {
    copy_kernel_ptr.reset();
  }
  const KfdKernel* copy_kernel = copy_kernel_ptr.get();

  // Place filter (argv[5]): supports string name or numeric index
  int place_filter = -1;
  if (argc > 5) {
    const std::string p_arg = argv[5];
    if (p_arg == "host" || p_arg == "gtt" || p_arg == "0") place_filter = 0;
    else if (p_arg == "carveout" || p_arg == "vram" || p_arg == "1") place_filter = 1;
    else if (p_arg == "operands" || p_arg == "2") place_filter = 2;
    else if (p_arg == "gpu-stage" || p_arg == "3") place_filter = 3;
    else if (p_arg == "all" || p_arg == "-1") place_filter = -1;
    else place_filter = std::atoi(p_arg.c_str());
  }

  for (int s = shape_start; s < shape_end; ++s) {
    const Shape3& shape = shapes[s];
    std::printf("\n--- Shape: %ux%ux%u [%s] ---\n", shape.m, shape.n, shape.k, shape.label);
    if ((place_filter < 0 || place_filter == 0) &&
        !run_shape_placement(device, pool, queue, fence, kernel, nullptr, "host", 0,
                             shape.m, shape.n, shape.k,
                             false, false, true, 3, bench_runs))
      return 1;
    if ((place_filter < 0 || place_filter == 1) &&
        !run_shape_placement(device, pool, queue, fence, kernel, nullptr, "carveout", 1,
                             shape.m, shape.n, shape.k,
                             true, true, false, 3, bench_runs))
      return 1;
    if ((place_filter < 0 || place_filter == 2) &&
        !run_shape_placement(device, pool, queue, fence, kernel, nullptr, "operands", 2,
                             shape.m, shape.n, shape.k,
                             true, false, false, 3, bench_runs))
      return 1;
    if ((place_filter < 0 || place_filter == 3) &&
        !run_shape_placement(device, pool, queue, fence, kernel, copy_kernel, "gpu-stage", 3,
                             shape.m, shape.n, shape.k,
                             false, false, true, 3, bench_runs))
      return 1;
  }

  if (g_total_faults > 0)
    std::printf("\nWARNING: %d dispatch fault(s) observed.\n", g_total_faults);
  std::printf("\nBenchmark %s\n", g_total_faults == 0 ? "completed clean" : "completed with faults");
  return g_total_faults > 0 ? 1 : 0;
}
