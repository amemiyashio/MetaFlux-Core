#include "metaflux/contracts/hal/api.h"
#include "metaflux/compute/kernels/vulkan/dispatcher.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void bench_log(void*, std::uint32_t, const char*, std::uint64_t) {}

void check_ok(mf_backend_status_v1 st, const char* what) {
  if (st != MF_BACKEND_SUCCESS) {
    std::fprintf(stderr, "FATAL: %s failed with status %d\n", what, static_cast<int>(st));
    std::exit(2);
  }
}

double elapsed_ms(Clock::time_point t0, Clock::time_point t1) noexcept {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::uint16_t f32_to_f16(float f) noexcept {
  std::uint32_t x = 0U;
  std::memcpy(&x, &f, sizeof(x));
  const std::uint32_t sign = (x >> 16U) & 0x8000U;
  const std::int32_t exp = static_cast<std::int32_t>((x >> 23U) & 0xFFU) - 127 + 15;
  const std::uint32_t mant = x & 0x007FFFFFU;
  if (exp <= 0) {
    return static_cast<std::uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10U) |
                                    (mant >> 13U));
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "Usage: %s <path/to/libmetaflux_platform_vulkan_uni.so>\n", argv[0]);
    return 1;
  }

  void* dl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (dl == nullptr) {
    std::fprintf(stderr, "dlopen failed: %s\n", dlerror());
    return 1;
  }
  auto entry = reinterpret_cast<mf_backend_get_api_v1_fn>(dlsym(dl, "mf_backend_get_api_v1"));
  if (entry == nullptr) {
    std::fprintf(stderr, "missing mf_backend_get_api_v1\n");
    dlclose(dl);
    return 1;
  }
  const mf_backend_api_v1* api = entry();
  const auto* ext = mf_backend_find_vulkan_uni_ext_v1(api);

  mf_backend_host_api_v1 host{};
  host.abi_version = MF_BACKEND_ABI_VERSION_1;
  host.struct_size = sizeof(host);
  host.log = bench_log;

  mf_backend_instance_v1 inst = 0U;
  check_ok(api->create_instance(&host, &inst), "create_instance");
  std::uint32_t dev_count = 0U;
  check_ok(api->enumerate_devices(inst, &dev_count, nullptr), "enumerate_devices");
  if (dev_count == 0U) {
    std::printf("No Vulkan 1.3 GPU found.\n");
    api->destroy_instance(inst);
    dlclose(dl);
    return 0;
  }
  mf_backend_device_info_v1 dinfo{};
  dinfo.struct_size = sizeof(dinfo);
  std::uint32_t one = 1U;
  check_ok(api->enumerate_devices(inst, &one, &dinfo), "enumerate_devices(list)");

  mf_backend_vulkan_uni_device_caps_v1 caps{};
  caps.struct_size = sizeof(caps);
  if (ext != nullptr) {
    check_ok(ext->query_device_caps(inst, 0U, &caps), "query_device_caps");
  }
  std::printf("=== MetaFlux Vulkan-Uni Hardware Benchmark ===\n");
  std::printf("Device: %s | Vulkan %u.%u | AsyncCompute=%u (queues=%u) | ReBAR=%llu MiB | "
              "CoopMat=%ux%ux%u (FP16=%u) | PrefSG=%u\n",
              reinterpret_cast<const char*>(dinfo.display_name),
              (caps.api_version >> 22U) & 0x7FU, (caps.api_version >> 12U) & 0x3FFU,
              (caps.capability_flags & MF_VULKAN_UNI_CAP_ASYNC_COMPUTE) ? 1U : 0U,
              caps.compute_queue_count,
              static_cast<unsigned long long>(caps.rebar_direct_bytes >> 20U), caps.coopmat_m,
              caps.coopmat_n, caps.coopmat_k,
              (caps.capability_flags & MF_VULKAN_UNI_CAP_COOPMAT_FP16) ? 1U : 0U,
              caps.preferred_subgroup_size);

  mf_backend_context_v1 ctx = 0U;
  mf_backend_queue_v1 q = 0U;
  check_ok(api->create_context(inst, 0U, &ctx), "create_context");
  check_ok(api->create_queue(inst, ctx, &q), "create_queue");

  {
    metaflux::compute::vulkan_uni::VulkanUniDispatcher disp(api, inst, 0U, ctx, q);

    // Pre-stabilize GPU boost clocks so early rows are not skewed by cold P-state ramp.
    {
      mf_backend_memory_v1 d_warm = 0U;
      check_ok(api->allocate_memory(inst, ctx, 4096ULL * 256ULL * 4ULL, 256U, &d_warm), "warm");
      for (int w = 0; w < 12; ++w) {
        check_ok(disp.fma_ilp16_f32(d_warm, 4096U, 256U, 1.0001F, 0.0001F), "warm fma");
      }
      check_ok(disp.synchronize(), "warm sync");
      api->free_memory(inst, d_warm);
    }

    // 1. Dispatch & Sync Overhead: Single-sync (zero-syscall fill-fence) vs Batched vs Graph Replay
    {
      mf_backend_memory_v1 d_a = 0U, d_b = 0U;
      std::array<mf_backend_memory_v1, 8> d_outs{};
      check_ok(api->allocate_memory(inst, ctx, 4096U, 256U, &d_a), "alloc");
      check_ok(api->allocate_memory(inst, ctx, 4096U, 256U, &d_b), "alloc");
      for (auto& m : d_outs) {
        check_ok(api->allocate_memory(inst, ctx, 4096U, 256U, &m), "alloc");
      }
      check_ok(disp.elementwise_add_i32(d_outs[0], d_a, d_b, 256U), "warmup add");
      check_ok(disp.synchronize(), "warmup sync");

      constexpr int kSingleIters = 200;
      const auto t0 = Clock::now();
      for (int i = 0; i < kSingleIters; ++i) {
        check_ok(disp.elementwise_add_i32(d_outs[0], d_a, d_b, 256U), "single add");
        check_ok(disp.synchronize(), "single sync");
      }
      const double single_us = (elapsed_ms(t0, Clock::now()) * 1000.0) / kSingleIters;

      constexpr int kBatchIters = 640;
      const auto t1 = Clock::now();
      for (int i = 0; i < kBatchIters; ++i) {
        check_ok(disp.elementwise_add_i32(d_outs[0], d_a, d_b, 256U), "batch add");
      }
      check_ok(disp.synchronize(), "batch sync");
      const double batch_us = (elapsed_ms(t1, Clock::now()) * 1000.0) / kBatchIters;

      double graph_dep_us = 0.0;
      double graph_indep_us = 0.0;
      if (ext != nullptr && ext->begin_capture != nullptr) {
        auto bench_graph = [&](std::uint32_t dispatches, int replays, bool independent) -> double {
          mf_backend_graph_v1 g = 0U;
          check_ok(ext->begin_capture(inst, q), "begin_capture");
          for (std::uint32_t d = 0U; d < dispatches; ++d) {
            const mf_backend_memory_v1 dst_m = independent ? d_outs[d % d_outs.size()] : d_outs[0];
            check_ok(disp.elementwise_add_i32(dst_m, d_a, d_b, 256U), "cap add");
          }
          check_ok(ext->end_capture(inst, q, &g), "end_capture");
          check_ok(ext->replay_graph(inst, q, g, 0U), "warmup replay");
          check_ok(disp.synchronize(), "warmup replay sync");
          const auto tg0 = Clock::now();
          for (int r = 0; r < replays; ++r) {
            check_ok(ext->replay_graph(inst, q, g, 0U), "replay");
          }
          check_ok(disp.synchronize(), "replay sync");
          const double us =
              (elapsed_ms(tg0, Clock::now()) * 1000.0) / (static_cast<double>(replays) * dispatches);
          ext->destroy_graph(inst, g);
          return us;
        };
        graph_dep_us = bench_graph(128U, 24, false);
        graph_indep_us = bench_graph(128U, 24, true);
      }

      std::printf(
          "[1] Dispatch Overhead: single-sync=%.2f us | batched=%.2f us/d | "
          "graph128(dep)=%.3f us/d | graph128(8-way indep)=%.3f us/d (%.0fx vs single)\n",
          single_us, batch_us, graph_dep_us, graph_indep_us,
          single_us / std::max(graph_indep_us, 0.001));

      for (auto m : d_outs) {
        api->free_memory(inst, m);
      }
      api->free_memory(inst, d_b);
      api->free_memory(inst, d_a);
    }

    // 2. Parallel Independent Dispatches (8x concurrent small Q/K/V-like GEMV/Triad waves, no per-wave sync noise)
    {
      constexpr std::uint32_t kBranches = 8U;
      constexpr std::uint32_t kBranchVec4 = 4096U; // 64 KiB per branch (small -> CU underfilled alone)
      constexpr std::uint64_t kBranchBytes = static_cast<std::uint64_t>(kBranchVec4) * 16ULL;
      mf_backend_memory_v1 d_x = 0U, d_y = 0U;
      check_ok(api->allocate_memory(inst, ctx, kBranchBytes, 256U, &d_x), "alloc x");
      check_ok(api->allocate_memory(inst, ctx, kBranchBytes, 256U, &d_y), "alloc y");
      std::array<mf_backend_memory_v1, kBranches> outs{};
      for (std::uint32_t b = 0U; b < kBranches; ++b) {
        check_ok(api->allocate_memory(inst, ctx, kBranchBytes, 256U, &outs[b]), "alloc out");
      }

      for (std::uint32_t b = 0U; b < kBranches; ++b) {
        check_ok(disp.stream_triad_f32(outs[b], d_x, d_y, kBranchVec4, 1.5F), "warmup par");
      }
      check_ok(disp.synchronize(), "warmup par sync");

      constexpr int kWavesInGraph = 16;
      constexpr int kReplays = 16;
      mf_backend_graph_v1 g_par = 0U;
      check_ok(ext->begin_capture(inst, q), "cap par");
      for (int w = 0; w < kWavesInGraph; ++w) {
        for (std::uint32_t b = 0U; b < kBranches; ++b) {
          check_ok(disp.stream_triad_f32(outs[b], d_x, d_y, kBranchVec4, 1.5F), "par triad");
        }
      }
      check_ok(ext->end_capture(inst, q, &g_par), "end cap par");
      check_ok(ext->replay_graph(inst, q, g_par, 0U), "warm par g");
      check_ok(disp.synchronize(), "warm par g sync");

      const auto tp0 = Clock::now();
      for (int r = 0; r < kReplays; ++r) {
        check_ok(ext->replay_graph(inst, q, g_par, 0U), "replay par");
      }
      check_ok(disp.synchronize(), "sync par");
      const double total_waves = static_cast<double>(kWavesInGraph) * kReplays;
      const double par_us = (elapsed_ms(tp0, Clock::now()) * 1000.0) / total_waves;
      std::printf(
          "[2] 8x Independent Parallel Dispatches (64 KiB/branch, pure GPU): %.2f us/wave "
          "(%.3f us/branch)\n",
          par_us, par_us / kBranches);

      ext->destroy_graph(inst, g_par);
      for (auto m : outs) {
        api->free_memory(inst, m);
      }
      api->free_memory(inst, d_y);
      api->free_memory(inst, d_x);
    }

    // 3. 4-Thread Concurrent Multi-Queue Throughput (SlotTable + shared_mutex across 4 Async Queues)
    {
      constexpr std::uint32_t kThreads = 4U;
      constexpr int kPerThreadDispatches = 1024;
      std::array<mf_backend_queue_v1, kThreads> qs{};
      std::array<mf_backend_memory_v1, kThreads> bufs_a{}, bufs_b{}, bufs_c{};
      for (std::uint32_t t = 0U; t < kThreads; ++t) {
        check_ok(api->create_queue(inst, ctx, &qs[t]), "mt create_queue");
        check_ok(api->allocate_memory(inst, ctx, 4096U, 256U, &bufs_a[t]), "mt alloc");
        check_ok(api->allocate_memory(inst, ctx, 4096U, 256U, &bufs_b[t]), "mt alloc");
        check_ok(api->allocate_memory(inst, ctx, 4096U, 256U, &bufs_c[t]), "mt alloc");
      }
      std::vector<std::unique_ptr<metaflux::compute::vulkan_uni::VulkanUniDispatcher>> disps;
      disps.reserve(kThreads);
      for (std::uint32_t t = 0U; t < kThreads; ++t) {
        disps.push_back(std::make_unique<metaflux::compute::vulkan_uni::VulkanUniDispatcher>(
            api, inst, 0U, ctx, qs[t]));
        check_ok(disps[t]->elementwise_add_i32(bufs_c[t], bufs_a[t], bufs_b[t], 256U), "mt warm");
        check_ok(disps[t]->synchronize(), "mt warm sync");
      }

      const auto tm0 = Clock::now();
      std::vector<std::thread> threads;
      threads.reserve(kThreads);
      for (std::uint32_t t = 0U; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
          for (int i = 0; i < kPerThreadDispatches; ++i) {
            check_ok(disps[t]->elementwise_add_i32(bufs_c[t], bufs_a[t], bufs_b[t], 256U),
                     "mt add");
          }
          check_ok(disps[t]->synchronize(), "mt sync");
        });
      }
      for (auto& th : threads) {
        th.join();
      }
      const double mt_ms = elapsed_ms(tm0, Clock::now());
      const double total_dispatches = static_cast<double>(kThreads) * kPerThreadDispatches;
      std::printf(
          "[3] 4-Thread Concurrent Multi-Queue (%u dispatches across 4 queues): %.2f ms "
          "(%.3f us/dispatch aggregate, %.0f K dispatches/s)\n",
          kThreads * static_cast<std::uint32_t>(kPerThreadDispatches), mt_ms,
          (mt_ms * 1000.0) / total_dispatches, total_dispatches / mt_ms);

      disps.clear();
      for (std::uint32_t t = 0U; t < kThreads; ++t) {
        api->free_memory(inst, bufs_c[t]);
        api->free_memory(inst, bufs_b[t]);
        api->free_memory(inst, bufs_a[t]);
        api->destroy_queue(inst, qs[t]);
      }
    }

    // 4. Zero-Copy External Host Memory Import (16 MiB Triad directly on CPU malloc'd pages!)
    if (ext != nullptr && ext->import_host_memory != nullptr) {
      constexpr std::uint32_t kVec4 = 1U * 1024U * 1024U; // 16 MiB per buffer
      constexpr std::size_t kBytes = static_cast<std::size_t>(kVec4) * 16U;
      void* ha = nullptr;
      void* hb = nullptr;
      void* hc = nullptr;
      if (posix_memalign(&ha, 4096U, kBytes) == 0 && posix_memalign(&hb, 4096U, kBytes) == 0 &&
          posix_memalign(&hc, 4096U, kBytes) == 0) {
        std::memset(ha, 0, kBytes);
        std::memset(hb, 0, kBytes);
        std::memset(hc, 0, kBytes);
        mf_backend_memory_v1 ma = 0U, mb = 0U, mc = 0U;
        if (ext->import_host_memory(inst, ctx, ha, kBytes, &ma) == MF_BACKEND_SUCCESS &&
            ext->import_host_memory(inst, ctx, hb, kBytes, &mb) == MF_BACKEND_SUCCESS &&
            ext->import_host_memory(inst, ctx, hc, kBytes, &mc) == MF_BACKEND_SUCCESS) {
          for (int w = 0; w < 3; ++w) {
            check_ok(disp.stream_triad_f32(mc, ma, mb, kVec4, 2.5F), "zc warm");
          }
          check_ok(disp.synchronize(), "zc warm sync");
          constexpr int kPasses = 16;
          const auto tz0 = Clock::now();
          for (int i = 0; i < kPasses; ++i) {
            check_ok(disp.stream_triad_f32(mc, ma, mb, kVec4, 2.5F), "zc triad");
          }
          check_ok(disp.synchronize(), "zc sync");
          const double sec = elapsed_ms(tz0, Clock::now()) * 1e-3;
          const double gb = (static_cast<double>(kBytes) * 3.0 * kPasses) / 1e9;
          std::printf("[4] Zero-Copy Imported Host RAM Triad (48 MiB/pass x %d, 0 copies): "
                      "%.2f GB/s (%.2f ms/pass)\n",
                      kPasses, gb / sec, (sec * 1e3) / kPasses);
          api->free_memory(inst, mc);
          api->free_memory(inst, mb);
          api->free_memory(inst, ma);
        } else {
          if (ma != 0U) api->free_memory(inst, ma);
          if (mb != 0U) api->free_memory(inst, mb);
          if (mc != 0U) api->free_memory(inst, mc);
        }
        std::free(hc);
        std::free(hb);
        std::free(ha);
      }
    }

    // 5. STREAM Triad Memory Bandwidth (3 x 32 MiB = 96 MiB total traffic per pass)
    {
      constexpr std::uint32_t kVec4Count = 2U * 1024U * 1024U; // 32 MiB per buffer
      constexpr std::uint64_t kBufBytes = static_cast<std::uint64_t>(kVec4Count) * 16ULL;
      mf_backend_memory_v1 d_dst = 0U, d_a = 0U, d_b = 0U;
      check_ok(api->allocate_memory(inst, ctx, kBufBytes, 256U, &d_dst), "alloc triad");
      check_ok(api->allocate_memory(inst, ctx, kBufBytes, 256U, &d_a), "alloc triad");
      check_ok(api->allocate_memory(inst, ctx, kBufBytes, 256U, &d_b), "alloc triad");

      for (int w = 0; w < 5; ++w) {
        check_ok(disp.stream_triad_f32(d_dst, d_a, d_b, kVec4Count, 2.5F), "warmup triad");
      }
      check_ok(disp.synchronize(), "warmup triad sync");

      constexpr int kPasses = 32;
      const auto t0 = Clock::now();
      for (int i = 0; i < kPasses; ++i) {
        check_ok(disp.stream_triad_f32(d_dst, d_a, d_b, kVec4Count, 2.5F), "triad");
      }
      check_ok(disp.synchronize(), "triad sync");
      const double sec = elapsed_ms(t0, Clock::now()) * 1e-3;
      const double total_gb = (static_cast<double>(kBufBytes) * 3.0 * kPasses) / 1e9;
      std::printf("[5] STREAM Triad (96 MiB/pass x %d): %.2f GB/s (%.2f ms/pass)\n", kPasses,
                  total_gb / sec, (sec * 1e3) / kPasses);

      api->free_memory(inst, d_b);
      api->free_memory(inst, d_a);
      api->free_memory(inst, d_dst);
    }

    // 6. Peak FP32 Compute (ILP16 FMA)
    {
      constexpr std::uint32_t kWgs = 4096U; // 1,048,576 threads
      constexpr std::uint32_t kIters = 256U;
      mf_backend_memory_v1 d_out = 0U;
      check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(kWgs) * 256ULL * 4ULL,
                                    256U, &d_out),
               "alloc fma");
      check_ok(disp.fma_ilp16_f32(d_out, kWgs, kIters, 1.0001F, 0.0001F), "warmup fma");
      check_ok(disp.synchronize(), "warmup fma sync");

      constexpr int kRuns = 8;
      const auto t0 = Clock::now();
      for (int i = 0; i < kRuns; ++i) {
        check_ok(disp.fma_ilp16_f32(d_out, kWgs, kIters, 1.0001F, 0.0001F), "fma");
      }
      check_ok(disp.synchronize(), "fma sync");
      const double sec = elapsed_ms(t0, Clock::now()) * 1e-3;
      const double flops = static_cast<double>(kWgs) * 256.0 * kIters * 128.0 * kRuns;
      std::printf("[6] Peak FP32 ILP16 FMA: %.2f TFLOP/s (%.2f ms/run)\n", (flops / sec) / 1e12,
                  (sec * 1e3) / kRuns);
      api->free_memory(inst, d_out);
    }

    // 7. Wave32 CoopMat FP16 GEMM (2048x2048x2048)
    if (disp.supports_coopmat_fp16()) {
      constexpr std::uint32_t M = 2048U, N = 2048U, K = 2048U;
      mf_backend_memory_v1 d_a = 0U, d_b = 0U, d_d = 0U;
      check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(M) * K * 2ULL, 256U,
                                    &d_a),
               "alloc gemm A");
      check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(K) * N * 2ULL, 256U,
                                    &d_b),
               "alloc gemm B");
      check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(M) * N * 4ULL, 256U,
                                    &d_d),
               "alloc gemm D");

      std::vector<std::uint16_t> init(static_cast<std::size_t>(M) * K, f32_to_f16(0.01F));
      mf_backend_copy_v1 c{};
      c.struct_size = sizeof(c);
      c.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
      c.destination = d_a;
      c.source = reinterpret_cast<std::uintptr_t>(init.data());
      c.byte_count = init.size() * 2ULL;
      check_ok(api->copy(inst, q, &c, 0U), "copy gemm A");
      c.destination = d_b;
      check_ok(api->copy(inst, q, &c, 0U), "copy gemm B");

      for (int w = 0; w < 3; ++w) {
        check_ok(disp.gemm_coopmat_fp16(d_a, d_b, d_d, M, N, K, 1.0F), "warmup gemm");
      }
      check_ok(disp.synchronize(), "warmup gemm sync");

      constexpr int kRuns = 16;
      const auto t0 = Clock::now();
      for (int i = 0; i < kRuns; ++i) {
        check_ok(disp.gemm_coopmat_fp16(d_a, d_b, d_d, M, N, K, 1.0F), "gemm");
      }
      check_ok(disp.synchronize(), "gemm sync");
      const double sec = elapsed_ms(t0, Clock::now()) * 1e-3;
      const double flops = 2.0 * M * N * K * kRuns;
      std::printf("[7] Wave32 CoopMat FP16->FP32 GEMM (%ux%ux%u): %.2f TFLOP/s (%.2f ms/gemm)\n", M,
                  N, K, (flops / sec) / 1e12, (sec * 1e3) / kRuns);

      api->free_memory(inst, d_d);
      api->free_memory(inst, d_b);
      api->free_memory(inst, d_a);
    }

    // 8. Qwen2.5-7B Shape W4A32 Decode GEMV (N=18944, K=3584) + Graph Replay
    {
      constexpr std::uint32_t N = 18944U, K = 3584U;
      const std::uint64_t w_bytes = static_cast<std::uint64_t>(N) * (K / 2ULL);
      const std::uint64_t s_bytes = static_cast<std::uint64_t>(N) * (K / 32ULL) * 4ULL;
      const std::uint64_t x_bytes = static_cast<std::uint64_t>(K) * 4ULL;
      const std::uint64_t y_bytes = static_cast<std::uint64_t>(N) * 4ULL;

      mf_backend_memory_v1 d_w = 0U, d_s = 0U, d_x = 0U, d_y = 0U;
      check_ok(api->allocate_memory(inst, ctx, w_bytes, 256U, &d_w), "alloc w4");
      check_ok(api->allocate_memory(inst, ctx, s_bytes, 256U, &d_s), "alloc scale");
      check_ok(api->allocate_memory(inst, ctx, x_bytes, 256U, &d_x), "alloc x");
      check_ok(api->allocate_memory(inst, ctx, y_bytes, 256U, &d_y), "alloc y");

      for (int w = 0; w < 5; ++w) {
        check_ok(disp.gemv_w4_f32(d_w, d_s, d_x, d_y, N, K), "warmup gemv");
      }
      check_ok(disp.synchronize(), "warmup gemv sync");

      constexpr int kRuns = 64;
      const auto t0 = Clock::now();
      for (int i = 0; i < kRuns; ++i) {
        check_ok(disp.gemv_w4_f32(d_w, d_s, d_x, d_y, N, K), "gemv");
      }
      check_ok(disp.synchronize(), "gemv sync");
      const double sec = elapsed_ms(t0, Clock::now()) * 1e-3;
      const double total_gb =
          static_cast<double>(w_bytes + s_bytes + x_bytes + y_bytes) * kRuns / 1e9;
      std::printf("[8] Qwen2.5-7B W4A32 Decode GEMV (F32 scale, %ux%u): %.2f GB/s (%.3f ms/gemv)\n",
                  N, K, total_gb / sec, (sec * 1e3) / kRuns);

      if ((caps.capability_flags & (MF_VULKAN_UNI_CAP_STORAGE_16BIT | MF_VULKAN_UNI_CAP_FLOAT16)) ==
          (MF_VULKAN_UNI_CAP_STORAGE_16BIT | MF_VULKAN_UNI_CAP_FLOAT16)) {
        const std::uint64_t s16_bytes = static_cast<std::uint64_t>(N) * (K / 32ULL) * 2ULL;
        mf_backend_memory_v1 d_s16 = 0U;
        check_ok(api->allocate_memory(inst, ctx, s16_bytes, 256U, &d_s16), "alloc s16");
        for (int w = 0; w < 5; ++w) {
          check_ok(disp.gemv_w4_f16s(d_w, d_s16, d_x, d_y, N, K), "warmup gemv16");
        }
        check_ok(disp.synchronize(), "warmup gemv16 sync");
        const auto t16 = Clock::now();
        for (int i = 0; i < kRuns; ++i) {
          check_ok(disp.gemv_w4_f16s(d_w, d_s16, d_x, d_y, N, K), "gemv16");
        }
        check_ok(disp.synchronize(), "gemv16 sync");
        const double sec16 = elapsed_ms(t16, Clock::now()) * 1e-3;
        const double gb16 =
            static_cast<double>(w_bytes + s16_bytes + x_bytes + y_bytes) * kRuns / 1e9;
        std::printf(
            "[8b] Qwen2.5-7B W4A32 Decode GEMV (F16 scale 4.5b, %ux%u): %.2f GB/s (%.3f ms/gemv)\n",
            N, K, gb16 / sec16, (sec16 * 1e3) / kRuns);
        api->free_memory(inst, d_s16);
      }

      api->free_memory(inst, d_y);
      api->free_memory(inst, d_x);
      api->free_memory(inst, d_s);
      api->free_memory(inst, d_w);
    }

    // 9. Causal GQA FlashAttention-2 (Qwen2.5-7B shape: B=1, Hq=28, Hkv=4, S=512, D=128)
    {
      constexpr std::uint32_t B = 1U, Hq = 28U, Hkv = 4U, S = 512U, D = 128U;
      mf_backend_memory_v1 d_q = 0U, d_k = 0U, d_v = 0U, d_o = 0U;
      check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(B) * Hq * S * D * 4ULL,
                                    256U, &d_q),
               "alloc Q");
      check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(B) * Hkv * S * D * 4ULL,
                                    256U, &d_k),
               "alloc K");
      check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(B) * Hkv * S * D * 4ULL,
                                    256U, &d_v),
               "alloc V");
      check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(B) * Hq * S * D * 4ULL,
                                    256U, &d_o),
               "alloc O");

      const float scale = 1.0F / std::sqrt(static_cast<float>(D));
      check_ok(disp.flash_attention_v2(d_q, d_k, d_v, d_o, B, Hq, Hkv, S, S, D, scale, true),
               "warmup fa2");
      check_ok(disp.synchronize(), "warmup fa2 sync");

      constexpr int kRuns = 16;
      const auto t0 = Clock::now();
      for (int i = 0; i < kRuns; ++i) {
        check_ok(disp.flash_attention_v2(d_q, d_k, d_v, d_o, B, Hq, Hkv, S, S, D, scale, true),
                 "fa2");
      }
      check_ok(disp.synchronize(), "fa2 sync");
      const double sec = elapsed_ms(t0, Clock::now()) * 1e-3;
      const double flops = 2.0 * B * Hq * S * S * D * kRuns;
      std::printf(
          "[9] Causal GQA FlashAttention-2 FP32 (Hq=%u/Hkv=%u, S=%u, D=%u): %.3f ms/call (%.2f TFLOP/s)\n",
          Hq, Hkv, S, D, (sec * 1e3) / kRuns, (flops / sec) / 1e12);

      api->free_memory(inst, d_o);
      api->free_memory(inst, d_v);
      api->free_memory(inst, d_k);
      api->free_memory(inst, d_q);
    }

    // 10. Hardware Matrix-Core Causal GQA FlashAttention-2 FP16 (S=512 and S=1024, D=128)
    if (disp.supports_coopmat_fp16()) {
      for (const std::uint32_t S : {512U, 1024U}) {
        constexpr std::uint32_t B = 1U, Hq = 28U, Hkv = 4U, D = 128U;
        mf_backend_memory_v1 d_q = 0U, d_k = 0U, d_v = 0U, d_o = 0U;
        check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(B) * Hq * S * D * 2ULL,
                                      256U, &d_q),
                 "alloc Q16");
        check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(B) * Hkv * S * D * 2ULL,
                                      256U, &d_k),
                 "alloc K16");
        check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(B) * Hkv * S * D * 2ULL,
                                      256U, &d_v),
                 "alloc V16");
        check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(B) * Hq * S * D * 4ULL,
                                      256U, &d_o),
                 "alloc O32");

        const float scale = 1.0F / std::sqrt(static_cast<float>(D));
        for (int w = 0; w < 3; ++w) {
          check_ok(disp.flash_attention_v2_coopmat_fp16(d_q, d_k, d_v, d_o, B, Hq, Hkv, S, S, D,
                                                        scale, true),
                   "warmup fa2_cm");
        }
        check_ok(disp.synchronize(), "warmup fa2_cm sync");

        constexpr int kRuns = 32;
        const auto t0 = Clock::now();
        for (int i = 0; i < kRuns; ++i) {
          check_ok(disp.flash_attention_v2_coopmat_fp16(d_q, d_k, d_v, d_o, B, Hq, Hkv, S, S, D,
                                                        scale, true),
                   "fa2_cm");
        }
        check_ok(disp.synchronize(), "fa2_cm sync");
        const double sec = elapsed_ms(t0, Clock::now()) * 1e-3;
        const double flops = 2.0 * B * Hq * S * S * D * kRuns;
        std::printf("[10] CoopMat FP16 Causal GQA FlashAttention-2 (Hq=%u/Hkv=%u, S=%u, D=%u): "
                    "%.3f ms/call (%.2f TFLOP/s)\n",
                    Hq, Hkv, S, D, (sec * 1e3) / kRuns, (flops / sec) / 1e12);

        api->free_memory(inst, d_o);
        api->free_memory(inst, d_v);
        api->free_memory(inst, d_k);
        api->free_memory(inst, d_q);
      }
    }

    // 11. Vectorized Single-Pass RMSNorm (Qwen2.5-7B shape: 512x3584) + Vec4 SwiGLU (512x18944)
    {
      constexpr std::uint32_t kRows = 512U, kCols = 3584U;
      mf_backend_memory_v1 d_x = 0U, d_w = 0U, d_o = 0U;
      check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(kRows) * kCols * 4ULL,
                                    256U, &d_x),
               "alloc rms x");
      check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(kCols) * 4ULL, 256U,
                                    &d_w),
               "alloc rms w");
      check_ok(api->allocate_memory(inst, ctx, static_cast<std::uint64_t>(kRows) * kCols * 4ULL,
                                    256U, &d_o),
               "alloc rms o");
      for (int w = 0; w < 5; ++w) {
        check_ok(disp.rmsnorm_f32(d_o, d_x, d_w, kRows, kCols, 1e-6F), "warm rms");
      }
      check_ok(disp.synchronize(), "warm rms sync");
      constexpr int kRuns = 64;
      const auto t0 = Clock::now();
      for (int i = 0; i < kRuns; ++i) {
        check_ok(disp.rmsnorm_f32(d_o, d_x, d_w, kRows, kCols, 1e-6F), "rms");
      }
      check_ok(disp.synchronize(), "rms sync");
      const double sec = elapsed_ms(t0, Clock::now()) * 1e-3;
      const double gb = static_cast<double>(kRows) * kCols * 8.0 * kRuns / 1e9;
      std::printf("[11] Single-Pass Vec4 RMSNorm (%ux%u): %.2f GB/s (%.3f ms/call)\n", kRows, kCols,
                  gb / sec, (sec * 1e3) / kRuns);
      api->free_memory(inst, d_o);
      api->free_memory(inst, d_w);
      api->free_memory(inst, d_x);
    }
  }

  api->destroy_queue(inst, q);
  api->destroy_context(inst, ctx);
  api->destroy_instance(inst);
  dlclose(dl);
  return 0;
}
