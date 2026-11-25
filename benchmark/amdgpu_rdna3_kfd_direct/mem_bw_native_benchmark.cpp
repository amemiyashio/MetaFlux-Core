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
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include "dpm_guard.hpp"

using namespace metaflux::backend::amdgpu_rdna3_kfd_direct;

namespace {

struct ReadArgs {
  uint64_t src;
  uint64_t dummy_sink;
  uint64_t num_vecs;
  uint32_t num_wgs;
  uint32_t pad;
};

struct WriteArgs {
  uint64_t dst;
  uint32_t val;
  uint32_t pad0;
  uint64_t num_vecs;
  uint32_t num_wgs;
  uint32_t pad1;
};

struct CopyArgs {
  uint64_t dst;
  uint64_t src;
  uint64_t num_vecs;
  uint32_t num_wgs;
  uint32_t pad;
};

struct TriadArgs {
  uint64_t c;
  uint64_t a;
  uint64_t b;
  float alpha;
  uint32_t pad0;
  uint64_t num_vecs;
  uint32_t num_wgs;
  uint32_t pad1;
};

struct L2PunchArgs {
  uint64_t src;
  uint64_t dummy_sink;
  uint64_t num_vecs;
  uint32_t num_wgs;
  uint32_t repeat_count;
};

struct L2TriadArgs {
  uint64_t c;
  uint64_t a;
  uint64_t b;
  float alpha;
  uint32_t pad0;
  uint64_t num_vecs;
  uint32_t num_wgs;
  uint32_t repeat_count;
};

#include "mem_bw_acceptance.hpp"

/* Locate the repository root by walking up from a starting directory until the
 * manage-host-privilege helper script exists. The old implementation used a
 * relative path from the process CWD, which silently failed whenever the
 * benchmark ran from its build directory and left the DPM profile unlocked. */
std::filesystem::path find_repo_root(const std::filesystem::path& start) {
  const std::filesystem::path relative =
      ".agent/repo_entry/repo_host_privilege.py";
  std::error_code ec;
  std::filesystem::path dir = std::filesystem::absolute(start, ec);
  if (ec) return {};
  for (int i = 0; i < 12; ++i) {
    if (std::filesystem::exists(dir / relative, ec)) return dir;
    if (!dir.has_parent_path() || dir.parent_path() == dir) break;
    dir = dir.parent_path();
  }
  return {};
}

/* RAII DPM guard: locks profile_peak while the benchmark measures and always
 * restores the automatic profile, including on early failure paths. */
using DpmGuard = StandardDpmGuard;

int g_total_faults = 0;

bool bench_op(
    const char* op_name,
    KfdQueue& queue,
    KfdFence& fence,
    const KfdKernel& kernel,
    uint64_t kernarg_va,
    uint32_t grid_x,
    uint16_t block_x,
    std::size_t total_bytes_transferred,
    std::size_t bench_runs = 30) {

  // 1. Warmup (locks DPM clocks into their sustained state)
  for (int w = 0; w < 3; ++w) {
    fence.reset(1);
    (void)queue.submit_kernel(kernel, kernarg_va, grid_x, 1, 1, block_x, 1, 1, &fence);
    if (!fence.wait_equal(0, std::chrono::seconds(15))) {
      std::fprintf(stderr, "  FAULT(warmup) %-24s : GPU did not complete (driver reset likely)\n", op_name);
      ++g_total_faults;
      return false;
    }
  }

  // 2. Timed runs. A desktop compositor shares this memory bus, so single
  //    samples swing between contended and uncontended regimes; 30 samples
  //    with a top-half median separate the two.
  std::vector<uint64_t> latencies_ns;
  latencies_ns.reserve(bench_runs);
  int faults = 0;
  for (std::size_t it = 0; it < bench_runs; ++it) {
    fence.reset(1);
    auto t0 = std::chrono::steady_clock::now();
    (void)queue.submit_kernel(kernel, kernarg_va, grid_x, 1, 1, block_x, 1, 1, &fence);
    bool done = fence.wait_equal(0, std::chrono::seconds(15));
    auto t1 = std::chrono::steady_clock::now();
    if (!done) {
      ++faults;
      ++g_total_faults;
      continue;
    }
    latencies_ns.push_back(static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
  }
  if (latencies_ns.size() < bench_runs / 2) {
    std::fprintf(stderr, "  FAULT %-24s : %d/%zu dispatches timed out\n",
                 op_name, faults, bench_runs);
    return false;
  }

  std::sort(latencies_ns.begin(), latencies_ns.end());
  const std::size_t n = latencies_ns.size();
  const double p50_ns = static_cast<double>(latencies_ns[n / 2]);
  // Top-half median: median of the fastest half = uncontended-regime estimate.
  const double top_ns = static_cast<double>(latencies_ns[n / 4]);
  const double peak_ns = static_cast<double>(latencies_ns[0]);

  const double to_gb = 1e9 / 1e9;
  std::printf("  %-28s: topMed = \033[1;32m%7.2f GB/s\033[0m (Peak: \033[1;33m%7.2f GB/s\033[0m, p50: %7.2f GB/s) | %6.1f us | faults %d/%zu\n",
              op_name,
              (static_cast<double>(total_bytes_transferred) / top_ns) * to_gb,
              (static_cast<double>(total_bytes_transferred) / peak_ns) * to_gb,
              (static_cast<double>(total_bytes_transferred) / p50_ns) * to_gb,
              p50_ns / 1e3, faults, bench_runs);
  return true;
}

bool verify_read(
    KfdQueue& queue, KfdFence& fence, const KfdKernel& k_verify,
    std::shared_ptr<KfdBuffer> src, std::shared_ptr<KfdBuffer> sink,
    std::shared_ptr<KfdBuffer> kargs, uint64_t num_vecs, uint32_t num_wgs,
    uint32_t block_x, uint32_t pattern, bool vector_pattern = false) {
  std::vector<uint32_t> input(num_vecs * 4);
  for (std::size_t i = 0; i < input.size(); ++i) input[i] = pattern + (vector_pattern ? static_cast<uint32_t>(i % 4) : 0);
  const auto reference = fingerprint(input);
  std::memset(sink->cpu_ptr(), 0, 4096);
  ReadArgs args{ src->gpu_va(), sink->gpu_va(), num_vecs, num_wgs, 0 };
  std::memcpy(kargs->cpu_ptr(), &args, sizeof(args));
  fence.reset(1);
  (void)queue.submit_kernel(k_verify, kargs->gpu_va(), num_wgs * block_x, 1, 1,
                            static_cast<uint16_t>(block_x), 1, 1, &fence);
  if (!fence.wait_equal(0, std::chrono::seconds(30))) {
    std::fprintf(stderr, "read-verify kernel timed out\n");
    return false;
  }
  if (read_partials(*sink, num_wgs) != reference) {
    std::fprintf(stderr, "read verification FAILED: indexed fingerprint differs\n");
    return false;
  }
  return true;
}

} // namespace

int main(int argc, char** argv) {
  std::printf("=================================================================\n");
  std::printf("  MetaFlux Direct Hardware Memory Hierarchy Bandwidth Benchmark   \n");
  std::printf("  Architecture: AMD RDNA3 (gfx1103) Wave32 Vector Memory Units    \n");
  std::printf("  Hierarchy: 2048 KiB L2 (carveout-only caching!), DDR5 DRAM bus  \n");
  std::printf("  Metrics: Strictly Physical Hardware Bytes, Correctness-Gated    \n");
  std::printf("=================================================================\n");

  std::filesystem::path hsaco_path = (argc > 1)
      ? std::filesystem::path(argv[1])
      : std::filesystem::path("tmp/build/dev/benchmark/amdgpu_rdna3_kfd_direct/mem_bw_direct_stream.hsaco");
  if (!std::filesystem::exists(hsaco_path)) {
    std::filesystem::path fallback =
        std::filesystem::path("tmp/build/bench/benchmark/amdgpu_rdna3_kfd_direct/mem_bw_direct_stream.hsaco");
    if (std::filesystem::exists(fallback)) hsaco_path = fallback;
  }
  // Section selector: the gfx1103 KFD path faults roughly once per hundred
  // dispatches (VM fault -> MES reset -> process death), so each section can
  // run in its own process to keep one platform fault from taking down the
  // whole sweep. "all" keeps the historical single-invocation behavior.
  const std::string section = (argc > 2) ? argv[2] : "all";
  if (section == "sample" && argc == 9 && std::string(argv[3]) == "cpu") {
    return acceptance_samples(argv[3], argv[4], argv[5], std::strtoull(argv[6], nullptr, 10),
                              std::strtoull(argv[7], nullptr, 10), static_cast<uint32_t>(std::strtoul(argv[8], nullptr, 10)),
                              nullptr, nullptr, nullptr, nullptr);
  }

  // Initialization failures return 77 to honor the suite-wide SKIP_RETURN_CODE
  // contract (a machine without a gfx1103 GPU / /dev/kfd access skips, not fails).
  KfdDevice device;
  AmdgpuStatus status = device.initialize();
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "No usable gfx1103 device (%s); skipping.\n", status_string(status));
    return 77;
  }

  KfdMemoryPool pool;
  status = pool.initialize(device);
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "No usable memory pool (%s); skipping.\n", status_string(status));
    return 77;
  }

  KfdQueue queue;
  status = queue.initialize(device, pool, 1024);
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "No usable compute queue (%s); skipping.\n", status_string(status));
    return 77;
  }

  KfdFence fence(pool);

  KfdKernel k_read, k_read_deep8, k_write, k_copy, k_copy_deep8, k_triad;
  KfdKernel k_l2_read, k_l2_triad, k_read_verify;

  auto load_k = [&](KfdKernel& k, const char* name) {
    std::string kd_name = std::string(name) + ".kd";
    if (k.load_from_file(device, hsaco_path.string(), kd_name) == AmdgpuStatus::Success) return true;
    return k.load_from_file(device, hsaco_path.string(), name) == AmdgpuStatus::Success;
  };

  if (!load_k(k_read, "mem_stream_read_b128") ||
      !load_k(k_read_deep8, "mem_stream_read_deep8_b128") ||
      !load_k(k_write, "mem_stream_write_b128") ||
      !load_k(k_copy, "mem_stream_copy_b128") ||
      !load_k(k_copy_deep8, "mem_stream_copy_deep8_b128") ||
      !load_k(k_triad, "mem_stream_triad_b128") ||
      !load_k(k_l2_read, "mem_stream_l2_read_punchthrough") ||
      !load_k(k_l2_triad, "mem_stream_l2_triad_punchthrough") ||
      !load_k(k_read_verify, "mem_stream_read_verify")) {
    std::fprintf(stderr, "Failed to load kernels from %s\n", hsaco_path.string().c_str());
    return 1;
  }

  std::printf("Successfully loaded all 9 memory hierarchy streaming kernels.\n");

  if (section == "oracle") return acceptance_oracle(pool, queue, fence, k_read_verify);
  if (section == "sample" && argc == 9) {
    const std::string op = argv[5];
    if ((std::string(argv[4]) != "shared-host" && std::string(argv[4]) != "coarse") ||
        (op != "read" && op != "write" && op != "copy" && op != "triad")) return 2;
    const KfdKernel* selected = op == "read" ? &k_read_verify : op == "write" ? &k_write : op == "copy" ? &k_copy : &k_triad;
    return acceptance_samples(argv[3], argv[4], op, std::strtoull(argv[6], nullptr, 10),
                              std::strtoull(argv[7], nullptr, 10), static_cast<uint32_t>(std::strtoul(argv[8], nullptr, 10)),
                              &pool, &queue, &fence, selected);
  }

  DpmGuard dpm(find_repo_root(std::filesystem::current_path()));
  dpm.lock_peak();

  const uint32_t block_x = 256;
  const uint32_t dram_wgs = 24;  // 2 WGs per CU (12 CUs); validated optimum
  const uint32_t l2_wgs = 48;    // more streams scale the L2 crossbar (+5%)
  const uint32_t dram_grid = dram_wgs * block_x;
  const uint32_t l2_grid = l2_wgs * block_x;

  // =========================================================================
  // SECTION 1: L2 PUNCH-THROUGH on the VRAM carveout.
  // gfx1103 L2 does NOT cache fine-grained system memory: the same punch
  // kernel over GTT buffers measures DRAM speed (~90 GB/s). Only the coarse
  // carveout is L2-cacheable, so L2 sections must use gpu-local buffers.
  // =========================================================================
  if (section == "all" || section == "l2") {
    std::printf("\n=================================================================\n");
    std::printf("  SECTION 1: L2 PUNCH-THROUGH (gpu-local carveout, 2048 KiB L2)\n");
    std::printf("=================================================================\n");

    const std::size_t l2_capacity = 2 * 1024 * 1024;
    auto l2_a = pool.allocate_gpu_local(l2_capacity);
    auto l2_b = pool.allocate_gpu_local(l2_capacity);
    auto l2_c = pool.allocate_gpu_local(l2_capacity);
    auto sink = pool.allocate_shared_host(4096);
    auto kargs = pool.allocate_kernarg(sizeof(L2TriadArgs));
    if (!l2_a || !l2_b || !l2_c || !sink || !kargs) {
      std::fprintf(stderr, "Failed to allocate L2 carveout buffers\n");
      return 1;
    }
    // Let the driver finish instantiating the fresh carveout backing pages
    // before the first dispatch: dispatching into pages that are not yet
    // present raises a fatal gfxhub page fault on this platform.
    std::this_thread::sleep_for(std::chrono::milliseconds(4));

    // Prime the carveout pages into L2 with a full pass before measuring.
    {
      L2PunchArgs args{ l2_a->gpu_va(), sink->gpu_va(), l2_capacity / 16, l2_wgs, 1 };
      std::memcpy(kargs->cpu_ptr(), &args, sizeof(args));
      fence.reset(1);
      (void)queue.submit_kernel(k_l2_read, kargs->gpu_va(), l2_grid, 1, 1,
                                static_cast<uint16_t>(block_x), 1, 1, &fence);
      (void)fence.wait_equal(0, std::chrono::seconds(30));
    }

    // Carveout read-verification roundtrip FIRST (a later platform fault
    // cannot invalidate an already-recorded correctness result): write a
    // known pattern with the DRAM-verified write kernel, then XOR-reduce via
    // the verify kernel. (val % 4 == 0 makes (v,v+1,v+2,v+3) XOR-fold to
    // zero per 16-byte vector.)
    {
      const std::size_t verify_bytes = 512 * 1024;
      const uint64_t num_vecs = verify_bytes / 16;
      const uint32_t val = 0x12345678u;
      bool ok = false;
      for (int attempt = 0; attempt < 2 && !ok; ++attempt) {
        WriteArgs wa{ l2_c->gpu_va(), val, 0, num_vecs, l2_wgs, 0 };
        std::memcpy(kargs->cpu_ptr(), &wa, sizeof(wa));
        fence.reset(1);
        (void)queue.submit_kernel(k_write, kargs->gpu_va(), l2_grid, 1, 1,
                                  static_cast<uint16_t>(block_x), 1, 1, &fence);
        if (!fence.wait_equal(0, std::chrono::seconds(30))) {
          std::fprintf(stderr, "L2 write-priming kernel timed out (attempt %d)\n", attempt);
          continue;
        }
        ok = verify_read(queue, fence, k_read_verify, l2_c, sink, kargs,
                         num_vecs, l2_wgs, block_x, val, true);
      }
      std::printf("  L2 carveout read-verify (write->XOR roundtrip): %s\n",
                  ok ? "\033[1;32mPASSED\033[0m" : "\033[1;31mFAILED\033[0m");
      if (!ok) return 1;
    }

    const std::vector<std::size_t> l2_sizes = { 512 * 1024, 1024 * 1024 };
    constexpr uint32_t L2_REPEATS = 500;

    for (std::size_t l2_bytes : l2_sizes) {
      const uint64_t num_vecs = l2_bytes / 16;
      const std::size_t total_read_bytes = l2_bytes * L2_REPEATS;
      const std::size_t total_triad_bytes = l2_bytes * 3 * L2_REPEATS;

      std::printf("\n--- L2 Cache Resident: %.2f MiB (%u Inner Passes) ---\n",
                  static_cast<double>(l2_bytes) / (1024.0 * 1024.0), L2_REPEATS);

      {
        L2PunchArgs args{ l2_a->gpu_va(), sink->gpu_va(), num_vecs, l2_wgs, L2_REPEATS };
        std::memcpy(kargs->cpu_ptr(), &args, sizeof(args));
        bench_op("L2 Crossbar Read", queue, fence, k_l2_read, kargs->gpu_va(),
                 l2_grid, static_cast<uint16_t>(block_x), total_read_bytes);
      }

      {
        // Note: 1 MiB x 3 buffers = 3 MiB total working set exceeds the 2 MiB
        // L2, so this size measures the L2->carveout spill path, not pure L2.
        L2TriadArgs args{ l2_c->gpu_va(), l2_a->gpu_va(), l2_b->gpu_va(), 2.5f, 0,
                          num_vecs, l2_wgs, L2_REPEATS };
        std::memcpy(kargs->cpu_ptr(), &args, sizeof(args));
        bench_op("L2 Crossbar Triad (2R+1W)", queue, fence, k_l2_triad, kargs->gpu_va(),
                 l2_grid, static_cast<uint16_t>(block_x), total_triad_bytes);
      }
    }
  }

  // =========================================================================
  // SECTION 2: PHYSICAL DRAM STREAMING (fine-grained shared host memory).
  // Placement does not change DRAM streaming (verified equivalent on the
  // carveout), so these use CPU-visible buffers to allow full verification.
  // =========================================================================
  if (section == "all" || section == "dram") {
    std::printf("\n=================================================================\n");
    std::printf("  SECTION 2: PHYSICAL DRAM STREAMING (Dual-Channel DDR5 Ceiling) \n");
    std::printf("=================================================================\n");

    const std::size_t max_bytes = 128 * 1024 * 1024;
    auto buf_a = pool.allocate_shared_host(max_bytes);
    auto buf_b = pool.allocate_shared_host(max_bytes);
    auto buf_c = pool.allocate_shared_host(max_bytes);
    auto buf_sink = pool.allocate_shared_host(4096);
    auto kargs_buf = pool.allocate_kernarg(sizeof(L2TriadArgs));
    if (!buf_a || !buf_b || !buf_c || !buf_sink || !kargs_buf) {
      std::fprintf(stderr, "Failed to allocate memory buffers\n");
      return 1;
    }

    const uint32_t pattern_a = 0x5A5A5A5Au;
    std::memset(buf_a->cpu_ptr(), 0x5A, max_bytes);
    std::memset(buf_b->cpu_ptr(), 0xA5, max_bytes);
    std::memset(buf_c->cpu_ptr(), 0x00, max_bytes);
    // Same driver page-instantiation settle as the carveout path: the first
    // dispatch right after large fresh allocations can fault on pages the
    // kernel has not yet finished mapping.
    std::this_thread::sleep_for(std::chrono::milliseconds(4));

    const std::vector<std::size_t> dram_sizes = { 16 * 1024 * 1024, 64 * 1024 * 1024, 128 * 1024 * 1024 };

  for (std::size_t dram_bytes : dram_sizes) {
    const uint64_t num_vecs = dram_bytes / 16;

    std::printf("\n--- DRAM Streaming: %.1f MiB Buffer (%lu 128-bit vecs) ---\n",
                static_cast<double>(dram_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long>(num_vecs));

    // Correctness gate 1: read oracle (XOR of the repeating pattern).
    if (!verify_read(queue, fence, k_read_verify, buf_a, buf_sink, kargs_buf,
                     num_vecs, dram_wgs, block_x,
                     pattern_a)) {
      return 1;
    }
    std::printf("  DRAM read-verify (XOR oracle): \033[1;32mPASSED\033[0m\n");

    // 1. Read 4x
    {
      ReadArgs args{ buf_a->gpu_va(), buf_sink->gpu_va(), num_vecs, dram_wgs, 0 };
      std::memcpy(kargs_buf->cpu_ptr(), &args, sizeof(args));
      bench_op("DRAM Read (128-bit 4x)", queue, fence, k_read, kargs_buf->gpu_va(),
               dram_grid, static_cast<uint16_t>(block_x), dram_bytes);
    }

    // 2. Read Deep 8x
    {
      ReadArgs args{ buf_a->gpu_va(), buf_sink->gpu_va(), num_vecs, dram_wgs, 0 };
      std::memcpy(kargs_buf->cpu_ptr(), &args, sizeof(args));
      bench_op("DRAM Read (128-bit 8x Deep)", queue, fence, k_read_deep8, kargs_buf->gpu_va(),
               dram_grid, static_cast<uint16_t>(block_x), dram_bytes);
    }

    // 3. Write 4x + content verification
    {
      const uint32_t wval = 0x12345678u;
      WriteArgs args{ buf_c->gpu_va(), wval, 0, num_vecs, dram_wgs, 0 };
      std::memcpy(kargs_buf->cpu_ptr(), &args, sizeof(args));
      bench_op("DRAM Write (128-bit 4x)", queue, fence, k_write, kargs_buf->gpu_va(),
               dram_grid, static_cast<uint16_t>(block_x), dram_bytes);
      const uint32_t* out = static_cast<const uint32_t*>(buf_c->cpu_ptr());
      bool ok = true;
      for (std::size_t i = 0; i < dram_bytes / 16 && ok; ++i) {
        ok = out[i * 4 + 0] == wval && out[i * 4 + 1] == wval + 1 &&
             out[i * 4 + 2] == wval + 2 && out[i * 4 + 3] == wval + 3;
      }
      std::printf("  Write content verification: %s\n", ok ? "\033[1;32mPASSED\033[0m" : "\033[1;31mFAILED\033[0m");
      if (!ok) return 1;
    }

    // 4. Copy 4x + content verification
    {
      CopyArgs args{ buf_c->gpu_va(), buf_a->gpu_va(), num_vecs, dram_wgs, 0 };
      std::memcpy(kargs_buf->cpu_ptr(), &args, sizeof(args));
      bench_op("DRAM Copy (128-bit 4x: R+W)", queue, fence, k_copy, kargs_buf->gpu_va(),
               dram_grid, static_cast<uint16_t>(block_x), dram_bytes * 2);
      const bool ok = std::memcmp(buf_c->cpu_ptr(), buf_a->cpu_ptr(), dram_bytes) == 0;
      std::printf("  Copy content verification: %s\n", ok ? "\033[1;32mPASSED\033[0m" : "\033[1;31mFAILED\033[0m");
      if (!ok) return 1;
    }

    // 5. Copy Deep 8x + content verification
    {
      CopyArgs args{ buf_c->gpu_va(), buf_a->gpu_va(), num_vecs, dram_wgs, 0 };
      std::memcpy(kargs_buf->cpu_ptr(), &args, sizeof(args));
      bench_op("DRAM Copy (128-bit 8x: R+W)", queue, fence, k_copy_deep8, kargs_buf->gpu_va(),
               dram_grid, static_cast<uint16_t>(block_x), dram_bytes * 2);
      const bool ok = std::memcmp(buf_c->cpu_ptr(), buf_a->cpu_ptr(), dram_bytes) == 0;
      std::printf("  Copy-8x content verification: %s\n", ok ? "\033[1;32mPASSED\033[0m" : "\033[1;31mFAILED\033[0m");
      if (!ok) return 1;
    }

    // 6. Triad (STREAM 2R+1W) + content verification
    {
      const float alpha = 2.5f;
      TriadArgs args{ buf_c->gpu_va(), buf_a->gpu_va(), buf_b->gpu_va(), alpha, 0, num_vecs, dram_wgs, 0 };
      std::memcpy(kargs_buf->cpu_ptr(), &args, sizeof(args));
      bench_op("DRAM Triad (STREAM: 2R+1W)", queue, fence, k_triad, kargs_buf->gpu_va(),
               dram_grid, static_cast<uint16_t>(block_x), dram_bytes * 3);
      const float* fa = static_cast<const float*>(buf_a->cpu_ptr());
      const float* fb = static_cast<const float*>(buf_b->cpu_ptr());
      const float* fc = static_cast<const float*>(buf_c->cpu_ptr());
      bool ok = true;
      const std::size_t elems = dram_bytes / 4;
      for (std::size_t i = 0; i < elems && ok; ++i) {
        ok = fc[i] == fa[i] + alpha * fb[i];
      }
      std::printf("  Triad content verification: %s\n", ok ? "\033[1;32mPASSED\033[0m" : "\033[1;31mFAILED\033[0m");
      if (!ok) return 1;
    }
    }
  }

  if (g_total_faults > 0) {
    std::printf("\nWARNING: %d dispatch fault(s) observed; affected operations were reported above.\n",
                g_total_faults);
  }

  std::printf("\n=================================================================\n");
  std::printf("  Memory Hierarchy Benchmark Completed%s  \n",
              g_total_faults == 0 ? " Clean!" : " (with faults)");
  std::printf("=================================================================\n");
  return g_total_faults > 0 ? 1 : 0;
}
