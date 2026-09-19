/* PagedAttention GQA placement benchmark (gfx1103, production FP16 kernel).
 *
 * Runs the production paged_attention_gqa_f16 kernel from the embedded
 * native kernel blob (the same code object the daemon executes) and
 * measures decode-call latency with the KV-cache on the host pool (GTT,
 * not L2-cached) versus the carveout (L2-cacheable) - the placement law
 * applied to the LLM decode hot path.
 *
 * Protocol mirrors the sibling benchmarks: deterministic exact-fp16 fill,
 * full CPU reference comparison of every output element on the host run
 * (online softmax replicated from the kernel), then warmups and timed
 * runs. The carveout placement reports latency only; its kernel identity
 * is proven by the host run.
 *
 * Launch geometry (from the kernel source): workgroup (32, gqa_ratio, 1),
 * grid (32, num_q_heads, batch_size).
 */
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/native_kernels_blob.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/queue.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/types.hpp"
#include "dpm_guard.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace metaflux::backend::amdgpu_rdna3_kfd_direct;

namespace {

constexpr uint32_t kBatch = 2;
constexpr uint32_t kQHeads = 32;
constexpr uint32_t kKvHeads = 8;
constexpr uint32_t kHeadDim = 64;
constexpr uint32_t kBlockSize = 32;
constexpr uint32_t kSeqLen = 2048;
constexpr uint32_t kMaxBlocksPerSeq = (kSeqLen + kBlockSize - 1) / kBlockSize;
constexpr float kScale = 0.125f;  // 1/sqrt(64)

uint16_t f2h(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  uint32_t sign = (x >> 31) & 1;
  int32_t e = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
  uint32_t m = (x >> 13) & 0x3FF;
  if (e <= 0) return static_cast<uint16_t>(sign << 15);
  if (e >= 31) return static_cast<uint16_t>((sign << 15) | 0x7C00);
  return static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(e) << 10) | m);
}

float h2f(uint16_t h) {
  uint32_t sign = (h >> 15) & 1, e = (h >> 10) & 0x1F, mt = h & 0x3FF;
  uint32_t r;
  if (e == 0) r = (mt == 0) ? (sign << 31) : 0;
  else if (e == 31) r = (sign << 31) | 0x7F800000 | (mt << 13);
  else r = (sign << 31) | ((e - 15 + 127) << 23) | (mt << 13);
  float f;
  std::memcpy(&f, &r, 4);
  return f;
}

struct PagedArgs {
  uint64_t out;
  uint64_t q;
  uint64_t k_cache;
  uint64_t v_cache;
  uint64_t block_tables;
  uint64_t seq_lens;
  uint32_t max_blocks;
  uint32_t num_q_heads;
  uint32_t num_kv_heads;
  uint32_t block_size;
  float scale;
  uint32_t pad;
};

int g_total_faults = 0;

bool run_placement(
    KfdDevice& device, KfdMemoryPool& pool, KfdQueue& queue, KfdFence& fence,
    const KfdKernel& kernel, const char* placement_name,
    bool kv_coarse, bool verify, int warmups, int bench_runs) {
  (void)device;

  const uint32_t num_blocks = kBatch * kMaxBlocksPerSeq;
  auto mk = [&](bool coarse, std::size_t sz) {
    return coarse ? pool.allocate_gpu_local(sz) : pool.allocate_shared_host(sz);
  };
  auto out = pool.allocate_shared_host(static_cast<std::size_t>(kBatch) * kQHeads * kHeadDim * 2);
  auto q = pool.allocate_shared_host(static_cast<std::size_t>(kBatch) * kQHeads * kHeadDim * 2);
  auto kc = mk(kv_coarse, static_cast<std::size_t>(num_blocks) * kKvHeads * kBlockSize * kHeadDim * 2);
  auto vc = mk(kv_coarse, static_cast<std::size_t>(num_blocks) * kKvHeads * kBlockSize * kHeadDim * 2);
  auto bt = pool.allocate_shared_host(static_cast<std::size_t>(kBatch) * kMaxBlocksPerSeq * 4);
  auto sl = pool.allocate_shared_host(kBatch * 4);
  auto karg = pool.allocate_kernarg(sizeof(PagedArgs));
  if (!out || !q || !kc || !vc || !bt || !sl || !karg) {
    std::fprintf(stderr, "allocation failed\n");
    return false;
  }

  // Deterministic exact-fp16 fill.
  auto* qh = static_cast<uint16_t*>(q->cpu_ptr());
  auto* kh = static_cast<uint16_t*>(kc->cpu_ptr());
  auto* vh = static_cast<uint16_t*>(vc->cpu_ptr());
  for (std::size_t i = 0; i < static_cast<std::size_t>(kBatch) * kQHeads * kHeadDim; ++i)
    qh[i] = f2h((static_cast<float>(i % 9) - 4.f) * 0.125f);
  const std::size_t kv_elems = static_cast<std::size_t>(num_blocks) * kKvHeads * kBlockSize * kHeadDim;
  for (std::size_t i = 0; i < kv_elems; ++i) {
    kh[i] = f2h((static_cast<float>(i % 7) - 3.f) * 0.0625f);
    vh[i] = f2h((static_cast<float>(i % 11) - 5.f) * 0.0625f);
  }
  auto* bth = static_cast<int32_t*>(bt->cpu_ptr());
  for (uint32_t b = 0; b < kBatch; ++b)
    for (uint32_t t = 0; t < kMaxBlocksPerSeq; ++t)
      bth[b * kMaxBlocksPerSeq + t] = static_cast<int32_t>(b * kMaxBlocksPerSeq + t);
  auto* slh = static_cast<int32_t*>(sl->cpu_ptr());
  for (uint32_t b = 0; b < kBatch; ++b) slh[b] = static_cast<int32_t>(kSeqLen);
  std::memset(out->cpu_ptr(), 0, static_cast<std::size_t>(kBatch) * kQHeads * kHeadDim * 2);
  std::this_thread::sleep_for(std::chrono::milliseconds(120));

  PagedArgs args{};
  args.out = out->gpu_va();
  args.q = q->gpu_va();
  args.k_cache = kc->gpu_va();
  args.v_cache = vc->gpu_va();
  args.block_tables = bt->gpu_va();
  args.seq_lens = sl->gpu_va();
  args.max_blocks = kMaxBlocksPerSeq;
  args.num_q_heads = kQHeads;
  args.num_kv_heads = kKvHeads;
  args.block_size = kBlockSize;
  args.scale = kScale;
  args.pad = 0;
  std::memcpy(karg->cpu_ptr(), &args, sizeof(args));

  // WG (32, gqa_ratio, 1); grid (32, num_q_heads, batch).
  const uint32_t gqa = kQHeads / kKvHeads;
  const uint32_t grid_x = 32, grid_y = kQHeads, grid_z = kBatch;
  const uint16_t bx = 32, by = static_cast<uint16_t>(gqa);

  fence.reset(1);
  (void)queue.submit_kernel(kernel, karg->gpu_va(), grid_x, grid_y, grid_z, bx, by, 1, &fence);
  if (!fence.wait_equal(0, std::chrono::seconds(60))) {
    std::fprintf(stderr, "FAULT: verification dispatch did not complete (%s)\n", placement_name);
    ++g_total_faults;
    return false;
  }

  if (verify) {
    // Full CPU reference: online softmax exactly as the kernel computes it.
    const auto* out_h = static_cast<const uint16_t*>(out->cpu_ptr());
    bool ok = true;
    double max_rel = 0.0;
    std::vector<float> acc(kHeadDim);
    for (uint32_t b = 0; b < kBatch && ok; ++b) {
      const uint32_t seq = static_cast<uint32_t>(slh[b]);
      const uint32_t nb = (seq + kBlockSize - 1) / kBlockSize;
      for (uint32_t qh_i = 0; qh_i < kQHeads && ok; ++qh_i) {
        const uint32_t kvh = qh_i / gqa;
        float m_prev = -1e30f, l_prev = 0.f;
        std::fill(acc.begin(), acc.end(), 0.f);
        float q_reg[kHeadDim];
        for (uint32_t d = 0; d < kHeadDim; ++d)
          q_reg[d] = h2f(qh[(static_cast<std::size_t>(b) * kQHeads + qh_i) * kHeadDim + d]);
        for (uint32_t tb = 0; tb < nb; ++tb) {
          const int32_t phys = bth[b * kMaxBlocksPerSeq + tb];
          const uint32_t tokens =
              std::min(kBlockSize, seq - tb * kBlockSize);
          float s[kBlockSize];
          for (uint32_t t = 0; t < kBlockSize; ++t) {
            s[t] = -1e30f;
            if (t < tokens) {
              float dot = 0.f;
              for (uint32_t d = 0; d < kHeadDim; ++d) {
                const std::size_t idx = (static_cast<std::size_t>(phys) * kKvHeads + kvh) *
                                            kBlockSize * kHeadDim +
                                        static_cast<std::size_t>(t) * kHeadDim + d;
                dot += q_reg[d] * h2f(kh[idx]);
              }
              s[t] = dot * kScale;
            }
          }
          float m_blk = -1e30f;
          for (uint32_t t = 0; t < kBlockSize; ++t) m_blk = std::max(m_blk, s[t]);
          const float m_curr = std::max(m_prev, m_blk);
          const float alpha = (m_prev <= -1e20f) ? 0.f : std::exp(m_prev - m_curr);
          float l_blk = 0.f;
          float p[kBlockSize];
          for (uint32_t t = 0; t < kBlockSize; ++t) {
            p[t] = (s[t] <= -1e20f) ? 0.f : std::exp(s[t] - m_curr);
            l_blk += p[t];
          }
          const float l_curr = l_prev * alpha + l_blk;
          for (uint32_t d = 0; d < kHeadDim; ++d) {
            float v_sum = 0.f;
            for (uint32_t t = 0; t < tokens; ++t) {
              const std::size_t idx = (static_cast<std::size_t>(phys) * kKvHeads + kvh) *
                                          kBlockSize * kHeadDim +
                                      static_cast<std::size_t>(t) * kHeadDim + d;
              v_sum += p[t] * h2f(vh[idx]);
            }
            acc[d] = acc[d] * alpha + v_sum;
          }
          m_prev = m_curr;
          l_prev = l_curr;
        }
        for (uint32_t d = 0; d < kHeadDim; ++d) {
          const float want = acc[d] / l_prev;
          const float got = h2f(out_h[(static_cast<std::size_t>(b) * kQHeads + qh_i) * kHeadDim + d]);
          const double diff = std::abs(static_cast<double>(got) - want);
          const double rel = diff / (std::abs(want) + 1e-3);
          max_rel = std::max(max_rel, rel);
          // Relative gate with an absolute floor: outputs near zero are fp16
          // quantization noise where a relative metric diverges.
          if (rel > 2e-2 && diff > 1e-3) {
            std::fprintf(stderr, "  CPU reference FAIL at (b%u,qh%u,d%u): gpu=%f want=%f rel=%g\n",
                         b, qh_i, d, got, want, rel);
            ok = false;
            break;
          }
        }
      }
    }
    std::printf("  [Verification] Full CPU-reference online softmax: %s (max_rel_err %g) [CPU time excluded from GPU metrics]\n",
                ok ? "PASSED" : "FAILED", max_rel);
    if (!ok) return false;
  }

  for (int w = 0; w < warmups; ++w) {
    fence.reset(1);
    (void)queue.submit_kernel(kernel, karg->gpu_va(), grid_x, grid_y, grid_z, bx, by, 1, &fence);
    if (!fence.wait_equal(0, std::chrono::seconds(60))) {
      std::fprintf(stderr, "FAULT: warmup %d timed out (%s)\n", w, placement_name);
      ++g_total_faults;
      return false;
    }
  }

  std::vector<double> us_samples(static_cast<std::size_t>(bench_runs));
  int faults = 0;
  for (int i = 0; i < bench_runs; ++i) {
    fence.reset(1);
    const auto t0 = std::chrono::steady_clock::now();
    (void)queue.submit_kernel(kernel, karg->gpu_va(), grid_x, grid_y, grid_z, bx, by, 1, &fence);
    const bool done = fence.wait_equal(0, std::chrono::seconds(60));
    const auto t1 = std::chrono::steady_clock::now();
    if (!done) { ++faults; ++g_total_faults; us_samples[static_cast<std::size_t>(i)] = -1; continue; }
    us_samples[static_cast<std::size_t>(i)] = std::chrono::duration<double, std::micro>(t1 - t0).count();
  }
  std::sort(us_samples.begin(), us_samples.end());
  std::vector<double> v;
  for (double x : us_samples) if (x > 0) v.push_back(x);
  const double p50 = v.empty() ? 0 : v[v.size() / 2];
  const double p95 = v.empty() ? 0 : v[std::min<std::size_t>(
                       static_cast<std::size_t>(static_cast<double>(v.size()) * 0.95), v.size() - 1)];
  std::printf("  %-9s decode-call latency p50 = %8.1f us (p95: %8.1f us) | faults %d/%d\n",
              placement_name, p50, p95, faults, bench_runs);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::printf("=================================================================\n");
  std::printf("  PagedAttention GQA placement benchmark (production FP16 kernel) \n");
  std::printf("  batch=%u q=%u kv=%u hd=%u block=%u seq=%u                     \n",
              kBatch, kQHeads, kKvHeads, kHeadDim, kBlockSize, kSeqLen);
  std::printf("  Full CPU-reference verification gates the host run.             \n");
  std::printf("=================================================================\n");
  int bench_runs = (argc > 1) ? std::atoi(argv[1]) : 20;
  if (bench_runs <= 0) bench_runs = 20;

  // Placement filter (argv[2]): supports single placement isolation
  // -1/all = both, 0/host/gtt = host only, 1/carveout/vram = carveout only
  int place_filter = -1;
  if (argc > 2) {
    const std::string p_arg = argv[2];
    if (p_arg == "host" || p_arg == "gtt" || p_arg == "0") place_filter = 0;
    else if (p_arg == "carveout" || p_arg == "vram" || p_arg == "1") place_filter = 1;
    else if (p_arg == "all" || p_arg == "-1") place_filter = -1;
    else place_filter = std::atoi(p_arg.c_str());
  }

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
  if (kernel.load_from_memory(device, g_amdgpu_rdna3_kfd_direct_kernels_hsaco,
                              g_amdgpu_rdna3_kfd_direct_kernels_hsaco_size,
                              "paged_attention_gqa_f16.kd") != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to load paged_attention_gqa_f16 from the native blob\n");
    return 1;
  }

  if (place_filter < 0 || place_filter == 0) {
    if (!run_placement(device, pool, queue, fence, kernel, "host", false, true, 3, bench_runs))
      return 1;
  }
  if (place_filter < 0 || place_filter == 1) {
    if (!run_placement(device, pool, queue, fence, kernel, "carveout", true, false, 3, bench_runs))
      return 1;
  }

  if (g_total_faults > 0)
    std::printf("\nWARNING: %d dispatch fault(s) observed.\n", g_total_faults);
  std::printf("\nBenchmark %s\n", g_total_faults == 0 ? "completed clean" : "completed with faults");
  return g_total_faults > 0 ? 1 : 0;
}
