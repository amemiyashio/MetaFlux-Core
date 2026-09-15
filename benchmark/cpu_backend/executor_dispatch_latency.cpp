#include "../common/bench.h"
#include "metaflux/backend/cpu/executor.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
  uint32_t cta_count = 1;
  uint32_t warmup_count = 16;
  uint32_t sample_count = 256;

  if (argc >= 2 && mf_benchmark_parse_u32(argv[1], &cta_count) != 0) {
    std::fprintf(stderr, "usage: %s [CTA_COUNT] [WARMUP] [SAMPLES]\n", argv[0]);
    return 2;
  }
  if (argc >= 3 && mf_benchmark_parse_u32(argv[2], &warmup_count) != 0) {
    std::fprintf(stderr, "usage: %s [CTA_COUNT] [WARMUP] [SAMPLES]\n", argv[0]);
    return 2;
  }
  if (argc >= 4 && mf_benchmark_parse_u32(argv[3], &sample_count) != 0) {
    std::fprintf(stderr, "usage: %s [CTA_COUNT] [WARMUP] [SAMPLES]\n", argv[0]);
    return 2;
  }

  metaflux::backend::cpu::CpuExecutor executor;
  const auto noop = [](std::uint64_t, std::uint32_t) {
    return metaflux::backend::cpu::ExecutionResult{};
  };

  for (uint32_t w = 0; w < warmup_count; ++w) {
    const auto res = executor.run_ctas(cta_count, noop);
    if (!res.ok()) {
      std::fprintf(stderr, "Executor dispatch warmup failed\n");
      return 1;
    }
  }

  std::vector<uint64_t> samples(sample_count);
  for (uint32_t s = 0; s < sample_count; ++s) {
    uint64_t t0 = 0;
    uint64_t t1 = 0;
    mf_benchmark_now_ns(&t0);
    const auto res = executor.run_ctas(cta_count, noop);
    mf_benchmark_now_ns(&t1);
    if (!res.ok()) {
      return 1;
    }
    samples[s] = (t1 > t0) ? (t1 - t0) : 0;
  }

  mf_benchmark_emit_metadata_text("benchmark", "cpu_executor_dispatch_latency");
  mf_benchmark_emit_metadata_u64("cta_count", cta_count);
  mf_benchmark_emit_metadata_u64("warmup_count", warmup_count);
  mf_benchmark_emit_metadata_u64("sample_count", sample_count);

  for (uint32_t s = 0; s < sample_count; ++s) {
    mf_benchmark_emit_sample("executor_dispatch_ns", s, samples[s], "ns");
    if (cta_count > 1) {
      mf_benchmark_emit_sample("executor_per_cta_ns", s, samples[s] / cta_count, "ns");
    }
  }

  mf_bench_emit_percentiles("executor_dispatch_ns", samples.data(), sample_count);
  return 0;
}
