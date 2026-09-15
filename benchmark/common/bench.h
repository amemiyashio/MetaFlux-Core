#ifndef METAFLUX_BENCHMARK_COMMON_BENCH_H
#define METAFLUX_BENCHMARK_COMMON_BENCH_H

#include "../../tests/performance/benchmark_common.h"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline int mf_bench_compare_u64(const void* a, const void* b) {
  const uint64_t ua = *(const uint64_t*)a;
  const uint64_t ub = *(const uint64_t*)b;
  if (ua < ub) {
    return -1;
  }
  if (ua > ub) {
    return 1;
  }
  return 0;
}

static inline void mf_bench_emit_percentiles(const char* metric, uint64_t* samples,
                                             uint32_t count) {
  if (metric == (const char*)0 || samples == (uint64_t*)0 || count == 0) {
    return;
  }
  qsort(samples, (size_t)count, sizeof(uint64_t), mf_bench_compare_u64);

  const uint64_t min_val = samples[0];
  const uint64_t p50_val = samples[(size_t)(count * 50ULL / 100ULL)];
  const uint64_t p95_val = samples[(size_t)(count * 95ULL / 100ULL)];
  const uint64_t p99_val = samples[(size_t)(count * 99ULL / 100ULL)];
  const uint64_t max_val = samples[count - 1];

  uint64_t sum = 0;
  for (uint32_t i = 0; i < count; ++i) {
    sum += samples[i];
  }
  const uint64_t mean_val = sum / (uint64_t)count;

  (void)printf("METAFLUX_METRIC_SUMMARY\t%s\tcount=%" PRIu32 "\tmin=%" PRIu64
               "\tp50=%" PRIu64 "\tp95=%" PRIu64 "\tp99=%" PRIu64 "\tmax=%" PRIu64
               "\tmean=%" PRIu64 "\n",
               metric, count, min_val, p50_val, p95_val, p99_val, max_val, mean_val);
}

static inline void mf_bench_emit_throughput(const char* metric, uint32_t sample_index,
                                            uint64_t bytes, uint64_t elapsed_ns) {
  if (elapsed_ns == 0) {
    return;
  }
  /* bytes / (elapsed_ns / 1e9) = (bytes * 1e9) / elapsed_ns (bytes per second) */
  const uint64_t bytes_per_sec = (bytes * UINT64_C(1000000000)) / elapsed_ns;
  (void)printf("METAFLUX_SAMPLE\t%s_bytes_per_sec\t%" PRIu32 "\t%" PRIu64 "\tB/s\n",
               metric, sample_index, bytes_per_sec);
}

static inline void mf_bench_emit_json_sample(const char* metric, uint32_t sample_index,
                                             uint64_t value, const char* unit) {
  (void)printf("{\"type\":\"sample\",\"metric\":\"%s\",\"index\":%" PRIu32
               ",\"value\":%" PRIu64 ",\"unit\":\"%s\"}\n",
               metric, sample_index, value, unit);
}

#ifdef __cplusplus
}
#endif

#endif
