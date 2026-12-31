#define _POSIX_C_SOURCE 200809L

#include "../common/bench.h"
#include "../../tests/performance/milestone_0_1_0_0_ring_audit.h"
#include "metaflux/runtime/client/fastpath.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MF_BENCH_RING_CAPACITY UINT32_C(64)

static int mf_bench_ring_batch(mf_client_ring_v1* ring, uint32_t batch_size,
                               uint64_t base_request_id, uint64_t* out_elapsed_ns) {
  uint64_t start_ns = 0;
  uint64_t end_ns = 0;
  mf_ring_descriptor_v1 submitted;
  mf_ring_descriptor_v1 consumed;
  mf_shared_status_v1 status = MF_SHARED_SUCCESS;

  if (mf_benchmark_now_ns(&start_ns) != 0) {
    return -1;
  }

  for (uint32_t i = 0; i < batch_size; ++i) {
    (void)memset(&submitted, 0, sizeof(submitted));
    submitted.opcode = MF_RING_OPCODE_NOOP;
    submitted.request_id = base_request_id + (uint64_t)i;
    status = mf_client_ring_try_submit_v1(ring, &submitted);
    if (status != MF_SHARED_SUCCESS) {
      return -1;
    }
  }

  for (uint32_t i = 0; i < batch_size; ++i) {
    (void)memset(&consumed, 0, sizeof(consumed));
    status = mf_client_ring_try_consume_v1(ring, &consumed);
    if (status != MF_SHARED_SUCCESS || consumed.request_id != base_request_id + (uint64_t)i) {
      return -1;
    }
  }

  if (mf_benchmark_now_ns(&end_ns) != 0 || end_ns < start_ns) {
    return -1;
  }

  if (out_elapsed_ns != (uint64_t*)0) {
    *out_elapsed_ns = end_ns - start_ns;
  }
  return 0;
}

int main(int argc, char** argv) {
  const mf_registry_view_id_v1 view_id = {UINT64_C(41), UINT64_C(43)};
  mf_client_ring_v1 ring;
  uint64_t* samples = (uint64_t*)0;
  uint32_t warmup_count = 16;
  uint32_t sample_count = 64;
  uint32_t batch_size = 1;
  int result = 1;

  (void)memset(&ring, 0, sizeof(ring));
  ring.owned_fd = -1;

  if (argc >= 2 && mf_benchmark_parse_u32(argv[1], &warmup_count) != 0) {
    (void)fprintf(stderr, "usage: %s [WARMUP_COUNT] [SAMPLE_COUNT] [BATCH_SIZE]\n", argv[0]);
    return 2;
  }
  if (argc >= 3 && mf_benchmark_parse_u32(argv[2], &sample_count) != 0) {
    (void)fprintf(stderr, "usage: %s [WARMUP_COUNT] [SAMPLE_COUNT] [BATCH_SIZE]\n", argv[0]);
    return 2;
  }
  if (argc >= 4 && mf_benchmark_parse_u32(argv[3], &batch_size) != 0) {
    (void)fprintf(stderr, "usage: %s [WARMUP_COUNT] [SAMPLE_COUNT] [BATCH_SIZE]\n", argv[0]);
    return 2;
  }

  if (batch_size == 0 || batch_size > MF_BENCH_RING_CAPACITY) {
    (void)fprintf(stderr, "batch_size must be between 1 and %u\n", MF_BENCH_RING_CAPACITY);
    return 2;
  }

  samples = (uint64_t*)calloc((size_t)sample_count, sizeof(*samples));
  if (samples == (uint64_t*)0 ||
      mf_client_ring_create_v1(MF_BENCH_RING_CAPACITY, view_id, UINT64_C(47), UINT64_C(1),
                               &ring) != MF_SHARED_SUCCESS) {
    goto cleanup;
  }

  uint64_t req_id = 1;
  for (uint32_t i = 0; i < warmup_count; ++i) {
    if (mf_bench_ring_batch(&ring, batch_size, req_id, (uint64_t*)0) != 0) {
      goto cleanup;
    }
    req_id += batch_size;
  }

  for (uint32_t i = 0; i < sample_count; ++i) {
    if (mf_bench_ring_batch(&ring, batch_size, req_id, &samples[i]) != 0) {
      goto cleanup;
    }
    req_id += batch_size;
  }

  mf_benchmark_emit_metadata_text("benchmark", "fastpath_ring_submit_latency");
  mf_benchmark_emit_metadata_u64("warmup_count", warmup_count);
  mf_benchmark_emit_metadata_u64("sample_count", sample_count);
  mf_benchmark_emit_metadata_u64("batch_size", batch_size);
  mf_benchmark_emit_metadata_u64("ring_capacity", MF_BENCH_RING_CAPACITY);

  for (uint32_t i = 0; i < sample_count; ++i) {
    mf_benchmark_emit_sample("ring_roundtrip_latency_ns", i, samples[i], "ns");
    if (batch_size > 1) {
      mf_benchmark_emit_sample("ring_per_op_latency_ns", i, samples[i] / batch_size, "ns");
    }
  }

  mf_bench_emit_percentiles("ring_roundtrip_latency_ns", samples, sample_count);
  result = 0;

cleanup:
  mf_client_ring_close_v1(&ring);
  free(samples);
  return result;
}
