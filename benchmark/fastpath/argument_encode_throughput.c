#define _POSIX_C_SOURCE 200809L

#include "../common/bench.h"
#include "metaflux/runtime/client/fastpath.h"
#include "metaflux/contracts/shared/device.h"

#include <stdalign.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MF_BENCH_ARG_ENTRIES 8

static void build_sample_argument_block(uint8_t* buffer, uint64_t total_size) {
  mf_argument_block_header_v1* header = (mf_argument_block_header_v1*)buffer;
  (void)memset(buffer, 0, (size_t)total_size);
  header->magic = MF_SHARED_ARGUMENT_BLOCK_MAGIC;
  header->abi_version = MF_SHARED_DEVICE_ABI_VERSION_1;
  header->header_size = sizeof(*header);
  header->entry_size = sizeof(mf_argument_entry_v1);
  header->entry_count = MF_BENCH_ARG_ENTRIES;
  header->flags = 0;
  header->total_size = total_size;

  mf_argument_entry_v1* entries = (mf_argument_entry_v1*)(buffer + sizeof(*header));

  /* 5 buffer arguments */
  for (uint32_t i = 0; i < 5; ++i) {
    entries[i].kind = MF_ARGUMENT_KIND_BUFFER;
    entries[i].flags = MF_ARGUMENT_BUFFER_READ;
    entries[i].object_id = 100 + i;
    entries[i].object_generation = 1;
    entries[i].value = 0;
  }

  /* 3 scalar arguments: U32, F32, F64 */
  entries[5].kind = MF_ARGUMENT_KIND_U32;
  entries[5].value = 1024;

  entries[6].kind = MF_ARGUMENT_KIND_F32;
  entries[6].value = 0x3f800000U; /* 1.0f */

  entries[7].kind = MF_ARGUMENT_KIND_F64;
  entries[7].value = UINT64_C(0x3ff0000000000000); /* 1.0 */
}

int main(int argc, char** argv) {
  uint32_t warmup_count = 100;
  uint32_t sample_count = 1000;
  uint64_t* samples = (uint64_t*)0;
  uint64_t block_size = 0;
  alignas(mf_argument_block_header_v1) uint8_t raw_buffer[sizeof(mf_argument_block_header_v1) +
                                                          MF_BENCH_ARG_ENTRIES * sizeof(mf_argument_entry_v1)];
  int result = 1;

  if (argc >= 2 && mf_benchmark_parse_u32(argv[1], &warmup_count) != 0) {
    (void)fprintf(stderr, "usage: %s [WARMUP_COUNT] [SAMPLE_COUNT]\n", argv[0]);
    return 2;
  }
  if (argc >= 3 && mf_benchmark_parse_u32(argv[2], &sample_count) != 0) {
    (void)fprintf(stderr, "usage: %s [WARMUP_COUNT] [SAMPLE_COUNT]\n", argv[0]);
    return 2;
  }

  if (mf_client_argument_block_size_v1(MF_BENCH_ARG_ENTRIES, &block_size) != MF_SHARED_SUCCESS ||
      block_size != sizeof(raw_buffer)) {
    (void)fprintf(stderr, "Failed to compute argument block size\n");
    return 1;
  }

  samples = (uint64_t*)calloc((size_t)sample_count, sizeof(*samples));
  if (samples == (uint64_t*)0) {
    return 1;
  }

  /* Warmup */
  for (uint32_t i = 0; i < warmup_count; ++i) {
    build_sample_argument_block(raw_buffer, block_size);
    if (mf_client_argument_block_validate_v1(raw_buffer, block_size) != MF_SHARED_SUCCESS) {
      goto cleanup;
    }
  }

  /* Timed samples */
  for (uint32_t i = 0; i < sample_count; ++i) {
    uint64_t t0 = 0;
    uint64_t t1 = 0;
    if (mf_benchmark_now_ns(&t0) != 0) {
      goto cleanup;
    }
    build_sample_argument_block(raw_buffer, block_size);
    if (mf_client_argument_block_validate_v1(raw_buffer, block_size) != MF_SHARED_SUCCESS) {
      goto cleanup;
    }
    if (mf_benchmark_now_ns(&t1) != 0 || t1 < t0) {
      goto cleanup;
    }
    samples[i] = t1 - t0;
  }

  mf_benchmark_emit_metadata_text("benchmark", "fastpath_argument_encode_throughput");
  mf_benchmark_emit_metadata_u64("warmup_count", warmup_count);
  mf_benchmark_emit_metadata_u64("sample_count", sample_count);
  mf_benchmark_emit_metadata_u64("entry_count", MF_BENCH_ARG_ENTRIES);
  mf_benchmark_emit_metadata_u64("block_size_bytes", block_size);

  for (uint32_t i = 0; i < sample_count; ++i) {
    mf_benchmark_emit_sample("argument_encode_validate_ns", i, samples[i], "ns");
  }

  mf_bench_emit_percentiles("argument_encode_validate_ns", samples, sample_count);
  result = 0;

cleanup:
  free(samples);
  return result;
}
