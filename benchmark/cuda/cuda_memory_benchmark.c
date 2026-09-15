#define _POSIX_C_SOURCE 200809L

#include "bench.h"

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MF_DEFAULT_BUFFER_SIZE_BYTES (16UL * 1024UL * 1024UL) /* 16 MiB */
#define MF_DEFAULT_WARMUP_COUNT 3U
#define MF_DEFAULT_SAMPLE_COUNT 10U

#define MF_CUDA_CHECK(call)                                                              \
  do {                                                                                   \
    CUresult res = (call);                                                               \
    if (res != CUDA_SUCCESS) {                                                           \
      const char* err_name = "unknown";                                                  \
      const char* err_desc = "unknown";                                                  \
      (void)cuGetErrorName(res, &err_name);                                              \
      (void)cuGetErrorString(res, &err_desc);                                            \
      (void)fprintf(stderr, "CUDA error at %s:%d: %s (%s)\n", __FILE__, __LINE__,        \
                    err_name, err_desc);                                                 \
      return 1;                                                                          \
    }                                                                                    \
  } while (0)

int main(int argc, char** argv) {
  uint32_t warmup_count = MF_DEFAULT_WARMUP_COUNT;
  uint32_t sample_count = MF_DEFAULT_SAMPLE_COUNT;
  size_t buffer_size = MF_DEFAULT_BUFFER_SIZE_BYTES;

  if (argc > 1) {
    warmup_count = (uint32_t)strtoul(argv[1], NULL, 10);
  }
  if (argc > 2) {
    sample_count = (uint32_t)strtoul(argv[2], NULL, 10);
  }
  if (argc > 3) {
    buffer_size = (size_t)strtoul(argv[3], NULL, 10);
  }

  printf("METAFLUX_METADATA\tbenchmark\tcuda_driver_memory_bandwidth\n");
  printf("METAFLUX_METADATA\tbuffer_size_bytes\t%zu\n", buffer_size);
  printf("METAFLUX_METADATA\twarmup_count\t%" PRIu32 "\n", warmup_count);
  printf("METAFLUX_METADATA\tsample_count\t%" PRIu32 "\n", sample_count);

  MF_CUDA_CHECK(cuInit(0));

  CUdevice device;
  MF_CUDA_CHECK(cuDeviceGet(&device, 0));

  char dev_name[256];
  (void)cuDeviceGetName(dev_name, sizeof(dev_name), device);
  printf("METAFLUX_METADATA\tdevice_name\t%s\n", dev_name);

  CUcontext context;
#if CUDA_VERSION >= 13000
  MF_CUDA_CHECK(cuCtxCreate(&context, (CUctxCreateParams*)0, 0, device));
#else
  MF_CUDA_CHECK(cuCtxCreate(&context, 0, device));
#endif

  CUdeviceptr d_src = 0;
  CUdeviceptr d_dst = 0;
  MF_CUDA_CHECK(cuMemAlloc(&d_src, buffer_size));
  MF_CUDA_CHECK(cuMemAlloc(&d_dst, buffer_size));

  uint8_t* h_buf = (uint8_t*)malloc(buffer_size);
  if (!h_buf) {
    fprintf(stderr, "Host allocation failed\n");
    return 1;
  }
  memset(h_buf, 0xA5, buffer_size);

  uint64_t* h2d_samples = (uint64_t*)malloc(sample_count * sizeof(uint64_t));
  uint64_t* d2h_samples = (uint64_t*)malloc(sample_count * sizeof(uint64_t));
  uint64_t* d2d_samples = (uint64_t*)malloc(sample_count * sizeof(uint64_t));

  /* 1. Host to Device (H2D) */
  for (uint32_t i = 0; i < warmup_count; ++i) {
    MF_CUDA_CHECK(cuMemcpyHtoD(d_src, h_buf, buffer_size));
  }
  for (uint32_t i = 0; i < sample_count; ++i) {
    uint64_t t0 = 0, t1 = 0;
    (void)mf_benchmark_now_ns(&t0);
    MF_CUDA_CHECK(cuMemcpyHtoD(d_src, h_buf, buffer_size));
    (void)mf_benchmark_now_ns(&t1);
    uint64_t elapsed = t1 - t0;
    h2d_samples[i] = elapsed;
    mf_benchmark_emit_sample("cuda_h2d_latency", i, elapsed, "ns");
    mf_bench_emit_throughput("cuda_h2d_throughput", i, (uint64_t)buffer_size, elapsed);
  }
  mf_bench_emit_percentiles("cuda_h2d_latency_ns", h2d_samples, sample_count);

  /* 2. Device to Host (D2H) */
  for (uint32_t i = 0; i < warmup_count; ++i) {
    MF_CUDA_CHECK(cuMemcpyDtoH(h_buf, d_src, buffer_size));
  }
  for (uint32_t i = 0; i < sample_count; ++i) {
    uint64_t t0 = 0, t1 = 0;
    (void)mf_benchmark_now_ns(&t0);
    MF_CUDA_CHECK(cuMemcpyDtoH(h_buf, d_src, buffer_size));
    (void)mf_benchmark_now_ns(&t1);
    uint64_t elapsed = t1 - t0;
    d2h_samples[i] = elapsed;
    mf_benchmark_emit_sample("cuda_d2h_latency", i, elapsed, "ns");
    mf_bench_emit_throughput("cuda_d2h_throughput", i, (uint64_t)buffer_size, elapsed);
  }
  mf_bench_emit_percentiles("cuda_d2h_latency_ns", d2h_samples, sample_count);

  /* 3. Device to Device (D2D) */
  for (uint32_t i = 0; i < warmup_count; ++i) {
    MF_CUDA_CHECK(cuMemcpyDtoD(d_dst, d_src, buffer_size));
  }
  for (uint32_t i = 0; i < sample_count; ++i) {
    uint64_t t0 = 0, t1 = 0;
    (void)mf_benchmark_now_ns(&t0);
    MF_CUDA_CHECK(cuMemcpyDtoD(d_dst, d_src, buffer_size));
    (void)mf_benchmark_now_ns(&t1);
    uint64_t elapsed = t1 - t0;
    d2d_samples[i] = elapsed;
    mf_benchmark_emit_sample("cuda_d2d_latency", i, elapsed, "ns");
    mf_bench_emit_throughput("cuda_d2d_throughput", i, (uint64_t)buffer_size, elapsed);
  }
  mf_bench_emit_percentiles("cuda_d2d_latency_ns", d2d_samples, sample_count);

  free(h2d_samples);
  free(d2h_samples);
  free(d2d_samples);
  free(h_buf);
  (void)cuMemFree(d_src);
  (void)cuMemFree(d_dst);
  (void)cuCtxDestroy(context);

  return 0;
}
