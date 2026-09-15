#define _POSIX_C_SOURCE 200809L

#include "bench.h"

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MF_DEFAULT_WARMUP_COUNT 5U
#define MF_DEFAULT_SAMPLE_COUNT 20U
#define MF_DEFAULT_ELEMENT_COUNT 256U

static const char mf_benchmark_add_ptx[] =
    ".version 9.0\n"
    ".target sm_70\n"
    ".address_size 64\n"
    ".visible .entry add_u32(\n"
    "  .param .u64 destination,\n"
    "  .param .u64 left,\n"
    "  .param .u64 right,\n"
    "  .param .u32 count\n"
    ")\n"
    "{\n"
    "  .reg .pred %p;\n"
    "  .reg .b32 %r<10>;\n"
    "  .reg .b64 %rd<10>;\n"
    "  ld.param.u64 %rd0, [destination];\n"
    "  ld.param.u64 %rd1, [left];\n"
    "  ld.param.u64 %rd2, [right];\n"
    "  ld.param.u32 %r0, [count];\n"
    "  mov.u32 %r1, %tid.x;\n"
    "  mov.u32 %r2, %ctaid.x;\n"
    "  mov.u32 %r3, %ntid.x;\n"
    "  mad.lo.u32 %r4, %r2, %r3, %r1;\n"
    "  setp.ge.u32 %p, %r4, %r0;\n"
    "  @%p bra done;\n"
    "  mul.wide.u32 %rd3, %r4, 4;\n"
    "  add.u64 %rd4, %rd0, %rd3;\n"
    "  add.u64 %rd5, %rd1, %rd3;\n"
    "  add.u64 %rd6, %rd2, %rd3;\n"
    "  ld.global.u32 %r5, [%rd5];\n"
    "  ld.global.u32 %r6, [%rd6];\n"
    "  add.u32 %r7, %r5, %r6;\n"
    "  st.global.u32 [%rd4], %r7;\n"
    "done:\n"
    "  ret;\n"
    "}\n";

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

  if (argc > 1) {
    warmup_count = (uint32_t)strtoul(argv[1], NULL, 10);
  }
  if (argc > 2) {
    sample_count = (uint32_t)strtoul(argv[2], NULL, 10);
  }

  printf("METAFLUX_METADATA\tbenchmark\tcuda_driver_kernel_launch_latency\n");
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

  CUmodule module;
  MF_CUDA_CHECK(cuModuleLoadData(&module, mf_benchmark_add_ptx));

  CUfunction function;
  MF_CUDA_CHECK(cuModuleGetFunction(&function, module, "add_u32"));

  CUstream stream;
  MF_CUDA_CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));

  CUdeviceptr d_dst = 0;
  CUdeviceptr d_src1 = 0;
  CUdeviceptr d_src2 = 0;
  size_t mem_size = MF_DEFAULT_ELEMENT_COUNT * sizeof(uint32_t);
  MF_CUDA_CHECK(cuMemAlloc(&d_dst, mem_size));
  MF_CUDA_CHECK(cuMemAlloc(&d_src1, mem_size));
  MF_CUDA_CHECK(cuMemAlloc(&d_src2, mem_size));

  uint32_t count = MF_DEFAULT_ELEMENT_COUNT;
  void* kernel_args[] = {&d_dst, &d_src1, &d_src2, &count};

  uint64_t* submit_samples = (uint64_t*)malloc(sample_count * sizeof(uint64_t));
  uint64_t* complete_samples = (uint64_t*)malloc(sample_count * sizeof(uint64_t));

  /* Warmup */
  for (uint32_t i = 0; i < warmup_count; ++i) {
    MF_CUDA_CHECK(cuLaunchKernel(function, 1, 1, 1, count, 1, 1, 0, stream, kernel_args, NULL));
    MF_CUDA_CHECK(cuStreamSynchronize(stream));
  }

  /* Timed samples */
  for (uint32_t i = 0; i < sample_count; ++i) {
    uint64_t t0 = 0, t1 = 0, t2 = 0;
    (void)mf_benchmark_now_ns(&t0);
    MF_CUDA_CHECK(cuLaunchKernel(function, 1, 1, 1, count, 1, 1, 0, stream, kernel_args, NULL));
    (void)mf_benchmark_now_ns(&t1);
    MF_CUDA_CHECK(cuStreamSynchronize(stream));
    (void)mf_benchmark_now_ns(&t2);

    uint64_t submit_ns = t1 - t0;
    uint64_t complete_ns = t2 - t0;

    submit_samples[i] = submit_ns;
    complete_samples[i] = complete_ns;

    mf_benchmark_emit_sample("cuda_kernel_launch_submit_ns", i, submit_ns, "ns");
    mf_benchmark_emit_sample("cuda_kernel_launch_complete_ns", i, complete_ns, "ns");
  }

  mf_bench_emit_percentiles("cuda_kernel_launch_submit_ns", submit_samples, sample_count);
  mf_bench_emit_percentiles("cuda_kernel_launch_complete_ns", complete_samples, sample_count);

  free(submit_samples);
  free(complete_samples);
  (void)cuMemFree(d_dst);
  (void)cuMemFree(d_src1);
  (void)cuMemFree(d_src2);
  (void)cuStreamDestroy(stream);
  (void)cuModuleUnload(module);
  (void)cuCtxDestroy(context);

  return 0;
}
