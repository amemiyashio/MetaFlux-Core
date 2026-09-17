// HIP GEMM throughput probe for the physical AMD device through the Mesa-free
// submission path: HIP kernels compile to RDNA3 code objects, and ROCr submits
// them over the amdgpu kernel driver (DRM render node + /dev/kfd) with no
// Vulkan loader and no Mesa userspace in the executed path. Two kernels:
//
// - naive:  one thread per C element, plain k loop over row-major A and B.
// - tiled:  register-blocked SGEMM ported from benchmark/vulkan/shaders/
//           gemm.comp (128x128 workgroup tile, BK = 16 shared-memory k-tile,
//           8x8 register block per thread, A consumed k-major, B staged
//           transposed with an odd LDS stride) so its numbers compare
//           directly with the Vulkan gemm_2048/gemm_4096 baselines.
//
// Every shape stages deterministic pseudo-random operands (the same xorshift
// family as the Vulkan harness), verifies sampled elements against a
// double-precision host reference (relative tolerance 1e-4 with a unit
// floor), then times ten device dispatches with HIP events (the first two
// are warmup) and reports the p50/p95 window over the remaining eight as
// METAFLUX_SAMPLE/METRIC_SUMMARY rows plus human readable TFLOP/s.
//
// Build (inside the .#rocm shell): hipcc -O3 --offload-arch=gfx1103
//   benchmark/hip/gemm_hip.cpp -o tmp/build/hip/gemm_hip -Itests/performance

#include "benchmark_common.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP_CHECK(expr)                                                                     \
  do {                                                                                      \
    const hipError_t hip_check_error = (expr);                                              \
    if (hip_check_error != hipSuccess) {                                                    \
      (void)std::fprintf(stderr, "HIP error %s at %s:%d: %s\n", hipGetErrorString(hip_check_error), \
                         __FILE__, __LINE__, #expr);                                        \
      return 1;                                                                             \
    }                                                                                       \
  } while (0)

namespace {

constexpr std::uint32_t kShapes[] = {2048U, 4096U, 8192U};
constexpr std::uint32_t kWarmupRuns = 2U;
constexpr std::uint32_t kMeasuredRuns = 8U;
constexpr std::uint32_t kVerifySamples = 66U;
constexpr double kRelativeTolerance = 1.0e-4;

// Tiled kernel geometry, kept in sync with gemm.comp (kGemmTile = 128).
constexpr std::uint32_t kTile = 128U;
constexpr std::uint32_t kBlockK = 16U;
constexpr std::uint32_t kThreadM = 8U;
constexpr std::uint32_t kThreadN = 8U;
constexpr std::uint32_t kLocalX = 16U;
constexpr std::uint32_t kLocalY = 16U;

class RandomSource final {
public:
  explicit RandomSource(std::uint32_t seed) noexcept : state_(seed != 0U ? seed : 1U) {}

  [[nodiscard]] float next() noexcept {
    std::uint32_t state = state_;
    state ^= state << 13U;
    state ^= state >> 17U;
    state ^= state << 5U;
    state_ = state;
    const auto scaled =
        static_cast<std::int32_t>(state >> 8U) - static_cast<std::int32_t>(1U << 23U);
    return static_cast<float>(scaled) / static_cast<float>(1U << 24U);
  }

private:
  std::uint32_t state_;
};

struct Verification final {
  bool ok = true;
  double max_abs_err = 0.0;
  double max_rel_err = 0.0;
  std::uint64_t checked = 0U;
};

void check_element(Verification& verification, double gpu_value, double reference) {
  const double scale = std::max(1.0, std::fabs(reference));
  const double abs_err = std::fabs(gpu_value - reference);
  verification.max_abs_err = std::max(verification.max_abs_err, abs_err);
  verification.max_rel_err = std::max(verification.max_rel_err, abs_err / scale);
  if (abs_err > kRelativeTolerance * scale) {
    verification.ok = false;
  }
  verification.checked += 1U;
}

__global__ void gemm_naive(const float* __restrict__ a, const float* __restrict__ b,
                           float* __restrict__ c, std::uint32_t m, std::uint32_t n,
                           std::uint32_t k) {
  const std::uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= m || col >= n) {
    return;
  }
  float sum = 0.0F;
  for (std::uint32_t step = 0U; step < k; ++step) {
    sum = fmaf(a[row * k + step], b[step * n + col], sum);
  }
  c[row * n + col] = sum;
}

// Register-blocked tiled SGEMM; A row-major, B row-major, C row-major with
// A consumed k-major from global memory (the harness stages A in this
// order, a[k][m]) matching benchmark/vulkan/shaders/gemm.comp.
__global__ void __launch_bounds__(kLocalX * kLocalY) gemm_tiled(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c,
    std::uint32_t m, std::uint32_t n, std::uint32_t k) {
  constexpr std::uint32_t kLdsStride = kBlockK + 1U;
  constexpr std::uint32_t kThreads = kLocalX * kLocalY;
  constexpr std::uint32_t kASteps = (kTile * kBlockK) / (kThreads * 4U);
  constexpr std::uint32_t kBSteps = (kBlockK * kTile) / (kThreads * 4U);

  __shared__ float tile_a[kTile * kLdsStride];
  __shared__ float tile_b[kTile * kLdsStride];

  const std::uint32_t tx = threadIdx.x;
  const std::uint32_t ty = threadIdx.y;
  const std::uint32_t tid = ty * kLocalX + tx;
  const std::uint32_t block_row = blockIdx.y * kTile;
  const std::uint32_t block_col = blockIdx.x * kTile;

  float acc[kThreadM][kThreadN];
  for (std::uint32_t i = 0U; i < kThreadM; ++i) {
    for (std::uint32_t j = 0U; j < kThreadN; ++j) {
      acc[i][j] = 0.0F;
    }
  }

  const std::uint32_t tiles = k / kBlockK;
  for (std::uint32_t t = 0U; t < tiles; ++t) {
    const std::uint32_t k0 = t * kBlockK;
    for (std::uint32_t s = 0U; s < kASteps; ++s) {
      // k-major A: one float4 covers four consecutive rows at one k step.
      const std::uint32_t load_flat = tid + s * kThreads;
      const std::uint32_t load_k = load_flat >> 5U;
      const std::uint32_t load_row = (load_flat & 31U) << 2U;
      const std::uint32_t gai = (k0 + load_k) * m + block_row + load_row;
      const float4 av = *reinterpret_cast<const float4*>(a + gai);
      tile_a[(load_row + 0U) * kLdsStride + load_k] = av.x;
      tile_a[(load_row + 1U) * kLdsStride + load_k] = av.y;
      tile_a[(load_row + 2U) * kLdsStride + load_k] = av.z;
      tile_a[(load_row + 3U) * kLdsStride + load_k] = av.w;
    }
    for (std::uint32_t s = 0U; s < kBSteps; ++s) {
      const std::uint32_t load_flat = tid + s * kThreads;
      const std::uint32_t load_row = load_flat / (kTile >> 2U);
      const std::uint32_t load_quad = (load_flat % (kTile >> 2U)) << 2U;
      const float4 bv = *reinterpret_cast<const float4*>(b + (k0 + load_row) * n +
                                                         block_col + load_quad);
      for (std::uint32_t l = 0U; l < 4U; ++l) {
        tile_b[(load_quad + l) * kLdsStride + load_row] = (&bv.x)[l];
      }
    }
    __syncthreads();
    for (std::uint32_t kk = 0U; kk < kBlockK; ++kk) {
      float bfrag[kThreadN];
      for (std::uint32_t j = 0U; j < kThreadN; ++j) {
        bfrag[j] = tile_b[(tx + j * kLocalX) * kLdsStride + kk];
      }
      for (std::uint32_t i = 0U; i < kThreadM; ++i) {
        const float afrag = tile_a[(ty * kThreadM + i) * kLdsStride + kk];
        for (std::uint32_t j = 0U; j < kThreadN; ++j) {
          acc[i][j] = fmaf(afrag, bfrag[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  for (std::uint32_t i = 0U; i < kThreadM; ++i) {
    const std::uint32_t grow = block_row + (ty * kThreadM + i);
    for (std::uint32_t j = 0U; j < kThreadN; ++j) {
      c[grow * n + block_col + tx + j * kLocalX] = acc[i][j];
    }
  }
}

int measure(const char* kernel_name, dim3 grid, dim3 block, const float* a, const float* b,
            float* c, std::uint32_t m, std::uint32_t n, std::uint32_t k,
            const std::vector<float>& host_a, const std::vector<float>& host_b,
            std::vector<float>& host_c, float* device_c, hipEvent_t start, hipEvent_t stop) {
  const std::string metric = std::string(kernel_name) + "_" + std::to_string(m);

  for (std::uint32_t index = 0U; index < kWarmupRuns; ++index) {
    HIP_CHECK(hipEventRecord(start, nullptr));
    if (std::strcmp(kernel_name, "naive") == 0) {
      hipLaunchKernelGGL(gemm_naive, grid, block, 0, nullptr, a, b, c, m, n, k);
    } else {
      hipLaunchKernelGGL(gemm_tiled, grid, block, 0, nullptr, a, b, c, m, n, k);
    }
    HIP_CHECK(hipEventRecord(stop, nullptr));
    HIP_CHECK(hipEventSynchronize(stop));
    float ignored = 0.0F;
    HIP_CHECK(hipEventElapsedTime(&ignored, start, stop));
    (void)ignored;
  }
  HIP_CHECK(hipMemcpy(host_c.data(), device_c, sizeof(float) * m * n, hipMemcpyDeviceToHost));

  Verification verification;
  for (std::uint32_t sample = 0U; sample < kVerifySamples; ++sample) {
    std::uint32_t row = 0U;
    std::uint32_t col = 0U;
    if (sample == 0U) {
      row = 0U;
      col = 0U;
    } else if (sample == 1U) {
      row = m - 1U;
      col = n - 1U;
    } else {
      const std::uint32_t pick = sample - 2U;
      row = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(pick) * UINT64_C(2654435761)) % m);
      col = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(pick) * UINT64_C(40503)) % n);
    }
    double reference = 0.0;
    for (std::uint32_t step = 0U; step < k; ++step) {
      reference += static_cast<double>(host_a[row * k + step]) *
                   static_cast<double>(host_b[step * n + col]);
    }
    check_element(verification, static_cast<double>(host_c[row * n + col]), reference);
  }
  if (!verification.ok) {
    (void)std::printf("%s %ux%ux%u host reference verification failed "
                      "(max_abs_err=%.3g max_rel_err=%.3g)\n",
                      metric.c_str(), m, n, k, verification.max_abs_err,
                      verification.max_rel_err);
    return 1;
  }

  std::uint64_t windows[kMeasuredRuns];
  for (std::uint32_t index = 0U; index < kMeasuredRuns; ++index) {
    HIP_CHECK(hipEventRecord(start, nullptr));
    if (std::strcmp(kernel_name, "naive") == 0) {
      hipLaunchKernelGGL(gemm_naive, grid, block, 0, nullptr, a, b, c, m, n, k);
    } else {
      hipLaunchKernelGGL(gemm_tiled, grid, block, 0, nullptr, a, b, c, m, n, k);
    }
    HIP_CHECK(hipEventRecord(stop, nullptr));
    HIP_CHECK(hipEventSynchronize(stop));
    float milliseconds = 0.0F;
    HIP_CHECK(hipEventElapsedTime(&milliseconds, start, stop));
    windows[index] = static_cast<std::uint64_t>(static_cast<double>(milliseconds) * 1.0e6);
    mf_benchmark_emit_sample(metric.c_str(), index, windows[index], "ns");
  }
  mf_benchmark_emit_summary_u64(metric.c_str(), windows, kMeasuredRuns);

  std::uint64_t sorted[kMeasuredRuns];
  std::copy(windows, windows + kMeasuredRuns, sorted);
  std::sort(sorted, sorted + kMeasuredRuns);
  const double p50_ns = static_cast<double>(sorted[kMeasuredRuns / 2U]);
  const double p95_ns = static_cast<double>(sorted[(kMeasuredRuns * 95U) / 100U]);
  const double flops =
      2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
  (void)std::printf("[%s] window p50=%.1f us p95=%.1f us | %.3f TFLOP/s (p50) | "
                    "verified %llu elements, max_abs_err=%.3g max_rel_err=%.3g\n",
                    metric.c_str(), p50_ns / 1.0e3, p95_ns / 1.0e3, flops / p50_ns / 1.0e3,
                    static_cast<unsigned long long>(verification.checked),
                    verification.max_abs_err, verification.max_rel_err);
  return 0;
}

}  // namespace

int main() {
  hipDeviceProp_t properties{};
  std::int32_t device_count = 0;
  HIP_CHECK(hipGetDeviceCount(&device_count));
  if (device_count <= 0) {
    (void)std::fprintf(stderr, "no HIP device visible through ROCr\n");
    return 1;
  }
  HIP_CHECK(hipSetDevice(0));
  HIP_CHECK(hipGetDeviceProperties(&properties, 0));
  (void)std::printf("HIP GEMM probe on %s (gcnArchName %s, CUs %d, %d MiB device memory)\n",
                    properties.name, properties.gcnArchName, properties.multiProcessorCount,
                    static_cast<int>(properties.totalGlobalMem >> 20U));
  mf_benchmark_emit_metadata_text("device_name", properties.name);
  mf_benchmark_emit_metadata_text("gcn_arch", properties.gcnArchName);

  HIP_CHECK(hipFree(nullptr));  // force full ROCr context initialization

  int status = 0;
  for (const std::uint32_t dim : kShapes) {
    const std::size_t elements = static_cast<std::size_t>(dim) * dim;
    std::vector<float> host_a(elements);
    std::vector<float> host_b(elements);
    std::vector<float> host_c(elements);
    {
      RandomSource a_source(UINT32_C(0x5EED00A1));
      RandomSource b_source(UINT32_C(0x5EED00B2));
      for (std::size_t index = 0; index < elements; ++index) {
        host_a[index] = a_source.next();
        host_b[index] = b_source.next();
      }
    }
    // The tiled kernel consumes A k-major (a[k][m]); repack the row-major
    // operand so both kernels read the same values from their layouts.
    std::vector<float> host_a_kmajor(elements);
    for (std::uint32_t row = 0U; row < dim; ++row) {
      for (std::uint32_t step = 0U; step < dim; ++step) {
        host_a_kmajor[static_cast<std::size_t>(step) * dim + row] =
            host_a[static_cast<std::size_t>(row) * dim + step];
      }
    }

    float* device_a = nullptr;
    float* device_a_kmajor = nullptr;
    float* device_b = nullptr;
    float* device_c = nullptr;
    HIP_CHECK(hipMalloc(&device_a, elements * sizeof(float)));
    HIP_CHECK(hipMalloc(&device_a_kmajor, elements * sizeof(float)));
    HIP_CHECK(hipMalloc(&device_b, elements * sizeof(float)));
    HIP_CHECK(hipMalloc(&device_c, elements * sizeof(float)));
    HIP_CHECK(hipMemcpy(device_a, host_a.data(), elements * sizeof(float), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(device_a_kmajor, host_a_kmajor.data(), elements * sizeof(float),
                        hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(device_b, host_b.data(), elements * sizeof(float), hipMemcpyHostToDevice));

    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));

    const dim3 naive_block(16U, 16U, 1U);
    const dim3 naive_grid(dim / 16U, dim / 16U, 1U);
    status |= measure("naive", naive_grid, naive_block, device_a, device_b, device_c, dim, dim,
                      dim, host_a, host_b, host_c, device_c, start, stop);

    const dim3 tiled_block(kLocalX, kLocalY, 1U);
    const dim3 tiled_grid(dim / kTile, dim / kTile, 1U);
    status |= measure("tiled", tiled_grid, tiled_block, device_a_kmajor, device_b, device_c, dim,
                      dim, dim, host_a, host_b, host_c, device_c, start, stop);

    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    HIP_CHECK(hipFree(device_a));
    HIP_CHECK(hipFree(device_a_kmajor));
    HIP_CHECK(hipFree(device_b));
    HIP_CHECK(hipFree(device_c));
  }
  return status;
}
