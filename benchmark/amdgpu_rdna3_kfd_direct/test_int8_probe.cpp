#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/queue.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/types.hpp"

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace metaflux::backend::amdgpu_rdna3_kfd_direct;

struct ProbeArgs {
  uint64_t out_c;
  uint64_t in_a;
  uint64_t in_b;
};

int main() {
  KfdDevice device;
  AmdgpuStatus status = device.initialize();
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Device init failed: %s\n", status_string(status));
    return 1;
  }

  KfdMemoryPool pool;
  status = pool.initialize(device);
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Pool init failed: %s\n", status_string(status));
    return 1;
  }

  KfdQueue queue;
  status = queue.initialize(device, pool, 1024);
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Queue init failed: %s\n", status_string(status));
    return 1;
  }

  KfdFence fence(pool);

  KfdKernel kernel;
  status = kernel.load_from_file(device, "/tmp/test_int8_mapping.hsaco", "test_int8_kernel.kd");
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Kernel load failed: %s\n", status_string(status));
    return 1;
  }

  // 32 lanes * 16 bytes = 512 bytes for A and B
  // 32 lanes * 32 bytes = 1024 bytes for C
  auto buf_a = pool.allocate_shared_host(512);
  auto buf_b = pool.allocate_shared_host(512);
  auto buf_c = pool.allocate_shared_host(1024);
  auto kargs = pool.allocate_kernarg(sizeof(ProbeArgs));

  int8_t* a_ptr = static_cast<int8_t*>(buf_a->cpu_ptr());
  int8_t* b_ptr = static_cast<int8_t*>(buf_b->cpu_ptr());
  int32_t* c_ptr = static_cast<int32_t*>(buf_c->cpu_ptr());

  // Test 1: Simple test where lane i in A gets row i of A, and lane j in B gets col j of B.
  // Each lane has 16 int8 elements.
  // Let A[m, k] = 1, B[k, n] = 1 for all m, k, n.
  // Then C[m, n] = sum_{k=0..15} (1 * 1) = 16.
  std::memset(a_ptr, 1, 512);
  std::memset(b_ptr, 1, 512);
  std::memset(c_ptr, 0, 1024);

  ProbeArgs args;
  args.out_c = buf_c->gpu_va();
  args.in_a = buf_a->gpu_va();
  args.in_b = buf_b->gpu_va();
  std::memcpy(kargs->cpu_ptr(), &args, sizeof(ProbeArgs));

  fence.reset(1);
  (void)queue.submit_kernel(kernel, kargs->gpu_va(), 32U, 1U, 1U, 32U, 1U, 1U, &fence);
  if (!fence.wait_equal(0, std::chrono::seconds(5))) {
    std::fprintf(stderr, "Fence wait timed out\n");
    return 1;
  }

  std::printf("--- Test 1 (All 1s): Expected all 16 ---\n");
  bool all_16 = true;
  for (int lane = 0; lane < 32; ++lane) {
    std::printf("Lane %2d: ", lane);
    for (int e = 0; e < 8; ++e) {
      int32_t val = c_ptr[lane * 8 + e];
      std::printf("%3d ", val);
      if (val != 16) all_16 = false;
    }
    std::printf("\n");
  }
  std::printf("Test 1 Result: %s\n\n", all_16 ? "ALL 16 (PASS)" : "MISMATCH");

  // Test 2: Identify Row and Column mapping.
  // Set A[m, k] = 0 everywhere except: lane 0, byte 0 = 1.
  // Set B[k, n] = 0 everywhere except: lane 0, byte 0 = 1.
  // Duplicate for lanes 16..31:
  std::memset(a_ptr, 0, 512);
  std::memset(b_ptr, 0, 512);
  std::memset(c_ptr, 0, 1024);

  // Put a 1 at lane 0 byte 0 and lane 16 byte 0 in A
  a_ptr[0 * 16 + 0] = 1;
  a_ptr[16 * 16 + 0] = 1;

  // Put a 1 at lane 0 byte 0 and lane 16 byte 0 in B
  b_ptr[0 * 16 + 0] = 1;
  b_ptr[16 * 16 + 0] = 1;

  fence.reset(1);
  (void)queue.submit_kernel(kernel, kargs->gpu_va(), 32U, 1U, 1U, 32U, 1U, 1U, &fence);
  (void)fence.wait_equal(0, std::chrono::seconds(5));

  std::printf("--- Full 16x16 Bit-Exact Verification ---\n");
  int8_t host_a[16][16];
  int8_t host_b[16][16];
  int32_t host_c[16][16];

  for (int i = 0; i < 16; ++i) {
    for (int k = 0; k < 16; ++k) {
      host_a[i][k] = static_cast<int8_t>((i * 3 + k * 7 + 5) % 23 - 11);
    }
    for (int j = 0; j < 16; ++j) {
      host_b[i][j] = static_cast<int8_t>((i * 5 + j * 11 + 3) % 29 - 14);
    }
  }

  // CPU reference: C[i][j] = sum_k A[i][k] * B[k][j]
  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 16; ++j) {
      int32_t s = 0;
      for (int k = 0; k < 16; ++k) {
        s += static_cast<int32_t>(host_a[i][k]) * static_cast<int32_t>(host_b[k][j]);
      }
      host_c[i][j] = s;
    }
  }

  // Pack A and B into GPU buffers according to our discovered mapping:
  // For A: lane holds row a_sub_row = (sub_lane & 1) ? (8 + (sub_lane >> 1)) : (sub_lane >> 1)
  for (int lane = 0; lane < 32; ++lane) {
    uint32_t sub_lane = lane & 15;
    uint32_t a_sub_row = (sub_lane & 1) ? (8 + (sub_lane >> 1)) : (sub_lane >> 1);
    for (int k = 0; k < 16; ++k) {
      a_ptr[lane * 16 + k] = host_a[a_sub_row][k];
    }
  }

  // For B: lane holds column (lane & 15)
  for (int lane = 0; lane < 32; ++lane) {
    uint32_t b_col = lane & 15;
    for (int k = 0; k < 16; ++k) {
      b_ptr[lane * 16 + k] = host_b[k][b_col];
    }
  }

  fence.reset(1);
  (void)queue.submit_kernel(kernel, kargs->gpu_va(), 32U, 1U, 1U, 32U, 1U, 1U, &fence);
  (void)fence.wait_equal(0, std::chrono::seconds(5));

  // Extract C from GPU according to discovered mapping:
  int32_t gpu_c[16][16];
  for (int lane = 0; lane < 32; ++lane) {
    uint32_t col = lane & 15;
    uint32_t row_base = (lane < 16) ? 0 : 8;
    for (int e = 0; e < 8; ++e) {
      uint32_t row = row_base + static_cast<uint32_t>(e);
      gpu_c[row][col] = c_ptr[lane * 8 + e];
    }
  }

  bool match = true;
  for (int i = 0; i < 16; ++i) {
    for (int j = 0; j < 16; ++j) {
      if (gpu_c[i][j] != host_c[i][j]) {
        std::printf("MISMATCH at C[%d][%d]: CPU=%d, GPU=%d\n", i, j, host_c[i][j], gpu_c[i][j]);
        match = false;
      }
    }
  }

  std::printf("16x16 INT8 WMMA GEMM Bit-Exact Validation: %s\n", match ? "\033[1;32m100% BIT-EXACT PASS!\033[0m" : "\033[1;31mFAILED\033[0m");

  return 0;
}
