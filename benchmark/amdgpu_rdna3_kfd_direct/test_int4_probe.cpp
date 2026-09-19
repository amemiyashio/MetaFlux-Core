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

// Helper to set 4-bit signed nibble at index k (0..15) in 64-bit word (8 bytes = 2 uint32s)
static void set_nibble(uint8_t* ptr, int k, int8_t val) {
  int byte_idx = k / 2;
  int nibble_in_byte = k % 2; // 0 = low 4 bits, 1 = high 4 bits
  uint8_t uval = static_cast<uint8_t>(val) & 0x0F;
  if (nibble_in_byte == 0) {
    ptr[byte_idx] = static_cast<uint8_t>((ptr[byte_idx] & 0xF0) | uval);
  } else {
    ptr[byte_idx] = static_cast<uint8_t>((ptr[byte_idx] & 0x0F) | (uval << 4));
  }
}

int main() {
  KfdDevice device;
  if (device.initialize() != AmdgpuStatus::Success) return 1;

  KfdMemoryPool pool;
  if (pool.initialize(device) != AmdgpuStatus::Success) return 1;

  KfdQueue queue;
  if (queue.initialize(device, pool, 1024) != AmdgpuStatus::Success) return 1;

  KfdFence fence(pool);

  KfdKernel kernel;
  if (kernel.load_from_file(device, "/tmp/test_int4_mapping.hsaco", "test_int4_kernel.kd") != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to load /tmp/test_int4_mapping.hsaco\n");
    return 1;
  }

  // 32 lanes * 8 bytes (64 bits = 16 nibbles) = 256 bytes for A and B
  // 32 lanes * 32 bytes (8 ints) = 1024 bytes for C
  auto buf_a = pool.allocate_shared_host(256);
  auto buf_b = pool.allocate_shared_host(256);
  auto buf_c = pool.allocate_shared_host(1024);
  auto kargs = pool.allocate_kernarg(sizeof(ProbeArgs));

  uint8_t* a_ptr = static_cast<uint8_t*>(buf_a->cpu_ptr());
  uint8_t* b_ptr = static_cast<uint8_t*>(buf_b->cpu_ptr());
  int32_t* c_ptr = static_cast<int32_t*>(buf_c->cpu_ptr());

  ProbeArgs args;
  args.out_c = buf_c->gpu_va();
  args.in_a = buf_a->gpu_va();
  args.in_b = buf_b->gpu_va();
  std::memcpy(kargs->cpu_ptr(), &args, sizeof(ProbeArgs));

  // Test 1: All 1s
  // Set all nibbles in A and B to 1 (0x11 in all bytes)
  std::memset(a_ptr, 0x11, 256);
  std::memset(b_ptr, 0x11, 256);
  std::memset(c_ptr, 0, 1024);

  fence.reset(1);
  (void)queue.submit_kernel(kernel, kargs->gpu_va(), 32U, 1U, 1U, 32U, 1U, 1U, &fence);
  if (!fence.wait_equal(0, std::chrono::seconds(5))) {
    std::fprintf(stderr, "Fence timeout\n");
    return 1;
  }

  std::printf("=========================================================\n");
  std::printf("  Test 1: All Nibbles = 1 (Expected all 16 across 32x8 C)\n");
  std::printf("=========================================================\n");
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

  // Test 2: Identify A Lane Mapping
  // For each lane in A, set nibble 0 to 1. Set all nibbles in B to 1.
  // Then the row corresponding to that lane will sum to 1.
  std::printf("=========================================================\n");
  std::printf("  Test 2: Probing A Lane Mapping (impulse in A)\n");
  std::printf("=========================================================\n");
  for (int test_lane = 0; test_lane < 16; ++test_lane) {
    std::memset(a_ptr, 0, 256);
    std::memset(b_ptr, 0x11, 256); // All B is 1
    std::memset(c_ptr, 0, 1024);

    // Set lane test_lane and test_lane + 16 of A nibble 0 to 1
    set_nibble(a_ptr + test_lane * 8, 0, 1);
    set_nibble(a_ptr + (test_lane + 16) * 8, 0, 1);

    fence.reset(1);
    (void)queue.submit_kernel(kernel, kargs->gpu_va(), 32U, 1U, 1U, 32U, 1U, 1U, &fence);
    (void)fence.wait_equal(0, std::chrono::seconds(2));

    std::printf("A Lane %2d (+16) nonzero in C: ", test_lane);
    for (int lane = 0; lane < 32; ++lane) {
      for (int e = 0; e < 8; ++e) {
        if (c_ptr[lane * 8 + e] != 0) {
          std::printf("[L%d, e%d]=%d ", lane, e, c_ptr[lane * 8 + e]);
        }
      }
    }
    std::printf("\n");
  }

  // Test 3: Probing B Lane Mapping
  std::printf("\n=========================================================\n");
  std::printf("  Test 3: Probing B Lane Mapping (impulse in B)\n");
  std::printf("=========================================================\n");
  for (int test_lane = 0; test_lane < 16; ++test_lane) {
    std::memset(a_ptr, 0x11, 256); // All A is 1
    std::memset(b_ptr, 0, 256);
    std::memset(c_ptr, 0, 1024);

    set_nibble(b_ptr + test_lane * 8, 0, 1);
    set_nibble(b_ptr + (test_lane + 16) * 8, 0, 1);

    fence.reset(1);
    (void)queue.submit_kernel(kernel, kargs->gpu_va(), 32U, 1U, 1U, 32U, 1U, 1U, &fence);
    (void)fence.wait_equal(0, std::chrono::seconds(2));

    std::printf("B Lane %2d (+16) nonzero in C: ", test_lane);
    for (int lane = 0; lane < 32; ++lane) {
      for (int e = 0; e < 8; ++e) {
        if (c_ptr[lane * 8 + e] != 0) {
          std::printf("[L%d, e%d]=%d ", lane, e, c_ptr[lane * 8 + e]);
        }
      }
    }
    std::printf("\n");
  }

  // Test 5: Exact row index mapping
  std::printf("\n=========================================================\n");
  std::printf("  Test 5: Determine exact row m for each A lane\n");
  std::printf("=========================================================\n");
  // For each lane l in A (0..15), set all its nibbles to 1.
  // Set all nibbles in B to 1.
  // Then C[m, n] = 16. The row m will have all 16s across all columns.
  for (int l = 0; l < 16; ++l) {
    std::memset(a_ptr, 0, 256);
    std::memset(b_ptr, 0x11, 256);
    std::memset(c_ptr, 0, 1024);

    set_nibble(a_ptr + l * 8, 0, 1);
    set_nibble(a_ptr + (l + 16) * 8, 0, 1);
    // actually, set all 16 nibbles of lane l to 1
    for (int k = 0; k < 16; ++k) {
      set_nibble(a_ptr + l * 8, k, 1);
      set_nibble(a_ptr + (l + 16) * 8, k, 1);
    }

    fence.reset(1);
    (void)queue.submit_kernel(kernel, kargs->gpu_va(), 32U, 1U, 1U, 32U, 1U, 1U, &fence);
    (void)fence.wait_equal(0, std::chrono::seconds(2));

    // Find which (lane_c, e) received 16
    for (int lc = 0; lc < 32; ++lc) {
      for (int e = 0; e < 8; ++e) {
        if (c_ptr[lc * 8 + e] == 16) {
          std::printf("A Lane %2d -> C [Lane %2d, e %d] = 16 (lc%%16 = %d)\n", l, lc, e, lc % 16);
          goto next_l;
        }
      }
    }
    next_l:;
  }
  return 0;
}
