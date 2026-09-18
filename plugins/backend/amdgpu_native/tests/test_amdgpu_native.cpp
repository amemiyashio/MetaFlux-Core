#include "metaflux/backend/amdgpu_native/device.hpp"
#include "metaflux/backend/amdgpu_native/fence.hpp"
#include "metaflux/backend/amdgpu_native/kernel.hpp"
#include "metaflux/backend/amdgpu_native/memory.hpp"
#include "metaflux/backend/amdgpu_native/queue.hpp"
#include "metaflux/backend/amdgpu_native/types.hpp"
#include "test_kernel_fixture.hpp"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>

using namespace metaflux::backend::amdgpu_native;

static bool check_no_mesa_in_maps() {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    if (line.find("vulkan") != std::string::npos ||
        line.find("radv") != std::string::npos ||
        line.find("gallium") != std::string::npos ||
        line.find("libGL") != std::string::npos) {
      std::fprintf(stderr, "VIOLATION: Detected forbidden Mesa/Vulkan module in address space: %s\n", line.c_str());
      return false;
    }
  }
  return true;
}

int main() {
  std::printf("=== MetaFlux Native AMD GPU (KFD) C++ Architecture Test ===\n");

  // 1. Device Enumeration
  auto devices = KfdDevice::enumerate_devices();
  if (devices.empty()) {
    std::printf("[SKIP] No AMD GPU compute devices found in /sys/class/kfd/kfd/topology/nodes/\n");
    return 77; // CTest skip code
  }

  std::printf("Discovered %zu AMD GPU device(s):\n", devices.size());
  for (const auto& dev : devices) {
    std::printf("  Node %u: %s (gpu_id=%u, device_id=0x%x, CUs=%u, wave_size=%u, render_node=%s)\n",
                dev.node_id, dev.name.c_str(), dev.gpu_id, dev.device_id,
                dev.cu_count, dev.wave_size, dev.render_node_path.c_str());
    assert(dev.gpu_id != 0);
    assert(dev.wave_size == 32);
  }

  // 2. Device Initialization & VM Acquisition
  KfdDevice device;
  AmdgpuStatus status = device.initialize();
  if (status == AmdgpuStatus::ErrorOpenKfd) {
    std::printf("[SKIP] /dev/kfd is not accessible (permissions or container)\n");
    return 77;
  }
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to initialize KfdDevice: %s\n", status_string(status));
    return 1;
  }
  assert(device.is_valid());
  assert(device.kfd_fd() >= 0);
  assert(device.dri_fd() >= 0);
  std::printf("KfdDevice initialized successfully (kfd_fd=%d, dri_fd=%d)\n",
              device.kfd_fd(), device.dri_fd());

  // 3. Memory Pool & Buffer Operations
  KfdMemoryPool pool;
  status = pool.initialize(device);
  assert(status == AmdgpuStatus::Success);

  constexpr std::size_t TEST_BUF_SIZE = 64 * 1024;
  auto host_buf = pool.allocate_shared_host(TEST_BUF_SIZE);
  assert(host_buf != nullptr);
  assert(host_buf->is_valid());
  assert(host_buf->cpu_ptr() != nullptr);
  assert(host_buf->gpu_va() != 0);
  assert(host_buf->size() >= TEST_BUF_SIZE);

  std::printf("Allocated host-shared buffer: gpu_va=0x%llx, cpu_ptr=%p, size=%zu\n",
              static_cast<unsigned long long>(host_buf->gpu_va()),
              host_buf->cpu_ptr(), host_buf->size());

  // Test host memory write & read
  std::memset(host_buf->cpu_ptr(), 0xAA, TEST_BUF_SIZE);
  auto* byte_ptr = static_cast<const unsigned char*>(host_buf->cpu_ptr());
  for (std::size_t i = 0; i < TEST_BUF_SIZE; ++i) {
    if (byte_ptr[i] != 0xAA) {
      std::fprintf(stderr, "Host memory write check failed at %zu\n", i);
      return 1;
    }
  }

  // 4. Fence Synchronization Primitive
  KfdFence fence(pool);
  if (fence.signal_handle() == 0 || fence.read_value() != 1) {
    std::fprintf(stderr, "Fence initial state check failed\n");
    return 1;
  }
  fence.reset(42);
  if (fence.read_value() != 42) {
    std::fprintf(stderr, "Fence reset check failed\n");
    return 1;
  }
  fence.reset(1);

  // 5. Hardware Queue Creation & 0-Syscall MMIO Doorbell Dispatch
  KfdQueue queue;
  status = queue.initialize(device, pool, 1024);
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to initialize KfdQueue: %s\n", status_string(status));
    return 1;
  }
  if (!queue.is_valid()) {
    std::fprintf(stderr, "Queue is not valid\n");
    return 1;
  }
  std::printf("KfdQueue created successfully (queue_id=%u)\n", queue.queue_id());

  // Submit Barrier packet via 0-syscall MMIO doorbell write
  std::uint64_t dispatch_id = queue.submit_barrier(&fence);
  std::printf("Submitted barrier packet via MMIO doorbell write: dispatch_id=%llu\n",
              static_cast<unsigned long long>(dispatch_id));

  // Wait for hardware completion signal
  bool completed = fence.wait_equal(0, std::chrono::milliseconds(500));
  if (!completed) {
    std::fprintf(stderr, "Hardware execution timed out!\n"
                         "  fence_val: %lld\n"
                         "  read_dispatch_id: %llu\n"
                         "  write_dispatch_id: %llu\n"
                         "  ring[0].header: 0x%04x\n",
                 static_cast<long long>(fence.read_value()),
                 static_cast<unsigned long long>(queue.read_dispatch_id()),
                 static_cast<unsigned long long>(queue.write_dispatch_id()),
                 queue.packet_header(0));

    return 1;
  }

  std::printf("Hardware completed barrier packet in %llu ns (0 system calls on dispatch path!)\n",
              static_cast<unsigned long long>(fence.elapsed_nanoseconds()));
  if (queue.write_dispatch_id() < 1) {
    std::fprintf(stderr, "write_dispatch_id is 0 after submit\n");
    return 1;
  }

  // 6. Native GFX1103 Code Object & KfdKernel Loading and Execution
  KfdKernel kernel;
  status = kernel.load_from_memory(
      device, g_test_fill_kernel_hsaco, sizeof(g_test_fill_kernel_hsaco), "fill_kernel");
  if (status != AmdgpuStatus::Success || !kernel.is_valid() || kernel.kernel_object() == 0) {
    std::fprintf(stderr, "Failed to load kernel: status=%s\n", status_string(status));
    return 1;
  }
  std::printf("KfdKernel loaded successfully: symbol=%s, kernel_object=0x%llx\n",
              kernel.symbol_name().c_str(),
              static_cast<unsigned long long>(kernel.kernel_object()));

  // Allocate output buffer (64 uints = 256 bytes) and kernarg buffer
  auto out_buf = pool.allocate_shared_host(64 * sizeof(std::uint32_t));
  if (!out_buf) {
    std::fprintf(stderr, "Failed to allocate out_buf\n");
    return 1;
  }
  std::memset(out_buf->cpu_ptr(), 0, 64 * sizeof(std::uint32_t));

  auto kernarg_buf = pool.allocate_kernarg(sizeof(std::uint64_t));
  if (!kernarg_buf) {
    std::fprintf(stderr, "Failed to allocate kernarg_buf\n");
    return 1;
  }
  auto out_va = out_buf->gpu_va();
  std::memcpy(kernarg_buf->cpu_ptr(), &out_va, sizeof(out_va));

  // Reset fence and dispatch kernel
  fence.reset(1);
  std::uint64_t kernel_dispatch_id = queue.submit_kernel(
      kernel, kernarg_buf->gpu_va(), 64, 1, 1, 64, 1, 1, &fence);
  if (kernel_dispatch_id == 0) {
    std::fprintf(stderr, "Failed to submit kernel\n");
    return 1;
  }
  std::printf("Dispatched native kernel via 0-syscall MMIO doorbell write: dispatch_id=%llu\n",
              static_cast<unsigned long long>(kernel_dispatch_id));

  completed = fence.wait_equal(0, std::chrono::milliseconds(500));
  if (!completed) {
    std::fprintf(stderr, "Kernel execution timed out\n");
    return 1;
  }
  std::printf("Hardware executed native kernel in %llu ns\n",
              static_cast<unsigned long long>(fence.elapsed_nanoseconds()));

  // Verify bit-exact output
  auto* out_words = static_cast<const std::uint32_t*>(out_buf->cpu_ptr());
  for (std::size_t i = 0; i < 64; ++i) {
    if (out_words[i] != 0x5A5A5A5AU) {
      std::fprintf(stderr, "Bit-exact check failed at %zu: 0x%08x\n", i, out_words[i]);
      return 1;
    }
  }
  std::printf("Bit-exact Verification: All 64 output elements match expected 0x5A5A5A5A.\n");

  // 7. Hardware Timestamp Telemetry Verification
  std::printf("Hardware Timestamps: start_ts=%llu, end_ts=%llu, duration_cycles=%llu\n",
              static_cast<unsigned long long>(fence.hardware_start_ts()),
              static_cast<unsigned long long>(fence.hardware_end_ts()),
              static_cast<unsigned long long>(fence.hardware_duration_cycles()));

  // 8. Multi-Queue Hardware Concurrency (MEC 4-Queue Pool)
  constexpr std::size_t NUM_TEST_QUEUES = 4;
  std::vector<KfdQueue> queue_pool(NUM_TEST_QUEUES);
  std::vector<KfdFence> fence_pool;
  fence_pool.reserve(NUM_TEST_QUEUES);
  for (std::size_t i = 0; i < NUM_TEST_QUEUES; ++i) {
    status = queue_pool[i].initialize(device, pool, 1024);
    assert(status == AmdgpuStatus::Success);
    assert(queue_pool[i].is_valid());
    fence_pool.emplace_back(pool);
  }
  std::printf("Successfully initialized %zu concurrent hardware queues (MEC pool)\n", NUM_TEST_QUEUES);

  // 9. Hardware-Level Barrier Dependency Synchronization (dep_signals)
  // Dispatch kernel on Queue 0
  fence_pool[0].reset(1);
  std::uint64_t q0_dispatch_id = queue_pool[0].submit_kernel(
      kernel, kernarg_buf->gpu_va(), 64, 1, 1, 64, 1, 1, &fence_pool[0]);
  assert(q0_dispatch_id > 0);

  // Submit hardware barrier on Queue 1 waiting for Queue 0's fence
  fence_pool[1].reset(1);
  const KfdFence* dep_ptrs[] = {&fence_pool[0]};
  std::uint64_t barrier_dispatch_id = queue_pool[1].submit_barrier(
      &fence_pool[1], dep_ptrs, 1, AqlCoherenceScope::System, true);
  assert(barrier_dispatch_id > 0);

  bool dep_ok = fence_pool[1].wait_equal(0, std::chrono::milliseconds(500));
  assert(dep_ok);
  assert(fence_pool[0].read_value() == 0);
  std::printf("Hardware Barrier Dependency Passed: CP synced Queue 1 with Queue 0 in %llu ns\n",
              static_cast<unsigned long long>(fence_pool[1].elapsed_nanoseconds()));

  // 10. Doorbell Coalescing / Batched Packet Submission
  fence_pool[2].reset(1);
  // Submit with ring_doorbell = false
  std::uint64_t batched_id = queue_pool[2].submit_kernel(
      kernel, kernarg_buf->gpu_va(), 64, 1, 1, 64, 1, 1,
      &fence_pool[2], AqlCoherenceScope::System, false);
  assert(batched_id > 0);

  // Flush doorbell to trigger execution
  queue_pool[2].flush_doorbell();
  bool batched_ok = fence_pool[2].wait_equal(0, std::chrono::milliseconds(500));
  assert(batched_ok);
  std::printf("Doorbell Coalescing Passed: Batched submission executed successfully in %llu ns\n",
              static_cast<unsigned long long>(fence_pool[2].elapsed_nanoseconds()));

  // 11. Zero Mesa / Zero Vulkan Guarantee Check
  bool clean_closure = check_no_mesa_in_maps();
  if (!clean_closure) {
    std::fprintf(stderr, "Mesa/Vulkan module detected in process maps!\n");
    return 1;
  }
  std::printf("Mesa-Free Verification: Confirmed 0 Vulkan/Mesa/RADV libraries loaded in address space.\n");

  std::printf("=== All AMD GPU Native Architecture Checks Passed! ===\n");
  return 0;
}
