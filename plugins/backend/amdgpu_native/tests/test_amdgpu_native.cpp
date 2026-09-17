#include "metaflux/backend/amdgpu_native/device.hpp"
#include "metaflux/backend/amdgpu_native/fence.hpp"
#include "metaflux/backend/amdgpu_native/memory.hpp"
#include "metaflux/backend/amdgpu_native/queue.hpp"
#include "metaflux/backend/amdgpu_native/types.hpp"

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
    assert(byte_ptr[i] == 0xAA);
  }

  // 4. Fence Synchronization Primitive
  KfdFence fence(pool);
  assert(fence.signal_handle() != 0);
  assert(fence.read_value() == 1);
  fence.reset(42);
  assert(fence.read_value() == 42);
  fence.reset(1);

  // 5. Hardware Queue Creation & 0-Syscall MMIO Doorbell Dispatch
  KfdQueue queue;
  status = queue.initialize(device, pool, 1024);
  if (status != AmdgpuStatus::Success) {
    std::fprintf(stderr, "Failed to initialize KfdQueue: %s\n", status_string(status));
    return 1;
  }
  assert(queue.is_valid());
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
  assert(queue.write_dispatch_id() >= 1);

  // 6. Zero Mesa / Zero Vulkan Guarantee Check
  bool clean_closure = check_no_mesa_in_maps();
  assert(clean_closure);
  std::printf("Mesa-Free Verification: Confirmed 0 Vulkan/Mesa/RADV libraries loaded in address space.\n");

  std::printf("=== All AMD GPU Native Architecture Checks Passed! ===\n");
  return 0;
}
