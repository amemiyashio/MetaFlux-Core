#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/queue.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/types.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>

using namespace metaflux::backend::amdgpu_rdna3_kfd_direct;

struct BarrierArgs {
  uint32_t* sync_buf;
  uint32_t* out_result;
  uint32_t iterations;
};

int main(int argc, char** argv) {
  uint32_t iters = 10000;
  if (argc > 1) iters = static_cast<uint32_t>(std::atoi(argv[1]));

  KfdDevice device;
  if (device.initialize() != AmdgpuStatus::Success) {
    std::fprintf(stderr, "device init failed\n");
    return 1;
  }
  KfdMemoryPool pool;
  if (pool.initialize(device) != AmdgpuStatus::Success) {
    std::fprintf(stderr, "pool init failed\n");
    return 1;
  }
  KfdQueue queue;
  if (queue.initialize(device, pool, 1024) != AmdgpuStatus::Success) {
    std::fprintf(stderr, "queue init failed\n");
    return 1;
  }
  KfdFence fence(pool);

  KfdKernel kernel;
  if (kernel.load_from_file(device, "/tmp/test_cluster_barrier.hsaco", "test_barrier_kernel") != AmdgpuStatus::Success) {
    std::fprintf(stderr, "kernel load failed\n");
    return 1;
  }

  auto sync_buf = pool.allocate_shared_host(64);
  auto out_buf = pool.allocate_shared_host(64);
  auto karg_buf = pool.allocate_kernarg(sizeof(BarrierArgs));

  std::memset(sync_buf->cpu_ptr(), 0, 64);
  std::memset(out_buf->cpu_ptr(), 0, 64);

  BarrierArgs args{};
  args.sync_buf = reinterpret_cast<uint32_t*>(sync_buf->gpu_va());
  args.out_result = reinterpret_cast<uint32_t*>(out_buf->gpu_va());
  args.iterations = iters;
  std::memcpy(karg_buf->cpu_ptr(), &args, sizeof(args));

  std::printf("Testing 6-WGP cluster barrier with %u iterations...\n", iters);
  fence.reset(1);

  auto t0 = std::chrono::steady_clock::now();
  (void)queue.submit_kernel(kernel, karg_buf->gpu_va(), 6 * 512, 1, 1, 512, 1, 1, &fence);
  if (!fence.wait_equal(0, std::chrono::seconds(5))) {
    std::fprintf(stderr, "Barrier timed out! Deadlock occurred.\n");
    return 1;
  }
  auto t1 = std::chrono::steady_clock::now();

  double ns = static_cast<double>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  double us = ns / 1e3;
  double ns_per_barrier = ns / static_cast<double>(iters);

  auto* res = static_cast<uint32_t*>(out_buf->cpu_ptr());
  std::printf("Success! Results from 6 workgroups: [%u, %u, %u, %u, %u, %u]\n",
              res[0], res[1], res[2], res[3], res[4], res[5]);
  std::printf("Total time: %.2f us for %u barriers\n", us, iters);
  std::printf("Latency per barrier: \033[1;32m%.1f ns\033[0m\n", ns_per_barrier);

  return 0;
}
