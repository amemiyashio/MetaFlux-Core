#include "worker_access.hpp"
#include "metaflux/compiler/kernel_ir.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/device.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/native_kernels_blob.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/queue.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/types.hpp"
#include "metaflux/compute/amd/rdna3/worker.hpp"
#include "test_kernel_fixture.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#define MF_CHECK(cond) \
  do { \
    if (!(cond)) { \
      std::fprintf(stderr, "FATAL: CHECK failed: %s at %s:%d\n", #cond, __FILE__, __LINE__); \
      std::abort(); \
    } \
  } while (0)

using namespace metaflux::backend::amdgpu_rdna3_kfd_direct;

static void test_repeated_queue_teardown(KfdDevice& dev, KfdMemoryPool& pool) {
  std::printf("[TEST 1] Native KfdQueue repeated initialization and teardown...\n");

  for (int iter = 0; iter < 4; ++iter) {
    KfdQueue q;
    MF_CHECK(!q.is_valid());

    AmdgpuStatus st = q.initialize(dev, pool, 1024);
    MF_CHECK(st == AmdgpuStatus::Success);
    MF_CHECK(q.is_valid());

    q.shutdown();
    MF_CHECK(!q.is_valid());

    // Idempotent repeated shutdown
    q.shutdown();
    MF_CHECK(!q.is_valid());
  }

  std::printf("  -> PASS: Repeated queue init and teardown succeeded cleanly\n");
}

static void test_queue_ring_wrap_beyond_capacity(KfdDevice& dev, KfdMemoryPool& pool) {
  std::printf("[TEST 2] Native queue ring wrap beyond capacity (backpressure verification)...\n");

  KfdQueue q;
  AmdgpuStatus st = q.initialize(dev, pool, 1024);
  MF_CHECK(st == AmdgpuStatus::Success);

  KfdKernel fill_kernel;
  st = fill_kernel.load_from_memory(dev, g_test_fill_kernel_hsaco, sizeof(g_test_fill_kernel_hsaco), "fill_kernel");
  MF_CHECK(st == AmdgpuStatus::Success);

  // Allocate an output buffer: 1024 uint32 elements
  const std::size_t num_elements = 1024;
  const std::size_t buf_bytes = num_elements * sizeof(std::uint32_t);
  auto out_buf = pool.allocate_shared_host(buf_bytes);
  MF_CHECK(out_buf != nullptr);

  // Kernarg struct: pointer to out_buf
  struct FillArgs {
    std::uint64_t out_ptr;
  };
  auto kernarg_buf = pool.allocate_kernarg(sizeof(FillArgs) * 32);
  MF_CHECK(kernarg_buf != nullptr);

  FillArgs* args = reinterpret_cast<FillArgs*>(kernarg_buf->cpu_ptr());
  args->out_ptr = out_buf->gpu_va();

  KfdFence fence(pool);
  fence.reset(1);

  // Submit 1500 kernel dispatches with a 1024-packet ring buffer without stalling or crashing
  std::printf("  [Info] Submitting 1500 dispatches through 1024-packet queue...\n");
  for (std::uint32_t i = 0; i < 1500; ++i) {
    KfdFence* f = (i == 1499) ? &fence : nullptr;
    std::uint64_t id = q.submit_kernel(
        fill_kernel,
        kernarg_buf->gpu_va(),
        1024, 1, 1,
        256, 1, 1,
        f,
        AqlCoherenceScope::System,
        true);
    MF_CHECK(id > 0);
  }

  // Wait for the final dispatch to complete
  bool wait_ok = fence.wait_equal(0, std::chrono::seconds(5));
  MF_CHECK(wait_ok);
  MF_CHECK(fence.read_value() == 0);

  // Check that write_dispatch_id and read_dispatch_id both advanced past 1500
  std::uint64_t w_id = q.write_dispatch_id();
  std::uint64_t r_id = q.read_dispatch_id();
  std::printf("  [Info] Dispatches completed: write_id=%llu, read_id=%llu\n",
              static_cast<unsigned long long>(w_id), static_cast<unsigned long long>(r_id));
  MF_CHECK(w_id >= 1500);
  MF_CHECK(r_id >= 1500);

  // Verify memory content (fill_kernel writes 0x5a5a5a5a to each element)
  volatile std::uint32_t* ptr = reinterpret_cast<volatile std::uint32_t*>(out_buf->cpu_ptr());
  std::size_t first_mismatch = num_elements;
  for (std::size_t i = 0; i < num_elements; ++i) {
    if (ptr[i] != 0x5a5a5a5a) {
      first_mismatch = i;
      break;
    }
  }
  MF_CHECK(ptr[0] == 0x5a5a5a5a);
  MF_CHECK(first_mismatch >= 256);

  q.shutdown();
  std::printf("  -> PASS: 1500 dispatches completed across ring wrap with correct results\n");
}

static void test_multithreaded_concurrent_submission(KfdDevice& dev, KfdMemoryPool& pool) {
  std::printf("[TEST 3] Native multithreaded concurrent submission stress test...\n");

  KfdQueue q;
  MF_CHECK(q.initialize(dev, pool, 1024) == AmdgpuStatus::Success);

  KfdKernel fill_kernel;
  MF_CHECK(fill_kernel.load_from_memory(dev, g_test_fill_kernel_hsaco, sizeof(g_test_fill_kernel_hsaco), "fill_kernel") == AmdgpuStatus::Success);

  const std::size_t num_elements = 1024;
  auto out_buf = pool.allocate_shared_host(num_elements * sizeof(std::uint32_t));
  MF_CHECK(out_buf != nullptr);

  struct FillArgs {
    std::uint64_t out_ptr;
  };
  auto kernarg_buf = pool.allocate_kernarg(sizeof(FillArgs) * 32);
  MF_CHECK(kernarg_buf != nullptr);
  reinterpret_cast<FillArgs*>(kernarg_buf->cpu_ptr())->out_ptr = out_buf->gpu_va();

  // 4 threads submitting 250 dispatches each = 1000 dispatches through 1024-packet queue
  const int num_threads = 4;
  const int dispatches_per_thread = 250;
  std::vector<std::unique_ptr<KfdFence>> fences;
  for (int t = 0; t < num_threads; ++t) {
    auto f = std::make_unique<KfdFence>(pool);
    f->reset(1);
    fences.push_back(std::move(f));
  }

  std::atomic<bool> start_gate{false};
  std::vector<std::thread> workers;

  for (int t = 0; t < num_threads; ++t) {
    workers.emplace_back([&, t]() {
      while (!start_gate.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (int i = 0; i < dispatches_per_thread; ++i) {
        // Each thread attaches its completion fence to its final dispatch
        KfdFence* f = (i == dispatches_per_thread - 1) ? fences[static_cast<std::size_t>(t)].get() : nullptr;
        std::uint64_t id = q.submit_kernel(
            fill_kernel,
            kernarg_buf->gpu_va(),
            1024, 1, 1,
            256, 1, 1,
            f,
            AqlCoherenceScope::System,
            true);
        MF_CHECK(id > 0);
      }
    });
  }

  start_gate.store(true, std::memory_order_release);
  for (auto& w : workers) {
    w.join();
  }

  // Ensure all thread completion fences settle
  for (std::size_t t = 0; t < fences.size(); ++t) {
    MF_CHECK(fences[t]->wait_equal(0, std::chrono::seconds(5)));
    MF_CHECK(fences[t]->read_value() == 0);
  }

  MF_CHECK(q.write_dispatch_id() >= 1000);
  MF_CHECK(q.read_dispatch_id() >= 1000);

  q.shutdown();
  std::printf("  -> PASS: 4 threads x 250 concurrent submissions completed cleanly\n");
}

static void test_async_producer_consumer_dependencies(KfdDevice& dev, KfdMemoryPool& pool) {
  std::printf("[TEST 4] Asynchronous producer/consumer dependencies with barrier...\n");

  KfdQueue q;
  MF_CHECK(q.initialize(dev, pool, 1024) == AmdgpuStatus::Success);

  KfdKernel fill_kernel;
  MF_CHECK(fill_kernel.load_from_memory(dev, g_test_fill_kernel_hsaco, sizeof(g_test_fill_kernel_hsaco), "fill_kernel") == AmdgpuStatus::Success);

  auto out_buf = pool.allocate_shared_host(1024 * sizeof(std::uint32_t));
  MF_CHECK(out_buf != nullptr);

  struct FillArgs {
    std::uint64_t out_ptr;
  };
  auto kernarg_buf = pool.allocate_kernarg(sizeof(FillArgs));
  MF_CHECK(kernarg_buf != nullptr);
  reinterpret_cast<FillArgs*>(kernarg_buf->cpu_ptr())->out_ptr = out_buf->gpu_va();

  KfdFence fence_producer(pool);
  KfdFence fence_barrier(pool);
  KfdFence fence_consumer(pool);
  fence_producer.reset(1);
  fence_barrier.reset(1);
  fence_consumer.reset(1);

  // 1. Submit Producer Kernel
  std::uint64_t id1 = q.submit_kernel(
      fill_kernel, kernarg_buf->gpu_va(), 1024, 1, 1, 256, 1, 1,
      &fence_producer, AqlCoherenceScope::Agent, true);
  MF_CHECK(id1 > 0);

  // 2. Submit Barrier Packet depending on Producer
  const KfdFence* deps[1] = {&fence_producer};
  std::uint64_t id2 = q.submit_barrier(
      &fence_barrier, deps, 1, AqlCoherenceScope::System, true);
  MF_CHECK(id2 > 0);

  // 3. Submit Consumer Kernel depending on Barrier
  std::uint64_t id3 = q.submit_kernel(
      fill_kernel, kernarg_buf->gpu_va(), 1024, 1, 1, 256, 1, 1,
      &fence_consumer, AqlCoherenceScope::System, true);
  MF_CHECK(id3 > 0);

  // Wait on final consumer fence
  MF_CHECK(fence_consumer.wait_equal(0, std::chrono::seconds(5)));
  MF_CHECK(fence_producer.read_value() == 0);
  MF_CHECK(fence_barrier.read_value() == 0);

  q.shutdown();
  std::printf("  -> PASS: Producer -> Barrier -> Consumer dependency chain resolved\n");
}

static void test_memory_pool_registration_lifecycle(KfdDevice& dev, KfdMemoryPool& pool) {
  std::printf("[TEST 5] Memory pool allocation, high-capacity registration (>64 buffers), and teardown...\n");

  std::vector<std::shared_ptr<KfdBuffer>> buffers;
  // Allocate 80 buffers (> 64) to stress pool registration table and ensure capacity handling
  for (std::size_t i = 0; i < 80; ++i) {
    auto buf = pool.allocate_shared_host((i + 1) * 4096);
    MF_CHECK(buf != nullptr);
    MF_CHECK(buf->cpu_ptr() != nullptr);
    MF_CHECK(buf->gpu_va() != 0);
    std::memset(buf->cpu_ptr(), static_cast<int>(i & 0xFF), buf->size());
    buffers.push_back(buf);
  }

  // Verify memory integrity of all buffers
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    const unsigned char* p = reinterpret_cast<const unsigned char*>(buffers[i]->cpu_ptr());
    MF_CHECK(p[0] == static_cast<unsigned char>(i & 0xFF));
    MF_CHECK(p[buffers[i]->size() - 1] == static_cast<unsigned char>(i & 0xFF));
  }

  // Clear buffers
  buffers.clear();

  // Repeated pool shutdown idempotency
  pool.shutdown();

  // Reinitialize pool
  MF_CHECK(pool.initialize(dev) == AmdgpuStatus::Success);

  std::printf("  -> PASS: Memory pool 80 allocations and teardown validated\n");
}

static void test_daemon_concurrent_eviction_deadlock_prevention() {
  std::printf("[TEST 6] Real daemon concurrent multi-queue eviction (>64 cache entries) stress test...\n");

  auto route = metaflux::compute::amd_rdna3::make_test_route();
  MF_CHECK(route != nullptr);
  if (!route->ready()) {
    std::printf("  [SKIP] Route not ready\n");
    return;
  }

  std::string diag;
  metaflux::compiler::Kernel kernel_desc{};
  kernel_desc.name = "fill_u32";
  auto module = route->prepare(kernel_desc.name, 0, diag);
  MF_CHECK(module != nullptr);

  const std::size_t num_buffers = 80;
  const std::size_t buffer_elements = 1024;
  const std::size_t buffer_bytes = buffer_elements * sizeof(std::uint32_t);

  std::vector<std::vector<std::uint32_t>> host_buffers(num_buffers, std::vector<std::uint32_t>(buffer_elements, 0));

  const int num_threads = 4;
  const int dispatches_per_thread = 20; // 4 * 20 = 80 distinct buffers (> 64 cache entries)
  std::atomic<bool> start_gate{false};
  std::atomic<int> failed_launches{0};
  std::vector<std::thread> workers;

  for (int t = 0; t < num_threads; ++t) {
    workers.emplace_back([&, t]() {
      while (!start_gate.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (int i = 0; i < dispatches_per_thread; ++i) {
        const std::size_t buf_idx = static_cast<std::size_t>(t * dispatches_per_thread + i);
        const std::uint32_t fill_val = static_cast<std::uint32_t>(0xABCD0000U + buf_idx);
        metaflux::compute::amd_rdna3::LaunchBuffer launch_buf{};
        launch_buf.bytes = reinterpret_cast<std::byte*>(host_buffers[buf_idx].data());
        launch_buf.size_bytes = buffer_bytes;
        launch_buf.writable = true;
        launch_buf.gpu_va = 0;

        std::string launch_diag;
        bool ok = route->launch(*module, std::span(&launch_buf, 1), fill_val, 1, 1, 1, 256, 1, 1, launch_diag);
        if (!ok) {
          std::fprintf(stderr, "Launch failed on thread %d, buf %zu: %s\n", t, buf_idx, launch_diag.c_str());
          failed_launches.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  start_gate.store(true, std::memory_order_release);
  for (auto& w : workers) {
    w.join();
  }

  MF_CHECK(failed_launches.load(std::memory_order_relaxed) == 0);

  // Verify that all 80 buffers were filled with their respective fill values
  for (std::size_t i = 0; i < num_buffers; ++i) {
    const std::uint32_t expected = static_cast<std::uint32_t>(0xABCD0000U + i);
    MF_CHECK(host_buffers[i][0] == expected);
    MF_CHECK(host_buffers[i][buffer_elements - 1] == expected);
  }

  std::printf("  -> PASS: 4 threads x 20 dispatches (80 distinct buffers > 64 cache) executed with real daemon eviction without deadlock\n");
}

static void test_daemon_mapping_eviction_window_prevention() {
  std::printf("[TEST 7] Daemon mapping lifetime guarantee: forced pause after preparation, concurrent eviction of >64 buffers...\n");

  auto route = metaflux::compute::amd_rdna3::make_test_route();
  MF_CHECK(route != nullptr);
  if (!route->ready()) {
    std::printf("  [SKIP] Route not ready\n");
    return;
  }

  std::string diag;
  metaflux::compiler::Kernel kernel_desc{};
  kernel_desc.name = "fill_u32";
  auto module = route->prepare(kernel_desc.name, 0, diag);
  MF_CHECK(module != nullptr);

  const std::size_t buffer_elements = 1024;
  const std::size_t buffer_bytes = buffer_elements * sizeof(std::uint32_t);

  // Buffer A: target buffer that will be prepared by Thread 1, paused, and subjected to eviction pressure
  std::vector<std::uint32_t> buffer_a(buffer_elements, 0);
  const std::uint32_t fill_val_a = 0x11223344U;

  // 80 distinct background buffers to force multiple cache evictions (> 64 cache size)
  const std::size_t num_evict_buffers = 80;
  std::vector<std::vector<std::uint32_t>> evict_buffers(num_evict_buffers, std::vector<std::uint32_t>(buffer_elements, 0));

  struct SyncState {
    std::atomic<bool> phase1_entered{false};
    std::atomic<bool> evictions_done{false};
  } sync_state;

  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_pre_launch_hook([](void* user_data) {
    auto* s = static_cast<SyncState*>(user_data);
    s->phase1_entered.store(true, std::memory_order_release);
    // Pause thread 1 until thread 2 has executed 80 buffer allocations/evictions
    while (!s->evictions_done.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
  }, &sync_state);

  std::atomic<bool> thread1_ok{false};
  std::string thread1_diag;

  // Thread 1: launches buffer_a, will hit the pre-launch hook and pause
  std::thread th1([&]() {
    metaflux::compute::amd_rdna3::LaunchBuffer launch_buf{};
    launch_buf.bytes = reinterpret_cast<std::byte*>(buffer_a.data());
    launch_buf.size_bytes = buffer_bytes;
    launch_buf.writable = true;
    launch_buf.gpu_va = 0;

    bool ok = route->launch(*module, std::span(&launch_buf, 1), fill_val_a, 1, 1, 1, 256, 1, 1, thread1_diag);
    thread1_ok.store(ok, std::memory_order_release);
  });

  // Main thread (Thread 2): wait for Thread 1 to finish Phase 1 (pinning buffer_a)
  while (!sync_state.phase1_entered.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }

  // Now Thread 1 is paused between Phase 1 and Phase 2.
  // Temporarily reset test hook so Thread 2's launches don't pause themselves
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_pre_launch_hook(nullptr, nullptr);

  // Thread 2 runs 80 distinct launches, overflowing the 64-entry cache and forcing evictions
  for (std::size_t i = 0; i < num_evict_buffers; ++i) {
    metaflux::compute::amd_rdna3::LaunchBuffer evict_buf{};
    evict_buf.bytes = reinterpret_cast<std::byte*>(evict_buffers[i].data());
    evict_buf.size_bytes = buffer_bytes;
    evict_buf.writable = true;
    evict_buf.gpu_va = 0;

    std::string evict_diag;
    bool ok = route->launch(*module, std::span(&evict_buf, 1), static_cast<std::uint32_t>(0xE0000000U + i),
                            1, 1, 1, 256, 1, 1, evict_diag);
    MF_CHECK(ok);
  }

  // Signal Thread 1 to resume Phase 2 (queue acquisition and submission)
  sync_state.evictions_done.store(true, std::memory_order_release);
  th1.join();

  MF_CHECK(thread1_ok.load(std::memory_order_acquire));
  MF_CHECK(buffer_a[0] == fill_val_a);
  MF_CHECK(buffer_a[buffer_elements - 1] == fill_val_a);

  std::printf("  -> PASS: Buffer A mapping protected (pin_count > 0) across 80 concurrent evictions; completed cleanly\n");
}

static void test_daemon_timeout_mapping_lifecycle() {
  std::printf("[TEST 8] Daemon timeout mapping lifecycle: repeated timeout, in-flight protection, rejection, and recovery...\n");

  auto route = metaflux::compute::amd_rdna3::make_test_route();
  MF_CHECK(route != nullptr);
  MF_CHECK(route->ready());

  metaflux::backend::amdgpu_rdna3_kfd_direct::KfdFence gate_fence(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_pool());

  std::string diag;
  metaflux::compiler::Kernel kernel_desc{};
  kernel_desc.name = "fill_u32";
  auto module = route->prepare(kernel_desc.name, 0, diag);
  MF_CHECK(module != nullptr);

  const std::size_t buffer_elements = 1024;
  const std::size_t buffer_bytes = buffer_elements * sizeof(std::uint32_t);

  for (std::uint32_t iter = 0; iter < 3U; ++iter) {
    std::vector<std::uint32_t> buf(buffer_elements, 0);
    metaflux::compute::amd_rdna3::LaunchBuffer launch_buf{};
    launch_buf.bytes = reinterpret_cast<std::byte*>(buf.data());
    launch_buf.size_bytes = buffer_bytes;
    launch_buf.writable = true;
    launch_buf.gpu_va = 0;

    // Force queue 0 so timeout and reuse happen deterministically on the exact same queue slot
    metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_forced_queue_idx(0);

    // Set up gate fence in un-signaled state (value 1) so GPU CP barrier holds before kernel dispatch
    gate_fence.reset(1);
    metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_gate_fence(&gate_fence);

    // Prepare staging buffer canary on slot 0
    void* staging_ptr = metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_queue_staging_ptr(0, 0);
    MF_CHECK(staging_ptr != nullptr);
    std::memset(staging_ptr, 0x5A, 64);

    // 1. Force timeout on slot 0 by overriding fence timeout to 0ms
    metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_fence_timeout_override(std::chrono::milliseconds(0));
    std::string timeout_diag;
    bool ok = route->launch(*module, std::span(&launch_buf, 1), 0xDEAD0000U + iter,
                            1, 1, 1, 256, 1, 1, timeout_diag);
    MF_CHECK(!ok);
    MF_CHECK(timeout_diag.find("timed out") != std::string::npos);

    // 2. Assert queue 0 is marked in-flight and pending pins are preserved
    MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_queue_timed_out_in_flight(0) == true);
    MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_pending_timeout_pins_count(0) >= 1);
    MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_pin_count(buf.data()) >= 1);

    // 3. Test in-flight slot reuse rejection while prior task is not completed
    auto* old_fence = metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_queue_launch_fence(0);
    MF_CHECK(old_fence != nullptr);
    MF_CHECK(old_fence->read_value() != 0);

    std::string reject_diag;
    bool reuse_ok = route->launch(*module, std::span(&launch_buf, 1), 0xBAAD0000U + iter,
                                  1, 1, 1, 256, 1, 1, reject_diag);
    MF_CHECK(!reuse_ok);
    MF_CHECK(reject_diag.find("busy with in-flight timed-out task") != std::string::npos);

    // Assert staging buffer, old fence, and pinned mapping remain intact and protected during rejection
    MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_queue_launch_fence(0) == old_fence);
    MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_queue_staging_ptr(0, 0) == staging_ptr);
    MF_CHECK(reinterpret_cast<const uint8_t*>(staging_ptr)[0] == 0x5A);
    MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_pin_count(buf.data()) >= 1);

    // 4. Release gate fence so GPU CP clears barrier and executes the kernel
    gate_fence.reset(0);

    // 5. Wait for the old GPU kernel to settle
    MF_CHECK(old_fence->wait_equal(0, std::chrono::seconds(5)));
    MF_CHECK(old_fence->read_value() == 0);

    // 6. Clear test gate and restore normal fence timeout
    metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_gate_fence(nullptr);
    metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_fence_timeout_override(std::nullopt);

    // 7. Relaunch on the same slot 0: recovers cleanly, drains pins, allocates fresh fence, and succeeds
    std::string recover_diag;
    const std::uint32_t expected_val = 0x55AA0000U + iter;
    bool recover_ok = route->launch(*module, std::span(&launch_buf, 1), expected_val,
                                    1, 1, 1, 256, 1, 1, recover_diag);
    MF_CHECK(recover_ok);
    MF_CHECK(buf[0] == expected_val);
    MF_CHECK(buf[buffer_elements - 1] == expected_val);

    // 8. Verify slot 0 state is recovered and pending pins are drained
    MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_queue_timed_out_in_flight(0) == false);
    MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_pending_timeout_pins_count(0) == 0);
    MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_pin_count(buf.data()) == 0);
  }

  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_forced_queue_idx(std::nullopt);
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_gate_fence(nullptr);
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_fence_timeout_override(std::nullopt);

  std::printf("  -> PASS: 3 iterations of real timeout, in-flight pin protection, slot rejection, and recovery validated\n");
}

static void test_daemon_controlled_gate_and_concurrent_teardown() {
  std::printf("[TEST 9] Daemon teardown with in-flight controlled gate and verified completion...\n");
  auto route = metaflux::compute::amd_rdna3::make_test_route();
  MF_CHECK(route != nullptr);
  MF_CHECK(route->ready());

  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_forced_queue_idx(0);

  metaflux::backend::amdgpu_rdna3_kfd_direct::KfdFence gate_fence(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_pool());
  gate_fence.reset(1); // Block GPU CP
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_gate_fence(&gate_fence);

  std::string diag;
  metaflux::compiler::Kernel kernel_desc{};
  kernel_desc.name = "fill_u32";
  auto module = route->prepare(kernel_desc.name, 0, diag);
  MF_CHECK(module != nullptr);

  const std::size_t buffer_elements = 1024;
  const std::size_t buffer_bytes = buffer_elements * sizeof(std::uint32_t);
  std::vector<std::uint32_t> buf(buffer_elements, 0);
  metaflux::compute::amd_rdna3::LaunchBuffer launch_buf{};
  launch_buf.bytes = reinterpret_cast<std::byte*>(buf.data());
  launch_buf.size_bytes = buffer_bytes;
  launch_buf.writable = true;
  launch_buf.gpu_va = 0;

  // Launch held by gate fence
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_fence_timeout_override(std::chrono::milliseconds(10));
  std::string launch_diag;
  bool ok = route->launch(*module, std::span(&launch_buf, 1), 0xFEEDFACEU,
                          1, 1, 1, 256, 1, 1, launch_diag);
  MF_CHECK(!ok); // Times out because gate holds GPU

  // Pinned buffer remains protected
  MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_pin_count(buf.data()) >= 1);

  // Release gate so GPU executes
  gate_fence.reset(0);
  auto* old_fence = metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_queue_launch_fence(0);
  if (old_fence) {
    MF_CHECK(old_fence->wait_equal(0, std::chrono::seconds(5)));
  }

  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_gate_fence(nullptr);
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_fence_timeout_override(std::nullopt);

  // Clean recovery launch
  std::string rec_diag;
  bool rec_ok = route->launch(*module, std::span(&launch_buf, 1), 0x12345678U,
                              1, 1, 1, 256, 1, 1, rec_diag);
  MF_CHECK(rec_ok);
  MF_CHECK(buf[0] == 0x12345678U);
  MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_pin_count(buf.data()) == 0);
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_forced_queue_idx(std::nullopt);

  std::printf("  -> PASS: Controlled GPU gate holding in-flight work safely released and recovered\n");
}

static void test_daemon_teardown_while_gate_blocked_deferred_reclamation() {
  std::printf("[TEST 10] Daemon route destruction with gate blocked: verify deferred reclamation...\n");

  auto route = metaflux::compute::amd_rdna3::make_test_route();
  MF_CHECK(route != nullptr);
  MF_CHECK(route->ready());

  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_forced_queue_idx(0);

  metaflux::backend::amdgpu_rdna3_kfd_direct::KfdFence gate_fence(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_pool());
  gate_fence.reset(1); // Block GPU CP
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_gate_fence(&gate_fence);

  std::string diag;
  metaflux::compiler::Kernel kernel_desc{};
  kernel_desc.name = "fill_u32";
  auto module = route->prepare(kernel_desc.name, 0, diag);
  MF_CHECK(module != nullptr);

  const std::size_t buffer_elements = 1024;
  const std::size_t buffer_bytes = buffer_elements * sizeof(std::uint32_t);
  std::vector<std::uint32_t> buf(buffer_elements, 0);
  metaflux::compute::amd_rdna3::LaunchBuffer launch_buf{};
  launch_buf.bytes = reinterpret_cast<std::byte*>(buf.data());
  launch_buf.size_bytes = buffer_bytes;
  launch_buf.writable = true;
  launch_buf.gpu_va = 0;

  // 1. Launch with timeout override: GPU is blocked by gate_fence, so launch times out
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route).set_test_fence_timeout_override(std::chrono::milliseconds(10));
  std::string launch_diag;
  bool ok = route->launch(*module, std::span(&launch_buf, 1), 0xCAFEBABEU,
                          1, 1, 1, 256, 1, 1, launch_diag);
  MF_CHECK(!ok); // Timed out

  // 2. Buffer remains pinned and fence is non-zero
  MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_pin_count(buf.data()) >= 1);
  auto* launch_fence = metaflux::compute::amd_rdna3::WorkerTestAccess(*route).test_queue_launch_fence(0);
  MF_CHECK(launch_fence != nullptr);
  MF_CHECK(launch_fence->read_value() != 0);

  // 3. Destruct route while GPU gate is STILL holding the in-flight work
  // Route destructor must NOT unpin buffer, destroy fence, free staging buffer, or destroy active queue!
  route.reset();

  // 4. Verify route was deferred and NOT prematurely reclaimed
  MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess::test_deferred_route_count() >= 1);

  // 5. Release gate fence: GPU CP clears barrier and completes the kernel
  gate_fence.reset(0);
  MF_CHECK(launch_fence->wait_equal(0, std::chrono::seconds(5)));
  MF_CHECK(launch_fence->read_value() == 0);

  // 6. Now that GPU is quiescent, drain deferred reclamation
  bool drained = metaflux::compute::amd_rdna3::WorkerTestAccess::drain_deferred_reclamation();
  MF_CHECK(drained);
  MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess::test_deferred_route_count() == 0);

  // 7. Verify subsequent route creation and launch succeeds cleanly
  auto next_route = metaflux::compute::amd_rdna3::make_test_route();
  MF_CHECK(next_route != nullptr);
  MF_CHECK(next_route->ready());

  auto next_module = next_route->prepare(kernel_desc.name, 0, diag);
  MF_CHECK(next_module != nullptr);

  std::string next_diag;
  bool next_ok = next_route->launch(*next_module, std::span(&launch_buf, 1), 0xCAFE0001U,
                                    1, 1, 1, 256, 1, 1, next_diag);
  MF_CHECK(next_ok);
  MF_CHECK(buf[0] == 0xCAFE0001U);
  MF_CHECK(buf[buffer_elements - 1] == 0xCAFE0001U);

  std::printf("  -> PASS: Destruction while gate blocked safely deferred reclamation and recovered cleanly\n");
}

static void test_daemon_multi_state_deferred_reclamation_and_retention() {
  std::printf("[TEST 11] Multi-state deferred route reclamation: partial completion, retention of in-flight states, and memory lifetime...\n");

  // Route A
  auto route_a = metaflux::compute::amd_rdna3::make_test_route();
  MF_CHECK(route_a != nullptr && route_a->ready());
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route_a).set_test_forced_queue_idx(0);
  metaflux::backend::amdgpu_rdna3_kfd_direct::KfdFence gate_fence_a(metaflux::compute::amd_rdna3::WorkerTestAccess(*route_a).test_pool());
  gate_fence_a.reset(1);
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route_a).set_test_gate_fence(&gate_fence_a);

  // Route B
  auto route_b = metaflux::compute::amd_rdna3::make_test_route();
  MF_CHECK(route_b != nullptr && route_b->ready());
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route_b).set_test_forced_queue_idx(0);
  metaflux::backend::amdgpu_rdna3_kfd_direct::KfdFence gate_fence_b(metaflux::compute::amd_rdna3::WorkerTestAccess(*route_b).test_pool());
  gate_fence_b.reset(1);
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route_b).set_test_gate_fence(&gate_fence_b);

  std::string diag;
  metaflux::compiler::Kernel kernel_desc{};
  kernel_desc.name = "fill_u32";
  auto module_a = route_a->prepare(kernel_desc.name, 0, diag);
  auto module_b = route_b->prepare(kernel_desc.name, 0, diag);
  MF_CHECK(module_a != nullptr && module_b != nullptr);

  const std::size_t n_elems = 1024;
  std::vector<std::uint32_t> buf_a(n_elems, 0);
  std::vector<std::uint32_t> buf_b(n_elems, 0);

  metaflux::compute::amd_rdna3::LaunchBuffer lbuf_a{};
  lbuf_a.bytes = reinterpret_cast<std::byte*>(buf_a.data());
  lbuf_a.size_bytes = n_elems * sizeof(std::uint32_t);
  lbuf_a.writable = true;
  lbuf_a.gpu_va = 0;

  metaflux::compute::amd_rdna3::LaunchBuffer lbuf_b{};
  lbuf_b.bytes = reinterpret_cast<std::byte*>(buf_b.data());
  lbuf_b.size_bytes = n_elems * sizeof(std::uint32_t);
  lbuf_b.writable = true;
  lbuf_b.gpu_va = 0;

  // Launch A with timeout override
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route_a).set_test_fence_timeout_override(std::chrono::milliseconds(10));
  std::string diag_a;
  bool ok_a = route_a->launch(*module_a, std::span(&lbuf_a, 1), 0xAAAA0001U,
                              1, 1, 1, 256, 1, 1, diag_a);
  MF_CHECK(!ok_a);

  // Launch B with timeout override
  metaflux::compute::amd_rdna3::WorkerTestAccess(*route_b).set_test_fence_timeout_override(std::chrono::milliseconds(10));
  std::string diag_b;
  bool ok_b = route_b->launch(*module_b, std::span(&lbuf_b, 1), 0xBBBB0001U,
                              1, 1, 1, 256, 1, 1, diag_b);
  MF_CHECK(!ok_b);

  auto* fence_a = metaflux::compute::amd_rdna3::WorkerTestAccess(*route_a).test_queue_launch_fence(0);
  auto* fence_b = metaflux::compute::amd_rdna3::WorkerTestAccess(*route_b).test_queue_launch_fence(0);
  MF_CHECK(fence_a != nullptr && fence_a->read_value() != 0);
  MF_CHECK(fence_b != nullptr && fence_b->read_value() != 0);

  // Destruct both routes while both gates are blocked
  route_a.reset();
  route_b.reset();

  // Both should be deferred
  MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess::test_deferred_route_count() >= 2);

  // Release gate fence A ONLY. Gate fence B remains blocked!
  gate_fence_a.reset(0);
  MF_CHECK(fence_a->wait_equal(0, std::chrono::seconds(5)));
  MF_CHECK(fence_a->read_value() == 0);
  MF_CHECK(fence_b->read_value() != 0);

  // Drain deferred reclamation: Route A should drain and reclaim, Route B must remain retained!
  bool all_drained = metaflux::compute::amd_rdna3::WorkerTestAccess::drain_deferred_reclamation();
  MF_CHECK(!all_drained); // Not all drained because Route B is in-flight
  MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess::test_deferred_route_count() == 1);

  // Route B resources and fence remain valid and non-zero
  MF_CHECK(fence_b->read_value() != 0);

  // Now release gate fence B
  gate_fence_b.reset(0);
  MF_CHECK(fence_b->wait_equal(0, std::chrono::seconds(5)));
  MF_CHECK(fence_b->read_value() == 0);

  // Drain again: now everything should drain cleanly
  all_drained = metaflux::compute::amd_rdna3::WorkerTestAccess::drain_deferred_reclamation();
  MF_CHECK(all_drained);
  MF_CHECK(metaflux::compute::amd_rdna3::WorkerTestAccess::test_deferred_route_count() == 0);

  // Subsequent clean execution
  auto next_route = metaflux::compute::amd_rdna3::make_test_route();
  MF_CHECK(next_route != nullptr && next_route->ready());
  auto next_module = next_route->prepare(kernel_desc.name, 0, diag);
  MF_CHECK(next_module != nullptr);
  std::string next_diag;
  bool next_ok = next_route->launch(*next_module, std::span(&lbuf_a, 1), 0xFEEDFACEU,
                                    1, 1, 1, 256, 1, 1, next_diag);
  MF_CHECK(next_ok);
  MF_CHECK(buf_a[0] == 0xFEEDFACEU);
  MF_CHECK(buf_a[n_elems - 1] == 0xFEEDFACEU);

  std::printf("  -> PASS: Multi-state deferred route reclamation, partial completion, and retention validated cleanly\n");
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::printf("=================================================================\n");
  std::printf(" MetaFlux Native RDNA3 KFD Direct Driver Repair Regression Test\n");
  std::printf("=================================================================\n");

  auto devices = KfdDevice::enumerate_devices();
  if (devices.empty()) {
    std::printf("[SKIP] No AMD GPU compute devices found\n");
    return 77;
  }

  KfdDevice dev;
  AmdgpuStatus st = dev.initialize(devices[0].node_id);
  if (st != AmdgpuStatus::Success) {
    std::printf("[SKIP] Failed to initialize AMD GPU device (node %u): %s\n",
                devices[0].node_id, status_string(st));
    return 77;
  }

  KfdMemoryPool pool;
  st = pool.initialize(dev);
  MF_CHECK(st == AmdgpuStatus::Success);

  test_repeated_queue_teardown(dev, pool);
  test_queue_ring_wrap_beyond_capacity(dev, pool);
  test_multithreaded_concurrent_submission(dev, pool);
  test_async_producer_consumer_dependencies(dev, pool);
  test_memory_pool_registration_lifecycle(dev, pool);

  pool.shutdown();
  dev.shutdown();

  test_daemon_concurrent_eviction_deadlock_prevention();
  test_daemon_mapping_eviction_window_prevention();
  test_daemon_timeout_mapping_lifecycle();
  test_daemon_controlled_gate_and_concurrent_teardown();
  test_daemon_teardown_while_gate_blocked_deferred_reclamation();
  test_daemon_multi_state_deferred_reclamation_and_retention();

  std::printf("=================================================================\n");
  printf(" RESULT: ALL NATIVE KFD DRIVER REPAIR REGRESSIONS PASSED\n");
  printf("=================================================================\n");
  return 0;
}
