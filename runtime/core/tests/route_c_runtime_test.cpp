#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/runtime/live_profiler.hpp"
#include "metaflux/runtime/resilient_comm.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <thread>
#include <vector>

namespace {

void test_live_profiler_capture_and_cancellation() {
  using namespace metaflux::runtime;
  LiveProfileController ctrl;

  // 1. Hot-path idle state must be lock-free and inactive.
  assert(ctrl.state() == LiveProfileController::SlotState::Idle);
  assert(!ctrl.is_armed_or_active());
  assert(!ctrl.on_step_begin(0U));

  // 2. CAS timeout-vs-pickup cancellation: no inference thread stepping -> zero zombie capture!
  const auto tmp_dir =
      std::filesystem::temp_directory_path() / "metaflux_route_c_live_profiler_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  const auto cancelled_path = tmp_dir / "should_not_exist.json";
  {
    LiveProfileRequest req{};
    req.capture_steps = 2U;
    req.output_json_path = cancelled_path;
    req.pickup_timeout = std::chrono::milliseconds(15);
    req.completion_timeout = std::chrono::milliseconds(200);
    const auto res = ctrl.request_capture(req);
    assert(res == LiveProfileResult::PickupTimedOut);
    assert(ctrl.cancelled_pickups() == 1U);
    assert(ctrl.state() == LiveProfileController::SlotState::Idle);
    assert(!ctrl.on_step_begin(1U)); // Prove ZERO zombie capture after cancellation!
    assert(!std::filesystem::exists(cancelled_path));
  }

  // 3. Concurrent out-of-band capture + busy rejection + offloaded Chrome/Perfetto JSON export.
  const auto trace_path = tmp_dir / "gpu_trace.json";
  std::atomic<bool> stop_engine{false};
  std::atomic<std::uint64_t> active_steps{0U};
  std::thread engine_thread([&]() {
    std::uint64_t step = 0U;
    while (!stop_engine.load(std::memory_order_acquire)) {
      if (ctrl.on_step_begin(step)) {
        ctrl.record_span("ggml_flash_attn_gqa128", "gpu_vk_hw", 1000U + step * 100U, 12U, 1U, 0U);
        ctrl.record_span("step_decode", "host", 1000U + step * 100U, 45U, 0U, 1U);
        active_steps.fetch_add(1U, std::memory_order_relaxed);
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
        ctrl.on_step_end();
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      ++step;
    }
  });

  LiveProfileRequest req{};
  req.capture_steps = 3U;
  req.output_json_path = trace_path;
  req.pickup_timeout = std::chrono::milliseconds(500);
  req.completion_timeout = std::chrono::milliseconds(3000);

  auto f1 = std::async(std::launch::async, [&]() { return ctrl.request_capture(req); });
  // Wait briefly until slot is no longer Idle and verify a concurrent 2nd caller gets Busy!
  for (int tries = 0; tries < 200; ++tries) {
    if (ctrl.state() != LiveProfileController::SlotState::Idle) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  const auto busy_res = ctrl.request_capture(req);
  const auto res1 = f1.get();
  stop_engine.store(true, std::memory_order_release);
  engine_thread.join();

  assert(res1 == LiveProfileResult::Completed);
  assert(busy_res == LiveProfileResult::Busy || busy_res == LiveProfileResult::Completed);
  assert(active_steps.load() >= 3U);
  assert(ctrl.completed_captures() >= 1U);
  assert(ctrl.state() == LiveProfileController::SlotState::Idle);

  // Verify offloaded Chrome Trace Event JSON content.
  std::ifstream in(trace_path);
  assert(in.is_open());
  std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  assert(content.find("{\"traceEvents\":[") == 0U);
  assert(content.find("ggml_flash_attn_gqa128") != std::string::npos);
  assert(content.find("\"ph\":\"X\"") != std::string::npos);
  std::filesystem::remove_all(tmp_dir, ec);
  std::printf("[PASS] LiveProfileController (lock-free Idle, CAS cancel zero-zombie, Chrome JSON export)\n");
}

void test_resilient_comm_and_two_phase_allocator() {
  using namespace metaflux::runtime;

  // 1. TwoPhaseBufferAllocator: deterministic offset planning + single-slab materialization
  TwoPhaseBufferAllocator alloc;
  const std::uint32_t id_a = alloc.allocate(100U, 256U, "q_buf");
  const std::uint32_t id_b = alloc.allocate(512U, 4096U, "kv_slab");
  const std::uint32_t id_c = alloc.allocate(64U, 64U, "sync_word");
  assert(id_a == 0U && id_b == 1U && id_c == 2U);
  assert(!alloc.is_materialized());
  assert(!alloc.resolve_va(id_a).has_value());
  assert(alloc.total_bytes() == 4096U + 512U + 64U);

  constexpr std::uint64_t kSlabBase = UINT64_C(0x7000'0000'0000);
  alloc.materialize(kSlabBase);
  assert(alloc.is_materialized());
  assert(alloc.resolve_va(id_a) == kSlabBase);
  assert(alloc.resolve_va(id_b) == kSlabBase + 4096U);
  assert(alloc.resolve_va(id_c) == kSlabBase + 4096U + 512U);
  assert(alloc.allocate(64U, 64U, "late_reject") == UINT32_MAX);

  // 2. ResilientSymmetricBucket: standby takeover, non-collective invalidate, fixed local VA
  constexpr std::uint64_t kLocalVa = UINT64_C(0x1000'0000);
  ResilientSymmetricBucket bucket(/*local_rank=*/0U, kLocalVa, /*slab_bytes=*/64U * 1024U,
                                  /*standby_slots=*/2U);
  assert(bucket.register_peer(1U, UINT64_C(0x2000'0000), false));
  assert(bucket.register_peer(2U, UINT64_C(0x3000'0000), false));
  assert(bucket.register_peer(3U, UINT64_C(0x4000'0000), false));
  assert(bucket.register_peer(4U, UINT64_C(0x5000'0000), true)); // standby 0
  assert(bucket.register_peer(5U, UINT64_C(0x6000'0000), true)); // standby 1
  assert(!bucket.register_peer(6U, UINT64_C(0x7000'0000), true)); // exceeds standby_capacity
  assert(bucket.active_peer_count() == 4U);
  assert(bucket.standby_available_count() == 2U);
  assert(bucket.error_status() == 0U);

  // Non-collective failure isolation of dead peer 2: zero barrier, raises error side-channel!
  assert(!bucket.invalidate(0U)); // cannot invalidate self
  assert(bucket.invalidate(2U, 42U));
  assert(bucket.error_status() == 42U);
  assert(bucket.active_peer_count() == 3U);

  // Reject any reconfiguration that attempts to include dead peer 2
  const std::vector<std::uint32_t> bad_group = {0U, 1U, 2U, 3U};
  assert(!bucket.reconfigure(bad_group));

  // Address-preserving standby takeover promoting standby peer 4 -> local_base_va NEVER changes!
  const std::vector<std::uint32_t> good_group = {0U, 1U, 3U, 4U};
  std::vector<std::uint64_t> active_vas;
  assert(bucket.reconfigure(good_group, &active_vas));
  assert(bucket.local_base_va() == kLocalVa);
  assert(bucket.membership_epoch() == 2U);
  assert(bucket.error_status() == 0U);
  assert(bucket.active_peer_count() == 4U);
  assert(bucket.standby_available_count() == 1U);
  assert(active_vas.size() == 4U && active_vas[0] == kLocalVa &&
         active_vas[3] == UINT64_C(0x5000'0000));

  // Bit-packed sync counter [31:24]=arrivals | [23:0]=payload24
  const std::uint32_t w = ResilientSymmetricBucket::pack_sync_delta(4U, 0x001234U);
  assert(ResilientSymmetricBucket::unpack_sync_arrivals(w) == 4U);
  assert(ResilientSymmetricBucket::unpack_sync_payload(w) == 0x001234U);
  std::printf("[PASS] ResilientSymmetricBucket & TwoPhaseBufferAllocator (standby takeover + fixed VA)\n");
}

} // namespace

int main() {
  test_live_profiler_capture_and_cancellation();
  test_resilient_comm_and_two_phase_allocator();
  return 0;
}
