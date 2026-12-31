#pragma once
#include "metaflux/compute/engines/amd_rdna3/worker.hpp"
#include "metaflux/hal/gpu/amd_kfd/session.hpp"
namespace metaflux::compute::amd_rdna3 {
class WorkerTestAccess {
  execution::amd_kfd::Session& session;
public:
  explicit WorkerTestAccess(ExecutionRoute& route):session(route.execution_session()) {}
  void set_test_pre_launch_hook(auto hook,void* data=nullptr) { session.set_test_pre_launch_hook(hook,data); }
  void set_test_fence_timeout_override(std::optional<std::chrono::milliseconds> value) { session.set_test_fence_timeout_override(value); }
  void set_test_forced_queue_idx(std::optional<std::size_t> value) { session.set_test_forced_queue_idx(value); }
  void set_test_gate_fence(backend::amdgpu_rdna3_kfd_direct::KfdFence* value) { session.set_test_gate_fence(value); }
  auto& test_pool() { return session.test_pool(); }
  auto test_pinned_cache_size() { return session.test_pinned_cache_size(); }
  auto test_pin_count(void* value) { return session.test_pin_count(value); }
  auto test_pending_timeout_pins_count(std::size_t value) { return session.test_pending_timeout_pins_count(value); }
  auto test_queue_timed_out_in_flight(std::size_t value) { return session.test_queue_timed_out_in_flight(value); }
  auto test_queue_launch_fence(std::size_t value) { return session.test_queue_launch_fence(value); }
  auto test_queue_staging_ptr(std::size_t queue,std::size_t buffer) { return session.test_queue_staging_ptr(queue,buffer); }
  static auto test_deferred_route_count() { return execution::amd_kfd::Session::test_deferred_route_count(); }
  static bool drain_deferred_reclamation() { return execution::amd_kfd::Session::drain_deferred_reclamation(); }
};
inline std::shared_ptr<ExecutionRoute> make_test_route() {
  return std::make_shared<ExecutionRoute>(std::make_shared<execution::amd_kfd::Session>());
}
}
