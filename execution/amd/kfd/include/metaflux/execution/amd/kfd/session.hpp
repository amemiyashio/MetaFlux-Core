#ifndef METAFLUX_EXECUTION_AMD_KFD_SESSION_HPP
#define METAFLUX_EXECUTION_AMD_KFD_SESSION_HPP
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/kernel.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/fence.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/memory.hpp"
#include "metaflux/backend/execution.h"
#include <chrono>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>
namespace metaflux::execution::amd_kfd {
namespace native = metaflux::backend::amdgpu_rdna3_kfd_direct;
struct Buffer {
  std::byte* bytes = nullptr;
  std::size_t size_bytes = 0;
  bool writable = false;
  std::uint64_t gpu_va = 0;
};
// The caller chooses mathematical representation and reuse policy. Execution
// owns registrations, staging allocations and their completion-bound lifetime.
struct Placement {
  std::size_t minimum_bytes = 0;
  bool allow_pin = true;
  bool prefer_local = false;
  void (*encode_shared)(std::byte*, const std::byte*, std::size_t) = nullptr;
  void (*decode_shared)(std::byte*, const std::byte*, std::size_t) = nullptr;
  std::size_t decoded_bytes = 0;
};
class Launch final {
public:
  struct Impl;
  ~Launch();
  Launch(const Launch&) = delete;
  Launch& operator=(const Launch&) = delete;
  [[nodiscard]] std::span<const std::uint64_t> addresses() const noexcept;
  [[nodiscard]] mf_backend_binding_v1 binding() noexcept;
  [[nodiscard]] bool complete(std::string&);
private:
  friend class Session;
  Launch();
  std::unique_ptr<Impl> impl_;
};
class Session final {
public:
  struct State;
  using PreLaunchHook = void (*)(void*);
  Session();
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] bool device_valid() const noexcept;
  [[nodiscard]] std::uint64_t generation() const noexcept;
  [[nodiscard]] native::AmdgpuStatus load(std::shared_ptr<native::KfdKernel>&, const void*, std::size_t, std::string_view);
  [[nodiscard]] std::unique_ptr<Launch> begin(std::span<const Buffer>,
      std::span<const Placement>, std::string&);
  void set_test_pre_launch_hook(PreLaunchHook, void* = nullptr) noexcept;
  void set_test_fence_timeout_override(std::optional<std::chrono::milliseconds>) noexcept;
  void set_test_forced_queue_idx(std::optional<std::size_t>) noexcept;
  void set_test_gate_fence(native::KfdFence*) noexcept;
  [[nodiscard]] native::KfdMemoryPool& test_pool() noexcept;
  [[nodiscard]] std::size_t test_pinned_cache_size() const noexcept;
  [[nodiscard]] std::uint32_t test_pin_count(void*) const noexcept;
  [[nodiscard]] std::size_t test_pending_timeout_pins_count(std::size_t) const noexcept;
  [[nodiscard]] bool test_queue_timed_out_in_flight(std::size_t) const noexcept;
  [[nodiscard]] native::KfdFence* test_queue_launch_fence(std::size_t) noexcept;
  [[nodiscard]] void* test_queue_staging_ptr(std::size_t, std::size_t) noexcept;
  [[nodiscard]] static std::size_t test_deferred_route_count() noexcept;
  [[nodiscard]] static bool drain_deferred_reclamation() noexcept;
private:
  std::unique_ptr<State> state_;
};
} // namespace metaflux::execution::amd_kfd
#endif
