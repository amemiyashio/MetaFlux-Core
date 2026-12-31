#ifndef METAFLUX_BACKEND_VULKAN_WORKER_HPP
#define METAFLUX_BACKEND_VULKAN_WORKER_HPP

#include "metaflux/contracts/hal/vulkan_program.hpp"
#include "metaflux/contracts/hal/execution.h"
#include "metaflux/contracts/hal/buffer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace metaflux::backend::vulkan {

// One routed compute kernel: the lowered SPIR-V module plus its device-side
// pipelines and per-launch scratch. The type stays Vulkan-opaque so session
// code compiles whether or not the daemon was built with the route.
class VulkanKernelModule final {
public:
  VulkanKernelModule();
  ~VulkanKernelModule();
  VulkanKernelModule(VulkanKernelModule&&) noexcept;
  VulkanKernelModule& operator=(VulkanKernelModule&&) noexcept;
  VulkanKernelModule(const VulkanKernelModule&) = delete;
  VulkanKernelModule& operator=(const VulkanKernelModule&) = delete;

  struct State;

  [[nodiscard]] State* state() noexcept { return state_.get(); }
  [[nodiscard]] const State* state() const noexcept { return state_.get(); }
  [[nodiscard]] std::string_view entry_point() const noexcept;
  [[nodiscard]] bool dispatchable() const noexcept;

private:
  std::shared_ptr<State> state_;
  friend class VulkanExecutionRoute;
};

// One launch buffer view: the daemon-owned host bytes plus the writability
// mark that selects the copy-back set after the device dispatch.
using VulkanLaunchBuffer = mf_buffer_view_v1;

// One eviction-safe BDA descriptor table patch bound to a per-launch slot of
// the route's kEventRingSlots-indexed GPU BDA ring (zero mutation of client
// memory, zero race across concurrent async launches).
struct VulkanBdaTablePatch {
  std::uint32_t binding_index = 0U;
  std::uint32_t byte_offset = 0U;
  std::uint64_t device_address = 0U;
};

// Non-blocking completion ticket returned by VulkanExecutionRoute::submit_async.
struct VulkanAsyncTicket {
  std::uint64_t event_handle = 0U;
  std::uint64_t timeline = 0U;
};

// One dispatch entry for VulkanExecutionRoute::submit_async_batch.
struct VulkanBatchDispatch {
  VulkanKernelModule* module = nullptr;
  std::span<const VulkanLaunchBuffer> buffers{};
  std::uint32_t element_count = 0U;
  std::uint32_t launch_flags = 0U;
  std::uint32_t grid_y = 1U;
  std::uint32_t grid_z = 1U;
};

// Pre-resolved fast-submit payload for immutable direct-buffer + push-constant
// launches, validated by VulkanExecutionRoute::buffer_map_epoch().
struct VulkanPreparedFastDispatch {
  static constexpr std::size_t kMaxBindings = 16U;
  static constexpr std::size_t kMaxPushBytes = 128U;
  struct SsboBinding {
    std::uint64_t vk_buffer = 0U;
    std::uint64_t offset = 0U;
    std::uint64_t range = 0U;
  };
  struct HazardRange {
    std::uint64_t handle = 0U;
    std::uint64_t offset = 0U;
    std::uint64_t size = 0U;
  };
  const void* fast_pipeline = nullptr;
  std::uint64_t buffer_map_epoch = 0U;
  std::uint64_t direct_inc = 0U;
  std::uint64_t staged_inc = 0U;
  std::array<SsboBinding, kMaxBindings> ssbo_bindings{};
  std::array<HazardRange, kMaxBindings> read_hazards{};
  std::array<HazardRange, kMaxBindings> write_hazards{};
  alignas(8) std::array<std::uint8_t, kMaxPushBytes> push_buf{};
  std::uint32_t ssbo_count = 0U;
  std::uint32_t read_hazard_count = 0U;
  std::uint32_t write_hazard_count = 0U;
  std::uint32_t push_size = 0U;
  std::uint32_t grid[3] = {1U, 1U, 1U};
  std::uint32_t flags = 0U;
  bool valid = false;
};

// Owns prepared device work and borrows host views until completion. Runtime
// submits and waits through the neutral backend ABI before requesting copy-back.
class VulkanLaunch final {
public:
  struct State;
  explicit VulkanLaunch(std::unique_ptr<State>);
  ~VulkanLaunch();
  [[nodiscard]] mf_backend_binding_v1 binding() noexcept;
  [[nodiscard]] mf_backend_launch_v1 request() const noexcept;
  [[nodiscard]] mf_backend_event_v1 event() const noexcept;
  [[nodiscard]] bool complete(std::string& diagnostic);
private:
  std::unique_ptr<State> state_;
};

// Independent single-adapter execution owner. Empty shared_ptr when the host
// lacks the route, the environment gate is unset, or no adapter admits the
// lowered target; session code treats absence as the CPU-only mode.
[[nodiscard]] std::shared_ptr<class VulkanExecutionRoute> create_vulkan_execution_route();

class VulkanExecutionRoute final {
public:
  VulkanExecutionRoute();
  ~VulkanExecutionRoute();
  VulkanExecutionRoute(const VulkanExecutionRoute&) = delete;
  VulkanExecutionRoute& operator=(const VulkanExecutionRoute&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] const mf_vulkan_capability_profile_v1& profile() const noexcept;
  [[nodiscard]] const std::array<std::uint32_t, 3>& max_workgroup_count() const noexcept;

  // Lowers one daemon-owned Kernel IR and builds the device pipelines.
  // Returns an empty module when the kernel shape has no verified SPIR-V
  // route; the diagnostic then states why and the caller keeps the CPU path.
  [[nodiscard]] std::unique_ptr<VulkanKernelModule> prepare(const VulkanProgram& program,
                                                            std::string& diagnostic);

  // Allocates a persistently CPU-mapped coherent GPU buffer owned by this route.
  // Launches whose host views fall inside an allocated region bind directly with
  // zero H2D/D2H bounce copies.
  [[nodiscard]] bool allocate_device_buffer(std::uint64_t byte_count, std::uint64_t alignment,
                                            std::uint64_t& out_handle, void*& out_mapped_ptr,
                                            std::uint64_t& out_device_address);
  void free_device_buffer(std::uint64_t handle) noexcept;

  // Imports an existing page-aligned host allocation via VK_EXT_external_memory_host
  // so launches touching [host_ptr, host_ptr + byte_count) bind zero-copy (0 B H2D/D2H).
  [[nodiscard]] bool register_host_buffer(void* host_ptr, std::uint64_t byte_count,
                                          std::uint64_t& out_handle,
                                          std::uint64_t& out_device_address);
  void unregister_host_buffer(std::uint64_t handle) noexcept;
  [[nodiscard]] bool lookup_device_buffer(std::uint64_t handle, void*& out_ptr,
                                          std::uint64_t& out_byte_count) const noexcept;
  [[nodiscard]] std::uint64_t buffer_map_epoch() const noexcept;
  [[nodiscard]] bool lookup_device_buffers_batch(const std::uint64_t* handles, std::size_t count,
                                                 void** out_ptrs, std::uint64_t* out_byte_counts,
                                                 std::uint64_t* out_epoch = nullptr) const noexcept;
  [[nodiscard]] std::uint64_t direct_binding_count() const noexcept;
  [[nodiscard]] std::uint64_t staged_copy_count() const noexcept;

  // Non-blocking multi-in-flight async dispatch API (batches multiple dispatches
  // into one UniQueue command buffer until flush_async / wait_ticket / synchronize).
  [[nodiscard]] bool submit_async(VulkanKernelModule& module,
                                  std::span<const VulkanLaunchBuffer> buffers,
                                  std::uint32_t element_count, std::uint32_t launch_flags,
                                  VulkanAsyncTicket& out_ticket, std::string& diagnostic,
                                  std::uint32_t grid_y = 1U, std::uint32_t grid_z = 1U);
  // Pre-resolves a direct-buffer + push-constant launch once so repeated hits skip
  // per-argument buffer-map lookup and SSBO/hazard/push-constant packing.
  [[nodiscard]] bool prepare_fast_dispatch(VulkanKernelModule& module,
                                           std::span<const VulkanLaunchBuffer> buffers,
                                           std::uint32_t element_count, std::uint32_t launch_flags,
                                           VulkanPreparedFastDispatch& out_prepared,
                                           std::uint32_t grid_y = 1U,
                                           std::uint32_t grid_z = 1U) noexcept;
  [[nodiscard]] bool submit_prepared_async(const VulkanPreparedFastDispatch& prepared,
                                           VulkanAsyncTicket& out_ticket,
                                           bool flush_now = false) noexcept;
  void poll_and_preopen_next_slot() noexcept;
  // Lock-amortized multi-dispatch batch submit: acquires launch_mutex and UniQueue
  // mutex once across consecutive ready dispatches.
  [[nodiscard]] bool submit_async_batch(std::span<const VulkanBatchDispatch> dispatches,
                                        std::span<VulkanAsyncTicket> out_tickets,
                                        std::string& diagnostic);
  // Scoped thread-owned lock-amortized batching for back-to-back submit_async calls
  // from the same thread (strictly ended before flush/poll/wait/synchronize).
  void begin_submit_batch() noexcept;
  void end_submit_batch() noexcept;
  [[nodiscard]] static void* begin_active_thread_batch() noexcept;
  static void end_active_thread_batch(void* token) noexcept;
  [[nodiscard]] bool submit_async_with_bda_table(VulkanKernelModule& module,
                                                 std::span<const VulkanLaunchBuffer> buffers,
                                                 std::uint32_t element_count,
                                                 std::uint32_t launch_flags,
                                                 std::span<const VulkanBdaTablePatch> bda_patches,
                                                 VulkanAsyncTicket& out_ticket,
                                                 std::string& diagnostic,
                                                 std::uint32_t grid_y = 1U,
                                                 std::uint32_t grid_z = 1U);
  [[nodiscard]] bool flush_async(std::string& diagnostic);
  [[nodiscard]] const std::uint32_t* host_fence_ptr() const noexcept;
  [[nodiscard]] static bool fast_ticket_timeline_u32(std::uint64_t ticket_handle,
                                                     std::uint32_t& out_tl32) noexcept;
  [[nodiscard]] bool poll_ticket(const VulkanAsyncTicket& ticket,
                                 bool& out_complete) const noexcept;
  [[nodiscard]] bool wait_ticket(const VulkanAsyncTicket& ticket,
                                 std::uint64_t timeout_ns) noexcept;
  [[nodiscard]] bool synchronize(std::uint64_t timeout_ns = UINT64_C(10000000000)) noexcept;

  // Uploads buffers and records work; submission and waiting belong to runtime.
  [[nodiscard]] std::unique_ptr<VulkanLaunch> prepare_launch(VulkanKernelModule& module,
                            std::span<const VulkanLaunchBuffer> buffers,
                            std::uint32_t element_count, std::string& diagnostic,
                            std::uint32_t grid_y = 1U, std::uint32_t grid_z = 1U);

private:
  struct State;
  std::shared_ptr<State> state_;

  friend class VulkanLaunch;
  friend std::shared_ptr<VulkanExecutionRoute> create_vulkan_execution_route();
};

} // namespace metaflux::backend::vulkan

#endif
