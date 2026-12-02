#include "metaflux/execution/amd/kfd/lifetime.h"
#include "hsa_api.hpp"
#include "metaflux/execution/amd/kfd/session.hpp"
#include "metaflux/backend/amdgpu_rdna3_kfd_direct/queue.hpp"
#include <hsa/hsa_ext_amd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
namespace metaflux::execution::amd_kfd {
namespace backend = metaflux::backend;
struct PinnedBufferEntry final {
  void* host_ptr = nullptr;
  std::size_t size_bytes = 0;
  std::uint64_t gpu_va = 0;
  std::uint32_t pin_count = 0;
};

struct QueueSlot final {
  std::unique_ptr<backend::amdgpu_rdna3_kfd_direct::KfdQueue> queue;
  std::unique_ptr<backend::amdgpu_rdna3_kfd_direct::KfdFence> launch_fence;
  std::vector<std::shared_ptr<backend::amdgpu_rdna3_kfd_direct::KfdBuffer>> staging_buffers;
  std::vector<bool> staging_local;  // staging_buffers[i] is carveout-backed
  std::vector<std::vector<void*>> pending_timeout_pins;
  std::vector<std::shared_ptr<native::KfdKernel>> inflight_kernels;
  bool timed_out_in_flight = false;
  std::mutex mutex;
};

struct Session::State final {
  static constexpr std::size_t QUEUE_POOL_SIZE = 4;
  static constexpr std::size_t MAX_PINNED_CACHE_ENTRIES = 64;

  std::shared_ptr<native::KfdDevice> device=std::make_shared<native::KfdDevice>();
  std::mutex module_mutex;
  std::unordered_map<mf_backend_module_v1,std::weak_ptr<native::KfdKernel>> modules;
  std::unique_ptr<backend::amdgpu_rdna3_kfd_direct::KfdMemoryPool> pool;
  std::array<QueueSlot, QUEUE_POOL_SIZE> queues;
  std::atomic<std::size_t> round_robin_counter{0};
  std::atomic<std::size_t> preferred_queue_idx{0};

  std::mutex pinned_cache_mutex;
  std::unordered_map<void*, PinnedBufferEntry> pinned_cache;
  std::unordered_map<void*, std::size_t> unpinnable_cache;

  PreLaunchHook pre_launch_hook = nullptr;
  void* pre_launch_hook_user_data = nullptr;

  std::optional<std::chrono::milliseconds> test_fence_timeout_override;
  std::optional<std::size_t> test_forced_queue_idx;
  backend::amdgpu_rdna3_kfd_direct::KfdFence* test_gate_fence = nullptr;

  std::uint64_t generation = 0;
  bool initialized = false;
};

static void drain_pending_timeout_pins_locked(
    Session::State* state, QueueSlot& slot, bool force) {
  // Kernargs, staging, and pinned mappings remain valid until verified device completion.
  // Never unpin if launch fence is still non-zero.
  const bool fence_drained = mf_kfd_completion_verified(1,slot.launch_fence!=nullptr,
      slot.launch_fence ? slot.launch_fence->read_value() : 1);
  if (fence_drained || (force && slot.launch_fence == nullptr)) {
    std::lock_guard<std::mutex> pin_lock(state->pinned_cache_mutex);
    for (const auto& ptrs : slot.pending_timeout_pins) {
      for (void* ptr : ptrs) {
        auto it = state->pinned_cache.find(ptr);
        if (it != state->pinned_cache.end() && it->second.pin_count > 0) {
          it->second.pin_count--;
        }
      }
    }
    slot.pending_timeout_pins.clear();
    slot.inflight_kernels.clear();
  }
}

template <typename T, std::size_t InlineCap>
struct SmallVec final {
  std::array<T, InlineCap> inline_buf{};
  std::size_t count = 0;
  std::vector<T> heap_buf;

  bool using_heap() const noexcept { return !heap_buf.empty(); }
  std::size_t size() const noexcept { return using_heap() ? heap_buf.size() : count; }
  bool empty() const noexcept { return size() == 0; }
  T* data() noexcept { return using_heap() ? heap_buf.data() : inline_buf.data(); }
  const T* data() const noexcept { return using_heap() ? heap_buf.data() : inline_buf.data(); }
  T& operator[](std::size_t i) noexcept { return data()[i]; }
  const T& operator[](std::size_t i) const noexcept { return data()[i]; }
  std::span<const T> span() const noexcept { return {data(), size()}; }

  void assign(std::span<const T> src) {
    heap_buf.clear();
    if (src.size() <= InlineCap) {
      for (std::size_t i = 0; i < src.size(); ++i) inline_buf[i] = src[i];
      count = src.size();
    } else {
      count = 0;
      heap_buf.assign(src.begin(), src.end());
    }
  }

  void resize_zero(std::size_t n) {
    heap_buf.clear();
    if (n <= InlineCap) {
      for (std::size_t i = 0; i < n; ++i) inline_buf[i] = T{};
      count = n;
    } else {
      count = 0;
      heap_buf.assign(n, T{});
    }
  }

  void push_back(const T& value) {
    if (using_heap()) {
      heap_buf.push_back(value);
    } else if (count < InlineCap) {
      inline_buf[count++] = value;
    } else {
      heap_buf.reserve(InlineCap * 2U);
      heap_buf.assign(inline_buf.begin(), inline_buf.begin() + count);
      count = 0;
      heap_buf.push_back(value);
    }
  }

  std::vector<T> to_vector() {
    if (using_heap()) {
      return std::move(heap_buf);
    }
    std::vector<T> out(inline_buf.begin(), inline_buf.begin() + count);
    count = 0;
    return out;
  }
};

struct PinScopeGuard final {
  Session::State* state = nullptr;
  SmallVec<void*, 8> pinned_ptrs;
  bool active = true;

  void dismiss() noexcept { active = false; }

  ~PinScopeGuard() {
    if (active && state != nullptr && !pinned_ptrs.empty()) {
      std::lock_guard<std::mutex> lock(state->pinned_cache_mutex);
      for (std::size_t i = 0; i < pinned_ptrs.size(); ++i) {
        auto it = state->pinned_cache.find(pinned_ptrs[i]);
        if (it != state->pinned_cache.end() && it->second.pin_count > 0) {
          it->second.pin_count--;
        }
      }
    }
  }
};

namespace {
std::mutex g_deferred_mutex;
std::vector<std::unique_ptr<Session::State>> g_deferred_states;
}

std::size_t Session::test_deferred_route_count() noexcept {
  std::lock_guard<std::mutex> lock(g_deferred_mutex);
  return g_deferred_states.size();
}

bool Session::drain_deferred_reclamation() noexcept {
  std::lock_guard<std::mutex> lock(g_deferred_mutex);
  for (auto it = g_deferred_states.begin(); it != g_deferred_states.end();) {
    auto& def_state = *it;
    bool all_drained = true;
    for (std::size_t i = 0; i < State::QUEUE_POOL_SIZE; ++i) {
      if (def_state->queues[i].launch_fence) {
        if (def_state->queues[i].launch_fence->read_value() != 0) {
          all_drained = false;
          break;
        }
      }
    }
    if (all_drained) {
      auto state_to_drain = std::move(*it);
      it = g_deferred_states.erase(it);

      for (std::size_t i = 0; i < State::QUEUE_POOL_SIZE; ++i) {
        if (state_to_drain->queues[i].queue) {
          state_to_drain->queues[i].queue->shutdown();
        }
        drain_pending_timeout_pins_locked(state_to_drain.get(), state_to_drain->queues[i], false);
        state_to_drain->queues[i].launch_fence.reset();
        state_to_drain->queues[i].staging_buffers.clear();
      }
      {
        std::lock_guard<std::mutex> pin_lock(state_to_drain->pinned_cache_mutex);
        for (auto& [ptr, entry] : state_to_drain->pinned_cache) {
          if (entry.host_ptr != nullptr &&
              backend::amdgpu_rdna3_kfd_direct::hsa_dispatch().amd_memory_unlock != nullptr) {
            backend::amdgpu_rdna3_kfd_direct::hsa_dispatch().amd_memory_unlock(entry.host_ptr);
          }
        }
        state_to_drain->pinned_cache.clear();
      }
      if (state_to_drain->pool) {
        state_to_drain->pool->shutdown();
      }

    } else {
      ++it;
    }
  }
  return g_deferred_states.empty();
}

Session::Session() : state_(std::make_unique<State>()) {
  static std::atomic<std::uint64_t> next_generation{1};
  state_->generation=next_generation.fetch_add(1,std::memory_order_relaxed);
  (void)drain_deferred_reclamation();
  if (state_->device->initialize() != backend::amdgpu_rdna3_kfd_direct::AmdgpuStatus::Success) {
    return;
  }
  state_->pool = std::make_unique<backend::amdgpu_rdna3_kfd_direct::KfdMemoryPool>();
  if (state_->pool->initialize(*state_->device) != backend::amdgpu_rdna3_kfd_direct::AmdgpuStatus::Success) {
    return;
  }

  for (std::size_t i = 0; i < State::QUEUE_POOL_SIZE; ++i) {
    state_->queues[i].queue = std::make_unique<backend::amdgpu_rdna3_kfd_direct::KfdQueue>();
    if (state_->queues[i].queue->initialize(*state_->device, *state_->pool) !=
        backend::amdgpu_rdna3_kfd_direct::AmdgpuStatus::Success) {
      return;
    }
    state_->queues[i].launch_fence =
        std::make_unique<backend::amdgpu_rdna3_kfd_direct::KfdFence>(*state_->pool);
    state_->queues[i].launch_fence->reset(0);
  }
  state_->initialized = true;
}

Session::~Session() {
  if (state_ != nullptr) {
    bool has_inflight_work = false;
    for (std::size_t i = 0; i < State::QUEUE_POOL_SIZE; ++i) {
      std::lock_guard<std::mutex> q_lock(state_->queues[i].mutex);
      if (state_->queues[i].timed_out_in_flight ||
          (state_->queues[i].launch_fence && state_->queues[i].launch_fence->read_value() != 0)) {
        if (state_->queues[i].launch_fence) {
          (void)state_->queues[i].launch_fence->wait_equal(0, std::chrono::milliseconds(20));
        }
        if (state_->queues[i].launch_fence && state_->queues[i].launch_fence->read_value() != 0) {
          has_inflight_work = true;
          break;
        }
      }
    }

    if (has_inflight_work) {
      std::fprintf(stderr,
          "Session destructor: active GPU gate / non-zero fence detected; "
          "deferring destruction of route state to prevent premature reclamation\n");
      std::lock_guard<std::mutex> def_lock(g_deferred_mutex);
      g_deferred_states.push_back(std::move(state_));
      return;
    }

    // Quiescent teardown: shutdown queues and reclaim memory safely
    for (std::size_t i = 0; i < State::QUEUE_POOL_SIZE; ++i) {
      std::lock_guard<std::mutex> q_lock(state_->queues[i].mutex);
      if (state_->queues[i].queue) {
        state_->queues[i].queue->shutdown();
      }
      drain_pending_timeout_pins_locked(state_.get(), state_->queues[i], false);
      state_->queues[i].launch_fence.reset();
      state_->queues[i].staging_buffers.clear();
    }

    std::lock_guard<std::mutex> pin_lock(state_->pinned_cache_mutex);
    for (auto& [ptr, entry] : state_->pinned_cache) {
      if (entry.host_ptr != nullptr &&
          backend::amdgpu_rdna3_kfd_direct::hsa_dispatch().amd_memory_unlock != nullptr) {
        backend::amdgpu_rdna3_kfd_direct::hsa_dispatch().amd_memory_unlock(entry.host_ptr);
      }
    }
    state_->pinned_cache.clear();

    if (state_->pool) {
      state_->pool->shutdown();
    }

  }
}

bool Session::ready() const noexcept {
  return state_ != nullptr && state_->initialized && state_->device->is_valid() &&
         state_->queues[0].queue != nullptr && state_->queues[0].queue->is_valid();
}

void Session::set_test_pre_launch_hook(PreLaunchHook hook, void* user_data) noexcept {
  if (state_) {
    state_->pre_launch_hook = hook;
    state_->pre_launch_hook_user_data = user_data;
  }
}

void Session::set_test_fence_timeout_override(
    std::optional<std::chrono::milliseconds> timeout) noexcept {
  if (state_) {
    state_->test_fence_timeout_override = timeout;
  }
}

void Session::set_test_forced_queue_idx(
    std::optional<std::size_t> queue_idx) noexcept {
  if (state_) {
    state_->test_forced_queue_idx = queue_idx;
  }
}

void Session::set_test_gate_fence(
    backend::amdgpu_rdna3_kfd_direct::KfdFence* fence) noexcept {
  if (state_) {
    state_->test_gate_fence = fence;
  }
}

backend::amdgpu_rdna3_kfd_direct::KfdMemoryPool& Session::test_pool() noexcept {
  return *state_->pool;
}

std::size_t Session::test_pinned_cache_size() const noexcept {
  if (!state_) return 0;
  std::lock_guard<std::mutex> lock(state_->pinned_cache_mutex);
  return state_->pinned_cache.size();
}

std::uint32_t Session::test_pin_count(void* host_ptr) const noexcept {
  if (!state_) return 0;
  std::lock_guard<std::mutex> lock(state_->pinned_cache_mutex);
  auto it = state_->pinned_cache.find(host_ptr);
  return it != state_->pinned_cache.end() ? it->second.pin_count : 0U;
}

std::size_t Session::test_pending_timeout_pins_count(std::size_t queue_idx) const noexcept {
  if (!state_ || queue_idx >= State::QUEUE_POOL_SIZE) return 0;
  std::lock_guard<std::mutex> lock(state_->queues[queue_idx].mutex);
  return state_->queues[queue_idx].pending_timeout_pins.size();
}

bool Session::test_queue_timed_out_in_flight(std::size_t queue_idx) const noexcept {
  if (!state_ || queue_idx >= State::QUEUE_POOL_SIZE) return false;
  std::lock_guard<std::mutex> lock(state_->queues[queue_idx].mutex);
  return state_->queues[queue_idx].timed_out_in_flight;
}

backend::amdgpu_rdna3_kfd_direct::KfdFence*
Session::test_queue_launch_fence(std::size_t queue_idx) noexcept {
  if (!state_ || queue_idx >= State::QUEUE_POOL_SIZE) return nullptr;
  std::lock_guard<std::mutex> lock(state_->queues[queue_idx].mutex);
  return state_->queues[queue_idx].launch_fence.get();
}

void* Session::test_queue_staging_ptr(
    std::size_t queue_idx, std::size_t buffer_idx) noexcept {
  if (!state_ || queue_idx >= State::QUEUE_POOL_SIZE) return nullptr;
  auto& slot = state_->queues[queue_idx];
  std::lock_guard<std::mutex> lock(slot.mutex);
  if (buffer_idx >= slot.staging_buffers.size() || slot.staging_buffers[buffer_idx] == nullptr) {
    if (state_->pool != nullptr) {
      if (slot.staging_buffers.size() <= buffer_idx) {
        slot.staging_buffers.resize(buffer_idx + 1);
        slot.staging_local.resize(buffer_idx + 1, false);
      }
      slot.staging_buffers[buffer_idx] = state_->pool->allocate_shared_host(4096);
    }
  }
  return (buffer_idx < slot.staging_buffers.size() && slot.staging_buffers[buffer_idx] != nullptr)
      ? slot.staging_buffers[buffer_idx]->cpu_ptr()
      : nullptr;
}


bool Session::device_valid() const noexcept { return state_ && state_->device->is_valid(); }
std::uint64_t Session::generation() const noexcept { return ready() ? state_->generation : 0; }
native::AmdgpuStatus Session::load(std::shared_ptr<native::KfdKernel>& kernel,const void* bytes,
    std::size_t size,std::string_view symbol) {
  if (!ready()) return native::AmdgpuStatus::ErrorInvalidArg;
  // The artifact retains HSA initialization even when its originating route
  // has retired. Queue ownership below retains it through actual completion.
  const auto device=state_->device;
  auto loaded=std::shared_ptr<native::KfdKernel>(new native::KfdKernel(),
      [device](native::KfdKernel* value) { delete value; });
  const auto status=loaded->load_from_memory(*device,bytes,size,symbol);
  if (status!=native::AmdgpuStatus::Success) return status;
  std::lock_guard<std::mutex> lock(state_->module_mutex);
  for (auto it=state_->modules.begin();it!=state_->modules.end();) {
    if (it->second.expired()) it=state_->modules.erase(it);else ++it;
  }
  state_->modules[reinterpret_cast<std::uintptr_t>(loaded.get())]=loaded;
  kernel=std::move(loaded);
  return native::AmdgpuStatus::Success;
}
struct Launch::Impl {
  Session::State* owner;
  static std::uint64_t current_generation(mf_backend_instance_v1 instance) {
    auto* state=reinterpret_cast<Impl*>(instance);
    return state && mf_kfd_owner_admits(state->owner->generation,state->owner->generation,
        state->owner->initialized,0,0) ? state->owner->generation : 0;
  }
  static mf_backend_status_v1 submit_api(mf_backend_instance_v1 instance,
      mf_backend_queue_v1 queue,const mf_backend_launch_v1* request,mf_backend_event_v1 event) {
    auto* state=reinterpret_cast<Impl*>(instance);
    if (!state || !state->slot || queue!=1 || !request || event!=1)
      return MF_BACKEND_INVALID_ARGUMENT;
    std::shared_ptr<native::KfdKernel> module;
    {
      std::lock_guard<std::mutex> lock(state->owner->module_mutex);
      const auto found=state->owner->modules.find(request->module);
      if (found==state->owner->modules.end()) return MF_BACKEND_INVALID_ARGUMENT;
      module=found->second.lock();
    }
    if (!module || module->kernel_object()!=request->kernel_id) return MF_BACKEND_INVALID_ARGUMENT;
    const auto allocation=state->owner->pool->allocate_kernarg_raw(
        request->argument_size ? static_cast<std::size_t>(request->argument_size) : 16U);
    if (!allocation.is_valid()) return MF_BACKEND_OUT_OF_MEMORY;
    if (request->argument_size) std::memcpy(allocation.cpu_ptr,request->argument_bytes,
                                          static_cast<std::size_t>(request->argument_size));
    const bool completion=(request->flags & MF_BACKEND_LAUNCH_NO_COMPLETION)==0;
    const auto ticket=state->slot->queue->submit_kernel(request->kernel_id,allocation.gpu_va,
        request->grid[0],request->grid[1],request->grid[2],
        static_cast<std::uint16_t>(request->block[0]),static_cast<std::uint16_t>(request->block[1]),
        static_cast<std::uint16_t>(request->block[2]),
        completion ? state->slot->launch_fence.get() : nullptr,request->dynamic_shared_bytes,
        (request->flags & MF_BACKEND_LAUNCH_AGENT_COHERENCE) ? native::AqlCoherenceScope::Agent : native::AqlCoherenceScope::System,
        (request->flags & MF_BACKEND_LAUNCH_DEFER_DOORBELL)==0,
        (request->flags & MF_BACKEND_LAUNCH_NO_BARRIER)==0);
    if (!ticket) return MF_BACKEND_BUSY;
    state->slot->inflight_kernels.push_back(std::move(module));
    state->submitted=true;state->completion_submitted|=completion;
    return MF_BACKEND_SUCCESS;
  }
  static mf_backend_status_v1 wait_api(mf_backend_instance_v1 instance,
      mf_backend_event_v1 event,std::uint64_t timeout_ns) {
    auto* state=reinterpret_cast<Impl*>(instance);
    if (!state || event!=1 || !state->submitted || !state->completion_submitted)
      return MF_BACKEND_INVALID_ARGUMENT;
    const auto duration=std::chrono::milliseconds(timeout_ns/1000000U);
    const auto timeout=state->owner->test_fence_timeout_override.value_or(duration);
    return state->slot->launch_fence->wait_equal(0,timeout) ? MF_BACKEND_SUCCESS : MF_BACKEND_TIMEOUT;
  }
  PinScopeGuard pins;
  std::unique_lock<std::mutex> queue_lock;
  QueueSlot* slot = nullptr;
  SmallVec<Buffer, 8> buffers;
  SmallVec<Placement, 8> placements;
  SmallVec<std::uint64_t, 8> addresses;
  bool submitted = false;
  bool completion_submitted = false;
  bool completed = false;
  explicit Impl(Session::State* state) : owner(state), pins{state, {}, true} {}
  void retain() {
    if (!pins.pinned_ptrs.empty()) slot->pending_timeout_pins.push_back(pins.pinned_ptrs.to_vector());
    pins.dismiss();
    slot->timed_out_in_flight = true;
  }
};
Launch::Launch() = default;
Launch::~Launch() {
  if (!impl_ || !impl_->slot) return;
  auto& state=*impl_;
  if (!state.submitted) { state.slot->launch_fence->reset(0); return; }
  if (!state.completed) {
    // A failed second packet must still leave a completion on the first.
    // Retain every mapping and staging allocation until that completion drains.
    if (!state.completion_submitted) {
      const auto completion=state.slot->queue->submit_barrier(state.slot->launch_fence.get());
      state.completion_submitted=completion!=0;
      state.slot->queue->flush_doorbell();
    }
    state.retain();
  }
}
std::span<const std::uint64_t> Launch::addresses() const noexcept { return impl_->addresses.span(); }
mf_backend_binding_v1 Launch::binding() noexcept {
  static const mf_backend_api_v1 api=[] {
    mf_backend_api_v1 table{};
    table.header={MF_BACKEND_ABI_VERSION_1,sizeof(table),MF_BACKEND_CAP_LAUNCH|MF_BACKEND_CAP_EVENTS,nullptr};
    table.submit=&Impl::submit_api;table.wait_event=&Impl::wait_api;
    return table;
  }();
  return {sizeof(mf_backend_binding_v1),MF_BACKEND_TARGET_AMD_RDNA3,&api,
      reinterpret_cast<std::uintptr_t>(impl_.get()),1,1,impl_->owner->generation,&Impl::current_generation};
}
bool Launch::complete(std::string& diagnostic) {
  if (!mf_kfd_completion_verified(impl_->submitted,impl_->completion_submitted,
      impl_->slot->launch_fence->read_value())) {
    diagnostic="kfd: output requested before verified completion";return false;
  }
  impl_->completed=true;
  impl_->slot->inflight_kernels.clear();
  for (std::size_t i=0;i<impl_->buffers.size();++i) {
    const auto& buffer=impl_->buffers[i];
    const auto& staged=impl_->slot->staging_buffers[i];
    if (!buffer.writable || !buffer.bytes || !buffer.size_bytes || !staged ||
        impl_->addresses[i]!=staged->gpu_va()) continue;
    const auto& placement=impl_->placements[i];
    if (placement.decode_shared)
      placement.decode_shared(buffer.bytes,static_cast<const std::byte*>(staged->cpu_ptr()),
          placement.decoded_bytes ? placement.decoded_bytes : buffer.size_bytes);
    else std::memcpy(buffer.bytes,staged->cpu_ptr(),buffer.size_bytes);
  }
  return true;
}
std::unique_ptr<Launch> Session::begin(std::span<const Buffer> buffers,
    std::span<const Placement> placements, std::string& diagnostic) {
  if (!ready() || placements.size()!=buffers.size()) {
    diagnostic="kfd: invalid execution session or placement count";return nullptr;
  }
  auto launch=std::unique_ptr<Launch>(new Launch);
  launch->impl_=std::make_unique<Launch::Impl>(state_.get());
  auto& frame=*launch->impl_;
  frame.buffers.assign(buffers);
  frame.placements.assign(placements);
  frame.addresses.resize_zero(buffers.size());
  auto& pin_guard=frame.pins;
  // Phase 1: Resolve and register/pin input buffers without holding any queue locks.
  // This establishes a strict lock hierarchy: pinned_cache_mutex (Level 1) is never
  // acquired while holding any queue mutex (Level 2), completely eliminating AB-BA deadlocks.
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    if (buffers[i].gpu_va != 0U) {
      frame.addresses[i] = buffers[i].gpu_va;
      continue;
    }

    if (placements[i].allow_pin && buffers[i].bytes != nullptr && buffers[i].size_bytes > 0) {
      // Step A: Check pinned memory cache (zero-syscall hot path for reused host pointers)
      bool known_unpinnable = false;
      {
        std::lock_guard<std::mutex> pin_lock(state_->pinned_cache_mutex);
        auto it = state_->pinned_cache.find(buffers[i].bytes);
        if (it != state_->pinned_cache.end()) {
          if (it->second.size_bytes >= buffers[i].size_bytes) {
            it->second.pin_count++;
            pin_guard.pinned_ptrs.push_back(buffers[i].bytes);
            frame.addresses[i] = it->second.gpu_va;
            continue;
          } else {
            // Buffer expanded: unpin previous registration only if not in use
            if (it->second.pin_count == 0) {
              if (const auto& hsa = backend::amdgpu_rdna3_kfd_direct::hsa_dispatch();
                  hsa.amd_memory_unlock != nullptr) {
                hsa.amd_memory_unlock(it->second.host_ptr);
              }
              state_->pinned_cache.erase(it);
            }
          }
        }
        auto uit = state_->unpinnable_cache.find(buffers[i].bytes);
        if (uit != state_->unpinnable_cache.end() && uit->second == buffers[i].size_bytes) {
          known_unpinnable = true;
        }
      }
      if (known_unpinnable) {
        continue;
      }

      const auto& hsa = backend::amdgpu_rdna3_kfd_direct::hsa_dispatch();
      // Step B: Check if pointer is already registered in HSA runtime
      hsa_amd_pointer_info_t ptr_info{};
      ptr_info.size = sizeof(ptr_info);
      if (hsa.amd_pointer_info != nullptr &&
          hsa.amd_pointer_info(buffers[i].bytes, &ptr_info, nullptr, nullptr, nullptr) ==
              HSA_STATUS_SUCCESS &&
          ptr_info.type != HSA_EXT_POINTER_TYPE_UNKNOWN && ptr_info.agentBaseAddress != nullptr) {
        frame.addresses[i] = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ptr_info.agentBaseAddress));
        continue;
      }

      // Step C: Pin host memory into GPUVM page tables and persist in cache
      hsa_agent_t agent{state_->device->agent_handle()};
      void* locked_gpu_ptr = nullptr;
      if (hsa.amd_memory_lock != nullptr &&
          hsa.amd_memory_lock(buffers[i].bytes, buffers[i].size_bytes, &agent, 1,
                              &locked_gpu_ptr) == HSA_STATUS_SUCCESS &&
          locked_gpu_ptr != nullptr) {
        const auto gpu_va = static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(locked_gpu_ptr));
        frame.addresses[i] = gpu_va;

        std::lock_guard<std::mutex> pin_lock(state_->pinned_cache_mutex);
        state_->unpinnable_cache.erase(buffers[i].bytes);
        if (state_->pinned_cache.size() >= State::MAX_PINNED_CACHE_ENTRIES) {
          // Evict only an entry that has pin_count == 0 (not in use by any in-flight launch)
          auto evict_it = state_->pinned_cache.end();
          for (auto it = state_->pinned_cache.begin(); it != state_->pinned_cache.end(); ++it) {
            if (it->second.pin_count == 0) {
              evict_it = it;
              break;
            }
          }
          if (evict_it != state_->pinned_cache.end()) {
            if (hsa.amd_memory_unlock != nullptr) {
              hsa.amd_memory_unlock(evict_it->second.host_ptr);
            }
            state_->pinned_cache.erase(evict_it);
          }
        }
        state_->pinned_cache[buffers[i].bytes] = PinnedBufferEntry{
            buffers[i].bytes, buffers[i].size_bytes, gpu_va, 1};
        pin_guard.pinned_ptrs.push_back(buffers[i].bytes);
      } else {
        // Cache unpinnable mappings (e.g. MAP_SHARED memfd) so subsequent launches
        // go straight to reusable staging buffers instead of repeating failed KFD ioctls.
        std::lock_guard<std::mutex> pin_lock(state_->pinned_cache_mutex);
        if (state_->unpinnable_cache.size() >= 256U) {
          state_->unpinnable_cache.clear();
        }
        state_->unpinnable_cache[buffers[i].bytes] = buffers[i].size_bytes;
      }
    }
  }

  // Pre-launch test hook between Phase 1 and Phase 2
  if (state_->pre_launch_hook != nullptr) {
    state_->pre_launch_hook(state_->pre_launch_hook_user_data);
  }

  // Phase 2: Acquire an available hardware queue slot (Level 2 lock).
  // Notice: pinned_cache_mutex is NOT held here, ensuring strict lock hierarchy.
  std::size_t chosen_idx = 0;
  std::unique_lock<std::mutex> slot_lock;
  if (state_->test_forced_queue_idx.has_value()) {
    chosen_idx = *state_->test_forced_queue_idx % State::QUEUE_POOL_SIZE;
    slot_lock = std::unique_lock<std::mutex>(state_->queues[chosen_idx].mutex);
  } else {
    // Prefer reusing the last active uncontended slot so sequential launches stay hot
    // on one AQL ring, doorbell, fence, and staging buffer set instead of rotating across 4.
    const std::size_t preferred =
        state_->preferred_queue_idx.load(std::memory_order_relaxed) % State::QUEUE_POOL_SIZE;
    if (state_->queues[preferred].mutex.try_lock()) {
      if (state_->queues[preferred].timed_out_in_flight &&
          state_->queues[preferred].launch_fence &&
          state_->queues[preferred].launch_fence->read_value() != 0) {
        state_->queues[preferred].mutex.unlock();
      } else {
        slot_lock = std::unique_lock<std::mutex>(state_->queues[preferred].mutex, std::adopt_lock);
        chosen_idx = preferred;
      }
    }
    for (std::size_t attempt = 0; !slot_lock.owns_lock() && attempt < State::QUEUE_POOL_SIZE; ++attempt) {
      const std::size_t idx =
          (state_->round_robin_counter.fetch_add(1, std::memory_order_relaxed)) % State::QUEUE_POOL_SIZE;
      if (idx == preferred) {
        continue;
      }
      if (state_->queues[idx].mutex.try_lock()) {
        if (state_->queues[idx].timed_out_in_flight &&
            state_->queues[idx].launch_fence &&
            state_->queues[idx].launch_fence->read_value() != 0) {
          state_->queues[idx].mutex.unlock();
          continue;
        }
        slot_lock = std::unique_lock<std::mutex>(state_->queues[idx].mutex, std::adopt_lock);
        chosen_idx = idx;
        break;
      }
    }
    if (!slot_lock.owns_lock()) {
      chosen_idx =
          (state_->round_robin_counter.fetch_add(1, std::memory_order_relaxed)) % State::QUEUE_POOL_SIZE;
      slot_lock = std::unique_lock<std::mutex>(state_->queues[chosen_idx].mutex);
    }
    state_->preferred_queue_idx.store(chosen_idx, std::memory_order_relaxed);
  }
  auto& slot = state_->queues[chosen_idx];
  if (slot.timed_out_in_flight) {
    if (slot.launch_fence && slot.launch_fence->read_value() != 0) {
      // Prior task timed out and is still in flight on GPU!
      // Pause/wait for prior task to settle before reusing the slot.
      const auto in_flight_timeout = state_->test_fence_timeout_override.value_or(std::chrono::milliseconds(500));
      const bool drained = slot.launch_fence->wait_equal(0, in_flight_timeout);
      if (!drained || slot.launch_fence->read_value() != 0) {
        diagnostic = "amdgpu_rdna3_kfd_direct: queue slot busy with in-flight timed-out task";
        return nullptr;
      }
    }
    drain_pending_timeout_pins_locked(state_.get(), slot, false);
    slot.timed_out_in_flight = false;
    slot.launch_fence = std::make_unique<backend::amdgpu_rdna3_kfd_direct::KfdFence>(*state_->pool);
    slot.launch_fence->set_timing_enabled(false);
  } else if (!slot.pending_timeout_pins.empty() || !slot.inflight_kernels.empty()) {
    drain_pending_timeout_pins_locked(state_.get(), slot, false);
  }


  frame.queue_lock=std::move(slot_lock);
  frame.slot=&slot;
  slot.staging_buffers.resize(std::max(slot.staging_buffers.size(),buffers.size()));
  slot.staging_local.resize(std::max(slot.staging_local.size(),buffers.size()),false);
  for (std::size_t i=0;i<buffers.size();++i) {
    const auto& buffer=buffers[i];const auto& placement=placements[i];
    if (placement.prefer_local && buffer.bytes && buffer.size_bytes) {
      auto& staged=slot.staging_buffers[i];
      if (!staged || !slot.staging_local[i] || staged->size()<buffer.size_bytes) {
        staged=state_->pool->allocate_gpu_local(buffer.size_bytes);slot.staging_local[i]=staged!=nullptr;
      }
      if (staged && staged->is_valid() && staged->cpu_ptr()) {
        std::memcpy(staged->cpu_ptr(),buffer.bytes,buffer.size_bytes);
        frame.addresses[i]=staged->gpu_va();continue;
      }
      staged.reset();slot.staging_local[i]=false;
    }
    if (frame.addresses[i]) continue;
    const std::size_t required=std::max(placement.minimum_bytes,buffer.size_bytes ? buffer.size_bytes : 64U);
    auto& staged=slot.staging_buffers[i];
    if (!staged || slot.staging_local[i] || staged->size()<required) {
      staged=state_->pool->allocate_shared_host(required);slot.staging_local[i]=false;
    }
    if (!staged || !staged->is_valid()) {
      diagnostic="amdgpu_rdna3_kfd_direct launch: device memory allocation failed";return nullptr;
    }
    if (buffer.bytes && buffer.size_bytes) {
      if (placement.encode_shared)
        placement.encode_shared(static_cast<std::byte*>(staged->cpu_ptr()),buffer.bytes,buffer.size_bytes);
      else std::memcpy(staged->cpu_ptr(),buffer.bytes,buffer.size_bytes);
    }
    frame.addresses[i]=staged->gpu_va();
  }
  if (!slot.launch_fence) {
    slot.launch_fence = std::make_unique<native::KfdFence>(*state_->pool);
  }
  slot.launch_fence->set_timing_enabled(false);
  slot.launch_fence->reset(1);
  if (state_->test_gate_fence) {
    const native::KfdFence* dependencies[1]={state_->test_gate_fence};
    const auto ticket=slot.queue->submit_barrier(nullptr,dependencies,1,native::AqlCoherenceScope::System,true);
    frame.submitted=ticket!=0;
    if (!ticket) { diagnostic="kfd: dependency submission failed";return nullptr; }
  }
  return launch;
}
} // namespace metaflux::execution::amd_kfd
