#include "metaflux/backend/vulkan_worker.hpp"

#include <mutex>
#include <new>
#include <vector>

#if METAFLUX_EXECUTION_VULKAN_WORKER


#include "metaflux/backend/vulkan_capability.hpp"
#include "vulkan_device.hpp"
#include "vulkan_pipeline.hpp"
#include "vulkan_staging.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <chrono>
#include <thread>

namespace metaflux::backend::vulkan {
namespace {

constexpr std::uint32_t kWorkgroupSizeX = 128U;
std::atomic<std::uint64_t> next_generation{1U};

} // namespace

struct VulkanKernelModule::State final {
  std::shared_ptr<backend::vulkan::VulkanDeviceContext> context;
  std::uint64_t generation = 0U;
  std::uint64_t last_timeline = 0U;
  ~State();
  backend::vulkan::VulkanProgram lowered{};
  std::unique_ptr<backend::vulkan::VulkanComputePipeline> pipeline;
  VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
  VkCommandPool command_pool = VK_NULL_HANDLE;
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  std::vector<std::unique_ptr<backend::vulkan::VulkanStagingBuffer>> staging{};
  std::uint32_t argument_count = 0U;
};

struct VulkanExecutionRoute::State final {
  mf_vulkan_capability_profile_v1 profile{};
  std::shared_ptr<backend::vulkan::VulkanDeviceContext> context =
      std::make_shared<backend::vulkan::VulkanDeviceContext>(1U);
  std::uint64_t generation = next_generation.fetch_add(1U, std::memory_order_relaxed);
  std::mutex launch_mutex;
  std::atomic<std::uint64_t> timeline_value{1U};
};

namespace {
// Timed-out commands keep the device and every referenced Vulkan object alive.
// Entries are retired only after the real queue timeline confirms completion.
struct PendingModule { std::shared_ptr<VulkanKernelModule::State> module; };
std::mutex& pending_mutex() { static auto* value = new std::mutex; return *value; }
std::vector<PendingModule>& pending_modules() {
  static auto* value = new std::vector<PendingModule>; return *value;
}
void drain_completed() {
  std::lock_guard<std::mutex> lock(pending_mutex());
  auto& pending = pending_modules();
  std::erase_if(pending, [](const PendingModule& entry) {
    std::uint64_t completed = 0U;
    return entry.module->context->poll(1U, &completed) == DeviceStatus::success &&
           completed >= entry.module->last_timeline;
  });
}
} // namespace

struct VulkanLaunch::State final {
  std::shared_ptr<VulkanExecutionRoute::State> owner;
  std::shared_ptr<VulkanKernelModule::State> module;
  std::unique_lock<std::mutex> lock;
  std::vector<VulkanLaunchBuffer> buffers;
  std::uint64_t timeline = 0U;
  std::uint32_t groups = 0U;
  bool submitted = false;
  bool completed = false;
  State(std::shared_ptr<VulkanExecutionRoute::State> route,
        std::shared_ptr<VulkanKernelModule::State> kernel,
        std::span<const VulkanLaunchBuffer> views)
      : owner(std::move(route)), module(std::move(kernel)), lock(owner->launch_mutex),
        buffers(views.begin(), views.end()) {}
  static std::uint64_t generation(mf_backend_instance_v1 instance) {
    auto& self = *reinterpret_cast<State*>(instance);
    return self.owner->context->ready() ? self.owner->generation : 0U;
  }
  static mf_backend_status_v1 submit(mf_backend_instance_v1 instance,
      mf_backend_queue_v1 queue, const mf_backend_launch_v1* request,
      mf_backend_event_v1 event) {
    auto& self = *reinterpret_cast<State*>(instance);
    if (!request || queue != 1U || event != self.timeline ||
        request->module != reinterpret_cast<std::uintptr_t>(self.module.get()) ||
        request->kernel_id != 1U || request->grid[0] != self.groups ||
        request->grid[1] != 1U || request->grid[2] != 1U ||
        request->block[0] != kWorkgroupSizeX || request->block[1] != 1U ||
        request->block[2] != 1U || request->argument_size || request->dynamic_shared_bytes)
      return MF_BACKEND_INVALID_ARGUMENT;
    if (request->flags) return MF_BACKEND_UNSUPPORTED;
    if (self.submitted) return MF_BACKEND_BUSY;
    if (self.owner->context->submit_commands(1U, self.module->command_buffer, 0U,
                                           self.timeline) != DeviceStatus::success)
      return MF_BACKEND_DEVICE_LOST;
    self.submitted = true;
    self.module->last_timeline = self.timeline;
    return MF_BACKEND_SUCCESS;
  }
  static mf_backend_status_v1 wait(mf_backend_instance_v1 instance,
      mf_backend_event_v1 event, std::uint64_t timeout_ns) {
    auto& self = *reinterpret_cast<State*>(instance);
    if (event != self.timeline || !self.submitted) return MF_BACKEND_INVALID_ARGUMENT;
    const auto start = std::chrono::steady_clock::now();
    const auto deadline = start + std::chrono::nanoseconds(timeout_ns);
    const auto spin_limit =
        start + std::chrono::nanoseconds(std::min<std::uint64_t>(timeout_ns, UINT64_C(20000)));
    // Hybrid wait: ultra-low-latency user-space spin (up to 20us), then kernel timeline wait.
    for (;;) {
      std::uint64_t value = 0U;
      if (self.owner->context->poll(1U, &value) != DeviceStatus::success)
        return MF_BACKEND_DEVICE_LOST;
      if (value >= self.timeline) { self.completed = true; return MF_BACKEND_SUCCESS; }
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) return MF_BACKEND_TIMEOUT;
      if (now >= spin_limit) break;
      std::this_thread::yield();
    }
    for (;;) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) return MF_BACKEND_TIMEOUT;
      const auto remaining = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count());
      const auto st = self.owner->context->wait(1U, self.timeline, remaining);
      if (st == DeviceStatus::success) { self.completed = true; return MF_BACKEND_SUCCESS; }
      if (st == DeviceStatus::device_lost) return MF_BACKEND_DEVICE_LOST;
      std::uint64_t value = 0U;
      if (self.owner->context->poll(1U, &value) != DeviceStatus::success)
        return MF_BACKEND_DEVICE_LOST;
      if (value >= self.timeline) { self.completed = true; return MF_BACKEND_SUCCESS; }
      if (std::chrono::steady_clock::now() >= deadline) return MF_BACKEND_TIMEOUT;
      std::this_thread::sleep_for(std::chrono::microseconds(20U));
    }
  }
};

VulkanLaunch::VulkanLaunch(std::unique_ptr<State> state) : state_(std::move(state)) {}
VulkanLaunch::~VulkanLaunch() {
  if (state_->submitted && !state_->completed) {
    std::lock_guard<std::mutex> lock(pending_mutex());
    pending_modules().push_back({state_->module});
  }
}
mf_backend_binding_v1 VulkanLaunch::binding() noexcept {
  static const mf_backend_api_v1 api = [] {
    mf_backend_api_v1 value{};
    value.header = {MF_BACKEND_ABI_VERSION_1, sizeof(value),
                    MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_EVENTS, nullptr};
    value.submit = State::submit; value.wait_event = State::wait; return value;
  }();
  return {sizeof(mf_backend_binding_v1), MF_BACKEND_TARGET_VULKAN, &api,
          reinterpret_cast<std::uintptr_t>(state_.get()), 1U, 1U,
          state_->owner->generation, State::generation};
}
mf_backend_launch_v1 VulkanLaunch::request() const noexcept {
  mf_backend_launch_v1 value{};
  value.struct_size = sizeof(value);
  value.module = reinterpret_cast<std::uintptr_t>(state_->module.get());
  value.kernel_id = 1U;
  value.grid[0] = state_->groups; value.grid[1] = value.grid[2] = 1U;
  value.block[0] = kWorkgroupSizeX; value.block[1] = value.block[2] = 1U;
  return value;
}
mf_backend_event_v1 VulkanLaunch::event() const noexcept { return state_->timeline; }
bool VulkanLaunch::complete(std::string& diagnostic) {
  if (!state_->completed) { diagnostic = "vulkan launch: work has not completed"; return false; }
  auto& module = *state_->module;
  for (std::uint32_t binding = 0U; binding < module.argument_count; ++binding) {
    if (module.lowered.reflection.argument_roles[binding] != kBindingRoleWrite) continue;
    const auto source = module.lowered.reflection.argument_sources[binding];
    const auto& view = state_->buffers[source];
    if (module.staging[binding]->invalidate(0U, view.size_bytes) != AllocationStatus::success) {
      diagnostic = "vulkan launch: staging invalidate failed"; return false;
    }
    std::memcpy(view.bytes, module.staging[binding]->allocation().mapped, view.size_bytes);
  }
  return true;
}

VulkanExecutionRoute::VulkanExecutionRoute() : state_(std::make_shared<State>()) {}
VulkanExecutionRoute::~VulkanExecutionRoute() = default;

const mf_vulkan_capability_profile_v1& VulkanExecutionRoute::profile() const noexcept { return state_->profile; }

bool VulkanExecutionRoute::ready() const noexcept { return state_->context->ready(); }

std::unique_ptr<VulkanKernelModule> VulkanExecutionRoute::prepare(const VulkanProgram& program,
                                                                  std::string& diagnostic) {
  auto module = std::make_unique<VulkanKernelModule>();
  VulkanKernelModule::State& state = *module->state();
  state.lowered = program;
  state.argument_count = state.lowered.reflection.argument_count;
  if (state.argument_count == 0U || state.argument_count > backend::vulkan::kMaxBindingArguments) {
    diagnostic = "vulkan lowering: unsupported argument count";
    return nullptr;
  }

  backend::vulkan::VulkanDeviceContext& context = *state_->context;
  state.context = state_->context;
  state.generation = state_->generation;
  VkDevice device = context.device_handle();
  std::array<VkDescriptorSetLayoutBinding, backend::vulkan::kMaxBindingArguments> bindings{};
  for (std::uint32_t index = 0U; index < state.argument_count; ++index) {
    bindings[index].binding = index;
    bindings[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[index].descriptorCount = 1U;
    bindings[index].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  {
    VkDescriptorSetLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = state.argument_count;
    info.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(device, &info, nullptr, &state.set_layout) != VK_SUCCESS) {
      diagnostic = "vulkan pipeline: descriptor set layout creation failed";
      return nullptr;
    }
  }
  VkPipelineLayoutCreateInfo layout_info{};
  layout_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  layout_info.setLayoutCount = 1U;
  layout_info.pSetLayouts = &state.set_layout;
  if (vkCreatePipelineLayout(device, &layout_info, nullptr, &state.layout) != VK_SUCCESS) {
    diagnostic = "vulkan pipeline: layout creation failed";
    return nullptr;
  }

  state.pipeline = std::make_unique<backend::vulkan::VulkanComputePipeline>(context);
  const auto created = state.pipeline->create_validated(
      state_->profile, state.lowered.requirements, state.lowered.reflection,
      state.lowered.spirv_binary, state.layout);
  if (created != backend::vulkan::PipelineStatus::success) {
    diagnostic = std::string("vulkan pipeline: ") +
                 backend::vulkan::pipeline_status_string(created);
    return nullptr;
  }

  VkDescriptorPoolSize pool_size{};
  pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  pool_size.descriptorCount = state.argument_count;
  VkDescriptorPoolCreateInfo pool_info{};
  pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool_info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
  pool_info.maxSets = 1U;
  pool_info.poolSizeCount = 1U;
  pool_info.pPoolSizes = &pool_size;
  if (vkCreateDescriptorPool(device, &pool_info, nullptr, &state.descriptor_pool) != VK_SUCCESS) {
    diagnostic = "vulkan pipeline: descriptor pool creation failed";
    return nullptr;
  }

  VkCommandPoolCreateInfo command_pool_info{};
  command_pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  command_pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  command_pool_info.queueFamilyIndex = context.queue_family_index();
  if (vkCreateCommandPool(device, &command_pool_info, nullptr, &state.command_pool) != VK_SUCCESS) {
    diagnostic = "vulkan pipeline: command pool creation failed";
    return nullptr;
  }
  VkCommandBufferAllocateInfo allocate_info{};
  allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  allocate_info.commandPool = state.command_pool;
  allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocate_info.commandBufferCount = 1U;
  if (vkAllocateCommandBuffers(device, &allocate_info, &state.command_buffer) != VK_SUCCESS) {
    diagnostic = "vulkan pipeline: command buffer allocation failed";
    return nullptr;
  }
  state.staging.resize(state.argument_count);
  return module;
}

std::unique_ptr<VulkanLaunch> VulkanExecutionRoute::prepare_launch(
    VulkanKernelModule& module, std::span<const VulkanLaunchBuffer> buffers,
    std::uint32_t element_count, std::string& diagnostic) {
  VulkanKernelModule::State& state = *module.state();
  if (state.pipeline == nullptr || !state.pipeline->ready() ||
      buffers.size() < state.argument_count) {
    diagnostic = "vulkan launch: module is not dispatchable pipeline=" +
                 std::string(state.pipeline != nullptr ? "set" : "null") +
                 " ready=" + std::string(state.pipeline != nullptr && state.pipeline->ready() ? "1" : "0") +
                 " buffers=" + std::to_string(buffers.size()) +
                 " args=" + std::to_string(state.argument_count);
    return nullptr;
  }
  auto frame = std::make_unique<VulkanLaunch::State>(state_, module.state_, buffers);
  drain_completed();
  if (state.generation != state_->generation || state.context != state_->context) {
    diagnostic = "vulkan launch: module belongs to another execution owner";
    return nullptr;
  }
  if (state.last_timeline) {
    std::uint64_t completed = 0U;
    if (state.context->poll(1U, &completed) != DeviceStatus::success || completed < state.last_timeline) {
      diagnostic = "vulkan launch: previous work is still pending";
      return nullptr;
    }
  }
  backend::vulkan::VulkanDeviceContext& context = *state_->context;
  VkDevice device = context.device_handle();

  // The lowered shader binds kernel parameters in the template's order; the
  // reflection roles map each binding to the feeding Kernel IR parameter
  // index and mark the single copy-back output.
  const auto& sources = state.lowered.reflection.argument_sources;
  const auto& roles = state.lowered.reflection.argument_roles;
  for (std::uint32_t binding = 0; binding < state.argument_count; ++binding) {
    const std::uint8_t source = sources[binding];
    if (source >= buffers.size()) {
      diagnostic = "vulkan launch: binding source exceeds the launch arguments";
      return nullptr;
    }
    const std::size_t bytes = buffers[source].size_bytes;
    if (!bytes || !buffers[source].bytes ||
        (roles[binding] == kBindingRoleWrite && !buffers[source].writable)) {
      diagnostic = "vulkan launch: invalid buffer view";
      return nullptr;
    }
    if (state.staging[binding] == nullptr || !state.staging[binding]->ready() ||
        state.staging[binding]->allocation().requested_size < static_cast<VkDeviceSize>(bytes)) {
      auto buffer = std::make_unique<backend::vulkan::VulkanStagingBuffer>(context);
      if (buffer->allocate(static_cast<VkDeviceSize>(bytes), 256U) !=
              backend::vulkan::AllocationStatus::success ||
          buffer->map() != backend::vulkan::AllocationStatus::success) {
        diagnostic = "vulkan launch: staging allocation failed";
        return nullptr;
      }
      state.staging[binding] = std::move(buffer);
    }
    void* mapped = state.staging[binding]->allocation().mapped;
    if (mapped == nullptr) {
      diagnostic = "vulkan launch: staging is not mapped";
      return nullptr;
    }
    std::memcpy(mapped, buffers[source].bytes, bytes);
    if (state.staging[binding]->flush(0U, static_cast<VkDeviceSize>(bytes)) != AllocationStatus::success) {
      diagnostic = "vulkan launch: staging flush failed";
      return nullptr;
    }
  }

  if (vkResetDescriptorPool(device, state.descriptor_pool, 0) != VK_SUCCESS ||
      vkResetCommandBuffer(state.command_buffer, 0) != VK_SUCCESS) {
    diagnostic = "vulkan launch: device resource reset failed";
    return nullptr;
  }
  VkDescriptorSet set_handle = VK_NULL_HANDLE;
  VkDescriptorSetAllocateInfo set_allocate{};
  set_allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  set_allocate.descriptorPool = state.descriptor_pool;
  set_allocate.descriptorSetCount = 1U;
  set_allocate.pSetLayouts = &state.set_layout;
  if (vkAllocateDescriptorSets(device, &set_allocate, &set_handle) != VK_SUCCESS) {
    diagnostic = "vulkan launch: descriptor set allocation failed";
    return nullptr;
  }
  std::array<VkDescriptorBufferInfo, backend::vulkan::kMaxBindingArguments> buffer_infos{};
  std::array<VkWriteDescriptorSet, backend::vulkan::kMaxBindingArguments> writes{};
  for (std::uint32_t index = 0; index < state.argument_count; ++index) {
    buffer_infos[index] = VkDescriptorBufferInfo{state.staging[index]->allocation().buffer, 0U,
                                                 VK_WHOLE_SIZE};
    writes[index] = VkWriteDescriptorSet{};
    writes[index].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[index].dstSet = set_handle;
    writes[index].dstBinding = index;
    writes[index].descriptorCount = 1U;
    writes[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[index].pBufferInfo = &buffer_infos[index];
  }
  vkUpdateDescriptorSets(device, state.argument_count, writes.data(), 0U, nullptr);

  frame->timeline = state_->timeline_value.fetch_add(1U, std::memory_order_relaxed);
  VkCommandBufferBeginInfo begin_info{};
  begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vkBeginCommandBuffer(state.command_buffer, &begin_info) != VK_SUCCESS) {
    diagnostic = "vulkan launch: command buffer begin failed";
    return nullptr;
  }
  vkCmdBindDescriptorSets(state.command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, state.layout,
                          0U, 1U, &set_handle, 0U, nullptr);
  if (state.pipeline->bind(state.command_buffer) != backend::vulkan::PipelineStatus::success) {
    (void)vkEndCommandBuffer(state.command_buffer);
    diagnostic = "vulkan launch: bind failed";
    return nullptr;
  }
  const std::uint32_t groups = element_count / kWorkgroupSizeX +
                               (element_count % kWorkgroupSizeX != 0U ? 1U : 0U);
  vkCmdDispatch(state.command_buffer, groups == 0U ? 1U : groups, 1U, 1U);
  if (vkEndCommandBuffer(state.command_buffer) != VK_SUCCESS) {
    diagnostic = "vulkan launch: command buffer end failed";
    return nullptr;
  }
  frame->groups = groups == 0U ? 1U : groups;
  return std::make_unique<VulkanLaunch>(std::move(frame));
}

VulkanKernelModule::VulkanKernelModule() : state_(std::make_shared<State>()) {}
VulkanKernelModule::VulkanKernelModule(VulkanKernelModule&&) noexcept = default;
VulkanKernelModule& VulkanKernelModule::operator=(VulkanKernelModule&&) noexcept = default;
VulkanKernelModule::~VulkanKernelModule() = default;
VulkanKernelModule::State::~State() {
  auto& state = *this;
  if (!state.context || !state.context->ready()) return;
  VkDevice device = state.context->device_handle();
  state.staging.clear();
  state.pipeline.reset();
  if (state.command_buffer != VK_NULL_HANDLE) {
    vkFreeCommandBuffers(device, state.command_pool, 1U, &state.command_buffer);
    state.command_buffer = VK_NULL_HANDLE;
  }
  if (state.command_pool != VK_NULL_HANDLE) {
    vkDestroyCommandPool(device, state.command_pool, nullptr);
    state.command_pool = VK_NULL_HANDLE;
  }
  if (state.descriptor_pool != VK_NULL_HANDLE) {
    vkDestroyDescriptorPool(device, state.descriptor_pool, nullptr);
    state.descriptor_pool = VK_NULL_HANDLE;
  }
  if (state.layout != VK_NULL_HANDLE) {
    vkDestroyPipelineLayout(device, state.layout, nullptr);
    state.layout = VK_NULL_HANDLE;
  }
  if (state.set_layout != VK_NULL_HANDLE) {
    vkDestroyDescriptorSetLayout(device, state.set_layout, nullptr);
    state.set_layout = VK_NULL_HANDLE;
  }
}

bool VulkanKernelModule::dispatchable() const noexcept {
#if METAFLUX_EXECUTION_VULKAN_WORKER
  return state_ != nullptr && state_->pipeline != nullptr;
#else
  return false;
#endif
}

std::string_view VulkanKernelModule::entry_point() const noexcept {
  if (state_ == nullptr) {
    return {};
  }
#if METAFLUX_EXECUTION_VULKAN_WORKER
  return state_->lowered.entry_point;
#else
  return {};
#endif
}

std::shared_ptr<VulkanExecutionRoute> create_vulkan_execution_route() {
  const char* enabled = std::getenv("METAFLUX_VULKAN_EXECUTION");
  if (enabled == nullptr || enabled[0] != '1') {
    return nullptr;
  }
  auto candidate = std::make_shared<VulkanExecutionRoute>();
  mf_vulkan_capability_profile_v1 profile{};
  profile.struct_size = static_cast<std::uint32_t>(sizeof(profile));
  if (mf_vulkan_probe_capabilities_v1(&profile) != MF_VULKAN_PROBE_SUCCESS) {
    return nullptr;
  }
  candidate->state_->profile = profile;
  if (candidate->state_->context->initialize(profile) !=
      backend::vulkan::DeviceStatus::success) {
    return nullptr;
  }
  return candidate;
}

} // namespace metaflux::backend::vulkan

#else // !METAFLUX_EXECUTION_VULKAN_WORKER

namespace metaflux::backend::vulkan {

struct VulkanKernelModule::State final {};
VulkanKernelModule::VulkanKernelModule() : state_(std::make_shared<State>()) {}
VulkanKernelModule::~VulkanKernelModule() = default;
VulkanKernelModule::VulkanKernelModule(VulkanKernelModule&&) noexcept = default;
VulkanKernelModule& VulkanKernelModule::operator=(VulkanKernelModule&&) noexcept = default;
struct VulkanLaunch::State final {};
VulkanLaunch::VulkanLaunch(std::unique_ptr<State> state) : state_(std::move(state)) {}
VulkanLaunch::~VulkanLaunch() = default;
mf_backend_binding_v1 VulkanLaunch::binding() noexcept { return {}; }
mf_backend_launch_v1 VulkanLaunch::request() const noexcept { return {}; }
mf_backend_event_v1 VulkanLaunch::event() const noexcept { return 0U; }
bool VulkanLaunch::complete(std::string&) { return false; }

bool VulkanKernelModule::dispatchable() const noexcept {
#if METAFLUX_EXECUTION_VULKAN_WORKER
  return state_ != nullptr && state_->pipeline != nullptr;
#else
  return false;
#endif
}

std::string_view VulkanKernelModule::entry_point() const noexcept {
  if (state_ == nullptr) {
    return {};
  }
#if METAFLUX_EXECUTION_VULKAN_WORKER
  return state_->lowered.entry_point;
#else
  return {};
#endif
}

struct VulkanExecutionRoute::State final {};
VulkanExecutionRoute::VulkanExecutionRoute() = default;
VulkanExecutionRoute::~VulkanExecutionRoute() = default;
const mf_vulkan_capability_profile_v1& VulkanExecutionRoute::profile() const noexcept {
  static const mf_vulkan_capability_profile_v1 empty{}; return empty;
}

bool VulkanExecutionRoute::ready() const noexcept { return false; }
std::unique_ptr<VulkanKernelModule>
VulkanExecutionRoute::prepare(const VulkanProgram& program, std::string& diagnostic) {
  static_cast<void>(program);
  diagnostic = "vulkan execution route is not built into this daemon";
  return nullptr;
}
std::unique_ptr<VulkanLaunch> VulkanExecutionRoute::prepare_launch(VulkanKernelModule& module,
                                  std::span<const VulkanLaunchBuffer> buffers,
                                  std::uint32_t element_count, std::string& diagnostic) {
  static_cast<void>(module);
  static_cast<void>(buffers);
  static_cast<void>(element_count);
  static_cast<void>(diagnostic);
  return nullptr;
}

std::shared_ptr<VulkanExecutionRoute> create_vulkan_execution_route() { return nullptr; }

} // namespace metaflux::backend::vulkan

#endif
