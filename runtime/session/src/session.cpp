#include "metaflux/runtime/session.hpp"
#include "metaflux/runtime/execution.h"
#include "metaflux/compute/amd/rdna3/worker.hpp"
#include "metaflux/backend/vulkan_worker.hpp"
#include "metaflux/compiler/compute.hpp"
#include "metaflux/compiler/kernel_ir.hpp"
#if METAFLUX_RUNTIME_VULKAN
#include "metaflux/backend/vulkan_lowering.hpp"
#endif
#if METAFLUX_RUNTIME_AMD
#include "metaflux/execution/amd/kfd/session.hpp"
#endif
#include <cstdlib>
#include <atomic>
#include <optional>
#include <vector>

namespace metaflux::runtime {
struct Kernel::State {
  CpuKernel cpu;
  std::unique_ptr<compute::amd_rdna3::KernelModule> amd;
  std::unique_ptr<backend::vulkan::VulkanKernelModule> vulkan;
  std::optional<mf_compute_semantic_v1> semantic;
  std::uint64_t owner=0;
};
struct Session::State {
  std::shared_ptr<compute::amd_rdna3::ExecutionRoute> amd;
  std::shared_ptr<backend::vulkan::VulkanExecutionRoute> vulkan;
  std::uint64_t generation;
  State();
};
Session::State::State() {
  static std::atomic<std::uint64_t> next{1};
  generation=next.fetch_add(1,std::memory_order_relaxed);
}
Kernel::Kernel():state_(std::make_unique<State>()) {}
Kernel::~Kernel()=default;
BackendKind Kernel::preferred_backend() const noexcept {
  if (state_->amd) return BackendKind::AmdgpuRdna3KfdDirect;
  if (state_->vulkan) return BackendKind::Vulkan;
  return BackendKind::Cpu;
}
Session::Session():state_(std::make_unique<State>()) {}
Session::~Session()=default;

std::unique_ptr<Kernel> Session::prepare(const compiler::Kernel& input,
    std::uint32_t operation,CpuKernel cpu) {
  if (!cpu.state || !cpu.launch) return nullptr;
  auto module=std::unique_ptr<Kernel>(new Kernel);
  module->state_->cpu=cpu;
  module->state_->owner=state_->generation;
#if METAFLUX_RUNTIME_AMD
  if (!state_->amd) {
    const char* enabled=std::getenv("METAFLUX_AMDGPU_NATIVE_EXECUTION");
    if (!enabled || (enabled[0]!='0' && enabled[0]!='N' && enabled[0]!='n')) {
      auto owner=std::make_shared<execution::amd_kfd::Session>();
      if (owner->ready()) state_->amd=std::make_shared<compute::amd_rdna3::ExecutionRoute>(std::move(owner));
    }
  }
  if (state_->amd) {
    std::string diagnostic;
    if (operation) module->state_->amd=state_->amd->prepare(input.name,operation,diagnostic);
    else {
      module->state_->semantic=compiler::recognize_compute(input);
      if (module->state_->semantic)
        module->state_->amd=state_->amd->prepare(*module->state_->semantic,diagnostic);
    }
  }
#else
  (void)operation;
#endif
#if METAFLUX_RUNTIME_VULKAN
  if (!state_->vulkan) state_->vulkan=backend::vulkan::create_vulkan_execution_route();
  if (state_->vulkan) {
    backend::vulkan::SpirvLoweredModule lowered;
    const auto status=backend::vulkan::lower_kernel(input,state_->vulkan->profile(),{128,1,1},&lowered);
    if (status.status==backend::vulkan::LoweringStatus::success) {
      backend::vulkan::VulkanProgram program{std::move(lowered.entry_point),lowered.requirements,
          std::move(lowered.reflection),std::move(lowered.spirv_binary)};
      std::string diagnostic;
      module->state_->vulkan=state_->vulkan->prepare(program,diagnostic);
    }
  }
#else
  (void)input;
#endif
  return module;
}

LaunchResult Session::launch(Kernel& module,std::span<const backend::Argument> arguments,
    backend::LaunchDimensions dimensions,std::stop_token cancellation) {
  LaunchResult result;
  if (module.state_->owner!=state_->generation || cancellation.stop_requested()) {
    result.status=MF_SHARED_STALE_HANDLE;return result;
  }
  const auto& cpu=module.state_->cpu;
  result.executor_name=cpu.executor_name;
  // Normalize once. Scalar slots are allocated up front so all borrowed views
  // remain stable through submit, completion wait and copy-back.
  std::vector<std::uint64_t> scalars(arguments.size());
  std::vector<mf_buffer_view_v1> views;
  views.reserve(arguments.size());
  std::uint32_t count=0;
  bool native_compatible=true;
  for (std::size_t i=0;i<arguments.size();++i) {
    const auto& argument=arguments[i];
    if (const auto* buffer=std::get_if<backend::BufferArgument>(&argument)) {
      views.push_back({reinterpret_cast<std::byte*>(buffer->words.data()),
                       buffer->words.size_bytes(),buffer->writable,0});
    } else {
      std::size_t bytes=sizeof(std::uint32_t);
      if (const auto* integer=std::get_if<std::uint32_t>(&argument)) scalars[i]=count=*integer;
      else if (const auto* value=std::get_if<backend::Float32Argument>(&argument)) scalars[i]=value->bits;
      else if (const auto* wide=std::get_if<backend::Float64Argument>(&argument)) {
        scalars[i]=wide->bits;bytes=sizeof(std::uint64_t);native_compatible=false;
      }
      views.push_back({reinterpret_cast<std::byte*>(&scalars[i]),bytes,false,0});
    }
  }
#if METAFLUX_RUNTIME_AMD
  const std::uint32_t grid[3]={dimensions.grid_x,dimensions.grid_y,1};
  const std::uint32_t block[3]={dimensions.block_x,dimensions.block_y,1};
  if (native_compatible && state_->amd && module.state_->amd &&
      (!module.state_->semantic || mf_compute_semantic_launch_compatible(
          &*module.state_->semantic,views.data(),views.size(),grid,block))) {
    result.backend=BackendKind::AmdgpuRdna3KfdDirect;
    result.executor_name="amd-native";
    result.status=state_->amd->launch(*module.state_->amd,views,count,
        dimensions.grid_x,dimensions.grid_y,1,dimensions.block_x,dimensions.block_y,1,
        result.diagnostic) ? MF_SHARED_SUCCESS : MF_SHARED_DEVICE_LOST;
    result.memory_active=result.status==MF_SHARED_SUCCESS;
    return result;
  }
#endif
#if METAFLUX_RUNTIME_VULKAN
  if (native_compatible && state_->vulkan && module.state_->vulkan) {
    result.backend=BackendKind::Vulkan;
    result.executor_name="vulkan-native";
    auto frame=state_->vulkan->prepare_launch(*module.state_->vulkan,views,count,result.diagnostic);
    mf_runtime_execution execution{};
    const auto binding=frame ? frame->binding() : mf_backend_binding_v1{};
    const auto request=frame ? frame->request() : mf_backend_launch_v1{};
    const bool completed=frame && mf_runtime_execution_bind(&execution,&binding)==MF_BACKEND_SUCCESS &&
        mf_runtime_submit(&execution,&request,frame->event())==MF_BACKEND_SUCCESS &&
        mf_runtime_wait(&execution,frame->event(),UINT64_C(10000000000))==MF_BACKEND_SUCCESS &&
        frame->complete(result.diagnostic);
    result.status=completed ? MF_SHARED_SUCCESS : MF_SHARED_DEVICE_LOST;
    result.memory_active=completed;
    return result;
  }
#endif
  (void)native_compatible;(void)count;
  result.status=cpu.launch(cpu.state,arguments,dimensions,cancellation);
  result.memory_active=result.status==MF_SHARED_SUCCESS && cpu.accesses_global_memory;
  return result;
}
}
