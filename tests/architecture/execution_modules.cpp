#ifdef NDEBUG
#undef NDEBUG
#endif
#include "metaflux/hal/gpu/amd_kfd/session.hpp"
#include "metaflux/hal/binding/execution.h"
#include "test_kernel_fixture.hpp"
#include <array>
#include <cassert>
#include <cstring>
#include <iostream>
int main() {
  namespace execution=metaflux::execution::amd_kfd;
  namespace native=metaflux::backend::amdgpu_rdna3_kfd_direct;
  auto session=std::make_unique<execution::Session>();
  if (!session->ready()) { std::cerr<<"mandatory native execution device unavailable\n";return 1; }
  session->set_test_forced_queue_idx(0);
  auto gate=std::make_unique<native::KfdFence>(session->test_pool());
  gate->reset(1);session->set_test_gate_fence(gate.get());
  session->set_test_fence_timeout_override(std::chrono::milliseconds(1));
  std::shared_ptr<native::KfdKernel> kernel;
  assert(session->load(kernel,g_test_fill_kernel_hsaco,sizeof(g_test_fill_kernel_hsaco),"fill_kernel")==native::AmdgpuStatus::Success);
  std::weak_ptr<native::KfdKernel> retained=kernel;
  std::array<std::uint32_t,64> output{};
  execution::Buffer buffer{reinterpret_cast<std::byte*>(output.data()),sizeof(output),true,0};
  execution::Placement placement;
  std::string diagnostic;
  auto launch=session->begin(std::span(&buffer,1),std::span(&placement,1),diagnostic);
  assert(launch);
  const auto address=launch->addresses()[0];
  mf_backend_launch_v1 request{};
  request.struct_size=sizeof(request);
  request.module=reinterpret_cast<std::uintptr_t>(kernel.get());request.kernel_id=kernel->kernel_object();
  request.argument_bytes=reinterpret_cast<const std::uint8_t*>(&address);request.argument_size=sizeof(address);
  request.grid[0]=request.block[0]=64;
  request.grid[1]=request.grid[2]=request.block[1]=request.block[2]=1;
  mf_runtime_execution context{};
  const auto binding=launch->binding();
  assert(mf_runtime_execution_bind(&context,&binding)==MF_BACKEND_SUCCESS);
  assert(mf_runtime_submit(&context,&request,1)==MF_BACKEND_SUCCESS);
  kernel.reset();
  assert(!retained.expired());
  assert(mf_runtime_wait(&context,1,1000000)==MF_BACKEND_TIMEOUT);
  for (auto value:output) assert(value==0);
  launch.reset();
  // The launch frame holds the slot mutex; inspect it only after releasing that frame.
  auto* completion=session->test_queue_launch_fence(0);
  assert(completion);
  const auto before=execution::Session::test_deferred_route_count();
  session.reset();
  assert(execution::Session::test_deferred_route_count()==before+1 && !retained.expired());
  gate->reset(0);
  assert(completion->wait_equal(0,std::chrono::milliseconds(1000)));
  for (auto value:output) assert(value==UINT32_C(0x5a5a5a5a));
  gate.reset();
  assert(execution::Session::drain_deferred_reclamation());
  assert(retained.expired());
  std::cout<<"Kernel object and HSA lifetime retained through timed-out execution and retirement\n";
}
