#ifdef NDEBUG
#undef NDEBUG
#endif
#include "metaflux/compiler/compute.hpp"
#include "metaflux/compiler/ptx_frontend.hpp"
#include "metaflux/compute/dispatch.h"
#ifdef METAFLUX_TEST_NATIVE_COMPUTE
#include "metaflux/compute/amd/rdna3/worker.hpp"
#include "metaflux/execution/amd/kfd/session.hpp"
#endif
#ifdef METAFLUX_TEST_VULKAN_COMPUTE
#include "metaflux/backend/vulkan_lowering.hpp"
#include "metaflux/backend/vulkan_worker.hpp"
#include "metaflux/runtime/execution.h"
#endif
#ifdef METAFLUX_TEST_RUNTIME_SESSION
#include "metaflux/runtime/session.hpp"
#ifdef METAFLUX_TEST_RUNTIME_ASSEMBLY
#include "metaflux/runtime/assembly.hpp"
#endif
#endif
#include <cstdlib>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <string_view>

constexpr std::string_view source=R"ptx(
.version 9.0
.target sm_70
.address_size 64
.visible .entry misleading_gemm_bias(
 .param .u64 dst, .param .u64 left, .param .u64 right, .param .u32 count
) {
 .reg .pred %p;
 .reg .b32 %r<10>;
 .reg .b64 %rd<10>;
 ld.param.u64 %rd0, [dst];
 ld.param.u64 %rd1, [left];
 ld.param.u64 %rd2, [right];
 ld.param.u32 %r0, [count];
 mov.u32 %r1, %tid.x;
 mov.u32 %r2, %ctaid.x;
 mov.u32 %r3, %ntid.x;
 mad.lo.u32 %r4, %r2, %r3, %r1;
 setp.ge.u32 %p, %r4, %r0;
 @%p bra done;
 mul.wide.u32 %rd3, %r4, 4;
 add.u64 %rd4, %rd0, %rd3;
 add.u64 %rd5, %rd1, %rd3;
 add.u64 %rd6, %rd2, %rd3;
 ld.global.u32 %r5, [%rd5];
 ld.global.u32 %r6, [%rd6];
 add.u32 %r7, %r5, %r6;
 st.global.u32 [%rd4], %r7;
done:
 ret;
}
)ptx";
#ifdef METAFLUX_TEST_RUNTIME_SESSION
static mf_shared_status_v1 cpu_add(void* state,std::span<const metaflux::backend::Argument> args,
    metaflux::backend::LaunchDimensions,std::stop_token) {
  ++*static_cast<unsigned*>(state);
  assert(args.size()==4);
  auto output=std::get<metaflux::backend::BufferArgument>(args[0]);
  const auto left=std::get<metaflux::backend::BufferArgument>(args[1]);
  const auto right=std::get<metaflux::backend::BufferArgument>(args[2]);
  const auto count=std::get<std::uint32_t>(args[3]);
  assert(output.writable && !left.writable && !right.writable);
  for (std::uint32_t i=0;i<count;++i) output.words[i]=left.words[i]+right.words[i];
  return MF_SHARED_SUCCESS;
}
#endif
int main(int argc,char** argv) {
  namespace compiler=metaflux::compiler;
  auto parsed=compiler::ptx::parse(source);
  assert(parsed.ok());
  const auto semantic=compiler::recognize_compute(*parsed.kernel);
  assert(semantic && semantic->operation==MF_COMPUTE_SEMANTIC_ADD_U32);
  auto changed=*parsed.kernel;
  changed.name="unrelated_name";
  assert(compiler::recognize_compute(changed));
  changed=*parsed.kernel;changed.operations[16].opcode=compiler::Opcode::SubU32;
  assert(compiler::verify_kernel(changed).empty());
  assert(!compiler::recognize_compute(changed));
  changed=*parsed.kernel;changed.operations[10].attribute=8;
  assert(!compiler::recognize_compute(changed));
  changed=*parsed.kernel;changed.operations[9].flag=true;
  assert(!compiler::recognize_compute(changed));
  changed=*parsed.kernel;changed.operations[17].inputs[1]=changed.operations[14].result;
  assert(!compiler::recognize_compute(changed));
  changed=*parsed.kernel;changed.operations[17].predicate=changed.operations[8].result;
  assert(!compiler::recognize_compute(changed));
  std::array<std::uint32_t,64> out{},left{},right{};
  for (std::uint32_t i=0;i<64;++i) { left[i]=i*3U+1U;right[i]=i*2U+7U; }
  std::uint32_t count=63;
  mf_compute_buffer buffers[4]{
      {reinterpret_cast<mf_compute_byte*>(out.data()),sizeof(out),true,0},
      {reinterpret_cast<mf_compute_byte*>(left.data()),sizeof(left),false,0},
      {reinterpret_cast<mf_compute_byte*>(right.data()),sizeof(right),false,0},
      {reinterpret_cast<mf_compute_byte*>(&count),sizeof(count),false,0}};
  std::uint32_t grid[3]{1,1,1},block[3]{64,1,1};
  assert(mf_compute_semantic_launch_compatible(&*semantic,buffers,4,grid,block));
  block[0]=1;assert(!mf_compute_semantic_launch_compatible(&*semantic,buffers,4,grid,block));
  block[0]=64;grid[1]=2;assert(!mf_compute_semantic_launch_compatible(&*semantic,buffers,4,grid,block));
  grid[1]=1;buffers[0].writable=false;
  assert(!mf_compute_semantic_launch_compatible(&*semantic,buffers,4,grid,block));
  buffers[0].writable=true;
  buffers[0].bytes=reinterpret_cast<mf_compute_byte*>(left.data()+1);
  assert(!mf_compute_semantic_launch_compatible(&*semantic,buffers,4,grid,block));
  buffers[0].bytes=reinterpret_cast<mf_compute_byte*>(out.data());
#ifdef METAFLUX_TEST_RUNTIME_SESSION
  if (argc>1 && std::string_view(argv[1]).starts_with("--session-")) {
    namespace rt=metaflux::runtime;
    const std::string_view mode=argv[1];
    const bool cpu=mode=="--session-cpu";
    const bool amd=mode=="--session-amd";
    assert(cpu || amd || mode=="--session-vulkan");
    if (!amd) setenv("METAFLUX_AMDGPU_NATIVE_EXECUTION","0",1);
    else setenv("METAFLUX_AMDGPU_NATIVE_EXECUTION","1",1);
    setenv("METAFLUX_VULKAN_EXECUTION",cpu ? "0" : "1",1);
    unsigned cpu_calls=0;
#ifdef METAFLUX_TEST_RUNTIME_ASSEMBLY
    rt::Session session(rt::make_default_registry()),other(rt::make_default_registry());
#else
    rt::Session session,other;
#endif
    auto module=session.prepare(*parsed.kernel,0,{&cpu_calls,cpu_add,"test-cpu",true});
    assert(module);
    const auto expected=cpu ? rt::BackendKind::Cpu :
        (amd ? rt::BackendKind::AmdgpuRdna3KfdDirect : rt::BackendKind::Vulkan);
    assert(module->preferred_backend()==expected);
    const std::array<metaflux::backend::Argument,4> arguments{
        metaflux::backend::BufferArgument{out,true},metaflux::backend::BufferArgument{left,false},
        metaflux::backend::BufferArgument{right,false},count};
    const auto foreign=other.launch(*module,arguments,{1,64,1,1},{});
    assert(foreign.status==MF_SHARED_STALE_HANDLE && out[0]==0 && cpu_calls==0);
    std::stop_source cancellation;cancellation.request_stop();
    assert(session.launch(*module,arguments,{1,64,1,1},cancellation.get_token()).status==MF_SHARED_STALE_HANDLE);
    assert(out[0]==0 && cpu_calls==0);
    const auto result=session.launch(*module,arguments,{1,64,1,1},{});
    if (!result.ok()) std::cerr<<result.diagnostic<<'\n';
    assert(result.ok() && result.backend==expected && result.memory_active);
    assert(cpu_calls==(cpu ? 1U : 0U));
    for (std::uint32_t i=0;i<count;++i) assert(out[i]==5U*i+8U);
    assert(out[63]==0);
    std::cout<<"Runtime session normalized arguments, backend output, cancellation and foreign owner rejection verified\n";
  }
#endif
  if (argc>1 && std::string_view(argv[1])=="--vulkan") {
#ifdef METAFLUX_TEST_VULKAN_COMPUTE
    namespace vk=metaflux::backend::vulkan;
    auto route=vk::create_vulkan_execution_route();
    assert(route && route->ready());
    vk::SpirvLoweredModule lowered;
    assert(vk::lower_kernel(*parsed.kernel,route->profile(),{128,1,1},&lowered).status==
           vk::LoweringStatus::success);
    vk::VulkanProgram program{lowered.entry_point,lowered.requirements,
                             lowered.reflection,lowered.spirv_binary};
    std::string diagnostic;
    auto module=route->prepare(program,diagnostic);
    assert(module && module->dispatchable());
    std::array<vk::VulkanLaunchBuffer,4> views{};
    for (std::size_t i=0;i<4;++i)
      views[i]={reinterpret_cast<std::byte*>(buffers[i].bytes),buffers[i].size_bytes,
                buffers[i].writable};
    views[0].writable=false;
    assert(!route->prepare_launch(*module,views,count,diagnostic));
    views[0].writable=true;
    auto frame=route->prepare_launch(*module,views,count,diagnostic);
    assert(frame && !frame->complete(diagnostic));
    mf_runtime_execution execution{};
    const auto binding=frame->binding();
    const auto request=frame->request();
    assert(mf_runtime_execution_bind(&execution,&binding)==MF_BACKEND_SUCCESS);
    auto stale=execution; ++stale.binding.generation;
    assert(mf_runtime_submit(&stale,&request,frame->event())==MF_BACKEND_DEVICE_LOST);
    assert(mf_runtime_submit(&execution,&request,frame->event())==MF_BACKEND_SUCCESS);
    // In-flight work owns its module and device even after both callers drop them.
    module.reset(); route.reset();
    assert(mf_runtime_wait(&execution,frame->event(),UINT64_C(10000000000))==MF_BACKEND_SUCCESS);
    assert(frame->complete(diagnostic));
    for (std::uint32_t i=0;i<count;++i) assert(out[i]==5U*i+8U);
    assert(out[63]==0);
    frame.reset();
#else
    std::cerr<<"mandatory Vulkan compute component absent\n";return 1;
#endif
  }
  if (argc>1 && std::string_view(argv[1])=="--native") {
#ifdef METAFLUX_TEST_NATIVE_COMPUTE
    using metaflux::compute::amd_rdna3::ExecutionRoute;
    ExecutionRoute route(std::make_shared<metaflux::execution::amd_kfd::Session>());
    if (!route.ready()) { std::cerr<<"mandatory native compute device unavailable\n";return 1; }
    std::string diagnostic;
    auto module=route.prepare(*semantic,diagnostic);
    assert(module && module->dispatchable());
    assert(route.launch(*module,buffers,count,1,1,1,64,1,1,diagnostic));
    for (std::uint32_t i=0;i<count;++i) assert(out[i]==5U*i+8U);
    assert(out[63]==0);
    ExecutionRoute other(std::make_shared<metaflux::execution::amd_kfd::Session>());
    assert(other.ready());
    assert(!other.launch(*module,buffers,count,1,1,1,64,1,1,diagnostic));
#else
    std::cerr<<"mandatory native compute component absent\n";return 1;
#endif
  }
  std::cout<<"Compiler semantics, rejection boundaries and compute launch constraints verified\n";
}
