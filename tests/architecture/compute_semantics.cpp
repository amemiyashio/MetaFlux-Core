#ifdef NDEBUG
#undef NDEBUG
#endif
#include "metaflux/compiler/ir/compute.hpp"
#include "metaflux/compiler/frontends/ptx.hpp"
#include "metaflux/compute/dispatch.h"
#ifdef METAFLUX_TEST_NATIVE_COMPUTE
#include "metaflux/compute/engines/amd_rdna3/worker.hpp"
#include "metaflux/hal/gpu/amd_kfd/session.hpp"
#endif
#ifdef METAFLUX_TEST_VULKAN_COMPUTE
#include "metaflux/compiler/targets/vulkan/lowering.hpp"
#include "metaflux/compute/engines/vulkan/worker.hpp"
#include "metaflux/hal/binding/execution.h"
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
#include <cmath>
#include <cstdint>
#include <cstring>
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
constexpr std::string_view ptx_fma_f32_source=R"ptx(
.version 9.0
.target sm_70
.address_size 64
.visible .entry vulkan_live_fma_f32(
 .param .u64 dst, .param .u64 left, .param .u64 right, .param .u32 count
) {
 .reg .pred %p;
 .reg .b32 %r<8>;
 .reg .f32 %f<4>;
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
 ld.global.f32 %f0, [%rd5];
 ld.global.f32 %f1, [%rd6];
 fma.rn.f32 %f2, %f0, %f1, %f0;
 st.global.f32 [%rd4], %f2;
done:
 ret;
}
)ptx";
constexpr std::string_view ptx_div_sqrt_f32_source=R"ptx(
.version 9.0
.target sm_70
.address_size 64
.visible .entry vulkan_live_div_sqrt_f32(
 .param .u64 dst, .param .u64 left, .param .u64 right, .param .u32 count
) {
 .reg .pred %p;
 .reg .b32 %r<8>;
 .reg .f32 %f<6>;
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
 ld.global.f32 %f0, [%rd5];
 ld.global.f32 %f1, [%rd6];
 sqrt.rn.f32 %f2, %f1;
 div.rn.f32 %f3, %f0, %f2;
 st.global.f32 [%rd4], %f3;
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
    if (mode=="--session-vulkan") {
      auto parsed_fma=compiler::ptx::parse(ptx_fma_f32_source);
      assert(parsed_fma.ok());
      auto fma_mod=session.prepare(*parsed_fma.kernel,0,{});
      assert(fma_mod && fma_mod->preferred_backend()==rt::BackendKind::Vulkan);
      std::array<std::uint32_t,64> fa_u{},fb_u{},fo_u{};
      for (std::uint32_t i=0;i<64;++i) {
        const float a=0.25f*static_cast<float>(i+1U);
        const float b=-0.125f*static_cast<float>(i%11U)+1.5f;
        const float sentinel=-999.25f;
        std::memcpy(&fa_u[i],&a,sizeof(float));
        std::memcpy(&fb_u[i],&b,sizeof(float));
        std::memcpy(&fo_u[i],&sentinel,sizeof(float));
      }
      const std::array<metaflux::backend::Argument,4> fma_args{
          metaflux::backend::BufferArgument{fo_u,true},
          metaflux::backend::BufferArgument{fa_u,false},
          metaflux::backend::BufferArgument{fb_u,false},count};
      const auto fma_res=session.launch(*fma_mod,fma_args,{1,64,1,1},{});
      if (!fma_res.ok()) std::cerr<<fma_res.diagnostic<<'\n';
      assert(fma_res.ok() && fma_res.backend==rt::BackendKind::Vulkan && fma_res.memory_active);
      for (std::uint32_t i=0;i<count;++i) {
        float a=0.0f,b=0.0f,got=0.0f;
        std::memcpy(&a,&fa_u[i],sizeof(float));
        std::memcpy(&b,&fb_u[i],sizeof(float));
        std::memcpy(&got,&fo_u[i],sizeof(float));
        assert(std::fabs(got-std::fmaf(a,b,a))<1e-5f);
      }
      float tail_fma=0.0f;
      std::memcpy(&tail_fma,&fo_u[63],sizeof(float));
      assert(tail_fma==-999.25f);

      auto parsed_ds=compiler::ptx::parse(ptx_div_sqrt_f32_source);
      assert(parsed_ds.ok());
      auto ds_mod=session.prepare(*parsed_ds.kernel,0,{});
      assert(ds_mod && ds_mod->preferred_backend()==rt::BackendKind::Vulkan);
      std::array<std::uint32_t,64> da_u{},db_u{},do_u{};
      for (std::uint32_t i=0;i<64;++i) {
        const float a=1.5f*static_cast<float>(i+1U);
        const float b=1.0f+0.75f*static_cast<float>(i+1U);
        const float sentinel=-777.5f;
        std::memcpy(&da_u[i],&a,sizeof(float));
        std::memcpy(&db_u[i],&b,sizeof(float));
        std::memcpy(&do_u[i],&sentinel,sizeof(float));
      }
      const std::array<metaflux::backend::Argument,4> ds_args{
          metaflux::backend::BufferArgument{do_u,true},
          metaflux::backend::BufferArgument{da_u,false},
          metaflux::backend::BufferArgument{db_u,false},count};
      const auto ds_res=session.launch(*ds_mod,ds_args,{1,64,1,1},{});
      if (!ds_res.ok()) std::cerr<<ds_res.diagnostic<<'\n';
      assert(ds_res.ok() && ds_res.backend==rt::BackendKind::Vulkan && ds_res.memory_active);
      for (std::uint32_t i=0;i<count;++i) {
        float a=0.0f,b=0.0f,got=0.0f;
        std::memcpy(&a,&da_u[i],sizeof(float));
        std::memcpy(&b,&db_u[i],sizeof(float));
        std::memcpy(&got,&do_u[i],sizeof(float));
        const float want=a/std::sqrt(b);
        assert(std::fabs(got-want)<=1e-6f*(1.0f+std::fabs(want)));
      }
      float tail_ds=0.0f;
      std::memcpy(&tail_ds,&do_u[63],sizeof(float));
      assert(tail_ds==-777.5f);

      // Verify launch-dimension clipping safety: 1 thread < count(63) on elementwise
      // add_u32 must NOT execute on fixed-128-lane Vulkan workgroup (falls back safely to CPU).
      out.fill(0U);
      const auto clipped=session.launch(*module,arguments,{1,1,1,1},{});
      assert(clipped.ok() && clipped.backend==rt::BackendKind::Cpu && cpu_calls==1U);
    }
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
    // Multi-kernel live qualification on VulkanExecutionRoute: PTX fma_f32 + GeneralEmitter div_sqrt_f32
    {
      auto route2=vk::create_vulkan_execution_route();
      assert(route2 && route2->ready());
      auto run_f32_ptx=[&](std::string_view ptx_src,std::array<float,64>& out_f,
                           const std::array<float,64>& lhs_f,const std::array<float,64>& rhs_f) {
        auto parsed_k=compiler::ptx::parse(ptx_src);
        assert(parsed_k.ok());
        vk::SpirvLoweredModule lw;
        assert(vk::lower_kernel(*parsed_k.kernel,route2->profile(),{128,1,1},&lw).status==
               vk::LoweringStatus::success);
        vk::VulkanProgram prog{lw.entry_point,lw.requirements,lw.reflection,lw.spirv_binary};
        std::string diag;
        auto mod=route2->prepare(prog,diag);
        assert(mod && mod->dispatchable());
        std::array<vk::VulkanLaunchBuffer,4> vws{{
            {reinterpret_cast<std::byte*>(out_f.data()),sizeof(out_f),true},
            {reinterpret_cast<std::byte*>(const_cast<float*>(lhs_f.data())),sizeof(lhs_f),false},
            {reinterpret_cast<std::byte*>(const_cast<float*>(rhs_f.data())),sizeof(rhs_f),false},
            {reinterpret_cast<std::byte*>(&count),sizeof(count),false},
        }};
        auto frm=route2->prepare_launch(*mod,vws,count,diag);
        assert(frm);
        mf_runtime_execution ex{};
        const auto bnd=frm->binding();
        const auto req=frm->request();
        assert(mf_runtime_execution_bind(&ex,&bnd)==MF_BACKEND_SUCCESS);
        assert(mf_runtime_submit(&ex,&req,frm->event())==MF_BACKEND_SUCCESS);
        assert(mf_runtime_wait(&ex,frm->event(),UINT64_C(10000000000))==MF_BACKEND_SUCCESS);
        assert(frm->complete(diag));
      };
      std::array<float,64> fa{},fb{},fo{};
      for (std::uint32_t i=0;i<64;++i) {
        fa[i]=0.25f*static_cast<float>(i+1U);
        fb[i]=-0.125f*static_cast<float>(i%11U)+1.5f;
        fo[i]=-999.25f;
      }
      run_f32_ptx(ptx_fma_f32_source,fo,fa,fb);
      for (std::uint32_t i=0;i<count;++i) assert(std::fabs(fo[i]-std::fmaf(fa[i],fb[i],fa[i]))<1e-5f);
      assert(fo[63]==-999.25f);

      std::array<float,64> da{},db{},dout{};
      for (std::uint32_t i=0;i<64;++i) {
        da[i]=1.5f*static_cast<float>(i+1U);
        db[i]=1.0f+0.75f*static_cast<float>(i+1U);
        dout[i]=-777.5f;
      }
      run_f32_ptx(ptx_div_sqrt_f32_source,dout,da,db);
      for (std::uint32_t i=0;i<count;++i) {
        const float want=da[i]/std::sqrt(db[i]);
        assert(std::fabs(dout[i]-want)<=1e-6f*(1.0f+std::fabs(want)));
      }
      assert(dout[63]==-777.5f);

      // Zero-copy VK_EXT_external_memory_host host-buffer import verification (0 B H2D/D2H):
      // Import 3 page-aligned 64 KiB host arrays and execute fma_f32 across all 16,384 floats.
      {
        constexpr std::size_t kHostBytes = 65536U;
        constexpr std::uint32_t kHostElems = static_cast<std::uint32_t>(kHostBytes / sizeof(float));
        auto* h_out = static_cast<float*>(std::aligned_alloc(4096U, kHostBytes));
        auto* h_a = static_cast<float*>(std::aligned_alloc(4096U, kHostBytes));
        auto* h_b = static_cast<float*>(std::aligned_alloc(4096U, kHostBytes));
        assert(h_out != nullptr && h_a != nullptr && h_b != nullptr);
        for (std::uint32_t i = 0U; i < kHostElems; ++i) {
          h_a[i] = 0.015625f * static_cast<float>((i % 97U) + 1U);
          h_b[i] = -0.0625f * static_cast<float>(i % 19U) + 1.25f;
          h_out[i] = -123.5f;
        }
        std::uint64_t hh_out = 0U, hh_a = 0U, hh_b = 0U;
        std::uint64_t bda_out = 0U, bda_a = 0U, bda_b = 0U;
        const bool imported =
            route2->register_host_buffer(h_out, kHostBytes, hh_out, bda_out) &&
            route2->register_host_buffer(h_a, kHostBytes, hh_a, bda_a) &&
            route2->register_host_buffer(h_b, kHostBytes, hh_b, bda_b);
        if (imported) {
          assert(hh_out != 0U && hh_a != 0U && hh_b != 0U);
          assert(bda_out != 0U && bda_a != 0U && bda_b != 0U);
          auto parsed_fma = compiler::ptx::parse(ptx_fma_f32_source);
          assert(parsed_fma.ok());
          vk::SpirvLoweredModule lw_zc;
          assert(vk::lower_kernel(*parsed_fma.kernel, route2->profile(), {128, 1, 1}, &lw_zc).status ==
                 vk::LoweringStatus::success);
          vk::VulkanProgram prog_zc{lw_zc.entry_point, lw_zc.requirements, lw_zc.reflection,
                                    lw_zc.spirv_binary};
          std::string diag_zc;
          auto mod_zc = route2->prepare(prog_zc, diag_zc);
          assert(mod_zc && mod_zc->dispatchable());
          std::uint32_t zc_count = kHostElems;
          std::array<vk::VulkanLaunchBuffer, 4> zc_views{{
              {reinterpret_cast<std::byte*>(h_out), kHostBytes, true},
              {reinterpret_cast<std::byte*>(h_a), kHostBytes, false},
              {reinterpret_cast<std::byte*>(h_b), kHostBytes, false},
              {reinterpret_cast<std::byte*>(&zc_count), sizeof(zc_count), false},
          }};
          const std::uint64_t direct_before = route2->direct_binding_count();
          const std::uint64_t staged_before = route2->staged_copy_count();
          auto frm_zc = route2->prepare_launch(*mod_zc, zc_views, zc_count, diag_zc);
          assert(frm_zc);
          assert(route2->direct_binding_count() == direct_before + 3U);
          assert(route2->staged_copy_count() == staged_before + 1U);
          mf_runtime_execution ex_zc{};
          const auto bnd_zc = frm_zc->binding();
          const auto req_zc = frm_zc->request();
          assert(mf_runtime_execution_bind(&ex_zc, &bnd_zc) == MF_BACKEND_SUCCESS);
          assert(mf_runtime_submit(&ex_zc, &req_zc, frm_zc->event()) == MF_BACKEND_SUCCESS);
          assert(mf_runtime_wait(&ex_zc, frm_zc->event(), UINT64_C(10000000000)) == MF_BACKEND_SUCCESS);
          assert(frm_zc->complete(diag_zc));
          for (std::uint32_t i = 0U; i < kHostElems; ++i) {
            const float want = std::fmaf(h_a[i], h_b[i], h_a[i]);
            assert(std::fabs(h_out[i] - want) <= 1e-5f);
          }
          frm_zc.reset();
          mod_zc.reset();
          route2->unregister_host_buffer(hh_out);
          route2->unregister_host_buffer(hh_a);
          route2->unregister_host_buffer(hh_b);
        }
        std::free(h_out);
        std::free(h_a);
        std::free(h_b);
      }
    }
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
