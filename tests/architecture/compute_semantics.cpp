#ifdef NDEBUG
#undef NDEBUG
#endif
#include "metaflux/compiler/compute.hpp"
#include "metaflux/compiler/ptx_frontend.hpp"
#include "metaflux/compute/dispatch.h"
#ifdef METAFLUX_TEST_NATIVE_COMPUTE
#include "metaflux/compute/amd/rdna3/worker.hpp"
#endif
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
  if (argc>1 && std::string_view(argv[1])=="--native") {
#ifdef METAFLUX_TEST_NATIVE_COMPUTE
    using metaflux::compute::amd_rdna3::ExecutionRoute;
    ExecutionRoute route;
    if (!route.ready()) { std::cerr<<"mandatory native compute device unavailable\n";return 1; }
    std::string diagnostic;
    auto module=route.prepare(*semantic,diagnostic);
    assert(module && module->dispatchable());
    assert(route.launch(*module,buffers,count,1,1,1,64,1,1,diagnostic));
    for (std::uint32_t i=0;i<count;++i) assert(out[i]==5U*i+8U);
    assert(out[63]==0);
    ExecutionRoute other;
    assert(other.ready());
    assert(!other.launch(*module,buffers,count,1,1,1,64,1,1,diagnostic));
#else
    std::cerr<<"mandatory native compute component absent\n";return 1;
#endif
  }
  std::cout<<"Compiler semantics, rejection boundaries and compute launch constraints verified\n";
}
