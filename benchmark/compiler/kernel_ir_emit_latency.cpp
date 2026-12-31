#include "../common/bench.h"
#include "metaflux/compiler/ir/kernel_ir.hpp"
#include "metaflux/compiler/frontends/ptx.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace {

constexpr std::string_view kAddPtx = R"ptx(.version 9.0
.target sm_70
.address_size 64
.visible .entry add_u32(
  .param .u64 destination,
  .param .u64 left,
  .param .u64 right,
  .param .u32 count
)
{
  .reg .pred %p;
  .reg .b32 %r<10>;
  .reg .b64 %rd<10>;
  ld.param.u64 %rd0, [destination];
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

} // namespace

int main(int argc, char** argv) {
  uint32_t warmup_count = 100;
  uint32_t sample_count = 1000;

  if (argc >= 2 && mf_benchmark_parse_u32(argv[1], &warmup_count) != 0) {
    std::fprintf(stderr, "usage: %s [WARMUP_COUNT] [SAMPLE_COUNT]\n", argv[0]);
    return 2;
  }
  if (argc >= 3 && mf_benchmark_parse_u32(argv[2], &sample_count) != 0) {
    std::fprintf(stderr, "usage: %s [WARMUP_COUNT] [SAMPLE_COUNT]\n", argv[0]);
    return 2;
  }

  const auto parsed = metaflux::compiler::ptx::parse(kAddPtx);
  if (!parsed.ok()) {
    std::fprintf(stderr, "Failed to parse reference add_u32 PTX\n");
    return 1;
  }

  const auto& kernel = *parsed.kernel;
  std::vector<uint64_t> samples(sample_count);

  // Warmup
  for (uint32_t w = 0; w < warmup_count; ++w) {
    const auto serialized = metaflux::compiler::serialize_kernel(kernel);
    if (!serialized.ok()) {
      return 1;
    }
  }

  // Timed samples
  for (uint32_t s = 0; s < sample_count; ++s) {
    uint64_t t0 = 0;
    uint64_t t1 = 0;
    mf_benchmark_now_ns(&t0);
    const auto serialized = metaflux::compiler::serialize_kernel(kernel);
    mf_benchmark_now_ns(&t1);
    if (!serialized.ok()) {
      return 1;
    }
    samples[s] = (t1 > t0) ? (t1 - t0) : 0;
  }

  mf_benchmark_emit_metadata_text("benchmark", "compiler_kernel_ir_emit_latency");
  mf_benchmark_emit_metadata_u64("warmup_count", warmup_count);
  mf_benchmark_emit_metadata_u64("sample_count", sample_count);

  for (uint32_t s = 0; s < sample_count; ++s) {
    mf_benchmark_emit_sample("kernel_ir_serialize_ns", s, samples[s], "ns");
  }

  mf_bench_emit_percentiles("kernel_ir_serialize_ns", samples.data(), sample_count);
  return 0;
}
