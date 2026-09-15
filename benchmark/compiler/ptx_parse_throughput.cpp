#include "../common/bench.h"
#include "metaflux/compiler/kernel_ir.hpp"
#include "metaflux/compiler/ptx_frontend.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr std::string_view kFallbackAddPtx = R"ptx(.version 9.0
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

std::string load_file_or_fallback(const std::filesystem::path& path, std::string_view fallback) {
  if (std::filesystem::exists(path)) {
    std::ifstream stream(path);
    std::ostringstream ss;
    ss << stream.rdbuf();
    return ss.str();
  }
  return std::string(fallback);
}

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

  std::vector<std::pair<std::string, std::string>> fixtures;
  const std::filesystem::path profile_dir =
      "plugins/compat/cuda/abi/driver/profiles/pytorch-cuda-cpu-v1";

  if (std::filesystem::exists(profile_dir)) {
    for (const auto& entry : std::filesystem::directory_iterator(profile_dir)) {
      if (entry.path().extension() == ".ptx") {
        fixtures.emplace_back(entry.path().filename().string(),
                              load_file_or_fallback(entry.path(), kFallbackAddPtx));
      }
    }
  }
  if (fixtures.empty()) {
    fixtures.emplace_back("fallback_add_u32.ptx", std::string(kFallbackAddPtx));
  }

  std::vector<uint64_t> samples(sample_count);

  // Warmup
  for (uint32_t w = 0; w < warmup_count; ++w) {
    for (const auto& [name, ptx] : fixtures) {
      const auto parsed = metaflux::compiler::ptx::parse(ptx);
      if (!parsed.ok()) {
        std::fprintf(stderr, "PTX parse failed for %s\n", name.c_str());
        return 1;
      }
    }
  }

  // Timed run
  for (uint32_t s = 0; s < sample_count; ++s) {
    uint64_t t0 = 0;
    uint64_t t1 = 0;
    mf_benchmark_now_ns(&t0);
    for (const auto& [name, ptx] : fixtures) {
      const auto parsed = metaflux::compiler::ptx::parse(ptx);
      if (!parsed.ok()) {
        return 1;
      }
    }
    mf_benchmark_now_ns(&t1);
    samples[s] = (t1 > t0) ? (t1 - t0) : 0;
  }

  mf_benchmark_emit_metadata_text("benchmark", "compiler_ptx_parse_throughput");
  mf_benchmark_emit_metadata_u64("warmup_count", warmup_count);
  mf_benchmark_emit_metadata_u64("sample_count", sample_count);
  mf_benchmark_emit_metadata_u64("fixture_count", static_cast<uint64_t>(fixtures.size()));

  for (uint32_t s = 0; s < sample_count; ++s) {
    mf_benchmark_emit_sample("ptx_parse_all_fixtures_ns", s, samples[s], "ns");
  }

  mf_bench_emit_percentiles("ptx_parse_all_fixtures_ns", samples.data(), sample_count);
  return 0;
}
