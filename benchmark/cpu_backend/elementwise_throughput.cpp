#include "../common/bench.h"
#include "metaflux/backend/cpu/compiled_kernel.hpp"
#include "metaflux/backend/cpu/compiler.hpp"
#include "metaflux/backend/cpu/executor.hpp"
#include "metaflux/compiler/kernel_ir.hpp"
#include "metaflux/compiler/ptx_frontend.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace metaflux::backend::cpu;

constexpr std::string_view kAddF32Ptx = R"ptx(.version 9.0
.target sm_70
.address_size 64
.visible .entry add_f32(
  .param .u64 destination,
  .param .u64 left,
  .param .u64 right,
  .param .u32 count
)
{
  .reg .pred %p;
  .reg .b32 %r<10>;
  .reg .f32 %f<10>;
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
  ld.global.f32 %f1, [%rd5];
  ld.global.f32 %f2, [%rd6];
  add.rn.f32 %f3, %f1, %f2;
  st.global.f32 [%rd4], %f3;
done:
  ret;
}
)ptx";

std::string load_add_f32_ptx() {
  std::filesystem::path cur = std::filesystem::current_path();
  for (int i = 0; i < 6; ++i) {
    const auto candidate =
        cur / "plugins/compat/cuda/abi/driver/profiles/pytorch-cuda-cpu-v1/add-f32.ptx";
    if (std::filesystem::exists(candidate)) {
      std::ifstream stream(candidate);
      std::ostringstream ss;
      ss << stream.rdbuf();
      return ss.str();
    }
    if (!cur.has_parent_path() || cur == cur.parent_path()) {
      break;
    }
    cur = cur.parent_path();
  }
  return std::string(kAddF32Ptx);
}

} // namespace

int main(int argc, char** argv) {
  uint32_t element_count = 65536; // 64K
  uint32_t warmup_count = 5;
  uint32_t sample_count = 20;

  if (argc >= 2 && mf_benchmark_parse_u32(argv[1], &element_count) != 0) {
    std::fprintf(stderr, "usage: %s [ELEMENT_COUNT] [WARMUP] [SAMPLES]\n", argv[0]);
    return 2;
  }
  if (argc >= 3 && mf_benchmark_parse_u32(argv[2], &warmup_count) != 0) {
    std::fprintf(stderr, "usage: %s [ELEMENT_COUNT] [WARMUP] [SAMPLES]\n", argv[0]);
    return 2;
  }
  if (argc >= 4 && mf_benchmark_parse_u32(argv[3], &sample_count) != 0) {
    std::fprintf(stderr, "usage: %s [ELEMENT_COUNT] [WARMUP] [SAMPLES]\n", argv[0]);
    return 2;
  }

  const std::string ptx = load_add_f32_ptx();
  const auto parsed = metaflux::compiler::ptx::parse(ptx);
  if (!parsed.ok()) {
    std::fprintf(stderr, "Failed to parse add_f32 PTX\n");
    return 1;
  }

  const auto& kernel = *parsed.kernel;
  const auto serialized = metaflux::compiler::serialize_kernel(kernel);
  if (!serialized.ok()) {
    return 1;
  }

  // Buffers: destination (float), left (float), right (float)
  std::vector<float> a(element_count, 1.5f);
  std::vector<float> b(element_count, 2.5f);
  std::vector<float> out(element_count, 0.0f);

  LaunchDimensions launch{
      .grid_x = (element_count + 255) / 256,
      .block_x = 256,
      .grid_y = 1,
      .block_y = 1,
  };

  std::vector<Argument> args;
  args.push_back(BufferArgument{
      .words = std::span<uint32_t>(reinterpret_cast<uint32_t*>(out.data()), element_count),
      .writable = true,
  });
  args.push_back(BufferArgument{
      .words = std::span<uint32_t>(reinterpret_cast<uint32_t*>(a.data()), element_count),
      .writable = false,
  });
  args.push_back(BufferArgument{
      .words = std::span<uint32_t>(reinterpret_cast<uint32_t*>(b.data()), element_count),
      .writable = false,
  });
  args.push_back(element_count);

  CpuExecutor executor;

  // 1. Interpreter benchmark
  for (uint32_t w = 0; w < warmup_count; ++w) {
    auto res = execute_kernel_ir(executor, serialized.text, args, launch);
    if (!res.ok()) {
      std::fprintf(stderr, "Interpreter warmup failed\n");
      return 1;
    }
  }

  std::vector<uint64_t> interp_samples(sample_count);
  for (uint32_t s = 0; s < sample_count; ++s) {
    uint64_t t0 = 0;
    uint64_t t1 = 0;
    mf_benchmark_now_ns(&t0);
    auto res = execute_kernel_ir(executor, serialized.text, args, launch);
    mf_benchmark_now_ns(&t1);
    if (!res.ok()) {
      return 1;
    }
    interp_samples[s] = (t1 > t0) ? (t1 - t0) : 0;
  }

  // Correctness check: 1.5 + 2.5 = 4.0
  if (std::abs(out[0] - 4.0f) > 1e-4f || std::abs(out[element_count - 1] - 4.0f) > 1e-4f) {
    std::fprintf(stderr, "Interpreter correctness check failed: got %f, expected 4.0\n", out[0]);
    return 1;
  }

  // 2. Warm JIT benchmark
  const auto compile_options = compiler::host_compile_options();
  const auto compile_res = compiler::compile_kernel(kernel, compile_options);
  if (!compile_res.ok()) {
    std::fprintf(stderr, "Compile failed\n");
    return 1;
  }

  const auto temp_elf_dir = std::filesystem::temp_directory_path() / "mf_bench_elementwise";
  std::filesystem::create_directories(temp_elf_dir);
  const auto temp_elf_path = temp_elf_dir / "elementwise_add_f32.so";
  {
    std::ofstream elf_file(temp_elf_path, std::ios::binary);
    elf_file.write(reinterpret_cast<const char*>(compile_res.artifact->elf.data()),
                   static_cast<std::streamsize>(compile_res.artifact->elf.size()));
  }

  CompiledKernelSignature sig{
      .parameters = {CompiledParameterKind::BufferU32, CompiledParameterKind::BufferU32,
                     CompiledParameterKind::BufferU32, CompiledParameterKind::ScalarU32},
      .uses_floating_point = true,
  };

  auto loaded = load_compiled_kernel(temp_elf_path, compile_res.artifact->elf_sha256, sig);
  if (!loaded.kernel.valid()) {
    std::fprintf(stderr, "Failed to load compiled kernel: %s\n", loaded.diagnostic.c_str());
    std::filesystem::remove_all(temp_elf_dir);
    return 1;
  }

  // Warm JIT warmup
  for (uint32_t w = 0; w < warmup_count; ++w) {
    auto res = loaded.kernel.launch(executor, args, launch);
    if (!res.ok()) {
      std::fprintf(stderr, "Warm JIT launch failed\n");
      std::filesystem::remove_all(temp_elf_dir);
      return 1;
    }
  }

  std::vector<uint64_t> jit_samples(sample_count);
  for (uint32_t s = 0; s < sample_count; ++s) {
    uint64_t t0 = 0;
    uint64_t t1 = 0;
    mf_benchmark_now_ns(&t0);
    auto res = loaded.kernel.launch(executor, args, launch);
    mf_benchmark_now_ns(&t1);
    if (!res.ok()) {
      std::filesystem::remove_all(temp_elf_dir);
      return 1;
    }
    jit_samples[s] = (t1 > t0) ? (t1 - t0) : 0;
  }

  std::filesystem::remove_all(temp_elf_dir);

  mf_benchmark_emit_metadata_text("benchmark", "cpu_elementwise_throughput");
  mf_benchmark_emit_metadata_u64("element_count", element_count);
  mf_benchmark_emit_metadata_u64("sample_count", sample_count);
  mf_benchmark_emit_metadata_u64("bytes_transferred", element_count * sizeof(float) * 3);

  const uint64_t total_bytes = element_count * sizeof(float) * 3;
  for (uint32_t s = 0; s < sample_count; ++s) {
    mf_benchmark_emit_sample("elementwise_add_f32_interpreter_ns", s, interp_samples[s], "ns");
    mf_benchmark_emit_sample("elementwise_add_f32_jit_ns", s, jit_samples[s], "ns");
    mf_bench_emit_throughput("elementwise_add_f32_jit", s, total_bytes, jit_samples[s]);
  }

  mf_bench_emit_percentiles("elementwise_add_f32_interpreter_ns", interp_samples.data(),
                            sample_count);
  mf_bench_emit_percentiles("elementwise_add_f32_jit_ns", jit_samples.data(), sample_count);

  return 0;
}
