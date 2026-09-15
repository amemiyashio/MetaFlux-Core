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

std::string load_layernorm_ptx() {
  std::filesystem::path cur = std::filesystem::current_path();
  for (int i = 0; i < 6; ++i) {
    const auto candidate =
        cur / "plugins/compat/cuda/abi/driver/profiles/pytorch-cuda-cpu-v1/layernorm-f32.ptx";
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
  return {};
}

} // namespace

int main(int argc, char** argv) {
  uint32_t rows = 512;
  uint32_t cols = 768;
  uint32_t warmup_count = 5;
  uint32_t sample_count = 20;

  if (argc >= 2 && mf_benchmark_parse_u32(argv[1], &rows) != 0) {
    std::fprintf(stderr, "usage: %s [ROWS] [COLS] [WARMUP] [SAMPLES]\n", argv[0]);
    return 2;
  }
  if (argc >= 3 && mf_benchmark_parse_u32(argv[2], &cols) != 0) {
    std::fprintf(stderr, "usage: %s [ROWS] [COLS] [WARMUP] [SAMPLES]\n", argv[0]);
    return 2;
  }

  const std::string ptx = load_layernorm_ptx();
  if (ptx.empty()) {
    std::fprintf(stderr, "layernorm-f32.ptx not found; skipping layernorm benchmark\n");
    return 0; // Skip gracefully if fixture not present
  }

  const auto parsed = metaflux::compiler::ptx::parse(ptx);
  if (!parsed.ok()) {
    std::fprintf(stderr, "Failed to parse layernorm PTX\n");
    return 1;
  }

  const auto& kernel = *parsed.kernel;
  const auto compile_options = compiler::host_compile_options();
  const auto compile_res = compiler::compile_kernel(kernel, compile_options);
  if (!compile_res.ok()) {
    std::fprintf(stderr, "Failed to compile layernorm kernel\n");
    return 1;
  }

  const auto temp_elf_dir = std::filesystem::temp_directory_path() / "mf_bench_layernorm";
  std::filesystem::create_directories(temp_elf_dir);
  const auto temp_elf_path = temp_elf_dir / "layernorm_f32.so";
  {
    std::ofstream elf_file(temp_elf_path, std::ios::binary);
    elf_file.write(reinterpret_cast<const char*>(compile_res.artifact->elf.data()),
                   static_cast<std::streamsize>(compile_res.artifact->elf.size()));
  }

  std::vector<CompiledParameterKind> param_kinds;
  for (const auto& p : kernel.parameters) {
    switch (p.kind) {
      case metaflux::compiler::ParameterKind::BufferU32:
        param_kinds.push_back(CompiledParameterKind::BufferU32);
        break;
      case metaflux::compiler::ParameterKind::ScalarU32:
        param_kinds.push_back(CompiledParameterKind::ScalarU32);
        break;
      case metaflux::compiler::ParameterKind::ScalarF32:
        param_kinds.push_back(CompiledParameterKind::ScalarF32);
        break;
      case metaflux::compiler::ParameterKind::ScalarF64:
        param_kinds.push_back(CompiledParameterKind::ScalarF64);
        break;
    }
  }

  CompiledKernelSignature sig{
      .parameters = param_kinds,
      .uses_floating_point = true,
  };

  auto loaded = load_compiled_kernel(temp_elf_path, compile_res.artifact->elf_sha256, sig);
  if (!loaded.kernel.valid()) {
    std::fprintf(stderr, "Failed to load layernorm compiled kernel: %s\n",
                 loaded.diagnostic.c_str());
    std::filesystem::remove_all(temp_elf_dir);
    return 1;
  }

  const uint32_t total_elements = rows * cols;
  std::vector<float> input(total_elements, 1.0f);
  std::vector<float> gamma(cols, 1.0f);
  std::vector<float> beta(cols, 0.0f);
  std::vector<float> output(total_elements, 0.0f);

  std::vector<Argument> args;
  // destination, input, gamma, beta, N, eps, has_gamma, has_beta, M
  args.push_back(BufferArgument{
      .words = std::span<uint32_t>(reinterpret_cast<uint32_t*>(output.data()), total_elements),
      .writable = true,
  });
  args.push_back(BufferArgument{
      .words = std::span<uint32_t>(reinterpret_cast<uint32_t*>(input.data()), total_elements),
      .writable = false,
  });
  args.push_back(BufferArgument{
      .words = std::span<uint32_t>(reinterpret_cast<uint32_t*>(gamma.data()), cols),
      .writable = false,
  });
  args.push_back(BufferArgument{
      .words = std::span<uint32_t>(reinterpret_cast<uint32_t*>(beta.data()), cols),
      .writable = false,
  });
  args.push_back(cols);
  args.push_back(Float32Argument{.bits = 0x3727c5acU /* 1e-5f */});
  args.push_back(1u);
  args.push_back(1u);
  args.push_back(rows);

  LaunchDimensions launch{
      .grid_x = (rows + 255) / 256,
      .block_x = 256,
      .grid_y = 1,
      .block_y = 1,
  };

  CpuExecutor executor;
  for (uint32_t w = 0; w < warmup_count; ++w) {
    auto res = loaded.kernel.launch(executor, args, launch);
    if (!res.ok()) {
      std::fprintf(stderr, "Layernorm warmup launch failed\n");
      std::filesystem::remove_all(temp_elf_dir);
      return 1;
    }
  }

  std::vector<uint64_t> samples(sample_count);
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
    samples[s] = (t1 > t0) ? (t1 - t0) : 0;
  }

  std::filesystem::remove_all(temp_elf_dir);

  mf_benchmark_emit_metadata_text("benchmark", "cpu_layernorm_throughput");
  mf_benchmark_emit_metadata_u64("rows", rows);
  mf_benchmark_emit_metadata_u64("cols", cols);
  mf_benchmark_emit_metadata_u64("sample_count", sample_count);

  for (uint32_t s = 0; s < sample_count; ++s) {
    mf_benchmark_emit_sample("layernorm_f32_jit_ns", s, samples[s], "ns");
  }

  mf_bench_emit_percentiles("layernorm_f32_jit_ns", samples.data(), sample_count);
  return 0;
}
