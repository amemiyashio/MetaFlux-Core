#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/compiler/kernel_ir.hpp"
#include "metaflux/runtime/assembly.hpp"
#include "metaflux/runtime/session.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace rt = metaflux::runtime;
namespace be = metaflux::backend;
namespace cm = metaflux::compiler;

constexpr const char* kVecAddPtx =
    ".version 7.0\n"
    ".target sm_80\n"
    ".address_size 64\n"
    ".visible .entry vec_add(\n"
    "  .param .u64 a,\n"
    "  .param .u64 b,\n"
    "  .param .u64 c,\n"
    "  .param .u32 n\n"
    ") {\n"
    "  ret;\n"
    "}\n";

std::uint32_t f32_to_bits(float v) {
  std::uint32_t bits = 0U;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

float bits_to_f32(std::uint32_t bits) {
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

mf_shared_status_v1 cpu_marker_launch(void* state, std::span<const be::Argument>,
                                      be::LaunchDimensions, std::stop_token) {
  if (state != nullptr)
    ++(*static_cast<int*>(state));
  return MF_SHARED_SUCCESS;
}

rt::PluginArtifactBuilder make_vec_add_adapter() {
  return [](const cm::Kernel& kernel, std::uint32_t) -> std::optional<rt::PluginArtifact> {
    if (kernel.name != "vec_add")
      return std::nullopt;
    const auto* begin = reinterpret_cast<const std::uint8_t*>(kVecAddPtx);
    return rt::PluginArtifact{std::vector<std::uint8_t>(begin, begin + std::strlen(kVecAddPtx)),
                              0U};
  };
}

void test_absent_driver_rejected(const char* plugin_path) {
  assert(setenv("METAFLUX_GPU_PASSTHROUGH_DRIVER",
                "/nonexistent/metaflux-session-missing-driver.so", 1) == 0);
  std::string diagnostic;
  rt::PluginProviderOptions opts;
  opts.provider_id = "passthrough-cuda";
  opts.library_path = plugin_path;
  opts.artifact_builder = make_vec_add_adapter();
  auto provider = rt::make_plugin_provider(std::move(opts), diagnostic);
  assert(!provider);
  assert(!diagnostic.empty());
}

void test_session_plugin_end_to_end(const char* plugin_path, const char* mock_driver_path) {
  assert(setenv("METAFLUX_GPU_PASSTHROUGH_DRIVER", mock_driver_path, 1) == 0);
  unsetenv("MOCK_CUDA_FAIL_LAUNCH");
  unsetenv("MOCK_CUDA_FAIL_SYNC");
  unsetenv("MOCK_CUDA_BUSY_STREAM");
  unsetenv("MOCK_CUDA_BUSY_EVENT");

  std::string diagnostic;
  rt::PluginProviderOptions opts;
  opts.provider_id = "passthrough-cuda";
  opts.library_path = plugin_path;
  opts.artifact_builder = make_vec_add_adapter();

  auto plugin_provider = rt::make_plugin_provider(std::move(opts), diagnostic);
  assert(plugin_provider && diagnostic.empty());

  void* mock_probe = dlopen(mock_driver_path, RTLD_NOW | RTLD_NOLOAD);
  assert(mock_probe != nullptr);
  using IntQueryFn = int (*)();
  auto live_resources = reinterpret_cast<IntQueryFn>(dlsym(mock_probe, "mock_cuda_live_resources"));
  auto destroy_order_ok =
      reinterpret_cast<IntQueryFn>(dlsym(mock_probe, "mock_cuda_destroy_order_ok"));
  assert(live_resources && destroy_order_ok);

  int cpu_calls = 0;
  {
    rt::ProviderRegistry registry;
    assert(registry.add(std::move(plugin_provider), diagnostic));
    assert(registry.add(rt::make_cpu_provider(), diagnostic));

    rt::Session session(registry);

    // 1. Supported kernel routes to the dynamic plugin provider and produces exact output.
    cm::Kernel vec_add_ir;
    vec_add_ir.name = "vec_add";
    rt::CpuKernel cpu_fallback{&cpu_calls, cpu_marker_launch, "cpu-marker", true, {}};
    auto kernel = session.prepare(vec_add_ir, 0U, cpu_fallback);
    assert(kernel);
    assert(kernel->preferred_backend() == be::BackendKind::Plugin);

    constexpr std::uint32_t kN = 32U;
    std::vector<std::uint32_t> words_a(kN), words_b(kN), words_c(kN, 0U);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      words_a[i] = f32_to_bits(static_cast<float>(i) * 1.25f + 0.5f);
      words_b[i] = f32_to_bits(static_cast<float>(i) * 0.75f - 2.0f);
    }

    be::Argument args[4] = {
        be::BufferArgument{words_a, false},
        be::BufferArgument{words_b, false},
        be::BufferArgument{words_c, true},
        kN,
    };
    const auto res = session.launch(*kernel, args, be::LaunchDimensions{1U, kN, 1U, 1U}, {});
    assert(res.ok());
    assert(res.backend == be::BackendKind::Plugin);
    assert(res.executor_name == "passthrough-cuda");
    assert(res.memory_active);
    assert(cpu_calls == 0);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      const float expected = bits_to_f32(words_a[i]) + bits_to_f32(words_b[i]);
      assert(std::fabs(bits_to_f32(words_c[i]) - expected) < 1e-6f);
    }

    // 2. Failure after launch admission MUST NOT silently retry CPU fallback.
    setenv("MOCK_CUDA_FAIL_LAUNCH", "1", 1);
    const auto fail_res = session.launch(*kernel, args, be::LaunchDimensions{1U, kN, 1U, 1U}, {});
    unsetenv("MOCK_CUDA_FAIL_LAUNCH");
    assert(!fail_res.ok());
    assert(fail_res.status == MF_SHARED_DEVICE_LOST);
    assert(fail_res.backend == be::BackendKind::Plugin);
    assert(cpu_calls == 0);

    // 3. Unsupported kernel falls through cleanly to CPU provider at prepare time.
    cm::Kernel cpu_only_ir;
    cpu_only_ir.name = "cpu_only_kernel";
    auto cpu_kernel = session.prepare(cpu_only_ir, 0U, cpu_fallback);
    assert(cpu_kernel);
    assert(cpu_kernel->preferred_backend() == be::BackendKind::Cpu);
    const auto cpu_res =
        session.launch(*cpu_kernel, args, be::LaunchDimensions{1U, 1U, 1U, 1U}, {});
    assert(cpu_res.ok());
    assert(cpu_res.backend == be::BackendKind::Cpu);
    assert(cpu_calls == 1);
  }

  // Once Session, Kernel and ProviderRegistry leave scope, every module, queue,
  // context and instance resource must be reclaimed in strict dependency order.
  assert(live_resources() == 0);
  assert(destroy_order_ok() == 1);
  assert(dlclose(mock_probe) == 0);
}

} // namespace

int main(int argc, char** argv) {
  assert(argc == 3);
  test_absent_driver_rejected(argv[1]);
  test_session_plugin_end_to_end(argv[1], argv[2]);
  std::cout << "Session-to-dynamic-plugin provider execution, non-retry failure semantics, "
               "fallback and ordered teardown passed\n";
  return 0;
}
