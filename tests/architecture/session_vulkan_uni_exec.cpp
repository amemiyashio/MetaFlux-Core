#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/compiler/kernel_ir.hpp"
#include "metaflux/compute/vulkan_uni/spirv_kernels_blob.hpp"
#include "metaflux/runtime/assembly.hpp"
#include "metaflux/runtime/backend_plugin.hpp"
#include "metaflux/runtime/session.hpp"

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace rt = metaflux::runtime;
namespace be = metaflux::backend;
namespace cm = metaflux::compiler;
namespace vu = metaflux::compute::vulkan_uni;

cm::Kernel build_add_u32_ir() {
  cm::KernelBuilder b("vulkan_uni_cpu_add");
  const auto p_dst = b.add_parameter(cm::ParameterKind::BufferU32);
  const auto p_lhs = b.add_parameter(cm::ParameterKind::BufferU32);
  const auto p_rhs = b.add_parameter(cm::ParameterKind::BufferU32);
  const auto p_n = b.add_parameter(cm::ParameterKind::ScalarU32);

  const auto r_tid = b.add_register(cm::ValueKind::U32);
  const auto r_n = b.add_register(cm::ValueKind::U32);
  const auto r_oob = b.add_register(cm::ValueKind::Predicate);
  const auto r_off = b.add_register(cm::ValueKind::U64);
  const auto r_dst_base = b.add_register(cm::ValueKind::GlobalAddress);
  const auto r_lhs_base = b.add_register(cm::ValueKind::GlobalAddress);
  const auto r_rhs_base = b.add_register(cm::ValueKind::GlobalAddress);
  const auto r_dst_addr = b.add_register(cm::ValueKind::GlobalAddress);
  const auto r_lhs_addr = b.add_register(cm::ValueKind::GlobalAddress);
  const auto r_rhs_addr = b.add_register(cm::ValueKind::GlobalAddress);
  const auto r_a = b.add_register(cm::ValueKind::U32);
  const auto r_b = b.add_register(cm::ValueKind::U32);
  const auto r_sum = b.add_register(cm::ValueKind::U32);

  b.append({cm::Opcode::MoveSpecialU32, r_tid, {}, 0,
            static_cast<std::uint32_t>(cm::SpecialRegister::ThreadIdX), false, cm::kNoValue, false,
            {}});
  b.append({cm::Opcode::LoadParameterU32, r_n, {}, 0, p_n, false, cm::kNoValue, false, {}});
  b.append({cm::Opcode::SetPredicateGeU32, r_oob, {r_tid, r_n, cm::kNoValue}, 2, 0, false,
            cm::kNoValue, false, {}});
  b.append({cm::Opcode::BranchIf, cm::kNoValue, {r_oob, cm::kNoValue, cm::kNoValue}, 1, 15U, false,
            cm::kNoValue, false, {}});
  b.append({cm::Opcode::MultiplyWideU32, r_off, {r_tid, cm::kNoValue, cm::kNoValue}, 1, 4U, false,
            cm::kNoValue, false, {}});
  b.append({cm::Opcode::LoadParameterAddress, r_dst_base, {}, 0, p_dst, false, cm::kNoValue, false,
            {}});
  b.append({cm::Opcode::LoadParameterAddress, r_lhs_base, {}, 0, p_lhs, false, cm::kNoValue, false,
            {}});
  b.append({cm::Opcode::LoadParameterAddress, r_rhs_base, {}, 0, p_rhs, false, cm::kNoValue, false,
            {}});
  b.append({cm::Opcode::AddGlobalAddress, r_dst_addr, {r_dst_base, r_off, cm::kNoValue}, 2, 0,
            false, cm::kNoValue, false, {}});
  b.append({cm::Opcode::AddGlobalAddress, r_lhs_addr, {r_lhs_base, r_off, cm::kNoValue}, 2, 0,
            false, cm::kNoValue, false, {}});
  b.append({cm::Opcode::AddGlobalAddress, r_rhs_addr, {r_rhs_base, r_off, cm::kNoValue}, 2, 0,
            false, cm::kNoValue, false, {}});
  b.append({cm::Opcode::LoadGlobalU32, r_a, {r_lhs_addr, cm::kNoValue, cm::kNoValue}, 1, 0, false,
            cm::kNoValue, false, {}});
  b.append({cm::Opcode::LoadGlobalU32, r_b, {r_rhs_addr, cm::kNoValue, cm::kNoValue}, 1, 0, false,
            cm::kNoValue, false, {}});
  b.append({cm::Opcode::AddU32, r_sum, {r_a, r_b, cm::kNoValue}, 2, 0, false, cm::kNoValue, false,
            {}});
  b.append({cm::Opcode::StoreGlobalU32, cm::kNoValue, {r_dst_addr, r_sum, cm::kNoValue}, 2, 0,
            false, cm::kNoValue, false, {}});
  b.append({cm::Opcode::Return, cm::kNoValue, {}, 0, 0, false, cm::kNoValue, false, {}});
  return b.take_kernel();
}

rt::PluginArtifactBuilder make_spv2_add_builder(const std::string& expected_name) {
  return [expected_name](const cm::Kernel& kernel, std::uint32_t) -> std::optional<rt::PluginArtifact> {
    if (kernel.name != expected_name) {
      return std::nullopt;
    }
    const auto spv = vu::find_embedded_kernel("elementwise_add_i32");
    if (spv.empty()) {
      return std::nullopt;
    }
    return rt::PluginArtifact{std::vector<std::uint8_t>(spv.begin(), spv.end()), 0U};
  };
}

} // namespace

int main(int argc, char** argv) {
  assert(argc == 5);
  const char* native_exec_plugin_path = argv[1];
  const char* vulkan_uni_platform_path = argv[2];
  const char* exec_vulkan_plugin_path = argv[3];
  const char* cpu_platform_path = argv[4];

  // Configure 2-tier exec-native with Layer 2 Vulkan-Uni GPU + Layer 2 CPU platforms.
  const std::string platform_list =
      std::string(vulkan_uni_platform_path) + ":" + std::string(cpu_platform_path);
  assert(setenv("METAFLUX_NATIVE_PLATFORMS", platform_list.c_str(), 1) == 0);

  // Check descriptor contracts on exec-native, platform/vulkan-uni, and execution/vulkan.
  std::string diagnostic;
  {
    auto exec_native = rt::BackendPlugin::load(
        native_exec_plugin_path,
        MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS, diagnostic);
    assert(exec_native && diagnostic.empty());
    const auto d = exec_native->descriptor();
    assert(d.has_value() && d->backend_id == "exec-native");
    assert((d->artifact_formats & MF_BACKEND_ARTIFACT_SPIRV) != 0U);

    auto exec_vk = rt::BackendPlugin::load(
        exec_vulkan_plugin_path,
        MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS, diagnostic);
    assert(exec_vk && diagnostic.empty());
    const auto vd = exec_vk->descriptor();
    assert(vd.has_value() && vd->backend_id == "vulkan-portable");
    assert((vd->artifact_formats & MF_BACKEND_ARTIFACT_SPIRV) != 0U);
  }

  // Assemble ONE runtime::Session exercising ALL 3 Vulkan-Uni execution routes + CPU fallback:
  //   [0] Direct Layer 2:      Session -> libmetaflux_platform_vulkan_uni.so
  //   [1] Refactored Layer 3:  Session -> libmetaflux_exec_vulkan.so -> platform/vulkan-uni
  //   [2] 2-Tier Native GPU:   Session -> libmetaflux_exec_native.so -> libmetaflux_platform_vulkan_uni.so
  //   [3] 2-Tier Native CPU:   Session -> libmetaflux_exec_native.so -> libmetaflux_platform_cpu.so
  rt::PluginProviderOptions specs[4];
  specs[0].provider_id = "direct-vulkan-uni";
  specs[0].library_path = vulkan_uni_platform_path;
  specs[0].device_index = 0U;
  specs[0].artifact_builder = make_spv2_add_builder("direct_vulkan_uni_add");

  specs[1].provider_id = "exec-vulkan-delegated";
  specs[1].library_path = exec_vulkan_plugin_path;
  specs[1].device_index = 0U;
  specs[1].artifact_builder = make_spv2_add_builder("exec_vulkan_add");

  specs[2].provider_id = "exec-native-vulkan-uni";
  specs[2].library_path = native_exec_plugin_path;
  specs[2].device_index = 0U;
  specs[2].artifact_builder = make_spv2_add_builder("native_vulkan_uni_add");

  specs[3].provider_id = "exec-native-cpu";
  specs[3].library_path = native_exec_plugin_path;
  specs[3].device_index = 1U;

  auto registry = rt::make_registry_from_plugins(specs, diagnostic, false);
  assert(registry.has_value() && diagnostic.empty());

  {
    rt::Session session(*registry);
    registry.reset();

    auto verify_gpu_route = [&](const char* kernel_name, const char* expected_provider) {
      cm::Kernel ir;
      ir.name = kernel_name;
      auto prepared = session.prepare(ir, 0U, {});
      assert(prepared && prepared->preferred_backend() == be::BackendKind::Plugin);

      constexpr std::uint32_t kN = 512U;
      std::vector<std::uint32_t> dst(kN, 0U), lhs(kN), rhs(kN);
      for (std::uint32_t i = 0U; i < kN; ++i) {
        lhs[i] = 1000U + i * 3U;
        rhs[i] = 500U + i * 7U;
      }
      be::Argument args[4] = {
          be::BufferArgument{dst, true},
          be::BufferArgument{lhs, false},
          be::BufferArgument{rhs, false},
          kN,
      };
      const auto res =
          session.launch(*prepared, args, be::LaunchDimensions{2U, 256U, 1U, 1U}, {});
      assert(res.ok());
      assert(res.backend == be::BackendKind::Plugin);
      assert(res.executor_name == expected_provider);
      for (std::uint32_t i = 0U; i < kN; ++i) {
        assert(dst[i] == lhs[i] + rhs[i]);
      }
    };

    verify_gpu_route("direct_vulkan_uni_add", "direct-vulkan-uni");
    verify_gpu_route("exec_vulkan_add", "exec-vulkan-delegated");
    verify_gpu_route("native_vulkan_uni_add", "exec-native-vulkan-uni");

    // Verify 2-tier CPU path inside the exact same Session
    const auto cpu_ir = build_add_u32_ir();
    auto cpu_prepared = session.prepare(cpu_ir, 0U, {});
    assert(cpu_prepared && cpu_prepared->preferred_backend() == be::BackendKind::Plugin);
    constexpr std::uint32_t kCpuN = 32U;
    std::vector<std::uint32_t> dst(kCpuN, 0U), lhs(kCpuN), rhs(kCpuN);
    for (std::uint32_t i = 0U; i < kCpuN; ++i) {
      lhs[i] = 10U + i * 2U;
      rhs[i] = 20U + i * 5U;
    }
    be::Argument cpu_args[4] = {
        be::BufferArgument{dst, true},
        be::BufferArgument{lhs, false},
        be::BufferArgument{rhs, false},
        kCpuN,
    };
    const auto cpu_res =
        session.launch(*cpu_prepared, cpu_args, be::LaunchDimensions{1U, kCpuN, 1U, 1U}, {});
    assert(cpu_res.ok());
    assert(cpu_res.executor_name == "exec-native-cpu");
    for (std::uint32_t i = 0U; i < kCpuN; ++i) {
      assert(dst[i] == lhs[i] + rhs[i]);
    }
  }

  unsetenv("METAFLUX_NATIVE_PLATFORMS");
  std::cout
      << "Session -> (direct platform/vulkan-uni + execution/vulkan + 2-tier exec-native->vulkan-uni+cpu) "
         "live execution passed\n";
  return 0;
}
