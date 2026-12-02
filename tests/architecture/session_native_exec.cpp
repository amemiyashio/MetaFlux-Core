#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/backend/amdgpu_rdna3_kfd_direct/native_kernels_blob.hpp"
#include "metaflux/compiler/kernel_ir.hpp"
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

void test_log(void*, std::uint32_t, const char*, std::uint64_t) {}

mf_backend_host_api_v1 make_host() {
  mf_backend_host_api_v1 host{};
  host.abi_version = MF_BACKEND_ABI_VERSION_1;
  host.struct_size = sizeof(host);
  host.host_context = nullptr;
  host.log = test_log;
  host.extensions = nullptr;
  return host;
}

std::vector<std::uint8_t> make_hsaco_envelope(const std::string& symbol_name,
                                              const unsigned char* elf_bytes,
                                              std::size_t elf_size) {
  constexpr char kMagic[8] = {'M', 'F', 'H', 'S', 'A', 'C', 'O', '\0'};
  const auto name_len = static_cast<std::uint32_t>(symbol_name.size());
  std::vector<std::uint8_t> out;
  out.reserve(12U + name_len + elf_size);
  out.insert(out.end(), reinterpret_cast<const std::uint8_t*>(kMagic),
             reinterpret_cast<const std::uint8_t*>(kMagic) + 8U);
  const auto* len_ptr = reinterpret_cast<const std::uint8_t*>(&name_len);
  out.insert(out.end(), len_ptr, len_ptr + sizeof(name_len));
  out.insert(out.end(), reinterpret_cast<const std::uint8_t*>(symbol_name.data()),
             reinterpret_cast<const std::uint8_t*>(symbol_name.data()) + name_len);
  out.insert(out.end(), elf_bytes, elf_bytes + elf_size);
  return out;
}

cm::Kernel build_add_u32_ir() {
  cm::KernelBuilder b("native_exec_cpu_add");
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

} // namespace

int main(int argc, char** argv) {
  assert(argc == 4);
  const char* native_exec_plugin_path = argv[1];
  const char* amd_driver_plugin_path = argv[2];
  const char* cpu_driver_plugin_path = argv[3];

  // 1. Verify exec-native descriptor and honest zero-device behavior when
  //    METAFLUX_NATIVE_PLATFORMS is unset (proves zero hardcoded platform links).
  unsetenv("METAFLUX_NATIVE_PLATFORMS");
  std::string diagnostic;
  auto exec_plugin = rt::BackendPlugin::load(
      native_exec_plugin_path,
      MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS, diagnostic);
  assert(exec_plugin && diagnostic.empty());
  const auto desc = exec_plugin->descriptor();
  assert(desc.has_value());
  assert(desc->backend_id == "exec-native");
  assert(desc->backend_class == rt::BackendClass::NativeHardware);
  assert(desc->device_kind == rt::BackendDeviceKind::Unknown);
  assert(desc->target_arch == rt::BackendTargetArch::Generic);
  assert(desc->argument_format == MF_BACKEND_ARG_FORMAT_PACKED_48B);
  assert((desc->artifact_formats & MF_BACKEND_ARTIFACT_AMD_HSACO) != 0U);
  assert((desc->artifact_formats & MF_BACKEND_ARTIFACT_KERNEL_IR) != 0U);

  {
    auto empty_inst = exec_plugin->create(make_host(), diagnostic);
    assert(empty_inst && diagnostic.empty());
    std::uint32_t count = 99U;
    assert(empty_inst->api().enumerate_devices(empty_inst->handle(), &count, nullptr) ==
           MF_BACKEND_SUCCESS);
    assert(count == 0U);
    mf_backend_context_v1 ctx = 0U;
    assert(empty_inst->api().create_context(empty_inst->handle(), 0U, &ctx) ==
           MF_BACKEND_UNSUPPORTED);
  }

  // 2. Configure METAFLUX_NATIVE_PLATFORMS with both Layer 2 hardware platform
  //    plugins (AMD RDNA3 KFD GPU + CPU) and verify runtime device aggregation.
  const std::string driver_list =
      std::string(amd_driver_plugin_path) + ":" + std::string(cpu_driver_plugin_path);
  assert(setenv("METAFLUX_NATIVE_PLATFORMS", driver_list.c_str(), 1) == 0);

  std::uint32_t amd_dev_idx = 0U;
  std::uint32_t cpu_dev_idx = 0U;
  {
    auto probe_inst = exec_plugin->create(make_host(), diagnostic);
    assert(probe_inst && diagnostic.empty());
    std::uint32_t count = 0U;
    assert(probe_inst->api().enumerate_devices(probe_inst->handle(), &count, nullptr) ==
           MF_BACKEND_SUCCESS);
    assert(count >= 2U);
    std::vector<mf_backend_device_info_v1> infos(count);
    for (auto& info : infos) {
      info.struct_size = static_cast<std::uint32_t>(sizeof(mf_backend_device_info_v1));
    }
    assert(probe_inst->api().enumerate_devices(probe_inst->handle(), &count, infos.data()) ==
           MF_BACKEND_SUCCESS);
    assert(count >= 2U);
    amd_dev_idx = 0U;
    cpu_dev_idx = count - 1U;
    assert(std::strcmp(reinterpret_cast<const char*>(infos[cpu_dev_idx].display_name),
                       "MetaFlux CPU") == 0);
  }
  exec_plugin.reset();

  // 3. Assemble ONE runtime::Session over the single zero-link exec-native
  //    plugin targeting both aggregated Layer 2 drivers (AMD GPU + CPU).
  rt::PluginProviderOptions specs[2];
  specs[0].provider_id = "exec-native-amd";
  specs[0].library_path = native_exec_plugin_path;
  specs[0].device_index = amd_dev_idx;
  specs[0].artifact_builder = [](const cm::Kernel& kernel,
                                 std::uint32_t) -> std::optional<rt::PluginArtifact> {
    if (kernel.name != "elementwise_add_i32")
      return std::nullopt;
    return rt::PluginArtifact{
        make_hsaco_envelope("elementwise_add_i32.kd",
                            g_amdgpu_rdna3_kfd_direct_kernels_hsaco,
                            g_amdgpu_rdna3_kfd_direct_kernels_hsaco_size),
        0U};
  };

  specs[1].provider_id = "exec-native-cpu";
  specs[1].library_path = native_exec_plugin_path;
  specs[1].device_index = cpu_dev_idx;
  // Auto-selects the built-in Kernel IR serializer because exec-native advertises
  // MF_BACKEND_ARTIFACT_KERNEL_IR and translates PACKED_48B -> CPU_BLOCK_V1.

  auto registry = rt::make_registry_from_plugins(specs, diagnostic, false);
  assert(registry.has_value() && diagnostic.empty());

  {
    rt::Session session(*registry);
    registry.reset();

    // 3a. Execute HSACO kernel on live AMD RDNA3 GPU via Session -> exec-native -> amd-kfd driver.
    cm::Kernel amd_ir;
    amd_ir.name = "elementwise_add_i32";
    auto amd_kernel = session.prepare(amd_ir, 0U, {});
    assert(amd_kernel && amd_kernel->preferred_backend() == be::BackendKind::Plugin);

    constexpr std::uint32_t kN = 256U;
    std::vector<std::uint32_t> dst(kN, 0U), lhs(kN), rhs(kN);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      lhs[i] = 2000U + i * 5U;
      rhs[i] = 300U + i * 11U;
    }
    be::Argument amd_args[4] = {
        be::BufferArgument{dst, true},
        be::BufferArgument{lhs, false},
        be::BufferArgument{rhs, false},
        kN,
    };
    const auto amd_res =
        session.launch(*amd_kernel, amd_args, be::LaunchDimensions{1U, 256U, 1U, 1U}, {});
    assert(amd_res.ok());
    assert(amd_res.backend == be::BackendKind::Plugin);
    assert(amd_res.executor_name == "exec-native-amd");
    for (std::uint32_t i = 0U; i < kN; ++i) {
      assert(dst[i] == lhs[i] + rhs[i]);
    }

    // 3a-async. P0.4: Persistent DeviceBuffer + 64-step chained launch_async over 2-tier exec-native.
    {
      const std::uint64_t bytes = static_cast<std::uint64_t>(kN) * sizeof(std::uint32_t);
      auto d_cur = session.allocate_buffer(*amd_kernel, bytes, 256U);
      auto d_nxt = session.allocate_buffer(*amd_kernel, bytes, 256U);
      auto d_inc = session.allocate_buffer(*amd_kernel, bytes, 256U);
      assert(d_cur.valid() && d_nxt.valid() && d_inc.valid());
      assert(d_cur.mapped_ptr() != nullptr && d_cur.device_address() != 0U);
      assert(d_cur.upload(lhs.data(), bytes) == MF_SHARED_SUCCESS);
      assert(d_inc.upload(rhs.data(), bytes) == MF_SHARED_SUCCESS);

      constexpr std::uint32_t kSteps = 64U;
      for (std::uint32_t step = 0U; step < kSteps; ++step) {
        const bool even = (step % 2U) == 0U;
        be::Argument step_args[4] = {
            (even ? d_nxt : d_cur).arg(true),
            (even ? d_cur : d_nxt).arg(false),
            d_inc.arg(false),
            kN,
        };
        const auto ares = session.launch_async(*amd_kernel, step_args,
                                               be::LaunchDimensions{1U, 256U, 1U, 1U}, {},
                                               be::LaunchMode::Async);
        assert(ares.ok() && ares.executor_name == "exec-native-amd");
      }
      assert(session.synchronize() == MF_SHARED_SUCCESS);
      std::vector<std::uint32_t> async_out(kN, 0U);
      assert(d_cur.download(async_out.data(), bytes) == MF_SHARED_SUCCESS);
      for (std::uint32_t i = 0U; i < kN; ++i) {
        assert(async_out[i] == lhs[i] + kSteps * rhs[i]);
      }
    }

    // 3b. Execute Kernel IR on CPU driver via Session -> exec-native -> cpu driver (translating
    //     PACKED_48B -> CPU_BLOCK_V1 and emulating events cleanly).
    const auto cpu_ir = build_add_u32_ir();
    auto cpu_kernel = session.prepare(cpu_ir, 0U, {});
    assert(cpu_kernel && cpu_kernel->preferred_backend() == be::BackendKind::Plugin);

    constexpr std::uint32_t kCpuN = 16U;
    std::vector<std::uint32_t> cpu_dst(kCpuN, 0U), cpu_lhs(kCpuN), cpu_rhs(kCpuN);
    for (std::uint32_t i = 0U; i < kCpuN; ++i) {
      cpu_lhs[i] = 40U + i * 3U;
      cpu_rhs[i] = 90U + i * 7U;
    }
    be::Argument cpu_args[4] = {
        be::BufferArgument{cpu_dst, true},
        be::BufferArgument{cpu_lhs, false},
        be::BufferArgument{cpu_rhs, false},
        kCpuN,
    };
    const auto cpu_res =
        session.launch(*cpu_kernel, cpu_args, be::LaunchDimensions{1U, kCpuN, 1U, 1U}, {});
    assert(cpu_res.ok());
    assert(cpu_res.backend == be::BackendKind::Plugin);
    assert(cpu_res.executor_name == "exec-native-cpu");
    for (std::uint32_t i = 0U; i < kCpuN; ++i) {
      assert(cpu_dst[i] == cpu_lhs[i] + cpu_rhs[i]);
    }
  }

  unsetenv("METAFLUX_NATIVE_PLATFORMS");
  std::cout << "2-tier double-plugin Session -> libmetaflux_exec_native.so -> "
               "(libmetaflux_platform_amd_kfd.so + libmetaflux_platform_cpu.so) live execution passed\n";
  return 0;
}
