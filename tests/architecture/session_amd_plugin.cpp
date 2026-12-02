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
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace rt = metaflux::runtime;
namespace be = metaflux::backend;
namespace cm = metaflux::compiler;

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
  cm::KernelBuilder b("cpu_fallback_add");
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
  assert(argc == 3);
  const char* amd_plugin_path = argv[1];
  const char* cpu_plugin_path = argv[2];

  // 1. Verify self-describing AMD KFD plugin descriptor via BackendPlugin::load.
  std::string diagnostic;
  auto amd_plugin = rt::BackendPlugin::load(
      amd_plugin_path, MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS,
      diagnostic);
  assert(amd_plugin && diagnostic.empty());
  const auto desc = amd_plugin->descriptor();
  assert(desc.has_value());
  assert(desc->backend_id == "amd-kfd");
  assert(desc->backend_class == rt::BackendClass::NativeHardware);
  assert(desc->device_kind == rt::BackendDeviceKind::Gpu);
  assert(desc->target_arch == rt::BackendTargetArch::AmdRdna3);
  assert(desc->argument_format == MF_BACKEND_ARG_FORMAT_PACKED_48B);
  assert((desc->artifact_formats & MF_BACKEND_ARTIFACT_AMD_HSACO) != 0U);
  amd_plugin.reset();

  // 2. Assemble a pure-plugin Session (amd-kfd [NATIVE_HARDWARE] + cpu-reference [HOST_REFERENCE]).
  rt::PluginProviderOptions specs[2];
  specs[0].library_path = amd_plugin_path;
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
  specs[1].library_path = cpu_plugin_path;

  auto registry = rt::make_registry_from_plugins(specs, diagnostic, false);
  assert(registry.has_value() && diagnostic.empty());

  rt::Session session(*registry);

  // 3. Execute elementwise_add_i32 on live AMD RDNA3 hardware through the dynamic plugin.
  cm::Kernel amd_ir;
  amd_ir.name = "elementwise_add_i32";
  auto amd_kernel = session.prepare(amd_ir, 0U, {});
  assert(amd_kernel && amd_kernel->preferred_backend() == be::BackendKind::Plugin);

  constexpr std::uint32_t kN = 256U;
  std::vector<std::uint32_t> dst(kN, 0U), lhs(kN), rhs(kN);
  for (std::uint32_t i = 0U; i < kN; ++i) {
    lhs[i] = 1000U + i * 7U;
    rhs[i] = 500U + i * 13U;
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
  assert(amd_res.executor_name == "amd-kfd");
  for (std::uint32_t i = 0U; i < kN; ++i) {
    assert(dst[i] == lhs[i] + rhs[i]);
  }

  // 3b. P0.4: Persistent DeviceBuffer + 64-step chained launch_async + single synchronize on live RDNA3.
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
      assert(ares.ok() && ares.executor_name == "amd-kfd");
    }
    assert(session.synchronize() == MF_SHARED_SUCCESS);
    std::vector<std::uint32_t> async_out(kN, 0U);
    assert(d_cur.download(async_out.data(), bytes) == MF_SHARED_SUCCESS);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      assert(async_out[i] == lhs[i] + kSteps * rhs[i]);
    }

    // Independent AsyncNoBarrier dispatches to disjoint outputs, single synchronize.
    auto d_out0 = session.allocate_buffer(*amd_kernel, bytes, 256U);
    auto d_out1 = session.allocate_buffer(*amd_kernel, bytes, 256U);
    assert(d_out0.valid() && d_out1.valid());
    be::Argument nb0[4] = {d_out0.arg(true), d_cur.arg(false), d_inc.arg(false), kN};
    be::Argument nb1[4] = {d_out1.arg(true), d_cur.arg(false), d_inc.arg(false), kN};
    assert(session
               .launch_async(*amd_kernel, nb0, be::LaunchDimensions{1U, 256U, 1U, 1U}, {},
                             be::LaunchMode::AsyncNoBarrier)
               .ok());
    assert(session
               .launch_async(*amd_kernel, nb1, be::LaunchDimensions{1U, 256U, 1U, 1U}, {},
                             be::LaunchMode::AsyncNoBarrier)
               .ok());
    assert(session.synchronize() == MF_SHARED_SUCCESS);
    std::vector<std::uint32_t> out0(kN, 0U), out1(kN, 0U);
    assert(d_out0.download(out0.data(), bytes) == MF_SHARED_SUCCESS);
    assert(d_out1.download(out1.data(), bytes) == MF_SHARED_SUCCESS);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      const std::uint32_t expected = lhs[i] + (kSteps + 1U) * rhs[i];
      assert(out0[i] == expected && out1[i] == expected);
    }
  }

  // 4. Verify non-AMD Kernel IR falls through seamlessly to cpu-reference dynamic plugin.
  const auto cpu_ir = build_add_u32_ir();
  auto cpu_kernel = session.prepare(cpu_ir, 0U, {});
  assert(cpu_kernel && cpu_kernel->preferred_backend() == be::BackendKind::Plugin);
  std::vector<std::uint32_t> cpu_dst(16U, 0U), cpu_lhs(16U), cpu_rhs(16U);
  for (std::uint32_t i = 0U; i < 16U; ++i) {
    cpu_lhs[i] = i + 10U;
    cpu_rhs[i] = i * 2U + 3U;
  }
  be::Argument cpu_args[4] = {
      be::BufferArgument{cpu_dst, true},
      be::BufferArgument{cpu_lhs, false},
      be::BufferArgument{cpu_rhs, false},
      16U,
  };
  const auto cpu_res =
      session.launch(*cpu_kernel, cpu_args, be::LaunchDimensions{1U, 16U, 1U, 1U}, {});
  assert(cpu_res.ok());
  assert(cpu_res.executor_name == "cpu-reference");
  for (std::uint32_t i = 0U; i < 16U; ++i) {
    assert(cpu_dst[i] == cpu_lhs[i] + cpu_rhs[i]);
  }

  std::cout << "Live AMD RDNA3 KFD dynamic platform plugin (libmetaflux_platform_amd_kfd.so) + CPU "
               "platform plugin Session execution passed\n";
  return 0;
}
