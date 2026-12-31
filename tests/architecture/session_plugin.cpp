#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/compiler/ir/kernel_ir.hpp"
#include "metaflux/runtime/assembly.hpp"
#include "metaflux/runtime/backend_plugin.hpp"
#include "metaflux/runtime/session.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <optional>
#include <string>
#include <unordered_map>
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

cm::Kernel build_add_u32_kernel() {
  cm::KernelBuilder b("add_u32_ir");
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
  auto kernel = b.take_kernel();
  const auto ser = cm::serialize_kernel(kernel);
  assert(ser.ok());
  return kernel;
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

void test_plugin_descriptors(const char* nvidia_plugin_path, const char* cpu_plugin_path) {
  std::string diagnostic;
  auto nv = rt::BackendPlugin::load(
      nvidia_plugin_path, MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS,
      diagnostic);
  assert(nv && diagnostic.empty());
  const auto nv_desc = nv->descriptor();
  assert(nv_desc.has_value());
  assert(nv_desc->backend_id == "nvidia-cuda");
  assert(nv_desc->backend_class == rt::BackendClass::NativeHardware);
  assert(nv_desc->device_kind == rt::BackendDeviceKind::Gpu);
  assert(nv_desc->target_arch == rt::BackendTargetArch::NvidiaCuda);
  assert(nv_desc->argument_format == MF_BACKEND_ARG_FORMAT_PACKED_48B);
  assert((nv_desc->artifact_formats & MF_BACKEND_ARTIFACT_PTX) != 0U);

  auto cpu =
      rt::BackendPlugin::load(cpu_plugin_path, MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY,
                              diagnostic);
  assert(cpu && diagnostic.empty());
  const auto cpu_desc = cpu->descriptor();
  assert(cpu_desc.has_value());
  assert(cpu_desc->backend_id == "cpu-reference");
  assert(cpu_desc->backend_class == rt::BackendClass::HostReference);
  assert(cpu_desc->device_kind == rt::BackendDeviceKind::Cpu);
  assert(cpu_desc->target_arch == rt::BackendTargetArch::Generic);
  assert(cpu_desc->argument_format == MF_BACKEND_ARG_FORMAT_CPU_BLOCK_V1);
  assert((cpu_desc->artifact_formats & MF_BACKEND_ARTIFACT_KERNEL_IR) != 0U);
}

void test_absent_driver_rejected_and_optional_skipped(const char* nvidia_plugin_path,
                                                     const char* cpu_plugin_path) {
  assert(setenv("METAFLUX_GPU_PASSTHROUGH_DRIVER",
                "/nonexistent/metaflux-session-missing-driver.so", 1) == 0);
  std::string diagnostic;
  rt::PluginProviderOptions strict_opts;
  strict_opts.library_path = nvidia_plugin_path;
  strict_opts.artifact_builder = make_vec_add_adapter();
  assert(!rt::make_plugin_provider(strict_opts, diagnostic));
  assert(!diagnostic.empty());

  // In a multi-plugin registry, marking nvidia-cuda optional cleanly falls back to
  // the self-describing cpu-reference dynamic plugin with zero static providers.
  rt::PluginProviderOptions specs[2];
  specs[0].library_path = nvidia_plugin_path;
  specs[0].optional = true;
  specs[0].artifact_builder = make_vec_add_adapter();
  specs[1].library_path = cpu_plugin_path;
  specs[1].optional = false;
  auto registry = rt::make_registry_from_plugins(specs, diagnostic, false);
  assert(registry.has_value() && diagnostic.empty());

  rt::Session session(*registry);
  const auto ir = build_add_u32_kernel();
  auto kernel = session.prepare(ir, 0U, {});
  assert(kernel && kernel->preferred_backend() == be::BackendKind::Plugin);

  constexpr std::uint32_t kN = 16U;
  std::vector<std::uint32_t> dst(kN, 0U), lhs(kN), rhs(kN);
  for (std::uint32_t i = 0U; i < kN; ++i) {
    lhs[i] = 100U + i;
    rhs[i] = 20U * i + 7U;
  }
  be::Argument args[4] = {
      be::BufferArgument{dst, true},
      be::BufferArgument{lhs, false},
      be::BufferArgument{rhs, false},
      kN,
  };
  const auto res = session.launch(*kernel, args, be::LaunchDimensions{1U, kN, 1U, 1U}, {});
  assert(res.ok());
  assert(res.backend == be::BackendKind::Plugin);
  assert(res.executor_name == "cpu-reference");
  for (std::uint32_t i = 0U; i < kN; ++i) {
    assert(dst[i] == lhs[i] + rhs[i]);
  }
}

void test_multi_plugin_session_end_to_end(const char* nvidia_plugin_path,
                                          const char* mock_driver_path,
                                          const char* cpu_plugin_path) {
  assert(setenv("METAFLUX_GPU_PASSTHROUGH_DRIVER", mock_driver_path, 1) == 0);
  unsetenv("MOCK_CUDA_FAIL_LAUNCH");
  unsetenv("MOCK_CUDA_FAIL_SYNC");
  unsetenv("MOCK_CUDA_BUSY_STREAM");
  unsetenv("MOCK_CUDA_BUSY_EVENT");

  std::string diagnostic;
  rt::PluginProviderOptions specs[2];
  specs[0].library_path = nvidia_plugin_path;
  specs[0].artifact_builder = make_vec_add_adapter();
  specs[1].library_path = cpu_plugin_path;

  auto registry = rt::make_registry_from_plugins(specs, diagnostic, false);
  assert(registry.has_value() && diagnostic.empty());

  void* mock_probe = dlopen(mock_driver_path, RTLD_NOW | RTLD_NOLOAD);
  assert(mock_probe != nullptr);
  using IntQueryFn = int (*)();
  auto live_resources = reinterpret_cast<IntQueryFn>(dlsym(mock_probe, "mock_cuda_live_resources"));
  auto destroy_order_ok =
      reinterpret_cast<IntQueryFn>(dlsym(mock_probe, "mock_cuda_destroy_order_ok"));
  assert(live_resources && destroy_order_ok);

  {
    rt::Session session(*registry);
    registry.reset();

    // 1. PTX kernel routes to nvidia-cuda [NATIVE_HARDWARE] dynamic plugin.
    cm::Kernel vec_add_ir;
    vec_add_ir.name = "vec_add";
    auto nv_kernel = session.prepare(vec_add_ir, 0U, {});
    assert(nv_kernel && nv_kernel->preferred_backend() == be::BackendKind::Plugin);

    constexpr std::uint32_t kN = 32U;
    std::vector<std::uint32_t> words_a(kN), words_b(kN), words_c(kN, 0U);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      words_a[i] = f32_to_bits(static_cast<float>(i) * 1.25f + 0.5f);
      words_b[i] = f32_to_bits(static_cast<float>(i) * 0.75f - 2.0f);
    }
    be::Argument nv_args[4] = {
        be::BufferArgument{words_a, false},
        be::BufferArgument{words_b, false},
        be::BufferArgument{words_c, true},
        kN,
    };
    const auto nv_res =
        session.launch(*nv_kernel, nv_args, be::LaunchDimensions{1U, kN, 1U, 1U}, {});
    assert(nv_res.ok());
    assert(nv_res.executor_name == "nvidia-cuda");
    for (std::uint32_t i = 0U; i < kN; ++i) {
      const float expected = bits_to_f32(words_a[i]) + bits_to_f32(words_b[i]);
      assert(std::fabs(bits_to_f32(words_c[i]) - expected) < 1e-6f);
    }

    // 2. Failure after launch MUST NOT silently retry the lower-priority cpu-reference plugin.
    setenv("MOCK_CUDA_FAIL_LAUNCH", "1", 1);
    const auto fail_res =
        session.launch(*nv_kernel, nv_args, be::LaunchDimensions{1U, kN, 1U, 1U}, {});
    unsetenv("MOCK_CUDA_FAIL_LAUNCH");
    assert(!fail_res.ok());
    assert(fail_res.status == MF_SHARED_DEVICE_LOST);
    assert(fail_res.executor_name == "nvidia-cuda");

    // 3. Kernel IR unsupported by nvidia-cuda falls through at prepare time to
    //    the cpu-reference [HOST_REFERENCE] dynamic plugin.
    const auto ir = build_add_u32_kernel();
    auto cpu_kernel = session.prepare(ir, 0U, {});
    assert(cpu_kernel && cpu_kernel->preferred_backend() == be::BackendKind::Plugin);

    std::vector<std::uint32_t> dst(kN, 0U), lhs(kN), rhs(kN);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      lhs[i] = i * 3U + 1U;
      rhs[i] = i * 5U + 2U;
    }
    be::Argument cpu_args[4] = {
        be::BufferArgument{dst, true},
        be::BufferArgument{lhs, false},
        be::BufferArgument{rhs, false},
        kN,
    };
    const auto cpu_res =
        session.launch(*cpu_kernel, cpu_args, be::LaunchDimensions{1U, kN, 1U, 1U}, {});
    assert(cpu_res.ok());
    assert(cpu_res.executor_name == "cpu-reference");
    for (std::uint32_t i = 0U; i < kN; ++i) {
      assert(dst[i] == lhs[i] + rhs[i]);
    }
  }

  assert(live_resources() == 0);
  assert(destroy_order_ok() == 1);
  assert(dlclose(mock_probe) == 0);
}

void test_default_registry_env_plugin_mode(const char* cpu_plugin_path) {
  assert(setenv("METAFLUX_BACKEND_PLUGINS", cpu_plugin_path, 1) == 0);
  assert(setenv("METAFLUX_BACKEND_PLUGINS_STRICT", "1", 1) == 0);
  rt::Session session(rt::make_default_registry());
  unsetenv("METAFLUX_BACKEND_PLUGINS");
  unsetenv("METAFLUX_BACKEND_PLUGINS_STRICT");

  const auto ir = build_add_u32_kernel();
  auto kernel = session.prepare(ir, 0U, {});
  assert(kernel && kernel->preferred_backend() == be::BackendKind::Plugin);

  constexpr std::uint32_t kN = 8U;
  std::vector<std::uint32_t> dst(kN, 0U), lhs(kN), rhs(kN);
  for (std::uint32_t i = 0U; i < kN; ++i) {
    lhs[i] = 10U + i;
    rhs[i] = 30U + i * 2U;
  }
  be::Argument args[4] = {
      be::BufferArgument{dst, true},
      be::BufferArgument{lhs, false},
      be::BufferArgument{rhs, false},
      kN,
  };
  const auto res = session.launch(*kernel, args, be::LaunchDimensions{1U, kN, 1U, 1U}, {});
  assert(res.ok());
  assert(res.backend == be::BackendKind::Plugin);
  assert(res.executor_name == "cpu-reference");
  for (std::uint32_t i = 0U; i < kN; ++i) {
    assert(dst[i] == lhs[i] + rhs[i]);
  }
}

void test_session_device_buffer_and_async_fastpath() {
  struct FastpathCounts {
    int allocs = 0, frees = 0, uploads = 0, downloads = 0, syncs = 0;
    int async_launches = 0, async_no_barrier = 0;
  };
  class FastpathCall final : public rt::PreparedCall {
    FastpathCounts& counts_;
    std::unordered_map<std::uint64_t, std::vector<std::uint8_t>>& mems_;

  public:
    FastpathCall(FastpathCounts& c,
                 std::unordered_map<std::uint64_t, std::vector<std::uint8_t>>& mems)
        : counts_(c), mems_(mems) {}
    rt::BackendKind backend() const noexcept override { return be::BackendKind::Plugin; }
    bool supports(const rt::LaunchRequest& r) const noexcept override {
      return r.has_device_buffers;
    }
    rt::LaunchResult launch(const rt::LaunchRequest& r) override {
      if (r.mode == be::LaunchMode::Async)
        ++counts_.async_launches;
      else if (r.mode == be::LaunchMode::AsyncNoBarrier)
        ++counts_.async_no_barrier;
      const auto dev_arg = std::get<be::DeviceBufferArgument>(r.arguments[0]);
      const auto scalar = std::get<std::uint32_t>(r.arguments[1]);
      auto it = mems_.find(dev_arg.handle);
      assert(it != mems_.end() && dev_arg.writable && dev_arg.byte_count >= 4U);
      std::uint32_t cur = 0U;
      std::memcpy(&cur, it->second.data() + dev_arg.offset_bytes, sizeof(cur));
      cur += scalar;
      std::memcpy(it->second.data() + dev_arg.offset_bytes, &cur, sizeof(cur));
      rt::LaunchResult res;
      res.status = MF_SHARED_SUCCESS;
      res.backend = be::BackendKind::Plugin;
      res.executor_name = "mock-fastpath";
      res.memory_active = true;
      return res;
    }
  };
  class FastpathProbe final : public rt::Provider {
    FastpathCounts& counts_;
    std::uint64_t next_handle_ = 100U;
    std::unordered_map<std::uint64_t, std::vector<std::uint8_t>> mems_;

  public:
    explicit FastpathProbe(FastpathCounts& c) : counts_(c) {}
    ~FastpathProbe() override { assert(mems_.empty()); }
    rt::ProviderDescriptor descriptor() const override {
      return {"mock-fastpath", rt::provider_interface_version, rt::Program};
    }
    std::unique_ptr<rt::PreparedCall> prepare(const rt::PrepareRequest&) override {
      return std::make_unique<FastpathCall>(counts_, mems_);
    }
    mf_shared_status_v1 allocate_device_buffer(std::uint64_t byte_count, std::uint64_t,
                                               std::uint32_t,
                                               be::DeviceBufferInfo& out_info) override {
      const std::uint64_t h = next_handle_++;
      auto& buf = mems_[h];
      buf.assign(static_cast<std::size_t>(byte_count), 0U);
      out_info.handle = h;
      out_info.byte_count = byte_count;
      out_info.mapped_ptr = buf.data();
      out_info.device_address = UINT64_C(0x10000000) + h * 4096U;
      ++counts_.allocs;
      return MF_SHARED_SUCCESS;
    }
    void free_device_buffer(std::uint64_t handle) noexcept override {
      if (mems_.erase(handle) > 0U)
        ++counts_.frees;
    }
    mf_shared_status_v1 upload_device_buffer(std::uint64_t dst_handle, std::uint64_t dst_offset,
                                             const void* src_host,
                                             std::uint64_t byte_count) override {
      auto it = mems_.find(dst_handle);
      if (it == mems_.end() || dst_offset + byte_count > it->second.size())
        return MF_SHARED_INVALID_ARGUMENT;
      std::memcpy(it->second.data() + dst_offset, src_host, static_cast<std::size_t>(byte_count));
      ++counts_.uploads;
      return MF_SHARED_SUCCESS;
    }
    mf_shared_status_v1 download_device_buffer(std::uint64_t src_handle, std::uint64_t src_offset,
                                               void* dst_host, std::uint64_t byte_count) override {
      auto it = mems_.find(src_handle);
      if (it == mems_.end() || src_offset + byte_count > it->second.size())
        return MF_SHARED_INVALID_ARGUMENT;
      std::memcpy(dst_host, it->second.data() + src_offset, static_cast<std::size_t>(byte_count));
      ++counts_.downloads;
      return MF_SHARED_SUCCESS;
    }
    mf_shared_status_v1 synchronize_provider() override {
      ++counts_.syncs;
      return MF_SHARED_SUCCESS;
    }
  };

  FastpathCounts counts;
  std::string diag;
  rt::ProviderRegistry reg;
  assert(reg.add(std::make_shared<FastpathProbe>(counts), diag));
  assert(reg.add(rt::make_cpu_provider(), diag));
  rt::Session session(reg), foreign, default_cpu;

  cm::Kernel ir{};
  auto mod = session.prepare(ir, 0U, {});
  assert(mod);

  auto dev_buf = session.allocate_buffer(*mod, 16U, 256U);
  assert(dev_buf && dev_buf.valid() && dev_buf.handle() != 0U && dev_buf.byte_count() == 16U);
  assert(dev_buf.mapped_ptr() != nullptr && dev_buf.device_address() != 0U);
  assert(counts.allocs == 1 && counts.frees == 0);
  assert(!foreign.allocate_buffer(*mod, 16U, 256U).valid());
  assert(!default_cpu.allocate_buffer(16U, 256U).valid());

  rt::DeviceBuffer moved = std::move(dev_buf);
  assert(!dev_buf.valid() && moved.valid());

  std::uint32_t init_val = 10U;
  assert(moved.upload(&init_val, sizeof(init_val), 0U) == MF_SHARED_SUCCESS);
  assert(moved.upload(&init_val, 32U, 0U) == MF_SHARED_INVALID_ARGUMENT);
  assert(counts.uploads == 1);

  const std::array<be::Argument, 2> dev_args{moved.arg(true), std::uint32_t{5U}};
  assert(session.launch_async(*mod, dev_args, {}, {}, be::LaunchMode::Async).ok());
  assert(session.launch_async(*mod, dev_args, {}, {}, be::LaunchMode::AsyncNoBarrier).ok());
  assert(session.synchronize() == MF_SHARED_SUCCESS);
  assert(counts.async_launches == 1 && counts.async_no_barrier == 1 && counts.syncs == 1);

  std::uint32_t got = 0U;
  assert(moved.download(&got, sizeof(got), 0U) == MF_SHARED_SUCCESS);
  assert(got == 20U && counts.downloads == 1);
  assert(moved.download(&got, 32U, 0U) == MF_SHARED_INVALID_ARGUMENT);

  // Built-in CpuProvider cleanly rejects DeviceBufferArgument.
  auto noop_cpu = [](void*, std::span<const be::Argument>, be::LaunchDimensions,
                     std::stop_token) -> mf_shared_status_v1 { return MF_SHARED_SUCCESS; };
  auto cpu_kernel = default_cpu.prepare(ir, 0U, {&counts, noop_cpu, "cpu", true});
  assert(cpu_kernel);
  const auto cpu_reject = default_cpu.launch(*cpu_kernel, dev_args, {}, {});
  assert(cpu_reject.status == MF_SHARED_NOT_SUPPORTED);

  moved.reset();
  assert(!moved.valid() && counts.frees == 1);
}

} // namespace

int main(int argc, char** argv) {
  assert(argc == 4);
  test_plugin_descriptors(argv[1], argv[3]);
  test_absent_driver_rejected_and_optional_skipped(argv[1], argv[3]);
  test_multi_plugin_session_end_to_end(argv[1], argv[2], argv[3]);
  test_default_registry_env_plugin_mode(argv[3]);
  test_session_device_buffer_and_async_fastpath();
  std::cout << "Multi-plugin self-describing Session routing (nvidia-cuda + cpu-reference), "
               "METAFLUX_BACKEND_PLUGINS strict mode, persistent DeviceBuffer + launch_async, "
               "non-retry failure semantics and ordered teardown passed\n";
  return 0;
}
