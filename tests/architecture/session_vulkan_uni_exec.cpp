#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/compiler/kernel_ir.hpp"
#include "metaflux/compute/vulkan_uni/spirv_kernels_blob.hpp"
#include "metaflux/runtime/assembly.hpp"
#include "metaflux/runtime/backend_plugin.hpp"
#include "metaflux/runtime/session.hpp"

#include <unistd.h>

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <thread>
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

  // Check descriptor + fastpath contracts on exec-native, platform/vulkan-uni, and execution/vulkan.
  std::string diagnostic;
  {
    auto exec_native = rt::BackendPlugin::load(
        native_exec_plugin_path,
        MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS, diagnostic);
    assert(exec_native && diagnostic.empty());
    const auto d = exec_native->descriptor();
    assert(d.has_value() && d->backend_id == "exec-native");
    assert((d->artifact_formats & MF_BACKEND_ARTIFACT_SPIRV) != 0U);
    const auto* native_fp = mf_backend_find_fastpath_ext_v1(&exec_native->api());
    const auto* native_comm = mf_backend_find_comm_ext_v1(&exec_native->api());
    assert(native_fp != nullptr);
    assert(native_comm != nullptr);
    assert(mf_backend_find_vulkan_uni_ext_v1(&exec_native->api()) != nullptr);

    auto exec_vk = rt::BackendPlugin::load(
        exec_vulkan_plugin_path,
        MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS, diagnostic);
    assert(exec_vk && diagnostic.empty());
    const auto vd = exec_vk->descriptor();
    assert(vd.has_value() && vd->backend_id == "vulkan-portable");
    assert((vd->artifact_formats & MF_BACKEND_ARTIFACT_SPIRV) != 0U);
    assert(mf_backend_find_fastpath_ext_v1(&exec_vk->api()) != nullptr);
    assert(mf_backend_find_vulkan_uni_ext_v1(&exec_vk->api()) != nullptr);
    assert(mf_backend_find_comm_ext_v1(&exec_vk->api()) != nullptr);

    // Exercise MF_BACKEND_EXT_FASTPATH_V1 forwarding + graph capture/replay + copy_batch +
    // cross-driver copy (Vulkan-Uni dev 0 <-> CPU dev 1) directly through exec-native.
    mf_backend_host_api_v1 host{};
    host.abi_version = MF_BACKEND_ABI_VERSION_1;
    host.struct_size = sizeof(host);
    auto inst = exec_native->create(host, diagnostic);
    assert(inst && diagnostic.empty());
    const auto& api = inst->api();
    const mf_backend_instance_v1 h = inst->handle();

    std::uint32_t dev_count = 0U;
    assert(api.enumerate_devices(h, &dev_count, nullptr) == MF_BACKEND_SUCCESS);
    assert(dev_count >= 2U);

    mf_backend_fastpath_caps_v1 fp_caps{};
    fp_caps.struct_size = static_cast<std::uint32_t>(sizeof(fp_caps));
    assert(native_fp->query_fastpath_caps(h, 0U, &fp_caps) == MF_BACKEND_SUCCESS);
    assert((fp_caps.capability_flags &
            (MF_FASTPATH_CAP_GRAPH_CAPTURE | MF_FASTPATH_CAP_QUEUE_WAIT_EVENT |
             MF_FASTPATH_CAP_BATCH_COPY | MF_FASTPATH_CAP_RAW_DISPATCH)) ==
           (MF_FASTPATH_CAP_GRAPH_CAPTURE | MF_FASTPATH_CAP_QUEUE_WAIT_EVENT |
            MF_FASTPATH_CAP_BATCH_COPY | MF_FASTPATH_CAP_RAW_DISPATCH));
    assert(fp_caps.min_buffer_alignment >= 256ULL);
    mf_backend_fastpath_caps_v1 cpu_caps{};
    cpu_caps.struct_size = static_cast<std::uint32_t>(sizeof(cpu_caps));
    assert(native_fp->query_fastpath_caps(h, dev_count - 1U, &cpu_caps) == MF_BACKEND_UNSUPPORTED);

    mf_backend_context_v1 gpu_ctx = 0U, cpu_ctx = 0U;
    assert(api.create_context(h, 0U, &gpu_ctx) == MF_BACKEND_SUCCESS);
    assert(api.create_context(h, dev_count - 1U, &cpu_ctx) == MF_BACKEND_SUCCESS);

    mf_backend_queue_v1 gpu_q = 0U, cpu_q = 0U;
    assert(native_fp->create_queue_ex(h, gpu_ctx, MF_BACKEND_QUEUE_COMPUTE, 0U, &gpu_q) ==
           MF_BACKEND_SUCCESS);
    assert(api.create_queue(h, cpu_ctx, &cpu_q) == MF_BACKEND_SUCCESS);

    constexpr std::uint32_t kN = 128U;
    constexpr std::uint64_t kBytes = kN * sizeof(std::uint32_t);
    mf_backend_memory_v1 gpu_dst = 0U, gpu_lhs = 0U, gpu_rhs = 0U, gpu_back = 0U, cpu_buf = 0U;
    assert(native_fp->allocate_memory_ex(h, gpu_ctx, kBytes, 256U, MF_BACKEND_MEM_HOST_CACHED,
                                         &gpu_dst) == MF_BACKEND_SUCCESS);
    assert(native_fp->allocate_memory_ex(h, gpu_ctx, kBytes, 256U, MF_BACKEND_MEM_DEFAULT,
                                         &gpu_lhs) == MF_BACKEND_SUCCESS);
    assert(native_fp->allocate_memory_ex(h, gpu_ctx, kBytes, 256U, MF_BACKEND_MEM_DEFAULT,
                                         &gpu_rhs) == MF_BACKEND_SUCCESS);
    assert(native_fp->allocate_memory_ex(h, gpu_ctx, kBytes, 256U, MF_BACKEND_MEM_HOST_CACHED,
                                         &gpu_back) == MF_BACKEND_SUCCESS);
    assert(api.allocate_memory(h, cpu_ctx, kBytes, 64U, &cpu_buf) == MF_BACKEND_SUCCESS);

    void* dst_mapped = nullptr;
    std::uint64_t dst_bda = 0U;
    assert(native_fp->get_memory_info(h, gpu_dst, &dst_mapped, &dst_bda) == MF_BACKEND_SUCCESS);
    assert(dst_mapped != nullptr && dst_bda != 0ULL);

    std::vector<std::uint32_t> host_lhs(kN), host_rhs(kN), host_out(kN, 0U);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      host_lhs[i] = 700U + i * 3U;
      host_rhs[i] = 200U + i * 5U;
    }
    mf_backend_copy_v1 h2d_batch[2]{};
    h2d_batch[0].struct_size = sizeof(mf_backend_copy_v1);
    h2d_batch[0].flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
    h2d_batch[0].destination = gpu_lhs;
    h2d_batch[0].source = reinterpret_cast<std::uintptr_t>(host_lhs.data());
    h2d_batch[0].byte_count = kBytes;
    h2d_batch[1].struct_size = sizeof(mf_backend_copy_v1);
    h2d_batch[1].flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
    h2d_batch[1].destination = gpu_rhs;
    h2d_batch[1].source = reinterpret_cast<std::uintptr_t>(host_rhs.data());
    h2d_batch[1].byte_count = kBytes;
    assert(native_fp->copy_batch(h, gpu_q, h2d_batch, 2U, 0U) == MF_BACKEND_SUCCESS);

    const auto spv = vu::find_embedded_kernel("elementwise_add_i32");
    assert(!spv.empty());
    mf_backend_module_v1 mod = 0U;
    assert(api.load_module(h, 0U, spv.data(), spv.size(), &mod) == MF_BACKEND_SUCCESS);

    auto pack_arg = [](std::uint8_t* rec, std::uint32_t kind, std::uint32_t subkind,
                       std::uint32_t sz, std::uint64_t val) {
      std::memset(rec, 0, 48U);
      std::memcpy(rec + 0U, &kind, 4U);
      std::memcpy(rec + 4U, &subkind, 4U);
      std::memcpy(rec + 8U, &sz, 4U);
      std::memcpy(rec + 24U, &val, 8U);
    };
    alignas(8) std::uint8_t packed_args[4U * 48U]{};
    pack_arg(packed_args + 0U * 48U, 1U, MF_BACKEND_ARG_BUFFER_ACCESS_WO, 8U, gpu_dst);
    pack_arg(packed_args + 1U * 48U, 1U, MF_BACKEND_ARG_BUFFER_ACCESS_RO, 8U, gpu_lhs);
    pack_arg(packed_args + 2U * 48U, 1U, MF_BACKEND_ARG_BUFFER_ACCESS_RO, 8U, gpu_rhs);
    pack_arg(packed_args + 3U * 48U, 0U, 0U, 4U, kN);

    mf_backend_launch_v1 launch{};
    launch.struct_size = sizeof(launch);
    launch.module = mod;
    launch.argument_bytes = packed_args;
    launch.argument_size = sizeof(packed_args);
    launch.grid[0] = 1U;
    launch.grid[1] = 1U;
    launch.grid[2] = 1U;
    launch.block[0] = 256U;
    launch.block[1] = 1U;
    launch.block[2] = 1U;

    mf_backend_graph_v1 graph = 0U;
    mf_backend_event_v1 ev = 0U;
    assert(api.create_event(h, gpu_ctx, &ev) == MF_BACKEND_SUCCESS);
    assert(native_fp->begin_capture(h, gpu_q) == MF_BACKEND_SUCCESS);
    assert(api.submit(h, gpu_q, &launch, 0U) == MF_BACKEND_SUCCESS);
    assert(native_fp->end_capture(h, gpu_q, &graph) == MF_BACKEND_SUCCESS);
    assert(graph != 0U);
    assert(native_fp->replay_graph(h, gpu_q, graph, ev) == MF_BACKEND_SUCCESS);
    assert(api.wait_event(h, ev, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);

    // Cross-driver copy: Vulkan-Uni GPU (dev 0) -> CPU (dev 1) -> Vulkan-Uni GPU (dev 0)
    mf_backend_copy_v1 gpu_to_cpu{};
    gpu_to_cpu.struct_size = sizeof(gpu_to_cpu);
    gpu_to_cpu.source = gpu_dst;
    gpu_to_cpu.destination = cpu_buf;
    gpu_to_cpu.byte_count = kBytes;
    assert(api.copy(h, gpu_q, &gpu_to_cpu, 0U) == MF_BACKEND_SUCCESS);

    mf_backend_copy_v1 cpu_to_gpu{};
    cpu_to_gpu.struct_size = sizeof(cpu_to_gpu);
    cpu_to_gpu.source = cpu_buf;
    cpu_to_gpu.destination = gpu_back;
    cpu_to_gpu.byte_count = kBytes;
    assert(api.copy(h, gpu_q, &cpu_to_gpu, 0U) == MF_BACKEND_SUCCESS);

    mf_backend_copy_v1 d2h{};
    d2h.struct_size = sizeof(d2h);
    d2h.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
    d2h.source = gpu_back;
    d2h.destination = reinterpret_cast<std::uintptr_t>(host_out.data());
    d2h.byte_count = kBytes;
    assert(api.copy(h, gpu_q, &d2h, 0U) == MF_BACKEND_SUCCESS);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      assert(host_out[i] == host_lhs[i] + host_rhs[i]);
    }

    // P2.2b: Exercise MF_BACKEND_EXT_COMM_V1 through exec-native (heterogeneous GPU + CPU ranks!)
    {
      mf_backend_comm_caps_v1 gpu_ccaps{}, cpu_ccaps{};
      gpu_ccaps.struct_size = sizeof(gpu_ccaps);
      cpu_ccaps.struct_size = sizeof(cpu_ccaps);
      assert(native_comm->query_comm_caps(h, 0U, &gpu_ccaps) == MF_BACKEND_SUCCESS);
      assert(native_comm->query_comm_caps(h, dev_count - 1U, &cpu_ccaps) == MF_BACKEND_SUCCESS);
      assert((gpu_ccaps.capability_flags & MF_BACKEND_COMM_CAP_COLLECTIVES) != 0U);
      assert((cpu_ccaps.capability_flags & MF_BACKEND_COMM_CAP_WATCHDOG) != 0U);

      // Heterogeneous 2-rank ALL_REDUCE (Rank 0 = Vulkan-Uni GPU buffer, Rank 1 = CPU buffer!)
      constexpr std::uint32_t kCommN = 32U;
      constexpr std::uint64_t kCommBytes = kCommN * sizeof(float);
      mf_backend_memory_v1 gpu_send = 0U, gpu_recv = 0U, cpu_send = 0U, cpu_recv = 0U;
      assert(api.allocate_memory(h, gpu_ctx, kCommBytes, 256U, &gpu_send) == MF_BACKEND_SUCCESS);
      assert(api.allocate_memory(h, gpu_ctx, kCommBytes, 256U, &gpu_recv) == MF_BACKEND_SUCCESS);
      assert(api.allocate_memory(h, cpu_ctx, kCommBytes, 64U, &cpu_send) == MF_BACKEND_SUCCESS);
      assert(api.allocate_memory(h, cpu_ctx, kCommBytes, 64U, &cpu_recv) == MF_BACKEND_SUCCESS);

      std::vector<float> r0_in(kCommN), r1_in(kCommN), r0_out(kCommN, 0.0f), r1_out(kCommN, 0.0f);
      for (std::uint32_t i = 0U; i < kCommN; ++i) {
        r0_in[i] = 10.0f + static_cast<float>(i);
        r1_in[i] = 200.0f + 2.0f * static_cast<float>(i);
      }
      mf_backend_copy_v1 up0{};
      up0.struct_size = sizeof(up0);
      up0.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
      up0.source = reinterpret_cast<std::uintptr_t>(r0_in.data());
      up0.destination = gpu_send;
      up0.byte_count = kCommBytes;
      assert(api.copy(h, gpu_q, &up0, 0U) == MF_BACKEND_SUCCESS);
      mf_backend_copy_v1 up1{};
      up1.struct_size = sizeof(up1);
      up1.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
      up1.source = reinterpret_cast<std::uintptr_t>(r1_in.data());
      up1.destination = cpu_send;
      up1.byte_count = kCommBytes;
      assert(api.copy(h, cpu_q, &up1, 0U) == MF_BACKEND_SUCCESS);

      const mf_backend_memory_v1 sends[2] = {gpu_send, cpu_send};
      const mf_backend_memory_v1 recvs[2] = {gpu_recv, cpu_recv};
      mf_backend_collective_desc_v1 cdesc{};
      cdesc.struct_size = sizeof(cdesc);
      cdesc.op = MF_BACKEND_COLLECTIVE_ALL_REDUCE;
      cdesc.reduce_op = MF_BACKEND_REDUCE_SUM;
      cdesc.dtype = MF_BACKEND_COMM_DTYPE_F32;
      cdesc.rank_count = 2U;
      cdesc.element_count = kCommN;
      cdesc.send_buffers = sends;
      cdesc.recv_buffers = recvs;
      mf_backend_comm_op_v1 cop = 0U;
      assert(native_comm->collective_issue(h, gpu_q, &cdesc, &cop) == MF_BACKEND_SUCCESS);
      assert(native_comm->collective_complete(h, cop, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);

      mf_backend_copy_v1 dn0{};
      dn0.struct_size = sizeof(dn0);
      dn0.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
      dn0.source = gpu_recv;
      dn0.destination = reinterpret_cast<std::uintptr_t>(r0_out.data());
      dn0.byte_count = kCommBytes;
      assert(api.copy(h, gpu_q, &dn0, 0U) == MF_BACKEND_SUCCESS);
      mf_backend_copy_v1 dn1{};
      dn1.struct_size = sizeof(dn1);
      dn1.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
      dn1.source = cpu_recv;
      dn1.destination = reinterpret_cast<std::uintptr_t>(r1_out.data());
      dn1.byte_count = kCommBytes;
      assert(api.copy(h, cpu_q, &dn1, 0U) == MF_BACKEND_SUCCESS);
      for (std::uint32_t i = 0U; i < kCommN; ++i) {
        const float expected = r0_in[i] + r1_in[i];
        assert(std::fabs(r0_out[i] - expected) < 1e-4f);
        assert(std::fabs(r1_out[i] - expected) < 1e-4f);
      }

      // Cross-driver peer_copy (GPU -> CPU) + Watchdog on both GPU and CPU queues.
      assert(native_comm->peer_copy(h, gpu_q, cpu_recv, 0U, gpu_send, 0U, kCommBytes, 0U) ==
             MF_BACKEND_SUCCESS);
      assert(api.copy(h, cpu_q, &dn1, 0U) == MF_BACKEND_SUCCESS);
      for (std::uint32_t i = 0U; i < kCommN; ++i) {
        assert(std::fabs(r1_out[i] - r0_in[i]) < 1e-4f);
      }

      for (mf_backend_queue_v1 wq : {gpu_q, cpu_q}) {
        mf_backend_watchdog_status_v1 wst{};
        wst.struct_size = sizeof(wst);
        assert(native_comm->watchdog_arm(h, wq, UINT64_C(1000000)) == MF_BACKEND_SUCCESS);
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        assert(native_comm->watchdog_poll(h, wq, &wst) == MF_BACKEND_SUCCESS);
        assert(wst.state == MF_BACKEND_WATCHDOG_EXPIRED && wst.error_code == MF_BACKEND_TIMEOUT);
        assert(native_comm->watchdog_reset(h, wq) == MF_BACKEND_SUCCESS);
        assert(native_comm->watchdog_poll(h, wq, &wst) == MF_BACKEND_SUCCESS);
        assert(wst.state == MF_BACKEND_WATCHDOG_DISARMED && wst.error_code == MF_BACKEND_SUCCESS);
      }

      api.free_memory(h, cpu_recv);
      api.free_memory(h, cpu_send);
      api.free_memory(h, gpu_recv);
      api.free_memory(h, gpu_send);
    }

    native_fp->destroy_graph(h, graph);
    api.destroy_event(h, ev);
    api.unload_module(h, mod);
    api.free_memory(h, cpu_buf);
    api.free_memory(h, gpu_back);
    api.free_memory(h, gpu_rhs);
    api.free_memory(h, gpu_lhs);
    api.free_memory(h, gpu_dst);
    api.destroy_queue(h, cpu_q);
    api.destroy_queue(h, gpu_q);
    api.destroy_context(h, cpu_ctx);
    api.destroy_context(h, gpu_ctx);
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

      // P0.4: Persistent DeviceBuffer + 64-step chained launch_async + AsyncNoBarrier + single sync.
      const std::uint64_t bytes = static_cast<std::uint64_t>(kN) * sizeof(std::uint32_t);
      auto d_cur = session.allocate_buffer(*prepared, bytes, 256U);
      auto d_nxt = session.allocate_buffer(*prepared, bytes, 256U);
      auto d_inc = session.allocate_buffer(*prepared, bytes, 256U);
      assert(d_cur.valid() && d_nxt.valid() && d_inc.valid());
      assert(d_cur.device_address() != 0U);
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
        const auto ares = session.launch_async(*prepared, step_args,
                                               be::LaunchDimensions{2U, 256U, 1U, 1U}, {},
                                               be::LaunchMode::Async);
        assert(ares.ok() && ares.executor_name == expected_provider);
      }
      assert(session.synchronize() == MF_SHARED_SUCCESS);
      std::vector<std::uint32_t> async_out(kN, 0U);
      assert(d_cur.download(async_out.data(), bytes) == MF_SHARED_SUCCESS);
      for (std::uint32_t i = 0U; i < kN; ++i) {
        assert(async_out[i] == lhs[i] + kSteps * rhs[i]);
      }

      auto d_out0 = session.allocate_buffer(*prepared, bytes, 256U);
      auto d_out1 = session.allocate_buffer(*prepared, bytes, 256U);
      assert(d_out0.valid() && d_out1.valid());
      be::Argument nb0[4] = {d_out0.arg(true), d_cur.arg(false), d_inc.arg(false), kN};
      be::Argument nb1[4] = {d_out1.arg(true), d_cur.arg(false), d_inc.arg(false), kN};
      assert(session
                 .launch_async(*prepared, nb0, be::LaunchDimensions{2U, 256U, 1U, 1U}, {},
                               be::LaunchMode::AsyncNoBarrier)
                 .ok());
      assert(session
                 .launch_async(*prepared, nb1, be::LaunchDimensions{2U, 256U, 1U, 1U}, {},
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
