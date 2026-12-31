#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/compiler/ir/kernel_ir.hpp"
#ifdef METAFLUX_TEST_PTX_TO_VULKAN_UNI
#include "metaflux/compiler/targets/vulkan/lowering.hpp"
#include "metaflux/compiler/frontends/ptx.hpp"
#endif
#include "metaflux/compute/kernels/vulkan/spirv_kernels_blob.hpp"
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

#ifdef METAFLUX_TEST_PTX_TO_VULKAN_UNI
    // Frontier F2 live GPU qualification:
    // Real PTX 9.0 -> compiler/frontends/ptx -> compiler/core Kernel IR ->
    // compiler/targets/vulkan MLIR-to-SPIR-V (zero LLVM IR) -> MFSPV1 ->
    // exec-native -> platform/vulkan-uni LIVE execution on AMD Radeon 780M.
    {
      namespace vk = metaflux::backend::vulkan;
      mf_vulkan_capability_profile_v1 profile{};
      profile.struct_size = sizeof(profile);
      profile.abi_version = MF_VULKAN_CAPABILITY_ABI_VERSION_1;
      profile.status = MF_VULKAN_PROBE_SUCCESS;
      profile.api_version = MF_VULKAN_API_VERSION_1_3;
      profile.vendor_id = 0x1002U;
      profile.queue_family_index = 0U;
      profile.queue_count = 1U;
      profile.subgroup_size_min = 32U;
      profile.subgroup_size_max = 64U;
      profile.max_compute_workgroup_invocations = 1024U;
      profile.max_compute_workgroup_size[0] = 1024U;
      profile.max_compute_workgroup_size[1] = 1024U;
      profile.max_compute_workgroup_size[2] = 64U;
      profile.max_storage_buffer_range = 1U;
      profile.max_uniform_buffer_range = 1U;
      profile.feature_flags = MF_VULKAN_FEATURE_BUFFER_DEVICE_ADDRESS;
      profile.memory_tier_flags = MF_VULKAN_MEMORY_TIER_STAGING;
      profile.memory_heap_count = 1U;
      profile.memory_type_count = 1U;
      profile.device_local_heap_bytes = 1U;
      profile.host_visible_heap_bytes = 1U;
      profile.device_uuid[0] = 1U;
      profile.driver_uuid[0] = 1U;
      profile.pipeline_cache_uuid[0] = 1U;
      std::strcpy(profile.target_environment, "schema=metaflux.vulkan.target.v1");
      std::memset(profile.target_digest, 0x4AU, sizeof(profile.target_digest));

      auto pack_mfspv = [](const vk::SpirvLoweredModule& lowered) -> std::vector<std::uint8_t> {
        const auto name_len = static_cast<std::uint32_t>(lowered.entry_point.size());
        const std::size_t spv_bytes = lowered.spirv_binary.size() * sizeof(std::uint32_t);
        std::vector<std::uint8_t> env;
        auto push_u32 = [&](std::uint32_t v) {
          const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
          env.insert(env.end(), p, p + sizeof(v));
        };
        if (lowered.reflection.push_constant_bytes > 0U) {
          static constexpr char kSpv2Magic[8] = {'M', 'F', 'S', 'P', 'V', '2', '\0', '\0'};
          const std::size_t pad = (4U - (name_len & 3U)) & 3U;
          env.reserve(32U + name_len + pad + spv_bytes);
          env.insert(env.end(), reinterpret_cast<const std::uint8_t*>(kSpv2Magic),
                     reinterpret_cast<const std::uint8_t*>(kSpv2Magic) + 8U);
          push_u32(1U); // MF_VULKAN_UNI_MODE_SSBO_PUSH_DESC
          push_u32(0U); // required_subgroup_size
          push_u32(lowered.reflection.push_constant_bytes);
          push_u32(lowered.reflection.ssbo_binding_count);
          push_u32(name_len);
          push_u32(0U); // spec_const_count
          env.insert(env.end(), reinterpret_cast<const std::uint8_t*>(lowered.entry_point.data()),
                     reinterpret_cast<const std::uint8_t*>(lowered.entry_point.data()) + name_len);
          env.insert(env.end(), pad, 0U);
        } else {
          static constexpr char kSpv1Magic[8] = {'M', 'F', 'S', 'P', 'V', '\0', '\0', '\0'};
          env.reserve(12U + name_len + spv_bytes);
          env.insert(env.end(), reinterpret_cast<const std::uint8_t*>(kSpv1Magic),
                     reinterpret_cast<const std::uint8_t*>(kSpv1Magic) + 8U);
          push_u32(name_len);
          env.insert(env.end(), reinterpret_cast<const std::uint8_t*>(lowered.entry_point.data()),
                     reinterpret_cast<const std::uint8_t*>(lowered.entry_point.data()) + name_len);
        }
        const auto* sp = reinterpret_cast<const std::uint8_t*>(lowered.spirv_binary.data());
        env.insert(env.end(), sp, sp + spv_bytes);
        return env;
      };

      constexpr std::uint32_t kPtxN = 256U;
      constexpr std::uint32_t kPtxActive = 191U;
      constexpr std::uint64_t kPtxBytes = kPtxN * sizeof(std::uint32_t);
      mf_backend_memory_v1 p_dst = 0U, p_lhs = 0U, p_rhs = 0U, p_cnt = 0U;
      assert(native_fp->allocate_memory_ex(h, gpu_ctx, kPtxBytes, 256U, MF_BACKEND_MEM_HOST_CACHED,
                                           &p_dst) == MF_BACKEND_SUCCESS);
      assert(native_fp->allocate_memory_ex(h, gpu_ctx, kPtxBytes, 256U, MF_BACKEND_MEM_HOST_CACHED,
                                           &p_lhs) == MF_BACKEND_SUCCESS);
      assert(native_fp->allocate_memory_ex(h, gpu_ctx, kPtxBytes, 256U, MF_BACKEND_MEM_HOST_CACHED,
                                           &p_rhs) == MF_BACKEND_SUCCESS);
      assert(native_fp->allocate_memory_ex(h, gpu_ctx, sizeof(std::uint32_t), 256U,
                                           MF_BACKEND_MEM_HOST_CACHED, &p_cnt) ==
             MF_BACKEND_SUCCESS);

      auto upload_buf = [&](mf_backend_memory_v1 dst_mem, const void* src_ptr, std::uint64_t nbytes) {
        mf_backend_copy_v1 c{};
        c.struct_size = sizeof(c);
        c.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
        c.destination = dst_mem;
        c.source = reinterpret_cast<std::uintptr_t>(src_ptr);
        c.byte_count = nbytes;
        assert(api.copy(h, gpu_q, &c, 0U) == MF_BACKEND_SUCCESS);
      };
      auto download_buf = [&](void* dst_ptr, mf_backend_memory_v1 src_mem, std::uint64_t nbytes) {
        mf_backend_copy_v1 c{};
        c.struct_size = sizeof(c);
        c.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
        c.source = src_mem;
        c.destination = reinterpret_cast<std::uintptr_t>(dst_ptr);
        c.byte_count = nbytes;
        assert(api.copy(h, gpu_q, &c, 0U) == MF_BACKEND_SUCCESS);
      };

      auto run_ptx_kernel = [&](const char* ptx_source, const void* lhs_in, const void* rhs_in,
                                void* dst_inout, std::uint32_t active_count) -> std::size_t {
        auto parsed = cm::ptx::parse(ptx_source);
        assert(parsed.ok() && parsed.kernel.has_value());
        vk::SpirvLoweredModule lowered{};
        const auto lr = vk::lower_kernel(*parsed.kernel, profile, {64U, 1U, 1U}, &lowered);
        assert(lr.status == vk::LoweringStatus::success);
        assert(lowered.spirv_binary.size() > 5U && lowered.spirv_binary[0] == 0x07230203U);
        assert(lowered.reflection.argument_count == 4U);

        const auto env = pack_mfspv(lowered);
        mf_backend_module_v1 ptx_mod = 0U;
        assert(api.load_module(h, 0U, env.data(), env.size(), &ptx_mod) == MF_BACKEND_SUCCESS);

        upload_buf(p_dst, dst_inout, kPtxBytes);
        upload_buf(p_lhs, lhs_in, kPtxBytes);
        upload_buf(p_rhs, rhs_in, kPtxBytes);
        upload_buf(p_cnt, &active_count, sizeof(active_count));

        const mf_backend_memory_v1 param_mems[4] = {p_dst, p_lhs, p_rhs, p_cnt};
        alignas(8) std::uint8_t ptx_args[4U * 48U]{};
        for (std::uint32_t b = 0U; b < 4U; ++b) {
          const std::uint8_t src_idx = lowered.reflection.argument_sources[b];
          assert(src_idx < 4U);
          if ((lowered.reflection.push_constant_mask & (1U << b)) != 0U) {
            const std::uint32_t sz = lowered.reflection.push_constant_sizes[b];
            assert(sz == 4U && src_idx == 3U);
            pack_arg(ptx_args + b * 48U, 0U, 0U, sz, static_cast<std::uint64_t>(active_count));
          } else {
            const std::uint32_t access = (lowered.reflection.argument_roles[b] == vk::kBindingRoleWrite)
                                             ? MF_BACKEND_ARG_BUFFER_ACCESS_WO
                                             : MF_BACKEND_ARG_BUFFER_ACCESS_RO;
            pack_arg(ptx_args + b * 48U, 1U, access, 8U, param_mems[src_idx]);
          }
        }

        mf_backend_launch_v1 ptx_launch{};
        ptx_launch.struct_size = sizeof(ptx_launch);
        ptx_launch.module = ptx_mod;
        ptx_launch.argument_bytes = ptx_args;
        ptx_launch.argument_size = sizeof(ptx_args);
        ptx_launch.grid[0] = (kPtxN + 63U) / 64U;
        ptx_launch.grid[1] = 1U;
        ptx_launch.grid[2] = 1U;
        ptx_launch.block[0] = 64U;
        ptx_launch.block[1] = 1U;
        ptx_launch.block[2] = 1U;

        mf_backend_event_v1 ptx_ev = 0U;
        assert(api.create_event(h, gpu_ctx, &ptx_ev) == MF_BACKEND_SUCCESS);
        assert(api.submit(h, gpu_q, &ptx_launch, ptx_ev) == MF_BACKEND_SUCCESS);
        assert(api.wait_event(h, ptx_ev, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
        download_buf(dst_inout, p_dst, kPtxBytes);

        api.destroy_event(h, ptx_ev);
        api.unload_module(h, ptx_mod);
        return lowered.spirv_binary.size();
      };

      // (A) Template MLIR-to-SPIR-V path: PTX add.u32 with OOB guard
      static constexpr const char* kPtxAddU32 = R"ptx(
.version 9.0
.target sm_70
.address_size 64
.visible .entry ptx_live_add_u32(
  .param .u64 dst, .param .u64 lhs, .param .u64 rhs, .param .u32 count
) {
  .reg .pred %p;
  .reg .b32 %r<10>;
  .reg .b64 %rd<10>;
  ld.param.u64 %rd0, [dst];
  ld.param.u64 %rd1, [lhs];
  ld.param.u64 %rd2, [rhs];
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
      std::size_t spv_words_add = 0U, spv_words_fma = 0U, spv_words_div_sqrt = 0U;
      float max_fma_err = 0.0f, max_div_sqrt_err = 0.0f;
      {
        std::vector<std::uint32_t> a(kPtxN), b(kPtxN), out(kPtxN, 0xDEADBEEFU);
        for (std::uint32_t i = 0U; i < kPtxN; ++i) {
          a[i] = 1000U + i * 11U;
          b[i] = 250U + i * 17U;
        }
        spv_words_add = run_ptx_kernel(kPtxAddU32, a.data(), b.data(), out.data(), kPtxActive);
        for (std::uint32_t i = 0U; i < kPtxActive; ++i) {
          assert(out[i] == a[i] + b[i]);
        }
        for (std::uint32_t i = kPtxActive; i < kPtxN; ++i) {
          assert(out[i] == 0xDEADBEEFU);
        }
      }

      // (B) Template MLIR-to-SPIR-V path: PTX fma.rn.f32 (a * b + a)
      static constexpr const char* kPtxFmaF32 = R"ptx(
.version 9.0
.target sm_70
.address_size 64
.visible .entry ptx_live_fma_f32(
  .param .u64 dst, .param .u64 lhs, .param .u64 rhs, .param .u32 count
) {
  .reg .pred %p;
  .reg .b32 %r<8>;
  .reg .f32 %f<4>;
  .reg .b64 %rd<10>;
  ld.param.u64 %rd0, [dst];
  ld.param.u64 %rd1, [lhs];
  ld.param.u64 %rd2, [rhs];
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
  ld.global.f32 %f0, [%rd5];
  ld.global.f32 %f1, [%rd6];
  fma.rn.f32 %f2, %f0, %f1, %f0;
  st.global.f32 [%rd4], %f2;
done:
  ret;
}
)ptx";
      {
        std::vector<float> a(kPtxN), b(kPtxN), out(kPtxN, -999.25f);
        for (std::uint32_t i = 0U; i < kPtxN; ++i) {
          a[i] = 0.25f * static_cast<float>(i + 1U);
          b[i] = -0.125f * static_cast<float>(i % 13U) + 1.5f;
        }
        spv_words_fma = run_ptx_kernel(kPtxFmaF32, a.data(), b.data(), out.data(), kPtxActive);
        for (std::uint32_t i = 0U; i < kPtxActive; ++i) {
          const float expected = std::fmaf(a[i], b[i], a[i]);
          const float err = std::fabs(out[i] - expected);
          if (err > max_fma_err) {
            max_fma_err = err;
          }
          assert(err < 1e-5f);
        }
        for (std::uint32_t i = kPtxActive; i < kPtxN; ++i) {
          assert(out[i] == -999.25f);
        }
      }

      // (C) General straight-line MLIR-to-SPIR-V path: PTX sqrt.rn.f32 + div.rn.f32
      //     (exercises GeneralEmitter scf.if + Float64 IEEE-754 correctly-rounded lowering)
      static constexpr const char* kPtxDivSqrtF32 = R"ptx(
.version 9.0
.target sm_70
.address_size 64
.visible .entry ptx_live_div_sqrt_f32(
  .param .u64 dst, .param .u64 lhs, .param .u64 rhs, .param .u32 count
) {
  .reg .pred %p;
  .reg .b32 %r<8>;
  .reg .f32 %f<6>;
  .reg .b64 %rd<10>;
  ld.param.u64 %rd0, [dst];
  ld.param.u64 %rd1, [lhs];
  ld.param.u64 %rd2, [rhs];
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
  ld.global.f32 %f0, [%rd5];
  ld.global.f32 %f1, [%rd6];
  sqrt.rn.f32 %f2, %f1;
  div.rn.f32 %f3, %f0, %f2;
  st.global.f32 [%rd4], %f3;
done:
  ret;
}
)ptx";
      {
        std::vector<float> a(kPtxN), b(kPtxN), out(kPtxN, -777.5f);
        for (std::uint32_t i = 0U; i < kPtxN; ++i) {
          a[i] = 1.5f * static_cast<float>(i + 1U);
          b[i] = 1.0f + 0.75f * static_cast<float>(i + 1U);
        }
        spv_words_div_sqrt =
            run_ptx_kernel(kPtxDivSqrtF32, a.data(), b.data(), out.data(), kPtxActive);
        for (std::uint32_t i = 0U; i < kPtxActive; ++i) {
          const float expected = a[i] / std::sqrt(b[i]);
          const float err = std::fabs(out[i] - expected);
          if (err > max_div_sqrt_err) {
            max_div_sqrt_err = err;
          }
          assert(err <= 1e-6f * (1.0f + std::fabs(expected)));
        }
        for (std::uint32_t i = kPtxActive; i < kPtxN; ++i) {
          assert(out[i] == -777.5f);
        }
      }

      std::cout << "PTX -> Kernel IR -> MLIR-to-SPIR-V -> exec-native -> platform/vulkan-uni "
                   "live GPU parity passed (add_u32="
                << spv_words_add << "w bit-exact, fma_f32=" << spv_words_fma
                << "w max_err=" << max_fma_err << ", div_sqrt_f32=" << spv_words_div_sqrt
                << "w max_err=" << max_div_sqrt_err << ")\n";

      api.free_memory(h, p_cnt);
      api.free_memory(h, p_rhs);
      api.free_memory(h, p_lhs);
      api.free_memory(h, p_dst);
    }
#endif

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
