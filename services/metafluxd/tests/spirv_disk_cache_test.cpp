#include "metaflux/runtime/vulkan_spirv_cache.hpp"

#include "metaflux/compiler/targets/vulkan/lowering.hpp"
#include "metaflux/compute/engines/vulkan/worker.hpp"
#include "metaflux/compiler/ir/kernel_ir.hpp"
#include "metaflux/hal/binding/execution.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#define MF_CHECK(cond)                                                                             \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "spirv_disk_cache_test FAILED at %s:%d: %s\n", __FILE__, __LINE__,      \
                   #cond);                                                                         \
      std::abort();                                                                                \
    }                                                                                              \
  } while (0)

namespace {

namespace fs = std::filesystem;
using metaflux::backend::vulkan::VulkanProgram;
using metaflux::runtime::SpirvArtifactDiskCache;
using metaflux::runtime::SpirvDiskCacheOptions;

mf_vulkan_capability_profile_v1 make_test_profile() {
  mf_vulkan_capability_profile_v1 p{};
  p.struct_size = sizeof(p);
  p.abi_version = MF_VULKAN_CAPABILITY_ABI_VERSION_1;
  p.api_version = MF_VULKAN_API_VERSION_1_3;
  p.vendor_id = MF_VULKAN_VENDOR_ID_AMD;
  p.device_id = 0x1900U;
  p.feature_flags = MF_VULKAN_BASELINE_REQUIRED_FEATURE_FLAGS;
  p.subgroup_size_min = 32U;
  p.subgroup_size_max = 64U;
  p.max_compute_workgroup_size[0] = 1024U;
  p.max_compute_workgroup_size[1] = 1024U;
  p.max_compute_workgroup_size[2] = 64U;
  p.max_compute_workgroup_invocations = 1024U;
  p.max_storage_buffer_range = 1073741824U;
  p.max_uniform_buffer_range = 65536U;
  std::snprintf(p.target_environment, sizeof(p.target_environment), "vulkan1.3-amd-rdna3");
  for (std::size_t i = 0U; i < 32U; ++i) {
    p.target_digest[i] = static_cast<std::uint8_t>(i * 7U + 3U);
  }
  return p;
}

VulkanProgram make_test_program(std::uint32_t seed) {
  VulkanProgram prog{};
  prog.entry_point = "metaflux_test_kernel_" + std::to_string(seed);
  for (std::size_t i = 0U; i < 32U; ++i) {
    prog.requirements.target_digest[i] = static_cast<std::uint8_t>((seed + i) & 0xFFU);
    prog.reflection.argument_target_digest[i] = static_cast<std::uint8_t>((seed * 3U + i) & 0xFFU);
  }
  prog.requirements.required_features = 0xA5U + seed;
  prog.requirements.workgroup_size = {128U, 1U, 1U};
  prog.requirements.subgroup_width = 32U;
  prog.requirements.address_space_flags = metaflux::backend::vulkan::kAddressStorageBuffer;
  prog.requirements.requires_buffer_device_address = (seed % 2U) == 1U;

  prog.reflection.entry_point = prog.entry_point;
  prog.reflection.execution_model = metaflux::backend::vulkan::kSpirvExecutionModelGlCompute;
  prog.reflection.workgroup_size = {128U, 1U, 1U};
  prog.reflection.required_features = prog.requirements.required_features;
  prog.reflection.address_space_flags = prog.requirements.address_space_flags;
  prog.reflection.builtin_flags = metaflux::backend::vulkan::kReflectionBuiltinLocalInvocationId |
                                  metaflux::backend::vulkan::kReflectionBuiltinWorkgroupId;
  prog.reflection.argument_count = 4U;
  prog.reflection.argument_block_size = 64U;
  prog.reflection.has_workgroup_storage = (seed % 3U) == 0U;
  prog.reflection.argument_roles = {metaflux::backend::vulkan::kBindingRoleRead,
                                    metaflux::backend::vulkan::kBindingRoleRead,
                                    metaflux::backend::vulkan::kBindingRoleWrite,
                                    metaflux::backend::vulkan::kBindingRoleScalar};
  prog.reflection.argument_sources = {0U, 1U, 2U, 3U};
  prog.reflection.push_constant_bytes = 4U;
  prog.reflection.ssbo_binding_count = 3U;
  prog.reflection.push_constant_mask = (1U << 3U);
  prog.reflection.push_constant_offsets[3] = 0U;
  prog.reflection.push_constant_sizes[3] = 4U;

  prog.spirv_binary = {0x07230203U, 0x00010600U, 0x00080001U, 0x00000020U, 0U,
                       0x00020011U, 1U,          0x11223300U + seed};
  return prog;
}

void check_programs_equal(const VulkanProgram& a, const VulkanProgram& b) {
  MF_CHECK(a.entry_point == b.entry_point);
  MF_CHECK(a.requirements.target_digest == b.requirements.target_digest);
  MF_CHECK(a.requirements.required_features == b.requirements.required_features);
  MF_CHECK(a.requirements.workgroup_size == b.requirements.workgroup_size);
  MF_CHECK(a.requirements.subgroup_width == b.requirements.subgroup_width);
  MF_CHECK(a.requirements.address_space_flags == b.requirements.address_space_flags);
  MF_CHECK(a.requirements.requires_buffer_device_address ==
           b.requirements.requires_buffer_device_address);
  MF_CHECK(a.reflection.entry_point == b.reflection.entry_point);
  MF_CHECK(a.reflection.execution_model == b.reflection.execution_model);
  MF_CHECK(a.reflection.workgroup_size == b.reflection.workgroup_size);
  MF_CHECK(a.reflection.required_features == b.reflection.required_features);
  MF_CHECK(a.reflection.address_space_flags == b.reflection.address_space_flags);
  MF_CHECK(a.reflection.builtin_flags == b.reflection.builtin_flags);
  MF_CHECK(a.reflection.argument_count == b.reflection.argument_count);
  MF_CHECK(a.reflection.argument_block_size == b.reflection.argument_block_size);
  MF_CHECK(a.reflection.argument_target_digest == b.reflection.argument_target_digest);
  MF_CHECK(a.reflection.has_workgroup_storage == b.reflection.has_workgroup_storage);
  MF_CHECK(a.reflection.argument_roles == b.reflection.argument_roles);
  MF_CHECK(a.reflection.argument_sources == b.reflection.argument_sources);
  MF_CHECK(a.reflection.push_constant_bytes == b.reflection.push_constant_bytes);
  MF_CHECK(a.reflection.ssbo_binding_count == b.reflection.ssbo_binding_count);
  MF_CHECK(a.reflection.push_constant_mask == b.reflection.push_constant_mask);
  MF_CHECK(a.reflection.push_constant_offsets == b.reflection.push_constant_offsets);
  MF_CHECK(a.reflection.push_constant_sizes == b.reflection.push_constant_sizes);
  MF_CHECK(a.spirv_binary == b.spirv_binary);
}

fs::path make_temp_dir(const char* tag) {
  const char* tmp_root = std::getenv("TMPDIR");
  fs::path base = (tmp_root != nullptr && tmp_root[0] != '\0') ? fs::path(tmp_root)
                                                               : fs::current_path();
  fs::path dir = base / (std::string("mf-spv-cache-test-") + tag + "-" +
                         std::to_string(static_cast<unsigned long long>(::getpid())));
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir);
  return dir;
}

metaflux::compiler::Kernel make_cdist_lds_kernel() {
  using namespace metaflux::compiler;
  KernelBuilder kb("metaflux_general_cdist_lds");
  const auto p_out = kb.add_parameter(ParameterKind::BufferU32);
  const auto p_x1 = kb.add_parameter(ParameterKind::BufferU32);
  const auto p_x2 = kb.add_parameter(ParameterKind::BufferU32);
  for (int i = 0; i < 6; ++i) {
    (void)kb.add_parameter(ParameterKind::ScalarU32);
  }
  const auto r_out = kb.add_register(ValueKind::GlobalAddress);
  const auto r_x1 = kb.add_register(ValueKind::GlobalAddress);
  const auto r_x2 = kb.add_register(ValueKind::GlobalAddress);
  const auto r_val = kb.add_register(ValueKind::U32);
  kb.append(
      Operation{Opcode::LoadParameterAddress, r_out, {kNoValue, kNoValue, kNoValue}, 0U, p_out});
  kb.append(
      Operation{Opcode::LoadParameterAddress, r_x1, {kNoValue, kNoValue, kNoValue}, 0U, p_x1});
  kb.append(
      Operation{Opcode::LoadParameterAddress, r_x2, {kNoValue, kNoValue, kNoValue}, 0U, p_x2});
  kb.append(Operation{Opcode::LoadGlobalU32, r_val, {r_x1, kNoValue, kNoValue}, 1U, 0U});
  kb.append(Operation{Opcode::StoreGlobalU32, kNoValue, {r_out, r_val, kNoValue}, 2U, 0U});
  kb.append(Operation{Opcode::Return, kNoValue, {kNoValue, kNoValue, kNoValue}, 0U, 0U});
  return kb.take_kernel();
}

float det_val(std::uint32_t idx, std::uint32_t salt) noexcept {
  const std::uint32_t x = (idx * 2654435761U) ^ (salt * 2246822519U);
  const std::int32_t s = static_cast<std::int32_t>(x & 0x3FFU) - 512;
  return static_cast<float>(s) * 0.00390625f;
}

std::uint32_t float_bits(float v) noexcept {
  std::uint32_t u = 0U;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

void run_live_3d_cdist_and_shared_runtime_tests(const fs::path& work_dir) {
  namespace vk = metaflux::backend::vulkan;
  auto route = vk::create_vulkan_execution_route();
  if (route == nullptr || !route->ready()) {
    return;
  }

  // 8. Live 1-dispatch 3D (grid_x, grid_y, grid_z) dispatch of metaflux_general_cdist_lds.
  const auto max_wg = route->max_workgroup_count();
  MF_CHECK(max_wg[0] >= 65535U && max_wg[1] >= 65535U && max_wg[2] >= 65535U);

  const auto cdist_ir = make_cdist_lds_kernel();
  vk::SpirvLoweredModule lowered{};
  const auto lower_st =
      vk::lower_kernel(cdist_ir, route->profile(), std::array<std::uint32_t, 3>{128U, 1U, 1U},
                       &lowered);
  MF_CHECK(lower_st.status == vk::LoweringStatus::success);
  const vk::VulkanProgram prog{lowered.entry_point, lowered.requirements, lowered.reflection,
                               lowered.spirv_binary};
  std::string diag;
  auto mod = route->prepare(prog, diag);
  MF_CHECK(mod != nullptr && mod->dispatchable());

  auto run_cdist_3d_case = [&](std::uint32_t B, std::uint32_t P, std::uint32_t R, std::uint32_t M,
                               std::uint32_t dmode, bool is_pdist, int path_kind) {
    const std::uint64_t x1_elems = static_cast<std::uint64_t>(B) * P * M;
    const std::uint64_t x2_elems = static_cast<std::uint64_t>(B) * R * M;
    const std::uint64_t out_elems = is_pdist ? (static_cast<std::uint64_t>(P) * (P - 1U) / 2U)
                                             : (static_cast<std::uint64_t>(B) * P * R);
    std::uint64_t h_out = 0U, h_x1 = 0U, h_x2 = 0U;
    std::uint64_t bda_out = 0U, bda_x1 = 0U, bda_x2 = 0U;
    void* p_out = nullptr;
    void* p_x1 = nullptr;
    void* p_x2 = nullptr;
    MF_CHECK(route->allocate_device_buffer(out_elems * sizeof(float), 256U, h_out, p_out, bda_out));
    MF_CHECK(route->allocate_device_buffer(x1_elems * sizeof(float), 256U, h_x1, p_x1, bda_x1));
    MF_CHECK(route->allocate_device_buffer(x2_elems * sizeof(float), 256U, h_x2, p_x2, bda_x2));

    auto* f_x1 = static_cast<float*>(p_x1);
    auto* f_x2 = static_cast<float*>(p_x2);
    auto* f_out = static_cast<float*>(p_out);
    for (std::uint64_t i = 0U; i < x1_elems; ++i) {
      f_x1[i] = det_val(static_cast<std::uint32_t>(i), 17U + dmode);
    }
    if (is_pdist) {
      std::memcpy(f_x2, f_x1, static_cast<std::size_t>(x1_elems * sizeof(float)));
    } else {
      for (std::uint64_t i = 0U; i < x2_elems; ++i) {
        f_x2[i] = det_val(static_cast<std::uint32_t>(i), 91U + dmode);
      }
    }
    std::fill_n(f_out, static_cast<std::size_t>(out_elems), -12345.0f);

    std::uint32_t s_flags = ((dmode & 7U) << 2U) | (is_pdist ? (1U << 5U) : 0U);
    std::uint32_t s_p = P;
    std::uint32_t s_r = R;
    std::uint32_t s_m = M;
    std::uint32_t s_pbits = float_bits(dmode == 1U ? 1.0f : 2.0f);
    std::uint32_t s_invp = float_bits(dmode == 1U ? 1.0f : 0.5f);

    auto as_bytes = [](void* p) noexcept { return static_cast<std::byte*>(p); };
    std::array<vk::VulkanLaunchBuffer, 9> views{{
        {as_bytes(p_out), static_cast<std::size_t>(out_elems * sizeof(float)), true, 0},
        {as_bytes(p_x1), static_cast<std::size_t>(x1_elems * sizeof(float)), false, 0},
        {as_bytes(p_x2), static_cast<std::size_t>(x2_elems * sizeof(float)), false, 0},
        {as_bytes(&s_flags), sizeof(s_flags), false, 0},
        {as_bytes(&s_p), sizeof(s_p), false, 0},
        {as_bytes(&s_r), sizeof(s_r), false, 0},
        {as_bytes(&s_m), sizeof(s_m), false, 0},
        {as_bytes(&s_pbits), sizeof(s_pbits), false, 0},
        {as_bytes(&s_invp), sizeof(s_invp), false, 0},
    }};

    const std::uint32_t gx = (R + 63U) / 64U;
    const std::uint32_t gy = (P + 31U) / 32U;
    const std::uint32_t gz = B;
    const std::uint32_t elem_count = gx * 128U;

    if (path_kind == 0) {
      vk::VulkanAsyncTicket ticket{};
      diag.clear();
      MF_CHECK(route->submit_async(*mod, views, elem_count, 0U, ticket, diag, gy, gz));
      MF_CHECK(route->flush_async(diag));
      MF_CHECK(route->wait_ticket(ticket, UINT64_C(10000000000)));
    } else if (path_kind == 1) {
      std::array<vk::VulkanBatchDispatch, 1> batch{{
          {mod.get(), views, elem_count, 0U, gy, gz},
      }};
      std::array<vk::VulkanAsyncTicket, 1> tickets{};
      diag.clear();
      MF_CHECK(route->submit_async_batch(batch, tickets, diag));
      MF_CHECK(route->flush_async(diag));
      MF_CHECK(route->wait_ticket(tickets[0], UINT64_C(10000000000)));
    } else {
      diag.clear();
      auto frame = route->prepare_launch(*mod, views, elem_count, diag, gy, gz);
      MF_CHECK(frame != nullptr);
      mf_runtime_execution exec{};
      const auto binding = frame->binding();
      const auto req = frame->request();
      MF_CHECK(req.grid[0] == gx && req.grid[1] == gy && req.grid[2] == gz);
      MF_CHECK(mf_runtime_execution_bind(&exec, &binding) == MF_BACKEND_SUCCESS);
      MF_CHECK(mf_runtime_submit(&exec, &req, frame->event()) == MF_BACKEND_SUCCESS);
      MF_CHECK(mf_runtime_wait(&exec, frame->event(), UINT64_C(10000000000)) == MF_BACKEND_SUCCESS);
      MF_CHECK(frame->complete(diag));
    }

    double max_err = 0.0;
    if (is_pdist) {
      std::uint64_t idx = 0U;
      for (std::uint32_t pi = 0U; pi < P; ++pi) {
        for (std::uint32_t rj = pi + 1U; rj < R; ++rj) {
          double acc = 0.0;
          for (std::uint32_t k = 0U; k < M; ++k) {
            const double d = static_cast<double>(f_x1[pi * M + k]) -
                             static_cast<double>(f_x1[rj * M + k]);
            acc += (dmode == 1U) ? std::abs(d) : (d * d);
          }
          const double ref = (dmode == 0U) ? std::sqrt(acc) : acc;
          const double err = std::abs(static_cast<double>(f_out[idx++]) - ref);
          if (err > max_err) {
            max_err = err;
          }
        }
      }
      MF_CHECK(idx == out_elems);
    } else {
      for (std::uint32_t b = 0U; b < B; ++b) {
        for (std::uint32_t pi = 0U; pi < P; ++pi) {
          for (std::uint32_t rj = 0U; rj < R; ++rj) {
            double acc = 0.0;
            const std::uint64_t a_off = (static_cast<std::uint64_t>(b) * P + pi) * M;
            const std::uint64_t b_off = (static_cast<std::uint64_t>(b) * R + rj) * M;
            for (std::uint32_t k = 0U; k < M; ++k) {
              const double d = static_cast<double>(f_x1[a_off + k]) -
                               static_cast<double>(f_x2[b_off + k]);
              acc += (dmode == 1U) ? std::abs(d) : (d * d);
            }
            const double ref = (dmode == 0U) ? std::sqrt(acc) : acc;
            const std::uint64_t out_idx = (static_cast<std::uint64_t>(b) * P + pi) * R + rj;
            const double err = std::abs(static_cast<double>(f_out[out_idx]) - ref);
            if (err > max_err) {
              max_err = err;
            }
          }
        }
      }
    }
    MF_CHECK(max_err < 1e-4);

    // Negative bounds tests (must fail cleanly without submitting invalid Vulkan work).
    if (path_kind == 0) {
      vk::VulkanAsyncTicket bad_t{};
      MF_CHECK(!route->submit_async(*mod, views, elem_count, 0U, bad_t, diag, 0U, gz));
      MF_CHECK(!route->submit_async(*mod, views, elem_count, 0U, bad_t, diag, gy, 0U));
      if (max_wg[1] < std::numeric_limits<std::uint32_t>::max()) {
        MF_CHECK(!route->submit_async(*mod, views, elem_count, 0U, bad_t, diag, max_wg[1] + 1U, 1U));
      }
      if (max_wg[2] < std::numeric_limits<std::uint32_t>::max()) {
        MF_CHECK(!route->submit_async(*mod, views, elem_count, 0U, bad_t, diag, 1U, max_wg[2] + 1U));
      }
      MF_CHECK(route->prepare_launch(*mod, views, elem_count, diag, 0U, 1U) == nullptr);
      MF_CHECK(route->prepare_launch(*mod, views, elem_count, diag, 1U, 0U) == nullptr);
    }

    route->free_device_buffer(h_x2);
    route->free_device_buffer(h_x1);
    route->free_device_buffer(h_out);
  };

  // Batched 3D cdist L2 via submit_async (1 dispatch: grid=(2,4,2)).
  run_cdist_3d_case(2U, 128U, 128U, 64U, 0U, false, 0);
  // 2D pdist L2 via submit_async_batch (1 dispatch: grid=(2,4,1)).
  run_cdist_3d_case(1U, 128U, 128U, 64U, 0U, true, 1);
  // Non-tile-multiple batched 3D cdist L1 via prepare_launch (1 dispatch: grid=(2,2,3)).
  run_cdist_3d_case(3U, 37U, 71U, 19U, 1U, false, 2);

  // Optional live 1-dispatch 3D speed benchmark (METAFLUX_BENCH_CDIST3D=1).
  if (const char* bench_env = std::getenv("METAFLUX_BENCH_CDIST3D");
      bench_env != nullptr && bench_env[0] == '1') {
    auto bench_shape = [&](const char* label, std::uint32_t B, std::uint32_t P, std::uint32_t R,
                           std::uint32_t M, bool is_pdist) {
      const std::uint64_t x1_elems = static_cast<std::uint64_t>(B) * P * M;
      const std::uint64_t x2_elems = static_cast<std::uint64_t>(B) * R * M;
      const std::uint64_t out_elems = is_pdist ? (static_cast<std::uint64_t>(P) * (P - 1U) / 2U)
                                               : (static_cast<std::uint64_t>(B) * P * R);
      std::uint64_t h_out = 0U, h_x1 = 0U, h_x2 = 0U;
      std::uint64_t bda_out = 0U, bda_x1 = 0U, bda_x2 = 0U;
      void* p_out = nullptr;
      void* p_x1 = nullptr;
      void* p_x2 = nullptr;
      MF_CHECK(route->allocate_device_buffer(out_elems * sizeof(float), 256U, h_out, p_out, bda_out));
      MF_CHECK(route->allocate_device_buffer(x1_elems * sizeof(float), 256U, h_x1, p_x1, bda_x1));
      MF_CHECK(route->allocate_device_buffer(x2_elems * sizeof(float), 256U, h_x2, p_x2, bda_x2));
      std::uint32_t s_flags = is_pdist ? (1U << 5U) : 0U;
      std::uint32_t s_p = P, s_r = R, s_m = M;
      std::uint32_t s_pbits = float_bits(2.0f), s_invp = float_bits(0.5f);
      auto as_bytes_b = [](void* p) noexcept { return static_cast<std::byte*>(p); };
      std::array<vk::VulkanLaunchBuffer, 9> views{{
          {as_bytes_b(p_out), static_cast<std::size_t>(out_elems * sizeof(float)), true, 0},
          {as_bytes_b(p_x1), static_cast<std::size_t>(x1_elems * sizeof(float)), false, 0},
          {as_bytes_b(p_x2), static_cast<std::size_t>(x2_elems * sizeof(float)), false, 0},
          {as_bytes_b(&s_flags), sizeof(s_flags), false, 0},
          {as_bytes_b(&s_p), sizeof(s_p), false, 0},
          {as_bytes_b(&s_r), sizeof(s_r), false, 0},
          {as_bytes_b(&s_m), sizeof(s_m), false, 0},
          {as_bytes_b(&s_pbits), sizeof(s_pbits), false, 0},
          {as_bytes_b(&s_invp), sizeof(s_invp), false, 0},
      }};
      const std::uint32_t gx = (R + 63U) / 64U;
      const std::uint32_t gy = (P + 31U) / 32U;
      const std::uint32_t gz = B;
      const std::uint32_t elem_count = gx * 128U;
      vk::VulkanAsyncTicket tk{};
      for (int w = 0; w < 5; ++w) {
        MF_CHECK(route->submit_async(*mod, views, elem_count, 0U, tk, diag, gy, gz));
        MF_CHECK(route->flush_async(diag));
        MF_CHECK(route->wait_ticket(tk, UINT64_C(10000000000)));
      }
      std::vector<double> us_samples;
      constexpr int kIters = 25;
      us_samples.reserve(kIters);
      for (int it = 0; it < kIters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        MF_CHECK(route->submit_async(*mod, views, elem_count, 0U, tk, diag, gy, gz));
        MF_CHECK(route->flush_async(diag));
        MF_CHECK(route->wait_ticket(tk, UINT64_C(10000000000)));
        const auto t1 = std::chrono::steady_clock::now();
        us_samples.push_back(
            std::chrono::duration<double, std::micro>(t1 - t0).count());
      }
      std::sort(us_samples.begin(), us_samples.end());
      const double med_us = us_samples[us_samples.size() / 2U];
      const double pairs = is_pdist ? (0.5 * P * R) : (static_cast<double>(B) * P * R);
      const double gflops = (3.0 * pairs * M) / (med_us * 1e3);
      std::printf("BENCH_CDIST3D %s grid=(%u,%u,%u) median_us=%.2f gflops=%.1f\n", label, gx, gy,
                  gz, med_us, gflops);
      route->free_device_buffer(h_x2);
      route->free_device_buffer(h_x1);
      route->free_device_buffer(h_out);
    };
    bench_shape("cdist_1x512x512x128", 1U, 512U, 512U, 128U, false);
    bench_shape("cdist_4x512x512x128", 4U, 512U, 512U, 128U, false);
    bench_shape("pdist_1024x128", 1U, 1024U, 1024U, 128U, true);
  }
  mod.reset();
  route.reset();

  // 9. SharedVulkanRuntime: multi-provider route + pipeline reuse + ScopedVulkanLaunchDimZ 3D
  //    dispatch across CachedVulkanProvider (with concurrent multi-thread execution).
  SpirvDiskCacheOptions shared_opt;
  shared_opt.cache_dir = work_dir / "shared_rt_cache";
  shared_opt.compiler_fingerprint = "fp-shared-rt";
  SpirvArtifactDiskCache local_cache(shared_opt);
  auto shared_rt = std::make_shared<metaflux::runtime::SharedVulkanRuntime>();

  auto p1 = metaflux::runtime::make_cached_vulkan_provider(&local_cache, shared_rt);
  auto p2 = metaflux::runtime::make_cached_vulkan_provider(&local_cache, shared_rt);
  MF_CHECK(p1 != nullptr && p2 != nullptr);

  const metaflux::runtime::PrepareRequest prep_req{cdist_ir, 0U, {}};
  auto call1 = p1->prepare(prep_req);
  MF_CHECK(call1 != nullptr);
  auto call2 = p2->prepare(prep_req);
  MF_CHECK(call2 != nullptr);

  const auto rt_stats = shared_rt->stats();
  MF_CHECK(rt_stats.route_reuses >= 1U);
  MF_CHECK(rt_stats.pipeline_misses == 1U);
  MF_CHECK(rt_stats.pipeline_hits >= 1U);

  // Dispatch batched 3D cdist (B=2, P=64, R=128, M=32) through CachedVulkanCall + ScopedVulkanLaunchDimZ.
  constexpr std::uint32_t kB = 2U, kP = 64U, kR = 128U, kM = 32U;
  constexpr std::uint64_t kOutBytes = static_cast<std::uint64_t>(kB) * kP * kR * sizeof(float);
  constexpr std::uint64_t kX1Bytes = static_cast<std::uint64_t>(kB) * kP * kM * sizeof(float);
  constexpr std::uint64_t kX2Bytes = static_cast<std::uint64_t>(kB) * kR * kM * sizeof(float);

  auto run_provider_3d = [&](metaflux::runtime::Provider& prov, metaflux::runtime::PreparedCall& call,
                             std::uint32_t salt) {
    metaflux::backend::DeviceBufferInfo b_out{}, b_x1{}, b_x2{};
    MF_CHECK(prov.allocate_device_buffer(kOutBytes, 256U, 0U, b_out) == MF_SHARED_SUCCESS);
    MF_CHECK(prov.allocate_device_buffer(kX1Bytes, 256U, 0U, b_x1) == MF_SHARED_SUCCESS);
    MF_CHECK(prov.allocate_device_buffer(kX2Bytes, 256U, 0U, b_x2) == MF_SHARED_SUCCESS);

    auto* fx1 = static_cast<float*>(b_x1.mapped_ptr);
    auto* fx2 = static_cast<float*>(b_x2.mapped_ptr);
    auto* fout = static_cast<float*>(b_out.mapped_ptr);
    for (std::uint64_t i = 0U; i < static_cast<std::uint64_t>(kB) * kP * kM; ++i) {
      fx1[i] = det_val(static_cast<std::uint32_t>(i), salt);
    }
    for (std::uint64_t i = 0U; i < static_cast<std::uint64_t>(kB) * kR * kM; ++i) {
      fx2[i] = det_val(static_cast<std::uint32_t>(i), salt + 31U);
    }

    std::uint32_t s_flags = (1U << 2U); // f32 L1 cdist
    std::uint32_t s_p = kP, s_r = kR, s_m = kM;
    std::uint32_t s_pbits = float_bits(1.0f), s_invp = float_bits(1.0f);

    std::array<metaflux::backend::Argument, 9> args{{
        metaflux::backend::DeviceBufferArgument{b_out.handle, 0U, kOutBytes, true},
        metaflux::backend::DeviceBufferArgument{b_x1.handle, 0U, kX1Bytes, false},
        metaflux::backend::DeviceBufferArgument{b_x2.handle, 0U, kX2Bytes, false},
        s_flags,
        s_p,
        s_r,
        s_m,
        s_pbits,
        s_invp,
    }};
    auto as_bytes_p = [](void* p) noexcept { return static_cast<std::byte*>(p); };
    std::array<vk::VulkanLaunchBuffer, 9> views{{
        {nullptr, 0U, true, 0},
        {nullptr, 0U, false, 0},
        {nullptr, 0U, false, 0},
        {as_bytes_p(&s_flags), sizeof(s_flags), false, 0},
        {as_bytes_p(&s_p), sizeof(s_p), false, 0},
        {as_bytes_p(&s_r), sizeof(s_r), false, 0},
        {as_bytes_p(&s_m), sizeof(s_m), false, 0},
        {as_bytes_p(&s_pbits), sizeof(s_pbits), false, 0},
        {as_bytes_p(&s_invp), sizeof(s_invp), false, 0},
    }};

    metaflux::runtime::LaunchRequest lreq{};
    lreq.arguments = args;
    lreq.buffers = views;
    lreq.dimensions = metaflux::backend::LaunchDimensions{
        .grid_x = (kR + 63U) / 64U,
        .block_x = 128U,
        .grid_y = (kP + 31U) / 32U,
        .block_y = 1U,
    };
    lreq.element_count = lreq.dimensions.grid_x * 128U;
    lreq.mode = metaflux::backend::LaunchMode::Async;
    lreq.native_compatible = true;
    lreq.has_device_buffers = true;

    {
      metaflux::runtime::ScopedVulkanLaunchDimZ bad_z(0U, 1U);
      MF_CHECK(!call.supports(lreq));
    }
    {
      metaflux::runtime::ScopedVulkanLaunchDimZ bad_bz(kB, 2U);
      MF_CHECK(!call.supports(lreq));
    }
    {
      metaflux::runtime::ScopedVulkanLaunchDimZ dim_z(kB, 1U);
      MF_CHECK(call.supports(lreq));
      const auto res = call.launch(lreq);
      MF_CHECK(res.status == MF_SHARED_SUCCESS && res.async_ticket != 0U);
      MF_CHECK(prov.flush_provider() == MF_SHARED_SUCCESS);
      MF_CHECK(prov.wait_async_ticket(res.async_ticket, UINT64_C(10000000000)) ==
               MF_SHARED_SUCCESS);
    }

    double max_err = 0.0;
    for (std::uint32_t b = 0U; b < kB; ++b) {
      for (std::uint32_t pi = 0U; pi < kP; ++pi) {
        for (std::uint32_t rj = 0U; rj < kR; ++rj) {
          double acc = 0.0;
          for (std::uint32_t k = 0U; k < kM; ++k) {
            acc += std::abs(static_cast<double>(fx1[(b * kP + pi) * kM + k]) -
                            static_cast<double>(fx2[(b * kR + rj) * kM + k]));
          }
          const double err = std::abs(static_cast<double>(fout[(b * kP + pi) * kR + rj]) - acc);
          if (err > max_err) {
            max_err = err;
          }
        }
      }
    }
    MF_CHECK(max_err < 1e-4);
    prov.free_device_buffer(b_x2.handle);
    prov.free_device_buffer(b_x1.handle);
    prov.free_device_buffer(b_out.handle);
  };

  std::thread t1([&]() { run_provider_3d(*p1, *call1, 5U); });
  std::thread t2([&]() { run_provider_3d(*p2, *call2, 13U); });
  t1.join();
  t2.join();

  call1.reset();
  call2.reset();
  p1.reset();
  p2.reset();
  shared_rt->reset();
  shared_rt.reset();
}

} // namespace

int main(int argc, char** argv) {
  const fs::path work_dir = make_temp_dir("main");
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  } cleanup{work_dir};

  // 1. Verify ELF build-id fingerprint detection on metafluxd binary and self.
  if (argc >= 2 && argv[1] != nullptr && argv[1][0] != '\0') {
    const std::string daemon_fp = metaflux::runtime::detect_elf_binary_fingerprint(argv[1]);
    MF_CHECK(daemon_fp.rfind("elf-gnu-build-id:", 0U) == 0U);
    MF_CHECK(daemon_fp == metaflux::runtime::detect_elf_binary_fingerprint(argv[1]));
  }
  const std::string self_fp = metaflux::runtime::detect_current_binary_fingerprint();
  MF_CHECK(self_fp.rfind("elf-gnu-build-id:", 0U) == 0U);

  const auto profile = make_test_profile();
  const std::array<std::uint32_t, 3> wg128{128U, 1U, 1U};
  const std::array<std::uint32_t, 3> wg32{32U, 1U, 1U};
  const std::string ir_a = "kernel_ir_v1:add_f32:body_a";
  const std::string ir_b = "kernel_ir_v1:add_f32:body_b";

  // 2. Miss -> Store -> Memory Hit -> Clear Memory -> Disk Hit (exact match).
  const fs::path cache_dir = work_dir / "cache1";
  SpirvDiskCacheOptions opt1;
  opt1.cache_dir = cache_dir;
  opt1.compiler_fingerprint = "compiler-build-v1-aaaa";
  SpirvArtifactDiskCache cache_v1(opt1);

  const std::string key_a = cache_v1.compute_key(profile, wg128, ir_a);
  MF_CHECK(key_a.size() == 64U);
  MF_CHECK(key_a != cache_v1.compute_key(profile, wg32, ir_a));
  MF_CHECK(key_a != cache_v1.compute_key(profile, wg128, ir_b));
  auto profile_mod = profile;
  profile_mod.feature_flags ^= 1U;
  MF_CHECK(key_a != cache_v1.compute_key(profile_mod, wg128, ir_a));
  auto profile_env_mod = profile;
  std::snprintf(profile_env_mod.target_environment, sizeof(profile_env_mod.target_environment),
                "vulkan1.3-nvidia");
  MF_CHECK(key_a != cache_v1.compute_key(profile_env_mod, wg128, ir_a));

  VulkanProgram out{};
  MF_CHECK(!cache_v1.lookup(key_a, out));
  MF_CHECK(cache_v1.stats().misses == 1U);

  const VulkanProgram expected_a = make_test_program(42U);
  cache_v1.store(key_a, expected_a);
  MF_CHECK(cache_v1.stats().disk_writes == 1U);

  out = {};
  MF_CHECK(cache_v1.lookup(key_a, out));
  MF_CHECK(cache_v1.stats().memory_hits == 1U);
  check_programs_equal(expected_a, out);

  cache_v1.clear_memory_cache();
  out = {};
  MF_CHECK(cache_v1.lookup(key_a, out));
  MF_CHECK(cache_v1.stats().disk_hits == 1U);
  check_programs_equal(expected_a, out);

  // 3. Automatic invalidation when compiler binary fingerprint changes.
  SpirvDiskCacheOptions opt2 = opt1;
  opt2.compiler_fingerprint = "compiler-build-v2-bbbb";
  SpirvArtifactDiskCache cache_v2(opt2);
  const std::string key_a_v2 = cache_v2.compute_key(profile, wg128, ir_a);
  MF_CHECK(key_a_v2 != key_a);
  out = {};
  MF_CHECK(!cache_v2.lookup(key_a_v2, out));
  MF_CHECK(cache_v2.stats().misses == 1U);
  MF_CHECK(cache_v2.stats().disk_hits == 0U);

  // 4. Corruption detection (flipped byte -> CRC32 failure -> auto-unlink + self-heal).
  const fs::path entry_file = cache_dir / (key_a + ".mfspvc");
  MF_CHECK(fs::exists(entry_file));
  {
    std::fstream f(entry_file, std::ios::in | std::ios::out | std::ios::binary);
    MF_CHECK(f.is_open());
    f.seekg(static_cast<std::streamoff>(sizeof(std::uint64_t) * 4U));
    char ch = 0;
    MF_CHECK(static_cast<bool>(f.get(ch)));
    ch = static_cast<char>(static_cast<unsigned char>(ch) ^ 0x5AU);
    f.seekp(static_cast<std::streamoff>(sizeof(std::uint64_t) * 4U));
    f.put(ch);
    MF_CHECK(f.good());
  }
  cache_v1.clear_memory_cache();
  out = {};
  MF_CHECK(!cache_v1.lookup(key_a, out));
  MF_CHECK(cache_v1.stats().corrupt_rejections == 1U);
  MF_CHECK(!fs::exists(entry_file));

  // Self-heal by storing fresh artifact.
  cache_v1.store(key_a, expected_a);
  cache_v1.clear_memory_cache();
  out = {};
  MF_CHECK(cache_v1.lookup(key_a, out));
  check_programs_equal(expected_a, out);

  // 5. Env bypass & disabled-disk mode.
  ::setenv("METAFLUX_SPIRV_DISK_CACHE", "0", 1);
  MF_CHECK(!metaflux::runtime::spirv_disk_cache_env_enabled());
  ::setenv("METAFLUX_SPIRV_DISK_CACHE", "1", 1);
  MF_CHECK(metaflux::runtime::spirv_disk_cache_env_enabled());
  ::unsetenv("METAFLUX_SPIRV_DISK_CACHE");
  MF_CHECK(metaflux::runtime::spirv_disk_cache_env_enabled());

  const fs::path disabled_dir = work_dir / "cache_disabled";
  SpirvDiskCacheOptions opt_disabled;
  opt_disabled.cache_dir = disabled_dir;
  opt_disabled.compiler_fingerprint = "fp-disabled";
  opt_disabled.enable_disk = false;
  SpirvArtifactDiskCache cache_disabled(opt_disabled);
  MF_CHECK(!cache_disabled.disk_enabled());
  const std::string key_d = cache_disabled.compute_key(profile, wg128, ir_a);
  cache_disabled.store(key_d, expected_a);
  MF_CHECK(cache_disabled.stats().disk_writes == 0U);
  MF_CHECK(!fs::exists(disabled_dir));

  // 6. Bounded eviction on max_disk_entries.
  const fs::path bounded_dir = work_dir / "cache_bounded";
  SpirvDiskCacheOptions opt_bounded;
  opt_bounded.cache_dir = bounded_dir;
  opt_bounded.compiler_fingerprint = "fp-bounded";
  opt_bounded.max_disk_entries = 3U;
  opt_bounded.max_memory_entries = 0U;
  SpirvArtifactDiskCache cache_bounded(opt_bounded);
  std::string last_key;
  VulkanProgram last_prog{};
  for (std::uint32_t i = 0U; i < 6U; ++i) {
    const std::string k =
        cache_bounded.compute_key(profile, wg128, "kernel_ir_bounded_" + std::to_string(i));
    const VulkanProgram p = make_test_program(100U + i);
    cache_bounded.store(k, p);
    last_key = k;
    last_prog = p;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  std::size_t file_count = 0U;
  for (const auto& de : fs::directory_iterator(bounded_dir)) {
    if (de.path().extension() == ".mfspvc") {
      ++file_count;
    }
  }
  MF_CHECK(file_count <= 3U);
  MF_CHECK(cache_bounded.stats().evictions >= 3U);
  out = {};
  MF_CHECK(cache_bounded.lookup(last_key, out));
  check_programs_equal(last_prog, out);

  // 7. Verify VulkanExecutionRoute::buffer_map_epoch() & lookup_device_buffers_batch()
  //    invalidation on allocate/free (when a live Vulkan device is available).
  ::setenv("METAFLUX_VULKAN_EXECUTION", "1", 1);
  if (auto route = metaflux::backend::vulkan::create_vulkan_execution_route();
      route != nullptr && route->ready()) {
    const std::uint64_t ep0 = route->buffer_map_epoch();
    MF_CHECK(ep0 >= 1U);

    std::uint64_t h1 = 0U, bda1 = 0U;
    void* p1 = nullptr;
    MF_CHECK(route->allocate_device_buffer(4096U, 256U, h1, p1, bda1));
    const std::uint64_t ep1 = route->buffer_map_epoch();
    MF_CHECK(ep1 > ep0);

    std::uint64_t h2 = 0U, bda2 = 0U;
    void* p2 = nullptr;
    MF_CHECK(route->allocate_device_buffer(8192U, 256U, h2, p2, bda2));
    const std::uint64_t ep2 = route->buffer_map_epoch();
    MF_CHECK(ep2 > ep1);

    const std::array<std::uint64_t, 3> handles{h1, 0U, h2};
    std::array<void*, 3> ptrs{};
    std::array<std::uint64_t, 3> sizes{};
    std::uint64_t batch_ep = 0U;
    MF_CHECK(route->lookup_device_buffers_batch(handles.data(), handles.size(), ptrs.data(),
                                                sizes.data(), &batch_ep));
    MF_CHECK(batch_ep == ep2);
    MF_CHECK(ptrs[0] == p1 && sizes[0] == 4096U);
    MF_CHECK(ptrs[1] == nullptr && sizes[1] == 0U);
    MF_CHECK(ptrs[2] == p2 && sizes[2] == 8192U);

    // Freeing h1 must advance buffer_map_epoch() and reject stale lookups immediately.
    route->free_device_buffer(h1);
    const std::uint64_t ep3 = route->buffer_map_epoch();
    MF_CHECK(ep3 > ep2);
    void* stale_ptr = nullptr;
    std::uint64_t stale_sz = 0U;
    MF_CHECK(!route->lookup_device_buffer(h1, stale_ptr, stale_sz));
    MF_CHECK(!route->lookup_device_buffers_batch(handles.data(), handles.size(), ptrs.data(),
                                                 sizes.data(), &batch_ep));

    // Remaining live handle h2 must still resolve cleanly.
    const std::array<std::uint64_t, 1> live_handles{h2};
    std::array<void*, 1> live_ptrs{};
    std::array<std::uint64_t, 1> live_sizes{};
    MF_CHECK(route->lookup_device_buffers_batch(live_handles.data(), live_handles.size(),
                                                live_ptrs.data(), live_sizes.data(), &batch_ep));
    MF_CHECK(batch_ep == ep3);
    MF_CHECK(live_ptrs[0] == p2 && live_sizes[0] == 8192U);
    route->free_device_buffer(h2);
  }

  run_live_3d_cdist_and_shared_runtime_tests(work_dir);

  std::cout << "spirv_disk_cache_test: PASS (build_id=" << self_fp << ")\n";
  return 0;
}
