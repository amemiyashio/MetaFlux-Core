/* Live Radeon 780M + NVMe Cross-Component Out-of-Core Integration Gate:
 *   mf_moe_tier_t (io_uring O_DIRECT NVMe <-> 2 MiB-THP L2 <-> HostCached L1)
 *     <-> VulkanExecutionRoute (VK_EXT_external_memory_host, 0 B H2D/D2H)
 *     <-> PTX -> SPIR-V 1.6 metaflux_general_gemm_f16 Wave32 CoopMat GEMM.
 *
 * Proves that the generic PTX -> SPIR-V VulkanExecutionRoute executes Wave32
 * VK_KHR_cooperative_matrix FP16 GEMMs directly over NVMe-streamed 4 MiB tiles
 * in both GPU-native HostCached L1 and VK_EXT_external_memory_host L2 with
 * 0 staged copies (14/14 = 100% direct SSBO bindings per dispatch), live
 * Zipfian L1 promotion, 4.0x bounded-L2 thrash + CLOCK eviction, and hardware
 * beta=1.0f 2D K-split accumulation verified against float64 CPU references. */
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/compiler/targets/vulkan/lowering.hpp"
#include "metaflux/compute/engines/vulkan/worker.hpp"
#include "metaflux/compiler/frontends/ptx.hpp"
#include "metaflux/hal/binding/execution.h"
#include "metaflux/storage/kvstore/moe_tier.h"
#include "metaflux/storage/blockio/nvme_selfcheck.h"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <unistd.h>

namespace {

constexpr std::uint32_t kM = 1024U;
constexpr std::uint32_t kK = 2048U;
constexpr std::uint32_t kNTile = 1024U;
constexpr std::uint32_t kTileElems = kK * kNTile;
constexpr std::uint32_t kTileBytes = kTileElems * sizeof(std::uint16_t);  /* 4.00 MiB = 1 SQE */
constexpr std::uint32_t kGroups = 4U;
constexpr std::uint32_t kTilesPerGroup = 32U;
constexpr std::uint32_t kTotalTiles = kGroups * kTilesPerGroup;           /* 128 tiles = 512 MiB */
constexpr std::uint32_t kL1Slots = 4U;                                    /* 16 MiB (32x overcommit) */
constexpr std::uint32_t kL2Slots = 16U;                                   /* 64 MiB zero-copy L2 */
constexpr std::uint32_t kWaveTiles = 2U;                                  /* 8 MiB per prefetch wave */
constexpr std::uint32_t kPrefetchWaves = 4U;                              /* 4 concurrent io_uring waves */
constexpr std::uint32_t kGpuWaveRing = 4U;                                /* 4-wave C ring (8 x 2 MiB = 16 MiB) */
constexpr std::uint32_t kMaxGpuInFlight = 2U;                             /* retire w-2 (2-3 GPU waves overlapped) */
constexpr std::uint32_t kScalarPageBytes = 4096U;                         /* 1 scalar page per ring slot */
constexpr std::uint32_t kScalarStride = 256U;                             /* >= ssbo_offset_align */

constexpr std::string_view kGemmF16Ptx = R"ptx(
.version 9.0
.target sm_70
.address_size 64
.visible .entry metaflux_general_gemm_f16(
  .param .u64 destination,
  .param .u64 left,
  .param .u64 right,
  .param .u32 element_count,
  .param .u32 transpose_left,
  .param .u32 transpose_right,
  .param .u32 rows,
  .param .u32 columns,
  .param .u32 inner,
  .param .u32 leading_left,
  .param .u32 leading_right,
  .param .u32 leading_destination,
  .param .u32 alpha_bits,
  .param .u32 beta_bits
)
{
  .reg .u32 %r0;
  .reg .u64 %rd<2>;
  ld.param.u64 %rd0, [destination];
  ld.param.u64 %rd1, [left];
  ld.global.u32 %r0, [%rd1];
  st.global.u32 [%rd0], %r0;
  ret;
}
)ptx";

std::uint64_t now_us() noexcept {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<std::uint64_t>(ts.tv_sec) * UINT64_C(1000000) +
         static_cast<std::uint64_t>(ts.tv_nsec / 1000L);
}

/* Exact IEEE-754 float32 <-> float16 conversion for deterministic dyadic test inputs. */
std::uint16_t f32_to_f16(float x) noexcept {
  std::uint32_t u = 0U;
  std::memcpy(&u, &x, sizeof(u));
  const std::uint32_t sign = (u >> 16U) & 0x8000U;
  std::int32_t exp = static_cast<std::int32_t>((u >> 23U) & 0xFFU) - 127 + 15;
  std::uint32_t frac = u & 0x7FFFFFU;
  if (exp <= 0) {
    return static_cast<std::uint16_t>(sign);
  }
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  const std::uint32_t h = sign | (static_cast<std::uint32_t>(exp) << 10U) | (frac >> 13U);
  return static_cast<std::uint16_t>(h + ((frac >> 12U) & 1U));
}

float f16_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16U;
  const std::uint32_t exp = (h >> 10U) & 0x1FU;
  const std::uint32_t frac = h & 0x3FFU;
  std::uint32_t u = 0U;
  if (exp == 0U) {
    if (frac == 0U) {
      u = sign;
    } else {
      float v = std::ldexp(static_cast<float>(frac), -24);
      return (sign != 0U) ? -v : v;
    }
  } else if (exp == 31U) {
    u = sign | 0x7F800000U | (frac << 13U);
  } else {
    u = sign | ((exp - 15U + 127U) << 23U) | (frac << 13U);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

float a_elem_f32(std::uint32_t r, std::uint32_t k) noexcept {
  const std::int32_t v = static_cast<std::int32_t>((r * 17U + k * 31U) & 15U) - 7;
  return static_cast<float>(v) * 0.03125f;
}

float b_elem_f32(std::uint32_t pat_id, std::uint32_t k, std::uint32_t c) noexcept {
  const std::int32_t v = static_cast<std::int32_t>((pat_id * 13U + k * 7U + c * 11U) & 15U) - 7;
  return static_cast<float>(v) * 0.015625f;
}

std::uint32_t tile_pat_id(std::uint32_t global_tile) noexcept {
  const std::uint32_t g = global_tile / kTilesPerGroup;
  const std::uint32_t lt = global_tile % kTilesPerGroup;
  return (g * 131U + lt * 17U) & 15U;
}

struct WorkerHostRegBridge {
  metaflux::backend::vulkan::VulkanExecutionRoute* route = nullptr;
  std::unordered_map<const void*, std::uint64_t> handles;
};

int worker_gpu_register(void* ctx, const void* host_ptr, size_t bytes, uint64_t* out_gpu_va) {
  auto* bridge = static_cast<WorkerHostRegBridge*>(ctx);
  if (bridge == nullptr || bridge->route == nullptr || host_ptr == nullptr || bytes == 0U) {
    return -1;
  }
  std::uint64_t handle = 0U;
  std::uint64_t bda = 0U;
  if (!bridge->route->register_host_buffer(const_cast<void*>(host_ptr),
                                           static_cast<std::uint64_t>(bytes), handle, bda)) {
    return -1;
  }
  bridge->handles[host_ptr] = handle;
  if (out_gpu_va != nullptr) {
    /* Non-zero opaque GPU tag (VulkanExecutionRoute binds by direct host address range). */
    *out_gpu_va = (bda != 0U) ? bda : handle;
  }
  return 0;
}

void worker_gpu_unregister(void* ctx, const void* host_ptr, size_t /*bytes*/) {
  auto* bridge = static_cast<WorkerHostRegBridge*>(ctx);
  if (bridge == nullptr || bridge->route == nullptr || host_ptr == nullptr) {
    return;
  }
  const auto it = bridge->handles.find(host_ptr);
  if (it != bridge->handles.end()) {
    bridge->route->unregister_host_buffer(it->second);
    bridge->handles.erase(it);
  }
}

std::string make_temp_dir(const char* tag) {
  const char* base = std::getenv("TMPDIR");
  if (base == nullptr || base[0] == '\0') {
    base = "tmp";
  }
  std::filesystem::create_directories(base);
  std::string tmpl = std::string(base) + "/mf_vk_worker_" + tag + "_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char* res = mkdtemp(buf.data());
  assert(res != nullptr);
  return std::string(res);
}

struct ScalarSlots {
  std::uint8_t* base = nullptr;

  void set_u32(std::size_t idx, std::uint32_t value) noexcept {
    std::memcpy(base + idx * kScalarStride, &value, sizeof(value));
  }

  void set_f32(std::size_t idx, float value) noexcept {
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &value, sizeof(bits));
    set_u32(idx, bits);
  }

  std::byte* ptr(std::size_t idx) noexcept {
    return reinterpret_cast<std::byte*>(base + idx * kScalarStride);
  }
};

metaflux::backend::vulkan::VulkanAsyncTicket submit_gemm_tile_async(
    metaflux::backend::vulkan::VulkanExecutionRoute& route,
    metaflux::backend::vulkan::VulkanKernelModule& module,
    ScalarSlots& scalars,
    std::uint16_t* c_tile,
    const std::uint16_t* a_buf,
    const void* b_tile,
    std::uint32_t rows,
    std::uint32_t cols,
    std::uint32_t inner,
    float alpha,
    float beta,
    std::uint32_t launch_flags) {
  namespace vk = metaflux::backend::vulkan;
  const std::uint32_t m_tiles = (rows + 63U) / 64U;
  const std::uint32_t n_tiles = (cols + 127U) / 128U;
  const std::uint32_t elem_count = m_tiles * n_tiles * 128U;
  scalars.set_u32(0U, elem_count);
  scalars.set_u32(1U, 1U);      /* ta = 1: A row-major [M, K], lda = K */
  scalars.set_u32(2U, 0U);      /* tb = 0: B col-major [K, N], ldb = K */
  scalars.set_u32(3U, rows);
  scalars.set_u32(4U, cols);
  scalars.set_u32(5U, inner);
  scalars.set_u32(6U, inner);   /* lda = K */
  scalars.set_u32(7U, inner);   /* ldb = K */
  scalars.set_u32(8U, rows);    /* ldc = M (C col-major [M, N]) */
  scalars.set_f32(9U, alpha);
  scalars.set_f32(10U, beta);

  const std::size_t c_bytes = static_cast<std::size_t>(rows) * cols * sizeof(std::uint16_t);
  const std::size_t a_bytes = static_cast<std::size_t>(rows) * inner * sizeof(std::uint16_t);
  const std::size_t b_bytes = static_cast<std::size_t>(inner) * cols * sizeof(std::uint16_t);

  std::array<vk::VulkanLaunchBuffer, 14U> views{{
      {reinterpret_cast<std::byte*>(c_tile), c_bytes, true},
      {reinterpret_cast<std::byte*>(const_cast<std::uint16_t*>(a_buf)), a_bytes, false},
      {reinterpret_cast<std::byte*>(const_cast<void*>(b_tile)), b_bytes, false},
      {scalars.ptr(0U), sizeof(std::uint32_t), false},
      {scalars.ptr(1U), sizeof(std::uint32_t), false},
      {scalars.ptr(2U), sizeof(std::uint32_t), false},
      {scalars.ptr(3U), sizeof(std::uint32_t), false},
      {scalars.ptr(4U), sizeof(std::uint32_t), false},
      {scalars.ptr(5U), sizeof(std::uint32_t), false},
      {scalars.ptr(6U), sizeof(std::uint32_t), false},
      {scalars.ptr(7U), sizeof(std::uint32_t), false},
      {scalars.ptr(8U), sizeof(std::uint32_t), false},
      {scalars.ptr(9U), sizeof(std::uint32_t), false},
      {scalars.ptr(10U), sizeof(std::uint32_t), false},
  }};

  std::string diag;
  const std::uint64_t direct_before = route.direct_binding_count();
  const std::uint64_t staged_before = route.staged_copy_count();
  vk::VulkanAsyncTicket ticket{};
  const bool ok = route.submit_async(module, views, elem_count, launch_flags, ticket, diag);
  if (!ok) {
    std::cerr << "submit_async failed: " << diag << '\n';
  }
  assert(ok);
  assert(ticket.event_handle != 0U);
  /* 100% zero-copy: all 14 SSBO bindings (C, A, NVMe L1/L2 B tile, and 11 scalars)
   * resolve directly into mapped GPU / VK_EXT_external_memory_host slabs with 0 staged copies! */
  assert(route.direct_binding_count() == direct_before + 14U);
  assert(route.staged_copy_count() == staged_before);
  return ticket;
}

float verify_tile_colmajor(const std::uint16_t* c_tile,
                           std::uint32_t global_tile,
                           float alpha) noexcept {
  const std::uint32_t pat = tile_pat_id(global_tile);
  const std::uint32_t sample_rows[4] = {0U, 137U, kM / 2U, kM - 1U};
  const std::uint32_t sample_cols[2] = {0U, kNTile - 1U};
  float worst_err = 0.0f;
  for (std::uint32_t r : sample_rows) {
    for (std::uint32_t c : sample_cols) {
      double acc = 0.0;
      for (std::uint32_t k = 0U; k < kK; ++k) {
        acc += static_cast<double>(a_elem_f32(r, k)) * static_cast<double>(b_elem_f32(pat, k, c));
      }
      const float ref = static_cast<float>(static_cast<double>(alpha) * acc);
      const float got = f16_to_f32(c_tile[static_cast<std::size_t>(c) * kM + r]);
      const float err = std::fabs(got - ref);
      if (err > worst_err) {
        worst_err = err;
      }
    }
  }
  return worst_err;
}

}  // namespace

int main() {
  namespace compiler = metaflux::compiler;
  namespace vk = metaflux::backend::vulkan;

  auto route = vk::create_vulkan_execution_route();
  assert(route && route->ready());

  /* Lower PTX metaflux_general_gemm_f16 -> SPIR-V 1.6 Wave32 CoopMat module. */
  auto parsed = compiler::ptx::parse(kGemmF16Ptx);
  assert(parsed.ok());
  vk::SpirvLoweredModule lowered;
  const auto lres = vk::lower_kernel(*parsed.kernel, route->profile(), {128U, 1U, 1U}, &lowered);
  assert(lres.status == vk::LoweringStatus::success);
  vk::VulkanProgram program{lowered.entry_point, lowered.requirements,
                            lowered.reflection, lowered.spirv_binary};
  std::string diag;
  auto module = route->prepare(program, diag);
  if (!module || !module->dispatchable()) {
    std::cerr << "VulkanExecutionRoute::prepare failed: " << diag << '\n';
  }
  assert(module && module->dispatchable());

  /* Allocate GPU-native HostCached buffers owned by VulkanExecutionRoute:
   *   - L1 slab: 16.0 MiB (4 x 4 MiB tiles -> 32.0x physical L1 overcommit over 512 MiB NVMe)
   *   - A0, A1:  4.0 MiB each (M=1024 x K=2048 FP16, A1 used for 2D K=4096 split)
   *   - C_ring:  16.0 MiB (4-wave x 2-tile x 2.0 MiB output ring for multi-in-flight async waves)
   *   - scalars: 16 KiB (4 wave scalar pages x 4 KiB at 256-byte stride for 0-copy scalar binding) */
  std::uint64_t l1_handle = 0U, l1_bda = 0U;
  void* l1_mapped = nullptr;
  const std::uint64_t l1_bytes = static_cast<std::uint64_t>(kL1Slots) * kTileBytes;
  assert(route->allocate_device_buffer(l1_bytes, 4096U, l1_handle, l1_mapped, l1_bda));
  assert(l1_mapped != nullptr);

  std::uint64_t a0_handle = 0U, a0_bda = 0U, a1_handle = 0U, a1_bda = 0U;
  void* a0_mapped = nullptr;
  void* a1_mapped = nullptr;
  const std::uint64_t a_bytes = static_cast<std::uint64_t>(kM) * kK * sizeof(std::uint16_t);
  assert(route->allocate_device_buffer(a_bytes, 4096U, a0_handle, a0_mapped, a0_bda));
  assert(route->allocate_device_buffer(a_bytes, 4096U, a1_handle, a1_mapped, a1_bda));

  std::uint64_t c_handle = 0U, c_bda = 0U;
  void* c_mapped = nullptr;
  const std::uint64_t c_tile_elems = static_cast<std::uint64_t>(kM) * kNTile;
  const std::uint64_t c_tile_bytes = c_tile_elems * sizeof(std::uint16_t);
  const std::uint64_t c_ring_bytes =
      static_cast<std::uint64_t>(kGpuWaveRing) * kWaveTiles * c_tile_bytes;
  assert(route->allocate_device_buffer(c_ring_bytes, 4096U, c_handle, c_mapped, c_bda));

  std::uint64_t sc_handle = 0U, sc_bda = 0U;
  void* sc_mapped = nullptr;
  assert(route->allocate_device_buffer(static_cast<std::uint64_t>(kGpuWaveRing) * kScalarPageBytes,
                                       4096U, sc_handle, sc_mapped, sc_bda));
  ScalarSlots wave_scalars[kGpuWaveRing]{};
  for (std::uint32_t s = 0U; s < kGpuWaveRing; ++s) {
    wave_scalars[s] = ScalarSlots{static_cast<std::uint8_t*>(sc_mapped) +
                                  static_cast<std::size_t>(s) * kScalarPageBytes};
  }

  /* Initialize A0 (K=[0..2048)) and A1 (K=[2048..4096)) in exact dyadic FP16. */
  auto* a0_h = static_cast<std::uint16_t*>(a0_mapped);
  auto* a1_h = static_cast<std::uint16_t*>(a1_mapped);
  for (std::uint32_t r = 0U; r < kM; ++r) {
    for (std::uint32_t k = 0U; k < kK; ++k) {
      a0_h[static_cast<std::size_t>(r) * kK + k] = f32_to_f16(a_elem_f32(r, k));
      a1_h[static_cast<std::size_t>(r) * kK + k] = f32_to_f16(a_elem_f32(r, k + kK));
    }
  }

  /* Open mf_moe_tier_t backed by NVMe + 64 MiB Zero-Copy L2 (VK_EXT_external_memory_host)
   * + 16 MiB GPU-native HostCached L1 owned by VulkanExecutionRoute! */
  const std::string tier_dir = make_temp_dir("nvme_ooc");
  const std::string cache_dir = make_temp_dir("nvme_cache");

  mf_nvme_resolve_opts_t nopts{};
  nopts.probe.target_dir = tier_dir.c_str();
  nopts.probe.quick_mode = 1U;
  mf_nvme_policy_bounds_init_default(&nopts.bounds);
  nopts.cache_dir = cache_dir.c_str();
  nopts.allow_auto_calibrate = 1U;
  nopts.save_cache = 0U;
  nopts.apply_env_overrides = 1U;

  mf_nvme_optimal_config_v1 cfg{};
  mf_nvme_selfcheck_report_v1 rep{};
  assert(mf_nvme_resolve_runtime_config(&nopts, &cfg, &rep) == 0);
  char summary[512];
  mf_nvme_format_summary(&rep, summary, sizeof(summary));
  std::printf("VulkanWorker NVMe OOC Self-check: %s\n", summary);

  WorkerHostRegBridge bridge{route.get(), {}};
  mf_moe_tier_opts_t topts{};
  mf_moe_tier_opts_init_default(&topts, tier_dir.c_str(), kGroups, kTilesPerGroup, kTileBytes);
  topts.cache_dir = cache_dir.c_str();
  topts.explicit_config = &cfg;
  topts.hot_expert_slots = kL1Slots;
  topts.l1_external_host_ptr = l1_mapped;
  topts.l1_external_gpu_va = (l1_bda != 0U) ? l1_bda : l1_handle;
  topts.l1_promote_threshold = 2U;
  topts.l2_cache_bytes = static_cast<std::uint64_t>(kL2Slots) * kTileBytes;
  topts.l2_gpu_direct = 1U;
  topts.gpu_register = worker_gpu_register;
  topts.gpu_unregister = worker_gpu_unregister;
  topts.gpu_register_ctx = &bridge;
  topts.verify_crc32_on_load = 0U;

  mf_moe_tier_t* tier = nullptr;
  assert(mf_moe_tier_open(&topts, &tier) == MF_KV_OK && tier != nullptr);

  mf_moe_tier_stats_t init_st{};
  mf_moe_tier_get_stats(tier, &init_st);
  assert(init_st.l1_external_backing == 1U);
  assert(init_st.l2_gpu_va_registered == 1U);
  assert(init_st.l2_expert_slots == kL2Slots);

  /* Build 16 unique deterministic 4 MiB col-major FP16 tile patterns and persist
   * 128 tiles = 512.0 MiB to NVMe via coalesced async io_uring batch writes. */
  std::vector<std::uint16_t> patterns(16U * static_cast<std::size_t>(kTileElems));
  for (std::uint32_t p = 0U; p < 16U; ++p) {
    std::uint16_t* dst = patterns.data() + static_cast<std::size_t>(p) * kTileElems;
    for (std::uint32_t c = 0U; c < kNTile; ++c) {
      for (std::uint32_t k = 0U; k < kK; ++k) {
        dst[static_cast<std::size_t>(c) * kK + k] = f32_to_f16(b_elem_f32(p, k, c));
      }
    }
  }

  constexpr std::uint32_t kStoreBatch = 8U;
  std::vector<std::uint16_t> stage(static_cast<std::size_t>(kStoreBatch) * kTileElems);
  const std::uint64_t t_store0 = now_us();
  for (std::uint32_t g = 0U; g < kGroups; ++g) {
    for (std::uint32_t base = 0U; base < kTilesPerGroup; base += kStoreBatch) {
      for (std::uint32_t b = 0U; b < kStoreBatch; ++b) {
        const std::uint32_t pat = tile_pat_id(g * kTilesPerGroup + base + b);
        std::memcpy(stage.data() + static_cast<std::size_t>(b) * kTileElems,
                    patterns.data() + static_cast<std::size_t>(pat) * kTileElems, kTileBytes);
      }
      assert(mf_moe_tier_store_experts_batch(tier, g, base, kStoreBatch, stage.data(),
                                             kTileBytes, kTileBytes) == MF_KV_OK);
    }
  }
  const double store_s = static_cast<double>(now_us() - t_store0) / 1e6;
  const double total_mb = static_cast<double>(kTotalTiles) * kTileBytes / (1024.0 * 1024.0);
  std::printf("  Persisted %.1f MiB (%u x 4 MiB FP16 tiles, 32.0x L1 overcommit) in %.3f s (%.2f GB/s)\n",
              total_mb, kTotalTiles, store_s,
              (static_cast<double>(kTotalTiles) * kTileBytes / 1e9) / store_s);

  const float alpha = 0.5f;
  auto* c_ring_h = static_cast<std::uint16_t*>(c_mapped);
  auto c_tile_ptr = [&](std::uint32_t wave_slot, std::uint32_t tile_idx) noexcept -> std::uint16_t* {
    return c_ring_h +
           (static_cast<std::size_t>(wave_slot) * kWaveTiles + tile_idx) * c_tile_elems;
  };

  auto run_stream = [&](std::uint32_t start_tile, std::uint32_t num_tiles,
                        bool verify, double& out_ms, std::uint32_t& out_l1_hits,
                        std::uint32_t& out_l2_hits, float& out_worst_err) {
    assert(num_tiles % kWaveTiles == 0U);
    const std::uint32_t num_waves = num_tiles / kWaveTiles;
    struct WaveSlot {
      mf_moe_prefetch_handle_t pref{};
      std::uint32_t group_id = 0U;
      std::uint32_t tile_ids[kWaveTiles]{};
      std::uint32_t global_ids[kWaveTiles]{};
      bool active = false;
    };
    struct GpuWaveSlot {
      vk::VulkanAsyncTicket ticket{};
      std::uint32_t group_id = 0U;
      std::uint32_t tile_ids[kWaveTiles]{};
      std::uint32_t global_ids[kWaveTiles]{};
      std::uint16_t* c_tiles[kWaveTiles]{};
      bool in_flight = false;
    };
    WaveSlot ring[kPrefetchWaves]{};
    GpuWaveSlot gpu_ring[kGpuWaveRing]{};
    std::uint32_t next_pref = 0U;
    out_l1_hits = 0U;
    out_l2_hits = 0U;
    out_worst_err = 0.0f;

    auto issue_wave = [&](std::uint32_t w) {
      WaveSlot& sl = ring[w % kPrefetchWaves];
      assert(!sl.active);
      const std::uint32_t gt0 = start_tile + w * kWaveTiles;
      sl.group_id = gt0 / kTilesPerGroup;
      const std::uint32_t lt0 = gt0 % kTilesPerGroup;
      for (std::uint32_t k = 0U; k < kWaveTiles; ++k) {
        sl.tile_ids[k] = lt0 + k;
        sl.global_ids[k] = gt0 + k;
      }
      assert(mf_moe_tier_begin_prefetch(tier, sl.group_id, sl.tile_ids, kWaveTiles, 0ULL,
                                        &sl.pref) == MF_KV_OK);
      sl.active = true;
    };

    auto retire_gpu_wave = [&](std::uint32_t gw) {
      GpuWaveSlot& gsl = gpu_ring[gw % kGpuWaveRing];
      if (!gsl.in_flight) {
        return;
      }
      assert(route->wait_ticket(gsl.ticket, UINT64_C(10000000000)));
      if (verify) {
        for (std::uint32_t k = 0U; k < kWaveTiles; ++k) {
          const float err = verify_tile_colmajor(gsl.c_tiles[k], gsl.global_ids[k], alpha);
          if (err > out_worst_err) {
            out_worst_err = err;
          }
        }
      }
      assert(mf_moe_tier_unpin_experts(tier, gsl.group_id, gsl.tile_ids, kWaveTiles) == MF_KV_OK);
      gsl.in_flight = false;
    };

    const std::uint64_t t0 = now_us();
    while (next_pref < num_waves && next_pref < kPrefetchWaves) {
      issue_wave(next_pref++);
    }
    for (std::uint32_t w = 0U; w < num_waves; ++w) {
      WaveSlot& cur = ring[w % kPrefetchWaves];
      assert(cur.active);
      mf_moe_expert_view_t views[kWaveTiles]{};
      assert(mf_moe_tier_finish_prefetch(tier, &cur.pref, views) == MF_KV_OK);
      cur.active = false;

      const std::uint32_t gslot_idx = w % kGpuWaveRing;
      GpuWaveSlot& gsl = gpu_ring[gslot_idx];
      assert(!gsl.in_flight);
      gsl.group_id = cur.group_id;
      for (std::uint32_t k = 0U; k < kWaveTiles; ++k) {
        if ((views[k].hot_slot_id & MF_MOE_SLOT_L2_BIT) != 0U) {
          out_l2_hits++;
        } else {
          out_l1_hits++;
        }
        gsl.tile_ids[k] = cur.tile_ids[k];
        gsl.global_ids[k] = cur.global_ids[k];
        gsl.c_tiles[k] = c_tile_ptr(gslot_idx, k);
        gsl.ticket = submit_gemm_tile_async(
            *route, *module, wave_scalars[gslot_idx], gsl.c_tiles[k], a0_h, views[k].host_ptr,
            kM, kNTile, kK, alpha, 0.0f, MF_BACKEND_LAUNCH_NO_BARRIER);
      }
      std::string flush_diag;
      assert(route->flush_async(flush_diag));
      gsl.in_flight = true;

      /* Keep 2-3 GPU waves overlapped with 4 io_uring NVMe prefetch waves:
       * retire wave (w - 2) before issuing the next NVMe prefetch wave so
       * pinned L2 occupancy stays <= (2 + 4) * 2 = 12 <= 16 L2 slots. */
      if (w >= kMaxGpuInFlight) {
        retire_gpu_wave(w - kMaxGpuInFlight);
      }
      if (next_pref < num_waves) {
        issue_wave(next_pref++);
      }
    }
    const std::uint32_t drain_start =
        (num_waves > kMaxGpuInFlight) ? (num_waves - kMaxGpuInFlight) : 0U;
    for (std::uint32_t w = drain_start; w < num_waves; ++w) {
      retire_gpu_wave(w);
    }
    out_ms = static_cast<double>(now_us() - t0) / 1000.0;
  };

  /* Phase 1: 64 MiB Active 3-Tier Slice (16 tiles = M=1024, K=2048, N=16,384 = 68.72 GFLOPs).
   *   Pass 0: cold NVMe -> L2 zero-copy load
   *   Pass 1: 2nd touch promotes 4 hot tiles (16 MiB) into GPU-native HostCached L1
   *   Pass 2: timed 3-tier L1+L2 zero-copy pass (0 B NVMe read, 0 staged copies!) */
  double p1_cold_ms = 0.0, p1_prom_ms = 0.0, p1_hot_ms = 0.0;
  std::uint32_t l1_h = 0U, l2_h = 0U;
  float p1_err = 0.0f;
  run_stream(0U, 16U, false, p1_cold_ms, l1_h, l2_h, p1_err);
  run_stream(0U, 16U, false, p1_prom_ms, l1_h, l2_h, p1_err);

  mf_moe_tier_stats_t s_before_hot{};
  mf_moe_tier_get_stats(tier, &s_before_hot);
  assert(s_before_hot.l1_promotions == kL1Slots);
  run_stream(0U, 16U, true, p1_hot_ms, l1_h, l2_h, p1_err);
  mf_moe_tier_stats_t s_after_hot{};
  mf_moe_tier_get_stats(tier, &s_after_hot);
  assert(s_after_hot.cold_loads == s_before_hot.cold_loads);
  assert(l1_h == kL1Slots && l2_h == 16U - kL1Slots);
  assert(p1_err < 1e-2f);
  const double p1_gflops = 2.0 * kM * (16.0 * kNTile) * kK / 1e9;
  std::printf("  Phase 1 (64 MiB 3-Tier L1+L2 Zero-Copy, M=1024, K=2048, N=16384 = %.2f GFLOPs):\n"
              "    Cold=%.2f ms (%.2f TFLOP/s) | Active 3-Tier=%.2f ms (%.2f TFLOP/s, "
              "L1=%u L2=%u, 0 B DMA, worst_err=%.3e)\n",
              p1_gflops, p1_cold_ms, p1_gflops / p1_cold_ms, p1_hot_ms, p1_gflops / p1_hot_ms,
              l1_h, l2_h, static_cast<double>(p1_err));

  /* Phase 2: 256 MiB 4.0x Bounded-L2 Thrash (64 cold tiles [16..79] = M=1024, K=2048,
   * N=65,536 = 274.88 GFLOPs) streamed through VulkanExecutionRoute with 0 staged copies! */
  mf_moe_tier_stats_t s_p2_0{};
  mf_moe_tier_get_stats(tier, &s_p2_0);
  double p2_ms = 0.0;
  float p2_err = 0.0f;
  run_stream(16U, 64U, true, p2_ms, l1_h, l2_h, p2_err);
  mf_moe_tier_stats_t s_p2_1{};
  mf_moe_tier_get_stats(tier, &s_p2_1);
  const std::uint64_t p2_faults = s_p2_1.cold_loads - s_p2_0.cold_loads;
  const std::uint64_t p2_evicts = s_p2_1.evictions - s_p2_0.evictions;
  assert(p2_faults == 64U);
  assert(p2_evicts >= 60U);
  assert(p2_err < 1e-2f);
  const double p2_gflops = 2.0 * kM * (64.0 * kNTile) * kK / 1e9;
  const double p2_gb = static_cast<double>(p2_faults) * kTileBytes / 1e9;
  std::printf("  Phase 2 (256 MiB 4.0x Bounded-L2 Thrash, M=1024, K=2048, N=65536 = %.2f GFLOPs):\n"
              "    Stream=%.2f ms (%.2f TFLOP/s, faults=%llu, evicts=%llu, eff_NVMe=%.2f GB/s, "
              "worst_err=%.3e)\n",
              p2_gflops, p2_ms, p2_gflops / p2_ms,
              static_cast<unsigned long long>(p2_faults),
              static_cast<unsigned long long>(p2_evicts),
              p2_gb / (p2_ms / 1000.0), static_cast<double>(p2_err));

  /* Phase 3: True 2D K=4096 Out-of-Core Accumulation via hardware beta=1.0f in
   * metaflux_general_gemm_f16 (tiles 80..83 for K=[0..2048), tiles 84..87 for K=[2048..4096)).
   * Batches K0 (beta=0.0f) and K1 (beta=1.0f) onto the same C slice with launch_flags=0U so
   * UniQueue's range-based HazardTracker inserts the exact WAW barrier on each C tile while
   * keeping all 4 output N-tiles disjoint in c_ring! */
  float p3_err = 0.0f;
  for (std::uint32_t nt = 0U; nt < 4U; ++nt) {
    const std::uint32_t gt0 = 80U + nt;
    const std::uint32_t gt1 = 84U + nt;
    std::uint32_t id0 = gt0 % kTilesPerGroup;
    std::uint32_t id1 = gt1 % kTilesPerGroup;
    mf_moe_prefetch_handle_t h0{}, h1{};
    mf_moe_expert_view_t v0{}, v1{};
    assert(mf_moe_tier_begin_prefetch(tier, gt0 / kTilesPerGroup, &id0, 1U, 0ULL, &h0) == MF_KV_OK);
    assert(mf_moe_tier_begin_prefetch(tier, gt1 / kTilesPerGroup, &id1, 1U, 0ULL, &h1) == MF_KV_OK);
    assert(mf_moe_tier_finish_prefetch(tier, &h0, &v0) == MF_KV_OK);
    assert(mf_moe_tier_finish_prefetch(tier, &h1, &v1) == MF_KV_OK);

    std::uint16_t* c_nt = c_tile_ptr(nt, 0U);
    (void)submit_gemm_tile_async(*route, *module, wave_scalars[0], c_nt, a0_h, v0.host_ptr,
                                 kM, kNTile, kK, alpha, 0.0f, 0U);
    const auto t1 = submit_gemm_tile_async(*route, *module, wave_scalars[1], c_nt, a1_h,
                                           v1.host_ptr, kM, kNTile, kK, alpha, 1.0f, 0U);
    std::string p3_diag;
    assert(route->flush_async(p3_diag));
    assert(route->wait_ticket(t1, UINT64_C(10000000000)));
    bool p3_done = false;
    assert(route->poll_ticket(t1, p3_done) && p3_done);
    assert(mf_moe_tier_unpin_experts(tier, gt0 / kTilesPerGroup, &id0, 1U) == MF_KV_OK);
    assert(mf_moe_tier_unpin_experts(tier, gt1 / kTilesPerGroup, &id1, 1U) == MF_KV_OK);

    const std::uint32_t pat0 = tile_pat_id(gt0);
    const std::uint32_t pat1 = tile_pat_id(gt1);
    const std::uint32_t sample_rows[4] = {0U, 137U, kM / 2U, kM - 1U};
    const std::uint32_t sample_cols[2] = {0U, kNTile - 1U};
    for (std::uint32_t r : sample_rows) {
      for (std::uint32_t c : sample_cols) {
        double acc = 0.0;
        for (std::uint32_t k = 0U; k < kK; ++k) {
          acc += static_cast<double>(a_elem_f32(r, k)) * static_cast<double>(b_elem_f32(pat0, k, c));
          acc += static_cast<double>(a_elem_f32(r, k + kK)) *
                 static_cast<double>(b_elem_f32(pat1, k, c));
        }
        const float ref = static_cast<float>(static_cast<double>(alpha) * acc);
        const float got = f16_to_f32(c_nt[static_cast<std::size_t>(c) * kM + r]);
        const float err = std::fabs(got - ref);
        if (err > p3_err) {
          p3_err = err;
        }
      }
    }
  }
  assert(p3_err < 2e-2f);
  assert(route->synchronize());
  assert(route->staged_copy_count() == 0U);
  std::printf("  Phase 3 (2D K=4096 x N=4096 beta=1.0f OOC Accumulation): worst_err=%.3e | "
              "total_direct_bindings=%llu | staged_copies=%llu (100%% zero-copy!)\n",
              static_cast<double>(p3_err),
              static_cast<unsigned long long>(route->direct_binding_count()),
              static_cast<unsigned long long>(route->staged_copy_count()));

  /* Deterministic teardown: close tier (unregisters L2 via bridge), drop module, free device BOs. */
  mf_moe_tier_close(tier);
  assert(bridge.handles.empty());
  module.reset();
  route->free_device_buffer(sc_handle);
  route->free_device_buffer(c_handle);
  route->free_device_buffer(a1_handle);
  route->free_device_buffer(a0_handle);
  route->free_device_buffer(l1_handle);
  route.reset();

  std::error_code ec;
  std::filesystem::remove_all(tier_dir, ec);
  std::filesystem::remove_all(cache_dir, ec);
  std::printf("metaflux.architecture-integration.vulkan-worker-nvme-ooc: ALL PASSED\n");
  return 0;
}
