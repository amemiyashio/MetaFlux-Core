#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/contracts/hal/api.h"
#include "metaflux/contracts/hal/execution.h"
#include "metaflux/compute/kernels/vulkan/spirv_kernels_blob.hpp"
#include "metaflux/hal/gpu/vulkan.h"
#include "uni_hazard.hpp"
#include "uni_push_cache.hpp"
#include "uni_wait_profile.hpp"

#include <unistd.h>

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

void test_log(void*, std::uint32_t, const char*, std::uint64_t) {}

mf_backend_host_api_v1 make_host() {
  mf_backend_host_api_v1 host{};
  host.abi_version = MF_BACKEND_ABI_VERSION_1;
  host.struct_size = sizeof(host);
  host.log = test_log;
  return host;
}

void pack_arg(std::uint8_t* dst, std::uint32_t kind, std::uint32_t subkind,
              std::uint32_t size_bytes, std::uint64_t val) {
  std::memset(dst, 0, 48U);
  std::memcpy(dst, &kind, sizeof(kind));
  std::memcpy(dst + 4U, &subkind, sizeof(subkind));
  std::memcpy(dst + 8U, &size_bytes, sizeof(size_bytes));
  std::memcpy(dst + 24U, &val, sizeof(val));
}

void pack_add_args(std::array<std::uint8_t, 4U * 48U>& args, mf_backend_memory_v1 dst,
                   mf_backend_memory_v1 lhs, mf_backend_memory_v1 rhs, std::uint32_t n) {
  pack_arg(args.data() + 0U * 48U, 1U, MF_BACKEND_ARG_BUFFER_ACCESS_WO, 8U, dst);
  pack_arg(args.data() + 1U * 48U, 1U, MF_BACKEND_ARG_BUFFER_ACCESS_RO, 8U, lhs);
  pack_arg(args.data() + 2U * 48U, 1U, MF_BACKEND_ARG_BUFFER_ACCESS_RO, 8U, rhs);
  pack_arg(args.data() + 3U * 48U, 0U, 0U, 4U, n);
}

void run_tier_roundtrip(const mf_backend_api_v1* api, const mf_backend_vulkan_uni_ext_v1* ext,
                        const char* tier_name) {
  assert(setenv("METAFLUX_VULKAN_UNI_MEMORY_TIER", tier_name, 1) == 0);

  const auto host = make_host();
  mf_backend_instance_v1 inst = 0U;
  assert(api->create_instance(&host, &inst) == MF_BACKEND_SUCCESS && inst != 0U);

  std::uint32_t count = 0U;
  assert(api->enumerate_devices(inst, &count, nullptr) == MF_BACKEND_SUCCESS);
  if (count == 0U) {
    std::printf("platform/vulkan-uni unit (%s): no Vulkan 1.3 hardware GPU on host\n", tier_name);
    api->destroy_instance(inst);
    return;
  }

  std::vector<mf_backend_device_info_v1> devs(count);
  for (auto& d : devs) {
    d.struct_size = sizeof(d);
  }
  assert(api->enumerate_devices(inst, &count, devs.data()) == MF_BACKEND_SUCCESS);
  assert(count >= 1U);

  mf_backend_vulkan_uni_device_caps_v1 caps{};
  caps.struct_size = sizeof(caps);
  assert(ext->query_device_caps(inst, 0U, &caps) == MF_BACKEND_SUCCESS);
  assert((caps.capability_flags & MF_VULKAN_UNI_CAP_SHADER_BDA) != 0U);
  assert(caps.compute_queue_count >= 1U);
  assert(caps.max_push_constants_bytes >= 128U);
  std::array<std::uint32_t, 3> max_wg{0U, 0U, 0U};
  assert(mf_platform_vulkan_uni_max_workgroup_count_v1(inst, 0U, max_wg.data()) ==
         MF_BACKEND_SUCCESS);
  assert(max_wg[0] >= 65535U && max_wg[1] >= 65535U && max_wg[2] >= 65535U);
  assert(mf_platform_vulkan_uni_max_workgroup_count_v1(inst, 0U, nullptr) ==
         MF_BACKEND_INVALID_ARGUMENT);
  assert(mf_platform_vulkan_uni_max_workgroup_count_v1(inst, count + 1U, max_wg.data()) ==
         MF_BACKEND_INVALID_ARGUMENT);
  std::printf(
      "vulkan-uni (%s): dev0=%s api=%u.%u queues=%u sg=[%u..%u pref=%u] vram=%lluMiB rebar=%lluMiB "
      "coopmat=%ux%ux%u flags=0x%llx\n",
      tier_name, reinterpret_cast<const char*>(devs[0].display_name),
      (caps.api_version >> 22U) & 0x7FU, (caps.api_version >> 12U) & 0x3FFU,
      caps.compute_queue_count, caps.subgroup_size_min, caps.subgroup_size_max,
      caps.preferred_subgroup_size,
      static_cast<unsigned long long>(caps.device_local_bytes >> 20U),
      static_cast<unsigned long long>(caps.rebar_direct_bytes >> 20U), caps.coopmat_m,
      caps.coopmat_n, caps.coopmat_k, static_cast<unsigned long long>(caps.capability_flags));

  mf_backend_context_v1 ctx = 0U;
  assert(api->create_context(inst, 0U, &ctx) == MF_BACKEND_SUCCESS && ctx != 0U);
  mf_backend_queue_v1 q = 0U;
  assert(api->create_queue(inst, ctx, &q) == MF_BACKEND_SUCCESS && q != 0U);

  // Validation guards
  mf_backend_memory_v1 bad_mem = 0U;
  assert(api->allocate_memory(inst, ctx, 0U, 64U, &bad_mem) == MF_BACKEND_INVALID_ARGUMENT);
  assert(api->allocate_memory(inst, ctx, 1024U, 3U, &bad_mem) == MF_BACKEND_INVALID_ARGUMENT);

  // Slab allocator stress + segregated size-class O(1) coalescing test
  std::vector<mf_backend_memory_v1> slab_mems(128U, 0U);
  for (std::size_t i = 0U; i < slab_mems.size(); ++i) {
    const std::uint64_t sz = 256ULL + (i % 16U) * 4096ULL;
    assert(api->allocate_memory(inst, ctx, sz, 256U, &slab_mems[i]) == MF_BACKEND_SUCCESS);
    assert(slab_mems[i] != 0U);
  }
  for (std::size_t i = 1U; i < slab_mems.size(); i += 2U) {
    api->free_memory(inst, slab_mems[i]);
    slab_mems[i] = 0U;
  }
  for (std::size_t i = 1U; i < slab_mems.size(); i += 2U) {
    assert(api->allocate_memory(inst, ctx, 8192ULL, 256U, &slab_mems[i]) == MF_BACKEND_SUCCESS);
  }
  for (auto m : slab_mems) {
    api->free_memory(inst, m);
  }

  // Dedicated oversized slab (> 32 MiB) alloc + free
  mf_backend_memory_v1 big_mem = 0U;
  assert(api->allocate_memory(inst, ctx, 36ULL * 1024ULL * 1024ULL, 256U, &big_mem) ==
         MF_BACKEND_SUCCESS);
  api->free_memory(inst, big_mem);

  // Multi-chunk 20 MiB copy round-trip exercising 4-slot pipelined StagingRing wrap-around!
  constexpr std::size_t kCopyWords = 5U * 1024U * 1024U; // 20 MiB (5 x 4 MiB chunks)
  constexpr std::uint64_t kCopyBytes = kCopyWords * sizeof(std::uint32_t);
  std::vector<std::uint32_t> h_src(kCopyWords), h_dst(kCopyWords, 0U);
  for (std::size_t i = 0U; i < kCopyWords; ++i) {
    h_src[i] = static_cast<std::uint32_t>(0xA5000000U ^ (i * 2654435761U));
  }
  mf_backend_memory_v1 d_a = 0U, d_b = 0U;
  assert(api->allocate_memory(inst, ctx, kCopyBytes, 256U, &d_a) == MF_BACKEND_SUCCESS);
  assert(api->allocate_memory(inst, ctx, kCopyBytes, 256U, &d_b) == MF_BACKEND_SUCCESS);

  mf_backend_copy_v1 cpy{};
  cpy.struct_size = sizeof(cpy);
  cpy.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
  cpy.destination = d_a;
  cpy.source = reinterpret_cast<std::uintptr_t>(h_src.data());
  cpy.byte_count = kCopyBytes;
  assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);

  // Async D2D copy
  cpy.flags = 0U;
  cpy.destination = d_b;
  cpy.source = d_a;
  assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);

  // D2H copy (4-slot pipelined ring on device_local & large ReBAR readback)
  cpy.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  cpy.destination = reinterpret_cast<std::uintptr_t>(h_dst.data());
  cpy.source = d_b;
  assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
  for (std::size_t i = 0U; i < kCopyWords; ++i) {
    assert(h_dst[i] == h_src[i]);
  }
  api->free_memory(inst, d_b);
  api->free_memory(inst, d_a);

  // Load embedded MFSPV2 BDA kernel
  const auto spv_add = metaflux::compute::vulkan_uni::find_embedded_kernel("elementwise_add_i32");
  assert(!spv_add.empty());
  mf_backend_module_v1 mod = 0U;
  assert(api->load_module(inst, 0U, spv_add.data(), spv_add.size(), &mod) == MF_BACKEND_SUCCESS);
  assert(mod != 0U);

  // 1. Batched MFSPV2 BDA kernel execution (32 consecutive dependent dispatches)
  constexpr std::uint32_t kN = 1024U;
  constexpr std::uint64_t kBytes = kN * sizeof(std::uint32_t);
  std::vector<std::uint32_t> acc(kN, 0U), inc(kN, 0U);
  for (std::uint32_t i = 0U; i < kN; ++i) {
    acc[i] = 100U + i;
    inc[i] = 7U;
  }
  mf_backend_memory_v1 d_acc = 0U, d_inc = 0U;
  assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_acc) == MF_BACKEND_SUCCESS);
  assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_inc) == MF_BACKEND_SUCCESS);

  cpy.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
  cpy.destination = d_acc;
  cpy.source = reinterpret_cast<std::uintptr_t>(acc.data());
  cpy.byte_count = kBytes;
  assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
  cpy.destination = d_inc;
  cpy.source = reinterpret_cast<std::uintptr_t>(inc.data());
  assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);

  mf_backend_event_v1 ev = 0U;
  assert(api->create_event(inst, ctx, &ev) == MF_BACKEND_SUCCESS && ev != 0U);

  std::array<std::uint8_t, 4U * 48U> args{};
  pack_add_args(args, d_acc, d_acc, d_inc, kN);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.argument_bytes = args.data();
  launch.argument_size = args.size();
  launch.grid[0] = (kN + 255U) / 256U;
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = 256U;
  launch.block[1] = 1U;
  launch.block[2] = 1U;

  // Verify 3D grid bounds guards reject zero or oversized Y/Z cleanly.
  {
    mf_backend_launch_v1 bad = launch;
    bad.grid[1] = 0U;
    assert(api->submit(inst, q, &bad, 0U) == MF_BACKEND_INVALID_ARGUMENT);
    bad = launch;
    bad.grid[2] = 0U;
    assert(api->submit(inst, q, &bad, 0U) == MF_BACKEND_INVALID_ARGUMENT);
    if (max_wg[1] < UINT32_MAX) {
      bad = launch;
      bad.grid[1] = max_wg[1] + 1U;
      assert(api->submit(inst, q, &bad, 0U) == MF_BACKEND_INVALID_ARGUMENT);
    }
    if (max_wg[2] < UINT32_MAX) {
      bad = launch;
      bad.grid[2] = max_wg[2] + 1U;
      assert(api->submit(inst, q, &bad, 0U) == MF_BACKEND_INVALID_ARGUMENT);
    }
  }

  constexpr std::uint32_t kBatchIters = 32U;
  for (std::uint32_t step = 0U; step < kBatchIters; ++step) {
    const mf_backend_event_v1 step_ev = (step + 1U == kBatchIters) ? ev : 0U;
    assert(api->submit(inst, q, &launch, step_ev) == MF_BACKEND_SUCCESS);
  }
  assert(ext->flush_queue(inst, q) == MF_BACKEND_SUCCESS);
  assert(api->wait_event(inst, ev, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
  std::uint32_t complete = 0U;
  assert(api->query_event(inst, ev, &complete) == MF_BACKEND_SUCCESS && complete == 1U);
  assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);

  std::vector<std::uint32_t> out(kN, 0U);
  cpy.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  cpy.destination = reinterpret_cast<std::uintptr_t>(out.data());
  cpy.source = d_acc;
  cpy.byte_count = kBytes;
  assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
  for (std::uint32_t i = 0U; i < kN; ++i) {
    assert(out[i] == 100U + i + kBatchIters * 7U);
  }

  // 2. Command-Graph Capture & Replay (16 dispatches + D2D copy, replayed 4x back-to-back!)
  mf_backend_memory_v1 d_snap = 0U;
  assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_snap) == MF_BACKEND_SUCCESS);
  assert(ext->begin_capture(inst, q) == MF_BACKEND_SUCCESS);
  // Double begin_capture must be rejected.
  assert(ext->begin_capture(inst, q) == MF_BACKEND_INVALID_ARGUMENT);
  constexpr std::uint32_t kGraphSteps = 16U;
  for (std::uint32_t step = 0U; step < kGraphSteps; ++step) {
    assert(api->submit(inst, q, &launch, 0U) == MF_BACKEND_SUCCESS);
  }
  cpy.flags = 0U;
  cpy.destination = d_snap;
  cpy.source = d_acc;
  cpy.byte_count = kBytes;
  assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
  mf_backend_graph_v1 graph = 0U;
  assert(ext->end_capture(inst, q, &graph) == MF_BACKEND_SUCCESS && graph != 0U);

  // Back-to-back coalesced graph replays (16 replays submitted in ONE vkQueueSubmit2!)
  constexpr std::uint32_t kReplays = 16U;
  for (std::uint32_t r = 0U; r < kReplays; ++r) {
    const mf_backend_event_v1 rev = (r + 1U == kReplays) ? ev : 0U;
    assert(ext->replay_graph(inst, q, graph, rev) == MF_BACKEND_SUCCESS);
  }
  assert(api->wait_event(inst, ev, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
  std::vector<std::uint32_t> snap(kN, 0U);
  cpy.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  cpy.destination = reinterpret_cast<std::uintptr_t>(snap.data());
  cpy.source = d_snap;
  cpy.byte_count = kBytes;
  assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
  std::uint32_t expected_after_graph = (kBatchIters + kReplays * kGraphSteps) * 7U;
  for (std::uint32_t i = 0U; i < kN; ++i) {
    assert(snap[i] == 100U + i + expected_after_graph);
  }
  ext->destroy_graph(inst, graph);

  // 2a. Pure-Compute UniGraph Coalesced Replay + Pure-Compute-to-Transfer Coalesced Replay
  // (verifies compute-only graph trailing barrier + epilogue and mixed transfer safety under SyncVal!)
  {
    assert(ext->begin_capture(inst, q) == MF_BACKEND_SUCCESS);
    constexpr std::uint32_t kPureSteps = 8U;
    for (std::uint32_t step = 0U; step < kPureSteps; ++step) {
      assert(api->submit(inst, q, &launch, 0U) == MF_BACKEND_SUCCESS);
    }
    mf_backend_graph_v1 pure_graph = 0U;
    assert(ext->end_capture(inst, q, &pure_graph) == MF_BACKEND_SUCCESS && pure_graph != 0U);

    assert(ext->begin_capture(inst, q) == MF_BACKEND_SUCCESS);
    cpy.flags = 0U;
    cpy.destination = d_snap;
    cpy.source = d_acc;
    cpy.byte_count = kBytes;
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
    mf_backend_graph_v1 copy_graph = 0U;
    assert(ext->end_capture(inst, q, &copy_graph) == MF_BACKEND_SUCCESS && copy_graph != 0U);

    // 4x back-to-back pure-compute coalesced replays (no COPY_BIT source stage!).
    for (std::uint32_t r = 0U; r < 4U; ++r) {
      assert(ext->replay_graph(inst, q, pure_graph, (r == 3U) ? ev : 0U) == MF_BACKEND_SUCCESS);
    }
    assert(api->wait_event(inst, ev, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);

    // Mixed coalesced replay: pure-compute graph immediately followed by transfer graph in ONE submit!
    assert(ext->replay_graph(inst, q, pure_graph, 0U) == MF_BACKEND_SUCCESS);
    assert(ext->replay_graph(inst, q, copy_graph, ev) == MF_BACKEND_SUCCESS);
    assert(api->wait_event(inst, ev, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);

    std::fill(snap.begin(), snap.end(), 0U);
    cpy.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
    cpy.destination = reinterpret_cast<std::uintptr_t>(snap.data());
    cpy.source = d_snap;
    cpy.byte_count = kBytes;
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
    expected_after_graph += (5U * kPureSteps) * 7U;
    for (std::uint32_t i = 0U; i < kN; ++i) {
      assert(snap[i] == 100U + i + expected_after_graph);
    }
    ext->destroy_graph(inst, copy_graph);
    ext->destroy_graph(inst, pure_graph);
  }
  api->free_memory(inst, d_snap);

  // 2b. GPU-Side Cross-Queue Timeline Event Wait (queue_wait_event, ZERO CPU stall!)
  if (ext->queue_wait_event != nullptr) {
    mf_backend_queue_v1 q_prod = 0U, q_cons = 0U;
    mf_backend_event_v1 xq_ev = 0U;
    mf_backend_memory_v1 d_mid = 0U, d_fin = 0U;
    assert(api->create_queue(inst, ctx, &q_prod) == MF_BACKEND_SUCCESS);
    assert(api->create_queue(inst, ctx, &q_cons) == MF_BACKEND_SUCCESS);
    assert(api->create_event(inst, ctx, &xq_ev) == MF_BACKEND_SUCCESS);
    assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_mid) == MF_BACKEND_SUCCESS);
    assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_fin) == MF_BACKEND_SUCCESS);

    // Queue prod computes d_mid = d_acc + d_inc and signals xq_ev (without CPU sync!).
    std::array<std::uint8_t, 4U * 48U> prod_args{}, cons_args{};
    pack_add_args(prod_args, d_mid, d_acc, d_inc, kN);
    pack_add_args(cons_args, d_fin, d_mid, d_inc, kN);
    mf_backend_launch_v1 l_prod = launch;
    l_prod.argument_bytes = prod_args.data();
    assert(api->submit(inst, q_prod, &l_prod, xq_ev) == MF_BACKEND_SUCCESS);

    // Queue cons waits on xq_ev purely on the GPU, then computes d_fin = d_mid + d_inc!
    assert(ext->queue_wait_event(inst, q_cons, xq_ev) == MF_BACKEND_SUCCESS);
    mf_backend_launch_v1 l_cons = launch;
    l_cons.argument_bytes = cons_args.data();
    assert(api->submit(inst, q_cons, &l_cons, 0U) == MF_BACKEND_SUCCESS);
    assert(api->synchronize_queue(inst, q_cons, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);

    std::vector<std::uint32_t> h_fin(kN, 0U);
    cpy.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
    cpy.destination = reinterpret_cast<std::uintptr_t>(h_fin.data());
    cpy.source = d_fin;
    cpy.byte_count = kBytes;
    assert(api->copy(inst, q_cons, &cpy, 0U) == MF_BACKEND_SUCCESS);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      assert(h_fin[i] == 100U + i + expected_after_graph + 14U);
    }

    api->free_memory(inst, d_fin);
    api->free_memory(inst, d_mid);
    api->destroy_event(inst, xq_ev);
    api->destroy_queue(inst, q_cons);
    api->destroy_queue(inst, q_prod);
  }

  // 3. Hazard-Tracking Barrier Elision (3 independent writes from shared RO input + RAW consumer)
  mf_backend_memory_v1 d_y0 = 0U, d_y1 = 0U, d_y2 = 0U, d_sum = 0U;
  assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_y0) == MF_BACKEND_SUCCESS);
  assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_y1) == MF_BACKEND_SUCCESS);
  assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_y2) == MF_BACKEND_SUCCESS);
  assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_sum) == MF_BACKEND_SUCCESS);

  // Three completely independent writes reading shared RO (d_acc, d_inc): barriers elided!
  std::array<std::uint8_t, 4U * 48U> a0{}, a1{}, a2{}, a3{}, a4{};
  pack_add_args(a0, d_y0, d_acc, d_inc, kN);
  pack_add_args(a1, d_y1, d_acc, d_inc, kN);
  pack_add_args(a2, d_y2, d_acc, d_inc, kN);
  // Dependent consumers: RAW barriers must be inserted automatically!
  pack_add_args(a3, d_sum, d_y0, d_y1, kN);
  pack_add_args(a4, d_sum, d_sum, d_y2, kN);

  launch.argument_bytes = a0.data();
  assert(api->submit(inst, q, &launch, 0U) == MF_BACKEND_SUCCESS);
  launch.argument_bytes = a1.data();
  assert(api->submit(inst, q, &launch, 0U) == MF_BACKEND_SUCCESS);
  launch.argument_bytes = a2.data();
  assert(api->submit(inst, q, &launch, 0U) == MF_BACKEND_SUCCESS);
  launch.argument_bytes = a3.data();
  assert(api->submit(inst, q, &launch, 0U) == MF_BACKEND_SUCCESS);
  launch.argument_bytes = a4.data();
  assert(api->submit(inst, q, &launch, 0U) == MF_BACKEND_SUCCESS);
  assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);

  std::vector<std::uint32_t> h_sum(kN, 0U);
  cpy.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  cpy.destination = reinterpret_cast<std::uintptr_t>(h_sum.data());
  cpy.source = d_sum;
  cpy.byte_count = kBytes;
  assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
  for (std::uint32_t i = 0U; i < kN; ++i) {
    const std::uint32_t y_val = 100U + i + expected_after_graph + 7U;
    assert(h_sum[i] == 3U * y_val);
  }
  api->free_memory(inst, d_sum);
  api->free_memory(inst, d_y2);
  api->free_memory(inst, d_y1);
  api->free_memory(inst, d_y0);

  // 4. Zero-Copy External Host Memory Import (VK_EXT_external_memory_host)
  if (ext->import_host_memory != nullptr) {
    constexpr std::size_t kHostBytes = 65536U;
    constexpr std::uint32_t kHostWords = static_cast<std::uint32_t>(kHostBytes / sizeof(std::uint32_t));
    void* raw_a = nullptr;
    void* raw_b = nullptr;
    void* raw_c = nullptr;
    assert(posix_memalign(&raw_a, 4096U, kHostBytes) == 0);
    assert(posix_memalign(&raw_b, 4096U, kHostBytes) == 0);
    assert(posix_memalign(&raw_c, 4096U, kHostBytes) == 0);
    auto* pa = static_cast<std::uint32_t*>(raw_a);
    auto* pb = static_cast<std::uint32_t*>(raw_b);
    auto* pc = static_cast<std::uint32_t*>(raw_c);
    for (std::uint32_t i = 0U; i < kHostWords; ++i) {
      pa[i] = 1000U + i;
      pb[i] = 2000U + 3U * i;
      pc[i] = 0U;
    }

    mf_backend_memory_v1 m_a = 0U, m_b = 0U, m_c = 0U;
    const auto imp_st = ext->import_host_memory(inst, ctx, raw_a, kHostBytes, &m_a);
    if (imp_st == MF_BACKEND_SUCCESS) {
      // Misaligned pointer must be rejected cleanly.
      mf_backend_memory_v1 bad_imp = 0U;
      assert(ext->import_host_memory(inst, ctx, static_cast<std::uint8_t*>(raw_a) + 4U,
                                     kHostBytes - 4U, &bad_imp) == MF_BACKEND_INVALID_ARGUMENT);
      assert(ext->import_host_memory(inst, ctx, raw_b, kHostBytes, &m_b) == MF_BACKEND_SUCCESS);
      assert(ext->import_host_memory(inst, ctx, raw_c, kHostBytes, &m_c) == MF_BACKEND_SUCCESS);

      std::array<std::uint8_t, 4U * 48U> zc_args{};
      pack_add_args(zc_args, m_c, m_a, m_b, kHostWords);
      mf_backend_launch_v1 zc_launch = launch;
      zc_launch.argument_bytes = zc_args.data();
      zc_launch.grid[0] = (kHostWords + 255U) / 256U;
      assert(api->submit(inst, q, &zc_launch, 0U) == MF_BACKEND_SUCCESS);
      assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);

      // Zero copy() calls! Read GPU output straight from host RAM!
      for (std::uint32_t i = 0U; i < kHostWords; ++i) {
        assert(pc[i] == pa[i] + pb[i]);
      }

      // 4b. Fast-submit with explicit indirect BDA extra_vk_buffers bloom tracking:
      // verify exact dispatch result, free of unrelated buffer without GPU drain,
      // and conservative UINT32_MAX fallback.
      {
        void* fq = mf_platform_vulkan_uni_resolve_queue_v1(inst, q);
        const void* fp_pipe = mf_platform_vulkan_uni_resolve_pipeline_v1(inst, mod);
        mf_vulkan_uni_mem_desc_v1 md_a{}, md_b{}, md_c{}, md_unrel{};
        mf_backend_memory_v1 m_unrel = 0U;
        assert(api->allocate_memory(inst, ctx, 4096U, 256U, &m_unrel) == MF_BACKEND_SUCCESS);
        assert(fq != nullptr && fp_pipe != nullptr);
        assert(mf_platform_vulkan_uni_query_mem_desc_v1(inst, m_a, &md_a) == MF_BACKEND_SUCCESS);
        assert(mf_platform_vulkan_uni_query_mem_desc_v1(inst, m_b, &md_b) == MF_BACKEND_SUCCESS);
        assert(mf_platform_vulkan_uni_query_mem_desc_v1(inst, m_c, &md_c) == MF_BACKEND_SUCCESS);
        assert(mf_platform_vulkan_uni_query_mem_desc_v1(inst, m_unrel, &md_unrel) ==
               MF_BACKEND_SUCCESS);
        for (std::uint32_t i = 0U; i < kHostWords; ++i) {
          pc[i] = 0U;
        }
        struct AddPush {
          std::uint64_t dst_bda;
          std::uint64_t lhs_bda;
          std::uint64_t rhs_bda;
          std::uint32_t n;
          std::uint32_t pad;
        };
        const AddPush add_pc{md_c.bda, md_a.bda, md_b.bda, kHostWords, 0U};
        mf_vulkan_uni_fast_dispatch_v1 disp{};
        disp.push_bytes = &add_pc;
        disp.push_size = 28U;
        disp.grid[0] = (kHostWords + 255U) / 256U;
        disp.grid[1] = 1U;
        disp.grid[2] = 1U;
        disp.flags = MF_BACKEND_LAUNCH_BARRIER_ALL;
        const std::uint64_t extra_bufs[3] = {md_c.vk_buffer, md_a.vk_buffer, md_b.vk_buffer};
        std::uint64_t tl = 0U;
        assert(mf_platform_vulkan_uni_submit_fast_extra_buffers_v1(
                   fq, fp_pipe, &disp, extra_bufs, 3U, &tl) == MF_BACKEND_SUCCESS);
        assert(tl != 0U);
        // Free unrelated buffer while fast-submit is still recording/in-flight (must succeed cleanly).
        api->free_memory(inst, m_unrel);
        assert(mf_platform_vulkan_uni_wait_timeline_v1(fq, tl, UINT64_C(5000000000)) ==
               MF_BACKEND_SUCCESS);
        for (std::uint32_t i = 0U; i < kHostWords; ++i) {
          assert(pc[i] == pa[i] + pb[i]);
        }
        // Conservative UINT32_MAX extra_vk_buffer_count fallback must also work cleanly.
        for (std::uint32_t i = 0U; i < kHostWords; ++i) {
          pc[i] = 0U;
        }
        std::uint64_t tl2 = 0U;
        assert(mf_platform_vulkan_uni_submit_fast_extra_buffers_v1(
                   fq, fp_pipe, &disp, nullptr, UINT32_MAX, &tl2) == MF_BACKEND_SUCCESS);
        assert(tl2 > tl);
        assert(mf_platform_vulkan_uni_wait_timeline_v1(fq, tl2, UINT64_C(5000000000)) ==
               MF_BACKEND_SUCCESS);
        for (std::uint32_t i = 0U; i < kHostWords; ++i) {
          assert(pc[i] == pa[i] + pb[i]);
        }
      }

      api->free_memory(inst, m_c);
      api->free_memory(inst, m_b);
      api->free_memory(inst, m_a);
    } else {
      assert(imp_st == MF_BACKEND_UNSUPPORTED);
    }
    std::free(raw_c);
    std::free(raw_b);
    std::free(raw_a);
  }

  // 5. 4-Thread Concurrent Multi-Queue Submission across all Async Compute queues
  {
    constexpr std::uint32_t kThreads = 4U;
    std::array<mf_backend_queue_v1, kThreads> qs{};
    std::array<mf_backend_memory_v1, kThreads> bufs{};
    for (std::uint32_t t = 0U; t < kThreads; ++t) {
      assert(api->create_queue(inst, ctx, &qs[t]) == MF_BACKEND_SUCCESS);
      assert(api->allocate_memory(inst, ctx, kBytes, 256U, &bufs[t]) == MF_BACKEND_SUCCESS);
      std::vector<std::uint32_t> init_v(kN, 50U + t);
      mf_backend_copy_v1 c{};
      c.struct_size = sizeof(c);
      c.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
      c.destination = bufs[t];
      c.source = reinterpret_cast<std::uintptr_t>(init_v.data());
      c.byte_count = kBytes;
      assert(api->copy(inst, qs[t], &c, 0U) == MF_BACKEND_SUCCESS);
    }

    std::atomic<bool> ok{true};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (std::uint32_t t = 0U; t < kThreads; ++t) {
      workers.emplace_back([&, t]() {
        std::array<std::uint8_t, 4U * 48U> t_args{};
        pack_add_args(t_args, bufs[t], bufs[t], d_inc, kN);
        mf_backend_launch_v1 t_launch = launch;
        t_launch.argument_bytes = t_args.data();
        for (std::uint32_t step = 0U; step < 64U; ++step) {
          if (api->submit(inst, qs[t], &t_launch, 0U) != MF_BACKEND_SUCCESS) {
            ok.store(false);
            return;
          }
        }
        if (api->synchronize_queue(inst, qs[t], UINT64_C(5000000000)) != MF_BACKEND_SUCCESS) {
          ok.store(false);
          return;
        }
        std::vector<std::uint32_t> res(kN, 0U);
        mf_backend_copy_v1 c{};
        c.struct_size = sizeof(c);
        c.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
        c.destination = reinterpret_cast<std::uintptr_t>(res.data());
        c.source = bufs[t];
        c.byte_count = kBytes;
        if (api->copy(inst, qs[t], &c, 0U) != MF_BACKEND_SUCCESS) {
          ok.store(false);
          return;
        }
        for (std::uint32_t i = 0U; i < kN; ++i) {
          if (res[i] != (50U + t) + 64U * 7U) {
            ok.store(false);
            return;
          }
        }
      });
    }
    for (auto& w : workers) {
      w.join();
    }
    assert(ok.load());

    for (std::uint32_t t = 0U; t < kThreads; ++t) {
      api->free_memory(inst, bufs[t]);
      api->destroy_queue(inst, qs[t]);
    }
  }

  // 6. P0.3a: Dedicated Transfer Queue + Compute/Transfer GPU-Side Overlap + Small H2D Coalescing
  {
    const auto* fp = mf_backend_find_fastpath_ext_v1(api);
    assert(fp != nullptr && fp->query_fastpath_caps != nullptr &&
           fp->allocate_memory_ex != nullptr && fp->create_queue_ex != nullptr &&
           fp->copy_batch != nullptr && fp->queue_wait_event != nullptr);

    mf_backend_fastpath_caps_v1 fp_caps{};
    fp_caps.struct_size = sizeof(fp_caps);
    assert(fp->query_fastpath_caps(inst, 0U, &fp_caps) == MF_BACKEND_SUCCESS);

    mf_backend_queue_v1 q_xfer = 0U;
    assert(fp->create_queue_ex(inst, ctx, MF_BACKEND_QUEUE_TRANSFER, 0U, &q_xfer) ==
               MF_BACKEND_SUCCESS &&
           q_xfer != 0U);
    assert(fp->create_queue_ex(inst, ctx, 99U, 0U, &q_xfer) == MF_BACKEND_INVALID_ARGUMENT);
    assert(fp->create_queue_ex(inst, ctx, MF_BACKEND_QUEUE_TRANSFER, 1U, &q_xfer) ==
           MF_BACKEND_INVALID_ARGUMENT);

    // If hardware exposes a dedicated transfer-only queue family, compute submit must be rejected.
    if ((fp_caps.capability_flags & MF_FASTPATH_CAP_TRANSFER_QUEUE) != 0U) {
      assert(api->submit(inst, q_xfer, &launch, 0U) == MF_BACKEND_UNSUPPORTED);
    }

    // 6a. Transfer queue async H2D -> Compute queue wait + kernel -> Transfer queue wait + D2D + D2H
    mf_backend_memory_v1 d_lhs = 0U, d_rhs = 0U, d_res = 0U, d_res2 = 0U;
    assert(fp->allocate_memory_ex(inst, ctx, kBytes, 256U, MF_BACKEND_MEM_DEVICE_LOCAL, &d_lhs) ==
           MF_BACKEND_SUCCESS);
    assert(fp->allocate_memory_ex(inst, ctx, kBytes, 256U, MF_BACKEND_MEM_DEVICE_LOCAL, &d_rhs) ==
           MF_BACKEND_SUCCESS);
    assert(fp->allocate_memory_ex(inst, ctx, kBytes, 256U, MF_BACKEND_MEM_DEVICE_LOCAL, &d_res) ==
           MF_BACKEND_SUCCESS);
    assert(fp->allocate_memory_ex(inst, ctx, kBytes, 256U, MF_BACKEND_MEM_DEVICE_LOCAL, &d_res2) ==
           MF_BACKEND_SUCCESS);

    std::vector<std::uint32_t> h_lhs(kN), h_rhs(kN), h_res(kN, 0U);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      h_lhs[i] = 700U + i * 3U;
      h_rhs[i] = 13U + i;
    }

    mf_backend_event_v1 ev_h2d = 0U, ev_comp = 0U;
    assert(api->create_event(inst, ctx, &ev_h2d) == MF_BACKEND_SUCCESS);
    assert(api->create_event(inst, ctx, &ev_comp) == MF_BACKEND_SUCCESS);

    std::array<mf_backend_copy_v1, 2> up_batch{};
    for (auto& c : up_batch) {
      c.struct_size = sizeof(c);
      c.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
      c.byte_count = kBytes;
    }
    up_batch[0].source = reinterpret_cast<std::uintptr_t>(h_lhs.data());
    up_batch[0].destination = d_lhs;
    up_batch[1].source = reinterpret_cast<std::uintptr_t>(h_rhs.data());
    up_batch[1].destination = d_rhs;
    assert(fp->copy_batch(inst, q_xfer, up_batch.data(), 2U, ev_h2d) == MF_BACKEND_SUCCESS);

    // Compute queue waits on Transfer queue on GPU side (zero CPU sync), executes kernel, signals ev_comp.
    assert(fp->queue_wait_event(inst, q, ev_h2d) == MF_BACKEND_SUCCESS);
    std::array<std::uint8_t, 4U * 48U> xfer_args{};
    pack_add_args(xfer_args, d_res, d_lhs, d_rhs, kN);
    mf_backend_launch_v1 xfer_launch = launch;
    xfer_launch.argument_bytes = xfer_args.data();
    assert(api->submit(inst, q, &xfer_launch, ev_comp) == MF_BACKEND_SUCCESS);

    // Transfer queue waits on Compute queue on GPU side, copies d_res -> d_res2, reads back D2H.
    assert(fp->queue_wait_event(inst, q_xfer, ev_comp) == MF_BACKEND_SUCCESS);
    std::array<mf_backend_copy_v1, 2> dn_batch{};
    dn_batch[0].struct_size = sizeof(dn_batch[0]);
    dn_batch[0].flags = 0U;
    dn_batch[0].source = d_res;
    dn_batch[0].destination = d_res2;
    dn_batch[0].byte_count = kBytes;
    dn_batch[1].struct_size = sizeof(dn_batch[1]);
    dn_batch[1].flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
    dn_batch[1].source = d_res2;
    dn_batch[1].destination = reinterpret_cast<std::uintptr_t>(h_res.data());
    dn_batch[1].byte_count = kBytes;
    assert(fp->copy_batch(inst, q_xfer, dn_batch.data(), 2U, 0U) == MF_BACKEND_SUCCESS);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      assert(h_res[i] == h_lhs[i] + h_rhs[i]);
    }

    // 6b. Small H2D (<= 64 KiB) Coalescing in copy_batch (32 varied unaligned sizes)
    constexpr std::uint32_t kSmallCount = 32U;
    std::vector<mf_backend_memory_v1> small_dev(kSmallCount, 0U);
    std::vector<std::vector<std::uint8_t>> small_src(kSmallCount);
    std::vector<std::vector<std::uint8_t>> small_dst(kSmallCount);
    std::vector<mf_backend_copy_v1> small_h2d(kSmallCount);
    std::vector<mf_backend_copy_v1> small_d2h(kSmallCount);
    for (std::uint32_t i = 0U; i < kSmallCount; ++i) {
      const std::size_t sz = 131U + static_cast<std::size_t>(i) * 1997U; // 131B .. ~62 KiB
      small_src[i].resize(sz);
      small_dst[i].assign(sz, 0U);
      for (std::size_t b = 0U; b < sz; ++b) {
        small_src[i][b] = static_cast<std::uint8_t>((i * 37U + b * 13U) & 0xFFU);
      }
      assert(fp->allocate_memory_ex(inst, ctx, sz, 256U, MF_BACKEND_MEM_DEVICE_LOCAL,
                                    &small_dev[i]) == MF_BACKEND_SUCCESS);
      small_h2d[i].struct_size = sizeof(mf_backend_copy_v1);
      small_h2d[i].flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
      small_h2d[i].source = reinterpret_cast<std::uintptr_t>(small_src[i].data());
      small_h2d[i].destination = small_dev[i];
      small_h2d[i].byte_count = sz;

      small_d2h[i].struct_size = sizeof(mf_backend_copy_v1);
      small_d2h[i].flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
      small_d2h[i].source = small_dev[i];
      small_d2h[i].destination = reinterpret_cast<std::uintptr_t>(small_dst[i].data());
      small_d2h[i].byte_count = sz;
    }
    assert(fp->copy_batch(inst, q_xfer, small_h2d.data(), kSmallCount, ev_h2d) ==
           MF_BACKEND_SUCCESS);
    assert(api->wait_event(inst, ev_h2d, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
    assert(fp->copy_batch(inst, q_xfer, small_d2h.data(), kSmallCount, 0U) == MF_BACKEND_SUCCESS);
    for (std::uint32_t i = 0U; i < kSmallCount; ++i) {
      assert(small_dst[i] == small_src[i]);
      api->free_memory(inst, small_dev[i]);
    }

    // 6c. 8x Async 2 MiB Staging Ring Wrap-Around Stress on Transfer Queue
    constexpr std::uint32_t kRingStress = 8U;
    constexpr std::size_t kChunkWords = 512U * 1024U; // 2 MiB each
    constexpr std::uint64_t kChunkBytes = kChunkWords * sizeof(std::uint32_t);
    std::vector<mf_backend_memory_v1> ring_dev(kRingStress, 0U);
    std::vector<std::vector<std::uint32_t>> ring_src(kRingStress,
                                                     std::vector<std::uint32_t>(kChunkWords));
    for (std::uint32_t i = 0U; i < kRingStress; ++i) {
      for (std::size_t w = 0U; w < kChunkWords; ++w) {
        ring_src[i][w] = (i << 24U) ^ static_cast<std::uint32_t>(w * 1103515245U + 12345U);
      }
      assert(fp->allocate_memory_ex(inst, ctx, kChunkBytes, 256U, MF_BACKEND_MEM_DEVICE_LOCAL,
                                    &ring_dev[i]) == MF_BACKEND_SUCCESS);
      mf_backend_copy_v1 c{};
      c.struct_size = sizeof(c);
      c.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
      c.source = reinterpret_cast<std::uintptr_t>(ring_src[i].data());
      c.destination = ring_dev[i];
      c.byte_count = kChunkBytes;
      assert(api->copy(inst, q_xfer, &c, ev_h2d) == MF_BACKEND_SUCCESS);
    }
    assert(api->wait_event(inst, ev_h2d, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
    std::vector<std::uint32_t> ring_chk(kChunkWords, 0U);
    for (std::uint32_t i = 0U; i < kRingStress; ++i) {
      mf_backend_copy_v1 c{};
      c.struct_size = sizeof(c);
      c.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
      c.source = ring_dev[i];
      c.destination = reinterpret_cast<std::uintptr_t>(ring_chk.data());
      c.byte_count = kChunkBytes;
      assert(api->copy(inst, q_xfer, &c, 0U) == MF_BACKEND_SUCCESS);
      assert(ring_chk == ring_src[i]);
      api->free_memory(inst, ring_dev[i]);
    }

    api->destroy_event(inst, ev_comp);
    api->destroy_event(inst, ev_h2d);
    api->free_memory(inst, d_res2);
    api->free_memory(inst, d_res);
    api->free_memory(inst, d_rhs);
    api->free_memory(inst, d_lhs);
    api->destroy_queue(inst, q_xfer);
  }

  // 7. P2.2b: MF_BACKEND_EXT_COMM_V1 (Symmetric IPC across contexts, peer_copy, collectives, watchdog)
  {
    const auto* comm = mf_backend_find_comm_ext_v1(api);
    assert(comm != nullptr && comm->query_comm_caps != nullptr &&
           comm->allocate_symmetric_memory != nullptr && comm->export_ipc_memory != nullptr &&
           comm->import_ipc_memory != nullptr && comm->peer_copy != nullptr &&
           comm->collective_issue != nullptr && comm->collective_complete != nullptr &&
           comm->watchdog_arm != nullptr && comm->watchdog_poll != nullptr &&
           comm->watchdog_reset != nullptr);

    mf_backend_comm_caps_v1 ccaps{};
    ccaps.struct_size = sizeof(ccaps);
    assert(comm->query_comm_caps(inst, 0U, &ccaps) == MF_BACKEND_SUCCESS);
    assert((ccaps.capability_flags &
            (MF_BACKEND_COMM_CAP_PEER_COPY | MF_BACKEND_COMM_CAP_COLLECTIVES |
             MF_BACKEND_COMM_CAP_WATCHDOG)) ==
           (MF_BACKEND_COMM_CAP_PEER_COPY | MF_BACKEND_COMM_CAP_COLLECTIVES |
            MF_BACKEND_COMM_CAP_WATCHDOG));

    // Create a second independent Vulkan context to test cross-context IPC & peer_copy.
    mf_backend_context_v1 ctx_b = 0U;
    mf_backend_queue_v1 q_b = 0U;
    assert(api->create_context(inst, 0U, &ctx_b) == MF_BACKEND_SUCCESS);
    assert(api->create_queue(inst, ctx_b, &q_b) == MF_BACKEND_SUCCESS);

    if ((ccaps.capability_flags &
         (MF_BACKEND_COMM_CAP_IPC_FD | MF_BACKEND_COMM_CAP_SYMMETRIC_MEMORY)) ==
        (MF_BACKEND_COMM_CAP_IPC_FD | MF_BACKEND_COMM_CAP_SYMMETRIC_MEMORY)) {
      constexpr std::uint64_t kSymBytes = 8192ULL;
      mf_backend_memory_v1 sym_a = 0U, sym_b = 0U;
      assert(comm->allocate_symmetric_memory(inst, ctx, kSymBytes, 4096U, &sym_a) ==
             MF_BACKEND_SUCCESS);
      mf_backend_ipc_handle_v1 ipc{};
      ipc.struct_size = sizeof(ipc);
      assert(comm->export_ipc_memory(inst, sym_a, &ipc) == MF_BACKEND_SUCCESS);
      assert(ipc.fd >= 0 && ipc.byte_count == kSymBytes);
      assert(comm->import_ipc_memory(inst, ctx_b, &ipc, &sym_b) == MF_BACKEND_SUCCESS);
      (void)::close(ipc.fd);

      void* ptr_a = nullptr;
      void* ptr_b = nullptr;
      std::uint64_t bda_a = 0U, bda_b = 0U;
      assert(ext->get_memory_info(inst, sym_a, &ptr_a, &bda_a) == MF_BACKEND_SUCCESS);
      assert(ext->get_memory_info(inst, sym_b, &ptr_b, &bda_b) == MF_BACKEND_SUCCESS);
      assert(ptr_a != nullptr && ptr_b != nullptr && bda_a != 0ULL && bda_b != 0ULL);

      auto* words_a = static_cast<std::uint32_t*>(ptr_a);
      auto* words_b = static_cast<std::uint32_t*>(ptr_b);
      for (std::uint32_t i = 0U; i < 64U; ++i) {
        words_a[i] = 0xCAFE0000U + i;
      }
      for (std::uint32_t i = 0U; i < 64U; ++i) {
        assert(words_b[i] == 0xCAFE0000U + i);
      }

      // Cross-context peer_copy into a regular buffer on ctx_b.
      mf_backend_memory_v1 peer_dst = 0U;
      assert(api->allocate_memory(inst, ctx_b, 256U, 256U, &peer_dst) == MF_BACKEND_SUCCESS);
      assert(comm->peer_copy(inst, q, peer_dst, 0U, sym_a, 0U, 256U, 0U) == MF_BACKEND_SUCCESS);
      std::vector<std::uint32_t> peer_out(64U, 0U);
      mf_backend_copy_v1 d2h_peer{};
      d2h_peer.struct_size = sizeof(d2h_peer);
      d2h_peer.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
      d2h_peer.source = peer_dst;
      d2h_peer.destination = reinterpret_cast<std::uintptr_t>(peer_out.data());
      d2h_peer.byte_count = 256U;
      assert(api->copy(inst, q_b, &d2h_peer, 0U) == MF_BACKEND_SUCCESS);
      for (std::uint32_t i = 0U; i < 64U; ++i) {
        assert(peer_out[i] == 0xCAFE0000U + i);
      }
      api->free_memory(inst, peer_dst);
      api->free_memory(inst, sym_b);
      api->free_memory(inst, sym_a);
    }

    // Collectives: 3-rank ALL_REDUCE (SUM/MAX), BROADCAST, ALL_GATHER, REDUCE_SCATTER, ALL_TO_ALL
    constexpr std::uint32_t kRanks = 3U;
    constexpr std::uint32_t kElems = 16U;
    constexpr std::uint64_t kVecBytes = kElems * sizeof(float);
    constexpr std::uint64_t kFullBytes = kRanks * kVecBytes;
    mf_backend_memory_v1 send_m[kRanks]{}, recv_m[kRanks]{};
    for (std::uint32_t r = 0U; r < kRanks; ++r) {
      assert(api->allocate_memory(inst, ctx, kFullBytes, 256U, &send_m[r]) == MF_BACKEND_SUCCESS);
      assert(api->allocate_memory(inst, ctx, kFullBytes, 256U, &recv_m[r]) == MF_BACKEND_SUCCESS);
      std::vector<float> init_v(kRanks * kElems);
      for (std::uint32_t i = 0U; i < kRanks * kElems; ++i) {
        init_v[i] = static_cast<float>((r + 1U) * 100U + i);
      }
      mf_backend_copy_v1 up{};
      up.struct_size = sizeof(up);
      up.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
      up.source = reinterpret_cast<std::uintptr_t>(init_v.data());
      up.destination = send_m[r];
      up.byte_count = kFullBytes;
      assert(api->copy(inst, q, &up, 0U) == MF_BACKEND_SUCCESS);
    }

    mf_backend_collective_desc_v1 cdesc{};
    cdesc.struct_size = sizeof(cdesc);
    cdesc.op = MF_BACKEND_COLLECTIVE_ALL_REDUCE;
    cdesc.reduce_op = MF_BACKEND_REDUCE_SUM;
    cdesc.dtype = MF_BACKEND_COMM_DTYPE_F32;
    cdesc.rank_count = kRanks;
    cdesc.element_count = kElems;
    cdesc.send_buffers = send_m;
    cdesc.recv_buffers = recv_m;
    mf_backend_comm_op_v1 cop = 0U;
    assert(comm->collective_issue(inst, q, &cdesc, &cop) == MF_BACKEND_SUCCESS && cop != 0U);
    assert(comm->collective_complete(inst, cop, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);

    std::vector<float> got(kRanks * kElems, 0.0f);
    for (std::uint32_t r = 0U; r < kRanks; ++r) {
      mf_backend_copy_v1 dn{};
      dn.struct_size = sizeof(dn);
      dn.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
      dn.source = recv_m[r];
      dn.destination = reinterpret_cast<std::uintptr_t>(got.data());
      dn.byte_count = kVecBytes;
      assert(api->copy(inst, q, &dn, 0U) == MF_BACKEND_SUCCESS);
      for (std::uint32_t i = 0U; i < kElems; ++i) {
        const float expected = 600.0f + 3.0f * static_cast<float>(i);
        assert(std::fabs(got[i] - expected) < 1e-4f);
      }
    }

    // ALL_TO_ALL check
    cdesc.op = MF_BACKEND_COLLECTIVE_ALL_TO_ALL;
    assert(comm->collective_issue(inst, q, &cdesc, &cop) == MF_BACKEND_SUCCESS);
    assert(comm->collective_complete(inst, cop, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
    for (std::uint32_t d = 0U; d < kRanks; ++d) {
      mf_backend_copy_v1 dn{};
      dn.struct_size = sizeof(dn);
      dn.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
      dn.source = recv_m[d];
      dn.destination = reinterpret_cast<std::uintptr_t>(got.data());
      dn.byte_count = kFullBytes;
      assert(api->copy(inst, q, &dn, 0U) == MF_BACKEND_SUCCESS);
      for (std::uint32_t s = 0U; s < kRanks; ++s) {
        for (std::uint32_t i = 0U; i < kElems; ++i) {
          const float expected = static_cast<float>((s + 1U) * 100U + d * kElems + i);
          assert(std::fabs(got[s * kElems + i] - expected) < 1e-4f);
        }
      }
    }

    for (std::uint32_t r = 0U; r < kRanks; ++r) {
      api->free_memory(inst, recv_m[r]);
      api->free_memory(inst, send_m[r]);
    }

    // Watchdog arm -> poll(ARMED) -> sleep -> poll(EXPIRED/TIMEOUT) -> reset -> poll(DISARMED)
    mf_backend_watchdog_status_v1 wst{};
    wst.struct_size = sizeof(wst);
    assert(comm->watchdog_arm(inst, q, UINT64_C(1000000)) == MF_BACKEND_SUCCESS); // 1 ms
    assert(comm->watchdog_poll(inst, q, &wst) == MF_BACKEND_SUCCESS);
    assert(wst.state == MF_BACKEND_WATCHDOG_ARMED || wst.state == MF_BACKEND_WATCHDOG_EXPIRED);
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    assert(comm->watchdog_poll(inst, q, &wst) == MF_BACKEND_SUCCESS);
    assert(wst.state == MF_BACKEND_WATCHDOG_EXPIRED && wst.error_code == MF_BACKEND_TIMEOUT);
    assert(comm->watchdog_reset(inst, q) == MF_BACKEND_SUCCESS);
    assert(comm->watchdog_poll(inst, q, &wst) == MF_BACKEND_SUCCESS);
    assert(wst.state == MF_BACKEND_WATCHDOG_DISARMED && wst.error_code == MF_BACKEND_SUCCESS);

    api->destroy_queue(inst, q_b);
    api->destroy_context(inst, ctx_b);
  }

  // 8. Route A.2: MF_BACKEND_EXT_PROFILING_V1 (Ping-Pong VkQueryPool GPU Timestamps)
  {
    const auto* prof = mf_backend_find_profiling_ext_v1(api);
    assert(prof != nullptr && prof->query_timestamp_info != nullptr &&
           prof->queue_set_timestamps != nullptr && prof->queue_begin_scope != nullptr &&
           prof->queue_end_scope != nullptr && prof->queue_read_timestamps != nullptr &&
           prof->graph_read_timestamps != nullptr);
    float period_ns = 0.0F;
    std::uint32_t valid_bits = 0U;
    assert(prof->query_timestamp_info(inst, 0U, &period_ns, &valid_bits) == MF_BACKEND_SUCCESS);
    if ((caps.capability_flags & MF_VULKAN_UNI_CAP_TIMESTAMPS) != 0U) {
      assert(period_ns > 0.0F && valid_bits >= 32U);

      // 8a. Non-graph batched queue scopes
      std::array<std::uint8_t, 4U * 48U> ts_args{};
      pack_add_args(ts_args, d_acc, d_acc, d_inc, kN);
      mf_backend_launch_v1 ts_launch = launch;
      ts_launch.argument_bytes = ts_args.data();
      assert(prof->queue_set_timestamps(inst, q, 1U, 32U) == MF_BACKEND_SUCCESS);
      assert(prof->queue_begin_scope(inst, q, 77U) == MF_BACKEND_SUCCESS);
      assert(api->submit(inst, q, &ts_launch, 0U) == MF_BACKEND_SUCCESS);
      assert(prof->queue_end_scope(inst, q, 77U) == MF_BACKEND_SUCCESS);
      assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);

      std::array<mf_backend_timestamp_record_v1, 16> qrecs{};
      std::uint32_t qcnt = 0U;
      assert(prof->queue_read_timestamps(inst, q, qrecs.data(),
                                         static_cast<std::uint32_t>(qrecs.size()),
                                         &qcnt) == MF_BACKEND_SUCCESS);
      assert(qcnt == 1U);
      assert(qrecs[0].scope_id == 77U && qrecs[0].flags == 0U && qrecs[0].duration_ns > 0U);

      // 8b. Captured UniGraph Ping-Pong 2-deep replay timestamps (zero sync stall!)
      assert(ext->begin_capture(inst, q) == MF_BACKEND_SUCCESS);
      assert(prof->queue_begin_scope(inst, q, 101U) == MF_BACKEND_SUCCESS);
      assert(api->submit(inst, q, &ts_launch, 0U) == MF_BACKEND_SUCCESS);
      assert(prof->queue_end_scope(inst, q, 101U) == MF_BACKEND_SUCCESS);
      assert(prof->queue_begin_scope(inst, q, 102U) == MF_BACKEND_SUCCESS);
      assert(api->submit(inst, q, &ts_launch, 0U) == MF_BACKEND_SUCCESS);
      assert(prof->queue_end_scope(inst, q, 102U) == MF_BACKEND_SUCCESS);
      mf_backend_graph_v1 ts_graph = 0U;
      assert(ext->end_capture(inst, q, &ts_graph) == MF_BACKEND_SUCCESS && ts_graph != 0U);

      std::uint32_t graph_reads = 0U;
      for (std::uint32_t step = 0U; step < 4U; ++step) {
        assert(ext->replay_graph(inst, q, ts_graph, 0U) == MF_BACKEND_SUCCESS);
        assert(ext->flush_queue(inst, q) == MF_BACKEND_SUCCESS);
        assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
        std::array<mf_backend_timestamp_record_v1, 8> grecs{};
        std::uint32_t gcnt = 0U;
        assert(prof->graph_read_timestamps(inst, ts_graph, grecs.data(),
                                           static_cast<std::uint32_t>(grecs.size()),
                                           &gcnt) == MF_BACKEND_SUCCESS);
        assert(gcnt == 2U);
        assert(grecs[0].scope_id == 101U &&
               (grecs[0].flags & MF_BACKEND_TS_FLAG_FROM_GRAPH) != 0U &&
               grecs[0].duration_ns > 0U);
        assert(grecs[1].scope_id == 102U &&
               (grecs[1].flags & MF_BACKEND_TS_FLAG_FROM_GRAPH) != 0U &&
               grecs[1].duration_ns > 0U);
        ++graph_reads;
      }
      assert(graph_reads == 4U);
      ext->destroy_graph(inst, ts_graph);
      assert(prof->queue_set_timestamps(inst, q, 0U, 0U) == MF_BACKEND_SUCCESS);
    }
  }

  // 9. MF_BACKEND_EXT_POWER_V1 (Model-scoped efficiency / performance hot-switching)
  {
    const auto* pwr = mf_backend_find_power_ext_v1(api);
    assert(pwr != nullptr && pwr->query_power_caps != nullptr && pwr->get_power_policy != nullptr &&
           pwr->set_power_policy != nullptr && pwr->read_power_telemetry != nullptr &&
           pwr->restore_power_defaults != nullptr);

    mf_power_caps_v1 pcaps{};
    pcaps.struct_size = sizeof(pcaps);
    assert(pwr->query_power_caps(inst, 0U, &pcaps) == MF_BACKEND_SUCCESS);
    assert(pcaps.vendor_id == caps.vendor_id && pcaps.device_id == caps.device_id);
    if (pcaps.vendor_id == 0x1002U && pcaps.device_id == 0x1900U) {
      assert(pcaps.is_exact_model_match == 1U);
      assert(std::strcmp(pcaps.matched_profile_id, "amd-radeon-780m-hawkpoint-0x1900") == 0);
    }

    // Dry-run / userspace-only switch to EFFICIENCY (never mutates host DPM in unit test)
    mf_power_policy_v1 eff{};
    eff.struct_size = sizeof(eff);
    eff.mode = MF_POWER_MODE_EFFICIENCY;
    eff.efficiency_tier = MF_POWER_EFF_TIER_SWEETSPOT;
    eff.flags = MF_POWER_FLAG_DRY_RUN | MF_POWER_FLAG_NO_THRASH;
    mf_power_telemetry_v1 tel{};
    tel.struct_size = sizeof(tel);
    assert(pwr->set_power_policy(inst, 0U, &eff, &tel) == MF_BACKEND_SUCCESS);
    assert(tel.effective_mode == MF_POWER_MODE_EFFICIENCY);
    assert(tel.effective_wait_policy == MF_POWER_WAIT_INTERRUPT_C6);
    assert(tel.effective_spin_us == 0U);
    assert(tel.effective_energy_weight_q8 > 0U);

    // Hot-switch to PERFORMANCE (dry-run) and verify queue still executes cleanly
    mf_power_policy_v1 perf{};
    perf.struct_size = sizeof(perf);
    perf.mode = MF_POWER_MODE_PERFORMANCE;
    perf.flags = MF_POWER_FLAG_DRY_RUN | MF_POWER_FLAG_NO_THRASH;
    assert(pwr->set_power_policy(inst, 0U, &perf, &tel) == MF_BACKEND_SUCCESS);
    assert(tel.effective_mode == MF_POWER_MODE_PERFORMANCE);
    assert(tel.effective_energy_weight_q8 == 0U);
    assert(tel.effective_spin_us == 200U);

    assert(pwr->restore_power_defaults(inst, 0U) == MF_BACKEND_SUCCESS);
  }

  // 10. GPU-only FLUSH_ASYNC overlap + Adaptive Sleep-Then-Spin & C6 wait conformance
  if (ext->submit_raw_bda != nullptr && ext->get_memory_info != nullptr) {
    mf_backend_memory_v1 d_async = 0U;
    assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_async) == MF_BACKEND_SUCCESS);
    std::vector<std::uint32_t> init_async(kN, 0U);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      init_async[i] = 500U + i;
    }
    cpy.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
    cpy.destination = d_async;
    cpy.source = reinterpret_cast<std::uintptr_t>(init_async.data());
    cpy.byte_count = kBytes;
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);

    std::uint64_t va_async = 0U, va_inc = 0U;
    assert(ext->get_memory_info(inst, d_async, nullptr, &va_async) == MF_BACKEND_SUCCESS &&
           va_async != 0U);
    assert(ext->get_memory_info(inst, d_inc, nullptr, &va_inc) == MF_BACKEND_SUCCESS &&
           va_inc != 0U);

    struct AddPush {
      std::uint64_t dst;
      std::uint64_t lhs;
      std::uint64_t rhs;
      std::uint32_t n;
    };
    static_assert(sizeof(AddPush) == 32U);
    AddPush pc{va_async, va_async, va_inc, kN};
    const std::uint32_t gx = (kN + 255U) / 256U;

    // 10a. Consecutive FLUSH_ASYNC -> dependent dispatch -> synchronize_queue (exercises EMA +
    //      GPU-only L2-preserving epilogue followed by host-visible sync).
    std::uint32_t expected_adds = 0U;
    for (std::uint32_t iter = 0U; iter < 6U; ++iter) {
      assert(ext->submit_raw_bda(inst, q, mod, &pc, 28U, gx, 1U, 1U,
                                 MF_VULKAN_UNI_DISPATCH_FLUSH_ASYNC) == MF_BACKEND_SUCCESS);
      assert(ext->submit_raw_bda(inst, q, mod, &pc, 28U, gx, 1U, 1U,
                                 MF_VULKAN_UNI_DISPATCH_FLUSH_NOW) == MF_BACKEND_SUCCESS);
      assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
      expected_adds += 2U;
    }

    // 10b. Direct FLUSH_ASYNC followed immediately by synchronize_queue (dirty host-visibility
    //      fallback path must still wait and produce exact results).
    assert(ext->submit_raw_bda(inst, q, mod, &pc, 28U, gx, 1U, 1U,
                               MF_VULKAN_UNI_DISPATCH_FLUSH_ASYNC) == MF_BACKEND_SUCCESS);
    assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
    expected_adds += 1U;

    // 10c. Verify INTERRUPT_C6 (spin_us == 0) executes cleanly alongside adaptive wait enabled.
    const auto* pwr = mf_backend_find_power_ext_v1(api);
    assert(pwr != nullptr);
    mf_power_policy_v1 eff{};
    eff.struct_size = sizeof(eff);
    eff.mode = MF_POWER_MODE_EFFICIENCY;
    eff.efficiency_tier = MF_POWER_EFF_TIER_SWEETSPOT;
    eff.flags = MF_POWER_FLAG_DRY_RUN | MF_POWER_FLAG_NO_THRASH;
    mf_power_telemetry_v1 tel{};
    tel.struct_size = sizeof(tel);
    assert(pwr->set_power_policy(inst, 0U, &eff, &tel) == MF_BACKEND_SUCCESS);
    assert(tel.effective_spin_us == 0U);
    assert(ext->submit_raw_bda(inst, q, mod, &pc, 28U, gx, 1U, 1U,
                               MF_VULKAN_UNI_DISPATCH_FLUSH_NOW) == MF_BACKEND_SUCCESS);
    assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
    expected_adds += 1U;
    assert(pwr->restore_power_defaults(inst, 0U) == MF_BACKEND_SUCCESS);

    // 10d. Heterogenous batch shapes (>8 distinct dispatch counts) exercising per-batch-key
    //      adaptive wait table lookup and LRU replacement without stale sync corruption.
    for (std::uint32_t batch_n = 1U; batch_n <= 10U; ++batch_n) {
      for (std::uint32_t d_i = 0U; d_i < batch_n; ++d_i) {
        const std::uint32_t fl = (d_i + 1U == batch_n) ? MF_VULKAN_UNI_DISPATCH_FLUSH_NOW : 0U;
        assert(ext->submit_raw_bda(inst, q, mod, &pc, 28U, gx, 1U, 1U, fl) == MF_BACKEND_SUCCESS);
      }
      assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
      expected_adds += batch_n;
    }

    // 10e. Steady captured UniGraph replays exercising graph-keyed adaptive wait (batch_key & 2U).
    assert(ext->begin_capture(inst, q) == MF_BACKEND_SUCCESS);
    for (std::uint32_t s = 0U; s < 4U; ++s) {
      assert(ext->submit_raw_bda(inst, q, mod, &pc, 28U, gx, 1U, 1U, 0U) == MF_BACKEND_SUCCESS);
    }
    mf_backend_graph_v1 steady_graph = 0U;
    assert(ext->end_capture(inst, q, &steady_graph) == MF_BACKEND_SUCCESS);
    assert(steady_graph != 0U);
    for (std::uint32_t rep = 0U; rep < 6U; ++rep) {
      assert(ext->replay_graph(inst, q, steady_graph, 0U) == MF_BACKEND_SUCCESS);
      assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
      expected_adds += 4U;
    }
    ext->destroy_graph(inst, steady_graph);

    // 10f. poll_timeline completion resets pending wait tracking, and mixed tiny/multi-MB D2D
    //      copies remain exact under adaptive wait with copy-size bucketing.
    std::array<std::uint8_t, 4U * 48U> poll_args{};
    pack_add_args(poll_args, d_acc, d_acc, d_inc, kN);
    mf_backend_launch_v1 poll_launch = launch;
    poll_launch.argument_bytes = poll_args.data();
    poll_launch.argument_size = poll_args.size();
    mf_backend_event_v1 ev_poll = 0U;
    assert(api->create_event(inst, ctx, &ev_poll) == MF_BACKEND_SUCCESS && ev_poll != 0U);
    assert(api->submit(inst, q, &poll_launch, ev_poll) == MF_BACKEND_SUCCESS);
    assert(ext->flush_queue(inst, q) == MF_BACKEND_SUCCESS);
    std::uint32_t polled_done = 0U;
    for (int tries = 0; tries < 100000 && polled_done == 0U; ++tries) {
      assert(api->query_event(inst, ev_poll, &polled_done) == MF_BACKEND_SUCCESS);
    }
    assert(polled_done == 1U);
    assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
    {
      mf_backend_memory_v1 d_cp_src = 0U, d_cp_dst = 0U;
      constexpr std::uint64_t kLargeCopy = 4ULL * 1024ULL * 1024ULL;
      assert(api->allocate_memory(inst, ctx, kLargeCopy, 256U, &d_cp_src) == MF_BACKEND_SUCCESS);
      assert(api->allocate_memory(inst, ctx, kLargeCopy, 256U, &d_cp_dst) == MF_BACKEND_SUCCESS);
      mf_backend_copy_v1 d2d{};
      d2d.struct_size = sizeof(d2d);
      d2d.destination = d_cp_dst;
      d2d.source = d_cp_src;
      for (std::uint64_t sz : {std::uint64_t{4096U}, kLargeCopy}) {
        d2d.byte_count = sz;
        assert(api->copy(inst, q, &d2d, ev_poll) == MF_BACKEND_SUCCESS);
        assert(ext->flush_queue(inst, q) == MF_BACKEND_SUCCESS);
        assert(api->wait_event(inst, ev_poll, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
      }
      api->free_memory(inst, d_cp_dst);
      api->free_memory(inst, d_cp_src);
    }
    api->destroy_event(inst, ev_poll);
    // Verify coalesced multi-graph flush (exercises uninitialized cb_infos active-only path).
    assert(ext->begin_capture(inst, q) == MF_BACKEND_SUCCESS);
    assert(ext->submit_raw_bda(inst, q, mod, &pc, 28U, gx, 1U, 1U, 0U) == MF_BACKEND_SUCCESS);
    mf_backend_graph_v1 g_coal = 0U;
    assert(ext->end_capture(inst, q, &g_coal) == MF_BACKEND_SUCCESS);
    for (int c = 0; c < 3; ++c) {
      assert(ext->replay_graph(inst, q, g_coal, 0U) == MF_BACKEND_SUCCESS);
      expected_adds += 1U;
    }
    assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
    ext->destroy_graph(inst, g_coal);

    std::vector<std::uint32_t> async_out(kN, 0U);
    cpy.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
    cpy.destination = reinterpret_cast<std::uintptr_t>(async_out.data());
    cpy.source = d_async;
    cpy.byte_count = kBytes;
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      assert(async_out[i] == 500U + i + expected_adds * 7U);
    }
    api->free_memory(inst, d_async);
  }

  // 10g. MF_BACKEND_LAUNCH_BARRIER_ALL overrides NO_BARRIER and keeps dependent
  //      dispatches + copies exact inside a single command buffer and UniGraph.
  {
    mf_backend_memory_v1 d_stage1 = 0U, d_stage2 = 0U, d_stage3 = 0U;
    assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_stage1) == MF_BACKEND_SUCCESS);
    assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_stage2) == MF_BACKEND_SUCCESS);
    assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_stage3) == MF_BACKEND_SUCCESS);
    std::array<std::uint8_t, 4U * 48U> ba_a1{}, ba_a2{}, ba_a3{};
    pack_add_args(ba_a1, d_stage1, d_acc, d_inc, kN);
    pack_add_args(ba_a2, d_stage2, d_stage1, d_inc, kN);
    pack_add_args(ba_a3, d_stage3, d_stage2, d_inc, kN);
    mf_backend_launch_v1 l1 = launch, l2 = launch, l3 = launch;
    l1.argument_bytes = ba_a1.data();
    l2.argument_bytes = ba_a2.data();
    l2.flags = MF_BACKEND_LAUNCH_BARRIER_ALL | MF_BACKEND_LAUNCH_NO_BARRIER;
    l3.argument_bytes = ba_a3.data();
    mf_backend_copy_v1 d2d{};
    d2d.struct_size = sizeof(d2d);
    d2d.source = d_stage3;
    d2d.destination = d_stage1;
    d2d.byte_count = kBytes;

    assert(api->submit(inst, q, &l1, 0U) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &l2, 0U) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &l3, 0U) == MF_BACKEND_SUCCESS);
    assert(api->copy(inst, q, &d2d, 0U) == MF_BACKEND_SUCCESS);
    assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);

    std::vector<std::uint32_t> acc_snap(kN, 0U), out_s1(kN, 0U);
    cpy.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
    cpy.destination = reinterpret_cast<std::uintptr_t>(acc_snap.data());
    cpy.source = d_acc;
    cpy.byte_count = kBytes;
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
    cpy.destination = reinterpret_cast<std::uintptr_t>(out_s1.data());
    cpy.source = d_stage1;
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      assert(out_s1[i] == acc_snap[i] + 3U * 7U);
    }

    assert(ext->begin_capture(inst, q) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &l1, 0U) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &l2, 0U) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &l3, 0U) == MF_BACKEND_SUCCESS);
    assert(api->copy(inst, q, &d2d, 0U) == MF_BACKEND_SUCCESS);
    mf_backend_graph_v1 g_ba = 0U;
    assert(ext->end_capture(inst, q, &g_ba) == MF_BACKEND_SUCCESS && g_ba != 0U);
    assert(ext->replay_graph(inst, q, g_ba, 0U) == MF_BACKEND_SUCCESS);
    assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
    ext->destroy_graph(inst, g_ba);
    std::fill(out_s1.begin(), out_s1.end(), 0U);
    cpy.destination = reinterpret_cast<std::uintptr_t>(out_s1.data());
    cpy.source = d_stage1;
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      assert(out_s1[i] == acc_snap[i] + 3U * 7U);
    }
    api->free_memory(inst, d_stage3);
    api->free_memory(inst, d_stage2);
    api->free_memory(inst, d_stage1);
  }

  // 10h. Push-constant delta cache live GPU test: A -> A -> B -> B -> A -> reset -> A
  //      (both regular slot and UniGraph capture), verifying exact updated element counts.
  {
    mf_backend_memory_v1 d_pc_out = 0U, d_pc_lhs = 0U, d_pc_rhs = 0U;
    assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_pc_out) == MF_BACKEND_SUCCESS);
    assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_pc_lhs) == MF_BACKEND_SUCCESS);
    assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_pc_rhs) == MF_BACKEND_SUCCESS);
    std::vector<std::uint32_t> h_zero(kN, 0U), h_one(kN, 1U);
    cpy.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
    cpy.byte_count = kBytes;
    cpy.destination = d_pc_out;
    cpy.source = reinterpret_cast<std::uintptr_t>(h_zero.data());
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
    cpy.destination = d_pc_lhs;
    cpy.source = reinterpret_cast<std::uintptr_t>(h_zero.data());
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
    cpy.destination = d_pc_rhs;
    cpy.source = reinterpret_cast<std::uintptr_t>(h_one.data());
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);

    constexpr std::uint32_t kNA = 128U;
    constexpr std::uint32_t kNB = 384U;
    std::array<std::uint8_t, 4U * 48U> pc_a{}, pc_b{};
    pack_add_args(pc_a, d_pc_out, d_pc_out, d_pc_rhs, kNA);
    pack_add_args(pc_b, d_pc_out, d_pc_out, d_pc_rhs, kNB);
    mf_backend_launch_v1 la = launch, lb = launch;
    la.argument_bytes = pc_a.data();
    lb.argument_bytes = pc_b.data();

    // Regular slot: A -> A -> B -> B -> A -> synchronize(reset) -> A
    assert(api->submit(inst, q, &la, 0U) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &la, 0U) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &lb, 0U) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &lb, 0U) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &la, 0U) == MF_BACKEND_SUCCESS);
    assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &la, 0U) == MF_BACKEND_SUCCESS);
    assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);

    // UniGraph capture: A -> A -> B -> B -> A (plus replay)
    assert(ext->begin_capture(inst, q) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &la, 0U) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &la, 0U) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &lb, 0U) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &lb, 0U) == MF_BACKEND_SUCCESS);
    assert(api->submit(inst, q, &la, 0U) == MF_BACKEND_SUCCESS);
    mf_backend_graph_v1 g_pc = 0U;
    assert(ext->end_capture(inst, q, &g_pc) == MF_BACKEND_SUCCESS && g_pc != 0U);
    assert(ext->replay_graph(inst, q, g_pc, 0U) == MF_BACKEND_SUCCESS);
    assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);
    ext->destroy_graph(inst, g_pc);

    std::vector<std::uint32_t> h_pc_out(kN, 0U);
    cpy.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
    cpy.source = d_pc_out;
    cpy.destination = reinterpret_cast<std::uintptr_t>(h_pc_out.data());
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      // [0..128): 6 (regular: 4*A + 2*B) + 5 (graph: 3*A + 2*B) = 11.
      // [128..384): 2*B + 2*B = 4. [384..1024): 0.
      const std::uint32_t expected = (i < kNA) ? 11U : ((i < kNB) ? 4U : 0U);
      assert(h_pc_out[i] == expected);
    }

    api->free_memory(inst, d_pc_rhs);
    api->free_memory(inst, d_pc_lhs);
    api->free_memory(inst, d_pc_out);
  }

  // 10i. Sub-buffer SSBO offset alignment API stays decoupled from >=256B fastpath allocation align.
  {
    const auto* fp_ext = mf_backend_find_fastpath_ext_v1(api);
    assert(fp_ext != nullptr && fp_ext->query_fastpath_caps != nullptr);
    mf_backend_fastpath_caps_v1 fp_caps{};
    fp_caps.struct_size = static_cast<std::uint32_t>(sizeof(fp_caps));
    assert(fp_ext->query_fastpath_caps(inst, 0U, &fp_caps) == MF_BACKEND_SUCCESS);
    assert(fp_caps.min_buffer_alignment >= 256ULL);
    const std::uint64_t ssbo_align = mf_platform_vulkan_uni_min_ssbo_offset_alignment_v1(inst, 0U);
    assert(ssbo_align > 0ULL && ssbo_align <= fp_caps.min_buffer_alignment);
    assert((ssbo_align & (ssbo_align - 1ULL)) == 0ULL);
    assert(mf_platform_vulkan_uni_min_ssbo_offset_alignment_v1(0U, 0U) == 0ULL);
    assert(mf_platform_vulkan_uni_min_ssbo_offset_alignment_v1(inst, 9999U) == 0ULL);
    std::printf("vulkan-uni (%s): ssbo_offset_align=%lluB fastpath_min_buffer_align=%lluB\n",
                tier_name, static_cast<unsigned long long>(ssbo_align),
                static_cast<unsigned long long>(fp_caps.min_buffer_alignment));
  }

  // 10j. Auto-flush (flush_locked(false)) followed by poll_timeline retirement + synchronize_queue
  // must preserve exact host visibility under VK_LAYER_VALIDATE_SYNC=1.
  {
    std::vector<std::uint32_t> h_init(kN, 5U), h_delta(kN, 1U), h_chk(kN, 0U);
    mf_backend_memory_v1 d_af_acc = 0U, d_af_inc = 0U;
    assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_af_acc) == MF_BACKEND_SUCCESS);
    assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_af_inc) == MF_BACKEND_SUCCESS);
    cpy.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
    cpy.byte_count = kBytes;
    cpy.destination = d_af_acc;
    cpy.source = reinterpret_cast<std::uintptr_t>(h_init.data());
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
    cpy.destination = d_af_inc;
    cpy.source = reinterpret_cast<std::uintptr_t>(h_delta.data());
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);

    std::array<std::uint8_t, 4U * 48U> af_args{};
    pack_add_args(af_args, d_af_acc, d_af_acc, d_af_inc, kN);
    mf_backend_launch_v1 af_launch = launch;
    af_launch.flags = 0U;
    af_launch.argument_bytes = af_args.data();
    mf_backend_event_v1 af_ev = 0U;
    assert(api->create_event(inst, ctx, &af_ev) == MF_BACKEND_SUCCESS);
    // 512 dispatches triggers default batch_limit_ auto-flush (flush_locked(false)).
    constexpr std::uint32_t kAutoFlushSteps = 512U;
    for (std::uint32_t s = 0U; s < kAutoFlushSteps; ++s) {
      assert(api->submit(inst, q, &af_launch, (s + 1U == kAutoFlushSteps) ? af_ev : 0U) ==
             MF_BACKEND_SUCCESS);
    }
    std::uint32_t af_done = 0U;
    while (af_done == 0U) {
      assert(api->query_event(inst, af_ev, &af_done) == MF_BACKEND_SUCCESS);
    }
    assert(api->synchronize_queue(inst, q, UINT64_C(5000000000)) == MF_BACKEND_SUCCESS);

    cpy.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
    cpy.source = d_af_acc;
    cpy.destination = reinterpret_cast<std::uintptr_t>(h_chk.data());
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
    for (std::uint32_t i = 0U; i < kN; ++i) {
      assert(h_chk[i] == 5U + kAutoFlushSteps);
    }
    api->destroy_event(inst, af_ev);
    api->free_memory(inst, d_af_inc);
    api->free_memory(inst, d_af_acc);
  }

  // 10k. Batched multi-dispatch fast submit (submit_batch_fast_v1) + scoped begin/end batch
  // (begin_batch_fast_v1 / submit_fast_locked_v1 / end_batch_fast_v1) across dependent WAW/RAW
  // dispatches and batch_limit_ rollover under VK_LAYER_VALIDATE_SYNC=1.
  {
    void* fast_q = mf_platform_vulkan_uni_resolve_queue_v1(inst, q);
    const void* fast_pl = mf_platform_vulkan_uni_resolve_pipeline_v1(inst, mod);
    assert(fast_q != nullptr && fast_pl != nullptr);

    std::vector<std::uint32_t> h_init(kN, 7U), h_delta(kN, 2U), h_chk(kN, 0U);
    mf_backend_memory_v1 d_b_acc = 0U, d_b_inc = 0U;
    assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_b_acc) == MF_BACKEND_SUCCESS);
    assert(api->allocate_memory(inst, ctx, kBytes, 256U, &d_b_inc) == MF_BACKEND_SUCCESS);
    cpy.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
    cpy.byte_count = kBytes;
    cpy.destination = d_b_acc;
    cpy.source = reinterpret_cast<std::uintptr_t>(h_init.data());
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
    cpy.destination = d_b_inc;
    cpy.source = reinterpret_cast<std::uintptr_t>(h_delta.data());
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);

    mf_vulkan_uni_mem_desc_v1 desc_acc{}, desc_inc{};
    assert(mf_platform_vulkan_uni_query_mem_desc_v1(inst, d_b_acc, &desc_acc) == MF_BACKEND_SUCCESS);
    assert(mf_platform_vulkan_uni_query_mem_desc_v1(inst, d_b_inc, &desc_inc) == MF_BACKEND_SUCCESS);

    // Packed push constants: [dst_bda, a_bda, b_bda, count] = 28 bytes (matching BDA add kernel).
    alignas(8) std::array<std::uint8_t, 32U> pc_bytes{};
    std::memcpy(pc_bytes.data() + 0U, &desc_acc.bda, 8U);
    std::memcpy(pc_bytes.data() + 8U, &desc_acc.bda, 8U);
    std::memcpy(pc_bytes.data() + 16U, &desc_inc.bda, 8U);
    const std::uint32_t count_val = kN;
    std::memcpy(pc_bytes.data() + 24U, &count_val, 4U);

    const std::array<mf_vulkan_uni_hazard_range_v1, 2U> rh{{
        {d_b_acc, 0U, 0U},
        {d_b_inc, 0U, 0U},
    }};
    const mf_vulkan_uni_hazard_range_v1 wh{d_b_acc, 0U, 0U};

    // (a) submit_batch_fast_v1 with 600 items (crosses default 512 batch_limit_ mid-batch!).
    constexpr std::uint32_t kBatchItems = 600U;
    std::vector<mf_vulkan_uni_fast_batch_item_v1> items(kBatchItems);
    std::vector<std::uint64_t> tls(kBatchItems, 0U);
    for (std::uint32_t i = 0U; i < kBatchItems; ++i) {
      items[i].resolved_pipeline = fast_pl;
      items[i].dispatch.ssbo_bindings = nullptr;
      items[i].dispatch.ssbo_count = 0U;
      items[i].dispatch.push_bytes = pc_bytes.data();
      items[i].dispatch.push_size = 28U;
      items[i].dispatch.read_hazards = rh.data();
      items[i].dispatch.read_hazard_count = 2U;
      items[i].dispatch.write_hazards = &wh;
      items[i].dispatch.write_hazard_count = 1U;
      items[i].dispatch.grid[0] = (kN + 63U) / 64U;
      items[i].dispatch.grid[1] = 1U;
      items[i].dispatch.grid[2] = 1U;
      items[i].dispatch.flags = 0U;
    }
    assert(mf_platform_vulkan_uni_submit_batch_fast_v1(fast_q, items.data(), kBatchItems,
                                                       tls.data()) == MF_BACKEND_SUCCESS);
    assert(tls.front() > 0U && tls.back() >= tls.front());

    // (b) Scoped begin_batch_fast_v1 / submit_fast_locked_v1 / end_batch_fast_v1 (64 items).
    constexpr std::uint32_t kScopedItems = 64U;
    std::uint64_t last_tl = 0U;
    mf_platform_vulkan_uni_begin_batch_fast_v1(fast_q);
    for (std::uint32_t i = 0U; i < kScopedItems; ++i) {
      assert(mf_platform_vulkan_uni_submit_fast_locked_v1(fast_q, fast_pl, &items[0].dispatch,
                                                          &last_tl) == MF_BACKEND_SUCCESS);
    }
    mf_platform_vulkan_uni_end_batch_fast_v1(fast_q);
    assert(last_tl >= tls.back());
    assert(mf_platform_vulkan_uni_sync_resolved_queue_v1(fast_q, UINT64_C(5000000000)) ==
           MF_BACKEND_SUCCESS);

    cpy.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
    cpy.source = d_b_acc;
    cpy.destination = reinterpret_cast<std::uintptr_t>(h_chk.data());
    assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
    const std::uint32_t expected = 7U + (kBatchItems + kScopedItems) * 2U;
    for (std::uint32_t i = 0U; i < kN; ++i) {
      assert(h_chk[i] == expected);
    }
    api->free_memory(inst, d_b_inc);
    api->free_memory(inst, d_b_acc);
  }

  mf_backend_metrics_v1 metrics{};
  metrics.struct_size = sizeof(metrics);
  assert(api->read_metrics(inst, 0U, &metrics) == MF_BACKEND_SUCCESS);
  assert(metrics.committed_work_items >= kBatchIters + kReplays * kGraphSteps);
  assert(metrics.completed_work_items >= kBatchIters + kReplays * kGraphSteps);
  if ((caps.capability_flags & MF_VULKAN_UNI_CAP_TIMESTAMPS) != 0U) {
    assert(metrics.active_time_ns > 0U);
  }

  api->destroy_event(inst, ev);
  api->free_memory(inst, d_inc);
  api->free_memory(inst, d_acc);
  api->unload_module(inst, mod);
  api->destroy_queue(inst, q);
  api->destroy_context(inst, ctx);
  api->destroy_instance(inst);
}

} // namespace

void test_wait_profile_keys() {
  using metaflux::platform::vulkan_uni::WaitProfile;
  using metaflux::platform::vulkan_uni::WaitProfileTracker;

  WaitProfileTracker t{};
  assert(t.consume_batch_key() == 0ULL);

  // Batch 153 regression: distinct pipelines with identical dispatches_since_sync == 1
  // (e.g. fused_adamw vs state_step += 1) must produce distinct keys and isolated slots.
  constexpr std::uint64_t kAdamwPipe = UINT64_C(0x000055AA10001000);
  constexpr std::uint64_t kStepAddPipe = UINT64_C(0x000055AA10002000);
  t.record_dispatch(kAdamwPipe, 148U, 1U, 1U);
  const std::uint64_t key_adamw = t.consume_batch_key();
  assert(t.dispatches_since_sync == 0U && t.dispatch_sig_since_sync == 0U &&
         !t.had_copy_since_sync && !t.had_graph_since_sync);
  t.record_dispatch(kStepAddPipe, 148U, 1U, 1U);
  const std::uint64_t key_step_add = t.consume_batch_key();
  assert(key_adamw != 0ULL && key_step_add != 0ULL);
  assert((key_adamw & 3ULL) == 0ULL && (key_step_add & 3ULL) == 0ULL);
  assert(key_adamw != key_step_add);

  WaitProfile& prof_adamw = t.lookup_or_insert(key_adamw);
  prof_adamw.ema_ns = 6000000ULL;
  prof_adamw.streak = 8U;
  WaitProfile& prof_step_add = t.lookup_or_insert(key_step_add);
  assert(&prof_step_add != &prof_adamw);
  assert(prof_step_add.ema_ns == 0ULL && prof_step_add.streak == 0U);
  prof_step_add.ema_ns = 300000ULL;
  prof_step_add.streak = 2U;
  // Re-lookup preserves both independent profiles without cross-poisoning.
  assert(t.lookup_or_insert(key_adamw).ema_ns == 6000000ULL);
  assert(t.lookup_or_insert(key_step_add).ema_ns == 300000ULL);

  // Identical pipeline with different grid dimensions must also get distinct keys.
  t.record_dispatch(kAdamwPipe, 148U, 1U, 1U);
  const std::uint64_t k_gx148 = t.consume_batch_key();
  t.record_dispatch(kAdamwPipe, 2U, 1U, 1U);
  const std::uint64_t k_gx2 = t.consume_batch_key();
  t.record_dispatch(kAdamwPipe, 1U, 2U, 1U);
  const std::uint64_t k_gy2 = t.consume_batch_key();
  t.record_dispatch(kAdamwPipe, 1U, 1U, 2U);
  const std::uint64_t k_gz2 = t.consume_batch_key();
  assert(k_gx148 != k_gx2 && k_gx2 != k_gy2 && k_gy2 != k_gz2 && k_gx2 != k_gz2);

  // High-bit pointer differences must survive into batch_key.
  t.record_dispatch(UINT64_C(0x1000000000001000), 1U, 1U, 1U);
  const std::uint64_t k_hi_a = t.consume_batch_key();
  t.record_dispatch(UINT64_C(0x2000000000001000), 1U, 1U, 1U);
  const std::uint64_t k_hi_b = t.consume_batch_key();
  assert(k_hi_a != k_hi_b);

  // Multi-dispatch signature is order-sensitive and preserves copy/graph flag bits.
  t.record_dispatch(kAdamwPipe, 4U, 1U, 1U);
  t.record_dispatch(kStepAddPipe, 2U, 1U, 1U);
  const std::uint64_t k_ab = t.consume_batch_key();
  t.record_dispatch(kStepAddPipe, 2U, 1U, 1U);
  t.record_dispatch(kAdamwPipe, 4U, 1U, 1U);
  const std::uint64_t k_ba = t.consume_batch_key();
  assert(k_ab != k_ba);

  // Copy-size bucketing separates tiny, small, medium, and large copies while preserving bit 0.
  assert(WaitProfileTracker::copy_size_bucket(0U) == 0U);
  assert(WaitProfileTracker::copy_size_bucket((UINT64_C(64) << 10U) - 1U) == 0U);
  assert(WaitProfileTracker::copy_size_bucket(UINT64_C(64) << 10U) == 1U);
  assert(WaitProfileTracker::copy_size_bucket((UINT64_C(1) << 20U) - 1U) == 1U);
  assert(WaitProfileTracker::copy_size_bucket(UINT64_C(1) << 20U) == 2U);
  assert(WaitProfileTracker::copy_size_bucket((UINT64_C(16) << 20U) - 1U) == 2U);
  assert(WaitProfileTracker::copy_size_bucket(UINT64_C(16) << 20U) == 3U);
  assert(WaitProfileTracker::copy_size_bucket(UINT64_C(154) << 20U) == 3U);

  t.record_copy(4096U);
  const std::uint64_t k_copy_tiny = t.consume_batch_key();
  t.record_copy(65535U);
  const std::uint64_t k_copy_tiny_max = t.consume_batch_key();
  t.record_copy(256U << 10U);
  const std::uint64_t k_copy_small = t.consume_batch_key();
  t.record_copy(4U << 20U);
  const std::uint64_t k_copy_med = t.consume_batch_key();
  t.record_copy(154U << 20U);
  const std::uint64_t k_copy_large = t.consume_batch_key();
  assert(k_copy_tiny == k_copy_tiny_max);
  assert((k_copy_tiny & 1ULL) != 0ULL && (k_copy_tiny & 2ULL) == 0ULL);
  assert((k_copy_small & 1ULL) != 0ULL && (k_copy_small & 2ULL) == 0ULL);
  assert((k_copy_med & 1ULL) != 0ULL && (k_copy_med & 2ULL) == 0ULL);
  assert((k_copy_large & 1ULL) != 0ULL && (k_copy_large & 2ULL) == 0ULL);
  assert(k_copy_tiny != k_copy_small && k_copy_small != k_copy_med &&
         k_copy_med != k_copy_large && k_copy_tiny != k_copy_large &&
         k_copy_tiny != k_copy_med && k_copy_small != k_copy_large);

  // reset_pending() mimics poll_timeline completion: clears pending batch without losing profiles.
  t.record_dispatch(kAdamwPipe, 148U, 1U, 1U);
  t.record_copy(4096U);
  const std::uint64_t saved_tick = t.tick;
  t.reset_pending();
  assert(t.consume_batch_key() == 0ULL);
  assert(t.tick == saved_tick);
  assert(t.lookup_or_insert(key_adamw).ema_ns == 6000000ULL);

  // Single jitter oversleep keeps presleep armed and clears after 3 steady hits.
  {
    WaitProfile p{};
    for (int i = 0; i < 4; ++i) {
      WaitProfileTracker::record_sample(p, 6000000ULL, false, false);
    }
    assert(p.streak == 4U && p.oversleeps == 0U);
    WaitProfileTracker::record_sample(p, 5800000ULL, true, false);
    assert(p.streak == 4U && p.oversleeps == 3U && p.ema_ns == ((6000000ULL * 7U) >> 3U));
    for (int i = 0; i < 3; ++i) {
      WaitProfileTracker::record_sample(p, 6000000ULL, false, false);
    }
    assert(p.streak == 7U && p.oversleeps == 0U);
  }

  // Two consecutive oversleeps fully reset streak and ema_ns to re-sample via spin.
  {
    WaitProfile p{};
    for (int i = 0; i < 4; ++i) {
      WaitProfileTracker::record_sample(p, 8000000ULL, false, false);
    }
    WaitProfileTracker::record_sample(p, 7500000ULL, true, false);
    WaitProfileTracker::record_sample(p, 6500000ULL, true, false);
    assert(p.streak == 0U && p.ema_ns == 0U && p.oversleeps == 0U);
  }

  // 1:1 and 2:1 bimodal collisions must escape presleep and stay stuck at streak <= 2.
  for (int longs_per_short : {1, 2}) {
    WaitProfile p{};
    for (int i = 0; i < 3; ++i) {
      WaitProfileTracker::record_sample(p, 9000000ULL, false, false);
    }
    assert(p.streak == 3U);
    bool escaped = false;
    for (int cycle = 0; cycle < 8; ++cycle) {
      WaitProfileTracker::record_sample(p, 8500000ULL, p.streak >= 3U, false);
      if (p.streak == 0U) {
        escaped = true;
        break;
      }
      for (int l = 0; l < longs_per_short; ++l) {
        WaitProfileTracker::record_sample(p, 9000000ULL, false, false);
      }
    }
    assert(escaped);
    // Once reset, alternating 9 ms / 0.1 ms spin samples never re-arm presleep (streak < 3).
    for (int cycle = 0; cycle < 6; ++cycle) {
      for (int l = 0; l < longs_per_short; ++l) {
        WaitProfileTracker::record_sample(p, 9000000ULL, false, false);
        assert(p.streak < 3U);
      }
      WaitProfileTracker::record_sample(p, 100000ULL, false, false);
      assert(p.streak == 1U && p.oversleeps == 0U);
    }
  }

  // Distinct graphs set bit 1 and get distinct keys; same graph.cmd maps to the same key.
  t.record_graph(UINT64_C(0x000055AA20001000), 4U);
  const std::uint64_t k_g1 = t.consume_batch_key();
  t.record_graph(UINT64_C(0x000055AA20001000), 4U);
  const std::uint64_t k_g1_repeat = t.consume_batch_key();
  t.record_graph(UINT64_C(0x000055AA20002000), 4U);
  const std::uint64_t k_g2 = t.consume_batch_key();
  assert((k_g1 & 2ULL) != 0ULL && (k_g1 & 1ULL) == 0ULL);
  assert(k_g1 == k_g1_repeat && k_g1 != k_g2);

  // All 16 slots coexist without eviction; a 17th key evicts only the LRU slot.
  WaitProfileTracker lru{};
  std::array<std::uint64_t, WaitProfileTracker::kSlots + 1U> keys{};
  for (std::size_t i = 0U; i < keys.size(); ++i) {
    lru.record_dispatch(kAdamwPipe + static_cast<std::uint64_t>(i) * 64ULL, 1U, 1U, 1U);
    keys[i] = lru.consume_batch_key();
  }
  for (std::size_t i = 0U; i < WaitProfileTracker::kSlots; ++i) {
    WaitProfile& p = lru.lookup_or_insert(keys[i]);
    p.ema_ns = 100000ULL + static_cast<std::uint64_t>(i) * 10000ULL;
  }
  for (std::size_t i = 0U; i < WaitProfileTracker::kSlots; ++i) {
    assert(lru.lookup_or_insert(keys[i]).ema_ns ==
           100000ULL + static_cast<std::uint64_t>(i) * 10000ULL);
  }
  // keys[0] is now LRU; inserting keys[16] must evict keys[0] and keep keys[1..15].
  WaitProfile& p_new = lru.lookup_or_insert(keys[WaitProfileTracker::kSlots]);
  assert(p_new.ema_ns == 0ULL);
  p_new.ema_ns = 999999ULL;
  for (std::size_t i = 1U; i < WaitProfileTracker::kSlots; ++i) {
    assert(lru.lookup_or_insert(keys[i]).ema_ns ==
           100000ULL + static_cast<std::uint64_t>(i) * 10000ULL);
  }
  assert(lru.lookup_or_insert(keys[WaitProfileTracker::kSlots]).ema_ns == 999999ULL);
}

void test_barrier_all_hazard() {
  using metaflux::platform::vulkan_uni::HazardRange;
  using metaflux::platform::vulkan_uni::HazardTracker;

  const HazardRange r1{1U, 0U, 0U};
  const HazardRange w1{2U, 0U, 0U};
  const HazardRange r2{3U, 0U, 0U};
  const HazardRange w2{4U, 0U, 0U};
  const HazardRange r3{5U, 0U, 0U};
  const HazardRange w3{6U, 0U, 0U};

  // Disjoint dispatch followed by BARRIER_ALL (even combined with NO_BARRIER) emits a
  // barrier before AND taints the tracker so the next disjoint dispatch emits a barrier
  // and clears the taint afterwards.
  HazardTracker t{};
  assert(!t.evaluate_dispatch(0U, false, false, false, &r1, 1U, &w1, 1U, false));
  assert(!t.overflow);
  assert(t.evaluate_dispatch(1U, false, true, true, &r2, 1U, &w2, 1U, false));
  assert(t.overflow);
  assert(t.evaluate_dispatch(2U, false, false, false, &r3, 1U, &w3, 1U, false));
  assert(!t.overflow);
  assert(!t.evaluate_dispatch(3U, false, false, false, &r1, 1U, &w1, 1U, false));

  // BARRIER_ALL as the first op emits no leading barrier, still taints the next disjoint copy.
  t.reset();
  assert(!t.evaluate_dispatch(0U, false, true, false, &r1, 1U, &w1, 1U, false));
  assert(t.overflow);
  assert(t.evaluate_copy(1U, false, 7U, 8U));
  assert(!t.overflow);
  assert(!t.evaluate_copy(2U, false, 9U, 10U));

  // Consecutive BARRIER_ALL dispatches emit one barrier between them and stay tainted.
  t.reset();
  assert(!t.evaluate_dispatch(0U, false, true, false, &r1, 1U, &w1, 1U, false));
  assert(t.evaluate_dispatch(1U, false, true, false, &r2, 1U, &w2, 1U, false));
  assert(t.overflow);
  assert(t.evaluate_dispatch(2U, false, false, false, &r3, 1U, &w3, 1U, false));
  assert(!t.overflow);
}

void test_hazard_bloom_bounds() {
  using metaflux::platform::vulkan_uni::HazardRange;
  using metaflux::platform::vulkan_uni::HazardTracker;
  using metaflux::platform::vulkan_uni::kMaxTrackedHazardHandles;

  HazardTracker t{};
  // Exercise transition across kBloomThreshold (4 -> 5) and full capacity (128 -> overflow).
  for (std::uint64_t h = 1U; h <= kMaxTrackedHazardHandles; ++h) {
    const HazardRange r{h + 1000U, 0U, 0U};
    const HazardRange w{h, 0U, 0U};
    assert(!t.evaluate_dispatch(static_cast<std::uint32_t>(h - 1U), false, false, false, &r, 1U,
                                &w, 1U, false));
    assert(!t.overflow);
    assert(t.write_count == static_cast<std::uint32_t>(h));
    assert(t.read_count == static_cast<std::uint32_t>(h));
  }
  // Dependent read of handle 5 (after bloom is active) must trigger a barrier and reset cleanly.
  const HazardRange dep_r{5U, 0U, 0U};
  const HazardRange dep_w{9999U, 0U, 0U};
  assert(t.evaluate_dispatch(kMaxTrackedHazardHandles, false, false, false, &dep_r, 1U, &dep_w,
                             1U, false));
  assert(!t.overflow && t.write_count == 1U && t.read_count == 1U);
  // 129th distinct handle overflows conservatively and forces barrier on next op.
  for (std::uint64_t h = 10U; h < 10U + kMaxTrackedHazardHandles; ++h) {
    const HazardRange r{h + 2000U, 0U, 0U};
    const HazardRange w{h, 0U, 0U};
    (void)t.evaluate_dispatch(1U, false, false, false, &r, 1U, &w, 1U, false);
  }
  assert(t.overflow);
  assert(t.evaluate_dispatch(1U, false, false, false, &dep_r, 1U, &dep_w, 1U, false));
  assert(!t.overflow);

  // SoA lazy subrange tracking: disjoint subranges on one handle never trigger a barrier;
  // overlapping subranges or full-buffer (size == 0) upgrades always trigger a barrier.
  t.reset();
  const HazardRange full_r{100U, 0U, 0U};
  const HazardRange sub_w0{200U, 0U, 256U};
  const HazardRange sub_w1{200U, 512U, 256U};
  const HazardRange sub_r_overlap{200U, 128U, 256U};
  const HazardRange sub_r_disjoint{200U, 256U, 256U};
  assert(!t.evaluate_dispatch(0U, false, false, false, &full_r, 1U, &sub_w0, 1U, false));
  assert(!t.read_has_subrange && t.write_has_subrange);
  assert(!t.evaluate_dispatch(1U, false, false, false, &sub_r_disjoint, 1U, &sub_w1, 1U, false));
  assert(t.read_has_subrange && t.write_count == 2U);
  assert(t.evaluate_dispatch(2U, false, false, false, &sub_r_overlap, 1U, &sub_w1, 1U, false));
  assert(t.write_count == 1U && t.read_count == 1U);
  // Full-buffer write on same handle must conflict with tracked subrange read.
  const HazardRange full_w{200U, 0U, 0U};
  assert(t.evaluate_dispatch(3U, false, false, false, &full_r, 1U, &full_w, 1U, false));
  assert(!t.write_has_subrange && !t.read_has_subrange);
}

void test_push_constant_cache() {
  using metaflux::platform::vulkan_uni::kMaxCachedPushBytes;
  using metaflux::platform::vulkan_uni::PushConstantCache;

  const auto layout_a = reinterpret_cast<VkPipelineLayout>(static_cast<std::uintptr_t>(0x1111U));
  const auto layout_b = reinterpret_cast<VkPipelineLayout>(static_cast<std::uintptr_t>(0x2222U));

  std::array<std::uint8_t, 32> buf_a{};
  std::array<std::uint8_t, 32> buf_b{};
  for (std::size_t i = 0U; i < buf_a.size(); ++i) {
    buf_a[i] = static_cast<std::uint8_t>(0x10U + i);
    buf_b[i] = static_cast<std::uint8_t>(0xA0U + i);
  }

  PushConstantCache cache{};
  // Exact requested transition sequence: A -> A -> B -> B -> A -> reset -> A
  assert(cache.needs_push(layout_a, buf_a.data(), 28U));
  assert(!cache.needs_push(layout_a, buf_a.data(), 28U));
  assert(cache.needs_push(layout_b, buf_b.data(), 28U));
  assert(!cache.needs_push(layout_b, buf_b.data(), 28U));
  assert(cache.needs_push(layout_a, buf_a.data(), 28U));
  cache.reset();
  assert(cache.needs_push(layout_a, buf_a.data(), 28U));
  assert(!cache.needs_push(layout_a, buf_a.data(), 28U));

  // Same layout & prefix with different size must miss.
  assert(cache.needs_push(layout_a, buf_a.data(), 32U));
  assert(!cache.needs_push(layout_a, buf_a.data(), 32U));
  assert(cache.needs_push(layout_a, buf_a.data(), 16U));
  assert(!cache.needs_push(layout_a, buf_a.data(), 16U));

  // Same bytes with different layout must miss.
  assert(cache.needs_push(layout_b, buf_a.data(), 16U));
  assert(!cache.needs_push(layout_b, buf_a.data(), 16U));

  // Exact 128-byte boundary is cached; >128 bytes invalidates and never caches.
  std::array<std::uint8_t, kMaxCachedPushBytes + 16U> big{};
  for (std::size_t i = 0U; i < big.size(); ++i) {
    big[i] = static_cast<std::uint8_t>(i & 0xFFU);
  }
  assert(cache.needs_push(layout_a, big.data(), kMaxCachedPushBytes));
  assert(!cache.needs_push(layout_a, big.data(), kMaxCachedPushBytes));
  assert(cache.needs_push(layout_a, big.data(), kMaxCachedPushBytes + 4U));
  assert(cache.needs_push(layout_a, big.data(), kMaxCachedPushBytes + 4U));
  // Following an oversized push, returning to an earlier <=128 B payload must miss.
  assert(cache.needs_push(layout_a, big.data(), kMaxCachedPushBytes));
  assert(!cache.needs_push(layout_a, big.data(), kMaxCachedPushBytes));

  // Degenerate zero-size / null inputs never emit and leave cache intact.
  assert(!cache.needs_push(layout_a, big.data(), 0U));
  assert(!cache.needs_push(layout_a, nullptr, 16U));
  assert(!cache.needs_push(VK_NULL_HANDLE, big.data(), 16U));
  assert(!cache.needs_push(layout_a, big.data(), kMaxCachedPushBytes));
}

int main() {
  test_wait_profile_keys();
  test_barrier_all_hazard();
  test_hazard_bloom_bounds();
  test_push_constant_cache();

  const mf_backend_api_v1* api = mf_platform_vulkan_uni_get_api_v1();
  assert(api != nullptr);
  assert(mf_backend_api_validate_v1(
             api, sizeof(mf_backend_api_v1),
             MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS) ==
         MF_BACKEND_SUCCESS);

  const auto* desc = mf_backend_find_descriptor_v1(api);
  assert(desc != nullptr);
  assert(std::strcmp(reinterpret_cast<const char*>(desc->backend_id), "vulkan-uni") == 0);
  assert(desc->backend_class == MF_BACKEND_CLASS_PORTABLE_API);
  assert(desc->argument_format == MF_BACKEND_ARG_FORMAT_PACKED_48B);
  assert((desc->artifact_formats & MF_BACKEND_ARTIFACT_SPIRV) != 0U);
  assert(desc->device_kind == MF_BACKEND_DEVICE_KIND_GPU);
  assert(desc->target_arch == MF_BACKEND_ARCH_VULKAN_SPIRV);

  const auto* ext = mf_backend_find_vulkan_uni_ext_v1(api);
  assert(ext != nullptr && ext->query_device_caps != nullptr && ext->flush_queue != nullptr &&
         ext->begin_capture != nullptr && ext->end_capture != nullptr &&
         ext->replay_graph != nullptr && ext->destroy_graph != nullptr &&
         ext->import_host_memory != nullptr && ext->queue_wait_event != nullptr);

  // Verify both Tier A (ReBAR Unified) and Tier B (Pure DeviceLocal + Pipelined Staging) end-to-end!
  run_tier_roundtrip(api, ext, "rebar");
  run_tier_roundtrip(api, ext, "device_local");
  unsetenv("METAFLUX_VULKAN_UNI_MEMORY_TIER");

  std::printf("metaflux.platform.vulkan-uni.unit: ALL PASSED\n");
  return 0;
}
