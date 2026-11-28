#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/backend/api.h"
#include "metaflux/compute/vulkan_uni/spirv_kernels_blob.hpp"
#include "metaflux/platform/vulkan_uni.h"

#include <array>
#include <atomic>
#include <cassert>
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
  const std::uint32_t expected_after_graph = (kBatchIters + kReplays * kGraphSteps) * 7U;
  for (std::uint32_t i = 0U; i < kN; ++i) {
    assert(snap[i] == 100U + i + expected_after_graph);
  }
  ext->destroy_graph(inst, graph);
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

  mf_backend_metrics_v1 metrics{};
  metrics.struct_size = sizeof(metrics);
  assert(api->read_metrics(inst, 0U, &metrics) == MF_BACKEND_SUCCESS);
  assert(metrics.committed_work_items >= kBatchIters + kReplays * kGraphSteps);
  assert(metrics.completed_work_items >= kBatchIters + kReplays * kGraphSteps);

  api->destroy_event(inst, ev);
  api->free_memory(inst, d_inc);
  api->free_memory(inst, d_acc);
  api->unload_module(inst, mod);
  api->destroy_queue(inst, q);
  api->destroy_context(inst, ctx);
  api->destroy_instance(inst);
}

} // namespace

int main() {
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
