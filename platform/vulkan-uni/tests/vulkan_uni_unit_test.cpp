#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/backend/api.h"
#include "metaflux/compute/vulkan_uni/spirv_kernels_blob.hpp"
#include "metaflux/platform/vulkan_uni.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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

  // Slab allocator stress + coalescing test (128 mixed allocations + partial free + reallocate)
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

  // H2D -> D2D -> D2H copy round-trip crossing 256 KiB cached staging threshold (1 MiB)
  constexpr std::size_t kCopyWords = 262144U; // 1 MiB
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

  // D2H copy (must flush pending async D2D first!)
  cpy.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  cpy.destination = reinterpret_cast<std::uintptr_t>(h_dst.data());
  cpy.source = d_b;
  assert(api->copy(inst, q, &cpy, 0U) == MF_BACKEND_SUCCESS);
  for (std::size_t i = 0U; i < kCopyWords; ++i) {
    assert(h_dst[i] == h_src[i]);
  }
  api->free_memory(inst, d_b);
  api->free_memory(inst, d_a);

  // Batched MFSPV2 BDA kernel execution (32 consecutive dispatches coalesced in 1 batch)
  const auto spv_add = metaflux::compute::vulkan_uni::find_embedded_kernel("elementwise_add_i32");
  assert(!spv_add.empty());
  mf_backend_module_v1 mod = 0U;
  assert(api->load_module(inst, 0U, spv_add.data(), spv_add.size(), &mod) == MF_BACKEND_SUCCESS);
  assert(mod != 0U);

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
  pack_arg(args.data() + 0U * 48U, 1U, 0U, 8U, d_acc);
  pack_arg(args.data() + 1U * 48U, 1U, 0U, 8U, d_acc);
  pack_arg(args.data() + 2U * 48U, 1U, 0U, 8U, d_inc);
  pack_arg(args.data() + 3U * 48U, 0U, 0U, 4U, kN);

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

  mf_backend_metrics_v1 metrics{};
  metrics.struct_size = sizeof(metrics);
  assert(api->read_metrics(inst, 0U, &metrics) == MF_BACKEND_SUCCESS);
  assert(metrics.committed_work_items >= kBatchIters);
  assert(metrics.completed_work_items >= kBatchIters);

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
  assert(ext != nullptr && ext->query_device_caps != nullptr && ext->flush_queue != nullptr);

  // Verify both Tier A (ReBAR Unified) and Tier B (Pure DeviceLocal + Staging) end-to-end!
  run_tier_roundtrip(api, ext, "rebar");
  run_tier_roundtrip(api, ext, "device_local");
  unsetenv("METAFLUX_VULKAN_UNI_MEMORY_TIER");

  std::printf("metaflux.platform.vulkan-uni.unit: ALL PASSED\n");
  return 0;
}
