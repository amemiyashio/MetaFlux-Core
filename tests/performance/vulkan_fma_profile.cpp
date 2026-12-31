// FP32 FMA throughput probe over MetaFlux PlatformVulkanUni C ABI: runs one
// FMA-chain compute kernel over device buffers, times each dispatch, and
// verifies results bit-exactly against the scalar fmaf reference.
#include "benchmark_common.h"

#include "metaflux/contracts/hal/api.h"
#include "metaflux/hal/gpu/vulkan.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr std::uint32_t kWorkgroupSize = 256U;
constexpr std::uint32_t kChains = 16U;
constexpr float kSourceValue = 1.0F;
constexpr std::uint64_t kTimeoutNs = UINT64_C(60000000000);

std::uint64_t steady_ns() noexcept {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

[[nodiscard]] float scalar_reference(std::uint32_t rounds) noexcept {
  float sum = 0.0F;
  for (std::uint32_t chain = 0U; chain < kChains; ++chain) {
    float x = kSourceValue + static_cast<float>(chain);
    for (std::uint32_t step = 0U; step < rounds; ++step) {
      x = std::fma(x, 0.5F, kSourceValue);
    }
    sum += x;
  }
  return sum;
}

void pack_arg(std::uint8_t* rec, std::uint32_t kind, std::uint32_t subkind, std::uint32_t sz,
              std::uint64_t val) noexcept {
  std::memset(rec, 0, 48U);
  std::memcpy(rec + 0U, &kind, 4U);
  std::memcpy(rec + 4U, &subkind, 4U);
  std::memcpy(rec + 8U, &sz, 4U);
  std::memcpy(rec + 24U, &val, 8U);
}

std::vector<std::uint8_t> wrap_spv2_ssbo(const std::vector<std::uint32_t>& words,
                                         std::uint32_t ssbo_bindings, std::uint32_t push_bytes) {
  constexpr char kMagic[8] = MF_VULKAN_UNI_SPV2_MAGIC_BYTES;
  constexpr char kEntry[] = "main";
  mf_vulkan_uni_spv2_header_v1 hdr{};
  std::memcpy(hdr.magic, kMagic, 8U);
  hdr.mode = MF_VULKAN_UNI_MODE_SSBO_PUSH_DESC;
  hdr.required_subgroup_size = 0U;
  hdr.push_constant_bytes = push_bytes;
  hdr.ssbo_binding_count = ssbo_bindings;
  hdr.entry_name_len = 4U;
  hdr.spec_const_count = 0U;

  std::vector<std::uint8_t> out;
  out.reserve(sizeof(hdr) + 4U + words.size() * sizeof(std::uint32_t));
  const auto* hp = reinterpret_cast<const std::uint8_t*>(&hdr);
  out.insert(out.end(), hp, hp + sizeof(hdr));
  out.insert(out.end(), reinterpret_cast<const std::uint8_t*>(kEntry),
             reinterpret_cast<const std::uint8_t*>(kEntry) + 4U);
  const auto* wp = reinterpret_cast<const std::uint8_t*>(words.data());
  out.insert(out.end(), wp, wp + words.size() * sizeof(std::uint32_t));
  return out;
}

} // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    (void)std::fprintf(stderr, "usage: %s SPIRV_PATH ELEMENTS FMA_ROUNDS SAMPLES\n", argv[0]);
    return 2;
  }
  const char* const spirv_path = argv[1];
  std::uint32_t elements = 0U;
  std::uint32_t iterations = 0U;
  std::uint32_t sample_count = 0U;
  if (mf_benchmark_parse_u32(argv[2], &elements) != 0 ||
      mf_benchmark_parse_u32(argv[3], &iterations) != 0 ||
      mf_benchmark_parse_u32(argv[4], &sample_count) != 0 || elements == 0U || iterations == 0U ||
      sample_count == 0U || elements % kWorkgroupSize != 0U) {
    (void)std::fprintf(stderr, "invalid arguments\n");
    return 2;
  }

  std::vector<std::uint32_t> spirv_words;
  if (std::FILE* spirv_file = std::fopen(spirv_path, "rb")) {
    (void)std::fseek(spirv_file, 0L, SEEK_END);
    const long bytes = std::ftell(spirv_file);
    (void)std::fseek(spirv_file, 0L, SEEK_SET);
    if (bytes > 0 && bytes % 4 == 0) {
      spirv_words.resize(static_cast<std::size_t>(bytes) / sizeof(std::uint32_t));
      if (std::fread(spirv_words.data(), sizeof(std::uint32_t), spirv_words.size(), spirv_file) !=
          spirv_words.size()) {
        spirv_words.clear();
      }
    }
    (void)std::fclose(spirv_file);
  }
  if (spirv_words.empty()) {
    (void)std::fprintf(stderr, "cannot read SPIR-V: %s\n", spirv_path);
    return 1;
  }

  const mf_backend_api_v1* api = mf_platform_vulkan_uni_get_api_v1();
  const auto* fp = mf_backend_find_fastpath_ext_v1(api);
  if (api == nullptr || fp == nullptr) {
    (void)std::fprintf(stderr, "platform/vulkan-uni unavailable\n");
    return 1;
  }

  mf_backend_host_api_v1 host{};
  host.abi_version = MF_BACKEND_ABI_VERSION_1;
  host.struct_size = static_cast<std::uint32_t>(sizeof(host));
  mf_backend_instance_v1 inst = 0U;
  if (api->create_instance(&host, &inst) != MF_BACKEND_SUCCESS || inst == 0U) {
    (void)std::fprintf(stderr, "failed to create vulkan-uni instance\n");
    return 1;
  }
  std::uint32_t dev_count = 0U;
  if (api->enumerate_devices(inst, &dev_count, nullptr) != MF_BACKEND_SUCCESS || dev_count == 0U) {
    (void)std::fprintf(stderr, "no qualified physical Vulkan device\n");
    api->destroy_instance(inst);
    return 1;
  }

  mf_backend_context_v1 ctx = 0U;
  mf_backend_queue_v1 q = 0U;
  mf_backend_module_v1 mod = 0U;
  mf_backend_memory_v1 src_mem = 0U;
  mf_backend_memory_v1 dst_mem = 0U;
  mf_backend_event_v1 ev = 0U;
  const auto cleanup = [&]() {
    if (ev != 0U) api->destroy_event(inst, ev);
    if (mod != 0U) api->unload_module(inst, mod);
    if (dst_mem != 0U) api->free_memory(inst, dst_mem);
    if (src_mem != 0U) api->free_memory(inst, src_mem);
    if (q != 0U) api->destroy_queue(inst, q);
    if (ctx != 0U) api->destroy_context(inst, ctx);
    api->destroy_instance(inst);
  };

  const std::uint64_t buffer_bytes = static_cast<std::uint64_t>(elements) * sizeof(float);
  const auto envelope = wrap_spv2_ssbo(spirv_words, 2U, 8U);
  if (api->create_context(inst, 0U, &ctx) != MF_BACKEND_SUCCESS ||
      api->create_queue(inst, ctx, &q) != MF_BACKEND_SUCCESS ||
      api->create_event(inst, ctx, &ev) != MF_BACKEND_SUCCESS ||
      api->load_module(inst, 0U, envelope.data(), envelope.size(), &mod) != MF_BACKEND_SUCCESS ||
      fp->allocate_memory_ex(inst, ctx, buffer_bytes, 256U, MF_BACKEND_MEM_DEFAULT, &src_mem) !=
          MF_BACKEND_SUCCESS ||
      fp->allocate_memory_ex(inst, ctx, buffer_bytes, 256U, MF_BACKEND_MEM_DEFAULT, &dst_mem) !=
          MF_BACKEND_SUCCESS) {
    (void)std::fprintf(stderr, "vulkan-uni resource initialization failed\n");
    cleanup();
    return 1;
  }

  std::vector<float> host_src(elements, kSourceValue);
  std::vector<float> host_dst(elements, 0.0F);
  mf_backend_copy_v1 h2d{};
  h2d.struct_size = static_cast<std::uint32_t>(sizeof(h2d));
  h2d.flags = MF_BACKEND_COPY_FLAG_HOST_SOURCE;
  h2d.destination = src_mem;
  h2d.source = reinterpret_cast<std::uintptr_t>(host_src.data());
  h2d.byte_count = buffer_bytes;
  if (api->copy(inst, q, &h2d, 0U) != MF_BACKEND_SUCCESS) {
    (void)std::fprintf(stderr, "H2D upload failed\n");
    cleanup();
    return 1;
  }

  alignas(8) std::array<std::uint8_t, 4U * 48U> packed{};
  pack_arg(packed.data() + 0U * 48U, 1U, MF_BACKEND_ARG_BUFFER_ACCESS_WO, 8U, dst_mem);
  pack_arg(packed.data() + 1U * 48U, 1U, MF_BACKEND_ARG_BUFFER_ACCESS_RO, 8U, src_mem);
  pack_arg(packed.data() + 2U * 48U, 0U, 0U, 4U, elements);
  pack_arg(packed.data() + 3U * 48U, 0U, 0U, 4U, iterations);

  mf_backend_launch_v1 launch{};
  launch.struct_size = static_cast<std::uint32_t>(sizeof(launch));
  launch.module = mod;
  launch.argument_bytes = packed.data();
  launch.argument_size = packed.size();
  launch.grid[0] = elements / kWorkgroupSize;
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = kWorkgroupSize;
  launch.block[1] = 1U;
  launch.block[2] = 1U;

  const float expected = scalar_reference(iterations);
  const std::uint32_t expected_bits = std::bit_cast<std::uint32_t>(expected);
  const double total_flops =
      static_cast<double>(elements) * static_cast<double>(iterations) * static_cast<double>(kChains) * 2.0;

  for (std::uint32_t sample = 0U; sample < sample_count; ++sample) {
    const std::uint64_t t0 = steady_ns();
    if (api->submit(inst, q, &launch, ev) != MF_BACKEND_SUCCESS ||
        fp->flush_queue(inst, q) != MF_BACKEND_SUCCESS ||
        api->wait_event(inst, ev, kTimeoutNs) != MF_BACKEND_SUCCESS) {
      (void)std::fprintf(stderr, "dispatch failed on sample %u\n", sample);
      cleanup();
      return 1;
    }
    const std::uint64_t t1 = steady_ns();
    const double wall_sec = static_cast<double>(t1 - t0) * 1.0e-9;
    const double tflops = (wall_sec > 0.0) ? (total_flops / (wall_sec * 1.0e12)) : 0.0;
    (void)std::printf("METAFLUX_SAMPLE metric=vulkan_fma_tflops sample=%u value=%.6f unit=TFLOP/s\n",
                      sample, tflops);
  }

  mf_backend_copy_v1 d2h{};
  d2h.struct_size = static_cast<std::uint32_t>(sizeof(d2h));
  d2h.flags = MF_BACKEND_COPY_FLAG_HOST_DESTINATION;
  d2h.source = dst_mem;
  d2h.destination = reinterpret_cast<std::uintptr_t>(host_dst.data());
  d2h.byte_count = buffer_bytes;
  if (api->copy(inst, q, &d2h, 0U) != MF_BACKEND_SUCCESS) {
    (void)std::fprintf(stderr, "D2H readback failed\n");
    cleanup();
    return 1;
  }
  for (std::uint32_t i = 0U; i < elements; ++i) {
    if (std::bit_cast<std::uint32_t>(host_dst[i]) != expected_bits) {
      (void)std::fprintf(stderr, "mismatch at %u: got=%f expected=%f\n", i, host_dst[i], expected);
      cleanup();
      return 1;
    }
  }
  cleanup();
  return 0;
}
