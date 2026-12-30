#include "vulkan_spirv_cache.hpp"

#include "metaflux/backend/vulkan_worker.hpp"
#include "metaflux/compiler/kernel_ir.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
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
using metaflux::service::SpirvArtifactDiskCache;
using metaflux::service::SpirvDiskCacheOptions;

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
    const std::string daemon_fp = metaflux::service::detect_elf_binary_fingerprint(argv[1]);
    MF_CHECK(daemon_fp.rfind("elf-gnu-build-id:", 0U) == 0U);
    MF_CHECK(daemon_fp == metaflux::service::detect_elf_binary_fingerprint(argv[1]));
  }
  const std::string self_fp = metaflux::service::detect_current_binary_fingerprint();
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
  MF_CHECK(!metaflux::service::spirv_disk_cache_env_enabled());
  ::setenv("METAFLUX_SPIRV_DISK_CACHE", "1", 1);
  MF_CHECK(metaflux::service::spirv_disk_cache_env_enabled());
  ::unsetenv("METAFLUX_SPIRV_DISK_CACHE");
  MF_CHECK(metaflux::service::spirv_disk_cache_env_enabled());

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

  std::cout << "spirv_disk_cache_test: PASS (build_id=" << self_fp << ")\n";
  return 0;
}
