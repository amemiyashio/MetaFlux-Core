#ifdef NDEBUG
#undef NDEBUG
#endif

#include "metaflux/runtime/backend_plugin.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <string>
#include <vector>

using metaflux::runtime::BackendPlugin;

namespace {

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

void test_log(void*, std::uint32_t, const char*, std::uint64_t) {}

mf_backend_host_api_v1 make_host() {
  mf_backend_host_api_v1 host{};
  host.abi_version = MF_BACKEND_ABI_VERSION_1;
  host.struct_size = sizeof(host);
  host.host_context = nullptr;
  host.log = test_log;
  host.extensions = nullptr;
  return host;
}

void pack_arg(std::uint8_t* dst, std::uint32_t kind, std::uint64_t value) {
  std::memset(dst, 0, 48U);
  std::memcpy(dst, &kind, sizeof(kind));
  std::memcpy(dst + 24U, &value, sizeof(value));
}

void test_absent_driver_via_loader(const char* plugin_path) {
  assert(setenv("METAFLUX_GPU_PASSTHROUGH_DRIVER",
                "/nonexistent/metaflux-absent-cuda-driver.so", 1) == 0);

  std::string diagnostic;
  const std::uint64_t caps =
      MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS;
  assert(!BackendPlugin::load(plugin_path, MF_BACKEND_CAP_COMPILE, diagnostic));
  assert(!diagnostic.empty());

  diagnostic.clear();
  auto plugin = BackendPlugin::load(plugin_path, caps, diagnostic);
  assert(plugin && diagnostic.empty());

  std::weak_ptr<BackendPlugin> weak = plugin;
  auto instance = plugin->create(make_host(), diagnostic);
  assert(instance && diagnostic.empty());
  plugin.reset();
  assert(!weak.expired());

  const auto& api = instance->api();
  std::uint32_t dev_count = 7U;
  assert(api.enumerate_devices(instance->handle(), &dev_count, nullptr) == MF_BACKEND_SUCCESS);
  assert(dev_count == 0U);

  mf_backend_context_v1 ctx = 0U;
  assert(api.create_context(instance->handle(), 0U, &ctx) == MF_BACKEND_UNSUPPORTED);

  instance.reset();
  assert(weak.expired());
}

void test_live_plugin_lifecycle_and_execution(const char* plugin_path,
                                              const char* mock_driver_path) {
  assert(setenv("METAFLUX_GPU_PASSTHROUGH_DRIVER", mock_driver_path, 1) == 0);
  unsetenv("MOCK_CUDA_FAIL_LAUNCH");
  unsetenv("MOCK_CUDA_FAIL_SYNC");
  unsetenv("MOCK_CUDA_BUSY_STREAM");
  unsetenv("MOCK_CUDA_BUSY_EVENT");

  std::string diagnostic;
  const std::uint64_t caps =
      MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS;
  auto plugin = BackendPlugin::load(plugin_path, caps, diagnostic);
  assert(plugin && diagnostic.empty());

  auto instance = plugin->create(make_host(), diagnostic);
  assert(instance && diagnostic.empty());

  auto leak_instance = plugin->create(make_host(), diagnostic);
  assert(leak_instance && diagnostic.empty());
  assert(instance->handle() != leak_instance->handle());

  // Dropping the BackendPlugin handle early must keep the DSO mapped until
  // every BackendInstance has completed teardown.
  std::weak_ptr<BackendPlugin> weak = plugin;
  plugin.reset();
  assert(!weak.expired());

  // Retain a probe handle on the already-loaded mock driver so we can inspect
  // resource reclamation and teardown ordering after both instances are gone.
  void* mock_probe = dlopen(mock_driver_path, RTLD_NOW | RTLD_NOLOAD);
  assert(mock_probe != nullptr);
  using IntQueryFn = int (*)();
  auto live_resources = reinterpret_cast<IntQueryFn>(dlsym(mock_probe, "mock_cuda_live_resources"));
  auto destroy_order_ok =
      reinterpret_cast<IntQueryFn>(dlsym(mock_probe, "mock_cuda_destroy_order_ok"));
  auto launch_calls = reinterpret_cast<IntQueryFn>(dlsym(mock_probe, "mock_cuda_launch_calls"));
  auto sync_calls = reinterpret_cast<IntQueryFn>(dlsym(mock_probe, "mock_cuda_sync_calls"));
  assert(live_resources && destroy_order_ok && launch_calls && sync_calls);

  const auto& api = instance->api();
  const mf_backend_instance_v1 inst = instance->handle();

  std::uint32_t dev_count = 0U;
  assert(api.enumerate_devices(inst, &dev_count, nullptr) == MF_BACKEND_SUCCESS);
  assert(dev_count == 1U);
  mf_backend_device_info_v1 dev_info{};
  dev_info.struct_size = sizeof(dev_info);
  assert(api.enumerate_devices(inst, &dev_count, &dev_info) == MF_BACKEND_SUCCESS);
  assert(dev_count == 1U);
  assert(std::strcmp(reinterpret_cast<const char*>(dev_info.display_name),
                     "MetaFlux Mock CUDA GPU") == 0);
  assert(dev_info.memory_capacity_bytes == (1024ULL * 1024ULL * 1024ULL));
  assert(dev_info.virtual_compute_capability == 89U);

  mf_backend_context_v1 ctx = 0U;
  mf_backend_queue_v1 queue = 0U;
  mf_backend_event_v1 ev = 0U;
  assert(api.create_context(inst, dev_info.backend_device_index, &ctx) == MF_BACKEND_SUCCESS);
  assert(api.create_queue(inst, ctx, &queue) == MF_BACKEND_SUCCESS);
  assert(api.create_event(inst, ctx, &ev) == MF_BACKEND_SUCCESS);

  constexpr std::uint32_t kN = 32U;
  constexpr std::uint64_t kBytes = kN * sizeof(float);
  std::vector<float> host_a(kN), host_b(kN), host_c(kN, 0.0f);
  for (std::uint32_t i = 0U; i < kN; ++i) {
    host_a[i] = static_cast<float>(i) + 1.5f;
    host_b[i] = 2.0f * static_cast<float>(i) - 0.25f;
  }

  mf_backend_memory_v1 d_a = 0U, d_b = 0U, d_c = 0U;
  assert(api.allocate_memory(inst, ctx, kBytes, 64U, &d_a) == MF_BACKEND_SUCCESS);
  assert(api.allocate_memory(inst, ctx, kBytes, 64U, &d_b) == MF_BACKEND_SUCCESS);
  assert(api.allocate_memory(inst, ctx, kBytes, 64U, &d_c) == MF_BACKEND_SUCCESS);

  mf_backend_copy_v1 cp{};
  cp.struct_size = sizeof(cp);
  cp.byte_count = kBytes;
  cp.destination = d_a;
  cp.source = reinterpret_cast<std::uintptr_t>(host_a.data());
  assert(api.copy(inst, queue, &cp, 0U) == MF_BACKEND_SUCCESS);

  cp.destination = d_b;
  cp.source = reinterpret_cast<std::uintptr_t>(host_b.data());
  assert(api.copy(inst, queue, &cp, 0U) == MF_BACKEND_SUCCESS);

  mf_backend_module_v1 mod = 0U;
  assert(api.load_module(inst, dev_info.backend_device_index,
                         reinterpret_cast<const std::uint8_t*>(kVecAddPtx),
                         std::strlen(kVecAddPtx), &mod) == MF_BACKEND_SUCCESS);

  std::uint8_t arg_buf[4U * 48U];
  pack_arg(arg_buf + 0U * 48U, 1U, d_a);
  pack_arg(arg_buf + 1U * 48U, 1U, d_b);
  pack_arg(arg_buf + 2U * 48U, 1U, d_c);
  pack_arg(arg_buf + 3U * 48U, 0U, kN);

  mf_backend_launch_v1 launch{};
  launch.struct_size = sizeof(launch);
  launch.module = mod;
  launch.kernel_id = 0U;
  launch.argument_bytes = arg_buf;
  launch.argument_size = sizeof(arg_buf);
  launch.grid[0] = 1U;
  launch.grid[1] = 1U;
  launch.grid[2] = 1U;
  launch.block[0] = kN;
  launch.block[1] = 1U;
  launch.block[2] = 1U;

  assert(api.submit(inst, queue, &launch, ev) == MF_BACKEND_SUCCESS);
  assert(api.wait_event(inst, ev, 1000000ULL) == MF_BACKEND_SUCCESS);
  assert(api.synchronize_queue(inst, queue, 1000000ULL) == MF_BACKEND_SUCCESS);

  cp.destination = reinterpret_cast<std::uintptr_t>(host_c.data());
  cp.source = d_c;
  cp.byte_count = kBytes;
  assert(api.copy(inst, queue, &cp, 0U) == MF_BACKEND_SUCCESS);
  assert(api.synchronize_queue(inst, queue, 0U) == MF_BACKEND_SUCCESS);

  for (std::uint32_t i = 0U; i < kN; ++i) {
    assert(std::fabs(host_c[i] - (host_a[i] + host_b[i])) < 1e-6f);
  }

  api.destroy_event(inst, ev);
  api.unload_module(inst, mod);
  api.free_memory(inst, d_c);
  api.free_memory(inst, d_b);
  api.free_memory(inst, d_a);
  api.destroy_queue(inst, queue);
  api.destroy_context(inst, ctx);

  // Deliberately allocate all resource kinds on leak_instance without manual
  // teardown to verify BackendInstance::~BackendInstance drains them cleanly
  // in dependency order before BackendPlugin::~BackendPlugin calls dlclose.
  const mf_backend_instance_v1 leak_h = leak_instance->handle();
  mf_backend_context_v1 l_ctx = 0U;
  mf_backend_queue_v1 l_queue = 0U;
  mf_backend_event_v1 l_ev = 0U;
  mf_backend_memory_v1 l_mem = 0U;
  mf_backend_module_v1 l_mod = 0U;
  assert(api.create_context(leak_h, 0U, &l_ctx) == MF_BACKEND_SUCCESS);
  assert(api.create_queue(leak_h, l_ctx, &l_queue) == MF_BACKEND_SUCCESS);
  assert(api.create_event(leak_h, l_ctx, &l_ev) == MF_BACKEND_SUCCESS);
  assert(api.allocate_memory(leak_h, l_ctx, 256U, 64U, &l_mem) == MF_BACKEND_SUCCESS);
  assert(api.load_module(leak_h, 0U, reinterpret_cast<const std::uint8_t*>(kVecAddPtx),
                         std::strlen(kVecAddPtx), &l_mod) == MF_BACKEND_SUCCESS);
  assert(live_resources() == 5);

  instance.reset();
  assert(!weak.expired());
  leak_instance.reset();
  assert(weak.expired());

  assert(live_resources() == 0);
  assert(destroy_order_ok() == 1);
  assert(launch_calls() >= 1);
  assert(sync_calls() >= 1);

  assert(dlclose(mock_probe) == 0);
}

} // namespace

int main(int argc, char** argv) {
  assert(argc == 3);
  test_absent_driver_via_loader(argv[1]);
  test_live_plugin_lifecycle_and_execution(argv[1], argv[2]);
  std::cout << "Dynamic passthrough backend plugin lifecycle, numerical execution and ordered "
               "teardown passed\n";
  return 0;
}
