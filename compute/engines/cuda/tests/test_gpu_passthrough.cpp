#ifdef NDEBUG
#undef NDEBUG
#endif
#include <metaflux/contracts/hal/api.h>

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <vector>

extern "C" const mf_backend_api_v1* mf_backend_get_api_v1(void);

namespace {

void pack_arg(std::uint8_t* dst, std::uint32_t kind, std::uint64_t value) {
  std::memset(dst, 0, 48U);
  std::memcpy(dst, &kind, sizeof(kind));
  std::memcpy(dst + 24U, &value, sizeof(value));
}

} // namespace

int main(int argc, char** argv) {
  assert(argc == 2);
  const char* mock_driver = argv[1];

  const mf_backend_api_v1* api = mf_backend_get_api_v1();
  assert(api != nullptr);
  const std::uint64_t required =
      MF_BACKEND_CAP_LAUNCH | MF_BACKEND_CAP_COPY | MF_BACKEND_CAP_EVENTS;
  assert(mf_backend_api_validate_v1(api, sizeof(mf_backend_api_v1), required) ==
         MF_BACKEND_SUCCESS);
  assert(api->create_context != nullptr && api->destroy_context != nullptr);
  assert(api->create_queue != nullptr && api->destroy_queue != nullptr);
  assert(api->allocate_memory != nullptr && api->free_memory != nullptr);
  assert(api->create_event != nullptr && api->destroy_event != nullptr &&
         api->query_event != nullptr && api->wait_event != nullptr);
  assert(api->load_module != nullptr && api->unload_module != nullptr);
  assert(api->submit != nullptr && api->copy != nullptr && api->synchronize_queue != nullptr);

  mf_backend_host_api_v1 host{};
  host.abi_version = MF_BACKEND_ABI_VERSION_1;
  host.struct_size = sizeof(host);

  /* 1. Absent driver must honestly report zero devices and MF_BACKEND_UNSUPPORTED. */
  setenv("METAFLUX_GPU_PASSTHROUGH_DRIVER", "/nonexistent/libcuda.so.99", 1);
  mf_backend_instance_v1 inert = 0U;
  assert(api->create_instance(&host, &inert) == MF_BACKEND_SUCCESS && inert != 0U);
  std::uint32_t dev_count = 4U;
  assert(api->enumerate_devices(inert, &dev_count, nullptr) == MF_BACKEND_SUCCESS);
  assert(dev_count == 0U);
  mf_backend_context_v1 dummy_ctx = 0U;
  assert(api->create_context(inert, 0U, &dummy_ctx) == MF_BACKEND_UNSUPPORTED);
  assert(api->synchronize_queue(inert, 1U, 0U) == MF_BACKEND_UNSUPPORTED);
  api->destroy_instance(inert);

  /* 2. Real forwarding, numerical execution, error propagation, and teardown order. */
  setenv("METAFLUX_GPU_PASSTHROUGH_DRIVER", mock_driver, 1);
  unsetenv("MOCK_CUDA_FAIL_LAUNCH");
  unsetenv("MOCK_CUDA_FAIL_SYNC");
  unsetenv("MOCK_CUDA_BUSY_STREAM");
  unsetenv("MOCK_CUDA_BUSY_EVENT");

  mf_backend_instance_v1 inst = 0U;
  assert(api->create_instance(&host, &inst) == MF_BACKEND_SUCCESS && inst != 0U);

  dev_count = 0U;
  assert(api->enumerate_devices(inst, &dev_count, nullptr) == MF_BACKEND_SUCCESS);
  assert(dev_count == 1U);
  mf_backend_device_info_v1 dev_info{};
  assert(api->enumerate_devices(inst, &dev_count, &dev_info) == MF_BACKEND_SUCCESS);
  assert(dev_count == 1U);
  assert(dev_info.virtual_compute_capability == 89U);
  assert(dev_info.memory_capacity_bytes == (UINT64_C(1024) * 1024U * 1024U));
  assert((dev_info.capability_bits & required) == required);

  mf_backend_context_v1 ctx = 0U;
  assert(api->create_context(inst, 9U, &ctx) == MF_BACKEND_INVALID_ARGUMENT);
  assert(api->create_context(inst, 0U, &ctx) == MF_BACKEND_SUCCESS && ctx != 0U);

  mf_backend_queue_v1 queue = 0U;
  assert(api->create_queue(inst, ctx, &queue) == MF_BACKEND_SUCCESS && queue != 0U);

  constexpr std::uint32_t kN = 16U;
  constexpr std::uint64_t kBytes = kN * sizeof(float);
  mf_backend_memory_v1 mem_a = 0U, mem_b = 0U, mem_b2 = 0U, mem_c = 0U;
  assert(api->allocate_memory(inst, ctx, kBytes, 3U, &mem_a) == MF_BACKEND_INVALID_ARGUMENT);
  assert(api->allocate_memory(inst, ctx, kBytes, 64U, &mem_a) == MF_BACKEND_SUCCESS);
  assert(api->allocate_memory(inst, ctx, kBytes, 64U, &mem_b) == MF_BACKEND_SUCCESS);
  assert(api->allocate_memory(inst, ctx, kBytes, 64U, &mem_b2) == MF_BACKEND_SUCCESS);
  assert(api->allocate_memory(inst, ctx, kBytes, 64U, &mem_c) == MF_BACKEND_SUCCESS);

  std::vector<float> h_a(kN), h_b(kN), h_c(kN, 0.0f);
  for (std::uint32_t i = 0U; i < kN; ++i) {
    h_a[i] = static_cast<float>(i) * 1.5f;
    h_b[i] = static_cast<float>(i) * 2.0f + 1.0f;
  }

  mf_backend_copy_v1 cp{};
  cp.struct_size = sizeof(cp);
  cp.byte_count = kBytes;
  cp.destination = mem_a;
  cp.source = reinterpret_cast<std::uintptr_t>(h_a.data());
  assert(api->copy(inst, queue, &cp, 0U) == MF_BACKEND_SUCCESS);

  cp.destination = mem_b;
  cp.source = reinterpret_cast<std::uintptr_t>(h_b.data());
  assert(api->copy(inst, queue, &cp, 0U) == MF_BACKEND_SUCCESS);

  /* D2D copy + out-of-bounds rejection. */
  cp.destination = mem_b2;
  cp.source = mem_b;
  assert(api->copy(inst, queue, &cp, 0U) == MF_BACKEND_SUCCESS);
  cp.destination_offset = kBytes;
  assert(api->copy(inst, queue, &cp, 0U) == MF_BACKEND_INVALID_ARGUMENT);
  cp.destination_offset = 0U;

  /* Invalid PTX rejected; valid PTX loaded and executed. */
  const char* bad_ptx = "not valid ptx";
  mf_backend_module_v1 mod = 0U;
  assert(api->load_module(inst, 0U, reinterpret_cast<const std::uint8_t*>(bad_ptx),
                          std::strlen(bad_ptx), &mod) == MF_BACKEND_COMPILATION_FAILED);

  const char* ptx = ".version 7.0\n.target sm_80\n.visible .entry vec_add() { ret; }\n";
  assert(api->load_module(inst, 0U, reinterpret_cast<const std::uint8_t*>(ptx), std::strlen(ptx),
                          &mod) == MF_BACKEND_SUCCESS &&
         mod != 0U);

  mf_backend_event_v1 ev = 0U;
  assert(api->create_event(inst, ctx, &ev) == MF_BACKEND_SUCCESS && ev != 0U);

  std::uint8_t arg_buf[4U * 48U];
  pack_arg(arg_buf + 0U * 48U, 1U, mem_a);
  pack_arg(arg_buf + 1U * 48U, 1U, mem_b2);
  pack_arg(arg_buf + 2U * 48U, 1U, mem_c);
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

  /* Injected launch failure MUST propagate instead of returning fake success. */
  setenv("MOCK_CUDA_FAIL_LAUNCH", "1", 1);
  assert(api->submit(inst, queue, &launch, ev) == MF_BACKEND_DEVICE_LOST);
  unsetenv("MOCK_CUDA_FAIL_LAUNCH");

  /* Real launch + event query/wait + D2H copy + numerical verification. */
  assert(api->submit(inst, queue, &launch, ev) == MF_BACKEND_SUCCESS);
  std::uint32_t complete = 0U;
  assert(api->query_event(inst, ev, &complete) == MF_BACKEND_SUCCESS && complete == 1U);
  assert(api->wait_event(inst, ev, 0U) == MF_BACKEND_SUCCESS);

  /* Timeout & sync failure propagation. */
  setenv("MOCK_CUDA_BUSY_EVENT", "1", 1);
  assert(api->query_event(inst, ev, &complete) == MF_BACKEND_SUCCESS && complete == 0U);
  assert(api->wait_event(inst, ev, 500000ULL) == MF_BACKEND_TIMEOUT);
  unsetenv("MOCK_CUDA_BUSY_EVENT");

  setenv("MOCK_CUDA_BUSY_STREAM", "1", 1);
  assert(api->synchronize_queue(inst, queue, 500000ULL) == MF_BACKEND_TIMEOUT);
  unsetenv("MOCK_CUDA_BUSY_STREAM");

  setenv("MOCK_CUDA_FAIL_SYNC", "1", 1);
  assert(api->synchronize_queue(inst, queue, 0U) == MF_BACKEND_DEVICE_LOST);
  unsetenv("MOCK_CUDA_FAIL_SYNC");

  assert(api->synchronize_queue(inst, queue, 0U) == MF_BACKEND_SUCCESS);
  assert(api->synchronize_queue(inst, 999999U, 0U) == MF_BACKEND_INVALID_ARGUMENT);

  cp.destination = reinterpret_cast<std::uintptr_t>(h_c.data());
  cp.source = mem_c;
  cp.byte_count = kBytes;
  assert(api->copy(inst, queue, &cp, 0U) == MF_BACKEND_SUCCESS);
  assert(api->synchronize_queue(inst, queue, 0U) == MF_BACKEND_SUCCESS);

  for (std::uint32_t i = 0U; i < kN; ++i) {
    assert(std::fabs(h_c[i] - (h_a[i] + h_b[i])) < 1e-5f);
  }

  /* Leave child resources open to verify destroy_instance tears them down in strict order. */
  void* probe = dlopen(mock_driver, RTLD_NOW | RTLD_LOCAL);
  assert(probe != nullptr);
  auto live_fn = reinterpret_cast<int (*)()>(dlsym(probe, "mock_cuda_live_resources"));
  auto order_fn = reinterpret_cast<int (*)()>(dlsym(probe, "mock_cuda_destroy_order_ok"));
  assert(live_fn != nullptr && order_fn != nullptr);
  assert(live_fn() > 0);
  api->destroy_instance(inst);
  assert(live_fn() == 0);
  assert(order_fn() == 1);
  dlclose(probe);

  std::cout << "execution/passthrough contract, numerical launch/copy, error propagation and "
               "destruction-order checks passed\n";
  return 0;
}
